#!/usr/bin/env python3
"""Generate small quant fixtures from the real Qwen4 IQ4_XS model.

Run with llama.cpp's gguf-py on PYTHONPATH (or set Q4B_GGUF_PY):

  Q4B_GGUF_PY=/path/to/llama.cpp/gguf-py python3 tools/gen_quant_fixtures.py \
      --model-dir ${Q4B_MODEL_DIR:-$HOME/models/qwen4/UD-IQ4_XS} --out engine/testdata
"""
import argparse
import json
import os
import struct
import sys

if os.environ.get("Q4B_GGUF_PY") and os.environ["Q4B_GGUF_PY"] not in sys.path:
    sys.path.insert(0, os.environ["Q4B_GGUF_PY"])

import numpy as np
import gguf
import gguf.quants as quants


KINDS = [
    ("F32", 0, 1, 4, "blk.0.ffn_gate_inp.weight", 1),
    ("F16", 1, 1, 2, "blk.1.ple_conv1d.weight", 1),
    ("BF16", 30, 1, 2, "blk.1.ple_key.weight", 1),
    ("Q8_0", 8, 32, 34, "blk.0.ssm_beta_alpha.weight", 1),
    ("Q4_K", 12, 256, 144, "blk.0.ffn_down_exps.weight", 1),
    ("Q5_K", 13, 256, 176, "blk.0.attn_qkv_gate.weight", 1),
    ("Q6_K", 14, 256, 210, "blk.0.hc_attn_up.weight", 1),
    ("IQ4_XS", 23, 256, 136, "blk.0.ffn_gate_exps.weight", 1),
    ("IQ4_NL", 20, 32, 18, "per_layer_token_embd.weight", 2),
]

ROWS = [0, 1, 7]


def find_shards(model_dir):
    files = sorted(f for f in os.listdir(model_dir) if f.endswith(".gguf"))
    if len(files) != 2:
        raise SystemExit(f"expected 2 gguf shards in {model_dir}, got {files}")
    return [os.path.join(model_dir, f) for f in files]


def load_index(shard_paths):
    index = {}
    for shard_no, path in enumerate(shard_paths, start=1):
        reader = gguf.GGUFReader(path, "r")
        for t in reader.tensors:
            index[t.name] = (shard_no, path, t)
    return index


def dequant_rows(raw, qtype, block_elems, block_bytes):
    if qtype == gguf.GGMLQuantizationType.F32:
        out = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    elif qtype == gguf.GGMLQuantizationType.F16:
        out = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    else:
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, block_bytes)
        cls = quants._type_traits[qtype]
        out = cls.dequantize_blocks(blocks)
        out = out.astype(np.float32).reshape(-1)
    return out.astype("<f4").tobytes()


def enc_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def build_gguf(path, arch, tensors):
    kvs = b""
    kvs += enc_str("general.architecture") + struct.pack("<I", 8) + enc_str(arch)
    kvs += enc_str("general.name") + struct.pack("<I", 8) + enc_str("qwen4fixture")
    descs = b""
    offset = 0
    payloads = []
    for name, ggml_type, dims, raw in tensors:
        offset = (offset + 31) // 32 * 32
        descs += enc_str(name)
        descs += struct.pack("<I", len(dims))
        for d in dims:
            descs += struct.pack("<Q", d)
        descs += struct.pack("<I", ggml_type)
        descs += struct.pack("<Q", offset)
        payloads.append((offset, raw))
        offset += len(raw)
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", 2)
    header_end = len(header) + len(kvs) + len(descs)
    data_offset = (header_end + 31) // 32 * 32
    body = bytearray()
    for off, raw in payloads:
        while len(body) < off:
            body.append(0)
        body += raw
    with open(path, "wb") as f:
        f.write(header)
        f.write(kvs)
        f.write(descs)
        while f.tell() < data_offset:
            f.write(b"\0")
        f.write(body)
        while f.tell() % 32 != 0:
            f.write(b"\0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("Q4B_MODEL_DIR") or os.path.expanduser("~/models/qwen4/UD-IQ4_XS"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "testdata"))
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(os.path.join(out_dir, "shards"), exist_ok=True)
    shard_paths = find_shards(args.model_dir)
    index = load_index(shard_paths)

    manifest = {"rows": ROWS, "kinds": []}
    raw_by_kind = {}
    meta_by_kind = {}
    for kind, gtype, be, bb, tensor_name, _shard_hint in KINDS:
        if tensor_name not in index:
            raise SystemExit(f"missing tensor {tensor_name}")
        shard_no, path, t = index[tensor_name]
        if int(t.tensor_type) != gtype:
            raise SystemExit(f"{tensor_name}: expected type {gtype}, got {int(t.tensor_type)}")
        ne0 = int(t.shape[0])
        if ne0 % be != 0:
            raise SystemExit(f"{tensor_name}: ne0 {ne0} not multiple of {be}")
        row_bytes = ne0 // be * bb
        rows = []
        with open(path, "rb") as f:
            for r in ROWS:
                off = int(t.data_offset) + r * row_bytes
                f.seek(off)
                rows.append(f.read(row_bytes))
        raw = b"".join(rows)
        expected = dequant_rows(raw, gguf.GGMLQuantizationType(gtype), be, bb)
        raw_name = kind.lower() + ".raw"
        f32_name = kind.lower() + ".f32"
        with open(os.path.join(out_dir, raw_name), "wb") as f:
            f.write(raw)
        with open(os.path.join(out_dir, f32_name), "wb") as f:
            f.write(expected)
        manifest["kinds"].append({
            "kind": kind,
            "ggml_type": gtype,
            "tensor": tensor_name,
            "shard": shard_no,
            "ne0": ne0,
            "nrows": len(ROWS),
            "row_indices": ROWS,
            "block_elems": be,
            "block_bytes": bb,
            "row_bytes": row_bytes,
            "raw_file": raw_name,
            "f32_file": f32_name,
        })
        raw_by_kind[kind] = raw
        meta_by_kind[kind] = (tensor_name, gtype, ne0, row_bytes)

    manifest["shards"] = [
        {"name": "fixture-00001-of-00002.gguf", "tensors": [
            {"name": "blk.0.ffn_down_exps.weight", "kind": "Q4_K", "ne0": 512, "rows": 3},
            {"name": "blk.0.ssm_beta_alpha.weight", "kind": "Q8_0", "ne0": 2048, "rows": 3},
            {"name": "blk.1.ple_conv1d.weight", "kind": "F16", "ne0": 4, "rows": 3},
            {"name": "blk.0.hc_attn_up.weight", "kind": "Q6_K", "ne0": 256, "rows": 3},
        ]},
        {"name": "fixture-00002-of-00002.gguf", "tensors": [
            {"name": "per_layer_token_embd.weight", "kind": "IQ4_NL", "ne0": 128, "rows": 3},
        ]},
    ]

    by_name = {tensor_name: (kind, gtype, ne0) for kind, gtype, be, bb, tensor_name, _ in KINDS}
    shard1 = []
    for e in manifest["shards"][0]["tensors"]:
        _kind, gtype, _ne0 = by_name[e["name"]]
        shard1.append((e["name"], gtype, [e["ne0"], e["rows"]], raw_by_kind[e["kind"]]))
    shard2 = []
    for e in manifest["shards"][1]["tensors"]:
        _kind, gtype, _ne0 = by_name[e["name"]]
        shard2.append((e["name"], gtype, [e["ne0"], e["rows"]], raw_by_kind[e["kind"]]))
    build_gguf(os.path.join(out_dir, "shards", manifest["shards"][0]["name"]), "qwen4fixture", shard1)
    build_gguf(os.path.join(out_dir, "shards", manifest["shards"][1]["name"]), "qwen4fixture", shard2)

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    total_raw = sum(os.path.getsize(os.path.join(out_dir, k["raw_file"])) for k in manifest["kinds"])
    total_f32 = sum(os.path.getsize(os.path.join(out_dir, k["f32_file"])) for k in manifest["kinds"])
    print(f"wrote {len(manifest['kinds'])} kinds, {total_raw} raw bytes, {total_f32} f32 bytes to {out_dir}")


if __name__ == "__main__":
    main()
