#!/usr/bin/env python3
"""Summarize GGUF tensors by tensor suffix (count, types, shapes, bytes, shards).

Source is either the two real GGUF shards (needs gguf-py on PYTHONPATH) or the
pre-dumped docs/tensors-raw.txt table:

  PYTHONPATH=${Q4B_GGUF_PY:?set Q4B_GGUF_PY to llama.cpp/gguf-py} python3 tools/dump_manifest.py \
      --shards ${Q4B_MODEL_DIR:-$HOME/models/qwen4/UD-IQ4_XS} --out docs/tensor-manifest.md
  python3 tools/dump_manifest.py --tensors docs/tensors-raw.txt --out docs/tensor-manifest.md
"""
import argparse
import collections
import os
import re


def suffix_of(name):
    m = re.match(r"blk\.\d+\.(.+)$", name)
    if m:
        return m.group(1)
    m = re.match(r"nextn\.(.+)$", name)
    if m:
        return "nextn." + m.group(1)
    return name


def from_tensors_file(path):
    rows = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            shard, name, typ = p[0], p[1], p[2]
            size = int(p[-1])
            dims = p[3:-1]
            shape = [int(x) for x in re.findall(r"\d+", " ".join(dims))]
            rows.append((shard, name, typ, shape, size))
    return rows


def from_shards(model_dir):
    import sys
    if os.environ.get("Q4B_GGUF_PY") and os.environ["Q4B_GGUF_PY"] not in sys.path:
        sys.path.insert(0, os.environ["Q4B_GGUF_PY"])
    import gguf
    files = sorted(f for f in os.listdir(model_dir) if f.endswith(".gguf"))
    rows = []
    for i, fn in enumerate(files, start=1):
        reader = gguf.GGUFReader(os.path.join(model_dir, fn), "r")
        for t in reader.tensors:
            typ = gguf.GGMLQuantizationType(int(t.tensor_type)).name
            rows.append((f"s{i}", t.name, typ, [int(x) for x in t.shape], int(t.n_bytes)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tensors")
    src.add_argument("--shards")
    ap.add_argument("--out")
    args = ap.parse_args()
    rows = from_tensors_file(args.tensors) if args.tensors else from_shards(args.shards)

    groups = collections.defaultdict(lambda: {
        "count": 0,
        "types": collections.Counter(),
        "bytes": 0,
        "shapes": set(),
        "shards": set(),
        "layers": set(),
    })
    total_bytes = 0
    for shard, name, typ, shape, size in rows:
        s = suffix_of(name)
        g = groups[s]
        g["count"] += 1
        g["types"][typ] += 1
        g["bytes"] += size
        g["shapes"].add(tuple(shape))
        g["shards"].add(shard)
        m = re.match(r"blk\.(\d+)\.", name)
        if m:
            g["layers"].add(int(m.group(1)))
        total_bytes += size

    out = []
    out.append("# Tensor manifest (Qwen4-35B-A3B UD-IQ4_XS, 2 shards)")
    out.append("")
    out.append(f"Source: {args.shards if args.shards else args.tensors}. "
               f"Tensors: {len(rows)}. Total tensor payload: {total_bytes} bytes "
               f"({total_bytes / 1e9:.2f} GB). Grouped by tensor suffix (leading `blk.<n>.` stripped).")
    out.append("")
    out.append("| suffix | count | layers | types | shape(s) | shard(s) | bytes |")
    out.append("|---|---:|---:|---|---|---|---:|")
    for s in sorted(groups):
        g = groups[s]
        types = ", ".join(f"{k} x{v}" for k, v in sorted(g["types"].items()))
        shapes = ", ".join("[" + ",".join(str(d) for d in sh) + "]" for sh in sorted(g["shapes"]))
        shards = ",".join(sorted(g["shards"]))
        if g["layers"]:
            layers = f"{min(g['layers'])}-{max(g['layers'])}" if len(g["layers"]) > 1 else str(min(g["layers"]))
        else:
            layers = "-"
        out.append(f"| {s} | {g['count']} | {layers} | {types} | {shapes} | {shards} | {g['bytes']} |")
    out.append("")
    out.append("## Type totals")
    out.append("")
    out.append("| type | count | bytes |")
    out.append("|---|---:|---:|")
    tcount = collections.Counter()
    tbytes = collections.Counter()
    for _shard, _name, typ, _shape, size in rows:
        tcount[typ] += 1
        tbytes[typ] += size
    for typ in sorted(tcount):
        out.append(f"| {typ} | {tcount[typ]} | {tbytes[typ]} |")
    out.append("")
    out.append("## Shard totals")
    out.append("")
    out.append("| shard | count | bytes |")
    out.append("|---|---:|---:|")
    scount = collections.Counter()
    sbytes = collections.Counter()
    for shard, _name, _typ, _shape, size in rows:
        scount[shard] += 1
        sbytes[shard] += size
    for shard in sorted(scount):
        out.append(f"| {shard} | {scount[shard]} | {sbytes[shard]} |")
    out.append("")
    text = "\n".join(out)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"wrote {args.out}: {len(rows)} tensors, {len(groups)} suffixes")
    else:
        print(text)


if __name__ == "__main__":
    main()
