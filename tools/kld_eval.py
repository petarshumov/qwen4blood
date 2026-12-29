#!/usr/bin/env python3
"""Compare two qwen4blood / llama.cpp logit dumps (raw little-endian f32).

Dump format: n_positions * n_vocab floats, position-major. A one-position dump is
one prompt forward; a multi-position dump is the prompt's positions (with
--positions all) or the final prompt position followed by one position per greedy
or forced continuation token (logits mode -n / --force-ids).

Metrics per position:
  - top-1 agreement (argmax ids) and top-k overlap
  - KLD(softmax(ref) || softmax(test)) in nats (and bits)
  - teacher-forced perplexity: token t_p = ref argmax at position p,
    NLL = -log softmax(logits)[t_p]; ppl = exp(mean NLL over positions)
Aggregate: top1 agreement rate, mean KLD, last-position KLD, ppl delta/ratio.

Reference default: the llama.cpp CPU f32 fixture tests/ref/gen_prompt_seq.json
(sequential prefill) when --ref is omitted or "llama" and --prompt is empty or
matches the fixture prompt.
"""
import argparse
import array
import json
import math
import os
import sys

DEFAULT_N_VOCAB = 248320
LN2 = math.log(2.0)

try:
    import numpy as _np
except Exception:
    _np = None


def repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_sidecar(path):
    for cand in (path + ".json", os.path.splitext(path)[0] + ".json"):
        if os.path.exists(cand) and cand != path:
            try:
                with open(cand, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return None
    return None


def resolve_fixture(args):
    ref_dir = args.ref_dir or os.path.join(repo_root(), "tests", "ref")
    fx_path = os.path.join(ref_dir, args.ref_fixture)
    with open(fx_path, encoding="utf-8") as f:
        fx = json.load(f)
    if args.prompt is not None and "prompt" in fx and fx["prompt"] != args.prompt:
        raise SystemExit(
            f"reference prompt mismatch: fixture has {fx['prompt']!r}, got {args.prompt!r}; "
            "pass an explicit --ref dump for a different prompt"
        )
    lf = fx.get("first_logits_file")
    if not lf:
        lf = os.path.join(ref_dir, "gen_prompt_seq.logits.f32")
    if not os.path.isabs(lf):
        cand = os.path.join(ref_dir, os.path.basename(lf))
        if os.path.exists(cand):
            lf = cand
        else:
            lf = os.path.join(repo_root(), lf)
    return lf, fx


def load_dump(path):
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            vals = [float(x) for x in json.load(f)]
        if _np is not None:
            return _np.asarray(vals, dtype=_np.float64)
        return vals
    raw = open(path, "rb").read()
    if len(raw) % 4 != 0:
        raise SystemExit(f"{path}: size {len(raw)} is not a multiple of 4 bytes")
    if _np is not None:
        return _np.fromfile(path, dtype="<f4").astype(_np.float64)
    arr = array.array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def softmax_np(x):
    m = float(_np.max(x))
    e = _np.exp(x - m)
    s = float(_np.sum(e))
    lse = m + math.log(s)
    logp = x - lse
    p = _np.exp(logp)
    return p, logp


def softmax_py(x):
    m = max(x)
    exps = []
    s = 0.0
    for v in x:
        e = math.exp(v - m)
        exps.append(e)
        s += e
    lse = m + math.log(s)
    p = [e / s for e in exps]
    logp = [v - lse for v in x]
    return p, logp


def topk_np(x, k):
    k = min(k, len(x))
    if k <= 0:
        return []
    idx = _np.argpartition(-x, k - 1)[:k]
    idx = idx[_np.argsort(-x[idx], kind="stable")]
    return [int(i) for i in idx]


def topk_py(x, k):
    import heapq

    k = min(k, len(x))
    best = heapq.nlargest(k, range(len(x)), key=lambda i: x[i])
    return [int(i) for i in best]


def compare_position(ref, test, nv, topk):
    if _np is not None:
        a = _np.asarray(ref, dtype=_np.float64)
        b = _np.asarray(test, dtype=_np.float64)
        ia = int(_np.argmax(a))
        ib = int(_np.argmax(b))
        pa, la = softmax_np(a)
        pb, lb = softmax_np(b)
        kld = float(_np.sum(pa * (la - lb)))
        diff = a - b
        max_abs = float(_np.max(_np.abs(diff)))
        rmse = float(_np.sqrt(_np.mean(diff * diff)))
        mean_abs = float(_np.mean(_np.abs(diff)))
        na = float(_np.dot(a, a))
        nb = float(_np.dot(b, b))
        dot = float(_np.dot(a, b))
        cos = dot / math.sqrt(na * nb) if na > 0.0 and nb > 0.0 else 0.0
        ta = topk_np(a, topk)
        tb = topk_np(b, topk)
        nll_ref = float(-la[ia])
        nll_test = float(-lb[ia])
    else:
        a = list(ref)
        b = list(test)
        ia = max(range(len(a)), key=lambda i: a[i])
        ib = max(range(len(b)), key=lambda i: b[i])
        pa, la = softmax_py(a)
        pb, lb = softmax_py(b)
        kld = 0.0
        max_abs = 0.0
        sum_abs = 0.0
        sum_sq = 0.0
        dot = 0.0
        na = 0.0
        nb = 0.0
        for i in range(len(a)):
            kld += pa[i] * (la[i] - lb[i])
            d = abs(a[i] - b[i])
            if d > max_abs:
                max_abs = d
            sum_abs += d
            sum_sq += d * d
            dot += a[i] * b[i]
            na += a[i] * a[i]
            nb += b[i] * b[i]
        mean_abs = sum_abs / len(a)
        rmse = math.sqrt(sum_sq / len(a))
        cos = dot / math.sqrt(na * nb) if na > 0.0 and nb > 0.0 else 0.0
        ta = topk_py(a, topk)
        tb = topk_py(b, topk)
        nll_ref = -la[ia]
        nll_test = -lb[ia]
    return {
        "ref_argmax": ia,
        "test_argmax": ib,
        "top1_agree": ia == ib,
        "kld_nats": kld,
        "kld_bits": kld / LN2,
        "nll_ref": nll_ref,
        "nll_test": nll_test,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rmse": rmse,
        "cosine": cos,
        "topk": topk,
        "topk_overlap": len(set(ta) & set(tb)),
        "ref_top": ta[: min(5, len(ta))],
        "test_top": tb[: min(5, len(tb))],
    }


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("paths", nargs="*", help="optional REF TEST (or TEST alone; ref defaults to llama fixture)")
    ap.add_argument("--ref", default=None, help="reference logits dump (.f32); 'llama' = tests/ref fixture")
    ap.add_argument("--test", default=None, help="engine logits dump (.f32)")
    ap.add_argument("--prompt", default=None, help="prompt text; verified against the llama fixture prompt")
    ap.add_argument("--ref-dir", default=None)
    ap.add_argument("--ref-fixture", default="gen_prompt_seq.json")
    ap.add_argument("--n-vocab", type=int, default=0)
    ap.add_argument("--top", type=int, default=10, help="top-k overlap size (default 10)")
    ap.add_argument("--label", default="")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    ref_path = args.ref
    test_path = args.test
    if len(args.paths) == 2:
        ref_path, test_path = args.paths
    elif len(args.paths) == 1:
        if test_path is not None:
            raise SystemExit("give TEST either positionally or via --test, not both")
        test_path = args.paths[0]
    elif len(args.paths) > 2:
        raise SystemExit("expected at most two positional paths: REF TEST")
    if test_path is None:
        raise SystemExit("missing engine logits dump (--test or positional TEST)")

    fixture = None
    if ref_path is None or ref_path == "llama":
        ref_path, fixture = resolve_fixture(args)
    if not os.path.exists(ref_path):
        raise SystemExit(f"reference dump not found: {ref_path}")
    if not os.path.exists(test_path):
        raise SystemExit(f"engine dump not found: {test_path}")

    ref_sc = load_sidecar(ref_path)
    test_sc = load_sidecar(test_path)
    nv = args.n_vocab
    if nv == 0:
        for sc in (test_sc, ref_sc, fixture):
            if sc and sc.get("n_vocab"):
                nv = int(sc["n_vocab"])
                break
    if nv == 0 and fixture and fixture.get("settings", {}).get("n_vocab"):
        nv = int(fixture["settings"]["n_vocab"])
    if nv == 0:
        nv = DEFAULT_N_VOCAB

    ref = load_dump(ref_path)
    test = load_dump(test_path)
    if len(ref) != len(test):
        raise SystemExit(f"dump size mismatch: ref {len(ref)} floats, test {len(test)} floats")
    if len(ref) == 0 or len(ref) % nv != 0:
        raise SystemExit(f"dump length {len(ref)} is not a positive multiple of n_vocab {nv}")
    npos = len(ref) // nv

    per_pos = []
    for p in range(npos):
        off = p * nv
        per_pos.append(compare_position(ref[off : off + nv], test[off : off + nv], nv, args.top))

    agree = sum(1 for r in per_pos if r["top1_agree"])
    mean_kld = sum(r["kld_nats"] for r in per_pos) / npos
    mean_kld_bits = sum(r["kld_bits"] for r in per_pos) / npos
    max_kld = max(r["kld_nats"] for r in per_pos)
    mean_nll_ref = sum(r["nll_ref"] for r in per_pos) / npos
    mean_nll_test = sum(r["nll_test"] for r in per_pos) / npos
    ppl_ref = math.exp(mean_nll_ref)
    ppl_test = math.exp(mean_nll_test)
    last = per_pos[-1]

    ref_ids = [r["ref_argmax"] for r in per_pos]
    test_ids = [r["test_argmax"] for r in per_pos]
    first_argmax_diff = first_diff(ref_ids, test_ids)
    prompt_ids_match = None
    if ref_sc and test_sc and "prompt_ids" in ref_sc and "prompt_ids" in test_sc:
        prompt_ids_match = ref_sc["prompt_ids"] == test_sc["prompt_ids"]
    cont_match = None
    if ref_sc and test_sc and "continuation_ids" in ref_sc and "continuation_ids" in test_sc:
        cont_match = ref_sc["continuation_ids"] == test_sc["continuation_ids"]

    out = {
        "label": args.label,
        "ref": ref_path,
        "test": test_path,
        "n_vocab": nv,
        "n_positions": npos,
        "topk": args.top,
        "top1_agreement": agree,
        "top1_agreement_rate": agree / npos,
        "top1_all_agree": agree == npos,
        "argmax_ref": ref_ids,
        "argmax_test": test_ids,
        "first_argmax_diff": first_argmax_diff,
        "mean_kld_nats": mean_kld,
        "mean_kld_bits": mean_kld_bits,
        "last_position_kld_nats": last["kld_nats"],
        "last_position_kld_bits": last["kld_bits"],
        "max_position_kld_nats": max_kld,
        "mean_nll_ref": mean_nll_ref,
        "mean_nll_test": mean_nll_test,
        "ppl_ref": ppl_ref,
        "ppl_test": ppl_test,
        "ppl_delta": ppl_test - ppl_ref,
        "ppl_ratio": ppl_test / ppl_ref if ppl_ref > 0.0 else 0.0,
        "last_position_ppl_ref": math.exp(last["nll_ref"]),
        "last_position_ppl_test": math.exp(last["nll_test"]),
        "last_position": {
            k: last[k]
            for k in (
                "ref_argmax",
                "test_argmax",
                "top1_agree",
                "kld_nats",
                "kld_bits",
                "nll_ref",
                "nll_test",
                "max_abs",
                "mean_abs",
                "rmse",
                "cosine",
                "topk_overlap",
                "ref_top",
                "test_top",
            )
        },
        "prompt_ids_match": prompt_ids_match,
        "continuation_ids_match": cont_match,
        "ref_meta": ref_sc,
        "test_meta": test_sc,
        "per_position": per_pos,
    }

    print(f"ref: {ref_path}")
    print(f"test: {test_path}")
    print(f"vocab={nv} positions={npos} top{args.top}: top1 agree {agree}/{npos} "
          f"({100.0 * agree / npos:.1f}%)")
    if first_argmax_diff is not None:
        print(f"first argmax mismatch at position {first_argmax_diff}: "
              f"ref={ref_ids[first_argmax_diff]} test={test_ids[first_argmax_diff]}")
        print(f"argmax_ref:  {ref_ids}")
        print(f"argmax_test: {test_ids}")
    else:
        print(f"argmax ids:  {ref_ids}")
    print(f"KLD(ref||test): mean {mean_kld:.6e} nats ({mean_kld_bits:.6e} bits), "
          f"last-pos {last['kld_nats']:.6e} nats, max-pos {max_kld:.6e} nats")
    print(f"perplexity (teacher-forced argmax): ref {ppl_ref:.6f} test {ppl_test:.6f} "
          f"delta {ppl_test - ppl_ref:+.6e} ratio {ppl_test / ppl_ref:.8f}")
    print(f"last-position: ppl ref {math.exp(last['nll_ref']):.6f} test {math.exp(last['nll_test']):.6f} "
          f"max_abs {last['max_abs']:.4e} cosine {last['cosine']:.6f} top{args.top} overlap {last['topk_overlap']}")
    if prompt_ids_match is not None:
        print(f"prompt_ids_match: {prompt_ids_match}")
    if cont_match is not None:
        print(f"continuation_ids_match: {cont_match}")
    if test_sc:
        keys = ("positions", "gpu_bytes", "gpu_ms", "prefill_ms", "after_ms", "prompt_tokens")
        meta = ", ".join(f"{k}={test_sc.get(k)}" for k in keys if k in test_sc)
        if meta:
            print(f"test meta: {meta}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
