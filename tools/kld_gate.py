#!/usr/bin/env python3
"""KLD / perplexity regression gate for qwen4blood.

Runs the `qwen4blood logits` subcommand and compares dumps with the metrics from
tools/kld_eval.py. Default checks (fast, about 4 s):

  llama5  engine CPU sequential prefill on the 5-token fixture prompt vs
          tests/ref/gen_prompt_seq.json (llama.cpp CPU f32 logits)
  cpu5    the same engine CPU dump vs the stored CPU-oracle fixture
          tests/ref/kld_cpu_oracle.f32 (drift guard, band 0.01 nats)
  gpu5    engine GPU (auto by default) vs the engine CPU oracle along the
          fixture's 16-token greedy continuation (17 teacher-forced positions)

The suggested regression band from docs/kld-eval.md is used for the
llama5/gpu5 checks: last-position KLD <= 0.10 nats, mean KLD <= 0.15 nats,
position-0 KLD <= 0.80 nats. --long adds the 214-token prompt
(tests/ref/kld_prompt.txt, continuation ids in tests/ref/kld_prompt.json) at
each budget in --long-budgets (default 2400; pass 2400,auto for the full
matrix). --long-dump prints the regenerated oracle/GPU dumps and sidecars.

Regeneration:
  tests/ref/kld_cpu_oracle.{f32,json}:
    qwen4blood logits --prompt "The capital of France is" --seq-prefill \\
      --gpu-mb 0 --top 10 --out tests/ref/kld_cpu_oracle.f32
  tests/ref/kld_prompt.json continuation ids:
    qwen4blood logits --prompt-file tests/ref/kld_prompt.txt --gpu-mb 0 -n 16 \\
      --out /tmp/kld_prompt_greedy.f32
    then copy continuation_ids / prompt_ids / prompt_tokens / n_vocab from the
    sidecar /tmp/kld_prompt_greedy.f32.json.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # GpuLock / json helper
import kld_eval

REPO_ROOT = os.path.dirname(HERE)
PROMPT5 = "The capital of France is"


def _now():
    return bench._now()


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sidecar_of(path):
    for cand in (path + ".json", os.path.splitext(path)[0] + ".json"):
        if os.path.exists(cand) and cand != path:
            try:
                return load_json(cand)
            except Exception:
                return None
    return None


def run_logits(args, cmdv, out_path, timeout):
    cmd = shlex.split(args.cmd) + cmdv + ["--out", out_path]
    p = subprocess.run(cmd, cwd=args.engine_dir, capture_output=True, text=True,
                       timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError("logits failed rc=%s: %s" % (
            p.returncode, (p.stderr or p.stdout).strip()[-400:]))
    return sidecar_of(out_path) or {}


def compare(ref_path, test_path, topk=10):
    ref_sc = sidecar_of(ref_path)
    test_sc = sidecar_of(test_path)
    nv = 0
    for sc in (test_sc, ref_sc):
        if sc and sc.get("n_vocab"):
            nv = int(sc["n_vocab"])
            break
    if nv == 0:
        nv = kld_eval.DEFAULT_N_VOCAB
    ref = kld_eval.load_dump(ref_path)
    test = kld_eval.load_dump(test_path)
    if len(ref) != len(test):
        raise RuntimeError("dump size mismatch: ref %d vs test %d floats" % (len(ref), len(test)))
    if len(ref) == 0 or len(ref) % nv != 0:
        raise RuntimeError("dump length %d is not a multiple of n_vocab %d" % (len(ref), nv))
    npos = len(ref) // nv
    per = [kld_eval.compare_position(ref[p * nv:(p + 1) * nv], test[p * nv:(p + 1) * nv], nv, topk)
           for p in range(npos)]
    import math
    mean_kld = sum(r["kld_nats"] for r in per) / npos
    mean_nll_ref = sum(r["nll_ref"] for r in per) / npos
    mean_nll_test = sum(r["nll_test"] for r in per) / npos
    return {
        "n_positions": npos,
        "top1_agree": sum(1 for r in per if r["top1_agree"]),
        "mean_kld": mean_kld,
        "pos0_kld": per[0]["kld_nats"],
        "last_kld": per[-1]["kld_nats"],
        "max_pos_kld": max(r["kld_nats"] for r in per),
        "ppl_ref": math.exp(mean_nll_ref),
        "ppl_test": math.exp(mean_nll_test),
        "ppl_ratio": math.exp(mean_nll_test) / math.exp(mean_nll_ref),
        "argmax_ref0": per[0]["ref_argmax"],
        "argmax_test0": per[0]["test_argmax"],
        "prompt_ids_match": None if not (ref_sc and test_sc) else
        (ref_sc.get("prompt_ids") == test_sc.get("prompt_ids")),
        "continuation_ids_match": None if not (ref_sc and test_sc) else
        (ref_sc.get("continuation_ids") == test_sc.get("continuation_ids")),
        "per_position": [{"kld_nats": r["kld_nats"], "top1_agree": r["top1_agree"],
                          "ref_argmax": r["ref_argmax"], "test_argmax": r["test_argmax"]}
                         for r in per],
    }


def evaluate(label, m, args, band_last=None, band_mean=None, band_pos0=None, require_cont=False):
    bl = args.band_last if band_last is None else band_last
    bm = args.band_mean if band_mean is None else band_mean
    bp = args.band_pos0 if band_pos0 is None else band_pos0
    ok = m["mean_kld"] <= bm and m["last_kld"] <= bl and m["pos0_kld"] <= bp
    if require_cont:
        if m["prompt_ids_match"] is False or m["continuation_ids_match"] is False:
            ok = False
    print("[kld] %s: positions=%d top1=%d/%d mean=%.6f pos0=%.6f last=%.6f max=%.6f "
          "ppl %.4f->%.4f ratio=%.6f -> %s" % (
              label, m["n_positions"], m["top1_agree"], m["n_positions"], m["mean_kld"],
              m["pos0_kld"], m["last_kld"], m["max_pos_kld"], m["ppl_ref"], m["ppl_test"],
              m["ppl_ratio"], "PASS" if ok else "FAIL"))
    if m["prompt_ids_match"] is False:
        print("  prompt_ids mismatch")
    if m["continuation_ids_match"] is False:
        print("  continuation_ids mismatch")
    m2 = dict(m)
    m2["label"] = label
    m2["ok"] = ok
    m2["band"] = {"last": bl, "mean": bm, "pos0": bp}
    return m2


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine-dir", default=os.path.join(REPO_ROOT, "engine"))
    ap.add_argument("--cmd", default="./qwen4blood")
    ap.add_argument("--fixture", default=os.path.join(REPO_ROOT, "tests", "ref", "gen_prompt_seq.json"))
    ap.add_argument("--cpu-fixture", default=os.path.join(REPO_ROOT, "tests", "ref", "kld_cpu_oracle.f32"))
    ap.add_argument("--budget", default="auto",
                    help="GPU budget for the 5-token check (default auto; int MiB or auto)")
    ap.add_argument("--long", action="store_true",
                    help="also gate the 214-token prompt vs the engine CPU oracle")
    ap.add_argument("--long-prompt", default=os.path.join(REPO_ROOT, "tests", "ref", "kld_prompt.txt"))
    ap.add_argument("--long-meta", default=os.path.join(REPO_ROOT, "tests", "ref", "kld_prompt.json"))
    ap.add_argument("--long-budgets", default="2400",
                    help="comma list of budgets for --long (default 2400; auto is the GPU-expert path)")
    ap.add_argument("--band-last", type=float, default=0.10)
    ap.add_argument("--band-mean", type=float, default=0.15)
    ap.add_argument("--band-pos0", type=float, default=0.80)
    ap.add_argument("--band-cpu-drift", type=float, default=0.01)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--lock", default=bench.DEFAULT_LOCK)
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--tmp-dir", default=None, help="keep dumps here (default temporary dir)")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    fixture = load_json(args.fixture)
    prompt5 = fixture["prompt"]
    greedy_ids = fixture["greedy_ids"]
    force = ",".join(str(x) for x in greedy_ids)
    fixture_logits = fixture.get("first_logits_file") or "gen_prompt_seq.logits.f32"
    fixture_dir = os.path.dirname(args.fixture)
    fixture_logits = os.path.join(fixture_dir, os.path.basename(fixture_logits))

    tmpdir = args.tmp_dir
    if tmpdir:
        os.makedirs(tmpdir, exist_ok=True)
    else:
        import tempfile
        tmpdir = tempfile.mkdtemp(prefix="q4b-kldgate-")

    checks = []
    locked = not (args.no_lock or args.lock in (None, "", "none"))
    try:
        with bench.GpuLock(args.lock, enabled=locked):
            # 1. engine CPU sequential prefill vs llama.cpp fixture
            out_llama5 = os.path.join(tmpdir, "llama5.f32")
            run_logits(args, ["logits", "--prompt", prompt5, "--seq-prefill",
                              "--gpu-mb", "0", "--top", str(args.top)], out_llama5, args.timeout)
            sc = sidecar_of(out_llama5) or {}
            if sc.get("prompt_ids") is not None and sc.get("prompt_ids") != fixture.get("prompt_ids"):
                print("[kld] llama5: prompt_ids mismatch")
            m = compare(fixture_logits, out_llama5, args.top)
            checks.append(evaluate("llama5", m, args))

            # 2. engine CPU dump vs stored CPU-oracle fixture (drift guard)
            if os.path.exists(args.cpu_fixture):
                m = compare(args.cpu_fixture, out_llama5, args.top)
                checks.append(evaluate("cpu5", m, args,
                                       band_last=args.band_cpu_drift,
                                       band_mean=args.band_cpu_drift,
                                       band_pos0=args.band_cpu_drift))
            else:
                print("[kld] cpu5: SKIP (missing %s)" % args.cpu_fixture)

            # 3. engine GPU vs engine CPU oracle on the 5-token prompt (17 positions)
            out_cpu17 = os.path.join(tmpdir, "cpu5_17.f32")
            run_logits(args, ["logits", "--prompt", prompt5, "--gpu-mb", "0",
                              "--force-ids", force, "--top", str(args.top)], out_cpu17, args.timeout)
            out_gpu17 = os.path.join(tmpdir, "gpu5_17.f32")
            bargs = [] if str(args.budget).strip() == "auto" else ["--gpu-mb", str(args.budget)]
            run_logits(args, ["logits", "--prompt", prompt5] + bargs +
                       ["--force-ids", force, "--top", str(args.top)], out_gpu17, args.timeout)
            m = compare(out_cpu17, out_gpu17, args.top)
            checks.append(evaluate("gpu5[%s]" % args.budget, m, args, require_cont=True))

            # 4. optional 214-token prompt checks
            if args.long:
                meta = load_json(args.long_meta)
                lforce = ",".join(str(x) for x in meta["continuation_ids"])
                out_cpul = os.path.join(tmpdir, "cpu214_17.f32")
                run_logits(args, ["logits", "--prompt-file", args.long_prompt, "--gpu-mb", "0",
                                  "--force-ids", lforce, "--top", str(args.top)], out_cpul, args.timeout)
                for b in args.long_budgets.split(","):
                    b = b.strip()
                    if not b:
                        continue
                    out_gpul = os.path.join(tmpdir, "gpu214_%s.f32" % b)
                    lbargs = [] if b == "auto" else ["--gpu-mb", b]
                    run_logits(args, ["logits", "--prompt-file", args.long_prompt] + lbargs +
                               ["--force-ids", lforce, "--top", str(args.top)], out_gpul, args.timeout)
                    m = compare(out_cpul, out_gpul, args.top)
                    checks.append(evaluate("gpu214[%s]" % b, m, args, require_cont=True))
    except Exception as e:
        print("[kld] ERROR: %r" % (e,))
        print("[kld] RESULT: FAIL")
        return 1

    ok_all = all(c["ok"] for c in checks)
    if args.tmp_dir is None:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
    report = {
        "generated_at": _now(),
        "engine_dir": args.engine_dir,
        "cmd": args.cmd,
        "fixture": args.fixture,
        "budget": args.budget,
        "long": args.long,
        "band": {"last": args.band_last, "mean": args.band_mean, "pos0": args.band_pos0},
        "ok": ok_all,
        "checks": checks,
    }
    if args.json_out:
        bench._write_json(args.json_out, report)
    print("[kld] RESULT: %s" % ("PASS" if ok_all else "FAIL"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
