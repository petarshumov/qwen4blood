#!/usr/bin/env python3
"""Benchmark default greedy prompt-lookup against sequential greedy decode.

Runs a diverse prompt set (capital, fox, echo, code, list, random, long-word)
with --no-lookup (base) and default auto lookup, interleaved per repetition,
serialized on the shared GPU lock per engine subprocess.
"""
import argparse
import fcntl
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOX = "The quick brown fox jumps over the lazy dog. "
PROMPTS = [
    ("capital", "The capital of France is"),
    ("fox", FOX.strip()),
    ("echo3", (FOX * 3).strip()),
    (
        "code",
        "def add(a, b):\n"
        "    return a + b\n\n"
        "def sub(a, b):\n"
        "    return a - b\n\n"
        "def mul(a, b):\n"
        "    return a * b\n\n"
        "def add(a, b):\n"
        "    return a + b\n",
    ),
    (
        "list",
        "The planets in order are Mercury, Venus, Earth, Mars, Jupiter, "
        "Saturn, Uranus, and Neptune. The planets in order are Mercury, "
        "Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune.",
    ),
    (
        "random",
        "Purple elephants juggle marmalade while three accountants debate "
        "the weather in Lisbon during a power outage.",
    ),
    (
        "longword",
        "Supercalifragilisticexpialidocious antidisestablishmentarianism "
        "pneumonoultramicroscopicsilicovolcanoconiosis "
        "floccinaucinihilipilification.",
    ),
]
STAT_KEYS = (
    "load_ms", "gen_ms", "prefill_ms", "prefill_tok_per_s", "decode_ms",
    "prompt_tokens", "generated_tokens", "finish_reason", "tok_per_s",
    "lookup_k", "lookup_rounds", "lookup_drafted", "lookup_accepted",
    "lookup_accept_rate", "lookup_verify_tokens", "lookup_decode_steps",
    "lookup_draft_ms", "lookup_verify_ms", "lookup_rewind_ms",
)


class Lock:
    def __init__(self, path, enabled=True):
        self.path = path
        self.enabled = bool(enabled and path and path != "none")
        self.fd = None
        self.wait_ms = 0.0

    def __enter__(self):
        if self.enabled:
            t = time.perf_counter()
            self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o666)
            fcntl.flock(self.fd, fcntl.LOCK_EX)
            self.wait_ms = (time.perf_counter() - t) * 1000.0
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.fd = None
        return False


def parse_out(stdout):
    stats = {}
    ids = None
    for line in stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            try:
                v = json.loads(s)
                if isinstance(v, list) and all(isinstance(x, int) for x in v):
                    ids = v
                    continue
            except Exception:
                pass
        if ": " in s:
            k, v = s.split(": ", 1)
            if k in STAT_KEYS:
                stats[k] = v
    return stats, ids


def run_one(engine_dir, engine, prompt_file, n, mode, lock_path, timeout, budget="auto"):
    cmd = [
        engine, "gen", "--prompt-file", prompt_file, "-n", str(n),
        "--greedy", "--stats",
    ]
    if mode == "base":
        cmd.append("--no-lookup")
    if budget != "auto":
        cmd.extend(["--gpu-mb", str(budget)])
    row = {"mode": mode}
    with Lock(lock_path) as lk:
        t0 = time.perf_counter()
        p = subprocess.run(
            cmd, cwd=engine_dir, capture_output=True, text=True,
            timeout=timeout,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
    row["lock_wait_ms"] = round(lk.wait_ms, 1)
    row["wall_ms"] = round(wall_ms, 1)
    if p.returncode != 0:
        row["ok"] = False
        row["error"] = (p.stderr or p.stdout)[-400:]
        return row
    stats, ids = parse_out(p.stdout)
    row["ok"] = stats.get("gen_ms") is not None and ids is not None
    row["gen_ms"] = float(stats["gen_ms"]) if "gen_ms" in stats else None
    row["prompt_tokens"] = int(float(stats.get("prompt_tokens", 0)))
    row["generated_tokens"] = int(float(stats.get("generated_tokens", 0)))
    row["lookup_rounds"] = int(float(stats.get("lookup_rounds", 0)))
    row["lookup_drafted"] = int(float(stats.get("lookup_drafted", 0)))
    row["lookup_accepted"] = int(float(stats.get("lookup_accepted", 0)))
    row["lookup_verify_tokens"] = int(float(stats.get("lookup_verify_tokens", 0)))
    row["lookup_decode_steps"] = (
        int(float(stats["lookup_decode_steps"]))
        if "lookup_decode_steps" in stats
        else max(0, row["generated_tokens"] - 1)
    )
    row["lookup_draft_ms"] = (
        float(stats["lookup_draft_ms"]) if "lookup_draft_ms" in stats else 0.0
    )
    row["lookup_verify_ms"] = (
        float(stats["lookup_verify_ms"]) if "lookup_verify_ms" in stats else 0.0
    )
    row["prefill_ms"] = (
        float(stats["prefill_ms"]) if "prefill_ms" in stats else 0.0
    )
    row["ids"] = ids
    return row


def median(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-dir", default=os.path.join(REPO_ROOT, "engine"))
    ap.add_argument("--engine", default="./qwen4blood")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--budget", default="auto")
    ap.add_argument("--lock", default="/tmp/qwen4blood-gpu.lock")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    prompts = PROMPTS
    if args.only:
        wanted = set(args.only.split(","))
        prompts = [p for p in prompts if p[0] in wanted]
    tmpdir = tempfile.mkdtemp(prefix="q4b-lookup-")
    results = {}
    for name, text in prompts:
        pf = os.path.join(tmpdir, name + ".txt")
        with open(pf, "w", encoding="utf-8") as f:
            f.write(text)
        per = {"base": [], "lookup": []}
        for rep in range(args.reps):
            order = ("base", "lookup") if rep % 2 == 0 else ("lookup", "base")
            for mode in order:
                row = run_one(
                    args.engine_dir, args.engine, pf, args.n, mode,
                    args.lock, args.timeout, args.budget,
                )
                row["rep"] = rep
                per[mode].append(row)
        summary = {"name": name, "prompt": text, "runs": per}
        for mode in ("base", "lookup"):
            ok = [r for r in per[mode] if r.get("ok")]
            summary[mode] = {
                "gen_ms": median([r["gen_ms"] for r in ok]),
                "prompt_tokens": ok[0]["prompt_tokens"] if ok else 0,
                "generated_tokens": ok[0]["generated_tokens"] if ok else 0,
                "lookup_rounds": ok[0]["lookup_rounds"] if ok else 0,
                "lookup_drafted": ok[0]["lookup_drafted"] if ok else 0,
                "lookup_accepted": ok[0]["lookup_accepted"] if ok else 0,
                "lookup_verify_tokens": ok[0]["lookup_verify_tokens"] if ok else 0,
                "lookup_decode_steps": ok[0]["lookup_decode_steps"] if ok else 0,
                "lookup_draft_ms": ok[0]["lookup_draft_ms"] if ok else 0.0,
                "ids": ok[0]["ids"] if ok else None,
            }
        base = summary["base"]
        look = summary["lookup"]
        paired = []
        for rep in range(args.reps):
            rb = [r for r in per["base"] if r.get("rep") == rep and r.get("ok")]
            rl = [r for r in per["lookup"] if r.get("rep") == rep and r.get("ok")]
            if rb and rl:
                paired.append(rl[0]["gen_ms"] - rb[0]["gen_ms"])
        summary["paired_delta_ms"] = median(paired)
        summary["delta_ms"] = (
            round(look["gen_ms"] - base["gen_ms"], 2)
            if look["gen_ms"] is not None and base["gen_ms"] is not None else None
        )
        summary["delta_pct"] = (
            round(100.0 * (look["gen_ms"] - base["gen_ms"]) / base["gen_ms"], 2)
            if look["gen_ms"] is not None and base["gen_ms"] else None
        )
        summary["paired_delta_pct"] = (
            round(100.0 * summary["paired_delta_ms"] / base["gen_ms"], 2)
            if summary["paired_delta_ms"] is not None and base["gen_ms"] else None
        )
        summary["ids_match"] = (
            base["ids"] is not None and look["ids"] is not None and base["ids"] == look["ids"]
        )
        results[name] = summary
        print(
            "%-8s pt=%2d base=%7.1f lookup=%7.1f d=%+7.1f (%+5.1f%%) "
            "paird=%+7.1f (%+5.1f%%) rounds=%d drafted=%d acc=%d verify=%d "
            "steps=%d draft_ms=%.3f ids=%s"
            % (
                name, base["prompt_tokens"], base["gen_ms"] or 0.0,
                look["gen_ms"] or 0.0, summary["delta_ms"] or 0.0,
                summary["delta_pct"] or 0.0,
                summary["paired_delta_ms"] or 0.0,
                summary["paired_delta_pct"] or 0.0,
                look["lookup_rounds"],
                look["lookup_drafted"], look["lookup_accepted"],
                look["lookup_verify_tokens"], look["lookup_decode_steps"],
                look["lookup_draft_ms"],
                "match" if summary["ids_match"] else "DIFF",
            ),
            flush=True,
        )
    payload = {
        "n": args.n,
        "reps": args.reps,
        "budget": args.budget,
        "results": results,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
