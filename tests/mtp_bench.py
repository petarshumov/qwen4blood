#!/usr/bin/env python3
"""Benchmark MTP speculative decode against sequential and lookup baselines.

Interleaves modes per repetition on the shared GPU lock, parses --stats
counters (mtp_*, lookup_*, gen_ms) and writes a JSON payload.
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
    "lookup_prefill_ms", "lookup_acc_pos",
    "mtp_k", "mtp_vocab", "mtp_rounds", "mtp_drafted", "mtp_accepted",
    "mtp_accept_rate", "mtp_acc_pos", "mtp_steps", "mtp_prefill_ms",
    "mtp_draft_ms", "mtp_verify_ms", "mtp_verify_tokens", "mtp_rewind_ms",
    "mtp_repair_ms", "mtp_fallback_tokens", "mtp_draft_margin",
    "mtp_draft_margin_min", "mtp_draft_margin0",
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
        if s.startswith("[") and s.endswith("]") and ":" not in s:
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


def num(stats, key, as_int=False):
    if key not in stats:
        return None
    try:
        f = float(stats[key])
        return int(f) if as_int else f
    except Exception:
        return stats[key]


def run_one(cfg, prompt_file, n, mode, lock_path):
    cmd = list(cfg["cmd"])
    cmd += ["gen", "--prompt-file", prompt_file, "-n", str(n), "--greedy", "--stats"]
    extra = list(mode["args"])
    if "--gpu-mb" not in extra and cfg["budget"] != "auto":
        extra += ["--gpu-mb", cfg["budget"]]
    cmd += extra
    row = {"mode": mode["name"], "args": extra}
    with Lock(lock_path) as lk:
        t0 = time.perf_counter()
        try:
            p = subprocess.run(
                cmd, cwd=cfg["engine_dir"], capture_output=True, text=True,
                timeout=cfg["timeout"], env=cfg["env"],
            )
        except subprocess.TimeoutExpired:
            row["lock_wait_ms"] = round(lk.wait_ms, 1)
            row["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            row["ok"] = False
            row["error"] = "timeout"
            return row
        wall_ms = (time.perf_counter() - t0) * 1000.0
    row["lock_wait_ms"] = round(lk.wait_ms, 1)
    row["wall_ms"] = round(wall_ms, 1)
    if p.returncode != 0:
        row["ok"] = False
        row["rc"] = p.returncode
        row["error"] = (p.stderr or p.stdout)[-400:]
        return row
    stats, ids = parse_out(p.stdout)
    row["ok"] = stats.get("gen_ms") is not None and ids is not None
    for key in STAT_KEYS:
        if key in stats:
            if key.endswith("_pos"):
                row[key] = stats[key]
            elif key in ("prompt_tokens", "generated_tokens", "lookup_k",
                         "lookup_rounds", "lookup_drafted", "lookup_accepted",
                         "lookup_verify_tokens", "lookup_decode_steps",
                         "mtp_k", "mtp_vocab", "mtp_rounds", "mtp_drafted",
                         "mtp_accepted", "mtp_steps", "mtp_verify_tokens",
                         "mtp_fallback_tokens"):
                row[key] = num(stats, key, True)
            else:
                row[key] = num(stats, key)
    row["ids"] = ids
    return row


def default_modes():
    return [
        {"name": "base", "args": ["--no-lookup"]},
        {"name": "lookup", "args": ["--lookup", "--lookup-k", "6"]},
        {"name": "mtp1", "args": ["--mtp", "--mtp-k", "1", "--no-lookup"]},
        {"name": "mtp2", "args": ["--mtp", "--mtp-k", "2", "--no-lookup"]},
        {"name": "mtp3", "args": ["--mtp", "--mtp-k", "3", "--no-lookup"]},
        {"name": "mtp4", "args": ["--mtp", "--mtp-k", "4", "--no-lookup"]},
    ]


def parse_modes(text):
    if not text:
        return default_modes()
    out = []
    for spec in text.split(";"):
        spec = spec.strip()
        if not spec:
            continue
        name, _, rest = spec.partition("=")
        args = rest.split() if rest else []
        out.append({"name": name.strip(), "args": args})
    return out


def median(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-dir", default=os.path.join(REPO_ROOT, "engine"))
    ap.add_argument("--cmd", default="./qwen4blood", help="engine binary relative to engine-dir")
    ap.add_argument("--native", action="store_true", help="use run-native env/taskset")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--budget", default="auto")
    ap.add_argument("--lock", default="/tmp/qwen4blood-gpu.lock")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--prompts", default="", help="comma list")
    ap.add_argument("--modes", default="", help="name=args;name=args")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    env = dict(os.environ)
    cmd = [args.cmd]
    if args.native:
        env.setdefault("GLIBC_TUNABLES", "glibc.malloc.hugetlb=1")
        env.setdefault("BLOOD_THREADS", "8")
        cmd = ["taskset", "-c", env.get("Q4B_CPUS", "0-7"), args.cmd]
    cfg = {
        "engine_dir": args.engine_dir,
        "cmd": cmd,
        "env": env,
        "budget": args.budget,
        "timeout": args.timeout,
    }
    modes = parse_modes(args.modes)
    prompts = PROMPTS
    if args.prompts:
        wanted = set(args.prompts.split(","))
        prompts = [p for p in prompts if p[0] in wanted]
    tmpdir = tempfile.mkdtemp(prefix="q4b-mtp-")
    results = {}
    for name, text in prompts:
        pf = os.path.join(tmpdir, name + ".txt")
        with open(pf, "w", encoding="utf-8") as f:
            f.write(text)
        per = {m["name"]: [] for m in modes}
        for rep in range(args.reps):
            order = modes if rep % 2 == 0 else list(reversed(modes))
            for mode in order:
                row = run_one(cfg, pf, args.n, mode, args.lock)
                row["rep"] = rep
                per[mode["name"]].append(row)
        summary = {"name": name, "prompt": text, "runs": per}
        for mode in modes:
            mn = mode["name"]
            ok = [r for r in per[mn] if r.get("ok")]
            entry = {
                "gen_ms": median([r.get("gen_ms") for r in ok]),
                "wall_ms": median([r.get("wall_ms") for r in ok]),
                "decode_ms": median([r.get("decode_ms") for r in ok]),
                "prefill_ms": median([r.get("prefill_ms") for r in ok]),
                "prompt_tokens": ok[0].get("prompt_tokens") if ok else 0,
                "generated_tokens": ok[0].get("generated_tokens") if ok else 0,
            }
            for key in (
                "lookup_rounds", "lookup_drafted", "lookup_accepted",
                "lookup_verify_tokens", "lookup_decode_steps", "lookup_draft_ms",
                "lookup_verify_ms", "lookup_rewind_ms", "lookup_acc_pos",
                "mtp_rounds", "mtp_drafted", "mtp_accepted", "mtp_steps",
                "mtp_verify_tokens", "mtp_fallback_tokens", "mtp_draft_margin",
                "mtp_draft_margin_min", "mtp_acc_pos", "mtp_draft_margin0",
            ):
                if ok and key in ok[0]:
                    if key.endswith("_pos"):
                        entry[key] = ok[0][key]
                    else:
                        entry[key] = median([r.get(key) for r in ok])
            for key in ("mtp_prefill_ms", "mtp_draft_ms", "mtp_verify_ms",
                        "mtp_rewind_ms", "mtp_repair_ms"):
                if ok and any(key in r for r in ok):
                    entry[key] = median([r.get(key) for r in ok if key in r])
            entry["ids"] = ok[0].get("ids") if ok else None
            entry["ok"] = len(ok)
            summary[mn] = entry
        base = summary[modes[0]["name"]]
        for mode in modes:
            mn = mode["name"]
            ent = summary[mn]
            if ent["gen_ms"] is not None and base["gen_ms"]:
                ent["delta_ms"] = round(ent["gen_ms"] - base["gen_ms"], 2)
                ent["delta_pct"] = round(100.0 * ent["delta_ms"] / base["gen_ms"], 2)
                ent["ids_match"] = (base["ids"] is not None and ent["ids"] is not None and base["ids"] == ent["ids"])
        results[name] = summary
        line = "%-8s pt=%2d" % (name, base["prompt_tokens"] or 0)
        for mode in modes:
            mn = mode["name"]
            ent = summary[mn]
            line += " | %s %7.1f (%+5.1f%%) ids=%s" % (
                mn, ent["gen_ms"] or 0.0,
                ent.get("delta_pct", 0.0) if mn != modes[0]["name"] else 0.0,
                "match" if ent.get("ids_match", True) else "DIFF",
            )
        print(line, flush=True)
        for mode in modes:
            mn = mode["name"]
            ent = summary[mn]
            if mn.startswith("mtp"):
                print(
                    "  %s rounds=%s drafted=%s acc=%s rate=%.3f pos=%s steps=%s "
                    "fallback=%s pf=%.1f draft=%.1f verify=%.1f/%s rewind=%.1f repair=%.1f margin=%s"
                    % (
                        mn, ent.get("mtp_rounds"), ent.get("mtp_drafted"),
                        ent.get("mtp_accepted"),
                        (ent.get("mtp_accepted", 0) / ent["mtp_drafted"])
                        if ent.get("mtp_drafted") else 0.0,
                        ent.get("mtp_acc_pos"), ent.get("mtp_steps"),
                        ent.get("mtp_fallback_tokens"),
                        ent.get("mtp_prefill_ms") or 0.0,
                        ent.get("mtp_draft_ms") or 0.0,
                        ent.get("mtp_verify_ms") or 0.0,
                        ent.get("mtp_verify_tokens"),
                        ent.get("mtp_rewind_ms") or 0.0,
                        ent.get("mtp_repair_ms") or 0.0,
                        ent.get("mtp_draft_margin"),
                    ),
                    flush=True,
                )
            elif mn == "lookup":
                print(
                    "  lookup rounds=%s drafted=%s acc=%s verify=%s steps=%s draft_ms=%.3f"
                    % (
                        ent.get("lookup_rounds"), ent.get("lookup_drafted"),
                        ent.get("lookup_accepted"), ent.get("lookup_verify_tokens"),
                        ent.get("lookup_decode_steps"), ent.get("lookup_draft_ms") or 0.0,
                    ),
                    flush=True,
                )
    payload = {
        "n": args.n,
        "reps": args.reps,
        "budget": args.budget,
        "native": args.native,
        "modes": modes,
        "results": results,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
