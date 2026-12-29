#!/usr/bin/env python3
"""Merge repeated qwen4blood bench.py passes into a best-of matrix.

Usage: merge_bench.py --out docs/bench-results.json --md-out docs/bench-results.md \
    --fixture tests/ref/gen_prompt_seq.json pass1.json pass2.json ... [srv.json]
Gen rows are keyed by (build, budget_mb, prompt_tokens_requested, n) and keep the row with
the smallest gen_ms; server rows are keyed by (build, budget_mb, port, requests, gen_tokens)
and keep the smallest mean_latency_ms. The merged JSON keeps the bench.py shape, with an
extra `build` field ("native" when the command mentions native) on every row.
"""
import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench


def build_of(cmd):
    return "native" if "native" in (cmd or "") else "default"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--md-out", required=True)
    ap.add_argument("--fixture", default=os.path.join(os.path.dirname(HERE), "tests", "ref", "gen_prompt_seq.json"))
    ap.add_argument("--tag", default="best-of-passes")
    ap.add_argument("--title", default="qwen4blood benchmark results")
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    gen = {}
    srv = {}
    meta = {}
    for path in args.files:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
        meta.setdefault("engine_dir", res.get("engine_dir"))
        meta.setdefault("command", res.get("command"))
        meta.setdefault("host", res.get("host"))
        for r in res.get("gen") or []:
            if not r.get("ok"):
                continue
            r = dict(r)
            r["build"] = build_of(r.get("cmd"))
            k = (r["build"], r.get("budget_mb"), r.get("prompt_tokens_requested"), r.get("n"))
            if k not in gen or (r.get("gen_ms") or 1e18) < (gen[k].get("gen_ms") or 1e18):
                gen[k] = r
        for r in res.get("server") or []:
            if not r.get("ok"):
                continue
            r = dict(r)
            r["build"] = build_of(r.get("cmd"))
            k = (r["build"], r.get("budget_mb"), r.get("port"), r.get("requests"), r.get("gen_tokens"))
            if k not in srv or (r.get("mean_latency_ms") or 1e18) < (srv[k].get("mean_latency_ms") or 1e18):
                srv[k] = r
    order = {"auto": 0, "2400": 1, "4096": 2, "6144": 3, "7200": 4, "0": 5, "768": 6}
    def _bkey(b):
        s = str(b)
        return order.get(s, 99) if s in order else (b if isinstance(b, int) else 99)
    def bk(r):
        b = r.get("budget_mb")
        return (0 if r.get("build") == "default" else 1,
                _bkey(b),
                r.get("prompt_tokens_requested") or 0,
                r.get("n") or 0)
    grown = sorted(gen.values(), key=bk)
    srows = sorted(srv.values(), key=lambda r: (0 if r.get("build") == "default" else 1,
                                                _bkey(r.get("budget_mb"))))
    merged = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": meta.get("host"),
        "engine_dir": meta.get("engine_dir"),
        "command": meta.get("command"),
        "fixture": args.fixture,
        "tag": args.tag,
        "gen": grown,
        "server": srows,
    }
    bench._write_json(args.out, merged)
    ref = bench.load_fixture(args.fixture)
    lines = ["# " + args.title, "",
             "- generated_at: %s" % merged["generated_at"],
             "- host: %s" % merged["host"],
             "- engine dir: `%s`" % merged["engine_dir"],
             "- oracle fixture: `%s`" % merged["fixture"],
             "- tag: %s (best row per cell over repeated bench.py passes)" % merged["tag"],
             "- seq-oracle = greedy ids vs `tests/ref/gen_prompt_seq.json` (5-token prompt, n=16)", ""]
    lines += ["### gen (`qwen4blood gen --greedy --stats -n 16`)", "",
              "| build | gpu-mb | prompt tokens | gen ms | prefill ms | prefill ms/tok | prefill tok/s | decode ms | decode ms/tok | decode tok/s | ms/token | tok/s | gpu MiB | load ms | wall ms | seq-oracle |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in grown:
        cells = [r["build"], r.get("budget_mb"), r.get("prompt_tokens"), "%.1f" % r["gen_ms"],
                 bench._fmt(r.get("prefill_ms")), bench._fmt(r.get("prefill_ms_per_token"), "%.2f"),
                 bench._fmt(r.get("prefill_tok_per_s"), "%.2f"), bench._fmt(r.get("decode_ms")),
                 bench._fmt(r.get("decode_ms_per_token"), "%.2f"), bench._fmt(r.get("decode_tok_per_s"), "%.2f"),
                 "%.2f" % r["ms_per_token"], "%.2f" % r["tok_per_s"], "%.1f" % r["gpu_mib"],
                 "%.1f" % r["load_ms"], "%.1f" % r["wall_ms"], bench._seq_oracle_cell(r, ref)]
        lines.append("| " + " | ".join(bench._md(c) for c in cells) + " |")
    if srows:
        lines += ["", "### server (`qwen4blood serve --port 8099`, greedy `/v1/completions`)", "",
                  "| build | gpu-mb | startup ms | requests | gen tok/req | mean ms | p50 ms | ms/token | tok/s |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in srows:
            lines.append("| %s | %s | %.1f | %d | %s | %.1f | %.1f | %.2f | %.2f |" % (
                r["build"], r["budget_mb"], r["startup_ms"], r["responses_ok"], r["gen_tokens"],
                r["mean_latency_ms"], r["median_latency_ms"],
                r["ms_per_token"] or 0.0, r["tok_per_s"] or 0.0))
    with open(args.md_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("[merge] wrote %s and %s (%d gen rows, %d server rows)" % (args.out, args.md_out, len(grown), len(srows)))


if __name__ == "__main__":
    main()
