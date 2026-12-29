#!/usr/bin/env python3
"""qwen4blood benchmark and greedy-regression harness.

Modes:
  gen      run `qwen4blood gen ... --stats` over a (gpu-mb, prompt-token) matrix;
           records the prefill/decode split emitted by --stats (prefill_ms,
           decode_ms) alongside gen_ms
  server   start `qwen4blood serve` on a loopback port and time HTTP requests
  all      gen + server
  regress  compare `--gpu-mb` greedy ids against tests/ref/gen_prompt_seq.json

Budgets are integer MiB values (0, 768, 2400, 4096, 6144, 7200) or the literal
"auto" (run without --gpu-mb; the engine picks free VRAM - 768 MiB, cap 7200).
The default gen matrix is budgets auto,2400,4096,6144,7200 x prompt tokens
5,64,256 (gpu-mb 0 is skipped for prompt >= 192 tokens: CPU prefill is slow);
the default regress gate is --gpu-mb 0 against tests/ref/gen_prompt_seq.json.

Every GPU-touching process on the host shares one lock file
(/tmp/qwen4blood-gpu.lock). scripts/bench.sh and scripts/regress.sh take the
lock with the `flock` command and pass --lock none; running this file directly
uses fcntl.flock on the same path, so both paths serialize against each other.

Prompts are deterministic:
  5 tokens   "The capital of France is" (same prompt as the parity fixture)
  64 tokens  PROMPT_BLOCK * 3
  256 tokens PROMPT_BLOCK * 12 + " The end."
  512/1024/2052/4096  verbatim contents of tests/prompts/pN.txt (long-context rows)
  other N    " Paris" * N (one token per repeat, exact token count)
Token counts verified with `qwen4blood tok` on the host.

Gen runs pass --no-lookup by default so the benchmark covers the plain decode
path used by the round-5/6/7 baselines; pass --lookup to exercise the greedy
lookup default. Regress uses the same gen invocation.
"""
import argparse
import atexit
import ctypes
import datetime
import fcntl
import json
import os
import platform
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPT_5 = "The capital of France is"
PROMPT_BLOCK = ("The capital of France is Paris. The capital of Germany is Berlin. "
                "The capital of Italy is Rome. ")
PROMPTS = {
    5: PROMPT_5,
    64: PROMPT_BLOCK * 3,
    256: PROMPT_BLOCK * 12 + " The end.",
}
PROMPT_FILES = {
    512: os.path.join(REPO_ROOT, "tests", "prompts", "p512.txt"),
    1024: os.path.join(REPO_ROOT, "tests", "prompts", "p1024.txt"),
    2052: os.path.join(REPO_ROOT, "tests", "prompts", "p2052.txt"),
    4096: os.path.join(REPO_ROOT, "tests", "prompts", "p4096.txt"),
}
STAT_KEYS = ("load_ms", "gen_ms", "prefill_ms", "prefill_tok_per_s", "decode_ms",
             "prompt_bytes", "gpu_bytes", "prompt_tokens", "generated_tokens",
             "finish_reason", "tok_per_s")
DEFAULT_LOCK = "/tmp/qwen4blood-gpu.lock"
DEFAULT_GEN_BUDGETS = ("auto", 2400, 4096, 6144, 7200)
DEFAULT_PROMPT_TOKENS = (5, 64, 256)
_LIVE_CHILDREN = []


def _kill_live():
    for proc in list(_LIVE_CHILDREN):
        _stop_proc(proc)


atexit.register(_kill_live)


def _stop_proc(proc):
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
    if proc in _LIVE_CHILDREN:
        _LIVE_CHILDREN.remove(proc)


def _child_setup():
    os.setsid()
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGKILL, 0, 0, 0)
    except Exception:
        pass


def make_prompt(tokens):
    if tokens in PROMPTS:
        return PROMPTS[tokens]
    if tokens in PROMPT_FILES:
        with open(PROMPT_FILES[tokens], encoding="utf-8") as f:
            return f.read()
    return " Paris" * tokens


def parse_int_list(text, default):
    if text is None:
        return list(default)
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out


def parse_budget(tok):
    t = str(tok).strip()
    if t.lower() == "auto":
        return "auto"
    return int(t)


def parse_budget_list(text, default):
    if text is None:
        return list(default)
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(parse_budget(part))
    return out


def parse_matrix(text):
    pairs = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        b, p = part.split(":")
        pairs.append((parse_budget(b), int(p)))
    return pairs


def budget_args(budget):
    if budget == "auto" or budget is None:
        return []
    return ["--gpu-mb", str(budget)]


class GpuLock:
    def __init__(self, path, enabled=True):
        self.enabled = bool(enabled and path and path != "none")
        self.path = path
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


def _fallback_parse_ids(stdout):
    for line in reversed(stdout.strip().splitlines()):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                v = json.loads(s)
                if isinstance(v, list) and all(isinstance(x, int) for x in v):
                    return v
            except Exception:
                continue
    raise ValueError("no token ids in output")


def _load_parse_ids():
    try:
        sys.path.insert(0, os.path.join(REPO_ROOT, "tests"))
        import parity
        return parity.parse_ids
    except Exception:
        return _fallback_parse_ids


def _to_float(v):
    try:
        return float(v)
    except Exception:
        return None


def _to_int(v):
    f = _to_float(v)
    return int(f) if f is not None else None


def parse_gen_stdout(stdout, parse_ids):
    stats = {}
    ids = None
    text_lines = []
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
                continue
        text_lines.append(line)
    if ids is None:
        try:
            ids = parse_ids(stdout)
        except Exception:
            ids = None
    return stats, ids, "\n".join(text_lines).strip()


def run_gen(args, budget, prompt_tokens_req, n, tmpdir, parse_ids, prompt_text=None):
    prompt = prompt_text if prompt_text is not None else make_prompt(prompt_tokens_req)
    pf = os.path.join(tmpdir, "prompt_%s.txt" % ("fixture" if prompt_text is not None else prompt_tokens_req))
    with open(pf, "w", encoding="utf-8") as f:
        f.write(prompt)
    cmdv = shlex.split(args.cmd) + [
        "gen", "--prompt-file", pf, "-n", str(n), "--greedy", "--stats",
    ] + (["--no-lookup"] if not getattr(args, "lookup", False) else []) + budget_args(budget)
    cmd_s = " ".join(shlex.quote(c) for c in cmdv)
    row = {
        "budget_mb": budget,
        "prompt_tokens_requested": prompt_tokens_req,
        "n": n,
    }
    locked = not (args.no_lock or args.lock in (None, "", "none"))
    with GpuLock(args.lock, enabled=locked) as lk:
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmdv, cwd=args.engine_dir, capture_output=True,
                               text=True, timeout=args.gen_timeout)
        except subprocess.TimeoutExpired:
            row.update({"ok": False, "error": "timeout after %.0fs" % args.gen_timeout,
                        "cmd": cmd_s, "lock_wait_ms": round(lk.wait_ms, 3)})
            return row
        except Exception as e:
            row.update({"ok": False, "error": "spawn failed: %r" % (e,),
                        "cmd": cmd_s, "lock_wait_ms": round(lk.wait_ms, 3)})
            return row
        wall_ms = (time.perf_counter() - t0) * 1000.0
    row["lock_wait_ms"] = round(lk.wait_ms, 3)
    row["wall_ms"] = round(wall_ms, 3)
    row["cmd"] = cmd_s
    if p.returncode != 0:
        row.update({"ok": False, "returncode": p.returncode,
                    "error": (p.stderr or p.stdout)[-800:]})
        return row
    stats, ids, text = parse_gen_stdout(p.stdout, parse_ids)
    gen_ms = _to_float(stats.get("gen_ms"))
    gen_tokens = _to_int(stats.get("generated_tokens"))
    load_ms = _to_float(stats.get("load_ms"))
    gpu_bytes = _to_int(stats.get("gpu_bytes"))
    if gen_ms is None or gen_tokens is None:
        row.update({"ok": False, "error": "could not parse --stats output",
                    "stdout_tail": p.stdout[-800:]})
        return row
    tps = _to_float(stats.get("tok_per_s"))
    if tps is None and gen_ms > 0:
        tps = gen_tokens / (gen_ms / 1000.0)
    prompt_tokens = _to_int(stats.get("prompt_tokens"))
    prefill_ms = _to_float(stats.get("prefill_ms"))
    decode_ms = _to_float(stats.get("decode_ms"))
    prefill_tps = _to_float(stats.get("prefill_tok_per_s"))
    if prefill_tps is None and prefill_ms and prefill_ms > 0 and prompt_tokens:
        prefill_tps = prompt_tokens / (prefill_ms / 1000.0)
    decode_forwards = max(1, gen_tokens - 1) if gen_tokens else None
    row.update({
        "ok": True,
        "prompt_tokens": prompt_tokens,
        "prompt_bytes": _to_int(stats.get("prompt_bytes")),
        "generated_tokens": gen_tokens,
        "load_ms": round(load_ms, 3) if load_ms is not None else None,
        "gen_ms": round(gen_ms, 3),
        "ms_per_token": round(gen_ms / gen_tokens, 3) if gen_tokens else None,
        "tok_per_s": round(tps, 3) if tps is not None else None,
        "prefill_ms": round(prefill_ms, 3) if prefill_ms is not None else None,
        "prefill_ms_per_token": round(prefill_ms / prompt_tokens, 3)
        if prefill_ms is not None and prompt_tokens else None,
        "prefill_tok_per_s": round(prefill_tps, 3) if prefill_tps is not None else None,
        "decode_ms": round(decode_ms, 3) if decode_ms is not None else None,
        "decode_ms_per_token": round(decode_ms / gen_tokens, 3)
        if decode_ms is not None and gen_tokens else None,
        "decode_ms_per_forward": round(decode_ms / decode_forwards, 3)
        if decode_ms is not None and decode_forwards else None,
        "decode_tok_per_s": round(1000.0 * gen_tokens / decode_ms, 3)
        if decode_ms and decode_ms > 0 and gen_tokens else None,
        "gpu_bytes": gpu_bytes,
        "gpu_mib": round(gpu_bytes / 1048576.0, 1) if gpu_bytes is not None else None,
        "finish_reason": stats.get("finish_reason"),
        "ids": ids,
        "ids_count": len(ids) if ids is not None else None,
        "text": text[:500],
    })
    return row


def http_json(method, url, payload=None, timeout=60.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", "replace")
            lat = (time.perf_counter() - t0) * 1000.0
            try:
                j = json.loads(body) if body else None
            except Exception:
                j = None
            return {"ok": True, "status": r.status, "latency_ms": lat, "json": j,
                    "body": body[:1000]}
    except urllib.error.HTTPError as e:
        lat = (time.perf_counter() - t0) * 1000.0
        body = ""
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:
            pass
        return {"ok": False, "status": e.code, "latency_ms": lat, "error": "HTTP %s" % e.code,
                "body": body[:1000]}
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000.0
        return {"ok": False, "status": None, "latency_ms": lat, "error": repr(e)}


def port_open(host, port):
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except Exception:
        return False


def _summarize_completion(r):
    out = {"ok": bool(r.get("ok")), "latency_ms": round(r.get("latency_ms") or 0.0, 3)}
    if not r.get("ok"):
        out["error"] = r.get("error")
        return out
    j = r.get("json") or {}
    ch = (j.get("choices") or [{}])[0] if isinstance(j, dict) else {}
    usage = j.get("usage") or {} if isinstance(j, dict) else {}
    out.update({
        "prompt_tokens": _to_int(usage.get("prompt_tokens")),
        "completion_tokens": _to_int(usage.get("completion_tokens")) or 0,
        "finish_reason": ch.get("finish_reason"),
        "text": (ch.get("text") or "")[:500],
    })
    return out


def run_server_config(args, budget, tmpdir):
    prompt = make_prompt(args.server_prompt_tokens)
    base = "http://127.0.0.1:%d" % args.port
    row = {
        "kind": "server",
        "budget_mb": budget,
        "port": args.port,
        "requests": args.server_requests,
        "gen_tokens": args.server_gen_tokens,
        "prompt_tokens_requested": args.server_prompt_tokens,
    }
    if port_open("127.0.0.1", args.port):
        row.update({"ok": False, "error": "port %d already in use before start" % args.port})
        return row
    log_path = os.path.join(tmpdir, "serve_%s.log" % budget)
    lf = open(log_path, "w+", encoding="utf-8")
    cmdv = shlex.split(args.cmd) + ["serve", "--port", str(args.port)] + budget_args(budget)
    row["cmd"] = " ".join(shlex.quote(c) for c in cmdv)
    proc = None
    try:
        proc = subprocess.Popen(cmdv, cwd=args.engine_dir, stdout=lf,
                                stderr=subprocess.STDOUT, preexec_fn=_child_setup)
        _LIVE_CHILDREN.append(proc)
        t0 = time.perf_counter()
        ready = False
        last_err = ""
        deadline = t0 + args.server_start_timeout
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                break
            r = http_json("GET", base + "/health", timeout=1.0)
            if r.get("ok") and r.get("status") == 200:
                ready = True
                break
            last_err = r.get("error") or ""
            time.sleep(0.1)
        row["startup_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        if not ready:
            row.update({"ok": False,
                        "error": "server not ready within %.0fs (%s), rc=%s" % (
                            args.server_start_timeout, last_err, proc.poll())})
            return row

        ep = {}
        ep["health"] = http_json("GET", base + "/health", timeout=args.http_timeout)
        ep["models"] = http_json("GET", base + "/v1/models", timeout=args.http_timeout)
        ep["tokenize"] = http_json("POST", base + "/tokenize", {"content": prompt},
                                   timeout=args.http_timeout)
        row["endpoints"] = {}
        for k, v in ep.items():
            item = {"ok": bool(v.get("ok")), "status": v.get("status"),
                    "latency_ms": round(v.get("latency_ms") or 0.0, 3)}
            if k == "tokenize" and v.get("ok") and isinstance(v.get("json"), dict):
                item["tokens"] = len(v["json"].get("tokens") or [])
            if k == "models" and v.get("ok") and isinstance(v.get("json"), dict):
                item["ids"] = [m.get("id") for m in (v["json"].get("data") or [])]
            if not v.get("ok"):
                item["error"] = v.get("error")
            row["endpoints"][k] = item

        for _ in range(args.warmup):
            http_json("POST", base + "/v1/completions",
                      {"model": "qwen4-35b-a3b", "prompt": prompt,
                       "max_tokens": 2, "temperature": 0}, timeout=args.http_timeout)

        payload = {"model": "qwen4-35b-a3b", "prompt": prompt,
                   "max_tokens": args.server_gen_tokens, "temperature": 0}
        reqs = []
        for i in range(args.server_requests):
            r = http_json("POST", base + "/v1/completions", payload, timeout=args.http_timeout)
            item = _summarize_completion(r)
            item["index"] = i
            reqs.append(item)
        row["responses"] = reqs

        chat = http_json("POST", base + "/v1/chat/completions",
                         {"model": "qwen4-35b-a3b",
                          "messages": [{"role": "user",
                                        "content": "What is the capital of France?"}],
                          "max_tokens": 4, "temperature": 0},
                         timeout=args.http_timeout)
        chat_row = {"ok": bool(chat.get("ok")),
                    "latency_ms": round(chat.get("latency_ms") or 0.0, 3)}
        if chat.get("ok") and isinstance(chat.get("json"), dict):
            cj = chat["json"]
            cch = (cj.get("choices") or [{}])[0]
            cmsg = cch.get("message") or {}
            cusage = cj.get("usage") or {}
            chat_row.update({
                "prompt_tokens": _to_int(cusage.get("prompt_tokens")),
                "completion_tokens": _to_int(cusage.get("completion_tokens")),
                "finish_reason": cch.get("finish_reason"),
                "text": (cmsg.get("content") or "")[:500],
            })
        else:
            chat_row["error"] = chat.get("error")
        row["chat"] = chat_row

        ok_reqs = [x for x in reqs if x.get("ok")]
        lat = [x["latency_ms"] for x in ok_reqs]
        tok = sum(x.get("completion_tokens") or 0 for x in ok_reqs)
        total_ms = sum(lat)
        row["responses_ok"] = len(ok_reqs)
        row["ok"] = len(ok_reqs) == args.server_requests
        if lat:
            row["prompt_tokens"] = ok_reqs[0].get("prompt_tokens")
            row["mean_latency_ms"] = round(statistics.mean(lat), 3)
            row["median_latency_ms"] = round(statistics.median(lat), 3)
            row["min_latency_ms"] = round(min(lat), 3)
            row["max_latency_ms"] = round(max(lat), 3)
            row["total_latency_ms"] = round(total_ms, 3)
            row["total_completion_tokens"] = tok
            row["ms_per_token"] = round(total_ms / tok, 3) if tok else None
            row["tok_per_s"] = round(tok / (total_ms / 1000.0), 3) if total_ms > 0 else None
        return row
    except Exception as e:
        row.update({"ok": False, "error": "exception: %r" % (e,)})
        return row
    finally:
        _stop_proc(proc)
        try:
            lf.close()
        except Exception:
            pass
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                row["server_log"] = f.read()[-1000:]
        except Exception:
            pass


def _seq_oracle_cell(row, ref):
    if not ref or not row.get("ids"):
        return "-"
    rids = ref.get("greedy_ids") or []
    pids = ref.get("prompt_ids") or []
    ids = row["ids"]
    if row.get("prompt_tokens") != len(pids) or len(ids) != len(rids):
        return "-"
    matched = sum(1 for a, b in zip(rids, ids) if a == b)
    if matched == len(rids):
        return "%d/%d" % (matched, len(rids))
    fd = next((i for i, (a, b) in enumerate(zip(rids, ids)) if a != b), None)
    return "%d/%d diff@%s" % (matched, len(rids), fd)


def _md(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def _fmt(v, spec="%.1f"):
    return "-" if v is None else spec % v


def render_gen_md(rows, ref):
    lines = ["### gen (`qwen4blood gen --greedy --stats -n N`)", "",
             "| gpu-mb | prompt tokens | n | gen ms | prefill ms | prefill ms/tok | prefill tok/s | decode ms | decode ms/tok | decode tok/s | ms/token | tok/s | gpu MiB | load ms | wall ms | seq-oracle |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        if not r.get("ok"):
            lines.append("| %s | %s | %s | ERR | - | - | - | - | - | - | - | - | - | - | %s | %s |" % (
                r.get("budget_mb"), r.get("prompt_tokens_requested"), r.get("n"),
                _md(r.get("wall_ms", "-")), _md((r.get("error") or "")[:80])))
            continue
        cells = [
            r.get("budget_mb"), r.get("prompt_tokens"), r.get("n"),
            "%.1f" % r["gen_ms"],
            _fmt(r.get("prefill_ms")),
            _fmt(r.get("prefill_ms_per_token"), "%.2f"),
            _fmt(r.get("prefill_tok_per_s"), "%.2f"),
            _fmt(r.get("decode_ms")),
            _fmt(r.get("decode_ms_per_token"), "%.2f"),
            _fmt(r.get("decode_tok_per_s"), "%.2f"),
            "%.2f" % r["ms_per_token"], "%.2f" % r["tok_per_s"],
            "%.1f" % r["gpu_mib"], "%.1f" % r["load_ms"], "%.1f" % r["wall_ms"],
            _seq_oracle_cell(r, ref),
        ]
        lines.append("| " + " | ".join(_md(c) for c in cells) + " |")
    return lines


def render_server_md(rows):
    lines = ["### server (`qwen4blood serve --port 8099`, greedy `/v1/completions`)", "",
             "| gpu-mb | startup ms | requests | gen tok/req | mean ms | p50 ms | ms/token | tok/s |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if not r.get("ok"):
            lines.append("| %s | %s | %s | %s | ERR | - | - | %s |" % (
                r.get("budget_mb"), _md(r.get("startup_ms", "-")), r.get("requests"),
                r.get("gen_tokens"), _md((r.get("error") or "")[:80])))
            continue
        lines.append("| %s | %.1f | %d | %s | %.1f | %.1f | %.2f | %.2f |" % (
            r["budget_mb"], r["startup_ms"], r["responses_ok"], r["gen_tokens"],
            r["mean_latency_ms"], r["median_latency_ms"],
            r["ms_per_token"] or 0.0, r["tok_per_s"] or 0.0))
    detail = []
    for r in rows:
        for x in r.get("responses") or []:
            detail.append("| %s | %s | %.1f | %s | %s | %s |" % (
                r.get("budget_mb"), x.get("index"), x.get("latency_ms") or 0.0,
                x.get("completion_tokens", "-"), _md(x.get("finish_reason", "-")),
                _md((x.get("text") or "")[:40])))
    if detail:
        lines += ["", "| gpu-mb | req | latency ms | completion tokens | finish | text |",
                  "|---:|---:|---:|---:|---|---|"] + detail
    ep_rows = []
    for r in rows:
        for name, e in (r.get("endpoints") or {}).items():
            ep_rows.append("| %s | %s | %.1f | %s |" % (
                r.get("budget_mb"), name, e.get("latency_ms") or 0.0, e.get("status")))
        ch = r.get("chat")
        if ch:
            ep_rows.append("| %s | chat/completions | %.1f | %s |" % (
                r.get("budget_mb"), ch.get("latency_ms") or 0.0,
                "ok" if ch.get("ok") else (ch.get("error") or "ERR")))
    if ep_rows:
        lines += ["", "| gpu-mb | endpoint | latency ms | status |",
                  "|---:|---|---:|---|"] + ep_rows
    return lines


def render_md(res, ref):
    lines = ["# qwen4blood benchmark results", "",
             "- generated_at: %s" % res.get("generated_at"),
             "- host: %s" % res.get("host"),
             "- engine: `%s` (cwd engine dir)" % res.get("command"),
             "- oracle fixture: `%s`" % res.get("fixture"),
             "- seq-oracle = greedy ids vs `tests/ref/gen_prompt_seq.json` (5-token prompt, n=16)",
             "- prefill_ms/decode_ms come from `--stats`; decode_ms covers the n-1 decode forwards plus the first sample, decode ms/tok = decode_ms / generated_tokens", ""]
    lines += render_gen_md(res.get("gen") or [], ref)
    lines.append("")
    lines += render_server_md(res.get("server") or [])
    lines.append("")
    return lines


def merge_rows(old_rows, new_rows, key_fn):
    out = list(old_rows)
    index = {key_fn(r): i for i, r in enumerate(out)}
    for r in new_rows:
        k = key_fn(r)
        if k in index:
            out[index[k]] = r
        else:
            index[k] = len(out)
            out.append(r)
    return out


def load_fixture(path):
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def run_regress(args, parse_ids, tmpdir):
    ref = load_fixture(args.fixture)
    if not ref:
        print("[regress] FAIL: cannot read fixture %s" % args.fixture)
        return 1, {"ok": False, "error": "missing fixture", "fixture": args.fixture}
    prompt = ref["prompt"]
    ref_ids = ref["greedy_ids"]
    n = len(ref_ids)
    budgets = parse_int_list(args.budgets, [0])
    checks = []
    failures = 0
    for b in budgets:
        row = run_gen(args, b, len(ref.get("prompt_ids") or []), n, tmpdir,
                      parse_ids, prompt_text=prompt)
        check = {"budget_mb": b, "n": n, "expected_ids": ref_ids}
        if not row.get("ok"):
            check.update({"ok": False, "error": row.get("error")})
            failures += 1
            print("[regress] gpu-mb=%s: ERROR (%s)" % (b, (row.get("error") or "").splitlines()[0][:200]))
        else:
            got = row.get("ids") or []
            matched = sum(1 for a, x in zip(ref_ids, got) if a == x) if len(got) >= n else 0
            first_diff = next((i for i, (a, x) in enumerate(zip(ref_ids, got)) if a != x), None)
            ok = len(got) == n and matched == n
            if not ok:
                failures += 1
            check.update({
                "ok": ok,
                "got_ids": got,
                "matched": matched,
                "of": n,
                "first_diff": first_diff,
                "gen_ms": row.get("gen_ms"),
                "ms_per_token": row.get("ms_per_token"),
                "tok_per_s": row.get("tok_per_s"),
                "gpu_bytes": row.get("gpu_bytes"),
                "text": row.get("text"),
                "wall_ms": row.get("wall_ms"),
            })
            if ok:
                print("[regress] gpu-mb=%s: %d/%d greedy ids match -> PASS (gen_ms=%.1f)" % (
                    b, matched, n, row.get("gen_ms") or 0.0))
            else:
                print("[regress] gpu-mb=%s: %d/%d greedy ids match -> FAIL (first_diff=%s)" % (
                    b, matched, n, first_diff))
                print("  expected: %s" % ref_ids)
                print("  got:      %s" % got)
        checks.append(check)
    summary = {"ok": failures == 0, "budgets": checks, "fixture": args.fixture,
               "prompt": prompt, "prompt_ids": ref.get("prompt_ids")}
    print("[regress] RESULT: %s" % ("PASS" if failures == 0 else "FAIL"))
    return (0 if failures == 0 else 1), summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["gen", "server", "all", "regress"], default="all")
    ap.add_argument("--engine-dir", default=os.path.join(REPO_ROOT, "engine"))
    ap.add_argument("--cmd", default="./qwen4blood",
                    help="engine command prefix, shell-like string (default ./qwen4blood)")
    ap.add_argument("--fixture", default=os.path.join(REPO_ROOT, "tests", "ref", "gen_prompt_seq.json"))
    ap.add_argument("--budgets", default=None,
                    help="comma list of gpu-mb budgets, ints or 'auto' (mode gen default: auto,2400,4096,6144,7200; regress: 0)")
    ap.add_argument("--prompt-tokens", default=None,
                    help="comma list of prompt token lengths (default 5,64,256)")
    ap.add_argument("--matrix", default=None,
                    help="explicit budget:prompt pairs, e.g. 'auto:5,2400:64,6144:256'")
    ap.add_argument("-n", "--max-tokens", dest="n", type=int, default=16)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--server-budgets", default="auto,2400")
    ap.add_argument("--server-requests", type=int, default=6)
    ap.add_argument("--server-gen-tokens", type=int, default=8)
    ap.add_argument("--server-prompt-tokens", type=int, default=5)
    ap.add_argument("--server-start-timeout", type=float, default=180.0)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--gen-timeout", type=float, default=600.0)
    ap.add_argument("--http-timeout", type=float, default=300.0)
    ap.add_argument("--lock", default=DEFAULT_LOCK,
                    help="flock path (default %s; 'none' disables internal lock)" % DEFAULT_LOCK)
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--lookup", action="store_true",
                    help="leave greedy prompt lookup enabled (default: pass --no-lookup)")
    ap.add_argument("--out", default=None, help="JSON results output path")
    ap.add_argument("--md-out", default=None, help="markdown table output path")
    ap.add_argument("--append", action="store_true",
                    help="merge rows into an existing --out JSON before writing")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    parse_ids = _load_parse_ids()
    ref = load_fixture(args.fixture)
    tmpdir = tempfile.mkdtemp(prefix="q4b-bench-")
    try:
        if args.mode == "regress":
            if args.budgets is None:
                args.budgets = "0"
            rc, summary = run_regress(args, parse_ids, tmpdir)
            if args.out:
                payload = dict(summary)
                payload.update({"generated_at": _now(), "host": platform.node(),
                                "engine_dir": args.engine_dir, "command": args.cmd})
                _write_json(args.out, payload)
            return rc

        gen_rows = []
        server_rows = []
        if args.mode in ("gen", "all"):
            if args.matrix:
                pairs = parse_matrix(args.matrix)
            else:
                budgets = parse_budget_list(args.budgets, DEFAULT_GEN_BUDGETS)
                prompts = parse_int_list(args.prompt_tokens, DEFAULT_PROMPT_TOKENS)
                auto = args.budgets is None and args.prompt_tokens is None
                pairs = [(b, p) for b in budgets for p in prompts
                         if not (auto and b == 0 and p >= 192)]
                if auto and any(b == 0 and p >= 192 for b in budgets for p in prompts):
                    print("[bench] note: skipped gpu-mb 0 with prompt >= 192 tokens "
                          "(CPU prefill ~4+ min); pass --matrix 0:256 to include it")
            for budget, ptok in pairs:
                row = run_gen(args, budget, ptok, args.n, tmpdir, parse_ids)
                gen_rows.append(row)
                if row.get("ok"):
                    print("[bench] gen gpu-mb=%s prompt_tokens=%d n=%d: gen_ms=%.1f prefill_ms=%s decode_ms=%s ms/token=%.2f tok/s=%.2f gpu_mib=%.1f wall_ms=%.1f oracle=%s" % (
                        budget, ptok, args.n, row["gen_ms"],
                        _fmt(row.get("prefill_ms")), _fmt(row.get("decode_ms")),
                        row["ms_per_token"], row["tok_per_s"], row["gpu_mib"], row["wall_ms"],
                        _seq_oracle_cell(row, ref)))
                else:
                    print("[bench] gen gpu-mb=%s prompt_tokens=%d n=%d: ERROR %s" % (
                        budget, ptok, args.n, (row.get("error") or "").splitlines()[0][:200]))
        if args.mode in ("server", "all"):
            for budget in parse_budget_list(args.server_budgets, ["auto", 2400]):
                row = run_server_config(args, budget, tmpdir)
                server_rows.append(row)
                if row.get("ok"):
                    print("[bench] server gpu-mb=%s: startup_ms=%.1f reqs=%d mean_ms=%.1f tok/s=%.2f ms/token=%.2f" % (
                        budget, row["startup_ms"], row["responses_ok"],
                        row["mean_latency_ms"], row["tok_per_s"], row["ms_per_token"]))
                else:
                    print("[bench] server gpu-mb=%s: ERROR %s" % (
                        budget, (row.get("error") or "").splitlines()[0][:200]))

        res = {
            "generated_at": _now(),
            "host": platform.node(),
            "engine_dir": args.engine_dir,
            "command": args.cmd,
            "fixture": args.fixture,
            "tag": args.tag,
            "gen": gen_rows,
            "server": server_rows,
        }
        if args.append and args.out and os.path.exists(args.out):
            try:
                with open(args.out, encoding="utf-8") as f:
                    old = json.load(f)
                res["gen"] = merge_rows(old.get("gen") or [], gen_rows,
                                        lambda r: (r.get("budget_mb"), r.get("prompt_tokens_requested"), r.get("n")))
                res["server"] = merge_rows(old.get("server") or [], server_rows,
                                           lambda r: (r.get("budget_mb"), r.get("port"),
                                                      r.get("requests"), r.get("gen_tokens")))
            except Exception as e:
                print("[bench] warning: could not merge %s: %r" % (args.out, e))
        if args.out:
            _write_json(args.out, res)
        md_lines = render_md(res, ref)
        md_text = "\n".join(md_lines) + "\n"
        if args.md_out:
            with open(args.md_out, "w", encoding="utf-8") as f:
                f.write(md_text)
        print()
        print(md_text, end="")
        if args.out:
            print("[bench] wrote %s" % args.out)
        if args.md_out:
            print("[bench] wrote %s" % args.md_out)
        failures = sum(1 for r in gen_rows if not r.get("ok")) + sum(1 for r in server_rows if not r.get("ok"))
        return 0 if failures == 0 else 1
    finally:
        try:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)
        except Exception:
            pass


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _write_json(path, obj):
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    sys.exit(main())
