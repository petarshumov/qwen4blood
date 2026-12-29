#!/usr/bin/env python3
"""End-to-end regression for qwen4blood serve.

Repeated identical greedy requests must return identical completions (the
engine keeps per-process CUDA slot state that has to be reset per request),
chat completions must be stable, and error paths must answer in the OpenAI
error envelope shape.
"""
import argparse
import json
import sys
import urllib.error
import urllib.request

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print("PASS", name)
    else:
        print("FAIL", name, detail)
        FAILS.append(name)


def req(base, method, path, payload=None, raw=None, headers=None):
    url = base + path
    data = None
    hdrs = dict(headers or {})
    if raw is not None:
        data = raw.encode()
        hdrs.setdefault("Content-Type", "application/json")
    elif payload is not None:
        data = json.dumps(payload).encode()
        hdrs.setdefault("Content-Type", "application/json")
    r = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(r, timeout=600) as resp:
            body = resp.read().decode()
            return resp.status, body
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def jbody(body):
    try:
        return json.loads(body)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8099")
    ap.add_argument("--requests", type=int, default=6)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--other", default="The capital of Germany is")
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    base = args.base.rstrip("/")

    st, b = req(base, "GET", "/health")
    check("health 200 ok", st == 200 and (jbody(b) or {}).get("status") == "ok", f"{st} {b[:120]}")

    st, b = req(base, "GET", "/v1/models")
    ml = jbody(b) or {}
    check(
        "models list has qwen4-35b-a3b",
        st == 200 and ml.get("object") == "list" and any(m.get("id") == "qwen4-35b-a3b" for m in ml.get("data", [])),
        f"{st} {b[:200]}",
    )

    tok_body = {"content": args.prompt}
    st1, b1 = req(base, "POST", "/tokenize", tok_body)
    st2, b2 = req(base, "POST", "/tokenize", tok_body)
    t1, t2 = jbody(b1) or {}, jbody(b2) or {}
    check("tokenize stable", st1 == 200 and st2 == 200 and t1 == t2 and len(t1.get("tokens", [])) > 0, f"{st1} {b1[:120]}")

    prompt_payload = {"model": "qwen4-35b-a3b", "prompt": args.prompt, "max_tokens": args.n, "temperature": 0}
    seen = []
    ids = []
    for i in range(args.requests):
        st, b = req(base, "POST", "/v1/completions", prompt_payload)
        d = jbody(b) or {}
        ok = st == 200 and d.get("object") == "text_completion" and len(d.get("choices", [])) == 1
        if not ok:
            check(f"completion {i} shape", False, f"{st} {b[:200]}")
            return 1
        text = d["choices"][0]["text"]
        ids.append(d.get("id"))
        seen.append(text)
        u = d.get("usage", {})
        if u.get("completion_tokens") != args.n or u.get("total_tokens") != u.get("prompt_tokens", -1) + args.n:
            check(f"completion {i} usage", False, str(u))
    check("repeated greedy completions identical", len(set(seen)) == 1, repr(seen))
    check("completion ids unique", len(set(ids)) == len(ids), repr(ids))
    print("  greedy text:", repr(seen[0]))

    other_payload = {"model": "qwen4-35b-a3b", "prompt": args.other, "max_tokens": args.n, "temperature": 0}
    st, bo1 = req(base, "POST", "/v1/completions", other_payload)
    st2, bo2 = req(base, "POST", "/v1/completions", other_payload)
    do1, do2 = jbody(bo1) or {}, jbody(bo2) or {}
    ta = (do1.get("choices") or [{}])[0].get("text")
    tb = (do2.get("choices") or [{}])[0].get("text")
    check("second prompt stable across repeats", st == 200 and st2 == 200 and ta == tb and ta is not None, repr((ta, tb)))

    echo_payload = {
        "model": "qwen4-35b-a3b",
        "prompt": "The quick brown fox jumps over the lazy dog. " * 2,
        "max_tokens": 16,
        "temperature": 0,
    }
    echo_seen = []
    echo_ok = True
    for _ in range(3):
        st, be = req(base, "POST", "/v1/completions", echo_payload)
        de = jbody(be) or {}
        if st != 200 or len(de.get("choices", [])) != 1:
            echo_ok = False
            break
        echo_seen.append(de["choices"][0]["text"])
    check(
        "repeating greedy prompt stable across repeats",
        echo_ok and len(set(echo_seen)) == 1 and bool(echo_seen and echo_seen[0]),
        repr(echo_seen),
    )

    chat_payload = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 4, "temperature": 0}
    st, bc1 = req(base, "POST", "/v1/chat/completions", chat_payload)
    st2, bc2 = req(base, "POST", "/v1/chat/completions", chat_payload)
    dc1, dc2 = jbody(bc1) or {}, jbody(bc2) or {}
    ca = ((dc1.get("choices") or [{}])[0].get("message") or {}).get("content")
    cb = ((dc2.get("choices") or [{}])[0].get("message") or {}).get("content")
    check(
        "chat completions stable",
        st == 200 and st2 == 200 and dc1.get("object") == "chat.completion" and ca == cb and ca is not None,
        f"{st} {bc1[:200]} / {bc2[:200]}",
    )
    u = dc1.get("usage", {})
    check("chat usage consistent", u.get("total_tokens") == u.get("prompt_tokens", -1) + u.get("completion_tokens", -1), str(u))

    st, b = req(base, "POST", "/v1/completions", raw="{bad")
    e = jbody(b) or {}
    check("malformed JSON -> 400 invalid_json", st == 400 and (e.get("error") or {}).get("code") == "invalid_json", f"{st} {b[:200]}")

    st, b = req(base, "POST", "/v1/completions", {"prompt": "hi", "max_tokens": 2, "temperature": 0, "stream": True})
    e = jbody(b) or {}
    er = e.get("error") or {}
    check(
        "stream=true -> 400 unsupported_parameter",
        st == 400 and er.get("code") == "unsupported_parameter" and er.get("param") == "stream",
        f"{st} {b[:200]}",
    )

    st, b = req(base, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "stream": True})
    check("chat stream=true -> 400", st == 400 and (jbody(b) or {}).get("error", {}).get("code") == "unsupported_parameter", f"{st} {b[:200]}")

    st, b = req(base, "POST", "/v1/completions", {"prompt": "hi", "max_tokens": 2, "temperature": -1})
    check("negative temperature -> 400 invalid_value", st == 400 and (jbody(b) or {}).get("error", {}).get("param") == "temperature", f"{st} {b[:200]}")

    st, b = req(base, "POST", "/v1/completions", {"prompt": "hi", "max_tokens": 2, "temperature": 0, "top_p": 1.5})
    check("top_p out of range -> 400 invalid_value", st == 400 and (jbody(b) or {}).get("error", {}).get("param") == "top_p", f"{st} {b[:200]}")

    st, b = req(base, "GET", "/v1/completions")
    check("GET completions -> 405", st == 405, f"{st} {b[:120]}")
    st, b = req(base, "GET", "/nope")
    check("unknown route -> 404", st == 404, f"{st} {b[:120]}")

    if FAILS:
        print("SERVE REGRESSION FAIL:", len(FAILS), "check(s):", ", ".join(FAILS))
        return 1
    print("SERVE REGRESSION PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
