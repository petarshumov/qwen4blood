#!/usr/bin/env python3
"""qwen4blood validation parity harness.

Compares the Blood engine CLI against reference fixtures in tests/ref/:
  - tokenizer corpus (tests/ref/tok_cases.json, from llama-server /tokenize)
  - greedy continuation (tests/ref/gen_prompt_seq.json, the sequential-prefill oracle from tools/ref_logits on CPU;
    the batched-prefill gen_prompt.json is kept for reference, llama.cpp itself diverges between the two at step 5)
  - optional first-token logits vs tests/ref/gen_prompt.logits.f32

Engine commands are shell templates run with cwd=<repo>/engine:
  --tok "blood run . -- tok --text {text}"
  --gen "blood run . -- gen --prompt {prompt} -n {n} --greedy"
Templates receive shlex-quoted substitutions for {text}, {prompt}, {n}.
The engine should print token ids as a JSON array, or a JSON object with a
"tokens"/"ids"/"greedy_ids" key, or bare integers separated by whitespace/commas.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def parse_ids(stdout: str):
    s = ANSI_RE.sub("", stdout).strip()
    if not s:
        raise ValueError("empty output")

    def extract(obj):
        if isinstance(obj, list) and all(isinstance(x, int) for x in obj):
            return obj
        if isinstance(obj, dict):
            for key in ("greedy_ids", "tokens", "ids", "token_ids", "output_ids", "output"):
                if key in obj:
                    return extract(obj[key])
            if "choices" in obj:
                out = []
                for ch in obj["choices"]:
                    if isinstance(ch, dict):
                        for key in ("tokens", "token_ids", "ids"):
                            if key in ch:
                                out.extend(extract(ch[key]))
                if out:
                    return out
        raise ValueError(f"no token id list in JSON: {type(obj).__name__}")

    try:
        return extract(json.loads(s))
    except Exception:
        pass

    for line in reversed(s.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            return extract(json.loads(line))
        except Exception:
            continue
        if re.fullmatch(r"-?\d+(\s*[,\s]\s*-?\d+)*", line):
            return [int(x) for x in re.findall(r"-?\d+", line)]

    if re.fullmatch(r"-?\d+(\s*[,\s]\s*-?\d+)*", s):
        return [int(x) for x in re.findall(r"-?\d+", s)]

    raise ValueError(f"cannot parse token ids from output: {s[:200]!r}")


def run_template(template: str, subs: dict, cwd: str, timeout: float) -> str:
    cmd = template
    for k, v in subs.items():
        cmd = cmd.replace("{" + k + "}", shlex.quote(str(v)))
    p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}\nstdout: {p.stdout[-500:]}\nstderr: {p.stderr[-500:]}")
    return p.stdout


def compare_logits(ref_path: str, engine_path: str):
    import array
    import math

    def load_f32(path):
        with open(path, "rb") as f:
            data = f.read()
        if path.endswith(".json"):
            return [float(x) for x in json.loads(data.decode("utf-8"))]
        arr = array.array("f")
        arr.frombytes(data)
        if sys.byteorder != "little":
            arr.byteswap()
        return list(arr)

    a = load_f32(ref_path)
    b = load_f32(engine_path)
    if len(a) != len(b):
        return {"ok": False, "error": f"length mismatch ref={len(a)} engine={len(b)}"}
    n = len(a)
    max_abs = 0.0
    sum_abs = 0.0
    sum_sq = 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    argmax_a = max(range(n), key=lambda i: a[i])
    argmax_b = max(range(n), key=lambda i: b[i])
    for x, y in zip(a, b):
        d = abs(x - y)
        if d > max_abs:
            max_abs = d
        sum_abs += d
        sum_sq += d * d
        dot += x * y
        na += x * x
        nb += y * y
    cos = dot / math.sqrt(na * nb) if na > 0 and nb > 0 else 0.0
    top_a = sorted(range(n), key=lambda i: a[i], reverse=True)[:10]
    top_b = sorted(range(n), key=lambda i: b[i], reverse=True)[:10]
    overlap = len(set(top_a) & set(top_b))
    return {
        "ok": argmax_a == argmax_b,
        "n": n,
        "ref_argmax": argmax_a,
        "engine_argmax": argmax_b,
        "max_abs": max_abs,
        "mean_abs": sum_abs / n,
        "rmse": math.sqrt(sum_sq / n),
        "cosine": cos,
        "top10_overlap": overlap,
        "ref_max": max(a),
        "engine_max": max(b),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref"))
    ap.add_argument("--gen-fixture", default="gen_prompt_seq.json")
    ap.add_argument("--repo-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--tok", default="blood run . -- tok --text {text}")
    ap.add_argument("--gen", default="blood run . -- gen --prompt {prompt} -n {n} --greedy")
    ap.add_argument("--skip-tok", action="store_true")
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--engine-logits", default=None, help="optional engine logits dump (.f32 or .json) to compare")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--max-report", type=int, default=8)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    engine_dir = os.path.join(args.repo_root, "engine")
    report = {"tokenizer": None, "generation": None, "logits": None}
    failures = 0

    tok_path = os.path.join(args.ref_dir, "tok_cases.json")
    gen_path = os.path.join(args.ref_dir, args.gen_fixture)

    ref_tok_prompt_ids = None
    if os.path.exists(tok_path):
        with open(tok_path, encoding="utf-8") as f:
            tok_ref = json.load(f)
        for c in tok_ref.get("cases", []):
            if c.get("text") == "The capital of France is":
                ref_tok_prompt_ids = c.get("ids")

    if not args.skip_tok:
        if not os.path.exists(tok_path):
            print(f"FAIL tokenizer: missing {tok_path}")
            failures += 1
        else:
            cases = tok_ref["cases"]
            passed = 0
            mismatches = []
            errors = []
            for c in cases:
                text = c["text"]
                expected = c["ids"]
                try:
                    out = run_template(args.tok, {"text": text}, engine_dir, args.timeout)
                    got = parse_ids(out)
                    if got == expected:
                        passed += 1
                    else:
                        if len(mismatches) < args.max_report:
                            mismatch_at = next((i for i, (x, y) in enumerate(zip(expected, got)) if x != y), min(len(expected), len(got)))
                            mismatches.append({"text": text, "expected": expected, "got": got, "first_diff": mismatch_at})
                except Exception as e:
                    if len(errors) < args.max_report:
                        errors.append({"text": text, "error": str(e)[:400]})
            ok = passed == len(cases)
            report["tokenizer"] = {
                "ok": ok,
                "passed": passed,
                "total": len(cases),
                "mismatches": mismatches,
                "errors": errors,
            }
            print(f"tokenizer: {passed}/{len(cases)} cases match" + (" (OK)" if ok else " FAIL"))
            for m in mismatches:
                print(f"  MISMATCH text={m['text']!r} first_diff={m['first_diff']} expected={m['expected']} got={m['got']}")
            for e in errors:
                print(f"  ERROR text={e['text']!r}: {e['error']}")
            if not ok:
                failures += 1

    if os.path.exists(gen_path):
        with open(gen_path, encoding="utf-8") as f:
            gen_ref = json.load(f)
        if not args.skip_gen:
            prompt = gen_ref["prompt"]
            n = len(gen_ref["greedy_ids"])
            ref_prompt_ids = gen_ref["prompt_ids"]
            ref_greedy = gen_ref["greedy_ids"]
            gen_ok = True
            gen_res = {"prompt": prompt, "n": n}
            try:
                out = run_template(args.gen, {"prompt": prompt, "n": n}, engine_dir, args.timeout)
                got_tokens = parse_ids(out)
            except Exception as e:
                gen_ok = False
                gen_res["error"] = str(e)[:500]
                got_tokens = None
            if got_tokens is not None:
                if len(got_tokens) < n:
                    gen_ok = False
                    gen_res["error"] = f"engine returned {len(got_tokens)} ids, need {n}"
                got_greedy = got_tokens[-n:] if len(got_tokens) >= n else got_tokens
                if len(got_tokens) == n + len(ref_prompt_ids) and got_tokens[:len(ref_prompt_ids)] == ref_prompt_ids:
                    gen_res["note"] = "output includes prompt ids prefix; compared last n"
                first_diff = next((i for i, (x, y) in enumerate(zip(ref_greedy, got_greedy)) if x != y), None)
                if first_diff is not None:
                    gen_ok = False
                gen_res.update({
                    "ok": gen_ok,
                    "expected_ids": ref_greedy,
                    "got_ids": got_greedy,
                    "first_diff": first_diff,
                    "exact_match": gen_ok,
                })
                if not gen_res.get("note") and len(got_tokens) != n:
                    gen_res["warning"] = f"engine printed {len(got_tokens)} ids (expected {n} greedy ids)"
            if not gen_ok:
                failures += 1
            report["generation"] = gen_res
            print(f"generation: " + ("OK" if gen_ok else "FAIL"))
            if gen_res.get("error"):
                print(f"  ERROR: {gen_res['error']}")
            if "expected_ids" in gen_res:
                print(f"  prompt ids: {ref_prompt_ids}")
                print(f"  expected greedy: {gen_res['expected_ids']}")
                print(f"  got greedy:      {gen_res['got_ids']}")
                if gen_res.get("first_diff") is not None and gen_res["first_diff"] >= 0:
                    print(f"  first divergence at step {gen_res['first_diff']}")

        if args.engine_logits:
            ref_logits = gen_ref.get("first_logits_file")
            if not ref_logits:
                ref_logits = os.path.join(args.ref_dir, "gen_prompt.logits.f32")
            elif not os.path.isabs(ref_logits):
                cand = os.path.join(args.ref_dir, os.path.basename(ref_logits))
                ref_logits = cand if os.path.exists(cand) else os.path.join(args.repo_root, ref_logits)
            if os.path.exists(ref_logits):
                lr = compare_logits(ref_logits, args.engine_logits)
                lr["ok"] = lr.get("ok") and lr.get("cosine", 0.0) > 0.999
                report["logits"] = lr
                print(f"logits: {'OK' if lr['ok'] else 'FAIL'} {json.dumps(lr)}")
                if not lr["ok"]:
                    failures += 1
            else:
                print(f"logits: FAIL missing reference {ref_logits}")
                failures += 1
    elif not args.skip_gen:
        print(f"FAIL generation: missing {gen_path}")
        failures += 1

    if ref_tok_prompt_ids is not None and os.path.exists(gen_path):
        if ref_tok_prompt_ids != gen_ref.get("prompt_ids"):
            print(f"FAIL reference consistency: tok_cases prompt ids {ref_tok_prompt_ids} != gen prompt_ids {gen_ref.get('prompt_ids')}")
            failures += 1

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
            f.write("\n")

    print("RESULT:", "PASS" if failures == 0 else f"FAIL ({failures} groups)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
