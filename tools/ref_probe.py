#!/usr/bin/env python3
"""Probe the live llama-server /tokenize endpoint and record a tokenizer parity corpus.

Default oracle is http://127.0.0.1:8080 (override with ORACLE_URL or --url).
Output: JSON with {"source", "add_special", "cases": [{"text", "ids"}]}.
"""
import argparse
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_URL = os.environ.get("ORACLE_URL", "http://127.0.0.1:8080")

CASES = [
    "",
    "a",
    " ",
    "  ",
    "The capital of France is",
    "Hello, world!",
    "hello world",
    "Hello\nworld\n",
    "line1\r\nline2\r\n",
    "tab\tseparated\tvalues",
    "trailing space ",
    " leading space",
    "multi   spaces   here",
    "1234567890",
    "3.141592653589793",
    "-42",
    "0xDEADBEEF",
    "2026-12-28T08:00:00Z",
    "foo_bar_baz",
    "camelCaseIdentifier",
    "snake_case_identifier",
    "kebab-case-identifier",
    "path/to/some/file.txt",
    "C:\\Users\\user\\models",
    "https://example.com/a/b?c=d&e=f#frag",
    "user@example.com",
    "def f(x):\n    return x * 2\n",
    "for (int i = 0; i < n; ++i) { sum += i; }",
    "#include <stdio.h>",
    "{\"key\": \"value\", \"n\": [1, 2, 3]}",
    "SELECT * FROM users WHERE id = 1;",
    "**bold** _italic_ `code`",
    "> blockquote\n- item 1\n- item 2\n",
    "<|im_start|>user\nhello<|im_end|>",
    "<|endoftext|>",
    "café naïve résumé",
    "Grüße aus München, Straße",
    "Привет, мир!",
    "こんにちは世界",
    "你好，世界",
    "안녕하세요",
    "😀🚀✨ emoji test 🎉",
    "e\u0301 combining acute",
    "zero\u200bwidth\u200bspace",
    "non\u00a0breaking\u00a0space",
    "\ufeffbyte order mark",
    "αβγδε ζηθικ",
    "∑_{i=1}^{n} i = n(n+1)/2",
    "™ © ® € £ ¥",
    "𝕳𝖊𝖑𝖑𝖔 𝕎𝕠𝕣𝕝𝕕",
    "A" * 200,
    "The quick brown fox jumps over the lazy dog. " * 4,
    "num\tnums\tand\nnewlines",
    "！！！？。，、",
    "???",
    "\\n literal backslash n",
    "\x01\x02\x03 control bytes",
    "mixed: ASCII + 中文 + 😀 + end",
]


def tokenize(url: str, text: str, add_special: bool, timeout: float = 30.0):
    body = json.dumps({"content": text, "add_special": add_special}).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/tokenize", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["tokens"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "tests", "ref", "tok_cases.json"))
    ap.add_argument("--add-special", action="store_true", default=False)
    args = ap.parse_args()

    seen = set()
    cases = []
    for text in CASES:
        if text in seen:
            continue
        seen.add(text)
        ids = tokenize(args.url, text, args.add_special)
        cases.append({"text": text, "ids": ids})

    out = {
        "source": "POST /tokenize",
        "url": args.url,
        "add_special": args.add_special,
        "parse_special": True,
        "n_cases": len(cases),
        "cases": cases,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"wrote {args.out}: {len(cases)} cases", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
