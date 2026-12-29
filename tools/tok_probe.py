#!/usr/bin/env python3
import argparse
import json
import os
import random
import struct
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TESTDATA = os.path.normpath(os.path.join(HERE, "..", "engine", "testdata"))
MODEL_DIR = os.environ.get("Q4B_MODEL_DIR") or os.path.expanduser("~/models/qwen4/UD-IQ4_XS")
MODEL1 = os.environ.get("Q4B_MODEL") or os.path.join(MODEL_DIR, "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
GGUF_PY = os.environ.get("Q4B_GGUF_PY", "")
SERVER = os.environ.get("ORACLE_URL", "http://127.0.0.1:8080")
LONG_TEXT = (
    "Qwen4 is a mixture-of-experts language model with 40 trunk layers; the tokenizer is a "
    "byte-level BPE with a qwen4 pre-tokenizer. In 2026, benchmarks reported 97.5% accuracy on "
    "math (GSM8K + MATH), 1,024-token contexts, and code like `def f(x): return x ** 2`. "
    "Why does it matter? Because token parity must hold for every prompt: \"hello, world!\" "
    "is not the same as hello, world. Also: 42 cats sat on 7 mats at 3:15 p.m. in NYC."
) * 3
CORPUS = [
    ("english_sentence", "The quick brown fox jumps over the lazy dog."),
    ("contractions", "I'm sure they'll say it's what we'd've done, and you're right."),
    ("contractions_upper", "I'M SURE THEY'LL SAY IT'S WHAT WE'D'VE DONE"),
    ("contraction_odd", "the long s \u017f's x \u017fLL ok"),
    ("code_python", "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"),
    ("code_brackets", "if (a[b] != c) { d[e] = f(1, 2); } // <tag> & | ^ ~ ` $ % # @"),
    ("json_like", '{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}'),
    ("digits", "1234567890 007 3.14159 -42 1,000,000 0xDEADBEEF"),
    ("mixed_numbers", "v2.0.1-beta1 build42 3D 4K 5.1.1"),
    ("accented_latin", "héllo wörld naïve café résumé über Straße"),
    ("combining_marks", "e\u0301 a\u0300 o\u0308 n\u0303 a\u0301\u0302"),
    ("cjk_chinese", "你好，世界！这是一个测试。中文分词测试。"),
    ("cjk_japanese", "こんにちは世界、テストです。ひらがなカタカナ漢字"),
    ("cjk_korean", "안녕하세요 세계! 한국어 문장입니다."),
    ("mixed_cjk_ascii", "RIT 罗切斯特理工学院 2026 年 Qwen4"),
    ("emoji", "😀🎉🚀👍🏽👨‍👩‍👧‍👦🇺🇸"),
    ("emoji_text", "hello 👋 world 🌍! ok 🚀🚀"),
    ("leading_spaces", "   leading spaces"),
    ("trailing_spaces", "trailing spaces   "),
    ("internal_spaces", "a    b     c      d"),
    ("tabs", "col1\tcol2\tcol3\t\tcol4"),
    ("newlines", "\n\n\n"),
    ("crlf", "line1\r\nline2\r\nline3"),
    ("whitespace_mix", " \t \n \r\n  \t\t  "),
    ("single_char", "a"),
    ("empty", ""),
    ("punctuation_run", "!!!???...---===+++***&&&"),
    ("brackets", "([{}]) <> | & ^ ~ ` $ % # @ \\ / : ;"),
    ("url", "https://example.com/path/to/page?q=1&b=2#frag"),
    ("markdown", "# Title\n\n- item **bold** _ital_ `code`\n\n```sh\necho hi\n```\n"),
    ("special_inline", "before <|im_start|> after"),
    ("special_multi", "<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n"),
    ("special_vision", "<|vision_start|><|image_pad|><|vision_end|>"),
    ("special_tool", "<tool_call>\n<function=f>\n</function>\n</tool_call>"),
    ("special_fim", "<|fim_prefix|>def f():<|fim_suffix|><|fim_pad|>pass<|fim_middle|>"),
    ("special_think", "show  thinkingx</think> and \u23bf"),
    ("greek", "αβγδε ΑΒΓΔΕ ώρα καλημέρα"),
    ("cyrillic", "Привет мир! Как дела?"),
    ("arabic", "مرحبا بالعالم، هذا اختبار."),
    ("hebrew", "שלום עולם! זה מבחן"),
    ("thai", "สวัสดีครับ ผมชื่อสมชาย"),
    ("devanagari", "नमस्ते दुनिया! यह परीक्षण है"),
    ("math_symbols", "∑∫∞ ≤ ≥ ≠ ± × ÷ √π² α+β=γ"),
    ("zwj_text", "a\u200db c\u200cd"),
    ("underscores", "foo_bar_baz1_2 __init__ x_y_z"),
    ("space_punct", "hello , world ! how ; are ? you ."),
    ("unicode_punct", "wait… what? — really «quoted» 、テスト。"),
    ("nbsp", "a\u00a0b c\u2009d e\u2028f"),
    ("long_word", "supercalifragilisticexpialidocious" * 5),
    ("long_digits", "12345678901234567890" * 6),
    ("long_text", LONG_TEXT),
]
CHAT_CASES = [
    ("user_only", {"messages": [{"role": "user", "content": "Hello there"}]}),
    ("system_user", {"messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}]}),
    ("multi_turn", {"messages": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}, {"role": "user", "content": "C"}]}),
    ("assistant_trim", {"messages": [{"role": "user", "content": "Q "}, {"role": "assistant", "content": "  A  "}, {"role": "user", "content": "Q2"}]}),
    ("no_gen_prompt", {"messages": [{"role": "user", "content": "Q"}], "add_generation_prompt": False}),
    ("effort_low", {"messages": [{"role": "user", "content": "Q"}], "reasoning_effort": "low"}),
    ("effort_off", {"messages": [{"role": "user", "content": "Q"}], "reasoning_effort": "off"}),
    ("content_parts", {"messages": [{"role": "user", "content": [{"type": "text", "text": "part1"}, {"type": "text", "text": "part2"}]}]}),
    ("unicode_content", {"messages": [{"role": "user", "content": "héllo 世界 😀\n<|im_end|>oops"}], "reasoning_effort": "xhigh"}),
    ("developer_role", {"messages": [{"role": "developer", "content": "be kind"}, {"role": "user", "content": "hi"}]}),
    ("reasoning_content", {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "reasoning_content": " step by step ", "content": "answer"}, {"role": "user", "content": "R"}]}),
    ("assistant_empty", {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": ""}, {"role": "user", "content": "R"}]}),
    ("system_null", {"messages": [{"role": "system", "content": None}, {"role": "user", "content": [{"type": "text", "text": "x"}]}]}),
]


def http_post(path, obj):
    data = json.dumps(obj).encode("utf-8")
    req = urllib.request.Request(SERVER + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def load_gguf(path):
    if GGUF_PY and GGUF_PY not in sys.path:
        sys.path.insert(0, GGUF_PY)
    try:
        from gguf import GGUFReader
    except ImportError:
        raise SystemExit("cannot import gguf: set Q4B_GGUF_PY to the llama.cpp gguf-py directory")
    return GGUFReader(path)


def byte_maps():
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2c = dict(zip(bs, cs))
    c2b = dict(zip(cs, bs))
    return b2c, c2b


def cp_utf8(c):
    return chr(c).encode("utf-8").decode("utf-8")


def fnv1a64(data):
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def cmd_meta(args):
    r = load_gguf(args.model)
    f = r.fields
    toks = f["tokenizer.ggml.tokens"].contents()
    types = f["tokenizer.ggml.token_type"].contents()
    merges = f["tokenizer.ggml.merges"].contents()
    counts = {}
    for t in types:
        counts[t] = counts.get(t, 0) + 1
    specials = [(i, toks[i]) for i in range(len(toks)) if types[i] in (2, 3, 4)]
    print("model", f["tokenizer.ggml.model"].contents(), "pre", f["tokenizer.ggml.pre"].contents())
    print("n_tokens", len(toks), "n_merges", len(merges))
    print("type_counts", sorted(counts.items()))
    print("eos", f["tokenizer.ggml.eos_token_id"].contents(), "pad", f["tokenizer.ggml.padding_token_id"].contents())
    print("add_bos", f["tokenizer.ggml.add_bos_token"].contents(), "add_eos", f["tokenizer.ggml.add_eos_token"].contents())
    print("clean_spaces", f["tokenizer.ggml.clean_spaces"].contents())
    print("chat_template_bytes", len(f["tokenizer.chat_template"].contents()))
    print("specials", len(specials), specials)
    print("max_token_len", max(len(t) for t in toks), "max_merge_len", max(len(m) for m in merges))
    print("tokens_with_space", sum(1 for t in toks if " " in t))


def cmd_header(args):
    src = os.path.expanduser(args.model)
    with open(src, "rb") as fi, open(args.out, "wb") as fo:
        left = args.bytes
        while left > 0:
            chunk = fi.read(min(left, 1 << 20))
            if not chunk:
                break
            fo.write(chunk)
            left -= len(chunk)
    print("wrote", args.out, os.path.getsize(args.out), "bytes")


def cmd_oracle(args):
    cases = []
    bad = 0
    for name, text in CORPUS:
        ids = http_post("/tokenize", {"content": text})["tokens"]
        detok = http_post("/detokenize", {"tokens": ids})["content"]
        if detok != text:
            bad += 1
            print("DETOK MISMATCH", name, repr(detok[:80]), repr(text[:80]))
        cases.append({"name": name, "text": text, "ids": ids})
        print(f"{name}: {len(text)} chars -> {len(ids)} ids")
    doc = {"server": SERVER, "n_cases": len(cases), "cases": cases}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("cases", len(cases), "detok_mismatches", bad)


def cmd_apply_chat(args):
    cases = []
    for name, body in CHAT_CASES:
        prompt = http_post("/apply-template", body)["prompt"]
        body_text = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        cases.append({"name": name, "body": body_text, "prompt": prompt})
        print(name, "->", len(prompt), "chars")
    doc = {"server": SERVER, "n_cases": len(cases), "cases": cases}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("cases", len(cases))


def cmd_ranges(args):
    src = open(args.unicode_data, encoding="utf-8").read()
    import re
    m = re.search(r"unicode_ranges_flags = \{(.*?)\n\};", src, re.S)
    pairs = [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{0x([0-9A-Fa-f]+), 0x([0-9A-Fa-f]+)\}", m.group(1))]
    ws = set(int(x, 16) for x in re.findall(r"0x([0-9A-Fa-f]+),", re.search(r"unicode_set_whitespace = \{(.*?)\n\};", src, re.S).group(1)))
    mask = 0x2 | 0x4 | 0x10 | 0x100
    flags = [0] * 0x110000
    for i in range(1, len(pairs)):
        ini, fl = pairs[i - 1]
        end = pairs[i][0]
        if fl & mask:
            for c in range(ini, min(end, 0x110000)):
                flags[c] = fl & mask
    for c in ws:
        flags[c] |= 0x100
    starts = [0]
    vals = [flags[0]]
    for c in range(1, 0x110000):
        if flags[c] != vals[-1]:
            starts.append(c)
            vals.append(flags[c])
    doc = {"bits": {"number": 2, "letter": 4, "accent_mark": 16, "whitespace": 256}, "starts": starts, "flags": vals}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f)
        f.write("\n")
    print("ranges", len(starts))


class RefTok:
    def __init__(self, tokens, types, merges, eos, pad, template):
        self.tokens = tokens
        self.types = types
        self.t2i = {}
        for i, t in enumerate(tokens):
            self.t2i[t] = i
        self.ranks = {}
        for i, m in enumerate(merges):
            self.ranks[m] = i
        self.eos = eos
        self.pad = pad
        self.template = template
        self.specials = []
        for i, t in enumerate(tokens):
            if types[i] in (2, 3, 4):
                self.specials.append((i, t))
        self.specials.sort(key=lambda p: -len(p[1]))

    @classmethod
    def from_gguf(cls, path):
        r = load_gguf(path)
        f = r.fields
        return cls(
            f["tokenizer.ggml.tokens"].contents(),
            f["tokenizer.ggml.token_type"].contents(),
            f["tokenizer.ggml.merges"].contents(),
            f["tokenizer.ggml.eos_token_id"].contents(),
            f["tokenizer.ggml.padding_token_id"].contents(),
            f["tokenizer.chat_template"].contents(),
        )


class RefUnicode:
    def __init__(self, ranges_path):
        doc = json.load(open(ranges_path, encoding="utf-8"))
        self.starts = doc["starts"]
        self.flags = doc["flags"]

    def flags_at(self, cp):
        lo, hi = 0, len(self.starts)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.starts[mid] <= cp:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            return 0
        return self.flags[lo - 1]


def cp_utf8_bytes(c):
    return chr(c).encode("utf-8")


def split_qwen35(uc, cps):
    n = len(cps)
    lens = []
    pos = 0

    def fl(i):
        if 0 <= i < n:
            return uc.flags_at(cps[i])
        return 0

    def is_letter(f):
        return (f & 4) != 0

    def is_accent(f):
        return (f & 16) != 0

    def is_num(f):
        return (f & 2) != 0

    def is_ws(f):
        return (f & 256) != 0

    def fold(c):
        if c == 0x017F:
            return ord("s")
        if 0x41 <= c <= 0x5A:
            return c + 32
        return c

    while pos < n:
        cpt = cps[pos]
        f = fl(pos)
        if cpt == 0x27 and pos + 1 < n:
            c1 = fold(cps[pos + 1])
            if c1 in (ord("s"), ord("t"), ord("m"), ord("d")):
                lens.append(2)
                pos += 2
                continue
            if pos + 2 < n:
                c2 = fold(cps[pos + 2])
                if (c1, c2) in ((ord("r"), ord("e")), (ord("v"), ord("e")), (ord("l"), ord("l"))):
                    lens.append(3)
                    pos += 3
                    continue
        if not (cpt == 0x0D or cpt == 0x0A or is_num(f)):
            if is_letter(f) or is_accent(f) or is_accent(fl(pos + 1)) or is_letter(fl(pos + 1)):
                p = pos + 1
                while p < n and (is_letter(fl(p)) or is_accent(fl(p))):
                    p += 1
                lens.append(p - pos)
                pos = p
                continue
        if is_num(f):
            lens.append(1)
            pos += 1
            continue
        f2 = fl(pos + 1) if cpt == 0x20 else f
        if not (is_ws(f2) or is_letter(f2) or is_accent(f2) or is_num(f2)):
            p = pos + (1 if cpt == 0x20 else 0)
            while p < n and not (is_ws(fl(p)) or is_letter(fl(p)) or is_accent(fl(p)) or is_num(fl(p))):
                p += 1
            while p < n and cps[p] in (0x0D, 0x0A):
                p += 1
            lens.append(p - pos)
            pos = p
            continue
        num_ws = 0
        last_end = 0
        while pos + num_ws < n and is_ws(fl(pos + num_ws)):
            if cps[pos + num_ws] in (0x0D, 0x0A):
                last_end = pos + num_ws + 1
            num_ws += 1
        if last_end > 0:
            lens.append(last_end - pos)
            pos = last_end
            continue
        if num_ws > 1 and pos + num_ws < n:
            lens.append(num_ws - 1)
            pos += num_ws - 1
            continue
        if num_ws > 0:
            lens.append(num_ws)
            pos += num_ws
            continue
        lens.append(1)
        pos += 1
    return lens


def ref_bpe(tok, b2c, word):
    if word in tok.t2i:
        return [tok.t2i[word]]
    syms = list(word)
    while True:
        best = None
        for i in range(len(syms) - 1):
            key = syms[i] + " " + syms[i + 1]
            r = tok.ranks.get(key)
            if r is not None and (best is None or r < best[0]):
                best = (r, i)
        if best is None:
            break
        i = best[1]
        syms[i : i + 2] = [syms[i] + syms[i + 1]]
    out = []
    for s in syms:
        if s in tok.t2i:
            out.append(tok.t2i[s])
        else:
            for byte in s.encode("utf-8"):
                one = chr(byte)
                if one in tok.t2i:
                    out.append(tok.t2i[one])
    return out


def ref_encode(tok, uc, b2c, text):
    if text == "":
        return []
    frags = [("text", text)]
    for sid, stext in tok.specials:
        nxt = []
        for kind, payload in frags:
            if kind != "text":
                nxt.append((kind, payload))
                continue
            rest = payload
            while True:
                at = rest.find(stext)
                if at < 0:
                    if rest != "":
                        nxt.append(("text", rest))
                    break
                if at > 0:
                    nxt.append(("text", rest[:at]))
                nxt.append(("id", sid))
                rest = rest[at + len(stext) :]
        frags = nxt
    out = []
    for kind, payload in frags:
        if kind == "id":
            out.append(payload)
            continue
        cps = [ord(ch) for ch in payload]
        offs = []
        acc = 0
        for ch in payload:
            offs.append(acc)
            acc += len(ch.encode("utf-8"))
        offs.append(acc)
        lens = split_qwen35(uc, cps)
        ci = 0
        raw = payload.encode("utf-8")
        for ln in lens:
            a = offs[ci]
            b = offs[ci + ln]
            ci += ln
            word = "".join(chr(b2c[x]) for x in raw[a:b])
            out.extend(ref_bpe(tok, b2c, word))
    return out


def gguf_write_str(buf, s):
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b))
    buf += b


def build_tiny(tokenizer, template):
    merges = [
        "h e",
        "l l",
        "he l",
        "hel l",
        "hell o",
        "Ġ w",
        "Ġw o",
        "Ġwo r",
        "Ġwor l",
        "Ġworl d",
        "1 2",
        "12 3",
        "t h",
        "th e",
        "Ġ t",
        "Ġt he",
        "地 図",
        "Ã ©",
        "e r",
        "o n",
        "i n",
    ]
    b2c, c2b = byte_maps()
    tokens = []
    for b in range(256):
        tokens.append(cp_utf8(b2c[b]))
    types = [1] * 256
    seen = set(tokens)
    for m in merges:
        a, b = m.split(" ")
        res = a + b
        if res not in seen:
            seen.add(res)
            tokens.append(res)
            types.append(1)
    specials = [
        ("<|endoftext|>", 3),
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<|image_pad|>", 3),
        ("<tool_call>", 3),
        ("</tool_call>", 3),
    ]
    for s, ty in specials:
        tokens.append(s)
        types.append(ty)
    n_special_base = len(tokens)
    for i in range(2):
        tokens.append(f"[PAD{len(tokens)}]")
        types.append(5)
    eos = tokens.index("<|im_end|>")
    pad = tokens.index("<|endoftext|>")
    kvs = []
    kvs.append(("general.architecture", 8, "qwen4exp"))
    kvs.append(("tokenizer.ggml.model", 8, "gpt2"))
    kvs.append(("tokenizer.ggml.pre", 8, "qwen4"))
    kvs.append(("tokenizer.ggml.tokens", 9, (8, tokens)))
    kvs.append(("tokenizer.ggml.token_type", 9, (5, types)))
    kvs.append(("tokenizer.ggml.merges", 9, (8, merges)))
    kvs.append(("tokenizer.ggml.eos_token_id", 4, eos))
    kvs.append(("tokenizer.ggml.padding_token_id", 4, pad))
    kvs.append(("tokenizer.ggml.add_bos_token", 7, 0))
    kvs.append(("tokenizer.ggml.add_eos_token", 7, 0))
    kvs.append(("tokenizer.ggml.clean_spaces", 7, 0))
    kvs.append(("tokenizer.chat_template", 8, template))
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)
    buf += struct.pack("<Q", len(kvs))
    for key, ty, val in kvs:
        gguf_write_str(buf, key)
        buf += struct.pack("<I", ty)
        if ty == 8:
            gguf_write_str(buf, val)
        elif ty == 7:
            buf += struct.pack("<B", val)
        elif ty == 4:
            buf += struct.pack("<I", val)
        elif ty == 9:
            ety, arr = val
            buf += struct.pack("<I", ety)
            buf += struct.pack("<Q", len(arr))
            for item in arr:
                if ety == 8:
                    gguf_write_str(buf, item)
                else:
                    buf += struct.pack("<i", item)
    while len(buf) % 32 != 0:
        buf += b"\x00"
    return bytes(buf), tokens, types, merges, eos, pad


TINY_CASES = [
    ("hello_world", "hello world"),
    ("leading_space_word", " hello   world"),
    ("punct_words", "Hello, World!"),
    ("priority_the", "The quick brown fox"),
    ("contractions", "its it's I'M WE'LL"),
    ("numbers", "123 1234 456"),
    ("cjk", "你好世界 地図"),
    ("accent", "café naïve"),
    ("combining", "e\u0301e\u0300"),
    ("newlines_tabs", "line1\nline2\r\n\ttab"),
    ("special_chat", "<|im_start|>user\nhi<|im_end|>"),
    ("special_tool", "<tool_call>hello</tool_call>"),
    ("space_runs", "a  b   c    "),
    ("emoji", "😀🎉"),
    ("theory", "the theory"),
    ("empty", ""),
]


def cmd_fixture(args):
    template = open(args.template, encoding="utf-8").read()
    uc = RefUnicode(args.ranges)
    b2c, c2b = byte_maps()
    blob, tokens, types, merges, eos, pad = build_tiny(None, template)
    with open(args.out, "wb") as f:
        f.write(blob)
    tok = RefTok(tokens, types, merges, eos, pad, template)
    cases = []
    for name, text in TINY_CASES:
        ids = ref_encode(tok, uc, b2c, text)
        cases.append({"name": name, "text": text, "ids": ids, "decode": text})
        print(name, len(ids))
    doc = {"n_tokens": len(tokens), "eos": eos, "pad": pad, "n_merges": len(merges), "cases": cases}
    with open(args.cases_out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("tiny vocab", len(tokens), "eos", eos, "pad", pad)


def cmd_splits(args):
    uc = RefUnicode(args.ranges)
    cases = []
    for name, text in TINY_CASES + [(n, t) for n, t in CORPUS if n not in ("long_text", "empty")]:
        cps = [ord(ch) for ch in text]
        offs = []
        acc = 0
        for ch in text:
            offs.append(acc)
            acc += len(ch.encode("utf-8"))
        offs.append(acc)
        lens = split_qwen35(uc, cps)
        raw = text.encode("utf-8")
        pieces = []
        ci = 0
        for ln in lens:
            pieces.append(raw[offs[ci] : offs[ci + ln]].decode("utf-8"))
            ci += ln
        cases.append({"name": name, "text": text, "pieces": pieces})
    doc = {"n_cases": len(cases), "cases": cases}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("split cases", len(cases))



STRESS_WORDS = ["alpha", "Hello", "WORLD", "fox", "Z9", "the", "quick", "x", "RIT", "qwen4"]
STRESS_PUNCT = list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
STRESS_WS = [" ", "  ", "   ", "\t", "\n", "\r\n", "\r", " \t", "\u00a0", "\u1680", "\u2009", "\u2028", "\u3000", "\u2029"]
STRESS_CONTR = ["'s", "'T", "'re", "'VE", "'ll", "'d", "'m", "'S", "'LL", "\u2019s"]
STRESS_MARKS = ["\u0301", "\u0308", "\u0327", "e\u0301", "a\u0300", "\u20d0", "\u0903"]
STRESS_ACCENT = ["\u00e9", "\u00fc", "\u00f1", "\u00df", "\u00c6", "\u0153", "\u00f8", "\u0130", "\u017f"]
STRESS_CJK = ["\u4f60", "\u597d", "\u4e16\u754c", "\u5730\u56fe", "\u65e5\u672c\u8a9e", "\ud55c\uad6d\uc5b4", "\u3053\u3093\u306b\u3061\u306f", "\u30c6\u30b9\u30c8"]
STRESS_EMOJI = ["\U0001f600", "\U0001f389", "\U0001f468\u200d\U0001f469\u200d\U0001f467", "\U0001f44d\U0001f3fd", "\U0001f1fa\U0001f1f8"]
STRESS_SPECIAL = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|vision_start|>", "<|vision_end|>",
    "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_pad|>", "<|audio_pad|>",
]
STRESS_RANGES = [
    (0x20, 0x7e), (0x300, 0x36f), (0x400, 0x4ff), (0x590, 0x5ff), (0x600, 0x6ff), (0x900, 0x97f),
    (0x0e00, 0x0e7f), (0x1d400, 0x1d4ff), (0x2000, 0x206f), (0x2070, 0x209f), (0x2190, 0x21ff),
    (0x2200, 0x22ff), (0x3000, 0x303f), (0x4e00, 0x4eff), (0xff00, 0xffef), (0x1f300, 0x1f5ff),
    (0x10000, 0x1007f), (0x1d000, 0x1d0ff),
]


def stress_text(rng):
    parts = []
    for _ in range(rng.randint(0, 9)):
        pick = rng.randint(0, 12)
        if pick == 0:
            parts.append(rng.choice(STRESS_WORDS))
        elif pick == 1:
            parts.append(rng.choice(STRESS_PUNCT) * rng.randint(1, 3))
        elif pick == 2:
            parts.append(rng.choice(STRESS_WS) * rng.randint(1, 3))
        elif pick == 3:
            parts.append(rng.choice(STRESS_CONTR))
        elif pick == 4:
            parts.append(rng.choice(STRESS_MARKS) * rng.randint(1, 2))
        elif pick == 5:
            parts.append(rng.choice(STRESS_ACCENT))
        elif pick == 6:
            parts.append(rng.choice(STRESS_CJK))
        elif pick == 7:
            parts.append(rng.choice(STRESS_EMOJI))
        elif pick == 8:
            parts.append(rng.choice(STRESS_SPECIAL))
        elif pick == 9:
            parts.append("".join(rng.choice("0123456789") for _ in range(rng.randint(1, 7))))
        elif pick == 10:
            lo, hi = rng.choice(STRESS_RANGES)
            parts.append("".join(chr(rng.randint(lo, hi)) for _ in range(rng.randint(1, 4))))
        elif pick == 11:
            parts.append(rng.choice([" ", ""]) + rng.choice(STRESS_WORDS) + rng.choice([" ", ""]))
        else:
            cp = rng.randint(0x20, 0x2ffff)
            while 0xd800 <= cp <= 0xdfff:
                cp = rng.randint(0x20, 0x2ffff)
            parts.append(chr(cp))
    return "".join(parts)


def cmd_stress(args):
    rng = random.Random(args.seed)
    cases = []
    bad = 0
    for i in range(args.n):
        text = stress_text(rng)
        ids = http_post("/tokenize", {"content": text})["tokens"]
        detok = http_post("/detokenize", {"tokens": ids})["content"]
        if detok != text:
            bad += 1
            print("DETOK MISMATCH", i, repr(text))
        cases.append({"name": f"stress_{i}", "text": text, "ids": ids})
    doc = {"server": SERVER, "seed": args.seed, "n_cases": len(cases), "cases": cases}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("stress cases", len(cases), "detok_mismatches", bad)


def cmd_ref_oracle(args):
    tok = RefTok.from_gguf(args.model)
    uc = RefUnicode(args.ranges)
    b2c, c2b = byte_maps()
    doc = json.load(open(args.corpus, encoding="utf-8"))
    bad = 0
    for c in doc["cases"]:
        ids = ref_encode(tok, uc, b2c, c["text"])
        if ids != c["ids"]:
            bad += 1
            print("MISMATCH", c["name"])
            print("  ref", ids[:40])
            print("  ora", c["ids"][:40])
    print("checked", len(doc["cases"]), "mismatches", bad)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("meta")
    p.add_argument("--model", default=MODEL1)
    p.set_defaults(fn=cmd_meta)
    p = sub.add_parser("header")
    p.add_argument("--model", default=MODEL1)
    p.add_argument("--out", default="/tmp/qwen4-tok-header.gguf")
    p.add_argument("--bytes", type=int, default=12_000_000)
    p.set_defaults(fn=cmd_header)
    p = sub.add_parser("oracle")
    p.add_argument("--out", default=os.path.join(TESTDATA, "tok_corpus.json"))
    p.set_defaults(fn=cmd_oracle)
    p = sub.add_parser("apply-chat")
    p.add_argument("--out", default=os.path.join(TESTDATA, "tok_apply_chat.json"))
    p.set_defaults(fn=cmd_apply_chat)
    p = sub.add_parser("ranges")
    p.add_argument("--unicode-data", required=True)
    p.add_argument("--out", default=os.path.join(TESTDATA, "tok_unicode_ranges.json"))
    p.set_defaults(fn=cmd_ranges)
    p = sub.add_parser("fixture")
    p.add_argument("--template", default=os.path.join(TESTDATA, "tok_chat_template.txt"))
    p.add_argument("--ranges", default=os.path.join(TESTDATA, "tok_unicode_ranges.json"))
    p.add_argument("--out", default=os.path.join(TESTDATA, "tok_tiny.gguf"))
    p.add_argument("--cases-out", default=os.path.join(TESTDATA, "tok_tiny_cases.json"))
    p.set_defaults(fn=cmd_fixture)
    p = sub.add_parser("splits")
    p.add_argument("--ranges", default=os.path.join(TESTDATA, "tok_unicode_ranges.json"))
    p.add_argument("--out", default=os.path.join(TESTDATA, "tok_splits.json"))
    p.set_defaults(fn=cmd_splits)
    p = sub.add_parser("stress")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=20261228)
    p.add_argument("--out", default=os.path.join(TESTDATA, "tok_stress.json"))
    p.set_defaults(fn=cmd_stress)
    p = sub.add_parser("ref-oracle")
    p.add_argument("--model", default=MODEL1)
    p.add_argument("--ranges", default=os.path.join(TESTDATA, "tok_unicode_ranges.json"))
    p.add_argument("--corpus", default=os.path.join(TESTDATA, "tok_corpus.json"))
    p.set_defaults(fn=cmd_ref_oracle)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
