# Qwen4 tokenizer (engine/tokenizer.blood)

Byte-level BPE + Qwen4 pre-tokenizer + chat template renderer, ported from llama.cpp
(`$LLAMA_DIR/src/llama-vocab.cpp`, `llama-vocab-regex.cpp`, `unicode.cpp`,
`unicode-data.cpp` at commit de66854b3). Verified against the live reference llama-server on 2026-12-28.

## API

All public functions live in `namespace qwen4blood`:

```blood
pub enum TokError { MissingKey, UnsupportedModel, UnsupportedPre, BadArray, Truncated }

pub fn Tokenizer.load(buf: [u8]) -> Tokenizer fails { TokError }
pub fn Tokenizer.load_file(path: str) -> Tokenizer needs { std.sys.Fs } fails { TokError, std.sys.IoError, std.os.Errno }
pub fn tok_load(m: Model) -> Tokenizer                       // ggufmodel.Model; reads shard 1 (m.s1) via mmap view

pub fn encode(t: Tokenizer, text: str) -> Vec<u32>           // parse_special semantics, no BOS/EOS added
pub fn decode(t: Tokenizer, ids: [u32]) -> str               // renders control tokens literally (llama special=true)
pub fn apply_chat(t: Tokenizer, messages_json: str) -> str   // Qwen4 template renderer
pub fn pre_split(text: str) -> Vec<str>                      // pre-tokenizer words (unused by encode, for tests/forensics)

pub fn Tokenizer.eos_id(t: Tokenizer) -> u32
pub fn Tokenizer.pad_id(t: Tokenizer) -> u32
pub fn Tokenizer.vocab_size(t: Tokenizer) -> u64
pub fn Tokenizer.add_bos(t: Tokenizer) -> bool
pub fn Tokenizer.add_eos(t: Tokenizer) -> bool
pub fn Tokenizer.chat_template(t: Tokenizer) -> str
pub fn Tokenizer.token_text(t: Tokenizer, id: u32) -> Option<str>
pub fn Tokenizer.token_to_id(t: Tokenizer, text: str) -> Option<u32>
pub fn Tokenizer.is_control(t: Tokenizer, id: u32) -> bool
```

`Tokenizer.load` only needs the GGUF header prefix (all tokenizer keys end before
`data_offset = 11006560` on shard 1; 12 MB is enough). `load_file` mmaps the file;
`tok_load` borrows `ggufmodel.Model.s1` (`shard 1`) — it relies on the
Model's private fields; keep this in sync if `ggufmodel.Model` changes.
`main.blood` currently mmaps shard 1 itself and calls `Tokenizer.load(map.view_of())`
(`load_tokenizer`), then uses `encode`, `decode`, `apply_chat`, `tok.eos_id()`.
`load_file` mmaps the whole 20 GB shard, which is cheap (no reads beyond the header).

`apply_chat` accepts either an OpenAI-ish request object
(`{"messages":[...],"add_generation_prompt":bool,"reasoning_effort":"xhigh|high|low|off"}`)
or a bare array of messages (what `std.json.encode(Vec<ChatMessage>)` produces in
main.blood). Invalid JSON returns `""`.

## Verified model/tokenizer facts (shard 1)

- `tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = qwen4`, `clean_spaces = false`,
  `add_bos_token = false`, `add_eos_token = false`, `eos_token_id = 248046` (`<|im_end|>`),
  `padding_token_id = 248044` (`<|endoftext|>`).
- `tokenizer.ggml.tokens`: 248320 strings (max len 128, none contains an ASCII space).
- `tokenizer.ggml.token_type`: 248044 NORMAL (ids 0..248043), 33 CONTROL (248044..248076),
  243 UNUSED (`[PAD...]`, 248077..248319).
- `tokenizer.ggml.merges`: 247587 entries; each is `left right` with one ASCII space; every
  merge result is a vocab token and no two pairs concatenate to the same string.
- The 33 control tokens are the special set (llama cache: CONTROL|USER_DEFINED|UNKNOWN,
  sorted by text length descending): `<|endoftext|> <|im_start|> <|im_end|>
  <|object_ref_start|> <|object_ref_end|> <|box_start|> <|box_end|> <|quad_start|>
  <|quad_end|> <|vision_start|> <|vision_end|> <|vision_pad|> <|image_pad|> <|video_pad|>
  <tool_call> </tool_call> <|fim_prefix|> <|fim_middle|> <|fim_suffix|> <|fim_pad|>
  <|repo_name|> <|file_sep|> <tool_response> </tool_response> <`think` open tag> <`think` close tag> <|audio_start|>
  <|audio_end|> <tts_pad> <tts_text_bos> <tts_text_eod> <tts_text_bos_single> <|audio_pad|>`.
- Token types in llama terms: 1 NORMAL, 2 UNKNOWN, 3 CONTROL, 4 USER_DEFINED, 5 UNUSED, 6 BYTE.

## Encode semantics (llama.cpp qwen4 path)

`tokenizer_pre == "qwen4"` maps to `LLAMA_VOCAB_PRE_TYPE_QWEN35` with `ignore_merges = true`
and `clean_spaces = false` (`llama-vocab.cpp`). `/tokenize` defaults are `add_special=false`,
`parse_special=true`; our `encode` matches those defaults (no BOS/EOS ever added).

1. Special-token partition: for each control token (longest text first), split every raw
   text fragment on exact occurrences of its text; matching spans become their token id,
   surrounding text becomes raw fragments (llama `tokenizer_st_partition`; control tokens
   have no LSTRIP/RSTRIP attr).
2. Pre-tokenizer (`unicode_split_qwen35`): the Qwen3.5 regex
   `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
   Ordered branches on UTF-8 codepoints with classes from llama's `unicode-data.cpp`
   flags (Unicode 16): letter (`\p{L}`), accent_mark (`\p{M}`), number (`\p{N}`),
   whitespace (explicit `unicode_set_whitespace` + `\s`? llama sets WHITESPACE only from
   that 25-codepoint set: 09 0A 0B 0C 0D 20 85 A0 1680 2000-200A 2028 2029 202F 205F 3000).
   Contraction fold: ASCII `A-Z -> a-z`, `U+017F -> 's'`.
   Punctuation branch consumes the leading space, the punct/symbol/control run, then any
   trailing `\r\n`. The `flags.as_uint() != 0` checks in llama are equivalent to "index in
   range" because every in-range codepoint has a nonzero flag word (verified: only the
   `0x110000` sentinel has flags 0), which matters because the Blood table keeps only the
   4 class bits (all other bytes are zero classed).
3. Byte-encode: each raw byte `b` maps through the GPT-2 `bytes_to_unicode` table
   (0x21..0x7E, 0xA1..0xAC, 0xAE..0xFF identity; the rest `0x100 + n` in ascending byte
   order: 0..0x20 -> 0x100..0x120, 0x7F..0xA0 -> 0x121..0x142, 0xAD -> 0x143).
4. ignore_merges: if the whole byte-encoded word is a vocab token, emit it directly.
5. BPE: initial symbols are UTF-8 characters of the word; repeatedly merge the adjacent
   pair with the lowest merge rank (tie impossible; same as llama's priority queue ordered
   by `(rank, left)`), key `"$left $right"` looked up in the merged rank map (first
   occurrence wins, matching `unordered_map::emplace`). Final symbols are looked up in the
   vocab; a missing symbol falls back to per-byte `< 0x80` single-byte token lookups
   (unreachable for this model: all 256 byte tokens exist and every merge result is in
   vocab, verified).
6. `decode`: control/unknown/user-defined tokens render their raw text; NORMAL tokens go
   through the GPT-2 byte decoder (`cp_to_byte`); tokens that fail the byte map render
   llama's `[UNK_BYTE_0x<hex>]<token text>]` marker; UNUSED/UNDEFINED tokens render
   nothing; BYTE tokens parse `<0xXX>`. Output bytes are decoded lossily to UTF-8
   (`clean_spaces` is false so no post-processing).

## Chat template (tokenizer.chat_template, 11373 bytes)

The template is stored from the GGUF (`check`-ed on load); `apply_chat` implements its
logic for `system` / `developer` (mapped to `system`) / `user` / `assistant` messages:

- Always starts with `<|im_start|>system\nReasoning effort is set to <effort>.<|im_end|>\n`,
  where effort defaults to `high` (`reasoning_effort` accepted).
- `system` / `user`: `<|im_start|><role>\n<content><|im_end|>\n`; content is a string, an
  array of parts (`"text"` parts concatenated; `image`/`image_url`, `video`/`video_url`,
  `audio`/`audio_url` emit the vision/video/audio placeholder triplets), `null`/absent ->
  empty, other JSON values render their raw JSON.
- `assistant`: reasoning from `reasoning_content` (or `reasoning`) trimmed, content
  trimmed, then `<|im_start|>assistant\n` + open think tag + reasoning + close think tag + content +
  `<|im_end|>\n` (tags written with `\x3c` escapes in source).
- If `add_generation_prompt` (default true): append `<|im_start|>assistant\n` + open think
  tag (+ close think tag when effort is `off`).
- Not implemented: `tool` role, `tool_calls`, tool-result reordering, `tools`/`render_tools`,
  `preserve_thinking=false`. Unknown roles are skipped. Trim is ASCII whitespace only
  (`std.text.trim_bytes` stops at bytes >= 128).
- llama-server `/apply-template` differs from the pure template for requests whose last
  message is `assistant`: it sets `continue_final_message=auto` and
  `add_generation_prompt=false` (prefill-assistant), dropping the trailing `<|im_end|>`.
  `apply_chat` renders the template only, so trailing-assistant requests are not
  byte-identical to `/apply-template`. Fixture cases therefore end with a user message.

## Parity evidence

Corpus (`engine/testdata/tok_corpus.json`): 51 varied strings (English, contractions,
Python/C/JSON code, digits, accents, combining marks, CJK, Korean, emoji/ZWJ, whitespace
runs, tabs/newlines/CRLF, punctuation, URLs, markdown, special tokens, Greek/Cyrillic/
Arabic/Hebrew/Thai/Devanagari, math symbols, ZWJ, NBSP, long words, long text). Expected ids
were produced by POST `/tokenize` (`{"content": text}`, defaults add_special=false,
parse_special=true); every case's `/detokenize` round-trip equals the input.

Commands (run from `engine/` with the model shards present):

```sh
# one-time per session: write the shard-1 header prefix the parity test reads
python3 ../tools/tok_probe.py header --out /tmp/qwen4-tok-header.gguf
BLOOD_NO_VERDICT_CACHE=1 blood test -k "tokenizer"
```

Results (2026-12-28):

- Model-free run: 7 picked / 7 passed (parity tests skip when their real-model inputs are absent).
- With the model present: 7/7 passed, including `tokenizer full-vocab parity against llama-server corpus`
  (51/51 encode parity, 51/51 decode identity) and the real-shard header test.
- Stress (`python3 ../tools/tok_probe.py stress --n 300` / `--n 1000`): 300 and 1000 seeded
  random strings (mixed scripts, marks, whitespace runs, special tokens, random code points)
  matched `/tokenize` id-for-id and `/detokenize` round-tripped exactly in Blood.
  (`testdata/tok_stress.json` is generated against the live server and not committed; the test
  skips it when absent.)
- Negative control: flipping one expected id in `tok_corpus.json` or `tok_stress.json` makes
  the parity test fail, so the comparison is live.
- A Python reference of the same algorithm (`tools/tok_probe.py ref-oracle`) matches the
  oracle on all 51 corpus cases; it is what generated `tok_tiny_cases.json`.

## Fixtures and tooling

- `engine/testdata/tok_tiny.gguf`: synthetic GGUF v3 shard (no tensors, 285 tokens: 256 byte
  tokens + 21 merge results, 6 special control tokens, 2 unused tokens, 21 merges, real
  11373-byte chat template) for model-free tests.
- `engine/testdata/tok_tiny_cases.json`: 16 tiny-vocab encode/decode cases (ids computed by
  the Python reference). `engine/testdata/tok_splits.json`: 65 pre-tokenizer split cases.
- `engine/testdata/tok_apply_chat.json`: 13 chat-render cases captured from
  `/apply-template` (all ending with user/system roles).
- `engine/testdata/tok_chat_template.txt`: the model's chat template (template copy).
- `engine/testdata/tok_unicode_ranges.json`: compressed llama unicode flag table
  (1921 ranges; bits number=2, letter=4, accent_mark=16, whitespace=256) — generated from
  `$LLAMA_DIR/src/unicode-data.cpp`.
- `engine/testdata/tok_corpus.json`: 51 oracle cases with ids.
- `tools/tok_probe.py`: `meta`, `header`, `oracle`, `apply-chat`, `ranges`, `fixture`,
  `splits`, `stress`, `ref-oracle`. Regenerate any fixture with it against a local model/server.

Regenerate sequence (from repo root):

```sh
python3 tools/tok_probe.py oracle        # -> engine/testdata/tok_corpus.json
python3 tools/tok_probe.py apply-chat    # -> engine/testdata/tok_apply_chat.json
python3 tools/tok_probe.py fixture       # -> engine/testdata/tok_tiny.gguf + tok_tiny_cases.json
python3 tools/tok_probe.py splits        # -> engine/testdata/tok_splits.json
python3 tools/tok_probe.py stress --n 300
BLOOD_NO_VERDICT_CACHE=1 blood test -k "tokenizer"
```

## Implementation notes

- The 1921-entry unicode range table and the 256-entry byte maps are compiled into
  `tokenizer.blood`; no runtime files are needed beyond the GGUF header.
- All private helpers are `tok_*`-prefixed and constants `TOK_*` because `priv` names share
  the `qwen4blood` package namespace with other modules (a plain `hex_digit` collided with
  `cpukernels_tests.blood`).
- Decode output goes through `std.text.from_utf8_lossy`; valid UTF-8 is unchanged, partial
  multi-byte sequences become U+FFFD (llama returns raw bytes; `str` requires valid UTF-8).
- `apply_chat` returns `""` on malformed JSON / empty template instead of failing.
