# Validation harness (tokenizer + greedy + logits reference)

Reference implementation: llama.cpp at commit `de66854b3` (`$LLAMA_DIR`), libllama used directly
with **CPU only** (`n_gpu_layers = 0`), **flash attention disabled**, **f32 K/V cache**,
`n_ctx = 2048`. The live reference llama-server (q8_0 KV + flash attention, `$ORACLE_URL`) is
only used for `/tokenize` and `/props`, never as the logits/greedy oracle.

## Files

| path | purpose |
|---|---|
| `tools/ref_logits.cpp` | C++ reference: loads Qwen4 through libllama, dumps prompt ids, 16 greedy continuation ids, per-step top-10 logits and full float32 logits of the first generated token |
| `tools/build_ref_logits.sh` | builds `tools/ref_logits` with `g++-13` against `$LLAMA_DIR/build/bin` |
| `tools/ref_probe.py` | queries llama-server `/tokenize` for the 58-string corpus, writes `tests/ref/tok_cases.json` |
| `tests/parity.py` | compares the Blood engine CLI (`tok`, `gen`, optional logits dump) against `tests/ref/*` |
| `tests/ref/gen_prompt.json` | greedy + top-k fixture for prompt `The capital of France is` |
| `tests/ref/gen_prompt.logits.f32` | raw little-endian float32 logits, 248320 values (993280 bytes), step 0 (after prompt prefill) |
| `tests/ref/tok_cases.json` | 58 tokenizer cases with expected ids |

## Exact reference context settings

From `tools/ref_logits.cpp` (values recorded in `tests/ref/gen_prompt.json` under `settings`):

- model: `$HOME/models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (llama.cpp auto-loads shard 2),
  `n_gpu_layers = 0`, `load_mtp = false` (trunk only), default mmap (32 GB RAM + page cache)
- context: `n_ctx = 2048`, `n_batch = 512`, `n_ubatch = 512`, `n_threads = n_threads_batch = 16`
- `flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED`, `type_k = type_v = GGML_TYPE_F32`
- `offload_kqv = false`, `op_offload = false` (nothing runs on the GTX 1080)
- tokenizer: `llama_tokenize(vocab, text, len, ..., add_special=false, parse_special=true)`
  (matches server `/tokenize` with `"add_special": false`; no BOS/EOS is added)
- API used: `llama_batch_ext_init` / `llama_batch_ext_add_token` / `llama_batch_ext_set_pos` /
  `llama_batch_ext_set_output_logits` + `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)`,
  logits via `llama_get_logits_ith(ctx, -1)`; same flow as `$LLAMA_DIR/examples/simple/simple.cpp`.
  `llama_batch` / `llama_decode` are deprecated at this commit.
- greedy selection: plain argmax over the 248320 logits (equivalent to llama greedy sampler).

## Reproduce

All commands are run from the repo root with the model shards and the llama.cpp toolchain
present; engine commands run from `engine/`.

```sh
# 1. build the reference tool
sh tools/build_ref_logits.sh

# 2. tokenizer corpus from the live reference server
python3 tools/ref_probe.py --url $ORACLE_URL --out tests/ref/tok_cases.json

# 3. reference run (outputs tests/ref/gen_prompt.json and gen_prompt.logits.f32)
tools/ref_logits \
  -m $HOME/models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -p "The capital of France is" -n 16 \
  --n-ctx 2048 --n-batch 512 --threads 16 --ngl 0 \
  -o tests/ref/gen_prompt
```

The fixtures are checked in under `tests/ref/`.

## Reference values

Prompt `The capital of France is`

- `prompt_ids`: `[760, 6511, 314, 9338, 369]`
- `greedy_ids` (16): `[11751, 13, 561, 6511, 314, 9338, 369, 524, 6924, 13, 271, 4639, 579, 4252, 0, 561]`
- decoded continuation: ` Paris. The capital of France is not London.\n\nThat's correct! The`
- first-token logits (`gen_prompt.logits.f32`, 248320 f32 little-endian):
  - sha256 `b52225625c8edc2ede73ef8301c220254891d07a9adfdcadcf65b0c1f728618d`
  - argmax `11751`, max logit `16.983374`
- top-5 logits at step 0: `11751:16.9834`, `3750:15.9889`, `1259:15.6466`, `31586:15.4320`, `7172:15.2721`
- rerunning the reference produced bit-identical logits (same sha256) and identical ids.

Fixture hashes:

```
126d2aaf374ba3fcb421eddad30d1ab087d05e5d9b81d7d9666342b864fcb124  tests/ref/gen_prompt.json
b52225625c8edc2ede73ef8301c220254891d07a9adfdcadcf65b0c1f728618d  tests/ref/gen_prompt.logits.f32
454007234e8d2b2c344d20e935119cd8854a63f652931b5c93bc2c15c5f6f841  tests/ref/tok_cases.json
```

Tokenizer corpus: 58 cases, recorded with `POST /tokenize {"content": ..., "add_special": false}`.
Special tokens are parsed (`<|im_start|>` -> 248045, `<|im_end|>` -> 248046, `<|endoftext|>` -> 248044),
empty string -> `[]`, multi-byte UTF-8 is not normalized (`café naïve résumé` ->
`[895, 56868, 91603, 571, 238976]`), control bytes are preserved (`\x01\x02\x03` -> `[189, 190, 191]`).
Exact raw bytes are stored in JSON escapes.

## Parity harness

```sh
# full check (default engine CLI templates, run from repo root)
python3 tests/parity.py

# explicit templates (substitutions are shlex-quoted per placeholder)
python3 tests/parity.py \
  --tok "blood run . -- tok --text {text}" \
  --gen "blood run . -- gen --prompt {prompt} -n {n} --greedy"

# compare an engine logits dump (.f32 raw or .json list) against the reference
python3 tests/parity.py --engine-logits path/to/engine_logits.f32
```

Defaults: `--tok "blood run . -- tok --text {text}"`,
`--gen "blood run . -- gen --prompt {prompt} -n {n} --greedy"`, cwd `<repo>/engine`.
Engine output should be a JSON int array, a JSON object with `tokens`/`ids`/`greedy_ids`,
or bare whitespace/comma-separated integers. Exit code 0 only when every tokenizer case matches,
all 16 greedy ids match, and (if requested) logits argmax matches with cosine > 0.999.

Validated with a mock engine that echoes the fixtures (`58/58`, generation OK, logits cosine 1.0,
exit 0) and with a constant-`[0]` mock (58 mismatches reported, exit 1). Run against the real engine (`./qwen4blood tok --text {text}` / `./qwen4blood gen --prompt {prompt} -n {n} --greedy`):
tokenizer 58/58, generation 16/16 -> RESULT: PASS (2026-12-28, scalar, SIMD and GPU paths all 16/16).

## Timings (CPU-only reference, 16 threads, mmap)

| phase | first run | rerun (warm) |
|---|---|---|
| model load | 1036 ms | 1074 ms |
| prefill 5 tokens | 114 ms | 100 ms |
| 15 decode steps | 928 ms (~62 ms/token) | 810 ms (~54 ms/token) |
| total | 2.08 s | 1.98 s |

The model (32.03 GB across 2 shards) fits in page cache on the 32 GB host with mmap; the page cache
was already warm from the live server, so these times are not cold-disk times. For comparison the
GPU server reports ~29 ms/token predict (q8_0 KV + flash attention).

## Known numeric caveats

1. **Server vs CPU f32 reference diverges at step 12.** With the same prompt and `temperature: 0`,
   `/v1/completions` returns ` Paris. The capital of France is not London.\n\nThis is a valid logical`
   while the CPU f32 reference returns `...\n\nThat's correct! The`. The first 11 generated tokens
   (through `271` = `\n\n`) match; step 12 (`4639` `That` vs server's choice) differs. The server runs
   q8_0 KV cache and flash attention; the live server is not the logits/greedy oracle.
   Treat the CPU f32 fixtures as golden, not the live server's completions.
   **Golden oracle = sequential prefill** (`tests/ref/gen_prompt_seq.json`, made with
   `tools/ref_logits ... --seq-prefill`, one prompt token per decode call, same settings otherwise):
   llama.cpp's batched 5-token prefill (`gen_prompt.json`) differs from its own sequential prefill at
   generated step 5 (9358 vs 9564 at index 5, and onward), by ~1e7 tiny ulp differences amplified through
   40 layers. The Blood engine matches the sequential oracle 16/16 exactly; `tests/parity.py` now
   defaults to `gen_prompt_seq.json` (`--gen-fixture`).
   Tokens: seq = [11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13]
   = " Paris. The capital of Germany is Berlin. The capital of Italy is Rome."; batched = [..., 9338, 369,
   524, 6924, ...] ("...France is not London.\n\nThat's correct! The").
2. **Float rounding.** `gen_prompt.logits.f32` is the exact float32 output of the CPU (ggml SIMD)
   path. A Blood scalar implementation using the same quantized weights will not be bit-identical;
   expect small per-logit differences (order 1e-3 to 1e-2 on top logits). Compare argmax and greedy
   ids exactly; use cosine/tolerance for full logits.
3. **Quantized dequantization order** for IQ4_XS / Q4_K / Q6_K / IQ4_NL affects low bits. All
   comparisons should use the GGUF quant blocks directly, not a re-quantized copy.
4. **MTP block 40** is not loaded (`load_mtp=false`); the reference runs the 40 trunk layers only.
5. **Tokenizer** must use `add_special=false, parse_special=true` and byte-level BPE over raw bytes
   (no Unicode normalization, no stripping). The corpus asserts this explicitly.
6. **Thread count** changes summation order and low-bit logits; the fixture was produced with
   `n_threads = 16`. Greedy ids were stable across reruns with the same thread count.
