# qwen4blood CLI and HTTP API

`qwen4blood` is the Blood package `qwen4blood` (entry `qwen4blood.main`) under `engine/`.
It runs the Qwen4-35B-A3B (`qwen4exp`) trunk and exposes both a command-line interface and
an OpenAI-compatible HTTP server (a documented subset; no streaming).

Build (Blood 0.0.23):

```sh
sh cuda/build.sh                            # builds engine/vendor/lib/libqkernels.a + test binaries
cp /usr/local/cuda-12.4/lib64/libcudart.so* engine/vendor/lib/   # if not already present
cd engine
blood build qwen4blood.main -o qwen4blood
./qwen4blood info
blood run . -- info
```

The CUDA library defaults to `ARCH=sm_61` (GTX 1080); `nvcc`, `g++-13` and CUDA 12.4 are
required (see `docs/cuda.md`). The model directory defaults to
`$HOME/models/qwen4/UD-IQ4_XS` (the two `UD-IQ4_XS` GGUF shards); every subcommand accepts
`--model-dir DIR` to override it. `help`, `--help` and `-h` print the usage text.

## Subcommands

### `qwen4blood gen`

Generate text from a prompt.

```
qwen4blood gen [--prompt TEXT | --prompt-file PATH] [-n N] [--greedy] [--temp F] [--top-k N]
               [--top-p F] [--min-p F] [--seed N] [--stats] [--gpu-mb N]
               [--mtp [--mtp-k N] [--mtp-vocab N]] [--lookup|--no-lookup] [--lookup-k N]
               [--model-dir DIR]
```

| Flag | Default | Meaning |
|---|---|---|
| `--prompt TEXT` | — | Prompt text. One of `--prompt` / `--prompt-file` is required; positional words are appended to the prompt. |
| `--prompt-file PATH` | — | Read the prompt from a UTF-8 file (overrides `--prompt`). |
| `-n N` | `16` | Maximum number of tokens to generate. `--max-tokens` is an alias. |
| `--greedy` | off | Argmax decoding (equivalent to `--temp 0`). |
| `--temp F` | `1.0` | Sampling temperature. `0` (or negative) means greedy. `--temperature` is an alias. |
| `--top-k N` | `0` | Keep the `N` highest-probability tokens; `0` disables. |
| `--top-p F` | `1.0` | Nucleus sampling threshold; `>= 1` disables, `0 < p < 1` keeps the smallest set with cumulative probability >= `p`. |
| `--min-p F` | `0.0` | Drop tokens whose probability is below `min_p * max_prob`; `0` disables. Clamped to `[0, 1]`. |
| `--seed N` | `0` | Seed for the xorshift64* RNG (`0` maps to a fixed non-zero state). |
| `--stats` | off | Print timing and token counters before the final ids line (see below). |
| `--gpu-mb N` | auto | VRAM budget in MiB for offloading dense tensors and GPU expert layers to CUDA. When omitted, an automatic budget is used: free VRAM minus the 1280 MiB headroom (`GPU_AUTO_HEADROOM_MB`), capped at 7200 MiB (`GPU_AUTO_CAP_MB`); on an idle 8 GB GTX 1080 this uploads 10 expert layers (6.50 GB). `--gpu-mb 0` disables the GPU (CPU only); the numeric fallback field is 768 MiB. |
| `--seq-prefill` | off | Process the prompt one token at a time through `forward_token` instead of batched `forward_batch` (see `docs/prefill.md`). |
| `--lookup` | on for greedy | Enable prompt-lookup speculative decoding. Greedy requests use `generate_lookup` with `--lookup-k 6` by default; non-greedy requests never use lookup. Explicit `--lookup` on a non-greedy request is an error. |
| `--no-lookup` | — | Disable the greedy prompt-lookup default. |
| `--lookup-k N` | `6` | Lookup draft length; implies `--lookup`. |
| `--mtp` | off | Enable MTP (block 40) speculative decoding. Requires greedy sampling; mutually exclusive with an explicit `--lookup`. See `docs/mtp.md`. |
| `--mtp-k N` | `4` | MTP draft length per round; implies `--mtp`. |
| `--mtp-vocab N` | `65536` | MTP draft vocabulary truncation; implies `--mtp`. |
| `--model-dir DIR` | `$HOME/models/qwen4/UD-IQ4_XS` | Directory with the GGUF shards. |

`--mtp` also requires greedy sampling (`--greedy` or `--temp 0`). The greedy default is the
prompt-lookup path; `--no-lookup` forces plain sequential decode.

Sampler order: greedy/temperature -> `top_k` -> `top_p` -> `min_p` -> renormalize -> draw.
Generation stops on EOS token `248046` (`finish_reason = "stop"`) or after `-n` tokens
(`finish_reason = "length"`).

Output on stdout:

1. The decoded continuation text, followed by a newline.
2. If `--stats` is set, `key: value` lines: `load_ms`, `gen_ms`, `prompt_bytes`, `gpu_bytes`,
   `prompt_tokens`, `generated_tokens`, `finish_reason`, `tok_per_s`; plain `gen` also prints
   `prefill_ms`, `prefill_tok_per_s` and `decode_ms`. The lookup path additionally prints
   `lookup_k`, `lookup_rounds`, `lookup_drafted`, `lookup_accepted`, `lookup_accept_rate`,
   `lookup_acc_pos`, `lookup_verify_tokens`, `lookup_decode_steps`, `lookup_prefill_ms`,
   `lookup_draft_ms`, `lookup_verify_ms` and `lookup_rewind_ms`. The `--mtp` path prints the
   corresponding `mtp_*` counters (`mtp_k`, `mtp_vocab`, `mtp_rounds`, `mtp_drafted`,
   `mtp_accepted`, `mtp_accept_rate`, `mtp_acc_pos`, `mtp_steps`, `mtp_prefill_ms`,
   `mtp_draft_ms`, `mtp_verify_ms`, `mtp_verify_tokens`, `mtp_rewind_ms`, `mtp_repair_ms`,
   `mtp_fallback_tokens`, `mtp_draft_margin`, `mtp_draft_margin_min`, `mtp_draft_margin0`).
3. The final line is a JSON array of the generated token ids (for example
   `[11751, 13, 561]`), used by `tests/parity.py`.

Example:

```sh
blood run . -- gen --prompt "The capital of France is" -n 16 --greedy
blood run . -- gen --prompt-file prompt.txt -n 64 --temp 0.7 --top-k 40 --top-p 0.95 --min-p 0.05 --seed 7 --stats
```

### `qwen4blood logits`

Dump raw f32 logits for one prompt (see `docs/kld-eval.md` for the quality-gate workflow).

```
qwen4blood logits [--prompt TEXT | --prompt-file PATH] --out PATH [--positions last|all]
                  [--top N] [-n N | --force-ids IDS] [--seq-prefill] [--gpu-mb N] [--model-dir DIR]
```

| Flag | Default | Meaning |
|---|---|---|
| `--prompt TEXT` / `--prompt-file PATH` | — | Prompt text or file; one is required. |
| `--out PATH` / `-o PATH` | — | Output file for raw little-endian f32 logits, position-major (`n_positions * n_vocab` floats, 993280 bytes per position for `n_vocab=248320`). Required. |
| `--positions last` | default | Dump the final prompt position only. |
| `--positions all` | — | Dump every prompt position (batched `forward_batch_multi`, or one `forward_token` per token with `--seq-prefill`). |
| `--top N` | `0` | Include the top-N logits of the final position in the summary. |
| `-n N` / `--steps N` | `0` | After prefill, greedily continue N tokens, appending each step's logits (`1 + N` positions; `continuation_ids` holds the greedy tokens). |
| `--force-ids a,b,c` | — | After prefill, feed these token ids through `forward_token` (teacher forcing), appending each step's logits (`1 + len(ids)` positions). Mutually exclusive with `-n`. |
| `--seq-prefill` | off | Sequential prefill path for the prompt. |
| `--gpu-mb N` | auto | Same VRAM budget semantics as `gen`. |
| `--model-dir DIR` | default dir | Directory with the GGUF shards. |

Writes a JSON summary sidecar to `<out>.json` and prints it on stdout. Fields: `out`,
`n_vocab`, `n_positions`, `positions` (`last`/`all`), `prompt_tokens`, `prompt_ids`,
`continuation_ids`, `gpu_bytes`, `gpu_ms` (GPU enable/alloc/upload time), `prefill_ms`,
`after_ms` (continuation steps), `argmax`, `max_logit`, `top`.

### `qwen4blood tok`

Tokenize text and print the token ids as a JSON array on one line.

```
qwen4blood tok --text TEXT [--model-dir DIR]
qwen4blood tok [--model-dir DIR] WORD...
```

`--text TEXT` (alias `--content`) passes one literal string; positional words are joined
with single spaces. No BOS/EOS is added. Example:

```sh
blood run . -- tok --text "The capital of France is"
# [760, 6511, 314, 9338, 369]
```

### `qwen4blood info`

Print model metadata parsed from the first GGUF shard: `model_dir`, `shard`, `n_layer`,
`n_layer_all`, `n_embd`, `n_vocab`, `n_head`, `n_head_kv`, `n_expert`, `n_expert_used`,
`n_attn_layers`, `n_recr_layers`, and `rope_freq_base`.

```
qwen4blood info [--model-dir DIR]
```

### `qwen4blood serve`

Start the HTTP server (loopback `127.0.0.1` via `pkg/http` `http.serve`). Loads the model and
tokenizer once, then serves requests sequentially (requests are serialized under a mutex;
each request resets GPU slot state before decoding).

```
qwen4blood serve [--port N] [--gpu-mb N] [--model-dir DIR]
```

`--port` defaults to `8081` so it does not collide with the common llama.cpp port `8080`;
`-p` is an alias. `--gpu-mb` has the same auto/`0` semantics as `gen`.

## HTTP endpoints

All JSON responses use `Content-Type: application/json`.

| Method | Path | Request | Response |
|---|---|---|---|
| `GET` | `/health` | — | `{"status":"ok"}` |
| `GET` | `/v1/models` | — | `{"object":"list","data":[{"id":"qwen4-35b-a3b","object":"model","created":0,"owned_by":"qwen4blood"}]}` |
| `POST` | `/tokenize` | `{"content":"..."}` or `{"text":"..."}` | `{"tokens":[u32,...]}` |
| `POST` | `/v1/completions` | OpenAI completion request | OpenAI completion response |
| `POST` | `/v1/chat/completions` | OpenAI chat request | OpenAI chat response |

### `POST /tokenize`

Accepts `content` (llama.cpp convention) or `text`; `content` wins when both are non-empty.
Returns token ids with no BOS/EOS added.

### `POST /v1/completions`

Request fields (unknown fields are ignored; all have defaults):

| Field | Default | Meaning |
|---|---|---|
| `model` | `qwen4-35b-a3b` | Echoed in the response; empty uses the default id. |
| `prompt` | `""` | Prompt string (string prompts only; token-array prompts are not accepted). |
| `max_tokens` | `128` | Maximum tokens to generate. |
| `temperature` | `1.0` | `0` or negative selects greedy decoding. Greedy requests use the prompt-lookup path with k=6. |
| `top_k` | `0` | Top-k filter (`0` disables). |
| `top_p` | `1.0` | Top-p nucleus filter (`>= 1` disables). |
| `min_p` | `0.0` | Min-p filter (`0` disables). |
| `seed` | `0` | RNG seed. |
| `stream` | `false` | Must be `false`; `stream: true` is rejected with 400 `unsupported_parameter`. No SSE streaming. |

Response shape:

```json
{
  "id": "cmpl-0",
  "object": "text_completion",
  "created": 0,
  "model": "qwen4-35b-a3b",
  "choices": [
    {"text": " Paris", "index": 0, "logprobs": null, "finish_reason": "stop"}
  ],
  "usage": {"prompt_tokens": 5, "completion_tokens": 16, "total_tokens": 21}
}
```

`finish_reason` is `"stop"` when the tokenizer EOS id (`248046`) is generated (the EOS token is
not included in the returned text or `completion_tokens`), otherwise `"length"`. Response ids
increase per request (`cmpl-0`, `cmpl-1`, ...); `created` is always `0`; `logprobs` is `null`.

### `POST /v1/chat/completions`

Request fields are the same as `/v1/completions` but with `messages` instead of `prompt`:

```json
{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Hello"}],
  "max_tokens": 64,
  "temperature": 0.7,
  "top_k": 40,
  "top_p": 0.95,
  "min_p": 0.0,
  "seed": 1
}
```

Message `content` must be a string (multimodal content arrays are not supported). The server
renders the messages with the GGUF chat template (`apply_chat`) before tokenizing and generating.

Response shape:

```json
{
  "id": "chatcmpl-0",
  "object": "chat.completion",
  "created": 0,
  "model": "qwen4-35b-a3b",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "Hello!"},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
}
```

### Errors

- Malformed JSON request bodies answer `400` with
  `{"error":{"message":"invalid JSON request body","type":"invalid_request_error","param":null,"code":"invalid_json"}}`.
- `stream: true` on either completion endpoint answers `400`,
  `code: "unsupported_parameter"`, `param: "stream"`.
- `temperature < 0`, `top_p` or `min_p` outside `[0, 1]` answer `400`, `code: "invalid_value"`,
  with the offending `param`.
- Unknown paths answer `404`; wrong methods answer `405` (with `Allow`) from the router.

## Exit codes

- `0`: success (including `serve` returning after shutdown, and `help`).
- `1`: runtime failure (model load, I/O, server error).
- `2`: usage error (unknown subcommand, bad/missing flag, no arguments).

## Sampler details (`engine/sampler.blood`)

`SampleConfig` fields: `greedy`, `temperature`, `top_k`, `top_p`, `min_p`, `seed`, `stop_eos`.
The RNG is xorshift64*: `new(seed)` maps seed `0` to `0x9E3779B97F4A7C15`; `next_u64` is
wrapping, `next_f32` uses the top 24 bits divided by `2^24`. `sample(rng, logits, cfg)` picks the
token, `argmax(logits)` breaks ties by lowest index, and `should_stop(cfg, token, eos)` implements
the EOS stop rule. With `greedy` or `temperature <= 0`, `sample` returns `argmax(logits)`.

## Tests

```sh
cd engine
blood test --release          # 70 tests: config, tokenizer, ops, quant, model, kernel, MTP, serve
blood test sampler_tests.blood
blood test server.blood
```

Model-dependent tests skip when the GGUF shards are not present under the default model dir.
`engine/server.blood` contains a stub `Engine` test suite (no model, no socket) covering health,
models, tokenize, bad JSON 400, completions, chat completions, stream/sampling validation, 405
and 404. `tests/parity.py` and `scripts/regress.sh` gate tokenizer parity, greedy ids and KLD
(see `docs/validation.md` and `docs/kld-eval.md`).
