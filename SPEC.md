# qwen4blood technical specification

## 1. Scope

`qwen4blood` is a from-scratch inference engine for **Qwen4-35B-A3B** (`qwen4exp` GGUF architecture) written in the Blood language (compiler 0.0.23). It implements single-sequence text inference as a hybrid split: dense tensors (attention, GDN recurrences, hyper-connections, shared expert, router, output head) run on a CUDA GPU with sm_61 kernels, while sparse MoE expert weights run on the CPU when VRAM is limited. A full CPU SIMD path and a scalar reference path are also available, and `--gpu-mb 0` selects a CPU-only run.

The engine provides a CLI (`gen`, `logits`, `tok`, `info`, `serve`) and a loopback HTTP server with OpenAI-compatible endpoints. Reference measurements in this document were taken on an x86-64 host with an AVX-512 CPU (Ryzen 7 7800X3D), 32 GB DDR5, a GTX 1080 8 GB (sm_61) and CUDA 12.4.

## 2. Model architecture

Everything in this section is parsed from the GGUF metadata and confirmed against the tensor inventory in `docs/tensors-raw.txt` (912 tensors across two shards).

### 2.1 Hyperparameters

| Parameter | Value |
|---|---|
| `general.architecture` | `qwen4exp` |
| Blocks | 41: blocks 0..39 trunk, block 40 MTP (`nextn_predict_layers = 1`) |
| `embedding_length` | 2048 |
| Vocabulary | 248320; EOS token id 248046; padding id 248044 |
| Attention heads | 16 query heads, 2 KV heads (GQA group of 8) |
| Head dimension | 256 (key and value); `kq_scale = 1/sqrt(256) = 0.0625` |
| Attention layers | 10 in the trunk, `il % 4 == 3` (3, 7, ..., 39); block 40 also has attention |
| GDN recurrent layers | 30 in the trunk: 0, 1, 2, 4, 5, 6, ..., 38 |
| MoE | 256 experts, top-8 used per token, `expert_feed_forward_length = 512`, shared expert intermediate 512 |
| QSA indexer | 4 heads, key length 128, `top_k = 2048`, block pool ratio 4 |
| RoPE | `dimension_count = 64`, sections `[11, 11, 10, 0]`, `freq_base = 1e7`, IMRoPE type |
| Hyper-connections | 4 streams, low-rank 256, `hc_dim = 4 * 2048 = 8192` |
| GDN | `conv_kernel = 4`, `state_size = 128`, `group_count = 16` (k heads), `time_step_rank = 32` (v heads), `inner_size = 4096` |
| RMSNorm epsilon | 1e-6 |
| PLE | Layer 1 only; `ngram_size = 3`, `heads_per_ngram = 8` (16 heads), head dim 128, conv kernel 4 |
| Tokenizer | GPT-2 style byte-level BPE, `tokenizer.ggml.pre = qwen4`, vocab and merges from GGUF KV, chat template in GGUF KV |

### 2.2 Block structure

Each trunk block `il` runs:

1. `mixed, inject = hc_mix(res, hc_attn_*)`
2. `cur = attention_layer(mixed)` if `il % 4 == 3`, else `gdn_layer(mixed)`
3. `res = hc_combine(res, cur, inject)`
4. `mixed, inject = hc_mix(res, hc_ffn_*)`
5. `cur = moe_layer(mixed)`
6. `res = hc_combine(res, cur, inject)`

Layer 1 also applies the PLE module to `res` before its attention `hc_mix`. After the 40 trunk layers, `hc_head_mix` reduces the 4-stream residual to 2048 values and `output.weight` projects to vocabulary logits. All intermediates are F32.

### 2.3 Attention layers and QSA

- `attn_q` is `[2048, 8192]`: per head one 256-wide query slice followed by a 256-wide gate slice. `attn_k` and `attn_v` are `[2048, 512]` (2 KV heads x 256); `attn_output` is `[4096, 2048]`.
- Per-head RMSNorm weights `attn_q_norm` and `attn_k_norm` have length 256. IMRoPE is applied to the first 64 dimensions of Q and K only (pairs `(k, k+32)`, plain rotation for text where all four M-RoPE lanes carry the same position).
- QSA selects which KV cells an attention head may read. Blocks of 4 cells are pooled: the pooled key is the mean of the 4 raw keys followed by IMRoPE. The indexer has 4 heads of width 128; its score is `(1/sqrt(128)) * sum_h relu(q_h . pooled_b)`. A token keeps at most `min(n_pool, top_k / 4) = min(n_pool, 512)` blocks plus the tail cells of the current incomplete block. Every cell of a selected block is visible. For prompts shorter than 512 tokens the mask equals the causal mask.
- Attention output is multiplied by `sigmoid(gate)` per head, then projected by `attn_output`.

### 2.4 GDN recurrent layers

- `attn_qkv_gate` is `[2048, 12288]`, rows `[q 2048 | k 2048 | v 4096 | z 4096]`.
- q and k are L2-normalized per head (128 dims, 16 k/q heads). `ssm_beta_alpha` `[2048, 64]` yields `[beta 32 | alpha 32]`.
- A causal conv1d with kernel 4 runs over the 8192 q/k/v channels; its state keeps the previous 3 vectors.
- The delta-rule state is `M[32 v heads][128][128]` (one 128x128 matrix per v head). Each v head `hv` reads key/query head `hv % 16`; the update applies the per-head decay gate, the beta-scaled correction and the delta-rule outer product.
- Output per v head is gated by RMSNorm with `sigmoid(z)` and scaled by `1/sqrt(128)`, then projected by `ssm_out` `[4096, 2048]`.
- Fixed tensors: `ssm_conv1d` `[4, 8192]` F32, `ssm_a` and `ssm_dt.bias` `[32]` F32, `ssm_norm` `[128]` F32.

### 2.5 MoE and shared expert

- Router `ffn_gate_inp` `[2048, 256]` F32; softmax over the 256 expert scores; top-8 selected and renormalized.
- Expert tensors per layer: `ffn_gate_exps` `[2048, 512]` IQ4_XS, `ffn_up_exps` same shape, `ffn_down_exps` `[512, 2048]` Q4_K, each with 256 experts. SwiGLU intermediate width 512.
- Shared expert: `ffn_gate_shexp` and `ffn_up_shexp` Q8_0 `[2048, 512]`, `ffn_down_shexp` Q8_0 `[512, 2048]`, weighted by `sigmoid(ffn_gate_inp_shexp . x)` and added to the routed output.
- Grouped prefill shares a weight decode across 2..8 tokens per block and must return the same values as the single-token path (see 8).

### 2.6 PLE module (layer 1)

- Per-layer n-gram hash embedding table `per_layer_token_embd` `[128, 160003584]` IQ4_NL, 16 heads of width 128. Heads 0..7 hash the previous 2-token n-gram, heads 8..15 the previous 3-token n-gram; a missing or EOS predecessor cuts the n-gram.
- Hash rows are `token * multiplier mod head_vocab_size + head_offset` in wrapping u64 arithmetic, with multipliers `[23703573157769, 20109073645365, 8052911324071]`.
- A conv with kernel 4 and dilation 3 runs over the 8192-wide stream history (9 history slots); `ple_key` `[2048, 8192]` and `ple_value` `[2048, 2048]` BF16 plus `ple_norm_key`, `ple_norm_query`, `ple_norm_conv` gamma vectors mix the PLE result into the residual before layer 1 attention.

### 2.7 Hyper-connections and output head

- The residual `res` is `[n_embd = 2048, hc = 4]`, flat index `e + 2048 * stream`.
- `hc_mix` RMS-normalizes each stream with `hc_attn_norm` / `hc_ffn_norm` gamma `[2048, 4]` (the GGUF values are pre-folded as `1 + w`), applies the down projection `[8192, 260]` where rows 0..255 are the low-rank part and rows 256..259 the 4 inject values, applies SiLU to the low-rank part, applies the up projection `[256, 8192]` (Q6_K) and mixes streams by `sigmoid(gate) / 4`.
- `hc_combine` adds `block_out * 2 * sigmoid(inject[s])` into each stream `s`.
- The head uses `output_hc_norm` `[8192]`, `output_hc_down` `[8192, 256]` Q8_0 and `output_hc_up` `[256, 8192]` Q8_0 to produce 2048 values; `output.weight` is `[2048, 248320]` Q6_K.

### 2.8 MTP block 40

Block 40 has the attention, MoE, hyper-connection and indexer tensors of a trunk layer plus `nextn.eh_proj` `[4096, 2048]`, `nextn.enorm` `[2048]`, `nextn.hnorm` `[8192]` and `nextn.hc_head_norm/down/up`. The default inference path runs the 40-layer trunk only. `gen --mtp` enables block 40 as a speculative draft head; it requires greedy sampling, conflicts with an explicit `--lookup`, and is not used by the server or by default decoding.

### 2.9 Tokenizer and chat template

Byte-level BPE loaded from the GGUF KV (`tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = qwen4`, vocabulary 248320, merges). Tokenization operates on raw bytes with no Unicode normalization and no stripping, parses special tokens (`<|im_start|>` 248045, `<|im_end|>` 248046, `<|endoftext|>` 248044), and adds no BOS or EOS. `apply_chat` renders `messages` with the GGUF `tokenizer.chat_template`.

## 3. Memory systems

### 3.1 Host KV cache

- The host KV cache is a flat F32 vector, one cell per token, holding all 10 attention layers for the sequence. Per cell and layer: K `[2 heads, 256]` (2048 bytes) then V `[2 heads, 256]` (2048 bytes), so 1024 floats per layer and 40,960 bytes per token across all 10 layers.
- K is stored after per-head RMSNorm and IMRoPE; V is stored as projected. One indexer raw-key slot per attention layer holds the last 4 cells (used to build the next pooled block); pooled keys are stored per 4-cell block per attention layer (128 bytes per 4 tokens per layer).
- The device attention kernels accept at most `QK_ATTN_BATCH_MAX_KV = 8192` cells per layer; 8192 tokens is the supported context ceiling. Longer contexts exceed the device kernel limit and fall back to the host attention path.

### 3.2 Q8 KV shadow

- On the GPU, each attention slot can hold a device-only int8 KV shadow alongside the F32 KV data. Each cell's 1024 KV values are quantized into blocks of 32 signed int8 values with one F32 scale per block: 1152 bytes per cell instead of 4096 bytes (about 3.55x smaller).
- Dequantization is `q * scale` with a magic-float bias conversion and is exact for signed int8. The tiled prefill and split-K decode kernels load the Q8 tile into shared memory and dequantize to float4 tiles; the inner math is identical to the F32 kernels.
- The shadow costs about 28 percent extra VRAM per attention slot because the F32 shadow is retained. It is enabled by default and disabled with `Q4B_ATTN_Q8=0`. Host KV stays F32; newly uploaded cells are quantized on upload.

### 3.3 GDN state

Per recurrent layer, independent of sequence length:

- Conv state: 3 vectors of 8192 channels, F32 = 98,304 bytes.
- Matrix state: `32 * 128 * 128` F32 = 2,097,152 bytes.
- Across 30 layers this is 65,863,680 bytes (about 62.8 MiB); including the PLE conv history the fixed recurrent state is 66,158,592 bytes.

### 3.4 PLE state

Layer 1 keeps a conv history of `9 * 8192` F32 (294,912 bytes) and the last two token ids.

### 3.5 HC residual

- During prefill of `nt` tokens the residual buffer is `[nt, 2048, 4]` F32 (32 KB per token).
- When the hyper-connection tensors are uploaded, the residual chain can stay in a device buffer across layers: `gpu_hc_res_load` / `gpu_hc_res_store` move it across the PLE layer and head boundaries, and `hc_combine_dev` runs inside the fused `qk_h_hc_mix_q8x` kernel. The host copy is loaded and stored where the device chain is not available. If a GPU kernel call fails, that operation falls back to the host path.

### 3.6 State sizes

| State | Per layer | Layers | Size |
|---|---:|---:|---:|
| KV cache (K + V, F32) | 4,096 B per token | 10 | 40,960 B per token (335.5 MB at 8192 tokens) |
| Indexer pooled keys | 128 B per 4 tokens | 10 | 320 B per token |
| GDN conv history | 98,304 B fixed | 30 | 2,949,120 B |
| GDN matrix state | 2,097,152 B fixed | 30 | 62,914,560 B |
| PLE conv history | 294,912 B fixed | 1 | 294,912 B |
| PLE token history | 8 B fixed | 1 | 8 B |

## 4. Quantization support

| Kind | GGML type id | Elements per block | Bytes per block |
|---|---:|---:|---:|
| F32 | 0 | 1 | 4 |
| F16 | 1 | 1 | 2 |
| Q8_0 | 8 | 32 | 34 |
| Q4_K | 12 | 256 | 144 |
| Q5_K | 13 | 256 | 176 |
| Q6_K | 14 | 256 | 210 |
| IQ4_NL | 20 | 32 | 18 |
| IQ4_XS | 23 | 256 | 136 |
| BF16 | 30 | 1 | 2 |

- `kind_of` maps GGML type ids to these kinds; an unknown type id fails model loading.
- `dequant_row` converts any whole number of blocks to F32. Quantized GEMV paths read the GGUF block layouts directly (no requantization).
- The weight store memory-maps both GGUF shards read-only, resolves tensors by name across shards, and exposes row byte spans. Model validation on load requires the full set of token embedding, output, PLE table, output hyper-connection, per-block hyper-connection, MoE, shared-expert, attention/GDN and PLE tensors.
- CPU activation quantization mirrors ggml's `vec_dot_type` behavior. The GPU path uses dp4a kernels by default and an fp32 fallback selectable with `Q4B_GPU_FP32=1`.

## 5. CLI contracts

Binary: `qwen4blood`, built from the Blood package `qwen4blood` under `engine/` (entry `qwen4blood.main`).

Conventions:

- Exit codes: `0` success, `1` runtime failure (model load, I/O, server failure), `2` usage error (unknown subcommand, missing or bad flag). `help`, `--help`, `-h` print usage and exit 0; no arguments print usage and exit 2.
- `--model-dir DIR` overrides the default model directory `$HOME/models/qwen4/UD-IQ4_XS`. The first `.gguf` file in sorted name order supplies metadata and the tokenizer; model load maps all shards in the directory.
- stdout carries data (text, ids, JSON); diagnostics go to stderr.
- `--gpu-mb N` sets the VRAM budget in MB; the default is `auto` (section 7). `--gpu-mb 0` disables the GPU.

### 5.1 `gen`

```
qwen4blood gen [--prompt TEXT | --prompt-file PATH] [-n N] [--greedy] [--temp F]
               [--top-k N] [--top-p F] [--min-p F] [--seed N] [--stats]
               [--gpu-mb N] [--seq-prefill]
               [--mtp [--mtp-k N] [--mtp-vocab N]]
               [--lookup|--no-lookup] [--lookup-k N] [--model-dir DIR]
```

| Flag | Default | Contract |
|---|---|---|
| `--prompt TEXT` | none | Prompt text; one of `--prompt` / `--prompt-file` is required. Bare positional words are appended joined with spaces. |
| `--prompt-file PATH` | none | Read the prompt from a file verbatim (a trailing newline is part of the prompt); overrides `--prompt`. |
| `-n N`, `--max-tokens N` | 16 | Maximum number of tokens to generate. |
| `--greedy` | off | Argmax decoding. Equivalent to `--temp 0`. |
| `--temp F`, `--temperature F` | 1.0 | Sampling temperature; `<= 0` selects greedy decoding. |
| `--top-k N` | 0 | Keep the N highest-probability tokens; 0 disables. |
| `--top-p F` | 1.0 | Nucleus threshold; `>= 1` disables. |
| `--min-p F` | 0.0 | Drop tokens below `min_p * max_prob`; 0 disables. |
| `--seed N` | 0 | Seed for the xorshift64* RNG (0 maps to a fixed non-zero state). |
| `--stats` | off | Emit timing and counter lines before the final ids line. |
| `--gpu-mb N` | auto | VRAM budget in MB; 0 runs CPU-only. |
| `--seq-prefill` | off | Prefill one token at a time through the sequential path instead of batched prefill. |
| `--mtp` | off | Enable the MTP draft head (block 40). Requires greedy; conflicts with an explicit `--lookup`. |
| `--mtp-k N` | 4 | MTP draft depth; implies `--mtp`. |
| `--mtp-vocab N` | 65536 | MTP draft vocabulary truncation; implies `--mtp`. |
| `--lookup`, `--no-lookup` | lookup on | Prompt lookup drafting. It is active by default when decoding greedily without MTP; `--no-lookup` disables it. An explicit `--lookup` requires greedy. |
| `--lookup-k N` | 6 | Lookup draft length; implies `--lookup`. |
| `--model-dir DIR` | `$HOME/models/qwen4/UD-IQ4_XS` | Model directory. |

Semantics:

- Sampling order: greedy/temperature, `top_k`, `top_p`, `min_p`, renormalize, draw. Greedy or temperature `<= 0` returns the argmax (ties broken by lowest index). Generation stops on EOS (248046) with `finish_reason = "stop"`, else at `-n` tokens with `finish_reason = "length"`. EOS is not included in the returned tokens or text.
- Lookup mode (`generate_lookup`): greedy-only drafting from the prompt/context, verification against the model logits, state snapshot/rewind on mismatch, with sequential decoding fallback when no draft is available.
- `-n 0` returns an empty result with `finish_reason = "length"`.

stdout layout:

1. Continuation text followed by a newline.
2. With `--stats`, key-value lines (see below).
3. Final line: JSON array of generated token ids.

`--stats` fields: plain path emits `load_ms`, `gen_ms`, `prefill_ms`, `prefill_tok_per_s`, `decode_ms`, `prompt_bytes`, `gpu_bytes`, `prompt_tokens`, `generated_tokens`, `finish_reason`, `tok_per_s`. Lookup path emits `load_ms`, `gen_ms`, `prompt_bytes`, `gpu_bytes`, `prompt_tokens`, `generated_tokens`, `finish_reason`, `lookup_k`, `lookup_rounds`, `lookup_drafted`, `lookup_accepted`, `lookup_accept_rate`, `lookup_acc_pos`, `lookup_verify_tokens`, `lookup_decode_steps`, `prefill_ms`, `prefill_tok_per_s`, `decode_ms`, `lookup_prefill_ms`, `lookup_draft_ms`, `lookup_verify_ms`, `lookup_rewind_ms`, `tok_per_s`. MTP path emits `load_ms`, `gen_ms`, `prompt_bytes`, `gpu_bytes`, `prompt_tokens`, `generated_tokens`, `finish_reason`, `mtp_k`, `mtp_vocab`, `mtp_rounds`, `mtp_drafted`, `mtp_accepted`, `mtp_accept_rate`, `mtp_acc_pos`, `mtp_steps`, `mtp_prefill_ms`, `mtp_draft_ms`, `mtp_verify_ms`, `mtp_verify_tokens`, `mtp_rewind_ms`, `mtp_repair_ms`, `mtp_fallback_tokens`, `mtp_draft_margin`, `mtp_draft_margin_min`, `mtp_draft_margin0`, `tok_per_s`.

### 5.2 `logits`

```
qwen4blood logits [--prompt TEXT | --prompt-file PATH] --out PATH
                  [--positions last|all] [--top N] [-n N | --force-ids IDS]
                  [--seq-prefill] [--gpu-mb N] [--model-dir DIR]
```

| Flag | Default | Contract |
|---|---|---|
| `--prompt TEXT` / `--prompt-file PATH` | none | Required prompt source. |
| `--out PATH`, `-o PATH` | none | Required output path. |
| `--positions last\|all` | last | Dump the final prompt position only, or every prompt position (batched `forward_batch_multi`, or per-token with `--seq-prefill`). |
| `--top N` | 0 | Include top-N logits of the final position in the summary. |
| `-n N`, `--steps N` | 0 | After prefill, greedily continue N tokens and append each step's logits. |
| `--force-ids IDS` | none | Comma-separated token ids fed through the single-token path (teacher forcing). Mutually exclusive with `-n`. |
| `--seq-prefill` | off | Sequential prefill path for the prompt. |
| `--gpu-mb N` | auto | VRAM budget; 0 runs CPU-only. |
| `--model-dir DIR` | default dir | Model directory. |

Output: raw little-endian F32 logits, position-major, `n_positions * n_vocab` floats (993,280 bytes per position at n_vocab 248320), written atomically to `--out`; a JSON sidecar at `<out>.json`; and the same summary as one JSON line on stdout. `n_positions = (positions == all ? prompt_tokens : 1) + continuation length`. Summary fields: `out`, `n_vocab`, `n_positions`, `positions`, `prompt_tokens`, `prompt_ids`, `continuation_ids`, `gpu_bytes`, `gpu_ms`, `prefill_ms`, `after_ms`, `argmax`, `max_logit`, `top` (array of `{"id", "logit"}`).

### 5.3 `tok`

```
qwen4blood tok [--text TEXT | --content TEXT] [WORD...] [--model-dir DIR]
```

Prints token ids as a JSON array on one line. `--content` is an alias for `--text`; positional words are joined with single spaces. Requires non-empty text (exit 2 otherwise). No BOS/EOS is added.

### 5.4 `info`

```
qwen4blood info [--model-dir DIR]
```

Prints `key: value` lines parsed from the first shard: `model_dir`, `shard`, `n_layer`, `n_layer_all`, `n_embd`, `n_vocab`, `n_head`, `n_head_kv`, `n_expert`, `n_expert_used`, `n_attn_layers`, `n_recr_layers`, `rope_freq_base`.

### 5.5 `serve`

```
qwen4blood serve [--port N] [--gpu-mb N] [--model-dir DIR]
```

`--port` / `-p` defaults to 8081. Loads the model and tokenizer once, binds loopback `127.0.0.1`, and serializes all requests behind one mutex. Prints `qwen4blood serve: listening on http://127.0.0.1:<port>` to stderr. Exits 1 if loading or serving fails.

## 6. Server protocol

All responses are JSON with `Content-Type: application/json`. The model id is `qwen4-35b-a3b`, `owned_by: "qwen4blood"`.

### 6.1 Routes

| Method | Path | Request body | Success response |
|---|---|---|---|
| GET | `/health` | none | `{"status":"ok"}` |
| GET | `/v1/models` | none | `{"object":"list","data":[{"id":"qwen4-35b-a3b","object":"model","created":0,"owned_by":"qwen4blood"}]}` |
| POST | `/tokenize` | `{"content": str}` or `{"text": str}` | `{"tokens": [u32, ...]}` |
| POST | `/v1/completions` | OpenAI-style completion fields | `{"id":"cmpl-N","object":"text_completion","created":0,"model":str,"choices":[{"text":str,"index":0,"logprobs":null,"finish_reason":str}],"usage":{"prompt_tokens":u64,"completion_tokens":u64,"total_tokens":u64}}` |
| POST | `/v1/chat/completions` | OpenAI-style chat fields with `messages` | `{"id":"chatcmpl-N","object":"chat.completion","created":0,"model":str,"choices":[{"index":0,"message":{"role":"assistant","content":str},"finish_reason":str}],"usage":{...}}` |

### 6.2 Request semantics

- For `/tokenize`, `content` wins over `text` when both are non-empty. No BOS/EOS is added.
- `/v1/completions` fields and defaults: `model` `""`, `prompt` `""` (string prompts only), `max_tokens` 128, `temperature` 1.0, `top_k` 0, `top_p` 1.0, `min_p` 0.0, `seed` 0, `stream` false. Unknown fields are ignored.
- `/v1/chat/completions` takes `messages` (`[{"role": str, "content": str}]`) with the same sampling fields and defaults. Message content must be a string. Messages are rendered with the GGUF chat template before tokenization.
- A request is greedy when `temperature <= 0`. Greedy requests use prompt lookup with k = 6; non-greedy requests use the sampler. Each request starts from a fresh sequence state.
- `model` is echoed in the response; an empty or absent value uses `qwen4-35b-a3b`.
- `id` uses a per-server atomic counter: `cmpl-0`, `cmpl-1`, ... for completions and `chatcmpl-0`, ... for chat. `created` is 0.
- `finish_reason` is `"stop"` when EOS 248046 is generated (EOS is not included in text or `completion_tokens`) and `"length"` otherwise. `usage.total_tokens = prompt_tokens + completion_tokens`.

### 6.3 Status codes and error envelope

Errors return `{"error":{"message":str,"type":str,"param":str|null,"code":str}}`.

| Status | Condition | `type` | `param` | `code` |
|---|---|---|---|---|
| 200 | success | | | |
| 400 | malformed JSON body | `invalid_request_error` | null | `invalid_json` |
| 400 | `stream: true` on completions or chat | `invalid_request_error` | `stream` | `unsupported_parameter` |
| 400 | `temperature < 0` | `invalid_request_error` | `temperature` | `invalid_value` |
| 400 | `top_p < 0` or `top_p > 1` | `invalid_request_error` | `top_p` | `invalid_value` |
| 400 | `min_p < 0` or `min_p > 1` | `invalid_request_error` | `min_p` | `invalid_value` |
| 404 | unknown path | | | |
| 405 | known path, wrong method | | | |

There is no SSE streaming; `stream: true` is always rejected with 400.

## 7. GPU budget rules

- **Auto budget** (default): at enable time, query free VRAM. `budget = min(free_vram - 1280 MB, 7200 MB)`, rounded down to whole MB; if free VRAM is at or below 1280 MB the budget is 0 and the run is CPU-only. The 1280 MB headroom covers attention slots, KV shadows and runtime allocations.
- **Explicit budget**: `--gpu-mb N` sets `N * 1048576` bytes. `--gpu-mb 0` skips CUDA initialization and uploads entirely.
- **Upload order**: candidate tensors are `output.weight`, `output_hc_down/up`, and per trunk block the attention/GDN/shared-expert/router/hyper-connection/PLE tensors (plus block 40 tensors when present), sorted by size descending. Each tensor is uploaded only if `used + size <= budget`. Next, every GDN `ssm_beta_alpha` (Q8_0) is uploaded if allocation succeeds. Finally, MoE expert tensors are uploaded per layer as a complete `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps` triplet only when the whole triplet fits in the remaining budget.
- Tensors that do not fit, fail allocation or fail upload stay memory-mapped on the host and are computed by CPU kernels. A failed GPU call for an operation falls back to the CPU implementation for that operation. If `qk_init` fails, the whole run is CPU-only.
- `gpu_bytes` (stats and logits summary) is the total number of uploaded tensor bytes. On the 8 GB reference card the auto budget uploads the dense set plus 10 expert layers, about 6.50 GB.
- Environment toggles: `Q4B_ATTN_Q8=0` disables the Q8 KV shadow and uses the F32 attention path; `Q4B_GPU_FP32=1` selects fp32 GPU arithmetic instead of the dp4a path; `BLOOD_THREADS` sets the CPU thread count. GPU processes should be serialized on one card (the helper scripts use a lock file).

## 8. Determinism and validation invariants

1. **Oracle fixture.** `tests/ref/gen_prompt_seq.json` holds the llama.cpp CPU F32 sequential-prefill greedy continuation for the 5-token prompt `The capital of France is`: `[11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13]`. Reference settings: `n_gpu_layers = 0`, F32 KV cache, flash attention disabled, `n_ctx = 2048`, `n_batch = 512`, 16 threads, no BOS/EOS, plain argmax.
2. **Greedy equality.** `gen --greedy -n 16` on that prompt must return those 16 ids. `--gpu-mb 0` is enforced by `scripts/regress.sh` (16/16); the auto budget also matches 16/16 (router sums accumulated in F32).
3. **Batched vs sequential prefill.** At `--gpu-mb 0`, batched prefill (`forward_batch`) must be bitwise identical to token-at-a-time prefill (`forward`). Verified by md5 equality of all-position logits on the 64- and 256-token prompts and by a model test with 24 identical tokens (`max_abs == 0.0`, same argmax and state).
4. **Lookup preserves greedy output.** Prompt lookup drafts are verified against model logits and the sequence state is rewound on mismatch. Lookup decoding must return the same greedy ids as sequential decoding (16/16 on the fixture); it only changes timing and the `--stats` fields.
5. **KLD gate.** `tools/kld_gate.py` enforces bands: last-position KLD <= 0.10, mean KLD <= 0.15, position-0 KLD <= 0.80 nats; the CPU drift guard is 0.01 nats. Measured values: `llama5` (engine CPU sequential vs llama.cpp F32 fixture) 0.0183 nats; `cpu5` (engine CPU vs stored CPU-oracle dump) 0.0000; `gpu5` (GPU auto vs CPU oracle, 17 teacher-forced positions) 17/17 top-1, mean 0.0166, last 0.0328; 214-token prompt `gpu214[2400]` mean 0.0334, position 0 0.391, last 0.0006; `gpu214[auto]` mean 0.0415, position 0 0.510, last 0.0003. All pass.
6. **Q8 KV shadow.** Cell storage is int8 with exact per-block F32 dequantization. Greedy ids with the shadow are identical to the F32 attention path on the 512, 1024, 2052 and 4096-token prompts.
7. **Numeric paths.** CPU scalar, CPU SIMD and GPU (dp4a / fp32) paths have different summation orders. Greedy ids are checked exactly; logits are compared by KLD and cosine, not bitwise, across paths. Fixed thread count is part of a measurement's identity (fixtures use 16 threads); changing thread count can change low-bit logits and near-tie argmax.
8. **Tokenizer.** Byte-level BPE, `add_special = false`, `parse_special = true`, no normalization; the 58-case corpus in `tests/ref/tok_cases.json` must match exactly.
9. **Model validation.** Loading fails (exit 1) if any required tensor is missing: `token_embd`, `output`, `per_layer_token_embd`, `output_hc_*`, per-block hyper-connection/MoE/shared-expert tensors, per-layer attention or GDN tensors, and PLE tensors for layer 1. Model shards are opened read-only.
10. **Context ceiling.** Device attention accepts at most 8192 KV cells per layer. The 8192-token case (8188 prompt + 4 generated) runs with the auto budget: prefill 109.94 s, 74.5 tok/s, decode 28.3 ms/token, `gpu_bytes` 6.50 GB, no allocation failure.
11. **Request isolation.** Every `gen`, `logits` and server request starts from a fresh sequence state (position 0). No state is reused across requests.

## 9. Test plan

### Engine tests

```
cd engine
blood test --release
```

70 tests cover: quant block sizes and dequantizers, GGUF store and tensor lookup, config parsing, tokenizer and chat template, sampler, HTTP server routes and error codes (stub engine), model ops and forward, greedy 16/16 parity, MTP, CPU SIMD kernels, GPU expert and HC kernel wrappers, and grouped prefill. Model-dependent tests take the model directory from `Q4B_MODEL_DIR` when set, otherwise `$HOME/models/qwen4/UD-IQ4_XS`, and skip when the shards are absent.

### CUDA unit tests

`cuda/build.sh` produces `test_kernels`, `test_phase2` and `test_dp4a` in `cuda/`, run on the GPU host without the model: dequant and GEMV kernels, phase-2 attention/HC/GDN/MoE kernels (60 checks), and dp4a kernels.

### Parity harness

```
python3 tests/parity.py
```

Compares the CLI against `tests/ref/`: tokenizer 58/58 cases, greedy 16/16 ids against `tests/ref/gen_prompt_seq.json` (`--gen-fixture` to override), and, with `--engine-logits`, argmax equality plus cosine > 0.999 against `tests/ref/gen_prompt.logits.f32`. `--tok` and `--gen` override the CLI templates. Exit code 0 only on a full pass.

### Regression gate

```
sh scripts/regress.sh
```

Builds `engine/qwen4blood` unless `--no-build`, serializes on the GPU lock if `flock` is present, runs `tools/bench.py --mode regress --budgets 0` checking the 16 greedy ids against `tests/ref/gen_prompt_seq.json`, then `tools/kld_gate.py` (llama5, cpu5, gpu5). Flags: `--budgets 0,768`, `--no-kld`, `--kld-long`, `--kld-long-budgets 2400,auto`. Exits 0 only when every requested budget matches all 16 ids and the KLD gate passes.

### Evaluation and benchmark tools

- `tools/kld_eval.py`: compares two raw F32 logit dumps; reports top-1 agreement, `KLD(ref||test)` in nats and bits, teacher-forced perplexity delta, max/mean absolute difference, RMSE, cosine, top-k overlap, and prompt/continuation id matches from sidecars.
- `tools/kld_gate.py`: runs `qwen4blood logits` and applies the gate bands of section 8.5. `--long` adds the 214-token prompt at `--long-budgets` (default 2400).
- `scripts/bench.sh`: wraps `tools/bench.py`; prompt matrix over budgets (auto, 2400, 4096, 6144, 7200) and prompt lengths (5, 64, 256, plus the long-context prompts p512 through p4096), `--mode gen|server`, `--no-build`, GPU lock, JSON and markdown output.

### Long-context and ceiling tests

Prompts `tests/prompts/p512.txt`, `p1024.txt`, `p2052.txt`, `p4096.txt` and `p8192.txt` (8188 tokens) run through `gen --prompt-file ... --greedy --stats` or `logits`. Expected prefill times scale approximately linearly: 5.95 s, 13.07 s, 26.84 s, 55.12 s and 109.94 s; decode at 2052, 4096 and 8192 tokens is 18.5, 22.9 and 28.3 ms/token.
