# Trunk forward: config, reference ops, model/state

The scalar reference forward covers the 40-layer trunk (MTP block 40 is implemented separately in
`engine/mtp.blood`, see `docs/mtp.md`). Verified against the real UD-IQ4_XS GGUF (both shards,
mmap), the llama.cpp source (`$LLAMA_DIR`, commit de66854b3) and the fixtures in `tests/ref/`.

Files:

| file | contents |
|---|---|
| `engine/config.blood` | `HParams` parsed from GGUF KV (`parse([u8]) -> HParams`, `load_file(path)` via mmap); derived sizes (`n_hc_dim`, `n_conv_channels`, `n_conv_state`, `n_gdn_state`, `n_ple_hist`, layer maps `attn_index`/`recr_index`, `is_recr`/`is_attn`/`is_ple`) |
| `engine/ops.blood` | scalar ops: `sigmoid`, `silu`, `softplus`, `softmax`, `dot`, `rmsnorm_row`, `l2norm_row`, `rope_cos_sin`, `rope_apply`, `act_prep` (ggml vec_dot activation quantization emulation), `matvec_quant`, `dequant_vector`, `ssm_conv1d_step`, `gdn_step`, `attention_token`, `topk_select`, `qsa_mask_from_scores`, `ple_row_indices` |
| `engine/model.blood` | `Model4 { store, cfg }`, `State`, `state_new`, `load(dir)`, `validate`, `forward_token`, `forward`; private `hc_mix_layer`, `hc_head_mix`, `hc_combine`, `moe_ffn`, `gdn_layer`, `attn_layer`, `ple_apply` |
| `engine/model_tests.blood` | 14 tests: config metadata, unit ops, dequant-vs-gguf-py, single-token forward, fixture logits/argmax, 16-step greedy vs llama.cpp sequential oracle |
| `docs/model.md` | this file |

## Config (`HParams`)

Parsed keys (all `qwen4exp.*`, values from the real shard 1 unless noted):
`block_count=41`, `nextn_predict_layers=1` → `n_layer=40`; `embedding_length=2048`; `n_vocab` is
not a GGUF key — `HParams.n_vocab` carries the verified constant 248320 (from tokenizer/embedding
tensor `token_embd.weight` ne1); `attention.head_count=16`, `head_count_kv=2`, `key_length=value_length=256`;
`expert_count=256`, `expert_used_count=8`, `expert_feed_forward_length=512`, `expert_shared_feed_forward_length=512`;
`rope.dimension_sections=[11,11,10,0]`, `rope.freq_base=1e7`, `rope.dimension_count=64`;
`attention.layer_norm_rms_epsilon=1e-6`; `ssm.conv_kernel=4`, `state_size=128`, `group_count=16`,
`time_step_rank=32`, `inner_size=4096`; `hyper_connection.count=4`, `low_rank=256`;
`attention.indexer.head_count=4`, `key_length=128`, `top_k=2048`; `attention.compress_ratios`
(all nonzero entries must agree → `indexer_kpool=4`); `attention.recurrent_layers` bool array → bitmask
`recr_mask` (default `0x77_7777_7777`; bits 0,1,2,4,5,6,...,36,37,38); `ple.layers=[1]`,
`ple.ngram_size=3`, `ple.heads_per_ngram=8` → `ple_n_heads=16`, `ple.conv_kernel=4`,
`ple.eos_token_id=248044`, `ple.image_token_id=248056`, `embedding_length_per_layer_input=128`,
`ple.layer_multipliers` (3×u64), `ple.head_offsets`/`ple.head_vocab_sizes` (16×u64 each).

Verified: `n_attn_layers() == 10` (3,7,...,39), `n_recr_layers() == 30` — the 11th full-attention
block is MTP 40 and is not part of the trunk forward (the trunk has 10).

`load_file(path)` mmaps the shard, parses with `gguf.get_*`/`get_array_info` (no copies of the
20.5 GB file), and closes the map. `HParams` is `@derive(Copy)` (448 bytes) because `main.blood`
copies `model.cfg` while still using `model`; `blood lint` flags this as `large_copy_struct`
advice — acceptable, or drop Copy and keep an owned `cfg` clone in `Model4`.

## Ops notes (verified against llama.cpp source)

- `rmsnorm_row`: sum of squares accumulated in `f64`, `mean` rounded to f32, `scale = 1/sqrtf(mean+eps)`,
  output `(x*scale)*gamma` — mirrors `ggml_compute_forward_rms_norm_f32` (ops.cpp:4256).
- `l2norm_row`: reproduces `build_gdn_l2_norm` (models.h:14): rms_norm(x, eps/n) then scale by
  `1/sqrtf(n)`; two f32 roundings kept separate.
- `silu(x) = x/(1+exp(-x))`; `softplus(x) = x>20 ? x : log1p(exp(x))`; `sigmoid = 1/(1+exp(-x))`.
- RoPE: IMROPE, `n_rot=64`, `theta_scale = freq_base^(-2/64)`, pair k angle `p*theta_scale^k`,
  rotation `(x[k], x[k+32])` for k=0..31, dims 64..hi copied. For text all four M-RoPE lanes equal
  `p` (the 4th section is 0 and IMROPE never selects lane e for the 32 sectors), so sections
  `[11,11,10,0]` reduce to plain NEOX-pair rotation on the first 64 dims. Applied to attention Q/K,
  indexer Q and pooled indexer K, not V, not raw indexer keys, not GDN.
- `ssm_conv1d_step`: per-channel dot of `w[c*K+k]` with history window `[h0,h1,h2,x]` in time order
  (`out = w0*h0 + w1*h1 + w2*h2 + w3*x`); state keeps the last 3 qkv vectors.
- `gdn_step`: per v head `hv` (32), k/q head `hv % 16`; state per head is `M[j*128+i] = S[i][j]`
  (j = v dim, i = k dim); `M *= exp(g[hv])`, `delta[j] = (v[j] - dot(M[j], k))*beta[hv]`,
  `M[j] += delta[j]*k`, `out[j] = dot(M[j], q) * 1/sqrt(128)`.
- `attention_token`: per q head `h`, kv head `h / (n_head/n_head_kv)` = `h/8`; scores
  `(q·k)*kq_scale` over allowed cells only, `-1e30` mask, softmax over all `n_kv`, weighted V sum;
  `kq_scale = 1/sqrt(256) = 0.0625`. Output gating by `sigmoid(gate)` is done by the caller.
- QSA: `qsa_mask_from_scores`: selects `min(n_pool, top_k/kpool=512)` blocks by pooled-key score
  `(1/sqrt(128)) * Σ_{h=0..3} relu(q_h · pooled_b)`, marks all 4 member cells of each selected
  block, then always marks the tail cells `n_pool*kpool .. n_kv-1`. For <= 511 tokens the mask is
  exactly causal.
- PLE hash: `ple_row_indices` uses u64 wrapping (`@overflow(wrap)`): missing/EOS predecessor cuts
  at and before it; current token's EOS does not cut; rows `h2 % vocab[h] + offset[h]` (heads 0..7,
  n=2) and `h3 % ...` (heads 8..15, n=3).
- `dequant_vector` / `lding`: `dequant_row` from `engine/quant.blood` per row.

### Activation quantization (`act_prep`) — why it exists

llama.cpp CPU `ggml_mul_mat` converts F32 activations to the weight type's `vec_dot_type`
(`ggml-cpu/ggml-cpu.c:222-402` type traits):
- `Q4_K/Q5_K/Q6_K/IQ4_XS` → `Q8_K` (`ggml-quants.c:2883` `quantize_row_q8_K_ref`: per 256-block
  `iscale = -127/max_signed_at_amax`, `q = round_ties_even(iscale*x)`, `d = 1/iscale`);
- `Q8_0/IQ4_NL` → `Q8_0` (x86 `quantize_row_q8_0`: `d = amax/127` stored f16, `id = 127/amax`,
  `q = round_ties_even(x*id)`);
- `BF16` → `BF16` (round-to-nearest-even, `ggml-impl.h:726`);
- `F32/F16` → F32 (no quantization).

`ops.matvec_quant` calls `ops.act_prep(kind, x, xq)` then dots the dequantized weight row with `xq`.
This reproduces llama.cpp's per-matmul rounding closely instead of computing the "more exact"
dequant+f32 dot. Verified by an independent numpy f32 reference: with activation quantization
emulated, layer-input hidden states matched llama.cpp bit-exactly at layer 0 and to 1 ulp at layer 1
for a single token (exact-f32 dot already differs at layer 1 by 0.005).

## Model / State

`State` fields:
- `pos: u64`, `prev_tok: [i64;2]` (PLE n-gram history; `-1` before sequence start)
- `kv: Vec<f32>` — token-major, per token `10 * 1024` floats: per attention layer `[k 512 | v 512]`
  (head-major 2×256, post-norm/post-rope K, raw V)
- `idx_raw: Vec<f32>` — `4 * 10 * 128` (slot `pos%4`, layer, 128) raw indexer keys
- `idx_pool: Vec<f32>` — appended in block completion order: per completed block, layer 0..9 × 128
  pooled+normed+roped keys (`(block*10 + r)*128`)
- `gdn_s: Vec<f32>` — `30 * 524288` (32 heads × 128 × 128) GDN M states
- `gdn_conv: Vec<f32>` — `30 * 24576` (3 × 8192) GDN conv histories
- `ple_conv: Vec<f32>` — `9 * 8192` PLE dilated-conv history
All zero-initialised; fixed sizes except `kv`/`idx_pool` which grow per token/block.

Public API (also what `engine/main.blood` calls):
```blood
pub fn load(dir: str) -> Model4 needs { std.sys.Fs } fails { GgufError, std.sys.IoError, std.os.Errno }
pub fn state_new(cfg: HParams) -> State
pub fn forward(m: Model4, mut st: State, tokens: [u32]) -> Vec<f32>      // logits for last token
pub fn forward_token(m: Model4, mut st: State, tok: u32) -> Vec<f32>     // one step, full logits
pub fn validate(m: Model4) -> bool                                        // all trunk tensor names present
```
`load` opens the 2-shard mmap store (`ggufmodel.open`), parses `HParams` from shard 1, and rejects
the model if `validate` finds a missing tensor. `forward` processes tokens one at a time through
`forward_token` (sequential prefill); logits are only materialised for the last token (all
intermediate tokens skip the 248320-wide output matmul). `forward_batch` (see `docs/prefill.md`)
batches dense projections over the prompt tokens while keeping stateful steps in sequence order
and returning last-token logits; the `gen`/`serve` prompt path uses it by default. Caller closes the store (destructure
`Model4 { store, cfg }` and `close(move store)`, as `main.blood`'s `close_model4` does).

Layer order per token (matches `ref/qwen4exp.cpp` and `docs/arch.md` §11):
`hc_attn_mix` → (attention or GDN) → `hc_combine` → `hc_ffn_mix` → MoE(+shared expert) →
`hc_combine`; PLE applied to `res` before layer 1's `hc_attn_mix`; after layer 39 `output_hc_*`
head mixer then `output.weight`.

## Validation evidence (2026-12-28)

Commands (release build; 16 cores):
```
blood check
blood lint engine/model.blood engine/ops.blood engine/config.blood engine/model_tests.blood
blood test model_tests.blood --release --timeout 1800
blood run --release . -- info
blood run --release . -- gen --prompt "The capital of France is" -n 3 --greedy
```
Results:
- `blood check`: ok. `blood lint`: only `large_copy_struct` advice on `HParams` (see above).
- tests: `14/14 passed` (ops units, config on real shard, dequant rows vs gguf-py dots,
  single-token forward, fixture logits, 16-step greedy). Wall time ~64 s.
- `info` prints the parsed hparams (n_layer 40, n_head 16/2, 256 experts, 10 attn + 30 recr).
- `gen "The capital of France is" -n 3 --greedy` prints `Paris. The` / `[11751, 13, 561]`.

### Numeric alignment vs the fixtures

Independent verification: a numpy float32 reference implementing `docs/arch.md` was written
(scratch, not committed) using gguf-py dequant. With dequant+f32 dot (no activation quantization)
its logits agreed with Blood to ~1e-5 relative (single-token max logit 17.105018 vs 17.105013),
i.e. the Blood scalar math is a faithful implementation of the spec.

Alignment at the reference fixture prompt `[760, 6511, 314, 9338, 369]`:
- exact dequant+f32 dot (first implementation): argmax `11751` (matches), max logit `17.105`
  (ref `16.983`), cosine vs `gen_prompt.logits.f32` `0.99753`, rmse `0.175`, greedy prefix
  `11751,13,561,6511,314,9338,369,524,6924,13` then diverges at step 10 (`14833` vs `271`).
- with `act_prep` ggml-equivalent activation quantization (shipped): argmax `11751`, max logit
  `16.980` (ref `16.983`), cosine vs fixture `0.99705`, rmse `0.196`; greedy
  `11751,13,561,6511,314,9564,...` (diverges at step 5).
- Single-token ("The", id 760) vs llama.cpp CPU logits: cosine `0.99974`, max_abs `0.339`,
  rmse `0.064`; top-1 id matches (`2614`).

Root cause of the residual difference (verified experimentally):
1. llama.cpp CPU quantizes matmul activations (`Q8_K`/`Q8_0`/`BF16`, see above); the first
   implementation (dequant+f32 dot) therefore differed from llama.cpp by ~0.5% per matmul.
   `act_prep` removes that; an independent numpy model then matched llama.cpp layer-input taps
   bit-exactly at layer 0 and to 1 ulp (`1.2e-7`) at layer 1 for a single token.
2. The network amplifies last-bit differences chaotically: matched-input layer taps diverge from
   `1.2e-7` (layer 1) to `1e-5` (layer 3), `2e-4` (layer 4), `2e-3` (layer 5), `~0.05` rmse by
   layer 39. This is intrinsic, not a bug in the math.
3. llama.cpp itself is not consistent between batched and single-token prefill: its own token 0
   layer-3 input differs by `~1e-3` between a 5-token batch and a 1-token batch (same chaotic
   amplification of a kernel-path rounding difference). Built `ref_seq` (scratch; same libllama,
   prompt fed one token per `llama_process` call): its logits differ from the batched-prefill fixture by
   cosine `0.99750`, max_abs `0.89`, rmse `0.177`, and its greedy diverges from the fixture at
   **step 5** (`9564` vs `9338`).
4. Our engine (sequential prefill, `act_prep`) produces **all 16 greedy ids identical to llama.cpp
   sequential-prefill** (`[11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314,
   14898, 369, 21047, 13]`), while the batched-prefill fixture was generated with a single 5-token prefill
   batch. Blood-vs-llama-seq logits cosine is `0.99849`.

The two llama.cpp prefill conventions therefore diverge at generated step 5 (batched fixture
9338 vs sequential 9564). The engine's sequential-prefill path (and its batched prefill, which is
bitwise equal on CPU) matches the sequential oracle (`tests/ref/gen_prompt_seq.json`, the default
`--gen-fixture`) 16/16. Full 16/16 parity with the batched fixture would require bit-identical
ggml batched-GEMM accumulation and libm transcendentals, which is out of scope for the scalar
reference path; the logits gate compares argmax and tolerance rather than bit equality.

## Performance / next steps

- The scalar reference path is kept as the correctness oracle (`ops.matvec_quant` fallback).
  Production decode uses the SIMD/GPU paths described in `docs/cpu-kernels.md`, `docs/cuda.md`
  and `docs/performance.md` (current decode 25.8-26.6 ms/token, default build, auto budget).
- MTP (block 40) is implemented as an opt-in path in `engine/mtp.blood`; see `docs/mtp.md`.

## Notes on module interfaces

- `ggufmodel.blood` API used: `open(dir) fails GgufError needs Fs`, `find`, `tensor_bytes`,
  `row_bytes`, `row_span`, `close`; `TensorRef{shard,offset,size,kind,ne0..ne3}`.
- `main.blood` calls `load(dir)`, `model.cfg`, `state_new`, `forward`, `forward_token`, and
  destructures `Model4 { store, cfg }`; `close_model4` in main closes the store.
- `blood lint` reports only the advisory `large_copy_struct` on `HParams`.
