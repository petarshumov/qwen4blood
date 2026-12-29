# Batched prompt prefill (`forward_batch`)

Batched prompt prefill is the default path for `gen` and `serve`.

Before this change `gen`/`serve` processed prompt tokens one at a time through `forward_token`
(5-token prompt = 5 passes over every layer). `model.forward_batch(m, st, tokens)` now runs the
prompt as a batch so dense linear projections read each weight matrix once per group of tokens
(GPU) while every stateful step still executes in sequence order.

## API and CLI wiring

```blood
pub fn forward_batch(m: Model4, mut st: State, tokens: [u32]) -> Vec<f32> needs { Qk }
```

Returns logits for the **last** prompt token only; `st` advances by `tokens.len()` positions
(`pos`, `prev_tok`, KV/indexer caches, GDN states, PLE conv history). `tokens.len() == 0` returns
zero logits without touching state; `tokens.len() == 1` delegates to `forward_token` so the
T=1 decode path is exactly unchanged. `forward()` (sequential) and `forward_token()` are untouched.

- `gen` now calls `forward_batch` for the prompt (default). `--seq-prefill` restores the old
  sequential path for comparisons.
- `serve` calls `generate(...)`, so HTTP completions automatically use batched prompt prefill.
- `gen --stats` now also prints `prefill_ms`, `prefill_tok_per_s` and `decode_ms`; the existing
  `gen_ms`/`tok_per_s` lines are unchanged.
- GPU batch dispatch is `cuda.blood::gpu_gemv_batch` -> C shim `qk_h_gemv_batch`
  (`cuda/qshim.c`) -> `qk_gemv_batch` (`cuda/qkernels.cu`). The shim caches static device
  `dx` (batch*K) / `dy` (batch*N) scratch buffers and uploads/downloads per call; batches > 8 are
  split into groups of 8 inside `qk_gemv_batch`.

## Design

Layer-outer, token-inner: for each of the 40 trunk layers all T tokens' dense projections are
computed together, then the stateful parts loop `t = 0..T-1` in sequence order.

Batched linears (`lin_batch`): x and y are token-major `[T*K]` / `[T*N]`. If the tensor is
uploaded to the GPU (`m.gpu.ptrs`), `qk_gemv_batch` computes all tokens in one call (weights read
once per up-to-8 group). Otherwise the CPU fallback loops tokens and calls `matvec_quant` with
the exact same arguments as the single-token `lin_off` path.

Per-layer batch helpers (all in `engine/model.blood`):

- `hc_mix_batch` / `hc_combine_batch`: per-token group-norm of `res`, followed by batched
  `hc_*_down_inject` (K=8192, N=260) and `hc_*_up` (K=256, N=8192) linears; silu/inject split and
  stream mixing per token in the same order as `hc_mix_layer`.
- `gdn_layer_batch`: batched `attn_qkv_gate` (K=2048, N=12288) and `ssm_beta_alpha` linears;
  per token in sequence order: conv1d step using and shifting the layer's `gdn_conv` history,
  L2 norm q/k, `gdn_step` on the layer's `gdn_s` state, gated RMSNorm; then batched `ssm_out`.
- `attn_layer_batch`: batched `indexer.q_proj`, `indexer.k_proj`, `attn_q`, `attn_k`, `attn_v`
  linears for all T tokens. Per token in sequence order at position `p = p0 + t`: indexer
  q norm+RoPE, raw key store into `idx_raw[p%4]`, block pooling when `p%4 == 3` written to the
  pre-sized `idx_pool` at `(block*n_attn + layer)*128`, QSA candidate scores over the
  `floor((p+1)/4)` complete pools, `qsa_mask_from_scores` over cells `0..p`, q/k norm+RoPE,
  KV K/V written at explicit cell offset `p * kv_stride + layer_offset` in the pre-sized `kv`,
  `attention_token` (causal cell mask from QSA), sigmoid output gate. Then batched
  `attn_output`.
- PLE: hash rows for all tokens are precomputed in sequence order from the running previous-token
  ids (`ple_row_indices` + IQ4_NL table dequant) before the layer loop. At layer 1
  `ple_apply_batch` batches `ple_key` (K=2048, N=8192) and `ple_value` (K=2048, N=2048), then
  per token in sequence order runs the grouped norms/gates and the dilated depthwise conv against
  the shared `ple_conv` history (shift and append exactly as `ple_apply`).
- `moe_ffn_batch`: router `ffn_gate_inp` and shared-expert `ffn_{gate,up,down}_shexp` linears are
  batched across T; per token softmax/top-8 routing and the 8 routed expert matvecs stay in the
  original per-token order (expert tensors live on CPU/mmap, not in the GPU budget), then the
  shared output is added as before.
- Head: only the last token's `hc_head_mix` and `output.weight` matmul are computed; earlier
  tokens never materialize logits.

State growth: `forward_batch` reserves and zero-extends `st.kv` to `(p0+T)*kv_stride` and
`st.idx_pool` to `floor((p0+T)/4)*n_attn*128`; pooled keys and KV cells are written at their
final offsets, so the layout is identical to the append-only sequential path and subsequent
`forward_token` decode steps continue to append correctly.

## Measurements

`forward_batch` is the default prompt path for 5/64/256+ tokens and for long context. Current
end-to-end numbers (default build, auto budget) are in `docs/performance.md`: gen16 prefill 155 ms
(native 104-114 ms), p64 prefill 891 ms default / 700 ms native, p256 3046 / 2531 ms, p512 5.95 s,
p1024 13.07 s, p2052 26.84 s, p4096 55.12 s, p8192 109.94 s. At `--gpu-mb 2400` (all dense
tensors in VRAM, 2.14 GB; all expert layers on CPU) batched prefill was measured at ~1.1-1.12x
the sequential `--seq-prefill` path for 5/64/256-token prompts: routed MoE expert matvecs (per
token, CPU/mmap) dominated before the grouped-expert path and are not batched, while dense GPU
projections are a smaller share and `qk_gemv_batch` per-vector time saturates around batch 2-4
(`docs/cuda.md`). Later changes add grouped expert prefill (`docs/moe.md`) and small-nt tuning
below.

## Sanity evidence

- `blood test model_tests.blood --release` includes the batch-vs-sequential bitwise test:
  `forward` vs `forward_batch` logits agree with `max_abs == 0.0` (bitwise), argmax 11751,
  `pos`/`kv.len()`/`idx_pool.len()` identical.
- `tests/parity.py` with `--gpu-mb 0`: tokenizer 58/58, generation 16/16 vs
  `gen_prompt_seq.json`, RESULT: PASS (batched prefill is the default gen path).
- Batched and `--seq-prefill` return identical greedy ids for 5/64/256-token prompts at 2400;
  the full `blood test --release` suite is 70/70.
- `serve --port 8099 --gpu-mb 2400` + `POST /v1/completions {"prompt":"The capital of France is","max_tokens":8,"temperature":0}`:
  HTTP 200, usage `prompt_tokens:5`.

## Numeric caveat: batched vs sequential prefill

Any batched GEMM changes floating-point accumulation order relative to token-by-token matvecs;
llama.cpp's own batched vs sequential prefill diverges at generated step 5 (`docs/validation.md`:
`gen_prompt.json` vs `gen_prompt_seq.json`). Our implementation deliberately avoids that drift:

- `qk_gemv_batch` uses the same per-vector lane mapping, `fmaf` order and warp shuffle reduction
  as `qk_gemv`; the batch dimension only reuses the dequantized weights across vectors
  (`cuda/qkernels.cu` `k_gemv<T,B>`), so each vector's result is bitwise the B=1 result.
- CPU `lin_batch` loops tokens through the same `matvec_quant` call (same activation quantization
  and SIMD/scalar path) as sequential `lin_off`; all non-linear per-token ops are the same code
  in the same order. Result: CPU batch logits are bitwise equal to CPU sequential logits
  (model test `max_abs == 0.0`), and GPU batch greedy ids equal GPU sequential ids 16/16 for
  5/64/256-token prompts.

What still changes trajectories across backends: `--gpu-mb 0` (CPU activation quantization via
`act_prep`) matches the sequential CPU oracle 16/16, while `--gpu-mb 2400` puts dense tensors on
the GPU (pure fp32 dequant-dot, no activation quantization) and follows a different greedy
trajectory (its 5-token prefix `11751,13,561,6511,314,9338,369,524,6924,13,14833,...` happens to
match the llama.cpp batched-prefill fixture prefix, `docs/model.md`). This GPU-vs-CPU numeric
split predates `forward_batch` and is unchanged by it. If future kernels introduce split-K or
different tiling for batched GEMM, batched prefill will no longer be bitwise equal to sequential;
expect greedy-token drift and compare logits with tolerance.

## Unverified / limits

- Only single-sequence prefill starting from `state_new` (p0=0) was exercised. `forward_batch`
  has explicit-offset growth for p0>0 and a prefill->decode handoff was tested (`gen` runs 16
  decode steps via `forward_token` after batch prefill), but a second `forward_batch` call on a
  non-empty state (chunked prefill) was not tested.
- QSA top-k truncation (`top_k/kpool = 512` pools, >2048 tokens) is not exercised; prompts up to
  256 tokens always attend to all causal cells. Indexer pooling across batch boundaries was
  exercised (64/256-token prompts) but not at a non-multiple-of-4 starting position.
- GPU batch logits were checked by token ids, not bitwise against GPU sequential logits; the
  bitwise check is CPU-only.
- Batch > 8 GPU split is exercised by 64/256 prompts; no measurements at other `--gpu-mb`
  budgets or with the reference llama-server running (VRAM contention untested).
- Routed MoE expert matvecs are still per-token; prefill speedup is limited by that CPU path.
  Grouping tokens per expert / T-vector CPU dot would share those weight reads but can change
  per-token accumulation order and was left out of this change.
- `serve` was smoke-tested with a 5-token prompt only.

## Files touched

- `engine/model.blood`: `lin_batch`, `hc_mix_batch`, `hc_combine_batch`, `moe_ffn_batch`,
  `gdn_layer_batch`, `attn_layer_batch`, `ple_apply_batch`, public `forward_batch`.
- `engine/cuda.blood`: `qk_h_gemv_batch` extern + `gpu_gemv_batch` wrapper.
- `cuda/qshim.c`: `qk_h_gemv_batch` host shim with cached device x/y scratch.
- `engine/main.blood`: `GenOpts.seq_prefill` / `--seq-prefill`, `GenOutput.prefill_ns/decode_ns`,
  `generate` uses `forward_batch` (or `forward` when `--seq-prefill`) and is timed, extra `--stats`
  lines, `RealEngine` needs `std.sys.Clock`.
- `engine/model_tests.blood`: batch-vs-sequential bitwise test.
- `tests/prompts/p64.txt`, `tests/prompts/p256.txt`: measurement prompt fixtures.
- `engine/vendor/lib/libqkernels.a`: rebuilt with the new shim (gitignored artifact).

## GPU attention for batched prefill

`attn_layer_batch` computes all tokens' Q / gate / mask rows and KV cells, then calls the GPU
attention batch path once per attention layer; the per-token CPU path remains as the
`--gpu-mb 0` / >8192-token fallback and is bitwise unchanged. The current GPU attention kernels
(tiled flash prefill, split-K decode, q8 KV shadow) are described in `docs/long-context.md`.

## Small-nt prefill (first-token latency)

### Problem

`forward_batch` at tiny nt paid large per-layer fixed costs. Clean `gen -n 1 --greedy --stats`
at auto (5-token prompt "The capital of France is", or " Paris"*N for nt=1..8):

| nt | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base prefill ms | 66.3 | 120.9 | — | — | 167.6 | — | — | 214.7 | 329.6 | 1046.6 | 3864.1 |

Marginal cost was ~15.7 ms/token; the rest was a ~90 ms fixed component repeated every
prefill. An earlier profile pointed at per-layer batch setup; instrumenting `forward_batch`
at nt=1..8 (auto) showed the fixed cost sat in GPU state round trips and per-call copies:

| base profile (ms total, auto) | nt=1 | nt=2 | nt=5 | nt=8 |
|---|---:|---:|---:|---:|
| hc_attn | 8.00 | 8.90 | 11.12 | 12.41 |
| hc_ffn | 3.52 | 4.72 | 6.80 | 8.25 |
| GDN total | 28.69 | 68.35 | 78.55 | 87.06 |
| — of which `gdn_gpu` (`gpu_gdn_batch`/`gpu_gdn`) | n/a (single path) | 53.47 | 54.04 | 54.75 |
| QSA attention | 3.26 | 3.15 | 5.87 | 7.34 |
| hc_combine | 0.75 | 1.12 | 1.77 | 1.98 |
| MoE (lin+route+exp+comb) | 23.95 | 32.32 | 66.31 | 96.44 |
| head | 2.48 | 2.47 | 2.28 | 2.15 |
| wall | 71.21 | 121.81 | 173.94 | 217.35 |

The GDN GPU call itself was **constant 53-55 ms for nt=2..8** (30 layers x ~1.8 ms). Cause:
`qk_h_gdn_batch` D2H-copied the 2 MB device state on *every* call and, because `st.pos == 0`
during the whole prefill, H2D-copied the 2 MB host state on *every* layer (`reset=true`), i.e.
120 MB of pageable PCIe copies per prefill. `qk_h_gdn` / `qk_h_gdn_tail_prep` had the same
per-layer reset H2D (30 x 2 MB, visible in the nt=1 cold decode path). The second fixed cost
was pageable host staging in the batch shims (`qk_h_hc_mix_batch`, `qk_h_gemv_batch`), and
small-nt dense projections re-read weights twice because the dp4a batch kernels only had
B=2,3,4 templates (nt=5..8 ran a B=4 pass plus a remainder pass).

### Changes

Files: `cuda/qshim2.c`, `cuda/qshim.c`, `cuda/qkernels_dp4a.cu`, `cuda/qkernels.h`,
`cuda/test_phase2.cpp`, `engine/cuda.blood`, `engine/model.blood`, `docs/prefill.md`.

1. **GDN device state is authoritative on the batch path** (`cuda/qshim2.c`):
   - `qk_h_gdn_batch` no longer D2H-copies the 2 MB state on success (matches `qk_h_gdn` and
     the decode tail; error paths still export for fallback). Device state stays in `GdnSlot`.
   - `gdn_state_load` (used on `reset`/`!valid`) now scans the host state with a vectorisable
     OR loop: all-zero host state becomes `cudaMemsetAsync(dstate, 0)` instead of a 2 MB H2D
     (nonzero state still H2D-copies, so reset semantics are exact).
   - New reset value `2` = "reset to zero, do not read host state": `gdn_state_init` does
     `cudaMemsetAsync` unconditionally. `engine/cuda.blood` `gpu_gdn`, `gpu_gdn_batch`,
     `gpu_gdn_tail_prep` now take `reset: i32`; forward paths pass 2 at `st.pos == 0` (fresh
     `state_new` host state is zero), while `trunk_rewind`'s host-restore path still passes 1
     (host-state load). `qk_h_gdn` and `qk_h_gdn_tail_prep` use the same helper.
   - `qk_h_gdn_batch` stages its output through a pinned host buffer before copying to `out`.
   - `cuda/test_phase2.cpp` `test_gdn_batch_shim` now calls `qk_h_gdn_export` after the batch
     call (host export is explicit, not automatic); check renamed "gdn batch shim (device
     state export)". `qkernels.h` gains the `qk_h_gdn_export` prototype (it existed in
     `qshim2.c` and the Blood externs but was undeclared in the C header).

2. **Pinned staging for the remaining batch host copies**:
   - `cuda/qshim.c`: `qk_h_gemv_batch` now uses the same pinned `g_hx`/`g_hy` staging +
     `cudaMemcpyAsync` + single sync as `qk_h_gemv` (was synchronous pageable copies for
     F32/BF16 router, `ssm_beta_alpha`, indexer/BF16 projections).
   - `cuda/qshim2.c`: `qk_h_hc_mix_batch` stages `res` into a pinned input buffer and both
     `mixed` and `inject` into one pinned output buffer, with one sync per call instead of
     two synchronous `cudaMemcpy`s.

3. **dp4a batch kernels up to B=8** (`cuda/qkernels_dp4a.cu`): `k_dq_gemv_m<T,B>` /
   `dq_launch_batch_t` gained B=5,6,7,8; `qk_gemv_q8_batch` chunks up to 8 columns per pass
   (was 4), so nt=5..8 dense `lin_batch` calls read each weight once instead of 2-3 times.
   If shared memory is insufficient for B>4 (`-3`), the caller retries with 4 + remainder;
   the split-warp kernel path (`N <= 400`) keeps B<=4 and returns `-3` for B>4, so it also
   falls back to 4 + remainder.

No comment changes in Blood files; `blood check` ok, `blood lint` reports only pre-existing
tokenizer warnings.

### Phase profile after the change (instrumented build, `forward_batch`, auto)

Instrumented build (same PROF buckets: per-call wall around
`hc_mix_batch`/`gdn_layer_batch`/`attn_layer_batch`/`moe_ffn_batch` and sub-timers inside
`gdn_layer_batch`, `attn_layer_batch`, `moe_ffn_batch`; `nt==1` shortcut removed so the table
shows `forward_batch` at nt=1; production nt=1 takes `forward_token` and is 48.2 ms clean).
Values are ms total for one prefill of nt tokens; " Paris"*nt prompt.

| phase | nt=1 | nt=2 | nt=3 | nt=4 | nt=5 | nt=6 | nt=7 | nt=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ple | 0.45 | 0.53 | 0.61 | 0.69 | 0.87 | 1.03 | 1.12 | 1.56 |
| hc_attn | 9.09 | 9.76 | 9.89 | 11.50 | 11.67 | 12.30 | 12.64 | 12.89 |
| hc_ffn | 3.39 | 3.95 | 4.61 | 5.75 | 5.95 | 6.61 | 6.96 | 7.36 |
| GDN | 13.43 | 18.45 | 20.29 | 23.99 | 26.68 | 29.29 | 32.53 | 34.67 |
| QSA attention | 3.21 | 3.15 | 3.59 | 4.14 | 4.83 | 5.32 | 5.99 | 6.66 |
| hc_combine | 0.64 | 0.96 | 1.18 | 1.52 | 1.64 | 1.70 | 1.61 | 1.78 |
| MoE | 22.75 | 32.64 | 40.63 | 52.35 | 61.77 | 71.95 | 84.13 | 91.95 |
| head | 2.40 | 2.39 | 2.33 | 2.39 | 3.23 | 3.07 | 3.14 | 3.13 |
| setup (emb/PLE table/kv) | 0.11 | 0.21 | 0.24 | 0.29 | 0.32 | 0.38 | 0.41 | 0.44 |
| **wall** | **55.48** | **72.04** | **83.37** | **102.65** | **116.98** | **131.66** | **148.53** | **160.46** |

Sub-phases (ms):

| sub | nt=1 | nt=2 | nt=3 | nt=4 | nt=5 | nt=6 | nt=7 | nt=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gdn_qkv (30 `attn_qkv_gate` batch gemv) | 3.74 | 7.36 | 8.13 | 9.19 | 10.12 | 11.30 | 12.70 | 13.54 |
| gdn_beta (30 `ssm_beta_alpha` F32 batch) | 1.66 | 2.47 | 3.21 | 4.26 | 5.10 | 5.70 | 6.55 | 7.33 |
| gdn_prep (CPU conv+l2norm loop) | 0.00* | 2.46 | 2.62 | 3.01 | 3.33 | 3.57 | 3.75 | 4.08 |
| gdn_gpu (`gpu_gdn_batch`) | 0.00* | 3.85 | 3.78 | 4.62 | 4.79 | 5.03 | 5.36 | 5.39 |
| gdn_gate (CPU rmsnorm+gate rows) | 0.00* | 0.20 | 0.29 | 0.39 | 0.52 | 0.59 | 0.71 | 0.78 |
| gdn_out (`ssm_out` batch gemv) | 2.32 | 1.97 | 2.10 | 2.32 | 2.59 | 2.86 | 3.19 | 3.27 |
| moe_lin (router + 3 shared-expert batch gemvs) | 3.56 | 3.57 | 3.96 | 4.58 | 4.97 | 5.43 | 5.65 | 6.67 |
| moe_route (softmax/top-8/sort) | 0.14 | 0.27 | 0.38 | 0.50 | 0.64 | 0.80 | 0.88 | 0.98 |
| moe_exp (routed experts, CPU+GPU) | 18.92 | 28.56 | 35.97 | 46.85 | 55.67 | 65.11 | 76.89 | 83.51 |
| — moe_cpupar (28 CPU layers, 2 par_for passes) | 11.19 | 21.01 | 25.50 | 33.82 | 40.11 | 46.89 | 56.18 | 60.48 |
| — moe_fusedgpu (12 GPU layers, nv=1) | 7.02 | 3.83 | 3.68 | 3.41 | 3.89 | 3.94 | 3.61 | 3.73 |
| — moe_nvgt1 (12 GPU layers, nv>=2 chunks) | 0.00 | 2.30 | 4.84 | 7.01 | 8.37 | 10.42 | 12.58 | 14.25 |
| attn_lin (indexer/attn q/k/v batch) | 1.81 | 1.51 | 1.65 | 1.84 | 2.13 | 2.34 | 2.56 | 2.97 |
| attn_prep (per-token norm/rope/kv) | 0.05 | 0.10 | 0.15 | 0.21 | 0.25 | 0.28 | 0.34 | 0.38 |
| attn_gpu (`gpu_attn_batch`) | 0.41 | 0.57 | 0.60 | 0.64 | 0.74 | 0.76 | 0.82 | 0.84 |
| attn_tail (gate sigmoid + attn_output batch) | 0.92 | 0.93 | 1.16 | 1.42 | 1.66 | 1.89 | 2.22 | 2.41 |

`*` nt=1 `forward_batch` takes the `gpu_b == false` branch (`gpu_gdn` per token) and those
four sub-buckets are only instrumented on the `gpu_b` branch; GDN total 13.43 ms is real.

Reading:

- `gdn_gpu` is now 3.8-5.4 ms (0.13-0.18 ms/call) instead of a flat 53-55 ms; the remaining
  cost is the pinned input H2D, the `k_gdn_batch_d128` kernel, and one D2H + sync per layer.
- GDN batch `qkv` (`attn_qkv_gate` Q5_K 17.3 MB x 30) is the largest GDN sub-phase
  (10.1 ms at nt=5; 30 layers, one weight read at nt=2..8 after B=5..8 templates; throughput
  ~86 GB/s at nt=5, compute/dp4a limited at 5 columns). `gdn_beta` is a 2048->64 F32 batch
  gemv (30 calls ~0.17 ms each: kernel launch + sync dominate the 512 KB of weights).
- `moe_cpupar` (28 CPU expert layers) is memory-bandwidth bound: 28 layers x 8 experts/token
  x 1.7 MB = ~1.9 GB at nt=5 in 40.1 ms = ~47 GB/s; at nt=8 3.0 GB / 60.5 ms = ~50 GB/s
  (near the CPU's practical read bandwidth, and the same ~41-50 GB/s decode achieves). The 12
  GPU-resident expert layers run the fused `qk_h_moe_ffn_q8` at ~170 GB/s (3.7-3.9 ms for
  all nv=1 selections); nv>=2 chunks use the grouped `gpu_gemv_q8_batch` path (8.4 ms at nt=5).
  A per-token fused retry for nv>=2 was tried and measured slightly slower (10.3 vs 8.4 ms at
  nt=5), so the grouped path was kept.
- `hc_mix_batch` is 80 calls (2/layer): 0.15-0.29 ms/call, ~0.18 ms/call at nt=5. `hc_attn`
  costs ~5.7 ms more than `hc_ffn` at all nt (same tensor shapes/kernels; the attn mix runs
  right after the CPU-bound MoE phase and is the first GPU call after a ~1 ms idle gap, the
  only asymmetry observed). Pinned staging barely changed the hc total; the kernels/copies
  themselves dominate.
- `head` includes output hc mix + Q6_K output gemv + sampler; 2.4-3.2 ms.

### End-to-end A/B (interleaved, same flock window, auto budget)

`gen --greedy --stats`, 3 alternating reps base (`2c5c35b` binary) vs new; ms, min / median:

| workload | base min/med | new min/med | delta (min) |
|---|---:|---:|---:|
| p5 prefill (5-token prompt, -n 1) | 172.8 / 173.4 | **118.1 / 118.5** | -54.6 ms (-31.6%) |
| p64 prefill (prompt-file, -n 1) | 1063.6 / 1064.5 | **1000.2 / 1007.9** | -63.4 ms (-6.0%) |
| p256 prefill (prompt-file, -n 1) | 3876.8 / 3882.4 | **3791.3 / 3791.9** | -85.5 ms (-2.2%) |
| gen16 (5-token prompt, -n 16) gen_ms | 612.3 / 621.5 | **558.5 / 559.9** | -53.8 ms (-8.8%) |
| gen16 decode_ms | 437.0 / 441.9 | 434.8 / 437.3 | -2.2 ms (~0.5%) |
| nt=2 prefill (" Paris Paris") | 119.6 / 123.0 | **69.1 / 70.6** | -50.5 ms (-42.2%) |
| nt=8 prefill (" Paris"x8) | 212.9 / 214.5 | **160.8 / 161.7** | -52.1 ms (-24.5%) |

New clean prefill at auto for nt=1..8 (" Paris"*nt, single runs): 48.2 / 68.6 / 86.4 / 99.4 /
123.9 (118.1-119.3 in the interleaved run) / 130.9 / 151.7 / 159.7 ms. nt=1 uses
`forward_token` (decode tail), so its 48 ms is the shrink of the cold reset H2D there.

p5 prefill moved from 175 ms to ~118-131 ms (target was 120-140 ms); p64/p256 and decode did
not regress (all improved).

### Parity and tests

- `--gpu-mb 0` 16/16 vs `tests/ref/gen_prompt_seq.json` -> PASS:
  `[11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13]`.
- auto (`--gpu-mb` omitted) 5-token prompt -n 16: `[11751, 13, 561, 6511, 314, 17163, 369,
  23327, 13, 561, 6511, 314, 9564, 369, 19241, 13]` — the same documented near-tie
  trajectory (17163 at step 5), unchanged by this branch.
- `blood test --release`: **70/70** in the final tree (includes the batch-vs-sequential bitwise
  test, `generate resets gpu slot state between calls`, `hc fused gpu matches gemv path`, MTP
  snapshot).
- CUDA: `test_kernels` failures=0; `test_phase2` 53 checks / 0 failures (updated batch shim
  check exports device state via `qk_h_gdn_export`); `test_dp4a --no-bench` correctness PASS.
- GPU trajectories base vs new are identical beyond step 5 of p5: p5 auto 16 ids identical
  (`17163`/`23327` variant above); p64 `-n 8` auto and `--gpu-mb 2400` ids both `[561, 6511,
  314, 9338, 369, 11751, 13, 561]` for base and new (p64 exercises the B=8 and grouped-expert
  batched GPU paths end to end).
- `blood check` ok; `blood lint` only pre-existing tokenizer warnings.

### Unverified / limits

- Host `st.gdn_s` is no longer refreshed by `gpu_gdn_batch`; like the decode tail, the device
  state is authoritative after GPU GDN work. Host reads must use `gpu_gdn_export` (or
  `trunk_snapshot`, which uses the device snapshot). The engine paths (`forward_token`,
  `trunk_rewind`, MTP) only use device state when the GPU is on; the CPU path and
  `--gpu-mb 0` are untouched.
- `reset == 2` (zero-reset at `st.pos == 0`) assumes a fresh `state_new` zero host state; a
  caller pre-seeding nonzero host `gdn_s` at position 0 with the GPU enabled would not have
  it loaded into the device slot (reset == 1 from `trunk_rewind` still loads host state, and
  the shim falls back to scanning/copying on nonzero resets). No engine or test path does
  this.
- `reset == 1` still scans the 2 MB host state on nonzero resets (early-exit OR); on the
  forward path this is avoided entirely by reset == 2.
- B=5..8 templates cover the non-split `k_dq_gemv_m` path; small-N (<=400, split-warp) dp4a
  batch calls with nt>4 return `-3` and fall back to 4 + remainder. All model tensors in the
  small-nt path use the non-split path (verified indirectly by timings/tests).
- `test_phase2` runtime/memory benches were run under `flock`; GPU benches from other jobs can
  still contend for VRAM (not CPU/DRAM), and clean timings carry a few percent spread even with
  interleaving (p5 was 118.1-131 ms across windows).
- Not measured: `serve` HTTP latency, `BLOOD_CPU=native` build, MTP/`--lookup` speed (only
  tests), nt=9..63 profile (only nt=1..8 and p64/p256). `hc_mix_batch`'s attn-vs-ffn gap was
  observed but not root-caused; reducing it (~5 ms at nt=5) is the largest remaining fixed
  hc item.
- `engine/vendor/lib/libqkernels.a` is gitignored; rebuild it with `sh cuda/build.sh`.
