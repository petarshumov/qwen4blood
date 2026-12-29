# Decode dispatch: GPU call audit and host-overhead reduction

## GPU decode call audit (baseline)

Scope: one greedy decode step of Qwen4-35B-A3B (UD-IQ4_XS) on the GPU host at `--gpu-mb auto`
(at that time 12 expert layers + 28 CPU-expert layers, 7,376,719,872 B uploaded; the current
1280 MiB headroom gives 10 expert layers, 6,504,304,640 B), GTX 1080 8 GB sm_61, CUDA 12.4.
Baseline profile = the pre-fix build with an instrumented clone: CUDA event pairs around every
kernel launch, wall timer around the host shim (host pack + H2D + kernel launches + D2H + sync).
The GPU lock serialises kernel launches but not CPU load from other jobs; treat per-call numbers
as ±5-10%. All matvec GB/s are weight bytes / kernel event time; wall GB/s includes host/DMA
time.

### Summary

- Dense weight bytes moved per decode step: **2,244.7 MB** across **~300 top-level GPU shim calls**
  (all matvec launches counted below).
- Baseline GPU time in one decode step: **19.37 ms** (sum of top-level shim wall times), effective
  **115.9 GB/s**. At the 220 GB/s dp4a ceiling the dense weights would cost **10.20 ms**: **9.17 ms**
  of avoidable time.
- The largest single bucket is not a dp4a gemv at all: HC mix (`hc_attn`/`hc_ffn`/`hc_head`) is
  fp32 dequant and takes 5.12 ms for 323 MB (63 GB/s wall), 3.65 ms over the ceiling.
- Baseline auto decode (`--stats`, 16 greedy tokens): `gen_ms` 624.4 median, `decode_ms` 444.95 median
  (27.8 ms/token default, ~26.7 native at the time).

### Full call table (baseline, one decode step at auto)

`ev` = per-call CUDA event time (kernel + inter-event launch gap); `wall` = per-call host shim wall
time. Sub-kernels inside a fused shim have no wall (marked —). `calls` is calls per decode token
(leased across the 40 layers; 10 attention / 30 GDN layers, 12 GPU-expert layers).

| Call / tensor | Shape (K x N) | Kind | Calls | ev µs | GB/s (ev) | wall µs | total ms (top) | Floor@220 ms | Waste ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HC mix — all** (`hc_attn_down/up`, `hc_ffn_down/up`, head) | — | fused shim | 81 | — | — | — | **5.123** | 1.469 | **3.654** |
| `hc_down` (attn/ffn) | 8192 x 260 | Q8_0 fp32-dequant | 80 | 22.25 | 101.7 | — | 1.780 | 0.823 | 0.957 |
| `hc_up` (attn/ffn) | 256 x 8192 | Q6_K fp32-dequant | 80 | 23.63 | 72.8 | — | 1.890 | 0.626 | 1.264 |
| `hc_down` (head) | 8192 x 256 | Q8_0 fp32-dequant | 1 | 20.5 | 108.8 | — | 0.021 | 0.010 | 0.011 |
| `hc_up` (head) | 256 x 8192 | Q6_K fp32-dequant | 1 | 27.6 | 80.6 | — | 0.028 | 0.010 | 0.018 |
| `hc_mix_fused` host overhead (81 calls) | — | pack/H2D/D2H/sync | 81 | — | — | — | 1.401 | — | 1.401 |
| **GDN — all** (`prep+finish` wall) | — | fused chain | 30 | — | — | 177.9 | **5.337** | 3.575 | **1.762** |
| `gdn_qkv_gate.weight` | 2048 x 12288 | Q5_K dp4a | 30 | 84.93 | 203.7 | — | 2.548 | 2.359 | 0.189 |
| `gdn_prep_kernel` | — | conv/gate prep | 30 | 6.59 | — | — | 0.198 | — | 0.198 |
| `gdn_step_kernel` | — | conv/state update | 30 | 23.70 | — | — | 0.711 | — | 0.711 |
| `gdn_gate_pack` | — | gate packing | 30 | 16.11 | — | — | 0.483 | — | 0.483 |
| `ssm_out.weight` | 4096 x 2048 | Q8_0 dp4a | 30 | 47.69 | 186.9 | — | 1.431 | 1.215 | 0.215 |
| **Attention — all** (`attn_layer_total`) | — | fused chain | 10 | — | — | 214.7 | **2.147** | 1.317 | **0.830** |
| `attn_q.weight` | 2048 x 8192 | Q8_0 dp4a | 10 | 78.13 | 228.2 | — | 0.781 | 0.810 | 0.000 |
| `attn_k.weight` | 2048 x 512 | Q8_0 dp4a | 10 | 8.60 | 129.5 | — | 0.086 | 0.051 | 0.035 |
| `attn_v.weight` | 2048 x 512 | Q8_0 dp4a | 10 | 8.70 | 128.0 | — | 0.087 | 0.051 | 0.036 |
| `attn_prep_q` (norm+rope) | — | prep | 10 | 16.28 | — | — | 0.163 | — | 0.163 |
| `attn_prep_k` | — | prep | 10 | 14.95 | — | — | 0.150 | — | 0.150 |
| `attn_core` (scores/softmax/v) | — | flash attn | 10 | 13.72 | — | — | 0.137 | — | 0.137 |
| `attn_gate_pack` | — | gate pack | 10 | 7.68 | — | — | 0.077 | — | 0.077 |
| `attn_output.weight` | 4096 x 2048 | Q8_0 dp4a | 10 | 41.47 | 214.9 | — | 0.415 | 0.405 | 0.010 |
| attn host/sync overhead (10 calls) | — | H2D/D2H/sync | 10 | — | — | — | 0.252 | — | 0.252 |
| **MoE fused (GPU-expert layers)** | — | fused chain | 12 | — | — | 146.7 | **1.761** | 0.926 | **0.835** |
| `moe_gu` (`gate/up_exps`) | 2048 x 512 x 8 slots | IQ4_XS dp4a | 12 | 55.59 | 160.3 | — | 0.667 | 0.486 | 0.181 |
| `moe_gu_shared` (`gate/up_shexp`) | 2048 x 512 | Q8_0 dp4a | 12 | 15.19 | 146.7 | — | 0.182 | 0.122 | 0.060 |
| `moe_pack_act` | — | pack 9 slots | 12 | 3.76 | — | — | 0.045 | — | 0.045 |
| `moe_down` (`down_exps`) | 512 x 2048 x 8 slots | Q4_K dp4a | 12 | 42.58 | 110.8 | — | 0.511 | 0.257 | 0.254 |
| `moe_down_shared` (`down_shexp`) | 512 x 2048 | Q8_0 dp4a | 12 | 11.35 | 98.2 | — | 0.136 | 0.061 | 0.075 |
| moe host/pack/sync tail | — | H2D/D2H/sync | 12 | — | — | — | 0.266 | — | 0.266 |
| **Shared expert old path** | — | per-matrix gemv | 84 | — | — | — | **1.580** | 0.425 | **1.155** |
| `ffn_shexp_gate_up` (`gate/up_shexp`) | 2048 x 512 | Q8_0 dp4a | 56 | 9.48 | 117.5 | 19.35 | 1.084 | 0.284 | 0.800 |
| `ffn_down_shexp` (`down_shexp`) | 512 x 2048 | Q8_0 dp4a | 28 | 9.55 | 116.7 | 17.75 | 0.497 | 0.142 | 0.355 |
| **Router** `ffn_gate_inp.weight` | 2048 x 256 | F32 gemv | 40 | 13.90 | 150.9 | 26.58 | **1.063** | 0.381 | **0.682** |
| **Output head** `output.weight` | 2048 x 248320 | Q6_K dp4a | 1 | 1794.0 | 232.5 | 1943.3 | **1.943** | 1.896 | 0.047 |
| **PLE** `ple_key.weight` | 2048 x 8192 | BF16 gemv | 1 | 156.7 | 214.2 | 177.6 | 0.178 | 0.152 | 0.025 |
| `ple_value.weight` | 2048 x 2048 | BF16 gemv | 1 | 37.9 | 221.4 | 51.4 | 0.051 | 0.038 | 0.013 |
| **Indexer** `attn_indexer.k_proj.weight` | 2048 x 128 | BF16 gemv | 10 | 8.60 | 61.0 | 19.0 | **0.190** | 0.024 | **0.166** |
| **TOTAL** | | | | | | | **19.373** | **10.203** | **9.170** |

Notes:
- `attn_k`/`attn_v` low event GB/s is mostly fixed 8-12 µs launch/event overhead around a 4.6 µs
  kernel (the isolated dp4a bench for Q8_0 2048x512 is 240 GB/s).
- `gdn_finish_total` wall (170 µs/layer) includes waiting for the async `prep` gemv plus
  `step`/`gate_pack`/`ssm_out`; the non-matvec part of GDN is 1.40 ms of the 1.76 ms waste.
- The old shexp path (84 calls) is the clearest overhead target: 1.58 ms wall vs 0.43 ms floor and
  only 59-63 GB/s effective.

### Ranking by wasted time against 220 GB/s

| Rank | Bucket | Wall ms | Floor ms | Waste ms | Notes |
|---:|---|---:|---:|---:|---|
| 1 | HC mix (fp32 dequant + host overhead) | 5.123 | 1.469 | 3.654 | kernels 3.718 ms + overhead 1.401 ms; out of allowed-file ownership for kernel rewrite |
| 2 | GDN chain (dp4a gemv + device kernels) | 5.337 | 3.575 | 1.762 | gemv waste 0.404; non-matvec kernels + overhead 1.36 |
| 3 | Shared expert old per-matrix path | 1.580 | 0.425 | 1.155 | 84 calls, 57-63 GB/s wall |
| 4 | MoE fused (GPU layers) | 1.761 | 0.926 | 0.835 | `moe_down` 110.8 GB/s, `moe_down_shared` 98.2 GB/s |
| 5 | Attention layer | 2.147 | 1.317 | 0.830 | q/k/v/out near ceiling; waste is prep/core/pack/overhead |
| 6 | Router F32 (batch 1) | 1.063 | 0.381 | 0.682 | kernel 13.9 µs + 12.7 µs host roundtrip |
| 7 | Indexer k_proj BF16 | 0.190 | 0.024 | 0.166 | 19 µs wall/call for 0.52 MB |
| 8 | Output head | 1.943 | 1.896 | 0.047 | 232.5 GB/s kernel + 149 µs D2H of 993 KB logits |
| 9 | PLE key/value | 0.229 | 0.191 | 0.038 | near ceiling |

### Fixes landed (inside the dispatch files)

1. **Shared-expert fusion** (`qshim_dp4a.c`, `qkernels.h`, `engine/cuda.blood`, `engine/model.blood`).
   New `qk_h_shexp_ffn_q8` runs gate+up (`qk_moe_gu`, one slot) -> on-device pack -> down
   (`qk_moe_down`, accumulate 0) in one shim: one H2D, one sync. Old path was 3 gemv calls per
   layer (gate, up, down) = 84 calls/token. Now 28 calls/token for CPU-expert layers and included
   in `moe_ffn_fused` for GPU-expert layers.
2. **Router + shared-expert chain** (`qk_h_moe_prep_q8`, `gpu_moe_prep`, `moe_ffn`). For the 28
   CPU-expert layers the F32 router gemv and the shexp chain share one activation H2D/pack, one
   sync, and two async D2H copies (logits 1 KB + shexp 8 KB). Router call count per token drops
   from 40 separate calls to 12 (only GPU-expert layers still call router standalone).
3. **Batch-1 F32/BF16 small-N gemv** (`qk_gemv_fp_small`, wired from `qk_h_gemv_q8` for N<=400).
   One block per output row, 4 warps per row split-K over `K/4`, float4 / bf16x4 vector loads,
   `__ldcs` for weights and `__ldg` for the reused 8 KB activation (kept hot in L1/L2); no shared
   activation staging and no block sync before the reduction. Serves router (F32 2048x256) and
   indexer (BF16 2048x128). Two-level sum order differs from the old kernel.
4. **HC pinned-async shim** (`qk_h_hc_mix_q8`, `gpu_hc_mix` wrapper). Same `qk_hc_down` /
   `qk_hc_up_mix` kernels, but pinned host staging + async H2D/D2H + single sync, matching the
   baseline shim in one owned file (falls back to `qk_h_hc_mix` for unsupported shapes).
5. **Small-K direct block path** (`dq_chunk`, Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS). When a warp's chunk is
   <=2 K-blocks and the row is 16 B aligned, decode blocks directly from global instead of
   staging through shared memory and `__syncwarp`. Targets `moe_down` Q4_K (K=512, 2 blocks),
   `moe_down_shared` Q8_0 (K=512), and the fused shexp down.
6. **`k_moe_gu` gate/up parallelism** (`qkernels_dp4a.cu`). 2 warps per row (one gate, one up),
   4 rows per 256-thread block; doubles active warps for the single-slot shexp case and removes
   the serial gate->up dependency per warp. Arithmetic is bit-identical to the old kernel.
7. **Host allocation cleanup** (`moe_ffn`). Softmax now reuses the logits buffer (no `probs`
   copy), `sp` is only allocated for CPU-expert layers, and `gate/up/act/down` are allocated
   lazily only on serial/fallback paths (GPU/parallel paths no longer zero-fill them).

### Measurements

`cuda/*.cu` built with `sh ../cuda/build.sh` (sm_61) and `libqkernels.a` copied back; engine rebuilt
with `blood build qwen4blood.main -o qwen4blood`.

Parity / gates (all on the final build):
- `test_dp4a --no-bench`: `correctness: PASS (failures=0)`.
- `test_kernels`: `done, failures=0`.
- `test_phase2`: `53 checks, failures=0`.
- `blood test --release`: `65 executed, 65 passed, failed=0`; `blood check`: ok; `blood lint`:
  pre-existing warnings only (none in modified files).
- `gen --greedy --stats --gpu-mb 0 -n 16` vs `tests/ref/gen_prompt_seq.json`: **16/16 exact**
  (ids end `... 314, 14898, 369, 21047, 13`). At auto the final build is deterministic across
  4 A/B reps and now also follows the oracle path 16/16 (previously the documented
  near-tie 17163 drift); the F32 router sum-order change flipped that near-tie toward the oracle.

A/B decode at auto (same binary build, alternating baseline vs new build, n=4 each,
same GPU lock window; `--greedy --stats -n 16`):

| Rep | Base gen_ms | Base decode_ms | New gen_ms | New decode_ms |
|---:|---:|---:|---:|---:|
| 1 | 620.81 | 441.71 | 615.77 | 436.81 |
| 2 | 624.17 | 444.74 | 610.18 | 432.44 |
| 3 | 624.68 | 445.17 | 609.57 | 431.72 |
| 4 | 629.53 | 447.16 | 616.33 | 437.60 |
| **median** | **624.42** | **444.95** | **613.06** | **434.63** |

- Decode median improvement: **-10.32 ms / 16 tokens = -0.65 ms/token** (min pair -9.99 ms;
  -2.3% decode_ms). Gen median **-11.36 ms** (-1.8%). Native baseline is ~26.7 ms/token;
  this build measured default ~27.8 -> 27.2 ms/token.
- Earlier intermediate A/Bs on the same box showed -10 to -13 ms decode_ms across all changes;
  the spread between runs (±3-7 ms per side) is dominated by host load, not code.

What remains:
- HC fp32 kernels (3.65 ms waste, 5.1 ms wall) are still the dominant bucket and cannot be
  reduced further inside these files without touching `qkernels.cu`/`qshim2.c`; single-level
  activation quantization fails the hc test (mixed max diff 0.065 vs 1e-4 tolerance), double-level
  fails marginally (2.3e-4), triple-level passes (1e-6) but needs extra norm/pack kernels whose
  launch/DMA cost eats most of the dp4a gain on this shape.
- GDN non-matvec kernels (`step` 711 µs, `gate_pack` 483 µs, prep 198 µs) and attn prep/core
  (727 µs) are outside owned files.
- Output-head D2H is 149 µs (993 KB logits); would need device-side top-k/sampling to remove.

### Unverified

- Post-fix per-kernel CUDA event table was not re-collected; only the baseline table above is
  event-instrumented. After-fix gains are measured by the A/B decode runs and the gates.
- No KLD/perplexity quality gate exists for F32 router sum-order change or the dp4a paths (same
  caveat as above). Auto trajectory coincidentally matches the CPU oracle 16/16 in 4/4 runs
  on this prompt; only the 0 MB parity gate is required.
- D2H logits / router changed trajectory only on near-ties; other prompts were not sampled.
- Pinned-async HC shim was measured earlier in the instrumented clone (-4.4% hc wall); its
  isolated contribution in the final A/B is inside the ±noise band and not separately isolated.
- `blood lint` exits 1 on pre-existing repository warnings (large_copy_struct, unwired_export,
  silent_catch in tokenizer tests); no new warning points at the modified files.

## Dispatch optimizations and host-overhead reduction

Scope: one auto-budget decode step of `qwen4blood` on the GPU host (Qwen4-35B-A3B
UD-IQ4_XS, 10 GPU expert layers / 6.50 GB, prompt `The capital of France is`, greedy,
`--no-lookup`). All GPU runs serialized with `flock /tmp/qwen4blood-gpu.lock`.

### Method: opt-in shim profiler (`Q4B_PROF`)

`cuda/qprof.h` adds a compile-time `QP_TRACE(name)` scope around the decode
shims (`qshim.c`, `qshim2.c`, `qshim_dp4a.c`) plus wrappers for
`cudaStreamSynchronize`, `cudaMemcpyAsync`/`cudaMemcpy`/`cudaMemcpy2DAsync`
and `cudaMemsetAsync`; with `Q4B_PROF_OUT=1` every event (wall, sync wait,
memcpy issue time, H2D/D2H bytes) is dumped at exit as `QP` lines to stderr.
Without `-DQ4B_PROF` `QP_TRACE` expands to nothing; the committed
`libqkernels.a` is the normal `-O3` build. Scratch profiled runs used
`OPT="-O3 -DQ4B_PROF" sh ../cuda/build.sh`.

Analysis: 16-token decode run, steady blocks 2..15 (14 tokens), block
delimited by the output-head `dq_gemv_q8` (`d2h == 993280` bytes). Counts are
per decode token. `wall` is the shim entry-to-exit time, `sync` the time
inside `cudaStreamSynchronize` (includes waiting for GPU kernels), and
`host = wall - sync - memcpy_issue`. Because GPU work is now often chained
across shims, sync wait is attributed to the shim that finally waits, not
to the kernel's launch site.

### Before (baseline build + profiler only)

Steady GPU-shim wall 15.9 ms; inter-shim gaps 12.64 ms of which
`dq_shexp_launch -> dq_shexp_result` (CPU routed experts running while the
shared expert runs on the side stream) is 11.25 ms and
`gdn_tail_prep -> gdn_tail_finish` (host beta/alpha matvec) is 0.96 ms
(overlapped with the async qkv GEMV). Steady block span 28.73 ms; gap
between blocks (sampler argmax + generate loop) 0.153 ms.

| shim call (per token) | calls | wall ms | sync ms | H2D KB | D2H KB |
|---|---:|---:|---:|---:|---:|
| `dq_hc_mix_q8` (hc_mix + head mix) | 81 | 4.764 | 4.161 | 2841.5 | 664.8 |
| `gdn_tail_finish` | 30 | 4.266 | 3.985 | 7.7 | 245.8 |
| `dq_gemv_q8` (router 40, indexer q 10, PLE 2, head 1) | 53 | 3.135 | 1.744 | 2.2 | 993.3 |
| `attn_layer` | 10 | 1.937 | 1.707 | 45.2 | 122.9 |
| `dq_moe_ffn_q8` (GPU expert layers) | 10 | 1.304 | 1.197 | 25.0 | 81.9 |
| `dq_shexp_launch` | 30 | 0.239 | 0 | 67.2 | 245.8 |
| `gdn_tail_prep` | 30 | 0.203 | 0 | 558.9 | 0 |
| `h_gemv` (PLE) | 2 | 0.195 | 0.182 | 16.4 | 41.0 |
| `dq_shexp_result` | 30 | 0.055 | 0.037 | 0 | 0 |
| **total top-level events** | **276** | | | **3564.0** | **2441.5** |

Per-token heap churn (alloc profile `n=2` minus `n=1`, auto):
**~3.4K allocations, 6.4 MiB/token**, dominated by `moe_ffn_batch`/
`moe_experts_flat` scratch (`a_all`/`down_all`), the 993 KB logits vector, and
per-layer `Vec` outputs.

### Fixes

1. **Router and indexer projections fused into `qk_h_hc_mix_q8x`** — the
   HC mix shim now takes optional extra small GEMVs (`F32` router for the FFN
   mix; `BF16` indexer k, and q only when the long-context indexer is active)
   and runs them on the device-resident `mixed` output. Removes 50
   `dq_gemv_q8` calls/token (40 routers + 10 indexers) and their H2D/D2H/sync
   round trips. `hc_mix_layer_ffn_logits` returns the router logits directly.
2. **Device-resident HC residual + GPU combine** — `qk_h_hc_res_load/store`
   keeps the 8192-float residual on the device; `qk_h_hc_mix_q8x` takes a
   `res_dev` flag and skips the 32 KB H2D + host memcpy; the new
   `k_hc_combine_dev` kernel applies `res = res + blk * w` with explicit
   `__fmul_rn`/`__fadd_rn` (matching the CPU build's non-contracted
   multiply+add bit for bit). GDN finish and attention output stay on device
   (`gdn_tail_finish_d`, `qk_h_attn_layer_d`); combine source mode 1/2 reads
   them directly. This chains GDN step/gate/ssm_out → combine → next
   HC mix/FFN under one sync.
3. **`k_gdn_step_gate_pack`** — fused GDN step + RMSNorm-gate + Q8_K pack;
   microbench 45.0 → 43.5 µs/pair; state and activation bytes identical.
4. **`k_attn_prep_qk`** — fused Q/K RMSNorm+rope prep; microbench 28.7 →
   14.4 µs/pair; bit-identical.
5. **Attention gate + Q8_K pack fused into `k_attn_batch_sparse`** — when
   `head_dim == 256`, `n_tokens == 1` and a gate is supplied,
   `qk_attn_batch_compact_gate` packs each head's 256 outputs straight into
   the `qk_act_block`, skipping the 16 KB intermediate attention write/read
   and the separate gate-pack kernel (10 calls/token); original path kept as
   fallback.
6. **Pinned staging** — `hc_host_reserve` in `qshim2.c` switched from
   `malloc` to `cudaHostAlloc`; new combine staging buffers are pinned;
   no `malloc`/`free` remain in any shim.
7. **Logits buffer reuse** — `forward_token_reuse` lets `generate` reuse the
   993 KB logits `Vec` across decode steps instead of zero-filling and
   malloc/freeing it every token.
8. **SIMD greedy argmax** — `sampler.argmax` does a `f32x8` max pass plus a
   compare/bitmask first-index pass; inter-block gap 0.153 → 0.025 ms/token.
9. **CPU-expert scratch in `State`** — `moe_a`/`moe_d` reuse the flat MoE
   `a_all`/`down_all` buffers; removes 2.4 MB of zero-fill + 60 allocations
   per token. Per-token churn drops from 6.4 to 3.0 MiB.

### After (final build, same prompt/conditions)

| shim call (per token) | calls | wall ms | sync ms | H2D KB | D2H KB |
|---|---:|---:|---:|---:|---:|
| `dq_hc_mix_q8x` (hc attn/ffn/router/indexer + chained GDN wait) | 80 | 9.428 | 8.570 | 187.2 | 702.7 |
| `dq_gemv_q8` (PLE 2 + head 1) | 3 | 2.130 | 1.875 | 2.2 | 993.3 |
| `attn_layer` | 10 | 1.850 | 1.661 | 45.2 | 41.0 |
| `dq_moe_ffn_q8` | 10 | 1.318 | 1.206 | 25.0 | 81.9 |
| `hc_combine_dev` (new) | 80 | 0.339 | 0 | 329.0 | 0 |
| `dq_shexp_launch` | 30 | 0.249 | 0 | 67.2 | 245.8 |
| `h_gemv` (PLE) | 2 | 0.209 | 0.195 | 16.4 | 41.0 |
| `gdn_tail_prep` | 30 | 0.202 | 0 | 558.9 | 0 |
| `gdn_tail_finish_d` (new, async) | 30 | 0.186 | 0 | 7.7 | 0 |
| `dq_hc_mix_q8` (head mix) | 1 | 0.060 | 0.053 | 32.8 | 8.2 |
| `dq_shexp_result` | 30 | 0.051 | 0.034 | 0 | 0 |
| **total top-level events** | **306** | | | **1271.5** | **2113.8** |

Notes: `dq_hc_mix_q8x` wall/sync now includes the GDN GPU work that used to
be waited in `gdn_tail_finish` (its 4.27 ms moved into the next chained sync),
so per-shim sync columns are not directly additive across rows. The dispatch
effect is in the removed sync boundaries, memcpy volume and gaps:

- H2D per token 3564 → 1272 KB (-2.29 MB, -64%).
- D2H per token 2442 → 2114 KB (-328 KB).
- Top-level shim calls 276 → 306 (80 new async combine launches replace
  removed router/indexer calls; combine is async and adds no sync).
- Steady block span 28.73 → 28.49 ms (-0.24 ms) and inter-block gap
  0.153 → 0.025 ms (-0.13 ms) in the profiled (loaded) run: **-0.37 ms/token**
  trace proxy.
- Isolated microbench: GDN pair 45.0→43.5 µs; attn prep pair 28.7→14.4 µs;
  hc_down 16.3 µs, hc_up 14.5 µs (baseline, unchanged).

#### Before/after decode A/B (default build, auto, 16 tokens)

Interleaved base/current, `BLOOD_THREADS=8 taskset -c 0-7
GLIBC_TUNABLES=glibc.malloc.hugetlb=1`, 8 pairs, the host shared with other jobs (load
average 6.8–14):

| pair | base decode ms | cur decode ms | diff ms/16 | diff ms/token |
|---:|---:|---:|---:|---:|
| 1 | 428.82 | 436.77 | +7.95 | +0.50 |
| 2 | 429.37 | 409.59 | -19.77 | -1.24 |
| 3 | 430.88 | 433.21 | +2.33 | +0.15 |
| 4 | 421.04 | 416.27 | -4.78 | -0.30 |
| 5 | 449.33 | 420.76 | -28.57 | -1.79 |
| 6 | 420.17 | 435.37 | +15.21 | +0.95 |
| 7 | 446.12 | 409.51 | -36.62 | -2.29 |
| 8 | 429.82 | 433.57 | +3.75 | +0.23 |
| **median** | **429.60** | **426.99** | **-2.61** | **-0.16** |
| **paired mean** | | | **-7.56** | **-0.47** |

A quieter single current run gave decode 411.74 ms/16 (baseline gate range
417–423 ms/16); no clean quiet A/B was possible while other jobs used the GPU host. The
achieved gain is therefore **~0.4–0.5 ms/token under
the measured load**, below the -1 to -2 ms/token target; the trace tables
above show the remaining time is GPU kernel work (HC mix/GDN/attn) and the
CPU routed-expert interval, not remaining dispatch/host pieces.

### Gates and exactness

- `blood test --release`: **70/70** passed.
- CUDA `test_kernels`: **failures=0**; `test_phase2`: **53 checks,
  failures=0**; `test_dp4a --no-bench`: **PASS**.
- `tests/parity.py` `--gpu-mb 0`: tokenizer **58/58**, greedy **16/16**
  (ids `[11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314,
  14898, 369, 21047, 13]`).
- Greedy auto ids identical to baseline: same 16 ids.
- Logits byte-identical to the baseline build:
  - 5-token prompt, `-n 2`: `cmp` identical (`LOGITS_IDENTICAL`).
  - 214-token prompt, `--force-ids` 16 steps: `cmp` identical
    (`LONG_FORCE_IDENTICAL`; both dumps share md5
    `bc7a106f8531d4429b00932701f0a70d`).
- KLD vs CPU oracle on the 214-token forced dump: mean 0.957 nats, last
  0.698, max 2.342, teacher-forced ppl 3.464 → 10.342. **This is outside
  the docs/kld-eval.md suggested band (mean ≤0.15 / last ≤0.10 / pos0
  ≤0.80), but the baseline dump is byte-identical to ours**,
  so this change introduces zero KLD drift; the baseline-vs-oracle gap is a
  pre-existing merged-tree issue (baseline dumps showed the same drift); resolved
  later by the grouped-prefill fix, and the current gate passes at 2400 and auto (see
  `docs/kld-eval.md`).
- Alloc profile (auto, `n=2` minus `n=1`): ~3.4K allocations/token,
  **3.0 MiB/token** (from 6.4 MiB/token).

### Unverified / not done

- No quiet-machine A/B: the host was shared (load 6.8–14); the decode delta
  is reported from interleaved pairs and the deterministic trace counters.
- Native build (`scripts/build-native.sh` / `run-native.sh`) was not
  rebuilt/retimed in this change; all Blood changes are shared, CPU parity
  `--gpu-mb 0` passes, but native timing is unmeasured.
- MTP path compiles and its tests are in the 70/70 run; MTP perf not timed.
- Dev path activates only when `m.gpu.full` (all trunk dense weights
  uploaded) and `gpu_hc_dev_ok()` (not `Q4B_GPU_FP32=1`); lower budgets and
  fp32 env use the old per-layer fallback paths (parity 0 and unit tests
  cover those).
- Long-context (>7200 MB / very long KV) not re-run; device-res HC and
  async GDN/attn keep the same allocation sizes as before.
- Ideas left for a follow-up with bigger expected payoff (not implemented):
  HC kernel bandwidth (hc_down norm computed redundantly in 33 blocks; hc_up
  occupancy/tail; OE experiments 13/26 were slower and reverted), CPU
  Q4_K-down expert kernel (~1 ms/40 layers headroom per docs/cpu-experts-v2),
  and an extra GPU expert layer if headroom permits (math reference changes).
