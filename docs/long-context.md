# Long-context attention: tiled flash prefill, split-K decode, Q8 KV shadow

Verified on the GPU host (2026-12-28). Machine: Ryzen 7 7800X3D, 32 GB DDR5, GTX 1080 8 GB
(sm_61, CUDA 12.4), reference llama-server stopped. GPU runs are serialized with
`flock /tmp/qwen4blood-gpu.lock`; other jobs shared the host's CPU during the end-to-end runs,
so absolute timings drift several percent and paired A/B runs are the comparison of record.
`libqkernels.a` is rebuilt with `sh cuda/build.sh`.

## Result summary

| item | before (previous path) | after | delta |
|---|---|---|---|
| prefill attention kernel, T=4096 causal, 10 layers | ~4.09 s (previous chunked path; per-layer 409 ms) | **~1.14 s** (113.5 ms/layer q8, 122.0 ms/layer f32) | **-72 % (3.6x)** |
| kernel rate, T=512..4096 | 650-680 GFLOP/s fast mode, 300-360 slow mode (T>=2048 bimodal) | **1127-1215 GFLOP/s flat**, all T | >=2x at large T, stable |
| decode attention kernel, T=1 n_kv=4096 QSA-50% | 475 us/layer | **59.3 us/layer** (q8) / 75.4 (f32) | **8.0x / 6.3x** |
| decode attention kernel, T=1 n_kv=2048 QSA-50% | 213 us/layer | **29.0 us/layer** (q8) / 42.7 (f32) | **7.3x / 5.0x** |
| end-to-end p4096 prefill (auto, paired A/B) | 61.78 s | 58.82 s | -4.8 % (-2.96 s) |
| end-to-end p4096 decode (auto, `--no-lookup`, paired A/B) | 33.86 ms/tok | 30.25 ms/tok | **-10.6 %** |
| end-to-end p2052 decode | 32.10 ms/tok | 29.39 ms/tok | **-8.4 %** |
| greedy ids p512/p1024/p2052/p4096 | | **identical** to base on all four | |
| parity `--gpu-mb 0` | | **16/16 PASS** | |

Targets: p4096 prefill attention < 1.5 s met (1.14 s). Long-context decode -25 % end-to-end is not
reachable from the attention path alone: in the previous tree the non-attention decode work is
28.5 ms/tok (MoE/GDN/hc, `--no-lookup` p512 baseline), 84 % of p4096 decode, so even deleting the
whole long-context attention path caps the end-to-end gain at ~16 %. What was cut is the attention
path itself: p4096 decode attention (kernel + QSA + mask build) dropped from ~6.0 ms/tok to
~1.7 ms/tok (~-72 %), and the end-to-end decode improved -10.6 % at p4096 / -8.4 % at p2052.

## Diagnosis of the T>=2048 bimodality

Earlier measurements established that `k_attn_batch`/`k_attn_batch_sparse` (one 256-thread block per
(query head, token), scalar shared-memory score buffer of n_kv floats, warp-strided V loop) toggles
between ~0.027 and 0.055-0.073 us/cell (600-680 vs 210-360 GFLOP/s), non-reproducibly across
processes, and that the 2-head-block probe lost in the fast mode. Benchmarks here (final object
files, tests rebuilt): old kernel at T=512 3.18 ms/layer (676 GFLOP/s), T=1024 13.2 ms (651),
T=2048 95.8-100.1 ms (354-359 GFLOP/s, i.e. always in the slow mode at large T in this tree).
The cost model explains why the old structure cannot be fixed by micro-tuning:

- Each block read its whole KV span from global for one query head: at 4096 tokens the block grid
  issues 16 head blocks per token x 4096 tokens over a 2 MB L2 (KV for 2 kv heads at 2048 cells is
  8 MB), so the 8 blocks sharing a kv head rely on phase-locked L2 hits. When they drift the row
  goes DRAM-bound (8x traffic), which is the observed bimodality.
- Per-cell work was 8 scalar K loads + 8 FMA + 5 dependent warp shuffles for the score (plus 8
  scalar V loads + 8 FMA), and the 5 serial `__shfl_down` steps (~10-20 cycle latency each) were
  not overlapped: the kernel was latency/issue-bound at ~12 % of the FMA peak in both modes.
- The two-pass softmax needs `n_kv` floats of shared memory per block, so the block cannot share
  its K/V load across query heads.

The rebuild sidesteps the L2 phase-locking instead of chasing a fast-mode trigger: one block
handles a kv head and all 8 query heads that use it (16 heads / 2 kv heads = 8), loads each K/V
tile once into shared memory, and runs an online (tiled) softmax. This cuts global KV traffic 8x
deterministically, removes the cross-block lockstep dependence (timings are flat across T), and
reduces per-cell instructions with float4 shared-memory layout and 4-cell unrolling.

## Kernel changes (`cuda/qphase2.cu`)

New kernels, selected from `qk_attn_batch_compact` / `qk_attn_batch_compact_q8` when
`head_dim == 256 && n_head == 8*n_head_kv` (the model shape); other shapes keep the old kernels
(so the 4/2 hd=64 test case still covers the old path).

- `k_attn_tiled<Q8>` (prefill, T>=2): grid `(n_head_kv, n_tokens)`, 256 threads = 8 warps, warp w
  is query head `kh*8+w`. Online softmax over tiles of `ATT_TILE = 16` cells in shared memory
  (tile 16x256 floats = 16 KB + 8x16 score/weight slots -> 16.9 KB dynamic smem, enabling 4-5
  resident blocks/SM instead of 2 at 32 KB). Warp lane owns dims `lane*4..+3` and
  `128+lane*4..+3`, so q/K/V/output use two conflict-free float4 loads/stores per cell; the score
  dot is 8 FMA + 5 shfl, and the score loop unrolls 4 cells so the 4 shuffle chains interleave.
  The V loop unrolls 4 cells (8 float4 loads + 8 FMA per cell into two float4 accumulators).
  Dense rows (>=87.5 % allowed) load all cells and apply the mask check; sparse QSA rows walk
  only the compacted `cells` list. m/l updates and exp are per tile (1 exp/lane per 16 cells).
- `k_attn_decode<Q8>` + `k_attn_decode_combine` (T=1): flash-decoding split over the allowed
  cell list into `n_splits = clamp(ceil(n_kv/64), 1, 32)` chunks (grid `(n_head_kv, n_splits)`,
  i.e. up to 64 blocks = 3.2/SM instead of 16 blocks). Each block runs the same 8-head online
  softmax over its chunk and writes partial `(acc, m, l)`; the combine kernel merges up to 32
  splits per head with one warp computing `exp(m_s-M)/sum` weights.
- Q8 KV shadow: `k_kv_quant8` quantizes each device KV cell into int8 blocks of 32 dims plus one
  f32 scale per block (dequant `q*scale`, magic-float `0x4B400000` bias conversion, exact for
  signed int8). `k_attn_tiled<true>` / `k_attn_decode<true>` load 4 int8 bytes per thread as one
  int32 and write the dequantized float4 shared tile; the inner loops are then identical to the
  f32 kernels. This cuts K/V traffic 4x (cell 1024 floats -> 1024 bytes + 128 B scales = 3.55x
  fewer bytes per cell, ~4x read amplification eliminated).

### Kernel benchmarks (`./test_phase2`, back-to-back, per layer, heads 16/2 hd 256, causal)

| shape | old `k_attn_batch` | new f32 | new q8 |
|---|---|---|---|
| T=512 causal | 3,184 us (676 GFLOP/s) | 1,793 us (1200 GFLOP/s) | 1,860 us (1157) |
| T=1024 causal | 13,200 us (651) | 7,111 us (1209) | 7,184 us (1197) |
| T=2048 causal | 95,804-100,060 us (354-359) | 28,559 us (1204) | 28,299 us (1215) |
| T=4096 causal | ~383,000 us est. (old slow mode; engine chunked 409 ms/layer) | 121,985 us (1127) | 113,521 us (1211) |

New kernel timings are stable (1.13-1.22 TFLOP/s across T=512..4096, repeated runs within ~2 %),
vs the old 650 -> 350 GFLOP/s cliff at T>=2048. `ATT_TILE=16` vs 32 gave ~1.3x at T=4096
(161 -> 122 ms/layer) thanks to higher occupancy; 4-cell unrolling gave 1.6x over the first tiled
version (208 -> 122 ms/layer) by hiding the serial shuffle latency.

Decode (`T=1`, compact sparse path; qsa-50% = alternating 4-cell blocks + tail):

| shape | old compact | new f32 | new q8 |
|---|---|---|---|
| n_kv=2048 all allowed | 334 us | 69.2 us | 52.9 us |
| n_kv=2048 QSA-50% | 213 us | 42.7 us | 29.0 us |
| n_kv=4096 all allowed | 669 us | 123.5 us | 96.8 us |
| n_kv=4096 QSA-50% | 475 us | 75.4 us | 59.3 us |

Sparse rows walk the compacted cell list as before; the compaction pass cost is unchanged.

## Shim / engine plumbing (`cuda/qshim2.c`, `cuda/qkernels.h`)

- `AttnSlot` keeps the f32 shadow `kv` and adds a Q8 shadow (`qkv` int8, `qscale` f32, same token
  capacity; ~28 % extra VRAM per slot; freed by `qk_h_attn_reset_all`). `attn_slot_grow` allocates
  both; `attn_q8_quant` runs `qk_kv_quant8` on newly uploaded cells (`qk_h_attn_batch`) or on the
  new cell plus any re-uploaded range (`qk_h_attn_layer`). Host KV stays f32 and the host mirror
  patch-back in `qk_h_attn_layer` is unchanged.
- `qk_h_attn_batch` tiles tokens by `QK_ATTN_TILE=1024` as before and calls
  `qk_attn_batch_compact_q8` when the Q8 shadow exists and shape checks pass; the f32 tiled path
  runs with `Q4B_ATTN_Q8=0` or when Q8 buffers are absent.
- `qk_attn_set_q8(int)` / `Q4B_ATTN_Q8=0` switches the shadow off for A/B (default on; the tests
  use the setter to exercise both paths on the shim).
- `qk_h_attn_layer` (fused decode) quantizes the new cell in-stream before the attention call and
  calls the q8 variant; everything else in the fused layer is unchanged.
- `qk_attn_batch_compact` still runs the old kernels for non-model shapes (tests: 4 heads/2 kv,
  hd 64) so the old code stays covered.

## End-to-end timings (paired A/B, same session, auto budget 6,504,304,640 B = 10 expert layers)

Protocol: `scripts/bench-lc.sh` (compiled into `scripts/` here): `gen --prompt-file
tests/prompts/p{512,1024,2052,4096}.txt -n 20 --greedy --stats --no-lookup`, base = binary built
from the previous tree, new = current tree.
Runs interleaved per prompt (`base p`, `new p`, ...) under the GPU lock. Decode ms/tok = decode_ms
/ 19 `forward_token` steps.

| prompt | prefill base (ms) | prefill new (ms) | delta | decode base (ms/tok) | decode new (ms/tok) | delta |
|---|---|---|---|---|---|---|
| 512 | 7,025.7 | 6,969.6 | -0.8 % | 29.14 | 28.53 | -2.1 % |
| 1024 | 14,642.0 | 14,570.2 | -0.5 % | 30.43 | 28.93 | -4.9 % |
| 2052 | 29,836.7 | 29,079.6 | -2.5 % | 32.10 | 29.39 | -8.4 % |
| 4096 | 61,776.5 | 58,817.7 | -4.8 % | 33.86 | 30.25 | -10.6 % |

This table is the branch-local paired A/B comparison of the old and new attention kernels. The
current end-to-end long-context numbers are in `docs/performance.md` (p512 5.95 s, p1024 13.07 s,
p2052 26.84 s, p4096 55.12 s, p8192 109.94 s; decode 18.5/22.9/28.3 ms/tok).

Greedy 20-token ids identical base vs new on all four prompts:
p512 `[6511, 314, 9564, 369, 19241, 13, 561, ...]`, p1024 `[314, 14898, 369, 21047, ...]`,
p2052 `[6511, 314, 14898, 369, 21047, ...]`, p4096 `[6511, 314, 9338, 369, 11751, ...]`
(same sequences as earlier measurements). The `p4096` prefill delta (-2.96 s) equals the predicted attention
kernel saving (old 4.09 s vs new chunked `113.8 ms/layer x 10 = 1.14 s`: chunks T=1024 at average
n_kv 512/1536/2560/3584 scale 1/3/5/7x from the 7.11 ms T=1024 bench -> 1.14 s total). The
`lookup` default path was also run at p2052/p4096 (ids identical base vs new) but CPU contention
made its wall times unrepresentative (base 80 s / 190 s prefill during the run), so those numbers
are not quoted.

The residual long-context decode cost at p4096 after this change is ~1.3 ms/tok:
`10 x 59 us = 0.59 ms/tok` attention kernel + ~0.7-1.0 ms/tok QSA score/heap/mask on the host.

## Correctness, KLD and tests

- `cuda/test_phase2`: **60 checks, 0 failures** (53 previous + 5 new: `attn_batch shim q8 kv` x2
  at AT_TOL loosened to 2e-2, max_rel 6.5e-3/7.1e-3; `attn_batch_compact q8 kernel` x3 at
  T=12/kind0, T=9/kind2, T=1 n_kv0=1400, max_rel 5.6e-3..7.0e-3; f32 tiled and split decode
  kernels pass the existing 2e-5 tests: T=12/T=9/T=7/T=1 n_kv0=4100, max_rel <=2.6e-6).
  The old-kernel test cases (`attn_batch kernel`, 4/2 hd=64 compact) still pass unchanged.
- `cuda/test_kernels`: failures=0. `cuda/test_dp4a`: PASS (failures=0).
- `tests/parity.py` / `scripts/regress.sh --no-build` (`--gpu-mb 0` vs
  `tests/ref/gen_prompt_seq.json`): **16/16 greedy ids PASS** (CPU path untouched; tokenizer OK).
- `blood test --release --timeout 1800`: **70/70 passed, 0 failed** in the final tree.
- Greedy ids p512/p1024/p2052/p4096 at auto budget: identical to the baseline (above), including the
  lookup/verify path smoke run at p2052/p4096.
- KLD gate (`qwen4blood logits` on the 214-token prompt, 17 teacher-forced positions,
  `tools/kld_gate.py`): the final tree passes at both budgets — `gpu214[2400]` mean 0.0334 /
  pos0 0.391 / last 0.0006 and `gpu214[auto]` (10 expert layers) mean 0.0415 / pos0 0.510 / last
  0.0005 (band: mean <= 0.15, last <= 0.10, pos0 <= 0.80). At the time of this change the CPU
  oracle fixture was being regenerated after router/MoE sum-order changes, so the incremental
  new-vs-base figures were reported instead; see `docs/kld-eval.md`.

## Files touched

- `cuda/qphase2.cu`: `att_load_tile<Q8>`, `att_row_softmax`, `k_attn_tiled<Q8>`,
  `k_attn_decode<Q8>`, `k_attn_decode_combine`, `k_kv_quant8`, `att_tiled_run<Q8>` dispatch in
  `qk_attn_batch_compact` and new `qk_attn_batch_compact_q8` / `qk_kv_quant8` launchers.
- `cuda/qkernels.h`: declarations for `qk_kv_quant8`, `qk_attn_batch_compact_q8`.
- `cuda/qshim2.c`: Q8 shadow in `AttnSlot`, `attn_q8_on`/`qk_attn_set_q8`/`attn_slot_grow`/
  `attn_q8_quant`, per-tile q8 dispatch in `qk_h_attn_batch`, in-stream quantize + q8 dispatch in
  `qk_h_attn_layer`, q8 free in `qk_h_attn_reset_all`.
- `cuda/test_phase2.cpp`: 5 new checks (shim q8 modes, compact q8 kernel), `qk_attn_set_q8` test
  hook, `bench_attn_compact7` bench (compact tiled f32/q8 prefill + decode).
- `scripts/bench-lc.sh`: long-context benchmark protocol helper.
- `docs/long-context.md` (this file).
- `engine/vendor/lib/libqkernels.a` rebuilt with `sh cuda/build.sh` (gitignored).

## Unverified / limits

- No end-to-end run above 4096 tokens; `QK_ATTN_BATCH_MAX_KV=8192` still caps the GPU attention
  path, and the new tiled/decode kernels inherit that cap.
- No token tiling inside `k_attn_tiled`: each block shares its K/V tile across 8 query heads but
  handles one query token. Dense prefill (T<=2048 chunks) still reads each KV cell once per token
  per kv head; a 2-4 token block would cut that further (not needed for the <1.5 s target at 4096,
  where the kernel is 1.14 s). Sparse QSA rows (chunks 3/4 at 4096) walk per-token cell lists.
- The decode -25 % end-to-end target was not met (-10.6 % at p4096): the remaining 28.5 ms/tok
  is MoE/GDN/hc outside the attention path (see Result summary); the attention path itself is
  down ~72 %. QSA score/heap/mask (~0.7-1.0 ms/tok at 4096) was left as-is.
- Q8 KV shadow is a per-32-dim block absmax quantizer: 0.68 % RMS per element, max_rel ~0.007
  attention output error in the kernel tests and ~0.01 nats incremental KLD vs the f32 tiled
  path on the 214-token prompt. It is on by default (ids unchanged on all four prompts); set
  `Q4B_ATTN_Q8=0` to force the f32 tiled/decode kernels. Its memory overhead is ~28 % of the f32
  KV shadow per slot (freed on reset-all).
- The engine decode path at p2052/4096 auto was not profiled layer-by-layer in this change; the
  decode delta attribution (kernel saving ~4.2 ms/tok at 4096 vs measured -3.6 ms/tok overall)
  relies on the kernel bench + paired end-to-end runs on a shared host (5-10 % noise).
- `lookup`/MTP verify long-context paths: lookup p2052/p4096 ids verified identical; MTP verify at
  >2048 not exercised end to end (it calls `qk_h_attn_batch` with T>1, which now hits the tiled
  kernel; unit coverage is T=12 at n_kv0=0/4 only).
- The stored CPU oracle fixture predated intervening arithmetic changes when this change was
  measured; the final gate regenerates the oracle per run and passes at 2400 and auto (see
  `docs/kld-eval.md`).
