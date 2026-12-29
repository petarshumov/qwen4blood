# GDN decode and projection optimization

Verified on the GPU host (2026-12-28): Ryzen 7 7800X3D 8C/16T AVX-512, 32 GB DDR5, GTX 1080 8 GB
sm_61, CUDA 12.4, driver 580; reference llama-server stopped, GPU runs serialized with
`flock /tmp/qwen4blood-gpu.lock`. Other jobs shared the host (load average 4-8, GPU lock queue up
to ~15 jobs), so in-engine timings are interleaved A/B runs of a base binary and the new binary
inside one lock window.

## 1. Baseline breakdown (before this change)

Workload: `gen --prompt "The capital of France is" -n 16 --greedy --stats --no-lookup`
(15 decode forwards = 450 `gdn_layer` calls, 1 batched prefill of 5 tokens). `auto` and `--gpu-mb
2400` run the same GDN decode tail (all 30 recurrent layers are GPU-resident in both), so the GDN
numbers below are identical at both budgets.

### In-engine shim timers (instrumented build, `Q4B_GDN_PROF=1`)

Per `gdn_layer` call (us), 450 calls, averaged:

| piece | us/layer |
|---|---:|
| `qk_h_gdn_tail_prep` host wall (pack act, 2.2 KB H2D, 2 launches) | 6.7 |
| host gap between prep and finish (CPU `ssm_beta_alpha` matvec + Blood code) | 31.3 |
| `qk_h_gdn_tail_finish` wall (drains prep, runs step+gate+`ssm_out`, D2H, sync) | 158.9 |
| **tail total** | **196.9** |

cudaEvent deltas inside finish (us/call, include the launch gap): step 31.2, gate+pack 16.2,
`ssm_out` gemv 47.7, D2H+sync 7.2; the remaining ~56 is the drain of the prep chain (the
`attn_qkv_gate` Q5_K gemv + `k_gdn_prep` still running when finish is entered). The host gap is
hidden under the async qkv gemv (31.3 us < ~80 us prep window), so the layer is GPU-bound.

### Isolated numbers (`cuda/bench_gdn` on the same tree, hot clocks)

| item | us/call | GB/s |
|---|---:|---:|
| `attn_qkv_gate` dp4a gemv Q5_K 12288x2048 (17.3 MB) | 75.7 | 228.6 |
| `ssm_out` dp4a gemv Q8_0 2048x4096 (8.9 MB) | 40.6 | 219.2 |
| `k_gdn_prep` (64 blocks) | 3.66 | |
| `k_gdn_step` d=128 nvh=32 (32 blocks x 256 threads) | 14.5 (20.5 cold, 30 rotating states) | |
| `k_gdn_gate_pack` (16 blocks x 256 threads) | 6.3 | |
| tail shim prep+finish (no host beta) | 172.6 | |
| pure uint4 read kernel over 17.3 MB (2x, 243 GB/s) | 71.2 | 243 |
| device-to-device copy | | 236 (r+w) |

Reading: per layer ~172 us hot / ~190-197 us in-engine, of which the two GDN gemvs are 116 us
(67 %), the state kernel 15-31 us (9-16 %), prep+gate 10-22 us (5-11 %), and launch/copy/sync
overhead ~15-28 us (8-16 %). Both gemvs are already at 90-94 % of the card's measured read ceiling
(243 GB/s), so GDN decode is close to its bandwidth floor: 17.3 + 8.9 MB per layer x 30 layers =
771 MB/token of GDN projection weights = 3.2 ms/token at the ceiling; plus 120 MB/token state
read+write (0.5 ms) gives a ~3.7 ms/token floor vs the measured 5.7-5.9 ms/token. The in-engine
kernels run 10-60 % slower than the hot-clock microbenchmarks because decode leaves the GPU idle
~75 % of the time (clocks drop between bursts).

### Prefill GDN (native build, auto)

p64 prefill 760 ms, p256 2712 ms (baseline binary, same lock window). GDN is ~4.1 ms/token at p64 and
3.3 ms/token at p256 (profile v5): `attn_qkv_gate` dp4a batch 2.0 ms/token, CPU
`ssm_beta_alpha` (quantized `matvec_act` with per-token parallel dispatch, 256 tokens x 30 layers)
~0.8-1 ms/token at p256, CPU conv/l2norm 0.3, `gdn_batch` GPU 0.5, gate+`ssm_out` 0.5.

## 2. Changes

### Device kernels (`cuda/qphase2.cu`, prototypes/docs in `cuda/qkernels.h`)

- `k_gdn_prep_beta` / `qk_gdn_prep_beta`: `k_gdn_prep` plus the `ssm_beta_alpha` projection for
  the same block row (`row < 2*n_v_heads`, which equals the 64 prep rows when
  `n_v_heads == 2*n_k_heads`). The weight tensor is Q8_0 (64 x 2048, 139,264 B; verified in
  `docs/tensor-manifest.md`), so warp 0 reuses the dp4a dot (`dq_q80_block` arithmetic, per-lane
  int32 sums then `__shfl_down` reduce) over the *same* packed activation blocks the qkv gemv used;
  the result is bitwise equal to `qk_gemv_q8(8, w_beta, 2048, 64, act)` by construction and lane 0
  applies `sigmoid(dot)` (beta) or `softplus(dot + dt[h]) * av[h]` (g). The activation block for
  `cur` is already produced by the prep host step, so the projection costs no extra H2D, no extra
  pack and no extra launch.
- `k_gdn_step_gate` / `qk_gdn_step_gate`: one kernel (16 blocks x 512 threads, two v-heads per
  block, 256 threads each) for the recurrence, the rmsnorm+gamma+sigmoid(z) gate and the
  `qk_act_block` packing. Bitwise identical outputs to `qk_gdn_step` + `qk_gdn_gate_pack` (the
  per-row recurrence arithmetic is unchanged; the gate keeps the same 4-accumulator f64 rmsnorm
  and the same `gdn_exp_poly`; only the amax/maxv search moved from a thread-0 serial loop to a
  warp max + `__ballot_sync` first-match, which is order-independent / first-index identical;
  verified 0 byte diffs in a scratch test and 3.2e-7 vs the f64 reference in `test_phase2`).
  It removes one kernel launch per layer and keeps `gdn_out` in shared memory.
- `k_gdn_beta_batch` / `qk_gdn_beta_batch` + `k_gdn_pack_act_many`: batched beta/g for prefill
  (`nt` tokens, one warp per (token, row) over device-packed activation blocks; same dp4a math as
  the decode kernel).

### Shim (`cuda/qshim2.c`)

- `qk_h_gdn_tail_run`: single-call decode tail: one pinned buffer holds the packed activation;
  one H2D, then `qk_gemv_q8(qkv)` -> `qk_gdn_prep_beta` -> `qk_gdn_step_gate` ->
  `qk_gemv_q8(ssm_out)` -> pinned D2H -> one stream sync. Host no longer runs the
  `ssm_beta_alpha` matvec, the Blood-side beta/g loops or the second shim call; the whole layer
  step is one host round trip. `dt`/`av` are cached per slot as device copies (32 floats each,
  keyed by host pointer); the beta weight buffer is the engine-uploaded device handle.
  Error paths export state/history like `qk_h_gdn_tail_abort`.
- `qk_h_gdn_beta_batch`: prefill beta shim: copy `x` to pinned, H2D, `qk_gdn_pack_act_many`,
  `qk_gdn_beta_batch`, pinned D2H of g/beta, one sync.
- Slot plumbing factored into `gdn_slot_prep`, `gdn_slot_dtav`, `gdn_run_abort`; `qk_h_gdn_reset_all`
  frees the new dt/av device copies. `qk_h_gdn_tail_finish` (the legacy two-phase path, now only a
  fallback/test entry) calls `qk_gdn_step_gate` instead of step+gate_pack.

### Blood (`engine/cuda.blood`, `engine/model.blood`)

- `gpu_enable`: uploads `blk.{il}.ssm_beta_alpha.weight` for the 30 recurrent layers (Q8_0,
  139,264 B each, 4.18 MB total) into `gpu.ptrs` **without** adding to `gpu.used`, so the dense
  budget arithmetic, `gpu_bytes` stats, expert-layer counts and the budget tests are unchanged
  (the uploads are fixed-size and covered by the 1280 MiB auto headroom, like the GDN tail state).
- `gdn_layer`: when qkv/ssm_out/beta are uploaded and shapes match, calls the single
  `gpu_gdn_tail_run` (device beta + fused step/gate). Fallback is the previous host chain.
- `gdn_layer_batch`: for `nt >= 32` (p64/p256 and longer) and GPU on, beta/g come from
  `gpu_gdn_beta_batch`; smaller batches (the 5-token prompt and short prefills) stay on the CPU
  beta path so the 5-token greedy trajectory is bit-identical to the baseline. `ba_all` is skipped when
  the GPU beta path is taken; the MTP checkpoints still get `beta`/`g` values.

## 3. Results (interleaved base vs new in one lock window)

### In-engine GDN tail (instrumented build, `Q4B_GDN_PROF=1`, native, auto)

New per-layer breakdown (us/call, 450 calls): total wall **177.5** (base 196.9): qkv gemv 80.7,
prep+beta 9.0, step+gate+pack 21.6 (base step 31.2 + gate 16.2), `ssm_out` gemv 47.5, D2H 7.1,
host/launch/sync remainder 11.6. GDN decode share: **5.91 -> 5.33 ms/token (-0.58 ms/token,
-9.8 %)**. Prefill `qk_h_gdn_beta_batch` shim wall: 74.3 us/layer x 30 = 2.2 ms per prefill at
p256 (the CPU beta it replaces costs ~200 ms at p256; see the p256 delta below).

### Interleaved A/B (base binary vs new binary, same lock window)

gen16 "The capital of France is", 15 decode forwards (ms for 15 tokens = decode_ms):

| cell | base runs | new runs | delta |
|---|---|---:|---|
| default auto (window 1) | 447.8, 450.0, 457.6 | 438.8, 438.3, 438.5 | median **-11.4 ms** (-0.76 ms/tok) |
| default auto (window 2, peak contention) | 523.8, 536.6, 419.2 | 515.7, 521.7, 426.6 | -11.5, -14.9, +7.4 (noisy) |
| native auto | 418.2, 404.8, 408.3 | 408.5, 402.4, 410.5 | mean **-3.3 ms** (-0.22 ms/tok) |
| native 2400 | 443.8, 445.6 | 444.9, 440.9 | mean -1.8 ms (-0.12 ms/tok) |

prefill (native, auto):

| prompt | base runs (ms) | new runs (ms) | delta |
|---|---:|---:|---:|
| p5 ("The capital of France is", -n 16) | 115.2, 112.6, 112.6 | 106.1, 108.0, 109.1 | mean **-5.7 ms (-5.0 %)** |
| p5 (-n 1) | 110.4, 111.4 | 106.7, 109.4 | mean -2.9 ms (-2.6 %) |
| p64 | 759.9, 749.6 | 711.1, 701.6 | mean **-48.4 ms (-6.4 %)** |
| p256 | 2721.2, 2676.2 | 2549.2, 2478.8 | mean **-184.7 ms (-6.8 %)** |

Decode delta summary: between -0.1 and -0.76 ms/token depending on window (the in-engine shim
timer, which is immune to CPU contention, says -0.58 ms/token). The -1 to -2 ms/token target was
not reached: the GDN tail is at 5.3 ms/token against a ~3.7 ms/token bandwidth floor (section 1),
and the fused kernels removed the launch/sync/host debt (~19 us/layer) rather than bytes moved.
p64/p256 prefill gain comes from removing the CPU `ssm_beta_alpha` matvec; p5 keeps the CPU beta
by design (see section 4) and its smaller gain is mostly noise plus the decode tail.


## 4. Verification

- CUDA (`sh cuda/build.sh`): `test_kernels` failures=0; `test_phase2` **55 checks, 0
  failures** (was 53; new: `gdn tail run (fused beta+prep+step+gate+ssm_out, 2 steps)` max_rel
  2.47e-7 over out/hist/state, `gdn beta batch (device == ref)` max_rel 2.09e-7 at nt=3; the old
  `gdn tail shim (prep+step+gate+ssm_out, hist export)` check still passes 3.2e-7, confirming the
  fused `qk_gdn_step_gate` path in `qk_h_gdn_tail_finish` is bitwise-compatible with the separate
  kernels); `test_dp4a --no-bench` PASS.
- `blood test --release`: **70/70 passed**.
- Parity `--gpu-mb 0` (`tests/parity.py --gen "... --gpu-mb 0"`): tokenizer 58/58, greedy 16/16,
  RESULT: PASS.
- Greedy ids (unchanged): 5-token prompt `auto` (default + native) and `--gpu-mb 2400` =
  `[11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13]`
  (the sequential oracle 16/16); p64 `-n 8` = `[561, 6511, 314, 9338, 369, 11751, 13, 561]` and
  p256 `-n 4` = `[369, 11751, 13, 561]`, identical to the base binary.
- `--gpu-mb 0` CPU path untouched (no engine CPU-code changes).
- KLD gate (`logits --prompt-file tests/ref/kld_prompt.txt --force-ids`, 214-token prompt, 17
  positions, `tools/kld_eval.py`): the GPU beta projection is dp4a (per-32 sums) rather than the
  CPU quantized matvec, a small arithmetic perturbation. In the final tree the gate passes at both
  budgets: `gpu214[2400]` mean 0.0334 / pos0 0.391 / last 0.0006 and `gpu214[auto]` mean 0.0415 /
  pos0 0.510 / last 0.0005 (band: mean <= 0.15, last <= 0.10, pos0 <= 0.80). The incremental
  new-vs-base delta at a fixed budget measured mean 0.056 nats (auto) and 0.127 nats (2400), top1
  16/17 and 11/17; `--seq-prefill` is closer (mean 0.124 nats) because batched-prefill dp4a
  arithmetic is the dominant drift source. No correctness issue: state/history and `out` match the
  f64 reference to 2.5e-7 in `test_phase2`.

## 5. Unverified / limits

- Timings are from a shared host (load 4-8; other GPU jobs queued on the lock); in-engine A/B is
  interleaved but the spread on individual runs is +-10-20 ms for gen16 and +-30-60 ms for
  p64/p256; the native-auto decode cell was noisy (outliers discarded in the summary).
- Only `d_state == 128`, 4-tap conv (`ssm_d_conv == 4`), `n_v_heads even`, `n_v_heads == 2*n_k_heads` (64 prep
  rows == 2*n_v_heads), `k_qkv % 256 == 0`, Q8_0 `ssm_beta_alpha` + dp4a qkv/`ssm_out` take the
  fused decode tail; `Q4B_GPU_FP32=1` or any mismatch falls back to the old two-phase/host path
  (both still compiled and tested). Non-Q8_0 beta weights are not supported by the fused kernels
  (they are not uploaded; Blood checks `kind_ty == 8`).
- The GPU beta projection (`tail_run` decode for every token, `beta_batch` prefill for nt >= 32)
  is dp4a, not bit-identical to the CPU `matvec_act` quantized projection; the 5-token prompt and
  p64/p256 greedy ids are unchanged, but the 214-token force-ids logits shift by the KLD deltas
  listed in section 4. If a follow-up needs bit-exact decode beta it has to replicate
  `dot_q8_0_act` (usdot + bias + f32x8 lane order + `hsum_scale`) on device.
- The prefill beta threshold (`nt >= 32`) is a numeric-preservation choice: at nt=5 the GPU beta
  path flipped the 5-token near-tie (step 5 `9564` -> `17163`), so short batches keep the CPU
  beta; p5 prefill therefore keeps the ~4-5 ms CPU beta cost.
- `ssm_beta_alpha` uploads (4.18 MB) are not counted in `gpu.used` (budget byte totals, expert
  layer counts, `gpu_bytes` stats and `gpu_expert_tests` expectations are unchanged); they are
  covered by the 1280 MiB auto headroom. If `gpu_alloc` fails for one they are skipped and that
  layer falls back to the CPU beta.
- Not measured: `serve` HTTP path, MTP verify/rewind with the new batch beta (only `blood test`
  MTP tests), long-context prefills (>1024 chunked) KLD, `--gpu-mb 768/4096/6144` timings, the
  old two-phase `qk_h_gdn_tail_prep/finish` in-engine timing (only via `test_phase2`).
- Host `st.gdn_s` still goes stale during GPU decode, as before (device state authoritative).
- `qk_h_gdn_tail_run` holds no pending state; it cannot be interleaved with the two-phase
  `_prep/_finish` calls on the same slot (engine uses only the single-call path).
- Remaining decode headroom (see section 1): the two gemvs are at 90-94 % of the measured 243 GB/s
  read ceiling and the state kernel is 20 us cold; a direct-global Q5_K decode gemv (no shared
  staging) and a fully fused prep+step kernel with duplicated per-head history were evaluated on
  paper at ~0.1-0.2 ms/token each and left out as low value / high blast radius.
