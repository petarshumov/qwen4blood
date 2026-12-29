# HC mix kernels

Scope: the 81 HC-mix GEMMs per decode step (80 block mixes: `hc_{attn,ffn}_down_inject`
8192x260 Q8_0 + `hc_{attn,ffn}_up` 256x8192 Q6_K, plus `output_hc_down` 8192x256 Q8_0 and
`output_hc_up` 256x8192 Q8_0). Audit baseline (`docs/dispatch-audit.md`): 5.123 ms wall for
323 MB (63 GB/s wall vs 220 GB/s dp4a ceiling), 3.654 ms waste, largest single decode bucket.

## 1. Re-profile of HC call sites (auto, instrumented build)

Instrumented `qshim2.c` / `qshim_dp4a.c` in a scratch build, `gen --prompt
"The capital of France is" -n 16 --greedy --stats --no-lookup` under the GPU lock:

| quantity | value |
|---|---|
| gen ids | `[11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13]` |
| decode_ms / tok_per_s | 441.57 / 26.99 |
| `HC_PROF` layer mix (1200 calls over 16 tokens) | wall 59.74 us/mix |
| host breakdown (us/mix) | copyin 0.51, h2d call 1.63, down call 1.65, up call 1.41, d2h call 1.29, copyout 0.55, `cudaStreamSynchronize` 52.70 |
| GPU events (us/mix) | H2D ~6.5, down ~26.5, up ~23.8 (sum ~56.8, ~6.5 of it event/launch overhead) |
| head HC mix (16 calls) | wall 64.84 us |
| `hc_mix_batch` (batch path, 80 calls) | 220.74 us total |
| combine (CPU, profile v5) | 0.046 ms/token |

So the ~60 us/mix is ~50 us of GPU time (H2D 32 KB + down + up + 8 KB D2H) plus ~7 us of
host API/copy per call, consistent with the audit's 5.0 ms/token (80*59.7 + head 0.065 +
combine 0.046). Pure-load probes (rotating 8 weight buffers, cold L2):
down reads 2.26 MB in ~10-11 us incl launch, up 1.72 MB in ~8-9 us incl launch.
Kernel micro-benchmarks (best of 15, event timing, incl ~1.9 us launch/event):
old down 18.3-19.5 us (124 GB/s), old up 20.5-23.3 us (74-81 GB/s); new dp4a up
17.4-19.7 us before prefetch change (see below); stage-only probe of the old down staging
pattern 8.2 us vs compute-only probe 3.1 us (on a warm buffer).

## 2. Numerics of the 3-level activation path

The existing shim already had a simulated 3-level residual int8 activation scheme
(per-256 block: `d1 = amax/127`, residual -> `d2`, residual -> `d3`, reference python
simulation in `/tmp/hc_quant_sim.py`..`hc_sim7.py`). Simulation vs fp32 (layers 0/19/39 and
head): mixed max-abs <= ~1.1e-6, inject <= ~5.7e-6; 2-level per-256 is ~2e-4 and fails the
1e-4 head test, 2-level per-32 is ~4e-5 on layers but ~1.4e-4 on head, so the new kernels keep
all 3 levels. CUDA check of the new up kernel vs the old fp32-dequant path: layer L0
mixed 7.212e-6 / inject 5.722e-6, head mixed 3.695e-6.

## 3. Changes

- `cuda/hc_kernels_r7.cu` (new): `k_hc_up_r7<T_Q6_K|T_Q8_0>` decode HC-up kernel.
  - Keeps fp32 activation (`lo = silu(r[0:256]*inv_hc)` in shared) and the exact
    `q6k_comp` / `q80_comp4<1>` per-lane math and reduction order of the old
    `k_hc_up_mix`, so outputs are bit-identical (verified: KLD 0 vs baseline GPU logits).
  - Weights are staged from the original Q6_K (210 B rows) / Q8_0 (34 B blocks) layout;
    no weight repack and no extra VRAM.
  - 8 outputs per tile, 8 warps (1 output/warp), persistent CTAs (`grid = SMs * occupancy`,
    160 for Q6 with 32 regs and 120 for Q8 with 40 regs on the 20-SM GTX 1080), tiles handed
    out by a global atomic counter with a monotonically increasing host-side base (no
    per-call memset, base advanced by `ntiles + grid`).
  - Launcher `qk_hc_up_r7` keeps the old signature and returns -1 for unsupported shapes;
    shims call it first and fall back to the old `qk_hc_up_mix`.
- `cuda/qshim_dp4a.c` (`qk_h_hc_mix_q8`) and `cuda/qshim2.c` (`qk_h_hc_mix`): call
  `qk_hc_up_r7` then fall back to `qk_hc_up_mix`. Down path is unchanged mathematically.
- `cuda/qkernels.cu`: one-time `cudaFuncSetAttribute(k_hc_down,
  cudaFuncAttributePreferredSharedMemoryCarveout, 100)` before launching the old down kernel
  (41.6 KB shared per CTA; asking for the 96 KB shared carveout allows 2 CTAs/SM so the 33
  CTAs fit in one residency instead of 2 waves).
- `cuda/qkernels.h`, `cuda/build.sh`: prototype and build/link of `hc_kernels_r7.cu`.
- `engine/vendor/lib/libqkernels.a` rebuilt for sm_61.

The final kernel keeps fp32 activation (`slo` in shared) and the exact same per-lane dot
order as the old `k_hc_up_mix` (`q6k_comp` / `q80_comp4<1>` math), so it is expected to be
bit-identical to the old path. Verified on the final build: p5 greedy ids match the baseline
(16/16) and the 17-position p214 `--force-ids` GPU dump is bit-identical to the baseline GPU
dump (KLD 0.000000e+00, top1 17/17, max_abs 0).

Rejected intermediate: a 3-level residual int8 activation + `__dp4a` version of the up
kernel (HcActU padded layout, triple quantize) was tested first. Microbenchmark showed
17.4 us vs 21.2 us old up (Q6), 20.5 us vs 24.6 us (Q8) with cell errors ~7.2e-6 mixed /
~5.7e-6 inject and head 3.7e-6. In the engine it was 9.9 ms slower over 16 tokens on the
first A/B (432.9 vs 423.0 ms/16), flipped p5 greedy token 5 (9338 vs 9564), and its p214
force dump differed from the baseline GPU by mean KLD 0.0108 / top1 15/17. It was replaced by
the exact fp32-compute kernel above; numerical exactness and greedy ids took priority over
the larger microbench gain.

Recorded for future work (see Unverified/follow-ups): a down-side kernel with separate
pack + gemv measured pack 4.1-5.1 us + gemv 14.2-14.3 us (vs old down 18.2-19.5 us) in
synthetic benches and an in-place lane-major weight repack measured slower (repack 24.6 us
one-time; repacked gemv 16.4 us due to 32 dependency-chained groups at 13 warps/SM) and
needed batch/fallback reader updates, so it was not merged. An exact fp32 repacked path
was not shipped.

## 4. Results

3 interleaved pairs under the GPU lock, same prompt `The capital of France is`, 16 greedy
tokens, `--no-lookup --stats` (decode_ms is total for 16 tokens):

| pair | new decode_ms | baseline decode_ms | delta |
|---|---|---|---|
| 1 | 424.4905 | 428.3451 | -3.8546 |
| 2 | 416.1802 | 427.9258 | -11.7456 |
| 3 | 432.3627 | 439.2369 | -6.8742 |
| mean | 424.344 | 431.836 | -7.49 ms/16 |

- Mean decode improvement: **-7.49 ms / 16 tokens = -0.468 ms/token** (~1.7%).
- p5 greedy ids: identical in all 3 pairs and equal to the oracle
  `[11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13]`.
- prefill_ms ~148-152 ms both (unchanged).
- Estimated HC mix gain from the decode delta: 7.49 ms / 16 / 80 calls = ~5.85 us per mix,
  i.e. ~59.7 -> ~53.9 us/mix; estimated hc total ~4.4 ms/token from 5.04 ms. Target
  (-2..-3 ms/token, hc < 2.5 ms) was **not** reached.
- KLD / numerics: the new HC kernel build vs the previous build on the 214-token `--force-ids`
  dump: top1 17/17, mean KLD 0.000000e+00, max_abs 0 — the kernel is bit-identical. The final
  gate passes in the merged tree (`gpu214[2400]` 0.0334 / 0.391 / 0.0006, `gpu214[auto]` 0.0415 /
  0.510 / 0.0005; see `docs/kld-eval.md`).

## 5. Gates

- `blood test --release`: **70/70 passed, 0 failed**.
- `blood test "qwen4blood.hc fused gpu matches gemv path" --release`: PASS (final kernel).
- `blood test "qwen4blood.gpu expert slices match cpu rows" --release` and
  `"gpu_enable fills dense then expert layers per budget"`: PASS individually (the default
  parallel run showed only those two known VRAM-assert flakes; context notes parallel-run
  flakes, confirmed with single/cohort-0 runs).
- CUDA `test_dp4a`: PASS; `test_phase2`: 53 checks, failures=0; `test_kernels`: failures=0.
- parity `--gpu-mb 0`: 16/16 greedy ids match (`tools/bench.py --mode regress ... --budgets 0`);
  tokenizer parity 58/58 from the same gate.
- `blood check`: ok. `blood lint`: exit 0 (pre-existing tokenizer warnings only).
- KLD: new HC kernel GPU vs previous GPU bit-identical (above).

## 6. Unverified / follow-ups

- The target hc < 2.5 ms/token was not reached; remaining cost is the old
  `k_hc_down` (8192x260 Q8_0 fp32-dequant, ~2.26 MB cold per call) + `qk_hc_up_r7`
  (1.72 MB) + 32 KB H2D + 8 KB D2H + ~7 us host per mix.
- Carveout hint on `k_hc_down` (`PreferredSharedMemoryCarveout=100`) is in this change
  set; its individual contribution was not isolated (microbench bench_v8 never completed
  due to lock contention). Worth an isolated A/B or removal if it shows no benefit.
- The exact fp32 up kernel is bit-identical and ~6 us/mix faster, but it still uses shared
  weight staging + fp32-dequant compute; a shared-tile unpack (int8 weights + fp16/scale)
  or a batched down pack+gemv with split-K/occupancy fix is needed to approach the ~18 us
  memory floor for down+up.
- Profiling output after the change on the instrumented build was not rerun with
  the final kernel; hc_mm above is estimated from the decode A/B rather than measured by
  the profile-v5 buckets.
- The 3-level dp4a up path was rejected for greedy-token flips; if pursued later it needs
  a 4-level or finer residual to match bitwise greedy ids (or explicit tolerance gate).

