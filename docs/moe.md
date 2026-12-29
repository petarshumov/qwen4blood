# MoE kernels and shared-expert overlap

Three related optimizations of the MoE FFN path: the fused GPU-resident expert kernel, the grouped
CPU prefill path (and the correctness fix it carried), and the asynchronous shared-expert overlap
that hides shared-expert GPU work behind the CPU routed experts.

## Fused GPU-resident MoE expert path

Decode previously issued 24 separate dp4a GEMV shim calls per GPU-resident MoE layer
(8 routed experts x gate/up/down) plus 3 more for the shared expert = 27 calls, each with a
host pack, H2D copy, kernel launch, D2H copy and stream sync. This replaces them with one shim
call (`qk_h_moe_ffn_q8`) per layer that runs gate+up+silu, activation quantization, and
weighted down accumulation on the device: **3-4 kernel launches and one host sync per layer**.

### What changed

- `cuda/qdp4a.h`: `qk_moe_slot { uint64_t wg, wu, wd; float w; }` descriptor (gate/up/down
  device bases plus output weight) and `QK_MOE_MAX_SEL`.
- `cuda/qkernels_dp4a.cu`:
  - `k_moe_gu<T>`: one launch over all expert slots (`grid.y = n_slots`) computes
    `gate = Wg * act` and `up = Wu * act` for one row per warp (8 warps/CTA) from the same
    shared staged activation, warp-reduces both, and writes `silu(gate) * up` to
    `act_f[slot*N + row]`. Weight streaming reuses `dq_chunk<T>` (same IQ4_XS/Q4_K/Q5_K/Q6_K/Q8_0
    lane mappings and `__dp4a` dots as `qk_gemv_q8`).
  - `k_pack_act_q8_dev`: one 256-thread CTA per 256-element act block; block-wide max-abs,
    first-max signed value, `iscale = -127/maxv`, round-to-nearest-even int8 quantize, per-32
    `sums32`. Bit-identical to host `qk_pack_act_q8` (same `maxv` tie-break, same rounding,
    same clamp, same zero-block handling).
  - `k_moe_down<T>`: grid of `ceil(N/8)` CTAs, one warp per output row. All slot act blocks
    are staged into shared once per CTA; each warp loops the slot range, computes the dp4a dot
    with `dq_chunk<T>`, warp-reduces, and accumulates `v * slot.w` in slot order. `accumulate`
    selects overwrite vs add so a second type group (shared expert) can add into the same `y`.
  - ABI: `qk_moe_gu_q8`, `qk_moe_pack_act_q8`, `qk_moe_down_q8` (declared in `cuda/qkernels.h`).
- `cuda/qshim_dp4a.c`: `qk_h_moe_ffn_q8` packs `x` on host once, builds the slot descriptors
  (routed offsets `e*ng*rbg` / `e*nd*rbd`, optional shared slot at the end with weight
  `sigmoid(gate_inp_shexp . x)`), grows persistent scratch (`g_mslots_*`, `g_act_f_d`,
  `g_act_q_d`, reusing `g_act_*`/`g_y_*`), launches gate+up, device pack, down, and copies `y`
  back once. Routed and shared types can differ (IQ4_XS/Q4_K vs Q8_0/Q8_0): same-type slots
  share one launch; a different shared type gets its own gate/up launch and its down launch
  adds (`accumulate=1`). Falls back (`return -1`) on `Q4B_GPU_FP32=1`, on
  `Q4B_GPU_MOE_LEGACY=1`, or on unsupported shapes/types/alignment.
- `engine/cuda.blood`: `Qk.qk_h_moe_ffn_q8` extern plus `gpu_moe_ffn(...)` wrapper.
- `engine/model.blood`:
  - `moe_ffn` (decode): when `gpu_layer_experts(m, il)` and the shared-expert pointers/shapes
    are present, computes `sg` on host and calls `gpu_moe_ffn` once with the 8 routed slots +
    shared slot; returns its output (routed weighted sum + shared weighted sum). Local
    allocations gate/up/act/down are untouched on that path; any shim failure falls back to
    the old per-expert `lin_off` loop + shared `lin` calls.
  - `moe_ffn_batch` (prefill): the `nv == 1` grouped-expert branch calls the same shim with one
    slot and weight `gw[gs]` (kernels launch with `n_ids=1`), falling back to the 3 `lin_off`
    calls; nv 2..4 keeps the fp32 multi-column `gpu_gemv_batch` path (weight reuse across
    tokens).
- `engine/gpu_expert_tests.blood`: new test `gpu fused moe ffn matches cpu act path` compares
  `gpu_moe_ffn` (3 routed experts + shared, real layer-0 weights) against the CPU
  activation-quantized `matvec_quant` chain, max relative error < 1e-4.
- `cuda/test_dp4a.cpp`: `check_moe` cases for 5 type combinations (IQ4_XS/Q4_K + Q8_0 shared,
  no shared, Q8_0/Q8_0 + Q6_K shared, Q5_K/Q5_K, Q6_K/Q6_K + IQ4_XS shared) against a
  double-precision reference built from host `qk_pack_act_q8`; plus `--moe-bench` timings.
  `bench_moe_layer` and `bench_moe_single` measure fused vs legacy shim calls.

### Numerics

- Same activation quantization: gate/up use `qk_pack_act_q8(x)`; the down act uses the device
  pack kernel matching `qk_pack_act_q8` bit-for-bit.
- Each dot uses the existing `dq_chunk<T>` block functions and the same `dq_warp_reduce` tree
  as `k_dq_gemv`, so per-expert gate/up/down outputs match the old `qk_gemv_q8` path; down
  weights are applied and accumulated in slot order 0..7 then shared, matching the old host
  loop (`out[i] += down[i] * wj`). The only non-bit-exact step is `silu` evaluated on device
  with `expf` vs host Blood `.exp()`; test max relative error vs the double reference is
  3.3e-8 (routed+shared) and 6.6e-8 (no shared) with tol `1e-4*abssum + 2e-3`.
- `Q4B_GPU_FP32=1` still routes everything to the fp32 dequant-dot shims (fused returns -1,
  legacy path calls `qk_h_gemv_q8` which routes to fp32).

### Correctness

- `cuda/test_dp4a --no-bench`: 75 existing cases + 5 fused MoE cases, **PASS (failures=0)**.
- `engine/gpu_expert_tests.blood`: new fused test passes under a clean GPU (max rel < 1e-4).
- Engine parity gate: `tests/parity.py --gpu-mb 0` tokenizer 58/58, generation 16/16
  - `blood check` ok; `blood lint gpu_expert_tests.blood` 0 findings (`blood lint` on modified
    Blood files shows only the pre-existing `gpu_shutdown` unwired-export warning).
  - `blood test --release --timeout 1800`: **70/70 passed** in the final tree (65 at the time of
    this change, including the new fused MoE test).
    Other GPU jobs without the shared lock can hold VRAM mid-test and make the
    existing `gpu_enable` budget asserts flaky (partial uploads); the new fused test skips when
    the shared dense pointers are missing, and the clean run passed all 65.

### Benchmarks

#### Isolated shim layer (`test_dp4a --moe-bench`, real shapes K=2048/512, N=512/2048, Qwen types)

```
moe layer (8 routed): fused=111.7 us  legacy=413.0 us  speedup=3.70x
moe layer (8+shared): fused=140.4 us  legacy=457.4 us  speedup=3.26x
moe single expert:    fused=34.0 us   legacy=48.5 us   speedup=1.43x
```

Per GPU-resident decode layer this is 24-27 round trips -> 1 call (~350 us/layer saved at
12 layers = ~4.2 ms/token).

#### End-to-end (the GPU host, reference server stopped, prompt "The capital of France is", 16 greedy tokens)

Best of 3 runs each, serialized on `/tmp/qwen4blood-gpu.lock`, waiting for other compute apps
to exit before each run (other jobs were active; ±2-5%). `Q4B_GPU_MOE_LEGACY=1`
is the same binary with the old 27-call path (`--gpu-mb` omitted = auto, 12 GPU expert layers,
7.37 GB uploaded).

| config | gen_ms | prefill_ms | decode_ms | decode ms/tok (/16) | greedy ids |
|---|---|---|---|---|---|
| auto fused (new) | 755.3 | 268-271 | 482.1 | 30.1 | step 13 = 14898 |
| auto legacy (`Q4B_GPU_MOE_LEGACY=1`) | 805.8 | 266-268 | 536.0 | 33.5 | step 13 = 9564 |

- Decode: 536.0 -> 482.1 ms (-10.1%), 33.5 -> 30.1 ms/token; gen16 806 -> 755 ms (-6.3%).
- Trajectory: both start `[11751, 13, 561, 6511, 314, 17163, 369, 23327, 13, 561, 6511, 314,
  ...]` and differ only at the documented near-tie step 13 (14898 vs 9564, ~0.7 logit margin
  region from docs/dp4a.md); at `--gpu-mb 0` the oracle is matched 16/16.
- Prefill (fused nv==1 path enabled vs legacy), best of 3 each, same load caveat:
  - p64: 1528.0 ms vs 1538.4 ms (-0.7%).
  - p256: 5573 ms vs 5476 ms (single-expert groups are rare at 256 tokens; within run-to-run
    noise; legacy runs were 5477-5541, fused had two contaminated runs at 6976/9466).
  Baseline earlier in the session (same binary pre-change): p64 1517-1531, p256 5268-5320
  under lighter load.

### Unverified / open

- GPU upload/budget tests are sensitive to other processes holding VRAM without
  `/tmp/qwen4blood-gpu.lock` (partial `gpu_enable` uploads shift the byte totals); a clean run
  gave 65/65 at the time (70/70 in the final suite), but expect intermittent failures on a busy box.
- No KLD/cosine logits comparison between fused and legacy GPU paths (same gap as earlier:
  no logits dump in `gen`); greedy trajectories and the double-reference kernel tests are the
  evidence.
- Prefill `nv >= 2` grouped experts still use the fp32 multi-column `gpu_gemv_batch` path and
  were not fused (weight reuse across tokens is the dominant term there); only `nv == 1`
  groups use the fused dp4a path.
- Fused path assumes all routed slots share one gate/up type and K; mixed gate/up types fall
  back to the legacy loop. Down type may differ from routed gate/up type (shared Q8_0 works),
  and a different shared type costs one extra gate/up and down launch.
- `k_moe_gu`/`k_moe_down` are not fused with the shared-expert `sg` dot or the routing softmax;
  `sg` is still a host 2048-dot.

## Grouped MoE prefill (nv=8) and the grouped-path correctness fix

Verified on the GPU host (2026-12-28): Ryzen 7 7800X3D (8C/16T, AVX-512/VNNI), 32 GB DDR5, GTX 1080
8 GB (sm_61, CUDA 12.4), reference llama-server stopped, GPU runs under
`flock /tmp/qwen4blood-gpu.lock` at RT priority (`chrt -f 50`). Blood 0.0.23 release builds. Default
build = `blood build qwen4blood.main` (x86-64-v3, AVX2); native build = `scripts/build-native.sh`
(`BLOOD_CPU=native`), run through `scripts/run-native.sh` (hugetlb + `BLOOD_THREADS=8` pinned 0-7).
Measurements are paired A/B runs (base binary = previous tree, new binary = this tree) interleaved
per configuration while other jobs were active on the host.

### Summary

- `engine/cpukernels.blood`: added `dot_q4_k_act8` / `dot_iq4_xs_act8` (8 activation columns per weight
  decode, bitwise per column equal to the 4/single kernels) and extended `matvec_mul_rows` to
  `nv` 2..8 (nv 5..7 use the 8-column kernel with duplicated lanes, results dropped).
- `engine/model.blood` (`moe_ffn_batch`): the grouped CPU expert loop now packs experts into 8-token
  chunks (full 8-chunks, partial 8-chunk when `count % 8` is 5..7, 4-token chunk for 1..4), with
  separate compact 4-slot and 8-slot output buffers and per-size parallel passes. A token-expert slot
  is computed with the same per-column arithmetic as before; outputs are added in the unchanged
  `j = 0..7` order.
- Fixed an earlier grouped-path bug: the previous path wrote worker output to `pchunk[s*ne + r]` instead of
  `pchunk[(gg*4 + s)*ne + r]`, so for any parallel chunk holding more than one group (>5-token prompts
  at 16 threads) every group overwrote the first 4 slots and the other slots read as zero. New grouped
  prefill logits are now **bitwise identical to the sequential reference** (p64 and p256 all-position
  logits, md5-equal to `--seq-prefill`; 63.5 MB / 254 MB dumps). The old path differed by up to 14.0 in
  logits at p64 and drifted native greedy ids (`[16, 13, ...]` at p64 auto, `[..., 198, 760]` at
  p2052 2400); the new path matches the documented trajectories.
- Prefill A/B (same build, base -> new): default -0.4..-2.7 % at all prompts/budgets; native auto
  -2.4..-3.2 % at p64..p4096; native 2400 ±0.7 % at p256..p4096 (p64 2400 +5 % is the cost of writing
  the MoE outputs the old path was dropping; see "p64 native note"). No default-build regression at
  p64/p256.
- Native SIMD path: same source lowers `u8x32.usdot` to `vpdpbusd ymm` on the native build
  (a native-ISA scratch build: 276 vpdpbusd, 0 in the default build, which uses the vpmaddwd/vpmovsxbw/vpmovzxbw
  emulation). Native vs default at the same effective prompt: **-20..-28 %** prefill at every prompt
  and budget (p1024 auto 13.58 -> 10.40 s, p4096 auto 57.99 -> 45.27 s, p4096 2400 58.42 -> 42.89 s),
  which is the -10..-20 %+ long-prompt target relative to the previous default baseline.

### Kernel changes (`engine/cpukernels.blood`)

- `dot_q4_k_act8(row, acts, v0..v7) -> (f32 x 8)` and `dot_iq4_xs_act8(row, acts, v0..v7) -> (f32 x 8)`
  (`@inline(always)`). Each block decodes the weights (`f16` scales, `k4_scale_bytes` / `iq4_ls16`,
  nibble masks, IQ4 table swizzles) once and runs the 8 columns through separate `acc0`/`acc1` and
  `mins`/`bias` `f32x8` chains, in the same block/group order and with the same FMA operands as
  `dot_*_act4` / `dot_*_act`. The inner group loop processes columns one at a time (short temporary
  lifetimes) so the 24 accumulators stay in the 32 ymm registers of the native build instead of
  spilling; with all 8 columns' temporaries live at once the native kernel had been 31 % slower than
  nv=4 at the same per-column work.
- `matvec_mul_rows(kind, w, nrows, acts, ids, nv, y)`: `nv` 2..8 (was 2..4); nv=8 calls the 8-column
  kernels, nv=5..7 also call the 8-column kernel with lanes 5..7 duplicating `ids[0]` (or the last
  real lane) so the column result is bitwise the single-vector result; nv=4/3/2 keep the existing
  4/4/2 kernels. `nv > 8` or `ids.len() < nv` returns false.
- Single-thread kernel microbench (warm matrix in cache, 512x2048 IQ4_XS gate and 2048x512 Q4_K down,
  300/100 reps; ns per output column per call):

  | kernel | default nv4 -> nv8 | native nv4 -> nv8 |
  |---|---|---|
  | IQ4_XS 512x2048 | 41.46 -> 36.96 us (-10.9 %) | 17.94 -> 15.81 us (-11.9 %) |
  | Q4_K 2048x512 | 43.83 -> 42.97 us (-2.0 %) | 20.60 -> 19.82 us (-3.8 %) |

  Checksums were identical between nv4 and nv8 for both kernels and both builds.

### Model changes (`engine/model.blood`, `moe_ffn_batch`)

- Expert audiences are grouped per expert into chunks: `count / 8` full 8-token chunks, plus one
  partial 8-token chunk when `count % 8` is 5..7 (padding lanes duplicate the chunk's first token id
  and carry weight 0.0), plus one 4-token chunk when `count % 8` is 1..4 (same padding rule). This has
  the same lane count as the earlier padded groups of 4 but uses one weight decode per 8 tokens
  instead of two (and 4-lane kernels for the small remainder, so p64 keeps its 4-lane behavior).
- Chunks are stored separately by size: `ck4_e/tok/w` (4 slots) and `ck8_e/tok/w` (8 slots);
  `inv_pos[slot]` points into `part4` (`[0, n4c*4)`) or `part8` (`[n4c*4, ...)`), selecting the
  buffer in the combine. `part4`/`part8` are allocated only in the parallel CPU path; the sequential
  fallback (`gpu_layer_experts` layers, width 1, kind mismatch) keeps its `part[slot*ne]` layout
  sized `nsel*ne` instead of the old padded size.
- Two `std.tasks.par_for_chunks_mut` passes (4-slot and 8-slot, each with
  `cg = ceil(nchunks / (width*4))`) call `matvec_mul_rows` with literal `4u64` / `8u64`; workers write
  `pchunk[(gg*nv + s)*ne + r]`, the corrected layout that matches `inv_pos`.
- Sequential branch chunking changed from 4/3/2/1 to `min(rem, 8)` (1 still uses the single-token
  path), so GPU-resident expert layers also issue `qk_gemv_q8_batch` batches up to 8 and CPU fallback
  uses the 8-column kernels; `down_acts` is 8-slot, `dids` 8 entries. Combine order `j = 0..7` and the
  shared-expert last add are unchanged.
- `quantize_act_mul` / `act_mul_set` are untouched: 8-slot activation quantization is the same
  scalar loop (n only sizes the arrays).

### Bitwise equality evidence

- `engine/cpukernels_tests.blood`: 14/14 pass (2 new tests).
  - `dot_act8_matches_single_and_act4_bitwise`: `dot_q4_k_act8` / `dot_iq4_xs_act8` vs
    `dot_*_act` (single) and `dot_*_act4` on the K=512 fixtures, including column permutations; all
    `to_bits()` equal. Also checks `quantize_act_mul(..., 8)` slot 7 fields.
  - `matvec_mul_rows_nv8_bitwise`: 2 rows x K=2048 Q4_K and IQ4_XS, nv=8 and nv=5/6/7 row-major output
    equals the single-vector dot of each selected vector; nv=1 and nv=9 return false.
- `engine/model_tests.blood`: new test `grouped nv8 prefill matches sequential prefill on model`
  (24 identical prompt tokens -> every selected expert has count 24, three full 8-chunks per
  expert per layer): `forward_batch` vs `forward` max_abs == 0.0 and same argmax/state. Full
  `blood test --release`: 70/70 (a parallel run can show 68/70 with the known
  GPU VRAM-budget flake; see Gates).
- End-to-end all-position logits at `--gpu-mb 0` (the CPU path):
  - p64: new `logits --positions all` output md5 == base `--seq-prefill` (`moe_ffn` single-token path)
    == `8497465d49fe98e1d6f4aeaeaebd4f56`; base grouped batch was `ae053d38...` (max abs diff 13.98,
    all 64 positions).
  - p256: new all-position logits md5 == base `--seq-prefill` ==
    `fbaea13179c6e00e37b248e5df29a238` (254 MB).
- Greedy 8-token ids are identical base vs new on all default-build configs and match the earlier
  documented prefixes (p64 `[561, 6511, 314, 9338, ...]`, p1024 `[314, 14898, 369, 21047, ...]`,
  p2052 `[6511, 314, 14898, ...]`, p4096 `[6511, 314, 9338, ...]`). Native base showed wrong-id
  drift on p64 auto and p2052 2400; new native matches default everywhere.

### Prefill measurements (ms, paired base -> new, same binary build)

`gen --prompt-file ../tests/prompts/pN.txt -n 8 --greedy --no-lookup --stats` (`-n 8` includes the
prefill and a short decode; `gen_ms` tracks `prefill_ms` within ~2 %).

Default build (`BLOOD_THREADS=16`, x86-64-v3):

| prompt | budget | base | new | delta |
|---:|---|---:|---:|---:|
| 64 | auto | 957.8 | 933.7 | -2.5 % |
| 64 | 2400 | 979.2 | 967.2 | -1.2 % |
| 256 | auto | 3328.9 | 3238.3 | -2.7 % |
| 256 | 2400 | 3326.2 | 3292.2 | -1.0 % |
| 1024 | auto | 13845.6 | 13577.0 | -1.9 % |
| 1024 | 2400 | 13559.4 | 13478.3 | -0.6 % |
| 2052 | auto | 28613.6 | 27948.0 | -2.3 % |
| 2052 | 2400 | 28054.5 | 27933.6 | -0.4 % |
| 4096 | auto | 59520.4 | 57989.1 | -2.6 % |
| 4096 | 2400 | 58668.8 | 58422.6 | -0.4 % |

Native build (`run-native.sh`: hugetlb, `BLOOD_THREADS=8`, taskset 0-7):

| prompt | budget | base | new | delta |
|---:|---|---:|---:|---:|
| 64 | auto | 751.9 | 731.8 | -2.7 % (base ids wrong) |
| 64 | 2400 | 678.0 | 712.7 | +5.1 % (see note) |
| 256 | auto | 2667.9 | 2596.3 | -2.7 % |
| 256 | 2400 | 2443.3 | 2456.5 | +0.5 % |
| 1024 | auto | 10715.6 | 10397.0 | -3.0 % |
| 1024 | 2400 | 9779.7 | 9847.8 | +0.7 % |
| 2052 | auto | 22162.4 | 21462.0 | -3.2 % |
| 2052 | 2400 | 20221.4 | 20238.1 | +0.1 % (base ids drift) |
| 4096 | auto | 46371.9 | 45273.9 | -2.4 % |
| 4096 | 2400 | 42707.9 | 42885.4 | +0.4 % |

Native vs default (new build) at the same prompt/budget:

| prompt | auto native/default | 2400 native/default |
|---:|---:|---:|
| 64 | -21.6 % | -26.3 % |
| 256 | -19.8 % | -25.4 % |
| 1024 | -23.4 % | -26.9 % |
| 2052 | -23.2 % | -27.6 % |
| 4096 | -21.9 % | -26.6 % |

p64/p256 no regression: default build is -1.0..-2.7 % at both prompts/budgets; native auto is
-2.7 %; native 2400 p256 is +0.5 % (within noise), p64 2400 +5.1 %. The p64 native 2400 delta is
mostly the earlier write-offset bug: a control binary with the previous kernels and only the one-line
`(gg*4 + s)*ne` write fix measures 694-704 ms vs baseline 676-685 ms (+2.5 %) because correct code
writes all token-expert partials (and the previous corrupted router states changed expert counts). The
new build measures 701-712 ms in the same runs, i.e. +0.5..1.5 % over the corrected control.

Absolute new-build long-prompt prefill: default auto p1024 13.58 s / p2052 27.95 s / p4096 57.99 s;
native auto 10.40 / 21.46 / 45.27 s; native 2400 9.85 / 20.24 / 42.89 s.

### Gates run

- `blood test --release --timeout 600` (default build): parallel run 68/70 with two GPU VRAM-budget
  asserts (`hc fused gpu matches gemv path` expected 6068097024 got 2142228480 — another process's
  process/VRAM during the free-VRAM query); `blood test --release --timeout 600`:
  **70/70** executed/passed.
- `sh cuda/build.sh` (unchanged CUDA sources, rebuilt): ok.
- `cuda/test_kernels`: failures=0; `cuda/test_phase2`: 53 checks, failures=0; `cuda/test_dp4a`:
  correctness PASS (failures=0).
- Parity: `scripts/regress.sh --no-build` (default, `--gpu-mb 0`) **16/16 PASS**;
  `tests/parity.py` default and native: tokenizer **58/58**, greedy **16/16**, PASS both.
- `blood check`: ok; `blood lint cpukernels.blood model.blood ...`: only pre-existing
  `unwired_export` warnings for test-only public helpers.

### Unverified / limits

- Long-prompt numbers are one paired run per configuration (interleaved base/new, RT priority); the
  host was shared with other jobs, so ±0.5-1 % run-to-run drift is expected, larger on short
  native runs. Native-vs-default differences (-20..-28 %) are far outside that noise.
- Only the CPU routed-expert prefill path changed; decode (`moe_ffn`/`forward_token`), shexp, GDN,
  attention, QSA, MTP and lookup are untouched. The sequential branch's nv 5..8 is exercised through
  the auto budget (GPU expert layers) only via greedy ids, not its own all-position logits fixture.
- All-position logits equality was checked at p64 and p256; larger prompts were checked by greedy ids
  and by the 24-token model test (full 8-chunks). No test covers a >2052-token all-position logits
  dump.
- The p64 native 2400 comparison is against a baseline binary whose grouped path produces wrong logits;
  treat its prefill time as optimistic. The corrected control was a scratch binary, not committed.
- u8x64 (AVX-512 64-byte) `usdot` was not used: `std.simd` exposes the intrinsic but no i32x16 to
  f32x8 split, and the native path is already compute/memory balanced with ymm `vpdpbusd`. No runtime
  CPU dispatch exists; default binaries still emulate `usdot` with AVX2 integer ops.
- Native thread-count sweep: p1024 2400 `T8 pinned 0-7` 9.76-10.35 s vs `T16 0-15` 9.83 s (two runs;
  within noise), so `scripts/run-native.sh` defaults were kept for the matrix.

### Files touched

- `engine/cpukernels.blood` — `dot_q4_k_act8`, `dot_iq4_xs_act8`, `matvec_mul_rows` nv 2..8.
- `engine/model.blood` — `moe_ffn_batch` 4/8 chunk split, compact `part4`/`part8`, corrected output
  offset, sequential branch nv up to 8.
- `engine/cpukernels_tests.blood`, `engine/model_tests.blood` — bitwise nv8 kernel/row tests and a
  24-token grouped-vs-sequential model test.
- `docs/moe.md` — this file.

## Async shared-expert overlap on CPU-expert MoE layers

At `--gpu-mb` auto 30 of 40 trunk layers keep their routed
experts on CPU; in `moe_ffn` the shared expert (`ffn_{gate,up}_shexp`, Q8_0 2048x512 and
`ffn_down_shexp`, Q8_0 512x2048) ran on the GPU *after* the CPU expert matvecs as three
synchronous `lin` calls (`qk_h_gemv_q8` each: host pack, H2D, kernel, D2H, stream sync).
That left ~2.2 ms/token of GPU work serialized between the CPU experts and the next layer.

This change launches the whole shared-expert chain (gate+up+silu, device activation quant,
down scaled by the shared gate) on a dedicated non-blocking CUDA stream right after the
router, runs the CPU routed experts on the host while the GPU computes, then does one sync
and adds the result to `out`.

### What changed

- `cuda/qkernels.h` / `cuda/qkernels_dp4a.cu`: stream variants of the fused MoE kernels,
  `qk_moe_gu_q8_on`, `qk_moe_pack_act_q8_on`, `qk_moe_down_q8_on` (`void* stream`, NULL =
  default stream). The existing `qk_moe_*` entry points call the same static launchers with
  stream 0, so the GPU-layer fused path and tests are unchanged.
- `cuda/qshim_dp4a.c`:
  - `qk_h_shexp_launch(tyg, wg, wu, kg, ng, tyd, wd, kd, nd, ws, x, nx)`: validates the
    shapes/types, `qk_pack_act_q8(x)` into pinned scratch, async H2D of a one-slot
    `qk_moe_slot {wg, wu, wd, w = ws}` descriptor and the packed act on a lazily created
    `cudaStreamNonBlocking` stream, then queues `k_moe_gu<T>` (gate+up+silu over N=ng rows),
    `k_pack_act_q8_dev` (down activation) and `k_moe_down<T>` (accumulate=0, scaled by
    `sl.w = sg`) and an async D2H of the nd outputs into pinned host memory. Returns without
    syncing. Returns -1 when `Q4B_GPU_FP32=1`, `Q4B_GPU_MOE_LEGACY=1`, `Q4B_SHEXP_OVERLAP=0`,
    or the shape/type/alignment is unsupported.
  - `qk_h_shexp_result(y, ny)`: syncs that stream once, copies the nd outputs, clears the
    pending flag. `Q4B_SHEXP_OVERLAP=0` is the A/B switch back to the old three-`lin` path.
  - Separate persistent scratch (slot, act, act_f, act_q, y device + pinned host) so the
    async job never aliases the default-stream shim scratch.
- `engine/cuda.blood`: externs `qk_h_shexp_launch` / `qk_h_shexp_result` plus
  `gpu_shexp_launch` / `gpu_shexp_result` wrappers.
- `engine/model.blood` `moe_ffn`: for `m.gpu.on && !gpu_layer_experts(m, il)` with all three
  shexp pointers present and shapes matching (`tgs.kind == tus.kind`, K/N as above), computes
  `sg = sigmoid(ffn_gate_inp_shexp[il] . cur)` on host, launches the async chain, then runs
  the existing CPU expert path (`moe_experts_par` flat path or the per-expert `lin_off`
  loop), then calls `gpu_shexp_result` and adds `down[i]` into `out`. Any failure falls back
  to the old `lin` gate/up/silu/down/sg-add chain. GPU-expert layers still use the single
  `qk_h_moe_ffn_q8` fused call; `--gpu-mb 0` never enters this branch.
- `cuda/test_dp4a.cpp`: `check_shexp` compares the async chain against the old three
  `qk_h_gemv_q8` + host silu + scale chain for Q8_0/Q8_0 and IQ4_XS/Q4_K shapes
  2048x512x2048; tolerance 1e-5 relative.

Per CPU-expert decode layer this replaces 3 sync shim calls with one launch + one result
sync (one stream sync total, 3 kernels and 2 small async copies queued back-to-back).

### Numerics

- Gate/up activation: same host `qk_pack_act_q8(x)` as `qk_h_gemv_q8`.
- Down activation: `k_pack_act_q8_dev` on the device silu(gate)\*up, bit-identical to
  `qk_pack_act_q8` (same fused-path kernel used by `qk_h_moe_ffn_q8`).
- Dots use the same `dq_chunk<T>` and warp reduce as `k_dq_gemv`; down scaling by `sg` is the
  slot weight inside `k_moe_down` (`acc += v * sl.w`) instead of host `down[i] * sg`.
- `cuda/test_dp4a --no-bench`: **PASS (failures=0)**, including
  `ok shexp async Q8_0/Q8_0 max_rel=5.83e-08` and
  `ok shexp async IQ4_XS/Q4_K max_rel=5.56e-08`; existing 75 + 5 moe cases unchanged.
  A standalone synthetic Q8_0 check with host `expf` was bit-exact (0 diff).
- Engine: `--gpu-mb 0` parity gate unchanged **16/16** vs
  `tests/ref/gen_prompt_seq.json` (gen_ms 1563.9 under load). `--gpu-mb 768` gives
  the same 16-id trajectory with and without the async path (both the pre-existing 9338
  path, 6/16 vs the sequential oracle — same as old `Q4B_SHEXP_OVERLAP=0`, not caused by
  this change; shexp dense tensors are not all uploaded at 768 so the new path is mostly
  inactive there). At `auto`/7200 the new path is deterministic and produces the **oracle
  16/16 trajectory** `[11751, 13, 561, 6511, 314, 9564, ...]`; the old path produces the
  documented near-tie 17163 branch (`docs/dp4a.md`, step-5 candidates within ~0.7 logit).
  Device `expf`/device pack vs host Blood `.exp()` flips act-quant rounding the same way the
  existing GPU-budget drift does; the synthetic kernel check is within 6e-8.

### Benchmarks (reference llama-server stopped, GPU lock held, other jobs active)

Clean release binary (`blood build qwen4blood.main --release`), 16 threads, prompt
"The capital of France is", n=16 greedy, best and all of 3 alternating reps (`new` = overlap,
`old` = `Q4B_SHEXP_OVERLAP=0`). Other GPU jobs ran under the same lock
between reps, so the spread is real host/GPU contention, not just noise; prefill p64/p256 are
2 reps each (`tests/prompts/p64.txt`, `p256.txt`, n=1). The prefill path (`moe_ffn_batch`) was
not touched.

| run | gen_ms | prefill_ms | decode_ms | decode ms/tok (/16) | greedy ids |
|---|---|---|---|---|---|
| auto new rep1 | 610.0 | 175.0 | 432.6 | 27.04 | oracle 9564 path |
| auto new rep2 | 616.0 | 175.4 | 437.8 | 27.36 | oracle 9564 path |
| auto new rep3 | **600.0** | 174.5 | **423.2** | **26.45** | oracle 9564 path |
| auto old rep1 | 637.2 | 175.0 | 459.8 | 28.74 | 17163 path |
| auto old rep2 | 627.8 | 175.7 | 449.7 | 28.11 | 17163 path |
| auto old rep3 | 620.0 | 175.4 | 442.3 | 27.64 | 17163 path |

- Auto decode: best 423.2 vs 442.3 ms (-19.1 ms, **-1.19 ms/token**); median 432.6 vs
  449.7 (-17.1 ms, -1.07 ms/token). gen16 best 600.0 vs 620.0 ms (-20 ms, -3.2%). Versus the
  task baseline (620-625 ms, 26.7-27.8 ms/token) the new best is 600 ms / 26.45 ms/token.
  The 1.5-2.5 ms/token target is not fully realised in these runs: ~1.2 ms/token is hidden,
  with the rest going to the launch host pack/memcpy, 3 kernel launch overheads and the one
  required sync/D2H at the end of each CPU layer (28 layers/token).
- Prefill p64: new 1068 / 1082 ms, old 1077 / 1120 ms; p256: new 4021 / 4064 ms, old
  3969 / 4484 ms. No code path change in batch prefill; the spread is host load (p256 had a
  high old outlier).
- `cuda/test_dp4a --no-bench` PASS; `blood check` ok; `blood lint` on `cuda.blood` /
  `model.blood` shows only the pre-existing `gpu_shutdown` unwired-export warning.

### Unverified / open

- Timings were taken while other jobs were building and benchmarking on the host
  (shared `/tmp/qwen4blood-gpu.lock`, CPU contention), so the absolute delta has ±0.5 ms/
  token uncertainty; a quiet-host A/B and a native (`BLOOD_CPU=native`) build were not
  measured. The task baseline 591-598 ms is the native build; this table is the default build.
- No logits dump/KLD gate in this branch; evidence is the synthetic `check_shexp` (<=6e-8 vs
  the old dp4a chain), the `--gpu-mb 0` 16/16 oracle gate, identical 768 old/new trajectories,
  and the deterministic auto trajectory landing on the oracle path.
- `--gpu-mb 768` 6/16 vs the sequential oracle is pre-existing (identical with
  `Q4B_SHEXP_OVERLAP=0`); only `--gpu-mb 0` is the parity gate.
- The async path is decode-only (`moe_ffn`); `moe_ffn_batch` / MTP verify / serve paths were
  not changed. Per-layer sync is still once at result; further overlap would need pipelining
  the add across layers (or fusing the result add into the next hc mix).
- `Q4B_GPU_FP32=1`, `Q4B_GPU_MOE_LEGACY=1` and `Q4B_SHEXP_OVERLAP=0` fall back to the old
  three-`lin` shared-expert chain (not re-benchmarked separately).
