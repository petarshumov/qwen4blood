# dp4a activation-quantized GEMV (Pascal / sm_61)

`cuda/qkernels_dp4a.cu` + `cuda/qshim_dp4a.c` + `cuda/qdp4a.h` implement the
mmvq-style int8 path from the catalog in `docs/pascal-gtx1080-research.md` for Q8_0, Q4_K, Q5_K, Q6_K,
IQ4_XS. Wired into the engine through `engine/cuda.blood` and `engine/model.blood`; the old
fp32 dequant-dot path stays selectable with `Q4B_GPU_FP32=1`.

## What runs where

- Blood calls `gpu_gemv_q8` / `gpu_gemv_q8_batch` (new `qk_h_gemv_q8` / `qk_h_gemv_q8_batch`
  shims) from `lin`, `lin_off`, `lin_batch`, and `moe_group_matvec` (GPU expert slices).
- `qk_h_gemv_q8` packs the fp32 x on the host with `qk_pack_act_q8` (SSE2: max-abs scan,
  `_mm_cvtps_epi32` round-to-nearest-even, saturating packs, per-32 sums), copies the small
  packed act into persistent pinned/device scratch, launches `qk_gemv_q8` async on the default
  stream, copies y back into pinned and syncs once.
- `qk_h_gemv_q8_batch` packs all vectors, does one H2D, launches the single-vector kernel per
  vector (weights are re-read per vector; no multi-column weight reuse), one D2H.
- Fallbacks (handled inside the shim, no Blood-side branching): set `Q4B_GPU_FP32=1` to route
  both shims to the old fp32 `qk_h_gemv` / `qk_h_gemv_batch`; also types outside the five
  quant types (F32 router, BF16 indexer/PLE etc.), `K % 256 != 0`, or packed act > 32 KiB
  delegate to the fp32 path.

## Activation format (`qdp4a.h`)

```c
typedef struct { float d; int16_t sums32[8]; int8_t qs[256]; } qk_act_block;  // 276 B
```

- Per 256 elements: `d` = 1/iscale with `iscale = -127/maxv` (maxv = first element with
  maximum |x|), `qs[j] = clamp(rint(iscale*x[j]), max 127)` (round ties even), `sums32[g]` =
  integer sum of `qs` over each 32-element group (for Q4_K/Q5_K min correction). This mirrors
  `cpukernels.quantize_act` / `quantize_act_mul` exactly except that the CPU's IQ4 `qs_iq`
  reorder is unnecessary: the GPU IQ4_XS lane mapping reads the plain-order `qs`.
- 276 = 4 + 16 + 256 bytes; every 4-byte word of a block is 4-aligned (qs at +20), so the
  block array copies as uint32/uint4 into shared memory.
- All blocks of a K-vector are staged into dynamic shared memory per CTA (`nb * 276` bytes:
  2.2 KiB at K=2048, 8.8 KiB at K=8192); the weight rows stay in global memory.

## Kernels (`qkernels_dp4a.cu`)

Three ABI functions: `qk_gemv_q8(ggml_type, w_dev, K, N, act_dev, nact, y_dev, ny)`,
`qk_pack_act_q8(x, K, out)`, plus `qk_h_gemv_q8`/`qk_h_gemv_q8_batch` in `qshim_dp4a.c`.
All device math is fp32 scales × int32 `__dp4a` dots.

- `k_dq_gemv<T>`: 8 warps/CTA, one warp per row, 256 threads, 32 registers, 0 spills
  (ptxas, sm_61). Shared: weight stage per warp (up to 8×210 B for Q6_K) + staged act.
- `k_dq_gemv_split<T,NW>`: one CTA of NW warps per row, K split into NW contiguous block
  ranges, warp partials reduced in shared; used for small N (N <= 400) with
  `NW = min(8, nb/4)` (Q6_K: `min(4, nb/8)` to keep 8-block staging). 32 registers, 0 spills.
- Weight staging uses wide coalesced loads: `LDG.128` (uint4) for 4-block groups of Q4_K/Q5_K
  (576/704 B), IQ4_XS (544 B), Q8_0 (4 K-blocks = 1088 B), and 8-block Q6_K (1680 B); Q6_K
  also has uint2 (4-block) and uint16 (1-block) stages because 210 B blocks are not 16-byte
  aligned. Tail blocks use a single-block stage.
- Lane mappings (all 8 elements/lane per 256-block, 2 dp4a per lane):
  - Q4_K/Q5_K: 4 bytes of `qs` per lane (`blk+16 (or 48) + 4*lane`), low nibble = elements
    `g*64 + r*4`, high nibble = `+32`; Q5_K adds the `qh` bit from `hw = blk+16+4*(lane&7)`
    shifted by `2*g`/`2*g+1`. Scales/mins unpacked from the 16-byte header loaded as one
    `uint4` shared load, using a branch-on-g hoisted pair extraction; min correction is
    applied by lane `lane&7 == 0` as `-wdm*m*s32[2g]` / `-wdm*m*s32[2g+1]`.
  - Q6_K: `qlw` at `blk+4*lane`, `qhw` at `blk+128+32*h+4*(t15&7)`; 6-bit values assembled per
    byte, then `(q + 0x60) ^ 0x80` per byte gives signed `q-32` directly (no bias term, no
    bsum16 needed); int8 sub-block scales × `wd * d`.
  - IQ4_XS: `qw` at `blk+8+4*lane`; 16-entry signed int8 table in shared memory, 8 byte
    lookups per lane, `ls-32` sub-block scale from `scales_h/l`, acts read in plain order
    (`ib*32 + 4r` and `+16`).
  - Q8_0: 8 q8_0 sub-blocks per K-block, 4 lanes/sub-block, two `uint32` (two uint16 shared
    loads each) weight words at `sub*34 + 2 + 8r`, scale `d_w * act.d` per 32 elements;
    signed `__dp4a` on the signed int8 weights removes the CPU path's biased-usdot `bsum32`
    bias term.
- int→float uses the Pascal magic-float form `__int_as_float(0x4B400000 + v) - 12582912.0f`
  (valid |v| < 4M; max dot here is 127*127*4 = 64516). An A/B build with `__int2float_rn`
  measured equal within noise on GP104 (as our earlier kernel microbench suggested, I2F is not
  quarter-rate on this die); the magic form is kept.
- Shared `stage` is written through uint4/uint2 and read through uint16/uint32/uint4 pointers
  in the same warp; no `__restrict__` aliasing hazards (stage helpers are separate inline
  functions; reads use plain pointer loads).

## Correctness

- `cuda/test_dp4a.cpp` (built by `cuda/build.sh`): 75 cases across the 5 types ×
  K in {256, 512, 2048, 4096, 8192} × N in {1, 2, 3, 5, 7, 17, 129, 260, 512, 2048, 8192}
  (covers split-K and non-split paths, tail staging), CPU double reference over the quantized
  activation: **PASS (failures=0), max_rel ~1e-10 … 2.4e-8**.
- `cuda/test_kernels` unchanged: 0 failures. `cuda/test_phase2`: 41 checks, 0 failures.
- `blood test --release`: 59/59 pass.
- `scripts/regress.sh` (gpu-mb 0 gate): **16/16 greedy ids match** (gen_ms 1798, matches the
  earlier 1777 ms baseline).
- GPU path `--gpu-mb 768`: 16/16 oracle ids (same as fp32 path).
- Note: `engine/gpu_expert_tests.blood`'s `slice_max_err` reference was changed from exact
  fp32 dequant·x to `matvec_quant` (CPU activation-quantized path). With activation
  quantization the GPU output no longer matches unquantized fp32 within 1e-4 relative (the
  CPU SIMD path would not either; measured ~1.1e-3); GPU vs CPU act-quantized now passes at
  the original 1e-4 tolerance.

## Kernel benchmark (reference llama-server stopped, GPU lock)

`./test_dp4a` in `cuda/`: event timing, best of 3 repetitions × per-shape iters (≥20),
GB/s = (weight bytes + act/x bytes + y bytes) / time, decimal GB. `fp32` = `qk_gemv`
(existing dequant-dot kernel); `q8` = `qk_gemv_q8`. Same binary, back-to-back.
Clock noise between runs is ±5-10% (card throttles); this table is one full run.

```
type    K      N      iters   fp32_us  fp32_GBs   q8_us   q8_GBs   speedup
Q8_0    2048   8192   28        107.23    166.6     76.58    233.2    1.40x
Q8_0    4096   2048   56         59.56    150.1     40.34    221.3    1.48x
Q8_0    8192   256    224        26.29     86.0     11.36    196.9    2.31x
Q8_0    8192   260    220        26.33     87.2     11.68    194.6    2.25x
Q8_0    2048   512    448         5.89    190.8      4.65    240.6    1.27x
Q8_0    512    2048   448         5.77    195.0      5.32    211.2    1.08x
Q8_0    256    8192   224        15.38    147.1     14.53    155.7    1.06x
Q8_0    2048   260    882         5.09    113.0      3.51    162.3    1.45x
Q4_K    2048   8192   52         54.62    173.5     44.76    211.6    1.22x
Q4_K    4096   2048   105        36.25    130.8     25.21    187.7    1.44x
Q4_K    8192   256    423        12.20     99.4      8.32    142.9    1.47x
Q4_K    8192   260    416        12.24    100.7      8.45    142.9    1.45x
Q4_K    2048   512    846         5.66    106.1      4.87    122.1    1.16x
Q4_K    512    2048   846         6.32     94.9      5.44    110.0    1.16x
Q4_K    256    8192   423        13.90     87.3     12.20     99.4    1.14x
Q4_K    2048   260    1663        4.58     67.4      3.66     82.7    1.25x
Q5_K    2048   8192   43         70.13    165.1     52.15    221.8    1.34x
Q5_K    4096   2048   86         40.58    142.7     29.74    194.3    1.36x
Q5_K    8192   256    346        13.33    110.7      9.21    157.7    1.45x
Q5_K    8192   260    341        13.38    112.0      9.36    157.6    1.43x
Q5_K    2048   512    692         6.93    105.6      5.22    138.9    1.33x
Q5_K    512    2048   692         6.98    104.8      5.89    123.9    1.18x
Q5_K    256    8192   346        15.77     93.6     13.25    111.3    1.19x
Q5_K    2048   260    1362        4.77     78.7      3.88     95.1    1.23x
Q6_K    2048   8192   36         71.34    193.5     63.14    218.5    1.13x
Q6_K    4096   2048   72         43.58    158.5     33.54    205.6    1.30x
Q6_K    8192   256    290        13.03    134.7      8.02    215.8    1.62x
Q6_K    8192   260    286        13.11    135.9      8.12    216.3    1.61x
Q6_K    2048   512    580         6.44    135.1      4.11    210.5    1.57x
Q6_K    512    2048   580         7.86    110.7      5.31    163.6    1.48x
Q6_K    256    8192   290        17.52    100.1     12.35    142.0    1.42x
Q6_K    2048   260    1142        4.69     95.2      3.06    143.6    1.53x
IQ4_XS  2048   8192   56         66.67    134.3     45.80    195.4    1.46x
IQ4_XS  4096   2048   112        43.56    102.9     27.03    165.4    1.61x
IQ4_XS  8192   256    448        13.08     87.7      8.27    136.0    1.58x
IQ4_XS  8192   260    441        13.10     88.9      8.50    134.3    1.54x
IQ4_XS  2048   512    895         6.74     84.2      4.91    114.4    1.37x
IQ4_XS  512    2048   895         6.38     89.0      5.05    112.0    1.26x
IQ4_XS  256    8192   448        13.15     87.3     11.78     97.4    1.12x
IQ4_XS  2048   260    1761        4.75     61.5      3.76     76.0    1.26x
```

Model-relevant shapes (Qwen4-35B-A3B dense set): Q8_0 2048×8192 (ssm_out, 30×/tok) 233 GB/s;
Q5_K 2048×8192 (hc up, 82×/tok) 222; Q8_0 8192×260 (hc down, 82×/tok) 195; Q6_K 256×8192
(hc up, 82×/tok) 142; Q8_0 2048×512 (shexp gate/up) 241; Q6_K 2048×248320 output head ≈ 219
(same shape as 2048×8192). Large-N tensor shapes are 195-241 GB/s (target 180+ met); small-N
(K=8192, N=256/260) is 134-216 GB/s: Q4_K/IQ4_XS remain below 180 there; K≤512 shapes
(nb≤2) are 97-156 GB/s because staging/sync overhead dominates.

### What moved the numbers

1. Direct `__ldg` of `qs` + header words for Q4_K/Q5_K: 129/143 GB/s at K=2048 N=8192 —
   serialized load→shfl→load dependency killed memory-level parallelism. Wide uint4 staging
   of 4 blocks (one `LDG.128` group per warp, 36/44 uint4) fixed it: 178/200 → 212/222 after
   step 3.
2. `uint4` staging instead of uint32 loops for Q8_0/IQ4_XS/Q4_K/Q5_K and 8-block `uint4` staging
   for Q6_K (105 uint4 per 8 blocks = 3.3 loads/lane): Q8_0 160 → 234, Q6_K 205 → 219,
   IQ4_XS 164 → 195.
3. Hoisted branch-on-g Q4_K/Q5_K scale unpack (`dq_k4_pair`): Q4_K 178 → 212, Q5_K 200 → 222
   (the per-block header byte extraction was the ALU bottleneck).
4. Split-K for small N (N ≤ 400): Q8_0 8192×256 86 → 197 GB/s; Q6_K 135 → 216; Q4_K 100 →
   143; IQ4_XS 88 → 136. Preferring 8-block staging for Q6_K (NW=4 instead of 8 on nb=32)
   lifted 195 → 216; for other types NW=8 (chunk 4) was best.
5. SSE2 activation packing (4 floats/`_mm_cvtps_epi32`): removed the CPU-side cost that
   otherwise ate most of the end-to-end gain (decode 655 → 617 ms at 6144).

## End-to-end (prompt "The capital of France is", 16 greedy tokens, n=5 prefill)

Built with `blood build qwen4blood.main -o qwen4blood`, run under
`flock /tmp/qwen4blood-gpu.lock`; times are ms, best of several runs (other jobs share the
box; ±5-10%).

| config | gen_ms | prefill_ms | decode_ms | greedy trajectory |
|---|---|---|---|---|
| `--gpu-mb 0` (regress gate) | 1798 | 439 | 1337 | **16/16 oracle** (unchanged) |
| `--gpu-mb 768`, fp32 (`Q4B_GPU_FP32=1`) | 1619 | 451 | 1165 | **16/16 oracle** |
| `--gpu-mb 768`, dp4a | 1600 | 421 | 1176 | **16/16 oracle** |
| `--gpu-mb 6144`, fp32 (`Q4B_GPU_FP32=1`) | 937 | 245 | 676 | step5 17163 path |
| `--gpu-mb 6144`, dp4a | 886 | 262 | 617 | step5 9338 path |
| auto (= 6144), dp4a (noisy run) | 1287 | 397 | 885 | step5 9338 path |

- dp4a mostly helps decode: 676 → 617 ms (-8.8%) at 6144 (2.0 GB dense + 9 expert layers of
  weights per token at 195-241 GB/s instead of 87-194 GB/s). Prefill is neutral (the batch
  path loops the single-vector kernel per token; no weight reuse across B vectors).
- Trajectory drift at GPU budgets: with experts/routers on GPU the fp32 path picks token 17163
  at step 5 and the dp4a path picks 9338 (same id the fp32 path produced at the 2400 budget in
  an earlier change; the GPU path is documented in `docs/cuda.md`). The oracle's step-5 top-5 (llama.cpp
  CPU, `tests/ref/gen_prompt_seq.json`) is 9564 (17.1741), 17163 (16.7996), 9338 (16.5574),
  279 (16.5526), 14898 (16.4919): all candidates sit within ~0.7 logit of the argmax, so this
  is near-tie arithmetic-order drift (activation quantization + accumulation order), not a
  quality regression; both paths stay coherent and --gpu-mb 0 / 768 reproduce the oracle
  exactly. No per-token logits dump exists in the CLI to quantify cosine/KLD; see unverified.
- A/B switch: `Q4B_GPU_FP32=1` routes every call back to the fp32 dequant-dot shims (verified:
  gen/prefill/decode and the 17163 trajectory reproduce).

## Unverified / open

- No KLD/cosine gate between dp4a and fp32 GPU logits: engine has no logits dump in `gen`;
  only greedy trajectories and the fact that both match the oracle at low GPU budgets. If a
  KLD gate is wanted, add a `--dump-logits` or compare `tools/ref_logits` against a new
  engine dump.
- `test_dp4a` correctness uses synthetic blocks (same generators as test_kernels); real
  GGUF tensors are exercised only through `gpu_expert_tests` (GPU vs CPU act path) and the
  end-to-end gen runs.
- `qk_h_gemv_q8_batch` launches one kernel per batch vector; the prefill (B=5) and MTP
  verify paths still re-read weights per vector, so prefill gains are negligible. A true
  multi-column dp4a kernel (B=2..4) is the next step for prefill/MTP.
- Small-N shapes with K=8192 are 134-216 GB/s: Q4_K (143) and IQ4_XS (136) are still below
  the 180 target; a split-K tuned per type (or 2 rows/CTA) could close the gap.
- Kernel-per-call CPU/PCIe overhead (403+ calls/token, H2D/D2H/sync each) is untouched; the
  dp4a path now makes the kernel fast enough that launch/sync is the dominant GPU cost.

## Multi-column dp4a batch GEMV

The first dp4a version left `qk_h_gemv_q8_batch` launching one single-column `qk_gemv_q8`
kernel per activation vector, so prefill (B = 64/256) and MTP verify (B = 5) re-read weights per
token. This change adds true multi-column dp4a kernels (2-4 columns per weight read) and routes
the GPU batch path (`lin_batch`, `moe_group_matvec`) to them.

Files changed: `cuda/qkernels_dp4a.cu`, `cuda/qshim_dp4a.c`, `cuda/qkernels.h`,
`engine/model.blood`, `docs/dp4a.md`. `engine/cuda.blood` already had the
`gpu_gemv_q8_batch` / `qk_h_gemv_q8_batch` wrapper from the earlier change and needed no
edit. `engine/vendor/lib/libqkernels.a` was rebuilt and copied back (gitignored).

### Kernels and wiring

- `qk_gemv_q8_batch(ggml_type, w, K, N, act, nact, batch, y, ny)` in
  `qkernels_dp4a.cu`: activation blocks are batch-major (`batch * K/256`
  `qk_act_block` structs), output is batch-major `y[b*N + n]`. Batch is split into
  groups of at most 4 columns; group size 1 calls the existing single-vector
  `qk_gemv_q8` (so batch 5 is 4+1 and batch 8 is 4+4).
- New kernels `k_dq_gemv_m<T,B>` (8 warps/CTA, one warp per row) and
  `k_dq_gemv_split_m<T,NW,B>` (split-K per row, same `dq_pick_split` selection as
  the single-vector kernel) for `T` in Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS and `B` in
  2/3/4. Each warp stages a weight row the same way as before (`uint4`/`uint2`/
  `uint16` LDG staging) but decodes each weight block once and runs the `__dp4a`
  dot for all B columns against the shared activation blocks. Weight half/scales
  (`wd0`, `wdm0`, `scf0/1`, `mnf0/1`, `dqw`, `lsf`, Q6_K sub-block scales) and
  nibble/table decode are hoisted outside the column loop; only the per-column
  `ad` scale multiply and activation loads are inside it. Per-column arithmetic
  and accumulation order match the single-vector kernel, so multi-column outputs
  are bitwise identical to calling `qk_gemv_q8` once per column.
- Shared memory: activation blocks for B columns are staged along with the
  per-warp weight stage (`B * nb * 276 B` dynamic). For the largest model-relevant
  case (B=4, K=8192 Q6_K, non-split) static+dynamic is 48,784 B, still under the
  49,152 B sm_61 limit (verified); launches that would exceed it return -3 and
  `qk_gemv_q8_batch` falls back to per-column single-vector kernels.
- `qshim_dp4a.c`: `qk_h_gemv_q8_batch` now packs all vectors, does one H2D, calls
  `qk_gemv_q8_batch` once, one D2H. Unsupported types / K % 256 != 0 / packed-act
  per column > 32 KiB / `Q4B_GPU_FP32=1` still delegate to fp32
  `qk_h_gemv_batch` (also as a fallback if the batch kernel returns -1).
- Host packing `qk_pack_act_q8` was SIMD-optimized (SSE2 max-abs reduction,
  vector first-max search, 8-floats-per-iteration quantization with 8-byte
  stores). Output bytes are bitwise identical to the previous scalar/SSE2
  routine (checked against a scalar reference on random K=256/2048/8192 and
  all-zero input); packing time dropped 2.5-2.9x (K=2048 B=256: 0.41 -> 0.19 ms;
  K=4096 B=256: 0.83 -> 0.28 ms), which matters for p256 prefill (packing was
  279 ms per prefill before, 103 ms after).
- `engine/model.blood`: `lin_batch` uses `gpu_gemv_q8_batch` when `nt > 1`
  (single-token `nt == 1` keeps the old `gpu_gemv_batch`); `moe_group_matvec`
  uses `gpu_gemv_q8_batch` for routed-expert groups (`nv` 2..4).

### Correctness

- Temporary harness (deleted before commit because `cuda/test_dp4a.cpp` is not in
  the test matrix): 5 types x K {256,512,2048,4096,8192} x
  N {1,2,5,17,129,260} x batch {1,2,3,4,5,8}, plus large shapes (2048x8192,
  8192x260, 4096x2048, 512x2048 with batch 5/8), plus K=8192 N=512 batch 4
  (non-split near shared-mem limit): **PASS, failures=0, nonbitwise_vs_single=0,
  max_abs_diff=0** (multi-column vs per-column `qk_gemv_q8`, and CPU double
  reference on the small-N cases).
- `cuda/test_dp4a --no-bench`: 75 cases **PASS (failures=0)**.
- `cuda/test_kernels`: failures=0; `cuda/test_phase2`: 51 checks, failures=0.
- Packing reference test: **PASS (bad=0)** bitwise vs scalar routine.
- Parity gate: `sh scripts/regress.sh --no-build` ->
  `--gpu-mb 0` **16/16 greedy ids match** (PASS).

### Kernel benchmark (reference server stopped, GPU lock)

Event timing, best of 3 reps; `q8_GBs = (weight + batch*act + batch*y bytes) /
time`, `col_GBs = batch*weight/time`; `fp32` is the existing multi-column
`qk_gemv_batch`. B=8 in q8 is two B=4 launches. Clock/load noise on this shared
box is +/-5-10%.

```
type    K     N     B   q8_us  q8_GBs  col_GBs  fp32_us  fp32_GBs  speedup
Q8_0    2048  8192  1   76.79  232.6   232.1    108.73   164.3     1.42x
Q8_0    2048  8192  2   78.29  228.6   455.4    120.23   148.9     1.54x
Q8_0    2048  8192  4   88.50  203.0   805.7    248.69    72.3     2.81x
Q8_0    2048  8192  8  177.88  101.8   801.7    285.84    63.5     1.61x
Q4_K    2048  8192  1   44.58  212.5   211.7     54.74   173.2     1.23x
Q4_K    2048  8192  2   57.27  166.0   329.6     76.42   124.6     1.33x
Q4_K    2048  8192  4   89.80  106.7   420.4    149.31    64.3     1.66x
Q4_K    2048  8192  8  180.08   54.0   419.2    259.74    37.6     1.44x
Q6_K    2048  8192  1   62.98  219.1   218.5     71.51   193.0     1.14x
Q6_K    2048  8192  2   68.72  201.3   400.6     86.10   160.8     1.25x
Q6_K    2048  8192  4   69.86  199.0   788.0    162.53    85.7     2.33x
Q6_K    2048  8192  8  140.54   99.9   783.4    269.94    52.2     1.92x
IQ4_XS  2048  8192  1   45.93  194.8   194.0     66.54   134.6     1.45x
IQ4_XS  2048  8192  2   52.04  172.6   342.5    108.60    82.8     2.09x
IQ4_XS  2048  8192  4   72.64  124.6   490.8    214.97    42.2     2.96x
IQ4_XS  2048  8192  8  145.86   63.0   488.9    268.69    34.4     1.84x
Q8_0    8192  260   1   12.64  179.8   179.0     28.32    81.1     2.24x
Q8_0    8192  260   2   16.18  141.1   279.7     39.36    59.2     2.43x
Q8_0    8192  260   4   23.66   97.3   382.6     57.17    42.0     2.42x
Q8_0    8192  260   8   48.46   48.3   373.6     60.90    41.6     1.26x
Q4_K    8192  260   1    8.47  142.7   141.5     12.22   100.8     1.44x
Q4_K    8192  260   2   12.79   95.2   187.3     16.67    75.9     1.30x
Q4_K    8192  260   4   26.97   45.9   177.7     23.86    55.9     0.88x
Q4_K    8192  260   8   54.00   23.7   177.5     42.73    34.4     0.79x
Q6_K    8192  260   1    8.13  216.2   215.0     13.08   136.2     1.61x
Q6_K    8192  260   2   13.03  135.7   268.3     14.72   123.3     1.13x
Q6_K    8192  260   4   25.56   69.9   273.4     27.07    69.5     1.06x
Q6_K    8192  260   8   51.14   35.7   273.3     42.28    47.7     0.83x
IQ4_XS  8192  260   1    8.48  134.6   133.4     13.12    88.8     1.55x
IQ4_XS  8192  260   2   14.14   81.4   160.0     14.21    84.4     1.00x
IQ4_XS  8192  260   4   22.76   51.5   198.9     24.40    51.9     1.07x
IQ4_XS  8192  260   8   45.48   26.6   199.0     41.97    33.4     0.92x
```

Model expert shapes (bonus rows from the same run): IQ4_XS 2048x512 (gate/up)
B=4 78.3 weight / 303.8 col GB/s vs fp32 37.2 GB/s (2.19x); B=8 1.61x.
Q4_K 512x2048 (expert down) B=4 62.2 / 234.8 vs fp32 62.3 GB/s (1.01x);
B=8 0.82x. Q8_0 2048x512 B=4 162.3 / 639.3 vs 81.5 (2.03x). Q5_K 2048x8192
(measured in the same sweep) B=4 127.6 / 504.3 vs 72.7 (1.76x), B=8 1.44x.

Readings: at B=4 the multi-column kernel is 1.66-2.96x faster than the fp32
multi-column kernel on the dense 2048x8192 shapes and 2.19x on expert IQ4_XS
(2048x512); column throughput scales ~4x from B=1 (e.g. Q8_0 233 -> 806 GB/s,
Q6_K 219 -> 788, IQ4_XS 195 -> 491). On K=8192 small-N shapes (hc down), B=2/B=4
beat fp32 B=4 by up to 2.4x, but B=8 (two 4-col launches) loses to fp32 B=8 for
Q4_K/Q6_K/IQ4_XS (0.79-0.92x) because fp32 reuses one weight read over 8 columns;
Q8_0 still wins 1.26x at B=8. K=512 N=2048 shapes are at parity/slightly slower
than fp32 B=8 for B>=4 (expert down B=4 1.01x, B=8 0.82x).

### Engine timings (the GPU host, reference server stopped, auto 7,372,263,424 B uploaded)

Before = same final binary with `Q4B_GPU_FP32=1` (routes the batch shims back to
fp32 `qk_h_gemv_batch`, i.e. the earlier behavior); After = new dp4a batch path.
Same-session alternating runs; the host was busy with other jobs, so outliers
are shown and medians/best are reported.

| measurement | before fp32 | after q8 batch | delta |
|---|---:|---:|---:|
| prefill p64 (ms), runs | 1707.7, 2524.2, 1536.7 | 2442.5, 1465.1, 1422.4 | best 1536.7 -> 1422.4 (-7.4%) |
| prefill p256 (ms), runs | 5370.2, 5449.6, 5369.7 | 4942.8, 4912.6, 9508.9 | median 5370.2 -> 4927.7 (-8.2%) |
| 5-token batch, p5 prefill (ms), runs | 271.3, 275.5, 269.5 | 260.9, 265.2, 258.6 | best 269.5 -> 258.6 (-4.0%) |
| fox MTP k=4 --gpu-mb 2400 verify (15 toks / 3 rounds) | 598.5 ms (39.9/tok) | 573.1 ms (38.2/tok) | -4.3% |
| shim total p64 (ms, temp trace) | 489 (5181 calls) | 367 (5156 calls, pack 27) | -122 ms |
| shim total p256 (ms, temp trace) | 1910 (18972 calls) | 1415 (18974 calls, pack 103) | -495 ms |

Before the edit the isolated initial baseline on this box was p64 1519.6-1534.4 ms,
p256 5288.7-5329.2 ms (consistent with the task baseline 1531/5320 ms); the new
path best/median is p64 1422-1465 ms, p256 4913-4943 ms (~7-8% faster).

MTP fox k=4 at default auto budget with the new path: verify first round accepted
3/4 (5 verified tokens in 178-187 ms = 35.6-37.5 ms/tok vs fp32 15 tokens in
546-582 ms = 36.4-38.8 ms/tok) then hit the draft-margin cutoff and fell back;
final greedy ids match the non-MTP new path exactly (see trajectories). At
--gpu-mb 2400 both paths accept all 15 drafts in 3 rounds.

### Trajectories (greedy ids)

- Capital prompt, `--gpu-mb 0`: `[11751, 13, 561, 6511, 314, 9564, 369, 19241,
  13, 561, 6511, 314, 14898, 369, 21047, 13]` (16/16 parity fixture).
- Capital prompt, auto, new q8 batch: same 16/16 oracle list above.
- Capital prompt, auto, `Q4B_GPU_FP32=1`: `[11751, 13, 561, 6511, 314, 9338,
  369, 524, 6924, 13, 14833, 11, 279, 6511, 314, 9338]` (step-5 near-tie drift
  between 9564/17163/9338 documented in `docs/dp4a.md`).
- Fox prompt, `--gpu-mb 0` and `--gpu-mb 2400` (both paths): `[198, 760, 3841,
  13477, 37550, 33075, 888, 279, 15217, 5388, 13, 198, 760, 3841, 13477, 37550]`.
- Fox prompt, auto, new q8 batch: `[561, 3841, 13477, 37550, 33075, 888, 279,
  15217, 5388, 13, 561, 3841, 13477, 37550, 33075, 888]`; fp32 auto gives the
  198,760 list. At `--gpu-mb 768` both paths give the 561 list; at 2400 both give
  the 198 list, so this is a near-tie first-token flip when GPU expert layers are
  offloaded with different prefill arithmetic, not a crash/NaN. MTP output on the
  new path matches the non-MTP new path list exactly.

### Unverified / limits

- No logits/KLD gate: engine still has no logits dump in `gen`; coherence was
  checked by greedy ids at 0/768/2400/auto and MTP-vs-non-MTP identity, not by
  cosine/KLD between dp4a batch and fp32 batch logits.
- Batch correctness/benchmark harness was temporary (ownership excluded
  `cuda/test_dp4a.cpp`); the batch API should be folded into `test_dp4a.cpp` by
  its owner for permanent regression coverage.
- B=8 uses two B=4 launches, so per-column throughput equals B=4 and fp32 B=8
  still wins on K=8192 small-N Q4_K/Q6_K/IQ4_XS and K=512 N=2048 shapes; an
  8-column kernel (or routing those shapes to fp32) would close that gap.
- Shared-memory headroom for B=4 K=8192 Q6_K is only 368 B under the 48 KiB
  sm_61 limit (tested N=512 non-split PASS); larger K with B=4 falls back to
  per-column singles.
- MTP acceptance with the new prefill arithmetic at auto dropped on fox (3/4 in
  initial draft, then fallback); MTP was not retuned, only token identity and timings
  checked. Measurements are noisy due to shared-box CPU/GPU load (+/-5-15%).
