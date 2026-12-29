# CUDA kernels for sm_61 (GTX 1080)

sm_61 (GTX 1080, Pascal) GEMV kernel library for qwen4blood. Computes
`y[n] = sum_k W[n,k] * x[k]` for a weight matrix of N rows × K elements held in a
GPU buffer in the unmodified GGUF block layout, for the 9 ggml types used by
Qwen4-35B-A3B: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS.

Files:
- `cuda/qkernels.h` — public C ABI (plus three test helpers).
- `cuda/qkernels.cu` — kernels + host dispatch.
- `cuda/test_kernels.cpp` — correctness + benchmark driver.
- `cuda/build.sh` — builds `libqkernels.a` and `test_kernels`.
- `docs/cuda.md` — this file.

## Build and run

```sh
sh cuda/build.sh              # builds libqkernels.a, test_kernels, test_phase2, test_dp4a
cd cuda && ./test_kernels
```

`build.sh` runs (it changes to its own directory):

```sh
/usr/bin/nvcc -arch=sm_61 -O3 -std=c++17 -ccbin /usr/bin/g++-13 -Xcompiler -fPIC -lineinfo -c qkernels.cu -o qkernels.o
ar rcs libqkernels.a qkernels.o
/usr/bin/nvcc -arch=sm_61 -O3 -std=c++17 -ccbin /usr/bin/g++-13 -I. qkernels.o test_kernels.cpp -o test_kernels
```

`-ccbin /usr/bin/g++-13` is required with nvcc 12.4 (default gcc 15 is rejected). Env overrides:
`NVCC`, `CCBIN`, `ARCH`, `OPT`. `build.sh` also compiles the phase-2 and dp4a sources into
`libqkernels.a`, copies it to `engine/vendor/lib/`, and builds `test_kernels`, `test_phase2` and
`test_dp4a`.

To link the static library into a non-CUDA host program, link `libqkernels.a` plus
`-L/usr/lib/x86_64-linux-gnu -lcudart` (cudart 12.4 lives at
`/usr/lib/x86_64-linux-gnu/libcudart.so`; the `-lineinfo` and fatbin registration code are
inside `qkernels.o`).

The test binary never allocates more than ~70 MB at once (F32 2048×8192 = 67 MB; quant types
≤ 35 MB) and frees each case. Total run time is ~25 s. On a development host the GPU may also
be used by the reference llama-server (~6.7 GB of 8 GB used).

## C ABI

Exact contract declared in `cuda/qkernels.h`:

```c
int  qk_init(void); void qk_shutdown(void);
int  qk_alloc(uint64_t* out, uint64_t bytes); int qk_free(uint64_t p);
int  qk_upload(uint64_t dst, const void* src, size_t nbytes);
int  qk_gemv(int ggml_type, uint64_t w, int K, int N, const float* x, size_t nx, float* y, size_t ny);
int  qk_gemv_batch(int ggml_type, uint64_t w, int K, int N, const float* x, size_t nx, int batch, float* y, size_t ny);
```

Additional helpers (used by the test binary, safe to ignore from Blood):

```c
int    qk_download(void* dst, uint64_t src, size_t nbytes);  /* sync D2H */
int    qk_sync(void);                                        /* cudaDeviceSynchronize */
size_t qk_row_bytes(int ggml_type, int K);                   /* 0 if type/shape invalid */
```

Return codes: `0` ok, `-1` invalid argument/type/shape/alignment, `-2` CUDA runtime error,
`3` device not initialized.

Contract details (verified by tests in `test_kernels.cpp`):
- Handles are raw device addresses from `qk_alloc` (cudaMalloc, 256-byte aligned).
- `w` layout: N rows, row stride `qk_row_bytes(type,K)`:
  F32 `4K`; F16/BF16 `2K`; Q8_0 `(K/32)*34`; IQ4_NL `(K/32)*18`; Q4_K `(K/256)*144`;
  Q5_K `(K/256)*176`; Q6_K `(K/256)*210`; IQ4_XS `(K/256)*136`.
  Block types require `K % 32 == 0` (Q8_0/IQ4_NL) or `K % 256 == 0` (K-quants/IQ4_XS);
  F32/F16/BF16 accept any `K >= 1`.
- Quantized types require the `w` handle to be 16-byte aligned (true of any cudaMalloc
  buffer; the host check returns `-1` otherwise). `x`/`y` may be any 4-byte aligned pointer;
  fast vector loads are gated on runtime alignment checks.
- `nx >= K*batch`, `ny >= N*batch` are validated; `N == 0` is a no-op success.
- Batch layout: `x[b*K + k]` (row-major vectors), `y[b*N + n]`. Batches > 8 split into
  groups of 8 launches. Weights are read once per row per group and reused for all
  vectors in the group.
- Results are fp32 dequant-then-dot; no activation quantization. Bitwise it differs from
  the scalar reference only through fp32 FMA accumulation order (measured max relative
  error ≤ 3.5e-8 against a double-precision CPU reference over all types/shapes).

## Block layout facts (verified against llama.cpp de66854b3)

Struct sizes (static_assert'ed in `qkernels.cu` and equal to `sizeof(block_*)` in
`ggml/src/ggml-common.h`):

| type | id | block elems | block bytes |
|---|---|---|---|
| F32 | 0 | 1 | 4 |
| F16 | 1 | 1 | 2 |
| BF16 | 30 | 1 | 2 |
| Q8_0 | 8 | 32 | 34 (half d + int8 qs[32]) |
| IQ4_NL | 20 | 32 | 18 (half d + qs[16]) |
| Q4_K | 12 | 256 | 144 (d, dmin, scales[12], qs[128]) |
| Q5_K | 13 | 256 | 176 (d, dmin, scales[12], qh[32], qs[128]) |
| Q6_K | 14 | 256 | 210 (ql[128], qh[64], int8 scales[16], d) |
| IQ4_XS | 23 | 256 | 136 (d, scales_h u16, scales_l[4], qs[128]) |

Scale unpacking follows `get_scale_min_k4` (Q4_K/Q5_K) and the dequant functions in
`ggml/src/ggml-quants.c`; IQ4_NL/IQ4_XS use the signed `kvalues_iq4nl` table
{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}.

Cross-check (not part of the test binary): a CPU reference
dequantizer matches `ggml_get_type_traits(type)->to_float` from
`$LLAMA_DIR/build/bin/libggml.so` bit-for-bit (`max_rel = 0.0`) for
F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS on randomized valid blocks, and the
ggml block sizes match my constants. So the kernels' interpretation of the GGUF bytes is
exactly llama.cpp's.

## Kernel design

- One block = 256 threads = 8 warps; **one warp per row** (grid = ceil(N/8)).
  Each lane accumulates a partial sum; `__shfl_down_sync` warp reduction; lane 0 writes
  `y[c*N + row]`.
- **`x` staged in shared memory** by the whole CTA (`K*batch*4 ≤ 32 KiB`, which covers
  K ≤ 8192 at batch 1, K=4096 at batch 2, K=2048 at batch 4). Larger cases fall back to
  the same kernels reading `x` from global memory. This was the single biggest win: reading
  `x` per row from L2 costs `N*K*4` bytes, which is up to 4× the weight bytes for Q8_0,
  and it stalls on L2 latency.
- **Weight blocks staged in a per-warp shared buffer** with aligned 32-bit global loads
  (one 128-byte LDG per warp per K-quant block, 4 blocks hoisted per iteration), then read
  with shared loads. Lane mappings:
  - Q4_K / Q5_K: lane owns 4 consecutive `qs` bytes (= 8 nibbles) in one 64-element group;
    `g = lane>>3` selects the sub-block pair, so only 2 sub-block scale/min pairs are
    unpacked per lane (vs 8 in the naive mapping); `x` read as two `float4` (elements
    `64g+4r .. +3` and `+32..`).
  - Q6_K: lane owns 4 `ql` bytes (one 32-byte sub-range of a half) + the matching `qh`
    bytes; 2 int8 scales per lane; `x` as two `float4` (`h*128+4t15` and `+64`).
    `ql/qh` words are assembled from two 16-bit shared loads because 210-byte blocks are
    only 2-byte aligned inside a staged group.
  - IQ4_XS: lane owns a 4-byte `qs` word = one sub-block; one scale per lane; `x` as two
    `float4`.
  - Q8_0: 4 blocks per warp iteration, 8 lanes per block × 4 elements; `x` as `float4`.
  - IQ4_NL: 2 blocks per warp iteration (half-warp per block), 2 elements per lane.
  - Tail blocks (`nb % 4`, or odd block counts) use a simple 1-element-per-lane path.
- IQ4 k-values are loaded into a 16-float shared table per CTA.
- F32/F16/BF16 use `float4` / `half2` / packed-bf16 vectorized paths with runtime
  alignment checks and scalar fallbacks; F32/F16/BF16 also stage `x` in shared memory.
- All arithmetic is fp32 (`fmaf`); no dp4a/activation quantization (deliberate: keeps
  results within 1e-8 of an fp32/double scalar reference, which matters for the engine's
  llama-server parity gate; llama.cpp itself quantizes activations to q8_1 in mmvq and is
  therefore *less* accurate than this kernel).

Register/spill profile (ptxas, sm_61): 25–80 registers, **0 bytes spill** for all 144
kernel variants (9 types × batch 1..8 × smem/global).

## Verification (`cuda/test_kernels.cpp`)

Self-contained: host CPU reference implements all 9 dequantizers (matching ggml bit-exact)
and accumulates dots in `double`. Random-but-valid blocks are generated per type
(random scales/quants in the full legal range; Q8_0 quantized from gaussian data; F16/BF16
from gaussian floats, RNE rounding). Tolerance: `err <= 1e-4*sum|w*x| + 2e-3`.

Cases (per type unless noted):
- `K = block_elems` N=1, N=3; `K=block*2` N=5; `K=2048` N=64/257/8192; `K=4096` N=129;
  `K=16384` N=2 (exercises the global-`x` path).
- F32/F16/BF16 only: `K=1,2,7` (non-vectorizable), and `K=2048` N=32 with `x` offset by
  one float (misaligned → scalar fallback path checked).
- Q8_0/IQ4_NL: `K=96` N=5; K-quants/IQ4_XS: `K=512` N=5.
- Batch: (K=1024,N=17,B=3), (K=1024,N=9,B=9 → >8 chunking), (K=block*2,N=23,B=8),
  (K=2048,N=8,B=8 → 64 KiB x → global path).
- Argument validation: bad type, K not a multiple of the block size, short nx/ny,
  w==0, negative K, batch nx too small, `qk_row_bytes` values.

Final run (2026-12-28): **124 correctness checks (87 single-vector, 36 batch,
1 validation group), 0 failures**, max relative error 1.4e-10 … 5.7e-8 over all
types/shapes. Example lines:
`ok Q4_K K=2048 N=8192 misalign=0 max_rel_err=2.77e-08`,
`ok IQ4_XS batch K=2048 N=8 batch=8 max_rel_err=1.65e-08`, `ok validation`.

## Benchmark results (GTX 1080, sm_61, driver 580.196.07, CUDA 12.4)

Timed with wall clock after `qk_sync()`; `us/op` from a back-to-back loop of ≥20
iterations (includes ~5 µs launch overhead), `lat_us` = median of 15 single calls with sync
around each. `GB/s` counts weight bytes + `x` + `y` bytes. `iters` column shows the loop
count used.

Single vector (`qk_gemv`):

```
type    K      N      b    iters      us/op     GB/s    lat_us
F32     2048   8192   1    447       254.49    263.9    256.32
F32     4096   2048   1    894       130.47    257.4    133.77
F32     8192   256    1    3576       34.45    244.5     36.96
F16     2048   8192   1    894       128.81    260.8    131.17
F16     4096   2048   1    1788       66.73    251.8     69.30
F16     8192   256    1    4000       18.92    223.5     21.47
BF16    2048   8192   1    894       128.76    260.9    131.10
BF16    4096   2048   1    1788       66.70    251.9     69.26
BF16    8192   256    1    4000       18.90    223.7     21.51
Q8_0    2048   8192   1    1682      112.03    159.5    114.58
Q8_0    4096   2048   1    3365       60.52    147.7     63.00
Q8_0    8192   256    1    4000       25.30     89.4     27.90
Q4_K    2048   8192   1    3178       53.53    177.1     56.29
Q4_K    4096   2048   1    4000       35.33    134.3     39.07
Q4_K    8192   256    1    4000       12.06    100.6     14.86
Q5_K    2048   8192   1    2600       68.31    169.5     70.83
Q5_K    4096   2048   1    4000       39.46    146.8     42.20
Q5_K    8192   256    1    4000       13.17    112.1     15.99
Q6_K    2048   8192   1    2179       67.44    204.7     70.10
Q6_K    4096   2048   1    4000       41.22    167.6     43.91
Q6_K    8192   256    1    4000       12.85    136.5     15.72
IQ4_NL  2048   8192   1    3178       67.77    139.9     70.23
IQ4_NL  4096   2048   1    4000       40.04    118.5     42.96
IQ4_NL  8192   256    1    4000       12.40     97.9     15.30
IQ4_XS  2048   8192   1    3365       64.98    137.8     67.47
IQ4_XS  4096   2048   1    4000       42.60    105.2     45.13
IQ4_XS  8192   256    1    4000       12.94     88.7     15.82
```

Batched (`qk_gemv_batch`, K=2048 N=8192, `GB/s` counts w + batch·x + batch·y bytes):

```
type    b=2 us/op   (per vec)   b=4 us/op   (per vec)
F32     256.01      128.0       260.51      65.1     ~same BW: F32 is bandwidth bound
F16     131.03       65.5       133.94      33.5
BF16    131.62       65.8       134.00      33.5
Q8_0    119.39       59.7       219.12      54.8
Q4_K     74.63       37.3       146.90      36.7
Q5_K     83.13       41.6       157.42      39.4
Q6_K     82.48       41.2       160.51      40.1
IQ4_NL  104.92       52.5       212.93      53.2
IQ4_XS  106.32       53.2       211.02      52.8
```

Takeaways:
- F32/F16/BF16 reach 220–264 GB/s = 69–82 % of the GTX 1080's 320 GB/s spec (measured
  practical ceiling with this access pattern is ~265 GB/s at this data size).
- Quant types reach 138–205 GB/s at K=2048, N=8192 (43–64 % of peak); Q6_K is fastest
  (204.7 GB/s), IQ4 types slowest relative to their size because their kernels are the
  most instruction-heavy per byte (table lookups, nibble unpack).
- Real dense-layer sizes for Qwen4-35B-A3B (K=2048/4096, N up to 8192) land in the top
  two rows of each block: e.g. attn_output [4096,2048] Q-quant ≈ 30–70 µs per token on
  this GPU.
- Batch helps: per-vector time roughly halves at b=2 and stays ~half at b=4 for quant
  types (weights read once). The `GB/s` column looks lower for b=4 because it counts 4×
  the `x` bytes; effective weight bandwidth is the same ~140–200 GB/s.
- K=8192, N=256 is slower per byte: only 256 warps (32 CTAs for 20 SMs) → occupancy
  limited. For small N the kernel is latency-bound; not an issue for the model (N is
  always ≥ 512 = vocab/experts/dense rows, typically thousands).

## Findings / gotchas

- Instruction throughput microbenchmark (20 SMs @1.73 GHz, peak 128 lanes/cycle/SM):
  FFMA 121 lanes/cyc/SM (4.19 Tops/s), I2F+FADD ~96 counted ops/cyc/SM, INT ~61
  lanes/cyc/SM (half rate), LDS ~108 lanes/cyc/SM. Conversion (I2F) is *not* quarter rate
  on GP104; integer ops are half rate.
- The bottleneck for quantized GEMV is **load-request count / latency, not ALU**. A pure
  load probe mimicking the first implementation's pattern (4 uniform `uint32` + 4
  byte loads per 144-byte block per warp) reached only 101 GB/s at (2048, 8192) on 9.4 MB,
  while a pattern issuing one 128-byte `uint32` LDG per warp per block reached 227 GB/s
  (and 375 GB/s when the working set fit in L2). That motivated the per-warp shared
  staging: global requests dropped from 8 to 1 per block, lifting Q8_0 from 60→160 GB/s,
  Q4_K 50→177, Q5_K 58→170, Q6_K 83→205, IQ4_NL 49→140, IQ4_XS 51→138.
- Reading `x` from global (even when it fits in L2, 8 KiB) caps quant types at ~50–90 GB/s
  because `N*K*4` bytes of x traffic is 0.6–4× the weight bytes. Staging x in shared per
  CTA removed that entirely.
- **Aliasing gotcha:** the per-warp shared stage buffer is written through `uint32_t*` and
  read through `uint8_t*`. Marking both pointers `__restrict__` in the (inlined) helpers let
  nvcc reorder the reads before the stores, producing deterministic wrong results for some
  lanes (IQ4_NL block-pair second block, Q8_0 tail). Fixed by dropping `__restrict__` from
  every pointer that touches the stage buffer. Keep it that way.
- Q6_K blocks are 210 bytes → odd blocks are only 2-byte aligned inside a staged group;
  its `ql`/`qh` words are assembled from two 16-bit shared loads rather than assuming
  4-byte alignment. Q4_K/Q5_K/IQ4_XS blocks are multiples of 8 bytes and rows are multiples
  of 16 bytes, so 32-bit shared loads are safe there (weight buffer base must be 16-byte
  aligned, enforced in the host wrapper).
- Shared memory budget per CTA: static per-warp stage up to 8×840 = 6.7 KiB (Q6_K) + 64 B
  table + dynamic x (≤32 KiB). Max total ≈ 39.5 KiB < 48 KiB sm_61 limit. For
  `K*batch*4 > 32768` the kernel falls back to global x (correct, slower).
- Shared-memory `x` loads for the 4-byte-per-lane mappings have 2–4-way bank conflicts
  (lanes with the same `lane&7`/`lane&15` read the same bank); measured cost is small
  relative to global-load latency, so no padding was added.
- `qk_shutdown()` calls `cudaDeviceReset()`, which invalidates all existing handles —
  only call it at process exit after freeing buffers.

## Unverified / notes for the engine

- All correctness checks use synthetic blocks (random valid encodings + gaussian x) and
  the ggml `to_float` bit-exact cross-check; no kernel test loads a tensor slice from the
  real GGUF. Layout equivalence with llama.cpp is established through `to_float`.
- No activation quantization, so per-token logits from this GEMV will differ from
  llama-server's mmvq in the last bits (llama.cpp quantizes x to q8_1). If the parity gate
  needs exactness vs llama-server rather than vs a scalar reference, that is the place to
  revisit.
- Kernel launch parameters assume the device exposes a compute capability ≥ 5.2
  (`__shfl_*_sync`, `__half2` ops); built for sm_61 only.

---

## Phase-2 kernels: gated delta net, attention, vector kernels

Adds sm_61 kernels for the remaining CPU hot paths on top of the phase-1 GEMV library
(`docs/cuda.md`): the gated delta net recurrence (`ops.gdn_step`), single-token attention
over the cached cells with the QSA allowed mask (`ops.attention_token`), and small
row-vector kernels (rmsnorm, l2norm, rope). All new kernels are behind the existing `Qk`
extern service and only run when `m.gpu.on` is true (`--gpu-mb > 0`).

Files:

| file | contents |
|---|---|
| `cuda/qphase2.cu` | CUDA kernels + device-pointer C ABI: `qk_gdn_step`, `qk_attn_token`, `qk_rmsnorm`, `qk_l2norm`, `qk_rope` |
| `cuda/qshim2.c` | host-slice shims for Blood with persistent device caches: `qk_h_gdn`, `qk_h_gdn_reset_all`, `qk_h_attn`, `qk_h_attn_reset_all`, `qk_h_rmsnorm`, `qk_h_l2norm`, `qk_h_rope` |
| `cuda/qkernels.h` | declarations appended (phase-1 contract untouched) |
| `cuda/test_phase2.cpp` | CPU-reference correctness + benchmark driver (own `main`) |
| `cuda/build.sh` | also compiles `qphase2.cu`, `qshim2.c` into `libqkernels.a`, and builds `test_phase2` |
| `engine/cuda.blood` | FFI declarations + wrappers `gpu_gdn`, `gpu_attn`, `gpu_rmsnorm`, `gpu_l2norm`, `gpu_rope`, `gpu_state_reset` |
| `engine/model.blood` | `gdn_layer` / `attn_layer` use the GPU path when `m.gpu.on`; `gpu_enable` resets shim state |

Build/run (same recipe as above):

```sh
sh cuda/build.sh
cd cuda && ./test_phase2
cd cuda && ./test_kernels
```

### C ABI (device pointers)

```c
int qk_gdn_step(const float* q, const float* k, const float* v, const float* g,
                const float* beta, float* state, float* out,
                int d_state, int n_k_heads, int n_v_heads);
int qk_attn_token(const float* q, const float* kv, int n_kv, const uint8_t* allowed,
                  int n_head, int n_head_kv, int head_dim, float kq_scale,
                  size_t kv_token_stride, size_t k_base, size_t v_base,
                  float* out, float* scores);
int qk_rmsnorm(const float* x, const float* w, float eps, float* out, int n, int n_rows);
int qk_l2norm(const float* x, float eps, float* out, int n, int n_rows);
int qk_rope(const float* x, const float* cos_v, const float* sin_v, float* out,
            int head_dim, int n_rot, int n_rows);
```

Layouts match the engine state exactly:
- `qk_gdn_step`: `q,k` are `n_k_heads*d` (head-major), `v` is `n_v_heads*d`, `g,beta` are
  `n_v_heads`, `state` is `n_v_heads*d*d` with `state[hv*d*d + j*d + i] = M_hv[j][i]`
  (`j` = v dim, `i` = k dim), `out` is `n_v_heads*d`. Head `hv` uses q/k head
  `hv % n_k_heads`. Math is exactly `ops.gdn_step`: `decay = exp(g[hv])`,
  `M *= decay`, `delta[j] = (v[j] - dot(M[j], k)) * beta[hv]`, `M[j] += delta[j]*k`,
  `out[j] = dot(M[j], q) / sqrt(d_state)`.
- `qk_attn_token`: `kv` is the token-major engine cache with cell stride
  `kv_token_stride` floats; cell `t`, kv head `kh` key at
  `t*stride + k_base + kh*head_dim`, value at `t*stride + v_base + kh*head_dim`
  (engine: stride `10*1024 = 10240`, `k_base = ar*1024`, `v_base = k_base+512`).
  `allowed[t] == 0` sets the score to `-1e30` (kept in the softmax over all `n_kv`, as in
  `ops.attention_token`); `scores` is a `n_head*n_kv` float scratch buffer. Query head `h`
  uses kv head `h / (n_head / n_head_kv)`.
- `qk_rmsnorm` / `qk_l2norm`: `n_rows` rows of `n` floats; same f64 square-sum/f32
  rounding as `ops.rmsnorm_row` / `ops.l2norm_row`.
- `qk_rope`: rotates pairs `(i, i+n_rot/2)` of the first `n_rot` dims of each
  `head_dim`-row (`cos_v`/`sin_v` length `n_rot/2`), copies the rest, as `ops.rope_apply`.

Errors: `0` ok, `-1` bad args/shape/layout, `-2` CUDA runtime error.

### Host shims for Blood (`qshim2.c`)

The engine passes host slices, so the shims keep device state across calls and only move
the per-token inputs/outputs:

- `qk_h_gdn(slot, q, k, v, g, beta, state_host, out, d, nkh, nvh, reset)`: one persistent
  device buffer per recurrent-layer slot (`slot = recr_index`, 0..29, up to 32 slots),
  holding the 2.1 MB state. `reset=1` (or first use) uploads `state_host` (zeros for a
  fresh sequence); after that the device copy is authoritative and `state_host` is not
  written back. Per call it packs q/k/v/g/beta into one 33 KB H2D copy, launches, and
  pulls 16 KB of `out` back. If the kernel launch fails the device state is downloaded
  back into `state_host` and the slot invalidated, so a CPU fallback resumes correctly.
- `qk_h_attn(slot, q, kv, n_kv, allowed, ..., reset)`: one persistent device KV shadow per
  attention-layer slot (`slot = attn_index`, 0..9, up to 16 slots), layout
  `[token][k nkvh*hd | v nkvh*hd]` contiguous per layer. Uploads only tokens
  `[uploaded, n_kv)` from the host `st.kv` (the engine cache is append-only), reallocates
  and re-uploads all on growth or `reset=1`; the allowed mask, q, out are copied per call.
- `qk_h_rmsnorm` / `qk_h_l2norm` / `qk_h_rope`: one-call host wrappers with grow-only
  scratch buffers.
- `qk_h_gdn_reset_all` / `qk_h_attn_reset_all`: free slot caches; called from
  `gpu_enable` (via `gpu_state_reset`) so a new model/run starts clean.

### Engine integration

- `model.blood` `gdn_layer`: after computing `qn, kn, vv, g, beta` and the state slice,
  `if m.gpu.on { gpu_gdn(ri, qn, kn, vv, g, beta, mut sl, mut gdn_out, ..., st.pos == 0) }`,
  else the existing `gdn_step` (and on any shim failure the same `gdn_step` fallback).
- `model.blood` `attn_layer`: replaces the `attention_token` call with
  `if m.gpu.on { gpu_attn(ar, q_all, st.kv, n_kv, allowed, ..., st.pos == 0) }`, else the
  existing `attention_token`.
- `gpu_enable`: calls `gpu_state_reset()` after `gpu_init()`; `--gpu-mb 0` returns before
  touching any of this, and with `m.gpu.on == false` every new branch is skipped, so the
  CPU parity path is byte-for-byte the old code.
- The vector kernels have wrappers (`gpu_rmsnorm`, `gpu_l2norm`, `gpu_rope`) but are not
  wired into `model.blood`: each call would be a host->device round trip for ≤ 8 KB of
  data that the scalar code processes in a few µs. They are ready if the norms ever run
  on GPU-resident tensors.

Caveat: the shim has one device GDN state per recurrent slot and one KV shadow per
attention slot, and resets on `st.pos == 0`. The engine runs one sequence at a time (one
`State` per `generate`/request, sequential tokens), which matches this. Two interleaved
sequences at `pos > 0` in one process would share slots and corrupt each other.

### Kernel design

- **GDN (`k_gdn_d128`)**: grid = 32 v-head blocks, 256 threads (8 warps). Each block
  stages `q`/`k` of head `hv % 16` into shared memory (32 lanes load one `float4` each).
  Each warp owns rows `j = warp, warp+8, ...`; lane `l` owns `i = 4l..4l+3`, so one row
  is one coalesced 512 B `float4` read + write, and the decayed row stays in 4 registers
  across both passes. Dot products use `__shfl_xor_sync` reductions (all lanes get the
  result for `delta`/`out`). `d != 128` falls back to `k_gdn_generic` (thread per row,
  sequential loop, same math). State is touched once read / once written per step.
- **Attention (`k_attn_token`)**: grid = `n_head` blocks (16), 256 threads (8 warps).
  Warp `w` computes the score of cell `t = w, w+8, ...` (lane-strided dot over
  `head_dim`, warp reduction); block-wide max/sum reductions (8 warp partials in shared)
  then softmax in-place in `scores`; each thread `d < head_dim` accumulates
  `sum_t p[t] * V[t][kh][d]` (coalesced across the block; single accumulator, ascending
  `t`). A 4-accumulator unroll was tried and measured 25–40 % slower at n_kv=256/2048 and
  was reverted. Masked cells (`allowed[t]==0`) write `-1e30f` before softmax.
- **Vectors**: `k_rmsnorm`/`k_l2norm` one block per row, ≤256 threads, square sum in
  `double` (double warp shuffles + shared partials), f32 `mean`, `1/sqrtf(mean+eps)`;
  `k_rope` one block per row, threads handle pairs and copy `i >= n_rot`.

Register/spill: all new kernels compile clean for sm_61; GDN d=128 uses ~40 registers,
0 spills.

### Verification (`cuda/test_phase2.cpp`)

Self-contained CPU references port `ops.gdn_step` (sequential f32, `expf`),
`ops.attention_token` (+ `softmax` with `-1e30` masked entries), `ops.rmsnorm_row`,
`ops.l2norm_row`, `ops.rope_apply`. Tolerances: GDN/attention `2e-5` relative to
`max|ref|`, vectors `1e-5`. Final run on the GPU host (2026-12-28, reference llama-server stopped,
under `/tmp/qwen4blood-gpu.lock`): **34 checks, 0 failures**.

- GDN kernel (d=128/nkh=16/nvh=32, 4 steps): max rel `2.95e-6` out, `1.59e-6` state;
  d=64 and d=32 generic paths ≤ `6.1e-7`. 5–6 token steps chain through state in/out.
- GDN shim with persistent device state: 3 steps via slot 7 (d=128) and slot 8 (d=32),
  max rel `6.1e-7` / `2.7e-7` (first call `reset=1`, later `reset=0`).
- Attention kernel: shapes (16/2/256, 4/2/64) × n_kv 1, 5, 21, 300, 700, 8; masks
  all-ones, 25 % sparse, QSA blocks-of-4 + tail, single-allowed, all-masked; strided
  engine layout (`stride=10240`, `k_base=3072`, `v_base=3584`) and compact layout —
  max rel ≤ `1.12e-6`. Single-allowed equals the V cell exactly; all-masked equals the
  uniform V average (`4.7e-8`).
- Attention shim incremental KV upload: 21 tokens (slot 3, reset at t=0) and 9 tokens
  (slot 0), growing n_kv one call at a time — max rel `5.1e-7` / `5.5e-7`.
- Vector kernels + shims: rmsnorm/l2norm n=128×32, 256×16, 2048×4 max rel `0.0`
  (bit-identical in these cases); rope hd=256/128, rot=64 max rel `7.2e-8`.
- Argument validation (null pointers, d<=0, n_kv<=0, bad head split, odd n_rot, bad
  slots): all return < 0.

`test_kernels` (phase 1) still reports **124 ok, 0 FAIL**, same lib. `blood check` ok;
`blood lint model.blood cuda.blood` only the pre-existing `needless_clone` advice at
`model.blood:622`. `blood test model_tests.blood --release` **14/14 passed** (CPU path).

### Benchmarks (GTX 1080 sm_61, CUDA 12.4)

`test_phase2` benchmark section (back-to-back loop, includes launch overhead):

```
gdn_step d=128 nvh=32:                                        13.6–14.1 us/layer  ~300–312 GB/s (state 2.1 MB)
gdn shim (packed upload + launch + out download, device state): ~36 us/layer
attn_token heads=16/2 hd=256 n_kv=21:                          6.4–7.8 us/layer
attn_token heads=16/2 hd=256 n_kv=256:                          33.6–37.9 us/layer
attn_token heads=16/2 hd=256 n_kv=2048:                         404–443 us/layer
rmsnorm n=128 rows=32:                                          2.4–2.7 us
```

Run-to-run noise on this shared GPU is ~5–10 %.

End-to-end engine, prompt "The capital of France is", 16 greedy tokens (5-token prefill
+ 16 decode = 21 forward steps), reference llama-server stopped, alternating runs of an earlier
build and the phase-2 build on the same GPU session:

| --gpu-mb | base gen_ms (3 reps) | phase-2 gen_ms | delta | tokens |
|---|---|---|---|---|
| 2400 (2,013,798,400 B uploaded) | 3084.7 / 3077.6 / 3083.3 | 2712.6 / 2690.8 / 2715.1 | **-370.7 ms median (-12.0 %)**, 146.8 → 129.2 ms/step | same 16 ids as base |
| 768 (805,285,888 B uploaded) | 7916.6 / 7898.6 | 7506.2 / 7515.5 | **-392 ms (-4.9 %)** | 16/16 sequential oracle |
| 0 | CPU path untouched | gen 3 tokens `[11751, 13, 561]`, gpu_bytes 0 | — | matches oracle |

The saving is 30 × (CPU `gdn_step` − 36 µs shim) + 10 × (CPU `attention_token` −
~10–30 µs) per token; it grows with context because the CPU attention is O(n_kv) per
head on one core. The remaining ~129 ms/step at 2400 is dominated by the MoE expert
matvecs (CPU, not uploaded) and scalar elementwise ops, outside this task.

#### Token parity at 2400 (pre-existing, not a phase-2 regression)

At `--gpu-mb 2400` both base `8027ecc` and this branch produce the same 16 ids

`[11751, 13, 561, 6511, 314, 9338, 369, 524, 6924, 13, 14833, 11, 279, 6511, 314, 9338]`

which differs from the sequential-prefill oracle (`tests/parity.py`) at step 5
(`9564` vs `9338`). That is the pre-existing consequence of uploading the whole 2.0 GB
dense set: those matmuls take the fp32 GEMV path (no ggml activation quantization) instead
of the CPU SIMD `act_prep` path, which lands on the batched-prefill trajectory
(`docs/model.md` §numeric alignment). A build without any phase-2 code shows the
identical divergence and timing, so phase-2 kernels changed neither the tokens nor their
trajectory. At `--gpu-mb 768` both base and this branch still match the oracle 16/16. If
2400 is to become a parity-gated config, the fix belongs in the phase-1 GEMV path
(activation quantization), not in these kernels.

### Unverified / notes

- Attention at long context is the slowest of the new kernels (n_kv=2048: ~404 µs/layer,
  ~4 ms/token across 10 layers) because each block re-reads its kv head's V per query
  head and the V aggregate loop is a single dependency chain. The batched attention path was
  later extended with tiled flash-prefill and split-K decode kernels (with a q8 KV shadow),
  described in `docs/long-context.md`; that path is tested up to the 8192-token
  `QK_ATTN_BATCH_MAX_KV` cap.
- `qk_h_gdn` assumes the host `state` slice is not modified between calls while the GPU
  path is active; the device state is authoritative. Only `reset=1` (engine: `st.pos==0`)
  re-seeds it from the host. Error recovery downloads the state back.
- One shim slot per layer; interleaved sequences at `pos > 0` are not supported (engine is
  single-sequence).
- Generic `d != 128` GDN path is tested synthetically (d=64, 32) but the model always uses
  d=128.

### Batched attention

- `qk_attn_batch(q, kv, n_kv0, n_tokens, mask, mask_stride, n_head, n_head_kv, head_dim,
  kq_scale, stride, k_base, v_base, out)` in `qphase2.cu`/`qkernels.h`: `n_tokens` query tokens at
  consecutive positions, token `t` attends to cells `0..n_kv0+t` with mask row `t*mask_stride`; one
  256-thread block per (head, token), scores in dynamic shared memory (limit
  `QK_ATTN_BATCH_MAX_KV = 8192`), float4 QK loads when `head_dim == 256`, 4-way unrolled V sum.
- Host shim `qk_h_attn_batch(slot, q, nq, kv, nkv, n_kv0, n_tokens, mask, nmask, mask_stride,
  n_head, n_head_kv, head_dim, kq_scale, kv_token_stride, k_base, v_base, out, nout, reset)` in
  `qshim2.c`: shares the per-layer device KV shadow with `qk_h_attn` and uploads new cells with one
  `cudaMemcpy2D` (also used by `qk_h_attn` now); capacity carries 25 % + 64 tokens of headroom so
  the prefill -> decode handoff does not reallocate. Blood wrapper: `cuda.gpu_attn_batch`.
- `attn_layer_batch` (prefill) and `attn_layer` (decode, `T = 1`) both use `gpu_attn_batch`;
  `test_phase2.cpp` has 9 new checks (41 total, 0 failures) and `attn_batch` benchmarks.
