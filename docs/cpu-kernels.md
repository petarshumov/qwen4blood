# CPU quantized GEMV kernels (`engine/cpukernels.blood`)

Pure Blood + `std.simd` kernels for the MoE CPU expert path (and the PLE IQ4_NL gather).
No FFI, no threads. Single-threaded row-by-row matvec. Files:

- `engine/cpukernels.blood` — kernels and activation quantizer.
- `engine/cpukernels_tests.blood` — 10 tests, fixture-driven + scalar reference.
- `engine/cpukernels_bench.blood` — `blood bench` benchmarks + `bench_report()`.

## Public API

```blood
pub struct Act {
    pub d: Vec<f32>,        // 1 f32 per 256-block: activation scale
    pub bsum32: Vec<f32>,   // 8 f32 per block: 32-element int8 sums (Q8_0 bias term)
    pub bsi: Vec<i16>,      // 16 i16 per block: 8 32-element sums + 8 zero pad (Q4_K/Q5_K/IQ4_XS min/bias terms)
    pub bsum16: Vec<f32>,   // 16 f32 per block: 16-element int8 sums (Q6_K scale-16 groups)
    pub qs: Vec<i8>,        // 256 i8 per block: sequential quantized activation
    pub qs_iq: Vec<i8>,     // 256 i8 per block: half-interleaved layout for IQ4_XS (see below)
}
pub fn quantize_act(x: [f32]) -> Act                 // x.len() must be a multiple of 256
pub fn quantize_act_into(x: [f32], mut act: Act)     // reuse buffers
pub fn act_blocks(a: Act) -> u64                     // number of 256-element blocks
```

`Act` is the Q8_K-style quantized activation vector for one token:

- `d[b]` — f32 scale for 256-element block `b` (== `1/iscale` == `-maxv/127`).
- `qs[b*256 + i]` — int8 quant of `x[b*256 + i]`, in `-127..127`, element order.
- `qs_iq[b*256 + k]` — the same int8 values in the `IQ4_XS` kernel's pairing order: per 64-element
  group `g` it holds `[sb(2g)[0..16], sb(2g+1)[0..16], sb(2g)[16..32], sb(2g+1)[16..32]]`, so one
  32-byte load is `[sub-block 2g first half | sub-block 2g+1 first half]`, matching the natural
  order of an `IQ4_XS` 32-byte nibble chunk. Costs one extra 256-byte copy per block in `quantize_act_into`.
- `bsum32[b*8 + j]` — f32 sum of the 32 int8 quants in sub-block `j` of block `b`.
- `bsi[b*16 + j]` — the same 8 sums as i16 (zero-padded to 16 lanes) so `i16x16.madd` can
  compute the Q4_K/Q5_K min term / IQ4_XS bias term as one `vpmaddwd`.
- `bsum16[b*16 + k]` — f32 sum of the 16 int8 quants at `qs[b*256 + 16k .. +16]`, used by Q6_K
  whose scales are per 16 elements.

Row kernels — raw GGUF quant row bytes + pre-quantized activation -> f32 dot:

```blood
pub fn dot_q4_k_act(row: [u8], act: Act) -> f32      // BLOCK_Q4_K = 144 B / 256 elems
pub fn dot_q5_k_act(row: [u8], act: Act) -> f32      // BLOCK_Q5_K = 176 B / 256 elems
pub fn dot_q6_k_act(row: [u8], act: Act) -> f32      // BLOCK_Q6_K = 210 B / 256 elems
pub fn dot_q8_0_act(row: [u8], act: Act) -> f32      // BLOCK_Q8_0 = 34 B / 32 elems
pub fn dot_iq4_xs_act(row: [u8], act: Act) -> f32    // BLOCK_IQ4_XS = 136 B / 256 elems
```

The same five with an f32 activation (quantizes `x` first; convenience for tests and
single-row use — do not call per row in a matvec):

```blood
pub fn dot_q4_k(row: [u8], x: [f32]) -> f32
pub fn dot_q5_k(row: [u8], x: [f32]) -> f32
pub fn dot_q6_k(row: [u8], x: [f32]) -> f32
pub fn dot_q8_0(row: [u8], x: [f32]) -> f32
pub fn dot_iq4_xs(row: [u8], x: [f32]) -> f32
```

Matvec over `nrows` contiguous rows (`w` is `nrows * row_bytes`, `y.len() >= nrows`):

```blood
pub fn matvec_q4_k_act(w: [u8], nrows: u64, act: Act, mut y: [f32])   // + _q5_k_act, _q6_k_act, _q8_0_act, _iq4_xs_act
pub fn matvec_q4_k(w: [u8], nrows: u64, x: [f32], mut y: [f32])       // + matvec_q5_k, matvec_q6_k, matvec_q8_0, matvec_iq4_xs
pub fn matvec_act(kind: u32, w: [u8], nrows: u64, act: Act, mut y: [f32]) -> bool
pub fn matvec(kind: u32, w: [u8], nrows: u64, x: [f32], mut y: [f32]) -> bool
```

`kind` is the GGML numeric type id (`GGML_Q8_0 = 8`, `GGML_Q4_K = 12`, `GGML_Q5_K = 13`,
`GGML_Q6_K = 14`, `GGML_IQ4_XS = 23`; `GGML_IQ4_NL = 20` is gather-only and returns `false`
from `matvec`). `row0`-offset matvecs are done by slicing `w[row0*row_bytes ..]` before the call.

IQ4_NL PLE gather — table rows are 128 elements = 4 blocks × 18 B = 72 B:

```blood
pub fn iq4_nl_dequant_row(row: [u8], mut out: [f32]) -> bool   // out.len() % 32 == 0, row.len() == out.len()/32*18
pub fn iq4_nl_gather(table: [u8], row_ids: [u64], mut out: [f32]) -> bool
                                                               // out.len() == row_ids.len()*128
```

Constants exported: `QK_K = 256`, `QK8_0 = QK4_NL = 32`, block sizes, GGML ids,
`IQ4_NL_ROW_ELEMS = 128`, `IQ4_NL_ROW_BYTES = 72`.

## Block layouts (from llama.cpp `ggml-common.h`)

| type | bytes/block | fields |
|---|---|---|
| Q8_0 | 34 | `d:f16` @0, `qs[32]:i8` @2 |
| Q4_K | 144 | `d:f16` @0, `dmin:f16` @2, `scales[12]` @4, `qs[128]` @16 |
| Q5_K | 176 | `d:f16` @0, `dmin:f16` @2, `scales[12]` @4, `qh[32]` @16, `qs[128]` @48 |
| Q6_K | 210 | `ql[128]` @0, `qh[64]` @128, `scales[16]:i8` @192, `d:f16` @208 |
| IQ4_XS | 136 | `d:f16` @0, `scales_h:u16` @2, `scales_l[4]` @4, `qs[128]` @8 |
| IQ4_NL | 18 | `d:f16` @0, `qs[16]` @2 |

Dequant math (identical to `ggml-quants.c` / `ggml-cpu/quants.c`):

- Q8_0: `y[i] = d * qs[i]`.
- Q4_K: 8 sub-blocks of 32; sub-block `j` has 6-bit `sc[j]`, 6-bit `m[j]` decoded from
  `scales[12]` via `get_scale_min_k4` (j<4: `sc=s[j]&63`, `m=s[j+4]&63`;
  j>=4: `sc=(s[j+4]&15)|((s[j-4]>>6)<<4)`, `m=(s[j+4]>>4)|((s[j]>>6)<<4)`).
  In each 32-byte `qs` chunk of a 64-element group, the low nibbles are the first 32
  elements (sub-block `2g`) and the high nibbles the next 32 (sub-block `2g+1`).
  `y = d*sc*q - dmin*m`.
- Q5_K: as Q4_K but the 5th bit comes from `qh[l]`; for group `g` the bit is `2g` for the
  low-nibble half and `2g+1` for the high-nibble half: `q = (raw & 15) | ((h & 1) << 4)`
  with `h = qh >> 2g` (and `(h >> 1) & 1` for the high half).
- Q6_K: 2 chunks of 128 elements. Chunk `c` has `ql[64c..]`, `qh[32c..]`, `scales[8c..8c+8]`.
  For `l` in 0..32 with `is = l/16`: four 32-element vectors `q1..q4` (elements `l`, `l+32`,
  `l+64`, `l+96`): `q1 = (ql[l]&15) | (((qh[l]>>0)&3)<<4)`, `q2 = (ql[l+32]&15) | (((qh[l]>>2)&3)<<4)`,
  `q3 = (ql[l]>>4) | (((qh[l]>>4)&3)<<4)`, `q4 = (ql[l+32]>>4) | (((qh[l]>>6)&3)<<4)`;
  values are `q - 32`; scales are `sc[8c + is + {0,2,4,6}]` — i.e. 16-element sub-blocks, scale
  index `k` (0..15) covers elements `16k..16k+16`. `y = d * sc[k] * (q - 32)`.
- IQ4_XS: 8 sub-blocks of 32; `ls = (scales_l[j/2]>>(4*(j%2)) & 15) |
  ((scales_h>>(2j))&3)<<4`, `dl = d*(ls-32)`. Each 16-byte `qs` group `j` holds 16 low
  nibbles (elements 0..15 of the sub-block) then 16 high nibbles (elements 16..31);
  values are from `kvalues_iq4nl = [-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]`.
- IQ4_NL: same table, `y[j]=d*val(qs[j]&15)`, `y[j+16]=d*val(qs[j]>>4)`.

## Algorithm

### 1. Activation quantization (Q8_K-style, once per token per matvec input)

Per 256-element block the reference `quantize_row_q8_K_ref` does:
`amax = max|x|`, keep the signed `maxv` that achieved it; `iscale = -127/maxv`;
`q = min(127, nearest_int(iscale*x))`; `d = 1/iscale`; plus 16-element sums (`bsums`).
We keep `bsum32` (8 f32), `bsi` (the same 8 as i16, padded to 16 lanes) and `bsum16`
(16 f32) because the kernels need 32-element sums (Q4_K/Q5_K/IQ4_XS/Q8_0) or 16-element sums
(Q6_K). Zero blocks yield `d = 0`, `qs = 0`, all sums 0. Rounding uses
`std.f32.round_ties_even`. Cost is O(K) per token (K = 2048 → 8 blocks), plus the `qs_iq`
copy (see API).

### 2. Instruction-count-driven design

The 7800X3D runs these kernels near the front-end / port limits, so the work since the
first version was mostly about *instructions per block* and per-row overhead:

1. **Block slicing to fold bounds checks.** `row[boff..boff + BLOCK_*]`, `qs[abase..abase + 256]`
   etc. have compile-time-known lengths, so every later `blk[k]` / `u8x32.load(blk, k)` with a
   constant `k` drops its `bounds_check` compare+branch. That alone took Q4_K 12.2 → 15.1 GB/s
   (native). The same slicing is applied to the activation arrays inside the block loop.
2. **`@inline(always)` on the row kernels.** `blood bench` calls `matvec_*_act`, which now
   inlines the row kernel, so masks / swizzle tables / constants are hoisted out of the row loop
   and the per-row prologue/epilogue disappears. Big win for K=512 shapes (2 blocks/row):
   Q8_0 14.1 → 18.5 GB/s, IQ4_XS 10.1 → 12.6 GB/s (native).
3. **Vector scale decode (Q4_K/Q5_K).** The 12 packed scale bytes are loaded once as a
   `u8x16` and all 16 6-bit values are produced with four `u8x16.swizzle` (`vpshufb`) plus
   shift/mask/ternlog ops (`k4_scale_bytes`) instead of ~50 scalar shift/mask/movzx
   instructions. LLVM turns the byte shifts into `vgf2p8affineqb` / `vpshufd` and folds the
   masks into `vpternlogq`. Scales are then extracted with `u8x16.lane(j)` + `vcvtsi2ss`.
4. **`i16x16.madd` for min/bias terms.** The min term `Σ_j m_j * bsum32_j` (Q4_K/Q5_K) and the
   IQ4_XS bias `Σ_j (ls_j-32) * bsum32_j` are one `vpmaddwd` against the padded `bsi` vector,
   converted with `vcvtdq2ps` and accumulated with one `f32x8` fma per block; the result is
   folded into the single horizontal reduce at the end of the row.
5. **IQ4_XS interleaved activation layout (`qs_iq`) and pair-spread scales.** The IQ4_XS weight
   nibble layout pairs two sub-blocks inside each 32-byte chunk (lanes 0..15 and 16..31).
   With `qs_iq` the two halves line up with contiguous 32-byte loads (`q0 = swizzle(tbl, raw&15)`,
   `q1 = swizzle(tbl, raw>>4)`), removing all `alignr`/mask/or index construction and every
   lane-crossing shuffle. The two sub-blocks' scales are spread into one vector via the `i16x16`
   scales (`vpshufd`/`vpmovsxwd`/`vcvtdq2ps`/`vmulps`/`vpermpd`), so one f32x8 fma covers both
   halves of the 32-element dot. IQ4_XS 12.6 → 15.1 GB/s (native), MoE layer 13.6 → 16.1 GB/s.
6. **Q6_K kernel.** 32-element `usdot` vectors per chunk with per-16-element scales spread by
   `spread_half` (`f32x8.from_array` of two `lane` broadcasts, lowered to `vpermd`), bias term
   `32 * Σ_k sc_k * bsum16_k` accumulated as one f32x8 fma per chunk (`bsum16`). The `-32`
   offset of the 6-bit quants and the `q^0x80`-free layout come straight from the dequant
   formula above. Q6_K runs at ~29.5 GB/s (native), the fastest kernel because 210 B/block
   amortizes the same per-block decode work over more bytes.
7. **`usdot` everywhere.** Every 32-element sub-block is one `u8x32.usdot` (`vpdpbusd ymm` on
   AVX-512 VNNI, widening multiply-add pairs on `x86-64-v3`). Two f32x8 accumulators per row
   (even/odd sub-blocks) break the FMA latency chain; one `f32x8.reduce_add` per row.

Things that were tried and reverted because they measured slower on the test machine:
2-row and 4-accumulator blocking (register pressure/scheduling cost more than the shared
activation loads saved; 2-row Q4_K went 15.1 → 13.5 GB/s native), integer `i32x8` scale
multiply (Blood's simd `*` does not lower to `vpmulld`), vector-built scale arrays via
`from_array`/`to_array` (stack round-trips), and `f32x8.lane` broadcasts of a packed scale
vector (2-3 uops each vs 1 `vcvtss2si`+`vbroadcastss`).

### 3. Block scale application and bias correction

Per-row formula (nb = 256-element blocks):

- Q4_K: `wd = d[b]*act.d[b]`, `wdmin = dmin[b]*act.d[b]`; for each 64-element group
  `g`: `acc0 += f32(usdot(raw & 15, a[2g])) * (wd*sc[2g])`,
  `acc1 += f32(usdot(raw >> 4, a[2g+1])) * (wd*sc[2g+1])`;
  minsum `+= f32(madd(m16, bsum_i16)) * wdmin`; result `reduce_add(acc0+acc1 - minsum)`.
- Q5_K: identical, with `qlo = (raw & 15) | ((h & 1) << 4)`, `qhi = (raw >> 4) | (((h >> 1) & 1) << 4)`,
  `h = qh >> 2g`.
- Q6_K: per chunk: `sv = [wd*sc[8c..8c+8]]` (from `i8x16.widen_i8` of the 16 scale bytes),
  `bias += sv * bsum16[8c..8c+8]`; four dots per chunk against `aq[c*128 + {0,32,64,96}]`,
  each scaled by `spread_half(sv, 2v, 2v+1)`; result `reduce_add(acc - 32*bias)`.
- Q8_0: `wu = raw ^ 0x80` (`w_u = w + 128`); per 32-block `acc += f32(usdot)* (d[b]*act.d[b])`,
  `bias += wd * 128 * bsum32[ib]`; result `reduce_add(acc0+acc1) - bias`.
- IQ4_XS: `bias = f32(madd(lsm16, bsum_i16)) * (wd*128)` where `lsm16 = ls16 - 32`;
  per 32-byte raw chunk: `q0 = swizzle(tbl, raw & 15)`, `q1 = swizzle(tbl, raw >> 4)`, dots
  against `aq_iq[g*64 ..]` and `aq_iq[g*64+32 ..]`, each scaled by `spread_pair(wd*lsm[2g], wd*lsm[2g+1])`;
  result `reduce_add(acc0+acc1 - bias)`.
- IQ4_NL gather is a straightforward table lookup (`iq4_nl_gather` → `iq4_nl_dequant_row`)
  using the same 16-entry table; it is scalar per element (memory-latency bound, 128
  elements per row) and intentionally does not use SIMD.

`spread_half` / `spread_pair` build `[a,a,a,a,b,b,b,b]` as `f32x8`; the scales decoder
`k4_scale_bytes` returns two `u8x16`: lanes 0..7 = `sc0..sc7`, lanes 0..7 = `m0..m7`
(other lanes zero) and `iq4_ls16` returns the eight IQ4_XS `ls` values as `i16x16` lanes 0..7.

## Correctness evidence

Reference fixtures: the Q4_K/Q5_K/Q8_0/IQ4_XS/IQ4_NL fixtures are the original ones generated
against `$LLAMA_DIR/build/bin/libggml.so` (commit de66854b3):
`ggml_quantize_chunk(type, W, Q, 0, nrows, k, NULL)` + `ggml_get_type_traits(type)->to_float`,
2 rows × K=512 (IQ4_NL 2 rows × 128), `y_ref = Σ to_float(Q)[i] * x[i]` in double, x =
`((i*37+11)%101-50)*0.03125 + ((i*13+7)%29-14)*0.015625`.

The Q6_K fixture (`CASE_Q6_K`, `yref_q6_k`) was generated the same way for this work: 2 rows
× K=512 of deterministic weights `W[r][i] = x[i] * g + 0.003*(((i*73+r*29)%7)-3)` with
`g = 0.9` (row 0) / `-1.1` (row 1) so the dequantized dot is large (y_ref = 391.1 / -477.7);
`ggml_quantize_chunk(GGML_TYPE_Q6_K, ...)` produced 840 bytes, `to_float` + dot with the
test's `x` produced `0x43c38f2e` / `0xc3eede9e`. 16-element `bsum16` halves are checked
against brute-force sums in `act_quantize`; `dot_q6_k_act` also agrees with an independent
f64 reference over the quantized activation (`ref_dot_q6_k`, tolerance 1e-4) and with the
llama.cpp dequant dot (tolerance 1%).

`blood test cpukernels_tests.blood --release` — 10/10 pass:

- `act_quantize` — `bsum32` equals brute-force sums of `qs`; block total matches; `bsum16`
  each 16-element sum and `bsum16[2j]+bsum16[2j+1] == bsum32[j]`; zero input gives zero
  `d/qs/bsum32/bsum16`.
- `q4_k_fixture`, `q5_k_fixture`, `q8_0_fixture`, `q6_k_fixture`, `iq4_xs_fixture`
  (2 rows × 512, both `_act` and f32 row entry points): vs the independent f64 scalar
  reference (max abs error ~1e-6, tolerance 1e-4 relative) and vs llama.cpp dequantized f32
  dot (tolerance 1%).
- `iq4_nl_dequant_and_gather` — `iq4_nl_dequant_row` output is bit-exact vs llama.cpp
  `to_float` for all 128 elements of row 0; `iq4_nl_gather` with ids `[1,0,1]` reproduces
  the rows; out-of-range id returns false.
- `matvec_kinds` — all five `matvec_*_act`, `matvec_*`, and the ggml-id dispatcher (including
  `14` for Q6_K) match per-row dots; unknown id returns false; zero activations produce zero.
- `multiblock_k2048` — fixtures repeated to K=2048 (8 blocks) for all five kinds, vs scalar
  reference (1e-4). Covers multi-block accumulation and block scaling.
- `report_bench` (tag `bench`) — prints `bench_report()`.

## Benchmarks (Ryzen 7 7800X3D, 2026-12-28)

Workloads in `engine/cpukernels_bench.blood`:

- `bench_q4k_2048x512`, `bench_q5k_2048x512`, `bench_q6k_2048x512`, `bench_q8k_2048x512`,
  `bench_iq4xs_2048x512`: one `matvec_*` over N=2048 rows × K=512 (2 blocks/row) of synthetic
  blocks (`fill_blocks`, fixed f16 d/dmin = 1.0/0.5); `matvec_*` includes activation
  quantization once per call.
- `bench_moe_layer8`: 8 experts × (2 × IQ4_XS 512×2048 gate/up + Q4_K 2048×512 down)
  = 13,631,488 B per token; per expert: two `matvec_iq4_xs`, elementwise product of the
  512 outputs, one `matvec_q4_k`; outputs accumulated.
- `bench_report()`: same two workloads with its own `std.perf.now_ns()` timing loop;
  run with `blood test cpukernels_tests.blood -k report_bench --release --show-output`.

`blood bench cpukernels_bench.blood` (median ns/iter, MB/s = 10^6 B/s):

| build | kernel (2048×512) | bytes | ns/iter | GB/s |
|---|---|---|---|---|
| default `x86-64-v3` (AVX2) | Q4_K | 589,824 | 61,966 | 9.52 |
| default | Q5_K | 720,896 | 77,552 | 9.30 |
| default | Q6_K | 860,160 | 64,843 | 13.27 |
| default | Q8_0 | 1,114,112 | 92,451 | 12.05 |
| default | IQ4_XS | 557,056 | 70,480 | 7.90 |
| default | 8-expert MoE layer | 13,631,488 | 1,584,993 | 8.60 |
| `BLOOD_CPU=native` (AVX-512 VNNI) | Q4_K | 589,824 | 32,247 | 18.29 |
| native | Q5_K | 720,896 | 38,881 | 18.54 |
| native | Q6_K | 860,160 | 29,110 | 29.55 |
| native | Q8_0 | 1,114,112 | 56,002 | 19.89 |
| native | IQ4_XS | 557,056 | 36,965 | 15.07 |
| native | 8-expert MoE layer | 13,631,488 | 847,650 | 16.08 |

Baseline before this work (docs history, same machine): Q4_K 2048×512 71,619 ns / 8.24 GB/s
(default) and 48,525 ns / 12.16 GB/s (native); 8-expert MoE layer 1,920,100 ns / 7.10 GB/s
(default) and 1,146,327 ns / 11.89 GB/s (native). The old benchmarks did not exist for
Q5_K/Q6_K/Q8_0/IQ4_XS individually.

Run-to-run variance is ±5-15 % (p95 often 10-30 % above median); the table is one
consistent batch, and repeats moved Q6_K native between 24.4 and 29.5 GB/s and Q4_K between
17.2 and 18.3 GB/s.

`report_bench` (`--release`) was not re-run after the last changes; its numbers track the
bench table above (it uses the same `matvec_*` functions).

Targets: Q8_0 (19.9 GB/s) and Q6_K (29.5 GB/s) reached the 20+ GB/s goal at native; Q4_K
(18.3), Q5_K (18.5) and IQ4_XS (15.1) are +50 %, +~55 % (from Q4_K baseline) and +~60 %
(native) but still below 20 GB/s single-thread. The remaining gap for Q4_K/Q5_K is the
8×(extract scale byte -> integer-to-f32 -> multiply by wd -> broadcast -> fma) sequence that
has no 2-halves trick (one scale per 32-element `usdot`).

## Engine effect at `--gpu-mb 0` (`blood run . --release -- gen --prompt "The capital of France is" -n 16 --greedy --gpu-mb 0 --stats`)

| build | gen 16 tokens | tok/s | greedy tokens |
|---|---|---|---|
| pre-SIMD baseline, default | 18,429 ms | 0.868 | 16/16 |
| pre-SIMD baseline, native | 19,588 ms | 0.817 | 16/16 |
| this work, default | 8,458 ms | 1.892 | 16/16 |
| this work, native | 7,097 ms | 2.254 | 16/16 |

`tests/parity.py --skip-tok --gen "blood run . --release -- gen --prompt {prompt} -n {n} --greedy --gpu-mb 0 --stats"`
→ `generation: OK`, `RESULT: PASS` (16/16 unchanged). Full `blood test --release` suite: 70/70;
with the default 30 s per-test timeout the model greedy test (`model_tests.blood`, full 16-token
decode) times out in the dev build — pre-existing.

**Q6_K wiring caveat:** `ops.matvec_quant` dispatches `.Q6_K` to the
SIMD kernel only when `x.len() >= 1024`, i.e. `output.weight` (K=2048, 1 GB, the dominant
cost: scalar dequant there alone is ~1.1 s/token). The 80 per-token `hc_attn_up`/`hc_ffn_up`
Q6_K matrices (K=256) stay on the scalar dequant+dot path. Reason: the 16-token greedy
fixture is decided by a razor-thin margin at step 5 (scalar path: 9564 = 16.677 vs 14898 =
16.643, Δ = 0.034, and llama.cpp's own prefill modes diverge there). The model amplifies
~1e-6 relative kernel rounding differences to ~0.1 abs logit shifts at step 0 (measured: mean
|Δlogit| 0.13 between the baseline and these kernels, max 0.9 — both agree on 16/16), and
routing the K=256 Q6_K matrices through the SIMD kernel flips step 5 to token 9338
(mean |Δlogit| from scalar path ~0.09, max 0.61 at step 0), so the fast path is gated to the
large-K output projection to keep parity 16/16. Per-row dot agreement between the Q6_K kernel
and the scalar path is 1e-6 relative on real `hc_attn_up` and `output.weight` rows with both
synthetic and real activations (checked in a scratch test), so this is rounding-amplification
sensitivity, not a layout bug. Dropping the `x.len() >= 1024` gate would give ~4.4 tok/s at
`--gpu-mb 0`, at the cost of the step-5 token flip.

## Not done / unverified

- Q4_K/Q5_K/IQ4_XS are below the 20 GB/s native target (18.3 / 18.5 / 15.1 GB/s); see above
  for where the remaining instructions are.
- 2-row/4-row blocking was attempted and measured slower on this machine (see §2); with a
  different compiler/LLVM version it may pay off, so it is not ruled out permanently.
- `report_bench` numbers were not refreshed after the final changes; the `blood bench` table
  above is current.
- Bench weights are synthetic, single-threaded, warm L2/L3 (matrix ≤ 13.6 MB); real model
  experts are 18 GB so the real path is DRAM-bound and won't reach these GB/s figures. No
  comparison against llama.cpp's own kernels was run.
- Activation quantization rounding matches the old `ops.act_prep` formula but was still not
  diffed bit-for-bit against llama.cpp's Q8_K quantizer.
- `quantize_act` ignores a trailing partial block if `x.len()` is not a multiple of 256
  (no error); all model K values are multiples of 256.
- `blood lint` on these files only reports `unwired_export` warnings (kernels are reached
  through `matvec_quant`/`matvec`/`matvec_act`, not by name).
