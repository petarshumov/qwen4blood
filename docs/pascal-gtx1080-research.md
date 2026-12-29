# GTX 1080 (GP104 / sm_61) optimization research

Compiled 2026-12-28. Sources: NVIDIA GTX 1080 white paper and Pascal Tuning Guide; llama.cpp
`de66854b3` source (its Pascal-specific paths); community sm_61 work (llamascal,
llama-cpp-sm61-optimizations, PascalForge, nvidia-gtx1080-sm61-ai-full-guide) read as data; and
measured numbers from `docs/cuda.md` and `docs/performance.md`.

Many items in the catalog and roadmap below were subsequently implemented; see
`docs/performance.md` and the per-subsystem docs (`docs/cuda.md`, `docs/dp4a.md`,
`docs/long-context.md`, `docs/moe.md`, `docs/mtp.md`) for the current state.

## 1. Hardware facts (GTX 1080, GP104-400, sm_61)

| property | value | implication for us |
|---|---|---|
| SMs | 20 | small grids matter: tail waves of blocks waste 5–20% |
| FP32 cores | 2560 (128/SM, 4 warp schedulers/SM) | 8.87 TFLOPS @ 1733 MHz boost |
| FP16 arithmetic | **1/64 rate** on GP104 (no tensor cores) | never use `__half`/`half2` math; storage only; `F2F` conversions are a known bottleneck |
| INT8 | **`__dp4a` 4-way dot native** (GP104 only, not GP100) | the main compute lever for quant GEMV/GEMM; 4 MACs/op at FP32-like rate |
| int→float | **quarter-rate I2F** | avoid per-element int→float casts in inner loops (magic-float trick) |
| shared memory | 96 KB/SM, **48 KB/block max** | blocks that need more than 48 KB do not launch; plan tiles around it |
| registers | 64 K/SM (256 KB), 255/thread | multi-column / tiled kernels hit occupancy cliffs; check spills (`-Xptxas -v`) |
| L2 | 2 MB | streaming weights (2 GB/token) get no reuse; 2 MB only helps within one op |
| L1 / tex | 48 KB per SM, read-only `__ldg` path | use `__ldg`/`ld.global.nc` for weights and `x` |
| DRAM | 8 GB GDDR5X, 256-bit, 320 GB/s spec | practical ceiling we measured: ~265 GB/s for a plain float4 kernel; ~200 GB/s for quant GEMV |
| PCIe | 3.0 x16 (~15.75 GB/s theoretical) | our pinned staging gets ~8.7 GB/s; keep per-token H2D/D2H minimal |
| CUDA | 12.4 works; **CUDA 13+ drops Pascal offline compile** | pin CUDA 12.x; build `-arch=sm_61` (SASS-only, no PTX needed) |
| Clocks | 1607 base / 1733 boost; throttles to ~1632 hot | long benchmarks drift ~5-10%; interleave A/B runs |
| Warps/SM | 64 warps (2048 threads) max; occupancy often limited by smem/regs in our kernels |

## 2. What llama.cpp does specifically for Pascal (from the de66854b3 source)

- **MMQ is the default matmul path on Pascal** ("no FP16 MMA on Pascal"): their quantized tiled dp4a GEMM
  (`MMQ_DP4A_MAX_BATCH_SIZE` up to 128 tokens) is used for prefill and even for MoE decode
  (`is_mul_mat_id` → "for MoE, mmq is faster even without native dp4a": `cc >= PASCAL && n_experts > 0`).
- **MMVQ has a dedicated `MMVQ_PARAMETERS_PASCAL_DP4A` table** selected for `DP4A <= cc < VOLTA`
  (sm_61/sm_62). Decode mat-vec is dp4a-based (int8 activations, Q8_1-style), not fp32-dequant.
- **Feature gates**: `fast_fp16_available(cc)` is false for cc 610; `fp16_mma_hardware_available` requires
  Volta+; `fast_bf16_hardware_available` requires Ampere+. So Pascal gets: fp32 math, dp4a int8 paths,
  and fp32 flash-attention accumulation.
- **Pascal tile config file** `mmq-config-pascal-dp4a.cuh` (I/J tiles); a merged PR showed `J=64` rows
  can use `I=128` for non-K quants (+8…18% prefill on a 1080 Ti) while K-quants regress at I=128
  (Q4_K −18.8%, Q5_K −31.2%, Q6_K −36.7%) — tile shapes must be measured per type.
- **convert.cu** gates Pascal specially (`__CUDA_ARCH__ >= 600`): fp16 conversion paths reworked for
  Pascal's slow conversions.

## 3. Community sm_61 work (measured claims, useful as expectations)

- **llamascal** (fork of llama.cpp, validated on P104-100 = same GP104 die, 8 GB, 140 W):
  cumulative vs stock upstream: **decode +32.4%** (29.63 → 39.24 tok/s), **prefill +18.9%** (pp512), and
  MTP serving 38.1 → 49.0 tok/s (+28.7%). Techniques: dedicated Pascal MMVQ parameter table with
  `vdr=8` wide (2× LDG.128) Q4_K/Q5_K vec-dots, `vdr=4` funnel-shift Q6_K, hoisted Q8_1 + magic-float
  across **fused gate+up projections**, single-warp `small_k` (K<2048) decode loops, `n=4` K-quant loops
  for K≥4096, **paired 8-byte LDG.64 q8_1 loads for multi-column** decode (n=2/3: −18…31% op latency),
  Pascal **dp4a MMQ** inner loops with the **IEEE-754 `0x4B000000` magic-float** int→float conversion and
  hoisted f32 scales, SM-aware `J=64` tail-wave tile guard, `float4` GDN kernels (their GatedDeltaNet),
  `half2 KV_tmp` for decode `ncols<=8` (only storage), lifted Pascal `gqa_limit`, and
  **MTP draft-vocab truncation** (`P104_MTP_DRAFT_VOCAB=65536` prefix slice of the draft LM head).
  Validation discipline: test-backend-ops + WikiText KLD gate (mean ≤ 0.0007) + ABBA + 3-card transfer.
- **llama-cpp-sm61-optimizations**: dedicated **dp4a sm_61 FlashAttention** (`D in {128,256}`, B=1..8,
  Q8_0/Q4_0/Q4_1 KV; compressed KV_smem staging; pure int8x4 dp4a on Q8_0 K; fp32 P·V accumulation),
  **sparse QSA mask compaction for ncols1 in {1,2,4,8}**: 3.19×–23.75× on 16K `kpool=4` masks, register-
  streamed `mul_mat_q_few_dp4a` (zero smem, `__launch_bounds__(128,4)`) dispatched only at **B ≥ 7–8**
  (coalesced MMVQ wins for B=2..5 by 17–33%), lop3 unpackers. Gains: +31.8…38.6% at pp=2 @ d=16K,
  +24.7% pp=8, decode tg 4.9–8% (mostly long-context KV path). 0 spills across all kernels, KLD 0.
- **nvidia-gtx1080-sm61-ai-full-guide** (GTX 1080, CUDA 12.4):
  - **CUDA graphs on Pascal** (enable below Volta, gate to CC_DP4A): MoE decode **+27…+75%**
    (granite-3.1-3b +27-75%, Ling-3.0-tiny MoE +48%, dense 9B only +5.6%), **Qwen4-35B-A3B on the 1080
    +21% (IQ3_XXS) / +17% (IQ2_S)** with experts partly in VRAM; prefill unchanged; outputs identical.
    "Decoding on this card is launch-bound" for small MoE models. The gain follows graph node count; the
    2024 regression that gated Pascal off was measured on a dense model only.
  - KV cache **f16 instead of q8_0: +13.6%** at 49k context (q8_0 was converted to f16 per attention call
    on Pascal, ~3 ms/step).
  - build `-DCMAKE_CUDA_ARCHITECTURES=61-real`: +4.6% and 7.7× smaller library (SASS only, no PTX JIT).
  - prefill `ub` sweet spot 1024 (2048 costs +534 MiB for +0.4%); slot-erase housekeeping 2× (llama-only).
  - Their profiling note: mat-vec stays ~65% of the cycle at ~145 GB/s — **instruction/occupancy bound,
    not bandwidth bound**, matching our own findings.
- **PascalForge**: native Q8_0 FlashAttention without per-layer Q8→F16 scratch, Q4_0 MMQ/MoE tuning,
  CUDA graphs; reports +37.7% prompt time / +61% decode on their workloads.

## 4. Where the engine stood when this research was compiled (historical)

Status note: this section records the engine before the dp4a, tiled-attention, GDN and MoE work;
current numbers are in `docs/performance.md`.

- Kernel set: warp-per-row GEMV, 8 warps/CTA, per-warp shared staging of quant blocks, fp32 dequant-dot
  (no activation quantization on GPU). Measured: quant GEMV 138–205 GB/s, fp32 220–264 GB/s (≈69–82% of
  the 320 GB/s peak; practical float4 ceiling ~265 GB/s). 124 + 34 correctness checks green.
- GPU work per token: ~2.05 GB dense uploads at auto budget; an early profile counted **403 GPU calls and
  19.1 ms/token of GPU wall** (launch+sync 16 ms, D2H 2.5, H2D 0.7) with effective 126 GB/s.
- After threads + batched prefill + GPU GDN/attn kernels + pinned staging: decode 58 ms/token,
  prefill 69 ms/token, 12.5 tok/s at full offload (8 GB free), 7–8 tok/s with qwen4 resident.
- GPU-side extras: qk_gdn_step 13.6 µs/layer (~300 GB/s), qk_attn_token 403 µs/layer at n_kv=2048
  (20.9 GB/s — poor), rmsnorm/l2norm/rope kernels exist but are not wired (round-trip cost).
- CPU side: 16-thread MoE experts DRAM-bound (~559 MB/token); `BLOOD_THREADS=8` slightly faster than 16.
- No CUDA graphs, no dp4a, no streams/overlap, fp32 KV shadow on GPU (no conversion cost).

## 5. Improvement catalog (what we can still do)

### A. GEMV / GEMM kernels (Pascal-specific instruction work)

A1. **dp4a activation-quantized GEMV (mmvq-style)** for GPU-resident dense mats and expert slices:
    quantize Q8_1 per 32 (or per block, like the CPU path), then `__dp4a` over groups of 4 int8.
    Removes the per-element fp32 dequant+FMA chain; expected to move quant GEMV from ~140–205 GB/s
    toward the 220–260 GB/s the fp32 kernels already reach. Keep fp32-exact path as default until the
    greedy/KLD gate approves (our parity gate: gpu-mb 0 oracle + GPU path sanity).
A2. **Magic-float int→float (`0x4B000000`) and hoisted f32 scales** in K-quant inner loops (Pascal
    I2F is quarter rate); hoist the scale loads out of the per-element loop; precompute per-block
    scale×activation products in registers.
A3. **Wide loads**: `vdr=8` (2×LDG.128) for Q4_K/Q5_K; funnel-shift Q6_K; `__ldg` / ld.global.nc on
    all weight and x loads; test `-Xptxas -dlcm=cg` (L1 bypass for streaming weights).
A4. **Multi-column kernels (B=2..8)**: paired LDG.64 `q8_1` activation loads for n=2/3 (community
    −18…31% op latency); our MTP/verification path lives at B=2..8. Keep B=1 MMVQ-class for decode.
A5. **Small-N shapes**: split-K or 2-rows-per-warp for tiny outputs (router 256 rows, hc 260×8192,
    gate_inp_shexp) so the 20 SMs are not left idle by 32-CTA grids.
A6. **Gate+up fusion**: for MoE experts gate+up are separate tensors read per token; a fused launch
    sharing the quantized activation halves activation loads and launches; llamascal also fuses gate+up
    FFN projections this way.
A7. **Tuning harness**: widen the existing cuda/test_kernels.cpp bench to sweep warps/CTA, rows/warp,
    split-K, launch bounds, and record spills (`-Xptxas -v`); require 0 new spills per change.

### B. Launch structure (the biggest remaining fat)

B1. **Cut the ~400 GPU round-trips per token.** Our qshim does H2D x → kernel → D2H y → sync per gemv.
    Options in order of effort:
    (i) fuse chains that stay on GPU: hc_mix = rmsnorm→down→silu→up→sigmoid→mix can be 1–2 kernels
        instead of 6 gemv+CPU steps;
    (ii) keep small vectors (norms, x activations) resident in a device scratch buffer and only copy
        final layer outputs back when the CPU truly needs them;
    (iii) CUDA graph capture of the shape-stable per-token GPU sequence once (i)/(ii) shrink host
        interleaving. Pascal community data says graphs can give +20-75% on MoE decode when launch-bound
        (our 19 ms/token GPU overhead is a similar target).
B2. **Overlap GPU dense work with CPU expert work**: during moe_ffn the 8 routed experts run on CPU
    while the GPU is idle; the shared expert and next-layer hc mixes are independent of the routed
    expert result. Needs an async gemv API (launch on a stream, wait later) + one stream for GPU work.
    Expected to hide most of the ~2.5 ms/token shared-expert + hc GPU time (plus any leftover dense).
B3. **Reduce host-side overhead** in Blood: fewer allocations, avoid per-call closures;
    community measured 1.86 ms host of a 31 ms step in llama.cpp; ours is likely larger and mostly
    hidden inside syncs (can be exposed by a profile).
B4. **Persistent kernel** (single launch per token, work queue in device memory): the endgame if
    graphs+fusions are not enough; very invasive, keep as a P2 idea.

### C. Attention path

C1. **dp4a Q8_0 KV flash attention** (community: sm_61 `flash_attn_ext_dp4a_sm61`, fp32 P·V accumulate
    to dodge 1/64 fp16) — only relevant once KV is quantized; with f32 KV our attention is limited by
    reading 8 MB KV per layer at 20.9 GB/s (403 µs @ 2K).
C2. **Tile/occupancy**: qk_attn_token currently ~20 GB/s; a flash-style streaming kernel over KV cells
    should reach 100-200 GB/s → 2K attention ~40-80 µs/layer (currently 403).
C3. **Sparse QSA mask compaction** (community: 3.19–23.75× at 16K kpool=4): our indexer picks top-512
    blocks + tail; a device-side compaction of allowed cells (instead of walking dense masks) is the same
    exercise; matters at long context only.
C4. **KV dtype**: our GPU KV shadow is f32 (no conversion cost). If PCIe/KV memory becomes a factor,
    test f16 storage (halves bytes, conversion cheap once per token) — do not use q8_0 on Pascal for
    attention unless the kernel reads Q8 directly (community found q8_0→f16 conversion costs +13.6%).
C5. **Batched prefill attention**: use batched kernel for T tokens instead of per-token attention loops
    (with causal masking); combine with (C2).

### D. Data placement and VRAM

D1. **Expert offload into VRAM**: dense 2.05 GB + ~4 GB of expert tensors at the
    auto budget (8 GB free). Each layer's experts = ~435 MB for all 256; only 8 used per token, so the
    gain is per-layer CPU work moved to GPU (150 GB/s GPU vs ~60 GB/s CPU threads).
D2. **Router F32 on GPU or f32x8 SIMD**; static norm caches.
D3. **MTP draft-vocab truncation**: draft head lm-head only over a 64K prefix (community P104 trick) —
    applies to our mtp_forward's output projection (248320 → 65536 rows); cuts MTP step cost ~3-4×.
D4. **Upload ordering & budgets**: keep `output.weight` first, then biggest dense mats; auto budget =
    free − 512 MB already; re-tune after expert offload lands.
D5. **L2 is 2 MB** — don't chase L2 persistence tricks, weights stream. Keep hot small vectors (x, KV
    of current step, norms) in shared or device scratch where possible (B1).

### E. Numeric / quality gates for Pascal changes

E1. Every kernel change: run `cuda/test_kernels` + `test_phase2` (must stay 0 failures), then
    `tests/parity.py` (gpu-mb 0 16/16 vs seq oracle) and GPU-path 16/16 on the France prompt.
E2. Track greedy-drift explicitly: near-tie tokens flip at 1e-6 scale shifts (we saw step-5 margin 0.034
    logits). Record whichever trajectory a change lands on; do not treat trajectory changes as bugs if
    logits cosine/tolerance agree.
E3. Check register spills with `-Xptxas -v` for every kernel build; 0 new spills is the standard the
    community used.
E4. Thermal/clock drift: interleave baseline vs candidate runs (ABBA); the card throttles ~1632 from 1733.

### F. Build / environment

F1. Keep `-arch=sm_61` (SASS-only). CUDA must stay 12.x (13 drops Pascal). No fast-math flags (quality).
F2. Test ptxas flags: `-dlcm=cg` (L1 bypass for streams), `-maxrregcount` if occupancy suffers.
F3. `cudaFuncSetAttribute` shared-memory carveout if a kernel wants >48 KB dynamic (still ≤48 KB/block!).
F4. `nvidia-smi -pm 1` (persistence) is harmless; clock locking not necessary (thermal throttling is the
    real ceiling).

## 6. Priority roadmap (impact vs effort)

| # | item | expected gain (our engine) | effort | notes |
|---|---|---|---|---|
| 1 | CUDA graphs / fused GPU chains (B1) | up to 10–25% decode (19 ms/tok GPU wall in early profile) | high | biggest single remaining item |
| 2 | dp4a mmvq-style GEMV + magic-float/hoisted scales (A1–A3) | +20–40% of GPU GEMV time (~16 ms/tok) | medium | keep fp32 path until gate passes |
| 3 | VRAM expert offload (D1) | 10–25% decode | low-medium | budget 2.4–6.1 GB |
| 4 | Router + norms cache + alloc cuts | ~15–25 ms/tok total | low | |
| 5 | Attention flash/dp4a + mask compaction (C1–C3) | long-context only (403 µs/layer @2K at the time) | medium | |
| 6 | MTP batched verify + draft vocab truncation (D3) | speculative 1.2–1.8× if verify batched | high | |
| 7 | Multi-column + small-N kernels (A4/A5) | verify/small-matrix spans | medium | after B4 |
| 8 | GPU/CPU overlap with streams (B2) | a few ms/tok | medium | needs async qshim API |
| 9 | Prefill batched experts + dp4a MMQ tiles (A1/A6) | prefill +20–40% | medium-high | |
| 10 | Kernel micro-tuning sweep (A7/F2) | 2–8% per kernel type | low | harness exists |

## 7. References

- NVIDIA GeForce GTX 1080 whitepaper; NVIDIA Pascal Tuning Guide (docs.nvidia.com/cuda/pascal-tuning-guide).
- techpowerup.com/gpu-specs/geforce-gtx-1080.c2839 (clocks, SMs, L2).
- llama.cpp de66854b3 on the GPU host: ggml/src/ggml-cuda/{mmvq.cu,mmq.cu,common.cuh,common-arch.cuh,convert.cu,
  mmq-config-pascal-dp4a.cuh}.
- github.com/average-user-887/llamascal (Pascal MMVQ/MMQ/FA/GDN kernels, P104-100 +18.9% pp512, +32.4%
  decode, MTP draft vocab truncation, magic-float dp4a MMQ, paired LDG.64 multi-column MMVQ).
- github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations (dp4a FlashAttention sm_61, sparse QSA mask
  compaction 3.19–23.75×, mul_mat_q_few_dp4a crossover at B≥7–8, lop3 unpackers).
- github.com/Cerset/PascalForge (native Q8_0 FlashAttention, CUDA graphs).
- github.com/ArtyomITA/nvidia-gtx1080-sm61-ai-full-guide (CUDA graphs on Pascal +27…+75% MoE decode,
  Qwen4-35B-A3B on GTX 1080 +17–21% graphs; f16 KV +13.6%; 61-real builds).
- github.com/ggml-org/llama.cpp PR #31352 (Pascal DP4A MMQ I=128 J=64 tile; K-quants regress at I=128).
- Our own: `docs/cuda.md`, `docs/dp4a.md`, `docs/long-context.md`, `docs/performance.md`.
