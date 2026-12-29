# Performance

Authoritative performance numbers for the current engine (default build and native build), the
decode/prefill phase profile, the VRAM budget, the bandwidth floor analysis, and a short
history of the optimization milestones.

## Test machine and builds

- CPU: Ryzen 7 7800X3D (8 cores / 16 threads, AVX-512, VNNI), 32 GB DDR5 (measured cold-DRAM
  probe ~54.6 GB/s at 16 threads).
- GPU: NVIDIA GTX 1080 8 GB (GP104, sm_61), CUDA 12.4, driver 580.196.07; ~320 GB/s spec
  bandwidth, ~265 GB/s float4 ceiling, ~195-241 GB/s for the dp4a kernels on large shapes.
- Model: Qwen4-35B-A3B, UD-IQ4_XS GGUF (2 shards, 912 tensors, 32,025,533,952 bytes).
- `blood` 0.0.23. Two builds are reported:
  - **default**: `blood build qwen4blood.main -o qwen4blood` (x86-64-v3, AVX2 codegen).
  - **native**: `scripts/build-native.sh` (`BLOOD_CPU=native`, AVX-512 codegen) run via
    `scripts/run-native.sh` (glibc hugetlb, `BLOOD_THREADS=8`, pinned to CPUs 0-7).
- Workload `gen16`: `gen --prompt "The capital of France is" -n 16 --greedy --no-lookup --stats`
  (5-token prompt, 1 batched prefill + 15 decode steps + 16 samples). Long-context prompts are
  `tests/prompts/p<nt>.txt`.
- All GPU runs were serialized with `flock /tmp/qwen4blood-gpu.lock`; the reference llama-server
  was stopped. Run-to-run spread on a shared development host is roughly +/-5-10 %; the ranges
  below are observed min-max.

## Current numbers

### Short prompt (gen16) and prefill scaling

| configuration | default build | native build |
|---|---:|---:|
| gen16 (5-token prompt), auto budget | **572-585 ms** (prefill 155 ms, decode 413-426 ms = 25.8-26.6 ms/tok) | **503-548 ms** (prefill 104-114 ms, decode 392-404 ms = 24.5-25.3 ms/tok) |
| p64 prefill | 891 ms | 700 ms |
| p256 prefill | 3046 ms | 2531 ms |
| `--gpu-mb 0` gen16 (CPU only) | 1.53 s (1526 ms) | - |

The `--gpu-mb 0` CPU path is gated by the 16-thread scalar/SIMD kernels; see
`docs/cpu-kernels.md` and `docs/threads.md`.

### Long context (default build, auto budget)

| prompt tokens | prefill | prefill throughput | decode |
|---:|---:|---:|---:|
| 512 | 5.95 s | 86 tok/s | - |
| 1024 | 13.07 s | 78 tok/s | - |
| 2052 | 26.84 s | 76 tok/s | 18.5 ms/tok |
| 4096 | 55.12 s | 74 tok/s | 22.9 ms/tok |
| 8192 | 109.94 s | 74.5 tok/s | 28.3 ms/tok |

The usable maximum context is **8192 tokens** (`QK_ATTN_BATCH_MAX_KV` in the attention kernels;
longer prompts fall back to the per-token CPU path). The p8192 test uses 8188 prompt tokens + 4
generated tokens = exactly 8192; prefill scales linearly from p4096 (55.1 s -> 109.9 s, 74.5
tok/s) and the GPU returns to 129 MiB used afterwards. The 214-token quality gate also passes at
the auto budget (see `docs/kld-eval.md`).

### Default decode path details

- Greedy `gen` and greedy `serve` use the prompt-lookup speculative path by default
  (`--lookup-k 6`, `docs/mtp.md` for MTP). On repetitive prompts lookup saves 4-10 % wall time
  (paired medians; 7-13 accepted draft tokens of 16 on fox/echo/code/list prompts); on
  non-repetitive prompts it takes 0 rounds and 15 fallback steps with no measurable cost (draft
  scan 0.001-0.008 ms per generation). `--no-lookup` gives the plain sequential path used for
  the benchmark numbers above.
- `--mtp` (block 40 speculative decoding) is implemented and opt-in; on the default build it is
  slower than sequential decode (+2.5 to +5 %) and the greedy lookup default beats it on
  repetitive prompts, so it stays off by default and the defaults (k=4, vocab 65536, gate 1.5,
  2-strike fallback) are unchanged. See `docs/mtp.md`.

## VRAM budget and auto selection

`--gpu-mb` is in MiB; when omitted the engine uses an automatic budget (`gpu_auto_bytes`):
`cudaMemGetInfo` free bytes minus `GPU_AUTO_HEADROOM_MB` = 1280 MiB (raised from 768 MiB to
protect long-context KV slots), capped at `GPU_AUTO_CAP_MB` = 7200 MiB. On an idle 8 GB card this uploads **10 expert layers**:
6,504,304,640 B (6.20 GiB / 6.50 GB). Each complete expert layer is 436,207,616 B (416 MiB).

| budget | bytes | MiB | contents |
|---|---:|---:|---|
| 0 | 0 | 0 | CPU only |
| 2400 | 2,142,228,480 | 2043.0 | dense candidate set (attn/SSM/hc/sheexp/PLE/router/head_hc); all 40 expert layers on CPU |
| 4096 | 3,887,058,944 | 3707.0 | dense + 4 complete expert layers |
| 6144 | 6,068,097,024 | 5787.0 | dense + 9 expert layers |
| auto (7972 MiB free) | 6,504,304,640 | 6203.0 | dense + 10 expert layers |
| 7200 explicit | 7,376,719,872 | 7035.0 | dense + 12 expert layers |

The numeric fallback field for `--gpu-mb` is 768 MiB, but 768 is not the default: omitting the
flag selects auto. Explicit `--gpu-mb 7200` at 12 layers leaves too little VRAM for long-context
KV slots; auto's 10 layers with 1280 MiB headroom is the supported long-context configuration.

## Decode phase profile (native build, ms per `forward_token`)

Instrumented native build, auto vs `--gpu-mb 2400`, `--no-lookup`; 15 decode forwards:

| phase | 2400 MB | auto | 2400 % | auto % |
|---|---:|---:|---:|---:|
| embedding | 0.005 | 0.005 | 0.0 % | 0.0 % |
| PLE (layer 1) | 0.353 | 0.350 | 1.2 % | 1.3 % |
| hc mixes (2 x mix + 2 x combine) | 4.886 | 4.865 | 16.6 % | 17.5 % |
| GDN layers (30) | 5.680 | 5.672 | 19.3 % | 20.5 % |
| QSA attention layers (10) | 2.214 | 2.204 | 7.5 % | 8.0 % |
| MoE routing | 1.157 | 1.156 | 3.9 % | 4.2 % |
| routed expert matvecs (CPU) | 12.568 | 9.623 | 42.6 % | 34.7 % |
| GPU fused MoE layers (10 at auto) | 0.000 | 1.320 | 0.0 % | 4.8 % |
| shared expert (async launch + wait) | 0.479 | 0.380 | 1.6 % | 1.4 % |
| output head hc mix | 0.063 | 0.065 | 0.2 % | 0.2 % |
| output head matvec (`output.weight`, Q6_K) | 1.941 | 1.942 | 6.6 % | 7.0 % |
| sampler (15 calls) | 0.152 | 0.161 | 0.5 % | 0.6 % |
| **sum of phases** | **29.498** | **27.742** | | |
| `fwd_wall` (decode) | 29.468 | 27.723 | | |
| `decode_ms / 16` | 27.778 | 26.151 | | |

Decode is dominated by the routed MoE expert matvecs (42.6 % at 2400, 34.7 % at auto), then
GDN (19-20 %) and hc mixes (17 %). Auto moves 10 of the 40 expert layers to the GPU: those 10
layers cost 1.32 ms/forward on GPU vs ~3.26 ms on CPU, a ~1.9 ms/forward decode saving.

Sub-phase notes (auto decode): GDN = prep 1.12 ms (attn_qkv_gate Q5_K + beta/alpha + conv/l2n)
+ finished device tail 4.53 ms (step + gate + ssm_out Q8_0 + sync); hc = 4.81 ms over 81 fused
`qk_h_hc_mix_q8` calls (80 layer mixes + head mix) plus combine 0.05 ms; QSA = 2.02 ms over 10
fused `qk_h_attn_layer` calls + 0.18 ms indexer; routing = 1.03 ms (40 F32 router GEMVs) + 0.13
ms top-k; output head = 1.94 ms Q6_K matvec + 0.06 ms head hc; pipeline total GPU host calls
per auto decode step: 276 (2400: 286).

## Prefill phase profile (`forward_batch`)

Steady-state prefill is ~10.0-11.1 ms/token at 2400 and ~10.6-11.9 ms/token at auto for 64/256
prompt tokens. Per-token phase shares (auto, p64/p256): routed experts 4.4-5.3 ms, GDN ~3.0 ms,
hc ~1.6 ms, QSA ~0.75 ms, shared expert ~0.41 ms, routing ~0.27 ms, PLE ~0.17 ms. The 5-token
prompt is a single cold batch (~115 ms, ~23 ms/token) and pays thread-pool startup and cold
caches; small-nt prefill tuning is described in `docs/prefill.md`. At auto, GPU-resident expert
layers add grouped batch GEMVs (15.7k calls at p256) plus nv==1 fused MoE calls; the trade is
~0.8 ms/token of prefill for the ~1.9 ms/forward decode gain. GPU attention uses the tiled
flash-prefill and split-K decode kernels (q8 KV shadow) in `docs/long-context.md`.

## First-principles floor (bytes per decoded token)

- Dense set read every token: ~2.14 GB (output head 417 MB Q6_K, GDN qkv_gate ~520 MB Q5_K,
  ssm_out ~267 MB Q8_0, hc tensors ~360 MB, attention tensors, 82 MB F32 routers, 68 MB shared
  experts, norms).
- Routed experts: 8 experts/layer x 1.70 MB = 13.6 MB/layer = 546 MB over 40 layers. At auto
  (10 GPU expert layers) ~137 MB is read from VRAM and ~409 MB from CPU DRAM.

So per token the GPU reads ~2.3 GB and the CPU reads ~0.4 GB. At practical bandwidths
(~210 GB/s GPU, ~54.6 GB/s DRAM) the zero-overhead serial floor is ~10.9 + ~7.5 = ~18 ms/token;
the measured native decode is 24.5-25.3 ms/token. The remaining gap is GPU call/kernel
efficiency (small-N shapes, per-call overhead, fused-chain gaps) and GDN/hc/QSA per-layer
host work. CPU experts are already within ~15 % of the DRAM probe. That is why the current
budget spends GPU time on dense tensors and 10 expert layers, keeps 30 expert layers on CPU,
and overlaps the shared expert with the CPU experts (`docs/moe.md`).

## Optimization milestones

Approximate best-observed gen16 wall time (5-token prompt, 16 greedy tokens) as the engine
evolved; each step is documented in the corresponding subsystem doc.

| stage | gen16 | main changes |
|---|---:|---|
| scalar reference | 62.7 s | scalar Blood forward, one token per call |
| SIMD + threads | 20.2 s | CPU quantized GEMV kernels (`docs/cpu-kernels.md`), `std.tasks` pool (`docs/threads.md`) |
| first GPU offload | 7.9 s | sm_61 GEMV library, dense tensors in VRAM (`docs/cuda.md`) |
| GPU GDN/attention + batched prefill | 1.28 s | phase-2 GPU kernels (`docs/cuda.md`), `forward_batch` (`docs/prefill.md`) |
| fused GPU MoE + device GDN tail | 0.93 s | `qk_h_moe_ffn_q8`, GDN device tail (`docs/moe.md`, `docs/gdn.md`) |
| batch kernels, small-nt prefill, async shared expert | 0.82 s | multi-column dp4a (`docs/dp4a.md`), prefill fixes, shared-expert overlap (`docs/moe.md`) |
| GDN beta, tiled attention, grouped nv=8 prefill, hc kernels | ~0.57 s default / ~0.50-0.55 s native | `docs/gdn.md`, `docs/long-context.md`, `docs/moe.md`, `docs/hc-kernels.md` |

## Quality gates accompanying the performance numbers

- `blood test --release`: **70/70**.
- CUDA: `test_kernels` failures=0, `test_phase2` **60 checks**/0 failures, `test_dp4a` PASS.
- `scripts/regress.sh`: greedy `--gpu-mb 0` 16/16 vs the sequential oracle; KLD gate PASS
  (llama5 0.0183, cpu5 0, gpu5 17/17 mean 0.0166 last 0.0328, gpu214[2400] mean 0.0334 pos0
  0.391 last 0.0006, gpu214[auto] mean 0.0415 pos0 0.510 last 0.0005). Auto greedy ids = oracle
  16/16.
- See `docs/kld-eval.md` for the metric definitions and gate thresholds.

## Measurement harness

- `tools/bench.py` (through `scripts/bench.sh`) runs generation/eval matrices on the GPU host and
  records `gen_ms`, `prefill_ms`, `decode_ms`, ids and `gpu_bytes` per budget.
- `scripts/regress.sh` runs the tokenizer/greedy/KLD gates (see `docs/kld-eval.md`).
- `scripts/bench-lc.sh` runs the long-context prompt matrix.
- `scripts/build-native.sh` / `scripts/run-native.sh` build and run the native (AVX-512,
  hugetlb, 8 pinned threads) binary.
- Prompts used: `tests/prompts/p64.txt`, `p256.txt`, `p512.txt`, `p1024.txt`, `p2052.txt`,
  `p4096.txt`, `p8192.txt`; gen16 uses the inline prompt `The capital of France is`.

## Caveats

- Timings are single/paired runs on a shared host; absolute numbers drift by a few percent and
  short-prompt comparisons are best made from interleaved A/B runs. Ranges above are observed
  min-max across the reported runs.
- Profile tables are from an instrumented native build (timer overhead ~0.3 % over `fwd_wall`);
  the clean bench rows use the plain native binary with `run-native.sh` tuning.
- Serve, MTP and lookup paths were not phase-profiled; all profile runs used `--no-lookup`.
- `--gpu-mb 4096/6144/7200` were benchmarked but not individually phase-profiled.
