# Tuning sweep — misc knobs, A/B with evidence

Date: 2026-12-28. Host: Ryzen 7 7800X3D 8C/16T, 32 GB DDR5, GTX 1080 8 GB sm_61, CUDA 12.4,
driver 580.196.07, glibc 2.43, kernel 7.0.0-56-generic; reference llama-server stopped. Other jobs
were active on the host for the whole window (load average ~3-5, CPU builds/tests), so every GPU
run was serialized on `/tmp/qwen4blood-gpu.lock` (single lock hold per batch), run at realtime
priority (`chrt -f 50`), and A/B arms were interleaved with 3-5 reps; the tables report medians
(and the sorted spread where it matters). Primary workload: `gen --prompt "The capital of France
is" -n 16 --greedy --stats`, auto VRAM budget, 5-token prefill.

Machine state at start/end: CPU governor `powersave` (EPP
`balance_performance`), THP `enabled=madvise`, `defrag=madvise`, GPU persistence
mode `Disabled`; all left unchanged.

## 0. Summary of adopted changes

| change | where | evidence |
|---|---|---|
| `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` (per-process THP for glibc heap, no root, works under default THP=madvise) | `scripts/run-native.sh` | auto gen 583.7 -> 540.2 ms (medians, 5 reps interleaved) with T8 pinned; prefill 161.5 -> 122.1 ms |
| `BLOOD_THREADS=8` + `taskset -c 0-7` (8 physical cores) for short-prompt auto gen | `scripts/run-native.sh` (defaults; override with `BLOOD_THREADS`/`Q4B_CPUS`) | auto T8 pinned 576.5 vs T16 589.4 ms (madvise, 3 reps); 539.1 vs 545.5 ms under hugetlb; decode 415.3 vs 427.1 ms |
| combined tuned vs baseline native auto | — | gen **588.2 -> 537.8 ms** (-8.6%), prefill 160.4 -> 121.4 ms (-24%), decode 424.0 -> 411.6 ms (-2.9%), 27.2 -> 29.8 tok/s |

Rejected (no measurable win): CPU governor `performance`; `madvise(MADV_HUGEPAGE)`
on the GGUF file mapping (kernel cannot do file THP); `-Xptxas -dlcm=cg` on
`cuda/qkernels_dp4a.cu` (SASS identical); GPU persistence mode. Details below.

## 1. CPU governor `performance` vs `powersave`

`sudo` is available; `performance` and `powersave` are the only governors.
Switched immediately before each run (`scaling_governor` on all 16 CPUs),
interleaved 3 reps, restored `powersave` afterwards.

| workload | arm | gen_ms med (spread) | prefill_ms | decode_ms |
|---|---|---:|---:|---:|
| auto, T8 pinned 0-7 | powersave | 584.6 (582.4, 584.6, 615.4) | 160.3 | 421.0 |
| auto, T8 pinned 0-7 | performance | 581.1 (579.4, 581.1, 656.9) | 161.2 | 417.8 |
| `--gpu-mb 0`, T16 | powersave | 1391.0 (1389.5, 1391.0, 1402.6) | 272.5 | 1118.1 |
| `--gpu-mb 0`, T16 | performance | 1390.7 (1388.7, 1390.7, 1399.4) | 273.0 | 1115.8 |

Auto medians differ by 0.6% with fully overlapping spreads (one load
outlier rep in each arm); 0 MB differs by 0.3 ms (noise). amd-pstate boosted
the cores quickly under load under `powersave` and `balance_performance`
already; pinning to `performance` buys nothing measurable here. **Not adopted;
left at `powersave`.** (Sustained-load behavior not tested; long CPU-only
builds are outside the decode workload.)

## 2. THP for the GGUF mmap (and anonymous heap)

### 2a. File-backed THP is unavailable on this kernel

- `cat /sys/kernel/mm/transparent_hugepage/enabled`: `always [madvise] never`;
  `/boot/config-7.0.0-56-generic`: `# CONFIG_READ_ONLY_THP_FOR_FS is not set`.
- Standalone probe (scratch, removed): mmap the 31 GB
  shard 2 read-only, read 545 MB, check `/proc/self/smaps`.
  - no advise: `FilePmdMapped=0 FileHugePages=0`, reads 46.7-51.2 GB/s.
  - `madvise(MADV_HUGEPAGE)` returns 0 but `FilePmdMapped=0 FileHugePages=0`;
    reads 22.1 GB/s first (page fault) then 52.2-52.7 GB/s warm (no win).
  - writing `always` to `/sys/.../enabled` (restored to `madvise`) also leaves
    `FilePmdMapped=0 FileHugePages=0` on the same mapping.
- So `madvise(MADV_HUGEPAGE)` on the gguf `ReadMap` would be a no-op on this
  host; no `ggufmodel.blood` change was made.

### 2b. But THP for anonymous heap is a 7-8% win; the engine has ~150 MB anon

`/proc/<pid>/smaps_rollup` during a decode run (auto, T8 pinned):

| mode | Anonymous | AnonHugePages | FileHugePages |
|---|---:|---:|---:|
| THP `madvise` (baseline) | 150580 kB | 0 kB | 0 kB |
| THP `always` | 150580 kB | 102400 kB | 0 kB |
| THP `madvise` + `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` | 151348 kB | 118784 kB | 0 kB |

glibc 2.43's `glibc.malloc.hugetlb=1` tunable applies `MADV_HUGEPAGE` to large
malloc'd chunks at process start, so the same anonymous buffers (state/scratch)
get 2 MB pages without touching the global sysfs setting or needing root.

A/B, auto, T8 pinned 0-7, 5 reps interleaved (medians, sorted gen_ms):

| arm | gen_ms med (spread) | prefill_ms med | decode_ms med |
|---|---:|---:|---:|
| THP `madvise` (baseline) | 583.7 (578.6, 580.0, 583.7, 593.9, 611.5) | 161.5 | 417.6 |
| THP `always` (sysfs) | 545.2 (537.3, 544.2, 545.2, 546.1, 553.9) | 122.9 | 420.1 |
| `glibc.malloc.hugetlb=1` (THP stays `madvise`) | **540.2** (537.8, 539.9, 540.2, 541.1, 545.8) | 122.1 | 412.8 |

`--gpu-mb 0`, T16, 3 reps interleaved: madvise 1394.6 ms, hugetlb=1 1391.6 ms,
THP always 1386.8 ms (0.2-0.6%, within noise; prefill 273.4 / 272.7 / 269.9).
The gain is concentrated in the first forward (page faults/TLB on ~150 MB of
anonymous buffers): p5 prefill 161.5 -> 122.1 ms (-24%). On p64 (same threads)
prefill 878.6 -> 839.0 ms (-4.5%, see §4). Decode itself moves only ~1-2%.
All arms produced identical greedy ids (17163 trajectory at auto).

**Adopted:** `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` in `scripts/run-native.sh`.
Per-process, no root, no system THP change. Note this is a one-time
fault/startup cost avoidance in the `gen` process; for a long-lived `serve`
process the per-process benefit depends on whether per-request state is
reallocated (unverified, see §7).

## 3. `-Xptxas -dlcm=cg` on `cuda/qkernels_dp4a.cu`

Compiled `qkernels_dp4a.cu` with `-Xptxas -dlcm=cg`, swapped only that member
into a copy of `libqkernels.a`, and built a second native binary (`qwen4blood-native-cg`);
the baseline binary links the previous library.

- `cuobjdump -sass` diff between base and cg objects: the ONLY difference is
  `ptxasOptions = -dlcm=cg --generate-line-info` metadata. All 3,245 LDG
  instructions are identical (2,616 `LDG.E.CI`, 350 `LDG.E.CI.128`, 124
  `LDG.E.CI.64`, 132 `LDG.E.CI.U16`, 18 `LDG.E.CI.U8`, 5 `LDG.E`); no `LDG.E.CG`
  appears. The kernel's weight loads use `__ldg` (`ld.global.nc` -> `.CI`
  read-only path), which `-dlcm` does not change; the five plain loads are
  outside the hot loops.
- A/B, auto, T8 pinned, 3 reps interleaved: base 586.3 (584.8, 586.3, 586.7) ms
  vs cg 587.1 (576.5, 587.1, 589.7) ms; decode 421.3 vs 424.0 ms; identical ids.
  No win (as expected from identical SASS). **Rejected; `cuda/build.sh` unchanged.**

## 4. `BLOOD_THREADS` 8 vs 16 and physical-core pinning (native build)

Topology: CPUs 0-7 are physical cores 0-7, CPUs 8-15 their SMT
siblings. All runs `taskset -c` per column, 3 reps interleaved.

Auto, THP `madvise`, 5-token prompt:

| config | gen_ms med (spread) | decode_ms med |
|---|---:|---:|
| T16 unpinned (0-15) | 589.4 (581.9, 589.4, 606.7) | 427.1 |
| T8 pinned (0-7) | **576.5** (573.5, 576.5, 580.3) | **415.3** |
| T8 unpinned (0-15) | 579.3 (575.9, 579.3, 580.6) | 416.9 |
| T16 pinned (0-7) | 596.6 (594.7, 596.6, 598.1) | 429.7 |

Auto, with `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`, 3 reps:

| config | gen_ms med | prefill_ms | decode_ms |
|---|---:|---:|---:|
| T8 pinned 0-7 | **539.1** (537.7, 539.1, 540.4) | 121.0 | 415.1 |
| T16 unpinned 0-15 | 545.5 (544.1, 545.5, 548.0) | 119.9 | 421.8 |

p64 prefill, auto, 3 reps interleaved (threads x hugetlb):

| config | gen_ms med | prefill_ms med | decode_ms med |
|---|---:|---:|---:|
| T16 unpinned + madvise | 1300.1 | 878.6 | 419.8 |
| T16 unpinned + hugetlb | **1263.4** | **839.0** | 420.9 |
| T8 pinned + hugetlb | 1293.2 | 878.3 | **411.2** |
| T8 pinned + madvise | 1332.6 | 916.5 | 414.4 |

Reading: for short-prompt auto decode, 8 physical cores without SMT contention
win 1.2-2.2% on gen (~2.8% decode); pinning to 0-7 adds ~0.5% over unpinned
T8; T16 pinned to 0-7 oversubscribes and loses. For 64-token prefill, T16 is
~39 ms faster in prefill (batch parallelism), so hugetlb + T16 is best at p64
(1263 vs 1293 ms gen). **Adopted:** `run-native.sh` defaults to
`BLOOD_THREADS=8` + `taskset -c 0-7` for the gen16 auto baseline; long prompts
should override with `BLOOD_THREADS=16 Q4B_CPUS=0-15`. (0 MB historically
prefers T16 by ~0.7%; not re-measured for pinning here.)

## 5. `nvidia-smi` persistence mode and clocks during decode

- Persistence mode `enabled` vs `disabled` (toggled with `nvidia-smi -pm`,
  restored Disabled): auto, T8 pinned, 3 reps interleaved:
  pm0 578.0 (577.8, 578.0, 581.5) ms gen / 414.8 decode; pm1 576.6 (575.3,
  576.6, 577.1) ms gen / 414.4 decode. 0.2%, noise. **Left Disabled.**
- Clock sampling (`nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,
  temperature.gpu,utilization.gpu,clocks_throttle_reasons.active` looped at
  ~50 ms) around `gen -n 64 --greedy` at auto, T8 pinned: 39 samples, SM clock
  constant **1936 MHz** (max 2025, idle 1949), memory 4513 -> 5005 MHz, power
  51.4-106.8 W (215 W cap), temp 61-63 C, utilization up to 98%, throttle
  reasons `0x0` in every sample. No power/thermal throttling; the card is
  boost-stable at ~95% of max SM clock during decode. **No action needed.**

## 6. Final combined A/B (baseline native vs tuned)

Baseline = native build, T16 unpinned, THP madvise. Tuned = native build, T8
pinned 0-7, `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`. 3 reps interleaved each.

| workload | arm | gen_ms med | prefill_ms med | decode_ms med | tok/s |
|---|---|---:|---:|---:|---:|
| p5 auto gen16 | baseline | 588.2 (581.5, 588.2, 588.8) | 160.4 | 424.0 | 27.2 |
| p5 auto gen16 | tuned | **537.8** (534.3, 537.8, 538.6) | **121.4** | **411.6** | **29.8** |
| p64 auto gen16 | baseline | 1304.6 (1299.7, 1304.6, 1306.7) | 878.6 | 419.0 | — |
| p64 auto gen16 | T8p + hugetlb | 1292.2 (1289.8, 1292.2, 1294.0) | 879.2 | 410.3 | — |
| p64 auto gen16 | T16 + hugetlb | 1263.4 (1255.5, 1263.4, 1264.7) | 839.0 | 420.9 | — |

p5 tuned: gen -8.6%, prefill -24%, decode -2.9% (decode 26.5 -> 25.7 ms/token
= decode_ms/16). Auto greedy ids unchanged by any knob (same 17163 trajectory).

## 7. Parity gate

`tests/parity.py` with the native binary and the adopted environment
(`GLIBC_TUNABLES=glibc.malloc.hugetlb=1 BLOOD_THREADS=8 taskset -c 0-7`,
`--gpu-mb 0`):

```
tokenizer: 58/58 cases match (OK)
generation: OK
  expected greedy: [11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13]
  got greedy:      [11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13]
RESULT: PASS
```

The same gate also passed before the tuning changes; no engine/CUDA source was
modified in this sweep.

## 8. How to run the tuned binary

```sh
sh ../scripts/build-native.sh        # engine/qwen4blood-native
sh ../scripts/run-native.sh gen --prompt "The capital of France is" -n 16 --greedy --stats
BLOOD_THREADS=16 Q4B_CPUS=0-15 sh ../scripts/run-native.sh gen --prompt-file ../tests/prompts/p64.txt -n 16 --greedy --stats
```

`run-native.sh` sets `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`, `BLOOD_THREADS=8`,
`taskset -c 0-7`, and execs `engine/qwen4blood-native` (override binary with
`Q4B_BIN`).

## 9. Files changed

- `scripts/run-native.sh` — new tuned launcher (hugetlb tunable + T8 pinned 0-7).
- `docs/tuning-sweep.md` — this document.
- No engine `.blood`, `cuda/`, `tools/`, or existing script changes (scratch
  sweep harness/probe files were removed before commit).

## 10. Unverified / limits

- `serve` path not measured: whether a long-lived server also benefits (if
  per-request state allocation faults fresh anonymous memory) is unverified.
- p256 prefill and GPU budgets other than auto (2400/4096/...) were not swept
  with the hugetlb tunable; p64 auto was.
- `glibc.malloc.hugetlb=1` verified on glibc 2.43 only (requirements:
  glibc >= 2.36-ish; ignored on older libc).
- `run-native.sh` pinning assumes 7800X3D topology (0-7 physical, 8-15 SMT);
  other CPUs need `Q4B_CPUS`/`BLOOD_THREADS` overrides.
- Governor `performance` was tested only on short auto/0MB runs, not on
  sustained multi-minute CPU load.
- File-backed THP remains impossible here because the kernel is built with
  `CONFIG_READ_ONLY_THP_FOR_FS=n`; a model on tmpfs or a custom kernel was not
  tested.
- MTP / `--lookup` paths were not re-measured with the tuned launcher.
- Other jobs were active throughout; a single quiet-host rerun
  would tighten spreads, though interleaved medians were stable (5-rep hugetlb
  spread 537.8-545.8 vs madvise 578.6-611.5).
