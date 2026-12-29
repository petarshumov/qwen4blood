# QSA top-k long-context path: sparse mask compaction + SIMD indexer scores + heap selection

Verified on the GPU host (2026-12-28). Machine: Ryzen 7 7800X3D (16 threads), 32 GB DDR5,
GTX 1080 8 GB (sm_61, CUDA 12.4), reference llama-server stopped (other jobs queued on
`/tmp/qwen4blood-gpu.lock`, so run-to-run noise is a few %).
Build: `blood build qwen4blood.main -o qwen4blood` (default), `sh ../cuda/build.sh` (O3, sm_61).

## What changed

1. **Per-token score gating in batched prefill** (`engine/model.blood`, `attn_layer_batch`).
   Previously `need_scores` was decided from the batch's `max_pool`, so a 2052-token prefill ran the indexer
   q-norm/rope, score loop and mask builder for all 2052 tokens (only the last token actually has
   `n_pool = 513 > 512`). Now each token checks `n_pool > top_k/kpool`; tokens at or below the quota write
   the all-ones causal mask row directly (one fill instead of clear-allowed + set-all-ones + copy) and skip
   the scores and `qsa_mask_from_scores`. The batch-level `indexer.q_proj` linear is still computed when
   `max_pool > quota` (could be narrowed to the needing tokens; ~50 ms at 2052 prefill, not done).
2. **SIMD indexer score dot** (`engine/ops.blood` `dot_f32_simd`, used by both `attn_layer` and
   `attn_layer_batch`): two f32x8 accumulators, 16-wide unrolled over the 128-dim indexer key. The per-pool
   vector is sliced once and reused across the 4 indexer heads. The `if d > 0 { sc += d }` head reduction
   and `1/sqrt(128)` scale are unchanged; only the within-dot accumulation order differs from the scalar
   loop (same as `cpukernels.dot_f32_row`).
3. **Heap top-k selection** (`ops.qsa_mask_from_scores`): replaced the O(512 * n_pool) repeated-max scan
   with a k-element min-heap (root = worst kept entry; worse = lower score, or equal score with larger
   index). A candidate replaces the root only if it is strictly better, so the selected set is exactly the
   greedy set (highest scores, smaller pool index wins ties), and `used`/`allowed` semantics are unchanged.
   O(n_pool log 512) instead of O(512 * n_pool). The `n_pool <= top_k/kpool` all-ones fast path is kept.
   New test `qsa mask sparse matches greedy top-k` checks mask equality against the old greedy algorithm on
   600 pools with many score ties (mod-97 values).
4. **Device-side sparse mask compaction + adaptive attention kernel** (`cuda/qphase2.cu`, `cuda/qkernels.h`,
   `cuda/qshim2.c`):
   - `k_compact_mask`: one 256-thread block per query token; warp-scan prefix sum over the mask row writes
     the allowed cell indices to `cells[t*cells_stride + 0..n_all)` and `counts[t] = n_all`.
   - `k_attn_batch_sparse`: reads `counts[t]` per token block and picks the path per row: if
     `n_all * 8 >= n_kv * 7` (at least 87.5 % allowed) it runs the dense mask-check loop (same math and
     order as `k_attn_batch`); otherwise it walks only the `n_all` compacted cells for the score dot,
     softmax (max/sum/exp over allowed cells only) and the 4-way unrolled V accumulation. Sparse rows
     therefore never touch disallowed KV cells at all, and dense rows (e.g. <= 2048 tokens, or a 2052-cell
     context with 2048 allowed) keep the old fast path with no compaction penalty.
   - `qk_attn_batch_compact` C ABI; the `qk_h_attn_batch` shim allocates grow-only device buffers
     `cells` (`n_tokens * n_kv_max * 4` bytes) and `counts` and calls it. The old `qk_attn_batch` kernel
     is kept for the kernel tests.

At 4096 tokens the QSA mask keeps 2048 of 4096 cells (50 %); at 2052 it keeps 2048 of 2052 (99.8 %, dense
path). The compaction benefit grows with context length: 16K tokens is 12.5 % dense.

## End-to-end timings

Protocol identical for before/after: `gen --prompt-file ../tests/prompts/p{2052,4096}.txt -n 20 --greedy
--stats --gpu-mb 2400`, `/usr/bin/time -v`, serialized with `flock /tmp/qwen4blood-gpu.lock`. `prefill_ms`
is measured around `forward_batch`; decode column is `decode_ms / 19` (19 `forward_token` steps).
`tests/prompts/p4096.txt` is new: `P*195 + "The"` (P = the 21-token sentence pattern used by p256..p2052,
verified 4096 tokens with `./qwen4blood tok`). "before" is an earlier build made with the same commands.

| prompt tokens | prefill before (ms) | prefill after (ms) | delta | decode before (ms/tok) | decode after (ms/tok) | delta |
|---|---|---|---|---|---|---|
| 2052 (QSA active) | 95,302.6 | 92,010.5 | -3.5 % | 51.44 | 49.92 | -3.0 % |
| 4096 (QSA half-sparse) | 277,247.9 | 261,428.2 | -5.7 % | 57.56 | 50.72 | -11.9 % |

- Prefill tok/s: 21.53 -> 22.30 (2052), 14.77 -> 15.67 (4096).
- Greedy 20-token ids are **identical before and after** on both prompts:
  - 2052: `[6511, 314, 14898, 369, 21047, 13, 561, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369, 19241, 13]`
    (" capital of Italy is Rome. The capital of France is Paris. The capital of Germany is Berlin.")
  - 4096: `[6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13]`
    (" capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome.")
- Reading the deltas: at 2052 the saving is almost only the indexer score/top-k work (the batch-level score
  pass for 2051 tokens that did not need scores, plus SIMD/heap on the last token and on decode); the
  remaining ~92 s is MoE/GDN outside this path. At 4096 the extra gain comes from SIMD scores + heap on the
  ~2045 tokens with scores (~10 s baseline scalar score work) and from compaction skipping half the KV
  cells in the second half of the prefill and at decode (decode 57.6 -> 50.7 ms/tok).

## GPU kernel benchmarks (`cuda/test_phase2`, back-to-back loops, per layer)

| shape | dense `k_attn_batch` | `qk_attn_batch_compact` | speedup |
|---|---|---|---|
| T=1 n_kv=2048 all allowed | 308.9 us | 308.2 us | 1.00x |
| T=1 n_kv=2048 QSA 50 % (blocks of 4) | 280.5 us | 195.7 us | 1.43x |
| T=1 n_kv=4096 all allowed | 618.4 us | 619.6 us | 1.00x |
| T=1 n_kv=4096 QSA 50 % (blocks of 4) | 556.1 us | 421.8 us | 1.32x |
| attn_batch causal T=256/512/1024/2048 (unchanged) | 858 / 3225 / 12929 / 93434 us | - | - |

Dense rows pay no compaction penalty (the compaction launch is in the noise); sparse rows save the score
dot, the exp and the KV/V reads of disallowed cells. The 50 % case is limited by the 4-way V loop's
dependent `cl[j]` index load; at 16K (12.5 % dense) the V-loop savings scale toward the research's
3-8x range, not measured end to end here.

## Parity and tests

- `tests/parity.py` at `--gpu-mb 0`: tokenizer 58/58, generation **PASS (16/16)** vs
  `tests/ref/gen_prompt_seq.json` (CPU path bitwise gate unchanged for the 5-token oracle).
- `cuda/test_phase2`: **46 checks, 0 failures** (41 previous + 5 `attn_batch_compact` cases: dense
  all-allowed, 25 % random, QSA blocks-of-4, n_kv0=4, n_kv0=4100 sparse T=1, heads 4/2 hd 64; max relative
  error 2.57e-6 vs 2e-5 tolerance). `cuda/test_kernels`: failures=0.
- `blood test model_tests.blood --release --timeout 1800`: **16/16 passed** (15 previous + the new tie-exact
  heap vs greedy mask test; includes the CPU batch-vs-sequential `max_abs == 0.0` test and greedy parity).
- `blood check` ok; `blood lint model.blood ops.blood model_tests.blood`: only the pre-existing
  `unwired_export` warning for `ops.dot`; no new findings.
- `engine/vendor/lib/libqkernels.a` rebuilt with `sh cuda/build.sh` (gitignored artifact).

## Unverified / limits

- No end-to-end run beyond 4096 tokens; the kernel compaction path is unit-tested only up to n_kv=4100
  (sparse) and the 8192 `QK_ATTN_BATCH_MAX_KV` cap is unchanged (longer prompts fall back to
  the CPU `attention_token` loop). The 3.19-23.75x claim from the sm_61 research is for 16K masks; here
  4096 is only 50 % sparse and gives 1.3-1.4x in the kernel.
- Numerics: the SIMD score dot reorders float accumulation inside the 128-dim indexer key; the sparse
  kernel drops exact-zero `-1e30` terms and sums probabilities over allowed cells only, so decode/prefill
  above 2048 tokens is no longer bitwise vs the old code. The 20-token greedy trajectories at 2052 and
  4096 and the 5-token CPU oracle are unchanged, but another checkpoint could flip a near-tie.
- The QSA heap + mask builder still allocate two small Vecs per call (`hv`/`hi`, 512 entries) and clear
  the mask row `allowed` over `n_kv` before marking; at 4096 prefill that is ~20k small allocations and
  ~60 M byte writes per layer - not profiled further.
- The batch `indexer.q_proj` linear is still computed for every prompt token whenever `max_pool > 512`;
  restricting it to tokens past the quota would save ~0.05 s at 2052 prefill (small, not done).
- Chunked prefill and MTP verify paths were not exercised at >2048 tokens; `attn_layer` (decode) and
  `attn_layer_batch` share the same new mask/score code, and MTP calls `attn_layer`, but no long-context
  MTP run was done.
- The shim's `cells`/`counts` buffers are grow-only and not freed by `qk_h_attn_reset_all` (reused across
  calls; ~67 MB VRAM for a 4096-token prefill, up to ~256 MB at the 8192 cap).
- Timings are single runs on a shared host while other jobs queued on the GPU lock; expect a few
  percent run-to-run drift.

## Files touched

- `engine/ops.blood`: `dot_f32_simd`; heap top-k in `qsa_mask_from_scores` (`qsa_worse`, `qsa_sift_down`).
- `engine/model.blood`: per-token score gating + direct dense mask fill in `attn_layer_batch`; SIMD score
  loop in `attn_layer` and `attn_layer_batch`.
- `engine/model_tests.blood`: `qsa mask sparse matches greedy top-k` test.
- `cuda/qphase2.cu`: `k_compact_mask`, `k_attn_batch_sparse` (adaptive dense/sparse), `qk_attn_batch_compact`.
- `cuda/qkernels.h`: `qk_attn_batch_compact` declaration.
- `cuda/qshim2.c`: compact buffers + `qk_h_attn_batch` calls the compact path.
- `cuda/test_phase2.cpp`: `attn_batch_compact` correctness tests and sparse/dense T=1 benchmarks.
- `tests/prompts/p4096.txt`: new 4096-token prompt.
- `docs/qsa-sparse.md` (this file).
