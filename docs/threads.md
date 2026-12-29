# Multithreaded CPU core

The CPU path of qwen4blood runs on Blood's `std.tasks` pool. The CLI (`gen`) provides
`std.tasks.PoolTasks` once at the root of `main.blood`; the pool is the process-wide
work-stealing pool (`std.rt`), so it persists across the whole generation (no per-call thread
creation). `BLOOD_THREADS=1,4,8,16` selects `std.tasks.Tasks.width()` (default: the CPU count; 16 on the
8C/16T Ryzen 7 7800X3D). Every parallel site checks `Tasks.width() > 1` (and a size threshold) and
otherwise runs the original serial code, so single-thread builds/tests take the old path.

Files touched: `engine/ops.blood`, `engine/model.blood`, `engine/main.blood`,
`engine/cuda.blood`, `engine/model_tests.blood`.

## Parallel sites

| # | Where | Work split | Threshold / fallback |
|---|---|---|---|
| (d) | `ops.matvec_quant` | rows of `out` via `par_for_chunks_mut`; both the `cpukernels` SIMD path (each chunk re-quantizes `act` once, O(K)) and the scalar dequant+dot path | `n_rows >= 64` and `n_rows * rb >= 128 KiB`; chunk rows = `ceil(n_rows / (2*width))`, min 8 (`ops.row_chunk`) |
| (a) | `model.moe_ffn` -> `model.moe_experts_par` | the 8 selected experts, one chunk of the `n_used * ne` scratch `down_all` per expert; each expert runs gate/up/down `matvec_quant`, `silu*up`, then scales its slice by `w_j/wsum`; weighted sum happens after the join | `n_used >= 2` and `width() > 1` |
| (b) | `ops.gdn_step` | 32 v-heads: pass 1 `par_for_chunks_mut(state, d*d)` updates each head's 128x128 state block (decay, delta, rank-1 update) with a private per-head `delta`; pass 2 `par_for_chunks_mut(out, d)` computes `out = (state_new . q) * scale` | `n_v_heads >= 2`; serial loop kept |
| (c) | `ops.attention_token` | 16 query heads, one chunk of `out` per head, private `scores` buffer per head (scores/kv dot, softmax, value mix) | `n_head >= 2` and `n_kv >= 16`; serial loop kept |
| (e) | PLE (`model.ple_apply`) | not split directly; its 16-row IQ4_NL gather is 16 x 72 B (negligible) and its `ple_key`/`ple_value` BF16 matvecs go through `lin` -> `matvec_quant` row chunks (d) | — |

The `down_all` accumulation order in MoE stays expert-slot order (j = 0..7), and every per-row
dot keeps the same operation order as before, so the CPU-quantized numerics are unchanged.

## Compile-time constraints found (Blood 0.0.23)

- Closures passed to `par_for_chunks_mut` are judged as workers and inherit the enclosing
  function's `needs`. A worker closure in a function that also holds a non-`shareable` extern
  service is rejected (`worker_violation: the worker reaches an extern service ...`), which is why
  the expert split lives in a separate `priv fn moe_experts_par(...) needs { std.tasks.Tasks }`
  helper with no `Qk` need; the parallel closures never call `Qk`.
- Workers may call nested `par_*`; the expert closures call `matvec_quant`, whose row chunks
  become further jobs on the same pool (nested work-stealing).
- `provide { std.tasks.PoolTasks }` only works in `main`/tests, or in a non-root function that
  already holds `Tasks`. `provide { A, B }` takes one service list; nested `provide` blocks work.
- `std.sys.Host` and `std.tasks.PoolTasks` can be provided together in `main`:
  `provide { std.sys.Host, std.tasks.PoolTasks } { provide { Qk } { run() } }`.
- With PoolTasks at the root, `http`'s server dispatch runs `App`/`Engine` handlers inside worker
  tasks, so the crossing check requires every layer reached from them to have Shareable+Portable
  state and only forwardable needs. `RealEngine` in `main.blood` was therefore changed:
  - layer state is `std.sync.Mutex<EngineCore>` (holding `model`, `tok`, `cfg`), built with
    `Mutex.new`; `defer close_lock` -> `Mutex.into_inner` -> `close_model4` on drop;
  - `Engine` methods `lock.with { ... }`, so a served request runs generation on the worker that
    owns the lock while other requests block (serve was already serial per model);
  - `engine/cuda.blood`: `extern service Qk` is now declared `shareable extern service`. This is
    safe only because the serve path locks `EngineCore` around every call, and the `par_*`
    worker closures created by `forward` never call `Qk` (the MoE expert threads run the pure
    Blood `matvec_quant`); so `qk_*` C calls are never concurrent. If a future path calls GPU
    kernels from inside a `par_*` closure, `cuda/qshim.c`'s cached device scratch buffers would
    need a lock or per-thread buffers.

## Scaling (Ryzen 7 7800X3D, reference llama-server stopped, 8 GB VRAM free)

`./q4b gen --prompt "The capital of France is" -n 16 --greedy --gpu-mb N --stats`, `gen_ms`
(5-token prefill + 16 decoded tokens = 21 forward calls; binary built by `blood build -o q4b`).
Two runs per row; ms/token = gen_ms / 21. GPU runs under `flock /tmp/qwen4blood-gpu.lock`.

| gpu-mb | threads | run1 gen_ms | run2 gen_ms | ms/token | speedup vs T=1 | tok/s |
|---|---|---|---|---|---|---|
| 0 | 1 | 18,906 | 18,098 | 881 | 1.00x | 0.86 |
| 0 | 4 | 5,374 | 5,211 | 252 | 3.56x | 3.10 |
| 0 | 8 | 3,930 | 3,925 | 187 | 4.80x | 4.05 |
| 0 | 16 | 3,548 | 3,498 | 168 | 5.31x | 4.42 |
| 2400 | 1 | 3,206 | 3,474 | 159 | 1.00x | 4.97-5.0 |
| 2400 | 4 | 1,518 | 1,494 | 72 | 2.19x | 10.6 |
| 2400 | 8 | 1,311 | 1,299 | 62 | 2.56x | 12.2 |
| 2400 | 16 | 1,325 | 1,314 | 63 | 2.54x | 12.0 |

Notes:

- Baseline before this change: `--gpu-mb 0` 20.2 s
  total (build + run) and `--gpu-mb 2400` 3.14 s gen; the T=1 numbers here (18.9 s gen_ms and
  3.2-3.4 s gen_ms) match those single-thread baselines, so the 16-thread speedups are 5.3x
  (CPU-only) and ~2.5x (2400 MB GPU offload).
- `--gpu-mb 0` scales 3.6x at 4 threads (4 physical cores + SMT), 4.8x at 8, 5.3x at 16; it is a
  mix of memory-bandwidth-bound quantized matvecs and the scalar BF16/Q6_K paths (`output.weight`
  Q6_K and `ple_key`/`ple_value` BF16 are scalar dequant, parallelized only by row chunks).
- `--gpu-mb 2400` leaves only the MoE experts (4.36 GB of weight reads per token, 40 layers x 8
  experts) plus the small PLE gather on CPU; at 16 threads that is ~69 GB/s effective, i.e.
  saturated DRAM bandwidth, which is why T=8 and T=16 are flat (~62-63 ms/token). T=1 is 159 ms/token.
- `--gpu-mb 768` (not in the table): 16 threads gen_ms 2,007 ms (~96 ms/token), greedy ids 16/16.

## Parity

- `--gpu-mb 0`, greedy 16 tokens: `[11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511,
  314, 14898, 369, 21047, 13]` == `tests/ref/gen_prompt_seq.json` `greedy_ids`, identical at
  `BLOOD_THREADS=1,4,8,16` and at default (16).
- `--gpu-mb 768`: same 16/16 ids.
- `--gpu-mb 2400` (all dense tensors ~2.01 GB uploaded): runs, ids
  `[11751, 13, 561, 6511, 314, 9338, 369, 524, 6924, 13, 14833, 11, 279, 6511, 314, 9338]`,
  identical across T=1,4,8,16. This differs from the CPU-quantized reference from token 5 on
  because every dense matvec (including `output.weight` and the attention/SSM projections) runs
  as a pure fp32 dequant-dot on the GPU while the CPU path quantizes activations to Q8_K; this
  is the pre-existing numerical difference of the 2400 MB configuration (docs/cuda.md noted
  it was never run with the service stopped), not a threading effect.
- `blood test --release`: 70/70 pass (includes `forward prompt matches reference
  argmax`, `forward prompt logits match reference fixture`, `greedy decode matches llama.cpp
  token-by-token oracle`, gdn/attention unit tests run through PoolTasks at width 16).
  `blood test model_tests.blood --release`: 14/14. `blood check`: ok. `blood lint` on the touched
  files: only pre-existing `unwired_export`-style warnings for helper exports if any.

## Unverified / limits

- Serve path (`qwen4blood serve`) was compile-checked, its unit tests run (StubEngine), and a
  live smoke test passed: `./q4b serve --port 8099 --gpu-mb 0` answered `/health`
  (`{"status":"ok"}`), `/v1/models`, `/tokenize` (`hi` -> `[5834]`) and `/v1/completions`
  ("The capital of France is", max_tokens 2, temperature 0 -> " Paris."). Serve generation is
  serialized by the layer Mutex (one generation at a time), and each generation itself runs
  multithreaded inside the worker holding the lock. Concurrent requests and `serve` with GPU
  offload were not load-tested.
- Scaling was measured only on the 5-token prompt / 16-token gen workload. Longer contexts add
  attention head-parallelism (threshold `n_kv >= 16`) and GDN work, neither measured separately.
- The GDN head split uses two parallel passes (state update, then q projection) to keep each
  pass to one disjoint mutable slice; the extra state read is 2 MB per recurrent layer and was
  not isolated/benchmarked.
- `row_chunk` targets 2 chunks per thread; no sweep of chunk sizes (2, 4, 8 chunks/thread) was run.
- `shareable extern service Qk` assumes no concurrent `qk_*` calls; see the constraint notes above.
