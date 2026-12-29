# Documentation

Documentation map for the qwen4blood inference engine. Start with the architecture, the CLI
reference, and the performance numbers.

## Core reference

- [arch.md](arch.md) — exact forward-pass specification for the Qwen4-35B-A3B (`qwen4exp`) trunk:
  constants, tensor table, hyper-connections, GDN, QSA indexer, attention, MoE, PLE, decode order,
  state layout.
- [arch-notes.md](arch-notes.md) — verification log, gotchas and open questions behind the
  architecture spec, with llama.cpp source references.
- [model.md](model.md) — trunk forward implementation: config (`HParams`), reference ops,
  activation quantization, model/state API and numeric alignment evidence.
- [cli.md](cli.md) — `qwen4blood` CLI subcommands (`gen`, `logits`, `tok`, `info`, `serve`), all
  flags and defaults, HTTP endpoints, error behaviour, exit codes and tests.
- [kld-eval.md](kld-eval.md) — KLD / perplexity quality gate: `logits` dumps, metric definitions,
  measurement matrix, final gate numbers and thresholds.
- [validation.md](validation.md) — validation harness and fixtures against the llama.cpp
  reference (tokenizer corpus, greedy ids, logits, parity checks).
- [performance.md](performance.md) — current performance numbers, VRAM budget, decode/prefill
  phase profiles, bandwidth floor analysis, optimization milestones and benchmark harness.

## Model data and tokenizer

- [tokenizer.md](tokenizer.md) — Qwen4 tokenizer: byte-level BPE, pre-tokenizer, chat template,
  API and parity evidence.
- [gguf-quant.md](gguf-quant.md) — GGUF weight store (`ggufmodel.blood`) and the nine quant block
  layouts / dequantizers (`quant.blood`).
- [tensor-manifest.md](tensor-manifest.md) — grouped tensor manifest for the UD-IQ4_XS model
  (912 tensors, type and shard totals).

## Kernels and runtime

- [cuda.md](cuda.md) — CUDA kernels for sm_61: phase-1 GEMV library (`qkernels.cu`), C ABI,
  benchmarks, and phase-2 kernels (GDN, attention, vector ops, host shims).
- [dp4a.md](dp4a.md) — dp4a activation-quantized GEMV and multi-column batch kernels for
  Pascal/sm_61.
- [cpu-kernels.md](cpu-kernels.md) — CPU quantized GEMV kernels (`cpukernels.blood`), block
  layouts, instruction-count design, benchmarks.
- [threads.md](threads.md) — multithreaded CPU core: parallel sites, `std.tasks` pool, Blood
  compile-time constraints, scaling.
- [tuning-sweep.md](tuning-sweep.md) — environment/launch tuning with measured A/B evidence
  (hugetlb heap, 8-thread pinning, THP, ptxas flags).
- [pascal-gtx1080-research.md](pascal-gtx1080-research.md) — GTX 1080 (GP104 / sm_61) hardware
  facts, llama.cpp Pascal paths and an optimization catalog/roadmap.

## Features and subsystems

- [long-context.md](long-context.md) — long-context attention: tiled flash prefill, split-K
  decode, Q8 KV shadow, the T>=2048 bimodality diagnosis and the 8192-token cap.
- [qsa-sparse.md](qsa-sparse.md) — QSA top-k long-context path: sparse mask compaction, SIMD
  indexer scores and heap top-k selection.
- [mtp.md](mtp.md) — MTP / block 40 draft head: spec, implementation, batched verification,
  measurements and the opt-in/knobs decision.
- [prefill.md](prefill.md) — batched prompt prefill (`forward_batch`): API, design, numeric
  caveat, and small-nt prefill tuning.
- [moe.md](moe.md) — MoE kernels: fused GPU-resident expert path, grouped nv=8 CPU prefill (and
  the grouped-path correctness fix), async shared-expert overlap.
- [gdn.md](gdn.md) — GDN decode/projection optimization: device beta projection, fused
  step+gate+pack tail, results and limits.
- [hc-kernels.md](hc-kernels.md) — hyper-connection (HC) mix kernels: tile-scheduled
  `k_hc_up_r7`, numerics and results.
- [dispatch-audit.md](dispatch-audit.md) — GPU decode call audit (baseline) and decode dispatch /
  host-overhead reduction.
