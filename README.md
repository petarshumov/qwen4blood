# qwen4blood

A from-scratch inference engine, written in [Blood](https://github.com/anomalyco/blood), for **Qwen4-35B-A3B** running on a single desktop GPU. It reads the model's UD-IQ4_XS GGUF shards directly, runs a hybrid GPU + CPU split (dense weights and as many complete MoE expert layers as fit in VRAM on the GPU, the remaining expert weights on the CPU), and produces greedy output that matches a llama.cpp sequential-prefill oracle token for token. It ships a CLI (`gen`, `logits`, `tok`, `info`, `serve`) and an HTTP server with OpenAI-compatible endpoints. The engine does not link or call llama.cpp; llama.cpp is only used offline to generate the reference fixtures under `tests/ref/`. This is an unofficial project and is not affiliated with or endorsed by Alibaba Cloud or the Qwen team.

## Requirements

- Linux x86-64.
- **Blood compiler 0.0.23** on `PATH`. The engine package depends on the Blood `gguf` and `http` packages, which are fetched from the Blood repository on first build (network access is needed once; `engine/package.lock` pins them).
- **CUDA 12.x toolkit** with `nvcc` and a host C++ compiler (`cuda/build.sh` prefers `g++-13`, falls back to `g++`).
- **NVIDIA GPU, compute capability 6.1 (sm_61)**, such as a GTX 1080 with 8 GB VRAM. The CUDA kernels are tuned for sm_61 and its 48 KB shared memory blocks. Other GPU architectures require rebuilding with a different `ARCH` and are not tested.
- **32 GB RAM**. The model is about 32 GB across two shards and is memory-mapped from disk.
- **Qwen4-35B-A3B UD-IQ4_XS GGUF shards** in a local directory, the two files `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` and `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`. Model weights are **not** included in this repository. The default model directory is `$HOME/models/qwen4/UD-IQ4_XS`; every subcommand accepts `--model-dir DIR` to override it.
- Python 3 with numpy for the evaluation and benchmark scripts in `tools/` and `tests/` (not needed to build or run the engine).

## Build

1. Build the CUDA kernel library. This compiles the kernels for `sm_61`, creates `cuda/libqkernels.a`, copies it to `engine/vendor/lib/libqkernels.a`, and builds the kernel unit tests `cuda/test_kernels`, `cuda/test_phase2` and `cuda/test_dp4a`:

   ```sh
   sh cuda/build.sh
   ```

   `ARCH` (default `sm_61`), `NVCC` and `CCBIN` can be overridden via the environment.

2. Build the engine binary from `engine/`:

   ```sh
   cd engine
   blood build --release qwen4blood.main -o qwen4blood
   ```

   The link line uses `-L vendor/lib -lqkernels -lcudart`. `libcudart.so` is **not** vendored in this repository; it is provided by your CUDA toolkit installation. Make it visible to the linker, for example by symlinking or copying `libcudart.so` from your toolkit's `lib64` directory into `engine/vendor/lib/`, and keep the same library on the run-time loader path (`LD_LIBRARY_PATH` if it is not in a default system location).

3. Optional native build (the reference host is an AVX-512 x86-64 CPU). This builds `engine/qwen4blood-native` with `BLOOD_CPU=native`:

   ```sh
   sh scripts/build-native.sh
   ```

   Run it through `scripts/run-native.sh [args...]`, which sets `BLOOD_THREADS=8`, pins the process to CPUs `0-7` (`Q4B_CPUS`) and enables glibc hugetlb (`GLIBC_TUNABLES`).

## Usage

```sh
cd engine
./qwen4blood info
./qwen4blood tok --text "The capital of France is"
./qwen4blood gen --prompt "The capital of France is" -n 16 --greedy --stats
./qwen4blood gen --prompt-file ../tests/prompts/p64.txt -n 16 --greedy --no-lookup --stats
./qwen4blood logits --prompt "The capital of France is" --out logits.f32 --top 10
./qwen4blood serve --port 8081
```

| Subcommand | Purpose |
|---|---|
| `gen` | Generate text from `--prompt` or `--prompt-file`. Prints the continuation, optional `--stats` lines, and a final JSON array of token ids. |
| `logits` | Dump raw little-endian float32 logits (`--out PATH`, optional `--positions last\|all`, `--top N`, `-n N`, `--force-ids IDS`) plus a JSON sidecar summary. |
| `tok` | Print token ids for `--text` (or `--content`) or positional words as a JSON array. |
| `info` | Print model metadata parsed from the first GGUF shard. |
| `serve` | Start the HTTP server (default port `8081`, loopback only) with `/health`, `/v1/models`, `/tokenize`, `/v1/completions` and `/v1/chat/completions`. |

All subcommands accept `--model-dir DIR` (default `$HOME/models/qwen4/UD-IQ4_XS`).

**GPU budget (`--gpu-mb`).** The default is `auto`: the budget is `min(free VRAM - 1280 MB headroom, 7200 MB)`. Tensors are uploaded largest first, dense tensors plus as many complete MoE expert layers as fit; on the 8 GB reference card the auto budget uploads 10 expert layers, about 6.50 GB. `--gpu-mb N` sets an explicit budget in MB, and `--gpu-mb 0` runs entirely on the CPU.

**Greedy decoding and prompt lookup.** Sampling defaults to temperature 1.0; `--greedy` or `--temp 0` selects argmax decoding. For greedy decoding, prompt lookup is on by default (`--lookup`, `--lookup-k 6`), drafting candidate tokens from the prompt and verifying them against the model; `--no-lookup` disables it. `--mtp` is an experimental opt-in path that requires greedy sampling and cannot be combined with an explicit `--lookup`.

**Context.** The maximum usable context is 8192 tokens. The device attention path holds up to 8192 KV cells per layer (`QK_ATTN_BATCH_MAX_KV`); this ceiling was tested end to end with 8188 prompt tokens plus 4 generated tokens.

`serve` accepts the same `--model-dir`, `--gpu-mb` and `--port` (`-p`) flags, loads the model and tokenizer once, and serializes requests. `stream: true` is rejected with HTTP 400; there is no SSE endpoint.

## Performance

Measured on a Ryzen 7 7800X3D host with 32 GB DDR5 and a GTX 1080 8 GB (sm_61), CUDA 12.4. Single runs; run-to-run spread is a few percent. "Default" is the `blood build --release` binary; "native" is the `scripts/build-native.sh` binary run via `scripts/run-native.sh`. Short-prompt rows use the auto budget (10 expert layers, 6.50 GB), a 5-token prompt and 16 generated tokens.

| Case | Default build | Native build |
|---|---|---|
| `gen`, 5-token prompt, 16 tokens (auto) | 572-585 ms total (prefill 155 ms; decode 25.8-26.6 ms/token) | 503-548 ms total (decode 24.5-25.3 ms/token) |
| prefill, 64-token prompt | 891 ms | 700 ms |
| prefill, 256-token prompt | 3046 ms | 2531 ms |
| `gen`, 16 tokens, `--gpu-mb 0` (CPU only) | 1.53 s | |
| prefill, 512-token prompt | 5.95 s | |
| prefill, 1024-token prompt | 13.07 s | |
| prefill, 2052-token prompt | 26.84 s | |
| prefill, 4096-token prompt | 55.12 s | |
| prefill, 8192-token prompt | 109.94 s (74.5 tok/s) | |

Decode cost grows with context: 18.5 ms/token at 2052 tokens, 22.9 ms/token at 4096 tokens and 28.3 ms/token at 8192 tokens.

## Quality

- `cd engine && blood test --release` runs 70 tests, all passing.
- `sh scripts/regress.sh` (requires the model, CUDA library and GPU) checks greedy ids at `--gpu-mb 0` against the sequential-prefill oracle, 16/16, and runs the KLD gate; both pass. The gate bands are last-position KLD <= 0.10, mean KLD <= 0.15 and position-0 KLD <= 0.80 nats; the 214-token auto-budget run measures mean 0.0415, position 0 0.510, last 0.0003.
- All-position logits check: at `--gpu-mb 0`, `logits --positions all` is bit-identical (md5 equal) to the sequential-prefill reference on the 64- and 256-token prompts; batched and sequential prefill agree exactly.
- Tokenizer parity: 58/58 cases in `tests/parity.py`.

## Repository layout

- `engine/`: Blood package `qwen4blood` with the CLI (`main.blood`), model forward and state (`model.blood`, `ops.blood`, `config.blood`), GGUF store and dequantizers (`quant.blood`, `ggufmodel.blood`), tokenizer, sampler, HTTP server (`server.blood`), CPU SIMD kernels, CUDA FFI wrappers and the Blood test suite.
- `cuda/`: CUDA sm_61 kernels, shims and headers; `cuda/build.sh` builds `libqkernels.a` and the kernel unit tests.
- `tests/`: reference fixtures (`tests/ref/`), prompt files (`tests/prompts/`) and the Python parity/benchmark harnesses.
- `tools/`: Python measurement and evaluation tools (KLD evaluation and gate, benchmark driver, probes).
- `scripts/`: helper scripts: `bench.sh`, `regress.sh`, `build-native.sh`, `run-native.sh`, `sync-remote.sh`, `run-remote.sh`.
- `docs/`: documentation, starting at `docs/index.md`.

## License

MIT. See `LICENSE`. Third-party notices and attribution are in `THIRD_PARTY_NOTICES.md`.

Model weights are not distributed with this repository. Qwen4-35B-A3B and its quantized GGUF files are governed by their own licenses and terms; obtain them from their publishers.
