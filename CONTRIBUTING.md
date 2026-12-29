# Contributing

Contributions are welcome under the MIT License (see `LICENSE`). This project
runs Qwen4-35B-A3B on Linux x86-64 with a CUDA GPU; the model weights are not
distributed here (see `THIRD_PARTY_NOTICES.md`).

## Prerequisites

- Linux x86-64
- Blood 0.0.23 compiler: https://github.com/anomalyco/blood (plus Clang 18)
- CUDA toolkit with `nvcc` (12.x; kernels default to `sm_61` for GTX 1080)
- Python 3 for the tooling under `tools/` and `tests/`
- A local Qwen4-35B-A3B `UD-IQ4_XS` GGUF directory if you want to run the
  model-dependent tests and benchmarks (default `$HOME/models/qwen4/UD-IQ4_XS`,
  override with `--model-dir`)

## Build

Build the CUDA kernels and static library (targets `sm_61` by default; set
`ARCH=sm_XX` for a different GPU):

```sh
sh cuda/build.sh
```

This produces `cuda/libqkernels.a`, copies it to `engine/vendor/lib/`, and
builds the CUDA unit-test binaries. `libcudart.so` must come from your CUDA
toolkit installation: make it available to the linker/loader as required by
`engine/package.blood` (for example by copying `libcudart.so` from your CUDA
`lib64/` directory into `engine/vendor/lib/` or installing it under
`/usr/local/lib` and running `ldconfig`). Never commit `libcudart.so`,
`libqkernels.a`, object files, or binaries; build outputs are gitignored.

Then build the engine (Blood fetches the locked `gguf`/`http` package
dependencies from GitHub on the first build):

```sh
cd engine
blood build --release qwen4blood.main
```

## Tests

Model-free unit tests:

```sh
cd engine
blood test --release
```

Model-dependent tests skip automatically when the model directory is absent.

Regression gates for greedy token ids (16/16 against the reference fixture)
and the KLD bands (requires a built binary, CUDA/GPU, and the model):

```sh
sh scripts/regress.sh
```

After `cuda/build.sh`, the kernel unit-test binaries (`cuda/test_kernels`,
`cuda/test_phase2`, `cuda/test_dp4a`) can be run directly on a CUDA host.

## Code style

- Blood source files contain no comments. Express intent through names and
  structure, and keep code `blood check` and `blood lint` clean.
- Comments are fine in CUDA/C++, Python, and shell code. Keep one-line
  attribution/provenance headers on files derived from third-party projects.
- Do not add third-party code without updating `THIRD_PARTY_NOTICES.md`.
- Keep new files self-contained and portable: no absolute personal paths, no
  machine-specific hostnames, and no model weights, vocabularies, or compiled
  artifacts in commits.

## Pull requests

- Keep changes focused; describe what changed and why.
- Add or update tests for behavior changes, and report which gate commands
  you ran (`blood test --release`, `scripts/regress.sh`, CUDA test binaries)
  and their results.
- Do not commit model files, binaries (`*.o`, `*.a`, `*.so`), or generated
  benchmark dumps.
- By opening a pull request you agree that your contribution is licensed under
  the MIT License in `LICENSE`.
