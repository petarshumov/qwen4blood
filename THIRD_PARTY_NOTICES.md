# Third-Party Notices

This repository is distributed under the MIT License (see `LICENSE`). It
incorporates or depends on the third-party works listed below. Their licenses
and notices continue to apply to the respective portions.

## llama.cpp / ggml

- Project: llama.cpp (and its ggml library), https://github.com/ggml-org/llama.cpp
- License: MIT
- Copyright: Copyright (c) 2023-2026 The ggml authors

The engine's reference oracle was built against a llama.cpp fork based on
upstream commit `de66854b3`. Parts of `cuda/refquant.inc` and `cuda/qkernels.cu`
reproduce ggml quantization block layouts and constant tables (such as
`KVALUES_IQ4NL`) derived from that project, and helper tools under `tools/`
link against or reference the llama.cpp C API.

The `ref/` directory of copied llama.cpp source files is removed in this
release; the attribution and license notice in this file continue to apply to
any material derived from llama.cpp or ggml that remains in the repository.

The MIT License text covering llama.cpp and ggml is reproduced below.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Blood programming language and compiler

- Project: Blood, https://github.com/anomalyco/blood
- License: MIT
- Copyright: Copyright (c) 2026 Anomaly

This engine is written in Blood 0.0.23 and is built with the Blood compiler
from that project. Its package dependencies (`gguf`, `http`, and their
transitive dependencies) are fetched from the same repository at the version
pinned in `engine/package.lock`.

The MIT License text covering Blood is reproduced below.

```
MIT License

Copyright (c) 2026 Anomaly

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Qwen4-35B-A3B model and UD-IQ4_XS weights

The Qwen4-35B-A3B model and its `UD-IQ4_XS` quantized GGUF weights are **not**
included in this repository and are **not** covered by this project's MIT
License. Obtain the model and weights directly from the model publisher and
use them in accordance with the publisher's model license and terms.

At runtime the engine loads the GGUF shards from a local model directory
(default `$HOME/models/qwen4/UD-IQ4_XS`, overridable with `--model-dir`).
Model weights and tokenizer vocabularies are not distributed here; the only
model-related files in the repository are the small test fixtures described
below.

This is an independent inference engine. It is not affiliated with, sponsored
by, or endorsed by the publisher of the Qwen4 model; "Qwen4" is used only to
identify the model the engine was written to run.

## NVIDIA CUDA toolkit and runtime

This repository does not distribute the NVIDIA CUDA toolkit, the CUDA runtime,
or any CUDA shared libraries. Building the GPU kernels requires a local CUDA
toolkit installation with `nvcc`; using them requires the matching CUDA runtime
from that installation, subject to NVIDIA's license terms.

`libcudart.so` must come from the user's own CUDA installation and must not be
committed to the repository. Compiled artifacts such as `libqkernels.a`,
object files, and test binaries are produced locally by `cuda/build.sh` and are
likewise not committed.

## Test fixtures

The small test fixtures under `engine/testdata/` and `tests/ref/` are
generated by the repository's own tools (see `tools/`). They are synthetic or
extracted samples used only to make the test suite reproducible: selected
quantization blocks and rows, tokenizer test cases, a tiny synthetic tokenizer
GGUF, and short-prompt token and logits references. They do not contain model
weights or full tokenizer vocabulary files.
