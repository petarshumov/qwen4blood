#!/bin/sh
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
LLAMA_DIR=${LLAMA_DIR:-$HERE/../llama.cpp}
if [ ! -d "$LLAMA_DIR/include" ]; then
    echo "error: set LLAMA_DIR to a llama.cpp checkout (missing $LLAMA_DIR/include)" >&2
    exit 1
fi
OUT=${OUT:-$HERE/ref_logits}
CXX=${CXX:-c++}
LIBDIR="$LLAMA_DIR/build/bin"

"$CXX" -O2 -std=c++17 \
    -I"$LLAMA_DIR/include" \
    -I"$LLAMA_DIR/ggml/include" \
    "$HERE/ref_logits.cpp" \
    -L"$LIBDIR" -Wl,-rpath,"$LIBDIR" \
    -lllama -lggml -lggml-base -lggml-cpu \
    -lpthread -lm -ldl \
    -o "$OUT"
echo "built $OUT"
