#!/bin/sh
# Build the sm_61 (Pascal) CUDA kernel library and test binaries.
#
# Environment overrides:
#   NVCC      path to nvcc (default: nvcc on PATH, then $CUDA_HOME/bin/nvcc,
#             then /usr/local/cuda/bin/nvcc)
#   CCBIN     host compiler for nvcc -ccbin (default: g++-13 if present, else g++ on PATH;
#             CUDA 12.x nvcc rejects host compilers newer than gcc 13)
#   Q4B_ARCH  CUDA gencode target (default: sm_61; ARCH is accepted as an
#             alias). The dp4a kernels require sm_61 or newer.
#   OPT       optimization flags (default: -O3)
#
# Note: the .c shims are compiled through nvcc as C++17 because they include
# cuda_runtime.h; qprof.h's optional Q4B_PROF profiler relies on GNU
# __attribute__((cleanup)), so a GNU-compatible host compiler is expected.
set -e
cd "$(dirname "$0")"

NVCC="${NVCC:-}"
if [ -z "$NVCC" ]; then
    if command -v nvcc >/dev/null 2>&1; then
        NVCC="$(command -v nvcc)"
    elif [ -n "$CUDA_HOME" ] && [ -x "$CUDA_HOME/bin/nvcc" ]; then
        NVCC="$CUDA_HOME/bin/nvcc"
    elif [ -x /usr/local/cuda/bin/nvcc ]; then
        NVCC="/usr/local/cuda/bin/nvcc"
    fi
fi
if [ -z "$NVCC" ] || [ ! -x "$NVCC" ]; then
    echo "error: nvcc not found." >&2
    echo "usage: NVCC=/path/to/nvcc CCBIN=/path/to/g++ Q4B_ARCH=sm_61 $0" >&2
    echo "  (set NVCC or install CUDA so nvcc is on PATH or under CUDA_HOME/bin)" >&2
    exit 1
fi

CCBIN="${CCBIN:-}"
if [ -z "$CCBIN" ]; then
    if command -v g++-13 >/dev/null 2>&1; then
        CCBIN="$(command -v g++-13)"
    elif command -v g++ >/dev/null 2>&1; then
        CCBIN="$(command -v g++)"
    elif [ -x /usr/bin/g++ ]; then
        CCBIN="/usr/bin/g++"
    fi
fi
if [ -z "$CCBIN" ] || [ ! -x "$CCBIN" ]; then
    echo "error: host compiler g++ not found (set CCBIN=/path/to/g++)" >&2
    exit 1
fi

ARCH="${Q4B_ARCH:-${ARCH:-sm_61}}"
OPT="${OPT:--O3}"
echo "nvcc=$NVCC host=$CCBIN arch=$ARCH opt=$OPT"

NVCCFLAGS="-arch=$ARCH $OPT -std=c++17 -ccbin $CCBIN -Xcompiler -fPIC -lineinfo"
"$NVCC" $NVCCFLAGS -c qkernels.cu -o qkernels.o
"$NVCC" $NVCCFLAGS -c qkernels_dp4a.cu -o qkernels_dp4a.o
"$NVCC" $NVCCFLAGS -c qphase2.cu -o qphase2.o
"$NVCC" $NVCCFLAGS -c hc_kernels_r7.cu -o hc_kernels_r7.o
"$NVCC" $NVCCFLAGS -I. -c qshim.c -o qshim.o
"$NVCC" $NVCCFLAGS -I. -c qshim2.c -o qshim2.o
"$NVCC" $NVCCFLAGS -I. -c qshim_dp4a.c -o qshim_dp4a.o
rm -f libqkernels.a
ar rcs libqkernels.a qkernels.o qkernels_dp4a.o qphase2.o hc_kernels_r7.o qshim.o qshim2.o qshim_dp4a.o
mkdir -p ../engine/vendor/lib
cp libqkernels.a ../engine/vendor/lib/libqkernels.a
"$NVCC" -arch="$ARCH" $OPT -std=c++17 -ccbin "$CCBIN" -I. qkernels.o qkernels_dp4a.o qphase2.o hc_kernels_r7.o qshim.o qshim2.o qshim_dp4a.o test_kernels.cpp -o test_kernels
"$NVCC" -arch="$ARCH" $OPT -std=c++17 -ccbin "$CCBIN" -I. qkernels.o qkernels_dp4a.o qphase2.o hc_kernels_r7.o qshim.o qshim2.o qshim_dp4a.o test_phase2.cpp -o test_phase2
"$NVCC" -arch="$ARCH" $OPT -std=c++17 -ccbin "$CCBIN" -I. qkernels.o qkernels_dp4a.o qphase2.o hc_kernels_r7.o qshim.o qshim2.o qshim_dp4a.o test_dp4a.cpp -o test_dp4a
echo "built $PWD/libqkernels.a, $PWD/test_kernels, $PWD/test_phase2 and $PWD/test_dp4a ($ARCH)"
