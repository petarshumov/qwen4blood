#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
engine="$root/engine"
bin=${Q4B_BIN:-$engine/qwen4blood-native}
if [ ! -x "$bin" ]; then
  echo "run-native.sh: $bin not found; build with scripts/build-native.sh" >&2
  exit 1
fi
export GLIBC_TUNABLES="${GLIBC_TUNABLES:-glibc.malloc.hugetlb=1}"
export BLOOD_THREADS="${BLOOD_THREADS:-8}"
if command -v taskset >/dev/null 2>&1; then
  exec taskset -c "${Q4B_CPUS:-0-7}" "$bin" "$@"
fi
exec "$bin" "$@"
