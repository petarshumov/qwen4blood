#!/bin/sh
# qwen4blood benchmark wrapper (run on the GPU host, e.g. via scripts/run-remote.sh).
#
#   Q4B_SSH_HOST=user@host scripts/run-remote.sh 'sh ../scripts/bench.sh'   # full matrix + server
#   scripts/run-remote.sh ...
#
# Usage (from engine/ or via scripts/run-remote.sh):
#   sh ../scripts/bench.sh --matrix auto:5,2400:5          # one chunk
#   sh ../scripts/bench.sh --mode gen --budgets auto,2400 --prompt-tokens 5,64
#   sh ../scripts/bench.sh --mode server --server-budgets auto --server-requests 6
#   sh ../scripts/bench.sh --mode gen --matrix 0:5,768:64 --append
#
# Builds engine/qwen4blood (unless --no-build), takes the shared GPU lock with
# flock, runs tools/bench.py (JSON -> docs/bench-results-r7.json, markdown table
# -> docs/bench-results-r7.md), and prints the markdown table. Extra args are
# passed through; later --out/--md-out/--budgets/... override the defaults.
set -e
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
engine="$root/engine"
lock=${Q4B_GPU_LOCK-/tmp/qwen4blood-gpu.lock}

build=1
n=$#
i=0
while [ "$i" -lt "$n" ]; do
  a=$1
  shift
  case "$a" in
    --no-build) build=0 ;;
    --build) build=1 ;;
    *) set -- "$@" "$a" ;;
  esac
  i=$((i + 1))
done

export PATH="$HOME/.local/blood:$HOME/.blood/bin:$PATH"
if [ "$build" = 1 ] && command -v blood >/dev/null 2>&1; then
  ( cd "$engine" && blood build qwen4blood.main -o qwen4blood >/dev/null )
fi

cd "$engine"
prog="$root/tools/bench.py"
set -- \
  --engine-dir "$engine" \
  --fixture "$root/tests/ref/gen_prompt_seq.json" \
  --out "$root/docs/bench-results-r7.json" \
  --md-out "$root/docs/bench-results-r7.md" \
  "$@"

if command -v flock >/dev/null 2>&1; then
  exec flock "$lock" python3 "$prog" --lock none "$@"
fi
exec python3 "$prog" --lock "$lock" "$@"
