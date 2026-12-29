#!/bin/sh
# qwen4blood regression gates:
#  1) greedy ids: --gpu-mb 0 gen must match the sequential-prefill oracle
#     tests/ref/gen_prompt_seq.json 16/16 (prompt "The capital of France is").
#  2) KLD/ppl: tools/kld_gate.py runs `logits` and compares against the
#     llama.cpp 5-token fixture, the stored CPU-oracle dump and the engine CPU
#     oracle over 17 teacher-forced positions (bands: last <= 0.10, mean <= 0.15,
#     pos0 <= 0.80 nats; see docs/kld-eval.md).
#
#   scripts/run-remote.sh 'sh ../scripts/regress.sh'                 # ids at 0 + KLD gate
#   scripts/run-remote.sh 'sh ../scripts/regress.sh --budgets 0,768' # extra budgets
#   scripts/run-remote.sh 'sh ../scripts/regress.sh --no-build'
#   scripts/run-remote.sh 'sh ../scripts/regress.sh --no-kld'        # ids gate only
#   scripts/run-remote.sh 'sh ../scripts/regress.sh --kld-long --kld-long-budgets 2400,auto'  # 214-token rows
#
# Builds engine/qwen4blood unless --no-build, serializes on the shared GPU lock
# with flock, and exits 0 only when every requested budget matches all 16 ids
# and the KLD gate passes.
set -e
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
engine="$root/engine"
lock=${Q4B_GPU_LOCK-/tmp/qwen4blood-gpu.lock}

build=1
kld=1
kldlong=0
kldlongbudgets=
n=$#
i=0
while [ "$i" -lt "$n" ]; do
  a=$1
  shift
  case "$a" in
    --no-build) build=0 ;;
    --build) build=1 ;;
    --no-kld) kld=0 ;;
    --kld) kld=1 ;;
    --kld-long) kldlong=1 ;;
    --kld-long-budgets)
      if [ $# -gt 0 ]; then kldlongbudgets=$1; shift; i=$((i + 1)); fi ;;
    *) set -- "$@" "$a" ;;
  esac
  i=$((i + 1))
done

export PATH="$HOME/.local/blood:$HOME/.blood/bin:$PATH"
if [ "$build" = 1 ] && command -v blood >/dev/null 2>&1; then
  ( cd "$engine" && blood build qwen4blood.main -o qwen4blood >/dev/null )
fi

run_gate() {
  if command -v flock >/dev/null 2>&1; then
    flock "$lock" "$@"
  else
    "$@"
  fi
}

cd "$engine"
prog="$root/tools/bench.py"
set -- \
  --mode regress \
  --engine-dir "$engine" \
  --fixture "$root/tests/ref/gen_prompt_seq.json" \
  --budgets 0 \
  "$@"
rc=0
run_gate python3 "$prog" --lock none "$@" || rc=$?
if [ "$kld" = 1 ]; then
  krc=0
  if [ "$kldlong" = 1 ]; then
    if [ -n "$kldlongbudgets" ]; then
      run_gate python3 "$root/tools/kld_gate.py" --lock none \
        --engine-dir "$engine" --fixture "$root/tests/ref/gen_prompt_seq.json" \
        --long --long-budgets "$kldlongbudgets" || krc=$?
    else
      run_gate python3 "$root/tools/kld_gate.py" --lock none \
        --engine-dir "$engine" --fixture "$root/tests/ref/gen_prompt_seq.json" \
        --long || krc=$?
    fi
  else
    run_gate python3 "$root/tools/kld_gate.py" --lock none \
      --engine-dir "$engine" --fixture "$root/tests/ref/gen_prompt_seq.json" || krc=$?
  fi
  if [ "$krc" != 0 ]; then
    rc=1
  fi
  if [ "$rc" = 0 ]; then
    echo "[regress] RESULT: PASS"
  else
    echo "[regress] RESULT: FAIL"
  fi
fi
exit "$rc"
