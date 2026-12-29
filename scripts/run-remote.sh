#!/bin/sh
# Run a command in the remote engine/ directory with blood on PATH.
# Sync first with scripts/sync-remote.sh.
#
#   Q4B_SSH_HOST=user@gpu-host scripts/run-remote.sh 'sh ../scripts/regress.sh'
#   Q4B_SSH_HOST=user@gpu-host Q4B_REMOTE_DIR=my-qwen4 scripts/run-remote.sh 'sh ../scripts/bench.sh'
#
# Q4B_SSH_HOST   ssh destination (required), e.g. user@build-host
# Q4B_REMOTE_DIR remote directory relative to ~ (default: qwen4-blood)
set -eu
if [ -z "${Q4B_SSH_HOST-}" ]; then
  echo "usage: Q4B_SSH_HOST=user@host ${0##*/} 'command'  (optionally Q4B_REMOTE_DIR=dir, default qwen4-blood)" >&2
  exit 2
fi
if [ "$#" -lt 1 ] || [ -z "$1" ]; then
  echo "usage: Q4B_SSH_HOST=user@host ${0##*/} 'command'" >&2
  exit 2
fi
remote_dir=${Q4B_REMOTE_DIR:-qwen4-blood}
quote() {
  printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}
# The command is passed as one positional parameter and evaluated on the
# remote side, so it is not re-expanded by the local shell.
exec ssh "$Q4B_SSH_HOST" "sh -lc '
  export PATH=\"\$HOME/.local/blood:\$HOME/.blood/bin:\$PATH\"
  cd \"\$HOME/\$1/engine\" || exit 1
  shift
  eval \"\$1\"
' sh $(quote "$remote_dir") $(quote "$1")"
