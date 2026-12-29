#!/bin/sh
# Copy this repository (the script's parent directory) to a remote build host.
#
#   Q4B_SSH_HOST=user@gpu-host scripts/sync-remote.sh
#   Q4B_SSH_HOST=user@gpu-host Q4B_REMOTE_DIR=my-qwen4 scripts/sync-remote.sh
#
# Q4B_SSH_HOST   ssh destination (required), e.g. user@build-host
# Q4B_REMOTE_DIR remote directory relative to ~ (default: qwen4-blood)
set -eu
if [ -z "${Q4B_SSH_HOST-}" ]; then
  echo "usage: Q4B_SSH_HOST=user@host ${0##*/}  (optionally Q4B_REMOTE_DIR=dir, default qwen4-blood)" >&2
  exit 2
fi
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
remote_dir=${Q4B_REMOTE_DIR:-qwen4-blood}
rsync -a --exclude .git --exclude target --exclude .blood "$root/" "$Q4B_SSH_HOST:$remote_dir/"
