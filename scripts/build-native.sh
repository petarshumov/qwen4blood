#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
engine="$root/engine"
out=${1:-qwen4blood-native}
export PATH="$HOME/.local/blood:$HOME/.blood/bin:$PATH"
cd "$engine"
BLOOD_CPU=native blood build qwen4blood.main -o "$out"
