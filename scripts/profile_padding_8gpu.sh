#!/usr/bin/env bash
# 650M uses eight cards. The 1.6B comparison uses one or more pairs of cards.
set -euo pipefail
cd "$(dirname "$0")/.."
root=/tmp/bgmfold_bs650
pointer=latest_padding
prefix=bs650_pad
if [[ $# == 1 && $1 == --gb16 ]]; then
    root=/tmp/bgmfold_bs16
    pointer=latest
    prefix=bs16_pad_full2
    set -- --gb16 --gpus "${GPU_IDS:-0,1}" --encoder "${ENCODER_PATH:-$HOME/code/model/genbio/0}"
elif [[ $# == 1 && $1 == --full-epochs ]]; then
    pointer=latest_padding_full
    prefix=bs650_pad_full2
elif [[ $# != 0 ]]; then
    echo "Usage: bash scripts/profile_padding_8gpu.sh [--full-epochs | --gb16]" >&2
    exit 2
fi
run="${prefix}_$(date +%Y%m%d_%H%M%S)_$$"
dir="$root/$run"
mkdir -p "$dir"
nohup bash -c '
    python3 -u -m bgmfold.training.profile_padding --run "$1" "${@:3}"
    rc=$?
    echo "$rc" > "$2/launcher.exit"
    exit "$rc"
' _ "$run" "$dir" "$@" > "$dir/launcher.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$dir/launcher.pid"
echo "$run" > "$root/$pointer"
echo "PID=$pid LOG=$dir/launcher.log OUTPUT=/primus_oss/output/$run"
