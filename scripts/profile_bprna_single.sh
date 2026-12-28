#!/usr/bin/env bash
# Start one profile. Only stop a previous GPU-0 sweep on explicit request.
set -euo pipefail
cd "$(dirname "$0")/.."
size=${1:-8}
[[ $size =~ ^([4-9]|1[0-6])$ && ${2:-} =~ ^(--replace-sweep|--utilization)?$ ]] || exit 2
mode="single${size}"
pointer=latest
extra=(--no-cudnn-sdp)
if [[ ${2:-} == --utilization ]]; then
    [[ $size == 8 ]] || exit 2
    mode=util8
    pointer=latest_util
    extra+=(--utilization)
fi
root=/tmp/bgmfold_bs650
mkdir -p "$root"
python3 -m bgmfold.training.profile_bprna --help | grep -q -- '--utilization'
encoder="$HOME/code/model/genbio650M/0"
test -s "$encoder/config.json" || { echo "Missing encoder: $encoder"; exit 1; }

if [[ ${2:-} == --replace-sweep && -s "$root/latest" ]]; then
    old=$(cat "$root/latest")
    [[ $old =~ ^bs650_[a-zA-Z0-9_-]+$ ]] || exit 1
    if [[ -s "$root/$old/launcher.pid" && ! -e "$root/$old/launcher.exit" ]]; then
        pid=$(cat "$root/$old/launcher.pid")
        [[ $pid =~ ^[1-9][0-9]+$ && $pid -gt 1 ]] || exit 1
        if [[ -e /proc/$pid/cmdline ]]; then
            if [[ $(ps -p "$pid" -o pgid= | tr -d ' ') != "$pid" ||
                  $(readlink "/proc/$pid/fd/1") != "$root/$old/launcher.log" ]] ||
               ! grep -aqF 'bgmfold.training.profile_bprna' "/proc/$pid/cmdline" ||
               ! grep -azFxq -- "$old" "/proc/$pid/cmdline" ||
               grep -aqF -- '--batch ' "/proc/$pid/cmdline"; then
                echo "Cannot verify previous sweep $old (PID $pid). Nothing stopped."
                exit 1
            fi
            echo "Stopping $old (PGID $pid)"
            kill -TERM -- "-$pid"
            # If paused, let the group deliver its pending termination signal.
            kill -CONT -- "-$pid" 2>/dev/null || true
            for attempt in {1..60}; do
                kill -0 -- "-$pid" 2>/dev/null || break
                sleep 1
            done
            if kill -0 -- "-$pid" 2>/dev/null; then
                echo "Previous group still present. No new training started."
                exit 1
            fi
        fi
    fi
fi

run="bs650_${mode}_$(date +%Y%m%d_%H%M%S)"
dir="$root/$run"
mkdir "$dir"
nohup bash -c '
    python3 -u -m bgmfold.training.profile_bprna --gpu 0 --run "$1" \
        --encoder "$2" --batch "$3" "${@:5}"
    rc=$?
    echo "$rc" > "$4/launcher.exit"
    exit "$rc"
' _ "$run" "$encoder" "$size" "$dir" "${extra[@]}" > "$dir/launcher.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$dir/launcher.pid"
echo "$run" > "$root/$pointer"
echo "PID=$pid log=$dir/launcher.log"
