#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
dry_run=0
for arg in "$@"; do
    if [[ "$arg" == --dry-run ]]; then dry_run=1; fi
done
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
export HF_HUB_OFFLINE=1 BGMFOLD_VERIFY_GBRNA_WEIGHTS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"

run="${RUN_NAME:?Set RUN_NAME to the experiment name}"
encoder="${ENCODER_PATH:-$HOME/code/model/genbio/0}"
scratch="${BGMFOLD_SCRATCH_ROOT:-/tmp/bgmfold_archiveii}/$run"
mkdir -p "$scratch"
trap 'code=$?; printf "%s\n" "$code" > "$scratch/launcher.exit"; exit "$code"' EXIT

if (( ! dry_run )); then
    [[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "Invalid GPU list" >&2; exit 1; }
    IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
    for gpu in "${devices[@]}"; do
        exec {fd}>"$(dirname "$scratch")/archiveii_gpu_$gpu.lock"
        flock -n "$fd" || { echo "ArchiveII already running on GPU $gpu"; exit 1; }
    done

python3 - "$encoder" <<'PY'
import os
import sys

import pandas
import pyarrow
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter
from bgmfold.gbrna_weight_directory import directory_plan

directory_plan(sys.argv[1], sys.argv[1])
expected = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
if torch.cuda.device_count() != expected:
    raise RuntimeError(f"Expected {expected} CUDA devices, found {torch.cuda.device_count()}")
PY
test -s "$encoder/config.json" || { echo "Missing GB.RNA encoder: $encoder" >&2; exit 1; }
fi

zip="${ARCHIVEII_ZIP:-$ROOT/data/archiveii_lofo/rna_ss_data.zip}"
test -s "$zip" || { echo "Missing ArchiveII data: $zip" >&2; exit 1; }
echo "ArchiveII source=$zip GPUs=$CUDA_VISIBLE_DEVICES output=$scratch"
python3 -m bgmfold.data.archiveii --zip "$zip" --output "$scratch/data"

if (( ! dry_run )); then
    gpu_pids() {
        nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader
    }
    busy=$(gpu_pids)
    if [[ -n "${STOP_FUSION_RUN:-}" ]]; then
        python3 scripts/stop_fusion_ab.py "$STOP_FUSION_RUN"
        for attempt in {1..60}; do
            busy=$(gpu_pids)
            [[ -z "$busy" ]] && break
            sleep 2
        done
    fi
    [[ -z "$busy" ]] || { echo "GPU still busy (PID $busy), leaving processes alone"; exit 1; }
fi

python3 -m bgmfold.training.run --experiment archiveii \
    --encoder-path "$encoder" \
    --data-root "$scratch/data" \
    --output "$scratch/training" \
    --summary-root "/primus_oss/summary/$run" \
    --checkpoint-root "/primus_oss/save_checkpoint/$run" \
    --archive-root "/primus_oss/output/$run" "$@"
