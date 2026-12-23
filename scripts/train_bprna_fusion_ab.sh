#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
default_devices=0,1,2,3,4,5,6,7
dry_run=0
for arg in "$@"; do
    case "$arg" in
        --skip-a-full) default_devices=0,1,2,3,4,5,7 ;;
        --dry-run) dry_run=1 ;;
    esac
done
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$default_devices}"
run="${RUN_NAME:?Set RUN_NAME to a new experiment name}"
encoder="${ENCODER_PATH:-$HOME/code/model/genbio/0}"
scratch="${BGMFOLD_SCRATCH_ROOT:-/tmp/bgmfold_fusion_ab}/$run"
mkdir -p "$scratch"
trap 'rc=$?; echo "$rc" > "$scratch/launcher.exit"' EXIT

if [[ "$dry_run" == 0 ]]; then
    exec 9>"$(dirname "$scratch")/fusion_ab.lock"
    flock -n 9 || { echo "Another fusion A/B launcher is active"; exit 1; }
    python3 - "$encoder" "$default_devices" <<'PY'
import json, os, sys, time
from pathlib import Path
import pandas, pyarrow.parquet as pq, torch, yaml
from torch.utils.tensorboard import SummaryWriter

enc = Path(sys.argv[1])
shards = set(json.loads((enc / "pytorch_model.bin.index.json").read_text())["weight_map"].values())
for f in ["config.json", *shards]:
    if not (enc / f).stat().st_size:
        raise ValueError(f"Empty encoder file: {f}")
for split, n in [("train", 10814), ("validation", 1300), ("test", 1305)]:
    if pq.read_metadata(f"data/bprna-spot0/{split}.parquet").num_rows != n:
        raise ValueError(f"Unexpected bpRNA {split} split")
devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
expected = len(sys.argv[2].split(","))
if len(devices) != expected or len(set(devices)) != expected or torch.cuda.device_count() != expected:
    raise RuntimeError(f"Expected {expected} distinct visible CUDA GPUs, got {devices}")
print(f"Preflight OK. Waiting for GPUs {','.join(devices)} to be free.")
# NVML queries through nvidia-smi do not allocate CUDA contexts on busy cards.
import subprocess
def busy_gpus():
    text = subprocess.check_output(["nvidia-smi", "-i", ",".join(devices),
        "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"], text=True)
    usage = dict(line.split(", ") for line in text.strip().splitlines())
    if len(usage) != expected:
        raise RuntimeError("Could not verify all selected devices")
    active = subprocess.check_output(["nvidia-smi", "-i", ",".join(devices), "--query-compute-apps=gpu_uuid",
        "--format=csv,noheader"], text=True).splitlines()
    return sum(gpu in active or int(mib) > 1024 for gpu, mib in usage.items())
while True:
    busy = busy_gpus()
    if not busy:
        time.sleep(15)
        if not busy_gpus():
            break
    print(f"Waiting for GPUs ({busy}/{expected} busy), rechecking in 60 s.")
    time.sleep(60)
PY
fi

python3 -m bgmfold.training.run --experiment fusion_ab \
    --encoder-path "$encoder" --output "$scratch/training" \
    --summary-root "/primus_oss/summary/$run" \
    --checkpoint-root "/primus_oss/save_checkpoint/$run" \
    --archive-root "/primus_oss/output/$run" "$@"
