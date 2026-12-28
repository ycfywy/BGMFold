#!/usr/bin/env bash
# One independent GB.RNA-1.6B job per card.
set -euo pipefail
cd "$(dirname "$0")/.."
suite=$1
shift
encoder="${ENCODER_PATH:-$HOME/code/model/genbio/0}"
gpus=0,1,2,3,4,5,6,7
case "$suite" in
  cpt)
    gpus="${CPT_GPUS:-0,1,2}"
    [[ $gpus =~ ^[0-9]+,[0-9]+,[0-9]+$ ]] || { echo "Set CPT_GPUS to three GPU indices" >&2; exit 2; }
    stage=tr0_100
    extra=(--p2 --groups contact_only contact_pairedness contact_pairtype) ;;
  p2)
    stage=tr0_100_tr1_40
    extra=(--p2) ;;
  *) echo "Unknown training suite: $suite" >&2; exit 2 ;;
esac
prefix="bgmfold_$suite"
root="/tmp/$prefix"
case "${1:-}" in
  "") run="${prefix}_$(date +%Y%m%d_%H%M%S)" ;;
  --dry-run)
    tmp=$(mktemp -d /tmp/bgmfold_plan.XXXXXX)
    CUDA_VISIBLE_DEVICES="$gpus" bash scripts/train_bprna_cptm.sh "${extra[@]}" \
      --dry-run --encoder-path "$encoder" --output "$tmp"
    exit 0 ;;
  --results)
    dir=$(cat "$root/latest")
    if [[ ! -f "$dir/training/training_status.json" ]]; then
        tail -12 "$dir/launcher.log"
        exit 0
    fi
    python3 - "$dir/training" <<'PY'
import json, sys
from pathlib import Path
folder = Path(sys.argv[1])
print("VL0-selected checkpoint and latest scheduled evaluation")
print(f"{'Run':21} {'Test':17} {'BestEp':>6} {'VL0':>7} {'P':>7} {'R':>7} {'F1':>7} {'LastEp':>7} {'LastF1':>7}")
for name in json.loads((folder / "training_status.json").read_text())["models"]:
    logs = folder / name / "logs"
    path = logs / "best_test.json"
    if not path.is_file():
        print(name, "pending")
        continue
    b = json.loads(path.read_text())
    m = b["metrics"]
    history = logs / "evaluations.json"
    last = json.loads(history.read_text())[-1] if history.is_file() else None
    recent = f"{last['epoch']:7} {last['f1']:7.4f}" if last else "      -       -"
    print(f"{name:21} {b['dataset']:17} {b['best_epoch']:6} {b['vl0_f1']:7.4f} "
          f"{m['precision']:7.4f} {m['recall']:7.4f} {m['f1']:7.4f} {recent}")
PY
    exit 0 ;;
  --status)
    dir=$(cat "$root/latest")
    echo "$dir"
    python3 - "$dir" <<'PY'
import json, re, sys
from pathlib import Path
folder = Path(sys.argv[1])
status = folder / "training/training_status.json"
if status.is_file():
    print(f"{'Run':21} GPU  Status      Epoch  Step          Loss    Eval   VL0 F1   Test F1")
    for name, state in json.loads(status.read_text())["models"].items():
        path = folder / "training" / name / "logs/launcher.log"
        text = path.read_text(errors="replace") if path.exists() else ""
        train = re.findall(r"\[Train\] epoch=(\d+) (?:step=(\d+/\d+)|finished\.).*?loss=([\d.e+-]+)", text)
        epoch, step, loss = train[-1] if train else ("-", "-", "-")
        def score(split):
            vals = re.findall(r"\[Eval:" + split + r"\].*? f1=([\d.]+)", text)
            return vals[-1] if vals else "-"
        history = path.with_name("evaluations.json")
        if history.is_file():
            last = json.loads(history.read_text())[-1]
            scores = f"{last['epoch']:4}   {last['vl0_f1']:.4f}   {last['f1']:.4f}"
        elif folder.parent.name.startswith(("bgmfold_p2_", "bgmfold_cpt_")):
            scores = "   -        -        -"
        else:
            scores = f"   -   {score('val'):7}  {score('test')}"
        print(f"{name:21} {str(state['gpu']):4} {state['status']:11} {epoch:5}  {step or 'done':12}  {loss:6}  {scores}")
        if state.get("error"):
            print(state["error"])
PY
    tail -n 5 "$dir/launcher.log"
    if [[ -f "$dir/exit_code" ]]; then echo "EXIT_CODE=$(cat "$dir/exit_code")"; fi
    exit 0 ;;
  *) echo "Usage: $0 {p2|cpt} [--status | --results | --dry-run]" >&2; exit 2 ;;
esac
mkdir -p "$root/$run"
dir=$(mktemp -d "$root/$run/$stage.XXXXXX")
export CUDA_VISIBLE_DEVICES="$gpus" HF_HUB_OFFLINE=1
export BGMFOLD_RNABERT_INIT_GUARD=1 BGMFOLD_VERIFY_GBRNA_WEIGHTS=1
nohup bash -eu -o pipefail -c '
  dir=$1
  suite=$2
  shift 2
  trap '\''rc=$?; echo "$rc" > "$dir/exit_code"; echo "EXIT_CODE=$rc"'\'' EXIT
  python3 - "$dir" "$suite" <<PY
import json, os, sys
import torch, tensorboard, pyarrow, transformers, yaml
from pathlib import Path
from bgmfold.training.profile_bprna import gpu_info
if sys.argv[2] in ("p2", "cpt"):
    import pyarrow.parquet as pq
    splits = [("bprna-spot0/train",10814), ("bprna-spot0/validation",1300), ("bprna-spot0/test",1305)]
    if sys.argv[2] == "p2":
        splits.extend([("bprna-tr1-depfold/train",20431), ("bprna-new/test",5401)])
    for dataset, count in splits:
        actual = pq.read_metadata(f"data/{dataset}.parquet").num_rows
        if actual != count:
            raise ValueError(f"{dataset} expected {count} RNAs, got {actual}")
indices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
if torch.cuda.device_count() != len(indices) or len(set(indices)) != len(indices):
    raise SystemExit(f"Expected distinct visible CUDA devices: {indices}")
cards = {i: gpu_info(i) for i in indices}
print(cards, flush=True)
(Path(sys.argv[1]) / "cards.json").write_text(json.dumps(cards))
for folder in ("output", "summary", "save_checkpoint"):
    if not (Path("/primus_oss") / folder).is_dir():
        raise SystemExit(f"Check /primus_oss/{folder} mount")
PY
  export BGMFOLD_PACKED_GPU_INFO="$(cat "$dir/cards.json")"
  bash scripts/train_bprna_cptm.sh "$@"
' bash "$dir" "$suite" --encoder-path "$encoder" \
  --output "$dir/training" --summary-root "/primus_oss/summary/$run" \
  --checkpoint-root "/primus_oss/save_checkpoint/$run/$stage" \
  --archive-root "/primus_oss/output/$run/$stage" "${extra[@]}" \
  > "$dir/launcher.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$dir/pid"
echo "$run" > "$root/latest_run"
echo "$dir" > "$root/latest"
echo "RUN=$run STAGE=$stage PID=$pid"
echo "LOG=$dir/launcher.log"
echo "OUTPUT=/primus_oss/output/$run/$stage"
