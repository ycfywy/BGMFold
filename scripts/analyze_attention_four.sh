#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
if [[ $# != 2 ]]; then
  echo "Usage: bash scripts/analyze_attention_four.sh MODEL_ROOT OUTPUT" >&2
  exit 2
fi
model_root=$1
out=$2
IFS=, read -ra gpu <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
if (( ${#gpu[@]} != 4 )); then
  echo "Select four GPUs through CUDA_VISIBLE_DEVICES" >&2
  exit 2
fi
families=(gbrna rinalmo rnafm rnaernie)
for family in "${families[@]}"; do
  test -s "$model_root/$family/config.json" || { echo "Missing $model_root/$family/config.json" >&2; exit 1; }
done
mkdir -p "$out/logs"
pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' INT TERM
for index in 0 1 2 3; do
  family=${families[$index]}
  policy=()
  if [[ "$family" == rnaernie ]]; then policy=(--overlength skip); fi
  CUDA_VISIBLE_DEVICES="${gpu[$index]}" python3 -m bgmfold.attention.analyze \
    --encoder-family "$family" --encoder-path "$model_root/$family" --out "$out/$family" \
    "${policy[@]}" > "$out/logs/$family.log" 2>&1 &
  pids+=("$!")
  printf '%s GPU=%s PID=%s\n' "$family" "${gpu[$index]}" "$!"
done
failed=0
for index in 0 1 2 3; do
  if ! wait "${pids[$index]}"; then
    echo "Failed: ${families[$index]}. See $out/logs/${families[$index]}.log" >&2
    failed=1
  fi
done
(( failed == 0 )) || exit 1
python3 -m bgmfold.attention.compare --run-root "$out"
