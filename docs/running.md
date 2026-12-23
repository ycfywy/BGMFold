# 运行实验与查看结果 / Run guide

[中文总览](../README.zh-CN.md) · [English overview](../README.md) · [训练方案](training.md) · [评分协议](evaluation.md) · [数据](../data/README.md)

以下是独立的 Bash 示例。先在同一个终端完成环境检查，再选择一个实验。示例沿用 Primus 的本地工作目录和持久化挂载。其他环境可通过 bpRNA、RNAStrAlign 和逐层预测入口的路径参数指定输出位置。ArchiveII 和融合 A/B 的封装脚本直接使用 `/primus_oss`。

Run the setup check from the BGMFold root, then choose one command block. These examples use Primus mounts and a fresh directory per run. Keep the printed working directory for progress checks. For seven-GPU fusion, GPU 6 stays free. The ArchiveII example expects eight idle GPUs and can also run serially with `CUDA_VISIBLE_DEVICES=6`.

## Setup

在 BGMFold 根目录执行。将 `ENCODER_PATH` 指向含 `config.json`、索引和全部权重分片的目录。也可使用 `/primus_source_checkpoint/0`。下列检查不会安装依赖或改动环境中的包。

```bash
export ENCODER_PATH="${ENCODER_PATH:-$HOME/code/model/genbio/0}"
test -s "$ENCODER_PATH/config.json" || echo "Missing $ENCODER_PATH/config.json"
python3 -c 'import torch, yaml, pandas, pyarrow, tensorboard, transformers; print(torch.__version__, torch.cuda.device_count())'
nvidia-smi
```

每段命令都会生成一个新的运行名。记录打印的目录和 PID，PID 对应外层启动脚本。后台提交后检查日志确认训练已开始。每张卡运行一个独立模型，批量按单卡计算。

## bpRNA

默认训练七个 TR0 模型和一个 TR1 模型。单独跑完整模型时，将可见卡改为 `0`，在脚本名后加 `--groups full`。仅跑 CPT 时用三张卡和 `--groups contact_only contact_pairedness contact_pairtype`。

```bash
run="bgmfold_bprna_$(date +%Y%m%d_%H%M%S)"
dir="/tmp/bgmfold_bprna/$run"
mkdir -p "$dir"
nohup env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  bash scripts/train_bprna_cptm.sh --encoder-path "$ENCODER_PATH" \
  --output "$dir/training" --summary-root "/primus_oss/summary/$run" \
  --checkpoint-root "/primus_oss/save_checkpoint/$run" \
  --archive-root "/primus_oss/output/$run" \
  > "$dir/launcher.log" 2>&1 < /dev/null &
echo "$!" > "$dir/launcher.pid"
bp_train="$dir/training"
echo "$dir PID=$!"
```

## Fusion

七卡复测跳过 A_full，保留完整 B 组。GPU 0、1、2 分别运行 A 组 1D、2D、拼接，3、4、5、7 分别运行 B 组 1D、2D、拼接、门控。脚本会等待所选卡全部空闲。完整复测时改为 `0,1,2,3,4,5,6,7` 并去掉 `--skip-a-full`。

```bash
run="bgmfold_fusion_ab7_$(date +%Y%m%d_%H%M%S)"
root=/tmp/bgmfold_fusion_ab
dir="$root/$run"
mkdir -p "$dir"
echo "$run" > "$root/latest"
nohup env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7 RUN_NAME="$run" \
  ENCODER_PATH="$ENCODER_PATH" bash scripts/train_bprna_fusion_ab.sh --skip-a-full \
  > "$dir/launcher.log" 2>&1 < /dev/null &
echo "$!" > "$dir/launcher.pid"
echo "$dir PID=$!"
```

## RNAStrAlign

单卡训练 40 轮。使用下方 [Retest](#retest) 的独立评测命令得到含假结子集和跨数据集结果。

```bash
run="bgmfold_rnastralign_$(date +%Y%m%d_%H%M%S)"
dir="/tmp/bgmfold_rnastralign/$run"
mkdir -p "$dir"
nohup env CUDA_VISIBLE_DEVICES=0 bash scripts/train_rnastralign.sh \
  --encoder-path "$ENCODER_PATH" --output "$dir/training" \
  --summary-root "/primus_oss/summary/$run" \
  --checkpoint-root "/primus_oss/save_checkpoint/$run" \
  --archive-root "/primus_oss/output/$run" \
  > "$dir/launcher.log" 2>&1 < /dev/null &
echo "$!" > "$dir/launcher.pid"
rsa_model="$dir/training/rnastralign"
echo "$dir PID=$!"
```

## ArchiveII

九折均训练 10 轮，每轮验证和测试。示例用八卡并行，5S 接替最先空闲的卡。改为 `CUDA_VISIBLE_DEVICES=6` 即可单卡串行。启动时所选卡需要空闲。数据默认从项目内 `data/archiveii_lofo/rna_ss_data.zip` 读取，外部副本用 `ARCHIVEII_ZIP` 指定。

```bash
run="bgmfold_archiveii_10e_$(date +%Y%m%d_%H%M%S)"
root=/tmp/bgmfold_archiveii
dir="$root/$run"
mkdir -p "$dir"
echo "$run" > "$root/latest_10e"
nohup env -u STOP_FUSION_RUN CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  RUN_NAME="$run" ENCODER_PATH="$ENCODER_PATH" bash scripts/train_archiveii.sh \
  > "$dir/launcher.log" 2>&1 < /dev/null &
echo "$!" > "$dir/launcher.pid"
echo "$dir PID=$!"
```

## Progress

上述四种训练使用同一套查看命令。重新连接后选取目标目录。普通 bpRNA 和 RNAStrAlign 使用启动时打印的 `dir`。

```bash
# ArchiveII
root=/tmp/bgmfold_archiveii
dir="$root/$(cat "$root/latest_10e")"
# Fusion A/B 改用下面两行
# root=/tmp/bgmfold_fusion_ab
# dir="$root/$(cat "$root/latest")"
```

```bash
tail -20 "$dir/launcher.log"
for f in "$dir"/training/*/logs/launcher.log; do
  [ -f "$f" ] || continue
  echo "=== $(basename "$(dirname "$(dirname "$f")")") ==="
  grep -E '\[Train\]|\[Eval:|\[ArchiveII test\]|ERROR|Traceback' "$f" | tail -4
done
if [ -f "$dir/training/training_status.json" ]; then
  python3 - "$dir/training/training_status.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    state = json.load(f)
print(state.get("status"), "exit", state.get("exit_code"))
for role, row in state["models"].items():
    print(role, row.get("gpu"), row.get("status"), row.get("error", ""))
PY
fi
if [ -f "$dir/launcher.exit" ]; then cat "$dir/launcher.exit"; fi
```

`launcher.exit` 由 ArchiveII 和融合 A/B 脚本写入，0 表示成功退出。脚本启动检查失败时可能还没有 `training_status.json`。检查总日志中的 `ERROR`、`Traceback` 和末尾状态。日志中的 SM 采样警告仅说明该硬件计数器不可用。

| 结果 | 上述命令对应的位置 |
|---|---|
| 计划配置、实际配置 | `$dir/training/<role>/configs/training.yaml`、`$dir/training/<role>/resolved_config.yaml` |
| 训练曲线、最佳模型复测 | `/primus_oss/summary/<run>/<role>/tensorboard/` 下的事件文件与 `final_best_model.json` |
| 权重 | `$dir/training/<role>/checkpoints/`，发布到 `/primus_oss/save_checkpoint/<run>/<role>/` |
| 训练归档 | `/primus_oss/output/<run>/<role>.zip`，包含日志、配置和 TensorBoard，权重单独存储 |
| 融合复测 | 同一输出目录下的 `fusion_ab.csv`、`fusion_ab_results.zip` |
| 九折评测 | 同一输出目录下的 `archiveii_summary.csv`、`archiveii_all_results.zip` |

从同一 `dir` 打开 TensorBoard，端口已占用时更换端口号。

```bash
nohup tensorboard --logdir "/primus_oss/summary/$(basename "$dir")" \
  --host 127.0.0.1 --port 6006 > "$dir/tensorboard.log" 2>&1 < /dev/null &
echo "TensorBoard PID=$!"
```

### 查看九折分数

将 `dir` 指向上面选定的 ArchiveII 运行目录。每个家族分别读取固定第 10 轮和验证最优轮的测试结果。每种口径集齐九折后才计算平均值。缺失项显示为 `--`。

```bash
python3 - "${dir:?Set ArchiveII run directory}/training" <<'PY'
import json, sys
from pathlib import Path
from statistics import mean
base = Path(sys.argv[1])
files = ["archiveii_test_epoch_0010.json", "archiveii_result.json"]
scores = [[], []]
print(f"{'Family':12} {'E10 exact':>10} {'E10 shift':>10} {'Best ep':>9} {'Exact':>10} {'Shift':>10}")
for family in "5s srp tRNA tmRNA RNaseP grp1 16s telomerase 23s".split():
    row = [f"{family:12}"]
    for i, filename in enumerate(files):
        path = base / family / "logs" / filename
        result = json.loads(path.read_text()) if path.exists() else {}
        if i == 1:
            row.append(f"{result.get('best_epoch', '--'):>9}")
        if result:
            metrics = result["metrics"]
            pair = metrics["exact_f1"], metrics["relaxed_f1"]
            scores[i].append(pair)
            row.extend(f"{v:10.4f}" for v in pair)
        else:
            row.extend(["        --"] * 2)
    print(*row)
for label, values in zip(["Epoch 10", "Validation best"], scores):
    if len(values) == 9:
        exact, shift = map(mean, zip(*values))
        print(f"{label}  Exact={exact:.4f}  Shift={shift:.4f}")
PY
```

## Retest

以下两段分别使用已完成的 RNAStrAlign 和 bpRNA 训练目录。换终端时先将 `rsa_model` 设为该次运行的 `training/rnastralign`，将 `bp_train` 设为 bpRNA 的 `training`。在空闲 GPU 上分别执行。独立评测先写本地新目录，结束后将 `analysis_bundle.zip` 复制到持久化输出目录。

```bash
out="/tmp/bgmfold_rsa_eval_$(date +%Y%m%d_%H%M%S)"
nohup env CUDA_VISIBLE_DEVICES=0 bash scripts/evaluate_rnastralign.sh \
  --checkpoint "${rsa_model:?Set rsa_model}/checkpoints/best.pt" \
  --config "$rsa_model/resolved_config.yaml" --output "$out" \
  > "$out.log" 2>&1 < /dev/null &
echo "$out PID=$!"
```

```bash
out="/tmp/bgmfold_ts0_eval_$(date +%Y%m%d_%H%M%S)"
nohup env CUDA_VISIBLE_DEVICES=0 bash scripts/evaluate_bprna.sh \
  --checkpoint "M=${bp_train:?Set bp_train}/full/checkpoints/best.pt" \
  --selection validation_scan --output "$out" \
  > "$out.log" 2>&1 < /dev/null &
echo "$out PID=$!"
```

## CPT

使用同一轮已完成的 C、P、T。`bp_train` 指向含 `training_status.json` 和三个组目录的父目录。

```bash
out="/tmp/bgmfold_cpt_$(date +%Y%m%d_%H%M%S)"
nohup env CUDA_VISIBLE_DEVICES=0 bash scripts/analyze_cpt.sh \
  --training-run "${bp_train:?Set bp_train}" --output "$out" \
  > "$out.log" 2>&1 < /dev/null &
echo "$out PID=$!"
```

查看上述任一种复测的日志。确认已成功完成后再执行最后一行。

```bash
tail -15 "$out.log"
test -s "$out/analysis_bundle.zip" && cp "$out/analysis_bundle.zip" "/primus_oss/output/$(basename "$out").zip"
```

## Attention

单模型默认分析 bpRNA 和 RNAStrAlign.600 的三个划分。可加 `--limit 8` 做每个划分的小样本检查。四卡比较需要按[模型目录](../models/pretrained/README.md)放置四套文件。

```bash
out="/tmp/bgmfold_gbrna_$(date +%Y%m%d_%H%M%S)"
nohup env CUDA_VISIBLE_DEVICES=0 bash scripts/analyze_attention.sh \
  --encoder-family gbrna --encoder-path "$ENCODER_PATH" --out "$out" \
  --archive "/primus_oss/output/$(basename "$out").zip" \
  > "$out.log" 2>&1 < /dev/null &
echo "$out PID=$!"
```

```bash
out="/tmp/bgmfold_four_$(date +%Y%m%d_%H%M%S)"
nohup env CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/analyze_attention_four.sh \
  "$PWD/models/pretrained" "$out" > "$out.log" 2>&1 < /dev/null &
echo "$out PID=$!"
```

```bash
tail -12 "$out.log"
for f in "$out"/logs/*.log; do
  [ -f "$f" ] && tail -3 "$f"
done
```

四卡比较完成后，`comparison/attention_four_models_common.zip` 只包含共同样本的统计表。需要保留各模型的逐 RNA 数据时，另外归档整个本地目录。

```bash
if [ -s "$out/comparison/attention_four_models_common.zip" ]; then
  nohup bash -c 'python3 -m zipfile -c "$1.zip" "$1" && cp "$1.zip" /primus_oss/output/' \
    _ "$out" > "$out.pack.log" 2>&1 < /dev/null &
fi
```

## Layers

冻结 GB.RNA，依次训练全部 32 个逐层预测头。这里的 `--encoder` 指向完整的预训练目录。

```bash
run="bgmfold_layers_$(date +%Y%m%d_%H%M%S)"
out="/tmp/$run"
nohup env CUDA_VISIBLE_DEVICES=0 bash scripts/train_attention_layers.sh \
  --encoder "$ENCODER_PATH" --summary "/primus_oss/summary/$run" \
  --work "$out" --checkpoints "/primus_oss/save_checkpoint/$run" \
  --archive "/primus_oss/output/$run.zip" > "$out.log" 2>&1 < /dev/null &
echo "$out PID=$!"
```

```bash
tail -12 "$out.log"
tail -5 "/primus_oss/summary/$run/layer_summary.csv"
```

逐层汇总随每个分组完成而更新。最终应有 32 条结果，另加一行表头。
