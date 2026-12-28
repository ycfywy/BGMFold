# BGMFold

[English](README.md) · [快速开始](#快速开始) · [数据划分](data/README.md) · [评测指标](docs/evaluation.md)

BGMFold 从单条 RNA 序列预测二级结构。模型结合 GB.RNA-1.6B 的核苷酸表征和注意力图，为候选碱基对打分，再从接触图中解码出配对关系。

**Powered by GenBio AI** · [第三方声明](THIRD_PARTY.md)

## Model Availability

BGMFold 训练好的模型权重可从科大云盘下载。

- [bpRNA 训练权重](https://pan.ustc.edu.cn/share/index/078f2892a4e14cb2b391)
- [RNAStrAlign 训练权重](https://pan.ustc.edu.cn/share/index/cc1b94e1ab04400c8090)
- [ArchiveII 家族留出实验](https://pan.ustc.edu.cn/share/index/18caf0e744c24fb8abe9)

从头训练下游模型或分析注意力时，另需下载预训练编码器 [GB.RNA-1.6B](https://huggingface.co/genbio-ai/GB.RNA-1.6B)。使用完整的 BGMFold 权重做独立评测时，可以跳过编码器下载。

## 实验总览

| 实验 | 要回答的问题 | 运行入口 |
|---|---|---|
| bpRNA 训练与消融 | 两路输入、融合方式和辅助监督各有多少贡献？TR1 训练后在 bpRNA-new 上表现如何？ | [P2 八卡与 CPT 分组训练](#bprna-train) |
| bpRNA 独立评测与 CPT 分析 | TS0 上哪些碱基对预测错了？错误与配对状态或碱基对类型有何关系？ | [单卡评测](#bprna-eval) |
| ArchiveII 跨数据集迁移 | RNAStrAlign 上选出的模型和阈值能否直接用于 ArchiveII？ | [训练与迁移](#transfer) |
| ArchiveII 家族留一 | 训练和验证都未见过某个家族时，模型能否预测该家族的结构？ | [九折训练与评测](#lofo) |
| Attention 结构信号 | 哪些层能定位配对伙伴、恢复茎结构？单层注意力能支持多准确的预测？ | [逐层测量与 CNN 训练](#attention) |

## 训练与评测

### bpRNA 八组训练

[完整模型](bgmfold/models/discriminative_contact_map_model.py)的 1D 分支对两个位置的核苷酸表征投影后取平均，2D 分支使用第 30、31 层的 64 张方向性注意力图（层号从 0 开始）。两路特征通过双向门控相互调制。所有组都训练接触预测头，解码只使用该预测头的分数。

| 默认 GPU | 实验 | `--groups` 参数 | 输入与融合方式 | 辅助监督 |
|---:|---|---|---|---|
| 0 | 1D Only | `1d_only` | 仅核苷酸表征 | 两项 |
| 1 | 2D Only | `2d_only` | 仅注意力图 | 两项 |
| 2 | Concat + MLP | `concat_mlp` | 两路特征拼接后输入 MLP，保留局部卷积 | 两项 |
| 3 | M（完整模型） | `full` | 双向门控 | 配对状态和配对类型 |
| 4 | Concat + MLP，无局部卷积 | `concat_mlp_no_conv` | 拼接后输入 MLP，仅对称化 | 两项 |
| 5 | Attention → Sequence | `attn_to_seq` | 仅注意力调制序列分支 | 两项 |
| 6 | Sequence → Attention | `seq_to_attn` | 仅序列调制注意力分支 | 两项 |
| 7 | bpRNA-new | `bprna_new_tr1` | 双向门控 | 两项 |

前七组在 TR0 上训练 100 轮，在 VL0 上按 Exact 宏 F1 选择权重和阈值，在 TS0 上报告逐条 RNA 等权平均的精确率、召回率和 F1。训练 batch 为 8，评测 batch 为 4，启用 Packed 配对特征计算，每 5 轮验证和测试。验证、测试和独立复测均按原始 contact logit 降序稳定排序，同分保持上三角行优先顺序，每个核苷酸最多保留一个配对。概率阈值转为 logit 后比较，验证指标同分时选较高阈值。

辅助监督消融另训 C、P、T，使用相同的 batch、Packed 和 100 轮配置，并与上表的 M 比较。

| 实验 | `--groups` 参数 | 输入与融合方式 | 辅助监督 |
|---|---|---|---|
| C | `contact_only` | 双向门控 | 无 |
| P | `contact_pairedness` | 双向门控 | 配对状态 |
| T | `contact_pairtype` | 双向门控 | 配对类型 |

**C/P/T/M** 固定融合方式，比较辅助监督。**1D Only、2D Only、Concat + MLP 和 M** 固定两项辅助监督，比较输入和融合方式。两组比较共用同一次 M 训练。其余 P2 对照分别检验局部卷积和两个调制方向。

第八组在 DEPfold TR1 上训练 40 轮，用 VL0 选模，每 5 轮在 5,401 条原始 bpRNA-new 序列上测试。由于 [TR1](data/bprna-tr1-depfold/README.md) 含有从 bpRNA-new 序列衍生的突变体，单独报告这组结果。

### 两种 ArchiveII 评测

| 项目 | 跨数据集迁移 | 家族留一（LOFO） |
|---|---|---|
| 测试数据 | ArchiveII.600，3,911 条，≤600 nt | ArchiveII 九折，3,865 条，≤512 nt |
| 训练 | 在 RNAStrAlign.600 上训练一次，共 40 轮 | 每折留出一个完整家族，独立训练 10 轮 |
| 选模与阈值 | 按 RNAStrAlign 验证集 Exact F1 选择，迁移时保持不变 | 按各折验证集 Shift F1 选择 |
| 报告结果 | 对所有 RNA 等权平均的 Exact F1 | 每个家族的 Exact 和 Shift F1，再对九个家族等权平均 |

Exact 要求配对两端完全一致。Shift 允许其中一端偏移一个核苷酸。这两种实验的[样本范围](data/README.md#archiveii)和汇总方式不同，分数不宜直接比较。

### 注意力中的结构信号

- **直接测量**。冻结编码器，在 bpRNA 和 RNAStrAlign.600 的训练、验证、测试集上逐层计算真实配对伙伴的归一化排名、平均茎覆盖率，以及覆盖率达到 50%、75%、100% 的茎所占比例。四模型比较只统计共同样本。
- **逐层预测**。冻结 GB.RNA，分别用每层的 32 张注意力图训练一个 CNN，共 32 个。每个 CNN 在 TR0 上训练 20 轮，用 VL0 选模，再按层对齐 TS0 F1、平均精度（AP）与[结构指标](docs/attention.md)。

## 快速开始

### 安装与准备

在包含 `pyproject.toml` 和 `scripts/` 的仓库根目录使用 Linux Bash。示例需要 Python 3.10+、支持 BF16 的 NVIDIA GPU 和匹配 CUDA 的 PyTorch。[数据文件](data/README.md)已随仓库提供。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
python3 -c 'import torch; print(torch.__version__, torch.cuda.device_count())'
nvidia-smi
```

在同一终端设置路径，确认上面打印的 GPU 数量满足所选实验的要求。下面的命令在前台运行。每次重新训练或评测都要使用新的输出目录，保留原来的 `OUT` 便于读取已有权重。

```bash
export OUT="$PWD/outputs/$(date +%Y%m%d_%H%M%S)"
export ENCODER_PATH="$PWD/models/pretrained/gbrna"
mkdir -p "$OUT"
echo "$OUT"
```

训练和注意力分析需要完整的 GB.RNA 权重。若已有本地副本，把 `ENCODER_PATH` 指向含 `config.json`、权重索引和全部分片的目录。否则使用 Hugging Face CLI 下载。

```bash
hf download genbio-ai/GB.RNA-1.6B --local-dir "$ENCODER_PATH" --exclude "*safetensors*"
```

<a id="bprna-train"></a>
### bpRNA 训练

**八卡启动 P2 全部八组**。每张卡独立训练一个模型，分配顺序见上表。只想检查配置时，在命令末尾加 `--dry-run` 并把输出改为 `"$OUT/plan"`。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/train_bprna_cptm.sh \
  --encoder-path "$ENCODER_PATH" --output "$OUT/bprna"
```

**按需训练**。单组训练和八卡示例共用 `$OUT/bprna`，使用该目录时选择其中一种。CPT 三组使用单独的输出目录，可复用 P2 的 M。

三卡训练 C、P、T，与 P2 的 M 组成辅助监督消融。

```bash
CUDA_VISIBLE_DEVICES=0,1,2 bash scripts/train_bprna_cptm.sh \
  --groups contact_only contact_pairedness contact_pairtype \
  --encoder-path "$ENCODER_PATH" --output "$OUT/cpt_training"
```

三卡训练 1D Only、2D Only 和 Concat + MLP。

```bash
CUDA_VISIBLE_DEVICES=0,1,2 bash scripts/train_bprna_cptm.sh \
  --groups 1d_only 2d_only concat_mlp \
  --encoder-path "$ENCODER_PATH" --output "$OUT/features"
```

单卡训练完整模型。可将 `group` 换成表中任一组名。

```bash
group=full
CUDA_VISIBLE_DEVICES=0 bash scripts/train_bprna_cptm.sh \
  --groups "$group" --encoder-path "$ENCODER_PATH" --output "$OUT/bprna"
```

单卡在 TR1 上训练并自动评测 bpRNA-new。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_bprna_cptm.sh \
  --groups bprna_new_tr1 --encoder-path "$ENCODER_PATH" --output "$OUT/tr1"
```

每组的验证最优权重保存在 `<输出目录>/<组名>/checkpoints/best.pt`，对应测试结果在同组的 `logs/best_test.json`。逐次验证和测试结果保存在 `logs/evaluations.json`。

<a id="bprna-eval"></a>
### bpRNA 独立评测与 CPT 错误分析

**单卡评测完整模型**。默认示例使用上面训练得到的 M。使用下载的权重时，将 `M=` 后的路径换成完整模型文件。脚本在 VL0 上选阈值，再评测 TS0，结果见 `$OUT/ts0/reports/M/all_results.csv`。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/evaluate_bprna.sh \
  --checkpoint "M=$OUT/bprna/full/checkpoints/best.pt" \
  --selection validation_scan --output "$OUT/ts0"
```

**单卡分析 C、P、T**。使用上面 CPT 三组训练生成的三个组目录和 `training_status.json`。在 `$OUT/cpt/reports/tables/` 查看 TS0 总分、配对状态错误和按碱基对类型统计的结果。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/analyze_cpt.sh \
  --training-run "$OUT/cpt_training" --output "$OUT/cpt"
```

<a id="transfer"></a>
### ArchiveII 跨数据集迁移

先用单卡训练 RNAStrAlign 模型。已有权重时可跳过训练。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_rnastralign.sh \
  --encoder-path "$ENCODER_PATH" --output "$OUT/rsa"
```

单卡评测时使用该次训练的 `best.pt` 和 `resolved_config.yaml`。若使用下载的标准 RNAStrAlign 权重，将 `--checkpoint` 换成实际文件路径。若没有随附配置，可省略 `--config` 参数以使用[默认配置](configs/train_rnastralign_multitask.yaml)。

```bash
model="$OUT/rsa/rnastralign"
CUDA_VISIBLE_DEVICES=0 bash scripts/evaluate_rnastralign.sh \
  --checkpoint "$model/checkpoints/best.pt" --config "$model/resolved_config.yaml" \
  --output "$OUT/transfer"
```

`$OUT/transfer/reports/result.json` 包含 RNAStrAlign 测试集（2,574 条）、其中含假结的子集（364 条）和 ArchiveII.600（3,911 条）的分数。含假结子集按整条 RNA 计分。

<a id="lofo"></a>
### ArchiveII 家族留一

下面的脚本需要 `flock` 和空闲 GPU。它会自动转换仓库内的 CT 压缩包并完成九折训练与评测。八卡先运行八折，第九折在首张释放的卡上启动。单卡串行时改为 `CUDA_VISIBLE_DEVICES=0`。

```bash
env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  BGMFOLD_SCRATCH_ROOT="$OUT" RUN_NAME=lofo \
  bash scripts/train_archiveii.sh \
  --summary-root "$OUT/lofo/summary" \
  --checkpoint-root "$OUT/lofo/checkpoints" \
  --archive-root "$OUT/lofo/results"
```

查看 `$OUT/lofo/results/archiveii_summary.csv`。九折全部完成后，`Average` 行给出家族等权均值。

<a id="attention"></a>
### Attention 评测与逐层训练

**单卡测量 GB.RNA**。默认分析两个数据集的全部划分。加上 `--limit 8` 可先检查每个划分的 8 条样本。逐层统计见 `$OUT/attention/datasets/<数据集>/gbrna/layer_summary.csv`。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/analyze_attention.sh \
  --encoder-family gbrna --encoder-path "$ENCODER_PATH" --out "$OUT/attention"
```

**四卡比较四个编码器**。先将 GB.RNA 放到 `models/pretrained/gbrna`，再安装可选依赖并下载其余三个模型。共同样本上的逐层均值见 `$OUT/four/comparison/common_layer_means.csv`。

```bash
python3 -m pip install -e '.[attention]'
hf download multimolecule/rinalmo-giga --local-dir models/pretrained/rinalmo
hf download multimolecule/rnafm --local-dir models/pretrained/rnafm
hf download multimolecule/rnaernie --local-dir models/pretrained/rnaernie

CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/analyze_attention_four.sh \
  "$PWD/models/pretrained" "$OUT/four"
```

**单卡训练 32 个逐层 CNN**。该脚本直接从冻结的 GB.RNA 提取特征，可独立运行。各层的 TS0 F1 和 AP 见 `$OUT/layers/summary/layer_summary.csv`。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_attention_layers.sh \
  --encoder "$ENCODER_PATH" --work "$OUT/layers/work" \
  --summary "$OUT/layers/summary" --checkpoints "$OUT/layers/checkpoints"
```

[训练配置](docs/training.md) · [后台运行与日志](docs/running.md) · [结构信号与 F1 的相关性分析](docs/attention.md#compare-f1-with-the-structural-profiles) · [复现检查](docs/validation.md)
