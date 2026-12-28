# BGMFold

[简体中文](README.zh-CN.md) · [Quick start](#quick-start) · [Datasets](data/README.md) · [Metrics](docs/evaluation.md)

BGMFold predicts RNA secondary structure from a single sequence. It combines nucleotide embeddings and attention maps from GB.RNA-1.6B to score candidate base pairs, then decodes the contact map into a set of pairs.

**Powered by GenBio AI** · [Third-party notices](THIRD_PARTY.md)

## Model Availability

Download trained BGMFold checkpoints from USTC Pan.

- [bpRNA checkpoints](https://pan.ustc.edu.cn/share/index/078f2892a4e14cb2b391)
- [RNAStrAlign checkpoints](https://pan.ustc.edu.cn/share/index/cc1b94e1ab04400c8090)
- [ArchiveII family holdout experiments](https://pan.ustc.edu.cn/share/index/18caf0e744c24fb8abe9)

Training and attention analysis also require the pretrained [GB.RNA-1.6B encoder](https://huggingface.co/genbio-ai/GB.RNA-1.6B). You can skip the encoder download for standalone evaluation of a complete BGMFold checkpoint.

## Experiment overview

| Experiment | Question | Run |
|---|---|---|
| bpRNA training and ablations | How much do input features, fusion and auxiliary tasks contribute? How well does a TR1 model predict bpRNA-new structures? | [Eight P2 runs and CPT controls](#bprna-train) |
| bpRNA evaluation and CPT analysis | Which pairs does the model get wrong on TS0? How do errors vary with pairedness and pair type? | [Evaluate on one GPU](#bprna-eval) |
| ArchiveII transfer | How well does a RNAStrAlign model transfer with its original cutoff? | [Train and transfer](#transfer) |
| ArchiveII family holdout | Can the model predict a family excluded from training and validation? | [Run nine folds](#lofo) |
| Structural signals in attention | Which layers locate partners and recover stems? How accurately can a single layer predict contacts? | [Measure attention and train CNNs](#attention) |

## Training and evaluation

### Eight bpRNA training runs

The [full model](bgmfold/models/discriminative_contact_map_model.py) averages projected nucleotide embeddings at the two candidate positions in its 1D branch. Its 2D branch uses all 64 directional attention maps from layers 30 and 31 (zero-based). Each branch gates the other. All models train a contact head, and only its scores determine the decoded pairs.

| Default GPU | Experiment | `--groups` value | Features and fusion | Auxiliary supervision |
|---:|---|---|---|---|
| 0 | 1D Only | `1d_only` | Nucleotide embeddings only | Both |
| 1 | 2D Only | `2d_only` | Attention maps only | Both |
| 2 | Concat + MLP | `concat_mlp` | Concatenation followed by an MLP, with local convolution | Both |
| 3 | M (full model) | `full` | Bidirectional gating | Pairedness and pair type |
| 4 | Concat + MLP without local convolution | `concat_mlp_no_conv` | Concatenation followed by an MLP and symmetrization | Both |
| 5 | Attention → Sequence | `attn_to_seq` | Attention modulates the sequence branch | Both |
| 6 | Sequence → Attention | `seq_to_attn` | Sequence modulates the attention branch | Both |
| 7 | bpRNA-new | `bprna_new_tr1` | Bidirectional gating | Both |

The first seven runs train on TR0 for 100 epochs. They select a checkpoint and cutoff on VL0 by exact macro F1, then report precision, recall and F1 averaged over individual TS0 RNAs. Training uses batch 8, evaluation uses batch 4, and pair features use packed computation. Validation and testing run every 5 epochs. Validation, testing and independent rescoring sort raw contact logits in descending order with stable row-major upper-triangle ties. Each nucleotide has at most one partner. Probability cutoffs are converted to logits, and validation ties favor the higher cutoff.

The auxiliary-supervision ablations train C, P and T separately with the same batch sizes, packed computation and 100-epoch schedule. They share M from the table above.

| Experiment | `--groups` value | Features and fusion | Auxiliary supervision |
|---|---|---|---|
| C | `contact_only` | Bidirectional gating | None |
| P | `contact_pairedness` | Bidirectional gating | Pairedness |
| T | `contact_pairtype` | Bidirectional gating | Pair type |

**C/P/T/M** vary the auxiliary tasks while keeping fusion fixed. **1D Only, 2D Only, Concat + MLP and M** vary the inputs and fusion while keeping both tasks. The two comparisons share the same M run. The remaining P2 controls examine local convolution and the two modulation directions.

The eighth run trains on DEPfold TR1 for 40 epochs, selects on VL0 and tests on 5,401 original bpRNA-new sequences every 5 epochs. Report this result separately because [TR1](data/bprna-tr1-depfold/README.md) includes mutants derived from bpRNA-new sequences.

### Two ArchiveII protocols

| | Cross-dataset transfer | Leave-one-family-out (LOFO) |
|---|---|---|
| Test data | ArchiveII.600, 3,911 RNAs, ≤600 nt | Nine ArchiveII folds, 3,865 RNAs, ≤512 nt |
| Training | One RNAStrAlign.600 model, 40 epochs | One model per held-out family, 10 epochs each |
| Checkpoint and cutoff | Select by RNAStrAlign validation Exact F1 and keep both fixed | Select by validation Shift F1 within each fold |
| Reporting | Average Exact F1 over RNAs | Report Exact and Shift F1 per family, then average the nine families equally |

Exact requires both endpoints to match. Shift allows one endpoint to move by one nucleotide. The protocols use different [test cohorts](data/README.md#archiveii) and averaging rules, so their scores are not directly comparable.

### Structural signals in attention

- **Direct measurement** freezes each encoder and measures five quantities per layer on the train, validation and test splits of bpRNA and RNAStrAlign.600. These are normalized partner rank, mean stem coverage and the fractions of stems with at least 50%, 75% and 100% coverage. The four-encoder comparison uses only RNAs shared by all four.
- **Layer-wise prediction** trains 32 independent CNNs on frozen GB.RNA. Each CNN receives the 32 attention maps from one layer, trains on TR0 for 20 epochs and uses VL0 for selection. Compare TS0 F1 and average precision (AP) with the [structural metrics](docs/attention.md) by layer.

## Quick start

### Installation and setup

Run these commands in Linux Bash from the repository root containing `pyproject.toml` and `scripts/`. Use Python 3.10+, NVIDIA GPUs with BF16 support and a CUDA-compatible PyTorch build. The repository includes the [datasets](data/README.md).

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
python3 -c 'import torch; print(torch.__version__, torch.cuda.device_count())'
nvidia-smi
```

Check that the GPU count above matches your needs. Set the paths below in the same shell. The examples run in the foreground. Use fresh output directories for new runs and keep the printed path to reuse existing checkpoints.

```bash
export OUT="$PWD/outputs/$(date +%Y%m%d_%H%M%S)"
export ENCODER_PATH="$PWD/models/pretrained/gbrna"
mkdir -p "$OUT"
echo "$OUT"
```

Training and attention analysis require the complete GB.RNA encoder. If you already have it, set `ENCODER_PATH` to the directory containing `config.json`, the weight index and all shards. Otherwise download it with the Hugging Face CLI.

```bash
hf download genbio-ai/GB.RNA-1.6B --local-dir "$ENCODER_PATH" --exclude "*safetensors*"
```

<a id="bprna-train"></a>
### Train on bpRNA

**Run all eight P2 groups on eight GPUs.** Each GPU trains one independent model in the order shown above. To inspect the plan first, append `--dry-run` and change the output to `"$OUT/plan"`.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/train_bprna_cptm.sh \
  --encoder-path "$ENCODER_PATH" --output "$OUT/bprna"
```

**Run selected groups.** The single-group and eight-GPU examples share `$OUT/bprna`, so choose one per output directory. The three CPT controls use a separate directory and can share M from P2.

Train C, P and T on three GPUs and compare them with M from P2.

```bash
CUDA_VISIBLE_DEVICES=0,1,2 bash scripts/train_bprna_cptm.sh \
  --groups contact_only contact_pairedness contact_pairtype \
  --encoder-path "$ENCODER_PATH" --output "$OUT/cpt_training"
```

Train 1D Only, 2D Only and Concat + MLP on three GPUs.

```bash
CUDA_VISIBLE_DEVICES=0,1,2 bash scripts/train_bprna_cptm.sh \
  --groups 1d_only 2d_only concat_mlp \
  --encoder-path "$ENCODER_PATH" --output "$OUT/features"
```

Train the full model on one GPU. Set `group` to any value in the training table to run that group alone.

```bash
group=full
CUDA_VISIBLE_DEVICES=0 bash scripts/train_bprna_cptm.sh \
  --groups "$group" --encoder-path "$ENCODER_PATH" --output "$OUT/bprna"
```

Train on TR1 and automatically evaluate bpRNA-new on one GPU.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_bprna_cptm.sh \
  --groups bprna_new_tr1 --encoder-path "$ENCODER_PATH" --output "$OUT/tr1"
```

Each group saves its validation-selected weights to `<output>/<group>/checkpoints/best.pt` and the corresponding test results to `<output>/<group>/logs/best_test.json`. Scheduled validation and test results are stored in `logs/evaluations.json`.

<a id="bprna-eval"></a>
### Evaluate bpRNA and analyze CPT errors

**Evaluate the full model on one GPU.** This example uses M from the training run above. To use downloaded weights, replace the path after `M=` with the full-model checkpoint. The evaluator selects a cutoff on VL0 and scores TS0. Read `$OUT/ts0/reports/M/all_results.csv`.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/evaluate_bprna.sh \
  --checkpoint "M=$OUT/bprna/full/checkpoints/best.pt" \
  --selection validation_scan --output "$OUT/ts0"
```

**Analyze C, P and T on one GPU.** Supply the CPT training run above containing all three group directories and `training_status.json`. Read `$OUT/cpt/reports/tables/` for overall TS0 scores, pairedness errors and results by base-pair type.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/analyze_cpt.sh \
  --training-run "$OUT/cpt_training" --output "$OUT/cpt"
```

<a id="transfer"></a>
### Transfer from RNAStrAlign to ArchiveII

Train a RNAStrAlign model on one GPU. Skip this step if you already have a checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_rnastralign.sh \
  --encoder-path "$ENCODER_PATH" --output "$OUT/rsa"
```

Evaluate with `best.pt` and `resolved_config.yaml` from the same run. For a downloaded standard RNAStrAlign model, set `--checkpoint` to its local file. If no configuration accompanies it, omit the `--config` option and its value to use the [default configuration](configs/train_rnastralign_multitask.yaml).

```bash
model="$OUT/rsa/rnastralign"
CUDA_VISIBLE_DEVICES=0 bash scripts/evaluate_rnastralign.sh \
  --checkpoint "$model/checkpoints/best.pt" --config "$model/resolved_config.yaml" \
  --output "$OUT/transfer"
```

`$OUT/transfer/reports/result.json` contains scores for the RNAStrAlign test set (2,574 RNAs), its pseudoknot subset (364 RNAs) and ArchiveII.600 (3,911 RNAs). The subset score covers whole structures.

<a id="lofo"></a>
### Hold out one ArchiveII family at a time

The launcher requires `flock` and idle GPUs. It converts the bundled CT archive, then trains and evaluates nine folds. Eight folds start in parallel and the ninth takes the first free GPU. For serial execution, set `CUDA_VISIBLE_DEVICES=0`.

```bash
env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  BGMFOLD_SCRATCH_ROOT="$OUT" RUN_NAME=lofo \
  bash scripts/train_archiveii.sh \
  --summary-root "$OUT/lofo/summary" \
  --checkpoint-root "$OUT/lofo/checkpoints" \
  --archive-root "$OUT/lofo/results"
```

Read `$OUT/lofo/results/archiveii_summary.csv`. The `Average` row appears after all nine folds finish and weights each family equally.

<a id="attention"></a>
### Measure attention and train layer-wise predictors

**Measure GB.RNA on one GPU.** The default covers all splits of both datasets. Append `--limit 8` to check eight RNAs per split first. Read `$OUT/attention/datasets/<dataset>/gbrna/layer_summary.csv` for layer-wise metrics.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/analyze_attention.sh \
  --encoder-family gbrna --encoder-path "$ENCODER_PATH" --out "$OUT/attention"
```

**Compare four encoders on four GPUs.** Place GB.RNA in `models/pretrained/gbrna`, then install the optional dependencies and download the remaining encoders. Read `$OUT/four/comparison/common_layer_means.csv` for means over the shared RNAs.

```bash
python3 -m pip install -e '.[attention]'
hf download multimolecule/rinalmo-giga --local-dir models/pretrained/rinalmo
hf download multimolecule/rnafm --local-dir models/pretrained/rnafm
hf download multimolecule/rnaernie --local-dir models/pretrained/rnaernie

CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/analyze_attention_four.sh \
  "$PWD/models/pretrained" "$OUT/four"
```

**Train 32 independent CNNs on one GPU.** This command extracts features directly from frozen GB.RNA and runs independently of the preceding analyses. Read `$OUT/layers/summary/layer_summary.csv` for TS0 F1 and AP by layer.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_attention_layers.sh \
  --encoder "$ENCODER_PATH" --work "$OUT/layers/work" \
  --summary "$OUT/layers/summary" --checkpoints "$OUT/layers/checkpoints"
```

[Training settings](docs/training.md) · [Background jobs and logs](docs/running.md) · [Correlating structural metrics with F1](docs/attention.md#compare-f1-with-the-structural-profiles) · [Reproduction checks](docs/validation.md)
