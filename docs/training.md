# Supervised experiment design

[Overview](../README.md) · [中文方案](../README.zh-CN.md) · [Launch and monitor](running.md) · [Data](../data/README.md) · [Scoring](evaluation.md)

The [launcher](../bgmfold/training/run.py) resolves a base configuration for each role. Each process trains one model on one GPU. Parallel execution changes how many models run at once. The batch size remains per model. Frozen encoder analysis and the 32 independent CNNs have a [separate protocol](attention.md).

| Experiment | Training input | Selection split | Test input | Epochs | Evaluation |
|---|---|---|---|---:|---|
| bpRNA, seven P2 roles and three CPT roles | TR0 | VL0 | TS0 | 100 | Validation and test every 5 |
| Augmented bpRNA | DEPfold TR1 | VL0 | bpRNA-new | 40 | Validation and test every 5 |
| RNAStrAlign | Train, ≤600 nt | Validation | Test, ≤600 nt | 40 | Validation every 5, final test |
| ArchiveII, nine folds | Supplied train split per fold | Supplied validation split | Held-out family | 10 | Validation and test every epoch |

Each bpRNA job retains the scheduled test predictions for the validation-selected epoch. RNAStrAlign and ArchiveII retest their validation-selected checkpoints at the end. Select the epoch and cutoff using validation data alone.

## bpRNA

[Base configuration](../configs/train_bprna_cptm.yaml) · [Command](running.md#bprna)

P2 and CPT share one `full` model on TR0. CPT runs the three auxiliary supervision controls. TR1 serves as a separate transfer experiment.

| Role | Prediction features | Pairedness | Pair type | Purpose |
|---|---|---|---|---|
| `full` (M) | Bidirectional gating | Yes | Yes | Shared reference on TR0 |
| `contact_only` (C) | Bidirectional gating | No | No | Contact supervision alone |
| `contact_pairedness` (P) | Bidirectional gating | Yes | No | P versus C isolates pairedness |
| `contact_pairtype` (T) | Bidirectional gating | No | Yes | T versus C isolates pair type |
| `1d_only` | Projected nucleotide embeddings | Yes | Yes | Sequence features alone |
| `2d_only` | Layers 30 and 31, all heads | Yes | Yes | Attention features alone |
| `concat_mlp` | Concatenation and MLP | Yes | Yes | Both inputs without directional gates |
| `concat_mlp_no_conv` | Concatenation and MLP | Yes | Yes | Remove local refinement |
| `attn_to_seq` | Attention modulates sequence | Yes | Yes | One-way modulation |
| `seq_to_attn` | Sequence gates attention | Yes | Yes | One-way modulation |
| `bprna_new_tr1` | Bidirectional gating | Yes | Yes | TR1 training and bpRNA-new evaluation |

**Auxiliary supervision.** Compare M with P and T separately to measure the incremental effect of the other objective. Use [CPT error analysis](evaluation.md#cpt) to examine specific errors. The contact head alone determines decoded pairs.

**Representation and fusion.** The 1D branch averages projected endpoint embeddings. The 2D branch projects attention maps with a 1×1 convolution. Each produces 512 channels. The concatenation MLP maps 1,024 → 1,024 → 512 channels. Gated fusion combines two modulated vectors and their product, mapping 1,536 → 1,024 → 512. All variants except `concat_mlp_no_conv` keep the residual 3×3 depthwise refinement. The gated versus concatenation comparison includes a difference in fusion capacity.

**Local refinement ablation.** Compare `concat_mlp_no_conv` with `concat_mlp` to isolate local refinement. Both retain the 1×1 attention projection.

**Augmented training.** TR1 contains target-derived mutants and uses its distributed structural annotations. Report this exposure when comparing with models trained on TR0. The test uses unmodified bpRNA-new sequences. [TR1 provenance](../data/bprna-tr1-depfold/README.md)

## P2 fusion controls and bpRNA-new

Run `bash scripts/train_bprna_p2.sh` with eight free GPUs and GB.RNA-1.6B in `~/code/model/genbio/0`. Use `--dry-run` to inspect the eight configs, `--status` for progress and `--results` for validation-selected and latest scores. P2 runs each job to completion in one launch. The output and checkpoint directories use the suffix `tr0_100_tr1_40`.

| GPU | Role | Comparison |
|---|---|---|
| 0, 1 | `1d_only`, `2d_only` | Each input alone |
| 2, 3 | `concat_mlp`, `full` | Fusion design with the same local refinement |
| 4 | `concat_mlp_no_conv` | Compare with GPU 2 to isolate local refinement |
| 5 | `attn_to_seq` | Attention modulates sequence through the affine transform and gate |
| 6 | `seq_to_attn` | Sequence gates attention |
| 7 | `bprna_new_tr1` | Full trained on augmented TR1 and evaluated on unmodified bpRNA-new |

Both one-way variants keep the normalized input on the unmodulated branch, the interaction product, MLP and local refinement. Compare each to Full to assess the effect of adding the missing direction. GPUs 0–6 use TR0 and TS0. All eight models use VL0 for model and threshold selection. TR1 contains mutants derived from the target benchmark and is reported separately.

The training batch contains eight RNAs with packed fusion. Evaluation uses batches of four. The first three epochs freeze the encoder. The seven TR0 jobs each train for 100 epochs with a 100-epoch LR schedule. The TR1 job trains for 40 epochs with a 40-epoch LR schedule. Each job saves its best and final checkpoints. Every five epochs the selected VL0 threshold is applied to the corresponding test split. Predictions from the best VL0 epoch are retained during the scheduled pass. The combined archive `bprna_p2_results.zip` contains `bprna_p2.csv` for the VL0-selected checkpoints, `evaluations.csv` for all 148 scheduled evaluations, and the individual run archives.

## RNAStrAlign

[Base configuration](../configs/train_rnastralign_multitask.yaml) · [Command](running.md#rnastralign)

Train one full model on 20,923 RNAs and select on 2,581. The training job evaluates the validation-best model on 2,574 test RNAs. The [dedicated retest](running.md#retest) reuses that model and cutoff on the full test split, the 364-RNA pseudoknot subset and 3,911 ArchiveII.600 RNAs. The subset is nested in the full test set. The transfer evaluation has no ArchiveII training or cutoff tuning.

## ArchiveII

[Fold conversion](../bgmfold/data/archiveii.py) · [Fold sizes](../data/README.md#archiveii) · [Command](running.md#archiveii)

Each fold starts from the same pretrained GB.RNA initialization. Its training and validation files exclude the held-out family. The launcher overrides the RNAStrAlign base configuration with the supplied fold paths, 10 total epochs, three frozen epochs, evaluation every epoch and a final checkpoint at epoch 10. The learning-rate schedule spans those 10 epochs. The optional legacy flag `--archiveii-10e` has no effect.

With one visible GPU the folds run serially. With several GPUs each free device takes the next family. Eight GPUs start the first eight families and the next available GPU takes 5S. [Evaluation](evaluation.md#archiveii) describes the two F1 definitions and the distinction between epoch 10 and the validation-best epoch.

## Shared settings

| Component | Configuration |
|---|---|
| Encoder | GB.RNA-1.6B, frozen through epoch 3. Joint optimization starts the next epoch. |
| Batch | bpRNA uses packed training batches of 8. RNAStrAlign and ArchiveII train with 4. All evaluate with 4. RNAStrAlign training batches containing a sequence longer than 540 nt are capped at 3. |
| Objectives | Contact BCE with focal exponent 1, positive weight 200 and negative weight 1. Each active auxiliary objective has coefficient 0.1. |
| Optimizer | AdamW, task LR 4e-5, encoder LR 1e-5, weight decay 0.01, gradient norm clipped at 1.0 |
| Schedule | 1,000 warm-up steps followed by cosine decay, configured task LR floor 2e-5 |
| Training augmentation | PriFold-style substitutions. Select an RNA with probability 0.10 and replace eligible pairs with probability 0.30. Validation and test use original inputs. |
| Precision and seeds | BF16 autocast, initialization and augmentation seed 42, sampler seed 0 |
| Checkpoint selection | Exact macro F1 for bpRNA and RNAStrAlign, Shift macro F1 for ArchiveII folds. Earlier epoch wins an exact tie. |

The configured loader uses fixed random training batches. The length-bucket budget and maximum batch size in the YAML do not set the active training batch size. Check the generated `configs/training.yaml` and the run's `resolved_config.yaml` for the actual settings.

## Artifacts and interruption

Use [progress checks](running.md#progress) to inspect each role. TensorBoard records losses, learning rate, elapsed training time, validation and test metrics, and available GPU telemetry. bpRNA jobs save selected predictions in `logs/best_test.json` and scheduled scores in `logs/evaluations.json`.

A validation improvement writes `best.pt`. Each bpRNA job saves `last.pt` at its final epoch. Use a fresh output directory for each launch. [Weight types and paths](../models/README.md)
