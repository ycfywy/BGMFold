# Supervised experiment design

[Overview](../README.md) · [中文方案](../README.zh-CN.md) · [Launch and monitor](running.md) · [Data](../data/README.md) · [Scoring](evaluation.md)

The [launcher](../bgmfold/training/run.py) resolves a base configuration for each role. Each process trains one model on one GPU. Parallel execution changes how many models run at once. The batch size remains per model. Frozen encoder analysis and the 32 independent CNNs have a [separate protocol](attention.md).

| Experiment | Training input | Selection split | Test input | Epochs | Evaluation |
|---|---|---|---|---:|---|
| bpRNA, seven roles | TR0 | VL0 | TS0 | 100 | Validation and test every 5 |
| Augmented bpRNA | DEPfold TR1 | VL0 | bpRNA-new | 60 | Validation and test every 5 |
| Fusion A/B | TR0 | VL0 | TS0 | 100 | Validation and test every 5 |
| RNAStrAlign | Train, ≤600 nt | Validation | Test, ≤600 nt | 40 | Validation every 5, final test |
| ArchiveII, nine folds | Supplied train split per fold | Supplied validation split | Held-out family | 10 | Validation and test every epoch |

All five schedules include a final test of the validation-selected checkpoint. Repeated test results describe the trajectory. Use validation alone to choose the epoch and decoding cutoff.

## bpRNA

[Base configuration](../configs/train_bprna_cptm.yaml) · [Command](running.md#bprna)

Read the following as two controlled comparisons sharing one `full` run, followed by a separate transfer experiment. The default role order also determines assignment to the visible GPUs.

| Role | Prediction features | Pairedness | Pair type | Purpose |
|---|---|---|---|---|
| `full` (M) | Bidirectional gating | Yes | Yes | Shared reference on TR0 |
| `contact_only` (C) | Bidirectional gating | No | No | Contact supervision alone |
| `contact_pairedness` (P) | Bidirectional gating | Yes | No | P versus C isolates pairedness |
| `contact_pairtype` (T) | Bidirectional gating | No | Yes | T versus C isolates pair type |
| `1d_only` | Projected nucleotide embeddings | Yes | Yes | Sequence features alone |
| `2d_only` | Layers 30 and 31, all heads | Yes | Yes | Attention features alone |
| `concat_mlp` | Concatenation and MLP | Yes | Yes | Both inputs without directional gates |
| `bprna_new_tr1` | Bidirectional gating | Yes | Yes | TR1 training and bpRNA-new evaluation |

**Auxiliary supervision.** Compare M with P and T separately to measure the incremental effect of the other objective. Use [CPT error analysis](evaluation.md#cpt) to examine specific errors. The contact head alone determines decoded pairs.

**Representation and fusion.** The 1D branch averages projected endpoint embeddings. The 2D branch projects 64 attention maps with a 1×1 convolution. Each produces 512 channels. The concatenation MLP maps 1,024 → 1,024 → 512 channels. Gated fusion combines two modulated vectors and their product, mapping 1,536 → 1,024 → 512. All variants keep the residual 3×3 depthwise refinement. The gated versus concatenation comparison includes a difference in fusion capacity.

**Augmented training.** TR1 contains target-derived mutants and uses its distributed structural annotations. Report this exposure when comparing with models trained on TR0. The test uses unmodified bpRNA-new sequences. [TR1 provenance](../data/bprna-tr1-depfold/README.md)

## Fusion

[Launcher](../scripts/train_bprna_fusion_ab.sh) · [Seven-GPU example](running.md#fusion)

Run the same four feature variants under each recipe. All use TR0 and both auxiliary objectives.

| Recipe | Frozen epochs | Encoder base LR | Roles |
|---|---|---:|---|
| A | 1–3 | 1e-5 | `A_1d_only`, `A_2d_only`, `A_concat_mlp`, `A_full` |
| B | 1–10 | 5e-6 | `B_1d_only`, `B_2d_only`, `B_concat_mlp`, `B_full` |

Compute the gating difference as F1(full) − F1(concat_mlp) within a recipe. Compare the same variant across recipes to measure sensitivity to the joint change in freeze duration and encoder LR. The two recipes share the seed. They do not estimate variation across seeds.

`--skip-a-full` omits that run entirely. The launcher does not fill the missing row from a previous suite. For paired analyses, join matching RNA IDs in each role's `logs/best_ts0.json`. Check the selected epochs and sample counts in `fusion_ab.csv`.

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
| Encoder | GB.RNA-1.6B, frozen through epoch 3 except recipe B. Joint optimization starts the next epoch. |
| Batch | Train 4, evaluate 4. RNAStrAlign training batches containing a sequence longer than 540 nt are capped at 3. |
| Objectives | Contact BCE with focal exponent 1, positive weight 200 and negative weight 1. Each active auxiliary objective has coefficient 0.1. |
| Optimizer | AdamW, task LR 4e-5, encoder LR 1e-5 except recipe B, weight decay 0.01, gradient norm clipped at 1.0 |
| Schedule | 1,000 warm-up steps followed by cosine decay, configured task LR floor 2e-5 |
| Training augmentation | PriFold-style substitutions. Select an RNA with probability 0.10 and replace eligible pairs with probability 0.30. Validation and test use original inputs. |
| Precision and seeds | BF16 autocast, initialization and augmentation seed 42, sampler seed 0 |
| Checkpoint selection | Exact macro F1 for bpRNA and RNAStrAlign, Shift macro F1 for ArchiveII folds. Earlier epoch wins an exact tie. |

The configured loader uses fixed random training batches. The length-bucket budget and maximum batch size in the YAML do not set the active training batch size. Check the generated `configs/training.yaml` and the run's `resolved_config.yaml` for the actual settings.

## Artifacts and interruption

Use [progress checks](running.md#progress) to inspect each role. TensorBoard records training loss, active auxiliary losses, learning rate, elapsed training seconds, validation and test scores, and available GPU telemetry. The validation-selected test result is in `final_best_model.json` in the TensorBoard directory.

A validation improvement writes `best.pt`. The standard schedules write a resumable `last.pt` at the final checkpoint interval. bpRNA also takes weights-only snapshots every 30 epochs. An interrupted run may have no resumable checkpoint. Check [weight types and paths](../models/README.md) before using `--resume`.
