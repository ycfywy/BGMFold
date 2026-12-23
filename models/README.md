# Encoder weights and trained checkpoints

## Model availability

Trained BGMFold checkpoints are available on USTC Pan for [bpRNA](https://pan.ustc.edu.cn/share/index/078f2892a4e14cb2b391) and [RNAStrAlign](https://pan.ustc.edu.cn/share/index/cc1b94e1ab04400c8090).

[Pretrained directories](pretrained/README.md) · [Training schedules](../docs/training.md) · [Run commands](../docs/running.md)

## Starting a run

Use a local GB.RNA-1.6B directory with `config.json` and all model weights. For indexed PyTorch weights include `pytorch_model.bin.index.json` and every shard it references. Use `--encoder-path` for the main bpRNA and RNAStrAlign launchers and individual attention analyses. The ArchiveII and fusion wrappers read `ENCODER_PATH`. The layer-wise CNN script uses `--encoder`.

The four-encoder launcher expects a parent directory with `gbrna`, `rinalmo`, `rnafm` and `rnaernie` subdirectories. Each must contain the corresponding configuration, weights and any required tokenizer files. The model root supplied to that script is distinct from the single GB.RNA directory.

## Selecting a checkpoint

The supervised launchers store files under `<training>/<role>/checkpoints/`. When publishing is enabled, look under `<checkpoint-root>/<role>/`. The local `resolved_config.yaml` sits one level above `checkpoints/`. Preserve that file with the weights.

| Experiment | Role | Selection |
|---|---|---|
| bpRNA auxiliary tasks | `contact_only`, `contact_pairedness`, `contact_pairtype`, `full` | VL0 exact F1 |
| bpRNA feature variants | `1d_only`, `2d_only`, `concat_mlp` | VL0 exact F1 |
| TR1 → bpRNA-new | `bprna_new_tr1` | VL0 exact F1 |
| Fusion A/B | `A_` or `B_` followed by the feature role or `full` | VL0 exact F1 per role |
| RNAStrAlign and transfer | `rnastralign` | RNAStrAlign validation exact F1 |
| ArchiveII holdout | One role per [family code](../data/README.md#archiveii) | Fold validation Shift F1 |
| Frozen layer CNN | `<checkpoints>/layer_XX/best.pt` | VL0 exact F1 per layer |

**Independent evaluation.** Supervised `best.pt` includes encoder and head parameters. The evaluation model must match the fusion architecture and enabled heads. The per-layer CNN checkpoint contains only its predictor and selection metadata. To reuse it, supply the same frozen encoder and layer. Load checkpoints only from trusted sources.

**Continuation.** Resume requires a compatible `last.pt` with optimizer and schedule state. A validation-best weight file or 30-epoch weights-only snapshot cannot restore the same training state. Check `training_state.json` before requesting `--resume` with the original run directories and configuration. Do not infer resumability from the presence of TensorBoard events or a result ZIP.
