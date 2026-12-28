# Reproduction checks

[Experiments](../README.md) · [Running jobs](running.md) · [Evaluation](evaluation.md)

## Before training

From the BGMFold root, run the CPU checks in an existing environment. They cover prepared data hashes, model and loss definitions, decoder ties, empty structures, contact counting, CPT categories, attention metric rules, GPU assignment and the ArchiveII schedule. [Tests](../tests/test_cpu.py) · [Reference signatures](core_equivalence.json) · [Source map](source_map.json)

```bash
python3 -m unittest discover -s tests
```

Use temporary directories for plans so formal runs can start with a fresh output path. ArchiveII also converts the local CT archive during a dry run. These checks require the relevant data and Python dependencies. They do not load pretrained weights.

```bash
plan_dir=$(mktemp -d)
export ENCODER_PATH="${ENCODER_PATH:-$HOME/code/model/genbio/0}"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/train_bprna_cptm.sh \
  --encoder-path "$ENCODER_PATH" --output "$plan_dir/bprna" --dry-run
CUDA_VISIBLE_DEVICES=0 bash scripts/train_rnastralign.sh \
  --encoder-path "$ENCODER_PATH" --output "$plan_dir/rsa" --dry-run
CPT_GPUS=0,1,2 bash scripts/train_bprna_packed.sh cpt --dry-run
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 BGMFOLD_SCRATCH_ROOT="$plan_dir" RUN_NAME=lofo \
  bash scripts/train_archiveii.sh --dry-run
```

Check each `configs/training.yaml`. The expected plan sizes are 8, 1, 3 and 9. Both bpRNA plans use packed batch 8 and evaluation batch 4. TR0 runs 100 epochs and TR1 runs 40. All supervised plans should enable `greedy_logit_ranking` and `threshold_tie_prefer_higher`. ArchiveII should have 10 epochs and an evaluation interval of one. RNAStrAlign should retain 40 epochs. The dry run cannot verify CUDA memory, weight availability or a model's accuracy.

## Before reporting results

1. Check `training_status.json` and the per-role logs. A ZIP can exist even if only some roles finished.
2. Match each checkpoint and resolved configuration with its dataset, validation epoch and cutoff. Keep periodic test values separate from the validation-selected final test.
3. Check [cohort counts](../data/README.md). The pseudoknot subset overlaps the full RNAStrAlign test set. Nine-fold ArchiveII and ArchiveII.600 have different denominators.
4. For macro F1, average individual RNA scores. For the CPT pair-type table, recompute F1 from pooled counts. For ArchiveII holdout, verify nine family scores before taking their unweighted mean.
5. For the attention comparison, inspect common IDs and metric-specific valid counts. For the CNN analysis, verify one validation-selected record for every layer from 0 to 31.
6. Preserve the summary tables, per-RNA records, resolved configs and model checkpoints separately. The [artifact guide](running.md#progress) lists their locations.
