# Evaluation and error analysis

[Experiment design](training.md) · [Run commands](running.md#retest) · [Data and cohorts](../data/README.md)

## Selection and decoding

For each supervised model, use a validation split to choose the checkpoint and cutoff. At each evaluation, scan the [110 probability thresholds](../bgmfold/threshold_grid.py) from 0.01 to 0.99 in steps of 0.01, plus 0.905 to 0.995 in steps of 0.01 and 0.999. Choose the higher cutoff when validation macro F1 ties. If two epochs achieve the same best validation score, retain the earlier epoch. Apply the selected cutoff unchanged on test data.

The [greedy decoder](../bgmfold/metrics.py) ranks the upper triangle by descending raw contact logits with stable row-major ties. It converts the probability cutoff to logit space. It accepts a pair at or above the cutoff only if both positions are free. Self-pairs are excluded. Adjacent pairs, noncanonical pairs and crossings are allowed. A stable logit sort preserves distinctions that finite-precision sigmoid can lose at high scores.

Compute precision, recall and F1 separately for each RNA and average each metric over RNAs. Macro F1 generally differs from the harmonic mean of macro precision and macro recall. Undefined ratios contribute zero in the primary score. The independent evaluator also reports an alternate convention for both-empty maps. Micro metrics pool counts first.

## Which output answers which question?

| Task | Source of cutoff | Result to read |
|---|---|---|
| Supervised training | Best validation epoch | `<tensorboard>/final_best_model.json` |
| bpRNA independent retest | VL0 rescan by default, or saved cutoff with `--selection checkpoint` | `reports/<label>/all_results.csv` and `summary.json` |
| Fusion A/B | VL0 exact macro F1 per role | `fusion_ab.csv` and each `logs/best_ts0.json` |
| RNAStrAlign dedicated retest | Stored validation cutoff | `reports/result.json` |
| ArchiveII family holdout | Shift macro F1 on the fold's validation data | `archiveii_summary.csv` and each `logs/archiveii_result.json` |
| Auxiliary-task analysis | Independent VL0 scan per model | `reports/tables/` |

Test scans in the ordinary bpRNA suite are diagnostic. Selecting a cutoff or epoch by maximum test F1 would change the protocol. For independent reruns record the checkpoint path, model config, data version, precision, cutoff source and applied cutoff.

## bpRNA

[Retest command](running.md#retest) · [Implementation](../bgmfold/evaluation/run.py)

`evaluate_bprna.sh` scores VL0 and TS0. To evaluate several compatible checkpoints on one GPU, pass `--checkpoint label=path` once per model. Supply a model-only YAML matching the fusion architecture via `--model-config`. The default [model configuration](../configs/model_gbrna.yaml) uses bidirectional gating. Automatic task detection checks the auxiliary heads. The TR1 group's bpRNA-new results come from its training job.

Use `--analyze-only` with the same output folder and checkpoint labels to rescore existing caches. The evaluator writes metrics, per-RNA rows and threshold scans under `reports/<label>/`. The bundle excludes inference caches.

For long-range metrics, decode the entire RNA first and keep pairs satisfying `|i − j| > L/2`. The long-range macro score uses RNAs with at least one reference long-range pair. Micro counts include false positives from all RNAs.

## RNAStrAlign

[Retest command](running.md#retest) · [Implementation](../bgmfold/evaluation/rnastralign.py)

Pass the training run's `resolved_config.yaml` together with its `best.pt`. This preserves that run's decoder settings. The dedicated evaluator returns three exact macro scores using a single threshold.

| Cohort | RNAs | Interpretation |
|---|---:|---|
| RNAStrAlign.600 test | 2,574 | Full in-dataset evaluation |
| RNAStrAlign.600 test with pseudoknots | 364 | Whole-structure accuracy on RNAs containing crossing pairs |
| ArchiveII.600 | 3,911 | Transfer without further training or threshold tuning |

The subset requires at least one crossing in the reference, such as `i < k < j < l` for pairs (i,j) and (k,l). All predicted and reference pairs in those RNAs enter the score. This cannot establish accuracy on crossing pairs alone.

The generic evaluator also accepts `--benchmark rnastralign` through `python3 -m bgmfold.evaluation.run`. Its full and strict length-below-490 reports must be labeled separately.

## ArchiveII

[Fold counts](../data/README.md#archiveii) · [Scoring implementation](../bgmfold/evaluation/archiveii.py)

Each fold evaluates the same decoded structures under both definitions. For predicted pair (i,j) and reference pair (k,l), order each pair by increasing position.

- **Exact F1** requires identical endpoints.
- **Shift F1** permits `|i − k| + |j − l| ≤ 1`. Moving both endpoints by one fails this test. Precision counts predictions with any eligible reference match. Recall counts reference pairs with any eligible prediction. These two hit counts are computed independently.

At each epoch the fold selects one cutoff by validation Shift F1. The test uses this cutoff for both metrics. TensorBoard records Shift under `test/f1` and Exact under `test/exact_f1`. The JSON and CSV field `relaxed_f1` means Shift F1.

| Report | Data source |
|---|---|
| Per-epoch test trajectory | `<family>/logs/archiveii_test_epoch_XXXX.json` |
| Fixed final epoch | `<family>/logs/archiveii_test_epoch_0010.json` |
| Validation-selected model | `<family>/logs/archiveii_result.json`, including `best_epoch` |
| Family-level comparison | `archiveii_summary.csv`, one validation-selected row per completed fold |

The summary adds `Average` only after all nine families have results. It gives each family equal weight, so a 15-RNA family and a 1,283-RNA family contribute equally. Fixed-epoch scores require a separate nine-family mean.

## CPT

[Command](running.md#cpt) · [Implementation](../bgmfold/evaluation/cpt.py)

Use one completed suite containing C, P and T. The analyzer checks their configurations, checkpoints, RNA identities and annotations. For relocated checkpoints use `--checkpoint-root`. Older per-role Primus layouts use `--primus-batch` in place of `--training-run`.

| Table in `reports/tables/` | Comparison | Counting unit |
|---|---|---|
| `CPT_TS0_macro.csv` | C, P and T overall | Equal weight per RNA |
| `CP_pairedness_errors.csv` | C versus P | False predicted pairs, each counted once |
| `CT_pair_type.csv` | C versus T | TP, FP and FN pooled by unordered base-pair type |

A **participation-state error** has at least one endpoint unpaired in the reference. In a **partner-selection error**, both endpoints have reference partners but the predicted pairing is wrong. The two counts sum to all false pairs for that model.

AU, GC and GU include both orientations. All remaining pairs enter Other. Recompute category F1 from pooled counts using `2TP / (2TP + FP + FN)`. Use the per-model `ts0_pairs.jsonl.gz`, `ts0_per_rna.csv` and `val_threshold_scan.csv` to audit the tables. Dataset checksums and model provenance are in `reports/protocol.json`.
