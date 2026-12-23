# Structural signals in attention maps

[Commands](running.md#attention) · [Layer training](running.md#layers) · [Input splits](../data/README.md)

Two experiments share a frozen encoder but ask different questions. Direct measurement compares attention scores with the reference. Layer-wise contact prediction learns a mapping from each layer's attention maps to RNA contacts. Comparing the two profiles tests whether the layer measurements track prediction quality.

| Property | Direct measurement | Layer-wise contact prediction |
|---|---|---|
| Encoders | GB.RNA, RiNALMo, RNA-FM, RNAErnie | GB.RNA only |
| Datasets | bpRNA-spot0 and RNAStrAlign.600, three splits each | bpRNA TR0 / VL0 / TS0 |
| Per-layer input | Average over heads, then symmetrize | All 32 directional maps, separate channels |
| Learned parameters | None | One independent CNN per encoder layer |
| Output | Five structural metrics by layer | Precision, recall, F1 and average precision by layer |

## Direct measurement

Remove padding and special tokens. For each layer use the head-averaged, symmetric nucleotide score matrix. Compute one value per eligible RNA, then give each RNA equal weight. Layer numbers start at zero. [Metric implementation](../bgmfold/attention_structure_metrics.py)

**Partner localization.** For a paired nucleotide, rank its true partner among all other L − 1 nucleotides by decreasing attention. Use average ranks for ties. Transform rank r to `1 − (r − 1)/(L − 2)` and average over paired endpoints in that RNA. The best rank scores 1. This metric has no minimum separation or nucleotide-type filter.

**Stem coverage.** Find maximal contiguous stacks of reference pairs (i,j), (i+1,j−1), … . Retain stacks with at least three pairs where every pair satisfies j − i ≥ 4. Reject a stack failing this rule as a whole. Select the top K unordered candidates satisfying the same distance rule. K counts all eligible reference pairs, including those outside stems. A seeded order breaks score ties consistently across layers for each RNA. This reference-derived K is used only for the diagnostic.

For each eligible stem, c is the fraction of its pairs in the top K. A stem with three of four pairs recovered contributes 0.75 to mean coverage, passes the 50% and 75% criteria, and fails complete recovery.

| CSV field | Within-RNA quantity |
|---|---|
| `partner_rank` | Mean normalized partner rank |
| `stem_mean_coverage` | Mean of c across eligible stems |
| `stem_recovery_0.5` | Fraction of stems with c ≥ 0.50 |
| `stem_recovery_0.75` | Fraction of stems with c ≥ 0.75 |
| `stem_recovery_1` | Stem completeness, fraction of stems with c = 1 |

A missing reference partner set or eligible stem set leaves the corresponding metric undefined. Check `n_valid` alongside `n_total`. The single-encoder summary uses 500 bootstrap resamples by default to estimate 95% percentile intervals. Batch size is capped at 16 with a pair-token budget of 4,194,304. Raw attention export requires `--save-attention`.

## Four-encoder comparison

The [four-GPU script](../scripts/analyze_attention_four.sh) assigns one GPU to each encoder. RNAErnie skips complete sequences exceeding its input capacity, accounting for the two special tokens. For each dataset and split, the [comparison code](../bgmfold/attention/compare.py) intersects RNA IDs and checks that sequences and reference annotations match. It recomputes the means on this intersection.

Read `comparison/common_cohorts.csv` for coverage, `common_rna_ids.csv` for membership and `common_layer_means.csv` for the five profiles. The comparison ZIP contains these three files. Retain the individual encoder directories to reproduce the intersection or change the aggregation.

Compare train, validation and test profiles within each encoder first. Then compare peak locations and local minima across datasets. Encoders have different depths, so the same numerical layer index need not represent the same relative depth.

## Layer-wise contact prediction

[Training configuration](../configs/train_attention_layers.yaml) · [CNN implementation](../bgmfold/attention/train.py)

Train 32 independent CNNs. The frozen encoder can supply maps to up to three CNNs in one forward pass. Each predictor sees only its assigned layer, without token embeddings. It has its own optimizer and checkpoint.

1. Project the layer's 32 maps to 32 channels with a 1×1 convolution and GELU.
2. Apply two residual blocks. Each contains two 3×3 convolutions with GELU between them.
3. Project to a single logit per pair with a 1×1 convolution and average the matrix with its transpose.
4. Average binary cross-entropy over valid upper-triangle positions within each RNA, then across RNAs.

Train for 20 epochs on TR0 with AdamW, weight decay 0.01 and a linear LR decay from 1e-4 to 1e-5. Training batch size is 4 and evaluation batch size is 8. Model seed is 42 and sampler seed is 0. The standalone CNN loader uses the original TR0 inputs. Evaluation may split a forward pass to fit memory.

At epochs 3, 6, 9, 12, 15, 18 and 20, select a cutoff on VL0 by exact macro F1 and evaluate TS0. The [grid](../bgmfold/threshold_grid.py) extends the supervised thresholds with low cutoffs and the endpoints 0 and 1. A higher cutoff wins a tie, and an earlier checkpoint wins an epoch tie. Average precision (AP) evaluates the ranking before greedy decoding.

## Compare F1 with the structural profiles

Both workflows produce a file named `layer_summary.csv`. The direct file is long-form, with a row per split, layer and metric. The CNN file has one validation-selected row per layer. Per-layer files include `best.json`, `epoch_metrics.csv`, threshold scans and TensorBoard events.

For the default two-dataset GB.RNA analysis, set `ATTN_OUT` to its `--out` directory and `CNN_SUMMARY` to the CNN `--summary` directory. For a four-model run use the `gbrna` subdirectory as `ATTN_OUT`. The following optional analysis reports Pearson correlation of values and Spearman correlation of average ranks across 32 layers. It uses the full bpRNA-TS0 input cohort, with metric-specific exclusions as defined above.

```bash
python3 - "${ATTN_OUT:?Set ATTN_OUT}" "${CNN_SUMMARY:?Set CNN_SUMMARY}" <<'PY'
from pathlib import Path
import sys
import pandas as pd
attn, cnn = map(Path, sys.argv[1:])
raw = pd.read_csv(attn / "datasets/bprna-spot0/gbrna/layer_summary.csv")
heads = pd.read_csv(cnn / "layer_summary.csv").set_index("layer")
assert heads.index.is_unique
test = raw[raw.split == "test"]
assert test.n_total.eq(1305).all() and heads.test_n.eq(1305).all()
wide = test.pivot(index="layer", columns="metric", values="mean")
assert sorted(wide.index) == sorted(heads.index) == list(range(32))
joined = wide.join(heads[["test_f1"]])
assert joined.notna().all().all()
print(pd.DataFrame({
    "Pearson": joined.corr()["test_f1"],
    "Spearman": joined.rank(method="average").corr()["test_f1"],
}).drop(index="test_f1").round(4))
PY
```

These correlations describe variation across layers within one encoder. They do not establish that any two layers form the best input for a jointly trained fusion model. A separate controlled layer-selection experiment would be needed for that claim.
