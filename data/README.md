# Datasets and split membership

[Training matrix](../docs/training.md) · [Evaluation](../docs/evaluation.md) · [ArchiveII family folds](#archiveii)

The project contains prepared Parquet splits and a separate ArchiveII family-fold archive. Counts refer to records in the specified files. They are not counts of unique sequences. Keep the split source and length limit with any reported score.

## Prepared splits

The [manifest](datasets.json) records row counts, length ranges and SHA-256 hashes. Each file contains `id`, `sequence` and `secondary_structure`. The [parser](../bgmfold/data/dotbracket.py) supports extended dot-bracket annotations, including crossing pairs. Dataset ownership and source terms remain applicable.

| Directory | Train | Validation | Test | Source and use |
|---|---:|---:|---:|---|
| `bprna-spot0/` | 10,814 | 1,300 | 1,305 | MultiMolecule copy of TR0, VL0 and TS0. Standard prediction, ablations, attention profiles and layer-wise CNNs |
| `bprna-tr1-depfold/` | 20,431 | — | — | [DEPfold TR1](bprna-tr1-depfold/README.md), with original distributed labels |
| `bprna-new/` | — | — | 5,401 | [bpRNA-new](bprna-new/README.md), tested after TR1 training and VL0 selection |
| `rnastralign.600/` | 20,923 | 2,581 | 2,574 | PriFold splits up to 600 nt. Training, transfer source and attention profiles |
| `archiveii.600/` | — | — | 3,911 | PriFold test records up to 600 nt. Direct transfer from RNAStrAlign |

The launcher uses `train.parquet`, `validation.parquet` and `test.parquet` where applicable. For another local copy, supply `--data-root` with the same layout. The RNAStrAlign training input is the training split only. These prepared comparisons retain the published split membership. No new cross-dataset deduplication or family separation is imposed.

TR1 includes TR0 sequences and mutants derived from bpRNA-new sequences. Describe this protocol as augmented training. A claim of no target-family exposure would require a different training set.

## Test cohorts

[Reference counts](test_cohorts.json) identify RNAs with at least one crossing pair of arcs. The pseudoknot evaluation uses all pairs in the selected RNAs.

| Dataset | Test records | With pseudoknots | Empty reference | Length <490 nt | With pseudoknots at <490 nt |
|---|---:|---:|---:|---:|---:|
| RNAStrAlign.600 | 2,574 | 364 | 0 | 2,492 | 296 |
| ArchiveII.600 | 3,911 | 1,039 | 5 | 3,845 | 997 |
| bpRNA-TS0 | 1,305 | 129 | 1 | 1,303 | 129 |

The bpRNA length-restricted counts are descriptive. Standard TS0 evaluation uses the full split.

## ArchiveII

The [nine-fold launcher](../scripts/train_archiveii.sh) reads `archiveii_lofo/rna_ss_data.zip` from the [GB.RNA data release](https://huggingface.co/datasets/genbio-ai/rna-secondary-structure-prediction/tree/4aaf6b325b2132cf73efd2ae0bff499113d18be4). It consumes the supplied CT files under `rna_ss_data/archiveII/<family>/{train,valid,test}/`. The [converter](../bgmfold/data/archiveii.py) verifies reciprocal pairing, sequence positions, the 512 nt limit and split totals. It writes `train.parquet`, `val.parquet` and `test.parquet` in each fold's working directory. No random resplit is performed.

| Code | Held-out family | Train | Validation | Test |
|---|---|---:|---:|---:|
| `srp` | SRP RNA | 2,653 | 294 | 918 |
| `23s` | 23S rRNA | 3,465 | 385 | 15 |
| `telomerase` | Telomerase RNA | 3,447 | 383 | 35 |
| `16s` | 16S rRNA | 3,419 | 379 | 67 |
| `grp1` | Group I intron | 3,412 | 379 | 74 |
| `RNaseP` | RNase P RNA | 3,070 | 341 | 454 |
| `tmRNA` | tmRNA | 3,063 | 340 | 462 |
| `tRNA` | tRNA | 2,978 | 330 | 557 |
| `5s` | 5S rRNA | 2,324 | 258 | 1,283 |

Each row contains 3,865 records across its three splits. Summing the nine test counts also gives 3,865. Training and validation records recur across folds. Family holdout describes downstream supervision and makes no claim about GB.RNA pretraining membership. Use the [family-level scoring rule](../docs/evaluation.md#archiveii) for this protocol.
