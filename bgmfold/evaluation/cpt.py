"""Re-evaluate C, P, and T from one bpRNA suite and export error-analysis tables."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from bgmfold.evaluation.decoding import (
    decode_curve,
    load_record,
    metrics,
    unordered_pairs,
)
from bgmfold.evaluation.run import ROOT, dataset_jobs, infer
from bgmfold.io import bundle_reports, write_csv, write_json
from bgmfold.threshold_grid import default_threshold_candidates

GROUPS = {
    "C": ("contact_only", "contact"),
    "P": ("contact_pairedness", "pairedness"),
    "T": ("contact_pairtype", "pairtype"),
}
SCORES = ("precision", "recall", "f1")
COUNTS = ("tp", "fp", "fn")
TYPES = ("AU", "GC", "GU", "Other")
BASE_TYPES = {"AU": "AU", "UA": "AU", "GC": "GC", "CG": "GC", "GU": "GU", "UG": "GU"}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score_edges(sequence, reference, prediction):
    """Count each undirected base pair once, apart from macro matrix scores."""
    matched, false_pairs, missed = (
        prediction & reference,
        prediction - reference,
        reference - prediction,
    )
    paired = {nt for edge in reference for nt in edge}
    state = sum(i not in paired or j not in paired for i, j in false_pairs)
    seq = sequence.upper().replace("T", "U")
    types = {name: Counter(dict.fromkeys(COUNTS, 0)) for name in TYPES}
    for label, edges in zip(COUNTS, (matched, false_pairs, missed)):
        for i, j in edges:
            types[BASE_TYPES.get(seq[i] + seq[j], "Other")][label] += 1
    counts = dict(
        tp=len(matched),
        fp=len(false_pairs),
        fn=len(missed),
        fp_state=state,
        fp_partner=len(false_pairs) - state,
    )
    return counts, types


def cache_paths(cache, split, expected_ids):
    paths = sorted((cache / "bprna" / split).glob("*.npz"))
    names = {hashlib.sha256(i.encode()).hexdigest() + ".npz" for i in expected_ids}
    if {path.name for path in paths} != names:
        raise ValueError(f"Missing or unexpected predictions for {split}")
    return paths


def evaluate_cache(cache, report, split_ids, reference):
    grid = default_threshold_candidates()
    validation = cache_paths(cache, "val", split_ids["val"])
    val = np.stack(
        [metrics(decode_curve(load_record(path), grid)[0])[:, 2] for path in validation]
    ).mean(axis=0)
    index = max(range(len(grid)), key=lambda i: (val[i], grid[i]))
    threshold = grid[index]
    write_csv(
        report / "val_threshold_scan.csv",
        [{"threshold": cutoff, "f1": float(f1)} for cutoff, f1 in zip(grid, val)],
    )
    totals = Counter()
    pooled = {name: Counter() for name in TYPES}
    cases = []
    with gzip.open(report / "ts0_pairs.jsonl.gz", "wt", encoding="utf-8") as evidence:
        for path in cache_paths(cache, "test", split_ids["test"]):
            record = load_record(path)
            identity, seq = record["id"], record["sequence"]
            ref = {tuple(edge) for edge in unordered_pairs(record["gt_cells"]).tolist()}
            signature = (seq, ref)
            if reference.setdefault(identity, signature) != signature:
                raise ValueError(
                    f"Sequence or reference mismatch across checkpoints: {identity}"
                )
            dense_counts, pairs = decode_curve(record, [threshold], return_pairs=True)
            pred = {tuple(edge) for edge in pairs}
            counts, types = score_edges(seq, ref, pred)
            scores = dict(zip(SCORES, metrics(dense_counts)[0].tolist()))
            totals.update(counts)
            for name in TYPES:
                pooled[name].update(types[name])
            row = dict(
                id=identity, length=len(seq), threshold=threshold, **counts, **scores
            )
            row.update(
                {f"{name}_{key}": types[name][key] for name in TYPES for key in COUNTS}
            )
            cases.append(row)
            evidence.write(
                json.dumps(
                    dict(
                        id=identity,
                        sequence=seq,
                        split="test",
                        pair_index_base=0,
                        threshold=threshold,
                        gt_pairs=sorted(ref),
                        predicted_pairs=sorted(pred),
                    )
                )
                + "\n"
            )
    if {case["id"] for case in cases} != split_ids["test"]:
        raise ValueError("Incomplete TS0 evidence")
    write_csv(report / "ts0_per_rna.csv", sorted(cases, key=lambda row: row["id"]))
    return (
        dict(
            n=len(cases),
            threshold=threshold,
            **{key: sum(row[key] for row in cases) / len(cases) for key in SCORES},
        ),
        totals,
        pooled,
    )


def write_tables(output, results):
    c, p, t = (results[model] for model in GROUPS)
    write_csv(
        output / "CPT_TS0_macro.csv",
        [dict(model=model, **result[0]) for model, result in results.items()],
    )
    errors = []
    for key in ("fp_state", "fp_partner", "fp", *SCORES):
        a, b = (c[0][key], p[0][key]) if key in SCORES else (c[1][key], p[1][key])
        if key in SCORES:
            delta, unit = 100 * (b - a), "pp"
        else:
            delta, unit = 100 * (b - a) / a if a else None, "% of C"
        errors.append(dict(metric=key, C=a, P=b, change=delta, change_unit=unit))
    write_csv(output / "CP_pairedness_errors.csv", errors)
    by_type = []
    for name in TYPES:
        row = dict(type=name)
        for model, result in (("C", c), ("T", t)):
            counts = result[2][name]
            values = metrics([counts[key] for key in COUNTS]).tolist()
            row.update({f"{model}_{key}": counts[key] for key in COUNTS})
            row.update({f"{model}_{key}": value for key, value in zip(SCORES, values)})
        row.update(
            {
                f"delta_{key}_pp": 100 * (row[f"T_{key}"] - row[f"C_{key}"])
                for key in SCORES
            }
        )
        by_type.append(row)
    write_csv(output / "CT_pair_type.csv", by_type)


def configured_runs(
    training, checkpoint_root, encoder, primus_batch=None, summary_root=None
):
    if primus_batch:
        if Path(primus_batch).name != primus_batch or primus_batch in (".", ".."):
            raise ValueError("Expected a single batch directory name")
        checkpoint_root = checkpoint_root or Path("/primus_oss/save_checkpoint")
    else:
        manifest = json.loads((training / "training_status.json").read_text())
        if manifest["experiment"] != "bprna":
            raise ValueError("Expected one bpRNA suite directory")
    jobs = []
    common = None
    for model, (role, task) in GROUPS.items():
        if primus_batch:
            run_name = f"{primus_batch}_{role}"
            run = summary_root / run_name
            status = json.loads((run / "status.json").read_text()).get(role)
            config_path = run / role / "config.yaml"
            checkpoint = checkpoint_root / run_name / role / "best.pt"
        else:
            status = manifest["models"].get(role, {}).get("status")
            config_path = training / role / "resolved_config.yaml"
            checkpoint = (
                checkpoint_root / role
                if checkpoint_root
                else training / role / "checkpoints"
            ) / "best.pt"
        if status != "completed":
            raise ValueError(f"Training suite has no completed {role} run")
        config = yaml.safe_load(config_path.read_text())
        comparison = {key: config[key] for key in ("data", "optim", "eval")}
        comparison.update(
            seed=config["experiment"]["seed"],
            epochs=config["train"]["num_epochs"],
            freeze_epochs=config["train"]["encoder_freeze_epochs"],
            encoder=config["model"]["rna_encoder_path"],
            fusion=config["model"]["fusion_mode"],
        )
        if common is None:
            common = comparison
        if comparison != common:
            raise ValueError(f"Training settings disagree for {role}")
        cfg = config["model"]
        if encoder:
            cfg["rna_encoder_path"] = str(encoder.resolve())
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        jobs.append((model, task, cfg, checkpoint))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--training-run", type=Path, help="One completed BGMFold bpRNA suite"
    )
    source.add_argument(
        "--primus-batch",
        help="Common name prefix of the original per-group Primus runs",
    )
    parser.add_argument(
        "--summary-root",
        type=Path,
        default=Path("/primus_oss/summary"),
        help="Parent of runs named by --primus-batch",
    )
    parser.add_argument(
        "--checkpoint-root", type=Path, help="Published checkpoint parent, if relocated"
    )
    parser.add_argument(
        "--encoder-config",
        type=Path,
        help="Override encoder directory for model construction",
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    jobs = configured_runs(
        args.training_run,
        args.checkpoint_root,
        args.encoder_config,
        args.primus_batch,
        args.summary_root,
    )
    datasets = dataset_jobs("bprna", args.data_root)
    ids = {
        split: set(pd.read_parquet(path, columns=["id"]).id.astype(str))
        for _, split, path in datasets
    }
    if (len(ids["val"]), len(ids["test"])) != (1300, 1305):
        raise ValueError("Expected complete bpRNA VL0 and TS0")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "logs").mkdir()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.output / "logs/evaluation.log"),
        ],
    )
    reference = {}
    results = {}
    for model, task, config, checkpoint in jobs:
        logging.info("Evaluating %s from %s", model, checkpoint)
        folder = args.output / "reports" / model
        with TemporaryDirectory(prefix=f"bgmfold-cpt-{model}-") as scratch:
            cache = Path(scratch)
            audit = infer(
                checkpoint,
                config,
                cache,
                datasets,
                args.batch_size,
                amp=True,
                device=args.device,
                task=task,
            )
            results[model] = evaluate_cache(cache, folder, ids, reference)
        write_json(folder / "inference.json", audit)
        logging.info("%s TS0 metrics: %s", model, results[model][0])
    write_tables(args.output / "reports" / "tables", results)
    write_json(
        args.output / "reports" / "protocol.json",
        {
            "training_run": (
                str(args.training_run.resolve())
                if args.training_run
                else args.primus_batch
            ),
            "split_sha256": {split: checksum(path) for _, split, path in datasets},
            "threshold_selection": "Highest validation exact macro F1, higher threshold on exact ties",
            "decoding": "Stable raw-logit greedy with at most one partner. No self-pairs or auxiliary gating.",
            "test": "TS0 exact per-RNA macro. Per-type metrics pool undirected edges.",
        },
    )
    logging.info("Results: %s", bundle_reports(args.output))


if __name__ == "__main__":
    main()
