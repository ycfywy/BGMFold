"""Compare layer metrics on the same RNAs across all four attention encoders."""

import argparse
import json
from pathlib import Path
import pandas as pd

from bgmfold.io import archive_run_records


VERSIONS = {
    "gbrna": "gbrna",
    "rnafm": "rnafm",
    "rinalmo": "rinalmo",
    "rnaernie": "rnaernie",
}
METRICS = [
    "partner_rank",
    "stem_recovery_0.5",
    "stem_recovery_0.75",
    "stem_recovery_1",
    "stem_mean_coverage",
]
POLICY_KEYS = [
    "seed",
    "stem_min_separation",
    "min_stem_length",
    "partner_min_separation",
    "topk",
    "aggregation",
    "stem_eligibility",
    "stem_mean_coverage_definition",
]


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_sources(run, dataset):
    sources = {}
    for family, version in VERSIONS.items():
        base = run / family / "datasets" / dataset
        source = base / version
        require(
            read_json(source / "status.json")["status"] == "completed",
            f"Incomplete: {source}",
        )
        protocol = read_json(base / "protocol.json")
        require(
            protocol["encoder_family"] == family
            and set(METRICS) <= set(protocol["metrics"]),
            f"Incorrect model or missing metrics: {base}",
        )
        sources[family] = (
            base,
            source,
            protocol,
            int(read_json(source / "encoder_audit.json")["n_layers"]),
        )
    reference = sources["gbrna"][2]
    for base, _, protocol, _ in sources.values():
        require(
            set(protocol["data"]) == set(reference["data"])
            and all(protocol[key] == reference[key] for key in POLICY_KEYS),
            f"Incompatible splits or metric protocols: {base}",
        )
        for split, info in protocol["data"].items():
            require(
                info["sha256"] == reference["data"][split]["sha256"],
                f"Different source dataset: {base}/{split}",
            )
    return sources


def read_snapshot(path, expected):
    frame = pd.read_parquet(path, columns=["id", "sequence", "secondary_structure"])
    frame["id"] = frame["id"].astype(str)
    require(
        len(frame) == expected and frame.id.is_unique,
        f"Incomplete or duplicate RNAs: {path}",
    )
    return frame.set_index("id")


def score_split(path, selected, common_ids, layers, version, split):
    keys = [
        "id",
        "layer",
        "length",
        "version",
        "split",
        "n_stems",
        "n_partner_endpoints",
    ]
    frame = pd.read_csv(
        path,
        usecols=keys + METRICS,
        dtype={"id": str},
        keep_default_na=False,
        na_values={metric: [""] for metric in METRICS},
    )
    require(
        set(frame.id) == set(selected.index)
        and len(frame) == len(selected) * layers
        and not frame.duplicated(["id", "layer"]).any()
        and set(frame.layer) == set(range(layers))
        and frame.version.eq(version).all()
        and frame.split.eq(split).all(),
        f"Incomplete layer grid or wrong version/split: {path}",
    )
    require(
        frame.length.eq(frame.id.map(selected.sequence.str.len())).all(),
        f"Length mismatch: {path}",
    )
    frame = frame.loc[frame.id.isin(common_ids)]
    for metric in METRICS:
        values = frame[metric]
        valid = frame[
            "n_partner_endpoints" if metric == "partner_rank" else "n_stems"
        ].gt(0)
        require(
            values.notna().eq(valid).all() and values[valid].between(0.0, 1.0).all(),
            f"Invalid {metric}: {path}",
        )
    group = frame.groupby("layer")[METRICS]

    def long(wide, value):
        return wide.reset_index().melt(
            id_vars="layer", var_name="metric", value_name=value
        )

    summary = long(group.mean(), "mean").merge(
        long(group.count(), "n_valid"), on=["layer", "metric"]
    )
    summary["n_total"] = len(common_ids)
    return summary


def summarize_run(run):
    rows, memberships, cohorts = [], [], []
    for dataset in ["bprna-spot0", "rnastralign.600"]:
        sources = read_sources(run, dataset)
        for split in sources["gbrna"][2]["data"]:
            snapshots = {
                family: read_snapshot(
                    base / "data" / f"{split}.parquet",
                    protocol["data"][split]["n_requested"],
                )
                for family, (base, _, protocol, _) in sources.items()
            }
            common = sorted(
                set.intersection(*(set(frame.index) for frame in snapshots.values()))
            )
            require(common, f"No common RNAs: {dataset}/{split}")
            reference = snapshots["gbrna"].loc[common]
            memberships.extend(
                dict(dataset=dataset, split=split, id=rna_id) for rna_id in common
            )
            for family, (_, source, protocol, layers) in sources.items():
                selected = snapshots[family]
                require(
                    reference.equals(selected.loc[common]),
                    f"Ground truth mismatch: {dataset}/{split}/{family}",
                )
                folder = source / f"{split}_per_rna_layers.csv"
                score = score_split(
                    folder, selected, common, layers, VERSIONS[family], split
                )
                score.insert(0, "model", family)
                score.insert(0, "split", split)
                score.insert(0, "dataset", dataset)
                rows.append(score)
                cohorts.append(
                    dict(
                        dataset=dataset,
                        split=split,
                        model=family,
                        source_n=protocol["data"][split]["n_full"],
                        evaluated_n=len(selected),
                        common_n=len(common),
                        n_layers=layers,
                    )
                )
    output = run / "comparison"
    output.mkdir(exist_ok=True)
    summary = pd.concat(rows, ignore_index=True)
    valid_counts = summary.groupby(["dataset", "split", "metric"]).n_valid.nunique()
    require(valid_counts.eq(1).all(), "Unequal valid counts on common RNAs")
    files = {
        "common_layer_means.csv": summary,
        "common_cohorts.csv": pd.DataFrame(cohorts),
        "common_rna_ids.csv": pd.DataFrame(memberships),
    }
    for name, frame in files.items():
        frame.to_csv(output / name, index=False)
    return archive_run_records(
        output / "attention_four_models_common.zip",
        {name: output / name for name in files},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    print(summarize_run(parser.parse_args().run_root))
