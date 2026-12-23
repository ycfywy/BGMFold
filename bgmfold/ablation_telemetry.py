"""Small persistent telemetry helpers, usable without torch."""

import csv
import json
from pathlib import Path


def threshold_label(value):
    # Keep existing .3f tags, but do not merge distinct tiny thresholds into 0.000.
    text = f"{float(value):.8f}".rstrip("0").rstrip(".")
    whole, _, decimals = text.partition(".")
    return whole + "." + decimals.ljust(3, "0")


def log_scan(writer, folder, results, selected, epoch, prefix="val_scan"):
    rows = []
    for dataset, curve in {"mean": results["mean_f1"], **results["by_dataset"]}.items():
        for threshold, f1 in sorted(curve.items(), key=lambda pair: float(pair[0])):
            threshold, f1 = float(threshold), float(f1)
            rows.append(
                dict(
                    epoch=epoch,
                    dataset=dataset,
                    threshold=threshold,
                    f1=f1,
                    selected=abs(threshold - selected) < 1e-12,
                )
            )
            if writer:
                writer.add_scalar(
                    f"{prefix}/{dataset}/t_{threshold_label(threshold)}", f1, epoch
                )
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{prefix}_epoch_{epoch:04d}.csv"
    with path.open("w", newline="") as handle:
        out = csv.DictWriter(handle, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    if writer:
        writer.add_scalar(f"{prefix}/selected_threshold", selected, epoch)
        writer.add_text(
            f"{prefix}/curve",
            "|Threshold|Mean F1|\n|---|---|\n"
            + "\n".join(
                f"|{threshold_label(r['threshold'])}|{r['f1']:.6f}|"
                for r in rows
                if r["dataset"] == "mean"
            ),
            epoch,
        )
        writer.flush()


def log_training_epoch(writer, epoch, *, loss, lr, seconds, components=None):
    """Shared compact TensorBoard schema: all scalar series use one-based epochs."""
    for key, value in {"loss": loss, "lr": lr, "seconds": seconds}.items():
        writer.add_scalar(f"train/{key}", value, epoch)
    for key, value in (components or {}).items():
        writer.add_scalar(f"train/loss_{key}", value, epoch)


def log_pair_metrics(writer, split, epoch, metrics, *, dataset=None):
    # Preserve the trainer's aggregation; show only the primary pairing metrics.
    prefix = f"{split}/{dataset}" if dataset else split
    for key in ("precision", "recall", "f1", "exact_f1", "ap"):
        if metrics.get(key) is not None:
            writer.add_scalar(f"{prefix}/{key}", metrics[key], epoch)


def append_epoch(folder, record):
    path = Path(folder) / "epoch_metrics.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
