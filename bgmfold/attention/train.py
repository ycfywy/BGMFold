"""Fit independent bpRNA contact CNNs to frozen GB.RNA attention layers."""

from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
import yaml

from bgmfold.ablation_telemetry import log_pair_metrics, log_training_epoch
from bgmfold.data.datasets import (
    build_length_bucketed_eval_dataloaders,
    build_length_bucketed_train_dataloader,
)
from bgmfold.gpu_telemetry import EpochGpuTelemetry, log_gpu_epoch
from bgmfold.io import archive_run_records
from bgmfold.metrics import probability_threshold_logit
from bgmfold.models.rnafm_encoder import RNAEncoderFeatureExtractor
from bgmfold.threshold_grid import low_probability_threshold_candidates
from bgmfold.training.engine import publish_checkpoint
from bgmfold.utils import set_seed


class AttentionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Conv2d(32, 32, 1)
        self.blocks = nn.ModuleList(
            nn.ModuleList(
                (nn.Conv2d(32, 32, 3, padding=1), nn.Conv2d(32, 32, 3, padding=1))
            )
            for _ in range(2)
        )
        self.output = nn.Conv2d(32, 1, 1)

    def forward(self, attention, valid):
        # Zero invalid activations after each convolution stage so CNN biases
        # outside the RNA do not leak back through the next spatial kernel.
        spatial = (valid[:, :, None] & valid[:, None, :]).unsqueeze(1)
        x = F.gelu(self.input(attention)).masked_fill(~spatial, 0)
        for first, second in self.blocks:
            local = F.gelu(first(x)).masked_fill(~spatial, 0)
            x = (x + second(local)).masked_fill(~spatial, 0)
        z = self.output(x).squeeze(1).float()
        return (z + z.transpose(-1, -2)) * 0.5


def extract(encoder, sequences):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _, maps, valid = encoder(sequences)
    return maps.split(32, dim=1), valid


def evaluate_batch(encoder, heads, sequences):
    # Keep an eval loader batch of 8, splitting the forward only if needed.
    try:
        maps, valid = extract(encoder, sequences)
        return [
            [
                m[: len(s), : len(s)].numpy()
                for m, s in zip(head(a, valid).cpu(), sequences)
            ]
            for head, a in zip(heads, maps)
        ]
    except torch.cuda.OutOfMemoryError:
        if len(sequences) == 1:
            raise
        # Release tensors from this failed forward before retrying.
        maps = valid = None
    torch.cuda.empty_cache()
    middle = len(sequences) // 2
    print(
        f"Eval OOM: splitting forward {len(sequences)} -> {middle}+{len(sequences) - middle}",
        flush=True,
    )
    first = evaluate_batch(encoder, heads, sequences[:middle])
    second = evaluate_batch(encoder, heads, sequences[middle:])
    return [a + b for a, b in zip(first, second)]


def score_rna(logits, target, cutoffs):
    """One stable sort supplies both tie-aware AP and all greedy F1 cutoffs."""
    length = len(logits)
    i, j = np.triu_indices(length, 1)
    scores = logits[i, j]
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite contact logits")
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    labels = target[i[order], j[order]] > 0.5
    positives = int(labels.sum())
    if positives:
        # AP groups identical scores before updating precision / recall.
        ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
        hits = labels.cumsum()[ends]
        ap = float(np.sum(np.diff(hits, prepend=0) * hits / (ends + 1)) / positives)
    else:
        ap = 0.0
    used = [False] * length
    kept = []
    minimum = cutoffs.min()
    for k, (a, b) in enumerate(zip(i[order].tolist(), j[order].tolist())):
        if scores[k] < minimum:
            break
        if not used[a] and not used[b]:
            used[a] = used[b] = True
            kept.append(k)
            if len(kept) == length // 2:
                break
    n = np.searchsorted(-scores[kept].astype(np.float64), -cutoffs, side="right")
    tp = np.r_[0, labels[kept].cumsum()][n]
    return np.stack(
        [
            tp / np.maximum(n, 1),
            tp / max(positives, 1),
            2 * tp / np.maximum(n + positives, 1),
        ]
    ), ap


@torch.no_grad()
def evaluate(encoder, heads, loader, grids):
    for head in heads:
        head.eval()
    cutoffs = [
        np.array([probability_threshold_logit(t) for t in grid]) for grid in grids
    ]
    totals = [np.zeros((3, len(grid))) for grid in grids]
    ap_sums = [0.0] * len(heads)
    n = 0
    for batch in loader:
        sequences = batch["sequences"]
        predictions = evaluate_batch(encoder, heads, sequences)
        targets = batch["contact_map"].numpy()
        for layer_index, outputs in enumerate(predictions):
            for k, (seq, logits) in enumerate(zip(sequences, outputs)):
                length = len(seq)
                scores, ap = score_rna(
                    logits, targets[k, :length, :length], cutoffs[layer_index]
                )
                totals[layer_index] += scores
                ap_sums[layer_index] += ap
        n += len(sequences)
    if not n:
        raise ValueError("Empty evaluation split")
    return [
        dict(precision=m[0] / n, recall=m[1] / n, f1=m[2] / n, ap=ap / n, n=n)
        for m, ap in zip(totals, ap_sums)
    ]


def write_csv(path, rows):
    temp = path.with_suffix(".csv.partial")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def train_group(cfg, encoder, layers, loaders, summary, work, checkpoints):
    train, val, test = loaders
    encoder.attention_layer_indices = tuple(layers)
    encoder.num_attn_layers = len(layers)
    encoder.attn_channels = len(layers) * 32
    folders = [summary / f"layer_{i:02d}" for i in layers]
    for path in folders:
        path.mkdir()
    heads = []
    for _ in layers:
        set_seed(cfg["seed"])
        heads.append(AttentionCNN().cuda())
    optimizers = [
        torch.optim.AdamW(
            head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
        for head in heads
    ]
    updates = cfg["epochs"] * len(train)
    schedulers = [
        torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=cfg["end_lr"] / cfg["lr"],
            total_iters=max(1, updates - 1),
        )
        for optimizer in optimizers
    ]
    grid = sorted({*low_probability_threshold_candidates(), 1.0})
    best = [None] * len(layers)
    histories = [[] for _ in layers]
    print(f"Starting layers {layers}; optimizer_steps={updates}", flush=True)
    gpu_telemetry = EpochGpuTelemetry(
        getattr(torch.cuda.get_device_properties(0), "uuid", None),
        logging.getLogger(__name__),
    )
    with ExitStack() as stack:
        stack.callback(gpu_telemetry.finish)
        writers = [
            stack.enter_context(SummaryWriter(str(path / "tensorboard")))
            for path in folders
        ]
        for epoch in range(1, cfg["epochs"] + 1):
            started = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            train.batch_sampler.set_epoch(epoch - 1)
            for head in heads:
                head.train()
            sums = [0.0] * len(layers)
            n = 0
            for step, batch in enumerate(train, 1):
                if step == 1:
                    gpu_telemetry.start()
                sequences = batch["sequences"]
                attention, valid = extract(encoder, sequences)
                target = batch["contact_map"].cuda(non_blocking=True)
                pairs = (valid.unsqueeze(1) & valid.unsqueeze(2)).triu(diagonal=1)
                weight = pairs.sum((1, 2)).clamp_min(1)
                for k, (head, optimizer, scheduler, maps) in enumerate(
                    zip(heads, optimizers, schedulers, attention)
                ):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = head(maps, valid)
                    bce = F.binary_cross_entropy_with_logits(
                        logits, target, reduction="none"
                    )
                    loss = ((bce * pairs).sum((1, 2)) / weight).mean()
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    value = float(loss.detach())
                    sums[k] += value * len(sequences)
                n += len(sequences)
                if step % 200 == 0 or step == len(train):
                    print(
                        f"layers={layers} epoch={epoch}/{cfg['epochs']} step={step}/{len(train)} "
                        f"B={len(sequences)} L={max(map(len, sequences))} "
                        f"loss={[round(s / n, 6) for s in sums]} "
                        f"peak_allocated_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}",
                        flush=True,
                    )
                del attention, maps, valid, target, pairs, weight, logits, bce, loss
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            elapsed = perf_counter() - started
            # One copy per group: all probes here share the same device/workload.
            log_gpu_epoch(writers[0], epoch, gpu_telemetry.finish())
            rows = [
                dict(
                    epoch=epoch,
                    train_loss=total / n,
                    lr=optimizer.param_groups[0]["lr"],
                    train_seconds=elapsed,
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    eval_seconds=None,
                    threshold=None,
                    val_f1=None,
                    val_ap=None,
                    val_precision=None,
                    val_recall=None,
                    val_n=None,
                    test_f1=None,
                    test_ap=None,
                    test_precision=None,
                    test_recall=None,
                    test_n=None,
                )
                for total, optimizer in zip(sums, optimizers)
            ]
            if epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]:
                start = perf_counter()
                val_results = evaluate(encoder, heads, val, [grid] * len(layers))
                selected = [
                    max(range(len(grid)), key=lambda i: (r["f1"][i], grid[i]))
                    for r in val_results
                ]
                test_results = evaluate(
                    encoder, heads, test, [[grid[i]] for i in selected]
                )
                for k, (layer, row, vr, tr, i) in enumerate(
                    zip(layers, rows, val_results, test_results, selected)
                ):
                    row.update(eval_seconds=perf_counter() - start, threshold=grid[i])
                    for split, result, ix in (("val", vr, i), ("test", tr, 0)):
                        row.update(
                            {
                                f"{split}_{key}": float(result[key][ix])
                                for key in ("precision", "recall", "f1")
                            }
                        )
                        row.update(
                            {f"{split}_ap": result["ap"], f"{split}_n": result["n"]}
                        )
                    write_csv(
                        folders[k] / f"val_scan_epoch_{epoch:02d}.csv",
                        [
                            dict(
                                threshold=t,
                                **{
                                    key: float(vr[key][j])
                                    for key in ("precision", "recall", "f1")
                                },
                            )
                            for j, t in enumerate(grid)
                        ],
                    )
                    if best[k] is None or row["val_f1"] > best[k]["val_f1"]:
                        best[k] = dict(layer=layer, **row)
                        local = work / f"layer_{layer:02d}"
                        local.mkdir(exist_ok=True)
                        torch.save(
                            dict(model=heads[k].state_dict(), selection=best[k]),
                            local / "best.pt",
                        )
                        publish_checkpoint(
                            str(local / "best.pt"),
                            str(checkpoints / local.name),
                            logging.getLogger(__name__),
                        )
                        (folders[k] / "best.json").write_text(
                            json.dumps(best[k], indent=2) + "\n"
                        )
                    print(
                        f"layer={layer:02d} epoch={epoch} threshold={row['threshold']:.6g} "
                        f"VL F1={row['val_f1']:.4f} AP={row['val_ap']:.4f} "
                        f"TS F1={row['test_f1']:.4f} AP={row['test_ap']:.4f}",
                        flush=True,
                    )
            for k, (writer, row) in enumerate(zip(writers, rows)):
                histories[k].append(row)
                write_csv(folders[k] / "epoch_metrics.csv", histories[k])
                log_training_epoch(
                    writer,
                    epoch,
                    loss=row["train_loss"],
                    lr=row["lr"],
                    seconds=row["train_seconds"],
                )
                if row["threshold"] is not None:
                    writer.add_scalar("val/threshold", row["threshold"], epoch)
                    writer.add_scalar("val/best_f1", best[k]["val_f1"], epoch)
                    for split in ("val", "test"):
                        metrics = {
                            key: row[f"{split}_{key}"]
                            for key in ("precision", "recall", "f1", "ap")
                        }
                        log_pair_metrics(writer, split, epoch, metrics)
                writer.flush()
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "encoder", "summary", "work", "checkpoints"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="Parent containing bprna-spot0/")
    parser.add_argument(
        "--archive", type=Path, help="Optional ZIP for TensorBoard and layer reports"
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.data_root is not None:
        cfg["data_dir"] = str(args.data_root / "bprna-spot0")
    if args.summary.exists():
        raise FileExistsError(f"Use a new attention summary directory: {args.summary}")
    args.summary.mkdir(parents=True)
    groups = cfg["layer_groups"]
    if sorted(i for group in groups for i in group) != list(range(32)) or any(
        not 1 <= len(group) <= 3 or group != sorted(group) for group in groups
    ):
        raise ValueError(
            "Expected layers 0–31 exactly once, in ascending groups of up to 3"
        )
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one visible GPU")
    args.work.mkdir(parents=True)
    torch.cuda.set_device(0)
    set_seed(cfg["seed"])
    encoder = (
        RNAEncoderFeatureExtractor(
            str(args.encoder), freeze=True, attention_layer_indices=groups[0]
        )
        .cuda()
        .eval()
    )
    if encoder.model_type != "rnabert" or (encoder.num_layers, encoder.num_heads) != (
        32,
        32,
    ):
        raise ValueError("Expected GB.RNA with 32 layers and 32 attention heads")
    # Keep the same eager math for upstream layers in every group, as in the
    # original all-layer structural analysis, but retain only the selected maps.
    for layer in encoder.model.encoder.layer:
        layer.attention.self.force_eager_attention = True

    def dataset(split, filename):
        return [
            dict(
                name=f"bprna-spot0-{split}", path=str(Path(cfg["data_dir"]) / filename)
            )
        ]

    train = build_length_bucketed_train_dataloader(
        dataset("train", "train.parquet"),
        None,
        num_workers=cfg["num_workers"],
        min_batch_size=cfg["train_batch_size"],
        max_batch_size=cfg["train_batch_size"],
        seed=cfg["sampler_seed"],
        batch_mode="random_fixed",
    )

    def eval_loader(split, filename):
        return next(
            iter(
                build_length_bucketed_eval_dataloaders(
                    dataset(split, filename),
                    None,
                    num_workers=cfg["num_workers"],
                    min_batch_size=cfg["eval_batch_size"],
                    max_batch_size=cfg["eval_batch_size"],
                    batch_mode="sequential_fixed",
                ).values()
            )
        )

    loaders = (
        train,
        eval_loader("val", "validation.parquet"),
        eval_loader("test", "test.parquet"),
    )
    best = []
    for layers in groups:
        best.extend(
            train_group(
                cfg, encoder, layers, loaders, args.summary, args.work, args.checkpoints
            )
        )
        write_csv(
            args.summary / "layer_summary.csv",
            sorted(best, key=lambda row: row["layer"]),
        )
    if args.archive:
        archive_run_records(
            args.archive, {"summary": args.summary, "config.yaml": args.config}
        )


if __name__ == "__main__":
    main()
