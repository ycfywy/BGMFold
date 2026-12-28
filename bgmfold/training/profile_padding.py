"""Compare padding strategies on identical GB.RNA training batches."""

import argparse
import fcntl
import json
import math
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from statistics import mean

import yaml

from bgmfold.io import write_csv, write_json
from bgmfold.training import profile_bprna as profile
from bgmfold.training import utilization

MODES = ("baseline", "split", "packed", "combined")
GB16_MODES = ("baseline", "packed")
ROOT = Path("/tmp/bgmfold_bs650")
GB16_ROOT = Path("/tmp/bgmfold_bs16")
FIELDS = ("gpu", "mode", "replica") + profile.FIELDS + utilization.FIELDS


def settings(base, encoder, folder, gpu, mode, *, full_epochs=False, gb16=False):
    cfg = profile.recipe(base, encoder, folder, 8, gpu, no_cudnn_sdp=True)
    if gb16:
        if not full_epochs or mode not in GB16_MODES:
            raise ValueError("1.6B requires two full epochs of baseline or packed training")
        cfg["logging"]["encoder_param_range"] = [1_400_000_000, 1_800_000_000]
    cfg["train"].update(
        dynamic_pair_split=mode in ("split", "combined"),
        pack_valid_pairs=mode in ("packed", "combined"),
        log_every_n_steps=10,
    )
    # Bound the total number of worker processes across all eight jobs.
    cfg["data"]["num_workers"] = 2
    cfg["logging"]["utilization"] = {
        "gpu": gpu["index"],
        "peak": gpu["peak"],
        "full_epochs": full_epochs,
    }
    return cfg


def check_batches(jobs, rows, full_ids=None):
    steps = utilization.WINDOWS if full_ids is None else [math.ceil(len(full_ids) / 8)] * 2
    reference = None
    for (output, _, mode), row in zip(jobs, rows, strict=True):
        if row["status"] != "ok":
            continue
        try:
            records = (output / "tensorboard/epoch_metrics.jsonl").read_text().splitlines()
            if len(records) != len(steps):
                raise ValueError("missing measurement window")
            observed = []
            for epoch, count in enumerate(steps, 1):
                metrics = json.loads(records[epoch - 1])
                if metrics["global_step"] != sum(steps[:epoch]):
                    raise ValueError("optimizer updates differ from original batch count")
                if not math.isfinite(metrics["loss"]):
                    raise ValueError("non-finite training loss")
                data = json.loads((output / f"utilization_{epoch}.json").read_text())
                batches = list(zip(data["ids"], data["lengths"], strict=True))
                expected = len(full_ids) if full_ids is not None else count * 8
                if len(batches) != count or any(
                    len(ids) != min(8, expected - i * 8) or len(sizes) != len(ids)
                    for i, (ids, sizes) in enumerate(batches)
                ):
                    raise ValueError("unexpected batch dimensions")
                if full_ids is not None:
                    if {key for ids, _ in batches for key in ids} != full_ids:
                        raise ValueError("incomplete TR0 coverage")
                    if metrics["samples"] != expected or not metrics.get("useful_tflops"):
                        raise ValueError("incomplete epoch metrics")
                    if epoch == 1:
                        row["epoch1_seconds"] = metrics["train_seconds"]
                if data["dynamic_split"] != (mode in ("split", "combined")) or data[
                    "packed_fusion"
                ] != (mode in ("packed", "combined")):
                    raise ValueError("mode mismatch")
                observed.append(batches)
            if reference is None:
                reference = observed
            if observed != reference:
                raise ValueError("original IDs or lengths differ between runs")
        except (OSError, KeyError, ValueError) as exc:
            print(f"{output.name}: {exc}")
            row["status"] = "invalid_measurement"


def compare(rows, *, full_epochs=False, modes=MODES, repeats=2):
    def averages(group):
        keys = (
            "seconds_per_step",
            "samples_per_second",
            "memory_used_peak_gib",
            "allocated_peak_gib",
            "busy_pct",
            "sm_active_pct",
            "tensor_active_pct",
            "dram_bw_pct",
            "useful_tflops",
            "estimated_mfu_pct",
            "nt_padding_pct",
            "pair_padding_pct",
            "fusion_padding_pct",
            "flop_padding_pct",
            "data_wait_seconds",
            "process_wall_seconds",
        )
        return {
            key: mean(r[key] for r in group) if all(r.get(key) is not None for r in group) else None
            for key in keys
        }

    results = []
    for mode in modes:
        group = [r for r in rows if r["mode"] == mode and r["status"] == "ok"]
        if len(group) != repeats:
            raise ValueError(f"Incomplete repetitions: {mode}")
        result = averages(group)
        seconds = mean(r["train_seconds"] for r in group) if full_epochs else result["seconds_per_step"]
        if mode == "baseline":
            baseline = seconds
        if full_epochs:
            first = mean(r["epoch1_seconds"] for r in group)
            total = first + seconds
            if mode == "baseline":
                baseline_total = total
            timing = {
                "epoch1_seconds": first,
                "epoch2_seconds": seconds,
                "epoch2_minutes": seconds / 60,
                "epoch2_saved_seconds": baseline - seconds,
                "epoch2_reduction_pct": 100 * (baseline - seconds) / baseline,
                "two_epochs_seconds": total,
                "two_epochs_saved_seconds": baseline_total - total,
                "two_epochs_speedup": baseline_total / total,
            }
        else:
            seconds = result["seconds_per_step"]
            timing = {"train_seconds_1352_est": seconds * 1352}
        results.append(
            {
                "mode": mode,
                "speedup": baseline / seconds,
                **timing,
                **result,
            }
        )
    return results


def timed_run(output, gpu, count, full_epochs):
    start = time.perf_counter()
    row = profile.run_one(output, 8, gpu, count, short=not full_epochs)
    # This also includes process startup, encoder loading and the weight audit.
    row["process_wall_seconds"] = time.perf_counter() - start
    return row


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--gb16", action="store_true", help="1.6B baseline vs packed, two full TR0 epochs")
    parser.add_argument("--gpus", help="Physical GPU indices for 1.6B, alternating baseline and packed")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--full-epochs",
        action="store_true",
        help="Run two complete TR0 epochs and compare measured epoch 2 times",
    )
    args = parser.parse_args(argv)
    prefix = "bs16_pad_" if args.gb16 else "bs650_pad_"
    if not re.fullmatch(prefix + r"[A-Za-z0-9_-]+", args.run):
        parser.error(f"Expected a {prefix} run name")
    if args.gpus is not None and not args.gb16:
        parser.error("--gpus requires --gb16")
    if args.gb16:
        args.full_epochs = True
        indices = "0,1" if args.gpus is None else args.gpus
        if not re.fullmatch(r"[0-9]+(,[0-9]+)+", indices):
            parser.error("Expected comma-separated GPU indices")
        args.indices = list(map(int, indices.split(",")))
        if len(args.indices) % 2 or len(set(args.indices)) != len(args.indices):
            parser.error("Use an even number of distinct GPU indices")
    else:
        args.indices = list(range(8))
    model = "genbio" if args.gb16 else "genbio650M"
    args.encoder = args.encoder or Path.home() / "code/model" / model / "0"
    return args


def main():
    args = parse_args()
    modes = GB16_MODES if args.gb16 else MODES
    folder = (GB16_ROOT if args.gb16 else ROOT) / args.run
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.glob("bs08*")):
        raise FileExistsError(f"Use a fresh run name: {folder}")

    import pyarrow.parquet as pq
    import torch
    import transformers
    from torch.utils.tensorboard import SummaryWriter  # noqa: F401

    plan = profile.directory_plan(args.encoder, args.encoder)
    encoder_cfg = json.loads(Path(plan["config"]).read_text())
    dims = tuple(encoder_cfg.get(k) for k in ("num_hidden_layers", "num_attention_heads", "hidden_size"))
    if args.gb16 and dims != (32, 32, 2048):
        raise ValueError(f"Expected GB.RNA-1.6B (layers, heads, hidden) = (32, 32, 2048), got {dims}")
    base = yaml.safe_load(profile.BASE.read_text())
    tr0 = profile.ROOT / base["data"]["train_datasets"][0]["path"]
    count = pq.ParquetFile(tr0).metadata.num_rows
    if count != 10814:
        raise ValueError(f"Unexpected TR0 size: {count}")
    full_ids = None
    fields = (*FIELDS, "process_wall_seconds")
    steps = utilization.WINDOWS
    if args.full_epochs:
        full_ids = set(map(str, pq.read_table(tr0, columns=["id"])["id"].to_pylist()))
        if len(full_ids) != count:
            raise ValueError("Expected unique TR0 identifiers")
        fields = (*fields, "epoch1_seconds")
        steps = [math.ceil(count / 8)] * 2
    print(f"encoder={args.encoder} full_epochs={args.full_epochs} steps={steps} batch=8 TR0={count}", flush=True)
    jobs = []
    with ExitStack() as locks:
        # Both encoder sizes share the existing physical GPU locks.
        ROOT.mkdir(parents=True, exist_ok=True)
        for slot, i in enumerate(args.indices):
            if args.dry_run:
                gpu = {"index": str(i), "source": "dry-run"}
            else:
                lock = locks.enter_context((ROOT / f"gpu_{i}.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                gpu = profile.gpu_info(str(i))
            gpu["peak"] = utilization.peak_bf16(gpu.get("device", ""))
            mode = modes[slot % len(modes)]
            jobs.append((folder / f"bs08_gpu{i}_{mode}", gpu, mode))
        if len({gpu.get("device") for _, gpu, _ in jobs}) > 1:
            raise ValueError("Mixed GPU models or memory sizes: cannot compare speed directly")
        write_json(
            folder / "environment.json",
            {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "weights": plan["files"],
                "encoder": encoder_cfg,
                "samples": count,
                "windows": steps,
                "full_epochs": args.full_epochs,
                "devices": [g for _, g, _ in jobs],
                "peak_source": "Dense BF16 estimate. Plain H200 assumes SXM. Unknown SKU left empty.",
            },
        )
        for output, gpu, mode in jobs:
            output.mkdir()
            cfg = settings(base, args.encoder, output, gpu, mode, full_epochs=args.full_epochs, gb16=args.gb16)
            (output / "training.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            print(f"GPU {gpu['index']} {mode} {output}/launcher.log")
        if args.dry_run:
            return 0

        rows = [
            {"gpu": int(gpu["index"]), "mode": mode, "replica": i // len(modes) + 1, "status": "running"}
            for i, (_, gpu, mode) in enumerate(jobs)
        ]
        write_csv(folder / "summary.csv", rows, fields)
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            pending = {
                pool.submit(timed_run, out, gpu, count, args.full_epochs): i
                for i, (out, gpu, _) in enumerate(jobs)
            }
            for future in as_completed(pending):
                i = pending[future]
                try:
                    rows[i].update(future.result())
                except Exception:  # noqa: BLE001 - retain other GPUs' results
                    rows[i]["status"] = "launcher_error"
                    traceback.print_exc()
                print(f"GPU {rows[i]['gpu']} {rows[i]['mode']} {rows[i]['status']}")
                write_csv(folder / "summary.csv", rows, fields)
    check_batches(jobs, rows, full_ids)
    write_csv(folder / "summary.csv", rows, fields)
    ok = all(r["status"] == "ok" for r in rows)
    if ok:
        results = compare(rows, full_epochs=args.full_epochs, modes=modes, repeats=len(jobs) // len(modes))
        write_csv(folder / "comparison.csv", results)
        for r in results:
            if args.full_epochs:
                print(
                    f"{r['mode']} epoch1={r['epoch1_seconds']:.1f}s epoch2={r['epoch2_seconds']:.1f}s "
                    f"epoch2_saved={r['epoch2_saved_seconds']:.1f}s ({r['epoch2_reduction_pct']:.2f}%) "
                    f"total={r['two_epochs_seconds']:.1f}s total_saved={r['two_epochs_saved_seconds']:.1f}s"
                )
            print(
                f"{r['mode']:10} {r['seconds_per_step']:.4f} s/step "
                f"{r['speedup']:.3f}x {r['memory_used_peak_gib']:.2f} GiB"
            )
    print("MATRIX_STATUS=" + ("completed" if ok else "partial_or_failed"))
    profile.publish(folder, args.run)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
