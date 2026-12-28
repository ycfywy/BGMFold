"""Profile fixed-size GB.RNA-650M full-model training on bpRNA-TR0, one process at a time."""

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import yaml

from bgmfold.gbrna_weight_directory import directory_plan
from bgmfold.gpu_telemetry import EpochGpuTelemetry
from bgmfold.io import archive_run_records, write_csv, write_json
from bgmfold.training import utilization
from bgmfold.training.run import ROOT, configure

BASE = ROOT / "configs/train_bprna_cptm.yaml"
BATCHES = range(16, 3, -1)
FIELDS = (
    "batch",
    "status",
    "epoch",
    "train_seconds",
    "samples_per_second",
    "nt_per_second",
    "memory_used_peak_gib",
    "busy_pct",
    "sm_active_pct",
    "allocated_peak_gib",
    "reserved_peak_gib",
    "total_gib",
    "samples",
    "steps",
    "seconds_per_step",
    "loss",
)


def smi(gpu, query):
    return subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--format=csv,noheader,nounits", query],
        text=True,
        timeout=10,
    ).strip()


class SmiTelemetry(EpochGpuTelemetry):
    """Keep reporting busy and memory on containers without Python NVML bindings."""

    def _sample(self):
        while not self.stop.is_set():
            try:
                line = smi(self.device_uuid, "--query-gpu=utilization.gpu,memory.used")
                busy, mib = map(float, line.split(","))
                self.values.setdefault("busy_pct", []).append(busy)
                self.values.setdefault("memory_used_peak_gib", []).append(mib / 1024)
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                self._warn_once("nvidia-smi", exc)
            self.stop.wait(self.interval)


def gpu_info(index):
    uuid = smi(index, "--query-gpu=uuid")
    if not uuid.startswith("GPU-") or "\n" in uuid:
        raise RuntimeError(f"Expected one physical GPU, found {uuid!r}")
    busy = smi(uuid, "--query-compute-apps=pid")
    if busy:
        raise RuntimeError(f"GPU {index} already in use: {busy}")
    info = smi(uuid, "--query-gpu=name,memory.total,driver_version")
    source = "NVML"
    try:
        import pynvml as nv

        nv.nvmlInit()
        try:
            handle = nv.nvmlDeviceGetHandleByUUID(uuid)
            nv.nvmlDeviceGetUtilizationRates(handle)
            nv.nvmlDeviceGetMemoryInfo(handle)
        finally:
            nv.nvmlShutdown()
    except Exception as exc:  # noqa: BLE001 - optional NVML bindings vary by driver
        print(f"NVML unavailable ({exc}); using nvidia-smi")
        source = "nvidia-smi"
        list(map(float, smi(uuid, "--query-gpu=utilization.gpu,memory.used").split(",")))
    return {"index": index, "uuid": uuid, "device": info, "source": source}


def recipe(base, encoder, output, batch, gpu, *, no_cudnn_sdp=False):
    cfg = configure(base, "full", encoder, output, ROOT / "data")
    cfg["experiment"]["name"] = output.name
    cfg["data"].update(
        batch_mode="random_fixed", batch_size=batch, val_datasets=[], test_datasets=[]
    )
    # The throughput baseline profiles dense fusion without evaluation.
    cfg["eval"].update(save_periodic_results=False, save_best_per_rna=False)
    # Both epochs include backward and optimizer state for the encoder.
    cfg["train"].update(
        num_epochs=2,
        pack_valid_pairs=False,
        encoder_freeze_epochs=0,
        disable_cudnn_sdp=no_cudnn_sdp,
        test_every_n_epochs=0,
        test_best_at_end=False,
        save_last_checkpoint=False,
        save_optimizer_state=False,
        weights_snapshot_every_n_epochs=0,
        log_every_n_steps=50,
    )
    cfg["logging"].update(
        profile_batch=True,
        profile_uuid=gpu.get("uuid"),
        encoder_param_range=[500_000_000, 800_000_000],
    )
    if gpu["source"] == "nvidia-smi":
        cfg["logging"]["smi_uuid"] = gpu["uuid"]
    return cfg


def summarize(folder, batch, code, count, *, short=False):
    expected = [batch * n for n in utilization.WINDOWS] if short else [count, count]
    metrics = folder / "tensorboard/epoch_metrics.jsonl"
    epochs = (
        [json.loads(line) for line in metrics.read_text().splitlines()] if metrics.exists() else []
    )
    log = (folder / "launcher.log").read_text(errors="replace")
    if code and "mha_graph.execute(" in log:
        status = "cudnn_mha_error"
    elif code:
        status = (
            "oom"
            if re.search(
                r"CUDA out of memory|CUDA error: out of memory|torch.cuda.OutOfMemoryError",
                log,
                re.IGNORECASE,
            )
            else "failed"
        )
    elif (
        len(epochs) != 2
        or any(
            e["epoch"] != i
            or e.get("samples") != expected[i - 1]
            or e.get("steps") != (expected[i - 1] + batch - 1) // batch
            or (short and not e.get("useful_tflops"))
            for i, e in enumerate(epochs, 1)
        )
        or "[GB.RNA shard check] PASS" not in log
    ):
        status = "incomplete"
    elif any(e.get(k) is None for e in epochs for k in ("busy_pct", "memory_used_peak_gib")):
        status = "missing_gpu_metrics"
    else:
        status = "ok"
    row = {"batch": batch, "status": status}
    if len(epochs) == 2 and epochs[-1]["epoch"] == 2:
        row.update({k: epochs[-1].get(k) for k in FIELDS[2:]})
        if short or "useful_tflops" in epochs[-1]:
            row.update({k: epochs[-1].get(k) for k in utilization.FIELDS})
    write_json(folder / "status.json", {"status": status, "exit_code": code, "epochs": len(epochs)})
    return row


def run_one(output, batch, gpu, count, *, short=False):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu["uuid"],
        HF_HUB_OFFLINE="1",
        BGMFOLD_VERIFY_GBRNA_WEIGHTS="1",
        BGMFOLD_RNABERT_INIT_GUARD="1",
        PYTHONUNBUFFERED="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
    )
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(key, None)
    cmd = [
        sys.executable,
        "-m",
        "bgmfold.training.engine",
        "--config",
        str(output / "training.yaml"),
        "--resume-run-dir",
        str(output),
    ]
    print(f"[bs{batch}] starting on GPU {gpu['index']} log={output}/launcher.log")
    with (output / "launcher.log").open("w") as log:
        result = subprocess.run(
            cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    row = summarize(output, batch, result.returncode, count, short=short)
    print(json.dumps(row))
    if row["status"] != "ok":
        print("\n".join((output / "launcher.log").read_text(errors="replace").splitlines()[-8:]))
    return row


def publish(folder, run, mount=Path("/primus_oss")):
    # No OSS writes on the training path. Preserve a local ZIP if publishing stalls.
    package = folder / f"{run}.zip"
    archive_run_records(
        package,
        {
            p.name: p
            for p in folder.iterdir()
            if p.name != package.name and p.name != "launcher.pid"
        },
    )
    with ZipFile(package) as z:
        if z.testzip() is not None:
            raise OSError(f"Corrupt local archive: {package}")
    print(f"LOCAL_ZIP={package}")
    out = mount / "output" / run
    out.mkdir(parents=True, exist_ok=True)
    for src in (package, folder / "summary.csv", *folder.glob("comparison.csv")):
        tmp = out / (src.name + ".partial")
        shutil.copyfile(src, tmp)
        tmp.replace(out / src.name)
    print(f"OUTPUT={out}")
    for tb in folder.glob("bs*/tensorboard"):
        shutil.copytree(tb, mount / "summary" / run / tb.parent.name, copy_function=shutil.copyfile)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--encoder", type=Path, default=Path.home() / "code/model/genbio650M/0")
    parser.add_argument("--gpu", type=int, default=0, help="Physical nvidia-smi index")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--batch", type=int, choices=BATCHES, help="Profile only this batch size"
    )
    selection.add_argument(
        "--start-batch",
        type=int,
        choices=BATCHES,
        default=16,
        help="Start at this batch size and descend to 4 in a fresh run",
    )
    parser.add_argument(
        "--no-cudnn-sdp", action="store_true", help="Exclude cuDNN SDPA for all sizes in this run"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--utilization",
        action="store_true",
        help="Batch 8: warm up 20 batches then measure 100; disable cuDNN SDPA",
    )
    parser.add_argument("--peak-bf16-tflops", type=float, help="Dense BF16 peak for this SKU")
    args = parser.parse_args(argv)
    if args.utilization:
        if args.batch != 8:
            parser.error("--utilization requires --batch 8")
        args.no_cudnn_sdp = True
    elif args.peak_bf16_tflops is not None:
        parser.error("--peak-bf16-tflops requires --utilization")
    if not re.fullmatch(r"bs650_[A-Za-z0-9_-]+", args.run) or args.gpu < 0:
        parser.error("Use a bs650_ run name and nonnegative GPU index")
    args.batches = (
        [args.batch] if args.batch is not None else [b for b in BATCHES if b <= args.start_batch]
    )
    return args


def main():
    args = parse_args()
    batches = args.batches
    root = Path("/tmp/bgmfold_bs650")
    folder = root / args.run
    folder.mkdir(parents=True, exist_ok=True)
    index = str(args.gpu)
    lock = (root / f"gpu_{index}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if any(folder.glob("bs*")):
        raise FileExistsError(f"Use a fresh run name: {folder}")
    import pyarrow.parquet as pq
    import torch
    import transformers
    from torch.utils.tensorboard import SummaryWriter  # noqa: F401

    plan = directory_plan(args.encoder, args.encoder)
    model_cfg = json.loads(Path(plan["config"]).read_text())
    base = yaml.safe_load(BASE.read_text())
    tr0 = ROOT / base["data"]["train_datasets"][0]["path"]
    count = pq.ParquetFile(tr0).metadata.num_rows
    if count != 10814:
        raise ValueError(f"Unexpected TR0 size: {count}")
    gpu = {"index": index, "source": "dry-run"} if args.dry_run else gpu_info(index)
    if args.utilization:
        gpu["peak"] = utilization.peak_bf16(gpu.get("device", ""), args.peak_bf16_tflops)
        gpu["peak_source"] = (
            "manual"
            if args.peak_bf16_tflops is not None
            else "H200 dense estimate (plain H200 assumes SXM)"
            if gpu["peak"]
            else "unknown"
        )
        print(f"Short profile: warmup + measurement steps={utilization.WINDOWS}. No full epochs.")
    meta = {
        "gpu": gpu,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "weights": plan["files"],
        "encoder": model_cfg,
        "samples": count,
        "batches": batches,
        "disable_cudnn_sdp": args.no_cudnn_sdp,
    }
    print(
        f"{gpu} weights={plan['files']} TR0={count} batches={batches} "
        f"disable_cudnn_sdp={args.no_cudnn_sdp}"
    )
    write_json(folder / "environment.json", meta)
    for batch in batches:
        output = folder / f"bs{batch:02d}"
        output.mkdir()
        cfg = recipe(base, args.encoder, output, batch, gpu, no_cudnn_sdp=args.no_cudnn_sdp)
        if args.utilization:
            cfg["logging"]["utilization"] = {"gpu": index, "peak": gpu["peak"]}
            cfg["train"]["log_every_n_steps"] = 10
        (output / "training.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    if args.dry_run:
        return 0
    rows = []
    for batch in batches:
        row = run_one(folder / f"bs{batch:02d}", batch, gpu, count, short=args.utilization)
        rows.append(row)
        write_csv(
            folder / "summary.csv", rows, FIELDS + (utilization.FIELDS if args.utilization else ())
        )
        if row["status"] not in ("ok", "oom"):
            break
    ok = [r for r in rows if r["status"] == "ok"]
    if ok and args.batch is not None:
        row = ok[0]
        phase = "measured window" if args.utilization else "epoch 2"
        print(
            f"Batch {args.batch} {phase}: GPU peak {row['memory_used_peak_gib']:.2f} GiB, "
            f"PyTorch peak {row['allocated_peak_gib']:.2f} GiB, "
            f"{row['train_seconds']:.1f} s ({row['train_seconds'] / 60:.2f} min), "
            f"GPU busy {row['busy_pct']:.1f}%"
        )
    elif ok:
        best = max(ok, key=lambda r: r["samples_per_second"])
        print(
            f"Fastest complete epoch 2: batch={best['batch']} train_seconds={best['train_seconds']:.2f}"
        )
    success = (
        len(rows) == len(batches) and bool(ok) and all(r["status"] in ("ok", "oom") for r in rows)
    )
    print("SWEEP_STATUS=" + ("completed" if success else "failed"))
    publish(folder, args.run)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
