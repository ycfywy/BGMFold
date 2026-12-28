"""Unfrozen GB.RNA diagnostics for full epochs and short timing windows."""

import math
import subprocess
from itertools import islice
from pathlib import Path

from bgmfold.io import write_json

# NVML GPM metric IDs, not nvidia-smi's time-based utilization.memory.
GPM = {"sm_active_pct": 2, "tensor_active_pct": 5, "dram_bw_pct": 10}
WINDOWS = [20, 100]
FIELDS = (
    "tensor_active_pct",
    "dram_bw_pct",
    "nt_padding_pct",
    "pair_padding_pct",
    "fusion_padding_pct",
    "fusion_cells",
    "data_wait_seconds",
    "flop_padding_pct",
    "useful_tflops",
    "padded_tflops",
    "peak_dense_bf16_tflops",
    "estimated_mfu_pct",
)


def peak_bf16(device, override=None):
    # NVIDIA H200 published sparse BF16 rates divided by two. Never infer from VRAM.
    if override is not None:
        if not math.isfinite(override) or override <= 0:
            raise ValueError("Expected a positive dense BF16 peak in TFLOP/s")
        return override
    return {"NVIDIA H200": 989.5, "NVIDIA H200 SXM": 989.5, "NVIDIA H200 NVL": 835.5}.get(
        device.split(",")[0].strip()
    )


def coefficients(model):
    from torch import nn

    def macs(*modules):
        return sum(
            layer.weight.numel()
            for module in modules
            for layer in module.modules()
            if isinstance(layer, (nn.Linear, nn.Conv2d))
        )

    encoder = model.rnafm
    if encoder.runtime_freeze or model.fusion_mode != "cross_gated":
        raise ValueError("The utilization estimator requires unfrozen full-model training")
    return {
        "encoder_token": macs(encoder.model.encoder),
        "encoder_pair": 2 * encoder.num_layers * encoder.hidden_size,  # QK and AV
        "nucleotide": macs(model.seq_proj, model.pairedness_head),
        "fusion": macs(model.attn_proj, model.fusion),  # subset of pair MACs
        "pair": macs(
            model.attn_proj, model.fusion, model.local_smoother, model.head, model.pair_type_head
        ),
    }


def estimate(batches, seconds, macs, peak, *, dynamic=False, packed=False, radius=1):
    # 2 FLOPs/MAC, forward plus two backward products. Exclude optimizer,
    # recomputation, normalization, softmax and other elementwise work.
    def flops(encoder_length, width, fusion_cells):
        tokens = encoder_length + 2
        return 6 * (
            macs["encoder_token"] * tokens
            + macs["encoder_pair"] * tokens**2
            + macs["nucleotide"] * width
            + macs["pair"] * width**2
            - macs.get("fusion", 0) * (width**2 - fusion_cells)
        )

    if dynamic:
        from bgmfold.batch_accumulation import dynamic_groups

    real_nt = padded_nt = real_pairs = padded_pairs = fused = useful = dense = 0
    for batch in batches:
        groups = dynamic_groups(batch, radius) if dynamic else [(range(len(batch)), max(batch))]
        for indices, width in groups:
            encoder_length = max(batch[i] for i in indices)
            for i in indices:
                length = batch[i]
                cells = length**2 if packed else width**2
                real_nt += length
                padded_nt += encoder_length
                real_pairs += length**2
                padded_pairs += width**2
                fused += cells
                useful += flops(length, length, length**2)
                dense += flops(encoder_length, width, cells)
    rate = useful / seconds / 1e12
    return {
        "nt_padding_pct": 100 * (1 - real_nt / padded_nt),
        "pair_padding_pct": 100 * (1 - real_pairs / padded_pairs),
        "fusion_padding_pct": 100 * (1 - real_pairs / fused),
        "fusion_cells": fused,
        "flop_padding_pct": 100 * (1 - useful / dense),
        "useful_tflops": rate,
        "padded_tflops": dense / seconds / 1e12,
        "peak_dense_bf16_tflops": peak,
        "estimated_mfu_pct": 100 * rate / peak if peak else None,
    }


def dmon_samples(text):
    # -s p adds power and temperatures. Accept only explicitly labelled GPM columns.
    columns = {}
    samples = {}
    for line in text.splitlines():
        fields = line.lstrip("# ").lower().replace(",", " ").split()
        if not fields:
            continue
        if fields[0] == "gpu":
            columns = {}
            for i, name in enumerate(fields):
                name = name.replace("_", "").replace("%", "")
                if name.startswith("smutil"):
                    columns[i] = "sm_active_pct"
                elif "tensor" in name:
                    columns[i] = "tensor_active_pct"
                elif "dram" in name:
                    columns[i] = "dram_bw_pct"
        elif fields[0].isdigit():
            for i, key in columns.items():
                try:
                    value = float(fields[i])
                except (ValueError, IndexError):
                    continue
                if 0 <= value <= 100:
                    samples.setdefault(key, []).append(value)
    return samples


class Window:
    def __init__(self, folder, config, epoch, monitor):
        self.batches = []
        self.ids = []
        self.folder = Path(folder)
        self.config = config
        self.full_epochs = config.get("full_epochs", False)
        self.epoch = epoch
        self.monitor = monitor
        self.dmon = None
        self.log = self.folder / "gpm_dmon.log"
        if monitor:
            monitor.gpm_fields = GPM
            monitor.interval = 1.0

    def training_batches(self, loader):
        if self.full_epochs:
            return loader, len(loader)
        limit = WINDOWS[self.epoch - 1]
        return islice(loader, limit), limit

    def start(self):
        # If Python NVML could not sample during warmup, try the installed CLI.
        if self.epoch != 2 or (self.monitor and all(self.monitor.values.get(k) for k in GPM)):
            return
        if self.monitor:
            self.monitor.sm_disabled = True
        with self.log.open("w") as out:
            try:
                self.dmon = subprocess.Popen(
                    [
                        "nvidia-smi",
                        "dmon",
                        "-i",
                        str(self.config["gpu"]),
                        "-s",
                        "p",
                        "--gpm-metrics",
                        "2,5,10",
                        "--gpm-options",
                        "d",
                        "-d",
                        "1",
                        "-c",
                        "7200" if self.full_epochs else "180",
                    ],
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
            except OSError as exc:
                out.write(str(exc))

    def finish(self, model, seconds, metrics, dynamic=False, packed=False):
        if self.dmon:
            self.dmon.terminate()
            try:
                self.dmon.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.dmon.kill()
                self.dmon.wait()
        values = dict(self.monitor.values) if self.monitor else {}
        if self.dmon:
            for key, samples in dmon_samples(self.log.read_text(errors="replace")).items():
                values[key] = samples
                metrics[key] = sum(samples) / len(samples)
        macs = coefficients(model)
        radius = model.local_smoother.conv.kernel_size[0] // 2 if model.local_smoother else 0
        result = estimate(
            self.batches,
            seconds,
            macs,
            self.config["peak"],
            dynamic=dynamic,
            packed=packed,
            radius=radius,
        )
        write_json(
            self.folder / f"utilization_{self.epoch}.json",
            dict(
                phase="warmup" if self.epoch == 1 else "measurement",
                seconds=seconds,
                lengths=self.batches,
                ids=self.ids,
                dynamic_split=dynamic,
                packed_fusion=packed,
                forward_macs=macs,
                samples=values,
                missing=[k for k in GPM if k not in metrics],
                **metrics,
                **result,
            ),
        )
        return result
