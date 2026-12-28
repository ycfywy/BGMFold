"""Exact accumulation of one original padded batch over smaller micro-batches."""

from __future__ import annotations

import torch

from bgmfold.training.packed_pairs import multitask_forward
from bgmfold.utils import build_pair_mask


def dynamic_groups(lengths, radius=1):
    """Minimize padded pair cells without exchanging samples between updates."""
    width = max(lengths)
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    if len(order) == 1 or lengths[order[0]] == width:
        return [(order, width)]

    def cost(k):
        return k * lengths[order[k - 1]] ** 2 + (len(order) - k) * width**2

    cut = min(range(1, len(order)), key=cost)
    # LayerNorm(0) can learn a bias before the depthwise convolution. Retain
    # the original padded neighbors within its radius, including at test edges.
    short_width = min(width, lengths[order[cut - 1]] + radius)
    if short_width == width:
        return [(list(range(len(order))), width)]
    return [(order[:cut], short_width), (order[cut:], width)]


def _slice(batch: dict, indices: list[int], padded_length: int) -> dict:
    out = dict(batch)
    for key in ("ids", "sequences"):
        out[key] = [batch[key][i] for i in indices]
    if "lengths" in batch:
        out["lengths"] = batch["lengths"][indices]
    for key in ("contact_map", "pair_type_map"):
        out[key] = batch[key][indices, :padded_length, :padded_length]
    for key in ("paired_tokens", "mask"):
        out[key] = batch[key][indices, :padded_length]
    return out


def _denominators(batch: dict, loss_cfg: dict, separation: int) -> dict[str, torch.Tensor]:
    mask = batch["mask"]
    pair_mask = build_pair_mask(mask, separation).float()
    pos_weight = float(loss_cfg.get("pos_weight", 200.0))
    contact_weights = torch.where(batch["contact_map"] > 0.5, pos_weight, 1.0)
    contact = (contact_weights * pair_mask).sum()
    aux = loss_cfg.get("multitask", {})
    paired_weights = torch.where(
        batch["paired_tokens"] > 0.5, float(aux.get("pairedness_pos_weight", 1.0)), 1.0
    )
    pairedness = (paired_weights * mask).sum()
    valid_type = pair_mask.bool() & (batch["pair_type_map"] >= 0)
    class_weights = torch.tensor(
        aux.get("pair_type_class_weights", [1.0] * 4),
        dtype=torch.float32,
        device=mask.device,
    )
    pair_type = (class_weights[batch["pair_type_map"].clamp_min(0)] * valid_type).sum()
    return {"contact": contact, "pairedness": pairedness, "pair_type": pair_type}


def backward_original_batch(
    model,
    batch: dict,
    loss_fn,
    loss_cfg: dict,
    separation: int,
    device: torch.device,
    splits: int = 2,
    *,
    dynamic: bool = False,
    packed: bool = False,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict, torch.Tensor]:
    """Backprop one full batch while only materializing one split at a time."""
    if splits < 1:
        raise ValueError("splits must be positive")
    if splits > 1 and (loss_cfg.get("dice_weight", 0) or loss_cfg.get("degree_weight", 0)):
        raise ValueError("Exact split accumulation currently requires dice_weight=degree_weight=0")
    if splits > 1 and (
        loss_cfg.get("normalization") == "per_sequence_class_balanced"
        or loss_cfg.get("multitask", {}).get("normalization") == "per_sequence_class_balanced"
    ):
        raise ValueError("Exact split accumulation does not support per_sequence_class_balanced")
    padded_length = batch["mask"].shape[1]
    if dynamic:
        if splits != 2 or any(
            c.get("normalization", "pair") != "pair"
            for c in (loss_cfg, loss_cfg.get("multitask", {}))
        ):
            raise ValueError("Dynamic split requires two groups and pair normalization")
        smoother = model.local_smoother
        radius = smoother.conv.kernel_size[0] // 2 if smoother is not None else 0
        groups = dynamic_groups(list(map(len, batch["sequences"])), radius)
    else:
        groups = [
            (list(range(i, len(batch["sequences"]), splits)), padded_length)
            for i in range(min(splits, len(batch["sequences"])))
        ]
    full_denoms = _denominators(batch, loss_cfg, separation)
    totals: dict[str, torch.Tensor] = {}
    aux = loss_cfg.get("multitask", {})
    weights = {
        "contact": 1.0,
        "pairedness": aux.get("pairedness_weight", 0.1),
        "pair_type": aux.get("pair_type_weight", 0.2),
    }
    for indices, width in groups:
        micro = _slice(batch, indices, width)
        for key in ("contact_map", "paired_tokens", "pair_type_map"):
            micro[key] = micro[key].to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda", dtype=amp_dtype, enabled=amp_enabled and device.type == "cuda"
        ):
            output, mask = multitask_forward(
                model, micro["sequences"], packed=packed, pad_to_length=width
            )
            local = loss_fn(output, micro, mask)
        local_denoms = _denominators(micro, loss_cfg, separation)
        # Undo each local reduction independently before normalizing by the
        # original batch. Neither RNA counts nor a simple mean suffice.
        components = {
            name: local[name]
            * (local_denoms[name].clamp_min(1.0) / full_denoms[name].clamp_min(1.0))
            for name in weights
            if name in local
        }
        total = sum(weights[name] * value for name, value in components.items())
        total.backward()
        for key, value in {**components, "total": total}.items():
            totals[key] = totals.get(key, 0.0) + value.detach()
        del output, local, components, total
    return totals, batch["mask"]
