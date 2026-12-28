"""Single-direction controls for the original bidirectional fusion module."""

import torch
from torch import nn

from bgmfold.models.discriminative_contact_map_model import (
    CrossGatedPairFusion,
    build_discriminative_contact_map_model as build_base_model,
)


class OneWayPairFusion(nn.Module):
    """Reuse the initialized Full weights, omitting only the disabled path."""

    def __init__(self, full: CrossGatedPairFusion, direction: str):
        super().__init__()
        if direction not in ("attn_to_seq", "seq_to_attn"):
            raise ValueError(f"Unsupported gate direction: {direction}")
        self.seq_norm = full.seq_norm
        self.attn_norm = full.attn_norm
        self.attn_to_seq = full.attn_to_seq if direction == "attn_to_seq" else None
        self.seq_to_attn_gate = full.seq_to_attn_gate if direction == "seq_to_attn" else None
        self.fuse = full.fuse

    def forward(self, seq_pair, attn_pair, pair_mask):
        seq = self.seq_norm(seq_pair)
        attn = self.attn_norm(attn_pair)
        if self.attn_to_seq is not None:
            scale, shift, gate = self.attn_to_seq(attn).chunk(3, dim=-1)
            seq = torch.sigmoid(gate) * (seq * (1.0 + torch.tanh(scale)) + shift)
        else:
            attn = torch.sigmoid(self.seq_to_attn_gate(seq)) * attn
        return self.fuse(torch.cat([seq, attn, seq * attn], dim=-1)) * pair_mask


def build_discriminative_contact_map_model(cfg):
    model = build_base_model(cfg)
    if "gate_direction" in cfg:
        if not isinstance(model.fusion, CrossGatedPairFusion):
            raise ValueError("gate_direction requires cross_gated fusion")
        model.fusion = OneWayPairFusion(model.fusion, cfg["gate_direction"])
    return model
