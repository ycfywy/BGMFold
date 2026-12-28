"""Pack valid pairs for BGMFold and its ablations, without changing parameters."""

import torch
import torch.nn.functional as F


def multitask_forward(model, sequences, *, packed=False, pad_to_length=None):
    if not packed:
        return model(sequences, return_auxiliary=True, pad_to_length=pad_to_length)
    if model.pairedness_head is not None and model.pairedness_source != "pair_pool":
        raise ValueError("Packed pairedness requires pair pooling")

    hidden, attention, mask = model.rnafm(sequences, pad_to_length=pad_to_length)
    seq = model.seq_proj(hidden) if model.seq_proj is not None else None
    proj = model.attn_proj
    batch, width = mask.shape
    # Include both orientations AND the diagonal: they influence local smoothing.
    pairs, maps, offsets = [], [], []
    for b, sequence in enumerate(sequences):
        n = len(sequence)
        if seq is not None:
            x = seq[b, :n]
            pairs.append((0.5 * (x[:, None] + x[None, :])).flatten(0, 1))
        if proj is not None:
            maps.append(attention[b, :, :n, :n].flatten(1).T)
        row = torch.arange(n, device=mask.device)
        offsets.append(((b * width + row[:, None]) * width + row[None, :]).flatten())
    seq_pair = torch.cat(pairs) if pairs else None
    del pairs
    # The original 1x1 convolution applies one linear transform per pair.
    attn_pair = F.linear(torch.cat(maps), proj.weight[:, :, 0, 0], proj.bias) if maps else None
    if model.fusion is None:
        fused = model.single_branch_norm(seq_pair if seq_pair is not None else attn_pair)
    else:
        fused = model.fusion(seq_pair, attn_pair, seq_pair.new_ones(()))
    channels = fused.shape[-1]
    dense = fused.new_zeros((batch * width * width, channels))
    dense.index_copy_(0, torch.cat(offsets), fused)
    del fused, seq_pair, attn_pair, maps
    pair = dense.view(batch, width, width, channels)
    pair = 0.5 * (pair + pair.transpose(1, 2))
    del dense
    if model.local_smoother is not None:
        pair = model.local_smoother(pair, mask)

    logits = model.head(pair).squeeze(-1)
    outputs = {"contact_logits": 0.5 * (logits + logits.transpose(1, 2))}
    if model.pairedness_head is not None:
        valid = (mask[:, :, None] & mask[:, None, :]).to(pair.dtype)
        pooled = (pair * valid.unsqueeze(-1)).sum(2) / valid.sum(2, keepdim=True).clamp_min(1)
        outputs["pairedness_logits"] = model.pairedness_head(pooled).squeeze(-1)
    if model.pair_type_head is not None:
        types = model.pair_type_head(pair)
        outputs["pair_type_logits"] = 0.5 * (types + types.transpose(1, 2))
    return outputs, mask
