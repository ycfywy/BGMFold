"""Explicit zero-based layer selection; no torch dependency."""


def resolve_attention_layers(num_layers, num_attn_layers=-1, indices=None):
    if indices is None:
        count = num_layers if num_attn_layers in (-1, None) else int(num_attn_layers)
        if not 1 <= count <= num_layers:
            raise ValueError("Invalid number of attention layers")
        return tuple(range(num_layers - count, num_layers))
    layers = tuple(indices)
    if not layers or any(type(i) is not int or not 0 <= i < num_layers for i in layers):
        raise ValueError(
            "Attention indices must be nonempty zero-based integers within encoder depth"
        )
    # GB.RNA returns requested maps in transformer traversal order.
    if tuple(sorted(set(layers))) != layers:
        raise ValueError("Attention indices must be unique and in ascending order")
    return layers
