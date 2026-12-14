"""Two-pass policies for Nanbeige, with one physical copy of the frozen backbone."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import editor_core as spec

MODES = ("late", "tied", "split", "drop")
P = 0.15


def config(mode):
    if mode not in MODES:
        raise ValueError(mode)
    return {
        **spec.DENSE_CONFIG,
        "passes": 2,
        "policy": mode,
        "drop_probability": P if mode == "drop" else 0.0,
    }


class PassLinear(nn.Module):
    """Select matrix offsets by executed pass, never by sequence position."""

    def __init__(self, linear, mode):
        super().__init__()
        self.linear = linear
        self.mode = mode
        self.delta = nn.Parameter(torch.zeros_like(linear.weight, dtype=torch.float32))
        if mode == "split":
            self.early = nn.Parameter(torch.zeros_like(self.delta))
        self.index = None
        self.multiplier = None

    def forward(self, x):
        base = self.linear(x)
        if self.index not in (0, 1):
            raise ValueError("Projection outside loop")
        if self.index == 0 and self.mode == "late":
            return base
        offset = self.early if self.mode == "split" and self.index == 0 else self.delta
        update = F.linear(x, offset.to(x.dtype))
        if self.multiplier is not None:
            update = update * self.multiplier.to(x.dtype)
        return base + update


def wrapped(layer, blocks, state, physical, rematerialize):
    """Keep pass and masks local to each call, including backward recomputation."""
    original = layer.forward

    def invoke(*args, **kwargs):
        position = state["position"]
        index, which = divmod(position, state["width"])
        if which != physical or index > 1:
            raise RuntimeError("Unexpected layer execution order")
        state["position"] += 1
        multiplier = state["masks"][index]

        def compute(*a, **kw):
            for b in blocks:
                b.index = index
                b.multiplier = multiplier
            return original(*a, **kw)

        enabled = torch.is_grad_enabled() and layer.training
        if enabled and rematerialize and (index == 1 or blocks):
            return checkpoint(compute, *args, use_reentrant=False, **kwargs)
        return compute(*args, **kwargs)

    return invoke


def attach(model, mode, layers=spec.LAYERS, checkpointing=True):
    """In tied, drop and split cases, backpropagate through *both* recurrences."""
    cfg = config(mode)
    model.requires_grad_(False)
    physical = model.model.layers
    if len(physical) < layers or model.config.num_loops != 2:
        raise ValueError("Expected two complete recurrences")
    state = {"width": len(physical), "position": 0, "masks": (None, None)}

    def begin(module, args, kwargs):
        state.update(position=0, masks=(None, None))
        if module.training and mode == "drop":
            ids = args[0] if args else kwargs["input_ids"]
            mask = torch.rand((2, len(ids), 1, 1), device=ids.device) >= P
            # A given example shares a mask across K and V in all updated
            # layers in a pass. All backbone layers always run.
            state["masks"] = (mask.float() / (1 - P)).unbind(0)

    def check(module, args, output):
        if state["position"] != 2 * state["width"]:
            raise RuntimeError("Missing pass")

    model.model.register_forward_pre_hook(begin, with_kwargs=True)
    model.model.register_forward_hook(check)
    for i, layer in enumerate(physical):
        blocks = []
        if i >= len(physical) - layers:
            for key in cfg["keys"]:
                name = key.split(".")[-1]
                block = PassLinear(getattr(layer.self_attn, name), mode)
                setattr(layer.self_attn, name, block)
                blocks.append(block)
        layer.forward = wrapped(
            layer, blocks, state, i, checkpointing and mode != "late"
        )
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if len(params) != len(cfg["keys"]) * layers * (2 if mode == "split" else 1):
        raise ValueError("Wrong recurrent parameter count")
    return params
