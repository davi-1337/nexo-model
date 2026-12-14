"""An optional bounded correction to the frozen acoustic projection."""

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 512
RATE = 5e-4
BOUND = 0.25
MATCH = 0.12
PREFIX = "model.multi_modal_projector.linear."


class Bridge(nn.Module):
    """Restore a clean projection using the central frame and its two neighbors."""

    def __init__(self, base, width=WIDTH):
        super().__init__()
        self.linear = base
        self.enabled = True
        kwargs = {"device": base.weight.device, "dtype": torch.float32}
        self.stem = nn.Parameter(torch.empty(width, base.in_features, **kwargs))
        nn.init.xavier_uniform_(self.stem)
        self.time = nn.Parameter(torch.zeros(width, **kwargs))
        self.gate = nn.Parameter(torch.zeros(1, width, **kwargs))
        self.up = nn.Parameter(torch.zeros(base.out_features, width, **kwargs))
        self.record = False
        self.trace = []

    def forward(self, x):
        reference = self.linear(x)
        if self.enabled:
            signal = F.layer_norm(x.float(), (x.shape[-1],))
            hidden = F.linear(signal, self.stem.float())
            smooth = F.pad(hidden, (0, 0, 1, 1))
            motion = (smooth[:, 2:] + smooth[:, :-2]) * 0.5 - hidden
            hidden = F.silu(hidden + motion * self.time.float())
            gate = torch.sigmoid(F.linear(hidden, self.gate.float()))
            scale = reference.float().square().mean(-1, keepdim=True).sqrt()
            residual = F.linear(hidden, self.up.float())
            update = scale * gate * BOUND * torch.tanh(residual / BOUND)
            out = reference + update.to(reference.dtype)
        else:
            out = reference
        if self.record:
            self.trace.append(out)
        return out

    def start(self):
        self.trace.clear()
        self.record = True

    def discrepancy(self, valid, stride):
        """Match clean teacher and adapted student on valid encoder positions."""
        clean, student = self.trace
        self.record = False
        self.trace.clear()
        n = (valid.sum(1) + stride - 1) // stride
        mask = torch.arange(clean.shape[1], device=clean.device)[None, :] < n[:, None]
        error = (student.float() - clean.float()).square().mean(-1)
        energy = clean.float().square().mean(-1)
        return ((error * mask).sum(1) / (energy * mask).sum(1).clamp_min(1e-6)).mean()


def augment(model, switches):
    reference = model.model.multi_modal_projector.linear
    module = Bridge(reference)
    model.model.multi_modal_projector.linear = module
    switches.append(module)
    return {
        k: p
        for k, p in model.named_parameters()
        if k.startswith(PREFIX) and p.requires_grad
    }
