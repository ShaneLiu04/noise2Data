"""LoRA (Hu et al. 2021): W x + (alpha / r) B A x with B = 0 at init, so the wrapped model starts identical."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float | None = None):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.r, self.scale = r, (alpha or r) / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def add_lora(model: nn.Module, r: int, names=("qkv", "out", "net.0", "net.2")) -> list[nn.Parameter]:
    """Freeze ``model`` and wrap every nn.Linear whose dotted name ends with one of ``names``."""
    model.requires_grad_(False)
    targets = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.endswith(names)]
    params = []
    for name in targets:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        wrapped = LoRALinear(getattr(parent, attr), r)
        setattr(parent, attr, wrapped)
        params += [wrapped.A, wrapped.B]
    return params
