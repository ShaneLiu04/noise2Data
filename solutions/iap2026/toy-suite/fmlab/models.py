"""MLP vector field u_theta(x, t, y)."""

from __future__ import annotations

import math

import torch
from torch import nn


class FourierTime(nn.Module):
    def __init__(self, dim: int, max_freq: float = 64.0):
        super().__init__()
        assert dim % 2 == 0
        freqs = torch.exp(torch.linspace(0.0, math.log(max_freq), dim // 2))
        self.register_buffer("freqs", freqs)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        ang = 2 * math.pi * t[:, None] * self.freqs[None, :]
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)


class Field(nn.Module):
    """Residual MLP. With n_classes > 0, label id n_classes is the null label."""

    def __init__(
        self,
        dim: int,
        hidden: int = 256,
        depth: int = 4,
        t_dim: int = 64,
        n_classes: int = 0,
    ):
        super().__init__()
        self.time = FourierTime(t_dim)
        self.inp = nn.Linear(dim + t_dim, hidden)
        self.n_classes = n_classes
        self.label = nn.Embedding(n_classes + 1, hidden) if n_classes else None
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(depth)
        )
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    @property
    def null_label(self) -> int:
        return self.n_classes

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        h = self.inp(torch.cat([x, self.time(t)], dim=1))
        if self.label is not None:
            if y is None:
                y = torch.full((x.shape[0],), self.null_label, dtype=torch.long)
            h = h + self.label(y)
        for block in self.blocks:
            h = h + block(h)
        return self.out(h)
