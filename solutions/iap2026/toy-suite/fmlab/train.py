"""Conditional flow matching training, optionally with label dropout for CFG."""

from __future__ import annotations

import math
from typing import Callable

import torch

from .models import Field
from .paths import Schedule, cond_velocity, sample_xt

Sampler = Callable[[int, torch.Generator], tuple[torch.Tensor, torch.Tensor | None]]


def lr_at(step: int, total: int, base: float, warmup: int = 200) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def train_cfm(
    field: Field,
    sampler: Sampler,
    schedule: Schedule,
    steps: int,
    seed: int,
    batch: int = 1024,
    lr: float = 2e-3,
    eta: float = 0.0,
    t_eps: float = 1e-3,
    log_every: int = 100,
) -> list[tuple[int, float]]:
    """Regress u_theta(x, t, y) on the conditional velocity. Returns (step, loss) pairs.

    With eta > 0 the label is replaced by the null label with probability eta.
    The target velocity never depends on the label.
    """
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(field.parameters(), lr=lr)
    history: list[tuple[int, float]] = []
    running = 0.0
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, lr)
        z, y = sampler(batch, g)
        t = torch.rand(batch, generator=g) * (1 - t_eps)
        eps = torch.randn(z.shape, generator=g)
        x = sample_xt(z, eps, t, schedule)
        target = cond_velocity(z, eps, t, schedule)
        if y is not None and eta > 0:
            drop = torch.rand(batch, generator=g) < eta
            y = torch.where(drop, torch.full_like(y, field.null_label), y)
        loss = (field(x, t, y) - target).pow(2).sum(dim=1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running += loss.item()
        if (step + 1) % log_every == 0:
            history.append((step + 1, running / log_every))
            running = 0.0
    return history
