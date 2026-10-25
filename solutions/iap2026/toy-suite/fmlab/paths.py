"""Gaussian probability paths p_t(x|z) = N(alpha_t z, beta_t^2 I)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

Fn = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class Schedule:
    name: str
    alpha: Fn
    beta: Fn
    dalpha: Fn
    dbeta: Fn


LINEAR = Schedule(
    name="linear",
    alpha=lambda t: t,
    beta=lambda t: 1.0 - t,
    dalpha=lambda t: torch.ones_like(t),
    dbeta=lambda t: -torch.ones_like(t),
)

COSINE = Schedule(
    name="cosine",
    alpha=lambda t: torch.sin(0.5 * math.pi * t),
    beta=lambda t: torch.cos(0.5 * math.pi * t),
    dalpha=lambda t: 0.5 * math.pi * torch.cos(0.5 * math.pi * t),
    dbeta=lambda t: -0.5 * math.pi * torch.sin(0.5 * math.pi * t),
)

SCHEDULES = {s.name: s for s in (LINEAR, COSINE)}


def _col(v: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return v.reshape(-1, *([1] * (like.dim() - 1)))


def sample_xt(z: torch.Tensor, eps: torch.Tensor, t: torch.Tensor, s: Schedule) -> torch.Tensor:
    return _col(s.alpha(t), z) * z + _col(s.beta(t), z) * eps


def cond_velocity(z: torch.Tensor, eps: torch.Tensor, t: torch.Tensor, s: Schedule) -> torch.Tensor:
    """Time derivative of alpha_t z + beta_t eps. Never divides by beta."""
    return _col(s.dalpha(t), z) * z + _col(s.dbeta(t), z) * eps


def cond_velocity_from_x(x: torch.Tensor, z: torch.Tensor, t: torch.Tensor, s: Schedule) -> torch.Tensor:
    """(alpha' - beta' alpha / beta) z + (beta' / beta) x, the form written in the notes."""
    a, b = _col(s.alpha(t), x), _col(s.beta(t), x)
    da, db = _col(s.dalpha(t), x), _col(s.dbeta(t), x)
    return (da - db * a / b) * z + (db / b) * x


def cond_score(eps: torch.Tensor, t: torch.Tensor, s: Schedule) -> torch.Tensor:
    return -eps / _col(s.beta(t), eps)


def velocity_to_score(u: torch.Tensor, x: torch.Tensor, t: torch.Tensor, s: Schedule) -> torch.Tensor:
    """Score implied by a velocity on a Gaussian path.

    x = a z + b eps and u = a' z + b' eps are linear in (z, eps), so
    eps = (a u - a' x) / (a b' - a' b) and score = -eps / b. Linear in u, so the
    identity also maps the marginal velocity to the marginal score.
    """
    a, b = _col(s.alpha(t), x), _col(s.beta(t), x)
    da, db = _col(s.dalpha(t), x), _col(s.dbeta(t), x)
    return (a * u - da * x) / (b * (da * b - a * db))
