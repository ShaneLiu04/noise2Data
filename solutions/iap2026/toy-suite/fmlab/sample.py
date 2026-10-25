"""ODE / SDE samplers on t in [0, 1], with optional classifier-free guidance."""

from __future__ import annotations

from typing import Callable

import torch

from .paths import Schedule, velocity_to_score

VelocityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

SDE_VARIANTS = ("correct", "no_correction", "no_half", "h_noise")


def guided(field, y: torch.Tensor | None, w: float = 1.0) -> VelocityFn:
    """u = (1 - w) u(x | null) + w u(x | y). w=1 is a single conditional pass."""
    if y is None:
        return lambda x, t: field(x, t)
    if w == 1.0:
        return lambda x, t: field(x, t, y)
    null = torch.full_like(y, field.null_label)

    def u(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        both = field(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null]))
        u_y, u_null = both.chunk(2)
        return (1 - w) * u_null + w * u_y

    return u


@torch.no_grad()
def euler(u: VelocityFn, x0: torch.Tensor, n_steps: int) -> torch.Tensor:
    x, h = x0.clone(), 1.0 / n_steps
    for i in range(n_steps):
        t = torch.full((x.shape[0],), i * h)
        x = x + h * u(x, t)
    return x


@torch.no_grad()
def heun(u: VelocityFn, x0: torch.Tensor, n_steps: int) -> torch.Tensor:
    x, h = x0.clone(), 1.0 / n_steps
    for i in range(n_steps):
        t = torch.full((x.shape[0],), i * h)
        k1 = u(x, t)
        k2 = u(x + h * k1, t + h)
        x = x + 0.5 * h * (k1 + k2)
    return x


@torch.no_grad()
def euler_maruyama(
    u: VelocityFn,
    x0: torch.Tensor,
    n_steps: int,
    schedule: Schedule,
    sigma: float,
    g: torch.Generator,
    variant: str = "correct",
) -> torch.Tensor:
    """dX = [u + sigma_t^2 / 2 * score] dt + sigma_t dW with sigma_t = sigma * beta_t.

    Tying sigma_t to beta_t keeps the score correction bounded as t -> 1.
    The non-default variants are the bugs we measure: dropping the correction,
    dropping the 1/2, and scaling the noise by h instead of sqrt(h).
    """
    assert variant in SDE_VARIANTS
    x, h = x0.clone(), 1.0 / n_steps
    for i in range(n_steps):
        t = torch.full((x.shape[0],), i * h)
        v = u(x, t)
        sig = sigma * schedule.beta(t)[:, None]
        score = velocity_to_score(v, x, t, schedule)
        if variant == "no_correction":
            drift = v
        elif variant == "no_half":
            drift = v + sig**2 * score
        else:
            drift = v + 0.5 * sig**2 * score
        noise_scale = h if variant == "h_noise" else h**0.5
        x = x + h * drift + sig * noise_scale * torch.randn(x.shape, generator=g)
    return x
