"""CFG flow matching on the linear Gaussian path x_t = t z + (1 - t) eps (alpha_t = t, beta_t = 1 - t).

For this path u_t(x | z) = (z - x) / (1 - t) = z - eps, so the regression target needs no division.
"""

from __future__ import annotations

import copy
import time
from typing import Callable, Optional

import torch
import torch.nn as nn


def drop_labels(y: torch.Tensor, eta: float, null_label: int, g: Optional[torch.Generator] = None) -> torch.Tensor:
    """Replace each label by the null label with probability eta."""
    mask = torch.rand(y.shape, generator=g, device=y.device) < eta
    return torch.where(mask, torch.full_like(y, null_label), y)


def cfg_loss(model: nn.Module, z: torch.Tensor, y: torch.Tensor, eta: float, null_label: int,
             eps: float = 1e-3, g: Optional[torch.Generator] = None) -> torch.Tensor:
    """Per-element MSE of the guided CFM objective with label dropout (Lab 3, Question 2.2)."""
    b = z.shape[0]
    y = drop_labels(y, eta, null_label, g)
    t = torch.rand(b, generator=g, device=z.device) * (1 - eps)
    tt = t.view(-1, *([1] * (z.dim() - 1)))
    noise = torch.randn(z.shape, generator=g, device=z.device)
    x = tt * z + (1 - tt) * noise
    return ((model(x, t, y) - (z - noise)) ** 2).mean()


class EMA:
    """Exponential moving average of parameters; ``model`` gives a copy holding the averaged weights."""

    def __init__(self, net: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.model = copy.deepcopy(net).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, net: nn.Module):
        for pe, p in zip(self.model.parameters(), net.parameters()):
            pe.lerp_(p, 1 - self.decay)


def train(model: nn.Module, loss_fn: Callable[[], torch.Tensor], steps: int, lr: float = 5e-4,
          warmup: int = 300, ema_decay: Optional[float] = 0.999, log_every: int = 50,
          weight_decay: float = 1e-4, grad_clip: Optional[float] = 1.0,
          callback: Optional[Callable[[int, nn.Module, Optional[EMA]], None]] = None) -> dict:
    """AdamW with linear warmup then constant LR (as in the starter Trainer), optional EMA and clipping."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    ema = EMA(model, ema_decay) if ema_decay else None
    hist = {"step": [], "loss": [], "time": []}
    run, n_run, t0 = 0.0, 0, time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = lr * min(1.0, step / warmup) if warmup else lr
        loss = loss_fn()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        if ema is not None:
            ema.update(model)
        run += loss.item()
        n_run += 1
        if step % log_every == 0 or step == steps:
            hist["step"].append(step)
            hist["loss"].append(run / n_run)
            hist["time"].append(time.perf_counter() - t0)
            run, n_run = 0.0, 0
        if callback is not None:
            callback(step, model, ema)
    model.eval()
    hist["ema"] = ema
    return hist


class CFGField:
    """u~ = (1 - w) u(x | null) + w u(x | y); both branches share one batched forward pass."""

    def __init__(self, net: nn.Module, w: float, null_label: int):
        self.net, self.w, self.null = net, w, null_label

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.w == 1.0:
            return self.net(x, t, y)
        if self.w == 0.0:
            return self.net(x, t, torch.full_like(y, self.null))
        u = self.net(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, torch.full_like(y, self.null)]))
        uc, uu = u.chunk(2)
        return (1 - self.w) * uu + self.w * uc


@torch.no_grad()
def sample(field: Callable, x0: torch.Tensor, y: torch.Tensor, steps: int, t_end: float = 0.999,
           method: str = "euler") -> torch.Tensor:
    """Integrate dx/dt = field(x, t, y) from t=0 to t_end on a uniform grid (Euler or Heun)."""
    ts = torch.linspace(0, t_end, steps + 1, device=x0.device)
    x = x0
    for i in range(steps):
        t, h = ts[i], ts[i + 1] - ts[i]
        tb = t.expand(x.shape[0])
        u = field(x, tb, y)
        if method == "heun":
            xe = x + h * u
            u = 0.5 * (u + field(xe, ts[i + 1].expand(x.shape[0]), y))
        x = x + h * u
    return x


@torch.no_grad()
def sample_batched(field: Callable, shape: tuple, y: torch.Tensor, steps: int, g: torch.Generator,
                   batch: int = 500, device: str = "cpu", **kw) -> torch.Tensor:
    """Noise is drawn on the CPU from ``g`` so that results do not depend on the device."""
    out = []
    for i in range(0, len(y), batch):
        yb = y[i:i + batch].to(device)
        x0 = torch.randn((len(yb), *shape), generator=g).to(device)
        out.append(sample(field, x0, yb, steps, **kw).cpu())
    return torch.cat(out)
