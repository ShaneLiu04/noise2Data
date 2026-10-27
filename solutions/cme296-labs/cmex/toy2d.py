"""2D building blocks shared by the distillation and preference experiments.

Teacher / reference model: rectified flow from N(0, I) to the Lab 2 checkerboard (t = 0 noise, t = 1 data),
the same setting as Lab 2 section 6 (independent coupling, 4x100 MLP, batch 512, 8000 steps).
"""

from __future__ import annotations

import copy
import math

import torch

from . import LAB2  # noqa: F401  (puts lab2 on sys.path)
from lab2 import core, metrics

HIDDEN = (100, 100, 100, 100)


def setting():
    data = core.Checkerboard()
    source = core.Gaussian.isotropic(2, 1.0)
    return data, source, core.LinearPath(source, data)


def train_teacher(seed: int, steps: int = 8000):
    torch.manual_seed(seed)
    data, source, path = setting()
    g = torch.Generator().manual_seed(seed)
    model = core.MLPField(2, HIDDEN)
    core.train(model, lambda: core.cfm_loss(model, path, 512, g), steps)
    return model.eval()


def clone(model, trainable: bool = True):
    m = copy.deepcopy(model)
    m.requires_grad_(trainable)
    return m


def euler(model, x, steps: int, grad: bool = False):
    ts = torch.linspace(0, 1, steps + 1)
    with torch.set_grad_enabled(grad):
        for i in range(steps):
            x = x + (ts[i + 1] - ts[i]) * model(x, torch.full((len(x), 1), ts[i].item()))
    return x


def quality(xs, ref, data=None):
    data = data or core.Checkerboard()
    ok = torch.isfinite(xs).all(1)
    xs = xs[ok]
    return {"sw2": metrics.sliced_w2(xs, ref), "precision": data.inside(xs).float().mean().item(),
            "finite": ok.float().mean().item()}


def reference(n: int = 4000, seed: int = 4242):
    data, _, _ = setting()
    return data.sample(n, generator=torch.Generator().manual_seed(seed))


# ----------------------------------------------------------------------------- rewards and tilted targets


def reward(x):
    """Linear reward that keeps increasing outside the data box, so it can be hacked."""
    return (x[:, 0] + x[:, 1]) / 5.0


def tilted_samples(beta: float, n: int, seed: int = 0, pool: int = 400_000):
    """Samples of p*(x) ∝ p_data(x) exp(r(x) / beta) by importance resampling of data samples.

    This is the optimum of E[r] - beta KL(p || p_data), the target that KL-regularised RLHF aims at.
    """
    data, _, _ = setting()
    g = torch.Generator().manual_seed(seed)
    z = data.sample(pool, generator=g)
    logw = reward(z) / beta
    w = torch.softmax(logw, 0)
    idx = torch.multinomial(w, n, replacement=True, generator=g)
    return z[idx]


def cell_entropy(x, data=None):
    """Normalised entropy of the occupancy of the 8 black squares (1 = uniform over all 8, 0 = one square)."""
    data = data or core.Checkerboard()
    x = x[data.inside(x)]
    if len(x) == 0:
        return 0.0
    L = 2 * data.scale / data.grid_size
    ij = torch.floor((x + data.scale) / L).clamp(0, data.grid_size - 1).long()
    cell = ij[:, 0] * data.grid_size + ij[:, 1]
    p = torch.bincount(cell, minlength=data.grid_size ** 2).float()
    p = p[p > 0] / p.sum()
    return float(-(p * p.log()).sum() / math.log(8))


def pref_metrics(xs, ref_tilted=None):
    ok = torch.isfinite(xs).all(1)
    xs = xs[ok]
    data = core.Checkerboard()
    out = {"reward": reward(xs).mean().item(), "precision": data.inside(xs).float().mean().item(),
           "entropy": cell_entropy(xs, data), "out_of_box": (xs.abs() > data.scale).any(1).float().mean().item()}
    if ref_tilted is not None:
        out["sw2_tilted"] = metrics.sliced_w2(xs, ref_tilted)
    return out
