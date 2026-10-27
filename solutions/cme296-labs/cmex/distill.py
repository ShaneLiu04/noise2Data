"""Few-step distillation of a 2D rectified-flow teacher (CME 296 lecture 6).

All students start from the teacher's weights except the one-step generators, which start fresh.
"""

from __future__ import annotations

import copy

import torch

from .toy2d import HIDDEN, clone, core, euler


def teacher_pairs(teacher, source, n: int, g, steps: int = 128):
    x0 = source.sample(n, generator=g)
    with torch.no_grad():
        return x0, euler(teacher, x0, steps)


class OneStep(torch.nn.Module):
    """G(x0) = x0 + net(x0, 0): a one-step generator (Luhman & Luhman 2021 style)."""

    def __init__(self):
        super().__init__()
        self.net = core.MLPField(2, HIDDEN)

    def forward(self, x0):
        return x0 + self.net(x0, torch.zeros(len(x0), 1))


def direct(pairs, steps: int, g, lr: float = 1e-3):
    """Regress the teacher's ODE endpoint from its starting noise."""
    x0, x1 = pairs
    gen = OneStep()

    def loss():
        idx = torch.randint(0, len(x0), (512,), generator=g)
        return ((gen(x0[idx]) - x1[idx]) ** 2).sum(1).mean()

    core.train(gen, loss, steps, lr=lr)
    return gen.eval()


def progressive(teacher, path, steps_per_round: int, g, n_start: int = 128, lr: float = 1e-4):
    """Salimans & Ho 2022 on Euler: a student step of size H matches two teacher steps of size H/2.

    Returns {n_steps: student} for n_steps = n_start/2, ..., 1.
    """
    out = {}
    current, n = teacher, n_start
    while n > 1:
        n //= 2
        H = 1.0 / n
        student = clone(current)
        tch = clone(current, trainable=False)

        def loss():
            z = path.data.sample(512, generator=g)
            e = path.source.sample(512, generator=g)
            t = torch.randint(0, n, (512, 1), generator=g).float() * H
            x = t * z + (1 - t) * e
            with torch.no_grad():
                x1 = x + 0.5 * H * tch(x, t)
                x2 = x1 + 0.5 * H * tch(x1, t + 0.5 * H)
            return ((student(x, t) - (x2 - x) / H) ** 2).sum(1).mean()

        core.train(student, loss, steps_per_round, lr=lr)
        out[n] = current = student.eval()
    return out


class Consistency(torch.nn.Module):
    """f(x, t) = x + (1 - t) F(x, t); f(x, 1) = x is the boundary condition at the data end."""

    def __init__(self, init):
        super().__init__()
        self.F = clone(init)

    def forward(self, x, t):
        return x + (1 - t) * self.F(x, t)


def consistency(teacher, path, steps: int, g, n_grid: int = 32, ema: float = 0.95, lr: float = 1e-4):
    """Consistency distillation (Song et al. 2023): f(x_t, t) ≈ f_ema(x_{t+Δ}, t+Δ) along teacher Euler steps."""
    f = Consistency(teacher)
    f_ema = copy.deepcopy(f).requires_grad_(False)
    opt = torch.optim.Adam(f.parameters(), lr=lr)
    for _ in range(steps):
        z = path.data.sample(512, generator=g)
        e = path.source.sample(512, generator=g)
        n = torch.randint(0, n_grid, (512, 1), generator=g).float()
        t, t2 = n / n_grid, (n + 1) / n_grid
        x = t * z + (1 - t) * e
        with torch.no_grad():
            x2 = x + (t2 - t) * teacher(x, t)
            target = f_ema(x2, t2)
        loss = ((f(x, t) - target) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pe, p in zip(f_ema.parameters(), f.parameters()):
                pe.lerp_(p, 1 - ema)
    return f.eval()


@torch.no_grad()
def consistency_sample(f, x0, steps: int, g):
    """Multistep consistency sampling: jump to data, re-noise to the next time, jump again."""
    times = [i / steps for i in range(steps)]
    x = f(x0, torch.zeros(len(x0), 1))
    for t in times[1:]:
        e = torch.randn(x.shape, generator=g)
        x = f(t * x + (1 - t) * e, torch.full((len(x), 1), t))
    return x


def reflow(pairs, steps: int, g):
    """Rectified flow on the teacher's (noise, endpoint) pairs (Liu et al. 2023); InstaFlow's first stage."""
    x0, x1 = pairs
    model = core.MLPField(2, HIDDEN)

    def loss():
        idx = torch.randint(0, len(x0), (512,), generator=g)
        a, b = x0[idx], x1[idx]
        t = torch.rand(512, 1, generator=g)
        return ((model((1 - t) * a + t * b, t) - (b - a)) ** 2).sum(1).mean()

    core.train(model, loss, steps)
    return model.eval()
