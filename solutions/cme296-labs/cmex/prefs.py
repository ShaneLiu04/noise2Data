"""Preference / reward fine-tuning of a 2D flow model (CME 296 lecture 6 post-training).

ReFL / DRaFT: back-propagate the reward through the sampler.
Diffusion-DPO: offline preference pairs, loss on the flow-matching errors relative to a frozen reference.
Flow-GRPO: turn the ODE into a marginal-preserving SDE, then group-normalised policy gradient with PPO clipping
and a per-step Gaussian KL to the reference.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .toy2d import clone, core, euler, reward


# ----------------------------------------------------------------------------- ReFL


def refl_loss(model, source, g, n: int = 256, steps: int = 8, reg=None, reg_weight: float = 0.0):
    x = euler(model, source.sample(n, generator=g), steps, grad=True)
    loss = -reward(x).mean()
    if reg is not None and reg_weight:
        loss = loss + reg_weight * reg()
    return loss


# ----------------------------------------------------------------------------- Diffusion-DPO (flow form)


def make_pairs(ref, source, n: int, g, steps: int = 32):
    with torch.no_grad():
        a = euler(ref, source.sample(n, generator=g), steps)
        b = euler(ref, source.sample(n, generator=g), steps)
    win = (reward(a) >= reward(b))[:, None]
    return torch.where(win, a, b), torch.where(win, b, a)


def dpo_loss(model, ref, xw, xl, source, g, beta: float):
    """-log σ(-β [(e_θ(w) - e_ref(w)) - (e_θ(l) - e_ref(l))]) with shared t and noise for winner and loser.

    e(x) is the flow-matching error ||u(x_t, t) - (x - ε)||² at x_t = t x + (1 - t) ε (Wallace et al. 2023).
    """
    n = len(xw)
    t = torch.rand(n, 1, generator=g)
    e = source.sample(n, generator=g)

    def err(m, x):
        xt = t * x + (1 - t) * e
        return ((m(xt, t) - (x - e)) ** 2).sum(1)

    with torch.no_grad():
        rw, rl = err(ref, xw), err(ref, xl)
    inner = (err(model, xw) - rw) - (err(model, xl) - rl)
    return -F.logsigmoid(-beta * inner).mean()


# ----------------------------------------------------------------------------- Flow-GRPO


def sde_coeffs(model, x, t, a: float):
    """Drift and std of dx = [u + (σ²/2) score] dt + σ dW with σ_t = a sqrt(1 - t).

    On the linear path score = (t u - x) / (1 - t), so (σ²/2) score = (a²/2)(t u - x) stays bounded at t → 1.
    """
    u = model(x, t)
    return u + 0.5 * a * a * (t * u - x), a * torch.sqrt(1 - t)


def rollout(model, x0, steps: int, a: float, g):
    """SDE Euler-Maruyama on t_k = k/steps; the last step is deterministic. Returns states and means."""
    ts = torch.linspace(0, 1, steps + 1)
    xs, x = [x0], x0
    with torch.no_grad():
        for k in range(steps):
            t = torch.full((len(x), 1), ts[k].item())
            h = (ts[k + 1] - ts[k]).item()
            drift, sig = sde_coeffs(model, x, t, a)
            x = x + h * drift
            if k < steps - 1:
                x = x + sig * (h ** 0.5) * torch.randn(x.shape, generator=g)
            xs.append(x)
    return torch.stack(xs)  # (steps + 1, n, 2)


def step_logp(model, xs, steps: int, a: float):
    """log N(x_{k+1}; x_k + h drift, σ² h) for the stochastic steps, summed over dims: (steps - 1, n)."""
    ts = torch.linspace(0, 1, steps + 1)
    out, means = [], []
    for k in range(steps - 1):
        x = xs[k]
        t = torch.full((x.shape[0], 1), ts[k].item())
        h = (ts[k + 1] - ts[k]).item()
        drift, sig = sde_coeffs(model, x, t, a)
        mu = x + h * drift
        var = (sig ** 2) * h
        out.append((-((xs[k + 1] - mu) ** 2) / (2 * var) - 0.5 * torch.log(2 * torch.pi * var)).sum(1))
        means.append((mu, var))
    return torch.stack(out), means


def grpo_update(model, ref, opt, source, g, n: int = 256, steps: int = 10, a: float = 0.7,
                kl: float = 0.0, clip: float = 0.2, epochs: int = 2):
    old = clone(model, trainable=False)
    xs = rollout(old, source.sample(n, generator=g), steps, a, g)
    r = reward(xs[-1])
    adv = ((r - r.mean()) / (r.std() + 1e-6))[None]  # one group: no prompts in 2D
    with torch.no_grad():
        lp_old, _ = step_logp(old, xs, steps, a)
        _, ref_means = step_logp(ref, xs, steps, a)
    for _ in range(epochs):
        lp, means = step_logp(model, xs, steps, a)
        ratio = torch.exp(lp - lp_old)
        obj = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
        loss = -obj
        if kl:
            # KL between Gaussians with equal variance: ||μ_θ - μ_ref||² / (2 var)
            klv = torch.stack([((m - mr) ** 2).sum(1) / (2 * v.squeeze(1))
                               for (m, v), (mr, _) in zip(means, ref_means)])
            loss = loss + kl * klv.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return r.mean().item()
