"""Sample-based distances used to judge whether a sampler reached its target."""

from __future__ import annotations

import torch


def mmd_rbf(a: torch.Tensor, b: torch.Tensor, bandwidths=(0.5, 1.0, 2.0, 4.0)) -> float:
    """Unbiased squared MMD with a sum of RBF kernels. 0 in expectation iff a, b share a law."""
    xx, yy, xy = torch.cdist(a, a) ** 2, torch.cdist(b, b) ** 2, torch.cdist(a, b) ** 2
    n, m = len(a), len(b)
    total = 0.0
    for bw in bandwidths:
        kxx, kyy, kxy = (torch.exp(-d / (2 * bw**2)) for d in (xx, yy, xy))
        total += (kxx.sum() - kxx.diagonal().sum()) / (n * (n - 1))
        total += (kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
        total -= 2 * kxy.mean()
    return float(total)


def mode_occupancy(x: torch.Tensor, means: torch.Tensor) -> torch.Tensor:
    """Fraction of samples whose nearest mean is mode k."""
    k = torch.cdist(x, means).argmin(dim=1)
    return torch.bincount(k, minlength=len(means)).float() / len(x)


def occupancy_tv(x: torch.Tensor, means: torch.Tensor, probs: torch.Tensor) -> float:
    return float(0.5 * (mode_occupancy(x, means) - probs).abs().sum())


def sliced_w2(a: torch.Tensor, b: torch.Tensor, n_proj: int = 256, seed: int = 0) -> float:
    g = torch.Generator().manual_seed(seed)
    theta = torch.randn(a.shape[1], n_proj, generator=g)
    theta = theta / theta.norm(dim=0, keepdim=True)
    pa, _ = (a @ theta).sort(dim=0)
    pb, _ = (b @ theta).sort(dim=0)
    return float((pa - pb).pow(2).mean().sqrt())
