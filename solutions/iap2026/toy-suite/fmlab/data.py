"""Toy data distributions. Every sampler takes (n, generator)."""

from __future__ import annotations

import math

import torch


def checkerboard(n: int, g: torch.Generator) -> torch.Tensor:
    x1 = torch.rand(n, generator=g) * 4 - 2
    x2 = torch.rand(n, generator=g) - torch.randint(0, 2, (n,), generator=g) * 2
    x2 = x2 + torch.floor(x1) % 2
    return torch.stack([x1, x2], dim=1)


def ring_centers(k: int, radius: float) -> torch.Tensor:
    ang = torch.arange(k) * (2 * math.pi / k)
    return radius * torch.stack([torch.cos(ang), torch.sin(ang)], dim=1)


def gauss_ring(
    n: int,
    g: torch.Generator,
    k: int = 8,
    radius: float = 2.0,
    std: float = 0.15,
    labels: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mixture of k isotropic Gaussians on a circle. Returns (x, class label)."""
    if labels is None:
        labels = torch.randint(0, k, (n,), generator=g)
    centers = ring_centers(k, radius)
    x = centers[labels] + std * torch.randn(n, 2, generator=g)
    return x, labels


def random_plane(dim: int, g: torch.Generator) -> torch.Tensor:
    """Orthonormal (dim, 2) basis for embedding 2-D data in dim dimensions."""
    q, _ = torch.linalg.qr(torch.randn(dim, 2, generator=g))
    return q


def embedded_checkerboard(
    n: int, g: torch.Generator, basis: torch.Tensor, noise: float
) -> torch.Tensor:
    x2 = checkerboard(n, g)
    return x2 @ basis.T + noise * torch.randn(n, basis.shape[0], generator=g)
