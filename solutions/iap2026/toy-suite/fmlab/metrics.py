"""Sample-based distances."""

from __future__ import annotations

import torch


def sliced_w2(a: torch.Tensor, b: torch.Tensor, n_proj: int, g: torch.Generator) -> float:
    """Sliced 2-Wasserstein between two equal-size point clouds."""
    assert a.shape == b.shape
    dirs = torch.randn(a.shape[1], n_proj, generator=g)
    dirs = dirs / dirs.norm(dim=0, keepdim=True)
    pa, _ = torch.sort(a @ dirs, dim=0)
    pb, _ = torch.sort(b @ dirs, dim=0)
    return (pa - pb).pow(2).mean().sqrt().item()
