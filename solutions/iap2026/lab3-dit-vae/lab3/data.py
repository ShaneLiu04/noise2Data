"""MNIST as one in-memory tensor.

The starter's MNISTSampler runs the PIL transform on every draw; on CPU that costs more than a small
DiT step. Here the same transform (Resize 32, ToTensor, Normalize(0.1305, 0.2891)) is applied once
and cached as ``data/mnist32_{train,test}.pt``.
"""

from __future__ import annotations

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MEAN, STD = 0.1305, 0.2891


def _build(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    from torchvision import datasets, transforms

    tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
    ds = datasets.MNIST(root=str(DATA), train=train, download=True, transform=tf)
    x = torch.stack([ds[i][0] for i in range(len(ds))])
    y = torch.as_tensor(ds.targets, dtype=torch.int64)
    return x, y


def load_mnist(train: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns images (n, 1, 32, 32) normalised like the starter, and labels (n,)."""
    cache = DATA / f"mnist32_{'train' if train else 'test'}.pt"
    if cache.exists():
        x, y = torch.load(cache)
        return x, y
    DATA.mkdir(parents=True, exist_ok=True)
    x, y = _build(train)
    torch.save((x, y), cache)
    return x, y


class TensorSampler:
    """i.i.d. uniform draws (with replacement) from a fixed tensor dataset."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, generator: torch.Generator | None = None):
        self.x, self.y, self.g = x, y, generator

    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, len(self.x), (n,), generator=self.g)
        return self.x[idx], self.y[idx]


def to_unit(x: torch.Tensor) -> torch.Tensor:
    """Undo the normalisation: model space -> [0, 1] pixel intensities (clamped)."""
    return (x * STD + MEAN).clamp(0, 1)
