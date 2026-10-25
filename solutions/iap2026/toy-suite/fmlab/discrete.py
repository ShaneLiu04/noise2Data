"""Masked discrete flow matching on short token sequences.

Data: x_{i+1} = x_i + d_i (mod V) with d_i in {0, 1}. Any other adjacent step is
invalid, so the invalid-pair rate measures how much sequence structure a sampler
loses. Path: each token is revealed with probability alpha_t = t, else MASK.
"""

from __future__ import annotations

import torch
from torch import nn

from .models import FourierTime


def sample_chain(n: int, length: int, vocab: int, g: torch.Generator) -> torch.Tensor:
    start = torch.randint(0, vocab, (n, 1), generator=g)
    steps = torch.randint(0, 2, (n, length - 1), generator=g)
    return torch.cumsum(torch.cat([start, steps], dim=1), dim=1) % vocab


def invalid_pair_rate(x: torch.Tensor, vocab: int) -> float:
    d = (x[:, 1:] - x[:, :-1]) % vocab
    return ((d != 0) & (d != 1)).float().mean().item()


def valid_sequence_rate(x: torch.Tensor, vocab: int) -> float:
    d = (x[:, 1:] - x[:, :-1]) % vocab
    return ((d == 0) | (d == 1)).all(dim=1).float().mean().item()


def unigram_tv(x: torch.Tensor, vocab: int) -> float:
    freq = torch.bincount(x.flatten(), minlength=vocab).float()
    freq = freq / freq.sum()
    return 0.5 * (freq - 1.0 / vocab).abs().sum().item()


def reveal_probability(t: float, h: float) -> float:
    """P(masked at t is revealed by t+h) = (alpha_{t+h} - alpha_t) / (1 - alpha_t) for alpha = t."""
    return min(1.0, h / (1.0 - t))


class Posterior(nn.Module):
    """p_theta(z_i | x_t) for every position i."""

    def __init__(self, length: int, vocab: int, hidden: int = 512, t_dim: int = 32):
        super().__init__()
        self.length, self.vocab = length, vocab
        self.mask_id = vocab
        self.time = FourierTime(t_dim, max_freq=16.0)
        self.net = nn.Sequential(
            nn.Linear(length * (vocab + 1) + t_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, length * vocab),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        onehot = nn.functional.one_hot(x, self.vocab + 1).float().flatten(1)
        logits = self.net(torch.cat([onehot, self.time(t)], dim=1))
        return logits.view(-1, self.length, self.vocab)


def corrupt(z: torch.Tensor, t: torch.Tensor, mask_id: int, g: torch.Generator) -> torch.Tensor:
    keep = torch.rand(z.shape, generator=g) < t[:, None]
    return torch.where(keep, z, torch.full_like(z, mask_id))


def train_posterior(
    model: Posterior, steps: int, seed: int, batch: int = 512, lr: float = 1e-3
) -> list[tuple[int, float]]:
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history, running = [], 0.0
    for step in range(steps):
        z = sample_chain(batch, model.length, model.vocab, g)
        t = torch.rand(batch, generator=g)
        x = corrupt(z, t, model.mask_id, g)
        masked = x == model.mask_id
        logits = model(x, t)
        ce = nn.functional.cross_entropy(logits.transpose(1, 2), z, reduction="none")
        loss = (ce * masked).sum() / masked.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running += loss.item()
        if (step + 1) % 100 == 0:
            history.append((step + 1, running / 100))
            running = 0.0
    return history


@torch.no_grad()
def sample_masked(model: Posterior, n: int, n_steps: int, g: torch.Generator) -> torch.Tensor:
    """Start fully masked; each step reveals masked tokens with the exact path probability."""
    x = torch.full((n, model.length), model.mask_id, dtype=torch.long)
    h = 1.0 / n_steps
    for i in range(n_steps):
        t = i * h
        masked = x == model.mask_id
        if not masked.any():
            break
        reveal = masked & (torch.rand(x.shape, generator=g) < reveal_probability(t, h))
        probs = model(x, torch.full((n,), t)).softmax(dim=-1)
        draw = torch.multinomial(probs.view(-1, model.vocab), 1, generator=g).view(n, model.length)
        x = torch.where(reveal, draw, x)
    return x
