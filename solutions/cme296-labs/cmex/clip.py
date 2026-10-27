"""A toy CLIP on two-digit canvases, to show what CLIPScore can and cannot see (CME 296 lecture 7).

Two text towers: bag-of-words (mean of token embeddings, order-blind) and order-aware (concatenation -> MLP).
Captions repeat inside a batch, so the InfoNCE targets are soft: every image whose caption matches is a positive.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageTower(nn.Module):
    def __init__(self, out=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
            nn.Linear(64 * 4 * 8, 128), nn.ReLU(), nn.Linear(128, out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class TextTower(nn.Module):
    def __init__(self, kind, out=64, vocab=10, dim=64, n_txt=2):
        super().__init__()
        assert kind in ("bow", "order")
        self.kind = kind
        self.emb = nn.Embedding(vocab, dim)
        self.net = nn.Sequential(nn.Linear(dim if kind == "bow" else n_txt * dim, 128), nn.ReLU(), nn.Linear(128, out))

    def forward(self, txt):
        e = self.emb(txt)
        return F.normalize(self.net(e.mean(1) if self.kind == "bow" else e.flatten(1)), dim=-1)


class ToyCLIP(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.img, self.txt = ImageTower(), TextTower(kind)
        self.logit_scale = nn.Parameter(torch.tensor(2.66))  # log(1 / 0.07)

    def loss(self, x, txt):
        zi, zt = self.img(x), self.txt(txt)
        logits = self.logit_scale.exp() * zi @ zt.T
        same = (txt[:, None, :] == txt[None, :, :]).all(-1).float()
        target = same / same.sum(1, keepdim=True)
        return 0.5 * (-(target * logits.log_softmax(1)).sum(1).mean() - (target.T * logits.log_softmax(0)).sum(0).mean())

    @torch.no_grad()
    def score(self, x, txt):
        """CLIPScore = 100 * max(cos(image, text), 0) (Hessel et al. 2021)."""
        return 100 * (self.img(x) * self.txt(txt)).sum(-1).clamp_min(0)
