"""Sample-quality metrics for conditional MNIST generation.

A small CNN classifier (trained once on the MNIST train split) provides
  * acc      : fraction of samples generated for class y that the classifier labels y (guidance fidelity);
  * conf     : mean max softmax probability;
  * fd       : Frechet distance between Gaussian fits of 128-d penultimate features of the samples and
               of the training set ("MNIST-FID"; Heusel et al. 2017 use Inception features instead);
  * div      : mean within-class pairwise feature distance, divided by the same quantity on real test data;
  * nn_ratio : median pixel-space distance to the nearest training image, divided by the same median
               for held-out test images (< 1 signals copying of training data).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128), nn.ReLU(),
        )
        self.head = nn.Linear(128, 10)

    def forward(self, x, return_features: bool = False):
        h = self.body(x)
        return (self.head(h), h) if return_features else self.head(h)


def train_classifier(x: torch.Tensor, y: torch.Tensor, device: str, epochs: int = 8, seed: int = 0) -> Classifier:
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    net = Classifier().to(device)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    n = len(x)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * ((n + 255) // 256))
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            xb = x[idx].to(device)
            # light shift augmentation so the classifier does not key on exact pixel positions
            dx, dy = torch.randint(-2, 3, (2,), generator=g).tolist()
            xb = torch.roll(xb, shifts=(dx, dy), dims=(2, 3))
            loss = F.cross_entropy(net(xb), y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


def load_or_train_classifier(path: Path, x, y, device) -> Classifier:
    net = Classifier().to(device)
    if path.exists():
        net.load_state_dict(torch.load(path, map_location=device))
        return net.eval()
    net = train_classifier(x, y, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)
    return net


@torch.no_grad()
def features(net: Classifier, x: torch.Tensor, device: str, bs: int = 2000):
    logits, feats = [], []
    for i in range(0, len(x), bs):
        lo, h = net(x[i:i + bs].to(device), return_features=True)
        logits.append(lo.float().cpu())
        feats.append(h.float().cpu())
    return torch.cat(logits), torch.cat(feats)


def gaussian_stats(f: torch.Tensor):
    f = f.double().numpy()
    return f.mean(0), np.cov(f, rowvar=False)


def frechet(mu1, s1, mu2, s2) -> float:
    """||mu1-mu2||^2 + tr(S1 + S2 - 2 (S1^1/2 S2 S1^1/2)^1/2); the trace term via symmetric eigenvalues."""
    w, v = linalg.eigh(s1)
    r1 = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    ev = linalg.eigvalsh(r1 @ s2 @ r1)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(np.clip(ev, 0, None)).sum())


def _within_class_dist(f: torch.Tensor, y: torch.Tensor, max_per_class: int = 300) -> float:
    vals = []
    for c in range(10):
        fc = f[y == c][:max_per_class]
        if len(fc) < 2:
            continue
        d = torch.cdist(fc, fc)
        n = len(fc)
        vals.append((d.sum() / (n * (n - 1))).item())
    return float(np.mean(vals))


class Evaluator:
    """Caches classifier, reference statistics and training-set tensors; ``__call__`` scores samples."""

    def __init__(self, x_train, y_train, x_test, y_test, ckpt: Path, device: str):
        self.device = device
        self.net = load_or_train_classifier(ckpt, x_train, y_train, device)
        lo_te, f_te = features(self.net, x_test, device)
        self.test_acc = float((lo_te.argmax(1) == y_test).float().mean())
        _, f_tr = features(self.net, x_train, device)
        self.mu_tr, self.s_tr = gaussian_stats(f_tr)
        self.div_ref = _within_class_dist(f_te, y_test)
        self.x_train_flat = x_train.flatten(1).to(device)
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(x_test), generator=g)[:5000]
        self.fd_floor = frechet(*gaussian_stats(f_te[idx]), self.mu_tr, self.s_tr)
        self.nn_ref = self._nn_median(x_test[idx[:1000]])

    @torch.no_grad()
    def _nn_median(self, x: torch.Tensor) -> float:
        q = x.flatten(1).to(self.device)
        d = []
        for i in range(0, len(q), 250):
            d.append(torch.cdist(q[i:i + 250], self.x_train_flat).min(1).values.cpu())
        return float(torch.cat(d).median())

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> dict:
        x = x.float().cpu()
        lo, f = features(self.net, x, self.device)
        p = lo.softmax(1)
        cond = y < 10
        out = {
            "fd": frechet(*gaussian_stats(f), self.mu_tr, self.s_tr),
            "conf": float(p.max(1).values.mean()),
        }
        if cond.any():
            out["acc"] = float((lo[cond].argmax(1) == y[cond]).float().mean())
            out["div"] = _within_class_dist(f[cond], y[cond]) / self.div_ref
        else:
            hist = torch.bincount(lo.argmax(1), minlength=10).float()
            hist = hist / hist.sum()
            out["class_entropy"] = float(-(hist * (hist + 1e-12).log()).sum() / np.log(10))
        out["nn_ratio"] = self._nn_median(x[:1000]) / self.nn_ref
        return out
