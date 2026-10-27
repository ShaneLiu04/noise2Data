"""MNIST-derived data: two-digit canvases with captions, and 4-frame moving-digit clips.

Images use the Lab 3 normalisation, so every 32x32 crop is in the evaluation classifier's input domain.
"""

from __future__ import annotations

import torch

from . import LAB3  # noqa: F401
from lab3.data import MEAN, STD, load_mnist

BG = (0.0 - MEAN) / STD
DIRS = torch.tensor([[0, 1], [0, -1], [1, 0], [-1, 0]])  # (dy, dx): right, left, down, up
STEP = 2  # pixels per frame


def mnist(train=True):
    return load_mnist(train)


def canvases(x, y, n, g, pairs=None):
    """Left digit a, right digit b, caption (a, b). ``pairs`` (n, 2) forces the digits."""
    if pairs is None:
        i = torch.randint(0, len(x), (n,), generator=g)
        j = torch.randint(0, len(x), (n,), generator=g)
        return torch.cat([x[i], x[j]], dim=3), torch.stack([y[i], y[j]], 1)
    by = [torch.nonzero(y == c).squeeze(1) for c in range(10)]
    pick = lambda c: torch.stack([by[k][torch.randint(0, len(by[k]), (1,), generator=g)][0] for k in c.tolist()])
    i, j = pick(pairs[:, 0]), pick(pairs[:, 1])
    return torch.cat([x[i], x[j]], dim=3), pairs.clone()


def shift(img, dy, dx):
    """Translate (..., H, W) by integer pixels, filling with background."""
    out = torch.full_like(img, BG)
    H, W = img.shape[-2:]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[..., yd, xd] = img[..., ys, xs]
    return out


def clips(x, y, n, g, T=4):
    """A digit moves STEP px per frame in one of four directions; the path is centred on a random offset.

    Frame k is shifted by off + (k - (T-1)/2) * STEP * dir, i.e. off + (2k - 3) dir for T = 4, STEP = 2.
    """
    assert T == 4 and STEP == 2
    i = torch.randint(0, len(x), (n,), generator=g)
    d = torch.randint(0, 4, (n,), generator=g)
    off = torch.randint(-3, 4, (n, 2), generator=g)
    frames = []
    for k in range(T):
        s = off + (2 * k - 3) * DIRS[d]
        frames.append(torch.stack([shift(x[i[m]], int(s[m, 0]), int(s[m, 1])) for m in range(n)]))
    return torch.stack(frames, 1), y[i], d


def estimate_motion(v, max_shift=4):
    """Per pair of consecutive frames, the integer (dy, dx) maximising the overlap correlation."""
    b, T = v.shape[:2]
    a = v - BG
    cands = [(dy, dx) for dy in range(-max_shift, max_shift + 1) for dx in range(-max_shift, max_shift + 1)]
    out = torch.zeros(b, T - 1, 2, dtype=torch.long)
    for k in range(T - 1):
        f0, f1 = a[:, k, 0], a[:, k + 1, 0]
        scores = torch.stack([(shift(f0 + BG, dy, dx) - BG).mul(f1).flatten(1).sum(1) for dy, dx in cands], 1)
        best = scores.argmax(1)
        out[:, k] = torch.tensor(cands)[best]
    return out


def warp_error(v, d):
    """Mean squared difference between frame k shifted back by the requested motion and frame 0 (interior only)."""
    b, T = v.shape[:2]
    errs = []
    for k in range(1, T):
        back = torch.stack([shift(v[m, k], *(-k * STEP * DIRS[d[m]]).tolist()) for m in range(b)])
        errs.append(((back - v[:, 0])[..., 8:24, 8:24] ** 2).flatten(1).mean(1))
    return torch.stack(errs, 1).mean(1)
