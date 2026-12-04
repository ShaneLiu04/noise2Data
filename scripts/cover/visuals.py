"""Figures drawn on the cover and the share cards.

Every trajectory is an Euler solve of the exact marginal velocity of the
linear path x_t = t z + (1 - t) eps, eps ~ N(0, I), z ~ GMM. Nothing is
hand-drawn.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
TEAL = np.array([94, 196, 182])
GOLD = np.array([232, 180, 90])


def gmm_velocity(x, t, mu, w, s):
    var = t * t * s * s + (1 - t) ** 2
    diff = x[:, None, :] - t * mu[None, :, :]
    logr = np.log(w)[None, :] - (diff ** 2).sum(-1) / (2 * var)
    r = np.exp(logr - logr.max(1, keepdims=True))
    r /= r.sum(1, keepdims=True)
    ez = mu[None] + (t * s * s / var) * diff
    eeps = ((1 - t) / var) * diff
    return (r[..., None] * (ez - eeps)).sum(1)


def solve(x0, mu, w, s, steps=400, keep=80):
    xs, x, h = [x0.copy()], x0.copy(), 1.0 / steps
    every = steps // keep
    for i in range(steps):
        x = x + h * gmm_velocity(x, i * h, mu, w, s)
        if (i + 1) % every == 0:
            xs.append(x.copy())
    return np.stack(xs)


def _png_b64(rgba):
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


MU1 = np.array([[-2.35], [-0.95], [0.55], [2.15]])
W1 = np.array([0.17, 0.33, 0.30, 0.20])
S1 = 0.17


def flow_1d_svg(width, height, n=150, highlight=7, seed=4, pad=34, density=True):
    """Time runs left to right; the vertical axis is the 1-D state."""
    rng = np.random.default_rng(seed)
    x0 = np.sort(rng.standard_normal(n))[:, None]
    path = solve(x0, MU1, W1, S1)[..., 0].T
    ts = np.linspace(0, 1, path.shape[1])
    lo, hi = -3.3, 3.3
    x_left, x_right = pad, width - pad
    sx = lambda t: x_left + t * (x_right - x_left)
    sy = lambda v: height * (hi - v) / (hi - lo)

    tt, yy = np.meshgrid(np.linspace(0, 1, 320), np.linspace(hi, lo, 220))
    var = tt ** 2 * S1 ** 2 + (1 - tt) ** 2
    dens = sum(wk * np.exp(-(yy - tt * m) ** 2 / (2 * var)) / np.sqrt(var)
               for wk, m in zip(W1, MU1[:, 0]))
    dens /= dens.max(0, keepdims=True)
    mix = tt[..., None]
    rgb = (1 - mix) * TEAL + mix * GOLD
    alpha = 255 * 0.42 * dens ** 1.6
    heat = _png_b64(np.concatenate([rgb, alpha[..., None]], -1).astype(np.uint8))

    out = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           'xmlns="http://www.w3.org/2000/svg" style="overflow:visible">',
           '<defs><linearGradient id="fl" x1="0" x2="1" y1="0" y2="0">'
           '<stop offset="0" stop-color="#5ec4b6"/><stop offset="0.55" stop-color="#cfd9b8"/>'
           '<stop offset="1" stop-color="#e8b45a"/></linearGradient>'
           '<filter id="glow" x="-50%" y="-50%" width="200%" height="200%">'
           '<feGaussianBlur stdDeviation="2.2" result="b"/>'
           '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>']
    if density:
        out.append(f'<image href="{heat}" x="{x_left}" y="0" width="{x_right - x_left}" '
                   f'height="{height}" preserveAspectRatio="none" opacity="0.9"/>')
    for i in range(n):
        d = "M" + " L".join(f"{sx(t):.1f},{sy(v):.1f}" for t, v in zip(ts, path[i]))
        out.append(f'<path d="{d}" fill="none" stroke="url(#fl)" stroke-width="0.8" opacity="0.30"/>')
    for i in np.linspace(6, n - 7, highlight).astype(int):
        d = "M" + " L".join(f"{sx(t):.1f},{sy(v):.1f}" for t, v in zip(ts, path[i]))
        out.append(f'<path d="{d}" fill="none" stroke="url(#fl)" stroke-width="1.7" '
                   'opacity="0.95" filter="url(#glow)"/>')
        out.append(f'<circle cx="{sx(0):.1f}" cy="{sy(path[i, 0]):.1f}" r="2.6" fill="#5ec4b6"/>')
        out.append(f'<circle cx="{sx(1):.1f}" cy="{sy(path[i, -1]):.1f}" r="3.2" '
                   'fill="#f3d9a0" filter="url(#glow)"/>')

    grid = np.linspace(lo, hi, 200)
    src = np.exp(-grid ** 2 / 2)
    tgt = sum(wk * np.exp(-(grid - m) ** 2 / (2 * S1 ** 2)) for wk, m in zip(W1, MU1[:, 0]))
    for curve, x_base, sign, color in ((src / src.max(), x_left, -1, "#5ec4b6"),
                                       (tgt / tgt.max(), x_right, 1, "#e8b45a")):
        pts = " L".join(f"{x_base + sign * (pad - 6) * c:.1f},{sy(g):.1f}"
                        for g, c in zip(grid, curve))
        out.append(f'<path d="M{x_base},{sy(grid[0]):.1f} L{pts} L{x_base},{sy(grid[-1]):.1f} Z" '
                   f'fill="{color}" fill-opacity="0.16" stroke="{color}" stroke-width="1.2"/>')
        out.append(f'<line x1="{x_base}" x2="{x_base}" y1="0" y2="{height}" stroke="{color}" '
                   'stroke-opacity="0.45" stroke-width="1"/>')
    out.append("</svg>")
    return "".join(out)


def flow_2d_svg(size, n=900, seed=7, k=8, radius=2.6):
    """Gaussian noise flowing onto a ring of eight Gaussians."""
    rng = np.random.default_rng(seed)
    ang = 2 * np.pi * np.arange(k) / k
    mu = radius * np.stack([np.cos(ang), np.sin(ang)], 1)
    path = solve(rng.standard_normal((n, 2)), mu, np.full(k, 1 / k), 0.16, keep=40)
    c, scale = size / 2, size / 7.6
    out = [f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" '
           'xmlns="http://www.w3.org/2000/svg">']
    for i in range(n):
        p = path[:, i]
        d = "M" + " L".join(f"{c + scale * x:.1f},{c - scale * y:.1f}" for x, y in p)
        out.append(f'<path d="{d}" fill="none" stroke="#e8b45a" stroke-width="0.6" opacity="0.16"/>')
    for x, y in path[-1]:
        out.append(f'<circle cx="{c + scale * x:.1f}" cy="{c - scale * y:.1f}" r="1.3" '
                   'fill="#f3d9a0" opacity="0.8"/>')
    for x, y in path[0][: n // 3]:
        out.append(f'<circle cx="{c + scale * x:.1f}" cy="{c - scale * y:.1f}" r="1" '
                   'fill="#5ec4b6" opacity="0.55"/>')
    out.append("</svg>")
    return "".join(out)


def conditional_lines_svg(width, height, n=70, seed=3, pad=30):
    """Independent (noise, data) pairs joined by the straight conditional path."""
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n)
    k = rng.choice(len(W1), size=n, p=W1)
    z = MU1[k, 0] + S1 * rng.standard_normal(n)
    lo, hi = -3.3, 3.3
    sy = lambda v: height * (hi - v) / (hi - lo)
    out = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           'xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="cl" x1="0" x2="1">'
           '<stop offset="0" stop-color="#5ec4b6"/><stop offset="1" stop-color="#e8b45a"/>'
           '</linearGradient></defs>']
    for a, b in zip(eps, z):
        out.append(f'<line x1="{pad}" y1="{sy(a):.1f}" x2="{width - pad}" y2="{sy(b):.1f}" '
                   'stroke="url(#cl)" stroke-width="1.1" opacity="0.55"/>')
        out.append(f'<circle cx="{pad}" cy="{sy(a):.1f}" r="2.4" fill="#5ec4b6"/>')
        out.append(f'<circle cx="{width - pad}" cy="{sy(b):.1f}" r="2.6" fill="#f3d9a0"/>')
    for x, c in ((pad, "#5ec4b6"), (width - pad, "#e8b45a")):
        out.append(f'<line x1="{x}" x2="{x}" y1="0" y2="{height}" stroke="{c}" stroke-opacity="0.45"/>')
    out.append("</svg>")
    return "".join(out)


def noising_strip(ts, row=2, col=0, seed=0, size=6):
    """A real Lab 3 sample pushed along x_t = t z + (1 - t) eps."""
    x0, _ = CFG_PANELS[3]
    cell = 279 / 10
    box = (int(x0 + col * cell) + 2, int(40 + row * cell) + 2,
           int(x0 + (col + 1) * cell) - 1, int(40 + (row + 1) * cell) - 1)
    z = np.asarray(Image.open(CFG_GRID).convert("L").crop(box), dtype=float) / 127.5 - 1
    eps = np.random.default_rng(seed).standard_normal(z.shape)
    tiles = []
    for t in ts:
        x = np.clip(t * z + (1 - t) * eps, -1, 1)
        im = Image.fromarray(((x + 1) * 127.5).astype(np.uint8))
        buf = io.BytesIO()
        im.resize((im.width * size, im.height * size), Image.NEAREST).save(buf, "PNG")
        tiles.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    return tiles


CFG_GRID = ROOT / "solutions/iap2026/lab3-dit-vae/artifacts/figures/fig03_cfg_grids.png"
CFG_PANELS = {0: (15, 293), 1: (315, 594), 2: (615, 894), 3: (915, 1194),
              5: (1216, 1494), 10: (1516, 1794)}


def cfg_panel(w):
    """One w-panel of the Lab 3 CFG sample grid, as a data URI."""
    x0, x1 = CFG_PANELS[w]
    im = Image.open(CFG_GRID).convert("RGB").crop((x0, 40, x1 + 1, 319))
    buf = io.BytesIO()
    im.resize((im.width * 2, im.height * 2), Image.NEAREST).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
