"""CFG on a 3-mode GMM, where every field is available in closed form (CPU, ~2 min).

For z | y=k ~ N(mu_k, s^2 I) and x_t = t z + (1 - t) eps,
    x_t | y=k ~ N(t mu_k, v_t I),  v_t = t^2 s^2 + (1 - t)^2,
    u_t(x | y=k) = mu_k + (t s^2 - (1 - t)) / v_t * (x - t mu_k),
and u_t(x | null) is the posterior-weighted average of the u_t(x | y=k). The question tested here:
does integrating the CFG field (1 - w) u(x | null) + w u(x | y) sample the "tilted" distribution
p(x | y)^w p(x)^(1 - w) (normalised)? Two settings: well separated modes (s = 0.2, as in the starter)
and overlapping modes (s = 0.8). A small MLP trained with CFG (eta = 0.25) is run next to the exact field.

    python gmm_experiments.py   ->  artifacts/raw/gmm.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from lab3.flow import CFGField, cfg_loss, sample, train
from lab3.models import MLPConditionalVectorField

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "raw" / "gmm.json"
MEANS = 2 * torch.tensor([[math.cos(a), math.sin(a)] for a in (0, 2 * math.pi / 3, 4 * math.pi / 3)])
W_LIST = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]


class ExactField:
    def __init__(self, s: float):
        self.s = s

    def cond(self, x, t, k):
        t = t[:, None]
        v = t ** 2 * self.s ** 2 + (1 - t) ** 2
        mu = MEANS[k]
        return mu + (t * self.s ** 2 - (1 - t)) / v * (x - t * mu)

    def __call__(self, x, t, y):
        out = torch.empty_like(x)
        cond = y < 3
        if cond.any():
            out[cond] = self.cond(x[cond], t[cond], y[cond])
        if (~cond).any():
            xu, tu = x[~cond], t[~cond]
            tt = tu[:, None]
            v = tt ** 2 * self.s ** 2 + (1 - tt) ** 2                          # b 1
            d2 = ((xu[:, None, :] - tt[:, None] * MEANS[None]) ** 2).sum(-1)  # b 3
            wk = torch.softmax(-d2 / (2 * v), dim=1)                           # equal weights, shared v
            uk = torch.stack([self.cond(xu, tu, torch.full((len(xu),), k)) for k in range(3)], 1)
            out[~cond] = (wk[..., None] * uk).sum(1)
        return out


def tilted_samples(s: float, w: float, k: int, n: int, g: torch.Generator) -> torch.Tensor:
    """Exact samples of p(x|k)^w p(x)^(1-w) / Z via a fine grid (inverse-CDF on cells, then jitter)."""
    lim, m = 4.5, 600
    xs = torch.linspace(-lim, lim, m, dtype=torch.float64)
    X, Y = torch.meshgrid(xs, xs, indexing="xy")
    P = torch.stack([X, Y], -1).reshape(-1, 2)
    lp = -((P[:, None] - MEANS[None].double()) ** 2).sum(-1) / (2 * s ** 2)  # cell log N_j (up to const)
    log_cond = lp[:, k]
    log_marg = torch.logsumexp(lp, 1) - math.log(3)
    logd = w * log_cond + (1 - w) * log_marg
    p = torch.softmax(logd, 0)
    idx = torch.multinomial(p.float(), n, replacement=True, generator=g)
    h = (xs[1] - xs[0]).item()
    return (P[idx] + (torch.rand(n, 2, generator=g, dtype=torch.float64) - 0.5) * h).float()


def stats(x: torch.Tensor, k: int, s: float) -> dict:
    mu = MEANS[k]
    r_hat = mu / mu.norm()
    d = x - mu
    radial = d @ r_hat
    tang = d @ torch.tensor([-r_hat[1], r_hat[0]])
    acc = (torch.cdist(x, MEANS).argmin(1) == k).float().mean()
    return dict(radial_mean=float(radial.mean()), radial_std=float(radial.std()), tang_std=float(tang.std()),
                std_ratio=float(torch.sqrt((radial.var() + tang.var()) / 2) / s), acc=float(acc))


def train_net(s: float, seed: int = 0):
    torch.manual_seed(seed)
    net = MLPConditionalVectorField(2, 256, 2, 3)
    g = torch.Generator().manual_seed(seed)

    def loss_fn():
        y = torch.randint(0, 3, (512,), generator=g)
        z = MEANS[y] + s * torch.randn(512, 2, generator=g)
        return cfg_loss(net, z, y, 0.25, 3, g=g)

    hist = train(net, loss_fn, 4000, lr=1e-3, warmup=200, ema_decay=0.999, log_every=100)
    ema = hist.pop("ema")
    return ema.model, hist


class IntervalCFG:
    """Guidance w only for t in [lo, hi); plain conditional field (w=1) elsewhere."""

    def __init__(self, field, w, lo, hi, null):
        self.g, self.c, self.lo, self.hi = CFGField(field, w, null), CFGField(field, 1.0, null), lo, hi

    def __call__(self, x, t, y):
        on = ((t >= self.lo) & (t < self.hi)).view(-1, *[1] * (x.dim() - 1))
        return torch.where(on, self.g(x, t, y), self.c(x, t, y))


INTERVALS = [(0.0, 1.0), (0.0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.0), (0.0, 0.5), (0.5, 1.0)]


S_SWEEP = [0.05, 0.1, 0.2, 0.4, 0.8, 1.2, 2.0]
W_SWEEP = [1.0, 1.5, 2.0, 3.0, 5.0, 8.0]


def s_sweep():
    """Exact-field CFG shrink and offset over the component std s (closed form only, CPU, ~1 min)."""
    torch.set_num_threads(4)
    res = json.loads(OUT.read_text(encoding="utf-8"))
    g = torch.Generator().manual_seed(3)
    x0 = torch.randn(4000, 2, generator=g)
    y = torch.zeros(4000, dtype=torch.long)
    rows = []
    for s in S_SWEEP:
        exact = ExactField(s)
        for w in W_SWEEP:
            xe = sample(CFGField(exact, w, 3), x0, y, 400)
            xt = tilted_samples(s, w, 0, 4000, g) if s <= 1.2 else None
            rows.append(dict(s=s, w=w, exact=stats(xe, 0, s), tilted=stats(xt, 0, s) if xt is not None else None))
        print(f"s={s}: " + "  ".join(f"w{r['w']:g} {r['exact']['std_ratio']:.3f}/{r['exact']['radial_mean']:.2f}"
                                     for r in rows if r["s"] == s), flush=True)
    res["s_sweep"] = rows
    OUT.write_text(json.dumps(res), encoding="utf-8")


def main():
    torch.set_num_threads(4)
    res = {"w": W_LIST, "settings": {}, "intervals": {}}
    for s in (0.2, 0.8):
        exact = ExactField(s)
        g = torch.Generator().manual_seed(2)
        x0 = torch.randn(4000, 2, generator=g)
        y = torch.zeros(4000, dtype=torch.long)
        rows = []
        for w in (3.0, 8.0):
            for lo, hi in INTERVALS:
                xe = sample(IntervalCFG(exact, w, lo, hi, 3), x0, y, 400)
                rows.append(dict(w=w, lo=lo, hi=hi, **stats(xe, 0, s)))
        res["intervals"][str(s)] = rows
        print(f"interval s={s}: " + "  ".join(f"w{r['w']:g}[{r['lo']},{r['hi']}) std {r['std_ratio']:.2f} off {r['radial_mean']:.2f}"
                                            for r in rows), flush=True)
    n, k = 4000, 0
    for s in (0.2, 0.8):
        net, hist = train_net(s)
        exact = ExactField(s)
        g = torch.Generator().manual_seed(1)
        rows = []
        x0 = torch.randn(n, 2, generator=g)
        y = torch.full((n,), k)
        for w in W_LIST:
            xe = sample(CFGField(exact, w, 3), x0, y, 400)
            xn = sample(CFGField(net, w, 3), x0, y, 400)
            xt = tilted_samples(s, w, k, n, g)
            rows.append(dict(w=w, exact=stats(xe, k, s), net=stats(xn, k, s), tilted=stats(xt, k, s)))
            if w in (1.0, 3.0, 8.0):
                rows[-1]["pts"] = {"exact": xe[:600].tolist(), "tilted": xt[:600].tolist(), "net": xn[:600].tolist()}
        # unguided net samples for the target panel
        y_all = torch.arange(3).repeat_interleave(400)
        xs_all = sample(CFGField(net, 1.0, 3), torch.randn(1200, 2, generator=g), y_all, 200)
        res["settings"][str(s)] = dict(rows=rows, loss=hist, cond_samples=xs_all.tolist(), cond_labels=y_all.tolist())
        print(f"s={s}: " + "  ".join(f"w={r['w']}: exact {r['exact']['std_ratio']:.2f} tilted {r['tilted']['std_ratio']:.2f} "
                                     f"net {r['net']['std_ratio']:.2f}" for r in rows), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    import sys
    s_sweep() if "--s-sweep" in sys.argv else main()
