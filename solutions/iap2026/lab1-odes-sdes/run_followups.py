"""Follow-up experiments for the Lab 1 open questions. CPU only.

    python run_followups.py --workers 80

Families
    score_err     shrink the exact score by (1-eps); SDE vs ODE at NFE 32
    entropy_grid  spend steps where the component-posterior entropy moves
    mala_dim      MALA acceptance vs dimension, h = c / d, target N(0, I)
    anneal_dim    annealed Langevin on a 2-mode mixture as dimension grows
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from run_experiments import RAW, _grid, _setup, _weighted_target

SEEDS = (0, 1, 2)


def _eval_reverse(diff, method, grid, n_steps, seed, target):
    import torch
    from lab1.metrics import mmd_rbf, occupancy_tv, sliced_w2

    g = torch.Generator().manual_seed(seed)
    n, T = 2000, 6.0
    x = torch.randn(n, 2, generator=g)
    x = diff.sample(x, grid, method, generator=g)
    ref = target.sample(n, generator=torch.Generator().manual_seed(50_000 + seed))
    return {"mmd": mmd_rbf(x, ref), "sw2": sliced_w2(x, ref),
            "occ_tv": occupancy_tv(x, target.means, target.probs), "n_knots": len(grid)}


def run_score_err(job):
    """s_hat = (1 - eps) * s_exact. eps = 0 is the exact field already measured in reverse_diffusion."""
    torch = _setup()
    from lab1 import core

    eps, method, seed = job["eps"], job["method"], job["seed"]
    target = _weighted_target()
    diff = core.OUDiffusion(target, theta=1.0, sigma=math.sqrt(2.0))
    exact = diff.score

    def shrunk(x, t, _exact=exact, _eps=eps):
        return (1.0 - _eps) * _exact(x, t)

    diff.score = shrunk
    nfe = 32
    n_steps = nfe // 2 if method == "ode_heun" else nfe
    metrics = _eval_reverse(diff, method, _grid("uniform", n_steps, 6.0), n_steps, seed, target)
    return {"eps": eps, "method": method, "nfe": nfe, "n_steps": n_steps, **metrics}


def _entropy_grid(diff, n, T=6.0):
    """n+1 knots from T down to 0, packed where the component posterior entropy changes."""
    import torch

    m = 80
    ts = [T * i / m for i in range(m + 1)]
    g = torch.Generator().manual_seed(0)
    H = []
    for t in ts:
        marg = diff.marginal(float(t))
        x = marg.sample(2000, generator=g)
        r = marg.responsibilities(x).clamp_min(1e-12)
        H.append(float((-(r * r.log()).sum(1)).mean()))
    seg = [abs(H[i + 1] - H[i]) + 1e-6 for i in range(m)]
    total = sum(seg)
    targets = [(k / n) * total for k in range(1, n)]
    knots = [T]
    acc = 0.0
    ti = 0
    for i in range(m - 1, -1, -1):
        prev = acc
        acc += seg[i]
        while ti < len(targets) and acc >= targets[ti]:
            frac = (targets[ti] - prev) / seg[i]
            knots.append(ts[i + 1] + (ts[i] - ts[i + 1]) * frac)
            ti += 1
        if ti == len(targets):
            break
    knots.append(0.0)
    clean = [float(knots[0])]
    for t in knots[1:]:
        t = min(float(t), clean[-1] - 1e-4)
        clean.append(max(t, 0.0))
    clean[-1] = 0.0
    return clean, ts, H


def run_entropy_grid(job):
    torch = _setup()
    from lab1 import core

    method, n_steps, kind, seed = job["method"], job["n_steps"], job["grid"], job["seed"]
    target = _weighted_target()
    diff = core.OUDiffusion(target, theta=1.0, sigma=math.sqrt(2.0))
    T = 6.0
    if kind == "entropy":
        grid, ts, H = _entropy_grid(diff, n_steps, T)
    else:
        grid, ts, H = _grid(kind, n_steps, T), None, None
    metrics = _eval_reverse(diff, method, grid, n_steps, seed, target)
    out = {"method": method, "n_steps": n_steps, "grid": kind, **metrics}
    if seed == 0 and kind == "entropy" and n_steps == 16 and method == "ode_heun":
        out["entropy_t"] = ts
        out["entropy_H"] = H
        out["knots"] = grid
    return out


def run_mala_dim(job):
    """Isotropic Gaussian in R^d. Roberts-Rosenthal: h ~ 1/d and acceptance -> 0.574."""
    torch = _setup()
    from lab1 import core

    d, c, seed = job["d"], job["c"], job["seed"]
    # MALA optimal scaling is d^{-1/3}, not the random-walk d^{-1} (Roberts & Rosenthal).
    h = c * d ** (-1.0 / 3.0)
    mean = torch.zeros(1, d)
    cov = torch.eye(d).unsqueeze(0).contiguous()
    target = core.GaussianMixture(mean, cov, torch.ones(1))
    g = torch.Generator().manual_seed(seed)
    n, n_steps = 256, 60
    x = torch.randn(n, d, generator=g)
    acc = []
    for _ in range(n_steps):
        x, a = core.mala_step(x, target, h, generator=g)
        acc.append(float(a.float().mean()))
    x_u = torch.randn(n, d, generator=g)
    sim = core.EulerMaruyamaSimulator(core.LangevinSDE(1.0, target, analytic_score=True), g)
    ht = torch.tensor(h)
    for _ in range(n_steps):
        x_u = sim.step(x_u, torch.tensor(0.0), ht)
    half = n_steps // 2
    def _finite(v):
        v = float(v)
        return v if v == v and abs(v) < 1e3 else None

    return {"d": d, "c": c, "h": h, "accept": sum(acc[half:]) / half,
            "mala_var": _finite(x.var().item()), "ula_var": _finite(x_u.var().item())}


def _two_mode(torch, core, d):
    means = torch.zeros(2, d)
    means[0, 0] = 3.0
    means[1, 0] = -3.0
    covs = torch.eye(d).unsqueeze(0).repeat(2, 1, 1)
    return core.GaussianMixture(means, covs, torch.ones(2))


def run_noise_track(job):
    """One isotropic Gaussian. Consecutive noise levels overlap less as d grows, so a coarse ladder leaves ||x||^2/d above 1."""
    torch = _setup()
    from lab1 import core
    from run_experiments import _annealed

    d, levels, seed = job["d"], job["levels"], job["seed"]
    budget = job.get("budget", 1500)
    mean = torch.zeros(1, d)
    cov = torch.eye(d).unsqueeze(0).contiguous()
    target = core.GaussianMixture(mean, cov, torch.ones(1))
    g = torch.Generator().manual_seed(seed)
    n = 800
    x0 = torch.randn(n, d, generator=g) * 8.0
    x = _annealed(target, x0, budget, levels, 0.15, g, tau_max=8.0, tau_min=0.2)
    ratio = (8.0 / 0.2) ** (1 / max(levels - 1, 1))
    return {"d": d, "levels": levels, "ratio": ratio, "budget": budget, "radius": float(x.pow(2).mean())}


def run_anneal_dim(job):
    """Fixed step budget, geometric noise ladder. Wider ladders overlap less as d grows."""
    torch = _setup()
    from lab1 import core
    from lab1.metrics import occupancy_tv

    from run_experiments import _annealed

    d, levels, seed = job["d"], job["levels"], job["seed"]
    target = _two_mode(torch, core, d)
    g = torch.Generator().manual_seed(seed)
    n, budget = 1500, 2000
    x0 = torch.randn(n, d, generator=g) * math.sqrt(20.0)
    x = _annealed(target, x0, budget, levels, 0.2, g, tau_max=8.0, tau_min=0.2)
    ratio = (8.0 / 0.2) ** (1 / max(levels - 1, 1))
    return {"d": d, "levels": levels, "ratio": ratio, "budget": budget,
            "occ_tv": occupancy_tv(x[:, :2], target.means[:, :2], target.probs)}


RUNNERS = {
    "score_err": run_score_err,
    "entropy_grid": run_entropy_grid,
    "mala_dim": run_mala_dim,
    "anneal_dim": run_anneal_dim,
    "noise_track": run_noise_track,
}


def jobs():
    out = []
    for eps in (0.0, 0.05, 0.1, 0.2, 0.4, 0.8):
        for method in ("sde", "ode_euler", "ode_heun"):
            out += [{"family": "score_err", "eps": eps, "method": method, "seed": k,
                     "name": f"serr_e{eps}_{method}_seed{k}"} for k in SEEDS]
    for method in ("sde", "ode_heun"):
        for kind in ("uniform", "geometric", "entropy"):
            for n_steps in (8, 16, 32):
                out += [{"family": "entropy_grid", "method": method, "grid": kind, "n_steps": n_steps, "seed": k,
                         "name": f"ent_{method}_{kind}_N{n_steps}_seed{k}"} for k in SEEDS]
    for d in (2, 8, 32, 128, 512):
        for c in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
            out += [{"family": "mala_dim", "d": d, "c": c, "seed": k,
                     "name": f"malad_d{d}_c{c}_seed{k}"} for k in SEEDS]
    for d in (2, 16, 64):
        for levels in (3, 6, 12):
            out += [{"family": "anneal_dim", "d": d, "levels": levels, "seed": k,
                     "name": f"annd_d{d}_L{levels}_seed{k}"} for k in SEEDS]
    for d in (2, 16, 64, 256):
        for levels in (3, 6, 12):
            out += [{"family": "noise_track", "d": d, "levels": levels, "budget": 1500, "seed": k,
                     "name": f"ntrack_d{d}_L{levels}_seed{k}"} for k in SEEDS]
    for budget in (40, 120):
        for d in (2, 64, 256):
            for levels in (3, 12):
                out += [{"family": "noise_track", "d": d, "levels": levels, "budget": budget, "seed": k,
                         "name": f"ntrack_b{budget}_d{d}_L{levels}_seed{k}"} for k in SEEDS]
    return out


def execute(job):
    t0 = time.perf_counter()
    result = RUNNERS[job["family"]](job)
    result["job"] = job
    result["wall_seconds"] = time.perf_counter() - t0
    out = RAW / job["family"] / f"{job['name']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    return job["name"], result["wall_seconds"]


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    todo = jobs()
    if args.only:
        keep = set(args.only.split(","))
        todo = [j for j in todo if j["family"] in keep]
    print(f"{len(todo)} jobs on {args.workers} workers", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(execute, j) for j in todo]
        for i, f in enumerate(as_completed(futures), 1):
            name, s = f.result()
            print(f"[{i:3d}/{len(todo)}] {name:40s} {s:7.1f}s", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
