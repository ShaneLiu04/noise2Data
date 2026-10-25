"""Lab 1 extended experiments. One JSON per job in artifacts/raw/.

    python run_experiments.py [--workers 8] [--only brownian,em_order,...]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "artifacts" / "raw"
SEEDS = (0, 1, 2, 3, 4)


def _setup():
    import sys

    import torch

    sys.path.insert(0, str(ROOT))
    torch.set_num_threads(1)
    return torch


# --------------------------------------------------------------------------- Brownian motion


def run_brownian(job):
    torch = _setup()
    from lab1 import core

    sigma, seed = job["sigma"], job["seed"]
    g = torch.Generator().manual_seed(seed)
    T, n_steps, n = 5.0, 500, 5000
    ts = torch.linspace(0, T, n_steps + 1)
    xs = core.EulerMaruyamaSimulator(core.BrownianMotion(sigma), g).simulate_with_trajectory(torch.zeros(n, 1), ts)[..., 0]
    every = 10
    qv = (xs[:, 1:] - xs[:, :-1]).pow(2).sum(1)
    inc = xs[:, 1:] - xs[:, :-1]
    lag_corr = torch.corrcoef(torch.stack([inc[:, :-1].flatten(), inc[:, 1:].flatten()]))[0, 1].item()
    return {
        "t": ts[::every].tolist(),
        "var": xs[:, ::every].var(0).tolist(),
        "mean": xs[:, ::every].mean(0).tolist(),
        "quadratic_variation_mean": qv.mean().item(),
        "quadratic_variation_std": qv.std().item(),
        "increment_lag1_corr": lag_corr,
        "theory_qv": sigma**2 * T,
    }


# --------------------------------------------------------------------------- EM convergence order


def run_em_order(job):
    """Strong / weak error of Euler-Maruyama vs h with coupled Brownian paths.

    GBM (multiplicative noise): strong 1/2, weak 1. OU (additive noise): strong 1.
    """
    torch = _setup()
    from lab1 import core

    seed, kind = job["seed"], job["kind"]
    g = torch.Generator().manual_seed(seed)
    n, T, fine_pow = 5000, 1.0, 12  # dW is n x 2^12 float64 = 164 MB per job
    n_fine = 2**fine_pow
    dW = torch.randn(n, n_fine, generator=g, dtype=torch.float64) * math.sqrt(T / n_fine)
    x0 = torch.ones(n, dtype=torch.float64)
    if kind == "gbm":
        sde = core.GeometricBrownianMotion(mu=2.0, sigma=1.0)
        ref = sde.exact(x0, dW.sum(1), T)
        exact_mean = math.exp(2.0 * T)
    else:
        sde = core.OUProcess(theta=2.0, sigma=1.0)
        # Fine-grid exact OU transition driven by the same increments is not available in closed
        # form; the h = T / 2^12 EM solution acts as the strong reference (error O(2^-12)).
        x = x0.clone()
        h = T / n_fine
        for i in range(n_fine):
            x = x + h * (-sde.theta * x) + sde.sigma * dW[:, i]
        ref = x
        exact_mean = math.exp(-2.0 * T)
    rows = []
    for p in range(2, 10):
        m = 2**p
        R = n_fine // m
        h = T / m
        x = x0.clone()
        inc = dW.view(n, m, R).sum(2)
        for i in range(m):
            t = torch.tensor(i * h)
            drift = sde.drift_coefficient(x[:, None], t)[:, 0]
            diff = sde.diffusion_coefficient(x[:, None], t)[:, 0]
            x = x + h * drift + diff * inc[:, i]
        # Weak error via the coupled difference: E[X_h - X_ref] has far less Monte Carlo noise
        # than E[X_h] - exact_mean, whose sampling error (~std / sqrt(n)) would hide the O(h) bias.
        rows.append({
            "h": h,
            "strong": (x - ref).abs().mean().item(),
            "weak": abs((x - ref).mean().item()),
            "weak_uncoupled": abs(x.mean().item() - exact_mean),
        })
    return {"rows": rows}


# --------------------------------------------------------------------------- OU


def run_ou_grid(job):
    """The notebook's (sigma, D) grid with time rescaled by sigma^2, measured quantitatively."""
    torch = _setup()
    from lab1 import core

    sigma, d, seed = job["sigma"], job["d"], job["seed"]
    theta = sigma**2 / 2 / d
    g = torch.Generator().manual_seed(seed)
    ou = core.OUProcess(theta, sigma)
    n = 4000
    x0 = torch.linspace(-20.0, 20.0, n).view(-1, 1)
    T = 15.0 / sigma**2
    ts = torch.linspace(0.0, T, 1001)
    xs = core.EulerMaruyamaSimulator(ou, g).simulate_with_trajectory(x0, ts)[..., 0]
    every = 20
    var0 = x0.var().item()
    theory = [var0 * math.exp(-2 * theta * t) + d * (1 - math.exp(-2 * theta * t)) for t in ts[::every].tolist()]
    return {
        "theta": theta,
        "t": ts[::every].tolist(),
        "var": xs[:, ::every].var(0).tolist(),
        "theory_var": theory,
        "final_var": xs[:, -1].var().item(),
        "h_theta": theta * (T / 1000),
    }


def run_ou_stability(job):
    """EM on OU: discrete stationary variance D / (1 - theta h / 2), divergence once theta h > 2."""
    torch = _setup()
    from lab1 import core

    seed = job["seed"]
    g = torch.Generator().manual_seed(seed)
    theta, sigma = 1.0, 1.0
    rows = []
    for th in (0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 1.8, 1.95, 2.05, 2.2):
        h = th / theta
        n_steps = max(200, int(40 / h))
        ts = torch.arange(n_steps + 1, dtype=torch.float32) * h
        x = core.EulerMaruyamaSimulator(core.OUProcess(theta, sigma), g).simulate(torch.zeros(4000, 1), ts)
        var = x.var().item()
        disc = sigma**2 * h / (1 - (1 - theta * h) ** 2) if th < 2 else float("inf")
        rows.append({"theta_h": th, "h": h, "var": var if math.isfinite(var) else None, "discrete_theory": disc if math.isfinite(disc) else None})
    return {"rows": rows, "continuous": sigma**2 / (2 * theta)}


# --------------------------------------------------------------------------- Langevin


def _target():
    from lab1 import core

    return core.GaussianMixture.random_2D(nmodes=5, std=0.75, scale=15.0, seed=3.0)


def run_langevin_sigma(job):
    torch = _setup()
    from lab1 import core
    from lab1.metrics import mmd_rbf, occupancy_tv, sliced_w2

    sigma, seed = job["sigma"], job["seed"]
    target = _target()
    g = torch.Generator().manual_seed(seed)
    n = 2000
    source = core.Gaussian(torch.zeros(2), 20 * torch.eye(2))
    x = source.sample(n, generator=g)
    ref = target.sample(n, generator=torch.Generator().manual_seed(10_000 + seed))
    T, n_steps = 5.0, 1000
    h = torch.tensor(T / n_steps)
    sim = core.EulerMaruyamaSimulator(core.LangevinSDE(sigma, target, analytic_score=True), g)
    rows = []
    for i in range(n_steps + 1):
        if i % 25 == 0:
            rows.append({
                "t": i * T / n_steps,
                "mmd": mmd_rbf(x, ref),
                "occ_tv": occupancy_tv(x, target.means, target.probs),
                "sw2": sliced_w2(x, ref),
            })
        if i < n_steps:
            x = sim.step(x, torch.tensor(i * T / n_steps), h)
    return {"rows": rows, "sigma": sigma}


def run_langevin_stepsize(job):
    """ULA bias: fixed physical time sigma^2 T = 40, vary h. Measure within-mode spread inflation."""
    torch = _setup()
    from lab1 import core
    from lab1.metrics import mmd_rbf, occupancy_tv

    seed, h = job["seed"], job["h"]
    target = _target()
    g = torch.Generator().manual_seed(seed)
    sigma = 1.0
    n = 2000
    x = target.sample(n, generator=g)  # start at stationarity: only discretisation bias remains
    ref = target.sample(n, generator=torch.Generator().manual_seed(20_000 + seed))
    n_steps = int(round(40.0 / h))
    sim = core.EulerMaruyamaSimulator(core.LangevinSDE(sigma, target, analytic_score=True), g)
    ht = torch.tensor(h)
    for i in range(n_steps):
        x = sim.step(x, torch.tensor(i * h), ht)
    k = torch.cdist(x, target.means).argmin(1)
    within = torch.stack([(x[k == j] - target.means[j]).pow(2).mean() for j in range(target.nmodes) if (k == j).sum() > 10]).mean().sqrt().item()
    # 1-D Gaussian N(0, s^2) under ULA with step h: stationary var s^2 / (1 - h / (4 s^2)) for sigma = 1
    s2 = 0.75**2
    theory = math.sqrt(s2 / (1 - h / (4 * s2))) if h < 4 * s2 else None
    return {"h": h, "within_mode_rms": within, "theory_rms": theory, "true_rms": 0.75,
            "mmd": mmd_rbf(x, ref), "occ_tv": occupancy_tv(x, target.means, target.probs)}


def run_metastability(job):
    """Two equal modes at +/- a; all samples start in the left mode. Track the right-mode fraction."""
    torch = _setup()
    from lab1 import core

    a, seed = job["a"], job["seed"]
    g = torch.Generator().manual_seed(seed)
    means = torch.tensor([[-a, 0.0], [a, 0.0]])
    gmm = core.GaussianMixture(means, torch.eye(2).repeat(2, 1, 1), torch.ones(2))
    n, sigma, h, T = 2000, 1.0, 0.02, 400.0
    x = means[0] + torch.randn(n, 2, generator=g)
    sim = core.EulerMaruyamaSimulator(core.LangevinSDE(sigma, gmm, analytic_score=True), g)
    ht = torch.tensor(h)
    n_steps = int(T / h)
    rows = []
    for i in range(n_steps + 1):
        if i % 250 == 0:
            rows.append({"t": i * h, "right_frac": (x[:, 0] > 0).float().mean().item()})
        if i < n_steps:
            x = sim.step(x, torch.tensor(i * h), ht)
    return {"a": a, "rows": rows}


# --------------------------------------------------------------------------- fixes for ULA and metastability

WEIGHTS = (0.40, 0.25, 0.15, 0.12, 0.08)


def _weighted_target():
    """Same 5 means as the notebook target, unequal weights so mode-weight errors are visible."""
    import torch

    from lab1 import core

    t = _target()
    return core.GaussianMixture(t.means, t.covs, torch.tensor(WEIGHTS))


def run_mala(job):
    """ULA vs MALA from the target, sigma = 1, physical time 40: bias and acceptance vs h."""
    torch = _setup()
    from lab1 import core

    seed, h = job["seed"], job["h"]
    target = _target()
    g = torch.Generator().manual_seed(seed)
    n = 2000
    n_steps = int(round(40.0 / h))
    out = {"h": h}
    for method in ("ula", "mala"):
        x = target.sample(n, generator=torch.Generator().manual_seed(30_000 + seed))
        acc = []
        sim = core.EulerMaruyamaSimulator(core.LangevinSDE(1.0, target, analytic_score=True), g)
        for i in range(n_steps):
            if method == "ula":
                x = sim.step(x, torch.tensor(0.0), torch.tensor(h))
            else:
                x, a = core.mala_step(x, target, h, generator=g)
                acc.append(a.float().mean().item())
        k = torch.cdist(x, target.means).argmin(1)
        rms = torch.stack([(x[k == j] - target.means[j]).pow(2).mean() for j in range(target.nmodes)]).mean().sqrt()
        out[method] = {"rms": rms.item(), "accept": sum(acc) / len(acc) if acc else 1.0}
    return out


def _annealed(target, x, budget, levels, c, g, tau_max=10.0, tau_min=0.1):
    """NCSN-style annealed Langevin: geometric noise levels, step h_i = c (s^2 + tau_i^2), equal steps per level.

    levels = 0 means plain Langevin on the target with h = c s^2.
    """
    import torch

    s2 = target.covs[0, 0, 0].item()
    if levels == 0:
        taus = [0.0]
    else:
        taus = [tau_max * (tau_min / tau_max) ** (i / max(levels - 1, 1)) for i in range(levels)]
    per = budget // len(taus)
    for tau in taus:
        p = target.smoothed(1.0, tau * tau)
        h = c * (s2 + tau * tau)
        for _ in range(per):
            x = x + 0.5 * h * p.score_analytic(x) + math.sqrt(h) * torch.randn(x.shape, generator=g)
    return x


def run_annealed(job):
    torch = _setup()
    from lab1 import core
    from lab1.metrics import mmd_rbf, mode_occupancy, occupancy_tv

    seed, budget, levels = job["seed"], job["budget"], job["levels"]
    target = _weighted_target()
    g = torch.Generator().manual_seed(seed)
    n = 2000
    x0 = core.Gaussian(torch.zeros(2), 20 * torch.eye(2)).sample(n, generator=g)
    x = _annealed(target, x0, budget, levels, 0.2, g)
    ref = target.sample(n, generator=torch.Generator().manual_seed(40_000 + seed))
    return {"budget": budget, "levels": levels, "occ_tv": occupancy_tv(x, target.means, target.probs),
            "occupancy": mode_occupancy(x, target.means).tolist(), "mmd": mmd_rbf(x, ref),
            "samples": x[:600].tolist() if seed == 0 else None}


def _grid(kind, n, T, t_min=1e-3):
    if kind == "uniform":
        return [T * (1 - i / n) for i in range(n + 1)]
    # geometric in t down to t_min, then one step to 0: small steps where the score is sharp
    ts = [T * (t_min / T) ** (i / (n - 1)) for i in range(n)]
    return ts + [0.0]


def run_reverse_diffusion(job):
    """Diffusion in miniature: forward OU on a GMM, reverse with the exact score. Only discretisation error."""
    torch = _setup()
    from lab1 import core
    from lab1.metrics import mmd_rbf, mode_occupancy, occupancy_tv, sliced_w2

    seed, method, n_steps, grid = job["seed"], job["method"], job["n_steps"], job["grid"]
    target = _weighted_target()
    diff = core.OUDiffusion(target, theta=1.0, sigma=math.sqrt(2.0))
    g = torch.Generator().manual_seed(seed)
    n, T = 2000, 6.0
    x = torch.randn(n, 2, generator=g)  # p_T ~ N(0, D I) with D = 1; mean shift e^{-6} * 7.5 = 0.02
    x = diff.sample(x, _grid(grid, n_steps, T), method, generator=g)
    ref = target.sample(n, generator=torch.Generator().manual_seed(50_000 + seed))
    k = torch.cdist(x, target.means).argmin(1)
    rms = torch.stack([(x[k == j] - target.means[j]).pow(2).mean() for j in range(target.nmodes) if (k == j).sum() > 5]).mean().sqrt()
    return {"method": method, "n_steps": n_steps, "grid": grid,
            "nfe": 2 * n_steps if method == "ode_heun" else n_steps,
            "mmd": mmd_rbf(x, ref), "sw2": sliced_w2(x, ref), "occ_tv": occupancy_tv(x, target.means, target.probs),
            "occupancy": mode_occupancy(x, target.means).tolist(), "within_rms": rms.item(),
            "samples": x[:600].tolist() if seed == 0 and n_steps in (8, 64) else None}


# --------------------------------------------------------------------------- engineering


def run_score_cost(job):
    torch = _setup()

    target = _target()
    g = torch.Generator().manual_seed(0)
    rows = []
    for n in (100, 1000, 10000):
        x = torch.randn(n, 2, generator=g) * 8
        for name, fn in (("autograd", target.score), ("analytic", target.score_analytic)):
            fn(x)
            reps = 20 if n <= 1000 else 5
            t0 = time.perf_counter()
            for _ in range(reps):
                out = fn(x)
            ms = (time.perf_counter() - t0) / reps * 1000
            rows.append({"n": n, "method": name, "ms": ms})
        diff = (target.score(x) - target.score_analytic(x)).abs().max().item()
        rows.append({"n": n, "method": "max_abs_diff", "ms": diff})
    return {"rows": rows}


def run_ode_order(job):
    torch = _setup()
    from lab1 import core

    ode = core.LinearODE(2.0)
    x0 = torch.ones(1, 1, dtype=torch.float64)
    exact = math.exp(-2.0)
    rows = []
    for n in (2, 4, 8, 16, 32, 64, 128, 256, 512):
        ts = torch.linspace(0, 1, n + 1, dtype=torch.float64)
        rows.append({
            "n": n,
            "euler": abs(core.EulerSimulator(ode).simulate(x0, ts).item() - exact),
            "heun": abs(core.HeunSimulator(ode).simulate(x0, ts).item() - exact),
        })
    return {"rows": rows}


RUNNERS = {
    "brownian": run_brownian,
    "em_order": run_em_order,
    "ou_grid": run_ou_grid,
    "ou_stability": run_ou_stability,
    "langevin_sigma": run_langevin_sigma,
    "langevin_stepsize": run_langevin_stepsize,
    "metastability": run_metastability,
    "score_cost": run_score_cost,
    "ode_order": run_ode_order,
    "mala": run_mala,
    "annealed": run_annealed,
    "reverse_diffusion": run_reverse_diffusion,
}


def jobs():
    out = []
    for s in (0.25, 0.5, 1.0, 2.0, 4.0):
        out += [{"family": "brownian", "sigma": s, "seed": k, "name": f"brownian_s{s}_seed{k}"} for k in SEEDS[:3]]
    for kind in ("gbm", "ou"):
        out += [{"family": "em_order", "kind": kind, "seed": k, "name": f"em_{kind}_seed{k}"} for k in SEEDS]
    for sigma in (1.0, 2.0, 10.0):
        for d in (0.25, 1.0, 4.0):
            out += [{"family": "ou_grid", "sigma": sigma, "d": d, "seed": k, "name": f"ou_s{sigma}_d{d}_seed{k}"} for k in SEEDS[:3]]
    out += [{"family": "ou_stability", "seed": k, "name": f"ou_stab_seed{k}"} for k in SEEDS]
    for sigma in (0.3, 0.6, 1.0, 2.0, 3.0):
        out += [{"family": "langevin_sigma", "sigma": sigma, "seed": k, "name": f"lsig_{sigma}_seed{k}"} for k in SEEDS]
    for h in (0.005, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8):
        out += [{"family": "langevin_stepsize", "h": h, "seed": k, "name": f"lstep_{h}_seed{k}"} for k in SEEDS[:3]]
    for a in (1.0, 1.5, 2.0, 2.5, 3.0):
        out += [{"family": "metastability", "a": a, "seed": k, "name": f"meta_a{a}_seed{k}"} for k in SEEDS[:3]]
    out.append({"family": "score_cost", "name": "score_cost"})
    out.append({"family": "ode_order", "name": "ode_order"})
    for h in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6):
        out += [{"family": "mala", "h": h, "seed": k, "name": f"mala_h{h}_seed{k}"} for k in SEEDS[:3]]
    for budget in (100, 300, 1000, 3000, 10000):
        for levels in (0, 10):
            out += [{"family": "annealed", "budget": budget, "levels": levels, "seed": k,
                     "name": f"anneal_K{budget}_L{levels}_seed{k}"} for k in SEEDS[:3]]
    for levels in (1, 2, 3, 5, 20):
        out += [{"family": "annealed", "budget": 2000, "levels": levels, "seed": k,
                 "name": f"anneal_K2000_L{levels}_seed{k}"} for k in SEEDS[:3]]
    for method in ("sde", "ode_euler", "ode_heun"):
        for grid in ("uniform", "geometric"):
            for n_steps in (4, 8, 16, 32, 64, 128, 256):
                out += [{"family": "reverse_diffusion", "method": method, "grid": grid, "n_steps": n_steps, "seed": k,
                         "name": f"rev_{method}_{grid}_N{n_steps}_seed{k}"} for k in SEEDS[:3]]
    # Longest jobs first so the pool drains evenly.
    weight = {"metastability": 6, "em_order": 5, "langevin_sigma": 4, "langevin_stepsize": 3, "mala": 3}
    return sorted(out, key=lambda j: -weight.get(j["family"], 1))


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
            print(f"[{i:3d}/{len(todo)}] {name:32s} {s:7.1f}s", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
