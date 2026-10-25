"""Lab 1 figures (PDF for LaTeX, PNG for README) and artifacts/summary.json.

    python make_figures.py
Each figure is rendered in its own process.
"""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "artifacts" / "raw"
PNG = ROOT / "artifacts" / "figures"
PDF = ROOT.parents[2] / "reports" / "lab1" / "figures"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 140, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.bbox": "tight", "mathtext.fontset": "cm",
    })
    return plt


def load(family):
    return [json.loads(p.read_text()) for p in sorted((RAW / family).glob("*.json"))]


def ms(v):
    v = list(v)
    return (st.mean(v), st.stdev(v)) if len(v) > 1 else (v[0], 0.0)


def save(fig, name):
    PNG.mkdir(parents=True, exist_ok=True)
    PDF.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG / f"{name}.png")
    fig.savefig(PDF / f"{name}.pdf")


def _lab1():
    sys.path.insert(0, str(ROOT))
    import torch

    torch.set_num_threads(1)
    from lab1 import core

    return torch, core


# --------------------------------------------------------------------------- figures


def fig_brownian():
    plt = _plt()
    torch, core = _lab1()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    ts = torch.linspace(0, 5, 501)
    for sigma, c in ((0.5, "C0"), (1.0, "C1"), (2.0, "C3")):
        g = torch.Generator().manual_seed(1)
        xs = core.EulerMaruyamaSimulator(core.BrownianMotion(sigma), g).simulate_with_trajectory(torch.zeros(12, 1), ts)[..., 0]
        for k in range(12):
            axes[0].plot(ts, xs[k], color=c, lw=0.6, alpha=0.6, label=rf"$\sigma={sigma}$" if k == 0 else None)
        axes[0].fill_between(ts, -2 * sigma * ts.sqrt(), 2 * sigma * ts.sqrt(), color=c, alpha=0.06)
    axes[0].set(xlabel="$t$", ylabel="$X_t$", title=r"(a) paths and $\pm2\sigma\sqrt{t}$ bands")
    axes[0].legend(fontsize=7)

    by = defaultdict(list)
    for r in load("brownian"):
        by[r["job"]["sigma"]].append(r)
    for i, (sigma, rs) in enumerate(sorted(by.items())):
        t = rs[0]["t"]
        v = [ms(r["var"][j] for r in rs)[0] for j in range(len(t))]
        axes[1].plot(t, v, color=f"C{i}", label=rf"$\sigma={sigma}$")
        axes[1].plot(t, [sigma**2 * x for x in t], color="k", ls=":", lw=0.8)
    axes[1].set_yscale("log")
    axes[1].set(xlabel="$t$", ylabel=r"$\mathrm{Var}[X_t]$", title=r"(b) empirical variance vs $\sigma^2 t$ (dotted)")
    axes[1].legend(fontsize=7, ncol=2)

    sig = sorted(by)
    qv = [ms(r["quadratic_variation_mean"] for r in by[s])[0] for s in sig]
    axes[2].loglog([s**2 * 5 for s in sig], qv, "o", ms=5, label="measured")
    lim = [0.2, 120]
    axes[2].loglog(lim, lim, "k:", lw=0.8, label="identity")
    axes[2].set(xlabel=r"$\sigma^2 T$", ylabel=r"$\sum_k (\Delta X_k)^2$", title="(c) quadratic variation")
    axes[2].legend(fontsize=7)
    save(fig, "fig01_brownian")
    return {"brownian": {str(s): {"var_T": ms(r["var"][-1] for r in by[s])[0], "theory": s**2 * 5,
                                  "qv": ms(r["quadratic_variation_mean"] for r in by[s])[0],
                                  "lag1_corr": ms(r["increment_lag1_corr"] for r in by[s])[0]} for s in sig}}


def fig_ou():
    plt = _plt()
    torch, core = _lab1()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    ts = torch.linspace(0, 10, 1001)
    x0 = torch.linspace(-10, 10, 10).view(-1, 1)
    for sigma, c in ((0.0, "C0"), (0.5, "C1"), (2.0, "C3")):
        g = torch.Generator().manual_seed(2)
        xs = core.EulerMaruyamaSimulator(core.OUProcess(0.25, sigma), g).simulate_with_trajectory(x0, ts)[..., 0]
        for k in range(10):
            axes[0].plot(ts, xs[k], color=c, lw=0.7, alpha=0.7, label=rf"$\sigma={sigma}$" if k == 0 else None)
    axes[0].set(xlabel="$t$", ylabel="$X_t$", title=r"(a) OU paths, $\theta=0.25$")
    axes[0].legend(fontsize=7)

    by = defaultdict(list)
    for r in load("ou_grid"):
        by[(r["job"]["sigma"], r["job"]["d"])].append(r)
    styles = {1.0: "-", 2.0: "--", 10.0: ":"}
    for di, d in enumerate((0.25, 1.0, 4.0)):
        for sigma in (1.0, 2.0, 10.0):
            rs = by[(sigma, d)]
            t = [x * sigma**2 for x in rs[0]["t"]]
            v = [ms(r["var"][j] for r in rs)[0] for j in range(len(t))]
            axes[1].plot(t, v, color=f"C{di}", ls=styles[sigma], lw=1.2,
                         label=rf"$D={d}$" if sigma == 1.0 else None)
        axes[1].axhline(d, color=f"C{di}", lw=0.6, alpha=0.6)
    axes[1].set_yscale("log")
    axes[1].set(xlabel=r"rescaled time $\sigma^2 t$", ylabel=r"$\mathrm{Var}[X_t]$",
                title=r"(b) equal $D$ collapse (style: $\sigma$=1,2,10)")
    axes[1].legend(fontsize=7)

    ds = (0.25, 1.0, 4.0)
    meas = [ms(r["final_var"] for s in (1.0, 2.0, 10.0) for r in by[(s, d)]) for d in ds]
    theory_T = [by[(1.0, d)][0]["theory_var"][-1] for d in ds]
    x = range(len(ds))
    axes[2].bar([i - 0.25 for i in x], ds, 0.25, label=r"stationary $D$")
    axes[2].bar(list(x), theory_T, 0.25, label=r"exact $\mathrm{Var}[X_T]$")
    axes[2].bar([i + 0.25 for i in x], [m for m, _ in meas], 0.25, yerr=[s for _, s in meas], label="measured")
    axes[2].set_xticks(list(x))
    axes[2].set_xticklabels([f"D={d}" for d in ds])
    axes[2].set(title=r"(c) $\mathrm{Var}$ at horizon $T=15/\sigma^2$")
    axes[2].legend(fontsize=7)
    save(fig, "fig02_ou")
    return {"ou_grid": {str(d): {"measured": meas[i][0], "exact_at_T": theory_T[i], "stationary": d} for i, d in enumerate(ds)}}


def fig_orders():
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    ode = load("ode_order")[0]["rows"]
    n = [r["n"] for r in ode]
    axes[0].loglog(n, [r["euler"] for r in ode], "o-", ms=3, label="Euler")
    axes[0].loglog(n, [r["heun"] for r in ode], "s-", ms=3, label="Heun")
    axes[0].loglog(n, [0.3 / k for k in n], "k:", lw=0.8, label=r"$\propto h$")
    axes[0].loglog(n, [0.3 / k**2 for k in n], "k--", lw=0.8, label=r"$\propto h^2$")
    axes[0].set(xlabel="steps", ylabel=r"$|X_1-e^{-2}|$", title=r"(a) ODE $\dot x=-2x$")
    axes[0].legend(fontsize=7)

    by = defaultdict(list)
    for r in load("em_order"):
        by[r["job"]["kind"]].append(r)
    slopes = {}
    for ax, kind, title in ((axes[1], "gbm", "(b) GBM, multiplicative noise"), (axes[2], "ou", "(c) OU, additive noise")):
        rs = by[kind]
        hs = [x["h"] for x in rs[0]["rows"]]
        for key, mk in (("strong", "o-"), ("weak", "s-")):
            m = [ms(r["rows"][i][key] for r in rs) for i in range(len(hs))]
            ax.errorbar(hs, [a for a, _ in m], yerr=[b for _, b in m], fmt=mk, ms=3, capsize=2, label=key)
            lx = [math.log(h) for h in hs]
            ly = [math.log(a) for a, _ in m]
            mx, my = st.mean(lx), st.mean(ly)
            slope = sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)
            slopes[f"{kind}_{key}"] = slope
        ref = by[kind][0]["rows"][0]["strong"]
        ax.loglog(hs, [ref * (h / hs[0]) ** 0.5 for h in hs], "k:", lw=0.8, label=r"$\propto h^{1/2}$")
        ax.loglog(hs, [ref * (h / hs[0]) for h in hs], "k--", lw=0.8, label=r"$\propto h$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(xlabel="$h$", ylabel="error", title=title)
        ax.legend(fontsize=7)
    save(fig, "fig03_orders")
    return {"orders": slopes}


def fig_stability():
    plt = _plt()
    rs = load("ou_stability")
    rows = rs[0]["rows"]
    th = [r["theta_h"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    meas = []
    for i, r in enumerate(rows):
        vals = [x["rows"][i]["var"] for x in rs]
        meas.append(ms(vals) if all(v is not None and v < 1e6 for v in vals) else None)
    stable = [(t, m) for t, m in zip(th, meas) if m is not None]
    ax.errorbar([t for t, _ in stable], [m[0] for _, m in stable], yerr=[m[1] for _, m in stable], fmt="o", ms=4, label="measured (5 seeds)")
    grid = [x / 100 for x in range(2, 199)]
    ax.plot(grid, [1 / (2 - g) for g in grid], "C1-", lw=1, label=r"discrete theory $\frac{\sigma^2 h}{1-(1-\theta h)^2}$")
    ax.axhline(0.5, color="k", ls=":", lw=0.8, label=r"continuous $\sigma^2/2\theta$")
    ax.axvspan(2, 2.25, color="C3", alpha=0.15)
    ax.text(2.02, 3, "diverges\n" + r"($|1-\theta h|>1$)", fontsize=7, color="C3")
    ax.set_yscale("log")
    ax.set_xlim(0, 2.25)
    ax.set(xlabel=r"$\theta h$", ylabel="stationary variance", title=r"Euler–Maruyama on OU ($\theta=\sigma=1$)")
    ax.legend(fontsize=7, loc="upper left")
    save(fig, "fig04_ou_stability")
    out = {str(t): (m[0] if m else None) for t, m in zip(th, meas)}
    return {"ou_stability": out}


def fig_langevin_snapshots():
    plt = _plt()
    torch, core = _lab1()
    target = core.GaussianMixture.random_2D(nmodes=5, std=0.75, scale=15.0, seed=3.0)
    source = core.Gaussian(torch.zeros(2), 20 * torch.eye(2))
    grid = torch.linspace(-15, 15, 200)
    X, Y = torch.meshgrid(grid, grid, indexing="ij")
    logp = target.log_density(torch.stack([X.flatten(), Y.flatten()], 1)).view(200, 200).T
    times = (0.0, 0.5, 1.67, 5.0)
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    for row, sigma in enumerate((0.6, 2.0)):
        g = torch.Generator().manual_seed(0)
        x0 = source.sample(1000, generator=g)
        ts = torch.linspace(0, 5, 1001)
        xs = core.EulerMaruyamaSimulator(core.LangevinSDE(sigma, target, analytic_score=True), g).simulate_with_trajectory(x0, ts)
        for col, t in enumerate(times):
            ax = axes[row, col]
            ax.imshow(logp.clamp(min=-15), extent=[-15, 15, -15, 15], origin="lower", cmap="Blues", alpha=0.6)
            k = int(round(t / 5 * 1000))
            ax.scatter(xs[:, k, 0], xs[:, k, 1], s=2, c="k", alpha=0.6)
            ax.set_xlim(-15, 15)
            ax.set_ylim(-15, 15)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(rf"$\sigma={sigma}$, $t={t}$", fontsize=8)
    fig.suptitle("Langevin dynamics on the notebook's 5-mode mixture (source $N(0,20I)$, $h=0.005$)", fontsize=9)
    save(fig, "fig05_langevin_snapshots")
    return {}


def fig_langevin_convergence():
    plt = _plt()
    by = defaultdict(list)
    for r in load("langevin_sigma"):
        by[r["sigma"]].append(r)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    out = {}
    for i, (sigma, rs) in enumerate(sorted(by.items())):
        t = [x["t"] for x in rs[0]["rows"]]
        mmd = [ms(r["rows"][j]["mmd"] for r in rs) for j in range(len(t))]
        tv = [ms(r["rows"][j]["occ_tv"] for r in rs)[0] for j in range(len(t))]
        m = [max(a, 1e-4) for a, _ in mmd]
        axes[0].plot(t, m, color=f"C{i}", label=rf"$\sigma={sigma}$")
        axes[1].plot([x * sigma**2 for x in t], m, color=f"C{i}")
        axes[2].plot(t, tv, color=f"C{i}")
        out[str(sigma)] = {"mmd_T": mmd[-1][0], "occ_tv_T": tv[-1]}
    for ax in axes[:2]:
        ax.set_yscale("log")
    axes[0].set(xlabel="$t$", ylabel=r"MMD$^2$ to target", title="(a) wall-clock time")
    axes[1].set(xlabel=r"$\sigma^2 t$", title=r"(b) rescaled time: curves collapse")
    axes[1].set_xscale("log")
    axes[2].set(xlabel="$t$", ylabel="TV(mode occupancy, true weights)", title="(c) weights stop improving")
    axes[0].legend(fontsize=7, loc="upper right")
    save(fig, "fig06_langevin_convergence")
    return {"langevin_sigma": out}


def fig_stepsize():
    plt = _plt()
    by = defaultdict(list)
    for r in load("langevin_stepsize"):
        by[r["h"]].append(r)
    hs = sorted(by)
    meas = [ms(r["within_mode_rms"] for r in by[h]) for h in hs]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.errorbar(hs, [m for m, _ in meas], yerr=[s for _, s in meas], fmt="o", ms=4, capsize=2, label="measured (3 seeds)")
    grid = [x / 1000 for x in range(3, 900)]
    ax.plot(grid, [math.sqrt(0.5625 / (1 - h / 2.25)) for h in grid], "C1-", lw=1, label=r"theory $s/\sqrt{1-h\sigma^2/4s^2}$")
    ax.axhline(0.75, color="k", ls=":", lw=0.8, label="true $s=0.75$")
    ax.set_xscale("log")
    ax.set(xlabel="step size $h$ ($\\sigma=1$)", ylabel="within-mode RMS",
           title="Unadjusted Langevin bias (start at target, run $\\sigma^2T=40$)")
    ax.legend(fontsize=7)
    save(fig, "fig07_ula_bias")
    return {"ula": {str(h): {"rms": m[0], "theory": math.sqrt(0.5625 / (1 - h / 2.25))} for h, m in zip(hs, meas)}}


def fig_metastability():
    plt = _plt()
    by = defaultdict(list)
    for r in load("metastability"):
        by[r["a"]].append(r)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    rates = {}
    for i, (a, rs) in enumerate(sorted(by.items())):
        t = [x["t"] for x in rs[0]["rows"]]
        f = [ms(r["rows"][j]["right_frac"] for r in rs)[0] for j in range(len(t))]
        axes[0].plot(t, f, color=f"C{i}", label=f"a={a}")
        ks = []
        for r in rs:
            pts = [(x["t"], x["right_frac"]) for x in r["rows"] if 0 < x["t"] and x["right_frac"] < 0.45]
            num = sum(tt * -math.log(1 - 2 * fr) for tt, fr in pts)
            den = sum(tt * tt for tt, _ in pts)
            ks.append(num / den / 2)
        rates[a] = ms(ks)
    axes[0].axhline(0.5, color="k", ls=":", lw=0.8)
    axes[0].set_xscale("log")
    axes[0].set(xlabel="$t$", ylabel="fraction in right mode", title=r"(a) all samples start in the left mode $(-a,0)$")
    axes[0].legend(fontsize=7)
    a2 = [a * a for a in sorted(rates)]
    tau = [1 / rates[a][0] for a in sorted(rates)]
    axes[1].semilogy(a2, tau, "o", ms=5, label="escape time $1/k$")
    lx, ly = a2, [math.log(x) for x in tau]
    mx, my = st.mean(lx), st.mean(ly)
    slope = sum((x - mx) * (y - my) for x, y in zip(lx, ly)) / sum((x - mx) ** 2 for x in lx)
    axes[1].semilogy(a2, [math.exp(my + slope * (x - mx)) for x in a2], "C1-", lw=1, label=f"fit slope {slope:.2f}")
    axes[1].semilogy(a2, [math.exp(my + 0.5 * (x - mx)) for x in a2], "k:", lw=0.8, label="Kramers: slope 1/2")
    axes[1].set(xlabel="$a^2$ (barrier $\\Delta U\\approx a^2/2$)", ylabel="escape time", title="(b) Arrhenius / Kramers scaling")
    axes[1].legend(fontsize=7)
    save(fig, "fig08_metastability")
    return {"metastability": {"slope_log_tau_vs_a2": slope, "tau": {str(a): 1 / rates[a][0] for a in sorted(rates)}}}


def fig_score_cost():
    plt = _plt()
    rows = load("score_cost")[0]["rows"]
    ns = sorted({r["n"] for r in rows})
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    w = 0.35
    for j, (m, c) in enumerate((("autograd", "C0"), ("analytic", "C1"))):
        v = [next(r["ms"] for r in rows if r["n"] == n and r["method"] == m) for n in ns]
        ax.bar([i + (j - 0.5) * w for i in range(len(ns))], v, w, color=c, label="vmap(jacrev(log p))" if m == "autograd" else r"closed form $\sum_k r_k \Sigma_k^{-1}(\mu_k-x)$")
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([f"batch {n}" for n in ns])
    ax.set_yscale("log")
    ax.set(ylabel="ms per score call (1 thread)", title="Score of a 5-mode GMM")
    ax.legend(fontsize=7)
    save(fig, "fig09_score_cost")
    out = {}
    for n in ns:
        a = next(r["ms"] for r in rows if r["n"] == n and r["method"] == "autograd")
        b = next(r["ms"] for r in rows if r["n"] == n and r["method"] == "analytic")
        d = next(r["ms"] for r in rows if r["n"] == n and r["method"] == "max_abs_diff")
        out[str(n)] = {"autograd_ms": a, "analytic_ms": b, "speedup": a / b, "max_abs_diff": d}
    return {"score_cost": out}


def fig_noise_bug():
    """Why sqrt(h): Brownian motion simulated with h-scaled noise collapses as h -> 0."""
    plt = _plt()
    torch, core = _lab1()

    class WrongEM(core.Simulator):
        def __init__(self, sde, g):
            self.sde, self.g = sde, g

        def step(self, xt, t, h):
            z = torch.randn(xt.shape, generator=self.g)
            return xt + h * self.sde.drift_coefficient(xt, t) + h * self.sde.diffusion_coefficient(xt, t) * z

    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    ns = (10, 30, 100, 300, 1000, 3000)
    out = {}
    for name, cls, mk in (("sqrt(h) (correct)", core.EulerMaruyamaSimulator, "o-"), ("h (bug)", WrongEM, "s-")):
        vals = []
        for n in ns:
            g = torch.Generator().manual_seed(0)
            sim = cls(core.BrownianMotion(1.0), g)
            x = sim.simulate(torch.zeros(4000, 1), torch.linspace(0, 1, n + 1))
            vals.append(x.var().item())
        ax.loglog([1 / n for n in ns], vals, mk, ms=4, label=f"noise $\\times$ {name}")
        out[name] = dict(zip(map(str, ns), vals))
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.set(xlabel="$h$", ylabel=r"$\mathrm{Var}[X_1]$ (truth 1)", title=r"Brownian motion: $\sqrt{h}$ vs $h$ noise scaling")
    ax.legend(fontsize=7)
    save(fig, "fig10_noise_scaling_bug")
    return {"noise_bug": out}


FIGS = [fig_brownian, fig_ou, fig_orders, fig_stability, fig_langevin_snapshots,
        fig_langevin_convergence, fig_stepsize, fig_metastability, fig_score_cost, fig_noise_bug]


def _run(i):
    return FIGS[i]()


def main():
    summary = {}
    with ProcessPoolExecutor(8) as pool:
        for part in pool.map(_run, range(len(FIGS))):
            summary.update(part)
    (ROOT / "artifacts" / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {len(FIGS)} figures to {PNG} and {PDF}")
    print(json.dumps(summary, indent=1)[:4000])


if __name__ == "__main__":
    main()
