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


WEIGHTS = (0.40, 0.25, 0.15, 0.12, 0.08)


def _weighted_target(core, torch):
    t = core.GaussianMixture.random_2D(nmodes=5, std=0.75, scale=15.0, seed=3.0)
    return core.GaussianMixture(t.means, t.covs, torch.tensor(WEIGHTS))


def _density_bg(ax, p, torch, lim=15):
    grid = torch.linspace(-lim, lim, 160)
    X, Y = torch.meshgrid(grid, grid, indexing="ij")
    logp = p.log_density(torch.stack([X.flatten(), Y.flatten()], 1)).view(160, 160).T
    ax.imshow(logp.clamp(min=-12), extent=[-lim, lim, -lim, lim], origin="lower", cmap="Blues", alpha=0.6)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def fig_mala():
    plt = _plt()
    by = defaultdict(list)
    for r in load("mala"):
        by[r["h"]].append(r)
    hs = sorted(by)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1))
    out = {}
    for m, mk, lab in (("ula", "o-", "ULA (no correction)"), ("mala", "s-", "MALA (Metropolis-adjusted)")):
        v = [ms(r[m]["rms"] for r in by[h]) for h in hs]
        axes[0].errorbar(hs, [a for a, _ in v], yerr=[b for _, b in v], fmt=mk, ms=4, capsize=2, label=lab)
        out[m] = {str(h): x[0] for h, x in zip(hs, v)}
    grid = [x / 1000 for x in range(40, 1700)]
    axes[0].plot(grid, [math.sqrt(0.5625 / (1 - h / 2.25)) for h in grid], "k--", lw=0.8, label="ULA theory")
    axes[0].axhline(0.75, color="k", ls=":", lw=0.8, label="true $s=0.75$")
    axes[0].set_xscale("log")
    axes[0].set(xlabel="step size $h$", ylabel="within-mode RMS", title="(a) MALA removes the step-size bias")
    axes[0].legend(fontsize=7)
    acc = [ms(r["mala"]["accept"] for r in by[h]) for h in hs]
    axes[1].errorbar(hs, [a for a, _ in acc], yerr=[b for _, b in acc], fmt="s-", color="C1", ms=4, capsize=2)
    axes[1].axhline(0.574, color="k", ls=":", lw=0.8)
    axes[1].text(0.06, 0.6, "0.574 (optimal in high dim)", fontsize=7)
    axes[1].set_xscale("log")
    axes[1].set(xlabel="step size $h$", ylabel="acceptance rate", title="(b) ...at the cost of rejections", ylim=(0.4, 1.02))
    save(fig, "fig11_mala")
    out["accept"] = {str(h): a for h, (a, _) in zip(hs, acc)}
    return {"mala": out}


def fig_annealed():
    plt = _plt()
    torch, core = _lab1()
    target = _weighted_target(core, torch)
    by = defaultdict(list)
    for r in load("annealed"):
        by[(r["budget"], r["levels"])].append(r)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    fig.subplots_adjust(hspace=0.35, wspace=0.35)
    axes = axes.flatten()
    budgets = sorted({b for b, l in by if l in (0, 10)})
    out = {"budget": {}, "levels": {}}
    for lv, mk, lab in ((0, "o-", "plain Langevin"), (10, "s-", "annealed, 10 levels")):
        v = [ms(r["occ_tv"] for r in by[(b, lv)]) for b in budgets]
        axes[0].errorbar(budgets, [a for a, _ in v], yerr=[s for _, s in v], fmt=mk, ms=4, capsize=2, label=lab)
        out["budget"][str(lv)] = {str(b): a for b, (a, _) in zip(budgets, v)}
    axes[0].set_xscale("log")
    axes[0].set(xlabel="total score evaluations", ylabel="TV(mode occupancy, weights)", title="(a) budget does not fix plain Langevin")
    axes[0].legend(fontsize=7)
    levels = [1, 2, 3, 5, 10, 20]
    tv = [ms(r["occ_tv"] for r in by[(2000, l)]) if (2000, l) in by else None for l in levels]
    levels = [l for l, x in zip(levels, tv) if x]
    tv = [x for x in tv if x]
    mmd = [ms(max(r["mmd"], 1e-4) for r in by[(2000, l)])[0] for l in levels]
    axes[1].errorbar(levels, [a for a, _ in tv], yerr=[s for _, s in tv], fmt="s-", ms=4, capsize=2, color="C1", label="TV")
    ax2 = axes[1].twinx()
    ax2.semilogy(levels, mmd, "^--", ms=4, color="C2", label=r"MMD$^2$")
    ax2.set_ylabel(r"MMD$^2$", color="C2")
    ax2.grid(False)
    axes[1].set_xscale("log")
    axes[1].set(xlabel="noise levels $L$ (2000 steps total)", ylabel="TV", title=r"(b) need enough levels, $\tau$: 10 $\to$ 0.1")
    out["levels"] = {str(l): a for l, (a, _) in zip(levels, tv)}
    K = 10000 if (10000, 0) in by else max(budgets)
    occ = {lab: [st.mean(r["occupancy"][j] for r in by[key]) for j in range(5)]
           for lab, key in (("plain", (K, 0)), ("annealed", (1000, 10)))}
    w = 0.27
    axes[2].bar([j - w for j in range(5)], WEIGHTS, w, color="k", alpha=0.6, label="true weight")
    axes[2].bar(range(5), occ["plain"], w, color="C0", label=f"plain, {K} steps")
    axes[2].bar([j + w for j in range(5)], occ["annealed"], w, color="C1", label="annealed, 1000 steps")
    axes[2].set_xticks(range(5))
    axes[2].set_xticklabels([f"mode {j}" for j in range(5)], fontsize=7)
    axes[2].set(ylabel="fraction of samples", title="(c) plain Langevin freezes the init's weights")
    axes[2].legend(fontsize=7)
    out["occupancy"] = occ
    for lab, key, c in (("plain", (K, 0), "C0"), ("annealed", (1000, 10), "C1")):
        s = next(r["samples"] for r in by[key] if r["samples"])
        s = torch.tensor(s)
        axes[3].scatter(s[:, 0], s[:, 1], s=2, c=c, alpha=0.5, label=lab)
    _density_bg(axes[3], target, torch, lim=12)
    axes[3].set_aspect("equal")
    axes[3].set_title(f"(d) final samples (plain {K} steps vs annealed 1000)", fontsize=9)
    axes[3].legend(fontsize=7, markerscale=4, loc="lower left")
    save(fig, "fig12_annealed")
    return {"annealed": out}


def fig_reverse_diffusion():
    plt = _plt()
    torch, core = _lab1()
    target = _weighted_target(core, torch)
    by = defaultdict(list)
    for r in load("reverse_diffusion"):
        by[(r["method"], r["grid"], r["n_steps"])].append(r)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2))
    fig.subplots_adjust(hspace=0.38)
    names = {"sde": "reverse SDE (EM)", "ode_euler": "PF-ODE Euler", "ode_heun": "PF-ODE Heun"}
    out = {}
    for ci, m in enumerate(("sde", "ode_euler", "ode_heun")):
        for grid, ls in (("uniform", "-"), ("geometric", "--")):
            ns = sorted(n for mm, gg, n in by if mm == m and gg == grid)
            nfe = [by[(m, grid, n)][0]["nfe"] for n in ns]
            for ax, key in ((axes[0, 0], "mmd"), (axes[0, 1], "occ_tv"), (axes[0, 2], "within_rms")):
                v = [ms((max(r[key], 1e-4) if key == "mmd" else r[key]) for r in by[(m, grid, n)])[0] for n in ns]
                ax.plot(nfe, v, ls, marker="o", ms=3, color=f"C{ci}", label=f"{names[m]}, {grid}" if key == "mmd" else None)
                out.setdefault(f"{m}_{grid}", {}).setdefault(key, dict(zip(map(str, nfe), v)))
    for ax, ttl, yl in ((axes[0, 0], r"(a) MMD$^2$ vs NFE", r"MMD$^2$"), (axes[0, 1], "(b) mode-weight TV vs NFE", "TV"),
                        (axes[0, 2], "(c) within-mode RMS (truth 0.75)", "RMS")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(xlabel="score evaluations (NFE)", ylabel=yl, title=ttl)
    axes[0, 2].axhline(0.75, color="k", ls=":", lw=0.8)
    axes[0, 0].legend(fontsize=6)
    for ci, m in enumerate(("sde", "ode_euler", "ode_heun")):
        ax = axes[1, ci]
        _density_bg(ax, target, torch)
        s = torch.tensor(next(r["samples"] for r in by[(m, "uniform", 8)] if r["samples"]))
        ax.scatter(s[:, 0], s[:, 1], s=2, c=f"C{ci}", alpha=0.6)
        r = by[(m, "uniform", 8)]
        ax.set_title(f"(d{ci + 1}) {names[m]}, 8 steps\nNFE {r[0]['nfe']}, "
                     f"MMD$^2$={ms(x['mmd'] for x in r)[0]:.3f}", fontsize=8)
    fig.suptitle(r"Diffusion in miniature: forward OU ($\theta=1,\sigma=\sqrt{2}$, $T=6$) on a weighted 5-mode GMM, reversed with the exact score",
                 fontsize=9)
    save(fig, "fig13_reverse_diffusion")
    return {"reverse_diffusion": out}


def fig_forward_marginals():
    """Where along t does the sampler decide the mode? Posterior entropy H(k | x_t) under the forward OU."""
    plt = _plt()
    torch, core = _lab1()
    target = _weighted_target(core, torch)
    diff = core.OUDiffusion(target)
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.8), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.5]})
    for ax, t in zip(axes[:4], (0.0, 1.0, 2.0, 3.5)):
        _density_bg(ax, diff.marginal(t), torch, lim=12)
        ax.set_title(f"$p_t$, $t={t}$", fontsize=8)
    g = torch.Generator().manual_seed(0)
    ts = [x / 20 for x in range(0, 121)]
    H, grad = [], []
    for t in ts:
        p = diff.marginal(t)
        x = p.sample(4000, generator=g)
        r = p.responsibilities(x).clamp_min(1e-12)
        H.append(float(-(r * r.log()).sum(1).mean()))
    ax = axes[4]
    ax.plot(ts, H, "C0-", label=r"$\mathbb{E}\,H(k\mid x_t)$")
    ax.axhline(-sum(w * math.log(w) for w in WEIGHTS), color="k", ls=":", lw=0.8, label="prior entropy")
    uni = [6 * (1 - i / 16) for i in range(17)]
    geo = [6 * (1e-3 / 6) ** (i / 15) for i in range(16)]
    lo = ts[next(i for i, h in enumerate(H) if h > 0.1 * H[-1])]
    hi = ts[next(i for i, h in enumerate(H) if h > 0.9 * H[-1])]
    n_uni = sum(lo <= t <= hi for t in uni)
    n_geo = sum(lo <= t <= hi for t in geo)
    ax.axvspan(lo, hi, color="C0", alpha=0.08)
    ax.plot(uni, [-0.12] * len(uni), "|", color="C2", ms=8, label=f"uniform, 16 steps ({n_uni} in band)")
    ax.plot(geo, [-0.26] * len(geo), "|", color="C3", ms=8, label=f"geometric, 16 steps ({n_geo} in band)")
    ax.set(xlabel="$t$ (0 = data)", ylabel="nats", ylim=(-0.4, 1.7),
           title=f"(e) mode chosen for $t\\in[{lo:.2f},{hi:.2f}]$ (10–90% of entropy)")
    ax.legend(fontsize=6, loc="center right")
    save(fig, "fig14_forward_marginals")
    i_half = next(i for i, h in enumerate(H) if h > 0.5 * H[-1])
    return {"forward_marginals": {"t_half_entropy": ts[i_half], "band": [lo, hi], "steps_in_band": {"uniform": n_uni, "geometric": n_geo}}}


def fig_score_err():
    """Shrinking the exact score: where the SDE stops beating the ODE."""
    rows = load("score_err")
    if not rows:
        return {}
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    out = {}
    for method, color, label in (("sde", "C0", "reverse SDE"), ("ode_euler", "C1", "PF-ODE Euler"),
                                 ("ode_heun", "C3", "PF-ODE Heun")):
        part = [r for r in rows if r["method"] == method]
        eps = sorted({r["eps"] for r in part})
        mmd = [ms(r["mmd"] for r in part if r["eps"] == e) for e in eps]
        sw = [ms(r["sw2"] for r in part if r["eps"] == e) for e in eps]
        axes[0].errorbar(eps, [a for a, _ in mmd], yerr=[b for _, b in mmd], fmt="o-", ms=4, capsize=2, color=color, label=label)
        axes[1].errorbar(eps, [a for a, _ in sw], yerr=[b for _, b in sw], fmt="o-", ms=4, capsize=2, color=color, label=label)
        out[method] = {str(e): {"mmd": mmd[i][0], "sw2": sw[i][0]} for i, e in enumerate(eps)}
    axes[0].set(xlabel="score shrinkage eps,  s hat = (1-eps) s", ylabel="MMD squared", title="(a) matched NFE = 32")
    axes[1].set(xlabel="score shrinkage eps", ylabel="sliced W2", title="(b) same runs")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig15_score_error")
    return {"score_err": out}


def fig_entropy_grid():
    rows = load("entropy_grid")
    if not rows:
        return {}
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    out = {}
    for ax, method, title in ((axes[0], "ode_heun", "(a) PF-ODE Heun"), (axes[1], "sde", "(b) reverse SDE")):
        part = [r for r in rows if r["method"] == method]
        steps = sorted({r["n_steps"] for r in part})
        width = 0.25
        for j, kind in enumerate(("uniform", "geometric", "entropy")):
            ys = [ms(r["mmd"] for r in part if r["n_steps"] == n and r["grid"] == kind) for n in steps]
            ax.bar([i + (j - 1) * width for i in range(len(steps))], [a for a, _ in ys], width, label=kind)
            out.setdefault(method, {})[kind] = {str(n): ys[i][0] for i, n in enumerate(steps)}
        ax.set_xticks(range(len(steps)))
        ax.set_xticklabels([str(n) for n in steps])
        ax.set(xlabel="steps", ylabel="MMD squared", title=title)
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig16_entropy_grid")
    return {"entropy_grid": out}


def fig_mala_dim():
    rows = load("mala_dim")
    if not rows:
        return {}
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    out = {}
    for i, d in enumerate(sorted({r["d"] for r in rows})):
        part = [r for r in rows if r["d"] == d]
        cs = sorted({r["c"] for r in part})
        acc = [ms(r["accept"] for r in part if r["c"] == c) for c in cs]
        ula = []
        for c in cs:
            vals = [r["ula_var"] for r in part if r["c"] == c and r["ula_var"] is not None]
            ula.append(ms(vals) if vals else (float("nan"), 0.0))
        axes[0].plot(cs, [a for a, _ in acc], "o-", ms=3, color=f"C{i}", label=f"d={d}")
        ok = [(c, u) for c, u in zip(cs, ula) if u[0] == u[0]]
        if ok:
            axes[1].plot([c for c, _ in ok], [u[0] for _, u in ok], "o-", ms=3, color=f"C{i}", label=f"d={d}")
        out[str(d)] = {str(c): {"accept": acc[j][0], "ula_var": ula[j][0]} for j, c in enumerate(cs)}
    axes[0].axhline(0.574, color="k", ls=":", lw=0.8, label="0.574")
    axes[0].set(xscale="log", xlabel="step-size constant c (h = c d^{-1/3})", ylabel="MALA acceptance",
                title="(a) acceptance across dimension")
    axes[1].axhline(1.0, color="k", ls=":", lw=0.8)
    axes[1].set(xscale="log", xlabel="c", ylabel="ULA sample variance (target 1)", title="(b) unadjusted Langevin")
    for ax in axes:
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig17_mala_dim")
    return {"mala_dim": out}


def fig_anneal_dim():
    rows = load("anneal_dim")
    if not rows:
        return {}
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    out = {}
    for i, d in enumerate(sorted({r["d"] for r in rows})):
        part = [r for r in rows if r["d"] == d]
        levels = sorted({r["levels"] for r in part})
        ys = [ms(r["occ_tv"] for r in part if r["levels"] == L) for L in levels]
        ratios = [next(r["ratio"] for r in part if r["levels"] == L) for L in levels]
        ax.errorbar(levels, [a for a, _ in ys], yerr=[b for _, b in ys], fmt="o-", ms=4, capsize=2, color=f"C{i}", label=f"d={d}")
        out[str(d)] = {str(L): {"tv": ys[j][0], "ratio": ratios[j]} for j, L in enumerate(levels)}
    ax.set(xlabel="noise levels (budget fixed at 2000 steps)", ylabel="mode-weight TV",
           title="annealed Langevin as dimension grows")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig18_anneal_dim")
    return {"anneal_dim": out}


def fig_noise_track():
    """Isotropic Gaussian factors by coordinate, so ||x||^2/d cannot see dimension. Budget and ladder can."""
    rows = [r for r in load("noise_track") if r.get("budget") in (40, 120)]
    if not rows:
        return {}
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    out = {}
    for ax, budget in zip(axes, (40, 120)):
        part = [r for r in rows if r["budget"] == budget]
        for i, d in enumerate(sorted({r["d"] for r in part})):
            sub = [r for r in part if r["d"] == d]
            levels = sorted({r["levels"] for r in sub})
            ys = [ms(r["radius"] for r in sub if r["levels"] == L) for L in levels]
            ax.plot(levels, [a for a, _ in ys], "o-", ms=4, color=f"C{i}", label=f"d={d}")
            out.setdefault(str(budget), {})[str(d)] = {str(L): ys[j][0] for j, L in enumerate(levels)}
        ax.axhline(1.0, color="k", ls=":", lw=0.8)
        ax.set(xlabel="noise levels", ylabel="mean ||x||^2 / d", title=f"budget {budget} steps")
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig19_noise_track")
    return {"noise_track": out}


FIGS = [fig_brownian, fig_ou, fig_orders, fig_stability, fig_langevin_snapshots,
        fig_langevin_convergence, fig_stepsize, fig_metastability, fig_score_cost, fig_noise_bug,
        fig_mala, fig_annealed, fig_reverse_diffusion, fig_forward_marginals,
        fig_score_err, fig_entropy_grid, fig_mala_dim, fig_anneal_dim, fig_noise_track]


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
