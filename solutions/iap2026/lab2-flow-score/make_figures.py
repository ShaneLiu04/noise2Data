"""Lab 2 figures (PDF for LaTeX, PNG for README) and artifacts/summary.json. One process per figure.

    python make_figures.py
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
PDF = ROOT.parents[2] / "reports" / "lab2" / "figures"
SCHED_C = {"sqrt": "C0", "linear": "C1", "cosine": "C2"}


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


def _lab2():
    sys.path.insert(0, str(ROOT))
    import torch

    torch.set_num_threads(1)
    from lab2 import core

    return torch, core


def load(family):
    return [json.loads(p.read_text()) for p in sorted((RAW / family).glob("*.json"))]


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return (float("nan"), 0.0)
    return (st.mean(v), st.stdev(v)) if len(v) > 1 else (v[0], 0.0)


def save(fig, name):
    PNG.mkdir(parents=True, exist_ok=True)
    PDF.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG / f"{name}.png")
    fig.savefig(PDF / f"{name}.pdf")


def _clean(ax, lim):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.grid(False)


def _density(ax, logp_fn, torch, lim, cmap="Blues"):
    grid = torch.linspace(-lim, lim, 160)
    X, Y = torch.meshgrid(grid, grid, indexing="ij")
    v = logp_fn(torch.stack([X.flatten(), Y.flatten()], 1)).view(160, 160).T
    ax.imshow(v.clamp(min=v.max() - 12), extent=[-lim, lim, -lim, lim], origin="lower", cmap=cmap, alpha=0.5)


def _sw2_floor(torch, core, n):
    """Sliced W2 between two independent checkerboard samples of size n against the fixed eval reference."""
    from lab2.metrics import sliced_w2

    data = core.Checkerboard()
    ref = data.sample(4000, generator=torch.Generator().manual_seed(4242))[:n]
    return st.mean(sliced_w2(data.sample(n, generator=torch.Generator().manual_seed(s)), ref) for s in range(10))


# --------------------------------------------------------------------------- figures


def fig_paths():
    plt = _plt()
    torch, core = _lab2()
    gmm = core.GaussianMixture.symmetric_2D(5, 1.0, 10.0)
    path = core.GaussianPath(gmm, core.SqrtSchedule())
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8))
    lim = 14
    z = gmm.means[1:2]
    g = torch.Generator().manual_seed(0)
    ax = axes[0, 0]
    _density(ax, gmm.log_density, torch, lim)
    for i, tv in enumerate((0.0, 0.25, 0.5, 0.75, 0.95)):
        xs = path.sample_conditional(z.expand(400, 2), torch.full((400, 1), tv), g)
        ax.scatter(xs[:, 0], xs[:, 1], s=2, alpha=0.5, color=f"C{i}", label=f"t={tv}")
    ax.scatter(z[:, 0], z[:, 1], marker="*", s=120, color="r", zorder=5)
    ax.set_title(r"(a) conditional path $p_t(x|z)$", fontsize=9)
    ax.legend(fontsize=6, markerscale=3, loc="lower left")
    _clean(ax, lim)
    cond = lambda x, t: path.conditional_velocity(x, z.expand(len(x), 2), t)  # noqa: E731
    x0 = torch.randn(40, 2, generator=g)
    for ax, title, kind in ((axes[0, 1], r"(b) conditional ODE", "ode"),
                            (axes[0, 2], r"(c) conditional SDE, $\sigma=2.5$ const", "const"),
                            (axes[0, 3], r"(d) conditional SDE, $\sigma_t=2.5\beta_t$", "beta")):
        _density(ax, gmm.log_density, torch, lim)
        n = 300
        ts = torch.linspace(0, 1, n + 1)
        x = x0.clone()
        traj = [x]
        for i in range(n):
            tt = torch.full((len(x), 1), ts[i].item())
            h = (ts[i + 1] - ts[i]).item()
            if kind == "ode":
                x = x + h * cond(x, tt)
            else:
                sig = 2.5 * (path.s.beta(tt) if kind == "beta" else torch.ones_like(tt))
                drift = cond(x, tt) + 0.5 * sig**2 * path.conditional_score(x, z.expand(len(x), 2), tt)
                x = x + h * drift + sig * math.sqrt(h) * torch.randn(x.shape, generator=g)
            traj.append(x.clamp(-50, 50))
        traj = torch.stack(traj, 1)
        for k in range(len(x0)):
            ax.plot(traj[k, :, 0], traj[k, :, 1], lw=0.5, color="k", alpha=0.5)
        ax.scatter(traj[:, -1, 0], traj[:, -1, 1], s=6, color="C3", zorder=4)
        ax.scatter(z[:, 0], z[:, 1], marker="*", s=120, color="r", zorder=5)
        spread = (traj[:, -1] - z).norm(dim=1).median().item()
        ax.set_title(f"{title}\nmedian |X_1 - z| = {spread:.2g}", fontsize=8)
        _clean(ax, lim)
    for j, tv in enumerate((0.0, 0.5, 0.8, 1.0)):
        ax = axes[1, j]
        xs = path.sample_conditional(gmm.sample(3000, generator=g), torch.full((3000, 1), tv), g)
        ax.scatter(xs[:, 0], xs[:, 1], s=1, alpha=0.4, color="C0")
        ax.set_title(f"marginal $p_t$, t={tv}", fontsize=8)
        _clean(ax, lim)
    fig.suptitle(r"Gaussian path $\alpha_t=t,\ \beta_t=\sqrt{1-t}$ on the notebook's 5-mode GMM", fontsize=10)
    save(fig, "fig01_paths")
    return {}


def fig_loss_decomp():
    plt = _plt()
    rs = load("fm_sm")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    out = {}
    for ax, name, title in ((axes[0], "flow", "(a) flow matching"), (axes[1], "score", "(b) score matching (unweighted)")):
        steps = [r["step"] for r in rs[0]["curves"][name]]
        loss = [ms(r["curves"][name][i]["loss"] for r in rs)[0] for i in range(len(steps))]
        err = [ms(r["curves"][name][i]["err"] for r in rs)[0] for i in range(len(steps))]
        floor = ms(r["floor"][name] for r in rs)[0]
        ax.plot(steps, loss, "C0-", label=r"conditional loss $\mathcal{L}$ (eval set)")
        ax.axhline(floor, color="C2", ls="--", lw=1, label=f"floor (θ-independent) = {floor:.3g}")
        ax.plot(steps, err, "C3-", lw=2.2, alpha=0.6, label=r"true error $\mathbb{E}\|f_\theta-f_t\|^2$")
        ax.plot(steps, [l - floor for l in loss], "k:", lw=1.2, label=r"$\mathcal{L}$ − floor")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set(xlabel="training step", title=title)
        ax.legend(fontsize=6.5, loc="center right")
        gap = [abs(l - floor - e) / l for l, e in zip(loss, err)]
        out[name] = {"floor": floor, "final_loss": loss[-1], "final_err": err[-1], "max_rel_gap": max(gap),
                     "err_fraction_of_loss": err[-1] / loss[-1]}
    for name, c, lab in (("score", "C0", "unweighted"), ("score_beta2", "C1", r"$\beta_t^2$-weighted")):
        v = rs[0]["train_loss"][name]
        k = max(len(v) // 300, 1)
        axes[2].plot(range(0, len(v) * (6000 // len(v)), 6000 // len(v)), v, color=c, lw=0.6, label=lab)
        arr = sorted(v[len(v) // 2:])
        out[f"{name}_train_cv"] = st.pstdev(arr) / st.mean(arr)
    axes[2].set_yscale("log")
    axes[2].set(xlabel="training step", ylabel="minibatch loss", title="(c) score-matching loss is spiky without weighting")
    axes[2].legend(fontsize=7)
    save(fig, "fig02_loss_decomposition")
    return {"loss_decomposition": out}


def fig_per_t():
    plt = _plt()
    rs = load("fm_sm")
    ts = [r["t"] for r in rs[0]["per_t"]]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    out = {}
    for key, c, lab in (("score", "C0", r"$s^\theta$, CSM unweighted"), ("score_beta2", "C1", r"$s^\theta$, CSM $\beta_t^2$-weighted"),
                        ("from_flow", "C2", r"$\tilde s^\theta$ converted from $u^\theta$"), ("flow", "C3", r"$u^\theta$ (velocity, for reference)")):
        m = [ms(r["per_t"][i][key] for r in rs) for i in range(len(ts))]
        ax.errorbar(ts, [a for a, _ in m], yerr=[b for _, b in m], fmt="o-", ms=3, capsize=2, color=c, label=lab)
        out[key] = dict(zip(map(str, ts), [a for a, _ in m]))
    ax.set_yscale("log")
    ax.annotate(r"$\|u_t\|\approx0.013$ at $t=0.01$:" "\n" r"$\dot\alpha\,\mathbb{E}[z|x]$ and $\frac{\dot\beta}{\beta}x$ cancel",
                xy=(0.01, 30), xytext=(0.12, 8), fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.set(xlabel="$t$ (0 = noise, 1 = data)", ylabel="relative error vs exact", title="Learned score / velocity vs closed form (3 seeds)")
    ax.legend(fontsize=7)
    save(fig, "fig03_per_t_error")
    return {"per_t": out}


def fig_score_fields():
    """Quiver plots like the notebook's Problem 3.3, plus the exact marginal score."""
    plt = _plt()
    torch, core = _lab2()
    torch.manual_seed(0)
    gmm = core.GaussianMixture.symmetric_2D(5, 1.0, 10.0)
    path = core.GaussianPath(gmm, core.SqrtSchedule())
    g = torch.Generator().manual_seed(0)
    flow, score = core.MLPField(2), core.MLPField(2)
    core.train(flow, lambda: core.cfm_loss(flow, path, 1000, g), 4000)
    core.train(score, lambda: core.csm_loss(score, path, 1000, g), 4000)
    lim = 15
    grid = torch.linspace(-lim, lim, 21)
    X, Y = torch.meshgrid(grid, grid, indexing="ij")
    xy = torch.stack([X.flatten(), Y.flatten()], 1)
    rows = (("exact $\\nabla\\log p_t$", lambda x, t: path.marginal_score(x, t)),
            ("score matching $s^\\theta$", lambda x, t: score(x, t)),
            ("from flow $\\tilde s^\\theta$", lambda x, t: path.score_from_velocity(flow(x, t), x, t)))
    ts = (0.1, 0.5, 0.9, 0.99)
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.4))
    with torch.no_grad():
        for i, (lab, f) in enumerate(rows):
            for j, tv in enumerate(ts):
                ax = axes[i, j]
                tt = torch.full((len(xy), 1), tv)
                v = f(xy, tt)
                n = v.norm(dim=1, keepdim=True).clamp_min(1e-6)
                ax.quiver(xy[:, 0], xy[:, 1], (v / n)[:, 0], (v / n)[:, 1], n[:, 0].log(), cmap="viridis", scale=30, width=0.004)
                a = path.s.alpha(torch.tensor(tv)).item()
                ax.scatter(a * gmm.means[:, 0], a * gmm.means[:, 1], s=20, c="r", marker="x")
                _clean(ax, lim)
                if i == 0:
                    ax.set_title(f"t = {tv}", fontsize=9)
                if j == 0:
                    ax.set_ylabel(lab, fontsize=9)
    fig.suptitle("Score fields (arrow = direction, colour = log magnitude; red x = mode centres $\\alpha_t\\mu_k$)", fontsize=9)
    save(fig, "fig04_score_fields")
    return {}


def fig_sde():
    plt = _plt()
    torch, core = _lab2()
    rs = load("fm_sm")
    rows = defaultdict(list)
    for r in rs:
        for x in r["sde"]:
            rows[(x["field"], x["steps"], x["sigma"], x["sched"], x["noise"])].append(x)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.4))
    fig.subplots_adjust(hspace=0.3, wspace=0.32)
    sigmas = (0.0, 0.5, 1.0, 2.0, 3.0)
    out = {"mmd": {}, "finite": {}}
    for fi, (field, ls) in enumerate((("learned", "-"), ("exact", "--"))):
        for si, n in enumerate((100, 300, 1000)):
            m = [ms(x["mmd"] for x in rows[(field, n, s, "const", "gaussian")])[0] for s in sigmas]
            axes[0, 0].plot(sigmas, [max(v, 1e-4) for v in m], ls, marker="o", ms=3, color=f"C{si}",
                            label=f"{field}, {n} steps")
            out["mmd"][f"{field}_{n}_const"] = dict(zip(map(str, sigmas), m))
    axes[0, 0].set_yscale("log")
    axes[0, 0].set(xlabel=r"$\sigma$ (constant)", ylabel=r"MMD$^2$ to $p_{data}$", title=r"(a) SDE sampling vs $\sigma$")
    axes[0, 0].set_ylim(1e-4, 8e-2)
    axes[0, 0].legend(fontsize=6, ncol=2, loc="upper left")
    from lab2.metrics import mmd_rbf

    gmm = core.GaussianMixture.symmetric_2D(5, 1.0, 10.0)
    path = core.GaussianPath(gmm, core.SqrtSchedule())
    gf = torch.Generator().manual_seed(123)
    floor = st.mean(abs(mmd_rbf(gmm.sample(2000, generator=gf), gmm.sample(2000, generator=gf))) for _ in range(20))
    out["mmd_noise_floor"] = floor
    for field, ls in (("learned", "-"), ("exact", "--")):
        for sched, c in (("const", "C3"), ("beta", "C2")):
            m = [ms(x["mmd"] for x in rows[(field, 300, s, sched if s > 0 else "const", "gaussian")])[0] for s in sigmas]
            axes[0, 1].plot(sigmas, [max(v, 1e-4) for v in m], ls, marker="o", ms=3, color=c,
                            label=f"{field}, " + (r"$\sigma_t=\sigma$" if sched == "const" else r"$\sigma_t=\sigma\beta_t$"))
            out["mmd"][f"{field}_300_{sched}"] = dict(zip(map(str, sigmas), m))
    for ax in axes[0, :2]:
        ax.axhspan(1e-4, floor, color="0.85", zorder=0, label="2000-sample noise floor")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_ylim(1e-4, 8e-2)
    axes[0, 1].set(xlabel=r"$\sigma$", ylabel=r"MMD$^2$", title=r"(b) 300 steps: constant $\sigma$ vs $\sigma\beta_t$")
    axes[0, 1].legend(fontsize=6, ncol=2, loc="upper left")
    for field, noise in (("learned", "gaussian"), ("learned", "product"), ("exact", "gaussian"), ("exact", "product")):
        out["mmd"][f"bug_{field}_{noise}"] = dict(zip(("1.0", "2.0", "3.0"),
                                                      [ms(x["mmd"] for x in rows[(field, 300, s, "const", noise)])[0] for s in (1.0, 2.0, 3.0)]))
    bug_steps = (5, 10, 20, 50, 300)
    out["bug_vs_steps"] = {}
    with torch.no_grad():
        for noise, c, lab in (("gaussian", "C0", r"$\epsilon=z$ (correct)"), ("product", "C3", r"$\epsilon=z_1 z_2$ (starter bug)")):
            m = []
            for n in bug_steps:
                vals = []
                for seed in range(3):
                    gs = torch.Generator().manual_seed(1000 + seed)
                    xs = core.sample_sde(path.marginal_velocity, path.marginal_score, torch.randn(2000, 2, generator=gs), n, 2.0,
                                         generator=gs, noise=noise)
                    vals.append(mmd_rbf(xs, gmm.sample(2000, generator=gs)))
                m.append(ms(vals))
            axes[0, 2].errorbar(bug_steps, [max(a, 1e-4) for a, _ in m], yerr=[b for _, b in m], fmt="o-", ms=3, capsize=2, color=c, label=lab)
            out["bug_vs_steps"][noise] = dict(zip(map(str, bug_steps), [a for a, _ in m]))
    axes[0, 2].axhspan(1e-4, floor, color="0.85", zorder=0, label="noise floor")
    axes[0, 2].set(xscale="log", yscale="log", xlabel="SDE steps", ylabel=r"MMD$^2$",
                   title=r"(c) double-noise bug, exact field, $\sigma=2$")
    axes[0, 2].legend(fontsize=6.5)
    samples = rs[[r["job"]["seed"] for r in rs].index(0)]["samples"]
    for ax, key, title in ((axes[1, 0], "ode", "learned ODE (σ=0)"), (axes[1, 1], "sde2", "learned SDE, σ=2"),
                           (axes[1, 2], "sde2_bug", "learned SDE, σ=2, starter z1·z2 noise")):
        s = torch.tensor(samples[key])
        _density(ax, gmm.log_density, torch, 15)
        s = s[torch.isfinite(s).all(1)]
        ax.scatter(s[:, 0], s[:, 1], s=1.5, color="k", alpha=0.5)
        ax.set_title(title, fontsize=9)
        _clean(ax, 15)
    save(fig, "fig05_sde_sampling")
    alt = {k: ms(x["mmd"] for x in rows[(k, 300, 2.0, "const", "gaussian")])[0] for k in ("learned", "learned_score_beta2", "learned_from_flow", "exact")}
    out["score_source_sigma2"] = alt
    return {"sde": out}


def fig_schedules():
    plt = _plt()
    torch, core = _lab2()
    by = defaultdict(list)
    for r in load("paths"):
        by[r["job"]["schedule"]].append(r)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4))
    fig.subplots_adjust(hspace=0.3)
    out = {}
    for sch, rs in by.items():
        steps = [x["steps"] for x in rs[0]["rows"]]
        for ax, key in ((axes[0, 0], "sw2"), (axes[0, 1], "precision")):
            m = [ms(r["rows"][i][key] for r in rs) for i in range(len(steps))]
            ax.errorbar(steps, [a for a, _ in m], yerr=[b for _, b in m], fmt="o-", ms=3, capsize=2, color=SCHED_C[sch], label=sch)
            out.setdefault(sch, {})[key] = dict(zip(map(str, steps), [a for a, _ in m]))
        out[sch]["straightness"] = ms(r["straightness"] for r in rs)[0]
        out[sch]["final_loss"] = ms(r["final_loss"] for r in rs)[0]
        tg = rs[0]["target"]
        axes[0, 2].plot([x["t"] for x in tg], [ms(r["target"][i]["target_rms"] for r in rs)[0] for i in range(len(tg))],
                            "o-", ms=3, color=SCHED_C[sch], label=f"{sch} (straightness {out[sch]['straightness']:.3f})")
        out[sch]["target_rms"] = {str(x["t"]): ms(r["target"][i]["target_rms"] for r in rs)[0] for i, x in enumerate(tg)}
    for ax in axes[0, :2]:
        ax.set_xscale("log")
        ax.set_xlabel("Euler steps")
        ax.legend(fontsize=7)
    out["sw2_floor"] = _sw2_floor(torch, core, 4000)
    axes[0, 0].axhline(out["sw2_floor"], color="0.5", ls=":", lw=1, label="noise floor (data vs data)")
    axes[0, 0].legend(fontsize=7)
    axes[0, 0].set(ylabel="sliced W2 (lower is better)", title="(a) quality vs steps", yscale="log")
    axes[0, 1].set(ylabel="fraction on black squares", title="(b) precision vs steps")
    axes[0, 1].axhline(1.0, color="k", ls=":", lw=0.8)
    axes[0, 2].set(xlabel="$t$", ylabel=r"RMS of $u_t(x|z)$", title="(c) regression target size")
    axes[0, 2].legend(fontsize=6.5)
    for j, sch in enumerate(("sqrt", "linear", "cosine")):
        r0 = next(r for r in by[sch] if r["samples"])
        s = torch.tensor(r0["samples"]["8"])
        ax = axes[1, j]
        ax.scatter(s[:, 0], s[:, 1], s=1.5, alpha=0.5, color=SCHED_C[sch])
        tr = torch.tensor(r0["traj"])
        for k in range(15):
            ax.plot(tr[k, :, 0], tr[k, :, 1], color="k", lw=0.6, alpha=0.7)
        prec = out[sch]["precision"]["8"]
        ax.set_title(f"{sch}: 8 Euler steps (precision {prec:.2f}) + 15 trajectories", fontsize=8)
        _clean(ax, 7)
    save(fig, "fig06_schedules")
    return {"schedules": out}


def fig_coupling():
    plt = _plt()
    torch, core = _lab2()
    by = defaultdict(list)
    for r in load("coupling"):
        by[(r["job"]["source"], r["job"]["coupling"])].append(r)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4))
    fig.subplots_adjust(hspace=0.3)
    out = {}
    styles = {("gauss", "indep"): ("C0", "-"), ("gauss", "ot"): ("C0", "--"), ("circles", "indep"): ("C3", "-"), ("circles", "ot"): ("C3", "--")}
    for key, rs in sorted(by.items()):
        c, ls = styles[key]
        steps = [x["steps"] for x in rs[0]["rows"]]
        m = [ms(r["rows"][i]["sw2"] for r in rs) for i in range(len(steps))]
        p = [ms(r["rows"][i]["precision"] for r in rs)[0] for i in range(len(steps))]
        axes[0, 0].errorbar(steps, [a for a, _ in m], yerr=[b for _, b in m], fmt="o", ls=ls, ms=3, capsize=2, color=c, label=f"{key[0]}, {key[1]}")
        axes[0, 1].plot(steps, p, marker="o", ls=ls, ms=3, color=c, label=f"{key[0]}, {key[1]}")
        out[f"{key[0]}_{key[1]}"] = {"sw2": dict(zip(map(str, steps), [a for a, _ in m])), "precision": dict(zip(map(str, steps), p)),
                                     "straightness": ms(r["straightness"] for r in rs)[0], "cost": ms(r["cost"] for r in rs)[0],
                                     "train_seconds": ms(r["train_seconds"] for r in rs)[0], "final_loss": ms(r["final_loss"] for r in rs)[0]}
    for ax in axes[0, :2]:
        ax.set_xscale("log")
        ax.set_xlabel("Euler steps")
        ax.legend(fontsize=7)
    out["sw2_floor"] = _sw2_floor(torch, core, 4000)
    axes[0, 0].axhline(out["sw2_floor"], color="0.5", ls=":", lw=1, label="noise floor")
    axes[0, 0].legend(fontsize=7)
    axes[0, 0].set(yscale="log", ylabel="sliced W2", title="(a) quality vs steps (dashed = minibatch OT)")
    axes[0, 1].set(ylabel="precision", title="(b) fraction on black squares")
    keys = sorted(by)
    xs = range(len(keys))
    for off, vals, lab in ((-0.2, [out[f"{a}_{b}"]["straightness"] - 1 for a, b in keys], "straightness − 1"),
                           (0.2, [out[f"{a}_{b}"]["final_loss"] for a, b in keys], "final CFM loss")):
        bs = axes[0, 2].bar([i + off for i in xs], vals, 0.4, label=lab)
        axes[0, 2].bar_label(bs, labels=[f"{v:.2g}" for v in vals], fontsize=6)
    axes[0, 2].set_xticks(list(xs))
    axes[0, 2].set_xticklabels([f"{a}\n{b}" for a, b in keys], fontsize=7)
    axes[0, 2].set(yscale="log", title="(c) OT pairing: straighter paths, lower loss floor")
    axes[0, 2].legend(fontsize=7, loc="upper center")
    for j, key in enumerate((("gauss", "indep"), ("circles", "indep"), ("circles", "ot"))):
        r0 = next(r for r in by[key] if r["traj"])
        tr = torch.tensor(r0["traj"])
        ax = axes[1, j]
        for k in range(len(tr)):
            ax.plot(tr[k, :, 0], tr[k, :, 1], color="k", lw=0.5, alpha=0.6)
        ax.scatter(tr[:, 0, 0], tr[:, 0, 1], s=6, color="C0", label="source")
        ax.scatter(tr[:, -1, 0], tr[:, -1, 1], s=6, color="C3", label="generated")
        ax.set_title(f"{key[0]} → checkerboard, {key[1]} coupling\n(straightness {out[f'{key[0]}_{key[1]}']['straightness']:.3g})", fontsize=8)
        _clean(ax, 7)
    axes[1, 0].legend(fontsize=7, loc="lower left")
    save(fig, "fig07_coupling")
    return {"coupling": out}


def fig_memo():
    plt = _plt()
    torch, core = _lab2()
    by = defaultdict(list)
    for r in load("memo"):
        by[r["n_train"]].append(r)
    Ns = sorted(n for n in by if n)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4))
    fig.subplots_adjust(hspace=0.3)
    out = {}
    net = [ms(r["net"]["memo"] for r in by[n]) for n in Ns]
    exa = [ms(r["exact_empirical"]["memo"] for r in by[n]) for n in Ns]
    base = [ms(r["baseline_memo"] for r in by[n])[0] for n in Ns]
    axes[0, 0].errorbar(Ns, [a for a, _ in net], yerr=[b for _, b in net], fmt="o-", ms=4, capsize=2, label="trained network")
    axes[0, 0].errorbar(Ns, [a for a, _ in exa], yerr=[b for _, b in exa], fmt="s--", ms=4, capsize=2, label="exact optimum of the CFM loss")
    axes[0, 0].plot(Ns, base, "k:", label="fresh data (chance)")
    axes[0, 0].set_xscale("log")
    axes[0, 0].set(xlabel="training-set size N", ylabel="fraction within 0.1 of a training point", title="(a) memorisation")
    axes[0, 0].legend(fontsize=7, loc="center right")
    sw_net = [ms(r["net"]["sw2"] for r in by[n])[0] for n in Ns]
    sw_exa = [ms(r["exact_empirical"]["sw2"] for r in by[n])[0] for n in Ns]
    inf = ms(r["net"]["sw2"] for r in by[0])[0]
    axes[0, 1].plot(Ns, sw_net, "o-", label="trained network")
    axes[0, 1].plot(Ns, sw_exa, "s--", label="exact optimum")
    axes[0, 1].axhline(inf, color="C2", ls=":", label=f"network, fresh data each step ({inf:.3f})")
    out["sw2_floor"] = _sw2_floor(torch, core, 3000)
    axes[0, 1].axhline(out["sw2_floor"], color="0.5", ls="--", lw=0.8, label=f"noise floor ({out['sw2_floor']:.3f})")
    axes[0, 1].set_xscale("log")
    axes[0, 1].set(xlabel="N", ylabel="sliced W2 to the true checkerboard", title="(b) generalisation")
    axes[0, 1].legend(fontsize=7)
    for i, n in enumerate(Ns):
        h = by[n][0]["hist"]
        axes[0, 2].plot([x["step"] for x in h], [ms(r["hist"][k]["memo"] for r in by[n])[0] for k in range(len(h))], "o-", ms=3, color=f"C{i}", label=f"N={n}")
    axes[0, 2].set(xlabel="training step", ylabel="memorised fraction", title="(c) memorisation grows with training")
    axes[0, 2].legend(fontsize=7)
    for n in Ns + [0]:
        rr = by[n]
        out[str(n)] = {"net_memo": ms(r["net"]["memo"] for r in rr)[0], "net_sw2": ms(r["net"]["sw2"] for r in rr)[0],
                       "net_precision": ms(r["net"]["precision"] for r in rr)[0], "baseline": ms(r["baseline_memo"] for r in rr)[0]}
        if n:
            out[str(n)].update({"exact_memo": ms(r["exact_empirical"]["memo"] for r in rr)[0],
                                "exact_sw2": ms(r["exact_empirical"]["sw2"] for r in rr)[0]})
    for ax, n, key, title in ((axes[1, 0], 16, "samples", "N=16: trained network"), (axes[1, 1], 16, "samples_exact", "N=16: exact optimum"),
                              (axes[1, 2], 1024, "samples", "N=1024: trained network")):
        r0 = next(r for r in by[n] if r.get(key))
        s, tp = torch.tensor(r0[key]), torch.tensor(r0["train_pts"])
        ax.scatter(s[:, 0], s[:, 1], s=1.5, alpha=0.4, color="C0", label="generated")
        ax.scatter(tp[:, 0], tp[:, 1], s=14 if n == 16 else 2, color="C3", marker="x" if n == 16 else ".", label="training set")
        ax.set_title(title, fontsize=9)
        _clean(ax, 6)
    axes[1, 0].legend(fontsize=7, loc="lower left", markerscale=2)
    save(fig, "fig08_memorisation")
    return {"memo": out}


def fig_reflow():
    plt = _plt()
    torch, _ = _lab2()
    by = defaultdict(list)
    for r in load("reflow"):
        by[r["job"]["source"]].append(r)
    ot = defaultdict(list)
    for r in load("coupling"):
        if r["job"]["coupling"] == "ot":
            ot[r["job"]["source"]].append(r)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.4))
    fig.subplots_adjust(hspace=0.38, wspace=0.28)
    out = {}
    for ax, src in ((axes[0, 0], "gauss"), (axes[0, 1], "circles")):
        rs = by[src]
        steps = [x["steps"] for x in rs[0]["round1"]["rows"]]
        for key, c, lab in (("round1", "C0", "independent"), ("reflow", "C3", "1× reflow")):
            m = [ms(r[key]["rows"][i]["sw2"] for r in rs) for i in range(len(steps))]
            ax.errorbar(steps, [a for a, _ in m], yerr=[b for _, b in m], fmt="o-", ms=3, capsize=2, color=c, label=lab)
            out.setdefault(src, {})[key] = {"sw2": dict(zip(map(str, steps), [a for a, _ in m])),
                                            "straightness": ms(r[key]["straightness"] for r in rs)[0],
                                            "final_loss": ms(r[key]["final_loss"] for r in rs)[0],
                                            "cost": ms(r[key]["cost"] for r in rs)[0]}
        m = [ms(r["rows"][i]["sw2"] for r in ot[src]) for i in range(len(steps))]
        ax.plot(steps, [a for a, _ in m], "s--", ms=3, color="C2", label="minibatch OT (reference)")
        out[src]["ot_sw2"] = dict(zip(map(str, steps), [a for a, _ in m]))
        ax.axhline(0.119, color="0.5", ls=":", lw=0.8)
        ax.set(xscale="log", yscale="log", xlabel="Euler steps", title=f"{src} → checkerboard")
        ax.legend(fontsize=6.5)
    axes[0, 0].set_ylabel("sliced W2")
    labels, vals, colors = [], [], []
    for src, c0 in (("gauss", "C0"), ("circles", "C1")):
        for key, alpha in (("round1", 0.45), ("reflow", 0.95)):
            labels.append(f"{src}\n{key if key == 'reflow' else 'indep'}")
            vals.append(out[src][key]["straightness"])
            colors.append((*__import__("matplotlib").colors.to_rgb(c0), alpha))
    axes[0, 2].bar(range(len(vals)), [v - 1 for v in vals], color=colors)
    axes[0, 2].set_xticks(range(len(labels)))
    axes[0, 2].set_xticklabels(labels, fontsize=7)
    axes[0, 2].set(ylabel="straightness − 1", title="(c) one reflow step straightens")
    for ax, src, key, title in ((axes[1, 0], "gauss", "round1", "gauss, independent"),
                                (axes[1, 1], "gauss", "reflow", "gauss, after 1× reflow"),
                                (axes[1, 2], "circles", "reflow", "circles, after 1× reflow")):
        r0 = next(r for r in by[src] if r[key]["traj"])
        tr = torch.tensor(r0[key]["traj"])
        for k in range(len(tr)):
            ax.plot(tr[k, :, 0], tr[k, :, 1], color="k", lw=0.5, alpha=0.55)
        ax.scatter(tr[:, 0, 0], tr[:, 0, 1], s=6, color="C0")
        ax.scatter(tr[:, -1, 0], tr[:, -1, 1], s=6, color="C3")
        ax.set_title(f"{title}\nstraightness {out[src][key]['straightness']:.4g}", fontsize=8)
        _clean(ax, 7)
    save(fig, "fig09_reflow")
    return {"reflow": out}


def fig_width():
    plt = _plt()
    torch, _ = _lab2()
    by = defaultdict(list)
    for r in load("width"):
        by[r["width"]].append(r)
    ws = sorted(by)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    memo = [ms(r["net"]["memo"] for r in by[w]) for w in ws]
    base = ms(r["baseline_memo"] for r in by[ws[0]])[0]
    axes[0].errorbar(ws, [a for a, _ in memo], yerr=[b for _, b in memo], fmt="o-", ms=4, capsize=2, label="trained network")
    axes[0].axhline(base, color="k", ls=":", label=f"fresh data ({base:.3f})")
    axes[0].axhline(1.0, color="C3", ls="--", lw=0.8, label="exact optimum of the loss")
    axes[0].set(xscale="log", xlabel="hidden width", ylabel="fraction within 0.1 of a training point",
                title="(a) N=64: wider networks memorise more")
    axes[0].legend(fontsize=6.5)
    for seed, c in ((0, "C0"), (1, "C1"), (2, "C2")):
        ys = [next(r["net"]["sw2"] for r in by[w] if r["job"]["seed"] == seed) for w in ws]
        axes[1].plot(ws, ys, "o-", ms=4, color=c, label=f"training set, seed {seed}")
    axes[1].set(xscale="log", xlabel="hidden width", ylabel="sliced W2 to the true checkerboard",
                title="(b) W2 follows the training set, not the width")
    axes[1].legend(fontsize=6.5)
    out = {}
    for i, w in enumerate(ws):
        out[str(w)] = {"memo": memo[i][0], "memo_std": memo[i][1],
                       "sw2_by_seed": {str(r["job"]["seed"]): r["net"]["sw2"] for r in by[w]},
                       "precision": ms(r["net"]["precision"] for r in by[w])[0]}
    for ax, w in ((axes[2], ws[0]),):
        pass
    ax = axes[2]
    r0 = next(r for r in by[ws[0]] if r.get("samples"))
    r1 = next(r for r in by[ws[-1]] if r.get("samples"))
    for pts, c, lab in ((r0["samples"], "C0", f"width {ws[0]}"), (r1["samples"], "C3", f"width {ws[-1]}")):
        s = torch.tensor(pts)
        ax.scatter(s[:, 0], s[:, 1], s=4, alpha=0.35, color=c, label=lab)
    tp = torch.tensor(r0["train_pts"])
    ax.scatter(tp[:, 0], tp[:, 1], s=18, c="k", marker="x", label="training set", zorder=4)
    ax.legend(fontsize=6.5, loc="lower left")
    ax.set_title(f"(c) width {ws[0]} vs {ws[-1]}, same 64 points", fontsize=8)
    _clean(ax, 6)
    save(fig, "fig10_width")
    return {"width": out}


def fig_blend():
    plt = _plt()
    rs = load("blend")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5))
    out = {}
    for sched, c, lab in (("const", "C0", r"$\sigma_t=\sigma$"), ("beta", "C2", r"$\sigma_t=\sigma\beta_t$")):
        taus = [x["tau"] for x in rs[0]["rows"] if x["sched"] == sched]
        m = []
        for i, tau in enumerate(taus):
            rows = [r["rows"][j] for r in rs for j, x in enumerate(r["rows"]) if x["sched"] == sched and x["tau"] == tau]
            m.append(ms(x["mmd"] for x in rows))
        axes[0].errorbar(taus, [max(a, 1e-4) for a, _ in m], yerr=[b for _, b in m], fmt="o-", ms=4, capsize=2, color=c, label=lab)
        out[sched] = dict(zip(map(str, taus), [a for a, _ in m]))
    axes[0].set_yscale("log")
    axes[0].set(xlabel=r"gate $\tau$  (score network for $t\geq\tau$, converted score before that)",
                ylabel=r"MMD$^2$  ($\sigma=2$, 300 steps)", title="(a) gating the score by time")
    axes[0].legend(fontsize=7)
    ts = [x["t"] for x in rs[0]["per_t"]]
    for key, c, lab in (("from_flow", "C2", "converted from velocity"), ("score_beta2", "C1", r"$\beta^2$-weighted CSM")):
        m = [ms(r["per_t"][i][key] for r in rs) for i in range(len(ts))]
        axes[1].errorbar(ts, [a for a, _ in m], yerr=[b for _, b in m], fmt="o-", ms=4, capsize=2, color=c, label=lab)
        out[key] = dict(zip(map(str, ts), [a for a, _ in m]))
    axes[1].set_yscale("log")
    axes[1].set(xlabel="$t$", ylabel="relative score error", title="(b) the two estimates cross")
    axes[1].legend(fontsize=7)
    save(fig, "fig11_score_gate")
    return {"blend": out}


def fig_nwidth():
    """N x width grid: memorisation as a function of capacity relative to the training-set size."""
    plt = _plt()
    by = defaultdict(list)
    for r in load("nwidth"):
        by[(r["job"]["n_train"], r["width"])].append(r)
    if not by:
        return {}
    Ns = sorted({k[0] for k in by})
    ws = sorted({k[1] for k in by})
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.5))
    out = {}
    for i, N in enumerate(Ns):
        c = f"C{i}"
        memo = [ms(r["net"]["memo"] for r in by[(N, w)]) for w in ws]
        base = ms(r["baseline_memo"] for r in by[(N, ws[0])])[0]
        axes[0].errorbar(ws, [a for a, _ in memo], yerr=[b for _, b in memo], fmt="o-", ms=4, capsize=2, color=c, label=f"N={N}")
        axes[0].axhline(base, color=c, ls=":", lw=0.8)
        excess = [(a - base) / (1 - base) for a, _ in memo]
        axes[1].plot([N / w for w in ws], excess, "o-", ms=4, color=c, label=f"N={N}")
        sw = [ms(r["net"]["sw2"] for r in by[(N, w)]) for w in ws]
        axes[2].errorbar(ws, [a for a, _ in sw], yerr=[b for _, b in sw], fmt="o-", ms=4, capsize=2, color=c, label=f"N={N}")
        out[str(N)] = {str(w): {"memo": memo[j][0], "memo_std": memo[j][1], "excess": excess[j], "sw2": sw[j][0]}
                       for j, w in enumerate(ws)} | {"baseline": base}
    axes[0].set(xscale="log", xlabel="hidden width", ylabel="fraction within 0.1 of a training point",
                title="(a) memorisation vs width (dotted: fresh data)")
    axes[0].legend(fontsize=6.5)
    axes[1].set(xscale="log", xlabel="training points per unit of width  N / width",
                ylabel="excess memorisation  (m - m0) / (1 - m0)", title="(b) does N / width collapse the curves?")
    axes[1].legend(fontsize=6.5)
    axes[2].set(xscale="log", yscale="log", xlabel="hidden width", ylabel="sliced W2 to the true checkerboard",
                title="(c) distribution distance")
    axes[2].legend(fontsize=6.5)
    for ax in (axes[0], axes[2]):
        ax.set_xticks(ws)
        ax.set_xticklabels([str(w) for w in ws])
        ax.minorticks_off()
    save(fig, "fig12_nwidth")
    return {"nwidth": out}


def _capacity_fig(family, xkey, xlabel, title_b, fname):
    rows = load(family)
    if not rows:
        return {}
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.5))
    Ns = sorted({r["n_train"] for r in rows})
    out = {}
    for i, N in enumerate(Ns):
        part = [r for r in rows if r["n_train"] == N]
        xs = sorted({r[xkey] for r in part})
        memo = [ms(r["net"]["memo"] for r in part if r[xkey] == x) for x in xs]
        base = ms(r["baseline_memo"] for r in part)[0]
        excess = [(a - base) / max(1 - base, 1e-6) for a, _ in memo]
        sw = [ms(r["net"]["sw2"] for r in part if r[xkey] == x) for x in xs]
        params = [ms(r["n_params"] for r in part if r[xkey] == x)[0] for x in xs]
        axes[0].errorbar(xs, [a for a, _ in memo], yerr=[b for _, b in memo], fmt="o-", ms=4, capsize=2, color=f"C{i}", label=f"N={N}")
        axes[0].axhline(base, color=f"C{i}", ls=":", lw=0.7)
        axes[1].plot([N / p for p in params], excess, "o-", ms=4, color=f"C{i}", label=f"N={N}")
        axes[2].errorbar(xs, [a for a, _ in sw], yerr=[b for _, b in sw], fmt="o-", ms=4, capsize=2, color=f"C{i}", label=f"N={N}")
        out[str(N)] = {str(x): {"memo": memo[j][0], "excess": excess[j], "params": params[j], "sw2": sw[j][0]}
                       for j, x in enumerate(xs)} | {"baseline": base}
    axes[0].set(xlabel=xlabel, ylabel="fraction within 0.1 of a training point", title="(a) memorisation")
    axes[1].set(xscale="log", xlabel="training points per parameter", ylabel="excess memorisation", title=title_b)
    axes[2].set(xlabel=xlabel, ylabel="sliced W2", title="(c) distance to the true checkerboard")
    for ax in axes:
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    save(fig, fname)
    return {family: out}


def fig_depth():
    return _capacity_fig("depth", "depth", "MLP depth (width 64)", "(b) does N / parameters collapse the curves?", "fig13_depth")


def fig_nsteps():
    rows = load("nsteps")
    if not rows:
        return {}
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    out = {}
    for i, N in enumerate(sorted({r["n_train"] for r in rows})):
        part = [r for r in rows if r["n_train"] == N]
        steps = sorted({r["job"]["steps"] for r in part})
        memo = [ms(r["net"]["memo"] for r in part if r["job"]["steps"] == s) for s in steps]
        base = ms(r["baseline_memo"] for r in part)[0]
        axes[0].errorbar(steps, [a for a, _ in memo], yerr=[b for _, b in memo], fmt="o-", ms=4, capsize=2, color=f"C{i}", label=f"N={N}")
        axes[0].axhline(base, color=f"C{i}", ls=":", lw=0.7)
        sw = [ms(r["net"]["sw2"] for r in part if r["job"]["steps"] == s) for s in steps]
        axes[1].errorbar(steps, [a for a, _ in sw], yerr=[b for _, b in sw], fmt="o-", ms=4, capsize=2, color=f"C{i}", label=f"N={N}")
        out[str(N)] = {str(s): {"memo": memo[j][0], "sw2": sw[j][0]} for j, s in enumerate(steps)} | {"baseline": base}
    axes[0].set(xscale="log", xlabel="training steps", ylabel="fraction within 0.1 of a training point",
                title="(a) memorisation vs training length")
    axes[1].set(xscale="log", xlabel="training steps", ylabel="sliced W2", title="(b) distance to the true checkerboard")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig14_steps")
    return {"nsteps": out}


TDIST_STYLE = {"uniform": ("C0", "uniform"), "ln0": ("C3", "logit-normal(0, 1)"),
               "lnnoise": ("C2", "logit-normal(-1, 1), noise end"), "lndata": ("C1", "logit-normal(+1, 1), data end")}


def _t_dist(name):
    sys.path.insert(0, str(ROOT))
    from run_experiments import T_DISTS

    return T_DISTS[name]


def fig_tdist():
    rows = load("tdist")
    if not rows:
        return {}
    plt = _plt()
    torch, core = _lab2()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    out = {}
    for td, (c, lab) in TDIST_STYLE.items():
        out[td] = {}
        for budget, ls in ((1000, "--"), (8000, "-")):
            part = [r for r in rows if r["job"]["tdist"] == td and r["job"]["steps"] == budget]
            if not part:
                continue
            steps = [x["steps"] for x in part[0]["rows"]]
            m = [ms(r["rows"][i]["sw2"] for r in part) for i in range(len(steps))]
            axes[0].errorbar(steps, [a for a, _ in m], yerr=[b for _, b in m], fmt="o", ls=ls, ms=3, capsize=2,
                             color=c, label=lab if budget == 8000 else None)
            ts = [x["t"] for x in part[0]["per_t"]]
            pt = [ms(r["per_t"][i]["loss"] for r in part)[0] for i in range(len(ts))]
            if budget == 8000:
                base = out.get("uniform", {}).get("8000", {}).get("per_t")
                if base is None:
                    base = dict(zip(map(str, ts), pt))
                axes[1].plot(ts, [p - base[str(t)] for t, p in zip(ts, pt)], marker="o", ms=3, color=c, label=lab)
            out[td][str(budget)] = {"sw2": {str(k): a for k, (a, _) in zip(steps, m)},
                                    "sw2_std": {str(k): b for k, (_, b) in zip(steps, m)},
                                    "precision": {str(k): ms(r["rows"][i]["precision"] for r in part)[0]
                                                  for i, k in enumerate(steps)},
                                    "per_t": dict(zip(map(str, ts), pt)),
                                    "straightness": ms(r["straightness"] for r in part)[0],
                                    "final_loss": ms(r["final_loss"] for r in part)[0]}
        tg = torch.linspace(0.001, 0.999, 400)
        dist = _t_dist(td)
        if dist[0] == "uniform":
            dens = torch.ones_like(tg)
        else:
            _, mu, s = dist
            lg = torch.log(tg / (1 - tg))
            dens = torch.exp(-((lg - mu) ** 2) / (2 * s * s)) / (s * math.sqrt(2 * math.pi) * tg * (1 - tg))
        axes[2].plot(tg, dens, color=c, label=lab)
    out["sw2_floor"] = _sw2_floor(torch, core, 4000)
    axes[0].axhline(out["sw2_floor"], color="0.5", ls=":", lw=1)
    axes[0].set(xscale="log", yscale="log", xlabel="Euler steps", ylabel="sliced W2",
                title="(a) quality vs steps (solid 8k, dashed 1k train steps)")
    axes[1].axhline(0, color="0.5", lw=0.8)
    axes[1].set(xlabel="t  (0 = noise, 1 = data)", ylabel="per-t loss minus uniform's",
                title="(b) after 8k steps: rarely sampled ends get worse")
    axes[2].set(xlabel="t", ylabel="density", ylim=(0, 3), title="(c) training-time densities")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig15_tdist")
    return {"tdist": out}


GRID_STYLE = {"uniform": ("C0", "uniform grid"), "lnq": ("C3", "logit-normal quantiles"),
              "noise3": ("C2", "shift 3 (dense at noise)"), "data3": ("C1", "shift 1/3 (dense at data)")}


def fig_tgrid():
    rows = load("tgrid")
    if not rows:
        return {}
    plt = _plt()
    sys.path.insert(0, str(ROOT))
    from run_experiments import time_grid

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    out = {}
    for ax, td, title in ((axes[0], "uniform", "(a) trained with uniform t"),
                          (axes[1], "ln0", "(b) trained with logit-normal(0, 1)")):
        out[td] = {}
        for budget, ls in ((8000, "-"), (1000, ":")):
            part = [r for r in rows if r["job"]["tdist"] == td and r["job"]["steps"] == budget]
            out[td][str(budget)] = {}
            for grid, (c, lab) in GRID_STYLE.items():
                ks = (2, 4, 8, 16, 32)
                sw = [ms(x["sw2"] for r in part for x in r["rows"] if x["grid"] == grid and x["steps"] == k) for k in ks]
                pr = [ms(x["precision"] for r in part for x in r["rows"] if x["grid"] == grid and x["steps"] == k)[0]
                      for k in ks]
                ax.errorbar(ks, [a for a, _ in sw], yerr=[b for _, b in sw], fmt="o", ls=ls, ms=3, capsize=2,
                            color=c, label=lab if budget == 8000 else None)
                out[td][str(budget)][grid] = {"sw2": dict(zip(map(str, ks), [a for a, _ in sw])),
                                              "precision": dict(zip(map(str, ks), pr))}
        ax.axhline(0.119, color="0.5", ls=":", lw=1)
        ax.set(xscale="log", yscale="log", xlabel="Euler steps", ylabel="sliced W2",
               title=title + "\nsolid 8k train steps, dotted 1k")
        ax.set_xticks([2, 4, 8, 16, 32])
        ax.set_xticklabels(["2", "4", "8", "16", "32"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.legend(fontsize=7)
    for i, (grid, (c, lab)) in enumerate(GRID_STYLE.items()):
        ts = time_grid(grid, 8)
        axes[2].scatter(ts, [i] * len(ts), color=c, s=18)
        axes[2].plot(ts, [i] * len(ts), color=c, lw=0.8)
    axes[2].set_yticks(range(len(GRID_STYLE)))
    axes[2].set_yticklabels([lab for _, lab in GRID_STYLE.values()], fontsize=7)
    axes[2].set(xlabel="t  (0 = noise, 1 = data)", title="(c) the four 8-step grids")
    axes[2].grid(False)
    fig.tight_layout()
    save(fig, "fig16_tgrid")
    return {"tgrid": out}


FIGS = [fig_paths, fig_loss_decomp, fig_per_t, fig_score_fields, fig_sde, fig_schedules, fig_coupling, fig_memo,
        fig_reflow, fig_width, fig_blend, fig_nwidth, fig_depth, fig_nsteps, fig_tdist, fig_tgrid]


def _run(i):
    return FIGS[i]()


def main():
    """`python make_figures.py fig_tdist` rebuilds only the named figures and merges into summary.json."""
    names = sys.argv[1:]
    idx = [i for i, f in enumerate(FIGS) if not names or f.__name__ in names]
    path = ROOT / "artifacts" / "summary.json"
    summary = json.loads(path.read_text()) if names and path.exists() else {}
    with ProcessPoolExecutor(8) as pool:
        for part in pool.map(_run, idx):
            summary.update(part)
    path.write_text(json.dumps(summary, indent=1))
    print(f"wrote {len(idx)} figures")


if __name__ == "__main__":
    main()
