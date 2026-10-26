"""Lab 3 figures (PDF for LaTeX, PNG for README) and artifacts/summary.json. One process per figure.

    python make_figures.py
"""

from __future__ import annotations

import json
import statistics as st
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "artifacts" / "raw"
GRIDS = ROOT / "artifacts" / "grids"
PNG = ROOT / "artifacts" / "figures"
PDF = ROOT.parents[2] / "reports" / "lab3" / "figures"
COND_C = {"adaln_zero": "C0", "adaln": "C1", "add": "C2", "nopos": "C3"}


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


def R(name):
    p = RAW / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def ms(v):
    v = [x for x in v if x is not None]
    return (st.mean(v), st.stdev(v)) if len(v) > 1 else ((v[0], 0.0) if v else (float("nan"), 0.0))


def save(fig, name):
    PNG.mkdir(parents=True, exist_ok=True)
    PDF.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG / f"{name}.png")
    fig.savefig(PDF / f"{name}.pdf")


def _img(ax, path, title=None):
    import matplotlib.image as mpimg
    ax.imshow(mpimg.imread(str(path)), cmap="gray", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9)


def at_w(rows, w):
    for r in rows:
        if abs(r["w"] - w) < 1e-9:
            return r
    return None


# ------------------------------------------------------------------------------------------ figures


def fig01_gmm():
    plt = _plt()
    d = R("gmm")
    if d is None:
        return
    fig = plt.figure(figsize=(11, 5.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.25])
    s02 = d["settings"]["0.2"]
    ax = fig.add_subplot(gs[0, 0])
    pts = s02["cond_samples"]
    lab = s02["cond_labels"]
    for k in range(3):
        xs = [p for p, l in zip(pts, lab) if l == k]
        ax.scatter([p[0] for p in xs], [p[1] for p in xs], s=2, alpha=0.5, label=f"y={k}")
    ax.set_title("learned field, $w=1$ (s=0.2)")
    ax.set_aspect("equal")
    ax.legend(markerscale=4, fontsize=7)
    for j, w in enumerate((3.0, 8.0)):
        ax = fig.add_subplot(gs[0, 1 + j])
        row = at_w(s02["rows"], w)
        for key, c in (("tilted", "0.6"), ("exact", "C3")):
            p = row["pts"][key]
            ax.scatter([q[0] for q in p], [q[1] for q in p], s=2, alpha=0.5, c=c,
                       label={"tilted": r"$p(x|y)^w p(x)^{1-w}$", "exact": "exact CFG ODE"}[key])
        ax.set_xlim(1.2, 2.8)
        ax.set_ylim(-0.8, 0.8)
        ax.set_aspect("equal")
        ax.set_title(f"mode $y=0$, $w={w:g}$")
        if j == 0:
            ax.legend(markerscale=4, fontsize=7, loc="upper left")
    s08 = d["settings"]["0.8"]
    ax = fig.add_subplot(gs[1, 0])
    row = at_w(s08["rows"], 3.0)
    for key, c in (("tilted", "0.6"), ("exact", "C3")):
        p = row["pts"][key]
        ax.scatter([q[0] for q in p], [q[1] for q in p], s=2, alpha=0.4, c=c)
    ax.set_aspect("equal")
    ax.set_title("overlapping modes s=0.8, $w=3$")
    for j, s in enumerate(("0.2", "0.8")):
        ax = fig.add_subplot(gs[1, 1 + j])
        rows = d["settings"][s]["rows"]
        ws = [r["w"] for r in rows]
        for key, c, lab_ in (("tilted", "0.4", "tilted target"), ("exact", "C3", "exact CFG ODE"), ("net", "C0", "learned CFG ODE")):
            ax.plot(ws, [r[key]["std_ratio"] for r in rows], "o-", c=c, ms=3, label=lab_)
        ax.set_xlabel("guidance $w$")
        ax.set_ylabel("within-mode std / s")
        ax.set_yscale("log")
        ax.set_title(f"s={s}")
        ax.axhline(1, c="k", lw=0.6, ls=":")
        if j == 0:
            ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[:, 3])
    for s, ls in (("0.2", "-"), ("0.8", "--")):
        rows = d["settings"][s]["rows"]
        ws = [r["w"] for r in rows]
        ax.plot(ws, [r["exact"]["radial_mean"] for r in rows], ls, c="C3", marker="o", ms=3, label=f"exact CFG, s={s}")
        ax.plot(ws, [r["tilted"]["radial_mean"] for r in rows], ls, c="0.4", marker="s", ms=3, label=f"tilted, s={s}")
    ax.set_xlabel("guidance $w$")
    ax.set_ylabel(r"radial offset from $\mu_0$ (outward > 0)")
    ax.legend(fontsize=7)
    ax.set_title("where the mass moves")
    fig.tight_layout()
    save(fig, "fig01_gmm_cfg")


def fig12_interval():
    plt = _plt()
    d = R("gmm")
    p = R("posthoc")
    if d is None or "intervals" not in d:
        return
    ncol = 3 if p else 2
    fig, axes = plt.subplots(1, ncol, figsize=(4.4 * ncol, 3.3))
    for j, key in enumerate(("std_ratio", "radial_mean")):
        ax = axes[j]
        width = 0.2
        k = 0
        for s in ("0.2", "0.8"):
            for w in (3.0, 8.0):
                rows = [r for r in d["intervals"][s] if r["w"] == w]
                labels = [f"[{r['lo']:g},{r['hi']:g})" for r in rows]
                ax.bar([i + (k - 1.5) * width for i in range(len(rows))], [r[key] for r in rows], width,
                       label=f"s={s}, w={w:g}", color=f"C{k}")
                k += 1
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7, rotation=30)
        ax.set_xlabel("guidance applied only for t in")
        ax.set_ylabel({"std_ratio": "within-mode std / s (1 = no shrink)", "radial_mean": "outward offset of mode 0"}[key])
        if key == "std_ratio":
            ax.axhline(1, c="k", lw=0.6, ls=":")
            ax.set_ylim(0.4, 1.05)
        ax.legend(fontsize=6.5)
    axes[0].set_title("exact GMM fields: shrink")
    axes[1].set_title("exact GMM fields: push away from other modes")
    if p:
        ax = axes[2]
        for w, c in ((3.0, "C0"), (5.0, "C3")):
            rows = [r for r in p["intervals"] if r["w"] == w]
            labels = [f"[{r['lo']:g},{r['hi']:g})" for r in rows]
            ax.plot(range(len(rows)), [r["fd"] for r in rows], "o-", c=c, ms=4, label=f"FD, w={w:g}")
        base = p["w1"]["fd"]
        ax.axhline(base, c="0.4", ls="--", lw=0.8, label="no guidance (w=1)")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7, rotation=30)
        ax.set_yscale("log")
        ax.set_xlabel("guidance applied only for t in")
        ax.set_ylabel("FD (MNIST, pixel DiT)")
        ax2 = ax.twinx()
        for w, c in ((3.0, "C0"), (5.0, "C3")):
            rows = [r for r in p["intervals"] if r["w"] == w]
            ax2.plot(range(len(rows)), [r["acc"] for r in rows], "s:", c=c, ms=3, alpha=0.7)
        ax2.set_ylabel("accuracy (dotted)")
        ax2.grid(False)
        ax.legend(fontsize=6.5)
        ax.set_title("MNIST: the same windows")
    fig.tight_layout()
    save(fig, "fig12_interval")


def fig13_universal():
    plt = _plt()
    d = R("gmm")
    if d is None or "s_sweep" not in d:
        return
    rows = d["s_sweep"]
    ss = sorted({r["s"] for r in rows})
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for i, s in enumerate(ss):
        rs = [r for r in rows if r["s"] == s]
        c = cmap(i / max(1, len(ss) - 1))
        w = [r["w"] for r in rs]
        axes[0].plot(w, [r["exact"]["std_ratio"] for r in rs], "o-", c=c, ms=3, label=f"s={s:g}")
        axes[1].plot(w, [r["exact"]["radial_mean"] / s for r in rs], "o-", c=c, ms=3, label=f"s={s:g}")
        if rs[0]["tilted"] is not None:
            axes[2].plot(w, [r["tilted"]["std_ratio"] for r in rs], "s--", c=c, ms=3, label=f"s={s:g}")
    axes[0].set_title("exact CFG ODE: within-mode std / s")
    axes[1].set_title("exact CFG ODE: outward offset / s")
    axes[2].set_title(r"tilted target $p(x|y)^w p(x)^{1-w}$: std / s")
    for ax in axes:
        ax.set_xlabel("guidance $w$")
        ax.legend(fontsize=6.5, ncol=2)
    axes[0].axhline(1, c="k", lw=0.6, ls=":")
    axes[2].axhline(1, c="k", lw=0.6, ls=":")
    fig.tight_layout()
    save(fig, "fig13_gmm_universal")


def fig02_training():
    plt = _plt()
    m = R("main")
    if m is None:
        return
    snaps = sorted(((int(k), v) for k, v in m["snapshots"].items()))
    fig = plt.figure(figsize=(11, 4.4))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.05])
    ax = fig.add_subplot(gs[0, :3])
    h = m["hist"]
    ax.plot(h["step"], h["loss"], lw=0.8)
    ax.set_xlabel("step")
    ax.set_ylabel("CFM loss (per-pixel MSE)")
    ax.set_yscale("log")
    ax.set_title("pixel DiT (starter config) training loss")
    ax = fig.add_subplot(gs[0, 3:])
    st_ = [s for s, _ in snaps]
    ax.plot(st_, [v["fd"] for _, v in snaps], "o-", c="C3", ms=3, label="FD (w=3, 32 Euler steps)")
    ax.axhline(m["fd_floor"], c="0.5", ls=":", lw=0.8, label="FD of real test images")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("Frechet distance")
    ax2 = ax.twinx()
    ax2.plot(st_, [v["acc"] for _, v in snaps], "s--", c="C0", ms=3, label="class accuracy")
    ax2.set_ylabel("accuracy", color="C0")
    ax2.grid(False)
    ax.legend(fontsize=7, loc="center right")
    for j, (s, _) in enumerate(snaps[:6]):
        _img(fig.add_subplot(gs[1, j]), GRIDS / "main" / f"snap_{s:05d}.png", f"step {s}")
    fig.tight_layout()
    save(fig, "fig02_training")


def fig03_grids():
    plt = _plt()
    if not (GRIDS / "main" / "w1.png").exists():
        return
    ws = [0, 1, 2, 3, 5, 10]
    fig, axes = plt.subplots(1, len(ws), figsize=(13, 2.6))
    for ax, w in zip(axes, ws):
        _img(ax, GRIDS / "main" / f"w{w:g}.png", f"$w={w:g}$" + (" (null label)" if w == 0 else ""))
    fig.tight_layout()
    save(fig, "fig03_cfg_grids")


def fig04_wsweep():
    plt = _plt()
    m = R("main")
    if m is None:
        return
    rows = m["w_sweep"]
    ws = [r["w"] for r in rows]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0))
    axes[0].plot(ws, [r["acc"] for r in rows], "o-", ms=3)
    axes[0].set_ylabel("class accuracy of samples")
    axes[1].plot(ws, [r["fd"] for r in rows], "o-", c="C3", ms=3)
    axes[1].axhline(m["fd_floor"], c="0.5", ls=":", lw=0.8, label="real test images")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Frechet distance (classifier features)")
    axes[1].legend(fontsize=7)
    axes[2].plot(ws, [r["div"] for r in rows], "o-", c="C2", ms=3, label="within-class diversity / real")
    axes[2].plot(ws, [r["nn_ratio"] for r in rows], "s--", c="C4", ms=3, label="NN distance to train / test baseline")
    axes[2].axhline(1, c="k", lw=0.6, ls=":")
    axes[2].legend(fontsize=7)
    for ax in axes[:3]:
        ax.set_xlabel("guidance $w$")
    ax = axes[3]
    g = [r for r in rows if r["w"] >= 1]
    ax.plot([r["div"] for r in g], [r["fd"] for r in g], "-", c="0.6", lw=0.8)
    sc = ax.scatter([r["div"] for r in g], [r["fd"] for r in g], c=[r["w"] for r in g], cmap="viridis", s=18, zorder=3)
    for r in g:
        if r["w"] in (1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
            ax.annotate(f"w={r['w']:g}", (r["div"], r["fd"]), fontsize=6, xytext=(4, 2), textcoords="offset points")
    ax.set_yscale("log")
    ax.set_xlim(right=max(r["div"] for r in g) + 0.08)
    ax.set_xlabel("within-class diversity (1 = real data)")
    ax.set_ylabel("FD")
    ax.set_title("FD tracks the loss of diversity ($w\\geq1$)")
    fig.colorbar(sc, ax=ax, label="$w$")
    raw = {r["w"]: r for r in m["w_sweep_raw"]}
    for w, mk in ((1.0, "x"), (3.0, "+")):
        if w in raw:
            axes[1].plot([w], [raw[w]["fd"]], mk, c="k", ms=7, label=f"no EMA, w={w:g}")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig04_cfg_sweep")


def fig05_steps():
    plt = _plt()
    m = R("main")
    if m is None:
        return
    fig = plt.figure(figsize=(12, 4.2))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.25, 1])
    for j, key in enumerate(("fd", "acc")):
        ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
        for name, c in (("steps_euler", "C0"), ("steps_heun", "C1")):
            rows = m[name]
            ax.plot([r["nfe"] for r in rows], [r[key] for r in rows], "o-", c=c, ms=3, label=name.split("_")[1].capitalize())
        ax.set_xscale("log", base=2)
        ax.set_xlabel("network evaluations (CFG counts 2 per step)")
        ax.set_ylabel({"fd": "Frechet distance", "acc": "class accuracy"}[key])
        if key == "fd":
            ax.set_yscale("log")
            ax.axhline(m["fd_floor"], c="0.5", ls=":", lw=0.8)
        ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[0, 4])
    rows = m["steps_euler"]
    ax.plot([r["nfe"] for r in rows], [r["sample_sec"] for r in rows], "o-", ms=3)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("NFE")
    ax.set_ylabel("seconds / 5000 samples")
    for j, s in enumerate((1, 2, 4, 8, 32)):
        _img(fig.add_subplot(gs[1, j]), GRIDS / "main" / f"euler{s}.png", f"Euler {s} step" + ("s" if s > 1 else ""))
    fig.tight_layout()
    save(fig, "fig05_steps")


def fig06_trajectory():
    plt = _plt()
    p = GRIDS / "main" / "trajectory.png"
    if not p.exists():
        return
    fig, ax = plt.subplots(figsize=(4.2, 7))
    _img(ax, p)
    ax.set_title("$x_t$ along the $w=3$ ODE, $t$ = 0, .2, .4, .6, .8, .999", fontsize=8)
    save(fig, "fig06_trajectory")


def _final_loss(r, k=20):
    v = r["hist"]["loss"][-k:]
    return sum(v) / len(v)


def fig07_conditioning():
    plt = _plt()
    variants = [("adaln_zero", "adaLN-Zero"), ("adaln", "adaLN (random init)"), ("add", "additive (no modulation)")]
    if R("cond-adaln_zero-s0") is None:
        return
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0))
    for key, lab in variants + [("nopos", "adaLN-Zero, no pos. emb.")]:
        names = [f"cond-{key}-s{s}" for s in (0, 1)] if key != "nopos" else ["cond-nopos-s0"]
        rs = [R(n) for n in names if R(n)]
        if not rs:
            continue
        hs = [r["hist"] for r in rs if r["hist"].get("loss")]  # eval-only reruns have no loss history
        if hs:
            import numpy as np
            L = np.mean([h["loss"] for h in hs], 0)
            axes[0].plot(hs[0]["step"], L, lw=0.9, c=COND_C[key], label=lab)
            axes[1].plot(hs[0]["step"][:40], L[:40], lw=0.9, c=COND_C[key])
        for j, w in enumerate((1.0, 3.0)):
            fd = ms([at_w(r["w_sweep"], w)["fd"] for r in rs])
            acc = ms([at_w(r["w_sweep"], w)["acc"] for r in rs])
            x = list(COND_C).index(key) + 0.2 * (j - 0.5)
            axes[2].bar(x, fd[0], 0.38, yerr=fd[1], color=COND_C[key], alpha=0.5 + 0.5 * j)
            axes[3].bar(x, acc[0], 0.38, yerr=acc[1], color=COND_C[key], alpha=0.5 + 0.5 * j)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("loss (mean of seeds)")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("step (first 2000)")
    axes[1].set_title("early training")
    for ax, lab in ((axes[2], "FD (light: w=1, dark: w=3)"), (axes[3], "accuracy (light: w=1, dark: w=3)")):
        ax.set_xticks(range(4))
        ax.set_xticklabels(["adaLN-0", "adaLN", "add", "no pos"], fontsize=8)
        ax.set_title(lab, fontsize=9)
    axes[2].set_yscale("log")
    lo = min(r["w_sweep"][-1]["acc"] for r in [R(f"cond-{k}-s0") for k in ("adaln_zero", "adaln", "add")] if r)
    axes[3].set_ylim(max(0, lo - 0.1), 1.0)
    fig.tight_layout()
    save(fig, "fig07_conditioning")


def _dit_points():
    """All 10k-step pixel DiTs with eta=0.35 and default conditioning: patch and width/depth sweeps."""
    pts = []
    for n in ["cond-adaln_zero-s1", "patch-p2", "patch-p8"] + [p.stem for p in sorted(RAW.glob("scale-*.json"))]:
        r = R(n)
        if r is None:
            continue
        c = r["cfg"]
        pts.append(dict(name=n, patch=c["patch"], L=c["layers"], d=c["dim"], gflops=r["gflops"], params=r["n_params"],
                        loss=_final_loss(r), fd3=at_w(r["w_sweep"], 3.0)["fd"], acc3=at_w(r["w_sweep"], 3.0)["acc"],
                        fd1=at_w(r["w_sweep"], 1.0)["fd"], sps=r["sec_per_step"]))
    return pts


def fig08_scaling():
    plt = _plt()
    pts = _dit_points()
    if len(pts) < 3:
        return
    fig = plt.figure(figsize=(13, 3.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.25])
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for p in pts:
        c = {2: "C3", 4: "C0", 8: "C2"}[p["patch"]]
        mk = "s" if p["name"].startswith("patch") else "o"
        for ax, key in zip(axes, ("loss", "fd1", "fd3")):
            ax.scatter(p["gflops"], p[key], c=c, marker=mk, s=22, zorder=3)
            ax.annotate(f"p{p['patch']} L{p['L']} d{p['d']}", (p["gflops"], p[key]), fontsize=5.5,
                        xytext=(3, 2), textcoords="offset points")
    for ax, lab in zip(axes, ("final training loss", "FD at w=1", "FD at w=3")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("GFLOPs per forward (one image)")
        ax.set_ylabel(lab)
    axes[0].set_title("blue: p4, red: p2, green: p8", fontsize=8)
    ax = fig.add_subplot(gs[0, 3])
    for patch in (2, 4, 8):
        q = [p for p in pts if p["patch"] == patch and p["d"] == 256 and p["L"] == 6]
        if q:
            ax.bar(str(patch), q[0]["sps"] * 1000, color={2: "C3", 4: "C0", 8: "C2"}[patch])
            ax.annotate(f"{(32 // patch) ** 2} tokens\nFD3={q[0]['fd3']:.1f}", (str(patch), q[0]["sps"] * 1000),
                        ha="center", fontsize=7, xytext=(0, 3), textcoords="offset points")
    ax.set_xlabel("patch size (L6, d256)")
    ax.set_ylabel("ms / training step (shared GPU)")
    fig.tight_layout()
    save(fig, "fig08_scaling")


def fig09_eta():
    plt = _plt()
    names = [("eta-0.05", 0.05), ("eta-0.1", 0.1), ("eta-0.2", 0.2), ("cond-adaln_zero-s0", 0.35), ("eta-0.5", 0.5), ("eta-0.8", 0.8)]
    rs = [(e, R(n)) for n, e in names if R(n)]
    if len(rs) < 3:
        return
    import matplotlib.cm as cm
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0))
    for i, (e, r) in enumerate(rs):
        c = cm.viridis(i / max(1, len(rs) - 1))
        ws = [q["w"] for q in r["w_sweep"]]
        axes[0].plot(ws, [q["fd"] for q in r["w_sweep"]], "o-", c=c, ms=3, label=f"$\\eta$={e}")
        axes[1].plot(ws, [q["acc"] for q in r["w_sweep"]], "o-", c=c, ms=3)
    axes[0].set_yscale("log")
    for ax, lab in zip(axes[:2], ("FD", "class accuracy")):
        ax.set_xlabel("guidance $w$")
        ax.set_ylabel(lab)
    axes[0].legend(fontsize=7)
    es = [e for e, _ in rs]
    axes[2].plot(es, [r["uncond"]["fd"] for _, r in rs], "o-", c="C3", ms=3, label="unconditional (null label) FD")
    axes[2].plot(es, [at_w(r["w_sweep"], 1.0)["fd"] for _, r in rs], "s-", c="C0", ms=3, label="conditional w=1 FD")
    axes[2].set_xlabel("label dropout $\\eta$")
    axes[2].set_yscale("log")
    axes[2].legend(fontsize=7)
    axes[3].plot(es, [r["uncond"]["class_entropy"] for _, r in rs], "o-", c="C2", ms=3)
    axes[3].set_xlabel("label dropout $\\eta$")
    axes[3].set_ylabel("class entropy of null-label samples (1 = uniform)")
    fig.tight_layout()
    save(fig, "fig09_eta")


VAES = ["vae-b0.1", "vae-b1", "vae-b10", "vae-b100", "vae-b10-c16", "vae-b10-c4"]


def fig10_vae():
    plt = _plt()
    rs = [(n, R(n)) for n in VAES if R(n)]
    if len(rs) < 2:
        return
    fig = plt.figure(figsize=(13, 8.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.75])
    axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
    betas = [(n, r) for n, r in rs if r["cfg"]["latent"] is None]
    b = [r["cfg"]["beta"] for _, r in betas]
    axes[0].plot([r["kl_per_dim"] * 2048 for _, r in betas], [r["test_mse"] for _, r in betas], "o-", ms=4)
    for n, r in rs:
        dims = 1
        for s in r["latent_shape"]:
            dims *= s
        axes[0].annotate(n.replace("vae-", ""), (r["kl_per_dim"] * dims, r["test_mse"]), fontsize=7,
                         xytext=(3, 2), textcoords="offset points")
        if r["cfg"]["latent"] is not None:
            axes[0].plot([r["kl_per_dim"] * dims], [r["test_mse"]], "s", c="C1", ms=5)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("rate: KL per image (nats)")
    axes[0].set_ylabel("distortion: test MSE (normalised pixels)")
    axes[0].set_title("rate-distortion")
    axes[1].plot(b, [r["active_frac"] for _, r in betas], "o-", ms=4, label="active latent dims")
    axes[1].plot(b, [r["latent_std_global"] for _, r in betas], "s--", ms=4, label="std of $z_{mean}$")
    axes[1].plot(b, [r["z_logvar"] for _, r in betas], "^:", ms=4, label="encoder log-variance")
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"$\beta$")
    axes[1].legend(fontsize=7)
    axes[2].plot(b, [r["recon_metrics"]["fd"] for _, r in betas], "o-", ms=4, label="reconstructions")
    axes[2].plot(b, [r["prior_metrics"]["fd"] for _, r in betas], "s-", c="C3", ms=4, label=r"decode $z\sim\mathcal{N}(0,I)$")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel(r"$\beta$")
    axes[2].set_ylabel("FD")
    axes[2].legend(fontsize=7)
    axes[3].plot(b, [r["recon_metrics"]["acc"] for _, r in betas], "o-", ms=4, label="class acc of reconstructions")
    axes[3].plot(b, [r["prior_metrics"]["class_entropy"] for _, r in betas], "s-", c="C3", ms=4,
                 label="class entropy of prior samples")
    axes[3].set_xscale("log")
    axes[3].set_xlabel(r"$\beta$")
    axes[3].legend(fontsize=7)
    for j, n in enumerate(["vae-b0.1", "vae-b1", "vae-b10", "vae-b100"]):
        sub = gs[1, j].subgridspec(3, 1, height_ratios=[0.45, 1.1, 2.6])
        if (GRIDS / n / "recon.png").exists():
            _img(fig.add_subplot(sub[0]), GRIDS / n / "recon.png", f"{n}: test (top) / recon")
            _img(fig.add_subplot(sub[1]), GRIDS / n / "interp.png", "latent interpolation")
            _img(fig.add_subplot(sub[2]), GRIDS / n / "prior.png", r"decoded $z\sim\mathcal{N}(0,I)$ (first 100)")
    fig.tight_layout()
    save(fig, "fig10_vae")


LDMS = [("ldm-b10-raw", "β10 raw (starter)"), ("ldm-b10-std", "β10 standardised"), ("ldm-b10-sample", "β10 std, posterior sample"),
        ("ldm-b0.1-std", "β0.1 std"), ("ldm-b1-std", "β1 std"), ("ldm-b100-std", "β100 std"),
        ("ldm-b10-c16-std", "β10 c16 std"), ("ldm-b10-c4-std", "β10 c4 std")]


def fig11_ldm():
    plt = _plt()
    rs = [(n, lab, R(n)) for n, lab in LDMS if R(n)]
    if len(rs) < 2:
        return
    fig = plt.figure(figsize=(13, 6.0))
    gs = fig.add_gridspec(2, 4)
    ax0, ax1, ax2, ax3 = (fig.add_subplot(gs[0, i]) for i in range(4))
    for i, (n, lab, r) in enumerate(rs):
        ws = [q["w"] for q in r["w_sweep"]]
        ax0.plot(ws, [q["fd"] for q in r["w_sweep"]], "o-", ms=3, c=f"C{i}", label=lab)
        ax1.plot(ws, [q["acc"] for q in r["w_sweep"]], "o-", ms=3, c=f"C{i}")
    m = R("main")
    if m:
        sel = [q for q in m["w_sweep"] if q["w"] in (0.0, 1.0, 2.0, 3.0, 5.0)]
        ax0.plot([q["w"] for q in sel], [q["fd"] for q in sel], "k--", lw=1, label="pixel DiT (main)")
        ax1.plot([q["w"] for q in sel], [q["acc"] for q in sel], "k--", lw=1)
    ax0.set_yscale("log")
    ax0.set_xlabel("guidance $w$")
    ax0.set_ylabel("FD (decoded)")
    ax1.set_xlabel("guidance $w$")
    ax1.set_ylabel("class accuracy")
    h, l = ax0.get_legend_handles_labels()
    ax1.legend(h, l, fontsize=6, loc="center right")
    best = [min(r["w_sweep"], key=lambda q: q["fd"]) for _, _, r in rs]
    names = [f"{lab} (w={q['w']:g})" for (_, lab, _), q in zip(rs, best)]
    ax2.barh(names, [q["fd"] for q in best], color=[f"C{i}" for i in range(len(rs))], alpha=0.85)
    ax2.scatter([r["vae_ceiling"]["fd"] for _, _, r in rs], range(len(rs)), marker="|", s=250, c="k", zorder=3,
                label="VAE reconstruction of test images")
    ax2.set_xscale("log")
    ax2.set_xlabel("best FD over w (bars); reconstruction FD (|)")
    ax2.tick_params(axis="y", labelsize=7)
    ax2.legend(fontsize=6, loc="upper right")
    if m:
        pix = dict(sec_per_step=m["sec_per_step"], gflops=m["gflops"], sample=at_w(m["w_sweep"], 3.0)["sample_sec"])
        lat = rs[0][2]
        lat_ = dict(sec_per_step=lat["sec_per_step"], gflops=lat["gflops"], sample=at_w(lat["w_sweep"], 3.0)["sample_sec"])
        keys = ["gflops", "sample"]
        x = range(len(keys))
        ax3.bar([i - 0.2 for i in x], [pix[k] for k in keys], 0.4, label="pixel DiT p4 (64 tokens)")
        ax3.bar([i + 0.2 for i in x], [lat_[k] for k in keys], 0.4, label="latent DiT p1 (16 tokens, incl. decode)")
        ax3.set_xticks(list(x))
        ax3.set_xticklabels(["GFLOPs / forward", "sec / 5000 samples (w=3, 50 steps)"], fontsize=7)
        ax3.legend(fontsize=6)
        ax3.set_title("cost (same width/depth: L8 d256)")
    for j, n in enumerate(["ldm-b10-raw", "ldm-b10-std", "ldm-b1-std", "ldm-b10-c4-std"]):
        if (GRIDS / n / "w3.png").exists():
            _img(fig.add_subplot(gs[1, j]), GRIDS / n / "w3.png", f"{dict(LDMS)[n]}, w=3")
    fig.tight_layout()
    save(fig, "fig11_ldm")


def _mem_rows():
    rows = []
    for p in sorted(RAW.glob("mem-*.json")):
        r = json.loads(p.read_text())
        cfg = r["cfg"]
        if "memorisation" not in r:
            continue
        w1 = next(q for q in r["w_sweep"] if q["w"] == 1.0 and q.get("steps", 50) == 50)
        rows.append({
            "name": r["name"], "n": cfg["n_train"], "layers": cfg["layers"], "dim": cfg["dim"],
            "steps": cfg["steps"], "seed": cfg["seed"], "params": r["n_params"],
            "copy": r["memorisation"]["copy_frac"], "copy_test": r["memorisation"]["copy_frac_test"],
            "nn": r["memorisation"]["nn_ratio_sub"], "fd": w1["fd"], "acc": w1["acc"], "div": w1["div"],
        })
    return rows


def fig14_memorisation():
    """Small training subsets: copy fraction against held-out nearest-neighbour distance."""
    plt = _plt()
    rows = [r for r in _mem_rows() if r["steps"] == 10000]
    if not rows:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.5))
    specs = []
    for layers, dim, label, color in ((4, 128, "L4 d128 (1.25M)", "C0"), (6, 256, "L6 d256 (7.3M)", "C1")):
        group = [r for r in rows if r["layers"] == layers and r["dim"] == dim]
        if not group:
            continue
        specs.append((group, label, color))
    for group, label, color in specs:
        Ns = sorted({r["n"] for r in group})
        ys, yerr, nn, nne, fd, fde = [], [], [], [], [], []
        for n in Ns:
            part = [r for r in group if r["n"] == n]
            ys.append(ms(r["copy"] for r in part))
            nn.append(ms(r["nn"] for r in part))
            fd.append(ms(r["fd"] for r in part))
        axes[0].errorbar(Ns, [a for a, _ in ys], yerr=[b for _, b in ys], fmt="o-", ms=4, capsize=2, color=color, label=label)
        axes[1].errorbar(Ns, [a for a, _ in nn], yerr=[b for _, b in nn], fmt="o-", ms=4, capsize=2, color=color, label=label)
        axes[2].errorbar(Ns, [a for a, _ in fd], yerr=[b for _, b in fd], fmt="o-", ms=4, capsize=2, color=color, label=label)
    base = ms(r["copy_test"] for r in rows)
    axes[0].axhline(base[0], color="k", ls=":", lw=0.8, label=f"test images ({base[0]:.2f})")
    axes[0].set(xscale="log", xlabel="training-set size N", ylabel="fraction closer than 0.5 x test NN",
                title="(a) copies of the training subset")
    axes[1].axhline(1.0, color="k", ls=":", lw=0.8)
    axes[1].set(xscale="log", xlabel="training-set size N", ylabel="median NN distance / test NN distance",
                title="(b) 1 = same as held-out images")
    axes[2].set(xscale="log", yscale="log", xlabel="training-set size N", ylabel="FD at w=1 (50 steps)",
                title="(c) distribution distance")
    for ax in axes:
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig14_memorisation")


def fig15_ema():
    """EMA decay on the 6-layer DiT. Decay 0.999 is the existing conditioning run, not a new training."""
    plt = _plt()
    rows = []
    for name, decay in (("ema-0", 0.0), ("ema-0.9", 0.9), ("ema-0.99", 0.99),
                        ("cond-adaln_zero-s0", 0.999), ("ema-0.9999", 0.9999)):
        r = R(name)
        if r is None or "w_sweep" not in r:
            continue
        w1 = next(q for q in r["w_sweep"] if q["w"] == 1.0 and q.get("steps", 50) == 50)
        w3 = next(q for q in r["w_sweep"] if q["w"] == 3.0 and q.get("steps", 50) == 50)
        rows.append((decay, w1, w3))
    if len(rows) < 2:
        return
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    xs = list(range(len(rows)))
    ax.plot(xs, [w["fd"] for _, w, _ in rows], "o-", label="w=1")
    ax.plot(xs, [w["fd"] for _, _, w in rows], "s--", label="w=3")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(["none" if d == 0 else f"{d:g}" for d, _, _ in rows])
    ax.set_xlabel("EMA decay")
    ax.set_ylabel("FD")
    ax.set_title("same 6-layer DiT, 10k steps")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig15_ema")


def fig16_mem_steps():
    """Copying on the small DiT appears only after the samples stop being noise."""
    plt = _plt()
    rows = [r for r in _mem_rows() if r["layers"] == 4 and r["dim"] == 128 and r["seed"] == 0]
    if len({r["steps"] for r in rows}) < 3:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    for n, color in ((100, "C0"), (1000, "C1")):
        part = sorted((r for r in rows if r["n"] == n), key=lambda r: r["steps"])
        if len(part) < 2:
            continue
        xs = [r["steps"] for r in part]
        axes[0].plot(xs, [r["copy"] for r in part], "o-", color=color, ms=4, label=f"N={n}")
        axes[1].plot(xs, [r["fd"] for r in part], "o-", color=color, ms=4, label=f"N={n}")
    axes[0].set(xscale="log", xlabel="training steps", ylabel="copy fraction",
                title="(a) copies, L4 d128, seed 0")
    axes[1].set(xscale="log", yscale="log", xlabel="training steps", ylabel="FD at w=1",
                title="(b) FD falls only after several thousand steps")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig16_mem_steps")


FIGS = [fig01_gmm, fig02_training, fig03_grids, fig04_wsweep, fig05_steps, fig06_trajectory, fig07_conditioning,
        fig08_scaling, fig09_eta, fig10_vae, fig11_ldm, fig12_interval, fig13_universal,
        fig14_memorisation, fig15_ema, fig16_mem_steps]


def _run(i):
    FIGS[i]()
    return FIGS[i].__name__


def summary():
    out = {}
    for p in sorted(RAW.glob("*.json")):
        r = json.loads(p.read_text())
        s = {k: r[k] for k in ("n_params", "gflops", "sec_per_step", "test_mse", "kl_per_dim", "active_frac",
                               "latent_std_global", "z_logvar", "x_logvar", "fd_floor") if k in r}
        if "hist" in r and r["hist"].get("loss"):
            s["final_loss"] = _final_loss(r)
        for k in ("w_sweep", "steps_euler", "steps_heun", "w_sweep_raw"):
            if k in r:
                s[k] = [{a: (round(b, 4) if isinstance(b, float) else b) for a, b in q.items()} for q in r[k]]
        for k in ("uncond", "vae_ceiling", "recon_metrics", "prior_metrics"):
            if k in r:
                s[k] = {a: round(b, 4) for a, b in r[k].items()}
        if p.stem == "gmm":
            s = {sv: [{"w": q["w"], **{f"{m}_std_ratio": round(q[m]["std_ratio"], 3) for m in ("exact", "tilted", "net")},
                       **{f"{m}_radial_mean": round(q[m]["radial_mean"], 3) for m in ("exact", "tilted")}}
                      for q in d["rows"]] for sv, d in r["settings"].items()}
        out[p.stem] = s
    (ROOT / "artifacts" / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def main():
    with ProcessPoolExecutor(max_workers=8) as ex:
        for name in ex.map(_run, range(len(FIGS))):
            print("ok", name, flush=True)
    summary()
    print("summary.json written")


if __name__ == "__main__":
    main()
