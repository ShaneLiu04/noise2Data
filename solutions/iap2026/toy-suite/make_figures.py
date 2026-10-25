"""Aggregate artifacts/raw into figures, summary.json and RESULTS.md.

    python make_figures.py
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "artifacts" / "raw"
FIG = ROOT / "artifacts" / "figures"

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def load(family: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((RAW / family).glob("*.json"))]


def ms(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def fmt(values: list[float], digits: int = 3) -> str:
    m, s = ms(values)
    return f"{m:.{digits}f} ± {s:.{digits}f}"


SURVEY_FIG = ROOT.parents[2] / "reports" / "survey" / "figures"


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    SURVEY_FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name)
    fig.savefig(SURVEY_FIG / ("toy_" + name.replace(".png", ".pdf")))
    plt.close(fig)


# --------------------------------------------------------------------------- fm


def fm_section(summary: dict, md: list[str]) -> None:
    runs = load("fm")
    groups = defaultdict(list)
    for r in runs:
        groups[(r["job"]["dataset"], r["job"]["schedule"])].append(r)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    md += ["## Flow matching: steps and schedule", "",
           "Sliced W2 to held-out data, 5000 samples, mean ± std over seeds. `floor` is the distance between two independent data samples.", "",
           "| data | schedule | floor | 1 step | 4 steps | 16 steps | 128 steps | Heun 16 NFE | seeds |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    fm_sum = {}
    for ax, ds in zip(axes, ("checkerboard", "ring")):
        floors = []
        for sch, color in (("linear", "C0"), ("cosine", "C1")):
            rs = groups.get((ds, sch), [])
            if not rs:
                continue
            steps = sorted(int(k) for k in rs[0]["euler"])
            mean = [ms([r["euler"][str(n)] for r in rs])[0] for n in steps]
            std = [ms([r["euler"][str(n)] for r in rs])[1] for n in steps]
            ax.errorbar(steps, mean, yerr=std, marker="o", ms=3, color=color, label=f"Euler, {sch}")
            if sch == "linear":
                nfe = sorted(int(k) for k in rs[0]["heun_nfe"])
                hm = [ms([r["heun_nfe"][str(n)] for r in rs])[0] for n in nfe]
                ax.plot(nfe, hm, marker="s", ms=3, ls="--", color="C2", label="Heun, linear (x = NFE)")
            floors += [r["floor"] for r in rs]
            row = {str(n): ms([r["euler"][str(n)] for r in rs]) for n in steps}
            heun16 = [r["heun_nfe"]["16"] for r in rs]
            fm_sum[f"{ds}_{sch}"] = {"euler": row, "heun_nfe16": ms(heun16), "floor": ms([r["floor"] for r in rs]), "seeds": len(rs)}
            md.append(
                f"| {ds} | {sch} | {fmt([r['floor'] for r in rs])} | {fmt([r['euler']['1'] for r in rs])} | "
                f"{fmt([r['euler']['4'] for r in rs])} | {fmt([r['euler']['16'] for r in rs])} | "
                f"{fmt([r['euler']['128'] for r in rs])} | {fmt(heun16)} | {len(rs)} |"
            )
        if floors:
            ax.axhline(ms(floors)[0], color="k", ls=":", lw=1, label="data floor")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Euler steps (network evaluations)")
        ax.set_ylabel("sliced W2 to data")
        ax.set_title(ds)
        ax.legend(fontsize=7)
    save(fig, "fig1_steps_vs_quality.png")
    summary["fm"] = fm_sum
    md.append("")

    seed0 = next((r for r in runs if r["job"]["dataset"] == "checkerboard" and r["job"]["schedule"] == "linear" and "scatter" in r), None)
    if seed0:
        sc = seed0["scatter"]
        panels = [("data", "data"), ("euler_1", "1 Euler step"), ("euler_4", "4 steps"), ("euler_128", "128 steps")]
        fig, axes = plt.subplots(1, 4, figsize=(10, 2.7))
        for ax, (key, title) in zip(axes, panels):
            pts = sc[key]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=1, alpha=0.5)
            ax.set_xlim(-2.6, 2.6)
            ax.set_ylim(-2.6, 2.6)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title)
        save(fig, "fig2_checkerboard_samples.png")

    sde_runs = [r for r in runs if "sde" in r and r["job"]["dataset"] == "checkerboard"]
    if sde_runs:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        table = defaultdict(list)
        for r in sde_runs:
            for d in r["sde"]:
                table[(d["sigma"], d["steps"], d["variant"])].append(d["sw2"])
        sigmas = sorted({k[0] for k in table if k[2] == "correct"})
        for n, color in zip((8, 32, 128), ("C0", "C1", "C2")):
            m = [ms(table[(s, n, "correct")])[0] for s in sigmas]
            e = [ms(table[(s, n, "correct")])[1] for s in sigmas]
            axes[0].errorbar(sigmas, m, yerr=e, marker="o", ms=3, color=color, label=f"{n} steps")
        axes[0].set_xlabel("sigma  (sigma_t = sigma * beta_t)")
        axes[0].set_ylabel("sliced W2 to data")
        axes[0].set_title("SDE sampling of the same velocity field")
        axes[0].legend(fontsize=7)

        variants = [("correct", "correct"), ("no_correction", "no score term"), ("no_half", "sigma^2 instead of sigma^2/2"), ("h_noise", "h instead of sqrt(h)")]
        width = 0.2
        for j, (v, label) in enumerate(variants):
            xs = [i + (j - 1.5) * width for i in range(2)]
            vals = [ms(table[(s, 128, v)]) for s in (1.0, 2.0)]
            axes[1].bar(xs, [a for a, _ in vals], width, yerr=[b for _, b in vals], label=label)
        axes[1].set_xticks([0, 1])
        axes[1].set_xticklabels(["sigma=1", "sigma=2"])
        axes[1].set_ylabel("sliced W2 to data (128 steps)")
        axes[1].set_title("Bugs in the SDE drift")
        axes[1].legend(fontsize=7)
        save(fig, "fig3_sde_sigma_and_bugs.png")

        sde_sum = {f"{s}_{n}_{v}": ms(vals) for (s, n, v), vals in table.items()}
        summary["sde"] = sde_sum
        md += ["## SDE sampling on checkerboard (linear path)", "",
               "`sigma_t = sigma * beta_t`. Drift is `u + sigma_t^2/2 * score`, score converted from the learned velocity.", "",
               "| sigma | 8 steps | 32 steps | 128 steps |", "| --- | --- | --- | --- |"]
        for s in sigmas:
            md.append(f"| {s} | " + " | ".join(fmt(table[(s, n, 'correct')]) for n in (8, 32, 128)) + " |")
        md += ["", "| variant (128 steps) | sigma=1 | sigma=2 |", "| --- | --- | --- |"]
        for v, label in variants:
            md.append(f"| {label} | {fmt(table[(1.0, 128, v)])} | {fmt(table[(2.0, 128, v)])} |")
        md.append("")


# --------------------------------------------------------------------------- cfg


def cfg_section(summary: dict, md: list[str]) -> None:
    runs = load("cfg")
    if not runs:
        return
    by_eta = defaultdict(list)
    for r in runs:
        by_eta[r["job"]["eta"]].append(r)
    ws = [row["w"] for row in runs[0]["rows"]]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    keys = [("adherence", "class adherence"), ("std_ratio", "within-class std / true std"), ("cond_sw2", "sliced W2 to true p(x|y)")]
    cfg_sum = {}
    for i, eta in enumerate(sorted(by_eta)):
        rs = by_eta[eta]
        cfg_sum[str(eta)] = {}
        for ax, (key, label) in zip(axes, keys):
            vals = [[r["rows"][j][key] for r in rs] for j in range(len(ws))]
            m = [ms(v)[0] for v in vals]
            e = [ms(v)[1] for v in vals]
            ax.errorbar(ws, m, yerr=e, marker="o", ms=3, color=f"C{i}", label=f"eta={eta}")
            ax.set_xlabel("guidance w")
            ax.set_ylabel(label)
            cfg_sum[str(eta)][key] = {str(w): ms(v) for w, v in zip(ws, vals)}
    true_adh = ms([r["true_adherence"] for r in runs])[0]
    axes[0].axhline(true_adh, color="k", ls=":", lw=1, label="true data")
    axes[1].axhline(1.0, color="k", ls=":", lw=1)
    axes[2].set_yscale("log")
    for ax in axes:
        ax.axvline(1.0, color="grey", lw=0.8)
    axes[0].legend(fontsize=7)
    axes[0].set_title("8 Gaussian classes, std 0.35, 64 Euler steps", fontsize=8)
    save(fig, "fig4_cfg_tradeoff.png")
    summary["cfg"] = {"by_eta": cfg_sum, "true_adherence": true_adh}

    md += ["## Classifier-free guidance", "",
           f"8 classes on a ring, std 0.35. True-data adherence (nearest center equals label) is {true_adh:.3f}.", "",
           "| eta | w | adherence | std ratio | W2 to p(x|y) |", "| --- | --- | --- | --- | --- |"]
    for eta in sorted(by_eta):
        rs = by_eta[eta]
        for j, w in enumerate(ws):
            if w not in (0.0, 1.0, 2.0, 4.0):
                continue
            md.append(
                f"| {eta} | {w} | {fmt([r['rows'][j]['adherence'] for r in rs])} | "
                f"{fmt([r['rows'][j]['std_ratio'] for r in rs], 2)} | {fmt([r['rows'][j]['cond_sw2'] for r in rs])} |"
            )
    md.append("")


# --------------------------------------------------------------------------- latent


def latent_section(summary: dict, md: list[str]) -> None:
    runs = load("latent")
    if not runs:
        return
    by = defaultdict(list)
    for r in runs:
        by[r["job"]["mode"]].append(r)
    modes = [m for m in ("ambient", "pca8", "pca2") if m in by]
    labels = {"ambient": "64-D ambient", "pca8": "PCA latent k=8", "pca2": "PCA latent k=2"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, (key, title) in zip(axes, [("plane_sw2", "in-plane sliced W2"), ("off_plane_rms", "off-plane RMS"), ("train_ms_per_step", "train ms / step (1 thread)")]):
        vals = [ms([r[key] for r in by[m]]) for m in modes]
        ax.bar(range(len(modes)), [v[0] for v in vals], yerr=[v[1] for v in vals], color=["C3", "C1", "C0"][: len(modes)])
        ax.set_xticks(range(len(modes)))
        ax.set_xticklabels([labels[m] for m in modes], fontsize=7)
        ax.set_title(title)
        if key == "off_plane_rms":
            ax.axhline(ms([r["data_off_plane_rms"] for r in runs])[0], color="k", ls=":", lw=1, label="data")
            ax.legend(fontsize=7)
    save(fig, "fig5_latent_vs_ambient.png")
    summary["latent"] = {m: {k: ms([r[k] for r in by[m]]) for k in ("plane_sw2", "off_plane_rms", "train_ms_per_step", "sample_ms")} for m in modes}
    summary["latent"]["data_off_plane_rms"] = ms([r["data_off_plane_rms"] for r in runs])
    md += ["## Latent vs ambient", "",
           "Checkerboard embedded in a random 2-D plane of R^64 plus N(0, 0.02^2) noise. Same MLP width, same 4000 steps, 64 Euler steps.", "",
           "| space | in-plane W2 | off-plane RMS | train ms/step |", "| --- | --- | --- | --- |"]
    for m in modes:
        rs = by[m]
        md.append(f"| {labels[m]} | {fmt([r['plane_sw2'] for r in rs])} | {fmt([r['off_plane_rms'] for r in rs])} | {fmt([r['train_ms_per_step'] for r in rs], 1)} |")
    md.append(f"\nData off-plane RMS: {fmt([r['data_off_plane_rms'] for r in runs])}.\n")


# --------------------------------------------------------------------------- discrete


def discrete_section(summary: dict, md: list[str]) -> None:
    runs = load("discrete")
    if not runs:
        return
    steps = [row["steps"] for row in runs[0]["rows"]]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
    disc = {}
    for ax, (key, title) in zip(axes, [("invalid_pair", "invalid adjacent pairs"), ("valid_sequence", "fully valid sequences")]):
        vals = [[r["rows"][j][key] for r in runs] for j in range(len(steps))]
        ax.errorbar(steps, [ms(v)[0] for v in vals], yerr=[ms(v)[1] for v in vals], marker="o", ms=3)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("sampling steps (length 8)")
        ax.set_title(title)
        disc[key] = {str(s): ms(v) for s, v in zip(steps, vals)}
    axes[0].axhline(4 / 6, color="k", ls=":", lw=1, label="independent tokens, 4/6")
    axes[0].legend(fontsize=7)
    save(fig, "fig6_discrete_steps.png")
    summary["discrete"] = disc
    md += ["## Masked discrete flow matching", "",
           "Length 8, vocab 6, `x_{i+1} - x_i in {0, 1} (mod 6)`. Truth has 0 invalid pairs.", "",
           "| steps | tokens / step | invalid pairs | valid sequences | unigram TV |", "| --- | --- | --- | --- | --- |"]
    for j, s in enumerate(steps):
        md.append(
            f"| {s} | {runs[0]['rows'][j]['tokens_per_step']:g} | {fmt([r['rows'][j]['invalid_pair'] for r in runs])} | "
            f"{fmt([r['rows'][j]['valid_sequence'] for r in runs])} | {fmt([r['rows'][j]['unigram_tv'] for r in runs])} |"
        )
    md.append("")


# --------------------------------------------------------------------------- integrator


def integrator_section(summary: dict, md: list[str]) -> None:
    runs = load("integrator")
    if not runs:
        return
    r = runs[0]
    o = r["order"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
    axes[0].loglog(o["n_steps"], o["euler_err"], "o-", ms=3, label="Euler")
    axes[0].loglog(o["n_steps"], o["heun_err"], "s-", ms=3, label="Heun")
    axes[0].set_xlabel("steps")
    axes[0].set_ylabel("|X_1 - exp(-2)|")
    axes[0].set_title("u(x) = -2x")
    axes[0].legend(fontsize=7)
    for noise, marker in (("sqrt_h", "o"), ("h", "s")):
        rows = [x for x in r["ou"] if x["noise"] == noise]
        axes[1].plot([x["h"] for x in rows], [x["empirical_var"] for x in rows], marker + "-", ms=4, label=f"noise * {noise.replace('_', ' ')}")
        axes[1].plot([x["h"] for x in rows], [x["discrete_theory"] for x in rows], "k" + marker, mfc="none", ms=7)
    axes[1].axhline(r["continuous_var"], color="k", ls=":", lw=1, label="sigma^2 / (2 theta)")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("step h")
    axes[1].set_ylabel("stationary variance")
    axes[1].set_title("Euler-Maruyama on OU (theta=0.5, sigma=1)")
    axes[1].legend(fontsize=7)
    save(fig, "fig7_integrators.png")

    n = o["n_steps"]
    i64, i128 = n.index(64), n.index(128)
    summary["integrator"] = {
        "euler_ratio_64_128": o["euler_err"][i64] / o["euler_err"][i128],
        "heun_ratio_64_128": o["heun_err"][i64] / o["heun_err"][i128],
        "ou": r["ou"],
        "continuous_var": r["continuous_var"],
    }
    md += ["## Integrators", "",
           f"Halving h from 1/64 to 1/128 divides Euler error by {summary['integrator']['euler_ratio_64_128']:.2f} and Heun error by {summary['integrator']['heun_ratio_64_128']:.2f}.", "",
           "| h | noise scale | empirical var | discrete theory | continuous |", "| --- | --- | --- | --- | --- |"]
    for x in r["ou"]:
        md.append(f"| {x['h']} | {x['noise']} | {x['empirical_var']:.3f} | {x['discrete_theory']:.3f} | {r['continuous_var']:.3f} |")
    md.append("")


def main() -> None:
    summary: dict = {}
    md = ["# Toy-suite results", "", "Generated by `make_figures.py` from `artifacts/raw/`. Do not edit by hand.", ""]
    quick = any(json.loads(p.read_text()).get("quick") for p in RAW.rglob("*.json"))
    if quick:
        md += ["> Some raw files come from `--quick` runs. Do not cite these numbers.", ""]
    integrator_section(summary, md)
    fm_section(summary, md)
    cfg_section(summary, md)
    latent_section(summary, md)
    discrete_section(summary, md)
    summary["contains_quick_runs"] = quick
    (ROOT / "artifacts" / "summary.json").write_text(json.dumps(summary, indent=1))
    (ROOT / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {len(list(FIG.glob('*.png')))} figures, summary.json, RESULTS.md (quick={quick})")


if __name__ == "__main__":
    main()
