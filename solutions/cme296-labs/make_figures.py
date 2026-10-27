"""CME 296 experiment figures (PNG for README, PDF for the LaTeX report) and artifacts/summary.json.

    python make_figures.py [fig_name ...]

A figure whose raw results are missing is skipped with a message, so this can run while experiments are going.
"""

from __future__ import annotations

import json
import os
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ART = ROOT / ("artifacts_smoke" if os.environ.get("CMEX_QUICK") else "artifacts")
RAW = ART / "raw"
PNG = ART / "figures"
PDF = ROOT.parents[1] / "reports" / "cme296-labs" / "figures" if not os.environ.get("CMEX_QUICK") else PNG
SUMMARY = ART / "summary.json"
BETAS = ("0.25", "0.5", "1.0", "2.0", "4.0")


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 140, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.bbox": "tight", "mathtext.fontset": "cm",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False,
    })
    return plt


def load(family):
    return [json.loads(p.read_text()) for p in sorted((RAW / family).glob("*.json"))]


def ms(v):
    v = [x for x in v if x is not None]
    return (st.mean(v), st.stdev(v)) if len(v) > 1 else (v[0], 0.0)


def save(fig, name):
    PNG.mkdir(parents=True, exist_ok=True)
    PDF.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG / f"{name}.png")
    fig.savefig(PDF / f"{name}.pdf")


def put_summary(key, value):
    s = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    s[key] = value
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(s, indent=1, sort_keys=True))


def _torch():
    sys.path.insert(0, str(ROOT))
    import torch

    torch.set_num_threads(2)
    return torch


def _img(x):
    from cmex.imgdata import MEAN, STD

    return (x * STD + MEAN).clip(0, 1)


# --------------------------------------------------------------------------- distillation

DIST_STYLE = {"teacher": ("C7", "o", "教师 Euler"), "progressive": ("C0", "s", "progressive"),
              "consistency": ("C3", "^", "consistency"), "reflow": ("C2", "D", "reflow 后 Euler")}


def fig_distill():
    rs = load("distill")
    if not rs:
        return print("fig_distill: no results")
    torch = _torch()
    from cmex import toy2d
    from lab2 import metrics

    data, _, _ = toy2d.setting()
    floor = metrics.sliced_w2(data.sample(4000, generator=torch.Generator().manual_seed(1)), toy2d.reference())
    agg = defaultdict(lambda: defaultdict(list))
    for r in rs:
        for row in r["rows"]:
            key = row.get("variant") or r["job"]["method"]
            for k in ("sw2", "precision", "to_teacher"):
                agg[(key, row["steps"])][k].append(row[k])
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    for m, (c, mk, lab) in DIST_STYLE.items():
        key = "reflow" if m == "reflow" else m
        steps = sorted(s for (k, s) in agg if k == key)
        for ax, k in zip(axes, ("sw2", "precision", "to_teacher")):
            ss = [s for s in steps if not (k == "to_teacher" and m == "teacher" and s == 128)]
            mu = [ms(agg[(key, s)][k])[0] for s in ss]
            sd = [ms(agg[(key, s)][k])[1] for s in ss]
            ax.errorbar(ss, mu, sd, color=c, marker=mk, ms=4, capsize=2, label=lab)
    for key, c, mk, lab in (("direct", "C1", "*", "direct（一步回归）"), ("reflow+direct", "C4", "P", "reflow + direct")):
        for ax, k in zip(axes, ("sw2", "precision", "to_teacher")):
            mu, sd = ms(agg[(key, 1)][k])
            ax.errorbar([1], [mu], [sd], color=c, marker=mk, ms=9, ls="none", capsize=2, label=lab)
    t128 = {k: ms(agg[("teacher", 128)][k])[0] for k in ("sw2", "precision")}
    axes[0].axhline(t128["sw2"], color="C7", ls="--", lw=0.8, label="教师 128 步")
    axes[0].axhline(floor, color="k", ls=":", lw=0.8, label="噪声地板")
    axes[1].axhline(t128["precision"], color="C7", ls="--", lw=0.8)
    for ax, ttl in zip(axes, ("SW2 ↓（与数据）", "precision ↑（落在黑格）", "到教师终点的距离 ↓（同一噪声）")):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
        ax.set_xticklabels([1, 2, 4, 8, 16, 32, 64, 128])
        ax.set_xlabel("采样步数（NFE）")
        ax.set_title(ttl)
    axes[0].set_yscale("log")
    axes[2].set_yscale("log")
    axes[0].legend(fontsize=7, ncol=2)
    save(fig, "fig01_distill")
    table = {f"{k}@{s}": {m: round(ms(v)[0], 4) for m, v in d.items()} for (k, s), d in sorted(agg.items())}
    put_summary("distill", {"floor": floor, "table": table})


# --------------------------------------------------------------------------- preference fine-tuning

PREF_STYLE = {"refl": ("C3", "ReFL"), "refl_reg": ("C1", "ReFL + CFM 正则"),
              "dpo_b1": ("C0", "DPO β=1"), "dpo_b10": ("C9", "DPO β=10"), "dpo_b100": ("C7", "DPO β=100"),
              "grpo_kl0": ("C4", "GRPO KL=0"), "grpo_kl0.01": ("C6", "GRPO KL=0.01"),
              "grpo_kl0.1": ("C2", "GRPO KL=0.1")}


def _targets():
    torch = _torch()
    from cmex import toy2d

    return {b: toy2d.pref_metrics(toy2d.tilted_samples(float(b), 4000, seed=0)) for b in BETAS}, toy2d


def _pref_agg():
    by = defaultdict(list)
    for r in load("prefs"):
        by[r["job"]["method"]].append(r)
    out = {}
    for m, rs in by.items():
        n = min(len(r["curve"]) for r in rs)
        out[m] = [{"iter": rs[0]["curve"][i]["iter"],
                   **{k: st.mean(r["curve"][i][k] for r in rs) for k in ("reward", "precision", "entropy", "out_of_box")},
                   "sw2_tilted": {b: st.mean(r["curve"][i]["sw2_tilted"][b] for r in rs) for b in BETAS}}
                  for i in range(n)]
    return by, out


def fig_prefs():
    by, agg = _pref_agg()
    if not agg:
        return print("fig_prefs: no results")
    targets, _ = _targets()
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for m, (c, lab) in PREF_STYLE.items():
        if m not in agg:
            continue
        cur = [p for p in agg[m] if p["reward"] < 2.6]
        for ax, k in zip(axes, ("precision", "entropy")):
            ax.plot([p["reward"] for p in cur], [p[k] for p in cur], "-o", color=c, ms=3, lw=1.2, label=lab)
            if len(cur) < len(agg[m]):
                ax.annotate("", xy=(2.6, cur[-1][k]), xytext=(cur[-1]["reward"], cur[-1][k]),
                            arrowprops=dict(arrowstyle="->", color=c, lw=1))
    for ax, k in zip(axes, ("precision", "entropy")):
        xs = [targets[b]["reward"] for b in BETAS]
        ys = [targets[b][k] for b in BETAS]
        ax.plot(xs, ys, "k*--", ms=9, lw=0.8, label="精确 KL 最优目标 $p^*\\propto p_{data}e^{r/\\beta}$")
        for b, x, y in zip(BETAS, xs, ys):
            ax.annotate(f"β={b}", (x, y), textcoords="offset points", xytext=(3, -10), fontsize=7)
        ax.set_xlabel("平均 reward $r(x)=(x_1+x_2)/5$ →")
        ax.set_xlim(-0.1, 2.7)
    axes[0].set_ylabel("precision（样本仍在数据支撑上）")
    axes[1].set_ylabel("黑格占用熵（多样性）")
    axes[0].set_title("reward–真实性（3 seed 均值；参考模型自身 0.88，目标为 1）", fontsize=8)
    axes[1].set_title("reward–多样性：目标的熵随 β 下降是“应该的”", fontsize=8)
    axes[1].legend(fontsize=7, loc="lower left")
    save(fig, "fig02_prefs_frontier")
    best = {}
    for m, cur in agg.items():
        last = cur[-1]
        best[m] = {"final": {k: round(last[k], 4) for k in ("reward", "precision", "entropy", "out_of_box")},
                   "final_sw2_tilted": {b: round(v, 3) for b, v in last["sw2_tilted"].items()},
                   "best_sw2_tilted": {b: round(min(p["sw2_tilted"][b] for p in cur), 3) for b in BETAS}}
    put_summary("prefs", {"targets": {b: {k: round(v, 4) for k, v in t.items()} for b, t in targets.items()},
                          "methods": best})


def fig_prefs_samples():
    by, _ = _pref_agg()
    if not by:
        return print("fig_prefs_samples: no results")
    torch = _torch()
    from cmex import toy2d

    data, source, _ = toy2d.setting()
    base = toy2d.core.MLPField(2, toy2d.HIDDEN)
    base.load_state_dict(torch.load(ROOT / "checkpoints" / "teacher_seed0_s8000.pt"))
    x0 = source.sample(1500, generator=torch.Generator().manual_seed(9))
    panels = [("参考模型（未微调）", toy2d.euler(base.eval(), x0, 32).numpy(), "C7"),
              ("目标 β=0.5", toy2d.tilted_samples(0.5, 1500, seed=0).numpy(), "k")]
    for m, (c, lab) in PREF_STYLE.items():
        r = [r for r in by.get(m, []) if r["job"]["seed"] == 0 and "samples" in r]
        if r:
            panels.append((lab, __import__("numpy").array(r[0]["samples"]), c))
    plt = _plt()
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for ax, (ttl, x, c) in zip(axes.flat, panels):
        for i in range(4):
            for j in range(4):
                if (i + j) % 2 == 0:
                    ax.add_patch(plt.Rectangle((-5 + 2.5 * i, -5 + 2.5 * j), 2.5, 2.5, color="0.92", zorder=0))
        x = x[(abs(x) < 1e6).all(1)]
        out = (abs(x) > 7).any(1)
        xc = x.clip(-7, 7)
        ax.scatter(xc[~out, 0], xc[~out, 1], s=1.5, color=c, alpha=0.5)
        ax.scatter(xc[out, 0], xc[out, 1], s=6, color=c, marker="x", alpha=0.6)
        ax.set_title(f"{ttl}\n出界 {(abs(x) > 5).any(1).mean():.0%}", fontsize=8)
        ax.set_xlim(-7.3, 7.3)
        ax.set_ylim(-7.3, 7.3)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    save(fig, "fig03_prefs_samples")


# --------------------------------------------------------------------------- text conditioning and CLIPScore

TEXT_STYLE = {"bow": ("C7", "bag-of-words（无序）"), "concat": ("C1", "concat 到 adaLN"),
              "xattn": ("C0", "cross-attention"), "joint": ("C2", "joint attention（MM-DiT）")}


def fig_text():
    rs = load("text")
    if not rs:
        return print("fig_text: no results")
    import numpy as np

    by = defaultdict(list)
    for r in rs:
        by[r["job"]["variant"]].append(r)
    plt = _plt()
    fig = plt.figure(figsize=(12, 5.2))
    gs = fig.add_gridspec(2, 5, width_ratios=[1.25, 1, 1, 1, 1], height_ratios=[1, 1])
    ax = fig.add_subplot(gs[:, 0])
    keys = ("ordered_acc", "set_acc", "swap_rate")
    names = ("顺序\n正确", "数字对\n不管顺序", "左右\n对调")
    w = 0.2
    order = [v for v in TEXT_STYLE if v in by]
    for i, v in enumerate(order):
        mu = [ms([r[k] for r in by[v]])[0] for k in keys]
        sd = [ms([r[k] for r in by[v]])[1] for k in keys]
        ax.bar(np.arange(3) + (i - 1.5) * w, mu, w, yerr=sd, color=TEXT_STYLE[v][0], label=TEXT_STYLE[v][1], capsize=2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.35)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title("caption = (左, 右)，a≠b 的生成样本", fontsize=8)
    ax.legend(fontsize=7, loc="upper center")
    for i, v in enumerate(order):
        r0 = [r for r in by[v] if r["job"]["seed"] == 0 and "demo" in r]
        if not r0:
            continue
        demo = _img(np.array(r0[0]["demo"]))
        caps = r0[0]["demo_cap"]
        sub = fig.add_subplot(gs[i // 2, 1 + 2 * (i % 2): 3 + 2 * (i % 2)])
        pad = lambda a: np.pad(a, 1, constant_values=1)
        rows = [np.concatenate([pad(demo[k]) for k in range(r, len(demo), 2)], 1) for r in (0, 1)]
        sub.imshow(np.concatenate(rows, 0), cmap="gray", vmin=0, vmax=1)
        sub.set_xticks([33 + 66 * k for k in range(len(caps) // 2)])
        sub.set_xticklabels([f"“{a}{b}” / “{b}{a}”" for a, b in caps[::2]], fontsize=7)
        sub.set_yticks([17, 51])
        sub.set_yticklabels(["caption", "对调"], fontsize=7)
        sub.grid(False)
        sub.set_title(TEXT_STYLE[v][1], fontsize=8, color=TEXT_STYLE[v][0])
    save(fig, "fig04_text")
    put_summary("text", {v: {k: round(ms([r[k] for r in by[v]])[0], 4) for k in
                             ("ordered_acc", "set_acc", "swap_rate", "left_acc", "right_acc", "fd_halves", "params",
                              "train_seconds")} | {"real_fd_halves": round(by[v][0]["real"]["fd_halves"], 2)}
                         for v in order})


def fig_clip():
    clips = {r["job"]["kind"]: r for r in load("clip")}
    sc = load("clipscore")
    if not clips or not sc:
        return print("fig_clip: no results")
    import numpy as np

    scores = sc[0]["scores"]
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    for i, k in enumerate(("bow", "order")):
        r = clips[k]
        ax.bar(i - 0.2, r["score_true"], 0.4, color="C0", label="正确 caption" if i == 0 else None)
        ax.bar(i + 0.2, r["score_swapped"], 0.4, color="C3", label="对调后的 caption" if i == 0 else None)
        ax.text(i, max(r["score_true"], r["score_swapped"]) + 3,
                f"zero-shot 顺序准确 {r['zero_shot_ordered']:.0%}\n对调后打平 {r['swap_tie']:.0%}", ha="center", fontsize=7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["bag-of-words 文本塔", "顺序敏感文本塔"])
    ax.set_ylim(0, 115)
    ax.set_ylabel("CLIPScore（真实测试图）")
    ax.set_title("同一张图：CLIPScore 分不清 \"37\" 和 \"73\"")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax = axes[1]
    variants = [v for v in TEXT_STYLE]
    w = 0.38
    for j, k in enumerate(("bow", "order")):
        vals = []
        for v in variants:
            xs = [scores[n][k]["prefers_true"] for n in scores if n.startswith(f"text_{v}_")]
            vals.append(ms(xs) if xs else (np.nan, 0))
        ax.bar(np.arange(len(variants)) + (j - 0.5) * w, [a for a, _ in vals], w, yerr=[b for _, b in vals],
               color=("C7", "C2")[j], capsize=2, label=("bow-CLIP 判定", "order-CLIP 判定")[j])
        if k == "bow":
            for i, (a, _) in enumerate(vals):
                if a == 0:
                    ax.text(i - 0.5 * w, 0.02, "0\n全部\n打平", ha="center", fontsize=6, color="C7")
    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels([TEXT_STYLE[v][1] for v in variants], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("正确 caption 得分 > 对调 caption 的比例")
    ax.set_title("用 CLIPScore 评生成模型：评审自己是瞎的，就看不出模型是瞎的")
    ax.legend(fontsize=7)
    save(fig, "fig05_clipscore")
    put_summary("clip", {"towers": {k: {kk: round(vv, 4) for kk, vv in r.items() if isinstance(vv, float)}
                                    for k, r in clips.items()}, "generated": scores})


# --------------------------------------------------------------------------- REPA

REPA_STYLE = {("encoder", 0.0): ("C7", "无 REPA（λ=0）"), ("encoder", 0.5): ("C0", "REPA：对齐独立编码器"),
              ("evaluator", 0.5): ("C3", "REPA：对齐“评测分类器”本身")}


def fig_repa():
    rs = load("repa")
    if not rs:
        return print("fig_repa: no results")
    by = defaultdict(list)
    for r in rs:
        by[(r["job"]["target"], r["job"]["lam"])].append(r)
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    out = {}
    for key, (c, lab) in REPA_STYLE.items():
        if key not in by:
            continue
        steps = [p["step"] for p in by[key][0]["curve"]]
        for ax, k in zip(axes, ("fd", "acc", "div")):
            vals = [ms([r["curve"][i][k] for r in by[key]]) for i in range(len(steps))]
            ax.errorbar(steps, [a for a, _ in vals], [b for _, b in vals], color=c, marker="o", ms=4, capsize=2,
                        label=f"{lab}（{len(by[key])} seed）")
        out[f"{key[0]}_{key[1]}"] = {str(s): {k: round(ms([r["curve"][i][k] for r in by[key]])[0], 3)
                                              for k in ("fd", "acc", "div", "nn_ratio")} for i, s in enumerate(steps)}
    axes[0].axhline(rs[0]["fd_floor_n"], color="k", ls=":", lw=0.8, label="同样本数真实图的 FD")
    for ax, ttl in zip(axes, ("FD（MNIST 分类器特征）↓", "条件准确率 ↑", "类内多样性 / 真实 ↑")):
        ax.set_xlabel("训练步数")
        ax.set_title(ttl)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7, loc="center left")
    save(fig, "fig06_repa")
    put_summary("repa", out)


# --------------------------------------------------------------------------- LoRA / DreamBooth

LORA_ORDER = [("lora_base", "基座（没见过 9）"), ("lora_full_prior0", "全参"), ("lora_full_prior1", "全参 + prior"),
              ("lora_lora4_prior0", "LoRA r=4"), ("lora_lora4_prior1", "LoRA r=4 + prior"),
              ("lora_lora1_prior0", "LoRA r=1"), ("lora_lora1_prior1", "LoRA r=1 + prior")]


def fig_lora():
    rs = {r["job"]["name"]: r for r in load("lora_base") + load("lora_ft")}
    if len(rs) < 2:
        return print("fig_lora: no results")
    import numpy as np

    names = [(n, lab) for n, lab in LORA_ORDER if n in rs]
    plt = _plt()
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    cols = ["C7" if n == "lora_base" else ("C3" if "full" in n else ("C0" if "lora4" in n else "C2")) for n, _ in names]
    hatch = ["//" if n.endswith("prior1") else "" for n, _ in names]
    for ax, k, ttl in zip(axes, ("acc9", "copy_ratio9", "acc08", "fd08"),
                          ("新概念：生成 9 的准确率 ↑", "复制度：到 16 张训练图的最近距离\n/ 真实 9 的同一距离（<1 = 在背图）",
                           "遗忘：0–8 的条件准确率 ↑", "遗忘：0–8 的 FD ↓")):
        vals = [rs[n][k] for n, _ in names]
        bars = ax.bar(range(len(names)), vals, color=cols)
        for b, h in zip(bars, hatch):
            b.set_hatch(h)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([lab for _, lab in names], rotation=60, ha="right", fontsize=7)
        ax.set_title(ttl, fontsize=8)
    axes[1].axhline(1.0, color="k", ls=":", lw=0.8)
    axes[0].set_ylim(0, 1.1)
    for i, (n, _) in enumerate(names):
        if "trainable" in rs[n]:
            axes[0].text(i, rs[n]["acc9"] + 0.02, f"{rs[n]['trainable'] / 1e3:.0f}k", ha="center", fontsize=6)
    save(fig, "fig07_lora")
    put_summary("lora", {n: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rs[n].items()
                             if k not in ("job", "loss")} for n, _ in names})


# --------------------------------------------------------------------------- video

VIDEO_STYLE = {"joint": ("C0", "joint 时空注意力"), "factorized": ("C2", "factorized（空间/时间交替）"),
               "frame": ("C7", "逐帧（无时间注意力）")}
DIR_NAMES = ("→", "←", "↓", "↑")


def fig_video():
    rs = load("video")
    if not rs:
        return print("fig_video: no results")
    import numpy as np

    by = {r["job"]["variant"]: r for r in rs}
    order = [v for v in VIDEO_STYLE if v in by]
    plt = _plt()
    fig = plt.figure(figsize=(12, 4.6))
    gs = fig.add_gridspec(len(order), 2, width_ratios=[1, 2.2])
    ax = fig.add_subplot(gs[:, 0])
    keys = ("frame_acc", "identity_consistent", "motion_acc")
    w = 0.25
    for i, v in enumerate(order):
        ax.bar(np.arange(3) + (i - 1) * w, [by[v][k] for k in keys], w, color=VIDEO_STYLE[v][0], label=VIDEO_STYLE[v][1])
    real = by[order[0]]["real"]
    ax.scatter(np.arange(3), [real[k] for k in keys], marker="_", s=300, color="k", label="真实片段", zorder=3)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["逐帧类别\n正确", "4 帧是\n同一数字", "运动方向\n和速度正确"])
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(fontsize=7, loc="upper center", ncol=2)
    ax.set_title("4 帧 32×32，数字每帧移动 2 px")
    for i, v in enumerate(order):
        sub = fig.add_subplot(gs[i, 1])
        demo = _img(np.array(by[v]["demo"]))[:4]
        rows = [np.concatenate([np.concatenate([c[k], np.ones((32, 2))], 1) for k in range(4)], 1) for c in demo]
        tiles = np.concatenate([np.concatenate([r, np.ones((32, 8))], 1) for r in rows], 1)
        sub.imshow(tiles, cmap="gray", vmin=0, vmax=1)
        sub.set_xticks([4 * 34 / 2 + k * (4 * 34 + 8) for k in range(4)])
        sub.set_xticklabels([f"数字 {y} 方向 {DIR_NAMES[d]}" for y, d in zip(by[v]["demo_y"][:4], by[v]["demo_d"][:4])],
                            fontsize=7)
        sub.set_yticks([])
        sub.grid(False)
        sub.set_title(VIDEO_STYLE[v][1], fontsize=8, color=VIDEO_STYLE[v][0])
    save(fig, "fig08_video")
    put_summary("video", {v: {k: (round(x, 4) if isinstance(x, float) else x) for k, x in by[v].items()
                              if k not in ("job", "loss", "demo", "demo_y", "demo_d")} for v in order})


def fig_encoder():
    rs = load("encoder")
    if rs:
        put_summary("encoder", {k: v for k, v in rs[0].items() if isinstance(v, float)})


FIGS = [fig_distill, fig_prefs, fig_prefs_samples, fig_text, fig_clip, fig_repa, fig_lora, fig_video, fig_encoder]

if __name__ == "__main__":
    want = set(sys.argv[1:])
    for f in FIGS:
        if not want or f.__name__ in want:
            f()
            print("ok", f.__name__)
