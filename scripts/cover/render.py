"""Render the README cover and the Xiaohongshu share cards.

    python scripts/cover/render.py            # everything
    python scripts/cover/render.py cover 03   # only some pages

Fonts come from Google Fonts at render time. Behind an authenticating proxy
set COVER_PROXY=http://user:pass@host:port; nothing is stored in the repo.
Every number on the cards is copied from README.md.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

from playwright.sync_api import sync_playwright

from visuals import cfg_panel, flow_1d_svg, flow_2d_svg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FONTS = ("https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;0,900;1,500"
         "&family=Noto+Serif+SC:wght@500;700;900&family=Noto+Sans+SC:wght@400;500;700"
         "&family=JetBrains+Mono:wght@500&display=block")
URL = "gitee.com/liu-xingyan04/mit-6s184"
TOTAL = 9


def page(body, w, h):
    css = (HERE / "style.css").read_text(encoding="utf-8")
    return (f'<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="{FONTS}">'
            f"<style>{css} html,body{{width:{w}px;height:{h}px}}</style></head><body>{body}</body></html>")


def arrow(w=110, color="#d9a85a"):
    return (f'<svg width="{w}" height="22" viewBox="0 0 {w} 22"><line x1="0" y1="11" x2="{w - 4}" y2="11" '
            f'stroke="{color}" stroke-width="2"/><path d="M{w - 16},4 L{w - 2},11 L{w - 16},18" fill="none" '
            f'stroke="{color}" stroke-width="2"/></svg>')


# ---------------------------------------------------------------- cover
def cover():
    plot = flow_1d_svg(356, 250, n=130, highlight=6, pad=26)
    stats = "".join(
        f'<div class="stat"><div><span class="n">{n}</span><span class="u">{u}</span></div>'
        f'<div class="c">{c}</div></div>'
        for n, u, c in (("09", "MODULES", "个课程模块"), ("988", "RUNS", "个实测任务 · 多种子"),
                        ("05", "REPORTS", "份 LaTeX 报告")))
    body = f"""
<div class="cover"><div class="bg"></div>
  <div class="top mono">
    <div><span class="gold">◆</span>&nbsp; <span class="brand">MIT 6.S184</span><span class="sep">×</span><span class="brand">STANFORD CME 296</span><span class="sep">/</span><span class="muted">SELF-STUDY REPOSITORY</span></div>
    <div class="gold">IAP 2026 &nbsp;·&nbsp; SPRING 2026</div>
  </div>
  <div class="kicker mono gold">Flow Matching · Diffusion · Large Vision Models</div>
  <h1><span class="six">Noise</span><span class="gold">2</span><span class="grad">Data</span></h1>
  <div class="rule"><i></i><span class="mono">◆ &nbsp;From noise to data · Field notes</span></div>
  <div class="pre">面向面试的</div>
  <div class="head">扩散与大视觉模型</div>
  <p class="desc">从 ODE / SDE 到 DiT、CFG、潜空间与视频。两门课合成 9 个模块，<br>每个公式推得上白板，每个数字都<b>说得出是怎么量出来的</b>。</p>
  <div class="stats">{stats}</div>
  <div class="panel">
    <div class="ph mono"><span class="gold">Probability flow · 实测轨迹</span><span class="eq">dx/dt = u<sub>t</sub>(x)</span></div>
    <div class="plot">{plot}</div>
    <div class="lab" style="left:22px;top:52px"><span class="teal">N(0, I)</span></div>
    <div class="lab" style="right:22px;top:52px"><span class="amber">p<sub>data</sub></span></div>
    <div class="ax mono"><span class="teal">t = 0 · 噪声</span><span class="muted">Euler · 400 步 · 精确边缘速度</span><span class="amber">t = 1 · 数据</span></div>
  </div>
  <div class="foot mono"><span>ShaneLiu04 &nbsp;·&nbsp; Personal study repository &nbsp;·&nbsp; MIT License</span><span>{URL}</span></div>
</div>"""
    return page(body, 1024, 512)


# ---------------------------------------------------------------- cards
def card(n, inner, paper=False, eyebrow=None):
    cls = "card paper" if paper else "card"
    head = f'<div class="eyebrow mono {"red" if paper else "gold"}">{eyebrow}</div>' if eyebrow else ""
    body = f"""
<div class="{cls}"><div class="bg"></div><div class="wrap">
  <div class="top mono"><span><span class="gold">◆</span>&nbsp; <span class="brand">Noise2Data</span><span class="muted" style="margin-left:16px;font-size:16px">MIT 6.S184 × CME 296</span></span>
    <span class="pg">{n:02d} <em>/ {TOTAL:02d}</em></span></div>
  {head}{inner}
</div>
<div class="foot mono"><span>ShaneLiu04 · Noise2Data · 面向面试的扩散模型</span><span>{URL}</span></div></div>"""
    return page(body, 1080, 1440)


def metric(lbl, a, b, cap, note, paper=False, sep=None):
    mid = f'<span style="color:#a87a2e">{sep}</span>' if sep else arrow(110, "#a87a2e" if paper else "#d9a85a")
    return (f'<div class="metric"><div class="lbl mono {"red" if paper else "gold"}">{lbl}</div>'
            f'<div class="big"><span>{a}</span>{mid}<span>{b}</span></div>'
            f'<div class="cap">{cap}</div><div class="note">{note}</div></div>')


def c01():
    plot = flow_1d_svg(912, 400, n=190, highlight=9, pad=40)
    stats = "".join(
        f'<div style="flex:1;border-right:1px solid var(--line);padding-left:{0 if i == 0 else 34}px">'
        f'<div style="font-family:var(--serif);font-weight:900;font-size:68px;line-height:1">{n}</div>'
        f'<div style="margin-top:10px;font-size:24px;color:var(--muted)">{c}</div></div>'
        for i, (n, c) in enumerate((("988", "个实测任务"), ("91", "个测试"), ("05", "份 LaTeX 报告"))))
    inner = f"""
<div class="eyebrow mono gold">Flow Matching · Diffusion · Interview</div>
<div style="margin-top:20px;font-family:var(--serif);font-weight:900;font-size:172px;line-height:1.05;letter-spacing:-0.02em;white-space:nowrap">Noise<span class="gold">2</span><span class="grad">Data</span></div>
<div style="margin-top:14px;display:flex;align-items:center;gap:18px"><i style="flex:1;height:1px;background:linear-gradient(90deg,var(--gold),transparent)"></i><span class="mono muted" style="font-size:20px">MIT 6.S184 + Stanford CME 296</span></div>
<h2 style="margin-top:22px;font-size:80px">把扩散模型<br>讲成<span class="grad">站得住的答案</span></h2>
<div style="position:relative;margin-top:28px;height:400px">{plot}
  <div class="mono teal" style="position:absolute;left:0;bottom:-36px;font-size:18px">t = 0 · 噪声</div>
  <div class="mono muted" style="position:absolute;left:0;right:0;text-align:center;bottom:-36px;font-size:16px">精确边缘速度场 · 真实 ODE 轨迹</div>
  <div class="mono amber" style="position:absolute;right:0;bottom:-36px;font-size:18px">t = 1 · 数据</div></div>
<div style="display:flex;margin-top:68px">{stats}</div>"""
    return card(1, inner)


def c02():
    def course(tag, name, term, lines, color):
        items = "".join(f'<li style="margin-top:14px">{x}</li>' for x in lines)
        return (f'<div class="box" style="flex:1;padding:30px 32px">'
                f'<div class="mono" style="font-size:18px;color:{color}">{tag}</div>'
                f'<div style="margin-top:12px;font-family:var(--serif);font-weight:900;font-size:52px">{name}</div>'
                f'<div class="muted" style="font-size:21px;margin-top:6px">{term}</div>'
                f'<ul style="margin-top:20px;padding-left:26px;font-size:25px;line-height:1.5;color:#c9ced8">{items}</ul></div>')
    axis = """
<div class="box" style="margin-top:28px;padding:30px 36px">
  <div class="mono amber" style="font-size:19px">⚠ 读之前先翻轴</div>
  <div style="margin-top:22px;display:grid;grid-template-columns:170px 1fr;row-gap:24px;align-items:center;font-size:25px">
    <span class="muted">6.S184</span>
    <div style="display:flex;align-items:center;gap:14px"><span class="teal">t = 0 噪声</span><i style="flex:1;height:2px;background:linear-gradient(90deg,var(--teal),var(--amber))"></i><span class="amber">t = 1 数据</span></div>
    <span class="muted">DDPM</span>
    <div style="display:flex;align-items:center;gap:14px"><span class="amber">x<sub>0</sub> 数据</span><i style="flex:1;height:2px;background:linear-gradient(90deg,var(--amber),var(--teal))"></i><span class="teal">x<sub>T</sub> 噪声</span></div>
  </div>
  <div style="margin-top:28px;font-size:24px;color:#b9bfca;line-height:1.6">口算一题：1024² 的图在 <b>f=8、p=2</b> 时是 <b class="amber">4096</b> 个 token，<br>像素空间同样的 patch 是 <b class="amber">262144</b> 个。</div>
</div>"""
    inner = f"""
<h2>两门课，<br>一个仓库</h2>
<p class="lead">一门给数学和作业，一门给架构和工程。<br>合在一起，覆盖扩散模型面试会问的大部分内容。</p>
<div style="margin-top:36px;display:flex;gap:24px">
{course("MIT · IAP 2026", "6.S184", "Flow Matching and Diffusion Models", ["统一的 ODE / SDE 数学框架", "3 份编程作业，从头写解答", "本仓库全部 Lab 实测的来源"], "var(--teal)")}
{course("Stanford · Spring 2026", "CME 296", "Diffusion and Large Vision Models", ["记号、架构、训练生命周期", "评测与视频，没有作业", "自己设计 7 组实验来接住它"], "var(--amber)")}
</div>{axis}"""
    return card(2, inner, eyebrow="What is this")


MODULES = [
    ("M1", "ODE、SDE 与采样器", "L1 · CME 1–2 · Lab 1", "NFE 32：Heun-ODE <b>0.0032</b>，反向 SDE 0.031"),
    ("M2", "Flow matching", "L2 · CME 3 · Lab 2", "损失下界 19.56，真实误差只有 <b>0.113</b>"),
    ("M3", "Score 与 SDE 采样", "L3-A · CME 2 · Lab 2", "β² 加权：损失变异系数 1.94 → <b>0.047</b>"),
    ("M4", "条件生成与 CFG", "L3-B · CME 4 · Lab 3", "w=3：准确率 1.000，FD 4.93 → <b>86</b>"),
    ("M5", "VAE 与潜空间", "L4 · CME 4 · Lab 3", "潜变量标准化：FD 1037 → <b>47.4</b>"),
    ("M6", "架构与规模", "L4 · CME 5 · Lab 3", "词序正确率：词袋 0.152，MM-DiT <b>0.885</b>"),
    ("M7", "训练生命周期", "CME 6 · Lab 2", "REPA 同步数：FD 524 → <b>358</b>"),
    ("M8", "评测", "CME 7 · Lab 2、3", "词袋 CLIP 给靠猜的生成器 <b>73.3</b> 分"),
    ("M9", "离散与视频", "L5 · CME 8", "逐帧视频模型：运动正确率 <b>0</b>"),
]


def c03():
    rows = "".join(
        f'<div style="display:grid;grid-template-columns:92px 1fr;align-items:center;padding:13px 0;border-bottom:1px solid var(--line)">'
        f'<div style="font-family:var(--serif);font-weight:900;font-size:42px;line-height:1" class="{"teal" if i < 3 else "amber" if i < 6 else "gold"}">{m}</div>'
        f'<div><div style="display:flex;justify-content:space-between;align-items:baseline">'
        f'<span style="font-size:29px;font-weight:700">{name}</span><span class="mono muted" style="font-size:15px;letter-spacing:0.08em">{src}</span></div>'
        f'<div style="margin-top:5px;font-size:22px;color:#aeb5c1">{num}</div></div></div>'
        for i, (m, name, src, num) in enumerate(MODULES))
    inner = f"""
<h2 style="font-size:64px">九个模块，每个记住一个数</h2>
<div style="margin-top:18px">{rows}</div>
<p style="margin-top:20px;font-size:21px;color:var(--muted)">每个模块都写明：读哪份笔记、跑哪条命令、讲哪个故事。</p>"""
    return card(3, inner, eyebrow="Curriculum")


def c04():
    m = [
        ("1-step vs 128-step Euler · 棋盘 SW2", "1.111", "0.043", "边缘场是弯的",
         "1 步 Euler 把样本全送到数据均值；4 步 0.260，底噪 0.037"),
        ("Score matching · 小批量损失变异系数", "1.94", "0.047", "要按 β² 加权，也就是 ε-prediction",
         "β→0 时目标 −ε/β 发散，不加权的损失被这几项主导；加权后 score 误差降 2–3 倍"),
        ("Minibatch OT · CFM 损失", "8.49", "0.12", "OT 耦合去掉损失下界、拉直轨迹",
         "直线度 1.062 → 1.00007；1 步 SW2 2.74 → 0.119（噪声下限）"),
        ("Langevin 多峰 · 权重 TV", "0.363", "0.023", "加步数没用，退火才行",
         "普通 Langevin 从 300 到 10⁴ 步都是 0.363；10 级退火 1000 步"),
    ]
    inner = (f'<h2 style="font-size:60px">自己量出来的数：<span class="red">采样与训练</span></h2>'
             f'<div style="margin-top:0">{"".join(metric(*x, paper=True) for x in m)}</div>')
    return card(4, inner, paper=True, eyebrow="Toy suite · Lab 1 · Lab 2")


def c05():
    panels = [(0, "w = 0", "无条件"), (1, "w = 1", "FD 4.93"), (3, "w = 3", "FD 86"), (10, "w = 10", "更像，也更单一")]
    grid = "".join(
        f'<div style="text-align:center"><div style="border-radius:14px;overflow:hidden;border:1px solid var(--line)">'
        f'<img src="{cfg_panel(w)}" style="display:block;width:100%;image-rendering:pixelated;filter:sepia(0.35) saturate(1.3) hue-rotate(5deg)"></div>'
        f'<div style="margin-top:16px;font-family:var(--serif);font-style:italic;font-size:30px">{t}</div>'
        f'<div class="muted" style="font-size:21px;margin-top:4px">{c}</div></div>'
        for w, t, c in panels)
    inner = f"""
<h2 style="font-size:72px">CFG 不是免费的</h2>
<p class="lead" style="font-size:26px">同一个 DiT，只改 guidance 权重 w。下面是 Lab 3 模型真实生成的样本。</p>
<div style="margin-top:32px;display:grid;grid-template-columns:repeat(4,1fr);gap:22px">{grid}</div>
<div class="box" style="margin-top:32px;padding:2px 36px">
{metric("类内多样性 · w = 1 → w = 3", "1.02", "0.78", "w>1 的 FD 几乎全部来自多样性收缩", "w=3 时类别准确率已经是 1.000，再往上加只会更单一")}
{metric("w = 3 的 FD · 全程 guidance → 只在中段", "86.2", "7.97", "代价来自高噪声区间", "只在 t∈[0.2, 0.5) 用时准确率仍有 0.992；只在 t&lt;0.2 用时 FD 81.4")}
</div>"""
    return card(5, inner, eyebrow="Lab 3 · Classifier-free guidance")


def c06():
    m = [
        ("VAE latent · 不标准化 vs 逐通道标准化", "1037", "47.4", "潜变量不标准化，潜空间 DiT 直接忽略标签",
         "不标准化时准确率 0.099，和瞎猜一样；4 通道潜空间 FD 7.8"),
        ("同参数量 · patch size p = 8 / 4 / 2", "23.9", "7.72", "规模变量是 GFLOPs，不是参数量",
         "p=4 时 10.6；0.058 → 2.82 GFLOPs，FD 277 → 5.40"),
        ("EMA 衰减 · 6 层、1 万步", "9.97", "2303", "EMA 有用，但衰减必须短于训练长度",
         "不用 EMA 25.7，0.999 为 9.97，0.9999 为 2303"),
    ]
    inner = (f'<h2 style="font-size:70px">DiT 与 VAE：<br><span class="red">一个开关差 20 倍</span></h2>'
             f'<div style="margin-top:10px">{"".join(metric(*x, paper=True) for x in m)}</div>'
             '<p style="margin-top:20px;font-size:22px;color:var(--muted)">FD 用 MNIST 分类器特征算，不是 Inception FID；真实数据下限 3.44。</p>')
    return card(6, inner, paper=True, eyebrow="Lab 3 · 36 主体 GPU 任务")


def c07():
    bars = [("词袋", 0.152), ("concat", 0.587), ("交叉注意力", 0.689), ("MM-DiT", 0.885)]
    rows = "".join(
        f'<div style="display:grid;grid-template-columns:180px 1fr 110px;align-items:center;gap:20px;margin-top:14px">'
        f'<span style="font-size:26px">{n}</span>'
        f'<div style="height:30px;border-radius:6px;background:rgba(243,234,215,0.06)"><div style="height:100%;width:{v * 100:.1f}%;border-radius:6px;'
        f'background:linear-gradient(90deg,var(--teal),{"var(--amber)" if v > 0.8 else "#8fcbb8"})"></div></div>'
        f'<span style="font-family:var(--serif);font-weight:900;font-size:36px;text-align:right">{v:.3f}</span></div>'
        for n, v in bars)

    def tile(lbl, big, cap, note):
        return (f'<div class="box" style="padding:24px 26px"><div class="mono gold" style="font-size:15px">{lbl}</div>'
                f'<div style="margin-top:10px;font-family:var(--serif);font-weight:900;font-size:54px;line-height:1">{big}</div>'
                f'<div style="margin-top:12px;font-size:23px;font-weight:700">{cap}</div>'
                f'<div class="muted" style="margin-top:4px;font-size:19px;line-height:1.45">{note}</div></div>')
    tiles = "".join((
        tile("ReFL · 不加约束", "92%", "样本被推出数据", "reward 冲到 5e6，这才是 hacking"),
        tile("REPA · 4000 步", "524 → 358", "对齐中间特征，收敛更快", "准确率 0.669 → 0.799，每步 +22% 时间"),
        tile("LoRA · 学会 9 后的旧类准确率", "0.90 → 0.22", "省的是参数，不是遗忘", "全量、r=1 都到 0.22；加先验保持 0.87–0.88"),
        tile("视频 · 运动正确率", "0 → 1.000", "时间注意力买的是一致性", "逐帧模型单帧 FD 293 最好，但不会动"),
    ))
    inner = f"""
<h2 style="font-size:66px">CME 296 没有作业，<br>那就自己设计实验</h2>
<div class="box" style="margin-top:30px;padding:28px 36px">
  <div class="mono gold" style="font-size:18px">文本条件 · 「a 在左 b 在右」词序正确率</div>
  {rows}
  <div class="muted" style="margin-top:18px;font-size:19px">词序要靠 token 级交互；MM-DiT 参数多一倍，未对齐。</div>
</div>
<div style="margin-top:20px;display:grid;grid-template-columns:1fr 1fr;gap:18px">{tiles}</div>
<p style="margin-top:18px;font-size:19px;color:var(--muted)">二维与 MNIST 上 1–2.5M 参数的小模型，只说明方向，不迁移绝对值。</p>"""
    return card(7, inner, eyebrow="CME 296 Labs · 62 个任务")


def c08():
    steps = [("01", "机制是什么", "ũ = (1−w)·u<sub>∅</sub> + w·u<sub>y</sub>，把样本推向条件更确信的区域。"),
             ("02", "我量到多少", "MNIST 上 w=1 FD 4.93；w=3 准确率 1.000、FD 86，多样性 1.02 → 0.78。"),
             ("03", "这个数不能推出什么", "这是 MNIST 分类器特征上的 FD，不是 Inception FID，绝对值不能搬到文生图。")]
    rows = "".join(
        f'<div style="display:grid;grid-template-columns:88px 1fr;padding:20px 0;border-bottom:1px solid var(--line)">'
        f'<span style="font-family:var(--serif);font-weight:900;font-size:48px;line-height:1" class="red">{n}</span>'
        f'<div><div style="font-size:31px;font-weight:700">{t}</div><div style="margin-top:8px;font-size:23px;line-height:1.55;color:#4d4a44">{d}</div></div></div>'
        for n, t, d in steps)
    roles = [("算法", "故事 2、3、7", "CODING §1、§4", "MOCK A"), ("系统 / 推理", "故事 4、6", "SYSTEM-DESIGN", "MOCK B"),
             ("研究", "故事 5、8、9", "PAPERS", "MOCK C"), ("多模态 / 文生图", "故事 11–14", "Q36–Q52", "MOCK D")]
    grid = "".join(
        f'<div style="padding:20px 26px;border:1px solid var(--line);border-radius:16px;background:rgba(255,255,255,0.45)">'
        f'<div style="font-size:26px;font-weight:700">{r}</div>'
        f'<div style="margin-top:8px;font-size:20px;color:#6b665d;line-height:1.6;white-space:nowrap">先讲 {a}<br>再写 {b}<br>再答 {c}</div></div>'
        for r, a, b, c in roles)
    inner = f"""
<h2 style="font-size:68px">每个回答，<span class="red">固定三句</span></h2>
<div class="box" style="margin-top:30px;padding:22px 30px;background:#16202e;border:0">
  <span class="mono" style="font-size:17px;color:#d9a85a">面试官</span>
  <span style="margin-left:16px;font-size:30px;color:#f3ead7;font-weight:700">「CFG 的 w 调大会怎样？」</span></div>
<div style="margin-top:6px">{rows}</div>
<div class="mono red" style="margin-top:30px;font-size:18px">按岗位准备</div>
<div style="margin-top:16px;display:grid;grid-template-columns:1fr 1fr;gap:16px">{grid}</div>"""
    return card(8, inner, paper=True, eyebrow="How to use it")


def c09():
    flower = flow_2d_svg(380)
    items = [("实验", "924 + 64", "CPU 任务 + GPU 任务，多种子"), ("测试", "91", "scripts/run-all-tests.ps1 一键跑"),
             ("报告", "5 份", "Lab 26 / 31 / 36 页，CME 18 页，综述 9 页 77 篇引用"),
             ("面试", "14 · 52", "个作品故事 · 道追问，另有 4 套计时模拟")]
    rows = "".join(
        f'<div style="display:grid;grid-template-columns:110px 250px 1fr;align-items:baseline;padding:18px 0;border-bottom:1px solid var(--line)">'
        f'<span class="mono gold" style="font-size:19px">{a}</span>'
        f'<span style="font-family:var(--serif);font-weight:900;font-size:50px;line-height:1">{b}</span>'
        f'<span style="font-size:22px;color:#aeb5c1">{c}</span></div>' for a, b, c in items)
    routes = [("两周后面试", "CURRICULUM.md：九个模块，读、跑、记、讲"), ("只有一个周末", "开口五句 + 作品集 20 秒版 + 一套 MOCK"),
              ("准备 CME 296 闭卷", "EXAMS + 两份仿考试自测卷")]
    rt = "".join(f'<div style="display:flex;gap:18px;margin-top:16px;font-size:24px"><span class="amber" style="flex:none;width:250px;font-weight:700">{a}</span>'
                 f'<span style="color:#c9ced8">{b}</span></div>' for a, b in routes)
    inner = f"""
<div style="position:absolute;right:40px;top:120px;opacity:0.9">{flower}</div>
<h2 style="font-size:74px;position:relative">仓库里<br>有什么</h2>
<p class="lead" style="position:relative;font-size:27px">噪声 → 八个高斯：<br>精确边缘速度场的真实轨迹。</p>
<div style="margin-top:46px">{rows}</div>
<div class="mono gold" style="margin-top:32px;font-size:18px">从哪里开始</div>
{rt}
<div class="box" style="margin-top:32px;padding:26px 36px;display:flex;justify-content:space-between;align-items:center">
  <div><div class="mono muted" style="font-size:16px">Gitee · 开源 · MIT License</div>
  <div style="margin-top:10px;font-family:var(--mono);font-size:30px" class="grad">{URL}</div></div>
  <div style="font-size:52px" class="amber">↗</div></div>
<p style="margin-top:16px;font-size:18px;color:#5d6574">与 MIT、Stanford 及课程团队无隶属关系。解答从头写，不收录官方解答。</p>"""
    return card(9, inner, eyebrow="Inside the repo")


CARDS = {"01": c01, "02": c02, "03": c03, "04": c04, "05": c05, "06": c06, "07": c07, "08": c08, "09": c09}
SLUGS = {"01": "cover", "02": "two-courses", "03": "curriculum", "04": "sampling-training",
         "05": "cfg", "06": "dit-vae", "07": "cme296-labs", "08": "interview", "09": "repo"}


def proxy_settings():
    raw = os.environ.get("COVER_PROXY")
    if not raw:
        return None
    u = urlsplit(raw)
    cfg = {"server": f"{u.scheme}://{u.hostname}:{u.port}"}
    if u.username:
        cfg.update(username=unquote(u.username), password=unquote(u.password or ""))
    return cfg


def shoot(browser, html, out, w, h, scale):
    ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=scale)
    pg = ctx.new_page()
    pg.set_content(html, wait_until="networkidle", timeout=120_000)
    pg.evaluate("document.fonts.ready")
    pg.wait_for_timeout(400)
    overflow = pg.evaluate("""() => {
      const f = document.querySelector('.card .foot');
      if (!f) return -1;
      let m = 0;
      document.querySelectorAll('.wrap *').forEach(e => { const r = e.getBoundingClientRect(); if (r.height) m = Math.max(m, r.bottom); });
      return m - f.getBoundingClientRect().top + 12;
    }""")
    if overflow > 0:
        print(f"WARNING {out.name}: content runs {overflow:.0f}px into the footer")
    out.parent.mkdir(parents=True, exist_ok=True)
    pg.screenshot(path=str(out), type="jpeg", quality=92, full_page=False)
    ctx.close()
    print(out.relative_to(ROOT))


def main(argv):
    want = set(argv) or {"cover", *CARDS}
    with sync_playwright() as p:
        kw = {"channel": "chrome"}
        if proxy_settings():
            kw["proxy"] = proxy_settings()
        browser = p.chromium.launch(**kw)
        if "cover" in want:
            shoot(browser, cover(), ROOT / "assets" / "mit-6s184-cover.jpg", 1024, 512, 2)
        for k, fn in CARDS.items():
            if k in want:
                shoot(browser, fn(), ROOT / "assets" / "xiaohongshu" / f"{k}-{SLUGS[k]}.jpg", 1080, 1440, 1)
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1:])
