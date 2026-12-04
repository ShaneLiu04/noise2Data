"""Render the README cover and the Xiaohongshu share cards.

    python scripts/cover/render.py            # everything
    python scripts/cover/render.py cover 03   # only some pages

Fonts are fetched from Google Fonts, subset to the characters on each page and
inlined, so the browser itself needs no network. Behind an authenticating proxy
set COVER_PROXY=http://user:pass@host:port; nothing is stored in the repo.
"""

from __future__ import annotations

import base64
import html
import os
import re
import string
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

from visuals import cfg_panel, conditional_lines_svg, flow_1d_svg, noising_strip

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FAMILIES = ("Playfair+Display:ital,wght@0,700;0,900;1,500", "Noto+Serif+SC:wght@500;700;900",
            "Noto+Sans+SC:wght@400;500;700", "JetBrains+Mono:wght@500")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
URL = "gitee.com/liu-xingyan04/mit-6s184"
TOTAL = 10


def _get(url):
    proxy = os.environ.get("COVER_PROXY")
    opener = urllib.request.build_opener(*([urllib.request.ProxyHandler({"https": proxy})] if proxy else []))
    with opener.open(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
        return r.read()


def font_css(body):
    text = html.unescape(re.sub(r"<[^>]+>", "", body))
    chars = "".join(sorted(set(text + text.upper() + string.printable.strip() + "→←·×◆↗∅∈−–²")))
    sheets = []
    for fam in FAMILIES:
        sheet = _get(f"https://fonts.googleapis.com/css2?family={fam}&display=block&text="
                     + urllib.parse.quote(chars)).decode()
        sheets.append(re.sub(r"url\((https://[^)]+)\)", lambda m: "url(data:font/woff2;base64,"
                             + base64.b64encode(_get(m.group(1))).decode() + ")", sheet))
    return "\n".join(sheets)


def page(body, w, h):
    css = (HERE / "style.css").read_text(encoding="utf-8-sig")
    return (f'<!doctype html><html><head><meta charset="utf-8"><style>{font_css(body)}</style>'
            f"<style>{css} html,body{{width:{w}px;height:{h}px}}</style></head><body>{body}</body></html>")


def formula(tex, note, color="var(--amber)"):
    return (f'<div style="display:grid;grid-template-columns:150px 1fr;align-items:baseline;padding:20px 0;'
            f'border-bottom:1px solid var(--line)"><span class="mono" style="font-size:18px;color:{color}">{note}</span>'
            f'<span style="font-family:var(--serif);font-style:italic;font-size:38px">{tex}</span></div>')


# ---------------------------------------------------------------- cover
def cover():
    plot = flow_1d_svg(356, 250, n=130, highlight=6, pad=26)
    stats = "".join(
        f'<div class="stat"><div><span class="n">{n}</span><span class="u">{u}</span></div>'
        f'<div class="c">{c}</div></div>'
        for n, u, c in (("13", "LECTURES", "讲课程笔记"), ("03", "LABS", "份作业从头实现"),
                        ("05", "REPORTS", "份 PDF 讲义报告")))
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
  <p class="desc">从 ODE / SDE、Flow Matching、Score 到 CFG、潜空间 DiT 与视频生成。<br>中文笔记、从头实现的代码和面试题，把扩散模型<b>从第一性原理讲清楚</b>。</p>
  <div class="stats">{stats}</div>
  <div class="panel">
    <div class="ph mono"><span class="gold">Probability flow · 从噪声到数据</span><span class="eq">dx/dt = u<sub>t</sub>(x)</span></div>
    <div class="plot">{plot}</div>
    <div class="lab" style="left:22px;top:52px"><span class="teal">N(0, I)</span></div>
    <div class="lab" style="right:22px;top:52px"><span class="amber">p<sub>data</sub></span></div>
    <div class="ax mono"><span class="teal">t = 0 · 噪声</span><span class="muted">沿速度场积分</span><span class="amber">t = 1 · 数据</span></div>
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
<div class="foot mono"><span>ShaneLiu04 · Noise2Data</span><span>{URL}</span></div></div>"""
    return page(body, 1080, 1440)


def c01():
    plot = flow_1d_svg(912, 380, n=190, highlight=9, pad=40)
    chips = "".join(f'<span class="chip">{c}</span>' for c in ("中文笔记", "从头实现的代码", "5 份 PDF 讲义", "面试题库", "免费开源"))
    inner = f"""
<div class="eyebrow mono gold">MIT × Stanford · 扩散模型课程</div>
<div style="margin-top:20px;font-family:var(--serif);font-weight:900;font-size:172px;line-height:1.05;letter-spacing:-0.02em;white-space:nowrap">Noise<span class="gold">2</span><span class="grad">Data</span></div>
<div style="margin-top:14px;display:flex;align-items:center;gap:18px"><i style="flex:1;height:1px;background:linear-gradient(90deg,var(--gold),transparent)"></i><span class="mono muted" style="font-size:20px">MIT 6.S184 + Stanford CME 296</span></div>
<h2 style="margin-top:22px;font-size:80px">从一团噪声<br>到一张图片</h2>
<p class="lead" style="margin-top:14px">两门顶校扩散模型课，整理成一套中文学习路线。</p>
<div style="position:relative;margin-top:30px;height:380px">{plot}
  <div class="mono teal" style="position:absolute;left:0;bottom:-36px;font-size:18px">t = 0 · 噪声</div>
  <div class="mono amber" style="position:absolute;right:0;bottom:-36px;font-size:18px">t = 1 · 数据</div></div>
<div style="margin-top:62px">{chips}</div>"""
    return card(1, inner)


def c02():
    ts = (0.0, 0.25, 0.5, 0.75, 1.0)
    tiles = "".join(
        f'<div style="text-align:center"><img src="{src}" style="width:150px;height:150px;border-radius:14px;'
        f'image-rendering:pixelated;border:1px solid var(--line);filter:sepia(0.35) saturate(1.3)">'
        f'<div class="mono muted" style="margin-top:12px;font-size:18px">t = {t:g}</div></div>'
        for src, t in zip(noising_strip(ts), ts))
    steps = [("01", "加噪", "把训练图片一点点混进高斯噪声，直到看不出原样。", "var(--teal)"),
             ("02", "学方向", "给网络一张半噪声图和时刻 t，让它说出「往哪走更像真图」，这个方向叫速度场。", "#cfd9b8"),
             ("03", "生成", "从纯噪声出发，沿网络给的方向一步步挪，几十步后就是一张新图片。", "var(--amber)")]
    rows = "".join(
        f'<div style="display:grid;grid-template-columns:96px 1fr;padding:20px 0;border-bottom:1px solid var(--line)">'
        f'<span style="font-family:var(--serif);font-weight:900;font-size:52px;line-height:1;color:{c}">{n}</span>'
        f'<div><div style="font-size:34px;font-weight:700">{t}</div><div style="margin-top:8px;font-size:25px;line-height:1.6;color:#b9bfca">{d}</div></div></div>'
        for n, t, d, c in steps)
    inner = f"""
<h2 style="font-size:66px">一张图看懂扩散模型</h2>
<div style="margin-top:40px;display:flex;justify-content:space-between">{tiles}</div>
<div style="margin-top:22px;display:flex;align-items:center;gap:16px;font-size:22px">
  <span class="teal" style="flex:none">噪声</span><i style="flex:1;height:2px;background:linear-gradient(90deg,var(--teal),var(--amber))"></i><span class="amber" style="flex:none">数据 · 生成方向 →</span></div>
<div style="margin-top:14px">{rows}</div>
<div class="box" style="margin-top:30px;padding:26px 34px;font-size:27px;line-height:1.6">一句话：<b class="amber">生成图片 = 解一个微分方程</b><br><span style="font-family:var(--serif);font-style:italic;font-size:32px">dx/dt = u<sub>θ</sub>(x, t)</span><span class="muted" style="font-size:22px">，网络 u<sub>θ</sub> 只负责给方向。</span></div>"""
    return card(2, inner, eyebrow="Core idea")


def c03():
    def course(tag, name, title, meta, lectures, color):
        items = "".join(
            f'<div style="display:flex;gap:14px;padding:9px 0;border-bottom:1px dashed var(--line);font-size:22px">'
            f'<span class="mono" style="flex:none;width:44px;color:{color};font-size:17px;padding-top:4px">{k}</span>'
            f'<span style="color:#d6d9df">{v}</span></div>' for k, v in lectures)
        return (f'<div class="box" style="flex:1;padding:30px 30px">'
                f'<div class="mono" style="font-size:17px;color:{color}">{tag}</div>'
                f'<div style="margin-top:10px;font-family:var(--serif);font-weight:900;font-size:50px">{name}</div>'
                f'<div style="font-size:20px;color:#c9ced8;margin-top:4px">{title}</div>'
                f'<div class="muted" style="font-size:19px;margin-top:6px">{meta}</div>'
                f'<div style="margin-top:16px">{items}</div></div>')
    mit = [("L1", "流与扩散：ODE、SDE、采样"), ("L2", "Flow Matching"), ("L3", "Score Matching 与 CFG"),
           ("L4", "潜空间、VAE、U-Net / DiT"), ("L5", "离散扩散：文本也能扩散"),
           ("Lab", "3 份编程作业")]
    cme = [("1", "DDPM 与 DDIM"), ("2", "Score Matching 与 SDE"), ("3", "Flow Matching"),
           ("4", "潜空间、CLIP 与 guidance"), ("5", "架构：U-Net、DiT、MM-DiT"),
           ("6", "训练：LoRA、DPO、蒸馏"), ("7", "评测：FID、CLIPScore"), ("8", "前沿：视频与编辑")]
    inner = f"""
<h2>两门课，<br>正好互补</h2>
<p class="lead">一门讲清数学主线，一门讲工业界的大模型怎么做。</p>
<div style="margin-top:34px;display:flex;gap:22px">
{course("MIT · IAP 2026", "6.S184", "Flow Matching and Diffusion Models", "5 讲 + 3 个 Lab · 数学与代码", mit, "var(--teal)")}
{course("Stanford · Spring 2026", "CME 296", "Diffusion and Large Vision Models", "8 讲 + 期中期末 · 架构与工程", cme, "var(--amber)")}
</div>
<div class="box" style="margin-top:24px;padding:24px 32px;font-size:24px;line-height:1.6;color:#c9ced8">
  <span class="amber" style="font-weight:700">小坑：</span>两门课的时间轴是反的。6.S184 里 t=0 是噪声，DDPM 里 x<sub>0</sub> 是数据，读论文前先翻轴。</div>"""
    return card(3, inner, eyebrow="Course structure")


MODULES = [
    ("M1", "ODE、SDE 与采样器", "网络给方向，Euler / Heun 一步步走到数据"),
    ("M2", "Flow Matching", "为什么回归「噪声 → 数据」的直线速度就能训练"),
    ("M3", "Score 与扩散 SDE", "DDPM、score、预测噪声，其实是同一件事"),
    ("M4", "条件生成与 CFG", "怎么让模型听话：生成指定类别或文本"),
    ("M5", "VAE 与潜空间", "先压缩再生成，Stable Diffusion 的关键一步"),
    ("M6", "架构与规模", "U-Net → DiT → MM-DiT，图片也变成 token"),
    ("M7", "训练生命周期", "预训练、LoRA、DreamBooth、偏好对齐、蒸馏"),
    ("M8", "评测", "FID、CLIPScore、人工 Elo 各自在测什么"),
    ("M9", "离散与视频", "文本怎么扩散，视频多了一条时间轴"),
]


def c04():
    colors = ["var(--teal)"] * 3 + ["#cfd9b8"] * 3 + ["var(--amber)"] * 3
    rows = "".join(
        f'<div style="position:relative;display:grid;grid-template-columns:70px 1fr;align-items:center;padding:9px 0">'
        f'<div style="width:40px;height:40px;border-radius:50%;border:2px solid {c};background:#0c111a;'
        f'display:flex;align-items:center;justify-content:center;font-family:var(--serif);font-weight:900;font-size:19px;color:{c};z-index:1">{m[1]}</div>'
        f'<div><div style="font-size:30px;font-weight:700">{name}</div>'
        f'<div style="margin-top:4px;font-size:22px;color:#aeb5c1">{desc}</div></div></div>'
        for (m, name, desc), c in zip(MODULES, colors))
    stages = "".join(
        f'<div style="flex:1;padding:14px 0;text-align:center;border-top:3px solid {c};font-size:21px">'
        f'<span class="mono" style="font-size:15px;color:{c}">{k}</span><br>{v}</div>'
        for k, v, c in (("STAGE 1", "数学地基", "var(--teal)"), ("STAGE 2", "从玩具到图片", "#cfd9b8"), ("STAGE 3", "工业级大模型", "var(--amber)")))
    inner = f"""
<h2 style="font-size:64px">九个模块，一条学习路线</h2>
<div style="margin-top:20px;display:flex;gap:16px">{stages}</div>
<div style="position:relative;margin-top:14px">
  <div style="position:absolute;left:19px;top:30px;bottom:30px;width:2px;background:linear-gradient(180deg,var(--teal),#cfd9b8,var(--amber))"></div>
  {rows}</div>
<p style="margin-top:6px;font-size:21px;color:var(--muted)">每个模块都配好：读哪份笔记、跑哪段代码、练哪道题。</p>"""
    return card(4, inner, eyebrow="Roadmap")


def c05():
    straight = conditional_lines_svg(430, 300)
    curved = flow_1d_svg(430, 300, n=80, highlight=4, pad=30, density=False)
    inner = f"""
<h2 style="font-size:64px">Flow Matching <span class="red">一页讲清</span></h2>
<div style="margin-top:20px">
{formula("x<sub>t</sub> = t·z + (1−t)·ε", "① 路径")}
{formula("dx<sub>t</sub>/dt = z − ε", "② 目标速度")}
{formula("L = E ‖u<sub>θ</sub>(x<sub>t</sub>, t) − (z − ε)‖²", "③ 损失")}
{formula("x <span style='font-family:var(--sans);font-style:normal;font-size:30px'>←</span> x + h · u<sub>θ</sub>(x, t)", "④ 采样")}
</div>
<p style="margin-top:22px;font-size:24px;line-height:1.65;color:#4d4a44">z 是一张真图，ε 是一团噪声。训练时随手连一条直线，让网络学这条线的速度；神奇的是，平均之后网络学到的正好是把整个噪声分布搬到数据分布的速度场。</p>
<div style="margin-top:26px;display:grid;grid-template-columns:1fr 1fr;gap:20px">
  <div class="box" style="padding:18px 18px 14px;background:#16202e;border:0">{straight}<div style="margin-top:10px;font-size:22px;color:#f3ead7;font-weight:700">单对样本：直线，会交叉</div></div>
  <div class="box" style="padding:18px 18px 14px;background:#16202e;border:0">{curved}<div style="margin-top:10px;font-size:22px;color:#f3ead7;font-weight:700">整体速度场：弯曲，不交叉</div></div>
</div>"""
    return card(5, inner, paper=True, eyebrow="Concept · 6.S184 L2")


def c06():
    def view(tag, name, predict, note, color):
        return (f'<div class="box" style="padding:28px 26px;text-align:center">'
                f'<div class="mono" style="font-size:16px;color:{color}">{tag}</div>'
                f'<div style="margin-top:12px;font-size:32px;font-weight:700">{name}</div>'
                f'<div style="margin-top:14px;font-family:var(--serif);font-style:italic;font-size:40px;color:{color}">{predict}</div>'
                f'<div class="muted" style="margin-top:12px;font-size:20px;line-height:1.5">{note}</div></div>')
    rows = [("DDPM 和 Flow Matching 是两套模型吗？", "不是。同一条加噪路径，换个参数化而已，可以互相换算。"),
            ("为什么大家都预测噪声 ε？", "直接预测 score 在接近数据时会发散；预测 ε 数值稳定，等价于给损失加了合适的权重。"),
            ("SDE 采样和 ODE 采样差在哪？", "SDE 每步加一点随机性，能纠错；ODE 是确定性的，步数少时更快。两者终点分布相同。")]
    qa = "".join(
        f'<div style="padding:22px 0;border-bottom:1px solid var(--line)"><div style="font-size:28px;font-weight:700"><span class="amber">Q</span>&nbsp; {q}</div>'
        f'<div style="margin-top:8px;font-size:23px;line-height:1.6;color:#b9bfca"><span class="teal">A</span>&nbsp; {a}</div></div>' for q, a in rows)
    inner = f"""
<h2 style="font-size:70px">扩散、Score、Flow<br>其实是一回事</h2>
<p class="lead">三种说法，网络预测的东西不同，背后是同一个从噪声到数据的过程。</p>
<div style="margin-top:32px;display:grid;grid-template-columns:repeat(3,1fr);gap:18px">
{view("DDPM", "预测噪声", "ε", "这张图里混进了<br>哪些噪声", "var(--teal)")}
{view("SCORE", "预测得分", "∇log p", "往哪走<br>概率密度更高", "#cfd9b8")}
{view("FLOW", "预测速度", "u", "下一步<br>该往哪挪", "var(--amber)")}
</div>
<div style="margin-top:20px;text-align:center;font-family:var(--serif);font-style:italic;font-size:32px;color:#d8d2c4">score = −ε / β &nbsp;·&nbsp; u 由 ε 和 x 线性换算</div>
<div style="margin-top:14px">{qa}</div>"""
    return card(6, inner, eyebrow="Concept · 6.S184 L1–L3 · CME 1–3")


def c07():
    panels = [(0, "w = 0", "不给条件：随机数字"), (1, "w = 1", "按类别生成"),
              (3, "w = 3", "更标准、更像"), (10, "w = 10", "更单一，多样性没了")]
    grid = "".join(
        f'<div style="text-align:center"><div style="border-radius:14px;overflow:hidden;border:1px solid var(--line)">'
        f'<img src="{cfg_panel(w)}" style="display:block;width:100%;image-rendering:pixelated;filter:sepia(0.35) saturate(1.3)"></div>'
        f'<div style="margin-top:14px;font-family:var(--serif);font-style:italic;font-size:30px">{t}</div>'
        f'<div class="muted" style="font-size:20px;margin-top:4px">{c}</div></div>'
        for w, t, c in panels)
    steps = [("训练", "随机丢掉一部分标签，同一个网络同时学会「有条件」和「无条件」两种速度。"),
             ("生成", "两种速度都算一遍，把它们的差放大 w 倍：越大越贴合条件。"),
             ("代价", "w 太大，样本越来越像同一个模板。文生图里常见取值在 4–8 左右。")]
    rows = "".join(f'<div style="display:flex;gap:22px;padding:16px 0;border-bottom:1px solid var(--line);font-size:24px;line-height:1.55">'
                   f'<span class="amber" style="flex:none;font-weight:700;width:60px">{a}</span><span style="color:#c9ced8">{b}</span></div>' for a, b in steps)
    inner = f"""
<h2 style="font-size:70px">CFG：<br>让模型听话的旋钮</h2>
<div style="margin-top:20px;font-family:var(--serif);font-style:italic;font-size:40px;color:#d8d2c4">ũ = (1 − w)·u<sub>∅</sub> + w·u<sub>y</sub></div>
<div style="margin-top:30px;display:grid;grid-template-columns:repeat(4,1fr);gap:20px">{grid}</div>
<div class="mono muted" style="margin-top:16px;font-size:16px;text-align:center">同一个 DiT 在 MNIST 上的真实生成结果，每行一个数字类别</div>
<div style="margin-top:16px">{rows}</div>"""
    return card(7, inner, eyebrow="Concept · Classifier-free guidance")


def c08():
    def node(title, sub, color, w=None):
        width = f"width:{w}px;" if w else ""
        return (f'<div style="{width}padding:20px 22px;border-radius:16px;border:1.5px solid {color};background:rgba(12,17,26,0.9);text-align:center">'
                f'<div style="font-size:27px;font-weight:700">{title}</div><div class="muted" style="margin-top:6px;font-size:19px">{sub}</div></div>')
    arrow_r = '<div style="flex:none;color:var(--gold);font-size:34px;padding:0 10px">→</div>'
    arrow_d = '<div style="text-align:center;color:var(--gold);font-size:34px;line-height:1.2">↓</div>'
    pipe = f"""
<div class="box" style="margin-top:32px;padding:32px 30px">
  <div style="display:flex;align-items:center">{node("「一只橘猫」", "文本提示词", "#8f97a6", 250)}{arrow_r}{node("文本编码器", "CLIP / T5", "var(--teal)", 250)}{arrow_r}
    <div style="flex:1">{node("MM-DiT", "文本 token 与图像 token 一起做注意力", "#cfd9b8")}</div></div>
  <div style="display:grid;grid-template-columns:1fr 1fr;margin-top:6px"><div></div>{arrow_d}</div>
  <div style="display:flex;align-items:center">{node("潜空间噪声", "128 × 128 × 16", "var(--teal)", 250)}{arrow_r}{node("迭代 N 步", "Flow / 扩散采样 + CFG", "var(--amber)", 250)}{arrow_r}
    <div style="flex:1">{node("VAE 解码器", "潜变量 → 1024² 图片", "var(--amber)")}</div></div>
</div>"""
    facts = [("为什么要潜空间", "VAE 先把图片压缩 8 倍，1024² 的图只剩 128²，生成的算力省一个量级。"),
             ("为什么是 Transformer", "把潜变量切成 2×2 的小块，一张图就是 4096 个 token，能像大语言模型一样扩规模。"),
             ("文本怎么起作用", "交叉注意力或 MM-DiT 让每个图像块都能「看」提示词，CFG 再把这种影响放大。")]
    rows = "".join(f'<div style="padding:20px 0;border-bottom:1px solid var(--line)"><div style="font-size:28px;font-weight:700" class="amber">{a}</div>'
                   f'<div style="margin-top:6px;font-size:23px;line-height:1.6;color:#c9ced8">{b}</div></div>' for a, b in facts)
    inner = f"""
<h2 style="font-size:68px">拆开一个<br>现代文生图模型</h2>
<p class="lead">以 Stable Diffusion 3 这一类模型为例，前面所有知识点在这里汇合。</p>
{pipe}
<div style="margin-top:12px">{rows}</div>"""
    return card(8, inner, eyebrow="Concept · CME 296 L4–L5")


QUESTIONS = [
    ("Flow Matching 和 DDPM 是什么关系？", "M2"), ("为什么大家预测噪声，而不是直接预测 score？", "M3"),
    ("ODE 采样和 SDE 采样各有什么优缺点？", "M1"), ("CFG 训练时为什么要随机丢掉条件？", "M4"),
    ("为什么要在 VAE 的潜空间里做扩散？", "M5"), ("DiT 怎么把图片变成 token？patch 大小影响什么？", "M6"),
    ("怎么把 50 步采样压到 1–4 步？", "M7"), ("LoRA 微调为什么还是会「遗忘」？", "M7"),
    ("FID 和 CLIPScore 各测什么，盲区在哪？", "M8"), ("视频生成比图片多了哪些难点？", "M9"),
]


def c09():
    rows = "".join(
        f'<div style="display:grid;grid-template-columns:70px 1fr 70px;align-items:center;padding:19px 0;border-bottom:1px solid var(--line)">'
        f'<span style="font-family:var(--serif);font-weight:900;font-size:36px" class="red">{i:02d}</span>'
        f'<span style="font-size:27px;font-weight:500">{q}</span>'
        f'<span class="mono" style="font-size:16px;text-align:right;color:#a87a2e">{m}</span></div>'
        for i, (q, m) in enumerate(QUESTIONS, 1))
    inner = f"""
<h2 style="font-size:66px">扩散模型面试 <span class="red">高频 10 问</span></h2>
<p class="lead" style="color:#4d4a44">你能答出几道？每道题在仓库里都有对应模块的推导和讲法。</p>
<div style="margin-top:22px">{rows}</div>
<p style="margin-top:20px;font-size:22px;color:#7a7266">完整题库 52 道追问，另有 4 套计时模拟面试和 2 份仿考试自测卷。</p>"""
    return card(9, inner, paper=True, eyebrow="Interview")


def c10():
    items = [("NOTES", "课程笔记", "6.S184 五讲推导 + CME 296 八讲导读，每讲一页速览卡和术语表", "var(--teal)"),
             ("CODE", "可运行代码", "3 份作业从头实现，另加 7 组扩展实验；91 个测试一键跑通", "#cfd9b8"),
             ("PDF", "讲义报告", "5 份 LaTeX 报告共 120 页，含一篇 77 篇引用的知识综述", "var(--amber)"),
             ("PREP", "面试材料", "公式卡、白板代码、系统设计、52 道追问、模拟面试", "var(--coral)")]
    grid = "".join(
        f'<div class="box" style="padding:28px 28px"><div class="mono" style="font-size:16px;color:{c}">{t}</div>'
        f'<div style="margin-top:10px;font-size:34px;font-weight:700">{n}</div>'
        f'<div style="margin-top:10px;font-size:22px;line-height:1.6;color:#b9bfca">{d}</div></div>' for t, n, d, c in items)
    routes = [("两周后面试", "按 CURRICULUM 九个模块走一遍"), ("只有一个周末", "公式卡 + 高频题 + 一套模拟面试"),
              ("想系统学", "先读笔记，再跑对应的 Lab 代码")]
    rt = "".join(f'<div style="display:flex;gap:18px;padding:12px 0;font-size:25px"><span class="amber" style="flex:none;width:200px;font-weight:700">{a}</span>'
                 f'<span style="color:#c9ced8">{b}</span></div>' for a, b in routes)
    inner = f"""
<h2>仓库里<br>都有什么</h2>
<div style="margin-top:30px;display:grid;grid-template-columns:1fr 1fr;gap:18px">{grid}</div>
<div class="mono gold" style="margin-top:28px;font-size:18px">怎么用</div>
<div style="margin-top:6px">{rt}</div>
<div class="box" style="margin-top:28px;padding:26px 36px;display:flex;justify-content:space-between;align-items:center">
  <div><div class="mono muted" style="font-size:16px">Gitee · 开源 · MIT License</div>
  <div style="margin-top:10px;font-family:var(--mono);font-size:30px" class="grad">{URL}</div></div>
  <div style="font-size:52px" class="amber">↗</div></div>
<p style="margin-top:16px;font-size:18px;color:#5d6574">与 MIT、Stanford 及课程团队无隶属关系。解答从头写，不收录官方解答。</p>"""
    return card(10, inner, eyebrow="Materials")


CARDS = {"01": (c01, "cover"), "02": (c02, "core-idea"), "03": (c03, "two-courses"), "04": (c04, "roadmap"),
         "05": (c05, "flow-matching"), "06": (c06, "diffusion-score-flow"), "07": (c07, "cfg"),
         "08": (c08, "text-to-image"), "09": (c09, "interview-questions"), "10": (c10, "materials")}


def shoot(browser, html_doc, out, w, h, scale):
    ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=scale)
    pg = ctx.new_page()
    pg.set_content(html_doc, wait_until="load", timeout=120_000)
    pg.evaluate("document.fonts.ready")
    pg.wait_for_timeout(300)
    loaded = pg.evaluate("() => [...new Set([...document.fonts].filter(f => f.status === 'loaded').map(f => f.family))]")
    if len(loaded) < 4:
        raise SystemExit(f"{out.name}: only {loaded} loaded")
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
    pg.screenshot(path=str(out), type="jpeg", quality=92)
    ctx.close()
    print(out.relative_to(ROOT))


def main(argv):
    want = set(argv) or {"cover", *CARDS}
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        if "cover" in want:
            shoot(browser, cover(), ROOT / "assets" / "mit-6s184-cover.jpg", 1024, 512, 2)
        for k, (fn, slug) in CARDS.items():
            if k in want:
                shoot(browser, fn(), ROOT / "assets" / "xiaohongshu" / f"{k}-{slug}.jpg", 1080, 1440, 1)
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1:])
