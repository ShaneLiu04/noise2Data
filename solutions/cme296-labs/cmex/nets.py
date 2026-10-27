"""Small DiTs for the CME 296 lecture 5 / 8 experiments: text conditioning and short videos.

Every block is adaLN-Zero (Lab 3). Variants differ only in how text or time enters:

text  "bow"     pooled mean of token embeddings -> adaLN      (order-blind by construction)
      "concat"  concatenated token embeddings -> MLP -> adaLN (order-aware pooled vector)
      "xattn"   image tokens cross-attend to text tokens        (SD 1.x / PixArt style)
      "joint"   MM-DiT: text and image tokens in one attention, separate weights per modality (SD3 style)
video "joint"   full attention over all frames' tokens
      "factorized" alternating spatial (within a frame) and temporal (same location across frames) attention
      "frame"   spatial attention only; frames share conditioning but never see each other
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from . import LAB3  # noqa: F401
from lab3.models import MLP, FourierEncoder


def attention(q, k, v, heads):
    q, k, v = (rearrange(a, "b n (h e) -> b h n e", h=heads) for a in (q, k, v))
    return rearrange(F.scaled_dot_product_attention(q, k, v), "b h n e -> b n (h e)")


class Modulation(nn.Module):
    def __init__(self, dim, k):
        super().__init__()
        self.lin = nn.Linear(dim, k * dim)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.k = k

    def forward(self, c):
        return self.lin(F.silu(c))[:, None].chunk(self.k, dim=-1)


class Block(nn.Module):
    """adaLN-Zero transformer block; optional cross-attention; optional grouped (factorized) attention."""

    def __init__(self, dim, heads, cross=False):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mod = Modulation(dim, 6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ff = MLP([dim, 4 * dim, dim], activation=nn.GELU)
        self.cross = cross
        if cross:
            self.norm_c = nn.LayerNorm(dim, eps=1e-6)
            self.q_c = nn.Linear(dim, dim)
            self.kv_c = nn.Linear(dim, 2 * dim)
            self.out_c = nn.Linear(dim, dim)
            nn.init.zeros_(self.out_c.weight)
            nn.init.zeros_(self.out_c.bias)

    def _self_attn(self, h, group):
        if group is None:
            return self.out(attention(*self.qkv(h).chunk(3, -1), self.heads))
        kind, T = group
        pat = "b (T n) d -> (b T) n d" if kind == "spatial" else "b (T n) d -> (b n) T d"
        back = "(b T) n d -> b (T n) d" if kind == "spatial" else "(b n) T d -> b (T n) d"
        b = h.shape[0]
        g = rearrange(h, pat, T=T)
        a = self.out(attention(*self.qkv(g).chunk(3, -1), self.heads))
        return rearrange(a, back, b=b, T=T)

    def forward(self, x, c, ctx=None, group=None):
        sh1, sc1, g1, sh2, sc2, g2 = self.mod(c)
        x = x + g1 * self._self_attn(self.norm1(x) * (1 + sc1) + sh1, group)
        if self.cross:
            k, v = self.kv_c(ctx).chunk(2, -1)
            x = x + self.out_c(attention(self.q_c(self.norm_c(x)), k, v, self.heads))
        return x + g2 * self.ff(self.norm2(x) * (1 + sc2) + sh2)


class JointBlock(nn.Module):
    """MM-DiT block: per-modality modulation, projections and MLPs; one attention over both token sets."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads

        def stream():
            return nn.ModuleDict({"n1": nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6),
                                  "n2": nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6),
                                  "mod": Modulation(dim, 6), "qkv": nn.Linear(dim, 3 * dim),
                                  "out": nn.Linear(dim, dim), "ff": MLP([dim, 4 * dim, dim], activation=nn.GELU)})

        self.img, self.txt = stream(), stream()

    def forward(self, x, y, c):
        mx, my = self.img["mod"](c), self.txt["mod"](c)
        hx = self.img["n1"](x) * (1 + mx[1]) + mx[0]
        hy = self.txt["n1"](y) * (1 + my[1]) + my[0]
        qx, kx, vx = self.img["qkv"](hx).chunk(3, -1)
        qy, ky, vy = self.txt["qkv"](hy).chunk(3, -1)
        a = attention(torch.cat([qx, qy], 1), torch.cat([kx, ky], 1), torch.cat([vx, vy], 1), self.heads)
        ax, ay = a[:, :x.shape[1]], a[:, x.shape[1]:]
        x = x + mx[2] * self.img["out"](ax)
        y = y + my[2] * self.txt["out"](ay)
        x = x + mx[5] * self.img["ff"](self.img["n2"](x) * (1 + mx[4]) + mx[3])
        y = y + my[5] * self.txt["ff"](self.txt["n2"](y) * (1 + my[4]) + my[3])
        return x, y


class _Head(nn.Module):
    def __init__(self, dim, p):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mod = Modulation(dim, 2)
        self.lin = nn.Linear(dim, p * p)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, h, c):
        sh, sc = self.mod(c)
        return self.lin(self.norm(h) * (1 + sc) + sh)


def _time_embedder(dim):
    return nn.Sequential(FourierEncoder(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))


class TextDiT(nn.Module):
    """u(x | t, caption) on 32x64 two-digit canvases; caption = (left digit, right digit), token 10 = null."""

    def __init__(self, variant, H=32, W=64, p=8, depth=4, dim=128, heads=4, vocab=11, n_txt=2):
        super().__init__()
        assert variant in ("bow", "concat", "xattn", "joint")
        self.variant, self.p, self.gh, self.gw = variant, p, H // p, W // p
        self.patch = nn.Conv2d(1, dim, p, p)
        self.pos = nn.Parameter(0.02 * torch.randn(1, self.gh * self.gw, dim))
        self.temb = _time_embedder(dim)
        self.tok = nn.Embedding(vocab, dim)
        self.tpos = nn.Parameter(0.02 * torch.randn(1, n_txt, dim))
        if variant == "concat":
            self.pool = MLP([n_txt * dim, dim, dim])
        if variant == "joint":
            self.blocks = nn.ModuleList([JointBlock(dim, heads) for _ in range(depth)])
        else:
            self.blocks = nn.ModuleList([Block(dim, heads, cross=variant == "xattn") for _ in range(depth)])
        self.head = _Head(dim, p)

    def forward(self, x, t, txt):
        h = rearrange(self.patch(x), "b d h w -> b (h w) d") + self.pos
        c = self.temb(t.reshape(-1))
        e = self.tok(txt)
        if self.variant == "bow":
            c = c + e.mean(1)
        elif self.variant == "concat":
            c = c + self.pool(e.flatten(1))
        ctx = e + self.tpos
        for blk in self.blocks:
            if self.variant == "joint":
                h, ctx = blk(h, ctx, c)
            else:
                h = blk(h, c, ctx=ctx)
        out = self.head(h, c)
        return rearrange(out, "b (h w) (p q) -> b 1 (h p) (w q)", h=self.gh, w=self.gw, p=self.p, q=self.p)


class VideoDiT(nn.Module):
    """u(x | t, digit, direction) for x of shape (b, T, 1, H, W)."""

    def __init__(self, variant, T=4, H=32, p=8, depth=4, dim=128, heads=4, n_classes=10, n_dirs=4):
        super().__init__()
        assert variant in ("joint", "factorized", "frame")
        assert variant != "factorized" or depth % 2 == 0
        self.variant, self.T, self.p, self.g = variant, T, p, H // p
        self.patch = nn.Conv2d(1, dim, p, p)
        self.pos_s = nn.Parameter(0.02 * torch.randn(1, 1, self.g * self.g, dim))
        self.pos_t = nn.Parameter(0.02 * torch.randn(1, T, 1, dim))
        self.temb = _time_embedder(dim)
        self.cls = nn.Embedding(n_classes, dim)
        self.dir = nn.Embedding(n_dirs, dim)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.head = _Head(dim, p)

    def _group(self, i):
        if self.variant == "joint":
            return None
        if self.variant == "frame":
            return ("spatial", self.T)
        return ("spatial", self.T) if i % 2 == 0 else ("temporal", self.T)

    def forward(self, x, t, y, d):
        b, T = x.shape[:2]
        h = rearrange(self.patch(rearrange(x, "b T c H W -> (b T) c H W")), "(b T) d h w -> b T (h w) d", b=b)
        h = rearrange(h + self.pos_s + self.pos_t, "b T n d -> b (T n) d")
        c = self.temb(t.reshape(-1)) + self.cls(y) + self.dir(d)
        for i, blk in enumerate(self.blocks):
            h = blk(h, c, group=self._group(i))
        out = rearrange(self.head(h, c), "b (T n) e -> (b T) n e", T=T)
        out = rearrange(out, "B (h w) (p q) -> B 1 (h p) (w q)", h=self.g, w=self.g, p=self.p, q=self.p)
        return rearrange(out, "(b T) c H W -> b T c H W", b=b)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
