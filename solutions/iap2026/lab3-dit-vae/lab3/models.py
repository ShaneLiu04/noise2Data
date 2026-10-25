"""Lab 3 networks: diffusion transformer (DiT) and convolutional VAE.

Interfaces follow the starter notebook (same class names, constructor arguments and shapes) so the
same code is pasted into ``lab_three_solution.ipynb``. Extra keyword arguments exist only for the
ablations in ``run_experiments.py`` and default to the starter behaviour.
"""

from __future__ import annotations

import math
from typing import List, Optional, Type

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange


class MLP(nn.Module):
    def __init__(self, dims: List[int], activation: Type[nn.Module] = nn.SiLU, final_init: bool = False):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(activation())
        self.net = nn.Sequential(*layers)
        if final_init:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPConditionalVectorField(nn.Module):
    """u_theta(x, t, y) = MLP([x, t, emb(y)]) for vector data (GMM sanity check)."""

    def __init__(self, dim: int, hidden_dim: int, class_dim: int, num_classes: int):
        super().__init__()
        self.mlp = MLP([dim + class_dim + 1, hidden_dim, hidden_dim, dim])
        self.class_embedding = nn.Embedding(num_classes + 1, class_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        t = t.reshape(x.shape[0], 1)
        return self.mlp(torch.cat([x, t, self.class_embedding(y)], dim=-1))


# ----------------------------------------------------------------------------------------- DiT


class FourierEncoder(nn.Module):
    """t -> [cos(2 pi w t), sin(2 pi w t)], w ~ N(0, 1) learnable."""

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.half_dim = dim // 2
        self.weights = nn.Parameter(torch.randn(1, self.half_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        f = 2 * math.pi * t.reshape(-1, 1) * self.weights  # b d/2
        return torch.cat([torch.cos(f), torch.sin(f)], dim=-1)


class Patchifier(nn.Module):
    """b c H W -> b (H/p W/p) d via a stride-p convolution."""

    def __init__(self, img_size: int, patch_size: int, c_in: int, dim: int):
        super().__init__()
        assert img_size % patch_size == 0, "Image size must be divisible by patch size"
        self.proj = nn.Conv2d(c_in, dim, kernel_size=patch_size, stride=patch_size)
        self.to_tokens = Rearrange("b d h w -> b (h w) d")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_tokens(self.proj(x))


class MHA(nn.Module):
    """Multi-head self-attention. ``fused`` switches softmax(QK^T/sqrt(d))V to torch's SDPA kernel."""

    def __init__(self, dim: int, heads: int, fused: bool = True):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.fused = heads, fused
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)                                     # b n d each
        q, k, v = (rearrange(a, "b n (h e) -> b h n e", h=self.heads) for a in (q, k, v))
        if self.fused:
            o = F.scaled_dot_product_attention(q, k, v)
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])               # b h n n
            o = att.softmax(dim=-1) @ v                                            # b h n e
        return self.out(rearrange(o, "b h n e -> b n (h e)"))


class DiffusionTransformerLayer(nn.Module):
    """Pre-LN transformer block conditioned on c.

    cond="adaln_zero": LN without affine; (shift, scale, gate) x 2 regressed from c, regressor zero-init
                       so every block starts as the identity (DiT, Peebles & Xie 2023).
    cond="adaln":      same, default init (gates start random).
    cond="add":        no modulation; c is added to every token before the block (in-context style).
    """

    def __init__(self, dim: int, heads: int, cond: str = "adaln_zero", fused: bool = True):
        super().__init__()
        assert cond in ("adaln_zero", "adaln", "add")
        self.cond = cond
        affine = cond == "add"
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=affine, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=affine, eps=1e-6)
        if cond != "add":
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
            if cond == "adaln_zero":
                nn.init.zeros_(self.ada[-1].weight)
                nn.init.zeros_(self.ada[-1].bias)
        self.attn = MHA(dim, heads, fused=fused)
        self.ff = MLP([dim, 4 * dim, dim], activation=nn.GELU)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        if self.cond == "add":
            x = x + c[:, None]
            x = x + self.attn(self.norm1(x))
            return x + self.ff(self.norm2(x))
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(c)[:, None].chunk(6, dim=-1)        # each b 1 d
        x = x + g1 * self.attn(self.norm1(x) * (1 + sc1) + sh1)
        return x + g2 * self.ff(self.norm2(x) * (1 + sc2) + sh2)


class DiffusionTransformer(nn.Module):
    def __init__(self, depth: int, n_tokens: int, dim: int, pos_emb: bool = True, **layer_kwargs):
        super().__init__()
        self.pos = nn.Parameter(0.02 * torch.randn(1, n_tokens, dim)) if pos_emb else None
        self.layers = nn.ModuleList([DiffusionTransformerLayer(dim, **layer_kwargs) for _ in range(depth)])

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        if self.pos is not None:
            x = x + self.pos
        for layer in self.layers:
            x = layer(x, c)
        return x


class Depatchifier(nn.Module):
    """b n d -> LN -> Linear to f p^2 -> b f H W -> 3x3 conv to c_out (zero-init: initial field is 0)."""

    def __init__(self, img_size: int, patch_size: int, dim: int, final_dim: int, c_out: int):
        super().__init__()
        assert img_size % patch_size == 0, "Image size must be divisible by patch size"
        self.patch_size = patch_size
        g = img_size // patch_size
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, final_dim * patch_size ** 2)
        self.to_grid = Rearrange("b (h w) (f p q) -> b f (h p) (w q)", h=g, w=g, p=patch_size, q=patch_size)
        self.conv = nn.Conv2d(final_dim, c_out, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.to_grid(self.proj(self.norm(x))))


class DiffusionTransformerFlowModel(nn.Module):
    """u_theta(x | t, y): patchify -> DiT conditioned on emb(t) + emb(y) -> depatchify."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 8,
        num_layers: int = 12,
        c: int = 1,
        dim: int = 256,
        heads: int = 4,
        final_dim: int = 10,
        n_classes: int = 11,
        cond: str = "adaln_zero",
        pos_emb: bool = True,
        fused: bool = True,
    ):
        super().__init__()
        self.time_embedder = nn.Sequential(FourierEncoder(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.y_embedder = nn.Embedding(n_classes, dim)
        self.patchifier = Patchifier(img_size, patch_size, c, dim)
        n_tokens = (img_size // patch_size) ** 2
        self.dit = DiffusionTransformer(num_layers, n_tokens, dim, pos_emb=pos_emb, heads=heads, cond=cond, fused=fused)
        self.depatchifier = Depatchifier(img_size, patch_size, dim, final_dim, c)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cond = self.time_embedder(t.reshape(-1)) + self.y_embedder(y)              # b d
        return self.depatchifier(self.dit(self.patchifier(x), cond))


# ----------------------------------------------------------------------------------------- VAE


class ResidualBlock(nn.Module):
    """x + conv1x1(act(conv3x3(GN(x)))); the 1x1 conv is zero-init so the block starts as identity."""

    def __init__(self, channels: int, act: Type[nn.Module] = nn.SiLU):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = act()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.act(self.conv1(self.norm(x))))


def _heads(channels: int) -> int:
    return max(1, channels // 16)


class AttnBlock(nn.Module):
    """Spatial self-attention over the h*w positions, then a feed-forward, both pre-LN residual."""

    def __init__(self, channels: int):
        super().__init__()
        self.reshape1 = Rearrange("b c h w -> b (h w) c")
        self.norm1 = nn.LayerNorm(channels)
        self.attn = MHA(channels, _heads(channels))
        self.norm2 = nn.LayerNorm(channels)
        self.ff = MLP([channels, 4 * channels, channels])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = self.reshape1(x)
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return rearrange(x, "b (h w) c -> b c h w", h=h, w=w)


class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, downsample_channels: Optional[int] = None, attn: bool = True):
        super().__init__()
        self.res1 = ResidualBlock(in_channels)
        self.res2 = ResidualBlock(in_channels)
        self.attn = AttnBlock(in_channels) if attn else nn.Identity()
        self.down = (nn.Conv2d(in_channels, downsample_channels, kernel_size=3, padding=1, stride=2)
                     if downsample_channels is not None else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(self.res2(self.res1(x)))
        return self.down(x) if self.down is not None else x


class Encoder(nn.Module):
    """x -> (z_mean, scalar z_logvar). ``latent_channels`` (default: deepest width) sets c of the latent."""

    def __init__(self, in_channels: int, hidden_channels: list[int], latent_channels: Optional[int] = None,
                 attn_max_res: int = 0):
        super().__init__()
        self.init_conv = nn.Conv2d(in_channels, hidden_channels[0], kernel_size=3, padding=1)
        ch_out = hidden_channels[1:] + [None]
        res = [32 // 2 ** i for i in range(len(hidden_channels))]
        self.blocks = nn.ModuleList([EncoderBlock(i, o, attn=attn_max_res == 0 or r <= attn_max_res)
                                     for i, o, r in zip(hidden_channels, ch_out, res)])
        z_dim = hidden_channels[-1]
        self.z_mean = nn.Sequential(nn.GroupNorm(1, z_dim), nn.Conv2d(z_dim, latent_channels or z_dim, kernel_size=1))
        self.logvar = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor):
        x = self.init_conv(x)
        for blk in self.blocks:
            x = blk(x)
        return self.z_mean(x), self.logvar


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, upsample_channels: Optional[int] = None, attn: bool = True):
        super().__init__()
        self.res1 = ResidualBlock(in_channels)
        self.res2 = ResidualBlock(in_channels)
        self.attn = AttnBlock(in_channels) if attn else nn.Identity()
        self.upsample = (nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                       nn.Conv2d(in_channels, upsample_channels, kernel_size=3, padding=1))
                         if upsample_channels is not None else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(self.res2(self.res1(x)))
        return self.upsample(x) if self.upsample is not None else x


class Decoder(nn.Module):
    def __init__(self, out_channels: int, hidden_channels: list[int], latent_channels: Optional[int] = None,
                 attn_max_res: int = 0):
        super().__init__()
        n = len(hidden_channels)
        self.in_conv = (nn.Conv2d(latent_channels, hidden_channels[0], kernel_size=3, padding=1)
                        if latent_channels not in (None, hidden_channels[0]) else nn.Identity())
        ch_out = hidden_channels[1:] + [None]
        res = [32 // 2 ** (n - 1 - i) for i in range(n)]
        self.blocks = nn.ModuleList([DecoderBlock(i, o, attn=attn_max_res == 0 or r <= attn_max_res)
                                     for i, o, r in zip(hidden_channels, ch_out, res)])
        x_dim = hidden_channels[-1]
        self.x_mean = nn.Sequential(nn.GroupNorm(1, x_dim), nn.Conv2d(x_dim, out_channels, kernel_size=1))
        self.logvar = nn.Parameter(torch.zeros(()))

    def forward(self, z: torch.Tensor):
        x = self.in_conv(z)
        for blk in self.blocks:
            x = blk(x)
        return self.x_mean(x), self.logvar


class VAE(nn.Module):
    """Gaussian encoder/decoder with scalar learned log-variances.

    loss = E_q[-log N(x; x_mean, e^{x_logvar})] + beta * KL(N(z_mean, e^{z_logvar}) || N(0, I)),
    both summed over dimensions and averaged over the batch.
    """

    def __init__(self, data_channels: int, hidden_channels: list[int], beta: float = 0.1,
                 latent_channels: Optional[int] = None, attn_max_res: int = 0):
        super().__init__()
        self.beta = beta
        self._encoder = Encoder(data_channels, hidden_channels, latent_channels, attn_max_res)
        self._decoder = Decoder(data_channels, list(reversed(hidden_channels)), latent_channels, attn_max_res)

    def encode(self, x: torch.Tensor):
        return self._encoder(x)

    def decode(self, z: torch.Tensor):
        return self._decoder(z)

    def forward(self, x: torch.Tensor):
        z_mean, z_logvar = self.encode(x)
        z = z_mean + torch.exp(0.5 * z_logvar) * torch.randn_like(z_mean)
        x_mean, x_logvar = self.decode(z)
        return z_mean, z_logvar, x_mean, x_logvar

    @staticmethod
    def kl(z_mean: torch.Tensor, z_logvar: torch.Tensor) -> torch.Tensor:
        """Per-sample KL(N(mu, sigma^2 I) || N(0, I)) = 1/2 sum(mu^2 + sigma^2 - 1 - log sigma^2)."""
        lv = z_logvar.expand_as(z_mean)
        return 0.5 * (z_mean ** 2 + lv.exp() - 1 - lv).flatten(1).sum(1)

    @staticmethod
    def nll(x_mean: torch.Tensor, x_logvar: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Per-sample -log N(x; x_mean, e^{x_logvar} I)."""
        lv = x_logvar.expand_as(x_mean)
        return 0.5 * ((x - x_mean) ** 2 / lv.exp() + lv + math.log(2 * math.pi)).flatten(1).sum(1)

    def compute_loss(self, z_mean, z_logvar, x_mean, x_logvar, x_true):
        kl_loss = self.beta * self.kl(z_mean, z_logvar).mean()
        recon_loss = self.nll(x_mean, x_logvar, x_true).mean()
        return kl_loss + recon_loss
