"""Unit tests for lab3 (CPU, < 1 min)."""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab3.evaluate import frechet  # noqa: E402
from lab3.flow import CFGField, cfg_loss, drop_labels, sample  # noqa: E402
from lab3.models import (MHA, VAE, Depatchifier, DiffusionTransformerFlowModel, DiffusionTransformerLayer,  # noqa: E402
                         FourierEncoder, MLPConditionalVectorField, Patchifier, ResidualBlock)

torch.manual_seed(0)


def test_fourier_encoder_formula():
    enc = FourierEncoder(8)
    t = torch.tensor([0.0, 0.3, 1.0])
    e = enc(t)
    assert e.shape == (3, 8)
    f = 2 * math.pi * t[:, None] * enc.weights
    assert torch.allclose(e, torch.cat([f.cos(), f.sin()], -1))
    assert torch.allclose(e[0, :4], torch.ones(4)) and torch.allclose(e[0, 4:], torch.zeros(4))
    assert torch.allclose(enc(t.view(3, 1, 1, 1)), e)  # starter passes t as b 1 1 1


@pytest.mark.parametrize("p", [1, 2, 4, 8])
def test_patchify_token_count_and_depatchify_shape(p):
    pf = Patchifier(32, p, 1, 16)
    x = torch.randn(2, 1, 32, 32)
    tok = pf(x)
    assert tok.shape == (2, (32 // p) ** 2, 16)
    dp = Depatchifier(32, p, 16, 10, 1)
    assert dp(tok).shape == x.shape


def test_patchifier_token_order_is_row_major():
    pf = Patchifier(8, 4, 1, 1)
    with torch.no_grad():
        pf.proj.weight.fill_(1.0)
        pf.proj.bias.zero_()
    x = torch.zeros(1, 1, 8, 8)
    x[0, 0, :4, 4:] = 1.0  # top-right patch
    assert pf(x)[0, :, 0].tolist() == [0.0, 16.0, 0.0, 0.0]


def test_mha_manual_equals_sdpa_and_is_permutation_equivariant():
    m = MHA(32, 4, fused=False)
    x = torch.randn(3, 7, 32)
    out = m(x)
    m.fused = True
    assert torch.allclose(out, m(x), atol=1e-5)
    perm = torch.randperm(7)
    assert torch.allclose(m(x[:, perm]), out[:, perm], atol=1e-5)


def test_adaln_zero_block_starts_as_identity():
    blk = DiffusionTransformerLayer(32, 4, cond="adaln_zero")
    x, c = torch.randn(2, 5, 32), torch.randn(2, 32)
    assert torch.allclose(blk(x, c), x)
    blk2 = DiffusionTransformerLayer(32, 4, cond="adaln")
    assert not torch.allclose(blk2(x, c), x)


def test_dit_shapes_zero_init_and_conditioning():
    net = DiffusionTransformerFlowModel(32, 4, 2, 1, 32, 4, 4, 11)
    x, t, y = torch.randn(2, 1, 32, 32), torch.rand(2), torch.tensor([3, 10])
    assert net(x, t, y).shape == x.shape
    assert torch.count_nonzero(net(x, t, y)) == 0  # zero-init output conv: initial field is 0
    torch.nn.init.normal_(net.depatchifier.conv.weight)
    for layer in net.dit.layers:
        torch.nn.init.normal_(layer.ada[-1].weight, std=0.1)
    out_a = net(x, t, torch.tensor([3, 3]))
    out_b = net(x, t, torch.tensor([4, 4]))
    assert not torch.allclose(out_a, out_b)
    latent = DiffusionTransformerFlowModel(4, 1, 2, 128, 32, 4, 4, 11)
    z = torch.randn(2, 128, 4, 4)
    assert latent(z, t, y).shape == z.shape


def test_label_dropout_rate():
    g = torch.Generator().manual_seed(0)
    y = torch.zeros(200_000, dtype=torch.long)
    frac = (drop_labels(y, 0.35, 10, g) == 10).float().mean().item()
    assert abs(frac - 0.35) < 0.005


def test_cfg_w1_equals_conditional_and_w0_equals_null():
    net = MLPConditionalVectorField(2, 16, 2, 3)
    x, t, y = torch.randn(5, 2), torch.rand(5), torch.tensor([0, 1, 2, 0, 1])
    assert torch.allclose(CFGField(net, 1.0, 3)(x, t, y), net(x, t, y))
    assert torch.allclose(CFGField(net, 0.0, 3)(x, t, y), net(x, t, torch.full_like(y, 3)))
    w = 2.5
    ref = (1 - w) * net(x, t, torch.full_like(y, 3)) + w * net(x, t, y)
    assert torch.allclose(CFGField(net, w, 3)(x, t, y), ref, atol=1e-6)


def test_cfg_loss_is_zero_for_oracle_field():
    """If z is a single point, u(x,t) = (z - x)/(1 - t) is the exact marginal field: loss = 0."""
    z0 = torch.randn(1, 3)

    class Oracle(torch.nn.Module):
        def forward(self, x, t, y):
            return (z0 - x) / (1 - t[:, None])

    z = z0.expand(64, 3)
    loss = cfg_loss(Oracle(), z, torch.zeros(64, dtype=torch.long), 0.3, 10)
    assert loss.item() < 1e-8


def test_euler_transports_to_point_mass():
    z0 = torch.tensor([[2.0, -1.0]])
    field = lambda x, t, y: (z0 - x) / (1 - t[:, None])
    x1 = sample(field, torch.randn(100, 2), torch.zeros(100, dtype=torch.long), 50, t_end=0.999)
    assert (x1 - z0).abs().max() < 0.01


def test_vae_kl_closed_form_and_nll():
    zm = torch.zeros(4, 8, 2, 2)
    assert torch.allclose(VAE.kl(zm, torch.tensor(0.0)), torch.zeros(4))
    lv = torch.tensor(math.log(4.0))  # sigma = 2
    assert torch.allclose(VAE.kl(zm, lv), torch.full((4,), 32 * 0.5 * (4 - 1 - math.log(4))), atol=1e-5)
    x = torch.randn(3, 1, 4, 4)
    ref = -torch.distributions.Normal(x * 0, 1.0).log_prob(x).flatten(1).sum(1)
    assert torch.allclose(VAE.nll(torch.zeros_like(x), torch.tensor(0.0), x), ref, atol=1e-5)


def test_vae_shapes_residual_identity_and_loss():
    rb = ResidualBlock(8)
    h = torch.randn(2, 8, 4, 4)
    assert torch.allclose(rb(h), h)
    vae = VAE(1, [8, 16, 16, 32], beta=10.0)
    x = torch.randn(2, 1, 32, 32)
    zm, zl, xm, xl = vae(x)
    assert zm.shape == (2, 32, 4, 4) and xm.shape == x.shape and zl.dim() == 0
    loss = vae.compute_loss(zm, zl, xm, xl, x)
    assert torch.isclose(loss, 10.0 * VAE.kl(zm, zl).mean() + VAE.nll(xm, xl, x).mean())
    small = VAE(1, [8, 16, 16, 32], beta=1.0, latent_channels=4)
    assert small.encode(x)[0].shape == (2, 4, 4, 4) and small(x)[2].shape == x.shape


def test_frechet_distance():
    import numpy as np
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 4))
    s = a @ a.T + np.eye(4)
    mu = rng.normal(size=4)
    assert abs(frechet(mu, s, mu, s)) < 1e-8
    # 1-d Gaussians: (m1-m2)^2 + (s1 - s2)^2
    assert abs(frechet(np.array([1.0]), np.array([[4.0]]), np.array([0.0]), np.array([[1.0]])) - 2.0) < 1e-9


def test_gmm_cfg_sanity_short_training():
    """Question 2.4 in miniature: conditional samples land on the requested mode."""
    from lab3.flow import train
    torch.manual_seed(0)
    means = 2 * torch.tensor([[math.cos(a), math.sin(a)] for a in (0, 2 * math.pi / 3, 4 * math.pi / 3)])
    net = MLPConditionalVectorField(2, 64, 2, 3)

    def loss_fn():
        y = torch.randint(0, 3, (256,))
        z = means[y] + 0.2 * torch.randn(256, 2)
        return cfg_loss(net, z, y, 0.25, 3)

    train(net, loss_fn, 1500, lr=3e-3, warmup=50, ema_decay=None, log_every=500)
    y = torch.arange(3).repeat_interleave(200)
    x = sample(CFGField(net, 1.0, 3), torch.randn(600, 2), y, 50)
    pred = torch.cdist(x, means).argmin(1)
    assert (pred == y).float().mean() > 0.95
