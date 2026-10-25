import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab2 import core  # noqa: E402
from lab2.metrics import mmd_rbf, occupancy_tv  # noqa: E402


@pytest.fixture
def g():
    return torch.Generator().manual_seed(0)


GMM = core.GaussianMixture.symmetric_2D(5, 1.0, 10.0)


@pytest.mark.parametrize("name", ["sqrt", "linear", "cosine"])
def test_schedule_boundaries_and_derivatives(name):
    s = core.SCHEDULES[name]
    z, o = torch.zeros(1, 1), torch.ones(1, 1)
    assert torch.allclose(s.alpha(z), z) and torch.allclose(s.alpha(o), o)
    assert torch.allclose(s.beta(z), o) and torch.allclose(s.beta(o), z, atol=1e-6)
    t = torch.linspace(0.05, 0.9, 7).view(-1, 1).requires_grad_(True)
    for f, df in ((s.alpha, s.dalpha), (s.beta, s.dbeta)):
        (grad,) = torch.autograd.grad(f(t).sum(), t)
        assert torch.allclose(grad, df(t).detach(), atol=1e-4)


def test_gaussian_conditional_path_moments(g):
    path = core.GaussianPath(GMM, core.SqrtSchedule())
    z = torch.tensor([[3.0, -2.0]]).expand(50000, 2)
    t = torch.full((50000, 1), 0.36)
    x = path.sample_conditional(z, t, g)
    assert torch.allclose(x.mean(0), 0.36 * z[0], atol=0.02)
    assert torch.allclose(x.var(0), torch.full((2,), 0.64), rtol=0.03)


def test_conditional_score_matches_autograd():
    path = core.GaussianPath(GMM, core.SqrtSchedule())
    z = torch.tensor([[1.0, 2.0]])
    t = torch.tensor([[0.3]])
    x = torch.tensor([[0.5, -1.0]], requires_grad=True)
    a, b = path.s.alpha(t), path.s.beta(t)
    logp = -((x - a * z) ** 2).sum() / (2 * b**2)
    (grad,) = torch.autograd.grad(logp, x)
    assert torch.allclose(grad, path.conditional_score(x.detach(), z, t), atol=1e-6)


def test_conditional_velocity_transports_conditional_path(g):
    # Linear schedule: u(x|z) is constant along each conditional trajectory, so Euler is exact.
    path = core.GaussianPath(GMM, core.LinearSchedule())
    z = torch.tensor([[4.0, 1.0]]).expand(2000, 2)
    x0 = torch.randn(2000, 2, generator=g)
    field = lambda x, t: path.conditional_velocity(x, z, t)  # noqa: E731
    x = core.sample_ode(field, x0, 10, t1=0.9)
    assert torch.allclose(x, 0.1 * x0 + 0.9 * z, atol=1e-5)


def test_marginal_score_matches_autograd_of_marginal_density():
    path = core.GaussianPath(GMM, core.SqrtSchedule())
    t = torch.full((6, 1), 0.7)
    x = torch.randn(6, 2, generator=torch.Generator().manual_seed(3)) * 5
    a, b = 0.7, math.sqrt(0.3)
    pt = core.GaussianMixture(a * GMM.means, torch.sqrt(a**2 * GMM.stds**2 + b**2), torch.ones(5))
    xr = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(pt.log_density(xr).sum(), xr)
    assert torch.allclose(grad, path.marginal_score(x, t), atol=1e-4)


def test_marginal_velocity_and_score_are_linked():
    # u_t(x) = (da/a) x + (b^2 da/a - db b) score_t(x) for Gaussian paths.
    path = core.GaussianPath(GMM, core.SqrtSchedule())
    t = torch.full((8, 1), 0.45)
    x = torch.randn(8, 2, generator=torch.Generator().manual_seed(1)) * 4
    s = path.score_from_velocity(path.marginal_velocity(x, t), x, t)
    assert torch.allclose(s, path.marginal_score(x, t), atol=1e-4)


def test_exact_marginal_velocity_generates_data(g):
    path = core.GaussianPath(GMM, core.SqrtSchedule())
    x = core.sample_ode(path.marginal_velocity, torch.randn(3000, 2, generator=g), 400, t1=1 - 1e-3)
    ref = GMM.sample(3000, generator=g)
    assert mmd_rbf(x, ref) < 0.01
    assert occupancy_tv(x, GMM.means, GMM.probs) < 0.04


def test_cfm_loss_of_exact_field_is_the_floor(g):
    # E||u_theta - u(x|z)||^2 = E||u_theta - u(x)||^2 + floor: the exact field attains the floor.
    path = core.GaussianPath(GMM, core.SqrtSchedule())
    zero = lambda x, t: torch.zeros_like(x)  # noqa: E731
    exact = core.cfm_loss(path.marginal_velocity, path, 100000, torch.Generator().manual_seed(0), t_max=0.99)
    other = core.cfm_loss(zero, path, 100000, torch.Generator().manual_seed(0), t_max=0.99)
    assert 0 < exact < other


def test_linear_path_velocity_is_z_minus_x0(g):
    path = core.LinearPath(core.Gaussian.isotropic(2, 1.0), core.Checkerboard())
    z = path.data.sample(100, generator=g)
    x0 = torch.randn(100, 2, generator=g)
    t = torch.rand(100, 1, generator=g) * 0.99
    x = path.sample_conditional(z, t, x0=x0)
    assert torch.allclose(path.conditional_velocity(x, z, t), z - x0, atol=1e-3)


def test_minibatch_ot_is_a_cheaper_permutation(g):
    x0, z = torch.randn(256, 2, generator=g), core.Checkerboard().sample(256, generator=g)
    _, zp = core.minibatch_ot(x0, z)
    assert torch.allclose(zp.sort(0).values, z.sort(0).values)
    assert ((x0 - zp) ** 2).sum(1).mean() < 0.5 * ((x0 - z) ** 2).sum(1).mean()


def test_sde_with_zero_sigma_is_the_ode(g):
    path = core.GaussianPath(GMM, core.SqrtSchedule())
    x0 = torch.randn(100, 2, generator=g)
    a = core.sample_ode(path.marginal_velocity, x0, 50, t1=0.99)
    b = core.sample_sde(path.marginal_velocity, path.marginal_score, x0, 50, 0.0, t1=0.99, generator=g)
    assert torch.allclose(a, b, atol=1e-5)


def test_product_noise_bug_has_right_variance_but_heavy_tails(g):
    z = torch.randn(400000, generator=g) * torch.randn(400000, generator=g)
    assert abs(z.var().item() - 1) < 0.02
    assert abs((z**4).mean().item() - 9) < 0.5  # Gaussian kurtosis is 3


def test_checkerboard_samples_are_inside(g):
    cb = core.Checkerboard()
    assert cb.inside(cb.sample(5000, generator=g)).all()
    box = (torch.rand(100000, 2, generator=g) - 0.5) * 10
    assert abs(cb.inside(box).float().mean().item() - 0.5) < 0.01


def test_training_reduces_true_velocity_error(g):
    torch.manual_seed(0)
    path = core.GaussianPath(GMM, core.SqrtSchedule())
    model = core.MLPField(2, (64, 64))
    x = GMM.sample(4000, generator=g)
    t = torch.rand(4000, 1, generator=g) * 0.99
    xt = path.sample_conditional(x, t, g)
    err = lambda: ((model(xt, t) - path.marginal_velocity(xt, t)) ** 2).sum(1).mean().item()  # noqa: E731
    before = err()
    core.train(model, lambda: core.cfm_loss(model, path, 512, g), 400, lr=3e-3)
    assert err() < 0.3 * before
