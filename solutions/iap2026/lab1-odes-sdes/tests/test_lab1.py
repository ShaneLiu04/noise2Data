import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab1 import core  # noqa: E402
from lab1.metrics import mmd_rbf, occupancy_tv  # noqa: E402


@pytest.fixture
def g():
    return torch.Generator().manual_seed(0)


class Const(core.ODE):
    def __init__(self, v):
        self.v = v

    def drift_coefficient(self, xt, t):
        return torch.full_like(xt, self.v)


class Zero(core.SDE):
    def __init__(self, ode):
        self.ode = ode

    def drift_coefficient(self, xt, t):
        return self.ode.drift_coefficient(xt, t)

    def diffusion_coefficient(self, xt, t):
        return torch.zeros_like(xt)


def test_euler_exact_for_constant_velocity():
    x = core.EulerSimulator(Const(2.0)).simulate(torch.zeros(3, 1), torch.linspace(0, 1, 3))
    assert torch.allclose(x, torch.full((3, 1), 2.0))


def test_em_with_zero_diffusion_equals_euler(g):
    ode = core.LinearODE(1.5)
    ts = torch.linspace(0, 1, 50)
    x0 = torch.randn(10, 2, generator=g)
    a = core.EulerSimulator(ode).simulate(x0, ts)
    b = core.EulerMaruyamaSimulator(Zero(ode), g).simulate(x0, ts)
    assert torch.allclose(a, b)


def test_euler_first_order_heun_second_order():
    ode = core.LinearODE(2.0)
    exact = math.exp(-2.0)
    x0 = torch.ones(1, 1, dtype=torch.float64)

    def err(sim, n):
        ts = torch.linspace(0, 1, n + 1, dtype=torch.float64)
        return abs(sim.simulate(x0, ts).item() - exact)

    e, h = core.EulerSimulator(ode), core.HeunSimulator(ode)
    assert err(e, 64) / err(e, 128) == pytest.approx(2.0, rel=0.05)
    assert err(h, 64) / err(h, 128) == pytest.approx(4.0, rel=0.05)


def test_trajectory_shape():
    sim = core.EulerMaruyamaSimulator(core.BrownianMotion(1.0))
    xs = sim.simulate_with_trajectory(torch.zeros(7, 3), torch.linspace(0, 1, 11))
    assert xs.shape == (7, 11, 3)
    assert torch.equal(xs[:, 0], torch.zeros(7, 3))


def test_brownian_variance_is_sigma2_t(g):
    sigma = 2.0
    sim = core.EulerMaruyamaSimulator(core.BrownianMotion(sigma), g)
    x = sim.simulate(torch.zeros(20000, 1), torch.linspace(0, 3.0, 301))
    assert x.mean().item() == pytest.approx(0.0, abs=0.1)
    assert x.var().item() == pytest.approx(sigma**2 * 3.0, rel=0.05)


def test_ou_moments_match_closed_form(g):
    ou = core.OUProcess(theta=0.5, sigma=1.0)
    x0 = torch.full((20000, 1), 4.0)
    x = core.EulerMaruyamaSimulator(ou, g).simulate(x0, torch.linspace(0, 2.0, 2001))
    mean, var = ou.moments(torch.tensor(4.0), 2.0)
    assert x.mean().item() == pytest.approx(mean.item(), abs=0.03)
    assert x.var().item() == pytest.approx(var, rel=0.05)


def test_gaussian_score_autograd_matches_analytic(g):
    gauss = core.Gaussian(torch.tensor([1.0, -2.0]), torch.tensor([[2.0, 0.3], [0.3, 1.0]]))
    x = torch.randn(64, 2, generator=g)
    assert torch.allclose(gauss.score(x), gauss.score_analytic(x), atol=1e-5)


def test_mixture_score_autograd_matches_analytic(g):
    gmm = core.GaussianMixture.random_2D(nmodes=5, std=0.75, scale=15.0, seed=3.0)
    x = torch.randn(128, 2, generator=g) * 6
    assert torch.allclose(gmm.score(x), gmm.score_analytic(x), atol=1e-4, rtol=1e-4)


def test_ou_is_langevin_for_its_stationary_gaussian(g):
    theta, sigma = 0.7, 1.3
    var = sigma**2 / (2 * theta)
    p = core.Gaussian(torch.zeros(1), torch.tensor([[var]]))
    x = torch.randn(50, 1, generator=g) * 3
    langevin = core.LangevinSDE(sigma, p)
    ou = core.OUProcess(theta, sigma)
    assert torch.allclose(p.score(x), -2 * theta / sigma**2 * x, atol=1e-5)
    assert torch.allclose(langevin.drift_coefficient(x, torch.tensor(0.0)), ou.drift_coefficient(x, None), atol=1e-5)


def test_langevin_preserves_target(g):
    gmm = core.GaussianMixture.symmetric_2D(nmodes=5, std=1.0, scale=4.0)
    x0 = gmm.sample(4000, generator=g)
    sim = core.EulerMaruyamaSimulator(core.LangevinSDE(1.0, gmm, analytic_score=True), g)
    x = sim.simulate(x0, torch.linspace(0, 2.0, 401))
    ref = gmm.sample(4000, generator=g)
    assert mmd_rbf(x, ref) < 0.01
    assert occupancy_tv(x, gmm.means, gmm.probs) < 0.05


def test_seeded_mixture_sampling_has_right_weights(g):
    gmm = core.GaussianMixture(torch.tensor([[-5.0, 0], [5.0, 0]]), torch.eye(2).repeat(2, 1, 1) * 0.1, torch.tensor([1.0, 3.0]))
    x = gmm.sample(20000, generator=g)
    assert (x[:, 0] > 0).float().mean().item() == pytest.approx(0.75, abs=0.02)


def test_gbm_exact_solution_has_lognormal_mean(g):
    gbm = core.GeometricBrownianMotion(mu=0.3, sigma=0.5)
    w = torch.randn(200000, generator=g)
    x = gbm.exact(torch.tensor(1.0), w, 1.0)
    assert x.mean().item() == pytest.approx(math.exp(0.3), rel=0.01)


def _gauss_mixture_1mode(s=0.75):
    return core.GaussianMixture(torch.zeros(1, 2), (s**2 * torch.eye(2))[None], torch.ones(1))


def test_mala_removes_ula_bias_at_large_step(g):
    # ULA at h=1.6 inflates the variance of N(0, s^2) by 1/(1-h/(4 s^2)) = 3.46; MALA must not.
    p = _gauss_mixture_1mode()
    x = p.sample(4000, generator=g)
    acc = []
    for _ in range(200):
        x, a = core.mala_step(x, p, 1.6, generator=g)
        acc.append(a.float().mean().item())
    assert abs(x.var(0).mean().item() / 0.5625 - 1) < 0.08
    assert 0.05 < sum(acc) / len(acc) < 0.95


def test_smoothed_mixture_matches_affine_transform(g):
    p = core.GaussianMixture.random_2D(3, 0.5, seed=1.0)
    q = p.smoothed(0.5, 2.0)
    x = 0.5 * p.sample(20000, generator=g) + math.sqrt(2.0) * torch.randn(20000, 2, generator=g)
    y = q.sample(20000, generator=g)
    assert torch.allclose(x.mean(0), y.mean(0), atol=0.05)
    assert torch.allclose(x.var(0), y.var(0), rtol=0.05)


@pytest.mark.parametrize("method", ["sde", "ode_heun"])
def test_reverse_ou_diffusion_recovers_data(g, method):
    p = _gauss_mixture_1mode()
    diff = core.OUDiffusion(p)
    ts = torch.linspace(6.0, 0.0, 401).tolist()
    x = diff.sample(torch.randn(4000, 2, generator=g), ts, method, generator=g)
    assert abs(x.var(0).mean().item() / 0.5625 - 1) < 0.08
