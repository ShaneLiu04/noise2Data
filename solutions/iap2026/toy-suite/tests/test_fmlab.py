from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmlab import data, discrete, metrics, paths, sample  # noqa: E402
from fmlab.models import Field  # noqa: E402

SCHEDULES = [paths.LINEAR, paths.COSINE]


@pytest.fixture
def g():
    return torch.Generator().manual_seed(0)


@pytest.mark.parametrize("s", SCHEDULES, ids=lambda s: s.name)
def test_schedule_endpoints(s):
    zero, one = torch.zeros(1), torch.ones(1)
    assert s.alpha(zero).item() == pytest.approx(0.0, abs=1e-7)
    assert s.beta(zero).item() == pytest.approx(1.0)
    assert s.alpha(one).item() == pytest.approx(1.0)
    assert s.beta(one).item() == pytest.approx(0.0, abs=1e-7)


@pytest.mark.parametrize("s", SCHEDULES, ids=lambda s: s.name)
def test_schedule_derivatives_match_finite_difference(s):
    t = torch.linspace(0.05, 0.95, 19, dtype=torch.float64)
    h = 1e-6
    assert torch.allclose(s.dalpha(t), (s.alpha(t + h) - s.alpha(t - h)) / (2 * h), atol=1e-6)
    assert torch.allclose(s.dbeta(t), (s.beta(t + h) - s.beta(t - h)) / (2 * h), atol=1e-6)


@pytest.mark.parametrize("s", SCHEDULES, ids=lambda s: s.name)
def test_two_forms_of_conditional_velocity_agree(s, g):
    z, eps = torch.randn(64, 2, generator=g), torch.randn(64, 2, generator=g)
    t = torch.rand(64, generator=g) * 0.98 + 0.01
    x = paths.sample_xt(z, eps, t, s)
    assert torch.allclose(
        paths.cond_velocity(z, eps, t, s), paths.cond_velocity_from_x(x, z, t, s), atol=1e-4
    )


def test_linear_velocity_is_z_minus_eps(g):
    z, eps = torch.randn(32, 2, generator=g), torch.randn(32, 2, generator=g)
    t = torch.rand(32, generator=g)
    assert torch.allclose(paths.cond_velocity(z, eps, t, paths.LINEAR), z - eps)


@pytest.mark.parametrize("s", SCHEDULES, ids=lambda s: s.name)
def test_velocity_to_score_recovers_conditional_score(s, g):
    z, eps = torch.randn(64, 3, generator=g), torch.randn(64, 3, generator=g)
    t = torch.rand(64, generator=g) * 0.98 + 0.01
    x = paths.sample_xt(z, eps, t, s)
    u = paths.cond_velocity(z, eps, t, s)
    assert torch.allclose(paths.velocity_to_score(u, x, t, s), paths.cond_score(eps, t, s), atol=1e-3)


def test_score_at_t0_is_standard_normal_score(g):
    x = torch.randn(16, 2, generator=g)
    t = torch.zeros(16)
    u = torch.randn(16, 2, generator=g)
    # At t=0 the path is N(0, I) whatever the velocity, so the score is -x.
    assert torch.allclose(paths.velocity_to_score(u, x, t, paths.LINEAR), -x)


def test_cfg_w1_is_single_conditional_pass(g):
    field = Field(2, hidden=32, depth=1, n_classes=3)
    for p in field.parameters():
        torch.nn.init.normal_(p, std=0.3, generator=g)
    x = torch.randn(8, 2, generator=g)
    t = torch.rand(8, generator=g)
    y = torch.randint(0, 3, (8,), generator=g)
    cond = field(x, t, y)
    null = field(x, t, torch.full_like(y, field.null_label))
    assert torch.allclose(sample.guided(field, y, 1.0)(x, t), cond)
    assert torch.allclose(sample.guided(field, y, 0.0)(x, t), null, atol=1e-6)
    assert torch.allclose(sample.guided(field, y, 3.0)(x, t), null + 3.0 * (cond - null), atol=1e-5)


def test_zero_init_field_outputs_zero(g):
    field = Field(2, hidden=32, depth=2)
    out = field(torch.randn(5, 2, generator=g), torch.rand(5, generator=g))
    assert torch.count_nonzero(out) == 0


def test_euler_first_order_heun_second_order():
    theta = 2.0
    u = lambda x, t: -theta * x  # noqa: E731
    x0 = torch.ones(1, 1, dtype=torch.float64)
    exact = math.exp(-theta)

    def err(method, n):
        return abs(method(u, x0, n).item() - exact)

    euler_ratio = err(sample.euler, 64) / err(sample.euler, 128)
    heun_ratio = err(sample.heun, 64) / err(sample.heun, 128)
    assert euler_ratio == pytest.approx(2.0, rel=0.05)
    assert heun_ratio == pytest.approx(4.0, rel=0.05)


def test_euler_exact_for_constant_velocity():
    u = lambda x, t: torch.full_like(x, 2.0)  # noqa: E731
    out = sample.euler(u, torch.zeros(4, 2), 3)
    assert torch.allclose(out, torch.full((4, 2), 2.0))


def test_em_with_sigma_zero_matches_euler(g):
    u = lambda x, t: -x + t[:, None]  # noqa: E731
    x0 = torch.randn(10, 2, generator=g)
    ode = sample.euler(u, x0, 20)
    sde = sample.euler_maruyama(u, x0, 20, paths.LINEAR, 0.0, torch.Generator().manual_seed(1))
    assert torch.allclose(ode, sde, atol=1e-6)


def test_sliced_w2_zero_for_identical_and_detects_shift(g):
    a = torch.randn(2000, 2, generator=g)
    assert metrics.sliced_w2(a, a.clone(), 64, g) == pytest.approx(0.0, abs=1e-7)
    # A shift by 1 along a random direction moves each projection by |cos|; RMS of cos is 1/sqrt(2).
    shifted = metrics.sliced_w2(a, a + torch.tensor([1.0, 0.0]), 4096, g)
    assert shifted == pytest.approx(1 / math.sqrt(2), rel=0.05)


def test_checkerboard_support(g):
    x = data.checkerboard(5000, g)
    assert x.abs().max() <= 2.0
    cell = (torch.floor(x[:, 0]) + torch.floor(x[:, 1])) % 2
    assert torch.all(cell == 0)


def test_chain_data_is_valid(g):
    x = discrete.sample_chain(1000, 8, 6, g)
    assert discrete.invalid_pair_rate(x, 6) == 0.0
    assert discrete.valid_sequence_rate(x, 6) == 1.0


def test_independent_tokens_are_invalid_two_thirds_of_the_time(g):
    x = torch.randint(0, 6, (200_000, 8), generator=g)
    assert discrete.invalid_pair_rate(x, 6) == pytest.approx(4 / 6, abs=0.005)


def test_reveal_probability_matches_path():
    # Survival in MASK after k steps of size h must equal 1 - t.
    h, survive = 0.125, 1.0
    for i in range(4):
        survive *= 1 - discrete.reveal_probability(i * h, h)
    assert survive == pytest.approx(1 - 4 * h)
    assert discrete.reveal_probability(1 - h, h) == pytest.approx(1.0)
    assert discrete.reveal_probability(0.9, 0.05) == pytest.approx(0.5)


def test_corrupt_keeps_fraction_t(g):
    z = torch.zeros(20_000, 8, dtype=torch.long)
    x = discrete.corrupt(z, torch.full((20_000,), 0.3), 6, g)
    assert (x != 6).float().mean().item() == pytest.approx(0.3, abs=0.01)
