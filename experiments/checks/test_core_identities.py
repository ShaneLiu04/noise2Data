"""Closed-form checks for the lecture identities.

These do not require the lab notebooks or a GPU. They lock the numbers quoted
in interview/FORMULAS.md.
"""

from __future__ import annotations

import math

import pytest


def test_euler_constant_velocity_is_exact():
    v = 2.0
    h = 0.5
    x = 0.0
    t = 0.0
    while t < 1.0 - 1e-12:
        x = x + h * v
        t = t + h
    assert x == pytest.approx(v)
    assert t == pytest.approx(1.0)


def test_brownian_scale_is_sqrt_h():
    h = 0.01
    sigma = 2.0
    assert math.sqrt(h) == pytest.approx(0.1)
    assert sigma * math.sqrt(h) == pytest.approx(0.2)
    assert sigma * h == pytest.approx(0.02)


def test_ou_stationary_variance():
    def variance(theta: float, sigma: float) -> float:
        return sigma**2 / (2.0 * theta)

    assert variance(0.25, 1.0) == pytest.approx(2.0)
    assert variance(0.5, 1.0) == pytest.approx(1.0)


def test_linear_path_velocity_matches_closed_form():
    z, eps, t = 2.0, 0.0, 0.5
    alpha, beta = t, 1.0 - t
    alpha_dot, beta_dot = 1.0, -1.0
    x = alpha * z + beta * eps
    general = (alpha_dot - beta_dot * alpha / beta) * z + (beta_dot / beta) * x
    stable = z - eps
    quotient = (z - x) / (1.0 - t)
    assert x == pytest.approx(1.0)
    assert general == pytest.approx(2.0)
    assert stable == pytest.approx(2.0)
    assert quotient == pytest.approx(2.0)


def test_gaussian_conditional_score():
    beta, eps = 0.5, 1.0
    alpha_z = 0.0
    x = alpha_z + beta * eps
    from_residual = -(x - alpha_z) / beta**2
    from_eps = -eps / beta
    assert from_residual == pytest.approx(-2.0)
    assert from_eps == pytest.approx(-2.0)


def test_sde_drift_half_coefficient():
    u_flow = (1.0, 0.0)
    score = (0.0, 4.0)
    sigma = 1.0
    drift = tuple(u + 0.5 * sigma**2 * s for u, s in zip(u_flow, score))
    assert drift == pytest.approx((1.0, 2.0))


def test_cfg_linear_combination():
    u_y, u_null = 3.0, 1.0

    def mix(w: float) -> float:
        return (1.0 - w) * u_null + w * u_y

    assert mix(1.0) == pytest.approx(u_y)
    assert mix(0.0) == pytest.approx(u_null)
    assert mix(2.0) == pytest.approx(5.0)
    assert u_null + 2.0 * (u_y - u_null) == pytest.approx(5.0)


def test_diagonal_gaussian_kl():
    def kl(mu: float, sigma: float) -> float:
        return 0.5 * (mu**2 + sigma**2 - 1.0 - math.log(sigma**2))

    assert kl(0.0, 1.0) == pytest.approx(0.0)
    assert kl(0.0, 2.0) == pytest.approx(0.5 * (4.0 - 1.0 - math.log(4.0)))
    # Minimum over sigma at mu=0 sits at sigma=1.
    assert kl(0.0, 1.0) < kl(0.0, 0.5)
    assert kl(0.0, 1.0) < kl(0.0, 2.0)


def test_pixel_dimension_from_lecture_4():
    assert 3 * 600 * 1000 == 1_800_000
    assert (32 // 4) ** 2 == 64
    assert 32 // 8 == 4


def test_discrete_mixture_rate_and_survival():
    def rate(t: float) -> float:
        alpha = t
        alpha_dot = 1.0
        return alpha_dot / (1.0 - alpha)

    assert rate(0.9) == pytest.approx(10.0)
    assert rate(0.75) == pytest.approx(4.0)
    # ∫_0^t ds/(1-s) = -log(1-t), survival = exp(-hazard) = 1-t.
    for t in (0.2, 0.5, 0.9):
        hazard = -math.log(1.0 - t)
        assert math.exp(-hazard) == pytest.approx(1.0 - t)


def test_alpha_t_squared_rate():
    t = 0.5
    alpha = t**2
    alpha_dot = 2.0 * t
    assert alpha_dot / (1.0 - alpha) == pytest.approx(4.0 / 3.0)
