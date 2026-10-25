"""Lab 1: ODE / SDE abstractions, simulators, and the three SDEs of the lab.

API matches assignments/iap2026/starter/lab_one.ipynb: states are (batch, dim),
time t is a scalar tensor, and coefficients return (batch, dim).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
import torch.distributions as D
from torch.func import jacrev, vmap


# --------------------------------------------------------------------------- dynamics


class ODE(ABC):
    @abstractmethod
    def drift_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor: ...


class SDE(ABC):
    @abstractmethod
    def drift_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def diffusion_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor: ...


class Simulator(ABC):
    @abstractmethod
    def step(self, xt: torch.Tensor, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor: ...

    @torch.no_grad()
    def simulate(self, x: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
        for i in range(len(ts) - 1):
            x = self.step(x, ts[i], ts[i + 1] - ts[i])
        return x

    @torch.no_grad()
    def simulate_with_trajectory(self, x: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
        """Returns (batch, len(ts), dim)."""
        xs = [x.clone()]
        for i in range(len(ts) - 1):
            x = self.step(x, ts[i], ts[i + 1] - ts[i])
            xs.append(x.clone())
        return torch.stack(xs, dim=1)


class EulerSimulator(Simulator):
    """X_{t+h} = X_t + h u_t(X_t)."""

    def __init__(self, ode: ODE):
        self.ode = ode

    def step(self, xt, t, h):
        return xt + h * self.ode.drift_coefficient(xt, t)


class HeunSimulator(Simulator):
    """Explicit trapezoid: predictor with Euler, corrector with the average slope."""

    def __init__(self, ode: ODE):
        self.ode = ode

    def step(self, xt, t, h):
        k1 = self.ode.drift_coefficient(xt, t)
        k2 = self.ode.drift_coefficient(xt + h * k1, t + h)
        return xt + 0.5 * h * (k1 + k2)


class EulerMaruyamaSimulator(Simulator):
    """X_{t+h} = X_t + h u_t(X_t) + sqrt(h) sigma_t(X_t) z,  z ~ N(0, I).

    `generator` makes runs reproducible without touching the global RNG.
    """

    def __init__(self, sde: SDE, generator: torch.Generator | None = None):
        self.sde = sde
        self.generator = generator

    def step(self, xt, t, h):
        z = torch.randn(xt.shape, generator=self.generator, dtype=xt.dtype, device=xt.device)
        return xt + h * self.sde.drift_coefficient(xt, t) + torch.sqrt(h) * self.sde.diffusion_coefficient(xt, t) * z


# --------------------------------------------------------------------------- the lab's SDEs


class BrownianMotion(SDE):
    """dX = sigma dW."""

    def __init__(self, sigma: float):
        self.sigma = sigma

    def drift_coefficient(self, xt, t):
        return torch.zeros_like(xt)

    def diffusion_coefficient(self, xt, t):
        return torch.full_like(xt, self.sigma)


class OUProcess(SDE):
    """dX = -theta X dt + sigma dW. Stationary law N(0, sigma^2 / (2 theta))."""

    def __init__(self, theta: float, sigma: float):
        self.theta = theta
        self.sigma = sigma

    def drift_coefficient(self, xt, t):
        return -self.theta * xt

    def diffusion_coefficient(self, xt, t):
        return torch.full_like(xt, self.sigma)

    @property
    def stationary_variance(self) -> float:
        return self.sigma**2 / (2 * self.theta)

    def moments(self, x0: torch.Tensor, t: float) -> tuple[torch.Tensor, float]:
        """Exact mean and variance of X_t given X_0 = x0."""
        decay = math.exp(-self.theta * t)
        return x0 * decay, self.stationary_variance * (1 - decay**2)


class GeometricBrownianMotion(SDE):
    """dX = mu X dt + sigma X dW. Multiplicative noise; exact solution known."""

    def __init__(self, mu: float, sigma: float):
        self.mu = mu
        self.sigma = sigma

    def drift_coefficient(self, xt, t):
        return self.mu * xt

    def diffusion_coefficient(self, xt, t):
        return self.sigma * xt

    def exact(self, x0: torch.Tensor, w_t: torch.Tensor, t: float) -> torch.Tensor:
        return x0 * torch.exp((self.mu - 0.5 * self.sigma**2) * t + self.sigma * w_t)


class LinearODE(ODE):
    """u(x) = -lam x; X_1 = X_0 exp(-lam)."""

    def __init__(self, lam: float):
        self.lam = lam

    def drift_coefficient(self, xt, t):
        return -self.lam * xt


# --------------------------------------------------------------------------- densities


class Density(ABC):
    @abstractmethod
    def log_density(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, dim) -> (batch, 1)."""

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """grad_x log p(x) via autograd, (batch, dim) -> (batch, dim)."""
        x = x.unsqueeze(1)
        s = vmap(jacrev(self.log_density))(x)  # (batch, 1, 1, 1, dim)
        return s.squeeze((1, 2, 3))


class Sampleable(ABC):
    @abstractmethod
    def sample(self, num_samples: int) -> torch.Tensor: ...


class Gaussian(torch.nn.Module, Sampleable, Density):
    def __init__(self, mean: torch.Tensor, cov: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("cov", cov)

    @property
    def distribution(self):
        return D.MultivariateNormal(self.mean, self.cov, validate_args=False)

    def sample(self, num_samples, generator: torch.Generator | None = None):
        if generator is None:
            return self.distribution.sample((num_samples,))
        chol = torch.linalg.cholesky(self.cov)
        z = torch.randn(num_samples, self.mean.shape[0], generator=generator)
        return self.mean + z @ chol.T

    def log_density(self, x):
        return self.distribution.log_prob(x).view(-1, 1)

    def score_analytic(self, x):
        return -(x - self.mean) @ torch.linalg.inv(self.cov).T


class GaussianMixture(torch.nn.Module, Sampleable, Density):
    """Mixture of Gaussians with full covariances; weights need not be normalised."""

    def __init__(self, means: torch.Tensor, covs: torch.Tensor, weights: torch.Tensor):
        super().__init__()
        self.nmodes = means.shape[0]
        self.register_buffer("means", means)
        self.register_buffer("covs", covs)
        self.register_buffer("weights", weights)

    @property
    def dim(self) -> int:
        return self.means.shape[1]

    @property
    def probs(self) -> torch.Tensor:
        return self.weights / self.weights.sum()

    @property
    def distribution(self):
        return D.MixtureSameFamily(
            mixture_distribution=D.Categorical(probs=self.weights, validate_args=False),
            component_distribution=D.MultivariateNormal(self.means, covariance_matrix=self.covs, validate_args=False),
            validate_args=False,
        )

    def log_density(self, x):
        return self.distribution.log_prob(x).view(-1, 1)

    def sample(self, num_samples, generator: torch.Generator | None = None):
        if generator is None:
            return self.distribution.sample(torch.Size((num_samples,)))
        k = torch.multinomial(self.probs, num_samples, replacement=True, generator=generator)
        chol = torch.linalg.cholesky(self.covs)[k]  # (n, d, d)
        z = torch.randn(num_samples, self.dim, 1, generator=generator)
        return self.means[k] + (chol @ z).squeeze(-1)

    def responsibilities(self, x: torch.Tensor) -> torch.Tensor:
        comp = D.MultivariateNormal(self.means, covariance_matrix=self.covs, validate_args=False)
        logp = comp.log_prob(x[:, None, :]) + torch.log(self.probs)[None]
        return torch.softmax(logp, dim=1)

    def score_analytic(self, x):
        """sum_k r_k(x) Sigma_k^{-1} (mu_k - x). Matches autograd, ~10x cheaper."""
        r = self.responsibilities(x)  # (n, K)
        prec = torch.linalg.inv(self.covs)  # (K, d, d)
        diff = self.means[None] - x[:, None]  # (n, K, d)
        per = torch.einsum("kij,nkj->nki", prec, diff)
        return (r[..., None] * per).sum(1)

    def smoothed(self, a: float, v: float) -> "GaussianMixture":
        """Law of a * X + sqrt(v) * Z: means a mu_k, covariances a^2 Sigma_k + v I."""
        eye = torch.eye(self.dim, dtype=self.covs.dtype)
        return GaussianMixture(a * self.means, a**2 * self.covs + v * eye, self.weights)

    @classmethod
    def random_2D(cls, nmodes: int, std: float, scale: float = 10.0, seed: float = 0.0):
        torch.manual_seed(seed)
        means = (torch.rand(nmodes, 2) - 0.5) * scale
        covs = torch.diag_embed(torch.ones(nmodes, 2)) * std**2
        return cls(means, covs, torch.ones(nmodes))

    @classmethod
    def symmetric_2D(cls, nmodes: int, std: float, scale: float = 10.0):
        angles = torch.linspace(0, 2 * math.pi, nmodes + 1)[:nmodes]
        means = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1) * scale
        covs = torch.diag_embed(torch.ones(nmodes, 2) * std**2)
        return cls(means, covs, torch.ones(nmodes) / nmodes)


class LangevinSDE(SDE):
    """Overdamped Langevin: dX = (sigma^2 / 2) grad log p(X) dt + sigma dW. Leaves p invariant."""

    def __init__(self, sigma: float, density: Density, analytic_score: bool = False):
        self.sigma = sigma
        self.density = density
        self.analytic_score = analytic_score

    def drift_coefficient(self, xt, t):
        s = self.density.score_analytic(xt) if self.analytic_score else self.density.score(xt)
        return 0.5 * self.sigma**2 * s

    def diffusion_coefficient(self, xt, t):
        return torch.full_like(xt, self.sigma)


def mala_step(x, density, h, generator=None):
    """One Metropolis-adjusted Langevin step for dX = (1/2) grad log p dt + dW (sigma = 1).

    Returns (new x, per-sample acceptance indicator). Leaves p exactly invariant for any h.
    """
    s = density.score_analytic(x)
    y = x + 0.5 * h * s + math.sqrt(h) * torch.randn(x.shape, generator=generator)
    sy = density.score_analytic(y)
    log_q_xy = -((y - x - 0.5 * h * s) ** 2).sum(1) / (2 * h)
    log_q_yx = -((x - y - 0.5 * h * sy) ** 2).sum(1) / (2 * h)
    log_alpha = density.log_density(y)[:, 0] - density.log_density(x)[:, 0] + log_q_yx - log_q_xy
    accept = torch.rand(len(x), generator=generator).log() < log_alpha
    return torch.where(accept[:, None], y, x), accept


class OUDiffusion:
    """Forward OU dX = -theta X dt + sigma dW started from a GMM; every marginal is a GMM in closed form.

    p_t = law of a_t X_0 + sqrt(D (1 - a_t^2)) Z with a_t = exp(-theta t), D = sigma^2 / (2 theta).
    Sampling runs t: T -> 0 with the exact score, so only discretisation error remains.
    """

    def __init__(self, data: GaussianMixture, theta: float = 1.0, sigma: float = math.sqrt(2.0)):
        self.data, self.theta, self.sigma = data, theta, sigma
        self.D = sigma**2 / (2 * theta)

    def marginal(self, t: float) -> GaussianMixture:
        a = math.exp(-self.theta * t)
        return self.data.smoothed(a, self.D * (1 - a * a))

    def score(self, x, t: float):
        return self.marginal(t).score_analytic(x)

    def reverse_velocity(self, x, t: float, ode: bool):
        """-(forward drift) + c sigma^2 score; c = 1/2 for the probability-flow ODE, 1 for the reverse SDE."""
        c = 0.5 if ode else 1.0
        return self.theta * x + c * self.sigma**2 * self.score(x, t)

    def sample(self, x, ts, method: str = "sde", generator=None):
        """ts decreasing from T to 0. method in {'sde', 'ode_euler', 'ode_heun'}."""
        for t, t_next in zip(ts[:-1], ts[1:]):
            h = t - t_next
            if method == "sde":
                v = self.reverse_velocity(x, t, ode=False)
                x = x + h * v + self.sigma * math.sqrt(h) * torch.randn(x.shape, generator=generator)
            elif method == "ode_euler":
                x = x + h * self.reverse_velocity(x, t, ode=True)
            elif method == "ode_heun":
                k1 = self.reverse_velocity(x, t, ode=True)
                k2 = self.reverse_velocity(x + h * k1, t_next, ode=True)
                x = x + 0.5 * h * (k1 + k2)
            else:
                raise ValueError(method)
        return x
