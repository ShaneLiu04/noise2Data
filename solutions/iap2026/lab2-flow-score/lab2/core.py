"""Lab 2: conditional probability paths, flow matching and score matching.

Conventions follow assignments/iap2026/starter/lab_two.ipynb: t = 0 is noise, t = 1 is data,
states are (batch, dim) and times are (batch, 1).
"""

from __future__ import annotations

import math

import torch
import torch.distributions as D

# --------------------------------------------------------------------------- distributions


class Gaussian:
    def __init__(self, mean: torch.Tensor, cov: torch.Tensor):
        self.mean, self.cov = mean, cov

    @property
    def dim(self) -> int:
        return self.mean.shape[0]

    @classmethod
    def isotropic(cls, dim: int, std: float) -> "Gaussian":
        return cls(torch.zeros(dim), torch.eye(dim) * std**2)

    def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        L = torch.linalg.cholesky(self.cov)
        return self.mean + torch.randn(n, self.dim, generator=generator) @ L.T

    def log_density(self, x):
        return D.MultivariateNormal(self.mean, self.cov).log_prob(x).view(-1, 1)


class GaussianMixture:
    """Isotropic-component mixture: means (K, d), per-component std (K,), weights (K,)."""

    def __init__(self, means: torch.Tensor, stds: torch.Tensor, weights: torch.Tensor):
        self.means, self.stds = means, stds
        self.probs = weights / weights.sum()

    @property
    def dim(self) -> int:
        return self.means.shape[1]

    @classmethod
    def symmetric_2D(cls, nmodes: int, std: float, scale: float = 10.0) -> "GaussianMixture":
        angles = torch.linspace(0, 2 * math.pi, nmodes + 1)[:nmodes]
        means = torch.stack([torch.cos(angles), torch.sin(angles)], 1) * scale
        return cls(means, torch.full((nmodes,), std), torch.ones(nmodes))

    def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        k = torch.multinomial(self.probs, n, replacement=True, generator=generator)
        return self.means[k] + self.stds[k, None] * torch.randn(n, self.dim, generator=generator)

    def _component_logp(self, x, means, var):
        d = x.shape[1]
        sq = ((x[:, None, :] - means[None]) ** 2).sum(-1)
        return -0.5 * sq / var[None] - 0.5 * d * torch.log(2 * math.pi * var[None]) + torch.log(self.probs)[None]

    def log_density(self, x):
        return torch.logsumexp(self._component_logp(x, self.means, self.stds**2), 1, keepdim=True)


# --------------------------------------------------------------------------- 2-D toy data


class Checkerboard:
    def __init__(self, grid_size: int = 4, scale: float = 5.0):
        self.grid_size, self.scale, self.dim = grid_size, scale, 2

    def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        out = torch.zeros(0, 2)
        while len(out) < n:
            x = (torch.rand(2 * n, 2, generator=generator) - 0.5) * 2 * self.scale
            out = torch.cat([out, x[self.inside(x)]])
        return out[:n]

    def inside(self, x: torch.Tensor) -> torch.Tensor:
        """True on the 'black' squares and within the box; the notebook's xor rule."""
        L = 2 * self.scale / self.grid_size
        xm = torch.floor((x[:, 0] + self.scale) / L) % 2 == 0
        ym = torch.floor((x[:, 1] + self.scale) / L) % 2 == 0
        box = (x.abs() <= self.scale).all(1)
        return torch.logical_xor(~xm, ym) & box


class Circles:
    """sklearn.make_circles(factor=0.5) scaled by `scale`, with Gaussian noise."""

    def __init__(self, noise: float = 0.05, scale: float = 5.0):
        self.noise, self.scale, self.dim = noise, scale, 2

    def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        th = torch.rand(n, generator=generator) * 2 * math.pi
        r = torch.where(torch.rand(n, generator=generator) < 0.5, 1.0, 0.5)
        x = torch.stack([r * th.cos(), r * th.sin()], 1)
        return self.scale * (x + self.noise * torch.randn(n, 2, generator=generator))


class FiniteSet:
    """Empirical distribution of a fixed training set: what a model actually sees."""

    def __init__(self, points: torch.Tensor):
        self.points, self.dim = points, points.shape[1]

    def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.points[torch.randint(len(self.points), (n,), generator=generator)]


# --------------------------------------------------------------------------- schedules


class Schedule:
    """alpha_t, beta_t with alpha_0 = beta_1 = 0, alpha_1 = beta_0 = 1, and closed-form derivatives."""

    name = "base"

    def alpha(self, t): ...
    def beta(self, t): ...
    def dalpha(self, t): ...
    def dbeta(self, t): ...


class SqrtSchedule(Schedule):
    """The notebook's path: alpha = t, beta = sqrt(1 - t)."""

    name = "sqrt"

    def alpha(self, t):
        return t

    def beta(self, t):
        return torch.sqrt(1 - t)

    def dalpha(self, t):
        return torch.ones_like(t)

    def dbeta(self, t):
        return -0.5 / torch.sqrt(1 - t).clamp_min(1e-4)


class LinearSchedule(Schedule):
    """CondOT / rectified flow: alpha = t, beta = 1 - t. Same as the linear path with a Gaussian source."""

    name = "linear"

    def alpha(self, t):
        return t

    def beta(self, t):
        return 1 - t

    def dalpha(self, t):
        return torch.ones_like(t)

    def dbeta(self, t):
        return -torch.ones_like(t)


class CosineSchedule(Schedule):
    name = "cosine"

    def alpha(self, t):
        return torch.sin(0.5 * math.pi * t)

    def beta(self, t):
        return torch.cos(0.5 * math.pi * t)

    def dalpha(self, t):
        return 0.5 * math.pi * torch.cos(0.5 * math.pi * t)

    def dbeta(self, t):
        return -0.5 * math.pi * torch.sin(0.5 * math.pi * t)


SCHEDULES = {s.name: s for s in (SqrtSchedule(), LinearSchedule(), CosineSchedule())}


# --------------------------------------------------------------------------- paths


class GaussianPath:
    """p_t(x|z) = N(alpha_t z, beta_t^2 I), source N(0, I)."""

    def __init__(self, data, schedule: Schedule):
        self.data, self.s = data, schedule
        self.source = Gaussian.isotropic(data.dim, 1.0)

    def sample_conditional(self, z, t, generator=None):
        return self.s.alpha(t) * z + self.s.beta(t) * torch.randn(z.shape, generator=generator)

    def conditional_velocity(self, x, z, t):
        a, b, da, db = self.s.alpha(t), self.s.beta(t), self.s.dalpha(t), self.s.dbeta(t)
        return (da - db / b * a) * z + db / b * x

    def conditional_score(self, x, z, t):
        return (self.s.alpha(t) * z - x) / self.s.beta(t) ** 2

    # ---- closed forms when the data is an isotropic GMM: p_t is again a GMM
    def _posterior(self, x, t):
        """Responsibilities r_k(x) and E[z | x, k] under p_t; t is (n, 1)."""
        g = self.data
        a, b = self.s.alpha(t), self.s.beta(t)  # (n, 1)
        var = a**2 * g.stds[None] ** 2 + b**2  # (n, K)
        sq = ((x[:, None, :] - a[:, :, None] * g.means[None]) ** 2).sum(-1)
        logp = -0.5 * sq / var - 0.5 * g.dim * torch.log(2 * math.pi * var) + torch.log(g.probs)[None]
        r = torch.softmax(logp, 1)
        gain = (a * g.stds[None] ** 2 / var)[..., None]  # (n, K, 1)
        ez = g.means[None] + gain * (x[:, None, :] - a[:, :, None] * g.means[None])
        return r, ez, var

    def marginal_score(self, x, t):
        a = self.s.alpha(t)
        r, _, var = self._posterior(x, t)
        mu = a[:, :, None] * self.data.means[None]
        return (r[..., None] * (mu - x[:, None, :]) / var[..., None]).sum(1)

    def marginal_velocity(self, x, t):
        """u_t(x) = E[u_t(x|z) | x]; affine in z, so plug in the posterior mean."""
        r, ez, _ = self._posterior(x, t)
        return self.conditional_velocity(x, (r[..., None] * ez).sum(1), t)

    def score_from_velocity(self, u, x, t):
        """Invert u = a_t x + b_t score with a_t = da/a, b_t = b^2 da/a - db b (well defined for t < 1)."""
        a, b, da, db = self.s.alpha(t), self.s.beta(t), self.s.dalpha(t), self.s.dbeta(t)
        return (a * u - da * x) / (b**2 * da - a * db * b)


class LinearPath:
    """X_t = (1 - t) X_0 + t z for an arbitrary source; u_t(x|z) = (z - x) / (1 - t)."""

    def __init__(self, source, data):
        self.source, self.data = source, data

    def sample_conditional(self, z, t, generator=None, x0=None):
        if x0 is None:
            x0 = self.source.sample(len(z), generator=generator)
        return (1 - t) * x0 + t * z

    def conditional_velocity(self, x, z, t):
        return (z - x) / (1 - t)


# --------------------------------------------------------------------------- networks


def build_mlp(dims, activation=torch.nn.SiLU):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(torch.nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(activation())
    return torch.nn.Sequential(*layers)


class MLPField(torch.nn.Module):
    """u_t^theta(x) or s_t^theta(x): concat [x, t] -> MLP -> R^d (the starter's MLPVectorField / MLPScore)."""

    def __init__(self, dim: int, hiddens=(64, 64, 64, 64)):
        super().__init__()
        self.net = build_mlp([dim + 1, *hiddens, dim])

    def forward(self, x, t):
        return self.net(torch.cat([x, t], -1))


# --------------------------------------------------------------------------- losses


def sample_time(batch_size, generator=None, t_max=1.0, t_dist=None):
    """Training times in [0, t_max). `t_dist=("logit_normal", m, s)` draws sigmoid(m + s n) as in SD3.

    t = 0 is noise here, so m < 0 puts more mass near the noise end and m > 0 near the data end.
    """
    if t_dist is None or t_dist[0] == "uniform":
        return torch.rand(batch_size, 1, generator=generator) * t_max
    if t_dist[0] == "logit_normal":
        _, m, s = t_dist
        return torch.sigmoid(m + s * torch.randn(batch_size, 1, generator=generator)) * t_max
    raise ValueError(f"unknown t_dist {t_dist!r}")


def cfm_loss(model, path, batch_size, generator=None, t_max=1.0, coupling=None, t_dist=None):
    """Monte-Carlo conditional flow matching loss. `coupling(x0, z)` may re-pair a minibatch (e.g. OT)."""
    z = path.data.sample(batch_size, generator=generator)
    t = sample_time(batch_size, generator, t_max, t_dist)
    if isinstance(path, LinearPath):
        x0 = path.source.sample(batch_size, generator=generator)
        if coupling is not None:
            x0, z = coupling(x0, z)
        x = (1 - t) * x0 + t * z
        target = z - x0  # == (z - x) / (1 - t), without the 1 / (1 - t) blow-up
    else:
        x = path.sample_conditional(z, t, generator)
        target = path.conditional_velocity(x, z, t)
    return ((model(x, t) - target) ** 2).sum(-1).mean()


def csm_loss(model, path, batch_size, generator=None, weighting="none", t_max=1.0):
    """Conditional score matching; weighting='beta2' multiplies by beta_t^2 (equivalent to epsilon-prediction)."""
    z = path.data.sample(batch_size, generator=generator)
    t = torch.rand(batch_size, 1, generator=generator) * t_max
    x = path.sample_conditional(z, t, generator)
    err = ((model(x, t) - path.conditional_score(x, z, t)) ** 2).sum(-1, keepdim=True)
    if weighting == "beta2":
        err = err * path.s.beta(t) ** 2
    return err.mean()


def minibatch_ot(x0, z):
    """Exact OT pairing within the minibatch under squared Euclidean cost (Tong et al. 2024)."""
    from scipy.optimize import linear_sum_assignment

    cost = torch.cdist(x0, z) ** 2
    _, col = linear_sum_assignment(cost.numpy())
    return x0, z[torch.as_tensor(col)]


def train(model, loss_fn, steps, lr=1e-3, log_every=0, callback=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for i in range(steps):
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if callback is not None and log_every and (i + 1) % log_every == 0:
            callback(i + 1, model)
    model.eval()
    return losses


# --------------------------------------------------------------------------- samplers


@torch.no_grad()
def sample_ode(field, x, n_steps, t0=0.0, t1=1.0, method="euler", return_traj=False):
    ts = torch.linspace(t0, t1, n_steps + 1)
    traj = [x]
    for i in range(n_steps):
        t, h = ts[i], ts[i + 1] - ts[i]
        tt = torch.full((len(x), 1), t.item())
        v = field(x, tt)
        if method == "heun" and i < n_steps - 1:
            x2 = x + h * v
            v = 0.5 * (v + field(x2, torch.full((len(x), 1), ts[i + 1].item())))
        x = x + h * v
        if return_traj:
            traj.append(x)
    return torch.stack(traj, 1) if return_traj else x


@torch.no_grad()
def sample_sde(velocity, score, x, n_steps, sigma, beta=None, t1=1.0, generator=None, noise="gaussian"):
    """dX = [u + (sigma_t^2 / 2) s] dt + sigma_t dW on t in [0, t1].

    sigma_t = sigma (constant) or sigma * beta(t) when `beta` is given. noise='product' reproduces the
    starter bug where diffusion_coefficient already contains a randn, so the increment is sigma z1 z2 sqrt(h).
    """
    ts = torch.linspace(0.0, t1, n_steps + 1)
    for i in range(n_steps):
        t, h = ts[i].item(), (ts[i + 1] - ts[i]).item()
        tt = torch.full((len(x), 1), t)
        sig = sigma * (beta(tt) if beta is not None else torch.ones_like(tt))
        drift = velocity(x, tt) + 0.5 * sig**2 * score(x, tt)
        z = torch.randn(x.shape, generator=generator)
        if noise == "product":
            z = z * torch.randn(x.shape, generator=generator)
        x = x + h * drift + sig * math.sqrt(h) * z
    return x
