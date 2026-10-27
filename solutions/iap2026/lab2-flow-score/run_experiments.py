"""Lab 2 extended experiments. One JSON per job in artifacts/raw/<family>/.

    python run_experiments.py [--workers 8] [--only fm_sm,paths,coupling,memo,reflow,width,blend]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "artifacts" / "raw"
SEEDS = (0, 1, 2)


def _setup(seed):
    import sys

    import torch

    sys.path.insert(0, str(ROOT))
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    return torch


def _gmm():
    from lab2 import core

    return core.GaussianMixture.symmetric_2D(nmodes=5, std=1.0, scale=10.0)


# --------------------------------------------------------------------------- 1. flow vs score on the notebook's GMM


def run_fm_sm(job):
    """Loss = floor + true error; per-t score errors of three estimators; SDE sampling sweep."""
    torch = _setup(job["seed"])
    from lab2 import core
    from lab2.metrics import mmd_rbf, occupancy_tv

    gmm = _gmm()
    path = core.GaussianPath(gmm, core.SqrtSchedule())
    g = torch.Generator().manual_seed(job["seed"])
    ge = torch.Generator().manual_seed(1000 + job["seed"])
    steps, bs = job["steps"], 1000

    # fixed evaluation set, t in [0, 0.99]
    n_eval = 20000
    z = gmm.sample(n_eval, generator=ge)
    t = torch.rand(n_eval, 1, generator=ge) * 0.99
    x = path.sample_conditional(z, t, ge)
    u_c, u_true = path.conditional_velocity(x, z, t), path.marginal_velocity(x, t)
    s_c, s_true = path.conditional_score(x, z, t), path.marginal_score(x, t)
    floor = {"flow": ((u_c - u_true) ** 2).sum(1).mean().item(), "score": ((s_c - s_true) ** 2).sum(1).mean().item()}

    curves = {}

    def tracker(name, target_c, target_true):
        rows = []

        def cb(step, model):
            with torch.no_grad():
                pred = model(x, t)
                rows.append({"step": step, "loss": ((pred - target_c) ** 2).sum(1).mean().item(),
                             "err": ((pred - target_true) ** 2).sum(1).mean().item()})
            model.train()

        curves[name] = rows
        return cb

    models = {}
    specs = (("flow", lambda m: core.cfm_loss(m, path, bs, g), u_c, u_true),
             ("score", lambda m: core.csm_loss(m, path, bs, g), s_c, s_true),
             ("score_beta2", lambda m: core.csm_loss(m, path, bs, g, weighting="beta2"), s_c, s_true))
    train_loss = {}
    for name, lf, tc, tt in specs:
        m = core.MLPField(2)
        train_loss[name] = core.train(m, lambda m=m, lf=lf: lf(m), steps, log_every=max(steps // 30, 1),
                                      callback=tracker(name, tc, tt))[:: max(steps // 300, 1)]
        models[name] = m
    flow = models["flow"]
    from_flow = lambda xx, tt: path.score_from_velocity(flow(xx, tt), xx, tt)  # noqa: E731

    # per-t relative errors
    per_t = []
    with torch.no_grad():
        for tv in [0.01, 0.05] + [k / 10 for k in range(1, 10)] + [0.95, 0.99]:
            zz = gmm.sample(4000, generator=ge)
            tt = torch.full((4000, 1), tv)
            xx = path.sample_conditional(zz, tt, ge)
            st, ut = path.marginal_score(xx, tt), path.marginal_velocity(xx, tt)
            rel = lambda est, ref: ((est - ref).norm(dim=1).mean() / ref.norm(dim=1).mean()).item()  # noqa: E731
            per_t.append({"t": tv, "flow": rel(flow(xx, tt), ut), "score": rel(models["score"](xx, tt), st),
                          "score_beta2": rel(models["score_beta2"](xx, tt), st), "from_flow": rel(from_flow(xx, tt), st)})

    # SDE sampling sweep
    ref = gmm.sample(2000, generator=ge)
    fields = {"learned": (flow, models["score"]), "exact": (path.marginal_velocity, path.marginal_score)}
    sde = []

    def evaluate(xs):
        ok = torch.isfinite(xs).all(1)
        frac = ok.float().mean().item()
        xs = xs[ok]
        if len(xs) < 100:
            return {"finite": frac, "mmd": None, "tv": None}
        return {"finite": frac, "mmd": mmd_rbf(xs, ref), "tv": occupancy_tv(xs, gmm.means, gmm.probs)}

    with torch.no_grad():
        for fname, (vel, sc) in fields.items():
            for n_steps in (100, 300, 1000):
                for sigma in (0.0, 0.5, 1.0, 2.0, 3.0):
                    for sched in ("const", "beta"):
                        if sigma == 0 and sched == "beta":
                            continue
                        x0 = torch.randn(2000, 2, generator=g)
                        xs = core.sample_sde(vel, sc, x0, n_steps, sigma, beta=path.s.beta if sched == "beta" else None, generator=g)
                        sde.append({"field": fname, "steps": n_steps, "sigma": sigma, "sched": sched, "noise": "gaussian", **evaluate(xs)})
            for sigma in (1.0, 2.0, 3.0):
                x0 = torch.randn(2000, 2, generator=g)
                xs = core.sample_sde(vel, sc, x0, 300, sigma, generator=g, noise="product")
                sde.append({"field": fname, "steps": 300, "sigma": sigma, "sched": "const", "noise": "product", **evaluate(xs)})
        for sname, sc in (("score_beta2", models["score_beta2"]), ("from_flow", from_flow)):
            for sigma in (1.0, 2.0):
                x0 = torch.randn(2000, 2, generator=g)
                xs = core.sample_sde(flow, sc, x0, 300, sigma, generator=g)
                sde.append({"field": f"learned_{sname}", "steps": 300, "sigma": sigma, "sched": "const", "noise": "gaussian", **evaluate(xs)})
        samples = {}
        if job["seed"] == 0:
            for key, sigma, noise in (("ode", 0.0, "gaussian"), ("sde2", 2.0, "gaussian"), ("sde2_bug", 2.0, "product")):
                x0 = torch.randn(1500, 2, generator=torch.Generator().manual_seed(7))
                samples[key] = core.sample_sde(flow, models["score"], x0, 300, sigma, generator=torch.Generator().manual_seed(8), noise=noise).tolist()

    return {"floor": floor, "curves": curves, "train_loss": train_loss, "per_t": per_t, "sde": sde, "samples": samples}


# --------------------------------------------------------------------------- 2. schedules on the checkerboard


def _quality(xs, data, ref, metrics):
    ok = torch_finite(xs)
    xs = xs[ok]
    return {"sw2": metrics.sliced_w2(xs, ref), "mmd": metrics.mmd_rbf(xs[:2000], ref[:2000]),
            "precision": data.inside(xs).float().mean().item()}


def torch_finite(xs):
    import torch

    return torch.isfinite(xs).all(1)


def _eval_flow(model, source, data, g, n=4000, steps_list=(1, 2, 4, 8, 16, 32, 128)):
    import torch

    from lab2 import core, metrics

    ref = data.sample(n, generator=torch.Generator().manual_seed(4242))
    x0 = source.sample(n, generator=g)
    rows = []
    for k in steps_list:
        xs = core.sample_ode(model, x0, k)
        rows.append({"steps": k, **_quality(xs, data, ref, metrics)})
    traj = core.sample_ode(model, x0, 128, return_traj=True)
    seg = (traj[:, 1:] - traj[:, :-1]).norm(dim=-1).sum(1)
    disp = (traj[:, -1] - traj[:, 0]).norm(dim=-1)
    straight = (seg / disp.clamp_min(1e-6)).median().item()
    cost = ((traj[:, -1] - traj[:, 0]) ** 2).sum(1).mean().item()
    return rows, straight, cost, traj


def run_paths(job):
    torch = _setup(job["seed"])
    from lab2 import core

    data = core.Checkerboard()
    path = core.GaussianPath(data, core.SCHEDULES[job["schedule"]])
    g = torch.Generator().manual_seed(job["seed"])
    model = core.MLPField(2)
    losses = core.train(model, lambda: core.cfm_loss(model, path, 2000, g), job["steps"])
    with torch.no_grad():
        rows, straight, cost, traj = _eval_flow(model, path.source, data, g)
        # spread of the regression target: why the sqrt path is harder to fit near t = 1
        tg = []
        for tv in (0.1, 0.5, 0.9, 0.99):
            z = data.sample(4000, generator=g)
            tt = torch.full((4000, 1), tv)
            xx = path.sample_conditional(z, tt, g)
            tg.append({"t": tv, "target_rms": path.conditional_velocity(xx, z, tt).norm(dim=1).pow(2).mean().sqrt().item()})
        samples = {}
        if job["seed"] == 0:
            x0 = path.source.sample(1500, generator=torch.Generator().manual_seed(5))
            for k in (2, 8, 128):
                samples[str(k)] = core.sample_ode(model, x0, k).tolist()
    return {"rows": rows, "straightness": straight, "cost": cost, "target": tg,
            "final_loss": sum(losses[-200:]) / 200, "samples": samples,
            "traj": traj[:40, ::4].tolist() if job["seed"] == 0 else None}


# --------------------------------------------------------------------------- 3. coupling: independent vs minibatch OT


def run_coupling(job):
    torch = _setup(job["seed"])
    from lab2 import core

    data = core.Checkerboard()
    source = core.Gaussian.isotropic(2, 1.0) if job["source"] == "gauss" else core.Circles()
    path = core.LinearPath(source, data)
    g = torch.Generator().manual_seed(job["seed"])
    model = core.MLPField(2, (100, 100, 100, 100))
    coupling = core.minibatch_ot if job["coupling"] == "ot" else None
    t0 = time.perf_counter()
    losses = core.train(model, lambda: core.cfm_loss(model, path, 512, g, coupling=coupling), job["steps"])
    train_s = time.perf_counter() - t0
    with torch.no_grad():
        rows, straight, cost, traj = _eval_flow(model, source, data, g)
    return {"rows": rows, "straightness": straight, "cost": cost, "train_seconds": train_s,
            "final_loss": sum(losses[-200:]) / 200, "loss_curve": losses[::50],
            "traj": traj[:60, ::4].tolist() if job["seed"] == 0 else None}


# --------------------------------------------------------------------------- 4. memorisation with a finite training set


def run_memo(job):
    torch = _setup(job["seed"])
    from lab2 import core, metrics

    data = core.Checkerboard()
    g = torch.Generator().manual_seed(job["seed"])
    N = job["n_train"]
    train_pts = data.sample(N if N else 2048, generator=torch.Generator().manual_seed(77 + job["seed"]))
    train_data = core.FiniteSet(train_pts) if N else data
    path = core.GaussianPath(train_data, core.LinearSchedule())
    ref = data.sample(4000, generator=torch.Generator().manual_seed(4242))
    delta = 0.1

    def memo_frac(xs):
        return (torch.cdist(xs, train_pts).min(1).values < delta).float().mean().item()

    hist = []

    def cb(step, model):
        with torch.no_grad():
            xs = core.sample_ode(model, torch.randn(1000, 2, generator=torch.Generator().manual_seed(9)), 64)
            hist.append({"step": step, "memo": memo_frac(xs), "sw2": metrics.sliced_w2(xs, ref[:1000])})
        model.train()

    model = core.MLPField(2, (128, 128, 128, 128))
    core.train(model, lambda: core.cfm_loss(model, path, 1000, g), job["steps"], log_every=job["steps"] // 10, callback=cb)
    out = {"n_train": N, "hist": hist}
    with torch.no_grad():
        x0 = torch.randn(3000, 2, generator=g)
        xs = core.sample_ode(model, x0, 128)
        out["net"] = {"memo": memo_frac(xs), "sw2": metrics.sliced_w2(xs, ref[:3000]), "precision": data.inside(xs).float().mean().item(),
                      "mmd": metrics.mmd_rbf(xs[:2000], ref[:2000])}
        fresh = data.sample(3000, generator=g)
        out["baseline_memo"] = memo_frac(fresh)
        if N:
            emp = core.GaussianPath(core.GaussianMixture(train_pts, torch.zeros(N), torch.ones(N)), core.LinearSchedule())
            xe = core.sample_ode(emp.marginal_velocity, x0, 128, t1=1 - 1e-3)
            out["exact_empirical"] = {"memo": memo_frac(xe), "sw2": metrics.sliced_w2(xe, ref[:3000]),
                                      "precision": data.inside(xe).float().mean().item()}
        if job["seed"] == 0:
            out["samples"] = xs[:1500].tolist()
            out["train_pts"] = train_pts[:1024].tolist()
            if N:
                out["samples_exact"] = xe[:1500].tolist()
    return out


# --------------------------------------------------------------------------- 5. one reflow step vs the independent coupling


def run_reflow(job):
    """Train on independent pairs, then retrain on (x0, ODE(x0)) (Liu et al., rectified flow)."""
    torch = _setup(job["seed"])
    from lab2 import core

    data = core.Checkerboard()
    source = core.Gaussian.isotropic(2, 1.0) if job["source"] == "gauss" else core.Circles()
    path = core.LinearPath(source, data)
    g = torch.Generator().manual_seed(job["seed"])
    hidden = (100, 100, 100, 100)
    model = core.MLPField(2, hidden)
    losses = core.train(model, lambda: core.cfm_loss(model, path, 512, g), job["steps"])
    loss1 = sum(losses[-200:]) / 200
    with torch.no_grad():
        rows1, straight1, cost1, traj1 = _eval_flow(model, source, data, g)
        x0 = source.sample(8192, generator=g)
        x1 = core.sample_ode(model, x0, 128)
    model2 = core.MLPField(2, hidden)

    def reflow_loss():
        idx = torch.randint(0, len(x0), (512,), generator=g)
        a, b = x0[idx], x1[idx]
        t = torch.rand(512, 1, generator=g)
        return ((model2((1 - t) * a + t * b, t) - (b - a)) ** 2).sum(1).mean()

    losses2 = core.train(model2, reflow_loss, job["steps"])
    with torch.no_grad():
        rows2, straight2, cost2, traj2 = _eval_flow(model2, source, data, g)
    keep = job["seed"] == 0
    return {"round1": {"rows": rows1, "straightness": straight1, "cost": cost1, "final_loss": loss1,
                       "traj": traj1[:40, ::4].tolist() if keep else None},
            "reflow": {"rows": rows2, "straightness": straight2, "cost": cost2,
                       "final_loss": sum(losses2[-200:]) / 200,
                       "traj": traj2[:40, ::4].tolist() if keep else None}}


# --------------------------------------------------------------------------- 6. memorisation vs width, N fixed


def run_width(job):
    """Same protocol as run_memo, sweeping MLP width (N=64 unless the job sets n_train). Capacity is the regulariser."""
    torch = _setup(job["seed"])
    from lab2 import core, metrics

    data = core.Checkerboard()
    g = torch.Generator().manual_seed(job["seed"])
    N, w = job.get("n_train", 64), job["width"]
    depth = job.get("depth", 4)
    train_pts = data.sample(N, generator=torch.Generator().manual_seed(77 + job["seed"]))
    path = core.GaussianPath(core.FiniteSet(train_pts), core.LinearSchedule())
    ref = data.sample(3000, generator=torch.Generator().manual_seed(4242))
    delta = 0.1

    def memo_frac(xs):
        return (torch.cdist(xs, train_pts).min(1).values < delta).float().mean().item()

    model = core.MLPField(2, (w,) * depth)
    n_params = sum(p.numel() for p in model.parameters())
    losses = core.train(model, lambda: core.cfm_loss(model, path, 1000, g), job["steps"])
    with torch.no_grad():
        xs = core.sample_ode(model, torch.randn(3000, 2, generator=g), 128)
        fresh = data.sample(3000, generator=g)
    out = {"width": w, "depth": depth, "n_params": n_params, "n_train": N,
           "final_loss": sum(losses[-200:]) / 200,
           "net": {"memo": memo_frac(xs), "sw2": metrics.sliced_w2(xs, ref),
                   "precision": data.inside(xs).float().mean().item()},
           "baseline_memo": memo_frac(fresh)}
    if job["seed"] == 0:
        out["samples"] = xs[:800].tolist()
        out["train_pts"] = train_pts.tolist()
    return out


# --------------------------------------------------------------------------- 7. which score to trust, as a function of t


def run_blend(job):
    """Train a velocity and a beta^2-weighted score, then gate the SDE's score at a threshold tau."""
    torch = _setup(job["seed"])
    from lab2 import core
    from lab2.metrics import mmd_rbf

    gmm = _gmm()
    path = core.GaussianPath(gmm, core.SqrtSchedule())
    g = torch.Generator().manual_seed(job["seed"])
    flow, score = core.MLPField(2), core.MLPField(2)
    core.train(flow, lambda: core.cfm_loss(flow, path, 1000, g), job["steps"])
    core.train(score, lambda: core.csm_loss(score, path, 1000, g, weighting="beta2"), job["steps"])

    def blended(tau):
        def fn(x, t):
            s_flow = path.score_from_velocity(flow(x, t), x, t)
            s_net = score(x, t)
            use_net = (t >= tau).float()
            return use_net * s_net + (1 - use_net) * s_flow
        return fn

    ge = torch.Generator().manual_seed(2000 + job["seed"])
    ref = gmm.sample(2000, generator=ge)
    taus = (0.0, 0.25, 0.5, 0.75, 1.01)
    rows = []
    with torch.no_grad():
        for tau in taus:
            for sched, beta in (("const", None), ("beta", path.s.beta)):
                xs = core.sample_sde(flow, blended(tau), torch.randn(2000, 2, generator=g), 300, 2.0, beta=beta, generator=g)
                rows.append({"tau": tau, "sched": sched, "mmd": mmd_rbf(xs, ref)})
        per_t = []
        for tv in (0.05, 0.2, 0.5, 0.8, 0.95):
            zz = gmm.sample(4000, generator=ge)
            tt = torch.full((4000, 1), tv)
            xx = path.sample_conditional(zz, tt, ge)
            st = path.marginal_score(xx, tt)
            rel = lambda est: ((est - st).norm(dim=1).mean() / st.norm(dim=1).mean()).item()  # noqa: E731
            per_t.append({"t": tv, "from_flow": rel(path.score_from_velocity(flow(xx, tt), xx, tt)),
                          "score_beta2": rel(score(xx, tt))})
    return {"rows": rows, "per_t": per_t}


T_DISTS = {"uniform": ("uniform",), "ln0": ("logit_normal", 0.0, 1.0),
           "lnnoise": ("logit_normal", -1.0, 1.0), "lndata": ("logit_normal", 1.0, 1.0)}


def run_tdist(job):
    """Rectified flow (Gaussian -> checkerboard); only the training-time distribution changes."""
    torch = _setup(job["seed"])
    from lab2 import core

    data = core.Checkerboard()
    source = core.Gaussian.isotropic(2, 1.0)
    path = core.LinearPath(source, data)
    g = torch.Generator().manual_seed(job["seed"])
    model = core.MLPField(2, (100, 100, 100, 100))
    t_dist = T_DISTS[job["tdist"]]
    losses = core.train(model, lambda: core.cfm_loss(model, path, 512, g, t_dist=t_dist), job["steps"])
    with torch.no_grad():
        rows, straight, cost, _ = _eval_flow(model, source, data, g)
        # per-t error against the conditional target on a fixed set: where the model is worst
        ge = torch.Generator().manual_seed(777)
        per_t = []
        for tv in (0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98):
            z = data.sample(4000, generator=ge)
            x0 = source.sample(4000, generator=ge)
            tt = torch.full((4000, 1), tv)
            x = (1 - tt) * x0 + tt * z
            per_t.append({"t": tv, "loss": ((model(x, tt) - (z - x0)) ** 2).sum(-1).mean().item()})
    return {"rows": rows, "straightness": straight, "cost": cost, "per_t": per_t,
            "final_loss": sum(losses[-200:]) / 200}


def time_grid(kind, k):
    """k+1 increasing times from 0 (noise) to 1 (data)."""
    import torch

    q = torch.linspace(0, 1, k + 1)
    if kind == "uniform":
        return q
    if kind == "lnq":  # quantiles of logit-normal(0, 1): dense in the middle
        from statistics import NormalDist

        inner = torch.tensor([NormalDist().inv_cdf(v) for v in q[1:-1].tolist()])
        return torch.cat([q[:1], torch.sigmoid(inner), q[-1:]])
    s = {"noise3": 3.0, "data3": 1 / 3}[kind]  # SD3 shift written on u = 1 - t (u = 1 is noise)
    u = 1 - q
    return 1 - s * u / (1 + (s - 1) * u)


GRIDS = ("uniform", "lnq", "noise3", "data3")


def _euler_grid(model, x, ts):
    import torch

    for i in range(len(ts) - 1):
        x = x + (ts[i + 1] - ts[i]) * model(x, torch.full((len(x), 1), ts[i].item()))
    return x


def run_tgrid(job):
    """Train with a time distribution, then sample on four time grids."""
    torch = _setup(job["seed"])
    from lab2 import core, metrics

    data = core.Checkerboard()
    source = core.Gaussian.isotropic(2, 1.0)
    path = core.LinearPath(source, data)
    g = torch.Generator().manual_seed(job["seed"])
    model = core.MLPField(2, (100, 100, 100, 100))
    core.train(model, lambda: core.cfm_loss(model, path, 512, g, t_dist=T_DISTS[job["tdist"]]), job["steps"])
    ref = data.sample(4000, generator=torch.Generator().manual_seed(4242))
    x0 = source.sample(4000, generator=g)
    rows = []
    with torch.no_grad():
        for grid in GRIDS:
            for k in (2, 4, 8, 16, 32):
                xs = _euler_grid(model, x0, time_grid(grid, k))
                rows.append({"grid": grid, "steps": k, **_quality(xs, data, ref, metrics)})
    return {"rows": rows}


RUNNERS = {"fm_sm": run_fm_sm, "paths": run_paths, "coupling": run_coupling, "memo": run_memo,
           "reflow": run_reflow, "width": run_width, "blend": run_blend, "nwidth": run_width,
           "depth": run_width, "nsteps": run_width, "tdist": run_tdist, "tgrid": run_tgrid}


def jobs():
    out = [{"family": "fm_sm", "seed": s, "steps": 6000, "name": f"fm_sm_seed{s}"} for s in SEEDS]
    for sch in ("sqrt", "linear", "cosine"):
        out += [{"family": "paths", "schedule": sch, "seed": s, "steps": 8000, "name": f"paths_{sch}_seed{s}"} for s in SEEDS]
    for src in ("gauss", "circles"):
        for cp in ("indep", "ot"):
            out += [{"family": "coupling", "source": src, "coupling": cp, "seed": s, "steps": 8000,
                     "name": f"coupling_{src}_{cp}_seed{s}"} for s in SEEDS]
    for n in (16, 64, 256, 1024, 0):
        out += [{"family": "memo", "n_train": n, "seed": s, "steps": 10000, "name": f"memo_N{n}_seed{s}"} for s in SEEDS]
    for src in ("gauss", "circles"):
        out += [{"family": "reflow", "source": src, "seed": s, "steps": 6000,
                 "name": f"reflow_{src}_seed{s}"} for s in SEEDS]
    for w in (16, 32, 64, 128, 256):
        out += [{"family": "width", "width": w, "seed": s, "steps": 8000,
                 "name": f"width_w{w}_seed{s}"} for s in SEEDS]
    out += [{"family": "blend", "seed": s, "steps": 4000, "name": f"blend_seed{s}"} for s in SEEDS]
    # N x width grid: does memorisation depend on capacity relative to the training-set size?
    for n in (16, 64, 256, 1024):
        for w in (16, 64, 256):
            out += [{"family": "nwidth", "n_train": n, "width": w, "seed": s, "steps": 8000,
                     "name": f"nwidth_N{n}_w{w}_seed{s}"} for s in SEEDS]
    # Depth and step count as alternative capacity measures (width fixed at 64, 4 layers for the step sweep).
    for n in (16, 64, 256, 1024):
        for depth in (1, 2, 4, 8):
            out += [{"family": "depth", "n_train": n, "width": 64, "depth": depth, "seed": s, "steps": 8000,
                     "name": f"depth_N{n}_d{depth}_seed{s}"} for s in SEEDS]
    for n in (16, 64, 256):
        for steps in (500, 2000, 8000, 16000):
            out += [{"family": "nsteps", "n_train": n, "width": 64, "depth": 4, "seed": s, "steps": steps,
                     "name": f"nsteps_N{n}_s{steps}_seed{s}"} for s in SEEDS]
    # Training-time distribution (CME 296 lecture 6 / SD3 logit-normal), two training budgets.
    for td in T_DISTS:
        for steps in (1000, 8000):
            out += [{"family": "tdist", "tdist": td, "seed": s, "steps": steps,
                     "name": f"tdist_{td}_s{steps}_seed{s}"} for s in SEEDS]
    # Sampling time grid x training time distribution.
    for td in ("uniform", "ln0"):
        for steps in (1000, 8000):
            out += [{"family": "tgrid", "tdist": td, "seed": s, "steps": steps,
                     "name": f"tgrid_{td}_s{steps}_seed{s}"} for s in SEEDS]
    weight = {"fm_sm": 5, "coupling": 4, "memo": 3, "paths": 2, "reflow": 6, "blend": 7, "width": 8, "nwidth": 9,
              "depth": 9, "nsteps": 8, "tdist": 6, "tgrid": 6}
    return sorted(out, key=lambda j: (-weight[j["family"]], -j.get("width", 0)))


def execute(job):
    t0 = time.perf_counter()
    result = RUNNERS[job["family"]](job)
    result["job"] = job
    result["wall_seconds"] = time.perf_counter() - t0
    out = RAW / job["family"] / f"{job['name']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    return job["name"], result["wall_seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--quick", action="store_true", help="tiny step counts for a smoke test (not for the report)")
    args = ap.parse_args()
    todo = jobs()
    if args.only:
        keep = set(args.only.split(","))
        todo = [j for j in todo if j["family"] in keep]
    if args.quick:
        for j in todo:
            j["steps"] = 60
        todo = [j for j in todo if j["seed"] == 0]
    print(f"{len(todo)} jobs on {args.workers} workers", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(execute, j) for j in todo]
        for i, f in enumerate(as_completed(futures), 1):
            name, s = f.result()
            print(f"[{i:3d}/{len(todo)}] {name:32s} {s:7.1f}s", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
