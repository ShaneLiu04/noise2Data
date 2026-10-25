"""Run every toy experiment and write one JSON per job to artifacts/raw/.

    python run_experiments.py              # full grid, all cores
    python run_experiments.py --quick      # smoke test, ~1 minute
    python run_experiments.py --only cfg   # one family
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
RAW = ROOT / "artifacts" / "raw"

SEEDS = (0, 1, 2)
EULER_STEPS = (1, 2, 4, 8, 16, 32, 64, 128)
HEUN_STEPS = (1, 2, 4, 8, 16, 32, 64)
SIGMAS = (0.0, 0.5, 1.0, 2.0, 4.0)
SDE_STEPS = (8, 32, 128)
CFG_WS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
ETAS = (0.0, 0.05, 0.2, 0.5)
DISCRETE_STEPS = (1, 2, 4, 8, 16, 32, 64)


def jobs(only: str | None) -> list[dict]:
    out: list[dict] = [{"family": "integrator", "name": "integrator"}]
    for ds in ("checkerboard", "ring"):
        for sch in ("linear", "cosine"):
            for s in SEEDS:
                out.append({"family": "fm", "name": f"fm_{ds}_{sch}_s{s}", "dataset": ds, "schedule": sch, "seed": s})
    for eta in ETAS:
        for s in SEEDS:
            out.append({"family": "cfg", "name": f"cfg_eta{eta}_s{s}", "eta": eta, "seed": s})
    for mode in ("ambient", "pca2", "pca8"):
        for s in SEEDS:
            out.append({"family": "latent", "name": f"latent_{mode}_s{s}", "mode": mode, "seed": s})
    for s in SEEDS:
        out.append({"family": "discrete", "name": f"discrete_s{s}", "seed": s})
    return [j for j in out if only is None or j["family"] == only]


# --------------------------------------------------------------------------- jobs


def run_integrator(job: dict, quick: bool) -> dict:
    import torch

    from fmlab import sample

    torch.manual_seed(0)
    theta = 2.0
    u = lambda x, t: -theta * x  # noqa: E731
    x0 = torch.ones(1, 1, dtype=torch.float64)
    exact = math.exp(-theta)
    ns = (2, 4, 8, 16, 32, 64, 128, 256)
    order = {
        "n_steps": list(ns),
        "euler_err": [abs(sample.euler(u, x0, n).item() - exact) for n in ns],
        "heun_err": [abs(sample.heun(u, x0, n).item() - exact) for n in ns],
    }

    # Euler-Maruyama on OU: dX = -th X dt + s dW. Exact discrete stationary variance
    # of X <- (1 - th h) X + s sqrt(h) eps is s^2 / (th (2 - th h)).
    th, sg = 0.5, 1.0
    n_paths = 4000 if quick else 40000
    horizon = 20.0
    ou = []
    g = torch.Generator().manual_seed(0)
    for h in (1.0, 0.5, 0.2, 0.1, 0.02):
        n = int(round(horizon / h))
        for scale_name, scale in (("sqrt_h", math.sqrt(h)), ("h", h)):
            x = torch.zeros(n_paths, dtype=torch.float64)
            for _ in range(n):
                x = x - th * h * x + sg * scale * torch.randn(n_paths, generator=g, dtype=torch.float64)
            ou.append(
                {
                    "h": h,
                    "noise": scale_name,
                    "empirical_var": x.var().item(),
                    "discrete_theory": sg**2 * scale**2 / (1 - (1 - th * h) ** 2),
                }
            )
    return {"order": order, "ou": ou, "continuous_var": sg**2 / (2 * th), "theta": th, "sigma": sg}


def run_fm(job: dict, quick: bool) -> dict:
    import torch

    from fmlab import data, metrics, paths, sample
    from fmlab.models import Field
    from fmlab.train import train_cfm

    seed, schedule = job["seed"], paths.SCHEDULES[job["schedule"]]
    torch.manual_seed(seed)
    if job["dataset"] == "checkerboard":
        draw = lambda n, g: data.checkerboard(n, g)  # noqa: E731
    else:
        draw = lambda n, g: data.gauss_ring(n, g, std=0.15)[0]  # noqa: E731
    sampler = lambda n, g: (draw(n, g), None)  # noqa: E731

    field = Field(2)
    steps = 300 if quick else 5000
    t0 = time.perf_counter()
    history = train_cfm(field, sampler, schedule, steps=steps, seed=seed)
    train_s = time.perf_counter() - t0
    field.eval()

    n_eval = 1000 if quick else 5000
    ge = torch.Generator().manual_seed(1000 + seed)
    ref = draw(n_eval, ge)
    floor = metrics.sliced_w2(draw(n_eval, ge), ref, 256, ge)

    def dist(x):
        return metrics.sliced_w2(x, ref, 256, torch.Generator().manual_seed(7))

    u = sample.guided(field, None)
    x0 = torch.randn(n_eval, 2, generator=ge)
    euler = {n: dist(sample.euler(u, x0, n)) for n in EULER_STEPS}
    heun = {n: dist(sample.heun(u, x0, n)) for n in HEUN_STEPS}
    result = {
        "train_seconds": train_s,
        "loss": history,
        "floor": floor,
        "euler": euler,
        "heun_nfe": {2 * n: v for n, v in heun.items()},
    }

    if schedule.name == "linear":
        sde = []
        for sigma in SIGMAS:
            for n in SDE_STEPS:
                gs = torch.Generator().manual_seed(2000 + seed)
                x = sample.euler_maruyama(u, x0, n, schedule, sigma, gs)
                sde.append({"sigma": sigma, "steps": n, "variant": "correct", "sw2": dist(x)})
        for sigma in (1.0, 2.0):
            for variant in ("no_correction", "no_half", "h_noise"):
                gs = torch.Generator().manual_seed(2000 + seed)
                x = sample.euler_maruyama(u, x0, 128, schedule, sigma, gs, variant)
                sde.append({"sigma": sigma, "steps": 128, "variant": variant, "sw2": dist(x)})
        result["sde"] = sde

    if seed == 0:
        keep = 1500
        result["scatter"] = {
            "data": ref[:keep].tolist(),
            **{f"euler_{n}": sample.euler(u, x0[:keep], n).tolist() for n in (1, 4, 128)},
        }
    return result


def run_cfg(job: dict, quick: bool) -> dict:
    import torch

    from fmlab import data, metrics, paths, sample
    from fmlab.models import Field
    from fmlab.train import train_cfm

    k, std, radius = 8, 0.35, 2.0
    seed, eta = job["seed"], job["eta"]
    torch.manual_seed(seed)
    sampler = lambda n, g: data.gauss_ring(n, g, k=k, radius=radius, std=std)  # noqa: E731
    field = Field(2, n_classes=k)
    steps = 300 if quick else 5000
    history = train_cfm(field, sampler, paths.LINEAR, steps=steps, seed=seed, eta=eta)
    field.eval()

    centers = data.ring_centers(k, radius)
    per_class = 250 if quick else 1000
    ge = torch.Generator().manual_seed(3000 + seed)
    labels = torch.arange(k).repeat_interleave(per_class)
    truth, _ = data.gauss_ring(len(labels), ge, k=k, radius=radius, std=std, labels=labels)
    x0 = torch.randn(len(labels), 2, generator=ge)
    rows = []
    for w in CFG_WS:
        x = sample.euler(sample.guided(field, labels, w), x0, 64)
        nearest = torch.cdist(x, centers).argmin(dim=1)
        per = []
        stds = []
        for c in range(k):
            m = labels == c
            per.append(metrics.sliced_w2(x[m], truth[m], 128, torch.Generator().manual_seed(c)))
            stds.append(x[m].std(dim=0).mean().item())
        rows.append(
            {
                "w": w,
                "adherence": (nearest == labels).float().mean().item(),
                "std_ratio": sum(stds) / k / std,
                "cond_sw2": sum(per) / k,
            }
        )
    true_nearest = torch.cdist(truth, centers).argmin(dim=1)
    return {
        "loss": history,
        "rows": rows,
        "true_adherence": (true_nearest == labels).float().mean().item(),
    }


def run_latent(job: dict, quick: bool) -> dict:
    import torch

    from fmlab import data, metrics, paths, sample
    from fmlab.models import Field
    from fmlab.train import train_cfm

    dim, noise = 64, 0.02
    seed, mode = job["seed"], job["mode"]
    torch.manual_seed(seed)
    basis = data.random_plane(dim, torch.Generator().manual_seed(99))
    draw = lambda n, g: data.embedded_checkerboard(n, g, basis, noise)  # noqa: E731

    if mode == "ambient":
        encode = decode = lambda x: x  # noqa: E731
        k = dim
    else:
        k = int(mode[3:])
        fit = draw(20000, torch.Generator().manual_seed(500 + seed))
        mean = fit.mean(dim=0)
        _, _, vt = torch.linalg.svd(fit - mean, full_matrices=False)
        comps = vt[:k].T
        encode = lambda x: (x - mean) @ comps  # noqa: E731
        decode = lambda z: z @ comps.T + mean  # noqa: E731

    sampler = lambda n, g: (encode(draw(n, g)), None)  # noqa: E731
    field = Field(k)
    steps = 300 if quick else 4000
    t0 = time.perf_counter()
    history = train_cfm(field, sampler, paths.LINEAR, steps=steps, seed=seed)
    train_ms = 1000 * (time.perf_counter() - t0) / steps
    field.eval()

    n_eval = 1000 if quick else 5000
    ge = torch.Generator().manual_seed(4000 + seed)
    ref = draw(n_eval, ge)
    t0 = time.perf_counter()
    z = sample.euler(sample.guided(field, None), torch.randn(n_eval, k, generator=ge), 64)
    sample_ms = 1000 * (time.perf_counter() - t0)
    x = decode(z)
    plane = lambda v: v @ basis  # noqa: E731
    off_plane = lambda v: (v - (v @ basis) @ basis.T).norm(dim=1).pow(2).mean().sqrt().item()  # noqa: E731
    gm = torch.Generator().manual_seed(11)
    return {
        "k": k,
        "loss": history,
        "train_ms_per_step": train_ms,
        "sample_ms": sample_ms,
        "plane_sw2": metrics.sliced_w2(plane(x), plane(ref), 256, gm),
        "full_sw2": metrics.sliced_w2(x, ref, 512, gm),
        "off_plane_rms": off_plane(x),
        "data_off_plane_rms": off_plane(ref),
    }


def run_discrete(job: dict, quick: bool) -> dict:
    import torch

    from fmlab import discrete

    length, vocab = 8, 6
    seed = job["seed"]
    torch.manual_seed(seed)
    model = discrete.Posterior(length, vocab)
    history = discrete.train_posterior(model, steps=300 if quick else 6000, seed=seed)
    model.eval()
    n = 2000 if quick else 20000
    rows = []
    for k in DISCRETE_STEPS:
        x = discrete.sample_masked(model, n, k, torch.Generator().manual_seed(5000 + seed))
        rows.append(
            {
                "steps": k,
                "tokens_per_step": length / k,
                "invalid_pair": discrete.invalid_pair_rate(x, vocab),
                "valid_sequence": discrete.valid_sequence_rate(x, vocab),
                "unigram_tv": discrete.unigram_tv(x, vocab),
            }
        )
    return {"loss": history, "rows": rows, "length": length, "vocab": vocab}


RUNNERS = {
    "integrator": run_integrator,
    "fm": run_fm,
    "cfg": run_cfg,
    "latent": run_latent,
    "discrete": run_discrete,
}


def execute(job: dict, quick: bool) -> tuple[str, float]:
    import torch

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    result = RUNNERS[job["family"]](job, quick)
    result["job"] = job
    result["quick"] = quick
    result["wall_seconds"] = time.perf_counter() - t0
    out = RAW / job["family"] / f"{job['name']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    return job["name"], result["wall_seconds"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only", choices=sorted(RUNNERS))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()

    todo = jobs(args.only)
    print(f"{len(todo)} jobs on {args.workers} workers (quick={args.quick})", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute, j, args.quick) for j in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            name, secs = fut.result()
            print(f"[{i:2d}/{len(todo)}] {name:<28} {secs:7.1f}s", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
