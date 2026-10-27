"""2D experiments for CME 296 lecture 6: few-step distillation and preference fine-tuning.

    python run_2d.py [--workers 8] [--only distill,prefs] [--quick]

Teachers (one per seed) are trained first and cached in checkpoints/ (git-ignored); every job writes
artifacts/raw/<family>/<name>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
RAW = ROOT / ("artifacts_smoke" if os.environ.get("CMEX_QUICK") else "artifacts") / "raw"
CKPT = ROOT / "checkpoints"
SEEDS = (0, 1, 2)
BETAS = (0.25, 0.5, 1.0, 2.0, 4.0)


def _torch(seed):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    return torch


def _teacher(seed, steps=8000):
    torch = _torch(seed)
    from cmex import toy2d

    path = CKPT / f"teacher_seed{seed}_s{steps}.pt"
    model = toy2d.core.MLPField(2, toy2d.HIDDEN)
    if path.exists():
        model.load_state_dict(torch.load(path))
        return model.eval()
    model = toy2d.train_teacher(seed, steps)
    CKPT.mkdir(exist_ok=True)
    torch.save(model.state_dict(), path)
    return model


def train_teacher_job(seed, steps):
    _teacher(seed, steps)
    return seed


# --------------------------------------------------------------------------- distillation


def run_distill(job):
    torch = _torch(job["seed"])
    from cmex import distill, toy2d

    data, source, path = toy2d.setting()
    teacher = _teacher(job["seed"], job["teacher_steps"])
    g = torch.Generator().manual_seed(100 + job["seed"])
    ref = toy2d.reference()
    x0 = source.sample(4000, generator=torch.Generator().manual_seed(7 + job["seed"]))
    with torch.no_grad():
        x_teacher = toy2d.euler(teacher, x0, 128)

    def fid(x):  # per-sample distance to the teacher's own endpoint for the same noise
        return (x - x_teacher).norm(dim=1).mean().item()

    rows = []
    m, scale = job["method"], job["scale"]
    with torch.no_grad():
        if m == "teacher":
            for k in (1, 2, 4, 8, 16, 32, 128):
                xs = toy2d.euler(teacher, x0, k)
                rows.append({"steps": k, **toy2d.quality(xs, ref), "to_teacher": fid(xs)})
            cost = 0
    if m == "direct":
        pairs = distill.teacher_pairs(teacher, source, 50_000, g)
        gen = distill.direct(pairs, int(4000 * scale), g)
        with torch.no_grad():
            xs = gen(x0)
        rows.append({"steps": 1, **toy2d.quality(xs, ref), "to_teacher": fid(xs)})
        cost = 50_000 * 128
    elif m == "progressive":
        per = int(1500 * scale)
        students = distill.progressive(teacher, path, per, g)
        with torch.no_grad():
            for k, st in sorted(students.items()):
                xs = toy2d.euler(st, x0, k)
                rows.append({"steps": k, **toy2d.quality(xs, ref), "to_teacher": fid(xs)})
        cost = len(students) * per * 512 * 2
    elif m == "consistency":
        steps = int(4000 * scale)
        f = distill.consistency(teacher, path, steps, g)
        for k in (1, 2, 4, 8):
            xs = distill.consistency_sample(f, x0, k, torch.Generator().manual_seed(11))
            rows.append({"steps": k, **toy2d.quality(xs, ref), "to_teacher": fid(xs)})
        cost = steps * 512
    elif m == "reflow":
        pairs = distill.teacher_pairs(teacher, source, 50_000, g)
        rf = distill.reflow(pairs, int(6000 * scale), g)
        with torch.no_grad():
            for k in (1, 2, 4, 8):
                xs = toy2d.euler(rf, x0, k)
                rows.append({"steps": k, "variant": "reflow", **toy2d.quality(xs, ref), "to_teacher": fid(xs)})
            pairs2 = distill.teacher_pairs(rf, source, 50_000, g)
        gen = distill.direct(pairs2, int(4000 * scale), g)
        with torch.no_grad():
            xs = gen(x0)
        rows.append({"steps": 1, "variant": "reflow+direct", **toy2d.quality(xs, ref), "to_teacher": fid(xs)})
        cost = 50_000 * 128
    keep = {}
    if job["seed"] == 0 and rows:
        keep = {"x0_example": x0[:1500].tolist()}
    return {"rows": rows, "teacher_nfe": cost, **keep}


# --------------------------------------------------------------------------- preference fine-tuning


def _pref_eval(torch, toy2d, model, x0, tilted):
    with torch.no_grad():
        xs = toy2d.euler(model, x0, 32)
    out = toy2d.pref_metrics(xs, None)
    from lab2 import metrics

    ok = torch.isfinite(xs).all(1)
    out["sw2_tilted"] = {str(b): metrics.sliced_w2(xs[ok], tilted[b]) for b in BETAS}
    return out, xs


def run_prefs(job):
    torch = _torch(job["seed"])
    from cmex import prefs, toy2d

    data, source, path = toy2d.setting()
    ref = _teacher(job["seed"], job["teacher_steps"])
    model = toy2d.clone(ref)
    g = torch.Generator().manual_seed(200 + job["seed"])
    x0 = source.sample(4000, generator=torch.Generator().manual_seed(9 + job["seed"]))
    tilted = {b: toy2d.tilted_samples(b, 4000, seed=job["seed"]) for b in BETAS}
    m, iters, every = job["method"], job["iters"], job["every"]
    curve = []
    ev, _ = _pref_eval(torch, toy2d, model, x0, tilted)
    curve.append({"iter": 0, **ev})
    opt = torch.optim.Adam(model.parameters(), lr=job.get("lr", 1e-4))
    if m.startswith("dpo"):
        xw, xl = prefs.make_pairs(ref, source, 20_000, g)
    t0 = time.perf_counter()
    for it in range(1, iters + 1):
        if m.startswith("refl"):
            reg = (lambda: toy2d.core.cfm_loss(model, path, 512, g)) if job.get("reg") else None
            loss = prefs.refl_loss(model, source, g, reg=reg, reg_weight=job.get("reg", 0.0))
        elif m.startswith("dpo"):
            idx = torch.randint(0, len(xw), (512,), generator=g)
            loss = prefs.dpo_loss(model, ref, xw[idx], xl[idx], source, g, job["beta"])
        if m.startswith(("refl", "dpo")):
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        else:
            prefs.grpo_update(model, ref, opt, source, g, kl=job["kl"])
        if it % every == 0:
            ev, xs = _pref_eval(torch, toy2d, model, x0, tilted)
            curve.append({"iter": it, **ev})
    out = {"curve": curve, "train_seconds": time.perf_counter() - t0}
    if job["seed"] == 0:
        out["samples"] = xs[:1500].tolist()
    return out


# --------------------------------------------------------------------------- job list


def jobs(scale=1.0):
    out, T = [], 8000
    for m in ("teacher", "direct", "progressive", "consistency", "reflow"):
        out += [{"family": "distill", "method": m, "seed": s, "teacher_steps": T, "scale": scale,
                 "name": f"distill_{m}_seed{s}"} for s in SEEDS]
    cfgs = [("refl", {"iters": 400, "every": 50}),
            ("refl_reg", {"iters": 400, "every": 50, "reg": 1.0}),
            ("dpo_b1", {"iters": 1500, "every": 150, "beta": 1.0}),
            ("dpo_b10", {"iters": 1500, "every": 150, "beta": 10.0}),
            ("dpo_b100", {"iters": 1500, "every": 150, "beta": 100.0}),
            ("grpo_kl0", {"iters": 200, "every": 25, "kl": 0.0}),
            ("grpo_kl0.01", {"iters": 200, "every": 25, "kl": 0.01}),
            ("grpo_kl0.1", {"iters": 200, "every": 25, "kl": 0.1})]
    for m, kw in cfgs:
        kw = dict(kw)
        kw["iters"] = max(kw["every"], int(kw["iters"] * scale) // kw["every"] * kw["every"])
        out += [{"family": "prefs", "method": m, "seed": s, "teacher_steps": T, "name": f"prefs_{m}_seed{s}", **kw}
                for s in SEEDS]
    return out


RUNNERS = {"distill": run_distill, "prefs": run_prefs}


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
    ap.add_argument("--quick", action="store_true", help="tiny budgets for a smoke test (not for the report)")
    args = ap.parse_args()
    scale = 0.02 if args.quick else 1.0
    todo = jobs(scale)
    if args.only:
        keep = set(args.only.split(","))
        todo = [j for j in todo if j["family"] in keep]
    if args.quick:
        todo = [dict(j, seed=0, teacher_steps=200, name=j["name"] + "_quick") for j in todo if j["seed"] == 0]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        need = sorted({(j["seed"], j["teacher_steps"]) for j in todo})
        list(pool.map(train_teacher_job, [s for s, _ in need], [t for _, t in need]))
        print(f"teachers ready ({len(need)}) after {time.perf_counter() - t0:.0f}s", flush=True)
        futures = [pool.submit(execute, j) for j in todo]
        for i, f in enumerate(as_completed(futures), 1):
            name, s = f.result()
            print(f"[{i:3d}/{len(todo)}] {name:32s} {s:7.1f}s", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if "--quick" in sys.argv and not os.environ.get("CMEX_QUICK"):
        sys.exit("set CMEX_QUICK=1 for --quick so smoke results go to artifacts_smoke/")
    main()
