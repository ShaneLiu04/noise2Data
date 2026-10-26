"""Lab 3 experiments: pixel DiT with CFG, DiT ablations, VAE beta / latent width, latent DiT.

Every job trains one model, evaluates it with ``lab3.evaluate.Evaluator`` and writes
``artifacts/raw/<name>.json`` (+ sample grids under ``artifacts/grids/``). Checkpoints go to
``checkpoints/`` (git-ignored). Several jobs share one GPU as separate processes.

    python run_experiments.py --list
    python run_experiments.py --family main cond patch scale eta vae --workers 8
    python run_experiments.py --family ldm --workers 6        # needs the vae family
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_SMOKE = "_smoke" if os.environ.get("LAB3_SMOKE") else ""
RAW = ROOT / f"artifacts{_SMOKE}" / "raw"
GRIDS = ROOT / f"artifacts{_SMOKE}" / "grids"
CKPT = ROOT / f"checkpoints{_SMOKE}"

BASE_DIT = dict(patch=4, layers=6, dim=256, heads=8, bs=256, steps=10000, lr=4e-4, warmup=500, eta=0.35,
                cond="adaln_zero", pos=True, seed=0)
W_FULL = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0]


def jobs() -> dict[str, dict]:
    J = {}
    # Starter configuration (Lab 3 cell 52): p4, 8 layers, d256, 8 heads, bs256, 20k steps, lr 4e-4, eta 0.35.
    J["main"] = dict(kind="dit", family="main", **{**BASE_DIT, "layers": 8, "steps": 20000},
                     eval="full", snapshots=[1000, 2500, 5000, 10000, 15000, 20000])
    for cond in ("adaln_zero", "adaln", "add"):
        for seed in (0, 1):
            J[f"cond-{cond}-s{seed}"] = dict(kind="dit", family="cond", **{**BASE_DIT, "cond": cond, "seed": seed})
    J["cond-nopos-s0"] = dict(kind="dit", family="cond", **{**BASE_DIT, "pos": False})
    for p in (2, 8):
        J[f"patch-p{p}"] = dict(kind="dit", family="patch", **{**BASE_DIT, "patch": p})
    for L, d, h in [(2, 128, 4), (4, 128, 4), (4, 192, 6), (6, 192, 6), (6, 384, 8), (8, 384, 8), (12, 384, 8)]:
        J[f"scale-L{L}-d{d}"] = dict(kind="dit", family="scale", **{**BASE_DIT, "layers": L, "dim": d, "heads": h})
    for eta in (0.05, 0.1, 0.2, 0.5, 0.8):
        J[f"eta-{eta}"] = dict(kind="dit", family="eta", **{**BASE_DIT, "eta": eta})
    for n in (100, 300, 1000, 3000):
        J[f"mem-n{n}-L6d256"] = dict(kind="dit", family="mem", **{**BASE_DIT, "n_train": n})
        J[f"mem-n{n}-L4d128"] = dict(kind="dit", family="mem", **{**BASE_DIT, "n_train": n, "layers": 4, "dim": 128,
                                                                   "heads": 4})
        # One extra seed, so the copy-fraction curve has a range rather than a single draw.
        J[f"mem-n{n}-L6d256-s1"] = dict(kind="dit", family="mem", **{**BASE_DIT, "n_train": n, "seed": 1})
        J[f"mem-n{n}-L4d128-s1"] = dict(kind="dit", family="mem", **{**BASE_DIT, "n_train": n, "seed": 1,
                                                                     "layers": 4, "dim": 128, "heads": 4})
    for n in (100, 1000):
        for steps in (1000, 2500, 5000, 7500):
            J[f"mem-n{n}-L4d128-t{steps}"] = dict(kind="dit", family="mem", **{**BASE_DIT, "n_train": n, "steps": steps,
                                                                               "layers": 4, "dim": 128, "heads": 4})
    # EMA decay on the same 6-layer recipe as the conditioning ablation. 0.999 is that ablation, not retrained.
    for ema in (0.0, 0.9, 0.99, 0.9999):
        J[f"ema-{ema:g}"] = dict(kind="dit", family="ema", **{**BASE_DIT, "ema_decay": ema})
    # VAE: starter recipe (cell 73) is hidden [16,32,64,128], beta 10, bs 64, 5000 steps, lr 1e-3.
    for beta in (0.1, 1.0, 10.0, 100.0):
        J[f"vae-b{beta:g}"] = dict(kind="vae", family="vae", beta=beta, latent=None, bs=64, steps=5000, lr=1e-3,
                                   warmup=500, seed=0)
    for lc in (4, 16):
        J[f"vae-b10-c{lc}"] = dict(kind="vae", family="vae", beta=10.0, latent=lc, bs=64, steps=5000, lr=1e-3,
                                   warmup=500, seed=0)
    # Latent DiT: starter cell 78 (p1, 8 layers, d256, 8 heads, 4x4 latent, bs256, 10k steps).
    base_ldm = dict(kind="ldm", family="ldm", patch=1, layers=8, dim=256, heads=8, bs=256, steps=10000, lr=4e-4,
                    warmup=500, eta=0.35, cond="adaln_zero", pos=True, seed=0, latent_mode="mean")
    J["ldm-b10-raw"] = dict(**base_ldm, vae="vae-b10", standardize=False)
    J["ldm-b10-std"] = dict(**base_ldm, vae="vae-b10", standardize=True)
    J["ldm-b10-sample"] = dict(**{**base_ldm, "latent_mode": "sample"}, vae="vae-b10", standardize=True)
    J["ldm-b1-std"] = dict(**base_ldm, vae="vae-b1", standardize=True)
    J["ldm-b100-std"] = dict(**base_ldm, vae="vae-b100", standardize=True)
    J["ldm-b0.1-std"] = dict(**base_ldm, vae="vae-b0.1", standardize=True)
    J["ldm-b10-c16-std"] = dict(**base_ldm, vae="vae-b10-c16", standardize=True)
    J["ldm-b10-c4-std"] = dict(**base_ldm, vae="vae-b10-c4", standardize=True)
    return J


# --------------------------------------------------------------------------------------- workers


def _setup(seed: int):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return torch, dev


def _evaluator(dev):
    from lab3.data import load_mnist
    from lab3.evaluate import Evaluator
    xtr, ytr = load_mnist(True)
    xte, yte = load_mnist(False)
    return Evaluator(xtr, ytr, xte, yte, CKPT / "classifier.pt", dev), (xtr, ytr, xte, yte)


def _flops(torch, model, shape, dev) -> float:
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.randn(1, *shape, device=dev)
    with FlopCounterMode(display=False) as fc:
        model(x, torch.rand(1, device=dev), torch.zeros(1, dtype=torch.long, device=dev))
    return fc.get_total_flops() / 1e9


def _save_grid(torch, x, path, nrow=10, decode=None):
    from torchvision.utils import save_image
    from lab3.data import to_unit
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(to_unit(x.float().cpu()), str(path), nrow=nrow, padding=1, pad_value=1.0)


def _sample_retry(torch, field, shape, y, steps, seed, dev, method="euler"):
    """sample_batched with batch 2500; on CUDA OOM (shared GPU) wait and retry with a smaller batch."""
    from lab3.flow import sample_batched
    batch = 2500
    while True:
        try:
            g = torch.Generator().manual_seed(seed)
            return sample_batched(field, shape, y, steps, g, batch=batch, device=dev, method=method)
        except torch.OutOfMemoryError:
            if batch <= 125:
                raise
            torch.cuda.empty_cache()
            time.sleep(20)
            batch //= 2
            print(f"[oom] retry with batch {batch}", flush=True)


def _sample_eval(torch, ev, field_net, shape, dev, w, steps, n_per_class=500, method="euler", seed=123,
                 decode=None, grid=None):
    from lab3.flow import CFGField
    y = torch.arange(10).repeat_interleave(n_per_class)
    t0 = time.perf_counter()
    z = _sample_retry(torch, CFGField(field_net, w, 10), shape, y, steps, seed, dev, method)
    if dev == "cuda":
        torch.cuda.synchronize()
    t_sample = time.perf_counter() - t0
    x = decode(z) if decode is not None else z
    m = ev(x, y)
    m.update(w=w, steps=steps, method=method, nfe=steps * (2 if method == "heun" else 1) * (1 if w in (0.0, 1.0) else 2),
             sample_sec=t_sample)
    if grid is not None:
        idx = torch.cat([torch.arange(c * n_per_class, c * n_per_class + 10) for c in range(10)])
        _save_grid(torch, x[idx], grid)
    return m


def _uncond_eval(torch, ev, net, shape, dev, steps=50, n=5000, seed=321, decode=None):
    from lab3.flow import CFGField
    y = torch.full((n,), 10)
    z = _sample_retry(torch, CFGField(net, 1.0, 10), shape, y, steps, seed, dev)
    x = decode(z) if decode is not None else z
    return ev(x, y)


def run_dit(name, cfg):
    torch, dev = _setup(cfg["seed"])
    from lab3.models import DiffusionTransformerFlowModel
    from lab3.flow import cfg_loss, train
    ev, (xtr, ytr, xte, _) = _evaluator(dev)
    if cfg.get("n_train"):
        sub = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(0))[:cfg["n_train"]]
        xtr, ytr = xtr[sub], ytr[sub]
    xg, yg = xtr.to(dev), ytr.to(dev)
    g = torch.Generator(device=dev).manual_seed(cfg["seed"])
    net = DiffusionTransformerFlowModel(32, cfg["patch"], cfg["layers"], 1, cfg["dim"], cfg["heads"], 10, 11,
                                        cond=cfg["cond"], pos_emb=cfg["pos"]).to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    gflops = _flops(torch, net, (1, 32, 32), dev)

    def loss_fn():
        idx = torch.randint(0, len(xg), (cfg["bs"],), device=dev, generator=g)
        return cfg_loss(net, xg[idx], yg[idx], cfg["eta"], 10, g=g)

    snaps = {}

    def cb(step, model, ema):
        if step in cfg.get("snapshots", []):
            snaps[step] = _sample_eval(torch, ev, ema.model, (1, 32, 32), dev, 3.0, 32, n_per_class=200,
                                       grid=GRIDS / name / f"snap_{step:05d}.png")

    ck = CKPT / f"{name}.pt"
    if os.environ.get("LAB3_EVAL_ONLY") and ck.exists():
        import copy
        state = torch.load(ck, map_location=dev)
        net.load_state_dict(state["model"])
        E = copy.deepcopy(net)
        E.load_state_dict(state["ema"])
        hist, train_sec = state.get("hist", {}), state.get("train_sec")
    else:
        t0 = time.perf_counter()
        ema_decay = cfg.get("ema_decay", 0.999)
        hist = train(net, loss_fn, cfg["steps"], lr=cfg["lr"], warmup=cfg["warmup"],
                     ema_decay=ema_decay if ema_decay else None, callback=cb)
        train_sec = time.perf_counter() - t0
        ema_obj = hist.pop("ema")
        E = net if ema_obj is None else ema_obj.model
        CKPT.mkdir(exist_ok=True)
        torch.save({"cfg": cfg, "model": net.state_dict(), "ema": E.state_dict(), "hist": hist,
                    "train_sec": train_sec}, ck)

    res = dict(name=name, cfg=cfg, n_params=n_params, gflops=gflops, train_sec=train_sec, hist=hist,
               sec_per_step=train_sec / cfg["steps"] if train_sec else None, classifier_test_acc=ev.test_acc,
               fd_floor=ev.fd_floor, snapshots=snaps)
    shp = (1, 32, 32)
    if cfg.get("eval") == "full":
        res["w_sweep"] = [_sample_eval(torch, ev, E, shp, dev, w, 50, grid=GRIDS / name / f"w{w:g}.png") for w in W_FULL]
        res["w_sweep_raw"] = [_sample_eval(torch, ev, net, shp, dev, w, 50) for w in (1.0, 3.0)]
        res["steps_euler"] = [_sample_eval(torch, ev, E, shp, dev, 3.0, s, grid=GRIDS / name / f"euler{s}.png")
                              for s in (1, 2, 4, 8, 16, 32, 64, 128)]
        res["steps_heun"] = [_sample_eval(torch, ev, E, shp, dev, 3.0, s, method="heun") for s in (1, 2, 4, 8, 16, 32, 64)]
        res["uncond"] = _uncond_eval(torch, ev, E, shp, dev)
        res["trajectory"] = _trajectory(torch, E, dev, GRIDS / name / "trajectory.png")
    else:
        res["w_sweep"] = [_sample_eval(torch, ev, E, shp, dev, w, 50, grid=GRIDS / name / f"w{w:g}.png" if w == 3.0 else None)
                          for w in (1.0, 2.0, 3.0, 5.0)]
        res["uncond"] = _uncond_eval(torch, ev, E, shp, dev)
    if cfg.get("n_train"):
        res["memorisation"] = _memorisation(torch, E, xtr, xte, dev, GRIDS / name / "nn_pairs.png")
    return res


def _memorisation(torch, net, x_sub, x_test, dev, grid_path):
    """Pixel NN distance of w=1 samples to the training subset, against held-out test images (same subset)."""
    from lab3.flow import CFGField
    y = torch.arange(10).repeat_interleave(100)
    x = _sample_retry(torch, CFGField(net, 1.0, 10), (1, 32, 32), y, 50, 555, dev).float().cpu()
    ref = x_sub.flatten(1).to(dev)

    def nn(q):
        d = torch.cdist(q.flatten(1).to(dev), ref).min(1)
        return d.values.cpu(), d.indices.cpu()

    d_gen, i_gen = nn(x)
    d_test, _ = nn(x_test[:1000])
    thr = 0.5 * float(d_test.median())
    pick = torch.cat([torch.arange(k * 100, k * 100 + 2) for k in range(10)])
    _save_grid(torch, torch.stack([x[pick], x_sub[i_gen[pick]]], 1).flatten(0, 1), grid_path, nrow=10)
    return dict(nn_ratio_sub=float(d_gen.median() / d_test.median()), copy_frac=float((d_gen < thr).float().mean()),
                copy_frac_test=float((d_test < thr).float().mean()), d_gen_median=float(d_gen.median()),
                d_test_median=float(d_test.median()))


def _trajectory(torch, net, dev, path):
    """x_t along the w=3 Euler path for one sample per class, at t = 0, .2, .4, .6, .8, .999."""
    from lab3.flow import CFGField
    g = torch.Generator().manual_seed(7)
    y = torch.arange(10, device=dev)
    x = torch.randn((10, 1, 32, 32), generator=g).to(dev)
    f = CFGField(net, 3.0, 10)
    steps = 50
    ts = torch.linspace(0, 0.999, steps + 1, device=dev)
    keep = {0, 10, 20, 30, 40, 50}
    frames = []
    with torch.no_grad():
        for i in range(steps + 1):
            if i in keep:
                frames.append(x.clone())
            if i < steps:
                x = x + (ts[i + 1] - ts[i]) * f(x, ts[i].expand(10), y)
    grid = torch.stack(frames, 1).flatten(0, 1)
    _save_grid(torch, grid, path, nrow=len(keep))
    return [float(ts[i]) for i in sorted(keep)]


def run_vae(name, cfg):
    torch, dev = _setup(cfg["seed"])
    from lab3.models import VAE
    from lab3.flow import train
    ev, (xtr, ytr, xte, yte) = _evaluator(dev)
    xg = xtr.to(dev)
    g = torch.Generator(device=dev).manual_seed(cfg["seed"])
    vae = VAE(1, [16, 32, 64, 128], cfg["beta"], latent_channels=cfg["latent"]).to(dev)
    parts = {"kl": [], "nll": [], "step": []}

    def loss_fn():
        idx = torch.randint(0, len(xg), (cfg["bs"],), device=dev, generator=g)
        x = xg[idx]
        zm, zl, xm, xl = vae(x)
        kl, nll = vae.kl(zm, zl).mean(), vae.nll(xm, xl, x).mean()
        loss_fn.last = (kl.item(), nll.item())
        return cfg["beta"] * kl + nll

    def cb(step, model, ema):
        if step % 50 == 0:
            parts["step"].append(step)
            parts["kl"].append(loss_fn.last[0])
            parts["nll"].append(loss_fn.last[1])

    t0 = time.perf_counter()
    hist = train(vae, loss_fn, cfg["steps"], lr=cfg["lr"], warmup=cfg["warmup"], ema_decay=None, callback=cb)
    hist.pop("ema")
    train_sec = time.perf_counter() - t0
    vae.eval()
    CKPT.mkdir(exist_ok=True)
    torch.save({"cfg": cfg, "model": vae.state_dict()}, CKPT / f"{name}.pt")
    with torch.no_grad():
        zs, recs = [], []
        for i in range(0, len(xte), 1000):
            zm, zl = vae.encode(xte[i:i + 1000].to(dev))
            zs.append(zm.cpu())
            recs.append(vae.decode(zm)[0].cpu())
        zm_te, rec = torch.cat(zs), torch.cat(recs)
        z_logvar = float(vae._encoder.logvar)
        x_logvar = float(vae._decoder.logvar)
        mse = float(((rec - xte) ** 2).mean())
        kl_dim = float(VAE.kl(zm_te, torch.tensor(z_logvar)).mean() / zm_te[0].numel())
        var_per_dim = zm_te.flatten(1).var(0)
        active = float((var_per_dim > 0.01).float().mean())
        ch_std = zm_te.transpose(0, 1).flatten(1).std(1)
        # decoder as a generator: z ~ N(0, I) through the decoder
        gz = torch.Generator().manual_seed(5)
        zp = torch.randn((5000, *zm_te.shape[1:]), generator=gz)
        prior_x = torch.cat([vae.decode(zp[i:i + 1000].to(dev))[0].cpu() for i in range(0, 5000, 1000)])
    m_rec = ev(rec[:5000], yte[:5000])
    m_prior = ev(prior_x, torch.full((5000,), 10))
    _save_grid(torch, torch.cat([xte[:10], rec[:10]]), GRIDS / name / "recon.png")
    _save_grid(torch, prior_x[:100], GRIDS / name / "prior.png")
    # latent interpolation between 5 test pairs (mean latents, 10 steps)
    lam = torch.linspace(0, 1, 10)
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
    with torch.no_grad():
        rows = [vae.decode(((1 - lam.view(-1, 1, 1, 1)) * zm_te[a] + lam.view(-1, 1, 1, 1) * zm_te[b]).to(dev))[0].cpu()
                for a, b in pairs]
    _save_grid(torch, torch.cat(rows), GRIDS / name / "interp.png")
    return dict(name=name, cfg=cfg, train_sec=train_sec, hist=hist, parts=parts, test_mse=mse, kl_per_dim=kl_dim,
                z_logvar=z_logvar, x_logvar=x_logvar, active_frac=active, latent_shape=list(zm_te.shape[1:]),
                latent_std_global=float(zm_te.std()), latent_ch_std_mean=float(ch_std.mean()),
                latent_ch_std_min=float(ch_std.min()), latent_ch_std_max=float(ch_std.max()),
                recon_metrics=m_rec, prior_metrics=m_prior,
                n_params=sum(p.numel() for p in vae.parameters()), sec_per_step=train_sec / cfg["steps"])


def run_ldm(name, cfg):
    torch, dev = _setup(cfg["seed"])
    from lab3.models import VAE, DiffusionTransformerFlowModel
    from lab3.flow import cfg_loss, train
    ev, (xtr, ytr, xte, yte) = _evaluator(dev)
    vck = torch.load(CKPT / f"{cfg['vae']}.pt", map_location=dev)
    vc = vck["cfg"]
    vae = VAE(1, [16, 32, 64, 128], vc["beta"], latent_channels=vc["latent"]).to(dev)
    vae.load_state_dict(vck["model"])
    vae.eval().requires_grad_(False)
    with torch.no_grad():
        zm = torch.cat([vae.encode(xtr[i:i + 2000].to(dev))[0] for i in range(0, len(xtr), 2000)])
        z_logvar = vae._encoder.logvar.detach()
    yg = ytr.to(dev)
    c, s = zm.shape[1], zm.shape[2]
    if cfg["standardize"]:
        mu = zm.mean(dim=(0, 2, 3), keepdim=True)
        sd = zm.std(dim=(0, 2, 3), keepdim=True)
    else:
        mu, sd = torch.zeros(1, c, 1, 1, device=dev), torch.ones(1, c, 1, 1, device=dev)
    g = torch.Generator(device=dev).manual_seed(cfg["seed"])
    net = DiffusionTransformerFlowModel(s, cfg["patch"], cfg["layers"], c, cfg["dim"], cfg["heads"], 10, 11,
                                        cond=cfg["cond"]).to(dev)
    gflops = _flops(torch, net, (c, s, s), dev)

    def loss_fn():
        idx = torch.randint(0, len(zm), (cfg["bs"],), device=dev, generator=g)
        z = zm[idx]
        if cfg["latent_mode"] == "sample":
            z = z + torch.exp(0.5 * z_logvar) * torch.randn(z.shape, device=dev, generator=g)
        return cfg_loss(net, (z - mu) / sd, yg[idx], cfg["eta"], 10, g=g)

    t0 = time.perf_counter()
    hist = train(net, loss_fn, cfg["steps"], lr=cfg["lr"], warmup=cfg["warmup"])
    train_sec = time.perf_counter() - t0
    ema = hist.pop("ema")
    torch.save({"cfg": cfg, "model": net.state_dict(), "ema": ema.model.state_dict(),
                "mu": mu.cpu(), "sd": sd.cpu()}, CKPT / f"{name}.pt")

    @torch.no_grad()
    def decode(zn):
        out = []
        for i in range(0, len(zn), 1000):
            out.append(vae.decode(zn[i:i + 1000].to(dev) * sd + mu)[0].cpu())
        return torch.cat(out)

    shp = (c, s, s)
    E = ema.model
    res = dict(name=name, cfg=cfg, vae_cfg=vc, n_params=sum(p.numel() for p in net.parameters()), gflops=gflops,
               train_sec=train_sec, sec_per_step=train_sec / cfg["steps"], hist=hist, fd_floor=ev.fd_floor,
               latent_shape=[c, s, s], latent_std=float(zm.std()))
    res["w_sweep"] = [_sample_eval(torch, ev, E, shp, dev, w, 50, decode=decode,
                                   grid=GRIDS / name / f"w{w:g}.png" if w in (1.0, 3.0) else None)
                      for w in (0.0, 1.0, 2.0, 3.0, 5.0)]
    res["steps_euler"] = [_sample_eval(torch, ev, E, shp, dev, 3.0, st, decode=decode) for st in (4, 8, 16, 32)]
    res["uncond"] = _uncond_eval(torch, ev, E, shp, dev, decode=decode)
    with torch.no_grad():
        rec = decode(((torch.cat([vae.encode(xte[i:i + 1000].to(dev))[0].cpu() for i in range(0, 5000, 1000)])).to(dev) - mu) / sd)
    res["vae_ceiling"] = ev(rec, yte[:5000])
    return res


RUNNERS = {"dit": run_dit, "vae": run_vae, "ldm": run_ldm}


def run_one(name: str, cfg: dict):
    RAW.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        res = RUNNERS[cfg["kind"]](name, cfg)
        res["wall_sec"] = time.perf_counter() - t0
        (RAW / f"{name}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print(f"[done] {name} {res['wall_sec']:.0f}s", flush=True)
    except Exception:
        traceback.print_exc()
        print(f"[fail] {name}", flush=True)
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", nargs="*", default=[])
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--job")
    a = ap.parse_args()
    J = jobs()
    if os.environ.get("LAB3_SMOKE"):
        for c in J.values():
            c["steps"] = 30
            c["warmup"] = 10
            c["snapshots"] = [10, 30] if "snapshots" in c else []
    if a.job == "prep":
        torch, dev = _setup(0)
        ev, _ = _evaluator(dev)
        print(f"classifier test acc {ev.test_acc:.4f}  fd floor {ev.fd_floor:.3f}  nn_ref {ev.nn_ref:.3f}", flush=True)
        return
    if a.job:
        return run_one(a.job, J[a.job])
    if not (CKPT / "classifier.pt").exists() and not a.list:
        subprocess.run([sys.executable, __file__, "--job", "prep"], cwd=ROOT, check=True)
    names = [n for n, c in J.items() if c["family"] in a.family or n in a.only]
    if not a.force:
        names = [n for n in names if not (RAW / f"{n}.json").exists()]
    if a.list:
        print("\n".join(names) if names else "\n".join(J))
        return
    # longest first
    cost = lambda n: J[n].get("steps", 0) * J[n].get("layers", 4) * J[n].get("dim", 128) ** 2 / J[n].get("patch", 4) ** 2
    names.sort(key=cost, reverse=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    running, log_dir = [], ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    while names or running:
        while names and len(running) < a.workers:
            n = names.pop(0)
            f = open(log_dir / f"{n}.log", "w")
            running.append((n, subprocess.Popen([sys.executable, __file__, "--job", n], cwd=ROOT, env=env,
                                                stdout=f, stderr=subprocess.STDOUT), f))
            print(f"[start] {n}", flush=True)
        time.sleep(5)
        for item in list(running):
            n, p, f = item
            if p.poll() is not None:
                f.close()
                running.remove(item)
                print(f"[{'ok' if p.returncode == 0 else 'FAIL'}] {n}", flush=True)


if __name__ == "__main__":
    main()
