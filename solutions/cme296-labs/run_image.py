"""MNIST-scale experiments for CME 296 lectures 5-8, on CPU.

    python run_image.py [--workers 4] [--threads 2] [--only text,video,repa,lora,clip]

phase 0  REPA target encoder (a second classifier, seed 1) and two toy CLIPs
phase 1  text-conditioned DiTs (4 variants x 2 seeds), video DiTs (3 variants), REPA (3 variants),
         LoRA base model (digits 0-8)
phase 2  CLIPScore of the text-DiT samples; DreamBooth-style fine-tunes of the base (full / LoRA r=4 / r=1,
         with and without prior preservation)

Evaluation uses the Lab 3 MNIST classifier (checkpoints_smoke/classifier.pt, copied to checkpoints/); its features
give a Frechet distance that is NOT Inception FID. Large tensors go to checkpoints/ (git-ignored); every job writes
artifacts/raw/<family>/<name>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
QUICK = bool(os.environ.get("CMEX_QUICK"))
RAW = ROOT / ("artifacts_smoke" if QUICK else "artifacts") / "raw"
CKPT = ROOT / ("checkpoints_smoke" if QUICK else "checkpoints")
EVAL_CLS = ROOT.parent / "iap2026" / "lab3-dit-vae" / "checkpoints_smoke" / "classifier.pt"
STEPS = 60 if QUICK else 4000
NSAMP = 200 if QUICK else 2000


def _torch(seed, threads):
    import torch

    import cmex  # noqa: F401  (puts lab2 / lab3 on sys.path)

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    return torch


def _evaluator(torch):
    from cmex.imgdata import mnist
    from lab3.evaluate import Evaluator

    xtr, ytr = mnist(True)
    xte, yte = mnist(False)
    return Evaluator(xtr, ytr, xte, yte, CKPT / "classifier.pt", "cpu"), (xtr, ytr, xte, yte)


def _fm_loss(torch, model, x, cond, g):
    t = torch.rand(len(x), generator=g)
    tt = t.view(-1, *([1] * (x.dim() - 1)))
    e = torch.randn(x.shape, generator=g)
    return ((model(tt * x + (1 - tt) * e, t, *cond) - (x - e)) ** 2).mean()


def _euler(torch, model, x, cond, steps):
    ts = torch.linspace(0, 1, steps + 1)
    with torch.no_grad():
        for i in range(steps):
            x = x + (ts[i + 1] - ts[i]) * model(x, ts[i].expand(len(x)), *cond)
    return x


EMA = 0.9 if QUICK else 0.999
LONG = 60 if QUICK else 10000   # text, video and the LoRA base: 4000 steps left them far from converged
EMA_LONG = 0.9 if QUICK else 0.998


def _train(torch, model, loss_fn, steps, lr=5e-4, ema=EMA_LONG):
    from lab3.flow import train

    hist = train(model, loss_fn, steps, lr=lr, warmup=min(300, steps // 4), ema_decay=ema, log_every=max(1, steps // 20))
    return hist["ema"].model if hist["ema"] is not None else model, hist


# --------------------------------------------------------------------------- phase 0


def run_encoder(job):
    torch = _torch(job["seed"], job["threads"])
    from cmex.imgdata import mnist
    from lab3.evaluate import features, train_classifier

    xtr, ytr = mnist(True)
    xte, yte = mnist(False)
    net = train_classifier(xtr[: 2000 if QUICK else None], ytr[: 2000 if QUICK else None], "cpu",
                           epochs=1 if QUICK else 8, seed=1)
    torch.save(net.state_dict(), CKPT / "repa_encoder.pt")
    lo, _ = features(net, xte, "cpu")
    from lab3.evaluate import Classifier

    ev = Classifier()
    ev.load_state_dict(torch.load(CKPT / "classifier.pt"))
    lo2, _ = features(ev.eval(), xte, "cpu")
    return {"encoder_test_acc": float((lo.argmax(1) == yte).float().mean()),
            "eval_classifier_test_acc": float((lo2.argmax(1) == yte).float().mean())}


def run_clip(job):
    torch = _torch(job["seed"], job["threads"])
    from cmex.clip import ToyCLIP
    from cmex.imgdata import canvases, mnist

    xtr, ytr = mnist(True)
    xte, yte = mnist(False)
    g = torch.Generator().manual_seed(job["seed"])
    m = ToyCLIP(job["kind"])
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    steps = 60 if QUICK else 2500
    for _ in range(steps):
        x, txt = canvases(xtr, ytr, 256, g)
        loss = m.loss(x, txt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    torch.save(m.state_dict(), CKPT / f"clip_{job['kind']}.pt")
    ge = torch.Generator().manual_seed(99)
    x, txt = canvases(xte, yte, 2000, ge)
    allcap = torch.tensor([[a, b] for a in range(10) for b in range(10)])
    with torch.no_grad():
        zi = m.img(x)
        zt = m.txt(allcap)
        pred = allcap[(zi @ zt.T).argmax(1)]
    diff = txt[:, 0] != txt[:, 1]
    s_true, s_swap = m.score(x, txt), m.score(x, txt.flip(1))
    return {"zero_shot_ordered": float((pred == txt).all(1).float().mean()),
            "zero_shot_set": float(((pred.sort(1).values == txt.sort(1).values).all(1)).float().mean()),
            "swap_win": float((s_true[diff] > s_swap[diff] + 1e-4).float().mean()),
            "swap_tie": float(((s_true[diff] - s_swap[diff]).abs() <= 1e-4).float().mean()),
            "score_true": float(s_true.mean()), "score_swapped": float(s_swap[diff].mean())}


# --------------------------------------------------------------------------- phase 1


def _halves_metrics(torch, ev, x, cap):
    from lab3.evaluate import features, frechet, gaussian_stats

    lo_l, f_l = features(ev.net, x[..., :32], "cpu")
    lo_r, f_r = features(ev.net, x[..., 32:], "cpu")
    pl, pr = lo_l.argmax(1), lo_r.argmax(1)
    a, b = cap[:, 0], cap[:, 1]
    diff = a != b
    return {"left_acc": float((pl == a).float().mean()), "right_acc": float((pr == b).float().mean()),
            "ordered_acc": float(((pl == a) & (pr == b))[diff].float().mean()),
            "set_acc": float((((pl == a) & (pr == b)) | ((pl == b) & (pr == a)))[diff].float().mean()),
            "swap_rate": float(((pl == b) & (pr == a))[diff].float().mean()),
            "fd_halves": frechet(*gaussian_stats(torch.cat([f_l, f_r])), ev.mu_tr, ev.s_tr)}


def run_text(job):
    torch = _torch(job["seed"], job["threads"])
    from cmex import nets
    from cmex.imgdata import canvases

    ev, (xtr, ytr, xte, yte) = _evaluator(torch)
    g = torch.Generator().manual_seed(job["seed"])
    model = nets.TextDiT(job["variant"])

    def loss():
        x, cap = canvases(xtr, ytr, 128, g)
        return _fm_loss(torch, model, x, (cap,), g)

    t0 = time.perf_counter()
    net, hist = _train(torch, model, loss, LONG)
    train_s = time.perf_counter() - t0
    ge = torch.Generator().manual_seed(5)
    cap = torch.randint(0, 10, (NSAMP, 2), generator=ge)
    t1 = time.perf_counter()
    xs = _euler_batched(torch, net, (1, 32, 64), [cap])
    out = {"params": nets.n_params(model), "train_seconds": train_s, "sample_seconds": time.perf_counter() - t1,
           "loss": hist["loss"], **_halves_metrics(torch, ev, xs, cap)}
    xr, capr = canvases(xte, yte, NSAMP, ge)
    out["real"] = _halves_metrics(torch, ev, xr, capr)
    torch.save({"x": xs, "cap": cap}, CKPT / f"text_{job['variant']}_seed{job['seed']}_samples.pt")
    if job["seed"] == 0:
        demo = torch.tensor([[3, 7], [7, 3], [1, 8], [8, 1], [0, 5], [5, 0], [2, 9], [9, 2]])
        out["demo_cap"] = demo.tolist()
        out["demo"] = _euler_batched(torch, net, (1, 32, 64), [demo], seed=77)[:, 0].tolist()
    return out


def _euler_batched(torch, net, shape, cond, steps=32, batch=250, seed=1234):
    g = torch.Generator().manual_seed(seed)
    out = []
    n = len(cond[0])
    for i in range(0, n, batch):
        cb = [c[i:i + batch] for c in cond]
        x0 = torch.randn((len(cb[0]), *shape), generator=g)
        out.append(_euler(torch, net, x0, cb, steps))
    return torch.cat(out)


def _video_metrics(torch, ev, v, y, d):
    from cmex.imgdata import DIRS, STEP, estimate_motion, warp_error
    from lab3.evaluate import features, frechet, gaussian_stats

    b, T = v.shape[:2]
    lo, f = features(ev.net, v.flatten(0, 1), "cpu")
    pred = lo.argmax(1).view(b, T)
    mot = estimate_motion(v)
    want = (STEP * DIRS[d])[:, None, :].expand_as(mot)
    return {"frame_acc": float((pred == y[:, None]).float().mean()),
            "identity_consistent": float((pred == pred[:, :1]).all(1).float().mean()),
            "motion_acc": float((mot == want).all(-1).all(1).float().mean()),
            "warp_error": float(warp_error(v, d).mean()),
            "fd_frames": frechet(*gaussian_stats(f), ev.mu_tr, ev.s_tr)}


def run_video(job):
    torch = _torch(job["seed"], job["threads"])
    from cmex import nets
    from cmex.imgdata import clips

    ev, (xtr, ytr, xte, yte) = _evaluator(torch)
    g = torch.Generator().manual_seed(job["seed"])
    model = nets.VideoDiT(job["variant"])

    def loss():
        v, y, d = clips(xtr, ytr, 64, g)
        return _fm_loss(torch, model, v, (y, d), g)

    t0 = time.perf_counter()
    net, hist = _train(torch, model, loss, LONG)
    train_s = time.perf_counter() - t0
    ge = torch.Generator().manual_seed(6)
    n = NSAMP // 2
    y = torch.randint(0, 10, (n,), generator=ge)
    d = torch.arange(n) % 4
    vs = _euler_batched(torch, net, (4, 1, 32, 32), [y, d])
    vr, yr, dr = clips(xte, yte, n, ge)
    out = {"params": nets.n_params(model), "train_seconds": train_s, "loss": hist["loss"],
           **_video_metrics(torch, ev, vs, y, d), "real": _video_metrics(torch, ev, vr, yr, dr)}
    if job["seed"] == 0:
        out["demo"] = vs[:8, :, 0].tolist()
        out["demo_y"], out["demo_d"] = y[:8].tolist(), d[:8].tolist()
    return out


def _class_eval(torch, ev, net, labels, null=10, w=1.0):
    from lab3.flow import CFGField

    field = CFGField(net, w, null)
    xs = _euler_batched(torch, field, (1, 32, 32), [labels])
    return ev(xs, labels), xs


def run_repa(job):
    torch = _torch(job["seed"], job["threads"])
    import torch.nn.functional as F
    from lab3.evaluate import Classifier
    from lab3.flow import drop_labels
    from lab3.models import MLP, DiffusionTransformerFlowModel

    ev, (xtr, ytr, xte, yte) = _evaluator(torch)
    g = torch.Generator().manual_seed(job["seed"])
    model = DiffusionTransformerFlowModel(img_size=32, patch_size=8, num_layers=6, dim=128, heads=4)
    enc = Classifier()
    enc.load_state_dict(torch.load(CKPT / ("classifier.pt" if job["target"] == "evaluator" else "repa_encoder.pt")))
    enc = enc.body[:13].eval().requires_grad_(False)  # (b, 128, 4, 4): one feature per 8x8 patch
    proj = MLP([128, 256, 128])
    model.repa_proj = proj  # registered so the optimiser and EMA see it
    lam = job["lam"]
    labels = torch.arange(NSAMP) % 10
    curve = []

    def hidden_forward(x, t, y):
        c = model.time_embedder(t.reshape(-1)) + model.y_embedder(y)
        h = model.patchifier(x)
        if model.dit.pos is not None:
            h = h + model.dit.pos
        mid = None
        for i, layer in enumerate(model.dit.layers):
            h = layer(h, c)
            if i == 1:
                mid = h
        return model.depatchifier(h), mid

    def loss():
        idx = torch.randint(0, len(xtr), (128,), generator=g)
        z, y = xtr[idx], drop_labels(ytr[idx], 0.1, 10, g)
        t = torch.rand(128, generator=g)
        tt = t.view(-1, 1, 1, 1)
        e = torch.randn(z.shape, generator=g)
        u, mid = hidden_forward(tt * z + (1 - tt) * e, t, y)
        fm = ((u - (z - e)) ** 2).mean()
        if not lam:
            return fm
        with torch.no_grad():
            target = enc(z).flatten(2).transpose(1, 2)  # b 16 128
        align = F.cosine_similarity(proj(mid), target, dim=-1).mean()
        return fm - lam * align

    checkpoints = {STEPS // 4, STEPS // 2, STEPS}

    def callback(step, net, ema):
        if step in checkpoints:
            m, _ = _class_eval(torch, ev, ema.model, labels)
            curve.append({"step": step, **m})

    from lab3.flow import train

    t0 = time.perf_counter()
    hist = train(model, loss, STEPS, lr=5e-4, warmup=min(300, STEPS // 4), ema_decay=EMA,
                 log_every=max(1, STEPS // 20), callback=callback)
    return {"curve": curve, "loss": hist["loss"], "train_seconds": time.perf_counter() - t0,
            "fd_floor_n": _fd_floor(torch, ev, xte, NSAMP)}


def _fd_floor(torch, ev, xte, n):
    from lab3.evaluate import features, frechet, gaussian_stats

    _, f = features(ev.net, xte[:n], "cpu")
    return frechet(*gaussian_stats(f), ev.mu_tr, ev.s_tr)


def run_lora_base(job):
    torch = _torch(job["seed"], job["threads"])
    from lab3.flow import cfg_loss
    from lab3.models import DiffusionTransformerFlowModel

    ev, (xtr, ytr, xte, yte) = _evaluator(torch)
    keep = ytr != 9
    x08, y08 = xtr[keep], ytr[keep]
    g = torch.Generator().manual_seed(job["seed"])
    model = DiffusionTransformerFlowModel(img_size=32, patch_size=8, num_layers=6, dim=128, heads=4)

    def loss():
        idx = torch.randint(0, len(x08), (128,), generator=g)
        return cfg_loss(model, x08[idx], y08[idx], 0.1, 10, g=g)

    net, hist = _train(torch, model, loss, LONG)
    torch.save(net.state_dict(), CKPT / "lora_base.pt")
    prior_labels = torch.arange(NSAMP * 2) % 9
    _, prior = _class_eval(torch, ev, net, prior_labels)
    torch.save({"x": prior, "y": prior_labels}, CKPT / "lora_prior.pt")
    return {"loss": hist["loss"], **_lora_eval(torch, ev, net, xtr, ytr, xte, yte)}


def _subject(torch, xtr, ytr, k=16):
    idx = torch.nonzero(ytr == 9).squeeze(1)
    pick = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))[:k]]
    return xtr[pick]


def _lora_eval(torch, ev, net, xtr, ytr, xte, yte):
    from lab3.evaluate import features, frechet, gaussian_stats

    subj = _subject(torch, xtr, ytr).flatten(1)
    n9 = NSAMP // 4
    _, x9 = _class_eval(torch, ev, net, torch.full((n9,), 9))
    lo9, f9 = features(ev.net, x9, "cpu")
    real9 = xte[yte == 9][:n9]
    _, fr9 = features(ev.net, real9, "cpu")
    nn = lambda q: torch.cdist(q.flatten(1), subj).min(1).values.median().item()
    pair = lambda f: torch.pdist(f).mean().item()
    labels08 = torch.arange(NSAMP) % 9
    _, x08 = _class_eval(torch, ev, net, labels08)
    lo08, f08 = features(ev.net, x08, "cpu")
    _, ftr = features(ev.net, xtr[ytr != 9][:20000], "cpu")
    return {"acc9": float((lo9.argmax(1) == 9).float().mean()),
            "copy_ratio9": nn(x9) / nn(real9), "div9": pair(f9) / pair(fr9),
            "acc08": float((lo08.argmax(1) == labels08).float().mean()),
            "fd08": frechet(*gaussian_stats(f08), *gaussian_stats(ftr))}


# --------------------------------------------------------------------------- phase 2


def run_lora_ft(job):
    torch = _torch(job["seed"], job["threads"])
    from cmex.lora import add_lora
    from lab3.models import DiffusionTransformerFlowModel

    ev, (xtr, ytr, xte, yte) = _evaluator(torch)
    net = DiffusionTransformerFlowModel(img_size=32, patch_size=8, num_layers=6, dim=128, heads=4)
    net.load_state_dict(torch.load(CKPT / "lora_base.pt"))
    if job["mode"] == "full":
        params = list(net.parameters())
        lr = 1e-4
    else:
        params = add_lora(net, job["rank"])
        net.y_embedder.requires_grad_(True)
        params.append(net.y_embedder.weight)
        lr = 1e-3
    trainable = sum(p.numel() for p in params)
    subj = _subject(torch, xtr, ytr)
    prior = torch.load(CKPT / "lora_prior.pt")
    g = torch.Generator().manual_seed(job["seed"])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    net.train()
    for _ in range(60 if QUICK else 800):
        i = torch.randint(0, len(subj), (32 if job["prior"] else 64,), generator=g)
        x, y = subj[i], torch.full((len(i),), 9)
        if job["prior"]:
            j = torch.randint(0, len(prior["x"]), (32,), generator=g)
            x, y = torch.cat([x, prior["x"][j]]), torch.cat([y, prior["y"][j]])
        loss = _fm_loss(torch, net, x, (y,), g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    return {"trainable": trainable, **_lora_eval(torch, ev, net, xtr, ytr, xte, yte)}


def run_clipscore(job):
    torch = _torch(job["seed"], job["threads"])
    from cmex.clip import ToyCLIP

    out = {}
    for kind in ("bow", "order"):
        m = ToyCLIP(kind)
        m.load_state_dict(torch.load(CKPT / f"clip_{kind}.pt"))
        m.eval()
        for p in sorted(CKPT.glob("text_*_samples.pt")):
            d = torch.load(p)
            diff = d["cap"][:, 0] != d["cap"][:, 1]
            s, s_sw = m.score(d["x"], d["cap"]), m.score(d["x"], d["cap"].flip(1))
            out.setdefault(p.stem.replace("_samples", ""), {})[kind] = {
                "clipscore": float(s.mean()), "clipscore_swapped": float(s_sw[diff].mean()),
                "prefers_true": float((s[diff] > s_sw[diff] + 1e-4).float().mean())}
    return {"scores": out}


# --------------------------------------------------------------------------- jobs


def phases(threads):
    base = {"threads": threads}
    p0 = [dict(base, family="encoder", seed=1, name="repa_encoder")]
    p0 += [dict(base, family="clip", kind=k, seed=0, name=f"clip_{k}") for k in ("bow", "order")]
    p1 = [dict(base, family="lora_base", seed=0, name="lora_base")]
    p1 += [dict(base, family="text", variant=v, seed=s, name=f"text_{v}_seed{s}")
           for v in ("joint", "xattn", "concat", "bow") for s in (0, 1)]
    p1 += [dict(base, family="video", variant=v, seed=0, name=f"video_{v}_seed0") for v in ("joint", "factorized", "frame")]
    p1 += [dict(base, family="repa", target=tg, lam=lam, seed=s, name=f"repa_{tg}_l{lam}_seed{s}")
           for (tg, lam, seeds) in (("encoder", 0.0, (0, 1)), ("encoder", 0.5, (0, 1)), ("evaluator", 0.5, (0,)))
           for s in seeds]
    p2 = [dict(base, family="clipscore", seed=0, name="clipscore")]
    p2 += [dict(base, family="lora_ft", mode=m, rank=r, prior=pr, seed=0, name=f"lora_{m}{r or ''}_prior{int(pr)}")
           for (m, r) in (("full", 0), ("lora", 4), ("lora", 1)) for pr in (False, True)]
    return [p0, p1, p2]


RUNNERS = {"encoder": run_encoder, "clip": run_clip, "text": run_text, "video": run_video, "repa": run_repa,
           "lora_base": run_lora_base, "lora_ft": run_lora_ft, "clipscore": run_clipscore}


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
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--only", default="", help="comma-separated families")
    ap.add_argument("--phase", default="0,1,2")
    ap.add_argument("--skip", default="", help="comma-separated job names to leave out")
    args = ap.parse_args()
    CKPT.mkdir(exist_ok=True)
    if not (CKPT / "classifier.pt").exists():
        shutil.copy(EVAL_CLS, CKPT / "classifier.pt")
    keep = set(args.only.split(",")) if args.only else None
    t0 = time.perf_counter()
    for i, todo in enumerate(phases(args.threads)):
        if str(i) not in args.phase.split(","):
            continue
        skip = set(args.skip.split(","))
        todo = [j for j in todo if (keep is None or j["family"] in keep) and j["name"] not in skip]
        if not todo:
            continue
        print(f"phase {i}: {len(todo)} jobs", flush=True)
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(execute, j) for j in todo]
            for k, f in enumerate(as_completed(futures), 1):
                name, s = f.result()
                print(f"[{k:3d}/{len(todo)}] {name:32s} {s:7.1f}s  (total {time.perf_counter() - t0:.0f}s)", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
