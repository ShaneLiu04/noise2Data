"""Post-hoc evaluations of the trained main pixel DiT (no training; GPU, ~5 min).

1. Guidance interval (Kynkaanniemi et al. 2024): w only for t in [lo, hi), w=1 elsewhere.
2. Nearest training neighbours of w=3 samples (visual memorisation check).

    python posthoc.py   ->  artifacts/raw/posthoc.json, artifacts/grids/main/nn_pairs.png
"""

from __future__ import annotations

import json

import torch

from gmm_experiments import INTERVALS, IntervalCFG
from lab3.flow import CFGField, sample_batched
from lab3.models import DiffusionTransformerFlowModel
from run_experiments import CKPT, GRIDS, RAW, _evaluator, _save_grid, _setup


def main():
    torch_, dev = _setup(0)
    ck = torch.load(CKPT / "main.pt", map_location=dev)
    c = ck["cfg"]
    net = DiffusionTransformerFlowModel(32, c["patch"], c["layers"], 1, c["dim"], c["heads"], 10, 11).to(dev)
    net.load_state_dict(ck["ema"])
    net.eval()
    ev, (xtr, ytr, _, _) = _evaluator(dev)
    y = torch.arange(10).repeat_interleave(500)

    def run(field):
        g = torch.Generator().manual_seed(123)
        x = sample_batched(field, (1, 32, 32), y, 50, g, batch=2500, device=dev)
        return x, ev(x, y)

    out = {"intervals": []}
    _, out["w1"] = run(CFGField(net, 1.0, 10))
    for w in (3.0, 5.0):
        for lo, hi in INTERVALS:
            _, m = run(IntervalCFG(net, w, lo, hi, 10))
            out["intervals"].append(dict(w=w, lo=lo, hi=hi, **m))
            print(w, lo, hi, {k: round(v, 3) for k, v in m.items()}, flush=True)

    x3, _ = run(CFGField(net, 3.0, 10))
    pick = torch.cat([torch.arange(k * 500, k * 500 + 2) for k in range(10)])
    q = x3[pick].flatten(1).to(dev)
    d = torch.cdist(q, xtr.flatten(1).to(dev))
    nn_idx = d.argmin(1).cpu()
    pairs = torch.stack([x3[pick], xtr[nn_idx]], 1).flatten(0, 1)   # sample, neighbour, sample, neighbour ...
    _save_grid(torch, pairs, GRIDS / "main" / "nn_pairs.png", nrow=10)
    out["nn_dist"] = d.min(1).values.cpu().tolist()
    (RAW / "posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
