import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cmex import LAB2, clip, distill, imgdata, lora, nets, prefs, toy2d  # noqa: E402
from lab3.models import DiffusionTransformerFlowModel  # noqa: E402

torch.set_num_threads(1)


def test_lora_starts_identical_and_trains_only_adapters():
    torch.manual_seed(0)
    m = DiffusionTransformerFlowModel(img_size=32, patch_size=8, num_layers=2, dim=32, heads=4)
    for p in m.parameters():  # make the base non-trivial (adaLN-Zero starts as identity)
        p.data.normal_(0, 0.05)
    x, t, y = torch.randn(3, 1, 32, 32), torch.rand(3), torch.tensor([1, 2, 3])
    before = m(x, t, y)
    params = lora.add_lora(m, r=2)
    assert torch.allclose(m(x, t, y), before, atol=1e-6)
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert trainable == sum(p.numel() for p in params) > 0


def test_bag_of_words_conditioning_is_order_blind_and_concat_is_not():
    torch.manual_seed(0)
    x, t = torch.randn(2, 1, 32, 64), torch.rand(2)
    txt, swapped = torch.tensor([[3, 7], [1, 2]]), torch.tensor([[7, 3], [2, 1]])
    for variant, blind in (("bow", True), ("concat", False), ("xattn", False), ("joint", False)):
        m = nets.TextDiT(variant, depth=1, dim=32)
        for p in m.parameters():
            p.data.normal_(0, 0.1)
        same = torch.allclose(m(x, t, txt), m(x, t, swapped), atol=1e-5)
        assert same == blind, variant


def test_frame_video_model_never_mixes_frames():
    torch.manual_seed(0)
    x = torch.randn(1, 4, 1, 32, 32)
    x2 = x.clone()
    x2[:, 1] += 1.0
    args = (torch.rand(1), torch.tensor([3]), torch.tensor([1]))
    for variant, independent in (("frame", True), ("joint", False), ("factorized", False)):
        m = nets.VideoDiT(variant, depth=2, dim=32)
        for p in m.parameters():
            p.data.normal_(0, 0.1)
        same0 = torch.allclose(m(x, *args)[:, 0], m(x2, *args)[:, 0], atol=1e-5)
        assert same0 == independent, variant


def test_consistency_boundary_at_data_end():
    f = distill.Consistency(toy2d.core.MLPField(2, (8,)))
    x = torch.randn(5, 2)
    assert torch.allclose(f(x, torch.ones(5, 1)), x)


def test_dpo_loss_is_log2_at_reference():
    ref = toy2d.core.MLPField(2, (8,))
    _, source, _ = toy2d.setting()
    g = torch.Generator().manual_seed(0)
    xw, xl = torch.randn(16, 2), torch.randn(16, 2)
    loss = prefs.dpo_loss(toy2d.clone(ref), ref, xw, xl, source, g, beta=5.0)
    assert loss.item() == pytest.approx(math.log(2), abs=1e-6)


def test_grpo_ratio_is_one_on_policy_and_sde_reduces_to_ode():
    torch.manual_seed(0)
    m = toy2d.core.MLPField(2, (8,))
    g = torch.Generator().manual_seed(0)
    xs = prefs.rollout(m, torch.randn(32, 2), 6, 0.7, g)
    lp1, _ = prefs.step_logp(m, xs, 6, 0.7)
    lp2, _ = prefs.step_logp(toy2d.clone(m), xs, 6, 0.7)
    assert torch.allclose(lp1, lp2)
    x, t = torch.randn(4, 2), torch.rand(4, 1)
    drift, sig = prefs.sde_coeffs(m, x, t, 0.0)
    assert torch.allclose(drift, m(x, t)) and torch.all(sig == 0)


def test_tilted_target_moves_reward_up_as_beta_shrinks():
    r = [toy2d.reward(toy2d.tilted_samples(b, 4000, pool=100_000)).mean().item() for b in (100.0, 1.0, 0.25)]
    assert abs(r[0]) < 0.1 and r[0] < r[1] < r[2]
    x = toy2d.tilted_samples(0.25, 2000, pool=100_000)
    assert toy2d.core.Checkerboard().inside(x).all()


def test_time_grids_are_increasing_from_noise_to_data():
    sys.path.insert(0, str(LAB2))
    from run_experiments import GRIDS, time_grid

    for kind in GRIDS:
        ts = time_grid(kind, 8)
        assert len(ts) == 9 and abs(ts[0].item()) < 1e-6 and abs(ts[-1].item() - 1) < 1e-6
        assert torch.all(ts[1:] > ts[:-1]), kind


def test_shift_and_motion_estimate_recover_the_requested_motion():
    g = torch.Generator().manual_seed(0)
    img = torch.full((1, 32, 32), imgdata.BG)
    img[:, 12:20, 14:18] = 2.0
    assert torch.equal(imgdata.shift(imgdata.shift(img, 2, -3), -2, 3)[:, 8:24, 8:24], img[:, 8:24, 8:24])
    x, y = torch.full((8, 1, 32, 32), imgdata.BG), torch.arange(8)
    x[:, :, 10:22, 12:20] = torch.rand(8, 1, 12, 8) * 2
    v, _, d = imgdata.clips(x, y, 8, g)
    est = imgdata.estimate_motion(v)
    want = (imgdata.STEP * imgdata.DIRS[d])[:, None, :].expand_as(est)
    assert (est == want).all(-1).float().mean() > 0.9
    assert imgdata.warp_error(v, d).max() < 1e-6


def test_bag_of_words_clip_scores_swapped_captions_identically():
    torch.manual_seed(0)
    m = clip.ToyCLIP("bow")
    x = torch.randn(4, 1, 32, 64)
    txt = torch.tensor([[3, 7], [1, 2], [0, 9], [5, 4]])
    assert torch.allclose(m.score(x, txt), m.score(x, txt.flip(1)))
