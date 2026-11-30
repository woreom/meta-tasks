import math

import pytest
import torch
import torch.nn.functional as F

from interface_test import models as M
from interface_test import objectives as O


@pytest.fixture
def enc():
    return M.build_encoder("test", seed=0)


def _x(n=4):
    return torch.rand(n, 3, 96, 96)


def test_rec_sum_is_the_paper_norm_and_exactly_27648_times_the_mean(enc):
    x = _x()
    mean, summ = O.build("rec_mean", enc, 96, 64, seed=0), O.build("rec_sum", enc, 96, 64, seed=0)
    h = enc(x)
    a, b = mean.loss(enc, h, x, None, None), summ.loss(enc, h, x, None, None)
    assert float(b / a) == pytest.approx(3 * 96 * 96, rel=1e-4)
    rec = mean.head(h)
    assert float(b) == pytest.approx(float(((rec - x) ** 2).flatten(1).sum(1).mean()), rel=1e-4)


def test_decoder_output_matches_image_shape_and_range(enc):
    o = O.build("rec_mean", enc, 96, 64, seed=0)
    r = o.head(enc(_x()))
    assert r.shape == (4, 3, 96, 96) and 0 <= float(r.min()) and float(r.max()) <= 1


def test_rotation_labels_match_the_actual_rotation():
    x = _x(64)
    xr, r = O.rotate_batch(x, torch.Generator().manual_seed(0))
    assert set(r.tolist()) == {0, 1, 2, 3}
    for i in range(64):
        assert torch.equal(xr[i], torch.rot90(x[i], int(r[i]), (1, 2)))


def test_arcface_adds_the_margin_to_the_true_class_only():
    head = O.ArcFaceHead(8, 5, s=30.0, m=0.5)
    z = torch.randn(6, 8)
    y = torch.tensor([0, 1, 2, 3, 4, 0])
    logits = head(z, y)
    cos = F.linear(F.normalize(z), F.normalize(head.weight))
    for i in range(6):
        for c in range(5):
            th = math.acos(float(cos[i, c]))
            if c == int(y[i]) and th + 0.5 <= math.pi:
                want = 30 * math.cos(th + 0.5)
            elif c == int(y[i]):
                want = 30 * (float(cos[i, c]) - math.sin(math.pi - 0.5) * 0.5)
            else:
                want = 30 * float(cos[i, c])
            assert float(logits[i, c]) == pytest.approx(want, abs=1e-2)


def test_arcface_gradient_is_finite_at_the_extremes():
    head = O.ArcFaceHead(4, 3)
    z = head.weight.detach().clone().requires_grad_(True)  # cosine exactly 1
    F.cross_entropy(head(z, torch.tensor([0, 1, 2])), torch.tensor([0, 1, 2])).backward()
    assert torch.isfinite(z.grad).all()


@pytest.mark.parametrize("name", ["rec_mean", "rec_sum", "rotation", "arcface"])
def test_gradient_reaches_encoder_and_head(enc, name):
    o = O.build(name, enc, 96, 64, seed=0)
    x = _x(8)
    loss = o.loss(enc, enc(x), x, torch.arange(8), torch.Generator().manual_seed(0))
    g = torch.autograd.grad(loss, list(enc.parameters()) + list(o.head.parameters()), allow_unused=True)
    n = len(list(enc.parameters()))
    assert sum(float(v.abs().sum()) for v in g[:n] if v is not None) > 0
    assert all(v is not None for v in g[n:]) and sum(float(v.abs().sum()) for v in g[n:]) > 0


def test_rotation_pass_leaves_running_statistics_untouched(enc):
    o = O.build("rotation", enc, 96, 64, seed=0)
    enc.train()
    x = _x(8)
    h = enc(x)
    before = {k: v.clone() for k, v in enc.state_dict().items() if "running" in k or "num_batches" in k}
    o.loss(enc, h, x, None, torch.Generator().manual_seed(0))
    after = enc.state_dict()
    assert before and all(torch.equal(v, after[k]) for k, v in before.items())
    # and the module is restored: an ordinary forward does update them again
    enc(x)
    assert any(not torch.equal(v, enc.state_dict()[k]) for k, v in before.items())


def test_head_initialisation_depends_on_seed_only(enc):
    a = O.build("rec_mean", enc, 96, 64, seed=3).head.state_dict()
    torch.rand(100)
    b = O.build("rec_sum", enc, 96, 64, seed=3).head.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
