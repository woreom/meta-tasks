"""The heart of the experiment: the only thing that differs between arms is how J_M is attached."""
import copy
import math

import pytest
import torch
import torch.nn.functional as F

from interface_test import attach as A
from interface_test import learners as L
from interface_test import models as M
from interface_test import objectives as O

KAPPA = (1 - 0.9) / math.sqrt((1 - 0.999) * (1 - 0.9 ** 2 / 0.999))  # 7.27


def _setup(obj, attach, w=None, lam=1e-6, alpha=1e-4, head_lr=1e-4, seed=0, scale=1.0, eps=1e-8, double=False):
    enc = M.build_encoder("test", seed=seed)
    o = O.build(obj, enc, 96, 64, seed=seed) if obj != "none" else None
    if o is not None:
        o.scale = scale
    if double:
        enc.double()
        o.head.double()
    st = A.Trainer(enc, L.PN(), o, attach=attach, w=w, alpha=alpha, lam=lam, head_lr=head_lr, way=2, shot=1, eps_aux=eps)
    return enc, o, st


def _batch(n=8, seed=0, double=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 3, 96, 96, generator=g)
    return (x.double() if double else x), torch.arange(n) % 2, torch.arange(2).repeat_interleave(n // 2 - 1)


def _theta(enc):
    return torch.cat([p.detach().flatten() for p in enc.parameters()])


def test_kappa():
    assert KAPPA == pytest.approx(7.27, abs=0.01)


@pytest.mark.parametrize("obj", ["rec_mean", "rotation", "arcface"])
def test_slot_step_is_learner_step_plus_bounded_aux_step(obj):
    enc0, _, base = _setup("none", "none")
    enc1, _, slot = _setup(obj, "slot")
    for k in range(5):
        x, yb, yq = _batch(seed=k)
        if k == 0:
            t0 = _theta(enc1)
            base.step(x, yb, yq, torch.Generator().manual_seed(k))
            slot.step(x, yb, yq, torch.Generator().manual_seed(k))
            # same iterate: first step = baseline step + aux displacement bounded by kappa*lambda
            diff = (_theta(enc1) - _theta(enc0)).abs().max()
            assert 0 < float(diff) <= KAPPA * 1e-6 + 1e-7
            assert not torch.equal(_theta(enc1), t0)
        else:
            slot.step(x, yb, yq, torch.Generator().manual_seed(k))


def test_aux_displacement_bound_holds_for_huge_loss():
    enc, o, st = _setup("rec_sum", "slot", scale=1e4)
    for k in range(10):
        x, yb, yq = _batch(seed=k)
        d = st.step(x, yb, yq, torch.Generator().manual_seed(k), diagnostics=True)
        assert d["aux_step_max"] <= KAPPA * 1e-6 * 1.01


def test_rescaling_the_loss_does_not_change_the_slot_but_changes_the_sum():
    # float64, eps -> 0: the slot is exactly scale free, the sum is not
    def run(attach, scale, w=None):
        enc, o, st = _setup("rec_mean", attach, w=w, scale=scale, eps=1e-300, double=True)
        for k in range(3):
            x, yb, yq = _batch(seed=k, double=True)
            st.step(x, yb, yq, torch.Generator().manual_seed(k))
        return _theta(enc)
    assert float((run("slot", 1.0) - run("slot", 2.0 ** 14)).abs().max()) < 1e-10
    assert float((run("sum", 1.0, 1.0) - run("sum", 2.0 ** 14, 1.0)).abs().max()) > 1e-6


def test_rescaling_equals_rescaling_epsilon():
    def run(scale, eps):
        enc, o, st = _setup("rec_mean", "slot", scale=scale, eps=eps, double=True)
        for k in range(3):
            x, yb, yq = _batch(seed=k, double=True)
            st.step(x, yb, yq, torch.Generator().manual_seed(k))
        return _theta(enc)
    assert float((run(2.0 ** 10, 1e-8) - run(1.0, 1e-8 / 2.0 ** 10)).abs().max()) < 1e-12


def test_sum_uses_the_gradient_of_the_weighted_sum():
    w = 0.37
    enc, o, st = _setup("arcface", "sum", w=w)
    ref = copy.deepcopy(enc)
    x, yb, yq = _batch()
    ref.train()
    z = ref(x).flatten(1)
    loss = F.cross_entropy(L.PN().logits(z, 2, 1), yq) + w * F.cross_entropy(o.head(z, yb), yb)
    want = torch.autograd.grad(loss, list(ref.parameters()))
    got = st.gradients(x, yb, yq, torch.Generator().manual_seed(0))["theta"]
    for a, b in zip(got, want):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-3)


def test_head_gets_the_same_gradient_in_slot_and_sum():
    for w in (0.01, 1.0):
        _, _, s1 = _setup("rec_mean", "slot")
        _, _, s2 = _setup("rec_mean", "sum", w=w)
        x, yb, yq = _batch()
        a = s1.gradients(x, yb, yq, torch.Generator().manual_seed(0))["phi"]
        b = s2.gradients(x, yb, yq, torch.Generator().manual_seed(0))["phi"]
        for u, v in zip(a, b):
            assert torch.allclose(u, v, rtol=1e-3, atol=1e-7)


def test_learner_gradient_in_slot_is_the_baseline_gradient():
    _, _, b = _setup("none", "none")
    _, _, s = _setup("rec_sum", "slot")
    x, yb, yq = _batch()
    for u, v in zip(b.gradients(x, yb, yq, None)["theta"], s.gradients(x, yb, yq, None)["theta"]):
        assert torch.equal(u, v)


def test_bn_running_statistics_are_those_of_the_baseline_pass():
    x, yb, yq = _batch()
    stats = []
    for obj, att, w in [("none", "none", None), ("rec_mean", "slot", None), ("rotation", "slot", None),
                        ("rotation", "sum", 1.0), ("arcface", "sum", 1.0)]:
        enc, _, st = _setup(obj, att, w=w)
        st.step(x, yb, yq, torch.Generator().manual_seed(0))
        stats.append({k: v.clone() for k, v in enc.state_dict().items() if "running" in k})
    for s in stats[1:]:
        for k, v in stats[0].items():
            assert torch.allclose(s[k], v, rtol=1e-5)


def test_head_moves_and_encoder_is_shared_with_baseline_init():
    enc0, _, _ = _setup("none", "none")
    enc1, o, st = _setup("rotation", "slot")
    assert torch.equal(_theta(enc0), _theta(enc1))
    before = [p.detach().clone() for p in o.head.parameters()]
    x, yb, yq = _batch()
    st.step(x, yb, yq, torch.Generator().manual_seed(0))
    assert all(not torch.equal(a, b) for a, b in zip(before, o.head.parameters()))


def test_no_weight_decay_anywhere():
    for obj, att, w in [("rec_mean", "slot", None), ("rec_mean", "sum", 1.0), ("none", "none", None)]:
        _, _, st = _setup(obj, att, w=w)
        for opt in st.optimizers():
            assert all(g["weight_decay"] == 0 for g in opt.param_groups)


def test_ridge_parameters_are_trained_by_the_learner_only():
    enc = M.build_encoder("test", seed=0)
    r = L.Ridge()
    o = O.build("rec_mean", enc, 96, 64, seed=0)
    st = A.Trainer(enc, r, o, attach="slot", w=None, alpha=1e-4, lam=1e-6, head_lr=1e-4, way=2, shot=1)
    before = [p.detach().clone() for p in r.parameters()]
    x, yb, yq = _batch()
    st.step(x, yb, yq, torch.Generator().manual_seed(0))
    assert any(not torch.equal(a, b) for a, b in zip(before, r.parameters()))
    ids = {id(p) for g in st.opt_aux.param_groups for p in g["params"]}
    assert not ids & {id(p) for p in r.parameters()}
