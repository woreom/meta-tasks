import torch
import torch.nn.functional as F

from interface_test import learners as L


def _episode(way=5, shot=5, q=15, d=32):
    return torch.randn(way * (shot + q), d, requires_grad=True), way, shot, q


def test_pn_logits_are_negative_squared_distances_over_sqrt_dim():
    # From random weights the raw 4608-d distances start at a loss of about 300. Adam's second moment then
    # suppresses the learner's step for thousands of episodes, in the weighted-sum rows also the auxiliary part.
    z, way, shot, q = _episode()
    out = L.PN().logits(z, way, shot)
    zs, zq = z[:way * shot].view(way, shot, -1), z[way * shot:]
    for i in (0, 10, 74):
        for k in range(way):
            want = -((zq[i] - zs[k].mean(0)) ** 2).sum() / z.shape[1] ** 0.5
            assert torch.allclose(out[i, k], want, rtol=1e-4)


def test_pn_returns_raw_logits_not_probabilities():
    z, way, shot, _ = _episode()
    out = L.PN().logits(z, way, shot)
    assert float(out.detach().max()) <= 0 and not torch.allclose(out.sum(1), torch.ones(len(out)))


def test_ridge_matches_the_normal_equations():
    z, way, shot, q = _episode()
    r = L.Ridge(lam=2.0, scale=1.0)
    out = r.logits(z, way, shot)
    zs, zq = z[:way * shot].detach(), z[way * shot:].detach()
    Y = F.one_hot(torch.arange(way).repeat_interleave(shot), way).float()
    W = torch.linalg.solve(zs.t() @ zs + 2.0 * torch.eye(zs.shape[1]), zs.t() @ Y)
    assert torch.allclose(out.detach(), zq @ W, atol=1e-3)


def test_ridge_parameters_are_learnable_and_pn_has_none():
    z, way, shot, q = _episode()
    r = L.Ridge()
    y = torch.arange(way).repeat_interleave(q)
    F.cross_entropy(r.logits(z, way, shot), y).backward()
    assert all(p.grad is not None and float(p.grad.abs()) > 0 for p in r.parameters())
    assert list(L.PN().parameters()) == []


def test_both_learners_solve_a_separable_episode():
    way, shot, q = 5, 5, 15
    centres = 5 * torch.eye(way, 16)
    lab = torch.cat([torch.arange(way).repeat_interleave(shot), torch.arange(way).repeat_interleave(q)])
    z = centres[lab] + 0.1 * torch.randn(len(lab), 16)
    y = torch.arange(way).repeat_interleave(q)
    for learner in (L.PN(), L.Ridge()):
        assert (learner.logits(z, way, shot).argmax(1) == y).float().mean() > 0.99


def test_pn_start_is_not_saturated():
    # unit-scale 4608-d features: the first loss must be of the order of log(5), not of hundreds
    z = 0.3 * torch.randn(100, 4608)
    y = torch.arange(5).repeat_interleave(15)
    assert float(F.cross_entropy(L.PN().logits(z, 5, 5), y)) < 5
