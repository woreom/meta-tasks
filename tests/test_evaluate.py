import math

import numpy as np
import torch

from interface_test import data as D
from interface_test import evaluate as E
from interface_test import learners as L
from interface_test import models as M


def test_confidence_interval_uses_sqrt_n():
    a = np.array([0.2, 0.4, 0.6, 0.8] * 250)
    m, ci = E.mean_ci(a)
    assert abs(m - 50.0) < 1e-9
    assert abs(ci - 100 * 1.96 * a.std(ddof=1) / math.sqrt(len(a))) < 1e-9


def test_perfect_and_chance_embeddings():
    ep = D.fixed_episodes(6, 24, 5, 5, 15, n=300, seed=1)
    good = torch.zeros(6, 24, 8)
    for c in range(6):
        good[c, :, c] = 10
    good += 0.01 * torch.randn_like(good)
    acc = E.episode_accuracies(good, ep, L.PN(), 5, 5)
    assert acc.shape == (300,) and acc.mean() == 1.0
    rnd = E.episode_accuracies(torch.randn(6, 24, 8), ep, L.PN(), 5, 5)
    assert 0.15 < rnd.mean() < 0.25


def test_batched_evaluation_equals_one_episode_at_a_time():
    z = torch.randn(6, 24, 16)
    ep = D.fixed_episodes(6, 24, 5, 5, 15, n=40, seed=2)
    for learner in (L.PN(), L.Ridge()):
        fast = E.episode_accuracies(z, ep, learner, 5, 5)
        slow = []
        for c, i in zip(*ep):
            zz = z[torch.as_tensor(c)[:, None], torch.as_tensor(i)]
            zz = torch.cat([zz[:, :5].reshape(25, -1), zz[:, 5:].reshape(75, -1)])
            y = torch.arange(5).repeat_interleave(15)
            slow.append(float((learner.logits(zz, 5, 5).argmax(1) == y).float().mean()))
        assert np.allclose(fast, slow)


def test_embedding_uses_eval_mode_and_restores_train_mode(tiny_images):
    enc = M.build_encoder("test", seed=0)
    enc.train()
    before = {k: v.clone() for k, v in enc.state_dict().items()}
    z = E.embed(enc, tiny_images, 96, batch=16)
    assert z.shape[:2] == (6, 24) and enc.training
    assert all(torch.equal(v, enc.state_dict()[k]) for k, v in before.items())
