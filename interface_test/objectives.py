"""Auxiliary objectives J_M. Each owns its head (phi); the encoder (theta) is shared with the learner."""
import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import models as M


@contextlib.contextmanager
def frozen_running_stats(module):
    """Batch normalisation keeps using batch statistics but does not write its running statistics."""
    bns = [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    old = [m.track_running_stats for m in bns]
    saved = [(m.running_mean, m.running_var, m.num_batches_tracked) for m in bns]
    for m in bns:
        m.track_running_stats = False
        m.running_mean = m.running_var = m.num_batches_tracked = None
    try:
        yield
    finally:
        for m, t, (a, b, c) in zip(bns, old, saved):
            m.track_running_stats, m.running_mean, m.running_var, m.num_batches_tracked = t, a, b, c


class ArcFaceHead(nn.Module):
    """Additive angular margin (Deng et al. 2019); monotone continuation where theta + m > pi."""

    def __init__(self, dim, n_classes, s=30.0, m=0.5):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, dim))
        nn.init.xavier_uniform_(self.weight)
        self.s, self.m = s, m

    def forward(self, z, y):
        cos = F.linear(F.normalize(z), F.normalize(self.weight)).clamp(-1 + 1e-6, 1 - 1e-6)
        sin = (1 - cos * cos).sqrt()
        phi = cos * math.cos(self.m) - sin * math.sin(self.m)
        phi = torch.where(cos > math.cos(math.pi - self.m), phi, cos - math.sin(math.pi - self.m) * self.m)
        return self.s * torch.where(F.one_hot(y, cos.shape[1]).bool(), phi, cos)


def rotate_batch(x, gen):
    """One random rotation by 0, 90, 180 or 270 degrees per image, with its label."""
    r = torch.randint(0, 4, (x.shape[0],), device=x.device, generator=gen)
    out = x.clone()
    for k in (1, 2, 3):
        m = r == k
        out[m] = torch.rot90(x[m], k, (2, 3))
    return out, r


class Objective:
    """loss(encoder, h, x, y_base, gen): h = encoder(x) from the learner's own forward pass."""
    scale = 1.0

    def __init__(self, head):
        self.head = head

    def raw(self, encoder, h, x, y_base, gen):
        raise NotImplementedError

    def loss(self, encoder, h, x, y_base, gen):
        return self.scale * self.raw(encoder, h, x, y_base, gen)


class RecMean(Objective):
    """Squared reconstruction error averaged over pixels."""

    def raw(self, encoder, h, x, y_base, gen):
        return F.mse_loss(self.head(h), x)


class RecSum(Objective):
    """Squared norm of the reconstruction error, as printed in the paper's J_M; same loss, other units."""

    def raw(self, encoder, h, x, y_base, gen):
        return (self.head(h) - x).pow(2).flatten(1).sum(1).mean()


class Rotation(Objective):
    def raw(self, encoder, h, x, y_base, gen):
        xr, r = rotate_batch(x, gen)
        with frozen_running_stats(encoder):
            hr = encoder(xr)
        return F.cross_entropy(self.head(hr.flatten(1)), r)


class ArcFace(Objective):
    """Cosine margin on the labels of the base (meta-training) classes."""

    def raw(self, encoder, h, x, y_base, gen):
        return F.cross_entropy(self.head(h.flatten(1), y_base), y_base)


def build(name, encoder, size, n_base, seed, arch=None):
    if name in ("rec_mean", "rec_sum"):
        head = M.build_decoder(arch or M.arch_of(encoder), seed)
        return (RecMean if name == "rec_mean" else RecSum)(head)
    d = M.feature_dim(encoder, size)
    state = torch.random.get_rng_state()
    torch.manual_seed(3000 + seed)
    head = nn.Linear(d, 4) if name == "rotation" else ArcFaceHead(d, n_base) if name == "arcface" else None
    torch.random.set_rng_state(state)
    if head is None:
        raise ValueError(name)
    return (Rotation if name == "rotation" else ArcFace)(head)
