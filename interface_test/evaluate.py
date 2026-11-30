"""Evaluation from stored embeddings."""
import math

import numpy as np
import torch

from . import data as D


def mean_ci(acc):
    """Mean accuracy (%) and the 95% interval of the mean over episodes."""
    a = np.asarray(acc, dtype=np.float64)
    return 100 * float(a.mean()), 100 * 1.96 * float(a.std(ddof=1)) / math.sqrt(len(a))


@torch.no_grad()
def embed(encoder, images, size, batch=200):
    """[classes, n, 3, H, W] uint8 -> [classes, n, d]; evaluation mode, no augmentation."""
    was, p = encoder.training, next(encoder.parameters())
    encoder.eval()
    flat = images.flatten(0, 1)
    z = [encoder(D.resize(flat[k:k + batch].to(p.device), size)).flatten(1) for k in range(0, len(flat), batch)]
    encoder.train(was)
    return torch.cat(z).view(images.shape[0], images.shape[1], -1)


@torch.no_grad()
def episode_accuracies(z, episodes, learner, way, shot, chunk=50):
    c = torch.as_tensor(episodes[0], device=z.device).long()
    i = torch.as_tensor(episodes[1], device=z.device).long()
    q = i.shape[2] - shot
    y = torch.arange(way, device=z.device).repeat_interleave(q)
    out = []
    for k in range(0, len(c), chunk):
        e = z[c[k:k + chunk, :, None], i[k:k + chunk]]
        e = torch.cat([e[:, :, :shot].flatten(1, 2), e[:, :, shot:].flatten(1, 2)], 1)
        out.append((learner.logits(e, way, shot).argmax(-1) == y).double().mean(1))
    return torch.cat(out).cpu().numpy()
