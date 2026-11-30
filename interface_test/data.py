"""mini-ImageNet in memory, seeded episodes, GPU augmentation."""
import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F

_FILES = {"train": "miniImageNet_category_split_train_phase_train.pickle",
          "val": "miniImageNet_category_split_val.pickle",
          "test": "miniImageNet_category_split_test.pickle"}


def load_split(root, split, return_labels=False, per_class=600):
    """uint8 tensor [classes, per_class, 3, H, W], classes in label order."""
    with open(os.path.join(root, _FILES[split]), "rb") as f:
        d = pickle.load(f, encoding="latin1")
    x, y = np.asarray(d["data"]), np.asarray(d["labels"])
    labels = sorted(set(y.tolist()))
    out = []
    for c in labels:
        k = np.where(y == c)[0]
        if len(k) != per_class:
            raise ValueError("class %d has %d images, expected %d" % (c, len(k), per_class))
        out.append(torch.from_numpy(x[k].transpose(0, 3, 1, 2).copy()))
    t = torch.stack(out)
    return (t, labels) if return_labels else t


class EpisodeSampler:
    """Endless seeded stream of training episodes (class ids, image ids)."""

    def __init__(self, n_classes, per_class, way, shot, query, seed):
        self.n, self.p, self.way, self.k = n_classes, per_class, way, shot + query
        self.rng = np.random.RandomState(seed)

    def sample(self):
        c = self.rng.choice(self.n, self.way, replace=False)
        i = np.stack([self.rng.choice(self.p, self.k, replace=False) for _ in range(self.way)])
        return torch.from_numpy(c).long(), torch.from_numpy(i).long()


def episode_key(c, i):
    """Identity of an episode, independent of class order and of image order inside a class."""
    o = np.argsort(c)
    return tuple((int(c[k]),) + tuple(sorted(int(v) for v in i[k])) for k in o)


def fixed_episodes(n_classes, per_class, way, shot, query, n, seed):
    """n distinct, reproducible episodes. The count never depends on the number of classes."""
    s, seen, cs, ids = EpisodeSampler(n_classes, per_class, way, shot, query, seed), set(), [], []
    while len(cs) < n:
        c, i = (v.numpy() for v in s.sample())
        k = episode_key(c, i)
        if k not in seen:
            seen.add(k)
            cs.append(c)
            ids.append(i)
    return np.stack(cs), np.stack(ids)


def make_batch(images, c, i, shot):
    """Support images first, then queries, both in class order; base-class and query labels."""
    c, i = c.to(images.device), i.to(images.device)
    x = images[c[:, None], i]
    q = i.shape[1] - shot
    x = torch.cat([x[:, :shot].flatten(0, 1), x[:, shot:].flatten(0, 1)])
    y_base = torch.cat([c.repeat_interleave(shot), c.repeat_interleave(q)])
    y_query = torch.arange(len(c), device=images.device).repeat_interleave(q)
    return x, y_base, y_query


def resize(x, size):
    x = x.float() / 255.0 if x.dtype == torch.uint8 else x
    if x.shape[-1] == size:
        return x
    return F.interpolate(x, (size, size), mode="bilinear", align_corners=False)


def augment(x, size, gen, pad=8, jitter=0.4):
    """Random crop, colour jitter and horizontal flip, drawn per image, then resize. Output in [0, 1]."""
    n, _, h, w = x.shape
    dev = x.device
    rnd = lambda *s: torch.rand(*s, device=dev, generator=gen)
    x = F.pad(x.float() / 255.0, (pad, pad, pad, pad))
    top = (rnd(n) * (2 * pad + 1)).long().clamp_(max=2 * pad)
    left = (rnd(n) * (2 * pad + 1)).long().clamp_(max=2 * pad)
    rows = top[:, None] + torch.arange(h, device=dev)
    cols = left[:, None] + torch.arange(w, device=dev)
    x = x[torch.arange(n, device=dev)[:, None, None], :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)
    f = lambda: 1 + jitter * (2 * rnd(n, 1, 1, 1) - 1)
    x = (x * f()).clamp(0, 1)                                            # brightness
    grey = lambda v: (v * v.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    m = grey(x).mean((2, 3), keepdim=True)
    x = ((x - m) * f() + m).clamp(0, 1)                                  # contrast
    g = grey(x)
    x = ((x - g) * f() + g).clamp(0, 1)                                  # saturation
    x = torch.where(rnd(n, 1, 1, 1) < 0.5, x.flip(3), x)
    return resize(x, size)
