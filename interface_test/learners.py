"""Two base learners on top of the same encoder. Both return raw logits."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PN(nn.Module):
    """Prototypical Networks, squared Euclidean distance."""

    def logits(self, z, way, shot):
        n = way * shot
        z = z.float() if z.dtype == torch.float16 else z
        proto = z[..., :n, :].reshape(z.shape[:-2] + (way, shot, z.shape[-1])).mean(-2)
        q = z[..., n:, :]
        return -(q.pow(2).sum(-1, keepdim=True) - 2 * q @ proto.transpose(-1, -2) + proto.pow(2).sum(-1).unsqueeze(-2))


class Ridge(nn.Module):
    """Closed-form ridge-regression head (as in R2-D2), solved in the dual (Woodbury) form.
    Regularisation and output scale are learned together with the encoder. A common bias would cancel
    in the softmax, so there is none."""

    def __init__(self, lam=50.0, scale=10.0):
        super().__init__()
        self.log_lam = nn.Parameter(torch.tensor(math.log(lam)))
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def logits(self, z, way, shot):
        n = way * shot
        zs, zq = z[..., :n, :], z[..., n:, :]
        y = torch.arange(way, device=z.device).repeat_interleave(shot)
        Y = F.one_hot(y, way).to(z.dtype).expand(z.shape[:-2] + (n, way))
        K = zs @ zs.transpose(-1, -2) + self.log_lam.exp() * torch.eye(n, device=z.device, dtype=z.dtype)
        return self.scale * (zq @ (zs.transpose(-1, -2) @ torch.linalg.solve(K, Y)))


def build(name):
    return {"pn": PN, "ridge": Ridge}[name]()
