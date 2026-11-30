"""The repository's own ResNet autoencoder, split into encoder and mirror decoder."""
import importlib.util
import os

import torch
import torch.nn as nn

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prototypical network", "autoencoders.py")
_spec = importlib.util.spec_from_file_location("metatask_autoencoders", _PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


class Encoder(nn.Module):
    """Images in [0, 1] -> feature map. Normalisation belongs to the encoder input only, not to the
    reconstruction target."""

    def __init__(self, body):
        super().__init__()
        self.body = body

    def forward(self, x):
        return self.body((x - 0.5) / 0.5)


def _autoencoder(arch, seed):
    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    ae = _mod.ResNetAutoEncoder(arch=arch, num_workers=0, batch_size=1, eval_step=1)
    torch.random.set_rng_state(state)
    return ae


def build_encoder(arch, seed):
    return Encoder(_autoencoder(arch, 1000 + seed).encoder)


def build_decoder(arch, seed):
    return _autoencoder(arch, 2000 + seed).decoder


def feature_dim(encoder, size):
    was, p = encoder.training, next(encoder.parameters())
    encoder.eval()
    with torch.no_grad():
        d = encoder(torch.zeros(1, 3, size, size, device=p.device, dtype=p.dtype)).flatten(1).shape[1]
    encoder.train(was)
    return d


def arch_of(encoder):
    n = sum(p.numel() for p in encoder.parameters())
    for arch in ("test", "resnet18", "resnet34"):
        if sum(p.numel() for p in _autoencoder(arch, 0).encoder.parameters()) == n:
            return arch
    raise ValueError("unknown encoder")
