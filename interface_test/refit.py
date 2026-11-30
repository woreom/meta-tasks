"""What does the encoder learn beyond the head? Freeze it, fit a fresh head of the same family on base-class
images and measure the auxiliary loss on images of the validation classes."""
import argparse
import json
import os

import torch

from . import config as C
from . import data as D
from . import models as M
from . import objectives as O


def fresh_objective(encoder, objective, size, arch, seed, n_base=64):
    return O.build(objective, encoder, size, n_base, 50000 + seed, arch=arch)


def _loss(encoder, obj, images, idx, size, gen):
    x = D.resize(images[idx], size)
    with torch.no_grad():
        if isinstance(obj, O.Rotation):
            x, r = O.rotate_batch(x, gen)
        h = encoder(x)
    if isinstance(obj, O.Rotation):
        logits = obj.head(h.flatten(1))
        return torch.nn.functional.cross_entropy(logits, r), (logits.argmax(1) == r).float().mean()
    return obj.raw(encoder, h, x, None, gen), torch.zeros((), device=x.device)


def refit(encoder, objective, train_images, held_images, size, seed, steps, batch, device, arch, lr=1e-3):
    device = torch.device(device)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    obj = fresh_objective(encoder, objective, size, arch, seed)
    obj.head.to(device).train()
    opt = torch.optim.Adam(obj.head.parameters(), lr=lr)
    tr, he = train_images.flatten(0, 1), held_images.flatten(0, 1)
    g = torch.Generator(device=device).manual_seed(60000 + seed)
    start = None
    for k in range(steps):
        idx = torch.randint(0, len(tr), (batch,), device=device, generator=g).to(tr.device)
        l, _ = _loss(encoder, obj, tr, idx, size, g)
        start = float(l) if start is None else start
        opt.zero_grad()
        l.backward()
        opt.step()
    obj.head.eval()
    g = torch.Generator(device=device).manual_seed(70000)
    tot, hit, n = 0.0, 0.0, 0
    with torch.no_grad():
        for k in range(0, len(he), batch):
            idx = torch.arange(k, min(k + batch, len(he)), device=he.device)
            l, a = _loss(encoder, obj, he, idx, size, g)
            tot, hit, n = tot + float(l) * len(idx), hit + float(a) * len(idx), n + len(idx)
    for p in encoder.parameters():
        p.requires_grad_(True)
    return dict(objective=objective, held_out_loss=tot / n, held_out_accuracy=hit / n, start_loss=start, steps=steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mini_imagenet.yaml")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--arms", nargs="*", default=["pn_base", "pn_slot_rec_mean", "pn_slot_rotation", "pn_slot_arcface",
                                                   "pn_sum_w1_rec_mean", "pn_sum_w1_rotation"])
    a = ap.parse_args()
    cfg = C.load(a.config)
    t = cfg["interface_test"]
    torch.backends.cudnn.benchmark = True
    tr = D.load_split(cfg["dataset"]["root"], "train").to(a.device)
    va = D.load_split(cfg["dataset"]["root"], "val").to(a.device)
    out = []
    for seed in cfg["run"]["seeds"]:
        for arm in a.arms:
            enc = M.build_encoder(t["backbone"], seed).to(a.device)
            enc.load_state_dict(torch.load(os.path.join(a.runs, "%s_s%d.pt" % (arm, seed)), map_location=a.device)["enc"])
            for objective in ("rec_mean", "rotation"):
                r = refit(enc, objective, tr, va, t["image_size"], seed, 1000, 128, a.device, t["backbone"])
                out.append(dict(r, arm=arm, seed=seed))
                print(json.dumps(out[-1]), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
