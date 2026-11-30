"""Parameters, multiply-accumulates, memory and time per training episode of every arm."""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import config as C
from . import data as D
from . import train as T


def params(m):
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def macs(module, x):
    """Multiply-accumulates of one forward pass (convolutions, transposed convolutions, linear layers)."""
    total, hooks = [0], []

    def conv(m, inp, out):
        k = m.kernel_size[0] * m.kernel_size[1] * m.in_channels * m.out_channels // m.groups
        ref = inp[0] if isinstance(m, nn.ConvTranspose2d) else out
        total[0] += ref.shape[0] * k * ref.shape[2] * ref.shape[3]

    def lin(m, inp, out):
        total[0] += out.numel() * m.in_features

    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            hooks.append(m.register_forward_hook(conv))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin))
    was = module.training
    module.eval()
    module(x)
    module.train(was)
    for h in hooks:
        h.remove()
    return total[0]


def equal_time(rows, match, episodes):
    """Episodes of the plain baseline that take the GPU time of `episodes` episodes of the arm `match`."""
    by = {r["name"]: r for r in rows}
    return int(round(episodes * by[match]["ms_episode_mean"] / by["pn_base"]["ms_episode_mean"], -2))


def measure(cfg, arm, images, device, warm=50, n=200):
    st, stream = T.setup(cfg, arm, 0, {"train": images}, device)
    step, whole = [], []
    sync = lambda: torch.cuda.synchronize(device)
    for k in range(warm + n):
        if k == warm:  # after cudnn has chosen its algorithms
            sync()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        sync()
        t0 = time.perf_counter()
        x, yb, yq = stream.next()
        sync()
        t1 = time.perf_counter()
        st.step(x, yb, yq, stream.gen_aux)
        sync()
        t2 = time.perf_counter()
        step.append(1000 * (t2 - t1))
        whole.append(1000 * (t2 - t0))
    step, whole = np.array(step[warm:]), np.array(whole[warm:])
    peak = torch.cuda.max_memory_allocated(device) - images.numel()  # without the stored uint8 images
    size = cfg["interface_test"]["image_size"]
    x1 = torch.zeros(1, 3, size, size, device=device)
    enc_macs = macs(st.enc, x1)
    head_macs = 0
    if st.obj is not None:
        st.enc.eval()
        with torch.no_grad():
            h = st.enc(x1)
        d = h.flatten(1).shape[1]
        head_macs = macs(st.obj.head, h) if arm["objective"].startswith("rec") else d * (
            4 if arm["objective"] == "rotation" else cfg["dataset"]["classes"]["train"])
    extra = enc_macs if arm["objective"] == "rotation" else 0
    return dict(name=arm["name"], ms_median=float(np.median(step)), ms_p10=float(np.percentile(step, 10)),
                ms_p90=float(np.percentile(step, 90)), ms_episode_mean=float(whole.mean()), peak_mem_gb=peak / 1e9,
                params_encoder=params(st.enc), params_head=params(st.obj.head) if st.obj else 0,
                gmac_forward_per_image=(enc_macs + extra + head_macs) / 1e9, gmac_inference_per_image=enc_macs / 1e9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mini_imagenet.yaml")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = C.load(a.config)
    load = lambda: os.getloadavg()[0]
    if load() > 3:
        raise SystemExit("the machine is busy (load %.1f); timings would be wrong" % load())
    before = load()
    torch.backends.cudnn.benchmark = True
    img = D.load_split(cfg["dataset"]["root"], "train").to(a.device)
    rows = []
    for arm in C.arms(cfg):
        if arm["length"] == "equal_time":
            continue
        rows.append(measure(cfg, arm, img, torch.device(a.device)))
        print(json.dumps(rows[-1]), flush=True)
        torch.cuda.empty_cache()
    t = cfg["interface_test"]
    json.dump(dict(device=torch.cuda.get_device_name(torch.device(a.device)), torch=torch.__version__, rows=rows,
                   load_before=before, load_after=load(), equal_time_matches=t["equal_time_matches"],
                   equal_time_episodes=equal_time(rows, t["equal_time_matches"], t["train_episodes"])),
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
