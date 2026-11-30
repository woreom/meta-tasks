"""Parameters, multiply-accumulates, memory and time per training episode of every arm."""
import argparse
import json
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


def measure(cfg, arm, images, device, warm=50, n=200):
    st, stream = T.setup(cfg, arm, 0, {"train": images}, device)
    torch.cuda.reset_peak_memory_stats(device)
    ms = []
    for k in range(warm + n):
        x, yb, yq = stream.next()
        torch.cuda.synchronize(device)
        t = time.perf_counter()
        st.step(x, yb, yq, stream.gen_aux)
        torch.cuda.synchronize(device)
        ms.append(1000 * (time.perf_counter() - t))
    ms = np.array(ms[warm:])
    size = cfg["interface_test"]["image_size"]
    x1 = torch.zeros(1, 3, size, size, device=device)
    enc_macs = macs(st.enc, x1)
    head_macs = 0
    if st.obj is not None:
        with torch.no_grad():
            st.enc.eval()
            h = st.enc(x1)
        head_macs = macs(st.obj.head, h) if arm["objective"].startswith("rec") else st.enc(x1).flatten(1).shape[1] * (
            4 if arm["objective"] == "rotation" else cfg["dataset"]["classes"]["train"])
    extra = enc_macs if arm["objective"] == "rotation" else 0
    return dict(name=arm["name"], ms_median=float(np.median(ms)), ms_p10=float(np.percentile(ms, 10)),
                ms_p90=float(np.percentile(ms, 90)), peak_mem_gb=torch.cuda.max_memory_allocated(device) / 1e9,
                params_encoder=params(st.enc), params_head=params(st.obj.head) if st.obj else 0,
                gmac_forward_per_image=(enc_macs + extra + head_macs) / 1e9, gmac_inference_per_image=enc_macs / 1e9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mini_imagenet.yaml")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = C.load(a.config)
    torch.backends.cudnn.benchmark = True
    img = D.load_split(cfg["dataset"]["root"], "train").to(a.device)
    rows = []
    for arm in C.arms(cfg):
        if arm["length"] == "equal_time":
            continue
        rows.append(measure(cfg, arm, img, torch.device(a.device)))
        print(json.dumps(rows[-1]), flush=True)
        torch.cuda.empty_cache()
    json.dump(dict(device=torch.cuda.get_device_name(torch.device(a.device)), torch=torch.__version__, rows=rows),
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
