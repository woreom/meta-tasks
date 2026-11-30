"""Train one arm for one seed and write one JSON record."""
import argparse
import fcntl
import gc
import hashlib
import json
import os
import subprocess
import time
import traceback

import numpy as np
import torch

from . import attach as A
from . import config as C
from . import data as D
from . import evaluate as E
from . import learners as L
from . import models as M
from . import objectives as O

VAL_SEED, TEST_SEED = 4242, 777


class Stream:
    """The training batches of one seed. Identical for every arm: episodes and augmentation have their own
    generators, and the auxiliary objective draws from a third one."""

    def __init__(self, cfg, images, seed, device):
        ep = cfg["episodes"]
        self.shot, self.size = cfg["interface_test"]["shot"], cfg["interface_test"]["image_size"]
        self.images = images
        self.sampler = D.EpisodeSampler(images.shape[0], images.shape[1], ep["way"], self.shot, ep["query"], 10 + seed)
        self.gen_aug = torch.Generator(device=device).manual_seed(20 + seed)
        self.gen_aux = torch.Generator(device=device).manual_seed(30 + seed)

    def next(self):
        c, i = self.sampler.sample()
        x, yb, yq = D.make_batch(self.images, c, i, self.shot)
        return D.augment(x, self.size, self.gen_aug), yb, yq


def setup(cfg, arm, seed, data, device):
    t = cfg["interface_test"]
    enc = M.build_encoder(t["backbone"], seed).to(device)
    obj = None
    if arm["objective"] != "none":
        obj = O.build(arm["objective"], enc, t["image_size"], data["train"].shape[0], seed, arch=t["backbone"])
        obj.head.to(device)
    learner = L.build(arm["learner"]).to(device)
    st = A.Trainer(enc, learner, obj, arm["attach"], arm.get("w"), t["optimizer"]["lr"], t["meta_task_lr"], t["head_lr"],
                   cfg["episodes"]["way"], t["shot"])
    return st, Stream(cfg, data["train"], seed, device)


def select(val):
    """Highest validation accuracy; the earliest one on a tie."""
    return max(val, key=lambda v: (v["acc"], -v["episode"]))


def fingerprint(cfg, arm, seed, data, device):
    st, stream = setup(cfg, arm, seed, data, torch.device(device))
    h = lambda v: hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
    x, yb, yq = stream.next()
    return dict(theta0=h(torch.cat([p.flatten() for p in st.enc.parameters()])),
                first_batch=h(x) + h(yb) + h(yq))


def _commit():
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, stdout=subprocess.PIPE)
    d = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=here, stdout=subprocess.PIPE)
    return r.stdout.decode().strip() + ("-dirty" if d.stdout.strip() else "")


def _code_hash():
    """Hash of the files that decide a training result; taken at import, i.e. of the code that actually runs."""
    here, h = os.path.dirname(os.path.abspath(__file__)), hashlib.sha256()
    for f in ("attach", "config", "data", "evaluate", "learners", "models", "objectives", "train"):
        with open(os.path.join(here, f + ".py"), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


CODE, COMMIT = _code_hash(), _commit()


def run(cfg, arm, seed, data, out, device, log=None):
    device = torch.device(device)
    ep, t = cfg["episodes"], cfg["interface_test"]
    way, shot, n = ep["way"], t["shot"], C.episodes_for(cfg, arm)
    fixed = {s: D.fixed_episodes(data[s].shape[0], data[s].shape[1], way, shot, ep["query"], ep[s], sd)
             for s, sd in (("val", VAL_SEED), ("test", TEST_SEED))}
    st, stream = setup(cfg, arm, seed, data, device)
    points, val, diag, best, t0 = C.val_points(cfg, arm), [], [], None, time.time()
    train_acc, train_s = [], 0.0
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, "%s_s%d" % (arm["name"], seed))
    for k in range(1, n + 1):
        x, yb, yq = stream.next()
        d = st.step(x, yb, yq, stream.gen_aux, diagnostics=(k % t.get("diag_every", 250) == 0 or k == 1))
        train_acc.append(d["acc"])
        if "learner_step_rms" in d:
            diag.append(dict(d, episode=k))
            if not np.isfinite(d["J_T"]):
                raise FloatingPointError("%s seed %d: loss is not finite at episode %d" % (arm["name"], seed, k))
        if k in points:
            z = E.embed(st.enc, data["val"], t["image_size"])
            acc, ci = E.mean_ci(E.episode_accuracies(z, fixed["val"], st.learner, way, shot))
            val.append(dict(episode=k, acc=acc, ci=ci, train_acc=100 * float(torch.stack(
                [torch.as_tensor(a, dtype=torch.float32).cpu() for a in train_acc]).mean())))
            train_acc = []
            if select(val)["episode"] == k:
                best = {"enc": {p: v.detach().clone() for p, v in st.enc.state_dict().items()},
                        "learner": {p: v.detach().clone() for p, v in st.learner.state_dict().items()}}
            if log:
                log("%s s%d %d/%d val %.2f (%.0f s)" % (arm["name"], seed, k, n, acc, time.time() - t0))
    wall = time.time() - t0
    st.enc.load_state_dict(best["enc"])
    st.learner.load_state_dict(best["learner"])
    z = E.embed(st.enc, data["test"], t["image_size"])
    per = E.episode_accuracies(z, fixed["test"], st.learner, way, shot)
    acc, ci = E.mean_ci(per)
    rec = dict(arm=arm, seed=seed, episodes=n, val=val, selected_episode=select(val)["episode"],
               test=dict(acc=acc, ci=ci, episodes=len(per)), diagnostics=diag, wall_seconds=wall,
               git_commit=COMMIT, code=CODE, torch=torch.__version__, device=str(device), config=cfg)
    np.save(stem + "_test_acc.npy", per)
    torch.save(dict(enc=best["enc"], learner=best["learner"]), stem + ".pt")
    with open(stem + ".json.tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(stem + ".json.tmp", stem + ".json")
    return json.load(open(stem + ".json"))


def _made_here(old, cfg, arm):
    strip = lambda c: {k: ({p: q for p, q in v.items() if p != "equal_time_episodes"} if k == "interface_test" else v)
                       for k, v in json.loads(json.dumps(c)).items()}
    return old.get("code") == CODE and strip(old["config"]) == strip(cfg) and old["episodes"] == C.episodes_for(cfg, arm)


def main(argv=None):
    """Worker: take every (seed, arm) job that has no JSON yet. Several workers may share one folder."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mini_imagenet.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    a = ap.parse_args(argv)
    cfg = C.load(a.config)
    os.makedirs(a.out, exist_ok=True)
    seeds = a.seeds if a.seeds else cfg["run"]["seeds"]
    arms = [x for x in C.arms(cfg) if not a.arms or x["name"] in a.arms]
    for arm in arms:  # configuration errors stop the worker here, before any work
        C.val_points(cfg, arm)
        for seed in seeds:
            p = os.path.join(a.out, "%s_s%d.json" % (arm["name"], seed))
            if os.path.exists(p) and not _made_here(json.load(open(p)), cfg, arm):
                raise SystemExit("%s was made by other code or another config; use a new --out" % p)
    torch.backends.cudnn.benchmark = True
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    data = {s: D.load_split(cfg["dataset"]["root"], s).to(a.device) for s in ("train", "val", "test")}
    failed = 0
    for seed in seeds:
        for arm in arms:
            stem = os.path.join(a.out, "%s_s%d" % (arm["name"], seed))
            done = lambda: os.path.exists(stem + ".json") or os.path.exists(stem + ".failed")
            if done():
                continue
            lock = open(stem + ".lock", "w")
            try:  # a kernel lock: released however the process ends
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                lock.close()
                continue
            try:
                if not done():
                    r = run(cfg, arm, seed, data, a.out, a.device, log)
                    log("DONE %s s%d test %.2f +- %.2f (%.0f s)" % (
                        arm["name"], seed, r["test"]["acc"], r["test"]["ci"], r["wall_seconds"]))
            except Exception:
                failed += 1
                with open(stem + ".failed", "w") as f:
                    f.write(time.strftime("%F %T ") + a.device + "\n" + traceback.format_exc())
                log("FAILED %s s%d\n%s" % (arm["name"], seed, traceback.format_exc()))
            finally:
                lock.close()
            if a.device.startswith("cuda"):
                gc.collect()
                torch.cuda.empty_cache()
                torch.zeros(1, device=a.device).item()  # a dead CUDA context must end the worker, not skip jobs
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
