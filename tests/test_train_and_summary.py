import json
import os

import numpy as np
import pytest
import torch

from interface_test import config as C
from interface_test import summarize as S
from interface_test import train as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tiny_cfg():
    cfg = C.load(os.path.join(ROOT, "configs", "mini_imagenet.yaml"))
    t = cfg["interface_test"]
    t.update(backbone="test", train_episodes=6, val_at=[2, 4, 6], equal_time_episodes=8)
    cfg["episodes"].update(val=20, test=30)
    cfg["dataset"]["classes"] = {"train": 6, "val": 6, "test": 6}
    return cfg


def _data():
    g = torch.Generator().manual_seed(1)
    return {s: torch.randint(0, 256, (6, 24, 3, 84, 84), dtype=torch.uint8, generator=g) for s in ("train", "val", "test")}


@pytest.mark.parametrize("name", ["pn_base", "pn_slot_rotation", "pn_sum_w1_arcface", "ridge_slot_rec_mean", "pn_base_equal_time"])
def test_a_run_writes_a_complete_record(tmp_path, name):
    cfg = _tiny_cfg()
    arm = [a for a in C.arms(cfg) if a["name"] == name][0]
    r = T.run(cfg, arm, seed=0, data=_data(), out=str(tmp_path), device="cpu")
    f = json.load(open(tmp_path / ("%s_s0.json" % name)))
    assert f["arm"]["name"] == name and f["seed"] == 0
    assert f["test"]["episodes"] == 30 and 0 <= f["test"]["acc"] <= 100
    assert f["episodes"] == (8 if name == "pn_base_equal_time" else 6)
    assert [v["episode"] for v in f["val"]][:3] == [2, 4, 6] and f["val"][-1]["episode"] == f["episodes"]
    assert f["selected_episode"] in [v["episode"] for v in f["val"]]
    assert f["git_commit"] and f["config"]["interface_test"]["meta_task_lr"] == 1e-6
    assert r["test"] == f["test"]
    assert np.load(tmp_path / ("%s_s0_test_acc.npy" % name)).shape == (30,)


def test_checkpoint_is_selected_on_validation_only():
    val = [{"episode": 2, "acc": 40.0}, {"episode": 4, "acc": 55.0}, {"episode": 6, "acc": 50.0}]
    assert T.select(val)["episode"] == 4
    assert "test" not in T.select.__code__.co_varnames


def test_ties_take_the_earliest_checkpoint():
    assert T.select([{"episode": 2, "acc": 50.0}, {"episode": 4, "acc": 50.0}])["episode"] == 2


def test_all_arms_see_the_same_episodes_and_start_weights():
    cfg = _tiny_cfg()
    d = _data()
    fp = {}
    for a in C.arms(cfg):
        fp[a["name"]] = T.fingerprint(cfg, a, seed=1, data=d, device="cpu")
    assert len({v["theta0"] for v in fp.values()}) == 1
    assert len({v["first_batch"] for v in fp.values()}) == 1
    assert T.fingerprint(cfg, C.arms(cfg)[0], seed=2, data=d, device="cpu")["theta0"] != fp["pn_base"]["theta0"]


def _fake(tmp, name, seed, acc, **kw):
    json.dump({"arm": dict(name=name, learner=name.split("_")[0], **kw), "seed": seed, "test": {"acc": acc, "ci": 0.2, "episodes": 10000},
               "val": [{"episode": 500, "acc": 30.0}], "selected_episode": 500, "episodes": 20000},
              open(os.path.join(tmp, "%s_s%d.json" % (name, seed)), "w"))


def test_summary_numbers_equal_the_json(tmp_path):
    for s, (b, x) in enumerate([(50.0, 51.0), (52.0, 51.0), (54.0, 56.0)]):
        _fake(tmp_path, "pn_base", s, b, attach="none", objective="none")
        _fake(tmp_path, "pn_slot_rotation", s, x, attach="slot", objective="rotation")
    rows = {r["name"]: r for r in S.rows(str(tmp_path), seeds=[0, 1, 2])}
    assert rows["pn_base"]["mean"] == pytest.approx(52.0)
    assert rows["pn_base"]["sd"] == pytest.approx(np.std([50, 52, 54], ddof=1))
    r = rows["pn_slot_rotation"]
    assert r["mean"] == pytest.approx(np.mean([51, 51, 56]))
    assert r["delta"] == pytest.approx(np.mean([1, -1, 2]))
    assert r["delta_per_seed"] == pytest.approx([1, -1, 2])
    assert r["within_margin"] is True


def test_summary_refuses_missing_seeds(tmp_path):
    _fake(tmp_path, "pn_base", 0, 50.0, attach="none", objective="none")
    with pytest.raises(FileNotFoundError):
        S.rows(str(tmp_path), seeds=[0, 1, 2])


def test_swap_margin_is_one_point(tmp_path):
    for s in range(3):
        _fake(tmp_path, "pn_base", s, 50.0, attach="none", objective="none")
        _fake(tmp_path, "pn_slot_arcface", s, 48.9, attach="slot", objective="arcface")
    rows = {r["name"]: r for r in S.rows(str(tmp_path), seeds=[0, 1, 2])}
    assert rows["pn_slot_arcface"]["within_margin"] is False
