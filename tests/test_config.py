import glob
import os

import pytest
import yaml

from interface_test import config as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = sorted(glob.glob(os.path.join(ROOT, "configs", "*.yaml")))


def test_one_config_per_dataset():
    names = {yaml.safe_load(open(p))["dataset"]["name"] for p in CONFIGS}
    assert names == {"miniImageNet", "tieredImageNet", "FC100"}


@pytest.mark.parametrize("path", CONFIGS)
def test_number_of_test_episodes_is_explicit(path):
    cfg = yaml.safe_load(open(path))
    assert cfg["episodes"]["test"] == 10000
    assert cfg["episodes"]["test"] != cfg["dataset"]["classes"]["test"]


def test_arm_grid_is_exactly_the_planned_one():
    cfg = C.load(os.path.join(ROOT, "configs", "mini_imagenet.yaml"))
    arms = C.arms(cfg)
    names = [a["name"] for a in arms]
    assert len(names) == len(set(names)) == 18
    pn = [a for a in arms if a["learner"] == "pn"]
    ridge = [a for a in arms if a["learner"] == "ridge"]
    assert len(pn) == 14 and len(ridge) == 4
    assert sum(a["attach"] == "none" for a in pn) == 2  # baseline and equal-time baseline
    for obj in ("rec_mean", "rec_sum", "rotation", "arcface"):
        got = sorted((a["attach"], a.get("w")) for a in pn if a["objective"] == obj)
        assert got == [("slot", None), ("sum", 0.01), ("sum", 1.0)]
    assert {a["objective"] for a in ridge} == {"none", "rec_mean", "rotation", "arcface"}
    assert all(a["attach"] in ("none", "slot") for a in ridge)


def test_nothing_is_tuned_per_objective():
    cfg = C.load(os.path.join(ROOT, "configs", "mini_imagenet.yaml"))
    for a in C.arms(cfg):
        assert not ({"lr", "head_lr", "meta_task_lr"} & set(a)), "arms must not carry their own rates"
    t = cfg["interface_test"]
    assert t["optimizer"]["weight_decay"] == 0
    assert t["meta_task_lr"] == pytest.approx(0.01 * t["optimizer"]["lr"])
    assert 0.01 in t["sum_weights"] and 1.0 in t["sum_weights"]


def test_equal_time_episodes_must_be_set_before_running():
    cfg = C.load(os.path.join(ROOT, "configs", "mini_imagenet.yaml"))
    cfg["interface_test"]["equal_time_episodes"] = None
    arm = [a for a in C.arms(cfg) if a["name"] == "pn_base_equal_time"][0]
    with pytest.raises(ValueError):
        C.episodes_for(cfg, arm)


def test_equal_time_rule_is_named_in_the_config():
    cfg = C.load(os.path.join(ROOT, "configs", "mini_imagenet.yaml"))
    assert cfg["interface_test"]["equal_time_matches"] == "pn_slot_rec_mean"
