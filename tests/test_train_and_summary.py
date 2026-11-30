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


def _fake(tmp, name, seed, acc, code="c", episodes=20000, **kw):
    json.dump({"arm": dict(name=name, learner=name.split("_")[0], **kw), "seed": seed, "test": {"acc": acc, "ci": 0.2, "episodes": 10000},
               "val": [{"episode": 500, "acc": 30.0}], "selected_episode": 500, "episodes": episodes, "code": code, "config": {"interface_test": {}},
               "diagnostics": [{"episode": 250, "norm_g_T": 2.0, "norm_g_M": 1.0, "learner_step_rms": 1e-5, "aux_step_rms": 1e-7, "aux_step_max": 2e-6}]},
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
    # paired 95% interval with t(2 d.o.f.) = 4.303
    sd = np.std([1, -1, 2], ddof=1)
    assert r["delta_ci"] == pytest.approx(4.302653 * sd / np.sqrt(3), rel=1e-4)
    assert r["verdict"] == "inconclusive"


def test_summary_refuses_missing_seeds(tmp_path):
    _fake(tmp_path, "pn_base", 0, 50.0, attach="none", objective="none")
    with pytest.raises(FileNotFoundError):
        S.rows(str(tmp_path), seeds=[0, 1, 2])


@pytest.mark.parametrize("accs, want", [([50.1, 50.0, 49.9], "within"), ([47.9, 48.0, 48.1], "worse"),
                                        ([53.0, 47.0, 47.05], "inconclusive"), ([55.0, 55.1, 54.9], "within")])
def test_verdict_uses_the_paired_interval_and_a_one_point_margin(tmp_path, accs, want):
    for s in range(3):
        _fake(tmp_path, "pn_base", s, 50.0, attach="none", objective="none")
        _fake(tmp_path, "pn_slot_arcface", s, accs[s], attach="slot", objective="arcface")
    assert {r["name"]: r for r in S.rows(str(tmp_path), seeds=[0, 1, 2])}["pn_slot_arcface"]["verdict"] == want


def test_slot_minus_sum_is_paired_by_seed(tmp_path):
    for s, (a, b) in enumerate([(50.0, 40.0), (51.0, 42.0), (52.0, 41.0)]):
        _fake(tmp_path, "pn_base", s, 50.0, attach="none", objective="none")
        _fake(tmp_path, "pn_slot_rec_sum", s, a, attach="slot", objective="rec_sum")
        _fake(tmp_path, "pn_sum_w1_rec_sum", s, b, attach="sum", w=1.0, objective="rec_sum")
    c = S.contrasts(S.rows(str(tmp_path), seeds=[0, 1, 2]))
    got = [x for x in c if x["objective"] == "rec_sum" and x["w"] == 1.0][0]
    assert got["slot_minus_sum_per_seed"] == pytest.approx([10, 9, 11]) and got["slot_minus_sum"] == pytest.approx(10)


def test_diagnostics_are_aggregated(tmp_path):
    for s in range(3):
        _fake(tmp_path, "pn_base", s, 50.0, attach="none", objective="none")
    r = S.rows(str(tmp_path), seeds=[0, 1, 2])[0]["diag"]
    assert r["gnorm_ratio"] == pytest.approx(0.5) and r["step_ratio"] == pytest.approx(0.01) and r["aux_step_max"] == pytest.approx(2e-6)


def test_records_of_different_code_or_length_are_refused(tmp_path):
    for s in range(3):
        _fake(tmp_path, "pn_base", s, 50.0, code="a" if s else "b", attach="none", objective="none")
    with pytest.raises(ValueError):
        S.rows(str(tmp_path), seeds=[0, 1, 2])
    for s in range(3):
        _fake(tmp_path, "pn_base", s, 50.0, episodes=20000 + s, attach="none", objective="none")
    with pytest.raises(ValueError):
        S.rows(str(tmp_path), seeds=[0, 1, 2])


def _worker(tmp_path, monkeypatch, run, cfg=None):
    cfg = cfg or _tiny_cfg()
    monkeypatch.setattr(T.C, "load", lambda p: cfg)
    monkeypatch.setattr(T.D, "load_split", lambda root, s: _data()[s])
    monkeypatch.setattr(T, "run", run)
    return T.main(["--out", str(tmp_path), "--device", "cpu", "--seeds", "0"])


def _record(cfg, arm, seed, out):
    r = dict(arm=arm, seed=seed, episodes=C.episodes_for(cfg, arm), config=cfg, code=T.CODE, test=dict(acc=1.0, ci=0.1), wall_seconds=1)
    json.dump(r, open(os.path.join(out, "%s_s%d.json" % (arm["name"], seed)), "w"))
    return r


def test_one_failing_job_does_not_stop_the_others(tmp_path, monkeypatch):
    def run(cfg, arm, seed, data, out, device, log=None):
        if arm["name"] == "pn_sum_w1_rec_sum":
            raise FloatingPointError("diverged")
        return _record(cfg, arm, seed, out)
    assert _worker(tmp_path, monkeypatch, run) == 1
    done = [f for f in os.listdir(tmp_path) if f.endswith(".json")]
    assert len(done) == 17 and os.path.exists(tmp_path / "pn_sum_w1_rec_sum_s0.failed")


def test_a_stale_lock_file_does_not_block_a_job(tmp_path, monkeypatch):
    open(tmp_path / "pn_base_s0.lock", "w").close()  # left by a killed process
    _worker(tmp_path, monkeypatch, lambda cfg, arm, seed, data, out, device, log=None: _record(cfg, arm, seed, out))
    assert os.path.exists(tmp_path / "pn_base_s0.json")


def test_a_held_lock_is_respected(tmp_path, monkeypatch):
    import fcntl
    f = open(tmp_path / "pn_base_s0.lock", "w")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    _worker(tmp_path, monkeypatch, lambda cfg, arm, seed, data, out, device, log=None: _record(cfg, arm, seed, out))
    assert not os.path.exists(tmp_path / "pn_base_s0.json")
    f.close()


def test_missing_equal_time_stops_before_any_work(tmp_path, monkeypatch):
    cfg = _tiny_cfg()
    cfg["interface_test"]["equal_time_episodes"] = None
    with pytest.raises(ValueError):
        _worker(tmp_path, monkeypatch, lambda *a, **k: pytest.fail("ran"), cfg)
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".json")]


def test_resume_refuses_records_of_other_code(tmp_path, monkeypatch):
    cfg = _tiny_cfg()
    r = _record(cfg, C.arms(cfg)[0], 0, str(tmp_path))
    json.dump(dict(r, code="old"), open(tmp_path / "pn_base_s0.json", "w"))
    with pytest.raises(SystemExit):
        _worker(tmp_path, monkeypatch, lambda *a, **k: pytest.fail("ran"), cfg)
