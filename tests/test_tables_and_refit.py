import json
import os
import re

import pytest
import torch

from interface_test import models as M
from interface_test import refit as R
from interface_test import tables as TB


def _rows():
    out = []
    def add(name, learner, attach, objective, w=None, mean=50.0, sd=0.5, delta=0.0, episodes=20000):
        out.append(dict(name=name, learner=learner, attach=attach, objective=objective, w=w, mean=mean, sd=sd, delta=delta,
                        episodes=episodes, verdict='within', delta_ci=0.3, per_seed=[mean] * 3, delta_per_seed=[delta] * 3,
                        val={"500": 30.1, "2000": 35.2, "10000": 45.3, "20000": 50.4}, diag=dict(gnorm_ratio=0.1, step_ratio=0.02)))
    add("pn_base", "pn", "none", "none", mean=51.23)
    add("pn_base_equal_time", "pn", "none", "none", mean=54.56, delta=3.33, episodes=56000)
    k = 0
    for o in ("rec_mean", "rec_sum", "rotation", "arcface"):
        for att, w, tag in (("slot", None, "slot"), ("sum", 1.0, "sum_w1"), ("sum", 0.01, "sum_w0p01")):
            k += 1
            add("pn_%s_%s" % (tag, o), "pn", att, o, w, mean=40 + k + 0.37, delta=-11.23 + k + 0.37)
    add("ridge_base", "ridge", "none", "none", mean=55.01)
    for o in ("rec_mean", "rotation", "arcface"):
        add("ridge_slot_" + o, "ridge", "slot", o, mean=55.55, delta=0.54)
    return out


def test_every_number_in_the_interface_table_comes_from_the_rows():
    rows = _rows()
    tex = TB.interface_table(rows)
    nums = set(re.findall(r"\d+\.\d\d", tex))
    want = set()
    for r in rows:
        want |= {"%.2f" % r["mean"], "%.2f" % r["sd"], "%.2f" % abs(r["delta"])}
    assert nums <= want
    for r in rows:
        assert "%.2f" % r["mean"] in tex, r["name"]
    assert "56{,}000" in tex and "\\label{tab:interface}" in tex and tex.count("\\revfloat") == 1


def test_interface_table_puts_numbers_in_the_right_cells():
    tex = TB.interface_table(_rows())
    line = [l for l in tex.splitlines() if l.strip().startswith("Reconstruction, pixel sum")][0]
    cells = [c.strip() for c in line.split("&")]
    assert "44.37" in cells[1] and "45.37" in cells[2] and "46.37" in cells[3]


def test_cost_table_numbers_come_from_the_measurement():
    cost = dict(device="X", rows=[dict(name=n, ms_median=m, peak_mem_gb=2.1, params_encoder=11176512, params_head=h,
                                       gmac_forward_per_image=0.6686, gmac_inference_per_image=0.3331)
                                  for n, m, h in (("pn_base", 18.8, 0), ("pn_slot_rec_mean", 52.3, 11180736),
                                                  ("pn_sum_w1_rec_mean", 39.9, 11180736), ("pn_slot_rotation", 38.4, 18436),
                                                  ("pn_sum_w1_rotation", 35.5, 18436), ("pn_slot_arcface", 33.1, 294912),
                                                  ("pn_sum_w1_arcface", 19.9, 294912), ("ridge_base", 22.1, 0),
                                                  ("ridge_slot_rec_mean", 55.2, 11180736))])
    tex = TB.cost_table(cost)
    for v in ("18.8", "52.3", "39.9", "2.8", "0.67", "0.33", "11.18"):
        assert v in tex
    assert "\\label{tab:cost}" in tex


def test_refit_head_learns_and_encoder_stays_frozen():
    enc = M.build_encoder("test", seed=0)
    x = torch.randint(0, 256, (4, 8, 3, 84, 84), dtype=torch.uint8)
    before = [p.detach().clone() for p in enc.state_dict().values()]
    r = R.refit(enc, "rotation", x, x, size=96, seed=0, steps=5, batch=8, device="cpu", arch="test")
    assert all(torch.equal(a, b) for a, b in zip(before, enc.state_dict().values()))
    assert set(r) >= {"held_out_loss", "start_loss"} and r["held_out_loss"] > 0


def test_refit_uses_the_same_fresh_head_for_every_encoder():
    a = R.fresh_objective(M.build_encoder("test", 0), "rec_mean", 96, "test", seed=5).head.state_dict()
    b = R.fresh_objective(M.build_encoder("test", 1), "rec_mean", 96, "test", seed=5).head.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
