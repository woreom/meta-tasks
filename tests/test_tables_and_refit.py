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


def test_curve_table_numbers_come_from_the_validation_records():
    rows = _rows()
    for k, r in enumerate(rows):
        r["val"] = {e: v + k / 100 for e, v in r["val"].items()}
        r["diag"] = dict(gnorm_ratio=0.1234, step_ratio=0.0456, aux_step_max=2e-6)
    tex = TB.curve_table(rows)
    nums = set(re.findall(r"\d+\.\d\d", tex))
    want = {"%.2f" % v for r in rows for v in r["val"].values()} | {"0.12", "0.05", "%.2f" % 0.0456, "%.2f" % 0.1234}
    assert nums <= want
    for name in ("pn_base", "pn_slot_arcface", "ridge_slot_arcface"):
        r = [x for x in rows if x["name"] == name][0]
        assert all("%.2f" % v in tex for v in r["val"].values())
    assert "\\label{sup:curves}" in tex


def test_headline_numbers_are_derived_from_rows_and_contrasts():
    rows = _rows()
    con = [dict(objective=o, w=w, slot_minus_sum=d, ci=0.2, slot_minus_sum_per_seed=[d] * 3)
           for o, w, d in (("rec_sum", 1.0, 10.0), ("rec_sum", 0.01, 4.0), ("rotation", 1.0, -0.2))]
    h = TB.headline(rows, con)
    by = {r["name"]: r for r in rows}
    assert h["slot_min"] == pytest.approx(min(by["pn_slot_" + o]["delta"] for o in ("rec_mean", "rec_sum", "rotation", "arcface")))
    assert h["slot_units_change"] == pytest.approx(by["pn_slot_rec_sum"]["mean"] - by["pn_slot_rec_mean"]["mean"])
    assert h["sum_w1_units_change"] == pytest.approx(by["pn_sum_w1_rec_sum"]["mean"] - by["pn_sum_w1_rec_mean"]["mean"])
    assert h["slot_above_sum"] == 2 and h["slot_pairs"] == 3
    assert h["verdicts_slot"]["within"] == 4


def test_interval_table_prints_every_paired_interval_and_reading():
    rows = _rows()
    for k, r in enumerate(rows):
        r["delta_ci"] = 1.5 + k / 100
        r["verdict"] = ("within", "worse", "inconclusive")[k % 3]
    con = [dict(objective=r["objective"], w=r["w"], slot_minus_sum=-2.0 - k / 100, ci=0.5 + k / 100, slot_minus_sum_per_seed=[0.0] * 3)
           for k, r in enumerate(x for x in rows if x["attach"] == "sum")]
    tex = TB.interval_table(rows, con)
    for r in rows:
        if r["name"].endswith("_base"):
            continue  # a baseline has no change from itself
        line = [l for l in tex.splitlines() if l.startswith(TB.row_label(r) + " &")]
        assert len(line) == 1, TB.row_label(r)
        cells = [c.strip(" \\") for c in line[0].split("&")]
        assert "%.2f" % abs(r["delta"]) in cells[1] and "%.2f" % r["delta_ci"] in cells[1]
        assert ("-" in cells[1]) == (r["delta"] < 0)
        assert cells[2] == r["verdict"]
        if r["attach"] == "sum":
            c = [x for x in con if x["objective"] == r["objective"] and x["w"] == r["w"]][0]
            assert "%.2f" % abs(c["slot_minus_sum"]) in cells[3] and "%.2f" % c["ci"] in cells[3] and "-" in cells[3]
        else:
            assert cells[3] == "--"
    assert "\\label{sup:intervals}" in tex and tex.count("\\revfloat") == 1


def test_row_labels_are_unique():
    labels = [TB.row_label(r) for r in _rows()]
    assert len(set(labels)) == len(labels)


def test_headline_gives_ranges_over_the_losses_of_ordinary_scale():
    rows = _rows()
    by = {r["name"]: r for r in rows}
    con = [dict(objective="rotation", w=1.0, slot_minus_sum=-0.2, ci=0.2, slot_minus_sum_per_seed=[-0.2] * 3)]
    h = TB.headline(rows, con)
    for t in ("sum_w1", "sum_w0p01"):
        d = [by["pn_%s_%s" % (t, o)]["delta"] for o in ("rec_mean", "rotation", "arcface")]
        assert h[t + "_ordinary_min"] == pytest.approx(min(d)) and h[t + "_ordinary_max"] == pytest.approx(max(d))


def test_headline_gives_the_early_and_late_change_of_the_weighted_arcface_sum():
    rows = _rows()
    by = {r["name"]: r for r in rows}
    by["pn_sum_w1_arcface"]["val"] = {"500": 31.0, "2000": 1.0, "10000": 1.0, "20000": 40.0}
    h = TB.headline(rows, [dict(objective="rotation", w=1.0, slot_minus_sum=0.0, ci=0.0, slot_minus_sum_per_seed=[0.0] * 3)])
    assert h["arcface_sum_w1_minus_base_val_500"] == pytest.approx(31.0 - by["pn_base"]["val"]["500"])
    assert h["arcface_sum_w1_minus_base_val_20000"] == pytest.approx(40.0 - by["pn_base"]["val"]["20000"])


def test_refit_summary_is_the_mean_over_seeds_and_the_paired_difference_from_the_baseline():
    rec = [dict(arm=a, seed=s, objective="rec_mean", held_out_loss=v + s / 10, held_out_accuracy=0.0)
           for a, v in (("pn_base", 1.0), ("pn_slot_rec_mean", 0.7)) for s in (0, 1, 2)]
    s = TB.refit_summary(rec)
    assert s["pn_slot_rec_mean"]["rec_mean"]["loss"] == pytest.approx(0.8)
    assert s["pn_slot_rec_mean"]["rec_mean"]["minus_base"] == pytest.approx(-0.3)
    assert s["pn_slot_rec_mean"]["rec_mean"]["minus_base_ci"] == pytest.approx(0.0, abs=1e-9)


def test_tables_with_the_caption_on_top_are_not_scaled():
    """sn-jnl.cls cannot compile \\resizebox below a caption, so these tables must fit by themselves."""
    tex = TB.interface_table(_rows())
    assert tex.index("\\caption") < tex.index("\\begin{tabular}") and "\\resizebox" not in tex


def test_table_notes_state_the_exceptions():
    note = TB.interface_table(_rows())
    assert "for its first 20{,}000" in note  # the equal-time row trains longer than the others
    cost = dict(rows=[dict(name=n, ms_median=10.0, peak_mem_gb=1.0, params_encoder=1, params_head=h, gmac_forward_per_image=0.1, gmac_inference_per_image=0.1)
                      for n, h in [("pn_base", 0)] + [("pn_%s_%s" % (t, o), 1) for o in ("rec_mean", "rotation", "arcface") for t in ("slot", "sum_w1")]])
    tex = TB.cost_table(cost)
    assert "without episode sampling and augmentation" in tex and "data loading" not in tex
