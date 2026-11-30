"""Tables from the JSON records. Nothing is typed by hand."""
import argparse
import csv
import json
import os

import numpy as np
from scipy import stats

MARGIN = 1.0  # points; fixed before the run


def _load(out, name, seed):
    with open(os.path.join(out, "%s_s%d.json" % (name, seed))) as f:
        return json.load(f)


def _paired(d):
    """Mean and half-width of the 95% t-interval of paired differences."""
    d = np.asarray(d, dtype=float)
    return float(d.mean()), float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))


def _verdict(mean, ci):
    if mean - ci >= -MARGIN:
        return "within"
    return "worse" if mean + ci < -MARGIN else "inconclusive"


def _same_source(rec):
    def key(r):
        c = json.loads(json.dumps(r["config"]))
        c["interface_test"].pop("equal_time_episodes", None)  # only the length of its own row, checked below
        return r["code"], json.dumps(c, sort_keys=True)
    if len({key(r) for v in rec.values() for r in v}) > 1:
        raise ValueError("records come from different code or configs")
    if any(len({r["episodes"] for r in v}) > 1 for v in rec.values()):
        raise ValueError("seeds of one row have different lengths")


def _diag(recs):
    d = [x for r in recs for x in r["diagnostics"]]
    g = [x["norm_g_M"] / x["norm_g_T"] for x in d if x.get("norm_g_T")]
    s = [x["aux_step_rms"] / x["learner_step_rms"] for x in d if x.get("aux_step_rms")]
    m = [x["aux_step_max"] for x in d if x.get("aux_step_max")]
    return dict(gnorm_ratio=float(np.median(g)) if g else None, step_ratio=float(np.median(s)) if s else None,
                aux_step_max=float(max(m)) if m else None)


def rows(out, seeds):
    names = sorted({f.rsplit("_s", 1)[0] for f in os.listdir(out) if f.endswith(".json") and "_s" in f})
    rec = {n: [_load(out, n, s) for s in seeds] for n in names}
    _same_source(rec)
    res = []
    for n in names:
        arm = rec[n][0]["arm"]
        acc = np.array([r["test"]["acc"] for r in rec[n]])
        base = np.array([r["test"]["acc"] for r in rec[arm["learner"] + "_base"]])
        d = acc - base
        m, ci = _paired(d)
        res.append(dict(name=n, learner=arm["learner"], attach=arm["attach"], w=arm.get("w"), objective=arm["objective"],
                        episodes=rec[n][0]["episodes"], per_seed=acc.tolist(), mean=float(acc.mean()),
                        sd=float(acc.std(ddof=1)), delta=m, delta_ci=ci, delta_per_seed=d.tolist(),
                        verdict=_verdict(m, ci), selected=[r["selected_episode"] for r in rec[n]], diag=_diag(rec[n]),
                        val={str(v["episode"]): float(np.mean([[w["acc"] for w in r["val"] if w["episode"] == v["episode"]][0]
                                                               for r in rec[n]])) for v in rec[n][0]["val"]}))
    return res


def contrasts(rs):
    """Slot minus weighted sum, paired by seed, for every objective and weight."""
    by, out = {r["name"]: r for r in rs}, []
    for r in rs:
        if r["attach"] == "sum":
            s = by["%s_slot_%s" % (r["learner"], r["objective"])]
            d = np.array(s["per_seed"]) - np.array(r["per_seed"])
            m, ci = _paired(d)
            out.append(dict(objective=r["objective"], w=r["w"], slot_minus_sum=m, ci=ci, slot_minus_sum_per_seed=d.tolist()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    r = rows(a.out, a.seeds)
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "episodes", "mean", "sd", "delta", "delta_ci", "verdict"] + ["seed%d" % s for s in a.seeds])
        for x in r:
            w.writerow([x["name"], x["episodes"], "%.2f" % x["mean"], "%.2f" % x["sd"], "%+.2f" % x["delta"], "%.2f" % x["delta_ci"], x["verdict"]]
                       + ["%.2f" % v for v in x["per_seed"]])
    with open(os.path.join(a.out, "summary.json.txt"), "w") as f:
        json.dump(dict(rows=r, contrasts=contrasts(r)), f, indent=1)
    for x in r:
        print("%-28s %6.2f +- %.2f  delta %+.2f +- %.2f  %s" % (x["name"], x["mean"], x["sd"], x["delta"], x["delta_ci"], x["verdict"]))
    for c in contrasts(r):
        print("slot - sum  %-10s w=%-5g %+.2f +- %.2f" % (c["objective"], c["w"], c["slot_minus_sum"], c["ci"]))


if __name__ == "__main__":
    main()
