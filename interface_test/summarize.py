"""Tables from the JSON records. Nothing is typed by hand."""
import argparse
import csv
import json
import os

import numpy as np

MARGIN = 1.0  # points; fixed before the run


def _load(out, name, seed):
    with open(os.path.join(out, "%s_s%d.json" % (name, seed))) as f:
        return json.load(f)


def rows(out, seeds):
    names = sorted({f.rsplit("_s", 1)[0] for f in os.listdir(out) if f.endswith(".json") and "_s" in f})
    rec = {n: [_load(out, n, s) for s in seeds] for n in names}
    res = []
    for n in names:
        arm = rec[n][0]["arm"]
        acc = np.array([r["test"]["acc"] for r in rec[n]])
        base = np.array([r["test"]["acc"] for r in rec[arm["learner"] + "_base"]])
        d = acc - base
        res.append(dict(name=n, learner=arm["learner"], attach=arm["attach"], w=arm.get("w"), objective=arm["objective"],
                        episodes=rec[n][0]["episodes"], per_seed=acc.tolist(), mean=float(acc.mean()),
                        sd=float(acc.std(ddof=1)), delta=float(d.mean()), delta_per_seed=d.tolist(),
                        within_margin=bool(d.mean() >= -MARGIN), selected=[r["selected_episode"] for r in rec[n]],
                        val={str(v["episode"]): float(np.mean([[w["acc"] for w in r["val"] if w["episode"] == v["episode"]][0]
                                                               for r in rec[n]])) for v in rec[n][0]["val"]}))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    r = rows(a.out, a.seeds)
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "episodes", "mean", "sd", "delta", "within_margin"] + ["seed%d" % s for s in a.seeds])
        for x in r:
            w.writerow([x["name"], x["episodes"], "%.2f" % x["mean"], "%.2f" % x["sd"], "%+.2f" % x["delta"], x["within_margin"]]
                       + ["%.2f" % v for v in x["per_seed"]])
    with open(os.path.join(a.out, "summary.json.txt"), "w") as f:
        json.dump(r, f, indent=1)
    for x in r:
        print("%-28s %6.2f +- %.2f  delta %+.2f" % (x["name"], x["mean"], x["sd"], x["delta"]))


if __name__ == "__main__":
    main()
