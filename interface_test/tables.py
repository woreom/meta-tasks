"""LaTeX tables, written from the records only."""
import argparse
import json

import numpy as np

from . import summarize as S

OBJ = [("rec_mean", "Reconstruction, pixel mean"), ("rec_sum", "Reconstruction, pixel sum"),
       ("rotation", "Rotation prediction"), ("arcface", "ArcFace margin")]


SUMS = ("sum_w1", "sum_w0p01")


def _w(w):
    """The two weights of the plan, printed from the record: w = 1 and w = lambda / alpha."""
    return "$w=1$" if w == 1 else "$w=\\lambda/\\alpha=1/%d$" % round(1 / w)


def _n(x):
    return "{:,}".format(int(x)).replace(",", "{,}")


def _cell(r, change=True):
    s = "%.2f $\\pm$ %.2f" % (r["mean"], r["sd"])
    return s + (" ($%s%.2f$)" % ("+" if r["delta"] >= 0 else "-", abs(r["delta"])) if change else "")


def row_label(r):
    """Unambiguous row name for the supplementary tables."""
    obj = {"none": "no objective", "rec_mean": "reconstruction (pixel mean)", "rec_sum": "reconstruction (pixel sum)",
           "rotation": "rotation", "arcface": "ArcFace"}[r["objective"]]
    if r["attach"] == "sum":
        how = ", weighted sum, " + _w(r["w"])
    else:
        how = ", slot" if r["attach"] == "slot" else ", equal GPU time" if r["name"].endswith("equal_time") else ""
    return {"pn": "PN, ", "ridge": "Ridge, "}[r["learner"]] + obj + how


def _signed(m, ci):
    return "$%s%.2f\\pm%.2f$" % ("+" if m >= 0 else "-", abs(m), ci)


def interface_table(rows):
    by = {r["name"]: r for r in rows}
    L = ["\\begin{table}[htbp]\\revfloat", "\\centering",
         "\\caption{\\rev{Interface experiment on MiniImageNet, 5-way 5-shot: the same auxiliary loss attached through the "
         "Meta-Task slot or through a conventional weighted sum.}}", "\\label{tab:interface}",
         "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{l|ccc}", "\\toprule",
         " & & \\multicolumn{2}{c}{Weighted sum} \\\\", "Auxiliary objective & Slot & " + " & ".join(_w(by["pn_%s_rec_mean" % t]["w"]) for t in SUMS) + " \\\\", "\\midrule",
         "\\multicolumn{4}{l}{Prototypical Networks} \\\\",
         "None (%s episodes) & \\multicolumn{3}{c}{%s} \\\\" % (_n(by["pn_base"]["episodes"]), _cell(by["pn_base"], False)),
         "None, equal GPU time (%s episodes) & \\multicolumn{3}{c}{%s} \\\\" % (
             _n(by["pn_base_equal_time"]["episodes"]), _cell(by["pn_base_equal_time"]))]
    for o, name in OBJ:
        L.append("%s & %s \\\\" % (name, " & ".join(_cell(by["pn_%s_%s" % (t, o)]) for t in ("slot",) + SUMS)))
    L += ["\\midrule", "\\multicolumn{4}{l}{Ridge-regression learner} \\\\",
          "None (%s episodes) & \\multicolumn{3}{c}{%s} \\\\" % (_n(by["ridge_base"]["episodes"]), _cell(by["ridge_base"], False))]
    for o, name in OBJ:
        if "ridge_slot_" + o in by:
            L.append("%s & %s & -- & -- \\\\" % (name, _cell(by["ridge_slot_" + o])))
    L += ["\\bottomrule", "\\end{tabular}", "\\vspace{1ex}", "",
          "Test accuracy (\\%) over 10,000 fixed test episodes, mean $\\pm$ standard deviation over three seeds; in brackets, the mean "
          "change from the learner's own baseline over the same seeds. Every row of a seed starts from the same weights and sees the same episodes (the equal-time row: for its first 20{,}000). "
          "One $\\lambda$ is used for all slot rows and nothing is tuned per objective. The pixel-sum loss is the pixel-mean loss "
          "multiplied by 27{,}648. Equal GPU time is the GPU time of the slot with averaged reconstruction.", "\\end{table}"]
    return "\n".join(L) + "\n"


def cost_table(cost):
    by = {r["name"]: r for r in cost["rows"]}
    b = by["pn_base"]
    L = ["\\begin{table}[htbp]\\revfloat", "\\centering",
         "\\caption{\\rev{Training cost per 5-way 5-shot 15-query episode (100 images, ResNet-18, $96\\times 96$).}}",
         "\\label{tab:cost}", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{l|ccccc}", "\\toprule",
         "Attachment & Head (M) & GMAC/image & Memory (GB) & ms/episode & Relative time \\\\", "\\midrule"]
    items = [("pn_base", "PN, none")] + [("pn_%s_%s" % (t, o), "PN, %s, %s" % (n, on)) for o, on in (
        ("rec_mean", "reconstruction"), ("rotation", "rotation"), ("arcface", "ArcFace")) for t, n in (("slot", "slot"), ("sum_w1", "weighted sum"))]
    for k, name in items:
        r = by[k]
        L.append("%s & %s & %.2f & %.1f & %.1f & %.1f \\\\" % (name, "--" if not r["params_head"] else "%.2f" % (r["params_head"] / 1e6),
                 r["gmac_forward_per_image"], r["peak_mem_gb"], r["ms_median"], r["ms_median"] / b["ms_median"]))
    L += ["\\bottomrule", "\\end{tabular}", "\\vspace{1ex}", "",
          "Encoder: %.2fM parameters. Forward multiply-accumulates (encoder, head and, for rotation, the second encoder pass); "
          "median time of 200 episodes on one NVIDIA RTX 4090, without episode sampling and augmentation. Test-time cost is that of the base learner in every row "
          "(%.2f GMAC per image)." % (b["params_encoder"] / 1e6, b["gmac_inference_per_image"]), "\\end{table}"]
    return "\n".join(L) + "\n"


CURVE = ("500", "2000", "10000", "20000")


def curve_table(rows):
    """Validation accuracy along training, with the typical size of the auxiliary gradient and step."""
    L = ["\\begin{table}[htbp]\\revfloat", "\\centering", "\\resizebox{\\linewidth}{!}{%",
         "\\begin{tabular}{l|cccc|cc}", "\\hline",
         "Row & %s & $\\|g_{\\mathcal M}\\|/\\|g_{\\mathcal T}\\|$ & step ratio \\\\" % " & ".join(_n(e) for e in CURVE), "\\hline"]
    for r in rows:
        if r["name"].endswith("equal_time"):
            continue
        f = lambda v: "--" if v is None else "%.2f" % v
        g = r["diag"]["gnorm_ratio"]
        L.append("%s & %s & %s & %s \\\\" % (
            row_label(r), " & ".join("%.2f" % r["val"][e] for e in CURVE), f(g) if g is None or g < 100 else "%d" % round(g), f(r["diag"]["step_ratio"])))
    L += ["\\hline", "\\end{tabular}}", "\\vspace{1mm}",
          "\\caption{\\rev{Interface experiment: validation accuracy (\\%) after the given number of training episodes, mean over three seeds. "
          "The last two columns are medians over training: the norm of the auxiliary gradient relative to the learner's, and, for the slot, "
          "the size of the auxiliary step relative to the learner's step.}}", "\\label{sup:curves}", "\\end{table}"]
    return "\n".join(L) + "\n"


def interval_table(rows, contrasts):
    """Every paired change with its interval and the reading fixed before the run."""
    L = ["\\begin{table}[htbp]\\revfloat", "\\centering", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l|cc|c}", "\\hline",
         "Row & Change from the learner's baseline & Reading & Slot minus this row \\\\", "\\hline"]
    for r in rows:
        if r["name"].endswith("_base"):
            continue
        c = [x for x in contrasts if r["attach"] == "sum" and x["objective"] == r["objective"] and x["w"] == r["w"]]
        L.append("%s & %s & %s & %s \\\\" % (row_label(r), _signed(r["delta"], r["delta_ci"]), r["verdict"],
                                           _signed(c[0]["slot_minus_sum"], c[0]["ci"]) if c else "--"))
    L += ["\\hline", "\\end{tabular}}", "\\vspace{1mm}",
          "\\caption{\\rev{Interface experiment: change in test accuracy from the baseline of the same learner, in percentage points, with the "
          "half-width of the paired 95\\% $t$-interval over three seeds, and its reading as fixed before the run (within: the interval stays above "
          "$-1$; worse: it lies below $-1$; inconclusive otherwise). Last column: accuracy of the slot with the same objective minus that of the "
          "weighted sum, paired by seed.}}", "\\label{sup:intervals}", "\\end{table}"]
    return "\n".join(L) + "\n"


def refit_summary(records):
    """Mean held-out loss of a freshly fitted head per encoder, and the paired difference from the baseline encoder."""
    out = {}
    for arm in sorted({r["arm"] for r in records}):
        for o in sorted({r["objective"] for r in records}):
            get = lambda a, k: np.array([r[k] for r in sorted(records, key=lambda r: r["seed"]) if r["arm"] == a and r["objective"] == o])
            loss = get(arm, "held_out_loss")
            m, ci = S._paired(loss - get(arm.split("_")[0] + "_base", "held_out_loss"))
            out.setdefault(arm, {})[o] = dict(loss=float(loss.mean()), accuracy=float(get(arm, "held_out_accuracy").mean()),
                                              minus_base=m, minus_base_ci=ci)
    return out


def headline(rows, contrasts):
    """The numbers quoted in the text."""
    by = {r["name"]: r for r in rows}
    slot = [by["pn_slot_" + o] for o, _ in OBJ]
    ridge = [r for r in rows if r["name"].startswith("ridge_slot")]
    count = lambda rs: {v: sum(r["verdict"] == v for r in rs) for v in ("within", "worse", "inconclusive")}
    d = lambda t: by["pn_%s_rec_sum" % t]["mean"] - by["pn_%s_rec_mean" % t]["mean"]
    out = dict(slot_min=min(r["delta"] for r in slot), slot_max=max(r["delta"] for r in slot), verdicts_slot=count(slot),
               ridge_min=min(r["delta"] for r in ridge), ridge_max=max(r["delta"] for r in ridge), verdicts_ridge=count(ridge),
               slot_units_change=d("slot"), slot_above_sum=sum(c["slot_minus_sum"] > 0 for c in contrasts), slot_pairs=len(contrasts),
               pn_base=by["pn_base"]["mean"], pn_equal_time=by["pn_base_equal_time"]["mean"],
               slot_rec_minus_equal_time=by["pn_slot_rec_mean"]["mean"] - by["pn_base_equal_time"]["mean"])
    for t in SUMS:
        rs = [by["pn_%s_%s" % (t, o)] for o, _ in OBJ]
        out.update({t + "_min": min(r["delta"] for r in rs), t + "_max": max(r["delta"] for r in rs), "verdicts_" + t: count(rs),
                    t + "_units_change": d(t)})
        ordinary = [by["pn_%s_%s" % (t, o)]["delta"] for o, _ in OBJ if o != "rec_sum"]
        out.update({t + "_ordinary_min": min(ordinary), t + "_ordinary_max": max(ordinary)})
    for e in ("500", "20000"):
        out["arcface_sum_w1_minus_base_val_" + e] = by["pn_sum_w1_arcface"]["val"][e] - by["pn_base"]["val"][e]
        out["arcface_minus_base_val_" + e] = by["pn_slot_arcface"]["val"][e] - by["pn_base"]["val"][e]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--refit")
    a = ap.parse_args()
    r = S.rows(a.runs, [0, 1, 2])
    con = S.contrasts(r)
    for name, tex in (("tab_interface", interface_table(r)), ("tab_cost", cost_table(json.load(open(a.cost)))), ("tab_curves", curve_table(r)),
                      ("tab_intervals", interval_table(r, con))):
        with open("%s/%s.tex" % (a.dest, name), "w") as f:
            f.write(tex)
    out = headline(r, con)
    if a.refit:
        out["refit"] = refit_summary(json.load(open(a.refit)))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
