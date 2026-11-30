"""LaTeX tables, written from the records only."""
import argparse
import json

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


def interface_table(rows):
    by = {r["name"]: r for r in rows}
    L = ["\\begin{table}[htbp]\\revfloat", "\\centering",
         "\\caption{\\rev{Interface experiment on MiniImageNet, 5-way 5-shot: the same auxiliary loss attached through the "
         "Meta-Task slot or through a conventional weighted sum.}}", "\\label{tab:interface}",
         "\\setlength{\\tabcolsep}{4pt}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l|ccc}", "\\toprule",
         "Auxiliary objective & Slot & " + " & ".join("Weighted sum, %s" % _w(by["pn_%s_rec_mean" % t]["w"]) for t in SUMS) + " \\\\", "\\midrule",
         "\\multicolumn{4}{l}{Prototypical Networks} \\\\",
         "None (%s episodes) & \\multicolumn{3}{c}{%s} \\\\" % (_n(by["pn_base"]["episodes"]), _cell(by["pn_base"], False)),
         "None, GPU time of the reconstruction slot (%s episodes) & \\multicolumn{3}{c}{%s} \\\\" % (
             _n(by["pn_base_equal_time"]["episodes"]), _cell(by["pn_base_equal_time"]))]
    for o, name in OBJ:
        L.append("%s & %s \\\\" % (name, " & ".join(_cell(by["pn_%s_%s" % (t, o)]) for t in ("slot",) + SUMS)))
    L += ["\\midrule", "\\multicolumn{4}{l}{Ridge-regression learner} \\\\",
          "None (%s episodes) & \\multicolumn{3}{c}{%s} \\\\" % (_n(by["ridge_base"]["episodes"]), _cell(by["ridge_base"], False))]
    for o, name in OBJ:
        if "ridge_slot_" + o in by:
            L.append("%s & %s & -- & -- \\\\" % (name, _cell(by["ridge_slot_" + o])))
    L += ["\\bottomrule", "\\end{tabular}}", "\\vspace{1ex}", "",
          "Test accuracy (\\%) over 10,000 fixed test episodes, mean $\\pm$ standard deviation over three seeds; in brackets, the mean "
          "change from the learner's own baseline over the same seeds. Every row of a seed starts from the same weights and sees the same episodes. "
          "One $\\lambda$ is used for all slot rows and nothing is tuned per objective. The pixel-sum loss is the pixel-mean loss "
          "multiplied by 27{,}648.", "\\end{table}"]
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
          "median time of 200 episodes on one NVIDIA RTX 4090, without data loading. Test-time cost is that of the base learner in every row "
          "(%.2f GMAC per image)." % (b["params_encoder"] / 1e6, b["gmac_inference_per_image"]), "\\end{table}"]
    return "\n".join(L) + "\n"


CURVE = ("500", "2000", "10000", "20000")


def curve_table(rows):
    """Validation accuracy along training, with the typical size of the auxiliary gradient and step."""
    L = ["\\begin{table}[htbp]\\revfloat", "\\centering", "\\resizebox{\\linewidth}{!}{%",
         "\\begin{tabular}{l|cccc|cc}", "\\hline",
         "Row & %s & $\\|g_{\\mathcal M}\\|/\\|g_{\\mathcal T}\\|$ & step ratio \\\\" % " & ".join(_n(e) for e in CURVE), "\\hline"]
    names = {"none": "none", "rec_mean": "reconstruction, mean", "rec_sum": "reconstruction, sum", "rotation": "rotation", "arcface": "ArcFace"}
    for r in rows:
        if r["name"].endswith("equal_time"):
            continue
        att = "" if r["attach"] == "none" else ", slot" if r["attach"] == "slot" else ", sum, " + _w(r["w"])
        f = lambda v: "--" if v is None else "%.2f" % v
        g = r["diag"]["gnorm_ratio"]
        L.append("%s, %s%s & %s & %s & %s \\\\" % ({"pn": "PN", "ridge": "Ridge"}[r["learner"]], names[r["objective"]], att,
                 " & ".join("%.2f" % r["val"][e] for e in CURVE), f(g) if g is None or g < 100 else "%d" % round(g), f(r["diag"]["step_ratio"])))
    L += ["\\hline", "\\end{tabular}}", "\\vspace{1mm}",
          "\\caption{\\rev{Interface experiment: validation accuracy (\\%) after the given number of training episodes, mean over three seeds. "
          "The last two columns are medians over training: the norm of the auxiliary gradient relative to the learner's, and, for the slot, "
          "the size of the auxiliary step relative to the learner's step.}}", "\\label{sup:curves}", "\\end{table}"]
    return "\n".join(L) + "\n"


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
    for e in ("500", "20000"):
        out["arcface_minus_base_val_" + e] = by["pn_slot_arcface"]["val"][e] - by["pn_base"]["val"][e]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    r = S.rows(a.runs, [0, 1, 2])
    for name, tex in (("tab_interface", interface_table(r)), ("tab_cost", cost_table(json.load(open(a.cost)))), ("tab_curves", curve_table(r))):
        with open("%s/%s.tex" % (a.dest, name), "w") as f:
            f.write(tex)
    print(json.dumps(headline(r, S.contrasts(r)), indent=1))


if __name__ == "__main__":
    main()
