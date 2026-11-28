"""Step 3: summary statistics, Wilcoxon tests and Figures 2-4.
Run after src/run_conformal.py:  python src/make_results.py"""
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
plt.rcParams.update({"font.family": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 10, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
S = pd.read_csv("results/sets_splits.csv"); A = pd.read_csv("results/alerts_splits.csv"); M = pd.read_csv("results/models_auc.csv")
R = {}
W = [2, 4, 6, 8, 10, 12]
LAB = {"disability": {"Y": "Disability: yes", "N": "Disability: no"}, "gender": {"F": "Women", "M": "Men"},
       "imd3": {"bas": "IMD low", "moyen": "IMD middle", "haut": "IMD high", "inconnu": "IMD unknown"},
       "age2": {"0-35": "Age 0-35", "35+": "Age 35+"}}
MODES = {"marginal": "Marginal", "groupe": "Mondrian group", "groupe×classe": "EquiWarn"}

# ---- predictive performance
piv = M.pivot_table(index="week", columns="model", values="AUC").round(3)
R["auc"] = piv.to_dict()
# ---- coverage summaries
def summ(model):
    d = S[S.model == model]
    g = d.groupby(["week", "group", "value", "mode"]).agg(cov=("cov_atrisk", "mean"),
            lo=("cov_atrisk", lambda v: v.quantile(.025)), hi=("cov_atrisk", lambda v: v.quantile(.975)),
            n=("n", "mean"), dec=("decided", "mean"), cov_all=("cov_all", "mean")).reset_index()
    return g
G = {m: summ(m) for m in S.model.unique()}
out = {}
for m, g in G.items():
    rows = {}
    for w in W:
        for mode in MODES:
            x = g[(g.week == w) & (g["mode"] == mode)]
            worst = x.loc[x["cov"].idxmin()]
            d = g[(g.week == w) & (g["mode"] == mode) & (g.group == "disability")]
            rows[f"{w}|{mode}"] = dict(worst_cov=round(worst["cov"], 3), worst=LAB[worst.group][worst.value],
                                     lo=round(worst.lo, 3), hi=round(worst.hi, 3),
                                     decided=round((d.dec * d.n).sum() / d.n.sum(), 3),
                                     cov_all=round((d.cov_all * d.n).sum() / d.n.sum(), 3),
                                     cov_atrisk_overall=None)
    out[m] = rows
R["cov"] = out
# overall at-risk coverage (all students) for LightGBM marginal: weighted over disability groups of at-risk counts approximated by n * at-risk share -> use disability groups' at-risk cov weighted by n
# per-group table for LightGBM at weeks 4 and 12
gl = G["LightGBM"]
tab = {}
for w in (4, 12):
    for grp, vals in LAB.items():
        for v, lab in vals.items():
            r = {}
            for mode in MODES:
                x = gl[(gl.week == w) & (gl.group == grp) & (gl.value == v) & (gl["mode"] == mode)].iloc[0]
                r[mode] = (round(x["cov"], 3), round(x.lo, 3), round(x.hi, 3), int(round(x.n)))
            tab[f"{w}|{lab}"] = r
R["group_table"] = tab
# ---- Wilcoxon: marginal vs EquiWarn, and marginal < 0.90
d = S[S.model == "LightGBM"]
cells = []
for (w, grp, v), x in d.groupby(["week", "group", "value"]):
    a = x[x["mode"] == "marginal"].sort_values("split").cov_atrisk.values
    b = x[x["mode"] == "groupe×classe"].sort_values("split").cov_atrisk.values
    p_pair = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
    p_below_m = wilcoxon(a - 0.9, alternative="less").pvalue
    p_below_e = wilcoxon(b - 0.9, alternative="less").pvalue
    cells.append(dict(week=w, group=grp, value=v, mean_m=a.mean(), mean_e=b.mean(), p_pair=p_pair,
                      below_m=p_below_m < 0.01, below_e=p_below_e < 0.01))
C = pd.DataFrame(cells)
R["wilcoxon"] = dict(n_cells=len(C), n_below_marginal=int(C.below_m.sum()), n_below_equiwarn=int(C.below_e.sum()),
                     n_pair_sig=int((C.p_pair < 0.01).sum()),
                     worst_cells=C.sort_values("mean_m").head(6)[["week", "group", "value", "mean_m", "mean_e", "p_pair"]].round(4).to_dict("records"))
# ---- alerts
a = A[(A.model == "LightGBM")]
al = a.groupby(["alpha", "week", "group", "value", "rule"]).agg(fdr=("fdr", "mean"), viol=("violation", "mean"),
        recall=("recall", "mean"), flagged=("flagged", "mean")).reset_index()
R["alerts_overall"] = al[al.group == "all"].round(3).to_dict("records")
R["alerts_groups"] = al[(al.group != "all") & (al.week.isin([8, 12])) & (al.alpha == 0.2)].round(3).to_dict("records")
R["alerts_maxviol_global_by_group"] = al[(al.group != "all") & (al.rule == "LTT global") & (al.alpha == 0.2)].sort_values("viol", ascending=False).head(8).round(3).to_dict("records")
R["alerts_maxviol_pergroup"] = float(al[(al.group != "all") & (al.rule == "LTT per group")].viol.max())
json.dump(R, open("results/results.json", "w"), indent=1, default=str)

# ================= FIGURES =================
cw = 8.2 / 2.54
# Fig 2: at-risk coverage, worst groups
from matplotlib.lines import Line2D
fig, ax = plt.subplots(figsize=(cw, 3.2))
sty = {"marginal": ("-", "o"), "groupe": (":", "^"), "groupe×classe": ("--", "s")}
cols = {("imd3", "inconnu"): "#B2182B", ("age2", "35+"): "#2166AC"}
for (grp, v), col in cols.items():
    for mode in ("marginal", "groupe×classe"):
        x = gl[(gl.group == grp) & (gl.value == v) & (gl["mode"] == mode)].sort_values("week")
        off = -0.25 if mode == "marginal" else 0.25
        ax.errorbar(x.week + off, x["cov"], yerr=[x["cov"] - x.lo, x.hi - x["cov"]], fmt=sty[mode][1], ls=sty[mode][0],
                    color=col, ms=3.5, lw=1, elinewidth=0.6, capsize=1.5)
ax.axhline(0.9, color="black", lw=0.8)
ax.set_xticks(W); ax.set_xlabel("Decision week"); ax.set_ylabel("Coverage of at-risk students")
ax.set_ylim(0.70, 1.0); ax.grid(alpha=0.25, lw=0.5)
h = [Line2D([], [], color="#B2182B", lw=2), Line2D([], [], color="#2166AC", lw=2),
     Line2D([], [], color="black", ls="-", marker="o", ms=3.5, lw=1), Line2D([], [], color="black", ls="--", marker="s", ms=3.5, lw=1)]
ax.legend(h, ["IMD unknown", "Age 35+", "Marginal", "EquiWarn"], fontsize=10, loc="upper center",
          bbox_to_anchor=(0.45, -0.22), ncol=2, frameon=False, handlelength=2.0, columnspacing=1.5, handletextpad=0.4)
fig.subplots_adjust(left=0.16, right=0.98, top=0.97, bottom=0.34); fig.savefig("figures/fig2_coverage.png", dpi=400)
# Fig 3: decided share
fig, ax = plt.subplots(figsize=(cw, 2.2))
for mode, (ls, mk) in sty.items():
    vals = [out["LightGBM"][f"{w}|{mode}"]["decided"] for w in W]
    ax.plot(W, vals, ls=ls, marker=mk, ms=3.5, lw=1, color="black", label=MODES[mode])
ax.set_xticks(W); ax.set_xlabel("Decision week"); ax.set_ylabel("Students decided")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=9, frameon=False)
fig.tight_layout(pad=0.2); fig.savefig("figures/fig3_decided.png", dpi=400, bbox_inches="tight", pad_inches=0.03)
# Fig 4: false alerts by group, week 8, alpha 0.20
w = 8
order = [("gender", "F"), ("gender", "M"), ("age2", "35+"), ("age2", "0-35"), ("imd3", "inconnu"), ("imd3", "haut"),
         ("imd3", "moyen"), ("imd3", "bas"), ("disability", "Y"), ("disability", "N")]
labs = [LAB[g][v].replace("Disability: ", "Disab. ") for g, v in order]
fg = [al[(al.alpha == .2) & (al.week == w) & (al.group == g) & (al.value == v) & (al.rule == "LTT global")].fdr.item() for g, v in order]
fp = [al[(al.alpha == .2) & (al.week == w) & (al.group == g) & (al.value == v) & (al.rule == "LTT per group")].fdr.item() for g, v in order]
y = np.arange(len(order))
fig, ax = plt.subplots(figsize=(cw, 3.3))
ax.barh(y - 0.2, fg, 0.38, color="#9E9E9E", label="Global LTT threshold")
ax.barh(y + 0.2, fp, 0.38, color="#2166AC", label="Per-group LTT threshold")
ax.axvline(0.2, color="black", lw=0.8); ax.text(0.205, -1.0, "α = 0.20", fontsize=10, va="center")
ax.text(0.005, 4.2, "no alert issued", fontsize=10, va="center", color="#2166AC")
ax.set_yticks(y); ax.set_yticklabels(labs); ax.set_ylim(len(order) - 0.5, -1.6)
ax.set_xlabel("False-alert rate among flagged students"); ax.set_xlim(0, 0.32)
ax.legend(fontsize=10, frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=1); ax.grid(axis="x", alpha=0.25, lw=0.5)
fig.tight_layout(pad=0.2); fig.savefig("figures/fig4_alerts.png", dpi=400, bbox_inches="tight", pad_inches=0.03)
print(json.dumps({k: R[k] for k in ("auc", "wilcoxon", "alerts_maxviol_pergroup")}, indent=1, default=str))
for m in out:
    print(m); [print(" ", k, v) for k, v in out[m].items()]
