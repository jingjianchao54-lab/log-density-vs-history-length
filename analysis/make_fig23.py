"""Figures 2 and 3 of the v7 manuscript, redrawn from the archived figure numbers
(v6_figure_numbers.json and Figure_03_Second_Category_numbers.json; means and 95% bootstrap bounds,
2,000 resamples, seed 2026, computed by the v6/v7 pipelines). The only changes from v6: the fusion model
is not plotted and the single-review shares are no longer printed in panel 3(b)."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = Path(sys.argv[1]); out = Path(sys.argv[2])
f2 = json.load(open(src / "15_v6_paper/figures/v6_figure_numbers.json"))["fig2_curves"]
f3 = json.load(open(src / "21_Electronics_submission_v4/analysis_v11/Figure_03_Second_Category_numbers.json"))
R = [10, 30, 50, 70, 100]
C = {"blue": "#0072B2", "orange": "#D55E00", "aqua": "#009E73", "yellow": "#E69F00", "magenta": "#CC79A7", "green": "#56B4E9"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "savefig.dpi": 600, "mathtext.fontset": "stix",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
series = [("SBERT-Text-Tower", C["orange"], "s", "--", True, 1.6), ("LightGCN", C["aqua"], "^", "-", True, 1.6),
          ("BLaIR-Text-Tower", C["magenta"], "v", ":", False, 1.1), ("GF-CF", C["yellow"], "D", "-.", False, 1.1),
          ("MultVAE", C["green"], "P", "--", False, 1.1)]

def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_xticks(R); ax.set_xticklabels([f"{r}%" for r in R]); ax.set_xlabel("Retained history ratio $\\rho$")

def curves(ax, get):
    for key, col, mk, ls, band, lw in series:
        mu, lo, hi = get(key)
        if band: ax.fill_between(R, lo, hi, color=col, alpha=0.16, linewidth=0)
        ax.plot(R, mu, color=col, marker=mk, markersize=4.2 if band else 3.6, linewidth=lw, linestyle=ls, label=key,
                markeredgecolor="white", markeredgewidth=0.5, zorder=3 if band else 2)

# Figure 2: All Beauty, both protocols
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.45), gridspec_kw={"wspace": 0.24})
for ax, prot, title in zip(axes, ["fixed-candidate", "complete-pool ranking"],
                           ["(a) Fixed-candidate ranking (1 positive + 99 negatives)", "(b) Complete-pool ranking (all unseen items)"]):
    curves(ax, lambda k: list(zip(*[p[1:] for p in f2[f"{prot}|{k}"]])))
    ax.set_ylabel("NDCG@10"); ax.set_title(title, loc="left", color=INK); ax.set_ylim(bottom=0); style(ax)
axes[0].legend(ncol=5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.22), columnspacing=1.0, handlelength=2.6)
fig.savefig(out / "Figure_02_Retention_Crossover.png"); plt.close(fig)

# Figure 3: Handmade Products curves and the paired difference in both categories
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.45), gridspec_kw={"wspace": 0.28})
ax = axes[0]
curves(ax, lambda k: list(zip(*f3["curves"][k])))
ax.set_ylabel("NDCG@10 (fixed-candidate)"); ax.set_title("(a) Handmade Products, fixed-candidate ranking", loc="left", color=INK)
ax.set_ylim(bottom=0); style(ax)
ax.legend(ncol=5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.22), columnspacing=1.0, handlelength=2.6)
ax = axes[1]
for (cat, col, mk, ls, dx) in [("All Beauty", C["blue"], "o", "-", -1.0), ("Handmade Products", C["orange"], "s", "--", 1.0)]:
    mu, lo, hi = zip(*f3["diff"][cat]); x = [r + dx for r in R]
    ax.errorbar(x, mu, yerr=[[m - l for m, l in zip(mu, lo)], [h - m for m, h in zip(mu, hi)]], color=col, marker=mk,
                markersize=4.2, linewidth=1.4, linestyle=ls, capsize=2.2, elinewidth=0.9, label=cat,
                markeredgecolor="white", markeredgewidth=0.5)
ax.axhline(0, color=INK2, linewidth=0.7)
ax.set_ylabel("$\\Delta$NDCG@10 (SBERT-Text-Tower $-$ LightGCN)")
ax.set_title("(b) SBERT-Text-Tower minus LightGCN (95% CI)", loc="left", color=INK); style(ax)
ax.legend(frameon=False, loc="lower left")
fig.savefig(out / "Figure_03_Second_Category.png"); plt.close(fig)
print("ok")
