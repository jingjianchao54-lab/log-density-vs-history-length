"""Figures 4 and 5 of the v14 manuscript, drawn from fig4_numbers.json and fig5_numbers.json (computed from the
per-user outputs; 95% percentile bootstrap, 2,000 resamples, seed 2026; pooled values resample users within seeds)."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = {"blue": "#0072B2", "orange": "#D55E00", "green": "#009E73", "sky": "#56B4E9"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "savefig.dpi": 600, "mathtext.fontset": "stix",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
F4 = json.load(open("fig4_numbers.json")); F5 = json.load(open("fig5_numbers.json"))

fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, t, title in zip(axes, ["ab", "hm"], ["(a) All Beauty", "(b) Handmade Products"]):
    d = F4[t]
    ax.axhline(0, color=INK2, linewidth=0.7, zorder=1)
    for i, (s, row) in enumerate(d["seeds"].items()):
        ax.plot([x for x, _ in row], [y for _, y in row], color=C["sky"], linewidth=0.8, alpha=0.75, zorder=2,
                label="Single seed (2026–2030)" if i == 0 else None)
    P = d["pooled"]; xs = [p[0] for p in P]
    ax.fill_between(xs, [p[2] for p in P], [p[3] for p in P], color=C["blue"], alpha=0.16, linewidth=0, zorder=2)
    ax.plot(xs, [p[1] for p in P], color=C["blue"], linewidth=2, marker="o", markersize=4.5, markeredgecolor="white",
            markeredgewidth=0.6, zorder=4, label="Five seeds pooled, 95% interval")
    OFF = {"ab": [(-4, 7), (5, 5), (5, 5), (5, 5), (5, 5)], "hm": [(-22, -13), (2, 8), (5, 5), (6, 3), (6, -10)]}[t]
    for (x, y, lo, hi), q, o in zip(P, ["0.1", "0.3", "0.5", "0.7", "1.0"], OFF):
        ax.annotate(f"q = {q}" if q == "0.1" else q, (x, y), textcoords="offset points", xytext=o, fontsize=6.5, color=INK2)
    gx, gy, glo, ghi = d["global"]
    ax.errorbar([gx], [gy], yerr=[[gy - glo], [ghi - gy]], fmt="s", color=C["orange"], markersize=5, capsize=2.5,
                markeredgecolor="white", markeredgewidth=0.6, elinewidth=1, zorder=5, label="Global truncation, five seeds pooled")
    for k, (x, y, lo, hi) in enumerate(d["tc"]):
        ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt="^", color=C["green"], markersize=4.5, capsize=2,
                    markeredgecolor="white", markeredgewidth=0.5, elinewidth=0.9, zorder=3,
                    label="Time cut, no later interactions (main seed)" if k == 0 else None)
        o = (-11, -2) if not (t == "hm" and k == 1) else (5, 10)
        ax.annotate(f"T{k+1}", (x, y), textcoords="offset points", xytext=o, fontsize=6.5, color=INK2)
    ax.set_title(title, loc="left"); ax.set_xlim(-0.05, 3.0); ax.set_xlabel("Retained interactions per pool item at $\\rho$ = 10%")
    ax.grid(axis="y", color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_ylabel("SBERT-Text-Tower $-$ LightGCN\n(NDCG@10, fixed-candidate)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07), handlelength=1.8, columnspacing=1.2)
fig.savefig("Figure_04_Density.png"); fig.savefig("Figure_04_Density.pdf"); plt.close(fig)

rows = [lab for lab, _ in F5["ab"]]
fig, ax = plt.subplots(figsize=(7.16, 2.55))
for j, (t, col, mk, lab, off) in enumerate([("ab", C["blue"], "o", "All Beauty", -0.14), ("hm", C["orange"], "s", "Handmade Products", 0.14)]):
    for i, (_, (m, lo, hi)) in enumerate(F5[t]):
        y = len(rows) - 1 - i + off
        ax.errorbar([m], [y], xerr=[[m - lo], [hi - m]], fmt=mk, color=col, markersize=4.5, capsize=2, elinewidth=1,
                    markeredgecolor="white", markeredgewidth=0.5, label=lab if i == 0 else None, zorder=3)
ax.axvline(0, color=INK2, linewidth=0.7)
ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows[::-1])
ax.set_xlim(-0.2, 0.01); ax.set_xlabel("Change in SBERT-Text-Tower $-$ LightGCN at $\\rho$ = 10% when only the rest of the log changes (NDCG@10)")
ax.axhspan(-0.5, 0.5, color="#f3f2ef", zorder=0)
ax.text(-0.198, 0.0, "different contrast:\nlater interactions removed", fontsize=6.3, color=INK2, va="center")
ax.grid(axis="x", color=GRID, linewidth=0.5); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower right", frameon=False, bbox_to_anchor=(1.0, 0.62))
fig.savefig("Figure_05_Robustness.png"); fig.savefig("Figure_05_Robustness.pdf"); plt.close(fig)
print("ok")
