#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fig. S2 - power of the pre-projection calibration gate."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "axes.linewidth": 0.8,
    "font.size": 8,
    "mathtext.fontset": "dejavusans",
})

df = pd.read_csv("results/m1_metaphlan/gate_power.csv")
COL = {3: "#7f7f7f", 5: "#1f78b4", 7: "#d62728"}
MK = {3: "o", 5: "s", 7: "^"}

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), sharey=True)
for ax, n in zip(axes, [100, 200]):
    for d in (3, 5, 7):
        g = df[(df.effect_y == d) & (df.n_per_group == n)].sort_values("r_proj")
        ax.plot(g.r_proj, g.power, marker=MK[d], ms=3.2, lw=1.2,
                color=COL[d], label=f"{d}-year effect")
    ax.axhline(0.8, ls="--", lw=0.9, color="0.45", zorder=0)
    ax.axvline(0.3, ls=":", lw=1.0, color="0.25", zorder=0)
    ax.axvline(0.036, ls="-.", lw=0.9, color="#e08214", zorder=0)
    ax.set_xlim(0, 0.92)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Within-cohort correlation (r$_{proj}$)")
    ax.set_title(f"n = {n} per group", fontsize=8, pad=4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.312, 0.965, "gate \u03c1 = 0.3", fontsize=6.5, color="0.25", va="top", ha="left")

axes[0].set_ylabel("Power (two-sided \u03b1 = 0.05)")
axes[0].text(0.03, 0.93, "QinN_2014 (r = 0.036)", fontsize=6.5, color="#e08214", va="top", ha="left")
axes[1].legend(frameon=False, fontsize=7, loc="lower right",
               bbox_to_anchor=(1.0, 0.02))
fig.tight_layout(pad=0.6)
fig.savefig("results/m1_metaphlan/gate_power.png", dpi=600, bbox_inches="tight")
fig.savefig("results/m1_metaphlan/gate_power.pdf", bbox_inches="tight")
print("saved")
