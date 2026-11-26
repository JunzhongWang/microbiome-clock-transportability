#!/usr/bin/env python3
"""跨实现验证的图（npj Aging 投稿版：183 mm 全宽、字号 >= 8 pt）

图 2（主图，183 mm × 约 137 mm，300 dpi）
  a  随机 5 折 CV：六种实现的年龄段 R²
  b  按研究分组 5 折 CV：同上（更严格）
  c  留一研究投影：逐研究 r 的分布
  d  校准门通过率与投影偏移
附加文件图 S1  实现间预测一致性（183 mm 宽，单独成页）

排版规则：图按印刷尺寸绘制（183 mm 满页宽），全部文字在 1:1 下 >= 8 pt；
图例上收到 (a)(b) 之上共用一份（该图例只描述 a/b 两个面板），避免 (a) 面板内放 7 项图例把曲线挤扁。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results/m1_multiclock")
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]   # 图件全英文，统一 Arial（Nature 推荐）
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 8
plt.rcParams["axes.linewidth"] = 0.7
plt.rcParams["xtick.major.width"] = 0.7
plt.rcParams["ytick.major.width"] = 0.7
plt.rcParams["pdf.fonttype"] = 42
# mathtext 默认走 DejaVu（$R^2$ / $r$），与 Arial 混排会被生产环节视为字体不一致；
# 改为 Arial 本体 + Arial 斜体，图内只剩 ArialMT / Arial-ItalicMT 两个字体。
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Arial"
plt.rcParams["mathtext.it"] = "Arial:italic"
plt.rcParams["mathtext.bf"] = "Arial:bold"   # 投稿图件：TrueType 嵌入（Nature 不接受 Type3）
plt.rcParams["ps.fonttype"] = 42

FIG_W = 7.18        # 183 mm
FS_TICK, FS_LAB, FS_TTL, FS_ANN = 8.0, 8.5, 9.0, 8.0

LABEL = {"EN": "Elastic Net", "RF": "Random Forest", "GBM": "Gradient Boosting",
         "DNN": "Deep NN", "SVR": "SVR (RBF)", "RFg": "Random Forest (genus)"}
COLOR = {"EN": "#2F6DB5", "RF": "#1D9E75", "GBM": "#D9822B",
         "DNN": "#A32D2D", "SVR": "#6B5CA5", "RFg": "#8C6D31"}
ORDER = ["EN", "RF", "GBM", "DNN", "SVR", "RFg"]
BANDS = ["儿童 <18", "青年 18-40", "中年 40-70", "老年 60+", "全跨度 0-107"]
BANDS_EN = ["<18", "18–39", "40–70", "60+", "0–107"]

band = pd.read_csv(os.path.join(RES, "band_performance.csv"))
loso = pd.read_csv(os.path.join(RES, "loso_projection.csv"))
summ = pd.read_csv(os.path.join(RES, "summary.csv")).set_index("impl")
conc = pd.read_csv(os.path.join(RES, "interclock_concordance.csv"))

fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 5.45), dpi=300)
(axA, axB), (axC, axD) = axes

for ax, scheme, tag in [(axA, "random", "a"), (axB, "group", "b")]:
    for k in ORDER:
        vals = []
        for b in BANDS:
            s = band[(band.impl == k) & (band.cv == scheme) & (band.band == b)]
            vals.append(s.r2.iloc[0] if len(s) else np.nan)
        ax.plot(range(len(BANDS)), vals, "-o", color=COLOR[k], lw=1.1, ms=3.4,
                label=LABEL[k], zorder=3, markeredgewidth=0)
    ax.axhline(0, color="#777", lw=0.7, zorder=1)
    ax.axhline(0.444, color="#A32D2D", ls="--", lw=0.8, zorder=1,
               label="Published clock ($R^2$ = 0.444)")
    ax.axvspan(1.5, 2.5, color="#F0F0F0", zorder=0)
    ax.set_xticks(range(len(BANDS)))
    ax.set_xticklabels(BANDS_EN, fontsize=FS_TICK)
    ax.set_xlim(-0.35, 4.35)
    ax.set_ylim(-0.74, 0.72)
    ax.set_xlabel("Age band (years)", fontsize=FS_LAB)
    ax.set_ylabel("Cross-validated $R^2$", fontsize=FS_LAB)
    ax.set_title(f"({tag}) {'Random' if scheme=='random' else 'Study-grouped'} 5-fold CV",
                 fontsize=FS_TTL, pad=4, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=FS_TICK)
    ax.grid(axis="y", color="#EFEFEF", lw=0.5)
    ax.set_axisbelow(True)

# (c) LOSO
rng = np.random.RandomState(0)
for i, k in enumerate(ORDER):
    v = loso[loso.impl == k]["r_proj"].values
    axC.scatter(v, np.full_like(v, i) + rng.uniform(-0.13, 0.13, len(v)),
                s=6, color=COLOR[k], alpha=0.5, edgecolors="none", zorder=3)
    axC.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color=COLOR[k], lw=1.8, zorder=4)
axC.axvline(0.3, color="#A32D2D", ls="--", lw=0.8)
axC.axvline(0, color="#777", lw=0.7)
axC.text(0.315, 5.45, "gate 0.3", fontsize=FS_ANN, color="#A32D2D")
axC.set_yticks(range(len(ORDER)))
axC.set_yticklabels(["EN", "RF", "GBM", "DNN", "SVR", "RFg"], fontsize=FS_TICK)
axC.set_ylim(-0.6, 5.85)
axC.set_xlim(-0.5, 0.85)
axC.set_xlabel("Within-study $r$ (predicted vs. age)", fontsize=FS_LAB)
axC.set_title("(c) Leave-one-study-out projection", fontsize=FS_TTL, pad=4, loc="left")
axC.spines[["top", "right"]].set_visible(False)
axC.tick_params(labelsize=FS_TICK)
axC.grid(axis="x", color="#EFEFEF", lw=0.5)
axC.set_axisbelow(True)

# (d) gate pass + bias SD
gp = [summ.loc[k, "gate_pass"] * 100 for k in ORDER]
bs = [summ.loc[k, "bias_sd"] for k in ORDER]
x = np.arange(len(ORDER))
axD.bar(x, gp, color=[COLOR[k] for k in ORDER], width=0.62)
for i, (g, b) in enumerate(zip(gp, bs)):
    axD.text(i, g + 1.6, f"{g:.0f}%", ha="center", fontsize=FS_ANN)
    axD.text(i, 2.0, f"{b:.0f}", ha="center", fontsize=FS_ANN, rotation=90,
             color="white")
axD.set_xticks(x)
axD.set_xticklabels(["EN", "RF", "GBM", "DNN", "SVR", "RFg"], fontsize=FS_TICK)
axD.set_ylim(0, 62)
axD.set_ylabel("Studies passing gate (%)", fontsize=FS_LAB)
axD.set_title("(d) Calibration-gate pass rate", fontsize=FS_TTL, pad=4, loc="left")
axD.spines[["top", "right"]].set_visible(False)
axD.tick_params(labelsize=FS_TICK)
axD.grid(axis="y", color="#EFEFEF", lw=0.5)
axD.set_axisbelow(True)
axD.text(2.5, 55.5, "numbers inside bars: SD of\nprojection bias (years)",
         fontsize=FS_ANN, ha="center", va="top", color="#444", linespacing=1.25)

# 共用图例：置于 (a)(b) 上方——图例只描述 a/b 两个面板（六种实现 + 已发表时钟），
# 放在整幅顶部比压在底部更贴近它所管辖的两个 panel。灰带说明留在底部作脚注。
handles, labels = axA.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.935), ncol=4,
           frameon=False, fontsize=FS_ANN, handlelength=1.6, columnspacing=1.4,
           labelspacing=0.4, handletextpad=0.6)
fig.text(0.5, 0.004,
         "Grey band marks 40–70 y, the age range of most chronic liver disease cohorts",
         ha="center", fontsize=FS_ANN, color="#555", style="italic")
plt.tight_layout(rect=(0, 0.035, 1, 0.925), h_pad=1.1, w_pad=1.2)
plt.savefig(os.path.join(RES, "fig2_multiclock.png"), bbox_inches="tight", pad_inches=0.02)
plt.savefig(os.path.join(RES, "fig2_multiclock.pdf"), bbox_inches="tight", pad_inches=0.02)
plt.close()
print("fig2 ok")

# 附加文件图 S1（183 mm 宽，放大后单页插入 SI）
M = pd.DataFrame(np.eye(len(ORDER)), index=ORDER, columns=ORDER)
for _, r in conc.iterrows():
    M.loc[r.impl_a, r.impl_b] = r.r
    M.loc[r.impl_b, r.impl_a] = r.r
fig, ax = plt.subplots(figsize=(FIG_W, 4.30), dpi=300)
im = ax.imshow(M.values, cmap="YlGnBu", vmin=0.6, vmax=1.0)
ax.set_xticks(range(len(ORDER)))
ax.set_xticklabels(["EN", "RF", "GBM", "DNN", "SVR", "RFg"], fontsize=FS_TICK)
ax.set_yticks(range(len(ORDER)))
ax.set_yticklabels([LABEL[k] for k in ORDER], fontsize=FS_TICK)
ax.set_xlabel("Clock implementation", fontsize=FS_LAB)
for i in range(len(ORDER)):
    for j in range(len(ORDER)):
        v = M.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=FS_ANN,
                color="white" if v >= 0.86 else "#1a1a1a")
ax.set_title("Agreement between clock implementations (out-of-fold r)", fontsize=FS_TTL, pad=6)
cb = plt.colorbar(im, ax=ax, fraction=0.040, pad=0.02)
cb.ax.tick_params(labelsize=FS_TICK)
cb.set_label("Pearson r", fontsize=FS_LAB)
plt.tight_layout()
plt.savefig(os.path.join(RES, "figS1_concordance.png"), bbox_inches="tight", pad_inches=0.08)
plt.savefig(os.path.join(RES, "figS1_concordance.pdf"), bbox_inches="tight", pad_inches=0.08)
plt.close()

print("已生成：fig2_multiclock.(png|pdf)、figS1_concordance.(png|pdf)")
