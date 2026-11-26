#!/usr/bin/env python3
"""English versions of M1 main figures (submission-ready, npj Aging / Nature Portfolio).

Reads the same result CSVs as the Chinese versions and regenerates:
  en_fig1_age_stratified.png   (Fig. 1 in the manuscript)
  en_fig2_bias_and_gate.png    (Fig. 3)
  en_fig3_rage_distribution.png(Fig. 4)
  en_fig4_deviation.png        (Fig. 5)
The multi-clock composite (fig2_multiclock) and figS1 are already in English.

Layout rule (npj Series artwork): figures are prepared at the size at which they
will appear in print - 183 mm full page width - and no text may fall below 8 pt at
that size. Every canvas below is therefore ~7.18 in wide and every font is >= 8 pt
with no subsequent down-scaling.
"""
import glob
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
# Nature Portfolio artwork requirements: sans-serif (Arial/Helvetica preferred),
# fonts embedded as TrueType (Type 42) - matplotlib's default PDF Type 3 is not
# accepted. Keep a fallback chain so the script also runs on machines without Arial.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42
# mathtext 默认走 DejaVu（$R^2$ / $r$），与 Arial 混排会被生产环节视为字体不一致；
# 改为 Arial 本体 + Arial 斜体，图内只剩 ArialMT / Arial-ItalicMT 两个字体。
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Arial"
plt.rcParams["mathtext.it"] = "Arial:italic"
plt.rcParams["mathtext.bf"] = "Arial:bold"
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.linewidth"] = 0.7
plt.rcParams["xtick.major.width"] = 0.7
plt.rcParams["ytick.major.width"] = 0.7

# 183 mm = 7.2047 in; kept a hair under so the tight bbox never exceeds the column.
FIG_W = 7.18
FS_TICK = 8.0      # axes tick labels
FS_LAB = 8.5       # axis labels
FS_TTL = 9.0       # panel titles
FS_ANN = 8.0       # in-plot annotations, legends

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data/metaphlan")
OUT = os.path.join(ROOT, "results/m1_metaphlan")
SEED = 42
N_PC = 30
MIN_PREVALENCE = 0.10
PSEUDO = 1e-6

# ================= Fig 1 : age-stratified performance =================
df = pd.read_csv(os.path.join(OUT, "age_stratified_clock.csv"))
tr = pd.read_csv(os.path.join(OUT, "clock_transportability.csv"))

TAG_EN = {
    "全体 0-107": "All ages 0–107",
    "成人 18+": "Adults 18+",
    "青年 18-40": "Young adults 18–39",
    "中年 40-70": "Middle-aged 40–70",
    "老年 60+": "Older adults 60+",
    "儿童 <18": "Children <18",
}
cv = df[(df["mode"] == "A_loose") & df.gbdt_r2.notna()].copy()
order = list(TAG_EN.keys())
cv["tag"] = pd.Categorical(cv["tag"], categories=order, ordered=True)
cv = cv.sort_values("tag")

fig, ax = plt.subplots(figsize=(FIG_W, 4.05), dpi=300)
y = np.arange(len(cv))[::-1]
ax.barh(y + 0.2, cv.ridge_r2, height=0.36, color="#378ADD", label="Ridge")
ax.barh(y - 0.2, cv.gbdt_r2, height=0.36, color="#1D9E75", label="GBDT")
ax.set_yticks(y)
ax.set_yticklabels(
    [f"{TAG_EN[t]}\n n={n:,} · age SD={s:.1f} y" for t, n, s in zip(cv.tag, cv.n, cv.age_sd)],
    fontsize=FS_TICK)
ax.axvline(0, color="#888780", lw=0.8)
ax.axvline(0.444, color="#A32D2D", ls="--", lw=1.2)
ax.text(0.452, len(cv) - 1.45, "Published clock\n(R² = 0.444)", fontsize=FS_ANN,
        color="#A32D2D", va="top")
for i, r2 in enumerate(cv.ridge_r2):
    ax.text(max(r2, 0) + 0.006, y[i] + 0.2, f"{r2:.3f}", va="center", fontsize=FS_ANN,
            color="#378ADD")
ax.set_xlabel("Cross-validated $R^2$ (chronological age predicted from gut microbiome)",
              fontsize=FS_LAB)
ax.set_xlim(-0.02, 0.64)
ax.set_title("Accuracy of gut-microbiome 'aging clocks' is driven by early life\n"
             "Within the adult band relevant to chronic liver disease (40–70 y), R² is only 0.10–0.15",
             fontsize=FS_TTL, pad=8)
ax.legend(fontsize=FS_ANN, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.42))
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#ececec", lw=0.6)
ax.set_axisbelow(True)
ax.tick_params(labelsize=FS_TICK)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "en_fig1_age_stratified.png"), bbox_inches="tight", pad_inches=0.02)
plt.savefig(os.path.join(OUT, "en_fig1_age_stratified.pdf"), bbox_inches="tight", pad_inches=0.02)
plt.close()
print("en_fig1 ok")

# ================= Fig 3 (old fig2) : bias vs effect size =================
fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.45), dpi=300,
                         gridspec_kw={"width_ratios": [1.1, 1]})

ax = axes[0]
b = tr.bias.dropna()
ax.hist(b, bins=24, color="#85B7EB", edgecolor="white")
ax.axvline(0, color="#444", lw=1)
# 唯一参考刻度改为有出处的锚点：QinN_2014 实测 mBAG 差 6.88 年
# （病例 −6.04 vs 对照 +0.84；results/m1_metaphlan/mbag_by_study.csv）
M_QIN = 6.88
for v in (M_QIN, -M_QIN):
    ax.axvline(v, color="#A32D2D", ls="--", lw=1.4,
               label="QinN_2014 mBAG (±6.9 y)" if v > 0 else None)
# 两条参考线的说明放进图例：文字块比 ±3 与 ±7 的间距宽，直接贴在图上必然压线
ax.legend(fontsize=FS_ANN, frameon=False, loc="upper left", handlelength=1.6,
          labelspacing=0.25, borderpad=0.05)
ax.set_xlabel("Projection bias (predicted − age, years)", fontsize=FS_LAB)
ax.set_ylim(0, 12)
ax.set_ylabel("No. of studies", fontsize=FS_LAB)
ax.set_title("(a) Projection bias across 54 age-annotated cohorts\n"
             f"SD = {b.std():.1f} y",
             fontsize=FS_TTL, pad=6)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=FS_TICK)

ax = axes[1]
scan = []
for th in np.arange(0.0, 0.61, 0.05):
    n = (tr.r_age >= th).sum()
    scan.append((th, n, n / len(tr) * 100))
scan = pd.DataFrame(scan, columns=["thr", "n_pass", "pct"])
ax.plot(scan.thr, scan.pct, "o-", color="#534AB7", lw=2, ms=4)
for _, r in scan.iterrows():
    if round(float(r.thr), 2) in (0.2, 0.3, 0.4):
        # 标签放到曲线上方的空白区并加细引线，避免压在折线上
        ax.annotate(f"ρ≥{r.thr:.1f}\n{r.pct:.0f}%",
                    xy=(r.thr, r.pct), xytext=(9, 7), textcoords="offset points",
                    fontsize=FS_ANN, color="#534AB7", ha="left", va="bottom",
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="#534AB7",
                                    shrinkA=1, shrinkB=3))
ax.axvline(0.3, color="#888780", ls=":", lw=1)
ax.set_xlabel("Gate threshold ρ (within-study $r$)", fontsize=FS_LAB)
ax.set_ylabel("Studies passing gate (%)", fontsize=FS_LAB)
ax.set_title("(b) Threshold scan for the pre-projection calibration gate\n"
             "Recommended ρ ≥ 0.3 (only 30% of studies pass)", fontsize=FS_TTL, pad=6)
ax.set_ylim(-4, 108)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#f0f0f0", lw=0.6)
ax.set_axisbelow(True)
ax.tick_params(labelsize=FS_TICK)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "en_fig2_bias_and_gate.png"), bbox_inches="tight", pad_inches=0.02)
plt.savefig(os.path.join(OUT, "en_fig2_bias_and_gate.pdf"), bbox_inches="tight", pad_inches=0.02)
plt.close()
print("en_fig2 ok")

# ================= Fig 4 (old fig3) : r_age distribution =================
fig, ax = plt.subplots(figsize=(FIG_W, 3.10), dpi=300)
r = tr.r_age.dropna()
ax.hist(r, bins=20, color="#B5D4F4", edgecolor="white")
ax.axvline(0.3, color="#A32D2D", ls="--", lw=1.4, label="Calibration gate ρ = 0.3")
ax.axvline(0.036, color="#A32D2D", lw=2.2,
           label="QinN_2014 (only liver cohort\nwith age metadata), r = 0.036")
ax.set_xlabel("Within-study correlation $r$ (pred_age ~ age), 51 of 54 cohorts",
              fontsize=FS_LAB)
ax.set_ylabel("No. of studies", fontsize=FS_LAB)
ax.set_title("Most studies fail to track age after clock projection",
             fontsize=FS_TTL, pad=5)
# 图例：无底色 + QinN 标签分两行。整行不换行时宽 3.27 in，左边界会越到 gate 线
# （x = 0.3）左侧被竖线穿过；拆成两行后宽度降到约 2.2 in，整块落在竖线右侧空白区。
# 底色框同样不可用（会把两条竖线遮断）。
ax.legend(fontsize=FS_ANN, frameon=False, loc="upper right", handlelength=1.8,
          labelspacing=0.3)
ax.tick_params(labelsize=FS_TICK)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "en_fig3_rage_distribution.png"), bbox_inches="tight", pad_inches=0.02)
plt.savefig(os.path.join(OUT, "en_fig3_rage_distribution.pdf"), bbox_inches="tight", pad_inches=0.02)
plt.close()
print("en_fig3 ok")

# ================= Fig 5 (old fig4) : healthy-manifold deviation =================
# Recompute D with the identical pipeline as m1_deviation_metric.py
meta = pd.read_csv(os.path.join(DATA, "sample_metadata.tsv.gz"), sep="\t",
                   index_col=0, compression="infer")
meta.index = meta.index.astype(str)
frames = []
for p in sorted(glob.glob(os.path.join(DATA, "per_study", "*.tsv.gz"))):
    d0 = pd.read_csv(p, sep="\t", index_col=0)
    d0.index = d0.index.astype(str)
    d0.columns = [c.strip() for c in d0.columns]
    frames.append(d0.apply(pd.to_numeric, errors="coerce").fillna(0.0))
X = pd.concat(frames, axis=0, sort=False)
common = X.index.intersection(meta.index)
X, meta = X.loc[common], meta.loc[common]
X = X.fillna(0.0)
X = X.loc[:, X.sum(axis=0) > 0]

meta.columns = [c.lower() for c in meta.columns]
lab = meta["study_condition"].astype(str).str.lower()
dis = meta["disease"].astype(str).str.lower()
age = pd.to_numeric(meta["age"], errors="coerce")

healthy_mask = dis.eq("healthy") & age.notna()
Xh_raw = X.loc[healthy_mask]
prev = (Xh_raw > 0).mean(axis=0)
Xh_raw = Xh_raw.loc[:, prev >= MIN_PREVALENCE]
feat = Xh_raw.columns
print(f"[healthy training set] {Xh_raw.shape[0]} x {Xh_raw.shape[1]}")

scaler = StandardScaler()
Xh_log = np.log10(Xh_raw.values.astype(float) + PSEUDO)
Xh_s = scaler.fit_transform(Xh_log)
pca = PCA(n_components=N_PC, random_state=SEED)
PC = pca.fit_transform(Xh_s)
sd_pc = PC.std(axis=0)


def deviation(Xsub_raw):
    Xl = np.log10(Xsub_raw[feat].values.astype(float) + PSEUDO)
    Xs = scaler.transform(Xl)
    pc = pca.transform(Xs)
    return np.sqrt(((pc / sd_pc) ** 2).sum(axis=1))


D_train = deviation(Xh_raw)

res = pd.read_csv(os.path.join(OUT, "deviation_scores.csv"))
per_sample = pd.read_csv(os.path.join(OUT, "deviation_per_sample.csv"))

# Panel design (183 mm wide, every font >= 8 pt). The four liver cohorts peak at
# <= 12 samples per bin against 565 for the healthy training set, so the shared
# y-axis is kept for the true counts and the cohorts are magnified in an inset
# with its own y-axis (0-30) instead of truncating the main axis, which would
# imply the two magnitudes are comparable. The inset carries no title of its own:
# at 183 mm it is only 1.10 x 1.00 in, and a 47-character sentence inside it could
# only be set at 6.6 pt (that was the failure of the 5.77-in version, whose whole
# canvas was drawn at 11 in and then scaled to 0.52). The zoom is declared in the
# panel title and in the caption, so 8 pt fits.
XLIM = (2.45, 9.7)
groups = []
for _, rr in res.iterrows():
    sub = per_sample[per_sample.study == rr.study]
    case = sub[sub.is_case]["D"].values
    ctrl = sub[~sub.is_case]["D"].values
    if rr.study == "QinN_2014":
        ctrl_lab = f"QinN_2014 healthy controls (n={len(ctrl)})"
        case_lab = f"QinN_2014 cirrhosis (n={len(case)})"
    elif rr.study == "LoombaR_2017":
        ctrl_lab = f"LoombaR_2017 fibrosis stage 0–II (n={len(ctrl)})"
        case_lab = f"LoombaR_2017 advanced fibrosis, stage III–IV (n={len(case)})"
    else:
        ctrl_lab, case_lab = f"controls (n={len(ctrl)})", f"cases (n={len(case)})"
    qls = "-" if rr.study == "LoombaR_2017" else (0, (4, 1.6))
    groups.append((ctrl_lab, ctrl, "#1D9E75", qls))
    groups.append((case_lab, case, "#A32D2D", qls))

# canvas 3.05 in: tight bbox then lands at 7.15 x 2.90 in (<=183 mm wide)
fig = plt.figure(figsize=(FIG_W, 3.05), dpi=300)
axL = fig.add_axes([0.062, 0.315, 0.445, 0.600])
axR = fig.add_axes([0.645, 0.315, 0.335, 0.600])

# (a) true counts on the shared axis, with the cohorts magnified in an inset
axL.hist(D_train, bins=40, color="#D3D1C7", alpha=0.9)
for _, v, c, ls in groups:
    axL.hist(v, bins=30, histtype="step", lw=1.4, color=c, alpha=0.85, ls=ls)
axL.set_xlim(XLIM)
axL.set_ylim(0, 700)
axL.set_yticks([0, 200, 400, 600])
axL.set_xlabel("Distance from the healthy centre, D", fontsize=FS_LAB)
axL.set_ylabel("No. of samples", fontsize=FS_LAB)
axL.set_title("(a) All samples, true counts (inset: liver cohorts)",
              fontsize=FS_TTL, pad=4, loc="left")
axL.tick_params(labelsize=FS_TICK)
axL.spines[["top", "right"]].set_visible(False)

# inset placed clear of the healthy peak so that no bar is hidden
axi = axL.inset_axes([0.622, 0.425, 0.345, 0.550])
for _, v, c, ls in groups:
    axi.hist(v, bins=14, histtype="step", lw=1.35, color=c, alpha=0.92, ls=ls)
axi.set_xlim(3.0, 8.95)
axi.set_ylim(0, 30)
axi.set_yticks([0, 10, 20, 30])
axi.set_xticks([3, 5, 7])
axi.tick_params(labelsize=FS_TICK, length=2.4, pad=1.6)
for sp in axi.spines.values():
    sp.set_linewidth(0.8)
axi.set_facecolor("white")
axi.set_zorder(3)

# (b) effect sizes
plot_df = res.sort_values("cohens_d")
colors = ["#A32D2D" if p < 0.05 else "#B4B2A9" for p in plot_df.p_mannwhitney]
axR.barh(np.arange(len(plot_df)), plot_df.cohens_d, color=colors, height=0.55)
axR.set_yticks(np.arange(len(plot_df)))
axR.set_yticklabels([f"{s}\n{n_case}/{n_ctrl}" for s, n_case, n_ctrl
                     in zip(plot_df.study, plot_df.n_case, plot_df.n_ctrl)],
                    fontsize=FS_TICK)
axR.axvline(0, color="#444", lw=0.8)
axR.set_xlabel("Cohen's d (D, group 1 − group 2)", fontsize=FS_LAB)
axR.set_title("(b) Effect size", fontsize=FS_TTL, pad=4, loc="left")
axR.set_xlim(0, 0.80)
axR.set_ylim(-0.55, 1.55)
axR.spines[["top", "right"]].set_visible(False)
axR.grid(axis="x", color="#f0f0f0", lw=0.6)
axR.set_axisbelow(True)
axR.tick_params(labelsize=FS_TICK)
for i, v in enumerate(plot_df.cohens_d):
    axR.text(v + 0.015, i, f"{v:.2f}", va="center", fontsize=FS_ANN, color="#333")

handles = [Patch(facecolor="#D3D1C7", alpha=0.9,
                 label=f"Healthy training set (n={len(D_train):,})")]
for lab_, _, c, ls in groups:
    handles.append(Line2D([], [], color=c, ls=ls, lw=1.5, label=lab_))
# legend's left edge flush with the y-axis (i.e. the 0 end of the x-axis)
fig.legend(handles, [h.get_label() for h in handles], loc="lower left",
           bbox_to_anchor=(0.0537, 0.005), ncol=2, frameon=False, fontsize=FS_ANN,
           handlelength=1.8, columnspacing=1.6, labelspacing=0.32,
           handletextpad=0.6, borderpad=0)

fig.savefig(os.path.join(OUT, "en_fig4_deviation.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "en_fig4_deviation.pdf"), bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("en_fig4 ok")
