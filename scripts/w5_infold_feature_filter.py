#!/usr/bin/env python3
"""W5 敏感性分析：特征过滤放在折内 vs 折外。

背景
----
`m1_multiclock_validation.select_features()` 的流行率(>=10%)与方差(>=P10)
过滤在全部健康样本上一次性完成，随后才做留一研究(LOSO)投影。滤波不使用
年龄(y)，属无监督边缘统计，泄漏路径很弱，但 held-out 研究的
prevalence/variance 确实参与了特征集与阈值的确定。审稿意见要求给出
折内重估的落差。

做法
----
对同一个 LOSO 划分（44 个 n>=20 的研究）跑两种口径，模型固定为 Ridge
（主分析所用、且对特征集扰动不敏感，适合隔离"滤波位置"这一变量）：

  A 折外(全局)滤波：特征集由全部健康样本确定，与已发表流程一致
  B 折内滤波：每折仅在训练子集上重估 prevalence/variance 阈值；测试研究
    按训练折特征集对齐，缺失物种补 0

产出 results/m1_multiclock/w5_infold_filter.csv 与终端汇总（bias SD、
|bias| 中位数、MAE、within-study r 的中位数），供 SI 稳健性小节引用。

用法：nice -n 15 python3 scripts/w5_infold_feature_filter.py
"""
import importlib.util
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results/m1_multiclock")

spec = importlib.util.spec_from_file_location(
    "mc", os.path.join(ROOT, "scripts/m1_multiclock_validation.py"))
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)

ALPHAS = np.logspace(-1, 3, 20)


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def main():
    t0 = time.time()
    X, meta = mc.load_panel()
    meta.columns = [c.lower() for c in meta.columns]
    age = pd.to_numeric(meta["age"], errors="coerce")
    dis = meta["disease"].astype(str).str.lower()
    study = meta["study"].astype(str)

    keep = age.notna() & dis.eq("healthy")
    Xk = X.loc[keep]
    y = age.loc[keep].to_numpy(float)
    g = study.loc[keep].to_numpy()
    print(f"[训练集] {Xk.shape[0]} 例 × {Xk.shape[1]} 物种，{len(set(g))} 个研究")

    # A: 全局滤波（复刻已发表流程）
    Xg = mc.select_features(Xk)
    cols_g = list(Xg.columns)
    Xlg = mc.log_transform(Xg)
    print(f"[A 折外滤波] 特征 {len(cols_g)} 个")

    rows = []
    for s in pd.unique(g):
        tem = g == s
        trm = ~tem
        if tem.sum() < mc.MIN_STUDY_N or trm.sum() < 500:
            continue
        yt = y[tem]

        # A
        pa = ridge().fit(Xlg[trm], y[trm]).predict(Xlg[tem])

        # B: 折内重估滤波
        F = mc.select_features(Xk.loc[trm])
        cols_b = list(F.columns)
        Xtr = mc.log_transform(F)
        Xte = mc.log_transform(
            Xk.loc[tem].reindex(columns=cols_b, fill_value=0.0))
        pb = ridge().fit(Xtr, y[trm]).predict(Xte)

        def stats_of(p):
            r = stats.pearsonr(yt, p)[0] if np.std(p) > 0 else np.nan
            return (p.mean() - yt.mean(), float(np.mean(np.abs(p - yt))), float(r))

        ba, ma, ra = stats_of(pa)
        bb, mb, rb = stats_of(pb)
        rows.append(dict(study=s, n=int(tem.sum()),
                         nfeat_out=len(cols_g), nfeat_in=len(cols_b),
                         bias_out=ba, mae_out=ma, r_out=ra,
                         bias_in=bb, mae_in=mb, r_in=rb))
        print(f"  {s:<26} n={tem.sum():4d} feats {len(cols_b):4d} | "
              f"bias {ba:+7.2f} → {bb:+7.2f} | MAE {ma:5.2f} → {mb:5.2f}")

    df = pd.DataFrame(rows)
    out = os.path.join(RES, "w5_infold_filter.csv")
    df.to_csv(out, index=False)

    def summarize(col_bias, col_mae, col_r, tag):
        b = df[col_bias]
        print(f"  {tag:<12} k={len(df)}  bias SD={b.std(ddof=1):6.2f}  "
              f"|bias| med={b.abs().median():5.2f}  max|bias|={b.abs().max():6.2f}  "
              f"MAE mean={df[col_mae].mean():5.2f}  r med={df[col_r].median():.3f}")
        return dict(k=len(df), bias_sd=float(b.std(ddof=1)),
                    abs_bias_median=float(b.abs().median()),
                    abs_bias_max=float(b.abs().max()),
                    mae_mean=float(df[col_mae].mean()),
                    r_median=float(df[col_r].median()))

    print("\n=== LOSO 投影偏差：折外滤波 vs 折内滤波（Ridge）===")
    sa = summarize("bias_out", "mae_out", "r_out", "A 折外")
    sb = summarize("bias_in", "mae_in", "r_in", "B 折内")

    # 配对比较：同一研究的偏差是否系统性改变
    d = df.bias_in - df.bias_out
    print(f"\n  配对偏差变化 Δbias: mean={d.mean():+.2f}  SD={d.std(ddof=1):.2f}  "
          f"Wilcoxon p={stats.wilcoxon(d).pvalue:.3f}")

    pd.DataFrame([{"scheme": "out_of_fold", **sa}, {"scheme": "in_fold", **sb}]) \
        .to_csv(os.path.join(RES, "w5_infold_summary.csv"), index=False)
    print(f"\n保存: {out}\n用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    raise SystemExit(main())
