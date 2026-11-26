#!/usr/bin/env python3
"""W6 稳健性：从健康流形 PCA 的拟合集中剔除两个肝病队列后重算 D。

背景
----
`m1_deviation_metric.py` 用 disease=='healthy' 且年龄已知的样本拟合 PCA 与
标准化器，再据此计算 D。QinN_2014 的 114 名对照与 LoombaR_2017 的
stage 0–II 样本在 curatedMetagenomicData 里被标注为 healthy/control，
因此参与了"健康流形"的定义，而随后又在同一空间里被检验。这不是致命循环
（同一队列的病例未参与拟合），但审稿人有权要求把被检验队列整体移出拟合集。

做法：排除 study ∈ {QinN_2014, LoombaR_2017} 后重新拟合 scaler + PCA(30)，
重新计算两队列内部的 Cohen's d。输出 results/m1_metaphlan/w6_pca_exclude.csv。

用法：nice -n 15 python3 scripts/w6_pca_exclude_liver.py
"""
import glob
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data/metaphlan")
OUT = os.path.join(ROOT, "results/m1_metaphlan")
SEED, N_PC, MIN_PREV, PSEUDO = 42, 30, 0.10, 1e-6
EXCLUDE = {"QinN_2014", "LoombaR_2017"}


def load_panel():
    meta = pd.read_csv(os.path.join(DATA, "sample_metadata.tsv.gz"), sep="\t",
                       index_col=0, compression="infer")
    meta.index = meta.index.astype(str)
    frames = []
    for p in sorted(glob.glob(os.path.join(DATA, "per_study", "*.tsv.gz"))):
        df = pd.read_csv(p, sep="\t", index_col=0)
        df.index = df.index.astype(str)
        df.columns = [c.strip() for c in df.columns]
        frames.append(df.apply(pd.to_numeric, errors="coerce").fillna(0.0))
    X = pd.concat(frames, axis=0, sort=False)
    common = X.index.intersection(meta.index)
    X, meta = X.loc[common], meta.loc[common]
    X = X.fillna(0.0)
    return X.loc[:, X.sum(axis=0) > 0], meta


def stage_of(s):
    return (s.astype(str).str.replace(r"\.0$", "", regex=True).str.strip().str.upper()
            .map({"0": 0, "I": 1, "1": 1, "II": 2, "2": 2,
                  "III": 3, "3": 3, "IV": 4, "4": 4}))


def d_of(a, b):
    sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (a.mean() - b.mean()) / sp


def run(X, meta, drop_liver: bool):
    lab = meta["study_condition"].astype(str).str.lower()
    dis = meta["disease"].astype(str).str.lower()
    age = pd.to_numeric(meta["age"], errors="coerce")
    hm = dis.eq("healthy") & age.notna()
    if drop_liver:
        hm &= ~meta["study"].astype(str).isin(EXCLUDE)
    Xh = X.loc[hm]
    prev = (Xh > 0).mean(axis=0)
    Xh = Xh.loc[:, prev >= MIN_PREV]
    feat = Xh.columns
    sc = StandardScaler().fit(np.log10(Xh.values.astype(float) + PSEUDO))
    Z = sc.transform(np.log10(Xh.values.astype(float) + PSEUDO))
    pca = PCA(n_components=N_PC, random_state=SEED).fit(Z)
    sd_pc = pca.transform(Z).std(axis=0)
    evr = pca.explained_variance_ratio_.sum()

    def D(sub):
        Zs = sc.transform(np.log10(sub[feat].values.astype(float) + PSEUDO))
        pc = pca.transform(Zs)
        return np.sqrt(((pc / sd_pc) ** 2).sum(axis=1))

    out = []
    for st in ["QinN_2014", "LoombaR_2017"]:
        sm = (meta["study"].astype(str) == st)
        sub = meta.loc[sm]
        dvals = D(X.loc[sm])
        if st == "QinN_2014":
            case = sub["study_condition"].astype(str).str.lower().str.contains("cirrhos")
            ctrl = sub["study_condition"].astype(str).str.lower().str.contains("healthy|control")
        else:
            s = stage_of(sub["disease_stage"])
            case, ctrl = s.isin([3, 4]), s.isin([0, 1, 2])
        a, b = dvals[case.values], dvals[ctrl.values]
        out.append(dict(study=st, fit=("excl_liver" if drop_liver else "all_healthy"),
                        n_train_fit=int(hm.sum()), n_feat=int(len(feat)),
                        evr=round(float(evr), 4),
                        n_case=len(a), n_ctrl=len(b),
                        D_case=round(float(a.mean()), 3), D_ctrl=round(float(b.mean()), 3),
                        cohens_d=round(float(d_of(a, b)), 3),
                        p=float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)))
    return out


def main():
    X, meta = load_panel()
    meta.columns = [c.lower() for c in meta.columns]
    rows = run(X, meta, False) + run(X, meta, True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "w6_pca_exclude.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    raise SystemExit(main())
