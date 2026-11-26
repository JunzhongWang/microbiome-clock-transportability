#!/usr/bin/env python3
"""W7 — Operating characteristics of the pre-projection calibration gate.

Question raised in review: the manuscript proposes r_proj >= 0.3 as a gate but
never shows that cohorts passing the gate yield more trustworthy mBAG values.

Design. A gate based on a within-cohort correlation is offset-invariant: the
correlation is unchanged by adding a constant to every prediction, whereas mBAG
is defined as predicted minus chronological age and therefore absorbs that
constant directly. The informative check is thus whether |bias| (mean projection
offset per cohort) is smaller among projections that pass the r_proj criterion.
Comparing MAE would be close to tautological, because r_proj and MAE are two
views of the same fit; |bias| is not, and is the term that contaminates mBAG.

Inputs
  results/m1_multiclock/loso_projection.csv   264 = 44 studies x 6 implementations
  results/m1_metaphlan/cohort_survey.csv      per-study age summary

Outputs
  results/m1_metaphlan/gate_operating_characteristics.csv   (per implementation)
  stdout summary
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOSO = f"{ROOT}/results/m1_multiclock/loso_projection.csv"
SURVEY = f"{ROOT}/results/m1_metaphlan/cohort_survey.csv"
OUT = f"{ROOT}/results/m1_metaphlan/gate_operating_characteristics.csv"

RHO = 0.3          # gate threshold on within-cohort r
ANCHOR = 6.9       # QinN_2014 mBAG difference, years


def main():
    d = pd.read_csv(LOSO)
    c = pd.read_csv(SURVEY)[["study", "age_mean", "age_sd", "age_min", "n_age"]]
    m = d.merge(c, on="study", how="left")
    assert len(m) == 264, len(m)
    assert m["age_mean"].notna().all()

    m["pass"] = m["r_proj"] >= RHO
    m["abias"] = m["bias"].abs()
    m["cal"] = m["abias"] <= ANCHOR

    # 1. Is the gate statistic informative about the offset?
    rho_s, p_s = stats.spearmanr(m["abias"], m["r_proj"])
    print(f"[1] |bias| vs r_proj: Spearman rho={rho_s:.3f} p={p_s:.3g} (n={len(m)})")
    print(f"    => offset and correlation are {'independent' if p_s > 0.05 else 'associated'}")

    # 2. |bias| among passers vs failers
    pw = stats.mannwhitneyu(m.loc[m["pass"], "abias"], m.loc[~m["pass"], "abias"])
    print(f"[2] |bias| median: pass {m.loc[m['pass'],'abias'].median():.2f} "
          f"({m['pass'].sum()}) vs fail {m.loc[~m['pass'],'abias'].median():.2f} "
          f"({(~m['pass']).sum()}); MWU p={pw.pvalue:.3g}")

    # 3. How many passers still carry a bias above the anchor?
    frac = (m.loc[m["pass"], "abias"] > ANCHOR).mean()
    print(f"[3] passers with |bias| > {ANCHOR} y: {frac*100:.1f}%")
    print(f"    median signed bias among passers: {m.loc[m['pass'],'bias'].median():+.2f} y")

    # 4. Two-part gate
    both = m["pass"] & m["cal"]
    print(f"[4] pass rates: r_proj only {m['pass'].mean()*100:.1f}% | "
          f"|bias| only {m['cal'].mean()*100:.1f}% | both {both.mean()*100:.1f}% "
          f"({both.sum()}/{len(m)} projections, {m.loc[both,'study'].nunique()}/{m['study'].nunique()} cohorts)")

    # 5. Confound: gate passers are enriched for cohorts containing children,
    #    where the clock reproduces a steep gradient but is strongly offset.
    kids = m["age_min"] < 5
    print(f"[5] cohorts containing under-5s: pass {kids[m['pass']].mean()*100:.0f}% "
          f"vs fail {kids[~m['pass']].mean()*100:.0f}%")
    adult = m[m["age_min"] >= 18]
    aw = stats.mannwhitneyu(adult.loc[adult["pass"], "abias"],
                            adult.loc[~adult["pass"], "abias"])
    print(f"    adult-only subset (n={len(adult)}): |bias| pass "
          f"{adult.loc[adult['pass'],'abias'].median():.2f} vs fail "
          f"{adult.loc[~adult['pass'],'abias'].median():.2f}, MWU p={aw.pvalue:.3f}")

    # 6. Sensitivity: large cohorts only
    big = m[m["n"] >= 100]
    bw = stats.mannwhitneyu(big.loc[big["pass"], "abias"], big.loc[~big["pass"], "abias"])
    print(f"[6] n>=100 subset (n={len(big)}): |bias| pass "
          f"{big.loc[big['pass'],'abias'].median():.2f} vs fail "
          f"{big.loc[~big['pass'],'abias'].median():.2f}, MWU p={bw.pvalue:.3f}")

    # Per-implementation table (Table S5)
    rows = []
    for impl, g in m.groupby("impl"):
        rows.append(dict(
            Implementation=impl,
            ProjectionsPassingGate=int(g["pass"].sum()),
            CohortsPassingGate=int(g.loc[g["pass"], "study"].nunique()),
            MedianAbsBiasAmongPassers=round(g.loc[g["pass"], "abias"].median(), 2),
            PercentPassersAboveAnchor=round(
                (g.loc[g["pass"], "abias"] > ANCHOR).mean() * 100, 1),
            ProjectionsMeetingBothCriteria=int((g["pass"] & g["cal"]).sum()),
        ))
    tab = pd.DataFrame(rows).sort_values("Implementation")
    total = dict(
        Implementation="All six",
        ProjectionsPassingGate=int(m["pass"].sum()),
        CohortsPassingGate=int(m.loc[m["pass"], "study"].nunique()),
        MedianAbsBiasAmongPassers=round(m.loc[m["pass"], "abias"].median(), 2),
        PercentPassersAboveAnchor=round(frac * 100, 1),
        ProjectionsMeetingBothCriteria=int(both.sum()),
    )
    tab = pd.concat([tab, pd.DataFrame([total])], ignore_index=True)
    tab["SpearmanRho"] = round(rho_s, 3)
    tab.to_csv(OUT, index=False)
    print(f"\n[out] {OUT}")
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
