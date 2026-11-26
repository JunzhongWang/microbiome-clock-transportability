#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Power of the pre-projection calibration gate (M1, C3).

Model
-----
Within the 40-70-year band, chronological age has SD sigma_a = 8.54 years (Table 1).
Standardise predicted age to the same variance as age (sigma_p = sigma_a), so that
the slope of predicted on chronological age equals r_proj. A biological acceleration
of delta years is then read by the clock as r_proj * delta (regression dilution),
and the SD of mBAG = pred - age is sigma_a * sqrt(2 (1 - r_proj)).

This is deliberately the *optimistic* case: it assumes the clock's error is additive
around an unbiased slope and that all of the acceleration that survives dilution is
recovered. Any additional cohort-level offset (SD 11.27 years across 54 healthy
studies) would reduce power further.

Outputs
-------
gate_power.csv    power by r_proj, effect size and per-group n
gate_power.png    Fig. S2
"""
import numpy as np
import pandas as pd
from scipy import stats

SEED = 20261125
REPS = 2000
SIGMA_A = 8.54          # age SD in the 40-70 band, Table 1
DELTAS = (3, 5, 7)      # published mBAG effect sizes, years
NS = (100, 200)         # per-group sample size
R_GRID = (0.036, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
QIN_R = 0.036           # QinN_2014 observed within-cohort r_proj


def power_at(r: float, delta: float, n: int, rng) -> float:
    noise_sd = SIGMA_A * np.sqrt(max(1.0 - r * r, 0.0))
    hits = 0
    for _ in range(REPS):
        age_c = rng.normal(50.0, SIGMA_A, n)
        age_h = rng.normal(50.0, SIGMA_A, n)
        pred_c = 50.0 + r * (age_c - 50.0) + noise_sd * rng.normal(0, 1, n) + r * delta
        pred_h = 50.0 + r * (age_h - 50.0) + noise_sd * rng.normal(0, 1, n)
        _, p = stats.ttest_ind(pred_c - age_c, pred_h - age_h, equal_var=False)
        hits += p < 0.05
    return hits / REPS


def n_for_power(r: float, delta: float, target: float = 0.8) -> float:
    """Analytic per-group n for two-sided Welch t at alpha=0.05."""
    z = stats.norm.ppf(0.975) + stats.norm.ppf(target)
    sd = SIGMA_A * np.sqrt(2.0 * (1.0 - r))
    if r <= 0 or delta <= 0:
        return float("inf")
    return (z * sd * np.sqrt(2.0) / (r * delta)) ** 2


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = []
    for r in R_GRID:
        for delta in DELTAS:
            for n in NS:
                rows.append({"r_proj": r, "effect_y": delta, "n_per_group": n,
                             "power": round(power_at(r, delta, n, rng), 4)})
    df = pd.DataFrame(rows)
    df.to_csv("results/m1_metaphlan/gate_power.csv", index=False)

    ns_tab = []
    for delta in DELTAS:
        for r in (0.036, 0.20, 0.30, 0.40, 0.50, 0.60):
            ns_tab.append({"effect_y": delta, "r_proj": r,
                           "n_per_group_for_80pct": int(round(n_for_power(r, delta)))})
    pd.DataFrame(ns_tab).to_csv("results/m1_metaphlan/gate_power_n_required.csv", index=False)
    print(df.pivot_table(index="r_proj", columns=["effect_y", "n_per_group"], values="power").round(2).to_string())
    print()
    print(pd.DataFrame(ns_tab).pivot(index="r_proj", columns="effect_y", values="n_per_group_for_80pct").to_string())


if __name__ == "__main__":
    main()
