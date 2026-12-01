# microbiome-clock-transportability

Analysis code for the manuscript *"Gut microbiome aging clocks fail measurement-validity checks in adult liver disease"*
(submitted to **npj Aging**).

The study asks whether published gut-microbiome "aging clocks" (microbiome
biological age gap, mBAG) can be used as outcome measures in adult chronic liver
disease. It is a re-analysis of public data plus six re-implementations of the
clock, and it reports four results: (i) the published performance is reproducible
only across the full age range; (ii) predictive power collapses inside the
40–70-year band and is higher in children than in adults; (iii) cross-cohort
projection carries a study-level bias SD of 11–14 years, larger than the effect
sizes it is meant to measure; (iv) a healthy-manifold deviation metric that uses
no age information retains a case–control signal in the one liver cohort where
mBAG can be computed.

---

## Project name and identifiers

| Field | Value |
|---|---|
| Project name | microbiome-clock-transportability |
| Project home page | https://github.com/JunzhongWang/microbiome-clock-transportability |
| Archived version | https://doi.org/10.5281/zenodo.24549542 (v1.1.0, 2026-11-26; concept DOI 10.5281/zenodo.24136706) |
| Operating system | Platform independent (tested on macOS 15 arm64, Linux x86_64) |
| Programming language | Python 3.13 (all analyses); R 4.1 (data export only) |
| Other requirements | numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1 |
| License | MIT (see `LICENSE`) |
| Restrictions for non-academics | None |

---

## Data

No new sequencing data were generated. All abundance profiles come from
**curatedMetagenomicData 3.14** (Bioconductor 3.19), package DOI
[10.18129/B9.bioc.curatedMetagenomicData](https://doi.org/10.18129/B9.bioc.curatedMetagenomicData),
citation: Pasolli et al., *Nat Methods* 2017;14:1023–1024,
doi:10.1038/nmeth.4468.

* Analysis panel: **74 studies, 14,898 stool metagenomes, 2,022 species**.
* Samples were keyed by `study::sampleID`. 177 sample IDs collide across studies
  (LeChatelierE_2013 and NielsenHB_2014 both use `MH0001…MH0177`); the composite
  key removes this collision and takes the total from 15,075 to 14,898.
* Healthy subsets with exact age: 7,657 (loose definition,
  `study_condition` contains "healthy" or "control") and 7,534 (strict,
  `disease == "healthy"`).
* Per-study accession numbers are in
  `additional_files/Additional_file_1_cohort_survey.csv` (study level) and
  `Additional_file_7_sample_accessions.csv` (sample level).

**Known data caveat.** `data/metaphlan/per_study/` as distributed with the
original working copy contains 80 per-study tables, but 6 of them
(`BedarfJR_2017`, `FrankelAE_2017`, `LeeKA_2022`, `MetaCardis_2020_a`,
`PetersBA_2019`, `WindTT_2020`) come from a later curatedMetagenomicData release
whose sample IDs are absent from the 3.14 metadata used here. They contribute
**0 samples** to every analysis in the manuscript. Do not count them: the
analysed panel is 74 studies, not 80.

---

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Downloading and re-exporting the raw curatedMetagenomicData objects requires R
and roughly 4 GB of disk:

```bash
python scripts/fetch_curated_resources.py     # not needed if data/metaphlan exists
Rscript scripts/m1_export_metaphlan.R         # .rda -> per-study wide tables
```

---

## Reproduce

Run in this order. Each step writes to `results/`; the manuscript figure or
table it produces is noted in brackets. All steps are deterministic (seed 42)
except the bootstrap CIs, which use 400 resamples with the same seed.

| # | Command | Output | Manuscript item |
|---|---|---|---|
| 1 | `python scripts/m1_cohort_survey.py` | `results/m1_metaphlan/cohort_survey.csv`, `intracohort_clock.csv` | Supplementary Table S1, Results "Within-cohort self-trained clocks" |
| 2 | `python scripts/m1_age_stratified_clock.py` | `age_stratified_clock.csv`, `clock_transportability.csv` | Figure 1, Table 1–2 |
| 3 | `python scripts/m1_multiclock_run.py EN,GBM` then `RF cv`, `RF loso`, `DNN`, `SVR`, `RFg` | `results/m1_multiclock/part_*.csv` | Figure 2, Supplementary Tables S2–S4 |
| 4 | `python scripts/m1_multiclock_merge.py` | `band_performance.csv`, `loso_projection.csv`, `summary.csv`, `interclock_concordance.csv` | Tables 2–3, Figure 3 |
| 5 | `python scripts/m1_gate_power.py` | `gate_power.csv`, `gate_power_n_required.csv` | Results "A pre-projection calibration gate", Figure S2 |
| 6 | `python scripts/m1_deviation_metric.py` | `deviation_per_sample.csv`, `deviation_scores.csv` | Figure 5, Table 4, Supplementary Data 1 |
| 7 | `python scripts/w6_pca_exclude_liver.py` | `w6_pca_exclude.csv` | Results "Healthy-manifold deviation metric" (d = 0.64 vs 0.57; 0.55 vs 0.59) |
| 8 | `python scripts/w7_gate_operating_characteristics.py` | `gate_operating_characteristics.csv` | Supplementary Table S5 |
| 9 | `python scripts/m1_export_additional_files.py` | `results/additional_files/` | Supplementary Tables S1–S4, Supplementary Data 1–2, Figure S1 |
| 10 | `python scripts/m1_figures_english.py`, `m1_multiclock_figures.py`, `m1_gate_power_fig.py` | `en_fig1–4.png/pdf`, `fig2_multiclock.*`, `figS1_concordance.pdf`, `gate_power.pdf` | Figures 1–5, Figures S1–S2 |

One further check is archived but not tabulated in the paper:
`w5_infold_feature_filter.py` repeats the LOSO projection with the
prevalence/variance filter re-estimated inside each training fold. The paper
states that both filters were applied before cross-validation, as in the
original report; this script is the paired comparison behind that statement
(same 44 studies, Ridge, out-of-fold vs in-fold filtering, Wilcoxon signed-rank
test on the per-study bias). Run it with
`nice -n 15 python3 scripts/w5_infold_feature_filter.py`; it writes
`w5_infold_filter.csv` and `w5_infold_summary.csv`.

Step 3 is the only expensive one: about 40–60 min per implementation on 8 cores
(Random Forest dominates). The runner accepts one implementation at a time so the
work can be split across sessions; a feature cache (`_feats_cache.npz`) is
reused across runs. Thread count is capped by `M1_MAX_JOBS` (default 4) to keep
the machine responsive; results are independent of this value.

---

## Layout

```
scripts/
  m1_export_metaphlan.R          curatedMetagenomicData .rda -> per-study tables
  m1_cohort_survey.py            per-study sample size, age span, self-trained clock
  m1_age_stratified_clock.py     age-band CV, projection, calibration gate
  m1_multiclock_validation.py    library: loaders, six implementations, metrics
  m1_multiclock_run.py           batched runner (one implementation per call)
  m1_multiclock_merge.py         merge parts, bootstrap CIs, summary tables
  m1_gate_power.py               power of the calibration gate vs r_proj (Fig. S2)
  m1_deviation_metric.py         healthy-manifold deviation D
  w5_infold_feature_filter.py    sensitivity: filter re-estimated inside each fold
  w6_pca_exclude_liver.py        sensitivity: manifold refitted without the two
                                 liver cohorts
  w7_gate_operating_characteristics.py
                                 bias among projections that pass the gate
  m1_export_additional_files.py  supplementary tables and per-sample data
                                 (files are named Additional_file_1-7)
  m1_figures_english.py          Figures 1-4 (English labels)
  m1_multiclock_figures.py       Figure 2 panels, Figure S1
  m1_gate_power_fig.py           Figure S2
additional_files/                the seven supplementary files as submitted
                                 (Additional_file_1-7; see the mapping below)
```

### Mapping to the manuscript's Supplementary Information

The journal naming (npj Aging / Nature Portfolio) and the file names in this
repository differ. The seven files map onto the supplementary items as follows.
Supplementary Table S5 is the only table without a file of its own: it is a
summary of `Additional_file_3_loso_projection.csv` produced by
`w7_gate_operating_characteristics.py`.

| File in this repository | Item in the manuscript |
|---|---|
| `additional_files/Additional_file_1_cohort_survey.csv` | Supplementary Table S1 |
| `additional_files/Additional_file_2_band_performance.csv` | Supplementary Table S2 |
| `additional_files/Additional_file_3_loso_projection.csv` | Supplementary Table S3 |
| `additional_files/Additional_file_4_interclock_concordance.csv` | Supplementary Table S4 |
| — (derived from Additional_file_3) | Supplementary Table S5 |
| `additional_files/Additional_file_5_deviation_per_sample.csv` | Supplementary Data 1 |
| `additional_files/Additional_file_6_Figure_S1.pdf` | Supplementary Figure S1 |
| `additional_files/Additional_file_7_sample_accessions.csv` | Supplementary Data 2 |

---

## Figure files

The manuscript has five main figures plus two supplementary figures. Each is
written twice: PNG for review and PDF for production. Both are produced by the
same `savefig` call, so the two versions are identical apart from the format.

| Manuscript | Script | Output files |
|---|---|---|
| Figure 1 | `m1_figures_english.py` | `en_fig1_age_stratified.{png,pdf}` |
| Figure 2 | `m1_multiclock_figures.py` | `fig2_multiclock.{png,pdf}` |
| Figure 3 | `m1_figures_english.py` | `en_fig2_bias_and_gate.{png,pdf}` |
| Figure 4 | `m1_figures_english.py` | `en_fig3_rage_distribution.{png,pdf}` |
| Figure 5 | `m1_figures_english.py` | `en_fig4_deviation.{png,pdf}` |
| Figure S1 | `m1_multiclock_figures.py` | `figS1_concordance.{png,pdf}` |
| Figure S2 | `m1_gate_power_fig.py` | `gate_power.{png,pdf}` |

`pdf.fonttype` and `ps.fonttype` are set to 42 (TrueType) and the font stack is
Arial → Helvetica → Liberation Sans → DejaVu Sans, because Nature Portfolio does
not accept Type 3 fonts and asks for a standard sans-serif face. No other
setting affects the artwork.

Target sizes (Nature Portfolio): 89 mm single column, 183 mm double column,
170 mm maximum height, type 5–7 pt. All five figures are placed at 147 mm in the
manuscript, inside both width limits.

Note on reproducing the figures: figures 1, 3 and 4 read
`results/m1_metaphlan/age_stratified_clock.csv` and
`clock_transportability.csv`, and figure 5 reads `deviation_scores.csv` plus the
per-study abundance tables under `data/metaphlan/`. These intermediates are
excluded by `.gitignore` and are not part of the archived release, so running
the figure scripts requires the analysis steps above to be run first.

---

## Definitions used throughout

* **Age bands** — all 0–107, children <18, young 18–39, middle-aged 40–70,
  older ≥60, adults ≥18.
* **Random CV** — 5-fold, stratified on age quintiles, comparable to the
  published protocol.
* **Study-grouped CV** — `GroupKFold` on study identity, the honest estimate for
  an unseen cohort.
* **Strictly out-of-band transfer** — training and test age bands are disjoint;
  an earlier "all → middle-aged" design was discarded because its training set
  contained the test band (in-sample evaluation inflated R² to 0.67).
* **LOSO projection** — train on all studies but one (44 studies with n ≥ 20),
  predict the held-out study, report within-study r, bias, MAE.
* **Calibration gate** — a projection is accepted only if within-study
  predicted-vs-chronological r ≥ 0.3.
* **Deviation D** — diagonal Mahalanobis distance from the healthy centroid in
  the first 30 principal components (57.3% of variance); uses no age.

---

## Citation

If you use this code, please cite the manuscript and the archived release:

```
Zhang J, Liang M, Cheng C, Huang X, Zhao Z, Chen X, Wang J. Gut microbiome
aging clocks fail measurement-validity checks in adult liver disease. npj Aging
(submitted).
Code: https://doi.org/10.5281/zenodo.24549542
```

## License

MIT. See `LICENSE`.
