# results/ -- provenance map

This file documents, for every CSV in this folder, which script produced it and
whether that script actually exists and runs end-to-end from `data/*.csv`. Written
as part of the 2026-11 reproducibility remediation pass (see `../CHANGELOG.md`).

## Reproducible (new, this pass) -- produced by `experiments/run_full_benchmark.py`

All of the following are regenerated end-to-end by running
`python experiments/run_full_benchmark.py` from the project root. They cover
5 stations x 5 seeds (42/123/456/789/999 -- extended from the original
3-seed run 42/123/999 in a 2026-11 follow-up pass; the 2 added seeds match
the predecessor project's own "five_seed_*" result files) x 7 conditions
(clean, 10/20/40% random dropout, 24/48/72h contiguous blackout) x 10 model
families (Persistence, Seasonal-Naive, Ridge, Baseline LSTM, Mask-Concat
LSTM, GRU-D, Causal RITS, mu-Gate+LSTM/TCN/DLinear). The prior 3-seed run's
output is preserved in `_backup_3seed/` for inspection; see `../CHANGELOG.md`
for confirmation that extending to 5 seeds did not change any qualitative
conclusion.

| File | Content |
|---|---|
| `01_within_station_full_metrics.csv` | Per (station, seed, model, condition) MAE/RMSE/R2/hazard precision-recall-F1, restricted to genuinely-observed target points (`Y_eval_mask`). |
| `02_within_station_summary.csv` | `01` aggregated across seeds (mean +/- std per station/model/condition). |
| `03_zero_shot_transfer_full_metrics.csv` | Models trained on Anand Vihar only (no retraining), evaluated on the other 4 stations, same conditions. |
| `04_zero_shot_transfer_summary.csv` | `03` aggregated across seeds. |
| `05_statistical_significance_tests.csv` | Paired t-test / Wilcoxon signed-rank / Cohen's d, each proposed mu-Gate variant vs. every baseline, per station/condition, pooled across all 3 seeds (matched forecast origin + horizon). |
| `06_smog_regime_stratified_evaluation.csv` | MAE/RMSE split into moderate (PM2.5 <= 150 ug/m3) vs. severe (> 150 ug/m3) regimes. |
| `07_early_warning_hazard_f1_vs_leadtime.csv` | Precision/recall/F1 for the PM2.5 > 250 ug/m3 hazard classification, broken out by forecast lead time (8h .. 80h). |

## Reproducible (fixed in this pass) -- produced by `run_base_paper_replication_and_benchmark.py`

This script already existed and already ran end-to-end; it had one bug (the
`y_eval_mask`/`y_mask` key mismatch described in `../CHANGELOG.md`), now fixed.
Single station (Anand Vihar), single seed (42), 5 conditions (clean, 20/40%
dropout, 48/72h blackout), 12 model variants (4 base-paper architectures x
offline-imputation vs. mu-Gate, plus GRU-D/RITS/Mask-Concat-LSTM as clinical
baselines). Regenerated 2026-11 with the fix applied -- see `../CHANGELOG.md`
for the before/after numbers this changed.

| File | Content |
|---|---|
| `12_base_paper_karnati_replication_benchmark.csv` | Full replication benchmark: all 12 model variants x 5 conditions, Anand Vihar, seed 42. |
| `13_base_paper_imputation_comparison.csv` | Karnati et al.'s Table 3 imputation-method comparison (Ffill+Bfill, Linear, Mean, KNN). |

Figure: `../figures/Fig13_Base_Paper_Karnati_Replication_Comparison.png` (regenerated alongside `12`).

## NOT reproducible -- no producing code found anywhere in this project or its lineage

The following files were present in `results/` before this remediation pass.
An exhaustive search of every `.py` file in `AQI_DL/AQI_DL/` (this project)
found no script that writes these exact filenames, and the predecessor
project's `run_experiments*.py` scripts do not use matching filenames or
output schemas either (confirmed before this pass began -- see the standing
task brief). They are **kept on disk for historical reference only** and
**must not be cited as reproducible results** in any manuscript draft.

| File | Thematically closest reproducible replacement |
|---|---|
| `01_within_station_benchmark_all_8_models.csv` | `01_within_station_full_metrics.csv` / `02_within_station_summary.csv` |
| `02_zero_shot_transfer_benchmark.csv` | `03_zero_shot_transfer_full_metrics.csv` / `04_zero_shot_transfer_summary.csv` |
| `03_statistical_significance_tests.csv` (old) | `05_statistical_significance_tests.csv` (new) |
| `04_multi_backbone_benchmark_dlinear_tcn_lstm.csv` | `01_within_station_full_metrics.csv` (filter model in {muGate_LSTM, muGate_TCN, muGate_DLinear}) |
| `05_smog_regime_stratified_evaluation.csv` (old) | `06_smog_regime_stratified_evaluation.csv` (new) |
| `06_early_warning_hazard_f1_reliability.csv` | `07_early_warning_hazard_f1_vs_leadtime.csv` |
| `07_v1_five_seed_spatial_transfer_benchmark.csv` | `03_zero_shot_transfer_full_metrics.csv` |
| `08_five_seed_wilcoxon_significance.csv` | `05_statistical_significance_tests.csv` (new) |
| `09_historical_reproducibility_audit_baseline_metrics.csv` | n/a -- was itself an audit artifact of an earlier (now-superseded) state of this project |
| `10_v1_five_seed_within_station_full_metrics.csv` | `01_within_station_full_metrics.csv` |
| `11_v1_five_seed_summary_table.csv` | `02_within_station_summary.csv` |

Note that the classical, deterministic baselines (Persistence, Seasonal-Naive,
Ridge Regression) in the new `01`/`02` files reproduce the old `progress.txt`'s
numbers for Anand Vihar almost exactly (e.g. Ridge clean RMSE 107.47 ug/m3 in
both), which is expected -- those baselines have no random initialization and
the data pipeline (`causal_pipeline.py`) did not change. It is specifically
the deep-learning architectures' numbers that could not be independently
verified against the old files, since no training script that reproduces them
could be found.
