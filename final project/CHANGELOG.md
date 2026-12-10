# Changelog

All notable changes to AQI_DL's code and reported results, newest first.
This file did not exist before 2026-11 (an earlier version's docstrings referenced
it as if it did -- that dangling reference is itself fixed by this file's existence).

## 2026-11 (follow-up) -- Extended from 3 to 5 seeds

`experiments/run_full_benchmark.py`'s `SEEDS` was extended from `[42, 123, 999]`
to `[42, 123, 456, 789, 999]`. The 2 added seeds (456, 789) are not arbitrary:
they match the predecessor project's own "five_seed_*" result files
(`results/07_v1_five_seed_spatial_transfer_benchmark.csv` and
`results/10_v1_five_seed_within_station_full_metrics.csv`, both historical/
non-reproducible but present on disk, use seed set `{42,123,456,789,999}`),
adopted here for continuity rather than picking an unrelated set.

Re-ran the full pipeline **clean with all 5 seeds** (5 stations x 5 seeds x 10
model families x 7 conditions = 1750 rows), rather than attempting to merge
the 2 new seeds' output with the existing 3-seed CSVs in place: merging would
require re-deriving every downstream aggregate (results/02 summary, 05
significance tests, 06 regime stratification, 07 hazard F1) from a mix of
old and new per-seed rows without introducing subtle duplication or
mismatched-N bugs, and a clean rerun is cheap enough (37.2 minutes) that the
extra safety was judged worth more than the saved compute. The prior 3-seed
CSVs were backed up to `results/_backup_3seed/` before being overwritten, so
the exact numbers reported in the first remediation pass remain inspectable.

**Runtime**: 37.2 minutes for all 5 stations x 5 seeds (faster, not slower,
than the prior 3-seed run's 51.6 minutes -- both runs were CPU-only on the
same machine with no other concurrent load during this run, unlike the first
run, which overlapped with the separate `run_base_paper_replication_and_benchmark.py`
run; wall-clock time on a shared, variably-loaded machine is not a reliable
cross-run comparison).

**Statistical conclusions: essentially unchanged.** mu-Gate+DLinear and
mu-Gate+LSTM remain significantly better (paired Wilcoxon, p<0.05) than the
pooled 7-model baseline set in a similar fraction of station/condition/baseline
comparisons (73.5% and 68.6% with 5 seeds, vs. 67.8% and 66.5% with 3 seeds);
mu-Gate+TCN is essentially unchanged (49.0% vs. 50.6%). Broken out by specific
baseline, the qualitative picture is identical to the 3-seed result: mu-Gate
wins consistently and significantly against GRU-D, Causal RITS, Baseline LSTM,
and Mask-Concat LSTM, but does NOT consistently beat Ridge Regression
(25.7%/25.7%/0.0% of comparisons for DLinear/LSTM/TCN mu-Gate respectively) or
show a strong edge over Persistence/Seasonal-Naive. Zero-shot spatial
transfer's unfavorable-to-mu-Gate finding (Seasonal-Naive and Persistence
beat every DL architecture) is also unchanged with 5 seeds. Per-station
clean-vs-40%-dropout degradation retains the same ranking (GRU-D and Causal
RITS degrade most sharply, 10-34% across stations; mu-Gate variants and plain
LSTM-family models degrade modestly, 0-8%) at all 5 stations.

`progress.txt`, `results/00_headline_old_vs_new_comparison_anand_vihar.csv`,
`results/README.md`, and all of `results/01`-`07` were regenerated/updated to
report the 5-seed numbers. `MANUSCRIPT_DRAFT.md`/`.docx` were deliberately
**not** touched in this follow-up pass, per instruction -- they still describe
the 3-seed results pending the user confirming the target journal.

## 2026-11 -- Reproducibility remediation pass

An independent audit (`INDEPENDENT_AUDIT.md`-style review of *this* project, not the
predecessor one) found one silent evaluation bug, one architecture bug, duplicated
code, an undocumented training/eval inconsistency, and that ~90% of this project's
claimed results (`results/01`-`11`, `figures/Fig01`-`Fig12`, most of `models/*.pt`)
had no reproducing code anywhere in the folder. This pass fixes the bugs and replaces
the unreproducible results with a single, provenance-complete pipeline
(`experiments/run_full_benchmark.py`) that regenerates every number from the raw
station CSVs in `data/`.

### Fixed
- **Evaluation mask silently never applied** (`run_base_paper_replication_and_benchmark.py::evaluate_model`):
  the code checked `'y_eval_mask' in batch`, but `CausalPollutionDataset.__getitem__`
  (`src/data/causal_pipeline.py`) returns the key `'y_mask'`. The check was therefore
  always `False`, and every MAE/RMSE/R2/hazard-recall number in
  `results/12_base_paper_karnati_replication_benchmark.csv` and `Fig13` was computed
  against *all* target timesteps, including forward-filled proxies that were never
  genuinely observed. Fixed by checking/reading `'y_mask'`. Verified: for Anand Vihar,
  2.09% of test-set PM2.5 target timesteps are not genuinely observed, so the
  numerical impact on `results/12`/`Fig13` is modest, but the bug was real and silent.
- **Bi-LSTM backward-direction indexing bug** (`src/models/base_paper_models.py::BiLSTMForecaster`):
  `out[:, -1, :]` took the backward LSTM's hidden state after only 1 processed input
  step (the backward recurrence runs `T-1 -> 0`, so index `T-1` is its *first* step,
  not its last). Fixed to use the final hidden-state tuple `h_n` (`h_n[0]` = forward
  final state, `h_n[1]` = backward final state with full context), concatenated as
  PyTorch already does for `out[:, -1, :]`'s forward half.
- **Duplicated mu-Gate implementation**: the gating equation
  `g = sigmoid(W_x x + W_m m); x_tilde = g*x + (1-g)*c` was implemented twice
  (`src/models/missingness_aware_lstm.py::FeatureGatingModule` and inline inside
  `src/models/modern_backbones.py::UniversalGatedForecaster`). Consolidated:
  `UniversalGatedForecaster` now imports and uses `FeatureGatingModule` directly.
- **`__pycache__/` clutter** removed from `src/` and all subpackages (`progress.txt`'s
  prior "Zero pycache clutter: VERIFIED" claim was false at time of audit).

### Decided and documented
- **Training-loss masking policy**: training targets were (and still are) built with
  `.ffill().bfill()` within a split, same as eval targets, so a small fraction of
  training labels can be back-filled from a later point in the same partition. Unlike
  evaluation, this was never masked out of the training loss. Decision: mask it now
  too (`experiments/run_full_benchmark.py::masked_mse_loss`), so the training
  objective and the evaluation protocol apply the same genuinely-observed-only
  standard. Documented in `src/data/causal_pipeline.py`'s module docstring.

### Found and fixed during this pass's own new code (not part of the original audit)
- **Missing inverse-transform in `experiments/run_full_benchmark.py`'s `predict_dl()`**:
  the first version of this new pipeline script compared scaled `[0,1]` model
  output directly against physical-unit (`Y_raw`) targets, inflating RMSE by
  roughly 2x uniformly across every deep-learning architecture (e.g. Baseline
  LSTM clean RMSE 217.0 instead of the correct ~111-114). Classical baselines
  (Persistence/Seasonal-Naive/Ridge) were unaffected since their prediction
  path already inverse-transformed correctly. Caught by a `--quick` smoke test
  (which produces suspiciously identical, very high RMSE across architecturally
  distinct models) before the full 51-minute run was launched; fixed by
  inverse-transforming `predict_dl()`'s output the same way
  `predict_classical_torch`/`predict_ridge` already did, re-verified against a
  manual reconstruction, then re-smoke-tested before the full run.

### Final run status (2026-11)
- `experiments/run_full_benchmark.py` completed its full run: 5 stations x 3
  seeds (42/123/999) x 10 model families x 7 conditions = 1050 rows in
  `results/01_within_station_full_metrics.csv`, plus zero-shot transfer
  (`results/03`/`04`), significance tests (`results/05`), smog-regime
  stratification (`results/06`), and hazard F1 vs. lead time (`results/07`).
  Total runtime: 51.6 minutes, CPU only.
- `run_base_paper_replication_and_benchmark.py` was re-run with the `y_mask`
  fix applied, regenerating `results/12`, `results/13`, and `figures/Fig13`.
- `progress.txt` has been rewritten to report only these numbers; see it for
  the final headline comparison table and an honest summary of which claims
  from the pre-2026-11 version did and did not survive the fixes (notably:
  zero-shot transfer and severe-smog-regime performance are LESS favorable to
  the proposed mu-Gate variants than previously claimed -- Seasonal-Naive and
  Ridge Regression are competitive or better in those specific slices).

### Added
- `requirements.txt` capturing the exact package versions used (from the `aqi-dl`
  conda environment: torch 2.14.1, numpy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1,
  scipy 1.18.1, matplotlib 3.11.2, Python 3.12.16).
- `DATA_DICTIONARY.md`, `LITERATURE_AND_NOVELTY_REVIEW.md`, `INDEPENDENT_AUDIT.md`
  copied in from the predecessor project (`DEEP LEARNING RESEARCH AQI/aqi_robust_forecasting`),
  each with a provenance header. These were previously dangling references in
  docstrings pointing at files that did not exist in this folder.
- `experiments/run_full_benchmark.py`: single provenance-complete script that trains
  and evaluates every architecture (Persistence, Seasonal-Naive, Ridge, Baseline LSTM,
  Mask-Concat LSTM, GRU-D, Causal RITS, mu-Gate+LSTM/TCN/DLinear) across all 5
  stations, 3 seeds (42/123/999), 7 outage conditions (clean, 10/20/40% dropout,
  24/48/72h blackout), plus Anand-Vihar-only zero-shot spatial transfer, paired
  significance tests, smog-regime stratification, and early-warning hazard F1 vs.
  lead time. See `results/README.md` for exactly which file each script produces.
- This file.

### Superseded (old vs. new; see `results/README.md` for full mapping)
- `models/*.pt` (75 checkpoints: 5 architectures x 5 stations x 3 seeds) had no
  `torch.save(...)` call anywhere in this folder before this pass. They are
  overwritten by checkpoints retrained by `experiments/run_full_benchmark.py` and
  `run_base_paper_replication_and_benchmark.py`. The old checkpoints' provenance is
  unknown; the new ones are reproducible end-to-end from `data/*.csv`.
- `progress.txt`'s "Key Empirical Benchmark Metrics" table disagreed with the only
  runnable script that existed at audit time (e.g. claimed GRU-D +24.06% degradation
  at 40% dropout vs. the actual script's +5.98%, after the mask-bug fix above).
  `progress.txt` is scheduled to be rewritten later in this same remediation pass,
  once `experiments/run_full_benchmark.py` has actually been run, to report only
  numbers traceable to that script or `run_base_paper_replication_and_benchmark.py`.
  (Status at the time of this CHANGELOG entry: the script exists and has been
  smoke-tested; the full multi-seed/multi-station run has not yet executed, so
  progress.txt has NOT been rewritten yet -- do not treat it as already corrected
  until a later CHANGELOG/progress.txt update says so.)
