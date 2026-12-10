# AQI_DL — Final Project (Consolidated)

**Assembled**: 2026-12-09, by consolidating multiple scattered copies found on disk into one
authoritative folder. This folder is code + data + results + checkpoints + figures only —
**no manuscript material is included here** (per explicit instruction: manuscript/journal work
is on hold until requested separately).

## Where this came from

Your machine had several independent copies/branches of this project. This folder was built by
reading the actual code in each and keeping only the one lineage that is (a) fully bug-fixed,
(b) fully reproducible from the code present, and (c) the most complete/up-to-date:

- **Source of this consolidation**: `DEEP LEARNING RESEARCH AQI\DEEP LEARNING RESEARCH AQI\AQI_DL\AQI_DL\`
  — the fully remediated project (bug fixes + 5-seed benchmark + two further 2026-12 extensions,
  see below). This is the only copy whose `results/` and `models/` are actually produced by the
  `src/`/`experiments/` code sitting next to them.
- **Excluded, and why**:
  - `DEEP LEARNING RESEARCH AQI\DEEP LEARNING RESEARCH AQI\AQI_DL\` (the OUTER copy, one level up)
    — a stale pre-remediation snapshot (`progress.txt` is the original 5,926-byte version, still
    carrying the y_mask bug, the Bi-LSTM indexing bug, and the duplicated mu-Gate code).
  - `aqi_robust_forecasting\aqi_robust_forecasting\` — the predecessor/collaborator codebase.
    Its genuinely useful reference docs (DATA_DICTIONARY.md, INDEPENDENT_AUDIT.md,
    LITERATURE_AND_NOVELTY_REVIEW.md) were already copied into the remediated project earlier and
    are included below; its runner scripts do not reproduce any number in this project and were
    not used.
  - `AQI_DL\FINAL_SUBMISSION\` — an independently-built "final" package (different code
    conventions: `analyze.py`/`data.py`/`models.py`) with its own results and a near-complete
    submission folder (cover letter, manuscript, figures). This was **not verified by this
    consolidation** and may use a different, unaudited pipeline — flagged for your review, not
    merged in.
  - `paper for sem8_aqldl\` — manuscript/template material for a different venue (an
    ICICC2027 conference submission), unrelated to the current Scopus Q2 journal target.

## What's new since the last reported remediation (2026-12, undocumented until now)

Two extensions exist in the source copy that were **not** part of the previously-reported 5-seed
remediation and are not yet reflected in `progress.txt`'s own section headers (that file's prose
still ends at the 5-seed milestone). Both are legitimate, well-documented, and reuse existing
checkpoints with no retraining:

1. **Distance-Weighted Multi-Source Transfer (DWMST)** — `src/models/spatial_transfer.py`,
   `experiments/run_spatial_transfer_extension.py` → `results/14-17`. Combines zero-shot
   predictions from models trained on every *other* station, weighted by inverse geographic
   distance to the target station, to address the project's own documented weak spot (single-source
   zero-shot transfer losing to naive baselines).

   **⚠ ACTION NEEDED BEFORE SUBMISSION**: this module's own docstring flags an unresolved
   prior-art check — a closely-titled paper, *"Short-horizon PM2.5 forecasting from multi-station
   networks: a mask-aware, leakage-safe framework"* (DOI `10.1007/s10661-026-15365-3`, indexed on
   PubMed), was found by title/DOI search but its full text could not be retrieved (closed access,
   no open-access route found). Its authorship and exact method are **not independently verified**.
   Do not cite that paper's authors or method by name until someone has read the actual text
   (institutional access or the authors' own copy).

2. **Split conformal calibration** — `experiments/run_conformal_calibration.py` →
   `results/18-19`. Adds calibrated 90%-coverage prediction intervals per forecast lead time to the
   hazard early-warning analysis, with honestly-reported coverage breakdown by condition (the
   conformal guarantee holds best under the clean condition; dropout/blackout conditions are a
   documented covariate shift relative to the calibration set).

   **⚠ NEGATIVE FINDING, must be reported honestly in any manuscript**: `Fig18` (see below) shows
   the validation-calibrated intervals achieve only ~52-58% empirical coverage against a 90%
   nominal target during the test period's smog season — a real exchangeability-assumption
   violation, not a cosmetic issue. Despite this, `Fig19` shows thresholding the calibrated upper
   confidence bound still improves hazard-warning F1 over a bare point-forecast threshold at every
   lead time — the interval remains useful as a ranking signal even though its stated 90% coverage
   is not met. Report both findings together; do not cite only the F1 improvement.

## Figures added during this consolidation pass (2026-12-09)

`Fig17_DWMST_Improvement_by_Architecture.png`, `Fig18_Conformal_Calibration_Coverage.png`, and
`Fig19_Conformal_Calibrated_Hazard_F1.png` were not present in the source `AQI_DL\AQI_DL\figures\`
folder (results 14-19 had no visualizations there) — found instead in a side folder,
`paper for sem8_aqldl\figures\` (built for a different, ICICC2027 conference target), visually
verified to be legitimate, correctly-captioned plots of the correct result files, and copied in
here with standardized names. Everything else in that side folder (two manuscript .docx files, a
Springer template, and duplicate copies of results 01-04/14-19 and the 3 extension scripts) was
left behind — it is manuscript material for a different venue, not part of this
code+results+data package.

## Folder contents

```
data/            5 raw CPCB station CSVs (Anand Vihar, Bawana, DTU, Vivek Vihar, Wazirpur)
src/             Bug-fixed, consolidated codebase (data/, models/, evaluation/, training/, visualization/)
experiments/      run_full_benchmark.py, run_spatial_transfer_extension.py, run_conformal_calibration.py
run_base_paper_replication_and_benchmark.py   Fixed Karnati et al. replication script (root-level)
models/           175 trained checkpoints (5 stations x 5 seeds x architectures), ~8.3 MB total
results/          16 reproducible CSVs (01-07, 12-19) + README.md mapping each file to its script
results/_archived_non_reproducible/   11 pre-remediation CSVs + the 3-seed backup, kept for
                  historical reference only — NOT traceable to any current script, must not be
                  cited as results
figures/          21 figures (Fig01-19 + 2 hand-drawn architecture diagrams)
*.ipynb           8 narrative notebooks (data ingestion, forensic audit, benchmarks, reports)
progress.txt, CHANGELOG.md, DATA_DICTIONARY.md, INDEPENDENT_AUDIT.md,
LITERATURE_AND_NOVELTY_REVIEW.md, requirements.txt
```

## Explicitly NOT included (per your instruction to hold off on manuscript work)

`MANUSCRIPT_DRAFT.md/.docx`, `SUBMISSION_CHECKLIST.md`, `JOURNAL_SHORTLIST.md` — these exist in
the source copy but were left out of this folder since you asked not to start on the manuscript
yet. They're still available (nested AQI_DL\AQI_DL or as artifacts from the earlier session) if
you want them added back later.

## Reproducing everything from scratch

```
pip install -r requirements.txt
python experiments/run_full_benchmark.py              # -> results/00-07, models/*.pt
python run_base_paper_replication_and_benchmark.py     # -> results/12-13
python experiments/run_spatial_transfer_extension.py   # -> results/14-17
python experiments/run_conformal_calibration.py        # -> results/18-19
```
