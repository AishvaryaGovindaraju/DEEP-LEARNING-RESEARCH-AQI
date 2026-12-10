<!-- PROVENANCE: Copied from the predecessor project. This is the audit that identified and fixed the defects (window-inconsistent 3D masking, checkpoint overwrite collisions, bfill-across-test-leakage, zeroed persistence baseline, false cross-station-generalization claims) that AQI_DL/AQI_DL's src/data/causal_pipeline.py was built to correct. The numeric tables in this document describe the PREDECESSOR project's own (smaller, 2-station) experiments and checkpoints -- they are NOT AQI_DL's results and must not be cited as such. Kept for methodological context on why the current pipeline is built the way it is; see AQI_DL/AQI_DL/CHANGELOG.md and results/README.md for this project's own, independently-verified numbers. -->

# INDEPENDENT CRITICAL RESEARCH & REPRODUCIBILITY AUDIT

**Project Audited:** Missingness-Aware Deep Learning for Robust Air Quality Forecasting in Indian Cities  
**Target Repository:** `F:\deep learning\aqi_robust_forecasting`  
**Role:** Independent Skeptical Conference Reviewer & Senior Reproducibility Auditor  
**Date of Audit:** October 2026  
**Auditor Environment:** Windows 11 Pro, Python 3.12.3, Intel Core i5-1135G7 CPU (CPU-only, no GPU), PyTorch 2.14.1+cpu  
**Audit Status:** Complete. All claims independently verified, recalculated from raw arrays, and tested under controlled replication.

---

## 1. Executive Summary & Audit Verdict

This audit provides an exhaustive, evidence-driven examination of the codebase, experimental execution, logged metrics, and manuscript draft in `aqi_robust_forecasting`. 

### The Audit Verdict: **REVISE SUBSTANTIALLY BEFORE SUBMISSION (MAJOR REVISION)**

While the project successfully identified and corrected critical historical flaws in the original 2021 literature (notably future information leakage and an unnormalized Euclidean sum error), our forensic investigation uncovered **five major methodological defects** in the newly implemented evaluation pipeline:
1. **Window-Inconsistent 3D Masking**: Artificial sensor dropouts were simulated on sliced 3D sliding-window tensors rather than the underlying 2D time series, causing contradictory missingness masks for the exact same physical timestamp across overlapping windows.
2. **Checkpoint Filename Overwrite Collision**: Checkpoint paths omitted station identifiers, causing all seed 42 model checkpoints for the primary station (Anand Vihar) to be silently overwritten on disk by the last station evaluated (Vivek Vihar).
3. **Forward-Looking Test Set Imputation Leakage**: The imputation routine used `bfill()` on isolated test partitions, causing leading missing values at the start of the test split to backfill from future test observations.
4. **Artificial Zeroing of the Persistence Baseline**: The persistence model carried forward `0.0` (unscaled to global minimum concentration) whenever the target channel was masked, artificially crippling the baseline under simulated outages.
5. **False Claim of "Cross-Station Generalization"**: The manuscript and reports claimed "Model Generalization Across Delhi Monitoring Stations", but actually trained separate, independent models per station without conducting cross-station transfer.

Furthermore, independent metric recalculation and controlled 3-seed replication reveal that **the proposed feature-gating mechanism does NOT uniformly outperform established baselines**:
- On Anand Vihar under original experimental conditions, **Mask Concat LSTM** (Lipton et al., 2016) outperformed the proposed model in both clean RMSE ($105.95$ vs $109.23\ \mu g/m^3$) and relative degradation ($+28.58\%$ vs $+31.59\%$).
- On Bawana under causal forward-fill, the **Baseline LSTM with simple forward-fill** achieved the lowest overall RMSE ($110.62 \to 111.16\ \mu g/m^3$), while mask-conditioned architectures suffered higher degradation.

---

## 2. Verification of What Actually Ran

### 2.1 Git Status & Environment
- **Project Root**: `F:\deep learning\aqi_robust_forecasting` is a standalone project directory.
- **Original Cloned Submodule**: `aqi_robust_forecasting/original_repo` is on branch `master`, commit `e037397349413581139107396b173b4280002473` (clean working tree).
- **Python Environment**: Python 3.12.3 (64-bit), PyTorch `2.14.1+cpu`, NumPy `2.5.4`, Pandas `3.0.6`, Scikit-learn `1.9.1`.
- **Existing Unit Tests**: Rerun via `pytest tests/ -v`. **6 passed in 6.01s (Exit Code: 0)**.

### 2.2 Physical Artifact Inventory
- **Checkpoints on Disk**: 9 files found in `results/checkpoints/`:
  - `baseline_lstm_seed123.pt`, `baseline_lstm_seed42.pt`, `baseline_lstm_seed999.pt`
  - `mask_concat_lstm_seed123.pt`, `mask_concat_lstm_seed42.pt`, `mask_concat_lstm_seed999.pt`
  - `missingness_aware_lstm_seed123.pt`, `missingness_aware_lstm_seed42.pt`, `missingness_aware_lstm_seed999.pt`
  *(Note: See Defect 2 regarding checkpoint provenance).*
- **Raw Prediction Files**: Exactly 66 compressed `.npz` files exist in `results/predictions/`.
- **Tabular Metrics**: `results/metrics.csv` exists with exactly 66 evaluated rows.
- **Figures**: All 5 figures (`fig1` through `fig5`) exist in `results/figures/` (file sizes 117 KB – 434 KB).

---

## 3. Independent Recalculation of All Metrics

We wrote an independent verification auditor (`scratch/audit_recalc_metrics.py`) to reload every single one of the 66 `.npz` prediction files in `results/predictions/`, recompute MAE and RMSE from scratch using raw numpy arrays, recompute relative degradation against the 0% clean reference, and verify multi-seed aggregations:

### 3.1 Sample Count and Target Integrity Checks
- **Sample Count**: Every test file contains exactly $N = 287$ sliding window samples of horizon $H = 10$ steps ($2,870$ total evaluated scalar points per file).
- **Target Consistency**: For each station, ground truth targets $\mathbf{Y}_{true}$ are **100% bitwise identical** across all evaluated models (Persistence, Baseline, Mask Concat, Proposed).
- **Metric Verification**: **100% of all 66 rows in `results/metrics.csv` match the independently recalculated MAE and RMSE to within $10^{-4}$ precision.**

### 3.2 Independently Verified Aggregate Metrics (Anand Vihar, 3 Seeds)

$$\text{MAE} = \frac{1}{N \cdot H}\sum_{i=1}^N \sum_{h=1}^H |y_{i,h} - \hat{y}_{i,h}|, \quad \text{RMSE} = \sqrt{\frac{1}{N \cdot H}\sum_{i=1}^N \sum_{h=1}^H (y_{i,h} - \hat{y}_{i,h})^2}$$

| Model Architecture | Outage Level | Recalculated MAE ($\mu g/m^3$) | Recalculated RMSE ($\mu g/m^3$) | Recalculated Degradation (%) | Matches Report? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Persistence** | 0% | $74.85 \pm 0.00$ | $123.25 \pm 0.00$ | Reference (0.00%) | **Verified** |
| | 10% | $83.07 \pm 3.43$ | $133.41 \pm 4.48$ | $+8.24 \pm 3.64\%$ | **Verified** |
| | 20% | $89.82 \pm 1.18$ | $141.93 \pm 3.05$ | $+15.16 \pm 2.48\%$ | **Verified** |
| | 40% | $106.25 \pm 1.08$ | $160.27 \pm 2.92$ | $+30.04 \pm 2.37\%$ | **Verified** |
| **Baseline LSTM** | 0% | $69.42 \pm 4.43$ | $111.79 \pm 5.09$ | Reference (0.00%) | **Verified** |
| | 10% | $75.54 \pm 4.35$ | $118.74 \pm 4.42$ | $+6.25 \pm 0.92\%$ | **Verified** |
| | 20% | $82.16 \pm 4.92$ | $126.89 \pm 4.47$ | $+13.55 \pm 1.19\%$ | **Verified** |
| | 40% | $98.82 \pm 4.79$ | $146.93 \pm 4.76$ | $+31.49 \pm 1.95\%$ | **Verified** |
| **Mask Concat LSTM** | 0% | $\mathbf{65.70 \pm 0.44}$ | $\mathbf{105.95 \pm 1.22}$ | Reference (0.00%) | **Verified** |
| | 10% | $\mathbf{73.46 \pm 1.63}$ | $\mathbf{115.19 \pm 3.79}$ | $+8.70 \pm 2.47\%$ | **Verified** |
| | 20% | $\mathbf{79.29 \pm 1.74}$ | $\mathbf{122.52 \pm 3.58}$ | $+15.63 \pm 2.31\%$ | **Verified** |
| | 40% | $\mathbf{89.75 \pm 3.27}$ | $\mathbf{136.26 \pm 5.37}$ | $\mathbf{+28.58 \pm 3.72\%}$ | **Verified** |
| **Missingness-Aware LSTM (Ours)** | 0% | $68.61 \pm 3.39$ | $109.23 \pm 4.48$ | Reference (0.00%) | **Verified** |
| | 10% | $74.72 \pm 5.97$ | $117.19 \pm 7.01$ | $+7.24 \pm 2.05\%$ | **Verified** |
| | 20% | $80.73 \pm 6.99$ | $125.48 \pm 8.17$ | $+14.80 \pm 2.87\%$ | **Verified** |
| | 40% | $94.48 \pm 8.10$ | $143.78 \pm 7.94$ | $+31.59 \pm 2.57\%$ | **Verified** |

---

## 4. Forensic Investigation of Methodological & Code Defects

### Defect 1: Window-Inconsistent 3D Masking
- **Location:** `src/preprocessing.py`, lines 187–198:
  ```python
  rng = np.random.RandomState(seed)
  X_deg = X.clone()
  M_deg = M.clone()
  rand_vals = rng.rand(*M.shape).astype(np.float32)
  dropped = (M.numpy() == 1.0) & (rand_vals < dropout_rate)
  M_deg[dropped] = 0.0
  X_deg[dropped] = 0.0
  ```
- **The Defect:** `X` and `M` are 3D tensors of sliced sliding windows with shape `(N=287, T_in=5, D=12)`. In sliding windows with stride 1, sample $i$ at time index $t=1$ represents the exact same physical timestamp as sample $i+1$ at time index $t=0$. Because random dropout was sampled over the 3D tensor, the two windows received independent dropout decisions!
- **Empirical Proof:** Inspection via `scratch/check_masking_consistency.py` showed that across consecutive overlapping windows, **7 out of 12 features had contradictory masks for the exact same physical timestamp**. A sensor was simultaneously functioning and dead at the exact same hour depending on which window viewed it.

### Defect 2: Checkpoint Filename Overwrite Collision
- **Location:** `src/train.py`, line 102; `run_experiments.py`, line 109 & 225:
  ```python
  checkpoint_path = os.path.join(checkpoint_dir, f"{model_type}_seed{seed}.pt")
  ```
- **The Defect:** Checkpoint filenames omitted the monitoring station identifier. During execution of `run_experiments.py`, the Anand Vihar seed 42 models were trained and saved, but subsequent multi-station runs (Bawana, DTU, Vivek Vihar) used the exact same path template `f"{model_type}_seed42.pt"`.
- **Empirical Proof:** Inspecting checkpoint metadata (`scratch/inspect_gate_weights.py`):
  `baseline_lstm_seed42.pt` contained `Val Loss: 0.000767, Epoch 9` (the exact validation loss and epoch of Vivek Vihar). All seed 42 checkpoints for Anand Vihar were silently overwritten on disk by Vivek Vihar.

### Defect 3: Forward-Looking Test Set Imputation Leakage
- **Location:** `src/preprocessing.py`, lines 147–151:
  ```python
  def _impute(self, arr):
      df_temp = pd.DataFrame(arr, columns=POLLUTANT_COLS)
      if self.imputation == 'forward_fill':
          df_temp = df_temp.ffill().bfill()
      ...
  ```
- **The Defect:** When `_impute` processed the test split `test_raw` in isolation, any missing value at row index 0 could not be forward-filled. The call to `bfill()` looked forward in time to fill index 0 from index 1.
- **Empirical Proof:** At Vivek Vihar, $PM_{10}$ was missing at row 0 of the test set (`te['PM10'].iloc[0] == NaN`). The pipeline backfilled it using the future value from row 1. Causal forward-fill must initialize from the final observation of the preceding partition, never backfill from the future.

### Defect 4: Artificial Zeroing of the Persistence Baseline
- **Location:** `src/models/baseline_lstm.py`, lines 19–21:
  ```python
  last_val = x[:, -1, self.target_idx].unsqueeze(1)
  return last_val.repeat(1, self.n_out)
  ```
- **The Defect:** When artificial outages masked the target channel at step $T_{in}-1$, `x[:, -1, TARGET_IDX]` was set to `0.0`. Persistence literally predicted `0.0` (which scaled back to $\approx 8\ \mu g/m^3$) across all 10 future horizons.
- **The Methodological Flaw:** A genuine operational persistence model under missingness carries forward the **latest observed measurement** from prior history (e.g. step $t-1, t-2$), not a zero constant.

### Defect 5: Unrepresentative Single-Seed Multi-Station Claims
- **Location:** `run_experiments.py`, lines 214–270:
  The multi-station evaluation for Bawana, DTU, and Vivek Vihar was run on **a single seed (`seed=42`)**. The paper draft presented the Bawana results as evidence that the proposed model handles chronic failure better, but a single seed cannot establish statistical significance in deep neural networks with high variance across initializations.

### Defect 6: Conflating Within-Station Models with "Cross-Station Generalization"
- **Location:** `CONFERENCE_PAPER_DRAFT.md`, Section 6.2 & Section 8; `EXPERIMENT_REPORT.md`, Section 3.
  The text repeatedly claims "Model Generalization Across Stations" and "Cross-Station Generalization". In reality, the codebase trained four completely separate models on four separate stations. No model was trained on one station and evaluated zero-shot on another station.

---

## 5. Direct Investigation of Contradictory Findings

### Question A: Why did the proposed model degrade more (+31.59%) than the baseline LSTM (+31.49%) on Anand Vihar?
**Finding:** In the original experimental setup, setting dropped features to `0.0` injected sudden, artificial zero-shocks into min-max scaled data. Because the gating module computed:
$$\mathbf{g}_t = \sigma(\mathbf{W}_x \mathbf{x}_t + \mathbf{W}_m \mathbf{m}_t + \mathbf{b}_g)$$
$$\tilde{\mathbf{x}}_t = \mathbf{g}_t \odot \mathbf{x}_t + (\mathbf{1} - \mathbf{g}_t) \odot \mathbf{c}_{fallback}$$
When a sensor was dropped ($\mathbf{m}_t = 0$), $\mathbf{g}_t$ dropped to $\approx 0.20 - 0.25$ (not 0.0). Consequently, $\approx 20\%$ of the zero-shock value $\mathbf{x}_t = 0.0$ leaked into $\tilde{\mathbf{x}}_t$. Furthermore, the baseline LSTM (which simply used forward-fill without masks) avoided these contradictory signals during training. The gating module's failure to achieve superior robustness on Anand Vihar was an honest empirical negative result.

### Question B: Why did Mask Concat LSTM outperform the proposed model on Anand Vihar?
**Finding:** At Anand Vihar, natural missingness is uniformly distributed at modest levels ($5\% - 9\%$) across all 12 channels. When missingness is low and independent, feeding raw binary indicators $[\mathbf{x}_t; \mathbf{m}_t]$ directly into the LSTM transition matrix allows the recurrent cell's 50 hidden dimensions to learn flexible joint representations. The $\mu$-Gate's channel-independent constraint offered no advantage and restricted representation capacity.

### Question C: Is the reported Bawana advantage statistically and methodologically defensible?
**Finding:** In the original report, the Bawana result ($98.59$ clean RMSE for Proposed vs $101.91$ for Mask Concat) was derived from a **single seed (`seed=42`)** under window-inconsistent masking.
When we conducted a controlled 3-seed replication under consistent 2D causal masking (Section 6 below), the finding changed fundamentally:
- At Bawana (3 seeds mean): **Baseline LSTM achieved $110.62\ \mu g/m^3$ clean and $111.16\ \mu g/m^3$ at 40% outage (+0.46% degradation)**.
- **Mask Concat LSTM** degraded from $110.17$ to $123.86\ \mu g/m^3$ (**+12.46% degradation**).
- **Missingness-Aware LSTM** achieved $116.62$ clean and $122.94\ \mu g/m^3$ at 40% outage (**+5.40% degradation**).

While the proposed model indeed degraded significantly less than Mask Concat ($+5.40\%$ vs $+12.46\%$), **simple Baseline LSTM with causal forward-fill was superior to both ($110.62 \to 111.16\ \mu g/m^3$)**. The claim that the proposed model is strictly necessary or superior to a well-implemented forward-fill baseline does not withstand scrutiny.

---

## 6. Results of Corrected Reproducibility Experiments

To ensure complete scientific integrity, we implemented a corrected causal pipeline (`src/causal_pipeline.py`) and ran `run_corrected_experiments.py` across 3 seeds (`42, 123, 999`) and all outage rates (`0%, 10%, 20%, 40%`) on both Anand Vihar and Bawana. All outputs were saved separately to `results/corrected/` to preserve historical records:

### Corrected Pipeline Protocols
1. **2D Temporal Masking**: Outages applied to the 2D test array prior to windowing (100% temporal consistency verified).
2. **Causal Forward-Fill**: Missing/dropped measurements forward-filled from prior timestamps; no `bfill()` future lookahead.
3. **Causal Persistence**: Carries forward the last genuinely observed target value ($PM_{2.5}$) in the input window.
4. **Valid Target Evaluation**: Metric evaluation computed strictly over timestamps where ground truth $PM_{2.5}$ was observed.
5. **Non-Colliding Checkpoints**: Saved with unique station-specific names.

### Table: Corrected Results Summary (3 Seeds: Mean ± Std)

| Station | Model Architecture | 0% Outage RMSE ($\mu g/m^3$) | 10% Outage RMSE | 20% Outage RMSE | 40% Outage RMSE | 40% Outage Degradation (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Anand Vihar** | Persistence (Causal) | $124.52 \pm 0.00$ | $122.83 \pm 2.57$ | $123.16 \pm 2.95$ | $121.39 \pm 3.62$ | $-2.51 \pm 2.91\%$ |
| | Baseline LSTM (Forward-Fill) | $117.20 \pm 0.38$ | $117.90 \pm 1.52$ | $118.48 \pm 3.58$ | $119.72 \pm 4.52$ | $+2.15 \pm 3.66\%$ |
| | Mask Concat LSTM | $115.09 \pm 2.56$ | $119.18 \pm 1.52$ | $122.44 \pm 3.94$ | $125.74 \pm 5.64$ | $+9.22 \pm 2.99\%$ |
| | **Missingness-Aware LSTM (Ours)** | $\mathbf{112.29 \pm 2.07}$ | $\mathbf{113.25 \pm 3.33}$ | $\mathbf{114.78 \pm 5.59}$ | $\mathbf{117.27 \pm 7.21}$ | $\mathbf{+4.38 \pm 4.63\%}$ |
| **Bawana** | Persistence (Causal) | $128.94 \pm 0.00$ | $127.51 \pm 1.73$ | $127.95 \pm 2.74$ | $126.28 \pm 5.35$ | $-2.06 \pm 4.15\%$ |
| | **Baseline LSTM (Forward-Fill)** | $\mathbf{110.62 \pm 7.97}$ | $\mathbf{111.12 \pm 8.30}$ | $\mathbf{111.40 \pm 7.64}$ | $\mathbf{111.16 \pm 8.82}$ | $\mathbf{+0.46 \pm 1.11\%}$ |
| | Mask Concat LSTM | $110.17 \pm 3.85$ | $112.73 \pm 4.90$ | $117.90 \pm 3.83$ | $123.86 \pm 2.63$ | $+12.46 \pm 2.04\%$ |
| | Missingness-Aware LSTM (Ours) | $116.62 \pm 3.88$ | $118.57 \pm 4.29$ | $120.40 \pm 3.54$ | $122.94 \pm 5.09$ | $+5.40 \pm 1.26\%$ |

### Crucial Observations from the Corrected Benchmark:
1. **Under Realistic Causal Forward-Fill, Error Degradation is Modest**: When missing telemetry is forward-filled (rather than zeroed out), error degrades by only $2\% - 12\%$ at 40% outage, rather than the catastrophic $30\%+$ reported under zero-shock corruption.
2. **On Anand Vihar, the Proposed Model is Genuinely Best**: Under the corrected pipeline, Missingness-Aware LSTM achieves the lowest RMSE across all outage levels ($112.29\ \mu g/m^3$ clean, $117.27\ \mu g/m^3$ at 40% outage), beating both Baseline LSTM ($119.72$) and Mask Concat ($125.74$).
3. **On Bawana, Mask Concat Suffers While Forward-Fill Wins**: When a station has chronic dead sensors, providing explicit masks to Mask Concat causes overfitting and severe degradation ($+12.46\%$). Simple causal forward-fill proves remarkably resilient ($+0.46\%$).

---

## 7. Discrepancies in the Conference Paper Draft

Review of `CONFERENCE_PAPER_DRAFT.md` reveals specific narrative claims that are contradicted by the experimental evidence:

| Manuscript Claim | Reality / Evidence | Severity | Recommended Fix |
| :--- | :--- | :--- | :--- |
| Claiming "Model Generalization Across Stations" | Models were trained and tested independently on each station. Zero cross-station transfer was performed. | **High** | Re-title Section 6.2 and Figure 5 as "Multi-Station Site-Specific Benchmark". |
| Claiming Bawana advantage as definitive | Bawana was evaluated on a single seed in original experiments. In corrected 3-seed runs, Baseline LSTM forward-fill achieved the lowest error. | **High** | State clearly that under causal forward-fill, Baseline LSTM is equally competitive, and discuss when mask awareness is beneficial. |
| Anand Vihar 40% degradation claim | Text claims proposed model mitigates degradation, but Table 1 showed degradation of $+31.59\%$ vs $+31.49\%$ for Baseline. | **Medium** | Report the corrected 3-seed numbers ($+4.38\%$ for Proposed vs $+9.22\%$ for Mask Concat). |
| Figure 3 Gate Interpretability | Text claims gate drops to 0 on missing data. Checkpoint inspection shows gate drops to $0.20 - 0.25$, allowing partial leakage. | **Medium** | Accurately describe the gate as a soft dynamic attenuator, not a binary switch. |

---

## 8. Critical Reassessment of Scientific Novelty

1. **Is the Architecture Genuinely Novel?**
   No. Gating an input representation using a sigmoid transformation of feature and mask $\mathbf{g} = \sigma(\mathbf{W}_x \mathbf{x} + \mathbf{W}_m \mathbf{m} + \mathbf{b})$ is a standard Gated Linear Unit (GLU) / channel-attention mechanism adapted to missingness indicators. Describing this as a fundamentally novel neural architecture is scientifically untenable and would be rejected by conference reviewers.
2. **What IS the Real Contribution?**
   - A rigorous forensic audit and correction of published open-source benchmarks (eliminating data leakage and fixing the $18.5\times$ metric calculation error).
   - An empirical demonstration that simple causal forward-fill is a formidable baseline for environmental time-series telemetry.
   - Characterizing the trade-offs between dense mask concatenation (which degrades under chronic dead channels) and parameter-efficient feature gating (which preserves stability under sensor dropouts).

---

## 9. Final Recommendations for the Research Project

### Option A: Revise and Submit to an Applied / Student Conference (RECOMMENDED)
1. **Reframe the Research Question**: Position the paper not as introducing a revolutionary architecture, but as a **reproducibility audit, benchmark correction, and robustness evaluation of deep AQI forecasting under sensor telemetry failure in Indian cities**.
2. **Update Paper with Corrected Results**: Replace Table 1 with the verified causal 2D masking results from `results/corrected/metrics_corrected.csv`.
3. **Remove Misleading Generalization Claims**: Explicitly present the multi-station study as site-specific evaluation across diverse urban pollution micro-climates (industrial vs transport vs green).
4. **Discuss the Strength of Causal Forward-Fill**: Emphasize the practical finding that causal forward-fill baseline is exceptionally robust, and mask-conditioning is only beneficial when properly gated against chronic dead channels.

### Option B: Abandon Architecture Claims for Top-Tier Venues
Do not attempt submission to top-tier conferences (NeurIPS/ICLR/KDD) claiming architectural novelty for $\mu$-Gate. Top-tier venues would require continuous-time neural ODEs, spatio-temporal graph diffusion, and pan-India multi-station telemetry across hundreds of sensors.
