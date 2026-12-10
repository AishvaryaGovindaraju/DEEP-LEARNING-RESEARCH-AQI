<!-- PROVENANCE: Copied from the predecessor project. Documents the honest novelty assessment of the mu-Gate mechanism (a GLU/channel-attention gate conditioned on a missingness mask, not a new mechanism -- see also src/models/missingness_aware_lstm.py's module docstring) and the literature this project's baselines (GRU-D, Causal RITS, Mask-Concat LSTM) are drawn from. Still accurate for AQI_DL as of 2026-11; venue positioning in Section 4 should be re-read against AQI_DL's actual target venue (Scopus Q2 journal, not an IEEE conference) before manuscript submission. -->

# Literature and Novelty Review: Robust Air Quality Forecasting Under Telemetry Outages

**Author:** Senior Research Scientist & Methodology Auditor  
**Project:** Robust AQI Forecasting Under Sensor Missingness in Indian Municipal Networks  
**Target Venue:** IEEE Applied Conference (e.g., IEEE BigData / IEEE SSCI / IEEE BHI)  
**Date:** October 2026  

---

## 1. Primary Methodological References & Forensic Analysis

### 1. Sutar & Chandra (2021)
- **Title:** "Delhi air quality prediction using LSTM deep learning models with a focus on COVID-19 lockdown"
- **Authors:** Vamshika Sutar, Rohitash Chandra
- **Year / Citation:** 2021, *arXiv:2102.04635* / Repository: `sydney-machine-learning/airpollution_deeplearning`
- **Stable Link:** [https://arxiv.org/abs/2102.04635](https://arxiv.org/abs/2102.04635)
- **Problem Addressed:** Multi-step ahead forecasting of $PM_{2.5}$ across four CAAQMS stations in Delhi during 2019–2020.
- **Methodology:** Univariate and multivariate LSTM, Bi-LSTM, and Encoder-Decoder architectures.
- **Evaluation Protocol:** Chronological split (Jan 2019 – May 2020 train, Jun 2020 – Dec 2020 test).
- **Critical Flaws Identified in This Audit:**
  1. *Future Data Leakage*: Missing values imputed via `df[col].fillna(df[col].median())` across the entire 2-year sequence prior to train/test splitting.
  2. *Normalization Leakage*: `MinMaxScaler` fit on `concat = np.concatenate((train, test), axis=0)`.
  3. *Unnormalized Metric Bug*: Computed Euclidean $L_2$ norm $\sqrt{\sum (y - \hat{y})^2}$ instead of RMSE ($\sqrt{\frac{1}{N}\sum (y - \hat{y})^2}$), inflating reported metrics by $\sqrt{N} \approx 18.55\times$.
- **Claims Challenged:** Any assertion that published baseline metrics in `results/*.txt` represent true physical RMSE ($\mu g/m^3$) is demonstrably false.

---

### 2. Lipton, Kale, & Wetzel (2016)
- **Title:** "Directly Modeling Missing Data in Sequences with RNNs: Improved Classification of Clinical Time Series"
- **Authors:** Zachary C. Lipton, David C. Kale, Randall Wetzel
- **Year / Venue:** 2016, *Proceedings of the 1st Machine Learning for Healthcare Conference (PMLR)*, vol. 56, pp. 253–270.
- **Stable Link:** [https://proceedings.mlr.press/v56/Lipton16.html](https://proceedings.mlr.press/v56/Lipton16.html)
- **Problem Addressed:** Sequence classification over multivariate clinical time series with severe missingness.
- **Methodology:** Demonstrates that concatenating binary observation indicator vectors $[\mathbf{x}_t; \mathbf{m}_t]$ directly into the recurrent layer allows the network to exploit informative missingness patterns without separate imputation models.
- **How It Differs From This Project:** Lipton et al. focused on clinical sequence classification with unconstrained dense concatenation. Our project investigates multi-step regression forecasting under physical sensor degradation in continuous atmospheric environmental data.
- **Claims Challenged in Our Project:** In our original draft, we asserted that learned feature gating would universally outperform mask concatenation. Our empirical audit demonstrated that **under low, uniform missingness ($5\%-9\%$), Mask Concat LSTM matches or outperforms feature gating**, proving that dense concatenation is a much stronger baseline than previously admitted.

---

### 3. Che, Purushotham, Cho, Sontag, & Liu (2018)
- **Title:** "Recurrent Neural Networks for Multivariate Time Series with Missing Values"
- **Authors:** Zhengping Che, Sanjay Purushotham, Kyunghyun Cho, David Sontag, Yan Liu
- **Year / Venue:** 2018, *Scientific Reports (Nature Publishing Group)*, 8(1), Article 6085.
- **DOI / Link:** [https://doi.org/10.1038/s41598-018-24271-9](https://doi.org/10.1038/s41598-018-24271-9)
- **Problem Addressed:** Handling irregular sampling intervals and missing observations in multivariate time series.
- **Methodology:** Introduced **GRU-D**, modifying GRU internal transition gates with continuous exponential decay factors parameterized by elapsed observation time $\Delta t$. Missing inputs decay towards empirical variable means, while hidden states decay towards zero over prolonged unobserved intervals.
- **How It Differs From This Project:** GRU-D was designed for continuous-time medical monitoring with highly irregular time deltas ($\Delta t \in \mathbb{R}^+$). Environmental CPCB CAAQMS networks operate on discrete, regular 8-hour or 1-hour reporting cycles. Modifying internal recurrent gates introduces significant parameter overhead and complicates deployment on edge data loggers.
- **Relevance to Our Work:** Demonstrates that decaying unobserved variables toward empirical baselines is theoretically grounded; our learned fallback parameter $\mathbf{c}_{fallback}$ represents a discrete learnable analog to GRU-D's mean reversion.

---

### 4. Cao, Wang, Li, Zhou, Li, & Li (2018)
- **Title:** "BRITS: Bidirectional Recurrent Imputation for Time Series"
- **Authors:** Wei Cao, Dong Wang, Jian Li, Hao Zhou, Yitan Li, Lei Li
- **Year / Venue:** 2018, *Advances in Neural Information Processing Systems (NeurIPS 2018)*, vol. 31, pp. 6775–6785.
- **Stable Link:** [https://proceedings.neurips.cc/paper/2018/hash/734e6bfcd358e25ac1db0a4241b95651-Abstract.html](https://proceedings.neurips.cc/paper/2018/hash/734e6bfcd358e25ac1db0a4241b95651-Abstract.html)
- **Problem Addressed:** Native time-series imputation without strict state-space assumptions.
- **Methodology:** Bidirectional recurrent network where missing values are treated as variables updated by backward and forward recurrent passes with consistency losses.
- **Why Excluded as an Online Forecaster:** Bidirectional recurrence requires future observations $\mathbf{x}_{t+k}$ to perform imputation at time $t$. In real-time online multi-step forecasting at forecast origin $t$, future observations are strictly non-existent. Deploying BRITS for online forecasting either introduces future leakage or collapses to unidirectional recurrence.

---

### 5. Lim, Arık, Loeff, & Pfister (2021)
- **Title:** "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting"
- **Authors:** Bryan Lim, Sercan Ö. Arık, Nicolas Loeff, Tomas Pfister
- **Year / Venue:** 2021, *International Journal of Forecasting*, 37(4), pp. 1748–1764.
- **DOI / Link:** [https://doi.org/10.1016/j.ijforecast.2021.03.012](https://doi.org/10.1016/j.ijforecast.2021.03.012)
- **Problem Addressed:** Interpretable multi-horizon time-series forecasting across diverse domains.
- **Methodology:** Gated Residual Networks (GRNs) utilizing Gated Linear Units (GLUs) to dynamically suppress uninformative features:
  $$\text{GLU}(\mathbf{\gamma}) = \sigma(\mathbf{W}_{(1)} \mathbf{\gamma} + \mathbf{b}_{(1)}) \odot (\mathbf{W}_{(2)} \mathbf{\gamma} + \mathbf{b}_{(2)})$$
- **Impact on Novelty Assessment:** The feature gating module used in this project:
  $$\mathbf{g}_t = \sigma(\mathbf{W}_x \mathbf{x}_t + \mathbf{W}_m \mathbf{m}_t + \mathbf{b}_g), \quad \tilde{\mathbf{x}}_t = \mathbf{g}_t \odot \mathbf{x}_t + (\mathbf{1} - \mathbf{g}_t) \odot \mathbf{c}$$
  is a direct domain adaptation of Gated Linear Units (GLUs) conditioned on missingness masks. **Claiming this as a novel deep learning architecture is scientifically unsupportable.**

---

### 6. Du, Li, Yang, & Horng (2019)
- **Title:** "Deep Air Quality Forecasting Using Hybrid Deep Learning Framework"
- **Authors:** Shengdong Du, Tianrui Li, Yan Yang, Shi-Jinn Horng
- **Year / Venue:** 2019, *IEEE Transactions on Knowledge and Data Engineering (TKDE)*, 33(6), pp. 2412–2424.
- **DOI / Link:** [https://doi.org/10.1109/TKDE.2019.2954510](https://doi.org/10.1109/TKDE.2019.2954510)
- **Problem Addressed:** Spatio-temporal air quality forecasting in urban sensor networks.
- **Methodology:** Hybrid CNN-LSTM capturing spatial correlation across stations and temporal dynamics.
- **Limitation:** Assumes complete or pre-imputed input matrices; provides no evaluation under progressive sensor dropouts or chronic channel failures.

---

## 2. Novelty Matrix: Comparing This Project with Prior Work

| Model / Approach | Reference | Mechanism for Missingness | Online Causal? | Compute Budget | Robustness Under Outages Tested? | Indian CPCB Real Telemetry? |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Sutar & Chandra (2021)** | *arXiv:2102.04635* | Global Median Imputation (Leaky) | Yes | Low | No | Yes (Delhi) |
| **Mask Concat LSTM** | Lipton et al. (2016) | Direct Mask Concatenation $[\mathbf{x}_t; \mathbf{m}_t]$ | Yes | Low | Partial (Clinical) | No |
| **GRU-D** | Che et al. (2018) | Exponential Recurrent Gate Decay ($\Delta t$) | Yes | Medium | Partial (Clinical) | No |
| **BRITS** | Cao et al. (2018) | Bidirectional Dynamical Imputation | **No (Future Leaks)** | High | Imputation Only | Partial (Beijing) |
| **ST-MVL** | Yi et al. (2016) | Spatial-Temporal Multi-View Interpolation | Partial | Medium | Imputation Only | No |
| **Proposed Study (IEEE Upgrade)** | **This Work** | **Causal Forward-Fill vs. Mask Concat vs. $\mu$-Gate under Structured Blackouts** | **Strictly Yes** | **Low (CPU)** | **Yes (Random, Contiguous Blackout, Chronic Dead)** | **Yes (4 Delhi CAAQMS Stations)** |

---

## 3. Critical Assessment of Architectural Novelty

### Reviewer Verdict on "Architectural Novelty": **REJECT AS A NOVEL ARCHITECTURE**
- **The Equation:** $\mathbf{g}_t = \sigma(\mathbf{W}_x \mathbf{x}_t + \mathbf{W}_m \mathbf{m}_t + \mathbf{b}_g)$ is mathematically identical to a standard Gated Linear Unit (GLU) or a single-layer channel-attention gate (Hu et al., 2018; Lim et al., 2021) fed with a concatenated feature-mask vector.
- **The Fallback:** $\tilde{\mathbf{x}}_t = \mathbf{g}_t \odot \mathbf{x}_t + (\mathbf{1} - \mathbf{g}_t) \odot \mathbf{c}$ is an affine blend between the input and a bias vector.
- **Conclusion:** Any IEEE reviewer from IEEE BigData or IEEE Transactions will instantly recognize this as an existing gating mechanism. **Positioning the paper around architectural novelty is a fatal flaw that guarantees rejection.**

---

## 4. Defensible Repositioning for an Applied IEEE Conference

Instead of manufacturing novelty around a standard gate, we reposition the paper around a **rigorous, high-impact empirical benchmark**:

### Title Strategy:
*"Robust Multi-Step Air Quality Forecasting Under Telemetry Failures: A Causal Benchmark on Indian Municipal Sensor Networks"*

### What Makes This Paper Genuinely Valuable to IEEE Reviewers:
1. **Methodological Rectification:** Exposes and rectifies common data leakage (scaling across train/test, future median imputation) and the unnormalized metric bug in widely downloaded public baselines.
2. **Realistic Outage Taxonomy:** Distinguishes between:
   - *Transient random sensor dropouts* (e.g. packet drop).
   - *Contiguous multi-day blackouts* (e.g. power outages, telemetry node downtime).
   - *Chronic dead channels* (e.g. hardware sensor demise, photoionization detector fouling).
3. **Actionable Operational Guidance:** Provides municipal monitoring agencies with clear empirical evidence:
   - Causal forward-fill is a strong, resilient baseline that handles moderate dropouts effectively.
   - Dense mask concatenation fails catastrophically under chronic dead channels ($+12.5\%$ degradation).
   - Parameter-efficient feature gating isolates dead channels without increasing computational overhead.
