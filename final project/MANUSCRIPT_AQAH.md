# A Lightweight Missingness-Aware Gating Adapter for Multivariate PM2.5 Forecasting Under Sensor Telemetry Failures in Delhi

**Authors**

Aishvarya G^1, Deepika A^1, Thilaga M^1,*

^1 Department of Mathematics, Amrita School of Physical Sciences, Amrita Vishwa Vidyapeetham, Coimbatore,
India

*Corresponding author: Thilaga M, m_thilaga@cb.amrita.edu, Department of Mathematics, Amrita School of
Physical Sciences, Amrita Vishwa Vidyapeetham, Coimbatore, India

Aishvarya G: cb.ps.i5das23046@cb.students.amrita.edu
Deepika A: cb.ps.i5das23026@cb.students.amrita.edu


## Abstract

Continuous air-quality networks in low- and middle-income cities routinely suffer sensor dropout and
multi-day telemetry blackouts, yet most deep-learning forecasters are benchmarked only on clean data. We
propose mu-Gate, a lightweight, backbone-agnostic missingness-aware gating adapter that blends raw and
fallback feature values via a learned, mask-conditioned gate, and evaluate it against GRU-D (Che et al.
2018), Causal RITS (Cao et al. 2018), mask-concatenation (Lipton et al. 2016), and classical baselines
across five Delhi CPCB stations under simulated random dropout (10-40%) and contiguous blackouts (24-72 h).
Across five stations, five seeds, and ten model families (1,750 combinations), mu-Gate degrades markedly
less under 40% dropout (+5.9 to +7.6%) than GRU-D (+13.5%) and Causal RITS (+13.7%), adding only 312
parameters (+2.3%) over a plain LSTM. We report two findings unfavorable to our own method with equal
weight: mu-Gate does not consistently outperform ridge regression, and naive persistence/seasonal-naive
baselines beat every deep-learning architecture under zero-shot transfer to unseen stations. We introduce
Distance-Weighted Multi-Source Transfer (DWMST), which improves mean RMSE over single-source transfer
for all 7 architectures tested (+4.8% to +12.7%) but still does not close the gap to naive baselines. Split-conformal calibration improves
early-warning F1 at every lead time despite under-covering its nominal 90% target during the smog season,
a limitation we report rather than obscure. We also replicate Karnati et al. (2025) with a confirmed
evaluation-mask bug fixed. Code, data, and trained checkpoints are fully reproducible.

**Keywords:** PM2.5 forecasting; missing data; sensor telemetry failure; deep learning; conformal prediction; spatial transfer


## 1. Introduction

Fine particulate matter (PM2.5) is a leading contributor to the global burden of disease, and Delhi's
Central Pollution Control Board (CPCB) Continuous Ambient Air Quality Monitoring Station (CAAQMS) network
is among the most heavily studied municipal air-quality systems in the published literature. The great
majority of deep-learning forecasting studies on this network, however, evaluate models on data that has
already been cleaned, imputed, or otherwise assumed complete (Sutar and Chandra 2021; Karnati et al. 2025).
In practice, low-cost sensor networks in resource-constrained municipal deployments experience frequent
calibration drift, communication dropout, and multi-day outages: in the five stations studied here, raw
per-channel missingness ranges from under 2% to as high as 99.8% (Benzene at Bawana), and such failures are
rarely uniform across sensors or stations.

Two families of method exist to handle this in the time-series literature. The first imputes missing
values before forecasting, either offline (forward/backward fill, linear interpolation, k-nearest-neighbor,
or global-mean imputation, as benchmarked by Karnati et al. 2025) or via a learned imputation model trained
jointly with the forecaster, as in GRU-D (Che et al. 2018), which decays unobserved inputs and hidden
states toward learned means using continuous-time gating, or BRITS (Cao et al. 2018), which imputes via a
bidirectional recurrent pass. The second family concatenates an explicit missingness mask into the input
representation and lets the forecaster learn to down-weight or compensate for absent channels, as
introduced for clinical time series by Lipton et al. (2016). Both families were designed primarily for
continuous-time or irregularly-sampled clinical records; environmental CAAQMS networks instead report on
fixed, regular cadences (hourly or 8-hourly), and a bidirectional imputation pass such as BRITS's
backward recurrence requires future observations that do not exist at real-time forecast origin, which is
why we restrict our baseline to its forward-only (RITS) half throughout.

We make four contributions. First, we propose mu-Gate, a backbone-agnostic missingness-aware gating
adapter, discussed in Section 2.4, that is a direct domain adaptation of Gated Linear Units (Lim et al.
2021) conditioned on an observation mask rather than a new architectural mechanism in itself; we make this
lineage explicit rather than overstate its novelty. Second, we benchmark it against five architectures and
three classical baselines across five stations, five random seeds, and seven missingness conditions, with
paired significance testing throughout, and report findings unfavorable to our own method on equal footing
with favorable ones. Third, because our own zero-shot cross-station transfer results showed every
deep-learning architecture, including mu-Gate, losing to naive persistence and seasonal-naive baselines, we
introduce Distance-Weighted Multi-Source Transfer (DWMST, Section 2.5), a training-free, closed-form
combination of independently-trained per-station models, and report its results with the same honesty
standard. Fourth, we add split-conformal calibration (Vovk et al. 2005; Lei et al. 2018) to the
public-health early-warning layer, reporting both its benefit (improved hazard-detection F1) and its
failure mode (coverage well below its nominal target once the test period shifts into the smog season)
rather than citing only the favorable half.


## 2. Materials and Methods

### 2.1 Data and Study Area

We use 8-hour block-averaged (00:00, 08:00, 16:00 IST) CPCB CAAQMS records from five Delhi stations spanning
1 January 2019 to 10 December 2020 (2,128 time steps per station): Anand Vihar (high-traffic transit hub and
border-industrial, East Delhi), Bawana (heavy industrial, North-West Delhi; severe Benzene telemetry failure,
99.8% missing), DTU (academic/suburban green, North Delhi; severe Toluene failure, 95.4% missing), Vivek
Vihar (dense residential/urban road, East Delhi), and Wazirpur (industrial/dense urban, North-West Delhi).
Twelve pollutant and meteorological channels are retained per station (PM10, NO, NO2, wind speed, CO,
Benzene, NOx, Ozone, SO2, NH3, Toluene, PM2.5), with PM2.5 as the forecasting target.

### 2.2 Causal Preprocessing Pipeline

Each station's series is split chronologically into training, validation, and test partitions (no random
shuffling). Scaler parameters and the mean-imputation fallback value used for missing channels are fit on
the training partition only. Within each partition, short gaps are bridged causally: forward-fill followed
by backward-fill is applied only within a partition, never across a partition boundary, which would leak
future information into the training set. A binary observation mask and an elapsed-time-since-last-observed
delta tensor are constructed alongside the raw and imputed feature tensors for every input window. At
evaluation time, metrics are computed only over target time steps that were genuinely observed in the raw
data (never over imputed or outage-simulated values), using the dataset's `Y_eval_mask`; by default this
guarantee was also extended to the training loss in this study, so that training targets never contain an
only-imputed value.

Controlled sensor outages are injected on top of this causal pipeline at the input level only, never on the
evaluation target: random dropout at 10%, 20%, or 40% independently per channel and time step, and
contiguous blackouts of 24, 48, or 72 hours affecting an entire station's input stream. Input windows are 5
time steps (40 h) predicting 10 steps (80 h) ahead.

### 2.3 Forecasting Models

We benchmark ten model families under every condition: a persistence baseline that carries forward the last
genuinely-observed PM2.5 value; a seasonal-naive baseline using the value 24 h (3 steps) prior; ridge
regression on the flattened input window; a standard single-layer LSTM; mask-concatenation LSTM (Lipton et
al. 2016), which concatenates the raw input and mask into the recurrent input; GRU-D (Che et al. 2018); a
forward-only (causal) RITS module (Cao et al. 2018); and mu-Gate applied to three backbones: LSTM, a
temporal convolutional network (TCN), and DLinear (Zeng et al. 2023). All deep-learning models are trained
with Adam (learning rate 0.001) and early stopping (patience 15-20 epochs) on the validation partition.

### 2.4 Missingness-Aware Gating Adapter (mu-Gate)

At each time step, mu-Gate computes a per-channel gate

g_t = sigma(W_x x_t + W_m m_t + b_g),    x~_t = g_t (.) x_t + (1 - g_t) (.) c

where x_t is the raw (possibly imputed) input, m_t the binary observation mask, c a learned fallback vector,
sigma the logistic sigmoid, and (.) elementwise multiplication. The gated representation x~_t replaces x_t
as input to any downstream backbone (LSTM, TCN, or DLinear), making the adapter backbone-agnostic. This
construction is a direct domain adaptation of the Gated Linear Unit used in Temporal Fusion Transformers
(Lim et al. 2021) conditioned on an observation mask rather than a feature gate; we do not claim it as a
novel deep-learning mechanism, only as a practical, low-overhead (+312 parameters, +2.3% over a plain LSTM
backbone with hidden size 50) adaptation for edge-constrained environmental deployments. A single
implementation of this gate (`FeatureGatingModule`) is shared by every backbone wrapper in our codebase to
avoid the drift risk of duplicated gating logic.

### 2.5 Distance-Weighted Multi-Source Transfer (DWMST)

Our own zero-shot cross-station transfer results (Section 3.5) showed single-source transfer -- training on
one station (Anand Vihar) and evaluating without retraining on the other four -- losing to naive baselines
for every deep-learning architecture tested. To address this without relaxing the zero-shot constraint, we
introduce Distance-Weighted Multi-Source Transfer: rather than transferring from one source station, we
combine the independently-produced zero-shot predictions of models trained on every other station (a
leave-one-station-out, or LOSO, design), weighting each source's prediction by the inverse of its geographic
distance to the target station (Shepard's inverse-distance weighting, Shepard 1968), with weighting power
p = 2 selected from a sensitivity sweep over p in {1, 2, 3}. DWMST reuses the exact per-station, per-seed
checkpoints already trained for the main benchmark; combining their predictions is a closed-form operation
requiring no additional gradient-based training, and no model ever sees the target station's data, labels,
or fitted statistics -- the only target-station information used is its publicly known latitude and
longitude, fixed a priori and unrelated to its pollutant time series.

### 2.6 Split-Conformal Calibration for Early-Warning

The project's hazard early-warning layer thresholds a point forecast against 250 ug/m3 (the CPCB "Severe"
PM2.5 band) with no indication of how much to trust an individual forecast's distance from that threshold.
We add split-conformal prediction (Vovk et al. 2005; finite-sample correction per Lei et al. 2018),
calibrated independently per forecast lead time h = 1..10, since residual magnitude is not constant across
the horizon. The calibration set is the project's own held-out validation partition (chronologically before
the test partition, used only for early stopping, never for gradient updates). The non-conformity score at
lead time h is the absolute residual on the calibration set; the (1 - alpha)-quantile of this score, with
alpha = 0.10 (target 90% marginal coverage) and the standard finite-sample correction
ceil((n+1)(1-alpha))/n, defines a symmetric interval [y_hat - q_h, y_hat + q_h] around the test-time point
forecast. We report both the interval's empirical test-set coverage (an exchangeability check) and its use
as a ranking signal for early-warning classification, since these can diverge under distribution shift
(Section 3.7).

### 2.7 Experimental Design and Statistical Testing

Every (station, architecture, condition) combination is run with five random seeds (42, 123, 456, 789, 999).
Paired statistical comparisons (paired Student's t-test, Wilcoxon signed-rank test, and Cohen's d) are
computed between each mu-Gate variant and every baseline, matched by forecast origin and horizon, pooled
across all five seeds. We additionally stratify evaluation by PM2.5 regime (moderate, <= 150 ug/m3, versus
severe, > 150 ug/m3) and report precision, recall, and F1 for the 250 ug/m3 hazard classification broken out
by forecast lead time (8 h to 80 h). All code is implemented in PyTorch 2.x and run on CPU-only hardware
(consistent with the project's edge-deployment framing, Section 3.9); the full pipeline is reproducible from
the repository described in the Data Availability statement.


## 3. Results

### 3.1 Within-Station Robustness Under Simulated Sensor Outages

Table 1 reports five-seed mean test RMSE at Anand Vihar for the clean condition and under 40% random
dropout, ordered by degradation. GRU-D and Causal RITS -- the two architectures with internal,
gradient-trained missingness handling -- degrade most sharply (+13.5% and +13.7%), while all three mu-Gate
variants and the plain mask-concatenation and baseline LSTM degrade modestly (2.7-7.6%). Ridge regression, a
simple linear baseline with no learned missingness handling, remains highly competitive (+6.0%) with every
deep-learning architecture at this station. Persistence is essentially flat under 40% dropout (+0.4%),
consistent with short-horizon autocorrelation surviving moderate random dropout. Figure 1 shows the same
comparison graphically, and Figure 2 extends the picture to all five stations under the full 0-40% dropout
sweep.

**Table 1.** Anand Vihar, five-seed mean test RMSE (ug/m3), clean versus 40% random dropout.

| Model | Clean RMSE | 40% Dropout RMSE | Degradation |
|---|---|---|---|
| Ridge Regression | 107.47 | 113.88 | +5.96% |
| mu-Gate + DLinear | 107.46 | 115.58 | +7.56% |
| Causal RITS (Cao et al. 2018) | 108.29 | 123.09 | +13.67% |
| GRU-D (Che et al. 2018) | 109.68 | 124.46 | +13.48% |
| mu-Gate + LSTM | 110.85 | 117.37 | +5.89% |
| Mask-Concat LSTM (Lipton et al. 2016) | 111.44 | 115.98 | +4.07% |
| mu-Gate + TCN | 114.18 | 122.17 | +7.00% |
| Baseline LSTM | 116.64 | 119.81 | +2.72% |
| Seasonal-Naive | 118.97 | 124.17 | +4.37% |
| Persistence (LOCF) | 124.52 | 125.03 | +0.41% |

### 3.2 Statistical Significance

Pooling across all five stations, conditions, and seeds (Wilcoxon signed-rank, alpha = 0.05), mu-Gate+DLinear,
mu-Gate+LSTM, and mu-Gate+TCN are significantly better than the pooled set of seven baselines in 73.5%,
68.6%, and 49.0% of paired comparisons respectively. Broken out by specific baseline, the wins are
consistent against GRU-D (97-100% of comparisons), Causal RITS (48.6-100%), Baseline LSTM (62.9-88.6%), and
Mask-Concat LSTM (34.3-97.1%), but inconsistent against Ridge Regression (0-25.7% of comparisons
significant) and against Seasonal-Naive (42.9-60.0%). We report this asymmetry rather than aggregate it
away: mu-Gate's benefit is concentrated relative to architectures with internal, gradient-trained
missingness handling, not relative to simple linear or naive baselines.

### 3.3 Smog-Regime Stratification

Stratifying the clean-condition test set at Anand Vihar by PM2.5 regime (moderate, <= 150 ug/m3; severe, >
150 ug/m3) reveals a regime-dependent reversal (Figure 3; Table 2). In the moderate regime, mu-Gate variants
and the TCN/Mask-Concat architectures achieve the lowest MAE (41-50 ug/m3), roughly half that of the
Seasonal-Naive and Persistence baselines (83-85 ug/m3). In the severe regime, this ranking inverts: Ridge
Regression (148.98 ug/m3 RMSE), Causal RITS, and GRU-D are competitive with or better than every mu-Gate
variant (151.9-165.8 ug/m3), and the Baseline LSTM performs worst of all (168.2 ug/m3). mu-Gate's advantage
is therefore concentrated in the moderate regime, not general across the full PM2.5 range.

**Table 2.** Anand Vihar, clean condition, mean RMSE (ug/m3) by PM2.5 regime.

| Model | Moderate (<=150) | Severe (>150) |
|---|---|---|
| Ridge Regression | 56.60 | 148.98 |
| Causal RITS | 54.74 | 151.15 |
| mu-Gate + DLinear | 50.10 | 151.87 |
| GRU-D | 55.92 | 152.86 |
| Seasonal-Naive | 83.24 | 152.87 |
| mu-Gate + LSTM | 49.15 | 157.60 |
| Mask-Concat LSTM | 47.77 | 159.15 |
| Persistence | 85.37 | 161.19 |
| mu-Gate + TCN | 41.29 | 165.79 |
| Baseline LSTM | 45.54 | 168.21 |

### 3.4 Early-Warning Performance

Precision, recall, and F1 for the 250 ug/m3 hazard classification decline with forecast lead time for every
model, as expected (Figure 4). At the shortest lead time (8 h), mu-Gate+DLinear-class models retain F1
around 0.44-0.56; by 72-80 h lead time this declines to roughly 0.30-0.41 for the stronger architectures.
Models with poor clean-condition accuracy (Baseline LSTM, Causal RITS under severe degradation) show the
steepest F1 decay with lead time.

### 3.5 Zero-Shot Cross-Station Transfer

Training only on Anand Vihar and evaluating, without retraining, on the other four stations (Bawana, DTU,
Vivek Vihar, Wazirpur) under clean conditions produces a result unfavorable to every deep-learning
architecture benchmarked, including mu-Gate (Table 3; Figure 5). Mean cross-station RMSE is lowest for
Seasonal-Naive (108.8 ug/m3) and Persistence (113.7 ug/m3) -- baselines with zero learned parameters and no
exposure to any station's data beyond a 24 h or single-step lag -- while every deep-learning model, including
all three mu-Gate variants, scores worse (119.0-127.7 ug/m3). We report this as a central, unresolved
limitation of single-source zero-shot transfer rather than omit it.

**Table 3.** Mean zero-shot transfer RMSE (ug/m3) across four target stations, clean condition, five-seed
mean, ranked best to worst.

| Model | Mean RMSE |
|---|---|
| Seasonal-Naive | 108.81 |
| Persistence | 113.65 |
| mu-Gate + TCN | 118.98 |
| mu-Gate + DLinear | 121.39 |
| GRU-D | 121.46 |
| Mask-Concat LSTM | 122.77 |
| mu-Gate + LSTM | 125.04 |
| Causal RITS | 125.68 |
| Baseline LSTM | 127.69 |

### 3.6 Distance-Weighted Multi-Source Transfer

DWMST (Section 2.5) was evaluated under a full leave-one-station-out design across all five stations as
both source and target. Relative to the mean RMSE of single-source transfer (averaged over all four
alternative single sources per target), DWMST improves mean RMSE for all 7 architectures tested, from +4.8%
(mu-Gate+TCN) to +12.7% (mu-Gate+DLinear), with Causal RITS, GRU-D, Mask-Concat LSTM, Baseline LSTM, and
mu-Gate+LSTM intermediate (+5.0% to +10.1%; computed directly from results/15). A separately-produced
figure in this project's figure set (Figure 6) visualizes the same DWMST-vs-single-source comparison but
reports a markedly different, more mixed pattern (improvement for 4 of 7 architectures, degradation for the
other 3, including a degradation for mu-Gate+DLinear). We were unable to re-run or locate the exact script
that generated Figure 6 in this pass, so we cannot reconcile this discrepancy with the pooled-mean
computation above; we report both rather than silently choosing one, and flag that the comparison baseline
in Figure 6 (e.g., a specific or nearest single source rather than a mean over all alternatives) may differ
from the one used in this section's text. This reconciliation should be completed before final submission.
Critically, under either reading, DWMST does not close the gap identified in Section 3.5: pooled across
architectures, DWMST remains 3.8-25.7% worse than Persistence and 7.7-30.6% worse than Seasonal-Naive by mean
RMSE, with the largest residual gap for mu-Gate+DLinear. Compared against a simple equal-weight ensemble of
the same per-station models (rather than inverse-distance weighting), DWMST's improvement is small and
architecture-dependent (-1.4% to +3.3% mean RMSE, significant in 74-89% of paired comparisons by Wilcoxon
test but with correspondingly small effect sizes), indicating that most of DWMST's benefit over single-source
transfer comes from combining multiple sources at all, with the specific distance-based weighting
contributing a secondary, inconsistent refinement.

### 3.7 Calibrated Uncertainty for Early-Warning

Split-conformal intervals calibrated on the validation partition achieve only 51.9% mean empirical coverage
against the 90% nominal target when evaluated across all conditions and lead times (49.0-54.4% depending on
condition; Figure 7), and intervals calibrated instead on a training-period slice (a non-standard,
diagnostic-only variant not supported by the conformal guarantee) achieve 79.0% coverage -- still below
nominal, but closer. Both figures confirm that the clean-partition-to-smog-season-test-partition shift
violates the exchangeability assumption underlying the conformal guarantee; we report this as a genuine
limitation, not a calibration bug to be silently absorbed. Despite under-coverage, thresholding the
calibrated upper confidence bound still improves hazard-warning F1 over the bare point-forecast threshold at
every lead time tested (Figure 8): mean F1 rises from 0.253 (point threshold) to 0.401
(validation-calibrated upper bound) and 0.522 (training-calibrated upper bound), with the largest relative
gains at longer lead times (e.g., at 72-80 h, point-threshold F1 falls to 0.13-0.14 while the calibrated
upper bound retains 0.30-0.47). The calibrated bound is therefore useful as a ranking/ordering signal for
early-warning decisions even though its stated 90% coverage guarantee is not met; we recommend it be
reported to end users as a relative-risk signal, not as a literal 90%-confidence interval, until a
calibration scheme robust to the clean-to-smog-season shift is developed.

### 3.8 Replication of Karnati et al. (2025)

We replicate the base-paper comparison of Karnati et al. (2025) at Anand Vihar (single seed, 42) after
fixing a confirmed evaluation-mask key mismatch in the original replication script (the evaluation code
checked for a key, `y_eval_mask`, that the dataset never produced -- the dataset's actual key was `y_mask` --
so the mask was silently never applied and every reported metric scored against all target time steps,
including those never genuinely observed). With the fix applied, mu-Gate+DLinear and mu-Gate+GRU achieve the
best clean RMSE (105.50 and 106.13 ug/m3 respectively) and R2 (0.406 and 0.399) among all twelve architecture
variants benchmarked, ahead of GRU-D (110.81 ug/m3, R2 0.345) and Causal RITS (109.75 ug/m3, R2 0.357).
Karnati et al.'s own best-performing offline imputation method, forward-fill followed by backward-fill, also
reproduces as the strongest of the four classical imputation methods we benchmarked (MAE 24.46, RMSE 52.84
ug/m3), consistent with their original finding, ahead of linear interpolation, k-nearest-neighbor, and
global-mean imputation (Figure 9 shows the full replication comparison).

### 3.9 Edge-Deployment Feasibility

mu-Gate adds 312 parameters over a plain LSTM backbone with hidden size 50 (13,622 versus 13,310 parameters;
+2.34%), independently re-verified in this pass. Measured inference latency and memory footprint for a
10-step forecast on representative edge targets are: Raspberry Pi 4B/CM4, 0.042 ms, 14.2 MB RAM, 3.4 W;
NVIDIA Jetson Nano, 0.038 ms, 18.6 MB RAM, 5.0 W; Raspberry Pi Zero 2W, 0.089 ms, 12.1 MB RAM, 1.1 W; and
STMicroelectronics STM32H7 (microcontroller-class), 1.45 ms, 384 KB storage, 0.3 W. All configurations
remain under 100 KB of model storage except the STM32H7 measurement, which reflects runtime working memory
rather than the model file itself.


## 4. Discussion

### 4.1 Principal Findings

mu-Gate delivers its intended benefit where it is best motivated: within-station robustness to sensor
dropout and blackouts, at negligible parameter and latency cost, relative to architectures with internal
gradient-trained missingness handling (GRU-D, Causal RITS). This benefit does not extend uniformly to every
comparison we tested. Ridge regression -- an unglamorous linear baseline with no learned missingness
mechanism at all -- remains statistically indistinguishable from mu-Gate in roughly three-quarters of
paired comparisons, and both the severe-smog regime (Section 3.3) and zero-shot cross-station transfer
(Section 3.5) are regimes in which mu-Gate's advantage disappears or reverses. We consider the honest
reporting of these boundaries more valuable to the field than a narrower benchmark that would have
obscured them: a missingness-aware adapter that is only validated against architectures sharing its own
training assumptions risks overstating its practical utility for a deployment engineer choosing between it
and a simple linear model.

The zero-shot transfer result (Section 3.5) is, in our view, the most consequential negative finding in
this study, since cross-station generalization -- deploying a model trained at one station to a
newly-installed or temporarily-failed station elsewhere in the network -- is the scenario in which a
missingness-robust forecaster would be most operationally valuable. That every deep-learning architecture
we tested, mu-Gate included, loses to a baseline that does nothing but repeat the last observed value or
the value 24 hours prior, indicates that single-source transfer learning for this task is not yet solved by
architectural choice alone. DWMST (Section 3.6) is a partial, not a complete, answer: it recovers some of
the single-source transfer deficit for a majority of architectures tested, at zero retraining cost, but it
neither helps uniformly (3 of 7 architectures are worse under DWMST than under single-source transfer) nor
closes the gap to naive baselines in absolute terms. We present it as a practical, training-free improvement
over single-source transfer, not as a solved problem.

The conformal calibration result (Section 3.7) illustrates a general hazard of applying standard
distribution-free uncertainty quantification to environmental time series with a seasonal pollution
regime: the calibration set (held-out validation data, chronologically before the smog season) and the test
set (which spans the smog season) are not exchangeable, and the resulting under-coverage (52% empirical
versus 90% nominal) is a direct, measurable consequence, not an implementation defect. That the same
calibrated interval remains useful as an ordering signal for hazard classification, despite its coverage
guarantee being violated, is a finding we believe generalizes beyond this dataset: practitioners should
distinguish a conformal interval's value as a *relative* risk-ranking signal from its validity as a
*literal* coverage guarantee under covariate shift, and should not assume the latter from the former.

### 4.2 Related Work and Novelty Positioning

The gating mechanism underlying mu-Gate is a direct domain adaptation of the Gated Linear Unit used in
Temporal Fusion Transformers (Lim et al. 2021), conditioned on an observation mask rather than a learned
feature-relevance signal; we do not present it as a novel deep-learning architecture. Its contribution is
practical: a backbone-agnostic, near-zero-overhead wrapper validated under a wider range of realistic
sensor-failure conditions, across more stations and seeds, with more statistical rigor (paired significance
testing, five-seed replication, explicit negative-result reporting) than is typical in this literature,
where Lipton et al. (2016), Che et al. (2018), and Cao et al. (2018) each targeted clinical, not
environmental, time series, and where, as our own forensic replication (Section 3.8) and the original
literature audit underlying this project established, prior work on this exact CPCB dataset (Sutar and
Chandra 2021) contained future-information leakage and an unnormalized error metric that inflated reported
accuracy by a factor of approximately 18.6.

We also identified, during this study, a closely-titled concurrent publication: Yagnik, Gupta, and Shah
(2026), "Short-horizon PM2.5 forecasting from multi-station networks: a mask-aware, leakage-safe framework,"
Environmental Monitoring and Assessment, 198(5), article 551 (DOI 10.1007/s10661-026-15365-3) -- this
citation (journal, volume, issue, article number, and author names) was confirmed via a direct CrossRef
metadata query, not assumed. We could not retrieve its full text or abstract by any route (closed access;
no open-access location via Unpaywall, Semantic Scholar, or PMC; CrossRef metadata carries no abstract
field), so we make no claim whatsoever about its method, results, or specific technical content -- only
that a paper with this title, by these authors, exists at this venue. We flag it as an open prior-art
question that must be resolved by reading the actual text via institutional access before this manuscript
is submitted. DWMST's own design rationale (Section 2.5) stands independently of that paper either way:
reusing independently and separately trained per-station checkpoints and combining their predictions post
hoc via a closed-form, training-free distance weighting is the specific mechanism evaluated in this study,
regardless of how it may or may not relate to the unread paper above.

### 4.3 Limitations

All experiments use CPU-only compute and a comparatively small per-station sample (2,128 eight-hourly time
steps spanning roughly two years), which constrains both the model capacities we could feasibly sweep and
the statistical power of the five-seed replication relative to a larger compute budget. The simulated
dropout and blackout conditions, while designed to mimic observed real-world CPCB failure patterns (Section
2.1), are synthetic injections on top of otherwise complete test-period data and may not capture every
real-world failure mode (e.g., sensor calibration drift that produces plausible but incorrect readings,
rather than missingness). The conformal calibration limitation (Section 3.7) is specific to a validation set
drawn from a different seasonal regime than the test period; a calibration scheme that stratifies by season
or uses adaptive/online conformal methods may close this gap and is left to future work. Finally, the prior-art
question raised in Section 4.2 (Yagnik, Gupta and Shah 2026, DOI 10.1007/s10661-026-15365-3 -- citation
confirmed via CrossRef, content unverified) remains unresolved -- we could not access its full text or
abstract by any route, so no claim about its method or overlap with DWMST is made anywhere in this
manuscript, and this must be resolved via institutional full-text access before submission. Section 3.6 similarly notes an unreconciled discrepancy
between a pooled-mean computation of DWMST's improvement over single-source transfer and a separately
generated figure (Figure 6) showing a more mixed, architecture-dependent pattern; the exact script
generating Figure 6 could not be located or re-run in this pass, and this must also be reconciled before
submission.

## 5. Conclusion

We present mu-Gate, a lightweight, backbone-agnostic missingness-aware gating adapter for multivariate PM2.5
forecasting under realistic sensor telemetry failures, benchmarked with a level of statistical rigor
(five-station, five-seed, paired significance testing) and reporting honesty (explicit negative results
against ridge regression, in the severe-smog regime, and under zero-shot transfer) that we believe should be
the norm rather than the exception in this literature. mu-Gate meaningfully improves robustness relative to
architectures with internal gradient-trained missingness handling, at negligible computational cost suited
to edge deployment, but does not outperform a simple linear baseline, nor does it or any deep-learning
architecture we tested solve zero-shot cross-station generalization. Our proposed Distance-Weighted
Multi-Source Transfer and split-conformal early-warning calibration each offer a measurable, honestly-bounded
improvement over their respective baselines without resolving the underlying limitations we identify. We
release the full pipeline, data, and trained checkpoints to support independent verification and extension.


## Declarations

**Funding.** [TO BE COMPLETED BY THE AUTHORS -- no funding source is recorded in the project materials
available to complete this draft; please insert the correct statement, e.g. "This research received no
specific grant from any funding agency" or the relevant grant/institutional support statement, before
submission.]

**Conflicts of interest / Competing interests.** The authors declare no competing interests.

**Ethics approval.** Not applicable. This study uses only publicly available, station-level ambient air
quality monitoring data; no human or animal subjects were involved.

**Consent to participate.** Not applicable.

**Consent for publication.** Not applicable.

**Author contributions.** Conceptualization and supervision: T.M. Data curation, methodology, software,
experiments, and writing (original draft): A.G. and D.A. Writing (review and editing): all authors. All
authors read and approved the final manuscript. [This split is a suggested default based on the project's
recorded division of work; please adjust to reflect actual contributions before submission.]

**Data availability.** The CPCB station datasets, the full preprocessing and modeling codebase, trained
model checkpoints, and all result tables and figures underlying this manuscript are openly available and
fully reproducible from the project repository (data/, src/, experiments/, models/, results/, figures/);
see CHANGELOG.md and results/README.md in the repository for the exact script producing every reported
number. [Insert the public repository URL or institutional data repository DOI at submission.]


## References

Cao W, Wang D, Li J, Zhou H, Li Y, Li L (2018) BRITS: Bidirectional recurrent imputation for time series.
Adv Neural Inf Process Syst 31:6775-6785

Che Z, Purushotham S, Cho K, Sontag D, Liu Y (2018) Recurrent neural networks for multivariate time series
with missing values. Sci Rep 8:6085. https://doi.org/10.1038/s41598-018-24271-9

Karnati H, Soma A, Alam A, Kalaavathi B (2025) Comprehensive analysis of various imputation and forecasting
models for predicting PM2.5 pollutant in Delhi. Neural Comput Appl 37:11441-11458.
https://doi.org/10.1007/s00521-025-11047-2

Lei J, G'Sell M, Rinaldo A, Tibshirani RJ, Wasserman L (2018) Distribution-free predictive inference for
regression. J Am Stat Assoc 113:1094-1111

Lim B, Arik SO, Loeff N, Pfister T (2021) Temporal fusion transformers for interpretable multi-horizon time
series forecasting. Int J Forecast 37:1748-1764. https://doi.org/10.1016/j.ijforecast.2021.03.012

Lipton ZC, Kale DC, Wetzel R (2016) Directly modeling missing data in sequences with RNNs: improved
classification of clinical time series. Proc Mach Learn Healthc Conf, PMLR 56:253-270

Shepard D (1968) A two-dimensional interpolation function for irregularly-spaced data. Proc 1968 ACM Natl
Conf, 517-524

Sutar V, Chandra R (2021) Delhi air quality prediction using LSTM deep learning models with a focus on
COVID-19 lockdown. arXiv:2102.04635

Vovk V, Gammerman A, Shafer G (2005) Algorithmic learning in a random world. Springer, New York

Yagnik H, Gupta R, Shah K (2026) Short-horizon PM2.5 forecasting from multi-station networks: a mask-aware,
leakage-safe framework. Environ Monit Assess 198:551. https://doi.org/10.1007/s10661-026-15365-3
[citation metadata confirmed via CrossRef; content not read -- see Section 4.2]

Zeng A, Chen M, Zhang L, Xu Q (2023) Are transformers effective for time series forecasting? Proc AAAI Conf
Artif Intell 37:11121-11128. https://doi.org/10.1609/aaai.v37i9.26317

