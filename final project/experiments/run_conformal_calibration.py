"""
experiments/run_conformal_calibration.py

Split conformal prediction for calibrated early-warning uncertainty (2026-12
Q1 extension). Addresses a documented limitation of the existing hazard
early-warning analysis: it thresholds a bare point forecast against 250
ug/m3 with no indication of how much to trust an individual forecast's
distance from that threshold.

Method: split conformal prediction, calibrated separately per forecast lead
time h=1..10 since residual magnitude is not constant across the horizon
(computing one quantile per step, rather than pooling all steps into a
single quantile, is the straightforward per-horizon generalization of the
method -- any specific prior paper name for this exact variant is NOT cited
here, since it could not be independently verified in this session; the
general split-conformal procedure itself (Vovk, Gammerman & Shafer's
"Algorithmic Learning in a Random World", and the finite-sample quantile
correction popularized by Lei et al. 2018, "Distribution-Free Predictive
Inference for Regression", JASA) is well-established and is what is
actually implemented below):
  1. Calibration set = this project's own held-out validation partition
     (chronologically BEFORE the test partition; never used for gradient
     training, only for early stopping) -- reusing the exact val split
     already defined in src/data/causal_pipeline.py.
  2. Non-conformity score at lead time h: |y_val - y_hat_val|.
  3. q_h = finite-sample-corrected (1-alpha) quantile of that score,
     level = min(1, ceil((n+1)(1-alpha))/n), alpha=0.10 -> target 90%
     marginal coverage.
  4. Test-time interval: [y_hat_test - q_h, y_hat_test + q_h].

Reuses the exact within-station trained checkpoints (models/*.pt) and the
exact pipeline / test-set construction from run_full_benchmark.py -- no
retraining.

Reports, honestly rather than assumed:
  - Empirical test-set coverage by condition and lead time: the conformal
    guarantee is an EXCHANGEABILITY assumption between calibration and test
    data. The clean test condition approximately satisfies this; the
    simulated-outage conditions (dropout/blackout) are a deliberate
    covariate shift relative to the clean validation calibration set, so
    coverage is measured, not assumed, under every condition.
  - A calibrated hazard-warning criterion (warn if the upper confidence
    bound exceeds 250 ug/m3) against the existing point-threshold
    criterion, compared on precision/recall/F1 per lead time -- the
    deployment-relevant trade-off a municipal agency would actually face
    (a more conservative warning rule trades precision for recall).

Produces:
  results/18_conformal_calibration_coverage.csv
  results/19_conformal_calibrated_hazard_warning.csv
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, 'experiments'))

from src.data.causal_pipeline import load_station_dataframe, split_dataframe_chronological, CausalDataPipeline

import run_full_benchmark as rfb

DEVICE = torch.device('cpu')
RESULTS_DIR = rfb.RESULTS_DIR
MODELS_DIR = rfb.MODELS_DIR
STATIONS = rfb.STATIONS
SEEDS = rfb.SEEDS
CONDITIONS = rfb.CONDITIONS
N_OUT = rfb.N_OUT
HAZARD_THRESH = rfb.HAZARD_THRESH

DL_ARCHS = ['Baseline_LSTM', 'Mask_Concat_LSTM', 'GRU_D', 'Causal_RITS',
            'muGate_LSTM', 'muGate_TCN', 'muGate_DLinear']
ALPHA = 0.10  # -> target 90% marginal coverage
MIN_CAL_POINTS = 10  # skip a (station, seed, horizon) if calibration set is this small


def load_checkpoint_model(arch_name, station_key, seed, input_dim=12, n_out=N_OUT):
    factory = rfb.model_factories(input_dim=input_dim, n_out=n_out)[arch_name]
    model = factory()
    ckpt_path = os.path.join(MODELS_DIR, f"{arch_name.lower()}_{station_key}_seed{seed}.pt")
    state = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


def conformal_quantile(residuals, alpha=ALPHA):
    n = len(residuals)
    if n < MIN_CAL_POINTS:
        return np.nan
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(residuals, level, method='higher'))


def main():
    t_start = time.time()
    print("=== run_conformal_calibration.py starting ===")

    station_list = list(STATIONS.keys())
    coverage_rows = []
    hazard_rows = []

    for seed in SEEDS:
        t_seed = time.time()
        for station_key in station_list:
            csv_path = os.path.join(BASE_DIR, 'data', STATIONS[station_key])
            df = load_station_dataframe(csv_path)
            df_train, df_val, df_test = split_dataframe_chronological(df)

            pipeline = CausalDataPipeline(n_steps_in=rfb.N_IN, n_steps_out=rfb.N_OUT)
            train_ds, val_ds = pipeline.fit_train_val(df_train, df_val)
            val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
            train_loader_noshuffle = DataLoader(train_ds, batch_size=64, shuffle=False)

            test_dsets = {cname: pipeline.prepare_test_dataset(df_test, dropout_rate=dr, blackout_hours=bh, seed=seed)
                          for cname, (dr, bh) in CONDITIONS.items()}
            test_loaders = {k: DataLoader(v, batch_size=64, shuffle=False) for k, v in test_dsets.items()}

            for arch in DL_ARCHS:
                model = load_checkpoint_model(arch, station_key, seed)

                # Variant A ("val_calibrated"): textbook split-conformal, calibration
                # set = the model's own held-out validation partition (never used for
                # gradient updates). Valid split-conformal IF calibration and test are
                # exchangeable.
                val_preds, val_targets, val_mask, _ = rfb.predict_dl(model, val_loader, pipeline)
                H = val_preds.shape[1]
                q_h_val = np.full(H, np.nan)
                for h in range(H):
                    m = val_mask[:, h]
                    if m.sum() >= MIN_CAL_POINTS:
                        resid = np.abs(val_preds[m, h] - val_targets[m, h])
                        q_h_val[h] = conformal_quantile(resid)

                # Variant B ("train_calibrated"): calibration set = the training
                # partition itself (Jan 2019-May 2020, >1 full annual cycle including
                # the Oct-Nov 2019 crop-burning smog episode -- see DATA_DICTIONARY.md).
                # NOT a textbook-valid conformal procedure (these residuals are
                # in-sample / optimistically biased, since the model was fit to
                # minimize exactly this error) -- included deliberately as a
                # diagnostic to test whether the validation partition's seasonal
                # narrowness, not the conformal method itself, is what drives
                # undercoverage; reported honestly as such, not presented as a
                # second valid guarantee.
                train_preds, train_targets, train_mask, _ = rfb.predict_dl(model, train_loader_noshuffle, pipeline)
                q_h_train = np.full(H, np.nan)
                for h in range(H):
                    m = train_mask[:, h]
                    if m.sum() >= MIN_CAL_POINTS:
                        resid = np.abs(train_preds[m, h] - train_targets[m, h])
                        q_h_train[h] = conformal_quantile(resid)

                for cname, loader in test_loaders.items():
                    preds, targets, mask, _ = rfb.predict_dl(model, loader, pipeline)

                    for variant_name, q_h in [('val_calibrated', q_h_val), ('train_calibrated', q_h_train)]:
                        upper = preds + q_h.reshape(1, -1)
                        lower = preds - q_h.reshape(1, -1)

                        for h in range(H):
                            if np.isnan(q_h[h]):
                                continue
                            m = mask[:, h]
                            if m.sum() == 0:
                                continue
                            lead_hours = (h + 1) * 8
                            covered = (targets[m, h] >= lower[m, h]) & (targets[m, h] <= upper[m, h])
                            coverage_rows.append(dict(
                                station=station_key, arch=arch, seed=seed, condition=cname,
                                variant=variant_name, lead_hours=lead_hours, q_half_width=float(q_h[h]),
                                empirical_coverage=float(covered.mean()), n=int(m.sum())))

                            t_h, p_h, u_h = targets[m, h], preds[m, h], upper[m, h]
                            true_haz = t_h > HAZARD_THRESH
                            criteria = [('point_threshold', p_h > HAZARD_THRESH)] if variant_name == 'val_calibrated' else []
                            criteria.append((f'calibrated_upper_bound_{variant_name}', u_h > HAZARD_THRESH))
                            for crit_name, pred_haz in criteria:
                                tp = int(np.sum(true_haz & pred_haz))
                                fn = int(np.sum(true_haz & (~pred_haz)))
                                fp = int(np.sum((~true_haz) & pred_haz))
                                prec = tp / max(1, tp + fp)
                                rec = tp / max(1, tp + fn)
                                f1 = 2 * prec * rec / max(1e-8, prec + rec)
                                hazard_rows.append(dict(
                                    station=station_key, arch=arch, seed=seed, condition=cname,
                                    lead_hours=lead_hours, criterion=crit_name,
                                    precision=prec, recall=rec, f1=f1, n_true_hazard=int(true_haz.sum())))
        print(f"  seed={seed} done in {time.time() - t_seed:.1f}s")

    df_cov = pd.DataFrame(coverage_rows)
    df_cov.to_csv(os.path.join(RESULTS_DIR, '18_conformal_calibration_coverage.csv'), index=False)
    print(f"\nSaved results/18_conformal_calibration_coverage.csv ({len(df_cov)} rows)")

    df_haz = pd.DataFrame(hazard_rows)
    df_haz.to_csv(os.path.join(RESULTS_DIR, '19_conformal_calibrated_hazard_warning.csv'), index=False)
    print(f"Saved results/19_conformal_calibrated_hazard_warning.csv ({len(df_haz)} rows)")

    print(f"\n=== run_conformal_calibration.py complete in {(time.time() - t_start) / 60.0:.1f} minutes ===")


if __name__ == '__main__':
    main()
