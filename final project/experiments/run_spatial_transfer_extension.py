"""
experiments/run_spatial_transfer_extension.py

Q1-grade technical contribution (2026-12): Distance-Weighted Multi-Source
Transfer (DWMST) -- see src/models/spatial_transfer.py for the full design
rationale. Evaluates DWMST against existing zero-shot transfer results using
full leave-one-station-out (LOSO): each of the 5 CPCB stations is, in turn,
the held-out target, with the other 4 as sources (generalizing the original
single-source, Anand-Vihar-only transfer setup in run_full_benchmark.py).

Reuses the exact per-station, per-seed trained checkpoints already produced
by run_full_benchmark.py (models/*.pt) -- no retraining -- and reuses that
script's prepare_foreign_test_dataset / predict_dl / compute_metrics /
model_factories so the evaluation protocol (causal masking, chronological
split, inverse-scaling round-trip) is IDENTICAL to the rest of the project.

Produces:
  results/14_distance_weighted_spatial_transfer_full_metrics.csv
  results/15_distance_weighted_spatial_transfer_summary.csv
  results/16_idw_power_sensitivity_ablation.csv
  results/17_dwmst_significance_tests.csv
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

from src.data.causal_pipeline import (
    load_station_dataframe, split_dataframe_chronological, CausalDataPipeline,
    TARGET_IDX
)
from src.models.spatial_transfer import idw_weights, combine_predictions

import run_full_benchmark as rfb  # reuse the canonical pipeline/model/eval code

DEVICE = torch.device('cpu')
RESULTS_DIR = rfb.RESULTS_DIR
MODELS_DIR = rfb.MODELS_DIR
STATIONS = rfb.STATIONS
SEEDS = rfb.SEEDS
CONDITIONS = rfb.CONDITIONS
N_OUT = rfb.N_OUT

DL_ARCHS = ['Baseline_LSTM', 'Mask_Concat_LSTM', 'GRU_D', 'Causal_RITS',
            'muGate_LSTM', 'muGate_TCN', 'muGate_DLinear']


def load_checkpoint_model(arch_name, station_key, seed, input_dim=12, n_out=N_OUT):
    factory = rfb.model_factories(input_dim=input_dim, n_out=n_out)[arch_name]
    model = factory()
    ckpt_path = os.path.join(MODELS_DIR, f"{arch_name.lower()}_{station_key}_seed{seed}.pt")
    state = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


def main():
    t_start = time.time()
    print("=== run_spatial_transfer_extension.py starting ===")

    dfs = {}
    pipelines = {}
    for station_key, fname in STATIONS.items():
        csv_path = os.path.join(BASE_DIR, 'data', fname)
        df = load_station_dataframe(csv_path)
        df_train, df_val, df_test = split_dataframe_chronological(df)
        dfs[station_key] = (df_train, df_val, df_test)
        pipeline = CausalDataPipeline(n_steps_in=rfb.N_IN, n_steps_out=rfb.N_OUT)
        pipeline.fit_train_val(df_train, df_val)
        pipelines[station_key] = pipeline
        print(f"[{station_key}] pipeline fit (train target mean={pipeline.train_means[TARGET_IDX]:.2f})")

    station_list = list(STATIONS.keys())

    full_rows = []
    power_rows = []
    sig_cache = {}  # (target, arch, seed, cname) -> dict(dwmst, equal, targets, mask)

    for seed in SEEDS:
        t_seed = time.time()
        models_by_arch_station = {
            arch: {st: load_checkpoint_model(arch, st, seed) for st in station_list}
            for arch in DL_ARCHS
        }

        for cname, (dr, bh) in CONDITIONS.items():
            for target_station in station_list:
                sources = [s for s in station_list if s != target_station]
                _, df_target_val, df_target_test = dfs[target_station]

                ds_by_source = {
                    src: rfb.prepare_foreign_test_dataset(
                        pipelines[src], df_target_val, df_target_test,
                        dropout_rate=dr, blackout_hours=bh, seed=seed)
                    for src in sources
                }
                loaders_by_source = {src: DataLoader(ds, batch_size=64, shuffle=False)
                                      for src, ds in ds_by_source.items()}

                w_idw, dists = idw_weights(target_station, sources, power=2.0)
                w_equal = {s: 1.0 / len(sources) for s in sources}

                for arch in DL_ARCHS:
                    preds_by_source = {}
                    targets_ref = mask_ref = None
                    for src in sources:
                        model = models_by_arch_station[arch][src]
                        preds, targets, mask, _ = rfb.predict_dl(model, loaders_by_source[src], pipelines[src])
                        # Physical floor: a cross-station round-trip through the SOURCE
                        # station's own scaler can extrapolate outside that scaler's
                        # observed [0,1] range when the target station's distribution
                        # differs from the source's, occasionally producing a negative
                        # inverse-transformed PM2.5 value. PM2.5 cannot be negative, so
                        # clip to 0 before combination/evaluation -- a physically
                        # motivated floor, not a result-improving trick (clipping an
                        # already-wrong negative prediction to 0 can only ever reduce,
                        # never inflate, its error against a non-negative true target).
                        preds = np.clip(preds, 0.0, None)
                        preds_by_source[src] = preds
                        if targets_ref is None:
                            targets_ref, mask_ref = targets, mask

                    pred_dwmst = combine_predictions(preds_by_source, w_idw)
                    pred_equal = combine_predictions(preds_by_source, w_equal)

                    m_dwmst = rfb.compute_metrics(pred_dwmst, targets_ref, mask_ref)
                    m_equal = rfb.compute_metrics(pred_equal, targets_ref, mask_ref)
                    full_rows.append(dict(target_station=target_station, arch=arch, seed=seed,
                                           condition=cname, method='DWMST_IDW_p2', **m_dwmst))
                    full_rows.append(dict(target_station=target_station, arch=arch, seed=seed,
                                           condition=cname, method='Equal_Weight_Ensemble', **m_equal))
                    for src in sources:
                        m_src = rfb.compute_metrics(preds_by_source[src], targets_ref, mask_ref)
                        full_rows.append(dict(target_station=target_station, arch=arch, seed=seed,
                                               condition=cname, method=f'SingleSource_{src}', **m_src))

                    sig_cache[(target_station, arch, seed, cname)] = dict(
                        dwmst=pred_dwmst, equal=pred_equal, targets=targets_ref, mask=mask_ref)

                    if cname == 'clean':
                        for power in (1.0, 2.0, 3.0):
                            w_p, _ = idw_weights(target_station, sources, power=power)
                            pred_p = combine_predictions(preds_by_source, w_p)
                            m_p = rfb.compute_metrics(pred_p, targets_ref, mask_ref)
                            power_rows.append(dict(target_station=target_station, arch=arch, seed=seed,
                                                    power=power, **m_p))
        print(f"  seed={seed} done in {time.time() - t_seed:.1f}s")

    df_full = pd.DataFrame(full_rows)
    df_full.to_csv(os.path.join(RESULTS_DIR, '14_distance_weighted_spatial_transfer_full_metrics.csv'), index=False)
    print(f"\nSaved results/14_distance_weighted_spatial_transfer_full_metrics.csv ({len(df_full)} rows)")

    df_summary = (df_full.groupby(['target_station', 'arch', 'condition', 'method'])
                  .agg(mae_mean=('mae', 'mean'), mae_std=('mae', 'std'),
                       rmse_mean=('rmse', 'mean'), rmse_std=('rmse', 'std'),
                       r2_mean=('r2', 'mean'), hazard_f1_mean=('hazard_f1', 'mean'),
                       n_seeds=('seed', 'nunique'))
                  .reset_index())
    df_summary.to_csv(os.path.join(RESULTS_DIR, '15_distance_weighted_spatial_transfer_summary.csv'), index=False)
    print(f"Saved results/15_distance_weighted_spatial_transfer_summary.csv ({len(df_summary)} rows)")

    df_power = pd.DataFrame(power_rows)
    df_power.to_csv(os.path.join(RESULTS_DIR, '16_idw_power_sensitivity_ablation.csv'), index=False)
    print(f"Saved results/16_idw_power_sensitivity_ablation.csv ({len(df_power)} rows)")

    # --- Significance tests -------------------------------------------------
    df_zeroshot_existing = pd.read_csv(os.path.join(RESULTS_DIR, '03_zero_shot_transfer_full_metrics.csv'))
    df_within_existing = pd.read_csv(os.path.join(RESULTS_DIR, '01_within_station_full_metrics.csv'))
    from src.evaluation.significance import paired_significance

    sig_rows = []
    for target_station in station_list:
        for arch in DL_ARCHS:
            for cname in CONDITIONS:
                preds_a = np.concatenate([sig_cache[(target_station, arch, s, cname)]['dwmst'] for s in SEEDS], axis=0)
                preds_equal = np.concatenate([sig_cache[(target_station, arch, s, cname)]['equal'] for s in SEEDS], axis=0)
                targ = np.concatenate([sig_cache[(target_station, arch, s, cname)]['targets'] for s in SEEDS], axis=0)
                mask = np.concatenate([sig_cache[(target_station, arch, s, cname)]['mask'] for s in SEEDS], axis=0)

                stat_vs_equal = paired_significance(targ, mask, preds_a, preds_equal)
                sig_rows.append(dict(target_station=target_station, arch=arch, condition=cname,
                                      comparison='DWMST_vs_EqualWeight', **stat_vs_equal))

                rmse_dwmst_mean = float(np.sqrt(np.mean((targ[mask] - preds_a[mask]) ** 2)))
                mae_dwmst_mean = float(np.mean(np.abs(targ[mask] - preds_a[mask])))

                for floor_name in ['Persistence', 'Seasonal_Naive']:
                    sub = df_zeroshot_existing[(df_zeroshot_existing.target_station == target_station) &
                                                (df_zeroshot_existing.model == floor_name) &
                                                (df_zeroshot_existing.condition == cname)]
                    if len(sub) == 0:
                        sub = df_within_existing[(df_within_existing.station == target_station) &
                                                  (df_within_existing.model == floor_name) &
                                                  (df_within_existing.condition == cname)]
                    if len(sub) == 0:
                        continue
                    rmse_floor_mean = float(sub['rmse'].mean())
                    mae_floor_mean = float(sub['mae'].mean())
                    sig_rows.append(dict(
                        target_station=target_station, arch=arch, condition=cname,
                        comparison=f'DWMST_vs_{floor_name}',
                        rmse_dwmst=rmse_dwmst_mean, rmse_floor=rmse_floor_mean,
                        mae_dwmst=mae_dwmst_mean, mae_floor=mae_floor_mean,
                        rmse_improvement_pct=(rmse_floor_mean - rmse_dwmst_mean) / rmse_floor_mean * 100.0))

    df_sig = pd.DataFrame(sig_rows)
    df_sig.to_csv(os.path.join(RESULTS_DIR, '17_dwmst_significance_tests.csv'), index=False)
    print(f"Saved results/17_dwmst_significance_tests.csv ({len(df_sig)} rows)")

    total_dt = time.time() - t_start
    print(f"\n=== run_spatial_transfer_extension.py complete in {total_dt / 60.0:.1f} minutes ===")


if __name__ == '__main__':
    main()
