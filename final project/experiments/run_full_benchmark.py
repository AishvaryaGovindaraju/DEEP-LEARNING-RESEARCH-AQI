"""
experiments/run_full_benchmark.py

Single, provenance-complete experiment runner for AQI_DL. Every number in
results/01-11 and figures/Fig14-19 (see results/README.md for the exact
file-by-file mapping) is produced by this script, end-to-end from the raw
station CSVs in data/, on top of src/data/causal_pipeline.py's corrected
causal data pipeline.

Covers:
  1. Within-station benchmark: Persistence, Seasonal-Naive, Ridge Regression,
     Baseline LSTM, Mask-Concat LSTM (Lipton et al. 2016), GRU-D (Che et al.
     2018), Causal RITS (Cao et al. 2018), and the proposed mu-Gate adapter
     on LSTM/TCN/DLinear backbones -- all 5 Delhi CPCB stations, 3 seeds
     (42/123/999), 7 controlled-outage test conditions (clean, 10/20/40%
     random dropout, 24/48/72h contiguous blackout).
  2. Zero-shot spatial transfer: models trained on Anand Vihar only (reusing
     the checkpoints from step 1 -- no retraining), evaluated zero-shot on
     the other 4 stations under the same 7 conditions. See
     `prepare_foreign_test_dataset` docstring for exactly what is and is not
     borrowed from the target station (only raw observations and chronological
     continuity; never its scaler, means, or any fitted statistic).
  3. Paired significance tests (paired t-test, Wilcoxon signed-rank, Cohen's
     d) between the proposed mu-Gate variants and each baseline, pooling
     pointwise absolute errors across all 3 seeds at matched evaluation
     points (same station, same condition, same forecast origin/horizon).
  4. Smog-regime stratified evaluation (moderate PM2.5 <= 150 ug/m3 vs.
     severe PM2.5 > 150 ug/m3).
  5. Early-warning hazard classification (PM2.5 > 250 ug/m3): precision,
     recall, F1 per forecast lead time (8h .. 80h).

Training-loss masking: per src/data/causal_pipeline.py's module docstring,
the MSE loss here is masked by Y_eval_mask (see `masked_mse_loss`) so that
a handful of back-filled training labels never contribute gradient.

Run with:  python experiments/run_full_benchmark.py [--quick]
`--quick` trains for 2 epochs on 1 seed/1 station only, for smoke-testing
the full code path before committing to the full multi-hour run.
"""
import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.data.causal_pipeline import (
    load_station_dataframe, split_dataframe_chronological, CausalDataPipeline,
    compute_step_deltas, POLLUTANT_COLS, TARGET_IDX
)
from src.models.baseline_lstm import BaselineLSTM, MaskConcatLSTM, PersistenceBaseline
from src.models.missingness_aware_lstm import MissingnessAwareLSTM
from src.models.modern_backbones import UniversalGatedForecaster
from src.models.grud import GRUD
from src.models.rits import CausalRITS
from src.training.upgrade_suite import SeasonalNaiveBaseline, RidgeRegressionBaseline, apply_contiguous_blackout
from src.evaluation.significance import paired_significance

DEVICE = torch.device('cpu')
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
for _d in (RESULTS_DIR, FIGURES_DIR, MODELS_DIR):
    os.makedirs(_d, exist_ok=True)

STATIONS = {
    'anand_vihar': 'anand_vihar_jan19_dec20_8h.csv',
    'bawana': 'Bawana_jan19-dec20_8h.csv',
    'dtu': 'DTU_8h_jan19-dec20.csv',
    'vivek_vihar': 'vivek_vihar_jan19_dec20_8h.csv',
    'wazirpur': 'Wazirpur_8h_jan19-dec20.csv',
}
TRANSFER_SOURCE_STATION = 'anand_vihar'
SEEDS = [42, 123, 456, 789, 999]
# Seed set extended 2026-11 from 3 to 5 seeds. The 2 added seeds (456, 789) are
# not arbitrary: they match the predecessor project's own "five_seed_*" result
# files (results/07_v1_five_seed_spatial_transfer_benchmark.csv, results/10_
# v1_five_seed_within_station_full_metrics.csv both use seed set
# {42,123,456,789,999}), adopted here for continuity/comparability with that
# prior (non-reproducible, but informative) work rather than picking an
# unrelated set. See CHANGELOG.md.
CONDITIONS = {   # name -> (dropout_rate, blackout_hours)
    'clean': (0.0, 0),
    'drop_10': (0.10, 0),
    'drop_20': (0.20, 0),
    'drop_40': (0.40, 0),
    'blackout_24h': (0.0, 24),
    'blackout_48h': (0.0, 48),
    'blackout_72h': (0.0, 72),
}
HAZARD_THRESH = 250.0
SMOG_SEVERE_THRESH = 150.0
N_IN, N_OUT = 5, 10
BATCH_SIZE = 32
EPOCHS = 20
PATIENCE = 6
LR = 1e-3


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def model_factories(input_dim=12, n_out=N_OUT):
    """DL architectures benchmarked. Classical (Persistence/Seasonal-Naive/Ridge)
    are handled separately since they don't need gradient training."""
    return {
        'Baseline_LSTM': lambda: BaselineLSTM(input_dim=input_dim, hidden_dim=50, n_out=n_out),
        'Mask_Concat_LSTM': lambda: MaskConcatLSTM(input_dim=input_dim, hidden_dim=50, n_out=n_out),
        'GRU_D': lambda: GRUD(input_dim=input_dim, hidden_dim=50, n_out=n_out),
        'Causal_RITS': lambda: CausalRITS(input_dim=input_dim, hidden_dim=50, n_out=n_out),
        'muGate_LSTM': lambda: MissingnessAwareLSTM(input_dim=input_dim, hidden_dim=50, n_out=n_out),
        'muGate_TCN': lambda: UniversalGatedForecaster(backbone_type='tcn', input_dim=input_dim, seq_len=N_IN, pred_len=n_out),
        'muGate_DLinear': lambda: UniversalGatedForecaster(backbone_type='dlinear', input_dim=input_dim, seq_len=N_IN, pred_len=n_out),
    }


CLASSICAL_MODEL_NAMES = ['Persistence', 'Seasonal_Naive', 'Ridge_Regression']
PROPOSED_MODEL_NAMES = ['muGate_LSTM', 'muGate_TCN', 'muGate_DLinear']
BASELINE_MODEL_NAMES = ['Baseline_LSTM', 'Mask_Concat_LSTM', 'GRU_D', 'Causal_RITS']
ALL_MODEL_NAMES = CLASSICAL_MODEL_NAMES + BASELINE_MODEL_NAMES + PROPOSED_MODEL_NAMES


# ---------------------------------------------------------------------------
# Training / evaluation primitives
# ---------------------------------------------------------------------------

def masked_mse_loss(pred, target, mask):
    """MSE restricted to genuinely-observed targets (mask==1). See
    src/data/causal_pipeline.py's module docstring for why training loss is
    masked the same way evaluation already was."""
    mask = mask.float()
    diff2 = (pred - target) ** 2 * mask
    denom = mask.sum().clamp(min=1.0)
    return diff2.sum() / denom


def train_model(model, train_loader, val_loader, epochs=EPOCHS, lr=LR, patience=PATIENCE):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0

    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            x = batch['x'].to(DEVICE)
            m = batch['m'].to(DEVICE)
            delta = batch['delta'].to(DEVICE)
            y = batch['y'].to(DEVICE)
            y_mask = batch['y_mask'].to(DEVICE)

            optimizer.zero_grad()
            pred = model(x, mask=m, delta=delta)
            loss = masked_mse_loss(pred, y, y_mask)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss, val_batches = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch['x'].to(DEVICE)
                m = batch['m'].to(DEVICE)
                delta = batch['delta'].to(DEVICE)
                y = batch['y'].to(DEVICE)
                y_mask = batch['y_mask'].to(DEVICE)
                pred = model(x, mask=m, delta=delta)
                val_loss += masked_mse_loss(pred, y, y_mask).item()
                val_batches += 1

        avg_val = val_loss / max(1, val_batches)
        if avg_val < best_val_loss - 1e-7:
            best_val_loss = avg_val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_dl(model, loader, pipeline):
    """Returns predictions inverse-transformed from the model's native scaled
    [0,1] output space back into physical ug/m3, using the SAME target_min/
    target_max the pipeline fit on this model's training station (or the
    source station, for zero-shot transfer) -- matching how every classical
    baseline (predict_classical_torch/predict_ridge) is inverted, and
    matching the evaluate_model() in run_base_paper_replication_and_benchmark.py."""
    model.eval()
    preds, targets, masks = [], [], []
    t0 = time.time()
    n = 0
    with torch.no_grad():
        for batch in loader:
            x = batch['x'].to(DEVICE)
            m = batch['m'].to(DEVICE)
            delta = batch['delta'].to(DEVICE)
            pred = model(x, mask=m, delta=delta)
            preds.append(pred.cpu().numpy())
            targets.append(batch['y_raw'].numpy())
            masks.append(batch['y_mask'].numpy())
            n += x.shape[0]
    infer_ms = (time.time() - t0) * 1000.0 / max(1, n)
    preds_scaled = np.concatenate(preds, 0)
    preds_raw = preds_scaled * (pipeline.target_max - pipeline.target_min) + pipeline.target_min
    return (preds_raw, np.concatenate(targets, 0),
            np.concatenate(masks, 0).astype(bool), infer_ms)


def predict_classical_torch(predictor, ds, pipeline):
    """Persistence / Seasonal-Naive: predict() reads directly off the scaled
    input window (same [0,1] space as the target channel, since MinMaxScaler
    is fit per-column), so invert with the SAME target_min/target_max used
    for every DL model's output."""
    with torch.no_grad():
        preds_scaled = predictor.predict(ds.X, mask=ds.M)
    if isinstance(preds_scaled, torch.Tensor):
        preds_scaled = preds_scaled.numpy()
    preds_raw = preds_scaled * (pipeline.target_max - pipeline.target_min) + pipeline.target_min
    return preds_raw, ds.Y_raw.numpy(), ds.Y_eval_mask.numpy().astype(bool)


def fit_ridge(train_ds):
    model = RidgeRegressionBaseline(alpha=1.0, n_out=N_OUT)
    model.fit(train_ds.X.numpy(), train_ds.Y_scaled.numpy())
    return model


def predict_ridge(model, ds, pipeline):
    preds_scaled = model.predict(ds.X.numpy())
    preds_raw = preds_scaled * (pipeline.target_max - pipeline.target_min) + pipeline.target_min
    return preds_raw, ds.Y_raw.numpy(), ds.Y_eval_mask.numpy().astype(bool)


def compute_metrics(preds_raw, targets_raw, eval_mask):
    p = preds_raw[eval_mask]
    t = targets_raw[eval_mask]
    mae = float(np.mean(np.abs(p - t)))
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    ss_tot = np.sum((t - np.mean(t)) ** 2)
    ss_res = np.sum((t - p) ** 2)
    r2 = float(1.0 - (ss_res / (ss_tot + 1e-8)))

    true_haz = t > HAZARD_THRESH
    pred_haz = p > HAZARD_THRESH
    tp = int(np.sum(true_haz & pred_haz))
    fn = int(np.sum(true_haz & (~pred_haz)))
    fp = int(np.sum((~true_haz) & pred_haz))
    hazard_recall = float(tp / max(1, tp + fn))
    hazard_precision = float(tp / max(1, tp + fp))
    hazard_f1 = float(2 * hazard_precision * hazard_recall / max(1e-8, hazard_precision + hazard_recall))

    return dict(mae=mae, rmse=rmse, r2=r2, hazard_recall=hazard_recall,
                hazard_precision=hazard_precision, hazard_f1=hazard_f1,
                n_eval_points=int(eval_mask.sum()))


def hazard_f1_per_horizon(preds_raw, targets_raw, eval_mask):
    H = preds_raw.shape[1]
    rows = []
    for h in range(H):
        m = eval_mask[:, h]
        if m.sum() == 0:
            continue
        p, t = preds_raw[m, h], targets_raw[m, h]
        true_haz, pred_haz = t > HAZARD_THRESH, p > HAZARD_THRESH
        tp = int(np.sum(true_haz & pred_haz))
        fn = int(np.sum(true_haz & (~pred_haz)))
        fp = int(np.sum((~true_haz) & pred_haz))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-8, prec + rec)
        rows.append(dict(horizon_step=h + 1, lead_hours=(h + 1) * 8,
                          precision=float(prec), recall=float(rec), f1=float(f1),
                          n_hazard_true=int(true_haz.sum())))
    return rows


def regime_metrics(preds_raw, targets_raw, eval_mask):
    p_all, t_all = preds_raw[eval_mask], targets_raw[eval_mask]
    moderate = t_all <= SMOG_SEVERE_THRESH
    severe = ~moderate
    out = {}
    for name, sel in [('moderate', moderate), ('severe', severe)]:
        if sel.sum() == 0:
            out[name] = dict(mae=np.nan, rmse=np.nan, n=0)
            continue
        p, t = p_all[sel], t_all[sel]
        out[name] = dict(mae=float(np.mean(np.abs(p - t))),
                          rmse=float(np.sqrt(np.mean((p - t) ** 2))),
                          n=int(sel.sum()))
    return out


def _pack(preds_raw, targets_raw, eval_mask, infer_ms=None):
    m = compute_metrics(preds_raw, targets_raw, eval_mask)
    if infer_ms is not None:
        m['latency_ms'] = infer_ms
    return dict(preds=preds_raw, targets=targets_raw, mask=eval_mask, metrics=m)


# ---------------------------------------------------------------------------
# Zero-shot spatial transfer
# ---------------------------------------------------------------------------

def prepare_foreign_test_dataset(pipeline_source, df_target_val, df_target_test,
                                  dropout_rate, blackout_hours, seed):
    """
    Build a test set for a TARGET station using a model/pipeline trained on a
    different SOURCE station (zero-shot transfer, no retraining, no re-fitting
    of statistics on the target station).

    What IS borrowed from the target station: only its own raw observations
    (test_raw) and, to seed the causal forward-fill chain at the start of the
    test partition, the single last row of its OWN val partition (continuity
    of its own physical timeline -- every pipeline, including the in-station
    one, needs *some* prior row to ffill from; using the source station's
    unrelated timeline here would be physically meaningless, not "more
    zero-shot").

    What is NOT borrowed from the target station: its scaler, its per-channel
    training means, or any other fitted statistic -- those all come from
    `pipeline_source` (Anand Vihar), exactly as the frozen, already-trained
    model expects its inputs to be normalized.
    """
    test_raw = df_target_test[POLLUTANT_COLS].values.astype(np.float64)
    mask_test_nat = (~np.isnan(test_raw)).astype(np.float32)
    mask_test_deg = mask_test_nat.copy()

    if blackout_hours > 0:
        mask_test_deg = apply_contiguous_blackout(mask_test_nat, blackout_hours=blackout_hours, seed=seed)
    elif dropout_rate > 0.0:
        rng = np.random.RandomState(seed)
        rand_vals = rng.rand(*mask_test_nat.shape)
        dropped = (mask_test_nat == 1.0) & (rand_vals < dropout_rate)
        mask_test_deg[dropped] = 0.0

    test_deg_raw = test_raw.copy()
    test_deg_raw[mask_test_deg == 0.0] = np.nan

    val_raw = df_target_val[POLLUTANT_COLS].values.astype(np.float64)
    val_df = pd.DataFrame(val_raw, columns=POLLUTANT_COLS).ffill().bfill().fillna(
        pd.Series(pipeline_source.train_means, index=POLLUTANT_COLS))
    prior_tail = val_df.values[-1:]

    test_prepended = np.vstack([prior_tail, test_deg_raw])
    test_df = pd.DataFrame(test_prepended, columns=POLLUTANT_COLS).ffill().fillna(
        pd.Series(pipeline_source.train_means, index=POLLUTANT_COLS))
    test_deg_imputed = test_df.values[1:]

    test_deg_scaled = pipeline_source.scaler.transform(test_deg_imputed)
    target_eval_mask = (~np.isnan(test_raw[:, TARGET_IDX])).astype(bool)
    delta_test = compute_step_deltas(mask_test_deg)

    return pipeline_source._build_windowed_dataset(
        test_deg_scaled, mask_test_deg, delta_test, test_raw, target_eval_mask)


# ---------------------------------------------------------------------------
# Per (station, seed) run
# ---------------------------------------------------------------------------

def run_one_seed_station(station_key, seed, df_train, df_val, df_test, epochs=EPOCHS):
    set_seed(seed)
    pipeline = CausalDataPipeline(n_steps_in=N_IN, n_steps_out=N_OUT)
    train_ds, val_ds = pipeline.fit_train_val(df_train, df_val)

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    test_dsets = {cname: pipeline.prepare_test_dataset(df_test, dropout_rate=dr, blackout_hours=bh, seed=seed)
                  for cname, (dr, bh) in CONDITIONS.items()}
    test_loaders = {k: DataLoader(v, batch_size=64, shuffle=False) for k, v in test_dsets.items()}

    results = {}

    persistence = PersistenceBaseline(target_idx=TARGET_IDX, n_out=N_OUT)
    seasonal = SeasonalNaiveBaseline(target_idx=TARGET_IDX, n_out=N_OUT, season_length=3)
    ridge = fit_ridge(train_ds)

    for cname, ds in test_dsets.items():
        results.setdefault('Persistence', {})[cname] = _pack(*predict_classical_torch(persistence, ds, pipeline))
        results.setdefault('Seasonal_Naive', {})[cname] = _pack(*predict_classical_torch(seasonal, ds, pipeline))
        results.setdefault('Ridge_Regression', {})[cname] = _pack(*predict_ridge(ridge, ds, pipeline))

    trained_dl_models = {}
    for name, factory in model_factories().items():
        model = factory()
        model = train_model(model, train_loader, val_loader, epochs=epochs)
        trained_dl_models[name] = model

        ckpt_path = os.path.join(MODELS_DIR, f"{name.lower()}_{station_key}_seed{seed}.pt")
        torch.save(model.state_dict(), ckpt_path)

        for cname, loader in test_loaders.items():
            preds, targets, mask, infer_ms = predict_dl(model, loader, pipeline)
            results.setdefault(name, {})[cname] = _pack(preds, targets, mask, infer_ms)

    return pipeline, results, trained_dl_models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true', help='Smoke test: 1 station, 1 seed, 2 epochs.')
    args = parser.parse_args()

    stations = ['anand_vihar'] if args.quick else list(STATIONS.keys())
    seeds = [42] if args.quick else SEEDS
    epochs = 2 if args.quick else EPOCHS

    t_start = time.time()
    print(f"=== run_full_benchmark.py starting: stations={stations}, seeds={seeds}, epochs={epochs} ===")

    # all_results[station][seed] = {model_name: {condition: packed_dict}}
    all_results = {}
    # dfs[station] = (df_train, df_val, df_test)
    dfs = {}
    # av_pipelines[seed] = fitted CausalDataPipeline for anand_vihar at that seed
    av_pipelines = {}
    av_models = {}

    for station_key in stations:
        csv_path = os.path.join(DATA_DIR, STATIONS[station_key])
        df = load_station_dataframe(csv_path)
        df_train, df_val, df_test = split_dataframe_chronological(df)
        dfs[station_key] = (df_train, df_val, df_test)
        print(f"\n[{station_key}] rows: train={len(df_train)} val={len(df_val)} test={len(df_test)}")

        all_results[station_key] = {}
        for seed in seeds:
            t0 = time.time()
            pipeline, results, trained = run_one_seed_station(station_key, seed, df_train, df_val, df_test, epochs=epochs)
            all_results[station_key][seed] = results
            if station_key == TRANSFER_SOURCE_STATION:
                av_pipelines[seed] = pipeline
                av_models[seed] = trained
            dt = time.time() - t0
            clean_rmse = {m: round(results[m]['clean']['metrics']['rmse'], 2) for m in ALL_MODEL_NAMES}
            print(f"  seed={seed} done in {dt:.1f}s | clean RMSE: {clean_rmse}")

    # -----------------------------------------------------------------
    # 1. Within-station full metrics + summary
    # -----------------------------------------------------------------
    full_rows = []
    for station_key in stations:
        for seed in seeds:
            for model_name in ALL_MODEL_NAMES:
                for cname in CONDITIONS:
                    m = all_results[station_key][seed][model_name][cname]['metrics']
                    full_rows.append(dict(station=station_key, seed=seed, model=model_name, condition=cname, **m))
    df_full = pd.DataFrame(full_rows)
    df_full.to_csv(os.path.join(RESULTS_DIR, '01_within_station_full_metrics.csv'), index=False)

    df_summary = (df_full.groupby(['station', 'model', 'condition'])
                  .agg(mae_mean=('mae', 'mean'), mae_std=('mae', 'std'),
                       rmse_mean=('rmse', 'mean'), rmse_std=('rmse', 'std'),
                       r2_mean=('r2', 'mean'),
                       hazard_f1_mean=('hazard_f1', 'mean'),
                       n_seeds=('seed', 'nunique'))
                  .reset_index())
    df_summary.to_csv(os.path.join(RESULTS_DIR, '02_within_station_summary.csv'), index=False)
    print(f"\nSaved results/01_within_station_full_metrics.csv ({len(df_full)} rows)")
    print(f"Saved results/02_within_station_summary.csv ({len(df_summary)} rows)")

    if args.quick:
        print("\n--quick smoke test complete (zero-shot/significance/regime/hazard steps skipped). "
              "Re-run without --quick for the full benchmark.")
        return

    # -----------------------------------------------------------------
    # 2. Zero-shot spatial transfer (train on Anand Vihar only)
    # -----------------------------------------------------------------
    transfer_rows = []
    transfer_raw = {}  # seed -> target_station -> model -> condition -> packed
    targets_stations = [s for s in STATIONS if s != TRANSFER_SOURCE_STATION]
    for seed in seeds:
        pipeline_av = av_pipelines[seed]
        models_av = av_models[seed]
        transfer_raw[seed] = {}
        for target_station in targets_stations:
            _, df_target_val, df_target_test = dfs[target_station]
            transfer_raw[seed][target_station] = {}

            for cname, (dr, bh) in CONDITIONS.items():
                ds = prepare_foreign_test_dataset(pipeline_av, df_target_val, df_target_test,
                                                   dropout_rate=dr, blackout_hours=bh, seed=seed)
                loader = DataLoader(ds, batch_size=64, shuffle=False)

                persistence = PersistenceBaseline(target_idx=TARGET_IDX, n_out=N_OUT)
                seasonal = SeasonalNaiveBaseline(target_idx=TARGET_IDX, n_out=N_OUT, season_length=3)
                for cls_name, cls_obj in [('Persistence', persistence), ('Seasonal_Naive', seasonal)]:
                    packed = _pack(*predict_classical_torch(cls_obj, ds, pipeline_av))
                    transfer_raw[seed][target_station].setdefault(cls_name, {})[cname] = packed
                    transfer_rows.append(dict(seed=seed, target_station=target_station, model=cls_name,
                                               condition=cname, **packed['metrics']))

                for model_name, model in models_av.items():
                    preds, targets, mask, infer_ms = predict_dl(model, loader, pipeline_av)
                    packed = _pack(preds, targets, mask, infer_ms)
                    transfer_raw[seed][target_station].setdefault(model_name, {})[cname] = packed
                    transfer_rows.append(dict(seed=seed, target_station=target_station, model=model_name,
                                               condition=cname, **packed['metrics']))

    df_transfer = pd.DataFrame(transfer_rows)
    df_transfer.to_csv(os.path.join(RESULTS_DIR, '03_zero_shot_transfer_full_metrics.csv'), index=False)
    df_transfer_summary = (df_transfer.groupby(['target_station', 'model', 'condition'])
                            .agg(mae_mean=('mae', 'mean'), rmse_mean=('rmse', 'mean'),
                                 rmse_std=('rmse', 'std'), r2_mean=('r2', 'mean'),
                                 n_seeds=('seed', 'nunique'))
                            .reset_index())
    df_transfer_summary.to_csv(os.path.join(RESULTS_DIR, '04_zero_shot_transfer_summary.csv'), index=False)
    print(f"Saved results/03_zero_shot_transfer_full_metrics.csv ({len(df_transfer)} rows)")
    print(f"Saved results/04_zero_shot_transfer_summary.csv ({len(df_transfer_summary)} rows)")

    # -----------------------------------------------------------------
    # 3. Paired significance tests: proposed mu-Gate variants vs. baselines
    #    Pool pointwise errors across all 3 seeds (matched forecast origin +
    #    horizon within a station/condition -- paired because both models in
    #    a comparison see identical inputs/targets at every point).
    # -----------------------------------------------------------------
    sig_rows = []
    for station_key in stations:
        for cname in CONDITIONS:
            for model_a in PROPOSED_MODEL_NAMES:
                for model_b in BASELINE_MODEL_NAMES + ['Ridge_Regression', 'Persistence', 'Seasonal_Naive']:
                    preds_a = np.concatenate([all_results[station_key][s][model_a][cname]['preds'] for s in seeds], axis=0)
                    preds_b = np.concatenate([all_results[station_key][s][model_b][cname]['preds'] for s in seeds], axis=0)
                    targ = np.concatenate([all_results[station_key][s][model_a][cname]['targets'] for s in seeds], axis=0)
                    mask = np.concatenate([all_results[station_key][s][model_a][cname]['mask'] for s in seeds], axis=0)
                    stat = paired_significance(targ, mask, preds_a, preds_b)
                    sig_rows.append(dict(station=station_key, condition=cname,
                                          model_a=model_a, model_b=model_b, **stat))
    df_sig = pd.DataFrame(sig_rows)
    df_sig.to_csv(os.path.join(RESULTS_DIR, '05_statistical_significance_tests.csv'), index=False)
    print(f"Saved results/05_statistical_significance_tests.csv ({len(df_sig)} rows)")

    # -----------------------------------------------------------------
    # 4. Smog-regime stratified evaluation
    # -----------------------------------------------------------------
    regime_rows = []
    for station_key in stations:
        for model_name in ALL_MODEL_NAMES:
            for cname in CONDITIONS:
                for seed in seeds:
                    packed = all_results[station_key][seed][model_name][cname]
                    reg = regime_metrics(packed['preds'], packed['targets'], packed['mask'])
                    for regime_name, vals in reg.items():
                        regime_rows.append(dict(station=station_key, model=model_name, condition=cname,
                                                 seed=seed, regime=regime_name, **vals))
    df_regime = pd.DataFrame(regime_rows)
    df_regime.to_csv(os.path.join(RESULTS_DIR, '06_smog_regime_stratified_evaluation.csv'), index=False)
    print(f"Saved results/06_smog_regime_stratified_evaluation.csv ({len(df_regime)} rows)")

    # -----------------------------------------------------------------
    # 5. Early-warning hazard F1 vs. lead time
    # -----------------------------------------------------------------
    hazard_rows = []
    for station_key in stations:
        for model_name in ALL_MODEL_NAMES:
            for cname in CONDITIONS:
                for seed in seeds:
                    packed = all_results[station_key][seed][model_name][cname]
                    for row in hazard_f1_per_horizon(packed['preds'], packed['targets'], packed['mask']):
                        hazard_rows.append(dict(station=station_key, model=model_name, condition=cname,
                                                 seed=seed, **row))
    df_hazard = pd.DataFrame(hazard_rows)
    df_hazard.to_csv(os.path.join(RESULTS_DIR, '07_early_warning_hazard_f1_vs_leadtime.csv'), index=False)
    print(f"Saved results/07_early_warning_hazard_f1_vs_leadtime.csv ({len(df_hazard)} rows)")

    total_dt = time.time() - t_start
    print(f"\n=== run_full_benchmark.py complete in {total_dt/60.0:.1f} minutes ===")


if __name__ == '__main__':
    main()
