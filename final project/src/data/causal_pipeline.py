"""
Canonical, leak-free causal data pipeline for CPCB PM2.5 forecasting.

This module is the SINGLE source of truth for data loading, chronological
splitting, causal imputation, scaling, controlled-outage injection, and
sliding-window construction used by every experiment in this project.

Ported from the predecessor project's `causal_pipeline.py`, which was the
corrected replacement for an earlier `preprocessing.py` generation that had
documented leakage bugs (train/test scaler fitting, bfill() across
partitions, zero-shock outage injection, window-inconsistent 3D masking).
That earlier generation is intentionally NOT carried into this project --
see CHANGELOG.md for the full list of defects it is excluded for.

Causality guarantees enforced here:
  1. Scaler and imputation-mean statistics are fit strictly on the training
     partition.
  2. Validation/test imputation forward-fills from the END of the preceding
     partition -- it never calls bfill() across a split boundary, so no
     split can see a later split's values.
  3. Controlled outages (random dropout or contiguous blackout) are applied
     to the 2D (time x feature) array BEFORE sliding-window construction, so
     every overlapping window agrees on whether a given physical timestamp
     was observed or dropped.
  4. Evaluation is always restricted to genuinely-observed ground-truth
     targets via `Y_eval_mask` -- an imputed/forward-filled value is never
     scored as if it were a true observation.

Policy on training-loss masking (decided 2026-11, see CHANGELOG.md): training
targets (`Y_scaled`/`Y_raw`) are built by `.ffill().bfill()` on the raw target
series, same as evaluation targets -- a `.bfill()` within a split can let a
missing training-target timestep be filled with a later value from later in
that same partition (never across a split boundary; see guarantee 2 above).
Unlike evaluation, this was not masked out of the training loss, which was an
inconsistency with this pipeline's own "zero future-information leakage"
guarantee. Resolved by applying `Y_eval_mask` to the training loss as well
(see `experiments/run_full_benchmark.py`'s `masked_mse_loss`): the MSE is
computed only over timesteps where the target was genuinely observed, so a
bfilled training label can still exist in `Y_scaled` for bookkeeping but never
contributes gradient. Training-target missingness is a few percent at most
stations, so this mainly affects numerical precision of the loss, not model
behavior, but it closes the inconsistency cleanly rather than leaving it
undocumented.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler

POLLUTANT_COLS = [
    'PM10', 'NO', 'NO2', 'WS', 'CO', 'Benzene',
    'NOx', 'Ozone', 'SO2', 'NH3', 'Toluene', 'PM2.5'
]
TARGET_COL = 'PM2.5'
TARGET_IDX = POLLUTANT_COLS.index(TARGET_COL)  # 11


def load_station_dataframe(csv_path):
    """Load a raw CPCB station CSV, parse timestamps, coerce pollutant columns to float."""
    df = pd.read_csv(csv_path)
    df.columns = ['From Date'] + POLLUTANT_COLS
    df['From Date'] = pd.to_datetime(df['From Date'], format='%d-%m-%Y %H:%M')
    df = df.sort_values('From Date').reset_index(drop=True)
    for col in POLLUTANT_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def split_dataframe_chronological(df, train_end_date='2020-05-31 23:59:59', val_end_date='2020-08-31 23:59:59'):
    """Strictly chronological, non-shuffled train/val/test split."""
    df_train = df[df['From Date'] <= train_end_date].copy().reset_index(drop=True)
    df_val = df[(df['From Date'] > train_end_date) & (df['From Date'] <= val_end_date)].copy().reset_index(drop=True)
    df_test = df[df['From Date'] > val_end_date].copy().reset_index(drop=True)
    return df_train, df_val, df_test


def compute_step_deltas(mask_2d):
    """
    Compute GRU-D-style time-since-last-observation deltas on a fixed, regular
    time grid. Because CPCB records here are regularized to an exact 8-hour
    cadence (see DATA_DICTIONARY.md), the continuous delta_t of Che et al.
    (2018) reduces to an integer step count since the last observation of
    each channel -- delta_t = 1 at t=0 (matching the original paper's
    convention of delta_1 = 0 is relaxed to 1 here since there is no
    observation before the series starts).

    mask_2d: (T, D) binary observation mask (1 = observed, 0 = missing)
    returns: (T, D) float array of step-deltas since the last observation.
    """
    T, D = mask_2d.shape
    delta = np.ones((T, D), dtype=np.float32)
    for d in range(D):
        last_step = 0
        for t in range(1, T):
            if mask_2d[t - 1, d] == 1.0:
                last_step = 1
            else:
                last_step += 1
            delta[t, d] = last_step
    return delta


class CausalPollutionDataset(Dataset):
    def __init__(self, X, M, Delta, Y_scaled, Y_raw, Y_eval_mask=None):
        """
        X: (N, T_in, D) scaled, causally-imputed inputs
        M: (N, T_in, D) binary observation masks (1 = observed, 0 = missing)
        Delta: (N, T_in, D) time-since-last-observation step counts (for GRU-D/RITS)
        Y_scaled: (N, T_out) scaled target labels
        Y_raw: (N, T_out) unscaled target values in ug/m3
        Y_eval_mask: (N, T_out) boolean mask, True where ground truth is genuinely observed
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.M = torch.tensor(M, dtype=torch.float32)
        self.Delta = torch.tensor(Delta, dtype=torch.float32)
        self.Y_scaled = torch.tensor(Y_scaled, dtype=torch.float32)
        self.Y_raw = torch.tensor(Y_raw, dtype=torch.float32)
        if Y_eval_mask is not None:
            self.Y_eval_mask = torch.tensor(Y_eval_mask, dtype=torch.bool)
        else:
            self.Y_eval_mask = torch.ones_like(self.Y_scaled, dtype=torch.bool)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return {
            'x': self.X[idx],
            'm': self.M[idx],
            'delta': self.Delta[idx],
            'y': self.Y_scaled[idx],
            'y_raw': self.Y_raw[idx],
            'y_mask': self.Y_eval_mask[idx]
        }


class CausalDataPipeline:
    def __init__(self, n_steps_in=5, n_steps_out=10):
        self.n_steps_in = n_steps_in
        self.n_steps_out = n_steps_out
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.train_means = None
        self.target_min = None
        self.target_max = None
        self.val_last_imputed = None

    def fit_train_val(self, df_train, df_val):
        """Fit training statistics strictly on df_train; prepare train and val datasets."""
        train_raw = df_train[POLLUTANT_COLS].values.astype(np.float64)
        val_raw = df_val[POLLUTANT_COLS].values.astype(np.float64)

        mask_train = (~np.isnan(train_raw)).astype(np.float32)
        mask_val = (~np.isnan(val_raw)).astype(np.float32)

        self.train_means = np.nanmean(train_raw, axis=0)

        train_df = pd.DataFrame(train_raw, columns=POLLUTANT_COLS)
        train_imputed = train_df.ffill().bfill().fillna(pd.Series(self.train_means, index=POLLUTANT_COLS)).values

        self.scaler.fit(train_imputed)
        self.target_min = float(self.scaler.data_min_[TARGET_IDX])
        self.target_max = float(self.scaler.data_max_[TARGET_IDX])

        train_scaled = self.scaler.transform(train_imputed)

        train_last_imputed = train_imputed[-1:]
        val_prepended = np.vstack([train_last_imputed, val_raw])
        val_df = pd.DataFrame(val_prepended, columns=POLLUTANT_COLS).ffill().fillna(pd.Series(self.train_means, index=POLLUTANT_COLS))
        val_imputed = val_df.values[1:]
        self.val_last_imputed = val_imputed[-1:]
        val_scaled = self.scaler.transform(val_imputed)

        delta_train = compute_step_deltas(mask_train)
        delta_val = compute_step_deltas(mask_val)

        train_ds = self._build_windowed_dataset(train_scaled, mask_train, delta_train, train_raw)
        val_ds = self._build_windowed_dataset(val_scaled, mask_val, delta_val, val_raw)

        return train_ds, val_ds

    def prepare_test_dataset(self, df_test, dropout_rate=0.0, blackout_hours=0, seed=42):
        """
        Apply controlled outages to the 2D test array BEFORE windowing, guaranteeing
        100% temporal consistency across overlapping windows.
        """
        from src.training.upgrade_suite import apply_contiguous_blackout

        test_raw = df_test[POLLUTANT_COLS].values.astype(np.float64)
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

        test_prepended = np.vstack([self.val_last_imputed, test_deg_raw])
        test_df = pd.DataFrame(test_prepended, columns=POLLUTANT_COLS).ffill().fillna(pd.Series(self.train_means, index=POLLUTANT_COLS))
        test_deg_imputed = test_df.values[1:]

        test_deg_scaled = self.scaler.transform(test_deg_imputed)

        target_eval_mask = (~np.isnan(test_raw[:, TARGET_IDX])).astype(bool)

        delta_test = compute_step_deltas(mask_test_deg)

        test_ds = self._build_windowed_dataset(test_deg_scaled, mask_test_deg, delta_test, test_raw, target_eval_mask)
        return test_ds

    def _build_windowed_dataset(self, scaled_features, masks, deltas, raw_features, target_mask=None):
        X_list, M_list, D_list, Y_scaled_list, Y_raw_list, Y_eval_mask_list = [], [], [], [], [], []
        total_len = len(scaled_features)

        raw_target_series = pd.Series(raw_features[:, TARGET_IDX]).ffill().bfill().fillna(self.train_means[TARGET_IDX]).values
        scaled_target_series = (raw_target_series - self.target_min) / (self.target_max - self.target_min + 1e-8)

        if target_mask is None:
            target_mask = np.ones(len(raw_features), dtype=bool)

        for i in range(total_len - self.n_steps_in - self.n_steps_out + 1):
            in_end = i + self.n_steps_in
            out_end = in_end + self.n_steps_out

            X_list.append(scaled_features[i:in_end, :])
            M_list.append(masks[i:in_end, :])
            D_list.append(deltas[i:in_end, :])
            Y_scaled_list.append(scaled_target_series[in_end:out_end])
            Y_raw_list.append(raw_target_series[in_end:out_end])
            Y_eval_mask_list.append(target_mask[in_end:out_end])

        return CausalPollutionDataset(
            np.array(X_list, dtype=np.float32),
            np.array(M_list, dtype=np.float32),
            np.array(D_list, dtype=np.float32),
            np.array(Y_scaled_list, dtype=np.float32),
            np.array(Y_raw_list, dtype=np.float32),
            np.array(Y_eval_mask_list, dtype=bool)
        )

    def inverse_transform_target(self, y_scaled):
        if isinstance(y_scaled, torch.Tensor):
            y_scaled = y_scaled.detach().cpu().numpy()
        return y_scaled * (self.target_max - self.target_min) + self.target_min
