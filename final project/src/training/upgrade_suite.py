"""
Classical statistical baselines (Seasonal-Naive, Ridge Regression) and the
contiguous-blackout outage generator. Ported unchanged from the predecessor
project's upgrade_suite.py.
"""
import numpy as np
import torch
from sklearn.linear_model import Ridge

POLLUTANT_COLS = [
    'PM10', 'NO', 'NO2', 'WS', 'CO', 'Benzene',
    'NOx', 'Ozone', 'SO2', 'NH3', 'Toluene', 'PM2.5'
]
TARGET_COL = 'PM2.5'
TARGET_IDX = POLLUTANT_COLS.index(TARGET_COL)


class SeasonalNaiveBaseline:
    """
    Forecasts each horizon step using the observation from 24 hours prior
    (3 steps backward in the 8-hour diurnal cycle). Falls back to the latest
    valid target observation if that step is missing.
    """
    def __init__(self, target_idx=11, n_out=10, season_length=3):
        self.target_idx = target_idx
        self.n_out = n_out
        self.season_length = season_length

    def predict(self, x, mask=None):
        B, T, D = x.shape
        preds = torch.zeros(B, self.n_out, device=x.device)
        for b in range(B):
            for h in range(self.n_out):
                match_step = T - self.season_length + (h % self.season_length)
                if 0 <= match_step < T:
                    if mask is not None and mask[b, match_step, self.target_idx] == 1.0:
                        preds[b, h] = x[b, match_step, self.target_idx]
                    else:
                        if mask is not None:
                            valid_idx = torch.where(mask[b, :, self.target_idx] == 1.0)[0]
                            preds[b, h] = x[b, valid_idx[-1], self.target_idx] if len(valid_idx) > 0 else x[b, -1, self.target_idx]
                        else:
                            preds[b, h] = x[b, match_step, self.target_idx]
                else:
                    preds[b, h] = x[b, -1, self.target_idx]
        return preds


class RidgeRegressionBaseline:
    """Multi-output Ridge Regression on the flattened input window."""
    def __init__(self, alpha=1.0, n_out=10):
        self.alpha = alpha
        self.n_out = n_out
        self.model = Ridge(alpha=alpha)

    def fit(self, X_train, Y_train):
        N, T, D = X_train.shape
        self.model.fit(X_train.reshape(N, T * D), Y_train)

    def predict(self, x, mask=None):
        is_torch = isinstance(x, torch.Tensor)
        x_np = x.detach().cpu().numpy() if is_torch else x
        B, T, D = x_np.shape
        preds_np = self.model.predict(x_np.reshape(B, T * D))
        if is_torch:
            return torch.tensor(preds_np, dtype=torch.float32, device=x.device)
        return preds_np


def apply_contiguous_blackout(mask_2d, blackout_hours=24, seed=42):
    """Simulates contiguous multi-day sensor blackouts (24h/48h/72h blocks)."""
    steps_per_blackout = max(1, blackout_hours // 8)
    T_total, D = mask_2d.shape
    mask_out = mask_2d.copy()
    rng = np.random.RandomState(seed)

    for col in range(D):
        num_episodes = rng.randint(2, 5)
        for _ in range(num_episodes):
            start_t = rng.randint(0, max(1, T_total - steps_per_blackout))
            end_t = min(T_total, start_t + steps_per_blackout)
            mask_out[start_t:end_t, col] = 0.0

    return mask_out
