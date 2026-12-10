"""
Correctly-normalized MAE/RMSE and degradation metrics. Ported unchanged from
the predecessor project (this module was never implicated in the 18.55x
unnormalized-RMSE bug -- that bug lived in the original, superseded
`evaluate.py`'s own inline formula, not here).
"""
import numpy as np
import torch


def calculate_mae(y_true, y_pred):
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    return float(np.mean(np.abs(y_true - y_pred)))


def calculate_rmse(y_true, y_pred):
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def calculate_horizon_metrics(y_true, y_pred):
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    if y_true.ndim == 1:
        y_true = y_true[:, np.newaxis]
        y_pred = y_pred[:, np.newaxis]

    mae_per_step, rmse_per_step = [], []
    for h in range(y_true.shape[1]):
        mae_per_step.append(float(np.mean(np.abs(y_true[:, h] - y_pred[:, h]))))
        rmse_per_step.append(float(np.sqrt(np.mean((y_true[:, h] - y_pred[:, h]) ** 2))))

    return {
        'mae_overall': calculate_mae(y_true, y_pred),
        'rmse_overall': calculate_rmse(y_true, y_pred),
        'mae_per_step': mae_per_step,
        'rmse_per_step': rmse_per_step
    }


def calculate_relative_degradation(clean_metric, degraded_metric):
    """Percentage increase in error relative to the clean (0% added outage) condition."""
    return float(((degraded_metric - clean_metric) / (clean_metric + 1e-8)) * 100.0)
