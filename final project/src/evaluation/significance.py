"""
Paired statistical significance testing across seeds: paired t-test, Wilcoxon
signed-rank test, and Cohen's d on pointwise absolute errors. Extracted and
generalized from the predecessor project's run_upgrade_experiments.py inline
logic into a standalone, reusable helper.
"""
import numpy as np
from scipy import stats


def paired_significance(y_true, y_mask, y_pred_a, y_pred_b, max_wilcoxon_n=2000, seed=42):
    """
    y_true, y_pred_a, y_pred_b: (N, H) raw arrays for one (station, condition, seed) run
    y_mask: (N, H) boolean, True where the ground truth is genuinely observed

    Returns a dict of paired-sample statistics comparing model A against model B
    on identical evaluation points.
    """
    valid_t = y_true[y_mask]
    valid_a = y_pred_a[y_mask]
    valid_b = y_pred_b[y_mask]

    err_a = np.abs(valid_t - valid_a)
    err_b = np.abs(valid_t - valid_b)

    mae_a = float(np.mean(err_a))
    mae_b = float(np.mean(err_b))
    rmse_a = float(np.sqrt(np.mean((valid_t - valid_a) ** 2)))
    rmse_b = float(np.sqrt(np.mean((valid_t - valid_b) ** 2)))

    t_stat, p_val_t = stats.ttest_rel(err_a, err_b)

    diff = err_a - err_b
    if len(diff) > max_wilcoxon_n:
        rng = np.random.RandomState(seed)
        diff_sub = diff[rng.choice(len(diff), size=max_wilcoxon_n, replace=False)]
    else:
        diff_sub = diff
    diff_nz = diff_sub[diff_sub != 0.0]
    if len(diff_nz) > 20:
        w_stat, p_val_w = stats.wilcoxon(diff_nz)
    else:
        w_stat, p_val_w = np.nan, np.nan

    diff_mean = np.mean(diff)
    diff_std = np.std(diff)
    cohens_d = float(diff_mean / (diff_std + 1e-8))

    return {
        'mae_a': mae_a, 'mae_b': mae_b,
        'rmse_a': rmse_a, 'rmse_b': rmse_b,
        'delta_mae': mae_a - mae_b,
        'delta_rmse_pct': (rmse_a - rmse_b) / (rmse_b + 1e-8) * 100.0,
        't_statistic': float(t_stat), 'p_value_t': float(p_val_t),
        'wilcoxon_stat': float(w_stat), 'p_value_wilcoxon': float(p_val_w),
        'cohens_d': cohens_d
    }
