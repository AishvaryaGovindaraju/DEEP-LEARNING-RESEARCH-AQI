"""
Publication-style figure generation. Ported from the predecessor project's
visualize.py with one correctness fix: the former `plot_station_generalization`
claimed "Model Generalization Across Stations" for what were actually
independently-trained per-station models (flagged as mislabeled in
INDEPENDENT_AUDIT.md). It is renamed `plot_site_specific_benchmark` here with
an accurate title, and a genuinely-separate `plot_zero_shot_transfer` is added
for the actual cross-station zero-shot transfer results.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

MODEL_STYLES = {
    'Persistence': {'color': '#7f7f7f', 'marker': 'x', 'linestyle': ':'},
    'Seasonal-Naive': {'color': '#9467bd', 'marker': 'P', 'linestyle': ':'},
    'Ridge Regression': {'color': '#8c564b', 'marker': 'v', 'linestyle': ':'},
    'Baseline LSTM': {'color': '#d62728', 'marker': 's', 'linestyle': '--'},
    'Mask Concat LSTM': {'color': '#ff7f0e', 'marker': '^', 'linestyle': '-.'},
    'Missingness-Aware LSTM (Ours)': {'color': '#1f77b4', 'marker': 'o', 'linestyle': '-'},
    'GRU-D': {'color': '#2ca02c', 'marker': 'D', 'linestyle': '-'},
    'Causal RITS': {'color': '#17becf', 'marker': '*', 'linestyle': '-'},
}


def plot_robustness_curve(metrics_df, station_name, output_path):
    """Test RMSE vs. sensor outage rate for all models at one station."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

    df_plot = metrics_df[metrics_df['station'] == station_name].copy()
    df_plot = df_plot[df_plot['blackout_hours'] == 0] if 'blackout_hours' in df_plot.columns else df_plot
    summary = df_plot.groupby(['model', 'dropout_pct'])['rmse'].agg(['mean', 'std']).reset_index()

    for model_name, grp in summary.groupby('model'):
        style = MODEL_STYLES.get(model_name, {'color': 'black', 'marker': 'd', 'linestyle': '-'})
        grp = grp.sort_values('dropout_pct')
        ax.errorbar(grp['dropout_pct'], grp['mean'], yerr=grp['std'], label=model_name,
                    capsize=4, linewidth=2, markersize=7, **style)

    ax.set_xlabel('Sensor Outage Rate / Dropout Level (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel(r'Test RMSE ($\mu g/m^3$)', fontsize=12, fontweight='bold')
    ax.set_title(f'Robustness Under Progressive Sensor Outages ({station_name})', fontsize=13, fontweight='bold', pad=12)
    ax.set_xticks(sorted(df_plot['dropout_pct'].unique()))
    ax.legend(frameon=True, fontsize=9, loc='upper left')
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_site_specific_benchmark(metrics_df, output_path, condition_label='clean'):
    """
    Bar chart of clean-condition RMSE per model across stations. Each station's
    model is trained and evaluated independently -- this is a site-specific
    benchmark, NOT a cross-station generalization claim (see module docstring).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_plot = metrics_df[metrics_df['condition'] == condition_label].copy()
    summary = df_plot.groupby(['station', 'model'])['rmse'].mean().reset_index()

    stations = sorted(summary['station'].unique())
    models = [m for m in MODEL_STYLES if m in summary['model'].unique()]
    x = np.arange(len(stations))
    width = 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=300)
    for i, m in enumerate(models):
        sub = summary[summary['model'] == m]
        vals = [sub[sub['station'] == st]['rmse'].values[0] if len(sub[sub['station'] == st]) > 0 else 0 for st in stations]
        ax.bar(x + (i - len(models) / 2) * width, vals, width, label=m, color=MODEL_STYLES[m]['color'], alpha=0.85)

    ax.set_xlabel('CPCB Monitoring Station', fontsize=12, fontweight='bold')
    ax.set_ylabel(r'Test RMSE ($\mu g/m^3$)', fontsize=12, fontweight='bold')
    ax.set_title('Site-Specific Benchmark Across Delhi Monitoring Stations\n(independently trained per station, clean/natural missingness)',
                 fontsize=12, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(stations, fontsize=10, fontweight='bold')
    ax.legend(frameon=True, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_zero_shot_transfer(transfer_df, output_path, condition_label='clean'):
    """Bar chart of zero-shot cross-station transfer RMSE (models trained on Anand Vihar only)."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_plot = transfer_df[transfer_df['condition'] == condition_label].copy()
    summary = df_plot.groupby(['target_station', 'model'])['rmse'].mean().reset_index()

    targets = sorted(summary['target_station'].unique())
    models = [m for m in MODEL_STYLES if m in summary['model'].unique()]
    x = np.arange(len(targets))
    width = 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=300)
    for i, m in enumerate(models):
        sub = summary[summary['model'] == m]
        vals = [sub[sub['target_station'] == st]['rmse'].values[0] if len(sub[sub['target_station'] == st]) > 0 else 0 for st in targets]
        ax.bar(x + (i - len(models) / 2) * width, vals, width, label=m, color=MODEL_STYLES[m]['color'], alpha=0.85)

    ax.set_xlabel('Target Station (Zero-Shot, Unseen During Training)', fontsize=12, fontweight='bold')
    ax.set_ylabel(r'Test RMSE ($\mu g/m^3$)', fontsize=12, fontweight='bold')
    ax.set_title('Zero-Shot Cross-Station Transfer (Trained on Anand Vihar Only)', fontsize=12, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(targets, fontsize=10, fontweight='bold')
    ax.legend(frameon=True, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_horizon_error(results_dict, output_path, rate_keys=('clean', 'drop_40')):
    """
    RMSE per forecast step (1..10) under two outage conditions. `rate_keys`
    and the `results_dict` condition keys must match the CONDITIONS labels
    used in experiments/run_benchmark.py ('clean', 'drop_10', 'drop_20',
    'drop_40', 'blackout_48h') -- NOT an ad-hoc 'drop_00'/'drop_40' scheme,
    which would silently produce an empty panel (the lookup below is a
    no-op `if rate_key in rates`, not an error, on a mismatched key).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300, sharey=True)
    horizons = np.arange(1, 11) * 8

    titles = {'clean': 'Natural Missingness (0% Added Outage)', 'drop_40': 'Severe Outage (40% Added Dropout)'}
    for ax, rate_key in zip(axes, rate_keys):
        for model_name, rates in results_dict.items():
            if rate_key in rates:
                ax.plot(horizons, rates[rate_key]['rmse_per_step'], marker='o',
                        label=model_name, linewidth=2, color=MODEL_STYLES.get(model_name, {}).get('color'))
        ax.set_xlabel('Forecast Horizon (Hours)', fontsize=11, fontweight='bold')
        ax.set_ylabel(r'RMSE ($\mu g/m^3$)', fontsize=11, fontweight='bold')
        ax.set_title(titles.get(rate_key, rate_key), fontsize=12, fontweight='bold')
        ax.set_xticks(horizons)
        ax.legend(frameon=True, fontsize=8)

    fig.suptitle('Multi-Step Forecast Error Across Horizons', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path}")
