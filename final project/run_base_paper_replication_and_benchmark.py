"""
End-to-End Base Paper Replication and Comparative Benchmark
Paper: Karnati et al. (Springer, Neural Computing & Applications, 2025)
"Comprehensive analysis of various imputation and forecasting models for predicting PM2.5 pollutant in Delhi"

This script executes the complete engineering project workflow:
1. Imputation Benchmark: Evaluates Karnati's exact imputation methods (Ffill+Bfill, KNN, Linear Interpolation, Mean)
2. Model Training & Evaluation: Trains and benchmarks:
   - Bi-LSTM (Karnati et al. 2025)
   - CNN-LSTM (Karnati et al. 2025)
   - GRU (Karnati et al. 2025)
   - Standard LSTM (Karnati et al. 2025)
   - DLinear (AAAI 2023)
   - Ridge Regression (L2)
   with both:
     * Base Paper Offline Imputation / Forward-Fill
     * Proposed Universal mu-Gate Adapter
3. Evaluates across Clean, 20% Dropout, 40% Dropout, 48h Blackout, 72h Blackout
4. Saves full benchmark CSV and publication comparison figures.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Ensure AQI_DL root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.data.causal_pipeline import (
    load_station_dataframe,
    split_dataframe_chronological,
    CausalDataPipeline,
    POLLUTANT_COLS,
    TARGET_IDX
)
from src.models.base_paper_models import (
    BiLSTMForecaster,
    CNNLSTMForecaster,
    GRUForecaster,
    GatedModelWrapper
)
from src.models.baseline_lstm import BaselineLSTM, MaskConcatLSTM
from src.models.missingness_aware_lstm import MissingnessAwareLSTM
from src.models.modern_backbones import DLinearForecaster
from src.models.grud import GRUD
from src.models.rits import CausalRITS
from src.data.imputation_engine import evaluate_imputation_error
from src.evaluation.metrics import calculate_mae, calculate_rmse, calculate_relative_degradation

DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
ROOT_CONSOLIDATED = os.path.abspath(os.path.join(BASE_DIR, '..', 'CONSOLIDATED_RESULTS'))
ROOT_TABLES = os.path.join(ROOT_CONSOLIDATED, '01_tables_and_csvs')
ROOT_FIGS = os.path.join(ROOT_CONSOLIDATED, '02_publication_figures')

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(ROOT_TABLES, exist_ok=True)
os.makedirs(ROOT_FIGS, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def run_imputation_benchmark(df_station):
    """Replicates Karnati et al. Table 3: Performance of Imputation Models on Delhi Telemetry."""
    print("=" * 70)
    print("STAGE 1: Replicating Base Paper Imputation Benchmark (Karnati et al. Table 3)")
    print("=" * 70)
    
    pollutants_df = df_station[POLLUTANT_COLS].copy()
    
    # Introduce controlled 20% artificial missingness on complete rows to evaluate ground-truth error
    valid_mask = pollutants_df.notna()
    sim_missing_df = pollutants_df.copy()
    np.random.seed(42)
    rand_matrix = np.random.rand(*pollutants_df.shape)
    art_mask = (rand_matrix < 0.20) & valid_mask
    sim_missing_df[art_mask] = np.nan
    
    methods = ['ffill_bfill', 'linear', 'mean', 'knn']
    imp_results = []
    
    for m in methods:
        res = evaluate_imputation_error(pollutants_df, sim_missing_df, method=m)
        print(f"Imputation [{m.upper()}]: MAE = {res['mae']:.2f} ug/m3, RMSE = {res['rmse']:.2f} ug/m3")
        imp_results.append({
            'Method': m,
            'MAE': res['mae'],
            'RMSE': res['rmse']
        })
    
    df_imp = pd.DataFrame(imp_results)
    out_imp_path = os.path.join(RESULTS_DIR, '13_base_paper_imputation_comparison.csv')
    df_imp.to_csv(out_imp_path, index=False)
    print(f"Saved imputation benchmark to: {out_imp_path}\n")
    return df_imp

def train_model(model, train_loader, val_loader, epochs=25, lr=0.001, patience=6):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    
    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            x = batch['x'].to(DEVICE)
            m = batch['m'].to(DEVICE)
            delta = batch['delta'].to(DEVICE) if 'delta' in batch else None
            y = batch['y'].to(DEVICE)
            
            optimizer.zero_grad()
            pred = model(x, mask=m, delta=delta)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch['x'].to(DEVICE)
                m = batch['m'].to(DEVICE)
                delta = batch['delta'].to(DEVICE) if 'delta' in batch else None
                y = batch['y'].to(DEVICE)
                pred = model(x, mask=m, delta=delta)
                val_loss += criterion(pred, y).item()
                val_batches += 1
                
        avg_val = val_loss / max(1, val_batches)
        if avg_val < best_val_loss:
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

def evaluate_model(model, test_loader, pipeline):
    model.eval()
    all_preds_scaled = []
    all_targets_raw = []
    all_eval_masks = []
    
    t0 = time.time()
    with torch.no_grad():
        for batch in test_loader:
            x = batch['x'].to(DEVICE)
            m = batch['m'].to(DEVICE)
            delta = batch['delta'].to(DEVICE) if 'delta' in batch else None
            pred = model(x, mask=m, delta=delta)
            
            all_preds_scaled.append(pred.cpu().numpy())
            all_targets_raw.append(batch['y_raw'].numpy())
            # NOTE: CausalPollutionDataset.__getitem__ (src/data/causal_pipeline.py) returns
            # the genuinely-observed-target mask under the key 'y_mask', not 'y_eval_mask'.
            # The previous check here looked for 'y_eval_mask', which is never present, so
            # all_eval_masks stayed empty and every metric below was silently computed
            # against ALL target timesteps (including forward-filled proxies) instead of
            # only genuinely-observed ones. Fixed 2026-11: see CHANGELOG.md.
            if 'y_mask' in batch:
                all_eval_masks.append(batch['y_mask'].numpy())
                
    infer_time = (time.time() - t0) * 1000.0 / len(test_loader.dataset)
    
    preds_scaled = np.concatenate(all_preds_scaled, axis=0)
    targets_raw = np.concatenate(all_targets_raw, axis=0)
    
    # Invert min-max scaling back to physical ug/m3
    target_min = pipeline.target_min
    target_max = pipeline.target_max
    preds_raw = preds_scaled * (target_max - target_min) + target_min
    
    if len(all_eval_masks) > 0:
        eval_mask = np.concatenate(all_eval_masks, axis=0)
        valid = eval_mask == 1.0
        p_eval = preds_raw[valid]
        t_eval = targets_raw[valid]
    else:
        p_eval = preds_raw
        t_eval = targets_raw
        
    mae = float(np.mean(np.abs(p_eval - t_eval)))
    rmse = float(np.sqrt(np.mean((p_eval - t_eval) ** 2)))
    ss_tot = np.sum((t_eval - np.mean(t_eval)) ** 2)
    ss_res = np.sum((t_eval - p_eval) ** 2)
    r2 = float(1.0 - (ss_res / (ss_tot + 1e-8)))
    
    # Public health extreme hazard recall (PM2.5 > 250 ug/m3)
    hazard_thresh = 250.0
    true_haz = t_eval > hazard_thresh
    pred_haz = p_eval > hazard_thresh
    tp = np.sum(true_haz & pred_haz)
    fn = np.sum(true_haz & (~pred_haz))
    hazard_recall = float(tp / max(1, tp + fn))
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'hazard_recall': hazard_recall,
        'latency_ms': infer_time
    }

def run_project_experiments():
    set_seed(SEED)
    print("=" * 70)
    print("STAGE 2: Executing Base Paper vs. Proposed mu-Gate Benchmarks")
    print("=" * 70)
    
    stn_file = os.path.join(DATA_DIR, 'anand_vihar_jan19_dec20_8h.csv')
    df_raw = load_station_dataframe(stn_file)
    
    # Run Imputation Analysis
    run_imputation_benchmark(df_raw)
    
    # Chronological Split
    df_train, df_val, df_test = split_dataframe_chronological(df_raw)
    print(f"Data Split: Train = {len(df_train)}, Val = {len(df_val)}, Test = {len(df_test)}")
    
    pipeline = CausalDataPipeline(n_steps_in=5, n_steps_out=10)
    train_ds, val_ds = pipeline.fit_train_val(df_train, df_val)
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    
    # Prepare Outage Test Sets
    test_conditions = {
        'clean': pipeline.prepare_test_dataset(df_test, dropout_rate=0.0, blackout_hours=0),
        'drop_20': pipeline.prepare_test_dataset(df_test, dropout_rate=0.20, blackout_hours=0),
        'drop_40': pipeline.prepare_test_dataset(df_test, dropout_rate=0.40, blackout_hours=0),
        'blackout_48h': pipeline.prepare_test_dataset(df_test, dropout_rate=0.0, blackout_hours=48),
        'blackout_72h': pipeline.prepare_test_dataset(df_test, dropout_rate=0.0, blackout_hours=72)
    }
    
    test_loaders = {k: DataLoader(v, batch_size=32, shuffle=False) for k, v in test_conditions.items()}
    
    # Define Models to benchmark:
    # 1. Base Paper Models (Karnati et al., 2025)
    # 2. Proposed mu-Gate Universal Adapter coupled to each backbone
    model_factories = {
        # Base Paper Models
        'Bi-LSTM (Base Paper)': lambda: BiLSTMForecaster(input_dim=12, hidden_dim=50, n_out=10),
        'CNN-LSTM (Base Paper)': lambda: CNNLSTMForecaster(input_dim=12, conv_filters=64, kernel_size=2, hidden_dim=50, n_out=10),
        'GRU (Base Paper)': lambda: GRUForecaster(input_dim=12, hidden_dim=50, n_out=10),
        'LSTM (Base Paper)': lambda: BaselineLSTM(input_dim=12, hidden_dim=50, n_out=10),
        
        # Clinical Baselines
        'GRU-D (Che et al. Nature)': lambda: GRUD(input_dim=12, hidden_dim=50, n_out=10),
        'Causal RITS (Cao et al. NeurIPS)': lambda: CausalRITS(input_dim=12, hidden_dim=50, n_out=10),
        'Mask-Concat LSTM (Lipton et al.)': lambda: MaskConcatLSTM(input_dim=12, hidden_dim=50, n_out=10),
        
        # Proposed Universal mu-Gate Adapter
        'mu-Gate + Bi-LSTM (Ours)': lambda: GatedModelWrapper(BiLSTMForecaster(input_dim=12, hidden_dim=50, n_out=10)),
        'mu-Gate + CNN-LSTM (Ours)': lambda: GatedModelWrapper(CNNLSTMForecaster(input_dim=12, conv_filters=64, kernel_size=2, hidden_dim=50, n_out=10)),
        'mu-Gate + GRU (Ours)': lambda: GatedModelWrapper(GRUForecaster(input_dim=12, hidden_dim=50, n_out=10)),
        'mu-Gate + LSTM (Ours)': lambda: MissingnessAwareLSTM(input_dim=12, hidden_dim=50, n_out=10),
        'mu-Gate + DLinear (Ours)': lambda: GatedModelWrapper(DLinearForecaster(input_dim=12, seq_len=5, pred_len=10))
    }
    
    benchmark_records = []
    
    for name, factory in model_factories.items():
        print(f"Training & Benchmarking: {name} ...")
        model = factory()
        trained_model = train_model(model, train_loader, val_loader, epochs=20, lr=0.001)
        
        res_clean = evaluate_model(trained_model, test_loaders['clean'], pipeline)
        res_d20 = evaluate_model(trained_model, test_loaders['drop_20'], pipeline)
        res_d40 = evaluate_model(trained_model, test_loaders['drop_40'], pipeline)
        res_b48 = evaluate_model(trained_model, test_loaders['blackout_48h'], pipeline)
        res_b72 = evaluate_model(trained_model, test_loaders['blackout_72h'], pipeline)
        
        deg_40 = calculate_relative_degradation(res_clean['rmse'], res_d40['rmse'])
        deg_72 = calculate_relative_degradation(res_clean['rmse'], res_b72['rmse'])
        
        print(f"  -> Clean RMSE: {res_clean['rmse']:.2f} | 40% Drop RMSE: {res_d40['rmse']:.2f} (+{deg_40:.1f}%) | 72h Blackout: {res_b72['rmse']:.2f} (+{deg_72:.1f}%) | Recall: {res_d40['hazard_recall']*100:.1f}%")
        
        benchmark_records.append({
            'Model_Architecture': name,
            'Clean_MAE': res_clean['mae'],
            'Clean_RMSE': res_clean['rmse'],
            'Clean_R2': res_clean['r2'],
            'Drop20_RMSE': res_d20['rmse'],
            'Drop40_RMSE': res_d40['rmse'],
            'Blackout48h_RMSE': res_b48['rmse'],
            'Blackout72h_RMSE': res_b72['rmse'],
            'Degradation_40pct': deg_40,
            'Degradation_72h': deg_72,
            'Hazard_Recall_40pct': res_d40['hazard_recall'],
            'Latency_ms': res_clean['latency_ms']
        })
        
    df_results = pd.DataFrame(benchmark_records)
    
    # Save CSVs
    out_csv1 = os.path.join(RESULTS_DIR, '12_base_paper_karnati_replication_benchmark.csv')
    out_csv2 = os.path.join(ROOT_TABLES, '12_base_paper_karnati_replication_benchmark.csv')
    df_results.to_csv(out_csv1, index=False)
    df_results.to_csv(out_csv2, index=False)
    print(f"\nSaved full benchmark results to:\n- {out_csv1}\n- {out_csv2}")
    
    # Generate Publication Comparison Figure
    generate_comparison_plot(df_results)
    
    return df_results

def generate_comparison_plot(df_res):
    print("\nSTAGE 3: Generating Publication-Ready Replication Figure...")
    plt.figure(figsize=(12, 6), dpi=300)
    
    models = df_res['Model_Architecture'].tolist()
    clean_rmse = df_res['Clean_RMSE'].tolist()
    drop40_rmse = df_res['Drop40_RMSE'].tolist()
    
    x = np.arange(len(models))
    width = 0.35
    
    plt.bar(x - width/2, clean_rmse, width, label='Clean Telemetry (0% Outage)', color='#1B365D', alpha=0.9)
    plt.bar(x + width/2, drop40_rmse, width, label='Severe Outage (40% Dropouts)', color='#D9534F', alpha=0.9)
    
    plt.axhline(y=115, color='gray', linestyle='--', alpha=0.6, label='Operational Baseline (115 ug/m3)')
    
    plt.ylabel('Test RMSE (ug/m3)', fontsize=12, fontweight='bold')
    plt.title('Direct Base Paper Replication Benchmark: Clean vs. 40% Sensor Outage\n(Karnati et al., Springer 2025 vs. Proposed mu-Gate Universal Adapter)', fontsize=13, fontweight='bold')
    plt.xticks(x, models, rotation=35, ha='right', fontsize=9.5)
    plt.legend(frameon=True, facecolor='white', framealpha=0.9)
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    fig_path1 = os.path.join(FIGURES_DIR, 'Fig13_Base_Paper_Karnati_Replication_Comparison.png')
    fig_path2 = os.path.join(ROOT_FIGS, 'Fig13_Base_Paper_Karnati_Replication_Comparison.png')
    plt.savefig(fig_path1)
    plt.savefig(fig_path2)
    plt.close()
    print(f"Saved publication figures to:\n- {fig_path1}\n- {fig_path2}")

if __name__ == '__main__':
    run_project_experiments()
