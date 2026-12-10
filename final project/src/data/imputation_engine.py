"""
Base Paper Imputation Engine (Karnati et al., Springer 2025)
Implements:
  1. Forward Fill + Backward Fill (Ffill + Bfill) - Identified by Karnati et al. as best offline method
  2. K-Nearest Neighbors Imputation (KNN, n_neighbors=5)
  3. Linear Time-Series Interpolation
  4. Global / Training-Set Mean Imputation
"""
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer


def impute_ffill_bfill(df):
    """Karnati et al. (2025) primary baseline: forward fill followed by backward fill."""
    return df.ffill().bfill()


def impute_linear_interpolation(df):
    """Linear time-series interpolation across columns."""
    return df.interpolate(method='linear', limit_direction='both')


def impute_knn(df, n_neighbors=5):
    """K-Nearest Neighbors imputation on the multivariate pollutant dataframe."""
    imputer = KNNImputer(n_neighbors=n_neighbors)
    imputed_vals = imputer.fit_transform(df.values)
    return pd.DataFrame(imputed_vals, columns=df.columns, index=df.index)


def impute_mean(df):
    """Mean imputation across each column."""
    return df.fillna(df.mean())


def evaluate_imputation_error(ground_truth_df, observed_with_missing_df, method='ffill_bfill'):
    """
    Evaluates MAE and RMSE of the imputation method on genuine missing gaps.
    """
    if method == 'ffill_bfill':
        imputed_df = impute_ffill_bfill(observed_with_missing_df)
    elif method == 'knn':
        imputed_df = impute_knn(observed_with_missing_df)
    elif method == 'linear':
        imputed_df = impute_linear_interpolation(observed_with_missing_df)
    elif method == 'mean':
        imputed_df = impute_mean(observed_with_missing_df)
    else:
        raise ValueError(f"Unknown imputation method: {method}")

    # Calculate error only where data was artificially masked
    mask = observed_with_missing_df.isna() & (~ground_truth_df.isna())
    if not mask.any().any():
        return {'mae': 0.0, 'rmse': 0.0}

    diffs = (imputed_df.values[mask.values] - ground_truth_df.values[mask.values])
    mae = float(np.mean(np.abs(diffs)))
    rmse = float(np.sqrt(np.mean(diffs ** 2)))
    return {'mae': mae, 'rmse': rmse, 'imputed_df': imputed_df}
