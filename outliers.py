"""
Outlier Detection & Treatment module.
Supports IQR and Z-Score methods, with capping (winsorization) or removal.
"""

import pandas as pd
import numpy as np
from scipy import stats

from config import (
    OUTLIER_METHOD,
    IQR_MULTIPLIER,
    ZSCORE_THRESHOLD,
    OUTLIER_ACTION,
    EXCLUDE_COLUMNS,
)


def detect_outliers_iqr(series: pd.Series, multiplier=1.5):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr
    mask = (series < lower_bound) | (series > upper_bound)
    return mask, lower_bound, upper_bound


def detect_outliers_zscore(series: pd.Series, threshold=3.0):
    mean = series.mean()
    std = series.std()
    if std == 0:
        return pd.Series([False] * len(series), index=series.index), mean, mean
    z_scores = (series - mean) / std
    mask = z_scores.abs() > threshold
    lower_bound = mean - threshold * std
    upper_bound = mean + threshold * std
    return mask, lower_bound, upper_bound


def summarize_outliers(df: pd.DataFrame, columns, method="iqr"):
    """Print a summary table of outlier counts per column."""
    summary = []
    for col in columns:
        series = df[col].dropna()
        if method == "iqr":
            mask, lb, ub = detect_outliers_iqr(series, IQR_MULTIPLIER)
        else:
            mask, lb, ub = detect_outliers_zscore(series, ZSCORE_THRESHOLD)
        summary.append({
            "column": col,
            "outlier_count": mask.sum(),
            "outlier_pct": round(100 * mask.sum() / len(series), 2) if len(series) else 0,
            "lower_bound": round(lb, 3),
            "upper_bound": round(ub, 3),
        })
    summary_df = pd.DataFrame(summary).sort_values("outlier_count", ascending=False)
    print(summary_df.to_string(index=False))
    return summary_df


def treat_outliers(df: pd.DataFrame, columns,
                    method=OUTLIER_METHOD,
                    action=OUTLIER_ACTION,
                    iqr_multiplier=IQR_MULTIPLIER,
                    zscore_threshold=ZSCORE_THRESHOLD):
    """
    Detect and treat outliers.
    action = "cap"    -> winsorize values to the bound (keeps all rows)
    action = "remove" -> drop rows containing outliers
    """
    df = df.copy()
    rows_before = len(df)

    for col in columns:
        series = df[col]
        if method == "iqr":
            mask, lb, ub = detect_outliers_iqr(series, iqr_multiplier)
        elif method == "zscore":
            mask, lb, ub = detect_outliers_zscore(series, zscore_threshold)
        else:
            raise ValueError("method must be 'iqr' or 'zscore'")

        n_outliers = mask.sum()
        if n_outliers == 0:
            continue

        if action == "cap":
            df[col] = df[col].clip(lower=lb, upper=ub)
            print(f"  Capped {n_outliers} outliers in '{col}' to range [{lb:.3f}, {ub:.3f}]")
        elif action == "remove":
            df = df[~mask]
            print(f"  Removed {n_outliers} outlier rows based on '{col}'")
        else:
            raise ValueError("action must be 'cap' or 'remove'")

    rows_after = len(df)
    if action == "remove":
        print(f"\nRows before: {rows_before}, rows after: {rows_after} "
              f"({rows_before - rows_after} removed)")

    return df


def run_outlier_treatment(df: pd.DataFrame, exclude=EXCLUDE_COLUMNS):
    df = df.copy()
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]

    print(f"\nNumeric columns checked for outliers: {numeric_cols}")
    print(f"\n--- Outlier summary (method = {OUTLIER_METHOD}) ---")
    summarize_outliers(df, numeric_cols, method=OUTLIER_METHOD)

    print(f"\n--- Treating outliers (action = {OUTLIER_ACTION}) ---")
    df_treated = treat_outliers(df, numeric_cols)

    return df_treated


if __name__ == "__main__":
    from config import RAW_DATA_PATH
    df = pd.read_csv(RAW_DATA_PATH)
    treated = run_outlier_treatment(df)
    print(treated.describe().T)
