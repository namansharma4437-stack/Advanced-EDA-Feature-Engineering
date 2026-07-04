"""
Missing Data Imputation module.
Supports Mean, Median, Mode, and KNN imputation strategies.
"""

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

from config import (
    NUMERIC_IMPUTATION_STRATEGY,
    CATEGORICAL_IMPUTATION_STRATEGY,
    KNN_NEIGHBORS,
    EXCLUDE_COLUMNS,
    NO_COUPON_LABEL,
)


def impute_special_categorical(df: pd.DataFrame, col: str, fill_value: str):
    """
    Use when missingness itself is meaningful (e.g. CouponCode blank = no
    coupon was applied), rather than a value that's simply unknown.
    Mode imputation would be WRONG here since it invents a coupon that
    was never used.
    """
    df = df.copy()
    n_missing = df[col].isnull().sum()
    if n_missing > 0:
        df[col] = df[col].fillna(fill_value)
        print(f"  Filled '{col}' missing values with '{fill_value}' "
              f"({n_missing} rows) — missingness here means 'no coupon used', not 'unknown'")
    return df


def impute_numeric_simple(df: pd.DataFrame, columns, strategy="median"):
    """Mean or median imputation for numeric columns."""
    df = df.copy()
    for col in columns:
        if df[col].isnull().sum() == 0:
            continue
        if strategy == "mean":
            value = df[col].mean()
        elif strategy == "median":
            value = df[col].median()
        else:
            raise ValueError("strategy must be 'mean' or 'median'")
        df[col] = df[col].fillna(value)
        print(f"  Imputed '{col}' missing values with {strategy} = {value:.4f}")
    return df


def impute_categorical(df: pd.DataFrame, columns):
    """Mode imputation for categorical columns."""
    df = df.copy()
    for col in columns:
        if df[col].isnull().sum() == 0:
            continue
        mode_value = df[col].mode(dropna=True)
        if len(mode_value) == 0:
            continue
        mode_value = mode_value[0]
        df[col] = df[col].fillna(mode_value)
        print(f"  Imputed '{col}' missing values with mode = '{mode_value}'")
    return df


def impute_knn(df: pd.DataFrame, columns, n_neighbors=5):
    """
    KNN imputation for numeric columns.
    Scales data before imputing (KNN is distance-based), then inverse-transforms back.
    """
    df = df.copy()
    subset = df[columns]

    if subset.isnull().sum().sum() == 0:
        print("  No missing values in selected columns for KNN imputation.")
        return df

    scaler = StandardScaler()
    scaled = scaler.fit_transform(subset)

    imputer = KNNImputer(n_neighbors=n_neighbors)
    imputed_scaled = imputer.fit_transform(scaled)

    imputed = scaler.inverse_transform(imputed_scaled)
    df[columns] = imputed
    print(f"  KNN imputation applied to columns: {list(columns)} (k={n_neighbors})")
    return df


def run_imputation(df: pd.DataFrame,
                    numeric_strategy=NUMERIC_IMPUTATION_STRATEGY,
                    categorical_strategy=CATEGORICAL_IMPUTATION_STRATEGY,
                    exclude=EXCLUDE_COLUMNS):
    """
    Full imputation pipeline. Dispatches to mean/median/knn for numeric
    columns and mode for categorical columns.
    """
    df = df.copy()

    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]
    categorical_cols = [c for c in df.select_dtypes(include=["object", "category"]).columns if c not in exclude]

    # CouponCode: missing = "no coupon used" (meaningful), not "unknown" (mode
    # would be misleading). Handle it separately, then exclude it from the
    # generic mode-imputation pass below.
    if "CouponCode" in categorical_cols:
        df = impute_special_categorical(df, "CouponCode", NO_COUPON_LABEL)
        categorical_cols = [c for c in categorical_cols if c != "CouponCode"]

    print(f"\nNumeric columns to check: {numeric_cols}")
    print(f"Categorical columns to check: {categorical_cols}")

    total_missing_before = df.isnull().sum().sum()
    print(f"\nTotal missing values before imputation: {total_missing_before}")

    if numeric_cols:
        print(f"\n--- Numeric imputation (strategy = {numeric_strategy}) ---")
        if numeric_strategy == "knn":
            df = impute_knn(df, numeric_cols, n_neighbors=KNN_NEIGHBORS)
        else:
            df = impute_numeric_simple(df, numeric_cols, strategy=numeric_strategy)

    if categorical_cols:
        print(f"\n--- Categorical imputation (strategy = {categorical_strategy}) ---")
        df = impute_categorical(df, categorical_cols)

    total_missing_after = df.isnull().sum().sum()
    print(f"\nTotal missing values after imputation: {total_missing_after}")

    return df


if __name__ == "__main__":
    from config import RAW_DATA_PATH
    df = pd.read_csv(RAW_DATA_PATH)
    cleaned = run_imputation(df)
    print(cleaned.head())
