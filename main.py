"""
Main pipeline: runs EDA -> Imputation -> Outlier Treatment -> Feature Engineering
End to end, saving intermediate and final outputs.

Run from the src/ directory:
    python main.py
"""

import os
import pandas as pd

from config import (
    RAW_DATA_PATH,
    CLEANED_DATA_PATH,
    FEATURED_DATA_PATH,
    OUTPUT_DIR,
)
from eda import run_eda
from imputation import run_imputation
from outliers import run_outlier_treatment
from feature_engineering import engineer_features


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("STEP 1: Exploratory Data Analysis")
    print("=" * 60)
    df = run_eda()

    print("\n" + "=" * 60)
    print("STEP 2: Missing Data Imputation")
    print("=" * 60)
    df = run_imputation(df)

    print("\n" + "=" * 60)
    print("STEP 3: Outlier Detection & Treatment")
    print("=" * 60)
    df = run_outlier_treatment(df)

    df.to_csv(CLEANED_DATA_PATH, index=False)
    print(f"\nSaved cleaned dataset to: {CLEANED_DATA_PATH}")

    print("\n" + "=" * 60)
    print("STEP 4: Feature Engineering")
    print("=" * 60)
    df_featured = engineer_features(df)

    df_featured.to_csv(FEATURED_DATA_PATH, index=False)
    print(f"\nSaved featured dataset to: {FEATURED_DATA_PATH}")

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Final shape: {df_featured.shape}")
    print(f"Final columns: {list(df_featured.columns)}")


if __name__ == "__main__":
    main()
