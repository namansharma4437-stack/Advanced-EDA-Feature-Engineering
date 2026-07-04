"""
Exploratory Data Analysis module.
Generates a summary report of the raw dataset: shape, dtypes, missingness,
descriptive stats, and correlation matrix.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # safe for headless environments
import matplotlib.pyplot as plt
import seaborn as sns
import os

from config import RAW_DATA_PATH, REPORT_DIR


def load_data(path=RAW_DATA_PATH):
    df = pd.read_csv(path)
    print(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def basic_overview(df: pd.DataFrame):
    print("\n=== SHAPE ===")
    print(df.shape)

    print("\n=== DTYPES ===")
    print(df.dtypes)

    print("\n=== HEAD ===")
    print(df.head())

    print("\n=== MISSING VALUES (count & %) ===")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
    missing_df = missing_df[missing_df["missing_count"] > 0].sort_values(
        "missing_pct", ascending=False
    )
    print(missing_df if not missing_df.empty else "No missing values found.")

    print("\n=== DESCRIPTIVE STATS (numeric) ===")
    print(df.describe().T)

    print("\n=== DESCRIPTIVE STATS (categorical) ===")
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    if len(cat_cols) > 0:
        print(df[cat_cols].describe().T)
    else:
        print("No categorical columns found.")

    return missing_df


def plot_missingness(df: pd.DataFrame, save_path=None):
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
    plt.title("Missing Data Heatmap")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Saved missingness heatmap to {save_path}")
    plt.close()


def plot_distributions(df: pd.DataFrame, save_dir=None):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    n = len(numeric_cols)
    if n == 0:
        print("No numeric columns to plot.")
        return

    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).reshape(-1)

    for i, col in enumerate(numeric_cols):
        sns.histplot(df[col].dropna(), kde=True, ax=axes[i])
        axes[i].set_title(f"Distribution: {col}")

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    if save_dir:
        path = os.path.join(save_dir, "distributions.png")
        plt.savefig(path)
        print(f"Saved distribution plots to {path}")
    plt.close()


def plot_boxplots(df: pd.DataFrame, save_dir=None):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    n = len(numeric_cols)
    if n == 0:
        return

    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).reshape(-1)

    for i, col in enumerate(numeric_cols):
        sns.boxplot(x=df[col], ax=axes[i])
        axes[i].set_title(f"Boxplot: {col}")

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    if save_dir:
        path = os.path.join(save_dir, "boxplots.png")
        plt.savefig(path)
        print(f"Saved boxplots to {path}")
    plt.close()


def plot_correlation(df: pd.DataFrame, save_path=None):
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        print("Not enough numeric columns for correlation matrix.")
        return
    plt.figure(figsize=(10, 8))
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Matrix")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Saved correlation heatmap to {save_path}")
    plt.close()


def run_eda():
    os.makedirs(REPORT_DIR, exist_ok=True)
    df = load_data()
    basic_overview(df)
    plot_missingness(df, os.path.join(REPORT_DIR, "missingness_heatmap.png"))
    plot_distributions(df, REPORT_DIR)
    plot_boxplots(df, REPORT_DIR)
    plot_correlation(df, os.path.join(REPORT_DIR, "correlation_heatmap.png"))
    print(f"\nEDA complete. Plots saved in: {REPORT_DIR}")
    return df


if __name__ == "__main__":
    run_eda()
