"""
Self-verification script — checks your finished project against the
Project 1 rubric requirements automatically.

Run from the src/ folder:
    python verify_project.py
"""

import os
import re
import pandas as pd
import numpy as np

from config import RAW_DATA_PATH, CLEANED_DATA_PATH, FEATURED_DATA_PATH, EXCLUDE_COLUMNS


PASS = "PASS"
FAIL = "FAIL"
results = []


def check(label, condition, detail=""):
    status = PASS if condition else FAIL
    results.append((label, status, detail))
    print(f"[{status}] {label}" + (f" — {detail}" if detail else ""))


def main():
    print("=" * 70)
    print("RUBRIC SELF-VERIFICATION")
    print("=" * 70)

    # --- Check files exist ---
    print("\n--- File checks ---")
    check("raw_data.csv exists", os.path.exists(RAW_DATA_PATH))
    check("cleaned_data.csv exists", os.path.exists(CLEANED_DATA_PATH))
    check("featured_data.csv exists", os.path.exists(FEATURED_DATA_PATH))

    if not (os.path.exists(RAW_DATA_PATH) and os.path.exists(CLEANED_DATA_PATH)
            and os.path.exists(FEATURED_DATA_PATH)):
        print("\nMissing output files — run `python main.py` first, then re-run this check.")
        return

    raw = pd.read_csv(RAW_DATA_PATH)
    cleaned = pd.read_csv(CLEANED_DATA_PATH)
    featured = pd.read_csv(FEATURED_DATA_PATH)

    # --- Requirement 1: Missing data handled via statistical imputation ---
    print("\n--- Requirement 1: Missing Data Imputation ---")
    raw_missing = raw.isnull().sum().sum()
    check("Raw data actually had missing values to fix",
          raw_missing > 0, f"{raw_missing} missing values found in raw data")

    checkable_cols = [c for c in cleaned.columns if c not in EXCLUDE_COLUMNS]
    cleaned_missing = cleaned[checkable_cols].isnull().sum().sum()
    check("No missing values remain after imputation (in non-excluded columns)",
          cleaned_missing == 0, f"{cleaned_missing} missing values remain")

    # --- Requirement 2: Outliers identified & neutralized (IQR or Z-score) ---
    print("\n--- Requirement 2: Outlier Treatment ---")
    numeric_cols = [c for c in raw.select_dtypes(include=[np.number]).columns
                     if c not in EXCLUDE_COLUMNS]

    outlier_treated = False
    for col in numeric_cols:
        if col not in cleaned.columns:
            continue
        raw_col = raw[col].dropna()
        q1, q3 = raw_col.quantile(0.25), raw_col.quantile(0.75)
        iqr = q3 - q1
        lb, ub = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        raw_out = ((raw_col < lb) | (raw_col > ub)).sum()
        cleaned_col = cleaned[col].dropna()
        cleaned_out = ((cleaned_col < lb) | (cleaned_col > ub)).sum()
        if raw_out > 0 and cleaned_out < raw_out:
            outlier_treated = True

    check("Outliers detected in raw data and reduced/removed in cleaned data",
          outlier_treated)

    # --- Requirement 3: At least 3 new predictive features ---
    print("\n--- Requirement 3: Feature Engineering (>= 3 new features) ---")
    new_cols = set(featured.columns) - set(raw.columns)
    check(f"At least 3 new columns created (found {len(new_cols)})",
          len(new_cols) >= 3, f"New columns: {sorted(new_cols)}")

    non_trivial = [c for c in new_cols if not featured[c].equals(
        featured[raw.columns[0]] if raw.columns[0] in featured.columns else pd.Series(dtype=object))]
    check("New features contain non-trivial (non-duplicate) data",
          len(non_trivial) >= 3)

    # --- Requirement 4: Uses Pandas / NumPy (code check) ---
    print("\n--- Requirement 4: Uses Pandas / NumPy ---")
    src_dir = os.path.dirname(os.path.abspath(__file__))
    py_files = [f for f in os.listdir(src_dir) if f.endswith(".py") and f != "verify_project.py"]
    uses_pandas, uses_numpy = False, False
    for f in py_files:
        with open(os.path.join(src_dir, f), encoding="utf-8") as fh:
            content = fh.read()
            if re.search(r"import pandas", content):
                uses_pandas = True
            if re.search(r"import numpy", content):
                uses_numpy = True
    check("Pandas imported somewhere in the pipeline", uses_pandas)
    check("NumPy imported somewhere in the pipeline", uses_numpy)

    # --- Summary ---
    print("\n" + "=" * 70)
    n_pass = sum(1 for _, s, _ in results if s == PASS)
    n_total = len(results)
    print(f"SUMMARY: {n_pass}/{n_total} checks passed")
    if n_pass == n_total:
        print("All rubric requirements verified. Project meets the spec.")
    else:
        print("Some checks failed — review the [FAIL] lines above.")
    print("=" * 70)


if __name__ == "__main__":
    main()
    