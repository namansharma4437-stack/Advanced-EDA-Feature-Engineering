"""
Central configuration for the EDA & Feature Engineering pipeline.
Edit these values once you know your dataset's structure.
"""

import os

# ---- Paths ----
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

RAW_DATA_PATH = os.path.join(DATA_DIR, "raw_data.csv")
CLEANED_DATA_PATH = os.path.join(OUTPUT_DIR, "cleaned_data.csv")
FEATURED_DATA_PATH = os.path.join(OUTPUT_DIR, "featured_data.csv")

# ---- Imputation settings ----
# Strategy per column type. Options: "mean", "median", "knn", "mode"
NUMERIC_IMPUTATION_STRATEGY = "median"   # robust default; use "mean" if data is normally distributed
CATEGORICAL_IMPUTATION_STRATEGY = "mode"
KNN_NEIGHBORS = 5

# ---- Outlier handling ----
OUTLIER_METHOD = "iqr"     # options: "iqr", "zscore"
IQR_MULTIPLIER = 1.5
ZSCORE_THRESHOLD = 3.0
OUTLIER_ACTION = "cap"     # options: "cap" (winsorize), "remove"

# ---- Columns to exclude from imputation/outlier treatment ----
# Identifier / free-text / date columns that shouldn't be treated as
# generic numeric or categorical columns
EXCLUDE_COLUMNS = [
    "OrderID",
    "CustomerID",
    "TrackingNumber",
    "ShippingAddress",
    "Date",   # date column - handled separately in feature_engineering.py
]

# Target column (if doing supervised learning) - optional, used only for reference
TARGET_COLUMN = "TotalPrice"

# CouponCode has a special meaning when missing: no coupon was used.
# We treat it separately from generic mode-imputation (see imputation.py).
NO_COUPON_LABEL = "NoCoupon"
