"""
Feature Engineering module.

This file contains reusable helper functions for common feature types
(ratios, binning, date parts, interactions, aggregations) plus a
`engineer_features()` function you customize once you know your dataset's
actual columns.

>>> Once your CSV is loaded, update `engineer_features()` below to call the
>>> helpers on your real column names. Placeholder examples are provided.
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------
# Reusable feature-engineering helpers
# ---------------------------------------------------------------------

def add_ratio_feature(df, col_a, col_b, new_name=None, fillna_value=0):
    """Creates a ratio feature col_a / col_b, safely handling division by zero."""
    new_name = new_name or f"{col_a}_to_{col_b}_ratio"
    df[new_name] = df[col_a] / df[col_b].replace(0, np.nan)
    df[new_name] = df[new_name].fillna(fillna_value)
    print(f"  Created ratio feature: '{new_name}'")
    return df


def add_binned_feature(df, col, bins, labels=None, new_name=None):
    """Buckets a continuous column into categorical bins."""
    new_name = new_name or f"{col}_binned"
    df[new_name] = pd.cut(df[col], bins=bins, labels=labels)
    print(f"  Created binned feature: '{new_name}'")
    return df


def add_date_features(df, date_col):
    """Extracts year, month, day, weekday, and is_weekend from a date column."""
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[f"{date_col}_year"] = df[date_col].dt.year
    df[f"{date_col}_month"] = df[date_col].dt.month
    df[f"{date_col}_day"] = df[date_col].dt.day
    df[f"{date_col}_weekday"] = df[date_col].dt.weekday
    df[f"{date_col}_is_weekend"] = df[f"{date_col}_weekday"].isin([5, 6]).astype(int)
    print(f"  Created date features from '{date_col}': year, month, day, weekday, is_weekend")
    return df


def add_interaction_feature(df, col_a, col_b, operation="multiply", new_name=None):
    """Creates an interaction feature between two numeric columns."""
    new_name = new_name or f"{col_a}_{operation}_{col_b}"
    if operation == "multiply":
        df[new_name] = df[col_a] * df[col_b]
    elif operation == "add":
        df[new_name] = df[col_a] + df[col_b]
    elif operation == "subtract":
        df[new_name] = df[col_a] - df[col_b]
    else:
        raise ValueError("operation must be 'multiply', 'add', or 'subtract'")
    print(f"  Created interaction feature: '{new_name}' ({operation})")
    return df


def add_log_transform(df, col, new_name=None):
    """Log1p transform - useful for right-skewed distributions."""
    new_name = new_name or f"{col}_log"
    df[new_name] = np.log1p(df[col].clip(lower=0))
    print(f"  Created log-transformed feature: '{new_name}'")
    return df


def add_group_aggregate_feature(df, group_col, agg_col, agg_func="mean", new_name=None):
    """Adds a feature that is the group-wise aggregate of another column
    (e.g. average price per category)."""
    new_name = new_name or f"{group_col}_{agg_col}_{agg_func}"
    agg_map = df.groupby(group_col)[agg_col].transform(agg_func)
    df[new_name] = agg_map
    print(f"  Created group-aggregate feature: '{new_name}'")
    return df


def add_flag_feature(df, col, condition_func, new_name):
    """Creates a binary flag feature based on a condition function applied to a column."""
    df[new_name] = df[col].apply(condition_func).astype(int)
    print(f"  Created binary flag feature: '{new_name}'")
    return df


# ---------------------------------------------------------------------
# Main entry point — CUSTOMIZE THIS for your actual dataset
# ---------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering for the e-commerce orders dataset.
    Columns: OrderID, Date, CustomerID, Product, Quantity, UnitPrice,
    ShippingAddress, PaymentMethod, OrderStatus, TrackingNumber,
    ItemsInCart, CouponCode, ReferralSource, TotalPrice
    """
    df = df.copy()
    print("\n--- Feature Engineering ---")

    # 1) Date-derived features: year, month, weekday, is_weekend
    #    Useful for spotting seasonal/weekday ordering patterns.
    if "Date" in df.columns:
        df = add_date_features(df, "Date")

    # 2) Order recency: days between this order and the most recent order
    #    in the dataset. A common feature for customer/order-level models.
    if "Date" in df.columns:
        max_date = df["Date"].max()
        df["days_since_order"] = (max_date - df["Date"]).dt.days
        print(f"  Created recency feature: 'days_since_order' (relative to {max_date.date()})")

    # 3) Cart conversion ratio: how much of what was added to the cart
    #    was actually purchased. Low ratio -> high cart abandonment for
    #    that order; useful signal for OrderStatus prediction.
    if {"Quantity", "ItemsInCart"}.issubset(df.columns):
        df = add_ratio_feature(df, "Quantity", "ItemsInCart", new_name="cart_conversion_ratio")

    # 4) Binary coupon-usage flag. Cleaner for models than the raw
    #    coupon code string, and captures "used a promo at all".
    if "CouponCode" in df.columns:
        df = add_flag_feature(
            df, "CouponCode",
            condition_func=lambda x: x != "NoCoupon" and pd.notna(x),
            new_name="used_coupon",
        )

    # 5) Price deviation from the product's average unit price.
    #    Tells you whether this particular sale was priced above or
    #    below the norm for that product category (e.g. dynamic pricing,
    #    regional variation, or a data-entry anomaly).
    if {"Product", "UnitPrice"}.issubset(df.columns):
        df = add_group_aggregate_feature(df, "Product", "UnitPrice", agg_func="mean",
                                          new_name="product_avg_unit_price")
        df["unit_price_deviation"] = df["UnitPrice"] - df["product_avg_unit_price"]
        print("  Created feature: 'unit_price_deviation' (UnitPrice - product's average UnitPrice)")

    # 6) High-value order flag: orders in the top 25% by TotalPrice.
    #    A simple binary target-adjacent feature useful for churn/VIP
    #    customer analysis.
    if "TotalPrice" in df.columns:
        threshold = df["TotalPrice"].quantile(0.75)
        df = add_flag_feature(df, "TotalPrice", lambda x: x >= threshold, new_name="is_high_value_order")

    return df


if __name__ == "__main__":
    from config import RAW_DATA_PATH
    df = pd.read_csv(RAW_DATA_PATH)
    featured = engineer_features(df)
    print("\nNew columns added:")
    print(set(featured.columns) - set(df.columns))
