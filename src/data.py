"""Data loading, feature engineering, and feature scaling.

Design notes:
- The raw "Time" column (seconds elapsed since the first transaction in the
  dataset) is converted into cyclical hour-of-day features (sin/cos), which
  captures the time-of-day pattern relevant to fraud instead of an
  ever-increasing counter that has no meaning beyond a single dataset dump.
- "Amount" is log1p-transformed to reduce the effect of its heavy right skew.
- The scaler is fit once on the training split and reused for validation,
  test, and inference, ensuring consistent preprocessing everywhere.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _engineer_time_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    df = df.copy()
    seconds_in_day = 24 * 60 * 60
    hour_of_day = (df[time_col] % seconds_in_day) / 3600.0
    df["time_sin"] = np.sin(2 * np.pi * hour_of_day / 24)
    df["time_cos"] = np.cos(2 * np.pi * hour_of_day / 24)
    return df.drop(columns=[time_col])


def load_data(
    data_path: str | Path,
    target_col: str = "Class",
    amount_col: str = "Amount",
    time_col: str = "Time",
    drop_cols: Optional[list[str]] = None,
    log_transform_amount: bool = True,
    engineer_time_features: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load a CSV and return (feature_df, X, y). Keeps feature_df so column names
    survive for feature-importance/inspection downstream."""
    df = pd.read_csv(data_path)

    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    if log_transform_amount and amount_col in df.columns:
        df[amount_col] = np.log1p(df[amount_col])

    if engineer_time_features and time_col in df.columns:
        df = _engineer_time_features(df, time_col)

    y = df[target_col].to_numpy()
    feature_df = df.drop(columns=[target_col])
    X = feature_df.to_numpy()

    return feature_df, X, y


def scale_data(X: np.ndarray, scaler: Optional[StandardScaler] = None) -> tuple[np.ndarray, StandardScaler]:
    """Fit-and-transform when scaler is None (training), transform-only otherwise
    (validation/test/inference) — never re-fit on anything but the training split."""
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    return X_scaled, scaler


def class_counts(y: np.ndarray) -> dict:
    return {0: int(np.sum(y == 0)), 1: int(np.sum(y == 1))}
