"""Preprocessing utilities for demand forecasting and inventory simulation."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def add_time_series_features(df: pd.DataFrame, lags: List[int] | None = None) -> pd.DataFrame:
    """Add lag, rolling, calendar, and disruption features per store."""
    if lags is None:
        lags = [1, 2, 3, 7, 14, 28]
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["store_id", "date"]).reset_index(drop=True)

    for lag in lags:
        data[f"demand_lag_{lag}"] = data.groupby("store_id")["demand"].shift(lag)
    for window in [7, 14, 28]:
        data[f"rolling_mean_{window}"] = (
            data.groupby("store_id")["demand"].shift(1).rolling(window).mean().reset_index(level=0, drop=True)
        )
        data[f"rolling_std_{window}"] = (
            data.groupby("store_id")["demand"].shift(1).rolling(window).std().reset_index(level=0, drop=True)
        )

    data["dow_sin"] = np.sin(2 * np.pi * data["day_of_week"] / 7.0)
    data["dow_cos"] = np.cos(2 * np.pi * data["day_of_week"] / 7.0)
    data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12.0)
    data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12.0)
    data = data.dropna().reset_index(drop=True)
    return data


def feature_columns(df: pd.DataFrame) -> List[str]:
    """Return model feature names, excluding identifiers and target."""
    blocked = {"date", "store_id", "demand"}
    return [c for c in df.columns if c not in blocked]


def chronological_split(
    df: pd.DataFrame, train_fraction: float = 0.70, validation_fraction: float = 0.10
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by date to avoid leakage from future observations."""
    dates = np.array(sorted(pd.to_datetime(df["date"]).unique()))
    train_cut = dates[int(len(dates) * train_fraction)]
    val_cut = dates[int(len(dates) * (train_fraction + validation_fraction))]
    train = df[pd.to_datetime(df["date"]) < train_cut].copy()
    val = df[(pd.to_datetime(df["date"]) >= train_cut) & (pd.to_datetime(df["date"]) < val_cut)].copy()
    test = df[pd.to_datetime(df["date"]) >= val_cut].copy()
    return train, val, test
