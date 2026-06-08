"""Evaluation metrics for forecast accuracy and inventory outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd


def forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute common forecast metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err) / np.maximum(1.0, y_true)) * 100)
    bias = float(np.mean(y_pred - y_true))
    return {"MAE": mae, "RMSE": rmse, "MAPE_percent": mape, "Bias": bias}


def inventory_metrics(sim_df: pd.DataFrame) -> dict[str, float]:
    """Compute service and cost proxy metrics from a simulated policy."""
    demand = sim_df["demand"].sum()
    stockout_units = sim_df["stockout_units"].sum()
    waste_units = sim_df["waste_units"].sum()
    holding_units = sim_df["ending_inventory"].sum()
    ordering_units = sim_df["order_qty"].sum()
    total_cost = 8.0 * stockout_units + 2.0 * waste_units + 0.04 * holding_units + 0.02 * ordering_units
    return {
        "Stockout_rate_percent": float(stockout_units / max(1, demand) * 100),
        "Fill_rate_percent": float((1 - stockout_units / max(1, demand)) * 100),
        "Waste_rate_percent": float(waste_units / max(1, demand + waste_units) * 100),
        "Average_ending_inventory": float(sim_df["ending_inventory"].mean()),
        "Total_cost_proxy": float(total_cost),
    }


def compare_results(rows: list[dict[str, float]]) -> pd.DataFrame:
    """Create a sorted comparison table."""
    return pd.DataFrame(rows).sort_values("method").reset_index(drop=True)
