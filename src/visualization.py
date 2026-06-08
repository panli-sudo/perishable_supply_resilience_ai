"""Visualization helpers for experiment output."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_forecast_sample(df: pd.DataFrame, output_path: str | Path, store_id: str | None = None) -> None:
    """Plot actual demand and model forecasts for one store."""
    data = df.copy()
    if store_id is None:
        store_id = sorted(data["store_id"].unique())[0]
    data = data[data["store_id"] == store_id].sort_values("date")
    plt.figure(figsize=(10, 5))
    plt.plot(pd.to_datetime(data["date"]), data["demand"], label="Actual demand")
    plt.plot(pd.to_datetime(data["date"]), data["baseline_forecast"], label="Moving-average baseline")
    plt.plot(pd.to_datetime(data["date"]), data["improved_forecast"], label="Attention-weighted model")
    plt.title(f"Demand forecast comparison for {store_id}")
    plt.xlabel("Date")
    plt.ylabel("Units")
    plt.legend()
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=140)
    plt.close()


def plot_inventory_comparison(metrics_df: pd.DataFrame, output_path: str | Path) -> None:
    """Plot selected inventory performance metrics."""
    selected = metrics_df[["method", "Stockout_rate_percent", "Waste_rate_percent", "Total_cost_proxy"]].copy()
    selected = selected.set_index("method")
    ax = selected.plot(kind="bar", figsize=(9, 5))
    ax.set_title("Inventory outcome comparison")
    ax.set_ylabel("Metric value")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=140)
    plt.close()
