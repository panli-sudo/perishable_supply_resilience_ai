"""Baseline demand forecast and inventory replenishment policies."""

from __future__ import annotations

import numpy as np
import pandas as pd


class MovingAverageForecaster:
    """Classical moving-average baseline similar to simple operational planning."""

    def __init__(self, window: int = 14):
        self.window = window
        self.store_means_: dict[str, float] = {}
        self.global_mean_: float = 0.0

    def fit(self, df: pd.DataFrame) -> "MovingAverageForecaster":
        self.global_mean_ = float(df["demand"].mean())
        self.store_means_ = df.groupby("store_id")["demand"].mean().to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        candidates = []
        for _, row in df.iterrows():
            cols = [f"demand_lag_{i}" for i in [1, 2, 3, 7, 14] if f"demand_lag_{i}" in df.columns]
            values = row[cols].dropna().to_numpy(dtype=float)
            if len(values) == 0:
                pred = self.store_means_.get(row["store_id"], self.global_mean_)
            else:
                pred = float(np.mean(values[: self.window]))
            candidates.append(max(0.0, pred))
        return np.array(candidates)


def base_stock_inventory_policy(
    forecast_df: pd.DataFrame,
    forecast_col: str,
    lead_time: int = 2,
    service_factor: float = 1.15,
) -> pd.DataFrame:
    """Simple order-up-to baseline policy.

    Inventory simulation is intentionally compact: each store has on-hand stock,
    outstanding orders, waste from age expiration, and realized stockouts.
    """
    results = []
    for store_id, group in forecast_df.sort_values("date").groupby("store_id"):
        g = group.copy().reset_index(drop=True)
        initial = max(30, int(g[forecast_col].head(7).mean() * (lead_time + 2)))
        on_hand = initial
        pipeline: list[tuple[int, int]] = []
        age_buckets = [initial] + [0] * 8
        for idx, row in g.iterrows():
            arrivals = sum(q for due, q in pipeline if due == idx)
            pipeline = [(due, q) for due, q in pipeline if due > idx]
            if arrivals:
                age_buckets[0] += arrivals
                on_hand += arrivals
            demand = int(row["demand"])
            sold = min(on_hand, demand)
            stockout_units = max(0, demand - on_hand)
            remaining_to_sell = sold
            # FIFO consumption from oldest inventory.
            for age in range(len(age_buckets) - 1, -1, -1):
                take = min(age_buckets[age], remaining_to_sell)
                age_buckets[age] -= take
                remaining_to_sell -= take
            on_hand -= sold
            waste = age_buckets[-1]
            on_hand -= waste
            age_buckets = [0] + age_buckets[:-1]
            target = int(max(0, row[forecast_col]) * (lead_time + service_factor))
            outstanding = sum(q for _, q in pipeline)
            order_qty = max(0, target - on_hand - outstanding)
            if order_qty > 0:
                pipeline.append((idx + lead_time, order_qty))
            results.append(
                {
                    "date": row["date"],
                    "store_id": store_id,
                    "demand": demand,
                    "forecast": float(row[forecast_col]),
                    "sold_units": int(sold),
                    "stockout_units": int(stockout_units),
                    "ending_inventory": int(max(on_hand, 0)),
                    "waste_units": int(max(waste, 0)),
                    "order_qty": int(order_qty),
                }
            )
    return pd.DataFrame(results)
