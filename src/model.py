"""Lightweight improved model: attention-weighted forecasting plus risk-aware replenishment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class AttentionWeightedRidgeForecaster:
    """Forecast demand with interpretable lag-attention features.

    This model is deliberately lightweight. It approximates the intuition behind
    attention-based demand models without requiring TensorFlow or PyTorch. For
    each row, it computes attention weights over lagged demand intervals using
    recency, promotion/shock context, and deviation from recent demand level.
    The weighted context is then used by a regularized regression model.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.pipeline = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
        self.feature_names_: list[str] = []
        self.lag_cols_: list[str] = []

    def _attention_features(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        self.lag_cols_ = [c for c in data.columns if c.startswith("demand_lag_")]
        lag_values = data[self.lag_cols_].to_numpy(dtype=float)
        # Recency prior: shorter lags are normally more relevant.
        lag_numbers = np.array([int(c.split("_")[-1]) for c in self.lag_cols_], dtype=float)
        recency_score = -lag_numbers / lag_numbers.max()
        rolling = data.get("rolling_mean_14", pd.Series(np.nan, index=data.index)).fillna(data[self.lag_cols_].mean(axis=1))
        deviation = -np.abs(lag_values - rolling.to_numpy()[:, None]) / (rolling.to_numpy()[:, None] + 1.0)
        context_boost = 0.20 * data.get("promotion", 0).to_numpy()[:, None] + 0.35 * data.get("shock_intensity", 0).to_numpy()[:, None]
        scores = recency_score[None, :] + deviation + context_boost
        scores = scores - scores.max(axis=1, keepdims=True)
        weights = np.exp(scores)
        weights = weights / weights.sum(axis=1, keepdims=True)
        data["attention_weighted_lag_demand"] = (weights * lag_values).sum(axis=1)
        data["attention_recent_share"] = weights[:, : min(3, weights.shape[1])].sum(axis=1)
        data["attention_entropy"] = -(weights * np.log(weights + 1e-9)).sum(axis=1)
        return data

    def fit(self, df: pd.DataFrame, feature_cols: list[str]) -> "AttentionWeightedRidgeForecaster":
        data = self._attention_features(df)
        self.feature_names_ = list(feature_cols) + [
            "attention_weighted_lag_demand",
            "attention_recent_share",
            "attention_entropy",
        ]
        X = data[self.feature_names_]
        y = data["demand"].to_numpy(dtype=float)
        self.pipeline.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        data = self._attention_features(df)
        pred = self.pipeline.predict(data[self.feature_names_])
        return np.maximum(0.0, pred)


def risk_aware_perishable_policy(
    forecast_df: pd.DataFrame,
    forecast_col: str,
    lead_time: int = 2,
    shelf_life_days: int = 9,
    stockout_penalty: float = 5.0,
    waste_penalty: float = 2.0,
) -> pd.DataFrame:
    """Perishability-aware replenishment policy for disruption-prone demand.

    The policy increases coverage during sensed demand shocks but limits orders
    when inventory is aging. It is not claimed to be globally optimal; it is a
    transparent prototype for jointly evaluating forecasts and inventory impact.
    """
    results = []
    for store_id, group in forecast_df.sort_values("date").groupby("store_id"):
        g = group.copy().reset_index(drop=True)
        initial = max(25, int(g[forecast_col].head(7).mean() * (lead_time + 1.5)))
        on_hand = initial
        pipeline: list[tuple[int, int]] = []
        age_buckets = [initial] + [0] * (shelf_life_days - 1)
        recent_error = 0.0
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
            for age in range(len(age_buckets) - 1, -1, -1):
                take = min(age_buckets[age], remaining_to_sell)
                age_buckets[age] -= take
                remaining_to_sell -= take
            on_hand -= sold
            waste = age_buckets[-1]
            on_hand -= waste
            age_buckets = [0] + age_buckets[:-1]

            shock = float(row.get("shock_intensity", 0.0))
            sensor = float(row.get("connected_sensor_index", 0.0))
            priority = float(row.get("service_priority", 1.0))
            aged_inventory = sum(age_buckets[max(0, shelf_life_days - 3) :])
            aging_ratio = aged_inventory / (sum(age_buckets) + 1e-6)
            risk_buffer = 1.00 + 0.25 * priority + 0.40 * min(1.0, shock + sensor / 2.5) + 0.10 * recent_error
            perishability_brake = max(0.65, 1.0 - 0.55 * aging_ratio)
            target = int(max(0, row[forecast_col]) * (lead_time + risk_buffer) * perishability_brake)
            outstanding = sum(q for _, q in pipeline)
            order_qty = max(0, target - on_hand - outstanding)
            if order_qty > 0:
                pipeline.append((idx + lead_time, order_qty))
            recent_error = 0.80 * recent_error + 0.20 * abs(demand - float(row[forecast_col])) / (demand + 1.0)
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
                    "aging_ratio": float(aging_ratio),
                    "risk_buffer": float(risk_buffer),
                }
            )
    return pd.DataFrame(results)
