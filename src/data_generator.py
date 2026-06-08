"""Synthetic multi-echelon retail demand and inventory data generator.

The generator creates a compact but realistic laptop-sized dataset for a
perishable grocery/pharmacy-like product moving from a distribution center to
several retail nodes. It includes weekly seasonality, promotions, weather-like
stress, abrupt demand shocks, RFID/sensor inventory observations, and shelf-life
parameters. No real customer or company data are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class GeneratorConfig:
    """Configuration for synthetic demand generation."""

    n_days: int = 240
    n_stores: int = 6
    seed: int = 42
    shelf_life_days: int = 9
    dc_lead_time: int = 3
    store_lead_time: int = 2


def _shock_profile(n_days: int, rng: np.random.Generator) -> np.ndarray:
    """Create disruptions such as panic buying or transportation delays."""
    shock = np.zeros(n_days)
    # Two short events, placed away from the first month to allow training lags.
    candidate_starts = np.arange(max(10, n_days // 5), max(11, n_days - max(12, n_days // 8)))
    if len(candidate_starts) == 0:
        return shock
    n_events = min(2, len(candidate_starts))
    for start in rng.choice(candidate_starts, size=n_events, replace=False):
        length = int(rng.integers(5, max(6, min(18, n_days // 4))))
        magnitude = rng.uniform(0.35, 0.80)
        decay = np.exp(-np.arange(length) / rng.uniform(4.0, 8.0))
        shock[start : min(n_days, start + length)] += magnitude * decay[: max(0, min(n_days, start + length) - start)]
    return shock


def generate_synthetic_supply_chain_data(
    config: GeneratorConfig, output_dir: str | Path | None = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic store-day demand records and network metadata.

    Parameters
    ----------
    config:
        Generator settings.
    output_dir:
        Optional directory where CSV files are written.

    Returns
    -------
    demand_df, metadata_df:
        Demand records and static store/network metadata.
    """
    rng = np.random.default_rng(config.seed)
    dates = pd.date_range("2024-01-01", periods=config.n_days, freq="D")
    global_shock = _shock_profile(config.n_days, rng)

    metadata_rows = []
    rows = []
    for store_id in range(config.n_stores):
        base = rng.uniform(45, 105)
        volatility = rng.uniform(0.08, 0.18)
        service_priority = rng.choice([1.0, 1.15, 1.30], p=[0.55, 0.30, 0.15])
        local_sensitivity = rng.uniform(0.7, 1.4)
        promo_lift = rng.uniform(0.18, 0.42)
        metadata_rows.append(
            {
                "store_id": f"S{store_id:02d}",
                "region": rng.choice(["West", "Midwest", "South", "Northeast"]),
                "service_priority": service_priority,
                "shelf_life_days": config.shelf_life_days,
                "store_lead_time": config.store_lead_time,
                "dc_lead_time": config.dc_lead_time,
            }
        )
        promo_days = rng.choice(config.n_days, size=max(8, config.n_days // 12), replace=False)
        promo = np.zeros(config.n_days)
        promo[promo_days] = 1
        promo = pd.Series(promo).rolling(3, min_periods=1).max().to_numpy()

        for t, date in enumerate(dates):
            dow = date.dayofweek
            annual = np.sin(2 * np.pi * t / 365.0)
            weekly = 0.16 * np.sin(2 * np.pi * dow / 7.0) + (0.10 if dow in [5, 6] else 0)
            weather_stress = max(0, rng.normal(0.0, 0.18)) if rng.random() < 0.14 else 0.0
            disruption = local_sensitivity * global_shock[t]
            mean_demand = base * (1 + weekly + 0.10 * annual + promo_lift * promo[t] + disruption + 0.10 * weather_stress)
            mean_demand = max(5.0, mean_demand)
            demand = rng.poisson(mean_demand * rng.lognormal(mean=0, sigma=volatility))
            # Sensor/RFID signals are intentionally noisy but useful.
            rfid_count_signal = max(0, demand + rng.normal(0, 0.10 * mean_demand))
            connected_sensor_index = np.clip(0.55 * promo[t] + 0.65 * weather_stress + disruption + rng.normal(0, 0.08), 0, 2.5)
            rows.append(
                {
                    "date": date,
                    "store_id": f"S{store_id:02d}",
                    "demand": int(demand),
                    "promotion": int(promo[t]),
                    "day_of_week": dow,
                    "month": date.month,
                    "weather_stress": float(weather_stress),
                    "shock_intensity": float(disruption),
                    "rfid_count_signal": float(rfid_count_signal),
                    "connected_sensor_index": float(connected_sensor_index),
                    "service_priority": float(service_priority),
                }
            )

    demand_df = pd.DataFrame(rows)
    metadata_df = pd.DataFrame(metadata_rows)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        demand_df.to_csv(out / "synthetic_demand.csv", index=False)
        metadata_df.to_csv(out / "network_metadata.csv", index=False)

    return demand_df, metadata_df


if __name__ == "__main__":
    generate_synthetic_supply_chain_data(GeneratorConfig(), output_dir="data")
