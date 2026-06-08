"""Run the complete reproducible experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import MovingAverageForecaster, base_stock_inventory_policy
from src.data_generator import GeneratorConfig, generate_synthetic_supply_chain_data
from src.evaluation import compare_results, forecast_metrics, inventory_metrics
from src.model import AttentionWeightedRidgeForecaster, risk_aware_perishable_policy
from src.preprocessing import add_time_series_features, chronological_split, feature_columns
from src.visualization import plot_forecast_sample, plot_inventory_comparison


def main() -> None:
    output_dir = ROOT / "outputs"
    data_dir = ROOT / "data"
    output_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)

    demand_df, metadata_df = generate_synthetic_supply_chain_data(
        GeneratorConfig(n_days=260, n_stores=7, seed=7), output_dir=data_dir
    )
    features_df = add_time_series_features(demand_df)
    train_df, val_df, test_df = chronological_split(features_df)
    cols = feature_columns(features_df)

    baseline = MovingAverageForecaster(window=14).fit(train_df)
    improved = AttentionWeightedRidgeForecaster(alpha=2.0).fit(pd.concat([train_df, val_df]), cols)

    test_df = test_df.copy()
    test_df["baseline_forecast"] = baseline.predict(test_df)
    test_df["improved_forecast"] = improved.predict(test_df)

    forecast_rows = []
    for method, pred_col in [
        ("moving_average_plus_base_stock", "baseline_forecast"),
        ("attention_ridge_plus_risk_aware_policy", "improved_forecast"),
    ]:
        row = {"method": method}
        row.update(forecast_metrics(test_df["demand"].to_numpy(), test_df[pred_col].to_numpy()))
        forecast_rows.append(row)
    forecast_comparison = compare_results(forecast_rows)

    baseline_sim = base_stock_inventory_policy(test_df, "baseline_forecast", lead_time=2, service_factor=1.15)
    improved_sim = risk_aware_perishable_policy(test_df, "improved_forecast", lead_time=2, shelf_life_days=9)

    inventory_rows = []
    for method, sim in [
        ("moving_average_plus_base_stock", baseline_sim),
        ("attention_ridge_plus_risk_aware_policy", improved_sim),
    ]:
        row = {"method": method}
        row.update(inventory_metrics(sim))
        inventory_rows.append(row)
    inventory_comparison = compare_results(inventory_rows)

    test_df.to_csv(output_dir / "forecast_predictions.csv", index=False)
    forecast_comparison.to_csv(output_dir / "forecast_metrics.csv", index=False)
    inventory_comparison.to_csv(output_dir / "inventory_metrics.csv", index=False)
    baseline_sim.to_csv(output_dir / "baseline_inventory_simulation.csv", index=False)
    improved_sim.to_csv(output_dir / "improved_inventory_simulation.csv", index=False)
    metadata_df.to_csv(output_dir / "network_metadata.csv", index=False)

    plot_forecast_sample(test_df, output_dir / "forecast_comparison.png")
    plot_inventory_comparison(inventory_comparison, output_dir / "inventory_comparison.png")

    print("\nForecast metrics:")
    print(forecast_comparison.round(3).to_string(index=False))
    print("\nInventory metrics:")
    print(inventory_comparison.round(3).to_string(index=False))
    print(f"\nOutputs written to: {output_dir}")


if __name__ == "__main__":
    main()
