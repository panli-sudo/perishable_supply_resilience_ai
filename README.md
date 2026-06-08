# Perishable Supply Resilience AI

## Project overview

This repository is a focused research prototype for **joint demand forecasting and perishable inventory replenishment under disruption-prone retail supply-chain conditions**. It creates a synthetic multi-echelon retail network, forecasts store-level demand, and evaluates how forecast quality changes downstream inventory outcomes such as stockout rate, waste rate, ending inventory, and total cost proxy.

The prototype is intentionally small enough to run on a laptop in a few minutes while still reflecting a serious applied analytics workflow: data generation, preprocessing, baseline modeling, improved modeling, inventory simulation, evaluation, visualization, documentation, and tests.

## Research problem

U.S. retail, grocery, and pharmaceutical distribution networks can experience sudden demand shocks caused by promotions, weather events, transportation disruptions, panic buying, or seasonal cycles. Traditional workflows often forecast demand first and then pass forecasts into inventory rules as a separate step. This separation can create costly overstock, waste for perishable goods, or stockouts for essential products.

This repository studies one narrow problem:

> Can a lightweight attention-inspired demand model, combined with a risk-aware perishable replenishment policy, reduce forecast error and improve inventory outcomes compared with a moving-average forecast plus simple base-stock policy?

## Why the topic matters

Reliable inventory planning is important for national supply-chain resilience because essential goods must remain available during disruptions while waste and excess inventory are controlled. Food and pharmaceutical products are especially sensitive because many items have shelf-life constraints. A technical prototype that evaluates both forecast accuracy and operational inventory consequences is more useful than a forecasting-only demonstration.

## Repository structure

```text
perishable_supply_resilience_ai/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
git clone <your-repository-url>
cd perishable_supply_resilience_ai
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full experiment:

```bash
python experiments/run_experiment.py
```

Run basic tests:

```bash
pytest
```

The experiment creates:

```text
data/
  synthetic_demand.csv
  network_metadata.csv
outputs/
  forecast_predictions.csv
  forecast_metrics.csv
  inventory_metrics.csv
  baseline_inventory_simulation.csv
  improved_inventory_simulation.csv
  network_metadata.csv
  forecast_comparison.png
  inventory_comparison.png
```

## Methodology summary

The prototype compares two approaches:

1. **Baseline method**: moving-average demand forecasting with a simple base-stock inventory policy.
2. **Improved method**: an attention-weighted Ridge forecasting model with a risk-aware perishable replenishment policy.

The improved model uses lagged demand, rolling statistics, promotion signals, shock intensity, weather-like stress, and noisy RFID/sensor indicators. Instead of using a heavy deep-learning framework, the model computes interpretable attention-style weights over historical demand intervals and feeds the resulting attention features into a regularized regression model. This keeps the repository lightweight while preserving the core research idea: recent and contextually similar historical intervals should receive greater importance.

The inventory simulation evaluates downstream operational performance. The improved policy increases safety coverage during disruption signals but reduces replenishment pressure when inventory is aging and at risk of expiration.

## Example output

The exact values depend on the random seed and environment, but the output will look similar to:

```text
Forecast metrics:
                              method    MAE   RMSE  MAPE_percent   Bias
 attention_ridge_plus_risk_aware_policy  ...    ...          ...     ...
        moving_average_plus_base_stock   ...    ...          ...     ...

Inventory metrics:
                              method  Stockout_rate_percent  Fill_rate_percent  Waste_rate_percent  Average_ending_inventory  Total_cost_proxy
 attention_ridge_plus_risk_aware_policy                 ...               ...                ...                     ...              ...
        moving_average_plus_base_stock                  ...               ...                ...                     ...              ...
```

## Limitations

This is a research prototype, not a production inventory management system. It uses synthetic data, simplified replenishment logic, simplified lead times, and a compact cost model. It does not include enterprise integration, real RFID streams, supplier constraints, stochastic optimization, or full multi-agent reinforcement learning.

## Future work

Future extensions could include public retail datasets, multi-echelon constraints across distribution centers and stores, probabilistic forecasts, lead-time uncertainty, true reinforcement learning, perishability by lot, supplier capacity limits, and ablation studies that isolate attention, sensor signals, shock features, and inventory reward terms.

## Disclaimer

This repository is a research prototype intended for reproducible experimentation and technical demonstration. It should not be used as-is for real procurement, replenishment, or safety-critical supply-chain decisions.
