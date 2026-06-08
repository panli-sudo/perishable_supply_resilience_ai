# Methodology

## 1. Problem formulation

The prototype evaluates a joint forecasting and replenishment workflow for perishable products in a disruption-prone retail network. The decision context is a simplified multi-echelon network: a distribution center supplies several retail stores, and stores must replenish inventory before demand is observed while considering lead time and expiration risk.

The task is deliberately narrow: predict store-level daily demand and use those forecasts inside an inventory simulation. The key evaluation question is not only whether forecast error decreases, but whether downstream operational outcomes improve.

## 2. Synthetic data design

The dataset is synthetic so that the repository is self-contained and reproducible. Each store-day record includes:

- demand units;
- promotion indicators;
- calendar features;
- weather-like stress;
- disruption shock intensity;
- noisy RFID count signal;
- connected sensor index;
- service priority;
- shelf-life and lead-time metadata.

Demand is generated from a combination of base demand, weekly seasonality, annual seasonality, promotions, random local volatility, and abrupt demand shocks. The shock profile approximates short disruptions such as panic buying, transportation issues, or regional demand surges.

## 3. Baseline method

The baseline method reflects a simple operational workflow:

1. Forecast demand using a moving average over recent lag values.
2. Apply a base-stock policy that orders up to a fixed coverage target.
3. Simulate stockouts, ending inventory, replenishment orders, and expiration waste.

This is intentionally transparent and easy to inspect.

## 4. Improved method

The improved method uses a lightweight attention-inspired forecaster plus a risk-aware perishable replenishment rule.

### Attention-weighted forecaster

The forecasting model avoids heavy deep-learning frameworks so that the repository can run quickly on a laptop. It computes attention-style weights over lagged demand intervals using:

- recency of the lag;
- deviation from recent rolling demand;
- promotion context;
- disruption and sensor context.

The weighted historical demand, recent-attention share, and attention entropy are used as additional features in a Ridge regression pipeline. This design mirrors the interpretability motivation of attention-based sequence modeling while remaining compact and reproducible.

### Risk-aware perishable policy

The improved replenishment policy uses forecast demand plus contextual risk signals. It increases coverage when disruption and sensor indicators suggest higher demand risk, but it reduces replenishment pressure when a large share of inventory is near expiration. This introduces a simplified version of the tradeoff between stockout prevention and waste control.

## 5. Evaluation metrics

Forecast metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- Bias

Inventory metrics:

- Stockout rate
- Fill rate
- Waste rate
- Average ending inventory
- Total cost proxy

The total cost proxy combines penalties for stockout units, waste units, holding inventory, and ordering volume. It is not a financial claim; it is a consistent scoring function for comparing policies.

## 6. Reproducible experiment

The command below runs the entire workflow:

```bash
python experiments/run_experiment.py
```

The script generates data, builds features, trains the baseline and improved methods, simulates inventory outcomes, writes CSV outputs, and creates comparison plots.
