"""Basic smoke tests for the research prototype."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_generator import GeneratorConfig, generate_synthetic_supply_chain_data
from src.preprocessing import add_time_series_features, chronological_split, feature_columns
from src.baseline import MovingAverageForecaster
from src.model import AttentionWeightedRidgeForecaster


def test_data_generation_shape():
    demand, meta = generate_synthetic_supply_chain_data(GeneratorConfig(n_days=80, n_stores=3, seed=1))
    assert len(demand) == 240
    assert meta["store_id"].nunique() == 3
    assert {"demand", "promotion", "shock_intensity", "rfid_count_signal"}.issubset(demand.columns)


def test_models_predict_non_negative():
    demand, _ = generate_synthetic_supply_chain_data(GeneratorConfig(n_days=100, n_stores=3, seed=2))
    features = add_time_series_features(demand)
    train, _, test = chronological_split(features, train_fraction=0.65, validation_fraction=0.10)
    cols = feature_columns(features)
    baseline_pred = MovingAverageForecaster().fit(train).predict(test)
    improved_pred = AttentionWeightedRidgeForecaster().fit(train, cols).predict(test)
    assert (baseline_pred >= 0).all()
    assert (improved_pred >= 0).all()
    assert len(improved_pred) == len(test)
