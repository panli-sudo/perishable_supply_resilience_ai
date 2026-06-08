# Limitations and Future Work

## Limitations

1. **Synthetic data only**  
   The prototype does not include proprietary retail, grocery, pharmaceutical, RFID, or supplier data. Synthetic data makes the experiment reproducible but cannot fully represent real operating conditions.

2. **Simplified network structure**  
   The simulation includes multiple retail nodes and distribution lead-time metadata, but it does not model a full optimization problem across suppliers, distribution centers, regional warehouses, and stores.

3. **Lightweight attention approximation**  
   The improved model uses attention-style feature construction rather than a full neural HA-LSTM or transformer model. This is a deliberate design choice to keep the prototype fast and easy to run.

4. **Simplified perishability model**  
   Inventory ages by daily buckets and expires after a fixed shelf life. Real products can have lot-specific expiration dates, temperature excursions, recalls, rotation rules, and supplier quality constraints.

5. **No production integration**  
   The repository does not connect to real ERP, WMS, POS, RFID, sensor, or procurement systems.

6. **Cost model is illustrative**  
   The cost proxy supports consistent comparison across methods, but it should not be interpreted as a validated financial model.

## Future work

- Validate on public or partner-provided U.S. retail and distribution datasets.
- Add probabilistic demand forecasts and uncertainty-aware inventory rules.
- Extend the simulator to true multi-echelon optimization across distribution centers, regional warehouses, and stores.
- Add lead-time uncertainty, supplier capacity constraints, and transportation disruptions.
- Implement ablation studies for attention features, sensor features, disruption features, and perishability penalties.
- Compare against additional baselines such as exponential smoothing, gradient boosting, and sequence neural networks.
- Add a reinforcement-learning environment where the reward function explicitly balances stockout, waste, holding, and service-level objectives.
