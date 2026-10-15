import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_gru import build_scalers


class GRUTests(unittest.TestCase):
    def test_scaler_uses_training_dates_only(self):
        dates = pd.date_range("2020-01-01", periods=10)
        seq = pd.DataFrame({"sequence_type": "rainfall", "state_normalized": "X", "series_id": "D", "measurement_type": "rainfall", "date": dates, "value": np.arange(10, dtype=float), "observed_mask": 1})
        specs = {("rainfall", "X", "D", "rainfall"): {"usable_for_modeling": True, "date_boundaries": {"train_end": "2020-01-05"}}}
        scalers = build_scalers(seq, specs)
        self.assertEqual(scalers[("rainfall", "X", "D", "rainfall")]["mean"], 2.0)
        self.assertEqual(scalers[("rainfall", "X", "D", "rainfall")]["training_observations"], 5)

    def test_constant_series_scaler_is_safe(self):
        dates = pd.date_range("2020-01-01", periods=5)
        seq = pd.DataFrame({"sequence_type": "rainfall", "state_normalized": "X", "series_id": "D", "measurement_type": "rainfall", "date": dates, "value": 4.0, "observed_mask": 1})
        specs = {("rainfall", "X", "D", "rainfall"): {"usable_for_modeling": True, "date_boundaries": {"train_end": "2020-01-05"}}}
        self.assertEqual(build_scalers(seq, specs)[("rainfall", "X", "D", "rainfall")]["std"], 1.0)

    def test_missing_values_are_not_zero_observations(self):
        dates = pd.date_range("2020-01-01", periods=3)
        seq = pd.DataFrame({"sequence_type": "rainfall", "state_normalized": "X", "series_id": "D", "measurement_type": "rainfall", "date": dates, "value": [2.0, np.nan, 4.0], "observed_mask": [1, 0, 1]})
        specs = {("rainfall", "X", "D", "rainfall"): {"usable_for_modeling": True, "date_boundaries": {"train_end": "2020-01-03"}}}
        scaler=build_scalers(seq, specs)[("rainfall", "X", "D", "rainfall")]
        self.assertEqual(scaler["training_observations"], 2)
        self.assertEqual(seq.loc[1, "observed_mask"], 0)


if __name__ == "__main__": unittest.main()
