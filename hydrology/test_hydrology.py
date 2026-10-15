import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from baselines import last_observation_before
from prepare import enumerate_valid_windows


def config():
    return {"forecasting": {"input_window_days": 3, "horizon_days": 2, "minimum_input_completeness": 1.0, "minimum_target_completeness": 1.0, "split_fractions": {"train": 0.6, "validation": 0.2, "test": 0.2}}}


class HydrologyTests(unittest.TestCase):
    def test_complete_target_intervals_are_disjoint(self):
        index = pd.date_range("2020-01-01", periods=30, freq="D")
        records = enumerate_valid_windows(pd.Series(True, index=index), config())
        target_dates = {split: set() for split in ("train", "validation", "test")}
        for record in records:
            target_dates[record["split"]].update(pd.date_range(record["target_start"], record["target_end"]))
        self.assertTrue(target_dates["train"].isdisjoint(target_dates["validation"]))
        self.assertTrue(target_dates["validation"].isdisjoint(target_dates["test"]))

    def test_missing_target_day_invalidates_window(self):
        index = pd.date_range("2020-01-01", periods=30, freq="D")
        observed = pd.Series(True, index=index)
        observed.loc["2020-01-10"] = False
        records = enumerate_valid_windows(observed, config())
        self.assertFalse(any(record["target_start"] <= pd.Timestamp("2020-01-10") <= record["target_end"] for record in records))

    def test_stale_observation_is_unavailable(self):
        series = pd.Series([2.0], index=pd.to_datetime(["2020-01-01"]))
        self.assertIsNone(last_observation_before(series, pd.Timestamp("2020-01-05"), 3))
        self.assertEqual(last_observation_before(series, pd.Timestamp("2020-01-04"), 3)[1], 2.0)

    def test_target_horizon_is_exactly_seven_in_production_config(self):
        import yaml
        production = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())
        self.assertEqual(production["forecasting"]["horizon_days"], 7)


if __name__ == "__main__":
    unittest.main()
