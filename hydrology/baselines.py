"""Persistence baseline for the prepared daily hydrological sequences."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from prepare import enumerate_valid_windows, load_config


def last_observation_before(series: pd.Series, origin: pd.Timestamp, max_staleness_days: int) -> tuple[pd.Timestamp, float] | None:
    history = series.loc[series.index < origin].dropna()
    if history.empty:
        return None
    timestamp = history.index.max()
    if (origin - timestamp).days > max_staleness_days:
        return None
    return timestamp, float(history.loc[timestamp])


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    errors = predicted - actual
    return float(np.abs(errors).mean()), float(np.sqrt(np.square(errors).mean()))


def run_baseline(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    output_dir = (config_path.parent / config["paths"]["output_dir"]).resolve()
    sequence_path = output_dir / "forecasting_sequences.csv"
    report_path = output_dir / "data_quality_report.json"
    sequences = pd.read_csv(sequence_path, parse_dates=["date"], low_memory=False)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    specs = {}
    for item in report["forecasting_design"]["rainfall_valid_windows"]:
        specs[("rainfall", item["state_normalized"], item["district_alias_normalized"], "rainfall")] = item
    for item in report["forecasting_design"]["river_valid_windows"]:
        specs[(item["measurement_type"], item["state_normalized"], item["station_id"], item["measurement_type"])] = item
    max_stale = config["forecasting"]["maximum_observation_staleness_days"]
    rows, excluded = [], {"unsuitable_series": 0, "stale_or_missing_history": 0, "missing_targets": 0}
    unsuitable = []
    excluded_by_group: dict[tuple[str, str], dict[str, int]] = {}
    horizon = config["forecasting"]["horizon_days"]

    def add_excluded(state: str, measurement_type: str, forecasts: int, reason: str) -> None:
        item = excluded_by_group.setdefault((state, measurement_type), {"excluded_forecasts": 0, "excluded_target_values": 0})
        item["excluded_forecasts"] += forecasts
        item["excluded_target_values"] += forecasts * horizon
    for (sequence_type, state, series_id, measurement_type), group in sequences.groupby(["sequence_type", "state_normalized", "series_id", "measurement_type"], dropna=False):
        spec = specs.get((sequence_type, state, series_id, measurement_type))
        if spec is None:
            continue
        if not spec["usable_for_modeling"]:
            excluded["unsuitable_series"] += 1
            add_excluded(state, measurement_type, spec["total_valid_windows"], "unsuitable_series")
            unsuitable.append({"state": state, "series_id": series_id, "measurement_type": measurement_type, "reasons": spec["insufficient_window_reasons"]})
            continue
        indexed = group.set_index("date").sort_index()
        values = indexed["value"].where(indexed["observed_mask"].eq(1))
        records = enumerate_valid_windows(values.notna(), config)
        calendar = pd.date_range(values.index.min(), values.index.max(), freq="D")
        values = values.reindex(calendar)
        array = values.to_numpy(dtype=float)
        observed_indices = np.where(~np.isnan(array), np.arange(len(array)), -1)
        last_observed_indices = np.maximum.accumulate(observed_indices)
        start_date = calendar[0]
        for record in records:
            target_index = (record["target_start"] - start_date).days
            actual = array[target_index : target_index + 7]
            if np.isnan(actual).any():
                excluded["missing_targets"] += 1
                add_excluded(state, measurement_type, 1, "missing_targets")
                continue
            previous_index = last_observed_indices[target_index - 1] if target_index else -1
            if previous_index < 0 or target_index - previous_index > max_stale:
                excluded["stale_or_missing_history"] += 1
                add_excluded(state, measurement_type, 1, "stale_or_missing_history")
                continue
            timestamp, value = calendar[previous_index], float(array[previous_index])
            rows.append({"sequence_type": sequence_type, "state_normalized": state, "series_id": series_id, "measurement_type": measurement_type, "split": record["split"], "forecast_origin": record["target_start"].strftime("%Y-%m-%d"), "last_observation_date": timestamp.strftime("%Y-%m-%d"), "staleness_days": (record["target_start"] - timestamp).days, **{f"actual_day_{i+1}": float(actual[i]) for i in range(7)}, **{f"prediction_day_{i+1}": value for i in range(7)}})
    predictions = pd.DataFrame(rows)
    predictions_path = output_dir / "persistence_predictions.csv"
    predictions.to_csv(predictions_path, index=False)
    metric_rows = []
    if not predictions.empty:
        group_columns = ["state_normalized", "measurement_type"]
        for keys, group in predictions.groupby(group_columns, dropna=False):
            state, measurement_type = keys
            for step in range(1, 8):
                actual = group[f"actual_day_{step}"].to_numpy(float)
                predicted = group[f"prediction_day_{step}"].to_numpy(float)
                mae, rmse = _metrics(actual, predicted)
                excluded_item = excluded_by_group.get((state, measurement_type), {"excluded_forecasts": 0, "excluded_target_values": 0})
                metric_rows.append({"state_normalized": state, "measurement_type": measurement_type, "forecast_step": f"day_{step}", "evaluated_forecasts": len(group), "excluded_forecasts": excluded_item["excluded_forecasts"], "excluded_target_values": excluded_item["excluded_target_values"], "mae": mae, "rmse": rmse})
            actual = group[[f"actual_day_{step}" for step in range(1, 8)]].to_numpy(float).ravel()
            predicted = group[[f"prediction_day_{step}" for step in range(1, 8)]].to_numpy(float).ravel()
            mae, rmse = _metrics(actual, predicted)
            excluded_item = excluded_by_group.get((state, measurement_type), {"excluded_forecasts": 0, "excluded_target_values": 0})
            metric_rows.append({"state_normalized": state, "measurement_type": measurement_type, "forecast_step": "overall", "evaluated_forecasts": len(group) * 7, "excluded_forecasts": excluded_item["excluded_forecasts"], "excluded_target_values": excluded_item["excluded_target_values"], "mae": mae, "rmse": rmse})
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output_dir / "persistence_metrics.csv", index=False)
    result = {"baseline": "persistence", "definition": "repeat last genuinely observed value before each origin", "maximum_observation_staleness_days": max_stale, "predictions_file": str(predictions_path), "metrics_file": str(output_dir / "persistence_metrics.csv"), "evaluated_forecasts": int(len(predictions)), "evaluated_target_values": int(len(predictions) * horizon), "excluded": excluded, "excluded_target_values": int(sum(item["excluded_target_values"] for item in excluded_by_group.values())), "excluded_by_group": {f"{state}|{measurement_type}": values for (state, measurement_type), values in excluded_by_group.items()}, "excluded_series": unsuitable, "metrics": metric_rows}
    (output_dir / "persistence_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    result = run_baseline(args.config)
    print(json.dumps({"evaluated_forecasts": result["evaluated_forecasts"], "excluded": result["excluded"], "metrics_file": result["metrics_file"]}, indent=2))


if __name__ == "__main__":
    main()
