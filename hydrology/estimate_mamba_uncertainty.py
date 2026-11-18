"""Estimate validation-residual prediction intervals for existing Mamba forecasts.

This script never trains or changes a Mamba model. Validation windows are replayed
only to estimate residual distributions; saved test predictions are evaluated
without using test residuals to construct intervals.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mamba_model import MambaForecaster  # noqa: E402
from prepare import load_config  # noqa: E402
from run_gru import build_samples, build_scalers  # noqa: E402


TASKS = {
    "rainfall": ("mamba/rainfall/full", "rainfall"),
    "river_level": ("mamba/river_level/full", "river_level"),
    "odisha_discharge": ("mamba/odisha_discharge/full", "river_discharge"),
}


def load_specs(report: dict[str, Any]) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    specs = {}
    for item in report["forecasting_design"]["rainfall_valid_windows"]:
        specs[("rainfall", item["state_normalized"], item["district_alias_normalized"], "rainfall")] = item
    for item in report["forecasting_design"]["river_valid_windows"]:
        key = (item["measurement_type"], item["state_normalized"], item["station_id"], item["measurement_type"])
        specs[key] = item
    return specs


def decode_mapping(raw: dict[str, int]) -> dict[tuple[str, str, str, str], int]:
    return {tuple(key.split("|")): int(value) for key, value in raw.items()}


def load_model(checkpoint_path: Path) -> tuple[MambaForecaster, dict[str, Any], dict[tuple[str, str, str, str], int]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    mapping = decode_mapping(checkpoint["series_to_index"])
    model = MambaForecaster(len(mapping), int(cfg["horizon_days"]), int(cfg["inner_size"]), int(cfg["state_size"]), int(cfg["embedding_size"]))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, cfg, mapping


def predict_windows(model: MambaForecaster, x: np.ndarray, y: np.ndarray, ids: np.ndarray, metadata: list[dict[str, Any]], scalers: dict[tuple[str, str, str, str], dict[str, float]], batch_size: int = 2048) -> pd.DataFrame:
    predictions = []
    with torch.no_grad():
        outputs = []
        for start in range(0, len(x), batch_size):
            outputs.append(model(torch.from_numpy(x[start:start + batch_size]), torch.from_numpy(ids[start:start + batch_size])).cpu().numpy())
        scaled_pred = np.concatenate(outputs, axis=0) if outputs else np.empty((0, 7), dtype=np.float32)
    for row_index, meta in enumerate(metadata):
        key = (meta["sequence_type"], meta["state_normalized"], meta["series_id"], meta["measurement_type"])
        scaler = scalers[key]
        actual = y[row_index] * scaler["std"] + scaler["mean"]
        predicted = scaled_pred[row_index] * scaler["std"] + scaler["mean"]
        observed_mask = "".join("1" if value > 0.5 else "0" for value in x[row_index, :, 1])
        quality = {
            "input_observed_fraction": float(x[row_index, :, 1].mean()),
            "missing_input_days": int((x[row_index, :, 1] <= 0.5).sum()),
            "complete_input_window": bool((x[row_index, :, 1] > 0.5).all()),
            "observed_mask": observed_mask,
        }
        for step in range(1, 8):
            origin = pd.Timestamp(meta["forecast_origin"])
            predictions.append({**meta, **quality, "forecast_step": step, "target_date": (origin + pd.Timedelta(days=step - 1)).strftime("%Y-%m-%d"), "actual": float(actual[step - 1]), "prediction": float(predicted[step - 1])})
    return pd.DataFrame(predictions)


def residual_statistics(validation: pd.DataFrame) -> pd.DataFrame:
    validation = validation.copy()
    validation["residual"] = validation["actual"] - validation["prediction"]
    group_cols = ["task", "state_normalized", "series_id", "measurement_type", "forecast_step"]
    rows = []
    for key, group in validation.groupby(group_cols, dropna=False):
        residual = group["residual"].to_numpy(float)
        rows.append(dict(zip(group_cols, key), validation_count=len(residual), residual_mean=float(residual.mean()), residual_std=float(residual.std(ddof=1)) if len(residual) > 1 else 0.0, residual_mae=float(np.abs(residual).mean()), residual_rmse=float(np.sqrt(np.mean(residual ** 2))), residual_p05=float(np.quantile(residual, 0.05)), residual_p95=float(np.quantile(residual, 0.95))))
    return pd.DataFrame(rows)


def evaluate_intervals(test: pd.DataFrame, stats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["task", "state_normalized", "series_id", "measurement_type", "forecast_step"]
    merged = test.merge(stats, on=keys, how="left", validate="many_to_one")
    if merged[["residual_p05", "residual_p95"]].isna().any().any():
        raise ValueError("Missing validation residual distribution for test interval")
    merged["interval_lower"] = merged["prediction"] + merged["residual_p05"]
    merged["interval_upper"] = merged["prediction"] + merged["residual_p95"]
    merged["interval_width"] = merged["interval_upper"] - merged["interval_lower"]
    merged["covered"] = merged["actual"].between(merged["interval_lower"], merged["interval_upper"], inclusive="both")
    group_cols = ["task", "state_normalized", "measurement_type", "forecast_step", "complete_input_window"]
    rows = []
    for key, group in merged.groupby(group_cols, dropna=False):
        rows.append(dict(zip(group_cols, key), test_count=len(group), interval_coverage=float(group["covered"].mean()), average_interval_width=float(group["interval_width"].mean()), median_interval_width=float(group["interval_width"].median()), missing_input_windows=int((~group["complete_input_window"]).sum())))
    return merged, pd.DataFrame(rows)


def run_task(task_name: str, sequence_type: str, task_dir: Path, sequences: pd.DataFrame, specs: dict, config: dict, output_root: Path) -> dict[str, Any]:
    checkpoint = task_dir / "mamba_model.pt"
    model, model_config, series_mapping = load_model(checkpoint)
    scalers = build_scalers(sequences, specs)
    # The exported feature task follows the model's sequence type; the output
    # directory keeps the requested state-specific name for Odisha discharge.
    feature_dir = SCRIPT_DIR / "mamba" / "integration_features" / sequence_type
    feature_config_path = feature_dir / "feature_config.json"
    feature_metadata_path = feature_dir / "origin_metadata.csv"
    feature_array_path = feature_dir / "hidden_representations.npy"
    if not (feature_config_path.exists() and feature_metadata_path.exists() and feature_array_path.exists()):
        raise FileNotFoundError(f"Exported integration features missing for {task_name}: {feature_dir}")
    feature_config = json.loads(feature_config_path.read_text(encoding="utf-8"))
    feature_metadata = pd.read_csv(feature_metadata_path, low_memory=False)
    hidden = np.load(feature_array_path, mmap_mode="r")
    if hidden.shape[0] != len(feature_metadata):
        raise ValueError(f"Hidden representation/metadata mismatch for {task_name}")
    task_specs = {key: value for key, value in specs.items() if key[0] == sequence_type and key in series_mapping}
    validation_x, validation_y, validation_ids, validation_meta = build_samples(sequences, task_specs, scalers, sequence_type, "validation", series_mapping, config)
    validation = predict_windows(model, validation_x, validation_y, validation_ids, validation_meta, scalers)
    validation["task"] = task_name
    stats = residual_statistics(validation)

    prediction_path = task_dir / "mamba_predictions.csv"
    test_saved = pd.read_csv(prediction_path, low_memory=False)
    test_saved["task"] = task_name
    test_saved["forecast_step"] = test_saved["forecast_step"].astype(int)
    exact_origins = set(zip(test_saved.sequence_type, test_saved.state_normalized, test_saved.series_id, test_saved.split, test_saved.forecast_origin))
    test_x, test_y, test_ids, test_meta = build_samples(sequences, task_specs, scalers, sequence_type, "test", series_mapping, config, exact_test_origins=exact_origins)
    quality = predict_windows(model, test_x, test_y, test_ids, test_meta, scalers)[["sequence_type", "state_normalized", "series_id", "measurement_type", "split", "forecast_origin", "input_observed_fraction", "missing_input_days", "complete_input_window", "observed_mask"]].drop_duplicates()
    test_saved = test_saved.merge(quality, on=["sequence_type", "state_normalized", "series_id", "measurement_type", "split", "forecast_origin"], how="left", validate="many_to_one")
    if test_saved["complete_input_window"].isna().any():
        raise ValueError(f"Saved test predictions could not be mapped to input quality for {task_name}")
    test_saved["task"] = task_name
    intervals, metrics = evaluate_intervals(test_saved, stats)
    out = output_root / task_name
    # This directory is owned by this uncertainty pipeline; allow a rerun to
    # complete after a partial task failure without touching source artifacts.
    out.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out / "validation_residual_statistics.csv", index=False)
    intervals.to_csv(out / "prediction_intervals.csv", index=False)
    metrics.to_csv(out / "test_interval_metrics.csv", index=False)
    quality.to_csv(out / "uncertainty_metadata.csv", index=False)
    uncertainty_config = {"task": task_name, "sequence_type": sequence_type, "checkpoint": str(checkpoint), "prediction_source": str(prediction_path), "exported_feature_source": {"directory": str(feature_dir), "config": str(feature_config_path), "metadata": str(feature_metadata_path), "array": str(feature_array_path), "feature_shape": list(hidden.shape), "feature_config": feature_config}, "validation_source": "replayed validation windows using existing checkpoint; no validation targets used for model updates", "test_source": "existing saved mamba_predictions.csv; test residuals were not used to construct intervals", "residual_definition": "actual - prediction", "interval_definition": "prediction + validation residual p05/p95", "hidden_feature_uncertainty": {"supported": False, "reason": "Custom Mamba contains no dropout and only one trained checkpoint per task; hidden representations are deterministic", "estimator_trained": False}, "input_quality_fields": ["observed_mask", "input_observed_fraction", "missing_input_days", "complete_input_window"], "model_config": model_config, "validation_rows": int(len(validation)), "test_rows": int(len(intervals)), "state_count": int(intervals.state_normalized.nunique()), "series_count": int(intervals.series_id.nunique())}
    (out / "uncertainty_config.json").write_text(json.dumps(uncertainty_config, indent=2, default=str), encoding="utf-8")
    return {"task": task_name, "validation_rows": len(validation), "test_rows": len(intervals), "interval_metric_rows": len(metrics)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SCRIPT_DIR / "config.yaml")
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "mamba" / "integration_features" / "uncertainty")
    args = parser.parse_args()
    config = load_config(args.config)
    base = (args.config.parent / config["paths"]["output_dir"]).resolve()
    sequences = pd.read_csv(base / "forecasting_sequences.csv", parse_dates=["date"], low_memory=False)
    report = json.loads((base / "data_quality_report.json").read_text(encoding="utf-8"))
    specs = load_specs(report)
    args.output_root.mkdir(parents=True, exist_ok=True)
    results = {}
    for task_name, (relative_dir, sequence_type) in TASKS.items():
        results[task_name] = run_task(task_name, sequence_type, base / relative_dir, sequences, specs, config, args.output_root)
    (args.output_root / "uncertainty_manifest.json").write_text(json.dumps({"method": "validation_empirical_residual_intervals", "tasks": results}, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
