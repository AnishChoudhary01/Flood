"""Phase 2A.1 uncertainty improvements for the existing Mamba branch.

This pipeline does not retrain Mamba or modify baseline uncertainty outputs.
It replays validation windows, uses the saved test prediction rows for every
method comparison, and writes only to uncertainty_phase2a1/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from estimate_mamba_uncertainty import (  # noqa: E402
    TASKS,
    load_model,
    load_specs,
    predict_windows,
)
from prepare import load_config  # noqa: E402
from run_gru import build_samples, build_scalers  # noqa: E402


NOMINAL_COVERAGE = 0.90
MIN_POOL_COUNT = 30
VALIDATION_FIT_FRACTION = 0.70


def missing_bucket(missing_days: int) -> str:
    if missing_days == 0:
        return "complete"
    if missing_days <= 3:
        return "partial_low"
    return "partial_high"


def chronological_validation_split(validation: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split origins per series in chronological order, never randomly."""
    work = validation.copy()
    work["forecast_origin_dt"] = pd.to_datetime(work["forecast_origin"])
    origin_keys = ["task", "state_normalized", "series_id", "measurement_type"]
    fit_parts, calibration_parts = [], []
    for _, group in work.groupby(origin_keys, dropna=False):
        origins = sorted(group["forecast_origin_dt"].unique())
        cutoff = max(1, min(len(origins) - 1, int(np.floor(len(origins) * VALIDATION_FIT_FRACTION)))) if len(origins) > 1 else 1
        fit_origins = set(origins[:cutoff])
        fit_parts.append(group[group["forecast_origin_dt"].isin(fit_origins)])
        calibration_parts.append(group[~group["forecast_origin_dt"].isin(fit_origins)])
    fit = pd.concat(fit_parts, ignore_index=True) if fit_parts else work.iloc[:0].copy()
    calibration = pd.concat(calibration_parts, ignore_index=True) if calibration_parts else work.iloc[:0].copy()
    return fit.drop(columns=["forecast_origin_dt"]), calibration.drop(columns=["forecast_origin_dt"])


def add_quality_bucket(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["missing_bucket"] = out["missing_input_days"].astype(int).map(missing_bucket)
    out["residual"] = out["actual"] - out["prediction"]
    return out


def candidate_groups(row: pd.Series, bucketed: bool) -> list[tuple[str, tuple[Any, ...]]]:
    base = (row["task"], row["state_normalized"], row["series_id"], row["measurement_type"], int(row["forecast_step"]))
    bucket = row["missing_bucket"]
    candidates = []
    if bucketed:
        candidates.extend([
            ("series_horizon_missingness", base + (bucket,)),
            ("state_horizon_missingness", (base[0], base[1], base[3], base[4], bucket)),
            ("task_horizon_missingness", (base[0], base[3], base[4], bucket)),
        ])
    candidates.extend([
        ("series_horizon", base),
        ("state_horizon", (base[0], base[1], base[3], base[4])),
        ("task_horizon", (base[0], base[3], base[4])),
    ])
    return candidates


def build_pool_tables(fit: pd.DataFrame, calibration: pd.DataFrame) -> tuple[dict[tuple[Any, ...], np.ndarray], dict[tuple[Any, ...], np.ndarray]]:
    fit = add_quality_bucket(fit)
    calibration = add_quality_bucket(calibration)
    def make(frame: pd.DataFrame) -> dict[tuple[Any, ...], np.ndarray]:
        pools = {}
        for _, row in frame.iterrows():
            base = (row["task"], row["state_normalized"], row["series_id"], row["measurement_type"], int(row["forecast_step"]))
            bucket = row["missing_bucket"]
            keys = [
                base + (bucket,),
                (base[0], base[1], base[3], base[4], bucket),
                (base[0], base[3], base[4], bucket),
                base,
                (base[0], base[1], base[3], base[4]),
                (base[0], base[3], base[4]),
            ]
            for key in keys:
                pools.setdefault(key, []).append(float(row["residual"]))
        return {key: np.asarray(values, dtype=float) for key, values in pools.items()}
    return make(fit), make(calibration)


def select_pool(row: pd.Series, pools: dict[tuple[Any, ...], np.ndarray], bucketed: bool) -> tuple[str, np.ndarray]:
    for level, key in candidate_groups(row, bucketed):
        values = pools.get(key)
        if values is not None and len(values) >= MIN_POOL_COUNT:
            return level, values
    for level, key in candidate_groups(row, bucketed):
        values = pools.get(key)
        if values is not None and len(values):
            return f"{level}_below_minimum", values
    raise ValueError(f"No residual pool available for {row.to_dict()}")


def finite_sample_conformal_radius(scores: np.ndarray, coverage: float = NOMINAL_COVERAGE) -> float:
    """Return the finite-sample split-conformal order statistic.

    For alpha = 1 - coverage, use k=ceil((n+1)*(1-alpha)); if k>n,
    the maximum score is used. This is calibration-only; time dependence
    means no formal iid/distribution-free guarantee is claimed.
    """
    if len(scores) == 0:
        raise ValueError("Cannot calibrate with zero scores")
    ordered = np.sort(np.abs(scores.astype(float)))
    k = int(np.ceil((len(ordered) + 1) * coverage))
    return float(ordered[min(k, len(ordered)) - 1])


def apply_empirical(test: pd.DataFrame, fit_pools: dict[tuple[Any, ...], np.ndarray]) -> pd.DataFrame:
    rows = []
    for _, row in test.iterrows():
        level, residuals = select_pool(row, fit_pools, bucketed=True)
        row = row.copy()
        row["method"] = "missingness_conditioned_hierarchical_empirical"
        row["pooling_level"] = level
        row["calibration_count"] = len(residuals)
        row["residual_p05"] = float(np.quantile(residuals, 0.05))
        row["residual_p95"] = float(np.quantile(residuals, 0.95))
        row["interval_lower"] = row["prediction"] + row["residual_p05"]
        row["interval_upper"] = row["prediction"] + row["residual_p95"]
        rows.append(row)
    return pd.DataFrame(rows)


def apply_conformal(test: pd.DataFrame, calibration_pools: dict[tuple[Any, ...], np.ndarray]) -> pd.DataFrame:
    rows = []
    for _, row in test.iterrows():
        level, scores = select_pool(row, calibration_pools, bucketed=True)
        radius = finite_sample_conformal_radius(scores)
        row = row.copy()
        row["method"] = "missingness_conditioned_hierarchical_split_conformal"
        row["pooling_level"] = level
        row["calibration_count"] = len(scores)
        row["conformal_radius"] = radius
        row["interval_lower"] = row["prediction"] - radius
        row["interval_upper"] = row["prediction"] + radius
        rows.append(row)
    return pd.DataFrame(rows)


def metrics(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["interval_width"] = work["interval_upper"] - work["interval_lower"]
    work["covered"] = work["actual"].between(work["interval_lower"], work["interval_upper"], inclusive="both")
    groups = ["method", "task", "state_normalized", "measurement_type", "series_id", "forecast_step", "complete_input_window"]
    rows = []
    for key, group in work.groupby(groups, dropna=False):
        rows.append(dict(zip(groups, key), test_count=len(group), interval_coverage=float(group["covered"].mean()), coverage_error=float(group["covered"].mean() - NOMINAL_COVERAGE), average_interval_width=float(group["interval_width"].mean()), median_interval_width=float(group["interval_width"].median()), mean_missing_input_days=float(group["missing_input_days"].mean()), pooling_levels=";".join(sorted(group["pooling_level"].astype(str).unique()))))
    return pd.DataFrame(rows)


def negative_diagnostics(task_name: str, sequence_type: str, sequences: pd.DataFrame, frames: list[pd.DataFrame]) -> pd.DataFrame:
    source = sequences[sequences["sequence_type"].eq(sequence_type)]
    rows = [{"task": task_name, "scope": "source_sequence_values", "quantity": "value", "negative_count": int((source["value"] < 0).sum()), "total_count": len(source)}]
    for frame in frames:
        for quantity in ("actual", "prediction", "interval_lower", "interval_upper"):
            rows.append({"task": task_name, "scope": frame["method"].iloc[0], "quantity": quantity, "negative_count": int((frame[quantity] < 0).sum()), "total_count": len(frame)})
    return pd.DataFrame(rows)


def run_task(task_name: str, sequence_type: str, task_dir: Path, sequences: pd.DataFrame, specs: dict, config: dict, output_root: Path) -> dict[str, Any]:
    model, model_config, mapping = load_model(task_dir / "mamba_model.pt")
    scalers = build_scalers(sequences, specs)
    task_specs = {key: value for key, value in specs.items() if key[0] == sequence_type and key in mapping}
    vx, vy, vi, vm = build_samples(sequences, task_specs, scalers, sequence_type, "validation", mapping, config)
    validation = predict_windows(model, vx, vy, vi, vm, scalers)
    validation["task"] = task_name
    validation = add_quality_bucket(validation)
    fit, calibration = chronological_validation_split(validation)

    prediction_path = task_dir / "mamba_predictions.csv"
    test = pd.read_csv(prediction_path, low_memory=False)
    test["task"] = task_name
    test["forecast_step"] = test["forecast_step"].astype(int)
    exact_origins = set(zip(test.sequence_type, test.state_normalized, test.series_id, test.split, test.forecast_origin))
    tx, ty, ti, tm = build_samples(sequences, task_specs, scalers, sequence_type, "test", mapping, config, exact_test_origins=exact_origins)
    quality_cols = ["sequence_type", "state_normalized", "series_id", "measurement_type", "split", "forecast_origin", "input_observed_fraction", "missing_input_days", "complete_input_window", "observed_mask"]
    quality = predict_windows(model, tx, ty, ti, tm, scalers)[quality_cols].drop_duplicates()
    test = test.merge(quality, on=["sequence_type", "state_normalized", "series_id", "measurement_type", "split", "forecast_origin"], how="left", validate="many_to_one")
    if test["complete_input_window"].isna().any():
        raise ValueError(f"Test quality mapping failed for {task_name}")
    test = add_quality_bucket(test)
    fit_pools, calibration_pools = build_pool_tables(fit, calibration)
    empirical = apply_empirical(test, fit_pools)
    conformal = apply_conformal(test, calibration_pools)
    baseline_path = SCRIPT_DIR / "mamba" / "integration_features" / "uncertainty" / task_name / "prediction_intervals.csv"
    baseline = pd.read_csv(baseline_path, low_memory=False)
    baseline["method"] = "baseline_empirical_validation_series_horizon"
    baseline["pooling_level"] = "baseline_series_horizon"
    comparison_keys = ["sequence_type", "state_normalized", "series_id", "measurement_type", "split", "forecast_origin", "forecast_step"]
    test_key_set = set(map(tuple, test[comparison_keys].astype(str).to_numpy()))
    baseline_key_set = set(map(tuple, baseline[comparison_keys].astype(str).to_numpy()))
    if len(baseline) != len(test) or test_key_set != baseline_key_set:
        raise ValueError(f"Baseline and improved test row counts differ for {task_name}")
    out = output_root / task_name
    out.mkdir(parents=True, exist_ok=True)
    empirical.to_csv(out / "conditional_prediction_intervals.csv", index=False)
    conformal.to_csv(out / "conformal_prediction_intervals.csv", index=False)
    comparison_metrics = pd.concat([metrics(baseline), metrics(empirical), metrics(conformal)], ignore_index=True)
    comparison_metrics.to_csv(out / "method_comparison_metrics.csv", index=False)
    comparison_metrics.query("complete_input_window == False").to_csv(out / "missingness_metrics.csv", index=False)
    quality.to_csv(out / "uncertainty_metadata.csv", index=False)
    negative_diagnostics(task_name, sequence_type, sequences, [baseline, empirical, conformal]).to_csv(out / "negative_interval_diagnostics.csv", index=False)
    pooling_rows = []
    for method_frame in (empirical, conformal):
        pooling_rows.append(method_frame[["method", "task", "state_normalized", "series_id", "forecast_step", "missing_bucket", "pooling_level", "calibration_count"]])
    pd.concat(pooling_rows, ignore_index=True).drop_duplicates().to_csv(out / "residual_pooling_statistics.csv", index=False)
    metadata = {"task": task_name, "sequence_type": sequence_type, "checkpoint": str(task_dir / "mamba_model.pt"), "baseline_output": str(SCRIPT_DIR / "mamba" / "integration_features" / "uncertainty" / task_name), "prediction_source": str(prediction_path), "comparison_test_rows": len(test), "validation_rows": len(validation), "validation_fit_rows": len(fit), "validation_calibration_rows": len(calibration), "validation_fit_fraction": VALIDATION_FIT_FRACTION, "nominal_coverage": NOMINAL_COVERAGE, "minimum_pool_count": MIN_POOL_COUNT, "methods": ["baseline_empirical_validation_series_horizon", "missingness_conditioned_hierarchical_empirical", "missingness_conditioned_hierarchical_split_conformal"], "conformal_rule": "k=ceil((n+1)*0.90), radius=sorted(abs(calibration residual))[k-1], capped at n", "temporal_dependence_note": "Validation origins are chronological and overlapping time-series observations mean no formal iid/distribution-free conformal guarantee is claimed.", "negative_interval_policy": "No clipping of predictions or interval bounds.", "model_config": model_config}
    (out / "phase2a1_config.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return {"task": task_name, "test_rows": len(test), "fit_rows": len(fit), "calibration_rows": len(calibration)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SCRIPT_DIR / "config.yaml")
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "mamba" / "integration_features" / "uncertainty_phase2a1")
    args = parser.parse_args()
    cfg = load_config(args.config)
    base = (args.config.parent / cfg["paths"]["output_dir"]).resolve()
    sequences = pd.read_csv(base / "forecasting_sequences.csv", parse_dates=["date"], low_memory=False)
    specs = load_specs(json.loads((base / "data_quality_report.json").read_text(encoding="utf-8")))
    args.output_root.mkdir(parents=True, exist_ok=True)
    results = {}
    for task_name, (relative_dir, sequence_type) in TASKS.items():
        results[task_name] = run_task(task_name, sequence_type, base / relative_dir, sequences, specs, cfg, args.output_root)
    (args.output_root / "phase2a1_manifest.json").write_text(json.dumps({"tasks": results, "baseline_preserved": True}, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
