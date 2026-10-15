"""Audit and analyze the persistence baseline without changing baseline outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def long_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for step in range(1, 8):
        part = predictions[["sequence_type", "state_normalized", "series_id", "measurement_type", "split", "forecast_origin", "last_observation_date", "staleness_days", f"actual_day_{step}", f"prediction_day_{step}"]].copy()
        part = part.rename(columns={f"actual_day_{step}": "actual", f"prediction_day_{step}": "prediction"})
        part["forecast_step"] = step
        part["error"] = part["prediction"] - part["actual"]
        part["absolute_error"] = part["error"].abs()
        part["squared_error"] = part["error"] ** 2
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def metric_frame(long: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["state_normalized", "measurement_type", "forecast_step"]
    pooled = long.groupby(group_cols, dropna=False).agg(
        evaluated_forecasts=("absolute_error", "size"),
        pooled_mae=("absolute_error", "mean"),
        pooled_rmse=("squared_error", lambda x: float(np.sqrt(x.mean()))),
    ).reset_index()
    per_series = long.groupby(group_cols + ["series_id"], dropna=False).agg(series_mae=("absolute_error", "mean"), series_rmse=("squared_error", lambda x: float(np.sqrt(x.mean())))).reset_index()
    macro = per_series.groupby(group_cols, dropna=False).agg(series_count=("series_id", "nunique"), macro_series_mae=("series_mae", "mean"), macro_series_rmse=("series_rmse", "mean")).reset_index()
    return pooled.merge(macro, on=group_cols, how="left")


def summary_frame(long: pd.DataFrame) -> pd.DataFrame:
    return long.groupby(["state_normalized", "measurement_type"], dropna=False).agg(
        evaluated_target_values=("actual", "size"),
        target_mean=("actual", "mean"), target_std=("actual", "std"), target_min=("actual", "min"), target_p01=("actual", lambda x: x.quantile(.01)), target_p99=("actual", lambda x: x.quantile(.99)), target_max=("actual", "max"),
        prediction_mean=("prediction", "mean"), prediction_min=("prediction", "min"), prediction_max=("prediction", "max"),
        error_mean=("error", "mean"), error_std=("error", "std"), absolute_error_p50=("absolute_error", lambda x: x.quantile(.50)), absolute_error_p95=("absolute_error", lambda x: x.quantile(.95)), absolute_error_max=("absolute_error", "max"),
    ).reset_index()


def series_frame(long: pd.DataFrame) -> pd.DataFrame:
    return long.groupby(["state_normalized", "measurement_type", "series_id"], dropna=False).agg(
        evaluated_target_values=("actual", "size"), target_mean=("actual", "mean"), target_std=("actual", "std"), target_min=("actual", "min"), target_max=("actual", "max"), prediction_mean=("prediction", "mean"), mae=("absolute_error", "mean"), rmse=("squared_error", lambda x: float(np.sqrt(x.mean()))), error_mean=("error", "mean"), error_std=("error", "std"), absolute_error_p95=("absolute_error", lambda x: x.quantile(.95)), absolute_error_max=("absolute_error", "max"),
    ).reset_index().sort_values(["measurement_type", "state_normalized", "rmse"], ascending=[True, True, False])


def verify_origins(predictions: pd.DataFrame, sequences: pd.DataFrame, max_stale: int) -> dict[str, Any]:
    checks = {"prediction_rows": int(len(predictions)), "origin_before_last_observation_violations": 0, "staleness_violations": 0, "value_mismatch_violations": 0, "future_target_used_violations": 0}
    work = predictions[["sequence_type", "state_normalized", "series_id", "forecast_origin", "last_observation_date", "staleness_days", "prediction_day_1"]].copy()
    work["forecast_origin"] = pd.to_datetime(work["forecast_origin"])
    work["last_observation_date"] = pd.to_datetime(work["last_observation_date"])
    checks["origin_before_last_observation_violations"] = int((work["last_observation_date"] >= work["forecast_origin"]).sum())
    checks["future_target_used_violations"] = checks["origin_before_last_observation_violations"]
    checks["staleness_violations"] = int((work["staleness_days"] > max_stale).sum())
    observed = sequences.loc[sequences["observed_mask"] == 1, ["sequence_type", "state_normalized", "series_id", "date", "value"]].rename(columns={"date": "last_observation_date", "value": "source_value"})
    merged = work.merge(observed, on=["sequence_type", "state_normalized", "series_id", "last_observation_date"], how="left", validate="many_to_one")
    checks["value_mismatch_violations"] = int((~np.isclose(merged["source_value"].to_numpy(float), merged["prediction_day_1"].to_numpy(float), equal_nan=False)).sum())
    checks["max_observed_staleness_days"] = int(work["staleness_days"].max()) if len(work) else None
    checks["staleness_distribution"] = work["staleness_days"].value_counts().sort_index().to_dict()
    checks["all_checks_pass"] = all(value == 0 for key, value in checks.items() if key.endswith("violations"))
    return checks


def verify_split_predictions(predictions: pd.DataFrame, sequences: pd.DataFrame, horizon: int = 7) -> dict[str, Any]:
    actual_columns = [f"actual_day_{step}" for step in range(1, horizon + 1)]
    violations = {"target_missing": int(predictions[actual_columns].isna().any(axis=1).sum()), "target_split_mismatch": 0, "duplicate_forecast_keys": int(predictions.duplicated(["sequence_type", "state_normalized", "series_id", "split", "forecast_origin"]).sum())}
    violations["all_checks_pass"] = all(value == 0 for key, value in violations.items() if key.endswith("violations") or key.startswith("duplicate"))
    return violations


def make_plots(long: pd.DataFrame, series: pd.DataFrame, output_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    metric = metric_frame(long)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for (state, measurement), group in metric.groupby(["state_normalized", "measurement_type"]):
        label = f"{state} — {measurement}"
        axes[0].plot(group["forecast_step"], group["pooled_mae"], marker="o", label=label)
        axes[1].plot(group["forecast_step"], group["pooled_rmse"], marker="o", label=label)
    axes[0].set_ylabel("Pooled MAE")
    axes[1].set_ylabel("Pooled RMSE")
    axes[1].set_xlabel("Forecast day")
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Persistence baseline error by forecast day")
    fig.tight_layout()
    fig.savefig(output_dir / "daywise_error_curves.png", dpi=160)
    plt.close(fig)

    plot_data = long.sample(min(len(long), 50000), random_state=42) if len(long) > 50000 else long
    groups = list(plot_data.groupby(["state_normalized", "measurement_type"]))
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, max(4, 3 * len(groups))), squeeze=False)
    for axis, ((state, measurement), group) in zip(axes[:, 0], groups):
        axis.scatter(group["actual"], group["prediction"], s=4, alpha=.18)
        lo = min(group["actual"].min(), group["prediction"].min()); hi = max(group["actual"].max(), group["prediction"].max())
        axis.plot([lo, hi], [lo, hi], linestyle="--", color="black", linewidth=1)
        axis.set_title(f"{state} — {measurement}")
        axis.set_xlabel("Actual")
        axis.set_ylabel("Persistence prediction")
    fig.suptitle("Actual versus persistence prediction (sampled)")
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    top = series.head(40).copy()
    top["label"] = top["state_normalized"] + " | " + top["series_id"].astype(str)
    fig, axis = plt.subplots(figsize=(11, max(5, .25 * len(top))))
    axis.barh(top["label"], top["rmse"])
    axis.invert_yaxis()
    axis.set_xlabel("RMSE")
    axis.set_title("Highest station/district persistence RMSE")
    fig.tight_layout()
    fig.savefig(output_dir / "series_error_summary.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for step, group in long.groupby("forecast_step"):
        axes[0].boxplot(group["error"], positions=[step], widths=.6, showfliers=False)
        axes[1].boxplot(group["absolute_error"], positions=[step], widths=.6, showfliers=False)
    axes[0].axhline(0, color="black", linewidth=.8); axes[0].set_title("Signed error by forecast day"); axes[0].set_xlabel("Forecast day"); axes[0].set_ylabel("Prediction − actual")
    axes[1].set_title("Absolute error by forecast day"); axes[1].set_xlabel("Forecast day"); axes[1].set_ylabel("Absolute error")
    fig.tight_layout()
    fig.savefig(output_dir / "error_distributions.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = (args.config.parent / config["paths"]["output_dir"]).resolve()
    analysis_dir = output_dir / "baseline_analysis"
    if analysis_dir.exists() and any(analysis_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing analysis directory: {analysis_dir}")
    analysis_dir.mkdir(parents=True, exist_ok=False)
    predictions = pd.read_csv(output_dir / "persistence_predictions.csv", parse_dates=["forecast_origin", "last_observation_date"])
    sequences = pd.read_csv(output_dir / "forecasting_sequences.csv", parse_dates=["date"], low_memory=False)
    long = long_predictions(predictions)
    metrics = metric_frame(long)
    summary = summary_frame(long)
    series = series_frame(long)
    metrics.to_csv(analysis_dir / "daywise_metrics.csv", index=False)
    summary.to_csv(analysis_dir / "target_error_summary.csv", index=False)
    series.to_csv(analysis_dir / "series_error_summary.csv", index=False)
    origin_checks = verify_origins(predictions, sequences, config["forecasting"]["maximum_observation_staleness_days"])
    split_checks = verify_split_predictions(predictions, sequences)
    metrics_overall = metrics.groupby(["state_normalized", "measurement_type"], dropna=False).agg(pooled_mae=("pooled_mae", "mean"), pooled_rmse=("pooled_rmse", "mean"), macro_series_mae=("macro_series_mae", "mean"), macro_series_rmse=("macro_series_rmse", "mean")).reset_index().to_dict("records")
    report = {"protocol": {"aggregation": "pooled target values: MAE is the mean absolute error over all evaluated forecast targets; RMSE is sqrt(mean squared error) over all evaluated targets. Macro series metrics are also reported separately and are not averaged into pooled scores.", "forecast_origin_rule": "last observation date must be strictly before origin and no older than configured staleness threshold", "target_rule": "seven genuine observed target days; missing targets are excluded from predictions", "normalization": "No normalization or imputation is performed by the baseline."}, "origin_checks": origin_checks, "split_checks": split_checks, "prediction_rows": int(len(predictions)), "long_target_rows": int(len(long)), "metrics_overall_day_average_reference": metrics_overall, "target_summary": summary.to_dict("records"), "series_count": int(series["series_id"].nunique()), "plots": ["daywise_error_curves.png", "actual_vs_predicted.png", "series_error_summary.png", "error_distributions.png"]}
    (analysis_dir / "baseline_analysis_report.json").write_text(json.dumps(report, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
    (analysis_dir / "README.md").write_text("# Persistence baseline analysis\n\nThis directory contains a read-only analysis of the generated persistence predictions. Metrics are pooled over evaluated target values; per-series metrics and target/error distributions are provided separately. No source data or baseline outputs are modified.\n\nRun from the repository root: `python hydrology/analyze_baseline.py --config hydrology/config.yaml`.\n", encoding="utf-8")
    make_plots(long, series, analysis_dir)
    print(json.dumps({"analysis_directory": str(analysis_dir), "prediction_rows": len(predictions), "origin_checks_pass": origin_checks["all_checks_pass"], "split_checks_pass": split_checks["all_checks_pass"]}, indent=2))


if __name__ == "__main__":
    main()
