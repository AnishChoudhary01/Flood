"""Compare completed Mamba runs with the preserved GRU and persistence runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


KEYS = ["sequence_type", "state_normalized", "series_id", "measurement_type", "split", "forecast_origin", "forecast_step"]
ORIGIN_KEYS = KEYS[:-1]


def metric_frame(frame: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(["state_normalized", "measurement_type", "forecast_step"], dropna=False):
        state, measurement, step = keys
        err = group.prediction - group.actual
        per_series = group.groupby("series_id", dropna=False).apply(lambda x: pd.Series({"mae": (x.prediction - x.actual).abs().mean(), "rmse": np.sqrt(((x.prediction - x.actual) ** 2).mean())}), include_groups=False).reset_index()
        rows.append({"model": model, "state_normalized": state, "measurement_type": measurement, "forecast_step": int(step), "evaluated_forecasts": int(len(group)), "pooled_mae": float(err.abs().mean()), "pooled_rmse": float(np.sqrt((err ** 2).mean())), "series_count": int(len(per_series)), "macro_series_mae": float(per_series.mae.mean()), "macro_series_rmse": float(per_series.rmse.mean())})
    overall = frame.copy(); overall["forecast_step"] = 0
    for keys, group in overall.groupby(["state_normalized", "measurement_type", "forecast_step"], dropna=False):
        err = group.prediction - group.actual
        per_series = group.groupby("series_id", dropna=False).apply(lambda x: pd.Series({"mae": (x.prediction - x.actual).abs().mean(), "rmse": np.sqrt(((x.prediction - x.actual) ** 2).mean())}), include_groups=False).reset_index()
        rows.append({"model": model, "state_normalized": keys[0], "measurement_type": keys[1], "forecast_step": 0, "evaluated_forecasts": int(len(group)), "pooled_mae": float(err.abs().mean()), "pooled_rmse": float(np.sqrt((err ** 2).mean())), "series_count": int(len(per_series)), "macro_series_mae": float(per_series.mae.mean()), "macro_series_rmse": float(per_series.rmse.mean())})
    return pd.DataFrame(rows)


def persistence_long(path: Path) -> pd.DataFrame:
    p = pd.read_csv(path)
    ids = ORIGIN_KEYS
    actual = p.melt(id_vars=ids, value_vars=[f"actual_day_{i}" for i in range(1, 8)], var_name="a", value_name="actual")
    actual["forecast_step"] = actual.a.str.extract(r"(\d+)").astype(int)
    pred = p.melt(id_vars=ids, value_vars=[f"prediction_day_{i}" for i in range(1, 8)], var_name="b", value_name="prediction")
    pred["forecast_step"] = pred.b.str.extract(r"(\d+)").astype(int)
    return actual.merge(pred[ids + ["forecast_step", "prediction"]], on=ids + ["forecast_step"], validate="one_to_one").drop(columns=["a", "b"], errors="ignore")


def run(base: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    p = persistence_long(base / "persistence_predictions.csv")
    all_metrics = []; aligned_parts = []
    task_dirs = {"rainfall": base / "mamba" / "rainfall" / "full", "river_level": base / "mamba" / "river_level" / "full", "river_discharge": base / "mamba" / "odisha_discharge" / "full"}
    for task, mdir in task_dirs.items():
        mamba = pd.read_csv(mdir / "mamba_predictions.csv")
        gru = pd.read_csv(base / "gru" / "full" / "gru_predictions.csv")
        gru = gru[gru.measurement_type.eq(task)].copy()
        common = mamba[KEYS].drop_duplicates()
        for name, frame in [("mamba", mamba), ("gru", gru), ("persistence", p[p.sequence_type.eq(task)].copy())]:
            aligned = common.merge(frame, on=KEYS, how="left", suffixes=("", f"_{name}"), validate="one_to_one")
            if aligned.prediction.isna().any() and name != "persistence":
                raise AssertionError(f"{name} missing aligned {task} predictions")
            if name == "persistence":
                aligned["actual_persistence"] = aligned.actual
            else:
                if not np.allclose(aligned.actual, mamba.set_index(KEYS).loc[aligned.set_index(KEYS).index, "actual"].to_numpy(), equal_nan=False):
                    raise AssertionError(f"actual target mismatch for {name}/{task}")
            aligned["model"] = name
            aligned_parts.append(aligned[[*KEYS, "actual", "prediction", "model"]])
            all_metrics.append(metric_frame(aligned[[*KEYS, "actual", "prediction"]], name))
    aligned = pd.concat(aligned_parts, ignore_index=True)
    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(output / "model_comparison_metrics.csv", index=False)
    aligned.to_csv(output / "aligned_predictions.csv", index=False)
    # Series-level overall summaries retain station/district identity.
    series = aligned.assign(error=lambda x: x.prediction - x.actual).groupby(["model", "state_normalized", "measurement_type", "series_id"], as_index=False).agg(evaluated_rows=("error", "size"), mae=("error", lambda x: x.abs().mean()), rmse=("error", lambda x: np.sqrt((x ** 2).mean())), mean_error=("error", "mean"))
    series.to_csv(output / "model_comparison_series_metrics.csv", index=False)
    viz = output / "visualizations"; viz.mkdir(exist_ok=True)
    day = metrics[metrics.forecast_step > 0]
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    for (model, state, measurement), g in day.groupby(["model", "state_normalized", "measurement_type"]):
        axes[0].plot(g.forecast_step, g.pooled_mae, marker="o", label=f"{model} | {state} | {measurement}")
        axes[1].plot(g.forecast_step, g.pooled_rmse, marker="o", label=f"{model} | {state} | {measurement}")
    axes[0].set_ylabel("Pooled MAE"); axes[1].set_ylabel("Pooled RMSE"); axes[1].set_xlabel("Forecast day"); axes[0].legend(fontsize=7); axes[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(viz / "daywise_model_comparison.png", dpi=220); plt.close(fig)
    summary = {"aligned_prediction_rows": int(len(aligned)), "aligned_origins": int(aligned[ORIGIN_KEYS].drop_duplicates().shape[0]), "metrics_method": "original-unit pooled row-level errors and macro-average per-series errors; forecast_step 0 is the seven-day aggregate", "metrics": metrics.to_dict("records"), "tasks": {task: {"mamba_directory": str(path)} for task, path in task_dirs.items()}}
    (output / "model_comparison.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--base", type=Path, required=True); parser.add_argument("--output", type=Path, required=True); args = parser.parse_args(); print(json.dumps(run(args.base, args.output), indent=2, default=str))


if __name__ == "__main__": main()
