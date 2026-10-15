"""Compare GRU and persistence on identical forecast origins and targets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def metric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(["state_normalized", "measurement_type", "forecast_step"], dropna=False):
        state, measurement, step = keys
        error = group["prediction"] - group["actual"]
        per_series = group.groupby("series_id", dropna=False).apply(
            lambda x: pd.Series({
                "mae": (x["prediction"] - x["actual"]).abs().mean(),
                "rmse": np.sqrt(((x["prediction"] - x["actual"]) ** 2).mean()),
            }), include_groups=False).reset_index()
        rows.append({
            "state_normalized": state,
            "measurement_type": measurement,
            "forecast_step": int(step),
            "evaluated_forecasts": int(len(group)),
            "pooled_mae": float(error.abs().mean()),
            "pooled_rmse": float(np.sqrt((error ** 2).mean())),
            "series_count": int(len(per_series)),
            "macro_series_mae": float(per_series["mae"].mean()),
            "macro_series_rmse": float(per_series["rmse"].mean()),
        })
    return pd.DataFrame(rows)


def run(gru_dir: Path, prepared_dir: Path) -> dict:
    gru = pd.read_csv(gru_dir / "gru_predictions.csv")
    persistence = pd.read_csv(prepared_dir / "persistence_predictions.csv")
    id_vars = ["sequence_type", "state_normalized", "series_id", "measurement_type", "split", "forecast_origin"]
    actual = persistence.melt(id_vars=id_vars, value_vars=[f"actual_day_{i}" for i in range(1, 8)], var_name="actual_step", value_name="actual_persistence")
    actual["forecast_step"] = actual["actual_step"].str.extract(r"(\d+)").astype(int)
    pred = persistence.melt(id_vars=id_vars, value_vars=[f"prediction_day_{i}" for i in range(1, 8)], var_name="prediction_step", value_name="persistence_prediction")
    pred["forecast_step"] = pred["prediction_step"].str.extract(r"(\d+)").astype(int)
    long = actual.merge(pred[id_vars + ["forecast_step", "persistence_prediction"]], on=id_vars + ["forecast_step"], validate="one_to_one")
    keys = ["sequence_type", "state_normalized", "series_id", "measurement_type", "split", "forecast_origin", "forecast_step"]
    merged = gru.merge(long, on=keys, how="inner", validate="one_to_one")
    if len(merged) != len(gru):
        raise AssertionError(f"Persistence comparison lost {len(gru) - len(merged)} GRU rows")
    merged["model"] = "gru"
    gru_frame = merged[[*keys, "actual", "prediction"]]
    p_frame = merged[[*keys, "actual", "persistence_prediction"]].rename(columns={"persistence_prediction": "prediction"})
    gru_metrics = metric_frame(gru_frame).assign(model="gru")
    p_metrics = metric_frame(p_frame).assign(model="persistence")
    metrics = pd.concat([gru_metrics, p_metrics], ignore_index=True)
    metrics.to_csv(gru_dir / "gru_vs_persistence_metrics.csv", index=False)
    merged.to_csv(gru_dir / "gru_persistence_aligned_predictions.csv", index=False)
    summary = {
        "aligned_rows": int(len(merged)),
        "aligned_origins": int(merged[keys[:-1]].drop_duplicates().shape[0]),
        "metrics_method": "pooled row-level errors plus macro-average of per-series metrics; original physical units",
        "models": metrics.to_dict("records"),
    }
    (gru_dir / "gru_vs_persistence_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gru-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.gru_dir, args.prepared_dir), indent=2))


if __name__ == "__main__":
    main()
