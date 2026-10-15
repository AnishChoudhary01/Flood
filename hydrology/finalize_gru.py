"""Finalize reports from a completed GRU run without retraining."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from run_gru import metrics_from_predictions, quality_flags, sensitivity_metrics


def finalize(gru_dir: Path, prepared_dir: Path) -> dict:
    predictions = pd.read_csv(gru_dir / "gru_predictions.csv")
    metrics = metrics_from_predictions(predictions)
    flags = quality_flags(prepared_dir.parent.parent)
    sensitivity, sensitivity_summary = sensitivity_metrics(predictions, flags)
    metrics.to_csv(gru_dir / "gru_metrics.csv", index=False)
    sensitivity.to_csv(gru_dir / "gru_sensitivity_metrics.csv", index=False)
    task_summaries = []
    for task, group in predictions.groupby("task"):
        task_summaries.append({"task": task, "prediction_rows": int(len(group)), "series_count": int(group["series_id"].nunique()), "forecast_origins": int(group["forecast_origin"].nunique())})
    result = {
        "prediction_rows": int(len(predictions)),
        "task_summaries": task_summaries,
        "metrics_method": "pooled row-level errors and macro-average of per-series metrics, after inverse transformation to original units",
        "metrics": metrics.to_dict("records"),
        "sensitivity_summary": sensitivity_summary,
        "data_quality_flags": flags.to_dict("records"),
    }
    (gru_dir / "gru_metrics.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gru-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(finalize(args.gru_dir, args.prepared_dir), indent=2, default=str))


if __name__ == "__main__":
    main()
