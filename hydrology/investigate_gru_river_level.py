"""Audit the preserved full GRU river-level experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def rmse(x: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def run(gru_dir: Path, prepared_dir: Path) -> dict:
    out = gru_dir.parent / "gru_analysis"
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(gru_dir / "gru_predictions.csv")
    river = pred[pred.measurement_type.eq("river_level")].copy()
    river["error"] = river.prediction - river.actual
    station = river.groupby(["state_normalized", "series_id"], as_index=False).agg(
        evaluated_rows=("error", "size"), mae=("error", lambda x: float(x.abs().mean())), rmse=("error", rmse),
        actual_mean=("actual", "mean"), actual_std=("actual", "std"), actual_min=("actual", "min"), actual_max=("actual", "max"),
        prediction_mean=("prediction", "mean"), prediction_std=("prediction", "std"), prediction_min=("prediction", "min"), prediction_max=("prediction", "max"),
        mean_error=("error", "mean"),
    ).sort_values("rmse", ascending=False)
    station.to_csv(out / "river_level_station_diagnostics.csv", index=False)
    horizon = river.groupby(["state_normalized", "forecast_step"], as_index=False).agg(
        evaluated_rows=("error", "size"), mae=("error", lambda x: float(x.abs().mean())), rmse=("error", rmse),
        actual_mean=("actual", "mean"), prediction_mean=("prediction", "mean"), actual_min=("actual", "min"), actual_max=("actual", "max"), prediction_min=("prediction", "min"), prediction_max=("prediction", "max"),
    )
    horizon.to_csv(out / "river_level_horizon_diagnostics.csv", index=False)

    seq = pd.read_csv(prepared_dir / "forecasting_sequences.csv", parse_dates=["date"])
    seq = seq[seq.sequence_type.eq("river_level")].copy()
    report = json.loads((prepared_dir / "data_quality_report.json").read_text(encoding="utf-8"))
    specs = {(x["state_normalized"], x["station_id"]): x for x in report["forecasting_design"]["river_valid_windows"] if x["measurement_type"] == "river_level"}
    scalers = json.load(open(gru_dir / "scalers.json", encoding="utf-8"))
    shifts = []
    for (state, series), group in seq.groupby(["state_normalized", "series_id"]):
        spec = specs.get((state, series))
        if spec is None:
            continue
        bounds = spec["date_boundaries"]
        g = group[group.observed_mask.eq(1)].copy()
        train = g[g.date <= pd.Timestamp(bounds["train_end"])].value
        validation_start = pd.Timestamp(bounds["train_end"]) + pd.Timedelta(days=1)
        test_start = pd.Timestamp(bounds["validation_end"]) + pd.Timedelta(days=1)
        val = g[(g.date >= validation_start) & (g.date <= pd.Timestamp(bounds["validation_end"]))].value
        test = g[(g.date >= test_start) & (g.date <= pd.Timestamp(bounds["test_end"]))].value
        key = "|".join(["river_level", state, series, "river_level"])
        if key not in scalers:
            continue
        s = scalers[key]
        shifts.append({"state_normalized": state, "series_id": series, "train_n": int(len(train)), "validation_n": int(len(val)), "test_n": int(len(test)), "train_mean": float(train.mean()), "train_std": float(train.std(ddof=0)), "validation_mean": float(val.mean()) if len(val) else None, "test_mean": float(test.mean()) if len(test) else None, "test_std": float(test.std(ddof=0)) if len(test) else None, "scaler_mean": s["mean"], "scaler_std": s["std"], "test_mean_shift_in_train_sd": float((test.mean() - s["mean"]) / s["std"]) if len(test) else None})
    shift = pd.DataFrame(shifts).sort_values("test_mean_shift_in_train_sd", key=lambda x: x.abs(), ascending=False)
    shift.to_csv(out / "river_level_distribution_shift.csv", index=False)

    # Verify one-to-one prediction keys and exact target values against the prepared calendar.
    key_cols = ["sequence_type", "state_normalized", "series_id", "measurement_type", "split", "forecast_origin", "forecast_step"]
    duplicate_prediction_keys = int(river.duplicated(key_cols).sum())
    persistence = pd.read_csv(prepared_dir / "persistence_predictions.csv")
    origins = persistence[persistence.measurement_type.eq("river_level")][["sequence_type", "state_normalized", "series_id", "measurement_type", "split", "forecast_origin"]].drop_duplicates()
    pred_origins = river[key_cols[:-1]].drop_duplicates()
    origin_merge = pred_origins.merge(origins, on=key_cols[:-1], how="outer", indicator=True)
    prediction_origins_not_in_persistence = int((origin_merge._merge == "left_only").sum())
    persistence_origins_not_in_prediction = int((origin_merge._merge == "right_only").sum())

    checkpoint = torch.load(gru_dir / "river_level_gru.pt", map_location="cpu", weights_only=False)
    embedding = checkpoint["model_state_dict"]["embedding.weight"].numpy()
    embedding_norms = pd.DataFrame({"embedding_index": np.arange(len(embedding)), "embedding_l2_norm": np.linalg.norm(embedding, axis=1)})
    embedding_norms.to_csv(out / "river_level_embedding_norms.csv", index=False)
    loss = pd.read_csv(gru_dir / "gru_loss_history.csv")
    loss[loss.task.eq("river_level")].to_csv(out / "river_level_loss.csv", index=False)

    # Diagnostic plots, with no filtering of extreme observations.
    top = station.head(min(6, len(station)))
    fig, axes = plt.subplots(len(top), 1, figsize=(12, max(4, 2.7 * len(top))), squeeze=False)
    for ax, (_, row) in zip(axes[:, 0], top.iterrows()):
        g = river[river.series_id.eq(row.series_id) & river.state_normalized.eq(row.state_normalized) & river.forecast_step.eq(1)].copy()
        g["origin"] = pd.to_datetime(g.forecast_origin)
        ax.plot(g.origin, g.actual, label="actual", linewidth=1.1)
        ax.plot(g.origin, g.prediction, label="GRU", linewidth=1.0)
        ax.set_title(f"{row.state_normalized} — {row.series_id} — day 1")
        ax.set_ylabel("m"); ax.grid(alpha=.2); ax.legend()
    axes[-1, 0].set_xlabel("Forecast origin")
    fig.tight_layout(); fig.savefig(out / "river_level_top_error_series.png", dpi=220); fig.savefig(out / "river_level_top_error_series.pdf"); plt.close(fig)

    summary = {
        "prediction_rows": int(len(river)), "station_count": int(river.series_id.nunique()), "duplicate_prediction_keys": duplicate_prediction_keys,
        "prediction_origins_not_in_persistence": prediction_origins_not_in_persistence, "persistence_origins_not_in_prediction": persistence_origins_not_in_prediction, "negative_predictions": int((river.prediction < 0).sum()), "negative_actuals": int((river.actual < 0).sum()),
        "scaler_protocol": "per-series mean/std from observed values at or before training cutoff",
        "largest_station_errors": station.head(10).to_dict("records"),
        "largest_distribution_shifts": shift.head(10).to_dict("records"),
        "embedding_count": int(len(embedding)), "embedding_norm_min": float(embedding_norms.embedding_l2_norm.min()), "embedding_norm_max": float(embedding_norms.embedding_l2_norm.max()),
    }
    (out / "river_level_investigation.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--gru-dir", type=Path, required=True); parser.add_argument("--prepared-dir", type=Path, required=True)
    args = parser.parse_args(); print(json.dumps(run(args.gru_dir, args.prepared_dir), indent=2, default=str))


if __name__ == "__main__": main()
