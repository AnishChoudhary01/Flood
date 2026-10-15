"""Create reproducible GRU result figures from completed predictions."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def run(gru_dir: Path, viz_dir: Path) -> None:
    pred = pd.read_csv(gru_dir / "gru_predictions.csv")
    viz_dir.mkdir(parents=True, exist_ok=True)
    # Representative series: the series with the most evaluated origins per task/state.
    counts = pred.groupby(["state_normalized", "measurement_type", "series_id"]).size().reset_index(name="n")
    reps = counts.sort_values("n", ascending=False).groupby(["state_normalized", "measurement_type"], as_index=False).head(1)
    rows = []
    for _, rep in reps.iterrows():
        group = pred[(pred.state_normalized == rep.state_normalized) & (pred.measurement_type == rep.measurement_type) & (pred.series_id == rep.series_id) & (pred.forecast_step == 1)].copy()
        group["origin"] = pd.to_datetime(group["forecast_origin"])
        rows.append(group[["state_normalized", "measurement_type", "series_id", "origin", "actual", "prediction"]])
    if rows:
        representative = pd.concat(rows, ignore_index=True)
        representative.to_csv(gru_dir / "gru_representative_actual_predicted.csv", index=False)
        fig, axes = plt.subplots(len(rows), 1, figsize=(12, max(4, 3.2 * len(rows))), squeeze=False)
        for ax, (_, rep) in zip(axes[:, 0], reps.iterrows()):
            group = representative[(representative.state_normalized == rep.state_normalized) & (representative.measurement_type == rep.measurement_type) & (representative.series_id == rep.series_id)]
            unit = "mm/day" if rep.measurement_type == "rainfall" else ("m" if rep.measurement_type == "river_level" else "m³/s")
            ax.plot(group.origin, group.actual, label="actual", linewidth=1.2)
            ax.plot(group.origin, group.prediction, label="GRU", linewidth=1.0)
            ax.set_title(f"{rep.state_normalized} — {rep.measurement_type} — {rep.series_id}")
            ax.set_ylabel(unit); ax.legend(); ax.grid(alpha=.2)
        axes[-1, 0].set_xlabel("Test forecast origin")
        fig.tight_layout(); fig.savefig(viz_dir / "representative_actual_vs_predicted.png", dpi=220); fig.savefig(viz_dir / "representative_actual_vs_predicted.pdf"); plt.close(fig)
    station = pred.assign(error=pred.prediction - pred.actual).groupby(["state_normalized", "measurement_type", "series_id"], as_index=False).agg(mae=("error", lambda x: x.abs().mean()), rmse=("error", lambda x: (x.pow(2).mean()) ** .5), n=("error", "size"))
    station.to_csv(gru_dir / "gru_station_summary.csv", index=False)
    if not station.empty:
        fig, ax = plt.subplots(figsize=(12, max(5, .25 * len(station))))
        plot = station.sort_values("rmse")
        labels = plot.state_normalized + " | " + plot.measurement_type + " | " + plot.series_id
        ax.barh(labels, plot.rmse)
        ax.set_xlabel("RMSE in original units"); ax.set_title("GRU station/series RMSE")
        fig.tight_layout(); fig.savefig(viz_dir / "station_rmse_summary.png", dpi=220); fig.savefig(viz_dir / "station_rmse_summary.pdf"); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--gru-dir", type=Path, required=True); parser.add_argument("--viz-dir", type=Path, required=True)
    args = parser.parse_args(); run(args.gru_dir, args.viz_dir)


if __name__ == "__main__": main()
