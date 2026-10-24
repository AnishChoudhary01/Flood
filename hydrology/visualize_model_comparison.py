"""Visualize and audit the saved hydrological Mamba and GRU forecasts.

The hydrology models predict continuous daily rainfall, river level, and
discharge values. They are not binary flood classifiers. Consequently this
module deliberately does not manufacture confusion matrices, PR curves,
precision/recall/F1/IoU, or false-positive/false-negative counts. It reports
that those figures are not applicable and produces valid regression
comparisons on the exact common Mamba/GRU test rows.

Examples:
    python hydrology/visualize_model_comparison.py --output-dir outputs/hydrology/visualizations/model_comparison
    python hydrology/visualize_model_comparison.py --show
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


KEYS = [
    "sequence_type",
    "state_normalized",
    "series_id",
    "measurement_type",
    "split",
    "forecast_origin",
    "forecast_step",
]
PLOT_TASKS = {
    "rainfall": Path("mamba/rainfall/full/mamba_predictions.csv"),
    "river_level": Path("mamba/river_level/full/mamba_predictions.csv"),
    "river_discharge": Path("mamba/odisha_discharge/full/mamba_predictions.csv"),
}
UNITS = {"rainfall": "source unit unconfirmed", "river_level": "m", "river_discharge": "m³/s"}


def target_dates(frame: pd.DataFrame) -> pd.Series:
    if "target_date" in frame:
        return pd.to_datetime(frame["target_date"])
    return pd.to_datetime(frame["forecast_origin"]) + pd.to_timedelta(frame["forecast_step"].astype(int) - 1, unit="D")


def load_common_predictions(base: Path) -> pd.DataFrame:
    gru_path = base / "gru" / "full" / "gru_predictions.csv"
    gru = pd.read_csv(gru_path, low_memory=False)
    mamba_parts = []
    for task, relative in PLOT_TASKS.items():
        path = base / relative
        mamba = pd.read_csv(path, low_memory=False)
        mamba = mamba[mamba["measurement_type"].eq(task)].copy()
        mamba["model"] = "Mamba"
        mamba_parts.append(mamba)
    mamba = pd.concat(mamba_parts, ignore_index=True)
    gru = gru[gru["measurement_type"].isin(PLOT_TASKS)].copy()
    gru["model"] = "GRU"
    for frame in (mamba, gru):
        frame["target_date"] = target_dates(frame).dt.strftime("%Y-%m-%d")
        frame["forecast_step"] = frame["forecast_step"].astype(int)
    mamba_keys = set(map(tuple, mamba[KEYS].astype(str).to_numpy()))
    gru_keys = set(map(tuple, gru[KEYS].astype(str).to_numpy()))
    if mamba_keys != gru_keys:
        raise ValueError(
            f"Mamba/GRU test keys differ: Mamba-only={len(mamba_keys - gru_keys)}, "
            f"GRU-only={len(gru_keys - mamba_keys)}"
        )
    m = mamba[KEYS + ["target_date", "actual", "prediction", "model"]]
    g = gru[KEYS + ["target_date", "actual", "prediction", "model"]]
    common = pd.concat([m, g], ignore_index=True)
    target_check = common.pivot_table(index=KEYS, columns="model", values="actual", aggfunc="first")
    if not np.allclose(target_check["Mamba"], target_check["GRU"], equal_nan=False, atol=1e-5):
        raise ValueError("Mamba and GRU actual targets differ on common keys")
    if common["actual"].isna().any() or common["prediction"].isna().any():
        raise ValueError("Common predictions contain missing actuals or predictions")
    return common


def regression_metrics(common: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, state, task, step), group in common.groupby(["model", "state_normalized", "measurement_type", "forecast_step"], dropna=False):
        error = group["prediction"] - group["actual"]
        rows.append({
            "model": model,
            "state_normalized": state,
            "measurement_type": task,
            "forecast_step": int(step),
            "evaluated_rows": len(group),
            "mae": float(error.abs().mean()),
            "rmse": float(np.sqrt((error ** 2).mean())),
        })
    return pd.DataFrame(rows)


def plot_metric_comparison(common: pd.DataFrame, output_dir: Path | None, show: bool) -> None:
    metrics = regression_metrics(common)
    day = metrics[metrics["forecast_step"].between(1, 7)]
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    for (model, state, task), group in day.groupby(["model", "state_normalized", "measurement_type"]):
        label = f"{model} | {state} | {task}"
        axes[0].plot(group.forecast_step, group.mae, marker="o", label=label)
        axes[1].plot(group.forecast_step, group.rmse, marker="o", label=label)
    axes[0].set_ylabel("Pooled MAE")
    axes[1].set_ylabel("Pooled RMSE")
    axes[1].set_xlabel("Forecast day")
    axes[0].set_title("Mamba versus GRU — common held-out rows")
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].legend(fontsize=7, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    save_or_show(fig, output_dir, "metric_comparison", show)


def plot_time_series(common: pd.DataFrame, output_dir: Path | None, show: bool) -> list[dict]:
    manifest = []
    counts = common.groupby(["measurement_type", "state_normalized", "series_id"]).size().sort_values(ascending=False)
    for task in PLOT_TASKS:
        candidates = counts[counts.index.get_level_values("measurement_type") == task]
        if candidates.empty:
            continue
        _, state, series = candidates.index[0]
        group = common[(common.measurement_type == task) & (common.state_normalized == state) & (common.series_id == series) & (common.forecast_step == 1)].copy()
        group = group.sort_values(["target_date", "model"])
        fig, ax = plt.subplots(figsize=(14, 5))
        actual = group[group.model == "Mamba"]
        ax.plot(pd.to_datetime(actual.target_date), actual.actual, label="Actual", linewidth=1.4, color="black")
        for model, color in [("Mamba", "tab:blue"), ("GRU", "tab:orange")]:
            pred = group[group.model == model]
            ax.plot(pd.to_datetime(pred.target_date), pred.prediction, label=model, linewidth=1.0, alpha=0.9, color=color)
        ax.set_title(f"Test day-1 targets — {state} | {task} | {series}")
        ax.set_xlabel("Target date")
        ax.set_ylabel(UNITS[task])
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        save_or_show(fig, output_dir, f"{task}_{state.lower()}_representative_timeseries", show)
        manifest.append({"task": task, "state": state, "series_id": series, "forecast_step": 1, "selection": "largest common test-row count"})
    return manifest


def plot_loss_curves(base: Path, output_dir: Path | None, show: bool) -> list[dict]:
    records = []
    logs = [("GRU", base / "gru" / "full" / "gru_loss_history.csv")]
    for task, relative in PLOT_TASKS.items():
        logs.append((f"Mamba {task}", base / relative.parent / "mamba_loss_history.csv"))
    for label, path in logs:
        if not path.exists():
            continue
        log = pd.read_csv(path)
        lower = {str(c).lower(): c for c in log.columns}
        train_col = next((lower[c] for c in ("train_loss", "loss") if c in lower), None)
        val_col = next((lower[c] for c in ("val_loss", "validation_loss") if c in lower), None)
        if train_col is None and val_col is None:
            records.append({"label": label, "path": str(path), "status": "no recognizable loss columns"})
            continue
        fig, ax = plt.subplots(figsize=(9, 5))
        x = log["epoch"] if "epoch" in log else np.arange(1, len(log) + 1)
        if train_col:
            ax.plot(x, log[train_col], label="training")
        if val_col:
            ax.plot(x, log[val_col], label="validation")
        ax.set_title(f"{label} loss history")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        safe = label.lower().replace(" ", "_")
        save_or_show(fig, output_dir, f"{safe}_loss", show)
        records.append({"label": label, "path": str(path), "status": "loaded", "rows": len(log), "columns": list(log.columns)})
    return records


def save_or_show(fig, output_dir: Path | None, stem: str, show: bool) -> None:
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / f"{stem}.png", dpi=220)
        fig.savefig(output_dir / f"{stem}.pdf")
    if show:
        plt.show()
    else:
        plt.close(fig)


def run(base: Path, output_dir: Path | None, show: bool) -> dict:
    common = load_common_predictions(base)
    metrics = regression_metrics(common)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(output_dir / "mamba_gru_regression_metrics.csv", index=False)
        common.to_csv(output_dir / "common_mamba_gru_test_predictions.csv", index=False)
    plot_metric_comparison(common, output_dir, show)
    representative = plot_time_series(common, output_dir, show)
    losses = plot_loss_curves(base, output_dir, show)
    report = {
        "prediction_task": "continuous hydrological forecasting",
        "common_test_rows": int(len(common) // 2),
        "common_test_origins": int(common[KEYS[:-1]].drop_duplicates().shape[0]),
        "tasks": sorted(common.measurement_type.unique().tolist()),
        "target_granularity": "daily targets, forecast steps 1-7; target_date derived from forecast_origin + step - 1 where absent",
        "direct_comparison": "Mamba and GRU use identical keys and actual targets after validation",
        "classification_plots": {
            "status": "not_applicable",
            "reason": "Saved outputs contain continuous actual/prediction values, not binary flood labels or class probabilities; no confusion matrix, PR curve, precision/recall/F1/IoU, or false-positive/false-negative count is generated.",
        },
        "representative_time_series": representative,
        "loss_logs": losses,
        "physical_units": UNITS,
        "no_retraining": True,
    }
    if output_dir is not None:
        (output_dir / "visualization_audit.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("outputs/hydrology"))
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional new directory for figures and CSV/JSON manifests")
    parser.add_argument("--show", action="store_true", help="Display figures interactively")
    args = parser.parse_args()
    print(json.dumps(run(args.base, args.output_dir, args.show), indent=2, default=str))


if __name__ == "__main__":
    main()
