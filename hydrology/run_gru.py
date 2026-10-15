"""Train/evaluate a GRU baseline using the corrected hydrological protocol."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

from gru_model import GRUForecaster
from prepare import enumerate_valid_windows, load_config


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def build_scalers(sequences: pd.DataFrame, specs: dict[tuple[str, str, str, str], dict[str, Any]]) -> dict[tuple[str, str, str, str], dict[str, float]]:
    scalers = {}
    for key, group in sequences.groupby(["sequence_type", "state_normalized", "series_id", "measurement_type"], dropna=False):
        spec = specs.get(tuple(key))
        if spec is None or not spec["usable_for_modeling"]:
            continue
        cutoff = pd.Timestamp(spec["date_boundaries"]["train_end"])
        observed = group[(group["date"] <= cutoff) & (group["observed_mask"] == 1)]["value"].astype(float)
        mean = float(observed.mean()) if len(observed) else 0.0
        std = float(observed.std(ddof=0)) if len(observed) else 1.0
        if not np.isfinite(std) or std < 1e-8:
            std = 1.0
        scalers[tuple(key)] = {"mean": mean, "std": std, "training_observations": int(len(observed)), "training_cutoff": cutoff.strftime("%Y-%m-%d"), "constant_or_nearly_constant": bool(std == 1.0 and observed.nunique() <= 1)}
    return scalers


def build_samples(sequences: pd.DataFrame, specs: dict[tuple[str, str, str, str], dict[str, Any]], scalers: dict[tuple[str, str, str, str], dict[str, float]], task: str, split: str, series_to_index: dict[tuple[str, str, str, str], int], forecast_config: dict[str, Any], exact_test_origins: set[tuple[str, str, str, str, str]] | None = None, max_samples: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    xs, ys, ids, metadata = [], [], [], []
    task_groups = sequences[sequences["sequence_type"].eq(task)]
    for key, group in task_groups.groupby(["sequence_type", "state_normalized", "series_id", "measurement_type"], dropna=False):
        key = tuple(key); spec = specs.get(key); scaler = scalers.get(key)
        if spec is None or scaler is None or not spec["usable_for_modeling"]:
            continue
        group = group.sort_values("date").set_index("date")
        calendar = pd.date_range(group.index.min(), group.index.max(), freq="D")
        values = group["value"].reindex(calendar).astype(float)
        mask = group["observed_mask"].reindex(calendar, fill_value=0).astype(float)
        records = [r for r in enumerate_valid_windows(mask.astype(bool), forecast_config) if r["split"] == split]
        if exact_test_origins is not None:
            records = [r for r in records if (key[0], key[1], key[2], split, r["target_start"].strftime("%Y-%m-%d")) in exact_test_origins]
        for record in records:
            origin_index = (record["target_start"] - calendar[0]).days
            input_values = values.iloc[origin_index - 30:origin_index].to_numpy(float)
            input_mask = mask.iloc[origin_index - 30:origin_index].to_numpy(float)
            target_values = values.iloc[origin_index:origin_index + 7].to_numpy(float)
            if len(input_values) != 30 or len(target_values) != 7 or np.isnan(target_values).any():
                continue
            scaled = np.where(np.isnan(input_values), 0.0, (input_values - scaler["mean"]) / scaler["std"])
            xs.append(np.column_stack([scaled, input_mask]).astype("float32"))
            ys.append(((target_values - scaler["mean"]) / scaler["std"]).astype("float32"))
            ids.append(series_to_index[key]); metadata.append({"sequence_type": key[0], "state_normalized": key[1], "series_id": key[2], "measurement_type": key[3], "split": split, "forecast_origin": record["target_start"].strftime("%Y-%m-%d"), "scaler_mean": scaler["mean"], "scaler_std": scaler["std"]})
            if max_samples is not None and len(xs) >= max_samples:
                break
        if max_samples is not None and len(xs) >= max_samples:
            break
    if not xs:
        return np.empty((0, 30, 2), dtype="float32"), np.empty((0, 7), dtype="float32"), np.empty((0,), dtype="int64"), []
    return np.stack(xs), np.stack(ys), np.asarray(ids, dtype="int64"), metadata


def metrics_from_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (state, measurement, step), group in predictions.groupby(["state_normalized", "measurement_type", "forecast_step"], dropna=False):
        error = group["prediction"] - group["actual"]
        rows.append({"state_normalized": state, "measurement_type": measurement, "forecast_step": f"day_{step}", "evaluated_forecasts": len(group), "pooled_mae": float(error.abs().mean()), "pooled_rmse": float(np.sqrt((error ** 2).mean()))})
    per_series = predictions.groupby(["state_normalized", "measurement_type", "forecast_step", "series_id"], dropna=False).apply(lambda x: pd.Series({"series_mae": (x.prediction - x.actual).abs().mean(), "series_rmse": np.sqrt(((x.prediction - x.actual) ** 2).mean())}), include_groups=False).reset_index()
    macro = per_series.groupby(["state_normalized", "measurement_type", "forecast_step"], dropna=False).agg(series_count=("series_id", "nunique"), macro_series_mae=("series_mae", "mean"), macro_series_rmse=("series_rmse", "mean")).reset_index()
    macro["forecast_step"] = "day_" + macro["forecast_step"].astype(str)
    return pd.DataFrame(rows).merge(macro, on=["state_normalized", "measurement_type", "forecast_step"], how="left")


def series_metrics_from_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame()
    out = predictions.copy()
    out["error"] = out["prediction"] - out["actual"]
    return out.groupby(["state_normalized", "measurement_type", "series_id", "forecast_step"], dropna=False).agg(evaluated_forecasts=("error", "size"), mae=("error", lambda x: float(x.abs().mean())), rmse=("error", lambda x: float(np.sqrt((x ** 2).mean()))), mean_error=("error", "mean")).reset_index()


def quality_flags(root: Path) -> pd.DataFrame:
    rows = [
        {"state_normalized": "Assam", "measurement_type": "river_level", "series_id": "ASSAM::NH17 CROSSING BOKO", "date": "2022-12-11", "flag": "raw_duplicate_timestamp_extreme", "source_value": 1018.645, "reason": "Raw duplicate timestamp also contains 1.645; retained-source-row rule does not clip this source value."},
        {"state_normalized": "Assam", "measurement_type": "river_level", "series_id": "ASSAM::NH17 CROSSING BOKO", "date": "2024-12-13", "flag": "daily_mean_driven_by_extreme", "source_value": 814.285, "reason": "Prepared daily mean 110.285 m is driven by one 814.285 m hourly value among 78.285 m readings."},
        {"state_normalized": "Odisha", "measurement_type": "river_discharge", "series_id": "ODISHA::NH-5 ROAD BRIDGE, AKHUAPADA", "date": "2013-10-06", "flag": "isolated_discharge_extreme", "source_value": 951089.0, "reason": "Single daily discharge is far above nearby observations; original value preserved."},
    ]
    frame = pd.DataFrame(rows); frame["date"] = pd.to_datetime(frame["date"]); return frame


def sensitivity_metrics(predictions: pd.DataFrame, flags: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if predictions.empty:
        return pd.DataFrame(), {"excluded_prediction_rows": 0, "excluded_target_values": 0}
    work = predictions.copy(); work["target_date"] = pd.to_datetime(work["forecast_origin"]) + pd.to_timedelta(work["forecast_step"] - 1, unit="D")
    flag_keys = flags[["state_normalized", "measurement_type", "series_id", "date"]].drop_duplicates().rename(columns={"date": "target_date"})
    merged = work.merge(flag_keys.assign(_flagged=1), on=["state_normalized", "measurement_type", "series_id", "target_date"], how="left")
    clean = merged[merged["_flagged"].isna()].drop(columns=["_flagged", "target_date"])
    return metrics_from_predictions(clean), {"excluded_prediction_rows": int(merged["_flagged"].notna().sum()), "excluded_target_values": int(merged["_flagged"].notna().sum()), "flagged_target_rows": merged.loc[merged["_flagged"].notna(), ["state_normalized", "measurement_type", "series_id", "target_date"]].drop_duplicates().to_dict("records")}


def run(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    config = load_config(args.config)
    base = (args.config.parent / config["paths"]["output_dir"]).resolve()
    output = Path(args.output_dir) if args.output_dir else base / ("gru_smoke" if args.smoke_test else "gru")
    output.mkdir(parents=True, exist_ok=False)
    sequences = pd.read_csv(base / "forecasting_sequences.csv", parse_dates=["date"], low_memory=False)
    report = json.loads((base / "data_quality_report.json").read_text(encoding="utf-8"))
    specs = {}
    for item in report["forecasting_design"]["rainfall_valid_windows"]: specs[("rainfall", item["state_normalized"], item["district_alias_normalized"], "rainfall")] = item
    for item in report["forecasting_design"]["river_valid_windows"]: specs[(item["measurement_type"], item["state_normalized"], item["station_id"], item["measurement_type"])] = item
    scalers = build_scalers(sequences, specs)
    tasks = ["rainfall", "river_level", "river_discharge"]
    persistence = pd.read_csv(base / "persistence_predictions.csv")
    exact_test = set(zip(persistence.sequence_type, persistence.state_normalized, persistence.series_id, persistence.split, persistence.forecast_origin))
    config_out = {"seed": args.seed, "device": "cpu", "torch_version": torch.__version__, "smoke_test": args.smoke_test, "epochs": args.epochs, "hidden_size": args.hidden_size, "layers": args.layers, "embedding_size": args.embedding_size, "batch_size": args.batch_size, "learning_rate": args.learning_rate, "scaling": "per-series mean/std fitted only on observed values at or before that series training cutoff; missing input values use training mean with observed_mask=0", "tasks": tasks, "test_origins": "restricted to exact persistence prediction origins"}
    (output / "gru_config.json").write_text(json.dumps(config_out, indent=2), encoding="utf-8")
    (output / "scalers.json").write_text(json.dumps({"|".join(k): v for k, v in scalers.items()}, indent=2), encoding="utf-8")
    flags = quality_flags(args.config.parent.parent)
    flags.to_csv(output / "data_quality_flags.csv", index=False)
    all_predictions = []; loss_rows = []; task_summaries = []
    for task in tasks:
        keys = sorted([key for key in scalers if key[0] == task])
        if args.smoke_test: keys = keys[:args.max_series]
        series_to_index = {key: i for i, key in enumerate(keys)}
        if not keys: continue
        train_x, train_y, train_ids, _ = build_samples(sequences, {k: specs[k] for k in keys}, scalers, task, "train", series_to_index, config, max_samples=args.max_samples if args.smoke_test else None)
        val_x, val_y, val_ids, _ = build_samples(sequences, {k: specs[k] for k in keys}, scalers, task, "validation", series_to_index, config, max_samples=args.max_val_samples if args.smoke_test else None)
        test_x, test_y, test_ids, test_meta = build_samples(sequences, {k: specs[k] for k in keys}, scalers, task, "test", series_to_index, config, exact_test_origins=exact_test, max_samples=args.max_test_samples if args.smoke_test else None)
        model = GRUForecaster(len(keys), 7, args.hidden_size, args.layers, args.embedding_size)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        criterion = torch.nn.MSELoss()
        train_loader = DataLoader(TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y), torch.from_numpy(train_ids)), batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
        val_loader = DataLoader(TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y), torch.from_numpy(val_ids)), batch_size=args.batch_size)
        best_state, best_val = None, float("inf")
        for epoch in range(1, args.epochs + 1):
            model.train(); train_losses=[]
            for x, y, sid in train_loader:
                optimizer.zero_grad(); loss=criterion(model(x, sid), y); loss.backward(); optimizer.step(); train_losses.append(float(loss.item()))
            model.eval(); val_losses=[]
            with torch.no_grad():
                for x, y, sid in val_loader: val_losses.append(float(criterion(model(x, sid), y).item()))
            train_loss=float(np.mean(train_losses)) if train_losses else None; val_loss=float(np.mean(val_losses)) if val_losses else None
            loss_rows.append({"task": task, "epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
            if val_loss is not None and val_loss < best_val: best_val=val_loss; best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        if best_state is not None: model.load_state_dict(best_state)
        torch.save({"model_state_dict": model.state_dict(), "task": task, "series_to_index": {"|".join(k): v for k,v in series_to_index.items()}, "config": config_out}, output / f"{task}_gru.pt")
        model.eval()
        with torch.no_grad(): pred_scaled=model(torch.from_numpy(test_x), torch.from_numpy(test_ids)).numpy() if len(test_x) else np.empty((0,7))
        for i, meta in enumerate(test_meta):
            key=(meta["sequence_type"],meta["state_normalized"],meta["series_id"],meta["measurement_type"]); s=scalers[key]; actual=test_y[i]*s["std"]+s["mean"]; pred=pred_scaled[i]*s["std"]+s["mean"]
            for step in range(7): all_predictions.append({**meta,"task":task,"forecast_step":step+1,"actual":float(actual[step]),"prediction":float(pred[step])})
        task_summaries.append({"task":task,"series_count":len(keys),"train_samples":len(train_x),"validation_samples":len(val_x),"test_samples":len(test_x),"best_validation_loss":best_val})
    pred_df=pd.DataFrame(all_predictions); pred_df.to_csv(output/"gru_predictions.csv",index=False); pd.DataFrame(loss_rows).to_csv(output/"gru_loss_history.csv",index=False)
    metrics=metrics_from_predictions(pred_df) if len(pred_df) else pd.DataFrame(); metrics.to_csv(output/"gru_metrics.csv",index=False)
    series_metrics = series_metrics_from_predictions(pred_df); series_metrics.to_csv(output/"gru_series_metrics.csv", index=False)
    sensitivity, sensitivity_summary = sensitivity_metrics(pred_df, flags); sensitivity.to_csv(output/"gru_sensitivity_metrics.csv", index=False)
    if args.smoke_test:
        viz_name = "gru_smoke" if output.name == "gru_smoke" else f"{output.name}_visualizations"
    else:
        viz_name = "gru"
    viz = base / "visualizations" / viz_name; viz.mkdir(parents=True, exist_ok=False)
    losses = pd.DataFrame(loss_rows)
    if not losses.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        for task, group in losses.groupby("task"):
            ax.plot(group["epoch"], group["train_loss"], marker="o", label=f"{task} train")
            ax.plot(group["epoch"], group["validation_loss"], marker="o", linestyle="--", label=f"{task} validation")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Scaled MSE loss"); ax.set_title("GRU training and validation loss" + (" (smoke test)" if args.smoke_test else "")); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(viz/"loss_curves.png", dpi=180); fig.savefig(viz/"loss_curves.pdf"); plt.close(fig)
    if not metrics.empty:
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        for (state, task), group in metrics.groupby(["state_normalized", "measurement_type"]):
            axes[0].plot(group["forecast_step"], group["pooled_mae"], marker="o", label=f"{state} — {task}")
            axes[1].plot(group["forecast_step"], group["pooled_rmse"], marker="o", label=f"{state} — {task}")
        axes[0].set_ylabel("Pooled MAE"); axes[1].set_ylabel("Pooled RMSE"); axes[1].set_xlabel("Forecast day"); axes[0].legend(fontsize=8); fig.suptitle("GRU smoke-test error by forecast day"); fig.tight_layout(); fig.savefig(viz/"daywise_metrics.png", dpi=180); fig.savefig(viz/"daywise_metrics.pdf"); plt.close(fig)
    result={"config":config_out,"task_summaries":task_summaries,"prediction_rows":len(pred_df),"visualization_directory":str(viz),"metrics":metrics.to_dict("records"),"series_metrics_file":str(output/"gru_series_metrics.csv"),"sensitivity_metrics":sensitivity.to_dict("records"),"sensitivity_summary":sensitivity_summary}
    (output/"gru_metrics.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--config",type=Path,default=Path(__file__).with_name("config.yaml")); parser.add_argument("--output-dir",type=Path); parser.add_argument("--smoke-test",action="store_true"); parser.add_argument("--seed",type=int,default=20261014); parser.add_argument("--epochs",type=int,default=10); parser.add_argument("--hidden-size",type=int,default=32); parser.add_argument("--layers",type=int,default=1); parser.add_argument("--embedding-size",type=int,default=8); parser.add_argument("--batch-size",type=int,default=256); parser.add_argument("--learning-rate",type=float,default=0.001); parser.add_argument("--max-series",type=int,default=2); parser.add_argument("--max-samples",type=int,default=256); parser.add_argument("--max-val-samples",type=int,default=64); parser.add_argument("--max-test-samples",type=int,default=64); args=parser.parse_args(); print(json.dumps(run(args),indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))


if __name__ == "__main__": main()
