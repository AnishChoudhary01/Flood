"""Train/evaluate the pure-PyTorch selective state-space hydrology models."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from run_gru import build_samples, build_scalers, metrics_from_predictions, quality_flags, sensitivity_metrics, series_metrics_from_predictions
from mamba_model import MambaForecaster
from prepare import load_config


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    config = load_config(args.config)
    base = (args.config.parent / config["paths"]["output_dir"]).resolve()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    sequences = pd.read_csv(base / "forecasting_sequences.csv", parse_dates=["date"], low_memory=False)
    report = json.loads((base / "data_quality_report.json").read_text(encoding="utf-8"))
    specs = {}
    for item in report["forecasting_design"]["rainfall_valid_windows"]:
        specs[("rainfall", item["state_normalized"], item["district_alias_normalized"], "rainfall")] = item
    for item in report["forecasting_design"]["river_valid_windows"]:
        specs[(item["measurement_type"], item["state_normalized"], item["station_id"], item["measurement_type"])] = item
    scalers = build_scalers(sequences, specs)
    persistence = pd.read_csv(base / "persistence_predictions.csv")
    exact_test = set(zip(persistence.sequence_type, persistence.state_normalized, persistence.series_id, persistence.split, persistence.forecast_origin))
    task = args.task
    keys = sorted([key for key in scalers if key[0] == task])
    if args.smoke_test:
        keys = keys[:args.max_series]
    series_to_index = {key: i for i, key in enumerate(keys)}
    task_specs = {k: specs[k] for k in keys}
    train_x, train_y, train_ids, _ = build_samples(sequences, task_specs, scalers, task, "train", series_to_index, config, max_samples=args.max_samples if args.smoke_test else None)
    val_x, val_y, val_ids, _ = build_samples(sequences, task_specs, scalers, task, "validation", series_to_index, config, max_samples=args.max_val_samples if args.smoke_test else None)
    test_x, test_y, test_ids, test_meta = build_samples(sequences, task_specs, scalers, task, "test", series_to_index, config, exact_test_origins=exact_test, max_samples=args.max_test_samples if args.smoke_test else None)
    config_out = {"model": "custom_selective_state_space_mamba", "implementation": "input-dependent diagonal SSM recurrence with delta/B/C selection, gate, and skip connection", "seed": args.seed, "threads": args.threads, "device": "cpu", "torch_version": torch.__version__, "task": task, "smoke_test": args.smoke_test, "epochs": args.epochs, "inner_size": args.inner_size, "state_size": args.state_size, "embedding_size": args.embedding_size, "batch_size": args.batch_size, "learning_rate": args.learning_rate, "input_window_days": 30, "horizon_days": 7, "scaling": "per-series mean/std fitted only on observed values at or before training cutoff", "missing_input_rule": "training mean placeholder with observed_mask=0; targets must be genuinely observed", "test_origins": "restricted to exact persistence forecast origins", "series_count": len(keys)}
    (output / "mamba_config.json").write_text(json.dumps(config_out, indent=2), encoding="utf-8")
    (output / "scalers.json").write_text(json.dumps({"|".join(k): v for k, v in scalers.items() if k in series_to_index}, indent=2), encoding="utf-8")
    quality_flags(base.parent).to_csv(output / "data_quality_flags.csv", index=False)
    model = MambaForecaster(len(keys), 7, args.inner_size, args.state_size, args.embedding_size)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y), torch.from_numpy(train_ids)), batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y), torch.from_numpy(val_ids)), batch_size=args.batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = torch.nn.MSELoss()
    best_state, best_val, loss_rows = None, float("inf"), []
    for epoch in range(1, args.epochs + 1):
        model.train(); train_losses = []
        for x, y, sid in train_loader:
            optimizer.zero_grad(); loss = criterion(model(x, sid), y); loss.backward(); optimizer.step(); train_losses.append(float(loss.item()))
        model.eval(); val_losses = []
        with torch.no_grad():
            for x, y, sid in val_loader: val_losses.append(float(criterion(model(x, sid), y).item()))
        train_loss = float(np.mean(train_losses)) if train_losses else None; val_loss = float(np.mean(val_losses)) if val_losses else None
        loss_rows.append({"task": task, "epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
        if val_loss is not None and val_loss < best_val:
            best_val = val_loss; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None: model.load_state_dict(best_state)
    checkpoint = {"model_state_dict": model.state_dict(), "task": task, "series_to_index": {"|".join(k): v for k, v in series_to_index.items()}, "config": config_out}
    torch.save(checkpoint, output / "mamba_model.pt")
    model.eval()
    with torch.no_grad(): pred_scaled = model(torch.from_numpy(test_x), torch.from_numpy(test_ids)).numpy() if len(test_x) else np.empty((0, 7))
    rows = []
    for i, meta in enumerate(test_meta):
        key = (meta["sequence_type"], meta["state_normalized"], meta["series_id"], meta["measurement_type"]); scaler = scalers[key]
        actual = test_y[i] * scaler["std"] + scaler["mean"]; prediction = pred_scaled[i] * scaler["std"] + scaler["mean"]
        for step in range(7):
            origin = pd.Timestamp(meta["forecast_origin"]); rows.append({**meta, "task": task, "forecast_step": step + 1, "target_date": (origin + pd.Timedelta(days=step)).strftime("%Y-%m-%d"), "actual": float(actual[step]), "prediction": float(prediction[step])})
    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(output / "mamba_predictions.csv", index=False)
    metrics = metrics_from_predictions(pred_df) if not pred_df.empty else pd.DataFrame()
    metrics.to_csv(output / "mamba_metrics.csv", index=False)
    series_metrics_from_predictions(pred_df).to_csv(output / "mamba_series_metrics.csv", index=False)
    sensitivity, sensitivity_summary = sensitivity_metrics(pred_df, quality_flags(base.parent)); sensitivity.to_csv(output / "mamba_sensitivity_metrics.csv", index=False)
    losses = pd.DataFrame(loss_rows); losses.to_csv(output / "mamba_loss_history.csv", index=False)
    viz = output / "visualizations"; viz.mkdir()
    if not losses.empty:
        fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(losses.epoch, losses.train_loss, marker="o", label="train"); ax.plot(losses.epoch, losses.validation_loss, marker="o", label="validation"); ax.set_xlabel("Epoch"); ax.set_ylabel("Scaled MSE"); ax.set_title(f"Mamba loss — {task}"); ax.legend(); fig.tight_layout(); fig.savefig(viz / "loss_curves.png", dpi=200); plt.close(fig)
    result = {"config": config_out, "parameter_count": int(sum(p.numel() for p in model.parameters())), "train_samples": len(train_x), "validation_samples": len(val_x), "test_samples": len(test_x), "prediction_rows": len(pred_df), "best_validation_loss": best_val, "runtime_seconds": time.perf_counter() - started, "sensitivity_summary": sensitivity_summary, "metrics": metrics.to_dict("records")}
    (output / "mamba_metrics.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml")); parser.add_argument("--output-dir", type=Path, required=True); parser.add_argument("--task", choices=["rainfall", "river_level", "river_discharge"], required=True); parser.add_argument("--smoke-test", action="store_true"); parser.add_argument("--seed", type=int, default=20261014); parser.add_argument("--epochs", type=int, default=3); parser.add_argument("--inner-size", type=int, default=32); parser.add_argument("--state-size", type=int, default=16); parser.add_argument("--embedding-size", type=int, default=8); parser.add_argument("--batch-size", type=int, default=256); parser.add_argument("--learning-rate", type=float, default=0.001); parser.add_argument("--threads", type=int, default=4); parser.add_argument("--max-series", type=int, default=2); parser.add_argument("--max-samples", type=int, default=256); parser.add_argument("--max-val-samples", type=int, default=64); parser.add_argument("--max-test-samples", type=int, default=64); args = parser.parse_args(); print(json.dumps(run(args), indent=2, default=str))


if __name__ == "__main__": main()
