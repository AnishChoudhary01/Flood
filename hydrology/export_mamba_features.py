"""Export hidden Mamba representations for downstream multimodal integration.

This module only loads existing checkpoints and replays existing forecasting
windows. It does not train, alter, or regenerate hydrological predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

# The hydrology scripts are designed to run from their own directory.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mamba_model import MambaForecaster  # noqa: E402
from prepare import load_config  # noqa: E402
from run_gru import build_samples, build_scalers  # noqa: E402


TASKS = {
    "rainfall": "mamba/rainfall/full",
    "river_level": "mamba/river_level/full",
    "river_discharge": "mamba/odisha_discharge/full",
}


def load_specs(report: dict[str, Any]) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    specs: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for item in report["forecasting_design"]["rainfall_valid_windows"]:
        specs[("rainfall", item["state_normalized"], item["district_alias_normalized"], "rainfall")] = item
    for item in report["forecasting_design"]["river_valid_windows"]:
        key = (item["measurement_type"], item["state_normalized"], item["station_id"], item["measurement_type"])
        specs[key] = item
    return specs


def decode_series_mapping(raw: dict[str, int]) -> dict[tuple[str, str, str, str], int]:
    decoded = {}
    for joined, index in raw.items():
        parts = tuple(joined.split("|"))
        if len(parts) != 4:
            raise ValueError(f"Unexpected checkpoint series key: {joined!r}")
        decoded[parts] = int(index)
    return decoded


def load_checkpoint(path: Path) -> tuple[MambaForecaster, dict[str, Any], dict[tuple[str, str, str, str], int]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    mapping = decode_series_mapping(checkpoint["series_to_index"])
    model = MambaForecaster(
        num_series=int(config["series_count"]),
        horizon=int(config["horizon_days"]),
        inner_size=int(config["inner_size"]),
        state_size=int(config["state_size"]),
        embedding_size=int(config["embedding_size"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, config, mapping


def hidden_features(model: MambaForecaster, inputs: np.ndarray, series_ids: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            x = torch.from_numpy(inputs[start : start + batch_size])
            sid = torch.from_numpy(series_ids[start : start + batch_size])
            embedding = model.embedding(sid).unsqueeze(1).expand(-1, x.shape[1], -1)
            encoded_sequence = model.ssm(torch.cat([x, embedding], dim=-1))
            outputs.append(encoded_sequence[:, -1, :].cpu().numpy().astype("float32", copy=False))
    if not outputs:
        return np.empty((0, model.ssm.inner_size), dtype="float32")
    return np.concatenate(outputs, axis=0)


def build_metadata(metadata: list[dict[str, Any]], task: str, feature_dim: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    origins = pd.DataFrame(metadata)
    if origins.empty:
        origins["window_id"] = pd.Series(dtype="string")
        origins["feature_row"] = pd.Series(dtype="int64")
        return origins, pd.DataFrame()
    origins.insert(0, "window_id", [f"{task}:{i:08d}" for i in range(len(origins))])
    origins.insert(1, "feature_row", np.arange(len(origins), dtype=np.int64))
    origins["task"] = task
    origins["representation"] = "final_ssm_output_at_last_input_timestep"
    origins["feature_dim"] = int(feature_dim)
    step_rows = []
    for row in origins.itertuples(index=False):
        origin = pd.Timestamp(row.forecast_origin)
        for step in range(1, 8):
            step_rows.append({
                "window_id": row.window_id,
                "feature_row": int(row.feature_row),
                "task": task,
                "sequence_type": row.sequence_type,
                "measurement_type": row.measurement_type,
                "state_normalized": row.state_normalized,
                "series_id": row.series_id,
                "split": row.split,
                "forecast_origin": row.forecast_origin,
                "forecast_step": step,
                "target_date": (origin + pd.Timedelta(days=step - 1)).strftime("%Y-%m-%d"),
            })
    return origins, pd.DataFrame(step_rows)


def export_task(task: str, model_root: Path, sequences: pd.DataFrame, specs: dict[tuple[str, str, str, str], dict[str, Any]], config: dict[str, Any], output_root: Path) -> dict[str, Any]:
    checkpoint_path = model_root / TASKS[task] / "mamba_model.pt"
    model, model_config, series_to_index = load_checkpoint(checkpoint_path)
    scalers = build_scalers(sequences, specs)
    expected_keys = {key for key in scalers if key[0] == task}
    checkpoint_keys = set(series_to_index)
    if expected_keys != checkpoint_keys:
        raise ValueError(f"Checkpoint/data series mapping mismatch for {task}: data_only={expected_keys - checkpoint_keys}, checkpoint_only={checkpoint_keys - expected_keys}")

    task_dir = output_root / task
    task_dir.mkdir(parents=True, exist_ok=False)
    split_frames: list[np.ndarray] = []
    split_metadata: list[dict[str, Any]] = []
    split_counts: dict[str, int] = {}
    for split in ("train", "validation", "test"):
        x, _, ids, metadata = build_samples(sequences, specs, scalers, task, split, series_to_index, config)
        features = hidden_features(model, x, ids)
        if len(features) != len(metadata) or len(ids) != len(metadata):
            raise ValueError(f"Feature/metadata count mismatch for {task}/{split}")
        split_frames.append(features)
        split_metadata.extend(metadata)
        split_counts[split] = len(metadata)

    features = np.concatenate(split_frames, axis=0) if split_frames else np.empty((0, int(model_config["inner_size"])), dtype="float32")
    origin_metadata, forecast_metadata = build_metadata(split_metadata, task, features.shape[1])
    unit_map = (
        sequences[sequences["sequence_type"].eq(task)]
        .groupby(["sequence_type", "state_normalized", "series_id", "measurement_type"], dropna=False)["measurement_unit"]
        .first()
        .to_dict()
    )
    origin_metadata["measurement_unit"] = [unit_map[(row.sequence_type, row.state_normalized, row.series_id, row.measurement_type)] for row in origin_metadata.itertuples(index=False)]
    if not forecast_metadata.empty:
        forecast_metadata["measurement_unit"] = [unit_map[(row.sequence_type, row.state_normalized, row.series_id, row.measurement_type)] for row in forecast_metadata.itertuples(index=False)]
    np.save(task_dir / "hidden_representations.npy", features)
    embeddings = model.embedding.weight.detach().cpu().numpy().astype("float32", copy=True)
    np.save(task_dir / "series_embeddings.npy", embeddings)
    embedding_rows = []
    for key, index in sorted(series_to_index.items(), key=lambda item: item[1]):
        embedding_rows.append({"series_index": index, "sequence_type": key[0], "state_normalized": key[1], "series_id": key[2], "measurement_type": key[3]})
    pd.DataFrame(embedding_rows).to_csv(task_dir / "series_embeddings_metadata.csv", index=False)
    origin_metadata.to_csv(task_dir / "origin_metadata.csv", index=False)
    forecast_metadata.to_csv(task_dir / "forecast_metadata.csv", index=False)

    if not np.isfinite(features).all() or not np.isfinite(embeddings).all():
        raise ValueError(f"Non-finite exported feature values for {task}")
    if len(origin_metadata) != len(features) or len(forecast_metadata) != len(features) * 7:
        raise ValueError(f"Exported metadata alignment failure for {task}")
    if not set(origin_metadata["split"].unique()).issubset({"train", "validation", "test"}):
        raise ValueError(f"Unexpected split label for {task}")
    if origin_metadata["window_id"].duplicated().any() or forecast_metadata["window_id"].duplicated().sum() != len(features) * 6:
        raise ValueError(f"Stable window identifier failure for {task}")

    export_config = {
        "task": task,
        "checkpoint": str(checkpoint_path),
        "representation": "final SSM output at the last of 30 input timesteps, before the 7-day forecast head",
        "feature_shape": list(features.shape),
        "series_embedding_shape": list(embeddings.shape),
        "origin_count": int(len(features)),
        "split_counts": split_counts,
        "metadata_files": ["origin_metadata.csv", "forecast_metadata.csv", "series_embeddings_metadata.csv"],
        "feature_files": ["hidden_representations.npy", "series_embeddings.npy"],
        "model_config": model_config,
        "input_window_days": int(config["forecasting"]["input_window_days"]),
        "horizon_days": int(config["forecasting"]["horizon_days"]),
        "timestamp_note": "Daily dates preserved as date strings; source and aggregation timezone assumption is Asia/Kolkata.",
        "unit_note": "Rainfall measurement_unit remains unconfirmed; river_level is m; river_discharge is m3/s.",
        "validation": {"finite_features": True, "finite_embeddings": True, "feature_metadata_rows_match": True, "mapping_match": True, "forecast_steps_per_origin": 7},
    }
    (task_dir / "feature_config.json").write_text(json.dumps(export_config, indent=2), encoding="utf-8")
    return export_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SCRIPT_DIR / "config.yaml")
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "mamba" / "integration_features")
    args = parser.parse_args()
    config = load_config(args.config)
    model_root = (args.config.parent / config["paths"]["output_dir"]).resolve()
    sequences = pd.read_csv(model_root / "forecasting_sequences.csv", parse_dates=["date"], low_memory=False)
    report = json.loads((model_root / "data_quality_report.json").read_text(encoding="utf-8"))
    specs = load_specs(report)
    args.output_root.mkdir(parents=True, exist_ok=False)
    results = {task: export_task(task, model_root, sequences, specs, config, args.output_root) for task in TASKS}
    (args.output_root / "export_manifest.json").write_text(json.dumps({"tasks": results}, indent=2), encoding="utf-8")
    print(json.dumps({task: {"feature_shape": value["feature_shape"], "origin_count": value["origin_count"], "split_counts": value["split_counts"]} for task, value in results.items()}, indent=2))


if __name__ == "__main__":
    main()
