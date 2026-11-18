"""Create a non-destructive companion notebook with appended MSSDF feature extraction cells."""
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks-2" / "MSSDF_ConvLSTM_UNet_Improved_WeightedBCE_Dice.ipynb"
DEST = ROOT / "notebooks-2" / "MSSDF_ConvLSTM_UNet_Improved_WeightedBCE_Dice_Feature_Extraction.ipynb"

MARKDOWN = """## Phase 1 feature extraction (read-only; do not retrain)

This section uses the improved weighted-BCE+Dice checkpoints produced by this notebook, the latest Strategy B test manifest, and the train-only normalization statistics. It does not train, fine-tune, transfer weights, or regenerate prediction CSVs. In Colab, run the improved notebook's setup/preflight/architecture/dataset cells (cells 1, 3, 5, and 7), skip its training cells (11, 13, and 15), then run these four appended cells manually.
"""

SETUP = r"""
# Read-only extraction setup. Required state from the improved notebook above:
# BASE, OUT, MANIFEST, MANIFEST_PATH, PREP, STATES, DEVICE, ImprovedDataset, and Model.
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd
import torch

FEATURE_ROOT = BASE / "Integration_Features"
FEATURE_ROOT.mkdir(parents=True, exist_ok=True)
FEATURE_BATCH = 2
FEATURE_SPLIT = "test"

def stable_patch_id(row, position):
    for name in ("patch_id", "sample_id", "sample_key", "id"):
        if name in row.index and pd.notna(row[name]) and str(row[name]).strip():
            return str(row[name])
    fields = [str(row.get(k, "")) for k in ("state", "input_years", "target_year", "row", "col")]
    fields.append(str(position))
    return hashlib.sha1("|".join(fields).encode("utf-8")).hexdigest()

def test_frame(state):
    frame = MANIFEST[(MANIFEST.state == state) & (MANIFEST.split == FEATURE_SPLIT)].reset_index(drop=True).copy()
    if frame.empty:
        raise ValueError(f"No Strategy B test samples found for {state}")
    frame.insert(0, "sample_position", np.arange(len(frame), dtype=np.int64))
    frame.insert(1, "stable_patch_id", [stable_patch_id(row, i) for i, (_, row) in enumerate(frame.iterrows())])
    frame["checkpoint_id"] = f"{state}/Improved_Model_WeightedBCE_Dice/best_model.pt"
    frame["feature_split"] = FEATURE_SPLIT
    return frame

def load_improved_checkpoint(state):
    checkpoint_path = OUT / state / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("state") not in (None, state):
        raise ValueError(f"Checkpoint state mismatch: {checkpoint.get('state')}")
    model = Model().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint_path, checkpoint

print("Feature root:", FEATURE_ROOT)
print("Improved checkpoint root:", OUT)
print("Strategy B manifest:", MANIFEST_PATH)
print("Train-only normalization:", PREP / "normalization_statistics_train_only.csv")
"""

EXTRACT = r"""
def extract_read_only(model, batch):
    # Exact graph of Model.forward, retaining intermediate maps without changing weights.
    s1, s2, dem = (batch["s1"].to(DEVICE, non_blocking=True),
                   batch["s2"].to(DEVICE, non_blocking=True),
                   batch["dem"].to(DEVICE, non_blocking=True))
    dem_levels = model.dem(dem)
    fused_time, s1_time, s2_time = [], [], []
    for t in range(s1.size(1)):
        a = model.s1(s1[:, t])
        b = model.s2(s2[:, t])
        f = model.f([a, b, dem_levels])
        s1_time.append(a)
        s2_time.append(b)
        fused_time.append(f)
    temporal = model.t(torch.stack([z[4] for z in fused_time], dim=1))
    decoder = []
    x = temporal
    for i in range(4):
        skip = fused_time[-1][3 - i]
        x = torch.nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = model.d[i](torch.cat([x, skip], dim=1))
        decoder.append(x)
    logits = model.head(x)
    return {
        "s1": [torch.stack([z[level] for z in s1_time], dim=1) for level in range(5)],
        "s2": [torch.stack([z[level] for z in s2_time], dim=1) for level in range(5)],
        "dem": dem_levels,
        "fused": [torch.stack([z[level] for z in fused_time], dim=1) for level in range(5)],
        "temporal": temporal,
        "decoder": decoder,
        "probability": torch.sigmoid(logits),
        "target": batch["target"].to(DEVICE),
    }

def save_array(path, value):
    array = value.detach().cpu().numpy().astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise FloatingPointError(f"Non-finite output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)
    return list(array.shape)

def selected_threshold(state):
    comparison = OUT / state / "test_comparison.csv"
    if not comparison.exists():
        raise FileNotFoundError(comparison)
    frame = pd.read_csv(comparison)
    row = frame[frame["split"].eq("test_selected")]
    if row.empty:
        raise ValueError(f"Missing test_selected threshold: {comparison}")
    return float(row.iloc[0]["threshold"])

def extract_state_features(state):
    frame = test_frame(state)
    model, checkpoint_path, checkpoint = load_improved_checkpoint(state)
    threshold = selected_threshold(state)
    state_root = FEATURE_ROOT / state
    for name in ("modality_features", "fused_features", "temporal_features",
                 "decoder_features", "predictions", "metadata"):
        (state_root / name).mkdir(parents=True, exist_ok=True)
    frame.to_csv(state_root / "metadata" / "sample_metadata.csv", index=False)
    loader = torch.utils.data.DataLoader(
        ImprovedDataset(frame, state), batch_size=FEATURE_BATCH,
        shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    batch_rows, layer_shapes = [], {}
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            start = batch_index * FEATURE_BATCH
            stop = start + int(batch["target"].shape[0])
            tag = f"batch_{batch_index:06d}.npy"
            out = extract_read_only(model, batch)
            files = {}
            for modality in ("s1", "s2"):
                for level, value in enumerate(out[modality]):
                    key = f"modality_features/{modality}/level_{level}"
                    rel = Path(key) / tag
                    layer_shapes[key] = save_array(state_root / rel, value)
                    files[key] = str(rel)
            for level, value in enumerate(out["dem"]):
                key = f"modality_features/dem/level_{level}"
                rel = Path(key) / tag
                layer_shapes[key] = save_array(state_root / rel, value)
                files[key] = str(rel)
            for level, value in enumerate(out["fused"]):
                key = f"fused_features/level_{level}"
                rel = Path(key) / tag
                layer_shapes[key] = save_array(state_root / rel, value)
                files[key] = str(rel)
            rel = Path("temporal_features") / tag
            layer_shapes["temporal_features"] = save_array(state_root / rel, out["temporal"])
            files["temporal_features"] = str(rel)
            for level, value in enumerate(out["decoder"]):
                key = f"decoder_features/decoder_{level}"
                rel = Path(key) / tag
                layer_shapes[key] = save_array(state_root / rel, value)
                files[key] = str(rel)
            outputs = {
                "predictions/probability_maps": out["probability"],
                "predictions/binary_masks": (out["probability"] >= threshold).to(torch.float32),
                "predictions/ground_truth_masks": (out["target"] > 0).to(torch.float32),
            }
            for key, value in outputs.items():
                rel = Path(key) / tag
                layer_shapes[key] = save_array(state_root / rel, value)
                files[key] = str(rel)
            batch_rows.append({
                "batch_index": batch_index, "sample_start": start,
                "sample_stop_exclusive": stop, "sample_count": stop - start, **files})
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    pd.DataFrame(batch_rows).to_csv(state_root / "metadata" / "batch_index.csv", index=False)
    layer_rows = []
    for layer, shape in layer_shapes.items():
        layer_rows.append({
            "feature_layer": layer, "sample_count": len(frame),
            "per_batch_tensor_shape": json.dumps(shape), "dtype": "float32",
            "spatial_shape": json.dumps(shape[-2:]) if len(shape) >= 4 else "",
            "channels": int(shape[-3]) if len(shape) >= 4 else "",
        })
    pd.DataFrame(layer_rows).to_csv(state_root / "metadata" / "feature_layers.csv", index=False)
    config = {
        "state": state,
        "architecture": {
            "s1_encoder": "Encoder(4): [32,64,128,192,288]",
            "s2_encoder": "Encoder(10): [32,64,128,192,288]",
            "dem_encoder": "Encoder(1): [32,64,128,192,288]",
            "fusion": "MSSDF-inspired level-wise softmax gated fusion",
            "convlstm": "ConvLSTM(288 channels, 8x8 bottleneck)",
            "decoder": "[Block(480,192), Block(320,128), Block(192,64), Block(96,32)]",
            "head": "Conv2d(32,1,1)",
        },
        "checkpoint": str(checkpoint_path),
        "checkpoint_state": checkpoint.get("state"),
        "dataset_manifest": str(MANIFEST_PATH),
        "split": FEATURE_SPLIT,
        "sample_count": len(frame),
        "patch_size": PATCH,
        "batch_size": FEATURE_BATCH,
        "threshold_for_binary_masks": threshold,
        "normalization": {
            "source": str(PREP / "normalization_statistics_train_only.csv"),
            "mode": "ImprovedDataset train-only per-state/per-modality/per-channel statistics",
        },
        "feature_layers": layer_rows,
        "metadata_files": [
            "metadata/sample_metadata.csv",
            "metadata/batch_index.csv",
            "metadata/feature_layers.csv",
        ],
        "extraction_date_utc": datetime.now(timezone.utc).isoformat(),
        "ordering": "Strategy B test manifest order; shuffle=False; stable_patch_id preserves mapping",
        "coordinate_policy": "Only manifest coordinate columns are preserved; no coordinates are invented.",
        "prediction_policy": "Probability maps, existing state-selected validation threshold masks, and matching ground truth masks.",
    }
    (state_root / "feature_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return {"state": state, "samples": len(frame), "threshold": threshold, "layers": len(layer_rows)}
"""

RUN = r"""
# Run manually after reviewing the cells above. This does not retrain or fine-tune.
EXTRACTION_SUMMARY = [extract_state_features(state) for state in STATES]
display(pd.DataFrame(EXTRACTION_SUMMARY))
"""

def main():
    nb = nbformat.read(SOURCE, as_version=4)
    nb.cells.extend([
        nbformat.v4.new_markdown_cell(MARKDOWN),
        nbformat.v4.new_code_cell(SETUP),
        nbformat.v4.new_code_cell(EXTRACT),
        nbformat.v4.new_code_cell(RUN),
    ])
    nb.metadata.setdefault("mssdf_feature_extraction", {})
    nb.metadata["mssdf_feature_extraction"].update({
        "source_notebook": SOURCE.name,
        "original_notebook_untouched": True,
        "execution_policy": "manual_in_colab_only",
    })
    nbformat.write(nb, DEST)
    print(f"Wrote {DEST}")
    print(f"Cells: {len(nb.cells)}; appended: 4")

if __name__ == "__main__":
    main()

