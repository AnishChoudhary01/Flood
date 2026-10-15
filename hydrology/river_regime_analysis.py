"""Focused raw-data and regime study for priority river stations.

This script is descriptive only: it preserves source values and does not rewrite
prepared datasets, filter observations, or retrain models.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit import _river_measure_column, load_config
from prepare import enumerate_valid_windows


PRIORITY = {
    "Kerala": ["MANIYAR DAM", "KIDANGARA"],
    "Assam": ["NH17 CROSSING BOKO", "NH15 CROSSING DHANSIRIGHAT", "NH15 CROSSING FAKIRPARA TANGNI"],
}

# Candidate starts are evidence-led hypotheses only. They are not applied to the
# primary data or used to claim a better model; None means no defensible stable
# regime was selected from this descriptive pass.
CANDIDATE_REGIME_STARTS = {
    "KERALA::MANIYAR DAM": "2024-05-19",
    "KERALA::KIDANGARA": "2022-07-11",
    "ASSAM::NH17 CROSSING BOKO": None,
    "ASSAM::NH15 CROSSING DHANSIRIGHAT": "2024-06-01",
    "ASSAM::NH15 CROSSING FAKIRPARA TANGNI": None,
}


def station_key(state: str, name: str) -> str:
    return f"{state.upper()}::{name.strip().upper()}"


def longest_flat(values: pd.Series) -> int:
    if values.empty:
        return 0
    rounded = values.round(6)
    runs = (rounded != rounded.shift()).cumsum()
    return int(runs.value_counts().max())


def run(config_path: Path, output: Path) -> dict:
    config = load_config(config_path)
    input_dir = (config_path.parent / config["paths"]["input_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    river_files = {p.stem.replace("_Riverlevel", ""): p for p in input_dir.glob(config["paths"]["river_glob"])}
    prepared = pd.read_csv((config_path.parent / config["paths"]["output_dir"]) / "river_daily_prepared.csv", parse_dates=["date"])
    sequence = pd.read_csv((config_path.parent / config["paths"]["output_dir"]) / "forecasting_sequences.csv", parse_dates=["date"])
    report = json.loads(((config_path.parent / config["paths"]["output_dir"]) / "data_quality_report.json").read_text(encoding="utf-8"))
    specs = {(x["state_normalized"], x["station_id"]): x for x in report["forecasting_design"]["river_valid_windows"] if x["measurement_type"] == "river_level"}
    summaries, changes, coverage, metadata, options = [], [], [], [], []
    for state, names in PRIORITY.items():
        path = river_files.get(state)
        if path is None:
            continue
        raw = pd.read_csv(path, low_memory=False)
        measure_col, measure_type, unit = _river_measure_column(list(raw.columns))
        raw["timestamp"] = pd.to_datetime(raw["Data Acquisition Time"], format="%d-%m-%Y %H:%M", errors="coerce")
        raw["value_numeric"] = pd.to_numeric(raw[measure_col], errors="coerce")
        raw["station_norm"] = raw["Station"].astype(str).str.strip().str.upper()
        for name in names:
            station = raw[raw.station_norm.eq(name)].copy().sort_values("timestamp")
            if station.empty:
                continue
            sid = station_key(state, name)
            station["date"] = station.timestamp.dt.normalize()
            daily = station.dropna(subset=["date", "value_numeric"]).groupby("date").agg(mean=("value_numeric", "mean"), minimum=("value_numeric", "min"), maximum=("value_numeric", "max"), last=("value_numeric", "last"), observations=("value_numeric", "size")).reset_index()
            daily["delta"] = daily["mean"].diff()
            daily["relative_delta"] = daily.delta / daily["mean"].shift(1).abs().replace(0, np.nan)
            daily["flat_run"] = (daily["mean"].round(6) != daily["mean"].round(6).shift()).cumsum()
            flat_max = int(daily["flat_run"].value_counts().max()) if not daily.empty else 0
            gaps = daily.date.diff().dt.days.dropna()
            raw_out = station[[c for c in ["State", "District", "Station", "River", "Latitude", "Longitude", "Data Acquisition Time", measure_col, "measurement_type", "measurement_unit", "timestamp"] if c in station.columns]]
            raw_out.to_csv(output / f"{state.lower()}_{name.lower().replace(' ', '_')}_raw.csv", index=False)
            daily.to_csv(output / f"{state.lower()}_{name.lower().replace(' ', '_')}_daily.csv", index=False)
            metadata.append({"state": state, "station_id": sid, "source_file": path.name, "measurement_type": measure_type, "measurement_unit": unit, "measurement_column": measure_col, "metadata_rows": int(len(station)), "district_values": sorted(station.District.dropna().astype(str).unique().tolist()), "river_values": sorted(station.River.dropna().astype(str).unique().tolist()), "latitude_values": sorted(station.Latitude.dropna().astype(float).unique().tolist()), "longitude_values": sorted(station.Longitude.dropna().astype(float).unique().tolist()), "agency_values": sorted(station.Agency.dropna().astype(str).unique().tolist()), "discharge_available_values": sorted(station.Is_DischargeDataAvailable.dropna().astype(str).unique().tolist()), "zero_gauge_values": sorted(station.RL_of_zeroGauge.dropna().astype(str).unique().tolist()), "mean_sea_level_values": sorted(station.MeanSeaLevel.dropna().astype(str).unique().tolist()), "tehsil_values": sorted(station.Tehsil.dropna().astype(str).unique().tolist()), "basin_values": sorted(station.Basin.dropna().astype(str).unique().tolist())})
            top = daily.dropna(subset=["delta"]).assign(abs_delta=lambda x: x.delta.abs()).sort_values("abs_delta", ascending=False).head(10)
            for _, row in top.iterrows():
                changes.append({"state": state, "station_id": sid, "date": row.date.strftime("%Y-%m-%d"), "daily_mean": float(row["mean"]), "previous_daily_mean": float(row["mean"] - row.delta), "delta": float(row.delta), "observations": int(row.observations), "evidence_type": "largest absolute daily mean change; candidate only"})
            station_spec = specs.get((state, sid), {})
            seq_g = sequence[(sequence.sequence_type == "river_level") & (sequence.state_normalized == state) & (sequence.series_id == sid)].copy()
            observed = seq_g.set_index("date")["observed_mask"].astype(bool).sort_index() if not seq_g.empty else pd.Series(dtype=bool)
            windows = enumerate_valid_windows(observed, config) if not observed.empty else []
            counts = {s: sum(x["split"] == s for x in windows) for s in ("train", "validation", "test")}
            options.append({"experiment": "original_all_data", "state": state, "station_id": sid, "candidate_start": None, "justification": "Primary chronological experiment; all available calendarized observations retained.", "train_windows": counts["train"], "validation_windows": counts["validation"], "test_windows": counts["test"], "total_windows": len(windows)})
            candidate_start = CANDIDATE_REGIME_STARTS.get(sid)
            if candidate_start is not None:
                candidate_observed = observed[observed.index >= pd.Timestamp(candidate_start)]
                candidate_windows = enumerate_valid_windows(candidate_observed, config) if not candidate_observed.empty else []
                candidate_counts = {s: sum(x["split"] == s for x in candidate_windows) for s in ("train", "validation", "test")}
                options.append({"experiment": "candidate_stable_regime_not_adopted", "state": state, "station_id": sid, "candidate_start": candidate_start, "justification": "Persistent level regime begins after a large step and/or long outage; requires metadata confirmation before use.", "train_windows": candidate_counts["train"], "validation_windows": candidate_counts["validation"], "test_windows": candidate_counts["test"], "total_windows": len(candidate_windows)})
            bounds = station_spec.get("date_boundaries", {})
            for split in ("train", "validation", "test"):
                if split == "train": sel = seq_g.date <= pd.Timestamp(bounds.get("train_end", "1900-01-01"))
                elif split == "validation": sel = (seq_g.date > pd.Timestamp(bounds.get("train_end", "1900-01-01"))) & (seq_g.date <= pd.Timestamp(bounds.get("validation_end", "1900-01-01")))
                else: sel = (seq_g.date > pd.Timestamp(bounds.get("validation_end", "1900-01-01"))) & (seq_g.date <= pd.Timestamp(bounds.get("test_end", "1900-01-01")))
                vals = seq_g.loc[sel & seq_g.observed_mask.eq(1), "value"]
                coverage.append({"state": state, "station_id": sid, "split": split, "first_raw_timestamp": station.timestamp.min(), "last_raw_timestamp": station.timestamp.max(), "first_daily_date": daily.date.min(), "last_daily_date": daily.date.max(), "raw_rows": int(len(station)), "observed_days": int(len(daily)), "maximum_daily_gap_days": int(gaps.max()) if len(gaps) else 0, "longest_daily_flat_run": flat_max, "valid_windows": counts.get(split, 0), "valid_value_count": int(len(vals)), "value_mean": float(vals.mean()) if len(vals) else None, "value_std": float(vals.std(ddof=0)) if len(vals) else None, "value_min": float(vals.min()) if len(vals) else None, "value_max": float(vals.max()) if len(vals) else None, "split_boundaries": json.dumps(bounds)})
            summaries.append({"state": state, "station_id": sid, "raw_rows": int(len(station)), "raw_first_timestamp": station.timestamp.min(), "raw_last_timestamp": station.timestamp.max(), "daily_first_date": daily.date.min(), "daily_last_date": daily.date.max(), "observed_days": int(len(daily)), "missing_measurements": int(station.value_numeric.isna().sum()), "duplicate_station_timestamp_rows": int(station.duplicated(["Station", "timestamp"], keep=False).sum()), "maximum_daily_gap_days": int(gaps.max()) if len(gaps) else 0, "longest_daily_flat_run_days": flat_max, "valid_windows_total": int(len(windows)), "valid_windows_train": counts["train"], "valid_windows_validation": counts["validation"], "valid_windows_test": counts["test"], "split_boundaries": bounds})
            fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=False)
            axes[0].plot(station.timestamp, station.value_numeric, linewidth=.35, alpha=.7); axes[0].set_title(f"{state} — {name}: raw readings ({unit})"); axes[0].set_ylabel(unit); axes[0].grid(alpha=.2)
            axes[1].plot(daily.date, daily["mean"], linewidth=.8, label="daily mean"); axes[1].fill_between(daily.date, daily.minimum, daily.maximum, alpha=.2, label="daily min–max"); axes[1].set_title("Daily aggregate with within-day range"); axes[1].set_ylabel(unit); axes[1].set_xlabel("Date"); axes[1].legend(); axes[1].grid(alpha=.2)
            fig.tight_layout(); stem = f"{state.lower()}_{name.lower().replace(' ', '_')}"; fig.savefig(output / f"{stem}_raw_daily.png", dpi=220); fig.savefig(output / f"{stem}_raw_daily.pdf"); plt.close(fig)
    pd.DataFrame(summaries).to_csv(output / "station_summary.csv", index=False)
    pd.DataFrame(changes).to_csv(output / "candidate_change_points.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "split_distributions_and_windows.csv", index=False)
    pd.DataFrame(metadata).to_csv(output / "station_metadata_and_units.csv", index=False)
    pd.DataFrame(options).to_csv(output / "experiment_options_and_window_counts.csv", index=False)
    result = {"priority_stations": list(sum(([station_key(s, n) for n in ns] for s, ns in PRIORITY.items()), [])), "source_files": {k: str(v) for k, v in river_files.items()}, "analysis_note": "Candidate changes are ranked daily changes, not automatic breakpoints; no source values were removed or modified.", "outputs": sorted(p.name for p in output.iterdir())}
    (output / "analysis_manifest.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml")); parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(); output = args.output or ((args.config.parent / load_config(args.config)["paths"]["output_dir"]).resolve() / "river_regime_analysis"); print(json.dumps(run(args.config, output), indent=2, default=str))


if __name__ == "__main__": main()
