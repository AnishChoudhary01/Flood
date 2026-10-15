"""Trace extreme prepared values back to raw source records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def verify(config_path: Path) -> dict:
    root = config_path.parent.parent
    out = root / "outputs" / "hydrology" / "source_verification"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    nearby_frames = []

    # Assam baseline maximum is the maximum prepared daily mean.
    assam_path = root / "data" / "Assam_Riverlevel.csv"
    assam = pd.read_csv(assam_path)
    acol = [c for c in assam.columns if "River Water Level" in c][0]
    assam["value_numeric"] = pd.to_numeric(assam[acol], errors="coerce")
    assam["timestamp"] = pd.to_datetime(assam["Data Acquisition Time"], format="%d-%m-%Y %H:%M", errors="coerce")
    station = "NH17 Crossing Boko"
    day = assam[(assam["Station"] == station) & (assam["timestamp"].dt.date == pd.Timestamp("2024-12-13").date())].sort_values("_id")
    dedup = day.drop_duplicates(["Station", "timestamp"], keep="last")
    assam_daily_mean = float(dedup["value_numeric"].mean())
    records.append({"dataset": "Assam", "prepared_extreme": assam_daily_mean, "prepared_measurement_type": "river_level_daily_mean", "source_file": str(assam_path), "station": station, "date": "2024-12-13", "raw_rows_on_date": int(len(day)), "deduplicated_rows_on_date": int(len(dedup)), "raw_records_used_in_daily_mean": dedup[["_id", "Station", "District", "Latitude", "Longitude", "Agency", "Data Acquisition Time", acol, "value_numeric"]].to_dict("records"), "interpretation": "The prepared 110.285 m value is a daily mean. It is not a single source reading; one 814.285 m reading drives the mean while the remaining retained readings are 78.285 m."})
    raw_max = assam.loc[assam["value_numeric"].idxmax()]
    duplicate = assam[(assam["Station"] == raw_max["Station"]) & (assam["Data Acquisition Time"] == raw_max["Data Acquisition Time"])]
    records.append({"dataset": "Assam", "raw_maximum": float(raw_max["value_numeric"]), "measurement_type": "river_level", "source_file": str(assam_path), "station": raw_max["Station"], "timestamp": raw_max["timestamp"].isoformat(), "metadata": {key: raw_max.get(key) for key in ["District", "Agency", "Latitude", "Longitude", "River", "Basin", "RL_of_zeroGauge", "MeanSeaLevel", "Is_DischargeDataAvailable"]}, "same_station_timestamp_records": duplicate[["_id", "Station", "Data Acquisition Time", acol]].to_dict("records"), "interpretation": "Raw maximum is a duplicate-timestamp anomaly. The preparation rule retains the last source row, so this raw maximum is not silently clipped but is not necessarily the retained daily value."})
    nearby_frames.append(day.assign(dataset="Assam", source_file=assam_path.name))

    odisha_path = root / "data" / "Odisha_Riverlevel.csv"
    odisha = pd.read_csv(odisha_path)
    ocol = [c for c in odisha.columns if "River Water Discharge" in c][0]
    odisha["value_numeric"] = pd.to_numeric(odisha[ocol], errors="coerce")
    odisha["timestamp"] = pd.to_datetime(odisha["Data Acquisition Time"], format="%d-%m-%Y %H:%M", errors="coerce")
    extreme = odisha.loc[odisha["value_numeric"].idxmax()]
    nearby = odisha[(odisha["Station"] == extreme["Station"]) & (odisha["timestamp"].between(extreme["timestamp"] - pd.Timedelta(days=5), extreme["timestamp"] + pd.Timedelta(days=5)))].sort_values("timestamp")
    records.append({"dataset": "Odisha", "raw_maximum": float(extreme["value_numeric"]), "measurement_type": "river_discharge", "source_file": str(odisha_path), "station": extreme["Station"], "timestamp": extreme["timestamp"].isoformat(), "metadata": {key: extreme.get(key) for key in ["District", "Tehsil", "Agency", "Latitude", "Longitude", "River", "Basin", "Tributary", "Local River"]}, "nearby_records": nearby[["_id", "Station", "District", "Data Acquisition Time", ocol, "value_numeric"]].to_dict("records"), "interpretation": "A single raw daily discharge is 951089 m3/s; nearby values are approximately 905–1623 m3/s. It is preserved and requires source validation."})
    nearby_frames.append(nearby.assign(dataset="Odisha", source_file=odisha_path.name))

    nearby_all = pd.concat(nearby_frames, ignore_index=True)
    nearby_all.to_csv(out / "extreme_nearby_records.csv", index=False)
    (out / "extreme_source_report.json").write_text(json.dumps({"source_documentation": "The repository contains column-level unit labels but no exact source URL, instrument metadata, calibration document, or plausible-range specification. The OGD rainfall catalogue confirms that related rainfall catalogues can contain IMD/NRSC gridded data, but it does not verify these exact river exports.", "records": records}, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    for ax, group, title, ylabel in [(axes[0], day, "Assam NH17 Crossing Boko: source readings around prepared daily mean", "Water level (m)"), (axes[1], nearby, "Odisha NH-5 Road Bridge, Akhuapada: source discharge around extreme", "Discharge (m³/s)")]:
        ax.plot(group["timestamp"], group["value_numeric"], marker="o", linewidth=1)
        ax.set_title(title); ax.set_ylabel(ylabel); ax.tick_params(axis="x", rotation=30)
    axes[1].set_xlabel("Timestamp")
    fig.tight_layout(); fig.savefig(out / "extreme_source_traces.png", dpi=180); fig.savefig(out / "extreme_source_traces.pdf"); plt.close(fig)
    return {"output_directory": str(out), "records": len(records), "assam_daily_mean": assam_daily_mean, "assam_raw_maximum": float(raw_max["value_numeric"]), "odisha_raw_maximum": float(extreme["value_numeric"])}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml")); args = parser.parse_args()
    print(json.dumps(verify(args.config), indent=2))


if __name__ == "__main__":
    main()
