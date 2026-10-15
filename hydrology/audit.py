"""Audit hydrological inputs without modifying source data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

STATES = {"assam", "kerala", "odisha"}
RAINFALL_REQUIRED = {"State", "District", "Date", "Year", "Month", "Avg_rainfall", "Agency_name"}
RIVER_REQUIRED = {"State", "District", "Station", "Data Acquisition Time"}


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def discover(input_dir: Path, config: dict[str, Any]) -> tuple[list[Path], list[Path]]:
    rainfall, rivers = [], []
    river_glob = config["paths"]["river_glob"]
    for path in sorted(input_dir.glob(config["paths"]["rainfall_glob"])):
        if path.is_file() and "_riverlevel" not in path.name.lower():
            rainfall.append(path)
    for path in sorted(input_dir.glob(river_glob)):
        if path.is_file():
            rivers.append(path)
    return rainfall, rivers


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def audit_rainfall(paths: list[Path]) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    reports, frames = [], []
    for path in paths:
        df = pd.read_csv(path)
        date = pd.to_datetime(df.get("Date"), errors="coerce") if "Date" in df else pd.Series(dtype="datetime64[ns]")
        rainfall = pd.to_numeric(df.get("Avg_rainfall"), errors="coerce") if "Avg_rainfall" in df else pd.Series(dtype=float)
        valid = {str(c) for c in df.columns}
        report = {
            "file": str(path), "rows": int(len(df)),
            "columns": list(df.columns),
            "missing_required_columns": sorted(RAINFALL_REQUIRED - valid),
            "null_cells": int(df.isna().sum().sum()),
            "invalid_dates": int(date.isna().sum()),
            "negative_values": int((rainfall < 0).sum()),
            "date_min": _json_value(date.min()), "date_max": _json_value(date.max()),
            "district_count": int(df["District"].nunique(dropna=True)) if "District" in df else 0,
        }
        if {"District", "Date"}.issubset(df.columns):
            keys = df[["District", "Date"]].astype(str).agg("|".join, axis=1)
            report["duplicate_district_date_rows"] = int(keys.duplicated(keep=False).sum())
        else:
            report["duplicate_district_date_rows"] = None
        reports.append(report)
        if not (RAINFALL_REQUIRED - valid):
            out = df.copy()
            out["source_file"] = path.name
            out["source_row"] = range(1, len(out) + 1)
            out["date_parsed"] = date
            out["rainfall_numeric"] = rainfall
            out["state_normalized"] = out["State"].astype(str).str.strip().str.title()
            out["district_normalized"] = out["District"].astype(str).str.strip().str.upper()
            frames.append(out)
    return reports, pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _river_measure_column(columns: list[str]) -> tuple[str | None, str | None, str | None]:
    for column in columns:
        lower = column.lower()
        if "river water level" in lower:
            return column, "river_level", "m"
    for column in columns:
        lower = column.lower()
        if "river water discharge" in lower or ("discharge" in lower and "available" not in lower):
            return column, "river_discharge", "m3/s"
    return None, None, None


def audit_river(paths: list[Path]) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    reports, frames = [], []
    for path in paths:
        df = pd.read_csv(path)
        measure_col, measure_type, unit = _river_measure_column(list(df.columns))
        timestamp = pd.to_datetime(df.get("Data Acquisition Time"), format="%d-%m-%Y %H:%M", errors="coerce")
        values = pd.to_numeric(df[measure_col], errors="coerce") if measure_col else pd.Series([float("nan")] * len(df))
        out = df.copy()
        out["timestamp_parsed"] = timestamp
        out["measurement_value_numeric"] = values
        out["measurement_type"] = measure_type
        out["measurement_unit"] = unit
        out["source_file"] = path.name
        out["source_row"] = range(1, len(out) + 1)
        if "Station" in out and "Data Acquisition Time" in out:
            keys = out["Station"].astype(str) + "|" + out["Data Acquisition Time"].astype(str)
            duplicate_rows = int(keys.duplicated(keep=False).sum())
        else:
            duplicate_rows = None
        conflict_groups = 0
        if measure_col and {"Station", "timestamp_parsed"}.issubset(out.columns):
            grouped = out.groupby(["Station", "timestamp_parsed"], dropna=False)["measurement_value_numeric"].nunique(dropna=True)
            conflict_groups = int((grouped > 1).sum())
        reports.append({
            "file": str(path), "rows": int(len(df)), "columns": list(df.columns),
            "missing_required_columns": sorted(RIVER_REQUIRED - set(df.columns)),
            "measurement_column": measure_col, "measurement_type": measure_type, "unit": unit,
            "null_cells": int(df.isna().sum().sum()), "invalid_timestamps": int(timestamp.isna().sum()),
            "missing_measurements": int(values.isna().sum()), "negative_measurements": int((values < 0).sum()),
            "timestamp_min": _json_value(timestamp.min()), "timestamp_max": _json_value(timestamp.max()),
            "station_count": int(df["Station"].nunique(dropna=True)) if "Station" in df else 0,
            "duplicate_station_timestamp_rows": duplicate_rows,
            "conflicting_duplicate_groups": conflict_groups,
        })
        if measure_col and not (RIVER_REQUIRED - set(df.columns)):
            frames.append(out)
    return reports, pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_audit(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    input_dir = (config_path.parent / config["paths"]["input_dir"]).resolve()
    rainfall_paths, river_paths = discover(input_dir, config)
    rainfall_reports, rainfall = audit_rainfall(rainfall_paths)
    river_reports, river = audit_river(river_paths)
    return {
        "input_directory": str(input_dir),
        "rainfall_files": [str(p) for p in rainfall_paths],
        "river_files": [str(p) for p in river_paths],
        "rainfall_file_reports": rainfall_reports,
        "river_file_reports": river_reports,
        "rainfall_rows_loaded": int(len(rainfall)),
        "river_rows_loaded": int(len(river)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_audit(args.config)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=_json_value), encoding="utf-8")
    print(json.dumps({"rainfall_files": len(result["rainfall_files"]), "river_files": len(result["river_files"]), "output": str(args.output) if args.output else None}, indent=2))


if __name__ == "__main__":
    main()
