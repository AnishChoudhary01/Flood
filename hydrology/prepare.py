"""Prepare validated daily hydrological data; model training is intentionally absent."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from audit import _json_value, audit_rainfall, audit_river, discover, load_config


ALIASES = {
    "KAMRUP METRO": "KAMRUP METROPOLITAN",
    "PATTANAMTHITTA": "PATHANAMTHITTA",
    "TRISSUR": "THRISSUR",
    "BARAGARH": "BARGARH",
    "BALASORE (BALESHWAR)": "BALESHWAR",
    "BOLANGIR (BALANGIR)": "BALANGIR",
    "BOUDH": "BAUDH",
    "BAUDH (BAUDA)": "BAUDH",
    "KEONJHAR (KENDUJHAR)": "KENDUJHAR",
    "RAYAGARHA": "RAYAGADA",
    "NUAPARHA": "NUAPADA",
    "NABARANGPUR": "NABARANGAPUR",
    "SUBARNAPUR": "SONEPUR",
}


def _date_completeness(df: pd.DataFrame, keys: list[str], date_col: str) -> list[dict[str, Any]]:
    if df.empty:
        return []
    work = df.dropna(subset=[date_col]).copy()
    work["year"] = work[date_col].dt.year
    grouped = work.groupby(keys + ["year"], dropna=False)[date_col].agg(first="min", last="max", observed="nunique").reset_index()
    grouped["expected_calendar_days"] = (grouped["last"] - grouped["first"]).dt.days + 1
    grouped["completeness_between_first_last"] = grouped["observed"] / grouped["expected_calendar_days"]
    grouped["year_start"] = pd.to_datetime(grouped["year"].astype(str) + "-01-01")
    grouped["year_end"] = pd.to_datetime(grouped["year"].astype(str) + "-12-31")
    grouped["calendar_days_in_year"] = (grouped["year_end"] - grouped["year_start"]).dt.days + 1
    grouped["completeness_of_calendar_year"] = grouped["observed"] / grouped["calendar_days_in_year"]
    for col in ["first", "last", "year_start", "year_end"]:
        grouped[col] = grouped[col].dt.strftime("%Y-%m-%d")
    return grouped.to_dict("records")


def prepare_rainfall(paths: list[Path]) -> tuple[pd.DataFrame, dict[str, Any]]:
    reports, raw = audit_rainfall(paths)
    if raw.empty:
        raise RuntimeError("No valid rainfall files were discovered.")
    raw["district_alias_normalized"] = raw["district_normalized"].map(lambda x: ALIASES.get(x, x))
    raw["rainfall_unit"] = "unconfirmed"
    raw["rainfall_observed"] = raw["rainfall_numeric"].notna()
    raw = raw.sort_values(["state_normalized", "district_normalized", "date_parsed", "source_file", "source_row"])
    key = ["state_normalized", "district_normalized", "date_parsed"]
    raw["duplicate_district_date"] = raw.duplicated(key, keep=False)
    conflicts = raw.groupby(key, dropna=False)["rainfall_numeric"].nunique(dropna=True)
    conflict_count = int((conflicts > 1).sum())
    clean = raw.drop_duplicates(key, keep="first").copy()
    clean = clean.rename(columns={"State": "state_original", "District": "district_original", "Date": "date_original", "Agency_name": "agency_name", "Year": "year_source", "Month": "month_source", "Avg_rainfall": "rainfall_original"})
    columns = ["source_file", "source_row", "state_original", "state_normalized", "district_original", "district_normalized", "district_alias_normalized", "date_original", "date_parsed", "year_source", "month_source", "rainfall_original", "rainfall_numeric", "rainfall_unit", "rainfall_observed", "agency_name", "duplicate_district_date"]
    clean = clean[[c for c in columns if c in clean.columns]].sort_values(["state_normalized", "district_normalized", "date_parsed"])
    completeness = _date_completeness(clean.rename(columns={"date_parsed": "date"}), ["state_normalized", "district_normalized"], "date")
    return clean, {"file_reports": reports, "duplicate_conflicting_groups": conflict_count, "daily_completeness": completeness, "unit_status": "unconfirmed; no unit metadata found in source CSVs"}


def prepare_river(paths: list[Path], timezone: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    reports, raw = audit_river(paths)
    if raw.empty:
        raise RuntimeError("No valid river files were discovered.")
    raw = raw.sort_values(["source_file", "source_row"])
    raw["timestamp_local"] = raw["timestamp_parsed"].dt.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
    raw["date_local"] = raw["timestamp_local"].dt.normalize().dt.tz_localize(None)
    raw["district_original"] = raw["District"]
    raw["district_normalized"] = raw["District"].astype(str).str.strip().str.upper()
    raw["district_alias_normalized"] = raw["district_normalized"].map(lambda x: ALIASES.get(x, x))
    raw["state_normalized"] = raw["State"].astype(str).str.strip().str.title()
    raw["station_id"] = raw["state_normalized"].str.upper() + "::" + raw["Station"].astype(str).str.strip().str.upper()
    duplicate_key = ["station_id", "timestamp_parsed"]
    raw["duplicate_station_timestamp"] = raw.duplicated(duplicate_key, keep=False)
    grouped = raw.groupby(duplicate_key, dropna=False)["measurement_value_numeric"].nunique(dropna=True)
    conflict_count = int((grouped > 1).sum())
    # Deterministic rule: retain the last source row after sorting by source filename and row number.
    dedup = raw.drop_duplicates(duplicate_key, keep="last").copy()
    daily = dedup.dropna(subset=["date_local", "measurement_value_numeric"]).groupby(["state_normalized", "station_id", "Station", "district_original", "district_normalized", "district_alias_normalized", "River", "Latitude", "Longitude", "date_local", "measurement_type", "measurement_unit"], dropna=False).agg(
        measurement_mean=("measurement_value_numeric", "mean"),
        measurement_min=("measurement_value_numeric", "min"),
        measurement_max=("measurement_value_numeric", "max"),
        measurement_last=("measurement_value_numeric", "last"),
        last_observation_timestamp_local=("timestamp_local", "last"),
        last_observation_value=("measurement_value_numeric", "last"),
        observation_count=("measurement_value_numeric", "size"),
    ).reset_index().rename(columns={"date_local": "date"})
    daily["last_observation_timestamp_local"] = daily["last_observation_timestamp_local"].astype(str)
    daily["observation_present"] = True
    daily = daily.sort_values(["state_normalized", "station_id", "date"])
    tmp = daily.rename(columns={"date": "date_parsed"})
    gaps = tmp.groupby("station_id")["date_parsed"].diff().dt.days
    gap_report = tmp.assign(gap_days=gaps).groupby(["state_normalized", "station_id", "measurement_type"], dropna=False).agg(first_date=("date_parsed", "min"), last_date=("date_parsed", "max"), observed_days=("date_parsed", "nunique"), gaps_over_one_day=("gap_days", lambda x: int((x > 1).sum())), maximum_gap_days=("gap_days", "max")).reset_index()
    gap_report["first_date"] = gap_report["first_date"].dt.strftime("%Y-%m-%d")
    gap_report["last_date"] = gap_report["last_date"].dt.strftime("%Y-%m-%d")
    return daily, {"file_reports": reports, "duplicate_conflicting_groups": conflict_count, "duplicate_resolution": "last source row after deterministic source_file/source_row sort", "timezone_assumption": timezone, "station_gap_report": gap_report.to_dict("records"), "measurement_types": sorted(daily["measurement_type"].dropna().unique().tolist())}


def split_boundaries(start: pd.Timestamp, end: pd.Timestamp, fractions: dict[str, float]) -> dict[str, str]:
    span = (end - start).days
    train_end = start + pd.Timedelta(days=int(span * fractions["train"]))
    validation_end = train_end + pd.Timedelta(days=int(span * fractions["validation"]))
    return {"start": start.strftime("%Y-%m-%d"), "train_end": train_end.strftime("%Y-%m-%d"), "validation_end": validation_end.strftime("%Y-%m-%d"), "test_end": end.strftime("%Y-%m-%d")}


def enumerate_valid_windows(observed: pd.Series, config: dict[str, Any]) -> list[dict[str, Any]]:
    lookback = config["forecasting"]["input_window_days"]
    horizon = config["forecasting"]["horizon_days"]
    min_input = config["forecasting"]["minimum_input_completeness"]
    min_target = config["forecasting"]["minimum_target_completeness"]
    fractions = config["forecasting"]["split_fractions"]
    observed = observed.astype(bool).sort_index()
    if observed.empty:
        return []
    start, end = observed.index.min(), observed.index.max()
    calendar = pd.date_range(start, end, freq="D")
    values = observed.reindex(calendar, fill_value=False).to_numpy(dtype=np.int8)
    if len(values) < lookback + horizon:
        return []
    boundaries = split_boundaries(start, end, fractions)
    input_sums = np.convolve(values, np.ones(lookback, dtype=np.int8), mode="valid")
    target_sums = np.convolve(values, np.ones(horizon, dtype=np.int8), mode="valid")
    records = []
    for target_index in range(lookback, len(calendar) - horizon + 1):
        input_completeness = float(input_sums[target_index - lookback] / lookback)
        target_completeness = float(target_sums[target_index] / horizon)
        target_start = calendar[target_index]
        target_end = calendar[target_index + horizon - 1]
        if input_completeness < min_input or target_completeness < min_target:
            continue
        if target_end <= pd.Timestamp(boundaries["train_end"]):
            split = "train"
        elif target_start > pd.Timestamp(boundaries["train_end"]) and target_end <= pd.Timestamp(boundaries["validation_end"]):
            split = "validation"
        elif target_start > pd.Timestamp(boundaries["validation_end"]) and target_end <= pd.Timestamp(boundaries["test_end"]):
            split = "test"
        else:
            continue
        records.append({"target_start": target_start, "target_end": target_end, "split": split, "input_completeness": input_completeness, "target_completeness": target_completeness})
    return records


def count_windows(df: pd.DataFrame, series_keys: list[str], date_col: str, value_col: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    results = []
    for series, group in df.groupby(series_keys, dropna=False):
        observed = group.set_index(date_col)[value_col].notna().sort_index()
        records = enumerate_valid_windows(observed, config)
        counts = {split: sum(record["split"] == split for record in records) for split in ("train", "validation", "test")}
        boundaries = split_boundaries(observed.index.min(), observed.index.max(), config["forecasting"]["split_fractions"]) if not observed.empty else {}
        target_dates_by_split = {split: set() for split in ("train", "validation", "test")}
        for record in records:
            target_dates = set(pd.date_range(record["target_start"], record["target_end"], freq="D"))
            target_dates_by_split[record["split"]].update(target_dates)
            if record["split"] == "train":
                assert record["target_end"] <= pd.Timestamp(boundaries["train_end"])
            elif record["split"] == "validation":
                assert record["target_start"] > pd.Timestamp(boundaries["train_end"]) and record["target_end"] <= pd.Timestamp(boundaries["validation_end"])
            else:
                assert record["target_start"] > pd.Timestamp(boundaries["validation_end"]) and record["target_end"] <= pd.Timestamp(boundaries["test_end"])
        assert target_dates_by_split["train"].isdisjoint(target_dates_by_split["validation"])
        assert target_dates_by_split["train"].isdisjoint(target_dates_by_split["test"])
        assert target_dates_by_split["validation"].isdisjoint(target_dates_by_split["test"])
        thresholds = config["forecasting"]
        item = {key: (value.item() if hasattr(value, "item") else value) for key, value in zip(series_keys, series if isinstance(series, tuple) else (series,))}
        required = (("training", "train", thresholds["minimum_training_windows"]), ("validation", "validation", thresholds["minimum_validation_windows"]), ("test", "test", thresholds["minimum_test_windows"]))
        item.update({"date_boundaries": boundaries, "valid_windows": counts, "total_valid_windows": sum(counts.values()), "minimum_input_completeness": thresholds["minimum_input_completeness"], "minimum_target_completeness": thresholds["minimum_target_completeness"], "usable_for_modeling": all(counts[key] >= minimum for _, key, minimum in required), "insufficient_window_reasons": [name for name, key, minimum in required if counts[key] < minimum]})
        results.append(item)
    return results


def calendarize_rainfall(rainfall: pd.DataFrame) -> pd.DataFrame:
    frames = []
    keys = ["state_normalized", "district_alias_normalized"]
    for (state, series_id), group in rainfall.groupby(keys, dropna=False):
        dates = pd.date_range(group["date_parsed"].min(), group["date_parsed"].max(), freq="D")
        values = group.groupby("date_parsed", as_index=True)["rainfall_numeric"].first()
        out = pd.DataFrame({"date": dates})
        out["value"] = out["date"].map(values)
        out["sequence_type"] = "rainfall"
        out["state_normalized"] = state
        out["series_id"] = series_id
        out["district_alias_normalized"] = series_id
        out["station_id"] = pd.NA
        out["station_name"] = pd.NA
        out["measurement_type"] = "rainfall"
        out["measurement_unit"] = "unconfirmed"
        out["observation_count"] = out["value"].notna().astype(int)
        out["observed_mask"] = out["value"].notna().astype(int)
        out["quality_flag"] = np.where(out["observed_mask"].eq(1), "observed", "missing")
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def calendarize_river(river: pd.DataFrame) -> pd.DataFrame:
    frames = []
    keys = ["state_normalized", "station_id", "measurement_type"]
    for (state, station_id, measurement_type), group in river.groupby(keys, dropna=False):
        dates = pd.date_range(group["date"].min(), group["date"].max(), freq="D")
        values = group.set_index("date")["measurement_mean"]
        meta = group.iloc[0]
        out = pd.DataFrame({"date": dates})
        out["value"] = out["date"].map(values)
        out["sequence_type"] = measurement_type
        out["state_normalized"] = state
        out["series_id"] = station_id
        out["district_alias_normalized"] = meta["district_alias_normalized"]
        out["station_id"] = station_id
        out["station_name"] = meta["Station"]
        out["measurement_type"] = measurement_type
        out["measurement_unit"] = meta["measurement_unit"]
        out["observation_count"] = out["date"].map(group.set_index("date")["observation_count"]).fillna(0).astype(int)
        out["observed_mask"] = out["value"].notna().astype(int)
        out["quality_flag"] = np.where(out["observed_mask"].eq(1), "observed", "missing")
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    input_dir = (args.config.parent / config["paths"]["input_dir"]).resolve()
    output_dir = (args.config.parent / config["paths"]["output_dir"]).resolve()
    expected_outputs = {"rainfall_combined.csv", "river_daily_prepared.csv", "forecasting_sequences.csv", "data_quality_report.json", "forecasting_dataset_config.json", "persistence_predictions.csv", "persistence_metrics.csv", "persistence_metrics.json"}
    if output_dir.exists():
        unexpected = {p.name for p in output_dir.iterdir()} - expected_outputs
        if unexpected:
            raise FileExistsError(f"Refusing to overwrite unrelated files in output directory: {sorted(unexpected)}")
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
    rainfall_paths, river_paths = discover(input_dir, config)
    rainfall, rainfall_meta = prepare_rainfall(rainfall_paths)
    river, river_meta = prepare_river(river_paths, config["time"]["source_timezone_assumption"])
    sequences = pd.concat([calendarize_rainfall(rainfall), calendarize_river(river)], ignore_index=True)
    rainfall.to_csv(output_dir / "rainfall_combined.csv", index=False)
    river.to_csv(output_dir / "river_daily_prepared.csv", index=False)
    sequences.sort_values(["sequence_type", "state_normalized", "series_id", "date"]).to_csv(output_dir / "forecasting_sequences.csv", index=False)
    rainfall_windows = count_windows(rainfall.rename(columns={"date_parsed": "date", "rainfall_numeric": "value"}), ["state_normalized", "district_alias_normalized"], "date", "value", config)
    river_windows = count_windows(river.rename(columns={"measurement_mean": "value"}), ["state_normalized", "station_id", "measurement_type"], "date", "value", config)
    alignment_by_state = {}
    for state in sorted(set(rainfall["state_normalized"]) | set(river["state_normalized"])):
        rain_names = set(rainfall.loc[rainfall["state_normalized"] == state, "district_alias_normalized"].dropna())
        river_names = set(river.loc[river["state_normalized"] == state, "district_alias_normalized"].dropna())
        alignment_by_state[state] = {
            "matched_districts_by_documented_alias": sorted(rain_names & river_names),
            "rainfall_only_district_names": sorted(rain_names - river_names),
            "river_only_district_names": sorted(river_names - rain_names),
        }
    report = {
        "pipeline": "hydrological data preparation only; no model training",
        "config": str(args.config.resolve()), "input_directory": str(input_dir), "output_directory": str(output_dir),
        "rainfall": rainfall_meta, "river": river_meta,
        "alignment": {"resolution": "daily", "method": "documented district aliases only; station series remain separate", "documented_aliases": ALIASES, "by_state": alignment_by_state, "unresolved_relationships": "No arbitrary station-to-district hydrological association was created.", "rainfall_river_overlap": "Future modeling must use only date-overlapping series after station review."},
        "forecasting_design": {"input_window_days": config["forecasting"]["input_window_days"], "horizon_days": config["forecasting"]["horizon_days"], "split_rule": "chronological; every seven-day target interval must fit wholly within one split; input context may precede the split; no random split; no interpolation; scalers fit on training observations only", "thresholds": {key: config["forecasting"][key] for key in ("minimum_input_completeness", "minimum_target_completeness", "minimum_training_windows", "minimum_validation_windows", "minimum_test_windows", "maximum_observation_staleness_days")}, "rainfall_valid_windows": rainfall_windows, "river_valid_windows": river_windows},
        "row_counts": {"rainfall_output": int(len(rainfall)), "river_daily_output": int(len(river)), "calendarized_sequence_rows": int(len(sequences)), "river_by_measurement_type": river.groupby("measurement_type").size().to_dict()},
    }
    (output_dir / "data_quality_report.json").write_text(json.dumps(report, indent=2, default=_json_value), encoding="utf-8")
    (output_dir / "forecasting_dataset_config.json").write_text(json.dumps({"config": config, "series_window_counts": {"rainfall": rainfall_windows, "river": river_windows}, "units": {"rainfall": "unconfirmed", "river_level": "m", "river_discharge": "m3/s"}, "missing_data": {"minimum_input_completeness": config["forecasting"]["minimum_input_completeness"], "minimum_target_completeness": config["forecasting"]["minimum_target_completeness"], "policy": "retain missingness; no long-gap interpolation; masks are explicit in forecasting_sequences.csv; observation_count is zero on missing calendar dates"}, "normalization": "No normalization performed during preparation; future scalers must be fitted on training observations only."}, indent=2, default=_json_value), encoding="utf-8")
    print(json.dumps({"output_directory": str(output_dir), "rainfall_rows": len(rainfall), "river_daily_rows": len(river), "rainfall_valid_series": len(rainfall_windows), "river_valid_series": len(river_windows)}, indent=2))


if __name__ == "__main__":
    main()
