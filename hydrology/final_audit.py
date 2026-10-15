"""Final saved-artifact audit for Mamba, GRU, and persistence forecasts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ORIGIN_KEYS = ["sequence_type", "state_normalized", "series_id", "measurement_type", "split", "forecast_origin"]
KEYS = ORIGIN_KEYS + ["target_date", "forecast_step"]


def persistence_long(path: Path) -> pd.DataFrame:
    p = pd.read_csv(path)
    actual = p.melt(id_vars=ORIGIN_KEYS, value_vars=[f"actual_day_{i}" for i in range(1, 8)], var_name="a", value_name="actual")
    actual["forecast_step"] = actual.a.str.extract(r"(\d+)").astype(int)
    pred = p.melt(id_vars=ORIGIN_KEYS, value_vars=[f"prediction_day_{i}" for i in range(1, 8)], var_name="b", value_name="prediction")
    pred["forecast_step"] = pred.b.str.extract(r"(\d+)").astype(int)
    out = actual.merge(pred[ORIGIN_KEYS + ["forecast_step", "prediction"]], on=ORIGIN_KEYS + ["forecast_step"], validate="one_to_one")
    out["target_date"] = (pd.to_datetime(out.forecast_origin) + pd.to_timedelta(out.forecast_step - 1, unit="D")).dt.strftime("%Y-%m-%d")
    return out.drop(columns=["a", "b"], errors="ignore")


def standardize(frame: pd.DataFrame, model: str) -> pd.DataFrame:
    out = frame.copy()
    if "target_date" not in out:
        out["target_date"] = (pd.to_datetime(out.forecast_origin) + pd.to_timedelta(out.forecast_step - 1, unit="D")).dt.strftime("%Y-%m-%d")
    out["target_date"] = pd.to_datetime(out.target_date).dt.strftime("%Y-%m-%d")
    out["forecast_step"] = out.forecast_step.astype(int)
    out["model"] = model
    return out


def metrics(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, series_rows = [], []
    for (model, state, measurement, step), g in frame.groupby(["model", "state_normalized", "measurement_type", "forecast_step"], dropna=False):
        e = g.prediction - g.actual
        rows.append({"model": model, "state_normalized": state, "measurement_type": measurement, "forecast_step": int(step), "evaluated_forecasts": int(len(g)), "pooled_mae": float(e.abs().mean()), "pooled_rmse": float(np.sqrt((e ** 2).mean()))})
        for series, sg in g.groupby("series_id", dropna=False):
            se = sg.prediction - sg.actual
            series_rows.append({"model": model, "state_normalized": state, "measurement_type": measurement, "series_id": series, "forecast_step": int(step), "evaluated_forecasts": int(len(sg)), "mae": float(se.abs().mean()), "rmse": float(np.sqrt((se ** 2).mean())), "mean_error": float(se.mean())})
    day = pd.DataFrame(rows)
    series = pd.DataFrame(series_rows)
    if not series.empty:
        macro = series.groupby(["model", "state_normalized", "measurement_type", "forecast_step"], as_index=False).agg(series_count=("series_id", "nunique"), macro_series_mae=("mae", "mean"), macro_series_rmse=("rmse", "mean"))
        day = day.merge(macro, on=["model", "state_normalized", "measurement_type", "forecast_step"], how="left")
    overall = []
    for (model, state, measurement), g in frame.groupby(["model", "state_normalized", "measurement_type"], dropna=False):
        e = g.prediction - g.actual
        sg_rows = []
        for series_id, sg in g.groupby("series_id", dropna=False):
            se = sg.prediction - sg.actual; sg_rows.append((float(se.abs().mean()), float(np.sqrt((se ** 2).mean()))))
        overall.append({"model": model, "state_normalized": state, "measurement_type": measurement, "forecast_step": 0, "evaluated_forecasts": int(len(g)), "pooled_mae": float(e.abs().mean()), "pooled_rmse": float(np.sqrt((e ** 2).mean())), "series_count": len(sg_rows), "macro_series_mae": float(np.mean([x[0] for x in sg_rows])), "macro_series_rmse": float(np.mean([x[1] for x in sg_rows]))})
    return pd.concat([day, pd.DataFrame(overall)], ignore_index=True), series


def run(base: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    sequence = pd.read_csv(base / "forecasting_sequences.csv", parse_dates=["date"], low_memory=False)
    units = sequence[sequence.sequence_type.isin(["rainfall", "river_level", "river_discharge"])].groupby(["sequence_type", "measurement_unit"], dropna=False).size().reset_index(name="rows")
    p = persistence_long(base / "persistence_predictions.csv")
    task_dirs = {"rainfall": base / "mamba" / "rainfall" / "full", "river_level": base / "mamba" / "river_level" / "full", "river_discharge": base / "mamba" / "odisha_discharge" / "full"}
    common_parts, all_parts, key_reports, target_reports, target_value_reports = [], [], [], [], []
    for task, mdir in task_dirs.items():
        m = standardize(pd.read_csv(mdir / "mamba_predictions.csv"), "mamba")
        g = standardize(pd.read_csv(base / "gru" / "full" / "gru_predictions.csv"), "gru")
        g = g[g.measurement_type.eq(task)]
        pp = standardize(p[p.sequence_type.eq(task)], "persistence")
        model_sets = {name: set(map(tuple, frame[KEYS].astype(str).to_numpy())) for name, frame in [("mamba", m), ("gru", g), ("persistence", pp)]}
        common = set.intersection(*model_sets.values())
        union = set.union(*model_sets.values())
        key_reports.append({"task": task, "mamba_rows": len(m), "gru_rows": len(g), "persistence_rows": len(pp), "mamba_unique_keys": len(model_sets["mamba"]), "gru_unique_keys": len(model_sets["gru"]), "persistence_unique_keys": len(model_sets["persistence"]), "common_rows": len(common), "union_rows": len(union), "mamba_minus_gru": len(model_sets["mamba"] - model_sets["gru"]), "gru_minus_mamba": len(model_sets["gru"] - model_sets["mamba"]), "persistence_extra_vs_common": len(model_sets["persistence"] - common), "model_rows_missing_from_persistence": len((model_sets["mamba"] | model_sets["gru"]) - model_sets["persistence"])})
        mcommon = m[m[KEYS].astype(str).apply(tuple, axis=1).isin(common)].copy(); gcommon = g[g[KEYS].astype(str).apply(tuple, axis=1).isin(common)].copy(); pcommon = pp[pp[KEYS].astype(str).apply(tuple, axis=1).isin(common)].copy()
        target_join = mcommon[KEYS + ["actual"]].merge(gcommon[KEYS + ["actual"]], on=KEYS, suffixes=("_mamba", "_gru"), validate="one_to_one").merge(pcommon[KEYS + ["actual"]], on=KEYS, validate="one_to_one")
        target_join = target_join.rename(columns={"actual": "actual_persistence"})
        target_value_reports.append({"task": task, "rows": len(target_join), "mamba_vs_gru_mismatches_gt_1e-5": int((target_join.actual_mamba - target_join.actual_gru).abs().gt(1e-5).sum()), "mamba_vs_persistence_mismatches_gt_1e-5": int((target_join.actual_mamba - target_join.actual_persistence).abs().gt(1e-5).sum()), "max_abs_mamba_gru_difference": float((target_join.actual_mamba - target_join.actual_gru).abs().max()), "max_abs_mamba_persistence_difference": float((target_join.actual_mamba - target_join.actual_persistence).abs().max())})
        common_parts.extend([mcommon, gcommon, pcommon])
        all_parts.extend([m, g, pp])
        for model, frame in [("mamba", mcommon), ("gru", gcommon), ("persistence", pcommon)]:
            target_reports.append({"task": task, "model": model, "rows": len(frame), "unique_origins": len(frame[ORIGIN_KEYS].drop_duplicates()), "forecast_steps": sorted(frame.forecast_step.unique().tolist()), "missing_actuals": int(frame.actual.isna().sum()), "missing_predictions": int(frame.prediction.isna().sum()), "near_zero_actuals_abs_lt_1e-6": int((frame.actual.abs() < 1e-6).sum()), "near_zero_predictions_abs_lt_1e-6": int((frame.prediction.abs() < 1e-6).sum()), "negative_actuals_below_-1e-6": int((frame.actual < -1e-6).sum()), "negative_predictions_below_-1e-6": int((frame.prediction < -1e-6).sum()), "minimum_prediction": float(frame.prediction.min()), "maximum_prediction": float(frame.prediction.max()), "target_dates": int(frame.target_date.nunique())})
    common_frame = pd.concat(common_parts, ignore_index=True)
    all_frame = pd.concat(all_parts, ignore_index=True)
    verified, verified_series = metrics(common_frame)
    verified.to_csv(output / "verified_metrics.csv", index=False)
    verified_series.to_csv(output / "verified_series_metrics.csv", index=False)
    pd.DataFrame(key_reports).to_csv(output / "key_set_audit.csv", index=False)
    pd.DataFrame(target_reports).to_csv(output / "target_and_missingness_audit.csv", index=False)
    pd.DataFrame(target_value_reports).to_csv(output / "target_value_alignment_audit.csv", index=False)
    units.to_csv(output / "units_audit.csv", index=False)

    # Compare saved metrics against recomputation where files exist.
    discrepancy_rows = []
    for task, mdir in task_dirs.items():
        saved = pd.read_csv(mdir / "mamba_metrics.csv"); saved["model"] = "mamba"; saved["forecast_step"] = saved.forecast_step.str.extract(r"(\d+)").astype(int)
        fresh = verified[(verified.model == "mamba") & (verified.measurement_type == task)]
        for col in ["pooled_mae", "pooled_rmse", "macro_series_mae", "macro_series_rmse"]:
            if col in saved and col in fresh:
                left = saved.set_index(["state_normalized", "measurement_type", "forecast_step"])[col].sort_index(); right = fresh[fresh.forecast_step > 0].set_index(["state_normalized", "measurement_type", "forecast_step"])[col].sort_index(); joined = left.to_frame("saved").join(right.to_frame("recomputed"), how="outer"); discrepancy_rows.append({"task": task, "metric": col, "max_abs_difference": float((joined.saved - joined.recomputed).abs().max()), "missing_saved_rows": int(joined.saved.isna().sum()), "missing_recomputed_rows": int(joined.recomputed.isna().sum())})
    pd.DataFrame(discrepancy_rows).to_csv(output / "saved_metric_recalculation_audit.csv", index=False)

    # Representative actual-vs-predicted plots, selected by largest common sample count.
    plot_manifest = []
    for task in task_dirs:
        group_counts = common_frame[(common_frame.model == "mamba") & (common_frame.measurement_type == task)].groupby(["state_normalized", "series_id"]).size().sort_values(ascending=False)
        if group_counts.empty: continue
        state, series_id = group_counts.index[0]
        plot = common_frame[(common_frame.measurement_type == task) & (common_frame.state_normalized == state) & (common_frame.series_id == series_id)].copy()
        plot = plot.sort_values(["model", "forecast_origin", "forecast_step"]); plot.to_csv(output / f"{task}_representative_actual_predicted.csv", index=False)
        fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
        for ax, model in zip(axes, ["persistence", "gru", "mamba"]):
            q = plot[plot.model.eq(model)].copy(); q["target_date"] = pd.to_datetime(q.target_date); ax.plot(q.target_date, q.actual, label="actual", linewidth=1.0); ax.plot(q.target_date, q.prediction, label=model, linewidth=.9); metric = verified[(verified.model == model) & (verified.measurement_type == task) & (verified.forecast_step == 0) & (verified.state_normalized == state)].iloc[0]; ax.set_title(f"{model}: {state} | {series_id} | MAE {metric.pooled_mae:.3f} | RMSE {metric.pooled_rmse:.3f}"); ax.legend(); ax.grid(alpha=.2)
        unit = "rainfall unit unconfirmed" if task == "rainfall" else ("m" if task == "river_level" else "m³/s"); axes[-1].set_xlabel("Target date"); fig.suptitle(f"Actual versus predicted — {task} ({unit})"); fig.tight_layout(); fig.savefig(output / f"{task}_actual_vs_predicted.png", dpi=220); fig.savefig(output / f"{task}_actual_vs_predicted.pdf"); plt.close(fig); plot_manifest.append({"task": task, "state": state, "series_id": series_id, "selection": "largest common evaluated row count", "unit": unit})
    # Preserve the already-generated source flags and explicitly carry their audit status forward.
    flags = pd.read_csv(base / "mamba" / "rainfall" / "full" / "data_quality_flags.csv"); flags.to_csv(output / "data_quality_flags.csv", index=False)
    summary = {"common_origin_rows": int(len(common_frame)), "all_model_rows_including_duplicates": int(len(all_frame)), "key_set_audit": key_reports, "target_value_audit": target_value_reports, "target_audit": target_reports, "units": units.to_dict("records"), "plot_manifest": plot_manifest, "river_level_note": "Existing river-level regime shifts remain in the full evaluation; no stations or periods were removed.", "discharge_note": "The flagged Odisha discharge extreme remains preserved; its sensitivity exclusion count is recorded in each Mamba output and was zero in the evaluated test targets.", "metric_method": "All verified metrics are recomputed from common-origin saved predictions in physical units. Pooled metrics aggregate rows; macro metrics average per-series metrics.", "saved_metric_discrepancies": discrepancy_rows}
    (output / "final_audit_report.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    report_lines = ["# Final hydrological forecasting evaluation audit", "", f"Common aligned prediction rows across Mamba, GRU, and persistence: {len(common_frame):,}.", "", "All comparisons use exact forecast origin, target date, forecast step, state, series/station, split, and measurement type keys. Pooled metrics aggregate individual forecast rows; macro metrics average per-series metrics.", "", "## Findings", "", "- Persistence contains additional eligible origins for some series that were not model-eligible; those rows are excluded from fair three-model comparisons and quantified in `key_set_audit.csv`.", "- River-level distribution shifts and suspicious periods remain included in the primary results.", "- The flagged Odisha discharge extreme is preserved; it was not present in the evaluated test targets.", "- No source data or prior experiment artifacts were modified."]
    (output / "README.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--base", type=Path, required=True); parser.add_argument("--output", type=Path, required=True); args = parser.parse_args(); print(json.dumps(run(args.base, args.output), indent=2, default=str))


if __name__ == "__main__": main()
