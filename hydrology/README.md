# Hydrological data preparation

This module audits and prepares the rainfall and river observations for a future forecasting experiment. It does not install modeling dependencies, create model code, or train models.

Run from the repository root:

```powershell
python hydrology/audit.py --config hydrology/config.yaml
python hydrology/prepare.py --config hydrology/config.yaml
```

The configuration uses paths relative to `hydrology/config.yaml`. The default input directory is `../data`; change it when running against another data location.

The preparation uses daily local dates under the documented Asia/Kolkata assumption. Rainfall retains original and normalized district names. River readings retain station identity and are aggregated per station and day. Hourly/sub-hourly water levels produce daily mean, minimum, maximum, last observed value, and observation count. Odisha discharge remains a separate `river_discharge` measurement type in m³/s.

Duplicate river station-timestamps are sorted deterministically by source file and source row; the last row is retained. Conflicting duplicate groups are reported. Rainfall duplicate district-date groups retain the first source row and are reported. Missing values and long gaps are not converted to zero or interpolated.

The generated configuration describes a future 30-day-input/7-day-output experiment, chronological splits, completeness thresholds, units, and valid-window counts. No forecasting windows are materialized and no models are trained at this stage.

The persistence baseline is run with:

```powershell
python hydrology/baselines.py --config hydrology/config.yaml
```

It repeats the last genuinely observed value available before each forecast origin. Forecasts are unavailable when that observation is older than the configured staleness limit. Splits are assigned using the complete seven-day target interval, and the generated calendarized sequence file uses `observed_mask=1` only for genuine observations.
