# Hydrological Uncertainty Branch — Phase 2 Summary

Status: complete for the current research phase. No Mamba checkpoints, forecasts, uncertainty outputs, or training scripts were modified.

## Selected methods

| Task | Selected method | Rationale |
|---|---|---|
| Rainfall | Missingness-conditioned hierarchical empirical intervals | Best coverage/width tradeoff among tested methods. |
| River level | Split-conformal intervals, provisional | Better width/coverage tradeoff than the improved empirical method, but Assam remains seriously undercalibrated. |
| Odisha discharge | Original empirical residual intervals | Best practical balance; conformal intervals were much wider for only a modest coverage gain. |

All reported coverage targets are nominal 90%. Because these are dependent time-series observations, conformal results do not carry formal iid/distribution-free guarantees.

## Baseline versus Phase 2A.1

| Task | Baseline coverage | Baseline width (avg / median) | Selected coverage | Selected width (avg / median) |
|---|---:|---:|---:|---:|
| Rainfall | 82.55% | 28.21 / 26.07 | 85.91% | 33.56 / 31.15 |
| River level | 52.93% | 1.19 / 0.67 | 65.32% | 10.12 / 12.22 |
| Odisha discharge | 84.93% | 252.34 / 32.26 | 84.93% | 252.34 / 32.26 |

Coverage remains below the nominal 90% level for all selected methods.

## Missingness findings

Coverage for complete versus partially observed 30-day input windows:

| Task | Complete windows | Partial windows |
|---|---:|---:|
| Rainfall, selected empirical | 83.69% | 74.17% |
| River level, selected conformal | 58.16% overall; Assam 17.06%, Kerala 84.67% | 34.75% overall; Assam 36.80%, Kerala 70.50% |
| Odisha discharge, selected baseline | 85.01% | 77.33% |

Missingness-conditioned intervals improved several rainfall and discharge groups, but missingness alone did not explain the severe Assam river-level failure. Assam complete windows remain especially problematic.

## Hierarchical pooling findings

- Rainfall series-level missingness pools covered 86.33% of assigned test rows; state-level fallback covered 84.37%.
- River-level series-level pools were unreliable, with approximately 1.47% coverage for assigned rows. State/task pooling improved coverage to roughly 76%, but remained below target.
- Discharge state-level fallback achieved approximately 89.06% coverage on its assigned subset, while the dominant series-level pools remained around 82.6%.

Pooling levels and calibration counts are recorded per interval in:

[Phase 2A.1 pooling statistics](C:/Users/anish/Downloads/Flood/hydrology/mamba/integration_features/uncertainty_phase2a1)

## Negative-value diagnostics

No predictions or interval bounds were clipped.

| Task / selected method | Negative predictions | Negative lower bounds | Negative upper bounds |
|---|---:|---:|---:|
| Rainfall / conditional empirical | 4,135 | 66,784 | 0 |
| River level / split conformal | 15 | 3,857 | 0 |
| Odisha discharge / baseline empirical | 21,506 | 196,610 | 6,359 |

These violations reflect existing source/prediction behavior and residual calibration. Physical-domain constraints were not imposed.

## Methodological limitations

- Validation residuals were also used for Mamba checkpoint selection, so calibration is not fully independent of model selection.
- River-level intervals, especially Assam, are not calibrated enough for operational use.
- Per-series residual pools can be unstable when validation counts are small.
- Missingness conditioning improves some groups but does not fully model uncertainty caused by missing observations.
- Discharge widths are heavy-tailed: average widths are much larger than medians.
- The conformal implementation respects finite-sample ordering, but temporal dependence prevents formal iid coverage claims.
- Hidden-feature uncertainty was not estimated because the Mamba models are deterministic and there are no dropout or ensemble checkpoints.

## Research-integration status

The branch is suitable for exploratory research integration with explicit method labels, coverage diagnostics, missingness indicators, pooling levels, and interval widths. It should not be presented as calibrated 90% predictive uncertainty, particularly for Assam river level.

Primary artifacts remain under:

- [Phase 2 baseline uncertainty](C:/Users/anish/Downloads/Flood/hydrology/mamba/integration_features/uncertainty)
- [Phase 2A.1 uncertainty comparisons](C:/Users/anish/Downloads/Flood/hydrology/mamba/integration_features/uncertainty_phase2a1)
