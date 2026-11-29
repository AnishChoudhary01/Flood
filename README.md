# Multi-Source Flood Detection and Prediction

A machine learning and remote sensing research project exploring how satellite imagery, rainfall, river water levels, and discharge observations can support flood analysis in India. The work spans data preparation, flood-event classification, satellite flood segmentation, hydrological forecasting, and experiments toward combining spatial and temporal features.

The tabular pipeline covers **Assam, Kerala, Odisha, and Uttar Pradesh**, with configured flood-event windows spanning 2018–2023. Satellite workflows focus on **Assam, Kerala, and Odisha**. Actual coverage depends on the available state, year, and source data.

## What this project includes

- **Data engineering and EDA:** clean and combine rainfall and river observations, build lagged and rolling features, and analyze coverage, missing values, and event/non-event patterns.
- **Flood-event classification:** train Random Forest and XGBoost baselines, evaluate temporal splits, and report feature importance.
- **Satellite flood mapping:** align Sentinel-1 radar, Sentinel-2 optical imagery, and digital elevation models (DEM); extract patches; and estimate flood extent using Siamese U-Net workflows.
- **Spatial and temporal deep learning:** build patch graphs for GNN + GRU classification and explore MSSDF-inspired multimodal encoders with a ConvLSTM bottleneck and U-Net decoder.
- **Hydrological forecasting:** compare persistence, GRU, and a custom Mamba-inspired selective state-space model using 30 days of observations to forecast the next 7 days.
- **Model diagnostics:** investigate class imbalance, underprediction, thresholds, missing observations, predictive intervals, and geographic prediction maps.
- **Multimodal integration research:** export features and audit whether satellite and hydrological records can be aligned by location, historical observation window, and checkpoint chronology.

## Workflow overview

| Workflow | Inputs | Methods | Outputs |
| --- | --- | --- | --- |
| Tabular flood analysis | Rainfall, river observations, event dates | EDA, Random Forest, XGBoost | Combined dataset, classification metrics, feature importance |
| Satellite mapping | Sentinel-1, Sentinel-2, DEM, reference masks | Siamese U-Net, MSSDF-inspired models, ConvLSTM-U-Net | Patch predictions, segmentation diagnostics, maps |
| Graph-based classification | Patch features and rainfall/river sequences | GNN + GRU | Patch-level flood classification |
| Hydrological forecasting | Daily rainfall and station observations | Persistence, GRU, custom selective state-space model | Seven-day forecasts, comparison reports, interval diagnostics |
| Fusion preparation | Exported features and provenance metadata | Spatial and temporal alignment audits | Candidate alignment manifests and integration constraints |

Satellite experiments also include Sentinel feature baselines and DINOv2 artifact, embedding, and error-analysis workflows. Each notebook documents its own setup and prerequisites.

## Repository guide

```text
Flood/
|-- flood_pipeline.py     # Tabular preparation, EDA, and baseline training
|-- requirements.txt      # Original tabular workflow dependencies
|-- notebooks/            # EDA, satellite preprocessing, Siamese U-Net, GNN + GRU
|-- notebooks-2/          # Multimodal/temporal experiments, diagnostics, and demos
|-- hydrology/            # Auditing, preparation, forecasting, and uncertainty
|-- satellite/            # Notebook and Google Drive inventory utilities
|-- data/                 # Local source CSVs (ignored by Git)
`-- outputs/              # Generated datasets, reports, and plots (ignored by Git)
```

## Explore the project

- **Tabular baseline:** [EDA](notebooks/01_eda.ipynb) and [Random Forest/XGBoost training](notebooks/02_model_training.ipynb).
- **Satellite preprocessing and segmentation:** [Assam preprocessing](notebooks/Assam_pipeline1_s1_s2_dem_preprocessing_colab%281%29.ipynb) and [Siamese U-Net with tabular feature extraction](notebooks/Assam_pipeline1_siamese_unet_tabular_withOutputs.ipynb). Equivalent Kerala and Odisha workflows are in `notebooks/`.
- **Graph modeling:** [Graph dataset preparation](notebooks/pipeline2_graph_dataset_preprocessing_colab.ipynb) and [GNN + GRU training](notebooks/Pipeline2_GNN_GRU_training_colab.ipynb).
- **Multimodal segmentation:** [MSSDF-ConvLSTM-U-Net](notebooks-2/MSSDF_ConvLSTM_UNet.ipynb), [weighted BCE + Dice experiment](notebooks-2/MSSDF_ConvLSTM_UNet_Improved_WeightedBCE_Dice.ipynb), and [geographic visualization](notebooks-2/Phase3C_Flood_Prediction_Geographic_Visualization_Demo.ipynb).
- **Hydrological forecasting:** [Configuration](hydrology/config.yaml), [GRU runner](hydrology/run_gru.py), [Mamba-inspired runner](hydrology/run_mamba.py), and [uncertainty research summary](hydrology/mamba/HYDROLOGICAL_UNCERTAINTY_PHASE2_SUMMARY.md).
- **Integration research:** [Spatial/temporal provenance audit](notebooks-2/Phase3A_Spatiotemporal_Alignment.ipynb) and [historical-window alignment](notebooks-2/Phase3B_Historical_Window_Multimodal_Alignment.ipynb).

## Run the tabular baseline locally

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Supply source CSVs under `data/` before running. Rainfall files use state/year names such as `Assam_2019.csv` and require `State`, `District`, `Date`, and `Avg_rainfall` columns. River files follow `*_Riverlevel.csv` and require `State`, `District`, `Data Acquisition Time`, and a supported water-level or discharge measurement column. See [the loaders](flood_pipeline.py) for exact parsing rules.

Build the combined dataset and EDA only:

```powershell
python flood_pipeline.py --skip-models
```

Run preparation, EDA, Random Forest, and XGBoost:

```powershell
python flood_pipeline.py
```

Alternatively, run `notebooks/01_eda.ipynb`, followed by `notebooks/02_model_training.ipynb`, in a Jupyter-compatible environment with the baseline dependencies installed.

### Other experiment environments

`requirements.txt` covers the original tabular pipeline. Hydrology preparation additionally requires `PyYAML`; GRU and Mamba-inspired forecasting require PyTorch. Satellite notebooks include their own dependency and runtime setup, including geospatial and deep learning libraries where needed.

Most satellite notebooks target Google Colab and Google Drive. Update their configured Drive paths and supply the required GeoTIFFs, patch arrays, manifests, and saved checkpoints before running dependent cells. Running the baseline script does not execute the other research workflows.

To audit and prepare hydrological observations and generate the persistence baseline:

```powershell
python -m pip install PyYAML
python hydrology/audit.py --config hydrology/config.yaml
python hydrology/prepare.py --config hydrology/config.yaml
python hydrology/baselines.py --config hydrology/config.yaml
```

## Generated outputs

The tabular runner writes:

- `outputs/combined_flood_dataset.csv` — merged modeling dataset.
- `outputs/eda/` — coverage, missing-value, event/non-event, and state/year summaries, rainfall timelines, and a correlation heatmap.
- `outputs/models/model_metrics.json` — classifier evaluation metrics.
- `outputs/models/*_feature_importance.csv` — model feature rankings.

Hydrological preparation writes under `outputs/hydrology/` by default. Forecasting, uncertainty, and satellite experiments use the locations configured in their scripts or notebooks. Raw data and the main `outputs/` directory are excluded from Git, so a fresh clone requires the corresponding source data and experiment artifacts.

## Research status and interpretation

- **Targets differ across workflows.** The tabular label marks configured state-level flood-event date windows; it is not an independently observed district-level flood map. Satellite experiments include annual held-out evaluation, which does not establish short-horizon forecasting performance.
- **Satellite masks are pseudo-labels.** Preprocessing generates quick reference masks from Sentinel-1 change. Agreement with these masks does not establish accuracy against independently surveyed flood boundaries.
- **Measurement types and missing data matter.** Odisha discharge is kept distinct from river water level; the tabular pipeline includes a `river_is_discharge` indicator. Hydrology preparation preserves missing observations rather than converting gaps to zero. Rainfall units remain unconfirmed in the hydrology audit.
- **Uncertainty remains exploratory.** Saved hydrological interval evaluations fall below nominal 90% coverage, with substantial river-level calibration issues in Assam. Remote-sensing perturbation analyses measure input sensitivity and are not calibrated epistemic uncertainty.
- **Fusion remains under investigation.** Alignment notebooks document unresolved geographic, temporal, and checkpoint-provenance constraints. The [simulated fusion demo](notebooks-2/Phase3C_Simulated_Fusion_Visualization_Demo.ipynb) is an illustration, not a trained or validated fusion model.

Model-specific results should be read alongside the corresponding split definitions, data provenance, and evaluation notes in the linked notebooks and reports.
