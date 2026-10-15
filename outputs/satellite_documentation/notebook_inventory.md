# Notebook and Satellite Artifact Inventory

Generated read-only on 2026-10-14 from the current checkout. Notebook cells were parsed but not executed. Existing notebooks and outputs were not modified.

## Scope and execution evidence

The project contains **12 notebooks**. “Executed/output evidence present” means a non-null Jupyter execution count or a saved cell output exists; it is not by itself proof that every cell completed successfully. Errors are reported separately. “Source only” means the notebook has no saved execution evidence in the current file.

| Notebook | Detected topics | Evidence | Cells |
|---|---|---|---|
| `notebooks\01_eda.ipynb` | patches_128, flood_masks, temporal_metadata | executed/output evidence present | 11 counted / 13 outputs |
| `notebooks\02_model_training.ipynb` | flood_masks, temporal_metadata, graph_gru | executed/output evidence present | 11 counted / 11 outputs |
| `notebooks\Assam_pipeline1_s1_s2_dem_preprocessing_colab(1).ipynb` | sentinel_1_sar, sentinel_2_optical, dem, patches_128, siamese_unet, flood_masks, temporal_metadata | executed/output evidence present; saved error output present | 2 counted / 20 outputs |
| `notebooks\Assam_pipeline1_siamese_unet_tabular_colab.ipynb` | sentinel_1_sar, sentinel_2_optical, dem, patches_128, siamese_unet, flood_masks, temporal_metadata | source only / no saved execution evidence | 0 counted / 0 outputs |
| `notebooks\Assam_pipeline1_siamese_unet_tabular_withOutputs.ipynb` | sentinel_1_sar, sentinel_2_optical, dem, patches_128, siamese_unet, flood_masks, temporal_metadata | executed/output evidence present; saved error output present | 13 counted / 56 outputs |
| `notebooks\Kerala_pipeline1_s1_s2_dem_preprocessing_colab.ipynb` | sentinel_1_sar, sentinel_2_optical, dem, patches_128, siamese_unet, flood_masks, temporal_metadata | executed/output evidence present | 0 counted / 18 outputs |
| `notebooks\Kerala_pipeline1_siamese_unet_tabular_colab.ipynb` | sentinel_1_sar, sentinel_2_optical, dem, patches_128, siamese_unet, flood_masks, temporal_metadata | executed/output evidence present; saved error output present | 0 counted / 51 outputs |
| `notebooks\Odisha_pipeline1_s1_s2_dem_preprocessing_colab.ipynb` | sentinel_1_sar, sentinel_2_optical, dem, patches_128, siamese_unet, flood_masks, temporal_metadata | source only / no saved execution evidence | 0 counted / 0 outputs |
| `notebooks\Odisha_pipeline1_siamese_unet_resume_full_colab.ipynb` | sentinel_1_sar, sentinel_2_optical, dem, patches_128, siamese_unet, flood_masks, temporal_metadata | source only / no saved execution evidence | 0 counted / 0 outputs |
| `notebooks\Pipeline1_pooled_tabular_models_colab.ipynb` | patches_128, siamese_unet, flood_masks, temporal_metadata | source only / no saved execution evidence | 0 counted / 0 outputs |
| `notebooks\Pipeline2_GNN_GRU_training_colab(1).ipynb` | sentinel_1_sar, sentinel_2_optical, dem, patches_128, siamese_unet, flood_masks, temporal_metadata, graph_gru | executed/output evidence present | 0 counted / 42 outputs |
| `notebooks\pipeline2_graph_dataset_preprocessing_colab.ipynb` | sentinel_1_sar, dem, patches_128, siamese_unet, flood_masks, temporal_metadata, graph_gru | source only / no saved execution evidence | 0 counted / 0 outputs |

## Notebook-by-notebook inventory

### `notebooks\01_eda.ipynb`

EDA over the combined tabular flood/hydrology dataset; saved execution shows state/year event ranges, 263,159 rows, and local EDA tables/plots.
### `notebooks\02_model_training.ipynb`

Tabular baseline training/evaluation; saved execution shows the combined dataset and class balance. This is not a spatial future-mask model.
### `notebooks\Assam_pipeline1_s1_s2_dem_preprocessing_colab(1).ipynb`

Executed Colab preprocessing for Assam. It discovers S1/S2 windows, aligns arrays to an S1 grid, creates quick S1 change masks, extracts 128x128 chunks, and reports 3,164/3,150/3,124/3,202/3,198 kept patches for 2019–2023. Cell 6 also has a saved KeyboardInterrupt, followed by targeted recovery/repair cells.
### `notebooks\Assam_pipeline1_siamese_unet_tabular_colab.ipynb`

Siamese U-Net plus feature/tabular extraction source; no execution count or cell output is saved in this checkout, so implementation is not locally execution-verified.
### `notebooks\Assam_pipeline1_siamese_unet_tabular_withOutputs.ipynb`

Executed Assam training/output notebook. It reports 15 valid chunks/15,838 patches, 12,640 train and 3,198 validation patches, a 25-epoch run, validation metrics, prediction chunks, and an aligned 15,838x287 tabular dataset. Evaluation cell 14 has a saved NotImplementedError, while later recovery/evaluation cells ran.
### `notebooks\Kerala_pipeline1_s1_s2_dem_preprocessing_colab.ipynb`

Executed Kerala preprocessing source with event windows for 2018–2022 and model-ready S1/S2/DEM/128x128 patch logic. Saved outputs show discovery and processing evidence; the current notebook has no execution counts, so execution is inferred from saved outputs rather than cell counters.
### `notebooks\Kerala_pipeline1_siamese_unet_tabular_colab.ipynb`

Kerala Siamese U-Net/feature extraction notebook. Saved outputs report GPU/TensorFlow, 5 valid chunks and 6,295 patches; an error output is present, so downstream artifacts require path-level verification.
### `notebooks\Odisha_pipeline1_s1_s2_dem_preprocessing_colab.ipynb`

Odisha preprocessing source with 2019–2023 event windows, aligned arrays, quick-mask, and 128x128 patch logic. No saved execution evidence is present.
### `notebooks\Odisha_pipeline1_siamese_unet_resume_full_colab.ipynb`

Odisha resume/train/evaluate/predict/feature-extraction source. It explicitly resumes from checkpoints/logs and writes patch-level masks/features/tabular output, but has no saved execution evidence here.
### `notebooks\Pipeline1_pooled_tabular_models_colab.ipynb`

Pooled RF/XGBoost tabular model source with a held-out-year and Assam/Kerala-train/Odisha-validation design; no saved execution evidence is present.
### `notebooks\Pipeline2_GNN_GRU_training_colab(1).ipynb`

Executed GNN+GRU notebook. Saved evidence shows 46,464 nodes, 281,782 edges, 172 node features, 15 hydrological sequences of length 30, 2023 held-out validation, checkpoints, metrics, curves, and an Assam+Kerala-train/Odisha validation experiment.
### `notebooks\pipeline2_graph_dataset_preprocessing_colab.ipynb`

Graph dataset preprocessing source describing node features, state-separated graph construction, and hydro sequence arrays; no saved execution evidence is present.

## Local artifact inventory

The checkout contains these artifact counts under `data/` and `outputs/`: {".csv": 126, ".json": 40, ".png": 39, ".pt": 15}. The full machine-readable inventory is in `notebook_inventory.json`.

Notebook source frequently references external Colab/Google Drive locations. Those paths are recorded in the JSON, but are not treated as locally verified unless a corresponding artifact exists in this checkout.

## What the notebooks indicate

- State-specific preprocessing notebooks detect Sentinel-1/SAR, Sentinel-2/optical, DEM/terrain, patch/tile, date/event, and flood-mask operations. Their source should be treated as the primary record of the existing 128×128 data construction; execution evidence and output files are notebook-specific and are listed in the JSON.
- State-specific Siamese/U-Net notebooks detect encoder/decoder, Siamese, segmentation loss/metrics, checkpoint, and mask/feature operations. The `withOutputs` notebook is especially important because it contains saved output evidence and references to produced artifacts; checkpoint paths must be reconciled with the local artifact inventory before reuse.
- Pipeline 2 notebooks detect graph/GRU/sequence work. These are relevant precedent for temporal modeling, but they do not by themselves establish that spatially dated future flood-mask targets are available or correctly aligned.
- The EDA/model notebooks contain tabular rainfall/flood analysis and model metrics. They are useful for provenance, but should not be conflated with a future spatial flood-state benchmark.

## Reuse assessment for future spatial flood prediction

The existing preprocessing and Siamese-U-Net representations are the most defensible starting point: reuse the same geospatial normalization, co-registration, valid-pixel rules, patch indexing, and saved encoder/checkpoint features where those artifacts are locally present and date/event metadata can be joined. Do not assume a feature tensor is temporally usable until each tensor is tied to an acquisition date, event ID, geographic patch ID, and target mask date.

Before training a temporal model, build a manifest with one row per `(region, patch_id, observation_date, event_id)` and explicit modality availability and mask provenance. Split by date/event before window generation. A valid 30-day/7-day analogue requires enough regularly dated observations and future target masks; the current notebook inventory alone cannot prove that requirement.

### MSSDF-inspired adaptation

The exact method identified is **MSSDF: Modality-Shared Self-supervised Distillation for High-Resolution Multi-modal Remote Sensing Image Learning**. Its relevant ingredients are a unified student/teacher representation, information-aware adaptive masking, cross-modal masking, and a multi-task objective combining reconstruction, contrastive alignment, feature decorrelation, and auxiliary classification. The paper targets RGB/multispectral/DSM-style aligned data, not this project's raw SAR/optical/DEM stack. A defensible adaptation is therefore: modality-specific input stems for Sentinel-1, Sentinel-2, and DEM; a shared latent student/teacher space; spatially matched masked reconstruction and cross-modal alignment; then reuse the existing Siamese flood-change decoder and masks for supervised fine-tuning. This is a proposed adaptation, not an executed project result. ([paper](https://arxiv.org/abs/2506.09327), [official code](https://github.com/CVEO/MSSDF))

### DINOv2 assessment

DINOv2 is most defensible as a frozen or lightly adapted optical feature extractor for RGB-like Sentinel-2 composites. The official model card describes ViT models trained on LVD-142M with image patch tokens and standard image inputs; it is not a drop-in encoder for raw Sentinel-1 SAR or DEM because of modality and channel/statistics mismatch. If used, document band mapping and normalization, compare against the existing Siamese-U-Net encoder, and avoid claiming multimodal benefit without an ablation. A modality-specific self-supervised encoder is preferable for SAR/DEM. ([paper](https://arxiv.org/abs/2304.07193), [official model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md))

### Temporal GRU plan

For each patch, feed the dated sequence of spatial representations plus quality/availability masks into a GRU and decode the future flood probability map (or future mask) for the requested horizon. Keep target masks strictly future relative to the input end date; use event-aware chronological splits; preserve patch IDs and spatial coordinates; and evaluate against persistence/last-mask and the existing segmentation baseline on identical target masks. If observations are sparse or event-only, frame this as event-to-event forecasting rather than a daily 30-day/7-day task.

## Gaps requiring verification before implementation

1. Reconcile every checkpoint, feature array, mask, and plot referenced in notebook code with a local file or an explicitly mounted external source.
2. Produce a dated manifest that proves acquisition dates, event IDs, patch identity, and future target-mask availability for each state.
3. Verify that Sentinel-1, Sentinel-2, and DEM arrays are co-registered and that all preprocessing statistics are fit on training dates only.
4. Confirm whether saved Siamese-U-Net features are intermediate encoder representations or post-decoder segmentation outputs; use the former for temporal representation learning.
5. Restore/consult deleted notebooks only if they are required for provenance; the current worktree contains unrelated user modifications/deletions and was intentionally left unchanged.

## Recommended next stage

Do not train a new temporal model yet. First create the dated multimodal/patch manifest and a lightweight reproducibility check that loads one example per state, verifies shapes and geospatial alignment, and links each feature tensor to its future mask. Then run a small chronological baseline using the existing Siamese-U-Net encoder features. Compare a frozen existing encoder, a modality-aware self-supervised encoder, and (only for optical inputs) a DINOv2 feature baseline before selecting a GRU decoder.
