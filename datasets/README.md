# Datasets

This folder holds the data that trains and tests the India model, and the result tables. Large raw files are not in the repo. The download scripts get them from the original sources.

## Training data (`india/training/`)

| File | Rows | Content |
|---|---|---|
| `samples.parquet` | 63,965 | The training table: 21,329 landslide cells (`label` = 1) and 42,636 negative cells (`label` = 0), each with 24 variables |
| `oof_predictions.npz` | 63,965 | Out-of-fold predictions of each model, and the spatial fold of each row (`folds`) |

Columns of `samples.parquet`:

| Group | Columns |
|---|---|
| Position | `r`, `c` (grid row and column), `x`, `y` (EPSG:7755 metres), `district_id`, `state`, `region` |
| Label | `label`, `records` (GSI records in the cell), `year`, `recent` (event from 2018 onward) |
| Terrain | `elevation`, `slope`, `aspect_sin`, `aspect_cos`, `plan_curvature`, `profile_curvature`, `tpi`, `roughness`, `relief`, `twi`, `spi` |
| Land cover | `lc_tree`, `lc_crop`, `lc_built`, `lc_bare` (shares in the cell) |
| Distance | `dist_stream`, `dist_road`, `dist_lineament`, `dist_fault` (metres) |
| Climate and seismic | `rainfall`, `seismic_zone`, `eq_density` |
| Geology | `geology_age`, `lithology` |
| Filter | `hilly` (cell on hilly land) |

The 24 model variables are the terrain, land cover, distance, climate, seismic and geology columns.

## Labels (`india/labels/`)

| File | Rows | Source | Licence | Use |
|---|---|---|---|---|
| `gsi_landslide_inventory.parquet` | 30,842 | Geological Survey of India | CC0-1.0 | Positive labels |
| `nasa_global_landslide_catalog.csv` | 1,265 in India | NASA Global Landslide Catalog | NASA open data | Independent test only |

## Boundaries (`india/boundaries/`)

| File | Rows | Source | Licence |
|---|---|---|---|
| `lgd_states.parquet` | 36 | Local Government Directory 2024 | CC0-1.0 |
| `lgd_districts.parquet` | 785 | Local Government Directory 2024 | CC0-1.0 |
| `india_boundary.parquet` | 1 | LGD / Survey of India | CC0-1.0 / CC-BY-4.0 |

LGD boundaries are not the official Survey of India map.

## Context layers (`india/context/`)

| File | Rows | Source | Licence |
|---|---|---|---|
| `gsi_geology_2m.parquet` | 4,531 | GSI NGDR 1:2M geology | CC0-1.0 |
| `gsi_lineaments_250k.parquet` | 35,330 | GSI NGDR 1:250k lineaments | CC0-1.0 |
| `gsi_earthquakes.parquet` | 44,698 | GSI NGDR earthquakes | CC0-1.0 |
| `gem_active_faults.parquet` | 75 | GEM Global Active Faults | CC-BY-SA-4.0 |
| `bis_seismic_zones.parquet` | 173 | BIS IS 1893:2016 | GODL-India |
| `chirps_rainfall_mean_2001_2020.tif` | raster | CHIRPS v3.0 annual mean | Climate Hazards Center open data |

## Results (`india/results/`)

| File | Content |
|---|---|
| `state_ranking.csv` | 36 states and union territories by mean susceptibility |
| `district_ranking.csv` | 784 districts by mean susceptibility |
| `district_uncertainty.csv` | Model agreement for each district |
| `hotspots.csv` | The 30 highest 10 km hotspots |
| `risk_classes.csv` | Area and landslide share of the 5 classes |
| `leaderboard.csv` | Spatial cross-validation scores of each model |
| `metrics.json` | Region hold-outs, recent events, ablation, permutation test, SHAP |
| `validation_external.json` | NASA test, NDEM comparison, road-free model |
| `uncertainty.json` | Model agreement summary |
| `india_risk_classes_450m.tif` | The 5-class map, EPSG:7755, 450 m |
| `india_model_votes_high_450m.tif` | Number of base models (0 to 4) that put each cell in the high classes |

## Files not in the repo

These files are too large or have a restrictive licence. Get them with the download scripts in `project/india/src/`.

| Data | Download size | Source | Licence | Script |
|---|---|---|---|---|
| Rivers | 157 MB | India-WRIS | CC0-1.0 | `01_download_vectors.py` |
| National highways | 58 MB | MoRTH / Gati Shakti | CC0-1.0 | `01_download_vectors.py` |
| Rural roads | 831 MB | PMGSY | GODL-India | `01_download_vectors.py` |
| Landslide hazard zones | 13 MB | NRSC NDEM | Non-commercial | `01_download_vectors.py` |
| Elevation | several GB | Copernicus GLO-90 DEM | Copernicus DEM licence | `02_download_rasters.py` |
| Land cover | large | ESA WorldCover 2021 | CC-BY-4.0 | `02_download_rasters.py` |
| Oregon inventory and elevation | large | DOGAMI SLIDO 4.5, USGS 3DEP | Public | `project/oregon/src/01_download.py` |

[india/manifest_vectors.json](india/manifest_vectors.json), [india/manifest_rasters.json](india/manifest_rasters.json) and [oregon/manifest_downloads.json](oregon/manifest_downloads.json) list the source of each download.

## Load the training table

```python
import pandas as pd
s = pd.read_parquet("datasets/india/training/samples.parquet")
meta = ["r", "c", "year", "records", "label", "x", "y",
        "district_id", "state", "region", "hilly", "recent"]
X = s.drop(columns=meta)   # the 24 variables
y = s["label"]
```
