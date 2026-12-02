# LandslideCast: Landslide Susceptibility Mapping in Oregon with a Spatially Validated Deep Ensemble

## Abstract

This project builds a 30 m landslide susceptibility model for the lidar-mapped area of Oregon, USA.
The labels come from the DOGAMI SLIDO 4.5 inventory. The inputs come from the Copernicus GLO-30 DEM and ESA WorldCover 2021.
The project compares 7 models, from a slope baseline to a stacked ensemble with a CNN + tabular fusion network.
Spatial block cross-validation gives the selected ensemble a ROC-AUC of 0.884 ± 0.018.
A held-out set of recent landslides gives a ROC-AUC of 0.850, with a 95% interval of 0.829 to 0.868.
Permutation, leakage, calibration and conformal checks test the result.

## 1. Problem

Landslides damage roads, homes and infrastructure. A susceptibility map ranks land by how likely it is to have terrain that fails.
The task is binary classification at each grid cell: landslide terrain or non-landslide terrain.
The main technical risk is spatial autocorrelation. Nearby cells are similar, so a random split gives scores that are too high.

## 2. Data

| Source | Role | Detail |
|---|---|---|
| DOGAMI SLIDO 4.5 | Labels | 71,318 raw deposits, 59,063 inside the study domain |
| SLIDO lidar index | Study domain | 28,967 km² |
| Copernicus GLO-30 | Terrain | 30 m digital surface model |
| ESA WorldCover 2021 | Land cover | 10 m classes, summarized over 450 m |

The final table has 98,873 samples and 25 features. The CNN receives 33 × 33 patches with 5 channels.
The recent test set has 337 landslides and 1,557 non-landslide points, with event years from 2010 to 2023.

## 3. Method

### 3.1 Preprocessing

1. Repair invalid geometry and remove duplicate deposits.
2. Project all layers to EPSG:5070 on a 30 m grid.
3. Process the area in 50 km chunks with a 5 km buffer, to prevent edge effects.
4. Compute D8 flow routing with pysheds.
5. Remove water and sea-level samples. This step removed 1,830 rows that made the task artificially easy.
6. Fit scalers inside each training fold only.

### 3.2 Features

| Group | Features |
|---|---|
| Basic terrain | Elevation, slope, aspect sine and cosine |
| Curvature | Plan, profile and total curvature |
| Multi-scale relief | TPI at 150, 450 and 1530 m, roughness, relief and mean slope |
| Hydrology | TWI, SPI, log flow area, stream distance |
| Land cover | Tree, shrub, grass, crop, built, bare and water fractions over 450 m |

### 3.3 Validation design

The project assigns 25 km spatial blocks to 5 balanced folds. A 1 km buffer separates train and test points.
A 500 m exclusion zone protects the recent event test set. Model selection uses spatial CV only.

### 3.4 Models

| Model | Purpose |
|---|---|
| Slope baseline | Minimum physical reference |
| Logistic regression | Linear reference |
| Random forest | Nonlinear tabular model |
| LightGBM | Gradient-boosted tabular model |
| ResNet-style CNN | Learns spatial patterns from terrain patches |
| CNN + tabular fusion | Combines patch and tabular inputs |
| Stacked ensemble | Logistic meta-model over random forest, LightGBM and fusion |

## 4. Results

| Model | CV AUC | Recent AUC | 95% CI | Recent PR-AUC |
|---|---|---|---|---|
| **Stacked ensemble (selected)** | **0.884 ± 0.018** | **0.850** | **0.829 to 0.868** | **0.557** |
| CNN + tabular fusion | 0.881 ± 0.020 | 0.859 | 0.839 to 0.878 | 0.583 |
| ResNet CNN | 0.880 ± 0.017 | 0.840 | 0.818 to 0.860 | 0.552 |
| LightGBM | 0.877 ± 0.016 | 0.836 | 0.814 to 0.855 | 0.528 |
| Random forest | 0.877 ± 0.016 | 0.828 | 0.806 to 0.848 | 0.451 |
| Logistic regression | 0.848 ± 0.016 | 0.774 | 0.749 to 0.799 | 0.419 |
| Slope baseline | 0.725 ± 0.024 | 0.813 | 0.787 to 0.838 | 0.471 |

![ROC and PR curves](../figures/01_roc_pr.png)

![Model comparison](../figures/02_model_comparison.png)

On the recent test, the ensemble beats the slope baseline by 0.037 AUC (95% CI 0.015 to 0.058).
It beats logistic regression by 0.076 (0.059 to 0.092) and LightGBM by 0.014 (0.010 to 0.019).
The fusion model scores 0.009 higher than the ensemble (interval for ensemble minus fusion: -0.013 to -0.006).
The project keeps the ensemble, because a change after viewing the test set would bias the test.

### 4.1 Recent landslide capture

The top 5%, 10%, 20% and 30% risk thresholds of nearby non-landslide land capture 32.6%, 47.2%, 73.3% and 84.9% of recent landslides.

### 4.2 Feature analysis

![SHAP importance](../figures/05_shap.png)

The strongest features are 150 m roughness, 450 m mean slope, 450 m TPI, 450 m relief and 1530 m TPI.
Multi-scale relief gives the largest ablation gain. Spatial CV AUC rises from 0.812 to 0.874 when this group is added.

![Ablation](../figures/03_ablation.png)

### 4.3 Subgroups

| Subgroup | AUC |
|---|---|
| Debris flow | 0.931 |
| Complex | 0.897 |
| Rock slide | 0.877 |
| Earth flow | 0.875 |
| High mapping confidence | 0.907 |
| Low mapping confidence | 0.863 |
| Deposits larger than 5 ha | 0.851 |

### 4.4 Calibration and uncertainty

![Calibration](../figures/04_calibration.png)

The calibration mean absolute error is 0.004 on spatial CV, at the balanced prevalence of the sample design.
Class-conditional conformal prediction targets 90% coverage. Recent test coverage is 88.4%: 85.2% for landslides and 89.1% for non-landslides.
The method gives a single-label answer for 77.3% of recent points and flags 22.7% as uncertain.

### 4.5 Integrity checks

| Check | Result | Meaning |
|---|---|---|
| Label permutation, 10 runs | Mean AUC 0.494, range 0.458 to 0.519 | The pipeline finds no signal in random labels |
| Random vs spatial CV | Random CV is 0.014 higher | Spatial validation removes this optimism |
| Slope only | CV AUC 0.733 | The full model adds real value over slope |

### 4.6 Susceptibility map

![Risk map](../figures/07_risk_map.png)

The map covers 2,226 km² near Portland with 2,473,299 scored cells. Each 25 km block uses the LightGBM model that did not train on that block.

| Class | Area | Landslide cell rate | Frequency ratio |
|---|---|---|---|
| Very low | 38.9% | 3.4% | 0.21 |
| Low | 12.9% | 17.0% | 1.04 |
| Moderate | 13.7% | 23.9% | 1.45 |
| High | 20.0% | 27.5% | 1.67 |
| Very high | 14.5% | 28.6% | 1.74 |

The frequency ratio rises through all 5 classes. High and Very high cover 34.5% of the area and hold 58.7% of mapped landslide cells.
The all-cell AUC is 0.730. This value is lower than the sample AUC, and it is the fairer measure of the map as a whole.
The High and Very high rates are similar, so the map separates low from high terrain better than it ranks the steepest terrain.

## 5. Limits

1. Scores show relative susceptibility, not the probability of a landslide in a given year.
2. The DEM shows terrain after failure, so the model partly recognizes existing landslide shapes.
3. The recent test is held out by event date. It is not a strict future forecast, because inventories were mapped up to 2023.
4. Recent events cluster near Portland and along roads.
5. Copernicus GLO-30 is a surface model, so canopy height affects some terrain values.
6. The land-cover layer is from 2021 and can postdate some landslides.
7. The model has no rainfall, geology, soil or fault inputs.
8. The ensemble gain over single models is small.
9. The map uses LightGBM, because the random forest fold models were not saved.

## 6. Future work

1. Add lithology, soil and rainfall inputs.
2. Use a pre-failure or bare-earth lidar DEM.
3. Validate on a future inventory release.
4. Train a segmentation model for full-map prediction.

## 7. Reproducibility

The seed is 42. The `README.md` file lists the commands and the package versions are in `requirements.txt`.
All tables in this report come from files in `results/`.
