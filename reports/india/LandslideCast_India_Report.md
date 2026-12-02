# LandslideCast India: All-India Landslide Susceptibility with a Cascade Neural Network and a Spatially Validated Ensemble

## Abstract

This project maps landslide susceptibility for all of India at 450 m resolution.
It follows MathWorks Challenge Project 228, which asks for a cascade neural network and a risk map with 24 variables.
The labels are 30,810 landslide records from the Geological Survey of India (GSI) national inventory.
The model scores 15,504,139 land cells, which cover 3,139,588 km².
In spatial block cross-validation, the selected stacked ensemble reached an AUC of 0.970 for all India and 0.955 in hilly terrain.
On 255 independent NASA landslide locations, the hilly-terrain AUC is 0.763.
This lower score is the most honest estimate of performance at new places.
The most prone state is Meghalaya, and the most prone district is Kalimpong in West Bengal.
The 4 base models disagree on 12.2% of the land. Where they disagree, the ensemble AUC falls to 0.832.

![Landslide susceptibility of India in 5 classes](../figures/fig_india_classes.png)

## 1. Problem statement

The brief asks for a tool that finds and shows areas that are susceptible to landslides.
It names 3 stages:

1. Pre-process the spatial data.
2. Train a cascade neural network.
3. Make a risk map with a total of 24 variables.

The brief uses a study of Muş, Turkey, as its example. This project applies the same method to all of India.
The task is binary classification at each grid cell: landslide cell or non-landslide cell.

## 2. Data

| Source | Use | Licence |
|---|---|---|
| GSI national landslide inventory | 30,842 records, 30,810 on Indian land | CC0 |
| Copernicus GLO-90 DEM | Terrain and hydrology variables, 410 tiles | Copernicus licence |
| ESA WorldCover 2021 | Land-cover fractions, 67 tiles | CC-BY 4.0 |
| CHIRPS v3.0 | Mean annual rainfall 2001 to 2020 | CC-BY |
| India-WRIS rivers | Distance to river | Open |
| PMGSY rural roads and MoRTH highways | Distance to road (1,102,083 rural road lines) | GODL-India |
| GSI 1:2M geology and 1:250k lineaments | Lithology, geological age, lineaments | CC0 |
| GEM active faults | Distance to active fault | CC-BY-SA 4.0 |
| GSI earthquake catalogue | Earthquake density, magnitude 4 and above | CC0 |
| BIS IS 1893:2016 seismic zones | Seismic zone II to V | GODL-India |
| LGD 2024 boundaries | 36 states, 785 districts | CC0 |
| NASA Global Landslide Catalog | Independent test only | Open |
| NRSC NDEM landslide hazard zones | Comparison only | NRSC terms, non-commercial |

## 3. Method

### 3.1 Stage 1: pre-processing

1. All layers use one grid in EPSG:7755 (WGS 84 India NSF LCC). The grid has 7,262 × 6,358 cells of 450 m.
2. Terrain is computed at 90 m in 111 chunks of 225 km, each with an 18 km buffer. The buffer prevents edge errors in flow routing.
3. Each 90 m terrain layer is averaged to 450 m.
4. Distance layers come from a Euclidean distance transform of rasterized lines.
5. Polygon layers (geology, seismic zone) are rasterized, and small gaps are filled from the nearest value.
6. Cells with 80% or more water are not scored.

### 3.2 The 24 variables

| Group | Variables |
|---|---|
| Terrain (9) | Elevation, slope, aspect sine, aspect cosine, plan curvature, profile curvature, topographic position, roughness, local relief |
| Hydrology (3) | Topographic wetness index, stream power index, distance to river |
| Land cover (4) | Tree, crop, built-up and bare fractions |
| Human access (1) | Distance to road |
| Geology (3) | Lithology (7 classes), geological age rank, distance to lineament |
| Seismic (3) | Seismic zone, earthquake density, distance to active fault |
| Climate (1) | Mean annual rainfall |

### 3.3 Samples

1. Records in the same 450 m cell count once. This gives 21,329 landslide cells.
2. Non-landslide cells are at least 3 cells (1.35 km) from any record.
3. Half of the non-landslide cells come from all of India, and half come from hilly terrain (local relief of 300 m or more).
4. The total is 63,965 samples, and 42,739 of them are in hilly terrain.

The hilly half makes the task harder. Without it, the model could learn only "hills versus plains".

### 3.4 Stage 2: models

| Model | Role |
|---|---|
| Slope baseline | Simplest physical reference |
| Logistic regression | Linear reference |
| Random forest | Non-linear tabular model |
| LightGBM | Gradient-boosted trees |
| **Cascade-forward neural network** | **Required by the brief** |
| Stacked ensemble | Logistic meta-model over the 4 learned models |

The cascade network copies MATLAB `cascadeforwardnet`. Each layer receives the inputs and the outputs of all earlier layers.
It has 2 hidden layers (12 and 6 tanh neurons), 30 inputs and 679 weights.
Training uses Levenberg-Marquardt on mean squared error, as in MATLAB `trainlm`. Training stops after 6 validation failures.
The project averages 3 networks with different seeds.

![Cascade-forward network with 679 weights](../figures/fig_cascade.png)

### 3.5 Validation

| Test | Design |
|---|---|
| Spatial CV | 100 km blocks in 5 folds, with a 10 km buffer between train and test |
| Hilly AUC | AUC inside hilly terrain only, where the task is hard |
| Leave one region out | Train without a full region, then score it |
| Recent events | Train without the 482 cells with events from 2018 onward |
| Label permutation | 10 runs with shuffled labels |
| Random CV | Leaky comparison, to show the optimism of a random split |
| Ablation | Remove one variable group at a time |
| Conformal prediction | Split conformal sets with a 90% target |
| NASA catalogue | 255 independent locations that are not near a GSI record |
| NRSC hazard zones | Spearman correlation in 3 mapped regions |

### 3.6 Stage 3: risk map

The stacked ensemble scores every land cell. The 5 classes are fixed shares of India's land:
very low 40%, low 30%, moderate 15%, high 10% and very high 5%.
The outputs are 3 GeoTIFF files: the score, the score without road distance and the classes.

## 4. Results

### 4.1 Model comparison

| Model | AUC | Hilly AUC | PR-AUC | Brier |
|---|---|---|---|---|
| **Stacked ensemble (map)** | **0.970 ± 0.004** | **0.955 ± 0.009** | **0.922** | **0.061** |
| LightGBM | 0.969 | 0.953 | 0.921 | 0.065 |
| Random forest | 0.968 | 0.952 | 0.914 | 0.065 |
| Cascade neural network | 0.965 | 0.950 | 0.916 | 0.067 |
| Logistic regression | 0.953 | 0.935 | 0.891 | 0.079 |
| Slope baseline | 0.670 | 0.499 | 0.407 | 0.231 |

The cascade network is within 0.005 hilly AUC of the best model. The meta-model gives it a weight of 0.13.
Slope alone has no skill in hilly terrain, so the other variables carry the signal.

![Model comparison](../figures/fig_models.png)

### 4.2 Hard tests

| Test | Landslide cells | Ensemble AUC | Hilly AUC | Cascade AUC |
|---|---|---|---|---|
| Hold out Western Himalaya | 9,487 | 0.960 | 0.960 | 0.957 |
| Hold out Eastern Himalaya and Northeast | 7,438 | 0.915 | 0.914 | 0.916 |
| Hold out Western Ghats and South | 4,370 | 0.903 | 0.819 | 0.872 |
| Events from 2018 onward | 482 | 0.882 | 0.868 | 0.858 |
| NASA catalogue, all land | 255 | 0.908 | n/a | n/a |
| NASA catalogue, hilly land | 255 | n/a | 0.763 | n/a |

The Western Ghats test is the hardest. Its landslides form in laterite and gneiss under heavy rain, which differs from the Himalaya.

![Validation ladder: every test in one view](../figures/fig_validation_ladder.png)

### 4.3 Survey bias: road distance

Road distance has the largest SHAP value (1.70), almost twice the value of rainfall (0.93).
GSI teams map many landslides along roads, so part of this signal is survey bias and not slope physics.

![Mean absolute SHAP values](../figures/fig_shap.png)

| Measure | With road distance | Without road distance |
|---|---|---|
| Hilly AUC, spatial CV (LightGBM) | 0.954 | 0.904 |
| NASA hilly AUC | 0.763 | 0.724 |

The ranking is robust. The Spearman correlation of district ranks with and without road distance is 0.98.
17 of the top 25 districts stay in the top 25, and 412 of 784 districts move 25 places or less.

### 4.4 Other checks

| Check | Result | Meaning |
|---|---|---|
| Shuffled labels, 10 runs | Mean AUC 0.500 (0.496 to 0.505) | No label leakage |
| Random CV hilly AUC | 0.976 | Random splits are 0.022 too optimistic |
| Conformal coverage | 90.0% (landslides 86.4%) | The sets meet the target overall |
| Landslide cells in top 15% of land | 99.5% (out-of-fold) | The high classes hold almost all records |
| Landslide cells in top 5% of land | 89.0% (out-of-fold) | Frequency ratio 17.8 |
| NRSC zones, Spearman | HP 0.12, UK 0.11, NER 0.48 | Weak to moderate agreement |

The capture figures use out-of-fold scores. The final model scores its own training cells much higher, so its capture would be inflated.

![Area and landslides in each class](../figures/fig_classes.png)

### 4.5 Most prone states

| Rank | State | Mean score | High or very high land | GSI records |
|---|---|---|---|---|
| 1 | Meghalaya | 0.500 | 99.5% | 856 |
| 2 | Kerala | 0.470 | 89.1% | 3,161 |
| 3 | Manipur | 0.463 | 98.4% | 1,581 |
| 4 | Mizoram | 0.452 | 100.0% | 2,038 |
| 5 | Nagaland | 0.445 | 98.8% | 1,632 |
| 6 | Uttarakhand | 0.389 | 68.3% | 5,198 |
| 7 | Himachal Pradesh | 0.356 | 59.2% | 6,285 |
| 8 | Tripura | 0.355 | 97.9% | 67 |
| 9 | Sikkim | 0.290 | 55.5% | 691 |
| 10 | Goa | 0.271 | 98.8% | 73 |

The mean score favours states where almost all land is hilly and wet.
Himachal Pradesh and Uttarakhand have the most records, but they also contain high, dry or glaciated land with lower scores.
Tripura and Goa have few records, but their terrain and rainfall resemble those of high-record areas.

![Most prone states, with and without road distance](../figures/fig_states.png)

### 4.6 Most prone districts

| Rank | District | State | Mean score | GSI records |
|---|---|---|---|---|
| 1 | Kalimpong | West Bengal | 0.848 | 798 |
| 2 | Sirmaur | Himachal Pradesh | 0.776 | 1,097 |
| 3 | Hamirpur | Himachal Pradesh | 0.752 | 56 |
| 4 | Soreng | Sikkim | 0.736 | 89 |
| 5 | Solan | Himachal Pradesh | 0.725 | 825 |
| 6 | Bilaspur | Himachal Pradesh | 0.711 | 224 |
| 7 | Namchi | Sikkim | 0.702 | 217 |
| 8 | Idukki | Kerala | 0.696 | 1,763 |
| 9 | Wayanad | Kerala | 0.693 | 224 |
| 10 | Mandi | Himachal Pradesh | 0.684 | 918 |

The strongest hotspot places are near Idukki (Kerala), Darjeeling (West Bengal), Tehri Garhwal (Uttarakhand), Sirmaur (Himachal Pradesh) and Wayanad (Kerala).
The full lists are in `india/results/district_ranking.csv` and `india/results/hotspots.csv`.

### 4.7 Model agreement and uncertainty

A single score hides how much the models agree. So each of the 4 base models puts its own top 15% of land in the high classes.
The vote count of a cell is the number of models that do so, from 0 to 4. A cell with 1, 2 or 3 votes is contested.

| Votes | Share of land | Share of the ensemble high classes | Landslide share of held-out samples |
|---|---|---|---|
| 0 | 78.3% | 0.1% | 0.17% |
| 1 | 5.8% | 3.3% | 1.3% |
| 2 | 3.1% | 11.8% | 7.5% |
| 3 | 3.3% | 21.4% | 19.5% |
| 4 | 9.5% | 63.4% | 74.6% |

The landslide share rises with every extra vote, so the vote count is a valid measure of confidence.
95.8% of the held-out landslide cells get all 4 votes.

| Measure | Value |
|---|---|
| Contested land | 12.2% of all land, 20.5% of hilly land (383,904 km²) |
| Contested share of the ensemble high classes | 36.6% |
| Ensemble AUC where all models agree | 0.970 |
| Ensemble AUC on contested cells | 0.832 |
| Rank correlation between base models (Spearman) | 0.58 to 0.81 |

The most contested districts are the Andaman and Nicobar Islands, the Manipur valley (Bishnupur, Thoubal, Imphal West) and the Assam plains (Tamulpur, Chirang).
These areas have few GSI records and terrain unlike the Himalaya, so the models extrapolate in different ways.
The map is most reliable where all 4 models agree.

![Where the 4 base models agree](../figures/fig_india_agreement.png)

![Model agreement against held-out landslides](../figures/fig_agreement.png)

The outputs are `india/results/uncertainty.json`, `india/results/district_uncertainty.csv` and the GeoTIFF `india_model_votes_high_450m.tif`.

## 5. Limits

1. The score is relative susceptibility. It is not the probability of a landslide in a given year.
2. The GSI inventory reflects survey effort and road access. Areas with few surveys can score low.
3. The 450 m cell does not show single slopes.
4. The Copernicus DEM is a surface model, so forest canopy adds height.
5. The geology map is at 1:2M scale, so local rock changes are missing.
6. The MATLAB licence has no Deep Learning Toolbox and no Mapping Toolbox. The project therefore runs in Python and copies the MATLAB methods.
7. One district (Sanchor, Rajasthan) lies wholly inside the Jalore polygon in the LGD data, so 784 of 785 districts are ranked.
8. The map is not an official hazard map, and LGD boundaries are not the official Survey of India map.
9. The 4 models disagree on 36.6% of the high classes. Contested cells need a field check before any use.

## 6. Future work

1. Add soil depth, NDVI change and rainfall intensity.
2. Weight the training data by survey effort, to reduce road bias.
3. Run the cascade network in MATLAB when a Deep Learning Toolbox licence is available.
4. Validate against the next GSI inventory release.

## 7. Reproducibility

Run the scripts in `india/src` in number order. The seed is 42.
`08_uncertainty.py` makes the model agreement outputs. Then run `06_export_india.py` again, `07_build_page.py` for the dashboard, `09_figures.py` for the figures and `10_report_pdf.py` for the PDF of this report.
After the downloads, the grid build, training and scoring take about 35 minutes on an RTX 5060 laptop GPU with 24 CPU threads.
All tables in this report come from files in `india/results`.
