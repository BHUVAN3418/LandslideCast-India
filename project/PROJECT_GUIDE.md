# LandslideCast: Project Guide

This guide explains what the project gives, in plain words.
Read [README.md](README.md) for the commands and [decisions.md](decisions.md) for the reasons behind each choice.

## 1. What the project does

LandslideCast finds the places in India where landslides are most likely.
It gives each 450 m square of Indian land a susceptibility score from 0 to 1.
Then it ranks every state and district, and it shows the result on an interactive map.

The project follows MathWorks Challenge Project 228, "Landslide Susceptibility Mapping".
The brief asks for 3 stages, and the project completes each stage for all of India.

| Brief requirement | What the project gives |
|---|---|
| Pre-process the spatial data | 1 national grid with 24 aligned variable layers |
| Train a cascade neural network | A cascade-forward network with Levenberg-Marquardt training, as in MATLAB `cascadeforwardnet` and `trainlm` |
| Make a risk map with 24 variables | A 450 m score map and a 5-class risk map for all of India, as GeoTIFF files |
| Find susceptible areas | Rankings of 36 states, 784 districts and 30 hotspots |

A pilot study on Oregon, USA, came first. It tested the method on a smaller area with good labels.

## 2. The answer in short

| Question | Answer |
|---|---|
| Most prone state | Meghalaya, then Kerala, Manipur, Mizoram and Nagaland |
| Most prone district | Kalimpong (West Bengal), then Sirmaur, Hamirpur, Soreng and Solan |
| Strongest hotspot | Near Idukki, Kerala |
| Model accuracy, hilly terrain, spatial CV | AUC 0.955 |
| Model accuracy on independent NASA records, hilly terrain | AUC 0.763 |
| Share of known landslides in the top 15% of land | 99.5% |

AUC is the chance that a random landslide cell gets a higher score than a random stable cell. 0.5 is a coin toss, and 1.0 is perfect.

## 3. The data

The project uses only open national and global data.

- **Landslide labels:** 30,810 records from the Geological Survey of India (GSI) national inventory.
- **Terrain:** the Copernicus GLO-90 DEM, a 90 m elevation model.
- **Land cover:** ESA WorldCover 2021.
- **Rainfall:** CHIRPS v3.0, mean annual total for 2001 to 2020.
- **Rivers, roads, geology, faults, earthquakes and seismic zones:** India-WRIS, PMGSY, MoRTH, GSI, GEM and BIS.
- **Boundaries:** LGD 2024 states and districts.
- **Independent checks:** the NASA Global Landslide Catalog and NRSC NDEM hazard zones.

## 4. How it works

1. **Grid.** All data goes onto 1 grid of 7,262 × 6,358 cells, 450 m each, in EPSG:7755.
2. **Variables.** The project computes 24 variables for each cell. Examples are slope, relief, rainfall, rock type, distance to a fault and distance to a road.
3. **Samples.** 21,329 cells have a known landslide. 42,636 cells with no landslide nearby are the stable examples. Half of these stable cells are in hills, so the task is hard.
4. **Models.** 5 models learn from the samples. The cascade neural network is the model that the brief asks for.
5. **Ensemble.** A stacked ensemble combines the 4 learned models. It gives the best accuracy, so it makes the final map.
6. **Tests.** The project tests the models with 10 different methods (section 6).
7. **Map.** The ensemble scores all 15,504,139 land cells. The project then ranks the states and districts and finds the hotspots.

## 5. The models

| Model | Hilly AUC | Role |
|---|---|---|
| Stacked ensemble | 0.955 | Final map |
| LightGBM | 0.953 | Best single model |
| Random forest | 0.952 | Tree model |
| Cascade neural network | 0.950 | Required by the brief |
| Logistic regression | 0.935 | Linear reference |
| Slope only | 0.499 | Simplest reference |

The cascade network has 2 hidden layers of 12 and 6 neurons.
Each layer receives the inputs and the outputs of all earlier layers.
Levenberg-Marquardt training runs on the GPU, and the result is the mean of 3 networks.

## 6. The tests

| Test | Question | Result |
|---|---|---|
| Spatial CV, 100 km blocks | Does the model work in new places? | Hilly AUC 0.955 |
| Random CV | How much does a random split overstate the result? | 0.976, so 0.022 too high |
| Hold out 1 region | Does the model work in a new region? | 0.960, 0.915 and 0.903 |
| Events from 2018 onward | Does the model find new landslides? | 0.882 |
| NASA catalogue | Does the model agree with a different source? | 0.908 all land, 0.763 hilly |
| NRSC hazard zones | Does the map agree with an official map? | Spearman 0.12 to 0.48 |
| Shuffled labels | Does the model learn from noise? | 0.500, so no |
| Ablation | Which variable groups matter? | See the dashboard chart |
| Conformal prediction | How certain is each prediction? | 90.0% coverage at a 90% target |
| No road distance | Does survey bias near roads drive the result? | Hilly AUC 0.904, district rank Spearman 0.98 |

## 7. The outputs

### 7.1 Maps (folder `india/results`)

| File | Content |
|---|---|
| `india_susceptibility_450m.tif` | Score from 0 to 1 for each land cell |
| `india_risk_classes_450m.tif` | 5 classes: very low, low, moderate, high, very high |
| `india_susceptibility_no_road_450m.tif` | Score from the model with no road distance |

Open these files in QGIS, ArcGIS or MATLAB.

### 7.2 Tables (folder `india/results`)

| File | Content |
|---|---|
| `state_ranking.csv` | All states with mean score, high-risk area and GSI records |
| `district_ranking.csv` | All 784 ranked districts |
| `hotspots.csv` | 30 hotspot peaks with latitude, longitude, district and GSI records within 10 km |
| `risk_classes.csv` | Area and landslide share for each class |
| `leaderboard.csv` | Scores of all models |
| `metrics.json` | All validation results |
| `validation_external.json` | NASA and NRSC results |

### 7.3 Models (folder `india/models`)

| File | Content |
|---|---|
| `cascade_nn.pt` | The 3 cascade networks |
| `lightgbm.txt` | The LightGBM model |
| `sklearn_models.joblib` | Input transform, logistic regression, random forest and meta-model |

### 7.4 Documents (folder `report`)

| File | Content |
|---|---|
| `LandslideCast_India_Report.md` | Full technical report for India |
| `LandslideCast_India_Report.pdf` and `.html` | The same report as an A4 PDF and a 1-file HTML page, made by `india/src/10_report_pdf.py` |
| `Viva_Guide.md` | Presentation order, likely questions with answers, numbers to remember |
| `LandslideCast_Report.md` | Oregon pilot report |

## 8. The dashboard

The dashboard has 2 copies with the same content:

- **Offline copy:** [india/dashboard/LandslideCast_India.html](india/dashboard/LandslideCast_India.html). Open it in any browser. It needs no internet.
- **Online copy:** a private online dashboard. It is private until the owner shares it.

The dashboard looks like a checked engineering drawing (see [DESIGN.md](DESIGN.md)). A yellow highlight marks a result that holds. A red ring marks a result that fails a stated limit. It has these parts:

1. **Title block** with the answer (Meghalaya, Kalimpong) and the drawing data: scale, cells, records, model and "17 checks, 7 flagged". It also has a light and dark theme switch.
2. **5 sheets** in a tab row: Map, Rankings, Evidence, Method and Limits. Arrow, Home and End keys move between the tabs.
3. **India map** with zone marks A to G and 1 to 6. The layer menu has 5 layers: district mean score, district share of high land, score without road distance, the 450 m classes, and the model votes.
4. **"Run India scan" button.** It scans the map zone by zone with live counters, then shows the 30 hotspot pins and opens Kalimpong.
5. **District card.** Point to a district for a tooltip. Click it for its full details. Use Ctrl and the mouse wheel to zoom. "Reset view" returns to all of India.
6. **"Two gaps to know"** on the map sheet: dimension lines from CV hilly AUC 0.955 to NASA hilly AUC 0.763.
7. **Rankings sheet:** state chart, district table with search, hotspots and the class chart.
8. **Evidence sheet:** validation ladder, model table, road bias, model agreement, contested districts, other checks and the NASA test.
9. **Method sheet:** pipeline, cascade network, stack weights, SHAP, ablation, brief coverage and the Oregon pilot.
10. **Limits sheet:** limits, how to read the score, sources and tools.

## 9. How to present the project

1. Open the offline dashboard and click "Run India scan".
2. State the brief and its 3 stages. Show the brief coverage table.
3. Explain the 24 variables and the 450 m grid.
4. Explain the cascade network and why it runs in Python.
5. Show the hard tests. Say that the NASA result (0.763) is the honest estimate for new places.
6. Show the road bias check.
7. Show the state and district rankings, and click a district.
8. State the limits.

The viva slide deck has 13 slides in the same order. The PDF is in `reports/presentation/`.
The [viva guide](report/Viva_Guide.md) has likely questions and answers.
The 9 figures in `india/figures` come from `india/src/09_figures.py`. They use the same colours as the dashboard.

## 10. Limits

- The score is relative susceptibility. It is not the probability of a landslide in a given year.
- The GSI inventory follows survey effort and roads. Areas with few surveys can score low.
- A 450 m cell does not show single slopes.
- The project runs in Python, because the MATLAB licence has no Deep Learning Toolbox and no Mapping Toolbox.
- The map is not an official hazard map, and LGD boundaries are not the official Survey of India map.
