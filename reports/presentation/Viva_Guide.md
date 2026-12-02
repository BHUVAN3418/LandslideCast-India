# LandslideCast Viva Guide

## Part A: India study (main result)

### 1-minute summary

LandslideCast India maps landslide susceptibility for all of India at 450 m resolution.
It follows MathWorks Project 228: pre-process spatial data, train a cascade neural network, and map risk with 24 variables.
I used 30,810 GSI landslide records and scored 15.5 million land cells.
The stacked ensemble reached 0.955 AUC in hilly terrain with spatial cross-validation.
On independent NASA records, the hilly-terrain AUC is 0.763, and I report this number as the honest one.
Meghalaya is the most prone state, and Kalimpong is the most prone district.

### 5-minute presentation order

1. Open the dashboard and press "Run India scan". The 13-slide deck follows the same order.
2. State the brief and its 3 stages, then show the requirement table.
3. Explain the 24 variables and the 450 m grid.
4. Explain the cascade network and why it runs in Python.
5. Show the hard tests: spatial CV, region hold-out, recent events, NASA.
6. Show the road bias check and the model agreement map.
7. Show the state and district rankings.
8. State the limits.

### Likely questions and answers

**How sure is the map?**
The 4 base models vote on each cell. Where all 4 agree, the map is reliable. They disagree on 12.2% of the land, and the ensemble AUC there falls to 0.832. 36.6% of the high classes are contested, mostly in Andaman and Nicobar, the Manipur valley and the Assam plains.

**Why is the NASA AUC (0.763) much lower than the CV AUC (0.955)?**
The NASA points are new places, far from any GSI record, and they have up to 5 km location error. CV points come from the same survey as the training data. The NASA score is the better estimate for new places.

**What is a cascade-forward network?**
It is a feed-forward network where each layer also receives the original inputs and all earlier layers. MATLAB builds it with `cascadeforwardnet`. My network has 2 hidden layers and 679 weights.

**Why Levenberg-Marquardt?**
The brief follows MATLAB, where `trainlm` is the default. Levenberg-Marquardt mixes Gauss-Newton and gradient descent. It converges fast on small networks.

**Why did you not use MATLAB?**
The licence has no Deep Learning Toolbox and no Mapping Toolbox. I copied the MATLAB methods in Python and wrote GeoTIFF and CSV outputs that MATLAB can read.

**Road distance is the top variable. Is the model just finding roads?**
Partly. GSI maps many landslides along roads. Without road distance, hilly AUC falls from 0.954 to 0.904, which is still strong. District ranks keep a Spearman correlation of 0.98, so the ranking does not depend on roads.

**Why is Meghalaya first and not Himachal Pradesh?**
The ranking uses the mean score of all land in a state. Almost all of Meghalaya is steep, wet hill land. Himachal Pradesh has more records, but it also has high, dry land with low scores.

**Why sample half of the non-landslide cells from hilly terrain?**
With only random land, the model can learn "hill versus plain" and get a high score for no real skill. Hilly negatives force it to separate slopes that fail from slopes that do not.

**Is the 99.5% capture real?**
It uses out-of-fold scores, so no cell is scored by a model that saw it. The classes are fixed shares of land, so the top 15% of India holds 99.5% of GSI landslide cells.

**Why does the NRSC hazard map agree only weakly?**
NRSC zones use different methods, inputs and scales. A likely cause is that all NRSC zones in Himachal Pradesh and Uttarakhand are hilly, so my scores have a narrow range there, but I did not test this cause. The Northeast agrees better (0.48).

### Numbers to remember

| Item | Value |
|---|---|
| Cells scored | 15,504,139 (3,139,588 km²) |
| GSI records and unique cells | 30,810 and 21,329 |
| Ensemble AUC, all and hilly | 0.970 and 0.955 |
| Cascade network AUC, all and hilly | 0.965 and 0.950 |
| Region hold-out AUC | 0.960, 0.915, 0.903 |
| Recent events AUC | 0.882 |
| NASA hilly AUC | 0.763 |
| Hilly AUC without road distance | 0.904 |
| Shuffled labels AUC | 0.500 |
| Contested land and AUC there | 12.2% and 0.832 |
| Western Ghats hold-out, hilly AUC | 0.819 |

### Do not claim

- Do not call the map an official hazard map.
- Do not say the score is a probability for a given year.
- Do not say that road distance has no effect.
- Do not say that the work ran in MATLAB.

## Part B: Oregon pilot study

## 1-minute project summary

LandslideCast maps landslide susceptibility across lidar-mapped Oregon at 30 m resolution.
It uses 98,873 samples, 25 terrain and land-cover features, and 33 × 33 terrain patches.
I compared 7 models with spatial block cross-validation.
The selected stacked ensemble reached 0.884 AUC in spatial CV and 0.850 on held-out recent landslides.
I tested the result with label permutation, leakage comparison, calibration and conformal prediction.

## 5-minute presentation order

1. State the problem and the risk of spatial leakage.
2. Show the study area and the 3 data sources.
3. Explain the pipeline and the 25 features.
4. Explain the spatial validation design.
5. Show the leaderboard and state that fusion scored higher on the recent test.
6. Show SHAP and the ablation result.
7. Show the risk map and the frequency ratio table.
8. State the limits.

## Likely questions and answers

**Why did you not use a random train-test split?**
Nearby cells are similar. A random split puts near-duplicates in train and test. In this project, random CV reported 0.014 more AUC than spatial CV.

**Why is the stacked ensemble selected if fusion scored higher on the recent test?**
I selected the model with spatial CV before I used the test result. A change after viewing the test would make that test biased. The fusion model is a valid candidate for a future study.

**What does AUC 0.884 mean?**
A random landslide sample gets a higher score than a random non-landslide sample in about 88.4% of pairs.

**Why is the map AUC only 0.730?**
The map scores every cell, including deposit edges and steep land with no mapped landslide. The sample AUC uses a designed balanced sample. The two numbers answer different questions.

**Is the output a probability?**
No. The training data has about 50% landslides, which is much higher than in nature. The output is a relative susceptibility score.

**How do you know that the model does not learn noise?**
I shuffled the labels 10 times. The mean AUC was 0.494, with a range of 0.458 to 0.519.

**What is the most important feature group?**
Multi-scale relief. Adding this group raised spatial CV AUC from 0.812 to 0.874. SHAP also ranks roughness and 450 m slope highest.

**What does conformal prediction add?**
It gives a prediction set with a target coverage. At a 90% target, recent test coverage was 88.4%. It flagged 22.7% of recent points as uncertain.

**Why is landslide coverage only 85.2%?**
The recent test differs from the calibration data in location and time. Conformal guarantees need exchangeable data, and this shift weakens the guarantee.

**Why does the slope baseline score higher on the recent test than on CV?**
The two sets differ. CV spans the whole domain, and recent events cluster near Portland and along roads. A likely cause is that slope separates this local sample better, but I did not test that cause. I therefore compare models on the same points with paired intervals.

**What is the largest weakness?**
The DEM shows terrain after failure. The model therefore partly recognizes existing landslide shapes, and it does not predict new failures in time.

**Why use Python and not only MATLAB?**
The available MATLAB license has no Mapping or Deep Learning Toolbox. Python gave access to the geospatial and GPU tools that the pipeline needs.

**What would you improve next?**
I would add geology and rainfall inputs, use bare-earth lidar, and validate on a future inventory release.

## Numbers to remember

| Item | Value |
|---|---|
| Samples and features | 98,873 and 25 |
| Spatial CV AUC | 0.884 ± 0.018 |
| Recent test AUC | 0.850 (0.829 to 0.868) |
| Top 20% risk capture | 73.3% |
| Permutation AUC | 0.494 |
| Conformal coverage | 88.4% |
| High + Very high map area | 34.5%, with 58.7% of landslide cells |

## Do not claim

- Do not say that the model predicts when a landslide will occur.
- Do not call the score an annual probability.
- Do not say that the ensemble beat every model on every test.
- Do not say that the recent set is a strict future forecast.
