# LandslideCast: Decision Record

This file lists each important decision in the project.
Each entry gives the choice, the other options, and the reason.
The numbers come from `india/results` and `results`.
Read [PROJECT_GUIDE.md](PROJECT_GUIDE.md) for a general description and [README.md](README.md) for the commands.

## Part 1: Platform and scope

### D1. Python and PyTorch, not MATLAB

- **Choice:** The pipeline runs in Python. PyTorch copies MATLAB `cascadeforwardnet` and `trainlm`.
- **Other options:** MATLAB with the Deep Learning Toolbox and the Mapping Toolbox.
- **Reason:** The available MATLAB licence has neither toolbox. Without them, MATLAB cannot build the network or read GeoTIFF files with map coordinates.
- **Effect:** The method follows the brief, but the code is not MATLAB. The outputs are GeoTIFF and CSV files, which MATLAB can read later.

### D2. A pilot on Oregon before India

- **Choice:** Test the method on Oregon first, then build the India study.
- **Other options:** Start with India directly.
- **Reason:** Oregon has a lidar-based inventory with good labels. It let me test the validation design on a smaller area.
- **Effect:** The pilot showed that random CV overstates AUC. This result led to spatial CV in the India study.

### D3. All of India, not one state

- **Choice:** Score all Indian land, then rank states and districts.
- **Other options:** Model only Uttarakhand or Kerala.
- **Reason:** The user asked for the most prone areas of India. A national model compares states on one scale.
- **Effect:** The grid has 15,504,139 land cells. The cell size must be coarse enough for one laptop.

## Part 2: Grid and data

### D4. A 450 m grid in EPSG:7755

- **Choice:** One grid of 450 m cells in EPSG:7755 (WGS 84 India NSF LCC).
- **Other options:** A grid in degrees (EPSG:4326), or 90 m or 30 m cells.
- **Reason for EPSG:7755:** It is a metric projection made for India. A cell covers about the same ground everywhere. A grid in degrees has cells that change size with latitude.
- **Reason for 450 m:** A 90 m grid for Indian land has about 388 million cells. That is too large for one laptop and the time limit. At 450 m, the full grid fits in memory maps on disk.

### D5. Terrain at 90 m, then averaged to 450 m

- **Choice:** Compute slope, curvature, TWI and other terrain variables at 90 m, then take the mean over 5 × 5 cells.
- **Other options:** Compute terrain directly on a 450 m DEM.
- **Reason:** Slope on a 450 m DEM is much lower than the true slope, because a large cell smooths the hills. The mean of 90 m slopes keeps the steep values.

### D6. Chunks with an 18 km buffer

- **Choice:** Process the DEM in 111 chunks of 225 km, each with an 18 km buffer.
- **Other options:** One pass over the full DEM, or chunks with no buffer.
- **Reason:** The full 90 m DEM does not fit in RAM. Flow accumulation for TWI and SPI needs the upslope area, so a chunk with no buffer gives wrong values at its edges.
- **Effect:** The chunks run in parallel with 8 jobs. A flag for each chunk lets a stopped run continue.

### D7. Copernicus GLO-90, not GLO-30

- **Choice:** The 90 m Copernicus DEM.
- **Other options:** GLO-30 (30 m) or SRTM.
- **Reason:** GLO-30 has 9 times more cells to download and process. The final grid is 450 m, so 30 m detail gives little benefit. Copernicus is a newer DEM than SRTM.

### D8. CHIRPS v3.0 for rainfall

- **Choice:** The mean of CHIRPS v3.0 annual totals for 2001 to 2020.
- **Other options:** CHIRPS v2.0, or IMD gridded rainfall.
- **Reason:** The CHIRPS v2.0 annual files returned HTTP 404 at download time. CHIRPS v3.0 reads directly as GeoTIFF over HTTP, with no conversion step.

### D9. LGD boundaries for states and districts

- **Choice:** Local Government Directory (LGD) 2024 boundaries, 36 states and 785 districts.
- **Other options:** GADM or Census 2011 boundaries.
- **Reason:** LGD has the current districts, for example Kalimpong and Soreng. Older sets do not have these new districts. LGD is open (CC0).
- **Effect:** Sanchor lies wholly inside the Jalore polygon, so 784 districts get a rank. The map is not the official Survey of India map.

### D10. The 24 variables

- **Choice:** 15 terrain and land-cover variables, plus 9 national layers (river, road, lineament, fault, rainfall, seismic zone, earthquake density, geological age, lithology).
- **Other options:** Only terrain variables, as in the Oregon pilot. Or a different set of 24.
- **Reason:** The brief asks for 24 variables. The set covers 7 factor groups that landslide studies use often: terrain, hydrology, land cover, human access, geology, seismic and climate.
- **Effect:** The ablation test shows how much each group adds.

### D11. Land-cover fractions, not one class per cell

- **Choice:** 4 variables for the share of tree, crop, built-up and bare land in each 450 m cell.
- **Other options:** One land-cover class code per cell.
- **Reason:** A 450 m cell often has mixed cover. Fractions keep this information, and the models use them as numbers.

## Part 3: Samples

### D12. One label for each 450 m cell

- **Choice:** Records in the same cell count once. 30,810 records give 21,329 landslide cells.
- **Other options:** Use each record as one sample.
- **Reason:** Some cells have many records from the same slope or road. Repeated cells give the same input many times, and this gives too much weight to a few places.

### D13. Non-landslide cells 3 cells or more from any record

- **Choice:** A negative cell is 3 cells (1.35 km) or more from any GSI landslide cell.
- **Other options:** Any cell with no record.
- **Reason:** GSI points have location error. A cell next to a record can also be unstable. A gap lowers the number of wrong negative labels.

### D14. Half of the negatives from hilly land

- **Choice:** Half of the negatives come from all land, and half come from land with 300 m or more local relief.
- **Other options:** All negatives from random land.
- **Reason:** Most Indian land is flat. With random negatives only, a model learns "hills versus plains" and gets a high AUC with no real skill.
- **Effect:** 42,739 of 63,965 samples are hilly. The slope baseline has a hilly AUC of 0.499, which shows that the hilly task is hard.

### D15. 2 negatives for each landslide cell

- **Choice:** 42,636 negatives for 21,329 landslide cells.
- **Other options:** A 1:1 ratio or a much larger ratio.
- **Reason:** 2:1 gives the models more variety of stable land. It keeps the training set small enough for Levenberg-Marquardt, which needs a Jacobian row for each sample.

## Part 4: Validation

### D16. Spatial block CV with 100 km blocks and a 10 km buffer

- **Choice:** 5 folds of 100 km blocks. Training cells within 10 km of a test cell are removed.
- **Other options:** Random 5-fold CV.
- **Reason:** Nearby cells are almost the same. Random CV puts near copies in train and test. In this study, random CV gives a hilly AUC of 0.976, but spatial CV gives 0.955.

### D17. Hilly AUC as the main selection metric

- **Choice:** Select models by the AUC inside hilly terrain.
- **Other options:** AUC on all samples.
- **Reason:** AUC on all samples rewards the easy hill-plain split. Hilly AUC measures the hard task: which hill slopes fail.

### D18. Extra hard tests

- **Choice:** Leave-one-region-out for 3 regions, a test on events from 2018 onward, and an independent NASA test.
- **Other options:** Spatial CV only.
- **Reason:** Spatial CV still uses the same survey in train and test. A full region hold-out tests transfer to new geology. The NASA catalogue comes from a different source.
- **Effect:** The NASA hilly AUC (0.763) is lower than the CV value. I report it as the most honest estimate for new places.

### D19. NASA records away from GSI records

- **Choice:** Use only NASA records with a location accuracy of 5 km or better, 3 cells or more from any GSI cell. This gives 255 cells. The score is smoothed over 11 cells (about 5 km) at each point.
- **Other options:** Use all NASA records in India at their exact cell.
- **Reason:** Many NASA records describe the same events as GSI. These records repeat the training labels and test nothing new. The smoothing allows for the 5 km location error.

### D20. NRSC zones as a comparison, not as labels

- **Choice:** Compare scores with NRSC NDEM hazard zones by Spearman correlation.
- **Other options:** Use NRSC zones as training labels.
- **Reason:** NRSC zones are a model output, not observed landslides. Training on them copies another model. Their licence is also non-commercial.

### D21. Label permutation, ablation, conformal prediction and SHAP

- **Choice:** Run 10 shuffled-label runs, remove each variable group, compute 90% conformal sets, and compute SHAP values.
- **Other options:** Report only the AUC table.
- **Reason:** Each check answers one question. Permutation tests for leakage (AUC 0.500). Ablation shows which groups matter. Conformal sets show the uncertainty of each prediction. SHAP shows the size and direction of each effect.

### D22. SHAP from LightGBM `pred_contrib`

- **Choice:** Use the exact tree SHAP values that LightGBM computes.
- **Other options:** Kernel SHAP on the stacked ensemble.
- **Reason:** Kernel SHAP is slow and approximate. LightGBM is the best single model by CV AUC (0.969), so its SHAP values are a good guide to the ensemble.

## Part 5: Models

### D23. The cascade-forward network with hidden layers of 12 and 6

- **Choice:** 2 hidden tanh layers. Each layer receives the inputs and all earlier layer outputs. 30 inputs and 679 weights.
- **Other options:** A deep network, or 1 hidden layer of 10 neurons (the MATLAB default).
- **Reason:** The brief names a cascade network. Levenberg-Marquardt solves a linear system with one row and one column for each weight. A network with 679 weights keeps that system small.

### D24. Levenberg-Marquardt training in float64 on the GPU

- **Choice:** Full Levenberg-Marquardt on mean squared error, as in MATLAB `trainlm`. The Jacobian uses `torch.func.vmap(grad)`. Training stops after 6 validation failures.
- **Other options:** Adam on cross-entropy.
- **Reason:** The brief follows MATLAB, where `trainlm` is the default. Levenberg-Marquardt converges in few steps on small networks. Float64 keeps the normal equations stable.

### D25. The mean of 3 seeds

- **Choice:** Train 3 cascade networks with different seeds and average the outputs.
- **Other options:** One network.
- **Reason:** Small networks trained with Levenberg-Marquardt depend on their start weights. The mean of 3 runs lowers this variance.

### D26. Quantile transform of the inputs

- **Choice:** Map each numeric variable to a normal distribution, and one-hot encode lithology. This gives 30 inputs.
- **Other options:** Standard scaling (mean and standard deviation).
- **Reason:** Distance and flow variables have very long tails. With tanh neurons, large values saturate the network. The quantile transform removes the tails.

### D27. A stacked ensemble for the map

- **Choice:** A logistic meta-model over the logits of logistic regression, random forest, LightGBM and the cascade network. The meta-model learns from out-of-fold predictions.
- **Other options:** Map with the cascade network only, or with LightGBM only.
- **Reason:** The ensemble has the highest hilly AUC (0.955) and the lowest Brier score (0.061). It keeps the required cascade network in the final map. Out-of-fold inputs stop the meta-model from learning from leaked scores.
- **Effect:** The meta-model weights are 0.43 for random forest, 0.38 for LightGBM, 0.13 for the cascade network and 0.03 for logistic regression.

### D28. A slope baseline

- **Choice:** Report slope alone as a model.
- **Other options:** Compare only learned models.
- **Reason:** A simple baseline shows how much the learned models add. Slope alone has a hilly AUC of 0.499, so the other variables carry the signal.

## Part 6: Road bias

### D29. Keep road distance, and add a no-road check

- **Choice:** Keep `dist_road` in the main model. Train a second LightGBM model without it, and score India again.
- **Other options:** Remove road distance. Or keep it with no check.
- **Reason:** Road cuts cause real landslides, so road distance has a physical meaning. GSI also maps many landslides near roads, so part of the signal is survey bias. The check measures this bias.
- **Effect:** Hilly AUC falls from 0.954 to 0.904 without road distance. District ranks keep a Spearman correlation of 0.98, so the ranking does not depend on roads.

## Part 7: Map and rankings

### D30. Fixed shares of land for the 5 classes

- **Choice:** Very low 40%, low 30%, moderate 15%, high 10%, very high 5% of scored land.
- **Other options:** Natural breaks (Jenks) or fixed score cut-offs.
- **Reason:** The score is not a probability, because the training set has far more landslides than nature. Fixed shares give classes with a clear meaning, for example "the top 5% of Indian land". They also make the frequency ratio easy to read.

### D31. Out-of-fold capture, not training capture

- **Choice:** Measure landslide capture by class with out-of-fold scores.
- **Other options:** Use the final map scores at the training cells.
- **Reason:** The final model saw every training cell. Its capture was 99.997%, which is inflated. Out-of-fold capture is 89.0% in the top 5% and 99.5% in the top 15%.

### D32. Rank by mean score

- **Choice:** Rank states and districts by the mean score of their land.
- **Other options:** Rank by the number of GSI records, or by the area in high classes.
- **Reason:** Record counts follow survey effort. The mean score compares areas of different size on one scale. The dashboard also shows the share of high and very high land and the record count.
- **Effect:** Meghalaya ranks first, because almost all of its land is wet hill land.

### D33. Hotspots as local peaks of a smoothed score

- **Choice:** Smooth the score with a 21-cell mean filter. Find peaks with a 111-cell maximum filter, and keep the top 30.
- **Other options:** List the single highest cells.
- **Reason:** The single highest cells cluster in a few valleys. Peaks of the smoothed map give 30 separate areas, each about 25 km or more from the next.

## Part 8: Dashboard and documents

### D34. Extend the existing online dashboard

- **Choice:** Add the India data and page to the online dashboard of the Oregon pilot.
- **Other options:** Publish a new online dashboard.
- **Reason:** One link holds the full project. The Oregon facts stay in the same page as the pilot section.

### D35. An offline HTML copy

- **Choice:** Build `india/dashboard/LandslideCast_India.html` with all data, d3 and the map image inside 1 file.
- **Other options:** Only the online dashboard.
- **Reason:** A classroom can have no internet, and the online dashboard is private until it is shared. The offline file opens in any browser.

### D36. A raster image for the national map

- **Choice:** Draw the risk map as a PNG under SVG district and state outlines.
- **Other options:** Draw each cell as an SVG shape.
- **Reason:** 15.5 million cells are too many for SVG. The PNG is small, and the SVG outlines still give tooltips and clicks for each district.

### D37. Simplified outlines at 1,500 m

- **Choice:** Simplify LGD polygons with a 1,500 m tolerance that keeps shared edges.
- **Other options:** Full-detail outlines.
- **Reason:** Full outlines make the page much larger and slower. The SVG map is 1,000 units wide, so 1 unit is about 3 km. A 1,500 m error is less than 1 unit.

### D38. Honest limits in every document

- **Choice:** State the NASA AUC, the road bias, the Python platform and the non-official map status in the report, the viva guide and the dashboard.
- **Other options:** Report only the CV AUC.
- **Reason:** A professor will ask about these points. A clear statement is stronger than a high number with no context.

### D39. "The Checked Drawing" as the visual design

- **Choice:** Draw the dashboard, the figures and the deck as an engineering drawing that a checker has marked. Yellow marks a result that holds, and a red ring marks a result that fails. [DESIGN.md](DESIGN.md) records the tokens and rules.
- **Other options:** A row of KPI cards over a grid of chart cards.
- **Reason:** The card layout looks like a generic template. The drawing gives the weak results the same visual weight as the strong ones.
- **Note:** The direction page closed with no answer, so this direction was chosen without the owner. Another direction can replace the look without a change to the data or the structure.

### D40. Model agreement as the uncertainty measure

- **Choice:** For each cell, count how many of the 4 base models put it in their own top 15% of land (0 to 4 votes). 1 to 3 votes is "contested". `india/src/08_uncertainty.py` writes the results.
- **Other options:** The spread of the 3 cascade seeds, or conformal intervals for each cell.
- **Reason:** Votes are easy to explain and to map. They show real model disagreement: the ensemble AUC is 0.832 on contested cells and 0.970 overall.

### D41. Report figures and PDF from scripts

- **Choice:** `india/src/09_figures.py` draws 9 figures in the dashboard colours. `india/src/10_report_pdf.py` turns the Markdown report into an HTML page and prints a PDF with Microsoft Edge.
- **Other options:** Screenshots of the dashboard, or a manual export from a word processor.
- **Reason:** Scripts rebuild every figure and the PDF after a model change. The converter uses only the Python standard library, so no new package is needed.

### D42. System fonts only

- **Choice:** Use Bahnschrift (a DIN typeface that comes with Windows) in the dashboard, the figures and the PDF. The online deck uses Barlow from Google Fonts.
- **Other options:** Download a web font into the offline file.
- **Reason:** The offline file must open with no internet, and the project downloads no extra files without the owner's permission.
