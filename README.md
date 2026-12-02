# LandslideCast India

**Where in India are landslides most likely?** LandslideCast maps landslide susceptibility for all of India on one 450 m grid. It uses 30,810 Geological Survey of India (GSI) landslide records and 24 open variables. A stacked ensemble with a MATLAB-style cascade-forward neural network makes the map, and 17 tests check it.

**Live site:** https://landslidecast-india.pages.dev

| Most prone state | Most prone district | Spatial CV AUC, hilly land | Independent NASA test, hilly land |
|---|---|---|---|
| Meghalaya | Kalimpong, West Bengal | 0.955 | 0.763 |

This is an end-semester project on MathWorks Challenge Project 228, "Landslide Susceptibility Mapping". A pilot on Oregon, USA, tested the method first.

## Open it

| What | How |
|---|---|
| Website | https://landslidecast-india.pages.dev |
| Offline dashboard, 1 click | Download the repo and double-click `Launch-LandslideCast.bat`. No internet or installation is needed. |
| Offline dashboard, direct | Open `project/india/dashboard/LandslideCast_India.html` in any browser. |
| Technical report | [reports/india/LandslideCast_India_Report.pdf](reports/india/LandslideCast_India_Report.pdf) |
| IEEE paper | [reports/ieee/LandslideCast_IEEE.pdf](reports/ieee/LandslideCast_IEEE.pdf), LaTeX source [LandslideCast_IEEE.tex](reports/ieee/LandslideCast_IEEE.tex) |
| Slides | [reports/presentation/LandslideCast_India_Viva_Slides.pdf](reports/presentation/LandslideCast_India_Viva_Slides.pdf) |

## Repository layout

```
LandslideCast-India/
├── project/          All code, models, dashboards and project documents
│   ├── india/        India pipeline: src/ (scripts 01-10), models/, results/, dashboard/, figures/
│   ├── oregon/       Oregon pilot: src/, models/, results/, dashboard/, figures/
│   └── PROJECT_GUIDE.md, decisions.md, DESIGN.md, requirements.txt
├── datasets/         Training table, label inventories, boundaries, context layers, result tables
├── reports/          Technical report, IEEE paper, slides, viva guide, Oregon report, figures
├── site/             The website (Cloudflare Pages)
├── tools/            Site deploy script and the release file list
└── Launch-LandslideCast.bat   1-click offline dashboard
```

Each folder has its own README: [project](project/README.md), [datasets](datasets/README.md), [reports](reports/README.md).

## Results

| Model | AUC | Hilly AUC | PR-AUC | Brier |
|---|---|---|---|---|
| **Stacked ensemble (map)** | **0.969** | **0.955** | **0.922** | **0.061** |
| LightGBM | 0.969 | 0.953 | 0.921 | 0.065 |
| Random forest | 0.968 | 0.952 | 0.914 | 0.065 |
| Cascade neural network | 0.965 | 0.950 | 0.916 | 0.067 |
| Logistic regression | 0.953 | 0.935 | 0.891 | 0.079 |
| Slope only (baseline) | 0.670 | 0.499 | 0.407 | 0.230 |

Spatial block cross-validation with 100 km blocks and a 10 km buffer. Values are the mean of 5 folds.

| Hard test | Hilly AUC |
|---|---|
| Hold out Western Himalaya | 0.960 |
| Hold out Eastern Himalaya and Northeast | 0.913 |
| Hold out Western Ghats and South | 0.819 |
| Events from 2018 onward | 0.868 |
| NASA Global Landslide Catalog, new places | 0.763 |

**Known weak points.** Road distance is the strongest variable, which shows survey bias. Without it, the NASA hilly AUC falls to 0.724, but district ranks keep a Spearman correlation of 0.98. The 4 base models disagree on 12.2% of the land, and the AUC on these cells is 0.832.

## Method

1. Build one EPSG:7755 grid of 450 m cells over 3,139,588 km² of land.
2. Compute 24 variables: terrain from Copernicus GLO-90, land cover from ESA WorldCover 2021, rainfall from CHIRPS, geology and lineaments from GSI, faults from GEM, seismic zones from BIS, roads and rivers.
3. Sample 21,329 landslide cells and 42,636 negative cells. 58% of the negative cells are on hilly land.
4. Train logistic regression, random forest, LightGBM and a cascade-forward network (hidden layers 12 and 6, Levenberg-Marquardt, as MATLAB `cascadeforwardnet` and `trainlm`).
5. Stack the 4 models with a logistic meta-model, and score 15,504,139 land cells.
6. Test with spatial folds, region hold-outs, recent events, the NASA catalogue, a road-free model and model agreement.

## Reproduce

Python 3.12. A CUDA GPU makes training faster. See [project/README.md](project/README.md) for the full steps.

```powershell
cd project
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the India scripts in this order from the `project` folder. Scripts 01 and 02 download the raw data.

```powershell
.venv\Scripts\python.exe india\src\01_download_vectors.py
.venv\Scripts\python.exe india\src\02_download_rasters.py
.venv\Scripts\python.exe india\src\03_build_grid.py
.venv\Scripts\python.exe india\src\04_train_india.py
.venv\Scripts\python.exe india\src\05_score_india.py
.venv\Scripts\python.exe india\src\08_uncertainty.py
.venv\Scripts\python.exe india\src\06_export_india.py
.venv\Scripts\python.exe india\src\07_build_page.py
.venv\Scripts\python.exe india\src\09_figures.py
.venv\Scripts\python.exe india\src\10_report_pdf.py
```

Script 10 needs Microsoft Edge to print the PDF.

## Limits

- The score is relative susceptibility. It is not an annual landslide probability.
- The GSI inventory follows survey effort and roads, so road distance carries some survey bias.
- A 450 m cell cannot show a single slope or road cut. Contested cells need a field check.
- The project runs in Python, because the available MATLAB licence has no Deep Learning Toolbox and no Mapping Toolbox.
- The map is not an official hazard map. LGD boundaries are not the official Survey of India map.

## Data sources and licences

GSI landslide inventory, geology, lineaments and earthquakes; LGD 2024 boundaries; NASA Global Landslide Catalog; Copernicus GLO-90 DEM; ESA WorldCover 2021; CHIRPS; India-WRIS rivers; MoRTH highways; PMGSY rural roads; BIS seismic zones; GEM active faults; NRSC NDEM hazard zones (comparison only). [datasets/README.md](datasets/README.md) gives the licence of each source.

## Licence

Code: MIT, see [LICENSE](LICENSE). Data files keep the licence of their source.

## Citation

See [CITATION.cff](CITATION.cff).
