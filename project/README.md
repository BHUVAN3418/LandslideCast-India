# Project code

| Folder or file | Content |
|---|---|
| `india/src/` | The India pipeline, scripts 01 to 10 |
| `india/models/` | Trained models |
| `india/results/` | Small result files (the large grids are not in the repo) |
| `india/dashboard/` | `LandslideCast_India.html`, the offline dashboard in 1 file |
| `india/figures/` | Report figures |
| `oregon/` | The Oregon pilot, with the same structure |
| `PROJECT_GUIDE.md` | A full guide to the project |
| `decisions.md` | Each design decision and the reason for it |
| `DESIGN.md`, `PRODUCT.md` | The dashboard design system and product brief |
| `requirements.txt` | Python packages |

## Set up

Python 3.12 is necessary. A CUDA GPU makes the cascade network training faster.

```powershell
cd project
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the India pipeline

Run the scripts from the `project` folder in this order. The order is not the number order: script 08 must run before 06.

| Step | Script | Result |
|---|---|---|
| 1 | `india\src\01_download_vectors.py` | Vector data in `india/data/` |
| 2 | `india\src\02_download_rasters.py` | Elevation, land cover and rainfall |
| 3 | `india\src\03_build_grid.py` | The 450 m grid with 24 variables |
| 4 | `india\src\04_train_india.py` | `samples.parquet`, 5 models, spatial cross-validation, `metrics.json` |
| 5 | `india\src\05_score_india.py` | Score of each land cell, rankings, NASA test |
| 6 | `india\src\08_uncertainty.py` | Model agreement |
| 7 | `india\src\06_export_india.py` | Dashboard data |
| 8 | `india\src\07_build_page.py` | `india/dashboard/LandslideCast_India.html` |
| 9 | `india\src\09_figures.py` | Report figures |
| 10 | `india\src\10_report_pdf.py` | Report PDF (needs Microsoft Edge) |

Example:

```powershell
.venv\Scripts\python.exe india\src\04_train_india.py
```

## Train without the downloads

Script 04 uses `india/results/samples.parquet` if the file exists. The repo includes `india/data/grid/grid_meta.json`, which script 04 also reads.

1. Copy `datasets/india/training/samples.parquet` into `project/india/results/`.
2. Run step 4.

Step 5 and later need the full grid from step 3.

## Run the Oregon pilot

Run `oregon\src\01_download.py` to `oregon\src\07_export_dashboard.py` in number order. Open `oregon/dashboard/index.html` to see the result.

## MATLAB

The cascade network copies MATLAB `cascadeforwardnet([12 6])` with `trainlm` (Levenberg-Marquardt). The project uses Python, because the available MATLAB licence has no Deep Learning Toolbox and no Mapping Toolbox.
