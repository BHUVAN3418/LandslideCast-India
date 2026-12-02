# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- Primary user: the professor who grades this machine learning end-semester project.
- Situation 1: the student projects the dashboard in the viva and presents it. The professor watches from a distance and asks questions.
- Situation 2: the professor opens the offline dashboard file alone, after submission, on a laptop or desktop.
- Job: decide if the project meets MathWorks Challenge Project 228 for India, find which areas are most prone, and judge if the machine learning is rigorous.
- Secondary user: the student, who uses the dashboard to tell the project story and to answer questions.

## Product Purpose

LandslideCast India maps landslide susceptibility for all Indian land at 450 m resolution. It ranks states, districts and hotspots, and it shows the evidence for the model.
Success: the professor sees where India is most prone in the first screen. The professor trusts the result, because the tests that the model fails are as visible as the tests that it passes.

## Positioning

- 30,810 Geological Survey of India (GSI) records and 24 variables score 15,504,139 cells.
- The model is the cascade-forward network that the brief asks for, trained with Levenberg-Marquardt, inside a stacked ensemble.
- The validation measures failure as well as success: spatial block CV, region hold-outs, events from 2018 onward, an independent NASA test (hilly AUC 0.763), a road-bias check and a model-disagreement map.

## Operating Context

- Main delivery: 1 offline HTML file, `india/dashboard/LandslideCast_India.html`. It opens in any browser with no internet.
- Second delivery: a private online dashboard with the same content.
- Viewing: a projector in a viva room, and a laptop screen.
- Other deliverables: the India report with a PDF, the viva guide and a slide deck.

## Capabilities and Constraints

- Map of India: districts, states and the 450 m raster, with a state filter, district details and hotspots.
- "Run India scan": the user asked for this interaction. It shows the model as it scores India.
- Rankings, validation tests, model comparison, SHAP, ablation, road-bias check, model disagreement, Oregon pilot and limits.
- Data comes from `india/src/06_export_india.py`. `india/src/07_build_page.py` builds the page with inline d3.
- No network at view time. All data, scripts and images are inside the file.
- `page.html` also feeds the online dashboard, so it uses no `innerHTML`, no module scripts and no inline event attributes.
- Terms: "susceptibility score" (relative, not a probability), "hilly AUC", "spatial block CV", and 5 classes from very low to very high (fixed land shares 40, 30, 15, 10 and 5%).

## Brand Commitments

- Name: LandslideCast India, an academic project for MathWorks Challenge Project 228.
- Required statements: the map is not an official hazard map. LGD boundaries are not the official Survey of India map. Scores show relative susceptibility.

## Evidence on Hand

- `india/results/`: metrics, rankings, hotspots, external validation, maps and model disagreement.
- `results/`: the Oregon pilot results.
- No testimonials, endorsements or external reviews exist. Do not invent any.

## Product Principles

1. Show the answer first: where India is most prone.
2. Put the evidence beside each claim, and show weak results (NASA 0.763, Western Ghats 0.819) as clearly as strong ones.
3. Every number comes from a file in `india/results`.
4. The page must work offline, on a projector and on a laptop.

## Accessibility & Inclusion

- Projector use needs large text, high contrast and labels beside color. Color is never the only signal.
- The scan animation respects the reduced-motion setting.
