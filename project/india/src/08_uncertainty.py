"""Map where the 4 base models agree or disagree on high susceptibility.

Each base model (logistic, random forest, LightGBM, cascade network) ranks all land cells.
A cell's votes are the number of models that put it in their own top 15% of land,
the same share that the ensemble's high and very high classes hold.
4 votes: all models agree the cell is high. 0 votes: all agree it is not.
1 to 3 votes: the models disagree, so the cell is "contested".

The out-of-fold test asks whether contested cells are really uncertain:
it reports the landslide share of out-of-fold samples for each vote count.
Run after 05_score_india.py.
"""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.transform import from_origin
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

SPEC = importlib.util.spec_from_file_location("train_india", Path(__file__).with_name("04_train_india.py"))
T = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(T)
Prep = T.Prep  # The saved preprocessor was pickled from 04_train_india.py running as __main__.

GRID, RESULTS, MODELS, META, FEATURES, BASES = T.GRID, T.RESULTS, T.MODELS, T.META, T.FEATURES, T.BASES
BATCH = 1_000_000
TOP = 85.0  # The high and very high classes hold the top 15% of land.
NODATA = 255
OLD_OUTPUTS = ["model_spread_map.npy", "india_model_disagreement_450m.tif"]  # From the first, percentile-range version.


def base_scores(rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
    bundle = joblib.load(MODELS / "sklearn_models.joblib")
    model = {"prep": bundle["prep"], "logistic": bundle["logistic"], "random_forest": bundle["random_forest"],
             "lightgbm": lgb.Booster(model_file=str(MODELS / "lightgbm.txt")),
             "cascade_nn": [t.to(T.DEVICE) for t in torch.load(MODELS / "cascade_nn.pt")]}
    arrays = [np.load(GRID / f"{f}.npy", mmap_mode="r") for f in FEATURES]
    out = np.zeros((len(BASES), len(rr)), np.float32)
    start = time.time()
    for s in range(0, len(rr), BATCH):
        e = min(s + BATCH, len(rr))
        X = np.column_stack([a[rr[s:e], cc[s:e]] for a in arrays]).astype(np.float32)
        pred = T.predict_models(model, X)
        for i, name in enumerate(BASES):
            out[i, s:e] = pred[name]
        print(f"scored {e:,} of {len(rr):,}  {time.time() - start:.0f} s", flush=True)
    return out


def write_tif(name: str, grid: np.ndarray) -> None:
    prof = {"driver": "GTiff", "height": grid.shape[0], "width": grid.shape[1], "count": 1, "dtype": "uint8",
            "crs": META["crs"], "transform": from_origin(META["x0"], META["y1"], META["cell"], META["cell"]),
            "nodata": NODATA, "compress": "deflate", "tiled": True, "predictor": 2}
    with rasterio.open(RESULTS / name, "w", **prof) as dst:
        dst.write(grid, 1)


def oof_by_votes(thresholds: np.ndarray) -> dict:
    """Landslide share of out-of-fold samples for each vote count, with each model's land threshold."""
    oof = np.load(RESULTS / "oof.npz")
    samples = pd.read_parquet(RESULTS / "samples.parquet", columns=["label", "relief"])
    y, hilly = samples.label.values, samples.relief.values >= T.HILLY_RELIEF
    votes = np.sum([oof[b] >= thresholds[i] for i, b in enumerate(BASES)], axis=0)
    rows = []
    for k in range(5):
        m = votes == k
        rows.append({"votes": k, "samples": int(m.sum()), "landslides": int(y[m].sum()),
                     "landslide_share": float(y[m].mean()) if m.any() else None,
                     "hilly_landslide_share": float(y[m & hilly].mean()) if (m & hilly).any() else None})
    agreed = (votes == 0) | (votes == 4)
    out = {"by_votes": rows,
           "landslides_with_4_votes": float((votes[y == 1] == 4).mean()),
           "landslides_contested": float(((votes[y == 1] >= 1) & (votes[y == 1] <= 3)).mean()),
           "landslides_with_0_votes": float((votes[y == 1] == 0).mean()),
           "ensemble_auc_agreed": float(roc_auc_score(y[agreed], oof["stacked_ensemble"][agreed])),
           "ensemble_auc_contested": float(roc_auc_score(y[~agreed], oof["stacked_ensemble"][~agreed])),
           "contested_samples": int((~agreed).sum())}
    return out


def main() -> None:
    for name in OLD_OUTPUTS:
        (RESULTS / name).unlink(missing_ok=True)
    mask = np.load(GRID / "mask.npy") > 0
    water = np.asarray(np.load(GRID / "lc_water.npy", mmap_mode="r"))
    valid = mask & (water < 0.8)
    rr, cc = np.nonzero(valid)
    print("cells to score", len(rr), flush=True)
    scores = base_scores(rr, cc)
    thresholds = np.percentile(scores, TOP, axis=1)
    votes = (scores >= thresholds[:, None]).sum(0).astype(np.uint8)

    votes_map = np.full(mask.shape, NODATA, np.uint8)
    votes_map[rr, cc] = votes
    np.save(RESULTS / "model_votes_map.npy", votes_map)
    write_tif("india_model_votes_high_450m.tif", votes_map)

    class_map = np.load(RESULTS / "class_map.npy")[rr, cc]
    relief = np.asarray(np.load(GRID / "relief.npy", mmap_mode="r"))[rr, cc]
    top = class_map >= 4
    hill = relief >= T.HILLY_RELIEF
    contested = (votes >= 1) & (votes <= 3)
    summary = {
        "models": BASES,
        "cells": int(len(rr)),
        "definition": "votes = number of the 4 base models that put a cell in their own top 15% of land; contested = 1 to 3 votes",
        "model_thresholds_top15": dict(zip(BASES, thresholds.astype(float).tolist())),
        "votes_share_of_land": {int(k): float((votes == k).mean()) for k in range(5)},
        "votes_share_of_ensemble_top15": {int(k): float((votes[top] == k).mean()) for k in range(5)},
        "contested_share_land": float(contested.mean()),
        "contested_share_hilly": float(contested[hill].mean()),
        "contested_share_flat": float(contested[~hill].mean()),
        "contested_share_of_ensemble_top15": float(contested[top].mean()),
        "contested_km2": float(contested.sum() * (META["cell"] / 1000) ** 2),
        "model_rank_spearman": {f"{a}|{b}": float(spearmanr(scores[i][::50], scores[j][::50])[0])
                                for i, a in enumerate(BASES) for j, b in enumerate(BASES) if i < j},
        "oof": oof_by_votes(thresholds),
    }

    district = np.load(GRID / "district_id.npy")[rr, cc]
    names = pd.read_csv(GRID / "districts.csv")
    frame = pd.DataFrame({"id": district, "contested": contested, "agree4": votes == 4, "top": top, "votes": votes})
    frame = frame[frame.id > 0]
    table = frame.groupby("id").agg(contested_share=("contested", "mean"), all4_high_share=("agree4", "mean"),
                                    ensemble_high_share=("top", "mean"), mean_votes=("votes", "mean"), cells=("votes", "size"))
    table = table.reset_index().merge(names, on="id", how="left").rename(columns={"dtname": "district"})
    table.to_csv(RESULTS / "district_uncertainty.csv", index=False, float_format="%.4f")
    summary["most_contested_districts"] = (table[table.cells >= 200].sort_values("contested_share", ascending=False)
                                           .head(10)[["district", "state", "contested_share", "ensemble_high_share"]].to_dict("records"))
    (RESULTS / "uncertainty.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
