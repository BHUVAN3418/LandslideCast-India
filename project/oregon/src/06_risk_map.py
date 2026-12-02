"""Create an out-of-fold 30 m susceptibility map for the densest 50 km study chunk.

Each 25 km block is scored only by the LightGBM model that did not train on that block's
fold. Blocks without samples use the mean of all 5 fold models. The map uses LightGBM
because it can score millions of cells quickly; it is not the stacked ensemble.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import geopandas as gpd
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import rasterio

matplotlib.use("Agg")
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LightSource, ListedColormap
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
KEY = "-42_56"
CHUNK_M = 50_000.0
BUFFER_M = 5_000.0
CELL = 30.0
BLOCK_M = 25_000.0
BINS = [0, .2, .4, .6, .8, 1.0001]
NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]
RAMP = ["#fde9df", "#f7c4aa", "#ec835a", "#c94f1f", "#7d2c0d"]


def load_module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    F, T = load_module("features03", "03_features.py"), load_module("train04", "04_train.py")
    table, _, columns, _ = T.load_data()
    block_fold = table[table.split == "cv"].groupby("block").fold.first().to_dict()

    cx, cy = map(int, KEY.split("_"))
    x0, y0 = cx * CHUNK_M - BUFFER_M, cy * CHUNK_M - BUFFER_M
    x1, y1 = (cx + 1) * CHUNK_M + BUFFER_M, (cy + 1) * CHUNK_M + BUFFER_M
    width, height = int((x1 - x0) / CELL), int((y1 - y0) / CELL)
    transform = from_origin(x0, y1, CELL, CELL)
    tiles = F.chunk_tiles((x0, y0, x1, y1))
    dems = [F.dem_path(a, o) for a, o in tiles if F.dem_path(a, o).exists()]
    covers = sorted({F.wc_path(a, o) for a, o in tiles if F.wc_path(a, o).exists()})
    dem = F.warp(dems, (height, width), transform, Resampling.bilinear, np.float32, np.nan)
    lc = F.warp(covers, (height, width), transform, Resampling.mode, np.uint8, 0)
    layers = F.terrain_layers(dem, transform)
    for code, name in F.LC_NAMES.items():
        layers[f"lc_{name}_450m"] = ndi.uniform_filter((lc == code).astype(np.float32), 15, mode="nearest")

    b = int(BUFFER_M / CELL)
    core = (slice(b, height - b), slice(b, width - b))
    layers = {k: v[core] for k, v in layers.items()}
    lc, dem = lc[core], dem[core]
    h, w = dem.shape
    core_tf = from_origin(x0 + BUFFER_M, y1 - BUFFER_M, CELL, CELL)
    bbox = (x0 + BUFFER_M, y0 + BUFFER_M, x1 - BUFFER_M, y1 - BUFFER_M)

    lidar = gpd.read_parquet(RAW / "lidar_index.parquet").to_crs(5070)
    domain = ~geometry_mask(lidar.geometry.make_valid(), (h, w), core_tf)
    valid = domain & (lc != 80) & (dem > 1) & np.isfinite(dem)
    rows, cols = np.nonzero(valid)
    X = np.column_stack([layers[c][rows, cols] for c in columns]).astype(np.float32)
    px = core_tf.c + (cols + .5) * CELL
    py = core_tf.f - (rows + .5) * CELL
    blocks = pd.Series(np.floor(px / BLOCK_M).astype(int).astype(str)) + "_" + \
        pd.Series(np.floor(py / BLOCK_M).astype(int).astype(str))
    fold = blocks.map(block_fold).fillna(-1).astype(int).values

    boosters = [lgb.Booster(model_file=str(T.MODELS / f"lightgbm_fold{k}.txt")) for k in range(5)]
    score = np.zeros(len(X), np.float32)
    for k, booster in enumerate(boosters):
        mask = fold == k
        if mask.any():
            score[mask] = booster.predict(X[mask])
    unassigned = fold == -1
    if unassigned.any():
        score[unassigned] = np.mean([m.predict(X[unassigned]) for m in boosters], axis=0)
    risk = np.full((h, w), np.nan, np.float32)
    risk[rows, cols] = score

    with rasterio.open(RESULTS / "risk_map_oregon_30m.tif", "w", driver="GTiff", height=h, width=w, count=1,
                       dtype="float32", crs="EPSG:5070", transform=core_tf, nodata=np.nan,
                       compress="deflate", predictor=3, tiled=True) as out:
        out.write(risk, 1)

    dep = gpd.read_parquet(RAW / "deposits.parquet").to_crs(5070).cx[bbox[0]:bbox[2], bbox[1]:bbox[3]]
    dep = dep[dep.geometry.notna() & ~dep.geometry.is_empty].copy()
    dep["geometry"] = dep.geometry.buffer(0)
    dep = dep[~dep.geometry.is_empty]
    mapped = ~geometry_mask(dep.geometry, (h, w), core_tf) & valid
    cls = np.digitize(risk[valid], BINS) - 1
    hit = mapped[valid]
    rows_out = []
    base = hit.mean()
    for i, name in enumerate(NAMES):
        m = cls == i
        share = float(m.mean())
        rate = float(hit[m].mean()) if m.any() else 0.0
        rows_out.append({"class": name, "area_share": share, "landslide_cell_rate": rate,
                         "share_of_landslide_cells": float(hit[m].sum() / hit.sum()),
                         "frequency_ratio": rate / float(base)})

    light = LightSource(315, 45).hillshade(np.nan_to_num(dem, nan=0.0), vert_exag=2, dx=CELL, dy=CELL)
    extent = (bbox[0], bbox[2], bbox[1], bbox[3])
    fig, ax = plt.subplots(figsize=(9.2, 8.2), facecolor="#fcfcfb")
    ax.imshow(light, cmap="gray", extent=extent, vmin=0, vmax=1)
    classes = np.where(np.isfinite(risk), np.digitize(np.nan_to_num(risk), BINS) - 1, np.nan)
    ax.imshow(classes, cmap=ListedColormap(RAMP), norm=BoundaryNorm(np.arange(-.5, 5.5), 5),
              extent=extent, alpha=.78, interpolation="nearest")
    dep.boundary.plot(ax=ax, color="#0b0b0b", linewidth=.18, alpha=.55)
    ax.set(xticks=[], yticks=[], xlim=extent[:2], ylim=extent[2:], xlabel="", ylabel="")
    ax.set_title("Out-of-fold landslide susceptibility, 30 m (outlines: mapped deposits)",
                 loc="left", fontsize=12, fontweight="bold")
    ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(RAMP, NAMES)], loc="lower left",
              facecolor="#fcfcfb", framealpha=.92, edgecolor="none", title="Susceptibility class")
    halo = [patheffects.withStroke(linewidth=3, foreground="#fcfcfb")]
    ax.plot([bbox[2] - 12000, bbox[2] - 2000], [bbox[1] + 2000] * 2, c="#0b0b0b", lw=3, path_effects=halo)
    ax.text(bbox[2] - 7000, bbox[1] + 2700, "10 km", color="#0b0b0b", ha="center", fontweight="bold",
            path_effects=halo)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "07_risk_map.png", dpi=220)
    plt.close(fig)

    result = {"chunk": KEY, "model": "LightGBM, out-of-fold by 25 km block",
              "bounds_wgs84": list(transform_bounds("EPSG:5070", "EPSG:4326", *bbox)),
              "scored_cells": int(valid.sum()), "scored_km2": float(valid.sum() * CELL * CELL / 1e6),
              "mapped_deposits_in_view": int(len(dep)), "landslide_cell_base_rate": float(base),
              "pixel_auc": None, "classes": rows_out,
              "cells_without_fold_model": int(unassigned.sum())}
    from sklearn.metrics import roc_auc_score
    result["pixel_auc"] = float(roc_auc_score(hit, risk[valid]))
    (RESULTS / "risk_map.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
