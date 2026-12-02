"""Score every 450 m land cell in India, rank districts and states, find hotspots, and run external checks."""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import geopandas as gpd
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import rasterio
import torch
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

SPEC = importlib.util.spec_from_file_location("train_india", Path(__file__).with_name("04_train_india.py"))
T = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(T)
Prep = T.Prep  # The saved preprocessor was pickled from 04_train_india.py running as __main__.

ROOT, GRID, VEC, RESULTS, MODELS, META, FEATURES = T.ROOT, T.GRID, T.VEC, T.RESULTS, T.MODELS, T.META, T.FEATURES
CLASSES = ["Very low", "Low", "Moderate", "High", "Very high"]
BREAKS = [40, 70, 85, 95]
CELL_KM2 = (META["cell"] / 1000) ** 2
BATCH = 1_000_000
STABLE_RANKS = 25
GOOD_LOCATION = {"exact", "1km", "5km"}


def score_cells(rr: np.ndarray, cc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bundle = joblib.load(MODELS / "sklearn_models.joblib")
    booster = lgb.Booster(model_file=str(MODELS / "lightgbm.txt"))
    thetas = [t.to(T.DEVICE) for t in torch.load(MODELS / "cascade_nn.pt")]
    samples = pd.read_parquet(RESULTS / "samples.parquet")
    keep = [i for i, f in enumerate(FEATURES) if f != "dist_road"]
    cat = [keep.index(T.LITH)]
    no_road = T.lgb_fit(samples[FEATURES].values.astype(np.float32)[:, keep], samples.label.values, 600, cat)
    arrays = [np.load(GRID / f"{f}.npy", mmap_mode="r") for f in FEATURES]
    main, alt = np.zeros(len(rr), np.float32), np.zeros(len(rr), np.float32)
    model = {"prep": bundle["prep"], "logistic": bundle["logistic"], "random_forest": bundle["random_forest"],
             "lightgbm": booster, "cascade_nn": thetas}
    start = time.time()
    for s in range(0, len(rr), BATCH):
        e = min(s + BATCH, len(rr))
        X = np.column_stack([a[rr[s:e], cc[s:e]] for a in arrays]).astype(np.float32)
        pred = T.predict_models(model, X)
        main[s:e] = bundle["meta"].predict_proba(T.stack_x(pred))[:, 1]
        alt[s:e] = no_road.predict(X[:, keep])
        print(f"scored {e:,} of {len(rr):,}  {time.time() - start:.0f} s", flush=True)
    return main, alt


def classes(score: np.ndarray) -> tuple[np.ndarray, list[float]]:
    cuts = np.percentile(score, BREAKS).astype(float).tolist()
    return np.digitize(score, cuts).astype(np.uint8), cuts


def write_tif(name: str, array: np.ndarray, dtype: str, nodata) -> None:
    prof = {"driver": "GTiff", "height": array.shape[0], "width": array.shape[1], "count": 1, "dtype": dtype,
            "crs": META["crs"], "transform": from_origin(META["x0"], META["y1"], META["cell"], META["cell"]),
            "nodata": nodata, "compress": "deflate", "tiled": True, "predictor": 2 if dtype == "uint8" else 3}
    with rasterio.open(RESULTS / name, "w", **prof) as dst:
        dst.write(array, 1)


def inventory_cells(shape) -> pd.DataFrame:
    L = pd.read_parquet(VEC / "landslides.parquet", columns=["LONGITUDE", "LATITUDE"])
    lon, lat = pd.to_numeric(L.LONGITUDE, errors="coerce").values, pd.to_numeric(L.LATITUDE, errors="coerce").values
    ok = np.isfinite(lon) & np.isfinite(lat)
    x, y = Transformer.from_crs(4326, META["crs"], always_xy=True).transform(lon[ok], lat[ok])
    r, c = ((META["y1"] - y) / META["cell"]).astype(int), ((x - META["x0"]) / META["cell"]).astype(int)
    keep = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    return pd.DataFrame({"r": r[keep], "c": c[keep]})


def aggregate(key: np.ndarray, n: int, score, cls, alt, alt_cls) -> pd.DataFrame:
    cells = np.bincount(key, minlength=n)
    safe = np.maximum(cells, 1)
    return pd.DataFrame({"cells": cells, "area_km2": cells * CELL_KM2, "mean_score": np.bincount(key, score, n) / safe,
                         "high_share": np.bincount(key, cls >= 3, n) / safe, "very_high_share": np.bincount(key, cls == 4, n) / safe,
                         "high_area_km2": np.bincount(key, cls >= 3, n) * CELL_KM2,
                         "mean_score_no_road": np.bincount(key, alt, n) / safe,
                         "high_share_no_road": np.bincount(key, alt_cls >= 3, n) / safe})


def finish(table: pd.DataFrame) -> pd.DataFrame:
    table = table[table.cells > 0].copy()
    table["rank"] = table.mean_score.rank(ascending=False, method="first").astype(int)
    table["rank_no_road"] = table.mean_score_no_road.rank(ascending=False, method="first").astype(int)
    table["rank_shift"] = table.rank_no_road - table["rank"]
    table["landslides_per_100km2"] = table.inventory_records / table.area_km2 * 100
    return table.sort_values("rank")


def hotspots(score_map: np.ndarray, district: np.ndarray, names: pd.DataFrame, inv: pd.DataFrame, n: int = 30) -> pd.DataFrame:
    filled = np.nan_to_num(score_map, nan=0.0)
    smooth = ndi.uniform_filter(filled, 21, mode="constant")
    peak = (smooth == ndi.maximum_filter(smooth, 111, mode="constant")) & np.isfinite(score_map)
    rr, cc = np.nonzero(peak)
    order = np.argsort(-smooth[rr, cc])[:n]
    tree = T.cKDTree(np.c_[inv.r.values, inv.c.values])
    to_geo = Transformer.from_crs(META["crs"], 4326, always_xy=True)
    rows = []
    lookup = names.set_index("id")
    for rank, i in enumerate(order, 1):
        r, c = int(rr[i]), int(cc[i])
        lon, lat = to_geo.transform(META["x0"] + (c + .5) * META["cell"], META["y1"] - (r + .5) * META["cell"])
        d = int(district[r, c])
        rows.append({"rank": rank, "district": lookup.dtname.get(d, "Unknown"), "state": lookup.state.get(d, "Unknown"),
                     "lat": round(lat, 4), "lon": round(lon, 4), "score_10km": float(smooth[r, c]),
                     "gsi_records_within_10km": len(tree.query_ball_point([r, c], 10_000 / META["cell"]))})
    return pd.DataFrame(rows)


def nasa_check(score_map, alt_map, relief, mask, inv) -> dict:
    d = pd.read_csv(ROOT / "data" / "raw" / "nasa_glc" / "glc.csv", low_memory=False)
    d = d[d.country_name.astype(str).str.strip().eq("India")]
    total = len(d)
    d = d[d.location_accuracy.isin(GOOD_LOCATION)]
    x, y = Transformer.from_crs(4326, META["crs"], always_xy=True).transform(d.longitude.values, d.latitude.values)
    r, c = ((META["y1"] - y) / META["cell"]).astype(int), ((x - META["x0"]) / META["cell"]).astype(int)
    keep = (r >= 0) & (r < mask.shape[0]) & (c >= 0) & (c < mask.shape[1])
    r, c = r[keep], c[keep]
    on = mask[r, c]
    r, c = r[on], c[on]
    gsi = np.zeros(mask.shape, bool)
    gsi[inv.r.values, inv.c.values] = True
    near = ndi.binary_dilation(gsi, ndi.generate_binary_structure(2, 2), iterations=T.EXCLUDE_CELLS)
    fresh = ~near[r, c]
    r, c = r[fresh], c[fresh]
    cells = np.unique(np.c_[r, c], axis=0)
    rng = np.random.default_rng(T.SEED)
    land = mask & ~near & np.isfinite(score_map)
    ra, ca = np.nonzero(land)
    pa = rng.choice(len(ra), min(20_000, len(ra)), replace=False)
    rh, ch = np.nonzero(land & (relief >= T.HILLY_RELIEF))
    ph = rng.choice(len(rh), min(20_000, len(rh)), replace=False)
    out = {"india_records": int(total), "good_location_records": int(keep.sum()), "cells_away_from_gsi": int(len(cells))}
    for name, grid in {"all_24": score_map, "no_road": alt_map}.items():
        s = ndi.uniform_filter(np.nan_to_num(grid, nan=0.0), 11, mode="constant")
        pos = s[cells[:, 0], cells[:, 1]]
        for label, (bg_r, bg_c) in {"all_land": (ra[pa], ca[pa]), "hilly_land": (rh[ph], ch[ph])}.items():
            neg = s[bg_r, bg_c]
            out[f"{name}_{label}_auc"] = float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))
    return out


def ndem_check(score_map, alt_map, transform) -> dict:
    g = gpd.read_parquet(VEC / "ndem_hazard.parquet", columns=["grid_code", "zone", "geometry"]).to_crs(META["crs"])
    g = g[g.grid_code.between(1, 6)]
    out = {}
    for zone, part in g.groupby("zone"):
        code = rasterize(((p, int(v)) for p, v in zip(part.geometry, part.grid_code)), out_shape=score_map.shape,
                         transform=transform, dtype="uint8", fill=0)
        use = (code > 0) & np.isfinite(score_map)
        rows = pd.DataFrame({"code": code[use], "score": score_map[use], "alt": alt_map[use]})
        sample = rows.sample(min(200_000, len(rows)), random_state=T.SEED)
        out[str(zone)] = {"cells": int(len(rows)), "spearman_all_24": float(spearmanr(sample.code, sample.score).statistic),
                          "spearman_no_road": float(spearmanr(sample.code, sample.alt).statistic),
                          "mean_score_by_code": {int(k): float(v) for k, v in rows.groupby("code").score.mean().items()},
                          "cells_by_code": {int(k): int(v) for k, v in rows.groupby("code").size().items()}}
    return out


def main() -> None:
    mask = np.load(GRID / "mask.npy") > 0
    water = np.asarray(np.load(GRID / "lc_water.npy", mmap_mode="r"))
    valid = mask & (water < 0.8)
    rr, cc = np.nonzero(valid)
    print("cells to score", len(rr), flush=True)
    score, alt = score_cells(rr, cc)
    cls, cuts = classes(score)
    alt_cls, alt_cuts = classes(alt)
    score_map, alt_map = np.full(mask.shape, np.nan, np.float32), np.full(mask.shape, np.nan, np.float32)
    score_map[rr, cc], alt_map[rr, cc] = score, alt
    class_map = np.zeros(mask.shape, np.uint8)
    class_map[rr, cc] = cls + 1
    write_tif("india_susceptibility_450m.tif", score_map, "float32", float("nan"))
    write_tif("india_susceptibility_no_road_450m.tif", alt_map, "float32", float("nan"))
    write_tif("india_risk_classes_450m.tif", class_map, "uint8", 0)
    np.save(RESULTS / "score_map.npy", score_map)
    np.save(RESULTS / "score_no_road_map.npy", alt_map)
    np.save(RESULTS / "class_map.npy", class_map)

    inv = inventory_cells(mask.shape)
    inv = inv[mask[inv.r.values, inv.c.values]]
    inv_class = class_map[inv.r.values, inv.c.values]
    rows = []
    for k, name in enumerate(CLASSES):
        area, count = float((cls == k).mean()), float((inv_class == k + 1).sum() / max((inv_class > 0).sum(), 1))
        rows.append({"class": name, "area_km2": float((cls == k).sum() * CELL_KM2), "area_share": area, "landslide_share": count,
                     "frequency_ratio": count / area})
    pd.DataFrame(rows).round(6).to_csv(RESULTS / "risk_classes.csv", index=False)

    names = pd.read_csv(GRID / "districts.csv")
    district = np.load(GRID / "district_id.npy")
    n = int(names.id.max()) + 1
    key = district[rr, cc].astype(int)
    table = aggregate(key, n, score, cls, alt, alt_cls)
    table["id"] = table.index
    table = table.merge(names, on="id", how="left")
    counts = np.bincount(district[inv.r.values, inv.c.values].astype(int), minlength=n)
    table["inventory_records"] = counts[table.id.values]
    table = table[table.id > 0]
    d_rank = finish(table)
    d_rank = d_rank.rename(columns={"dtname": "district"})
    d_rank["rank_in_state"] = d_rank.groupby("state")["rank"].rank(method="first").astype(int)
    d_rank["rank_stable"] = d_rank.rank_shift.abs() <= STABLE_RANKS
    cols = ["rank", "district", "state", "id", "rank_in_state", "area_km2", "mean_score", "high_share", "very_high_share",
            "high_area_km2", "inventory_records", "landslides_per_100km2", "mean_score_no_road", "high_share_no_road",
            "rank_no_road", "rank_shift", "rank_stable", "cells"]
    d_rank[cols].round(6).to_csv(RESULTS / "district_ranking.csv", index=False)

    states = sorted(names.state.unique())
    state_of = np.zeros(n, int)
    state_of[names.id.values] = [states.index(s) for s in names.state]
    s_table = aggregate(state_of[key], len(states), score, cls, alt, alt_cls)
    s_table["state"] = states
    s_table["inventory_records"] = np.bincount(state_of[district[inv.r.values, inv.c.values].astype(int)], minlength=len(states))
    s_rank = finish(s_table)
    s_rank[["rank", "state", "area_km2", "mean_score", "high_share", "very_high_share", "high_area_km2", "inventory_records",
            "landslides_per_100km2", "mean_score_no_road", "high_share_no_road", "rank_no_road", "rank_shift", "cells"]] \
        .round(6).to_csv(RESULTS / "state_ranking.csv", index=False)

    hot = hotspots(score_map, district, names, inv)
    hot.round(6).to_csv(RESULTS / "hotspots.csv", index=False)
    relief = np.asarray(np.load(GRID / "relief.npy", mmap_mode="r"))
    transform = from_origin(META["x0"], META["y1"], META["cell"], META["cell"])
    all_d = gpd.read_parquet(VEC / "districts.parquet", columns=["dtname", "stname", "geometry"]).to_crs(META["crs"])
    missing = sorted(set(names.id) - set(d_rank.id))
    notes = {}
    for m in missing:
        poly = all_d.geometry.iloc[m - 1].buffer(0)
        others = all_d.drop(all_d.index[m - 1])
        hits = others[others.intersects(poly)]
        overlap = {str(a): float(g.buffer(0).intersection(poly).area / poly.area)
                   for a, g in zip(hits.dtname, hits.geometry)}
        notes[str(all_d.dtname.iloc[m - 1])] = {"polygon_km2": float(poly.area / 1e6),
                                                "overlap_share": {k: v for k, v in overlap.items() if v > .01}}
    top = {k: set(d_rank.nsmallest(k, "rank").id) & set(d_rank.nsmallest(k, "rank_no_road").id) for k in (25, 50, 100)}
    external = {"nasa_glc": nasa_check(score_map, alt_map, relief, valid, inv), "ndem": ndem_check(score_map, alt_map, transform),
                "class_cuts": cuts, "class_cuts_no_road": alt_cuts, "scored_cells": int(len(rr)),
                "scored_km2": float(len(rr) * CELL_KM2), "inventory_records_scored": int((inv_class > 0).sum()),
                "landslides_in_high_classes": float((inv_class >= 4).sum() / max((inv_class > 0).sum(), 1)),
                "high_class_area_share": float((cls >= 3).mean()),
                "district_rank_spearman_road_vs_no_road": float(spearmanr(d_rank["rank"], d_rank.rank_no_road).statistic),
                "top_k_overlap_road_vs_no_road": {str(k): len(v) for k, v in top.items()},
                "districts_ranked": int(len(d_rank)), "districts_stable": int(d_rank.rank_stable.sum()),
                "districts_without_cells": notes}
    (RESULTS / "validation_external.json").write_text(json.dumps(external, indent=2))
    print(json.dumps(external, indent=1), flush=True)
    print(s_rank[["rank", "state", "mean_score", "high_share", "inventory_records", "rank_no_road"]].head(15).round(3).to_string())
    print(d_rank[["rank", "district", "state", "mean_score", "high_share", "inventory_records", "rank_no_road"]].head(20).round(3).to_string())
    print(hot.head(12).round(3).to_string())
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
