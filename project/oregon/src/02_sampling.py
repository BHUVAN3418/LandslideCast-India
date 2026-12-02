"""Clean SLIDO and build a leakage-aware sample table.

Design rules
- Study domain: only the lidar-based SLIDO inventory maps, where absence of a mapped
  landslide is meaningful.
- Positives: one interior point per unique deposit that covers at least one 30 m cell.
- Negatives: random domain points at least 60 m from every deposit and scarp flank.
- Recent-event test: dated events (2010+) with a usable location. All training samples
  within 500 m of a test point are removed.
- Cross-validation: 25 km spatial blocks assigned to 5 balanced folds.
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
CRS = 5070
SEED = 42
MIN_AREA_M2 = 900.0
NEG_CLEARANCE_M = 60.0
TEST_EXCLUSION_M = 500.0
BLOCK_M = 25_000.0
N_FOLDS = 5
FUTURE_YEAR = 2010
FUTURE_NEG_RATIO = 5
BAD_LOCATION = ("guess", "approx", "unknown")


def load(name: str) -> gpd.GeoDataFrame:
    g = gpd.read_parquet(RAW / f"{name}.parquet").to_crs(CRS)
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    values = g.geometry.values.copy()
    bad = np.flatnonzero(~shapely.is_valid(np.asarray(values)))
    fixed = np.asarray(values, dtype=object)
    dropped = 0
    for i in bad:
        try:
            fixed[i] = shapely.make_valid(fixed[i], method="linework")
        except shapely.errors.GEOSException:
            repaired = fixed[i].buffer(0)
            dropped += int(repaired.is_empty)
            fixed[i] = repaired
    g["geometry"] = gpd.GeoSeries(fixed, index=g.index, crs=g.crs)
    print(f"{name}: repaired {len(bad)} invalid geometries, {dropped} became empty")
    return g[~g.geometry.is_empty]


def random_domain_points(domain, n: int, rng: np.random.Generator) -> np.ndarray:
    x0, y0, x1, y1 = domain.bounds
    kept: list[np.ndarray] = []
    total = 0
    while total < n:
        xy = np.column_stack([rng.uniform(x0, x1, 400_000), rng.uniform(y0, y1, 400_000)])
        xy = xy[shapely.contains_xy(domain, xy[:, 0], xy[:, 1])]
        kept.append(xy)
        total += len(xy)
    return np.vstack(kept)[:n]


def clear_of(tree: shapely.STRtree, xy: np.ndarray, distance: float) -> np.ndarray:
    pts = shapely.points(xy)
    hit = tree.query(pts, predicate="dwithin", distance=distance)[0]
    keep = np.ones(len(xy), dtype=bool)
    keep[np.unique(hit)] = False
    return keep


def assign_folds(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    block = (np.floor(df.x / BLOCK_M).astype(int).astype(str) + "_" +
             np.floor(df.y / BLOCK_M).astype(int).astype(str))
    counts = df.assign(block=block).groupby("block").label.agg(["sum", "size"])
    rng = np.random.default_rng(SEED)
    order = counts.assign(r=rng.random(len(counts))).sort_values(["sum", "r"], ascending=False)
    load_pos = np.zeros(N_FOLDS)
    mapping: dict[str, int] = {}
    for key, row in order.iterrows():
        fold = int(np.argmin(load_pos))
        mapping[key] = fold
        load_pos[fold] += row["sum"]
    return block, block.map(mapping).astype(int)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    log: dict = {}

    lidar = load("lidar_index")
    domain = shapely.union_all(lidar.geometry.values)
    shapely.prepare(domain)
    log["domain_km2"] = round(domain.area / 1e6, 1)

    dep = load("deposits")
    log["deposits_raw"] = len(dep)
    wkb = dep.geometry.to_wkb()
    dep = dep[~wkb.duplicated()].copy()
    log["deposits_after_dedup"] = len(dep)
    dep["area_m2"] = dep.area
    rep = dep.geometry.representative_point()
    inside = shapely.contains(domain, rep.values)
    dep, rep = dep[inside], rep[inside]
    log["deposits_in_domain"] = len(dep)
    big = (dep.area_m2 >= MIN_AREA_M2).values
    positives = dep[big].copy()
    positives_xy = shapely.get_coordinates(rep[big].values)
    log["positives"] = len(positives)

    flanks = load("scarp_flanks")
    hazard_geoms = np.concatenate([dep.geometry.values, flanks.geometry.values])
    hazard_tree = shapely.STRtree(hazard_geoms)

    hist = load("historic_points")
    log["historic_raw"] = len(hist)
    hist = hist[hist.geometry.geom_type == "Point"]
    hist = hist[~hist.geometry.to_wkb().duplicated()]
    hist = hist[shapely.contains(domain, hist.geometry.values)]
    loc = hist.LOC_METHOD.fillna("").str.lower()
    good_loc = ~loc.str.contains("|".join(BAD_LOCATION))
    recent = hist[(hist.YEAR.fillna(0) >= FUTURE_YEAR) & (hist.YEAR <= 2024) & good_loc]
    future_xy = shapely.get_coordinates(recent.geometry.values)
    log["recent_events"] = len(recent)

    ring: list[np.ndarray] = []
    want = len(future_xy) * FUTURE_NEG_RATIO
    total = 0
    while total < want:
        c = future_xy[rng.integers(0, len(future_xy), want * 4)]
        r = rng.uniform(1000, 5000, len(c))
        t = rng.uniform(0, 2 * np.pi, len(c))
        xy = c + np.column_stack([r * np.cos(t), r * np.sin(t)])
        xy = xy[shapely.contains_xy(domain, xy[:, 0], xy[:, 1])]
        xy = xy[clear_of(hazard_tree, xy, NEG_CLEARANCE_M)]
        ring.append(xy)
        total += len(xy)
    future_neg = np.vstack(ring)[:want]

    candidates = random_domain_points(domain, int(len(positives) * 2.2), rng)
    candidates = candidates[clear_of(hazard_tree, candidates, NEG_CLEARANCE_M)]
    negatives_xy = candidates[:len(positives)]
    if len(negatives_xy) < len(positives):
        raise RuntimeError("not enough negative candidates")

    train = pd.concat([
        pd.DataFrame({"x": positives_xy[:, 0], "y": positives_xy[:, 1], "label": 1,
                      "area_m2": positives.area_m2.values,
                      "move_class": positives.MOVE_CLASS.fillna("Unknown").str.strip().values,
                      "confidence": positives.CONFIDENCE.fillna("Unknown").str.strip().values}),
        pd.DataFrame({"x": negatives_xy[:, 0], "y": negatives_xy[:, 1], "label": 0,
                      "area_m2": 0.0, "move_class": "None", "confidence": "None"}),
    ], ignore_index=True)

    test_xy = np.vstack([future_xy, future_neg])
    near = cKDTree(test_xy).query(train[["x", "y"]].values, k=1,
                                  distance_upper_bound=TEST_EXCLUSION_M)[0]
    log["train_removed_near_recent_test"] = int(np.isfinite(near).sum())
    train = train[~np.isfinite(near)].reset_index(drop=True)
    train["block"], train["fold"] = assign_folds(train)
    train["split"] = "cv"

    future = pd.concat([
        pd.DataFrame({"x": future_xy[:, 0], "y": future_xy[:, 1], "label": 1,
                      "area_m2": np.nan,
                      "move_class": recent.MOVE_CLASS.fillna("Unknown").str.strip().values,
                      "confidence": "Unknown", "year": recent.YEAR.values}),
        pd.DataFrame({"x": future_neg[:, 0], "y": future_neg[:, 1], "label": 0,
                      "area_m2": 0.0, "move_class": "None", "confidence": "None", "year": np.nan}),
    ], ignore_index=True)
    future["block"] = "recent"
    future["fold"] = -1
    future["split"] = "recent_test"

    table = pd.concat([train, future], ignore_index=True)
    table.insert(0, "sample_id", np.arange(len(table)))
    table.to_parquet(OUT / "samples.parquet", index=False)

    log.update({
        "cv_samples": int((table.split == "cv").sum()),
        "cv_positives": int(((table.split == "cv") & (table.label == 1)).sum()),
        "cv_negatives": int(((table.split == "cv") & (table.label == 0)).sum()),
        "recent_test_positives": int(((table.split == "recent_test") & (table.label == 1)).sum()),
        "recent_test_negatives": int(((table.split == "recent_test") & (table.label == 0)).sum()),
        "spatial_blocks": int(train.block.nunique()),
    })
    log["fold_positives"] = {int(k): int(v) for k, v in
                             train[train.label == 1].fold.value_counts().sort_index().items()}
    (ROOT / "results" / "sampling_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
