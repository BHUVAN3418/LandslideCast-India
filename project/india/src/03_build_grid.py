"""Build the 24 landslide predictors on a 450 m all-India grid in EPSG:7755.

Terrain is computed at 90 m in 225 km chunks with an 18 km buffer, then averaged to 450 m.
Usage:  python 03_build_grid.py            full run
        python 03_build_grid.py --limit 2  smoke test on 2 chunks
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
import shapely
from joblib import Parallel, delayed
from pyproj import Proj, Transformer
from pysheds.grid import Grid
from pysheds.sview import Raster, ViewFinder
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
VEC = RAW / "vectors"
GRID = ROOT / "data" / "grid"
DONE = GRID / "chunks_done"
CRS = "EPSG:7755"
CELL = 450.0
FINE = 90.0
FACTOR = 5
CHUNK = 500
BUFFER = 200
TERRAIN = ["elevation", "slope", "aspect_sin", "aspect_cos", "plan_curvature", "profile_curvature", "tpi",
           "roughness", "relief", "twi", "spi", "lc_tree", "lc_crop", "lc_built", "lc_bare"]
NATIONAL = ["dist_stream", "dist_road", "dist_lineament", "dist_fault", "rainfall", "seismic_zone",
            "eq_density", "geology_age", "lithology"]
FEATURES = TERRAIN + NATIONAL
LITHOLOGY = {0: "Unconsolidated sediment", 1: "Laterite", 2: "Volcanic", 3: "Granitoid", 4: "Gneiss and metamorphic",
             5: "Young Himalayan and Tertiary sediment", 6: "Older sedimentary and other"}
AGE_RANK = [("QUATERNARY", 1), ("PLEISTOCENE", 1), ("PLIOCENE", 2), ("MIOCENE", 3), ("OLIGOCENE", 4), ("EOCENE", 5),
            ("PALAEOCENE", 6), ("TERTIARY", 4), ("CENOZOIC", 3), ("LATE CRETACEOUS", 7), ("CRETACEOUS", 7),
            ("JURASSIC", 8), ("TRIASSIC", 9), ("MESOZOIC", 8), ("PERMIAN", 10), ("CARBONIFEROUS", 11),
            ("DEVONIAN", 12), ("SILURIAN", 13), ("ORDOVICIAN", 13), ("CAMBRIAN", 14), ("PALAEOZOIC", 12),
            ("NEOPROTEROZOIC", 15), ("MESOPROTEROZOIC", 16), ("PALAEOPROTEROZOIC", 17), ("PROTEROZOIC", 16),
            ("ARCHAEAN", 18)]


def lith_class(name: str) -> int:
    n = str(name).upper()
    if re.search(r"FLUVIAL|ALLUV|AEOLIAN", n):
        return 0
    if "LATERITE" in n:
        return 1
    if re.search(r"TRAP|BASALT|VOLCANIC", n):
        return 2
    if re.search(r"GRANIT|INTRUSIVE|GRANODIORITE", n):
        return 3
    if re.search(r"GNEISS|CHARNOCK|MIGMATIT|KHONDALIT|CRYSTALLINE|SCHIST", n):
        return 4
    if re.search(r"SIWALIK|MURREE|SURMA|BARAIL|DISANG|TIPAM|KASAULI|DAGSHAI|SUBATHU", n):
        return 5
    return 6


def age_rank(age: str) -> int:
    text = str(age).upper()
    first = re.split(r"\s+-\s*|-\s+", text)[0]
    for key, rank in AGE_RANK:
        if key in first:
            return rank
    return 0


def spec() -> dict:
    india = gpd.read_parquet(VEC / "india.parquet").to_crs(CRS)
    x0, y0, x1, y1 = india.total_bounds
    x0, y0 = math.floor(x0 / CELL) * CELL, math.floor(y0 / CELL) * CELL
    x1, y1 = math.ceil(x1 / CELL) * CELL, math.ceil(y1 / CELL) * CELL
    return {"x0": x0, "y1": y1, "width": int((x1 - x0) / CELL), "height": int((y1 - y0) / CELL), "cell": CELL, "crs": CRS}


def memmap(name: str, shape, dtype="float32", mode="r+"):
    return np.lib.format.open_memmap(GRID / f"{name}.npy", mode=mode, dtype=dtype, shape=shape if mode == "w+" else None)


def save(name: str, array: np.ndarray) -> None:
    np.save(GRID / f"{name}.npy", array)
    print("saved", name, array.dtype, flush=True)


def lines_mask(geoms, shape, transform) -> np.ndarray:
    return rasterize(((g, 1) for g in geoms if g is not None and not g.is_empty), out_shape=shape, transform=transform,
                     fill=0, dtype="uint8", all_touched=True).astype(bool)


def distance(mask: np.ndarray) -> np.ndarray:
    return (ndi.distance_transform_edt(~mask) * CELL).astype(np.float32)


def rural_roads(shape, transform) -> np.ndarray:
    out = np.zeros(shape, bool)
    tf = Transformer.from_crs(4326, CRS, always_xy=True)
    file = pq.ParquetFile(VEC / "rural_roads.parquet")
    for i, batch in enumerate(file.iter_batches(columns=["geometry"], batch_size=120_000)):
        geoms = shapely.from_wkb(batch.column(0).to_numpy(zero_copy_only=False))
        geoms = shapely.transform(geoms, lambda c: np.column_stack(tf.transform(c[:, 0], c[:, 1])))
        out |= lines_mask(geoms, shape, transform)
        print("rural road batch", i + 1, int(out.sum()), flush=True)
    return out


def national(meta: dict) -> None:
    shape = (meta["height"], meta["width"])
    transform = from_origin(meta["x0"], meta["y1"], CELL, CELL)
    if not (GRID / "mask.npy").exists():
        india = gpd.read_parquet(VEC / "india.parquet").to_crs(CRS)
        save("mask", rasterize(((g, 1) for g in india.geometry), out_shape=shape, transform=transform, dtype="uint8"))
    if not (GRID / "district_id.npy").exists():
        d = gpd.read_parquet(VEC / "districts.parquet", columns=["dtname", "stname", "geometry"]).to_crs(CRS).reset_index(drop=True)
        d["id"] = d.index + 1
        d["state"] = d.stname.str.strip().str.title()
        d[["id", "dtname", "state"]].to_csv(GRID / "districts.csv", index=False)
        save("district_id", rasterize(((g, int(i)) for g, i in zip(d.geometry, d.id)), out_shape=shape,
                                      transform=transform, dtype="int16", fill=0))
    jobs = {
        "dist_stream": lambda: lines_mask(gpd.read_parquet(VEC / "rivers.parquet", columns=["geometry"]).to_crs(CRS).geometry, shape, transform),
        "dist_lineament": lambda: lines_mask(gpd.read_parquet(VEC / "lineaments.parquet", columns=["geometry"]).to_crs(CRS).geometry, shape, transform),
        "dist_fault": lambda: lines_mask(gpd.read_parquet(VEC / "active_faults.parquet", columns=["geometry"]).to_crs(CRS).geometry, shape, transform),
    }
    for name, make in jobs.items():
        if not (GRID / f"{name}.npy").exists():
            save(name, distance(make()))
    if not (GRID / "dist_road.npy").exists():
        roads = rural_roads(shape, transform)
        hw = gpd.read_parquet(VEC / "highways.parquet", columns=["geometry"]).to_crs(CRS)
        roads |= lines_mask(hw.geometry, shape, transform)
        save("dist_road", distance(roads))
    if not (GRID / "rainfall.npy").exists():
        rain = np.full(shape, np.nan, np.float32)
        with rasterio.open(RAW / "rainfall_mean_2001_2020.tif") as src:
            reproject(rasterio.band(src, 1), rain, dst_transform=transform, dst_crs=CRS, dst_nodata=np.nan,
                      resampling=Resampling.bilinear, num_threads=8)
        missing = ~np.isfinite(rain)
        idx = ndi.distance_transform_edt(missing, return_distances=False, return_indices=True)
        save("rainfall", rain[idx[0], idx[1]])
    if not (GRID / "seismic_zone.npy").exists():
        s = gpd.read_parquet(VEC / "seismic_zones.parquet").to_crs(CRS)
        code = {"Seismic Zone-II": 2, "Seismic Zone-III": 3, "Seismic Zone-IV": 4, "Seismic Zone-V": 5}
        s["z"] = s.seismic_zo.str.strip().map(code)
        s = s.dropna(subset=["z"]).sort_values("z")
        z = rasterize(((g, int(v)) for g, v in zip(s.geometry, s.z)), out_shape=shape, transform=transform, dtype="uint8")
        idx = ndi.distance_transform_edt(z == 0, return_distances=False, return_indices=True)
        save("seismic_zone", z[idx[0], idx[1]].astype(np.float32))
    if not (GRID / "eq_density.npy").exists():
        q = pd.read_parquet(VEC / "earthquakes.parquet", columns=["lat", "long_", "mw", "magmb"])
        for c in q.columns:
            q[c] = pd.to_numeric(q[c], errors="coerce")
        mag = q.mw.where(q.mw > 0, q.magmb)
        q = q[(mag >= 4) & q.lat.between(-5, 45) & q.long_.between(55, 110)]
        x, y = Transformer.from_crs(4326, CRS, always_xy=True).transform(q.long_.values, q.lat.values)
        r = ((meta["y1"] - y) / CELL).astype(int)
        c = ((x - meta["x0"]) / CELL).astype(int)
        keep = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
        hist = np.zeros(shape, np.float32)
        np.add.at(hist, (r[keep], c[keep]), 1)
        density = ndi.gaussian_filter(hist, 25_000 / CELL, mode="constant") * 1000 / (CELL * CELL / 1e6)
        save("eq_density", np.log1p(density).astype(np.float32))
    if not (GRID / "lithology.npy").exists():
        g = gpd.read_parquet(VEC / "geology.parquet", columns=["index_", "age", "geometry"]).to_crs(CRS)
        g = g[~g.index_.astype(str).str.contains("unmapped", case=False)]
        g["l"] = g.index_.map(lith_class) + 1
        g["a"] = g.age.map(age_rank)
        lith = rasterize(((p, int(v)) for p, v in zip(g.geometry, g.l)), out_shape=shape, transform=transform, dtype="uint8")
        age = rasterize(((p, int(v)) for p, v in zip(g.geometry, g.a)), out_shape=shape, transform=transform, dtype="uint8")
        idx = ndi.distance_transform_edt(lith == 0, return_distances=False, return_indices=True)
        save("geology_age", age[idx[0], idx[1]].astype(np.float32))
        save("lithology", (lith[idx[0], idx[1]] - 1).astype(np.float32))


def warp(paths, shape, transform, method, dtype, init) -> np.ndarray:
    out = np.full(shape, init, dtype=dtype)
    is_nan = isinstance(init, float) and np.isnan(init)
    for path in paths:
        part = np.full(shape, init, dtype=dtype)
        with rasterio.open(path) as src:
            reproject(rasterio.band(src, 1), part, dst_transform=transform, dst_crs=CRS, dst_nodata=init,
                      resampling=method, num_threads=1)
        has = np.isfinite(part) if is_nan else part != init
        empty = np.isnan(out) if is_nan else out == init
        out[has & empty] = part[has & empty]
    return out


def flow_accumulation(z: np.ndarray, transform) -> np.ndarray:
    if not hasattr(np, "in1d"):
        np.in1d = np.isin
    view = ViewFinder(affine=transform, shape=z.shape, crs=Proj(CRS), nodata=-32768.0)
    grid = Grid(viewfinder=view)
    raster = Raster(z.astype(np.float64), viewfinder=view)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        conditioned = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(raster)))
        acc = grid.accumulation(grid.flowdir(conditioned))
    return np.asarray(acc, dtype=np.float32)


def terrain(dem: np.ndarray, transform) -> dict[str, np.ndarray]:
    z = np.where(np.isfinite(dem), dem, 0.0).astype(np.float32)
    dzdr, dzdc = np.gradient(z, FINE)
    p, q = dzdc, -dzdr
    tan = np.hypot(p, q)
    aspect = np.arctan2(p, q)
    d2r, _ = np.gradient(dzdr, FINE)
    d2rc, d2c = np.gradient(dzdc, FINE)
    r, t, s = d2c, d2r, -d2rc
    g2 = np.maximum(p * p + q * q, 1e-6)
    profile = np.clip(-(r * p * p + 2 * s * p * q + t * q * q) / (g2 * np.power(1 + g2, 1.5)), -.05, .05)
    plan = np.clip(-(t * p * p - 2 * s * p * q + r * q * q) / np.power(g2, 1.5), -.05, .05)
    m5 = ndi.uniform_filter(z, 5, mode="nearest")
    acc = flow_accumulation(z, transform)
    area = (acc + 1.0) * FINE
    tan_b = np.maximum(tan, 1e-3)
    return {"elevation": z, "slope": np.degrees(np.arctan(tan)).astype(np.float32),
            "aspect_sin": np.sin(aspect).astype(np.float32), "aspect_cos": np.cos(aspect).astype(np.float32),
            "plan_curvature": plan.astype(np.float32), "profile_curvature": profile.astype(np.float32),
            "tpi": (z - ndi.uniform_filter(z, 11, mode="nearest")).astype(np.float32),
            "roughness": np.sqrt(np.maximum(ndi.uniform_filter(z * z, 5, mode="nearest") - m5 * m5, 0)).astype(np.float32),
            "relief": (ndi.maximum_filter(z, 25, mode="nearest") - ndi.minimum_filter(z, 25, mode="nearest")).astype(np.float32),
            "twi": np.log(area / tan_b).astype(np.float32), "spi": np.log1p(area * tan_b).astype(np.float32)}


def block(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[0] // FACTOR, a.shape[1] // FACTOR
    return a[:h * FACTOR, :w * FACTOR].reshape(h, FACTOR, w, FACTOR).mean(axis=(1, 3)).astype(np.float32)


def tiles_for(bounds) -> tuple[list[Path], list[Path]]:
    w, s, e, n = transform_bounds(CRS, "EPSG:4326", *bounds, densify_pts=21)
    dems, covers = [], set()
    for a in range(math.floor(s), math.floor(n) + 1):
        for o in range(math.floor(w), math.floor(e) + 1):
            p = RAW / "dem" / f"Copernicus_DSM_COG_30_N{a:02d}_00_E{o:03d}_00_DEM.tif"
            if p.exists():
                dems.append(p)
            c = RAW / "worldcover" / f"wc_N{a // 3 * 3:02d}E{o // 3 * 3:03d}.tif"
            if c.exists():
                covers.add(c)
    return dems, sorted(covers)


def process(meta: dict, row: int, col: int) -> str:
    flag = DONE / f"{row}_{col}.done"
    if flag.exists():
        return "cached"
    h, w = min(CHUNK, meta["height"] - row), min(CHUNK, meta["width"] - col)
    x = meta["x0"] + col * CELL
    y = meta["y1"] - row * CELL
    fh, fw = h * FACTOR + 2 * BUFFER, w * FACTOR + 2 * BUFFER
    tf = from_origin(x - BUFFER * FINE, y + BUFFER * FINE, FINE, FINE)
    bounds = (x - BUFFER * FINE, y - h * CELL - BUFFER * FINE, x + w * CELL + BUFFER * FINE, y + BUFFER * FINE)
    dems, covers = tiles_for(bounds)
    if not dems or not covers:
        flag.write_text("missing raster")
        return "missing"
    dem = warp(dems, (fh, fw), tf, Resampling.bilinear, np.float32, float("nan"))
    lc = warp(covers, (fh, fw), tf, Resampling.nearest, np.uint8, 0)
    layers = terrain(dem, tf)
    core = (slice(BUFFER, BUFFER + h * FACTOR), slice(BUFFER, BUFFER + w * FACTOR))
    valid = np.isfinite(dem[core])
    out = {k: block(v[core]) for k, v in layers.items()}
    lc = lc[core]
    out["lc_tree"] = block((lc == 10).astype(np.float32))
    out["lc_crop"] = block((lc == 40).astype(np.float32))
    out["lc_built"] = block((lc == 50).astype(np.float32))
    out["lc_bare"] = block(np.isin(lc, [60, 70]).astype(np.float32))
    out["lc_water"] = block(np.isin(lc, [80, 90, 95]).astype(np.float32))
    out["dem_valid"] = block(valid.astype(np.float32))
    for name, array in out.items():
        target = memmap(name, None)
        target[row:row + h, col:col + w] = array
        target.flush()
        del target
    flag.write_text("ok")
    return "built"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    GRID.mkdir(parents=True, exist_ok=True)
    DONE.mkdir(exist_ok=True)
    meta = spec()
    (GRID / "grid_meta.json").write_text(json.dumps({**meta, "features": FEATURES, "lithology": LITHOLOGY}, indent=2))
    shape = (meta["height"], meta["width"])
    print("grid", shape, flush=True)
    national(meta)
    for name in TERRAIN + ["lc_water", "dem_valid"]:
        if not (GRID / f"{name}.npy").exists():
            a = memmap(name, shape, mode="w+")
            a[:] = np.nan if name != "dem_valid" else 0
            a.flush()
            del a
    mask = np.load(GRID / "mask.npy", mmap_mode="r")
    keys = [(r, c) for r in range(0, shape[0], CHUNK) for c in range(0, shape[1], CHUNK)
            if mask[r:r + CHUNK, c:c + CHUNK].any()]
    keys.sort(key=lambda k: -int(mask[k[0]:k[0] + CHUNK, k[1]:k[1] + CHUNK].sum()))
    if args.limit:
        keys = keys[:args.limit]
    print("chunks", len(keys), flush=True)
    start = time.time()
    state = Parallel(n_jobs=args.jobs, verbose=5)(delayed(process)(meta, r, c) for r, c in keys)
    print({s: state.count(s) for s in set(state)}, f"{time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
