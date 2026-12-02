"""Build 30 m terrain and land-cover features plus CNN patches for every sample.

The study area is processed in 50 km chunks with a 5 km buffer, in EPSG:5070.
Finished chunks are cached, so an interrupted run can resume.

Usage:
    python src/03_features.py            full run (needs a finished download)
    python src/03_features.py --limit 2  smoke test on chunks with local rasters
"""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from joblib import Parallel, delayed
from pyproj import Proj
from pysheds.grid import Grid
from pysheds.sview import Raster, ViewFinder
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds
from scipy import ndimage as ndi

if not hasattr(np, "in1d"):  # pysheds 0.5 still calls this function, removed in NumPy 2.4
    np.in1d = np.isin

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
CACHE = OUT / "chunks"
CRS = "EPSG:5070"
CELL = 30.0
CHUNK_M = 50_000.0
BUFFER_M = 5_000.0
PATCH = 33
STREAM_AREA_M2 = 1_000_000.0
NODATA = -32768.0
LC_NAMES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 80: "water"}
PATCH_CHANNELS = ["relative_elevation", "slope", "tpi_150m", "curvature", "twi"]


def dem_path(lat: int, lon: int) -> Path:
    return RAW / "dem" / f"dem_{lat}_{lon}.tif"


def wc_path(lat: int, lon: int) -> Path:
    la, lo = math.floor(lat / 3) * 3, math.floor(lon / 3) * 3
    return RAW / "worldcover" / f"ESA_WorldCover_10m_2021_v200_N{la:02d}W{-lo:03d}_Map.tif"


def chunk_tiles(bounds) -> list[tuple[int, int]]:
    w, s, e, n = transform_bounds(CRS, "EPSG:4326", *bounds, densify_pts=21)
    return [(a, o) for a in range(math.floor(s), math.floor(n) + 1)
            for o in range(math.floor(w), math.floor(e) + 1)]


def warp(paths: list[Path], shape, transform, method, dtype, init) -> np.ndarray:
    out = np.full(shape, init, dtype=dtype)
    for path in paths:
        part = np.full(shape, init, dtype=dtype)
        with rasterio.open(path) as src:
            reproject(rasterio.band(src, 1), part, dst_transform=transform, dst_crs=CRS,
                      dst_nodata=init, resampling=method, num_threads=1)
        fill = (np.isnan(out) if np.isnan(init) else out == init) & \
               (~np.isnan(part) if np.isnan(init) else part != init)
        out[fill] = part[fill]
    return out


def flow_accumulation(dem: np.ndarray, transform) -> np.ndarray:
    if not hasattr(np, "in1d"):  # Required again here because joblib workers are new processes.
        np.in1d = np.isin
    filled = np.where(np.isfinite(dem), dem, 0.0).astype(np.float64)
    view = ViewFinder(affine=transform, shape=dem.shape, crs=Proj(CRS), nodata=NODATA)
    grid = Grid(viewfinder=view)
    raster = Raster(filled, viewfinder=view)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        conditioned = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(raster)))
        direction = grid.flowdir(conditioned)
        acc = grid.accumulation(direction)
    return np.asarray(acc, dtype=np.float32)


def terrain_layers(dem: np.ndarray, transform) -> dict[str, np.ndarray]:
    z = np.where(np.isfinite(dem), dem, 0.0).astype(np.float32)
    dzdr, dzdc = np.gradient(z, CELL)
    p, q = dzdc, -dzdr
    slope_tan = np.hypot(p, q)
    slope = np.degrees(np.arctan(slope_tan))
    aspect = np.arctan2(p, q)

    d2r, _ = np.gradient(dzdr, CELL)
    d2rc, d2c = np.gradient(dzdc, CELL)
    r, t, s = d2c, d2r, -d2rc
    g2 = np.maximum(p * p + q * q, 1e-6)
    profile = -(r * p * p + 2 * s * p * q + t * q * q) / (g2 * np.power(1 + g2, 1.5))
    plan = -(t * p * p - 2 * s * p * q + r * q * q) / (np.power(g2, 1.5))
    plan = np.clip(plan, -0.2, 0.2)
    profile = np.clip(profile, -0.2, 0.2)
    curvature = np.clip(r + t, -0.2, 0.2)

    mean5 = ndi.uniform_filter(z, 5, mode="nearest")
    mean15 = ndi.uniform_filter(z, 15, mode="nearest")
    mean51 = ndi.uniform_filter(z, 51, mode="nearest")
    var5 = np.maximum(ndi.uniform_filter(z * z, 5, mode="nearest") - mean5 * mean5, 0)
    relief15 = ndi.maximum_filter(z, 15, mode="nearest") - ndi.minimum_filter(z, 15, mode="nearest")
    relief51 = ndi.maximum_filter(z, 51, mode="nearest") - ndi.minimum_filter(z, 51, mode="nearest")

    acc = flow_accumulation(dem, transform)
    area = (acc + 1.0) * CELL
    tan_b = np.maximum(slope_tan, 1e-3)
    streams = (acc + 1.0) * CELL * CELL >= STREAM_AREA_M2
    stream_distance = ndi.distance_transform_edt(~streams).astype(np.float32) * CELL \
        if streams.any() else np.full(z.shape, np.nan, dtype=np.float32)

    return {
        "elevation": z,
        "slope": slope.astype(np.float32),
        "aspect_sin": np.sin(aspect).astype(np.float32),
        "aspect_cos": np.cos(aspect).astype(np.float32),
        "plan_curvature": plan.astype(np.float32),
        "profile_curvature": profile.astype(np.float32),
        "curvature": curvature.astype(np.float32),
        "tpi_150m": (z - mean5).astype(np.float32),
        "tpi_450m": (z - mean15).astype(np.float32),
        "tpi_1530m": (z - mean51).astype(np.float32),
        "roughness_150m": np.sqrt(var5).astype(np.float32),
        "relief_450m": relief15.astype(np.float32),
        "relief_1530m": relief51.astype(np.float32),
        "slope_mean_450m": ndi.uniform_filter(slope, 15, mode="nearest").astype(np.float32),
        "twi": np.log(area / tan_b).astype(np.float32),
        "spi": np.log1p(area * tan_b).astype(np.float32),
        "log_flow_area": np.log1p(acc).astype(np.float32),
        "stream_distance": stream_distance,
    }


def process_chunk(key: str, group: pd.DataFrame) -> str:
    out = CACHE / f"{key}.npz"
    if out.exists():
        return "cached"
    cx, cy = map(int, key.split("_"))
    x0, y0 = cx * CHUNK_M - BUFFER_M, cy * CHUNK_M - BUFFER_M
    x1, y1 = (cx + 1) * CHUNK_M + BUFFER_M, (cy + 1) * CHUNK_M + BUFFER_M
    width, height = int((x1 - x0) / CELL), int((y1 - y0) / CELL)
    transform = from_origin(x0, y1, CELL, CELL)
    tiles = chunk_tiles((x0, y0, x1, y1))
    dems = [dem_path(a, o) for a, o in tiles if dem_path(a, o).exists()]
    if not dems:
        raise FileNotFoundError(f"no DEM for chunk {key}")
    covers = sorted({wc_path(a, o) for a, o in tiles if wc_path(a, o).exists()})
    if not covers:
        raise FileNotFoundError(f"no WorldCover raster for chunk {key}")

    dem = warp(dems, (height, width), transform, Resampling.bilinear, np.float32, np.nan)
    lc = warp(covers, (height, width), transform, Resampling.mode, np.uint8, 0)
    layers = terrain_layers(dem, transform)
    for code, name in LC_NAMES.items():
        layers[f"lc_{name}_450m"] = ndi.uniform_filter((lc == code).astype(np.float32), 15,
                                                       mode="nearest")

    rows = ((y1 - group.y.values) / CELL).astype(int)
    cols = ((group.x.values - x0) / CELL).astype(int)
    table = {name: layer[rows, cols] for name, layer in layers.items()}
    table["sample_id"] = group.sample_id.values
    table["landcover"] = lc[rows, cols]
    table["dem_valid"] = np.isfinite(dem[rows, cols])

    half = PATCH // 2
    patches = np.zeros((len(group), len(PATCH_CHANNELS), PATCH, PATCH), dtype=np.float16)
    for i, (r, c) in enumerate(zip(rows, cols)):
        rs, cs = slice(r - half, r + half + 1), slice(c - half, c + half + 1)
        zp = layers["elevation"][rs, cs]
        patches[i, 0] = (zp - zp.mean()) / 100.0
        patches[i, 1] = layers["slope"][rs, cs] / 45.0
        patches[i, 2] = layers["tpi_150m"][rs, cs] / 20.0
        patches[i, 3] = layers["curvature"][rs, cs] / 0.05
        patches[i, 4] = (layers["twi"][rs, cs] - 8.0) / 4.0
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, patches=patches, **table)
    tmp.replace(out)
    return "built"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)

    samples = pd.read_parquet(OUT / "samples.parquet", columns=["sample_id", "x", "y"])
    keys = (np.floor(samples.x / CHUNK_M).astype(int).astype(str) + "_" +
            np.floor(samples.y / CHUNK_M).astype(int).astype(str))
    groups = {k: g for k, g in samples.groupby(keys)}

    if args.limit:
        def ready(key: str) -> bool:
            cx, cy = map(int, key.split("_"))
            b = (cx * CHUNK_M - BUFFER_M, cy * CHUNK_M - BUFFER_M,
                 (cx + 1) * CHUNK_M + BUFFER_M, (cy + 1) * CHUNK_M + BUFFER_M)
            return all(dem_path(a, o).exists() for a, o in chunk_tiles(b))
        chosen = [k for k in groups if ready(k)][:args.limit]
        print("smoke-test chunks:", chosen)
    else:
        if not (RAW / "download_manifest.json").exists():
            raise SystemExit("Download is not finished: download_manifest.json is missing.")
        chosen = list(groups)

    start = time.time()
    states = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(process_chunk)(k, groups[k]) for k in chosen)
    print({s: states.count(s) for s in set(states)}, f"{time.time() - start:.0f} s")
    if args.limit:
        return

    frames, patches = [], []
    for key in chosen:
        with np.load(CACHE / f"{key}.npz") as z:
            frames.append(pd.DataFrame({n: z[n] for n in z.files if n != "patches"}))
            patches.append(z["patches"])
    features = pd.concat(frames, ignore_index=True)
    stack = np.concatenate(patches)
    order = np.argsort(features.sample_id.values)
    features = features.iloc[order].reset_index(drop=True)
    if len(features) != len(samples) or features.sample_id.duplicated().any():
        raise RuntimeError("feature table does not match the sample table")
    features.to_parquet(OUT / "features.parquet", index=False)
    np.save(OUT / "patches.npy", stack[order])
    (ROOT / "results" / "feature_log.json").write_text(json.dumps({
        "rows": len(features), "chunks": len(chosen), "patch_shape": list(stack.shape),
        "patch_channels": PATCH_CHANNELS, "feature_columns": list(features.columns),
        "missing_dem_rows": int((~features.dem_valid).sum()),
    }, indent=2))
    print("saved", features.shape, stack.shape)


if __name__ == "__main__":
    main()
