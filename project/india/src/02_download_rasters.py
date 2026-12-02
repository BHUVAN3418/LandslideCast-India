"""Fetch Copernicus GLO-90 DEM, ESA WorldCover 2021 (160 m overview) and CHIRPS v3 rainfall for India."""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DEM = RAW / "dem"
WC = RAW / "worldcover"
HEADERS = {"User-Agent": "academic-geodata-client/1.0"}
DEM_URL = "https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif"
WC_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N{la:02d}E{lo:03d}_Map.tif"
CHIRPS = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/annual/global/tifs/chirps-v3.0.{y}.tif"
YEARS = range(2001, 2021)
BOUNDS = (67.0, 6.0, 98.5, 38.0)
GDAL = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "6", "GDAL_HTTP_RETRY_DELAY": "3",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif"}


def dem_tile(key: tuple[int, int]) -> str:
    la, lo = key
    name = f"Copernicus_DSM_COG_30_N{la:02d}_00_E{lo:03d}_00_DEM"
    path = DEM / f"{name}.tif"
    if path.exists():
        return "cached"
    tmp = path.with_suffix(".part")
    for attempt in range(8):
        try:
            with requests.get(DEM_URL.format(n=name), headers=HEADERS, stream=True, timeout=(20, 90)) as r:
                if r.status_code in (403, 404):
                    return "ocean"
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            with rasterio.open(tmp) as src:
                src.read(1, out_shape=(10, 10))
            tmp.replace(path)
            return "ok"
        except (requests.RequestException, rasterio.RasterioIOError) as err:
            print("dem retry", name, attempt + 1, type(err).__name__, flush=True)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"DEM failed: {name}")


def wc_tile(key: tuple[int, int]) -> str:
    la, lo = key
    path = WC / f"wc_N{la:02d}E{lo:03d}.tif"
    if path.exists():
        return "cached"
    url = WC_URL.format(la=la, lo=lo)
    if requests.head(url, headers=HEADERS, timeout=30).status_code != 200:
        return "ocean"
    for attempt in range(6):
        try:
            with rasterio.Env(**GDAL), rasterio.open(f"/vsicurl/{url}") as src:
                h, w = src.height // 16, src.width // 16
                data = src.read(1, out_shape=(h, w), resampling=Resampling.nearest)
                prof = {"driver": "GTiff", "height": h, "width": w, "count": 1, "dtype": "uint8", "crs": src.crs,
                        "transform": src.transform * src.transform.scale(src.width / w, src.height / h),
                        "compress": "deflate", "nodata": 0}
            tmp = path.with_suffix(".part.tif")
            with rasterio.open(tmp, "w", **prof) as out:
                out.write(data, 1)
            tmp.replace(path)
            return "ok"
        except rasterio.RasterioIOError as err:
            print("wc retry", la, lo, attempt + 1, str(err)[:80], flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"WorldCover failed: {la} {lo}")


def rainfall() -> dict:
    out = RAW / "rainfall_mean_2001_2020.tif"
    if out.exists():
        return {"years": len(YEARS), "state": "cached"}
    total, count, prof = None, None, None
    for year in YEARS:
        for attempt in range(6):
            try:
                with rasterio.Env(**GDAL), rasterio.open(f"/vsicurl/{CHIRPS.format(y=year)}") as src:
                    win = from_bounds(*BOUNDS, src.transform).round_offsets().round_lengths()
                    a = src.read(1, window=win).astype(np.float64)
                    bad = (a < 0) | (a > 30000) | ~np.isfinite(a)
                    if total is None:
                        total, count = np.zeros(a.shape), np.zeros(a.shape, np.uint16)
                        prof = {"driver": "GTiff", "height": a.shape[0], "width": a.shape[1], "count": 1,
                                "dtype": "float32", "crs": src.crs, "transform": src.window_transform(win),
                                "nodata": -9999.0, "compress": "deflate"}
                    total[~bad] += a[~bad]
                    count[~bad] += 1
                break
            except rasterio.RasterioIOError as err:
                print("rain retry", year, attempt + 1, str(err)[:80], flush=True)
                time.sleep(4 * (attempt + 1))
        else:
            raise RuntimeError(f"CHIRPS failed: {year}")
        print("rain", year, flush=True)
    if count.max() != len(YEARS):
        raise RuntimeError("no cell has all rainfall years")
    mean = np.where(count >= 15, total / np.maximum(count, 1), -9999.0).astype(np.float32)
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(mean, 1)
    return {"years": len(YEARS), "state": "built", "valid_cells": int((mean > -9999).sum())}


def main() -> None:
    DEM.mkdir(parents=True, exist_ok=True)
    WC.mkdir(parents=True, exist_ok=True)
    india = gpd.read_parquet(RAW / "vectors" / "india.parquet").to_crs(4326).geometry.iloc[0].buffer(0.15)
    dem_keys = [(a, o) for a in range(math.floor(india.bounds[1]), math.ceil(india.bounds[3]))
                for o in range(math.floor(india.bounds[0]), math.ceil(india.bounds[2]))
                if india.intersects(box(o, a, o + 1, a + 1))]
    wc_keys = sorted({(a // 3 * 3, o // 3 * 3) for a, o in dem_keys})
    print("DEM tiles", len(dem_keys), "WorldCover tiles", len(wc_keys), flush=True)
    with ThreadPoolExecutor(10) as pool:
        dem_state = list(pool.map(dem_tile, dem_keys))
    print("DEM", {s: dem_state.count(s) for s in set(dem_state)}, flush=True)
    with ThreadPoolExecutor(6) as pool:
        wc_state = list(pool.map(wc_tile, wc_keys))
    print("WorldCover", {s: wc_state.count(s) for s in set(wc_state)}, flush=True)
    rain = rainfall()
    (RAW / "raster_manifest.json").write_text(json.dumps({
        "dem": {"source": "Copernicus GLO-90", "requested": len(dem_keys), "files": len(list(DEM.glob("*.tif"))),
                "not_found_ocean": dem_state.count("ocean")},
        "worldcover": {"source": "ESA WorldCover 2021 v200, 160 m overview", "requested": len(wc_keys),
                       "files": len(list(WC.glob("wc_*.tif"))), "not_found_ocean": wc_state.count("ocean")},
        "rainfall": {"source": "CHIRPS v3.0 annual mean 2001-2020", **rain}}, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main()
