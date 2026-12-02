"""Download SLIDO 4.5 inventory layers, Copernicus GLO-30 DEM and ESA WorldCover.

Sources were discovered through the datasets.ai connector (data.gov record
"Statewide Landslide Information Database for Oregon (SLIDO)").
The script is resumable: finished files are skipped.
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SERVICE = ("https://services8.arcgis.com/8PAo5HGmvRMlF2eU/arcgis/rest/services/"
           "SLIDO_Release_4p5_wMetadata_gdb/FeatureServer")
PAGE = 1000
HEADERS = {"User-Agent": "landslide-research-client/1.0"}

LAYERS = {
    "lidar_index": (5, "LIDAR='Yes'", "OBJECTID,REF_ID_COD,SCALE,DATE"),
    "historic_points": (1, "1=1", "OBJECTID,UNIQUE_ID,MOVE_CLASS,YEAR,MONTH,LOC_METHOD,DEEP_SHAL,REF_ID_COD"),
    "deposits": (4, "1=1", "OBJECTID,UNIQUE_ID,MOVE_CLASS,CONFIDENCE,DEEP_SHAL,YEAR,REF_ID_COD"),
    "scarp_flanks": (2, "1=1", "OBJECTID,UNIQUE_ID,REF_ID_COD"),
}


def get_json(url: str, params: dict, tries: int = 6) -> dict:
    for attempt in range(tries):
        try:
            r = requests.post(url, data=params, headers=HEADERS, timeout=120)
            r.raise_for_status()
            payload = r.json()
            if "error" in payload:
                raise RuntimeError(payload["error"])
            return payload
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def fetch_layer(name: str, layer: int, where: str, fields: str) -> None:
    out = RAW / f"{name}.parquet"
    if out.exists():
        print(f"skip {name}")
        return
    url = f"{SERVICE}/{layer}/query"
    ids = get_json(url, {"where": where, "returnIdsOnly": "true", "f": "json"})["objectIds"]
    ids = sorted(ids)
    chunks = [ids[i:i + PAGE] for i in range(0, len(ids), PAGE)]

    def one(chunk: list[int]) -> list[dict]:
        data = get_json(url, {
            "objectIds": ",".join(map(str, chunk)), "outFields": fields,
            "returnGeometry": "true", "outSR": 4326, "geometryPrecision": 6, "f": "geojson",
        })
        return data["features"]

    features: list[dict] = []
    with ThreadPoolExecutor(4) as pool:
        for part in tqdm(pool.map(one, chunks), total=len(chunks), desc=name):
            features.extend(part)
    if len(features) != len(ids):
        raise RuntimeError(f"{name}: expected {len(ids)} features, received {len(features)}")
    gdf = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
    gdf.to_parquet(out)
    print(f"{name}: {len(gdf)} rows")


def download(url: str, out: Path) -> str:
    if out.exists() and out.stat().st_size > 0:
        return "skip"
    tmp = out.with_suffix(out.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(12):
        start = tmp.stat().st_size if tmp.exists() else 0
        headers = dict(HEADERS)
        if start:
            headers["Range"] = f"bytes={start}-"
        try:
            with requests.get(url, stream=True, headers=headers, timeout=(30, 90)) as r:
                if r.status_code == 404:
                    return "missing"
                if r.status_code == 416:
                    tmp.replace(out)
                    return "ok"
                r.raise_for_status()
                if r.status_code == 206:
                    expected = start + int(r.headers["Content-Length"])
                    mode = "ab"
                else:
                    expected = int(r.headers.get("Content-Length", 0))
                    mode = "wb"
                with open(tmp, mode) as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            if expected and tmp.stat().st_size != expected:
                raise IOError(f"incomplete file: {tmp.stat().st_size} of {expected} bytes")
            tmp.replace(out)
            return "ok"
        except (requests.RequestException, IOError) as exc:
            last_error = exc
            time.sleep(min(2 ** attempt, 60))
    raise RuntimeError(f"failed after retries: {url}") from last_error


def needed_tiles() -> list[tuple[int, int]]:
    lidar = gpd.read_parquet(RAW / "lidar_index.parquet")
    tiles: set[tuple[int, int]] = set()
    for geom in lidar.geometry:
        x0, y0, x1, y1 = geom.bounds
        for lon in range(math.floor(x0), math.floor(x1) + 1):
            for lat in range(math.floor(y0), math.floor(y1) + 1):
                tiles.add((lat, lon))
    return sorted(tiles)


def dem_url(lat: int, lon: int) -> str:
    ns = f"N{lat:02d}" if lat >= 0 else f"S{-lat:02d}"
    ew = f"W{-lon:03d}" if lon < 0 else f"E{lon:03d}"
    stem = f"Copernicus_DSM_COG_10_{ns}_00_{ew}_00_DEM"
    return f"https://copernicus-dem-30m.s3.amazonaws.com/{stem}/{stem}.tif"


def worldcover_url(lat: int, lon: int) -> tuple[str, str]:
    la = math.floor(lat / 3) * 3
    lo = math.floor(lon / 3) * 3
    tile = f"N{la:02d}W{-lo:03d}"
    name = f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
    return f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/{name}", name


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (layer, where, fields) in LAYERS.items():
        fetch_layer(name, layer, where, fields)

    tiles = needed_tiles()
    (RAW / "dem").mkdir(exist_ok=True)
    (RAW / "worldcover").mkdir(exist_ok=True)

    jobs = [(dem_url(a, o), RAW / "dem" / f"dem_{a}_{o}.tif") for a, o in tiles]
    wc = {worldcover_url(a, o) for a, o in tiles}
    jobs += [(u, RAW / "worldcover" / n) for u, n in sorted(wc)]

    status: dict[str, str] = {}
    with ThreadPoolExecutor(4) as pool:
        results = pool.map(lambda j: download(*j), jobs)
        for (url, path), state in tqdm(zip(jobs, results), total=len(jobs), desc="rasters"):
            status[path.name] = state
    (RAW / "download_manifest.json").write_text(json.dumps({
        "slido_service": SERVICE, "tiles": tiles, "files": status,
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, indent=2))
    print({s: list(status.values()).count(s) for s in set(status.values())})


if __name__ == "__main__":
    main()
