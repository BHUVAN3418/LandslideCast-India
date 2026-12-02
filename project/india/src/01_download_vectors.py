"""Download open India vector layers as GeoParquet, with resume, and record their schema."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "vectors"
R2 = "https://pub-0429b8e3b5a946e69ea007df844a6f1c.r2.dev"
API = "https://bharatlas.com/api/dl"
LAYERS = {
    "landslides": (f"{API}/environment/gsi-landslide-inventory/GSI_Landslide_Inventory.parquet", "CC0-1.0", "GSI"),
    "states": (f"{R2}/admin/states/LGD_States.148c41d7.parquet", "CC0-1.0", "LGD 2024"),
    "districts": (f"{R2}/admin/districts/LGD_Districts.f7cd82af.parquet", "CC0-1.0", "LGD 2024"),
    "india": (f"{API}/reference/india_boundary.463f149c.parquet", "CC0-1.0 / CC-BY-4.0", "LGD / Survey of India"),
    "geology": (f"{API}/environment/gsi-geology-2m/NGDR_Geology_2M.parquet", "CC0-1.0", "GSI NGDR 1:2M"),
    "lineaments": (f"{API}/environment/gsi-lineaments-250k/NGDR_Lineament_250k.parquet", "CC0-1.0", "GSI NGDR 1:250k"),
    "active_faults": (f"{API}/environment/gem-active-faults/GEM_Active_Faults.976a04c3.parquet", "CC-BY-SA-4.0", "GEM"),
    "earthquakes": (f"{API}/environment/ngdr-earthquakes/NGDR_Earthquakes.parquet", "CC0-1.0", "GSI NGDR"),
    "seismic_zones": (f"{API}/environment/seismic/Seismic_Zones.ccdea0fb.parquet", "GODL-India", "BIS IS 1893:2016"),
    "rivers": (f"{API}/water/rivers/WRIS_Rivers.parquet", "CC0-1.0", "India-WRIS"),
    "highways": (f"{API}/infra/national-highways/GatiShakti_MORTH_National_Highways.cd48e275.parquet", "CC0-1.0", "MoRTH / Gati Shakti"),
    "rural_roads": (f"{API}/transport/pmgsy-roads/pmgsy_roads.parquet", "GODL-India", "PMGSY"),
    "ndem_hazard": (f"{API}/environment/ndem-landslide-hazard/NDEM_Landslide_Hazard.parquet", "NRSC terms, non-commercial", "NRSC NDEM"),
}
HEADERS = {"User-Agent": "academic-geodata-client/1.0"}


def fetch(name: str) -> dict:
    url, licence, source = LAYERS[name]
    path, part = OUT / f"{name}.parquet", OUT / f"{name}.parquet.part"
    if not path.exists():
        for attempt in range(8):
            try:
                have = part.stat().st_size if part.exists() else 0
                head = {**HEADERS, **({"Range": f"bytes={have}-"} if have else {})}
                with requests.get(url, headers=head, stream=True, timeout=(30, 120)) as r:
                    if r.status_code == 416:
                        break
                    r.raise_for_status()
                    mode = "ab" if have and r.status_code == 206 else "wb"
                    with open(part, mode) as f:
                        for block in r.iter_content(1 << 20):
                            f.write(block)
                break
            except requests.RequestException as err:
                print(name, "retry", attempt + 1, err, flush=True)
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"download failed: {name}")
        part.replace(path)
    meta = pq.ParquetFile(path)
    info = {"name": name, "source": source, "licence": licence, "url": url, "bytes": path.stat().st_size,
            "rows": meta.metadata.num_rows, "columns": meta.schema_arrow.names}
    print(name, info["rows"], f"{info['bytes'] / 1e6:.1f} MB", info["columns"][:14], flush=True)
    return info


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(fetch, LAYERS))
    (OUT / "manifest.json").write_text(json.dumps(rows, indent=2))
    print("verified", len(rows), "layers")


if __name__ == "__main__":
    main()
