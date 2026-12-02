"""Export verified India results to small files for the interactive dashboard.

Run after 05_score_india.py and 08_uncertainty.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GRID = ROOT / "data" / "grid"
VEC = ROOT / "data" / "raw" / "vectors"
OUT = ROOT / "dashboard" / "data"
META = json.loads((GRID / "grid_meta.json").read_text())
SVG_W = 1000.0
SCALE = SVG_W / (META["width"] * META["cell"])
SVG_H = META["height"] * META["cell"] * SCALE
SIMPLIFY_M = 1500.0
DOWN = 4
# Light-theme colours baked into the 2 map images. The page reads the code of each pixel from its alpha value
# (code k is stored with alpha 249 + k) and paints the colour of the current theme.
CLASS_RGB = ["#e4dfd5", "#e3c2a2", "#cf9061", "#aa582b", "#74280e"]  # classes 1 to 5: very low to very high
VOTE_RGB = ["#e6e8e2", "#ecbdb3", "#e0907f", "#c7352b", "#1b222b"]  # 0 to 4 base models put the cell in their own top 15%
CODE_ALPHA = bytes([0, 250, 251, 252, 253, 254])
NICE = {"logistic": "Logistic regression", "random_forest": "Random forest", "lightgbm": "LightGBM",
        "cascade_nn": "Cascade neural network", "stacked_ensemble": "Stacked ensemble", "slope_baseline": "Slope baseline"}
FEATURE_NAMES = {"dist_road": "Distance to road", "rainfall": "Mean annual rainfall", "roughness": "Terrain roughness", "slope": "Slope",
                 "dist_fault": "Distance to active fault", "relief": "Local relief", "seismic_zone": "Seismic zone", "elevation": "Elevation",
                 "eq_density": "Earthquake density", "dist_stream": "Distance to river", "dist_lineament": "Distance to lineament",
                 "lc_tree": "Tree cover", "geology_age": "Geological age", "twi": "Topographic wetness", "tpi": "Topographic position",
                 "spi": "Stream power", "aspect_sin": "Aspect (east-west)", "aspect_cos": "Aspect (north-south)", "lc_built": "Built-up land",
                 "lithology": "Lithology", "lc_bare": "Bare land", "plan_curvature": "Plan curvature",
                 "profile_curvature": "Profile curvature", "lc_crop": "Cropland"}


def clean(name) -> str:
    text = str(name).strip().replace("Dadra,Nagar Haveli,Daman & Diu", "Dadra and Nagar Haveli and Daman and Diu")
    return text.replace(",", " ")


def svg_x(x):
    return (np.asarray(x) - META["x0"]) * SCALE


def svg_y(y):
    return (META["y1"] - np.asarray(y)) * SCALE


def ring(coords: np.ndarray) -> str:
    px = np.round(np.c_[svg_x(coords[:, 0]), svg_y(coords[:, 1])], 1)
    keep = np.r_[True, np.any(px[1:] != px[:-1], axis=1)]
    px = px[keep]
    if len(px) < 4:
        return ""
    return "M" + "L".join(f"{a:g},{b:g}" for a, b in px[:-1]) + "Z"


def path(geom) -> str:
    if geom is None or geom.is_empty:
        return ""
    parts = geom.geoms if hasattr(geom, "geoms") else [geom]
    out = []
    for p in parts:
        if p.geom_type != "Polygon":
            continue
        out.append(ring(np.asarray(p.exterior.coords)[:, :2]))
        out += [ring(np.asarray(h.coords)[:, :2]) for h in p.interiors]
    return "".join(out)


def shapes(ranked: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """District and state outlines in SVG units, and 1 label point inside each district."""
    d = gpd.read_parquet(VEC / "districts.parquet", columns=["dtname", "stname", "geometry"]).to_crs(META["crs"]).reset_index(drop=True)
    d["id"] = d.index + 1
    d = d[d.id.isin(ranked.id)].copy()
    d["geometry"] = shapely.make_valid(d.geometry.values)
    d["geometry"] = [shapely.union_all([p for p in (g.geoms if hasattr(g, "geoms") else [g]) if p.geom_type in ("Polygon", "MultiPolygon")])
                     for g in d.geometry]
    inside = shapely.point_on_surface(np.asarray(d.geometry.values))
    points = pd.DataFrame({"id": d.id.values, "sx": np.round(svg_x(shapely.get_x(inside)), 1), "sy": np.round(svg_y(shapely.get_y(inside)), 1)})
    d["geometry"] = shapely.coverage_simplify(d.geometry.values, SIMPLIFY_M)
    state = ranked.set_index("id").state
    d["state"] = d.id.map(state)
    states = [{"state": s, "d": path(shapely.union_all(g.geometry.values, grid_size=1.0))} for s, g in d.groupby("state")]
    geo = {"width": SVG_W, "height": round(float(SVG_H), 3),
           "districts": [{"id": int(i), "d": path(g)} for i, g in zip(d.id, d.geometry)], "states": states}
    return geo, points


def block_mode(codes: np.ndarray) -> np.ndarray:
    """Most common code (1 to 5) in each DOWN x DOWN block; 0 where less than half of the block is land."""
    h, w = codes.shape[0] // DOWN, codes.shape[1] // DOWN
    blocks = codes[:h * DOWN, :w * DOWN].reshape(h, DOWN, w, DOWN)
    counts = np.stack([(blocks == k).sum(axis=(1, 3)) for k in range(1, 6)])
    land = counts.sum(0)
    return np.where(land * 2 >= DOWN * DOWN, counts.argmax(0) + 1, 0).astype(np.uint8)


def code_image(codes: np.ndarray, colors: list[str], name: str) -> dict:
    img = Image.fromarray(codes, "P")
    palette = [0, 0, 0] + [int(c[i:i + 2], 16) for c in colors for i in (1, 3, 5)]
    img.putpalette(palette + [0] * (768 - len(palette)))
    img.save(OUT / name, optimize=True, transparency=CODE_ALPHA)
    h, w = codes.shape
    return {"image_svg_width": round(w * DOWN * META["cell"] * SCALE, 3), "image_svg_height": round(h * DOWN * META["cell"] * SCALE, 3)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m = json.loads((RESULTS / "metrics.json").read_text())
    ext = json.loads((RESULTS / "validation_external.json").read_text())
    summary = json.loads((RESULTS / "sample_summary.json").read_text())
    agree = json.loads((RESULTS / "uncertainty.json").read_text())
    board = pd.read_csv(RESULTS / "leaderboard.csv")
    t = pd.read_parquet(RESULTS / "samples.parquet", columns=["label"])
    oof = np.load(RESULTS / "oof.npz")
    y = t.label.values == 1
    cuts = ext["class_cuts"]
    oof_class = np.digitize(oof["stacked_ensemble"][y], cuts)
    oof_share = np.bincount(oof_class, minlength=5) / y.sum()

    cls = pd.read_csv(RESULTS / "risk_classes.csv")
    cls = cls.drop(columns=["landslide_share", "frequency_ratio"])
    cls["landslide_share_oof"] = oof_share
    cls["frequency_ratio_oof"] = cls.landslide_share_oof / cls.area_share
    cls.round(6).to_csv(OUT / "in_classes.csv", index=False)

    d = pd.read_csv(RESULTS / "district_ranking.csv")
    d["district"], d["state"] = d.district.map(clean), d.state.map(clean)
    d = d.rename(columns={"mean_score": "score", "high_share": "high", "very_high_share": "very_high", "inventory_records": "records",
                          "landslides_per_100km2": "density", "mean_score_no_road": "score_no_road", "rank_stable": "stable"})
    d["stable"] = d.stable.map({True: "yes", False: "no"})
    unc = pd.read_csv(RESULTS / "district_uncertainty.csv", usecols=["id", "contested_share", "all4_high_share"])
    d = d.merge(unc.rename(columns={"contested_share": "contested", "all4_high_share": "agree_high"}), on="id", how="left")
    geo, points = shapes(d)
    d = d.merge(points, on="id", how="left")
    d[["id", "rank", "district", "state", "rank_in_state", "area_km2", "score", "high", "very_high", "records", "density", "score_no_road",
       "rank_no_road", "rank_shift", "stable", "contested", "agree_high", "sx", "sy"]] \
        .round({"area_km2": 0, "score": 4, "high": 4, "very_high": 4, "density": 2, "score_no_road": 4, "contested": 4, "agree_high": 4}) \
        .to_csv(OUT / "in_districts.csv", index=False)

    s = pd.read_csv(RESULTS / "state_ranking.csv")
    s["state"] = s.state.map(clean)
    s = s.rename(columns={"mean_score": "score", "high_share": "high", "very_high_share": "very_high", "inventory_records": "records",
                          "landslides_per_100km2": "density", "mean_score_no_road": "score_no_road"})
    s[["rank", "state", "area_km2", "score", "high", "very_high", "high_area_km2", "records", "density", "score_no_road", "rank_no_road"]] \
        .round({"area_km2": 0, "score": 4, "high": 4, "very_high": 4, "high_area_km2": 0, "density": 2, "score_no_road": 4}) \
        .to_csv(OUT / "in_states.csv", index=False)

    hot = pd.read_csv(RESULTS / "hotspots.csv")
    hot["district"], hot["state"] = hot.district.map(clean), hot.state.map(clean)
    from pyproj import Transformer
    px, py = Transformer.from_crs(4326, META["crs"], always_xy=True).transform(hot.lon.values, hot.lat.values)
    hot["sx"], hot["sy"] = np.round(svg_x(px), 1), np.round(svg_y(py), 1)
    hot.rename(columns={"score_10km": "score", "gsi_records_within_10km": "records"}).round({"score": 4}).to_csv(OUT / "in_hotspots.csv", index=False)

    b = board.assign(label=board.model.map(NICE))
    b[["label", "cv_auc", "cv_auc_sd", "hilly_auc", "hilly_auc_sd", "pr_auc", "brier", "selected"]].round(4).to_csv(OUT / "in_leaderboard.csv", index=False)

    tests = []
    for name, value in m["leave_region_out"].items():
        tests.append({"test": f"Hold out {name}", "kind": "Region", "landslide_cells": value["test_landslide_cells"],
                      "auc": value["stacked_ensemble"]["auc"], "hilly_auc": value["stacked_ensemble"].get("hilly_auc"),
                      "cascade_auc": value["cascade_nn"]["auc"]})
    r = m["recent_events"]
    tests.append({"test": "Events from 2018 onward", "kind": "Time", "landslide_cells": r["positive_cells"], "auc": r["stacked_ensemble"]["auc"],
                  "hilly_auc": r["stacked_ensemble"]["hilly_auc"], "cascade_auc": r["cascade_nn"]["auc"]})
    pd.DataFrame(tests).round(4).to_csv(OUT / "in_tests.csv", index=False)

    abl = [{"config": k.replace(",", ""), "cv_auc": v["cv_auc"], "hilly_auc": v["hilly_auc"], "n_features": v["n_features"]} for k, v in m["ablation"].items()]
    pd.DataFrame(abl).round(4).to_csv(OUT / "in_ablation.csv", index=False)
    pd.DataFrame([{"feature": FEATURE_NAMES[k], "code": k, "mean_abs_shap": v} for k, v in m["shap_mean_abs"].items()]) \
        .round(4).to_csv(OUT / "in_shap.csv", index=False)

    by_votes = {row["votes"]: row for row in agree["oof"]["by_votes"]}
    pd.DataFrame([{"votes": k, "land_share": agree["votes_share_of_land"][str(k)], "top15_share": agree["votes_share_of_ensemble_top15"][str(k)],
                   "oof_samples": by_votes[k]["samples"], "oof_landslide_share": by_votes[k]["landslide_share"]} for k in range(5)]) \
        .round(6).to_csv(OUT / "in_agreement.csv", index=False)

    ndem = ext["ndem"]
    best = board[board.selected].iloc[0]
    arch = m["cascade_architecture"]
    rho = list(agree["model_rank_spearman"].values())
    facts = {"scored_km2": ext["scored_km2"], "scored_cells": ext["scored_cells"], "records": summary["inventory_records_on_land"],
             "landslide_cells": summary["unique_landslide_cells"], "negative_cells": summary["negative_cells"], "variables": len(META["features"]),
             "districts": ext["districts_ranked"], "states": len(s), "cv_auc": best.cv_auc, "cv_sd": best.cv_auc_sd, "hilly_auc": best.hilly_auc,
             "hilly_sd": best.hilly_auc_sd, "pr_auc": best.pr_auc, "cascade_cv_auc": float(board[board.model == "cascade_nn"].cv_auc.iloc[0]),
             "cascade_hilly_auc": float(board[board.model == "cascade_nn"].hilly_auc.iloc[0]), "slope_hilly_auc": float(board[board.model == "slope_baseline"].hilly_auc.iloc[0]),
             "recent_auc": r["stacked_ensemble"]["auc"], "recent_cells": r["positive_cells"], "perm_mean": m["permutation_test"]["cv_auc_mean"],
             "perm_runs": m["permutation_test"]["runs"], "conformal": m["conformal"]["coverage"],
             "conformal_landslide": m["conformal"]["coverage_landslide"], "no_road_hilly_auc": m["ablation"]["without road distance"]["hilly_auc"],
             "with_road_hilly_auc": m["ablation"]["all 24 variables"]["hilly_auc"], "leaky_hilly_auc": m["ablation"]["all 24, random CV (leaky)"]["hilly_auc"],
             "nasa_cells": ext["nasa_glc"]["cells_away_from_gsi"], "nasa_land_auc": ext["nasa_glc"]["all_24_all_land_auc"],
             "nasa_hilly_auc": ext["nasa_glc"]["all_24_hilly_land_auc"], "nasa_no_road_hilly_auc": ext["nasa_glc"]["no_road_hilly_land_auc"],
             "nasa_records": ext["nasa_glc"]["india_records"], "nasa_good_records": ext["nasa_glc"]["good_location_records"],
             "ndem_hp": ndem["hp"]["spearman_all_24"], "ndem_uk": ndem["uk"]["spearman_all_24"], "ndem_ner": ndem["ner"]["spearman_all_24"],
             "top5_capture": float(oof_share[4]), "top15_capture": float(oof_share[3:].sum()), "rank_spearman": ext["district_rank_spearman_road_vs_no_road"],
             "top25_overlap": ext["top_k_overlap_road_vs_no_road"]["25"], "top50_overlap": ext["top_k_overlap_road_vs_no_road"]["50"],
             "stable_districts": ext["districts_stable"], "top_state": s.iloc[0].state, "top_district": d.iloc[0].district,
             "top_district_state": d.iloc[0].state, "cascade_parameters": arch["parameters"], "cascade_inputs": arch["inputs"],
             "cascade_h1": arch["hidden"][0], "cascade_h2": arch["hidden"][1], "cascade_seeds": arch["seeds"],
             **{f"stack_{k}": float(v) for k, v in m["stack_coefficients"].items()},
             "agree_contested_land": agree["contested_share_land"], "agree_contested_top15": agree["contested_share_of_ensemble_top15"],
             "agree_all4_top15": agree["votes_share_of_ensemble_top15"]["4"], "agree_contested_km2": agree["contested_km2"],
             "agree_auc_agreed": agree["oof"]["ensemble_auc_agreed"], "agree_auc_contested": agree["oof"]["ensemble_auc_contested"],
             "agree_landslides_all4": agree["oof"]["landslides_with_4_votes"], "agree_landslides_contested": agree["oof"]["landslides_contested"],
             "agree_rho_min": min(rho), "agree_rho_max": max(rho)}
    pd.DataFrame([facts]).round(6).to_csv(OUT / "in_facts.csv", index=False)

    geo.update(code_image(block_mode(np.load(RESULTS / "class_map.npy")), CLASS_RGB, "india_risk.png"))
    votes = np.load(RESULTS / "model_votes_map.npy")
    code_image(block_mode(np.where(votes == 255, 0, votes.astype(np.int16) + 1).astype(np.uint8)), VOTE_RGB, "india_votes.png")
    (OUT / "india_shapes.json").write_text(json.dumps(geo, separators=(",", ":")))
    empty = [x["id"] for x in geo["districts"] if not x["d"]]
    print(json.dumps(facts, indent=1))
    print("empty paths", empty, "districts", len(geo["districts"]), "states", len(geo["states"]))
    for p in sorted(OUT.iterdir()):
        print(p.name, p.stat().st_size)


if __name__ == "__main__":
    main()
