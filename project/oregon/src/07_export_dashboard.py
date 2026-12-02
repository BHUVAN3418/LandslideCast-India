"""Export verified results to small CSV files and one map image for the dashboard."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "dashboard" / "data"
LABELS = {"stacked_ensemble": "Stacked ensemble", "fusion": "CNN + tabular fusion", "cnn": "ResNet CNN",
          "lightgbm": "LightGBM", "random_forest": "Random forest", "logistic": "Logistic regression",
          "slope_baseline": "Slope baseline"}
ROC_MODELS = ["stacked_ensemble", "logistic", "slope_baseline"]
GROUPS = {"movement_type": "Movement type", "mapping_confidence": "Mapping confidence",
          "deposit_size": "Deposit size"}


def feature_group(name: str) -> str:
    if name.startswith("lc_"):
        return "Land cover"
    if name in {"twi", "spi", "log_flow_area", "stream_distance"}:
        return "Hydrology"
    if "curvature" in name:
        return "Curvature"
    if name in {"elevation", "slope", "aspect_sin", "aspect_cos"}:
        return "Basic terrain"
    return "Multi-scale relief"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    analysis = json.loads((RESULTS / "analysis.json").read_text())
    metrics = json.loads((RESULTS / "model_metrics.json").read_text())
    risk = json.loads((RESULTS / "risk_map.json").read_text())

    board = pd.read_csv(RESULTS / "leaderboard.csv")
    board.insert(0, "label", board.model.map(LABELS))
    board["selected"] = board.model == analysis["selected_model"]
    board.round(6).to_csv(OUT / "leaderboard.csv", index=False)

    spec = importlib.util.spec_from_file_location("train04", ROOT / "src" / "04_train.py")
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    table = T.load_data()[0]
    pred = np.load(RESULTS / "predictions.npz")
    y = table.label.values[pred["rec_index"]]
    grid = np.linspace(0, 1, 51)
    rows = []
    for model in ROC_MODELS:
        fpr, tpr, _ = roc_curve(y, pred[f"rec_{model}"])
        rows += [{"model": LABELS[model], "fpr": round(float(f), 3),
                  "tpr": round(float(np.interp(f, fpr, tpr)), 4)} for f in grid]
    pd.DataFrame(rows).to_csv(OUT / "roc_recent.csv", index=False)

    abl = [{"config": k, "cv_auc": v["cv_auc"], "recent_auc": v["recent_auc"], "n_features": v["n_features"],
            "kind": "add" if k.startswith("add:") else "drop" if k.startswith("drop:") else "control"}
           for k, v in analysis["ablation"].items()]
    pd.DataFrame(abl).round(6).to_csv(OUT / "ablation.csv", index=False)

    shap = [{"feature": k, "group": feature_group(k), "mean_abs_shap": v}
            for k, v in analysis["shap_mean_abs"].items()]
    pd.DataFrame(shap).sort_values("mean_abs_shap", ascending=False).round(6).to_csv(OUT / "shap.csv", index=False)

    sub = []
    for key, title in GROUPS.items():
        for name, value in analysis["subgroups"][key].items():
            sub.append({"group": title, "name": name, **value})
    pd.DataFrame(sub).round(6).to_csv(OUT / "subgroups.csv", index=False)

    pd.DataFrame(risk["classes"]).round(6).to_csv(OUT / "risk_classes.csv", index=False)
    capture = [{"top_share": int(k.split("_")[1].replace("pct", "")), "captured": v}
               for k, v in analysis["recent_capture_by_top_risk_share"].items()]
    pd.DataFrame(capture).round(6).to_csv(OUT / "capture.csv", index=False)

    best = metrics[analysis["selected_model"]]
    conf = analysis["conformal"]["recent_test"]
    perm = analysis["permutation_test"]
    low, high = analysis["cv_auc_block_bootstrap_ci95"]
    high_share = sum(c["area_share"] for c in risk["classes"][3:])
    high_capture = sum(c["share_of_landslide_cells"] for c in risk["classes"][3:])
    facts = {
        "cv_auc": best["cv_auc_mean"], "cv_sd": best["cv_auc_std"], "pooled_cv_auc": best["cv"]["roc_auc"],
        "pooled_low": low, "pooled_high": high, "cv_pr": best["cv"]["pr_auc"], "cv_mcc": best["cv"]["mcc"],
        "recent_auc": best["recent_test"]["roc_auc"], "recent_low": best["recent_test"]["roc_auc_ci95"][0],
        "recent_high": best["recent_test"]["roc_auc_ci95"][1], "recent_pr": best["recent_test"]["pr_auc"],
        "conformal_coverage": conf["coverage"], "conformal_landslide": conf["coverage_landslide"],
        "conformal_single": conf["single_label_share"], "conformal_uncertain": conf["uncertain_share"],
        "perm_mean": perm["cv_auc_mean"], "perm_min": perm["cv_auc_min"], "perm_max": perm["cv_auc_max"],
        "samples": int(len(table)), "features": len(analysis["shap_mean_abs"]),
        "recent_positive": int(y.sum()), "recent_negative": int((1 - y).sum()),
        "map_cells": risk["scored_cells"], "map_km2": risk["scored_km2"], "map_deposits": risk["mapped_deposits_in_view"],
        "map_pixel_auc": risk["pixel_auc"], "map_high_area": high_share, "map_high_capture": high_capture,
        "random_cv_optimism": analysis["ablation"]["all features (random CV, leaky)"]["cv_auc"] -
                              analysis["ablation"]["all features (spatial CV)"]["cv_auc"],
    }
    pd.DataFrame([facts]).round(6).to_csv(OUT / "facts.csv", index=False)

    Image.open(ROOT / "figures" / "07_risk_map.png").convert("RGB").resize((1400, 1247), Image.LANCZOS) \
        .save(OUT / "risk_map.jpg", quality=86, optimize=True)
    print(json.dumps(facts, indent=1))
    print(pd.DataFrame(sub).head(3).to_string())
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
