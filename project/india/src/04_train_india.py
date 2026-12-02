"""Train and validate India landslide susceptibility models on the 24 required variables.

Includes the cascade-forward neural network with Levenberg-Marquardt training that the brief asks for.
Usage:  python 04_train_india.py          full run
        python 04_train_india.py --smoke  fast check with small settings
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import geopandas as gpd
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from pyproj import Transformer
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import QuantileTransformer

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT / "data" / "grid"
VEC = ROOT / "data" / "raw" / "vectors"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
META = json.loads((GRID / "grid_meta.json").read_text())
FEATURES: list[str] = META["features"]
LITH = FEATURES.index("lithology")
SLOPE = FEATURES.index("slope")
HILLY_RELIEF = 300.0
EXCLUDE_CELLS = 3
BUFFER_KM = 10.0
BLOCK_M = 100_000.0
SEED = 42
HIDDEN = (12, 6)
BASES = ["logistic", "random_forest", "lightgbm", "cascade_nn"]
LABELS = {"slope_baseline": "Slope baseline", "logistic": "Logistic regression", "random_forest": "Random forest",
          "lightgbm": "LightGBM", "cascade_nn": "Cascade neural network", "stacked_ensemble": "Stacked ensemble"}
REGIONS = {"Western Himalaya": ["Jammu & Kashmir", "Ladakh", "Himachal Pradesh", "Uttarakhand"],
           "Eastern Himalaya and Northeast": ["Arunachal Pradesh", "Assam", "Manipur", "Meghalaya", "Mizoram", "Nagaland",
                                              "Sikkim", "Tripura", "West Bengal"],
           "Western Ghats and South": ["Kerala", "Karnataka", "Goa", "Maharashtra", "Tamil Nadu"]}
GROUPS = {"road distance": ["dist_road"], "rainfall": ["rainfall"],
          "seismic": ["seismic_zone", "eq_density", "dist_fault"], "geology": ["geology_age", "lithology", "dist_lineament"],
          "land cover": ["lc_tree", "lc_crop", "lc_built", "lc_bare"],
          "hydrology": ["dist_stream", "twi", "spi"],
          "terrain": ["elevation", "slope", "aspect_sin", "aspect_cos", "plan_curvature", "profile_curvature", "tpi",
                      "roughness", "relief"]}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def make_table() -> pd.DataFrame:
    path = RESULTS / "samples.parquet"
    if path.exists():
        return pd.read_parquet(path)
    rng = np.random.default_rng(SEED)
    mask = np.load(GRID / "mask.npy") > 0
    shape = mask.shape
    L = gpd.read_parquet(VEC / "landslides.parquet", columns=["LONGITUDE", "LATITUDE", "INITIATION", "geometry"])
    lon, lat = pd.to_numeric(L.LONGITUDE, errors="coerce").values, pd.to_numeric(L.LATITUDE, errors="coerce").values
    ok = np.isfinite(lon) & np.isfinite(lat)
    x, y = Transformer.from_crs(4326, META["crs"], always_xy=True).transform(lon[ok], lat[ok])
    r, c = ((META["y1"] - y) / META["cell"]).astype(int), ((x - META["x0"]) / META["cell"]).astype(int)
    keep = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    pts = pd.DataFrame({"r": r[keep], "c": c[keep], "year": L.INITIATION.values[ok][keep]})
    pts = pts[mask[pts.r.values, pts.c.values]]
    records = len(pts)
    pos = pts.groupby(["r", "c"], as_index=False).agg(year=("year", "min"), records=("year", "size"))
    pos_raster = np.zeros(shape, bool)
    pos_raster[pos.r.values, pos.c.values] = True
    near = ndi.binary_dilation(pos_raster, ndi.generate_binary_structure(2, 2), iterations=EXCLUDE_CELLS)
    relief = np.load(GRID / "relief.npy", mmap_mode="r")
    water = np.load(GRID / "lc_water.npy", mmap_mode="r")
    free = mask & ~near & (np.asarray(water) < 0.8)
    hilly = free & (np.asarray(relief) >= HILLY_RELIEF)
    n = len(pos)
    ra, ca = np.nonzero(free)
    rh, ch = np.nonzero(hilly)
    pick_a, pick_h = rng.choice(len(ra), n, replace=False), rng.choice(len(rh), n, replace=False)
    neg = pd.DataFrame({"r": np.r_[ra[pick_a], rh[pick_h]], "c": np.r_[ca[pick_a], ch[pick_h]]}).drop_duplicates()
    neg["year"], neg["records"] = 0, 0
    pos["label"], neg["label"] = 1, 0
    t = pd.concat([pos, neg], ignore_index=True)
    t["x"] = META["x0"] + (t.c + .5) * META["cell"]
    t["y"] = META["y1"] - (t.r + .5) * META["cell"]
    for f in FEATURES:
        t[f] = np.load(GRID / f"{f}.npy", mmap_mode="r")[t.r.values, t.c.values]
    d = pd.read_csv(GRID / "districts.csv").set_index("id")
    t["district_id"] = np.load(GRID / "district_id.npy", mmap_mode="r")[t.r.values, t.c.values].astype(int)
    t["state"] = t.district_id.map(d.state).fillna("Unassigned")
    lookup = {s: k for k, v in REGIONS.items() for s in v}
    t["region"] = t.state.map(lookup).fillna("Rest of India")
    t["hilly"] = t.relief >= HILLY_RELIEF
    t["recent"] = (t.label == 1) & (t.year >= 2018)
    RESULTS.mkdir(parents=True, exist_ok=True)
    t.to_parquet(path, index=False)
    (RESULTS / "sample_summary.json").write_text(json.dumps({
        "inventory_records_on_land": int(records), "unique_landslide_cells": int(n),
        "negative_cells": int((t.label == 0).sum()), "hilly_negative_share": float(t[t.label == 0].hilly.mean()),
        "recent_positive_cells": int(t.recent.sum())}, indent=2))
    return t


def spatial_folds(t: pd.DataFrame, k: int = 5) -> np.ndarray:
    block = (np.floor(t.x / BLOCK_M).astype(int).astype(str) + "_" + np.floor(t.y / BLOCK_M).astype(int).astype(str)).values
    counts = pd.Series(t.label.values).groupby(block).sum().sort_values(ascending=False)
    load, assign = np.zeros(k), {}
    for name, value in counts.items():
        f = int(np.argmin(load))
        assign[name] = f
        load[f] += value + 1
    return np.array([assign[b] for b in block])


def away_from(xy: np.ndarray, candidates: np.ndarray, test: np.ndarray, km: float = BUFFER_KM) -> np.ndarray:
    dist, _ = cKDTree(xy[test]).query(xy[candidates], distance_upper_bound=km * 1000)
    return candidates[~np.isfinite(dist)]


class Prep:
    """Quantile-normal numeric inputs and one-hot lithology, fitted on training data only."""

    def __init__(self) -> None:
        self.num = [i for i in range(len(FEATURES)) if i != LITH]
        self.q = QuantileTransformer(n_quantiles=500, output_distribution="normal", subsample=100_000, random_state=SEED)

    def fit(self, X: np.ndarray) -> "Prep":
        self.q.fit(X[:, self.num])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(self.q.transform(X[:, self.num]), -4, 4)
        hot = np.eye(7, dtype=np.float32)[np.clip(X[:, LITH].astype(int), 0, 6)]
        return np.hstack([z.astype(np.float32), hot])


def size_theta(d: int, hidden=HIDDEN) -> int:
    total, cur = 0, d
    for n in hidden:
        total += n * (cur + 1)
        cur += n
    return total + cur + 1


def cascade(theta: torch.Tensor, x: torch.Tensor, hidden=HIDDEN) -> torch.Tensor:
    """Each layer receives the inputs and every earlier layer, as in MATLAB cascadeforwardnet."""
    i, h = 0, x
    for n in hidden:
        d = h.shape[-1]
        w = theta[i:i + n * d].reshape(n, d)
        b = theta[i + n * d:i + n * d + n]
        i += n * (d + 1)
        h = torch.cat([h, torch.tanh(h @ w.T + b)], dim=-1)
    d = h.shape[-1]
    return (h @ theta[i:i + d] + theta[i + d])


def net_predict(theta: torch.Tensor, Z: np.ndarray, size: int = 200_000) -> np.ndarray:
    out = []
    with torch.no_grad():
        for s in range(0, len(Z), size):
            out.append(torch.sigmoid(cascade(theta, torch.as_tensor(Z[s:s + size], dtype=torch.float64, device=theta.device))).cpu().numpy())
    return np.concatenate(out)


def train_lm(Z: np.ndarray, y: np.ndarray, seed: int, epochs: int = 80, limit: int = 40_000, chunk: int = 6000) -> torch.Tensor:
    """Levenberg-Marquardt on mean squared error, with validation stop after 6 failures like trainlm."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(Z))
    n_val = max(1000, len(Z) // 10)
    val, train = order[:n_val], order[n_val:][:limit]
    Xt = torch.as_tensor(Z[train], dtype=torch.float64, device=DEVICE)
    yt = torch.as_tensor(y[train], dtype=torch.float64, device=DEVICE)
    Xv = torch.as_tensor(Z[val], dtype=torch.float64, device=DEVICE)
    yv = torch.as_tensor(y[val], dtype=torch.float64, device=DEVICE)
    torch.manual_seed(seed)
    p = size_theta(Z.shape[1])
    theta = torch.randn(p, dtype=torch.float64, device=DEVICE) * 0.3 / np.sqrt(Z.shape[1])
    single = lambda th, x: torch.sigmoid(cascade(th, x))
    jac = torch.func.vmap(torch.func.grad(single), in_dims=(None, 0))

    def mse(th, X, t):
        with torch.no_grad():
            return float(torch.mean((t - torch.sigmoid(cascade(th, X))) ** 2))

    mu, best, best_theta, fails = 1e-3, mse(theta, Xv, yv), theta.clone(), 0
    eye = torch.eye(p, dtype=torch.float64, device=DEVICE)
    for _ in range(epochs):
        jtj = torch.zeros((p, p), dtype=torch.float64, device=DEVICE)
        jtr = torch.zeros(p, dtype=torch.float64, device=DEVICE)
        for s in range(0, len(Xt), chunk):
            xb, tb = Xt[s:s + chunk], yt[s:s + chunk]
            J = jac(theta, xb).detach()
            r = tb - torch.sigmoid(cascade(theta, xb)).detach()
            jtj += J.T @ J
            jtr += J.T @ r
        loss = mse(theta, Xt, yt)
        improved = False
        while mu <= 1e10:
            step = torch.linalg.solve(jtj + mu * eye, jtr)
            trial = theta + step
            if mse(trial, Xt, yt) < loss:
                theta, mu, improved = trial, max(mu * 0.1, 1e-9), True
                break
            mu *= 10
        if not improved:
            break
        now = mse(theta, Xv, yv)
        if now < best - 1e-6:
            best, best_theta, fails = now, theta.clone(), 0
        else:
            fails += 1
            if fails >= 6:
                break
    return best_theta


def fit_models(X: np.ndarray, y: np.ndarray, nn_seeds: int, trees: int, rounds: int) -> dict:
    prep = Prep().fit(X)
    Z = prep.transform(X)
    logistic = LogisticRegression(C=1.0, max_iter=600).fit(Z, y)
    forest = RandomForestClassifier(n_estimators=trees, min_samples_leaf=3, max_features="sqrt", max_depth=20,
                                    n_jobs=-1, random_state=SEED).fit(X, y)
    booster = lgb_fit(X, y, rounds)
    thetas = [train_lm(Z, y, SEED + i) for i in range(nn_seeds)]
    return {"prep": prep, "logistic": logistic, "random_forest": forest, "lightgbm": booster, "cascade_nn": thetas}


def lgb_fit(X: np.ndarray, y: np.ndarray, rounds: int, cat: list[int] | None = None) -> lgb.Booster:
    cat = [LITH] if cat is None else cat
    params = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 63, "min_data_in_leaf": 20, "feature_fraction": .8,
              "bagging_fraction": .8, "bagging_freq": 1, "lambda_l2": 2.0, "num_threads": 16, "verbosity": -1, "seed": SEED}
    return lgb.train(params, lgb.Dataset(X, y, categorical_feature=cat, free_raw_data=True), rounds)


def predict_models(m: dict, X: np.ndarray) -> dict[str, np.ndarray]:
    Z = m["prep"].transform(X)
    return {"slope_baseline": X[:, SLOPE] / 90.0, "logistic": m["logistic"].predict_proba(Z)[:, 1],
            "random_forest": m["random_forest"].predict_proba(X)[:, 1], "lightgbm": m["lightgbm"].predict(X),
            "cascade_nn": np.mean([net_predict(t, Z) for t in m["cascade_nn"]], axis=0)}


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def stack_x(pred: dict[str, np.ndarray]) -> np.ndarray:
    return np.column_stack([logit(pred[b]) for b in BASES])


def score(y: np.ndarray, p: np.ndarray, hilly: np.ndarray) -> dict:
    out = {"auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
           "brier": float(brier_score_loss(y, np.clip(p, 0, 1)))}
    if hilly.sum() and len(np.unique(y[hilly])) == 2:
        out["hilly_auc"] = float(roc_auc_score(y[hilly], p[hilly]))
    return out


def holdout(X, y, hilly, xy, train, test, oof_x, oof_ok, args) -> dict:
    m = fit_models(X[train], y[train], args.nn_seeds, args.trees, args.rounds)
    pred = predict_models(m, X[test])
    use = np.setdiff1d(np.nonzero(oof_ok)[0], test)
    meta = LogisticRegression(C=1.0, max_iter=500).fit(oof_x[use], y[use])
    pred["stacked_ensemble"] = meta.predict_proba(stack_x(pred))[:, 1]
    return {k: score(y[test], v, hilly[test]) for k, v in pred.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.nn_seeds, args.trees, args.rounds, perms = (1, 40, 60, 2) if args.smoke else (3, 300, 600, 10)
    start = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    t = make_table()
    X, y = t[FEATURES].values.astype(np.float32), t.label.values.astype(int)
    hilly, xy = t.hilly.values, t[["x", "y"]].values
    folds = spatial_folds(t)
    print("samples", len(t), "positive", int(y.sum()), "hilly", int(hilly.sum()), "device", DEVICE, flush=True)
    names = ["slope_baseline"] + BASES
    oof = {n: np.full(len(t), np.nan) for n in names}
    for k in range(5):
        test = np.nonzero(folds == k)[0]
        train = away_from(xy, np.nonzero(folds != k)[0], test)
        m = fit_models(X[train], y[train], args.nn_seeds, args.trees, args.rounds)
        for n, v in predict_models(m, X[test]).items():
            oof[n][test] = v
        print(f"fold {k}", {n: round(roc_auc_score(y[test], oof[n][test]), 4) for n in names}, f"{time.time() - start:.0f} s", flush=True)
    oof_x = stack_x(oof)
    oof["stacked_ensemble"] = np.full(len(t), np.nan)
    for k in range(5):
        tr, te = folds != k, folds == k
        meta = LogisticRegression(C=1.0, max_iter=500).fit(oof_x[tr], y[tr])
        oof["stacked_ensemble"][te] = meta.predict_proba(oof_x[te])[:, 1]
    board = []
    for n, p in oof.items():
        per = [score(y[folds == k], p[folds == k], hilly[folds == k]) for k in range(5)]
        pooled = score(y, p, hilly)
        board.append({"model": n, "label": LABELS[n], "cv_auc": np.mean([a["auc"] for a in per]),
                      "cv_auc_sd": np.std([a["auc"] for a in per]), "hilly_auc": np.mean([a["hilly_auc"] for a in per]),
                      "hilly_auc_sd": np.std([a["hilly_auc"] for a in per]), "pr_auc": np.mean([a["pr_auc"] for a in per]),
                      "brier": pooled["brier"], "pooled_auc": pooled["auc"], "pooled_hilly_auc": pooled["hilly_auc"]})
    board = pd.DataFrame(board).sort_values("hilly_auc", ascending=False)
    selected = board[board.model != "slope_baseline"].iloc[0].model
    board["selected"] = board.model == selected
    board.round(6).to_csv(RESULTS / "leaderboard.csv", index=False)
    print(board[["model", "cv_auc", "hilly_auc", "pr_auc", "brier"]].round(4).to_string(), flush=True)
    np.savez_compressed(RESULTS / "oof.npz", folds=folds, **oof)

    report: dict = {"selected_model": selected, "seconds": {}}
    oof_ok = np.isfinite(oof_x).all(axis=1)
    regions = {}
    for name in REGIONS:
        test = np.nonzero((t.region == name).values)[0]
        train = away_from(xy, np.nonzero((t.region != name).values)[0], test)
        regions[name] = {"test_samples": int(len(test)), "test_landslide_cells": int(y[test].sum()),
                         **holdout(X, y, hilly, xy, train, test, oof_x, oof_ok, args)}
        print("region", name, round(regions[name]["stacked_ensemble"]["auc"], 4), flush=True)
    report["leave_region_out"] = regions

    rng = np.random.default_rng(SEED)
    rec = np.nonzero(t.recent.values)[0]
    states = t.state.values[rec]
    neg = np.nonzero((y == 0) & np.isin(t.state.values, np.unique(states)))[0]
    neg = rng.choice(neg, min(len(neg), 2 * len(rec)), replace=False)
    test = np.r_[rec, neg]
    train = away_from(xy, np.setdiff1d(np.arange(len(t)), test), test, 5.0)
    report["recent_events"] = {"positive_cells": int(len(rec)), "negative_cells": int(len(neg)),
                               **holdout(X, y, hilly, xy, train, test, oof_x, oof_ok, args)}
    print("recent", round(report["recent_events"]["stacked_ensemble"]["auc"], 4), flush=True)

    def lgb_cv(columns: list[int], labels: np.ndarray, split: np.ndarray, buffered: bool = True) -> dict:
        p = np.zeros(len(t))
        cat = [columns.index(LITH)] if LITH in columns else []
        for k in range(5):
            test = np.nonzero(split == k)[0]
            train = np.nonzero(split != k)[0]
            if buffered:
                train = away_from(xy, train, test)
            b = lgb_fit(X[train][:, columns], labels[train], min(args.rounds, 300), cat)
            p[test] = b.predict(X[test][:, columns])
        a = [roc_auc_score(labels[split == k], p[split == k]) for k in range(5)]
        h = [roc_auc_score(labels[(split == k) & hilly], p[(split == k) & hilly]) for k in range(5)]
        return {"cv_auc": float(np.mean(a)), "hilly_auc": float(np.mean(h)), "n_features": len(columns)}

    every = list(range(len(FEATURES)))
    ablation = {"all 24 variables": lgb_cv(every, y, folds)}
    ablation["all 24, random CV (leaky)"] = lgb_cv(every, y, rng.integers(0, 5, len(t)), buffered=False)
    ablation["slope only"] = lgb_cv([SLOPE], y, folds)
    for g, cols in GROUPS.items():
        ablation[f"without {g}"] = lgb_cv([i for i in every if FEATURES[i] not in cols], y, folds)
    report["ablation"] = ablation
    print("ablation done", flush=True)
    shuffled = [lgb_cv(every, rng.permutation(y), folds) for _ in range(perms)]
    report["permutation_test"] = {"runs": perms, "cv_auc_mean": float(np.mean([s["cv_auc"] for s in shuffled])),
                                  "cv_auc_min": float(np.min([s["cv_auc"] for s in shuffled])),
                                  "cv_auc_max": float(np.max([s["cv_auc"] for s in shuffled]))}
    print("permutation", report["permutation_test"], flush=True)

    p = oof["stacked_ensemble"]
    nonconf = np.where(y == 1, 1 - p, p)
    cover, single = np.zeros(len(t), bool), np.zeros(len(t), bool)
    for k in range(5):
        cal, te = nonconf[folds != k], np.nonzero(folds == k)[0]
        q = np.quantile(cal, min(1, np.ceil((len(cal) + 1) * .9) / len(cal)))
        has1, has0 = 1 - p[te] <= q, p[te] <= q
        cover[te] = np.where(y[te] == 1, has1, has0)
        single[te] = has1 ^ has0
    report["conformal"] = {"target": .9, "coverage": float(cover.mean()), "coverage_landslide": float(cover[y == 1].mean()),
                           "single_label_share": float(single.mean())}

    final = fit_models(X, y, args.nn_seeds, args.trees, args.rounds)
    meta = LogisticRegression(C=1.0, max_iter=500).fit(oof_x, y)
    idx = rng.choice(len(t), min(5000, len(t)), replace=False)
    contrib = final["lightgbm"].predict(X[idx], pred_contrib=True)[:, :-1]
    report["shap_mean_abs"] = dict(sorted(zip(FEATURES, np.abs(contrib).mean(0).astype(float).tolist()), key=lambda v: -v[1]))
    report["stack_coefficients"] = dict(zip(BASES, meta.coef_[0].astype(float).tolist()))
    report["cascade_architecture"] = {"inputs": int(final["prep"].transform(X[:2]).shape[1]), "hidden": list(HIDDEN),
                                      "parameters": size_theta(int(final["prep"].transform(X[:2]).shape[1])),
                                      "seeds": args.nn_seeds, "training": "Levenberg-Marquardt, MSE, 6 validation failures"}
    report["seconds"] = time.time() - start
    joblib.dump({"prep": final["prep"], "logistic": final["logistic"], "random_forest": final["random_forest"], "meta": meta},
                MODELS / "sklearn_models.joblib", compress=3)
    final["lightgbm"].save_model(str(MODELS / "lightgbm.txt"))
    torch.save([th.cpu() for th in final["cascade_nn"]], MODELS / "cascade_nn.pt")
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2))
    print("done", f"{report['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
