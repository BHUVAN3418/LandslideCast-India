"""Leakage checks, ablations, subgroup tests, uncertainty, explainability and figures."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import geopandas as gpd
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import KFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
CACHE = RESULTS / "ablation_cache.json"
spec = importlib.util.spec_from_file_location("train04", ROOT / "src" / "04_train.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.titleweight": "semibold", "axes.titlesize": 11,
    "axes.titlelocation": "left", "legend.frameon": False, "axes.axisbelow": True,
})

GROUPS = {
    "basic terrain": ["elevation", "slope", "aspect_sin", "aspect_cos"],
    "curvature": ["plan_curvature", "profile_curvature", "curvature"],
    "multi-scale relief": ["tpi_150m", "tpi_450m", "tpi_1530m", "roughness_150m", "relief_450m",
                           "relief_1530m", "slope_mean_450m"],
    "hydrology": ["twi", "spi", "log_flow_area", "stream_distance"],
    "land cover": ["lc_tree_450m", "lc_shrub_450m", "lc_grass_450m", "lc_crop_450m",
                   "lc_built_450m", "lc_bare_450m", "lc_water_450m"],
}
COARSE = ["elevation", "tpi_450m", "tpi_1530m", "relief_450m", "relief_1530m",
          "slope_mean_450m"] + GROUPS["land cover"]


def fit_lgb(X, y, tr, va, seed):
    m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.05, num_leaves=63, min_child_samples=40,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                           random_state=seed, n_jobs=-1, verbose=-1)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="auc",
          callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def run_config(table, cols, rec, mode="spatial", shuffle_labels=False, perm_seed=T.SEED) -> dict:
    X = table[cols].values.astype(np.float32)
    y = table.label.values.copy()
    cv = np.flatnonzero((table.split == "cv").values)
    rng = np.random.default_rng(perm_seed)
    fit_y = y.copy()
    if shuffle_labels:
        fit_y[cv] = rng.permutation(fit_y[cv])
    aucs, rec_scores = [], []
    if mode == "random":
        splits = []
        for a, b in KFold(5, shuffle=True, random_state=T.SEED).split(cv):
            tr, va = train_test_split(cv[a], test_size=0.15, random_state=T.SEED)
            splits.append((tr, va, cv[b]))
    else:
        splits = [T.fold_indices(table, k) for k in range(T.N_FOLDS)]
    for k, (tr, va, te) in enumerate(splits):
        m = fit_lgb(X, fit_y, tr, va, T.SEED + k)
        aucs.append(float(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1])))
        rec_scores.append(m.predict_proba(X[rec])[:, 1])
    return {"cv_auc": float(np.mean(aucs)), "cv_sd": float(np.std(aucs)), "n_features": len(cols),
            "recent_auc": float(roc_auc_score(y[rec], np.mean(rec_scores, axis=0)))}


def ablations(table, columns, rec) -> dict:
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    configs: dict = {"all features (spatial CV)": (columns, "spatial", False),
                     "all features (random CV, leaky)": (columns, "random", False),
                     "slope only": (["slope"], "spatial", False),
                     "coarse context only (450 m+)": (COARSE, "spatial", False)}
    cumulative: list[str] = []
    for name, cols in GROUPS.items():
        cumulative = cumulative + cols
        configs[f"add: {name}"] = (list(cumulative), "spatial", False)
        configs[f"drop: {name}"] = ([c for c in columns if c not in cols], "spatial", False)
    for name, (cols, mode, shuffled) in configs.items():
        if name not in cache:
            cache[name] = run_config(table, cols, rec, mode, shuffled)
            CACHE.write_text(json.dumps(cache, indent=2))
            print(name, {k: round(v, 4) for k, v in cache[name].items()}, flush=True)
    return cache


def permutation_test(table, columns, rec, n=10) -> dict:
    path = RESULTS / "permutation_test.json"
    if path.exists():
        return json.loads(path.read_text())
    runs = [run_config(table, columns, rec, "spatial", True, 1000 + i) for i in range(n)]
    cv = [r["cv_auc"] for r in runs]
    out = {"n_permutations": n, "cv_auc_each": cv, "cv_auc_mean": float(np.mean(cv)),
           "cv_auc_sd": float(np.std(cv, ddof=1)), "cv_auc_min": float(np.min(cv)),
           "cv_auc_max": float(np.max(cv)),
           "recent_auc_mean": float(np.mean([r["recent_auc"] for r in runs]))}
    path.write_text(json.dumps(out, indent=2))
    return out


def subgroup_auc(table, p) -> dict:
    cv = table[table.split == "cv"].copy()
    cv["p"] = p[cv.index]
    neg = cv[cv.label == 0]
    pos = cv[cv.label == 1].copy()
    out: dict = {}

    def score(g):
        y = np.r_[np.ones(len(g)), np.zeros(len(neg))]
        return {"n": int(len(g)), "auc": float(roc_auc_score(y, np.r_[g.p.values, neg.p.values]))}

    mv = pos.move_class.str.lower()
    types = {"Debris flow": mv.str.contains("debris flow"), "Earth flow": mv.str.contains("earth flow"),
             "Rock slide": mv.str.contains("rock slide"), "Complex": mv.str.contains("complex"),
             "Unknown type": mv.eq("unknown")}
    out["movement_type"] = {k: score(pos[v]) for k, v in types.items() if v.sum() >= 200}
    conf = pos.confidence.str.split().str[0]
    out["mapping_confidence"] = {k: score(pos[conf == k]) for k in ["High", "Moderate", "Low"]}
    bins = [900, 3000, 10000, 50000, np.inf]
    names = ["0.09-0.3 ha", "0.3-1 ha", "1-5 ha", ">5 ha"]
    size = pd.cut(pos.area_m2, bins, labels=names, right=False)
    out["deposit_size"] = {k: score(pos[size == k]) for k in names}
    return out


def conformal_sets(y_cal, p_cal, y, p, alpha=0.10):
    def q(s):
        n = len(s)
        return np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
    q1, q0 = q(1 - p_cal[y_cal == 1]), q(p_cal[y_cal == 0])
    has1, has0 = (1 - p) <= q1, p <= q0
    covered = np.where(y == 1, has1, has0)
    return {"coverage": float(covered.mean()),
            "coverage_landslide": float(covered[y == 1].mean()),
            "coverage_non_landslide": float(covered[y == 0].mean()),
            "single_label_share": float((has1 ^ has0).mean()),
            "uncertain_share": float((has1 & has0).mean()), "empty_share": float((~has1 & ~has0).mean())}


def uncertainty(table, p, p_rec, rec) -> dict:
    cv = np.flatnonzero((table.split == "cv").values)
    y = table.label.values
    folds = table.fold.values[cv]
    sets = {"cover": np.zeros(len(cv)), "single": np.zeros(len(cv))}

    def q(s):
        n = len(s)
        return np.quantile(s, min(1.0, np.ceil((n + 1) * .9) / n), method="higher")

    for k in range(T.N_FOLDS):
        a, b = cv[folds != k], cv[folds == k]
        q1, q0 = q(1 - p[a][y[a] == 1]), q(p[a][y[a] == 0])
        has1, has0 = (1 - p[b]) <= q1, p[b] <= q0
        idx = folds == k
        sets["cover"][idx] = np.where(y[b] == 1, has1, has0)
        sets["single"][idx] = has1 ^ has0
    return {"target_coverage": 0.90,
            "spatial_cv": {"coverage": float(sets["cover"].mean()), "single_label_share": float(sets["single"].mean())},
            "recent_test": conformal_sets(y[cv], p[cv], y[rec], p_rec)}


def paired_bootstrap(y, a, b, n=2000) -> dict:
    rng = np.random.default_rng(T.SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = []
    for _ in range(n):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return {"delta_auc": float(roc_auc_score(y, a) - roc_auc_score(y, b)),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def block_ci(table, p, n=400) -> list[float]:
    cv = table[table.split == "cv"]
    groups = [g.index.values for _, g in cv.groupby("block")]
    y = table.label.values
    rng = np.random.default_rng(T.SEED)
    vals = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        vals.append(roc_auc_score(y[idx], p[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def capture(y, p) -> dict:
    neg = p[y == 0]
    return {f"top_{q}pct": float((p[y == 1] >= np.percentile(neg, 100 - q)).mean()) for q in (5, 10, 20, 30)}


def shap_values(table, columns) -> tuple[dict, pd.DataFrame, np.ndarray]:
    te = T.fold_indices(table, 0)[2]
    idx = np.random.default_rng(T.SEED).choice(te, min(5000, len(te)), replace=False)
    booster = lgb.Booster(model_file=str(T.MODELS / "lightgbm_fold0.txt"))
    X = table.iloc[idx][columns]
    contrib = booster.predict(X.values, pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(0), index=columns).sort_values(ascending=False)
    return {k: float(v) for k, v in imp.items()}, X, contrib


def fig_curves(y_cv, oof, y_rec, rec):
    show = [("stacked_ensemble", "Stacked ensemble", BLUE), ("lightgbm", "LightGBM", ORANGE),
            ("slope_baseline", "Slope baseline", AQUA)]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    for key, label, c in show:
        fpr, tpr, _ = roc_curve(y_cv, oof[key])
        ax[0].plot(fpr, tpr, c=c, lw=2, label=f"{label} ({roc_auc_score(y_cv, oof[key]):.3f})")
        fpr, tpr, _ = roc_curve(y_rec, rec[key])
        ax[1].plot(fpr, tpr, c=c, lw=2, label=f"{label} ({roc_auc_score(y_rec, rec[key]):.3f})")
        pr, rc, _ = precision_recall_curve(y_rec, rec[key])
        ax[2].plot(rc, pr, c=c, lw=2, label=f"{label} ({average_precision_score(y_rec, rec[key]):.3f})")
    ax[0].set_title("ROC, 5-fold spatial CV")
    ax[1].set_title("ROC, recent-event test")
    ax[2].set_title("Precision-recall, recent-event test")
    for a in ax[:2]:
        a.plot([0, 1], [0, 1], c=AXIS, lw=1, ls="--")
        a.set(xlabel="False positive rate", ylabel="True positive rate")
    ax[2].axhline(y_rec.mean(), c=AXIS, lw=1, ls="--")
    ax[2].set(xlabel="Recall", ylabel="Precision", ylim=(0, 1))
    for a in ax:
        a.legend(loc="lower right" if a is not ax[2] else "upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGS / "01_roc_pr.png", dpi=200)
    plt.close(fig)


def fig_leaderboard(summary):
    order = sorted(summary, key=lambda k: summary[k]["cv_auc_mean"])
    display = {"cnn": "ResNet CNN", "lightgbm": "LightGBM", "fusion": "CNN + tabular fusion",
               "logistic": "Logistic regression"}
    names = [display.get(k, k.replace("_", " ").capitalize()) for k in order]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    cv = [summary[k]["cv_auc_mean"] for k in order]
    sd = [summary[k]["cv_auc_std"] for k in order]
    r = [summary[k]["recent_test"]["roc_auc"] for k in order]
    lo = [a - summary[k]["recent_test"]["roc_auc_ci95"][0] for a, k in zip(r, order)]
    hi = [summary[k]["recent_test"]["roc_auc_ci95"][1] - a for a, k in zip(r, order)]
    ax.errorbar(cv, y + .14, xerr=sd, fmt="o", c=BLUE, ms=7, lw=1.5, label="Spatial CV (mean, 1 SD)")
    ax.errorbar(r, y - .14, xerr=[lo, hi], fmt="s", c=ORANGE, ms=7, lw=1.5, label="Recent-event test (95% CI)")
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", colors=INK2)
    ax.set(xlabel="ROC-AUC", xlim=(.68, .92), title="Model comparison")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "02_model_comparison.png", dpi=200)
    plt.close(fig)


def fig_ablation(ab):
    keys = [k for k in ab if k.startswith("add:")]
    labels = ["Basic terrain", "+ Curvature", "+ Multi-scale relief", "+ Hydrology", "+ Land cover"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    v = [ab[k]["cv_auc"] for k in keys]
    ax[0].plot(labels, v, "-o", c=BLUE, lw=2, ms=8)
    for i, a in enumerate(v):
        ax[0].annotate(f"{a:.3f}", (i, a), textcoords="offset points", xytext=(0, 9), ha="center", color=INK2)
    ax[0].set(title="Spatial CV AUC as feature groups are added", ylabel="ROC-AUC", ylim=(min(v) - .02, max(v) + .025))
    ax[0].tick_params(axis="x", labelsize=8.5, colors=INK2)
    base = ab["all features (spatial CV)"]["cv_auc"]
    drops = sorted([(k[6:].capitalize(), base - ab[k]["cv_auc"]) for k in ab if k.startswith("drop:")], key=lambda t: t[1])
    ax[1].barh([d[0] for d in drops], [d[1] for d in drops], color=BLUE, height=.55)
    for i, d in enumerate(drops):
        ax[1].text(d[1], i, f"  {d[1]:.4f}", va="center", color=INK2)
    ax[1].set(title="AUC lost when one group is removed", xlabel="Decrease in spatial CV AUC")
    ax[1].grid(axis="y", visible=False)
    ax[1].tick_params(axis="y", colors=INK2)
    ax[1].margins(x=.18)
    fig.tight_layout()
    fig.savefig(FIGS / "03_ablation.png", dpi=200)
    plt.close(fig)


def fig_calibration(y, p):
    frac, mean = calibration_curve(y, p, n_bins=12, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], c=AXIS, ls="--", lw=1)
    ax.plot(mean, frac, "-o", c=BLUE, lw=2, ms=7)
    ax.set(xlabel="Predicted score", ylabel="Observed landslide share", title="Calibration, spatial CV")
    fig.tight_layout()
    fig.savefig(FIGS / "04_calibration.png", dpi=200)
    plt.close(fig)
    return float(np.mean(np.abs(frac - mean)))


def fig_shap(imp, X, contrib, columns):
    top = list(imp)[:12][::-1]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].barh([t.replace("_", " ") for t in top], [imp[t] for t in top], color=BLUE, height=.6)
    ax[0].set(title="Global feature importance (SHAP)", xlabel="Mean |SHAP value| (log-odds)")
    ax[0].grid(axis="y", visible=False)
    ax[0].tick_params(axis="y", colors=INK2)
    f = list(imp)[0]
    ax[1].scatter(X[f], contrib[:, columns.index(f)], s=8, c=BLUE, alpha=.3, linewidths=0)
    ax[1].axhline(0, c=AXIS, lw=1)
    ax[1].set(title=f"Effect of {f.replace('_', ' ')}", xlabel=f.replace("_", " "), ylabel="SHAP value (log-odds)")
    fig.tight_layout()
    fig.savefig(FIGS / "05_shap.png", dpi=200)
    plt.close(fig)


def fig_study(table):
    lidar = gpd.read_parquet(ROOT / "data" / "raw" / "lidar_index.parquet").to_crs(5070)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    lidar.plot(ax=ax, facecolor="#f0efec", edgecolor=AXIS, linewidth=.4)
    cv = table[table.split == "cv"].sample(14000, random_state=T.SEED)
    n, p = cv[cv.label == 0], cv[cv.label == 1]
    ax.scatter(n.x, n.y, s=1.5, c=MUTED, alpha=.5, linewidths=0, label="Non-landslide sample")
    ax.scatter(p.x, p.y, s=1.5, c=BLUE, alpha=.7, linewidths=0, label="Landslide sample")
    r = table[(table.split == "recent_test") & (table.label == 1)]
    ax.scatter(r.x, r.y, s=16, c=ORANGE, edgecolors=SURFACE, linewidths=.5, label="Recent landslide (test)")
    ax.set(title="Study area: lidar-mapped Oregon", xticks=[], yticks=[], xlabel="", ylabel="")
    ax.grid(False)
    ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=6, color=c, label=t) for c, t in
               [(MUTED, "Non-landslide sample"), (BLUE, "Landslide sample"), (ORANGE, "Recent landslide (test)")]]
    ax.legend(handles=handles, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "06_study_area.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIGS.mkdir(exist_ok=True)
    table, _, columns, _ = T.load_data()
    pred = np.load(RESULTS / "predictions.npz")
    if not (pred["sample_id"] == table.sample_id.values).all():
        raise RuntimeError("prediction order does not match table")
    summary = json.loads((RESULTS / "model_metrics.json").read_text())
    rec = pred["rec_index"]
    cv = np.flatnonzero((table.split == "cv").values)
    y = table.label.values
    oof_full = {k: pred[f"oof_{k}"] for k in summary}
    oof = {k: v[cv] for k, v in oof_full.items()}
    rec_pred = {k: pred[f"rec_{k}"] for k in summary}
    chosen = "stacked_ensemble"

    ab = ablations(table, columns, rec)
    ab.pop("shuffled labels (sanity check)", None)
    CACHE.write_text(json.dumps(ab, indent=2))
    perm = permutation_test(table, columns, rec)
    print("permutation test", perm, flush=True)
    imp, X, contrib = shap_values(table, columns)
    out = {
        "selected_model": chosen,
        "permutation_test": perm,
        "selection_rule": "highest mean spatial CV ROC-AUC; recent-event test not used",
        "cv_auc_block_bootstrap_ci95": block_ci(table, oof_full[chosen]),
        "recent_vs_baselines": {m: paired_bootstrap(y[rec], rec_pred[chosen], rec_pred[m])
                                for m in ["slope_baseline", "logistic", "lightgbm", "fusion"]},
        "recent_capture_by_top_risk_share": capture(y[rec], rec_pred[chosen]),
        "ablation": ab,
        "subgroups": subgroup_auc(table, oof_full[chosen]),
        "conformal": uncertainty(table, oof_full[chosen], rec_pred[chosen], rec),
        "shap_mean_abs": imp,
        "recent_year_range": [int(table.loc[rec, "year"].min()), int(table.loc[rec, "year"].max())],
    }
    fig_curves(y[cv], oof, y[rec], rec_pred)
    fig_leaderboard(summary)
    fig_ablation(ab)
    out["calibration_mae"] = fig_calibration(y[cv], oof[chosen])
    fig_shap(imp, X, contrib, columns)
    fig_study(table)
    (RESULTS / "analysis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("ablation", "shap_mean_abs")}, indent=1))
    print(pd.DataFrame(ab).T.round(4).to_string())
    print("top SHAP", list(imp)[:8])


if __name__ == "__main__":
    main()
