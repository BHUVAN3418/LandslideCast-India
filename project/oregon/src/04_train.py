"""Train and compare landslide models with 5-fold spatial cross-validation.

Models: slope-only baseline, logistic regression, random forest, LightGBM,
terrain-patch CNN, CNN + tabular fusion network, and a stacked ensemble.

Leakage controls
- Folds are 25 km spatial blocks.
- Training samples within 1 km of the test fold or validation fold are removed.
- Scaling is fitted on the training part of each fold only.
- The recent-event test set is never used for fitting, early stopping or model choice.

Finished folds are cached in results/oof, so an interrupted run can resume.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             matthews_corrcoef, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
OOF = RESULTS / "oof"
MODELS = ROOT / "models"
SEED = 42
BUFFER_M = 1000.0
N_FOLDS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EXCLUDE = {"sample_id", "dem_valid", "landcover"}
BASE_MODELS = ["slope_baseline", "logistic", "random_forest", "lightgbm", "cnn", "fusion"]
STACK_INPUTS = ["random_forest", "lightgbm", "fusion"]


def load_data():
    samples = pd.read_parquet(DATA / "samples.parquet")
    features = pd.read_parquet(DATA / "features.parquet")
    table = samples.merge(features, on="sample_id", validate="one_to_one")
    keep = (table.landcover != 80) & (table.elevation > 1.0) & table.dem_valid
    log = {"rows_before_water_filter": len(table),
           "removed_water_or_sea_level": int((~keep).sum()),
           "removed_by_split_label": {f"{a}_{b}": int(v) for (a, b), v in
                                      table[~keep].groupby(["split", "label"]).size().items()}}
    index = np.flatnonzero(keep.values)
    table = table.iloc[index].reset_index(drop=True)
    columns = [c for c in features.columns if c not in EXCLUDE]
    log.update(rows_used=len(table), n_features=len(columns), features=columns)
    return table, index, columns, log


def away_from(xy: np.ndarray, others: np.ndarray, distance: float) -> np.ndarray:
    d = cKDTree(others).query(xy, k=1, distance_upper_bound=distance)[0]
    return ~np.isfinite(d)


def fold_indices(table: pd.DataFrame, fold: int):
    xy = table[["x", "y"]].values
    cv = (table.split == "cv").values
    te = np.flatnonzero(cv & (table.fold.values == fold))
    va_fold = (fold + 1) % N_FOLDS
    va = np.flatnonzero(cv & (table.fold.values == va_fold))
    tr = np.flatnonzero(cv & ~np.isin(table.fold.values, [fold, va_fold]))
    tr = tr[away_from(xy[tr], xy[te], BUFFER_M)]
    tr = tr[away_from(xy[tr], xy[va], BUFFER_M)]
    va = va[away_from(xy[va], xy[te], BUFFER_M)]
    return tr, va, te


class ResBlock(nn.Module):
    def __init__(self, a: int, b: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.skip = nn.Identity() if a == b and stride == 1 else nn.Sequential(
            nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return torch.relu(self.net(x) + self.skip(x))


class TerrainNet(nn.Module):
    def __init__(self, n_tab: int = 0, channels: int = 5):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            ResBlock(32, 32), ResBlock(32, 64, 2), ResBlock(64, 64), ResBlock(64, 128, 2),
            ResBlock(128, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2))
        self.tab = nn.Sequential(nn.Linear(n_tab, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
                                 nn.Dropout(0.15), nn.Linear(128, 64), nn.ReLU(inplace=True)) \
            if n_tab else None
        self.head = nn.Sequential(nn.Linear(128 + (64 if n_tab else 0), 64), nn.ReLU(inplace=True),
                                  nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, patch, tab=None):
        z = self.cnn(patch)
        if self.tab is not None:
            z = torch.cat([z, self.tab(tab)], 1)
        return self.head(z).squeeze(1)


def augment(x: torch.Tensor) -> torch.Tensor:
    k = int(torch.randint(0, 4, (1,)))
    if k:
        x = torch.rot90(x, k, (2, 3))
    if torch.rand(1) < 0.5:
        x = torch.flip(x, (3,))
    return x


@torch.no_grad()
def predict_net(net, patches, tab, idx: np.ndarray, batch: int = 2048) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(idx), batch):
        b = torch.as_tensor(idx[i:i + batch], device=DEVICE)
        with torch.amp.autocast(DEVICE):
            logits = net(patches[b].float(), tab[b] if net.tab is not None else None)
        out.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(out)


def train_net(name, fold, patches, tab_all, y, tr, va, epochs=30, patience=6):
    torch.manual_seed(SEED + fold)
    np.random.seed(SEED + fold)
    net = TerrainNet(tab_all.shape[1] if name == "fusion" else 0).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss()
    labels = torch.as_tensor(y, dtype=torch.float32, device=DEVICE)
    best, best_state, stale, history = -1.0, None, 0, []
    for epoch in range(epochs):
        net.train()
        order = np.random.permutation(tr)
        losses = []
        for i in range(0, len(order) - 511, 512):
            b = torch.as_tensor(order[i:i + 512], device=DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(DEVICE):
                logits = net(augment(patches[b].float()), tab_all[b] if name == "fusion" else None)
                loss = loss_fn(logits, labels[b])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()
        val_auc = roc_auc_score(y[va], predict_net(net, patches, tab_all, va))
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "val_auc": float(val_auc)})
        print(f"  {name} fold {fold} epoch {epoch + 1}: loss {np.mean(losses):.4f} val AUC {val_auc:.4f}",
              flush=True)
        if val_auc > best + 1e-4:
            best, stale = val_auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    net.load_state_dict(best_state)
    torch.save(best_state, MODELS / f"{name}_fold{fold}.pt")
    return net, history


def fit_predict(name, fold, table, columns, patches, tr, va, te, rec):
    y = table.label.values
    X = table[columns].values.astype(np.float32)
    scaler = StandardScaler().fit(X[tr])
    Xs = np.clip(scaler.transform(X), -8, 8).astype(np.float32)
    info: dict = {}
    if name == "slope_baseline":
        i = columns.index("slope")
        m = LogisticRegression(max_iter=1000).fit(Xs[tr][:, [i]], y[tr])
        return m.predict_proba(Xs[te][:, [i]])[:, 1], m.predict_proba(Xs[rec][:, [i]])[:, 1], info
    if name == "logistic":
        m = LogisticRegression(max_iter=3000, C=1.0).fit(Xs[tr], y[tr])
        return m.predict_proba(Xs[te])[:, 1], m.predict_proba(Xs[rec])[:, 1], info
    if name == "random_forest":
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                                   n_jobs=-1, random_state=SEED + fold).fit(X[tr], y[tr])
        return m.predict_proba(X[te])[:, 1], m.predict_proba(X[rec])[:, 1], info
    if name == "lightgbm":
        m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=63,
                               min_child_samples=40, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=2.0, random_state=SEED + fold,
                               n_jobs=-1, verbose=-1)
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        m.booster_.save_model(str(MODELS / f"lightgbm_fold{fold}.txt"))
        info["best_iteration"] = int(m.best_iteration_)
        return m.predict_proba(X[te])[:, 1], m.predict_proba(X[rec])[:, 1], info
    tab = torch.as_tensor(Xs, device=DEVICE)
    net, history = train_net(name, fold, patches, tab, y, tr, va)
    joblib.dump(scaler, MODELS / f"scaler_fold{fold}.joblib")
    info["history"] = history
    return predict_net(net, patches, tab, te), predict_net(net, patches, tab, rec), info


def metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    hard = p >= threshold
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
            "rmse_probability": float(np.sqrt(brier_score_loss(y, np.clip(p, 0, 1)))),
            "f1": float(f1_score(y, hard)), "mcc": float(matthews_corrcoef(y, hard)),
            "sensitivity": float(hard[y == 1].mean()), "specificity": float((~hard[y == 0]).mean())}


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[np.argmax([matthews_corrcoef(y, p >= t) for t in grid])])


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def bootstrap_auc(y, p, n=2000) -> list[float]:
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = []
    for _ in range(n):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        vals.append(roc_auc_score(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=BASE_MODELS)
    args = parser.parse_args()
    for path in (OOF, MODELS):
        path.mkdir(parents=True, exist_ok=True)

    table, index, columns, data_log = load_data()
    (RESULTS / "training_data_log.json").write_text(json.dumps(data_log, indent=2))
    print({k: v for k, v in data_log.items() if k != "features"}, "device", DEVICE, flush=True)
    patches = None
    if {"cnn", "fusion"} & set(args.models):
        patches = torch.from_numpy(np.load(DATA / "patches.npy")[index]).to(DEVICE)
    rec = np.flatnonzero((table.split == "recent_test").values)
    y = table.label.values

    for name in args.models:
        for fold in range(N_FOLDS):
            path = OOF / f"{name}_fold{fold}.npz"
            tr, va, te = fold_indices(table, fold)
            if path.exists():
                continue
            start = time.time()
            p_te, p_rec, info = fit_predict(name, fold, table, columns, patches, tr, va, te, rec)
            seconds = time.time() - start
            auc = roc_auc_score(y[te], p_te)
            print(f"{name} fold {fold}: test AUC {auc:.4f}, train {len(tr)}, {seconds:.0f} s", flush=True)
            np.savez(path, te=te, p_te=p_te, p_rec=p_rec, seconds=seconds, n_train=len(tr),
                     info=json.dumps(info))

    summary: dict = {}
    oof = {}
    rec_pred = {}
    for name in BASE_MODELS:
        if not all((OOF / f"{name}_fold{k}.npz").exists() for k in range(N_FOLDS)):
            continue
        p = np.full(len(table), np.nan)
        recs, folds, secs = [], [], []
        for k in range(N_FOLDS):
            with np.load(OOF / f"{name}_fold{k}.npz", allow_pickle=False) as z:
                p[z["te"]] = z["p_te"]
                recs.append(z["p_rec"])
                folds.append(roc_auc_score(y[z["te"]], z["p_te"]))
                secs.append(float(z["seconds"]))
        oof[name], rec_pred[name] = p, np.mean(recs, axis=0)
        summary[name] = {"fold_auc": folds, "seconds_total": sum(secs)}

    cv = np.flatnonzero((table.split == "cv").values)
    if all(m in oof for m in STACK_INPUTS):
        Z = np.column_stack([logit(oof[m][cv]) for m in STACK_INPUTS])
        Zr = np.column_stack([logit(rec_pred[m]) for m in STACK_INPUTS])
        stack = np.full(len(table), np.nan)
        folds_cv = table.fold.values[cv]
        fold_aucs = []
        for k in range(N_FOLDS):
            m = LogisticRegression(max_iter=1000).fit(Z[folds_cv != k], y[cv][folds_cv != k])
            stack[cv[folds_cv == k]] = m.predict_proba(Z[folds_cv == k])[:, 1]
            fold_aucs.append(float(roc_auc_score(y[cv][folds_cv == k], stack[cv[folds_cv == k]])))
        meta = LogisticRegression(max_iter=1000).fit(Z, y[cv])
        joblib.dump(meta, MODELS / "stack_meta.joblib")
        oof["stacked_ensemble"], rec_pred["stacked_ensemble"] = stack, meta.predict_proba(Zr)[:, 1]
        summary["stacked_ensemble"] = {"fold_auc": fold_aucs, "seconds_total": 0.0,
                                       "weights": dict(zip(STACK_INPUTS, map(float, meta.coef_[0])))}

    for name in oof:
        threshold = best_threshold(y[cv], oof[name][cv])
        s = summary[name]
        s["threshold_from_cv"] = threshold
        s["cv"] = metrics(y[cv], oof[name][cv], threshold)
        s["cv_auc_mean"], s["cv_auc_std"] = float(np.mean(s["fold_auc"])), float(np.std(s["fold_auc"]))
        s["recent_test"] = metrics(y[rec], rec_pred[name], threshold)
        s["recent_test"]["roc_auc_ci95"] = bootstrap_auc(y[rec], rec_pred[name])

    np.savez_compressed(RESULTS / "predictions.npz", sample_id=table.sample_id.values,
                        **{f"oof_{k}": v for k, v in oof.items()},
                        rec_index=rec, **{f"rec_{k}": v for k, v in rec_pred.items()})
    (RESULTS / "model_metrics.json").write_text(json.dumps(summary, indent=2))
    rows = [{"model": k, "cv_auc": v["cv_auc_mean"], "cv_sd": v["cv_auc_std"], "cv_pr": v["cv"]["pr_auc"],
             "cv_mcc": v["cv"]["mcc"], "recent_auc": v["recent_test"]["roc_auc"],
             "recent_low": v["recent_test"]["roc_auc_ci95"][0], "recent_high": v["recent_test"]["roc_auc_ci95"][1],
             "recent_pr": v["recent_test"]["pr_auc"], "minutes": v["seconds_total"] / 60}
            for k, v in summary.items()]
    board = pd.DataFrame(rows).sort_values("cv_auc", ascending=False)
    board.to_csv(RESULTS / "leaderboard.csv", index=False)
    print(board.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
