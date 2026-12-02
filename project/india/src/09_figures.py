"""Draw the report figures for LandslideCast India in the dashboard style (DESIGN.md, "The Checked Drawing").

Usage:  python india/src/09_figures.py
Reads:  india/dashboard/data/in_*.csv, india_risk.png, india_votes.png, india_shapes.json
Writes: india/figures/*.png (200 dpi)
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, Patch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dashboard" / "data"
OUT = ROOT / "figures"

PAPER, SHADE, INK, INK2 = "#f3f4f0", "#e7e9e3", "#1b222b", "#56606b"
HAIR, GRID, ZONE = (27 / 255, 34 / 255, 43 / 255, 0.15), (110 / 255, 160 / 255, 210 / 255, 0.16), (70 / 255, 130 / 255, 190 / 255, 0.55)
YELLOW, RED, BAR, BAR2 = (242 / 255, 207 / 255, 58 / 255, 0.8), "#c7352b", "#8a3712", (27 / 255, 34 / 255, 43 / 255, 0.14)
CLASS_RGB = ["#e4dfd5", "#e3c2a2", "#cf9061", "#aa582b", "#74280e"]
VOTE_RGB = ["#e6e8e2", "#ecbdb3", "#e0907f", "#c7352b", "#1b222b"]
CLASS_NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]
VOTE_NAMES = ["No model says high", "1 of 4 says high", "2 of 4 say high", "3 of 4 say high", "All 4 say high"]


def setup_fonts() -> None:
    for name in ("bahnschrift.ttf",):
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({
        "font.family": ["Bahnschrift", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": PAPER, "figure.facecolor": PAPER,
        "savefig.facecolor": PAPER, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 0, "legend.frameon": False, "svg.fonttype": "none",
    })


def rows(name: str) -> list[dict]:
    with open(DATA / f"{name}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def codes(png: str) -> np.ndarray:
    alpha = np.asarray(Image.open(DATA / png).convert("RGBA"))[:, :, 3].astype(int)
    return np.where(alpha >= 250, alpha - 249, 0)


def path_rings(d: str) -> list[np.ndarray]:
    rings, cur = [], []
    for cmd, x, y in re.findall(r"([MLZ])\s*(-?[\d.]+)?,?(-?[\d.]+)?", d):
        if cmd == "M":
            if cur:
                rings.append(np.array(cur))
            cur = [(float(x), float(y))]
        elif cmd == "L":
            cur.append((float(x), float(y)))
        elif cmd == "Z" and cur:
            cur.append(cur[0])
            rings.append(np.array(cur))
            cur = []
    if cur:
        rings.append(np.array(cur))
    return rings


def title(ax, text: str, sub: str | None = None) -> None:
    ax.set_title(text, loc="left", fontsize=13, fontweight="bold", pad=22 if sub else 10)
    if sub:
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")


def hold(ax, x, y, text, **kw) -> None:
    ax.text(x, y, text, bbox=dict(boxstyle="square,pad=0.15", fc=YELLOW, ec="none"), **kw)


def flag(ax, x, y, text, **kw) -> None:
    ax.text(x, y, text, bbox=dict(boxstyle="round,pad=0.32,rounding_size=0.85", fc="none", ec=RED, lw=1.3), **kw)


def map_figure(name: str, png: str, colors: list[str], labels: list[str], heading: str, sub: str, shares: list[str]) -> None:
    shapes = json.loads((DATA / "india_shapes.json").read_text())
    W, H = shapes["width"], shapes["height"]
    c = codes(png)
    rgb = np.ones((*c.shape, 4))
    rgb[..., 3] = 0
    for k, col in enumerate(colors, start=1):
        r, g, b = (int(col[i:i + 2], 16) / 255 for i in (1, 3, 5))
        rgb[c == k] = (r, g, b, 1)
    fig = plt.figure(figsize=(8.2, 7.7))
    ax = fig.add_axes([0.06, 0.04, 0.62, 0.84])
    ax.set_anchor("N")
    ax.imshow(rgb, extent=(0, shapes["image_svg_width"], shapes["image_svg_height"], 0), interpolation="nearest", zorder=1)
    for s in shapes["states"]:
        for ring in path_rings(s["d"]):
            ax.plot(ring[:, 0], ring[:, 1], color=INK, lw=0.45, alpha=0.85, zorder=3)
    for i in range(1, 6):
        ax.axvline(i * W / 6, color=ZONE, lw=0.6, ls=(0, (5, 4)), zorder=2)
    for i in range(1, 7):
        ax.axhline(i * H / 7, color=ZONE, lw=0.6, ls=(0, (5, 4)), zorder=2)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    ax.set_xticks([(i + 0.5) * W / 6 for i in range(6)], [str(i + 1) for i in range(6)])
    ax.set_yticks([(i + 0.5) * H / 7 for i in range(7)], list("ABCDEFG"))
    ax.tick_params(length=0, labelsize=9, top=True, labeltop=True, right=True, labelright=True)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(1.4)
    if name == "fig_india_classes":
        hot = rows("in_hotspots")[:10]
        ax.scatter([float(h["sx"]) for h in hot], [float(h["sy"]) for h in hot], s=26, fc=PAPER, ec=INK, lw=1.1, zorder=4)
    fig.text(0.06, 0.962, heading, fontsize=14, fontweight="bold")
    fig.text(0.06, 0.935, sub, fontsize=9.5, color=INK2)
    handles = [Patch(fc=colors[k], ec=HAIR, label=f"{labels[k]}\n{shares[k]}") for k in range(len(colors) - 1, -1, -1)]
    if name == "fig_india_classes":
        handles.append(Line2D([], [], marker="o", ls="", mfc=PAPER, mec=INK, label="Top 10 hotspots"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.71, 0.84), fontsize=9, labelspacing=1.1, handlelength=2.2)
    fig.text(0.71, 0.06, "Zones: 1 to 6 west to east,\nA to G north to south.\nBoundaries: LGD 2024.\nNot the official Survey of India map.",
             fontsize=8.5, color=INK2, va="bottom")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def fig_ladder(f: dict, tests: list[dict]) -> None:
    t = {r["test"]: r for r in tests}
    W, E, S, R = (t[k] for k in ("Hold out Western Himalaya", "Hold out Eastern Himalaya and Northeast", "Hold out Western Ghats and South", "Events from 2018 onward"))
    items = [
        ("Random folds, hilly (control)", float(f["leaky_hilly_auc"]), None, "control"),
        ("Spatial folds, all of India", float(f["cv_auc"]), float(f["cascade_cv_auc"]), "test"),
        ("Spatial folds, hilly terrain", float(f["hilly_auc"]), float(f["cascade_hilly_auc"]), "test"),
        ("Hold out Western Himalaya", float(W["auc"]), float(W["cascade_auc"]), "test"),
        ("Hold out Eastern Himalaya and NE", float(E["auc"]), float(E["cascade_auc"]), "test"),
        ("Hold out Western Ghats and South", float(S["auc"]), float(S["cascade_auc"]), "test"),
        ("Western Ghats and South, hilly", float(S["hilly_auc"]), None, "test"),
        ("Events from 2018 onward", float(R["auc"]), float(R["cascade_auc"]), "test"),
        ("Hilly, without road distance", float(f["no_road_hilly_auc"]), None, "test"),
        ("NASA new places, all land", float(f["nasa_land_auc"]), None, "test"),
        ("NASA new places, hilly", float(f["nasa_hilly_auc"]), None, "test"),
        ("NASA hilly, without road distance", float(f["nasa_no_road_hilly_auc"]), None, "test"),
        ("Shuffled labels (control)", float(f["perm_mean"]), None, "control"),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    fig.subplots_adjust(left=0.33, right=0.86, top=0.86, bottom=0.11)
    n = len(items)
    for i, (label, v, c, kind) in enumerate(items):
        y = n - 1 - i
        ax.axhline(y - 0.5, color=HAIR, lw=0.6)
        if c is not None:
            ax.scatter(c, y, marker="D", s=34, fc=PAPER, ec=INK, lw=1.1, zorder=3)
        ax.scatter(v, y, s=52, fc=PAPER if kind == "control" else INK, ec=INK, lw=1.4, zorder=4)
        txt = f"{v:.3f}"
        if kind == "control":
            ax.text(1.065, y, txt, va="center", ha="right", fontsize=9.5, fontweight="bold")
        elif v < 0.85:
            flag(ax, 1.065, y, txt, va="center", ha="right", fontsize=9.5, fontweight="bold")
        else:
            hold(ax, 1.065, y, txt, va="center", ha="right", fontsize=9.5, fontweight="bold")
    ax.axvline(0.5, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.axvline(0.85, color=RED, lw=1, ls=(0, (1, 2)))
    ax.set_yticks(range(n), [it[0] for it in items][::-1], fontsize=9.5, color=INK)
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="x", color=HAIR, lw=0.6)
    ax.spines["left"].set_visible(False)
    title(ax, "Validation ladder", "Harder tests are lower. AUC 0.5 is a random guess. The dotted red line is 0.85.")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="Stacked ensemble (the map)"),
                       Line2D([], [], marker="D", ls="", mfc=PAPER, mec=INK, label="Cascade network alone"),
                       Line2D([], [], marker="o", ls="", mfc=PAPER, mec=INK, label="Control test")],
              loc="upper left", bbox_to_anchor=(-0.48, -0.06), ncol=3, fontsize=9)
    fig.savefig(OUT / "fig_validation_ladder.png", dpi=200)
    plt.close(fig)


def fig_states(states: list[dict]) -> None:
    top = sorted(states, key=lambda r: int(r["rank"]))[:15][::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    fig.subplots_adjust(left=0.24, right=0.93, top=0.86, bottom=0.12)
    y = np.arange(len(top))
    ax.barh(y, [float(r["score"]) for r in top], height=0.62, color=BAR, label="All 24 variables")
    ax.scatter([float(r["score_no_road"]) for r in top], y, marker="|", s=170, color=INK, lw=2.2, zorder=3, label="Without road distance")
    for yi, r in zip(y, top):
        ax.text(max(float(r["score"]), float(r["score_no_road"])) + 0.008, yi, f"{float(r['score']):.3f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [f"{r['rank']}  {r['state']}" for r in top], fontsize=9.5, color=INK)
    ax.set_xlim(0, 0.68)
    ax.set_xlabel("Mean score of all land in the state", fontsize=9, color=INK2)
    ax.grid(axis="x", color=HAIR, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    title(ax, "Most prone states", "Top 15 of 36 states and union territories. The tick is the score without road distance.")
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(OUT / "fig_states.png", dpi=200)
    plt.close(fig)


def paired(name: str, labels: list[str], a: list[float], b: list[float], la: str, lb: str, heading: str, sub: str, xmax: float, fmt_b) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    fig.subplots_adjust(left=0.24, right=0.9, top=0.81, bottom=0.2)
    y = np.arange(len(labels))[::-1]
    ax.barh(y + 0.17, a, height=0.32, color=BAR2, ec=INK, lw=0.6, label=la)
    ax.barh(y - 0.17, b, height=0.32, color=BAR, label=lb)
    for yi, va, vb in zip(y, a, b):
        ax.text(va + 0.008, yi + 0.17, f"{va:.1%}", va="center", fontsize=8.5, color=INK2)
        ax.text(vb + 0.008, yi - 0.17, fmt_b(vb), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, labels, fontsize=9.5, color=INK)
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=HAIR, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    title(ax, heading, sub)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.1), ncol=2, fontsize=9)
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def fig_shap(shap: list[dict]) -> None:
    top = shap[:12][::-1]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    fig.subplots_adjust(left=0.3, right=0.93, top=0.84, bottom=0.12)
    y = np.arange(len(top))
    v = [float(r["mean_abs_shap"]) for r in top]
    ax.barh(y, v, height=0.62, color=INK)
    for yi, vi in zip(y, v):
        ax.text(vi + 0.02, yi, f"{vi:.2f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [r["feature"] for r in top], fontsize=9.5, color=INK)
    ax.set_xlabel("Mean absolute SHAP value (log-odds)", fontsize=9, color=INK2)
    ax.grid(axis="x", color=HAIR, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    title(ax, "What drives the score", "LightGBM, the 12 strongest of the 24 variables.")
    fig.savefig(OUT / "fig_shap.png", dpi=200)
    plt.close(fig)


def fig_models(board: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    fig.subplots_adjust(left=0.26, right=0.86, top=0.81, bottom=0.24)
    board = board[::-1]
    y = np.arange(len(board))
    for yi, r in zip(y, board):
        a, h = float(r["cv_auc"]), float(r["hilly_auc"])
        ax.plot([h, a], [yi, yi], color=INK2, lw=1, zorder=2)
        ax.scatter(a, yi, s=46, color=INK, zorder=3)
        ax.scatter(h, yi, s=46, fc=PAPER, ec=INK, lw=1.3, zorder=3)
        label = f"{a:.3f} / {h:.3f}"
        if r["selected"] == "True":
            hold(ax, 1.005, yi, label, va="center", fontsize=9)
        else:
            ax.text(1.005, yi, label, va="center", fontsize=9, color=INK2)
    ax.set_yticks(y, [r["label"] for r in board], fontsize=9.5, color=INK)
    ax.set_xlim(0.45, 1.0)
    ax.grid(axis="x", color=HAIR, lw=0.6)
    ax.spines["left"].set_visible(False)
    title(ax, "Model comparison", "Mean of 5 spatial folds. The stacked ensemble makes the map.")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="AUC, all of India"),
                       Line2D([], [], marker="o", ls="", mfc=PAPER, mec=INK, label="AUC, hilly terrain")], loc="upper left", bbox_to_anchor=(-0.02, -0.12), ncol=2, fontsize=9)
    fig.savefig(OUT / "fig_models.png", dpi=200)
    plt.close(fig)


def fig_cascade(f: dict) -> None:
    n0, n1, n2 = int(f["cascade_inputs"]), int(f["cascade_h1"]), int(f["cascade_h2"])
    w1, w2, w3 = n1 * (n0 + 1), n2 * (n0 + n1 + 1), n0 + n1 + n2 + 1
    fig, ax = plt.subplots(figsize=(8.2, 4.1))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.02)
    ax.set_xlim(0, 660)
    ax.set_ylim(330, 0)
    ax.axis("off")

    def box(x, y, w, h, a, b):
        ax.add_patch(Rectangle((x, y), w, h, fc=PAPER, ec=INK, lw=1.1, zorder=3))
        ax.text(x + w / 2, y + h / 2 - 8, a, ha="center", va="center", fontsize=10, fontweight="bold", zorder=4)
        ax.text(x + w / 2, y + h / 2 + 10, b, ha="center", va="center", fontsize=9, color=INK2, zorder=4)

    def route(pts):
        xs, ys = zip(*pts)
        ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=INK, lw=1.1, zorder=2)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=10, color=INK, lw=1.1, zorder=2))

    box(20, 70, 120, 190, f"{n0} inputs", "23 + 7 lithology")
    box(215, 105, 110, 120, f"{n1} tanh", f"{w1} weights")
    box(395, 125, 100, 80, f"{n2} tanh", f"{w2} weights")
    box(560, 140, 80, 50, "1 output", f"{w3} weights")
    route([(140, 165), (215, 165)])
    route([(325, 165), (395, 165)])
    route([(495, 165), (560, 165)])
    route([(80, 70), (80, 40), (445, 40), (445, 125)])
    route([(60, 260), (60, 300), (600, 300), (600, 190)])
    route([(270, 225), (270, 280), (580, 280), (580, 190)])
    route([(110, 70), (110, 54), (620, 54), (620, 140)])
    ax.text(300, 33, "inputs also feed layer 2", ha="center", fontsize=8.5, color=INK2)
    ax.text(340, 318, "inputs and layer 1 also feed the output", ha="center", fontsize=8.5, color=INK2)
    fig.text(0.02, 0.93, f"Cascade-forward network: {int(f['cascade_parameters'])} weights, {f['cascade_seeds']} seeds averaged",
             fontsize=13, fontweight="bold")
    fig.savefig(OUT / "fig_cascade.png", dpi=200)
    plt.close(fig)


def main() -> None:
    setup_fonts()
    OUT.mkdir(parents=True, exist_ok=True)
    f = rows("in_facts")[0]
    classes = rows("in_classes")
    agree = rows("in_agreement")
    map_figure("fig_india_classes", "india_risk.png", CLASS_RGB, CLASS_NAMES, "Landslide susceptibility of India",
               "450 m cells in 5 classes, fixed shares of land. Stacked ensemble of 4 models.",
               [f"{float(r['area_share']):.0%} of land, {float(r['landslide_share_oof']):.1%} of slides" for r in classes])
    map_figure("fig_india_agreement", "india_votes.png", VOTE_RGB, VOTE_NAMES, "Where the 4 base models agree",
               "Count of base models that put the 450 m cell in their own top 15% of land. 1 to 3 is contested.",
               [f"{float(r['land_share']):.1%} of land" for r in agree])
    fig_ladder(f, rows("in_tests"))
    fig_states(rows("in_states"))
    paired("fig_classes", [r["class"] for r in classes][::-1], [float(r["area_share"]) for r in classes][::-1],
           [float(r["landslide_share_oof"]) for r in classes][::-1], "Share of land", "Share of GSI landslide cells (out of fold)",
           "Area and landslides in each class", "The very high class is 5% of the land and holds most landslide cells.", 1.0,
           lambda v: f"{v:.2%}" if v < 0.01 else f"{v:.1%}")
    paired("fig_agreement", [VOTE_NAMES[int(r["votes"])] for r in agree][::-1], [float(r["land_share"]) for r in agree][::-1],
           [float(r["oof_landslide_share"]) for r in agree][::-1], "Share of land", "Landslide share of held-out samples",
           "Model agreement against held-out landslides", "More votes means more landslides. Contested cells (1 to 3 votes) sit between.", 0.9,
           lambda v: f"{v:.2%}" if v < 0.01 else f"{v:.1%}")
    fig_shap(rows("in_shap"))
    fig_models(rows("in_leaderboard"))
    fig_cascade(f)
    for p in sorted(OUT.glob("fig_*.png")):
        print(p.relative_to(ROOT.parent), f"{p.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
