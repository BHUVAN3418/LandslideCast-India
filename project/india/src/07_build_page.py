"""Build the offline India dashboard and the page text for the published dashboard.

Usage:  python 07_build_page.py                         offline copy only
        python 07_build_page.py --image-url /_blob/<id> --votes-url /_blob/<id>  also write store_index.json for the published page
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASH = ROOT / "dashboard"
DATA = DASH / "data"
OREGON_FACTS = ROOT.parent / "oregon" / "dashboard" / "data" / "facts.csv"
SOURCES = ["in_facts", "in_classes", "in_districts", "in_states", "in_hotspots", "in_leaderboard", "in_tests", "in_ablation", "in_shap", "in_agreement"]

TOKENS = """
:root{--color-fg:#1b222b;--color-fg-muted:#56606b;--color-bg:#dfe1db;--color-panel:#f3f4f0;--color-border-line:#1b222b}
@media (prefers-color-scheme: dark){:root:not([data-lc-theme="light"]){--color-fg:#e7e8e2;--color-fg-muted:#a3aab2;--color-bg:#0e1115;--color-panel:#14181d;--color-border-line:#e7e8e2}}
:root[data-lc-theme="dark"]{--color-fg:#e7e8e2;--color-fg-muted:#a3aab2;--color-bg:#0e1115;--color-panel:#14181d;--color-border-line:#e7e8e2}
html,body{margin:0;background:var(--color-bg);color:var(--color-fg)}
html{scrollbar-color:var(--color-fg-muted) var(--color-bg)}
#dash-root{max-width:1760px;margin:0 auto;padding:20px 20px 32px}
.lc-foot{margin:14px 4px 0;font:400 13px/1.4 Bahnschrift,"Segoe UI",system-ui,sans-serif;color:var(--color-fg-muted)}
"""

STUB = """
window.dash = (function () {
  const D = window.__D, draws = new Map();
  let ready = false;
  const colors = ['#1b222b', '#8a3712', '#4f7fb0'];
  function data(id) {
    if (!(id in D)) return { status: 'missing', data: [] };
    const v = D[id];
    return { status: 'ok', data: v, columns: Array.isArray(v) && v[0] ? Object.keys(v[0]) : [] };
  }
  function run(name) {
    const spec = draws.get(name);
    if (!spec) return;
    document.querySelectorAll('[data-draw="' + name + '"]').forEach((el) => {
      try {
        if (typeof spec === 'function') { spec(el); return; }
        if (!el.__made) { el.replaceChildren(); el.__made = spec.mount ? spec.mount(el) : true; }
        if (spec.update) spec.update(el, el.__made);
      } catch (e) { console.error(e); (window.__errs = window.__errs || []).push(name + ': ' + e.message); }
    });
  }
  function draw(name, fn) { if (fn === undefined) { run(name); return; } draws.set(name, fn); if (ready) run(name); }
  let timer = null;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(() => draws.forEach((s, n) => { if (typeof s === 'function') run(n); }), 150); });
  return { data, draw, colors, onData: (fn) => fn(), setLink() {}, params: () => ({}), setParams() {}, resetParams() {}, refresh() {},
           _start() { ready = true; draws.forEach((_, n) => run(n)); } };
})();
window.addEventListener('error', (e) => { (window.__errs = window.__errs || []).push(e.message); });
"""


def rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-url", default="")
    parser.add_argument("--votes-url", default="")
    args = parser.parse_args()
    page = (DASH / "page.html").read_text(encoding="utf-8")
    data = {name: rows(DATA / f"{name}.csv") for name in SOURCES}
    data["facts"] = rows(OREGON_FACTS)
    data["in_shapes"] = json.loads((DATA / "india_shapes.json").read_text())
    image = "data:image/png;base64," + base64.b64encode((DATA / "india_risk.png").read_bytes()).decode()
    votes = "data:image/png;base64," + base64.b64encode((DATA / "india_votes.png").read_bytes()).decode()
    d3 = (DASH / "vendor" / "d3.min.js").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            "<title>LandslideCast India</title><style>" + TOKENS + "</style>"
            "<script>" + d3 + "</script><script>window.__D=" + payload + ";window.LC_RISK_IMG=" + json.dumps(image) + ";window.LC_VOTES_IMG=" + json.dumps(votes) + ";" + STUB + "</script>"
            "</head><body><div id=\"dash-root\">" + page +
            "<p class=\"lc-foot\">Offline copy of the LandslideCast India dashboard. Data: GSI, NASA, Copernicus, ESA WorldCover, CHIRPS, LGD, India-WRIS, PMGSY, MoRTH, BIS, GEM, NRSC.</p>"
            "</div><script>dash._start();</script></body></html>")
    out = DASH / "LandslideCast_India.html"
    out.write_text(html, encoding="utf-8")
    print("offline page", out, f"{out.stat().st_size / 1e6:.2f} MB")
    if args.image_url:
        store = page.replace("'__RISK_IMG__'", json.dumps(args.image_url).replace('"', "'"))
        store = store.replace("'__VOTES_IMG__'", json.dumps(args.votes_url).replace('"', "'"))
        (DASH / "store_index.json").write_text(json.dumps({"text": store}), encoding="utf-8")
        print("store page", len(store.encode()), "bytes")


if __name__ == "__main__":
    main()
