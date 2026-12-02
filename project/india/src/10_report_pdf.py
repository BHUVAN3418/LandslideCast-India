"""Turn a Markdown report into a self-contained HTML file and an A4 PDF, in the dashboard style (DESIGN.md).

Usage:  python india/src/10_report_pdf.py [report.md ...]
        Default: reports/india/LandslideCast_India_Report.md
Needs:  Microsoft Edge (headless print to PDF). No Python packages beyond the standard library.
Writes: <report>.html and <report>.pdf next to each Markdown file.

The converter covers what the project reports use: # headings, paragraphs, pipe tables,
numbered and bullet lists, images on their own line, **bold** and `code`.
"""
from __future__ import annotations

import base64
import html
import mimetypes
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EDGE = [Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"), Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe")]

CSS = """
@page{size:A4;margin:18mm 17mm 20mm}
html{background:#f3f4f0}
body{margin:0 auto;max-width:176mm;color:#1b222b;font:400 10.5pt/1.5 Bahnschrift,"DIN Alternate","Segoe UI",sans-serif;
  font-variant-numeric:tabular-nums;-webkit-print-color-adjust:exact;print-color-adjust:exact}
h1{font:600 condensed 22pt/1.12 "Bahnschrift Condensed",Bahnschrift,sans-serif;margin:0 0 6mm;padding:0 0 4mm;border-bottom:1.5px solid #1b222b;text-wrap:balance}
h2{font:600 condensed 15pt/1.2 "Bahnschrift Condensed",Bahnschrift,sans-serif;margin:8mm 0 2.5mm;break-after:avoid}
h3{font:600 10.5pt/1.3 Bahnschrift,sans-serif;text-transform:uppercase;letter-spacing:.08em;margin:6mm 0 2mm;padding-bottom:1.2mm;border-bottom:1px solid rgba(27,34,43,.6);break-after:avoid}
p{margin:0 0 2.6mm}
ol,ul{margin:0 0 3mm;padding-left:6mm}
li{margin:0 0 1mm}
code{font-family:Consolas,monospace;font-size:9pt;background:#e7e9e3;padding:0 .25em}
strong{font-weight:600}
table{border-collapse:collapse;width:100%;margin:1mm 0 4mm;font-size:9.5pt;break-inside:avoid}
th,td{text-align:left;padding:1.4mm 2mm;border-bottom:1px solid rgba(27,34,43,.15);vertical-align:top}
th{font-weight:600;font-size:8.5pt;text-transform:uppercase;letter-spacing:.06em;color:#56606b;border-bottom:1px solid rgba(27,34,43,.6)}
figure{margin:3mm 0 5mm;break-inside:avoid}
figure img{display:block;width:100%;height:auto;border:1px solid rgba(27,34,43,.15)}
figure.map img{width:82%;margin:0 auto}
figcaption{font-size:9pt;color:#56606b;margin-top:1.5mm}
.foot{margin-top:10mm;padding-top:2mm;border-top:1px solid rgba(27,34,43,.6);font-size:8.5pt;color:#56606b}
"""


def inline(text: str) -> str:
    out = html.escape(text, quote=False)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", out)
    return out


def image(alt: str, src: str, base: Path) -> str:
    path = (base / src).resolve()
    kind = mimetypes.guess_type(path.name)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode()
    cls = ' class="map"' if "india_" in path.name else ""
    return f'<figure{cls}><img src="data:{kind};base64,{data}" alt="{html.escape(alt)}"><figcaption>{inline(alt)}</figcaption></figure>'


def table(lines: list[str]) -> str:
    cells = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    head, body = cells[0], cells[2:]
    th = "".join(f"<th>{inline(c)}</th>" for c in head)
    tr = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


def convert(md: str, base: Path) -> tuple[str, str]:
    lines, out, i, title = md.splitlines(), [], 0, ""
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        m = re.match(r"(#{1,3}) (.*)", ln)
        if m:
            level = len(m.group(1))
            title = title or m.group(2)
            out.append(f"<h{level}>{inline(m.group(2))}</h{level}>")
            i += 1
            continue
        m = re.match(r"!\[(.*)\]\((.*)\)\s*$", ln)
        if m:
            out.append(image(m.group(1), m.group(2), base))
            i += 1
            continue
        if ln.lstrip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(lines[i])
                i += 1
            out.append(table(block))
            continue
        if re.match(r"\s*(\d+\.|[-*]) ", ln):
            ordered = bool(re.match(r"\s*\d+\.", ln))
            items = []
            while i < len(lines) and re.match(r"\s*(\d+\.|[-*]) ", lines[i]):
                items.append(re.sub(r"\s*(\d+\.|[-*]) ", "", lines[i], count=1))
                i += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{inline(t)}</li>" for t in items) + f"</{tag}>")
            continue
        para = []
        while i < len(lines) and lines[i].strip() and not re.match(r"(#{1,3} |!\[|\s*\||\s*(\d+\.|[-*]) )", lines[i]):
            para.append(lines[i].strip())
            i += 1
        out.append(f"<p>{inline(' '.join(para))}</p>")
    return title, "\n".join(out)


def build(md_path: Path) -> None:
    title, body = convert(md_path.read_text(encoding="utf-8"), md_path.parent)
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
            f"<style>{CSS}</style></head><body>{body}"
            '<p class="foot">LandslideCast. MathWorks Challenge Project 228. Built from the Markdown report by india/src/10_report_pdf.py.</p>'
            "</body></html>")
    out_html = md_path.with_suffix(".html")
    out_html.write_text(page, encoding="utf-8")
    print(out_html.relative_to(ROOT), f"{out_html.stat().st_size / 1e6:.1f} MB")
    edge = next((e for e in EDGE if e.exists()), None)
    if edge is None:
        print("Microsoft Edge not found. Open", out_html, "in a browser and print it to PDF.")
        return
    out_pdf = md_path.with_suffix(".pdf")
    profile = ROOT / ".edge-print-profile"
    subprocess.run([str(edge), "--headless=new", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf}", out_html.as_uri()], check=True, capture_output=True, timeout=180)
    print(out_pdf.relative_to(ROOT), f"{out_pdf.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    paths = [Path(a).resolve() for a in sys.argv[1:]] or [ROOT.parent / "reports" / "india" / "LandslideCast_India_Report.md"]
    for p in paths:
        build(p)


if __name__ == "__main__":
    main()
