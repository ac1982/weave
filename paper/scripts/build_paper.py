#!/usr/bin/env python3
"""Build the English paper using Pandoc and Chromium."""
import os
import re
import tempfile
import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
MD = PAPER_DIR / "paper.md"
HTML = PAPER_DIR / "index.html"
PDF = PAPER_DIR / "paper.pdf"

CSS = """
<style>
@page { size:A4; margin:16mm 17mm 17mm; @bottom-center {content:counter(page); font:9pt sans-serif; color:#657685} }
body {max-width:800px;margin:auto;padding:4%;font:18px/1.5 "Liberation Serif",serif;color:#192833}
h1,h2,h3,h4 {font-family:"Liberation Sans",sans-serif;line-height:1.16;break-after:avoid}
h1 {font-size:2em;margin:0 0 .3em}
h4 {font-size:1.14em;color:#446579;margin:.4em 0}
h2 {font-size:1.36em;color:#14556b;border-bottom:1px solid #bdd2da;padding-bottom:4px;margin:1em 0 .4em}
h3 {font-size:1.13em;margin:.95em 0 .35em}
p {margin:.55em 0}
a {color:#12668a;text-decoration:none}
img {display:block;max-width:100%;margin:auto}
table {border-collapse:collapse;width:100%;font: .84em/1.25 "Liberation Sans",sans-serif}
td,th {padding:4px;border-bottom:1px solid #dbe4e8}
th {background:#e9f3f5;text-align:left}
code {font-size:.86em;overflow-wrap:anywhere}
p:has(>em:only-child) {font-size:.91em;color:#354d5e}
p:has(>em:only-child) em {font-style:normal}
@media print {
body {padding:0;max-width:none;font-size:10.6pt;line-height:1.25}
h2[id^="1-"],h2[id^="2-"],h2[id^="3-"],h3[id^="13-"],h3[id^="34-"],h2[id^="appendix-"],h3[id="closed-loop-tracking"] {break-before:page;margin-top:0}
table {font-size:8.2pt}
td,th {padding:3px 4px}
img {max-height:57mm}
img[src*="fig4"] {max-height:93mm}
img[src*="cortex"] {max-height:50mm}
}
</style>
"""

body = subprocess.check_output(
    ["pandoc", str(MD), "-f", "gfm+tex_math_dollars", "-t", "html5", "--mathml"],
    text=True,
)
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Can Intelligence Emerge from Structured Complexity Through Experience? — PulseWeave Lab</title>
{CSS}
</head>
<body>
{body}
</body>
</html>
"""
HTML.write_text(html, encoding="utf-8")

# The working HTML keeps repository navigation. PDF readers must never
# receive local paths, including ones resolved from relative Markdown links.
def print_link(match):
    href = match.group(1)
    if href.startswith(("https://", "mailto:", "#")):
        return match.group(0)
    return match.group(2)

print_html = re.sub(r'<a\b[^>]*?\bhref="([^"]*)"[^>]*>(.*?)</a>', print_link, html, flags=re.S)
with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=PAPER_DIR, suffix=".html") as page:
    page.write(print_html)
    page.flush()
    print_path = Path(page.name)
    subprocess.run(
        [
            os.environ.get("CHROME_BIN", "chromium-browser"),
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF}",
            print_path.as_uri(),
        ],
        check=True,
    )
print("Built:", PDF, PDF.stat().st_size, "bytes")
