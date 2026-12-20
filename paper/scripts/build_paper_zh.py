#!/usr/bin/env python3
"""将中文论文 paper_zh.md 编译为排版精美的 index_zh.html 与 paper_zh.pdf。"""
import os
import re
import tempfile
import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
MD = PAPER_DIR / "paper_zh.md"
HTML = PAPER_DIR / "index_zh.html"
PDF = PAPER_DIR / "paper_zh.pdf"

CSS = """
<style>
  :root {
    --ink: #1a1d21;
    --muted: #555c66;
    --accent: #c84b00;
    --blue: #0066a4;
    --border: #dfe3e8;
    --bg-soft: #f7f9fb;
  }
  @page { size: A4; margin: 16mm 16mm 17mm 16mm;
    @bottom-left { content: "PulseWeave Lab   /   Weave"; font: 8pt sans-serif; color: #607487; }
    @bottom-right { content: counter(page) "   /   " counter(pages); font: 8pt sans-serif; color: #607487; }
  }
  * { box-sizing: border-box; }
  body {
    font-family: "Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei", sans-serif;
    color: var(--ink);
    background: #ffffff;
    line-height: 1.66;
    font-size: 10.0pt;
    max-width: 830px;
    margin: 0 auto;
    padding: 30px 26px 60px 26px;
  }
  h1 {
    font-size: 19pt;
    line-height: 1.3;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 8px 0;
  }
  h2 {
    font-size: 13pt;
    font-weight: 700;
    color: #0f172a;
    margin: 22px 0 8px 0;
    padding-bottom: 4px;
    border-bottom: 1.6px solid var(--border);
    page-break-after: avoid;
  }
  h3 {
    font-size: 10.8pt;
    font-weight: 700;
    color: #1e293b;
    margin: 14px 0 6px 0;
    page-break-after: avoid;
  }
  h4 {
    font-size: 10pt;
    font-weight: 700;
    color: #334155;
    margin: 10px 0 4px 0;
    page-break-after: avoid;
  }
  p { margin: 0 0 8.5px 0; text-align: justify; }
  ul, ol { margin: 0 0 9px 0; padding-left: 22px; }
  li { margin-bottom: 4px; }
  a { color: var(--blue); text-decoration: none; }
  code {
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 0.86em;
    background: var(--bg-soft);
    padding: 1px 4px;
    border-radius: 3px;
    color: #1e293b;
  }
  hr { border: 0; border-top: 1px solid var(--border); margin: 12px 0; }
  img {
    display: block;
    max-width: 100%;
    height: auto;
    margin: 10px auto 5px auto;
    page-break-inside: avoid;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 6px 0;
    font-size: 8.3pt;
    line-height: 1.45;
  }
  thead { display: table-header-group; }
  tr { page-break-inside: avoid; }
  thead th {
    background: var(--bg-soft);
    border-top: 2px solid #222;
    border-bottom: 1px solid #444;
    padding: 5px 6px;
    text-align: left;
    font-weight: 700;
  }
  tbody td {
    border-bottom: 1px solid #e6eaef;
    padding: 4.5px 6px;
    vertical-align: top;
  }
  tbody tr:last-child td { border-bottom: 1.5px solid #222; }
  @media print {
    h1 ~ p:not(h2[id^="第"] ~ p) { font-size: 10.35pt; line-height: 1.65; margin-bottom: 10px; }
    h1 + h4 + p:has(a[href^="mailto:"]) { font-size: 8.8pt; }
    h2[id^="第"] ~ p:not(.appendix ~ p) { font-size: 9.8pt; line-height: 1.64; margin-bottom: 8px; }
    h2[id^="第"] ~ p:has(> em:only-child) { font-size: 8.6pt; line-height: 1.48; color: #405569; }
    h2[id^="第"] ~ p:has(> em:only-child) em { font-style: normal; }
    body { padding: 0; max-width: none; font-size: 9.3pt; line-height: 1.51; }
    h1 { font-size: 19pt; margin-top: 5mm; }
    h2.appendix { break-before: page; }
    h3[id^="13-"], h3[id^="34-"], h2[id^="第"], h3[id="闭环追踪"] { break-before: page; }
    img[src*="cortex_flow"] { max-height: 47mm; }
    img[src*="fig1_"], img[src*="fig2_"], img[src*="fig3_"] { max-height: 58mm; }
    img[src*="fig4_"] { max-height: 95mm; }
    th, td { padding: 3px 4px !important; }
    p:has(img) { break-after: avoid; }
    img { break-after: avoid; }
    table { font-size: 7.7pt; }
    p { margin-bottom: 6px; }
    p { orphans: 2; widows: 2; }
    h2 { font-size: 13pt; }
  }
</style>
"""

body = subprocess.check_output(
    ["pandoc", str(MD), "-f", "gfm+tex_math_dollars", "-t", "html5", "--mathml"],
    text=True,
)
body = body.replace('<h2 id="附录', '<h2 class="appendix" id="附录')
html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>如果智能是某种复杂度在环境刺激下的涌现？ — PulseWeave Lab (2026)</title>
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
