"""Export the built English HTML with embedded figures and portable links."""
import base64
import mimetypes
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parents[1]
html = (root/'index.html').read_text(encoding='utf-8')

def embed(match):
    path = root / match[1]
    data = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'src="data:{mimetypes.guess_type(path)[0]};base64,{data}"'

html = re.sub(r'<a\b[^>]*?\bhref="(?!https://|mailto:|#)[^"]*"[^>]*>(.*?)</a>', r'\1', html, flags=re.S)
html = re.sub(r'src="(figures/[^"]+)"', embed, html)
if re.search(r'(?:href|src)="(?!https://|mailto:|#|data:)', html):
    raise ValueError('Unresolved local link')
Path(sys.argv[1]).write_text(html, encoding='utf-8')
