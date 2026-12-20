"""Generate and compile the submission using Pandoc 3, librsvg and pdfLaTeX."""
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import shutil
import subprocess
import zipfile

root = Path(__file__).resolve().parents[1]
md = (root / 'paper.md').read_text()
title = md.splitlines()[0][2:]
md = re.sub(r'\[([^]]+)\]\(\.\./[^)]+\)', r'\1', md)
md = md.replace('−', '$-$')
body = subprocess.check_output(['pandoc','-f','gfm+tex_math_dollars','-t','latex','--wrap=none'],
                               text=True, input=md)
body = body[body.index(r'\textbf{Alex'):]
body = body.replace(r'\subsection{',r'\section*{').replace(r'\subsubsection{',r'\subsection*{')
body = re.sub(r'\\label\{[^}]+\}', '', body)
body = re.sub(r'(?m)^(\\(?:sub)?section\*\{(?:[123] |1\.3 |3\.4 |Appendix |Closed-loop tracking))',r'\\clearpage\n\1',body)
body = re.sub(r'(?m)^\\pandocbounded.*?figures/(fig\d\.png|cortex\.svg).*$',r'\\par\\noindent\\makebox[\\linewidth]{\\includegraphics[width=\\linewidth,height=59mm,keepaspectratio]{figures/\1}}\\par',body)
body = body.replace('cortex.svg','cortex.png').replace('59mm,keepaspectratio]{figures/fig4','96mm,keepaspectratio]{figures/fig4')
body = body.replace(r'\begin{longtable}[]{@{}ll@{}}',r'\begin{longtable}[]{@{}p{.31\linewidth}p{.65\linewidth}@{}}')
body = body.replace(r'\begin{longtable}',r'\begingroup\footnotesize\begin{longtable}').replace(r'\end{longtable}',r'\end{longtable}\endgroup')
body = re.sub(r'(?m)^\\emph\{(.*)\}$',r'{\\small \\emph{\1}\\par}',body)
tex = r"""% Compile twice with pdflatex
\documentclass[10pt,a4paper]{article}
\usepackage[margin=19mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,graphicx,amsmath,amssymb,booktabs,longtable,array}
\usepackage[hidelinks]{hyperref}
\hypersetup{pdftitle={TITLE},pdfauthor={Alex Chiang}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\tabcolsep}{4pt}
\setlength{\emergencystretch}{3em}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\raggedbottom
\begin{document}
{\LARGE\bfseries TITLE\par}
{\large SUBTITLE\par}
""".replace('SUBTITLE',md.splitlines()[2][5:]).replace('TITLE',title) + body + '\n\\end{document}\n'
(root/'paper.tex').write_text(tex)
subprocess.run(['rsvg-convert','-w','2400','-o','figures/cortex.png','figures/cortex.svg'],cwd=root,check=True)
with TemporaryDirectory() as tmp:
    archive = Path(tmp)/'arxiv_bundle.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['paper.tex','figures/cortex.png']+[f'figures/fig{i}.png' for i in range(1,7)]:
            z.write(root/name,name)
    with zipfile.ZipFile(archive) as z:
        z.extractall(tmp)
    for _ in range(2):
        subprocess.run(['pdflatex','-halt-on-error','-interaction=nonstopmode','paper.tex'],cwd=tmp,check=True)
    shutil.copy(archive, root/archive.name)
    shutil.copy(Path(tmp)/'paper.pdf',root/'paper_arxiv.pdf')
