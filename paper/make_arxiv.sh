#!/bin/sh
# Builds the arXiv upload: arxiv-source/ (flat: main.tex + main.bbl + what it uses) -> arxiv-source.zip, and
# arxiv-preview.pdf compiled from exactly those files. Named author, "Preprint" header; main.tex itself stays the
# anonymous ICLR version. Usage (on the VPS): sh make_arxiv.sh
set -e
cd "$(dirname "$0")"
python3 make_results.py >/dev/null
D=arxiv-source
rm -rf $D arxiv-source.zip; mkdir -p $D
cp results.tex references.bib fancyhdr.sty natbib.sty iclr2027_conference.sty iclr2027_conference.bst $D/
python3 - <<'PY'
s = open("main.tex").read()
for old, new in [
    ("\\author{Anonymous authors\\\\Paper under double-blind review}",
     "\\author{Muhammad Irfan \\\\\nIndependent Researcher \\\\\n\\texttt{virtuoso.irfan@gmail.com} \\\\\nCode: \\url{https://github.com/mirfan899/gaussw-optimizer}}\n\\iclrfinalcopy"),
    ("\\maketitle", "\\maketitle\n\\lhead{Preprint} % the style sets the conference header inside \\maketitle"),
    ("\\usepackage{hyperref}",
     "\\usepackage[colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black,urlcolor=blue!60!black]{hyperref}"),
    ("(\\texttt{PROTOCOL.md} in the code repository)",
     "(\\href{https://github.com/mirfan899/gaussw-optimizer/blob/main/PROTOCOL.md}{\\texttt{PROTOCOL.md}} in the code repository)"),
]:
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
open("arxiv-source/main.tex", "w").write(s)
PY
cd $D
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pdfinfo main.pdf | grep Pages
cp main.pdf ../arxiv-preview.pdf
rm -f main.pdf *.log *.aux *.out *.blg *.fls *.fdb_latexmk   # main.bbl stays: arXiv wants it
cd ..
(cd $D && zip -qr ../arxiv-source.zip .)   # files at the zip root: arXiv compiles from there
echo "wrote paper/$D, paper/arxiv-source.zip and paper/arxiv-preview.pdf"
