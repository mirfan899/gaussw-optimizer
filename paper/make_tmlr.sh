#!/bin/sh
# Builds the anonymous TMLR submission: tmlr-source/ -> tmlr-submission.pdf. Official TMLR style (tmlr.sty/tmlr.bst
# from github.com/JmlrOrg/tmlr-style-file), used without options = anonymous. main.tex stays the ICLR version.
set -e
cd "$(dirname "$0")"
python3 make_results.py >/dev/null
D=tmlr-source
rm -rf $D; mkdir -p $D
cp results.tex references.bib fancyhdr.sty natbib.sty tmlr.sty tmlr.bst $D/
python3 - <<'PY'
s = open("main.tex").read()
for old, new in [
    ("\\usepackage{iclr2027_conference,times}", "\\usepackage{tmlr}"),
    ("\\author{Anonymous authors\\\\Paper under double-blind review}", "\\author{\\name Anonymous authors}"),
    ("\\bibliographystyle{iclr2027_conference}", "\\bibliographystyle{tmlr}"),
    ("(\\texttt{PROTOCOL.md} in the code repository)", "(a protocol file, released with the code after review)"),
]:
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
open("tmlr-source/main.tex", "w").write(s)
PY
cd $D
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
cp main.pdf ../tmlr-submission.pdf; pdfinfo main.pdf | grep Pages
