"""Builds the bench13 stage-1 Kaggle notebook (PROTOCOL.md, bench13 addendum, 2026-12-05; NEXT_PLAN.md ideas 1 and 3).
One-pass TinyStories LM only, seed 0, --holdout: a go / no-go before any confirmation is built.
  GaussW family on the A2 base (prenorm): z-statistics {tensor, row} x {std, MAD} x tau {1, 2} x lr {2e-3, 4e-3, 8e-3} = 24
  A2 + B (prenorm + factored), lr {2e-3, 4e-3, 8e-3}                                                              =  3
  AdamW, equal budget: lr {2e-3, 4e-3, 8e-3, 1.6e-2} x wd {0.03, 0.1, 0.3} x beta2 {0.95, 0.99}                   = 24
python3 make_bench13.py [account=mirfan899]"""
import json, os, sys
from make_bench12 import COMMON, RUN, balance, code, fmt, repo, root

ACCOUNT = sys.argv[1] if len(sys.argv) > 1 else "mirfan899"
SLUG, T, EST = "gaussw-bench13-lm", "lm", 650
A2 = "--norm row --no_gauss_bias --normalize --prenorm"
STATS = {"tstd": "", "rstd": " --per_row", "tmad": " --dispersion mad", "rmad": " --per_row --dispersion mad"}
GW_LRS, AW_LRS = (2e-3, 4e-3, 8e-3), (2e-3, 4e-3, 8e-3, 1.6e-2)
gw = lambda lr, tau, extra: f"{COMMON[T]} --opt gaussw --seed 0 --holdout --lr {fmt(lr)} --wd 0.1 --beta2 0.95 --tau {fmt(tau)} {A2}{extra}"
runs = [(f"lm_A2{k}_tau{tau:g}_lr{lr:g}_s0", gw(lr, tau, x), EST * (1.5 if "mad" in k else 1)) for k, x in STATS.items() for tau in (1.0, 2.0) for lr in GW_LRS]
runs += [(f"lm_A2B_lr{lr:g}_s0", gw(lr, 1.0, " --factored"), EST) for lr in GW_LRS]
runs += [(f"lm_adamw_wd{wd:g}_b{b2:g}_lr{lr:g}_s0", f"{COMMON[T]} --opt adamw --seed 0 --holdout --lr {fmt(lr)} --wd {fmt(wd)} --beta2 {fmt(b2)}", EST)
         for wd in (0.03, 0.1, 0.3) for b2 in (0.95, 0.99) for lr in AW_LRS]
assert len(runs) == 51 and len({r[0] for r in runs}) == 51
q, load = balance(runs)
cells = [code("import urllib.request; urllib.request.urlopen('https://huggingface.co', timeout=20); print('internet ok')"),
         code("import os; os.makedirs('/kaggle/working/gaussw',exist_ok=True); os.makedirs('/kaggle/working/tests',exist_ok=True); os.chdir('/kaggle/working')")]
for rel in ["gaussw/__init__.py", "gaussw/optimizer.py", "bench.py", "tests/test_gaussw.py"]:
    cells.append(code(f"%%writefile {rel}\n" + open(f"{repo}/{rel}", encoding="utf-8").read()))
cells.append(code("import subprocess; r = subprocess.run('python -m pytest -q tests', shell=True, capture_output=True, text=True); print(r.stdout[-800:], r.stderr[-800:]); assert r.returncode == 0, 'self-checks failed'"))
cells.append(code("import bench; bench.tinystories(4000 * 64 * 256 + 1 + bench.TS_TUNE); import os; print({f: os.path.getsize(f) for f in ('tinystories_train.txt', 'tinystories_val.txt')})"))
cells.append(code(RUN))
cells.append(code("# bench13 stage 1: seed 0, --holdout (PROTOCOL.md bench13)\nQ1 = " + json.dumps(q, indent=1) + "\ntwo_queues(Q1)"))
cells.append(code('''import glob, json
rows = sorted((json.load(open(f)).get("tune_loss", float("inf")), os.path.basename(f)[:-5]) for f in glob.glob(f"{W}/lm_*_s0.json"))
for x, n in rows: print(f"{x:.4f}  {n}")'''))
cells.append(code("!rm -rf data w0 w1 tinystories_*.txt; ls *.json | wc -l"))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
out = f"{root}/{SLUG}"; os.makedirs(out, exist_ok=True)
json.dump(nb, open(f"{out}/{SLUG}.ipynb", "w"))
json.dump({"id": f"{ACCOUNT}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": "true", "enable_gpu": "true", "enable_internet": "true", "dataset_sources": [], "competition_sources": [],
           "kernel_sources": [], "model_sources": []}, open(f"{out}/kernel-metadata.json", "w"), indent=1)
print(f"{SLUG}: {len(runs)} runs; {sum(r[-1] for r in runs) / 3600:.1f} T4-GPU-h; wall ~{load / 3600 + 0.3:.1f} h on 2xT4")
