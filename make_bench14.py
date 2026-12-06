"""Builds the three bench14 Kaggle notebooks: the confirmation of bench13's candidate (PROTOCOL.md, bench14, 2026-12-06).
Candidate C = A2 (prenorm) with per-tensor MAD z-scores. Arms at fresh seeds 9-16: AdamW, P (paper GaussW), C and
Cng (C with tau = inf, the only change). Stage 1 (seed 0, --holdout) picks C's lr and extends AdamW's grid edges; the
selection (bench14_select.py) runs inside the notebook; stage 2 scores the test metric once.
python3 make_bench14.py [lm_account gptcifar_account sst2_account]"""
import json, os, sys
from make_bench12 import COMMON, P, RUN, balance, code, fmt, repo, root

ACC = dict(zip(("lm", "gptcifar", "sst2"), sys.argv[1:4] if len(sys.argv) > 3 else ("mirfan899", "anam632", "muzammalhassan1")))
SEEDS = range(9, 17)
CX = "--norm row --no_gauss_bias --normalize --prenorm --dispersion mad"
EST = {"gpt": 500, "cifar": 250, "sst2": 550, "lm": 650}              # s per run on one T4; MAD arms x1.5
# AdamW: bench9 setting per task (results/bench10 configs), LM: bench13's best. Second entry = its grid edge extended once.
AW = {"gpt": [dict(lr=1e-3, wd=3.0, beta2=0.95), dict(lr=1e-3, wd=9.0, beta2=0.95)],
      "cifar": [dict(lr=6e-2, wd=0.05, beta2=0.999), dict(lr=1.2e-1, wd=0.05, beta2=0.999)],
      "sst2": [dict(lr=5e-5, wd=0.03, beta2=0.999), dict(lr=5e-5, wd=0.09, beta2=0.999)],
      "lm": [dict(lr=8e-3, wd=wd, beta2=b2) for wd in (0.3, 1.0) for b2 in (0.99, 0.999)]}
P_LR = {"gpt": 1e-3, "cifar": 1e-2, "sst2": 2e-5, "lm": 2e-3}          # P: bench9 / bench12 selection, not re-tuned
# C's lr grid: A2's bench12 lr x {0.5, 1, 2}; LM: bench13 chose 2e-3 at the lower edge, so the grid is extended downwards
C_LR = {"gpt": (2.5e-4, 5e-4, 1e-3), "cifar": (1e-2, 2e-2, 4e-2), "sst2": (5e-6, 1e-5, 2e-5), "lm": (5e-4, 1e-3, 2e-3)}


def aw(t, a): return f"{COMMON[t]} --opt adamw --seed {{seed}} --holdout --lr {fmt(a['lr'])} --wd {fmt(a['wd'])} --beta2 {fmt(a['beta2'])}"
def gw(t, lr, extra):
    p = P[t]
    return f"{COMMON[t]} --opt gaussw --seed {{seed}} --holdout --lr {fmt(lr)} --wd {fmt(p['wd'])} --beta2 {fmt(p['beta2'])} --tau {fmt(p['tau'])} {extra}"


def plan(tasks):
    """stage-1 candidates {task/method: {run name: args}} and the fixed stage-2 arms {task/P: args}."""
    cands, fixed = {}, {}
    for t in tasks:
        cands[f"{t}/C"] = {f"{t}_C_lr{lr:g}_s0": gw(t, lr, CX) for lr in C_LR[t]}
        cands[f"{t}/adamw"] = {f"{t}_adamw_lr{a['lr']:g}_wd{a['wd']:g}_b{a['beta2']:g}_s0": aw(t, a) for a in AW[t]}
        fixed[f"{t}/P"] = gw(t, P_LR[t], "--norm row")
    return cands, fixed


def cost(t, m): return EST[t] * (1.5 if m in ("C", "Cng") else 1)


def build(slug, tasks, account, prefetch=None):
    cands, fixed = plan(tasks)
    s1 = [(n, a.format(seed=0), cost(*k.split("/"))) for k, c in cands.items() for n, a in c.items()]
    assert len({r[0] for r in s1}) == len(s1)
    q1, h1 = balance(s1)
    s2_cost = sum(cost(t, m) for t in tasks for m in ("adamw", "P", "C", "Cng")) * len(SEEDS)
    cells = [code("import urllib.request; urllib.request.urlopen('https://huggingface.co', timeout=20); print('internet ok')"),
             code("import os; os.makedirs('/kaggle/working/gaussw',exist_ok=True); os.makedirs('/kaggle/working/tests',exist_ok=True); os.chdir('/kaggle/working')")]
    for rel in ["gaussw/__init__.py", "gaussw/optimizer.py", "bench.py", "bench12_select.py", "bench14_select.py", "tests/test_gaussw.py"]:
        cells.append(code(f"%%writefile {rel}\n" + open(f"{repo}/{rel}", encoding="utf-8").read()))
    cells.append(code("import subprocess; r = subprocess.run('python -m pytest -q tests && python bench14_select.py', shell=True, capture_output=True, text=True); print(r.stdout[-800:], r.stderr[-800:]); assert r.returncode == 0, 'self-checks failed'"))
    if prefetch: cells.append(code(prefetch))
    cells.append(code(RUN))
    cells.append(code(f"# {slug} stage 1: seed 0, --holdout (selection on the held-out metric only; PROTOCOL.md bench14)\nQ1 = "
                      + json.dumps(q1, indent=1) + "\ntwo_queues(Q1)"))
    cells.append(code("# pre-registered selection (bench14_select.py): best held-out run per task and method, ties -> first listed\n"
                      "from bench14_select import select\nCANDS = " + json.dumps(cands, indent=1) + f'''
SEL = select(W, {{k: list(c) for k, c in CANDS.items()}})
json.dump(SEL, open(f"{{W}}/bench14_selection_{slug}.json", "w"), indent=1); print(json.dumps(SEL, indent=1))
assert not any(s["all_failed"] for s in SEL.values()), "a method failed at every setting: stop and report"'''))
    cells.append(code("# stage 2: fresh seeds 9-16, test scored once. Cng = C's selected setting with tau = inf (the only change)\nFIXED = "
                      + json.dumps(fixed, indent=1) + f'''
SEEDS, EST = {list(SEEDS)!r}, {EST!r}
runs = []
for k in CANDS:
    t, m = k.split("/"); a = CANDS[k][SEL[k]["name"]]
    for s in SEEDS:
        runs.append((f"{{t}}_{{m}}_s{{s}}", a.format(seed=s), EST[t] * (1.5 if m == "C" else 1)))
        if m == "C":
            assert " --tau " in a; pre, post = a.split(" --tau ", 1)
            runs.append((f"{{t}}_Cng_s{{s}}", (pre + " --tau inf " + post.split(" ", 1)[1]).format(seed=s), EST[t] * 1.5))
for k, a in FIXED.items():
    t = k.split("/")[0]; runs += [(f"{{t}}_P_s{{s}}", a.format(seed=s), EST[t]) for s in SEEDS]
assert len(runs) == {4 * len(SEEDS) * len(tasks)} and len({{r[0] for r in runs}}) == len(runs)
Q2, load = [[], []], [0, 0]
for n, a, e in sorted(runs, key=lambda r: -r[2]):
    i = 0 if load[0] <= load[1] else 1; Q2[i].append((n, a)); load[i] += e
two_queues(Q2)'''))
    cells.append(code("!rm -rf data w0 w1 tinystories_*.txt; ls *.json | wc -l"))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
    out = f"{root}/{slug}"; os.makedirs(out, exist_ok=True)
    json.dump(nb, open(f"{out}/{slug}.ipynb", "w"))
    json.dump({"id": f"{account}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "true", "enable_internet": "true", "dataset_sources": [], "competition_sources": [],
               "kernel_sources": [], "model_sources": []}, open(f"{out}/kernel-metadata.json", "w"), indent=1)
    tot = sum(r[-1] for r in s1) + s2_cost
    print(f"{slug} ({account}): stage 1 {len(s1)} runs, stage 2 {4 * len(SEEDS) * len(tasks)} runs; {tot / 3600:.1f} T4-GPU-h; wall ~{tot / 7200 + 0.3:.1f} h on 2xT4")


if __name__ == "__main__":
    build("gaussw-bench14-lm", ["lm"], ACC["lm"],
          prefetch="import bench; bench.tinystories(4000 * 64 * 256 + 1 + bench.TS_TUNE); import os; print({f: os.path.getsize(f) for f in ('tinystories_train.txt', 'tinystories_val.txt')})")
    build("gaussw-bench14-gptcifar", ["gpt", "cifar"], ACC["gptcifar"])
    build("gaussw-bench14-sst2", ["sst2"], ACC["sst2"])
