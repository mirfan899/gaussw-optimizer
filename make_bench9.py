import json, os, glob
repo = "/root/irfan/gaussw-optimizer"; out = "/root/irfan/kaggle-gaussw9"; b8 = "/root/irfan/bench8-out"
os.makedirs(out, exist_ok=True)
GPT = "--task gpt --batch 64 --steps 3000 --epochs 15 --floor 0 --mode outward"
CF = "--task cifar --batch 256 --steps 1960 --epochs 10 --floor 0 --mode outward"
SST = "--task sst2 --batch 32 --steps 2105 --epochs 1 --floor 0 --mode outward"
TASKS = {
 "gpt":   dict(common=GPT, m="tune_loss", lo=True,  gw=dict(lr=1e-3, wd=0.1, tau=1.0, beta2=0.95), aw=dict(lr=1e-3, wd=1.0, beta2=0.95)),
 "cifar": dict(common=CF,  m="tune_acc",  lo=False, gw=dict(lr=1e-2, wd=0.05, tau=2.0, beta2=0.999), aw=dict(lr=3e-2, wd=0.05, beta2=0.999)),
 "sst2":  dict(common=SST, m="tune_acc",  lo=False, gw=dict(lr=2e-5, wd=0.01, tau=2.0, beta2=0.999), aw=dict(lr=5e-5, wd=0.01, beta2=0.999)),
}
def gw_variants(g):
    return {"base": (g, ""), "lr_dn": ({**g, "lr": g["lr"]/2}, ""), "lr_up": ({**g, "lr": g["lr"]*2}, ""),
            "wd_dn": ({**g, "wd": g["wd"]/3}, ""), "wd_up": ({**g, "wd": g["wd"]*3}, ""),
            "tau_dn": ({**g, "tau": g["tau"]/2}, ""), "tau_up": ({**g, "tau": g["tau"]*2}, ""),
            "row": (g, "--norm row"), "nogaussbias": (g, "--no_gauss_bias"),
            "statbeta90": (g, "--stat_beta 0.9"), "statbeta99": (g, "--stat_beta 0.99")}
def aw_variants(a):
    b2 = a["beta2"]; dn, up = (0.9, 0.99) if b2 == 0.95 else (0.99, 0.9999)
    return {"base": (a, ""), "lr_dn": ({**a, "lr": a["lr"]/2}, ""), "lr_up": ({**a, "lr": a["lr"]*2}, ""),
            "wd_dn": ({**a, "wd": a["wd"]/3}, ""), "wd_up": ({**a, "wd": a["wd"]*3}, ""),
            "beta2_dn": ({**a, "beta2": dn}, ""), "beta2_up": ({**a, "beta2": up}, "")}
def score(task, opt, name):
    return json.load(open(f"{b8}/{task}_{"adamw" if opt=="aw" else opt}_{name}_s0.json"))[TASKS[task]["m"]]
def better(task, x, y):  # x strictly better than y
    return x < y if TASKS[task]["lo"] else x > y
# Rule A: variant entry. A variant wins a task if it beats the GaussW base held-out. Needs >= 2 of 3 tasks.
VARS = ["row", "nogaussbias", "statbeta90", "statbeta99"]
wins = {v: [t for t in TASKS if better(t, score(t, "gw", v), score(t, "gw", "base"))] for v in VARS}
# Rule B: only the variant with the most task wins enters (ties: none enters beyond the first by this order); variants are not combined.
ranked = sorted(VARS, key=lambda v: -len(wins[v]))
entered = [ranked[0]] if len(wins[ranked[0]]) >= 2 and (len(wins[ranked[0]]) > len(wins[ranked[1]])) else []
if not entered: print("NO UNIQUE VARIANT; STOP")
allowed_gw = ["base", "lr_dn", "lr_up", "wd_dn", "wd_up", "tau_dn", "tau_up"] + entered
def pick(task, opt, names):
    best = None
    for n in names:
        v = score(task, opt, n)
        p = (gw_variants if opt == "gw" else aw_variants)(TASKS[task][opt])[n][0]
        key = (v, n, p["lr"])
        if best is None or better(task, v, best[0]) or (v == best[0] and (p["lr"] < best[2] or (p["lr"] == best[2] and n == "base"))):
            best = (v, n, p["lr"])
    return best
chosen = {}
for t in TASKS:
    chosen[t] = {"gw": pick(t, "gw", allowed_gw), "aw": pick(t, "aw", list(aw_variants(TASKS[t]["aw"])))}
sel = {"wins": wins, "entered": entered, "chosen": {t: {o: list(c) for o, c in d.items()} for t, d in chosen.items()}}
json.dump(sel, open("/root/irfan/bench9_selection.json", "w"), indent=1)
print(json.dumps(sel, indent=1))

def fmt(v): return repr(float(v)) if not isinstance(v, str) else v
def cmd(task, opt, p, extra, seed):
    s = f"{TASKS[task]['common']} --opt {opt} --seed {seed} --holdout --lr {fmt(p['lr'])} --wd {fmt(p['wd'])} "
    if opt != "sgd": s += f"--beta2 {fmt(p['beta2'])} "
    if 'tau' in p: s += f"--tau {fmt(p['tau'])} "
    return s + extra
runs = []
for t in TASKS:
    gname = chosen[t]["gw"][1]; aname = chosen[t]["aw"][1]
    gp, gx = gw_variants(TASKS[t]["gw"])[gname]; ap, ax = aw_variants(TASKS[t]["aw"])[aname]
    for s in (1, 2, 3):
        runs.append((f"{t}_gw_s{s}", cmd(t, "gaussw", gp, gx, s)))
        runs.append((f"{t}_adamw_s{s}", cmd(t, "adamw", ap, ax, s)))
SGD = {"gpt": dict(wd=0.0, lrs=[0.1, 0.3, 1.0]), "cifar": dict(wd=5e-4, lrs=[0.03, 0.1, 0.3]), "sst2": dict(wd=0.01, lrs=[3e-3, 1e-2, 3e-2, 1e-1])}
sgd_grid = [(f"{t}_sgdgrid_lr{lr}_s0", cmd(t, "sgd", dict(lr=lr, wd=SGD[t]["wd"]), "", 0)) for t in TASKS for lr in SGD[t]["lrs"]]
meta_json = {"tasks": {t: dict(common=TASKS[t]["common"], m=TASKS[t]["m"], lo=TASKS[t]["lo"], wd=SGD[t]["wd"], lrs=SGD[t]["lrs"]) for t in TASKS}}

def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
cells = [code("import urllib.request; urllib.request.urlopen('https://huggingface.co', timeout=20); print('internet ok')"),
         code("import os; os.makedirs('/kaggle/working/gaussw',exist_ok=True); os.makedirs('/kaggle/working/tests',exist_ok=True); os.chdir('/kaggle/working')")]
for rel in ["gaussw/__init__.py", "gaussw/optimizer.py", "bench.py", "tests/test_gaussw.py"]:
    cells.append(code(f"%%writefile {rel}\n" + open(f"{repo}/{rel}", encoding="utf-8").read()))
cells.append(code("import subprocess; r = subprocess.run('python -m pytest -q tests', shell=True, capture_output=True, text=True); print(r.stdout[-800:]); assert r.returncode == 0, 'tests failed'"))
cells.append(code('''import subprocess, json
def run(name, args):
    r = subprocess.run(f"python bench.py {args} --out {name}.json", shell=True, capture_output=True, text=True)
    print(name, r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else "FAILED" + chr(10) + r.stderr[-1500:], flush=True)'''))
cells.append(code("# bench9 stage 1: SGD lr grid, seed 0, held-out metric only (rule in PROTOCOL.md)\nSGD_GRID = " + json.dumps(sgd_grid, indent=1) + "\nfor name, args in SGD_GRID:\n    run(name, args)"))
cells.append(code("# stage 1b: choose SGD lr per task by the held-out metric; tie -> lower lr; seeds 1-3 follow\nMETA = " + json.dumps(meta_json) + '''
SGDRUNS = []
for t, m in META["tasks"].items():
    best = None
    for lr in m["lrs"]:
        v = json.load(open(f"{t}_sgdgrid_lr{lr}_s0.json"))[m["m"]]
        if best is None or (v < best[0] if m["lo"] else v > best[0]): best = (v, lr)
    print("SGD", t, "best lr", best[1], "held-out", best[0], "(edge of grid)" if best[1] in (m["lrs"][0], m["lrs"][-1]) else "")
    for s in (1, 2, 3):
        a = m["common"] + f" --opt sgd --seed {s} --holdout --lr {best[1]!r} --wd {float(m['wd'])!r}"
        SGDRUNS.append((f"{t}_sgd_s{s}", a))'''))
cells.append(code("# bench9 stage 2: confirmation, seeds 1-3 (fresh), test scored once per run\nRUNS = " + json.dumps(runs, indent=1) + "\nfor name, args in RUNS + SGDRUNS:\n    run(name, args)"))
cells.append(code("!rm -rf data; ls *.json | wc -l"))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open(f"{out}/gaussw-bench9.ipynb", "w"))
m = json.load(open("/root/irfan/kaggle-gaussw8/kernel-metadata.json"))
m.update(id="tauqueerdanish/gaussw-bench9", title="gaussw-bench9", code_file="gaussw-bench9.ipynb")
json.dump(m, open(f"{out}/kernel-metadata.json", "w"), indent=1)
print(len(runs), "GW/AdamW runs,", len(sgd_grid), "SGD grid runs, +9 SGD seed runs; written", out)
