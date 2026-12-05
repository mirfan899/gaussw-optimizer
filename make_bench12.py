"""Builds the two bench12 Kaggle notebooks (PROTOCOL.md, bench12 addendum, 2026-12-02). Not run here; nothing is pushed.
  gaussw-bench12-main: GPT, CIFAR-10, SST-2. Stage 1 (seed 0, --holdout): lr x{0.5,1,2} for the three prototypes;
                       in-notebook selection (bench12_select.py); stage 2: prototypes + Bng (B with tau = inf) at seeds 1-8.
                       AdamW and paper-GaussW controls = the existing bench9 (s1-3) + bench10 (s4-8) runs (same code path).
  gaussw-bench12-lm:   one-pass TinyStories LM. Stage 1: lr grid {5e-4,1e-3,2e-3,4e-3} for AdamW, paper GaussW and the
                       three prototypes + 2 screens; selection; stage 2: all five + Bng at seeds 1-8.
python3 make_bench12.py"""
import json, os
from bench12_select import name

repo = os.path.dirname(os.path.abspath(__file__)); root = "/root/irfan/kaggle-gaussw-notes"
sel = json.load(open(f"{repo}/bench9_selection.json"))
COMMON = {"gpt": "--task gpt --batch 64 --steps 3000 --epochs 15 --floor 0 --mode outward",       # = make_bench9.py
          "cifar": "--task cifar --batch 256 --steps 1960 --epochs 10 --floor 0 --mode outward",
          "sst2": "--task sst2 --batch 32 --steps 2105 --epochs 1 --floor 0 --mode outward",
          "lm": "--task lm --batch 64 --steps 4000 --floor 0 --mode outward"}
# paper GaussW per task (bench9_selection.json: variant "row" = base + --norm row); lm: GPT's tau and beta2, wd 0.1
P = {"gpt": dict(lr=1e-3, wd=0.1, tau=1.0, beta2=0.95), "cifar": dict(lr=1e-2, wd=0.05, tau=2.0, beta2=0.999),
     "sst2": dict(lr=2e-5, wd=0.01, tau=2.0, beta2=0.999), "lm": dict(lr=1e-3, wd=0.1, tau=1.0, beta2=0.95)}
for t in ("gpt", "cifar", "sst2"):
    assert sel["chosen"][t]["gw"][1] == "row" and sel["chosen"][t]["gw"][2] == P[t]["lr"]
ADAMW_LM = dict(wd=0.1, beta2=0.95)
VARIANTS = {"A1": "--norm row --no_gauss_bias --normalize --clip 2 --clip_mode tanh",   # c = 2 fixed, not tuned
            "A2": "--norm row --no_gauss_bias --normalize --prenorm",
            "B": "--norm row --factored"}
TAU_WARMUP = {"gpt": 150, "cifar": 88, "sst2": 102, "lm": 200}                       # = the lr warm-up (steps / 20)
# secondary, budget permitting (owner 2026-12-02): only on the LM, the top-priority regime
SCREENS = {"tauwarm": "--norm row --tau_warmup {w}", "madrow": "--norm row --per_row --dispersion mad"}
SEEDS = range(1, 9)
EST = {"gpt": 500, "cifar": 550, "sst2": 550, "lm": 650}                              # s per run on one T4 (bench10/11 logs)


def fmt(v): return v if isinstance(v, str) else repr(float(v))
def gw(t, lr, extra, seed):
    p = P[t]
    return f"{COMMON[t]} --opt gaussw --seed {seed} --holdout --lr {fmt(lr)} --wd {fmt(p['wd'])} --beta2 {fmt(p['beta2'])} --tau {fmt(p['tau'])} {extra}"
def aw(t, lr, seed):
    return f"{COMMON[t]} --opt adamw --seed {seed} --holdout --lr {fmt(lr)} --wd {fmt(ADAMW_LM['wd'])} --beta2 {fmt(ADAMW_LM['beta2'])}"


def plan(tasks, methods, grid, screens):
    """stage-1 runs, the selection grid, stage-2 templates ('{lr}' filled in after selection), cost estimate."""
    s1, g, tmpl = [], {}, {}
    for t in tasks:
        for v in methods:
            lrs = grid(t); g[(t, v)] = lrs
            for lr in lrs:
                s1.append((name(t, v, lr), (aw(t, lr, 0) if v == "adamw" else gw(t, lr, VARIANTS.get(v, "--norm row"), 0)), EST[t]))
            for s in SEEDS:
                tmpl[f"{t}_{v}_s{s}"] = (f"{t}/{v}", (aw(t, "{lr}", s) if v == "adamw" else gw(t, "{lr}", VARIANTS.get(v, "--norm row"), s)), EST[t])
                if v == "B":                                    # matched ablation (as bench11): B's setting with tau = inf
                    tmpl[f"{t}_Bng_s{s}"] = (f"{t}/B", gw(t, "{lr}", VARIANTS["B"] + " --tau inf", s), EST[t])
        for k, x in (SCREENS.items() if screens else ()):
            s1.append((f"{t}_screen_{k}_s0", gw(t, P[t]["lr"], x.format(w=TAU_WARMUP[t]), 0), EST[t] * (1.5 if "mad" in k else 1)))
    return s1, g, tmpl


def balance(runs):
    q, load = [[], []], [0, 0]
    for r in sorted(runs, key=lambda r: -r[-1]):
        i = 0 if load[0] <= load[1] else 1; q[i].append(list(r[:-1])); load[i] += r[-1]
    return q, max(load)


def code(s):
    assert s.strip(), "empty cell"
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}


RUN = '''import subprocess, os, shutil, threading, json
W = "/kaggle/working"
def run(gpu, name, args):
    d = f"{W}/w{gpu}"
    if not os.path.isdir(d):
        os.makedirs(d); shutil.copytree(f"{W}/gaussw", f"{d}/gaussw"); shutil.copy(f"{W}/bench.py", d)
        for f in ("tinystories_train.txt", "tinystories_val.txt"):
            if os.path.exists(f"{W}/{f}"): os.symlink(f"{W}/{f}", f"{d}/{f}")
    if os.path.exists(f"{W}/{name}.json"):
        print(name, "exists, skipped", flush=True); return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    r = subprocess.run(f"python bench.py {args} --out {W}/{name}.json", shell=True, capture_output=True, text=True, cwd=d, env=env)
    print(f"[gpu{gpu}]", name, r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else "FAILED" + chr(10) + r.stderr[-1500:], flush=True)
def two_queues(Q):
    def work(g):
        for name, args in Q[g]: run(g, name, args)
    ts = [threading.Thread(target=work, args=(g,)) for g in (0, 1)]
    [t.start() for t in ts]; [t.join() for t in ts]'''


def build(slug, tasks, methods, grid, prefetch=None, screens=False):
    s1, g, tmpl = plan(tasks, methods, grid, screens)
    q1, h1 = balance(s1); s2 = list(tmpl.items()); h2 = balance([(k, a, e) for k, (_, a, e) in s2])[1]
    cells = [code("import urllib.request; urllib.request.urlopen('https://huggingface.co', timeout=20); print('internet ok')"),
             code("import os; os.makedirs('/kaggle/working/gaussw',exist_ok=True); os.makedirs('/kaggle/working/tests',exist_ok=True); os.chdir('/kaggle/working')")]
    for rel in ["gaussw/__init__.py", "gaussw/optimizer.py", "bench.py", "bench12_select.py", "tests/test_gaussw.py"]:
        cells.append(code(f"%%writefile {rel}\n" + open(f"{repo}/{rel}", encoding="utf-8").read()))
    cells.append(code("import subprocess; r = subprocess.run('python -m pytest -q tests && python bench12_select.py', shell=True, capture_output=True, text=True); print(r.stdout[-800:], r.stderr[-800:]); assert r.returncode == 0, 'self-checks failed'"))
    if prefetch:
        cells.append(code(prefetch))
    cells.append(code(RUN))
    cells.append(code(f"# {slug} stage 1: seed 0, --holdout (selection on the held-out metric only; PROTOCOL.md bench12)\nQ1 = "
                      + json.dumps(q1, indent=1) + "\ntwo_queues(Q1)"))
    grid_py = "{" + ", ".join(f"({t!r}, {v!r}): {lrs!r}" for (t, v), lrs in g.items()) + "}"
    cells.append(code(f'''# pre-registered selection (bench12_select.py): best held-out lr per task and method, ties -> lower lr
from bench12_select import select
SEL = select(W, {grid_py})
json.dump(SEL, open(f"{{W}}/bench12_selection_{slug}.json", "w"), indent=1); print(json.dumps(SEL, indent=1))
assert not any(s["all_failed"] for s in SEL.values()), "a method failed at every lr: stop and report"'''))
    cells.append(code("# stage 2: seeds 1-8 at the selected lr, test scored once\nTMPL = " + json.dumps({k: v[:2] for k, v in tmpl.items()}, indent=1) + '''
runs = [(k, a.replace("{lr}", repr(float(SEL[key]["lr"])))) for k, (key, a) in TMPL.items()]
est = {"gpt": 500, "cifar": 550, "sst2": 550, "lm": 650}
Q2, load = [[], []], [0, 0]
for k, a in sorted(runs, key=lambda r: -est[r[0].split("_")[0]]):
    i = 0 if load[0] <= load[1] else 1; Q2[i].append((k, a)); load[i] += est[k.split("_")[0]]
two_queues(Q2)'''))
    cells.append(code("!rm -rf data w0 w1 tinystories_*.txt; ls *.json | wc -l"))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
    out = f"{root}/{slug}"; os.makedirs(out, exist_ok=True)
    json.dump(nb, open(f"{out}/{slug}.ipynb", "w"))
    json.dump({"id": f"mirfan899/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "true", "enable_internet": "true", "dataset_sources": [], "competition_sources": [],
               "kernel_sources": [], "model_sources": []}, open(f"{out}/kernel-metadata.json", "w"), indent=1)
    gpu_h = (sum(r[-1] for r in s1) + sum(v[2] for v in tmpl.values())) / 3600
    print(f"{slug}: stage 1 {len(s1)} runs, stage 2 {len(tmpl)} runs; {gpu_h:.1f} T4-GPU-h; wall ~{(h1 + h2) / 3600 + 0.3:.1f} h on 2xT4")


if __name__ == "__main__":
    build("gaussw-bench12-main", ["gpt", "cifar", "sst2"], ["A1", "A2", "B"], lambda t: [P[t]["lr"] * f for f in (0.5, 1, 2)])
    build("gaussw-bench12-lm", ["lm"], ["adamw", "P", "A1", "A2", "B"], lambda t: [5e-4, 1e-3, 2e-3, 4e-3],
          screens=True, prefetch="import bench; bench.tinystories(4000 * 64 * 256 + 1 + bench.TS_TUNE); import os; print({f: os.path.getsize(f) for f in ('tinystories_train.txt', 'tinystories_val.txt')})")
