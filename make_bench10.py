import json, os, re
src = open("/root/irfan/gaussw-optimizer/make_bench9.py").read()
repo = "/root/irfan/gaussw-optimizer"; out = "/root/irfan/kaggle-gaussw10"
os.makedirs(out, exist_ok=True)
sel = json.load(open("/root/irfan/bench9_selection.json"))          # same settings as bench9 (fixed before any bench9 run)
# re-use the builder's definitions without re-running its selection or writing files
head = src.split("def pick(")[0]
head = head.replace('json.dump(sel, open("/root/irfan/bench9_selection.json", "w"), indent=1)', "pass")
ns = {}
exec(head.split("# Rule A")[0], ns)      # GPT/CF/SST, TASKS, gw_variants, aw_variants, score(), better()
TASKS, gw_variants, aw_variants = ns["TASKS"], ns["gw_variants"], ns["aw_variants"]
def fmt(v): return repr(float(v)) if not isinstance(v, str) else v
def cmd(task, opt, p, extra, seed):
    s = f"{TASKS[task]['common']} --opt {opt} --seed {seed} --holdout --lr {fmt(p['lr'])} --wd {fmt(p['wd'])} "
    if opt != "sgd": s += f"--beta2 {fmt(p['beta2'])} "
    if 'tau' in p: s += f"--tau {fmt(p['tau'])} "
    return s + extra
SGD_CHOSEN = {"gpt": (0.3, 0.0), "cifar": (0.3, 5e-4), "sst2": (0.003, 0.01)}
SEEDS = (4, 5, 6, 7, 8)
runs, est = [], {"gpt": 470, "cifar": 1650, "sst2": 540}
for t in TASKS:
    gname, aname = sel["chosen"][t]["gw"][1], sel["chosen"][t]["aw"][1]
    gp, gx = gw_variants(TASKS[t]["gw"])[gname]; ap, ax = aw_variants(TASKS[t]["aw"])[aname]
    lr, wd = SGD_CHOSEN[t]
    for s in SEEDS:
        runs += [(f"{t}_gw_s{s}", cmd(t, "gaussw", gp, gx, s), est[t]), (f"{t}_adamw_s{s}", cmd(t, "adamw", ap, ax, s), est[t]),
                 (f"{t}_sgd_s{s}", cmd(t, "sgd", dict(lr=lr, wd=wd), "", s), est[t])]
# balance the two GPU queues (longest first)
q = [[], []]; load = [0, 0]
for r in sorted(runs, key=lambda r: -r[2]):
    i = 0 if load[0] <= load[1] else 1; q[i].append(r[:2]); load[i] += r[2]
print("runs", len(runs), "queue loads (h)", [round(x/3600, 2) for x in load])

def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
cells = [code("import urllib.request; urllib.request.urlopen('https://huggingface.co', timeout=20); print('internet ok')"),
         code("import os; os.makedirs('/kaggle/working/gaussw',exist_ok=True); os.makedirs('/kaggle/working/tests',exist_ok=True); os.chdir('/kaggle/working')")]
for rel in ["gaussw/__init__.py", "gaussw/optimizer.py", "bench.py", "tests/test_gaussw.py", "mem_measure.py"]:
    cells.append(code(f"%%writefile {rel}\n" + open(f"{repo}/{rel}", encoding="utf-8").read()))
cells.append(code("import subprocess; r = subprocess.run('python -m pytest -q tests', shell=True, capture_output=True, text=True); print(r.stdout[-800:]); assert r.returncode == 0, 'tests failed'"))
cells.append(code("import subprocess; r = subprocess.run('python mem_measure.py', shell=True, capture_output=True, text=True); print(r.stdout[-1500:], r.stderr[-500:])"))
cells.append(code('''import subprocess, os, shutil, threading
def run(gpu, name, args):
    d = f"/kaggle/working/w{gpu}"
    if not os.path.isdir(d):
        os.makedirs(d); shutil.copytree("/kaggle/working/gaussw", f"{d}/gaussw"); shutil.copy("/kaggle/working/bench.py", d)
    if os.path.exists(f"/kaggle/working/{name}.json"):
        print(name, "exists, skipped", flush=True); return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    r = subprocess.run(f"python bench.py {args} --out /kaggle/working/{name}.json", shell=True, capture_output=True, text=True, cwd=d, env=env)
    print(f"[gpu{gpu}]", name, r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else "FAILED" + chr(10) + r.stderr[-1500:], flush=True)'''))
cells.append(code("# bench10: seeds 4-8 at the bench9 settings (fixed in PROTOCOL.md before running), two GPU queues\nQUEUES = " + json.dumps(q, indent=1) + '''
def work(g):
    for name, args in QUEUES[g]: run(g, name, args)
ts = [threading.Thread(target=work, args=(g,)) for g in (0, 1)]
[t.start() for t in ts]; [t.join() for t in ts]'''))
cells.append(code("!rm -rf data w0 w1; ls *.json | wc -l"))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open(f"{out}/gaussw-bench10.ipynb", "w"))
m = json.load(open("/root/irfan/kaggle-gaussw9/kernel-metadata.json"))
m.update(id="mirfan899/gaussw-bench10", title="gaussw-bench10", code_file="gaussw-bench10.ipynb")
json.dump(m, open(f"{out}/kernel-metadata.json", "w"), indent=1)
print("written", out)
