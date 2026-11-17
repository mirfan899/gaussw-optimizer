"""Steps-to-target from bench.py JSONs:  python3 analyze.py results_dir

Target per task = the best final metric of AdamW over its learning-rate grid (mean over seeds). For every optimizer
setting we take its best learning rate and report the first evaluation step at which its seed-averaged curve reaches
the target, and the speed-up relative to AdamW (> 1 means fewer steps)."""
import glob, json, os, re, sys
from collections import defaultdict

HIGHER = {"cifar": True, "sst2": True, "gpt": False}       # accuracy: higher is better; val loss: lower


def load(d):
    runs = defaultdict(list)                                # (task, setting, lr) -> curves of each seed
    for f in glob.glob(os.path.join(d, "*.json")):
        m = re.match(r"(gpt|cifar|sst2)_(.+)_lr([0-9.e-]+)_s\d+\.json$", os.path.basename(f))
        if m:
            r = json.load(open(f))
            runs[m.groups()].append(r["curve"])
    return runs


def mean_curve(curves):
    n = min(len(c) for c in curves)
    return [(curves[0][i][0], sum(c[i][1] for c in curves) / len(curves)) for i in range(n)]


def first_step(curve, target, higher):
    return next((s for s, v in curve if (v >= target if higher else v <= target)), None)


def summarize(runs):
    out = {}
    for task in sorted({k[0] for k in runs}):
        hi = HIGHER[task]
        best = lambda c: c[-1][1]
        curves = {(s, lr): mean_curve(c) for (t, s, lr), c in runs.items() if t == task}
        adam = [c for (s, lr), c in curves.items() if s == "adamw"]
        if not adam:
            continue
        target = (max if hi else min)(best(c) for c in adam)
        rows = {}
        for (s, lr), c in curves.items():
            st = first_step(c, target, hi)
            if st is not None and (s not in rows or rows[s]["steps"] is None or st < rows[s]["steps"]):
                rows[s] = {"lr": lr, "steps": st, "final": best(c)}
            rows.setdefault(s, {"lr": None, "steps": None, "final": (max if hi else min)(best(x) for (s2, _), x in curves.items() if s2 == s)})
        base = rows["adamw"]["steps"]
        for r in rows.values():
            r["speedup"] = round(base / r["steps"], 2) if r["steps"] else None
        out[task] = {"target": target, "settings": rows}
    return out


if __name__ == "__main__":
    if len(sys.argv) == 1:                                  # self-check on synthetic curves
        import tempfile
        d = tempfile.mkdtemp()
        for s, speed in (("adamw", 1.0), ("gaussw_out_t2", 2.0)):
            for seed in (0, 1):
                curve = [(k * 100, min(90.0, 90.0 * speed * k / 10)) for k in range(1, 11)]
                json.dump({"curve": curve}, open(f"{d}/cifar_{s}_lr1e-3_s{seed}.json", "w"))
        r = summarize(load(d))["cifar"]
        assert r["target"] == 90.0 and r["settings"]["adamw"]["steps"] == 1000
        assert r["settings"]["gaussw_out_t2"]["steps"] == 500 and r["settings"]["gaussw_out_t2"]["speedup"] == 2.0
        print("self-check ok")
    else:
        print(json.dumps(summarize(load(sys.argv[1])), indent=1))
