"""bench14 gptcifar analysis (PROTOCOL.md bench14). Reads the JSONs next to it, prints the markdown tables used in
SUMMARY.md. Run: python3 -I results/bench14/gaussw-bench14-gptcifar/analyze.py"""
import json, math, os, statistics as st

D = os.path.dirname(os.path.abspath(__file__))
SEEDS = range(9, 17)
T = {8: 2.365, 7: 2.447, 6: 2.571, 5: 2.776}
TASKS = {"gpt": ("val_loss", "tune_loss", True), "cifar": ("test_acc", "tune_acc", False)}   # test key, tune key, lower is better
S1 = {"gpt": {"C": ["gpt_C_lr0.00025_s0", "gpt_C_lr0.0005_s0", "gpt_C_lr0.001_s0"],
              "adamw": ["gpt_adamw_lr0.001_wd3_b0.95_s0", "gpt_adamw_lr0.001_wd9_b0.95_s0"]},
      "cifar": {"C": ["cifar_C_lr0.01_s0", "cifar_C_lr0.02_s0", "cifar_C_lr0.04_s0"],
                "adamw": ["cifar_adamw_lr0.06_wd0.05_b0.999_s0", "cifar_adamw_lr0.12_wd0.05_b0.999_s0"]}}
P_SET = {"gpt": dict(lr=1e-3, wd=0.1, tau=1.0, beta2=0.95), "cifar": dict(lr=1e-2, wd=0.05, tau=2.0, beta2=0.999)}  # make_bench12.P
P_FLAGS = dict(opt="gaussw", norm="row", normalize=False, prenorm=False, no_gauss_bias=False, dispersion="std")
SKIP = ("seed", "out")


def load(n):
    f = os.path.join(D, n + ".json")
    return json.load(open(f)) if os.path.exists(f) else None


def cfg(r, drop=()): return {k: v for k, v in r["config"].items() if k not in SKIP + tuple(drop)}
def fin(x): return isinstance(x, (int, float)) and math.isfinite(x)


def interval(a, b, seeds):
    d = [a[s] - b[s] for s in seeds if s in a and s in b]
    n = len(d); m = st.mean(d); h = T[n] * st.stdev(d) / math.sqrt(n)
    return n, m, m - h, m + h


problems = []
sel = json.load(open(os.path.join(D, "bench14_selection_gaussw-bench14-gptcifar.json")))
for t, (test, tune, lo) in TASKS.items():
    print(f"\n## {t} (test metric {test}, {'lower' if lo else 'higher'} is better)\n")
    print("Stage 1 (seed 0, held-out metric only):\n\n| run | " + tune + " | selected |\n|---|---|---|")
    chosen = {}
    for m, names in S1[t].items():
        sc = []
        for n in names:
            r = load(n)
            if r is None or not fin(r.get(tune)): problems.append(f"stage 1 {n}: missing or not finite")
            sc.append(r[tune] if r and fin(r.get(tune)) else (math.inf if lo else -math.inf))
        i = min(range(len(names)), key=lambda i: (sc[i] if lo else -sc[i], i))
        chosen[m] = names[i]
        if sel[f"{t}/{m}"]["name"] != names[i]: problems.append(f"{t}/{m}: notebook selected {sel[f'{t}/{m}']['name']}, recomputed {names[i]}")
        for n, s in zip(names, sc): print(f"| {n} | {s:.4f} | {'yes' if n == names[i] else ''} |")
        print(f"| -> {m}: position {i + 1} of {len(names)} in its stage-1 list | | |")
    # stage 2
    val, extra = {}, {}
    for arm in ("adamw", "P", "C", "Cng"):
        val[arm] = {}
        for s in SEEDS:
            r = load(f"{t}_{arm}_s{s}")
            if r is None or not fin(r.get(test)): problems.append(f"stage 2 {t}_{arm}_s{s}: missing or not finite"); continue
            if r["config"]["seed"] != s or not r["config"]["holdout"]: problems.append(f"{t}_{arm}_s{s}: wrong seed or no holdout")
            val[arm][s] = r[test]
            c = cfg(r)
            if arm in ("adamw", "C") and c != cfg(load(chosen[arm])): problems.append(f"{t}_{arm}_s{s}: config differs from selected {chosen[arm]}")
            if arm == "Cng":
                ref = cfg(load(chosen["C"]))
                if c["tau"] != math.inf or cfg(r, ["tau"]) != {k: v for k, v in ref.items() if k != "tau"}:
                    problems.append(f"{t}_Cng_s{s}: differs from C by more than tau = inf")
            if arm == "P":
                want = dict(P_SET[t], **P_FLAGS)
                bad = {k: c[k] for k in want if c[k] != want[k]}
                ref = cfg(load(chosen["adamw"]))   # shared task settings (steps, batch, epochs, mode, floor, holdout)
                bad.update({k: c[k] for k in ("task", "steps", "epochs", "batch", "mode", "floor", "holdout") if c[k] != ref[k]})
                if bad: problems.append(f"{t}_P_s{s}: not the paper setting: {bad}")
            for k in ("train_loss", "kurtosis_mean", "max_abs_z"):
                if fin(r.get(k)): extra.setdefault(arm, {}).setdefault(k, []).append(r[k])
    print(f"\nStage 2 (seeds 9-16), {test}:\n\n| arm | n | mean | sd | per seed 9..16 |\n|---|---|---|---|---|")
    for arm, v in val.items():
        x = list(v.values())
        print(f"| {arm} | {len(x)} | {st.mean(x):.4f} | {st.stdev(x):.4f} | " + " ".join(f"{v[s]:.4g}" if s in v else "-" for s in SEEDS) + " |")
    print(f"\nPaired differences in {test} (by seed, 95% t-interval):\n\n| contrast | pairs | t | mean | 95% interval | excludes 0 | reading |\n|---|---|---|---|---|---|---|")
    for a, b, tag in (("C", "adamw", "PRIMARY"), ("C", "P", "secondary"), ("P", "adamw", "secondary"), ("C", "Cng", "secondary")):
        n, m, l, h = interval(val[a], val[b], SEEDS)
        ex = l > 0 or h < 0
        first_better = (h < 0) if lo else (l > 0)
        read = (f"{a} better" if first_better else f"{b} better") if ex else "not shown"
        print(f"| {a} - {b} ({tag}) | {n}{' (FEWER THAN 8)' if n < 8 else ''} | {T[n]} | {m:+.4f} | [{l:+.4f}, {h:+.4f}] | {'yes' if ex else 'no'} | {read} |")
    print("\nDescriptive (mean over seeds):\n\n| arm | train_loss | kurtosis_mean | max_abs_z |\n|---|---|---|---|")
    for arm in val:
        e = extra.get(arm, {})
        print(f"| {arm} | " + " | ".join(f"{st.mean(e[k]):.3f}" if k in e else "n/a" for k in ("train_loss", "kurtosis_mean", "max_abs_z")) + " |")

print("\n## Checks\n")
print("\n".join("- PROBLEM: " + p for p in problems) if problems else "- All 10 stage-1 and 64 stage-2 runs are present with finite metrics; every stage-2 config equals its selected "
      "stage-1 setting (seed and output path aside); Cng differs from C only by tau = inf; P is the paper setting; the notebook's selection is reproduced.")
