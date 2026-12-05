"""bench12 main: tables for SUMMARY.md.  python3 -I analyze_main.py <this folder> <results/bench9> <results/bench10>"""
import json, sys, math, glob, statistics as st
d, b9, b10 = sys.argv[1:4]; T = 2.365; S = range(1, 9)
L = lambda p: json.load(open(p))
MET = {"gpt": ("val_loss", -1), "cifar": ("test_acc", 1), "sst2": ("val_acc", 1)}      # sign: +1 = higher is better
SEL = L(f"{d}/bench12_selection_gaussw-bench12-main.json")
ctrl = lambda t, m, s: L(f"{b9 if s <= 3 else b10}/{t}_{m}_s{s}.json")
strip = lambda c: {k: v for k, v in c.items() if k not in ("seed", "out")}
nondef = lambda c: {k: v for k, v in strip(c).items() if v not in (None, False, 0.0, 0, "hard", "std", "outward", True)}
def ci(x):
    mu = st.mean(x); h = T * st.stdev(x) / math.sqrt(len(x)); return mu, mu - h, mu + h

fails = 0
for t, (k, sg) in MET.items():
    R = {m: [L(f"{d}/{t}_{m}_s{s}.json") for s in S] for m in ("A1", "A2", "B", "Bng")}
    R["AdamW"] = [ctrl(t, "adamw", s) for s in S]; R["P"] = [ctrl(t, "gw", s) for s in S]
    print(f"\n## {t}  (metric {k}, {'higher' if sg > 0 else 'lower'} is better)")
    for m, rs in R.items():
        cs = [r["config"] for r in rs]
        assert [c["seed"] for c in cs] == list(S) and all(strip(c) == strip(cs[0]) for c in cs), (t, m)
        assert all(c["holdout"] and c["task"] == t for c in cs)
        print("CFG", m, nondef(cs[0]))
    p = R["P"][0]["config"]
    for m in ("A1", "A2", "B", "Bng"):                         # prototype = P's setting except lr and its own flags
        c = R[m][0]["config"]
        assert c["lr"] == SEL[f"{t}/{'B' if m == 'Bng' else m}"]["lr"], (t, m)
        assert all(c[x] == p[x] for x in ("wd", "beta2", "norm", "steps", "batch", "epochs", "opt")), (t, m)
        assert (c["tau"] == p["tau"]) != (m == "Bng") and (m != "Bng" or c["tau"] == math.inf), (t, m, c["tau"])
    print("stage 1 (seed 0) held-out / test:")
    for m in ("A1", "A2", "B"):
        s = SEL[f"{t}/{m}"]; tk = "tune_loss" if sg < 0 else "tune_acc"
        print(f"| {m} | " + " | ".join(f"{lr:g}: {L(f'{d}/{t}_{m}_lr{lr:g}_s0.json')[tk]:.4f} / {L(f'{d}/{t}_{m}_lr{lr:g}_s0.json')[k]:.4f}" for lr, _ in s["scores"]) + f" | {s['lr']:g} | edge={s['edge']} |")
    print("| method | lr | mean | std | min | max | held-out | kurtosis mean | max abs z | NaN |")
    for m, rs in R.items():
        v = [r[k] for r in rs]; nan = sum(x != x for x in v); fails += nan
        g = lambda q: st.mean(r[q] for r in rs)
        print(f"| {m} | {rs[0]['config']['lr']:g} | {st.mean(v):.4f} | {st.stdev(v):.4f} | {min(v):.4f} | {max(v):.4f} | {g('tune_loss' if sg < 0 else 'tune_acc'):.4f} | {g('kurtosis_mean'):.2f} | {g('max_abs_z'):.2f} | {nan} |")
    print("| difference | mean | 95% CI | interval | seeds where the first is better |")
    for a, b in [("A1", "AdamW"), ("A2", "AdamW"), ("B", "AdamW"), ("A1", "P"), ("A2", "P"), ("B", "P"), ("B", "Bng"), ("P", "AdamW")]:
        x = [p_[k] - q[k] for p_, q in zip(R[a], R[b])]; mu, lo, hi = ci(x)
        v = "includes 0" if lo <= 0 <= hi else ("excludes 0, first better" if mu * sg > 0 else "excludes 0, first worse")
        print(f"| {a} - {b} | {mu:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {v} | {sum(i * sg > 0 for i in x)}/8 |")
    if sg < 0:
        print("train_loss (descriptive):", {m: round(st.mean(r["train_loss"] for r in rs), 4) for m, rs in R.items() if "train_loss" in rs[0]})
        print("val_loss_w4 (descriptive):", {m: round(st.mean(r["val_loss_w4"] for r in rs), 4) for m, rs in R.items() if "val_loss_w4" in rs[0]})
    print("per seed:"); [print(" ", m, [round(r[k], 3) for r in rs]) for m, rs in R.items()]
fs = glob.glob(f"{d}/*_s[0-9].json"); print("\nruns", len(fs), "NaN primary", fails, "GPU h", round(sum(L(f)["seconds"] for f in fs) / 3600, 2))
