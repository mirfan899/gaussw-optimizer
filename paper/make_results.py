"""Turns ../results/bench*/ JSONs into results.tex (macros, table rows, plot coordinates).
Never hand-write numbers in main.tex; rerun:  python3 make_results.py
bench1-2 runs with opt "gaussw" are the AdamW-based variant (now GaussAdamW); bench3+ "gaussw" is the standalone optimizer."""
import glob, json, math, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
METRIC = {"gpt": ("val_loss", min, ".3f"), "cifar": ("test_acc", max, ".1f"), "sst2": ("val_acc", max, ".1f")}
TASKS = ("gpt", "cifar", "sst2")


def variant(c, bench):
    """Name of an optimizer variant, ignoring learning rate (tuned) and tau (reported separately)."""
    o = c["opt"]
    if o == "gaussw" and bench in ("bench1", "bench2"): o = "gaussadamw"
    if o == "adamw": return "adamw"
    if o == "sgd": return "sgd"
    if o == "gaussadamw": return "gaussadamw" if c["mode"] == "outward" and not c["normalize"] else None
    if math.isinf(c["tau"]): return "noGauss"
    return f"gw_{c.get('norm', 'tensor')}" + ("_clip" if c.get("clip") else "")


def load():
    """{task: {variant: {(lr, tau, wd, clip, norm): [runs]}}}"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for f in glob.glob(os.path.join(RES, "bench*", "*.json")):
        d = json.load(open(f)); c = d.get("config")
        if not c: continue
        v = variant(c, os.path.basename(os.path.dirname(f)))
        if v: out[c["task"]][v][(c["lr"], c["tau"], c["wd"], c.get("clip"), c.get("norm", "tensor"))].append(d)
    return out


def mean(x): return sum(x) / len(x)
def sd(x): return (sum((v - mean(x)) ** 2 for v in x) / max(1, len(x) - 1)) ** 0.5


def best_setting(settings, key, better):
    """Setting with the best mean final metric over seeds; diverged runs (NaN) count as worst."""
    score = lambda s: mean([r[key] if r[key] == r[key] else (math.inf if better is min else -math.inf) for r in settings[s]])
    return better(settings, key=score)


def sci(x):
    """5e-05 -> $5\\cdot10^{-5}$, 0.0001 -> $10^{-4}$"""
    e = math.floor(math.log10(x)); m = x / 10 ** e
    return f"$10^{{{e}}}$" if abs(m - 1) < 1e-9 else f"${m:g}\\cdot10^{{{e}}}$"


def tex(name, v): return f"\\newcommand{{\\{name}}}{{{v}}}"


ROWS = [("adamw", "AdamW (lr and weight decay tuned)", 2), ("sgd", "SGD with momentum", 1),
        ("gaussadamw", "Gaussian multiplier on AdamW (ablation)", 2), ("noGauss", "GaussW without the Gaussian ($\\tau=\\infty$)", 1),
        ("gw_tensor", "GaussW, per-tensor normalisation", 1), ("gw_row", "GaussW, per-row normalisation", 1),
        ("gw_row_clip", "GaussW, per-row, step cap", 1)]


def main():
    data, out, plots = load(), [], []
    cells = defaultdict(dict)
    for task in TASKS:
        key, better, fmt = METRIC[task]
        res = {}
        for v, settings in data[task].items():
            s = best_setting(settings, key, better); runs = settings[s]
            vals = [r[key] for r in runs]
            res[v] = dict(m=mean(vals), sd=sd(vals), lr=s[0], tau=s[1], wd=s[2], clip=s[3], runs=runs)
        top = better((v for v in res), key=lambda v: res[v]["m"])
        T = {"gpt": "Gpt", "cifar": "Cf", "sst2": "Sst"}[task]
        for v, r in res.items():
            cell = f"{r['m']:{fmt}}{{\\scriptsize$\\pm${r['sd']:{fmt}}}}"
            cells[v][task] = f"\\textbf{{{cell}}}" if v == top else cell
            V = {"adamw": "Adam", "sgd": "Sgd", "gaussadamw": "Ga", "noGauss": "Inf", "gw_tensor": "Ten", "gw_row": "Row", "gw_row_clip": "Clip"}[v]
            out += [tex(f"{T}{V}", f"{r['m']:{fmt}}"), tex(f"{T}{V}Sd", f"{r['sd']:{fmt}}"), tex(f"{T}{V}Lr", f"{r['lr']:g}"),
                    tex(f"{T}{V}Tau", f"{r['tau']:g}"), tex(f"{T}{V}Wd", f"{r['wd']:g}"),
                    tex(f"{T}{V}Z", "--" if task == "sst2" else f"{mean([x['max_abs_z'] for x in r['runs']]):.1f}")]
            if task == "gpt":
                q = r["runs"]
                out += [tex(f"Q{V}Gap", f"{mean([x['val_loss_w4'] - x['val_loss'] for x in q]):.3f}"),
                        tex(f"Q{V}Kurt", f"{mean([x['kurtosis_mean'] for x in q]):.2f}")]
                plots.append(f"\\def\\Curve{V}{{" + " ".join(f"({x[0][0]},{mean([y[i][1] for y in [z['curve'] for z in q]]):.3f})" for i, x in enumerate(zip(*[z['curve'] for z in q]))) + "}")
        # divergence: GaussW settings whose runs end at chance (SST-2) or explode
        if task == "sst2":
            div = sorted({s[0] for v in ("gw_tensor", "gw_row", "noGauss") for s, rs in data[task].get(v, {}).items() if mean([x[key] for x in rs]) < 60})
            out.append(tex("SstDivLr", " and ".join(sci(x) for x in div) if div else "--"))
    # AdamW with default weight decay on the GPT: peak then overfit (for the figure caption)
    g = data["gpt"]["adamw"]; base = {s: rs for s, rs in g.items() if s[2] == 0.1}
    s_pk = min(base, key=lambda s: min(mean([r["curve"][i][1] for r in base[s]]) for i in range(len(base[s][0]["curve"]))))
    pk = [(base[s_pk][0]["curve"][i][0], mean([r["curve"][i][1] for r in base[s_pk]])) for i in range(len(base[s_pk][0]["curve"]))]
    plots.append("\\def\\CurvePeak{" + " ".join(f"({s},{v:.3f})" for s, v in pk) + "}")
    out += [tex("GptPeakLr", f"{s_pk[0]:g}"), tex("GptPeakVal", f"{min(v for _, v in pk):.3f}"),
            tex("GptPeakStep", min(pk, key=lambda p: p[1])[0]), tex("GptPeakEnd", f"{pk[-1][1]:.2f}")]
    # ---- figure data
    def mcurve(runs):
        return " ".join(f"({runs[0]['curve'][i][0]},{mean([r['curve'][i][1] for r in runs]):.3f})" for i in range(len(runs[0]["curve"])))
    def lr_sweep(task, v):
        """best mean final metric at each learning rate (over the variant's other settings)"""
        key, better, _ = METRIC[task]; by = defaultdict(list)
        for st_, rs in data[task].get(v, {}).items():
            m_ = mean([r[key] for r in rs]); by[st_[0]].append(m_ if m_ == m_ else None)
        pts = sorted((lr, better([x for x in ms if x is not None])) for lr, ms in by.items() if any(x is not None for x in ms))
        return " ".join(f"({lr:g},{m_:.3f})" for lr, m_ in pts)
    for task, T in (("gpt", "Gpt"), ("cifar", "Cf")):
        for v, V in (("adamw", "Adam"), ("gw_tensor", "Ten"), ("gw_row", "Row"), ("noGauss", "Inf")):
            plots.append(f"\\def\\Sweep{T}{V}{{{lr_sweep(task, v)}}}")
    for v, V in (("adamw", "Adam"), ("gw_row", "Row"), ("noGauss", "Inf"), ("sgd", "Sgd")):   # CIFAR accuracy per epoch
        key, better, _ = METRIC["cifar"]; st_ = best_setting(data["cifar"][v], key, better)
        plots.append(f"\\def\\CfCurve{V}{{{mcurve(data['cifar'][v][st_])}}}")
    sst = data["sst2"]                                                   # fine-tuning: stable vs diverging lr
    a_best = best_setting(sst["adamw"], "val_acc", max); r_best = best_setting(sst["gw_row"], "val_acc", max)
    r_div = [s_ for s_ in sst["gw_row"] if s_[0] == a_best[0] and s_[1] == r_best[1]]
    plots += [f"\\def\\SstCurveAdam{{{mcurve(sst['adamw'][a_best])}}}", f"\\def\\SstCurveRow{{{mcurve(sst['gw_row'][r_best])}}}",
              f"\\def\\SstCurveRowDiv{{{mcurve(sst['gw_row'][r_div[0]]) if r_div else '(0,50)'}}}"]
    out.append(tex("SstDivOneLr", sci(a_best[0])))
    clip = sst.get("gw_row_clip", {})                                     # step cap: stable at AdamW's best lr?
    at = [mean([r["val_acc"] for r in rs]) for s_, rs in clip.items() if s_[0] == a_best[0]]
    out.append(tex("SstClipAtAdamLr", f"{max(at):.1f}" if at else "--"))
    c_at = {s_: rs for s_, rs in clip.items() if s_[0] == a_best[0]}          # its curve, for the SST-2 panel
    plots.append(f"\\def\\SstCurveClip{{{mcurve(c_at[best_setting(c_at, 'val_acc', max)]) if c_at else '(0,50)'}}}")
    bad = sorted({s_[0] for s_, rs in clip.items() if min(r["val_acc"] for r in rs) < 60})
    out.append(tex("SstClipDivLr", " and ".join(sci(x) for x in bad) if bad else "--"))

    rows = []
    for v, lab, state in ROWS:
        if v not in cells: continue
        rows.append(f"{lab} & {state} & " + " & ".join(cells[v].get(t, "--") for t in TASKS) + " \\\\")
    out.append("\\newcommand{\\MainRows}{" + "\n".join(rows) + "}")
    out.append(tex("NSeeds", 2))
    open(os.path.join(HERE, "results.tex"), "w").write("% generated by make_results.py, do not edit\n" + "\n".join(out + plots) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    assert variant({"opt": "gaussw", "tau": 1.0, "norm": "row", "clip": 1.0, "mode": "outward", "normalize": False}, "bench5") == "gw_row_clip"
    assert variant({"opt": "gaussw", "tau": 2.0, "mode": "outward", "normalize": False}, "bench2") == "gaussadamw"
    assert variant({"opt": "gaussw", "tau": math.inf, "norm": "row"}, "bench4") == "noGauss"
    assert sci(5e-05) == "$5\\cdot10^{-5}$" and sci(1e-4) == "$10^{-4}$"
    assert best_setting({1: [{"m": float("nan")}], 2: [{"m": 1.0}]}, "m", min) == 2
    main()
