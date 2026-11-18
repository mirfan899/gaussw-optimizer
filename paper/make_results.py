"""Turns ../results/bench*/ JSONs into results.tex (macros, table rows, plot coordinates).
Never hand-write numbers in main.tex; rerun:  python3 make_results.py"""
import glob, json, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
METRIC = {"gpt": ("val_loss", min), "cifar": ("test_acc", max), "sst2": ("val_acc", max)}   # final metric, better


def label(c):
    if c["opt"] == "adamw": return f"AdamW (wd {c['wd']:g})"
    return f"GaussW {c['mode']}, $\\tau={c['tau']:g}$" + (", norm." if c["normalize"] else "")


def load():
    """{task: {variant: {lr: [runs]}}}, a variant being optimizer + its non-lr settings."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for f in glob.glob(os.path.join(RES, "bench*", "*.json")):
        d = json.load(open(f))
        if "config" not in d: continue
        c = d["config"]; out[c["task"]][label(c)][c["lr"]].append(d)
    return out


def mean(x): return sum(x) / len(x)
def sd(x): return (sum((v - mean(x)) ** 2 for v in x) / max(1, len(x) - 1)) ** 0.5


def mean_curve(runs):
    """Average the per-seed learning curves (same eval steps)."""
    return [(runs[0]["curve"][i][0], mean([r["curve"][i][1] for r in runs])) for i in range(len(runs[0]["curve"]))]


def steps_to(curve, target, better):
    """First eval step whose value reaches the target (None if never)."""
    for s, v in curve:
        if (v <= target + 1e-9) if better is min else (v >= target - 1e-9): return s
    return None


def best_lr(lrs, key, better):
    """lr with the best mean final metric over seeds."""
    return better(lrs, key=lambda lr: mean([r[key] for r in lrs[lr]]))


def zcol(task, runs):
    """max |z| of weights; not reported for DistilBERT, whose pretrained embeddings dominate it"""
    return "--" if task == "sst2" else f"{mean([r['max_abs_z'] for r in runs]):.1f}"


def tex(name, v): return f"\\newcommand{{\\{name}}}{{{v}}}"


def main():
    data, out, plots = load(), [], []
    TAG = {"gpt": "Gpt", "cifar": "Cf", "sst2": "Sst"}
    for task, variants in sorted(data.items()):
        key, better = METRIC[task]; fmt = ".3f" if task == "gpt" else ".1f"
        best = {v: best_lr(lrs, key, better) for v, lrs in variants.items()}
        fin = {v: [r[key] for r in variants[v][best[v]]] for v in variants}
        curves = {v: mean_curve(variants[v][best[v]]) for v in variants}
        adam = [v for v in variants if v.startswith("AdamW")]
        ref = better(adam, key=lambda v: mean(fin[v]))                     # best tuned AdamW (any weight decay)
        target = mean(fin[ref]) if task != "gpt" else min(min(c for _, c in curves[v]) for v in adam)
        # gpt: AdamW overfits, so its target is the lowest loss it reaches at ANY eval step, any lr, any wd
        if task == "gpt":
            peak = {v: min(min(c for _, c in mean_curve(rs)) for rs in variants[v].values()) for v in adam}
            target = min(peak.values())
            curves_all = {v: min((mean_curve(rs) for rs in variants[v].values()),
                                 key=lambda c: steps_to(c, target, better) or 1e9) for v in variants}
        else:
            curves_all = curves
        ref_steps = steps_to(curves_all[ref] if task != "gpt" else min(
            (curves_all[v] for v in adam), key=lambda c: steps_to(c, target, better) or 1e9), target, better)
        rows = []
        order = sorted(variants, key=lambda v: (not v.startswith("AdamW"), v))
        for v in order:
            st = steps_to(curves_all[v], target, better)
            sp = f"{ref_steps / st:.2f}$\\times$" if st else "never"
            r0 = variants[v][best[v]][0]
            rows.append(f"{v} & {best[v]:g} & {mean(fin[v]):{fmt}} $\\pm$ {sd(fin[v]):{fmt}} & "
                        f"{st if st else '--'} & {sp} & {zcol(task, variants[v][best[v]])} \\\\")
        T = TAG[task]
        out.append(f"\\newcommand{{\\{T}Rows}}{{" + "\n".join(rows) + "}")
        out += [tex(f"{T}Target", f"{target:{fmt}}"), tex(f"{T}RefSteps", ref_steps), tex(f"{T}Ref", ref)]
        gw = [v for v in variants if v.startswith("GaussW")]
        top = better(gw, key=lambda v: mean(fin[v]))
        out += [tex(f"{T}AdamBest", f"{mean(fin[ref]):{fmt}}"), tex(f"{T}AdamBestSd", f"{sd(fin[ref]):{fmt}}"),
                tex(f"{T}AdamLr", f"{best[ref]:g}"), tex(f"{T}GwBest", f"{mean(fin[top]):{fmt}}"),
                tex(f"{T}GwBestSd", f"{sd(fin[top]):{fmt}}"), tex(f"{T}GwLr", f"{best[top]:g}"), tex(f"{T}GwName", top),
                tex(f"{T}GwZ", f"{mean([r['max_abs_z'] for r in variants[top][best[top]]]):.1f}"),
                tex(f"{T}AdamZ", f"{mean([r['max_abs_z'] for r in variants[ref][best[ref]]]):.1f}")]
        st = steps_to(curves_all[top], target, better)
        out.append(tex(f"{T}GwSteps", st if st else "--"))
        out.append(tex(f"{T}GwSpeed", f"{ref_steps / st:.2f}" if st else "--"))
        out.append(tex(f"{T}NLr", len(variants[ref])))
        if task == "gpt":
            # learning curves for the figure: AdamW wd 0.1 at its best-peak lr, strongest AdamW, best GaussW
            base = "AdamW (wd 0.1)"
            peak_lr = min(variants[base], key=lambda lr: min(c for _, c in mean_curve(variants[base][lr])))
            pc = mean_curve(variants[base][peak_lr])
            out += [tex("GptPeakLr", f"{peak_lr:g}"), tex("GptPeakStep", min(pc, key=lambda p: p[1])[0]),
                    tex("GptPeakEnd", f"{pc[-1][1]:.2f}"), tex("GptPeakVal", f"{min(c for _, c in pc):.3f}")]
            pv = min(c for _, c in pc)                      # GaussW steps to the wd-0.1 AdamW's best (any lr)
            out.append(tex("GptGwToPeak", min(steps_to(mean_curve(rs), pv, min) or 10**9 for rs in variants[top].values())))
            for name, c in (("CurvePeak", pc), ("CurveRef", curves[ref]), ("CurveGw", curves[top])):
                plots.append(f"\\def\\{name}{{" + " ".join(f"({s},{v:.3f})" for s, v in c) + "}")
            # quantization and weight statistics at the selected settings
            for v, tag in ((base, "Base"), (ref, "Ref"), (top, "Gw")):
                lr = peak_lr if v == base else best[v]; rs = variants[v][lr]
                gap = mean([r["val_loss_w4"] - r["val_loss"] for r in rs])
                out += [tex(f"Q{tag}Loss", f"{mean([r['val_loss'] for r in rs]):.3f}"),
                        tex(f"Q{tag}Wf", f"{mean([r['val_loss_w4'] for r in rs]):.3f}"), tex(f"Q{tag}Gap", f"{gap:.3f}"),
                        tex(f"Q{tag}Kurt", f"{mean([r['kurtosis_mean'] for r in rs]):.2f}"),
                        tex(f"Q{tag}Z", f"{mean([r['max_abs_z'] for r in rs]):.1f}"), tex(f"Q{tag}Lr", f"{lr:g}")]
    out.append(tex("NSeeds", len(next(iter(next(iter(data["gpt"].values())).values())))))
    open(os.path.join(HERE, "results.tex"), "w").write("% generated by make_results.py, do not edit\n" + "\n".join(out + plots) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    c = [(1, 3.0), (2, 2.0), (3, 1.5)]
    assert steps_to(c, 2.0, min) == 2 and steps_to(c, 1.0, min) is None and steps_to([(1, 80), (2, 90)], 85, max) == 2
    assert best_lr({1: [{"m": 2.0}], 2: [{"m": 1.0}]}, "m", min) == 2
    main()
