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
    tail = ("_row" if c.get("norm", "tensor") == "row" else "") + ("_clip" if c.get("clip") else "")
    if math.isinf(c["tau"]): return "noGauss" + tail                  # same optimizer without the Gaussian
    return f"gw_{c.get('norm', 'tensor')}" + ("_clip" if c.get("clip") else "")


def load():
    """{task: {variant: {(lr, tau, wd, clip, norm): [runs]}}}"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for f in sorted(glob.glob(os.path.join(RES, "bench*", "*.json"))):
        if int(os.path.basename(os.path.dirname(f))[5:]) >= 8: continue      # bench8+ are protocol runs, see confirm()
        d = json.load(open(f)); c = d.get("config")
        if not c: continue
        v = variant(c, os.path.basename(os.path.dirname(f)))
        if v: out[c["task"]][v][(c["lr"], c["tau"], c["wd"], c.get("clip"), c.get("norm", "tensor"))].append(d)
    return out


def mean(x): return sum(x) / len(x)
def sd(x): return (sum((v - mean(x)) ** 2 for v in x) / max(1, len(x) - 1)) ** 0.5


def best_setting(settings, key, better):
    """Setting with the best mean final metric over seeds 0-1 (every setting has them; seed 2 was run only at the
    chosen settings, so it confirms rather than selects); diverged runs (NaN) count as worst."""
    score = lambda s: mean([r[key] if r[key] == r[key] else (math.inf if better is min else -math.inf)
                            for r in settings[s] if r.get("config", {}).get("seed", 0) < 2] or [r[key] for r in settings[s]])
    return better(settings, key=score)


def sci(x):
    """5e-05 -> $5\\cdot10^{-5}$, 0.0001 -> $10^{-4}$"""
    e = math.floor(math.log10(x)); m = x / 10 ** e
    return f"$10^{{{e}}}$" if abs(m - 1) < 1e-9 else f"${m:g}\\cdot10^{{{e}}}$"


def tex(name, v): return f"\\newcommand{{\\{name}}}{{{v}}}"


# two-sided 95% Student-t quantiles; Welch degrees of freedom are rounded down (conservative)
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def welch_ci(a, b):
    """Mean difference a - b and its 95% Welch confidence interval."""
    va, vb = sd(a) ** 2 / len(a), sd(b) ** 2 / len(b); se = (va + vb) ** 0.5
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    t = T95.get(max(1, math.floor(df)), 2.0); diff = mean(a) - mean(b)
    return diff, diff - t * se, diff + t * se


def curve_mean(runs): return [(runs[0]["curve"][i][0], mean([r["curve"][i][1] for r in runs])) for i in range(len(runs[0]["curve"]))]
def kurt(runs):
    v = f"{mean([x['kurtosis_mean'] for x in runs]):.2f}"
    return "$" + ("0.00" if v == "-0.00" else v) + "$"
def coords(c): return " ".join(f"({s},{v:.3f})" for s, v in c)


ROWS = [("adamw", "AdamW", 2), ("sgd", "SGD with momentum", 1),
        ("gaussadamw", "Gaussian multiplier on AdamW", 2),
        ("noGauss", "Per-tensor, no Gaussian ($\\tau=\\infty$)", 1), ("gw_tensor", "GaussW, per-tensor", 1),
        ("noGauss_row", "Per-row, no Gaussian ($\\tau=\\infty$)", 1), ("gw_row", "GaussW, per-row", 1),
        ("gw_row_clip", "GaussW, per-row, step cap", 1)]
CODE = {"adamw": "Adam", "sgd": "Sgd", "gaussadamw": "Ga", "noGauss": "Inf", "noGauss_row": "InfRow",
        "noGauss_row_clip": "InfRowClip", "gw_tensor": "Ten", "gw_row": "Row", "gw_row_clip": "Clip"}
TNAME = {"gpt": "Gpt", "cifar": "Cf", "sst2": "Sst"}



def confirm():
    """Pre-registered confirmation (PROTOCOL.md): bench9 seeds 1-3 plus bench10 seeds 4-8, test scored once, settings fixed on held-out
    data in bench8. Paired over seeds; 95% t interval of the mean difference. 'adv' = how much better GaussW is (positive = better)."""
    CT = {"gpt": ("val_loss", min, ".3f"), "cifar": ("test_acc", max, ".2f"), "sst2": ("val_acc", max, ".2f")}
    OPTS = (("gw", "Gw"), ("adamw", "Aw"), ("sgd", "Sg")); out, plots, rows, nseeds = [], [], [], set()
    for t, (key, better, f) in CT.items():
        T = TNAME[t]; vals = {o: {} for o, _ in OPTS}; runs = {o: {} for o, _ in OPTS}
        for o, _ in OPTS:
            for b in ("bench9", "bench10"):
                for fn in glob.glob(os.path.join(RES, b, f"{t}_{o}_s*.json")):
                    d_ = json.load(open(fn))
                    runs[o][d_["config"]["seed"]] = d_
                    vals[o][d_["config"]["seed"]] = d_[key]
        seeds = sorted(set.intersection(*[set(v) for v in vals.values()]))
        if not seeds: continue
        n = len(seeds); nseeds.add(n); out.append(tex(f"Cg{T}N", str(n)))
        v = {o: [vals[o][s_] for s_ in seeds] for o, _ in OPTS}
        cell = {}
        for o, C in OPTS:
            c_ = runs[o][seeds[0]]["config"]
            out += [tex(f"Cg{T}{C}", f"{mean(v[o]):{f}}"), tex(f"Cg{T}{C}Sd", f"{sd(v[o]):{f}}"),
                    tex(f"Cg{T}{C}Lr", sci(c_["lr"])), tex(f"Cg{T}{C}Wd", f"{c_['wd']:g}")]
            if o == "gw": out.append(tex(f"Cg{T}GwTau", f"{c_['tau']:g}"))
            cell[o] = f"{mean(v[o]):{f}}{{\\scriptsize$\\pm${sd(v[o]):{f}}}}"
        sign = 1 if better is max else -1; row = [{"gpt": "GPT loss $\\downarrow$", "cifar": "CIFAR-10 $\\uparrow$", "sst2": "SST-2 $\\uparrow$"}[t]]
        row += [cell["gw"], cell["adamw"], cell["sgd"]]
        for o, C in OPTS[1:]:
            d = [a - b for a, b in zip(v["gw"], v[o])]; m = mean(d); h = T95.get(n - 1, 2.0) * sd(d) / n ** 0.5
            out += [tex(f"Cg{T}D{C}", f"${m:+{f}}$"), tex(f"Cg{T}D{C}CI", f"$[{m - h:+{f}}, {m + h:+{f}}]$")]
            row.append(f"${m:+{f}}$ $[{m - h:+{f}}, {m + h:+{f}}]$")
            plots.append(f"\\def\\CgPlot{T}{C}{{({sign * m:.4f},{1 if C == 'Aw' else 2}) +- ({h:.4f},0)}}")
            ex = (m - h > 0) if better is max else (m + h < 0)
            out.append(tex(f"Cg{T}Ex{C}", "excludes" if (m - h > 0 or m + h < 0) else "includes"))
        rows.append(" & ".join(row) + " \\\\")
        # pre-registered ablation (bench11): GaussW at its chosen setting with tau = infinity, seeds 1-8
        ng_runs = {d_["config"]["seed"]: d_ for fn in glob.glob(os.path.join(RES, "bench11", f"{t}_nogauss_s*.json")) for d_ in [json.load(open(fn))]}
        ng = {s_: d_[key] for s_, d_ in ng_runs.items()}
        sn = sorted(set(ng) & set(vals["gw"]))
        if len(sn) > 1:
            d = [vals["gw"][x] - ng[x] for x in sn]; m = mean(d); h = T95.get(len(d) - 1, 2.0) * sd(d) / len(d) ** 0.5
            out += [tex(f"Cg{T}Ng", f"{mean([ng[x] for x in sn]):{f}}"), tex(f"Cg{T}DNg", f"${m:+{f}}$"),
                    tex(f"Cg{T}DNgCI", f"$[{m - h:+{f}}, {m + h:+{f}}]$"),
                    tex(f"Cg{T}ExNg", "excludes" if (m - h > 0 or m + h < 0) else "includes")]
            if t == "gpt": out.append(tex("CgNgN", str(len(sn))))
        if t in ("gpt", "sst2"):
            for C, rs_ in [("Gw", [runs["gw"][x] for x in seeds]), ("Aw", [runs["adamw"][x] for x in seeds]),
                           ("Sg", [runs["sgd"][x] for x in seeds]), ("Ng", [ng_runs[x] for x in sn])]:
                if not rs_: continue
                out += [tex(f"Cg{T}Q{C}Kurt", kurt(rs_)),
                        tex(f"Cg{T}Q{C}Z", f"{mean([x['max_abs_z'] for x in rs_]):.1f}")]
                if t == "gpt":
                    out.append(tex(f"CgQ{C}Gap", f"{mean([x['val_loss_w4'] - x['val_loss'] for x in rs_]):.3f}"))
                    out += [tex(f"CgQ{C}Kurt", kurt(rs_)),
                            tex(f"CgQ{C}Z", f"{mean([x['max_abs_z'] for x in rs_]):.1f}")]
    out.append("\\newcommand{\\ConfRows}{" + "\n".join(rows) + "}")
    out.append(tex("CgSeeds", "/".join(str(x) for x in sorted(nseeds))))
    mf = os.path.join(HERE, "..", "mem_measure.json")
    if os.path.exists(mf):
        for r in json.load(open(mf)):
            T = TNAME[r["task"]]
            out += [tex(f"Mem{T}Aw", f"{r['adamw_MB']:.1f}"), tex(f"Mem{T}Gw", f"{r['gaussw_MB']:.1f}"), tex(f"Mem{T}Params", f"{r['param_MB']:.1f}")]
    return out + plots

def paired(a, b, seeds, f):
    """Mean of a - b over the seeds and its 95% t-interval (paired by seed): (mean, lo, hi, '$+m$', '$[lo, hi]$')."""
    d = [a[x] - b[x] for x in seeds]; m = mean(d); h = T95[len(d) - 1] * sd(d) / len(d) ** 0.5
    ms = f"{m:+{f}}"; ms = ms[1:] if float(ms) == 0 else ms                  # "-0.00" -> "0.00"
    return m, m - h, m + h, f"${ms}$", f"$[{m - h:+{f}}, {m + h:+{f}}]$"


def bench14():
    """One-pass LM of the paper's GaussW (bench12, seeds 1-8) and the pre-registered bench14 confirmation of the
    prenorm-MAD variant C (seeds 9-16; arms AdamW, P = paper GaussW, C, Cng = C with tau = infinity). Macros Tw* / Fo*."""
    out, rows = [], []
    def arm(folder, t, a, key):
        runs = {d_["config"]["seed"]: d_ for fn in sorted(glob.glob(os.path.join(RES, folder, f"{t}_{a}_s*.json")))
                for d_ in [json.load(open(fn))] if d_["config"]["seed"] > 0}
        assert all(r[key] == r[key] for r in runs.values()), (folder, t, a)      # no NaN
        return runs
    # bench12: paper GaussW (P) against AdamW on the one-pass LM
    b12 = os.path.join("bench12", "gaussw-bench12-lm")
    P, A = arm(b12, "lm", "P", "val_loss"), arm(b12, "lm", "adamw", "val_loss")
    sn = sorted(set(P) & set(A)); assert sn == list(range(1, 9)), sn
    m, lo, hi, ms, ci = paired({x: P[x]["val_loss"] for x in sn}, {x: A[x]["val_loss"] for x in sn}, sn, ".3f")
    assert lo > 0, "main.tex says AdamW is ahead of the paper's GaussW on the LM (bench12)"
    out += [tex("TwLmN", str(len(sn))), tex("TwLmP", f"{mean([P[x]['val_loss'] for x in sn]):.3f}"),
            tex("TwLmAw", f"{mean([A[x]['val_loss'] for x in sn]):.3f}"), tex("TwLmDAw", ms), tex("TwLmDAwCI", ci),
            tex("TwLmPTrain", f"{mean([P[x]['train_loss'] for x in sn]):.3f}"),
            tex("TwLmAwTrain", f"{mean([A[x]['train_loss'] for x in sn]):.3f}"),
            tex("TwLmPLr", sci(P[sn[0]]["config"]["lr"])), tex("TwLmAwLr", sci(A[sn[0]]["config"]["lr"]))]
    # bench13 stage 1: size of the family C was chosen from (one seed, held-out loss)
    fam = glob.glob(os.path.join(RES, "bench13", "gaussw-bench13-lm", "lm_A2[rt]*_s0.json"))
    out += [tex("ThFamN", str(len(fam))),
            tex("ThAwN", str(len(glob.glob(os.path.join(RES, "bench13", "gaussw-bench13-lm", "lm_adamw_*_s0.json")))))]
    # bench14
    FT = (("gpt", "bench14/gaussw-bench14-gptcifar", "val_loss", min, ".3f", "GPT loss $\\downarrow$"),
          ("cifar", "bench14/gaussw-bench14-gptcifar", "test_acc", max, ".2f", "CIFAR-10 $\\uparrow$"),
          ("sst2", "bench14/gaussw-bench14-sst2", "val_acc", max, ".2f", "SST-2 $\\uparrow$"),
          ("lm", "bench14/gaussw-bench14-lm", "val_loss", min, ".3f", "LM loss $\\downarrow$"))
    verdict = {}
    for t, folder, key, better, f, label in FT:
        T = dict(TNAME, lm="Lm")[t]
        R = {a: arm(folder, t, a, key) for a in ("adamw", "P", "C", "Cng")}
        seeds = sorted(set.intersection(*[set(r) for r in R.values()]))
        assert seeds == list(range(9, 17)), (t, seeds)                         # complete, as pre-registered
        v = {a: {x: R[a][x][key] for x in seeds} for a in R}
        for a, C in (("adamw", "Aw"), ("P", "P"), ("C", "C"), ("Cng", "Ng")):
            out += [tex(f"Fo{T}{C}", f"{mean(list(v[a].values())):{f}}"), tex(f"Fo{T}{C}Sd", f"{sd(list(v[a].values())):{f}}")]
        cells = []
        for a, b, C in (("C", "adamw", "DAw"), ("C", "Cng", "DNg"), ("C", "P", "DP"), ("P", "adamw", "PDAw")):
            m, lo, hi, ms, ci = paired(v[a], v[b], seeds, f)
            good = (lo > 0) if better is max else (hi < 0); bad = (hi < 0) if better is max else (lo > 0)
            verdict[t, C] = "better" if good else "worse" if bad else "tie"
            out += [tex(f"Fo{T}{C}", ms), tex(f"Fo{T}{C}CI", ci)]
            if C in ("DAw", "DNg"): cells.append(f"{ms} {ci}")
        cc, ca = R["C"][seeds[0]]["config"], R["adamw"][seeds[0]]["config"]
        out += [tex(f"Fo{T}CLr", sci(cc["lr"])), tex(f"Fo{T}AwLr", sci(ca["lr"])), tex(f"Fo{T}AwWd", f"{ca['wd']:g}"),
                tex(f"Fo{T}AwBeta", f"{ca['beta2']:g}"), tex(f"Fo{T}CTau", f"{cc['tau']:g}")]
        if "train_loss" in R["C"][seeds[0]]:
            out += [tex(f"Fo{T}{C}Train", f"{mean([R[a][x]['train_loss'] for x in seeds]):.3f}")
                    for a, C in (("adamw", "Aw"), ("P", "P"), ("C", "C"), ("Cng", "Ng"))]
        if t == "sst2":                                                        # cost of the per-tensor medians
            out.append(tex("FoSstCSlow", f"{mean([R['C'][x]['seconds'] for x in seeds]) / mean([R['Cng'][x]['seconds'] for x in seeds]):.1f}"))
        rows.append(" & ".join([label] + [f"{mean(list(v[a].values())):{f}}" for a in ("adamw", "P", "C", "Cng")] + cells) + " \\\\")
    out.append(tex("FoSeeds", str(len(seeds))))
    # the prose of main.tex (sec:variant, abstract, limitations, conclusion) states these readings: fail if the data change
    want = {("gpt", "DAw"): "worse", ("cifar", "DAw"): "better", ("sst2", "DAw"): "tie", ("lm", "DAw"): "worse",
            ("gpt", "DNg"): "better", ("cifar", "DNg"): "better", ("sst2", "DNg"): "tie", ("lm", "DNg"): "better",
            ("gpt", "DP"): "worse", ("cifar", "DP"): "better", ("sst2", "DP"): "better", ("lm", "DP"): "better",
            ("gpt", "PDAw"): "worse", ("cifar", "PDAw"): "tie", ("sst2", "PDAw"): "worse", ("lm", "PDAw"): "worse"}
    assert verdict == want, {k: (verdict[k], want[k]) for k in want if verdict[k] != want[k]}
    out.append("\\newcommand{\\FoRows}{" + "\n".join(rows) + "}")
    return out

def main():
    data, out, plots = load(), [], []
    cells, budget, res_all, seeds = defaultdict(dict), defaultdict(dict), {}, set()
    for task in TASKS:
        key, better, fmt = METRIC[task]; T = TNAME[task]
        res = {}
        for v, settings in data[task].items():
            s = best_setting(settings, key, better); runs = settings[s]
            vals = [r[key] for r in runs]
            res[v] = dict(m=mean(vals), sd=sd(vals), lr=s[0], tau=s[1], wd=s[2], clip=s[3], runs=runs, vals=vals)
            lrs = sorted({x[0] for x in settings})
            edge = len(lrs) > 1 and s[0] in (lrs[0], lrs[-1])
            budget[v][task] = f"{len(settings)}" + ("$^\\dagger$" if edge or len(lrs) == 1 else "")
            seeds.update(len(rs) for rs in settings.values())
        res_all[task] = res
        top = better((v for v in res if v in dict((r[0], 1) for r in ROWS)), key=lambda v: res[v]["m"])
        for v, r in res.items():
            cell = f"{r['m']:{fmt}}{{\\scriptsize$\\pm${r['sd']:{fmt}}}}"
            cells[v][task] = f"\\textbf{{{cell}}}" if v == top else cell
            V = CODE[v]
            out += [tex(f"{T}{V}", f"{r['m']:{fmt}}"), tex(f"{T}{V}Sd", f"{r['sd']:{fmt}}"), tex(f"{T}{V}Lr", sci(r['lr'])),
                    tex(f"{T}{V}Tau", f"{r['tau']:g}"), tex(f"{T}{V}Wd", f"{r['wd']:g}"), tex(f"{T}{V}Cap", f"{r['clip']:g}" if r['clip'] else "--"),
                    tex(f"{T}{V}Z", "--" if task == "sst2" else f"{mean([x['max_abs_z'] for x in r['runs']]):.1f}")]
            if task == "gpt":
                q = r["runs"]
                out += [tex(f"Q{V}Gap", f"{mean([x['val_loss_w4'] - x['val_loss'] for x in q]):.3f}"),
                        tex(f"Q{V}Kurt", kurt(q))]
                plots.append(f"\\def\\Curve{V}{{{coords(curve_mean(q))}}}")
        # paired-free comparisons against AdamW: difference and 95% Welch CI
        sign = 1 if better is max else -1
        for v in ("gw_tensor", "gw_row", "gw_row_clip"):
            if v in res and "adamw" in res:
                dlt, lo, hi = welch_ci(res[v]["vals"], res["adamw"]["vals"])
                f2 = ".3f" if task == "gpt" else ".1f"
                out += [tex(f"D{T}{CODE[v]}", f"${dlt:+{f2}}$"), tex(f"D{T}{CODE[v]}CI", f"$[{lo:+{f2}}, {hi:+{f2}}]$")]
        if task == "sst2":
            div = sorted({s[0] for v in ("gw_tensor", "gw_row", "noGauss", "noGauss_row") for s, rs in data[task].get(v, {}).items() if mean([x[key] for x in rs]) < 60})
            out.append(tex("SstDivLr", " and ".join(sci(x) for x in div) if div else "--"))

    # ---- GPT: AdamW at GaussW's weight decay, and how early stopping would change AdamW
    g = data["gpt"]["adamw"]; gw_wd = res_all["gpt"]["gw_tensor"]["wd"]
    same_wd = {s: rs for s, rs in g.items() if s[2] == gw_wd}
    s_def = best_setting(same_wd, "val_loss", min); c_def = curve_mean(same_wd[s_def])
    plots.append(f"\\def\\CurveAdamDef{{{coords(c_def)}}}")
    out += [tex("GptAdamDefWd", f"{gw_wd:g}"), tex("GptAdamDefLr", sci(s_def[0])), tex("GptAdamDef", f"{c_def[-1][1]:.3f}"),
            tex("QAdamDefKurt", kurt(same_wd[s_def])),
            tex("QAdamDefGap", f"{mean([x['val_loss_w4'] - x['val_loss'] for x in same_wd[s_def]]):.3f}"),
            tex("GptAdamDefZ", f"{mean([x['max_abs_z'] for x in same_wd[s_def]]):.1f}")]
    mins = {s: min(v for _, v in curve_mean(rs)) for s, rs in g.items()}
    out.append(tex("GptAdamEarlyStop", f"{min(mins.values()):.3f}"))          # best validation loss AdamW reaches at any step
    over = sorted({s[0] for s, rs in g.items() if curve_mean(rs)[-1][1] - mins[s] > 0.05})
    out.append(tex("GptAdamOverfitLr", sci(over[0]) if over else "--"))       # smallest lr at which AdamW overfits
    allover = over and all(curve_mean(rs)[-1][1] - mins[s] > 0.05 for s, rs in g.items() if s[0] >= over[0])
    out.append(tex("GptAdamOverfitAll", "every" if allover else "some"))
    # matched ablation: per-tensor GaussW vs the same optimizer without the Gaussian, at every shared learning rate
    for task in ("gpt", "cifar"):
        key, better, fmt = METRIC[task]
        bylr = lambda v: {lr: better(mean([r[key] for r in rs]) for s, rs in data[task][v].items() if s[0] == lr)
                          for lr in {s[0] for s in data[task][v]}}
        a, b = bylr("gw_tensor"), bylr("noGauss"); shared = sorted(set(a) & set(b))
        wins = sum((a[lr] < b[lr]) if better is min else (a[lr] > b[lr]) for lr in shared)
        out += [tex(f"Abl{TNAME[task]}Wins", f"{wins}"), tex(f"Abl{TNAME[task]}N", f"{len(shared)}"),
                tex(f"Abl{TNAME[task]}LoLr", sci(shared[0])), tex(f"Abl{TNAME[task]}HiLr", sci(shared[-1]))]
    out.append(tex("AblGptInfLoLr", sci(min(s[0] for s in data["gpt"]["noGauss"]))))
    # GaussAdamW against AdamW at the same weight decay (its grid only used wd 0.1)
    ga = res_all["gpt"]["gaussadamw"]; out.append(tex("GptGaWdNote", f"{ga['wd']:g}"))

    # ---- figure data
    def mcurve(runs): return coords(curve_mean(runs))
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

    out += confirm()
    tail = bench14()                                                     # appended last: earlier macros keep their order
    rows, brows = [], []
    for v, lab, state in ROWS:
        if v not in cells: continue
        rows.append(f"{lab} & {state} & " + " & ".join(cells[v].get(t, "--") for t in TASKS) + " \\\\")
        brows.append(f"{lab} & " + " & ".join(budget[v].get(t, "--") for t in TASKS) + " \\\\")
    out.append("\\newcommand{\\MainRows}{" + "\n".join(rows) + "}")
    out.append("\\newcommand{\\BudgetRows}{" + "\n".join(brows) + "}")
    out.append(tex("NSeeds", "/".join(str(x) for x in sorted(seeds))))
    open(os.path.join(HERE, "results.tex"), "w").write("% generated by make_results.py, do not edit\n" + "\n".join(out + plots + tail) + "\n")
    print("\n".join(rows)); print("\n".join(brows))


if __name__ == "__main__":
    assert variant({"opt": "gaussw", "tau": 1.0, "norm": "row", "clip": 1.0, "mode": "outward", "normalize": False}, "bench5") == "gw_row_clip"
    assert variant({"opt": "gaussw", "tau": 2.0, "mode": "outward", "normalize": False}, "bench2") == "gaussadamw"
    assert variant({"opt": "gaussw", "tau": math.inf, "norm": "row"}, "bench4") == "noGauss_row"
    assert variant({"opt": "gaussw", "tau": math.inf, "norm": "tensor"}, "bench4") == "noGauss"
    assert sci(5e-05) == "$5\\cdot10^{-5}$" and sci(1e-4) == "$10^{-4}$"
    assert best_setting({1: [{"m": float("nan")}], 2: [{"m": 1.0}]}, "m", min) == 2
    d_, lo_, hi_ = welch_ci([1.0, 3.0], [0.0, 0.0]); assert d_ == 2.0 and lo_ < 0 < hi_
    main()
