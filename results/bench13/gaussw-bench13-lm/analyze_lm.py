"""bench13 stage 1 analysis (PROTOCOL.md "bench13 stage 1"). Reads JSON only. python3 -I bench13_lm.py <dir>"""
import json, math, os, sys
D = sys.argv[1]
INF = float("inf")
STATS = ["tstd", "rstd", "tmad", "rmad"]  # order = tie preference: std before mad, tensor before row
GW_LRS, AW_LRS = (0.002, 0.004, 0.008), (0.002, 0.004, 0.008, 0.016)

def load(name):
    p = os.path.join(D, name + ".json")
    if not os.path.exists(p): return None
    with open(p) as f: return json.load(f)

def tl(j):
    if j is None: return INF
    x = j.get("tune_loss")
    return x if isinstance(x, (int, float)) and math.isfinite(x) else INF

gw = {(k, tau, lr): load(f"lm_A2{k}_tau{tau}_lr{lr:g}_s0") for k in STATS for tau in (1, 2) for lr in GW_LRS}
ab = {lr: load(f"lm_A2B_lr{lr:g}_s0") for lr in GW_LRS}
aw = {(wd, b, lr): load(f"lm_adamw_wd{wd:g}_b{b:g}_lr{lr:g}_s0") for wd in (0.03, 0.1, 0.3) for b in (0.95, 0.99) for lr in AW_LRS}
assert len(gw) == 24 and len(ab) == 3 and len(aw) == 24
for name, g in (("gaussw", gw), ("A2B", ab), ("adamw", aw)):
    bad = [k for k, j in g.items() if tl(j) == INF]
    print(name, "missing/NaN:", bad or "none")
f = lambda j: "missing" if j is None else ("NaN" if tl(j) == INF else f"{tl(j):.4f}")
v = lambda j: "-" if j is None or not isinstance(j.get("val_loss"), (int, float)) else f"{j['val_loss']:.4f}"

print("\nGaussW family tune_loss (test val_loss in brackets)")
for k in STATS:
    for tau in (1, 2):
        print(f"| {k} | {tau} | " + " | ".join(f"{f(gw[k, tau, lr])} ({v(gw[k, tau, lr])})" for lr in GW_LRS) + " |")
print("\nA2+B\n| " + " | ".join(f"{f(ab[lr])} ({v(ab[lr])})" for lr in GW_LRS) + " |")
print("\nAdamW")
for wd in (0.03, 0.1, 0.3):
    for b in (0.95, 0.99):
        print(f"| {wd} | {b} | " + " | ".join(f"{f(aw[wd, b, lr])} ({v(aw[wd, b, lr])})" for lr in AW_LRS) + " |")

# ties -> lower lr, then tau 1, then std, then per tensor
gkey = lambda k: (tl(gw[k]), k[2], k[1], "mad" in k[0], k[0][0] == "r")
bg = min(gw, key=gkey); ba = min(aw, key=lambda k: (tl(aw[k]), k[2], k[0], k[1])); bb = min(ab, key=lambda lr: (tl(ab[lr]), lr))
G, A = tl(gw[bg]), tl(aw[ba])
print(f"\nbest GaussW {bg} {G:.4f} test {v(gw[bg])} lr-edge={bg[2] in (GW_LRS[0], GW_LRS[-1])} tau-edge=True(2 values)")
print("sorted GaussW:", [(k, round(tl(gw[k]), 4)) for k in sorted(gw, key=gkey)][:6])
print(f"best A2+B lr {bb} {tl(ab[bb]):.4f} test {v(ab[bb])} edge={bb in (GW_LRS[0], GW_LRS[-1])}")
print(f"best AdamW {ba} {A:.4f} test {v(aw[ba])} lr-edge={ba[2] in (AW_LRS[0], AW_LRS[-1])} wd-edge={ba[0] in (0.03, 0.3)}")
print("sorted AdamW:", [(k, round(tl(aw[k]), 4)) for k in sorted(aw, key=lambda k: tl(aw[k]))][:6])
print(f"\nDROP TEST: {'GO' if G < 0.715 else 'NO-GO'}  best GaussW {G:.4f} vs 0.715; gap to best AdamW {G - A:+.4f}; A2+B gap {tl(ab[bb]) - A:+.4f}")
bt = bg[1]
for lvl in "tr":
    s = min(tl(gw[lvl + "std", bt, lr]) for lr in GW_LRS); m = min(tl(gw[lvl + "mad", bt, lr]) for lr in GW_LRS)
    print(f"MAD rule, level {lvl}, tau {bt}: best-lr std {s:.4f} mad {m:.4f} std-mad {s - m:+.4f} kept={s - m > 0.004}")
    for lr in GW_LRS:
        print(f"   lr {lr}: std-mad {tl(gw[lvl + 'std', bt, lr]) - tl(gw[lvl + 'mad', bt, lr]):+.4f}")
print("A2 itself (tstd tau1):", [f(gw["tstd", 1, lr]) for lr in GW_LRS])
# sanity: recorded args vs file name, and extra descriptive fields
j = gw[bg]; print("\nkeys:", sorted(k for k in j if k not in ("curve", "train_curve")))
print({k: j[k] for k in j if k not in ("curve", "train_curve")})
