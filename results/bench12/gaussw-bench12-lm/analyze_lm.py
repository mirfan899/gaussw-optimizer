import json,sys,math,statistics as st
d=sys.argv[1]; T=2.365; S=range(1,9)
L=lambda n: json.load(open(f"{d}/{n}.json"))
M=["adamw","P","A1","A2","B","Bng"]
R={m:[L(f"lm_{m}_s{s}") for s in S] for m in M}
keys=["tune","mode","floor","holdout","task","steps","batch","seconds"]
for m in M:
    cs=[r["config"] for r in R[m]]
    assert [c["seed"] for c in cs]==list(S),m
    c=dict(cs[0]); c.pop("seed",None); c.pop("out",None)
    for o in cs: 
        o=dict(o); o.pop("seed",None); o.pop("out",None); assert o==c,(m,o,c)
    print("CFG",m,{k:v for k,v in c.items() if v not in (None,False,0.0,"hard")})
def ci(x):
    n=len(x); mu=st.mean(x); h=T*st.stdev(x)/math.sqrt(n); return mu,mu-h,mu+h
def row(a,b,k="val_loss"):
    x=[p[k]-q[k] for p,q in zip(R[a],R[b])]; mu,lo,hi=ci(x)
    v="excludes 0" if lo>0 or hi<0 else "includes 0"
    return f"| {a} - {b} | {mu:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {v} | {sum(1 for i in x if i<0)}/8 |"
print("\n| method | lr | test loss mean | std | min | max | held-out | train loss | 4-bit test loss | kurtosis mean | max abs z | s/run |")
for m in M:
    g=lambda k:[r[k] for r in R[m]]; v=g("val_loss")
    assert all(x==x for x in v)
    print(f"| {m} | {R[m][0]['config']['lr']:g} | {st.mean(v):.4f} | {st.stdev(v):.4f} | {min(v):.4f} | {max(v):.4f} | {st.mean(g('tune_loss')):.4f} | {st.mean(g('train_loss')):.4f} | {st.mean(g('val_loss_w4')):.4f} | {st.mean(g('kurtosis_mean')):.2f} | {st.mean(g('max_abs_z')):.2f} | {st.mean(g('seconds')):.0f} |")
print("\n| difference (test loss) | mean | 95% CI | | seeds first is lower |")
for a,b in [("P","adamw"),("A1","adamw"),("A2","adamw"),("B","adamw"),("A1","P"),("A2","P"),("B","P"),("B","Bng")]: print(row(a,b))
print("\ntrain_loss diffs (descriptive)")
for a,b in [("P","adamw"),("B","adamw"),("A2","adamw"),("B","Bng")]: print(row(a,b,"train_loss"))
print("\nper seed val_loss"); 
for m in M: print(m,[round(r["val_loss"],4) for r in R[m]])
print("\nstage1 (seed 0): tune_loss / val_loss")
for m in M[:5]:
    print(m,[(lr,round(L(f"lm_{m}_lr{lr:g}_s0")["tune_loss"],4),round(L(f"lm_{m}_lr{lr:g}_s0")["val_loss"],4)) for lr in (5e-4,1e-3,2e-3,4e-3)])
for k in ("tauwarm","madrow"):
    x=L(f"lm_screen_{k}_s0"); print(k,x["tune_loss"],x["val_loss"],x["seconds"],{a:b for a,b in x["config"].items() if b not in (None,False,0.0,"hard")})
x=L("lm_P_lr0.001_s0"); print("P ref",x["tune_loss"],x["val_loss"],x["seconds"])
print("total GPU h",sum(json.load(open(f))["seconds"] for f in __import__("glob").glob(d+"/lm_*.json"))/3600)
