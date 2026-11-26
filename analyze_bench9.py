import json,statistics as st
d="results/bench9"
T={"gpt":("val_loss",-1),"cifar":(None,1),"sst2":(None,1)}
for t in ["cifar","sst2"]:
    print(t,{k:v for k,v in json.load(open(f"{d}/{t}_gw_s1.json")).items() if not isinstance(v,(list,dict))})
def q(n):  # t quantile 97.5% df=n-1
    return {2:12.706,3:4.303}[n]
for t in ["gpt","cifar","sst2"]:
    key = "val_loss" if t=="gpt" else None
    rows={}
    for o in ["gw","adamw","sgd"]:
        vals=[]
        for s in (1,2,3):
            j=json.load(open(f"{d}/{t}_{o}_s{s}.json"))
            k=key or next(x for x in j if x in("test_acc","val_acc"))
            vals.append(j[k])
        rows[o]=vals
    print(t,key or k)
    for o,v in rows.items(): print("  ",o,[round(x,4) for x in v],"mean",round(st.mean(v),4),"sd",round(st.stdev(v),4))
    for b in ["adamw","sgd"]:
        diff=[a-c for a,c in zip(rows["gw"],rows[b])]
        m=st.mean(diff);h=q(3)*st.stdev(diff)/3**0.5
        print(f"   gw-{b}: {m:+.4f}  95%CI [{m-h:+.4f},{m+h:+.4f}]")
