"""Optimizer-state memory of AdamW, SGD(momentum) and GaussW on the three bench models.
Counts the bytes of every tensor the optimizer keeps per parameter after one step (CPU, no data needed)."""
import argparse, json, sys, torch
from types import SimpleNamespace as NS
sys.path.insert(0, ".")
from bench import GPT, cnn, make_opt

def models():
    yield "gpt", GPT(65)
    yield "cifar", cnn()
    try:
        from transformers import AutoModelForSequenceClassification
        yield "sst2", AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    except Exception as e:
        print("sst2 model skipped:", repr(e)[:100])

def state_bytes(opt):
    n = 0
    for st in opt.state.values():
        for v in st.values():
            if torch.is_tensor(v): n += v.numel() * v.element_size()
    return n

base = dict(lr=1e-3, wd=0.1, tau=2.0, mode="outward", normalize=False, per_row=False, floor=0.0, stat_beta=0.0,
            no_gauss_bias=False, norm="tensor", clip=None, beta2=0.999,
            clip_mode="hard", prenorm=False, factored=False, tau_warmup=0, dispersion="std")
rows = []
for name, model in models():
    P = sum(p.numel() for p in model.parameters())
    out = {"task": name, "params": P, "param_MB": round(P * 4 / 2**20, 2)}
    for label, extra in [("adamw", dict(opt="adamw")), ("sgd", dict(opt="sgd")), ("gaussw", dict(opt="gaussw")), ("gaussw_row", dict(opt="gaussw", norm="row")),
                         ("gaussw_row_factored", dict(opt="gaussw", norm="row", factored=True))]:
        a = NS(**{**base, **extra}); opt = make_opt(model, a)
        for p in model.parameters(): p.grad = torch.randn_like(p) * 1e-2
        opt.step(); opt.zero_grad()
        out[label + "_MB"] = round(state_bytes(opt) / 2**20, 3)
    rows.append(out); print(json.dumps(out), flush=True)
json.dump(rows, open("mem_measure.json", "w"), indent=1)
