"""Benchmarks GaussW against AdamW and SGD with momentum (GaussAdamW = ablation).
Note: results/bench1-2 were run when --opt gaussw meant what is now gaussadamw.
 Writes one JSON per run with a dense learning curve, so the number of steps
needed to reach a target can be read off afterwards (the main question: does GaussW train in fewer steps?).

  gpt:   character-level GPT on tiny-shakespeare, from scratch (val loss; also 4-bit quantized val loss, kurtosis).
  cifar: small CNN on CIFAR-10, from scratch (test accuracy).
  sst2:  fine-tuning pretrained DistilBERT on SST-2 sentiment (validation accuracy).
  lm:    the same GPT, byte-level (ASCII), on TinyStories in ONE pass (every training character is seen once, so the
         run measures optimisation, not overfitting); test = TinyStories validation split (val loss).

  python bench.py --task gpt --opt gaussw --lr 1e-3 --tau 2 --mode outward --seed 0 --out run.json
"""
import argparse, json, math, os, time, urllib.request
import torch, torch.nn as nn, torch.nn.functional as F
from gaussw import GaussW, GaussAdamW

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- models
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn, self.proj, self.h = nn.Linear(d, 3 * d), nn.Linear(d, d), h
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.attn(self.ln1(x)).split(C, 2)
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
        x = x + self.proj(y)
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, d=256, layers=4, heads=4, block=256):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(block, d)
        self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        return self.head(self.ln(self.blocks(x)))


def cnn():
    c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
    return nn.Sequential(c(3, 64), c(64, 64), nn.MaxPool2d(2), c(64, 128), c(128, 128), nn.MaxPool2d(2),
                         c(128, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10))


# ---------------------------------------------------------------- helpers
def make_opt(model, a):
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    rest = [p for n, p in model.named_parameters() if p.dim() < 2]      # biases and norms: no weight decay
    groups = [dict(params=decay, weight_decay=a.wd), dict(params=rest, weight_decay=0.0)]
    if a.no_gauss_bias and a.opt in ("gaussw", "gaussadamw"):
        groups[1]["tau"] = float("inf")                                  # biases and norms: plain step, no Gaussian
    if a.opt == "adamw":
        return torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, a.beta2))
    if a.opt == "sgd":
        return torch.optim.SGD(groups, lr=a.lr, momentum=0.9)
    gauss = dict(tau=a.tau, mode=a.mode, normalize=a.normalize, per_row=a.per_row, floor=a.floor, stat_beta=a.stat_beta)
    if a.opt == "gaussadamw":                                             # ablation: Gaussian multiplier on AdamW
        return GaussAdamW(groups, lr=a.lr, betas=(0.9, a.beta2), **gauss)
    return GaussW(groups, lr=a.lr, beta=0.9, norm=a.norm, clip=a.clip, clip_mode=a.clip_mode, prenorm=a.prenorm,  # the proposed optimizer
                  factored=a.factored, beta2=a.beta2, tau_warmup=a.tau_warmup, dispersion=a.dispersion, **gauss)


def weight_stats(model):
    """Excess kurtosis and max |z| over Linear/Conv weights (mean across tensors)."""
    ks, zs = [], []
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            w = m.weight.detach().float().flatten()
            z = (w - w.mean()) / w.std()
            ks.append((z ** 4).mean().item() - 3); zs.append(z.abs().max().item())
    return {"kurtosis_mean": sum(ks) / len(ks), "kurtosis_max": max(ks), "max_abs_z": max(zs)}


@torch.no_grad()
def quantize_(model, bits=4):
    """Round-to-nearest symmetric per-output-channel quantization of every Linear weight, in place."""
    q = 2 ** (bits - 1) - 1
    for m in model.modules():
        if isinstance(m, nn.Linear):
            s = m.weight.abs().amax(1, keepdim=True).clamp_min(1e-8) / q
            m.weight.copy_((m.weight / s).round().clamp(-q - 1, q) * s)


def lr_at(i, a):
    w = max(1, a.steps // 20)                                             # linear warmup, cosine decay
    return a.lr * (i + 1) / w if i < w else a.lr * 0.5 * (1 + math.cos(math.pi * (i - w) / (a.steps - w)))


# ---------------------------------------------------------------- tasks
TS_TUNE = 2_000_000                                 # lm: held-out characters right after the training budget


def tinystories(n_train, n_val=2_000_000):
    """First n_train ASCII characters of the TinyStories train split and n_val of its validation split, cached."""
    out = []
    for split, n, path in (("train", n_train, "tinystories_train.txt"), ("validation", n_val, "tinystories_val.txt")):
        if not os.path.exists(path) or os.path.getsize(path) < n:
            from datasets import load_dataset
            parts, k = [], 0
            for ex in load_dataset("roneneldan/TinyStories", split=split, streaming=True):
                t = ex["text"].encode("ascii", "ignore").decode() + "\n\n"; parts.append(t); k += len(t)
                if k >= n: break
            assert k >= n, f"TinyStories {split}: only {k} characters"
            open(path, "w").write("".join(parts))
        out.append(open(path).read()[:n])
    return out


def run_gpt(a):
    T = 256
    if a.task == "lm":                              # one pass: steps * batch disjoint windows, each seen once
        need = a.steps * a.batch * T + 1
        text, val_text = tinystories(need + TS_TUNE)
        enc = lambda s: torch.frombuffer(bytearray(s.encode()), dtype=torch.uint8).to(DEV)
        data, test, vocab = enc(text), enc(val_text), 128
        tr, va = data[:need], test
        if a.holdout: va = data[need:]              # tune on unseen training text; the validation split is scored once
        order = torch.randperm(a.steps * a.batch).view(a.steps, a.batch).tolist()
        step_i = iter(order)
        batch = lambda d: (lambda i: (torch.stack([d[j * T:j * T + T] for j in i]).long(),
                                      torch.stack([d[j * T + 1:j * T + T + 1] for j in i]).long()))(next(step_i))
    else:
        path = "shakespeare.txt"
        if not os.path.exists(path):
            urllib.request.urlretrieve("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", path)
        text = open(path).read(); chars = sorted(set(text)); ix = {c: i for i, c in enumerate(chars)}; vocab = len(chars)
        data = torch.tensor([ix[c] for c in text]); n = int(0.9 * len(data))
        tr, va = data[:n].to(DEV), data[n:].to(DEV)
        test = va
        if a.holdout:                               # tune on the last 1/9 of the training text; data[n:] is scored once
            m = int(0.8 * len(data)); tr, va = data[:m].to(DEV), data[m:n].to(DEV)
        batch = lambda d: (lambda i: (torch.stack([d[j:j + T] for j in i]), torch.stack([d[j + 1:j + T + 1] for j in i])))(
            torch.randint(len(d) - T - 1, (a.batch,)))
    model = GPT(vocab).to(DEV); opt = make_opt(model, a)

    @torch.no_grad()
    def val_loss(va=va):
        model.eval(); g = torch.Generator(device="cpu").manual_seed(123); L = []
        for _ in range(50):
            i = torch.randint(len(va) - T - 1, (a.batch,), generator=g)
            x, y = torch.stack([va[j:j + T] for j in i]).long(), torch.stack([va[j + 1:j + T + 1] for j in i]).long()
            L.append(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())
        model.train(); return sum(L) / len(L)

    curve, train_curve, tl = [], [], 0.0
    for it in range(a.steps):
        for g in opt.param_groups: g["lr"] = lr_at(it, a)
        x, y = batch(tr)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        tl = tl + loss.detach()                     # logging only: mean training loss since the last evaluation
        if (it + 1) % (a.steps // 20) == 0:
            train_curve.append((it + 1, tl.item() / (a.steps // 20))); tl = 0.0
            curve.append((it + 1, val_loss())); print(f"  step {it + 1} val {curve[-1][1]:.4f} train {train_curve[-1][1]:.4f}", flush=True)
    res = {"val_loss": curve[-1][1], "curve": curve, **weight_stats(model)}
    if a.holdout: res = {"tune_loss": curve[-1][1], "val_loss": val_loss(test), "curve": curve, **weight_stats(model)}
    res.update(train_loss=train_curve[-1][1], train_curve=train_curve)
    quantize_(model, 4); res["val_loss_w4"] = val_loss(test)
    return res


def run_cifar(a):
    from torchvision import datasets
    get = lambda tr: datasets.CIFAR10("data", train=tr, download=True)
    tr, te = get(True), get(False)
    prep = lambda d: torch.tensor(d.data).float().div(255).permute(0, 3, 1, 2)
    xtr, xte = prep(tr), prep(te); mu, sd = xtr.mean((0, 2, 3), keepdim=True), xtr.std((0, 2, 3), keepdim=True)
    xtr, xte = ((xtr - mu) / sd).to(DEV), ((xte - mu) / sd).to(DEV)
    ytr, yte = torch.tensor(tr.targets, device=DEV), torch.tensor(te.targets, device=DEV)
    xtest, ytest = xte, yte
    if a.holdout:                                   # tune on 5000 held-out training images; the test set is scored once
        perm = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(1234)).to(DEV)
        xte, yte, xtr, ytr = xtr[perm[:5000]], ytr[perm[:5000]], xtr[perm[5000:]], ytr[perm[5000:]]
    model = cnn().to(DEV); opt = make_opt(model, a)
    per_epoch = math.ceil(len(xtr) / a.batch); a.steps = a.epochs * per_epoch; it = 0; curve = []

    @torch.no_grad()
    def acc(xte=xte, yte=yte):
        model.eval(); c = sum((model(xte[i:i + 1000]).argmax(1) == yte[i:i + 1000]).sum().item() for i in range(0, len(xte), 1000))
        model.train(); return 100 * c / len(xte)

    for ep in range(a.epochs):
        for idx in torch.randperm(len(xtr), device=DEV).split(a.batch):
            for g in opt.param_groups: g["lr"] = lr_at(it, a)
            x = xtr[idx]                                                  # random flip + crop
            x = torch.where(torch.rand(len(x), 1, 1, 1, device=DEV) < 0.5, x.flip(3), x)
            x = F.pad(x, (4, 4, 4, 4), mode="reflect"); dx, dy = torch.randint(9, (2,)).tolist()
            x = x[:, :, dy:dy + 32, dx:dx + 32]
            loss = F.cross_entropy(model(x), ytr[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); it += 1
        curve.append((ep + 1, acc())); print(f"  epoch {ep + 1} acc {curve[-1][1]:.2f}", flush=True)
    if a.holdout:
        return {"tune_acc": curve[-1][1], "test_acc": acc(xtest, ytest), "curve": curve, **weight_stats(model)}
    return {"test_acc": curve[-1][1], "curve": curve, **weight_stats(model)}


def run_sst2(a):
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    name = "distilbert-base-uncased"
    tok, ds = AutoTokenizer.from_pretrained(name), load_dataset("nyu-mll/glue", "sst2")
    enc = lambda d: (tok(list(d["sentence"]), truncation=True, max_length=64, padding="max_length", return_tensors="pt"),
                     torch.tensor(list(d["label"])))
    (xtr, ytr), (xva, yva) = enc(ds["train"]), enc(ds["validation"])
    xtest, ytest = xva, yva
    if a.holdout:                                   # tune on 2000 held-out training sentences; GLUE validation is scored once
        perm = torch.randperm(len(ytr), generator=torch.Generator().manual_seed(1234))
        h, k = perm[:2000], perm[2000:]
        xva, yva = {key: v[h] for key, v in xtr.items()}, ytr[h]
        xtr, ytr = {key: v[k] for key, v in xtr.items()}, ytr[k]
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(DEV); opt = make_opt(model, a)
    a.steps = a.epochs * math.ceil(len(ytr) / a.batch); every = a.steps // 20; it = 0; curve = []

    @torch.no_grad()
    def acc(xva=xva, yva=yva):
        model.eval(); c = 0
        for i in range(0, len(yva), 256):
            out = model(input_ids=xva["input_ids"][i:i + 256].to(DEV), attention_mask=xva["attention_mask"][i:i + 256].to(DEV))
            c += (out.logits.argmax(1).cpu() == yva[i:i + 256]).sum().item()
        model.train(); return 100 * c / len(yva)

    model.train()
    for ep in range(a.epochs):
        for idx in torch.randperm(len(ytr)).split(a.batch):
            for g in opt.param_groups: g["lr"] = lr_at(it, a)
            out = model(input_ids=xtr["input_ids"][idx].to(DEV), attention_mask=xtr["attention_mask"][idx].to(DEV),
                        labels=ytr[idx].to(DEV))
            opt.zero_grad(set_to_none=True); out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); it += 1
            if it % every == 0:
                curve.append((it, acc())); print(f"  step {it} acc {curve[-1][1]:.2f}", flush=True)
    if a.holdout:
        return {"tune_acc": curve[-1][1], "val_acc": acc(xtest, ytest), "curve": curve, **weight_stats(model)}
    return {"val_acc": curve[-1][1], "curve": curve, **weight_stats(model)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["gpt", "cifar", "sst2", "lm"], required=True)
    ap.add_argument("--opt", choices=["adamw", "sgd", "gaussw", "gaussadamw"], required=True)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--tau", type=float, default=2.0); ap.add_argument("--mode", default="outward")
    ap.add_argument("--floor", type=float, default=0.0); ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--holdout", action="store_true", help="select on held-out training data; score the test split once at the end"); ap.add_argument("--stat_beta", type=float, default=0.0, help="running average of mean/variance (0 = fresh each step)"); ap.add_argument("--no_gauss_bias", action="store_true", help="Gaussian multiplier on weight matrices only"); ap.add_argument("--per_row", action="store_true"); ap.add_argument("--norm", default="tensor", choices=["tensor", "row"]); ap.add_argument("--clip", type=float, default=None); ap.add_argument("--beta2", type=float, default=0.999, help="AdamW beta2; GaussW uses it only with --factored")
    ap.add_argument("--clip_mode", default="hard", choices=["hard", "tanh"]); ap.add_argument("--prenorm", action="store_true", help="GaussW: unit-RMS gradient before momentum")
    ap.add_argument("--factored", action="store_true", help="GaussW: factored (row x column) second moment"); ap.add_argument("--tau_warmup", type=int, default=0)
    ap.add_argument("--dispersion", default="std", choices=["std", "mad"])
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); torch.manual_seed(a.seed); t0 = time.time()
    res = {"gpt": run_gpt, "lm": run_gpt, "cifar": run_cifar, "sst2": run_sst2}[a.task](a)
    res.update(config=vars(a), seconds=time.time() - t0)
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k not in ("curve", "config")}))
