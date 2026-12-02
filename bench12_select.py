"""bench12 stage-1 selection, fixed in PROTOCOL.md (2026-12-02) before any bench12 run.
Per task and variant: the learning rate with the best held-out metric on seed 0 (tune_loss lower, tune_acc higher);
a missing or diverged (NaN) run counts as worst; ties go to the lower learning rate. Self-check: python bench12_select.py"""
import json, math, os

KEY = {"gpt": ("tune_loss", True), "lm": ("tune_loss", True), "cifar": ("tune_acc", False), "sst2": ("tune_acc", False)}


def name(task, var, lr): return f"{task}_{var}_lr{lr:g}_s0"


def select(d, grid):
    """grid: {(task, variant): [lr, ...]} -> {"task/variant": {lr, edge, scores}} from the stage-1 JSONs in d."""
    out = {}
    for (t, v), lrs in grid.items():
        key, lo = KEY[t]; worst = math.inf if lo else -math.inf; sc = {}
        for lr in lrs:
            f = os.path.join(d, name(t, v, lr) + ".json")
            x = json.load(open(f)).get(key, worst) if os.path.exists(f) else worst
            sc[lr] = worst if x != x else x
        best = min(lrs, key=lambda lr: (sc[lr] if lo else -sc[lr], lr))
        out[f"{t}/{v}"] = dict(lr=best, edge=best in (min(lrs), max(lrs)), all_failed=all(math.isinf(s) for s in sc.values()),
                              scores=[[lr, sc[lr]] for lr in lrs])
    return out


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        put = lambda t, v, lr, m: json.dump({KEY[t][0]: m}, open(os.path.join(d, name(t, v, lr) + ".json"), "w"))
        put("gpt", "a", 1e-3, 1.50); put("gpt", "a", 2e-3, 1.40); put("gpt", "a", 5e-4, float("nan"))
        put("sst2", "b", 1e-5, 90.0); put("sst2", "b", 2e-5, 92.0); put("sst2", "b", 4e-5, 92.0)    # tie -> lower lr
        s = select(d, {("gpt", "a"): [5e-4, 1e-3, 2e-3], ("sst2", "b"): [1e-5, 2e-5, 4e-5], ("cifar", "c"): [1e-2, 2e-2]})
        assert s["gpt/a"]["lr"] == 2e-3 and s["gpt/a"]["edge"]
        assert s["sst2/b"]["lr"] == 2e-5 and not s["sst2/b"]["edge"]
        assert s["cifar/c"]["all_failed"]                                                       # missing runs
    print("bench12_select self-check ok")
