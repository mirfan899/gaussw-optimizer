"""bench14 stage-1 selection, fixed in PROTOCOL.md (2026-12-06) before any bench14 run.
Per task and method: the stage-1 run (seed 0) with the best held-out metric (tune_loss lower, tune_acc higher); a
missing or diverged (NaN) run counts as worst; ties go to the run listed first. Self-check: python bench14_select.py"""
import json, math, os
from bench12_select import KEY


def select(d, cands):
    """cands: {"task/method": [run name, ...]} -> {"task/method": {name, edge, all_failed, scores}}."""
    out = {}
    for k, names in cands.items():
        key, lo = KEY[k.split("/")[0]]; worst = math.inf if lo else -math.inf; sc = []
        for n in names:
            f = os.path.join(d, n + ".json")
            x = json.load(open(f)).get(key, worst) if os.path.exists(f) else worst
            sc.append(worst if x != x else x)
        i = min(range(len(names)), key=lambda i: (sc[i] if lo else -sc[i], i))
        out[k] = dict(name=names[i], edge=i in (0, len(names) - 1), all_failed=all(math.isinf(s) for s in sc),
                      scores=[[n, s] for n, s in zip(names, sc)])
    return out


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        put = lambda n, k, m: json.dump({k: m}, open(os.path.join(d, n + ".json"), "w"))
        put("a1", "tune_loss", 1.5); put("a2", "tune_loss", 1.4); put("a3", "tune_loss", float("nan"))
        put("b1", "tune_acc", 90.0); put("b2", "tune_acc", 92.0); put("b3", "tune_acc", 92.0)        # tie -> first listed
        s = select(d, {"lm/x": ["a1", "a2", "a3"], "sst2/y": ["b1", "b2", "b3"], "cifar/z": ["c1", "c2"]})
        assert s["lm/x"]["name"] == "a2" and not s["lm/x"]["edge"]
        assert s["sst2/y"]["name"] == "b2" and s["cifar/z"]["all_failed"]
    print("bench14_select self-check ok")
