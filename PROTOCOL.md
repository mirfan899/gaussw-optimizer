# Protocol: bench8 and bench9, fixed 2026-11-23 before the results

See ~/personal/RESEARCH_PROTOCOL.md.

## Closest work
- Adam-mini / SM3 / Adafactor: less optimizer state. GaussW also keeps one buffer, but it is not the novelty.
- NovoGrad, LARS/LAMB, Nero, Fromage/Madam: per-layer (per-tensor) normalised steps. GaussW uses this.
- Novelty: the step size of each weight depends on its z-score within its tensor (outward-only Gaussian damping).
  No prior optimizer we found does that.

## bench8: exploration (Kaggle gaussw-bench8, `bench.py --holdout`, seed 0)
- Choose ONLY by the held-out metric (GPT tune_loss on text[80%:90%]; CIFAR-10 tune_acc on 5000 held-out
  training images; SST-2 tune_acc on 2000 held-out training sentences). The test metric in the same JSON is not looked at for selection.
- GaussW: base + one change at a time (tau, weight decay and lr one step down/up, --per_row, --no_gauss_bias, --stat_beta 0.9/0.99).
- AdamW: base + one change at a time (lr, weight decay and beta2 one step down/up).
- lr and weight decay get the same number of variants for both. GaussW's own knobs (tau and the flags) and AdamW's beta2
  are listed in the paper's tuning table.

## bench9: confirmation
- Best held-out setting of GaussW and of AdamW per task, plus SGD at its best setting, seeds 1, 2, 3 (fresh), test scored once.
- Report mean, std and the paired 95% CI of GaussW minus AdamW.

## Claims allowed in advance
- "GaussW beats AdamW on task T" only if the 95% CI on bench9 excludes 0.
- A variant (stat_beta, per_row, no_gauss_bias) enters the method only if it wins on the held-out metric on
  at least 2 of the 3 tasks; otherwise it stays an ablation.
- GPT overfits: any GPT win is described as possibly regularisation unless shown otherwise.

## bench8 grid (fixed 2026-11-25, before any bench8 result)
Base = the bench7 setting of each optimizer per task (tensor norm for GaussW). One change at a time, seed 0, --holdout:
- GaussW: lr x0.5 / x2, wd /3 / x3, tau x0.5 / x2, --norm row, --no_gauss_bias, --stat_beta 0.9 / 0.99 (11 runs per task).
- AdamW: lr x0.5 / x2, wd /3 / x3, beta2 one step down/up (0.95 -> 0.9 / 0.99; 0.999 -> 0.99 / 0.9999) (7 runs per task).
- 54 runs in total, from /root/irfan/kaggle-gaussw8 (notebook built by make_bench8.py).
