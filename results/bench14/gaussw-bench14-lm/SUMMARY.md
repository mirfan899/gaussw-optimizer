**bench14 lm verdict (primary interval, C - AdamW, 8 paired seeds): LM: AdamW better.**

Owner's success rule (C better on at least one of the four tasks and AdamW better on none) is formally judged over all
three bench14 notebooks. When this was written (2026-12-07) the report for gaussw-bench14-gptcifar existed (GPT: AdamW
better, CIFAR-10: C better) and the report for gaussw-bench14-sst2 did not, so the formal overall verdict is pending
on SST-2. The outcome is already decided, though: AdamW is better on GPT and on the LM, so the rule cannot be met
whatever SST-2 shows. bench14 is not a success by the pre-registered rule.

# bench14, notebook gaussw-bench14-lm (mirfan899), task LM (one-pass TinyStories, 4000 steps)

Pre-registration: PROTOCOL.md, section "bench14" (2026-12-06). Numbers below are produced by `analyze.py` in this
folder (`python3 -I results/bench14/gaussw-bench14-lm/analyze.py`) from the JSONs in this folder only.

## What ran
- The notebook finished with status COMPLETE. 39 runs: 7 in stage 1 (seed 0, held-out metric) and 32 in stage 2
  (4 arms x seeds 9-16). All 39 result files are present and every metric is finite. Nothing failed.
- The notebook log contains no error or traceback; its only stderr lines are debugger warnings, the unauthenticated
  Hugging Face notice and nbconvert warnings. Wall time about 3.4 h, 6.4 T4-GPU-h of training (estimate was 8.8).
- Arms: AdamW, P (paper GaussW, not re-tuned), C (A2 + per-tensor MAD z-scores), Cng (C with tau = inf).

## Selection (stage 1, seed 0, `tune_loss` only)
- C: lr 2e-3 (tune_loss 0.7193; 1e-3 gave 0.7317, 5e-4 gave 0.7663). This is the **upper edge of the bench14 grid**,
  and the selection file says `"edge": true`. The grid was extended downwards because bench13 chose 2e-3 at the lower
  edge of {2e-3, 4e-3, 8e-3}; the lower values are now worse, so 2e-3 is bracketed from both sides across bench13 and
  bench14 (the two sides come from different notebooks, one seed each). It is not an open edge.
- AdamW: lr 8e-3, wd 0.3, beta2 0.99 (tune_loss 0.6777; wd 0.3 / beta2 0.999 gave 0.6808, wd 1 / beta2 0.99 gave
  0.7019, wd 1 / beta2 0.999 gave 0.6968). `"edge": true` is automatic for a 2 x 2 grid. bench13's choice won against
  both one-step extensions (wd 1.0, beta2 0.999), so its old edges are bracketed. Its lr was not re-tuned here
  (8e-3 was interior in bench13).
- The same C setting at seed 0 scored 0.7116 in bench13 and 0.7193 here: fixed-seed runs are not reproducible across
  notebooks to better than about 0.01, as the pre-registration already noted.
- Config check: every stage-2 AdamW and C run has exactly the config of its selected stage-1 run (seed and output path
  aside). Every Cng run differs from C only by tau = inf. Every P run is the paper setting at its bench12 choice
  (lr 2e-3, wd 0.1, tau 1, beta2 0.95; row norm, no prenorm, std dispersion). The selection recomputed here equals the
  one the notebook wrote.

## Reading of the results (val_loss, lower is better)
- Primary: C - AdamW = +0.0357, 95% interval [+0.0306, +0.0408], 8 pairs. The interval excludes 0 in AdamW's favour:
  **AdamW better**. C is worse than AdamW on each of the 8 seeds. The gap is the same size as in bench13 stage 1
  (+0.035 on one seed).
- Secondary: C - P = -0.0319 [-0.0367, -0.0270], excludes 0 in C's favour (the candidate improves on the paper
  optimizer on this task, on all 8 seeds). P - AdamW = +0.0676 [+0.0638, +0.0713], excludes 0 in AdamW's favour.
  C - Cng = -0.1179 [-0.1274, -0.1083], excludes 0 in C's favour (removing the Gaussian makes C worse). Since C does not
  beat AdamW here, there is no gain over AdamW to credit to the Gaussian.
- Train loss follows the same order (AdamW 0.664, C 0.700, P 0.733, Cng 0.818), so on this one-pass task the gap is in
  fitting, not in generalisation.
- All intervals use 8 complete pairs and t = 2.365. No multiplicity correction is applied (as pre-registered): the
  primary family is 4 intervals across the three notebooks, the secondary ones are descriptive.
- Limits: 8 seeds; one task; test scored once per run; seeds 1-8 are not pooled; P was not re-tuned.

# Tables (output of analyze.py)


## lm (test metric val_loss, lower is better)

Stage 1 (seed 0, held-out metric only):

| run | tune_loss | selected |
|---|---|---|
| lm_C_lr0.0005_s0 | 0.7663 |  |
| lm_C_lr0.001_s0 | 0.7317 |  |
| lm_C_lr0.002_s0 | 0.7193 | yes |
| -> C: position 3 of 3 in its stage-1 list | | |
| lm_adamw_lr0.008_wd0.3_b0.99_s0 | 0.6777 | yes |
| lm_adamw_lr0.008_wd0.3_b0.999_s0 | 0.6808 |  |
| lm_adamw_lr0.008_wd1_b0.99_s0 | 0.7019 |  |
| lm_adamw_lr0.008_wd1_b0.999_s0 | 0.6968 |  |
| -> adamw: position 1 of 4 in its stage-1 list | | |

Stage 2 (seeds 9-16), val_loss:

| arm | n | mean | sd | per seed 9..16 |
|---|---|---|---|---|
| adamw | 8 | 0.6631 | 0.0022 | 0.6673 0.6625 0.6605 0.6641 0.6606 0.6634 0.6644 0.662 |
| P | 8 | 0.7307 | 0.0045 | 0.7298 0.7265 0.7251 0.7309 0.7305 0.7401 0.7322 0.7303 |
| C | 8 | 0.6988 | 0.0046 | 0.6952 0.693 0.6997 0.7011 0.7053 0.7004 0.693 0.7027 |
| Cng | 8 | 0.8167 | 0.0121 | 0.8056 0.7953 0.8331 0.8203 0.819 0.8212 0.8272 0.8116 |

Paired differences in val_loss (by seed, 95% t-interval):

| contrast | pairs | t | mean | 95% interval | excludes 0 | reading |
|---|---|---|---|---|---|---|
| C - adamw (PRIMARY) | 8 | 2.365 | +0.0357 | [+0.0306, +0.0408] | yes | adamw better |
| C - P (secondary) | 8 | 2.365 | -0.0319 | [-0.0367, -0.0270] | yes | C better |
| P - adamw (secondary) | 8 | 2.365 | +0.0676 | [+0.0638, +0.0713] | yes | adamw better |
| C - Cng (secondary) | 8 | 2.365 | -0.1179 | [-0.1274, -0.1083] | yes | C better |

Descriptive (mean over seeds):

| arm | train_loss | kurtosis_mean | max_abs_z |
|---|---|---|---|
| adamw | 0.664 | 3.094 | 15.391 |
| P | 0.733 | -1.155 | 5.517 |
| C | 0.700 | -1.022 | 6.371 |
| Cng | 0.818 | 1.725 | 15.687 |

## Checks

- All 7 stage-1 and 32 stage-2 runs are present with finite metrics; every stage-2 config equals its selected stage-1 setting (seed and output path aside); Cng differs from C only by tau = inf; P is the paper setting; the notebook's selection is reproduced.
