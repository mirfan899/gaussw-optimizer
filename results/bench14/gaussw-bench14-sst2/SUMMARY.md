**bench14 sst2 verdict (primary interval, C - AdamW, 8 paired seeds): SST-2: not shown.**

Owner's success rule (C better on at least one of the four tasks and AdamW better on none), judged over all three
bench14 notebooks, whose reports all exist as of 2026-12-07: GPT AdamW better, LM AdamW better, CIFAR-10 C better,
SST-2 not shown. C is better on one task but AdamW is better on two, so **bench14 is not a success** by the
pre-registered rule. By the protocol the next step is NEXT_PLAN option 6; no further variant is tried on these seeds.

# bench14, notebook gaussw-bench14-sst2 (muzammalhassan1), task SST-2 (fine-tuning, 1 epoch)

Pre-registration: PROTOCOL.md, section "bench14" (2026-12-06). Numbers below are produced by `analyze.py` in this
folder (`python3 -I results/bench14/gaussw-bench14-sst2/analyze.py`) from the JSONs in this folder only.

## What ran
- The notebook finished with status COMPLETE. 37 runs: 5 in stage 1 (seed 0, held-out metric) and 32 in stage 2
  (4 arms x seeds 9-16). All 37 result files are present and every metric is finite. Nothing failed.
- The notebook log contains no error or traceback; its only stderr lines are debugger and nbconvert warnings.
- Wall time about 8.2 h, 11.3 T4-GPU-h of training (estimate was 7.1). The overrun comes from the C arm: each C run
  took about 2590 s, against about 460 s for Cng, 490 s for P and 450 s for AdamW. On this model the MAD z-score
  step with a finite tau makes C about 5.7 times slower per run than its own no-Gaussian ablation.
- Arms: AdamW, P (paper GaussW, not re-tuned), C (A2 + per-tensor MAD z-scores), Cng (C with tau = inf).

## Selection (stage 1, seed 0, `tune_acc` only)
- C: lr 1e-5 (tune_acc 94.35; 5e-6 gave 93.80, 2e-5 gave 94.25). This is the **middle of the grid, not an edge**
  (`"edge": false`). The margin over 2e-5 is 0.10 points, which is 2 examples of the 2000 held-out ones.
- AdamW: lr 5e-5, wd 0.03, beta2 0.999 (tune_acc 94.65; the extension wd 0.09 gave 94.55). The selection file says
  `"edge": true`, which is automatic for a two-entry list: the earlier choice beat its one-step extension, so the old
  wd edge is now bracketed. The margin is again 2 held-out examples. AdamW's lr was not re-tuned here.
- Config check: every stage-2 AdamW and C run has exactly the config of its selected stage-1 run (seed and output path
  aside). Every Cng run differs from C only by tau = inf. Every P run is the paper setting at its bench9 choice
  (lr 2e-5, wd 0.01, tau 2, beta2 0.999; row norm, no prenorm, std dispersion). The selection recomputed here equals
  the one the notebook wrote.

## Reading of the results (val_acc in percent, higher is better; 872 test examples, one example = 0.115 points)
- Primary: C - AdamW = +0.158, 95% interval [-0.219, +0.534], 8 pairs. The interval includes 0: **not shown**.
  C and AdamW are tied on SST-2 within this resolution.
- Secondary: C - P = +0.889 [+0.420, +1.358], excludes 0 in C's favour (the candidate improves on the paper optimizer
  here). P - AdamW = -0.731 [-1.403, -0.059], excludes 0 in AdamW's favour (P at its fixed, not re-tuned setting is
  worse than AdamW on these seeds). C - Cng = 0.000 [-0.366, +0.366], includes 0: not shown. C and Cng classify exactly
  the same total number of test examples correctly over the 8 seeds, so the Gaussian has no visible effect on SST-2
  accuracy, as in bench10/11.
- Since C does not beat AdamW here, there is no gain over AdamW to credit to the Gaussian.
- Kurtosis and max |z| are practically identical in all four arms (dominated by the pretrained weights, which
  one epoch of fine-tuning barely moves). The SST-2 result files carry no train loss.
- All intervals use 8 complete pairs and t = 2.365. No multiplicity correction is applied (as pre-registered): the
  primary family is 4 intervals across the three notebooks, the secondary ones are descriptive.
- Limits: 8 seeds; one task; a small test set; test scored once per run; seeds 1-8 are not pooled; P was not re-tuned.

# Tables (output of analyze.py)


## sst2 (test metric val_acc, higher is better)

Stage 1 (seed 0, held-out metric only):

| run | tune_acc | selected |
|---|---|---|
| sst2_C_lr5e-06_s0 | 93.8000 |  |
| sst2_C_lr1e-05_s0 | 94.3500 | yes |
| sst2_C_lr2e-05_s0 | 94.2500 |  |
| -> C: position 2 of 3 in its stage-1 list | | |
| sst2_adamw_lr5e-05_wd0.03_b0.999_s0 | 94.6500 | yes |
| sst2_adamw_lr5e-05_wd0.09_b0.999_s0 | 94.5500 |  |
| -> adamw: position 1 of 2 in its stage-1 list | | |

Stage 2 (seeds 9-16), val_acc:

| arm | n | mean | sd | per seed 9..16 |
|---|---|---|---|---|
| adamw | 8 | 90.3240 | 0.4666 | 90.37 89.68 90.02 90.02 90.48 91.17 90.71 90.14 |
| P | 8 | 89.5929 | 0.6764 | 89.79 88.99 89.11 89.91 89.68 88.65 90.83 89.79 |
| C | 8 | 90.4817 | 0.2741 | 90.25 90.37 90.48 90.25 90.71 90.37 91.06 90.37 |
| Cng | 8 | 90.4817 | 0.4546 | 90.14 90.14 91.17 90.14 90.25 91.06 90.83 90.14 |

Paired differences in val_acc (by seed, 95% t-interval):

| contrast | pairs | t | mean | 95% interval | excludes 0 | reading |
|---|---|---|---|---|---|---|
| C - adamw (PRIMARY) | 8 | 2.365 | +0.1577 | [-0.2187, +0.5341] | no | not shown |
| C - P (secondary) | 8 | 2.365 | +0.8888 | [+0.4197, +1.3578] | yes | C better |
| P - adamw (secondary) | 8 | 2.365 | -0.7311 | [-1.4032, -0.0590] | yes | adamw better |
| C - Cng (secondary) | 8 | 2.365 | -0.0000 | [-0.3660, +0.3660] | no | not shown |

Descriptive (mean over seeds):

| arm | train_loss | kurtosis_mean | max_abs_z |
|---|---|---|---|
| adamw | n/a | 36.897 | 222.272 |
| P | n/a | 39.610 | 226.449 |
| C | n/a | 38.608 | 224.994 |
| Cng | n/a | 36.896 | 222.261 |

## Checks

- All 5 stage-1 and 32 stage-2 runs are present with finite metrics; every stage-2 config equals its selected stage-1 setting (seed and output path aside); Cng differs from C only by tau = inf; P is the paper setting; the notebook's selection is reproduced.
