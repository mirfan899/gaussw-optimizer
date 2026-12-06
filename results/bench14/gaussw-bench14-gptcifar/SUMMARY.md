**bench14 gptcifar verdict (primary interval, C - AdamW, 8 paired seeds): GPT: AdamW better. CIFAR-10: C better.**

Owner's success rule (C better on at least one of the four tasks and AdamW better on none) is formally judged over all
three bench14 notebooks, and the reports for gaussw-bench14-lm and gaussw-bench14-sst2 did not exist when this was
written (2026-12-06), so the overall verdict is pending. This notebook alone already decides it, though: AdamW is
better on GPT, so the rule cannot be met whatever LM and SST-2 show. bench14 is not a success by the pre-registered rule.

# bench14, notebook gaussw-bench14-gptcifar (anam632), tasks GPT and CIFAR-10

Pre-registration: PROTOCOL.md, section "bench14" (2026-12-06). Numbers below are produced by `analyze.py` in this
folder (`python3 -I results/bench14/gaussw-bench14-gptcifar/analyze.py`) from the JSONs in this folder only.

## What ran
- The notebook finished with status COMPLETE. 74 runs: 10 in stage 1 (seed 0, held-out metric) and 64 in stage 2
  (2 tasks x 4 arms x seeds 9-16). All 74 result files are present and every metric is finite. Nothing failed.
- The notebook log contains no error or traceback; its only stderr lines are debugger and nbconvert warnings.
- Arms: AdamW, P (paper GaussW, not re-tuned), C (A2 + per-tensor MAD z-scores), Cng (C with tau = inf).

## Selection (stage 1, seed 0, `tune_loss` / `tune_acc` only)
- GPT, C: lr 2.5e-4 (tune_loss 1.4654; 5e-4 gave 1.5233, 1e-3 gave 1.6913). **This is the lower edge of C's grid and
  the trend is monotone**, so C's best learning rate on GPT may lie below the grid. The protocol allowed no further
  extension, so the stage-2 result for C on GPT is at a grid-edge setting.
- GPT, AdamW: lr 1e-3, wd 3, beta2 0.95 (tune_loss 1.4488; the extension wd 9 gave 1.6452). The earlier choice won, so
  the old grid edge is now bracketed from above.
- CIFAR-10, C: lr 1e-2 (tune_acc 88.74; 2e-2 gave 88.70, 4e-2 gave 86.64). **Also the lower edge of C's grid**; the
  top two settings differ by 0.04 points on one seed, which is far below seed noise.
- CIFAR-10, AdamW: lr 0.06, wd 0.05, beta2 0.999 (tune_acc 88.64; the extension lr 0.12 gave 88.26). The earlier choice
  won, so the old grid edge is bracketed.
- The selection file marks all four choices `"edge": true`. For AdamW this flag is automatic (a two-entry list has only
  edges); the real grid-edge cases are the two C choices above.
- Config check: every stage-2 AdamW and C run has exactly the config of its selected stage-1 run (seed and output path
  aside). Every Cng run differs from C only by tau = inf. Every P run is the paper setting (GPT lr 1e-3, wd 0.1, tau 1,
  beta2 0.95; CIFAR-10 lr 1e-2, wd 0.05, tau 2, beta2 0.999; row norm, no prenorm, std dispersion). The selection
  recomputed here equals the one the notebook wrote.

## Reading of the results
- GPT (val_loss, lower is better). Primary: C - AdamW = +0.0330, 95% interval [+0.0248, +0.0411], 8 pairs. The interval
  excludes 0 in AdamW's favour: **AdamW better**. C is worse than AdamW on each of the 8 seeds.
  Secondary: C - P = +0.0162 [+0.0048, +0.0277], excludes 0 in P's favour (the candidate is worse than the paper
  optimizer here). P - AdamW = +0.0167 [+0.0031, +0.0304], excludes 0 in AdamW's favour. C - Cng = -0.1007
  [-0.1154, -0.0860], excludes 0 in C's favour (removing the Gaussian makes C worse on GPT).
- CIFAR-10 (test_acc, higher is better). Primary: C - AdamW = +0.594 points, 95% interval [+0.401, +0.786], 8 pairs.
  The interval excludes 0 in C's favour: **C better**. C is ahead on each of the 8 seeds.
  Secondary: C - P = +0.464 [+0.210, +0.718], excludes 0 in C's favour. P - AdamW = +0.130 [-0.142, +0.402], includes
  0: not shown. C - Cng = +0.543 [+0.309, +0.776], excludes 0 in C's favour, so by the protocol's rule the CIFAR-10
  gain can be credited to the Gaussian.
- All intervals use 8 complete pairs and t = 2.365. No multiplicity correction is applied (as pre-registered): the
  primary family is 4 intervals across the three notebooks, the secondary ones are descriptive.
- Limits: 8 seeds; the CIFAR-10 gain is about 0.6 points; C's lr sits at the lower grid edge on both tasks; test is
  scored once per run; seeds 1-8 are not pooled.

# Tables (output of analyze.py)

## gpt (test metric val_loss, lower is better)

Stage 1 (seed 0, held-out metric only):

| run | tune_loss | selected |
|---|---|---|
| gpt_C_lr0.00025_s0 | 1.4654 | yes |
| gpt_C_lr0.0005_s0 | 1.5233 |  |
| gpt_C_lr0.001_s0 | 1.6913 |  |
| -> C: position 1 of 3 in its stage-1 list | | |
| gpt_adamw_lr0.001_wd3_b0.95_s0 | 1.4488 | yes |
| gpt_adamw_lr0.001_wd9_b0.95_s0 | 1.6452 |  |
| -> adamw: position 1 of 2 in its stage-1 list | | |

Stage 2 (seeds 9-16), val_loss:

| arm | n | mean | sd | per seed 9..16 |
|---|---|---|---|---|
| adamw | 8 | 1.6722 | 0.0057 | 1.679 1.674 1.663 1.666 1.672 1.669 1.677 1.677 |
| P | 8 | 1.6889 | 0.0152 | 1.691 1.669 1.695 1.688 1.674 1.698 1.68 1.717 |
| C | 8 | 1.7051 | 0.0090 | 1.709 1.69 1.698 1.71 1.699 1.716 1.714 1.707 |
| Cng | 8 | 1.8058 | 0.0141 | 1.826 1.798 1.822 1.818 1.805 1.795 1.794 1.79 |

Paired differences in val_loss (by seed, 95% t-interval):

| contrast | pairs | t | mean | 95% interval | excludes 0 | reading |
|---|---|---|---|---|---|---|
| C - adamw (PRIMARY) | 8 | 2.365 | +0.0330 | [+0.0248, +0.0411] | yes | adamw better |
| C - P (secondary) | 8 | 2.365 | +0.0162 | [+0.0048, +0.0277] | yes | P better |
| P - adamw (secondary) | 8 | 2.365 | +0.0167 | [+0.0031, +0.0304] | yes | adamw better |
| C - Cng (secondary) | 8 | 2.365 | -0.1007 | [-0.1154, -0.0860] | yes | C better |

Descriptive (mean over seeds):

| arm | train_loss | kurtosis_mean | max_abs_z |
|---|---|---|---|
| adamw | 1.186 | 2.740 | 14.600 |
| P | 1.038 | -1.185 | 4.464 |
| C | 1.203 | -1.102 | 4.460 |
| Cng | 1.091 | -0.053 | 6.320 |

## cifar (test metric test_acc, higher is better)

Stage 1 (seed 0, held-out metric only):

| run | tune_acc | selected |
|---|---|---|
| cifar_C_lr0.01_s0 | 88.7400 | yes |
| cifar_C_lr0.02_s0 | 88.7000 |  |
| cifar_C_lr0.04_s0 | 86.6400 |  |
| -> C: position 1 of 3 in its stage-1 list | | |
| cifar_adamw_lr0.06_wd0.05_b0.999_s0 | 88.6400 | yes |
| cifar_adamw_lr0.12_wd0.05_b0.999_s0 | 88.2600 |  |
| -> adamw: position 1 of 2 in its stage-1 list | | |

Stage 2 (seeds 9-16), test_acc:

| arm | n | mean | sd | per seed 9..16 |
|---|---|---|---|---|
| adamw | 8 | 87.6287 | 0.2294 | 87.38 87.4 87.81 87.68 87.89 87.94 87.46 87.47 |
| P | 8 | 87.7587 | 0.2768 | 87.99 87.16 87.97 87.9 87.59 87.82 87.72 87.92 |
| C | 8 | 88.2225 | 0.2982 | 88.25 87.7 88.01 88.26 88.52 88.68 88.16 88.2 |
| Cng | 8 | 87.6800 | 0.1248 | 87.43 87.69 87.65 87.74 87.69 87.88 87.65 87.71 |

Paired differences in test_acc (by seed, 95% t-interval):

| contrast | pairs | t | mean | 95% interval | excludes 0 | reading |
|---|---|---|---|---|---|---|
| C - adamw (PRIMARY) | 8 | 2.365 | +0.5938 | [+0.4014, +0.7861] | yes | C better |
| C - P (secondary) | 8 | 2.365 | +0.4638 | [+0.2097, +0.7178] | yes | C better |
| P - adamw (secondary) | 8 | 2.365 | +0.1300 | [-0.1424, +0.4024] | no | not shown |
| C - Cng (secondary) | 8 | 2.365 | +0.5425 | [+0.3087, +0.7763] | yes | C better |

Descriptive (mean over seeds):

| arm | train_loss | kurtosis_mean | max_abs_z |
|---|---|---|---|
| adamw | n/a | 2.785 | 10.079 |
| P | n/a | -0.741 | 3.613 |
| C | n/a | -0.634 | 3.576 |
| Cng | n/a | 1.197 | 8.797 |

## Checks

- All 10 stage-1 and 64 stage-2 runs are present with finite metrics; every stage-2 config equals its selected stage-1 setting (seed and output path aside); Cng differs from C only by tau = inf; P is the paper setting; the notebook's selection is reproduced.
