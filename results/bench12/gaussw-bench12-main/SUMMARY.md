# gaussw-bench12-main: prototypes A1, A2, B on GPT, CIFAR-10 and SST-2 (bench12, main part)

Kaggle notebook `tauqueerdanish/gaussw-bench12-main`, final status COMPLETE, read on 2026-12-05.
Pre-registration: PROTOCOL.md, section "bench12" (2026-12-02). Notebook built by `make_bench12.py`.
The `bench.py`, `bench12_select.py`, `gaussw/` and `tests/` files in the notebook output are byte-identical to this repo,
so they are not copied here. The notebook ran on the tauqueerdanish account, not mirfan899 as the protocol text says;
the code and the run plan are the same.

## What ran

- Tasks: tiny-shakespeare GPT, CIFAR-10 and SST-2, exactly as bench9 (`--holdout`).
- Arms: A1 (tanh cap, c = 2), A2 (prenorm), B (factored second moment), each = the paper's GaussW (P) plus its flags;
  Bng = B with tau = infinity (no Gaussian) at B's learning rate.
- All 123 planned runs finished: 27 stage-1 runs (seed 0, three prototypes x three learning rates x three tasks) and
  96 stage-2 runs (four arms x three tasks x seeds 1-8). No run failed, none was skipped, no primary metric is NaN. The
  log has no "FAILED" line; the self-checks printed "19 passed" and "bench12_select self-check ok". Every result in the
  log matches its JSON file. Total 13.7 T4-GPU-hours, 7.1 h wall.
- Controls were not re-run, as pre-registered: AdamW and P are the existing `results/bench9` (seeds 1-3) and
  `results/bench10` (seeds 4-8) runs, files `<task>_adamw_s<n>.json` and `<task>_gw_s<n>.json`. The script checks that
  each prototype's configuration equals P's except for the learning rate and its own flags.
- Files: `<task>_<arm>_lr<lr>_s0.json` (stage 1), `<task>_<arm>_s<1-8>.json` (stage 2),
  `bench12_selection_gaussw-bench12-main.json` (the in-notebook selection), `gaussw-bench12-main.log` (Kaggle log),
  `analyze_main.py` (produces every number below:
  `python3 -I analyze_main.py <this folder> results/bench9 results/bench10`).

## Stage 1: selection on the held-out metric (seed 0)

Grid = P's learning rate x {0.5, 1, 2}. Held-out metric per learning rate; the selected one is in bold. Selection was
done inside the notebook, by the pre-registered rule.

| task (held-out metric) | arm | lr x0.5 | lr x1 | lr x2 | selected | at grid edge |
|---|---|---|---|---|---|---|
| GPT (loss, lower better) | A1 | 1.4404 | **1.4195** | 1.5159 | 1e-3 | no |
| GPT | A2 | **1.4310** | 1.4429 | 1.5667 | 5e-4 | yes (lower) |
| GPT | B | 1.4399 | **1.4280** | 1.5086 | 1e-3 | no |
| CIFAR-10 (accuracy) | A1 | 87.82 | 87.88 | **89.14** | 2e-2 | yes (upper) |
| CIFAR-10 | A2 | 88.04 | 88.84 | **88.98** | 2e-2 | yes (upper) |
| CIFAR-10 | B | 87.70 | **88.72** | 88.12 | 1e-2 | no |
| SST-2 (accuracy) | A1 | 94.30 | 94.40 | **94.80** | 4e-5 | yes (upper) |
| SST-2 | A2 | **94.30** | 94.25 | 89.20 | 1e-5 | yes (lower) |
| SST-2 | B | **94.80** | 94.75 | 93.95 | 1e-5 | yes (lower) |

Six of the nine choices sit at an edge of the three-point grid, so those prototypes may be under-tuned. On SST-2 the
held-out accuracies of the two best learning rates differ by 0.05 to 0.4 points on 2000 sentences, which is inside the
noise of a single seed; the selection there is close to arbitrary.

## Stage 2: confirmation, seeds 1-8, test scored once

Paired differences by seed (8 seeds, 95% t-interval, t = 2.365). "not shown" means the interval includes 0.
No multiplicity correction is applied; these are 21 of the 29 intervals bench12 pre-registered (the other 8 are in
`../gaussw-bench12-lm/SUMMARY.md`).

### GPT (test loss, lower is better)

| arm | lr | mean | std | min | max | held-out loss | train loss | 4-bit test loss | max abs z |
|---|---|---|---|---|---|---|---|---|---|
| AdamW (bench9/10) | 1e-3 | 1.6779 | 0.0137 | 1.6639 | 1.6993 | 1.4499 | n/a | 1.7086 | 14.77 |
| P (bench9/10) | 1e-3 | 1.6790 | 0.0095 | 1.6679 | 1.6987 | 1.4308 | n/a | 1.6857 | 4.48 |
| A1 | 1e-3 | 1.6689 | 0.0098 | 1.6538 | 1.6828 | 1.4233 | 1.0621 | 1.6750 | 6.25 |
| A2 | 5e-4 | 1.6805 | 0.0064 | 1.6711 | 1.6881 | 1.4412 | 1.1371 | 1.6881 | 3.60 |
| B | 1e-3 | 1.6846 | 0.0058 | 1.6780 | 1.6939 | 1.4360 | 1.0339 | 1.6914 | 6.36 |
| Bng | 1e-3 | 3.0371 | 0.1280 | 2.8436 | 3.1777 | 2.5741 | 0.4994 | 3.1248 | 11.14 |

| difference | mean | 95% CI | result | seeds where the first is better |
|---|---|---|---|---|
| A1 - AdamW | -0.0090 | [-0.0244, +0.0064] | not shown | 4/8 |
| A2 - AdamW | +0.0027 | [-0.0117, +0.0170] | not shown | 3/8 |
| B - AdamW | +0.0068 | [-0.0061, +0.0196] | not shown | 3/8 |
| A1 - P | -0.0101 | [-0.0220, +0.0018] | not shown | 6/8 |
| A2 - P | +0.0016 | [-0.0066, +0.0098] | not shown | 5/8 |
| B - P | +0.0057 | [-0.0027, +0.0140] | not shown | 2/8 |
| B - Bng | -1.3524 | [-1.4560, -1.2489] | B better | 8/8 |

The train loss was not logged in bench9/10, so AdamW and P have none. Bng reaches a train loss of 0.50 with a test loss
of 3.04: without the Gaussian the factored variant overfits tiny-shakespeare badly. As the protocol says, any GPT
difference may be regularisation.

### CIFAR-10 (test accuracy, higher is better)

| arm | lr | mean | std | min | max | held-out acc. | max abs z |
|---|---|---|---|---|---|---|---|
| AdamW (bench9/10) | 6e-2 | 87.77 | 0.27 | 87.40 | 88.22 | 88.26 | 9.88 |
| P (bench9/10) | 1e-2 | 87.79 | 0.26 | 87.34 | 88.07 | 88.33 | 3.45 |
| A1 | 2e-2 | 88.04 | 0.16 | 87.86 | 88.27 | 88.57 | 3.55 |
| A2 | 2e-2 | 88.23 | 0.26 | 87.74 | 88.51 | 88.89 | 4.24 |
| B | 1e-2 | 87.84 | 0.17 | 87.57 | 88.00 | 88.26 | 3.60 |
| Bng | 1e-2 | 86.97 | 0.19 | 86.67 | 87.23 | 87.71 | 9.62 |

| difference | mean | 95% CI | result | seeds where the first is better |
|---|---|---|---|---|
| A1 - AdamW | +0.27 | [+0.0002, +0.54] | A1 better (lower bound is 0.0002 points) | 6/8 |
| A2 - AdamW | +0.45 | [+0.05, +0.86] | A2 better | 7/8 |
| B - AdamW | +0.07 | [-0.17, +0.30] | not shown | 5/8 |
| A1 - P | +0.26 | [-0.04, +0.55] | not shown | 6/8 |
| A2 - P | +0.44 | [+0.16, +0.72] | A2 better | 7/8 |
| B - P | +0.05 | [-0.14, +0.25] | not shown | 5/8 |
| B - Bng | +0.87 | [+0.67, +1.06] | B better | 8/8 |

### SST-2 (GLUE validation accuracy, higher is better)

| arm | lr | mean | std | min | max | held-out acc. |
|---|---|---|---|---|---|---|
| AdamW (bench9/10) | 5e-5 | 90.48 | 0.72 | 89.45 | 91.28 | 94.53 |
| P (bench9/10) | 2e-5 | 89.81 | 0.74 | 88.88 | 90.83 | 94.50 |
| A1 | 4e-5 | 89.15 | 0.24 | 88.88 | 89.56 | 94.52 |
| A2 | 1e-5 | 90.28 | 0.71 | 89.22 | 91.28 | 94.32 |
| B | 1e-5 | 90.55 | 0.55 | 89.79 | 91.17 | 94.81 |
| Bng | 1e-5 | 90.63 | 0.47 | 89.91 | 91.28 | 94.84 |

| difference | mean | 95% CI | result | seeds where the first is better |
|---|---|---|---|---|
| A1 - AdamW | -1.33 | [-1.98, -0.69] | A1 worse | 0/8 |
| A2 - AdamW | -0.20 | [-1.17, +0.77] | not shown | 3/8 |
| B - AdamW | +0.07 | [-0.58, +0.73] | not shown | 4/8 |
| A1 - P | -0.66 | [-1.32, +0.0005] | not shown (upper bound is 0.0005 points) | 1/8 |
| A2 - P | +0.47 | [-0.38, +1.32] | not shown | 6/8 |
| B - P | +0.75 | [+0.06, +1.44] | B better | 7/8 |
| B - Bng | -0.07 | [-0.28, +0.14] | not shown | 2/8 |

Check of the pipeline: P - AdamW recomputed from the control files gives GPT +0.001 [-0.013, +0.015], CIFAR-10 +0.01
[-0.23, +0.25], SST-2 -0.67 [-1.52, +0.17], the same as PROTOCOL.md reports for bench10.

## Verdict per question

**Does any prototype beat AdamW?** On GPT, no prototype is shown to differ from AdamW. On CIFAR-10, A2 is 0.45 points
above AdamW and A1 0.27 points; both intervals exclude 0, but A1's lower bound is 0.0002 points, both gains are under
half a point, the intervals are uncorrected for 29 comparisons, and both learning rates sit at the top of their grid.
On SST-2 no prototype beats AdamW, and A1 is 1.3 points worse on every seed. B is not shown to differ from AdamW on any
of the three tasks.

**H1 (A1 or A2 improves P on SST-2 without being worse on GPT or CIFAR-10): not confirmed.** Neither A1 nor A2 is
shown to improve P on SST-2. A2 is 0.47 points higher but the interval includes 0. A1 is 0.66 points lower than P (lower on 5
seeds, tied on 2, higher on 1), with an interval that only just includes 0, so the fixed tanh cap c = 2 is, if anything, harmful for
fine-tuning at the selected learning rate (4e-5, the upper edge; its seed-0 held-out choice was within noise).
Neither is worse than P on GPT or CIFAR-10, and A2 improves P on CIFAR-10 by 0.44 points.

**H2 (B improves P on SST-2 and on the LM): confirmed on both, with a caveat.** B is 0.75 points above P on SST-2
[+0.06, +1.44] here and 0.006 nats below P on the LM (other notebook). The SST-2 interval is close to 0 and uncorrected.
B runs at lr 1e-5 and P at 2e-5, and B without the Gaussian (Bng) is just as good on SST-2 (B - Bng not shown), so the
SST-2 gain cannot be credited to the Gaussian multiplier; it comes from the factored second moment and/or the lower
learning rate. On GPT and CIFAR-10 the Gaussian does matter inside B (B - Bng excludes 0 on both, 8/8 seeds).

**H3 (P vs AdamW without overfitting)** belongs to the LM notebook: AdamW beats P there.

**Should a prototype become the new default?** The rule is: improves P on at least 2 of the 4 tasks and is
significantly worse on none. Combining this notebook with the LM notebook:

| prototype | GPT | CIFAR-10 | SST-2 | LM | improves P on | worse than P on | meets the rule |
|---|---|---|---|---|---|---|---|
| A1 | not shown | not shown | not shown | not shown | 0 | 0 | no |
| A2 | not shown | better | not shown | better | 2 | 0 | yes |
| B | not shown | not shown | better | better | 2 | 0 | yes |

A2 and B both meet the pre-registered rule; A1 does not. This is a statement about improving the paper's GaussW, not
about beating AdamW: on the LM both still lose to AdamW, on GPT and SST-2 neither is shown to differ from it, and only
A2 on CIFAR-10 is ahead (by under half a point). The protocol does not say what to do when two prototypes qualify, and
A2 and B were never combined, so choosing between them is the owner's decision. The effects are small (0.4 to 0.7
points, 0.006 to 0.018 nats), come from single-seed learning-rate choices that are mostly at a grid edge, and carry no
multiplicity correction.
