# gaussw-bench12-lm: one-pass TinyStories language model (bench12, LM part)

Kaggle notebook `muzammalhassan1/gaussw-bench12-lm`, final status COMPLETE, read on 2026-12-05.
Pre-registration: PROTOCOL.md, section "bench12" (2026-12-02). Notebook built by `make_bench12.py`.
The `bench.py`, `bench12_select.py`, `gaussw/` and `tests/` files in the notebook output are byte-identical to this repo
at commit 37985c0, so they are not copied here. The notebook ran on the muzammalhassan1 account, not mirfan899 as the
protocol text says; the code and the run plan are the same.

## What ran

- Task: byte-level GPT on TinyStories in one pass (4000 steps x 64 x 256, every training character seen once), `--holdout`.
- All 70 planned runs finished: 20 stage-1 runs (seed 0, five methods x four learning rates), 2 exploratory screens
  (seed 0), 48 stage-2 runs (six arms x seeds 1-8). No run failed, none was skipped, no loss is NaN. The log has no
  "FAILED" line; the self-checks printed "19 passed" and "bench12_select self-check ok". Total 11.6 T4-GPU-hours, 6.0 h wall.
- Files: `lm_<method>_lr<lr>_s0.json` (stage 1), `lm_screen_*_s0.json` (screens), `lm_<method>_s<1-8>.json` (stage 2),
  `bench12_selection_gaussw-bench12-lm.json` (the in-notebook selection), `gaussw-bench12-lm.log` (Kaggle log),
  `analyze_lm.py` (produces the tables below: `python3 -I analyze_lm.py <this folder>`).

## Stage 1: selection on the held-out loss (seed 0)

Held-out loss (`tune_loss`) per learning rate; the selected one is in bold. Selection was done inside the notebook.

| method | 5e-4 | 1e-3 | 2e-3 | 4e-3 | selected | at grid edge |
|---|---|---|---|---|---|---|
| AdamW | 0.9935 | 0.8032 | 0.7327 | **0.7063** | 4e-3 | yes (upper) |
| P (paper GaussW, per-row) | 0.8340 | 0.7774 | **0.7536** | 0.7779 | 2e-3 | no |
| A1 (tanh cap c=2) | 0.8379 | 0.7817 | **0.7504** | 0.8791 | 2e-3 | no |
| A2 (prenorm) | 0.8225 | 0.7712 | 0.7385 | **0.7292** | 4e-3 | yes (upper) |
| B (factored) | 0.8426 | 0.7800 | **0.7434** | 0.7662 | 2e-3 | no |

AdamW and A2 were still improving at the top of the grid, so both may be under-tuned. For AdamW this means the gap
below is, if anything, an underestimate of AdamW's advantage.

## Stage 2: confirmation, seeds 1-8, test loss scored once

Primary metric: test `val_loss` (first 2M characters of the TinyStories validation split), lower is better.
Bng = B with tau = infinity (no Gaussian) at B's learning rate.

| method | lr | test loss mean | std | min | max | held-out | train loss | 4-bit test loss | kurtosis mean | max abs z |
|---|---|---|---|---|---|---|---|---|---|---|
| AdamW | 0.004 | 0.6902 | 0.0072 | 0.6819 | 0.7014 | 0.7058 | 0.6904 | 0.7121 | 2.25 | 14.86 |
| P | 0.002 | 0.7341 | 0.0043 | 0.7287 | 0.7410 | 0.7494 | 0.7365 | 0.7447 | -1.14 | 5.61 |
| A1 | 0.002 | 0.7324 | 0.0038 | 0.7252 | 0.7364 | 0.7475 | 0.7347 | 0.7455 | -0.07 | 11.13 |
| A2 | 0.004 | 0.7157 | 0.0068 | 0.7083 | 0.7249 | 0.7308 | 0.7180 | 0.7215 | -0.19 | 10.92 |
| B | 0.002 | 0.7277 | 0.0048 | 0.7235 | 0.7378 | 0.7428 | 0.7301 | 0.7469 | -0.80 | 14.19 |
| Bng | 0.002 | 0.7806 | 0.0204 | 0.7581 | 0.8204 | 0.7973 | 0.7816 | 0.8117 | 2.94 | 11.87 |

Paired differences by seed (8 seeds, 95% t-interval, t = 2.365). Negative means the first method has the lower loss.

| difference in test loss | mean | 95% CI | interval | seeds where the first is lower |
|---|---|---|---|---|
| P - AdamW | +0.0439 | [+0.0359, +0.0519] | excludes 0 | 0/8 |
| A1 - AdamW | +0.0422 | [+0.0338, +0.0506] | excludes 0 | 0/8 |
| A2 - AdamW | +0.0255 | [+0.0204, +0.0306] | excludes 0 | 0/8 |
| B - AdamW | +0.0375 | [+0.0303, +0.0447] | excludes 0 | 0/8 |
| A1 - P | -0.0017 | [-0.0043, +0.0009] | includes 0 | 6/8 |
| A2 - P | -0.0184 | [-0.0253, -0.0116] | excludes 0 | 8/8 |
| B - P | -0.0064 | [-0.0105, -0.0023] | excludes 0 | 7/8 |
| B - Bng | -0.0529 | [-0.0699, -0.0359] | excludes 0 | 8/8 |

These are 8 of the 29 bench12 intervals; no multiplicity correction is applied (as pre-registered).
Secondary, descriptive only: the training loss shows the same picture (P - AdamW +0.046, B - AdamW +0.040,
A2 - AdamW +0.028), and train and test loss are almost equal for every method, so this task does not overfit, as
intended. GaussW variants keep lower kurtosis than AdamW; only P keeps a clearly lower max |z|. The 4-bit test loss
follows the same ranking as the full-precision loss except that B is slightly worse than P there (not tested).

## Exploratory screens (seed 0, lr 1e-3, held-out loss, NOT confirmed)

| run | held-out loss | test loss |
|---|---|---|
| P reference (lr 1e-3) | 0.7774 | 0.7619 |
| P + `--tau_warmup 200` | 0.7775 | 0.7615 |
| P + `--per_row --dispersion mad` | 0.7353 | 0.7201 |

The tau warm-up changes nothing. The per-row MAD run is 0.042 lower than the reference on one seed, which is about ten
times the seed spread seen in stage 2 (std about 0.004), and it is also below P at its best learning rate (0.7536).
It is one seed, one learning rate, and two changes at once (per-row statistics and MAD), so it is a lead, not a result.
It is still above AdamW's held-out loss (0.7063).

## Verdict per question

- **H3: does the GPT tie with AdamW hold on a language model that does not overfit? No.** AdamW is better than paper
  GaussW on this task by 0.044 nats per character (95% CI [0.036, 0.052], AdamW lower on 8 of 8 seeds), in test loss
  and in training loss. AdamW's learning rate is at the upper edge of the grid, so the true gap may be larger. This
  supports the caution already in the protocol that the tiny-shakespeare tie may owe something to regularisation.
  Every prototype also loses to AdamW (all four intervals exclude 0).
- **H2 (LM half): does B (factored) improve P on the LM? Yes, by a small amount.** B - P = -0.006 [-0.011, -0.002].
  The SST-2 half of H2 is in gaussw-bench12-main, not here. B still loses to AdamW by 0.038.
- **Is B's behaviour due to the Gaussian multiplier? Yes on this task.** B - Bng = -0.053 [-0.070, -0.036], 8 of 8 seeds:
  removing the Gaussian from B makes it clearly worse and more variable across seeds.
- **A1 (tanh cap) vs P: not shown.** -0.002 [-0.004, +0.001], the interval includes 0.
- **A2 (prenorm) vs P: A2 is better**, -0.018 [-0.025, -0.012], 8 of 8 seeds, the largest gain of the three prototypes.
  It closes less than half of the gap to AdamW. Its learning rate is at the upper grid edge, so it may gain more.
  A1/A2 were pre-registered for SST-2 (H1); H1 itself cannot be judged from this notebook.
- **New default?** Not decidable here: the rule needs >= 2 of 4 tasks, and the other three tasks are in
  gaussw-bench12-main. On the LM alone, A2 and B count as one improvement each and A1 as none.
- **Is a bench13 on the screens worth it?** Tau warm-up: no. Per-row MAD: worth a proper test (learning-rate grid,
  several seeds, the two changes separated), since one seed cannot support a claim.

Plain summary: on a one-pass language model with no overfitting, tuned AdamW beats GaussW and all three prototypes.
The prenorm and factored prototypes improve on paper GaussW, and the Gaussian multiplier matters for the factored
variant, but none of this reaches AdamW.
