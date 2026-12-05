**Drop test: GO** — the best of the 24-run GaussW family has held-out loss **0.7116**, below the fixed threshold 0.715 (margin 0.0034); the gap to the best of the 24 AdamW runs (0.6767) is **+0.0349**, AdamW still ahead. One seed (seed 0) only.

# bench13 stage 1: go / no-go on the one-pass TinyStories LM (gaussw-bench13-lm)

Notebook mirfan899/gaussw-bench13-lm, final status COMPLETE, analysed 2026-12-06. Rules: PROTOCOL.md, section
"bench13 stage 1" (pre-registered 2026-12-05). All numbers are recomputed from the JSON files in this folder by
`analyze_lm.py` (`python3 -I analyze_lm.py <this folder>`). The selection metric is the held-out `tune_loss` (lower is
better). The test loss `val_loss` is shown in brackets as a description only and was used for no choice.

## What ran

All 51 pre-registered runs finished: 24 GaussW family, 3 A2+B, 24 AdamW. No run is missing and no run has a NaN loss.
The recorded configuration of every JSON matches its file name (task lm, seed 0, `--holdout`, 4000 steps). The
self-checks passed in the notebook ("19 passed in 12.41s"), and the log has no traceback; its stderr holds only
debugger, HF-token and nbconvert warnings. Total run time was 9.8 T4-GPU-hours (estimate 10.3).

## GaussW family (base A2, wd 0.1, beta2 0.95): held-out loss (test loss)

| z-statistics | tau | lr 2e-3 | lr 4e-3 | lr 8e-3 |
|---|---|---|---|---|
| per tensor, std (= A2 at tau 1) | 1 | 0.7501 (0.7349) | 0.7373 (0.7224) | 0.7665 (0.7512) |
| per tensor, std | 2 | 0.7397 (0.7236) | 0.7952 (0.7781) | 2.1626 (2.1553) |
| per row, std | 1 | 0.7339 (0.7181) | 0.7514 (0.7358) | 0.7947 (0.7783) |
| per row, std | 2 | 0.7477 (0.7314) | 0.7787 (0.7627) | 1.4751 (1.4593) |
| per tensor, MAD | 1 | **0.7116** (0.6960) | 0.7192 (0.7036) | 0.7896 (0.7728) |
| per tensor, MAD | 2 | 0.7669 (0.7503) | 0.8204 (0.8036) | 2.1552 (2.1467) |
| per row, MAD | 1 | 0.7194 (0.7041) | 0.7501 (0.7344) | 0.7920 (0.7753) |
| per row, MAD | 2 | 0.7689 (0.7526) | 0.8119 (0.7953) | 2.1019 (2.0920) |

The four tau 2 runs at lr 8e-3 did not train properly (loss 1.48 to 2.16); they are finite, so they count as bad
runs, not as missing ones.

## A2 + B (prenorm + factored, tau 1): held-out loss (test loss)

| lr 2e-3 | lr 4e-3 | lr 8e-3 |
|---|---|---|
| **0.7274** (0.7115) | 0.7290 (0.7140) | 0.7999 (0.7836) |

## AdamW: held-out loss (test loss)

| wd | beta2 | lr 2e-3 | lr 4e-3 | lr 8e-3 | lr 1.6e-2 |
|---|---|---|---|---|---|
| 0.03 | 0.95 | 0.7377 (0.7220) | 0.7149 (0.6992) | 0.6972 (0.6813) | 0.7679 (0.7515) |
| 0.03 | 0.99 | 0.7539 (0.7377) | 0.7042 (0.6877) | 0.6946 (0.6784) | 0.7339 (0.7180) |
| 0.1 | 0.95 | 0.7326 (0.7156) | 0.7075 (0.6921) | 0.6862 (0.6706) | 0.7164 (0.7017) |
| 0.1 | 0.99 | 0.7436 (0.7276) | 0.6955 (0.6790) | 0.6863 (0.6705) | 0.7433 (0.7284) |
| 0.3 | 0.95 | 0.7224 (0.7063) | 0.6951 (0.6796) | 0.6780 (0.6628) | 0.7030 (0.6877) |
| 0.3 | 0.99 | 0.7283 (0.7127) | 0.6833 (0.6681) | **0.6767** (0.6620) | 0.6991 (0.6840) |

## Best run of each group (lowest held-out loss; no tie had to be broken)

| group | best run | held-out | test (descriptive) | on a grid edge? |
|---|---|---|---|---|
| GaussW family (24) | per tensor, MAD, tau 1, lr 2e-3 | 0.7116 | 0.6960 | yes: lr 2e-3 is the lowest lr; tau 1 is the lower of the two tau values |
| A2 + B (3) | lr 2e-3 | 0.7274 | 0.7115 | yes: lowest lr |
| AdamW (24) | lr 8e-3, wd 0.3, beta2 0.99 | 0.6767 | 0.6620 | lr no (interior); wd yes (0.3 is the highest); beta2 0.99 is the higher of two values |

## Pre-registered rules applied

- **Drop test: GO.** Best GaussW family member 0.7116 < 0.715.
- **Gap to AdamW.** 0.7116 - 0.6767 = +0.0349. AdamW is still ahead; with its grid extended it improved from 0.706
  (bench12) to 0.677, more than GaussW improved (0.729 to 0.712), so the gap is wider than bench12's 0.023. The best
  GaussW run is worse than 13 of the 24 AdamW runs.
- **What the best arm is.** It is a new statistic (per-tensor MAD at tau 1), not a better-tuned A2. The best
  "paper statistics" run (per tensor, std) is 0.7373 at tau 1, lr 4e-3 (A2 itself, interior of its lr grid now), and
  0.7397 at tau 2; neither passes 0.715. Tau 2 did not help any of the four statistics.
- **MAD rule: MAD is kept at both levels.** At the family's best tau (1), each side at its own best lr: per tensor,
  std 0.7373 vs MAD 0.7116, MAD better by 0.0257; per row, std 0.7339 vs MAD 0.7194, MAD better by 0.0145. Both
  exceed 0.004. (Reading used: best lr of each side. At equal lr the per-tensor difference is +0.039, +0.018 and
  -0.023 at lr 2e-3, 4e-3, 8e-3, so MAD is worse at the highest lr; per row it is +0.015, +0.001, +0.003.)
- **A2 + B** (reported, not part of the drop test): best 0.7274, +0.0507 behind the best AdamW, and not below 0.715.

## Limits, stated plainly

- **One seed.** Every number above is seed 0 with no interval; nothing here is a confirmed difference, and nothing is
  a result for the paper. There are 51 held-out comparisons and no multiplicity correction.
- **The GO is thin.** The margin under the threshold is 0.0034, smaller than the one-seed standard deviation of 0.004
  quoted in the protocol. Only one of the 24 family runs is below 0.715.
- **Repeats of the same configuration moved more than that margin.** A2 at lr 4e-3, seed 0, held-out, gave 0.7292 in
  bench12 and 0.7373 here (same recorded configuration, +0.008); at lr 2e-3 it gave 0.7385 and 0.7501 (+0.012). The
  AdamW repeat (wd 0.1, beta2 0.95, lr 4e-3) moved by +0.001 (0.7063 to 0.7075). So a GaussW run with a fixed seed is
  not reproducible to better than about 0.01 across notebooks, and the cause was not investigated here.
- **The best GaussW run sits on the lowest lr of its grid**, so the MAD arms may be under-tuned downwards. AdamW's
  best run sits on the highest weight decay, so AdamW may also be under-tuned.

## Verdict

By the rule as written, stage 1 is a GO: per-tensor MAD on the A2 base reaches 0.7116, under 0.715. It does not close
the gap to AdamW, which is 0.035 ahead on this one seed. Per the protocol, a GO means a confirmation is pre-registered
separately before it is built; none was built or run here. Whoever writes that pre-registration should take into
account that the GO rests on one run with a margin smaller than the observed run-to-run variation.
