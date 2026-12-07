# NEXT_PLAN: what to try after bench12 (written 2026-12-05, plan only, nothing here has been run)

**Outcome (2026-12-07).** Idea 1 was run as bench13 (stage 1, a thin GO) and bench14 (confirmation of the prenorm-MAD
variant, seeds 9-16): not better than AdamW (wins CIFAR-10, loses GPT and the LM, ties SST-2). The owner chose option 6
on 2026-12-07: publish the honest result. The paper already says it (sec:variant); ideas 2-5 are not pursued.

Owner's rule: "after the results, if we get better on gaussw then no need to improvement, if not, plan new improvements."
bench12 says **not better**, so this file is the plan. It changes no code, no notebook and no paper text.

## 1. Where bench12 leaves GaussW

All numbers are paired differences by seed to tuned AdamW, seeds 1-8, 95% t-interval (t = 2.365), test metric scored
once, recomputed from the JSON files in `results/bench9`, `results/bench10` and `results/bench12`. No multiplicity
correction (29 pre-registered intervals). "not shown" = the interval includes 0.

| method | GPT loss (lower better) | CIFAR-10 acc. | SST-2 acc. | LM loss (lower better) |
|---|---|---|---|---|
| P (paper GaussW) | +0.001 [-0.013, +0.015] not shown | +0.01 [-0.23, +0.25] not shown | -0.67 [-1.52, +0.17] not shown | +0.044 [+0.036, +0.052] **AdamW better** |
| A1 (tanh cap) | -0.009 [-0.024, +0.006] not shown | +0.27 [+0.0002, +0.54] A1 better | -1.33 [-1.98, -0.69] **AdamW better** | +0.042 [+0.034, +0.051] **AdamW better** |
| A2 (prenorm) | +0.003 [-0.012, +0.017] not shown | +0.45 [+0.05, +0.86] A2 better | -0.20 [-1.17, +0.77] not shown | +0.026 [+0.020, +0.031] **AdamW better** |
| B (factored) | +0.007 [-0.006, +0.020] not shown | +0.07 [-0.17, +0.30] not shown | +0.07 [-0.58, +0.73] not shown | +0.038 [+0.030, +0.045] **AdamW better** |

"Better" needs one version that beats AdamW somewhere and is worse nowhere. A1 and A2 beat AdamW on CIFAR-10 but
lose on the LM (A1 also on SST-2); P and B beat AdamW nowhere and lose on the LM. No version qualifies.

What the numbers say about *why*:

- **The loss is on the one task that does not overfit, and it is a learning deficit, not a regularisation deficit.**
  On the LM, train and test loss are equal for every method (AdamW 0.690/0.690, P 0.737/0.734), and AdamW is ahead in
  both. AdamW wins on 8 of 8 seeds against every GaussW version. AdamW's learning rate was at the top of its grid, so
  the true gap may be larger.
- **The gap is largest in the middle of training and shrinks only while the learning rate decays.** Mean held-out loss
  AdamW vs P: 0.92 vs 1.09 at step 1000, 0.78 vs 0.94 at step 2200, 0.73 vs 0.85 at step 3000, 0.71 vs 0.75 at step
  4000. P's loss falls by 0.10 in the last 1000 steps, AdamW's by 0.02. A2 at twice P's learning rate is *worse* than
  P until step 3400 and better afterwards. My reading (not tested): GaussW's step has unit RMS per row whatever the
  gradient's signal-to-noise ratio, so only the external schedule anneals it, while Adam's m/sqrt(v) shrinks by itself
  where gradients are noisy.
- **The Gaussian at tau = 1 holds the weights in the shape of their initialisation.** P's mean kurtosis on the LM is
  -1.14 and on GPT -1.17; a uniform distribution (the PyTorch init) has -1.2. AdamW ends at +2.25. In stage 1 the
  GaussW runs with the lower loss are those whose kurtosis moved away from -1.2 (A2 at lr 4e-3: -0.18; the per-row MAD
  screen: -0.34). tau was never tuned on the LM: it was fixed at 1, the value chosen on tiny-shakespeare, where the
  sharp optimum (bench8: tau 0.5 -> 1.90, 1 -> 1.44, 2 -> 2.10) belongs to a task that overfits.
- **The Gaussian is still not dead weight on the LM.** B minus Bng (same optimizer, no Gaussian) is -0.053
  [-0.070, -0.036] on the LM, -1.352 [-1.456, -1.249] on GPT, +0.87 [+0.67, +1.06] points on CIFAR-10. So the weak
  part is the base under the Gaussian (normalised momentum), which is even worse without it.
- **On SST-2 the Gaussian does nothing.** B - Bng = -0.07 [-0.28, +0.14] (not shown), and bench11 found the same for P
  (+0.13 [-0.81, +1.06]). Pretrained weights have max |z| about 225 and kurtosis about 39, so the standard deviation is
  inflated by outliers and almost every weight has s(z) close to 1. B's gain over P there (+0.75 [+0.06, +1.44]) comes
  from the factored second moment or its lower learning rate, not from the Gaussian.
- **The only wins over AdamW are small and fragile.** CIFAR-10 A2 +0.45 and A1 +0.27 points, lower bounds +0.05 and
  +0.0002, uncorrected, with the prototype's learning rate at the top of its three-point grid and AdamW's learning
  rate (0.06, bench8 "lr_up") at the top of its own grid too.
- **Leads that are not results.** Per-row MAD z-scores on the LM: held-out loss 0.735 against 0.777 for P at the same
  learning rate (1e-3), one seed, two changes at once; it also beats P at P's best learning rate (0.754) and is close
  to A2's best (0.729); AdamW's best is 0.706. tau warm-up: no effect (0.7775 vs 0.7774), dropped. A1: no gain on any
  task and a loss on SST-2, dropped.

## 2. Rules that apply to every idea below

Same protocol as bench8-12, fixed before any run and added to PROTOCOL.md at that time:

- Selection only on the held-out metric, seed 0, inside the notebook. Grid-edge choices are extended once, for both
  optimizers, before confirmation (bench12 left AdamW and A2 at the upper edge on the LM).
- **Equal tuning budget.** AdamW gets as many stage-1 runs per task as the whole GaussW candidate family gets,
  spent on lr, weight decay and beta2.
- **Fresh seeds 9-16** for confirmation, test scored once. Seeds 1-8 have now informed the design (this plan picks A2
  as the base because of them), so AdamW and P are re-run on seeds 9-16 as controls. Cost of the controls on all four
  tasks: 64 runs, about 8 T4-GPU-hours, paid once and shared by all ideas run in the same bench.
- Primary outcome: paired candidate minus AdamW per task with the 95% t-interval (8 seeds, t = 2.365). One candidate
  is named per bench before stage 2, so the primary family is 4 intervals; everything else is secondary.
- Success = the owner's rule: the interval excludes 0 in the candidate's favour on at least one task and excludes 0
  against it on none of the four. A tie on all four is not success.
- Each candidate is run with its matched no-Gaussian ablation (tau = infinity, the only change). A gain is credited
  to the Gaussian only if candidate minus ablation also excludes 0.
- Per-run costs measured in bench12: LM 0.17 T4-GPU-h, GPT 0.14, SST-2 0.15, CIFAR-10 0.04. Kaggle gives about 30
  GPU-hours per account per week.

The realistic route to "better" is narrow: bring the LM from a loss to a tie **and** have the CIFAR-10 win of A2
replicate on fresh seeds. With the observed effect (+0.45) and spread, I estimate the chance that the CIFAR-10 interval
excludes 0 again with 8 seeds at roughly 60%, before AdamW's own grid edge is fixed. Pre-registering 16 seeds on
CIFAR-10 (16 more runs per arm, under 1 GPU-hour) would raise that; decide it in advance or not at all.

Prior work below is named from memory; each item needs a literature check before it is cited.

## 3. Ideas, ranked

### Idea 1 (try first). Tune the Gaussian for a task that needs learning: tau and robust per-row z-scores, on top of A2

- **Change.** No new optimizer code; every option exists. Base = A2 (prenorm; it met the bench12 default rule and is
  the closest to AdamW on the LM and ahead on CIFAR-10). Family on the LM: z-statistics in {per tensor / std (as now),
  per row / std, per tensor / MAD, per row / MAD} x tau in {1, 2} x lr in {2e-3, 4e-3, 8e-3} = 24 stage-1 runs. This
  separates the two changes that the bench12 screen mixed and separates both from a plain change of tau.
- **Evidence.** The per-row MAD screen (-0.042 on one seed, about ten times the seed std of 0.004). P's kurtosis
  pinned at the init value on the LM while better runs leave it. tau never tuned on the LM. On SST-2 the Gaussian is
  inert because std is inflated by outliers (max |z| 225), which MAD is designed to fix. For near-uniform weights
  1.4826 x MAD is about 1.28 x std, so MAD may simply act like a larger tau: the tau arm is there to tell these apart.
- **Closest prior work to distinguish from.** Weight Standardization and weight normalisation (per-output-row
  statistics, but as a reparametrisation of the forward pass, not a step size); Nero and LARS/LAMB (per-neuron or
  per-layer normalised steps with no dependence on a weight's position in its distribution); MAD as a standard robust
  scale. If the best arm is "tau = 2 with the paper's statistics", there is no new method, only a better-tuned P, and
  it must be reported that way.
- **Success.** Section 2 rule. Minimum useful result short of success: candidate minus AdamW on the LM includes 0
  (today A2 is +0.026 [+0.020, +0.031]). On SST-2, candidate minus its no-Gaussian ablation excluding 0 would be the
  first evidence that the Gaussian does anything in fine-tuning.
- **Cost.** LM stage 1: 24 GaussW + 24 AdamW runs = 8 GPU-h. Other three tasks, stage 1: winner at lr x {0.5, 1, 2}
  = 9 runs, 1 GPU-h. Stage 2: candidate + ablation, 4 tasks, 8 seeds = 8 GPU-h, plus the shared controls 8 GPU-h.
  Total about 25 T4-GPU-hours, two notebooks.
- **Drop it if.** After stage 1 the best family member's held-out LM loss is not below 0.715 (halfway between A2's
  0.729 and AdamW's 0.706, before AdamW's extended grid). Then stage 2 is not run and 17 GPU-hours are saved. Also
  drop the MAD part if a tau change alone matches it.

### Idea 2. Signal-aware step size: replace "unit RMS of the momentum" by a per-row running second moment

- **Change.** A small new option. Today d = m / RMS_row(m), so every row moves by lr per step however noisy its
  gradient is. New: d = m / sqrt(v_row), with v_row an exponential average of the row's mean squared gradient (one
  scalar per row, decay beta2). The step then shrinks when successive gradients disagree, as Adam's does. Memory stays
  one buffer plus O(rows). The Gaussian multiplier is unchanged. B in bench12 does not test this: B divides by a
  factored second moment and then renormalises to unit RMS again, which throws the magnitude away.
- **Evidence.** The LM curves in section 1: the gap is largest mid-training and closes only as the schedule decays;
  a higher learning rate (A2) is worse early and better late. Bng is worse than B on training loss too, so the base
  under the Gaussian is the weak part. This mechanism is my interpretation of the curves; no run isolates it yet.
- **Closest prior work to distinguish from.** Adam-mini (one second-moment scalar per block), NovoGrad (per-layer
  second moment), AdaGrad-Norm, Adafactor, LAMB. Without the Gaussian this change *is* approximately Adam-mini or
  NovoGrad per row. So Adam-mini must be added as a baseline with the same tuning budget, and the claim can only be
  "the Gaussian multiplier improves a block-wise adaptive optimizer", shown by the matched no-Gaussian ablation.
- **Success.** Section 2 rule, with Adam-mini as a second reference (reported, not part of the rule).
- **Cost.** LM only first: stage 1 lr x 4, beta2 x 2 = 8 runs for the candidate, 8 for AdamW, 8 for Adam-mini
  = 4 GPU-h; LM stage 2 for candidate, ablation and Adam-mini = 4 GPU-h (controls shared). About 8 GPU-hours to know
  whether the LM gap closes; a further 12 for the other three tasks only if it does. Plus about a day of code and
  tests (defaults must stay bit-identical to the paper's optimizer).
- **Drop it if.** On the LM stage 1 it is not better than A2's 0.729 held-out, or stage 2 shows candidate minus
  ablation including 0 (then it is Adam-mini and the Gaussian adds nothing), or it loses the CIFAR-10 lead.

### Idea 3. Finish what bench12 left open: A2 + B combined, with the grid edges fixed

- **Change.** No new code: `--prenorm --normalize --no_gauss_bias --factored` together. A2 and B both met the bench12
  default rule on different tasks (A2: CIFAR-10 and LM; B: SST-2 and LM) and were never combined. Extend the lr grids
  where the choice sat on an edge (LM: A2 and AdamW up to 8e-3 and 1.6e-2; CIFAR-10: A2 and AdamW one step up).
- **Evidence.** A2 - P on the LM -0.018 [-0.025, -0.012], B - P -0.006 [-0.011, -0.002]; B - P on SST-2 +0.75
  [+0.06, +1.44]; A2 - P on CIFAR-10 +0.44 [+0.16, +0.72]. Honest limit: even if the two LM gains add, 0.025 is about
  half of the 0.044 gap, and AdamW has not finished its own grid. Alone this is unlikely to tie the LM. Its value is a
  single well-defined GaussW that keeps the CIFAR-10 lead and removes the SST-2 weakness, and it is the right control
  for ideas 1 and 2.
- **Closest prior work to distinguish from.** Adafactor and SM3 (factored or cover-based second moments), normalised
  SGD with momentum, LAMB. Same novelty as the paper: only the Gaussian multiplier is new.
- **Success.** Section 2 rule.
- **Cost.** As one extra arm (with ablation) inside the idea 1 bench: stage 1 about 3 GPU-h, stage 2 about 8 GPU-h.
  Standalone with controls: about 19 GPU-hours.
- **Drop it if.** Its LM stage-1 held-out loss is not below A2's at the extended grid, or the fresh-seed CIFAR-10
  interval of A2 includes 0 once AdamW's learning rate is no longer at the edge (then there is no win left to defend).

### Idea 4. Go back to the Gaussian on top of AdamW (GaussAdamW) for tasks where learning is the bottleneck

- **Change.** No new code; `GaussAdamW` is in the repo as an ablation. With tau = infinity it is exactly AdamW, so
  with tau tuned on held-out data it has a floor that the standalone optimizer lacks.
- **Evidence.** The LM deficit is in the base, not in the Gaussian (B - Bng favours the Gaussian on three tasks).
  bench1-2 had GaussAdamW ahead of AdamW on GPT (1.450 vs 1.497) and CIFAR-10 (87.84 vs 87.04), but with 2 seeds,
  selection on the test metric and a GPT task that overfits, so that is weak.
- **Cost of the idea itself.** It gives up the one-buffer memory claim and reverses the owner's decision of
  2026-11-18 that GaussW is a standalone optimizer. It needs the owner's agreement before any run, which is why it is
  not in the first three.
- **Closest prior work to distinguish from.** AdamW itself; weight-decay variants and any regulariser that pulls
  weights to the tensor mean; max-norm and weight clipping; masked-update methods such as Cautious Optimizers (a mask
  on the update from a sign test) and AdamP. The "outward only" rule is a sign-test mask and will be compared to these.
- **Success.** Section 2 rule, GaussAdamW against AdamW with tau counted in the tuning budget.
- **GPU cost.** LM stage 1 (lr x 3, tau x 4 = 12 runs + 12 AdamW) 4 GPU-h; four-task stage 2 with controls 12 GPU-h
  (its ablation is AdamW itself). About 16 GPU-hours.
- **Drop it if.** The held-out choice on the LM is tau = infinity or within 0.004 (one seed std) of AdamW.

### Idea 5. Check whether the LM gap is a property of the 4000-step budget

- **Change.** Not an optimizer change: the same LM at 8000 or 16000 steps, both optimizers re-tuned. GaussW is still
  falling fast at step 4000 and AdamW is flat, so the gap may narrow with a longer schedule, or not.
- **Why it ranks low.** It cannot make GaussW "better", only relocate the tie, and choosing the budget after seeing
  the result is exactly the freedom the protocol is meant to remove. Worth it only as a pre-registered second LM
  setting inside another bench, never as a replacement for the 4000-step result.
- **Cost.** About 0.35 GPU-h per 8000-step run; 16 stage-1 runs + 32 stage-2 runs = about 17 GPU-hours.
- **Drop it if.** Any of ideas 1-3 is being run; it adds no information about the method.

### Option 6. Stop and publish the tie

This is a real option and costs nothing. What can be said truthfully after bench12: GaussW keeps one state buffer
instead of Adam's two; with 8 seeds it is not distinguishable from tuned AdamW on tiny-shakespeare GPT, CIFAR-10 and
SST-2 (narrow intervals on the first two), it beats tuned SGD on all three, and the Gaussian multiplier is what makes
normalised momentum work on GPT, CIFAR-10 and the LM. It must also say that on a one-pass language model with no
overfitting AdamW is better by 0.044 nats per character (6%), on every seed, and that the prenorm variant halves that
gap without closing it. That is an honest "half the optimizer memory at equal quality on small tasks, with a known
cost on a language model" paper, not a "beats AdamW" paper. Editing the paper is the owner's decision and is not done
here.

Choose this if idea 1's stage 1 fails its drop test: at that point the cheapest and best-supported lead is gone, and
ideas 2-4 each move GaussW closer to an existing optimizer plus a multiplier.

### Not pursued

- A1 (tanh cap, c = 2): no improvement on P on any task, worse than AdamW on SST-2 on 8 of 8 seeds.
- tau warm-up: held-out 0.7775 against 0.7774.
- `floor > 0`: never tested, no evidence either way; it would be a third knob on the Gaussian next to tau and the
  statistics, so it stays out unless idea 1 points to over-damping that tau cannot fix.

## 4. Recommendation

Try, in this order, and stop at the first drop test that fires:

1. **Idea 1** (tau and per-row / MAD z-scores on A2). Strongest lead in the data, no new code, and its stage 1 on the
   LM (8 GPU-hours) is a clean go / no-go.
2. **Idea 3** as an extra arm of the same bench (A2 + B, grid edges fixed), because it shares the controls and is the
   baseline any later claim needs.
3. **Idea 2** (per-row second moment) only if the LM gap survives ideas 1 and 3, with Adam-mini as a baseline.

One bench with ideas 1 and 3 costs about 36 T4-GPU-hours including controls (two accounts or two weeks). If the LM
stage 1 fails the drop test, the spend is 8 GPU-hours and the recommendation becomes option 6.
