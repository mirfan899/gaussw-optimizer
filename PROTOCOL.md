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

## bench9 selection rules (fixed 2026-11-25, after bench8, before any bench9 run)
Two points the earlier text left open, now fixed:
1. Ties on the held-out metric (equal at the stored precision): pick the setting with the lower learning rate; if still tied, the base setting. (Only SST-2 AdamW wd_up vs lr_up tied: wd_up has the lower lr, so wd_up.)
2. Variants (per_row, no_gauss_bias, stat_beta 0.9/0.99): a variant wins a task if its held-out metric beats the GaussW base on that task. It enters the method only with wins on >= 2 of 3 tasks, and only the single variant with the most wins enters (variants are not combined, since combinations were not run). Result: per_row won 3/3, the others 2/3 each, so only per_row enters; the others stay ablations.
GaussW and AdamW per task = best held-out setting among the allowed bench8 runs (bench9_selection.json, produced by make_bench9.py from the bench8 JSON files). SGD was not tuned in bench8, so bench9 stage 1 runs an SGD lr grid (seed 0, --holdout, wd fixed: gpt 0, cifar 5e-4, sst2 0.01; lr gpt {0.1,0.3,1}, cifar {0.03,0.1,0.3}, sst2 {3e-3,1e-2,3e-2,1e-1}) and picks the best held-out lr (tie -> lower lr) before seeds 1-3. If the best lr is at an edge of the grid it is reported as such.
bench9 runs use --holdout (same data as bench8, test scored once), seeds 1, 2, 3.
Caveats to report: GaussW had 11 variants and AdamW 7 in bench8; selection used a single seed.

## bench9 run log (2026-11-26)
- Kernel version 1 (tauqueerdanish/gaussw-bench9) ran the SGD lr grid (stage 1, seed 0, --holdout) and then crashed in the cell that selects the SGD lr (a Python bug: a JSON "true" pasted into code). No seed 1-3 run was started.
- The stage-1 held-out results (results/bench9/stage1) picked by the rule above: GPT lr 0.3 (interior), CIFAR-10 lr 0.3 (UPPER EDGE of the grid 0.03/0.1/0.3), SST-2 lr 0.003 (LOWER EDGE of the grid 0.003/0.01/0.03/0.1). SGD may be under-tuned on CIFAR-10 and SST-2; report this.
- The weekly GPU quota of the tauqueerdanish account ran out, so the confirmation runs (GaussW and AdamW at the bench8 choices, SGD at the lr above, seeds 1-3, 27 runs) run as mirfan899/gaussw-bench9. The notebook no longer has a stage 1 (make_bench9.py updated). Nothing else changed: no test number was used to choose a setting.

## bench9 result and bench10 (added 2026-11-26, after bench9 was read, before any bench10 run)
bench9 (seeds 1-3, test scored once): the 95% CI of GaussW minus AdamW includes 0 on all three tasks
(GPT loss +0.005 [-0.017, +0.028]; CIFAR-10 +0.17 [-0.26, +0.60]; SST-2 -1.11 [-3.39, +1.18]); GaussW beats SGD on all three
(CI excludes 0; the SGD lr is at the grid edge on CIFAR-10 and SST-2). The three-seed intervals are too wide to show equivalence.
- bench10 = seeds 4-8 at exactly the bench9 settings (bench9_selection.json, SGD lr as in bench9), --holdout, test scored once.
  Built by make_bench10.py (kernel mirfan899/gaussw-bench10, two GPU queues). No setting is changed after seeing bench9.
- The final analysis POOLS seeds 1-8 whatever bench10 shows (no stopping on the outcome). The claims rules above apply unchanged.
- Optimizer-state memory is measured with mem_measure.py (bytes of per-parameter optimizer tensors after one step).

## bench11: ablation without the Gaussian (added 2026-11-26, before any bench11 run)
Tests the paper's central mechanism claim under the confirmation protocol. For each task, the GaussW setting chosen in bench9
(bench9_selection.json, per-row normalisation) is run with tau = infinity (no Gaussian; per-row normalised momentum SGD), the only change,
at seeds 1-8 (--holdout, test scored once), built by make_bench11.py (kernel mirfan899/gaussw-bench11, 24 runs).
- Analysis: paired over seeds with the GaussW runs of bench9 (seeds 1-3) and bench10 (seeds 4-8); mean difference GaussW minus
  no-Gaussian with its 95% t-interval, per task.
- Allowed claim: "the Gaussian multiplier improves normalised momentum on task T" only if that interval excludes 0 in the favourable direction.
  If it includes 0 on a task, the paper says the exploratory ablation (every learning rate tested) is not confirmed there.

## bench10 and bench11 results (2026-11-30)
Ran as tauqueerdanish/gaussw-bench10 and mirfan899/gaussw-bench11 (Kaggle queued them ~16 h; identical copies on
muzammalhassan1 also ran and agree within GPU nondeterminism, max 0.9 points; not used). Pooled seeds 1-8:
- GaussW - AdamW: GPT +0.001 [-0.013, +0.015]; CIFAR-10 +0.01 [-0.23, +0.25]; SST-2 -0.67 [-1.52, +0.17]. No claim of beating AdamW.
- GaussW - SGD excludes 0 on all three (GaussW better).
- GaussW - no-Gaussian: GPT -1.246 [-1.333, -1.159], CIFAR-10 +0.79 [+0.43, +1.16] (GaussW better), SST-2 +0.13 [-0.81, +1.06].

## bench12: post-paper prototypes (pre-registered 2026-12-02, before any bench12 run)
Source: notes.txt. New, labelled experiments; they do not replace or re-analyse the pre-registered bench9-11 GaussW, and
nothing here changes the arXiv v1 paper. Code: optional GaussW arguments added 2026-12-02 (defaults verified bit-identical
to the paper's optimizer on CPU, 256 option combinations). Notebooks built by make_bench12.py (2x T4, account mirfan899).
- Methods. P = paper GaussW at its bench9 setting (per-row normalisation, bench9_selection.json). Prototypes, each = P plus:
  A1 `--no_gauss_bias --normalize --clip 2 --clip_mode tanh` (smooth cap, c = 2 fixed for every task, not tuned: the
  point is to remove the task-specific c); A2 `--no_gauss_bias --normalize --prenorm`; B `--factored` (beta2 = the task's
  AdamW beta2: 0.95 GPT/LM, 0.999 CIFAR-10/SST-2). AdamW = bench9 setting.
  Bng = B with tau = infinity at B's selected lr, the only change (matched no-Gaussian ablation, as bench11): a gain of B
  is credited to the Gaussian multiplier only if B - Bng also excludes 0 in the favourable direction.
- Tasks. GPT, CIFAR-10, SST-2 exactly as bench9 (--holdout). New: `lm` = the same GPT, byte-level, on TinyStories in ONE pass
  (4000 steps x 64 x 256 = 65.5M training characters, each seen once; held-out = the next 2M training characters;
  test = first 2M characters of the TinyStories validation split), wd 0.1, beta2 0.95, tau 1.
- Stage 1 (seed 0, --holdout; select ONLY on the held-out metric, bench12_select.py: best mean held-out metric, NaN or
  missing = worst, ties -> lower lr; grid-edge choices reported). GPT/CIFAR/SST-2: each prototype gets lr x{0.5, 1, 2}
  of P's lr (3 runs; AdamW and P keep their bench8 tuning, 7 and 11 runs, so the prototypes are, if anything, under-tuned).
  LM (nothing tuned before): AdamW, P, A1, A2, B each get lr {5e-4, 1e-3, 2e-3, 4e-3} (4 runs each, same grid).
  Selection runs inside the notebook between the stages, so no human choice enters.
- Stage 2 (confirmation): selected settings at seeds 1-8, --holdout, test scored once. GPT/CIFAR/SST-2 controls are the
  existing bench9 (seeds 1-3) and bench10 (seeds 4-8) AdamW and P runs (same code path, not re-run). LM: all five methods.
- Primary metric: the test metric of each task (GPT and LM test val_loss, CIFAR-10 test_acc, SST-2 GLUE-validation val_acc).
  Analysis: per task and prototype X, paired-by-seed mean difference X - AdamW and X - P with the 95% t-interval (8 seeds,
  t = 2.365). Also B - Bng per task, and on LM: P - AdamW. Secondary (descriptive only): train_loss (GPT, LM), kurtosis, max |z|, 4-bit loss.
- Hypotheses. H1: A1 or A2 improves P on SST-2 (the fine-tuning weak spot) without being worse on GPT or CIFAR-10.
  H2: B improves P on SST-2 and LM. H3: on LM (no overfitting) P vs AdamW tells whether the GPT tie holds without the
  regularisation confound.
- Claims allowed. "X beats AdamW / improves GaussW on T" only if that interval excludes 0 in the favourable direction.
  29 intervals are computed with no multiplicity correction; say so with any claim. A prototype is recommended as a new
  default only if it improves P on >= 2 of the 4 tasks and is significantly worse on none.
- Priority (owner, 2026-12-02): the one-pass LM (no overfitting, train_loss logged) matters more than any variant; run
  gaussw-bench12-lm first. Secondary options only on the LM, as exploratory screens (seed 0, held-out, lr 1e-3, one change
  each; NOT confirmed, only to decide whether a bench13 is worth it): --tau_warmup 200 (= the lr warm-up) and per-row MAD
  (--per_row --dispersion mad). Reference: P's lr-1e-3 stage-1 run. floor was not screened (budget).
- Budget (estimates from bench10/11 per-run times): gaussw-bench12-lm 70 runs, ~12.7 T4-GPU-h, ~6.7 h wall on 2x T4;
  gaussw-bench12-main 123 runs, ~18.2 T4-GPU-h, ~9.5 h wall. Results go to results/bench12/ (make_results.py ignores bench8+).

## bench13 stage 1: go / no-go on the language model (pre-registered 2026-12-05, before any bench13 run)
Source: NEXT_PLAN.md ideas 1 and 3, after bench12's verdict "not better" (AdamW ahead of every GaussW version on the
one-pass TinyStories LM). Owner's go-ahead 2026-12-05. Exploration only: seed 0, `--holdout`, held-out `tune_loss`;
the test metric in the same JSON is not used for any choice. Notebook gaussw-bench13-lm, built by make_bench13.py (2x T4).
- Task: `lm` exactly as bench12 (4000 steps x 64 x 256, one pass).
- GaussW family, base A2 (`--norm row --no_gauss_bias --normalize --prenorm`, wd 0.1, beta2 0.95): z-statistics
  {per tensor, per row} x {std, MAD} x tau {1, 2} x lr {2e-3, 4e-3, 8e-3} = 24 runs. The arm "per tensor, std, tau 1" is A2
  itself with its grid extended upwards (bench12 chose 4e-3, the edge).
- A2 + B (`--prenorm --factored`, tau 1), lr {2e-3, 4e-3, 8e-3} = 3 runs (idea 3; reported, not part of the drop test).
- AdamW, equal budget of 24 runs: lr {2e-3, 4e-3, 8e-3, 1.6e-2} x wd {0.03, 0.1, 0.3} x beta2 {0.95, 0.99} (bench12 chose
  lr 4e-3, the edge of its grid).
- Selection: lowest held-out loss; NaN or missing = worst; ties -> lower lr, then tau 1, then std, then per tensor.
- Drop test (fixed in NEXT_PLAN.md): GO only if the best member of the 24-run GaussW family has held-out loss below 0.715.
  Reported next to it: the gap to the best of the 24 AdamW runs (bench12: A2 0.729, AdamW 0.706). If the best arm is
  "tau 2 with the paper's statistics" it is a better-tuned A2, not a new method, and is reported that way. MAD is kept
  only if it beats the same statistics with std at the family's best tau by more than 0.004 (one seed std in bench12).
- NO-GO: no confirmation is built; the recommendation becomes NEXT_PLAN option 6 (publish the tie with the LM loss).
- GO: a confirmation (four tasks, fresh seeds 9-16, AdamW and P re-run as controls, matched no-Gaussian ablation,
  NEXT_PLAN section 2) is pre-registered separately before it is built. Nothing in stage 1 is a result for the paper.
- Budget: 51 runs, about 10.3 T4-GPU-h, about 5.5 h wall. Limits: one seed; 51 held-out comparisons, no correction.

## bench14: confirmation of the bench13 candidate (pre-registered 2026-12-06, before any bench14 run)
Source: bench13 stage 1 was a GO by its fixed rule (best GaussW family member 0.7116 < 0.715), a thin one: one seed,
margin 0.0034, AdamW's best run 0.035 ahead, fixed-seed GaussW runs differing by about 0.01 between notebooks. Owner's
"run" 2026-12-06. Rules of NEXT_PLAN.md section 2. Notebooks built by make_bench14.py (2x T4): gaussw-bench14-lm,
gaussw-bench14-gptcifar, gaussw-bench14-sst2.
- Candidate (one, named now). C = A2 with per-tensor MAD z-scores: P's per-task wd, beta2 and tau (GPT and LM 1, CIFAR-10
  and SST-2 2) plus `--no_gauss_bias --normalize --prenorm --dispersion mad`. Per-row MAD, tau 2 and A2 + B are not run.
- Arms, all four tasks (as bench12), fresh seeds 9-16, `--holdout`, test scored once: AdamW, P (paper GaussW at its
  bench9 / bench12 setting, not re-tuned), C, and Cng = C at C's selected setting with tau = infinity (the only change).
- Stage 1 (seed 0, held-out metric only, bench14_select.py inside the notebook: best run, NaN or missing = worst, ties ->
  first listed, grid-edge choices reported).
  C: lr = A2's bench12 lr x {0.5, 1, 2} on GPT {2.5e-4, 5e-4, 1e-3}, CIFAR-10 {1e-2, 2e-2, 4e-2}, SST-2 {5e-6, 1e-5,
  2e-5}; LM {5e-4, 1e-3, 2e-3} (bench13 chose 2e-3, the lower edge, so the grid is extended downwards once).
  AdamW: its earlier choice plus its grid edge extended once. GPT wd {3, 9} (lr 1e-3, beta2 0.95); CIFAR-10 lr {0.06,
  0.12} (wd 0.05); SST-2 wd {0.03, 0.09} (lr 5e-5); LM lr 8e-3 with wd {0.3, 1.0} x beta2 {0.99, 0.999} (bench13 chose
  wd 0.3, beta2 0.99, both at an edge). AdamW's total tuning on each task stays at or above C's.
- Primary outcome (4 intervals): per task, paired-by-seed C - AdamW on the test metric (GPT and LM val_loss, CIFAR-10
  test_acc, SST-2 val_acc), 95% t-interval, 8 seeds, t = 2.365. No multiplicity correction; say so with any claim.
- Success (owner's rule): the interval excludes 0 in C's favour on at least one task and excludes 0 against C on none.
  A tie on all four is not success. A gain is credited to the Gaussian only if C - Cng also excludes 0 that way.
- Secondary (descriptive): C - P, P - AdamW, C - Cng per task; train loss, kurtosis, max |z|. Seeds 1-8 results are not
  pooled with seeds 9-16.
- If not success: NEXT_PLAN option 6 (publish the tie, with the LM loss stated). No further variant is tried on these seeds.
- Budget (estimates): lm 39 runs, 8.8 T4-GPU-h; gptcifar 74 runs, 9.7; sst2 37 runs, 7.1. Results go to results/bench14/.
