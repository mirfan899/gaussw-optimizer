# GaussW optimizer
See README.md for the idea and variants. Rules: run tests and benchmarks on Kaggle (account mirfan899, notebook in
/root/irfan/kaggle-gaussw, check every imported file has a `%%writefile` cell), never on the VPS; compare against an
AdamW tuned on the same learning-rate grid; take numbers only from result JSONs; push with mirfan899; repo is public (since 2026-12-16, linked from arXiv:2612.23077).

## Results (2026-11-18, results/bench1 = first run GPT, results/bench2 = rerun; 2 seeds each)
- GPT (tiny-shakespeare, 3000 steps): gaussw_out_t1 lr4e-3 val 1.450 (1.447/1.453). Best AdamW with strong decay
  (wd 1.0, lr 1e-3) 1.497 (1.495/1.499). Gap survives the weight-decay control. No speed-up to AdamW's best.
- CIFAR-10 (10 epochs): gaussw_out_t2_norm lr1e-2 87.84 vs AdamW 87.04 (seed spread ~0.1); reaches AdamW's final in 9 epochs (1.11x).
  Best lr is the top of the grid for both: try higher lr before claiming.
- SST-2: GaussW 91.0 vs AdamW 90.5, within seed noise (~0.6); the 1.54x "speed-up" is noise.
- GaussW consistently lowers max |z| of weights (CIFAR 3.5 vs 7.6).
- Paper: `paper/main.tex` (ICLR style, 5 pages). Numbers come from `paper/make_results.py` (reads results/bench*);
  rerun it after adding results. Next experiments for the paper: wider CIFAR lr grid, a larger LM that does not overfit.

## Direction (2026-11-18, user): GaussW is a NEW standalone optimizer, not an AdamW add-on
- `GaussW` = momentum (one buffer) + per-tensor unit-RMS normalisation + Gaussian z-score step size (outward).
  `GaussAdamW` = old AdamW-based version, ablation only. results/bench1-2 "gaussw" runs are GaussAdamW.
- bench3 (Kaggle mirfancof/gaussw-bench3, /root/irfan/kaggle-gaussw3, account via /root/irfan/kaggle2.sh): GaussW tau 1/2/inf
  vs AdamW (reused from bench1-2, same code) and SGD-momentum on GPT, CIFAR-10 (lr grid to 3e-2), SST-2.
  When done: copy JSONs to results/bench3, extend paper/make_results.py, rewrite paper around the standalone optimizer.

## Paper (2026-11-19): rewritten around the standalone optimizer
- paper/main.tex, numbers from paper/make_results.py (variants: adamw, sgd, gaussadamw, noGauss, gw_tensor, gw_row,
  gw_row_clip). Results: per-row GaussW beats tuned AdamW on GPT (1.444 vs 1.497) and CIFAR-10 (88.4 vs 87.9);
  without the Gaussian far worse; fine-tuning (SST-2) is the weak spot (diverges at lr >= 5e-5).
- bench5 (step cap, results/bench5): per-row + cap fixes fine-tuning: SST-2 90.6 at lr 2e-5 (AdamW 90.5), stable at
  5e-5 (89.0), still diverges at 1e-4. Cap is free on GPT (1.443) and CIFAR (88.5). In paper (Method + Fine-tuning).
- bench6 (results/bench6): AdamW GPT at lr 5e-4 is worse (wd 0.3: 1.578, wd 1.0: 1.588) than at 1e-3 (1.497), so
  AdamW's tuned baseline is settled. Untested: AdamW wd 0.1 at 5e-4 (wd 0.1 is AdamW's worst decay anyway).

## Audit fixes (2026-11-23)
- Paper reframed: per-tensor GaussW (comparable grid) is the main comparison with AdamW. GPT 1.449 vs 1.497 (Welch 95% CI
  of the difference [-0.075, -0.022]); CIFAR-10 tied (88.0 vs 87.9); per-row/cap means are higher but CIs include 0.
- Fig. 2 now shows each method's best-final-loss curve (old figure used AdamW's worst lr to show "overfitting").
- make_results.py: Welch CIs, tuning-budget table (Table 2, dagger = best lr at grid edge), noGauss split by norm
  (noGauss / noGauss_row / noGauss_row_clip), sorted glob, NSeeds computed. Template: ICLR 2027.
- Not yet run: bench7 (`~/personal/kaggle/gaussw-bench7`, 55 runs, ~5-6 h T4): seed 2 at every best setting, AdamW wd
  on CIFAR-10, grid edges for per-row/cap, noGauss below 1e-3 on GPT. Copy outputs to results/bench7 and rebuild.
- bench7 (DONE 2026-11-24, results/bench7, tauqueerdanish/gaussw-bench7, 20 runs): ONLY seed 2 at each variant's
  best setting. make_results selects settings on seeds 0-1, then reports all seeds. With 3 seeds the GPT per-row/cap
  CIs exclude 0 ([-0.069,-0.034], [-0.065,-0.042]) and CIFAR per-row/cap CIs exclude 0 (+0.2..+0.8, under 1 point, smaller grid).
  The planned 55-run bench7 (~/personal/kaggle/gaussw-bench7) is NOT run; if run, drop its seed-2-at-best runs or put the
  rest in results/bench8+ so seed 2 is not counted twice.

## bench10/bench11 (2026-11-30): pre-registered confirmation complete
8 seeds: GaussW ties AdamW (CIs include 0, narrow on GPT/CIFAR), beats SGD on all three; removing the Gaussian hurts on
GPT and CIFAR-10, not SST-2. In paper sec:confirm (macros CgSeeds=8, Cg*DNg*). See PROTOCOL.md. No experiments outstanding.

## bench12 (2026-12-02): prototypes from notes.txt, built not run
Optional GaussW args (clip_mode tanh, prenorm, factored, tau_warmup, dispersion mad; defaults = paper, bit-identical) and
`--task lm` (one-pass TinyStories). Pre-registration in PROTOCOL.md; notebooks from make_bench12.py in
/root/irfan/kaggle-gaussw-notes/gaussw-bench12-{main,lm} (not pushed). Paper v1 unchanged.

## bench14 (2026-12-07): confirmation of the prenorm-MAD variant C, verdict NOT BETTER
C - AdamW, seeds 9-16: GPT +0.033 [+0.025, +0.041] and LM +0.036 [+0.031, +0.041] (AdamW better), CIFAR-10 +0.59
[+0.40, +0.79] (C better, C - Cng also excludes 0), SST-2 +0.16 [-0.22, +0.53] (not shown). All 150 runs present.
Paper: new sec:variant + Table 5 (macros Tw*/Th*/Fo* from make_results.bench14()), abstract/limitations/conclusion say AdamW wins the LM; 12 pages.
