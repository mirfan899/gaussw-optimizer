# GaussW optimizer
See README.md for the idea and variants. Rules: run tests and benchmarks on Kaggle (account mirfan899, notebook in
/root/irfan/kaggle-gaussw, check every imported file has a `%%writefile` cell), never on the VPS; compare against an
AdamW tuned on the same learning-rate grid; take numbers only from result JSONs; push with mirfan899; repo is private.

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
