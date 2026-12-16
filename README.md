# GaussW: an optimizer with Gaussian z-score step sizes

## Paper

**GaussW: Momentum with Per-Weight Step Sizes from the Weight Distribution**
Muhammad Irfan, 2026. Preprint on arXiv: [arXiv:2612.23077](https://arxiv.org/abs/2612.23077).
Also on Zenodo: [doi.org/10.5281/zenodo.25080188](https://doi.org/10.5281/zenodo.25080188)

```bibtex
@misc{irfan2026gaussw,
  author        = {Irfan, Muhammad},
  title         = {GaussW: Momentum with Per-Weight Step Sizes from the Weight Distribution},
  year          = {2026},
  eprint        = {2612.23077},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.23077}
}
```

**Full description with diagrams, the drawbacks of existing optimizers and what GaussW proposes:
[docs/OPTIMIZER.md](docs/OPTIMIZER.md).**

**Idea.** GaussW is a standalone optimizer (not an add-on to Adam). It keeps one state buffer, momentum, and gives
every weight its own step size from where the weight sits in its tensor's distribution:

    m ← β·m + (1 − β)·g,   d = m̂ / RMS(m̂)                    (per-tensor normalised momentum)
    z = (w − μ) / σ,       s(z) = exp(−z² / 2τ²)               (μ, σ: mean and std of the weight's own tensor)
    w ← w·(1 − lr·λ) − lr · s(z) · d                           (s applied only to steps away from μ)

Typical weights take full steps; outward steps of outliers are damped (not blocked), and steps back toward the mean
are never damped. Adam adapts each weight's step to its gradient history with a second buffer; GaussW adapts it to
the weight's value, with one optimizer-state buffer instead of two (optimizer state only; total memory not measured). `τ = ∞` gives per-tensor-normalised momentum SGD (the ablation). The earlier AdamW-based version is
kept as `GaussAdamW` for comparison.

![Step multiplier](docs/figures/gaussian_scale.svg)

**Variants.**
- `mode="outward"` (default): damp only steps that push a weight further from μ. Outliers can always shrink back.
- `mode="both"`: damp every step of an outlier. Caveat found in testing: as the bulk of the weights converges, σ
  shrinks, outliers' |z| grows and they can freeze far from where the loss wants them.
- `normalize=True`: rescale s to mean 1, so the average step equals AdamW's.
- `per_row=True`: fit μ, σ per output neuron instead of per tensor.
- Added 2026-12-02 for bench12 (not used in the paper; defaults reproduce it bit for bit): `clip_mode="tanh"` (smooth
  cap c·tanh(d/c)), `prenorm=True` (unit-RMS gradient before momentum), `factored=True` (Adafactor-style row×column
  second moment, O(p+q) extra memory), `tau_warmup=W` (1/τ ramps from 0 over W steps), `dispersion="mad"` (median and
  1.4826·MAD instead of mean and std). bench.py flags of the same names; `--task lm` = one-pass TinyStories GPT.

**Goal: train and fine-tune in fewer epochs.** Damping alone would make steps smaller, so the speed-up has to come
from stability: outlier weights are what blow up at high learning rates, so if GaussW keeps them in check it should
tolerate a larger learning rate than AdamW and reach the same accuracy in fewer steps. With `normalize=True` the
budget taken from outliers goes to the typical weights, which then move faster than under AdamW. The benchmark
therefore measures **steps to reach AdamW's best final accuracy/loss** (`analyze.py`), with both optimizers tuned on
the same, wider-than-usual learning-rate grid, on training from scratch (GPT, CIFAR-10) and fine-tuning (DistilBERT
on SST-2).

**Side benefit for LLMs.** Outlier weights and activations are what break low-bit quantization, and Adam's
per-coordinate scaling is a known cause (Outlier-Safe Pre-Training, Park et al., ACL 2025, fixes it by switching to
Muon). GaussW attacks weight outliers directly in the update rule. Hypothesis: same loss as AdamW, lower weight kurtosis,
smaller loss increase under 4-bit quantization.

**Prior work checked (Nov 2026).** ZNorm (z-scores *gradients*, not weights), LARS/LAMB (per-layer trust ratio),
Adafactor (relative step by parameter RMS), kurtosis regularisation (KURE), OSP (Muon). No per-weight z-score
step size found.

## Layout
- `gaussw/optimizer.py`: the optimizer and `gaussian_scale`.
- `tests/test_gaussw.py`: `pytest tests/` (needs torch). τ=∞ equals `torch.optim.AdamW` exactly.
- `bench.py`: char-level GPT and CIFAR-10 CNN from scratch, DistilBERT on SST-2 fine-tuning; dense learning curves.
- `analyze.py results_dir`: steps-to-target and speed-up vs AdamW (`python3 analyze.py` runs a self-check).
