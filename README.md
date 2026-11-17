# GaussW: Gaussian z-score step sizes

**Idea.** For every parameter tensor (weights and biases separately), fit a normal distribution N(μ, σ²) to its current
values. Each weight's AdamW step is multiplied by a Gaussian of its z-score,

    z = (w − μ) / σ,      s(z) = floor + (1 − floor) · exp(−z² / 2τ²),      w ← w − lr · s(z) · adam_step

so typical weights move as in AdamW and outlying weights move less. `τ = ∞` recovers AdamW exactly; no state beyond
Adam's two moments.

**Variants.**
- `mode="outward"` (default): damp only steps that push a weight further from μ. Outliers can always shrink back.
- `mode="both"`: damp every step of an outlier. Caveat found in testing: as the bulk of the weights converges, σ
  shrinks, outliers' |z| grows and they can freeze far from where the loss wants them.
- `normalize=True`: rescale s to mean 1, so the average step equals AdamW's.
- `per_row=True`: fit μ, σ per output neuron instead of per tensor.

**Goal: train and fine-tune in fewer epochs.** Damping alone would make steps smaller, so the speed-up has to come
from stability: outlier weights are what blow up at high learning rates, so if GaussW keeps them in check it should
tolerate a larger learning rate than AdamW and reach the same accuracy in fewer steps. With `normalize=True` the
budget taken from outliers goes to the typical weights, which then move faster than under AdamW. The benchmark
therefore measures **steps to reach AdamW's best final accuracy/loss** (`analyze.py`), with both optimizers tuned on
the same, wider-than-usual learning-rate grid, on training from scratch (GPT, CIFAR-10) and fine-tuning (DistilBERT
on SST-2).

**Side benefit for LLMs.** Outlier weights and activations are what break low-bit quantization, and Adam's
per-coordinate scaling is a known cause (Outlier-Safe Pre-Training, Park et al., ACL 2025, fixes it by switching to
Muon). GaussW attacks weight outliers directly inside AdamW. Hypothesis: same loss as AdamW, lower weight kurtosis,
smaller loss increase under 4-bit quantization.

**Prior work checked (Nov 2026).** ZNorm (z-scores *gradients*, not weights), LARS/LAMB (per-layer trust ratio),
Adafactor (relative step by parameter RMS), kurtosis regularisation (KURE), OSP (Muon). No per-weight z-score
step size found.

## Layout
- `gaussw/optimizer.py`: the optimizer and `gaussian_scale`.
- `tests/test_gaussw.py`: `pytest tests/` (needs torch). τ=∞ equals `torch.optim.AdamW` exactly.
- `bench.py`: char-level GPT and CIFAR-10 CNN from scratch, DistilBERT on SST-2 fine-tuning; dense learning curves.
- `analyze.py results_dir`: steps-to-target and speed-up vs AdamW (`python3 analyze.py` runs a self-check).
