"""GaussW: an optimizer whose per-weight step size comes from where the weight sits in its tensor's distribution.

GaussW (the optimizer proposed here) keeps ONE state, a momentum buffer m (half of Adam's memory). Each step:
    m <- beta m + (1 - beta) g                      (bias-corrected)
    d  = m / rms_tensor(m)                          per-tensor normalised direction: no per-coordinate gradient statistics
    w <- w (1 - lr wd) - lr * s(z) * d              s(z): Gaussian of the weight's z-score within its tensor
Adam adapts each coordinate's step to its gradient history; GaussW adapts it to the weight's value.
tau=inf gives per-tensor-normalised momentum SGD (the ablation without the Gaussian).

GaussAdamW (kept as an ablation): the same Gaussian multiplier on top of an AdamW step.

For each parameter tensor (weights and biases separately) we fit N(mu, sigma^2) to its current values,
z = (w - mu) / sigma, and multiply the Adam step of every coordinate by

    s(z) = floor + (1 - floor) * exp(-z^2 / (2 tau^2))

so typical weights move as in AdamW and outlying weights move less.
  mode="both":    damp every coordinate by s(z) (the plain idea).
  mode="outward": damp only coordinates whose step moves w further from mu; outliers can shrink back freely.
  normalize=True: divide s by its mean over the tensor (or row), so the average step size equals AdamW's.
  per_row=True:   fit mu, sigma per output row (per neuron) instead of per tensor.
tau=inf gives AdamW exactly. No optimizer state beyond Adam's two moments.
"""
import math
import torch


def gaussian_scale(w, step, tau, floor=0.0, mode="outward", normalize=False, per_row=False):
    """Multiplier for the step `step` (the change about to be added to w), same shape as w."""
    if math.isinf(tau) or w.numel() < 2:
        return torch.ones_like(w)
    x = w.reshape(w.shape[0], -1) if per_row and w.dim() > 1 else w.reshape(1, -1)
    mu = x.mean(1, keepdim=True)
    d = x - mu
    z = d / x.std(1, keepdim=True).clamp_min(1e-12)       # constant tensor (e.g. zero-init bias): z = 0, s = 1
    s = floor + (1 - floor) * torch.exp(-0.5 * (z / tau) ** 2)
    if mode == "outward":
        s = torch.where(step.reshape_as(x) * d > 0, s, torch.ones_like(s))
    elif mode != "both":
        raise ValueError(f"mode must be 'outward' or 'both', got {mode!r}")
    if normalize:
        s = s / s.mean(1, keepdim=True)
    return s.reshape_as(w)


class GaussAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                 tau=2.0, floor=0.0, mode="outward", normalize=False, per_row=False):
        if lr <= 0 or tau <= 0 or not 0 <= floor <= 1:
            raise ValueError("need lr > 0, tau > 0, 0 <= floor <= 1")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, tau=tau,
                                      floor=floor, mode=mode, normalize=normalize, per_row=per_row))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"], st["m"], st["v"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                st["step"] += 1
                t = st["step"]
                st["m"].lerp_(p.grad, 1 - b1)
                st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                upd = (st["m"] / (1 - b1 ** t)) / ((st["v"] / (1 - b2 ** t)).sqrt() + g["eps"])
                upd.mul_(gaussian_scale(p, -upd, g["tau"], g["floor"], g["mode"], g["normalize"], g["per_row"]))
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(upd, alpha=-g["lr"])
        return loss


class GaussW(torch.optim.Optimizer):
    """Standalone GaussW: momentum + per-tensor normalisation + Gaussian z-score step sizes (one state buffer)."""

    def __init__(self, params, lr=1e-3, beta=0.9, eps=1e-8, weight_decay=0.01,
                 tau=2.0, floor=0.0, mode="outward", normalize=False, per_row=False, norm="tensor", clip=None):
        """norm="tensor": unit RMS step per tensor. norm="row": unit RMS per row (output neuron / embedding row),
        so sparse gradients (embedding tables, where few rows are active) do not get inflated steps.
        clip=c: cap every coordinate of the normalised direction at |d| <= c, i.e. no weight moves more than c*lr
        per step. Normalisation alone lets a coordinate that dominates its row/tensor take a step of up to
        sqrt(n)*lr; Adam bounds each step by about lr, which matters for spiky fine-tuning gradients."""
        if lr <= 0 or tau <= 0 or not 0 <= floor <= 1 or not 0 <= beta < 1 or norm not in ("tensor", "row"):
            raise ValueError("need lr > 0, tau > 0, 0 <= floor <= 1, 0 <= beta < 1, norm in {tensor, row}")
        if clip is not None and clip <= 0:
            raise ValueError("clip must be positive or None")
        super().__init__(params, dict(lr=lr, beta=beta, eps=eps, weight_decay=weight_decay, tau=tau, floor=floor,
                                      mode=mode, normalize=normalize, per_row=per_row, norm=norm, clip=clip))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"], st["m"] = 0, torch.zeros_like(p)
                st["step"] += 1
                st["m"].lerp_(p.grad, 1 - g["beta"])
                d = st["m"] / (1 - g["beta"] ** st["step"])
                if g["norm"] == "row" and d.dim() > 1:              # unit RMS per row
                    d = d / (d.pow(2).mean(dim=tuple(range(1, d.dim())), keepdim=True).sqrt() + g["eps"])
                else:                                                # unit RMS per tensor
                    d = d / (d.pow(2).mean().sqrt() + g["eps"])
                if g["clip"] is not None:                            # per-weight trust bound: |step| <= clip * lr
                    d = d.clamp(-g["clip"], g["clip"])
                d.mul_(gaussian_scale(p, -d, g["tau"], g["floor"], g["mode"], g["normalize"], g["per_row"]))
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(d, alpha=-g["lr"])
        return loss
