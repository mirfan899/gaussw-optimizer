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


def _rows(w, per_row):
    return w.reshape(w.shape[0], -1) if per_row and w.dim() > 1 else w.reshape(1, -1)


def _mad_stats(x):
    """Median and 1.4826 * median absolute deviation per row (robust to outliers). Rows whose MAD is 0 (more than
    half the values equal, e.g. a mostly-constant bias) fall back to the std, so they are not frozen by z = inf."""
    mu = x.median(1, keepdim=True).values
    mad = (x - mu).abs().median(1, keepdim=True).values.mul_(1.4826)
    return mu, torch.where(mad > 0, mad, x.std(1, keepdim=True))


def gaussian_scale(w, step, tau, floor=0.0, mode="outward", normalize=False, per_row=False, mu=None, sd=None,
                   dispersion="std"):
    """Multiplier for the step `step` (the change about to be added to w), same shape as w.
    mu, sd: statistics to use (e.g. running averages); default = mean and std of w right now
    (dispersion="mad": median and 1.4826 * MAD, per row if per_row)."""
    if mode not in ("outward", "both"):
        raise ValueError(f"mode must be 'outward' or 'both', got {mode!r}")
    if math.isinf(tau) or w.numel() < 2:
        return torch.ones_like(w)
    x = _rows(w, per_row)
    if mu is None:
        mu, sd = _mad_stats(x) if dispersion == "mad" else (x.mean(1, keepdim=True), x.std(1, keepdim=True))
    diff = x - mu
    if mode == "outward":
        # Compute the inward mask before mutating `diff` in-place into z and then s.
        inward = step.reshape_as(x).mul(diff) <= 0
    s = diff.div_(sd.clamp_min(1e-12)).div_(tau).pow_(2).mul_(-0.5).exp_()  # constant tensor: z = 0, s = 1
    if floor:
        s.mul_(1 - floor).add_(floor)
    if mode == "outward":
        s.masked_fill_(inward, 1.0)
    if normalize:
        s.div_(s.mean(1, keepdim=True))
    return s.reshape_as(w)


def running_stats(p, st, g):
    """stat_beta > 0: exponential moving averages of the tensor's (or each row's) mean and variance,
    bias-corrected like Adam's moments, so the Gaussian follows the weights' history instead of a
    single step. stat_beta = 0 (default): (None, None) = fresh statistics every step."""
    b = g["stat_beta"]
    if not b or math.isinf(g["tau"]) or p.numel() < 2:
        return None, None
    x = _rows(p, g["per_row"])
    if "mu" not in st:
        st["mu"] = torch.zeros(x.shape[0], 1, device=p.device, dtype=p.dtype)
        st["var"] = torch.zeros_like(st["mu"])
        st["stat_step"] = 0
    st["stat_step"] += 1
    st["mu"].lerp_(x.mean(1, keepdim=True), 1 - b)
    st["var"].lerp_(x.var(1, keepdim=True), 1 - b)
    c = 1 - b ** st["stat_step"]
    return st["mu"] / c, (st["var"] / c).sqrt()


class GaussAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                 tau=2.0, floor=0.0, mode="outward", normalize=False, per_row=False, stat_beta=0.0):
        if lr <= 0 or tau <= 0 or not 0 <= floor <= 1:
            raise ValueError("need lr > 0, tau > 0, 0 <= floor <= 1")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, tau=tau,
                                      floor=floor, mode=mode, normalize=normalize, per_row=per_row, stat_beta=stat_beta))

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
                upd = (st["m"] / (1 - b1 ** t)).div_((st["v"] / (1 - b2 ** t)).sqrt_().add_(g["eps"]))
                upd.neg_()
                upd.mul_(gaussian_scale(p, upd, g["tau"], g["floor"], g["mode"], g["normalize"], g["per_row"],
                                        *running_stats(p, st, g)))
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(upd, alpha=g["lr"])
        return loss


def _unit_rms_(d, row, eps):
    """In place: unit RMS per row (row=True and d.dim() > 1) or per tensor."""
    if row and d.dim() > 1:
        dims = tuple(range(1, d.dim()))
        rms = torch.linalg.vector_norm(d, dim=dims, keepdim=True).div_(math.sqrt(d.numel() // d.shape[0]))
    else:
        rms = torch.linalg.vector_norm(d).div_(math.sqrt(d.numel()))
    return d.div_(rms.add_(eps))


def _factored_v(st, grad, beta2):
    """Adafactor-style second moment: running row and column means of grad^2 (O(p+q) memory for a p x q matrix,
    conv kernels as shape[0] x rest), v_hat = outer(row, col) / mean(row); full v for 1-D tensors. Bias-corrected."""
    g2 = grad.square()
    st["v_step"] = st.get("v_step", 0) + 1
    c = 1 - beta2 ** st["v_step"]
    if grad.dim() < 2:
        if "v" not in st:
            st["v"] = torch.zeros_like(grad)
        st["v"].lerp_(g2, 1 - beta2)
        return st["v"] / c
    x = g2.reshape(grad.shape[0], -1)
    if "v_row" not in st:
        st["v_row"], st["v_col"] = x.new_zeros(x.shape[0], 1), x.new_zeros(1, x.shape[1])
    st["v_row"].lerp_(x.mean(1, keepdim=True), 1 - beta2)
    st["v_col"].lerp_(x.mean(0, keepdim=True), 1 - beta2)
    v = (st["v_row"] * st["v_col"]).div_(st["v_row"].mean().clamp_min(1e-30) * c)
    return v.reshape_as(grad)


class GaussW(torch.optim.Optimizer):
    """Standalone GaussW: momentum + per-tensor normalisation + Gaussian z-score step sizes (one state buffer)."""

    def __init__(self, params, lr=1e-3, beta=0.9, eps=1e-8, weight_decay=0.01,
                 tau=2.0, floor=0.0, mode="outward", normalize=False, per_row=False, norm="tensor", clip=None,
                 stat_beta=0.0, clip_mode="hard", prenorm=False, factored=False, beta2=0.999, tau_warmup=0,
                 dispersion="std"):
        """norm="tensor": unit RMS step per tensor. norm="row": unit RMS per row (output neuron / embedding row),
        so sparse gradients (embedding tables, where few rows are active) do not get inflated steps.
        clip=c: cap every coordinate of the normalised direction at |d| <= c, i.e. no weight moves more than c*lr
        per step. Normalisation alone lets a coordinate that dominates its row/tensor take a step of up to
        sqrt(n)*lr; Adam bounds each step by about lr, which matters for spiky fine-tuning gradients.
        Options added after the paper (2026-12-02, bench12); every default reproduces the paper's optimizer exactly:
        clip_mode="tanh": smooth cap d <- clip * tanh(d / clip) instead of clamp (needs clip).
        prenorm=True:     normalise the gradient to unit RMS (per row if norm="row") BEFORE momentum, so one spiky
                          batch cannot dominate m.
        factored=True:    divide the momentum by sqrt of an Adafactor-style factored second moment (row and column
                          means of g^2, decay beta2), then normalise as usual: per-coordinate scaling at O(p+q) memory.
        tau_warmup=W:     1/tau ramps linearly from 0 (no Gaussian) to 1/tau over the first W steps.
        dispersion="mad": z = (w - median) / (1.4826 MAD) instead of (w - mean) / std (per row if per_row)."""
        if lr <= 0 or tau <= 0 or not 0 <= floor <= 1 or not 0 <= beta < 1 or norm not in ("tensor", "row"):
            raise ValueError("need lr > 0, tau > 0, 0 <= floor <= 1, 0 <= beta < 1, norm in {tensor, row}")
        if not 0 <= stat_beta < 1:
            raise ValueError("stat_beta must be in [0, 1)")
        if clip is not None and clip <= 0:
            raise ValueError("clip must be positive or None")
        if clip_mode not in ("hard", "tanh") or (clip_mode == "tanh" and clip is None):
            raise ValueError("clip_mode must be 'hard' or 'tanh' (tanh needs clip)")
        if not 0 <= beta2 < 1 or tau_warmup < 0 or dispersion not in ("std", "mad"):
            raise ValueError("need 0 <= beta2 < 1, tau_warmup >= 0, dispersion in {std, mad}")
        if dispersion == "mad" and stat_beta:
            raise ValueError("dispersion='mad' needs fresh statistics (stat_beta=0)")
        super().__init__(params, dict(lr=lr, beta=beta, eps=eps, weight_decay=weight_decay, tau=tau, floor=floor,
                                      mode=mode, normalize=normalize, per_row=per_row, norm=norm, clip=clip,
                                      stat_beta=stat_beta, clip_mode=clip_mode, prenorm=prenorm, factored=factored,
                                      beta2=beta2, tau_warmup=tau_warmup, dispersion=dispersion))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            row = g["norm"] == "row"
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"], st["m"] = 0, torch.zeros_like(p)
                st["step"] += 1
                grad = _unit_rms_(p.grad.clone(), row, g["eps"]) if g["prenorm"] else p.grad
                st["m"].lerp_(grad, 1 - g["beta"])
                d = st["m"].div(1 - g["beta"] ** st["step"])
                if g["factored"]:                                # per-coordinate scaling, factored 2nd moment
                    d.div_(_factored_v(st, grad, g["beta2"]).sqrt_().add_(g["eps"]))
                _unit_rms_(d, row, g["eps"])                         # unit RMS per row or per tensor
                if g["clip"] is not None:                            # per-weight trust bound: |step| <= clip * lr
                    if g["clip_mode"] == "tanh":
                        d.div_(g["clip"]).tanh_().mul_(g["clip"])
                    else:
                        d.clamp_(-g["clip"], g["clip"])
                d.neg_()
                tau, W = g["tau"], g["tau_warmup"]
                if W and st["step"] < W:
                    tau = tau * W / st["step"]                       # 1/tau ramps from ~0 to 1/tau
                d.mul_(gaussian_scale(p, d, tau, g["floor"], g["mode"], g["normalize"], g["per_row"],
                                      *running_stats(p, st, g), dispersion=g["dispersion"]))
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(d, alpha=g["lr"])
        return loss
