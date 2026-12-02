import math
import torch
from gaussw import GaussW, GaussAdamW, gaussian_scale


def _train(opt_fn, steps=30):
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    opt, x, y = opt_fn(m.parameters()), torch.randn(64, 8), torch.randn(64, 1)
    for _ in range(steps):
        opt.zero_grad(); torch.nn.functional.mse_loss(m(x), y).backward(); opt.step()
    return [p.detach().clone() for p in m.parameters()]


def test_gaussadamw_tau_inf_is_adamw():
    a = _train(lambda p: torch.optim.AdamW(p, lr=1e-2, weight_decay=0.01))
    b = _train(lambda p: GaussAdamW(p, lr=1e-2, weight_decay=0.01, tau=math.inf))
    assert all(torch.allclose(u, v, atol=1e-6) for u, v in zip(a, b))


def test_scale_values():
    w = torch.tensor([-1.0, 0.0, 1.0, 10.0])
    s = gaussian_scale(w, torch.ones_like(w), tau=1.0, mode="both")
    z = (w - w.mean()) / w.std()
    assert torch.allclose(s, torch.exp(-0.5 * z ** 2))
    assert s[3] < 0.5 < s[1]                               # the outlier moves least


def test_outward_only_damps_moves_away_from_mean():
    w = torch.tensor([0.0, 0.1, -0.1, 0.05, 5.0])          # last weight is an outlier above the mean
    out = gaussian_scale(w, torch.tensor([0, 0, 0, 0, 1.0]), tau=1.0, mode="outward")
    back = gaussian_scale(w, torch.tensor([0, 0, 0, 0, -1.0]), tau=1.0, mode="outward")
    assert out[-1] < 0.5 and back[-1] == 1.0


def test_constant_tensor_and_scalars():
    assert torch.equal(gaussian_scale(torch.zeros(5), torch.ones(5), 1.0, mode="both"), torch.ones(5))
    assert torch.equal(gaussian_scale(torch.tensor([3.0]), torch.ones(1), 1.0), torch.ones(1))


def test_normalize_keeps_mean_one():
    w = torch.randn(4, 50)
    s = gaussian_scale(w, torch.randn(4, 50), 1.0, mode="both", normalize=True, per_row=True)
    assert torch.allclose(s.mean(1), torch.ones(4), atol=1e-5)


def test_gaussadamw_converges():
    p = torch.nn.Parameter(torch.randn(100) * 3)
    opt = GaussAdamW([p], lr=0.02, weight_decay=0.0, tau=1.0, mode="outward")
    for _ in range(1500):
        opt.zero_grad(); (p ** 2).sum().backward(); opt.step()
    assert p.abs().max() < 0.1


class _NormMomentum(torch.optim.Optimizer):
    """Reference for GaussW at tau=inf: bias-corrected momentum, unit RMS per tensor, decoupled decay."""
    def __init__(self, params, lr, beta=0.9, wd=0.01):
        super().__init__(params, dict(lr=lr, beta=beta, wd=wd))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                st = self.state[p]; st.setdefault("m", torch.zeros_like(p)); st["t"] = st.get("t", 0) + 1
                st["m"] = g["beta"] * st["m"] + (1 - g["beta"]) * p.grad
                d = st["m"] / (1 - g["beta"] ** st["t"]); d = d / (d.pow(2).mean().sqrt() + 1e-8)
                p.mul_(1 - g["lr"] * g["wd"]).sub_(g["lr"] * d)


def test_gaussw_tau_inf_is_normalised_momentum():
    a = _train(lambda p: _NormMomentum(p, lr=1e-2))
    b = _train(lambda p: GaussW(p, lr=1e-2, weight_decay=0.01, tau=math.inf))
    assert all(torch.allclose(u, v, atol=1e-6) for u, v in zip(a, b))


def test_gaussw_keeps_one_state_buffer():
    p = torch.nn.Parameter(torch.randn(10)); opt = GaussW([p], lr=1e-2)
    (p ** 2).sum().backward(); opt.step()
    assert [k for k, v in opt.state[p].items() if torch.is_tensor(v)] == ["m"]


def test_gaussw_converges():
    p = torch.nn.Parameter(torch.randn(100) * 3)
    opt = GaussW([p], lr=0.05, weight_decay=0.0, tau=1.0, mode="outward")
    for i in range(1500):
        for gr in opt.param_groups: gr["lr"] = 0.05 * (1 - i / 1500)
        opt.zero_grad(); (p ** 2).sum().backward(); opt.step()
    assert p.abs().max() < 0.1


def test_row_norm_ignores_inactive_rows():
    """Embedding-like tensor: one active row. Per-tensor norm inflates its step; per-row norm keeps it at lr."""
    for norm, expect in (("row", 1.0), ("tensor", 10 ** 0.5)):
        p = torch.nn.Parameter(torch.zeros(10, 4)); opt = GaussW([p], lr=1.0, weight_decay=0.0, tau=math.inf, norm=norm)
        p.grad = torch.zeros(10, 4); p.grad[3] = 1e-3; opt.step()
        assert abs(p[3].abs().mean().item() - expect) < 1e-3 and p[torch.arange(10) != 3].abs().max() == 0


def test_clip_bounds_every_step():
    """One coordinate dominates the gradient: without clip it moves ~sqrt(n)*lr, with clip=1 at most lr."""
    for clip, bound in ((None, 10.0), (1.0, 1.0)):
        p = torch.nn.Parameter(torch.zeros(1, 100)); opt = GaussW([p], lr=1.0, weight_decay=0.0, tau=math.inf, norm="row", clip=clip)
        p.grad = torch.zeros(1, 100); p.grad[0, 0] = 5.0; opt.step()
        assert abs(p.abs().max().item() - bound) < 1e-3


def test_stat_beta_zero_is_fresh_statistics():
    torch.manual_seed(0)
    w0 = torch.randn(8, 5)
    outs = []
    for sb in (0.0, None):
        p = torch.nn.Parameter(w0.clone())
        opt = GaussW([p], lr=1e-2, tau=1.0) if sb is None else GaussW([p], lr=1e-2, tau=1.0, stat_beta=sb)
        for i in range(5):
            torch.manual_seed(i); p.grad = torch.randn_like(p); opt.step()
        outs.append(p.detach().clone())
    assert torch.equal(outs[0], outs[1])


def test_running_stats_follow_history():
    from gaussw.optimizer import running_stats
    g = dict(stat_beta=0.9, tau=1.0, per_row=False)
    st = {}
    p = torch.randn(1000)
    mu, sd = running_stats(p, st, g)
    assert torch.allclose(mu, p.mean().view(1, 1)) and torch.allclose(sd, p.std().view(1, 1))  # bias-corrected
    q = p + 5.0                                       # the tensor jumps: the running mean lags behind
    mu2, _ = running_stats(q, st, g)
    assert p.mean() < mu2.item() < q.mean()
    p2 = torch.nn.Parameter(torch.randn(6, 4))
    opt = GaussW([p2], lr=1e-2, stat_beta=0.9, per_row=True)
    p2.grad = torch.randn_like(p2); opt.step()
    assert opt.state[p2]["mu"].shape == (6, 1)


def test_inplace_gaussw_matches_reference():
    """In-place step and gaussian_scale match the unfused reference formula across variants."""
    for norm, per_row, clip, floor, normalize in (
        ("tensor", False, None, 0.0, False),
        ("row", False, 1.5, 0.2, False),
        ("row", True, 2.0, 0.1, True),
    ):
        torch.manual_seed(42)
        w = torch.randn(6, 8)
        g = torch.randn(6, 8)
        p_opt = torch.nn.Parameter(w.clone()); p_opt.grad = g.clone()
        opt = GaussW([p_opt], lr=0.03, beta=0.9, weight_decay=0.1, tau=1.5,
                     floor=floor, mode="outward", normalize=normalize, per_row=per_row, norm=norm, clip=clip)
        opt.step()

        # Unfused reference step
        m = 0.1 * g
        d = m / 0.1
        if norm == "row":
            d = d / (d.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-8)
        else:
            d = d / (d.pow(2).mean().sqrt() + 1e-8)
        if clip is not None:
            d = d.clamp(-clip, clip)
        x = w if per_row else w.reshape(1, -1)
        mu, sd = x.mean(1, keepdim=True), x.std(1, keepdim=True)
        z = (x - mu) / sd.clamp_min(1e-12)
        s = floor + (1 - floor) * torch.exp(-0.5 * (z / 1.5) ** 2)
        s = torch.where((-d).reshape_as(x) * (x - mu) > 0, s, torch.ones_like(s))
        if normalize:
            s = s / s.mean(1, keepdim=True)
        w_ref = w * (1 - 0.03 * 0.1) - 0.03 * s.reshape_as(w) * d
        assert torch.allclose(p_opt.detach(), w_ref, atol=1e-6)
        assert [k for k, v in opt.state[p_opt].items() if torch.is_tensor(v)] == ["m"]


# ---- options added 2026-12-02 (bench12); defaults are checked by test_inplace_gaussw_matches_reference above

def _one_step(w, grad, **kw):
    p = torch.nn.Parameter(w.clone()); opt = GaussW([p], lr=1.0, weight_decay=0.0, **kw)
    p.grad = grad.clone(); opt.step()
    return (w - p.detach()), opt.state[p]                 # the step taken (lr = 1)


def test_tanh_clip_is_smooth_and_bounded():
    g = torch.zeros(1, 100); g[0, 0] = 5.0; g[0, 1:] = 1e-3
    hard, _ = _one_step(torch.zeros(1, 100), g, tau=math.inf, norm="row", clip=1.0)
    soft, _ = _one_step(torch.zeros(1, 100), g, tau=math.inf, norm="row", clip=1.0, clip_mode="tanh")
    raw, _ = _one_step(torch.zeros(1, 100), g, tau=math.inf, norm="row")
    assert torch.allclose(soft, torch.tanh(raw)) and torch.allclose(hard, raw.clamp(-1, 1))   # c * tanh(d / c), c = 1
    assert soft.abs().max() <= 1.0 and soft[0, 0] > 0.99            # the spike saturates at c
    assert torch.allclose(soft[0, 1:], hard[0, 1:], rtol=1e-4)      # small coordinates are not changed


def test_prenorm_normalises_before_momentum():
    torch.manual_seed(0); g1, g2 = torch.randn(4, 6), 1000 * torch.randn(4, 6)
    p = torch.nn.Parameter(torch.zeros(4, 6)); opt = GaussW([p], lr=1e-3, tau=math.inf, norm="row", prenorm=True)
    for g in (g1, g2):
        p.grad = g.clone(); opt.step()
    u = lambda g: g / (g.pow(2).mean(1, keepdim=True).sqrt() + 1e-8)
    assert torch.allclose(opt.state[p]["m"], 0.09 * u(g1) + 0.1 * u(g2), atol=1e-6)   # the spike does not dominate m


def test_factored_second_moment():
    a, b = torch.tensor([1.0, 3.0, 0.5]), torch.tensor([2.0, -1.0, 0.1, 4.0])
    g = torch.outer(a, b)                                  # rank-1 g^2: the factored v is exact, so d = sign(g)
    step, st = _one_step(torch.zeros(3, 4), g, tau=math.inf, factored=True)
    assert torch.allclose(step, g.sign(), atol=1e-5)
    assert st["v_row"].shape == (3, 1) and st["v_col"].shape == (1, 4) and "v" not in st   # O(p+q) state
    _, st1 = _one_step(torch.zeros(5), torch.randn(5), tau=math.inf, factored=True)
    assert st1["v"].shape == (5,)                          # 1-D tensors keep a full v


def test_tau_warmup():
    torch.manual_seed(0); w, g = torch.randn(8, 8), torch.randn(8, 8)
    warm, _ = _one_step(w, g, tau=1.0, tau_warmup=10)
    wide, _ = _one_step(w, g, tau=10.0)                    # step 1 of 10: tau_eff = 10 * tau
    assert torch.equal(warm, wide)
    p, q = torch.nn.Parameter(w.clone()), torch.nn.Parameter(w.clone())
    o1, o2 = GaussW([p], lr=1e-2, tau=1.0, tau_warmup=2), GaussW([q], lr=1e-2, tau=2.0)
    for tau in (2.0, 1.0):                                 # W = 2: tau_eff = 2 at step 1, then tau itself
        o2.param_groups[0]["tau"] = tau
        p.grad = g.clone(); q.grad = g.clone(); o1.step(); o2.step()
        assert torch.equal(p, q)


def test_mad_dispersion():
    torch.manual_seed(0); w = torch.randn(1000); w[:5] = 200.0         # a few huge outliers inflate the std
    step = torch.sign(w - w.median())                      # every step points outward
    s_std = gaussian_scale(w, step, 1.0, mode="both")
    s_mad = gaussian_scale(w, step, 1.0, mode="both", dispersion="mad")
    bulk = slice(5, None)
    assert s_std[bulk].min() > 0.95 and s_mad[bulk].min() < 0.1      # std: bulk undamped; MAD keeps damping sensitive
    c = torch.zeros(10); c[0] = 1.0                        # MAD = 0 (mostly constant): falls back to the std
    assert gaussian_scale(c, torch.ones(10), 1.0, mode="both", dispersion="mad")[0] > 0
    r = gaussian_scale(torch.randn(4, 7), torch.ones(4, 7), 1.0, per_row=True, dispersion="mad")
    assert r.shape == (4, 7)
