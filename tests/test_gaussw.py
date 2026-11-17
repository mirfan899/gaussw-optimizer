import math
import torch
from gaussw import GaussW, gaussian_scale


def _train(opt_fn, steps=30):
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    opt, x, y = opt_fn(m.parameters()), torch.randn(64, 8), torch.randn(64, 1)
    for _ in range(steps):
        opt.zero_grad(); torch.nn.functional.mse_loss(m(x), y).backward(); opt.step()
    return [p.detach().clone() for p in m.parameters()]


def test_tau_inf_is_adamw():
    a = _train(lambda p: torch.optim.AdamW(p, lr=1e-2, weight_decay=0.01))
    b = _train(lambda p: GaussW(p, lr=1e-2, weight_decay=0.01, tau=math.inf))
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


def test_converges():
    p = torch.nn.Parameter(torch.randn(100) * 3)
    opt = GaussW([p], lr=0.02, weight_decay=0.0, tau=1.0, mode="outward")
    for _ in range(1500):
        opt.zero_grad(); (p ** 2).sum().backward(); opt.step()
    assert p.abs().max() < 0.1
