"""Draws the explanatory figures in docs/figures/ as SVG (standard library only):  python3 docs/make_figures.py
These illustrate the formulas; they are not experimental results."""
import math, os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
BLUE, ORANGE, GRAY, RED, GREEN = "#0072B2", "#E69F00", "#9ca3af", "#D55E00", "#009E73"
FONT = 'font-family="Helvetica, Arial, sans-serif"'


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<rect width="{w}" height="{h}" fill="white"/>' + "".join(body) + "</svg>\n")


def text(x, y, s, size=13, color=INK, anchor="middle", weight="normal"):
    return f'<text x="{x:.1f}" y="{y:.1f}" {FONT} font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def line(x1, y1, x2, y2, color=INK, width=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{d}/>'


def path(pts, color, width=2.5, dash=None, fill="none"):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    p = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return f'<path d="{p}" stroke="{color}" stroke-width="{width}" fill="{fill}"{d} stroke-linejoin="round"/>'


def arrow(x1, y, x2, color, label, ly):
    head = 7 if x2 > x1 else -7
    return (line(x1, y, x2, y, color, 3) +
            f'<path d="M{x2:.1f},{y:.1f} L{x2 - head:.1f},{y - 5:.1f} L{x2 - head:.1f},{y + 5:.1f} Z" fill="{color}"/>' +
            text((x1 + x2) / 2, ly, label, 12, color))


def s(z, tau): return 1.0 if math.isinf(tau) else math.exp(-z * z / (2 * tau * tau))


def fig_scale():
    """s(z) for tau = 1, 2, inf."""
    W, H, L, R, T, B = 640, 360, 60, 170, 30, 50
    X = lambda z: L + (z + 5) / 10 * (W - L - R); Y = lambda v: T + (1.05 - v) / 1.1 * (H - T - B)
    body = [text(W / 2 - 50, 20, "Step multiplier s(z) = exp(−z² / 2τ²)", 15, weight="bold")]
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        body += [line(L, Y(v), W - R, Y(v), GRID), text(L - 8, Y(v) + 4, f"{v:g}", 11, MUTED, "end")]
    for z in range(-5, 6):
        body += [line(X(z), T, X(z), H - B, GRID), text(X(z), H - B + 16, f"{z}", 11, MUTED)]
    body += [line(L, H - B, W - R, H - B, INK), line(L, T, L, H - B, INK),
             text((L + W - R) / 2, H - 12, "z = (w − μ) / σ   (how many standard deviations the weight is from its tensor's mean)", 12, MUTED),
             f'<text {FONT} font-size="12" fill="{MUTED}" transform="translate(18,{(T + H - B) / 2}) rotate(-90)" text-anchor="middle">step multiplier s</text>']
    zs = [i / 20 for i in range(-100, 101)]
    for tau, col, dash, lab in ((math.inf, GRAY, "6 4", "τ = ∞ (no Gaussian)"), (2, ORANGE, None, "τ = 2 (default)"), (1, BLUE, None, "τ = 1 (stronger)")):
        body.append(path([(X(z), Y(s(z, tau))) for z in zs], col, dash=dash))
    for i, (col, dash, lab) in enumerate(((BLUE, None, "τ = 1"), (ORANGE, None, "τ = 2 (default)"), (GRAY, "6 4", "τ = ∞: plain step"))):
        y = T + 20 + 24 * i
        body += [line(W - R + 15, y, W - R + 45, y, col, 2.5, dash), text(W - R + 52, y + 4, lab, 12, INK, "start")]
    body += [text(X(1.2), Y(0.93), "typical weights (z ≈ 0): full step", 11, MUTED, "start"),
             text(X(4), Y(0.35), "outliers:", 11, MUTED), text(X(4), Y(0.35) + 14, "tiny step", 11, MUTED)]
    return svg(W, H, body)


def fig_outward():
    """A tensor's weight distribution; an outlier's step is damped only when it moves away from the mean."""
    W, H, L, R, T, B = 680, 360, 30, 30, 40, 70
    X = lambda z: L + (z + 4.2) / 8.4 * (W - L - R); base = H - B
    Y = lambda d: base - d / 0.4 * (base - T - 40)
    body = [text(W / 2, 22, "Outward-only damping: outliers cannot grow, but can always shrink back", 15, weight="bold")]
    zs = [i / 25 for i in range(-105, 106)]
    dens = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    body.append(path([(X(zs[0]), base)] + [(X(z), Y(dens(z))) for z in zs] + [(X(zs[-1]), base)], BLUE, 2, fill="#DCEBF5"))
    body += [line(L, base, W - R, base, INK), line(X(0), T + 30, X(0), base, MUTED, 1, "4 3"), text(X(0), base + 18, "μ", 13),
             text(X(0), base + 34, "tensor mean", 11, MUTED)]
    for z in (-3, -2, -1, 1, 2, 3):
        body.append(text(X(z), base + 18, f"{z:+d}σ", 11, MUTED))
    # typical weight at z = 0.6: both directions full
    zt = 0.6; yt = Y(dens(zt)) - 8
    body += [f'<circle cx="{X(zt):.1f}" cy="{yt:.1f}" r="6" fill="{INK}"/>', text(X(zt) + 4, yt - 54, "typical weight (z = 0.6)", 12, INK),
             arrow(X(zt) + 8, yt - 30, X(zt) + 8 + 70, GREEN, "full step", yt - 36),
             arrow(X(zt) - 8, yt - 30, X(zt) - 8 - 70, GREEN, "full step", yt - 36)]
    # outlier at z = 3
    zo = 3.0; yo = base - 40
    so = s(zo, 1.0)
    body += [f'<circle cx="{X(zo):.1f}" cy="{yo:.1f}" r="6" fill="{RED}"/>', text(X(zo), yo + 26, "outlier (z = 3)", 12, RED),
             arrow(X(zo) + 8, yo - 30, X(zo) + 8 + 70 * so + 6, RED, "", yo - 40),
             text(X(zo) + 40, yo - 62, f"away from μ: step × {so:.3f}", 12, RED, "end"),
             arrow(X(zo) - 8, yo - 30, X(zo) - 8 - 70, GREEN, "toward μ: full step", yo - 40)]
    body.append(text(W / 2, H - 14, f"(τ = 1. A plain Gaussian would also freeze the outlier's way back; outward mode never does.)", 12, MUTED))
    return svg(W, H, body)


def fig_memory():
    """Optimizer state per parameter and for a 7B-parameter model (fp32 state)."""
    rows = [("SGD + momentum", 1, GRAY), ("GaussW (ours)", 1, BLUE), ("Adam / AdamW", 2, ORANGE)]
    W, H, L, T, bh = 640, 230, 170, 50, 34
    unit = (W - L - 290) / 2
    body = [text(W / 2, 24, "Optimizer memory (extra fp32 numbers kept per parameter)", 15, weight="bold")]
    for i, (name, n, col) in enumerate(rows):
        y = T + i * (bh + 18)
        body += [text(L - 12, y + bh / 2 + 5, name, 13, INK, "end", "bold" if "ours" in name else "normal"),
                 f'<rect x="{L}" y="{y}" width="{unit * n:.1f}" height="{bh}" rx="3" fill="{col}"/>',
                 text(L + unit * n + 10, y + bh / 2 + 5, f"{n} buffer{'s' if n > 1 else ''} → {7 * 4 * n} GB for a 7B model", 12, INK, "start")]
    body.append(text(W / 2, H - 12, "GaussW gets per-weight step sizes from the weights themselves, so it needs no second moment.", 12, MUTED))
    return svg(W, H, body)


if __name__ == "__main__":
    assert abs(s(0, 1) - 1) < 1e-12 and abs(s(2, 2) - math.exp(-0.5)) < 1e-12 and s(9, math.inf) == 1.0
    os.makedirs(OUT, exist_ok=True)
    for name, f in (("gaussian_scale", fig_scale), ("outward_damping", fig_outward), ("memory", fig_memory)):
        open(os.path.join(OUT, name + ".svg"), "w").write(f()); print("wrote", name + ".svg")
