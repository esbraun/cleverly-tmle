"""X315 rev 2 clause calculations. Probabilities are lower bounds on pass."""

from functools import lru_cache
from math import log, sqrt

import numpy as np
from scipy.special import betainc, ndtr
from scipy.stats import binom

from . import forecast_math as fm

Z = 2.57583


@lru_cache(maxsize=1)
def _weights():
    """Lower integration weights for z = Phi^-1(Beta(10,1991)).

    Interpolate Phi(a+bz), 0 <= b <= 1, on [-5,-1]. The maximum linear
    interpolation error is .25*step^2/8 by the second derivative bound.
    Weight the right node by the conditional mean fractional position,
    times bin mass. This is the integral of the within-bin survival curve
    divided by step. Right rectangles underestimate it by <= mass/4096.
    """
    nodes = np.linspace(-5.0, -1.0, 801)
    step = nodes[1] - nodes[0]
    cdf = betainc(10, 1991, ndtr(nodes))
    w = np.zeros_like(nodes)
    for i in range(len(w) - 1):
        z = nodes[i] + step * np.arange(1, 4097) / 4096
        right = cdf[i + 1] - betainc(10, 1991, ndtr(z)).mean()
        right = np.clip(right, 0, cdf[i + 1] - cdf[i])
        w[i + 1] += right
        w[i] += cdf[i + 1] - cdf[i] - right
    error = 0.25 * step**2 / 8
    gap = 2 * error + 0.4 * step / 4096 + cdf[0] + 1 - cdf[-1]
    return nodes, w, error, gap


def ratio(n, N, margin, c, uncertainty, tail=Z, finite=False):
    """S predictive, with pilot SD set to zero for the fixed-center model."""
    f = c / np.sqrt(N)
    scale = np.sqrt(f * f + uncertainty * c * c / n)
    a, b = margin / scale, f / scale
    if not finite:
        return ndtr(a - tail * b)
    z, w, error, gap = _weights()
    out = np.empty_like(a)
    for i in range(0, len(a), 256):
        sl = slice(i, i + 256)
        out[sl] = ndtr(a[sl, None] + b[sl, None] * z) @ w
    return (out - error).clip(0, 1), (out - error + gap).clip(0, 1)


def integrate(r, k, minimum, curves):
    """Charge failure of the count once. Return unconditional probabilities."""
    w = fm.mass(r, k + 0.5, 400 - k + 0.5)[minimum:]
    return {
        "count": float(w.sum().clip(0, 1)),
        **{name: float((w @ curve[minimum : r + 1]).clip(0, 1)) for name, curve in curves.items()},
    }


def union(*passes):
    return max(0.0, 1 - sum(1 - p for p in passes))


def control(pairs, prefix):
    data = np.asarray(pairs, float)
    if (
        data.ndim != 2
        or data.shape[1] != 2
        or not 2 <= len(data) <= 400
        or not np.isfinite(data).all()
        or data.min() <= 0
    ):
        raise ValueError("invalid control widths")
    a, b = data.T
    n = len(a)
    t = a.mean() / b.mean()
    d = ((a - t * b) / b.mean()).std(ddof=1)
    if d <= 1e-12 or not np.isfinite(d):
        raise ValueError("degenerate control influence")
    N = np.arange(prefix + 1).clip(1)
    ans = integrate(
        prefix,
        n,
        1,
        {
            "predictive": ndtr((0.95 - t) / (d * np.sqrt(1 / n + 1 / N))),
            "plugin": ndtr((0.95 - t) * np.sqrt(N) / d),
        },
    )
    return dict(ans, n=n, prefix=prefix, t=float(t), d=float(d))


def _check_counts(*values):
    if not all(isinstance(v, int) and 0 <= v <= 400 for v in values):
        raise ValueError("invalid pilot counts")


def calibration(data, sizes, j, prefix):
    n, k = data["support"], data["covers"]
    _check_counts(n, k)
    boot = np.asarray(data["bootstrap"], float)
    r = data["ratio"]
    if (
        not 0 <= k <= n
        or n < 2
        or boot.shape != (2000,)
        or not np.isfinite(boot).all()
        or boot.min() <= 0
        or not np.isfinite(r)
        or r <= 0
    ):
        raise ValueError("invalid supported reading")
    c = boot.std(ddof=1) * sqrt(n)
    log_c = np.log(boot).std(ddof=1) * sqrt(n)
    if min(c, log_c) <= 1e-12:
        raise ValueError("degenerate bootstrap")
    N = np.arange(len(j)).clip(1)
    cover = {
        "observed": fm.cover(j, n - k + 0.5, k + 0.5, True),
        "centered": fm.cover(j, 0.05 * n + 0.5, 0.95 * n + 0.5, True),
        "fallback": fm.cover(j, 0.05, 0.95, False),
        "plugin": fm.cover(j, n - k, k, False),
    }
    empirical_tail = (r - np.quantile(boot, 0.005)) * sqrt(n) / c
    scenarios = {}
    for mode, curve in cover.items():
        center = r if mode in ("observed", "plugin") else 1.0
        predictive = mode in ("observed", "centered")
        margin = center - 0.92
        args = n, N, margin, c, predictive
        lower, upper = ratio(*args, finite=True)
        scenarios[mode] = {
            "cover": curve,
            "ratio": ratio(*args),
            "finite": lower,
            "finite_upper": upper,
            "benchmark": ratio(n, N, margin, 0.90, predictive),
            "inflated": ratio(n, N, margin, c * 1.1, predictive),
            "log": ratio(n, N, log(center / 0.92), log_c, predictive),
            "tail": ratio(*args, tail=empirical_tail),
        }
    rows = {}
    for size in sizes:
        modes = {}
        for mode, curves in scenarios.items():
            probs = integrate(size, n, size - size // 20, curves)
            # count miss + two conditional misses. Both marginals include count.
            modes[mode] = {
                **probs,
                "joint": {
                    key: max(0.0, value + probs["cover"] - probs["count"])
                    for key, value in probs.items()
                    if key not in ("count", "cover")
                },
            }
        rows[size] = modes
    meta = {
        "n": n,
        "covers": k,
        "center": r,
        "c": float(c),
        "log_c": float(log_c),
        "empirical_tail": float(empirical_tail),
        "low_cover_p": float(binom.cdf(k, n, 0.95)),
    }
    if prefix:
        meta["control"] = control(data["pairs"], prefix)
    return meta, rows


def alternatives(j):
    """Both marginal coverage curves and the signed stop for each joint law."""
    result = {}
    for total in (0.002, 0.004, 0.008, 0.016):
        for loss in (0, 0.002, 0.005):
            if loss > total:
                continue
            left, right = (total + loss) / 2, (total - loss) / 2
            signed = fm.loss_pass(len(j) - 1, left, right)
            for center in (0.95, 0.94):
                name = f"{center}/{total}/{loss}"
                result[name] = {
                    "20": fm.cover(j, 1 - center - loss / 2, center + loss / 2, False),
                    "guarded": fm.cover(j, 1 - center + loss / 2, center - loss / 2, False),
                    "loss": signed,
                }
    return result


def comparison(cells, sizes, j, changed, alternatives):
    both, left, right, neither = cells
    n = sum(cells)
    _check_counts(*cells, n)
    if not n:
        raise ValueError("empty paired set")
    d = left + right
    meta = {
        "cells": cells,
        "low_cover_p": [float(binom.cdf(both + x, n, 0.95)) for x in (left, right)],
    }
    if changed:
        meta.update(
            total_p=float(binom.sf(d - 1, n, 0.004)),
            direction_p=float(binom.sf(left - 1, d, 0.5)),
            excess_discordance=d > 0.004 * n,
            adverse_imbalance=left > right,
        )
    curves = {
        "observed": fm.paired(j, np.asarray(cells) + 0.5, True, changed),
        "plugin": fm.paired(j, cells, False, changed),
        "plugin_20": fm.cover(j, right + neither, both + left, False),
        "plugin_guarded": fm.cover(j, left + neither, both + right, False),
    }
    if changed:
        curves["plugin_loss"] = fm.loss_pass(len(j) - 1, left / n, right / n)
    rows = {}
    for r in sizes:
        minimum = max(3600, (r + 4) // 5) if changed else 1
        row = integrate(r, n, minimum, curves)
        row["minimum"] = minimum
        row["sensitivity"] = {}
        for name, design in alternatives.items():
            if not changed:
                if not name.endswith("/0.004/0"):
                    continue
                design = {key: v for key, v in design.items() if key != "loss"}
            probs = integrate(r, n, minimum, design)
            probs["joint"] = max(
                0.0, sum(probs[key] for key in design) - (len(design) - 1) * probs["count"]
            )
            row["sensitivity"][name] = probs
        rows[r] = row
    return meta, rows
