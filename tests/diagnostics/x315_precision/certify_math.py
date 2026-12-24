"""Count laws, simultaneous component limits and conditional success envelopes."""

from functools import lru_cache

import numpy as np
from scipy.stats import binom

from ..x315_safety import forecast_math as fm
from ..x315_safety.forecast_search import EPS

MINIMUM = 50000
ALPHA = 0.0025


def check(condition, label):
    if not condition:
        raise ArithmeticError(label)


def counts(n, k, denominator, predictive):
    if not 0 <= k <= denominator or denominator <= 0:
        raise ValueError("count input")
    if predictive:
        p = fm.mass(n, k + 0.5, denominator - k + 0.5)
    elif k in (0, denominator):
        p = np.zeros(n + 1)
        p[n if k else 0] = 1
    else:
        j = np.arange(n)
        logp = np.r_[0.0, np.cumsum(np.log((n - j) * k / ((j + 1) * (denominator - k))))]
        p = np.exp(logp - logp.max())
        p /= p.sum()
    check(p.min() >= 0 and abs(p.sum() - 1) < 1e-12, "count normalization")
    return p


def boundary(m, a, lower):
    """Smallest passing x for a lower limit, largest for an upper."""
    if lower:
        x = binom.ppf(1 - ALPHA, m, a).astype(int) + 1
        x -= binom.sf(x - 2, m, a) <= ALPHA
        ok = (binom.sf(x - 1, m, a) <= ALPHA) & (binom.sf(x - 2, m, a) > ALPHA)
    else:
        x = binom.ppf(ALPHA, m, a).astype(int)
        x -= binom.cdf(x, m, a) > ALPHA
        ok = (binom.cdf(x, m, a) <= ALPHA) & (binom.cdf(x + 1, m, a) > ALPHA)
    check(np.all(ok), "component limit inversion")
    return x


@lru_cache(maxsize=4)
def components(first, last):
    """Individual misses indexed by own m. Coverage contributes twice."""
    cover, loss, gain = np.empty((3, last - first + 1))
    for start in range(first, last + 1, 2048):
        m = np.arange(start, min(last + 1, start + 2048))
        s = slice(start - first, start - first + len(m))
        cover[s] = binom.cdf(boundary(m, 0.943, True) - 1, m, 0.95)
        loss[s] = binom.sf(boundary(m, 0.0036, False), m, 0.002)
        gain[s] = binom.cdf(boundary(m, 0.0008, True) - 1, m, 0.002)
    return {"20": cover, "guarded": cover, "loss": loss, "gain": gain}


def failure(p, b, changed, first=MINIMUM):
    w = p[b:]
    terms = {
        name: a[b - first :]
        for name, a in components(first, len(p) - 1).items()
        if changed or name in ("20", "guarded")
    }
    short = p[:b].sum()
    miss = short + w @ np.minimum(1, sum(terms.values()))
    check(0 <= miss <= 1 + EPS, "failure mass")
    parts = {"count": short, **{name: w @ a for name, a in terms.items()}}
    return {
        "b": b,
        "uncapped_terms": parts,
        "largest": max(parts, key=parts.get),
        "failure": min(1, miss),
        "success": max(0, 1 - miss),
    }


def gate(r):
    return max(3600, (r + 4) // 5)


def conditional(r, coverage, pair, design):
    """Return H, before the suffix minimum. Retain negative design terms."""
    j = np.arange(r + 1)
    h = 1 - 2 * binom.sf(fm.cutoffs(r), j, 1 - coverage)
    if pair is not None:
        h -= 1 - fm.loss_pass(r, *pair)
    h[: gate(r) if pair is not None else 1] = 0
    return h if design else np.maximum(h, 0)


def suffix(values):
    return np.minimum.accumulate(values[::-1])[::-1]


@lru_cache(maxsize=16)
def envelope(r, changed, design):
    pair = (0.002, 0.002) if design else (0.0036, 0.0008)
    return suffix(conditional(r, 0.95 if design else 0.943, pair if changed else None, design))


@lru_cache(maxsize=2048)
def success(R, m, r, changed, design):
    v = counts(r, m, R, True) @ envelope(r, changed, design)
    check(np.isfinite(v), "conditional envelope")
    return float(v.clip(0, 1))


def crossing(start, end, evaluate, passes):
    """Monotone search with explicit neighboring witnesses, including no solution."""
    lo, hi = start - 1, end + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if passes(evaluate(mid)):
            hi = mid
        else:
            lo = mid
    left = evaluate(lo) if lo >= start else None
    right = evaluate(hi) if hi <= end else None
    check(left is None or not passes(left), "left witness")
    check(right is None or passes(right), "right witness")
    return {"first": hi if right is not None else None, "previous": left, "at": right}
