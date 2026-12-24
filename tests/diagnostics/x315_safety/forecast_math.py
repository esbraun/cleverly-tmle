"""Deterministic X315 predictive kernels. All count arrays include zero."""

import numpy as np
from scipy.special import gammaln
from scipy.stats import binom


def cutoffs(limit):
    """Largest miss count passing the inclusive lower CP gate, or -1."""
    n = np.arange(limit + 1)
    j = binom.ppf(0.005, n, 0.08).astype(int)
    j -= binom.cdf(j, n, 0.08) > 0.005
    if np.any(binom.cdf(j, n, 0.08) > 0.005) or np.any(binom.cdf(j + 1, n, 0.08) <= 0.005):
        raise ArithmeticError("CP inversion")
    return j


def _coeff(n, a, mixed):
    """Log coefficients of (1-z)^(-a) or exp(a*z), including a=0."""
    k = np.arange(n + 1)
    if mixed:
        return gammaln(a + k) - gammaln(a) - gammaln(k + 1)
    if a == 0:
        return np.where(k == 0, 0.0, -np.inf)
    return k * np.log(a) - gammaln(k + 1)


def mass(n, a, b):
    """Normalized beta-binomial PMF by consecutive mass ratios."""
    i = np.arange(n)
    logp = np.r_[0.0, np.cumsum(np.log((n - i) * (a + i) / ((i + 1) * (n - i - 1 + b))))]
    p = np.exp(logp - logp.max())
    return p / p.sum()


def _average(j, a, b, mixed, values=None):
    """Sum over k<=j[n] for each n, in bounded blocks. Missing terms are zeros."""
    n = len(j) - 1
    u, v, w = (_coeff(n, t, mixed) for t in (a, b, a + b))
    out = np.zeros(n + 1)
    for start in range(0, n + 1, 128):
        sl = slice(start, start + 128)
        size = np.arange(n + 1)[sl, None]
        k = np.arange(j[sl].max() + 1)
        p = np.exp(u[k] + v[size - k] - w[size])
        p[k > j[sl, None]] = 0
        out[sl] = p.sum(axis=1) if values is None else p @ values[: len(k)]
    if not np.all(np.isfinite(out)) or out.min() < -1e-8 or out.max() > 1 + 1e-8:
        raise ArithmeticError("predictive mass")
    return out.clip(0, 1)


def cover(j, misses, covers, mixed):
    """Arguments are posterior shapes or observed counts for fixed center."""
    return (
        _average(j, misses, covers, mixed)
        if mixed
        else binom.cdf(j, np.arange(len(j)), misses / (covers + misses))
    )


def paired(j, cells, mixed, changed):
    """Exact paired pass by future size, for either multinomial law.

    Write x,y,z for 20-only, Guarded-only and neither. Given k=x+y+z
    the split is independent of future size, even after Dirichlet mixing.
    Pass iff max(x,y)+z<=j and (when changed) x-y<=h. Build its conditional
    probability by adding disjoint boundary layers as j and h increase.
    Then average over k (necessarily <=2j). Use blocks of constant j,h.
    """
    both, x, y, z = cells
    other = x + y + z
    if not other:
        return (j >= 0).astype(float)
    top = max(0, int(j.max()))
    X, Y, Z, K = (_coeff(2 * top, t, mixed) for t in (x, y, z, other))
    conditional = np.zeros(2 * top + 1)
    out = np.zeros(len(j))
    h = np.arange(len(j)) // 200 if changed else np.full(len(j), top)
    ends = np.r_[np.flatnonzero((np.diff(j) != 0) | (np.diff(h) != 0)) + 1, len(j)]
    start = 0
    bound, loss = -1, 0
    B, T = (_coeff(len(j), v, mixed) for v in (both, both + other))
    for end in ends:
        # New permissible differences x-y at the old coverage boundary.
        if h[start] > loss and changed:
            loss = h[start]
            if bound >= loss:
                # x=y+loss, 0<=z<=bound-x.
                for first in range(0, bound - loss + 1, 128):
                    r, s = np.triu_indices(
                        min(128, bound - loss + 1 - first), m=bound - loss + 1 - first
                    )
                    yy = first + r
                    zz = s - r
                    xx = yy + loss
                    k = xx + yy + zz
                    conditional += np.bincount(
                        k, np.exp(X[xx] + Y[yy] + Z[zz] - K[k]), minlength=len(K)
                    )
        loss = h[start]
        while bound < j[start]:
            bound += 1
            i = np.arange(bound + 1)
            # min(x,y)=i, max(x,y)+z=bound, hence k=bound+i.
            # x>=y: x from i through min(bound,i+loss); y>x: y from i+1.
            # Prefix differences of scaled weights avoid exp overflow.
            for large, small, offset in ((X, Y, 0), (Y, X, 1)):
                logw = large[i] + Z[bound - i]
                scale = logw.max()
                if not np.isfinite(scale):
                    continue
                prefix = np.r_[0.0, np.cumsum(np.exp(logw - scale))]
                upper = np.minimum(i + loss, bound) + 1 if not offset else bound + 1
                conditional[bound + i] += np.exp(small[i] + scale - K[bound + i]) * (
                    prefix[upper] - prefix[i + offset]
                )
        if bound >= 0:
            k = np.arange(2 * bound + 1)
            size = np.arange(start, end)[:, None]
            out[start:end] = np.exp(K[k] + B[size - k] - T[size]) @ conditional[k]
        start = end
    if not np.all(np.isfinite(out)) or out.max() > 1 + 1e-8 or np.any(conditional > 1 + 1e-8):
        raise ArithmeticError("paired union")
    return out.clip(0, 1)


def loss_pass(limit, left, right):
    """Fixed signed loss pass. Discard all walks that ever exit [-768,768].

    Discarded mass counts against success, even if a walk would return.
    This also bounds the truncation error for adverse observed proportions.
    """
    # Enlarge for non-reference plugin rates so the walk follows its drift.
    width = 768
    p = np.zeros(2 * width + 1)
    p[width] = 1.0
    origin = -width
    out = np.ones(limit + 1)
    for n in range(1, limit + 1):
        q = (1 - left - right) * p
        q[1:] += left * p[:-1]
        q[:-1] += right * p[1:]
        move = round(n * (left - right)) - width - origin
        if move:
            q = np.roll(q, -move)
            q[-1 if move > 0 else 0] = 0
            origin += move
        p = q
        out[n] = p[: max(0, n // 200 - origin + 1)].sum()
    if abs(p.sum() - 1) > 1e-7:
        raise ArithmeticError("signed walk truncation")
    return out.clip(0, 1)
