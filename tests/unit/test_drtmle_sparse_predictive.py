"""Independent deterministic witnesses for X314 predictive sizing, revision 2."""

import math

import numpy as np
import pytest
from scipy.stats import beta, betabinom, binom, norm, t

from tests.studies import drtmle_sparse_support_predictive as pred
from tests.studies.evidence.inference import clopper_pearson


def _cp(k, n):
    return clopper_pearson(k, n, confidence_level=0.99)


@pytest.mark.parametrize(
    "kind,n,low,high",
    [
        ("detection", 4400, 0.99, None),
        ("yield", 4400, 0.99, None),
        ("incremental", 4400, 0.5, None),
        ("coverage", 4400, 0.92, 0.98),
        ("primary", 1200, 0.90, None),
        ("negative", 1200, None, 0.92),
    ],
)
def test_both_sides_of_exact_integer_boundaries(kind, n, low, high):
    a, b = pred.cutoffs(n, kind)
    assert 0 <= a <= b <= n
    if low is None:
        assert a == 0
    else:
        assert _cp(a - 1, n).low < low <= _cp(a, n).low
    if high is None:
        assert b == n
    elif kind == "negative":
        assert _cp(b, n).high < high <= _cp(b + 1, n).high
    else:
        assert _cp(b, n).high <= high < _cp(b + 1, n).high


def test_empty_acceptance_perfect_pilots_and_direct_rare_tails():
    assert pred.cutoffs(400, "yield")[0] > 400
    assert pred.count_miss(400, 400, "yield", 400, 400, rate=1.0)["miss"] == 1
    assert pred.count_miss(4400, 4400, "detection", 400, 400, rate=1.0)["miss"] == 0
    miss = pred.count_miss(4400, 4400, "detection", 400, 400)["miss"]
    assert miss > 0
    assert miss == pytest.approx(betabinom.cdf(4372, 4400, 400.5, 0.5), rel=1e-8)
    # A difference from one loses this strict control tail entirely.
    leg = pred.count_miss(1200, 1200, "negative", 280, 400, rate=0.70)
    assert leg["left"] == 0
    assert leg["right"] == pytest.approx(binom.sf(leg["high"], 1200, 0.70), rel=1e-9, abs=0)
    assert 0 < leg["miss"] == leg["right"] < 1e-16


@pytest.mark.parametrize("fixed", [False, True])
def test_worst_conditional_coverage_is_one_sum_at_one_admitted_denominator(fixed):
    # Enumerate both tails by PMF, without subtracting either from one.
    rows = []
    for n in range(4373, 4401):
        a = int(binom.isf(0.005, n, 0.92)) + 1
        b = int(binom.ppf(0.005, n, 0.98)) - 1
        law = binom(n, 0.95) if fixed else betabinom(n, 6061.5, 319.5)
        left = law.pmf(np.arange(a)).sum()
        right = law.pmf(np.arange(b + 1, n + 1)).sum()
        rows.append((left + right, n, a, b, left, right))
    miss, n, a, b, left, right = max(rows)
    leg = pred.count_miss(4373, 4400, "coverage", 6061, 6380, rate=0.95 if fixed else None)
    assert (leg["worst_n"], leg["low"], leg["high"]) == (n, a, b)
    assert (leg["miss"], leg["left"], leg["right"]) == pytest.approx(
        (miss, left, right), rel=2e-8, abs=0
    )
    assert miss < max(row[4] for row in rows) + max(row[5] for row in rows)


@pytest.mark.parametrize("x", [(0.0, 0.0), (0.028, -0.017)])
def test_same_arms_from_joint_posterior_precision(x):
    v = np.array([0.8**2 / 6400, 0.94**2 / 6300])
    pair = pred.pair(x[0], v[0], x[1], v[1])
    # Chi-square(1) quantiles via the absolute normal. Marginalizing the
    # flat grand mean leaves a penalty on the arm contrast alone.
    q20, q50 = norm.ppf([0.6, 0.75]) ** 2
    h = (max(q50 * v.sum(), (x[0] - x[1]) ** 2) / q20 - v.sum()) / 2
    assert pair["H"] == pytest.approx(h, rel=1e-10)
    precision = np.diag(1 / v) + np.array([[1, -1], [-1, 1]]) / (2 * h)
    covariance = np.linalg.inv(precision)
    b = covariance @ (np.array(x) / v)
    for i in range(2):
        assert pair["pooled"][i] == pytest.approx((b[i], covariance[i, i]), abs=1e-13)
        assert 0 < covariance[i, i] < v[i]
    assert pair["historical"] == pytest.approx((np.mean(x), h + v.sum() / 4))
    assert pair["historical"][1] < pair["M"] + h


def test_future_interval_uses_future_width_only_and_both_order_sums():
    d, a, s = 0.067, 0.00018, 0.013
    j = np.arange(2049)
    u = beta.ppf((j / 2048) ** 2, 50, 9951)
    values = norm.sf((d + s * norm.ppf(u)) / math.sqrt(a + s * s))
    weights = (2 * j[1:] - 1) / 2048**2
    upper, lower = pred.ratio_tail(d, a, s)
    assert upper > lower
    assert (upper, lower) == pytest.approx((values[:-1] @ weights, values[1:] @ weights), abs=1e-12)
    analytic, grid = pred.ratio_limit(d, a)
    assert analytic == pytest.approx(norm.sf(d / math.sqrt(a)), rel=1e-11)
    assert grid == pytest.approx(analytic + (1 - analytic) / 2048**2, abs=1e-14)
    assert pred.ratio_limit(d, 0) == pytest.approx((0.0, 1 / 2048**2))
    assert pred.ratio_limit(-d, 0) == pytest.approx((1.0, 1.0))
    assert pred.ratio_limit(0, 0) == pytest.approx(
        (9951 / 10001, (1 - u[:-1]) @ weights), abs=1e-12
    )


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("n,delta,negative", [(1200, 0.11, False), (3200, -0.35, True)])
def test_standardized_bias_variance_and_inward_t_margin(fixed, n, delta, negative):
    leg = pred.bias_miss(delta, 400, n, negative=negative, fixed=fixed)
    sd = math.sqrt((1 + delta**2 / 2) * (1 / n + (0 if fixed else 1 / 400)))
    width = t.isf(0.005, n - 1) / math.sqrt(n)
    left = 0 if negative else norm.cdf((-0.25 + width - delta) / sd)
    right = norm.sf(((-0.25 if negative else 0.25) - width - delta) / sd)
    assert (leg["miss"], leg["left"], leg["right"]) == pytest.approx(
        (left + right, left, right), rel=1e-9, abs=0
    )
    assert pred.bias_miss(0.0, 400, 20)["miss"] == 1
