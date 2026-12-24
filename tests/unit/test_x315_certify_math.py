"""Small deterministic enumeration independent of the archived pilot."""

from math import comb, prod

import numpy as np
import pytest
from scipy.stats import beta, binom

from tests.diagnostics.x315_precision import certify_math as cm


def test_count_laws():
    for k in (0, 3, 7):
        for mixed in (False, True):
            p = cm.counts(12, k, 7, mixed)
            a, b = k + 0.5, 7.5 - k

            def rising(x, n):
                return prod(x + i for i in range(n))

            expected = [
                comb(12, j) * rising(a, j) * rising(b, 12 - j) / rising(a + b, 12)
                if mixed
                else comb(12, j) * (k / 7) ** j * (1 - k / 7) ** (12 - j)
                for j in range(13)
            ]
            np.testing.assert_allclose(p, expected, atol=1e-14)


def test_component_limits_and_count_miss():
    for n in (4, 3000):
        for a, lower in [(0.943, True), (0.0008, True), (0.0036, False)]:
            x = np.arange(1, n + 1)
            if lower:
                expected = 1 + sum(beta.ppf(cm.ALPHA, x, n + 1 - x) < a)
            else:
                expected = sum(beta.isf(cm.ALPHA, x, n + 1 - x) <= a) - 1
            assert cm.boundary(np.array([n]), a, lower)[0] == expected
    p = cm.counts(12, 3, 7, True)
    result = cm.failure(p, 8, True, first=4)
    assert result["uncapped_terms"]["count"] == pytest.approx(sum(p[:8]))
    assert result["failure"] == pytest.approx(1)


def test_signed_sawtooth_and_suffix(monkeypatch):
    monkeypatch.setattr(cm, "gate", lambda r: 1)
    curve = cm.conditional(201, 1.0, (0.0036, 0), False)
    for n in (198, 199, 200, 201):
        assert curve[n] == pytest.approx(binom.cdf(n // 200, n, 0.0036))
    assert curve[199] < curve[200]
    assert cm.suffix(curve)[198] == curve[199]
    raw = cm.conditional(100, 0.95, None, True)
    assert raw[1] < 0 and cm.suffix(raw)[0] < 0
    assert cm.conditional(100, 0.95, None, False)[1] == 0


def test_discrete_crossing():
    for threshold in [2, 4, 7]:
        found = cm.crossing(2, 6, lambda m: m, lambda v, t=threshold: v >= t)
        assert found["first"] == found["at"] == (threshold if threshold <= 6 else None)
        assert found["previous"] == (threshold - 1 if threshold > 2 else None)
