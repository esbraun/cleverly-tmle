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


@pytest.fixture
def tiny_gates(monkeypatch):
    # Tiny synthetic gates retain negative conditional terms and integer jumps.
    monkeypatch.setattr(cm, "gate", lambda r: 1)
    monkeypatch.setattr(cm.fm, "cutoffs", lambda r: np.array([-1, -1, -1, 1, 1, 2, 2, 3, 3]))
    cm.envelope.cache_clear()
    cm.success.cache_clear()
    yield
    cm.envelope.cache_clear()
    cm.success.cache_clear()


@pytest.mark.parametrize("design", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_success_direct(tiny_gates, design, changed):
    from itertools import product

    R, m, r = 12, 10, 8
    cover = 0.95 if design else 0.943
    plus, minus = (0.002, 0.002) if design else (0.0036, 0.0008)
    law = {1: plus, -1: minus, 0: 1 - plus - minus}
    raw = [0.0]
    for j in range(1, r + 1):
        cutoff = -1 if j < 3 else (j - 1) // 2
        miss = sum(
            comb(j, k) * (1 - cover) ** k * cover ** (j - k) for k in range(cutoff + 1, j + 1)
        )
        signed = (
            sum(prod(law[x] for x in path) for path in product(law, repeat=j) if sum(path) > 0)
            if changed
            else 0
        )
        raw.append(1 - 2 * miss - signed)

    def rising(a, n):
        return prod(a + i for i in range(n))

    w = [
        comb(r, j) * rising(m + 0.5, j) * rising(R - m + 0.5, r - j) / rising(R + 1, r)
        for j in range(r + 1)
    ]
    h = [min(raw[j:]) for j in range(r + 1)]
    assert h[3] < raw[3] and h[0] < 0
    signed_mix = sum(x * y for x, y in zip(w, h, strict=True))
    clipped_mix = sum(x * max(0, y) for x, y in zip(w, h, strict=True))
    assert 0 < signed_mix < clipped_mix < 1
    assert cm.success(R, m, r, changed, design) == pytest.approx(
        signed_mix if design else clipped_mix, abs=1e-12
    )


def test_two_count_failure_enumerated():
    # Only two qualifying counts. Sum nominal masses independently on the
    # failing side of the exact beta quantiles, including both cover margins.
    first = 22000
    p = np.zeros(first + 2)
    p[first - 1 :] = [0.1, 0.3, 0.6]
    expected = 0.1
    for n, weight in [(first, 0.3), (first + 1, 0.6)]:

        def lower_miss(prob, threshold, n=n):
            x = np.arange(1, n + 1)
            # Invert the beta CDF at the threshold, avoiding repeated root finding.
            passing = beta.cdf(threshold, x, n - x + 1) <= 0.0025
            return sum(binom.pmf(np.arange(1 + np.argmax(passing)), n, prob))

        cover = lower_miss(0.95, 0.943)
        gain = lower_miss(0.002, 0.0008)
        loss = lower_miss(0.998, 0.9964)
        e = 2 * cover + loss + gain
        assert 0 < e < 1
        expected += weight * e
    result = cm.failure(p, first, True, first=first)
    assert result["failure"] == pytest.approx(expected, abs=1e-10)
    assert result["success"] == pytest.approx(1 - expected, abs=1e-10)


@pytest.mark.parametrize("R,expected", [(7, True), (10, False)])
def test_predictive_intersection_only(tiny_gates, monkeypatch, R, expected):
    from tests.diagnostics.x315_precision import certify_joint as cj

    # At these tiny m actual component tails saturate. Condition on perfect
    # component evidence to isolate count uncertainty throughout the real search.
    monkeypatch.setattr(cm, "MINIMUM", 4)
    monkeypatch.setattr(cm, "gate", lambda r: 3)
    monkeypatch.setattr(cm.fm, "cutoffs", lambda r: np.array([-1, -1, -1, 2, 2, 3, 3, 4, 4]))
    monkeypatch.setattr(cm, "components", lambda first, last: {"20": np.zeros(last - first + 1)})
    for law in cj.SIZES:
        monkeypatch.setitem(cj.SIZES, law, R)
    factors = dict.fromkeys(cj.qs.AMENDED, 1.0)
    row = {
        "exposures": 8,
        "known": 8e-9,
        "model": {**factors, cj.fs.REFERENCE: 1.0},
        "floor": factors,
    }
    q = {
        "grid": {str(law): {"8": row} for law in cj.fs.LAWS},
        "pilot": {
            str(law): {
                f"{i}/{kind}": {"cells": [400, 0, 0, 0]}
                for i in range(n)
                for kind in (("cells", "changed") if i < 2 else ("cells",))
            }
            for law, n in [(21, 5), (22, 2)]
        },
    }
    vectors = {name: dict.fromkeys(cj.fs.LAWS, 8) for name in ("V0", "Vstar")}
    result = cj.joint(q, vectors)
    assert result["renewal"]["first"] > 0
    assert result["renewal"]["previous"]["clears"] is False
    assert result["renewal"]["at"]["clears"] is True
    for event in ("holds", "intersection"):
        for model in ("fixed", "predictive"):
            required = expected or event == "holds" or model == "fixed"
            assert bool(result[event]["models"][model]["clears"]) is required
    assert result["conditional_clearance"] is expected
