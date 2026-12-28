"""X314 projected logit segments, tested independently of the full alternation."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from cleverly._typing import FloatArray
from cleverly.fluctuation import _treatment_segment as segment
from cleverly.fluctuation._treatment_step import TreatmentBlock, _tilt


def _allowed(b: float, q: float) -> bool:
    entry, stored = Fraction(b), Fraction(q)
    ratio = stored * (1 - entry) / ((1 - stored) * entry)
    return Fraction(1, 3) <= ratio <= 3


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("bounds", [None, (0.01, 0.65)])
def test_inward_walls_are_tight_in_the_stored_lattice(
    binary: bool,
    bounds: tuple[float, float] | None,
) -> None:
    near = math.nextafter(1 - 1e-12, 0)
    entry = np.array([1 - near, 0.004, 0.01, 0.041, 0.1, 0.29, 0.5, 0.65, 0.91, near])
    lo, hi = bounds or (0.0, 1.0)
    entry = np.clip(entry, lo, hi)
    box = segment.freeze_box(entry, bounds, binary)
    for b, left, right in zip(entry.tolist(), box.lower.tolist(), box.upper.tolist(), strict=True):
        for q, expected in [
            (left, True),
            (right, True),
            (math.nextafter(left, 0), False),
            (math.nextafter(right, 1), False),
        ]:
            valid = lo <= q <= hi and _allowed(b, q) and (not binary or _allowed(1 - b, 1 - q))
            assert valid == expected
    entry[:] = 0.4
    assert box.entry[0] != 0.4
    assert not box.entry.flags.writeable


def test_diluted_corruption_and_working_exclusion_are_separate() -> None:
    p = np.full(1000, 0.041)
    box = segment.freeze_box(p, None, True)
    p[3] = math.nextafter(box.lower[3], 0)
    assert 0.99 < p.mean() / 0.041 < 1.01
    with pytest.raises(ValueError, match="frozen odds"):
        segment.carry_segment(p, np.ones_like(p), box, 1)
    p = np.array([2e-12])
    box = segment.freeze_box(p, None, True)
    assert box.lower[0] < 1e-12
    with pytest.raises(ValueError, match="exclusion"):
        segment.carry_segment(p, np.array([-50.0]), box, 1.0)


def _loglik_maximum() -> float:
    # Direct high-precision likelihood search on the two projected logits.
    with localcontext() as ctx:
        ctx.prec = 58
        log_odds = [(Decimal(87) / 71).ln(), (Decimal(3) / 2).ln()]

        def likelihood(t: Decimal) -> Decimal:
            return sum(
                k * t * d - 10 * (1 + (t * d).exp()).ln()
                for k, d in zip((8, 4), log_odds, strict=True)
            )

        low, high = Decimal(0), Decimal(1)
        for _ in range(100):
            x, y = (2 * low + high) / 3, (low + 2 * high) / 3
            if likelihood(x) < likelihood(y):
                low = x
            else:
                high = y
        return float((low + high) / 2)


def _fit(
    p: FloatArray, a: FloatArray, box: segment.TreatmentBox, scale: float = 1.0
) -> segment.SegmentResult:
    n = len(a)
    block = TreatmentBlock(a, p, np.ones((n, 1)), np.full(n, scale), n, 1e-12)
    free = block.finish(block.solve_free(), None)
    return segment.solve_segment(block, free, box)


@pytest.mark.parametrize("scale", [1.0, 2.0**-700])
def test_scalar_optimum_projects_once_and_preserves_objective_units(scale: float) -> None:
    p = np.full(20, 0.5)
    a = np.array([1.0] * 8 + [0.0] * 2 + [1.0] * 4 + [0.0] * 6)
    box = segment.freeze_box(np.repeat([0.29, 0.5], 10), None, True)
    result = _fit(p, a, box, scale)
    assert result.diagnostics["segment_reason"] == "interior"
    assert result.alpha == pytest.approx(_loglik_maximum(), abs=1e-11)
    expected = 1 / (1 + np.array([71 / 87, 2 / 3]) ** result.alpha)
    np.testing.assert_allclose(result.prediction, np.repeat(expected, 10), rtol=1e-11)
    assert result.prediction[0] < min(box.upper[0], result.prediction[-1]) - 0.001
    objective = math.fsum(
        math.log(s) if y else math.log1p(-s) for y, s in zip(a, result.prediction, strict=True)
    )
    assert result.objective / scale == pytest.approx(objective, abs=1e-13)
    assert objective > -20 * math.log(2)


def test_certified_ties_and_exact_tolerance_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    a, w = np.array([0.0, 1.0]), np.array([3.0, 1.0])
    low, mid, high = (np.full(2, x) for x in (0.125, 0.25, 0.5))
    for exact in (False, True):
        if exact:
            monkeypatch.setattr(segment, "_interval_available", lambda: False)
        derivative = segment._Derivative(a, w, np.ones(2))
        assert segment._maximize(low, mid, derivative)[0] == 1
        assert segment._maximize(mid, high, derivative)[0] == 0
        boundary = mid + 2.0**-45
        assert derivative.compare(boundary, interior=True) == 0
        boundary[0] = math.nextafter(boundary[0], 1)
        assert derivative.compare(boundary, interior=True) == -1
        with pytest.raises(ValueError, match="exhausted"):
            segment._maximize(low, high, derivative, budget=0)
        for s, alpha in [(low, 0.0), (high, 1.0), (low, 0.5)]:
            with pytest.raises(ValueError, match="optimality"):
                segment._recheck(derivative, s, alpha)


def test_fixed_entry_survives_repetition_and_reversal() -> None:
    p = np.full(10, 0.1)
    box = segment.freeze_box(p, None, True)
    a = np.array([0.0, 1.0] * 5)
    first = _fit(p, a, box)
    assert first.alpha == 1
    np.testing.assert_allclose(first.prediction, 0.25, rtol=1e-15)
    again = _fit(first.prediction, a, box)
    assert again.alpha == 0
    assert again.diagnostics["segment_reason"] == "blocked"
    np.testing.assert_array_equal(again.prediction, first.prediction)
    assert np.sum(a - again.prediction) > 2
    inward = _fit(again.prediction, np.array([1.0] * 2 + [0.0] * 8), box)
    np.testing.assert_allclose(inward.prediction, 0.2, rtol=1e-10)


def test_carry_projects_before_interpolation_even_at_saturation() -> None:
    p = np.array([0.041, 0.2, 0.65, 0.2])
    box = segment.freeze_box(p, (0.01, 0.65), True)
    change = np.array([-50.0, 1000.0, 4.0, 0.0])
    s, info = segment.carry_segment(p, change, box, 0.5)
    assert info["projected_rows"] == 3
    assert info["max_projected_increment"] == 1000
    assert s[2] == 0.65 and s[3] == 0.2
    assert box.lower[0] < s[0] < p[0] and p[1] < s[1] < box.upper[1]
    for _ in range(10):
        s, _ = segment.carry_segment(s, -0.05 / s, box, 1)
    assert s[0] == box.lower[0]
    s, _ = segment.carry_segment(s, np.full_like(s, 100.0), box, 1)
    np.testing.assert_array_equal(s, box.upper)
    unchanged, _ = segment.carry_segment(s, np.full_like(s, np.nan), box, 0)
    np.testing.assert_array_equal(unchanged, s)


def test_round_trip_cannot_reverse_small_tilts() -> None:
    p = np.linspace(0.0001, 0.9999, 1024)
    tiny = np.full_like(p, 2.0**-80)
    assert np.all(_tilt(p, tiny) >= p)
    assert np.all(_tilt(p, -tiny) <= p)
    np.testing.assert_array_equal(_tilt(p, np.zeros_like(p)), p)


@pytest.mark.parametrize("repeats", [1, 4096])
def test_block_audit_has_fixed_footprint(repeats: int) -> None:
    p = np.full(2 * repeats, 0.5)
    change = np.tile([-4.0, 6.0], repeats)
    box = segment.freeze_box(p, None, True)
    _, audit = segment.carry_segment(p, change, box, 0.5)
    assert audit["segment_rows"] == len(p)
    assert audit["raw_increment_range"] == (-4.0, 6.0)
    radius = math.log(3)
    assert audit["projected_direction_range"] == pytest.approx((-radius, radius))
    assert audit["realized_increment_range"] == pytest.approx((-radius / 2, radius / 2))
    for key, value in audit.items():
        if key.endswith("_range"):
            assert isinstance(value, tuple) and len(value) == 2
            assert all(isinstance(x, float) for x in value)
        else:
            assert isinstance(value, (float, int))


def test_saturated_free_logit_still_needs_a_strict_certificate() -> None:
    p = np.full(5, 0.5)
    a = np.array([1.0, 1, 1, 0, 1])
    h = np.array([[1.0], [1], [1], [1], [40]])
    block = TreatmentBlock(a, p, h, np.ones(5), 5, 1e-10)
    # Both nearby coefficients round the last probability to one. The
    # correction's sign there distinguishes them despite tiny gradients.
    with pytest.raises(ValueError, match="strict signed margin"):
        block.finish(np.array([math.log(3) - 1e-12]), None)
    free = block.finish(np.array([math.log(3) + 1e-12]), None)
    assert free.prediction[-1] == 1.0
    expected = 3 * math.log(0.75) + math.log(0.25) - math.log1p(3.0**-40)
    assert free.diagnostics["objective"] == pytest.approx(expected, abs=1e-13, rel=0)
    result = segment.solve_segment(block, free, segment.freeze_box(p, None, True))
    np.testing.assert_array_equal(result.prediction, np.full(5, 0.75))
    assert result.objective == pytest.approx(4 * math.log(0.75) + math.log(0.25))
