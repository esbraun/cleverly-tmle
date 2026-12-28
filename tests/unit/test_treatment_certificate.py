"""Independent witnesses for the treatment design and endpoint certificate."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from cleverly.fluctuation import _treatment_certificate, _treatment_design
from cleverly.fluctuation._treatment_certificate import TreatmentCertificate
from cleverly.fluctuation._treatment_design import TreatmentDesign

_TOL = 1e-10


@pytest.mark.parametrize("ratio", [1.0, 2.0, -2.0])
def test_minimum_norm_in_original_units(ratio: float) -> None:
    h = np.tile([1.0, ratio, 0.0], (10, 1))
    design = TreatmentDesign(h)
    assert design.rank == 1
    assert design.condition == pytest.approx(1.0)
    increment = math.log(0.4 / 0.6) - math.log(0.3 / 0.7)
    expected = np.array([1.0, ratio, 0.0]) * (increment / (1 + ratio**2))
    theta = np.array([increment / design.c[0, 0]])
    e = design.coefficient(theta)
    np.testing.assert_allclose(e, expected, rtol=1e-15, atol=0)
    np.testing.assert_allclose(
        design.project(np.array([increment, 0.0, 15.0])), expected, rtol=1e-15
    )
    # An off-span carry distinguishes coefficients with identical production predictions.
    assert np.array([2.0, 1.0, 1.0]) @ e == pytest.approx((2 + ratio) * increment / (1 + ratio**2))


def test_dependency_across_terms() -> None:
    h = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 2.0], [1.0, 1.0, 3.0], [2.0, -1.0, 0.0]])
    design = TreatmentDesign(h)
    assert design.rank == 2
    # Remove the component along the unique null vector (1, 2, -1).
    expected = np.array([5 / 6, -1 / 3, 1 / 6])
    np.testing.assert_array_equal(design.project(np.array([1.0, 0.0, 0.0])), expected)
    np.testing.assert_array_equal(design.project(np.array([2.0, 2.0, -1.0])), expected)


def test_zero_design_has_no_correction_or_tilt() -> None:
    h = np.zeros((2, 3))
    design = TreatmentDesign(h)
    assert design.rank == 0
    assert design.c.shape == (2, 0)
    np.testing.assert_array_equal(design.project(np.ones(3)), np.zeros(3))
    np.testing.assert_array_equal(design.coefficient(np.empty(0)), np.zeros(3))
    cert = TreatmentCertificate(h, design.c, np.ones(2), np.ones(2), 2, _TOL)
    assert cert.check(np.array([0.25, 0.75]))
    assert cert.max_correction == 0
    assert 0 < cert.min_margin <= 0.25


def test_subnormal_separator_survives_flushed_comparisons(monkeypatch: pytest.MonkeyPatch) -> None:
    h = np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    h.view(np.uint64)[2:, 1] = [(1 << 63) + 1, 1]
    equal = np.array_equal

    def flush(x: np.ndarray) -> np.ndarray:
        if x.dtype == np.float64:
            return np.where(np.abs(x) < 2.0**-1022, 0.0, x)
        return x

    monkeypatch.setattr(np, "array_equal", lambda x, y: equal(flush(x), flush(y)))
    monkeypatch.setattr(_treatment_certificate, "_interval_available", lambda: False)
    assert np.array_equal(h[:, 0], h[:, 1])
    # Even the exact fallback would accept the incomplete basis.
    a = np.array([0.0, 1.0, 0.0, 1.0])
    cert = TreatmentCertificate(h, h[:, :1], a, np.ones(4), 4, _TOL)
    assert cert.check(np.full(4, 0.5))
    assert cert.method == "exact"
    with pytest.raises(ValueError, match=r"scaling|subnormal"):
        TreatmentDesign(h)


def test_signed_zero_copies_and_subnormal_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_treatment_design, "_gradual_underflow", lambda: False)
    design = TreatmentDesign(np.array([[1.0, 1.0], [-0.0, 0.0]]))
    assert design.pivots == (0,)
    np.testing.assert_array_equal(design.project(np.array([2.0, 0.0])), [1.0, 1.0])
    with pytest.raises(ValueError, match="subnormal"):
        TreatmentDesign(np.array([[1]], dtype=np.uint64).view(np.float64))
    with pytest.raises(ValueError, match="subnormal"):
        design.project(np.array([1, 0], dtype=np.uint64).view(np.float64))
    with pytest.raises(ValueError, match="subnormal"):
        design.coefficient(np.array([2.0**-1022]))
    with pytest.raises(ValueError, match="subnormal"):
        TreatmentDesign(np.ones((2, 1))).coefficient(np.array([2.0**-1022]))
    dependent = TreatmentDesign(np.array([[1.0, 2.0], [1.0, 2.0]]))
    with pytest.raises(ValueError, match="subnormal"):
        dependent.project(np.array([2.0**-1022, 0.0]))


def test_lossy_equilibration_is_refused() -> None:
    with pytest.raises(ValueError):
        TreatmentDesign(np.array([[1.0], [np.finfo(float).smallest_subnormal]]))


@pytest.mark.parametrize("near_copy", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_rank_one_proposal_cannot_erase_separator(
    monkeypatch: pytest.MonkeyPatch, near_copy: bool, reverse: bool
) -> None:
    y = np.array([-1.0, -1.0, 1.0, 1.0])
    h = np.column_stack((np.ones(4), 1 + 2.0**-51 * y if near_copy else 2.0**-60 * y))
    if reverse:
        h = h[:, ::-1]
    monkeypatch.setattr(_treatment_design, "_propose_rank", lambda singular_values, n, d: 1)
    with pytest.raises(ValueError, match="exact span"):
        TreatmentDesign(h)


@pytest.mark.parametrize("near_copy", [False, True])
@pytest.mark.parametrize("wide", [False, True])
def test_separator_in_full_design(near_copy: bool, wide: bool) -> None:
    a = np.array([0.0, 0.0, 1.0, 1.0])
    y = 2 * a - 1
    h = np.column_stack((np.ones(4), 1 + 2.0**-51 * y if near_copy else 2.0**-60 * y))
    if wide:
        h = np.column_stack((h, [1, -1, 0, 0], [0, 0, 1, -1]))
    if near_copy:
        # The second singular direction is below the rank screen but independent.
        with pytest.raises(ValueError):
            TreatmentDesign(h)
        return
    design = TreatmentDesign(h)
    assert design.rank == h.shape[1]
    cert = TreatmentCertificate(h, design.c, a, np.ones(4), 4, _TOL)
    assert not cert.check(np.full(4, 0.5))


@pytest.mark.parametrize("scale", [1.0, 2.0**-60])
def test_equilibration_preserves_independent_columns(scale: float) -> None:
    z = np.repeat([-1.0, 1.0], 10)
    h = np.column_stack((np.ones(20), scale * z))
    design = TreatmentDesign(h)
    assert design.rank == 2
    assert design.scales == (-1, -1 if scale == 1 else 59)
    assert sorted(design.pivots) == [0, 1]
    expected = np.array([1.0, -0.5 / scale])
    np.testing.assert_array_equal(design.project(expected), expected)
    np.testing.assert_array_equal(
        design.coefficient(np.array([2.0, -1.0])[list(design.pivots)]), expected
    )
    a = np.array([1.0] * 4 + [0.0] * 6 + [1.0] * 6 + [0.0] * 4)
    cert = TreatmentCertificate(h, design.c, a, np.ones(20), 20, _TOL)
    assert not cert.check(np.full(20, 0.5))
    assert cert.check(np.repeat([0.4, 0.6], 10))


def test_nearly_identical_columns_still_span_both_groups() -> None:
    z = np.repeat([-1.0, 1.0], 10)
    a = np.array([1.0] * 4 + [0.0] * 6 + [1.0] * 6 + [0.0] * 4)
    h = np.column_stack((np.ones(20), 1 + 2.0**-38 * z))
    design = TreatmentDesign(h)
    assert design.rank == 2
    cert = TreatmentCertificate(h, design.c, a, np.ones(20), 20, _TOL)
    assert not cert.check(np.full(20, 0.5))
    assert cert.method == "exact"
    assert cert.max_correction == 0.1
    assert cert.check(np.repeat([0.4, 0.6], 10))


def test_tiny_constant_rejects_identity_and_first_newton_step() -> None:
    h = np.full((10, 1), 2.0**-45)
    a = np.array([1.0] * 4 + [0.0] * 6)
    cert = TreatmentCertificate(h, TreatmentDesign(h).c, a, np.ones(10), 10, _TOL)
    first = 1 / (1 + math.exp(-(math.log(0.3 / 0.7) + 0.1 / 0.21)))
    for p in (0.3, first):
        assert abs((4 - 10 * p) * h[0, 0]) < 10 * _TOL
        assert not cert.check(np.full(10, p))
        assert cert.max_correction == pytest.approx(abs(0.4 - p))
    assert cert.check(np.full(10, 0.4))


def test_original_gradient_includes_exact_subtraction() -> None:
    h = np.full((2, 1), 2.0**30)
    a = np.array([0.0, 1.0])
    s = np.array([0.5, 0.5 - 2.0**-54])
    assert (a - s).sum() == 0
    assert 2**30 * (Fraction(1, 2) - Fraction(float(s[1]))) == Fraction(1, 2**24) > 2 * _TOL
    cert = TreatmentCertificate(h, TreatmentDesign(h).c, a, np.ones(2), 2, _TOL)
    assert not cert.check(s)
    assert math.isnan(cert.max_correction)


@pytest.mark.parametrize(("weight", "column"), [(0.25, 2.0), (2.0, 1.5)])
def test_exact_absolute_threshold_uses_smaller_of_full_n_and_mass(
    weight: float, column: float
) -> None:
    q = 2.0**-35
    a = np.array([0.0, 1.0])
    s = np.array([0.5, 0.5 - q])
    # Two positive rows out of three. The correction q/2 passes on both sides.
    for value in (column, math.nextafter(column, math.inf)):
        h = np.full((2, 1), value)
        cert = TreatmentCertificate(h, TreatmentDesign(h).c, a, np.full(2, weight), 3, q)
        assert bool(cert.check(s)) == (value == column)
        assert cert.method == "exact"


def test_strict_margin_excludes_pure_group_despite_small_correction() -> None:
    h = np.repeat(np.eye(2), 2, axis=0)
    a = np.array([1.0, 1.0, 0.0, 1.0])
    q = 2.0**-35
    cert = TreatmentCertificate(h, TreatmentDesign(h).c, a, np.ones(4), 4, _TOL)
    assert not cert.check(np.array([1 - q, 1 - q, 0.5, 0.5]))
    assert cert.method == "exact"
    assert cert.max_correction == q
    assert cert.min_margin == 0


def test_exact_margin_on_both_sides_of_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_treatment_certificate, "_interval_available", lambda: False)
    h = np.ones((3, 1))
    a = np.array([1.0, 1.0, 0.0])
    cert = TreatmentCertificate(h, TreatmentDesign(h).c, a, np.ones(3), 3, _TOL)
    q = 2.0**-35
    for step in (-1, 0, 1):
        delta = Fraction(step, 2**53)
        s = np.array([1 - q - float(delta), 1 - 3 * q, q])
        # The mean of (q + delta, 3q, -q) is q + delta/3.
        assert bool(cert.check(s)) == (step > 0)
        assert cert.method == "exact"
        assert cert.max_correction == float(Fraction(q) + delta / 3)
        assert cert.min_margin == float(2 * delta / 3)


def test_dyadic_projection_threshold_is_inclusive() -> None:
    h = np.full((2, 1), 2.0**-45)
    q = 2.0**-35
    cert = TreatmentCertificate(h, TreatmentDesign(h).c, np.array([0.0, 1.0]), np.ones(2), 2, q)
    for p in (0.5 - 2 * q, math.nextafter(0.5 - 2 * q, 0.0)):
        correction = (Fraction(1, 2) - Fraction(p)) / 2
        assert bool(cert.check(np.array([0.5, p]))) == (correction <= q)
        assert cert.max_correction == float(correction)
        assert cert.method == "exact"


@pytest.mark.parametrize("force_exact", [False, True])
def test_weighted_projection_matches_rational_group_means(
    monkeypatch: pytest.MonkeyPatch, force_exact: bool
) -> None:
    if force_exact:
        monkeypatch.setattr(_treatment_certificate, "_interval_available", lambda: False)
    h = np.column_stack((np.ones(6), np.repeat([-1.0, 1.0], 3)))
    w = np.array([1.0, 2.0, 3.0, 2.0, 3.0, 5.0]) / 8
    a = np.array([0.0, 0.0, 1.0] * 2)
    q = Fraction(1, 2**35)
    s = np.full(6, 0.5)
    s[0] -= float(q)
    s[3] += float(q)
    # Within each group the weighted treatment fraction is 1/2. Perturbing
    # its first row changes the mean residual by q/6 and -q/5 respectively.
    u = [q / 6] * 3 + [-q / 5] * 3
    margin = min(
        (2 * int(y) - 1) * (int(y) - Fraction(float(p)) - x)
        for y, p, x in zip(a, s, u, strict=True)
    )
    cert = TreatmentCertificate(h, TreatmentDesign(h).c, a, w, 6, _TOL)
    assert cert.check(s)
    if _treatment_certificate._interval_available():
        assert cert.method == "interval"
        assert q / 5 <= cert.max_correction <= _TOL
        assert 0 < cert.min_margin <= margin
    else:
        assert cert.method == "exact"
        assert cert.max_correction == float(q / 5)
        assert cert.min_margin == float(margin)


def test_uncertifiable_gram_cannot_authorize_endpoint() -> None:
    h = np.ones((2, 2))
    cert = TreatmentCertificate(h, h / 2, np.array([0.0, 1.0]), np.ones(2), 2, _TOL)
    assert not cert.check(np.full(2, 0.5))
    assert cert.method == "uncertified"


def test_failed_exact_fallback_invalidates_prior_success(monkeypatch: pytest.MonkeyPatch) -> None:
    h = np.ones((2, 1))
    cert = TreatmentCertificate(h, TreatmentDesign(h).c, np.array([0.0, 1.0]), np.ones(2), 2, _TOL)
    s = np.full(2, 0.5)
    assert cert.check(s)

    def unavailable(*args: object) -> None:
        raise ArithmeticError

    monkeypatch.setattr(_treatment_certificate, "_interval_available", lambda: False)
    monkeypatch.setattr(_treatment_certificate, "_exact", unavailable)
    assert not cert.check(s)
    assert cert.method == "uncertified"
    assert math.isnan(cert.max_correction)
    assert math.isnan(cert.min_margin)


@pytest.mark.parametrize("reverse", [False, True])
def test_overlap_proof_is_independent_of_saturated_residuals(reverse: bool) -> None:
    a = np.array([0.0, 1.0, 0.0, 1.0])
    h = np.ones((4, 1))
    if reverse:
        a = 1 - a
    cert = TreatmentCertificate(h, h, a, np.ones(4), 4, _TOL)
    assert not cert.check(a)
    assert cert.check_overlap(a)
    assert cert.method == "exact_overlap"
    assert cert.max_correction == 0 and cert.min_margin > 0
    assert not cert.check_overlap(np.full(4, 0.7))
    tiny = h * 1e-14
    scaled = TreatmentCertificate(tiny, h, a, np.ones(4), 4, _TOL)
    assert not scaled.check_overlap(np.full(4, 0.7))


def test_overlap_requires_solver_success_and_exact_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    a = np.array([0.0, 1.0, 1.0])
    h = np.array([[-1.0], [1.0], [0.0]])
    for success in (False, True):
        proposal = SimpleNamespace(success=success, x=np.ones(3))
        monkeypatch.setattr(
            _treatment_certificate, "linprog", lambda *a, result=proposal, **kw: result
        )
        cert = TreatmentCertificate(h, h, a, np.ones(3), 3, _TOL)
        assert not cert.check_overlap(a)

    def fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("solver failed")

    monkeypatch.setattr(_treatment_certificate, "linprog", fail)
    h = np.ones_like(h)
    assert not TreatmentCertificate(h, h, a, np.ones(3), 3, _TOL).check_overlap(a)
