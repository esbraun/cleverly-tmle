"""The t reference of a continuous-time survival interval (roadmap X6 (a2)).

Every risk and risk difference of :class:`~cleverly.survival.ContinuousSurvivalTMLE` reads a
Student t at ``max(small_sample_df, 5)`` of its own influence curve, on the scale it already
uses: the logit of a risk and the identity of a difference. A ratio and a restricted mean keep
the normal reference until ``CURVE_T_FUNCTIONALS``. The standard error is unchanged.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from scipy.stats import norm
from scipy.stats import t as student_t

from cleverly.inference import interval_reference, make_estimate, satterthwaite_df
from cleverly.survival import result as survival_result
from tests.unit.test_continuous_longitudinal import _fit as longitudinal_fit
from tests.unit.test_continuous_longitudinal import simulate_ct
from tests.unit.test_continuous_survival_variance import _fits

ALPHA = 0.05


@pytest.fixture(scope="module")
def fits() -> tuple[Any, Any]:
    """A switched fit and an influence-curve fit of the same 300-unit sample."""
    return _fits(0, 300)


def _df(estimate: Any) -> float:
    """The curve's moment df by hand, over its non-zero rows, floored at 5."""
    curve = np.asarray(estimate.influence_curve, dtype=float)
    rows = curve[curve != 0.0]
    centred = rows - rows.mean()
    squares = centred**2
    nu = 2.0 * squares.sum() ** 2 / np.sum((squares - squares.mean()) ** 2)
    return max(nu, 5.0)


def _logit_t(psi: float, se: float, df: float) -> tuple[float, float]:
    q = student_t.ppf(1 - ALPHA / 2, df)
    centre = math.log(psi / (1 - psi))
    half = q * se / (psi * (1 - psi))
    return 1 / (1 + math.exp(-(centre - half))), 1 / (1 + math.exp(-(centre + half)))


def _risks(fit: Any) -> list[Any]:
    return [e for name, e in fit.estimates.items() if name.startswith("cif_regimen")]


def _differences(fit: Any) -> list[Any]:
    return [e for name, e in fit.estimates.items() if name.startswith("ate_regimen")]


def test_a_risk_reads_the_logit_t_at_the_curve_df(fits: tuple[Any, Any]) -> None:
    for fit in fits:
        for estimate in _risks(fit):
            assert estimate.curve_t_reference
            assert estimate.interval_scale == "range_logit"
            df = _df(estimate)
            assert estimate.effective_df == pytest.approx(df, rel=1e-12)
            assert estimate.effective_df == pytest.approx(
                max(satterthwaite_df(estimate.influence_curve), 5.0), rel=1e-9
            )
            expected = _logit_t(estimate.psi, estimate.std_error, df)
            assert estimate.ci == pytest.approx(expected, abs=1e-12)


def test_a_difference_reads_the_identity_t_at_the_curve_df(fits: tuple[Any, Any]) -> None:
    for fit in fits:
        for estimate in _differences(fit):
            assert estimate.curve_t_reference
            assert estimate.interval_scale == "identity"
            q = student_t.ppf(1 - ALPHA / 2, _df(estimate))
            expected = (
                estimate.psi - q * estimate.std_error,
                estimate.psi + q * estimate.std_error,
            )
            assert estimate.ci == pytest.approx(expected, abs=1e-12)


def test_the_t_widens_by_the_hand_ratio_where_the_curve_is_sparse(fits: tuple[Any, Any]) -> None:
    """A nonzero witness: the sparsest risk is wider than its normal interval by q / z."""
    switched, _ = fits
    estimate = min(_risks(switched), key=lambda e: e.effective_df)
    assert estimate.effective_df < 30
    normal = replace(estimate, curve_t_reference=False)
    assert normal.effective_df is None
    logit = [math.log(p / (1 - p)) for p in (*estimate.ci, *normal.ci)]
    ratio = (logit[1] - logit[0]) / (logit[3] - logit[2])
    expected = student_t.ppf(1 - ALPHA / 2, estimate.effective_df) / norm.ppf(1 - ALPHA / 2)
    assert ratio == pytest.approx(expected, rel=1e-10)
    assert ratio > 1.02


def test_a_large_df_reads_the_normal_interval_to_six_decimals() -> None:
    rng = np.random.default_rng(3)
    curve = rng.normal(size=200_000)
    estimate = make_estimate(
        "risk",
        0.3,
        curve,
        n=curve.size,
        scale="level",
        bounds=(0.0, 1.0),
        rule_widened=False,
        curve_t_reference=True,
    )
    assert estimate.effective_df > 1e4
    normal = replace(estimate, curve_t_reference=False)
    assert estimate.ci == pytest.approx(normal.ci, abs=1e-6)


def test_the_df_floor_is_5() -> None:
    curve = np.array([20.0, *([-1.0] * 19)])
    assert satterthwaite_df(curve) < 5.0
    estimate = make_estimate(
        "risk",
        0.3,
        curve,
        n=curve.size,
        scale="level",
        bounds=(0.0, 1.0),
        rule_widened=False,
        curve_t_reference=True,
    )
    assert estimate.effective_df == 5.0
    assert estimate.ci == pytest.approx(_logit_t(0.3, estimate.std_error, 5.0), abs=1e-12)


def test_a_clustered_estimate_keeps_its_cluster_reference() -> None:
    rng = np.random.default_rng(4)
    curve = rng.normal(size=60)
    cluster = np.repeat(np.arange(12), 5)
    flagged = make_estimate(
        "m",
        0.4,
        curve,
        n=60,
        cluster=cluster,
        scale="difference",
        rule_widened=False,
        curve_t_reference=True,
    )
    plain = replace(flagged, curve_t_reference=False)
    assert flagged.effective_df == plain.effective_df
    assert flagged.ci == plain.ci
    assert flagged.wald_test().pvalue == plain.wald_test().pvalue


def test_an_estimate_without_the_flag_keeps_the_normal_reference() -> None:
    curve = np.array([3.0, -1.0, -1.0, -1.0, 2.0, -2.0])
    mean = make_estimate(
        "ey1", 0.4, curve, n=curve.size, scale="level", bounds=(0.0, 1.0), rule_widened=False
    )
    assert not mean.curve_t_reference and mean.effective_df is None
    z = norm.ppf(1 - ALPHA / 2)
    centre, half = math.log(0.4 / 0.6), z * mean.std_error / 0.24
    assert mean.ci == pytest.approx(
        (1 / (1 + math.exp(-(centre - half))), 1 / (1 + math.exp(-(centre + half)))), abs=1e-12
    )
    skew = make_estimate(
        "ey1", 0.4, curve, n=curve.size, rule_widened=False, outcome_family="gaussian"
    )
    assert skew.interval_scale == "skew_t"
    assert not skew.curve_t_reference


@pytest.mark.parametrize("which", [0, 1], ids=["switched", "influence_curve"])
def test_contrast_carries_the_t_on_both_variance_paths(fits: tuple[Any, Any], which: int) -> None:
    """The copy through the combinators and through the switched rebuild in ``_derive``."""
    fit = fits[which]
    treated, control = (e.name for e in _risks(fit)[4:5] + _risks(fit)[0:1])
    derived = fit.contrast(lambda x: x[0] - x[1], [treated, control], scale="difference")
    assert derived.curve_t_reference
    assert derived.interval_scale == "identity"
    assert derived.effective_df == pytest.approx(_df(derived), rel=1e-12)
    q = student_t.ppf(1 - ALPHA / 2, _df(derived))
    assert derived.ci == pytest.approx(
        (derived.psi - q * derived.std_error, derived.psi + q * derived.std_error), abs=1e-12
    )


def test_a_ratio_keeps_the_normal_reference_until_functionals_ship(
    fits: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    switched, _ = fits
    treated, control = (e.name for e in _risks(switched)[4:5] + _risks(switched)[0:1])
    assert not survival_result.CURVE_T_FUNCTIONALS
    assert not switched.ratio(treated, control).curve_t_reference
    for name, estimate in switched.estimates.items():
        if name.startswith(("rr_regimen", "rmtl_regimen", "rmst_regimen")):
            assert not estimate.curve_t_reference, name
    monkeypatch.setattr(survival_result, "CURVE_T_FUNCTIONALS", True)
    assert switched.ratio(treated, control).curve_t_reference


def test_the_test_inverts_the_t_interval(fits: tuple[Any, Any]) -> None:
    switched, _ = fits
    for estimate in (*_risks(switched), *_differences(switched)):
        low, high = estimate.ci
        for bound in (low, high):
            test = estimate.wald_test(null=bound)
            assert test.pvalue == pytest.approx(ALPHA, abs=1e-9)
            assert test.reference_df == pytest.approx(estimate.effective_df, rel=1e-12)
            assert test.to_dict()["reference_df"] == test.reference_df


def test_interval_reference_reads_the_t(fits: tuple[Any, Any]) -> None:
    switched, _ = fits
    for estimate in (*_risks(switched), *_differences(switched)):
        shipped = interval_reference(estimate)
        assert shipped.df == pytest.approx(estimate.effective_df, rel=1e-12)
        assert (shipped.lower, shipped.upper) == pytest.approx(estimate.ci, abs=1e-12)


def test_reporting_names_the_t(fits: tuple[Any, Any]) -> None:
    switched, _ = fits
    estimate = min(_risks(switched), key=lambda e: e.effective_df)
    assert estimate.to_dict()["effective_df"] == pytest.approx(estimate.effective_df)
    text = str(switched.summary())
    assert "df" in text
    assert "t distribution whose degrees of freedom" in " ".join(text.split())
    full = " ".join(str(estimate.wald_test().summary(detail="full")).split())
    assert "a t distribution with" in full


def test_a_longitudinal_result_never_takes_the_flag() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = longitudinal_fit(simulate_ct(300, 1))
    for name, estimate in fit.estimates.items():
        assert not estimate.curve_t_reference, name
    names = [n for n in fit.estimates if n.startswith("cif_regimen")]
    derived = fit.contrast(lambda x: x[0] - x[1], names[:2], scale="difference")
    assert not derived.curve_t_reference
