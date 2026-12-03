"""The t reference of a continuous-time survival interval (roadmap X6 (a2)).

With ``CURVE_T_RISKS`` on, every risk and risk difference of
:class:`~cleverly.survival.ContinuousSurvivalTMLE` reads a Student t at ``max(small_sample_df, 5)``
of its own influence curve, on the scale it already uses: the logit of a risk and the identity of
a difference. A ratio and a restricted mean keep the normal reference until
``CURVE_T_FUNCTIONALS``. The standard error is unchanged.

The t did not ship: ``continuous-survival-early-interval`` read no first-quartile gain over the
shipped interval, so both flags are false and the default fit reads the normal reference
(:func:`test_the_shipped_fit_reads_the_normal_reference`). The fits below are built with the t on,
so the measured candidate stays exact for a later study.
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

from cleverly.inference import Transform, interval_reference, make_estimate, satterthwaite_df
from cleverly.inference.policy import PolicyCovariance, PolicyVariance
from cleverly.survival import result as survival_result
from tests.unit.test_continuous_longitudinal import _fit as longitudinal_fit
from tests.unit.test_continuous_longitudinal import simulate_ct
from tests.unit.test_continuous_survival_variance import _fits

ALPHA = 0.05


@pytest.fixture(scope="module")
def fits() -> tuple[Any, Any]:
    """A switched fit and an influence-curve fit of the same 300-unit sample, built with the t on.

    The flag is read when the fit builds its estimates, and a contrast carries its inputs' flag,
    so it is on only while fitting. ``_fits`` caches the shipped fits, so these are fitted afresh.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(survival_result, "CURVE_T_RISKS", True)
        return _fits.__wrapped__(0, 300)


def test_the_shipped_fit_reads_the_normal_reference() -> None:
    """Both flags equal the committed verdicts (false), so no estimate of a default fit reads
    the t, and a risk's interval is the range-logit interval at the normal quantile."""
    assert not survival_result.CURVE_T_RISKS
    assert not survival_result.CURVE_T_FUNCTIONALS
    switched, influence = _fits(0, 300)
    z = norm.ppf(1 - ALPHA / 2)
    for fit in (switched, influence):
        for name, estimate in fit.estimates.items():
            assert not estimate.curve_t_reference, name
            assert estimate.effective_df is None, name
        risk = _risks(fit)[0]
        centre = math.log(risk.psi / (1 - risk.psi))
        half = z * risk.std_error / (risk.psi * (1 - risk.psi))
        assert risk.ci == pytest.approx(
            (1 / (1 + math.exp(-(centre - half))), 1 / (1 + math.exp(-(centre + half)))),
            abs=1e-12,
        )


#: The skew-widened t interval of the unflagged example below, computed at main 3950cfd5.
SKEW_GOLDEN = (-1.3290216611140018, 2.4460769849238613)


def _df(estimate: Any) -> float:
    """The curve's moment df by hand, over its non-zero rows, floored at 5."""
    curve = np.asarray(estimate.influence_curve, dtype=float)
    rows = curve[curve != 0.0]
    centred = rows - rows.mean()
    squares = centred**2
    nu = 2.0 * squares.sum() ** 2 / np.sum((squares - squares.mean()) ** 2)
    return max(nu, 5.0)


def _logit_t(psi: float, se: float, df: float, alpha: float = ALPHA) -> tuple[float, float]:
    q = student_t.ppf(1 - alpha / 2, df)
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


@pytest.mark.parametrize("policy_share", [0.25, 4.0], ids=["default_wins", "policy_wins"])
def test_a_flagged_estimate_with_a_policy_variance_tests_its_own_interval(
    policy_share: float,
) -> None:
    """The policy branch of the test reads the curve's df, so it inverts the interval whichever
    of the two variances sets the half-width."""
    curve = np.array([6.0, *([-1.0] * 5), 2.0, -2.0, 1.0, -1.0])
    flagged = make_estimate(
        "risk",
        0.3,
        curve,
        n=curve.size,
        scale="level",
        bounds=(0.0, 1.0),
        rule_widened=False,
        curve_t_reference=True,
    )
    influence = float(flagged.std_error) ** 2
    covariance = PolicyCovariance(("risk",), np.array([[policy_share * influence]]))
    estimate = replace(
        flagged,
        policy=PolicyVariance(covariance, np.array([1.0]), influence, policy_share * influence),
    )
    assert estimate.effective_df == flagged.effective_df < 30.0
    low, high = estimate.ci
    for bound in (low, high):
        assert estimate.wald_test(null=bound).pvalue == pytest.approx(ALPHA, abs=1e-9)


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
    # The skew-widened t is the same interval as before the change (golden at 3950cfd5).
    assert skew.ci == pytest.approx(SKEW_GOLDEN, abs=1e-12)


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
    table = switched.summary().tables[0]
    assert "df" in table.columns
    names = [cell.text for cell in table.column(table.columns[0])]
    df_cells = [cell.text for cell in table.column("df")]
    shown = dict(zip(names, df_cells, strict=True))
    assert shown[estimate.name] == f"{estimate.effective_df:.1f}"
    text = str(switched.summary())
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


def test_a_contrast_on_the_influence_curve_path_reads_the_stored_difference(
    fits: tuple[Any, Any],
) -> None:
    """A difference of two risks that read MOVER before the t reads the identity t, exactly as
    the stored difference does."""
    _, fit = fits
    name = next(n for n in fit.estimates if n.startswith("ate_regimen"))
    cause, time = name.split(", ", 1)[1].rstrip("]").split(" @ ")
    treated = f"cif_regimen[1, {cause} @ {time}]"
    control = f"cif_regimen[0, {cause} @ {time}]"
    if treated not in fit.estimates:
        treated, control = (
            f"cif_regimen[treated, {cause} @ {time}]",
            f"cif_regimen[control, {cause} @ {time}]",
        )
    derived = fit.contrast(lambda x: x[0] - x[1], [treated, control], scale="difference")
    stored = fit.estimates[name]
    assert derived.interval_scale == "identity"
    assert derived.psi == pytest.approx(stored.psi, abs=1e-12)
    assert derived.ci == pytest.approx(stored.ci, abs=1e-10)
    assert replace(derived, curve_t_reference=False).interval_scale == "mover"


def test_a_transformed_contrast_keeps_the_t_and_a_ratio_scale_clears_it(
    fits: tuple[Any, Any],
) -> None:
    switched, _ = fits
    risk = _risks(switched)[0]
    logit = switched.contrast(lambda x: x[0], [risk.name], transform=Transform.logit())
    assert logit.curve_t_reference
    assert logit.ci == pytest.approx(risk.ci, abs=1e-10)
    names = [e.name for e in _risks(switched)[:2]]
    quotient = switched.contrast(lambda x: x[0] / x[1], names, scale="level")
    assert quotient.curve_t_reference
    assert not switched.contrast(lambda x: x[0] / x[1], names, scale="ratio").curve_t_reference


def test_a_risk_moved_outside_its_range_is_refused_and_keeps_its_df(
    fits: tuple[Any, Any],
) -> None:
    """Outside (0, 1) a risk takes the out-of-range status, which reports no interval, so the
    identity fallback is never shown; the reference still names the curve's df."""
    switched, _ = fits
    estimate = min(_risks(switched), key=lambda e: e.effective_df)
    moved = interval_reference(estimate, psi=1.2)
    assert moved.df == pytest.approx(estimate.effective_df, rel=1e-12)
    assert np.isnan(moved.lower) and np.isnan(moved.upper)


def test_interval_reference_reads_the_t_at_another_level(fits: tuple[Any, Any]) -> None:
    switched, _ = fits
    estimate = min(_risks(switched), key=lambda e: e.effective_df)
    shipped = interval_reference(estimate, level=0.8)
    expected = _logit_t(estimate.psi, estimate.std_error, estimate.effective_df, alpha=0.2)
    assert shipped.df == pytest.approx(estimate.effective_df, rel=1e-12)
    assert (shipped.lower, shipped.upper) == pytest.approx(expected, abs=1e-12)
