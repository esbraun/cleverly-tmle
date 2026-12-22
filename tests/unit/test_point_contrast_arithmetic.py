"""Independent arithmetic for measured arm contrasts and three unmeasured functions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from scipy.stats import t
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE
from cleverly.inference.influence import LeverageCorrection, apply_leverage, make_estimate
from cleverly.inference.results import estimate_covariance, smooth_contrast
from cleverly.learners import GLM

_NAMES = ("ey1", "ey0")
_SIDES = np.array([-1.0, 1.0])


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(47610)
    w, z = rng.standard_normal((2, 1200))
    a = rng.binomial(1, expit(0.65 * w - 0.4 * z))
    y = rng.binomial(1, expit(-1 + 0.75 * a + 0.5 * w - 0.5 * z))
    return pd.DataFrame({"W": w, "Z": z, "A": a, "Y": y})


def _fit(frame: pd.DataFrame, stacked: bool = False, **options: Any) -> Any:
    return (
        TMLE(
            cross_fit=stacked,
            n_folds=3,
            simultaneous=stacked,
            random_state=47610,
            n_jobs=1,
            estimands=(*_NAMES, "ate", "rr", "or"),
            treatment_learner=(
                GLM(family="binomial")
                if "id" in options
                else LogisticRegression(random_state=47610, max_iter=1000)
            ),
            outcome_learner=LogisticRegression(random_state=47610, max_iter=1000),
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W", "Z"], **options)
        .single()
    )


@pytest.fixture(scope="module", params=[False, True], ids=["in_sample", "stacked"])
def binary(request: pytest.FixtureRequest) -> Any:
    frame = _frame()
    fit = _fit(frame, request.param)
    for name in (*_NAMES, "ate", "rr", "or"):
        support = fit[name].support
        assert support.label == "supported"
        assert support.row == ("T02.binary" if request.param else "T01.binary")
        # The stacked arm group is centered too. Only a group declaring a raw
        # second moment takes that projection (exercised separately below).
        assert fit[name].covariance_rule == "centered"
    assert 0 < fit["ey0"].psi < fit["ey1"].psi < 1
    fluctuation = fit.fluctuations["mean"]
    residual = frame.Y.to_numpy() - fluctuation.targeted.observed
    targeting = fit.nuisance.bounded_propensity(fit.config.g_bounds)
    mechanism = fluctuation.variance_mechanism
    variance = targeting if mechanism is None else mechanism.mean
    counts, parts, substitutions = [], [], []
    for arm in (1, 0):
        mask = frame.A.to_numpy() == arm
        column = fit.nuisance.propensity.column_for(arm)
        mass = variance[mask, column] ** -2
        counts.append(mass.sum() ** 2 / (mass @ mass))
        parts.append(mass @ residual[mask] ** 2)
        wrong = targeting[mask, column] ** -2
        substitutions.append(wrong.sum() ** 2 / (wrong @ wrong))
    assert min(counts) > 40 and abs(counts[0] - counts[1]) > 1
    if request.param:
        assert mechanism is not None and not np.allclose(targeting, variance)
        assert not np.allclose(counts, substitutions)
    return fit, np.array(counts), np.array(parts)


def _df(estimate: Any, curve: Any, cap: float) -> float:
    terms = curve[curve != 0]
    squares = (terms - terms.mean()) ** 2
    curve_df = 2 * squares.sum() ** 2 / np.sum((squares - squares.mean()) ** 2)
    assert estimate.small_sample_df == pytest.approx(curve_df, rel=1e-10)
    assert estimate.reference_df is None
    return max(5.0, min(cap, curve_df) if estimate.curve_t_reference else cap)


def _check_projection(binary: Any, estimate: Any, value: float, gradient: Any) -> None:
    fit, counts, parts = binary
    gamma = np.asarray(gradient)
    curves = np.stack([fit[name].influence_curve for name in _NAMES])
    curve = gamma @ curves
    assert estimate.psi == pytest.approx(value, rel=1e-12)
    np.testing.assert_allclose(estimate.influence_curve, curve, atol=1e-11, rtol=1e-11)
    raw = np.cov(curves, ddof=1) / fit.n
    assert abs(raw[0, 1]) > 1e-9
    factors = (counts + 1) / (counts - 1)
    marginal = fit.covariance(_NAMES)
    np.testing.assert_allclose(marginal, raw * np.sqrt(np.outer(factors, factors)), rtol=1e-10)
    contributions = gamma**2 * parts
    shares = contributions / contributions.sum()
    assert min(shares) > 0
    multiplier = shares @ factors
    record = estimate.leverage
    assert record.exact and record.shares_read and record.allowance == 0
    assert record.cap_count is None
    assert record.label_count == pytest.approx(counts.min())
    assert record.factor_count == pytest.approx(counts.min())
    cap = counts.min() - 1
    assert record.df == pytest.approx(cap)
    assert [arm.count for arm in record.arms] == pytest.approx(counts)
    assert [arm.residual for arm in record.arms] == pytest.approx(parts)
    assert record.shares == pytest.approx(shares, rel=1e-10)
    assert record.multiplier == pytest.approx(multiplier, rel=1e-11)
    variance = curve.var(ddof=1) / fit.n * multiplier
    assert estimate.std_error == pytest.approx(np.sqrt(variance), rel=1e-10)
    for wrong in (
        (gamma**2 @ raw.diagonal()) * multiplier,
        (gamma @ raw @ gamma) * factors.max(),
        gamma @ marginal @ gamma,
    ):
        assert wrong != pytest.approx(variance, rel=1e-10, abs=0)
    assert not np.allclose(curve, gamma[0] * curves[0] - gamma[1] * curves[1])
    if estimate.interval_scale == "mover":
        assert estimate.components is not None
        dfs = [
            _df(component, arm_curve, cap)
            for component, arm_curve in zip(estimate.components, curves, strict=True)
        ]
        assert estimate.effective_df == pytest.approx(min(dfs))
        risks = np.array([fit[name].psi for name in _NAMES])
        radii = t.isf(0.025, dfs) * np.sqrt(raw.diagonal() * multiplier) / (risks * (1 - risks))
        deviations = expit(logit(risks)[:, None] + np.outer(radii, _SIDES)) - risks[:, None]
        left, right = abs(deviations[0]), abs(deviations[1, ::-1])
        rho = raw[0, 1] / np.sqrt(raw[0, 0] * raw[1, 1])
        limits = value + _SIDES * np.sqrt(left**2 + right**2 - 2 * rho * left * right)
    else:
        df = _df(estimate, curve, cap)
        assert estimate.effective_df == pytest.approx(df)
        delta = _SIDES * t.isf(0.025, df) * np.sqrt(variance)
        limits = value * np.exp(delta) if estimate.scale == "ratio" else value + delta
    np.testing.assert_allclose(estimate.ci, limits, rtol=1e-9, atol=1e-11)


def test_registered_arm_intervals(binary: Any) -> None:
    fit, _, _ = binary
    a, b = (fit[name].psi for name in _NAMES)
    assert fit["ate"].interval_scale == "mover"
    _check_projection(binary, fit["ate"], a - b, (1, -1))
    for kind, value, slope in (
        ("rr", a / b, (1 / a, -1 / b)),
        ("or", a * (1 - b) / (b * (1 - a)), (1 / (a * (1 - a)), -1 / (b * (1 - b)))),
    ):
        post = fit.ratio(*_NAMES, kind=kind, name="renamed")
        assert post.support.label == "supported"
        for estimate in (post, fit[kind]):
            assert estimate.scale == "ratio"
            _check_projection(binary, estimate, value, slope)
            assert not np.allclose(estimate.influence_curve, value * estimate.influence_curve)


def test_unmeasured_intervals(binary: Any) -> None:
    fit, _, _ = binary
    a, b = (fit[name].psi for name in _NAMES)
    assert fit["ate"].ci[0] > 0
    for function, scale, value, gradient, mapped in (
        (
            lambda p: 1 / (p[0] - p[1]),
            "level",
            1 / (a - b),
            np.array([-1, 1]) / (a - b) ** 2,
            1 / np.array(fit["ate"].ci[::-1]),
        ),
        (
            lambda p: (p[0] - p[1]) / p[0],
            "fraction",
            1 - b / a,
            np.array([b / a**2, -1 / a]),
            1 - 1 / np.array(fit["rr"].ci),
        ),
        (
            lambda p: (1 - p[1]) ** 2 - (1 - p[0]) ** 2,
            "difference",
            (a - b) * (2 - a - b),
            np.array([2 - 2 * a, -2 + 2 * b]),
            None,
        ),
    ):
        exact = fit.contrast(function, _NAMES, scale=scale, gradient=lambda p, g=gradient: g)
        numeric = fit.contrast(function, _NAMES, scale=scale)
        assert exact.support.label == numeric.support.label == "experimental"
        _check_projection(binary, exact, value, gradient)
        np.testing.assert_allclose(numeric.influence_curve, exact.influence_curve, atol=1e-7)
        np.testing.assert_allclose(numeric.ci, exact.ci, rtol=1e-6)
        if mapped is not None:
            assert np.all(~np.isclose(exact.ci, mapped))
