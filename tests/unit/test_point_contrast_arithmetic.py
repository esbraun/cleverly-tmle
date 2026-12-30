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


def _frame(n: int = 1200, *, clustered: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(47610)
    w, z = rng.standard_normal((2, n))
    # Keep 100 clusters of 10 and 14 for the T12 controls. Milder treatment
    # selection gives both arms ample effective rows at this fixed size.
    score = 0.65 * w - 0.4 * z
    a = rng.binomial(1, expit(score / 2 if clustered else score))
    y = rng.binomial(1, expit(-1 + 0.75 * a + 0.5 * w - 0.5 * z))
    return pd.DataFrame({"W": w, "Z": z, "A": a, "Y": y})


def _fit(
    frame: pd.DataFrame, stacked: bool = False, *, means_only: bool = False, **options: Any
) -> Any:
    return (
        TMLE(
            cross_fit=stacked,
            n_folds=10,
            simultaneous=stacked,
            random_state=47610,
            n_jobs=1,
            estimands=_NAMES if means_only else (*_NAMES, "ate", "rr", "or"),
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
    # Keep the original stacked probe. In-sample fits have a higher arm floor.
    frame = _frame(1200 if request.param else 4800, clustered=False)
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


def test_historical_first_order_projection_with_unequal_counts() -> None:
    """Undo the two marginal factors before applying the old minimum-count rule."""
    index = np.arange(120)
    curves = np.stack([np.sin(index), np.sin(index + 1) + 0.25])
    counts = np.array([40.0, 85.0])
    factors = 1 + 2 / counts
    inputs = {
        name: apply_leverage(
            make_estimate(
                name,
                psi,
                curve,
                n=index.size,
                rule_widened=False,
                covariance_rule="second_moment",
            ),
            LeverageCorrection(count, count, 0.0, exact=False),
        )
        for name, psi, curve, count in zip(_NAMES, (0.6, 0.2), curves, counts, strict=True)
    }
    public = estimate_covariance(inputs, _NAMES)
    raw = public / np.sqrt(np.outer(factors, factors))
    np.testing.assert_allclose(raw, curves @ curves.T / index.size**2)
    slope = np.array([1.0, -1.0])
    expected = (slope @ raw @ slope) * (1 + 2 / counts.min())
    difference = smooth_contrast(
        inputs,
        lambda p: p[0] - p[1],
        _NAMES,
        gradient=lambda p: slope,
        n=index.size,
    )
    assert difference.covariance_rule == "second_moment"
    assert difference.leverage is not None and not difference.leverage.exact
    assert difference.variance == pytest.approx(expected, rel=1e-12)
    assert expected != pytest.approx(slope @ public @ slope)
    assert expected != pytest.approx((slope @ curves).var(ddof=1) / index.size * factors.max())


def test_fixed_weight_ratio_uses_weighted_arm_curves() -> None:
    frame = _frame(7200, clustered=False)
    frame["weight"] = 0.5 + expit(frame.W)
    fit = _fit(frame, weights="weight")
    a, b = (fit[name] for name in _NAMES)
    curve = a.influence_curve / a.psi - b.influence_curve / b.psi
    weights = frame.weight.to_numpy()
    unweighted = curve * weights.mean() / weights
    assert not np.allclose(curve, unweighted)
    assert curve.var() != pytest.approx(unweighted.var())
    post = fit.ratio(*_NAMES, name="weighted")
    registered = fit["rr"]
    for estimate in (post, registered):
        assert (estimate.support.label, estimate.support.row) == ("supported", "T06")
        assert estimate.psi == pytest.approx(a.psi / b.psi)
        np.testing.assert_allclose(estimate.influence_curve, curve, atol=1e-12)
        assert estimate.leverage.cap_count is not None
        assert estimate.std_error == pytest.approx(
            np.sqrt(curve.var(ddof=1) / len(frame) * registered.leverage.multiplier)
        )
    assert post.effective_df == pytest.approx(registered.effective_df)
    np.testing.assert_allclose(post.ci, registered.ci)


def test_unequal_clusters_use_the_plugin_reference() -> None:
    from cleverly.inference.cluster import cluster_reference_df, effective_clusters

    frame = _frame()
    sizes = np.tile([10, 14], 50)
    clusters = np.repeat(np.arange(len(sizes)), sizes)
    frame["cluster"] = clusters
    fit = _fit(frame, id="cluster")
    masks = [frame.A.to_numpy() == arm for arm in (1, 0)]
    a, b = (fit[name] for name in _NAMES)
    curve = a.influence_curve / a.psi - b.influence_curve / b.psi
    effective = effective_clusters(clusters, curve=curve, arms=masks)
    reference = cluster_reference_df(effective)
    assert reference is None
    fluctuation = fit.fluctuations["mean"]
    mechanism = fluctuation.variance_mechanism
    probabilities = (
        fit.nuisance.bounded_propensity(fit.config.g_bounds)
        if mechanism is None
        else mechanism.mean
    )
    counts = []
    for arm, mask in zip((1, 0), masks, strict=True):
        mass = probabilities[mask, fit.nuisance.propensity.column_for(arm)] ** -2
        counts.append(mass.sum() ** 2 / (mass @ mass))
    # The normal reference and the row cap leave the clusters of the arms to set the degrees of
    # freedom; tests/unit/test_clustered_leverage.py checks them against a dense calculation.
    cap = min(counts) - 1
    df = fit["rr"].leverage.cluster_df
    diagnostic_df = len(sizes) - 2
    assert 40 < df < diagnostic_df < cap
    totals = np.bincount(clusters, weights=curve)
    shares = sizes / sizes.sum()
    adjusted = (totals - shares * totals.sum()) / (1 - shares)
    raw = (1 - 1 / len(sizes)) * (adjusted @ adjusted) / len(frame) ** 2
    registered = fit["rr"]
    se = np.sqrt(raw * registered.leverage.multiplier)
    assert se > 0
    value = a.psi / b.psi
    limits = value * np.exp(_SIDES * t.isf(0.025, df) * se)
    diagnostic = value * np.exp(_SIDES * t.isf(0.025, diagnostic_df) * se)
    assert np.all(~np.isclose(limits, diagnostic, rtol=1e-8, atol=1e-10))
    for estimate in (registered, fit.ratio(*_NAMES, name="clustered")):
        assert (estimate.support.label, estimate.support.row) == ("supported", "T12")
        assert estimate.reference_df == reference
        assert estimate.leverage.label_count - 1 == pytest.approx(cap)
        assert estimate.effective_df == pytest.approx(df)
        assert estimate.psi == pytest.approx(value)
        assert estimate.std_error == pytest.approx(se)
        np.testing.assert_allclose(estimate.influence_curve, curve, atol=1e-12)
        np.testing.assert_allclose(estimate.ci, limits, rtol=1e-9)


def test_cluster_reference_binds_before_the_arm_cap() -> None:
    """Paired clusters have opposite outcomes and identical covariates in both arms."""
    from cleverly.inference.cluster import effective_clusters

    sizes = np.repeat([4, 16], 30)
    j = len(sizes)
    n = int(sizes.sum())
    clusters = np.repeat(np.arange(j), sizes)
    # Each pair shares its covariates. Each person in arm 0 has a match in
    # arm 1 with the opposite outcome, and both outcomes flip in the twin.
    rng = np.random.default_rng(47610)
    blocks = [np.repeat(rng.normal(size=(size // 2, 2)), 2, axis=0) for size in sizes[::2]]
    covariates = np.vstack([np.tile(block, (2, 1)) for block in blocks])
    frame = pd.DataFrame(covariates, columns=["W", "Z"])
    frame["cluster"] = clusters
    frame["A"] = np.arange(n) % 2
    frame["Y"] = (frame.A + clusters) % 2
    fit = _fit(frame, id="cluster")
    registered = fit["rr"]
    post = fit.ratio(*_NAMES, name="clustered")
    masks = [frame.A.to_numpy() == arm for arm in (1, 0)]
    curve = 2.0 * (-1.0) ** clusters
    np.testing.assert_allclose(registered.influence_curve, curve, atol=1e-10)
    np.testing.assert_allclose(post.influence_curve, curve, atol=1e-10)
    assert registered.psi == pytest.approx(1.0)
    assert registered.support.row == "T12"
    assert registered.support.label == post.support.label == "experimental"

    # Both masks occupy exactly half of every cluster. The design count is
    # above 40, but the ratio has ICC 1. Construct the full covariance of the
    # adjusted totals, independently of the production scalar moment formula.
    design = n**2 / (sizes @ sizes)
    effective = effective_clusters(clusters, curve=curve, arms=masks)
    assert effective.rounded >= 40 and effective.effective == pytest.approx(design)
    shares = sizes / n
    adjust = (np.eye(j) - shares[:, None]) / (1 - shares[:, None])
    covariance = adjust @ np.diag(sizes**2) @ adjust.T
    df_count = 1 + np.trace(covariance) ** 2 / np.sum(covariance**2)
    assert effective.df_count == pytest.approx(df_count)
    assert effective.rounded_df < 40
    expected = df_count - 2
    # Each propensity is one half, hence each row count equals its arm size.
    cap = n / 2 - 1
    assert 0 < expected < j - 2 < cap
    assert registered.leverage.label_count - 1 == pytest.approx(cap)
    assert expected < registered.leverage.df == registered.leverage.cluster_df < j - 2
    assert registered.reference_df == pytest.approx(expected)
    assert registered.effective_df == pytest.approx(expected)
    assert registered.std_error > 0
    limits = np.exp(_SIDES * t.isf(0.025, expected) * registered.std_error)
    np.testing.assert_allclose(registered.ci, limits, rtol=1e-10)
    for wrong in (cap, j - 2):
        alternative = np.exp(_SIDES * t.isf(0.025, wrong) * registered.std_error)
        assert np.all(~np.isclose(limits, alternative))

    # The two arm curves have within-cluster variation. Their minimum
    # reference differs from the fitted log ratio's curve-specific reference.
    input_df = min(fit[name].reference_df for name in _NAMES)
    assert expected < input_df < registered.leverage.df
    assert post.reference_df == pytest.approx(input_df)
    assert post.effective_df == pytest.approx(input_df)
    assert post.std_error == pytest.approx(registered.std_error)
    np.testing.assert_allclose(post.ci, np.exp(_SIDES * t.isf(0.025, input_df) * post.std_error))
    assert not np.allclose(post.ci, limits)

    # T12 has no wald_t permission for these inputs. Omitting the registered
    # ratio from the report cannot license the different input-based limits.
    means = _fit(frame, id="cluster", means_only=True)
    assert "rr" not in means.estimates
    derived = means.ratio(*_NAMES)
    assert derived.support.label == "experimental"
    assert derived.reference_df == pytest.approx(input_df)
    assert derived.reference_df != pytest.approx(registered.reference_df)
    np.testing.assert_allclose(derived.ci, post.ci)
    assert not np.allclose(derived.ci, registered.ci)
