"""Signed direct arm weights and the bootstrap spread of a policy contrast."""

from dataclasses import replace
from statistics import NormalDist

import numpy as np
import pytest

from cleverly.inference import implied_correlation
from cleverly.inference._hidden import _groups
from tests.unit.test_asymmetric_default import _arms
from tests.unit.test_correlated_contrast_interval import _record


def test_signed_arm_event():
    taken = np.arange(100) % 2
    y = np.zeros(100)
    y[21] = 1
    coefficient = np.ones(100)
    coefficient[:20] = 4
    coefficient[21] = -3
    one = replace(_record(taken, y, 1.0, residual=y / 4), representer=coefficient)
    zero = replace(_record(taken, y, 0.0), representer=np.ones(100))
    a, b, difference = _arms(1, n=100, share=1.0)
    assert implied_correlation(difference.variance, a.variance, b.variance) > 0.3
    estimate = replace(difference, components=(replace(a, _record=one), replace(b, _record=zero)))
    assert estimate.interval_scale == "skew_t"
    # The first twenty rows hold ten event-free followers. Every larger
    # prefix includes the only event. The other arm has fifty zeros.
    z = NormalDist().inv_cdf(0.975)
    treated = (0.2 * (1 - 0.025**0.1) / z) ** 2 - (0.75 / 100) ** 2
    control = ((1 - 0.025**0.02) / z) ** 2
    assert estimate._added == pytest.approx(treated + control, abs=1e-14)
    scores = sum(sign * e for _, sign, e, _ in _groups(one, zero, 0.05))
    np.testing.assert_array_equal(scores, -0.75 * y)
    # With a disjoint pair below the threshold even a positive reach is unused.
    a, b, difference = _arms(1, n=100)
    low = replace(difference, components=(replace(a, _record=one), replace(b, _record=zero)))
    assert low.interval_scale == "mover" and low._added == 0


def _studied_mar():
    from sklearn.linear_model import LogisticRegression

    from cleverly import ATE
    from tests.unit.test_riesz_mar import _study

    return (
        _study()
        .identify(ATE())
        .estimate(
            method="riesz_tmle",
            outcome_learner=LogisticRegression(max_iter=1000),
            random_state=0,
            n_folds=10,
        )
    )


@pytest.mark.parametrize("leverage", [True, False])
def test_direct_arm_records(request, leverage):
    from tests.unit.test_riesz_direct import _studied_fit

    if not leverage:
        request.getfixturevalue("without_arm_leverage")
    for fit, row in [(_studied_fit.__wrapped__(), "RZ01"), (_studied_mar(), "RZ02")]:
        estimate = fit["ate"]
        label = "experimental" if leverage else "supported"
        assert (estimate.support.row, estimate.support.label) == (row, label)
        a, b = estimate.components
        assert implied_correlation(estimate.variance, a.variance, b.variance) <= 0.3
        assert estimate.interval_scale == "mover" and estimate._added == 0
        assert not a._record.shared(b._record)
        for arm, level in [(a, 1.0), (b, 0.0)]:
            member = fit.nuisance.riesz.member(level)
            np.testing.assert_array_equal(arm._record.representer, member.alpha_star)
        groups = _groups(a._record, b._record, 0.05)
        residual = sum(sign * e for _, sign, e, _ in groups)
        targeted = fit.fluctuations["mean"].targeted
        plugin = targeted.arms[1.0] - targeted.arms[0.0]
        np.testing.assert_allclose(
            residual + plugin - plugin.mean(), estimate.influence_curve, atol=5e-13, rtol=0
        )


@pytest.mark.parametrize("rows", [400, 120])
def test_band_uses_reported_spread(rows):
    from tests.unit.test_ipsi_e2e import (
        IPSI,
        LONGITUDINAL_NODES,
        TILTS,
        _quiet,
        longitudinal_learners,
        make_longitudinal,
    )

    frame, _ = make_longitudinal(n=400, seed=0)
    model = IPSI(TILTS, **longitudinal_learners(n_bootstrap=24, simultaneous=True))
    fit = _quiet(model.fit, frame.iloc[:rows], outcome="Y", **LONGITUDINAL_NODES)
    key = "ate_regimen[odds x2 vs natural course]"
    estimate = fit.estimates[key]
    band = fit.bootstrap_band
    assert estimate._hidden > 0 and np.isfinite(band.critical_value) and band.critical_value > 0
    lo, hi = band.bands[key]
    assert (hi - lo) / 2 == pytest.approx(band.critical_value * estimate.std_error)
    if rows == 120:
        assert estimate._added == estimate._hidden and estimate._flag in band.support.reason
        assert (hi - lo) / 2 > band.critical_value * np.sqrt(estimate.variance)
    else:
        assert estimate._hidden_factor < 1.3 and estimate._added == 0
        assert (hi - lo) / 2 == pytest.approx(band.critical_value * np.sqrt(estimate.variance))
