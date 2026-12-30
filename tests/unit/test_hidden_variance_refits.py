"""The bootstrap reads curve spread. Bound and sensitivity replays retain supplements."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE
from cleverly.interventions import Rule, Static


def test_point_bootstrap_and_cached_targeting():
    rng = np.random.default_rng(334)
    n = 400
    frame = pd.DataFrame(
        {"A": rng.binomial(1, 0.5, n), "W": rng.normal(size=n), "Y": rng.binomial(1, 0.05, n)}
    )
    model = TMLE(
        cross_fit=False,
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        interventions=[
            Static(0),
            Rule(lambda data: (data["W"] > 1.5).astype(float), name="rare", rule_kind="known"),
        ],
        estimands=None,
        simultaneous=False,
        random_state=0,
    )
    result = model.fit(frame, outcome="Y", treatment="A", covariates=["W"]).single()
    key = "ate_regime[rare vs always 0]"
    full = result[key]
    assert full._added > full.variance > 0
    draw = model._bootstrap_point_estimates(result.data, None, result.config.estimands)
    assert draw[key] == pytest.approx((full.psi, np.sqrt(full.variance)))
    replay, _ = model.retarget(result.data, result.nuisance, estimands=result.config.estimands)
    assert replay[key]._added == pytest.approx(full._added)
    np.testing.assert_allclose(replay[key].influence_curve, full.influence_curve)


@pytest.mark.parametrize("rows", [400, 120])
def test_longitudinal_bootstrap_and_bound_replay(rows):
    from cleverly.longitudinal.estimator import _refit_bound
    from tests.unit.test_ipsi_e2e import (
        IPSI,
        LONGITUDINAL_NODES,
        TILTS,
        _quiet,
        longitudinal_learners,
        make_longitudinal,
    )

    frame, _ = make_longitudinal(n=400, seed=0)
    model = IPSI(TILTS, **longitudinal_learners(n_bootstrap=2))
    fit = _quiet(model.fit, frame.iloc[:rows], outcome="Y", **LONGITUDINAL_NODES)
    key = "ate_regimen[odds x2 vs natural course]"
    full = fit.estimates[key]
    from cleverly.inference.influence import bootstrap_line

    assert full._hidden > 0
    if rows == 120:
        assert full._added == full._hidden and full._flag
        assert "bootstrap_sd" in full.to_dict()
        assert "resampling cannot recover" in bootstrap_line(full)
        assert "cannot recover the variance added" in " ".join(str(fit.summary()).split())
    else:
        assert full._hidden_factor < 1.3 and full._added == 0
        assert not full.bootstrap.diagnostic and not full._flag
        assert "resampling cannot recover" not in bootstrap_line(full)
    draw = model._bootstrap_estimates(fit.data)
    assert draw[key] == pytest.approx((full.psi, np.sqrt(full.variance)))
    replay = _refit_bound(fit, fit.repeats[0], fit.config.g_bounds).estimates[key]
    assert replay._hidden == pytest.approx(full._hidden)
    assert replay._added == pytest.approx(full._added)
    assert replay.ci == pytest.approx(full.ci)


def test_cached_tilt_matches_fresh_curve_and_record():
    from tests.unit.test_missingness_tilt_targeted import _fit, _tilt_targets, tilt_module

    result = _fit(estimands=("ate",))
    repeat = result.repeats[0]
    cache = tilt_module.TiltInputs(result, repeat)
    for gamma in (0.0, 0.25):
        args = (
            result,
            repeat,
            [_tilt_targets(result)["ate"]],
            gamma,
            dict.fromkeys(result.data.arm_codes, 1.0),
        )
        fresh, ok = tilt_module.targeted_tilt_estimates(*args)
        reused, other_ok = tilt_module.targeted_tilt_estimates(*args, cache)
        assert ok and other_ok
        a, b = fresh["ate"], reused["ate"]
        np.testing.assert_array_equal(a.influence_curve, b.influence_curve)
        assert (a.psi, a._added, a.std_error, a.ci) == (b.psi, b._added, b.std_error, b.ci)
        for left, right in zip(a.components, b.components, strict=True):
            assert left._record is not None and left._record is right._record


def test_saved_record_refers_to_fitted_columns():
    from cleverly.estimators.serialize import dumps, loads
    from tests.unit.test_point_contrast_support import _fit

    fit = _fit()
    saved = loads(dumps(fit))
    for arm in saved["ate"].components:
        record = arm._record
        assert (
            record.population.nodes[0].bounded is saved.fluctuations["mean"].variance_mechanism.mean
        )
        for j, level in enumerate(saved.nuisance.propensity.arms):
            assert record.predictions.columns[j] is saved.nuisance.outcome.arms[level]
    assert saved["ate"].ci == fit["ate"].ci


@pytest.mark.usefixtures("without_arm_leverage")
def test_direct_arm_support_with_signed_weights():
    from tests.unit.test_riesz_direct import _arm_law, _fit
    from tests.unit.test_riesz_mar import _direct_ate

    fit = _fit(_arm_law(400, 1, 4)[0])
    assert all(member.alpha_star.min() < 0 for member in fit.nuisance.riesz.members)
    for result, row in ((fit, "RZ01"), (_direct_ate.__wrapped__(), "RZ02")):
        estimate = result["ate"]
        assert (estimate.support.label, estimate.support.row) == ("supported", row)
