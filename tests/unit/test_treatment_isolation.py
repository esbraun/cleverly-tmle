"""Only required rows may enter a Q-guard reduced prediction batch."""

from dataclasses import replace

import numpy as np
import pytest
from sklearn.base import BaseEstimator

from cleverly.data import CausalData
from cleverly.estimators._nuisance import (
    CompanionEstimates,
    InnerDesigns,
    NuisanceEstimates,
    Propensity,
)
from cleverly.estimators._treatment_policy import resolve_treatment_policy, treatment_entry
from cleverly.estimators.drtmle import DRTMLE
from cleverly.estimators.reduced import fit_reduced
from cleverly.fluctuation.iterative import InitialFit
from cleverly.learners.crossfit import Folds
from cleverly.utils.bounds import OutcomeScaler

_FOLDS = Folds(np.repeat(np.arange(3), 4), 3)
_SCALER = OutcomeScaler(0.0, 1.0)


class _BatchMean(BaseEstimator):
    """The entire prediction changes if a single unused row leaks into a batch."""

    def __init__(self, reject=None):
        self.reject = reject

    def fit(self, x, y, sample_weight=None):
        self.index_ = x[0, 0]
        return self

    def predict(self, x):
        assert len(x)
        if self.index_ == self.reject and np.any(x == 0.125):
            raise ValueError("evaluation outside model domain")
        return np.full(len(x), x.mean())


def _propensity(p):
    return Propensity(np.column_stack([1 - p, p]), (0.0, 1.0))


def _fixture(first, *, evaluate, stratified=False):
    data = CausalData.from_arrays(
        np.tile([0, 1, 1, 0], 3), np.tile([0, 1], 6), np.arange(12)[:, None]
    )
    if stratified:
        data = replace(
            data,
            strata=np.tile([0, 0, 1, 1], 3),
            strata_names=("S",),
            strata_levels=(("A",), ("B",)),
        )
    else:
        data = replace(data, weights=np.array([1.0] * 11 + [0.0]))
    estimator = DRTMLE()
    policy = resolve_treatment_policy(
        data,
        estimator._config(data, ("ate",), _SCALER, _FOLDS),
        setting="auto",
        route="complete",
        guard=estimator.guard,
    )
    assert policy is not None
    p = np.tile([0.25, 0.25, 0.375, 0.375], 3)
    slab = _propensity(p)
    if not stratified:
        p[0] = first
    q = np.full(data.n, 0.5)
    outcome = InitialFit(observed=q, arms=dict.fromkeys(slab.arms, q))
    companion = None
    if evaluate:
        evaluation = data
        if stratified:
            # The companion's code zero maps to fitting code one.
            evaluation = replace(data, strata=np.zeros(data.n, dtype=int), strata_levels=(("B",),))
        companion = CompanionEstimates(
            evaluation, (outcome,) * 3, (_propensity(np.full(data.n, 0.125)),) * 3, (4, 4, 4)
        )
    raw = NuisanceEstimates(
        _propensity(p),
        outcome,
        _SCALER,
        _FOLDS,
        inner=InnerDesigns((outcome,) * 3, (slab,) * 3),
        companion=companion,
    )
    return data, treatment_entry(data, raw, policy).nuisance, policy


def _fit(data, nuisance, policy, *, crossfit="foldwise", reject=None, partial=False):
    return fit_reduced(
        data,
        nuisance,
        regression_learner=_BatchMean(reject),
        classification_learner=_BatchMean(),
        mechanism_residual_learner=_BatchMean(),
        treatment_policy=policy,
        g_bounds=policy.reduced_bounds,
        crossfit=crossfit,
        companion=nuisance.companion,
        families=("qr",) if partial else None,
    )


@pytest.mark.parametrize("evaluate", [False, True])
def test_slab_prediction_excludes_held_out_and_zero_weight_rows(evaluate):
    results = []
    for first in (0.2, 0.8):
        data, nuisance, policy = _fixture(first, evaluate=evaluate)
        initial, _, companions, slabs = _fit(data, nuisance, policy)
        assert bool(companions) == evaluate
        stale = tuple(replace(slab, qr=np.zeros_like(slab.qr)) for slab in slabs)
        nuisance = replace(
            nuisance,
            reduced=initial,
            inner=replace(nuisance.inner, reduced=stale),
            companion=replace(nuisance.companion, reduced=companions) if evaluate else None,
        )
        _, _, refitted, updated = _fit(data, nuisance, policy, partial=True)
        assert bool(refitted) == evaluate
        for trained in (slabs[0], updated[0]):
            # Both arms require all seven rows, regardless of who took that arm.
            p = np.array([0.25, 0.25, 0.375, 0.375, 0.25, 0.25, 0.375])
            expected = np.zeros((12, 2))
            expected[4:11] = [(1 - p).mean(), p.mean()]
            np.testing.assert_array_equal(trained.qr, expected)
        results.append((slabs[0].qr, updated[0].qr))
    np.testing.assert_array_equal(*results)


@pytest.mark.parametrize("crossfit", ["pooled", "foldwise"])
def test_only_matching_stratum_can_fail_evaluation(crossfit):
    data, nuisance, policy = _fixture(None, evaluate=True, stratified=True)
    reference, _, _, reference_slabs = _fit(
        data,
        replace(nuisance, companion=None),
        policy,
        crossfit=crossfit,
    )
    for reject in (0.25, 0.375):
        production, _, companions, slabs = _fit(
            data,
            nuisance,
            policy,
            crossfit=crossfit,
            reject=reject,
        )
        for family in ("qr", "gr1", "gr2"):
            np.testing.assert_array_equal(getattr(production, family), getattr(reference, family))
        assert len(slabs) == (3 if crossfit == "foldwise" else 0)
        for k, (actual, control) in enumerate(zip(slabs, reference_slabs, strict=True)):
            for family in ("qr", "gr1", "gr2"):
                np.testing.assert_array_equal(getattr(actual, family), getattr(control, family))
            required = _FOLDS.assignment != k
            expected = np.where(data.strata == 0, 0.25, 0.375)
            np.testing.assert_array_equal(actual.qr[required, 1], expected[required])
        failure = production.evaluation_failure
        if reject == 0.25:
            assert failure is None and len(companions) == 3
            for companion in companions:
                np.testing.assert_array_equal(companion.qr[:, 1], np.full(data.n, 0.125))
        else:
            assert not companions and failure is not None
            assert failure["stratum"] == 1 and failure["fold"] == 0
            assert failure["family"] == "qr" and failure["arm"] == 1.0
            assert "evaluation outside model domain" in failure["reason"]


def test_excluded_slab_endpoints_never_enter_signed_quotient():
    data, nuisance, policy = _fixture(0.2, evaluate=False)
    # Poison the unused storage after entry. Either arm's quotient would fail.
    nuisance.inner.propensity[0].values[[0, 11]] = [[1.0, 0.0], [0.0, 1.0]]
    with np.errstate(divide="raise", invalid="raise"):
        _, _, _, slabs = _fit(data, nuisance, policy)
    np.testing.assert_array_equal(slabs[0].gr2[[0, 11]], np.zeros((2, 2)))
