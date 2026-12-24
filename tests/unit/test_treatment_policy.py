"""Entry rules for the complete-data Q guard, independently of any targeting fit."""

from dataclasses import replace

import numpy as np
import pytest

from cleverly._typing import GBounds
from cleverly.data import CausalData
from cleverly.estimators._nuisance import (
    CompanionEstimates,
    InnerDesigns,
    KnownPropensity,
    NuisanceEstimates,
    Propensity,
    TiltedPropensity,
)
from cleverly.estimators._treatment_policy import (
    TreatmentPolicy,
    resolve_treatment_policy,
    training_mask,
    treatment_entry,
)
from cleverly.estimators.drtmle import DRTMLE
from cleverly.fluctuation._treatment_fit import TreatmentFailure
from cleverly.fluctuation.iterative import InitialFit
from cleverly.learners.crossfit import Folds
from cleverly.utils.bounds import OutcomeScaler, resolve_g_bounds

_FOLDS = Folds(np.repeat(np.arange(3), 4), 3)
_SCALER = OutcomeScaler(0.0, 1.0)


def _data() -> CausalData:
    return CausalData.from_arrays(
        np.array([0, 0, 1, 1, 1, 0] * 2),
        np.array([0, 1] * 6),
        np.arange(_FOLDS.n)[:, None],
        weights=np.array([2] + [1] * 11, dtype=float),
    )


def _policy(data: CausalData, setting: GBounds = "auto") -> TreatmentPolicy:
    estimator = DRTMLE(g_bounds=setting)
    config = estimator._config(data, ("ate",), _SCALER, _FOLDS)
    policy = resolve_treatment_policy(
        data, config, setting=estimator.g_bounds, route="complete", guard=estimator.guard
    )
    assert policy is not None
    return policy


def _binary(first: float) -> Propensity:
    p = np.array([first, 0.9, 0.4, 0.5, 0.6, 0.7] + [0.5] * 6)
    return Propensity(np.column_stack([1.0 - p, p]), (0.0, 1.0))


def _raw(p: Propensity) -> NuisanceEstimates:
    q = np.full(p.n, 0.5)
    return NuisanceEstimates(
        p, InitialFit(observed=q, arms=dict.fromkeys(p.arms, q)), _SCALER, _FOLDS
    )


def test_provenance_survives_identical_pairs() -> None:
    data = _data()
    pair = resolve_g_bounds("auto", data.effective_n)
    free = _policy(data)
    bounded = _policy(data, pair)
    assert free.n == bounded.n == data.effective_n != data.n
    assert free.version == bounded.version == 2
    assert free.update == bounded.update == "projected_logit_segment"
    assert free.automatic and free.rule == "free" and free.treatment_bounds is None
    assert free.working_bounds == (0, 1)
    assert not bounded.automatic and bounded.rule == "constrained"
    assert bounded.working_bounds == bounded.setting == pair
    assert free.reduced_bounds == bounded.reduced_bounds == bounded.reference_bounds == pair
    raw = _raw(_binary(0.004))
    assert treatment_entry(data, raw, free).nuisance.propensity.values[0, 1] == 0.004
    assert treatment_entry(data, raw, bounded).nuisance.propensity.values[0, 1] == pair[0]
    assert raw.propensity.values[0, 1] == 0.004


def test_scope_checks_route_guard_and_treatment_kind_before_resolution() -> None:
    data = _data()
    config = DRTMLE()._config(data, ("ate",), _SCALER, _FOLDS)
    for route, guard in (
        ("complete", ()),
        ("complete", ("g",)),
        ("composite", ("Q",)),
        ("missing_outcome", ("g", "Q")),
    ):
        assert (
            resolve_treatment_policy(data, config, setting="auto", route=route, guard=guard) is None
        )
    assert (
        resolve_treatment_policy(
            replace(data, treatment_kind="continuous"),
            config,
            setting="auto",
            route="complete",
            guard=("Q",),
        )
        is None
    )


@pytest.mark.parametrize("marker", [KnownPropensity, TiltedPropensity])
def test_asymmetric_projection_preserves_raw_marker_and_audits_complement(marker) -> None:
    data = _data()
    p = _binary(0.004)
    p.values[2, 0] += 1e-11
    raw = _raw(marker(p.values, p.arms))
    entry = treatment_entry(data, raw, _policy(data, (0.1, 0.8)))
    working = entry.nuisance.propensity
    assert isinstance(working, marker)
    assert not np.shares_memory(working.values, raw.propensity.values)
    np.testing.assert_array_equal(working.values[:2, 1], [0.1, 0.8])
    np.testing.assert_array_equal(working.values[:, 0], 1 - working.values[:, 1])
    assert raw.propensity.values[2, 0] != working.values[2, 0]
    lo, hi = entry.audit
    assert lo.reconstructed == 1 and lo.changed == 3
    assert lo.projected == hi.projected == 2
    assert hi.projected_mass == pytest.approx(data.weights[:2].sum())
    assert hi.before == (0.004, 0.9) and hi.after == (0.1, 0.8)
    assert hi.lower_contacts == hi.upper_contacts == 1


def test_separate_indicators_are_never_renormalized() -> None:
    data = _data()
    raw = _raw(Propensity(np.tile([0.01, 0.24, 0.75], (data.n, 1)), (0.0, 1.0, 2.0)))
    entry = treatment_entry(data, raw, _policy(data, 0.1))
    np.testing.assert_array_equal(entry.nuisance.propensity.values[0], [0.1, 0.24, 0.75])


@pytest.mark.parametrize("first", [0.0, 1.0, 1e-13, 1 - 1e-13])
def test_estimated_endpoints_require_safe_explicit_projection(first: float) -> None:
    data = _data()
    raw = _raw(_binary(first))
    for setting in ("auto", 1e-14):
        with pytest.raises(TreatmentFailure, match="exclusion zone") as caught:
            treatment_entry(data, raw, _policy(data, setting))
        assert caught.value.detail["population"] == "production"
        assert caught.value.detail["row"] == 0
    entry = treatment_entry(data, raw, _policy(data, 0.01))
    assert entry.nuisance.propensity.values[0, 1] == np.clip(first, 0.01, 0.99)


@pytest.mark.parametrize("first", [np.nan, -0.1, 1.1])
def test_projection_cannot_rescue_invalid_raw_values(first: float) -> None:
    data = _data()
    with pytest.raises(TreatmentFailure, match="raw treatment"):
        treatment_entry(data, _raw(_binary(first)), _policy(data, 0.1))


def test_training_exclusion_and_evaluation_isolation() -> None:
    data = _data()
    policy = _policy(data)
    raw = _raw(_binary(0.4))
    outcomes = (raw.outcome,) * 3
    safe, bad = _binary(0.3), _binary(0.0)
    slabs = InnerDesigns(outcomes, (bad, safe, safe))
    companion = CompanionEstimates(data, outcomes, (safe, safe, bad), (4, 4, 4))
    with_carries = replace(raw, inner=slabs, companion=companion)
    entry = treatment_entry(data, with_carries, policy)
    assert entry.nuisance.inner is not None
    assert entry.nuisance.inner.propensity[0].values[0, 1] == 0.4
    assert slabs.propensity[0].values[0, 1] == 0.0
    np.testing.assert_array_equal(training_mask(data, _FOLDS, 0), [False] * 4 + [True] * 8)
    assert entry.nuisance.companion is None
    assert entry.evaluation_failure is not None
    assert entry.evaluation_failure.detail["population"] == "evaluation"
    assert entry.evaluation_failure.detail["fold"] == 2
    np.testing.assert_array_equal(entry.nuisance.propensity.values, raw.propensity.values)
    repaired = treatment_entry(data, with_carries, _policy(data, 0.1))
    assert repaired.nuisance.companion is not None
    assert repaired.nuisance.companion.propensity[2].values[0, 1] == 0.1
    assert companion.propensity[2].values[0, 1] == 0.0
    required = replace(slabs, propensity=(safe, bad, safe))
    with pytest.raises(TreatmentFailure) as caught:
        treatment_entry(data, replace(with_carries, inner=required), policy)
    assert caught.value.detail["population"] == "training"
    assert caught.value.detail["fold"] == 1


def test_numeric_rule_cannot_rescue_invalid_declaration() -> None:
    data = _data()
    p = _binary(0.0)
    raw = _raw(KnownPropensity(p.values, p.arms))
    with pytest.raises(TreatmentFailure, match="declared treatment"):
        treatment_entry(data, raw, _policy(data, 0.1))


def test_zero_weight_evaluation_rows_do_not_veto_production_or_other_predictions() -> None:
    data = _data()
    evaluation = replace(data, weights=np.array([0.0] + [1.0] * 11))
    raw = _raw(_binary(0.4))
    companion = CompanionEstimates(
        evaluation, (raw.outcome,) * 3, (_binary(np.nan),) * 3, (4, 4, 4)
    )
    result = treatment_entry(data, replace(raw, companion=companion), _policy(data))
    assert result.evaluation_failure is None
    assert result.nuisance.companion is not None
    for p in result.nuisance.companion.propensity:
        assert np.all(np.isfinite(p.values))
        np.testing.assert_array_equal(p.values[1:], raw.propensity.values[1:])
    assert result.audit[-1].count == 11 and result.audit[-1].mass == 11
