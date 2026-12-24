"""Guarded fixed-g and missing-data checks before consuming predictions."""

from dataclasses import replace

import numpy as np
import pytest

from cleverly.data import CausalData
from cleverly.estimators import DRTMLE, _nuisance, reduced
from cleverly.estimators._dr_entry import check_reductions
from cleverly.fluctuation._treatment_fit import TreatmentFailure
from cleverly.learners.crossfit import Folds
from cleverly.utils.bounds import OutcomeScaler
from tests.conftest import linear_drtmle
from tests.unit.test_treatment_isolation import _BatchMean, _fixture
from tests.unit.test_treatment_raw_predictions import _data, _primary


def _missing(randomized):
    data = CausalData.from_arrays(
        np.tile([0.1, 0.6, 0.7, 0.4], 6),
        np.tile([0, 1], 12),
        np.arange(24)[:, None],
        delta=np.tile([1, 1, 0, 0], 6),
    )
    estimator = DRTMLE(
        **linear_drtmle(
            estimands=("ate",),
            cross_fit=False,
            randomized=randomized,
            n_jobs=1,
            g_bounds=(0.1, 0.9),
        )
    )
    folds = Folds.single(data.n)
    scaler = OutcomeScaler(0.0, 1.0)
    config = estimator._config(data, ("ate",), scaler, folds)
    return estimator._nuisances(data, folds, scaler, config, None)[0]


@pytest.mark.parametrize("randomized", [False, True])
def test_bad_observation_stops_before_any_reduction(monkeypatch, randomized):
    predict = _nuisance.predict_mean

    def invalid(model, matrix, task):
        if task == "classification":
            return np.full(len(matrix), 1.125)
        return predict(model, matrix, task)

    def unreachable(*args, **kwargs):
        pytest.fail("fitted a reduction on a clipped invalid probability")

    monkeypatch.setattr(_nuisance, "predict_mean", invalid)
    monkeypatch.setattr(reduced, "_reduced_column", unreachable)
    with pytest.raises(TreatmentFailure) as err:
        _missing(randomized)
    detail = err.value.detail
    assert detail["route"] == ("randomized_missing" if randomized else "composite")
    assert detail["component"] == "observation"
    assert detail["raw"] == 1.125 and detail["stage"] == "entry"


@pytest.mark.parametrize("randomized", [False, True])
def test_reduced_probability_checked_before_clip(monkeypatch, randomized):
    original = reduced._reduced_column

    def invalid(*args, **kwargs):
        if kwargs["task"] == "classification":
            assert kwargs["clip"] is None
            return np.full(kwargs["data"].n, -0.125), None
        return original(*args, **kwargs)

    monkeypatch.setattr(reduced, "_reduced_column", invalid)
    with pytest.raises(TreatmentFailure) as err:
        _missing(randomized)
    detail = err.value.detail
    assert detail["family"] == ("gamma_a" if randomized else "gr1")
    assert detail["arm"] == 0 and detail["raw"] == -0.125


@pytest.mark.parametrize("evaluate", [False, True])
def test_fixed_g_keeps_held_out_rows_out_of_training_batches(evaluate):
    for value in (0.2, 0.8):
        data, nuisance, policy = _fixture(value, evaluate=evaluate)
        production, _, companions, slabs = reduced.fit_reduced(
            data,
            nuisance,
            regression_learner=_BatchMean(),
            classification_learner=_BatchMean(),
            mechanism_residual_learner=_BatchMean(),
            g_bounds=policy.reduced_bounds,
            crossfit="foldwise",
            companion=nuisance.companion,
            safety_route="complete_g",
        )
        assert production.treatment_policy is None and bool(companions) == evaluate
        expected = np.zeros(12)
        expected[4:11] = (4 * 0.25 + 3 * 0.375) / 7
        np.testing.assert_array_equal(slabs[0].qr[:, 1], expected)


@pytest.mark.parametrize("crossfit", ["pooled", "foldwise"])
def test_fixed_g_primary_evaluation_failure_does_not_enter_reductions(monkeypatch, crossfit):
    data = _data()

    def predict(model, matrix, classes):
        p = -0.25 if len(matrix) == data.n else 0.5
        return np.tile([p, 1 - p], (len(matrix), 1))

    monkeypatch.setattr(_nuisance, "predict_probabilities", predict)
    control = _primary(data, guard=("g",), reduced_crossfit=crossfit)
    actual = _primary(data, guard=("g",), evaluation=data, reduced_crossfit=crossfit)
    assert actual.companion is None and actual.reduced.treatment_policy is None
    detail = actual.reduced.evaluation_failure
    assert detail["population"] == "evaluation" and detail["raw"] == -0.25
    np.testing.assert_array_equal(actual.reduced.gr2, control.reduced.gr2)


def test_fixed_g_refit_checks_only_required_predictions_and_keeps_training_priority():
    data = _data()
    nuisance = _primary(data, evaluation=data, guard=("g",))
    slabs = nuisance.inner.reduced
    evaluated = nuisance.companion.reduced

    def check():
        return check_reductions(
            data,
            nuisance,
            nuisance.reduced,
            evaluated,
            slabs,
            route="complete_g",
            guard=("g",),
            stage="refit",
            bounds=(0.1, 0.9),
            nuisance_bound=0.1,
        )

    slabs[0].gr1[0, 0] = 2.0
    assert check() is None
    evaluated[1].gr1[0, 0] = 2.0
    detail = check()
    assert detail["population"] == "evaluation" and detail["fold"] == 1
    slabs[0].gr1[8, 1] = 2.0
    with pytest.raises(TreatmentFailure) as err:
        check()
    assert err.value.detail["population"] == "training"
    assert err.value.detail["row"] == 8 and err.value.detail["arm"] == 1


def test_randomized_refit_rejects_nonfinite_signed_prediction():
    result = _missing(True)
    fresh = replace(result.reduced, r_m=result.reduced.r_m.copy())
    fresh.r_m[1, 0] = np.inf
    with pytest.raises(TreatmentFailure) as err:
        check_reductions(
            _data(),
            result,
            fresh,
            (),
            (),
            route="randomized_missing",
            guard=("Q", "g"),
            stage="refit",
            bounds=(0.1, 0.9),
            nuisance_bound=0.1,
        )
    assert err.value.detail["family"] == "r_m" and err.value.detail["row"] == 1


@pytest.mark.parametrize("guard", [("g",), ("Q",)])
@pytest.mark.parametrize("by_arm", [False, True])
def test_infinite_primary_outcome_cannot_be_clipped_to_one(monkeypatch, guard, by_arm):
    def invalid(model, matrix, task):
        return np.full(len(matrix), np.inf)

    monkeypatch.setattr(_nuisance, "predict_mean", invalid)
    with pytest.raises(TreatmentFailure) as err:
        _primary(_data(), guard=guard, outcome_by_arm=by_arm)
    assert err.value.detail["family"] == "Q"
    assert err.value.detail["component"] == "outcome"
    assert err.value.detail["raw"] == np.inf
