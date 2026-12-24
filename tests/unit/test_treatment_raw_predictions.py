"""Exercise the primary learner boundary before a numeric treatment projection."""

from typing import Any

import numpy as np
import pytest

from cleverly.data import CausalData
from cleverly.estimators import DRTMLE, _nuisance
from cleverly.fluctuation._treatment_fit import TreatmentFailure
from cleverly.learners.crossfit import Folds
from cleverly.utils.bounds import OutcomeScaler
from tests.conftest import linear_drtmle

_FOLDS = Folds(np.repeat(np.arange(3), 8), 3)
_SCALER = OutcomeScaler(0.0, 1.0)


def _data() -> CausalData:
    return CausalData.from_arrays(
        np.tile([0.1, 0.6, 0.7, 0.4], 6),
        np.tile([0, 1], 12),
        np.arange(24)[:, None],
    )


def _primary(data: CausalData, **options: Any) -> _nuisance.NuisanceEstimates:
    estimator = DRTMLE(
        **linear_drtmle(estimands=("ate",), n_folds=3, n_jobs=1, g_bounds=(0.1, 0.9), **options)
    )
    config = estimator._config(data, ("ate",), _SCALER, _FOLDS)
    return estimator._nuisances(data, _FOLDS, _SCALER, config, None)[0]


@pytest.mark.parametrize(
    ("call", "population"), [(1, "production"), (4, "training"), (5, "training")]
)
def test_unclipped_entry(monkeypatch, call, population) -> None:
    # The first three calls are primary. The next pair predicts both directions
    # of the same leave-two-out fit, including its required companion batch.
    count = 0

    def predict(model, matrix, classes):
        nonlocal count
        count += 1
        return np.tile([-0.25, 1.25] if count == call else [0.5, 0.5], (len(matrix), 1))

    monkeypatch.setattr(_nuisance, "predict_probabilities", predict)
    with pytest.raises(TreatmentFailure, match="raw treatment probability") as err:
        _primary(_data())
    assert err.value.detail["population"] == population
    assert err.value.detail["raw"] == -0.25


def test_invalid_evaluation_preserves_production(monkeypatch) -> None:
    data = _data()

    def predict(model, matrix, classes):
        return np.tile([-0.25, 1.25] if len(matrix) == data.n else [0.5, 0.5], (len(matrix), 1))

    monkeypatch.setattr(_nuisance, "predict_probabilities", predict)
    baseline = _primary(data, reduced_crossfit="pooled")
    result = _primary(data, reduced_crossfit="pooled", evaluation=data)
    assert result.companion is None
    assert result.reduced.evaluation_failure["population"] == "evaluation"
    assert result.reduced.evaluation_failure["raw"] == -0.25
    np.testing.assert_array_equal(result.propensity.values, baseline.propensity.values)
    np.testing.assert_array_equal(result.reduced.qr, baseline.reduced.qr)


def test_unguarded_preserves_existing_clip(monkeypatch) -> None:
    def predict(model, matrix, classes):
        return np.tile([-0.25, 1.25], (len(matrix), 1))

    monkeypatch.setattr(_nuisance, "predict_probabilities", predict)
    result = _primary(_data(), guard=())
    np.testing.assert_array_equal(result.propensity.values, np.tile([0.0, 1.0], (24, 1)))
