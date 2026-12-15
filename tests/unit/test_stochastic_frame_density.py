"""A point ``Stochastic`` density returned as a dataframe is read by its labels (X157-F2).

An array's columns are in arm-code order, and a permutation of them is silent. A dataframe
carries the labels, so its columns are matched to the treatment levels whatever their order,
and a frame whose columns are not exactly the levels is refused. Before the fix, the swapped
frame below gave 0.502 against the array's 0.565, and both read ``supported``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import cleverly as cv
from cleverly.exceptions import DataError
from cleverly.interventions import Stochastic


def _frame(labels: tuple[Any, Any] = (0, 1), n: int = 1_500, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    treated = rng.binomial(1, 1 / (1 + np.exp(-0.5 * w)))
    y = rng.binomial(1, 1 / (1 + np.exp(-(-0.3 + 0.8 * treated + 0.5 * w))))
    return pd.DataFrame({"W": w, "A": np.where(treated == 1, labels[1], labels[0]), "Y": y})


def _psi(frame: pd.DataFrame, density: Callable[[Any], Any]) -> float:
    study = cv.CausalStudy(
        frame, design=cv.PointTreatment(outcome="Y", treatment="A", adjustment=("W",))
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.estimate(
            cv.RegimeMean([Stochastic(density, "q", density_kind="known")]),
            cross_fit=False,
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            random_state=0,
        )
    return float(result.estimates["ey_regime[q]"].psi)


def _constant(columns: dict[Any, float]) -> Callable[[Any], pd.DataFrame]:
    return lambda covariates: pd.DataFrame(
        {label: np.full(len(covariates), p) for label, p in columns.items()}
    )


def test_a_frame_in_any_column_order_equals_the_array() -> None:
    frame = _frame()
    array = _psi(frame, lambda w: np.column_stack([np.full(len(w), 0.3), np.full(len(w), 0.7)]))
    assert _psi(frame, _constant({0: 0.3, 1: 0.7})) == pytest.approx(array, abs=1e-12)
    # The swap that the positional read got wrong.
    assert _psi(frame, _constant({1: 0.7, 0: 0.3})) == pytest.approx(array, abs=1e-12)


def test_a_frame_is_read_by_string_labels() -> None:
    frame = _frame(("no", "yes"))
    in_order = _psi(frame, _constant({"no": 0.3, "yes": 0.7}))
    assert _psi(frame, _constant({"yes": 0.7, "no": 0.3})) == pytest.approx(in_order, abs=1e-12)


def test_a_frame_is_read_by_bool_labels() -> None:
    frame = _frame((False, True))
    in_order = _psi(frame, _constant({False: 0.3, True: 0.7}))
    assert _psi(frame, _constant({True: 0.7, False: 0.3})) == pytest.approx(in_order, abs=1e-12)


def test_an_unlabelled_frame_on_string_levels_is_refused_with_the_remedy() -> None:
    # pd.DataFrame(array) has columns 0 and 1, which name no level of "no"/"yes".
    def unlabelled(covariates: Any) -> pd.DataFrame:
        n = len(covariates)
        return pd.DataFrame(np.column_stack([np.full(n, 0.3), np.full(n, 0.7)]))

    with pytest.raises(DataError, match="or return an array in that column order"):
        _psi(_frame(("no", "yes")), unlabelled)


@pytest.mark.parametrize("columns", [{"x": 0.3, "y": 0.7}, {0: 0.3, 1: 0.6, 2: 0.1}, {1: 1.0}])
def test_a_frame_without_exactly_the_levels_is_refused(columns: dict[Any, float]) -> None:
    with pytest.raises(
        DataError, match=r"must have exactly the levels.*or return an array in that column order"
    ):
        _psi(_frame(), _constant(columns))
