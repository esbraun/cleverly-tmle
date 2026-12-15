"""Weights with almost no effective sample, and non-string column names (X163-F5, X163-F2)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.data import CausalData
from cleverly.data.weighting import MIN_EFFECTIVE_SAMPLE_SIZE, refuse_if_degenerate
from cleverly.datasets import make_longitudinal
from cleverly.exceptions import DataError
from cleverly.longitudinal import LTMLE, LongitudinalData

SPEC = {"outcome": "Y", "treatment": ["A1", "A2"], "censoring": ["C1", "C2"]}


def _dominated(n: int, seed: int = 0) -> np.ndarray:
    weights = np.random.default_rng(seed).uniform(0.5, 1.5, n)
    weights[0] = 1e6
    return weights


def test_the_floor_is_three_effective_units() -> None:
    assert MIN_EFFECTIVE_SAMPLE_SIZE == 3.0
    refuse_if_degenerate(np.ones(3), "w")  # exactly three: allowed
    with pytest.raises(DataError, match=r"effective sample size of 2\.00 of 2 rows"):
        refuse_if_degenerate(np.ones(2), "w")


def test_a_longitudinal_fit_refuses_one_dominant_weight() -> None:
    """The F5 law: one weight of 1e6 among 2,000 units used to report an SE near zero."""
    frame, _ = make_longitudinal(n=2000, seed=1)
    frame["wt"] = _dominated(len(frame))
    with pytest.raises(DataError, match=r"the weights \(wt\) leave an effective sample size"):
        LTMLE(
            {"always": 1, "never": 0},
            reference="never",
            outcome_learner=LogisticRegression(max_iter=1000),
            pseudo_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            censoring_learner=LogisticRegression(max_iter=1000),
        ).fit(frame, baseline=["W1", "W2"], time_varying=[[], ["L2"]], weights="wt", **SPEC)


def test_concentrated_weights_above_the_floor_still_fit_with_the_warning() -> None:
    frame, _ = make_longitudinal(n=600, seed=1)
    weights = np.ones(len(frame))
    weights[:10] = 60.0  # Kish about 22: concentrated, not degenerate
    frame["wt"] = weights
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data = LongitudinalData.from_frame(
            frame, baseline=["W1", "W2"], time_varying=[[], ["L2"]], weights="wt", **SPEC
        )
    assert data.effective_n > MIN_EFFECTIVE_SAMPLE_SIZE
    assert any("concentrated" in str(item.message) for item in caught)


def test_the_point_container_refuses_one_dominant_weight_by_name() -> None:
    """The point fit used to crash with a raw "g_bounds='auto' needs at least 3 observations"."""
    rng = np.random.default_rng(0)
    n = 500
    x = rng.normal(size=n)
    a = rng.binomial(1, 0.5, n)
    frame = pd.DataFrame({"Y": x + a + rng.normal(size=n), "A": a, "X": x, "w": _dominated(n)})
    with pytest.raises(DataError, match=r"the weights \(w\) leave an effective sample size"):
        CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=["X"], weights="w")


def test_a_non_string_column_name_is_refused_as_such() -> None:
    frame, _ = make_longitudinal(n=300, seed=1)
    frame = frame.rename(columns={"W1": 1})
    with pytest.raises(DataError, match=r"column\(s\) \[1\] are not named by strings") as caught:
        LongitudinalData.from_frame(frame, baseline=[1, "W2"], **SPEC)
    assert "frame.columns = [str(column)" in str(caught.value)
    with pytest.raises(DataError, match="columns not found in the frame: \\['W9'\\]"):
        LongitudinalData.from_frame(frame, baseline=["W9", "W2"], **SPEC)


def test_a_long_panel_refuses_a_non_string_column_name() -> None:
    rng = np.random.default_rng(0)
    long = pd.DataFrame(
        {
            "id": np.repeat(np.arange(50), 2),
            "t": np.tile([1, 2], 50),
            1: rng.normal(size=100),
            "A": rng.integers(0, 2, 100),
            "Y": rng.integers(0, 2, 100).astype(float),
        }
    )
    for declared in ([1], ["1"]):
        with pytest.raises(DataError, match=r"column\(s\) \[1\] are not named by strings"):
            LongitudinalData.from_long_panel(
                long, unit="id", time="t", treatment="A", baseline=declared, outcome="Y"
            )


def test_a_clash_and_a_missing_name_are_both_reported() -> None:
    frame, _ = make_longitudinal(n=300, seed=1)
    frame = frame.rename(columns={"W1": 1})
    with pytest.raises(DataError, match=r"\[1\] are not named .* no column \['W9'\]"):
        LongitudinalData.from_frame(frame, baseline=[1, "W9"], **SPEC)


def test_library_built_sampling_weights_are_refused_when_degenerate() -> None:
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=n)
    a = rng.binomial(1, 0.5, n)
    frame = pd.DataFrame({"Y": x + a + rng.normal(size=n), "A": a, "X": x})
    data = CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=["X"])
    with pytest.raises(DataError, match="effective sample size"):
        data.with_weights(_dominated(n), estimated=True)
    assert data.with_weights(np.ones(n) * 2.0, estimated=True).n == n
