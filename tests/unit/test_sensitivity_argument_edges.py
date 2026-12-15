"""Argument edges of the sensitivity analyses that the X176 audit found (F5, F6, F8, F9, F10).

Each case was a raw error, a silent misreading or a partial answer on an input a caller is
likely to write.  The tests pin the documented answer: a real scalar is a grid of one, a
string is refused, a non-finite tilt is refused by name, an explicit request is never
answered in part, an undeclared choice is a ``CapabilityError``, a dose-response or a
mediation result is refused with the record its capability row declares, and the E-value of
a ratio at 0 or infinity is infinite.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CapabilityError
from cleverly.datasets import make_missing_outcome_binary
from cleverly.dose_response import DoseResponse
from cleverly.estimators import TMLE, DoseResponseTMLE
from cleverly.exceptions import RefusalReason
from cleverly.sensitivity import (
    evalue_from_rr,
    marginal_sensitivity_bounds,
    missingness_tilt,
)
from cleverly.sensitivity.evalue import _evalue_of_ratio
from cleverly.utils.grids import real_grid
from tests.unit._capability_sweep_support import fit_mediation_natural


@pytest.fixture(scope="module")
def missing_fit() -> Any:
    frame, _ = make_missing_outcome_binary(n=600, seed=82)
    learner = LogisticRegression(max_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(
                outcome_learner=learner,
                treatment_learner=learner,
                missingness_learner=learner,
                cross_fit=False,
                random_state=0,
                estimands=("ate", "ey1", "ey0"),
            )
            .fit(frame, outcome="Y", treatment="A", covariates=("W1", "W2", "W3"), delta="Delta")
            .single()
        )


class TestAGridArgument:
    """F5: every real scalar is one value; a string is not a sequence of numbers."""

    @pytest.mark.parametrize("value", [2, 2.0, np.int64(2), np.float32(2.0), np.array(2.0)])
    def test_a_real_scalar_is_one_value(self, value: Any) -> None:
        assert real_grid(value, "gamma") == (2.0,)

    def test_a_sequence_keeps_its_order(self) -> None:
        assert real_grid([1.5, np.int64(1)], "gamma") == (1.5, 1.0)

    @pytest.mark.parametrize("value", ["12", "1.5", b"12", np.array("1")])
    def test_a_string_is_refused_by_name(self, value: Any) -> None:
        with pytest.raises(TypeError, match="gamma must be a number"):
            real_grid(value, "gamma")

    @pytest.mark.parametrize(
        "value",
        [
            [np.nan],
            [1.0, np.inf],
            ["1"],
            [True],
            True,
            np.True_,
            np.array(True),
            [np.array("3")],
            np.array(2 + 0j),
            [],
        ],
    )
    def test_a_bad_value_is_refused_by_name(self, value: Any) -> None:
        with pytest.raises(ValueError, match="gamma"):
            real_grid(value, "gamma")

    def test_the_bound_reads_a_numpy_scalar(self, missing_fit: Any) -> None:
        frame = marginal_sensitivity_bounds(missing_fit, gamma=np.int64(2), estimand="ate")
        expected = marginal_sensitivity_bounds(missing_fit, gamma=2.0, estimand="ate")
        assert frame.rows == expected.rows

    def test_the_bound_refuses_a_string(self, missing_fit: Any) -> None:
        # ``tuple("12")`` used to bound at Gamma 1 and 2.
        with pytest.raises(TypeError, match="gamma must be a number"):
            marginal_sensitivity_bounds(missing_fit, gamma="12", estimand="ate")

    def test_the_tilt_reads_a_scalar(self, missing_fit: Any) -> None:
        one = missing_tilt_frame(missing_fit, 1.0)
        assert one.equals(missing_tilt_frame(missing_fit, [1.0]))

    def test_the_tilt_refuses_a_non_finite_value(self, missing_fit: Any) -> None:
        # It used to fail inside the targeted tilt's least squares.
        with pytest.raises(ValueError, match="every gamma must be finite"):
            missingness_tilt(missing_fit, gamma=(np.nan,), estimands=["ate"])


def missing_tilt_frame(result: Any, gamma: Any) -> pd.DataFrame:
    frame = missingness_tilt(result, gamma=gamma, estimands=["ate"]).to_frame()
    return pd.DataFrame(frame)


def test_an_explicit_request_is_never_answered_in_part(missing_fit: Any) -> None:
    """F8: a name the tilt cannot re-mix is refused beside one it can."""
    with pytest.raises(CapabilityError, match=r"\['nope'\] are not tiltable") as error:
        missingness_tilt(missing_fit, gamma=(0.0, 1.0), estimands=["ate", "nope"])
    assert error.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    # The nonzero witness: the tiltable name alone runs.
    assert len(missingness_tilt(missing_fit, gamma=(0.0, 1.0), estimands=["ate"]).to_frame()) == 2


def test_an_undeclared_choice_of_bound_is_a_capability_error() -> None:
    """F9: a fit reporting two boundable parameters and no ATE leaves a choice, which the
    sibling E-value also signals as ``invalid_declaration``."""
    frame, _ = make_missing_outcome_binary(n=600, seed=82)
    frame = frame.dropna(subset=["Y"]).drop(columns=["Delta"])
    learner = LogisticRegression(max_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = (
            TMLE(
                outcome_learner=learner,
                treatment_learner=learner,
                random_state=0,
                estimands=("ey1", "ey0"),
            )
            .fit(frame, outcome="Y", treatment="A", covariates=("W1", "W2", "W3"))
            .single()
        )
    with pytest.raises(CapabilityError, match="leaves a choice") as error:
        marginal_sensitivity_bounds(result, gamma=1.5)
    assert error.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    assert marginal_sensitivity_bounds(result, gamma=1.5, estimand="ey1").estimand == "ey1"


def _dose_response_fit() -> Any:
    rng = np.random.default_rng(7)
    a = rng.uniform(0.0, 4.0, 400)
    frame = pd.DataFrame({"A": a, "W0": rng.normal(size=a.size)})
    frame["Y"] = 0.5 * a + 0.3 * frame["W0"] + rng.normal(scale=0.3, size=a.size)
    curve = DoseResponse(doses=(1.0, 2.5), bandwidths=(0.6,), support=(0.5, 3.5))
    return DoseResponseTMLE(
        curve,
        outcome_learner=LinearRegression(),
        treatment_learner=DummyClassifier(strategy="prior"),
        n_folds=2,
        fluctuation="linear",
        q_bounds=(-5, 5),
        n_replicates=20,
        random_state=7,
    ).fit(frame, outcome="Y", treatment="A", covariates=["W0"])


@pytest.mark.parametrize("build", [_dose_response_fit, fit_mediation_natural])
def test_a_family_the_bounds_do_not_take_is_refused_by_its_row(build: Any) -> None:
    """F6: the free function raised ``AttributeError`` reading ``result.data``.  It now
    raises the record the capability row declares."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = build()
    row = result.sensitivity.capability("marginal_bounds")
    assert not row.available
    with pytest.raises(CapabilityError) as error:
        marginal_sensitivity_bounds(result, gamma=(1.0, 1.5))
    assert error.value.refusal == row.refusal
    assert error.value.refusal.reason is RefusalReason.IMPLEMENTATION_GAP


class TestTheEValueOfAnEdgeRatio:
    """F10: no finite confounder explains away a ratio of 0 or infinity."""

    @pytest.mark.parametrize("ratio", [0.0, np.inf])
    def test_an_infinite_effect_has_an_infinite_e_value(self, ratio: float) -> None:
        assert evalue_from_rr(ratio) == np.inf

    @pytest.mark.parametrize("ratio", [-1.0, np.nan])
    def test_a_value_that_is_not_a_ratio_is_refused(self, ratio: float) -> None:
        with pytest.raises(ValueError, match="risk_ratio must be a nonnegative number"):
            evalue_from_rr(ratio)

    def test_the_ordinary_values_are_unchanged(self) -> None:
        assert evalue_from_rr(1.0) == 1.0
        assert evalue_from_rr(2.0) == pytest.approx(2.0 + np.sqrt(2.0))
        assert evalue_from_rr(0.5) == pytest.approx(evalue_from_rr(2.0))

    def test_the_estimate_path_agrees_at_the_edges(self) -> None:
        """The E-value of a fit's own ratio reads the same edges, and reports ``nan``
        rather than raising for a ratio it could not form."""
        assert _evalue_of_ratio(0.0) == np.inf
        assert _evalue_of_ratio(np.inf) == np.inf
        assert np.isnan(_evalue_of_ratio(np.nan))
        assert _evalue_of_ratio(2.0) == evalue_from_rr(2.0)
