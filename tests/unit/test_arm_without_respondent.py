"""A missing-outcome fit that reads an arm with no observed outcome is refused (X152-F4).

With outcomes missing at random given ``(A, W)``, every point-treatment route reads
``E(Y | A = a, W, Delta = 1)`` and ``1 / P(Delta = 1 | A = a, W)`` at each arm it reports, and
the natural-course mean, PAR and PAF read every arm a row takes. When no positive-weight row in
arm ``a`` has an observed outcome, neither is identified: the outcome regression extrapolates to
``a`` from the other arms and the response probability there is zero. Before X152-F4 the
in-sample ATE, PAR and natural-course mean, and the cross-fitted natural-course mean, ran on such
a sample with only a positivity warning and read ``supported``.

Every refusal here runs before any learner, which :class:`NeverFit` enforces. The controls show
what the refusal leaves alone: one respondent in the arm, and a target that does not read the
empty arm. A deliberate-mutation control removes the refusal and requires the witness to run.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly.datasets import make_missing_outcome_binary
from cleverly.estimators import TMLE
from cleverly.exceptions import DataError
from tests.unit._natural_course_support import NeverFit, never_fit_learners

COVARIATES = ("W1", "W2", "W3")


def _frame(respondents_in_arm_0: int = 0) -> pd.DataFrame:
    """A binary MAR frame whose arm-0 rows keep ``respondents_in_arm_0`` observed outcomes."""
    frame, _ = make_missing_outcome_binary(n=400, seed=4)
    arm_0 = np.flatnonzero(frame["A"].to_numpy() == 0)
    observed_first = arm_0[np.argsort(frame["Delta"].to_numpy()[arm_0] == 0, kind="stable")]
    hidden = observed_first[respondents_in_arm_0:]
    frame.loc[frame.index[hidden], "Delta"] = 0
    frame.loc[frame.index[hidden], "Y"] = np.nan
    return frame


def _fit(
    frame: pd.DataFrame,
    estimands: tuple[str, ...],
    cross_fit: bool,
    fit_kwargs: dict[str, Any] | None = None,
    **learners: Any,
) -> Any:
    roles = learners or {
        "outcome_learner": LogisticRegression(),
        "treatment_learner": LogisticRegression(),
        "missingness_learner": LogisticRegression(),
    }
    return (
        TMLE(**roles, cross_fit=cross_fit, estimands=estimands, simultaneous=False, random_state=0)
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            delta="Delta",
            **{"covariates": COVARIATES, **(fit_kwargs or {})},
        )
        .single()
    )


@pytest.mark.parametrize("cross_fit", [False, True], ids=["in-sample", "cross-fitted"])
@pytest.mark.parametrize("estimands", [("ey_obs",), ("par",), ("paf",), ("ate",), ("ey0",)])
def test_an_arm_without_a_respondent_refuses_before_any_learner(
    estimands: tuple[str, ...], cross_fit: bool
) -> None:
    learners = never_fit_learners()
    del learners["intermediate_learner"]
    with pytest.raises(DataError) as caught:
        _fit(_frame(), estimands, cross_fit, **learners)
    message = str(caught.value)
    assert "the fit reads E(Y | A = 0, W) among respondents" in message
    assert "none with an observed outcome" in message
    # The fold preflights would name an in-sample fit, which this sample cannot use.
    assert "cross_fit=False" not in message
    assert NeverFit.calls == 0


def test_a_target_that_does_not_read_the_empty_arm_still_fits() -> None:
    """``ey1`` reads arm 1 alone, so an arm 0 without respondents leaves it identified."""
    result = _fit(_frame(), ("ey1",), cross_fit=False)
    assert np.isfinite(result["ey1"].psi)


@pytest.mark.filterwarnings("ignore::cleverly.exceptions.PositivityWarning")
def test_one_respondent_in_the_arm_is_not_refused() -> None:
    """The refusal is the identification failure, not a small-cell rule."""
    result = _fit(_frame(respondents_in_arm_0=1), ("ate",), cross_fit=False)
    assert np.isfinite(result["ate"].psi)


@pytest.mark.filterwarnings("ignore::cleverly.exceptions.PositivityWarning")
def test_mutation_without_the_refusal_the_witness_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the refusal: the in-sample ATE then returns a number for an unidentified arm."""
    monkeypatch.setattr(TMLE, "_refuse_arm_without_respondent", lambda self, data, estimands: None)
    result = _fit(_frame(), ("ate",), cross_fit=False)
    assert np.isfinite(result["ate"].psi)


def _stratified_frame() -> pd.DataFrame:
    """Arm 0 keeps its respondents in stratum 1 and loses them in stratum 0."""
    frame, _ = make_missing_outcome_binary(n=400, seed=4)
    frame["S"] = (np.arange(len(frame)) % 2).astype(float)
    hidden = (frame["A"] == 0) & (frame["S"] == 0)
    frame.loc[hidden, "Delta"] = 0
    frame.loc[hidden, "Y"] = np.nan
    return frame


@pytest.mark.parametrize("estimands", [("ate",), ("ey_obs",)])
def test_a_stratum_whose_arm_has_no_respondent_refuses(estimands: tuple[str, ...]) -> None:
    """The stratum estimate reads arm 0 inside stratum 0, where no outcome is observed."""
    learners = never_fit_learners()
    del learners["intermediate_learner"]
    with pytest.raises(DataError) as caught:
        _fit(
            _stratified_frame(),
            estimands,
            False,
            {"strata": ["S"], "covariates": (*COVARIATES, "S")},
            **learners,
        )
    message = str(caught.value)
    assert "baseline stratum" in message
    assert "none with an observed outcome" in message
    assert NeverFit.calls == 0


def test_an_arm_whose_rows_all_have_zero_weight_is_not_read() -> None:
    """With zero weight on every arm-0 row, the weighted population has no arm 0 to read."""
    frame = _frame()
    frame["w"] = np.where(frame["A"] == 0, 0.0, 1.0)
    result = _fit(frame, ("ey_obs",), False, {"weights": "w"})
    assert np.isfinite(result["ey_obs"].psi)


def test_zero_weight_respondents_do_not_identify_an_arm() -> None:
    """Respondents at weight zero carry no information about the weighted arm."""
    frame, _ = make_missing_outcome_binary(n=400, seed=4)
    frame["w"] = np.where((frame["A"] == 0) & (frame["Delta"] == 1), 0.0, 1.0)
    learners = never_fit_learners()
    del learners["intermediate_learner"]
    with pytest.raises(DataError, match="none with an observed outcome"):
        _fit(frame, ("ate",), False, {"weights": "w"}, **learners)
    assert NeverFit.calls == 0


@pytest.mark.parametrize("target", ["ey1", "regime"])
def test_a_stratified_target_that_does_not_read_the_empty_arm_fits(target: str) -> None:
    """Inside each stratum ``ey1`` and an always-treat regime read arm 1 alone, as in the sample."""
    from cleverly.interventions import Static

    kwargs: dict[str, Any] = (
        {"estimands": ("ey_regime",), "interventions": [Static(1, name="always")]}
        if target == "regime"
        else {"estimands": ("ey1",)}
    )
    result = (
        TMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            missingness_learner=LogisticRegression(),
            cross_fit=False,
            simultaneous=False,
            random_state=0,
            **kwargs,
        )
        .fit(
            _stratified_frame(),
            outcome="Y",
            treatment="A",
            delta="Delta",
            covariates=(*COVARIATES, "S"),
            strata=["S"],
        )
        .single()
    )
    assert all(np.isfinite(estimate.psi) for estimate in result.estimates.values())
