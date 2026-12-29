"""The Riesz stage-group fluctuation: its pre-solve guard and its failure routing (T-D8, T-CONV).

Before each solve, a column of the observed representer that is not finite, that is zero on
every residual row, or whose logistic score has no root inside the solver's clip
``[1 - a, a]`` raises :class:`~cleverly.exceptions.CleverlyError` naming the member, the stage
and the condition (T-D8). The clip matters: with ``Z = 1`` on every row where ``omega > 0`` and
no row where ``omega < 0``, the unclipped score at ``epsilon = +inf`` is exactly zero, a root at
infinity, while the clipped one is positive.

After the solve, the shipped classification of a solve that did not converge
(:func:`cleverly.fluctuation.iterative._classify`) routes it (T-CONV): ``singular_hessian``,
``nonfinite_step`` and ``separation_suspected`` raise, and ``bounds_pinned``,
``line_search_exhausted`` and ``max_iter_reached`` warn with the stage and the failure in the
text and withhold the interval under ``riesz_score_unsolved``. ``max_iter_reached`` and the
raising guard are produced by crafted stages; the other failures by a stubbed solver that
returns the shipped record with the failure the shipped classifier gives on crafted endpoints.
"""

from __future__ import annotations

import dataclasses
import warnings
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.exceptions import CapabilityError, CleverlyError, ConvergenceWarning
from cleverly.fluctuation import iterative
from cleverly.fluctuation.iterative import InitialFit, NewtonDetail
from cleverly.riesz import AnalyticRepresenter
from cleverly.riesz.targeting import (
    RAISED_FAILURES,
    UNSOLVED_FAILURES,
    StageName,
    check_direction,
)
from cleverly.utils.bounds import OutcomeFloor

ALPHA = 0.9995

#: The routes of plan section 2.6, written out so a moved failure fails here.
RAISED = ("singular_hessian", "nonfinite_step", "separation_suspected")
UNSOLVED = ("bounds_pinned", "line_search_exhausted", "max_iter_reached")


def _guard(columns: Any, outcome: Any, *, rows: Any = None, members: Any = None) -> None:
    columns = np.asarray(columns, dtype=float)
    columns = columns.reshape(-1, 1) if columns.ndim == 1 else columns
    n = columns.shape[0]
    check_direction(
        columns,
        np.asarray(outcome, dtype=float),
        np.ones(n),
        np.ones(n, dtype=bool) if rows is None else np.asarray(rows, dtype=bool),
        members=members or [f"m{index}" for index in range(columns.shape[1])],
        stage=StageName(0, 1),
        kind="logistic",
        floor=OutcomeFloor.fixed(ALPHA),
    )


def _unclipped_guard(omega: np.ndarray, z: np.ndarray) -> bool:
    """The guard on the unclipped limits ``Q* -> 1`` and ``Q* -> 0``: whether it raises.

    The deliberate mutation of T-D8. A score that reaches zero only at infinity counts as a
    root here, which is what the unclipped limits say and what the clipped solver cannot reach.
    """
    positive, negative = omega > 0, omega < 0
    upper = np.sum(omega[positive] * (z[positive] - 1.0)) + np.sum(omega[negative] * z[negative])
    lower = np.sum(omega[positive] * z[positive]) + np.sum(omega[negative] * (z[negative] - 1.0))
    return bool(upper > 0.0 or lower < 0.0)


# ------------------------------------------------------------------ T-D8: the guard


def test_a_solvable_column_passes() -> None:
    _guard([2.0, 0.0, 2.0, 0.0, 1.5], [1.0, 0.0, 0.0, 1.0, 1.0])


@pytest.mark.parametrize(
    ("column", "phrase"),
    [
        ([2.0, np.inf, 1.0, 0.0], "not finite on a residual row"),
        ([2.0, np.nan, 1.0, 0.0], "not finite on a residual row"),
        ([0.0, 0.0, 0.0, 0.0], "zero on every residual row"),
    ],
)
def test_a_degenerate_column_raises_naming_member_and_stage(column: Any, phrase: str) -> None:
    with pytest.raises(CleverlyError) as raised:
        _guard(column, [1.0, 0.0, 1.0, 0.0], members=["treated"])
    message = str(raised.value)
    assert phrase in message
    assert "member 'treated' at stage 0 (paper stage 1)" in message


def test_a_column_zero_on_the_residual_rows_alone_raises() -> None:
    """Support is read on ``R_j``: a column nonzero only off the residual rows has none."""
    with pytest.raises(CleverlyError, match="zero on every residual row"):
        _guard([0.0, 0.0, 3.0], [1.0, 0.0, 1.0], rows=[True, True, False])


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["positive", "negative"])
def test_a_rootless_score_raises_under_the_clipped_guard(sign: float) -> None:
    """``Z = 1`` on every row the column carries, and the column of one sign."""
    omega = sign * np.array([2.0, 0.0, 1.5, 0.0, 3.0])
    z = np.array([1.0, 0.0, 1.0, 1.0, 1.0])
    with pytest.raises(CleverlyError, match="no root inside the clip"):
        _guard(omega, z)
    # The mutation: the unclipped guard lets the same case through.
    assert not _unclipped_guard(omega, z)


def test_a_score_with_a_root_passes_both_guards() -> None:
    omega = np.array([2.0, 0.0, 1.5, -1.0, 3.0])
    z = np.array([1.0, 0.0, 0.0, 1.0, 1.0])
    _guard(omega, z)
    assert not _unclipped_guard(omega, z)


def test_the_rootless_check_reads_each_column_of_disjoint_members() -> None:
    columns = np.array([[2.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 2.0]])
    z = np.array([0.0, 1.0, 1.0, 1.0])
    with pytest.raises(CleverlyError) as raised:
        _guard(columns, z, members=["0", "1"])
    assert "member '1'" in str(raised.value)
    assert "member '0'" not in str(raised.value)


def test_a_constant_outcome_skips_the_rootless_check() -> None:
    """A constant target is solved at ``epsilon = 0`` by a constant fit, not by this check."""
    _guard([2.0, 0.0, 1.0], [1.0, 1.0, 1.0])


@cache
def _frame(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    w = rng.normal(size=n)
    a = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-0.5 * w))).astype(float)
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(0.3 * a + w + 0.8 * w**2 - 0.8)))).astype(
        float
    )
    return pd.DataFrame({"W": w, "A": a, "Y": y})


def _estimate(frame: pd.DataFrame, **kwargs: Any) -> Any:
    study = CausalStudy(frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",)))
    return study.identify(ATE()).estimate(
        method="riesz_tmle",
        representer=AnalyticRepresenter(),
        outcome_learner=LogisticRegression(max_iter=1000),
        treatment_learner=LogisticRegression(max_iter=1000),
        n_folds=4,
        random_state=0,
        **kwargs,
    )


def test_an_arm_whose_outcome_is_always_one_stops_the_fit() -> None:
    """The crafted rootless stage: ``Y = 1`` on every treated row."""
    frame = _frame().copy()
    frame.loc[frame["A"] == 1.0, "Y"] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(CleverlyError) as raised:
            _estimate(frame)
    message = str(raised.value)
    assert "member '1' at stage 0 (paper stage 1)" in message
    assert "no root inside the clip" in message


# ------------------------------------------------------------------ T-CONV: the routing


def test_the_routing_covers_the_shipped_classification() -> None:
    """Every value the shipped classifier returns, and no other, has a route."""
    assert (RAISED_FAILURES, UNSOLVED_FAILURES) == (RAISED, UNSOLVED)
    routed = set(RAISED) | set(UNSOLVED)
    assert {_classified(failure) for failure in routed} == routed
    assert routed <= set(iterative._FAILURE_TEXT)


def _classified(failure: str) -> str:
    """The failure the shipped classifier gives on an endpoint crafted to show it."""
    n = 10
    mask = np.ones(n, dtype=bool)
    middle = InitialFit(np.full(n, 0.5), {0.0: np.full(n, 0.5), 1.0: np.full(n, 0.5)})
    epsilon, current, detail, iterations = np.array([0.1, -0.1]), middle, NewtonDetail(), 3
    if failure in ("singular_hessian", "nonfinite_step", "line_search_exhausted"):
        detail = NewtonDetail(failure=failure)  # type: ignore[arg-type]
    elif failure == "separation_suspected":
        epsilon = np.array([40.0, 0.0])
    elif failure == "bounds_pinned":
        pinned = np.full(n, ALPHA)
        current = InitialFit(pinned, {0.0: pinned, 1.0: pinned})
    elif failure == "max_iter_reached":
        iterations = 20
    return str(
        iterative._classify(
            epsilon, current, detail, OutcomeFloor.fixed(ALPHA), iterations, 20, mask
        )
    )


def _stub(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """Make the solver return its own record, marked unconverged with ``failure``."""
    solve = iterative.solve_fluctuation

    def stubbed(*args: Any, **kwargs: Any) -> Any:
        record = solve(*args, **kwargs)
        return dataclasses.replace(record, converged=False, failure=failure)

    monkeypatch.setattr(iterative, "solve_fluctuation", stubbed)


@pytest.mark.parametrize("failure", RAISED)
def test_a_degenerate_failure_raises(failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch, _classified(failure))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(CleverlyError) as raised:
            _estimate(_frame())
    message = str(raised.value)
    assert f"failed with {failure}" in message
    assert "member '0' at stage 0 (paper stage 1)" in message
    assert iterative._FAILURE_TEXT[failure] in message


def _assert_unsolved(result: Any, failure: str, caught: list[warnings.WarningMessage]) -> None:
    texts = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
    assert any(
        f"stopped with {failure}" in text and "member '1' at stage 0 (paper stage 1)" in text
        for text in texts
    ), texts
    estimate = result["ate"]
    assert estimate.inference == "riesz_score_unsolved"
    assert np.isfinite(estimate.psi)
    with pytest.raises(CapabilityError):
        _ = estimate.ci
    assert result.stacks[0][0].fluctuation.failure == failure
    assert not result.stacks[0][0].fluctuation.converged


@pytest.mark.parametrize(
    "failure", [failure for failure in UNSOLVED if failure != "max_iter_reached"]
)
def test_a_solve_that_stopped_short_withholds_the_interval(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub(monkeypatch, _classified(failure))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _estimate(_frame())
    _assert_unsolved(result, failure, caught)


def test_an_iteration_cap_reached_withholds_the_interval() -> None:
    """The crafted stage: one Newton step at a tolerance it cannot reach."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _estimate(_frame(), max_iter=1, tol=1e-300)
    assert result.fluctuations["mean"].failure == "max_iter_reached"
    _assert_unsolved(result, "max_iter_reached", caught)


def test_a_converged_fit_keeps_its_interval() -> None:
    """The nonzero witness for T-CONV: the same fit without the stub keeps its interval."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _estimate(_frame())
    assert result.fluctuations["mean"].converged
    assert result["ate"].inference == "influence_curve"
    low, high = result["ate"].ci
    assert low < result["ate"].psi < high
