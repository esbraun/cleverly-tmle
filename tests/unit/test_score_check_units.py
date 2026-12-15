"""The score check reads every solver score in the outcome's own units (X178-F3).

The fluctuation solves its equation on the outcome rescaled to [0, 1], and the check's bar,
``tolerance * se / sqrt(n)``, is in the outcome's units. A row compares the score times the
span. Rescaling the outcome by ``c`` then scales each row's score and bar alike, so the verdict
does not depend on the outcome's units.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import (
    ATE,
    CausalStudy,
    CrossFitting,
    ModelSpec,
    PointTreatment,
    Runtime,
    Targeting,
    TMLEMethod,
)
from cleverly.datasets import make_binary_outcome, make_linear_ate


def _fit(scale: float, *, max_iter: int = 1, binary: bool = False) -> Any:
    """A one-step fit (one Newton step) whose rescaled score is small but not zero."""
    if binary:
        frame, _ = make_binary_outcome(n=800, seed=3)
    else:
        frame, _ = make_linear_ate(n=2000, seed=3)
        frame = frame.copy()
        frame["Y"] = frame["Y"] * scale
    outcome = LogisticRegression(max_iter=1000) if binary else LinearRegression()
    method = TMLEMethod(
        models=ModelSpec(
            outcome_learner=outcome, treatment_learner=LogisticRegression(max_iter=1000)
        ),
        cross_fitting=CrossFitting(enabled=False),
        runtime=Runtime(random_state=0),
        targeting=Targeting(algorithm="one_step", max_iter=max_iter, step_size=0.001),
    )
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalStudy(frame, design=design).identify(ATE()).estimate(method=method)


def _fluctuation_rows(result: Any) -> list[Any]:
    rows = result.diagnostics.score_equations().rows
    return [row for row in rows if row.kind == "fluctuation"]


@pytest.fixture(scope="module")
def ladder() -> dict[float, Any]:
    return {scale: _fit(scale) for scale in (1e-5, 1.0, 1e5)}


def test_a_fluctuation_row_scales_with_the_outcome(ladder: dict[float, Any]) -> None:
    base = _fluctuation_rows(ladder[1.0])
    assert base and all(row.score > 0 for row in base)
    for scale, result in ladder.items():
        rows = _fluctuation_rows(result)
        for row, reference in zip(rows, base, strict=True):
            assert row.score == pytest.approx(reference.score * scale, rel=1e-4)
            assert row.threshold == pytest.approx(reference.threshold * scale, rel=1e-4)
            assert row.passed == reference.passed


def test_a_solved_fit_with_a_tiny_outcome_passes_every_battery(ladder: dict[float, Any]) -> None:
    """The audit's false failure: span 1.4e-4 read ``equations solved: failed`` before."""
    result = ladder[1e-5]
    assert result.diagnostics.score_equations().passed
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        validation = result.validate()
        combined = result.assess()
    assert validation["score_equations"].status.value == "passed"
    assert combined.validation["score_equations"].status.value == "passed"


def test_an_unsolved_score_with_a_large_outcome_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loose direction, as a deliberate mutation: at span 1.4e6 a rescaled score of twice
    the bar over the span is twice the bar in the outcome's units, and must fail. Before the
    fix the rescaled score itself was compared, about 1e-6 of the bar, and passed."""
    from cleverly.fluctuation.iterative import Fluctuation

    result = _fit(1e5)  # its own fit: the mutated answer must not reach a shared fixture
    span = result.repeats[0].nuisance.scaler.range
    bar = _fluctuation_rows(result)[0].threshold
    monkeypatch.setattr(Fluctuation, "score_norm", property(lambda self: 2.0 * bar / span))
    result.assessment_cache.clear()
    rows = _fluctuation_rows(result)
    assert rows and not any(row.passed for row in rows)
    assert all(row.score == pytest.approx(2.0 * bar) for row in rows)


def test_a_binary_outcome_reads_its_rescaled_score_unchanged() -> None:
    """Control: a binary outcome's span is one, so its rows are the solver's own scores."""
    result = _fit(1.0, binary=True)
    span = result.repeats[0].nuisance.scaler.range
    assert span == 1.0
    for row, fluctuation in zip(
        _fluctuation_rows(result), result.repeats[0].fluctuations.values(), strict=False
    ):
        assert row.score == float(np.float64(fluctuation.score_norm))


@pytest.fixture(scope="module")
def drtmle_far_from_one() -> Any:
    """A continuous DR-TMLE fit at an outcome span near 1.4e4, with mechanism and reduced rows."""
    from cleverly import Targeting
    from cleverly.methods import DRTMLEMethod

    frame, _ = make_linear_ate(n=500, seed=3)
    frame = frame.copy()
    frame["Y"] = frame["Y"] * 1e3
    bounds = (float(frame["Y"].min()) - 1e3, float(frame["Y"].max()) + 1e3)
    method = DRTMLEMethod(
        targeting=Targeting(q_bounds=bounds),
        reduced_outcome_learner=LinearRegression(),
        reduced_mechanism_residual_learner=LinearRegression(),
    )
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(
                method=method,
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(),
                random_state=0,
            )
        )


def test_every_drtmle_row_reads_its_record_times_the_span(drtmle_far_from_one: Any) -> None:
    """The exact identity for the fluctuation, mechanism and reduced rows (review R13).

    Each record's score is nonzero, so a row that dropped the span would read a number the span
    times too small, and this identity is the deliberate-mutation control for every row kind.
    """
    result = drtmle_far_from_one
    rows = {row.name: row for row in result.diagnostics.score_equations().rows}
    repeat = result.repeats[0]
    span = repeat.nuisance.scaler.range
    assert span > 1e3
    checked = set()
    for group, fluctuation in repeat.fluctuations.items():
        records = {
            group: (np.abs(fluctuation.score), np.abs(fluctuation.score_initial)),
            f"{group} (mechanism)": None
            if fluctuation.mechanism is None
            else (np.abs(fluctuation.mechanism.score), np.abs(fluctuation.mechanism.score_initial)),
            f"{group} (reduced)": None
            if fluctuation.reduction is None
            else (np.abs(fluctuation.reduction.score), np.abs(fluctuation.reduction.score_initial)),
        }
        for name, record in records.items():
            if record is None or not record[0].size:
                continue
            score, initial = (float(np.max(part)) for part in record)
            assert score > 0
            assert rows[name].score == pytest.approx(score * span, rel=1e-12)
            assert rows[name].score_initial == pytest.approx(initial * span, rel=1e-12)
            checked.add(name.split(" ")[-1])
    assert {"(mechanism)", "(reduced)"} <= checked
