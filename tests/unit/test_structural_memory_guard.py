"""The memory guard of ``StructuralNestedMean`` (X141 part 3).

The fit predicts its peak before any learner from the counts it fixes
(:mod:`cleverly.longitudinal._structural_memory`). The checks:

- the fit refuses below its prediction before any learner, admits above it, and the
  planned-fit preview reports the figure the fit checks;
- ``max_memory_bytes`` is validated, kept on the result's estimator and read by a refit;
- the counts read the node layout: blips, the pairs ``t <= j`` and the codings;
- the shipped constants are the linear program's fit of the committed records
  (``tests/diagnostics/x141_p3_memory/structural.jsonl``), every traced phase lies under its
  unmargined prediction, every resident-set peak under the margined one, every worker
  record's process tree under the margined prediction with its workers, and no prediction
  exceeds a peak by more than the stated factor;
- at ``n_jobs > 1`` the prediction adds one worker per started fold job, and the refusal offers
  ``n_jobs=1``;
- dropping a term breaks the bound (a witness that each fitted term carries a reading).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cleverly.datasets import make_longitudinal
from cleverly.exceptions import MethodConfigurationError
from cleverly.learners import GLM
from cleverly.longitudinal import StructuralNestedMean, structural
from cleverly.longitudinal import _structural_memory as guard
from cleverly.longitudinal._memory_guard import LongitudinalMemoryError
from tests.diagnostics.x141_p3_memory import structural_fit

RECORDS = Path(structural_fit.__file__).parent / "structural.jsonl"

COLUMNS = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
}


def _frame() -> Any:
    frame, _ = make_longitudinal(n=400, seed=0, censoring=False)
    return frame


def _estimator(**settings: Any) -> StructuralNestedMean:
    return StructuralNestedMean(
        {"always": 1, "never": 0},
        outcome_learner=GLM(family="binomial"),
        treatment_learner=GLM(family="binomial"),
        n_folds=5,
        random_state=0,
        **settings,
    )


def _note(plan: Any) -> str:
    (note,) = [text for text in plan.notes if "predicted to need" in text]
    return note


def _figure(text: str) -> int:
    return int(text.split("(")[1].split(" bytes")[0].replace(",", ""))


def test_the_fit_refuses_below_its_prediction_before_any_learner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_draw(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a learner was fitted")

    monkeypatch.setattr(StructuralNestedMean, "_fit_draw", no_draw)
    with pytest.raises(LongitudinalMemoryError) as caught:
        _estimator(max_memory_bytes=1).fit(_frame(), **COLUMNS)
    error = caught.value
    assert "No learner was fitted" in str(error)
    assert "max_memory_bytes" in str(error)
    assert error.budget == 1
    assert error.predicted > 1


def test_the_fit_admits_above_its_prediction_and_the_preview_reports_the_checked_figure() -> None:
    plan = _estimator()._planned_fits(_frame(), **COLUMNS)
    figure = _figure(_note(plan))
    with pytest.raises(LongitudinalMemoryError) as caught:
        _estimator(max_memory_bytes=figure - 1).fit(_frame(), **COLUMNS)
    assert caught.value.predicted == figure
    result = _estimator(max_memory_bytes=figure).fit(_frame(), **COLUMNS)
    assert result.estimator.max_memory_bytes == figure


def test_a_refit_reads_the_kept_budget() -> None:
    plan = _estimator()._planned_fits(_frame(), **COLUMNS)
    figure = _figure(_note(plan))
    result = _estimator(max_memory_bytes=figure).fit(_frame(), **COLUMNS)
    result.estimator.max_memory_bytes = 1
    with pytest.raises(LongitudinalMemoryError):
        result.estimator.fit(_frame(), **COLUMNS)


@pytest.mark.parametrize("value", [0, -5, True, 1.5, "1"])
def test_a_budget_that_is_not_a_positive_integer_is_refused(value: Any) -> None:
    with pytest.raises(MethodConfigurationError, match="max_memory_bytes"):
        _estimator(max_memory_bytes=value)


def test_the_counts_read_the_node_layout() -> None:
    from cleverly.longitudinal._blip_features import _parse_blip_features
    from cleverly.longitudinal.estimator import _SequentialEstimator

    prepared = _SequentialEstimator._prepare(
        _frame(),
        **COLUMNS,
        censoring=None,
        id=None,
        weights=None,
        weights_type="probability",
        weights_estimated=False,
        family="auto",
    )
    nodes = _parse_blip_features(prepared, {2: ["W1"]})
    counts = guard.structural_counts(
        prepared, nodes, folds=5, repeats=2, regimens=2, simultaneous=True, n_multiplier=1000
    )
    # Node 1 holds the intercept (one coefficient), node 2 the intercept and W1 (two).
    assert (counts.blips, counts.pairs, counts.codings, counts.features) == (3, 1 + 2 * 2, 2, 3)
    assert counts.width == max(prepared.history_width(t) for t in (1, 2))
    assert counts.panel > 0


def test_the_band_phase_drops_with_the_band_off() -> None:
    record = structural_fit.records(RECORDS)[0]
    on = structural_fit.counts(record)
    off = dataclasses.replace(on, simultaneous=False)
    assert guard.structural_prediction(off).band < guard.structural_prediction(on).band


def test_the_refusal_names_the_band_when_the_band_sets_the_peak() -> None:
    record = next(r for r in structural_fit.records(RECORDS) if r["cell"] == "centre-n20000")
    prediction = guard.structural_prediction(structural_fit.counts(record))
    assert prediction.band > prediction.draw
    error = guard.structural_refusal(prediction, 1, explicit=True)
    assert "simultaneous=False" in str(error.refusal.alternative)


# ------------------------------------------------------------------ the calibration


def test_the_shipped_constants_are_the_linear_program_of_the_records() -> None:
    rows = structural_fit.fitted(structural_fit.records(RECORDS))
    for phase, shipped in (("draw", guard.DRAW), ("band", guard.BAND)):
        fitted = structural_fit.fit_phase(structural_fit.readings(rows, phase), list(shipped))
        assert np.allclose(fitted, list(shipped.values()), rtol=1e-9, atol=1e-9), phase
    assert structural_fit.least_margin(rows, guard.DRAW, guard.BAND) == guard.STRUCTURAL_MARGIN
    assert structural_fit.least_share(rows) == guard.WORKER_SHARE
    assert structural_fit.measured_range(rows) == guard.STRUCTURAL_RANGE


def test_the_nuisance_regressions_hand_their_folds_n_jobs() -> None:
    """The worker term counts fold workers because each nuisance regression's cross-fit is
    handed ``n_jobs``; a change that runs them in this process again must drop the term."""
    source = Path(structural.__file__).read_text()
    regress = source[source.index("def _regress(") :]
    regress = regress[: regress.index("\ndef ")]
    assert "n_jobs=n_jobs," in regress


def test_the_workers_count_every_process_and_a_share_of_each_busy_fold() -> None:
    from cleverly.estimators._memory import HELPER_BYTES, WORKER_BYTES

    base = structural_fit.counts(structural_fit.records(RECORDS)[0])
    alone = guard.structural_prediction(dataclasses.replace(base, jobs=1))
    assert alone.workers == 0.0
    four = guard.structural_prediction(dataclasses.replace(base, jobs=4, folds=10))
    design = 8.0 * base.n * base.width
    assert four.workers == 4 * WORKER_BYTES + HELPER_BYTES + 4 * guard.WORKER_SHARE * design
    assert four.predicted == math.ceil(
        guard.STRUCTURAL_MARGIN * max(four.draw, four.band) + four.workers
    )
    # loky starts all n_jobs processes however few folds there are; at most one a fold is busy.
    eight = dataclasses.replace(base, jobs=8, folds=5)
    assert guard.started_workers(eight) == 8 and guard.busy_workers(eight) == 5
    # One fold runs in this process.
    single = dataclasses.replace(base, jobs=4, folds=1)
    assert guard.started_workers(single) == 1 and guard.worker_bytes(single) == 0.0
    error = str(guard.structural_refusal(four, 1, explicit=True))
    assert "n_jobs=1" in error
    assert "n_jobs=1" not in str(guard.structural_refusal(alone, 1, explicit=True))


def test_the_estimator_resolves_a_negative_n_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    """``n_jobs=-1`` starts one process a CPU; the counts carry the resolved number."""
    from joblib import effective_n_jobs

    seen: list[Any] = []
    predict = guard.structural_prediction

    def spy(counts: Any) -> Any:
        seen.append(counts)
        return predict(counts)

    monkeypatch.setattr(guard, "structural_prediction", spy)
    _estimator(n_jobs=-1)._planned_fits(_frame(), **COLUMNS)
    assert seen and seen[0].jobs == max(1, effective_n_jobs(-1))


def test_every_reading_is_covered_and_the_factor_holds() -> None:
    rows = structural_fit.records(RECORDS)
    for phase, constants in (("draw", guard.DRAW), ("band", guard.BAND)):
        for name, terms, peak in structural_fit.readings(rows, phase):
            predicted = sum(constants[k] * v for k, v in terms.items())
            assert predicted >= peak, name
    share = guard.WORKER_SHARE
    for record in rows:
        predicted = structural_fit.predicted(
            record, guard.DRAW, guard.BAND, guard.STRUCTURAL_MARGIN, share
        )
        assert predicted >= structural_fit.measured(record), record["cell"]
    assert sum(record["mode"] == "tree" for record in rows) >= 10
    worst = structural_fit.worst(rows, guard.DRAW, guard.BAND, guard.STRUCTURAL_MARGIN, share)
    assert math.ceil(worst * 4) / 4 == guard.STRUCTURAL_FACTOR


@pytest.mark.parametrize(
    ("phase", "term"),
    # The panel grows with the history columns, so the program gives it the weight of ``width`` too.
    [("draw", "panel"), ("draw", "stored"), ("band", "band"), ("band", "kept")],
)
def test_a_dropped_term_breaks_the_bound(phase: str, term: str) -> None:
    rows = structural_fit.records(RECORDS)
    constants = dict(guard.DRAW if phase == "draw" else guard.BAND)
    constants[term] = 0.0
    assert any(
        sum(constants[k] * v for k, v in terms.items()) < peak
        for _, terms, peak in structural_fit.readings(rows, phase)
    )


def test_the_guard_runs_after_the_refusals_and_before_the_first_draw() -> None:
    source = Path(structural.__file__).read_text()
    fit = source[source.index("    def fit(") : source.index("    def _template(")]
    assert fit.index("classify_structural_fit(") < fit.index("check_structural(")
    assert fit.index("check_structural(") < fit.index("self._fit_draw(")
