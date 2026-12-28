"""``SurvivalCTMLE``'s memory guard (X169-F2).

Before X169-F2 the collaborative survival fit ran no memory guard and refused
``max_memory_bytes=``. It now predicts the peak of its call from its own model (the initial
hazard fit, the positions the selection keeps, the blocked censoring fits) before any learner.
These tests hold:

- the installed constants against the calibration records, and against the later peaks of the
  same fits: every margined prediction covers its peak and reads
  at most :data:`SELECTION_FACTOR` times it;
- a nonzero witness for every term of the prediction;
- refusal at half the prediction and admission at twice it at the R0 size (100,000 units,
  20 nodes, 100 covariates), through the preview, with no learner fitted;
- refusal before any learner below the prediction, and the same result as an unguarded fit
  above it;
- the refusal's wording: the largest part and the levers;
- a traced fit within the factor of its prediction.
"""

from __future__ import annotations

import gc
import tracemalloc
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from cleverly.learners.glm import GLM
from cleverly.longitudinal import LongitudinalData, SurvivalCTMLE, _memory_guard
from cleverly.longitudinal import collaborative as module
from cleverly.longitudinal._memory_guard import (
    MARGIN,
    SELECTION,
    SELECTION_FACTOR,
    SELECTION_RANGE,
    LongitudinalMemoryError,
    SelectionPrediction,
    selection_prediction,
)
from cleverly.utils import memory as memory_module

ARMS = {"a1": 1, "a0": 0}

#: Whole-fit peaks above the start of the fit, from the X169-F2 calibration
#: (``tests/diagnostics/x169_f2_memory/``): ``discrete_survival`` of the audit harness with a
#: binomial GLM outcome learner and one worker; ``tracemalloc`` peaks (``p07``) and resident-set
#: peaks (``p06``, ``p08``).  Fields: units, nodes, covariate columns, arms, horizons, outer
#: folds, pooled, stacked censoring rows, peak bytes, kind.  ``fit.py`` refits ``SELECTION``.
RECORDS: tuple[tuple[int, int, int, int, int, int, bool, int, int, str], ...] = (
    (8_000, 20, 7, 2, 1, 1, False, 89_834, 196_000_000, "rss"),
    (8_000, 20, 7, 2, 2, 1, False, 89_834, 242_900_000, "rss"),
    (30_000, 20, 7, 2, 1, 1, False, 333_904, 710_600_000, "rss"),
    (8_000, 20, 20, 2, 1, 1, False, 89_617, 206_700_000, "rss"),
    (2_000, 20, 20, 2, 1, 1, False, 22_417, 54_700_000, "traced"),
    (2_000, 20, 7, 2, 1, 1, True, 22_209, 40_600_000, "traced"),
    (2_000, 20, 7, 2, 1, 2, False, 22_209, 40_600_000, "traced"),
    (4_000, 20, 7, 2, 1, 1, False, 44_976, 88_700_000, "traced"),
    (2_000, 20, 20, 1, 1, 1, False, 22_417, 44_100_000, "traced"),
    (4_000, 20, 7, 2, 1, 1, True, 44_976, 88_700_000, "traced"),
    (2_000, 20, 20, 2, 2, 1, False, 22_417, 72_400_000, "traced"),
    (2_000, 20, 20, 2, 1, 1, True, 22_417, 54_700_000, "traced"),
    # p08: other node counts, every horizon (the default), and selection settings.
    (2_000, 20, 7, 2, 20, 1, False, 22_209, 283_200_000, "rss"),  # horizons=None
    (4_000, 10, 7, 2, 10, 1, False, 27_760, 168_400_000, "rss"),  # horizons=None
    (4_000, 5, 7, 2, 5, 1, False, 14_166, 56_800_000, "rss"),  # horizons=None
    (4_000, 5, 7, 2, 1, 1, False, 14_166, 25_700_000, "rss"),
    (4_000, 5, 20, 2, 1, 1, False, 14_175, 30_600_000, "rss"),
    (4_000, 40, 7, 2, 1, 1, False, 57_286, 167_400_000, "rss"),
    (4_000, 20, 7, 2, 1, 1, False, 44_976, 85_300_000, "rss"),
    (4_000, 20, 7, 2, 1, 1, False, 44_976, 86_600_000, "rss"),  # selection_folds=10
    (4_000, 20, 7, 2, 1, 1, False, 44_976, 85_900_000, "rss"),  # penalty=False
    (4_000, 40, 20, 2, 1, 1, False, 56_533, 172_700_000, "rss"),
    # p07 at the shortest and the longest horizon, and at horizons 1 to 10.
    (2_000, 20, 7, 2, 1, 1, False, 22_209, 40_400_000, "traced"),  # horizons=[1]
    (2_000, 20, 7, 2, 1, 1, False, 22_209, 46_000_000, "traced"),  # horizons=[20]
    (2_000, 20, 7, 2, 10, 1, False, 22_209, 149_300_000, "traced"),  # horizons=[1..10]
)

#: The peaks of the same fits, in the order of :data:`RECORDS`, since the search scores its
#: trials without building each one's whole fit (X140).  ``SELECTION`` was not refitted to
#: them: it still covers each one, and ``SELECTION_FACTOR`` is read from them.
PEAKS_NOW: tuple[int, ...] = (
    145_500_000,
    200_800_000,
    556_300_000,
    160_300_000,
    43_700_000,
    37_800_000,
    32_700_000,
    73_700_000,
    33_400_000,
    73_700_000,
    62_400_000,
    43_700_000,
    274_100_000,
    159_700_000,
    51_200_000,
    22_700_000,
    30_800_000,
    155_600_000,
    77_900_000,
    80_500_000,
    80_200_000,
    167_100_000,
    32_000_000,
    38_400_000,
    141_100_000,
)
CURRENT = tuple(
    (*record[:8], peak, record[9]) for record, peak in zip(RECORDS, PEAKS_NOW, strict=True)
)


class _Touched(Exception):
    pass


class _UntouchedLogistic(LogisticRegression):
    def fit(self, *args: Any, **kwargs: Any) -> Any:
        raise _Touched


def _frame(n: int, p: int, n_times: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, p))
    a = rng.binomial(1, expit(0.4 * w[:, 0]))
    time = np.full(n, float(n_times))
    event = np.zeros(n, dtype=int)
    alive = np.ones(n, dtype=bool)
    for k in range(1, n_times + 1):
        hit = alive & (rng.uniform(size=n) < expit(-2.0 + 0.5 * w[:, 1] - 0.4 * a))
        time[hit], event[hit] = k, 1
        alive &= ~hit
        if k < n_times:
            gone = alive & (rng.uniform(size=n) < expit(-3.0 + 0.3 * w[:, 0]))
            time[gone] = k
            alive &= ~gone
    frame = pd.DataFrame(w, columns=[f"W{i + 1}" for i in range(p)])
    frame["A"], frame["time"], frame["event"] = a, time, event
    return frame


def _data(n: int, p: int, n_times: int, seed: int = 0) -> LongitudinalData:
    frame = _frame(n, p, n_times, seed)
    return LongitudinalData.from_time_to_event(
        frame,
        time="time",
        event="event",
        treatment="A",
        baseline=[f"W{i + 1}" for i in range(p)],
        grid=tuple(range(1, n_times + 1)),
    )


def _estimator(**changes: Any) -> SurvivalCTMLE:
    settings: dict[str, Any] = {
        "reference": "a0",
        "outcome_learner": LogisticRegression(max_iter=1000),
        "selection_folds": 3,
        "random_state": 0,
        **changes,
    }
    return SurvivalCTMLE(ARMS, **settings)


def _predict(**changes: Any) -> SelectionPrediction:
    counts: dict[str, Any] = {
        "n": 2_000,
        "n_times": 20,
        "width": 7,
        "plans": 2,
        "horizons": 1,
        "folds": 1,
        "jobs": 1,
        "pooled": False,
        "stack_rows": 20_000,
        **changes,
    }
    return selection_prediction(**counts)


def _fit_quietly(estimator: SurvivalCTMLE, data: LongitudinalData) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(data)


# ------------------------------------------------------------------ constants and terms


@pytest.mark.parametrize(
    "record", RECORDS + CURRENT, ids=lambda r: f"n{r[0]}-T{r[1]}-w{r[2]}-a{r[3]}-h{r[4]}-{r[9]}"
)
def test_each_record_is_covered_within_the_factor(
    record: tuple[int, int, int, int, int, int, bool, int, int, str],
) -> None:
    n, n_times, width, arms, horizons, folds, pooled, stack_rows, peak, kind = record
    prediction = _predict(
        n=n,
        n_times=n_times,
        width=width,
        plans=arms,
        horizons=horizons,
        folds=folds,
        pooled=pooled,
        stack_rows=stack_rows,
    )
    assert peak <= prediction.predicted <= SELECTION_FACTOR * peak
    assert _memory_guard._selection_outside(prediction) is None  # inside SELECTION_RANGE
    if kind == "traced":
        # A traced peak is covered before the margin, which is kept for the resident set over
        # it, as for the other families.
        assert prediction.predicted / MARGIN >= peak


def test_the_records_span_every_fitted_constant_and_the_range() -> None:
    """A constant no record moves could hold any value; each one is measured."""
    assert {r[3] for r in RECORDS} >= {1, 2}  # plan
    assert len({r[3] * r[4] for r in RECORDS}) >= 2  # kept
    assert len({r[2] for r in RECORDS}) >= 2  # width
    assert {r[6] for r in RECORDS} == {False, True}  # pooled, which has no term
    assert {r[5] for r in RECORDS} == {1, 2}  # folds, which have no term
    assert len({r[0] * r[1] for r in RECORDS}) >= 2  # the n T scaling
    assert {r[9] for r in RECORDS} == {"rss", "traced"}
    spans = {
        "n": [r[0] for r in RECORDS],
        "T": [r[1] for r in RECORDS],
        "width": [r[2] for r in RECORDS],
        "kept": [r[3] * r[4] for r in RECORDS],
        "folds": [r[5] for r in RECORDS],
    }
    assert {name: (min(v), max(v)) for name, v in spans.items()} == SELECTION_RANGE


def test_every_term_moves_the_prediction() -> None:
    """A nonzero witness for each part: drop it and the prediction falls."""
    base = _predict()
    assert _predict(horizons=2).selection > base.selection > 0
    assert _predict(plans=1).hazard < base.hazard
    assert _predict(width=20).hazard > base.hazard
    assert _predict(pooled=True) == replace(base, pooled=True)
    assert _predict(stack_rows=40_000).censoring > base.censoring > 0
    assert _predict(n=4_000).hazard > base.hazard
    assert base.workers == 0
    parallel = _predict(jobs=4, folds=2)
    assert parallel.workers == 2 * _memory_guard.WORKER_BYTES + _memory_guard.HELPER_BYTES
    assert _predict(jobs=4, folds=1).workers == 0
    for name in ("base", "plan", "kept", "width", "stack"):
        assert SELECTION[name] > 0, name


def test_the_censoring_term_counts_row_vectors_not_the_stack() -> None:
    """The blocked g2 fit never stacks the design: the term is linear in the rows with four
    doubles each, not the stacked design's ``rows x (T + w)``."""
    small = _predict(stack_rows=10 * module._G2_BLOCK_ROWS)
    large = _predict(stack_rows=20 * module._G2_BLOCK_ROWS)
    per_row = (large.censoring - small.censoring) / (10 * module._G2_BLOCK_ROWS)
    assert per_row == pytest.approx(8.0 * SELECTION["stack"])
    assert per_row < 8.0 * (20 + 7)


def test_the_total_is_the_margined_sum() -> None:
    prediction = _predict(jobs=2, folds=2)
    parts = prediction.hazard + prediction.selection + prediction.censoring + prediction.workers
    assert prediction.predicted == int(np.ceil(MARGIN * parts))


# ------------------------------------------------------------------ the R0 size


@pytest.fixture(scope="module")
def r0() -> LongitudinalData:
    return _data(100_000, 100, 20, seed=1)


def test_r0_refuses_at_half_and_admits_at_twice_through_the_preview(
    r0: LongitudinalData,
) -> None:
    untouched = {"outcome_learner": _UntouchedLogistic()}
    plan = _estimator(**untouched, max_memory_bytes=2**62)._planned_fits(r0)
    note = next(text for text in plan.notes if "memory guard" in text)
    predicted = int(note.split("(")[1].split(" bytes")[0].replace(",", ""))
    assert predicted > 2 * 2**30  # the R0 fit needs gigabytes
    with pytest.raises(LongitudinalMemoryError) as caught:
        _estimator(**untouched, max_memory_bytes=predicted // 2)._planned_fits(r0)
    assert caught.value.predicted == predicted
    _estimator(**untouched, max_memory_bytes=2 * predicted)._planned_fits(r0)
    with pytest.raises(LongitudinalMemoryError):
        _fit_quietly(_estimator(**untouched, max_memory_bytes=predicted // 2), r0)


# ------------------------------------------------------------------ the fit


def _small() -> LongitudinalData:
    return _data(400, 3, 4)


class _Spy:
    """Record the prediction ``check_selection`` admits a call with."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.prediction: SelectionPrediction | None = None
        original = _memory_guard.check_selection

        def spy(*args: Any, **kwargs: Any) -> SelectionPrediction:
            self.prediction = original(*args, **kwargs)
            return self.prediction

        monkeypatch.setattr(_memory_guard, "check_selection", spy)


def _predicted(data: LongitudinalData, monkeypatch: pytest.MonkeyPatch) -> int:
    spy = _Spy(monkeypatch)
    estimator = _estimator(outcome_learner=_UntouchedLogistic(), max_memory_bytes=2**62)
    with pytest.raises(_Touched):
        _fit_quietly(estimator, data)
    assert spy.prediction is not None
    return spy.prediction.predicted


def test_a_budget_below_the_prediction_refuses_before_any_learner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _small()
    predicted = _predicted(data, monkeypatch)
    estimator = _estimator(outcome_learner=_UntouchedLogistic(), max_memory_bytes=predicted - 1)
    with pytest.raises(LongitudinalMemoryError) as caught:
        _fit_quietly(estimator, data)
    assert caught.value.budget == predicted - 1
    assert "No learner was fitted" in str(caught.value)


def test_a_budget_above_the_prediction_gives_the_unguarded_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _small()
    predicted = _predicted(data, monkeypatch)
    guarded = _fit_quietly(_estimator(max_memory_bytes=predicted), data)
    monkeypatch.setattr(SurvivalCTMLE, "_memory_check", lambda self, prepared, **counts: None)
    unguarded = _fit_quietly(_estimator(), data)
    assert sorted(guarded.selection) == sorted(unguarded.selection)
    for key, chosen in unguarded.selection.items():
        kept = guarded.selection[key]
        assert (kept.selected, kept.moves) == (chosen.selected, chosen.moves)
        np.testing.assert_array_equal(kept.cv_risk, chosen.cv_risk)
    for name, estimate in unguarded.estimates.items():
        assert guarded.estimates[name].psi == estimate.psi


def test_the_refusal_names_the_largest_part_and_the_levers() -> None:
    prediction = _predict(n=100_000, width=100, horizons=4)
    error = _memory_guard.selection_refusal(prediction, prediction.predicted // 2, explicit=True)
    text = str(error)
    assert prediction.largest() in text
    assert "which max_memory_bytes sets" in text
    alternative = str(error.refusal.alternative)
    assert "horizons=" in alternative
    assert "fewer baseline covariates" in alternative
    assert f"{prediction.predicted:,}" in alternative
    assert "n_jobs=1" not in alternative
    parallel = replace(prediction, jobs=4, folds=2)
    assert "n_jobs=1" in str(
        _memory_guard.selection_refusal(parallel, 1, explicit=False).refusal.alternative
    )


def test_the_default_budget_reads_the_memory_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory_module, "available_memory", lambda: 1)
    with pytest.raises(LongitudinalMemoryError) as caught:
        _fit_quietly(_estimator(outcome_learner=_UntouchedLogistic()), _small())
    assert "the memory available now" in str(caught.value)
    monkeypatch.setattr(memory_module, "available_memory", lambda: None)
    with pytest.raises(_Touched):
        _fit_quietly(_estimator(outcome_learner=_UntouchedLogistic()), _small())


def test_a_traced_fit_is_within_the_factor_of_its_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _data(2_000, 5, 20, seed=2)  # inside SELECTION_RANGE
    estimator = _estimator(
        outcome_learner=GLM(family="binomial"), horizons=[5], max_memory_bytes=2**62
    )
    spy = _Spy(monkeypatch)
    gc.collect()
    tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        _fit_quietly(estimator, data)
        peak = tracemalloc.get_traced_memory()[1] - start
    finally:
        tracemalloc.stop()
    assert spy.prediction is not None
    assert peak <= spy.prediction.predicted <= SELECTION_FACTOR * peak
