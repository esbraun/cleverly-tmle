"""The memory guard's drift-correction phase (``SurvivalDRTMLE``, X168-F7).

``SurvivalDRTMLE`` fits the hazard nuisances, keeps them, and then runs the drift loop of
Díaz (2019) for one arm and horizon after another; before X168-F7 it ran no memory guard and
refused ``max_memory_bytes=``. These tests hold:

- the installed drift literals against the drift calibration records, and the reference;
- the drift term's arithmetic, with a nonzero witness for each part of it;
- that ``guard=()`` (hazard ``LTMLE``) and every other fit predict as before;
- the max form of the whole call and the worker term;
- a traced bound on a fit whose peak the drift loop sets, and the mutation that drops the
  drift term and leaves the prediction before the margin short of the peak;
- the in-range predicate, the preview and the refusal of a drift fit.
"""

from __future__ import annotations

import gc
import tracemalloc
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly.datasets import make_point_survival
from cleverly.longitudinal import LTMLE, LongitudinalData, SurvivalDRTMLE, _kernel, _memory_guard
from cleverly.longitudinal import drift as drift_module
from cleverly.longitudinal._memory_guard import FitCounts, LongitudinalMemoryError
from tests.diagnostics.x106_j2d_memory import generate

REFERENCE = Path(__file__).parents[2] / "docs" / "technical-reference" / "longitudinal-tmle.md"


def _counts(**changes: Any) -> FitCounts:
    base = FitCounts(
        estimator="SurvivalDRTMLE",
        family="hazard_one_node",
        n=20_000,
        n_times=20,
        plans=2,
        horizons=(5, 10, 15, 20),
        causes=1,
        folds=10,
        width=21,
        bins=0,
        msm=False,
        repeats=1,
        bootstrap=0,
        jobs=1,
        panel_bytes=0,
        censored=True,
        drift=20,
    )
    return replace(base, **changes)


def _panel(n: int, n_times: int) -> LongitudinalData:
    scale = dict.fromkeys(range(1, n_times + 1), 6.0 / n_times) if n_times >= 20 else None
    frame, _ = make_point_survival(n=n, seed=11, n_times=n_times, hazard_scale=scale)
    return LongitudinalData.from_time_to_event(
        frame,
        time="time",
        event="event",
        treatment="A",
        baseline=["W1", "W2"],
        grid=list(range(1, n_times + 1)),
    )


def _learners() -> dict[str, Any]:
    return {
        "treatment_learner": LogisticRegression(max_iter=1000),
        "censoring_learner": LogisticRegression(max_iter=1000),
        "outcome_learner": LogisticRegression(max_iter=1000),
    }


def _drift(horizons: tuple[int, ...], **kw: Any) -> SurvivalDRTMLE:
    settings: dict[str, Any] = {"n_folds": 2, "random_state": 0, **_learners(), **kw}
    return SurvivalDRTMLE({"a1": 1, "a0": 0}, reference="a0", horizons=list(horizons), **settings)


# ------------------------------------------------------------------ calibration literals


def test_the_installed_drift_literals_are_the_drift_records() -> None:
    assert generate.drift_constants() == _memory_guard.DRIFT
    assert generate.drift_range() == _memory_guard.DRIFT_RANGE
    full, longer = generate.drift_long_range()
    assert full == _memory_guard.DRIFT_FULL_NODES
    assert longer == _memory_guard.DRIFT_LONG_RANGE
    assert min(_memory_guard.DRIFT.values()) >= 0.0


def test_the_reference_carries_the_drift_table() -> None:
    assert generate.drift_table() in REFERENCE.read_text()


def test_the_reference_quotes_the_drift_readings() -> None:
    text = " ".join(REFERENCE.read_text().split())
    missing = [phrase for phrase in generate.drift_phrases() if phrase not in text]
    assert not missing, missing


def test_every_drift_cell_reads_between_its_peak_and_the_factor() -> None:
    for row in generate.drift_cells():
        ratio = _memory_guard.predicted_bytes(generate.drift_counts(row)) / row["peak"]
        assert 1.0 <= ratio <= _memory_guard.FACTOR, (row["case"], ratio)


# ------------------------------------------------------------------ the drift term


def test_the_drift_term_grows_with_the_packed_products() -> None:
    """One more horizon node adds ``8 n (2 (tau + 1) + c_tau)`` bytes: the packed r and l."""
    a = _memory_guard.drift_bytes(_counts(drift=19))
    b = _memory_guard.drift_bytes(_counts(drift=20))
    assert b - a == pytest.approx(8.0 * 20_000 * (2 * 20 + _memory_guard.DRIFT["tau"]))


def test_each_part_of_the_drift_term_carries_weight() -> None:
    """Nonzero witnesses: the nodes, the columns and the units each move the term."""
    base = _memory_guard.drift_bytes(_counts())
    assert _memory_guard.drift_bytes(_counts(n=40_000)) > base
    if _memory_guard.DRIFT["view"] or _memory_guard.DRIFT["ret_T"]:
        assert _memory_guard.drift_bytes(_counts(n_times=30)) > base
    if _memory_guard.DRIFT["ret_w"] or _memory_guard.DRIFT["ret_wT"]:
        assert _memory_guard.drift_bytes(_counts(width=101)) > base


def test_a_fit_without_the_drift_correction_has_no_drift_term() -> None:
    counts = _counts(drift=0, estimator="LTMLE")
    assert _memory_guard.drift_bytes(counts) == 0.0
    assert _memory_guard.predict(counts).drift == 0.0


def test_the_guard_reads_the_drift_loop_only_with_both_blocks() -> None:
    """``guard=()`` is hazard LTMLE: no drift term, and the counts of hazard LTMLE."""
    data = _panel(400, 8)
    drift = _drift((4, 8))._planned_fits(data)
    hazard = _drift((4, 8), guard=())._planned_fits(data)
    plain = LTMLE(
        {"a1": 1, "a0": 0},
        horizons=[4, 8],
        survival_model="hazard",
        simultaneous=False,
        n_folds=2,
        random_state=0,
        **_learners(),
    )._planned_fits(data)

    def bytes_of(plan: Any) -> int:
        note = next(note for note in plan.notes if "predicted to need" in note)
        return int(note.split("(")[1].split(" bytes")[0].replace(",", ""))

    assert bytes_of(hazard) == bytes_of(plain)
    assert bytes_of(drift) >= bytes_of(hazard)
    assert "the drift correction" in next(n for n in drift.notes if "predicted to need" in n)
    assert not any("drift" in note for note in hazard.notes)


def test_the_drift_phase_composes_with_the_draw_and_the_pooled_stacks() -> None:
    counts = _counts(pooled=((5, 20), (3, 20)))
    prediction = _memory_guard.predict(counts)
    largest = max(prediction.draw, prediction.pooled, prediction.drift)
    assert prediction.predicted == pytest.approx(
        _memory_guard.MARGIN * (largest + prediction.band + prediction.learner), rel=1e-9, abs=1
    )


def test_the_drift_term_sets_the_max_when_it_tops_the_pooled_stacks() -> None:
    """A long narrow fit where drift > pooled > draw, so dropping drift from the max shows."""
    counts = _counts(width=5, n_times=40, horizons=(40,), drift=40, pooled=((10, 40),))
    prediction = _memory_guard.predict(counts)
    assert prediction.drift > prediction.pooled > prediction.draw  # premise
    assert prediction.predicted == pytest.approx(
        _memory_guard.MARGIN * (prediction.drift + prediction.band + prediction.learner),
        rel=1e-9,
        abs=1,
    )


def test_the_worker_term_keeps_the_draw() -> None:
    """The drift loop runs in the parent after the fold workers return."""
    narrow = _counts(width=3, n_times=40, drift=40, jobs=4)
    prediction = _memory_guard.predict(narrow)
    assert prediction.drift > prediction.draw  # the drift loop sets the draw part here
    without = _memory_guard.predict(replace(narrow, drift=0))
    assert prediction.workers == without.workers


# ------------------------------------------------------------------ a traced fit


def _fast_smooth(x: np.ndarray, y: np.ndarray, rows: np.ndarray) -> _kernel.SmoothFit:
    """A stand-in for the kernel smoother: the same ``(n,)`` result for a fraction of the time.

    The smoother's own temporaries are a few bins wide, so the arrays the guard counts are the
    same (500 units, 36 nodes: 15.0 MB traced with it, 15.1 MB with the smoother), and the fit
    takes about 3 s instead of 34.
    """
    return _kernel.SmoothFit(
        values=np.clip(0.5 * x + 0.01, 0.0, 1.0),
        bandwidth=0.1,
        degenerate=False,
        rows=int(rows.sum()),
    )


def _traced(monkeypatch: pytest.MonkeyPatch) -> tuple[int, _memory_guard.Prediction]:
    monkeypatch.setattr(drift_module, "smooth", _fast_smooth)
    seen: dict[str, _memory_guard.Prediction] = {}
    original = _memory_guard.check_fit

    def spy(*args: Any, **kwargs: Any) -> _memory_guard.Prediction:
        seen["prediction"] = original(*args, **kwargs)
        return seen["prediction"]

    monkeypatch.setattr(_memory_guard, "check_fit", spy)
    data = _panel(500, 36)
    # An untraced fit first: a cold fit's peak also holds one-time import and cache allocations
    # (about 1.9 MB here), which the guard does not model and which other tests in the same
    # process may already have paid.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _drift((36,)).fit(data)
    estimator = _drift((36,))
    gc.collect()
    tracemalloc.start()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator.fit(data)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return peak, seen["prediction"]


def test_the_drift_prediction_bounds_the_traced_peak_and_a_dropped_term_breaks_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At 36 nodes and 500 units the drift loop, not the nuisances, sets the peak.

    The margined prediction covers the warm traced peak (1.35 times). Without the drift term the
    model's own estimate of the peak, before the margin, is the nuisances' draw: 0.77 of the
    peak, so dropping the term leaves the model short and only the safety margin covers the fit.
    The peak is set inside the drift loop by this package's own arrays (packed r and l, the
    covariate scratch, the kept fits), not by a learner's temporaries, so a library update does
    not move it; longer horizons, which would widen the gap, leave a regimen without followers in
    this sample.
    """
    peak, prediction = _traced(monkeypatch)
    assert prediction.drift > prediction.draw  # premise: the drift phase sets the draw part
    assert prediction.predicted >= peak
    assert prediction.predicted / _memory_guard.MARGIN >= 0.95 * peak
    without = _memory_guard.predict(replace(prediction.counts, drift=0))
    assert without.predicted / _memory_guard.MARGIN < 0.9 * peak


# ------------------------------------------------------------------ range, preview, refusal


def test_a_calibrated_drift_fit_carries_no_drift_clause() -> None:
    high = _memory_guard.DRIFT_RANGE["tau"][1]
    counts = _counts(drift=high, n_times=high, horizons=(high,), width=5)
    assert _memory_guard.outside_range(counts) is None


def test_a_long_drift_fit_wider_than_the_long_arm_is_named() -> None:
    """Above DRIFT_FULL_NODES nodes the calibration measured narrow designs only."""
    nodes = _memory_guard.DRIFT_FULL_NODES + 10
    wide = _counts(drift=nodes, n_times=nodes, horizons=(nodes,), width=101)
    reason = _memory_guard.outside_range(wide)
    assert reason is not None and "with the drift correction" in reason
    many = _counts(drift=nodes, n_times=nodes, horizons=(nodes,), width=5, n=100_000)
    reason = _memory_guard.outside_range(many)
    assert reason is not None and "with the drift correction" in reason
    at_full = _memory_guard.DRIFT_FULL_NODES
    short = _counts(drift=at_full, n_times=at_full, horizons=(at_full,), width=101, n=100_000)
    assert _memory_guard.outside_range(short) is None


def test_a_unit_count_past_the_family_box_is_named_once() -> None:
    reason = _memory_guard.outside_range(_counts(n=500, width=5))
    assert reason is not None and reason.count("500 units") == 1


def test_a_drift_fit_past_the_drift_box_is_named() -> None:
    top = _memory_guard.DRIFT_RANGE["tau"][1] + 10
    reason = _memory_guard.outside_range(_counts(drift=top, n_times=top, horizons=(top,), width=5))
    assert reason is not None and f"horizon {top} with the drift correction" in reason


def test_the_refusal_names_the_drift_fit() -> None:
    with pytest.raises(LongitudinalMemoryError) as raised:
        _drift((4, 8), max_memory_bytes=1).fit(_panel(400, 8))
    text = str(raised.value)
    assert "SurvivalDRTMLE" in text and "the drift correction" in text
