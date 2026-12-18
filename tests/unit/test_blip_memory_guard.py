"""The memory guard of ``BlipProjection`` (X141 part 3).

The fit predicts its peak before any learner from the counts it fixes
(:mod:`cleverly.longitudinal._blip_memory`): a pre-pass runs each node's stage-A checks and
reads that fit's counts, and the guard checks the whole call. The checks:

- the fit refuses below its prediction before any learner, admits above it, and the
  planned-fit preview reports the figure the fit checks;
- the stage-A fits run no guard of their own, and the preview carries one memory note;
- ``max_memory_bytes`` is validated, kept on the result's estimator and read by a refit;
- the counts read the node layout: levels, slots, contrasts, features and components;
- the shipped constants are the linear program's fit of the committed records
  (``tests/diagnostics/x141_p3_memory/blip.jsonl``), every traced phase lies under its
  unmargined prediction, every resident-set peak under the margined one, and no prediction
  exceeds a peak by more than the stated factor;
- dropping a term breaks the bound (a witness that each fitted term carries a reading).
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cleverly.exceptions import MethodConfigurationError
from cleverly.longitudinal import BlipProjection, blip
from cleverly.longitudinal import _blip_memory as guard
from cleverly.longitudinal._memory_guard import LongitudinalMemoryError
from tests.diagnostics.x141_p3_memory import blip_cases, blip_fit

RECORDS = Path(blip_fit.__file__).parent / "blip.jsonl"

#: A small censored panel: three nodes, the pre-node stage at nodes 2 and 3.
CELL = dataclasses.replace(blip_cases.CENTRE, name="unit", n=600, width=4, folds=3)


@cache
def _data() -> tuple[Any, dict[str, Any]]:
    return blip_cases.frame(CELL)


def _estimator(**settings: Any) -> BlipProjection:
    model = blip_cases.estimator(CELL)
    for name, value in settings.items():
        setattr(model, name, value)
    return model


def _fit(model: BlipProjection) -> Any:
    frame, keywords = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(frame, **keywords)


def _plan(model: BlipProjection) -> Any:
    frame, keywords = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model._planned_fits(frame, **keywords)


def _notes(plan: Any) -> list[str]:
    return [text for text in plan.notes if "predicted to need" in text]


def _figure(text: str) -> int:
    return int(text.split("(")[1].split(" bytes")[0].replace(",", ""))


def test_the_fit_refuses_below_its_prediction_before_any_learner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_learner(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a learner was fitted")

    monkeypatch.setattr(BlipProjection, "_fit_node", no_learner)
    monkeypatch.setattr(blip, "fit_prefix_retention", no_learner)
    with pytest.raises(LongitudinalMemoryError) as caught:
        _fit(_estimator(max_memory_bytes=1))
    error = caught.value
    assert "BlipProjection" in str(error)
    assert "No learner was fitted" in str(error)
    assert "max_memory_bytes" in str(error)
    assert error.budget == 1
    assert error.predicted > 1


def test_the_fit_admits_above_its_prediction_and_the_preview_reports_the_checked_figure() -> None:
    (note,) = _notes(_plan(_estimator()))
    figure = _figure(note)
    with pytest.raises(LongitudinalMemoryError) as caught:
        _fit(_estimator(max_memory_bytes=figure - 1))
    assert caught.value.predicted == figure
    result = _fit(_estimator(max_memory_bytes=figure))
    assert result.estimator.max_memory_bytes == figure


def test_the_stage_a_fits_run_no_guard_of_their_own(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.longitudinal import _memory_guard

    calls: list[Any] = []
    original = _memory_guard.check_fit

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(_memory_guard, "check_fit", counted)
    _fit(_estimator(max_memory_bytes=2**40))
    assert calls == []


def test_a_refit_reads_the_kept_budget() -> None:
    result = _fit(_estimator(max_memory_bytes=2**40))
    result.estimator.max_memory_bytes = 1
    with pytest.raises(LongitudinalMemoryError):
        _fit(result.estimator)


@pytest.mark.parametrize("value", [0, -5, True, 1.5, "1"])
def test_a_budget_that_is_not_a_positive_integer_is_refused(value: Any) -> None:
    with pytest.raises(MethodConfigurationError, match="max_memory_bytes"):
        BlipProjection([1], max_memory_bytes=value)


def test_the_counts_read_the_node_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[guard.BlipCounts] = []
    original = guard.check_blip

    def kept(budget: Any, counts: guard.BlipCounts) -> Any:
        seen.append(counts)
        return original(budget, counts)

    monkeypatch.setattr(guard, "check_blip", kept)
    _fit(_estimator(max_memory_bytes=2**40))
    (counts,) = seen
    assert (counts.n, counts.n_times, counts.folds, counts.jobs) == (CELL.n, 3, 3, 1)
    assert counts.width >= CELL.width
    assert counts.retention_nodes == 2
    k = CELL.features
    for node in counts.nodes:
        assert (node.levels, node.slots, node.contrasts, node.features) == (2, 1, 1, k)
        # q = slots * contrasts * k + vech(k x k).
        assert node.components == k + k * (k + 1) // 2
        assert node.draw > 0
        assert node.prefixed == (node.time > 1)
    assert counts.nodes[0].rows == CELL.n
    assert counts.nodes[2].rows < counts.nodes[1].rows < CELL.n


def test_the_band_phase_drops_with_the_band_off() -> None:
    on = blip_fit.counts(blip_fit.records(RECORDS)[0])
    off = dataclasses.replace(on, simultaneous=False)
    assert guard.final_terms(off)["F_band"] == 0.0 < guard.final_terms(on)["F_band"]


def test_the_guard_runs_after_the_refusals_and_before_the_first_learner() -> None:
    source = Path(blip.__file__).read_text()
    fit = source[source.index("    def fit(") : source.index("    def _declare(")]
    assert fit.index("classify_blip_fit(") < fit.index("check_blip(")
    assert fit.index("check_blip(") < fit.index("fit_prefix_retention(")
    assert fit.index("check_blip(") < fit.index("self._fit_node(")


# ------------------------------------------------------------------ the calibration


def test_the_shipped_constants_are_the_linear_program_of_the_records() -> None:
    rows = blip_fit.records(RECORDS)
    names = list(guard.BLIP)
    fitted = blip_fit.fit(blip_fit.readings(rows), names)
    assert np.allclose(fitted, [guard.BLIP[name] for name in names], rtol=1e-9, atol=1e-9)


def _largest(record: dict[str, Any], constants: dict[str, float]) -> float:
    return max(
        sum(constants[k] * v for k, v in phase.items()) for phase in blip_fit.terms(record).values()
    )


def test_every_reading_is_covered_and_the_factor_holds() -> None:
    rows = blip_fit.records(RECORDS)
    for name, terms, peak in blip_fit.readings(rows):
        assert sum(guard.BLIP[k] * v for k, v in terms.items()) >= peak, name
    worst = 0.0
    for record in rows:
        largest = _largest(record, guard.BLIP)
        started = min(record["counts"]["jobs"], record["counts"]["folds"])
        workers = (
            started * (guard.WORKER_SHARE * largest + guard.WORKER_BYTES) + guard.HELPER_BYTES
            if started > 1 and record["mode"] == "tree"
            else 0.0
        )
        predicted = guard.BLIP_MARGIN * largest + workers
        whole = record["whole"] + (record["children"] or 0)
        assert predicted >= whole, (record["cell"], record["mode"])
        if whole >= blip_fit.SETTING:
            worst = max(worst, predicted / whole)
    assert worst <= guard.BLIP_FACTOR
    assert math.ceil(worst * 4) / 4 == guard.BLIP_FACTOR


@pytest.mark.parametrize("term", ["A_draw", "R_slim", "P_cur", "F_band"])
def test_a_dropped_term_breaks_the_bound(term: str) -> None:
    rows = blip_fit.records(RECORDS)
    constants = dict(guard.BLIP)
    constants[term] = 0.0
    assert any(
        sum(constants[k] * v for k, v in terms.items()) < peak
        for _, terms, peak in blip_fit.readings(rows)
    )
