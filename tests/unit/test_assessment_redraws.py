"""First-use point assessment cost, replay and omission ownership."""

from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.assessment import AssessmentStatus, DiagnosticsFacade
from cleverly.datasets import make_linear_ate
from cleverly.utils import random
from cleverly.validation import _weight_calibration as wc
from tests.unit import test_weight_calibration_case_control as cases

ROW = "nuisance_models"


def _point(seed: int | None = 1) -> Any:
    frame, _ = make_linear_ate(n=240, seed=7)
    frame["Y"] = np.tanh(frame["Y"])
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4"))
    return (
        CausalStudy(frame, design=design)
        .identify(ATE())
        .estimate(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            q_bounds=(-1.0, 1.0),
            n_folds=2,
            n_jobs=1,
            random_state=seed,
        )
    )


def _unexpected(*args: Any, **kwargs: Any) -> None:
    pytest.fail("unexpected execution")


def _preview(result: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    cache = result.assessment_cache
    before = (tuple(cache), cache.__getstate__())
    with monkeypatch.context() as trap:
        trap.setattr(random, "resolve_assessment_seed", _unexpected)
        trap.setattr(wc, "_member_draws", _unexpected)
        trap.setattr(wc, "_case_control_draws", _unexpected)
        trap.setattr(LinearRegression, "fit", _unexpected)
        trap.setattr(LogisticRegression, "fit", _unexpected)
        work = result.assessment_work()
    assert before == (tuple(cache), cache.__getstate__())
    return work


def _skip(result: Any, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> Any:
    with monkeypatch.context() as trap:
        trap.setattr(DiagnosticsFacade, ROW, _unexpected)
        report = result.assess(include_redraws=False, **kwargs)
    for surface in (report.validation, report.diagnostics):
        item = surface[ROW]
        assert item.status is AssessmentStatus.DEFERRED and item.report is None
    assert not report.validation.passed
    assert [i.name for i in report.omissions].count(ROW) == 1
    assert "Run result.assess() for the full checks." in report.next_steps()
    frame = report.to_frame()
    assert list(frame.loc[frame["check"] == ROW, "status"]) == ["deferred"]
    for surface in (report.validation, report):
        assert "deferred" in str(surface.summary()).lower()
        assert "deferred" in surface._repr_html_().lower()
    return report


def _check(work: dict[str, Any], reading: Any) -> None:
    assert work["reference"] == reading.reference
    assert work["family_size"] == reading.family_size
    assert work["draws_per_member"] == (reading.draws or 0)
    assert work["members"] == tuple((t.name, sum(g.n for g in t.groups)) for t in reading.tests)


@pytest.mark.parametrize(
    ("budget", "seed", "counts"),
    [(None, 1, (2, 0)), (1, 1, (4, 4)), (1, None, (2, 0)), (None, None, (2, 0))],
)
def test_both_callers_and_replay(
    monkeypatch: pytest.MonkeyPatch, budget: int | None, seed: int | None, counts: tuple[int, int]
) -> None:
    result = _point(seed)
    result.assessment_cache.max_bytes = budget
    calls = []
    original = wc._member_draws

    def record(lay: Any, draws: int, rng: Any) -> Any:
        calls.append((lay.score.size, draws))
        return original(lay, draws, rng)

    monkeypatch.setattr(wc, "_member_draws", record)
    first: Any = None
    with monkeypatch.context() as trap:
        trap.setattr(LinearRegression, "fit", _unexpected)
        trap.setattr(LogisticRegression, "fit", _unexpected)
        for index, count in enumerate(counts):
            calls.clear()
            work = _preview(result, monkeypatch)
            assert (work["n"], work["adjustment_width"]) == (240, 4)
            assert work["members"] == (("propensity[0]", 240), ("propensity[1]", 240))
            assert work["per_reading"] == 480 * 2000
            assert work["per_assessment_upper_bound"] == 480 * 2000 * (2 if budget else 1)
            full = result.assess(include_refits=False) if index else result.assess()
            assert calls == [(240, 2000)] * count
            if count == 4:
                assert sum(n * b for n, b in calls) == work["per_assessment_upper_bound"]
            reading = full.validation[ROW].report.weight_calibration
            _check(work, reading)
            if index:
                assert reading.seed == first.seed
            else:
                first = reading
            calls.clear()
            partial = _skip(result, monkeypatch)
            assert not calls
            assert partial.sensitivity == full.sensitivity
            for surface in ("validation", "diagnostics"):

                def other(report: Any, surface: str = surface) -> list[Any]:
                    return [i for i in getattr(report, surface).items if i.name != ROW]

                assert other(partial) == other(full)


@pytest.mark.parametrize("budget", [None, 1])
def test_bootstrap_counts(monkeypatch: pytest.MonkeyPatch, budget: int | None) -> None:
    result = cases._fit(False)
    result.assessment_cache.max_bytes = budget
    original = wc._case_control_draws
    calls = []

    def record(*args: Any) -> Any:
        calls.append(args[6])
        return original(*args)

    monkeypatch.setattr(wc, "_case_control_draws", record)
    work = _preview(result, monkeypatch)
    assert work["unit"] == "bootstrap_replicates"
    report = result.assess()
    _check(work, report.validation[ROW].report.weight_calibration)
    assert (
        sum(calls)
        == work["per_assessment_upper_bound"]
        == work["per_reading"] * (2 if budget else 1)
        > 0
    )
    calls.clear()
    _skip(result, monkeypatch)
    assert not calls
