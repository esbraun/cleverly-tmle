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
    before = (tuple(cache), cache.__getstate__(), dict(cache._used))
    with monkeypatch.context() as trap:
        trap.setattr(random, "resolve_assessment_seed", _unexpected)
        trap.setattr(wc, "_member_draws", _unexpected)
        trap.setattr(wc, "_case_control_draws", _unexpected)
        trap.setattr(LinearRegression, "fit", _unexpected)
        trap.setattr(LogisticRegression, "fit", _unexpected)
        work = result.assessment_work()
    assert before == (tuple(cache), cache.__getstate__(), dict(cache._used))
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
    calls: list[tuple[int, int]] = []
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
    calls: list[int] = []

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


@pytest.mark.parametrize("first", ["validate", "diagnostics", "nuisance"])
def test_reuse_tracks_exact_default_keys(first: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly._assessment_cache import _cache_key

    result = _point()
    result.assessment_cache.max_bytes = 100_000_000
    if first == "validate":
        result.validate()
    elif first == "diagnostics":
        result.diagnostics.run_all()
    else:
        result.diagnostics.nuisance_models()
    work = _preview(result, monkeypatch)
    assert work["validation_cached"] == (first == "validate")
    assert work["diagnostics_cached"] == (first == "diagnostics")
    assert work["nuisance_cached"] and work["reuse"] == "uncertain"
    result.assessment_cache.max_bytes = None
    assert _preview(result, monkeypatch)["reuse"] == "expected"
    key = _cache_key("diagnostics.nuisance_models", (), {})
    del result.assessment_cache[key]
    assert _preview(result, monkeypatch)["reuse"] == "cold"
    result.assess()
    del result.assessment_cache[key]
    assert _preview(result, monkeypatch)["reuse"] == "expected"
    monkeypatch.setattr(wc, "_member_draws", _unexpected)
    result.assess(include_redraws=True)


def test_skip_first_preserves_direct_calls_and_seeded_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _point()
    baseline = _point().assess()
    work = _preview(result, monkeypatch)
    work.clear()
    _skip(result, monkeypatch)
    assert _preview(result, monkeypatch)["reuse"] == "cold"
    assert result.validate() == baseline.validation
    assert result.diagnostics.run_all() == baseline.diagnostics
    assert result.sensitivity.run_all() == baseline.sensitivity
    report = result.assess(include_redraws=True)
    assert report == baseline
    nuisance = result.diagnostics.nuisance_models()
    assert nuisance is not report.validation[ROW].report
    assert nuisance.weight_calibration == baseline.validation[ROW].report.weight_calibration
    assert (
        result.assess(include_retargets=True).sensitivity
        == _skip(result, monkeypatch, include_retargets=True).sensitivity
    )


def test_errors_precede_work(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _point()
    monkeypatch.setattr(DiagnosticsFacade, "_validation_items", _unexpected)
    for value in (1, 0, None, "False", np.bool_(True)):
        with pytest.raises(TypeError, match="include_redraws"):
            result.assess(include_redraws=value)
    with pytest.raises(ValueError, match="learner checks can request calibration"):
        result.assess(include_refits=True, include_redraws=False)
    with pytest.raises(KeyError, match="unknown"):
        result.assess(include_redraws=False, arguments={"bogus": {}})
    assert not result.assessment_cache


def test_swapped_arm_scores_and_a_separate_failed_score(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.estimators._nuisance import Propensity

    result = _point()
    original = Propensity.arm
    monkeypatch.setattr(Propensity, "arm", lambda self, arm: original(self, 1.0 - arm))
    strict = result.diagnostics.score_equations(tolerance=1e-30)
    assert not strict.passed
    monkeypatch.setattr(DiagnosticsFacade, "score_equations", lambda self, **kwargs: strict)
    for _ in range(2):
        partial = _skip(result, monkeypatch)
        score = partial.validation["score_equations"]
        assert score.status is AssessmentStatus.FAILED and score in partial.attention
        full = result.assess()
        item = full.validation[ROW]
        assert item in full.attention and score in full.attention
        assert "inverse_weight_finding" in {f.code for f in item.report._findings()}
        reading = item.report.weight_calibration
        assert reading.draws == 2000 and reading.level == 0.05 / reading.family_size
        assert any(t.finding and t.p_value == 1 / 2001 for t in reading.tests)


@pytest.mark.parametrize("design", ["cluster", "replicates", "two_phase", "multi_arm_missing"])
def test_preview_follows_design(design: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.estimators import TMLE
    from tests.unit import _two_phase_support as law
    from tests.unit import test_weight_calibration as weights
    from tests.unit import test_weight_calibration_replicates as replicates

    if design == "cluster":
        from cleverly.datasets import make_binary_outcome

        frame = make_binary_outcome(n=600, seed=3)[0]
        frame["cluster"] = np.arange(600) % 60
        result = weights._fit(frame, id="cluster")
        expected = "chi_square_clustered"
    elif design == "replicates":
        result = replicates._fit(30)
        expected = "replicate_f"
    elif design == "two_phase":
        estimator = TMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            sampling_learner=LogisticRegression(),
            phase_one_learner=LinearRegression(),
            n_folds=3,
            random_state=0,
        )
        result = estimator.fit(
            law.cohort(600, 5),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            phase_two="C",
            phase_one=["W1", "Y"],
        ).single()
        expected = "chi_square_two_phase"
    else:
        result = weights._three_arm_missing_fit()
        expected = "redraw"
    work = _preview(result, monkeypatch)
    assert work["reference"] == expected
    assert work["may_fit_augmentation"] == (design == "two_phase")
    if design == "multi_arm_missing":
        assert len(work["members"]) == 4
    else:
        assert work["per_assessment_upper_bound"] == 0
    _check(work, result.diagnostics.nuisance_models().weight_calibration)


def test_partial_groups_and_cap_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from cleverly.estimators._nuisance import Propensity

    result = _point()
    original = Propensity.arm

    def boundary(self: Any, arm: float) -> Any:
        score = original(self, arm).copy()
        score[:20] = arm
        return score

    monkeypatch.setattr(Propensity, "arm", boundary)
    work = _preview(result, monkeypatch)
    assert work["work_rows"] == 440
    reading = result.diagnostics.nuisance_models().weight_calibration
    _check(work, reading)
    test = reading.tests[0]
    omitted = replace(test, tested=False, omission=wc.IW_IN_SAMPLE)
    assert wc._reading_size([omitted], 1, analytic_design=False) == (1, 220)
    for rows, expected in [
        (1_000_000, 2000),
        (1_000_001, 1999),
        (2_500_000, 800),
        (2_500_001, None),
    ]:
        probe = replace(test, work=rows)
        family, total = wc._reading_size([probe], 3, analytic_design=False)
        assert (family, total) == (4, rows)
        assert wc.draw_plan(family, total, None, clustered=False) == (
            "redraw" if expected else "chi_square_large",
            expected,
        )


@pytest.mark.parametrize("status", [AssessmentStatus.NOT_APPLICABLE, AssessmentStatus.UNAVAILABLE])
def test_unavailable_nuisance_preserves_the_refusal(
    monkeypatch: pytest.MonkeyPatch, status: AssessmentStatus
) -> None:
    from dataclasses import replace

    from cleverly import assessment
    from cleverly.validation import _weight_refusals, nuisance

    result = _point()
    declared = assessment.assessment_capabilities(result)
    rows = tuple(
        replace(
            row, available=False, status=status, refusal=_weight_refusals._gap("No nuisance check.")
        )
        if row.operation == ROW
        else row
        for row in declared
    )
    monkeypatch.setattr(assessment, "assessment_capabilities", lambda result: rows)
    monkeypatch.setattr(nuisance, "_nuisance_diagnostics", _unexpected)
    work = _preview(result, monkeypatch)
    assert not work["available"] and work["reason"]
    assert work["per_reading"] == 0
    full = result.assess()
    partial = result.assess(include_redraws=False)
    for surface in ("validation", "diagnostics"):
        item = getattr(partial, surface)[ROW]
        assert item == getattr(full, surface)[ROW]
        assert item.status is status


def test_omitted_empty_groups_and_weight_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.estimators._nuisance import Propensity
    from cleverly.validation import _weight_refusals

    result = _point()
    with monkeypatch.context() as trap:
        trap.setattr(Propensity, "arm", lambda self, arm: np.full(result.n, arm))
        work = _preview(result, monkeypatch)
        assert work["members"] == (("propensity[0]", 0), ("propensity[1]", 0))
        assert work["per_reading"] == 0
    refusal = _weight_refusals._gap("No inverse-weight check.")
    monkeypatch.setattr(_weight_refusals, "weight_tools_refusal", lambda *a, **kw: refusal)
    work = _preview(result, monkeypatch)
    assert work["available"] and work["reason"] == refusal.message()
    assert work["per_reading"] == 0 and work["reference"] is None
    assert result.diagnostics.nuisance_models().weight_calibration_omission == work["reason"]
