"""The warnings of the learner checks' refits (X291).

Each refit raises its fit's warnings again. The checks record them on
:attr:`~cleverly.validation.LearnerCheck.refit_warnings` and show one warning per distinct
issue after the last check. The witnesses inject warnings into a check, so each test controls
what a refit raises, and one test runs the refits of a law whose policy extrapolates.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import CausalStudy, ModifiedTreatmentPolicy, PointTreatment
from cleverly._warnings import collected, muted, recording
from cleverly._warnings import warn as package_warn
from cleverly.estimators import TMLE
from cleverly.exceptions import DataWarning, PositivityWarning
from cleverly.interventions import Shift
from cleverly.learners import GLM
from cleverly.utils.parallel import map_parallel
from cleverly.validation import _density_checks, _learner_longitudinal, refute
from cleverly.validation import _learner_assessment as la
from cleverly.validation import _learner_families as families


def _frame(n: int, *, treated: float = 0.5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    a = rng.binomial(1, treated, n)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.5 * a + w)))).astype(float)
    return pd.DataFrame({"W": w, "A": a, "Y": y})


def _fit(frame: pd.DataFrame) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(
                estimands=("ate",),
                outcome_learner=LogisticRegression(),
                treatment_learner=LogisticRegression(),
                n_folds=2,
                random_state=0,
            )
            .fit(frame, outcome="Y", treatment="A", covariates=["W"])
            .single()
        )


@pytest.fixture(scope="module")
def fitted() -> Any:
    return _fit(_frame(200))


def _check(name: str) -> la.LearnerCheck:
    return la.LearnerCheck(name, "ran", "m", "r", "w", "c", refits=1)


def _inject(
    monkeypatch: pytest.MonkeyPatch,
    *,
    drift: tuple[tuple[str, type[Warning]], ...] = (),
    swaps: tuple[tuple[str, type[Warning]], ...] = (),
    error: Exception | None = None,
) -> None:
    """Make the drift and swap checks raise these warnings, then ``error`` in the swaps."""

    def drift_check(*args: Any, **kwargs: Any) -> la.LearnerCheck:
        for message, category in drift:
            package_warn(message, category)
        return _check("drift")

    def swaps_check(*args: Any, **kwargs: Any) -> la.LearnerCheck:
        for message, category in swaps:
            package_warn(message, category)
        if error is not None:
            raise error
        return _check("swaps")

    monkeypatch.setattr(la, "_drift_check", drift_check)
    monkeypatch.setattr(la, "_swaps_check", swaps_check)


def _run(result: Any) -> tuple[Any, list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        report = la.learner_assessment(result, ("drift", "swaps"), random_state=0)
    return report, shown


# ------------------------------------------------------------------ real refits


def _ours(shown: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    """The package's own warnings: a learner's library can warn too, as its versions change."""
    return [item for item in shown if item.category.__module__.startswith("cleverly")]


def _policy_fit(*policies: Shift) -> Any:
    """The audit's law: two rows of 500 lie above the largest dose after a shift of 0.5."""
    n = 500
    rng = np.random.default_rng(21)
    w1, w2 = rng.standard_normal(n), rng.standard_normal(n)
    a = 0.5 * w1 - 0.3 * w2 + rng.standard_normal(n)
    eta = -0.2 + 0.4 * a + 0.5 * w1 - 0.4 * w2
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta))).astype(float)
    study = CausalStudy(
        pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Y": y}),
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=["W1", "W2"], treatment_kind="continuous"
        ),
    )
    glm = LogisticRegression(C=1e6, max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.estimate(
            ModifiedTreatmentPolicy(list(policies)),
            outcome_learner=glm,
            treatment_learner=glm,
            random_state=2,
        )


@pytest.mark.parametrize(
    ("policies", "issues"),
    [
        ((Shift(0.5, cap=None), Shift(0.5, cap=1.5, name="capped")), 1),
        ((Shift(0.5, cap=None), Shift(0.7, cap=None)), 2),
        ((Shift(0.5, cap=1.0), Shift(0.5, cap=1.5, name="capped")), 0),
    ],
    ids=["one uncapped", "two uncapped", "capped"],
)
def test_the_swaps_show_one_warning_per_policy(policies: tuple[Shift, ...], issues: int) -> None:
    result = _policy_fit(*policies)
    glm = {"outcome": GLM(), "treatment": LogisticRegression(max_iter=1000)}
    options: dict[str, Any] = {
        "checks": ("calibration", "swaps"),
        "alternatives": {"glm": glm},
        "random_state": 0,
    }
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        result.diagnostics.learners(plan_only=True, **options)
    assert _ours(shown) == []
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        report = result.diagnostics.learners(**options)
    calibration, swaps = report.checks
    assert calibration.refit_warnings == ()
    assert swaps.refits == 6
    assert len(_ours(shown)) == issues
    for item in _ours(shown):
        assert item.category is PositivityWarning
        assert "of the swaps check raised PositivityWarning 6 time(s)" in str(item.message)
        assert item.filename == __file__
    assert sum(record.count for record in swaps.refit_warnings) == 6 * issues


# ------------------------------------------------------------------ one issue


def test_refits_of_one_issue_are_one_warning(monkeypatch: pytest.MonkeyPatch, fitted: Any) -> None:
    """The measured numbers differ by refit, and the issue spans both checks."""
    _inject(
        monkeypatch,
        drift=(("0.4% of 1,200 rows", PositivityWarning), ("0.6% of 900 rows", PositivityWarning)),
        swaps=(("0.4% of 1,200 rows", PositivityWarning), ("plain", DataWarning)),
    )
    report, shown = _run(fitted)
    texts = [str(item.message) for item in shown]
    assert texts == [
        "the refits of the drift and swaps checks raised PositivityWarning 3 time(s), in 2 "
        "messages that differ in their numbers; the first: 0.4% of 1,200 rows. Every record is "
        "in the check's refit_warnings.",
        "the refits of the swaps check raised DataWarning 1 time(s); the first: plain. Every "
        "record is in the check's refit_warnings.",
    ]
    drift, swaps = report.checks
    assert [(r.message, r.count) for r in drift.refit_warnings] == [
        ("0.4% of 1,200 rows", 1),
        ("0.6% of 900 rows", 1),
    ]
    assert [r.category for r in swaps.refit_warnings] == ["PositivityWarning", "DataWarning"]


@pytest.mark.parametrize(
    ("first", "second", "issues"),
    [
        ("horizon 1 has 12 rows", "horizon 2 has 15 rows", 2),
        ("horizon 1 has 12 rows", "horizon 1 has 15 rows", 1),
        ("policy '+0.5' moves 3 rows", "policy '+0.7' moves 3 rows", 2),
        ("risk_regimen[a @ t=1] has 3 rows", "risk_regimen[a @ t=2] has 3 rows", 2),
        ("column W1 has 3 rows", "column W2 has 3 rows", 2),
        # An apostrophe opens no quoted name, so the numbers after it are still measured.
        ("the fit's 3 rows and a unit's 4", "the fit's 5 rows and a unit's 6", 1),
        ("a weight of 1.5e+03", "a weight of -2.25", 1),
        # A ratio printed against its unit, as the continuous-time walk prints its scores.
        ("scores are 1.53x, 12x, 1e-05x the cutoff", "scores are 2.7x, 1x, 1.1x the cutoff", 1),
        ("scores are 1.53x the cutoff", "scores are 2.7x, 1.1x the cutoff", 1),
        ("no event in bin(s) 3, 7", "no event in bin(s) 3", 1),
        ("member 'm' at stage 1", "member 'm' at stage 2", 2),
    ],
)
def test_a_number_that_names_something_keeps_two_issues_apart(
    monkeypatch: pytest.MonkeyPatch, fitted: Any, first: str, second: str, issues: int
) -> None:
    _inject(monkeypatch, drift=((first, PositivityWarning), (second, PositivityWarning)))
    _, shown = _run(fitted)
    assert len(shown) == issues


# ------------------------------------------------------------------ errors


@pytest.mark.parametrize("action", ["always", "error"])
def test_a_check_that_raises_keeps_its_own_exception(
    monkeypatch: pytest.MonkeyPatch, fitted: Any, action: Any
) -> None:
    _inject(
        monkeypatch,
        drift=(("first", PositivityWarning),),
        swaps=(("second", DataWarning),),
        error=RuntimeError("the swap failed"),
    )
    with (
        warnings.catch_warnings(record=True) as shown,
        pytest.raises(RuntimeError, match="the swap failed"),
    ):
        warnings.simplefilter(action)
        la.learner_assessment(fitted, ("drift", "swaps"), random_state=0)
    if action == "always":
        assert ["first" in str(shown[0].message), "second" in str(shown[1].message)] == [True] * 2
        # No report exists to point to.
        assert not any("refit_warnings" in str(item.message) for item in shown)


def test_an_error_filter_raises_after_the_checks_and_keeps_the_report(
    monkeypatch: pytest.MonkeyPatch, fitted: Any
) -> None:
    _inject(
        monkeypatch,
        drift=(("first", PositivityWarning),),
        swaps=(("second", DataWarning),),
    )
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        warnings.simplefilter("error", PositivityWarning)
        with pytest.raises(PositivityWarning, match="first") as caught:
            la.learner_assessment(fitted, ("drift", "swaps"), random_state=0)
    # The other issue was still shown, and the exception holds the finished report.
    assert ["second" in str(item.message) for item in shown] == [True]
    report = caught.value.assessment  # type: ignore[attr-defined]
    assert [check.name for check in report.checks] == ["drift", "swaps"]
    assert report.checks[0].refit_warnings[0].message == "first"


def test_the_report_of_a_curve_keeps_its_route_on_the_exception(
    monkeypatch: pytest.MonkeyPatch, fitted: Any
) -> None:
    """A conditional effect curve reads another fit, and its report names that fit."""
    _inject(monkeypatch, drift=(("first", PositivityWarning),))
    curve = object()
    monkeypatch.setattr(
        families,
        "curve_route",
        lambda result: (fitted, "Read {name}.") if result is curve else None,
    )
    monkeypatch.setattr(families, "curve_estimand", lambda fit: "ate")
    from cleverly.validation import _learner_refusals

    monkeypatch.setattr(_learner_refusals, "learner_tools_refusal", lambda *args: None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(PositivityWarning) as caught:
            la.learner_assessment(curve, ("drift", "swaps"), random_state=0)
    assert caught.value.assessment.route == "Read ate."  # type: ignore[attr-defined]


# ------------------------------------------------------------------ what is not a refit's


def test_a_later_warning_is_shown_and_not_collected(
    monkeypatch: pytest.MonkeyPatch, fitted: Any
) -> None:
    _inject(monkeypatch, drift=(("first", PositivityWarning),))
    report, _ = _run(fitted)
    with pytest.warns(PositivityWarning, match="afterwards"):
        package_warn("afterwards", PositivityWarning)
    assert [record.message for record in report.checks[0].refit_warnings] == ["first"]


def test_a_warning_that_nothing_records_is_shown_at_once() -> None:
    with warnings.catch_warnings(record=True) as shown, collected() as records, muted():
        warnings.simplefilter("always")
        package_warn("a refit", PositivityWarning)
        package_warn("the time ahead", UserWarning, record=False)
    assert [str(item.message) for item in shown] == ["the time ahead"]
    assert [record.message for record in records] == ["a refit"]


def test_the_history_time_warning_comes_before_the_history_work(
    monkeypatch: pytest.MonkeyPatch, fitted: Any
) -> None:
    seen: list[int] = []

    def stopped(*args: Any, **kwargs: Any) -> Any:
        seen.append(len(shown))
        raise RuntimeError("the history work started")

    monkeypatch.setattr(_learner_longitudinal, "HISTORY_WARNING_SECONDS", 0.0)
    monkeypatch.setattr(_density_checks, "history_test", stopped)
    with (
        warnings.catch_warnings(record=True) as shown,
        pytest.raises(RuntimeError, match="the history work started"),
    ):
        warnings.simplefilter("always")
        la.learner_assessment(fitted, ("history",), random_state=0)
    assert seen == [1]
    assert "history test may take about" in str(shown[0].message)
    assert shown[0].filename == __file__


# ------------------------------------------------------------------ nested calls and workers


def test_a_nested_refute_hands_over_its_records() -> None:
    """The subsample and reassignment checks call ``refute()``, whose refits warn too."""
    sparse = _fit(_frame(2000, treated=0.01))
    request: dict[str, Any] = {
        "estimand": "ate",
        "tests": ("random_common_cause",),
        "n_replicates": 3,
        "random_state": 2,
    }
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        with collected() as records, recording(), muted():
            nested = refute(sparse, **request)
    assert shown == []
    assert nested.refit_warnings
    assert [(r.message, r.count) for r in records] == [
        (r.message, r.count) for r in nested.refit_warnings
    ]
    # Control: called by the user, the same refits show their one line per category.
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        refute(sparse, **request)
    assert len(shown) == len({record.category for record in nested.refit_warnings})


def _warn_task(index: int) -> int:
    package_warn(f"task {index}", PositivityWarning)
    return index


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_a_worker_shows_nothing_inside_a_muted_block(
    n_jobs: int, capfd: pytest.CaptureFixture[str]
) -> None:
    """A worker process sees no context variable, and it prints to the shared stderr."""
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        with collected() as records, muted():
            assert map_parallel(_warn_task, [0, 1, 2], n_jobs=n_jobs) == [0, 1, 2]
    assert shown == []
    assert "PositivityWarning" not in capfd.readouterr().err
    assert [record.message for record in records] == ["task 0", "task 1", "task 2"]
