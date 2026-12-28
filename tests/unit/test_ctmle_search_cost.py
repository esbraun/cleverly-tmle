"""A large C-TMLE candidate search states its fit count before it runs (X153-F2).

The default greedy search at 100,000 rows and 100 covariates (355 encoded columns) plans about
1.6 million top-level treatment-learner fits, and no price of the default library covered
them, so the fit ran for about 20 hours with no statement. The cost check now reads the
search's own count from the fit's plan, whatever the learners are, and raises one
:class:`~cleverly.CostWarning` above :data:`~cleverly.estimators.ctmle.SEARCH_FIT_LINE`.
The line is lowered here so a small fit crosses it.
"""

from __future__ import annotations

import dataclasses
import types
import warnings
from typing import Any, cast

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

import cleverly
from cleverly import _cost_check
from cleverly.estimators import CTMLE
from cleverly.estimators import ctmle as ctmle_module
from cleverly.learners import GLM
from tests.unit.test_ctmle_cache_retention import COVARIATES, Strategy, _fit, _frame


@pytest.fixture
def plans(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The plan records the statement read, with the line lowered to ten fits."""
    monkeypatch.setattr(ctmle_module, "SEARCH_FIT_LINE", 10)
    held: list[Any] = []
    statement = ctmle_module.CTMLE._cost_search_statement

    def spy(self: Any, record: Any) -> Any:
        held.append(record)
        return statement(self, record)

    monkeypatch.setattr(ctmle_module.CTMLE, "_cost_search_statement", spy)
    return held


def _search(record: Any) -> tuple[str, int, bool, int]:
    return next(e for e in record.searches if e[0] == ctmle_module._SEARCH_NAME)


@pytest.mark.parametrize("strategy", ["greedy", "ordered", "discrete"])
def test_the_warning_comes_before_any_search_and_states_the_planned_count(
    monkeypatch: pytest.MonkeyPatch, plans: list[Any], strategy: Strategy
) -> None:
    searched: list[Any] = []
    init = ctmle_module._Selector.__init__

    def registering_init(self: Any, *args: Any, **kwargs: Any) -> None:
        searched.append(self)
        init(self, *args, **kwargs)

    monkeypatch.setattr(ctmle_module._Selector, "__init__", registering_init)
    with warnings.catch_warnings():
        warnings.simplefilter("error", cleverly.CostWarning)
        with pytest.raises(cleverly.CostWarning) as raised:
            _fit(_frame(), strategy)
    assert not searched
    _, _, early, fits = _search(plans[-1])
    assert not early
    message = str(raised.value)
    assert f"plans {fits:,} top-level treatment-learner fits" in message
    assert "planned_fits()" in message
    if strategy == "greedy":
        p = len(COVARIATES)
        assert f"fits {p * (p + 1) // 2:,} covariate sets" in message
        assert "strategy='ordered'" in message


def test_a_patience_search_states_an_upper_bound(plans: list[Any]) -> None:
    with pytest.warns(cleverly.CostWarning, match="plans up to ") as caught:
        _fit(_frame(), "greedy", patience=2)
    assert _search(plans[-1])[2]
    costs = [w for w in caught if w.category is cleverly.CostWarning]
    assert len(costs) == 1
    assert "patience=" not in str(costs[0].message).split("Cheaper options")[-1]


def test_a_search_under_the_line_is_silent() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", cleverly.CostWarning)
        _fit(_frame(), "greedy")


def test_a_nested_fit_and_a_refit_do_not_warn(plans: list[Any]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", cleverly.CostWarning)
        with _cost_check.marked():
            _fit(_frame(), "greedy")
    with pytest.warns(cleverly.CostWarning):
        estimator = CTMLE(
            outcome_learner=GLM(family="binomial"),
            treatment_learner=LogisticRegression(max_iter=1000),
            n_folds=2,
            random_state=5,
            estimands=("ate",),
            strategy="ordered",
        )
        result = estimator.fit(_frame(), outcome="Y", treatment="A").single()
    data = estimator._prepare(
        _frame(),
        outcome="Y",
        treatment="A",
        covariates=None,
        delta=None,
        weights=None,
        id=None,
        intermediate=None,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", cleverly.CostWarning)
        refit = estimator.refit(data)
    assert refit.estimate.psi == result.estimate.psi


def test_the_check_changes_no_number(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _frame()
    plain = _fit(frame, "greedy")
    monkeypatch.setattr(ctmle_module, "SEARCH_FIT_LINE", 10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cleverly.CostWarning)
        warned = _fit(frame, "greedy")
    assert plain.estimate.psi == warned.estimate.psi
    assert plain.estimate.influence_curve.tobytes() == warned.estimate.influence_curve.tobytes()
    a, b = plain.extra["ctmle"], warned.extra["ctmle"]
    for field in dataclasses.fields(a):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if field.name == "folds":
            np.testing.assert_array_equal(x.assignment, y.assignment)
        elif isinstance(x, np.ndarray):
            assert x.tobytes() == y.tobytes()
        else:
            assert x == y, field.name


def test_a_priced_warning_and_the_search_statement_are_one_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the default library's price also passes its line, the fit raises one warning, the
    search statement first."""
    from cleverly.learners import _cost

    record = types.SimpleNamespace(
        searches=((ctmle_module._SEARCH_NAME, 7, False, 200_000),),
        notes=(),
        default_core_hours=(2.0, 3.0),
        serial_core_hours=None,
    )
    monkeypatch.setattr(_cost, "COSTS", {"stub": object()})
    monkeypatch.setattr(_cost_check, "_plan_quietly", lambda plan: cast(Any, record))
    monkeypatch.setattr(_cost_check, "may_use_default", lambda estimator: True)
    monkeypatch.setattr(_cost_check, "fit_cores", lambda estimator: 1)
    monkeypatch.setattr(_cost_check, "best_wall_hours", lambda *args, **kwargs: 5.0)
    monkeypatch.setattr(_cost, "warning_text", lambda *args, **kwargs: "PRICED.")
    with pytest.warns(cleverly.CostWarning) as caught:
        _cost_check.check(CTMLE(strategy="greedy"), lambda: cast(Any, record))
    costs = [w for w in caught if w.category is cleverly.CostWarning]
    assert len(costs) == 1
    text = str(costs[0].message)
    assert text.startswith("This C-TMLE fit (strategy='greedy') plans 200,000")
    assert text.endswith("PRICED.")


def test_encoded_search_examples() -> None:
    from pathlib import Path

    import pandas as pd

    reference = (
        Path(__file__).parents[2] / "docs/technical-reference/collaborative-tmle.md"
    ).read_text(encoding="utf8")
    rng = np.random.default_rng(1)
    for numeric, levels in [(1, [4, 2]), (90, list(range(5, 51, 5))), (87, [2]), (89, [])]:
        frame = pd.DataFrame({f"w{i}": rng.normal(size=500) for i in range(numeric)})
        for i, k in enumerate(levels):
            frame[f"c{i}"] = (np.arange(500) % k).astype(str)
        names = list(frame)
        frame["a"], frame["y"] = rng.integers(2, size=(2, 500))
        est = CTMLE(
            estimands=["ate"],
            random_state=0,
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
        )
        plan = est._planned_fits(frame, outcome="y", treatment="a", covariates=names)
        width = numeric + sum(k - 1 for k in levels)
        fits = width * (width + 1) // 2 * 25
        assert _search(plan)[3] == fits
        assert plan.total_fits == fits + 25
        assert (est._cost_search_statement(plan) is not None) == (fits > 100_000)
        if len(levels) > 1:
            assert f"{plan.total_fits:,}" in reference
