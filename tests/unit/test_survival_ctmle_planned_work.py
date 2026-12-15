"""The collaborative selection's work in ``SurvivalCTMLE``'s ``planned_fits`` (X169-F1).

The selection fits no learner, so the learner-fit count of the preview missed all of its
cost.  The preview now counts the candidate pairs exactly, and the targeting solves and the
Newton fits of the two mechanisms as ranges.  Each check below fits the estimator and holds
the preview to what the fit did: the realized pairs must equal the planned count, and the
realized solves and Newton fits must fall inside the planned ranges.
"""

from __future__ import annotations

import re
import time
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import CausalStudy, CollaborativeTMLEMethod, RegimeMean, TimeToEvent
from cleverly.datasets import make_point_survival
from cleverly.exceptions import CapabilityError
from cleverly.longitudinal import collaborative as module
from cleverly.longitudinal.collaborative import SELECTION_SEARCH, SurvivalCTMLE, greedy_rule
from tests.unit.summary_fixtures._setup_readers import read_planned_fits
from tests.unit.test_survival_ctmle import ARMS, _data, _frame

#: ``(p, n_times, horizons, regimens, selection_folds, n_folds, censoring intercept)``.  A
#: pairwise cover of the factors the counts read: w, horizons, arms (with a second regimen on
#: one arm, which shares that arm's path), the two fold counts, and a panel censored so
#: rarely that a split holds every node.
DESIGNS = (
    (1, 2, None, ARMS, 2, 1, -1.2),
    (3, 3, (1, 2, 3), ARMS, 3, 2, -1.2),
    (2, 3, (2,), ARMS, 2, 2, -1.2),
    (3, 2, None, {"a1": 1, "a0": 0, "b1": 1}, 2, 1, -1.2),
    (2, 3, None, ARMS, 3, 1, -6.0),
    (1, 1, None, ARMS, 2, 2, -1.2),
)


@pytest.fixture
def newton_fits(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, int]]:
    """The Newton fits a fit makes, counted per mechanism as the cache builds them."""
    counts = {"treatment": 0, "censoring": 0}
    treatment, retention = module._Mechanisms._fit_treatment, module._Mechanisms._fit_retention

    def fit_treatment(self: Any, *args: Any) -> Any:
        fits = treatment(self, *args)
        counts["treatment"] += sum(fit is not None for _, fit, _ in fits.parts)
        return fits

    def fit_retention(self: Any, *args: Any) -> Any:
        fits = retention(self, *args)
        counts["censoring"] += sum(fit is not None for _, _, fit, _ in fits.parts)
        return fits

    monkeypatch.setattr(module._Mechanisms, "_fit_treatment", fit_treatment)
    monkeypatch.setattr(module._Mechanisms, "_fit_retention", fit_retention)
    yield counts


def _estimator(
    regimens: Any, horizons: Any, selection_folds: int, n_folds: int, **settings: Any
) -> SurvivalCTMLE:
    return SurvivalCTMLE(
        regimens,
        reference="a0",
        horizons=horizons,
        outcome_learner=LogisticRegression(),
        selection_folds=selection_folds,
        n_folds=n_folds,
        random_state=0,
        **settings,
    )


def _panel(p: int, n_times: int, censoring: float, n: int = 200) -> Any:
    return _data(
        _frame(
            n,
            p,
            p,
            lambda w: 0.4 * w[:, 0],
            lambda w, a, k: -1.5 + 0.3 * a + 0.2 * w[:, -1],
            lambda w, a, k: censoring + 0.3 * w[:, 0],
            n_times=n_times,
        )
    )


@pytest.mark.parametrize("design", DESIGNS)
def test_planned_work_bounds_the_fit(design: tuple[Any, ...], newton_fits: dict[str, int]) -> None:
    p, n_times, horizons, regimens, selection_folds, n_folds, censoring = design
    data = _panel(p, n_times, censoring)
    estimator = _estimator(regimens, horizons, selection_folds, n_folds)
    plan = estimator._planned_fits(data)
    (work,) = plan.search_work
    assert work.name == SELECTION_SEARCH
    assert SELECTION_SEARCH in {name for name, *_ in plan.searches}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = estimator.fit(data)
    assert result.selection is not None
    # Regimens on one arm level share its path: count each (level, horizon) once.
    paths = {
        (regimens[label], horizon): record for (label, horizon), record in result.selection.items()
    }
    assert sum(sum(record.candidate_pairs) for record in paths.values()) == work.pairs
    solves = sum(sum(record.target_solves) for record in paths.values())
    assert work.solves[0] <= solves <= work.solves[1], (solves, work.solves)
    for name, low, high in work.mechanism_fits:
        assert low <= newton_fits[name] <= high, (name, newton_fits[name], low, high)
    if n_times == 1:
        assert {name: high for name, _, high in work.mechanism_fits}["censoring"] == 0


def _realized(
    estimator: SurvivalCTMLE, data: Any, regimens: dict[str, int]
) -> tuple[Any, int, int]:
    """The fit's distinct pairs and solves, one count per (arm level, horizon) path."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = estimator.fit(data)
    assert result.selection is not None
    paths = {
        (regimens[label], horizon): record for (label, horizon), record in result.selection.items()
    }
    pairs = sum(sum(record.candidate_pairs) for record in paths.values())
    solves = sum(sum(record.target_solves) for record in paths.values())
    return result, pairs, solves


def test_one_path_per_branch_plans_the_newton_fits_exactly(newton_fits: dict[str, int]) -> None:
    """With one arm level and one horizon each branch runs one path, so the range closes.

    Both regimens sit on arm 1, so the full branch and each selection fold run a single path,
    and the planned Newton fits are exact.  A count off by one term set (the empty censoring
    fit, an empty treatment fit that is not made, a split count) fails here, where a loose
    range would hide it.
    """
    data = _panel(3, 3, -1.2)
    estimator = SurvivalCTMLE(
        {"a1": 1, "b1": 1},
        reference="b1",
        horizons=(2,),
        outcome_learner=LogisticRegression(),
        selection_folds=3,
        n_folds=2,
        random_state=0,
    )
    (work,) = estimator._planned_fits(data).search_work
    _, pairs, _ = _realized(estimator, data, {"a1": 1, "b1": 1})
    assert pairs == work.pairs == 4 * (1 + 7 * 8 // 2)
    for name, low, high in work.mechanism_fits:
        assert low == high == newton_fits[name], (name, low, high, newton_fits[name])


def test_planned_work_counts_the_covariates_the_fit_keeps(newton_fits: dict[str, int]) -> None:
    """A constant and a duplicate covariate are dropped before the search and before the count."""
    frame = _frame(
        200,
        3,
        3,
        lambda w: 0.4 * w[:, 0],
        lambda w, a, k: -1.5 + 0.3 * a + 0.2 * w[:, -1],
        lambda w, a, k: -1.2 + 0.3 * w[:, 0],
        n_times=3,
    )
    frame["W4"], frame["W5"] = 1.0, frame["W1"]
    with pytest.warns(UserWarning, match="dropped 2 constant or duplicated"):
        data = _data(frame)
    estimator = _estimator(ARMS, (2,), 2, 1)
    (work,) = estimator._planned_fits(data).search_work
    _, pairs, solves = _realized(estimator, data, ARMS)
    assert pairs == work.pairs == 2 * 3 * (1 + 7 * 8 // 2)
    assert work.solves[0] <= solves <= work.solves[1]
    for name, low, high in work.mechanism_fits:
        assert low <= newton_fits[name] <= high, (name, newton_fits[name], low, high)


@pytest.mark.parametrize("w", [1, 3, 6])
def test_solve_range_is_what_the_rule_can_reach(w: int) -> None:
    """The rule's fewest and most scores per path are the ends of the planned solve range.

    Risks that fall at every move accept each first pass, the fewest; risks that never fall
    restart every step, the most.  The two counts per path, times the paths, must equal the
    planned range, so a planned count off by the start or by a factor fails here.
    """
    m = 2 * w + 1
    pools = [[("g1", f"t{i}") for i in range(w)], [("g2", f"c{i}") for i in range(w + 1)]]

    def calls(score: Callable[[Any, Any, int], float]) -> int:
        made = [0]

        def counted(accepted: Any, move: Any, steps: int) -> float:
            made[0] += 1
            return score(accepted, move, steps)

        greedy_rule(pools, counted)
        return made[0]

    fewest = calls(lambda accepted, move, steps: -float(len(accepted) + (move is not None)))
    most = calls(lambda accepted, move, steps: float(len(accepted) + (move is not None)))
    assert (fewest, most) == (1 + m * (m + 1) // 2, 1 + m * (m + 1))
    data = _panel(w, 2, -1.2)
    (work,) = _estimator(ARMS, None, 2, 1)._planned_fits(data).search_work
    paths = 2 * 2 * 3  # arms x horizons x (selection folds + 1)
    assert work.solves == (paths * fewest, paths * most)
    assert work.pairs == paths * fewest


def test_search_work_reads_in_the_summary() -> None:
    plan = _estimator(ARMS, None, 2, 2)._planned_fits(_panel(3, 3, -1.2))
    read_planned_fits(plan, str(plan.summary()))


def test_planned_work_stays_quick_at_the_widest_design() -> None:
    """The R0 design's counts (w = 100, 20 horizons) come from the design, not a search."""
    data = _panel(100, 20, -3.0, n=20_000)
    estimator = _estimator(ARMS, None, 5, 2)
    start = time.perf_counter()
    (work,) = estimator._planned_fits(data).search_work
    assert time.perf_counter() - start < 2.0
    assert work.pairs == 2 * 20 * 6 * (1 + 201 * 202 // 2)
    assert work.solves == (work.pairs, 2 * 20 * 6 * (1 + 201 * 202))


def _three_level_panel() -> Any:
    frame = _frame(200, 4, 2, lambda w: 0.4 * w[:, 0], lambda w, a, k: -1.5, lambda w, a, k: -1.2)
    frame["A"] = np.random.default_rng(4).integers(0, 3, size=len(frame))
    return _data(frame)


@pytest.mark.parametrize(
    ("settings", "panel"),
    [
        ({"step_bound": 0.1}, None),
        ({"stopping": "absolute"}, None),
        ({"iterate": "best"}, None),
        ({}, _three_level_panel),
    ],
    ids=["step_bound", "stopping", "iterate", "three-level treatment"],
)
def test_planned_fits_refuses_what_fit_refuses(
    settings: dict[str, Any], panel: Callable[[], Any] | None
) -> None:
    data = _panel(2, 2, -1.2) if panel is None else panel()
    with pytest.raises(CapabilityError) as fitted:
        _estimator(ARMS, None, 2, 1, **settings).fit(data)
    with pytest.raises(CapabilityError, match=re.escape(str(fitted.value))):
        _estimator(ARMS, None, 2, 1, **settings)._planned_fits(data)


def test_study_route_carries_the_search_work(newton_fits: dict[str, int]) -> None:
    """``CausalStudy.planned_fits`` passes the engine's search work through unchanged."""
    frame, _ = make_point_survival(n=300, seed=4, n_times=3)
    design = TimeToEvent(
        time="time", event="event", treatment="A", baseline=("W1", "W2"), grid=(1, 2, 3)
    )
    study = CausalStudy(frame, design=design)
    settings: dict[str, Any] = {
        "method": CollaborativeTMLEMethod(),
        "outcome_learner": LogisticRegression(),
        "cross_fit": False,
        "random_state": 0,
    }
    target = RegimeMean({"arm1": 1, "arm0": 0}, horizons=(2, 3))
    (work,) = study.planned_fits(target, **settings).search_work
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.estimate(target, **settings)
    records = result.selection
    assert records is not None
    assert sum(sum(record.candidate_pairs) for record in records.values()) == work.pairs
    for name, low, high in work.mechanism_fits:
        assert low <= newton_fits[name] <= high, (name, newton_fits[name], low, high)
