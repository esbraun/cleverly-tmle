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
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import CausalStudy, CollaborativeTMLEMethod, RegimeMean, TimeToEvent
from cleverly.datasets import make_point_survival
from cleverly.exceptions import CapabilityError, CostWarning
from cleverly.longitudinal import _selection_cost
from cleverly.longitudinal import collaborative as module
from cleverly.longitudinal._selection_cost import SplitShape, censoring_terms, path_newton_seconds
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


# ------------------------------------------------------------- the price (X169-F1 items 2-3)


def _path_censoring_terms(w: int, order: tuple[int, ...]) -> int:
    """The censoring terms summed over one path's pairs, the path taking moves in ``order``.

    Moves ``0 .. w - 1`` are treatment terms and ``w .. 2w`` censoring terms.  The start has
    none; at each step every remaining move is scored added to the accepted ones.
    """
    m = 2 * w + 1
    total = 0
    for s in range(m):
        accepted = sum(move >= w for move in order[:s])
        total += sum(accepted + (move >= w) for move in order[s:])
    return total


def _mutated_terms(w: int) -> tuple[int, int]:
    """A deliberate mutation: the move each candidate adds is not counted."""
    v, m = w + 1, 2 * w + 1
    low = sum((m - s) * max(0, s - w) for s in range(m))
    high = sum((m - s) * min(s, v) for s in range(m))
    return low, high


@pytest.mark.parametrize("w", [1, 2, 4])
def test_censoring_terms_bound_every_move_order(w: int) -> None:
    """The bounds hold for every order and are reached by the two extreme orders."""
    low, high = censoring_terms(w)
    m = 2 * w + 1
    treatment_first = tuple(range(m))
    censoring_first = (*range(w, m), *range(w))
    assert _path_censoring_terms(w, treatment_first) == low
    assert _path_censoring_terms(w, censoring_first) == high
    rng = np.random.default_rng(w)
    for _ in range(50):
        order = tuple(int(move) for move in rng.permutation(m))
        assert low <= _path_censoring_terms(w, order) <= high
    # Mutation control: a count that drops the added move misses the extremes.
    assert _mutated_terms(w) != (low, high)


def test_path_newton_sets_match_the_counted_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pricing each Newton fit at one second gives one path's counted distinct sets."""
    monkeypatch.setattr(_selection_cost, "newton_seconds", lambda rows, columns: 1.0)
    for w in (1, 3, 7):
        v = w + 1
        treatment, censoring = path_newton_seconds(w, SplitShape(100, 300, 3))
        assert treatment == w * (w + 1) // 2
        assert censoring == 1 + v * (v + 1) // 2
        assert path_newton_seconds(w, SplitShape(100, 0, 0))[1] == 0.0


@pytest.mark.parametrize("design", DESIGNS[:3])
def test_selection_is_priced_serial_work(design: tuple[Any, ...]) -> None:
    p, n_times, horizons, regimens, selection_folds, n_folds, censoring = design
    plan = _estimator(regimens, horizons, selection_folds, n_folds)._planned_fits(
        _panel(p, n_times, censoring)
    )
    (work,) = plan.serial_work
    assert work.name == "the collaborative selection"
    point, low, high = work.core_seconds
    assert 0.0 < low <= point <= high
    assert work.speedup == 1.0
    assert f"{plan.search_work[0].pairs:,} candidate pairs" in work.why
    assert "horizons=" in work.options and "SurvivalDRTMLE" in work.options


def test_price_grows_with_the_units_and_the_horizons() -> None:
    """A wider panel or more horizons cost more; the count's growth carries into the price."""
    small = _estimator(ARMS, (1,), 2, 1)._planned_fits(_panel(3, 3, -1.2))
    horizons = _estimator(ARMS, None, 2, 1)._planned_fits(_panel(3, 3, -1.2))
    units = _estimator(ARMS, (1,), 2, 1)._planned_fits(_panel(3, 3, -1.2, n=800))
    base = small.serial_core_hours
    assert base is not None
    assert horizons.serial_core_hours is not None and units.serial_core_hours is not None
    assert horizons.serial_core_hours[0] > 2.5 * base[0]
    assert units.serial_core_hours[0] > 3.0 * base[0]


def test_r0_price_states_its_extrapolation() -> None:
    """At R0's width the price is marked extrapolated and runs to thousands of core-hours."""
    (point, low, high), extrapolated = _selection_cost.selection_core_seconds(
        n=100_000,
        n_times=20,
        levels=2,
        w=100,
        pairs=4_872_480,
        solves=(4_872_480, 9_744_720),
        paths=240,
        splits=[_selection_cost.SplitShape(90_000, 1_000_000, 20)] * 15,
        fits_per_set=((1.0, 39.0), (1.0, 39.0)),
    )
    assert extrapolated
    assert 1_000 * 3600 < low <= point <= high


@pytest.fixture
def dear(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each targeting solve costs an hour, so any selection passes the warning line."""
    monkeypatch.setattr(_selection_cost, "SOLVE", (3600.0, 0.0))


def _cost_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(item.message) for item in caught if issubclass(item.category, CostWarning)]


@pytest.mark.usefixtures("dear")
def test_a_dear_selection_warns_once_before_it_runs_with_any_learner() -> None:
    data = _panel(2, 2, -1.2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _estimator(ARMS, None, 2, 1).fit(data)
    (text,) = _cost_warnings(caught)
    assert text.startswith("The collaborative selection is estimated at")
    assert "on one core whatever the fit has" in text
    assert "horizons=" in text and "LTMLE" in text and "SurvivalDRTMLE" in text
    assert text.endswith("Price a change with planned_fits() before fitting.")


def test_the_warning_moves_no_number(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the line crossed, the fit's estimates, warnings and selection equal a quiet fit."""
    data = _panel(2, 2, -1.2)
    with warnings.catch_warnings(record=True) as quiet_caught:
        warnings.simplefilter("always")
        quiet = _estimator(ARMS, None, 2, 2).fit(data)
    assert not _cost_warnings(quiet_caught)
    monkeypatch.setattr(_selection_cost, "SOLVE", (3600.0, 0.0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warned = _estimator(ARMS, None, 2, 2).fit(data)
    assert len(_cost_warnings(caught)) == 1
    pd.testing.assert_frame_equal(warned.to_frame(), quiet.to_frame())
    assert warned.fit_warnings == quiet.fit_warnings
    assert warned.selection is not None and quiet.selection is not None
    for key, record in quiet.selection.items():
        pd.testing.assert_frame_equal(
            pd.DataFrame(warned.selection[key].to_frame()), pd.DataFrame(record.to_frame())
        )


@pytest.mark.usefixtures("dear")
def test_the_study_route_warns_once() -> None:
    frame, _ = make_point_survival(n=200, seed=4, n_times=2)
    design = TimeToEvent(
        time="time", event="event", treatment="A", baseline=("W1", "W2"), grid=(1, 2)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CausalStudy(frame, design=design).estimate(
            RegimeMean({"arm1": 1, "arm0": 0}, horizons=(2,)),
            method=CollaborativeTMLEMethod(),
            outcome_learner=LogisticRegression(),
            cross_fit=False,
            random_state=0,
        )
    (text,) = _cost_warnings(caught)
    assert "collaborative selection" in text
