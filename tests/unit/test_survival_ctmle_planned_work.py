"""The collaborative selection's work in ``SurvivalCTMLE``'s ``planned_fits`` (X169-F1).

The selection fits no learner, so the learner-fit count of the preview missed all of its
cost.  The preview now counts the candidate pairs exactly, and the targeting solves and the
Newton fits of the two mechanisms as ranges.  Each check below fits the estimator and holds
the preview to what the fit did: the realized pairs must equal the planned count, and the
realized solves and Newton fits must fall inside the planned ranges.
"""

from __future__ import annotations

import re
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
from cleverly.longitudinal._selection_cost import SplitShape, censoring_moves, winner_terms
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


def test_planned_work_of_the_widest_design_runs_no_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The R0 design's counts (w = 100, 20 horizons) come from the design, not a search."""

    def searched(*args: Any) -> Any:
        pytest.fail("the preview ran the greedy search")

    monkeypatch.setattr(module, "greedy_rule", searched)
    data = _panel(100, 20, -3.0, n=20_000)
    estimator = _estimator(ARMS, None, 5, 2)
    (work,) = estimator._planned_fits(data).search_work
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


def _path_moves(w: int, order: tuple[int, ...]) -> tuple[tuple[int, int], int]:
    """``((trials, terms), kept)`` of one path that takes its moves in ``order``.

    Moves ``0 .. w - 1`` are treatment terms and ``w .. 2w`` censoring terms.  Each pass tries
    every remaining move beside the accepted ones: ``trials`` counts the censoring moves tried,
    ``terms`` their censoring terms, and ``kept`` the censoring terms of the passes' winners.
    """
    trials = terms = kept = 0
    for s in range(2 * w + 1):
        accepted = sum(move >= w for move in order[:s])
        tried = sum(move >= w for move in order[s:])
        trials += tried
        terms += tried * (accepted + 1)
        kept += accepted + (order[s] >= w)
    return (trials, terms), kept


@pytest.mark.parametrize("w", [1, 2, 4])
def test_censoring_moves_bound_every_move_order(w: int) -> None:
    """The bounds hold for every order, and an order reaches each of them."""
    fewest, most = censoring_moves(w)
    low, high = winner_terms(w)
    m = 2 * w + 1
    (trials, _), kept = _path_moves(w, tuple(range(m)))
    assert (trials, kept) == (most[0], low)
    assert _path_moves(w, (*range(w, m), *range(w))) == (fewest, high)
    # The treatment moves in the middle of the censoring moves try the most terms.
    middle = w + w // 2
    assert _path_moves(w, (*range(w, middle), *range(w), *range(middle, m)))[0][1] == most[1]
    rng = np.random.default_rng(w)
    for _ in range(50):
        order = tuple(int(move) for move in rng.permutation(m))
        (trials, terms), kept = _path_moves(w, order)
        assert fewest[0] <= trials <= most[0]
        assert fewest[1] <= terms <= most[1]
        assert low <= kept <= high


def test_the_price_counts_the_trials_and_positions_of_the_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With each call of one kind at a second and the others free, the price is that count."""
    w, m = 3, 7
    kinds = {
        "trial_seconds": ("trial", (m * (m + 1) // 2,) * 2),
        "retention_seconds": ("retention", tuple(count for count, _ in censoring_moves(w))),
        "solve_seconds": ("solve", (1 + m,) * 2),
        "build_seconds": ("build", (1 + m,) * 2),
    }
    spread = dict.fromkeys(_selection_cost.SPREAD, (1.0, 1.0))
    monkeypatch.setattr(_selection_cost, "SPREAD", spread)
    for priced, (_, (fewest, most)) in kinds.items():
        with monkeypatch.context() as patch:
            for name in kinds:
                cost = float(name == priced)
                patch.setattr(_selection_cost, name, lambda *_, cost=cost: cost)
            seconds, _ = _selection_cost.selection_core_seconds(
                n=100,
                n_times=4,
                levels=2,
                w=w,
                horizons=(2, 4),
                paths=6,
                branch_paths=2,
                splits=[SplitShape(0, 0, 3)],
            )
        assert seconds == (3.0 * (fewest + most), 6.0 * fewest, 12.0 * most), priced


def test_the_price_reads_the_columns_and_the_spread_of_each_term(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A term that costs its own columns or rows sums them, and each has its own spread."""
    w, nodes = 3, 4
    names = ("trial_seconds", "retention_seconds", "solve_seconds", "build_seconds")
    spread = {term: (1 / k, float(k)) for k, term in enumerate(_selection_cost.SPREAD, start=2)}
    monkeypatch.setattr(_selection_cost, "SPREAD", spread)
    split = SplitShape(10, 1_000, nodes)

    def price(priced: str, cost: Any) -> tuple[float, ...]:
        with monkeypatch.context() as patch:
            for name in names:
                patch.setattr(_selection_cost, name, lambda *_: 0.0)
            patch.setattr(_selection_cost, "newton_seconds", lambda *_, stacked: 0.0)
            patch.setattr(_selection_cost, priced, cost)
            return _selection_cost.selection_core_seconds(
                n=100,
                n_times=6,
                levels=2,
                w=w,
                horizons=(4,),
                paths=1,
                branch_paths=1,
                splits=[split],
            )[0]

    def expected(term: str, fewest: float, most: float) -> Any:
        low, high = spread[term]
        return pytest.approx(((fewest + most) / 2, low * fewest, 2 * high * most))

    fewest, most = (nodes * moves + terms for moves, terms in censoring_moves(w))
    columns = price("retention_seconds", lambda n, horizon, columns: columns)
    assert columns == expected("retention", fewest, most)
    kept = price("build_seconds", lambda cells, terms: terms)
    assert kept == expected("build", *winner_terms(w))
    # Whole fits read every node and level, whatever the horizon.
    cells = price("build_seconds", lambda cells, terms: cells)
    assert cells == expected("build", 8 * 100 * 6 * 2, 8 * 100 * 6 * 2)
    whole = price("solve_seconds", lambda n, n_times: n * n_times)
    assert whole == expected("solve", 8 * 100 * 6, 8 * 100 * 6)
    assert price("trial_seconds", lambda *_: 1.0) == expected("trial", 28, 28)
    assert price("solve_seconds", lambda *_: 1.0) == expected("solve", 8, 8)
    # One path per branch fixes the Newton fits: 6 treatment sets and 11 censoring sets.
    for term, stacked, sets in (("treatment_newton", False, 6), ("censoring_newton", True, 11)):
        seconds = price("newton_seconds", lambda *_, stacked, on=stacked: float(stacked == on))
        low, high = spread[term]
        assert seconds == pytest.approx((sets, low * sets, high * sets)), term


#: One timing per term of the calibration (plans ``rows/X140/price/calibration``, n = 8,000,
#: w = 20): each lies within a factor of 2 of its price, so a price moved fourfold does not.
TIMED = (
    ("trial", _selection_cost.trial_seconds(8_000, 20), 0.0525),
    ("retention", _selection_cost.retention_seconds(8_000, 20, 30), 0.0067),
    ("solve", _selection_cost.solve_seconds(8_000, 20), 0.118),
    ("build", _selection_cost.build_seconds(320_000, 10), 0.0672),
    ("treatment_newton", _selection_cost.newton_seconds(8_000, 12, stacked=False), 0.00544),
    ("censoring_newton", _selection_cost.newton_seconds(89_617, 30, stacked=True), 0.233),
    # The check cell (n = 100,000, w = 100), where the treatment law prices half of this.
    ("censoring_newton", _selection_cost.newton_seconds(1_113_938, 120, stacked=True), 33.3),
)


@pytest.mark.parametrize(
    "term, priced, measured", TIMED, ids=lambda v: v if isinstance(v, str) else ""
)
def test_each_term_prices_a_calibration_timing(term: str, priced: float, measured: float) -> None:
    assert term in _selection_cost.SPREAD
    assert priced / 2 <= measured <= 2 * priced


def test_a_trial_is_priced_by_its_horizon() -> None:
    def point(horizons: tuple[int, ...]) -> float:
        return _selection_cost.selection_core_seconds(
            n=30_000,
            n_times=20,
            levels=2,
            w=20,
            horizons=horizons,
            paths=6,
            branch_paths=1,
            splits=[SplitShape(0, 0, 3)],
        )[0][0]

    assert point((5,)) < 0.6 * point((20,))


def test_newton_sets_match_the_counted_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pricing each Newton fit at one second gives the distinct sets the count states."""
    monkeypatch.setattr(_selection_cost, "newton_seconds", lambda rows, columns, *, stacked: 1.0)
    for w in (1, 3, 7):
        v = w + 1
        split = [SplitShape(100, 300, 3)]
        fewest = _selection_cost.newton_core_seconds(w, split, 4, most=False)
        assert fewest == (w * (w + 1) // 2, 1 + v * (v + 1) // 2)
        assert _selection_cost.newton_core_seconds(w, split, 1, most=True) == fewest
        most = _selection_cost.newton_core_seconds(w, split, 10**6, most=True)
        # With unboundedly many paths every non-empty treatment set and every censoring set.
        assert most == (2**w - 1, 2**v)
        assert _selection_cost.newton_core_seconds(w, [SplitShape(100, 0, 0)], 4, most=True)[1] == 0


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
    """At R0's width the price is marked extrapolated and runs to hundreds of core-hours at least."""
    (point, low, high), extrapolated = _selection_cost.selection_core_seconds(
        n=100_000,
        n_times=20,
        levels=2,
        w=100,
        horizons=range(1, 21),
        paths=240,
        branch_paths=40,
        splits=[SplitShape(90_000, 1_000_000, 20)] * 15,
    )
    assert extrapolated
    assert 300 * 3600 < low <= point <= high
    # Wide at modest n is past the cells calibrated at w = 100 only for n T = 40,000.
    assert _selection_cost.extrapolates(32_000 * 20, 100)
    assert not _selection_cost.extrapolates(32_000 * 20, 50)
    assert not _selection_cost.extrapolates(2_000 * 20, 100)


@pytest.fixture
def realized(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The ``(rows, columns, stacked)`` of every Newton fit the fit makes, its candidate
    builds, and the shapes the price read."""
    seen: dict[str, Any] = {"newton": [], "builds": 0, "positions": 0, "price": {}}
    newton, blocked = module._newton, module._newton_blocked
    candidate, price = module._Mechanisms.candidate, module.selection_core_seconds

    def fit_dense(design: Any, target: Any, weights: Any) -> Any:
        seen["newton"].append((design.shape[0], design.shape[1] + 1, False))
        return newton(design, target, weights)

    def fit_blocked(design: Any, target: Any, weights: Any) -> Any:
        seen["newton"].append((design.n_rows, design.n_columns, True))
        return blocked(design, target, weights)

    def build(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen["builds"] += 1
        return candidate(self, *args, **kwargs)

    def priced(**kwargs: Any) -> Any:
        seen["price"] = kwargs
        return price(**kwargs)

    monkeypatch.setattr(module, "_newton", fit_dense)
    monkeypatch.setattr(module, "_newton_blocked", fit_blocked)
    monkeypatch.setattr(module._Mechanisms, "candidate", build)
    monkeypatch.setattr(module, "selection_core_seconds", priced)
    path = module._HazardSelector.path

    def search(self: Any, plan: Any, horizon: int, branch: str, *args: Any) -> Any:
        out = path(self, plan, horizon, branch, *args)
        seen["positions"] += self.counts[(plan.label, int(horizon), branch)].full
        return out

    monkeypatch.setattr(module._HazardSelector, "path", search)
    return seen


def _newton_range(price: dict[str, Any], splits: Any = None) -> tuple[float, float]:
    shapes = price["splits"] if splits is None else splits
    return (
        sum(
            _selection_cost.newton_core_seconds(
                price["w"], shapes, price["branch_paths"], most=False
            )
        ),
        sum(
            _selection_cost.newton_core_seconds(
                price["w"], shapes, price["branch_paths"], most=True
            )
        ),
    )


@pytest.mark.parametrize("design", DESIGNS)
def test_price_reads_the_work_the_fit_does(
    design: tuple[Any, ...], realized: dict[str, Any]
) -> None:
    """The fit's own Newton fits, priced call by call, lie in the planned Newton range, and
    it builds one candidate per position (plus the assembled mechanism's), not one per trial."""
    p, n_times, horizons, regimens, selection_folds, n_folds, censoring = design
    data = _panel(p, n_times, censoring)
    estimator = _estimator(regimens, horizons, selection_folds, n_folds)
    estimator._planned_fits(data)
    price = realized["price"]
    reported = range(1, n_times + 1) if horizons is None else horizons
    assert list(price["horizons"]) == list(reported)
    assert price["levels"] == 2
    realized["newton"].clear()
    realized["builds"] = realized["positions"] = 0
    _, _, solves = _realized(estimator, data, regimens)
    spent = sum(
        _selection_cost.newton_seconds(rows, columns, stacked=stacked)
        for rows, columns, stacked in realized["newton"]
    )
    low, high = _newton_range(price)
    assert low * (1 - 1e-9) <= spent <= high * (1 + 1e-9), (low, spent, high)
    assert realized["positions"] <= realized["builds"] <= realized["positions"] + 2
    assert realized["positions"] < solves
    # Mutation control: a price that leaves out the selection folds' splits misses the work.
    outer = 1 if n_folds == 1 else n_folds
    assert _newton_range(price, price["splits"][:outer])[1] < spent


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
    assert text.count("planned_fits()") == 1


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


@pytest.mark.usefixtures("dear")
def test_the_warning_comes_before_the_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    warned_before: list[bool] = []
    selection = module.run_selection

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        def run(*args: Any, **kwargs: Any) -> Any:
            warned_before.append(bool(_cost_warnings(caught)))
            return selection(*args, **kwargs)

        monkeypatch.setattr(module, "run_selection", run)
        _estimator(ARMS, (1,), 2, 1).fit(_panel(2, 2, -1.2))
    assert warned_before == [True]
    assert len(_cost_warnings(caught)) == 1


def test_a_nested_refit_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    """A refutation's refit repeats a fit already checked, so it does not warn again."""
    data = _panel(2, 2, -1.2)
    estimator = _estimator(ARMS, (1,), 2, 1)
    monkeypatch.setattr(_selection_cost, "SOLVE", (3600.0, 0.0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.refit(data)
    assert not _cost_warnings(caught)
    # Mutation control: the same estimator's fit does warn.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(data)
    assert len(_cost_warnings(caught)) == 1
