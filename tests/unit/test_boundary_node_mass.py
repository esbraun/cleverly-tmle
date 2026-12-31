"""What a fit hands to the boundary-node supplement, and what the wider variance moves (X353).

The first part reads the mass of a held cell against the plug-in of the reported hazards, and
against a hand count on an iterated-mean fit.  The second reads each variance route.  The last
holds the statuses: the rule for treatment histories that no unit followed reads the variance it
read before.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression

import cleverly
from cleverly import ReplicateDesign
from cleverly.estimators.serialize import dumps, loads
from cleverly.inference import node_variance as node_module
from cleverly.inference import results as results_module
from cleverly.inference import unseen_history
from cleverly.interventions import Shift, Stochastic
from cleverly.longitudinal import LTMLE, DynamicRegimen, LongitudinalData
from cleverly.longitudinal import estimator as estimator_module
from cleverly.longitudinal import hazard as hazard_module
from cleverly.longitudinal import sequential as sequential_module
from tests.discrete_law_point_survival import CellMeans

from . import test_hazard_limit_targets as limit_targets
from ._boundary_node_support import limit
from ._source_mutation import mutate
from ._unseen_history_support import (
    LATE_COLUMNS,
    UNSEEN,
    drawn,
    late_plan,
    late_start,
    logistic,
    quiet,
    share_of,
)

# ------------------------------------------------------- the mass against the plug-in


def _dropout(frame: dict[str, Any], visits: int, hazard: Any, rng: Any) -> pd.DataFrame:
    """Add censoring and events of ``hazard(k, frame)`` to a wide frame of ``visits`` visits."""
    n = len(frame["W"])
    alive = np.ones(n, dtype=bool)
    for k in range(1, visits + 1):
        if f"A{k}" in frame:
            frame[f"A{k}"] = np.where(alive, frame[f"A{k}"], np.nan)
        stays = rng.random(n) > 0.05
        event = rng.random(n) < hazard(k, frame)
        frame[f"C{k}"] = np.where(alive, stays, np.nan).astype(float)
        frame[f"Y{k}"] = np.where(alive & stays, event, np.nan).astype(float)
        alive = alive & stays & ~event
    return pd.DataFrame(frame)


def _hazard_fit(regimen: Any, frame: Any, columns: dict[str, Any], **options: Any) -> Any:
    settings: dict[str, Any] = {
        "survival_model": "hazard",
        "outcome_learner": logistic(),
        "treatment_learner": logistic(),
        "censoring_learner": logistic(),
        "n_folds": 1,
        "random_state": 0,
        "simultaneous": False,
    }
    return quiet(lambda: LTMLE({"plan": regimen}, **settings | options).fit(frame, **columns))


def _columns(visits: int, treatment: Any) -> dict[str, Any]:
    return {
        "outcome": [f"Y{k}" for k in range(1, visits + 1)],
        "censoring": [f"C{k}" for k in range(1, visits + 1)],
        "treatment": treatment,
        "baseline": ["W"],
    }


def _path_policy(**options: Any) -> Any:
    """A policy that draws at three visits; the untreated after treatment have no event."""
    rng = np.random.default_rng(11)
    n = 900
    w = rng.integers(0, 2, n).astype(float)
    frame: dict[str, Any] = {"W": w}
    for k in (1, 2, 3):
        frame[f"A{k}"] = (rng.random(n) < 0.35 + 0.3 * w).astype(float)
    data = _dropout(
        frame,
        3,
        lambda k, d: np.where((k >= 2) & (d["A1"] == 1) & (d["A2"] == 0), 0.0, 0.2),
        rng,
    )
    plan = DynamicRegimen(
        "plan",
        (
            drawn(lambda h: share_of(0.2 + 0.5 * np.asarray(h["W"]), h), "first"),
            drawn(lambda h: share_of(np.where(np.asarray(h["A1"]) == 1, 0.6, 0.3), h), "second"),
            drawn(lambda h: share_of(0.5, h), "third"),
        ),
    )
    return _hazard_fit(plan, data, _columns(3, ["A1", "A2", "A3"]), **options)


def _three_levels(**options: Any) -> Any:
    """One treatment of three levels held over four visits; level 2 has no event at 2 and 3."""
    rng = np.random.default_rng(12)
    n = 700
    w = rng.integers(0, 2, n).astype(float)
    a = rng.choice(3, n, p=[0.5, 0.35, 0.15])
    data = _dropout(
        {"W": w, "A": a}, 4, lambda k, d: np.where((a == 2) & np.isin(k, (2, 3)), 0.0, 0.2), rng
    )

    def density(h: Any) -> np.ndarray:
        top = 0.1 + 0.3 * np.asarray(h["W"], dtype=float)
        return np.column_stack([1.0 - top, 0.0 * top, top])

    plan = Stochastic(density, "plan", density_kind="known")
    return _hazard_fit(plan, data, _columns(4, "A"), **options)


def _two_causes(full: bool) -> Any:
    """Two causes; at visit 2 every treated unit at risk has an event, or none has."""
    rng = np.random.default_rng(13)
    n = 700
    w, a = rng.integers(0, 2, n), rng.integers(0, 2, n)
    time = rng.integers(1, 4, n).astype(float)
    event = rng.choice([0, 1, 2], n, p=[0.3, 0.35, 0.35])
    if full:
        there = (a == 1) & (time >= 2)
        time[there], event[there] = 2.0, rng.choice([1, 2], int(there.sum()))
    else:
        event[(a == 1) & (time == 2)] = 0
    data = LongitudinalData.from_time_to_event(
        pd.DataFrame({"time": time, "event": event, "A": a, "W": w}),
        time="time",
        event="event",
        treatment="A",
        baseline=["W"],
        grid=[1, 2],
        causes={1: "c1", 2: "c2"},
    )
    return _hazard_fit(1, data, {})


def _dose() -> Any:
    """A shift of a continuous dose, whose observed slot has probability zero."""
    rng = np.random.default_rng(14)
    n = 500
    frame = {"W": rng.integers(0, 2, n).astype(float), "D": rng.uniform(0, 2, n)}
    data = _dropout(frame, 3, lambda k, d: np.full(n, 0.0 if k == 2 else 0.2), rng)
    columns = _columns(3, "D") | {"continuous_treatment": ["D"]}
    return _hazard_fit(Shift(0.5, cap=1.8), data, columns)


FITS: dict[str, Any] = {
    "policy over visits": _path_policy,
    "policy over visits, one step": lambda: _path_policy(targeting="one_step"),
    "three levels": _three_levels,
    "three levels, one step": lambda: _three_levels(targeting="one_step"),
    "ratio trim": lambda: _three_levels(ratio_trim=0.9),
    "held at one": lambda: _two_causes(True),
    "two causes held at zero": lambda: _two_causes(False),
    "continuous dose": _dose,
}


def _all_cause(hazards: np.ndarray, q: np.ndarray, weights: np.ndarray, horizon: int) -> float:
    """The plug-in all-cause risk, from the hazards and nothing else of the walk."""
    surviving = np.prod(1.0 - hazards[:, :horizon].sum(axis=3), axis=1)
    return float(np.mean(weights * np.sum(q * (1.0 - surviving), axis=1)))


def _slots(inputs: Any, cell: Any) -> np.ndarray:
    """``(n, L)`` the levels or slots whose hazard at the node is the cell's."""
    k = cell.time - 1
    if inputs.cells is None:
        key = np.unique(inputs.observed[cell.rows])
        return np.broadcast_to(np.arange(inputs.n_levels) == key, inputs.q[0].shape)
    if inputs.cells.ndim == 3:
        (key,) = np.unique(inputs.observed_cells[cell.rows, k])
        return np.asarray(inputs.cells[:, k] == key)
    (key,) = np.unique(inputs.cells[np.arange(inputs.n), inputs.observed][cell.rows])
    return np.asarray(inputs.cells == key)


def _plugin_changes(name: str, monkeypatch: pytest.MonkeyPatch) -> list[tuple[bool, float, float]]:
    """For each held cell of each horizon: whether it is the last node, the change, ``d M``."""
    seen: list[Any] = []
    shipped = hazard_module._reported_cells

    def capture(state: Any, inputs: Any, horizons: Any) -> Any:
        cells = shipped(state, inputs, horizons)
        seen.append((state, inputs, cells))
        return cells

    monkeypatch.setattr(hazard_module, "_reported_cells", capture)
    FITS[name]()
    out, d = [], 0.125
    for state, inputs, cells in seen:
        for (r, horizon), found in cells.items():
            for cell in found:
                assert cell.mass is not None
                before = np.array(state.hazards)
                after = before.copy()
                slots = _slots(inputs, cell)
                # Move the held event probability by d, split evenly over the causes.
                step = -before[:, cell.time - 1] * d if cell.value == 1.0 else d / before.shape[3]
                after[:, cell.time - 1] += np.where(slots[:, :, None], step, 0.0)
                change = _all_cause(after, inputs.q[r], inputs.weights, horizon) - _all_cause(
                    before, inputs.q[r], inputs.weights, horizon
                )
                out.append(
                    (cell.time == horizon, abs(change), d * float(cell.mass.sum()) / inputs.n)
                )
    return out


@pytest.mark.parametrize("name", FITS)
def test_the_mass_is_the_change_of_the_plug_in(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Moving the held hazard by d moves the risk by d times the mass, or less at a node before."""
    changes = _plugin_changes(name, monkeypatch)
    assert any(last for last, _, _ in changes)
    for last, change, mass in changes:
        assert mass > 0.0
        if last:
            assert change == pytest.approx(mass, abs=1e-10)
        else:
            assert 0.0 < change <= mass * (1.0 + 1e-12)


@pytest.mark.parametrize(
    ("name", "edit"),
    [
        ("policy over visits", ("survival[:, k - 1]", "survival[:, 0] * 0.0 + share")),
        ("three levels", ("share if k == 0 else share * survival[:, k - 1]", "share")),
        ("three levels", ("survival[:, k - 1]", "survival[:, k - 2]")),
        ("policy over visits", ("np.where(chosen, q, 0.0)", "np.where(chosen, 1.0, 0.0)")),
        ("continuous dose", ("chosen = np.broadcast_to(slots, q.shape)", "chosen = (slots & 0)")),
        ("two causes held at zero", ("before.sum(axis=1)", "cell.terms * before.sum(axis=1)")),
    ],
    ids=["share twice", "no survival", "early survival", "no share", "slots", "terms"],
)
def test_a_wrong_mass_is_caught(
    name: str, edit: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    mutate(monkeypatch, hazard_module, hazard_module.HazardInputs, "_weighed", [edit])
    try:
        changes = _plugin_changes(name, monkeypatch)
    except AssertionError:
        return
    assert any(last and change != pytest.approx(mass, abs=1e-10) for last, change, mass in changes)


@pytest.mark.parametrize("name", ["policy over visits", "three levels", "held at one"])
def test_the_order_of_a_follower_is_its_clever_weight(name: str) -> None:
    """No bound binds here, so the weight at the plan is the coefficient of each follower."""
    result = FITS[name]()
    found = 0
    for fit in result.fits.values():
        for cell in fit.hazard_boundary:
            coefficient = np.abs(sequential_module.boundary_coefficient(fit, cell.time))
            follows = cell.rows & (coefficient > 0.0)
            np.testing.assert_allclose(cell.order[follows], coefficient[follows], rtol=1e-9)
            found += int(follows.sum())
    assert found > 0


# ------------------------------------------------------------ T3: the iterated mean


def _few_treated(**options: Any) -> Any:
    """1,000 rows, 20 treated at a fitted chance of .02, 12 events at visit 1 and none at 2."""
    n = 1000
    treated = np.arange(n) < 20
    y1 = np.where(treated, np.arange(n) < 12, np.arange(n) % 5 == 0)
    y2 = y1 | (~treated & (np.arange(n) % 7 == 0))
    frame = pd.DataFrame({"W": np.arange(n) % 2, "A": treated, "Y1": y1, "Y2": y2}).astype(float)
    settings: dict[str, Any] = {
        "outcome_learner": CellMeans(),
        "treatment_learner": DummyClassifier(strategy="prior"),
        "pseudo_learner": LinearRegression(),
        "n_folds": 1,
        "random_state": 0,
        "simultaneous": False,
        "g_bounds": (1e-3, 1.0),
    }
    return quiet(
        lambda: LTMLE({"treated": 1}, **settings | options).fit(
            frame, treatment="A", outcome=["Y1", "Y2"], baseline=["W"]
        )
    )


def _iterated_cells(fit: Any) -> dict[int, Any]:
    return {cell.time: cell for cell in sequential_module.boundary_cells(fit)}


def test_the_mass_of_an_iterated_mean_is_the_weight_carried_so_far() -> None:
    """8 survivors of 20 stand for .4 of the rows, so the reach is .4 times the limit of 8."""
    result = _few_treated()
    estimate = result["risk_regimen[treated @ t=2]"]
    assert estimate.psi == pytest.approx(0.6)
    cell = _iterated_cells(result.fits["treated @ t=2"])[2]
    assert cell.mass.sum() / 1000 == pytest.approx(0.4)
    np.testing.assert_allclose(cell.order[cell.rows], 50.0)
    (node,) = [node for node in estimate.node.loadings.nodes if node.node == 2]
    assert node.units == 8
    assert node.reach == pytest.approx(0.1478, abs=1e-4)


def test_the_iterated_mass_reads_the_node_before(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation: a row's observation weight alone would leave the mass at 8 rows of 1,000."""
    mutate(
        monkeypatch,
        sequential_module,
        sequential_module,
        "_iterated_mass",
        [("carried = weights * np.abs(before.clever)", "carried = weights")],
    )
    cell = _iterated_cells(_few_treated().fits["treated @ t=2"])[2]
    assert cell.mass.sum() / 1000 < 0.05


def _two_treatments(
    n_folds: int = 1, quiet_visit: bool = False, **options: Any
) -> tuple[Any, pd.DataFrame]:
    """Two visits; nobody treated at visit 2 has an event there, or nobody at all."""
    rng = np.random.default_rng(15)
    n = 800
    w = rng.integers(0, 2, n)
    a1 = (rng.random(n) < 0.3 + 0.4 * w).astype(int)
    y1 = (rng.random(n) < 0.2).astype(int)
    a2 = (rng.random(n) < np.where(a1 == 1, 0.5, 0.25)).astype(int)
    y2 = np.maximum(y1, (rng.random(n) < 0.3) & (a2 == 0) & (not quiet_visit))
    y2 = y2.astype(int)
    frame = pd.DataFrame(
        {"W": w, "A1": a1, "Y1": y1, "A2": np.where(y1 == 1, np.nan, a2), "Y2": y2}
    )
    draw = drawn(lambda h: share_of(0.2 + 0.5 * np.asarray(h["W"]), h), "first")
    treat = drawn(lambda h: share_of(np.where(np.asarray(h["W"]) == 1, 0.9, 0.6), h), "second")
    regimens = {
        "static": DynamicRegimen("static", (1, 1)),
        "rule": DynamicRegimen(
            "rule", (lambda h: np.asarray(h["W"], dtype=int), 1), rule_kind="known"
        ),
        "drawn first": DynamicRegimen("drawn first", (draw, 1)),
        "drawn": DynamicRegimen("drawn", (draw, treat)),
    }
    settings: dict[str, Any] = {
        "outcome_learner": logistic(),
        "treatment_learner": CellMeans(),
        "pseudo_learner": LinearRegression(),
        "n_folds": n_folds,
        "random_state": 0,
        "simultaneous": False,
    }
    columns = {"treatment": ["A1", "A2"], "outcome": ["Y1", "Y2"], "baseline": ["W"]}
    return quiet(lambda: LTMLE(regimens, **settings | options).fit(frame, **columns)), frame


def _by_hand(result: Any, frame: pd.DataFrame, label: str) -> tuple[np.ndarray, np.ndarray]:
    """The order and the mass of visit 2, from the frame and the fitted treatment chances."""
    w, a1 = frame["W"].to_numpy(), frame["A1"].to_numpy()
    first, second = (np.asarray(g) for g in result.mechanism.treatment_observed)
    top = {
        "static": (a1 == 1).astype(float),
        "rule": (a1 == w).astype(float),
        "drawn first": np.where(a1 == 1, 0.2 + 0.5 * w, 0.8 - 0.5 * w),
    }[label]
    carried = top / first[np.arange(len(frame)), a1]
    at_risk = (frame["Y1"] == 0).to_numpy()
    return np.where(at_risk, carried / second[:, 1], 0.0), np.where(at_risk, carried, 0.0)


@pytest.mark.parametrize("n_folds", [1, 5])
@pytest.mark.parametrize("label", ["static", "rule", "drawn first"])
def test_an_iterated_node_is_ordered_at_the_plan_s_arm(label: str, n_folds: int) -> None:
    """Also the rows that do not follow at visit 2 have the weight they would have had there."""
    result, frame = _two_treatments(n_folds)
    cell = _iterated_cells(result.fits[f"{label} @ t=2"])[2]
    order, mass = _by_hand(result, frame, label)
    np.testing.assert_allclose(cell.mass, mass, rtol=1e-9)
    read = mass > 0.0
    np.testing.assert_allclose(cell.order[read], order[read], rtol=1e-9)
    assert np.count_nonzero(read & (frame["A2"] == 0).to_numpy()) > 20
    follows = read & (frame["A2"] == 1).to_numpy()
    (node,) = [
        node
        for node in result[f"risk_regimen[{label} @ t=2]"].node.loadings.nodes
        if node.level == f"risk_regimen[{label} @ t=2]"
    ]
    assert node.units == np.count_nonzero(follows)
    assert node.bound == pytest.approx(limit(node.units))


def _clipped() -> tuple[Any, pd.DataFrame]:
    """A bound above the chance of some rows, which then share one bounded weight."""
    return _two_treatments(g_bounds=(0.4, 1.0))


def test_an_iterated_node_is_ordered_by_the_chance_before_the_bound() -> None:
    result, frame = _clipped()
    fit = result.fits["static @ t=2"]
    assert np.any(fit.cumulative_unbounded[:, 1] < fit.cumulative[:, 1])
    cell = _iterated_cells(fit)[2]
    order, _ = _by_hand(result, frame, "static")
    read = order > 0.0
    np.testing.assert_allclose(cell.order[read], order[read], rtol=1e-9)
    assert np.unique(order[read].round(6)).size == 2


def test_an_order_by_the_bounded_chance_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation: the two strata then share one cut."""
    mutate(
        monkeypatch,
        sequential_module,
        sequential_module,
        "_iterated_mass",
        [("fit.cumulative_unbounded[:, column]", "fit.cumulative[:, column]")],
    )
    result, frame = _clipped()
    cell = _iterated_cells(result.fits["static @ t=2"])[2]
    order, _ = _by_hand(result, frame, "static")
    assert np.any(cell.order[order > 0.0] < 0.99 * order[order > 0.0])


def test_the_numerator_of_the_node_itself_would_drop_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation: a static node after a drawn one has the numerator 0 where a row does not follow."""
    mutate(
        monkeypatch,
        sequential_module,
        sequential_module,
        "_iterated_mass",
        [("fit.cumulative_numerator[:, column - 1]", "fit.cumulative_numerator[:, column]")],
    )
    result, frame = _two_treatments()
    cell = _iterated_cells(result.fits["drawn first @ t=2"])[2]
    order, mass = _by_hand(result, frame, "drawn first")
    assert np.any(cell.order[mass > 0.0] < 0.5 * order[mass > 0.0])


def test_a_trimmed_iterated_mean_is_cut_by_its_clever_weight() -> None:
    result, _ = _two_treatments(ratio_trim=0.9)
    cell = _iterated_cells(result.fits["drawn first @ t=2"])[2]
    assert cell.order is None and cell.mass is not None


def test_a_node_that_draws_is_cut_by_its_clever_weight() -> None:
    """The regression at a drawn node holds every level, so its cell has them all."""
    result, frame = _two_treatments(quiet_visit=True)
    cell = _iterated_cells(result.fits["drawn @ t=2"])[2]
    at_risk = (frame["Y1"] == 0).to_numpy()
    np.testing.assert_array_equal(cell.rows, at_risk)
    assert cell.order is None
    np.testing.assert_allclose(cell.mass, _by_hand(result, frame, "drawn first")[1], rtol=1e-9)


# --------------------------------------------------------- the label and the unseen histories


def test_the_unseen_rule_reads_the_former_sum_at_its_limit() -> None:
    """A shift of exactly half the former standard error withholds, whatever the new part is.

    Taking the new part off the reported variance rounds across the limit in some of these cases.
    """
    result = _path_policy()
    loadings = result["risk_regimen[plan @ t=3]"].node.loadings
    gradient = np.ones(len(loadings.levels))
    by_difference = 0
    for i in range(1, 200):
        node = node_module.NodeVariance(loadings, gradient, i / 1e6)
        former = node.influence_variance + node.decision_variance
        assert node_module.analytic_decision_variance(node.variance, node) == former
        by_difference += node.variance - node.node_variance + node.decision_variance != former
    assert by_difference > 0


def test_a_row_whose_study_left_such_visits_out_does_not_support_them() -> None:
    """``hazard-multinode`` counted a fit with a boundary node as a lost draw."""
    result = _path_policy()
    labels = {1: "supported", 2: "experimental", 3: "experimental"}
    for report in (
        result.estimates,
        result.repeats[0].estimates,
        loads(dumps(result)).estimates,
    ):
        for visit, label in labels.items():
            estimate = report[f"risk_regimen[plan @ t={visit}]"]
            assert (estimate.node is not None) == (label == "experimental")
            assert estimate.support.row == "G62.three_node"
            assert estimate.support.label == label
    names = [f"risk_regimen[plan @ t={visit}]" for visit in (2, 1)]
    assert result.contrast(lambda p: p[0] - p[1], names).support.label == "experimental"


# --------------------------------------------------------- T7: what does not change


def test_a_fit_without_a_held_cell_reads_no_reach(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> float:
        raise AssertionError("no cell is held here")

    monkeypatch.setattr(node_module, "cell_reach", refuse)
    frame = late_start(600)
    result = _hazard_fit(1, frame, LATE_COLUMNS)
    assert all(estimate.node is None for estimate in result.estimates.values())


@pytest.mark.parametrize("algorithm", ["iterative", "iter"])
def test_a_regimen_at_its_limit_keeps_its_diagnostic_error(algorithm: str) -> None:
    """The rows are shuffled, because the first ones decide nothing here."""
    frame = limit_targets.panel().sample(frac=1, random_state=42).reset_index(drop=True)
    options: dict[str, Any] = {"stopping": "scaled_var", "iterate": "best"}
    if algorithm == "iterative":
        options["step_bound"] = 1.0
    result = quiet(
        lambda: limit_targets.fit(
            frame, regs={"rule": limit_targets.RULE, "control": 1}, algorithm=algorithm, **options
        )
    )
    estimate = limit_targets.risk(result)
    assert estimate.psi == 0.0
    assert estimate.inference == limit_targets.ZERO
    assert estimate.plugin_std_error == pytest.approx(0.0094714, abs=1e-7)


def test_a_hazard_fit_at_its_limit_keeps_the_binomial_part() -> None:
    """No treated row has an event, so the risk is 0 and every visit is a held cell."""
    rng = np.random.default_rng(3)
    n = 400
    frame = pd.DataFrame({"W": rng.integers(0, 2, n), "A": rng.integers(0, 2, n)})
    frame["Y1"] = ((rng.random(n) < 0.2) & (frame["A"] == 0)).astype(int)
    frame["Y2"] = np.maximum(frame["Y1"], (rng.random(n) < 0.2) & (frame["A"] == 0)).astype(int)
    columns = {"treatment": "A", "outcome": ["Y1", "Y2"], "baseline": ["W"]}
    result = _hazard_fit(1, frame, columns)
    estimate = next(e for e in result.estimates.values() if e.node is not None and e.psi == 0.0)
    assert not estimate.supplies_inference
    assert estimate.node.node_variance == estimate.node.decision_variance > 0.0
    assert all(node.reach is None for node in estimate.node.loadings.nodes)


# ------------------------------------------- T6 and T9: the variance routes and the statuses

ROUTES = ("plain", "id", "jackknife", "linearized", "refit")


def _thin_frame() -> pd.DataFrame:
    """The late start, where 4 units leave treatment at visit 2 and none of them has an event."""
    frame = late_start(600)
    left = ((frame["A1"] == 1) & (frame["A2"] == 0)).to_numpy()
    keep = np.flatnonzero(left & (frame["C2"] == 1).to_numpy())[:12]
    others = left.copy()
    others[keep] = False
    frame.loc[others, "A2"] = 1.0
    frame.loc[others & (frame["A3"] == 0).to_numpy(), "A3"] = 1.0
    known = frame.index[keep]
    frame.loc[known, "Y2"] = 0.0
    frame.loc[known, "A3"] = 1.0
    frame.loc[known, "C3"] = 1.0
    frame.loc[known, "Y3"] = (np.arange(len(known)) % 3 == 0).astype(float)
    return frame


def _routed(route: str, late: float = 0.02) -> Any:
    """Two policies on :func:`_thin_frame`, one of which starts late and is never followed."""
    frame, groups = _thin_frame(), 20
    group = np.arange(len(frame)) % groups
    options: dict[str, Any] = {}
    columns: dict[str, Any] = {}
    if route in ("id", "jackknife"):
        frame["id"] = group
        columns["id"] = "id"
        if route == "jackknife":
            options["cluster_variance"] = "jackknife"
    elif route != "plain":
        names = tuple(f"jk{g}" for g in range(groups))
        for g, name in enumerate(names):
            frame[name] = np.where(group == g, 0.0, groups / (groups - 1))
        frame["wt"] = 1.0
        options["replicate_variance"] = route
        columns["weights"] = "wt"
        columns["replicates"] = ReplicateDesign(
            columns=names, type="other", scale=0.8, rscales=(1.0,) * groups, degf=groups - 1
        )
    settings: dict[str, Any] = {
        "survival_model": "hazard",
        "targeting": "iterative",
        "outcome_learner": logistic(),
        "treatment_learner": logistic(),
        "censoring_learner": logistic(),
        "n_folds": 1,
        "random_state": 0,
        "simultaneous": False,
        "g_bounds": 1e-3,
        "horizons": [2, 3],
    }
    data = LongitudinalData.from_frame(frame, **LATE_COLUMNS, **columns)
    plans = {"late": late_plan(late), "less": late_plan(0.1 * late, "less")}
    return quiet(lambda: LTMLE(plans, **settings | options).fit(data))


LATE, LESS, EARLY = (f"risk_regimen[{name}]" for name in ("late @ t=3", "less @ t=3", "late @ t=2"))


def _readers(result: Any) -> dict[str, Any]:
    """The estimates that read a history that no unit followed and a cell with no event."""
    return {
        "mean": result[LATE],
        "difference": result.contrast(lambda p: p[0] - 0.5 * p[1], [LATE, LESS]),
        "ratio": result.ratio(LATE, LESS),
        "change": result.contrast(lambda p: p[1] - 0.5 * p[0], [EARLY, LATE]),
    }


def _shipped_loadings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put the binomial part back as the only added variance."""
    shipped = sequential_module.boundary_loadings

    def plain(*args: Any, **kwargs: Any) -> Any:
        from dataclasses import replace

        found = shipped(*args, **kwargs)
        return None if found is None else replace(found, loadings=found.decision)

    monkeypatch.setattr(estimator_module, "boundary_loadings", plain)


def _cutoffs(old: Any, new: Any) -> tuple[float, float]:
    """A cutoff between the shift over the two standard errors, and one above today's."""
    today = float(np.sqrt(results_module._analytic_variance(old)))
    wider = np.sqrt(today**2 + new.node.node_variance - new.node.decision_variance)
    return 2.0 * new.unseen.shift / (today + wider), 1.0001 * new.unseen.shift / today


@pytest.mark.parametrize("route", ROUTES)
def test_each_variance_route_adds_the_new_part_and_moves_no_status(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every estimate gains the new part less today's, and a cutoff between them moves nothing.

    The fits are made with no cutoff, so a function's status is the one of its own shift.
    """
    monkeypatch.setattr(unseen_history, "UNSEEN_HISTORY_BIAS", np.inf)
    result = _routed(route)
    with monkeypatch.context() as patch:
        _shipped_loadings(patch)
        today = _readers(_routed(route))
    now = _readers(result)
    for name, estimate in now.items():
        gained = estimate.node.node_variance - estimate.node.decision_variance
        assert gained > 0.05 * estimate.node.decision_variance, name
        assert estimate.variance - today[name].variance == pytest.approx(gained, rel=1e-8), name
        assert estimate.unseen.shift > 0.0
        assert estimate.inference != UNSEEN
    for name in ("difference", "ratio", "change"):
        for cutoff, withheld in zip(_cutoffs(today[name], now[name]), (True, False), strict=True):
            monkeypatch.setattr(unseen_history, "UNSEEN_HISTORY_BIAS", cutoff)
            found = _readers(result)[name]
            assert (found.inference == UNSEEN) is withheld, (name, cutoff)
    between, above = _cutoffs(today["mean"], now["mean"])
    monkeypatch.setattr(unseen_history, "UNSEEN_HISTORY_BIAS", between)
    assert _routed(route)[LATE].inference == UNSEEN
    if route in ("plain", "id"):
        monkeypatch.setattr(unseen_history, "UNSEEN_HISTORY_BIAS", above)
        shown = _routed(route)[LATE]
        assert shown.inference != UNSEEN
        if route == "plain":
            assert shown.ci[1] - shown.ci[0] > today["mean"].ci[1] - today["mean"].ci[0]


@pytest.fixture
def between(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A plain fit under a cutoff between the two readings of each function of its means."""
    monkeypatch.setattr(unseen_history, "UNSEEN_HISTORY_BIAS", np.inf)
    now = _routed("plain")[LATE]
    # Today's variance is the new one less what the node gained.
    old = now.variance - now.node.node_variance + now.node.decision_variance
    cutoff = 2.0 * now.unseen.shift / (np.sqrt(old) + np.sqrt(now.variance))
    monkeypatch.setattr(unseen_history, "UNSEEN_HISTORY_BIAS", cutoff)
    return _routed("plain")


def test_a_replay_and_a_saved_result_keep_the_status(between: Any, tmp_path: Any) -> None:
    assert between[LATE].inference == UNSEEN
    assert between[LATE].support.label == "experimental"
    replay = estimator_module._refit_bound(between, between.repeats[0], (2e-3, 1.0))
    assert replay.estimates[LATE].inference == UNSEEN
    assert replay.estimates[LATE].node is not None
    between.save(tmp_path / "fit.pkl")
    loaded = cleverly.load(tmp_path / "fit.pkl")
    assert loaded[LATE].inference == UNSEEN
    assert loaded[LATE].node.decision_variance == between[LATE].node.decision_variance
    assert loaded[LATE].node.node_variance == between[LATE].node.node_variance
    # The mean itself, judged again as a function of the loaded estimates.
    assert loaded.contrast(lambda p: 1.0 * p[0], [LATE]).inference == UNSEEN


def test_the_whole_node_variance_in_the_rule_is_caught(
    between: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutations: the wider variance in the fit's rule, and in the rule of a function."""
    # A stored mean that is withheld passes its status on, so the function is of a shown one.
    monkeypatch.setattr(
        estimator_module, "analytic_decision_variance", lambda variance, node: variance
    )
    assert _routed("plain")[LATE].inference != UNSEEN
    monkeypatch.setattr(
        results_module, "analytic_decision_variance", lambda variance, node: variance
    )
    wrong = _routed("plain").contrast(lambda p: 1.0 * p[0], [LATE])
    assert wrong.inference != UNSEEN


def test_a_path_whose_followers_all_left_adds_nothing() -> None:
    """Every unit that stays on treatment is censored at visit 2, so its later cell has no row.

    The fit names the history, keeps today's numbers and stays in the band and the covariance.
    """
    rng = np.random.default_rng(123)
    n = 2000
    w = rng.integers(0, 2, n).astype(float)
    a = (rng.random(n) < 0.02).astype(float)
    frame = _dropout({"W": w, "A1": a, "A2": a.copy()}, 2, lambda k, d: np.full(n, 0.1), rng)
    gone = (frame["A1"] == 1) & frame["A2"].notna()
    assert gone.any()
    frame.loc[gone, ["C2", "Y2"]] = [0.0, np.nan]
    keep = drawn(lambda h: share_of(np.asarray(h["A1"], dtype=float), h), "keep")
    plan = DynamicRegimen("plan", (drawn(lambda h: share_of(0.01, h), "first"), keep))
    result = _hazard_fit(plan, frame, _columns(2, ["A1", "A2"]), simultaneous=True)
    names = ["risk_regimen[plan @ t=1]", "risk_regimen[plan @ t=2]"]
    assert all(result[name].node is None for name in names)
    assert result[names[1]].unseen.shift > 0.0
    assert set(names) <= set(result.simultaneous.bands)
    assert np.all(np.diag(result.covariance(names)) > 0.0)
