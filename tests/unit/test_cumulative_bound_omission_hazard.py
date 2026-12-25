"""The omitted curve of a hazard fit: what the cumulative bound leaves out of its influence curve.

The library reads it as the score terms at the clever weight times ``g_b / g - 1``.  Each
witness here computes the same thing without that share: it refits at a bound that clips
nothing, takes only the inverse weights of that fit, evaluates the shipped influence curve of
the *clipped* fit's targeted state at them, and subtracts the clipped curve.  Each mutant is a
defect a coding error would make, and the witness must then fail.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly.interventions import ModifiedPolicy
from cleverly.longitudinal import LTMLE, DynamicRegimen, LongitudinalData, Separable
from cleverly.longitudinal import hazard as hazard_module
from cleverly.longitudinal import hazard_backward as backward_module
from cleverly.longitudinal import separable as separable_module
from cleverly.longitudinal import sequential as sequential_module
from tests.discrete_law_hazard_time_varying import CellMeans as HeldCellMeans
from tests.discrete_law_hazard_time_varying import CellProbabilities as HeldCellProbabilities
from tests.discrete_law_hazard_time_varying import HeldLaw
from tests.discrete_law_point_survival import survival_law
from tests.unit.test_hazard_multinode import _coin, _random_panel

#: A lower bound that no fitted probability of these panels lies under.
OPEN = 1e-9


def _quiet(call: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


def _up(a: Any, h: Any) -> Any:
    return np.ones_like(np.asarray(a, dtype=float))


def _design(regimen: Any, horizon: Any, baseline: Any) -> np.ndarray:
    ones = np.ones(len(baseline))
    return np.column_stack([ones, ones * (str(regimen) == "a1"), ones * float(horizon)])


def _point(causes: int = 1) -> tuple[Any, dict[str, Any]]:
    law = survival_law(causes=causes)
    return LongitudinalData.from_frame(law.frame(), **law.fit_columns()), {}


def _panel() -> tuple[Any, dict[str, Any]]:
    return _random_panel(500, 3)


def _held(causes: int = 1) -> tuple[Any, dict[str, Any]]:
    law = HeldLaw(causes=causes)
    return law.frame(), law.columns()


GLM = {
    "outcome_learner": LogisticRegression(max_iter=1000),
    "treatment_learner": LogisticRegression(max_iter=1000),
    "censoring_learner": LogisticRegression(max_iter=1000),
}
CELLS = {
    "outcome_learner": HeldCellMeans(),
    "treatment_learner": HeldCellProbabilities(),
    "censoring_learner": HeldCellMeans(),
    "pseudo_learner": HeldCellMeans(),
}
ARMS = {"a0": 0, "a1": 1}
UP = {"a0": 0, "up": DynamicRegimen("up", (ModifiedPolicy("up", apply=_up, policy_kind="known"),))}
SEPARABLE = {**ARMS, "sep": Separable(arms={"death": 0, "relapse": 1}, first="death")}
PATHS = {
    "always": (1, 1, 1),
    "coin": DynamicRegimen("coin", tuple(_coin(k) for k in range(1, 4))),
}
#: Each route's panel, regimens, settings and a lower bound that clips some scored rows.
ROUTES: dict[str, tuple[Callable[[], Any], Any, dict[str, Any], float]] = {
    "held_one_step": (_point, ARMS, {**GLM, "targeting": "one_step"}, 0.35),
    "held_per_horizon": (_point, ARMS, {**GLM, "targeting": "iterative"}, 0.35),
    "held_two_causes": (lambda: _point(2), ARMS, {**GLM, "targeting": "one_step"}, 0.35),
    "paths": (_panel, PATHS, {**GLM, "targeting": "one_step"}, 0.15),
    "policy": (_point, UP, {**GLM, "targeting": "one_step"}, 0.35),
    "trimmed": (_point, ARMS, {**GLM, "targeting": "one_step", "ratio_trim": 0.95}, 0.35),
    "separable": (lambda: _point(2), SEPARABLE, {**GLM, "targeting": "one_step"}, 0.35),
    "backward": (_held, ARMS, {**CELLS, "targeting": "one_step"}, 0.3),
    "backward_two_causes": (lambda: _held(2), ARMS, {**CELLS, "targeting": "one_step"}, 0.3),
}


class _Spy:
    """The targeted state and the inputs behind every reported curve of one fit."""

    def __init__(self, patch: pytest.MonkeyPatch) -> None:
        self.curves: list[tuple[Any, Any, tuple[int, ...]]] = []
        self.passes: list[tuple[Any, ...]] = []
        self.separable: list[tuple[Any, Any, Any]] = []
        influence, assemble = hazard_module.influence, backward_module._assemble
        split = separable_module.influence

        def curve(state: Any, inputs: Any, horizons: Any) -> Any:
            self.curves.append((state, inputs, tuple(horizons)))
            return influence(state, inputs, horizons)

        def assembled(*args: Any) -> Any:
            self.passes.append(args)
            return assemble(*args)

        def factors(state: Any, inputs: Any, targets: Any) -> Any:
            self.separable.append((state, inputs, targets))
            return split(state, inputs, targets)

        patch.setattr(hazard_module, "influence", curve)
        patch.setattr(backward_module, "_assemble", assembled)
        patch.setattr(separable_module, "influence", factors)

    def last(self) -> list[tuple[Any, Any, tuple[int, ...]]]:
        """The last curve of each walk: a one-step walk reads one on its way too."""
        return list({id(inputs): (state, inputs, h) for state, inputs, h in self.curves}.values())


# The identity holds at every state, so a loose tolerance stops the walks early.
def _fit(route: str, lower: float, tol: float = 0.5) -> tuple[Any, _Spy]:
    panel, regimens, settings, _ = ROUTES[route]
    data, columns = panel()
    with pytest.MonkeyPatch.context() as patch:
        spy = _Spy(patch)
        estimator = LTMLE(
            regimens,
            survival_model="hazard",
            n_folds=1,
            g_bounds=(lower, 1.0),
            tol=tol,
            **settings,
        )
        result = _quiet(lambda: estimator.fit(data, **columns))
    return result, spy


def _expected(route: str, result: Any, spy: _Spy, raw: _Spy) -> dict[Any, np.ndarray]:
    """Each fit's curve at the raw inverse weights and its own targeted state, less its curve."""
    out: dict[Any, np.ndarray] = {}
    plans = list(ROUTES[route][1])
    causes = list(dict.fromkeys(fit.cause for fit in result.fits.values()))
    if spy.separable:
        (state, inputs, targets), (_, other, _) = spy.separable[-1], raw.separable[-1]
        opened = separable_module.influence(state, replace(inputs, inverse=other.inverse), targets)
        gap = opened[1] - separable_module.influence(state, inputs, targets)[1]
        return {(t.label, t.cause, t.horizon): gap[m] for m, t in enumerate(targets)}
    if spy.passes:
        for own, open_ in zip(spy.passes, raw.passes, strict=True):
            data, plan, panels, states, _, horizons, names = own
            gaps = np.zeros((len(names), len(horizons), data.n))
            for panel, state, other in zip(panels, states, open_[2], strict=True):
                inputs = replace(panel.inputs, inverse=other.inputs.inverse)
                gap = backward_module.node_curve_terms(
                    state, inputs, panel.horizons
                ) - backward_module.node_curve_terms(state, panel.inputs, panel.horizons)
                for position, t in enumerate(panel.reported):
                    gaps[:, horizons.index(t), panel.rows] += gap[:, position]
            for j, cause in enumerate(names):
                for h, t in enumerate(horizons):
                    out[(plan.label, cause, t)] = gaps[j, h] * data.weights
        return out
    per_horizon = ROUTES[route][2]["targeting"] == "iterative"
    walks, opens = (item.curves if per_horizon else item.last() for item in (spy, raw))
    for index, ((state, inputs, horizons), (_, other, _)) in enumerate(
        zip(walks, opens, strict=True)
    ):
        # A trimmed fit reads a weight in place of the inverse probability.
        at_raw = replace(inputs, inverse=other.inverse, weight=other.weight)
        gap = (
            hazard_module.influence(state, at_raw, horizons)[1]
            - hazard_module.influence(state, inputs, horizons)[1]
        )
        labels = [plans[index]] if route in ("policy", "trimmed") else plans
        for r, label in enumerate(labels):
            for j, cause in enumerate(causes):
                for h, t in enumerate(horizons):
                    if not per_horizon or h == index:
                        out[(label, cause, t)] = gap[r, j, h]
    return out


def _worst(route: str, tol: float = 0.5) -> float:
    """The largest gap between a filed omitted curve and the witness, over the fit's cells."""
    lower = ROUTES[route][3]
    result, spy = _fit(route, lower, tol)
    _, raw = _fit(route, OPEN, tol)
    expected = _expected(route, result, spy, raw)
    worst, filed = 0.0, 0
    for fit in result.fits.values():
        want = expected[(fit.regimen.label, fit.cause, fit.horizon)]
        have = fit.omitted_curve_scaled
        if have is None:
            assert np.allclose(want, 0.0, atol=1e-9)
            continue
        filed += int(np.max(np.abs(want)) > 1e-3)
        worst = max(worst, float(np.max(np.abs(have - want))))
    assert filed, "no cell of the fit has a material omission"
    return worst


@pytest.mark.parametrize("route", list(ROUTES))
def test_the_omitted_curve_is_the_raw_curve_less_the_bounded_one(route: str) -> None:
    assert _worst(route) < 1e-8


SHARE, CURVES = hazard_module.excess_share, hazard_module.omitted_curves


def _next_node(*observed: Any) -> np.ndarray:
    """The mutant that gives each node the share of the node after it."""
    return np.roll(SHARE(*observed), -1, axis=1)


@pytest.mark.parametrize("route", ["held_one_step", "paths", "backward"])
def test_the_witness_catches_the_share_of_another_node(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    monkeypatch.setattr(hazard_module, "excess_share", _next_node)
    monkeypatch.setattr(backward_module, "excess_share", _next_node)
    assert _worst(route) > 1e-2


def test_the_witness_catches_one_state_for_every_horizon(monkeypatch: pytest.MonkeyPatch) -> None:
    """The per-horizon walk ends in a state of its own for each horizon."""
    first: list[Any] = []

    def held(state: Any, *rest: Any) -> Any:
        first.append(state)
        return CURVES(first[0], *rest)

    monkeypatch.setattr(hazard_module, "omitted_curves", held)
    assert _worst("held_per_horizon", tol=1e-6) > 1e-6


# ------------------------------------------------------------------ probabilities read as 0


def _lone_follower() -> Any:
    """A three-fold fit in which one row of the cell ``W = 1`` follows ``a1``.

    Its own training folds hold no other, so its probability is estimated as exactly 0.
    """
    rng = np.random.default_rng(6)
    n = 900
    w = np.repeat([0.0, 1.0, 2.0], n // 3)
    arm = rng.binomial(1, 0.5, n)
    arm[w == 1.0] = 0
    arm[n // 3] = 1
    event = rng.binomial(1, 0.2, (n, 2)).astype(float)
    event[:, 1] = np.maximum(event[:, 0], event[:, 1])
    frame = pd.DataFrame({"W": w, "A": arm, "Y1": event[:, 0], "Y2": event[:, 1]})
    estimator = LTMLE(
        ARMS,
        survival_model="hazard",
        n_folds=3,
        g_bounds=(0.1, 1.0),
        random_state=0,
        simultaneous=False,
        outcome_learner=HeldCellMeans(),
        treatment_learner=HeldCellProbabilities(),
    )
    return _quiet(
        lambda: estimator.fit(
            frame, outcome=["Y1", "Y2"], treatment="A", baseline=["W"], time_varying=[[], []]
        )
    )


def _check_lone_follower(result: Any) -> None:
    row = 300
    owner = np.asarray(result.folds.assignment)
    # The cell holds 300 rows, fewer than read the 0 in the row's own fold times three.
    share = 1.0 / 300.0
    assert share < 1.0 / np.sum((owner == owner[row]) & (np.arange(owner.size) // 300 == 1))
    for fit in result.fits.values():
        ratio = result.estimates[f"risk_regimen[{fit.regimen.label} @ t={fit.horizon}]"].bound_ratio
        if fit.regimen.label == "a0":
            assert fit.omitted_curve_scaled is None and ratio == 1.0
            continue
        assert fit.cumulative_unbounded[row, 0] == 0.0
        assert set(np.flatnonzero(fit.omitted_curve_scaled)) == {row}
        # The centred level is not a score term, so the terms are the curve less that level.
        terms = fit.omitted_curve_scaled[row] / (0.1 / share - 1.0)
        assert 0.0 < abs(terms) <= 1.0 / 0.1
        assert 0.0 < ratio < 1.0


def test_a_probability_of_zero_is_read_as_the_share_that_took_the_arm() -> None:
    _check_lone_follower(_lone_follower())


def test_the_zero_witness_catches_a_zero_left_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sequential_module.Mechanism, "zero_filled", lambda self, data, raw: raw)
    with pytest.raises(AssertionError):
        _check_lone_follower(_lone_follower())
