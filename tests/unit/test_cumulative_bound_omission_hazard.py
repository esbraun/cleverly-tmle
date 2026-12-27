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

from cleverly.inference.influence import omitted_ratio
from cleverly.interventions import ModifiedPolicy
from cleverly.longitudinal import LTMLE, DynamicRegimen, LongitudinalData, Separable
from cleverly.longitudinal import hazard as hazard_module
from cleverly.longitudinal import hazard_backward as backward_module
from cleverly.longitudinal import separable as separable_module
from cleverly.msm import MSM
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


def _point_weighted() -> tuple[Any, dict[str, Any]]:
    law = survival_law(causes=1)
    frame = law.frame()
    frame["weight"] = np.random.default_rng(2).uniform(0.5, 1.5, len(frame))
    return LongitudinalData.from_frame(frame, **law.fit_columns(), weights="weight"), {}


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
MODEL = MSM(_design, terms=("(intercept)", "a1", "horizon"), design_kind="known")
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
    "held_weighted": (_point_weighted, ARMS, {**GLM, "targeting": "one_step"}, 0.35),
    "held_two_causes": (lambda: _point(2), ARMS, {**GLM, "targeting": "one_step"}, 0.35),
    "paths": (_panel, PATHS, {**GLM, "targeting": "one_step"}, 0.15),
    "policy": (_point, UP, {**GLM, "targeting": "one_step"}, 0.35),
    "trimmed": (_point, ARMS, {**GLM, "targeting": "one_step", "ratio_trim": 0.95}, 0.35),
    "working_model": (_point, ARMS, {**GLM, "targeting": "one_step", "msm": MODEL}, 0.35),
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


def test_the_witness_catches_a_curve_without_its_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    def unweighted(state: Any, inputs: Any, *rest: Any) -> Any:
        return CURVES(state, replace(inputs, weights=np.ones_like(inputs.weights)), *rest)

    monkeypatch.setattr(hazard_module, "omitted_curves", unweighted)
    assert _worst("held_weighted") > 1e-3


def test_the_witness_catches_one_state_for_every_horizon(monkeypatch: pytest.MonkeyPatch) -> None:
    """The per-horizon walk ends in a state of its own for each horizon."""
    first: list[Any] = []

    def held(state: Any, *rest: Any) -> Any:
        first.append(state)
        return CURVES(first[0], *rest)

    monkeypatch.setattr(hazard_module, "omitted_curves", held)
    assert _worst("held_per_horizon", tol=1e-6) > 1e-6


# ------------------------------------------------------------------ probabilities read as 0


def _lone_follower(weight: float = 1.0, **settings: Any) -> Any:
    """A three-fold fit in which one row of the cell ``W = 1`` follows ``a1``, with ``weight``.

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
    frame["weight"] = np.where(np.arange(n) == n // 3, weight, 1.0)
    estimator = LTMLE(
        ARMS,
        survival_model="hazard",
        n_folds=3,
        g_bounds=(0.1, 1.0),
        random_state=0,
        simultaneous=False,
        outcome_learner=HeldCellMeans(),
        treatment_learner=HeldCellProbabilities(),
        **settings,
    )
    columns = {"outcome": ["Y1", "Y2"], "treatment": "A", "baseline": ["W"], "weights": "weight"}
    return _quiet(lambda: estimator.fit(frame, time_varying=[[], []], **columns))


def _check_lone_follower(result: Any) -> None:
    row = 300
    for fit in result.fits.values():
        ratio = result.estimates[f"risk_regimen[{fit.regimen.label} @ t={fit.horizon}]"].bound_ratio
        if fit.regimen.label == "a0":
            assert fit.omitted_curve_scaled is None and ratio == 1.0
            continue
        assert fit.cumulative_unbounded[row, 0] == 0.0
        assert set(np.flatnonzero(np.isinf(fit.omitted_curve_scaled))) == {row}
        assert ratio == 0.0


def test_a_probability_of_zero_withholds_the_risks_that_read_it() -> None:
    _check_lone_follower(_lone_follower())


def test_a_probability_of_zero_withholds_the_risks_of_a_trimmed_fit() -> None:
    result = _lone_follower(ratio_trim=0.999)
    assert {result.estimates[f"risk_regimen[a1 @ t={t}]"].bound_ratio for t in (1, 2)} == {0.0}


def test_a_zero_of_a_row_of_weight_zero_is_not_read() -> None:
    result = _lone_follower(weight=0.0)
    assert all(estimate.bound_ratio == 1.0 for estimate in result.estimates.values())


def test_a_retention_of_zero_withholds_the_risks_that_read_it() -> None:
    """One treated row of the cell ``W = 1`` stays under observation at the second node."""
    rng = np.random.default_rng(7)
    n = 900
    w = np.repeat([0.0, 1.0, 2.0], n // 3)
    arm = rng.binomial(1, 0.5, n)
    treated = np.flatnonzero((w == 1.0) & (arm == 1))
    c2 = np.ones(n)
    c2[treated[1:]] = 0.0
    y1 = np.where(np.isin(np.arange(n), treated), 0.0, rng.binomial(1, 0.2, n))
    y2 = np.where(c2 == 0.0, np.nan, np.maximum(y1, rng.binomial(1, 0.2, n)))
    c2 = np.where(y1 == 1.0, np.nan, c2)
    frame = pd.DataFrame({"W": w, "A": arm, "C1": 1.0, "Y1": y1, "C2": c2, "Y2": y2})
    estimator = LTMLE(
        ARMS,
        survival_model="hazard",
        n_folds=3,
        g_bounds=(0.1, 1.0),
        random_state=0,
        simultaneous=False,
        outcome_learner=HeldCellMeans(),
        treatment_learner=HeldCellProbabilities(),
        censoring_learner=HeldCellMeans(),
    )
    columns = {"outcome": ["Y1", "Y2"], "treatment": "A", "censoring": ["C1", "C2"]}
    result = _quiet(lambda: estimator.fit(frame, baseline=["W"], time_varying=[[], []], **columns))
    ratios = {name: estimate.bound_ratio for name, estimate in result.estimates.items()}
    assert ratios["risk_regimen[a1 @ t=2]"] == 0.0
    assert ratios["risk_regimen[a1 @ t=1]"] == ratios["risk_regimen[a0 @ t=2]"] == 1.0


def test_a_restricted_mean_reads_the_sum_of_the_omitted_curves() -> None:
    result, _ = _fit("held_one_step", ROUTES["held_one_step"][3])
    risks = [result.estimates[f"risk_regimen[a1 @ t={t}]"].omitted_curve for t in (1, 2)]
    derived = result.rmst("a1", 3)
    omitted = -sum(0.0 if curve is None else curve for curve in risks)
    np.testing.assert_allclose(derived.omitted_curve, omitted, atol=1e-9)
    ratio = omitted_ratio(derived.influence_curve, derived.omitted_curve, None)
    assert derived.bound_ratio == pytest.approx(ratio) and ratio < 1.0


def test_the_zero_witness_catches_a_row_that_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    shipped = hazard_module.filed_omitted

    def finite(curve: Any, clever: Any, observed: Any, weights: Any) -> Any:
        raw, bounded = observed
        return shipped(curve, clever, (np.where(raw == 0.0, bounded, raw), bounded), weights)

    monkeypatch.setattr(hazard_module, "filed_omitted", finite)
    with pytest.raises(AssertionError):
        _check_lone_follower(_lone_follower())
