"""The nested recursion on exact laws: Gateaux, remainder, order and star (plan 4.1).

:func:`cleverly.riesz.nested.fit_nested` fits a :class:`~cleverly.riesz.NestedFunctional` stage by
stage: regressions from the outcome outward, then targeting innermost first with
``omega_observed[j] = prod(alpha[k], k = j..J-1)`` on the residual and
``omega_plugin[j] = alpha_star[j] * prod(alpha[k], k = j+1..J-1)`` on the plug-in. Two exact
laws of :mod:`tests.discrete_law_riesz_nested` hold it to the theory, both realised by one row
per support point weighted by its mass:

- ``NESTED3``, a three-node regimen with censoring after nodes 2 and 3, whose stage
  representers are indicator ratios ``1(C = 0) 1(A = d) / (g c)``, nonconstant at every node;
- ``SHIFT2``, a two-stage custom functional whose stage representers are density ratios, so
  ``alpha != alpha_star`` on rows that enter the outer regression.

At the true nuisances the stored-array curve is the efficient influence function, the complex-step
Gateaux derivative of the longhand g-formula (T-GATEAUX). With every regression and every
representer wrong at every stage, the stored arrays satisfy the storage-order remainder of plan
2.7 exactly,

.. code-block:: text

    psi* - psi_0 + P_0 D(P*) = sum_j E_0[(omega_n[j] - omega_0[j]) 1(R_j) (Qtilde_j - Q*_j)]

with ``Qtilde_j = E_0[Z*_j | X_j, R_j]`` read from the stored targeted pseudo-outcome
(T-REMAINDER). Each identity carries a deliberate mutation of the engine's own composition that
must break it by more than ``1e3`` times the floor: a flipped residual sign; reversed storage and
the prefix (reversed) product on ``NESTED3`` (T-ORDER); the observed-state plug-in on
``NESTED3``; the all-starred plug-in product on ``SHIFT2`` (T-STAR). On ``NESTED3`` the
all-starred product is inert (T-STAR-INERT): an indicator stage has ``alpha[k] = alpha_star[k]``
on every row that followed the stages outside ``j``, and the rows where they differ lie outside
stage ``j + 1``'s residual rows, whose plug-ins the recursion discards.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

import tests.discrete_law_riesz_nested as law
from cleverly.exceptions import CapabilityError, DataError
from cleverly.fluctuation.iterative import InitialFit
from cleverly.learners.crossfit import Folds
from cleverly.riesz import Evaluation, FunctionalStage, NestedFunctional
from cleverly.riesz import nested as nested_module
from cleverly.riesz.contracts import FunctionalStack
from cleverly.riesz.nested import NestedFit, fit_nested
from cleverly.riesz.representers import Component, ComposedRepresenter

#: The named absolute floor of plan section 4.
RIESZ_FLOOR = 1e-10


class Table(BaseEstimator):
    """A regression that ignores its training rows and predicts ``fn`` of each design row."""

    def __init__(self, fn: Callable[[np.ndarray], float]) -> None:
        self.fn = fn

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Table:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.array([self.fn(row) for row in np.asarray(X, dtype=float)])

    def predict_proba(self, X: Any) -> np.ndarray:
        p = self.predict(X)
        return np.column_stack([1.0 - p, p])


def _all(frame: pd.DataFrame) -> np.ndarray:
    return np.ones(len(frame), dtype=bool)


def _wrong(row: np.ndarray, salt: float) -> float:
    """A fixed function of a design row, inside ``(0.2, 0.8)``, unequal to every true value."""
    return 0.5 + 0.3 * np.sin(salt + row @ np.arange(1.3, 1.3 + 0.7 * row.size, 0.7)[: row.size])


def _tilt(frame: pd.DataFrame, columns: tuple[str, ...], salt: float) -> np.ndarray:
    """A multiplicative representer error, a function of the stage's regressors."""
    design = frame[list(columns)].to_numpy(dtype=float)
    return 1.0 + 0.25 * np.cos(salt + design @ np.linspace(0.9, 2.1, len(columns)))


# ------------------------------------------------------------------ the two functionals


def nested3() -> NestedFunctional:
    """The regimen ``A1 = 1``, ``A2 = L2``, ``A3 = 2`` of ``NESTED3``, innermost first."""

    def at_risk3(f: pd.DataFrame) -> np.ndarray:
        return ((f.A1 == 1) & (f.A2 == f.L2) & (f.C2 == 0)).to_numpy()

    return NestedFunctional(
        "regimen",
        (
            FunctionalStage(
                name="node 3",
                regressors=("W", "A1", "L2", "A2", "L3", "A3"),
                plugin_map=(Evaluation(lambda f: f.assign(A3=2.0)),),
                moment_rows=at_risk3,
                residual_rows=lambda f: at_risk3(f) & ((f.A3 == 2) & (f.C3 == 0)).to_numpy(),
                residual_source="outcome",
                outcome="Y",
            ),
            FunctionalStage(
                name="node 2",
                regressors=("W", "A1", "L2", "A2"),
                plugin_map=(Evaluation(lambda f: f.assign(A2=f.L2)),),
                moment_rows=lambda f: (f.A1 == 1).to_numpy(),
                residual_rows=at_risk3,
                residual_source="previous_stage",
            ),
            FunctionalStage(
                name="node 1",
                regressors=("W", "A1"),
                plugin_map=(Evaluation(lambda f: f.assign(A1=1.0)),),
                moment_rows=_all,
                residual_rows=lambda f: (f.A1 == 1).to_numpy(),
                residual_source="previous_stage",
            ),
        ),
    )


def shift2() -> NestedFunctional:
    """``SHIFT2``: each node's dose mapped by ``d(a) = min(a + 1, 3)``, innermost first."""
    return NestedFunctional(
        "shift2",
        (
            FunctionalStage(
                name="node 2",
                regressors=("W", "A1", "L2", "A2"),
                plugin_map=(Evaluation(lambda f: f.assign(A2=law.shift(f.A2).astype(float))),),
                moment_rows=_all,
                residual_rows=_all,
                residual_source="outcome",
                outcome="Y",
            ),
            FunctionalStage(
                name="node 1",
                regressors=("W", "A1"),
                plugin_map=(Evaluation(lambda f: f.assign(A1=law.shift(f.A1).astype(float))),),
                moment_rows=_all,
                residual_rows=_all,
                residual_source="previous_stage",
            ),
        ),
    )


# ------------------------------------------------------------------ the representers


def nested3_representer(frame: pd.DataFrame, *, wrong: bool = False) -> ComposedRepresenter:
    """The stage factors of ``NESTED3``: treatment and censoring at nodes 2 and 3."""
    f = law.node_factors(frame)
    a1, l2, a2 = frame.A1.to_numpy(), frame.L2.to_numpy(), frame.A2.to_numpy()
    at3 = (a1 == 1) & (a2 == l2) & (frame.C2.to_numpy() == 0)
    at2 = a1 == 1
    states = {
        0: frame.assign(A3=2.0),
        1: frame.assign(A2=frame.L2),
        2: frame.assign(A1=1.0),
    }
    regressors = {
        0: ("W", "A1", "L2", "A2", "L3", "A3"),
        1: ("W", "A1", "L2", "A2"),
        2: ("W", "A1"),
    }

    def tilt(stage: int, state: bool) -> np.ndarray:
        if not wrong:
            return np.ones(len(frame))
        return _tilt(states[stage] if state else frame, regressors[stage], 0.7 * stage)

    node3 = (
        Component(
            "treatment",
            np.where(at3 & (frame.A3.to_numpy() == 2), 1.0 / f["g3"], 0.0) * tilt(0, False),
            (1.0 / f["g3"]) * tilt(0, True),
        ),
        Component(
            "censoring",
            np.where(at3 & (frame.C3.to_numpy() == 0), 1.0 / f["c3"], 0.0),
            1.0 / f["c3_star"],
        ),
    )
    node2 = (
        Component(
            "treatment",
            np.where(at2 & (a2 == l2), 1.0 / f["g2"], 0.0) * tilt(1, False),
            (1.0 / f["g2"]) * tilt(1, True),
        ),
        Component(
            "censoring",
            np.where(at2 & (frame.C2.to_numpy() == 0), 1.0 / f["c2"], 0.0),
            1.0 / f["c2_star"],
        ),
    )
    node1 = (
        Component(
            "treatment",
            np.where(a1 == 1, 1.0 / f["g1"], 0.0) * tilt(2, False),
            (1.0 / f["g1"]) * tilt(2, True),
        ),
    )
    return ComposedRepresenter((node3, node2, node1))


def shift2_representer(frame: pd.DataFrame, *, wrong: bool = False) -> ComposedRepresenter:
    """The two density-ratio stages of ``SHIFT2``."""
    a1, a2 = frame.A1.to_numpy(dtype=int), frame.A2.to_numpy(dtype=int)
    inner_state = frame.assign(A2=law.shift(a2).astype(float))
    outer_state = frame.assign(A1=law.shift(a1).astype(float))

    def wrong_of(
        ratio: np.ndarray, state: pd.DataFrame, columns: tuple[str, ...], salt: float
    ) -> np.ndarray:
        # Additive as well as multiplicative, so the error is nonzero where the ratio is 0.
        if not wrong:
            return ratio
        tilt = _tilt(state, columns, salt)
        return ratio * tilt + 0.5 * (tilt - 0.5)

    inner, outer = ("W", "A1", "L2", "A2"), ("W", "A1")
    return ComposedRepresenter(
        (
            (
                Component(
                    "treatment",
                    wrong_of(law.shift2_ratio(2, frame, a2), frame, inner, 0.3),
                    wrong_of(law.shift2_ratio(2, frame, law.shift(a2)), inner_state, inner, 0.3),
                ),
            ),
            (
                Component(
                    "treatment",
                    wrong_of(law.shift2_ratio(1, frame, a1), frame, outer, 1.1),
                    wrong_of(law.shift2_ratio(1, frame, law.shift(a1)), outer_state, outer, 1.1),
                ),
            ),
        )
    )


# ------------------------------------------------------------------ learners


def nested3_learners(*, wrong: bool) -> dict[str, BaseEstimator]:
    if wrong:
        return {
            "node 3": Table(lambda row: _wrong(row, 0.1)),
            "node 2": Table(lambda row: _wrong(row, 0.9)),
            "node 1": Table(lambda row: _wrong(row, 1.7)),
        }
    return {
        "node 3": Table(lambda row: law.outcome_mean(*(int(v) for v in row))),
        "node 2": Table(lambda row: law.node2_mean(*(int(v) for v in row))),
        "node 1": Table(lambda row: law.node1_mean(*(int(v) for v in row))),
    }


def shift2_learners(*, wrong: bool) -> dict[str, BaseEstimator]:
    probs = np.asarray(law.SHIFT_PROBS, dtype=float)
    if wrong:
        return {
            "node 2": Table(lambda row: _wrong(row, 0.4)),
            "node 1": Table(lambda row: _wrong(row, 2.2)),
        }
    return {
        "node 2": Table(lambda row: float(law._q(probs, *(int(v) for v in row)))),
        "node 1": Table(lambda row: float(law.shift2_q1(probs, *(int(v) for v in row)))),
    }


def _with_learners(functional: NestedFunctional, learners: dict[str, Any]) -> NestedFunctional:
    stages = tuple(replace(stage, learner=learners[stage.name]) for stage in functional.stages)
    return replace(functional, stages=stages)


LAWS = {
    "nested3": (nested3, law.nested_frame, nested3_representer, nested3_learners),
    "shift2": (shift2, law.shift2_frame, shift2_representer, shift2_learners),
}


def _fit(
    name: str, *, wrong: bool = False, representer: ComposedRepresenter | None = None
) -> tuple[NestedFit, pd.DataFrame, NestedFunctional]:
    build, frame_of, representer_of, learners_of = LAWS[name]
    frame = frame_of()
    functional = _with_learners(build(), learners_of(wrong=wrong))
    composed = representer_of(frame, wrong=wrong) if representer is None else representer
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fit_nested(
            FunctionalStack((functional,)),
            frame,
            {functional.parameter_key: composed},
            learner=None,
            folds=Folds.single(len(frame)),
            strategy="analytic",
            weights=frame["mass"].to_numpy(),
            q_bounds=(0.0, 1.0),
        )
    return fit, frame, functional


def _truth(name: str) -> float:
    return law.NESTED_TRUTH if name == "nested3" else law.SHIFT2_TRUTH


def _eif(name: str) -> np.ndarray:
    return law.nested_eif() if name == "nested3" else law.shift2_eif()


# ------------------------------------------------------------------ the law and its premises


def test_the_laws_are_distributions_and_their_eifs_are_centred() -> None:
    assert law.NESTED_PROBS.sum() == pytest.approx(1.0, abs=1e-14)
    assert law.NESTED_PROBS.min() > 0.0
    for name, probs in (("nested3", law.NESTED_PROBS), ("shift2", law.SHIFT_PROBS)):
        assert float(np.sum(np.asarray(probs) * _eif(name))) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("name", list(LAWS))
def test_every_stage_representer_is_nonconstant_on_its_residual_rows(name: str) -> None:
    fit, _, _ = _fit(name)
    for record in fit.stages[next(iter(fit.stages))]:
        values = record.alpha[record.residual_rows]
        assert np.ptp(values) > 1e-3, record.stage


def test_shift2_alpha_differs_from_alpha_star_on_the_outer_regression_rows() -> None:
    fit, _, _ = _fit("shift2")
    outer = fit.stages["shift2"][1]
    assert np.max(np.abs(outer.alpha - outer.alpha_star)[outer.residual_rows]) > 0.1


# ------------------------------------------------------------------ T-GATEAUX


@pytest.mark.parametrize("name", list(LAWS))
def test_the_stored_curve_is_the_gateaux_derivative(name: str) -> None:
    fit, _frame, functional = _fit(name)
    records = fit.stages[functional.parameter_key]
    for record in records:
        assert np.max(np.abs(record.epsilon)) <= 1e-10, record.stage
    assert fit.estimates[functional.parameter_key] == pytest.approx(_truth(name), abs=1e-12)
    w = fit.weights
    stored = fit.curves[functional.parameter_key] / w
    np.testing.assert_allclose(stored, _eif(name), rtol=1e-8, atol=1e3 * RIESZ_FLOOR)
    # The mutation: one stage's residual term with its sign flipped.
    psi = float(np.average(records[-1].targeted_plugin, weights=w))
    flipped = records[-1].targeted_plugin - psi
    for record in records:
        sign = -1.0 if record.stage == 0 else 1.0
        flipped = flipped + sign * record._weighted_residual()
    assert np.max(np.abs(flipped - _eif(name))) > 1e3 * RIESZ_FLOOR


@pytest.mark.parametrize("name", list(LAWS))
def test_the_products_are_formed_innermost_first(name: str) -> None:
    fit, frame, functional = _fit(name)
    composed = LAWS[name][2](frame)
    records = fit.stages[functional.parameter_key]
    count = len(records)
    for j, record in enumerate(records):
        assert record.paper_index == count - j
        observed = np.prod([composed.alpha(k) for k in range(j, count)], axis=0)
        np.testing.assert_allclose(record.omega_observed, observed, rtol=1e-14)
        outer = np.prod([composed.alpha(k) for k in range(j + 1, count)], axis=0)
        np.testing.assert_allclose(
            record.omega_plugin[:, 0], composed.alpha_star(j)[:, 0] * outer, rtol=1e-14
        )
        product = np.prod([component.observed for component in record.components], axis=0)
        np.testing.assert_allclose(record.alpha, product, rtol=1e-14)


# ------------------------------------------------------------------ T-REMAINDER


def _groups(frame: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    keys = frame[list(columns)].to_numpy(dtype=float)
    _, codes = np.unique(keys, axis=0, return_inverse=True)
    return codes.reshape(-1)


def _sides(
    fit: NestedFit, frame: pd.DataFrame, functional: NestedFunctional, truth: ComposedRepresenter
) -> tuple[float, float]:
    """Both sides of the storage-order remainder identity, from the stored arrays."""
    p = frame["mass"].to_numpy()
    records = fit.stages[functional.parameter_key]
    plugin = records[-1].targeted_plugin
    psi = float(np.sum(p * plugin))
    curve = plugin - psi
    for record in records:
        curve = curve + record._weighted_residual()
    left = psi - _truth_of(functional) + float(np.sum(p * curve))
    right = 0.0
    for j, (stage, record) in enumerate(zip(functional.stages, records, strict=True)):
        rows = record.residual_rows
        codes = _groups(frame, stage.regressors)
        qtilde = np.zeros(len(frame))
        for code in np.unique(codes[rows]):
            cell = rows & (codes == code)
            qtilde[cell] = np.sum(p[cell] * record.residual_source[cell]) / np.sum(p[cell])
        gap = record.omega_observed - truth.omega_observed(j)
        right += float(np.sum((p * gap * (qtilde - record.targeted_observed))[rows]))
    return left, right


def _truth_of(functional: NestedFunctional) -> float:
    return law.NESTED_TRUTH if functional.name == "regimen" else law.SHIFT2_TRUTH


@pytest.mark.parametrize("name", list(LAWS))
def test_the_stored_arrays_satisfy_the_storage_order_remainder(name: str) -> None:
    fit, frame, functional = _fit(name, wrong=True)
    truth = LAWS[name][2](frame)
    records = fit.stages[functional.parameter_key]
    for j, record in enumerate(records):
        rows = record.residual_rows
        # Both nuisances are wrong at every residual row, and every stage's fluctuation moved.
        assert np.min(np.abs(record.omega_observed - truth.omega_observed(j))[rows]) > 1e-4
        assert np.max(np.abs(record.epsilon)) > 1e-4, j
        assert record.fluctuation.converged
    left, right = _sides(fit, frame, functional, truth)
    assert abs(right) > 1e3 * RIESZ_FLOOR
    assert left == pytest.approx(right, rel=1e-12, abs=1e-13)


def _mutated(monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    """Replace the engine's product or plug-in composition by a wrong one."""
    if mutation == "reversed product":

        def omega_observed(self: ComposedRepresenter, stage: int) -> np.ndarray:
            return np.prod([self.alpha(k) for k in range(stage + 1)], axis=0)

        def omega_plugin(self: ComposedRepresenter, stage: int) -> np.ndarray:
            inner = np.prod([self.alpha(k) for k in range(stage)] or [1.0], axis=0)
            return self.alpha_star(stage) * np.reshape(inner, (-1, 1))

        monkeypatch.setattr(ComposedRepresenter, "omega_observed", omega_observed)
        monkeypatch.setattr(ComposedRepresenter, "omega_plugin", omega_plugin)
    elif mutation == "all starred":

        def all_starred(self: ComposedRepresenter, stage: int) -> np.ndarray:
            out = self.alpha_star(stage)
            for outer in range(stage + 1, self.n_stages):
                out = out * self.alpha_star(outer)
            return out

        monkeypatch.setattr(ComposedRepresenter, "omega_plugin", all_starred)
    elif mutation == "observed-state plug-in":
        solve = nested_module.solve_stage

        def observed_state(*args: Any, **kwargs: Any) -> Any:
            fluctuation = solve(*args, **kwargs)
            q = fluctuation.targeted.observed
            targeted = InitialFit(q, dict.fromkeys(fluctuation.targeted.arms, q))
            return replace(fluctuation, targeted=targeted)

        monkeypatch.setattr(nested_module, "solve_stage", observed_state)
    else:  # pragma: no cover - the parametrization names every mutation
        raise KeyError(mutation)


def _reversed(composed: ComposedRepresenter) -> ComposedRepresenter:
    return ComposedRepresenter(composed.components[::-1])


@pytest.mark.parametrize(
    ("name", "mutation"),
    [
        ("nested3", "reversed storage"),
        ("nested3", "reversed product"),
        ("nested3", "observed-state plug-in"),
        ("shift2", "observed-state plug-in"),
        ("shift2", "all starred"),
    ],
)
def test_a_wrong_composition_breaks_the_remainder(
    monkeypatch: pytest.MonkeyPatch, name: str, mutation: str
) -> None:
    frame = LAWS[name][1]()
    truth = LAWS[name][2](frame)
    representer = None
    if mutation == "reversed storage":
        representer = _reversed(LAWS[name][2](frame, wrong=True))
    else:
        _mutated(monkeypatch, mutation)
    fit, frame, functional = _fit(name, wrong=True, representer=representer)
    left, right = _sides(fit, frame, functional, truth)
    assert abs(left - right) > 1e3 * RIESZ_FLOOR, (left, right)


# ------------------------------------------------------------------ T-STAR-INERT


def test_the_all_starred_product_is_inert_on_the_indicator_law(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On ``NESTED3`` the all-starred mutation leaves the remainder unchanged.

    An indicator stage has ``alpha[k] = alpha_star[k]`` on every row that followed the stages
    outside ``j``. The rows where they differ lie outside stage ``j + 1``'s residual rows, and
    the recursion discards the plug-ins there. Should a catalog law make this mutation bite,
    this test fails and the mutation joins T-REMAINDER on that law.
    """
    fit, frame, functional = _fit("nested3", wrong=True)
    truth = nested3_representer(frame)
    expected = _sides(fit, frame, functional, truth)
    _mutated(monkeypatch, "all starred")
    starred, _, _ = _fit("nested3", wrong=True)
    sides = _sides(starred, frame, functional, truth)
    np.testing.assert_allclose(sides, expected, rtol=1e-12, atol=1e-14)
    # The mutation is not vacuous on the arrays: the plug-in covariate moved off R_{j+1}.
    for j in (0, 1):
        plain, mutated = fit.stages["regimen"][j], starred.stages["regimen"][j]
        moved = np.abs(plain.omega_plugin - mutated.omega_plugin)[:, 0] > 1e-6
        assert moved.any(), j
        assert not np.any(moved & fit.stages["regimen"][j + 1].residual_rows), j


@pytest.mark.parametrize("terms", [1, 2])
def test_a_one_stage_plug_in_product_is_its_alpha_star(terms: int) -> None:
    """At ``J = 1`` there is no outer stage, so the all-starred product is ``alpha_star``."""
    rng = np.random.default_rng(0)
    stage = (
        Component("treatment", rng.uniform(size=20), rng.uniform(size=(20, terms))),
        Component("observation", rng.uniform(size=20), rng.uniform(size=(20, terms))),
    )
    composed = ComposedRepresenter((stage,))
    assert np.array_equal(composed.omega_plugin(0), composed.alpha_star(0))
    assert np.array_equal(composed.omega_observed(0), composed.alpha(0))


# ------------------------------------------------------------------ declarations


def test_a_stage_map_that_is_not_an_average_is_refused() -> None:
    functional = shift2()
    inner = replace(
        functional.stages[0],
        plugin_map=(Evaluation(lambda f: f.assign(A2=law.shift(f.A2).astype(float)), 2.0),),
    )
    functional = replace(functional, stages=(inner, functional.stages[1]))
    frame = law.shift2_frame()
    with pytest.raises(CapabilityError, match="sum to one"):
        fit_nested(
            FunctionalStack((_with_learners(functional, shift2_learners(wrong=False)),)),
            frame,
            {"shift2": shift2_representer(frame)},
            learner=None,
            folds=Folds.single(len(frame)),
            strategy="analytic",
            q_bounds=(0.0, 1.0),
        )


def test_an_outer_stage_must_read_a_history_of_the_inner_stage() -> None:
    functional = shift2()
    outer = replace(functional.stages[1], regressors=("W", "A1", "Y"))
    with pytest.raises(DataError, match="nested histories"):
        NestedFunctional("bad", (functional.stages[0], outer))


def test_a_state_that_moves_an_outer_regressor_is_refused() -> None:
    functional = shift2()
    inner = replace(
        functional.stages[0], plugin_map=(Evaluation(lambda f: f.assign(A1=0.0, A2=0.0)),)
    )
    with pytest.raises(DataError, match="outer-stage regressor"):
        NestedFunctional("bad", (inner, functional.stages[1])).validate(law.shift2_frame())


def test_the_outermost_stage_averages_over_every_row() -> None:
    functional = nested3()
    outer = replace(
        functional.stages[2],
        moment_rows=lambda f: (f.W > 0).to_numpy(),
        residual_rows=lambda f: ((f.W > 0) & (f.A1 == 1)).to_numpy(),
    )
    with pytest.raises(DataError, match="every row"):
        NestedFunctional("bad", (*functional.stages[:2], outer)).validate(law.nested_frame())


def test_residual_rows_outside_the_inner_moment_rows_are_refused() -> None:
    functional = nested3()
    middle = replace(functional.stages[1], residual_rows=lambda f: (f.A1 == 1).to_numpy())
    with pytest.raises(DataError, match="outside that stage's moment rows"):
        NestedFunctional("bad", (functional.stages[0], middle, functional.stages[2])).validate(
            law.nested_frame()
        )


def test_a_representer_with_the_wrong_stage_count_is_refused() -> None:
    frame = law.shift2_frame()
    composed = shift2_representer(frame)
    with pytest.raises(DataError, match="stage"):
        fit_nested(
            FunctionalStack((_with_learners(shift2(), shift2_learners(wrong=False)),)),
            frame,
            {"shift2": ComposedRepresenter(composed.components[:1])},
            learner=None,
            folds=Folds.single(len(frame)),
            strategy="analytic",
            q_bounds=(0.0, 1.0),
        )
