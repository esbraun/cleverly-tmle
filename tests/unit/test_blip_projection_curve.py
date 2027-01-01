"""The blip projection on curve outcomes, on exact laws (X99 B1, B2, B15's M12, M17 and M20).

Law V is a survival outcome reported at horizons 2 and 3, law R a repeated outcome at the same
horizons, and law El a survival outcome whose second cause ``D`` is eliminated
(``eliminate=["D"]``), so its pre-node retention is the product of the censoring factor and
the competing factor.  Ec is El with ``D`` competing, so the fit reports both causes.  Each
fit lays a law of :mod:`tests.discrete_law_blip` out as rows weighted by their probabilities,
with saturated learners.  Each mutation's gap is computed by the law module and asserted
against its floor before the mutation's own test runs; a missed floor redesigns the law, not
the test.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
import pytest

from cleverly.learners import GLM
from cleverly.longitudinal import BlipProjectionResult
from cleverly.longitudinal import _prefix as prefix_module
from cleverly.longitudinal import blip as module
from cleverly.longitudinal import data as data_module

from .. import discrete_law_blip as laws
from ._source_mutation import mutate
from .test_blip_projection_exact import CURVE, EXACT, _Shifted, curves, fit, reported, truth
from .test_blip_projection_prefix import (
    FLOOR,
    WRONG_REGRESSIONS,
    _CellMeans,
    _mean_curve,
    _stage_b_solved,
)
from .test_blip_projection_stack import _assessed

# These checks read the first-order curve.
pytestmark = pytest.mark.usefixtures("first_order_projections")

#: Law R's designs reach eight binary columns, where a saturated GLM's Newton iteration stops
#: short of machine precision; a cell mean is the same fit without the iteration.
CELL_MEANS = _CellMeans()
#: The horizon blocks of V differ by at least this much, so a pooled coefficient misses.
HORIZON_FLOOR = 0.02


#: The laws that are variants of a registered one.
VARIANTS = {
    "Ec": lambda: laws.law_el(eliminated=False),
    "Rq": lambda: laws.law_r(pre_censoring=True),
    "El3-none2": lambda: laws.law_el3(events_at_two=False),
}


def _law(name: str) -> laws.Law:
    return VARIANTS[name]() if name in VARIANTS else laws.LAWS[name]()


def _settings(name: str) -> dict[str, Any]:
    if name not in ("R", "Rq"):
        return {}
    return {
        "outcome_learner": CELL_MEANS,
        "treatment_learner": CELL_MEANS,
        "censoring_learner": CELL_MEANS,
    }


@cache
def _fit(name: str, copies: int = 1) -> BlipProjectionResult:
    return fit(_law(name), copies=copies, **_settings(name))


def _gaps(law: laws.Law, result: BlipProjectionResult) -> list[float]:
    return [
        float(np.max(np.abs(reported(result, node) - truth(law, node)))) for node in law.features
    ]


class _Scaled(_Shifted):
    """A saturated outcome learner off by ``1.6 logit + shift`` at every regression.

    The error is not constant on the logit, so each horizon's initial is off by a different
    amount and only a fluctuation per horizon removes both.
    """

    def _moved(self, X: Any, mean: np.ndarray) -> np.ndarray:
        del X
        mean = np.clip(mean, 1e-12, 1 - 1e-12)
        return 1.0 / (1.0 + np.exp(-(1.6 * np.log(mean / (1.0 - mean)) + self.shift)))


def _largest_epsilon(result: BlipProjectionResult) -> float:
    """The largest stage-A fluctuation coefficient over every node and time."""
    return max(
        float(np.max(np.abs(np.atleast_1d(step.epsilon))))
        for node_fit in result._node_fits
        for msm_fit in node_fit.msm_fits
        for step in msm_fit.nodes
    )


# ---------------------------------------------------------------------- B1, B2


@pytest.mark.parametrize("name", ["V", "R", "Rq", "El", "Ec", "El3", "El3-none2"])
@pytest.mark.parametrize("copies", [1, 5])
def test_b1_every_slot_is_the_enumerated_projection(name: str, copies: int) -> None:
    law = _law(name)
    result = _fit(name, copies)
    for node in law.features:
        np.testing.assert_allclose(reported(result, node), truth(law, node), rtol=0, atol=EXACT)


def test_b1_the_el_truth_is_the_plan_number() -> None:
    """The law module reproduces ``design_numbers.make_el``'s node-2 projection."""
    np.testing.assert_allclose(truth(laws.law_el(), 2), [0.1984, -0.1285, 0.0126], atol=1e-4)


def test_b1_each_cause_of_a_competing_fit_has_its_own_coefficients() -> None:
    result = _fit("Ec")
    declared = result.config.nodes[result._node(2)]
    assert {cause for cause, _ in declared.slots} == {"Y", "D"}
    assert any(" @ t=3" in name and ", D" in name for name in result)


@pytest.mark.parametrize("name", ["V", "R", "Rq", "El", "Ec", "El3", "El3-none2"])
def test_b2_the_curve_is_the_derivative_of_the_functional(name: str) -> None:
    law = _law(name)
    result = _fit(name)
    for node in law.features:
        np.testing.assert_allclose(curves(result, node), laws.eif(law, node), rtol=0, atol=CURVE)


# ------------------------------------------------------------- the horizon blocks


def test_v_horizons_have_different_projections() -> None:
    """The witness the pooled-design control needs: the horizon blocks differ."""
    law = laws.law_v()
    for node in law.features:
        h2, h3 = (laws.projection(law, node, horizon=h).real.ravel() for h in law.horizons)
        assert np.max(np.abs(h2 - h3)) >= HORIZON_FLOOR, (node, h2, h3)


@pytest.mark.parametrize("name", ["V", "R", "Ec"])
def test_b1_a_wrong_initial_is_targeted_per_slot(name: str) -> None:
    """Every outcome regression off by ``1.6 logit + 0.3``: the fit moves and stays exact.

    The witness of the curve at a nonzero stage-A fluctuation on each outcome kind: the
    survival horizons (V), the repeated outcome (R) and both causes of a competing fit (Ec).
    """
    law = _law(name)
    settings = {**_settings(name), "outcome_learner": _Scaled()}
    result = fit(law, **settings)
    assert _largest_epsilon(result) > 1e-3
    assert max(_gaps(law, result)) < EXACT
    # P_n IC, as the stage-B witness reads it.
    assert _mean_curve(result) < 1e-10


def test_a_design_pooled_over_horizons_misses(monkeypatch: pytest.MonkeyPatch) -> None:
    """One block for every horizon solves only the sum of the horizons' scores."""
    mutate(
        monkeypatch, module, module, "_node_design", [("    if not horizons:\n", "    if True:\n")]
    )
    mutate(
        monkeypatch,
        module,
        module.BlipProjection,
        "_node_estimator",
        [
            (
                "return designs[(label, horizon if curve else None)]",
                "return designs[(label, None)]",
            )
        ],
    )
    monkeypatch.setattr(module, "_corrected", lambda *args, **settings: ())
    law = laws.law_v()
    assert max(_gaps(law, fit(law, outcome_learner=_Scaled()))) > FLOOR


# ------------------------------------------------------------- B15, M12


def test_m12_keeping_the_units_with_an_earlier_event_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A unit whose event fell before the node, kept with its history filled, is projected."""
    law = laws.law_v()
    at = laws.alive_through(law, 1)
    assert sum(mass for (_, mass), alive in zip(law.support, at, strict=True) if not alive) > 0.05
    mutate(
        monkeypatch,
        data_module,
        data_module.LongitudinalData,
        "from_node",
        [
            (
                "rows = self.uncensored_through(time - 1) & self.event_free_through(time - 1)",
                "rows = self.uncensored_through(time - 1)",
            )
        ],
    )
    mutate(
        monkeypatch,
        module,
        module,
        "_rows_at",
        [
            (
                "data.uncensored_through(time - 1) & data.event_free_through(time - 1)",
                "data.uncensored_through(time - 1)",
            )
        ],
    )
    mutate(
        monkeypatch,
        module,
        module.BlipProjection,
        "_evaluate",
        [("phi = _phi(data, layout)[rows]", "phi = np.nan_to_num(_phi(data, layout)[rows])")],
    )
    result = fit(law)
    assert float(np.max(np.abs(reported(result, 2) - truth(law, 2)))) > FLOOR


# ------------------------------------------------------- stage B on a survival outcome


@pytest.mark.parametrize("name", ["El", "Ec", "El3"])
def test_stage_b_at_a_nonzero_fluctuation_is_exact(name: str) -> None:
    """Branch (ii): main-terms stage-B regressions at node 1, the retention right."""
    law = _law(name)
    # The node-1 stage stacks nine components, and El's relative score stalls at 3.1e-12 in
    # rounding, so the fluctuation is held to 1e-11; the checks below stay at EXACT.
    result = fit(law, pseudo_learner=WRONG_REGRESSIONS, tol=1e-11)
    stage = next(stage for stage in result.prefix_fits if stage is not None)
    assert max(float(np.max(np.abs(n.epsilon))) for n in stage.nodes if n is not None) > 1e-3
    _stage_b_solved(result)
    assert max(_gaps(law, result)) < EXACT
    assert _mean_curve(result) < 1e-10


def test_stage_b_without_the_rows_whose_event_fell_at_the_node_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A unit with its event at ``s`` is observed after ``s`` with target zero; dropping it misses."""
    mutate(
        monkeypatch,
        prefix_module,
        prefix_module,
        "_observed_after",
        [
            (
                "data.uncensored_through(time) & data.event_free_through(time - 1)",
                "data.uncensored_through(time) & data.event_free_through(time)",
            )
        ],
    )
    law = laws.law_el()
    result = fit(law)
    assert float(np.max(np.abs(reported(result, 2) - truth(law, 2)))) > FLOOR


# ------------------------------------------------------------- M17, M20


#: The retention factor each mutation keeps in place of the product.
FACTORS = {
    "censoring": "factors.append(kept)",
    "competing": "factors.append(competing[-1])",
}


@cache
def _el_gaps() -> dict[str, tuple[np.ndarray, float]]:
    return laws.el_gaps(laws.law_el())


def test_m17_m20_the_law_gaps_clear_their_floors() -> None:
    gaps = _el_gaps()
    beta, curve = gaps["product"]
    np.testing.assert_allclose(beta, 0.0, rtol=0, atol=EXACT)
    assert curve < EXACT
    for factor in FACTORS:
        beta, curve = gaps[factor]
        assert np.max(np.abs(beta)) >= FLOOR, (factor, beta)
        assert curve >= FLOOR, (factor, curve)


def test_m17_m20_the_product_is_exact_under_branch_two() -> None:
    law = laws.law_el()
    result = fit(law, pseudo_learner=WRONG_REGRESSIONS)
    np.testing.assert_allclose(reported(result, 2), truth(law, 2), rtol=0, atol=EXACT)


@pytest.mark.parametrize("factor", list(FACTORS), ids=["M17", "M20"])
def test_m17_m20_one_retention_factor_misses_by_the_law_gap(
    monkeypatch: pytest.MonkeyPatch, factor: str
) -> None:
    beta, curve = _el_gaps()[factor]
    assert np.max(np.abs(beta)) >= FLOOR
    assert curve >= FLOOR
    mutate(
        monkeypatch,
        prefix_module,
        prefix_module,
        "fit_prefix_retention",
        [("factors.append(kept * competing[-1])", FACTORS[factor])],
    )
    monkeypatch.setattr(module, "fit_prefix_retention", prefix_module.fit_prefix_retention)
    law = laws.law_el()
    wrong = fit(law, pseudo_learner=WRONG_REGRESSIONS)
    gap = reported(wrong, 2) - truth(law, 2)
    np.testing.assert_allclose(gap, beta.ravel(order="F"), rtol=0, atol=1e-8)
    # At oracle regressions the coefficient is exact and the curve is not: the wrong factor
    # reaches the curve through the pre-node stage and through kappa.
    oracle = fit(law)
    np.testing.assert_allclose(reported(oracle, 2), truth(law, 2), rtol=0, atol=EXACT)
    assert float(np.max(np.abs(curves(oracle, 2) - laws.eif(law, 2)))) > FLOOR


def test_the_competing_factor_reaches_the_reports() -> None:
    """El's retention keeps its competing factor, and a failed candidate of it warns."""
    from sklearn.linear_model import LogisticRegression

    from cleverly import SuperLearner

    class _Broken(LogisticRegression):
        def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
            raise ValueError("this candidate always fails")

    law = laws.law_el()
    plain = _fit("El")
    assert plain.retention is not None and plain.retention.competing is not None
    np.testing.assert_allclose(
        plain.retention.factors[:, 0],
        plain.retention.competing[:, 0] * laws.true_retention(law, 1, factor="censoring"),
        rtol=0,
        atol=EXACT,
    )
    record = plain.nuisance_report()["node 2 (A2)"]["pre_node"]["s=1"]
    assert record["competing_learners"] == ()
    broken = fit(
        law,
        competing_learner=SuperLearner(
            [LogisticRegression(), _Broken()], task="classification", n_folds=2, random_state=0
        ),
    )
    record = broken.nuisance_report()["node 2 (A2)"]["pre_node"]["s=1"]
    assert record["competing_learners"]
    item = _assessed(broken, "nuisance_models")
    assert item.status.value == "warning" and "competing" in item.detail


@pytest.mark.parametrize(
    ("name", "kind", "missing"),
    [
        ("V", "survival", ("censoring",)),
        ("R", "repeated", ("censoring",)),
        ("El", "survival", ("censoring", "eliminated")),
        ("Ec", "competing", ("censoring",)),
    ],
)
def test_the_key_records_the_outcome_kind_and_the_eliminated_cause(
    name: str, kind: str, missing: tuple[str, ...]
) -> None:
    """A support row is keyed by the outcome kind and by ``eliminate=``; none exists yet."""
    result = _fit(name)
    key = result.config.support_key
    assert key is not None
    assert key.family == frozenset({kind, "blip_projection"})
    assert key.missing == missing
    assert all(estimate.support.label == "experimental" for estimate in result.values())


# ------------------------------------------- stage B at node 3, after an earlier event


def test_el3_has_a_nonzero_node_three_blip_and_events_before_it() -> None:
    """The witness the node-3 checks need: units dead at node 1, and a blip to project."""
    for name in ("El3", "El3-none2"):
        law = _law(name)
        assert np.max(np.abs(truth(law, 3))) > 0.1, name
        dead = ~laws.alive_through(law, 1)
        assert sum(mass for (_, mass), out in zip(law.support, dead, strict=True) if out) > 0.05


@pytest.mark.parametrize("pseudo", ["default", "gaussian"])
def test_with_no_event_at_the_node_before_the_zero_target_stays_in_the_range(pseudo: str) -> None:
    """Events at node 1 and none at node 2, uniform weight: stage B at node 3 is exact.

    The zero target of the units dead at node 1 must enter the scaling range and the constant
    rule. Without it a binomial stage B refuses the out-of-range targets, and a Gaussian one
    keeps ``M[intercept, intercept]`` at one in place of the share still at risk.
    """
    law = _law("El3-none2")
    settings: dict[str, Any] = {"weighted": False}
    if pseudo == "gaussian":
        settings["pseudo_learner"] = GLM(family="gaussian", interactions=8, tol=1e-13)
    result = fit(law, **settings)
    unit = truth(law, 3, weight=lambda h: 1.0)
    np.testing.assert_allclose(reported(result, 3), unit, rtol=0, atol=EXACT)
    np.testing.assert_allclose(
        curves(result, 3), laws.eif(law, 3, weight=lambda h: 1.0), rtol=0, atol=CURVE
    )


@pytest.mark.parametrize(
    ("function", "edit"),
    [
        ("target_prefix", ("        result[_dead_at(data, node - 1)] = 0.0\n", "")),
        (
            "_fold_regressions",
            (
                "        current = np.where(_dead_at(data, node)[:, None], -lower / span, current)\n",
                "",
            ),
        ),
    ],
    ids=["targeted value", "fold regressions"],
)
def test_el3_a_dead_row_carried_at_its_value_breaks_the_curve(
    monkeypatch: pytest.MonkeyPatch, function: str, edit: tuple[str, str]
) -> None:
    """A unit dead at node 1 carries zero into node 1's regression and fluctuation at node 3."""
    mutate(monkeypatch, prefix_module, prefix_module, function, [edit])
    monkeypatch.setattr(module, "target_prefix", prefix_module.target_prefix)
    law = _law("El3")
    result = fit(law)
    assert float(np.max(np.abs(curves(result, 3) - laws.eif(law, 3)))) > FLOOR


def test_the_competing_factor_falls_back_to_the_censoring_learner() -> None:
    """With no ``competing_learner``, the competing factor is fitted by ``censoring_learner``."""
    from sklearn.linear_model import LogisticRegression

    from cleverly import SuperLearner

    def library(*names: str) -> SuperLearner:
        return SuperLearner(
            [(name, LogisticRegression(C=c)) for name, c in zip(names, (1.0, 10.0), strict=True)],
            task="classification",
            n_folds=2,
            random_state=0,
        )

    result = fit(
        laws.law_el(),
        censoring_learner=library("censor_a", "censor_b"),
        treatment_learner=library("treat_a", "treat_b"),
    )
    record = result.nuisance_report()["node 2 (A2)"]["pre_node"]["s=1"]
    assert record["competing_learners"]
    for diagnostics in record["competing_learners"]:
        assert set(diagnostics.names) == {"censor_a", "censor_b"}
