"""The structural nested mean estimator: exact laws, curves, mutations and refusals.

Each exact law of :mod:`tests.discrete_law_structural` is a finite table with the exact
probabilities as weights.  A saturated learner then returns the population conditional means,
so the fit returns the population solution.  The truths come from an independent g-formula
enumeration.

* W1 compares the coefficients, the reference mean, the regimen levels and the contrasts with
  the truth on laws S2, S3, K, C, H and P.
* W3 differentiates each second-stage estimator in the observation weights, with the nuisances
  held fixed, and compares the derivative with the influence curve.
* W4 gives the population limit of the structural fit on two laws where the declared features
  are too few, in closed form.
* W5 fits law M, where the second treatment reads a covariate the period state omits.
* M1 to M7 each break one line of the estimator and require a witness to fail with the limit
  that the broken line implies.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

import cleverly
from cleverly.exceptions import CapabilityError, DataError, MethodConfigurationError, RefusalReason
from cleverly.inference.cluster import cluster_sums, influence_covariance
from cleverly.inference.multiplier import multiplier_critical_value, simultaneous_bands
from cleverly.interventions import Shift, Stochastic
from cleverly.learners import GLM
from cleverly.learners.crossfit import Folds
from cleverly.longitudinal import (
    LTMLE,
    DynamicRegimen,
    LongitudinalData,
    Repeated,
    StructuralNestedMean,
    StructuralNestedMeanResult,
    snmm,
)
from cleverly.longitudinal import _blip_features as features
from cleverly.longitudinal import structural as module
from cleverly.longitudinal.structural import CELL_INFORMATION_FLOOR
from tests.studies import structural_nested_mean_laws as snmm_laws

from .. import discrete_law_structural as laws
from ._inference_status_support import assert_shows_interval
from ._source_mutation import mutate

#: Saturated learners for the exact laws: every product of the binary and few-valued columns.
OUTCOME = GLM(family="gaussian", interactions=8, tol=1e-13)
TREATMENT = GLM(interactions=8, tol=1e-13)
EXACT = 1e-9


def _fit(
    law: laws.Law,
    features: dict[Any, Any] | None = None,
    regimens: Any = None,
    **settings: Any,
) -> StructuralNestedMeanResult:
    settings = {
        "outcome_learner": OUTCOME,
        "treatment_learner": TREATMENT,
        "n_folds": 1,
        "simultaneous": False,
        **settings,
    }
    table = laws.frame(law)
    with snmm_laws.population_fit(table):
        return StructuralNestedMean(regimens, blip_features=features, **settings).fit(
            table,
            outcome="Y",
            treatment=law.treatments,
            baseline=law.baseline,
            time_varying=law.time_varying,
            weights="p",
            family="gaussian",
            continuous_treatment=list(law.doses),
        )


def _regimens(law: laws.Law) -> dict[str, list[float]]:
    return {
        "r" + "".join(f"{value:g}" for value in assignment).replace("-", "m"): list(assignment)
        for assignment in laws.static_assignments(law)
    }


#: The coefficients each exact law declares, node by node, as ``(features, rows)``.  A row of
#: ``rows`` lists one coefficient per feature for one coding component.  Written by hand from
#: the structural equations of each law and checked against the g-formula below.
TRUTH: dict[str, dict[str, Any]] = {
    "S2": {"features": None, "psi": [[[1.28]], [[0.5]]]},
    "S3": {"features": None, "psi": [[[1.15]], [[0.95]], [[0.6]]]},
    "K": {
        "features": None,
        "psi": [
            [[1.0 + 0.7 * laws.K_SHIFT[1], 0.4 + 0.7 * laws.K_SHIFT[2]]],
            [[laws.K_EFFECT_2[1], laws.K_EFFECT_2[2]]],
        ],
    },
    "C": {"features": None, "psi": [[[0.97]], [[0.6]]]},
    "H": {
        "features": {1: ["W"], 2: ["W", "A1"]},
        "psi": [[[1.14], [0.5]], [[0.5], [0.4], [0.6]]],
    },
    "P": {"features": {2: ["A1"]}, "psi": [[[1.28]], [[0.5], [1.5]]]},
}


def _phi_of(features: dict[Any, Any] | None, node: int) -> Callable[[dict[str, float]], np.ndarray]:
    terms = [] if not features else list(features.get(node, []))

    def phi(history: dict[str, float]) -> np.ndarray:
        return np.array([1.0, *(history[name] for name in terms)])

    return phi


def _coding_of(law: laws.Law, node: int) -> Callable[[float], np.ndarray]:
    treatment = law.treatments[node - 1]
    if treatment in law.doses:
        return lambda level: np.array([level])
    levels = sorted({path[treatment] for path, _ in laws.paths(law)})
    return lambda level: np.array([1.0 * (level == other) for other in levels[1:]])


def _levels_of(law: laws.Law, node: int) -> list[float]:
    treatment = law.treatments[node - 1]
    return sorted({path[treatment] for path, _ in laws.paths(law)})


@pytest.mark.parametrize("name", list(TRUTH))
def test_the_declared_coefficients_are_the_blips_of_the_law(name: str) -> None:
    """The hand-written truth table satisfies the structural model, by the g-formula."""
    law = laws.LAWS[name]()
    declared = TRUTH[name]
    for node in range(1, law.n_nodes + 1):
        coefficients = np.array(declared["psi"][node - 1])
        gap = laws.structural_blip_errors(
            law,
            node,
            _levels_of(law, node),
            _phi_of(declared["features"], node),
            coefficients,
            _coding_of(law, node),
        )
        assert gap < EXACT, (name, node, gap)


def _blip_vector(result: StructuralNestedMeanResult, node: int) -> np.ndarray:
    return np.asarray(result.blip(node))


@pytest.mark.parametrize("name", list(TRUTH))
def test_w1_exact_law_returns_the_truth(name: str) -> None:
    """W1: coefficients, E[Y(0)], every regimen level and every contrast equal the g-formula."""
    law = laws.LAWS[name]()
    declared = TRUTH[name]
    regimens = _regimens(law)
    first = next(iter(regimens))
    result = _fit(law, declared["features"], regimens, reference=first)
    for node in range(1, law.n_nodes + 1):
        assert np.allclose(
            _blip_vector(result, node), np.array(declared["psi"][node - 1]), atol=EXACT
        )
    assert abs(result.psi("ey_reference") - laws.reference_mean(law)) < EXACT
    truth = {label: laws.regimen_mean(law, values) for label, values in regimens.items()}
    for label, value in truth.items():
        assert abs(result.psi(f"ey_regimen[{label}]") - value) < EXACT, label
        if label != first:
            name_ = f"ate_regimen[{label} vs {first}]"
            assert abs(result.psi(name_) - (value - truth[first])) < EXACT, name_
    # The rows of a law are its cells with unequal masses, and few of them decide an estimate.
    assert result.inference_status in ("influence_curve", "sparse_arm_plugin")


def test_w1_levels_are_named_by_the_users_labels() -> None:
    law = laws.law_k()
    result = _fit(law, None, {"a": [1.0, 2.0], "b": [0.0, 0.0]})
    assert [name for name in result if name.startswith("blip")] == [
        "blip[A1:1.0:intercept]",
        "blip[A1:2.0:intercept]",
        "blip[A2:1.0:intercept]",
        "blip[A2:2.0:intercept]",
    ]
    assert "ate_regimen[b vs a]" in result


def test_w1_static_dose_level_at_an_interior_dose() -> None:
    law = laws.law_c()
    result = _fit(law, None, {"inner": [0.5, 0.25], "zero": [0.0, 0.0]})
    assert abs(result.psi("ey_regimen[inner]") - laws.regimen_mean(law, [0.5, 0.25])) < EXACT


def _expected_mean(law: laws.Law, node: int, target: Callable[[dict[str, float]], float]) -> Any:
    return laws.conditional_mean(law, node, target)


def _context(law: laws.Law, features: dict[Any, Any] | None) -> tuple[Any, Any, Any, Any]:
    """The prepared data, the node layout, the nuisances and the residual stage of a law."""
    frame = laws.frame(law)
    data = LongitudinalData.from_frame(
        frame,
        outcome="Y",
        treatment=law.treatments,
        baseline=law.baseline,
        time_varying=law.time_varying,
        weights="p",
        family="gaussian",
        continuous_treatment=list(law.doses),
    )
    nodes = module._parse_blip_features(data, features)
    learners = module._Learners(OUTCOME, TREATMENT, learner_folds=5, random_state=0)
    nuisances = module._fit_nuisances(data, nodes, learners, Folds.single(data.n), 1)
    return data, nodes, nuisances, module._build_stage(data, nodes, nuisances)


@pytest.mark.parametrize("name", ["H", "P", "K"])
def test_w1_product_nuisances_equal_the_conditional_means_of_the_law(name: str) -> None:
    """Every fitted E[Z_j | H_t] equals the g-formula-free conditional mean of Z_j.

    The product nuisance of a feature that reads an earlier treatment is the mean of the
    product, which is not the product of the means.  The independent value is a lookup over
    the cells of the law.
    """
    law = laws.LAWS[name]()
    features = TRUTH[name]["features"]
    _, nodes, nuisances, _ = _context(law, features)
    frame = laws.frame(law)
    for (t, j), fitted in nuisances.m.items():
        node = nodes[j - 1]
        coding = _coding_of(law, j)
        for k, feature in enumerate(node.features):
            for l in range(node.d):

                def z(
                    path: dict[str, float],
                    feature: Any = feature,
                    l: int = l,
                    j: int = j,
                    coding: Any = coding,
                ) -> float:
                    value = 1.0
                    for factor in feature.factors:
                        if factor.kind == "baseline":
                            value *= path[law.baseline[factor.index]]
                        elif factor.kind == "covariate":
                            value *= path[law.time_varying[factor.node - 1][factor.index]]
                        else:
                            value *= _coding_of(law, factor.node)(
                                path[law.treatments[factor.node - 1]]
                            )[factor.index]
                    return value * coding(path[law.treatments[j - 1]])[l]

                lookup = laws.conditional_mean(law, t, z)
                expected = np.array(
                    [lookup({n: row[n] for n in frame.columns}) for _, row in frame.iterrows()]
                )
                assert np.max(np.abs(fitted[:, k * node.d + l] - expected)) < EXACT, (t, j, k, l)


def test_w1_collinear_features_are_refused() -> None:
    """A feature the history determines at the node adds no treatment variation: refuse."""
    law = laws.law_s2()
    with pytest.raises(CapabilityError) as raised:
        _fit(law, {2: ["A1", ("A1", "A1")]})
    assert raised.value.refusal.reason is RefusalReason.INVALID_DECLARATION


# ----------------------------------------------------------------------------- W5, law M


def test_w5_the_full_history_removes_the_markov_restriction() -> None:
    """Law M: ``A2`` reads ``S1``, which the period state omits.  The fit still equals the truth."""
    law = laws.law_m()
    result = _fit(law, None, {"all": [1.0, 1.0], "none": [0.0, 0.0], "late": [0.0, 1.0]})
    for label, assignment in {"all": [1, 1], "none": [0, 0], "late": [0, 1]}.items():
        assert abs(result.psi(f"ey_regimen[{label}]") - laws.regimen_mean(law, assignment)) < EXACT
    assert abs(result.psi("blip[A2:1.0:intercept]") - 0.5) < EXACT
    assert abs(result.psi("blip[A1:1.0:intercept]") - 1.28) < EXACT


# --------------------------------------------------------------------------- W3, curves


def _functionals(
    data: Any,
    nodes: Any,
    stage: Any,
    regimens: dict[str, list[float]],
    reference: str,
) -> Callable[[np.ndarray], tuple[dict[str, float], dict[str, np.ndarray]]]:
    inputs = {
        label: module._regimen_inputs(data, nodes, codes) for label, codes in regimens.items()
    }

    def evaluate(weights: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        solution = module._solve(stage, weights)
        values: dict[str, float] = {}
        curves: dict[str, np.ndarray] = {}
        stacked = np.concatenate(solution.psi)
        for index in range(stacked.size):
            values[f"psi[{index}]"] = float(stacked[index])
            curves[f"psi[{index}]"] = solution.psi_curve[:, index]
        values["mu0"] = solution.mu0
        curves["mu0"] = solution.mu0_curve
        levels = {
            label: module._level_curve(
                solution, inputs[label], solution.psi_curve, solution.mu0_curve
            )
            for label in regimens
        }
        for label, (value, curve, _, _) in levels.items():
            values[f"level[{label}]"] = value
            curves[f"level[{label}]"] = curve
            if label != reference:
                values[f"contrast[{label}]"] = value - levels[reference][0]
                curves[f"contrast[{label}]"] = curve - levels[reference][1]
        return values, curves

    return evaluate


def _curve_gaps(
    law: laws.Law,
    features: dict[Any, Any] | None,
    regimens: dict[str, list[float]],
    step: float = 1e-6,
) -> dict[str, float]:
    """The largest gap, over rows, between ``n dT/dw_i`` and the curve of row ``i``."""
    data, nodes, _, stage = _context(law, features)
    reference = next(iter(regimens))
    evaluate = _functionals(data, nodes, stage, regimens, reference)
    weights = np.asarray(data.weights, dtype=float)
    values, curves = evaluate(weights)
    gaps = dict.fromkeys(values, 0.0)
    for row in range(data.n):
        up, down = weights.copy(), weights.copy()
        up[row] += step
        down[row] -= step
        high, _ = evaluate(up)
        low, _ = evaluate(down)
        for key in values:
            derivative = data.n * (high[key] - low[key]) / (2.0 * step)
            gaps[key] = max(gaps[key], abs(derivative - curves[key][row] / weights[row]))
    return gaps


W3_CASES: dict[str, dict[str, list[float]]] = {
    "H": {"r00": [0.0, 0.0], "r11": [1.0, 1.0], "r10": [1.0, 0.0], "r01": [0.0, 1.0]},
    "K": {"r00": [0.0, 0.0], "r12": [1.0, 2.0], "r21": [2.0, 1.0], "r22": [2.0, 2.0]},
}


@pytest.mark.parametrize("name", list(W3_CASES))
def test_w3_curves_are_the_derivative_of_the_estimator_in_the_weights(name: str) -> None:
    """W3: the curve of every parameter is n times the derivative in its row's weight."""
    gaps = _curve_gaps(laws.LAWS[name](), TRUTH[name]["features"], W3_CASES[name])
    assert max(gaps.values()) < 1e-6, {k: v for k, v in gaps.items() if v >= 1e-6}


def test_w3_the_check_is_not_vacuous() -> None:
    """The comparison would see a curve that is off by a nonzero term."""
    law = laws.law_h()
    data, nodes, _, stage = _context(law, TRUTH["H"]["features"])
    evaluate = _functionals(data, nodes, stage, W3_CASES["H"], "r00")
    _, curves = evaluate(np.asarray(data.weights, dtype=float))
    assert np.max(np.abs(curves["level[r11]"])) > 0.1
    assert np.max(np.abs(curves["contrast[r11]"] - curves["level[r11]"])) > 1e-3


# --------------------------------------------------------------------------- W4, limits


def _scalar_limit(law: laws.Law, node: int, treatment: str) -> tuple[float, float]:
    """The ratio ``E[Z (Y - q)] / E[Z^2]`` at the last node, with ``Z = A - E[A | H]``.

    Returns the limit and ``E[Z^2]``.  At the last node ``Y - q = beta(H) Z``, so the limit is
    a variance-weighted average of the true blip.
    """
    mean_a = laws.conditional_mean(law, node, lambda p: p[treatment])
    mean_y = laws.conditional_mean(law, node, lambda p: law.outcome(p))
    numerator = laws.moment(
        law, lambda p: (p[treatment] - mean_a(p)) * (law.outcome(p) - mean_y(p))
    )
    denominator = laws.moment(law, lambda p: (p[treatment] - mean_a(p)) ** 2)
    return numerator / denominator, denominator


def test_w4_baseline_only_features_on_law_p_have_a_closed_form_limit() -> None:
    """The node-2 coefficient is a variance-weighted blip: 0.5 + 1.5 E[A1 v] / E[v]."""
    law = laws.law_p()
    result = _fit(law, None, {"r01": [0.0, 1.0], "r00": [0.0, 0.0]}, reference="r00")
    mean_a = laws.conditional_mean(law, 2, lambda p: p["A2"])
    weight_total = laws.moment(law, lambda p: mean_a(p) * (1.0 - mean_a(p)))
    weighted_a1 = laws.moment(law, lambda p: p["A1"] * mean_a(p) * (1.0 - mean_a(p)))
    limit = 0.5 + 1.5 * weighted_a1 / weight_total
    assert abs(result.psi("blip[A2:1.0:intercept]") - limit) < EXACT
    assert abs(result.psi("ate_regimen[r01 vs r00]") - limit) < EXACT
    # The regimen truth is 0.5.  The structural contrast misses it by the closed-form amount.
    assert abs(laws.regimen_mean(law, [0, 1]) - laws.regimen_mean(law, [0, 0]) - 0.5) < EXACT
    assert abs(result.psi("ate_regimen[r01 vs r00]") - 0.5) > 0.05
    assert abs(limit - _scalar_limit(law, 2, "A2")[0]) < EXACT


def test_w4_an_undeclared_covariate_blip_has_a_closed_form_limit() -> None:
    """Law L with phi = 1: the node-2 coefficient is 0.5 + 0.8 E[S2 v] / E[v]."""
    law = laws.law_l()
    result = _fit(law, None, {"r01": [0.0, 1.0], "r00": [0.0, 0.0]}, reference="r00")
    mean_a = laws.conditional_mean(law, 2, lambda p: p["A2"])
    weight_total = laws.moment(law, lambda p: mean_a(p) * (1.0 - mean_a(p)))
    weighted_s2 = laws.moment(law, lambda p: p["S2"] * mean_a(p) * (1.0 - mean_a(p)))
    limit = 0.5 + laws.L_SLOPE * weighted_s2 / weight_total
    assert abs(result.psi("blip[A2:1.0:intercept]") - limit) < EXACT
    truth = laws.regimen_mean(law, [0, 1]) - laws.regimen_mean(law, [0, 0])
    assert abs(result.psi("ate_regimen[r01 vs r00]") - truth) > 0.05


def test_w4_the_declared_covariate_blip_is_recovered() -> None:
    """Law L with phi_2 = (1, S2): the blips and E[Y(0)] equal the truth."""
    law = laws.law_l()
    result = _fit(law, {2: ["S2"]})
    assert abs(result.psi("blip[A2:1.0:intercept]") - 0.5) < EXACT
    assert abs(result.psi("blip[A2:1.0:S2]") - laws.L_SLOPE) < EXACT
    assert abs(result.psi("blip[A1:1.0:intercept]") - 1.28) < EXACT
    assert abs(result.psi("ey_reference") - laws.reference_mean(law)) < EXACT


# ------------------------------------------------------------------ mutation controls


def test_m1_dropping_the_later_blip_adjustment_misses_the_truth_by_its_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1: node t then regresses the unadjusted residual.  Law S3 has an A1 -> A2 -> A3 path."""
    law = laws.law_s3()
    declared = np.array([1.15, 0.95, 0.6])
    clean = _fit(law)
    mutate(
        monkeypatch,
        module,
        module,
        "_g_estimation",
        [("adjusted = adjusted - z_res[(t, j)] @ psi[j - 1]", "pass")],
    )
    broken = _fit(law)
    got = np.array([broken.psi(f"blip[A{t}:1.0:intercept]") for t in (1, 2, 3)])
    limits = [_scalar_limit(law, t, f"A{t}")[0] for t in (1, 2, 3)]
    assert np.allclose(got, limits, atol=EXACT)
    assert np.max(np.abs(got - declared)) > 0.02
    assert abs(got[2] - declared[2]) < EXACT, "the last node has no later blip to drop"
    assert np.allclose(
        [clean.psi(f"blip[A{t}:1.0:intercept]") for t in (1, 2, 3)], declared, atol=EXACT
    )


def test_m2_a_period_state_treatment_nuisance_misses_by_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M2: ``E[A2 | W, S2, A1]`` in place of ``E[A2 | H_2]``.  Law M confounds ``A2`` by ``S1``."""
    law = laws.law_m()
    real = module._treatment_design

    def period_state(data: Any, time: int) -> np.ndarray:
        design = real(data, time)
        if time != 2:
            return design
        # The history design at node 2 is [W, S1, S2, A1].  The state omits S1.
        return design.rows(np.arange(data.n))[:, [0, 2, 3]]

    monkeypatch.setattr(module, "_treatment_design", period_state)
    broken = _fit(law)
    mean_full = laws.conditional_mean(law, 2, lambda p: p["A2"])
    mean_state = laws.treatment_state_mean(law, 2, ["W", "S2", "A1"])
    variance = laws.moment(law, lambda p: (p["A2"] - mean_full(p)) ** 2)
    shortfall = laws.moment(law, lambda p: (mean_full(p) - mean_state(p)) ** 2)
    limit = 0.5 * variance / (variance + shortfall)
    assert shortfall > 1e-3
    assert abs(broken.psi("blip[A2:1.0:intercept]") - limit) < EXACT
    assert abs(limit - 0.5) > 0.01


def test_m3_the_wrong_reference_moves_the_level_blips_and_the_reference_mean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M3: a one-hot against the last level.  Regimen levels are invariant to the reference."""
    law = laws.law_k()
    regimens = {"r12": [1.0, 2.0], "r00": [0.0, 0.0]}
    clean = _fit(law, None, regimens)
    # The coding lives in the feature grammar both history-dependent estimators share; the
    # structural module reads the same function for its regimen inputs.
    mutate(
        monkeypatch,
        features,
        features,
        "_encode",
        [
            (
                "return arm_indicators(codes, n_levels)",
                "return arm_indicators(n_levels - 1 - np.asarray(codes), n_levels)",
            )
        ],
    )
    monkeypatch.setattr(module, "_encode", features._encode)
    broken = _fit(law, None, regimens)
    assert abs(broken.psi("ey_regimen[r12]") - clean.psi("ey_regimen[r12]")) < EXACT
    assert abs(broken.psi("ey_regimen[r00]") - clean.psi("ey_regimen[r00]")) < EXACT
    assert abs(broken.psi("ey_reference") - clean.psi("ey_reference")) > 0.05
    assert abs(broken.psi("blip[A1:1.0:intercept]") - clean.psi("blip[A1:1.0:intercept]")) > 0.05


def test_m4_transposed_jacobian_blocks_fail_the_curve_check_on_a_vector_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M4: the off-diagonal blocks transposed, as the EconML covariance does for a vector node."""
    assert max(_curve_gaps(laws.law_k(), None, W3_CASES["K"]).values()) < 1e-6
    mutate(
        monkeypatch,
        module,
        module,
        "_jacobian",
        [
            (
                "block = (own * w[:, None]).T @ later / n",
                "raw = (z_res[(t, t)] * w[:, None]).T @ z_res[(t, j)] / n\n"
                "            raw = raw.T if j > t else raw\n"
                "            block = raw if bases is None else bases[t - 1].T @ raw @ bases[j - 1]",
            )
        ],
    )
    broken = _curve_gaps(laws.law_k(), None, W3_CASES["K"])
    assert max(broken.values()) > 1e-3


def test_m4_a_scalar_law_cannot_see_the_transpose(monkeypatch: pytest.MonkeyPatch) -> None:
    """With scalar nodes the blocks are 1 x 1, so the transpose changes nothing."""
    mutate(
        monkeypatch,
        module,
        module,
        "_jacobian",
        [
            (
                "block = (own * w[:, None]).T @ later / n",
                "raw = (z_res[(t, t)] * w[:, None]).T @ z_res[(t, j)] / n\n"
                "            raw = raw.T if j > t else raw\n"
                "            block = raw if bases is None else bases[t - 1].T @ raw @ bases[j - 1]",
            )
        ],
    )
    cases = {"r00": [0.0, 0.0], "r11": [1.0, 1.0]}
    assert max(_curve_gaps(laws.law_s2(), None, cases).values()) < 1e-6


def test_m5_dropping_the_feature_mean_term_fails_the_contrast_curve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M5: the ``w (phi - phibar)`` term of the level curve, which is nonzero on law H."""
    mutate(
        monkeypatch,
        module,
        module,
        "_level_curve",
        [("curve = curve + term", "pass")],
    )
    gaps = _curve_gaps(laws.law_h(), TRUTH["H"]["features"], W3_CASES["H"])
    assert gaps["contrast[r11]"] > 1e-3
    assert gaps["level[r11]"] > 1e-3
    assert gaps["psi[0]"] < 1e-6, "the coefficient curves do not read the level curve"


def test_m6_dropping_the_mean_of_z_derivative_fails_the_level_curve_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M6: the ``E_n[Z]`` derivative of the reference mean cancels in a contrast."""
    mutate(
        monkeypatch,
        module,
        module,
        "_reference_curve",
        [("own - psi_curve @ mean_z", "own")],
    )
    gaps = _curve_gaps(laws.law_h(), TRUTH["H"]["features"], W3_CASES["H"])
    assert gaps["mu0"] > 1e-3
    assert gaps["level[r11]"] > 1e-3
    assert gaps["contrast[r11]"] < 1e-6, "the term cancels between the two levels"


def test_m7_the_treatment_mean_in_place_of_the_product_nuisance_fails_on_law_p(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M7: ``phi * E[c(A_j) | H_t]`` in place of ``E[phi * c(A_j) | H_t]``."""
    law = laws.law_p()
    features = TRUTH["P"]["features"]
    clean = _fit(law, features)
    mutate(
        monkeypatch,
        module,
        module,
        "_fit_nuisances",
        [
            ("undetermined * codings[j][:, l],", "codings[j][:, l],"),
            (
                "mean[:, k * node.d + l] = determined * cache[key]",
                "mean[:, k * node.d + l] = determined * undetermined * cache[key]",
            ),
        ],
    )
    broken = _fit(law, features)
    assert abs(clean.psi("blip[A1:1.0:intercept]") - 1.28) < EXACT
    assert abs(broken.psi("blip[A1:1.0:intercept]") - 1.28) > 0.01


# ------------------------------------------------------------------ labels and files


def _simulated(n: int = 600, seed: int = 0, clusters: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    s1 = 0.5 * w + rng.normal(size=n)
    a1 = rng.binomial(1, 1 / (1 + np.exp(-0.4 * s1)))
    s2 = 0.5 * s1 + 0.8 * a1 + rng.normal(size=n)
    a2 = rng.binomial(1, 1 / (1 + np.exp(-0.4 * s2 - 0.3 * a1)))
    y = a1 + 0.5 * a2 + 0.7 * s2 + 0.3 * w + rng.normal(size=n)
    frame = pd.DataFrame({"W": w, "S1": s1, "A1": a1, "S2": s2, "A2": a2, "Y": y})
    if clusters is not None:
        frame["id"] = rng.integers(0, clusters, size=n)
    return frame


SIM = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W"],
    "time_varying": [["S1"], ["S2"]],
}
GLMS = {
    "outcome_learner": GLM(family="gaussian"),
    "treatment_learner": GLM(family="binomial"),
    "random_state": 0,
    "simultaneous": False,
}
REGIMENS = {"always": [1, 1], "never": [0, 0]}


def test_w6_the_structural_label_survives_save_and_load(tmp_path: Any) -> None:
    result = snmm(_simulated(), regimens=REGIMENS, n_folds=5, **GLMS, **SIM)
    frame = result.to_frame()
    assert set(frame["model"]) == {module.SNMM_LABEL}
    assert len(frame["model"]) == len(result)
    assert "structural_model" in result.summary().note_codes
    path = tmp_path / "snmm.joblib"
    result.save(path)
    loaded = cleverly.load(path)
    assert isinstance(loaded, StructuralNestedMeanResult)
    assert loaded.label == module.SNMM_LABEL
    assert set(loaded.to_frame()["model"]) == {module.SNMM_LABEL}
    assert str(loaded.summary()) == str(result.summary())
    assert loaded.psi("ey_regimen[always]") == result.psi("ey_regimen[always]")
    assert loaded.inference_status == result.inference_status
    assert list(loaded.kinds.values()) == list(result.kinds.values())


def test_status_follows_the_fold_count_the_learners_and_the_weights() -> None:
    frame = _simulated()
    cross = snmm(frame, regimens=REGIMENS, n_folds=5, **GLMS, **SIM)
    assert cross.inference_status == "influence_curve"
    insample = snmm(frame, regimens=REGIMENS, n_folds=1, **GLMS, **SIM)
    assert insample.inference_status == "influence_curve"
    from sklearn.linear_model import LinearRegression, LogisticRegression

    with pytest.warns(UserWarning, match="adaptive_baseline_plugin"):
        adaptive = snmm(
            frame,
            regimens=REGIMENS,
            n_folds=1,
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            random_state=0,
            simultaneous=False,
            **SIM,
        )
    assert adaptive.inference_status == "adaptive_baseline_plugin"
    assert not adaptive["ey_regimen[always]"].supplies_inference
    cross_adaptive = snmm(
        frame,
        regimens=REGIMENS,
        n_folds=5,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        random_state=0,
        simultaneous=False,
        **SIM,
    )
    assert cross_adaptive.inference_status == "influence_curve"
    weighted = frame.assign(w=np.random.default_rng(1).uniform(0.5, 1.5, len(frame)))
    # The two shown statuses report the plug-in interval under the experimental label, so
    # neither warns: the label and its reason are the report.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        estimated = snmm(
            weighted,
            regimens=REGIMENS,
            n_folds=5,
            weights="w",
            weights_estimated=True,
            **GLMS,
            **SIM,
        )
        few = snmm(_simulated(clusters=8), regimens=REGIMENS, n_folds=5, id="id", **GLMS, **SIM)
    assert_shows_interval(estimated, "estimated_weight_plugin", None)
    # The 8 clusters are drawn at random sizes, so the Kish count is about 7.86 and the
    # reference about t(5.86), not t(6).
    assert_shows_interval(few, "few_cluster_plugin", 6, df_tolerance=0.2)


@pytest.mark.filterwarnings("ignore:.*look.* like counts of identical units")
def test_weights_and_clusters() -> None:
    """Integer weights equal replicated rows for the point estimate; whole clusters share a fold."""
    frame = _simulated(300)
    counts = np.random.default_rng(2).integers(1, 4, size=len(frame))
    weighted = snmm(
        frame.assign(w=counts.astype(float)),
        regimens=REGIMENS,
        n_folds=1,
        weights="w",
        **GLMS,
        **SIM,
    )
    replicated = snmm(
        frame.loc[frame.index.repeat(counts)], regimens=REGIMENS, n_folds=1, **GLMS, **SIM
    )
    for name in (
        "blip[A1:1:intercept]",
        "blip[A2:1:intercept]",
        "ey_regimen[always]",
        "ey_reference",
    ):
        assert abs(weighted.psi(name) - replicated.psi(name)) < 1e-9, name
    clustered = snmm(
        _simulated(400, clusters=40), regimens=REGIMENS, n_folds=5, id="id", **GLMS, **SIM
    )
    assignment = clustered.folds.assignment
    labels = clustered.data.cluster
    for label in np.unique(labels):
        assert len(set(assignment[labels == label])) == 1
    assert clustered.inference_status == "influence_curve"
    unit = snmm(
        _simulated(400, clusters=None).assign(id=np.arange(400)),
        regimens=REGIMENS,
        n_folds=1,
        id="id",
        **GLMS,
        **SIM,
    )
    plain = snmm(_simulated(400), regimens=REGIMENS, n_folds=1, **GLMS, **SIM)
    assert np.array_equal(unit.psi_curve, plain.psi_curve)
    # One row per cluster has the row's leverage.  The clustered correction replaces the factor
    # J / (J - 1) of the variance and the unclustered one keeps n / (n - 1), so the blips
    # differ by exactly that factor.
    for name in ("blip[A1:1:intercept]", "blip[A2:1:intercept]"):
        ratio = unit[name].variance / plain[name].variance
        assert ratio == pytest.approx(399 / 400, rel=1e-9), name


def _clustered(n_clusters: int = 40, size: int = 10, seed: int = 3) -> pd.DataFrame:
    """Clusters of ``size`` rows that share a random intercept of the outcome.

    The intercept has standard deviation 2 against a unit residual, so the intraclass
    correlation of the outcome is 0.8.  The standard error of a regimen level then grows by a
    factor above 1.5 when the fit sums the curve within a cluster.
    """
    rng = np.random.default_rng(seed)
    n = n_clusters * size
    ident = np.repeat(np.arange(n_clusters), size)
    shared = 2.0 * rng.normal(size=n_clusters)[ident]
    w = rng.normal(size=n)
    s1 = 0.5 * w + rng.normal(size=n)
    a1 = rng.binomial(1, 1 / (1 + np.exp(-0.4 * s1)))
    s2 = 0.5 * s1 + 0.8 * a1 + rng.normal(size=n)
    a2 = rng.binomial(1, 1 / (1 + np.exp(-0.4 * s2 - 0.3 * a1)))
    y = a1 + 0.5 * a2 + 0.7 * s2 + 0.3 * w + shared + rng.normal(size=n)
    return pd.DataFrame({"W": w, "S1": s1, "A1": a1, "S2": s2, "A2": a2, "Y": y, "id": ident})


def _cluster_standard_error(curve: np.ndarray, cluster: np.ndarray) -> float:
    """The cluster-robust standard error of a mean of ``curve``, by explicit loops."""
    labels = np.unique(cluster)
    sums = np.array([curve[cluster == label].sum() for label in labels])
    centered = sums - sums.mean()
    n_clusters = len(labels)
    variance = (centered @ centered) / (n_clusters - 1)
    return float(np.sqrt(n_clusters * variance) / len(curve))


def _clustered_fits() -> tuple[StructuralNestedMeanResult, StructuralNestedMeanResult]:
    # At 60 clusters every estimate rests on more than 40, so the fit keeps its normal band.
    frame = _clustered(n_clusters=60)
    settings = {
        **GLMS,
        "n_folds": 1,
        "n_multiplier": 400,
        "multiplier_kind": "rademacher",
        "simultaneous": True,
    }
    return (
        snmm(frame, regimens=REGIMENS, id="id", **settings, **SIM),
        snmm(frame, regimens=REGIMENS, **settings, **SIM),
    )


def test_w8_the_variance_sums_the_curve_within_a_cluster() -> None:
    """W8: every standard error is the cluster-summed variance of its own curve.

    The first-order curve is the same with and without ``id=``.  The variance differs, and only
    a design with a shared cluster effect separates the two.  The reported curve carries the
    leverage of its cluster, so it differs too.
    """
    clustered, plain = _clustered_fits()
    labels = clustered.data.cluster
    assert np.array_equal(clustered.psi_curve, plain.psi_curve)
    for name, curve in clustered.repeats[0].pure_curves.items():
        assert np.array_equal(curve, plain.repeats[0].pure_curves[name]), name
    assert clustered.inference_status == "influence_curve"
    for name in clustered:
        curve = clustered[name].influence_curve
        assert clustered[name].std_error == pytest.approx(
            _cluster_standard_error(curve, labels), rel=1e-9
        ), name
    # The levels carry the shared effect, so the unclustered variance is far too small.
    for name in ("ey_reference", "ey_regimen[always]", "ey_regimen[never]"):
        assert clustered[name].std_error > 1.5 * plain[name].std_error, name


def test_w8_the_bands_and_the_joint_covariance_read_the_clusters() -> None:
    clustered, plain = _clustered_fits()
    names = [name for name, kind in clustered.kinds.items() if kind in ("level", "contrast")]
    chosen = {name: clustered[name] for name in names}
    settings = {"alpha": 0.05, "n_replicates": 400, "kind": "rademacher", "random_state": 0}
    with_clusters = simultaneous_bands(chosen, cluster=clustered.data.cluster, **settings)
    # simultaneous_bands() refuses clustered estimates without their codes (X149-F1), so the
    # row-multiplier value comes from the draw function itself.
    curves = np.column_stack([clustered[name].influence_curve for name in names])
    without = multiplier_critical_value(
        curves,
        np.array([clustered[name].std_error for name in names]),
        n=curves.shape[0],
        cluster=None,
        **settings,
    )
    assert clustered.simultaneous is not None
    assert clustered.simultaneous.critical_value == pytest.approx(
        with_clusters.critical_value, rel=1e-12
    )
    # The two critical values differ by a stated margin, so the comparison can fail.
    assert abs(with_clusters.critical_value - without) > 0.01
    assert np.allclose(
        clustered.covariance(names), influence_covariance(curves, clustered.data.cluster)
    )
    assert np.linalg.norm(clustered.covariance(names) - plain.covariance(names)) > 0.05


def test_w8_dropping_the_cluster_from_the_variance_fails_the_witness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control: ``cluster=None`` in the estimates or in the bands is seen by the W8 witnesses."""
    mutate(
        monkeypatch,
        module,
        StructuralNestedMean,
        "_estimates",
        [("cluster=data.cluster,", "cluster=None,")],
    )
    mutate(
        monkeypatch,
        module,
        StructuralNestedMean,
        "_bands",
        [("cluster=data.cluster,", "cluster=None,")],
    )
    with pytest.raises(AssertionError):
        test_w8_the_variance_sums_the_curve_within_a_cluster()
    with pytest.raises(AssertionError):
        test_w8_the_bands_and_the_joint_covariance_read_the_clusters()


def test_w8_a_band_without_the_codes_is_refused_inside_the_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control: ``cluster=None`` in the bands alone is refused by the band (X149-F1)."""
    mutate(
        monkeypatch,
        module,
        StructuralNestedMean,
        "_bands",
        [("cluster=data.cluster,", "cluster=None,")],
    )
    with pytest.raises(CapabilityError, match="no cluster codes"):
        test_w8_the_bands_and_the_joint_covariance_read_the_clusters()


# ------------------------------------------------------------------------- refusals


def _refused(
    reason: RefusalReason,
    call: Callable[[], Any],
    *,
    roadmap: str | None = None,
) -> CapabilityError:
    with pytest.raises(CapabilityError) as raised:
        call()
    assert raised.value.refusal.reason is reason
    if roadmap is not None:
        assert raised.value.refusal.roadmap == roadmap
    return raised.value


def _data_refused(call: Callable[[], Any]) -> DataError:
    """The declaration refusals the data decide: a :class:`DataError` with the invalid reason."""
    with pytest.raises(DataError) as raised:
        call()
    assert raised.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    return raised.value


def _censored() -> pd.DataFrame:
    frame = _simulated()
    frame["C1"] = 1
    frame["C2"] = 1
    return frame


def test_w7_refusals_carry_their_reason_codes() -> None:
    frame = _simulated()
    redirect = RefusalReason.API_REDIRECTION
    invalid = RefusalReason.INVALID_DECLARATION
    fit = lambda **kw: StructuralNestedMean(REGIMENS, **GLMS, **kw.pop("settings", {})).fit(  # noqa: E731
        kw.pop("data", frame), **{**SIM, **kw}
    )
    _refused(redirect, lambda: fit(data=_censored(), censoring=["C1", "C2"]))
    _refused(
        redirect,
        lambda: StructuralNestedMean(
            DynamicRegimen("rule", (lambda h: h["W"] > 0, 1), rule_kind="known"), **GLMS
        ).fit(frame, **SIM),
    )
    from cleverly.interventions import Incremental

    _refused(
        redirect,
        lambda: StructuralNestedMean({"tilt": Incremental(2.0)}, **GLMS).fit(frame, **SIM),
    )
    _refused(redirect, lambda: StructuralNestedMean(REGIMENS, msm=object(), **GLMS))
    for name in ("pseudo_learner", "censoring_learner", "horizons"):
        _refused(invalid, lambda name=name: StructuralNestedMean(REGIMENS, **{name: 1}))
    _refused(invalid, lambda: fit(settings={"blip_features": {1: ["Nope"]}}))
    _refused(invalid, lambda: fit(settings={"blip_features": {1: ["A1"]}}))
    _refused(invalid, lambda: fit(settings={"blip_features": {1: ["S2"]}}))
    _refused(invalid, lambda: fit(settings={"blip_features": {3: ["W"]}}))
    with pytest.raises(DataError, match="levels"):
        StructuralNestedMean({"far": [5, 5]}, **GLMS).fit(frame, **SIM)


def test_w7_a_regimen_dose_outside_the_observed_range_is_refused() -> None:
    law = laws.law_c()
    _refused(
        RefusalReason.INVALID_DECLARATION,
        lambda: _fit(law, None, {"out": [3.0, 0.0], "zero": [0.0, 0.0]}),
    )


def test_w7_a_dose_range_without_the_reference_is_refused() -> None:
    frame = _simulated().assign(D1=lambda f: f["W"].abs() + 1.0)
    _refused(
        RefusalReason.INVALID_DECLARATION,
        lambda: StructuralNestedMean(None, **GLMS).fit(
            frame,
            outcome="Y",
            treatment=["D1", "A2"],
            baseline=["W"],
            time_varying=[["S1"], ["S2"]],
            continuous_treatment=["D1"],
        ),
    )


def test_w7_a_time_varying_blip_feature_allows_blips_only() -> None:
    frame = _simulated()
    features = {2: ["S2"]}
    clean = StructuralNestedMean(None, blip_features=features, **GLMS).fit(frame, **SIM)
    assert "blip[A2:1:S2]" in clean and "ey_reference" in clean
    for call in (
        lambda: StructuralNestedMean(REGIMENS, blip_features=features, **GLMS).fit(frame, **SIM),
        lambda: clean.check_model(),
    ):
        error = _refused(RefusalReason.API_REDIRECTION, call)
        assert error.refusal.roadmap is None
        assert "LTMLE or SDR" in str(error)


def test_w7_a_singular_block_is_refused() -> None:
    frame = _simulated().assign(A2=1)
    _refused(
        RefusalReason.INVALID_DECLARATION,
        lambda: StructuralNestedMean(REGIMENS, **GLMS).fit(frame, **SIM),
    )


def test_w7_survival_and_repeated_outcomes_are_redirected() -> None:
    frame = _simulated().assign(E1=0, E2=0)
    _refused(
        RefusalReason.API_REDIRECTION,
        lambda: StructuralNestedMean(REGIMENS, **GLMS).fit(
            frame,
            outcome=["E1", "E2"],
            treatment=["A1", "A2"],
            baseline=["W"],
            time_varying=[["S1"], ["S2"]],
        ),
    )


def test_w7_every_redirected_design_carries_its_reason_code() -> None:
    """Each design the estimator redirects raises ``API_REDIRECTION`` before any learner."""
    redirect = RefusalReason.API_REDIRECTION
    frame = _simulated().assign(Y2=lambda f: f["Y"], E1=0, E2=0, D1=0, D2=0)
    fit = lambda **kw: StructuralNestedMean(REGIMENS, **GLMS).fit(  # noqa: E731
        kw.pop("data", frame), **{**SIM, **kw}
    )
    _refused(redirect, lambda: fit(outcome=Repeated(["Y", "Y2"])))
    density = Stochastic(lambda h: np.full((len(h), 2), 0.5), "q", density_kind="known")
    for plan in (
        DynamicRegimen("stochastic", (density, 1)),
        DynamicRegimen("shift", (Shift(0.0, cap=None), 1)),
    ):
        _refused(
            redirect,
            lambda plan=plan: StructuralNestedMean({plan.label: plan}, **GLMS).fit(frame, **SIM),
        )
    _refused(redirect, lambda: fit(outcome={"event": ["E1", "E2"], "competing": ["D1", "D2"]}))
    data = LongitudinalData.from_frame(frame, **SIM)
    declared = data.with_known_mechanisms(treatment_probabilities=np.full((len(frame), 2), 0.5))
    _refused(redirect, lambda: StructuralNestedMean(REGIMENS, **GLMS).fit(declared))
    # Only a survival design holds one decision over the nodes, and the survival refusal comes
    # first, so the held refusal is checked on the design check itself.
    _refused(
        redirect,
        lambda: StructuralNestedMean._refuse_design(dataclasses.replace(data, treatment_held=True)),
    )


def test_w7_a_markov_order_is_redirected_before_any_learner() -> None:
    """The window would restrict E[Y | H_t] and E[Z_j | H_t], which the restriction does not name.

    Before the refusal the nuisance designs read ``history_design``, so the fit ran on the
    window and recorded no restriction for these means.
    """
    data = LongitudinalData.from_frame(_simulated(), **SIM).with_markov_order(0)
    error = _refused(
        RefusalReason.API_REDIRECTION,
        lambda: StructuralNestedMean(REGIMENS, **GLMS).fit(data),
    )
    assert error.refusal == module._MARKOV_REFUSAL
    assert "Omit markov_order=" in str(error)


def test_w7_a_mixed_node_is_refused_before_any_learner() -> None:
    """A flag with a dose at one node has no blip coding, so the fit refuses it by name."""
    frame = _simulated().assign(F=lambda f: (f["A1"] > 0).astype(float), D=lambda f: f["S1"].abs())
    with pytest.raises(CapabilityError, match=r"node 'F\+D' at time 1 is a vector") as caught:
        StructuralNestedMean(None, **GLMS).fit(
            frame,
            outcome="Y",
            treatment=[["F", "D"], "A2"],
            continuous_treatment=["D"],
            baseline=["W"],
            time_varying=[["S1"], ["S2"]],
        )
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    assert "LTMLE or SDR" in str(caught.value)


def test_w7_a_reference_with_no_regimen_is_refused() -> None:
    _refused(
        RefusalReason.INVALID_DECLARATION,
        lambda: StructuralNestedMean(None, reference="never", **GLMS).fit(_simulated(), **SIM),
    )


def test_w7_check_model_refusals_carry_their_reason_codes() -> None:
    """A continuous node, a fit with no interval and a comparison with no interval refuse."""
    dose = _fit(laws.law_c(), None, {"inner": [0.5, 0.25], "zero": [0.0, 0.0]})
    _refused(RefusalReason.INVALID_DECLARATION, dose.check_model)
    from sklearn.linear_model import LinearRegression, LogisticRegression

    with pytest.warns(UserWarning, match="adaptive_baseline_plugin"):
        adaptive = snmm(
            _simulated(),
            regimens=REGIMENS,
            n_folds=1,
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            random_state=0,
            simultaneous=False,
            **SIM,
        )
    _refused(RefusalReason.INFERENCE_GAP, adaptive.check_model)
    result = snmm(_simulated(), regimens=REGIMENS, n_folds=1, **GLMS, **SIM)

    class NoInterval(LTMLE):
        """A nonparametric fit whose estimates carry a non-inferential status."""

        def fit(self, *args: Any, **kwargs: Any) -> Any:
            fit = super().fit(*args, **kwargs)
            return dataclasses.replace(
                fit,
                estimates={
                    name: dataclasses.replace(estimate, inference="constant_node_plugin")
                    for name, estimate in fit.estimates.items()
                },
            )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "LTMLE", NoInterval)
        _refused(RefusalReason.INFERENCE_GAP, result.check_model)


def _extreme_law() -> laws.Law:
    """Node 1 has a cell, ``W = 1`` with mass 0.4, whose treatment probability is 0.995."""
    variables = (
        laws.Var("W", "baseline", 0, lambda p: laws.bern(0.4)),
        laws.Var("S1", "covariate", 1, lambda p: laws.bern(0.5)),
        laws.Var("A1", "treatment", 1, lambda p: laws.bern(0.995 if p["W"] else 0.5)),
        laws.Var("S2", "covariate", 2, lambda p: laws.bern(0.3 + 0.2 * p["A1"])),
        laws.Var("A2", "treatment", 2, lambda p: laws.bern(0.5)),
    )
    return laws.Law("E", variables, lambda p: p["A1"] + 0.5 * p["A2"] + 0.3 * p["S2"])


def test_the_extreme_share_is_the_mass_of_the_cells_near_zero_or_one() -> None:
    """The share is 0.4 at the default margin, 0 at a margin below the cell, and nan for a dose."""
    law = _extreme_law()
    flagged = _fit(law).structural_diagnostics.extreme_share
    assert flagged[0] == pytest.approx(0.4, abs=1e-9)
    assert flagged[1] == pytest.approx(0.0, abs=1e-9)
    narrow = _fit(law, positivity_margin=0.001).structural_diagnostics.extreme_share
    assert narrow[0] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(_fit(laws.law_c()).structural_diagnostics.extreme_share[0])


def test_a_regression_learner_fits_a_dose_node_with_a_binary_outcome() -> None:
    """A classifier cannot fit a dose, so ``regression_learner`` takes the targets off {0, 1}."""
    rng = np.random.default_rng(0)
    n = 800
    w = rng.normal(size=n)
    d1 = rng.normal(size=n) + 0.3 * w
    s2 = 0.5 * d1 + rng.normal(size=n)
    a2 = rng.binomial(1, 1 / (1 + np.exp(-0.4 * s2)))
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.3 * d1 + 0.5 * a2 + 0.3 * w))))
    frame = pd.DataFrame({"W": w, "D1": d1, "S2": s2, "A2": a2, "Y": y})
    design = {
        "outcome": "Y",
        "treatment": ["D1", "A2"],
        "baseline": ["W"],
        "time_varying": [[], ["S2"]],
        "continuous_treatment": ["D1"],
    }
    classifiers = {
        "outcome_learner": GLM(family="binomial"),
        "treatment_learner": GLM(family="binomial"),
        "n_folds": 5,
        "random_state": 0,
        "simultaneous": False,
    }
    # A binomial GLM cannot regress a dose, and the refusal names the remedy (X165-F3).
    with pytest.raises(CapabilityError, match="regression_learner="):
        StructuralNestedMean(None, **classifiers).fit(frame, **design)
    fitted = StructuralNestedMean(
        None, regression_learner=GLM(family="gaussian"), **classifiers
    ).fit(frame, **design)
    assert fitted.inference_status == "influence_curve"
    assert np.isfinite(fitted.psi("ey_reference"))
    assert {"blip[D1:dose:intercept]", "blip[A2:1:intercept]"} <= set(fitted)


# ------------------------------------------------------------------------ model check


def test_check_model_scope_and_rank_rule() -> None:
    frame = _simulated(500)
    result = snmm(frame, regimens=REGIMENS, n_folds=1, **GLMS, **SIM)
    check = result.check_model()
    assert check.tested and check.df == 1
    assert np.isfinite(check.statistic) and 0.0 <= check.pvalue <= 1.0
    assert check.names == ("ate_regimen[never vs always]",)
    assert "Structural model check" in check.summary()
    single = snmm(frame, regimens={"only": [1, 1]}, n_folds=1, **GLMS, **SIM)
    _refused(RefusalReason.INVALID_DECLARATION, single.check_model)
    cross = snmm(frame, regimens=REGIMENS, n_folds=5, **GLMS, **SIM)
    _refused(RefusalReason.INVALID_DECLARATION, cross.check_model)
    assert cross.check_model(q_bounds=(-30.0, 30.0)).tested
    strict = result.check_model(rank_floor=10.0)
    assert not strict.tested and "difference covariance" in strict.summary()


def test_check_model_uses_the_folds_of_the_structural_fit() -> None:
    """The nonparametric fit draws no split of its own: the shared folds are the fit's."""
    # Without a seed each fit would draw a different split, so only sharing makes them equal.
    result = snmm(
        _simulated(500), regimens=REGIMENS, n_folds=5, **{**GLMS, "random_state": None}, **SIM
    )
    check = result.check_model(q_bounds=(-30.0, 30.0))
    assert np.array_equal(check.ltmle.folds.assignment, result.folds.assignment)
    assert isinstance(check.ltmle, cleverly.longitudinal.LongitudinalResult)
    assert check.ltmle.config.n_folds == 5
    assert isinstance(LTMLE, type)


def test_w4_the_structural_contrasts_on_law_h_match_and_on_law_l_miss() -> None:
    """With the declared features the contrast of law H is the truth.

    On law L with ``phi = 1`` it differs by a closed-form population amount.
    """
    law = laws.law_h()
    regimens = {"r00": [0.0, 0.0], "r11": [1.0, 1.0], "r10": [1.0, 0.0]}
    declared = _fit(law, TRUTH["H"]["features"], regimens)
    truth = laws.regimen_mean(law, [1, 1]) - laws.regimen_mean(law, [0, 0])
    assert abs(declared.psi("ate_regimen[r11 vs r00]") - truth) < EXACT
    law = laws.law_l()
    wrong = _fit(law, None, {"r00": [0.0, 0.0], "r01": [0.0, 1.0]}, reference="r00")
    gap = wrong.psi("ate_regimen[r01 vs r00]") - (
        laws.regimen_mean(law, [0, 1]) - laws.regimen_mean(law, [0, 0])
    )
    assert abs(gap) > 0.05


def _law_l_limits() -> tuple[float, float]:
    """The population limits of ``psi_2`` and ``psi_1`` on law L with ``phi = 1``.

    Node 2 gives ``0.5 + slope * E[S2 v] / E[v]``.  Node 1 solves its equation with that
    limit in place of the later blip: ``psi_1 = (E[Z Y~] - psi_2 E[Z Z_2]) / E[Z^2]`` for the
    residual treatment ``Z`` of node 1.
    """
    law = laws.law_l()
    mean_a2 = laws.conditional_mean(law, 2, lambda p: p["A2"])
    weight = laws.moment(law, lambda p: mean_a2(p) * (1.0 - mean_a2(p)))
    weighted_s2 = laws.moment(law, lambda p: p["S2"] * mean_a2(p) * (1.0 - mean_a2(p)))
    psi_2 = 0.5 + laws.L_SLOPE * weighted_s2 / weight
    first_a1 = laws.conditional_mean(law, 1, lambda p: p["A1"])
    first_a2 = laws.conditional_mean(law, 1, lambda p: p["A2"])
    first_y = laws.conditional_mean(law, 1, lambda p: law.outcome(p))
    variance = laws.moment(law, lambda p: (p["A1"] - first_a1(p)) ** 2)
    cross_y = laws.moment(law, lambda p: (p["A1"] - first_a1(p)) * (law.outcome(p) - first_y(p)))
    cross_a = laws.moment(law, lambda p: (p["A1"] - first_a1(p)) * (p["A2"] - first_a2(p)))
    return psi_2, (cross_y - psi_2 * cross_a) / variance


def test_check_model_statistic_on_exact_law_l() -> None:
    """The check reports the closed-form structural gap against the g-formula truth.

    Law L with ``phi = 1`` has a blip that varies with an undeclared covariate.  The
    saturated nonparametric contrasts equal the g-formula truth, and the structural
    contrasts equal the closed-form limits, so the difference is nonzero and known.
    """
    law = laws.law_l()
    regimens = {"r00": [0.0, 0.0], "r01": [0.0, 1.0], "r10": [1.0, 0.0], "r11": [1.0, 1.0]}
    check = _fit(law, None, regimens, reference="r00").check_model()
    assert check.names == (
        "ate_regimen[r01 vs r00]",
        "ate_regimen[r10 vs r00]",
        "ate_regimen[r11 vs r00]",
    )
    truth = np.array(
        [
            laws.regimen_mean(law, a) - laws.regimen_mean(law, [0, 0])
            for a in ([0, 1], [1, 0], [1, 1])
        ]
    )
    psi_2, psi_1 = _law_l_limits()
    limits = np.array([psi_2, psi_1, psi_1 + psi_2])
    assert np.allclose(check.nonparametric, truth, atol=EXACT)
    assert np.allclose(check.structural, limits, atol=EXACT)
    assert np.allclose(check.difference, limits - truth, atol=EXACT)
    assert np.min(np.abs(check.difference)) > 0.01, "every contrast carries a nonzero gap"
    assert check.df == 3 and check.tested
    gap = check.difference
    assert check.statistic == pytest.approx(gap @ np.linalg.solve(check.covariance, gap))
    assert check.pvalue == pytest.approx(
        module._wald_pvalue(check.statistic, 3, check.reference_df), rel=1e-12
    )


FOUR_REGIMENS = {
    "always": [1, 1],
    "never": [0, 0],
    "first": [1, 0],
    "second": [0, 1],
}


def _check_pieces(check: Any, result: StructuralNestedMeanResult, cluster: Any) -> dict[str, Any]:
    """The difference curve, covariance and statistic of a check, rebuilt from the curves.

    The structural side is the first-order curve, without the leverage correction.
    """
    pure = result.repeats[0].pure_curves
    difference = np.column_stack(
        [pure[name] - check.ltmle[name].influence_curve for name in check.names]
    )
    structural_only = np.column_stack([pure[name] for name in check.names])
    gap = check.structural - check.nonparametric
    covariance = influence_covariance(difference, cluster)
    # One split: the Satterthwaite value reads the empirical variance of the squared unit sums.
    units = difference if cluster is None else cluster_sums(difference, cluster)
    squares = (units - units.mean(axis=0)) ** 2
    m, n = units.shape[0], difference.shape[0]
    spread = (m / ((m - 1) * n**2)) ** 2 * np.sum((squares - squares.mean(axis=0)) ** 2, axis=0)
    return {
        "covariance": covariance,
        "structural_only": influence_covariance(structural_only, cluster),
        "statistic": float(gap @ np.linalg.solve(covariance, gap)),
        "reference_df": float(np.min(2.0 * np.diag(covariance) ** 2 / spread)),
    }


@pytest.mark.parametrize("clustered", [False, True], ids=["iid", "clustered"])
def test_check_model_covariance_degrees_of_freedom_and_clusters(clustered: bool) -> None:
    """The check covariance is that of the difference of the two curves, at the cluster level.

    The structural-only covariance, a one-degree-of-freedom tail and an unclustered
    covariance each differ from the shipped values by a stated margin.
    """
    frame = _clustered() if clustered else _simulated(500)
    result = snmm(
        frame,
        regimens=FOUR_REGIMENS,
        reference="never",
        n_folds=1,
        id="id" if clustered else None,
        **GLMS,
        **SIM,
    )
    check = result.check_model()
    cluster = result.data.cluster
    assert (cluster is not None) is clustered
    assert check.df == 3 and check.tested
    pieces = _check_pieces(check, result, cluster)
    assert np.allclose(check.covariance, pieces["covariance"], rtol=1e-10)
    assert check.statistic == pytest.approx(pieces["statistic"], rel=1e-8)
    assert check.reference_df == pytest.approx(pieces["reference_df"], rel=1e-8)
    nu = check.reference_df
    hotelling = stats.f.sf(check.statistic * (nu - 2.0) / (nu * 3.0), 3, nu - 2.0)
    assert check.pvalue == pytest.approx(hotelling, rel=1e-10)
    # The statistic is large enough that a wrong degrees of freedom moves the tail.
    assert abs(stats.chi2.sf(check.statistic, df=1) - check.pvalue) > 0.01
    norm = np.linalg.norm
    assert norm(check.covariance - pieces["structural_only"]) > 0.1 * norm(check.covariance)
    if clustered:
        unclustered = _check_pieces(check, result, None)
        assert norm(check.covariance - unclustered["covariance"]) > 0.1 * norm(check.covariance)


def test_the_one_call_form_equals_the_class() -> None:
    frame = _simulated(200)
    kwargs = {**GLMS, "n_folds": 5}
    by_class = StructuralNestedMean(REGIMENS, **kwargs).fit(frame, **SIM)
    by_call = snmm(frame, regimens=REGIMENS, **kwargs, **SIM)
    assert list(by_class) == list(by_call)
    assert by_class.psi("ey_regimen[always]") == by_call.psi("ey_regimen[always]")


def test_the_summary_prints_the_condition_and_the_bands() -> None:
    result = snmm(
        _simulated(300), regimens=REGIMENS, n_folds=5, **{**GLMS, "simultaneous": True}, **SIM
    )
    summary = result.summary()
    assert summary.table("Simultaneous 95% bands").rows
    assert "linear structural nested mean model" in summary.note("structural_model").text
    assert warnings is not None


def test_simulated_confounding_refuses_with_the_row_the_facade_declares() -> None:
    """The free function and the capability row give one refusal, not a package defect."""
    from cleverly.sensitivity import ConfounderStrengthGrid, simulated_confounding

    result = snmm(_simulated(300), regimens=REGIMENS, n_folds=1, **GLMS, **SIM)
    (row,) = (
        row for row in result.sensitivity.capabilities if row.operation == "simulated_confounding"
    )
    assert not row.available and row.refusal is not None
    grid = ConfounderStrengthGrid(treatment=(0.0,), outcome=(0.0,))
    with pytest.raises(CapabilityError) as refusal:
        simulated_confounding(result, grid=grid)
    assert str(refusal.value) == row.refusal.message()
    assert "package defect" not in str(refusal.value)


# --------------------------------------------------------------------- identification on a feature


def _once_on(levels: int, *, keep_reference: bool = False, n: int = 2_000) -> pd.DataFrame:
    """Two nodes; once node 1 is treated, node 2's treatment is determined on A1's rows.

    ``levels=2``: A2 = 1 when A1 = 1.  ``levels=3``: A2 = 2 when A1 = 1, or, with
    ``keep_reference``, A2 in {1, 2} when A1 = 1, so only the reference level 0 is absent there
    (the direction psi_{1,A1} + psi_{2,A1} is not identified, and every column of the block still
    varies).
    """
    rng = np.random.default_rng(7)
    w = rng.normal(size=n)
    a1 = rng.binomial(1, 1 / (1 + np.exp(-w)))
    l2 = w + a1 + rng.normal(size=n)
    free = rng.integers(0, levels, n)
    if levels == 2:
        a2 = np.where(a1 == 1, 1, free)
    elif keep_reference:
        a2 = np.where(a1 == 1, 1 + rng.integers(0, 2, n), free)
    else:
        a2 = np.where(a1 == 1, 2, free)
    y = w + l2 + a1 + 0.5 * (a2 > 0) + rng.normal(size=n)
    return pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": y})


_ONCE_ON = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W"],
    "time_varying": [[], ["L2"]],
}


class _Unfit(RegressorMixin, BaseEstimator):
    """A regressor that fails if any fit or prediction reaches it."""

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a learner was fitted before the refusal")

    def predict(self, *args: Any) -> Any:
        raise AssertionError("a learner was used before the refusal")


class _UnfitClassifier(ClassifierMixin, BaseEstimator):
    """A classifier that fails if any fit or prediction reaches it."""

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a learner was fitted before the refusal")

    def predict(self, *args: Any) -> Any:
        raise AssertionError("a learner was used before the refusal")

    def predict_proba(self, *args: Any) -> Any:
        raise AssertionError("a learner was used before the refusal")


@pytest.mark.parametrize(("levels", "keep_reference"), [(2, False), (3, False), (3, True)])
@pytest.mark.parametrize("n_folds", [1, 5])
def test_f1_a_feature_whose_rows_miss_a_level_is_refused_before_any_learner(
    levels: int, keep_reference: bool, n_folds: int
) -> None:
    """The count refuses where the standardized eigenvalue passes, with no learner fitted.

    The learners raise if called, so the refusal comes before the first nuisance fit (a ``GLM``
    used to fail on separation instead, and an adaptive learner to fit and read ``supported``).
    """

    frame = _once_on(levels, keep_reference=keep_reference)
    error = _data_refused(
        lambda: StructuralNestedMean(
            blip_features={2: ["A1"]},
            outcome_learner=_Unfit(),
            treatment_learner=_UnfitClassifier(),
            n_folds=n_folds,
        ).fit(frame, family="gaussian", **_ONCE_ON),
    )
    assert "no row with A1 != 0 takes the level(s) 0" in str(error)


def test_f1_a_zero_weight_row_does_not_count_toward_a_level() -> None:
    """Witness of the weight mask: only zero-weight rows of A1 = 1 take A2 = 0, so it refuses.

    The same rows unweighted carry every level, and the fit runs.
    """
    from sklearn.linear_model import LinearRegression, LogisticRegression

    rng = np.random.default_rng(11)
    n = 2_000
    w = rng.normal(size=n)
    a1 = rng.binomial(1, 0.5, n)
    a2 = rng.binomial(1, 0.5, n)
    y = w + a1 + a2 + rng.normal(size=n)
    frame = pd.DataFrame({"W": w, "A1": a1, "L2": w + rng.normal(size=n), "A2": a2, "Y": y}).assign(
        wt=np.where((a1 == 1) & (a2 == 0), 0.0, 1.0)
    )
    estimator = StructuralNestedMean(
        blip_features={2: ["A1"]},
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=5,
        random_state=0,
    )
    error = _data_refused(
        lambda: estimator.fit(frame, family="gaussian", weights="wt", **_ONCE_ON),
    )
    assert "no row with A1 != 0 takes the level(s) 0" in str(error)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator.fit(frame, family="gaussian", **_ONCE_ON)


def _complement(levels: int = 2, *, additive: bool = False, n: int = 2_000) -> pd.DataFrame:
    """Node 2's treatment never takes the reference level on the rows with A1 = 0.

    ``levels=2``: A2 = 1 there.  ``levels=3``: A2 in {1, 2} there.  Where A1 = 1 it is free.
    With ``additive`` (two levels), node 2 also reads a baseline indicator B, and only the
    joint cell A1 = 1, B = 1 has its treatment determined; the additive features {1, A1, B}
    are still identified by the other three cells.
    """
    rng = np.random.default_rng(13)
    w = rng.normal(size=n)
    b = rng.binomial(1, 0.5, n)
    a1 = rng.binomial(1, 1 / (1 + np.exp(-w)))
    l2 = w + a1 + rng.normal(size=n)
    free = rng.integers(0, levels, n)
    if additive:
        a2 = np.where((a1 == 1) & (b == 1), 1, free)
    else:
        a2 = np.where(a1 == 0, 1 + rng.integers(0, levels - 1, n), free)
    y = w + l2 + a1 + (0.5 + 0.7 * a1) * (a2 > 0) + rng.normal(size=n)
    return pd.DataFrame({"W": w, "B": b.astype(float), "A1": a1, "L2": l2, "A2": a2, "Y": y})


def _cells(allowed: dict[tuple[int, int], tuple[int, ...]], n: int = 4_000) -> pd.DataFrame:
    """Three levels at node 2, drawn uniformly from the set each cell (A1, B) allows."""
    rng = np.random.default_rng(17)
    w = rng.normal(size=n)
    b = rng.binomial(1, 0.5, n)
    a1 = rng.binomial(1, 0.5, n)
    l2 = w + a1 + rng.normal(size=n)
    a2 = np.array(
        [rng.choice(allowed[(int(x), int(z))]) for x, z in zip(a1, b, strict=True)], dtype=int
    )
    y = w + l2 + a1 + 0.5 * (a2 == 1) + 0.8 * (a2 == 2) + rng.normal(size=n)
    return pd.DataFrame({"W": w, "B": b.astype(float), "A1": a1, "L2": l2, "A2": a2, "Y": y})


_WITH_B = {**_ONCE_ON, "baseline": ["W", "B"]}


@pytest.mark.parametrize("learner", ["glm", "logistic"])
def test_f1_a_determined_complement_cell_is_refused_though_every_feature_count_passes(
    learner: str,
) -> None:
    """With features {1, A1}, the intercept is identified only by the A1 = 0 rows.

    The A1 = 0 rows all take A2 = 1, yet A1's rows and the intercept's rows (every row) carry
    both levels, so the per-feature count passes.  The cell rule refuses (a
    ``LogisticRegression`` fit used to return the intercept at 4 to 7, truth 0.5, with no
    warning, and a ``GLM`` fit crashed on separation).
    """
    from sklearn.linear_model import LogisticRegression

    treatment = GLM(family="binomial") if learner == "glm" else LogisticRegression()
    error = _data_refused(
        lambda: StructuralNestedMean(
            blip_features={2: ["A1"]},
            outcome_learner=GLM(),
            treatment_learner=treatment,
            n_folds=5,
            random_state=0,
        ).fit(_complement(), family="gaussian", **_ONCE_ON),
    )
    assert "no row with A1 = 0 takes level 0" in str(error)


@pytest.mark.parametrize("levels", [2, 3])
def test_f1_the_cell_rule_refuses_before_any_learner(levels: int) -> None:
    """The learners raise if called; with three levels the A1 = 0 rows take only 1 and 2."""
    error = _data_refused(
        lambda: StructuralNestedMean(
            blip_features={2: ["A1"]},
            outcome_learner=_Unfit(),
            treatment_learner=_UnfitClassifier(),
            n_folds=5,
        ).fit(_complement(levels), family="gaussian", **_ONCE_ON),
    )
    assert "no row with A1 = 0 takes level 0" in str(error)


def test_f1_a_continuous_feature_does_not_hide_a_deficient_discrete_block() -> None:
    """Witness of scope: W joins no cell, and the block {1, A1} alone is not identified."""
    error = _data_refused(
        lambda: StructuralNestedMean(
            blip_features={2: ["A1", "W"]},
            outcome_learner=_Unfit(),
            treatment_learner=_UnfitClassifier(),
            n_folds=5,
        ).fit(_complement(), family="gaussian", **_ONCE_ON),
    )
    assert "no row with A1 = 0 takes level 0" in str(error)


def test_f1_a_determined_reference_category_of_a_one_hot_baseline_is_refused() -> None:
    """A baseline with three categories coded C1, C2: the rows with C = 0 are all treated."""
    rng = np.random.default_rng(19)
    n = 3_000
    w = rng.normal(size=n)
    c = rng.integers(0, 3, n)
    a1 = rng.binomial(1, 0.5, n)
    a2 = np.where(c == 0, 1, rng.binomial(1, 0.5, n))
    frame = pd.DataFrame(
        {
            "W": w,
            "C1": (c == 1).astype(float),
            "C2": (c == 2).astype(float),
            "A1": a1,
            "L2": w + rng.normal(size=n),
            "A2": a2,
            "Y": w + a1 + a2 + rng.normal(size=n),
        }
    )
    error = _data_refused(
        lambda: StructuralNestedMean(
            blip_features={2: ["C1", "C2"]},
            outcome_learner=_Unfit(),
            treatment_learner=_UnfitClassifier(),
            n_folds=5,
        ).fit(frame, family="gaussian", **{**_ONCE_ON, "baseline": ["W", "C1", "C2"]}),
    )
    assert "no row with C1 = 0, C2 = 0 takes level 0" in str(error)


def test_f1_three_level_sets_that_each_identify_alone_can_fail_together() -> None:
    """Every level varies on cells that span {1, A1, B}, yet the joint Jacobian is singular.

    Cells (A1, B) take {0, 1}, {0, 2}, {1, 2} and every level.  The contrast u_1 = (0, -t, t),
    u_2 = (t, -t, 0) is equal across the levels of every cell, so the coefficients are not
    identified though each level on its own passes.
    """
    allowed = {(0, 0): (0, 1), (1, 0): (0, 2), (0, 1): (1, 2), (1, 1): (0, 1, 2)}
    error = _data_refused(
        lambda: StructuralNestedMean(
            blip_features={2: ["A1", "B"]},
            outcome_learner=_Unfit(),
            treatment_learner=_UnfitClassifier(),
            n_folds=5,
        ).fit(_cells(allowed), family="gaussian", **_WITH_B),
    )
    assert "take only levels" in str(error)


def test_f1_a_three_level_additive_design_with_one_restricted_cell_still_fits() -> None:
    """Witness of scope: only cell A1 = 1, B = 1 takes {1, 2}; six equations, six unknowns."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    allowed = {(0, 0): (0, 1, 2), (1, 0): (0, 1, 2), (0, 1): (0, 1, 2), (1, 1): (1, 2)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = StructuralNestedMean(
            blip_features={2: ["A1", "B"]},
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            n_folds=5,
            random_state=0,
        ).fit(_cells(allowed), family="gaussian", **_WITH_B)
    assert np.isfinite(result["blip[A2:2:B]"].psi)


def test_f1_an_additive_design_with_a_determined_joint_cell_still_fits() -> None:
    """Witness of scope: the cell rule asks for identification, not for a saturated design."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = StructuralNestedMean(
            blip_features={2: ["A1", "B"]},
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            n_folds=5,
            random_state=0,
        ).fit(_complement(additive=True), family="gaussian", **_WITH_B)
    assert np.isfinite(result["blip[A2:1:B]"].psi)


def test_f1_the_cell_rule_is_what_refuses_the_complement(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deliberate-mutation control: without the cell rule the complement law fits, and wrongly."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    monkeypatch.setattr(module, "_refuse_unidentified_cells", lambda *args: None)
    monkeypatch.setattr(module, "_ENFORCE_CELL_FLOOR", False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = StructuralNestedMean(
            blip_features={2: ["A1"]},
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            n_folds=5,
            random_state=0,
        ).fit(_complement(), family="gaussian", **_ONCE_ON)
    intercept = result["blip[A2:1:intercept]"]
    assert abs(intercept.psi - 0.5) > 1.0 or intercept.std_error > 1.0


def test_f1_the_intercept_alone_on_such_a_design_still_fits() -> None:
    """Witness of scope: node 2's intercept has rows at every level (the A1 = 0 rows)."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = StructuralNestedMean(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            n_folds=5,
            random_state=0,
        ).fit(_once_on(2), family="gaussian", **_ONCE_ON)
    assert np.isfinite(result["blip[A2:1:intercept]"].psi)


def test_f1_the_standardized_eigenvalue_is_blind_to_the_case_the_count_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deliberate-mutation control: without the count, the shipped eigenvalue floor passes.

    The A1 column of node 2's block carries almost no residual on its rows, yet the block,
    standardized to unit diagonal, reads an eigenvalue near 1.  The identification ratio reads
    the scale the standardization removes.
    """
    frame = _once_on(2)
    monkeypatch.setattr(module, "_refuse_unsupported_levels", lambda data, nodes: None)
    monkeypatch.setattr(module, "_refuse_unidentified_training_folds", lambda *args: None)
    monkeypatch.setattr(module, "_ENFORCE_CELL_FLOOR", False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from sklearn.linear_model import LinearRegression, LogisticRegression

        result = StructuralNestedMean(
            blip_features={2: ["A1"]},
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            n_folds=5,
            random_state=0,
        ).fit(frame, family="gaussian", **_ONCE_ON)
    record = result.structural_diagnostics
    assert record.smallest_eigenvalue[1] > 0.9
    ratio = record.identification_ratio[1]
    assert ratio[1] < 1e-2 < ratio[0]
    assert any(issubclass(w.category, cleverly.exceptions.PositivityWarning) for w in caught)


def test_f1_the_ratio_reads_near_one_and_does_not_warn_with_overlap() -> None:
    frame = _simulated()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = StructuralNestedMean(REGIMENS, **GLMS).fit(frame, **SIM)
    assert all(np.nanmin(r) > 0.3 for r in result.structural_diagnostics.identification_ratio)
    assert not any(issubclass(w.category, cleverly.exceptions.PositivityWarning) for w in caught)


# ------------------------------------------------------------------- the cell information floor


def _thin(
    minority: int,
    *,
    levels: int = 2,
    where: str = "A1 = 1",
    n: int = 2_000,
    seed: int = 23,
) -> pd.DataFrame:
    """Node 2's level 0 has ``minority`` rows in one cell; the other cells are free.

    ``where`` names the thin cell: ``"A1 = 1"``, ``"A1 = 0"`` or ``"A1 = 1, B = 1"``.  In it the
    rows take the non-reference levels uniformly, except the first ``minority`` of them, which
    take level 0.
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    b = rng.binomial(1, 0.5, n)
    a1 = rng.binomial(1, 0.5, n)
    l2 = w + a1 + rng.normal(size=n)
    cell = {
        "A1 = 1": a1 == 1,
        "A1 = 0": a1 == 0,
        "A1 = 1, B = 1": (a1 == 1) & (b == 1),
    }[where]
    a2 = rng.integers(0, levels, n)
    a2[cell] = 1 + rng.integers(0, levels - 1, int(cell.sum()))
    a2[np.flatnonzero(cell)[:minority]] = 0
    y = w + l2 + a1 + 0.5 * (a2 > 0) + rng.normal(size=n)
    return pd.DataFrame({"W": w, "B": b.astype(float), "A1": a1, "L2": l2, "A2": a2, "Y": y})


def _untouched(n_folds: int, features: dict[Any, Any]) -> StructuralNestedMean:
    return StructuralNestedMean(
        blip_features=features,
        outcome_learner=_Unfit(),
        treatment_learner=_UnfitClassifier(),
        n_folds=n_folds,
        random_state=0,
    )


_THIN_CASES = {
    "binary": ({"where": "A1 = 1"}, {2: ["A1"]}, "A1 = 1"),
    "complement": ({"where": "A1 = 0"}, {2: ["A1"]}, "A1 = 0"),
    "thin reference": ({"where": "A1 = 1", "levels": 3}, {2: ["A1"]}, "A1 = 1"),
    "product": ({"where": "A1 = 1, B = 1"}, {2: [("A1", "B")]}, "A1*B = 1"),
}


@pytest.mark.parametrize("case", list(_THIN_CASES))
@pytest.mark.parametrize("n_folds", [1, 5])
def test_the_floor_refuses_just_below_it_and_not_just_above(case: str, n_folds: int) -> None:
    """Four rows of level 0 in the thin cell refuse before any learner; six reach the learner.

    The learners raise if touched, so a fit the floor lets through stops at the first nuisance
    fit, and one it refuses never gets there.
    """
    settings, features, where = _THIN_CASES[case]
    assert CELL_INFORMATION_FLOOR == 5  # the counts 4 and 6 straddle the floor
    below = _thin(4, **settings)
    error = _data_refused(
        lambda: _untouched(n_folds, features).fit(below, family="gaussian", **_WITH_B)
    )
    assert f"the rows with {where} hold about 4.0 rows' worth" in str(error)
    assert "each cell needs at least 5" in str(error)
    above = _thin(6, **settings)
    with pytest.raises(AssertionError, match="a learner was"):
        _untouched(n_folds, features).fit(above, family="gaussian", **_WITH_B)


@pytest.mark.parametrize("learner", ["glm", "logistic"])
def test_the_complement_law_refuses_below_the_floor_and_fits_above_it(learner: str) -> None:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    def fit(minority: int) -> StructuralNestedMeanResult:
        treatment = GLM(family="binomial") if learner == "glm" else LogisticRegression()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return StructuralNestedMean(
                blip_features={2: ["A1"]},
                outcome_learner=LinearRegression(),
                treatment_learner=treatment,
                n_folds=5,
                random_state=0,
            ).fit(_thin(minority, where="A1 = 0"), family="gaussian", **_ONCE_ON)

    error = _data_refused(lambda: fit(4))
    assert "the rows with A1 = 0 hold about 4.0" in str(error)
    assert np.isfinite(fit(6)["blip[A2:1:intercept]"].std_error)


def _table(cells: list[list[float]], counts: list[list[float]]) -> Any:
    return module._CellTable(
        features=("intercept",),
        named=(),
        cells=np.asarray(cells, dtype=float),
        counts=np.asarray(counts, dtype=float),
    )


def test_the_cell_information_of_a_saturated_binary_design_is_the_cell_term() -> None:
    """``n_1 n_0 / n_c``: 2.97 for 3 of 300 rows, 3 for a balanced 6 and 6, and the weakest."""
    lopsided = _table([[1, 0], [1, 1]], [[100, 100], [3, 297]])
    value, cell, level = module._cell_information(lopsided)
    assert value == pytest.approx(3 * 297 / 300, rel=1e-9)
    assert (cell, level) == (1, 1)
    # Within 10% of the cell's minority count on a lopsided design.
    assert abs(value - 3) / 3 < 0.1
    balanced = _table([[1, 0], [1, 1]], [[100, 100], [6, 6]])
    assert module._cell_information(balanced)[0] == pytest.approx(3.0, rel=1e-9)


def test_the_cell_information_of_a_thin_reference_level() -> None:
    """Three levels: the contrast of level 1 against a reference of 4 rows reads ``1/(1/4+1/n_1)``."""
    table = _table([[1, 0], [1, 1]], [[100, 100, 100], [4, 400, 400]])
    value, cell, _ = module._cell_information(table)
    assert value == pytest.approx(1 / (1 / 4 + 1 / 400), rel=1e-9)
    assert cell == 1


def test_the_cell_information_reads_the_additive_cells() -> None:
    """Features {1, A1, B}: three balanced cells of 100 rows each identify the coefficients.

    An empty joint cell is not a contrast, so ``k_eff`` is each cell's own term, ``50 * 50 /
    100 = 25``.  A joint cell that occurs with its treatment determined adds no information,
    and its contrast is ``(1, 1, 1) = -(1, 0, 0) + (1, 1, 0) + (1, 0, 1)``, so it reads
    ``1 / (3 / 25)``.
    """
    cells = [[1, 0, 0], [1, 1, 0], [1, 0, 1]]
    counts = [[50, 50], [50, 50], [50, 50]]
    assert module._cell_information(_table(cells, counts))[0] == pytest.approx(25.0, rel=1e-9)
    determined = module._cell_information(_table([*cells, [1, 1, 1]], [*counts, [0, 40]]))
    assert determined[0] == pytest.approx(25 / 3, rel=1e-9)
    assert determined[1] == 3


def test_an_unidentified_table_reads_zero() -> None:
    assert module._cell_information(_table([[1, 0], [1, 1]], [[100, 100], [0, 50]]))[0] == 0.0


def _additive(*, determined: bool, n: int = 4_000) -> pd.DataFrame:
    """Features {1, A1, B}; the joint cell A1 = 1, B = 1 is empty, or all treated."""
    rng = np.random.default_rng(29)
    w = rng.normal(size=n)
    b = rng.binomial(1, 0.5, n)
    a1 = rng.binomial(1, 0.5, n)
    if not determined:
        a1 = np.where(b == 1, 0, a1)
        b = np.where(rng.random(n) < 0.3, 1, b) * (a1 == 0)
    l2 = w + a1 + rng.normal(size=n)
    a2 = rng.binomial(1, 0.5, n)
    if determined:
        a2 = np.where((a1 == 1) & (b == 1), 1, a2)
    y = w + l2 + a1 + (0.5 + 0.7 * a1 - 0.4 * b) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "B": b.astype(float), "A1": a1, "L2": l2, "A2": a2, "Y": y})


@pytest.mark.parametrize("determined", [False, True])
def test_an_additive_law_whose_joint_cell_is_empty_or_determined_is_not_refused(
    determined: bool,
) -> None:
    """The other cells are thick, so the floor passes; ``psi_A1``'s SE matches their information.

    With the propensity saturated in the cells and a unit residual variance, the variance of
    the node-2 coefficients is ``J^{-1}``, ``J`` the information the floor reads.
    """
    from sklearn.linear_model import LinearRegression, LogisticRegression

    frame = _additive(determined=determined)
    information = module._node_cell_information(
        frame, {2: ["A1", "B"]}, family="gaussian", **_WITH_B
    )
    assert information[2] > 10 * CELL_INFORMATION_FLOOR
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = StructuralNestedMean(
            blip_features={2: ["A1", "B"]},
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            n_folds=5,
            random_state=0,
        ).fit(frame, family="gaussian", **_WITH_B)
    a1, b, a2 = (frame[c].to_numpy() for c in ("A1", "B", "A2"))
    phi = np.column_stack([np.ones(len(frame)), a1, b])
    cells = {tuple(row) for row in phi}
    jacobian = np.zeros((3, 3))
    for cell in cells:
        rows = (phi == cell).all(axis=1)
        share = a2[rows].mean()
        jacobian += rows.sum() * share * (1 - share) * np.outer(cell, cell)
    expected = np.sqrt(np.linalg.inv(jacobian)[1, 1])
    assert result["blip[A2:1:A1]"].std_error == pytest.approx(expected, rel=0.2)
    assert abs(result["blip[A2:1:A1]"].psi - 0.7) < 4 * expected


def test_the_data_refusals_raise_data_error_with_the_invalid_declaration_reason() -> None:
    """The per-feature count, the cell rule, the floor and the training-fold check."""
    count = _data_refused(
        lambda: _untouched(1, {2: ["A1"]}).fit(_once_on(2), family="gaussian", **_ONCE_ON)
    )
    cell = _data_refused(
        lambda: _untouched(1, {2: ["A1"]}).fit(_complement(), family="gaussian", **_ONCE_ON)
    )
    floor = _data_refused(
        lambda: _untouched(1, {2: ["A1"]}).fit(_thin(2), family="gaussian", **_ONCE_ON)
    )
    assert type(count) is type(cell) is type(floor) is DataError
    assert "too weakly identified" in str(floor)


def test_the_floor_is_on_by_default() -> None:
    assert module._ENFORCE_CELL_FLOOR is True
    assert isinstance(CELL_INFORMATION_FLOOR, int) and CELL_INFORMATION_FLOOR > 0


def test_the_study_hook_turns_off_the_floor_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "_ENFORCE_CELL_FLOOR", False)
    with pytest.raises(AssertionError, match="a learner was"):
        _untouched(1, {2: ["A1"]}).fit(_thin(2), family="gaussian", **_ONCE_ON)
    _data_refused(
        lambda: _untouched(1, {2: ["A1"]}).fit(_complement(), family="gaussian", **_ONCE_ON)
    )


def test_unequal_weights_in_a_cell_refuse_and_equal_weights_do_not() -> None:
    """Kish counts: eight rows of level 0 pass, the same rows with one carrying most weight not."""
    frame = _thin(8)
    thin = np.flatnonzero((frame["A1"] == 1).to_numpy() & (frame["A2"] == 0).to_numpy())
    assert len(thin) == 8
    equal = frame.assign(wt=2.5)
    with pytest.raises(AssertionError, match="a learner was"):
        _untouched(1, {2: ["A1"]}).fit(equal, family="gaussian", weights="wt", **_ONCE_ON)
    unequal = equal.copy()
    unequal.loc[unequal.index[thin[0]], "wt"] = 250.0
    with warnings.catch_warnings():
        # The weights are concentrated, by design, and say so.
        warnings.simplefilter("ignore")
        error = _data_refused(
            lambda: _untouched(1, {2: ["A1"]}).fit(
                unequal, family="gaussian", weights="wt", **_ONCE_ON
            )
        )
    assert "too weakly identified" in str(error)


def test_the_glm_still_separates_on_a_history_where_every_cell_varies() -> None:
    """Scope of the checks: an intercept-only blip with A2 determined on the A1 = 1 rows.

    Its one cell holds every row and takes both levels, so the count, the cell rule, the floor
    and the training-fold check pass, and the ``GLM`` treatment model's separation is the
    learner's own ``DataError``.
    """
    frame = _once_on(2)
    assert module._node_cell_information(frame, None, family="gaussian", **_ONCE_ON)[2] > 100
    with pytest.raises(DataError) as raised:
        StructuralNestedMean(
            outcome_learner=GLM(),
            treatment_learner=GLM(family="binomial"),
            n_folds=5,
            random_state=0,
        ).fit(frame, family="gaussian", **_ONCE_ON)
    message = str(raised.value)
    assert "too weakly identified" not in message and "training rows" not in message


def _thin_in_one_fold() -> tuple[pd.DataFrame, Folds]:
    """Eight rows of level 0 in the A1 = 1 cell, every one of them in fold 0 of five."""
    frame = _thin(8)
    thin = (frame["A1"] == 1).to_numpy() & (frame["A2"] == 0).to_numpy()
    assignment = np.arange(len(frame)) % 5
    assignment[thin] = 0
    return frame, Folds(assignment.astype(np.int64), 5)


def _glm_fit(frame: pd.DataFrame) -> StructuralNestedMeanResult:
    from sklearn.linear_model import LinearRegression

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return StructuralNestedMean(
            blip_features={2: ["A1"]},
            outcome_learner=LinearRegression(),
            treatment_learner=GLM(family="binomial"),
            n_folds=5,
            random_state=0,
        ).fit(frame, family="gaussian", **_ONCE_ON)


def test_a_frozen_split_whose_training_rows_miss_a_level_is_refused_naming_the_fold() -> None:
    frame, folds = _thin_in_one_fold()
    result = _glm_fit(frame)
    error = _data_refused(lambda: result.estimator.refit(result.data, frozen_folds=(folds,)))
    assert "the training rows of fold 0" in str(error)
    assert "no row with A1 != 0 takes the level(s) 0" in str(error)


def test_without_the_training_fold_check_the_glm_separates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deliberate-mutation control: the same frozen split reaches the learner and separates."""
    frame, folds = _thin_in_one_fold()
    result = _glm_fit(frame)
    monkeypatch.setattr(module, "_refuse_unidentified_training_folds", lambda *args: None)
    with pytest.raises(DataError) as raised, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result.estimator.refit(result.data, frozen_folds=(folds,))
    assert "training rows" not in str(raised.value)
    assert "information matrix is singular" in str(raised.value)


def test_a_placebo_refit_that_refuses_names_the_draw(monkeypatch: pytest.MonkeyPatch) -> None:
    """A refusal raised in a placebo refit says which refit raised it."""
    from cleverly.validation import refute

    result = snmm(_simulated(400), regimens=REGIMENS, n_folds=1, **GLMS, **SIM)
    floor = module._refuse_weak_cells

    def refuse_on_refit(data: Any, nodes: Any) -> None:
        floor(data, nodes)
        raise DataError("the refit's cells are too thin.")

    monkeypatch.setattr(module, "_refuse_weak_cells", refuse_on_refit)
    with pytest.raises(DataError, match=r"on placebo draw 1 of 2: the refit's cells are too thin"):
        refute(result, estimand="blip[A1:1:intercept]", tests=("placebo",), n_replicates=2)


def test_the_documented_example_is_not_refused() -> None:
    """The example of the structural reference page, on its seed and four others."""
    from cleverly.datasets import make_longitudinal

    design = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["W1", "W2"],
        "time_varying": [[], ["L2"]],
    }
    features = {1: ["W1"], 2: ["W1", "A1"]}
    for seed in range(5):
        frame, _ = make_longitudinal(n=300, seed=seed, censoring=False)
        information = module._node_cell_information(frame, features, **design)
        assert min(information.values()) >= 2 * CELL_INFORMATION_FLOOR, seed
    frame, _ = make_longitudinal(n=300, seed=0, censoring=False)
    result = snmm(
        frame,
        regimens={"always": 1, "never": 0},
        reference="never",
        blip_features=features,
        outcome_learner=GLM(family="binomial"),
        treatment_learner=GLM(family="binomial"),
        n_folds=5,
        random_state=0,
        **design,
    )
    assert np.isfinite(result["blip[A2:1.0:A1]"].std_error)


def _edge_frame() -> pd.DataFrame:
    """A two-node frame with a categorical, a constant and a duplicated baseline column."""
    rng = np.random.default_rng(3)
    n = 800
    w = rng.normal(size=n)
    a1 = rng.binomial(1, 1 / (1 + np.exp(-w)))
    l2 = w + a1 + rng.normal(size=n)
    a2 = rng.binomial(1, 1 / (1 + np.exp(-0.5 * l2)))
    y = w + l2 + a1 + 0.5 * a2 + rng.normal(size=n)
    return pd.DataFrame(
        {
            "W": w,
            "K": 1.0,
            "Wc": w,
            "cat": pd.Categorical(rng.choice(list("abc"), n)),
            "A1": a1,
            "L2": l2,
            "A2": a2,
            "Y": y,
        }
    )


_EDGE = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W", "K", "Wc", "cat"],
    "time_varying": [[], ["L2"]],
    "family": "gaussian",
}


def _edge_estimator(blip: dict[int, list[Any]]) -> StructuralNestedMean:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    return StructuralNestedMean(
        blip_features=blip,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=5,
        random_state=0,
    )


def test_f7_a_categorical_feature_reads_its_indicator_columns() -> None:
    """``"cat"`` expands to ``cat__b`` and ``cat__c``, as the encoded names do (X165-F7)."""
    frame = _edge_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_name = _edge_estimator({1: ["cat"]}).fit(frame, **_EDGE)
        by_code = _edge_estimator({1: ["cat__b", "cat__c"]}).fit(frame, **_EDGE)
    named = by_name.to_frame().set_index("estimand")
    coded = by_code.to_frame().set_index("estimand")
    assert {"blip[A1:1:cat__b]", "blip[A1:1:cat__c]"} <= set(named.index)
    np.testing.assert_allclose(named["psi"], coded.loc[named.index, "psi"], rtol=0, atol=1e-12)


@pytest.mark.parametrize("column", ["K", "Wc"])
def test_f7_a_screened_out_feature_is_refused_naming_the_screen(column: str) -> None:
    """A constant or duplicate column the screen dropped is named as dropped, not unknown."""
    error = _refused(
        RefusalReason.INVALID_DECLARATION,
        lambda: _edge_estimator({1: [column]}).fit(_edge_frame(), **_EDGE),
    )
    assert "the covariate screen dropped" in str(error)
    assert "is not a column of the data" not in str(error)


@pytest.mark.parametrize("partly", [True, False], ids=["some-indicators", "every-indicator"])
def test_f7_a_categorical_with_screened_indicators_is_refused_naming_them(partly: bool) -> None:
    """A categorical the screen narrowed is refused, never fitted with fewer indicators."""
    frame = _edge_frame()
    if partly:
        extra = "Wb"
        frame = frame.assign(Wb=(frame.cat == "b").astype(float))
        column, indicator = "cat", "cat__b"
    else:
        extra = "one"
        frame = frame.assign(one=pd.Categorical(["z"] * len(frame)))
        column, indicator = "one", "one__z"
    declared = {**_EDGE, "baseline": ["W", extra, "K", "Wc", "cat"]}
    error = _refused(
        RefusalReason.INVALID_DECLARATION,
        lambda: _edge_estimator({1: [column]}).fit(frame, **declared),
    )
    assert "the covariate screen dropped" in str(error)
    assert indicator in str(error)
    assert "is not a column of the data" not in str(error)


def test_f7_a_later_categorical_is_refused_by_the_column_name() -> None:
    """The time-order refusal names the column the user wrote, not one of its indicators."""
    rng = np.random.default_rng(4)
    frame = _edge_frame().assign(C2=lambda f: pd.Categorical(rng.choice(list("xy"), len(f))))
    declared = {**_EDGE, "time_varying": [[], ["L2", "C2"]]}
    error = _refused(
        RefusalReason.INVALID_DECLARATION,
        lambda: _edge_estimator({1: ["C2"]}).fit(frame, **declared),
    )
    assert "'C2'" in str(error)
    assert "C2__" not in str(error)
    assert "after the treatment it modifies" in str(error)


def test_f3_a_binomial_glm_regressing_a_continuous_target_is_refused_with_the_remedy() -> None:
    """``GLM(family="binomial")`` cannot regress a feature product, and the refusal says so."""
    frame = _edge_frame().assign(Y=lambda f: (f.Y.median() < f.Y).astype(float))
    binary = {**_EDGE, "family": "binomial"}
    error = _refused(
        RefusalReason.INVALID_DECLARATION,
        lambda: StructuralNestedMean(
            blip_features={2: ["L2"]},
            outcome_learner=GLM(family="binomial"),
            treatment_learner=GLM(family="binomial"),
            n_folds=5,
            random_state=0,
        ).fit(frame, **binary),
    )
    assert "regression_learner=" in str(error)
    assert "GLM(family='binomial')" in str(error)


def test_f3_a_binomial_glm_still_regresses_a_target_on_the_unit_interval() -> None:
    """A feature on [0, 1] keeps every product on [0, 1], which the binomial GLM still fits."""
    frame = _edge_frame().assign(
        Y=lambda f: (f.Y.median() < f.Y).astype(float),
        L2=lambda f: 1 / (1 + np.exp(-f.L2)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = StructuralNestedMean(
            blip_features={2: ["L2"]},
            outcome_learner=GLM(family="binomial"),
            treatment_learner=GLM(family="binomial"),
            n_folds=5,
            random_state=0,
        ).fit(frame, **{**_EDGE, "family": "binomial"})
    assert np.isfinite(result.estimates["blip[A2:1:L2]"].psi)


def test_f4_the_band_note_does_not_say_a_blip_has_no_interval() -> None:
    """The blips have intervals and lie outside the band family of levels and contrasts."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = StructuralNestedMean(
            {"a": 1, "n": 0},
            reference="n",
            blip_features={2: ["W"]},
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            n_folds=5,
            random_state=0,
        ).fit(_edge_frame(), **_EDGE)
    text = " ".join(str(result.summary()).split())
    blips = [name for name in result.estimates if name.startswith("blip[")]
    assert blips
    assert all(result.estimates[name].supplies_inference for name in blips)
    assert "which have no interval" not in text
    assert "lie outside the family the bands cover" in text


# ------------------------------------------------------------ the single-split fold floor


def _few_fold_refused(call: Callable[[], Any], realized: int) -> MethodConfigurationError:
    with pytest.raises(MethodConfigurationError) as raised, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call()
    assert raised.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    message = str(raised.value)
    assert f"one split of {realized} folds" in message
    assert "Remark 3.1" in message
    assert "n_folds >= 5" in message and "n_folds=1" in message
    return raised.value


def test_the_single_split_fold_floor_is_five() -> None:
    assert module._MIN_SINGLE_SPLIT_FOLDS == 5


@pytest.mark.parametrize("n_folds", [2, 3, 4])
def test_a_single_split_of_two_to_four_folds_is_refused(n_folds: int) -> None:
    _few_fold_refused(
        lambda: snmm(_simulated(), regimens=REGIMENS, n_folds=n_folds, **GLMS, **SIM), n_folds
    )


def test_a_request_capped_below_the_floor_by_the_clusters_is_refused() -> None:
    """Ten folds over three clusters realize three, and the check reads the realized split."""
    _few_fold_refused(
        lambda: snmm(_simulated(clusters=3), regimens=REGIMENS, n_folds=10, id="id", **GLMS, **SIM),
        3,
    )


def test_a_refit_on_a_frozen_two_fold_split_is_refused() -> None:
    result = snmm(_simulated(), regimens=REGIMENS, n_folds=5, **GLMS, **SIM)
    folds = Folds((np.arange(result.data.n) % 2).astype(np.int64), 2)
    _few_fold_refused(lambda: result.estimator.refit(result.data, frozen_folds=(folds,)), 2)


@pytest.mark.parametrize("n_folds", [1, 5])
def test_in_sample_and_five_fold_fits_pass_the_floor(n_folds: int) -> None:
    result = snmm(_simulated(), regimens=REGIMENS, n_folds=n_folds, **GLMS, **SIM)
    assert result.folds.n_folds == n_folds


def test_without_the_floor_a_two_fold_fit_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deliberate-mutation control: at a floor of two the refused fit goes through."""
    monkeypatch.setattr(module, "_MIN_SINGLE_SPLIT_FOLDS", 2)
    result = snmm(_simulated(), regimens=REGIMENS, n_folds=2, **GLMS, **SIM)
    assert result.folds.n_folds == 2


def test_a_five_fold_fits_own_refits_read_its_folds() -> None:
    """The model check and a planned refit on the fit's own folds both pass the floor."""
    result = snmm(_simulated(500), regimens=REGIMENS, n_folds=5, **GLMS, **SIM)
    check = result.check_model(q_bounds=(-30.0, 30.0))
    assert check.ltmle.folds.n_folds == 5
    plan = result.estimator._planned_refit(result.data, frozen_folds=(result.folds,))
    assert plan is not None


_RECODE_COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W", "Z"],
    "time_varying": [[], ["L2"]],
    "family": "gaussian",
}


def _recoded_panel(untreated: int, shift: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    w = rng.normal(size=4000)
    a = rng.binomial(1, 1 / (1 + np.exp(-w)))
    l2 = w + a + rng.normal(size=len(w))
    t = rng.binomial(1, 1 / (1 + np.exp(-0.5 * l2)))
    b = (w > 0).astype(int)
    t[b == 1] = 1
    t[np.flatnonzero(b)[:untreated]] = 0
    y = w + l2 + a + (0.5 + 0.7 * b) * t + rng.normal(size=len(w))
    np.testing.assert_array_equal(np.bincount(2 * b + t), [1132, 921, untreated, 1947 - untreated])
    # Raising the subgroup slope by two and lowering its baseline by two
    # changes no observation when all its members are treated.
    assert np.count_nonzero(y + 2 * b * (t - 1) != y) == untreated
    contrast = 0.5 + 0.7 * b
    alternative = contrast + 2 * b
    np.testing.assert_allclose(alternative - contrast, 2 * b)
    return pd.DataFrame({"W": w, "A1": a, "L2": l2, "A2": t, "Y": y, "Z": b + shift})


@pytest.mark.parametrize("shift", [0, 1])
@pytest.mark.parametrize("untreated", [0, 3])
@pytest.mark.parametrize("route", ["fit", "placebo", "floor_off"])
def test_recoded_subgroup_refusal_before_fitting(
    shift: int, untreated: int, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _recoded_panel(untreated, shift)
    model = _untouched(1 if route == "floor_off" else 5, {1: [], 2: ["Z"]})

    def run() -> None:
        if route == "placebo":
            model._preflight_policies(LongitudinalData.from_frame(frame, **_RECODE_COLUMNS))
        else:
            model.fit(frame, **_RECODE_COLUMNS)

    if route == "floor_off":
        monkeypatch.setattr(module, "_ENFORCE_CELL_FLOOR", False)
        if untreated:
            with pytest.raises(AssertionError, match="a learner was"):
                run()
            return
    condition = _data_refused(run).refusal.condition
    assert "node 2 (A2)" in condition
    if untreated:
        assert f"Z = {1 + shift}" in condition and "3.0 rows" in condition
    else:
        assert "level" in condition and "0" in condition and "positivity fails" in condition
    info = module._node_cell_information(frame, {2: ["Z"]}, **_RECODE_COLUMNS)
    assert info[2] == pytest.approx(untreated * (1947 - untreated) / 1947)


def _linear_blip(terms: list[Any], repeats: int = 1) -> StructuralNestedMean:
    from sklearn.linear_model import LinearRegression

    return StructuralNestedMean(
        blip_features={1: [], 2: terms},
        outcome_learner=LinearRegression(),
        treatment_learner=GLM(family="binomial"),
        n_folds=5,
        random_state=0,
        repeats=repeats,
    )


def test_recoded_supported_contrasts_map_curves_and_covariance() -> None:
    frame = _recoded_panel(200, 0)
    names = ["blip[A2:1:intercept]", "blip[A2:1:Z]"]
    original = _linear_blip(["Z"]).fit(frame, **_RECODE_COLUMNS)
    psi = np.array([original[k].psi for k in names])
    curves = np.column_stack([original[k].influence_curve for k in names])
    assert abs(psi[1]) > 0.1
    for shift, scale in [(1, 1), (3, -2)]:
        coded = frame.assign(Z=shift + scale * frame["Z"])
        result = _linear_blip(["Z"]).fit(coded, **_RECODE_COLUMNS)
        transform = np.array([[1, -shift / scale], [0, 1 / scale]])
        expected = transform @ original.covariance(names) @ transform.T
        estimates = np.array([result[k].psi for k in names])
        np.testing.assert_allclose(estimates, transform @ psi, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(result.covariance(names), expected, rtol=1e-7, atol=1e-9)
        for i, name in enumerate(names):
            np.testing.assert_allclose(
                result[name].influence_curve, curves @ transform[i], rtol=1e-7, atol=1e-9
            )
            assert result[name].std_error == pytest.approx(
                np.sqrt(expected[i, i]), rel=1e-7, abs=1e-9
            )
        for b in (0, 1):
            assert estimates @ [1, shift + scale * b] == pytest.approx(
                psi @ [1, b], rel=1e-7, abs=1e-9
            )


def _binary_groups(low: float, high: float, minority: int = 20, treated: int = 20) -> pd.DataFrame:
    sizes = [20, 20, minority, treated]
    frame = _recoded_panel(200, 0).iloc[: sum(sizes)].copy()
    return frame.assign(
        Z=np.repeat([low, low, high, high], sizes), A2=np.repeat([0, 1, 0, 1], sizes), wt=1.0
    )


_WEIGHTED_COLUMNS = {**_RECODE_COLUMNS, "weights": "wt"}


@pytest.mark.parametrize(
    ("low", "high"),
    [
        (0, 1),
        (1, 2),
        (-1, 1),
        (1, 0),
        (0.125, 0.25),
        (1e10, 1e10 + 1),
        (1e-200, 2e-200),
        (1, np.nextafter(1.0, 2.0)),
    ],
)
def test_recoded_binary_rank_and_inclusive_floor(low: float, high: float) -> None:
    model = _untouched(1, {2: ["Z"]})
    for minority in (11, 10, 9, 0):
        frame = _binary_groups(low, high, minority, 10)
        info = module._node_cell_information(frame, {2: ["Z"]}, **_RECODE_COLUMNS)
        assert info[2] == pytest.approx(10 * minority / (10 + minority))
        data = LongitudinalData.from_frame(frame, **_RECODE_COLUMNS)
        if minority >= 10:
            model._preflight_policies(data)
        else:
            error = _data_refused(lambda data=data: model._preflight_policies(data))
            assert ("rows' worth" if minority else "positivity fails") in str(error)
            if high == np.nextafter(1.0, 2.0):
                assert f"Z = {high}" in str(error)


@pytest.mark.parametrize("scale", [1.0, 17.0])
def test_recoded_kish_information_and_zero_weight_rescue(scale: float) -> None:
    frame = _binary_groups(1, 2)
    model = _untouched(1, {2: ["Z"]})
    frame["wt"] *= scale
    model._preflight_policies(LongitudinalData.from_frame(frame, **_WEIGHTED_COLUMNS))
    frame.loc[40, "wt"] = 100 * scale
    kish = 119**2 / (100**2 + 19)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        info = module._node_cell_information(frame, {2: ["Z"]}, **_WEIGHTED_COLUMNS)
        assert info[2] == pytest.approx(kish * 20 / (kish + 20))
        data = LongitudinalData.from_frame(frame, **_WEIGHTED_COLUMNS)
        assert "rows' worth" in str(_data_refused(lambda: model._preflight_policies(data)))
    frame.loc[40:59, "wt"] = 0.0
    frame.loc[40, "Z"] = 3
    data = LongitudinalData.from_frame(frame, **_WEIGHTED_COLUMNS)
    assert "positivity fails" in str(_data_refused(lambda: model._preflight_policies(data)))


def _recoded_table(data: LongitudinalData) -> Any:
    node = module._parse_blip_features(data, {2: ["Z"]})[1]
    codes, present = module._node_rows(data, node)
    table = module._cell_table(data, node, codes, present)
    assert table is not None
    return table


@pytest.mark.parametrize("shift", [0, 1])
@pytest.mark.parametrize("tiny", [1e-155, 1e-200])
@pytest.mark.parametrize("arm", [None, 0, 1])
def test_recoded_positive_membership_survives_tiny_squares(
    shift: int, tiny: float, arm: int | None
) -> None:
    frame = _binary_groups(shift, shift + 1)
    rows = frame["Z"] == shift + 1
    if arm is not None:
        rows &= frame["A2"] == arm
    frame.loc[rows, "wt"] = tiny
    model = _untouched(1, {2: ["Z"]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = LongitudinalData.from_frame(frame, **_WEIGHTED_COLUMNS)
        table = _recoded_table(data)
        assert np.all(table.takes)
        assert np.linalg.matrix_rank(table.cells) == 2
        np.testing.assert_allclose(table.counts, np.full((2, 2), 20.0), rtol=1e-13)
        assert module._node_cell_information(frame, {2: ["Z"]}, **_WEIGHTED_COLUMNS)[
            2
        ] == pytest.approx(10, rel=1e-13)
        model._preflight_policies(data)
    if arm is not None:
        frame.loc[rows, "wt"] = 0.0
        data = LongitudinalData.from_frame(frame, **_WEIGHTED_COLUMNS)
        assert "positivity fails" in str(_data_refused(lambda: model._preflight_policies(data)))


@pytest.mark.parametrize("scale", [1.0, 1e-155, 1e-200])
def test_recoded_ordinary_kish_arithmetic_is_unchanged(scale: float) -> None:
    frame = _binary_groups(0, 1)
    frame["wt"] = np.tile(np.arange(1.0, 21.0), 4) / 10.5
    frame.loc[60:, "wt"] *= scale
    data = LongitudinalData.from_frame(frame, **_WEIGHTED_COLUMNS)
    table = _recoded_table(data)
    np.testing.assert_allclose(table.counts, 210**2 / 2870, rtol=1e-13)
    # Replay the original order of addition, division and inversion on this runtime.
    mass = np.zeros((2, 2))
    square = np.zeros_like(mass)
    idx = (frame["Z"].to_numpy(), frame["A2"].to_numpy())
    w = np.asarray(data.weights)
    np.add.at(mass, idx, w)
    np.add.at(square, idx, w**2)
    ordinary = np.array([[True, True], [True, scale == 1.0]])
    np.testing.assert_array_equal(table.counts[ordinary], mass[ordinary] ** 2 / square[ordinary])
    if scale == 1.0:
        jacobian = np.zeros((2, 2))
        for phi, n in zip([[1.0, 0.0], [1.0, 1.0]], mass**2 / square, strict=True):
            total = n.sum()
            p = n[1] / total
            jacobian += total * (np.outer(phi, phi) * (p - p * p))
        inverse = np.linalg.pinv(jacobian)
        expected = 1 / max(v @ inverse @ v for v in np.array([[1.0, 0.0], [1.0, 1.0]]))
        assert module._node_cell_information(frame, {2: ["Z"]}, **_WEIGHTED_COLUMNS)[2] == expected


@pytest.mark.parametrize("shift", [0, 1])
@pytest.mark.parametrize("held", ["minority", "low", "high", "spread", "one_left"])
def test_recoded_training_design_uses_full_span(
    shift: int, held: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _binary_groups(shift, shift + 1)
    data = LongitudinalData.from_frame(frame, **_RECODE_COLUMNS)
    model = _untouched(5, {2: ["Z"]})
    model._preflight_policies(data)
    assignment = np.arange(80, dtype=np.int64) % 5
    if held == "low":
        assignment[:40] = 2
    elif held == "high":
        assignment[40:] = 2
    elif held == "minority":
        assignment[40:60] = 2
    elif held == "one_left":
        assignment[40:59] = 2
        assignment[59] = 1
    folds = Folds(assignment, 5)

    def refit() -> None:
        model.refit(data, frozen_folds=(folds,))

    if held not in ("spread", "one_left"):
        condition = _data_refused(refit).refusal.condition
        assert "training rows of fold 2" in condition and "node 2 (A2)" in condition
        if held == "low" or (held == "high" and shift):
            assert "full blip design" in condition
        monkeypatch.setattr(module, "_refuse_unidentified_training_folds", lambda *args: None)
    # With one remaining untreated row the training contrast exists,
    # even though its information would fail the full-data floor.
    with pytest.raises(AssertionError, match="a learner was"):
        refit()


@pytest.mark.parametrize("shift", [0, 1])
def test_recoded_bad_split_is_replaced_unless_frozen(
    shift: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _recoded_panel(20, shift)
    data = LongitudinalData.from_frame(frame, **_RECODE_COLUMNS)
    assignment = np.arange(len(frame), dtype=np.int64) % 5
    assignment[(frame["Z"] == shift + 1) & (frame["A2"] == 0)] = 2
    bad = Folds(assignment, 5)
    model = _linear_blip(["Z"], repeats=3)
    original = StructuralNestedMean._folds
    seeds: list[int] = []

    def first_bad(self: StructuralNestedMean, data: LongitudinalData, seed: int) -> Folds:
        seeds.append(seed)
        return bad if len(seeds) == 1 else original(self, data, seed)

    monkeypatch.setattr(StructuralNestedMean, "_folds", first_bad)
    result = model.fit(frame, **_RECODE_COLUMNS)
    assert [repeat.fold_redraws for repeat in result.repeats] == [1, 0, 0]
    assert [repeat.seed for repeat in result.repeats] == seeds[1:]
    frozen = [bad, *[repeat.folds for repeat in result.repeats[1:]]]
    error = _data_refused(lambda: model.refit(data, frozen_folds=frozen))
    assert "training rows of fold 2" in str(error)
    assert len(seeds) == 4


def test_recoded_kish_floor_distinguishes_a_tie_from_roundoff() -> None:
    frame = _binary_groups(1, 2, 10, 10)
    model = _untouched(1, {2: ["Z"]})
    model._preflight_policies(LongitudinalData.from_frame(frame, **_WEIGHTED_COLUMNS))
    # A strict Cauchy-Schwarz inequality gives fewer than ten effective
    # observations, though the binary contrast can round to five.
    frame.loc[40, "wt"] += 1e-9
    data = LongitudinalData.from_frame(frame, **_WEIGHTED_COLUMNS)
    assert "rows' worth" in str(_data_refused(lambda: model._preflight_policies(data)))
    # Force a tie in the floating counts regardless of rounding direction.
    # Only the original weights distinguish this case from equal weights.
    table = _recoded_table(data)
    rounded = dataclasses.replace(table, counts=table.counts.round())
    assert module._cell_measure(rounded, decide=True)[0] < 5


def _joint_panel(vary: set[int], *, omit_last: bool = False) -> pd.DataFrame:
    """Index (B,C) by 2B+C, with 150 per observed level and C measured at time 2."""
    rng = np.random.default_rng(44)
    groups = [(i, a) for i in range(3 if omit_last else 4) for a in ((0, 1) if i in vary else (1,))]
    cell, treatment = np.repeat(groups, 150, axis=0).T
    w = rng.normal(size=len(cell))
    a1 = rng.binomial(1, 0.5, size=len(cell))
    b, c = cell // 2, cell % 2
    y = w + a1 + (0.5 + b - c) * treatment + rng.normal(size=len(cell))
    return pd.DataFrame({"W": w, "A1": a1, "A2": treatment, "Z": b + 1, "L2": c, "Y": y})


@pytest.mark.parametrize("omit", [False, True])
@pytest.mark.parametrize("shift", [0, 1])
def test_recoded_additive_span_needs_only_three_patterns(omit: bool, shift: int) -> None:
    frame = _joint_panel({0, 1, 2}, omit_last=omit)
    frame["Z"] += shift - 1
    terms: list[Any] = ["Z", "L2"]
    # The fourth blip is 01 + 10 - 00, with three times the variance.
    info = module._node_cell_information(frame, {2: terms}, **_RECODE_COLUMNS)
    assert info[2] == pytest.approx(75 if omit else 25)
    # A missing joint pattern separates the earlier regression of L2*A2
    # on Z. Use the same regularized learner as the additive controls.
    from sklearn.linear_model import LinearRegression, LogisticRegression

    result = StructuralNestedMean(
        blip_features={2: terms},
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=5,
        random_state=0,
    ).fit(frame, **_RECODE_COLUMNS)
    assert np.isfinite(result["blip[A2:1:Z]"].psi)
    if not omit:
        terms = [*terms, ("Z", "L2")]
        model = _untouched(1, {2: terms})
        error = _data_refused(lambda: model.fit(frame, **_RECODE_COLUMNS))
        assert "positivity fails" in str(error)


def test_recoded_joint_rank_with_three_treatment_levels() -> None:
    # Each level varies on three independent patterns, but their two
    # contrasts supply only five rows for the six coefficients.
    allowed = {(0, 0): (0, 1), (1, 0): (0, 2), (0, 1): (1, 2), (1, 1): (0, 1, 2)}
    frame = _cells(allowed)
    frame["L2"] = frame["B"] + 1

    model = _untouched(1, {2: ["A1", "L2"]})
    error = _data_refused(lambda: model.fit(frame, family="gaussian", **_ONCE_ON))
    assert "take only levels" in str(error)


def test_recoded_product_is_formed_before_rebasing_factors() -> None:
    terms = {2: [("Z", "L2")]}
    model = _untouched(1, terms)
    # Vary on the diagonal only. Both varying products equal +1, even
    # though their separately rebased factors would give 0 and 1.
    frame = _joint_panel({0, 3})
    frame["Z"] = 2 * frame["Z"] - 3
    frame["L2"] = 2 * frame["L2"] - 1
    assert module._node_cell_information(frame, terms, **_RECODE_COLUMNS)[2] == 0
    error = _data_refused(lambda: model.fit(frame, **_RECODE_COLUMNS))
    assert "positivity fails" in str(error)
    # Now only 00 and 01 vary. (1+B)*C is 0 and 1 there, while B*C
    # vanishes on both. At product 2 the blip is twice that at 1 minus
    # that at 0. Product 0 pools 150 untreated and 300 treated.
    panel = _joint_panel({0, 1})
    info = module._node_cell_information(panel, terms, **_RECODE_COLUMNS)
    assert info[2] == pytest.approx(1 / (4 / 75 + 1 / 100))
    model._preflight_policies(LongitudinalData.from_frame(panel, **_RECODE_COLUMNS))


@pytest.mark.parametrize("determined", [False, True])
def test_recoded_nearly_dependent_product_keeps_its_direction(determined: bool) -> None:
    # L2 and (10**12+B)*L2 differ after scaling by only 1e-12 at 11.
    # The three distinct patterns 00=10, 01 and 11 are independent.
    frame = _joint_panel({0, 1, 2} if determined else {0, 1, 2, 3})
    frame["Z"] += 10**12 - 1
    terms = {2: ["L2", ("Z", "L2")]}
    info = module._node_cell_information(frame, terms, **_RECODE_COLUMNS)
    assert info[2] == pytest.approx(0 if determined else 75)
    data = LongitudinalData.from_frame(frame, **_RECODE_COLUMNS)
    model = _untouched(1, terms)
    if determined:
        assert "positivity fails" in str(_data_refused(lambda: model._preflight_policies(data)))
    else:
        model._preflight_policies(data)
