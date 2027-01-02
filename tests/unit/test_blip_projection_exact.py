"""The blip projection on exact laws: the estimand, the curve and the mutations that break them.

Each fit lays a law of :mod:`tests.discrete_law_blip` out as rows weighted by their
probabilities, with saturated learners, so every nuisance is the population one and the fit
returns the population projection.  The checks follow the B-list of the X99 plan (B1-B7, B9,
B10, B11's post-node part and B20). Every mutation control breaks one line of the shipped code
through :func:`tests.unit._source_mutation.mutate` and asserts that a check that passes on the
shipped code fails.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator

from cleverly.learners import GLM
from cleverly.learners.crossfit import Folds
from cleverly.longitudinal import (
    LTMLE,
    BlipProjection,
    BlipProjectionResult,
    Repeated,
    StructuralNestedMean,
)
from cleverly.longitudinal import _blip_features as features_module
from cleverly.longitudinal import blip as module
from cleverly.longitudinal import msm as msm_module
from cleverly.msm import MSM

from .. import discrete_law_blip as laws
from ._source_mutation import mutate

# These checks read the first-order curve.
pytestmark = pytest.mark.usefixtures("first_order_projections")

#: Saturated learners: every product of the binary columns.
OUTCOME = GLM(family="binomial", interactions=8, tol=1e-13)
TREATMENT = GLM(interactions=8, tol=1e-13)
#: A main-terms outcome regression, wrong on every law here: ``Y`` has interactions.
MAIN_OUTCOME = GLM(family="binomial")


class _Marginal(BaseEstimator):
    """A treatment model that reads no column: wrong at every node whose treatment varies."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _Marginal:
        target = np.asarray(y, dtype=float).reshape(-1)
        weights = np.ones_like(target) if sample_weight is None else np.asarray(sample_weight)
        self.mean_ = float(np.average(target, weights=weights))
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.full(np.asarray(X).shape[0], self.mean_)

    def predict_proba(self, X: Any) -> np.ndarray:
        p = self.predict(X)
        return np.column_stack([1.0 - p, p])


MAIN_TREATMENT = _Marginal()
EXACT = 1e-9
#: The curve against the complex-step derivative.
CURVE = 1e-10


def _weight(law: laws.Law) -> Callable[[int, Any], np.ndarray]:
    """The law's projection weight as the callable ``weights(node, frame)`` reads."""

    def weight(time: int, frame: Any) -> np.ndarray:
        del time
        rows = frame.to_dict("records")
        return np.asarray([law.weight(row) for row in rows], dtype=float)

    return weight


def fit(
    law: laws.Law,
    *,
    copies: int = 1,
    observation: Any = None,
    weighted: bool = True,
    **settings: Any,
) -> BlipProjectionResult:
    """Fit ``law`` exactly; ``copies`` folds each holding the whole law."""
    options: dict[str, Any] = {
        "features": laws.frame_features(law),
        "outcome_learner": OUTCOME,
        "treatment_learner": TREATMENT,
        "censoring_learner": TREATMENT,
        "n_folds": copies,
        "simultaneous": False,
        "tol": 1e-12,
        **settings,
    }
    if weighted:
        options.setdefault("weights", _weight(law))
        options.setdefault("weights_kind", "known")
    if law.horizons:
        options.setdefault("horizons", list(law.horizons))
    estimator = BlipProjection(list(law.features), **options)
    table = laws.frame(law, copies=copies, observation=observation)
    if copies > 1:
        estimator._frozen_folds = Folds(table["fold"].to_numpy(), copies)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(table, weights="p", **laws.fit_columns(law, repeated=Repeated))


def truth(law: laws.Law, node: int, **options: Any) -> np.ndarray:
    """The enumerated coefficients of ``node``: slot, then level, then feature, as reported."""
    return np.asarray(laws.projections(law, node, **options)).real.ravel(order="F")


def _names(result: BlipProjectionResult, node: int) -> list[str]:
    """The node's coefficient names in report order: slot, then level, then feature."""
    declared = result.config.nodes[result._node(node)]
    return [
        module.blip_name(declared, level, feature, slot)
        for slot in declared.slots
        for level in declared.contrasts
        for feature in declared.features
    ]


def reported(result: BlipProjectionResult, node: int) -> np.ndarray:
    return np.asarray([result[name].psi for name in _names(result, node)])


def curves(result: BlipProjectionResult, node: int) -> np.ndarray:
    """The node's curves per trajectory: the row curve over the row's normalized weight."""
    columns = [result[name].influence_curve for name in _names(result, node)]
    return np.column_stack(columns) / np.asarray(result.data.weights)[:, None]


# ---------------------------------------------------------------------- B1, the estimand


@pytest.mark.parametrize("name", ["P", "P0", "K", "S"])
@pytest.mark.parametrize("copies", [1, 5])
def test_b1_every_coefficient_is_the_enumerated_projection(name: str, copies: int) -> None:
    law = laws.LAWS[name]()
    result = fit(law, copies=copies)
    for node in law.features:
        np.testing.assert_allclose(reported(result, node), truth(law, node), rtol=0, atol=EXACT)


def test_b1_the_law_p_truths_are_the_plan_numbers() -> None:
    """The law module reproduces the plan's design numbers, so the laws are the planned ones."""
    law = laws.law_p()
    np.testing.assert_allclose(truth(law, 1), [0.0903, 0.2071], atol=1e-4)
    np.testing.assert_allclose(truth(law, 2), [0.2200, -0.0355, -0.0513], atol=1e-4)
    unit = truth(law, 2, weight=lambda h: 1.0)
    np.testing.assert_allclose(unit, [0.1968, -0.0381, -0.0222], atol=1e-4)


# ---------------------------------------------------------------------- B2, the curve


@pytest.mark.parametrize("name", ["P", "K"])
def test_b2_the_curve_is_the_derivative_of_the_functional(name: str) -> None:
    law = laws.LAWS[name]()
    result = fit(law)
    for node in law.features:
        np.testing.assert_allclose(curves(result, node), laws.eif(law, node), rtol=0, atol=CURVE)


class _Shifted(GLM):
    """A saturated outcome learner whose predictions on the widest design are off on the logit.

    On a node's sub-panel the widest design is the last node's, so this is an initial fit off
    by ``shift`` at the node after the declared one, whatever the targeting does after it.
    """

    def __init__(self, shift: float = 0.3, width: int = 0, **kwargs: Any) -> None:
        super().__init__(family="binomial", interactions=8, tol=1e-13, **kwargs)
        self.shift = shift
        self.width = width

    def _moved(self, X: Any, mean: np.ndarray) -> np.ndarray:
        if np.asarray(X).shape[1] < self.width:
            return mean
        mean = np.clip(mean, 1e-12, 1 - 1e-12)
        return 1.0 / (1.0 + np.exp(-(np.log(mean / (1.0 - mean)) + self.shift)))

    def predict(self, X: Any) -> np.ndarray:
        return self._moved(X, np.asarray(super().predict(X), dtype=float))

    def predict_proba(self, X: Any) -> np.ndarray:
        mean = self._moved(X, np.asarray(super().predict_proba(X), dtype=float)[:, 1])
        return np.column_stack([1.0 - mean, mean])


def _shifted_fit() -> BlipProjectionResult:
    # The last node's outcome design is the widest one each node's fit reads.
    return fit(laws.law_p(), outcome_learner=_Shifted(width=4))


def _largest_curve_mean(result: BlipProjectionResult) -> float:
    """``max |P_n IC|`` over every coefficient: zero when the residuals are the targeted ones."""
    return max(
        float(abs(np.sum(estimate.influence_curve))) for estimate in result.estimates.values()
    )


def test_b2_a_wrong_initial_fit_is_targeted_to_the_truth() -> None:
    """A node-3 initial fit off by ``logit + 0.3``: the fluctuation moves, and the fit is exact.

    The pointwise curve identity cannot hold here, because ``Q*`` differs from ``Q0``; what
    survives is that the curve averages to zero, which needs every residual taken on the
    targeted fit. The control below shows the check sees a residual on the initial one.
    """
    law = laws.law_p()
    result = _shifted_fit()
    for node in law.features:
        np.testing.assert_allclose(reported(result, node), truth(law, node), rtol=0, atol=EXACT)
    scores = result.score_report()
    assert bool(np.all(np.abs(scores["score"].to_numpy()) < 1e-10))
    assert _largest_curve_mean(result) < 1e-10
    (msm_fit,) = result._node_fits[result._node(2)].msm_fits
    moved = max(float(np.max(np.abs(np.atleast_1d(step.epsilon)))) for step in msm_fit.nodes)
    assert moved > 1e-3, "the shifted initial fit leaves the fluctuation at zero"


def test_a_residual_on_the_initial_fit_moves_the_curve_mean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The residual of ``cell_terms`` on ``step.initial``: invisible at a zero fluctuation."""
    monkeypatch.setattr(module, "_corrected", lambda *args, **settings: ())
    mutate(
        monkeypatch,
        msm_module,
        msm_module,
        "cell_terms",
        [("step.pseudo_outcome - step.targeted", "step.pseudo_outcome - step.initial")],
    )
    monkeypatch.setattr(module, "cell_terms", msm_module.cell_terms)
    assert _largest_curve_mean(_shifted_fit()) > 1e-3


# ---------------------------------------------------------------------- B3, the witnesses


def test_b3_every_history_feature_has_a_nonzero_witness() -> None:
    """Each feature column carries a coefficient and a curve a wrong column would move."""
    for name in ("P", "P2", "P0"):
        law = laws.LAWS[name]()
        result = fit(law)
        for node in law.features:
            beta = truth(law, node)
            spread = np.sqrt(np.sum(laws.probabilities(law)[:, None] * laws.eif(law, node) ** 2, 0))
            for k, feature in enumerate(law.features[node]):
                if feature == "intercept":
                    continue
                assert abs(beta[k]) >= 0.02, (name, node, feature, beta[k])
                assert spread[k] >= 0.5, (name, node, feature, spread[k])
            np.testing.assert_allclose(reported(result, node), beta, rtol=0, atol=EXACT)


def test_m1_earlier_treatment_at_its_reference_moves_the_a1_coefficient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    law = laws.law_p()
    mutate(
        monkeypatch,
        module,
        module.BlipProjection,
        "_node_estimator",
        [
            (
                "        sub, rows = data.from_node(node.time)\n",
                "        sub, rows = data.from_node(node.time)\n"
                "        held = [i for i, n in enumerate(sub.baseline_names)"
                " if n in data.treatment_names]\n"
                "        baseline = np.array(sub.baseline, dtype=float)\n"
                "        baseline[:, held] = 0.0\n"
                "        sub = replace(sub, baseline=baseline)\n",
            )
        ],
    )
    moved = reported(fit(law), 2) - truth(law, 2)
    assert abs(moved[2]) > 1e-3


def test_m2_the_feature_read_from_another_block_moves_the_l2_coefficient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``L_2`` read from node 3's block: law P has no ``L_1``, so the block before is empty."""
    law = laws.law_p0()
    mutate(
        monkeypatch,
        features_module,
        features_module,
        "_factor_value",
        [("data.time_varying[factor.node - 1]", "data.time_varying[min(factor.node, 2)]")],
    )
    monkeypatch.setattr(module, "_phi", features_module._phi)
    moved = reported(fit(law), 2) - truth(law, 2)
    assert abs(moved[1]) > 1e-3


def test_m3_regressions_on_the_features_alone_miss_the_truth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage A must regress on all of ``H_t``: ``W`` drives ``Y`` on P and is no node-2 feature."""
    law = laws.law_p()
    mutate(
        monkeypatch,
        module,
        module.BlipProjection,
        "_node_estimator",
        [
            (
                "        sub, rows = data.from_node(node.time)\n",
                "        sub, rows = data.from_node(node.time)\n"
                "        sub = replace(sub, baseline=np.array(phi[:, 1:], dtype=float),"
                " baseline_names=tuple(node.features[1:]))\n",
            )
        ],
    )
    moved = reported(fit(law), 2) - truth(law, 2)
    assert np.max(np.abs(moved)) > 1e-3


# ----------------------------------------------------------------- B4, B5, the curve's terms


def _curve_gap(law: laws.Law, node: int = 2) -> float:
    return float(np.max(np.abs(curves(fit(law), node) - laws.eif(law, node))))


def test_m4_dropping_the_later_node_terms_breaks_the_curve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "_corrected", lambda *args, **settings: ())
    law = laws.law_p()
    mutate(
        monkeypatch,
        msm_module,
        msm_module,
        "cell_terms",
        [("for step in cell),", "for step in cell[:1]),")],
    )
    monkeypatch.setattr(module, "cell_terms", msm_module.cell_terms)
    assert _curve_gap(law) > 0.1


def test_m5_dropping_the_node_t_term_breaks_the_curve(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "_corrected", lambda *args, **settings: ())
    law = laws.law_p()
    mutate(
        monkeypatch,
        msm_module,
        msm_module,
        "cell_terms",
        [("for step in cell),", "for step in cell[1:]),")],
    )
    monkeypatch.setattr(module, "cell_terms", msm_module.cell_terms)
    assert _curve_gap(law) > 0.1


#: The [P14] Appendix B index: each residual weighted through the next node.
M6 = (
    "(step.clever * (step.pseudo_outcome - step.targeted) for step in cell),",
    "(later.clever * (step.pseudo_outcome - step.targeted)"
    " for step, later in zip(cell, [*cell[1:], cell[-1]], strict=True)),",
)


def test_m6_the_printed_appendix_index_breaks_the_curve(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "_corrected", lambda *args, **settings: ())
    law = laws.law_p()
    mutate(monkeypatch, msm_module, msm_module, "cell_terms", [M6])
    monkeypatch.setattr(module, "cell_terms", msm_module.cell_terms)
    assert _curve_gap(law) > 1e-3


# ------------------------------------------------------------- B6, B7, weight and reference


def test_m7_a_cell_specific_weight_moves_the_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    """``w`` on the level's cell and one on the reference cell: ``b = P_n phi (w Q_a - Q_r)``."""
    from dataclasses import replace

    read = module._read_node

    def different_weights(
        node: Any, data: Any, rows: Any, fit: Any, phi: Any, weight: Any, *args: Any, **kwargs: Any
    ) -> Any:
        result = read(node, data, rows, fit, phi, weight, *args, **kwargs)
        raw = module._slot_values(node, fit)[0].raw
        reference = raw[:, module._level_index(node, node.reference)]
        # Replace w Q_r by Q_r in the moment of every level.
        change = phi.T @ (data.weights[rows] * (weight - 1) * reference) / data.n
        return replace(result, beta=result.beta + np.linalg.solve(result.gram, change)[:, None])

    monkeypatch.setattr(module, "_read_node", different_weights)
    law = laws.law_p()
    assert abs(reported(fit(law), 2)[0] - truth(law, 2)[0]) > 0.01


def test_b6_the_weight_moves_the_projection_only_off_the_span() -> None:
    """Property 1: on S the blip is in the span, so no weight moves it; on P one does."""
    linear = laws.law_s()
    np.testing.assert_allclose(
        reported(fit(linear), 2), reported(fit(linear, weighted=False), 2), rtol=0, atol=EXACT
    )
    law = laws.law_p()
    gap = reported(fit(law), 2) - reported(fit(law, weighted=False), 2)
    assert np.max(np.abs(gap)) > 0.01


def test_m8_later_nodes_off_their_reference_move_the_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regimens refuse a natural node, so the control sets the later nodes to the other level."""
    mutate(
        monkeypatch,
        module,
        module.BlipProjection,
        "_node_estimator",
        [("later = references[node.time :]", "later = [1.0 - r for r in references[node.time :]]")],
    )
    law = laws.law_p()
    assert np.max(np.abs(reported(fit(law), 2) - truth(law, 2))) > 1e-3


def test_m8b_the_wrong_default_reference_moves_both_level_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mutate(
        monkeypatch,
        module,
        module,
        "_resolve_references",
        [("treatment_levels[time - 1][0] if", "treatment_levels[time - 1][-1] if")],
    )
    law = laws.law_k()
    result = fit(law)
    gap = np.abs(result.coefficients[1] - np.asarray(laws.projection(law, 2)).real)
    assert np.all(np.max(gap, axis=0) > 1e-3)


def test_m8c_a_declared_reference_is_the_fit_of_the_recoded_data() -> None:
    """``reference={2: 1.0}`` on K equals the fit of K with levels 0 and 1 of ``A2`` swapped."""
    law = laws.law_k()
    declared = fit(law, reference={2: 1.0})
    table = laws.frame(law)
    swapped = table["A2"].map({0.0: 1.0, 1.0: 0.0, 2.0: 2.0})
    table = table.assign(A2=swapped)
    estimator = BlipProjection(
        [1, 2],
        features=laws.frame_features(law),
        weights=_weight(law),
        weights_kind="known",
        outcome_learner=OUTCOME,
        treatment_learner=TREATMENT,
        censoring_learner=TREATMENT,
        n_folds=1,
        simultaneous=False,
        tol=1e-12,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recoded = estimator.fit(table, weights="p", **laws.fit_columns(law))
    # The recoded fit's level 1.0 is the original level 0.0; level 2.0 keeps its name.
    np.testing.assert_allclose(
        declared.coefficients[1], recoded.coefficients[1], rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(declared.coefficients[0], recoded.coefficients[0], atol=1e-12)


# ---------------------------------------------------------------- B9, the shipped reduction


def _shipped_node_one(law: laws.Law, copies: int) -> Any:
    """``LTMLE({c: (c, r, r)}, msm=MSM(<the node-1 design>))`` on the same rows and split."""
    table = laws.frame(law, copies=copies)
    phi = np.column_stack([np.ones(len(table)), table["W"].to_numpy()])
    weight = 1.0 + 0.5 * table["W"].to_numpy()
    designs = {"0.0": np.hstack([phi, 0.0 * phi]), "1.0": np.hstack([phi, phi])}
    estimator = LTMLE(
        {"0.0": [0.0, 0.0, 0.0], "1.0": [1.0, 0.0, 0.0]},
        msm=MSM(
            design=lambda label, horizon, frame: designs[label],
            terms=("reference:intercept", "reference:W", "1.0:intercept", "1.0:W"),
            weights=lambda label, horizon, frame: weight,
            design_kind="known",
            weights_kind="known",
        ),
        outcome_learner=OUTCOME,
        treatment_learner=TREATMENT,
        censoring_learner=TREATMENT,
        n_folds=copies,
        tol=1e-12,
        simultaneous=False,
    )
    if copies > 1:
        estimator._frozen_folds = (Folds(table["fold"].to_numpy(), copies),)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(table, weights="p", **laws.fit_columns(law))


@pytest.mark.parametrize("copies", [1, 5])
def test_b9_node_one_is_the_shipped_working_model_fit(copies: int) -> None:
    law = laws.law_p()
    result = fit(law, copies=copies)
    shipped = _shipped_node_one(law, copies)
    for feature in ("intercept", "W"):
        mine = result[f"blip_projection[A1:1.0:{feature}]"]
        theirs = shipped.estimates[f"msm_regimen[1.0:{feature}]"]
        np.testing.assert_allclose(mine.psi, theirs.psi, rtol=1e-10, atol=1e-12)
        assert mine.bound_ratio == theirs.bound_ratio == 1.0
        assert mine.omission_error == theirs.omission_error == 0.0
        np.testing.assert_allclose(
            mine.first_order_curve, theirs.first_order_curve, atol=1e-11, rtol=1e-9
        )
        np.testing.assert_allclose(
            mine.influence_curve, theirs.influence_curve, rtol=1e-10, atol=1e-12
        )


# ------------------------------------------------------------ B10, the structural comparison


@pytest.mark.parametrize("weighted", [False, True])
def test_b10_on_s_every_node_equals_the_structural_coefficients(weighted: bool) -> None:
    law = laws.law_s()
    mine = fit(law, weighted=weighted)
    structural = StructuralNestedMean(
        blip_features=laws.frame_features(law),
        outcome_learner=GLM(interactions=8, tol=1e-13),
        treatment_learner=TREATMENT,
        n_folds=1,
        simultaneous=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = structural.fit(
            laws.frame(law),
            outcome="Y",
            treatment=law.treatments,
            baseline=law.baseline,
            time_varying=law.time_varying,
            weights="p",
            family="gaussian",
        )
    for name, estimate in mine.items():
        other = name.replace("blip_projection[", "blip[")
        np.testing.assert_allclose(estimate.psi, theirs[other].psi, rtol=0, atol=EXACT)


def _structural_p0() -> Any:
    law = laws.law_p0()
    structural = StructuralNestedMean(
        blip_features=laws.frame_features(law),
        outcome_learner=GLM(interactions=8, tol=1e-13),
        treatment_learner=TREATMENT,
        n_folds=1,
        simultaneous=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return structural.fit(
            laws.frame(law),
            outcome="Y",
            treatment=law.treatments,
            baseline=law.baseline,
            time_varying=law.time_varying,
            weights="p",
            family="gaussian",
        )


def test_b10_on_p0_the_two_fits_differ_by_the_closed_form_at_every_node() -> None:
    """Off the span, each node's gap is the projection less the g-estimation limit."""
    law = laws.law_p0()
    limits = laws.structural_limit(law)
    np.testing.assert_allclose(
        limits[law.n_nodes], laws.structural_last_node(law), rtol=0, atol=EXACT
    )
    theirs = _structural_p0()
    mine = fit(law)
    for node in law.features:
        snm = np.asarray(
            [theirs[f"blip[A{node}:1.0:{feature}]"].psi for feature in law.features[node]]
        )
        limit = limits[node].ravel(order="F")
        np.testing.assert_allclose(snm, limit, rtol=0, atol=EXACT)
        gap = reported(mine, node) - snm
        np.testing.assert_allclose(gap, truth(law, node) - limit, rtol=0, atol=EXACT)
        assert np.max(np.abs(gap)) > 1e-3, (node, gap)

    # Before the last node the limit is not a weighted summary of that node's blip: the
    # g(1 - g)-weighted projection misses the error the later misspecified models carry back.
    def treatment_weight(history: Any) -> float:
        g = laws.treatment_probability(law, 1, history)
        return g * (1.0 - g)

    weighted = np.asarray(laws.projection(law, 1, weight=treatment_weight)).real
    assert np.max(np.abs(limits[1] - weighted)) > 0.1


def test_b10_at_the_last_node_of_p0_the_structural_limit_is_a_projection() -> None:
    """At the last node g-estimation is the projection with weight ``g(1 - g)``."""
    law = laws.law_p0()
    limit = laws.structural_last_node(law).ravel(order="F")
    theirs = _structural_p0()
    snm = np.asarray([theirs["blip[A3:1.0:intercept]"].psi, theirs["blip[A3:1.0:L3]"].psi])
    np.testing.assert_allclose(snm, limit, rtol=0, atol=EXACT)

    def known(time: int, frame: Any) -> np.ndarray:
        rows = frame.to_dict("records")
        g = np.asarray([laws.treatment_probability(law, time, row) for row in rows])
        return g * (1.0 - g)

    mine = fit(law, weights=known, weights_kind="known")
    np.testing.assert_allclose(reported(mine, 3), limit, rtol=0, atol=EXACT)
    # Elsewhere the two differ: the projection at w = 1 + 0.5 W is not the structural limit.
    assert np.max(np.abs(reported(fit(law), 3) - limit)) > 1e-3


# ------------------------------------------------------------ B11, the post-node remainder


@pytest.mark.parametrize(
    ("outcome", "treatment"),
    [(MAIN_OUTCOME, TREATMENT), (OUTCOME, MAIN_TREATMENT)],
    ids=["wrong outcome", "wrong treatment"],
)
def test_b11_one_right_nuisance_is_enough_after_the_node(outcome: Any, treatment: Any) -> None:
    law = laws.law_p()
    result = fit(law, outcome_learner=outcome, treatment_learner=treatment)
    for node in law.features:
        np.testing.assert_allclose(reported(result, node), truth(law, node), rtol=0, atol=EXACT)


def test_b11_both_wrong_misses_the_truth() -> None:
    """The witness that the two right-nuisance cells above are not trivially exact."""
    law = laws.law_p()
    result = fit(law, outcome_learner=MAIN_OUTCOME, treatment_learner=MAIN_TREATMENT)
    assert np.max(np.abs(reported(result, 2) - truth(law, 2))) > 1e-4


# ---------------------------------------------------------------------- B20, the weight frame


def test_b20_the_weight_reads_the_history_and_no_later_treatment() -> None:
    law = laws.law_p()
    seen: dict[int, list[str]] = {}

    def weight(time: int, frame: Any) -> np.ndarray:
        seen[time] = list(frame.columns)
        column = "A1" if time == 2 else "W"
        return 1.0 + 0.5 * frame[column].to_numpy(dtype=float)

    result = fit(law, weights=weight, weights_kind="known")
    for time, names in seen.items():
        later = law.treatments[time - 1 :]
        assert not set(names) & set(later), (time, names)
    assert "A1" in seen[2]
    by_history = laws.Law(
        law.name,
        law.variables,
        law.outcome,
        law.features,
        weight=lambda h: 1.0 + 0.5 * h.get("A1", h["W"]),
    )
    for node in law.features:
        np.testing.assert_allclose(
            reported(result, node), truth(by_history, node), rtol=0, atol=EXACT
        )
