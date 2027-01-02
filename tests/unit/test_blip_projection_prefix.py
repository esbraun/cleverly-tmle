"""The pre-node stage of the blip projection on exact laws (X99 B8, B11 pre-node, B18, B19).

Law Q censors at node 1, so nodes 2 and 3 project over the law of their history with that
censoring prevented, and the pre-node stage (``cleverly.longitudinal._prefix``) estimates the
means of ``F = (w phi gamma, vech(w phi phi'))`` under it.  Law Mk4 is Markov of order one
with censoring at nodes 1 to 3, and its declared node-4 feature ``L1`` sits outside the
order-one window.  Each mutation's gap is computed by :mod:`tests.discrete_law_blip`, which
reads nothing from :mod:`cleverly`, and asserted against its floor before the mutation's own
test runs; a missed floor redesigns the law, not the test.
"""

from __future__ import annotations

import warnings
from functools import cache
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator, clone

from cleverly.learners import GLM
from cleverly.longitudinal import BlipProjection, BlipProjectionResult, LongitudinalData
from cleverly.longitudinal import _prefix as prefix_module
from cleverly.longitudinal import blip as module

from .. import discrete_law_blip as laws
from ._source_mutation import mutate
from .test_blip_projection_exact import (
    CURVE,
    EXACT,
    OUTCOME,
    TREATMENT,
    _weight,
    curves,
    fit,
    reported,
    truth,
)

# These checks read the first-order curve.
pytestmark = pytest.mark.usefixtures("first_order_projections")

#: The floor every mutation's gap must clear before its test means anything.
FLOOR = 1e-3
#: The reductions of B8: equal in algebra, not in floating point.
REDUCTION_TOL = {"rtol": 1e-10, "atol": 1e-12}
#: A main-terms linear regression: wrong for every stage-B target of Q.
LINEAR = GLM(family="gaussian", tol=1e-13)
#: A main-terms logistic regression.
LOGISTIC = GLM(family="binomial", tol=1e-13)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return np.log(p / (1.0 - p))


def _expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class _DropLast(BaseEstimator):
    """A learner that reads every column but the last: a mechanism blind to ``A_s``.

    The censoring design at node ``s`` ends with the node's own treatment block, so this is
    the retention model without :math:`A_s`, which every censoring law here reads.
    """

    def __init__(self, base: Any = None) -> None:
        self.base = base

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _DropLast:
        self.model_ = clone(self.base).fit(np.asarray(X)[:, :-1], y, sample_weight=sample_weight)
        self.classes_ = getattr(self.model_, "classes_", None)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(np.asarray(X)[:, :-1]))

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(np.asarray(X)[:, :-1]))


class _ByWidth(BaseEstimator):
    """``narrow`` on a design of at most ``width`` columns, ``wide`` on every other.

    The stage-B regression at node 1 of Q reads ``(W, A1)``, two columns, and every stage-A
    regression of the node-2 and node-3 sub-panels reads more, so this changes the stage-B
    initial at node 1 and nothing else those nodes read.
    """

    def __init__(self, narrow: Any = None, wide: Any = None, width: int = 2) -> None:
        self.narrow = narrow
        self.wide = wide
        self.width = width

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _ByWidth:
        chosen = self.narrow if np.asarray(X).shape[1] <= self.width else self.wide
        self.model_ = clone(chosen).fit(X, y, sample_weight=sample_weight)
        self.classes_ = getattr(self.model_, "classes_", None)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(X))

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(X))


class _Perturbed(BaseEstimator):
    """A saturated fit moved on the logit by ``delta * (offset + X[:, column])``.

    Only on a design of exactly ``width`` columns; every other design is fitted as is.
    """

    def __init__(
        self,
        base: Any = None,
        delta: float = 0.0,
        column: int = 0,
        offset: float = 0.0,
        width: int = 2,
    ) -> None:
        self.base = base
        self.delta = delta
        self.column = column
        self.offset = offset
        self.width = width

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _Perturbed:
        self.model_ = clone(self.base).fit(X, y, sample_weight=sample_weight)
        self.classes_ = getattr(self.model_, "classes_", None)
        return self

    def _moved(self, X: Any, mean: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.shape[1] != self.width:
            return mean
        return _expit(_logit(mean) + self.delta * (self.offset + X[:, self.column]))

    def predict(self, X: Any) -> np.ndarray:
        return self._moved(X, np.asarray(self.model_.predict(X), dtype=float))

    def predict_proba(self, X: Any) -> np.ndarray:
        mean = self._moved(X, np.asarray(self.model_.predict_proba(X), dtype=float)[:, 1])
        return np.column_stack([1.0 - mean, mean])


class _ShiftedW(BaseEstimator):
    """A saturated outcome fit moved on the logit by ``shift + slope * W`` on wide designs.

    The node-3 outcome design of every sub-panel of Q has five columns and starts with ``W``,
    and every earlier regression reads fewer, so this is the node-3 initial of M14: off
    along a direction that no feature of node 2 spans.
    """

    def __init__(self, shift: float = 0.3, slope: float = 0.4, width: int = 3) -> None:
        self.shift = shift
        self.slope = slope
        self.width = width

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _ShiftedW:
        self.model_ = clone(OUTCOME).fit(X, y, sample_weight=sample_weight)
        self.classes_ = getattr(self.model_, "classes_", None)
        return self

    def _moved(self, X: Any, mean: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.shape[1] < self.width:
            return mean
        return _expit(_logit(mean) + self.shift + self.slope * X[:, 0])

    def predict(self, X: Any) -> np.ndarray:
        return self._moved(X, np.asarray(self.model_.predict(X), dtype=float))

    def predict_proba(self, X: Any) -> np.ndarray:
        mean = self._moved(X, np.asarray(self.model_.predict_proba(X), dtype=float)[:, 1])
        return np.column_stack([1.0 - mean, mean])


@cache
def _q_eif(node: int) -> np.ndarray:
    return laws.eif(laws.law_q(), node)


def _q_gap(result: BlipProjectionResult, node: int) -> np.ndarray:
    law = laws.law_q()
    return reported(result, node) - truth(law, node)


# --------------------------------------------------------- B1, B2 with a pre-node stage


@pytest.mark.parametrize("copies", [1, 5])
def test_b1_on_q_every_node_is_the_projection_over_the_prevented_law(copies: int) -> None:
    law = laws.law_q()
    result = fit(law, copies=copies)
    assert result.prefix_fits[0] is None
    assert all(stage is not None for stage in result.prefix_fits[1:])
    for node in law.features:
        np.testing.assert_allclose(reported(result, node), truth(law, node), rtol=0, atol=EXACT)
    key = result.config.support_key
    assert key is not None and dict(key.options)["pre_node_censoring"] is True


def test_b2_on_q_the_curve_is_the_derivative_of_the_functional() -> None:
    law = laws.law_q()
    result = fit(law)
    for node in law.features:
        np.testing.assert_allclose(curves(result, node), _q_eif(node), rtol=0, atol=CURVE)
    for stage in result.prefix_fits[1:]:
        assert stage is not None
        assert np.all(stage.clipped_shares == 0.0)
        assert all(node is not None and node.converged for node in stage.nodes)


# ------------------------------------------------------------------- B8, the pre-node terms


def test_m9_complete_case_is_the_projection_over_the_observed_histories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage B replaced by the sub-panel means, with no inverse retention: law Q's bias."""
    law = laws.law_q()
    complete = laws.complete_case_projection(law, 2).ravel(order="F")
    gap = complete - truth(law, 2)
    assert np.max(np.abs(gap)) >= FLOOR, gap
    monkeypatch.setattr(module, "_censored_before", lambda data, time: False)
    result = fit(law)
    assert result.prefix_fits == (None, None, None)
    np.testing.assert_allclose(reported(result, 2), complete, rtol=0, atol=EXACT)


def test_m10_dropping_the_pre_node_curve_breaks_the_curve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mutate(
        monkeypatch,
        module,
        module,
        "_read_node",
        [
            (
                "pre = stage.curve[:, l * p : (l + 1) * p] - spread @ beta",
                "pre = 0.0 * spread @ beta",
            )
        ],
    )
    assert float(np.max(np.abs(curves(fit(laws.law_q()), 2) - _q_eif(2)))) > FLOOR


def test_m11_the_retention_one_node_early_breaks_the_curve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mutate(
        monkeypatch,
        prefix_module,
        prefix_module,
        "target_prefix",
        [
            (
                "curve = curve + residual / retention.through(node)[:, None]",
                "curve = curve + residual / retention.through(node - 1)[:, None]",
            )
        ],
    )
    monkeypatch.setattr(module, "target_prefix", prefix_module.target_prefix)
    assert float(np.max(np.abs(curves(fit(laws.law_q()), 2) - _q_eif(2)))) > FLOOR


def test_b8_without_censoring_before_the_node_stage_b_is_the_sample_mean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On P nobody is censored before node 2: stage B run anyway returns the skipped path."""
    law = laws.law_p()
    skipped = fit(law)
    monkeypatch.setattr(BlipProjection, "_prefix_always", True)
    run = fit(law)
    assert skipped.prefix_fits[1] is None and run.prefix_fits[1] is not None
    for name, estimate in skipped.items():
        np.testing.assert_allclose(run[name].psi, estimate.psi, rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            run[name].influence_curve, estimate.influence_curve, rtol=0, atol=1e-10
        )
    shipped = run._node_fits[run._node(2)].estimates
    for feature in law.features[2]:
        mine = run[f"blip_projection[A2:1.0:{feature}]"]
        theirs = shipped[f"msm_regimen[1.0:{feature}]"]
        np.testing.assert_allclose(mine.influence_curve, theirs.influence_curve, **REDUCTION_TOL)


# ----------------------------------------------------- B11, the pre-node remainder branches


#: Branch (i): the node-1 retention without ``A1``, saturated stage-B regressions.  The node-1
#: censoring design ``(W, A1)`` is the only two-column one.
WRONG_RETENTION = _ByWidth(narrow=_DropLast(LOGISTIC), wide=TREATMENT, width=2)
#: Branch (ii): main-terms linear stage-B regressions at node 1, the retention right.
WRONG_REGRESSIONS = _ByWidth(narrow=LINEAR, wide=OUTCOME, width=2)


def test_b11_a_wrong_retention_with_right_regressions_is_exact() -> None:
    law = laws.law_q()
    result = fit(law, censoring_learner=WRONG_RETENTION)
    moved = result.retention.factors[:, 0] - laws.true_retention(law, 1)
    assert np.nanmax(np.abs(moved)) > 0.05, "the retention is not wrong"
    for node in law.features:
        np.testing.assert_allclose(reported(result, node), truth(law, node), rtol=0, atol=EXACT)


def _mean_curve(result: BlipProjectionResult) -> float:
    """The largest :math:`|P_n \\mathrm{IC}|` over the coefficients."""
    return max(abs(float(np.mean(e.influence_curve))) for e in result.values())


def _stage_b_solved(result: BlipProjectionResult) -> None:
    """Every stage-B fluctuation converged with every score under the fit's ``tol``."""
    tol = result.estimator.tol
    for stage in result.prefix_fits:
        if stage is None:
            continue
        for node in stage.nodes:
            assert node is not None and node.converged
            assert float(np.max(np.abs(node.score))) < tol


def test_b11_wrong_regressions_with_the_right_retention_are_exact() -> None:
    law = laws.law_q()
    result = fit(law, pseudo_learner=WRONG_REGRESSIONS)
    stage = result.prefix_fits[1]
    assert stage is not None
    # The main-terms initials leave the data range in some components, which the clip reads.
    assert np.any(stage.clipped_shares > 0.0)
    for node in law.features:
        np.testing.assert_allclose(reported(result, node), truth(law, node), rtol=0, atol=EXACT)
    # The witness of the stage-B curve at a nonzero fluctuation: the curve has mean zero.
    assert max(float(np.max(np.abs(n.epsilon))) for n in stage.nodes if n is not None) > 1e-3
    _stage_b_solved(result)
    assert _mean_curve(result) < 1e-10


@pytest.mark.parametrize(
    "edit",
    [
        (
            "upper_values - targeted_nodes[node - 1], 0.0)",
            "upper_values - initial[node - 1], 0.0)",
        ),
        ("curve = first - means", "curve = initial[0] - means"),
    ],
    ids=["residual on the initial", "first term on the initial"],
)
def test_the_stage_b_curve_on_the_untargeted_values_has_a_nonzero_mean(
    monkeypatch: pytest.MonkeyPatch, edit: tuple[str, str]
) -> None:
    """Branch (ii)'s fluctuation is not zero, so a curve read off the initial fits misses."""
    mutate(monkeypatch, prefix_module, prefix_module, "target_prefix", [edit])
    monkeypatch.setattr(module, "target_prefix", prefix_module.target_prefix)
    assert _mean_curve(fit(laws.law_q(), pseudo_learner=WRONG_REGRESSIONS)) > FLOOR


def test_the_unpadded_clip_breaks_branch_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Q's node-2 components with a mean at an end of their range: an unpadded clip moves them."""
    law = laws.law_q()
    wrong = {1: laws.logistic_retention(law, 1, ["W"])}
    regressions = {1: laws.saturated(law, laws.stage_columns(law, 1))}
    padded = laws.prefix_stage(law, 2, regressions=regressions, factors=wrong)
    unpadded = laws.prefix_stage(law, 2, regressions=regressions, factors=wrong, padding=0.0)
    beta = np.asarray(laws.projection(law, 2)).real
    np.testing.assert_allclose(padded.beta, beta, rtol=0, atol=EXACT)
    assert np.max(np.abs(unpadded.beta - beta)) > 1e-5
    mutate(
        monkeypatch,
        prefix_module,
        prefix_module,
        "padded_range",
        [
            (
                "return lower - 10.0 * delta * width, upper + 10.0 * delta * width",
                "return lower, upper",
            )
        ],
    )
    # Unpadded, a scaled target reaches 0 or 1 exactly, where a logistic cell mean has no
    # maximum-likelihood fit; the linear cell mean is the same regression.
    result = fit(
        law,
        censoring_learner=WRONG_RETENTION,
        pseudo_learner=GLM(family="gaussian", interactions=8, tol=1e-13),
    )
    np.testing.assert_allclose(
        reported(result, 2) - truth(law, 2), (unpadded.beta - beta).ravel(), rtol=0, atol=EXACT
    )


def test_b11_with_all_wrong_the_error_is_the_closed_form_remainder() -> None:
    r"""The retention, the stage-B regressions and stage A's outcome fit all wrong.

    Stage A's mechanisms are right, so :math:`\mathcal R_{\mathrm{post}} = 0`, and with one
    earlier node the means of :math:`F` miss :math:`E^\ast[F_0]` by exactly

    .. math::

        \mathcal R_{\mathrm{pre}} + \mathcal R_\times
        = E\big[(\pi_0/\hat\pi - 1)(R_0(F_n) - R^*_1)\big]
        + E^\ast\big[(\pi_0/\hat\pi - 1)\,w\varphi(\gamma_0 - \gamma^*_n)\big],

    the second on the :math:`b` block only, where :math:`R_0(F_n)` is the law's regression
    of the fit's own :math:`F_n`.  Then :math:`\hat\beta - \beta_0 =
    M_n^{-1}(\Delta b - \Delta M \beta_0)` exactly.  Every term is a product of two misses, so
    halving every perturbation divides the error by about four.
    """
    law = laws.law_q()
    probs = laws.probabilities(law)
    observed = laws.observed_through(law, 1)
    pi0 = laws.true_retention(law, 1)
    exact = laws.blip_targets(law, 2)
    regression = laws.saturated(law, laws.stage_columns(law, 1))
    p = len(law.features[2])
    beta0 = np.asarray(laws.projection(law, 2)).real
    prevented = laws.prefix_stage(law, 2, regressions={1: regression}, factors={1: pi0}).means

    def run(delta: float) -> tuple[np.ndarray, np.ndarray]:
        result = fit(
            law,
            censoring_learner=_Perturbed(TREATMENT, delta=delta, offset=1.0, column=0),
            pseudo_learner=_Perturbed(OUTCOME, delta=delta, offset=-0.5, column=1),
            outcome_learner=_ShiftedW(shift=1.5 * delta, slope=2.0 * delta),
        )
        stage = result.prefix_fits[1]
        assert stage is not None and result.retention is not None
        ratio = pi0 / result.retention.factors[:, 0]
        target = stage.target
        right = regression(np.where(observed[:, None], target, 0.0), observed)
        # Over every unit at risk at node 1, observed after it or not.
        pre = probs @ ((ratio - 1.0)[:, None] * (right - stage.targeted[0]))
        miss = np.where(observed[:, None], exact - target, 0.0)[:, :p]
        cross = (np.where(observed, probs / pi0 * (ratio - 1.0), 0.0)) @ miss
        assert np.max(np.abs(pre)) > 1e-5 and np.max(np.abs(cross)) > 1e-5
        remainder = pre.copy()
        remainder[:p] += cross
        np.testing.assert_allclose(stage.means - prevented, remainder, rtol=0, atol=1e-9)
        gram = laws._vech_matrix(stage.means[p:], p)
        moved = laws._vech_matrix(remainder[p:], p)
        closed = np.linalg.solve(gram, remainder[:p, None] - moved @ beta0)
        error = reported(result, 2) - beta0.ravel()
        np.testing.assert_allclose(error, closed.ravel(), rtol=0, atol=1e-9)
        return stage.means - prevented, error

    means_first, beta_first = run(0.2)
    means_second, beta_second = run(0.1)
    worst = int(np.argmax(np.abs(beta_first)))
    assert abs(beta_first[worst]) > 1e-4
    assert 3.7 <= beta_first[worst] / beta_second[worst] <= 4.3, (beta_first, beta_second)
    largest = int(np.argmax(np.abs(means_first)))
    assert abs(means_first[largest]) > 1e-4
    ratio = means_first[largest] / means_second[largest]
    assert 3.7 <= ratio <= 4.3, (means_first, means_second)


# ------------------------------------------------------- M14, M15: the loss weights


def test_m14_the_law_gap_clears_its_floor() -> None:
    right, wrong = laws.m14_gap(laws.law_q(), 2)
    np.testing.assert_allclose(right, 0.0, atol=1e-11)
    assert np.max(np.abs(wrong)) >= FLOOR, wrong
    # A constant shift is removed by the intercept, whatever the loss weight.
    _, constant = laws.m14_gap(laws.law_q(), 2, slope=0.0)
    np.testing.assert_allclose(constant, 0.0, atol=1e-11)


def _shifted_q() -> BlipProjectionResult:
    return fit(laws.law_q(), outcome_learner=_ShiftedW(), pseudo_learner=OUTCOME)


def test_m14_the_kappa_weighted_stage_a_is_exact_under_a_wrong_initial() -> None:
    law = laws.law_q()
    result = _shifted_q()
    (msm_fit,) = result._node_fits[result._node(2)].msm_fits
    assert max(float(np.max(np.abs(step.epsilon))) for step in msm_fit.nodes) > 1e-3
    for node in law.features:
        np.testing.assert_allclose(reported(result, node), truth(law, node), rtol=0, atol=EXACT)
    _stage_b_solved(result)
    assert _mean_curve(result) < 1e-10


def test_m14_stage_a_without_kappa_misses_by_the_law_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, wrong = laws.m14_gap(laws.law_q(), 2)
    assert np.max(np.abs(wrong)) >= FLOOR, wrong
    mutate(
        monkeypatch,
        module,
        module.BlipProjection,
        "fit",
        [
            (
                "prepared, node, references, phi, weight * kappa, folds, fit_seed, q_bounds",
                "prepared, node, references, phi, weight, folds, fit_seed, q_bounds",
            )
        ],
    )
    np.testing.assert_allclose(_q_gap(_shifted_q(), 2), wrong.ravel(), rtol=0, atol=1e-8)


def test_m15_the_law_gap_clears_its_floor() -> None:
    law = laws.law_q()
    regressions = {1: laws.linear(law, laws.stage_columns(law, 1))}
    factors = {1: laws.true_retention(law, 1)}
    beta = np.asarray(laws.projection(law, 2)).real
    right = laws.prefix_stage(law, 2, regressions=regressions, factors=factors)
    wrong = laws.prefix_stage(law, 2, regressions=regressions, factors=factors, previous=True)
    np.testing.assert_allclose(right.beta, beta, rtol=0, atol=EXACT)
    assert np.max(np.abs(wrong.beta - beta)) >= FLOOR


def test_m15_stage_b_weighted_one_node_early_misses_by_the_law_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    law = laws.law_q()
    regressions = {1: laws.linear(law, laws.stage_columns(law, 1))}
    factors = {1: laws.true_retention(law, 1)}
    beta = np.asarray(laws.projection(law, 2)).real
    wrong = laws.prefix_stage(law, 2, regressions=regressions, factors=factors, previous=True)
    assert np.max(np.abs(wrong.beta - beta)) >= FLOOR
    mutate(
        monkeypatch,
        prefix_module,
        prefix_module,
        "target_prefix",
        [
            (
                "loss = np.where(observed, weights / retention.through(node), 0.0)",
                "loss = np.where(observed, weights / retention.through(node - 1), 0.0)",
            )
        ],
    )
    monkeypatch.setattr(module, "target_prefix", prefix_module.target_prefix)
    result = fit(law, pseudo_learner=WRONG_REGRESSIONS)
    np.testing.assert_allclose(_q_gap(result, 2), (wrong.beta - beta).ravel(), rtol=0, atol=1e-8)


# ---------------------------------------------- B18, the sub-panel weight normalisation


def _tilt(law: laws.Law) -> np.ndarray:
    return np.asarray(
        [1.0 + 0.8 * path["W"] + 0.4 * path.get("L2", 0.0) for path, _ in law.support]
    )


def test_b18_under_observation_weights_the_curve_is_the_derivative() -> None:
    law = laws.law_q()
    observation = _tilt(law)
    tilted = laws.tilted(law, observation)
    result = fit(law, observation=observation)
    for node in law.features:
        np.testing.assert_allclose(
            reported(result, node), truth(law, node, probs=tilted), rtol=0, atol=EXACT
        )
        np.testing.assert_allclose(
            curves(result, node), laws.eif(law, node, base=tilted), rtol=0, atol=CURVE
        )


def test_m13_the_stage_a_curve_scaled_to_the_sub_panel_breaks_the_curve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "_corrected", lambda *args, **settings: ())
    law = laws.law_q()
    mutate(
        monkeypatch,
        module,
        module,
        "_read_node",
        [
            (
                "post[rows] = phi * (weight * kappa * difference)[:, None]",
                "post[rows] = phi * (weight * kappa * difference)[:, None] * rows.sum() / n",
            )
        ],
    )
    observation = _tilt(law)
    tilted = laws.tilted(law, observation)
    result = fit(law, observation=observation)
    gap = np.max(np.abs(curves(result, 2) - laws.eif(law, 2, base=tilted)))
    assert gap > FLOOR


def test_m13_the_sub_panel_weights_in_the_post_node_curve_break_the_curve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The likelier slip: the sub-panel's renormalised weights read in place of the panel's."""
    monkeypatch.setattr(module, "_corrected", lambda *args, **settings: ())
    law = laws.law_q()
    mutate(
        monkeypatch,
        module,
        module,
        "_read_node",
        [
            (
                "post[rows] = phi * (weight * kappa * difference)[:, None]",
                "post[rows] = phi * (weight * kappa * difference * np.asarray(fit.data.weights)"
                " / observation[rows])[:, None]",
            )
        ],
    )
    observation = _tilt(law)
    tilted = laws.tilted(law, observation)
    result = fit(law, observation=observation)
    gap = np.max(np.abs(curves(result, 2) - laws.eif(law, 2, base=tilted)))
    assert gap > FLOOR


# ------------------------------------------------ B19, the unwindowed stage B under Markov


class _CellMeans(BaseEstimator):
    """The weighted mean of the target in each cell of the design's rows: saturated, exactly.

    Mk4's designs reach eight binary columns, where a saturated GLM's Newton iteration stops
    short of machine precision; a cell mean is the same fit without the iteration.  A cell
    the fit never saw predicts the overall mean.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _CellMeans:
        rows = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float).reshape(-1)
        weights = np.ones_like(target) if sample_weight is None else np.asarray(sample_weight)
        cells, index = np.unique(rows, axis=0, return_inverse=True)
        index = np.asarray(index).reshape(-1)
        totals = np.bincount(index, weights=weights * target, minlength=len(cells))
        masses = np.bincount(index, weights=weights, minlength=len(cells))
        self.cells_ = {
            tuple(cell): t / m for cell, t, m in zip(cells, totals, masses, strict=True) if m > 0
        }
        self.mean_ = float(np.sum(weights * target) / np.sum(weights))
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict(self, X: Any) -> np.ndarray:
        rows = np.asarray(X, dtype=float)
        return np.asarray([self.cells_.get(tuple(row), self.mean_) for row in rows])

    def predict_proba(self, X: Any) -> np.ndarray:
        p = self.predict(X)
        return np.column_stack([1.0 - p, p])


#: Saturated learners for Mk4.
MK4_OUTCOME = _CellMeans()
MK4_TREATMENT = _CellMeans()


def _mk4_fit(**settings: Any) -> BlipProjectionResult:
    """Mk4 at node 4 under ``markov_order=1``, exactly."""
    law = laws.law_mk4()
    options: dict[str, Any] = {
        "features": laws.frame_features(law),
        "weights": _weight(law),
        "weights_kind": "known",
        "outcome_learner": MK4_OUTCOME,
        "treatment_learner": MK4_TREATMENT,
        "censoring_learner": MK4_TREATMENT,
        "n_folds": 1,
        "simultaneous": False,
        "tol": 1e-12,
        **settings,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = LongitudinalData.from_frame(
            laws.frame(law), weights="p", **laws.fit_columns(law)
        ).with_markov_order(1)
        return BlipProjection([4], **options).fit(data)


#: The Mk4 tests share one worker, so its enumerated curve is computed once.
_MK4 = pytest.mark.xdist_group("blip_projection_mk4")


@cache
def _mk4_gaps() -> dict[str, Any]:
    return laws.mk4_gaps(laws.law_mk4())


@cache
def _mk4_eif() -> np.ndarray:
    return laws.eif(laws.law_mk4(), 4)


@_MK4
def test_b19_the_mk4_gaps_clear_their_floors() -> None:
    gaps = _mk4_gaps()
    for key in ("unwindowed, oracle pi", "windowed, oracle pi", "unwindowed, wrong pi"):
        np.testing.assert_allclose(gaps[key], 0.0, atol=EXACT)
    assert np.max(np.abs(gaps["windowed, wrong pi"])) >= FLOOR, gaps
    assert gaps["curve"] >= FLOOR, gaps


@_MK4
def test_b19_the_unwindowed_stage_b_is_exact_under_markov_order() -> None:
    law = laws.law_mk4()
    result = _mk4_fit()
    assert result.data.markov_order == 1
    np.testing.assert_allclose(reported(result, 4), truth(law, 4), rtol=0, atol=EXACT)
    np.testing.assert_allclose(curves(result, 4), _mk4_eif(), rtol=0, atol=CURVE)
    wrong = _mk4_fit(censoring_learner=_DropLast(LOGISTIC))
    np.testing.assert_allclose(reported(wrong, 4), truth(law, 4), rtol=0, atol=EXACT)


def _windowed(monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(
        monkeypatch,
        prefix_module,
        prefix_module,
        "_fold_regressions",
        [
            (
                "design = data.full_history_design(node, include_current=True)",
                "design = data.history_design(node, include_current=True)",
            )
        ],
    )


@_MK4
def test_m16_a_windowed_stage_b_breaks_the_curve_at_the_right_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    law = laws.law_mk4()
    _windowed(monkeypatch)
    result = _mk4_fit()
    # The point stays exact: stage B is doubly robust, and the retention is right.
    np.testing.assert_allclose(reported(result, 4), truth(law, 4), rtol=0, atol=EXACT)
    gap = float(np.max(np.abs(curves(result, 4) - _mk4_eif())))
    assert _mk4_gaps()["curve"] >= FLOOR
    np.testing.assert_allclose(gap, _mk4_gaps()["curve"], rtol=1e-8)


@_MK4
def test_m16_a_windowed_stage_b_misses_under_a_wrong_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    law = laws.law_mk4()
    assert np.max(np.abs(_mk4_gaps()["windowed, wrong pi"])) >= FLOOR
    _windowed(monkeypatch)
    result = _mk4_fit(censoring_learner=_DropLast(LOGISTIC))
    np.testing.assert_allclose(
        reported(result, 4) - truth(law, 4),
        np.ravel(_mk4_gaps()["windowed, wrong pi"]),
        rtol=0,
        atol=1e-8,
    )
