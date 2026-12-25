r"""The covariance between folds that a learned-rule estimate adds to its variance (X332).

With :math:`d_v` the rule learned without fold :math:`v` and :math:`d_{uv}` the one learned
without both folds, fold :math:`v` moves by :math:`T_{vu} = P_v\{D_v(d_v) - D_v(d_{uv})\}` when
fold :math:`u` leaves the learning, and the variance adds
:math:`\max(0, \sum_{u \ne v} \omega_v \omega_u T_{vu} T_{uv})`.

:func:`longhand` recomputes :math:`T` with loops from the fitted nuisances, so it shares no code
with the package. ``test_learned_rule_fold_pairs.py`` checks the rules themselves.
"""

from __future__ import annotations

import functools
import pickle
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.inference import make_estimate
from cleverly.inference.fold_covariance import (
    FoldTransfer,
    fold_covariance_matrix,
    fold_transfer,
)
from cleverly.interventions import LearnedRule, NaturalCourse, Static
from cleverly.interventions.learned import pair_rules
from tests.unit._learned_rule_support import COVARIATES, NAME, fit, law_frame, learned_tmle

pytestmark = pytest.mark.xdist_group("learned_rule_fold_covariance")

STACKED: dict[str, Any] = {"cv_evaluation": False}
REPORTS = {"fold_evaluated": {}, "stacked": STACKED}


def effect_frame(n: int = 303, seed: int = 4, *, outcome: str = "binary") -> pd.DataFrame:
    """Rows of a law without a treatment effect, where the fold rules move with the sample."""
    rng = np.random.default_rng(seed)
    w1 = rng.uniform(-1.0, 1.0, n)
    w2 = rng.binomial(1, 0.5, n).astype(float)
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.3 * w1))).astype(float)
    risk = 1.0 / (1.0 + np.exp(-0.2 - 0.5 * w1))
    y = rng.binomial(1, risk).astype(float)
    if outcome == "continuous":
        y = 3.0 + 7.0 * risk + rng.normal(size=n)
    weight = rng.uniform(0.5, 2.0, n)
    return pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Y": y, "weight": weight})


def rowwise(result: Any, repeat: int = 0) -> tuple[np.ndarray, ...]:
    """The curve pieces of one split: ``D_v(k)`` per arm, rule, pairs, folds and weights."""
    nuisance = result.repeats[repeat].nuisance
    data = result.data
    lower, upper = result.config.g_bounds
    g1 = np.clip(np.asarray(nuisance.propensity.arm(1.0), dtype=float), lower, upper)
    a, y = np.asarray(data.treatment), np.asarray(nuisance.scaler.scale(data.outcome))
    q = [np.asarray(nuisance.outcome.arms[arm], dtype=float) for arm in (0.0, 1.0)]
    g = [1.0 - g1, g1]
    blocks = np.column_stack([(a == k) / g[k] * (y - q[k]) + q[k] for k in (0, 1)])
    rule = np.argmax(np.asarray(nuisance.regimes.values[:, :, 0]), axis=1)
    pairs = pair_rules(nuisance)
    assert pairs is not None
    folds = np.asarray(nuisance.folds.assignment)
    return blocks * nuisance.scaler.range, rule, pairs, folds, np.asarray(data.weights)


def longhand(
    result: Any, *, equal: bool, stratum: int | None = None, repeat: int = 0
) -> np.ndarray:
    """``omega_v T_vu`` of the learned value, entry by entry."""
    blocks, rule, pairs, folds, weights = rowwise(result, repeat)
    n_folds = pairs.shape[1]
    read = np.ones(folds.size, dtype=bool)
    if stratum is not None:
        read = np.asarray(result.data.strata) == stratum
    out = np.zeros((n_folds, n_folds))
    total = weights[read].sum()
    for v in range(n_folds):
        rows = np.flatnonzero((folds == v) & read)
        mass = weights[rows].sum()
        for u in range(n_folds):
            if u == v:
                continue
            moved = sum(weights[i] * (blocks[i, rule[i]] - blocks[i, pairs[i, u]]) for i in rows)
            out[v, u] = moved / mass * (1.0 / n_folds if equal else mass / total)
    return out


def covariance(matrix: np.ndarray) -> float:
    """``C`` of a matrix of ``omega_v T_vu``, as a double loop over ordered pairs."""
    size = len(matrix)
    return sum(matrix[v, u] * matrix[u, v] for v in range(size) for u in range(size) if u != v)


@functools.cache
def fitted(report: str, outcome: str = "binary", weighted: bool = False) -> Any:
    """A fit with both kinds of comparator, whose folds hold 61, 61, 61, 60 and 60 rows."""
    frame = effect_frame(outcome=outcome)
    settings: dict[str, Any] = {
        "interventions": [Static(0.0, name="none"), Static(1.0, name="all")],
        "estimands": ("ey_learned_rule", "ey_known_regime", "ate_learned_rule"),
        **REPORTS[report],
    }
    if outcome == "continuous":
        settings["q_bounds"] = (0.0, 15.0)
        settings["outcome_learner"] = make_pipeline(
            PolynomialFeatures(2, interaction_only=True, include_bias=False), LinearRegression()
        )
    columns = {"outcome": "Y", "treatment": "A", "covariates": COVARIATES}
    if weighted:
        columns.update(weights="weight", weights_estimated=False)
    return learned_tmle(**settings).fit(frame, **columns).single()


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("outcome", ["binary", "continuous"])
@pytest.mark.parametrize("report", REPORTS)
def test_the_value_adds_the_term_computed_by_hand(
    report: str, outcome: str, weighted: bool
) -> None:
    result = fitted(report, outcome, weighted)
    value = result[NAME]
    expected = longhand(result, equal=report == "fold_evaluated")
    np.testing.assert_allclose(value.folds.transfers[0], expected, atol=1e-15)
    assert np.abs(expected).max() > 1e-4
    c = covariance(expected)
    assert value.folds.covariance == pytest.approx(c, rel=1e-12)
    curve = value.folds.influence_variance
    assert value.variance == pytest.approx(curve + max(0.0, c), rel=1e-12)
    assert value.std_error == pytest.approx(np.sqrt(curve + max(0.0, c)))
    if weighted and report == "stacked":
        # The fold masses are unequal, so the row counts give another matrix.
        assert not np.allclose(expected, longhand(result, equal=True), rtol=1e-4, atol=0.0)


def test_the_two_stored_reports_carry_their_own_fold_weights() -> None:
    result = fitted("fold_evaluated", weighted=True)
    detail = result.cv_targeting
    np.testing.assert_allclose(
        detail.pooled[NAME].folds.transfers[0], longhand(result, equal=False), atol=1e-15
    )
    np.testing.assert_allclose(
        detail.fold_evaluated[NAME].folds.transfers[0], longhand(result, equal=True), atol=1e-15
    )
    assert detail.variance[NAME] == result[NAME].variance


@pytest.mark.parametrize("report", REPORTS)
def test_a_contrast_carries_the_value_s_term_with_its_sign(report: str) -> None:
    result = fitted(report)
    value = result[NAME]
    for comparator in ("none", "all"):
        contrast = result[f"ate_learned_rule[learned rule vs {comparator}]"]
        np.testing.assert_allclose(contrast.folds.transfers[0], value.folds.transfers[0])
        assert contrast.folds.added == pytest.approx(value.folds.added)
        assert result[f"ey_known_regime[{comparator}]"].folds is None
        assert contrast.variance > contrast.folds.influence_variance
