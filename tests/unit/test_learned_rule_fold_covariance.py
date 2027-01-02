r"""The covariance between folds that a learned-rule estimate adds to its variance (X332).

With :math:`d_v` the rule learned without fold :math:`v` and :math:`d_{uv}` the one learned
without both folds, fold :math:`v` moves by :math:`T_{vu} = P_v\{D_v(d_v) - D_v(d_{uv})\}` when
fold :math:`u` leaves the learning, and the variance adds
:math:`\max(0, \sum_{u \ne v} \omega_v \omega_u T_{vu} T_{uv})`.

:func:`longhand` recomputes :math:`T` with loops from the fitted nuisances, so it shares no code
with the package. ``test_learned_rule_fold_pairs.py`` checks the rules themselves.
"""

from __future__ import annotations

import copy
import functools
import itertools
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly import load
from cleverly.exceptions import CapabilityError
from cleverly.inference import make_estimate, simultaneous_bands
from cleverly.inference.delta import Transform
from cleverly.inference.fold_covariance import (
    FoldTransfer,
    fold_covariance_matrix,
    fold_transfer,
)
from cleverly.inference.multiplier import median_bands, sidak_critical_value
from cleverly.inference.results import estimate_covariance, ratio_contrast, smooth_contrast
from cleverly.interventions import LearnedRule, NaturalCourse, Static
from cleverly.interventions.learned import FrozenLearnedRule, pair_rules
from cleverly.sensitivity import omitted_variable_bounds
from cleverly.validation import score_check
from tests.unit._learned_rule_support import COVARIATES, NAME, fit, learned_tmle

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
def fitted(
    report: str,
    outcome: str = "binary",
    weighted: bool = False,
    rows: int = 303,
    seed: int = 4,
) -> Any:
    """A fit with both kinds of comparator, whose folds hold 61, 61, 61, 60 and 60 rows."""
    frame = effect_frame(rows, seed, outcome=outcome)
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


# ------------------------------------------------------------------------- the identity

#: ``E[T_uv T_vu]`` of the shipped term by enumeration, per outcome risk of the two arms. It is
#: near the target without an effect and above it with one, because the term is not centred.
SHIPPED_MOMENT = {(0.4, 0.4): 0.0473508607, (0.3, 0.6): 0.0959252508}


def _shrunk(rows: tuple[int, ...], a: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The outcome mean per arm on ``rows``, shrunk towards one half so no arm is empty."""
    chosen = list(rows)
    return np.array(
        [(y[chosen][a[chosen] == k].sum() + 0.5) / ((a[chosen] == k).sum() + 1.0) for k in (0, 1)]
    )


def enumerated(arm_risk: tuple[float, float]) -> dict[str, float]:
    """Exact moments over every sample of 3 folds of 2 rows, with randomized arms.

    The rule picks the arm with the larger training mean and the mechanism is known, so the
    error of fold ``v`` has mean zero given the other folds.
    """
    assignment = np.repeat(np.arange(3), 2)
    outside = {
        drop: tuple(int(i) for i in np.flatnonzero(~np.isin(assignment, drop)))
        for size in (1, 2)
        for drop in itertools.combinations(range(3), size)
    }
    out = dict.fromkeys(("cross", "refitted", "shipped", "third_fold"), 0.0)
    for cell in itertools.product((0, 1), repeat=12):
        a, y = np.array(cell[:6]), np.array(cell[6:])
        risk = np.array(arm_risk)[a]
        chance = 0.5**6 * float(np.prod(np.where(y == 1, risk, 1.0 - risk)))
        models = {drop: _shrunk(rows, a, y) for drop, rows in outside.items()}
        rules = {drop: int(np.argmax(model)) for drop, model in models.items()}

        def blocks(model: np.ndarray, a: np.ndarray = a, y: np.ndarray = y) -> np.ndarray:
            hit = a[:, None] == np.arange(2)
            return hit / 0.5 * (y[:, None] - model) + model

        error = np.empty(3)
        exact = np.zeros((3, 3))
        for v in range(3):
            rows = assignment == v
            own = blocks(models[(v,)])[rows][:, rules[(v,)]].mean()
            error[v] = own - arm_risk[rules[(v,)]]
            for u in range(3):
                if u != v:
                    drop = (min(u, v), max(u, v))
                    other = blocks(models[drop])[rows][:, rules[drop]].mean()
                    exact[v, u] = error[v] - (other - arm_risk[rules[drop]])
        held = np.vstack([blocks(models[(assignment[i],)])[i] for i in range(6)])
        rule = np.array([rules[(v,)] for v in assignment])
        pairs = np.array(
            [
                [rules[(v,)] if u == v else rules[(min(u, v), max(u, v))] for u in range(3)]
                for v in assignment
            ]
        )
        record = fold_transfer(held, rule, pairs, np.ones(6), assignment)
        for u, v in ((0, 1), (0, 2), (1, 2)):
            w = 3 - u - v
            out["cross"] += chance * error[u] * error[v] / 3
            out["refitted"] += chance * exact[u, v] * exact[v, u] / 3
            out["third_fold"] += chance * exact[u, v] * exact[v, w] / 3
        out["shipped"] += chance * record.covariance * 9 / 6
    return out


@pytest.mark.parametrize("arm_risk", SHIPPED_MOMENT)
def test_the_identity_holds_exactly_with_the_outcome_model_of_the_pair(
    arm_risk: tuple[float, float],
) -> None:
    """``E[F_u F_v] = E[T_uv T_vu]`` over all 4,096 samples of a law with 3 folds of 2 rows."""
    moments = enumerated(arm_risk)
    assert moments["cross"] > 0.04
    assert moments["refitted"] == pytest.approx(moments["cross"], abs=1e-12)
    # Control: a term that pairs fold u with a third fold is another number.
    assert abs(moments["third_fold"] - moments["cross"]) > 0.04
    # The shipped term keeps each fold's own outcome model and does not centre.
    assert moments["shipped"] == pytest.approx(SHIPPED_MOMENT[arm_risk], abs=1e-9)
    if arm_risk[0] == arm_risk[1]:
        assert abs(moments["shipped"] - moments["cross"]) < 0.1 * moments["cross"]
    else:
        assert moments["shipped"] > moments["cross"]


# ------------------------------------------------------------------------- the record


def test_the_term_of_six_rows_by_hand() -> None:
    """Weights, unequal fold masses, a subset of rows and the clip, in fractions."""
    blocks = np.array([[0.0, 6.0], [2.0, 0.0], [4.0, 1.0], [0.0, 3.0], [5.0, 5.0], [1.0, 2.0]])
    rule = np.array([1, 0, 0, 1, 0, 1])
    pairs = np.array([[9, 0, 1], [9, 1, 0], [0, 9, 1], [0, 9, 1], [1, 0, 9], [0, 1, 9]])
    pairs = np.where(pairs == 9, 0, pairs)
    weights = np.array([1.0, 2.0, 1.0, 1.0, 1.0, 2.0])
    folds = np.array([0, 0, 1, 1, 2, 2])
    # Fold 0 with u = 1: 1 * (6 - 0) + 2 * (2 - 0) = 10, u = 2: 1 * 0 + 2 * 0 = 0.
    # Fold 1 with u = 0: 1 * 0 + 1 * (3 - 0) = 3, u = 2: 1 * (4 - 1) + 1 * 0 = 3.
    # Fold 2 with u = 0: 1 * 0 + 2 * (2 - 1) = 2, u = 1: 1 * 0 + 2 * 0 = 0.
    record = fold_transfer(blocks, rule, pairs, weights, folds)
    np.testing.assert_allclose(
        8.0 * record.transfers[0], [[0.0, 10.0, 0.0], [3.0, 0.0, 3.0], [2.0, 0.0, 0.0]]
    )
    assert record.covariance == pytest.approx(2.0 * 10.0 * 3.0 / 64.0)
    # The rows of a stratum give its own fold weights: 1 of 4, 1 of 4 and 2 of 4.
    part = fold_transfer(blocks, rule, pairs, weights, folds, rows=np.array([0, 3, 5]))
    np.testing.assert_allclose(
        4.0 * part.transfers[0], [[0.0, 6.0, 0.0], [3.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    )
    # Equal fold weights replace the masses 3, 2 and 3 of 8.
    equal = record.reweighted(np.array([8 / 9, 8 / 6, 8 / 9]))
    np.testing.assert_allclose(
        equal.transfers[0], [[0.0, 10 / 9, 0.0], [0.5, 0.0, 0.5], [2 / 9, 0.0, 0.0]]
    )


def _record(matrix: Any, curve: float = 1.0, folds: Any = (0, 0, 1, 1, 2, 2)) -> FoldTransfer:
    return FoldTransfer((np.asarray(matrix, dtype=float),), (np.asarray(folds),), curve)


def test_a_negative_covariance_adds_nothing() -> None:
    record = _record([[0, 1, 0], [-2, 0, 0], [0, 0, 0]])
    assert record.covariance == -4.0
    assert (record.added, record.variance) == (0.0, 1.0)
    curve = np.array([1.0, -1.0, 2.0, -2.0, 0.5, -0.5])
    bare = make_estimate("v", 0.5, curve, n=6, rule_widened=False)
    same = make_estimate("v", 0.5, curve, n=6, rule_widened=False, folds=record)
    assert (same.variance, same.ci) == (bare.variance, bare.ci)
    assert same.folds.influence_variance == bare.variance


def test_the_term_adds_to_a_curve_variance_only() -> None:
    curve = np.array([1.0, -1.0, 2.0, -2.0, 0.5, -0.5])
    record = _record([[0, 1, 0], [2, 0, 0], [0, 0, 0]])
    with pytest.raises(ValueError, match="adds to the curve variance only"):
        make_estimate(
            "v",
            0.5,
            curve,
            n=6,
            rule_widened=False,
            covariance_rule="second_moment",
            folds=record,
        )


def test_the_splits_average_before_the_clip() -> None:
    up, down = np.array([[0.0, 2.0], [3.0, 0.0]]), np.array([[0.0, 1.0], [-4.0, 0.0]])
    folds = np.array([0, 1])
    both = FoldTransfer((up, down), (folds, folds), 1.0)
    assert both.covariance == pytest.approx((12.0 - 8.0) / 2)
    assert both.added == pytest.approx(2.0)
    # Controls: the first split alone gives 12, and a clip per split gives 6.
    assert both.added not in (12.0, 6.0)


# ------------------------------------------------------------------- where it is carried


@functools.cache
def stratified(report: str, weighted: bool = True) -> Any:
    frame = effect_frame(600, 7).assign(S=lambda f: (f["W1"] > 0.2).astype(int))
    columns = {"outcome": "Y", "treatment": "A", "covariates": ["W1", "W2", "S"], "strata": ["S"]}
    if weighted:
        columns.update(weights="weight", weights_estimated=False)
    settings: dict[str, Any] = {
        "interventions": [Static(1.0, name="all")],
        "estimands": ("ey_learned_rule", "ey_known_regime", "ate_learned_rule"),
        **REPORTS[report],
    }
    return learned_tmle(**settings).fit(frame, **columns).single()


@pytest.mark.parametrize("report", REPORTS)
def test_a_stratum_reads_its_rows_and_the_marginal_its_shares(report: str) -> None:
    result = stratified(report)
    equal = report == "fold_evaluated"
    codes = (0, 1)
    parts = [longhand(result, equal=equal, stratum=code) for code in codes]
    for code, expected in zip(codes, parts, strict=True):
        estimate = result[f"{NAME}[S={result.data.stratum_label(code).split('=')[1]}]"]
        np.testing.assert_allclose(estimate.folds.transfers[0], expected, atol=1e-15)
        assert estimate.variance == pytest.approx(
            estimate.folds.influence_variance + max(0.0, covariance(expected))
        )
        assert estimate.folds.influence_variance < estimate.variance or covariance(expected) <= 0
    marginal = result[NAME].folds.transfers[0]
    if equal:
        weights = np.asarray(result.data.weights)
        shares = [
            weights[np.asarray(result.data.strata) == code].sum() / weights.sum() for code in codes
        ]
        expected = shares[0] * parts[0] + shares[1] * parts[1]
        # Control: the marginal's own fold means are another matrix, because the strata's
        # shares differ between the folds.
        assert not np.allclose(expected, longhand(result, equal=True), rtol=1e-3, atol=0.0)
    else:
        expected = longhand(result, equal=False)
    np.testing.assert_allclose(marginal, expected, atol=1e-15)


@functools.cache
def split_mean(**settings: Any) -> Any:
    return fit(
        effect_frame(303, 11),
        repeats=3,
        interventions=[Static(1.0, name="all")],
        estimands=("ey_learned_rule", "ey_known_regime", "ate_learned_rule"),
        **settings,
    )


def test_the_mean_over_splits_keeps_each_split_s_matrix() -> None:
    result = split_mean()
    value = result[NAME]
    assert len(value.folds.transfers) == 3
    terms = []
    for repeat in range(3):
        expected = longhand(result, equal=True, repeat=repeat)
        np.testing.assert_allclose(value.folds.transfers[repeat], expected, atol=1e-15)
        terms.append(covariance(expected))
    assert value.folds.covariance == pytest.approx(np.mean(terms))
    curve = float(np.sum(np.square(value.influence_curve)) / value.n**2)
    assert value.variance == pytest.approx(curve + max(0.0, np.mean(terms)))
    direct = result["ate_learned_rule[learned rule vs all]"]
    assert direct.variance == pytest.approx(
        direct.folds.influence_variance + max(0.0, np.mean(terms))
    )


@pytest.mark.parametrize("flip", [False, True])
def test_the_natural_course_contrast_carries_the_term(flip: bool) -> None:
    result = fit(
        effect_frame(),
        interventions=[NaturalCourse()],
        estimands=("ey_learned_rule", "ate_learned_rule"),
        **({"reference": "learned rule"} if flip else {}),
    )
    names = ("natural course", "learned rule") if flip else ("learned rule", "natural course")
    contrast = result[f"ate_learned_rule[{names[0]} vs {names[1]}]"]
    sign = -1.0 if flip else 1.0
    np.testing.assert_allclose(contrast.folds.transfers[0], sign * result[NAME].folds.transfers[0])


# ------------------------------------------------------------ contrasts, ratios, transforms

VALUE, KNOWN = NAME, "ey_known_regime[all]"
DIRECT = "ate_learned_rule[learned rule vs all]"


@pytest.mark.parametrize("report", REPORTS)
def test_a_contrast_a_ratio_and_a_transform_are_linear_in_the_term(report: str) -> None:
    result = fitted(report)
    value, known = result[VALUE], result[KNOWN]
    matrix = value.folds.transfers[0]

    def gradient(p: np.ndarray) -> np.ndarray:
        return np.array([1.0, -1.0])

    contrast = result.contrast(lambda p: p[0] - p[1], [VALUE, KNOWN], gradient=gradient)
    np.testing.assert_allclose(contrast.folds.transfers[0], matrix)
    assert contrast.variance == pytest.approx(result[DIRECT].variance)
    reverse = result.contrast(
        lambda p: p[1] - p[0], [VALUE, KNOWN], gradient=lambda p: -gradient(p)
    )
    np.testing.assert_allclose(reverse.folds.transfers[0], -matrix)
    twice = result.contrast(lambda p: 2.0 * p[0] - p[1] / 3.0, [VALUE, KNOWN])
    np.testing.assert_allclose(twice.folds.transfers[0], 2.0 * matrix, rtol=1e-8)
    ratio = result.contrast(lambda p: p[0] / p[1], [VALUE, KNOWN], scale="ratio")
    np.testing.assert_allclose(ratio.folds.transfers[0], matrix / value.psi, rtol=1e-8)
    assert ratio.variance == pytest.approx(
        ratio.folds.influence_variance + value.folds.added / value.psi**2
    )
    logit = result.contrast(lambda p: p[0], [VALUE], transform=Transform.logit())
    slope = 1.0 / (value.psi * (1.0 - value.psi))
    np.testing.assert_allclose(logit.folds.transfers[0], slope * matrix, rtol=1e-8)
    # A contrast of contrasts reads the reported scale of each input.
    chained = smooth_contrast(
        {"r": ratio, "k": known}, lambda p: p[0] * p[1], ["r", "k"], n=value.n
    )
    np.testing.assert_allclose(chained.folds.transfers[0], matrix, rtol=1e-7)


@pytest.mark.parametrize("kind", ["rr", "or"])
@pytest.mark.parametrize("complement", [False, True])
def test_the_registered_ratios_carry_the_term(kind: str, complement: bool) -> None:
    result = fitted("fold_evaluated")
    value, known = result[VALUE], result[KNOWN]
    psi = 1.0 - value.psi if complement else value.psi
    slope = (-1.0 if complement else 1.0) / (psi if kind == "rr" else psi * (1.0 - psi))
    for order, sign in (((VALUE, KNOWN), 1.0), ((KNOWN, VALUE), -1.0)):
        ratio = ratio_contrast(
            result.estimates,
            *order,
            name="ratio",
            kind=kind,
            n=known.n,
            complement=complement,
        )
        np.testing.assert_allclose(
            ratio.folds.transfers[0], sign * slope * value.folds.transfers[0]
        )
        assert ratio.variance > ratio.folds.influence_variance


def test_the_shared_row_interval_reads_three_full_variances() -> None:
    """The added part cancels in the implied covariance of the two means.

    With a known comparator ``Var(d) = Var(v) + Var(k) - 2 Cov`` holds for the curves, and the
    term adds ``C`` to the first two alone, so the covariance is the curves' own.
    """
    result = fitted("fold_evaluated")
    contrast = result.contrast(lambda p: p[0] - p[1], [VALUE, KNOWN])
    assert contrast.interval_scale == "skew_t"
    value, known = result[VALUE], result[KNOWN]
    both = value.influence_curve @ known.influence_curve / value.n**2
    implied = (value.variance + known.variance - contrast.variance) / 2.0
    assert implied == pytest.approx(both, rel=1e-6)
    bare = replace(
        contrast,
        folds=None,
        variance=contrast.folds.influence_variance,
        components=tuple(
            part
            if part.folds is None
            else replace(part, folds=None, variance=part.folds.influence_variance)
            for part in contrast.components
        ),
    )
    assert bare.interval_scale == "skew_t"
    assert contrast.ci[0] < bare.ci[0] < bare.ci[1] < contrast.ci[1]
    assert contrast.pvalue > bare.pvalue


@pytest.mark.parametrize("name", [VALUE, KNOWN, DIRECT])
@pytest.mark.parametrize("report", REPORTS)
def test_a_fit_without_the_term_differs_in_the_variance_alone(report: str, name: str) -> None:
    result = fitted(report)
    bare = fit(
        effect_frame(),
        learned_rule=LearnedRule(fold_covariance=False),
        interventions=[Static(0.0, name="none"), Static(1.0, name="all")],
        estimands=("ey_learned_rule", "ey_known_regime", "ate_learned_rule"),
        **REPORTS[report],
    )
    ours, today = result[name], bare[name]
    assert ours.psi == today.psi
    np.testing.assert_array_equal(ours.influence_curve, today.influence_curve)
    assert today.folds is None
    if name == KNOWN:
        assert (ours.variance, ours.ci) == (today.variance, today.ci)
    else:
        assert ours.folds.influence_variance == today.variance
        assert ours.curve_std_error == today.std_error
        assert ours.ci[0] < today.ci[0] < today.ci[1] < ours.ci[1]


# --------------------------------------------------------------------- a difference of 0


@functools.cache
def copied(report: str, differ: int = 0) -> Any:
    """A rule that treats every row, as ``all`` does, though the rules of the pairs do not.

    ``differ`` rows of the rule treat no one.
    """
    rows = effect_frame().shape[0]
    source = fitted(report)
    treat = np.ones(rows, dtype=np.int8)
    treat[:differ] = 0
    pairs = np.random.default_rng(6).integers(0, 2, (rows, 5)).astype(np.int8)
    folds = source.repeats[0].nuisance.folds
    pairs[np.arange(rows), np.asarray(folds.assignment)] = treat
    rule = FrozenLearnedRule(
        treat=treat, levels=(0.0, 1.0), pair_rules=(pairs,), pair_folds=(folds,)
    )
    return fit(
        effect_frame(),
        learned_rule=rule,
        interventions=[Static(1.0, name="all")],
        estimands=("ey_learned_rule", "ey_known_regime", "ate_learned_rule"),
        **REPORTS[report],
    )


def _curve_alone(estimate: Any) -> Any:
    """The estimate, and each mean its interval reads, without the covariance between folds."""
    if estimate.folds is not None:
        estimate = replace(estimate, folds=None, variance=estimate.folds.influence_variance)
    if estimate.components is None:
        return estimate
    return replace(estimate, components=tuple(_curve_alone(c) for c in estimate.components))


def _without(result: Any) -> dict[str, Any]:
    return {
        name: estimate if estimate.folds is None else _curve_alone(estimate)
        for name, estimate in result.estimates.items()
    }


@pytest.mark.parametrize("report", REPORTS)
def test_a_rule_that_copies_the_comparator_gets_no_term_in_the_contrast(report: str) -> None:
    result = copied(report)
    assert result[VALUE].folds.added > 1e-6
    direct = result[DIRECT]
    assert direct.folds.covariance == pytest.approx(result[VALUE].folds.covariance)
    assert direct.folds.dropped
    assert direct.variance == direct.folds.influence_variance
    bare = _without(result)
    np.testing.assert_array_equal(
        (*direct.ci, direct.pvalue), (*bare[DIRECT].ci, bare[DIRECT].pvalue)
    )
    for order in ([VALUE, KNOWN], [KNOWN, VALUE]):
        for scale, function in (
            ("difference", lambda p: p[0] - p[1]),
            ("ratio", lambda p: p[0] / p[1]),
        ):
            ours = smooth_contrast(result.estimates, function, order, n=direct.n, scale=scale)
            today = smooth_contrast(bare, function, order, n=direct.n, scale=scale)
            assert ours.folds.dropped
            assert ours.ci == today.ci
            assert (ours.pvalue == today.pvalue) or np.isnan(today.pvalue)
        ours = ratio_contrast(result.estimates, *order, name="or", kind="or", n=direct.n)
        assert ours.folds.dropped and ours.variance == ours.folds.influence_variance


@pytest.mark.parametrize("report", REPORTS)
def test_one_row_that_differs_keeps_the_term(report: str) -> None:
    result = copied(report, differ=1)
    assert not result[DIRECT].folds.dropped
    assert result[DIRECT].variance > result[DIRECT].folds.influence_variance
    contrast = result.contrast(lambda p: p[0] - p[1], [VALUE, KNOWN])
    assert not contrast.folds.dropped


@pytest.mark.parametrize("report", REPORTS)
def test_a_dropped_contrast_plus_its_comparator_is_the_learned_value(report: str) -> None:
    """The sum reports the value's own variance. The joint matrix holds 0 for the difference."""
    result = copied(report)
    total = result.contrast(lambda p: p[0] + p[1], [DIRECT, KNOWN])
    assert result[DIRECT].folds.dropped and not total.folds.dropped
    assert total.variance == pytest.approx(result[VALUE].variance, rel=1e-6)
    assert result.covariance([DIRECT, KNOWN]).sum() == pytest.approx(result[KNOWN].variance)


def test_a_value_with_a_zero_curve_keeps_its_term() -> None:
    folds = np.array([0, 1])
    value = FoldTransfer((np.array([[0, 0.1], [0.1, 0]]),), (folds,), 0.0)
    assert not value.dropped and value.variance == pytest.approx(0.02)
    assert fold_covariance_matrix([value])[0, 0] == pytest.approx(0.02)
    assert replace(value, reference_variance=0.01).variance == 0.0


# ------------------------------------------------------------------- the joint covariance


def test_one_learned_value_keeps_its_reported_variance_in_the_joint_matrix() -> None:
    result = fitted("fold_evaluated")
    names = [VALUE, KNOWN]
    matrix = result.covariance(names)
    assert matrix[0, 0] == pytest.approx(result[VALUE].variance)
    assert matrix[1, 1] == pytest.approx(result[KNOWN].variance)
    bare = estimate_covariance(_without(result), names)
    np.testing.assert_allclose(matrix - bare, np.diag([result[VALUE].folds.added, 0.0]), atol=1e-18)


def test_the_joint_matrix_keeps_the_positive_part_after_the_mean_over_splits() -> None:
    folds = np.array([0, 1])
    # Split 1 gives C = [[4, 0], [0, -4]] and split 2 [[-2, 0], [0, 8]]: the mean is [[1, 0], [0, 2]].
    one = FoldTransfer(
        (np.array([[0, 1], [2.0, 0]]), np.array([[0, 1], [-1.0, 0]])), (folds, folds), 1.0
    )
    two = FoldTransfer(
        (np.array([[0, -2], [1.0, 0]]), np.array([[0, 4], [1.0, 0]])), (folds, folds), 1.0
    )
    joint = fold_covariance_matrix([one, None, two])
    raw = np.array(
        [
            [
                np.mean([np.sum(x * y.T) for x, y in zip(a.transfers, b.transfers, strict=True)])
                for b in (one, two)
            ]
            for a in (one, two)
        ]
    )
    np.testing.assert_allclose(joint[1], 0.0)
    values, vectors = np.linalg.eigh(raw)
    expected = sum(
        max(value, 0.0) * np.outer(v, v) for value, v in zip(values, vectors.T, strict=True)
    )
    np.testing.assert_allclose(joint[np.ix_([0, 2], [0, 2])], expected, atol=1e-12)


def test_two_strata_give_a_covariance_matrix_never_below_the_contrast() -> None:
    result = stratified("fold_evaluated")
    names = [f"{NAME}[S=0]", f"{NAME}[S=1]"]
    added = result.covariance(names) - estimate_covariance(_without(result), names)
    assert np.linalg.eigvalsh(added).min() >= -1e-18
    for index, name in enumerate(names):
        assert added[index, index] >= result[name].folds.added - 1e-15
    contrast = result.contrast(lambda p: p[0] - p[1], names)
    one = np.array([1.0, -1.0])
    assert one @ added @ one >= contrast.folds.added * (1.0 - 1e-9)


def test_estimates_of_other_folds_are_refused() -> None:
    first = fitted("fold_evaluated")[VALUE]
    second = replace(fit(effect_frame(), random_state=1)[NAME], name="other")
    assert first.n == second.n and not first.folds.same_folds(second.folds)
    both = {"one": first, "two": second}
    for call in (
        lambda: smooth_contrast(both, lambda p: p[0] - p[1], ["one", "two"], n=first.n),
        lambda: estimate_covariance(both, ["one", "two"]),
        lambda: simultaneous_bands(both),
    ):
        with pytest.raises(CapabilityError, match="learned in different folds"):
            call()


# -------------------------------------------------------------------------- the bands


def test_a_band_with_the_term_takes_sidak_s_critical_value(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.estimators import TMLE

    current = stratified("fold_evaluated")
    assert current[f"{NAME}[S=0]"].inference == "constant_arm_cell_plugin"
    with pytest.raises(CapabilityError):
        simultaneous_bands(
            {f"{NAME}[S={i}]": current[f"{NAME}[S={i}]"] for i in (0, 1)},
            n_replicates=1000,
            random_state=0,
        )
    # Isolate the covariance rule without changing the cached production fit.
    monkeypatch.setattr(TMLE, "_check_levels", False)
    result = stratified.__wrapped__("fold_evaluated")
    family = {name: result[name] for name in (f"{NAME}[S=0]", f"{NAME}[S=1]")}
    expected = float(stats.norm.ppf((1.0 + 0.95**0.5) / 2.0))
    assert sidak_critical_value(2, 0.05) == pytest.approx(expected)
    band = simultaneous_bands(family, n_replicates=1000, random_state=0)
    assert (band.critical_value, band.critical_rule) == (pytest.approx(expected), "sidak")
    bare = {name: _without(result)[name] for name in family}
    today = simultaneous_bands(bare, n_replicates=1000, random_state=0)
    assert today.critical_rule == "multiplier"
    for name in family:
        assert band.bands[name][0] < today.bands[name][0]
        assert band.bands[name][1] > today.bands[name][1]
    alike = simultaneous_bands(family, n_replicates=1000, band_reference="t")
    assert alike.critical_rule == "sidak" and alike.critical_value == pytest.approx(expected)


def test_a_band_over_splits_takes_it_too() -> None:
    result = split_mean()
    names = (NAME, DIRECT)
    # The value and its contrast have no joint band as such, so each split is renamed.
    band = median_bands(
        [
            {f"v{k}": replace(repeat.estimates[name], name=f"v{k}") for k, name in enumerate(names)}
            for repeat in result._repeats
        ],
        {f"v{k}": replace(result[name], name=f"v{k}") for k, name in enumerate(names)},
        n_replicates=1000,
    )
    critical = sidak_critical_value(2, 0.05)
    assert band.critical_value == critical and band.draw_critical_values == (critical,) * 3


# ------------------------------------------------------------------- the readers of an SE


@pytest.mark.parametrize("report", REPORTS)
@pytest.mark.parametrize("name", [VALUE, DIRECT])
def test_the_confounding_limits_start_at_the_interval(report: str, name: str) -> None:
    # At this seed each fold's rule differs from the comparator on the rows a limit needs.
    result = fitted(report, rows=1500, seed=2)
    zero = omitted_variable_bounds(result, name, cf_y=0.0, cf_d=0.0, level=0.975)
    low, high = result[name].ci
    assert (zero.ci_lower, zero.ci_upper) == (pytest.approx(low), pytest.approx(high))
    near = omitted_variable_bounds(result, name, cf_y=1e-7, cf_d=1e-7, level=0.975)
    assert (near.ci_lower, near.ci_upper) == (
        pytest.approx(low, abs=1e-5),
        pytest.approx(high, abs=1e-5),
    )
    bare = copy.copy(result)
    object.__setattr__(bare, "estimates", _without(result))
    ours, today = (
        omitted_variable_bounds(item, name, cf_y=0.05, cf_d=0.05) for item in (result, bare)
    )
    assert (ours.lower, ours.upper) == (today.lower, today.upper)
    assert ours.ci_lower < today.ci_lower and ours.ci_upper > today.ci_upper


@pytest.mark.parametrize("stopping", ["relative", "sample_size"])
def test_the_score_check_reads_the_curve_s_standard_error(stopping: str) -> None:
    result, bare = (
        fit(effect_frame(), learned_rule=LearnedRule(fold_covariance=on), stopping=stopping)
        for on in (True, False)
    )
    assert result[NAME].variance > bare[NAME].variance
    ours, today = score_check(result), score_check(bare)
    assert [str(row) for row in ours.rows] == [str(row) for row in today.rows]
    # Control: the full standard error is another tolerance.
    assert ours.rows[-1].std_error < result[NAME].plugin_std_error


def test_a_row_of_the_results_shows_both_parts() -> None:
    result = fitted("fold_evaluated")
    row = result[VALUE].to_dict()
    assert row["variance_source"] == "fold_covariance"
    assert row["influence_curve_std_err"] ** 2 + row["fold_covariance_std_err"] ** 2 == (
        pytest.approx(row["std_err"] ** 2)
    )
    assert "fold_covariance_std_err" not in result[KNOWN].to_dict()


def test_a_saved_result_keeps_the_term(tmp_path: Any) -> None:
    result = fitted("fold_evaluated")
    path = tmp_path / "fit.pkl"
    result.save(path)
    again = load(path)
    assert again[VALUE].variance == result[VALUE].variance
    contrast = again.contrast(lambda p: p[0] - p[1], [VALUE, KNOWN])
    assert contrast.folds.added == pytest.approx(result[VALUE].folds.added)
