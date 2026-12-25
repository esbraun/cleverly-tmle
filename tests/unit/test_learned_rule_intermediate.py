"""The learned rule at the treatment with the intermediate held at each level (X11 (j)).

``TMLE(learned_rule=LearnedRule()).fit(..., intermediate="Z")`` reports one result per level
``z`` of the binary intermediate, as every controlled-direct-effect fit does.  Each level learns
its own fold rules: the plug-in rule of :math:`\\bar Q_{nv}(1, z, w) - \\bar Q_{nv}(0, z, w)`,
the best treatment given :math:`Z = z`, not the best pair.  The clever covariate is
:math:`1\\{A = d^z_i\\}1\\{Z = z\\}/(g(A \\mid W) q(z \\mid A, W))`, and the target per level is
:math:`V^{-1}\\sum_v E_0 \\bar Q_0(d^z_{nv}(W), z, W)`.

The witnesses are the plan's (``X11-wave2-plan.md`` rev 2.1, section 7):

- W-j1 (reduction): with a stub outcome regression whose blip has the sign of ``W1`` at both
  levels, every fold rule is ``1{W1 > 0}``, and each level's fit equals the controlled-direct-
  effect fit of ``Rule(1{W1 > 0}, known)`` at that level, bit for bit, at a nonzero epsilon.
- W-j2 (nonzero): with a stub whose blip at ``Z = 1`` has the sign of ``W1 - 0.5``, the rules
  at the two levels differ on a declared share of rows, and the level-1 fit equals the known
  rule ``1{W1 > 0.5}`` while a fit that ignores ``Z`` (the level-0 rule at level 1) does not.
- W-j3 (mutation): the targeted fit solves the score of the clever covariate with
  :math:`1\\{Z = z\\}/q`, and the covariate without that factor leaves a declared nonzero score,
  at two arms and over three, where ``g`` and ``q`` are read at each row's own arm.

Rule L4 runs per level: a longhand refit of each fold's outcome regression gives the stored
fold rules at each level, pooled, per arm and over three arms.  A Gateaux check at an exact
law shows the in-sample curve of each level is the influence function of the value of its
rule.  Every composition the contract names has a test here: admitted and experimental, or
refused with a remedy.

R6 (``plan-f4-j4`` 4.9): a fit at level ``z`` that reads an empty (arm, Z = z) cell of the sample
or of a baseline stratum refuses before any learner, per level, and a study estimand at the other
level runs and equals that level of the two-level fit of 415fca9.
"""

from __future__ import annotations

import re
import warnings
from functools import cache
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly import (
    CausalStudy,
    ControlledDirectEffect,
    LearnedRuleValue,
    OptimalRuleValue,
    PointTreatment,
    load,
)
from cleverly.estimators import TMLE
from cleverly.estimators._nuisance import fit_on_rows
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, DataError, InSampleLearnerWarning, RefusalReason
from cleverly.interventions import LearnedRule, Rule, Static
from cleverly.interventions.learned import (
    freeze_learned_rule,
    frozen_level_refusal,
    frozen_rule_replay,
)
from cleverly.sensitivity import omitted_variable_bounds
from cleverly.validation import refute
from cleverly.validation._level_placebo import level_reference, level_reference_data
from cleverly.validation.refute import _placebo_null, refute_refusal
from tests import discrete_law_cde as exact
from tests.conftest import OracleDirectOutcome, OracleIntermediate, OracleTreatment
from tests.unit import _learned_rule_support as support

#: The reported name of the learned-rule value at each level.
NAME = "ey_learned_rule[learned rule]"
LEVELS = (0.0, 1.0)
COVARIATES = ["W1", "W2"]
FIT: dict[str, Any] = {
    "outcome": "Y",
    "treatment": "A",
    "covariates": COVARIATES,
    "intermediate": "Z",
}

#: W-j1: the declared floor of each level's epsilon (observed 0.035 to 0.16 over the schemes).
W_J1_EPSILON = 1e-2
#: W-j2: the declared share of rows on which the two levels' stub rules differ (observed 0.25).
W_J2_SHARE = 0.15
#: W-j2: the declared gap between the level-1 value and the value of the level-0 rule at
#: level 1, the fit that ignores Z (observed 0.019).
W_J2_GAP = 1e-2
#: W-j3: the declared floor of the score of the covariate without 1{Z = z} / q on the W-j1 stub
#: fit (observed 0.026 and 0.048 at the two levels).
W_J3_UNSOLVED = 1.5e-2
#: W-j3 over three arms: the declared floor of the same score on the learner fit of
#: :func:`_three_arms` (observed 0.013 and 0.011 at the two levels).
W_J3_UNSOLVED_ARMS = 5e-3
#: The declared share of rows on which the learner's rules at the two levels differ on the
#: fixture law (observed 0.36), and over three arms (observed 0.16).
LEVEL_RULE_SHARE = 0.2
ARMS_RULE_SHARE = 0.1


def cde_frame(n: int = 400, seed: int = 0, *, arms: int = 2) -> pd.DataFrame:
    """Draw a law whose blip of ``A`` changes with the intermediate.

    ``W1 ~ U(-1, 1)``, ``W2 ~ Bernoulli(0.5)``, ``logit g0 = 0.3 W1 - 0.2 W2`` at two arms (a
    uniform draw over ``arms`` arms otherwise), ``logit P(Z = 1 | A, W) = 0.2 + 0.6 A -
    0.4 W1`` and ``logit Qbar0 = 0.2 + 0.5 W1 - 0.3 W2 + 0.3 Z + A (0.1 + W1 - 0.9 Z)``.  The
    blip at ``Z = 0`` changes sign at ``W1 = -0.1`` and at ``Z = 1`` at ``W1 = 0.8``, so the
    two levels have different rules.
    """
    rng = np.random.default_rng(seed)
    w1 = rng.uniform(-1.0, 1.0, n)
    w2 = rng.binomial(1, 0.5, n).astype(float)
    if arms == 2:
        a = rng.binomial(1, expit(0.3 * w1 - 0.2 * w2)).astype(float)
    else:
        a = rng.integers(0, arms, n).astype(float)
    treated = (a > 0).astype(float)
    z = rng.binomial(1, expit(0.2 + 0.6 * treated - 0.4 * w1)).astype(float)
    effect = a * (0.1 + w1 - 0.9 * z) if arms == 2 else a * (0.1 + w1) * (1.0 - 1.2 * z)
    y = rng.binomial(1, expit(0.2 + 0.5 * w1 - 0.3 * w2 + 0.3 * z + effect)).astype(float)
    return pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Z": z, "Y": y})


def outcome_learner() -> Pipeline:
    """The outcome learner on ``(A, W1, W2, Z)`` with every pairwise interaction."""
    return Pipeline(
        [
            ("poly", PolynomialFeatures(2, interaction_only=True, include_bias=False)),
            ("fit", LogisticRegression(max_iter=5000)),
        ]
    )


class LevelStub(ClassifierMixin, BaseEstimator):
    """A fixed outcome regression on ``(A, W1, W2, Z)``: ``logit = 0.4 w1 + 0.3 z + a (w1 - s z)``.

    The blip has the sign of ``w1 - s z``.  With ``shift=0`` it is the sign of ``W1`` at both
    levels (W-j1); with ``shift=0.5`` the rule at ``Z = 1`` is ``1{W1 > 0.5}`` (W-j2).  It
    omits ``W2`` and the intercept of the law, so the fluctuation moves.  It learns nothing.
    """

    def __init__(self, shift: float = 0.0) -> None:
        self.shift = shift

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> LevelStub:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> Any:
        d = np.asarray(X, dtype=float)
        p = expit(0.4 * d[:, 1] + 0.3 * d[:, 3] + d[:, 0] * (d[:, 1] - self.shift * d[:, 3]))
        return np.column_stack([1.0 - p, p])


def cde_tmle(**overrides: Any) -> TMLE:
    """A fold-evaluated learned-rule estimator with explicit learners and five folds."""
    settings: dict[str, Any] = {
        "learned_rule": LearnedRule(),
        "outcome_learner": outcome_learner(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "intermediate_learner": LogisticRegression(max_iter=1000),
        "n_folds": 5,
        "simultaneous": False,
        "random_state": 0,
        "cross_fit": True,
        "cv_evaluation": True,
    }
    settings.update(overrides)
    return TMLE(**settings)


def fit_cde(frame: pd.DataFrame | None = None, fit: dict[str, Any] | None = None, **overrides: Any):
    """Fit :func:`cde_tmle` on ``frame`` and return the result set, keyed by level."""
    frame = cde_frame() if frame is None else frame
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InSampleLearnerWarning)
        return cde_tmle(**overrides).fit(frame, **(FIT if fit is None else fit))


def _rule(threshold: float) -> Rule:
    return Rule(
        lambda w: (w["W1"] > threshold).astype(float), name=f"w1>{threshold:g}", rule_kind="known"
    )


def _known_fit(threshold: float, frame: pd.DataFrame | None = None, **overrides: Any):
    """The shipped controlled-direct-effect fit of the known rule ``1{W1 > threshold}``."""
    return fit_cde(frame, learned_rule=None, interventions=[_rule(threshold)], **overrides)


def _assert_bit_identical(a: Any, b: Any) -> None:
    """Two estimates with the same point, variance and curve, bit for bit."""
    assert a.psi == b.psi
    assert a.variance == b.variance
    np.testing.assert_array_equal(a.influence_curve, b.influence_curve)


@cache
def _planted() -> Any:
    """The learner fit at both levels on the fixture law."""
    return fit_cde()


# --------------------------------------------------------------------------- the fixture


class TestTheFixtureHasTeeth:
    def test_each_level_has_its_own_rules(self) -> None:
        results = _planted()
        assert set(results) == set(LEVELS)
        rules = [results[z].nuisance.regimes.fold_rules for z in LEVELS]
        assert rules[0].shape == (400, 5)
        assert float(np.mean(rules[0] != rules[1])) > LEVEL_RULE_SHARE

    def test_the_two_levels_report_different_values(self) -> None:
        results = _planted()
        assert abs(results[0.0].estimates[NAME].psi - results[1.0].estimates[NAME].psi) > 1e-2

    def test_the_intermediate_mechanism_is_not_constant(self) -> None:
        """Without a varying q the 1{Z = z} / q factor of W-j3 would be a constant."""
        q = np.asarray(_planted()[0.0].nuisance.intermediate, dtype=float)
        assert float(np.ptp(q)) > 0.2

    def test_the_nuisances_are_shared_across_levels(self) -> None:
        """One fold loop serves both levels: the mechanisms and folds are the same arrays."""
        results = _planted()
        a, b = (results[z].nuisance for z in LEVELS)
        np.testing.assert_array_equal(a.propensity.values, b.propensity.values)
        np.testing.assert_array_equal(a.intermediate, b.intermediate)
        np.testing.assert_array_equal(a.folds.assignment, b.folds.assignment)


# ------------------------------------------------------------------------------- W-j1


SCHEMES: dict[str, dict[str, Any]] = {
    "fold_evaluated": {},
    "stacked": {"cv_evaluation": False},
    "in_sample": {"cross_fit": False, "cv_evaluation": False},
    "fold_targeted": {"targeting_scheme": "fold"},
}


@cache
def _reduction(scheme: str, shift: float = 0.0, threshold: float = 0.0) -> tuple[Any, Any]:
    """The stub learned-rule fit and the shipped known-rule fit, on one draw."""
    settings = {"outcome_learner": LevelStub(shift), **SCHEMES[scheme]}
    learned = fit_cde(**settings)
    known = _known_fit(threshold, **settings)
    return learned, known


@pytest.mark.parametrize("scheme", list(SCHEMES))
class TestWj1Reduction:
    def test_the_rule_and_the_regime_densities_are_the_known_fit_s(self, scheme: str) -> None:
        learned, known = _reduction(scheme)
        for z in LEVELS:
            np.testing.assert_array_equal(
                learned[z].nuisance.regimes.values, known[z].nuisance.regimes.values
            )
            rule = (learned[z].data.covariates[:, 0] > 0).astype(np.int8)
            fold_rules = learned[z].nuisance.regimes.fold_rules
            np.testing.assert_array_equal(
                fold_rules, np.repeat(rule[:, None], 5 if scheme != "in_sample" else 1, axis=1)
            )

    def test_the_fluctuation_moves_at_each_level(self, scheme: str) -> None:
        learned, _ = _reduction(scheme)
        for z in LEVELS:
            epsilon = np.asarray(learned[z].fluctuations["regime"].epsilon, dtype=float)
            assert float(np.max(np.abs(epsilon))) > W_J1_EPSILON

    def test_each_level_equals_the_known_rule_bit_for_bit(self, scheme: str) -> None:
        learned, known = _reduction(scheme)
        for z in LEVELS:
            _assert_bit_identical(learned[z].estimates[NAME], known[z].estimates["ey_regime[w1>0]"])


class TestWj1Compositions:
    """The reduction beside known regimes, under baseline strata and over three splits."""

    def test_beside_a_known_regime_every_name_equals_the_regime_fit(self) -> None:
        learned = fit_cde(outcome_learner=LevelStub(), interventions=[Static(1)])
        known = fit_cde(
            outcome_learner=LevelStub(),
            learned_rule=None,
            interventions=[_rule(0.0), Static(1)],
            reference="always 1",
        )
        names = {
            NAME: "ey_regime[w1>0]",
            "ey_known_regime[always 1]": "ey_regime[always 1]",
            "ate_learned_rule[learned rule vs always 1]": "ate_regime[w1>0 vs always 1]",
        }
        for z in LEVELS:
            assert set(learned[z].estimates) == set(names)
            for mine, theirs in names.items():
                _assert_bit_identical(learned[z].estimates[mine], known[z].estimates[theirs])
            assert "known_regimes" in learned[z].config.support_key.qualifiers

    def test_with_baseline_strata_under_the_stacked_report(self) -> None:
        frame = cde_frame().assign(S=lambda d: (d["W1"] > 0.3).astype(int))
        fit = {**FIT, "covariates": ["W1", "W2", "S"], "strata": "S"}
        stub = {"outcome_learner": StrataStub(), "cv_evaluation": False}
        learned = fit_cde(frame, fit, **stub)
        known = fit_cde(frame, fit, learned_rule=None, interventions=[_rule(0.0)], **stub)
        for z in LEVELS:
            estimates = learned[z].estimates
            assert len(estimates) == 3
            for name, estimate in estimates.items():
                _assert_bit_identical(
                    estimate, known[z].estimates[name.replace(NAME, "ey_regime[w1>0]")]
                )

    def test_repeats_report_the_mean_of_the_single_split_fits_at_each_level(self) -> None:
        repeated = fit_cde(repeats=3)
        for z in LEVELS:
            seeds = [repeat.seed for repeat in repeated[z].repeats]
            singles = [fit_cde(random_state=seed)[z].estimates[NAME].psi for seed in seeds]
            assert repeated[z].estimates[NAME].psi == pytest.approx(np.mean(singles), rel=1e-12)
            assert repeated[z].extra["learned_rule"].n_splits == 3
        assert [r.seed for r in repeated[0.0].repeats] == [r.seed for r in repeated[1.0].repeats]


class StrataStub(LevelStub):
    """:class:`LevelStub` on the design ``(A, W1, W2, S, Z)`` of a stratified fit."""

    def predict_proba(self, X: Any) -> Any:
        d = np.asarray(X, dtype=float)
        return super().predict_proba(d[:, [0, 1, 2, 4]])


# ------------------------------------------------------------------------------- W-j2


class TestWj2LevelsDiffer:
    def test_the_rules_at_the_two_levels_differ_on_the_declared_share(self) -> None:
        learned, _ = _reduction("fold_evaluated", 0.5, 0.5)
        w1 = learned[0.0].data.covariates[:, 0]
        for z, threshold in zip(LEVELS, (0.0, 0.5), strict=True):
            rules = learned[z].nuisance.regimes.fold_rules
            np.testing.assert_array_equal(rules[:, 0], (w1 > threshold).astype(np.int8))
        differ = (
            learned[0.0].nuisance.regimes.fold_rules != learned[1.0].nuisance.regimes.fold_rules
        )
        assert float(np.mean(differ)) > W_J2_SHARE

    def test_the_level_one_fit_is_the_known_rule_of_its_level(self) -> None:
        learned, known = _reduction("fold_evaluated", 0.5, 0.5)
        _assert_bit_identical(
            learned[1.0].estimates[NAME], known[1.0].estimates["ey_regime[w1>0.5]"]
        )

    def test_control_a_fit_that_ignores_z_fails(self) -> None:
        """The level-0 rule held at level 1, which a rule that ignores Z would give."""
        learned, _ = _reduction("fold_evaluated", 0.5, 0.5)
        ignoring = _known_fit(0.0, outcome_learner=LevelStub(0.5))
        gap = learned[1.0].estimates[NAME].psi - ignoring[1.0].estimates["ey_regime[w1>0]"].psi
        assert abs(gap) > W_J2_GAP
        _assert_bit_identical(
            learned[0.0].estimates[NAME], ignoring[0.0].estimates["ey_regime[w1>0]"]
        )


# ------------------------------------------------------------------------------- W-j3


def _scores(result: Any, z: float) -> tuple[float, float, np.ndarray]:
    """The fold-average score with ``H`` and with ``H`` without ``1{Z = z} / q``, and the curve.

    ``H = 1{A = d} 1{Z = z} / (g(A | W) q(z | A, W))`` at the fit's bounds, with ``g`` and ``q``
    read at each row's own arm, so it holds at any number of arms.  The curve is
    ``H (Y - Qbar*) + Qbar*(d, z, W) - psi_v`` on each validation fold.
    """
    data = result.data
    nuisance = result.nuisance
    targeted = result.fluctuations["regime"].targeted
    lower, upper = result.config.g_bounds
    arms = np.asarray(nuisance.propensity.arms, dtype=float)
    a = np.asarray(data.treatment, dtype=float)
    index = np.searchsorted(arms, a)
    assert np.array_equal(arms[index], a)
    rows = np.arange(data.n)
    rule = arms[np.argmax(np.asarray(nuisance.regimes.values[:, :, 0]), axis=1)]
    by_arm = np.column_stack([np.asarray(nuisance.propensity.arm(arm)) for arm in arms])
    if arms.size == 2:
        # The binary fit bounds g(1 | W) and takes g(0 | W) as its complement.
        g1 = np.clip(by_arm[:, 1], lower, upper)
        by_arm = np.column_stack([1.0 - g1, g1])
    else:
        by_arm = np.clip(by_arm, lower, upper)
    g = by_arm[rows, index]
    density = np.asarray(nuisance.intermediate_density(z, result.config.missingness_bound))
    q = density[rows, index]
    at_level = (np.asarray(data.intermediate) == z).astype(float)
    on_rule = (a == rule).astype(float)
    h = on_rule * at_level / (g * q)
    h_mutated = on_rule / g
    y = np.asarray(nuisance.scaler.scale(data.outcome), dtype=float)
    residual = y - np.asarray(targeted.observed, dtype=float)
    q_arms = np.column_stack([np.asarray(targeted.arms[arm], dtype=float) for arm in arms])
    q_rule = q_arms[rows, np.searchsorted(arms, rule)]
    tests = [np.asarray(test) for _, test in nuisance.folds]
    curve = np.empty(data.n)
    for test in tests:
        curve[test] = (h * residual)[test] + q_rule[test] - np.mean(q_rule[test])

    def score(weights: np.ndarray) -> float:
        return float(np.mean([np.mean((weights * residual)[test]) for test in tests]))

    return score(h), score(h_mutated), curve


class TestWj3Mutation:
    @pytest.mark.parametrize("z", LEVELS)
    def test_the_score_of_the_clever_covariate_is_solved(self, z: float) -> None:
        for result in (_planted()[z], _reduction("fold_evaluated")[0][z], _three_arms()[z]):
            solved, _, _ = _scores(result, z)
            assert abs(solved) < 1e-10

    @pytest.mark.parametrize("z", LEVELS)
    def test_control_dropping_the_intermediate_factor_leaves_a_score(self, z: float) -> None:
        _, mutated, _ = _scores(_reduction("fold_evaluated")[0][z], z)
        assert abs(mutated) > W_J3_UNSOLVED

    @pytest.mark.parametrize("z", LEVELS)
    def test_control_over_three_arms_dropping_the_factor_leaves_a_score(self, z: float) -> None:
        _, mutated, _ = _scores(_three_arms()[z], z)
        assert abs(mutated) > W_J3_UNSOLVED_ARMS

    @pytest.mark.parametrize("z", LEVELS)
    def test_the_curve_and_variance_are_the_longhand_ones(self, z: float) -> None:
        result = _planted()[z]
        _, _, curve = _scores(result, z)
        tests = [np.asarray(test) for _, test in result.nuisance.folds]
        variance = np.sum([np.sum(curve[t] ** 2) / t.size**2 for t in tests]) / len(tests) ** 2
        curve = support.curve_variance(result.estimates[NAME])
        assert curve == pytest.approx(float(variance), rel=1e-12)

    def test_the_estimate_is_the_mean_of_the_fold_values(self) -> None:
        """The target V^-1 sum_v Psi_{d^z_v}: the record's fold values average to the estimate."""
        for z in LEVELS:
            result = _planted()[z]
            (split,) = result.extra["learned_rule"].splits
            assert np.mean(split.fold_estimates) == pytest.approx(
                result.estimates[NAME].psi, abs=1e-12
            )


# ------------------------------------------------------------------------------- rule L4


def _longhand_rules(result: Any, learner: Any, z: float, *, by_arm: bool = False) -> np.ndarray:
    """Refit each fold's outcome regression on its training rows and take its rule at ``z``."""
    data = result.data
    arms = data.arm_codes
    y = np.asarray(data.outcome, dtype=float)
    weights = np.asarray(data.weights, dtype=float)
    columns = []
    for train, _ in result.nuisance.folds:
        train = np.asarray(train)
        if by_arm:
            design = np.column_stack([data.covariates, data.intermediate])
            at_z = np.column_stack([data.covariates, np.full(data.n, z)])
            predictions = []
            for arm in arms:
                rows = train[np.asarray(data.treatment)[train] == arm]
                model = fit_on_rows(learner, design, y, weights, rows, "classification", None)
                predictions.append(model.predict_proba(at_z)[:, 1])
        else:
            design = data.treatment_design(include_intermediate=True)
            model = fit_on_rows(learner, design, y, weights, train, "classification", None)
            predictions = [
                model.predict_proba(data.counterfactual_design(arm, intermediate_value=z))[:, 1]
                for arm in arms
            ]
        columns.append(np.argmax(np.vstack(predictions), axis=0))
    return np.column_stack(columns).astype(np.int8)


class TestRuleL4PerLevel:
    @pytest.mark.parametrize("z", LEVELS)
    def test_the_pooled_fold_rules_are_the_longhand_refit_s(self, z: float) -> None:
        result = _planted()[z]
        np.testing.assert_array_equal(
            result.nuisance.regimes.fold_rules, _longhand_rules(result, outcome_learner(), z)
        )

    @pytest.mark.parametrize("z", LEVELS)
    def test_the_per_arm_fold_rules_are_the_longhand_refit_s(self, z: float) -> None:
        results = _by_arm()
        result = results[z]
        np.testing.assert_array_equal(
            result.nuisance.regimes.fold_rules,
            _longhand_rules(result, _per_arm_learner(), z, by_arm=True),
        )
        other = results[1.0 - z].nuisance.regimes.fold_rules
        assert float(np.mean(other != result.nuisance.regimes.fold_rules)) > LEVEL_RULE_SHARE

    @pytest.mark.parametrize("z", LEVELS)
    def test_three_arms_take_the_argmax_at_each_level(self, z: float) -> None:
        results = _three_arms()
        result = results[z]
        rules = result.nuisance.regimes.fold_rules
        np.testing.assert_array_equal(rules, _longhand_rules(result, outcome_learner(), z))
        assert set(np.unique(rules)) == {0, 1, 2}
        assert result.config.support_key.treatment == ("arms3",)
        assert result.estimates[NAME].support.label == "experimental"
        other = results[1.0 - z].nuisance.regimes.fold_rules
        assert float(np.mean(other != rules)) > ARMS_RULE_SHARE

    def test_the_realized_rule_is_the_diagonal_at_each_level(self) -> None:
        for z in LEVELS:
            result = _planted()[z]
            regimes = result.nuisance.regimes
            treated = np.asarray(regimes.values[:, 1, 0], dtype=float)
            for fold, (_, test) in enumerate(result.nuisance.folds):
                np.testing.assert_array_equal(treated[test], regimes.fold_rules[test, fold])


def _per_arm_learner() -> Pipeline:
    return Pipeline(
        [
            ("poly", PolynomialFeatures(2, interaction_only=True, include_bias=False)),
            ("fit", LogisticRegression(max_iter=5000)),
        ]
    )


@cache
def _by_arm() -> Any:
    return fit_cde(outcome_by_arm=True, outcome_learner=_per_arm_learner())


@cache
def _three_arms() -> Any:
    return fit_cde(cde_frame(600, 1, arms=3))


# ---------------------------------------------------------------------- exact law (Gateaux)


#: The observed rows of :mod:`tests.discrete_law_cde`: a complete-outcome law, exactly.
_EXACT_PROBS = exact.PROBS.copy()
_EXACT_PROBS[..., exact.UNOBSERVED] = 0.0
_EXACT_PROBS /= _EXACT_PROBS.sum()


def _exact_value(probs: Any, level: int, rule: np.ndarray, *, marginal_z: bool = False) -> Any:
    """``sum_w p(w) Qbar(d(w), z, w)``, or with ``Z`` marginalised over ``q(. | d, w)``."""
    p = probs[..., : exact.UNOBSERVED]
    p_w = p.sum(axis=(1, 2, 3))
    joint = p.sum(axis=3)
    q = p[..., exact.OBSERVED_ONE] / joint
    value = 0.0
    for w in range(3):
        a = int(rule[w])
        if marginal_z:
            share = joint[w, a] / joint[w, a].sum()
            value = value + p_w[w] * (share * q[w, a]).sum()
        else:
            value = value + p_w[w] * q[w, a, level]
    return value


def _exact_gateaux(level: int, rule: np.ndarray, point: tuple[int, ...], **kwargs: Any) -> float:
    step = 1e-30
    base = _EXACT_PROBS.astype(complex)
    mass = np.zeros_like(base)
    mass[point] = 1.0
    perturbed = (1.0 - 1j * step) * base + 1j * step * mass
    return float(np.imag(_exact_value(perturbed, level, rule, **kwargs)) / step)


@cache
def _exact_fit() -> Any:
    dgp = exact.DiscreteLaw(_EXACT_PROBS)
    frame = exact.frame()
    frame = frame.loc[frame["Delta"] == 1.0, ["W", "A", "Z", "Y"]].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InSampleLearnerWarning)
        return TMLE(
            learned_rule=LearnedRule(),
            outcome_learner=OracleDirectOutcome(dgp),
            treatment_learner=OracleTreatment(dgp),
            intermediate_learner=OracleIntermediate(dgp),
            cross_fit=False,
            simultaneous=False,
            random_state=0,
        ).fit(frame, outcome="Y", treatment="A", covariates=["W"], intermediate="Z")


class TestTheExactLaw:
    """At oracle nuisances each level's in-sample curve is the influence function of its value."""

    def _pieces(self, z: float) -> tuple[Any, np.ndarray, np.ndarray]:
        result = _exact_fit()[z]
        w = np.rint(result.data.covariates[:, 0]).astype(int)
        treated = np.asarray(result.nuisance.regimes.values[:, 1, 0], dtype=float)
        rule = np.array([treated[np.flatnonzero(w == cell)[0]] for cell in range(3)])
        return result, w, rule

    @pytest.mark.parametrize("z", LEVELS)
    def test_the_rule_is_the_best_arm_given_z(self, z: float) -> None:
        _, _, rule = self._pieces(z)
        dgp = exact.DiscreteLaw(_EXACT_PROBS)
        best = np.argmax(dgp.q[:, :, int(z)], axis=1)
        np.testing.assert_array_equal(rule, best)

    def test_the_two_levels_learn_different_rules(self) -> None:
        assert not np.array_equal(self._pieces(0.0)[2], self._pieces(1.0)[2])

    @pytest.mark.parametrize("z", LEVELS)
    def test_the_curve_is_the_gateaux_derivative_at_each_point(self, z: float) -> None:
        result, w, rule = self._pieces(z)
        data = result.data
        a = np.rint(np.asarray(data.treatment)).astype(int)
        zz = np.rint(np.asarray(data.intermediate)).astype(int)
        y = np.rint(np.asarray(data.outcome)).astype(int)
        curve = np.asarray(result.estimates[NAME].influence_curve, dtype=float)
        for point in set(zip(w, a, zz, y, strict=True)):
            rows = (w == point[0]) & (a == point[1]) & (zz == point[2]) & (y == point[3])
            expected = _exact_gateaux(int(z), rule, point)
            np.testing.assert_allclose(curve[rows], expected, atol=1e-10, rtol=0)

    @pytest.mark.parametrize("z", LEVELS)
    def test_control_the_value_that_lets_z_follow_a_is_caught(self, z: float) -> None:
        """The total-effect functional: Z drawn from q(. | d, W) instead of held at z."""
        result, w, rule = self._pieces(z)
        data = result.data
        a = np.rint(np.asarray(data.treatment)).astype(int)
        zz = np.rint(np.asarray(data.intermediate)).astype(int)
        y = np.rint(np.asarray(data.outcome)).astype(int)
        curve = np.asarray(result.estimates[NAME].influence_curve, dtype=float)
        gaps = []
        for point in set(zip(w, a, zz, y, strict=True)):
            rows = (w == point[0]) & (a == point[1]) & (zz == point[2]) & (y == point[3])
            wrong = _exact_gateaux(int(z), rule, point, marginal_z=True)
            gaps.append(float(np.max(np.abs(curve[rows] - wrong))))
        assert max(gaps) > 1e-2


# ------------------------------------------------------------------------------- refusals


class TestTheRefusals:
    @pytest.mark.parametrize(
        "rule",
        [
            LearnedRule(loss="blip", learner=LinearRegression()),
            LearnedRule(loss="weighted_classification", learner=LogisticRegression()),
        ],
        ids=["blip", "weighted_classification"],
    )
    def test_a_rule_learner_refuses_with_j2_and_the_remedy_runs(self, rule: LearnedRule) -> None:
        with pytest.raises(CapabilityError, match=r"X11 \(j2\)") as caught:
            fit_cde(learned_rule=rule)
        assert caught.value.refusal.reason is RefusalReason.IMPLEMENTATION_GAP
        assert "LearnedRule() (loss='plug_in')" in str(caught.value)
        assert "1{Z = z}" in str(caught.value)
        assert set(fit_cde()) == set(LEVELS)

    def test_missing_outcomes_keep_row_5(self) -> None:
        frame = cde_frame().assign(D=lambda d: (np.arange(len(d)) % 10 != 0).astype(int))
        frame.loc[frame["D"] == 0, "Y"] = np.nan
        with pytest.raises(CapabilityError, match="missing outcomes") as caught:
            fit_cde(frame, {**FIT, "delta": "D"})
        assert caught.value.refusal.roadmap == "F27"

    def test_strata_under_cv_evaluation_meet_the_x28_intermediate_refusal(self) -> None:
        frame = cde_frame().assign(S=lambda d: (d["W1"] > 0.3).astype(int))
        fit = {**FIT, "covariates": ["W1", "W2", "S"], "strata": "S"}
        with pytest.raises(CapabilityError, match=r"intermediate variable \(intermediate=\)"):
            fit_cde(frame, fit)
        assert set(fit_cde(frame, fit, cv_evaluation=False)) == set(LEVELS)

    def test_the_value_of_the_optimal_rule_runs_at_each_level(self) -> None:
        """X11 (f3): the optimal value at a level is the learned-rule fit renamed."""
        optimal = fit_cde(estimands=["ey_optimal_rule"])
        for z in LEVELS:
            name = "ey_optimal_rule[learned rule]"
            assert list(optimal[z].estimates) == [name]
            assert optimal[z].estimates[name].psi == _planted()[z].estimates[NAME].psi

    def test_the_bootstrap_keeps_its_row(self) -> None:
        with pytest.raises(CapabilityError, match="full-refit bootstrap"):
            fit_cde(n_bootstrap=10)

    def test_the_omitted_variable_bound_runs_at_each_level(self) -> None:
        """X11 (n2): level ``z`` reads ``1{Z = z} g*_z / (g q)``.

        ``tests/unit/test_learned_rule_bound_settings.py`` (W5) checks the representer.
        """
        for z in LEVELS:
            bound = omitted_variable_bounds(_planted()[z], NAME, cf_y=0.05, cf_d=0.05)
            assert bound.lower < bound.psi < bound.upper
            assert bound.features == ("intermediate", "learned_rule")

    def test_the_bound_runs_beside_known_regimes_for_every_name(self) -> None:
        result = fit_cde(interventions=[Static(1)])[0.0]
        for name in result.estimates:
            bound = omitted_variable_bounds(result, name, cf_y=0.05, cf_d=0.05)
            assert bound.max_bias > 0.0, name

    def test_the_e_value_refuses(self) -> None:
        from cleverly.sensitivity.evalue import evalue

        with pytest.raises(CapabilityError, match="learned-rule fit"):
            evalue(_planted()[0.0], NAME)

    def test_simulated_confounding_refuses_an_engine_fit(self) -> None:
        from cleverly.sensitivity import ConfounderStrengthGrid, simulated_confounding

        with pytest.raises(CapabilityError):
            simulated_confounding(
                _planted()[0.0],
                estimand=NAME,
                grid=ConfounderStrengthGrid(treatment=(0.0,), outcome=(0.0, 0.2)),
            )


class TestTheMethodLayerSpelling:
    """X11 (j3): ``LearnedRuleValue(intermediate=z)`` is the engine fit's level ``z``."""

    def _study(self, frame: pd.DataFrame | None = None) -> CausalStudy:
        design = PointTreatment(
            outcome="Y", treatment="A", adjustment=tuple(COVARIATES), intermediate="Z"
        )
        return CausalStudy(cde_frame() if frame is None else frame, design=design)

    def _estimate(self, z: float) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InSampleLearnerWarning)
            return (
                self._study()
                .identify(LearnedRuleValue(intermediate=z))
                .estimate(
                    outcome_learner=outcome_learner(),
                    treatment_learner=LogisticRegression(max_iter=1000),
                    intermediate_learner=LogisticRegression(max_iter=1000),
                    n_folds=5,
                    cv_evaluation=True,
                    simultaneous=False,
                    random_state=0,
                )
            )

    @pytest.mark.parametrize("z", LEVELS)
    def test_each_level_equals_the_engine_fit_bit_for_bit(self, z: float) -> None:
        engine = fit_cde()[z]
        method = self._estimate(z)
        assert method[NAME].psi == engine[NAME].psi
        assert method[NAME].std_error == engine[NAME].std_error
        np.testing.assert_array_equal(
            method.nuisance.regimes.fold_rules, engine.nuisance.regimes.fold_rules
        )

    def test_the_support_key_equals_the_engine_key(self) -> None:
        from cleverly import _support

        engine = fit_cde()[0.0]
        method = self._estimate(0.0)
        keys = [
            _support.point_key(result.estimator, result.data, (NAME,))[0]
            for result in (engine, method)
        ]
        assert keys[0] == keys[1]
        assert method.estimates[NAME].support.label == engine.estimates[NAME].support.label

    def test_the_variants_cite_the_learned_rule_item_at_a_level(self) -> None:
        """A learned rule at a level hears its own F27 reason, not the CDE's F5 reason."""
        effect = self._study().identify(LearnedRuleValue(intermediate=0.0))
        rows = {item.name: item for item in effect.available_methods()}
        assert rows["tmle"].available
        for name in ("collaborative_tmle", "drtmle"):
            assert not rows[name].available
            assert "F27" in (rows[name].reason or "")
            assert "F5" not in (rows[name].reason or "")

    def test_the_two_levels_differ(self) -> None:
        """The nonzero witness: a spelling that ignored the level would report one number."""
        assert abs(self._estimate(0.0)[NAME].psi - self._estimate(1.0)[NAME].psi) > 1e-2

    def test_the_identified_record_holds_the_assumptions_of_the_level(self) -> None:
        record = self._study().identify(LearnedRuleValue(intermediate=0.0)).identification
        text = " ".join(record.assumptions)
        assert "consistency: Y = Y(a, 0) when A = a and Z = 0" in text
        assert "Y(a, z) is independent of Z given (A, W)" in text
        assert "intermediate positivity at Z = 0" in text
        assert "intermediate variable" not in text
        plain = CausalStudy(
            cde_frame(),
            design=PointTreatment(outcome="Y", treatment="A", adjustment=tuple(COVARIATES)),
        ).identify(LearnedRuleValue())
        assert "intermediate positivity" not in " ".join(plain.identification.assumptions)
        assert plain.functional.intermediate is None

    def test_the_definition_names_the_level(self) -> None:
        assert LearnedRuleValue(intermediate=1.0).definition.endswith(
            "with the intermediate held at 1"
        )

    def test_the_declaration_refusals(self) -> None:
        study = self._study()
        with pytest.raises(CapabilityError, match="needs the level") as caught:
            study.identify(LearnedRuleValue())
        assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
        assert "LearnedRuleValue(intermediate=0)" in str(caught.value)
        plain = CausalStudy(
            cde_frame(),
            design=PointTreatment(outcome="Y", treatment="A", adjustment=tuple(COVARIATES)),
        )
        with pytest.raises(CapabilityError, match="declares none") as caught:
            plain.identify(LearnedRuleValue(intermediate=0.0))
        assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
        # Any scalar constructs; a value the column does not take is refused at
        # identification, naming the column's two values.
        with pytest.raises(DataError, match="takes the values 0 and 1"):
            study.identify(LearnedRuleValue(intermediate=0.5))
        with pytest.raises(DataError, match="one of its two values"):
            LearnedRuleValue(intermediate=(0.0, 1.0))

    def test_simulated_confounding_of_a_level_runs(self) -> None:
        """X11 (j4a): the frozen replay at the level; its witnesses are in
        ``test_simulated_confounding_learned_rule.py``."""
        from cleverly.sensitivity import ConfounderStrengthGrid, simulated_confounding

        result = self._estimate(0.0)
        grid = ConfounderStrengthGrid(treatment=(0.0,), outcome=(0.0, 0.2))
        assert result.sensitivity.capability("simulated_confounding").available
        surface = simulated_confounding(result, estimand=NAME, grid=grid)
        assert surface.complete and surface.rule_replay == "frozen"
        assert surface.intermediate_value == 0.0

    def test_a_rule_learner_keeps_its_refusal_and_the_optimal_value_identifies(self) -> None:
        study = self._study()
        for estimand in (LearnedRuleValue, OptimalRuleValue):
            with pytest.raises(CapabilityError, match=r"X11 \(j2\)"):
                study.identify(
                    estimand(
                        rule=LearnedRule(loss="blip", learner=LinearRegression()),
                        intermediate=0.0,
                    )
                )
        effect = study.identify(OptimalRuleValue(intermediate=0.0))
        assert effect.functional.target == "ey_optimal_rule"
        assert effect.functional.intermediate == 0.0


class TestTheFrozenRule:
    def test_freeze_keeps_the_level(self) -> None:
        for z in LEVELS:
            frozen = freeze_learned_rule(_planted()[z])
            assert frozen.intermediate_level == z

    def test_a_replay_at_its_level_reproduces_the_fit(self) -> None:
        result = _planted()[1.0]
        replay = frozen_rule_replay(result.estimator, freeze_learned_rule(result))
        again = replay._fit_single(result.data, intermediate_value=1.0)
        assert again.estimates[NAME].psi == pytest.approx(result.estimates[NAME].psi, abs=1e-12)
        line = again.extra["learned_rule"].describe()
        assert "holds the intermediate at Z = 1, where the original fit learned it" in line
        assert "reads the outcome regression" not in line
        assert (
            "reads the outcome regression at that level" in result.extra["learned_rule"].describe()
        )

    def test_a_replay_at_another_level_refuses(self) -> None:
        result = _planted()[1.0]
        replay = frozen_rule_replay(result.estimator, freeze_learned_rule(result))
        with pytest.raises(CapabilityError, match="Each level of the intermediate"):
            replay._fit_single(result.data, intermediate_value=0.0)
        refusal = frozen_level_refusal(replay.learned_rule, None)
        assert refusal is not None
        assert "no intermediate" in refusal.condition

    def test_fit_with_intermediate_refuses_a_frozen_rule(self) -> None:
        result = _planted()[1.0]
        replay = frozen_rule_replay(result.estimator, freeze_learned_rule(result))
        with pytest.raises(CapabilityError, match="every level"):
            replay.fit(cde_frame(), **FIT)

    def test_the_stability_tests_run_on_a_level(self) -> None:
        outcome = refute(
            _planted()[0.0], estimand=NAME, tests=("random_common_cause", "subset"), n_replicates=2
        )
        assert [test.name for test in outcome.tests] == ["random_common_cause", "subset"]


def strong_z_frame(n: int = 600, seed: int = 0, *, z_slope: float = -0.4) -> pd.DataFrame:
    """The fixture law with ``logit Qbar0 = -1 + 0.5 W1 + 2.5 Z + A (0.1 + W1 - 0.9 Z)``.

    ``Z`` moves ``Y`` strongly given ``W``, so the value of every rule at level ``z`` under the
    placebo law, ``E_W E(Y | Z = z, W)``, is far from the outcome mean ``E[Y]``.
    """
    rng = np.random.default_rng(seed)
    w1 = rng.uniform(-1.0, 1.0, n)
    w2 = rng.binomial(1, 0.5, n).astype(float)
    a = rng.binomial(1, expit(0.3 * w1 - 0.2 * w2)).astype(float)
    z = rng.binomial(1, expit(0.2 + 0.6 * a + z_slope * w1)).astype(float)
    y = rng.binomial(1, expit(-1.0 + 0.5 * w1 + 2.5 * z + a * (0.1 + w1 - 0.9 * z))).astype(float)
    return pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Z": z, "Y": y})


def strong_z_confounded_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """:func:`strong_z_frame` with ``logit P(Z = 1 | A, W) = 0.2 + 0.6 A - 1.5 W1``.

    ``W1`` moves ``Z`` strongly, so the placebo value ``E_W E(Y | Z = z, W)`` differs from the
    unadjusted ``E(Y | Z = z)``; on :func:`strong_z_frame` they are close.
    """
    return strong_z_frame(n, seed, z_slope=-1.5)


def _strong_z_placebo_values(
    n: int = 400_000, *, z_slope: float = -0.4, stratum: float | None = None
) -> tuple[float, dict[float, float], dict[float, float]]:
    """``E[Y]``, ``E_W E(Y | Z = z, W)`` and ``E(Y | Z = z)`` at each level of the strong-Z law.

    The placebo permutes ``A`` alone, so ``E(Y | Z = z, W)`` mixes the arms with
    ``P(A = a | Z = z, W)``.  Each is exact given ``W``, averaged over a large draw of ``W``,
    inside the stratum ``S = 1{W1 > 0}`` equal to ``stratum`` when it is given.
    """
    rng = np.random.default_rng(1)
    w1 = rng.uniform(-1.0, 1.0, n)
    if stratum is not None:
        w1 = rng.uniform(0.0, 1.0, n) - (1.0 - stratum)
    w2 = rng.binomial(1, 0.5, n).astype(float)
    g = expit(0.3 * w1 - 0.2 * w2)

    def q1(a: float) -> np.ndarray:
        return expit(0.2 + 0.6 * a + z_slope * w1)

    def qbar(a: float, z: float) -> np.ndarray:
        return expit(-1.0 + 0.5 * w1 + 2.5 * z + a * (0.1 + w1 - 0.9 * z))

    mean = 0.0
    values = {}
    unadjusted = {}
    for z in LEVELS:
        joint = {a: (g if a else 1.0 - g) * (q1(a) if z else 1.0 - q1(a)) for a in (0.0, 1.0)}
        numerator = sum(joint[a] * qbar(a, z) for a in joint)
        mean += float(np.mean(numerator))
        values[z] = float(np.mean(numerator / (joint[0.0] + joint[1.0])))
        unadjusted[z] = float(np.mean(numerator) / np.mean(joint[0.0] + joint[1.0]))
    return mean, values, unadjusted


@cache
def _strong_z() -> Any:
    """The learner fit beside ``always 1`` on :func:`strong_z_frame`, at both levels."""
    return fit_cde(strong_z_frame(), interventions=[Static(1)])


#: The declared gap between ``E[Y]`` and the placebo value at each level on both strong-Z laws
#: (observed 0.17 to 0.27).
STRONG_Z_GAP = 0.1
#: The declared gap between the two levels' placebo values (observed 0.44 and 0.41).
STRONG_Z_LEVEL_GAP = 0.3
#: The declared gap between the placebo value and ``E(Y | Z = z)`` on the confounded law
#: (observed 0.051 and 0.046); on :func:`strong_z_frame` they are 0.016 and 0.008 apart.
CONFOUNDED_GAP = 0.03
CONTRAST = "ate_learned_rule[learned rule vs always 1]"
#: The level-reference sentences the detail and the condition carry (plan 3.5).
LEVEL_SENTENCE = (
    "The reference is the TMLE of E_W E(Y | Z = z, W) with the intermediate as the treatment"
)
#: What the reading of an estimated reference never states (review r2 findings 1 and 4).
EXACT_WORDS = ("exact null", "degrees of freedom", "p-value")


def _derived_fit(frame: pd.DataFrame, fit: dict[str, Any], **overrides: Any) -> Any:
    """The manual TMLE of ``ey`` with ``Z`` as the treatment on ``(W, Z, Y)``."""
    columns = {key: value for key, value in fit.items() if key not in ("treatment", "intermediate")}
    settings = {
        "learned_rule": None,
        "estimands": ("ey",),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "intermediate_learner": None,
        "simultaneous": False,
        **overrides,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InSampleLearnerWarning)
        return cde_tmle(**settings).fit(frame.drop(columns="A"), treatment="Z", **columns)[None]


class TestThePlaceboWithAnIntermediate:
    """The placebo at a level reads against the estimated ``E_W E(Y | Z = z, W)``."""

    @pytest.mark.parametrize("z_slope", [-0.4, -1.5], ids=["strong_z", "confounded"])
    def test_the_law_has_teeth(self, z_slope: float) -> None:
        """W-p1."""
        mean, values, unadjusted = _strong_z_placebo_values(z_slope=z_slope)
        for z in LEVELS:
            assert abs(values[z] - mean) > STRONG_Z_GAP
            if z_slope == -1.5:
                assert abs(values[z] - unadjusted[z]) > CONFOUNDED_GAP
        assert abs(values[0.0] - values[1.0]) > STRONG_Z_LEVEL_GAP

    @pytest.mark.parametrize("z", LEVELS)
    @pytest.mark.parametrize("cv_evaluation", [True, False], ids=["fold", "stacked"])
    def test_the_reference_is_the_derived_tmle(self, z: float, cv_evaluation: bool) -> None:
        """W-p2: the reference is the manual fit on ``(W, Z, Y)``, bit for bit."""
        frame = strong_z_frame()
        result = fit_cde(frame, cv_evaluation=cv_evaluation)[z]
        manual = _derived_fit(frame, FIT, cv_evaluation=cv_evaluation)
        assert level_reference(result, NAME) == manual.estimates[f"ey[{z:g}]"].psi

    def test_with_repeats_the_reference_is_the_mean_of_the_splits(self) -> None:
        """W-p2 at ``repeats=3``: the mean of the split estimates, as the fit combines them, and
        not the derived fit's own estimate, the median."""
        frame = strong_z_frame()
        result = fit_cde(frame, repeats=3)[1.0]
        manual = _derived_fit(frame, FIT, repeats=3)
        splits = [repeat.psi["ey[1]"] for repeat in manual.repeats]
        assert len(splits) == 3
        reference = level_reference(result, NAME)
        assert reference == pytest.approx(float(np.mean(splits)), abs=1e-12)
        assert abs(reference - float(np.median(splits))) > 1e-5

    def test_the_weighted_reference_is_the_weighted_derived_tmle(self) -> None:
        frame = strong_z_frame().assign(w=lambda d: 1.0 + 0.8 * d["W1"])
        fit = {**FIT, "weights": "w"}
        result = fit_cde(frame, fit)[1.0]
        manual = _derived_fit(frame, fit)
        assert level_reference(result, NAME) == manual.estimates["ey[1]"].psi
        assert level_reference(result, NAME) != level_reference(fit_cde(frame)[1.0], NAME)

    def test_each_stratum_alias_reads_its_own_stratum_by_code(self) -> None:
        """W-p2: the first row is in ``W2 = 1``, so the fit's code 0 is ``W2=1.0``."""
        frame = strong_z_frame()
        first = frame.index[frame["W2"] == 1][0]
        frame = pd.concat([frame.loc[[first]], frame.drop(index=first)]).reset_index(drop=True)
        assert frame["W2"].iloc[0] == 1.0
        result = fit_cde(frame, STRATA_FIT, cv_evaluation=False)[0.0]
        derived = level_reference_data(result)
        np.testing.assert_array_equal(derived.strata, result.data.strata)
        assert result.data.stratum_label(0) == "W2=1.0"
        for code in range(result.data.n_strata):
            assert derived.stratum_label(code) == result.data.stratum_label(code)
        manual = _derived_fit(frame, STRATA_FIT, cv_evaluation=False)
        for code in range(result.data.n_strata):
            label = result.data.stratum_label(code)
            assert level_reference(result, f"{NAME}[{label}]") == (
                manual.estimates[f"ey[0][{label}]"].psi
            )
        assert level_reference(result, NAME) == manual.estimates["ey[0]"].psi

    @pytest.mark.parametrize(
        "frame",
        [
            strong_z_frame().assign(A=lambda d: d["A"].map({0.0: "control", 1.0: "treated"})),
            cde_frame(600, 0, arms=3),
        ],
        ids=["labelled_treatment", "three_arms"],
    )
    def test_the_derived_design_carries_z_alone(self, frame: pd.DataFrame) -> None:
        """W-p2, review finding 1: the reference reads Z's codes, not A's labels or arms."""
        result = fit_cde(frame)[1.0]
        derived = level_reference_data(result)
        assert derived.treatment_name == "Z"
        assert tuple(derived.arm_codes) == (0.0, 1.0)
        assert str(derived.arm_label(1.0)) == "1"
        assert derived.treatment_covariate_names is None
        assert level_reference(result, NAME) == _derived_fit(frame, FIT).estimates["ey[1]"].psi

    def test_the_reference_is_consistent_and_the_mutations_are_not(self) -> None:
        """W-p3: at n = 20,000 within 3 SEs of the law's value; each mutation misses it."""
        frame = strong_z_confounded_frame(20_000, 3)
        result = fit_cde(frame, cv_evaluation=False, n_folds=2)
        _, values, unadjusted = _strong_z_placebo_values(z_slope=-1.5)
        for z in LEVELS:
            reference = level_reference(result[z], NAME)
            manual = _derived_fit(frame, FIT, cv_evaluation=False, n_folds=2)
            std_error = manual.estimates[f"ey[{z:g}]"].std_error
            assert abs(reference - values[z]) < 3 * std_error
            mutations = {
                "outcome mean": float(np.mean(frame["Y"])),
                "unadjusted": float(np.mean(frame.loc[frame["Z"] == z, "Y"])),
                "other level": level_reference(result[1.0 - z], NAME),
            }
            for name, value in mutations.items():
                assert abs(value - values[z]) > 5 * std_error, name
            assert abs(unadjusted[z] - values[z]) > CONFOUNDED_GAP

    def test_a_weighted_or_stratum_mutation_misses_its_value(self) -> None:
        """W-p3: the unweighted reference on a weighted fit, the marginal one for a stratum."""
        frame = strong_z_frame(20_000, 4).assign(w=lambda d: np.exp(1.5 * d["W1"]))
        weighted = fit_cde(frame, {**FIT, "weights": "w"}, cv_evaluation=False, n_folds=2)[1.0]
        plain = fit_cde(frame, cv_evaluation=False, n_folds=2)[1.0]
        gap = abs(level_reference(weighted, NAME) - level_reference(plain, NAME))
        assert gap > 0.02
        frame = frame.assign(S=lambda d: (d["W1"] > 0).astype(float))
        fit = {**FIT, "covariates": [*COVARIATES, "S"], "strata": ["S"]}
        strata = fit_cde(frame, fit, cv_evaluation=False, n_folds=2)[1.0]
        marginal = level_reference(strata, NAME)
        for stratum in (0.0, 1.0):
            _, values, _ = _strong_z_placebo_values(stratum=stratum)
            reference = level_reference(strata, f"{NAME}[S={stratum}]")
            assert abs(reference - values[1.0]) < 0.02
            assert abs(marginal - values[1.0]) > 0.05

    @pytest.mark.parametrize("z", LEVELS)
    def test_the_reading_is_centred_and_descriptive(self, z: float) -> None:
        """W-p4: a single-seed witness of the reference's direction, not calibration."""
        from cleverly.validation._readings import placebo_reading

        result = fit_cde(strong_z_frame(2_000, 0), cv_evaluation=False)[z]
        test = refute(
            result, estimand=NAME, tests=["placebo"], n_replicates=20, random_state=0
        ).tests[0]
        reference = level_reference(result, NAME)
        assert -3.0 <= test.statistic <= 3.0
        against_mean = placebo_reading(
            [value - float(np.mean(result.data.outcome)) for value in test.values],
            std_error=result.estimates[NAME].plugin_std_error,
            plugin_std_errors=test.standard_errors,
            scale=result.estimates[NAME].psi,
        )
        assert abs(against_mean.t) > 10.0
        assert test.passed is None
        assert test.expectation == f"~ {reference:g} (estimated)"
        assert test.statistic_pvalue is None
        assert f"beside the estimated reference {reference:.5g}" in test.detail
        assert LEVEL_SENTENCE in test.detail
        assert any(LEVEL_SENTENCE in condition for condition in test.conditions)
        for text in (test.detail, *test.conditions):
            for word in EXACT_WORDS:
                assert word not in text

    def test_control_without_an_intermediate_keeps_the_exact_null(self) -> None:
        frame = strong_z_frame()
        fit = {key: value for key, value in FIT.items() if key != "intermediate"}
        result = fit_cde(frame, {**fit, "covariates": [*COVARIATES, "Z"]})[None]
        assert _placebo_null(result, NAME) == pytest.approx(float(np.mean(frame["Y"])))
        test = refute(result, estimand=NAME, tests=["placebo"], n_replicates=3).tests[0]
        assert "exact null" in test.detail
        assert test.statistic_pvalue is not None

    @pytest.mark.parametrize("z", LEVELS)
    @pytest.mark.parametrize("name", [NAME, "ey_known_regime[always 1]"])
    def test_each_level_alias_reads_its_own_reference(self, z: float, name: str) -> None:
        """W-p5."""
        result = _strong_z()[z]
        assert refute_refusal(result, estimand=name, tests=("placebo",)) is None
        test = refute(result, estimand=name, tests=["placebo"], n_replicates=2).tests[0]
        assert test.expectation == f"~ {level_reference(result, name):g} (estimated)"

    def test_the_optimal_value_and_the_stratum_aliases_read_their_own(self) -> None:
        optimal = fit_cde(strong_z_frame(), estimands=["ey_optimal_rule"])[0.0]
        name = "ey_optimal_rule[learned rule]"
        test = refute(optimal, estimand=name, tests=["placebo"], n_replicates=2).tests[0]
        assert test.expectation == f"~ {level_reference(optimal, name):g} (estimated)"
        strata = fit_cde(strong_z_frame(), STRATA_FIT, cv_evaluation=False)[1.0]
        references = set()
        for alias in (f"{NAME}[W2=0.0]", f"{NAME}[W2=1.0]"):
            test = refute(strata, estimand=alias, tests=["placebo"], n_replicates=2).tests[0]
            references.add(level_reference(strata, alias))
            assert test.expectation == f"~ {level_reference(strata, alias):g} (estimated)"
        assert len(references) == 2

    def test_the_contrast_placebo_runs_against_zero(self) -> None:
        result = _strong_z()[1.0]
        assert _placebo_null(result, CONTRAST) == 0.0
        assert refute_refusal(result, estimand=CONTRAST, tests=("placebo",)) is None
        test = refute(result, estimand=CONTRAST, tests=["placebo"], n_replicates=3).tests[0]
        assert abs(float(np.mean(test.values))) < 0.1

    def test_an_empty_level_in_a_stratum_refuses_with_r3(
        self, spy: list[int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """W-p6, the data source: the study at level 0 runs, and its placebo refuses."""
        study = CausalStudy(stratum_cut_frame(), design=_design(strata=True))
        result = study.identify(LearnedRuleValue(intermediate=0.0)).estimate(**_options(**_spied()))
        assert refute_refusal(result, estimand=NAME, tests=("placebo",)) is None
        SpyLogistic.calls.clear()
        monkeypatch.setattr(type(result.estimator), "refit", lambda *_a, **_k: pytest.fail("refit"))
        with pytest.raises(CapabilityError) as caught:
            refute(result, estimand=NAME, tests=["placebo"], n_replicates=2)
        refusal = caught.value.refusal
        assert refusal.condition.startswith(f"the placebo of {NAME!r} reads its refits")
        assert "baseline stratum W2=1.0 contains no positive-weight observations" in (
            refusal.condition
        )
        assert "arm(s) [1]" in refusal.condition
        assert "tests=('random_common_cause', 'subset')" in str(refusal.alternative)
        assert spy == []

    def test_control_without_the_data_check_a_learner_runs(
        self, spy: list[int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """W-p6's mutation: the derived fit raises its own refusal after learners ran."""
        from cleverly.validation import _level_placebo

        study = CausalStudy(stratum_cut_frame(), design=_design(strata=True))
        result = study.identify(LearnedRuleValue(intermediate=0.0)).estimate(**_options(**_spied()))
        monkeypatch.setattr(_level_placebo, "_absent_level", lambda *_args: None)
        SpyLogistic.calls.clear()
        with pytest.raises(DataError, match="contains no positive-weight observations"):
            refute(result, estimand=NAME, tests=["placebo"], n_replicates=2)
        assert spy != []

    @pytest.mark.parametrize("source", ["build", "preflight"])
    def test_the_defensive_sources_refuse_with_r3_on_the_row_and_the_call(
        self, source: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """W-p6: both defensive sources reach the capability row's request rule too."""
        from cleverly._refusal import Refusal
        from cleverly.validation import _level_placebo

        result = _strong_z()[1.0]
        if source == "build":

            def refused(*_args: Any, **_kwargs: Any) -> Any:
                raise DataError("a planted build refusal")

            monkeypatch.setattr(_level_placebo.CausalData, "from_arrays", refused)
            text = "a planted build refusal"
        else:
            refusal = Refusal(RefusalReason.INVALID_DECLARATION, "a planted preflight refusal")
            monkeypatch.setattr(TMLE, "_refit_configuration_refusal", lambda self, data: refusal)
            text = "a planted preflight refusal"
        row = refute_refusal(result, estimand=NAME, tests=("placebo",))
        assert row is not None and row.condition.endswith(text)
        with pytest.raises(CapabilityError, match=text):
            refute(result, estimand=NAME, tests=["placebo"], n_replicates=2)

    def test_the_default_tests_run_on_a_level(self) -> None:
        """W-p7."""
        report = refute(_strong_z()[1.0], estimand=NAME, n_replicates=2)
        assert [test.name for test in report.tests] == [
            "placebo",
            "random_common_cause",
            "subset",
        ]


# -------------------------------------------------------------------- label and compositions


class TestTheLabel:
    def test_every_level_reads_supported_from_t47(self) -> None:
        """The fold-evaluated fit on rows matches the row the ``learned-rule-intermediate``
        study registered, at each level."""
        for z in LEVELS:
            result = _planted()[z]
            key = result.config.support_key
            assert key.missing == ("intermediate",)
            assert key.family == frozenset({"P11"})
            assert key.splitting == ("fold_evaluated",)
            support = result.estimates[NAME].support
            assert support.label == "supported"
            assert support.row == "T47"

    def test_the_known_rule_reads_supported_from_t48(self) -> None:
        """The known rule through the same fold-evaluated controlled-direct-effect path matches
        the study's second row, at each level; its in-sample fit matches no row."""
        known = _known_fit(0.0)
        in_sample = _known_fit(0.0, cross_fit=False, cv_evaluation=False)
        for z in LEVELS:
            key = known[z].config.support_key
            assert key.family == frozenset({"P5"})
            assert key.missing == ("intermediate",)
            support = known[z].estimates["ey_regime[w1>0]"].support
            assert (support.label, support.row) == ("supported", "T48")
            assert in_sample[z].estimates["ey_regime[w1>0]"].support.row is None

    @pytest.mark.parametrize(
        ("fit", "settings"),
        [
            ({"weights": "WT"}, {}),
            ({"id": "C"}, {}),
            ({}, {"outcome_by_arm": True}),
            ({}, {"cv_evaluation": False}),
            ({}, {"cross_fit": False, "cv_evaluation": False}),
            ({}, {"targeting_scheme": "fold"}),
            ({}, {"repeats": 2}),
            ({"treatment_probabilities": "G"}, {}),
        ],
        ids=[
            "weights",
            "clusters",
            "by_arm",
            "stacked",
            "in_sample",
            "fold_targeted",
            "repeats",
            "known_mechanism",
        ],
    )
    def test_each_admitted_composition_runs_experimental(
        self, fit: dict[str, Any], settings: dict[str, Any]
    ) -> None:
        rng = np.random.default_rng(7)
        frame = cde_frame()
        frame = frame.assign(
            WT=rng.uniform(0.5, 1.5, 400),
            C=np.arange(400) % 80,
            G=expit(0.3 * frame["W1"] - 0.2 * frame["W2"]),
        )
        if "treatment_probabilities" in fit:
            g1 = frame["G"].to_numpy()
            fit = {"treatment_probabilities": np.column_stack([1.0 - g1, g1])}
        results = fit_cde(frame, {**FIT, **fit}, **settings)
        for z in LEVELS:
            result = results[z]
            key = result.config.support_key
            assert key.missing == ("intermediate",)
            assert result.estimates[NAME].support.label == "experimental"
            assert result.extra["learned_rule"].intermediate_level == z
        key = results[0.0].config.support_key
        if "weights" in fit:
            assert key.weighting != "none"
        if "id" in fit:
            assert key.dependence != "iid"
        if "treatment_probabilities" in fit:
            assert "known_mechanism" in key.qualifiers


# ---------------------------------------------------------------------- record and persistence


class TestTheRecord:
    def test_each_level_has_its_own_record(self) -> None:
        results = _planted()
        records = [results[z].extra["learned_rule"] for z in LEVELS]
        assert [record.intermediate_level for record in records] == list(LEVELS)
        assert {record.intermediate_name for record in records} == {"Z"}
        shares = [record.splits[0].arm_shares for record in records]
        assert shares[0] != shares[1]

    def test_the_summary_names_the_level(self) -> None:
        for z in LEVELS:
            result = _planted()[z]
            line = result.extra["learned_rule"].describe()
            assert f"Every rule holds the intermediate at Z = {z:g}" in line
            assert "not the best pair of treatment and intermediate" in line
            assert line in result.summary(detail="full").section("Method details").lines

    def test_a_fit_without_an_intermediate_names_no_level(self) -> None:
        frame = cde_frame()
        result = fit_cde(frame, {k: v for k, v in FIT.items() if k != "intermediate"})
        record = result.single().extra["learned_rule"]
        assert record.intermediate_level is None
        assert "intermediate" not in record.describe()

    @pytest.mark.parametrize("route", ["save", "dumps"])
    def test_a_round_trip_keeps_each_level(self, route: str, tmp_path: Any) -> None:
        for z in LEVELS:
            result = _planted()[z]
            if route == "save":
                path = tmp_path / f"level{z:g}.cleverly"
                result.save(path)
                back = load(path)
            else:
                back = loads(dumps(result))
            assert back.intermediate_value == z
            assert back.extra["learned_rule"] == result.extra["learned_rule"]
            np.testing.assert_array_equal(
                back.nuisance.regimes.fold_rules, result.nuisance.regimes.fold_rules
            )
            assert back.estimates[NAME].psi == result.estimates[NAME].psi

    def test_retarget_reads_the_level_s_saved_rule(self) -> None:
        for z in LEVELS:
            result = _planted()[z]
            estimates, _ = result.estimator.retarget(
                result.data, result.nuisance, estimands=[NAME.split("[")[0]], intermediate_value=z
            )
            assert estimates[NAME].psi == pytest.approx(result.estimates[NAME].psi, abs=1e-12)

    def test_the_nuisances_carry_one_regime_set_per_level(self) -> None:
        nuisance = _planted()[0.0].nuisance
        assert set(nuisance.regimes_by_level) == set(LEVELS)
        assert nuisance.fold_plug_in_rules_by_level == {}
        for z in LEVELS:
            np.testing.assert_array_equal(
                nuisance.at_level(z).regimes.fold_rules,
                _planted()[z].nuisance.regimes.fold_rules,
            )


# ------------------------------------------------------------------- R6, an empty level cell


class SpyLogistic(LogisticRegression):
    """A logistic regression that records each fit, so a test sees whether a learner ran."""

    calls: ClassVar[list[int]] = []

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> SpyLogistic:
        SpyLogistic.calls.append(len(y))
        return super().fit(X, y, sample_weight=sample_weight)


def _spied() -> dict[str, Any]:
    """The learners of :func:`cde_tmle` with every fit recorded on :class:`SpyLogistic`."""
    return {
        "outcome_learner": Pipeline(
            [
                ("poly", PolynomialFeatures(2, interaction_only=True, include_bias=False)),
                ("fit", SpyLogistic(max_iter=5000)),
            ]
        ),
        "treatment_learner": SpyLogistic(max_iter=1000),
        "intermediate_learner": SpyLogistic(max_iter=1000),
    }


@pytest.fixture
def spy() -> list[int]:
    """The fits of :class:`SpyLogistic` made in this test."""
    SpyLogistic.calls.clear()
    return SpyLogistic.calls


#: R6's condition, the arm, the scope and the level each in its own group.
R6 = (
    r"the fit at Z = (?P<z>[01]) reads E\(Y \| A = (?P<arm>[01]), Z = [01], W\), and "
    r"(?P<scope>the sample|baseline stratum W2=[01]\.0) contains no positive-weight observation"
    r"(?P<observed> with an observed outcome)? with A = [01] and Z = [01]; the value at this "
    r"level is not identified there"
)
STRATA_FIT = {**FIT, "strata": ["W2"]}
#: The stacked report: the fold-evaluated report refuses strata with an intermediate (X28).
STACKED = {"cv_evaluation": False}


def _assert_equal(a: Any, b: Any) -> None:
    """Two estimates with the same point, variance and curve at ``abs=1e-12``."""
    assert a.psi == pytest.approx(b.psi, abs=1e-12)
    assert a.variance == pytest.approx(b.variance, abs=1e-12)
    np.testing.assert_allclose(a.influence_curve, b.influence_curve, rtol=0.0, atol=1e-12)


def _r6(caught: Any, *, z: str, arm: str, scope: str) -> str:
    """Assert ``caught`` is R6 at level ``z`` naming ``arm`` and ``scope``; return its remedy."""
    assert isinstance(caught.value, DataError)
    found = re.search(R6, str(caught.value))
    assert found is not None, str(caught.value)
    assert (found["z"], found["arm"], found["scope"]) == (z, arm, scope)
    return str(caught.value.refusal.alternative)


def stratum_cut_frame(n: int = 800, seed: int = 0) -> pd.DataFrame:
    """Probe 8 part 1: :func:`cde_frame` with ``Z = 0`` on every ``W2 = 1`` row."""
    frame = cde_frame(n, seed).copy()
    frame.loc[frame["W2"] == 1, "Z"] = 0.0
    return frame


def cut_frame(arm: float, n: int = 800, seed: int = 0) -> pd.DataFrame:
    """:func:`cde_frame` with ``Z = 0`` on every row of arm ``arm``: no (arm, Z = 1) row."""
    frame = cde_frame(n, seed).copy()
    frame.loc[frame["A"] == arm, "Z"] = 0.0
    return frame


def _design(*, strata: bool = False, missingness: str | None = None) -> PointTreatment:
    return PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=tuple(COVARIATES),
        intermediate="Z",
        strata=("W2",) if strata else (),
        missingness=missingness,
    )


def _options(**overrides: Any) -> dict[str, Any]:
    """The study options that match :func:`cde_tmle` under the stacked report."""
    options: dict[str, Any] = {
        "outcome_learner": outcome_learner(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "intermediate_learner": LogisticRegression(max_iter=1000),
        "n_folds": 5,
        "simultaneous": False,
        "random_state": 0,
        "cv_evaluation": False,
    }
    options.update(overrides)
    return options


def _unchecked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove R6, which leaves the fit of 415fca9 (the base reproduces it bit for bit)."""
    monkeypatch.setattr(TMLE, "_refuse_absent_cells", lambda self, *args, **kwargs: None)


class TestTheEmptyLevelCell:
    """R6: a level fit that reads an empty (arm, Z = z) cell refuses, before any learner."""

    @pytest.mark.parametrize(
        "overrides",
        [
            {},
            {"interventions": [Static(1)]},
            {"learned_rule": None, "interventions": [Static(1)]},
            {"learned_rule": None, "estimands": ("ey", "ate")},
        ],
        ids=["learned", "learned_beside_static", "known", "arms"],
    )
    def test_fit_refuses_the_stratum_before_any_learner(
        self, overrides: dict[str, Any], spy: list[int]
    ) -> None:
        """W-r6-1: probe 8 part 1, stacked report."""
        with pytest.raises(DataError) as caught:
            fit_cde(stratum_cut_frame(), STRATA_FIT, **STACKED, **_spied(), **overrides)
        remedy = _r6(caught, z="1", arm="0", scope="baseline stratum W2=1.0")
        assert "intermediate=0" in remedy and "TMLE.refit(data, intermediate_value=0)" in remedy
        assert "drop or merge the stratum" in remedy
        assert spy == []

    def test_a_recoded_column_names_its_own_values(self, spy: list[int]) -> None:
        """The refusal and its remedy name the column's values on a 1/2 column, codes only
        where the engine takes a code (``intermediate_value=``)."""
        frame = stratum_cut_frame()
        frame["Z"] = frame["Z"] + 1.0
        with pytest.raises(DataError) as caught:
            fit_cde(frame, STRATA_FIT, **STACKED, **_spied())
        message = str(caught.value)
        assert message.startswith("the fit at Z = 2 reads E(Y | A = 0, Z = 2, W)")
        assert "with A = 0 and Z = 2;" in message
        remedy = str(caught.value.refusal.alternative)
        assert "intermediate=1 or" in remedy
        assert "TMLE.refit(data, intermediate_value=0)" in remedy
        assert spy == []

    def test_planned_fits_refuse_the_stratum(self) -> None:
        with pytest.raises(DataError, match=R6):
            cde_tmle(**STACKED)._planned_fits(stratum_cut_frame(), **STRATA_FIT)

    def test_the_study_answers_level_0_and_refuses_level_1(
        self, spy: list[int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """W-r6-1: level 0 is identified and equals level 0 of the two-level fit of 415fca9."""
        study = CausalStudy(stratum_cut_frame(), design=_design(strata=True))
        with pytest.raises(DataError) as caught:
            study.identify(LearnedRuleValue(intermediate=1.0)).estimate(**_options(**_spied()))
        remedy = _r6(caught, z="1", arm="0", scope="baseline stratum W2=1.0")
        assert remedy.startswith("Drop or merge the stratum")
        assert spy == []
        with pytest.raises(DataError, match=R6):
            study.identify(LearnedRuleValue(intermediate=1.0)).planned_fits(**_options())
        level = study.identify(LearnedRuleValue(intermediate=0.0)).estimate(**_options())
        _unchecked(monkeypatch)
        shipped = fit_cde(stratum_cut_frame(), STRATA_FIT, **STACKED)
        # 415fca9 reports 0.5532 marginal and 0.5248 for W2=1 at Z = 1 (probe 8), the latter
        # the outcome learner's extrapolation to a cell with no row.
        assert shipped[0.0].estimates[NAME].psi == pytest.approx(0.5532, abs=1e-3)
        assert shipped[1.0].estimates[f"{NAME}[W2=1.0]"].psi == pytest.approx(0.5248, abs=1e-3)
        assert set(level.estimates) == set(shipped[0.0].estimates)
        for name, estimate in level.estimates.items():
            _assert_equal(estimate, shipped[0.0].estimates[name])

    def test_refit_refuses_level_1_and_runs_level_0(self, spy: list[int]) -> None:
        study = CausalStudy(stratum_cut_frame(), design=_design(strata=True))
        result = study.identify(LearnedRuleValue(intermediate=0.0)).estimate(**_options())
        engine = cde_tmle(**STACKED, **_spied())
        with pytest.raises(DataError) as caught:
            engine.refit(result.data, intermediate_value=1.0)
        assert _r6(caught, z="1", arm="0", scope="baseline stratum W2=1.0").startswith("Drop")
        with pytest.raises(DataError, match=R6):
            engine._planned_refit(result.data, intermediate_value=1.0)
        assert spy == []
        assert engine.refit(result.data, intermediate_value=0.0).estimates[NAME].psi > 0.0

    def test_fit_refuses_the_sample_and_the_study_answers_level_0(self, spy: list[int]) -> None:
        """W-r6-2: probe 8 part 2, no strata and no (A = 1, Z = 1) row."""
        with pytest.raises(DataError) as caught:
            fit_cde(cut_frame(1.0), **STACKED, **_spied())
        remedy = _r6(caught, z="1", arm="1", scope="the sample")
        assert remedy.endswith("or collect rows in the empty cell.")
        assert spy == []
        study = CausalStudy(cut_frame(1.0), design=_design())
        level = study.identify(LearnedRuleValue(intermediate=0.0)).estimate(**_options())
        assert level.estimates[NAME].psi == pytest.approx(0.5451295589103848, abs=1e-3)

    def test_one_row_of_each_arm_in_the_cell_passes(self, spy: list[int]) -> None:
        """W-r6-3: the boundary is nonzero."""
        frame = stratum_cut_frame()
        for arm in (0.0, 1.0):
            row = frame.index[(frame["W2"] == 1) & (frame["A"] == arm)][0]
            frame.loc[row, "Z"] = 1.0
        assert set(fit_cde(frame, STRATA_FIT, **STACKED, **_spied())) == set(LEVELS)
        assert spy != []

    def test_a_stratum_with_only_arm_0_at_level_1_names_arm_1(self) -> None:
        """W-r6-3: a check that read ``Z`` alone would pass this table."""
        frame = cde_frame(800, 0).copy()
        frame.loc[(frame["W2"] == 1) & (frame["A"] == 1), "Z"] = 0.0
        assert ((frame["W2"] == 1) & (frame["Z"] == 1)).sum() > 0
        with pytest.raises(DataError) as caught:
            fit_cde(frame, STRATA_FIT, **STACKED)
        _r6(caught, z="1", arm="1", scope="baseline stratum W2=1.0")

    def test_a_zero_weight_row_does_not_fill_the_cell(self) -> None:
        """W-r6-3: only positive-weight rows identify a weighted fit's cell."""
        frame = cut_frame(1.0).assign(w=1.0)
        row = frame.index[frame["A"] == 1][0]
        frame.loc[row, ["Z", "w"]] = [1.0, 0.0]
        with pytest.raises(DataError) as caught:
            fit_cde(frame, {**FIT, "weights": "w"}, **STACKED)
        _r6(caught, z="1", arm="1", scope="the sample")
        frame.loc[row, "w"] = 1.0
        assert set(fit_cde(frame, {**FIT, "weights": "w"}, **STACKED)) == set(LEVELS)

    def test_a_configuration_refusal_comes_first_on_every_path(self) -> None:
        """W-r6-4: the X28 refusal keeps its text beside an empty cell."""
        x28 = "cv_evaluation=True with baseline strata reports"
        with pytest.raises(CapabilityError, match=x28):
            fit_cde(stratum_cut_frame(), STRATA_FIT)
        study = CausalStudy(stratum_cut_frame(), design=_design(strata=True))
        for z in LEVELS:
            with pytest.raises(CapabilityError, match=x28):
                study.identify(LearnedRuleValue(intermediate=z)).estimate(
                    **_options(cv_evaluation=True)
                )
        result = study.identify(LearnedRuleValue(intermediate=0.0)).estimate(**_options())
        with pytest.raises(CapabilityError, match=x28):
            cde_tmle().refit(result.data, intermediate_value=1.0)

    @pytest.mark.parametrize("z", LEVELS)
    def test_one_level_equals_that_level_of_two(self, z: float) -> None:
        """W-r6-5: with strata, both learned and arm estimands, and with the bootstrap."""
        frame = cde_frame(800, 0)
        study = CausalStudy(frame, design=_design(strata=True))
        level = study.identify(LearnedRuleValue(intermediate=z)).estimate(**_options())
        both = fit_cde(frame, STRATA_FIT, **STACKED)[z]
        assert set(level.estimates) == set(both.estimates)
        for name, estimate in level.estimates.items():
            _assert_equal(estimate, both.estimates[name])
        arms = {"cross_fit": False, "n_bootstrap": 20}
        level = study.identify(ControlledDirectEffect(intermediate=z)).estimate(**_options(**arms))
        both = fit_cde(frame, STRATA_FIT, **STACKED, **arms, learned_rule=None)[z]
        assert level.estimates and set(level.estimates) <= set(both.estimates)
        for name, estimate in level.estimates.items():
            _assert_equal(estimate, both.estimates[name])
            np.testing.assert_array_equal(level.bootstrap.draws[name], both.bootstrap.draws[name])
        assert level.bootstrap.n_failed == both.bootstrap.n_failed

    def test_a_cell_without_an_observed_outcome_refuses(self) -> None:
        """W-r6-6: with ``delta=`` the cell needs rows with an observed outcome."""
        frame = cde_frame(800, 0).assign(D=1)
        cell = (frame["A"] == 1) & (frame["Z"] == 1)
        frame.loc[cell, ["D", "Y"]] = [0, np.nan]
        fit = {**FIT, "delta": "D"}
        options = {
            "cross_fit": False,
            "learned_rule": None,
            "estimands": ("ey", "ate"),
            "missingness_learner": LogisticRegression(max_iter=1000),
        }
        with pytest.raises(DataError) as caught:
            fit_cde(frame, fit, **STACKED, **options)
        _r6(caught, z="1", arm="1", scope="the sample")
        assert "with an observed outcome" in str(caught.value)
        study = CausalStudy(frame, design=_design(missingness="D"))
        study_options = _options(
            cross_fit=False, missingness_learner=LogisticRegression(max_iter=1000)
        )
        with pytest.raises(DataError, match=R6):
            study.identify(ControlledDirectEffect(intermediate=1.0)).estimate(**study_options)
        assert study.identify(ControlledDirectEffect(intermediate=0.0)).estimate(**study_options)
        frame.loc[frame.index[cell][0], ["D", "Y"]] = [1, 1.0]
        assert set(fit_cde(frame, fit, **STACKED, **options)) == set(LEVELS)

    def test_a_known_regime_reads_only_the_arms_it_assigns(self, spy: list[int]) -> None:
        """W-r6-7: ``Static(1)`` at Z = 1 reads the (1, 1) cell alone, so it runs."""
        frame = cut_frame(0.0)
        known = fit_cde(frame, **STACKED, learned_rule=None, interventions=[Static(1)])
        regime = known[1.0].estimates["ey_regime[always 1]"]
        # 0.4409 at 415fca9 (review r3 finding 4), which this fit's path does not change.
        assert regime.psi == pytest.approx(0.44093691219843234, abs=1e-3)
        ey1 = fit_cde(frame, **STACKED, learned_rule=None, estimands=("ey1",))
        _assert_equal(ey1[1.0].estimates["ey1"], regime)
        refused: list[dict[str, Any]] = [
            {},
            {"learned_rule": None, "estimands": ("ey", "ate")},
            {"learned_rule": None, "estimands": ("ey0",)},
            {"interventions": [Static(1)]},
        ]
        for overrides in refused:
            SpyLogistic.calls.clear()
            with pytest.raises(DataError) as caught:
                fit_cde(frame, **STACKED, **_spied(), **overrides)
            _r6(caught, z="1", arm="0", scope="the sample")
            assert spy == [], overrides
        with pytest.raises(DataError) as caught:
            fit_cde(frame, STRATA_FIT, **STACKED, learned_rule=None, interventions=[Static(1)])
        assert re.search(R6, str(caught.value))["scope"].startswith("baseline stratum")  # type: ignore[index]

    def test_control_every_arm_in_the_sample_refuses_the_known_regime(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """W-r6-7's mutation: requiring every arm refuses an identified target."""
        monkeypatch.setattr(
            TMLE,
            "_intermediate_arms_read",
            lambda self, data, estimands: tuple(float(arm) for arm in data.arm_codes),
        )
        with pytest.raises(DataError, match=R6):
            fit_cde(cut_frame(0.0), **STACKED, learned_rule=None, interventions=[Static(1)])

    def test_the_projection_reads_every_arm(
        self, spy: list[int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """W-r6-9: probe 12, the CDE projection with no (A = 1, Z = 1) row."""
        from cleverly import ConditionalContrast
        from cleverly.effect_modification import EffectModification
        from tests.studies.projection_evidence import CDE_BASIS, CDE_MODIFIERS

        frame = cde_frame(800, 0)
        frame = frame[~((frame["A"] == 1) & (frame["Z"] == 1))].reset_index(drop=True)
        projection = {
            "learned_rule": None,
            "effect_modification": EffectModification(CDE_BASIS, CDE_MODIFIERS, "difference"),
        }
        with pytest.raises(DataError) as caught:
            fit_cde(frame, **STACKED, **_spied(), **projection)
        _r6(caught, z="1", arm="1", scope="the sample")
        assert spy == []
        contrast = ConditionalContrast(CDE_MODIFIERS, scale="difference", model=CDE_BASIS)
        study = CausalStudy(frame, design=_design())
        level = study.identify(
            ControlledDirectEffect(intermediate=0.0, contrast=contrast)
        ).estimate(**_options())
        _unchecked(monkeypatch)
        shipped = fit_cde(frame, **STACKED, **projection)
        # 415fca9 reports cate_projection[W1] 0.3938 at Z = 1 for a cell with no row (probe 12).
        assert shipped[1.0].estimates["cate_projection[W1]"].psi == pytest.approx(0.3938, abs=1e-3)
        assert level.estimates
        for name, estimate in level.estimates.items():
            _assert_equal(estimate, shipped[0.0].estimates[name])

    def test_control_the_rev_4_rule_reads_no_arm_for_the_projection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """W-r6-9's mutation: every arm for a named list only, else the regime union."""
        from cleverly.effect_modification import EffectModification
        from tests.studies.projection_evidence import CDE_BASIS, CDE_MODIFIERS

        def rev_4(self: TMLE, data: Any, estimands: Any) -> tuple[float, ...]:
            named = {"ey", "ate", "ey_learned_rule", "ey_optimal_rule", "ate_learned_rule"}
            if set(estimands) & named:
                return tuple(float(arm) for arm in data.arm_codes)
            return ()

        monkeypatch.setattr(TMLE, "_intermediate_arms_read", rev_4)
        frame = cde_frame(800, 0)
        frame = frame[~((frame["A"] == 1) & (frame["Z"] == 1))].reset_index(drop=True)
        fitted = fit_cde(
            frame,
            **STACKED,
            learned_rule=None,
            effect_modification=EffectModification(CDE_BASIS, CDE_MODIFIERS, "difference"),
        )
        assert set(fitted) == set(LEVELS)

    def test_a_bootstrap_replicate_that_empties_a_cell_is_dropped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """W-r6-8: each replicate meets R6 before its nuisances, and a refused one is counted."""
        frame = cde_frame(800, 0).copy()
        treated = frame.index[(frame["A"] == 1) & (frame["Z"] == 1)]
        frame.loc[treated[2:], "Z"] = 0.0
        events: list[str] = []
        check, nuisances = TMLE._refuse_absent_cells, TMLE._nuisances

        def checked(self: TMLE, *args: Any, **kwargs: Any) -> None:
            events.append("check")
            try:
                check(self, *args, **kwargs)
            except DataError:
                events.append("refused")
                raise

        def fitted(self: TMLE, *args: Any, **kwargs: Any) -> Any:
            events.append("nuisances")
            return nuisances(self, *args, **kwargs)

        monkeypatch.setattr(TMLE, "_refuse_absent_cells", checked)
        monkeypatch.setattr(TMLE, "_nuisances", fitted)
        result = fit_cde(
            frame,
            **STACKED,
            cross_fit=False,
            learned_rule=None,
            estimands=("ey", "ate"),
            n_bootstrap=50,
        )
        refused = events.count("refused")
        # About e^-2 of the resamples hold neither row of the (1, 1) cell.
        assert 0 < refused < 25
        assert result[1.0].bootstrap.n_failed == refused
        assert result[0.0].bootstrap.n_failed == 0
        replicates = [index for index, event in enumerate(events) if event == "nuisances"]
        assert replicates and all(events[index - 1] == "check" for index in replicates[1:])
