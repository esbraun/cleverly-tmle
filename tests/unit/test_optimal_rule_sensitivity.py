r"""The sensitivity analyses of the value of the optimal rule (X11 (f3), plan rev 2, PR 3).

**The omitted-variable bound.**  The strengths ``(rho, cf_y, cf_d)`` are read as limits that
hold for every regime measurable in ``W``, stochastic included.  The lower side is the
learned-rule point bound of the stochastic regime :math:`\bar d` that averages the fold rules,
:math:`\theta \ge \Psi_{\bar d} \ge \tilde\Psi_{\bar d} - B(\bar d)`, and the upper side adds
the bound over every rule, :math:`\theta \le \theta_s + B_{\sup}` with
:math:`\nu^2_{\sup} = E[\max_a 1/g(a \mid W)]`.

* :class:`TestTheBoundOnExactLaws` is W-ovb1 and W-ovb2: two exact discrete laws with an
  omitted binary ``U`` and fold rules that differ from the short-optimal rule at one level.
  The asymmetric bound holds on both.  On the first, the long-optimal rule differs from the
  short one and the symmetric bound with the learned-rule scale misses :math:`\theta`; on the
  second, a lower side centred at :math:`\theta_s` misses it.  One law cannot carry both
  mutations: the first needs :math:`\theta > \theta_s` and the second :math:`\theta < \theta_s`.
* :class:`TestTheLowerSideIsTheLearnedRuleBound` is W-ovb3, bit for bit.
* :class:`TestEachSideHasItsRobustnessValue` is W-ovb4.
* :class:`TestTheUpperScaleReadsTheFitsMechanism` checks each component of
  :math:`\hat\nu^2_{\sup}` (weights, truncation, missingness) against a wrong variant.
* :class:`TestTheBoundRefusals` and :class:`TestTheBoundReports` pin the refusals, the
  withheld limits, the summaries and the plots.

**The relearning replay.**  Every cell of ``simulated_confounding`` refits the stored
estimator, which relearns the rule, on the fit's folds and repeat seeds, with the known mechanism
of the flipped treatment.  :class:`TestTheRelearningReplay` is W-sc1 and W-sc2.
"""

from __future__ import annotations

import dataclasses
import itertools
import re
import warnings
from dataclasses import dataclass
from functools import cache
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier

import cleverly.sensitivity.omitted_variable as ov
from cleverly import CausalStudy, OptimalRuleValue, PointTreatment
from cleverly.estimators import TMLE
from cleverly.exceptions import (
    CapabilityError,
    InSampleLearnerWarning,
    PositivityWarning,
    RefusalReason,
)
from cleverly.interventions import LearnedRule, NaturalCourse, Rule
from cleverly.interventions.learned import (
    OPTIMAL_RULE_BENCHMARK_REFUSAL,
    OPTIMAL_RULE_DOUBLY_ROBUST_NU2,
    OPTIMAL_RULE_REPLAY_REGIMES_REFUSAL,
    OPTIMAL_RULE_REPLAY_STRATA_REFUSAL,
    OPTIMAL_RULE_TARGET,
    fold_rules,
)
from cleverly.plotting import confounding, sensitivity
from cleverly.sensitivity import ConfounderStrengthGrid, simulated_confounding
from cleverly.sensitivity.simulated_confounding import flipped_mechanism
from cleverly.utils.bounds import g_bounds_for
from tests.unit import _learned_rule_support as support
from tests.unit import _rule_bound_support as exact
from tests.unit._confounding_support import forbid_draw_and_refit
from tests.unit._confounding_support import replacement as _replacement
from tests.unit.test_learned_rule_bound import REPLICATES, ParityRule
from tests.unit.test_learned_rule_optimal import _pairs
from tests.unit.test_learned_rule_optimal_compositions import _pairs as _composition_pairs

matplotlib.use("Agg")

pytestmark = pytest.mark.xdist_group("optimal_rule_sensitivity")

OPTIMAL = "ey_optimal_rule[learned rule]"


# ------------------------------------------------------------------------ the exact laws


@dataclass(frozen=True)
class Law:
    """A discrete law of ``(W, U, A, Y)`` with ``W`` in three levels and an omitted binary ``U``.

    ``g_long[w, u]`` is ``g_L(1 | w, u)`` and ``q_long[a, w, u]`` is ``Qbar_L(a, w, u)``.
    """

    p_w: tuple[float, ...]
    p_u: tuple[float, ...]
    g_long: tuple[tuple[float, ...], ...]
    q_long: tuple[tuple[tuple[float, ...], ...], ...]

    def joint(self) -> np.ndarray:
        """``P(W = w, U = u)``, ``(3, 2)``."""
        p_u = np.asarray(self.p_u)
        return np.asarray(self.p_w)[:, None] * np.column_stack([1.0 - p_u, p_u])

    def g_l(self, a: int) -> np.ndarray:
        g = np.asarray(self.g_long)
        return g if a == 1 else 1.0 - g

    def g_s(self, a: int) -> np.ndarray:
        """``g_S(a | w)``, ``(3,)``."""
        return np.sum(self.joint() * self.g_l(a), axis=1) / np.asarray(self.p_w)

    def q_l(self, a: int) -> np.ndarray:
        return np.asarray(self.q_long)[a]

    def q_s(self, a: int) -> np.ndarray:
        """``Qbar_S(a, w)``, ``(3,)``."""
        mass = self.joint() * self.g_l(a)
        return np.sum(mass * self.q_l(a), axis=1) / np.sum(mass, axis=1)

    def long_value(self, regime: dict[int, np.ndarray]) -> float:
        return sum(float(np.sum(self.joint() * regime[a][:, None] * self.q_l(a))) for a in (0, 1))

    def short_value(self, regime: dict[int, np.ndarray]) -> float:
        p_w = np.asarray(self.p_w)
        return sum(float(np.sum(p_w * regime[a] * self.q_s(a))) for a in (0, 1))

    def moments(self, regime: dict[int, np.ndarray]) -> dict[str, float]:
        """``E[dQ dalpha]``, ``E[dQ^2]``, ``E[alpha_L^2]`` and ``E[alpha_S^2]`` of a regime."""
        out = {"product": 0.0, "dq2": 0.0, "long2": 0.0, "short2": 0.0}
        joint = self.joint()
        for a, w, u in itertools.product(range(2), range(3), range(2)):
            mass = joint[w, u] * self.g_l(a)[w, u]
            dq = self.q_l(a)[w, u] - self.q_s(a)[w]
            alpha_long = regime[a][w] / self.g_l(a)[w, u]
            alpha_short = regime[a][w] / self.g_s(a)[w]
            out["product"] += mass * dq * (alpha_long - alpha_short)
            out["dq2"] += mass * dq**2
            out["long2"] += mass * alpha_long**2
            out["short2"] += mass * alpha_short**2
        return out

    def sigma2(self) -> float:
        """``E[(Y - Qbar_S(A, W))^2]``, the short residual variance."""
        residual = sum(
            float(np.sum(self.joint() * self.g_l(a) * self.q_l(a) * (1.0 - self.q_l(a))))
            for a in (0, 1)
        )
        return residual + self.moments(_vertex((0, 0, 0)))["dq2"]

    def nu2_sup(self) -> float:
        """``E[max_a 1/g_S(a | W)]`` by enumeration."""
        return float(np.sum(np.asarray(self.p_w) * np.maximum(1 / self.g_s(0), 1 / self.g_s(1))))


def _vertex(rule: tuple[int, ...]) -> dict[int, np.ndarray]:
    """The deterministic regime ``d(w)`` as a density over the two arms."""
    d = np.asarray(rule, dtype=float)
    return {1: d, 0: 1.0 - d}


#: Every deterministic rule of ``W``, the vertices of the regime class.
VERTICES = tuple(itertools.product((0, 1), repeat=3))

#: W-ovb1, upper mutation: the long-optimal rule (never treat) differs from the short-optimal
#: rule (treat at ``W = 0`` only), and :math:`\theta` exceeds the symmetric bound.
UPPER_LAW = Law(
    p_w=(0.6, 0.2, 0.2),
    p_u=(0.8, 0.9, 0.8),
    g_long=((0.4, 0.9), (0.2, 0.3), (0.2, 0.2)),
    q_long=(
        ((0.16, 0.86), (0.47, 0.65), (0.13, 0.91)),
        ((0.58, 0.45), (0.87, 0.32), (0.38, 0.82)),
    ),
)

#: W-ovb1, lower mutation: :math:`\theta` lies below :math:`\theta_s` by more than the
#: learned-rule bound of the fold-average regime.
LOWER_LAW = Law(
    p_w=(0.2, 0.7, 0.1),
    p_u=(0.4, 0.4, 0.8),
    g_long=((0.7, 0.9), (0.1, 0.7), (0.6, 0.7)),
    q_long=(
        ((0.51, 0.7), (0.24, 0.19), (0.74, 0.61)),
        ((0.42, 0.8), (0.45, 0.91), (0.37, 0.67)),
    ),
)

LAWS = {"upper": UPPER_LAW, "lower": LOWER_LAW}


class LawTreatment(ClassifierMixin, BaseEstimator):
    """The short treatment mechanism ``g_S(1 | W)`` of one law, whatever the rows."""

    def __init__(self, law: str = "upper") -> None:
        self.law = law

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> LawTreatment:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        w = np.rint(np.asarray(X, dtype=float)[:, 0]).astype(int)
        p = LAWS[self.law].g_s(1)[w]
        return np.column_stack([1.0 - p, p])


def _law_frame(law: Law) -> pd.DataFrame:
    """One weighted row per replicate of each support point of the short law of ``(W, A, Y)``.

    As in ``tests/unit/test_learned_rule_bound.py``, one point has a replicate fewer, so the
    two folds have 23 and 24 rows and :class:`ParityRule` learns rules that differ at
    ``W = 1``.
    """
    rows = []
    for w, a, y in itertools.product(range(3), range(2), range(2)):
        q = law.q_s(a)[w]
        p = law.p_w[w] * law.g_s(a)[w] * (q if y else 1.0 - q)
        copies = REPLICATES - 1 if (w, a, y) == (0, 0, 0) else REPLICATES
        rows.extend(
            {"W": float(w), "A": float(a), "Y": float(y), "p": p / copies} for _ in range(copies)
        )
    return pd.DataFrame(rows)


@cache
def _law_fit(name: str) -> Any:
    return (
        TMLE(
            learned_rule=LearnedRule(),
            estimands=[OPTIMAL_RULE_TARGET],
            outcome_learner=ParityRule(),
            treatment_learner=LawTreatment(name),
            n_folds=2,
            simultaneous=False,
            random_state=0,
            g_bounds=(0.01, 0.99),
            **support.FOLD_EVALUATED,
        )
        .fit(_law_frame(LAWS[name]), outcome="Y", treatment="A", covariates=["W"], weights="p")
        .single()
    )


def _rule_table(result: Any) -> np.ndarray:
    """``d_v(w)`` as a ``(3, V)`` table, one value per level of ``W``."""
    rules = fold_rules(result.repeats[0].nuisance)
    assert rules is not None
    w = np.rint(result.data.covariates[:, 0]).astype(int)
    table = np.array([rules[w == level][0] for level in range(3)])
    for level in range(3):
        assert np.all(rules[w == level] == table[level])
    return table.astype(float)


def _fold_average(result: Any) -> dict[int, np.ndarray]:
    """The stochastic regime :math:`\\bar d` that averages the fold rules."""
    star = np.mean(_rule_table(result), axis=1)
    return {1: star, 0: 1.0 - star}


@dataclass(frozen=True)
class _Reading:
    """The enumerated targets, the uniform strengths and the scales of one law."""

    theta: float
    theta_s: float
    psi_bar: float
    rule_long: tuple[int, ...]
    rule_short: tuple[int, ...]
    strength: float
    sigma: float
    nu_bar: float
    nu_short_rule: float
    nu_sup: float


def _reading(name: str) -> _Reading:
    """Enumerate one law.  The uniform strengths are maxima over the regime class.

    The class holds the eight deterministic rules and the fold-average regime, so each of
    its regimes meets its own bound at the strengths.  ``nu`` of the two sides is read off
    the fit, which W-ovb2 checks against the law.
    """
    law, result = LAWS[name], _law_fit(name)
    bar = _fold_average(result)
    regimes = [_vertex(rule) for rule in VERTICES] + [bar]
    moments = [law.moments(regime) for regime in regimes]
    sigma2 = law.sigma2()
    cf_y = moments[0]["dq2"] / sigma2
    cf_d = max(1.0 - m["short2"] / m["long2"] for m in moments)
    rho = max(abs(m["product"]) / np.sqrt(m["dq2"] * (m["long2"] - m["short2"])) for m in moments)
    assert 0.0 < cf_y < 1.0 and 0.0 < cf_d < 1.0 and 0.0 < rho < 1.0
    longs = [law.long_value(_vertex(rule)) for rule in VERTICES]
    shorts = [law.short_value(_vertex(rule)) for rule in VERTICES]
    short_rule = VERTICES[int(np.argmax(shorts))]
    elements = ov.sensitivity_elements(result, OPTIMAL, nu2_estimator="plugin")
    assert elements.nu2_upper is not None
    return _Reading(
        theta=max(longs),
        theta_s=max(shorts),
        psi_bar=law.short_value(bar),
        rule_long=VERTICES[int(np.argmax(longs))],
        rule_short=short_rule,
        strength=ov._confounding_strength(cf_y, cf_d, float(rho)),
        sigma=float(np.sqrt(sigma2)),
        nu_bar=float(np.sqrt(elements.nu2)),
        nu_short_rule=float(np.sqrt(law.moments(_vertex(short_rule))["short2"])),
        nu_sup=float(np.sqrt(elements.nu2_upper)),
    )


class TestTheBoundOnExactLaws:
    """W-ovb1 and W-ovb2 on two exact laws."""

    @pytest.mark.parametrize("name", list(LAWS))
    def test_the_fold_rules_differ_from_the_short_optimal_rule_at_one_level(
        self, name: str
    ) -> None:
        table = _rule_table(_law_fit(name))
        short = np.asarray(_reading(name).rule_short, dtype=float)
        assert short[0] == 1.0 and short[2] == 0.0
        np.testing.assert_array_equal(table[0], [1.0, 1.0])
        np.testing.assert_array_equal(table[2], [0.0, 0.0])
        assert sorted(table[1]) == [0.0, 1.0]
        # One fold's rule disagrees with the short-optimal rule at W = 1, the other agrees.
        assert np.sum(table[1] != short[1]) == 1

    @pytest.mark.parametrize("name", list(LAWS))
    def test_nu2_sup_is_the_mean_of_the_largest_inverse_probability(self, name: str) -> None:
        """W-ovb2, with its mutation: the value at the fitted rules is far below the maximum."""
        law, result = LAWS[name], _law_fit(name)
        for estimator in ("auto", "plugin"):
            elements = ov.sensitivity_elements(result, OPTIMAL, nu2_estimator=estimator)
            assert elements.nu2_upper == pytest.approx(law.nu2_sup(), rel=1e-12)
            assert elements.max_bias_upper == pytest.approx(
                np.sqrt(elements.sigma2 * law.nu2_sup()), rel=1e-12
            )
        table = _rule_table(result)
        p_w = np.asarray(law.p_w)
        at_fitted = np.mean(
            [
                np.sum(p_w * np.where(table[:, v] == 1.0, 1 / law.g_s(1), 1 / law.g_s(0)))
                for v in range(table.shape[1])
            ]
        )
        assert law.nu2_sup() - at_fitted > 0.5

    @pytest.mark.parametrize("name", list(LAWS))
    def test_the_optimal_value_lies_in_the_asymmetric_bound(self, name: str) -> None:
        r = _reading(name)
        lower = r.psi_bar - r.strength * r.sigma * r.nu_bar
        upper = r.theta_s + r.strength * r.sigma * r.nu_sup
        assert lower <= r.theta <= upper
        # The omitted U moves the optimal value: theta and theta_s differ.
        assert abs(r.theta - r.theta_s) > 0.1

    def test_a_symmetric_bound_with_the_learned_rule_scale_misses_the_optimal_value(self) -> None:
        """Upper mutation: the long-optimal rule is not the short one, and its gain is larger."""
        r = _reading("upper")
        assert r.rule_long != r.rule_short
        symmetric = r.theta_s + r.strength * r.sigma * max(r.nu_bar, r.nu_short_rule)
        assert r.theta - symmetric > 0.04

    def test_a_lower_side_centred_at_the_short_optimum_misses_the_optimal_value(self) -> None:
        """Lower mutation: the fit estimates the fold-average value, not theta_s."""
        r = _reading("lower")
        assert r.psi_bar < r.theta_s - 0.2
        assert (r.theta_s - r.strength * r.sigma * r.nu_bar) - r.theta > 0.025

    @pytest.mark.parametrize("name", list(LAWS))
    def test_the_fit_s_bound_reads_the_two_scales(self, name: str) -> None:
        result = _law_fit(name)
        bounds = ov.omitted_variable_bounds(result, OPTIMAL, cf_y=0.04, cf_d=0.03, rho=0.8)
        elements = ov.sensitivity_elements(result, OPTIMAL)
        strength = bounds.confounding_strength
        assert bounds.psi - bounds.lower == pytest.approx(strength * elements.max_bias, rel=1e-12)
        assert bounds.upper - bounds.psi == pytest.approx(
            strength * elements.max_bias_upper, rel=1e-12
        )
        assert bounds.upper - bounds.psi > bounds.psi - bounds.lower


# --------------------------------------------------------------------------- W-ovb3


def _with_known_g(frame: pd.DataFrame) -> dict[str, Any]:
    g1 = expit(0.3 * frame["W1"].to_numpy() - 0.2 * frame["W2"].to_numpy())
    return {"treatment_probabilities": np.column_stack([1.0 - g1, g1])}


#: Each pair: the frame, the fit keywords, and the estimator keywords.
PAIRS: dict[str, tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]] = {
    "rows": (support.law_frame(), {}, {}),
    "known_g": (support.law_frame(), _with_known_g(support.law_frame()), {}),
    "weights": (
        support.law_frame().assign(w=lambda f: 1.0 + 1.5 * (f["W1"] > 0)),
        {"weights": "w"},
        {},
    ),
    "in_sample": (support.law_frame(), {}, {"cross_fit": False, "cv_evaluation": False}),
}


@cache
def _pair(name: str) -> tuple[Any, Any]:
    frame, fit, settings = PAIRS[name]
    out = []
    for estimands in (None, [OPTIMAL_RULE_TARGET]):
        tmle = support.learned_tmle(
            **settings, **({} if estimands is None else {"estimands": estimands})
        )
        with warnings.catch_warnings():
            # The in-sample fit warns about its adaptive learner (condition C5a).
            warnings.simplefilter("ignore", InSampleLearnerWarning)
            fitted = tmle.fit(
                frame, outcome="Y", treatment="A", covariates=support.COVARIATES, **fit
            )
        out.append(fitted.single())
    return out[0], out[1]


class TestTheLowerSideIsTheLearnedRuleBound:
    """W-ovb3: the lower side, its scale and its robustness value are the learned rule's."""

    @pytest.mark.parametrize("name", list(PAIRS))
    @pytest.mark.parametrize("estimator", ["auto", "plugin"])
    def test_bit_for_bit(self, name: str, estimator: str) -> None:
        learned, optimal = _pair(name)
        assert learned[support.NAME].psi == optimal[OPTIMAL].psi
        a = ov.sensitivity_elements(learned, support.NAME, nu2_estimator=estimator)
        b = ov.sensitivity_elements(optimal, OPTIMAL, nu2_estimator=estimator)
        assert (a.sigma2, a.nu2, a.max_bias) == (b.sigma2, b.nu2, b.max_bias)
        np.testing.assert_array_equal(a.riesz_representer, b.riesz_representer)
        assert a.features == ("learned_rule",)
        assert b.features == ("learned_rule", "optimal_rule")
        assert a.nu2_upper is None and b.nu2_upper is not None
        kwargs = {"cf_y": 0.05, "cf_d": 0.04, "rho": 0.9, "nu2_estimator": estimator}
        x = ov.omitted_variable_bounds(learned, support.NAME, **kwargs)
        y = ov.omitted_variable_bounds(optimal, OPTIMAL, **kwargs)
        assert x.lower == y.lower
        assert x.upper < y.upper
        below = float(optimal[OPTIMAL].psi) - 0.05
        assert (
            ov.robustness_value(
                learned, support.NAME, null_hypothesis=below, nu2_estimator=estimator
            )["rv"]
            == ov.robustness_value(
                optimal, OPTIMAL, null_hypothesis=below, nu2_estimator=estimator
            )["rv"]
        )

    def test_the_in_sample_note_names_one_rule_and_the_majorant(self) -> None:
        """M2: the in-sample fit has one rule, so its note names no held-out fold rows."""
        from cleverly._summary.vocabulary import NOTE_TEXTS

        _, optimal = _pair("in_sample")
        bounds = ov.omitted_variable_bounds(optimal, OPTIMAL)
        assert bounds.limit_scale == "majorant"
        note = bounds.summary().note("optimal_rule_bound").text
        assert NOTE_TEXTS["optimal_rule_limits_majorant"] in note
        assert NOTE_TEXTS["rule_limits_fold"] not in note

    def test_the_in_sample_lower_limit_is_the_learned_rule_limit(self) -> None:
        learned, optimal = _pair("in_sample")
        kwargs = {"cf_y": 0.05, "cf_d": 0.04, "rho": 0.9}
        reference = ov.omitted_variable_bounds(learned, support.NAME, **kwargs)
        bounds = ov.omitted_variable_bounds(optimal, OPTIMAL, **kwargs)
        assert bounds.ci_lower == pytest.approx(reference.ci_lower, rel=1e-10)
        assert bounds.ci_upper > reference.ci_upper


# --------------------------------------------------------------------------- W-ovb4


def _direct_nu2_sup(result: Any, *, weighted: bool = True, bounded: bool = True) -> float:
    r""":math:`E_n[\max_a 1/g(a \mid W)]` from the fit's propensity, or a wrong variant."""
    nuisance = result.repeats[0].nuisance
    config = result.config
    bounds = g_bounds_for("regime", config.g_bounds, config.g_bounds_conditional)
    g = nuisance.bounded_propensity(bounds if bounded else (1e-12, 1.0 - 1e-12))
    largest = (1.0 / g).max(axis=1)
    return float(np.average(largest, weights=result.data.weights if weighted else None))


def _missing_outcome_fit() -> Any:
    """An in-sample known-rule fit with missing outcomes, whose regime submodel reads ``pR``.

    Every learned-rule fit refuses missing outcomes (F27), so the missingness factor of
    :func:`ov._sup_rule_nu2` is checked on the regime fit whose submodel it shares.
    """
    frame = support.law_frame(400, 2)
    draw = np.random.default_rng(5).uniform(size=len(frame))
    missing = draw < expit(-1.2 + 0.8 * frame["W1"] + 0.5 * frame["A"])
    frame.loc[missing, "Y"] = np.nan
    frame["R"] = (~missing).astype(float)
    rule = Rule(lambda w: (w["W1"] > 0).astype(int), name="w1", rule_kind="known")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InSampleLearnerWarning)
        return (
            TMLE(
                interventions=[rule],
                outcome_learner=support.outcome_learner(),
                treatment_learner=support.treatment_learner(),
                cross_fit=False,
                random_state=0,
            )
            .fit(frame, outcome="Y", treatment="A", covariates=support.COVARIATES, delta="R")
            .single()
        )


class TestTheUpperScaleReadsTheFitsMechanism:
    """``nu2_upper`` is the weighted mean of ``max_a 1/(g pR)`` under the bounded mechanism.

    Each witness has a nonzero gap from the variant that drops one component.
    """

    def test_a_weighted_fit_takes_the_weighted_mean(self) -> None:
        result = _pair("weights")[1]
        elements = ov.sensitivity_elements(result, OPTIMAL)
        direct = _direct_nu2_sup(result)
        assert elements.nu2_upper == pytest.approx(direct, rel=1e-12)
        assert abs(_direct_nu2_sup(result, weighted=False) - direct) > 0.01

    def test_a_binding_truncation_bounds_the_mechanism(self) -> None:
        with pytest.warns(PositivityWarning, match="outside the truncation bounds"):
            result = support.fit(estimands=[OPTIMAL_RULE_TARGET], g_bounds=(0.42, 0.58))
        elements = ov.sensitivity_elements(result, OPTIMAL)
        direct = _direct_nu2_sup(result)
        assert elements.nu2_upper == pytest.approx(direct, rel=1e-12)
        assert abs(_direct_nu2_sup(result, bounded=False) - direct) > 0.01

    def test_missing_outcomes_divide_by_the_recording_probability(self) -> None:
        result = _missing_outcome_fit()
        nuisance, config = result.repeats[0].nuisance, result.config
        bounds = g_bounds_for("regime", config.g_bounds, config.g_bounds_conditional)
        value = ov._sup_rule_nu2(
            result,
            result.data,
            nuisance,
            ov.resolve_parameter(result, "ey_regime[w1]"),
            bounds,
            config.reference_arm,
            result.data.weights,
            None,
        ).value
        g = nuisance.bounded_propensity(bounds)
        recorded = nuisance.bounded_missingness(config.missingness_bound)
        assert recorded is not None
        direct = float(np.average((1.0 / (g * recorded)).max(axis=1), weights=result.data.weights))
        assert value == pytest.approx(direct, rel=1e-12)
        without = float(np.average((1.0 / g).max(axis=1), weights=result.data.weights))
        assert direct - without > 0.5


class TestEachSideHasItsRobustnessValue:
    """W-ovb4: each side reaches the null at its own strength, and the two differ."""

    def test_each_value_moves_its_side_to_the_null(self) -> None:
        _, result = _pair("known_g")
        psi = float(result[OPTIMAL].psi)
        distance = 0.05
        down = ov.robustness_value(result, OPTIMAL, null_hypothesis=psi - distance)["rv"]
        up = ov.robustness_value(result, OPTIMAL, null_hypothesis=psi + distance)["rv"]
        assert down is not None and up is not None
        # nu_sup > nu_bar on a nonconstant g, so the upper side reaches the null sooner.
        elements = ov.sensitivity_elements(result, OPTIMAL)
        assert elements.max_bias_upper > elements.max_bias * 1.05
        assert down - up > 0.005
        at_down = ov.omitted_variable_bounds(
            result, OPTIMAL, cf_y=down, cf_d=down, null_hypothesis=psi - distance
        )
        at_up = ov.omitted_variable_bounds(
            result, OPTIMAL, cf_y=up, cf_d=up, null_hypothesis=psi + distance
        )
        assert at_down.lower == pytest.approx(psi - distance, abs=1e-9)
        assert at_up.upper == pytest.approx(psi + distance, abs=1e-9)
        assert at_down.robustness_value == down and at_up.robustness_value == up
        # The mutation: the lower side's value on the upper side stops short of the null.
        assert at_down.upper > psi + distance + 1e-3


# ------------------------------------------------- W9, W11 and W15, the settings of (n2)


def _per_arm_moments(result: Any, split: int = 0) -> np.ndarray:
    """``c_a``: ``1/g(a | W)``, or ``1/(g(a | W) q(z | a, W))`` at level ``z``, ``(n, K)``."""
    g = exact.bounded_mechanism(result, split)
    if result.intermediate_value is None:
        return 1.0 / g
    nuisance = result.repeats[split].nuisance
    q = nuisance.intermediate_density(result.intermediate_value, result.config.missingness_bound)
    return 1.0 / (g * np.asarray(q, dtype=float))


def _comparator(result: Any, name: str) -> tuple[np.ndarray | None, bool]:
    """The known comparator density a contrast's name reads, or the natural course."""
    if " vs " not in name:
        return None, False
    regimes = result.repeats[0].nuisance.regimes
    pair = name.split("[", 1)[1].split("]", 1)[0]
    for code, label in regimes.labels.items():
        if code != 0.0 and label in pair.split(" vs "):
            return np.asarray(regimes.values, dtype=float)[:, :, int(code)], False
    assert "natural course" in name
    return None, True


def _hand_sup(result: Any, name: str) -> float:
    """``nu^2_sup`` of the name's setting, longhand from the fit's mechanisms (section 2.6)."""
    data = result.data
    weights = np.asarray(data.weights, dtype=float)
    known, natural = _comparator(result, name)
    values = []
    for split in range(len(result.repeats)):
        c = _per_arm_moments(result, split)
        if known is not None:
            h = np.sum(known**2 * c, axis=1) + np.max((1.0 - 2.0 * known) * c, axis=1)
        else:
            h = np.max(c, axis=1) - (1.0 if natural else 0.0)
        inside = np.ones(data.n)
        if name.count("[") == 2:
            label = name.rsplit("[", 1)[1][:-1]
            code = next(k for k in range(data.n_strata) if data.stratum_label(k) == label)
            inside = np.asarray(data.strata == code, dtype=float)
        share = float(np.average(inside, weights=weights))
        values.append(float(np.average(inside * h, weights=weights)) / share**2)
    return float(np.mean(values))


def _optimal_names(result: Any) -> list[str]:
    return [name for name in result.estimates if "optimal_rule" in name]


#: The settings of X11 (n2) on the optimal value, with the learned-rule fit of each.
SETTING_PAIRS: dict[str, Any] = {
    "repeats": lambda: _pairs("repeats"),
    "three_arms": lambda: _pairs("three_arms"),
    "stacked": lambda: _pairs("stacked"),
    "strata": lambda: _composition_pairs("strata"),
    "known_regimes": lambda: _composition_pairs("known_regimes"),
    "reference": lambda: _composition_pairs("reference"),
    "known_regimes_strata": lambda: _composition_pairs("known_regimes_strata"),
    "intermediate_0": lambda: _composition_pairs("intermediate_0"),
    "intermediate_1": lambda: _composition_pairs("intermediate_1"),
}


def _learned_name(name: str) -> str:
    return name.replace("ey_optimal_rule", "ey_learned_rule").replace(
        "ate_optimal_rule", "ate_learned_rule"
    )


def _reversed(name: str) -> bool:
    """Whether ``name`` is the contrast of a comparator minus the rule."""
    return name.startswith("ate_optimal_rule[") and " vs learned rule]" in name


REVERSED = "ate_optimal_rule[always 1 vs learned rule]"


class TestTheReversedContrast:
    """B1: comparator minus rule reads the sup scale on its lower side."""

    def test_the_wide_side_is_the_lower_side(self) -> None:
        _, optimal = _composition_pairs("reference")
        assert REVERSED in optimal.estimates
        elements = ov.sensitivity_elements(optimal, REVERSED)
        assert elements.nu2_upper is not None and elements.nu2_upper > 2.0 * elements.nu2
        bounds = ov.omitted_variable_bounds(optimal, REVERSED, cf_y=0.05, cf_d=0.04, rho=0.9)
        strength = bounds.confounding_strength
        assert bounds.psi - bounds.lower == pytest.approx(
            strength * np.sqrt(elements.sigma2 * elements.nu2_upper), rel=1e-12
        )
        assert bounds.upper - bounds.psi == pytest.approx(strength * elements.max_bias, rel=1e-12)
        contour = ov.contour_data(optimal, REVERSED, bound="lower", grid_size=3)
        assert contour.max_bias == pytest.approx(elements.max_bias_upper, rel=1e-12)

    def test_the_robustness_value_and_the_lower_contour_report_the_wide_side(self) -> None:
        """m5: the reported side, scale and estimator follow the wide side too."""
        _, optimal = _composition_pairs("reference")
        elements = ov.sensitivity_elements(optimal, REVERSED)
        assert elements.max_bias_upper is not None and elements.nu2_upper is not None
        assert elements.max_bias_upper > 1.5 * elements.max_bias
        rv = ov.robustness_value(optimal, REVERSED)
        assert rv["side"] == "lower"
        assert rv.get("sup_scale") is True
        assert rv["max_bias"] == pytest.approx(elements.max_bias_upper, rel=1e-12)
        # The equal-share root of rho c / sqrt(1 - c) = |psi| / max_bias_upper at rho = 1.
        q = (abs(optimal[REVERSED].psi) / elements.max_bias_upper) ** 2
        assert rv["rv"] == pytest.approx((-q + np.sqrt(q * q + 4.0 * q)) / 2.0, rel=1e-9)
        contour = ov.contour_data(optimal, REVERSED, bound="lower", grid_size=3)
        assert contour.nu2 == pytest.approx(elements.nu2_upper, rel=1e-12)
        assert contour.nu2_estimator == elements.nu2_upper_estimator
        upper = ov.contour_data(optimal, REVERSED, bound="upper", grid_size=3)
        assert upper.nu2 == pytest.approx(elements.nu2, rel=1e-12)

    def test_control_an_upper_sup_side_moves_the_reports(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With ``sup_side`` forced to +1 the same reports name the other side's scale."""
        _, optimal = _composition_pairs("reference")
        elements = ov.sensitivity_elements(optimal, REVERSED)
        combined = ov._combined_elements
        monkeypatch.setattr(
            ov,
            "_combined_elements",
            lambda draws, result: dataclasses.replace(combined(draws, result), sup_side=1.0),
        )
        rv = ov.robustness_value(optimal, REVERSED)
        assert "sup_scale" not in rv
        assert rv["max_bias"] == pytest.approx(elements.max_bias, rel=1e-12)
        contour = ov.contour_data(optimal, REVERSED, bound="lower", grid_size=3)
        assert contour.nu2 == pytest.approx(elements.nu2, rel=1e-12)

    def test_control_the_upper_side_assignment_misses_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutation that always puts the sup scale on the upper side fails the witness."""
        _, optimal = _composition_pairs("reference")
        elements = ov.sensitivity_elements(optimal, REVERSED)
        monkeypatch.setattr(
            ov,
            "_side_scale",
            lambda item, side: (
                item.max_bias_upper
                if side > 0.0 and item.max_bias_upper is not None
                else item.max_bias
            ),
        )
        bounds = ov.omitted_variable_bounds(optimal, REVERSED, cf_y=0.05, cf_d=0.04, rho=0.9)
        wide = bounds.confounding_strength * np.sqrt(elements.sigma2 * elements.nu2_upper)
        assert abs((bounds.psi - bounds.lower) - wide) > 0.01


class TestEachSetting:
    """W15 and W9: in each setting, one side is the learned-rule bound of that setting
    exactly, and the side ``sup_side`` reads the setting's ``nu^2_sup`` of section 2.6."""

    @pytest.mark.parametrize("setting", list(SETTING_PAIRS))
    def test_the_lower_side_is_the_learned_rule_bound_and_the_upper_reads_the_sup(
        self, setting: str
    ) -> None:
        learned, optimal = SETTING_PAIRS[setting]()
        assert ov.fit_wide_bound_refusal(optimal) is None
        names = _optimal_names(optimal)
        assert names
        kwargs = {"cf_y": 0.05, "cf_d": 0.04, "rho": 0.9}
        for name in names:
            if name.startswith("ey_known_regime"):
                continue
            a = ov.sensitivity_elements(learned, _learned_name(name))
            b = ov.sensitivity_elements(optimal, name)
            assert (a.sigma2, a.nu2, a.max_bias) == (b.sigma2, b.nu2, b.max_bias), name
            assert b.features == tuple(
                feature
                for feature in ov._FEATURE_MECHANISMS
                if feature in a.features or feature == "optimal_rule"
            )
            assert b.nu2_upper == pytest.approx(_hand_sup(optimal, name), rel=1e-10), name
            x = ov.omitted_variable_bounds(learned, _learned_name(name), **kwargs)
            y = ov.omitted_variable_bounds(optimal, name, **kwargs)
            wide = y.confounding_strength * np.sqrt(b.sigma2 * b.nu2_upper)
            if _reversed(name):
                # Comparator minus rule: the sup scale bounds the lower side (B1).
                assert b.sup_side == -1.0, name
                assert x.upper == y.upper, name
                assert y.psi - y.lower == pytest.approx(wide, rel=1e-12), name
            else:
                assert b.sup_side == 1.0, name
                assert x.lower == y.lower, name
                assert y.upper - y.psi == pytest.approx(wide, rel=1e-12), name

    def test_the_contrast_s_vertex_differs_from_the_value_s(self) -> None:
        """W9's nonzero witness and its mutation, on the contrast with ``Static(1)``."""
        _, optimal = _composition_pairs("known_regimes")
        name = "ate_optimal_rule[learned rule vs always 1]"
        known, _ = _comparator(optimal, name)
        assert known is not None
        c = _per_arm_moments(optimal)
        vertex_value = np.argmax(c, axis=1)
        vertex_contrast = np.argmax((1.0 - 2.0 * known) * c, axis=1)
        assert np.mean(vertex_value != vertex_contrast) > 0.1
        elements = ov.sensitivity_elements(optimal, name)
        plain = ov.sensitivity_elements(optimal, "ey_optimal_rule[learned rule]").nu2_upper
        assert elements.nu2_upper is not None and plain is not None
        # The mutation: the plain max_a 1/g read for the contrast.
        assert abs(elements.nu2_upper - plain) > 0.05

    def test_the_natural_course_contrast_subtracts_one(self) -> None:
        learned = support.fit(
            interventions=[NaturalCourse()], estimands=[OPTIMAL_RULE_TARGET, "ate_optimal_rule"]
        )
        value = ov.sensitivity_elements(learned, OPTIMAL)
        contrast = ov.sensitivity_elements(
            learned, "ate_optimal_rule[learned rule vs natural course]"
        )
        assert value.nu2_upper is not None and contrast.nu2_upper is not None
        assert contrast.nu2_upper == pytest.approx(value.nu2_upper - 1.0, rel=1e-12)

    def test_the_natural_course_contrast_prints_its_narrower_class(self) -> None:
        """M1: the natural-course contrast's strengths hold over fixed rules and the fold
        rules' average regime only, and its note says so; the value keeps every regime."""
        from cleverly._summary.vocabulary import NOTE_TEXTS as TEXTS

        learned = support.fit(
            interventions=[NaturalCourse()], estimands=[OPTIMAL_RULE_TARGET, "ate_optimal_rule"]
        )
        name = "ate_optimal_rule[learned rule vs natural course]"
        contrast = ov.omitted_variable_bounds(learned, name, cf_y=0.05, cf_d=0.05)
        value = ov.omitted_variable_bounds(learned, OPTIMAL, cf_y=0.05, cf_d=0.05)
        assert contrast.natural_course and not value.natural_course
        narrow = TEXTS["optimal_rule_bound_natural_course"]

        def text(item: Any) -> str:
            return " ".join(str(item.summary()).split())

        assert narrow in text(contrast)
        assert narrow not in text(value)
        assert TEXTS["optimal_rule_bound"] in text(value)
        assert narrow in text(ov.sensitivity_elements(learned, name))


def _known_law_fit(name: str) -> Any:
    """The exact law's fit with its short mechanism supplied as known."""
    law = LAWS[name]
    frame = _law_frame(law)
    g1 = law.g_s(1)[frame["W"].to_numpy(dtype=int)]
    return (
        TMLE(
            learned_rule=LearnedRule(),
            estimands=[OPTIMAL_RULE_TARGET],
            outcome_learner=ParityRule(),
            treatment_learner=LawTreatment(name),
            n_folds=2,
            simultaneous=False,
            random_state=0,
            g_bounds=(0.01, 0.99),
            **support.FOLD_EVALUATED,
        )
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W"],
            weights="p",
            treatment_probabilities=np.column_stack([1.0 - g1, g1]),
            mechanism_law="target",
        )
        .single()
    )


class TestTheKnownMechanismDoublyRobustNu2:
    """W11: with the mechanism known, the score at the known vertex rule ``d*_0`` is exact."""

    @pytest.mark.parametrize("name", list(LAWS))
    def test_the_score_at_the_vertex_averages_to_nu2_sup(self, name: str) -> None:
        result = _known_law_fit(name)
        assert result.repeats[0].nuisance.treatment_mechanism == "known"
        law = LAWS[name]
        elements = ov.sensitivity_elements(result, OPTIMAL, nu2_estimator="doubly_robust")
        # The weighted rows are the law, so the score's mean is the population nu^2_sup.
        assert elements.nu2_upper == pytest.approx(law.nu2_sup(), rel=1e-12)
        # The witness reads the score at the vertex, longhand.
        data = result.data
        w = np.rint(data.covariates[:, 0]).astype(int)
        a = np.asarray(data.treatment, dtype=int)
        g = np.column_stack([law.g_s(0)[w], law.g_s(1)[w]])
        vertex = np.argmin(g, axis=1)
        g_vertex = g[np.arange(data.n), vertex]
        g_observed = g[np.arange(data.n), a]
        score = 2.0 / g_vertex - (a == vertex) / g_observed**2
        assert elements.nu2_upper == pytest.approx(
            float(np.average(score, weights=data.weights)), rel=1e-12
        )

    def test_the_score_at_the_vertex_on_a_sample_differs_from_the_plug_in(self) -> None:
        _, result = _pair("known_g")
        dr = ov.sensitivity_elements(result, OPTIMAL, nu2_estimator="doubly_robust")
        plugin = ov.sensitivity_elements(result, OPTIMAL, nu2_estimator="plugin")
        assert dr.nu2_upper is not None and plugin.nu2_upper is not None
        assert dr.nu2_upper != plugin.nu2_upper
        assert dr.nu2_upper == pytest.approx(plugin.nu2_upper, rel=0.1)


# ------------------------------------------------------------------- refusals and reports


class TestTheBoundRefusals:
    """The refusals of the bound of the optimal value, each pinned by its text and roadmap."""

    def test_the_doubly_robust_nu2_refuses_with_an_estimated_mechanism(self) -> None:
        """W11, the refusal: new refusal 1 (F27), text pinned."""
        _, result = _pair("rows")
        calls = (
            lambda: ov.sensitivity_elements(result, OPTIMAL, nu2_estimator="doubly_robust"),
            lambda: ov.omitted_variable_bounds(result, OPTIMAL, nu2_estimator="doubly_robust"),
            lambda: ov.robustness_value(result, OPTIMAL, nu2_estimator="doubly_robust"),
            lambda: ov.contour_data(result, OPTIMAL, nu2_estimator="doubly_robust"),
        )
        for call in calls:
            with pytest.raises(CapabilityError) as caught:
                call()
            assert caught.value.refusal.reason is RefusalReason.INFERENCE_GAP
            assert OPTIMAL_RULE_DOUBLY_ROBUST_NU2.condition in str(caught.value)
            assert "F27 in docs/roadmap.md" in str(caught.value)
            assert caught.value.refusal.roadmap == "F27"
        assert "the estimated choice has no limit" in OPTIMAL_RULE_DOUBLY_ROBUST_NU2.condition
        assert "margin condition" in OPTIMAL_RULE_DOUBLY_ROBUST_NU2.condition
        assert "treatment_probabilities=" in (OPTIMAL_RULE_DOUBLY_ROBUST_NU2.alternative or "")

    @pytest.mark.parametrize("name", list(PAIRS))
    def test_every_limit_runs_outside_the_point_bound(self, name: str) -> None:
        _, result = _pair(name)
        bounds = ov.omitted_variable_bounds(result, OPTIMAL)
        assert bounds.limit_refusal is None
        assert bounds.ci_lower < bounds.lower and bounds.ci_upper > bounds.upper
        assert bounds.robustness_value_ci is not None
        upper = "exact_known" if name == "known_g" else "majorant"
        lower = None if name == "in_sample" else "fold_norm_mean"
        assert bounds.limit_scale == "+".join(item for item in (lower, upper) if item)
        assert "rva" in ov.robustness_value(result, OPTIMAL)

    def test_benchmark_refuses(self) -> None:
        _, result = _pair("rows")
        assert ov.benchmark_refusal(result, ["W2"]) is OPTIMAL_RULE_BENCHMARK_REFUSAL
        row = result.sensitivity.capability("benchmark")
        assert not row.available
        assert "benchmark of the value of the optimal rule is not built" in (row.reason or "")


class TestTheBoundReports:
    """Every report of the bound states its asymmetric reading, and the plots draw it."""

    @pytest.fixture(scope="class")
    def result(self) -> Any:
        return _pair("known_g")[1]

    def test_the_summaries_name_the_asymmetric_reading(self, result: Any) -> None:
        bounds = ov.omitted_variable_bounds(result, OPTIMAL)
        codes = [n.code for n in bounds.summary().notes]
        assert "optimal_rule_bound" in codes and "learned_rule_bound" not in codes
        assert "limits_withheld" not in codes
        from cleverly._summary.vocabulary import NOTE_TEXTS

        note = bounds.summary().note("optimal_rule_bound").text
        # The known mechanism makes the wide side's limit scale the point scale itself.
        assert NOTE_TEXTS["optimal_rule_limits_exact"] in note
        assert NOTE_TEXTS["rule_limits_fold"] in note
        assert NOTE_TEXTS["optimal_rule_limits_majorant"] not in note
        settings = bounds.summary(detail="full").section("Settings").lines
        assert any(
            "nu^2_sup the largest second moment over regimes in the parameter's setting" in line
            and "by plug-in" in line
            for line in settings
        )
        value = ov.robustness_value(result, OPTIMAL)
        assert "optimal_rule_bound" in [n.code for n in value.summary().notes]
        # The default null lies below the estimate, so the value is solved on the lower side.
        assert value["side"] == "lower" and value["max_bias"] == bounds.max_bias
        elements = ov.sensitivity_elements(result, OPTIMAL)
        labels = [row[0].text for row in elements.summary().tables[0].rows]
        assert "bias scale of the upper side" in labels
        assert bounds.to_dict()["max_bias_upper"] == bounds.max_bias_upper
        assert bounds.bias == bounds.confounding_strength * bounds.max_bias_upper

    @pytest.mark.parametrize("bound", ["lower", "upper"])
    def test_the_contour_reads_the_side_s_scale_and_draws(self, result: Any, bound: str) -> None:
        contour = ov.contour_data(result, OPTIMAL, bound=bound, grid_size=4)
        elements = ov.sensitivity_elements(result, OPTIMAL)
        scale = elements.max_bias if bound == "lower" else elements.max_bias_upper
        assert contour.max_bias == scale
        frame = contour.to_frame()
        last = frame.iloc[-1]
        strength = ov._confounding_strength(float(last["cf_y"]), float(last["cf_d"]), 1.0)
        sign = -1.0 if bound == "lower" else 1.0
        expected = float(result[OPTIMAL].psi) + sign * strength * scale
        assert float(last["value"]) == pytest.approx(expected, rel=1e-12)
        # A level has no no-effect value, so the bold contour reads a declared null on the
        # side the bound moves toward.
        figure = confounding(contour, null=0.5 if bound == "lower" else 0.7)
        assert figure.axes

    def test_the_upper_robustness_value_draws_on_the_upper_contour(self, result: Any) -> None:
        """A null above the estimate solves the upper side, with that side's scale and labels."""
        elements = ov.sensitivity_elements(result, OPTIMAL)
        assert elements.max_bias_upper is not None
        assert elements.max_bias_upper > elements.max_bias + 0.01
        null = float(result[OPTIMAL].psi) + 0.05
        value = ov.robustness_value(result, OPTIMAL, null_hypothesis=null)
        assert value["side"] == "upper"
        assert value["max_bias"] == elements.max_bias_upper
        assert value["nu2_estimator"] == "plugin" and value["nu2_correction"] is None
        settings = value.summary(detail="full").section("Settings").lines
        assert any(line.startswith("Bias scale of the upper side") for line in settings)
        assert not any(line.startswith("Bias scale sqrt(sigma^2 nu^2):") for line in settings)
        upper = ov.contour_data(result, OPTIMAL, bound="upper", grid_size=4)
        assert confounding(upper, robustness=value, null=null).axes
        # The mutation: the lower contour, whose scale the value was not solved on, refuses.
        lower = ov.contour_data(result, OPTIMAL, bound="lower", grid_size=4)
        with pytest.raises(ValueError, match=re.escape("bound='upper'")):
            confounding(lower, robustness=value, null=null)

    def test_sensitivity_refuses_the_bound_with_a_reason(self, result: Any) -> None:
        with pytest.raises(TypeError):
            sensitivity(ov.omitted_variable_bounds(result, OPTIMAL))


# ------------------------------------------------------------------ the relearning replay

_GRID = ConfounderStrengthGrid(treatment=(0.0, 0.2), outcome=(0.0, 0.2))


def _study(frame: pd.DataFrame, **design: Any) -> CausalStudy:
    g1 = expit(0.3 * frame["W1"].to_numpy() - 0.2 * frame["W2"].to_numpy())
    frame = frame.assign(p0=1.0 - g1, p1=g1)
    return CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=support.COVARIATES,
            treatment_probabilities={0: "p0", 1: "p1"},
            **design,
        ),
    )


@cache
def _replay_fit(repeats: int = 1) -> Any:
    return (
        _study(support.law_frame(n=403))
        .identify(OptimalRuleValue())
        .estimate(
            outcome_learner=support.outcome_learner(),
            treatment_learner=support.treatment_learner(),
            n_folds=5,
            cv_evaluation=True,
            simultaneous=False,
            random_state=0,
            repeats=repeats,
        )
    )


@cache
def _surface(repeats: int = 1) -> Any:
    return simulated_confounding(_replay_fit(repeats), estimand=OPTIMAL, grid=_GRID)


def _perturbed(result: Any, surface: Any, cell: Any, *, rebuild: bool = True) -> Any:
    """The cell's table, with the flipped known mechanism or, as a mutation, the original."""
    data = _replacement(result, surface, cell.treatment_strength, cell.outcome_strength)
    if data.known_treatment is not None:
        # A cell that leaves the treatment keeps its declared mechanism.
        assert cell.treatment_strength == 0.0
        return data
    declared = result.data.known_treatment.values
    strength = cell.treatment_strength if rebuild else 0.0
    return data.with_known_mechanism(flipped_mechanism(declared, strength))


def _relearned(result: Any, data: Any) -> Any:
    folds = [repeat.nuisance.folds for repeat in result.repeats]
    return result.estimator.refit(data, random_state=0, frozen_folds=folds)


class TestTheRelearningReplay:
    """W-sc1 and W-sc2, and the replay's refusals."""

    def test_the_anchor_reproduces_the_fit_bit_for_bit(self) -> None:
        """W-sc1, first half."""
        result, surface = _replay_fit(), _surface()
        assert result.sensitivity.capability("simulated_confounding").available
        assert surface.complete and surface.refit_seed == 0
        assert surface.known_mechanism_carried
        assert surface.cells[0].estimate == result[OPTIMAL].psi
        assert _relearned(result, result.data)[OPTIMAL].psi == result[OPTIMAL].psi

    def test_a_perturbed_cell_relearns_the_rules(self) -> None:
        """W-sc1, second half: the cell's fold rules differ from the fit's on a share of entries."""
        result, surface = _replay_fit(), _surface()
        cell = surface.cells[-1]
        refit = _relearned(result, _perturbed(result, surface, cell))
        before = fold_rules(result.repeats[0].nuisance)
        after = fold_rules(refit.repeats[0].nuisance)
        assert before is not None and after is not None
        assert float(np.mean(before != after)) > 0.02
        assert cell.estimate == pytest.approx(refit[OPTIMAL].psi, abs=1e-12)

    @pytest.mark.parametrize("repeats", [1, 2])
    def test_every_cell_is_the_relearning_refit_of_its_table(self, repeats: int) -> None:
        """W-sc2, with the mutation: the original mechanism moves a flipped cell."""
        result, surface = _replay_fit(repeats), _surface(repeats)
        assert result.n_repeats == repeats
        for cell in surface.cells[1:]:
            manual = _relearned(result, _perturbed(result, surface, cell))
            assert cell.estimate == pytest.approx(manual[OPTIMAL].psi, abs=1e-12)
        flipped = next(cell for cell in surface.cells if cell.treatment_strength > 0.0)
        stale = _relearned(result, _perturbed(result, surface, flipped, rebuild=False))
        assert abs(stale[OPTIMAL].psi - flipped.estimate) > 5e-4
        assert max(abs(cell.displacement) for cell in surface.cells) > 5e-3

    def test_an_unseeded_stochastic_fit_replays_with_its_own_seeds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cell's refit, run on the fit's own table, reproduces the stored estimate exactly.

        The surface reports the stored estimate at its zero cell without a refit, so the
        witness reruns a cell's refit, with the keywords the surface passed, on the unperturbed
        table.  An unseeded random forest draws new trees unless the replay keeps the fit's
        repeat seeds.  The mutation, the same refit without them, moves the estimate.
        """
        result = (
            _study(support.law_frame(n=403))
            .identify(OptimalRuleValue())
            .estimate(
                outcome_learner=RandomForestClassifier(n_estimators=20, min_samples_leaf=20),
                treatment_learner=support.treatment_learner(),
                n_folds=5,
                cv_evaluation=True,
                simultaneous=False,
            )
        )
        assert result.estimator.random_state is None
        seeds = [repeat.seed for repeat in result.repeats]
        assert all(seed is not None for seed in seeds)
        refit = type(result.estimator).refit
        calls: list[dict[str, Any]] = []

        def spy(estimator: Any, data: Any, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return refit(estimator, data, **kwargs)

        monkeypatch.setattr(type(result.estimator), "refit", spy)
        grid = ConfounderStrengthGrid(treatment=(0.0, 0.2), outcome=(0.0,))
        surface = simulated_confounding(result, estimand=OPTIMAL, grid=grid)
        assert surface.complete and len(calls) == 1
        keywords = calls[0]
        assert keywords["frozen_seeds"] == seeds
        replay = refit(result.estimator, result.data, **keywords)
        assert replay[OPTIMAL].psi == result[OPTIMAL].psi
        stale = refit(
            result.estimator,
            result.data,
            **{key: value for key, value in keywords.items() if key != "frozen_seeds"},
        )
        # Fresh trees move the estimate by an amount that varies run to run (as little as
        # 5e-5 on CI), so the witness asks only that the stale refit does not reproduce it.
        assert stale[OPTIMAL].psi != result[OPTIMAL].psi

    def test_the_summary_states_the_relearning_reading(self) -> None:
        surface = _surface()
        assert "optimal_rule_reading" in [n.code for n in surface.summary().notes]
        assert "learned_rule_reading" not in [n.code for n in surface.summary().notes]
        assert any(line.startswith("optimal-rule reading") for line in surface.population_lines())

    def test_the_surface_draws(self) -> None:
        assert confounding(_surface()).axes
        with pytest.raises(TypeError):
            sensitivity(_surface())

    def test_strata_refuse_before_any_draw(self, monkeypatch: pytest.MonkeyPatch) -> None:
        result = (
            _study(support.law_frame(n=403), strata=("W2",))
            .identify(OptimalRuleValue())
            .estimate(
                outcome_learner=support.outcome_learner(),
                treatment_learner=support.treatment_learner(),
                n_folds=5,
                cv_evaluation=True,
                simultaneous=False,
                random_state=0,
            )
        )
        row = result.sensitivity.capability("simulated_confounding")
        assert not row.available
        forbid_draw_and_refit(monkeypatch, result.estimator)
        with pytest.raises(CapabilityError) as caught:
            simulated_confounding(result, estimand=OPTIMAL, grid=_GRID)
        assert OPTIMAL_RULE_REPLAY_STRATA_REFUSAL.condition in str(caught.value)
        assert "X11 (f4) in docs/roadmap.md" in str(caught.value)

    @pytest.mark.parametrize(
        ("name", "condition"),
        [
            ("known_regimes", OPTIMAL_RULE_REPLAY_REGIMES_REFUSAL.condition),
            ("method_intermediate_0", "relearning replay at a level of the intermediate"),
        ],
    )
    def test_known_regimes_and_an_intermediate_refuse_before_any_draw(
        self, monkeypatch: pytest.MonkeyPatch, name: str, condition: str
    ) -> None:
        """The public path refuses both, with its reason and roadmap part."""
        result = _composition_pairs(name)[1]
        assert not result.sensitivity.capability("simulated_confounding").available
        forbid_draw_and_refit(monkeypatch, result.estimator)
        with pytest.raises(CapabilityError) as caught:
            estimand = next(key for key in result.estimates if key.startswith("ey_optimal_rule"))
            simulated_confounding(result, estimand=estimand, grid=_GRID)
        message = " ".join(str(caught.value).split())
        assert " ".join(condition.split()) in message
        part = "f4" if name == "known_regimes" else "j4"
        assert f"X11 ({part}) in docs/roadmap.md" in message
