r"""The allowance for regret in the interval of the value of the optimal rule (X331).

The optimal value is estimated by the value of the rules learned in the training folds, which is
lower by their regret :math:`R`.  A two-arm cross-fitted fit estimates it from the effects its
fold fits give every row (:mod:`cleverly.inference.regret`), and the interval adds the estimate to
the end that faces the optimal value.

Each class states one rule of that construction, and its control applies a wrong version of the
rule that the same assertion must reject:

- the estimate and the unsettled share, by hand and against the exact regret of simulated folds;
- the outcome scale, on every loss that reads an effect;
- the side, for the value, its contrasts and both reference directions;
- the interval contains the one without the allowance, on every scale and inside the range;
- the p-value is below alpha exactly when the null lies outside the interval;
- the allowance travels through strata, splits, levels, contrasts, ratios, a stored fit and a
  retarget, and an inventory of every place that builds an estimate says which ones carry it;
- the simultaneous band and the omitted-variable limits add it once;
- fits with no estimate of the regret add nothing, and the printed notes say so.
"""

from __future__ import annotations

import ast
import itertools
import warnings
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import integrate, stats
from scipy.special import expit
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

import cleverly
from cleverly._summary._estimates import estimates_table
from cleverly._support import OPTIMAL_RULE_REASON
from cleverly.estimators.serialize import dumps, loads
from cleverly.inference import (
    RegretAllowance,
    Transform,
    interval_reference,
    make_estimate,
    simultaneous_bands,
)
from cleverly.inference.influence import median_estimates
from cleverly.inference.regret import (
    FoldSpread,
    combined_regret,
    fold_spread,
    mean_regret,
    regret_estimate,
)
from cleverly.inference.results import transform_estimate
from cleverly.interventions import LearnedRule, NaturalCourse, Static
from cleverly.sensitivity import _limits as limits_module
from cleverly.sensitivity import omitted_variable_bounds
from cleverly.validation import refute
from tests.unit import _learned_rule_support as support
from tests.unit.test_learned_rule_ep import FIXED, ep_rule
from tests.unit.test_learned_rule_intermediate import fit_cde

pytestmark = pytest.mark.xdist_group("optimal_rule_regret")

TARGET = "ey_optimal_rule"
VALUE = "ey_optimal_rule[learned rule]"
ALWAYS = "ey_known_regime[always 1]"
CONTRAST = "ate_optimal_rule[learned rule vs always 1]"
REVERSED = "ate_optimal_rule[always 1 vs learned rule]"
FIT: dict[str, Any] = {"outcome": "Y", "treatment": "A", "covariates": support.COVARIATES}


def _rejected(check: Callable[[], None]) -> None:
    """A mutation control: the assertion must fail on the wrong rule."""
    with pytest.raises(AssertionError):
        check()


def _fit(frame: Any = None, fit: dict[str, Any] | None = None, **overrides: Any) -> Any:
    """An optimal-value fit on the law's draw."""
    frame = support.law_frame(400, 1) if frame is None else frame
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            support.learned_tmle(estimands=[TARGET], **overrides)
            .fit(frame, **FIT, **(fit or {}))
            .single()
        )


def _known() -> Any:
    """The contrast fit with the treatment probabilities of the law."""
    frame = support.law_frame(400, 1)
    treated = expit(0.3 * frame["W1"] - 0.2 * frame["W2"])
    frame = frame.assign(g1=treated, g0=1.0 - treated)
    return _fit(frame, {"treatment_probabilities": {0: "g0", 1: "g1"}}, interventions=[Static(1)])


FITS: dict[str, Callable[[], Any]] = {
    "contrast": lambda: _fit(interventions=[Static(1)]),
    "reversed": lambda: _fit(interventions=[Static(1)], reference="learned rule"),
    "natural": lambda: _fit(interventions=[NaturalCourse()]),
    "natural_reversed": lambda: _fit(interventions=[NaturalCourse()], reference="learned rule"),
    "both": lambda: _fit(interventions=[Static(1), NaturalCourse()]),
    "both_reversed": lambda: _fit(
        interventions=[Static(1), NaturalCourse()], reference="learned rule"
    ),
    "strata": lambda: _fit(fit={"strata": ["W2"]}),
    "stacked": lambda: _fit(interventions=[Static(1)], cv_evaluation=False),
    "known": lambda: _known(),
    "repeats": lambda: _fit(interventions=[Static(1)], repeats=3),
}


@cache
def _of(name: str) -> Any:
    return FITS[name]()


def _spread_of(result: Any) -> FoldSpread:
    spread = result.nuisance.regimes.spread
    assert spread is not None
    return spread


def _fold_mean(result: Any, rows: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """R and U on ``rows``, averaged as the fold-evaluated estimate is: 1/V on each fold."""
    spread = _spread_of(result)
    parts = [
        regret_estimate(spread.subset(held), weights[held])
        for held in (np.intersect1d(test, rows) for _, test in result.nuisance.folds)
    ]
    regret, unsettled = np.mean(parts, axis=0)
    return float(regret), float(unsettled)


# ----------------------------------------------------------------- the estimate, by hand


def _by_hand(effects: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """The two averages written out row by row."""
    regret = unsettled = 0.0
    for column, weight in zip(np.asarray(effects, dtype=float).T, weights, strict=True):
        mean = sum(column) / len(column)
        s = float(np.sqrt(sum((value - mean) ** 2 for value in column)))
        tie = 0.5 if mean == 0.0 else 0.0
        wrong = float(stats.norm.cdf(-abs(mean) / s)) if s > 0.0 else tie
        regret += weight * abs(mean) * wrong
        unsettled += weight * 2.0 * wrong
    return regret / sum(weights), unsettled / sum(weights)


#: Three folds (rows) and three covariate rows (columns): settled, near a tie, and in between.
EFFECTS = np.array([[0.50, 0.02, -0.10], [0.45, -0.03, -0.30], [0.55, 0.04, 0.10]])
WEIGHTS = np.array([1.0, 2.0, 5.0])


class TestTheEstimateByHand:
    """R and U on small arrays, with the wrong versions of each factor."""

    def test_three_rows_three_folds_and_weights(self) -> None:
        got = regret_estimate(fold_spread(EFFECTS), WEIGHTS)
        assert got == pytest.approx(_by_hand(EFFECTS, WEIGHTS), rel=1e-6)

    def test_a_subset_is_the_estimate_on_its_rows(self) -> None:
        rows = np.array([1, 2])
        got = regret_estimate(fold_spread(EFFECTS).subset(rows), WEIGHTS[rows])
        assert got == pytest.approx(_by_hand(EFFECTS[:, rows], WEIGHTS[rows]), rel=1e-6)

    def test_the_wrong_factors_are_caught(self) -> None:
        want = _by_hand(EFFECTS, WEIGHTS)
        right = fold_spread(EFFECTS)
        folds = len(EFFECTS)
        wrong = {
            "mean of squares": (FoldSpread(right.mean, right.squares / folds), WEIGHTS),
            "jackknife factor": (
                FoldSpread(right.mean, right.squares * (folds - 1) / folds),
                WEIGHTS,
            ),
            "unweighted": (right, np.ones(3)),
        }
        for name, (spread, weights) in wrong.items():
            got = regret_estimate(spread, weights)
            assert abs(got[0] - want[0]) > 0.02 * want[0], name
            assert abs(got[1] - want[1]) > 0.02 * want[1], name

    def test_one_fold_that_disagrees(self) -> None:
        """The plan's reading: .01 in four folds and .21 in the fifth."""
        effects = np.array([[0.01], [0.01], [0.01], [0.01], [0.21]])
        got = regret_estimate(fold_spread(effects), np.ones(1))
        assert got == pytest.approx((0.0195, 0.780), abs=5e-4)

    def test_folds_that_agree_have_nothing_to_allow_for(self) -> None:
        assert regret_estimate(fold_spread(np.full((5, 4), -0.3)), np.ones(4)) == (0.0, 0.0)

    def test_a_rule_that_never_uses_the_treatment_is_unsettled_everywhere(self) -> None:
        spread = fold_spread(np.zeros((5, 4)))
        assert regret_estimate(spread, np.ones(4)) == (0.0, 1.0)

    def test_a_fit_that_never_uses_the_treatment_says_so(self) -> None:
        """The outcome learner reads the covariates only, so every fold's effect is exactly 0."""

        result = _fit(
            outcome_learner=support.CovariatesOnly(max_iter=1000), interventions=[Static(0)]
        )
        for estimate in result.estimates.values():
            if estimate.regret is not None:
                assert estimate.regret == RegretAllowance(0.0, 0.0, 1.0)
        copied = result["ate_optimal_rule[learned rule vs always 0]"]
        assert copied.psi == copied.std_error == 0.0
        assert copied.ci == (0.0, 0.0)
        assert np.isnan(copied.pvalue)
        notes = {item.code: item for item in estimates_table(result.estimates, level=0.95)[1]}
        assert "regret_copied" in notes
        assert f"{VALUE} 0, unsettled on 100% of the rows" in str(notes["regret_allowance"])
        alone = _fit(outcome_learner=support.CovariatesOnly(max_iter=1000))
        assert alone[VALUE].std_error > 0.0
        assert "unsettled on 100% of the rows" in " ".join(str(alone.summary()).split())


class TestTheEstimateAgainstTheRegret:
    r"""The estimate is about the regret of the fold rules, for a correct regression."""

    #: The slope of the true effect ``slope * W`` with ``W ~ U(-1, 1)``: continuous at 0.
    SLOPE = 1.0
    N, FOLDS, DRAWS = 1000, 10, 1600

    def _draw(self, rng: np.random.Generator) -> tuple[float, float]:
        """The exact mean regret of ten least-squares fold rules, and its estimate."""
        w = rng.uniform(-1.0, 1.0, self.N)
        a = rng.binomial(1, 0.5, self.N).astype(float)
        y = 0.3 * w + a * self.SLOPE * w + rng.normal(size=self.N)
        x = np.column_stack([np.ones(self.N), w, a, a * w])
        fold = np.arange(self.N) % self.FOLDS
        gram, cross = x.T @ x, x.T @ y
        effects = np.empty((self.FOLDS, self.N))
        regret = 0.0
        for v in range(self.FOLDS):
            out = fold == v
            beta = np.linalg.solve(gram - x[out].T @ x[out], cross - x[out].T @ y[out])
            effects[v] = beta[2] + beta[3] * w
            # The rule is wrong between 0 and its own cut, and E[|slope W|; between] is exact.
            assert beta[3] > 0.0
            cut = min(1.0, abs(beta[2] / beta[3]))
            regret += self.SLOPE * cut**2 / 4.0 / self.FOLDS
        return regret, regret_estimate(fold_spread(effects), np.ones(self.N))[0]

    def test_the_mean_estimate_is_within_fifteen_percent(self) -> None:
        rng = np.random.default_rng(331)
        truth, estimate = np.mean([self._draw(rng) for _ in range(self.DRAWS)], axis=0)
        assert estimate == pytest.approx(truth, rel=0.15)
        _rejected(lambda: _assert_close(0.0, truth))

    @pytest.mark.parametrize(("effect", "share"), [(0.05, 0.024), (0.1, 0.054), (0.2, 0.204)])
    def test_a_learner_that_selects_is_far_too_low(self, effect: float, share: float) -> None:
        """The stated limit: BIC keeps a constant effect or drops it, and the folds agree."""
        rng = np.random.default_rng(332)
        n, folds = 1000, 10
        fold = np.arange(n) % folds
        truth, estimate = [], []
        for _ in range(400):
            a = rng.binomial(1, 0.5, n)
            y = effect * a + rng.normal(size=n)
            fitted = np.empty((folds, n))
            for v in range(folds):
                kept = fold != v
                gap = y[kept & (a == 1)].mean() - y[kept & (a == 0)].mean()
                fitted[v] = gap if gap**2 * kept.sum() / 4.0 > np.log(kept.sum()) else 0.0
            truth.append(effect * np.mean(fitted[:, 0] <= 0.0))
            estimate.append(regret_estimate(fold_spread(fitted), np.ones(n))[0])
        assert np.mean(estimate) / np.mean(truth) == pytest.approx(share, rel=0.5)

    @pytest.mark.parametrize(
        ("effect", "expected"),
        [(0.0, 0.117), (0.5, 0.114), (1.0, 0.103), (2.0, 0.062), (3.0, 0.022)],
    )
    def test_the_expectation_at_one_row(self, effect: float, expected: float) -> None:
        """E R of a row whose estimate is normal with s.d. 1 about ``effect``, by quadrature."""

        def integrand(b: float) -> float:
            row = FoldSpread(np.array([b]), np.array([1.0]))
            return regret_estimate(row, np.ones(1))[0] * float(stats.norm.pdf(b - effect))

        value = integrate.quad(integrand, effect - 9.0, effect + 9.0, points=[0.0], limit=200)[0]
        assert value == pytest.approx(expected, abs=6e-4)


def _assert_close(value: float, truth: float) -> None:
    assert value == pytest.approx(truth, rel=0.15)


# ----------------------------------------------------------------- the scale of the outcome


def _continuous(factor: float, rule: LearnedRule) -> Any:
    """A bounded continuous outcome on ``[0, factor]`` under one learned rule."""
    frame = support.law_frame(400, 5)
    noise = np.random.default_rng(6).beta(4.0, 4.0, len(frame))
    frame = frame.assign(Y=factor * (0.5 * noise + 0.5 * frame["Y"] * noise))
    learner = Pipeline(
        [
            ("poly", PolynomialFeatures(2, interaction_only=True, include_bias=False)),
            ("fit", LinearRegression()),
        ]
    )
    return _fit(frame, learned_rule=rule, outcome_learner=learner, q_bounds=(0.0, factor))


RULES: dict[str, Callable[[], LearnedRule]] = {
    "plug_in": LearnedRule,
    "blip": lambda: LearnedRule(loss="blip", learner=LinearRegression()),
    "ep": lambda: ep_rule(sieve=FIXED),
}


@pytest.mark.parametrize("loss", list(RULES))
class TestTheScaleOfTheOutcome:
    """Ten times the outcome gives ten times the allowance and the same unsettled share."""

    def test_ten_times_the_outcome(self, loss: str) -> None:
        one, ten = (_continuous(factor, RULES[loss]())[VALUE].regret for factor in (1.0, 10.0))
        assert one.above > 0.0
        assert one.below == ten.below == 0.0
        assert ten.above == pytest.approx(10.0 * one.above, rel=1e-4)
        assert ten.unsettled == pytest.approx(one.unsettled, rel=1e-4)

    def test_the_mean_effect_is_on_the_outcome_s_own_scale(self, loss: str) -> None:
        """The wrong scale on both fits would keep the factor of ten, so the level is read too.

        A linear regression on all rows gives the effect the fold fits average to. The three
        losses estimate one effect, and the range of 10 separates the scales.
        """
        result = _continuous(10.0, RULES[loss]())
        frame = result.data.covariates
        w = np.asarray(frame, dtype=float)
        a = np.asarray(result.data.treatment, dtype=float)
        x = np.column_stack([np.ones(len(w)), w, a, a[:, None] * w])
        beta = np.linalg.lstsq(x, np.asarray(result.data.outcome, dtype=float), rcond=None)[0]
        direct = beta[3] + w @ beta[4:]
        mean = _spread_of(result).mean

        def right(values: np.ndarray) -> None:
            ratio = float(np.std(values) / np.std(direct))
            assert 0.3 < ratio < 3.0

        right(mean)
        _rejected(lambda: right(10.0 * mean))
        _rejected(lambda: right(mean / 10.0))


# ----------------------------------------------------------------------------- the side


class TestTheSide:
    """The value and a contrast that adds it move up; a contrast that subtracts it moves down."""

    @pytest.mark.parametrize("name", ["contrast", "natural", "both"])
    def test_the_rule_is_added(self, name: str) -> None:
        self._sides(_of(name), up=True)

    @pytest.mark.parametrize("name", ["reversed", "natural_reversed", "both_reversed"])
    def test_the_rule_is_subtracted(self, name: str) -> None:
        self._sides(_of(name), up=False)

    @staticmethod
    def _sides(result: Any, *, up: bool) -> None:
        value = result[VALUE].regret
        weights = np.asarray(result.data.weights, dtype=float)
        want = _fold_mean(result, np.arange(len(weights)), weights)
        assert value.below == 0.0
        assert (value.above, value.unsettled) == pytest.approx(want)
        assert value.above > 0.0
        contrasts = 0
        for name, estimate in result.estimates.items():
            if name.startswith("ate_optimal_rule"):
                contrasts += 1
                assert name.startswith("ate_optimal_rule[learned rule vs") is up
                expected = (0.0, value.above) if up else (value.above, 0.0)
                assert (estimate.regret.below, estimate.regret.above) == expected, name
                assert estimate.regret.unsettled == value.unsettled
            elif name != VALUE:
                assert estimate.regret is None, name
        assert contrasts >= 1

    def test_the_two_directions_are_mirror_images(self) -> None:
        forward, backward = _of("contrast")[CONTRAST], _of("reversed")[REVERSED]
        assert backward.ci == pytest.approx(tuple(-end for end in reversed(forward.ci)))
        assert backward.pvalue == pytest.approx(forward.pvalue)
        assert forward.ci[0] - replace(forward, regret=None).ci[0] == 0.0


# ------------------------------------------------------------- contains today's interval


CURVE = np.array([0.6, -0.15, -0.15, -0.15, 0.6, -0.15, -0.15, -0.45])
SKEWED = np.array([3.0, -1.0, -1.0, -1.0, 2.0, -2.0, 0.5, -0.5])
UP = RegretAllowance(0.0, 0.05, 0.3)
LOGIT = Transform(
    "logit",
    lambda p: np.log(p / (1.0 - p)),
    lambda x: 1.0 / (1.0 + np.exp(-x)),
    lambda p: 1.0 / (p * (1.0 - p)),
)
#: The values of a bounded mean read the logit scale, and only within the range.
BOUNDS = (0.0, 1.0)


def _mean(psi: float, regret: RegretAllowance | None = UP, **options: Any) -> Any:
    level = make_estimate(
        VALUE, psi, CURVE, n=8, scale="level", rule_widened=False, regret=regret, **options
    )
    return replace(level, bounds=BOUNDS)


def _mover(regret: RegretAllowance | None = UP) -> Any:
    return _of("contrast").contrast(lambda p: p[0] - p[1], [VALUE, ALWAYS])


def _scales() -> dict[str, Any]:
    real = _of("contrast")
    identity = make_estimate(
        VALUE, 0.4, CURVE / 4, n=8, scale="difference", rule_widened=False, regret=UP
    )
    return {
        "range_logit": _mean(0.4),
        "range_logit_near_one": _mean(0.93),
        "identity": identity,
        "skew_t": make_estimate(
            VALUE,
            1.0,
            SKEWED,
            n=8,
            rule_widened=False,
            outcome_family="gaussian",
            regret=RegretAllowance(0.2, 0.3, 0.3),
        ),
        "transform": transform_estimate(_mean(0.4), LOGIT),
        "real_value": real[VALUE],
        "real_contrast": real[CONTRAST],
        "real_reversed": _of("reversed")[REVERSED],
        "mover": _mover(),
        "ratio": real.ratio(VALUE, ALWAYS),
        "ratio_below": real.ratio(ALWAYS, VALUE),
        "odds_ratio": real.ratio(VALUE, ALWAYS, kind="or"),
    }


SCALES = [
    "range_logit",
    "range_logit_near_one",
    "identity",
    "skew_t",
    "transform",
    "real_value",
    "real_contrast",
    "real_reversed",
    "mover",
    "ratio",
    "ratio_below",
    "odds_ratio",
]


def _contains(outer: tuple[float, float], inner: tuple[float, float]) -> None:
    assert outer[0] <= inner[0] < inner[1] <= outer[1]
    assert outer != inner


class TestTheIntervalContainsTodays:
    """Both ends move outward on the reported scale, and stay inside the range."""

    @pytest.mark.parametrize("scale", SCALES)
    def test_on_every_scale(self, scale: str) -> None:
        estimate = _scales()[scale]
        today = replace(estimate, regret=None).ci
        _contains(estimate.ci, today)
        low, high = estimate.ci
        assert low == pytest.approx(today[0] - estimate.regret.below) or low == 0.0
        assert high == pytest.approx(today[1] + estimate.regret.above) or high == 1.0
        inward = (today[0] + estimate.regret.below, today[1] - estimate.regret.above)
        _rejected(lambda: _contains(inward, today))

    def test_the_scales_are_the_ones_named(self) -> None:
        scales = _scales()
        assert scales["range_logit"].interval_scale == "range_logit"
        assert scales["identity"].interval_scale == "identity"
        assert scales["skew_t"].interval_scale == "skew_t"
        assert scales["mover"].interval_scale == "mover"
        assert scales["ratio"].scale == scales["odds_ratio"].scale == "ratio"
        assert scales["transform"].transform is not None

    def test_the_range_cuts_the_upper_end(self) -> None:
        near = _mean(0.93)
        today = replace(near, regret=None).ci
        assert today[1] < 1.0 < today[1] + UP.above
        assert near.ci == (today[0], 1.0)

    def test_a_clustered_value_near_one(self) -> None:
        """A clustered mean reads the level scale, so today's interval can leave the range.

        The moved one ends at the range, and holds every value in it that today's holds.
        """
        near = _mean(0.93, cluster=np.repeat(np.arange(4), 2))
        assert near.interval_scale == "identity"
        today = replace(near, regret=None).ci
        assert today[1] > 1.0
        assert near.ci == (max(today[0], 0.0), 1.0)
        assert near.wald_test(1.0).pvalue >= near.alpha

    def test_a_ratio_stays_nonnegative(self) -> None:
        ratio = replace(_scales()["ratio"], regret=RegretAllowance(50.0, 0.0, 0.3))
        assert ratio.ci[0] == 0.0

    def test_an_interval_that_is_withheld_stays_withheld(self) -> None:
        """A constant arm cell has no spread to read, and the allowance does not invent one."""
        bare = make_estimate(VALUE, 0.4, np.full(8, np.nan), n=8, rule_widened=False, regret=UP)
        assert np.isnan(bare.ci).all()
        assert np.isnan(bare.pvalue)


# --------------------------------------------------------- the p-value inverts the interval


def _agrees(estimate: Any, nulls: np.ndarray, test: Any = None) -> None:
    """The p-value is below alpha exactly at the nulls outside the interval."""
    test = estimate if test is None else test
    low, high = estimate.ci
    seen = set()
    for null in nulls:
        if min(abs(null - low), abs(null - high)) < 1e-9:
            continue
        outcome = test.wald_test(float(null))
        assert (outcome.pvalue < estimate.alpha) == (not low <= null <= high), null
        assert outcome.null == null
        seen.add(outcome.pvalue < estimate.alpha)
    assert seen == {True, False}


class TestThePValue:
    """The test moves the null toward the estimate by the allowance."""

    @pytest.mark.parametrize("scale", SCALES)
    def test_it_agrees_with_the_interval_on_a_grid(self, scale: str) -> None:
        estimate = _scales()[scale]
        low, high = estimate.ci
        today = replace(estimate, regret=None)
        # The p-value inverts the interval only where the limits are nested in the level.
        nested = [replace(today, alpha=float(a)).ci for a in np.linspace(0.005, 0.5, 60)]
        assert all(a[0] <= b[0] and b[1] <= a[1] for a, b in itertools.pairwise(nested))
        width = high - low
        edges = [end + step for end in (*estimate.ci, *today.ci) for step in (-1e-4, 1e-4)]
        nulls = np.array([*np.linspace(low - width, high + width, 60), *edges])
        # A transform or a ratio refuses a null outside its domain; every other one is tested.
        if estimate.scale == "ratio":
            nulls = nulls[nulls > 0.0]
        if estimate.transform is not None:
            nulls = np.append(nulls[(nulls > 0.0) & (nulls < 1.0)], [1e-6, 1.0 - 1e-6])
        _agrees(estimate, nulls)
        _rejected(lambda: _agrees(estimate, nulls, test=today))

    @pytest.mark.parametrize("scale", ["transform", "ratio"])
    def test_a_null_outside_the_domain_is_refused(self, scale: str) -> None:
        with pytest.raises(ValueError):
            _scales()[scale].wald_test(-0.5)

    def test_a_null_outside_the_range_has_p_value_zero(self) -> None:
        """An estimate of .95 with .3 above reaches 1.2 without the range's cut."""
        big = RegretAllowance(0.0, 0.3, 0.5)
        logit = _mean(0.95, big)
        identity = replace(logit, scale="difference", name="contrast")
        for estimate in (logit, identity):
            assert estimate.bounds == BOUNDS
            assert estimate.wald_test(1.2).pvalue == 0.0
            assert estimate.wald_test(-0.2).pvalue == 0.0
            assert estimate.ci[1] == 1.0
            assert estimate.wald_test(1.0).pvalue >= estimate.alpha

    def test_the_statistic_is_zero_where_the_allowance_reaches_the_estimate(self) -> None:
        estimate = _scales()["identity"]
        test = estimate.wald_test(estimate.psi + 0.5 * UP.above)
        assert (test.statistic, test.pvalue) == (0.0, 1.0)
        beyond = estimate.wald_test(estimate.psi + 2.0 * UP.above)
        assert beyond.statistic == pytest.approx(-UP.above / estimate.std_error)
        # On the other side nothing moves.
        below = estimate.psi - 0.1
        assert estimate.wald_test(below) == replace(estimate, regret=None).wald_test(below)

    def test_a_rule_that_copies_its_comparator(self) -> None:
        """A standard error of 0 with an allowance: 1 inside the interval and 0 outside."""
        frame = support.law_frame(400, 1)
        frame = frame.assign(Y=np.maximum(frame["Y"], (frame["A"] * (frame.index % 2)).to_numpy()))
        result = _fit(frame, interventions=[Static(1)])
        estimate = result[CONTRAST]
        assert estimate.psi == estimate.std_error == 0.0
        reach = estimate.regret.above
        assert reach > 0.0
        assert estimate.ci == (0.0, reach)
        assert estimate.wald_test(0.0).pvalue == 1.0
        assert estimate.wald_test(0.5 * reach).pvalue == 1.0
        assert estimate.wald_test(2.0 * reach).pvalue == 0.0
        assert estimate.wald_test(-0.01).pvalue == 0.0
        assert estimate.wald_test(-0.01).statistic == np.inf

    def test_the_ends_of_an_interval_without_spread_are_inside_it(self) -> None:
        """``psi + above - above`` can round past ``psi``, so the finished ends are compared."""
        allowance = RegretAllowance(0.025, 0.05, 0.3)
        rounded = 0
        for psi in np.linspace(0.01, 0.99, 99):
            estimate = make_estimate(
                CONTRAST,
                float(psi),
                np.zeros(8),
                n=8,
                scale="difference",
                rule_widened=False,
                regret=allowance,
            )
            low, high = estimate.ci
            rounded += high - allowance.above > psi or low + allowance.below < psi
            assert estimate.wald_test(low).pvalue == estimate.wald_test(high).pvalue == 1.0
            assert estimate.wald_test(float(np.nextafter(low, -1.0))).pvalue == 0.0
            assert estimate.wald_test(float(np.nextafter(high, 2.0))).pvalue == 0.0
        assert rounded > 0


# ------------------------------------------------------------------------- how it travels


class TestPropagation:
    """Averages average it, and a function of estimates takes it by its gradient."""

    def test_strata_and_their_marginal(self) -> None:
        result = _of("strata")
        weights = np.asarray(result.data.weights, dtype=float)
        level = np.asarray(support.law_frame(400, 1)["W2"], dtype=float)
        shares, amounts, unsettled = [], [], []
        for value in (0.0, 1.0):
            rows = np.flatnonzero(level == value)
            want = _fold_mean(result, rows, weights)
            record = result[f"{VALUE}[W2={value}]"].regret
            assert (record.above, record.unsettled) == pytest.approx(want)
            assert record.below == 0.0
            shares.append(weights[rows].sum() / weights.sum())
            amounts.append(want[0])
            unsettled.append(want[1])
        assert amounts[0] != pytest.approx(amounts[1], rel=0.05)
        marginal = result[VALUE].regret
        assert marginal.above == pytest.approx(np.dot(shares, amounts))
        assert marginal.unsettled == pytest.approx(np.dot(shares, unsettled))
        _rejected(lambda: _same(marginal.above, float(np.mean(amounts))))

    def test_the_difference_of_two_strata_reaches_both_ways(self) -> None:
        result = _of("strata")
        names = [f"{VALUE}[W2=1.0]", f"{VALUE}[W2=0.0]"]
        top, bottom = (result[name].regret for name in names)
        record = result.contrast(lambda p: p[0] - p[1], names).regret
        assert record.above == pytest.approx(top.above)
        assert record.below == pytest.approx(bottom.above)
        assert record.unsettled == max(top.unsettled, bottom.unsettled)

    def test_repeated_splits_average(self) -> None:
        result = _of("repeats")
        parts = [
            regret_estimate(draw.nuisance.regimes.spread, result.data.weights)
            for draw in result.repeats
        ]
        assert len(parts) == 3
        amounts = [part[0] for part in parts]
        assert len(set(amounts)) == 3
        value = result[VALUE]
        assert value.regret.above == pytest.approx(np.mean(amounts))
        assert value.regret.unsettled == pytest.approx(np.mean([part[1] for part in parts]))
        for wrong in (amounts[0], max(amounts)):
            _rejected(lambda wrong=wrong: _same(value.regret.above, wrong))
        assert result[CONTRAST].regret.above == value.regret.above
        always = result[ALWAYS]
        contrast = result.contrast(lambda p: p[0] - p[1], [VALUE, ALWAYS])
        assert contrast.regret.above == pytest.approx(value.regret.above)
        ratio = result.ratio(VALUE, ALWAYS)
        assert ratio.regret.above == pytest.approx(value.regret.above / always.psi)

    def test_ratios_by_hand(self) -> None:
        result = _of("contrast")
        value, always = result[VALUE], result[ALWAYS]
        # Values far from 1, so a gradient that leaves out the ratio itself is caught.
        low = replace(always, psi=0.2)
        estimates = {**result.estimates, ALWAYS: low}
        moved = replace(result, estimates=estimates)
        above = value.regret.above
        psi, base = value.psi, low.psi

        top = moved.ratio(VALUE, ALWAYS)
        assert top.psi == pytest.approx(psi / base)
        assert (top.regret.below, top.regret.above) == pytest.approx((0.0, above / base))
        _rejected(lambda: _same(top.regret.above, above / psi))

        bottom = moved.ratio(ALWAYS, VALUE)
        assert (bottom.regret.below, bottom.regret.above) == pytest.approx(
            (above * base / psi**2, 0.0)
        )
        odds = moved.ratio(VALUE, ALWAYS, kind="or")
        slope = (1.0 / (1.0 - psi) ** 2) / (base / (1.0 - base))
        assert odds.regret.above == pytest.approx(above * slope)
        assert odds.regret.unsettled == value.regret.unsettled

    def test_a_smooth_function_by_hand(self) -> None:
        result = _of("contrast")
        value, always = result[VALUE], result[ALWAYS]
        lowered = result.contrast(lambda p: p[1] / p[0], [VALUE, ALWAYS]).regret
        assert lowered.below == pytest.approx(
            value.regret.above * always.psi / value.psi**2, rel=1e-5
        )
        assert lowered.above == 0.0
        known = result.contrast(lambda p: 1.0 - p[0], [ALWAYS])
        assert known.regret is None

    def test_a_transform_keeps_the_reported_amount(self) -> None:
        assert transform_estimate(_mean(0.4), LOGIT).regret == UP

    def test_the_levels_of_an_intermediate(self) -> None:
        levels = fit_cde(estimands=[TARGET])
        records = [levels[z][VALUE].regret for z in (0.0, 1.0)]
        assert all(record.above > 0.0 for record in records)
        assert records[0].above != pytest.approx(records[1].above, rel=0.01)
        for z, record in zip((0.0, 1.0), records, strict=True):
            want = regret_estimate(_spread_of(levels[z]), levels[z].data.weights)
            assert (record.above, record.unsettled) == pytest.approx(want)

    def test_a_stored_fit_and_a_retarget(self) -> None:
        result = _of("contrast")
        restored = loads(dumps(result))
        for name, estimate in result.estimates.items():
            assert restored[name].regret == estimate.regret
            assert restored[name].ci == estimate.ci
        estimates, *_ = restored.estimator.retarget(
            restored.data, restored.nuisance, estimands=(TARGET,)
        )
        assert estimates[VALUE].regret == result[VALUE].regret
        assert estimates[VALUE].support.label == "experimental"
        assert estimates[VALUE].support.reason == OPTIMAL_RULE_REASON

    @pytest.mark.parametrize("fit", ["contrast", "reversed", "natural", "stacked", "known"])
    def test_a_retarget_of_one_name_keeps_the_label(self, fit: str) -> None:
        """The contrast alone, or a comparator alone, is still a part of the optimal rule's fit."""
        result = _of(fit)
        for name, reported in result.estimates.items():
            stem = name.split("[")[0]
            alone, _ = result.estimator.retarget(
                result.data,
                result.nuisance,
                estimands=(stem,),
                conditions=result.config.support_conditions,
            )
            assert alone[name].support == reported.support
            assert alone[name].support.label == "experimental"
            assert alone[name].ci == reported.ci
            frame = result.diagnostics.truncation_curve(bounds=[0.01], estimands=[name])
            assert set(frame["support"]) == {"experimental"}

    def test_a_model_for_each_arm(self) -> None:
        """``outcome_by_arm=True`` reads the effect of two models, refitted here by hand."""
        result = _fit(outcome_by_arm=True)
        data = result.data
        design = np.asarray(data.covariates, dtype=float)
        outcome, treated = np.asarray(data.outcome, dtype=float), np.asarray(data.treatment)
        effects = []
        for train, _ in result.nuisance.folds:
            means = []
            for arm in (0, 1):
                rows = train[treated[train] == arm]
                learner = clone(result.estimator.outcome_learner).fit(design[rows], outcome[rows])
                means.append(learner.predict_proba(design)[:, 1])
            effects.append(means[1] - means[0])
        spread = _spread_of(result)
        want = fold_spread(np.array(effects))
        assert spread.mean == pytest.approx(want.mean, abs=1e-5)
        assert spread.squares == pytest.approx(want.squares, abs=1e-5)
        assert np.ptp(want.mean) > 0.05

    def test_weights_enter_the_average(self) -> None:
        frame = support.law_frame(400, 1).assign(w=lambda f: 1.0 + 3.0 * (f["W1"] > 0))
        result = _fit(frame, {"weights": "w"})
        rows = np.arange(len(frame))
        want = _fold_mean(result, rows, np.asarray(frame["w"], dtype=float))[0]
        assert result[VALUE].regret.above == pytest.approx(want)
        plain = _fold_mean(result, rows, np.ones(len(frame)))[0]
        _rejected(lambda: _same(plain, want))

    def test_the_median_over_draws_refuses_it(self) -> None:
        with pytest.raises(ValueError, match="allowance for regret"):
            median_estimates([{VALUE: _mean(0.4)}, {VALUE: _mean(0.41)}])

    def test_parts_must_agree_on_having_one(self) -> None:
        with pytest.raises(RuntimeError, match="defect"):
            mean_regret([UP, None])
        assert mean_regret([None, None]) is None
        assert combined_regret([None], [1.0]) is None

    @pytest.mark.parametrize(
        "fields", [(-0.1, 0.0, 0.5), (0.0, np.nan, 0.5), (0.0, np.inf, 0.5), (0.0, 0.1, 1.5)]
    )
    def test_the_record_refuses_values_outside_its_domain(self, fields: Any) -> None:
        with pytest.raises(ValueError):
            RegretAllowance(*fields)


def _same(value: float, other: float) -> None:
    assert value == pytest.approx(other, rel=1e-3)


#: Every place in ``src/cleverly`` that builds an estimate, or changes the value of one, without
#: passing ``regret=``, and why no allowance reaches it.
ARMS = "reads arm means or their contrasts, never a learned rule"
OWN = "an estimator with its own targets, which offers no optimal rule"
WAIVED: dict[tuple[str, str], str] = {
    ("effect_curves.py", "score_assessment.estimate"): OWN,
    ("estimators/atmle_result.py", "fit_trial_effect"): OWN,
    ("estimators/atmle_result.py", "refit_trial_effect"): OWN,
    ("estimators/base.py", "TMLEResult._unreported_ratio"): ARMS,
    ("estimators/base.py", "TMLEResult.coefficients"): "coefficients of a working model",
    ("estimators/base.py", "TMLEResult._projection_coefficients"): "coefficients of a projection",
    ("estimators/dose_response.py", "DoseResponseTMLE._target"): OWN,
    ("estimators/iptw.py", "AdaptiveIPTW._assemble"): OWN,
    ("estimators/iptw.py", "AdaptiveIPTW._record.with_error"): OWN,
    ("estimators/mediation.py", "MediationTMLE._static_estimates"): OWN,
    ("estimators/mediation.py", "MediationTMLE._incremental_estimates"): OWN,
    ("estimators/tmle.py", "_with_arm_components"): ARMS,
    ("estimators/two_phase.py", "_rebuilt"): "two-phase sampling refuses learned rules",
    ("inference/influence.py", "median_estimates"): "refuses an estimate with an allowance",
    ("inference/influence.py", "ratio_estimates"): ARMS,
    ("longitudinal/blip.py", "BlipProjection._estimates"): OWN,
    ("longitudinal/estimator.py", "LongitudinalResult.coefficients"): OWN,
    ("longitudinal/estimator.py", "_estimates"): OWN,
    ("longitudinal/estimator.py", "_policy_estimates"): OWN,
    ("longitudinal/estimator.py", "_msm_estimates"): OWN,
    ("longitudinal/structural.py", "StructuralNestedMean._estimates.build"): OWN,
    ("sensitivity/_tilt_targeting.py", "targeted_tilt_estimates.report.finish"): ARMS,
    ("sensitivity/missingness.py", "_plugin_spread"): ARMS,
    ("sensitivity/missingness.py", "_tilt_points"): ARMS,
    ("survival/longitudinal_result.py", "build_result.build"): OWN,
    ("survival/result.py", "build_estimates.build"): OWN,
    ("survival/result.py", "_TargetedRisks._derive"): OWN,
    ("survival/result.py", "ContinuousSurvivalResult._restricted"): OWN,
    ("targets/base.py", "TargetContext.finish_unscaled"): "working-model and projection targets",
}
CARRIED = {
    ("estimators/_strata.py", "stratum_mixture"),
    ("estimators/tmle.py", "TMLE._stratum_estimates.embedded"),
    ("estimators/tmle.py", "_average_over_folds"),
    ("inference/influence.py", "make_estimate"),
    ("inference/results.py", "smooth_contrast"),
    ("inference/results.py", "transform_estimate"),
    ("inference/results.py", "ratio_contrast"),
    ("interventions/learned.py", "mean_over_splits"),
    ("targets/base.py", "TargetContext.finish"),
}


def _construction_sites() -> dict[tuple[str, str], bool]:
    """Each function that builds an estimate or replaces its value, and whether it passes on."""
    root = Path(cleverly.__file__).parent
    sites: dict[tuple[str, str], bool] = {}
    for path in sorted(root.rglob("*.py")):

        def visit(node: ast.AST, scope: tuple[str, ...], path: Path = path) -> None:
            if isinstance(node, ast.FunctionDef | ast.ClassDef):
                scope = (*scope, node.name)
            if isinstance(node, ast.Call):
                called = getattr(node.func, "id", getattr(node.func, "attr", ""))
                fields = {keyword.arg for keyword in node.keywords}
                if called in ("ParameterEstimate", "make_estimate") or (
                    called == "replace" and "psi" in fields
                ):
                    key = (path.relative_to(root).as_posix(), ".".join(scope))
                    sites[key] = sites.get(key, True) and "regret" in fields
            for child in ast.iter_child_nodes(node):
                visit(child, scope)

        visit(ast.parse(path.read_text(encoding="utf-8")), ())
    return sites


def test_every_construction_site_carries_the_allowance_or_says_why_not() -> None:
    """A new way to build an estimate must state what it does with the allowance."""
    sites = _construction_sites()
    assert {key for key, carries in sites.items() if carries} == CARRIED
    assert {key for key, carries in sites.items() if not carries} == set(WAIVED)


# ------------------------------------------------------------ the band and the limits


class TestTheBandAndTheLimits:
    """A simultaneous band and an omitted-variable limit each add the allowance once."""

    def test_the_band_contains_the_band_without_it(self) -> None:
        estimates = {name: _of("natural")[name] for name in (VALUE,)}
        strata = {name: e for name, e in _of("strata").estimates.items() if "W2" in name}
        for chosen in (estimates, strata):
            bare = {name: replace(e, regret=None) for name, e in chosen.items()}
            ours, today = (
                simultaneous_bands(chosen_, n_replicates=200, random_state=0)
                for chosen_ in (chosen, bare)
            )
            assert ours.critical_value == today.critical_value
            for name, estimate in chosen.items():
                low, high = ours.bands[name]
                assert low == today.bands[name][0]
                assert high == pytest.approx(today.bands[name][1] + estimate.regret.above)

    def test_the_band_stays_in_the_range(self) -> None:
        level = _mean(0.93, RegretAllowance(0.0, 0.45, 0.3))
        band = simultaneous_bands({VALUE: level}, n_replicates=200, random_state=0)
        assert band.bands[VALUE][1] == 1.0

    def test_a_moved_mover_contrast_keeps_the_allowance(self) -> None:
        """An end moved off a MOVER contrast adds the amount once, whatever its standard error."""
        ours, bare = _mover(), replace(_mover(), regret=None)
        moved = {"level": 0.9, "sided": "one", "psi": 0.02, "std_error": 2.0 * ours.std_error}
        with_it, without = (interval_reference(item, **moved) for item in (ours, bare))
        assert ours.interval_scale == "mover" and ours.regret.above > 0.0
        assert with_it.lower_half_width == pytest.approx(without.lower_half_width)
        assert with_it.upper_half_width - without.upper_half_width == pytest.approx(
            ours.regret.above
        )

    @pytest.mark.parametrize("fit", ["contrast", "reversed"])
    @pytest.mark.parametrize("strength", [0.0, 0.05])
    def test_the_limits_move_by_the_allowance(self, fit: str, strength: float) -> None:
        result = _of(fit)
        for name in (VALUE, CONTRAST if fit == "contrast" else REVERSED):
            self._moves_once(result, name, strength)

    @staticmethod
    def _moves_once(result: Any, name: str, strength: float) -> None:
        bare = replace(
            result,
            estimates={key: replace(e, regret=None) for key, e in result.estimates.items()},
        )
        ours, today = (
            omitted_variable_bounds(item, name, cf_y=strength, cf_d=strength)
            for item in (result, bare)
        )
        record = result[name].regret
        assert (ours.lower, ours.upper) == (today.lower, today.upper)
        assert ours.ci_lower == pytest.approx(today.ci_lower - record.below, abs=1e-12)
        assert ours.ci_upper == pytest.approx(today.ci_upper + record.above, abs=1e-12)
        assert record.total > 1e-4

    def test_adding_it_again_in_the_rule_is_caught(self, monkeypatch: Any) -> None:
        rule = limits_module.interval_reference
        record = _of("contrast")[VALUE].regret

        def twice(estimate: Any, **options: Any) -> Any:
            reference = rule(estimate, **options)
            return replace(reference, upper=reference.upper + record.above)

        def check() -> None:
            # A one-sided 97.5% limit is the end of the two-sided 95% interval.
            ours = omitted_variable_bounds(_of("contrast"), VALUE, cf_y=0.0, cf_d=0.0, level=0.975)
            assert ours.ci_upper == pytest.approx(_of("contrast")[VALUE].ci[1], abs=1e-9)

        check()
        monkeypatch.setattr(limits_module, "interval_reference", twice)
        _rejected(check)


# ------------------------------------------------------ the fits without one, and the notes


class TestTheFitsWithoutAnAllowance:
    """No estimate of the regret means no allowance, and the text says so."""

    @pytest.mark.parametrize(
        ("overrides", "why"),
        [
            (
                {"cross_fit": False, "cv_evaluation": False},
                "one rule learned on every row shows no difference between folds",
            ),
            (
                {
                    "learned_rule": LearnedRule(
                        loss="weighted_classification", learner=LogisticRegression()
                    )
                },
                "a classifier's score is not an effect",
            ),
        ],
    )
    def test_the_record_says_why(self, overrides: dict[str, Any], why: str) -> None:
        result = _fit(**overrides)
        assert all(estimate.regret is None for estimate in result.estimates.values())
        text = result.extra["learned_rule"].describe()
        assert f"best rule: {why}." in text
        assert "adds an estimate of the gap" not in text

    def test_the_value_of_the_learned_rules_has_none(self) -> None:
        learned = support.fit(support.law_frame(400, 1), interventions=[Static(1)])
        optimal = _of("contrast")
        assert all(estimate.regret is None for estimate in learned.estimates.values())
        assert learned.nuisance.fold_effect_spread is None
        ours, theirs = optimal[VALUE], learned[support.NAME]
        assert (ours.psi, ours.std_error) == (theirs.psi, theirs.std_error)
        np.testing.assert_array_equal(ours.influence_curve, theirs.influence_curve)
        assert "regret_allowance" not in str(learned.summary())

    def test_the_printed_note_and_the_row(self) -> None:
        result = _of("reversed")
        text = " ".join(str(result.summary()).split())
        assert "an estimate of the gap between the learned rules and the best rule" in text
        value, contrast = result[VALUE], result[REVERSED]
        assert f"{VALUE} {value.regret.above:.2g}" in text
        assert "at the upper end" in text
        assert "at the lower end" in text
        full = " ".join(result.extra["learned_rule"].describe().split())
        assert "minus the value of a comparator" not in full
        assert "in the order its name gives" in full
        row = contrast.to_dict()
        assert row["regret_below"] == contrast.regret.below > 0.0
        assert row["regret_above"] == 0.0
        assert row["unsettled_share"] == contrast.regret.unsettled
        assert "regret_below" not in result[ALWAYS].to_dict()

    def test_the_forest_draws_the_moved_interval(self) -> None:
        pytest.importorskip("matplotlib")
        from tests.unit.test_plotting_core import _interval_segments

        fig = _of("contrast").plot()
        drawn = {
            text.get_text(): segment[:, 0]
            for ax in fig.axes
            for text, segment in zip(
                ax.get_yticklabels(),
                sorted(_interval_segments(ax), key=lambda seg: -seg[0, 1]),
                strict=True,
            )
        }
        estimate = _of("contrast")[CONTRAST]
        ends = next(value for name, value in drawn.items() if name.startswith("ate_optimal_rule"))
        assert ends == pytest.approx(estimate.ci)
        low, high = estimate.psi - ends[0], ends[1] - estimate.psi
        assert high - low == pytest.approx(estimate.regret.above)

    def test_a_negative_control_outcome_reads_the_test_with_the_allowance(self) -> None:
        """An unrelated outcome: the z is after the allowance, and the text says so."""
        frame = support.law_frame(400, 4)
        treated = expit(0.3 * frame["W1"].to_numpy() - 0.2 * frame["W2"].to_numpy())
        known = {"treatment_probabilities": np.column_stack([1.0 - treated, treated])}
        result = _fit(frame, known, interventions=[Static(1)])
        control = np.random.default_rng(0).binomial(1, 0.5, len(frame)).astype(float)
        report = refute(
            result,
            estimand=CONTRAST,
            tests=("negative_control_outcome",),
            negative_control_outcome=control,
        )
        (test,) = report.tests
        assert "after the allowance for the regret of the learned rules" in test.detail
        without = float(test.detail.split("the estimate is ")[1].split(" standard")[0])
        assert without < test.statistic < 0.0
        assert test.statistic_pvalue == pytest.approx(2.0 * stats.norm.sf(-test.statistic))
