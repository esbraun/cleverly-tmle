r"""The limits of the learned-rule omitted-variable bound (X11 part (n2), PR 2).

The limits of a cross-fitted learned-rule bound read the fold-norm scale
:math:`\bar\nu = \sum_v \omega_v \hat\nu_v`, each fold's norm a cross-fitted Lemma 3 estimate on
that fold's own rows, and the upper limit of the value of the optimal rule reads the exact
:math:`\nu^2_{\sup}` with a known mechanism and the doubly robust majorant
:math:`M_K \ge \nu^2_{\sup}` otherwise.

* W7: :math:`\nu < \bar\nu < \nu_{\rm diag}` on a fit whose fold rules differ, each fold norm is
  the fold's own mean, and the mean over every row moves it.
* W8: the curve of :math:`\bar\nu` is the Gateaux derivative in the row weights, with mutation
  controls for the fold factor, the stacked fold-weight term and the stratum share term; at zero
  strength the limits are the estimate's interval, under the estimate's own variance rule.
* W10: the majorant bounds the vertex moment, its score has mean :math:`M_K` at the truth and
  falls short by the Lemma 3 remainder otherwise.
* W16: each limit lies outside its point bound on a grid of strengths.
* W17: a learned-rule limit never reads better than the estimate it adjusts.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import itertools
import warnings
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from cleverly.exceptions import CapabilityError
from cleverly.inference.cluster import influence_variance
from cleverly.interventions import Static
from cleverly.sensitivity import _rule_bound as rule_bound
from cleverly.sensitivity import _summaries as ov_summaries
from cleverly.sensitivity import omitted_variable as ov
from cleverly.sensitivity._rule_bound import (
    FOLD_DISAGREEMENT_MIN,
    FOLD_T_MIN,
    c6nu_failure,
    combined_rule_regimes,
    disagreement_counts,
    fold_norm_precision,
    fold_norm_scale,
    fold_weights,
    majorant_weights,
    vertex_moments,
)
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import CalibrationScope, Resolution, VerdictEvidence
from tests.unit import _learned_rule_support as support
from tests.unit import _rule_bound_support as exact
from tests.unit.test_learned_rule_optimal_compositions import _engine_pair
from tests.unit.test_learned_rule_optimal_compositions import _pairs as _composition_pairs

pytestmark = pytest.mark.filterwarnings("ignore")

NAME = support.NAME
OPTIMAL = "ey_optimal_rule[optimal rule]"


@functools.cache
def _fit(kind: str) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "fold":
            return support.fit()
        if kind == "stacked":
            frame = support.law_frame()
            rng = np.random.default_rng(3)
            frame = frame.assign(w=rng.lognormal(0.0, 0.8, len(frame)))
            return (
                support.learned_tmle(cv_evaluation=False)
                .fit(frame, outcome="Y", treatment="A", covariates=support.COVARIATES, weights="w")
                .single()
            )
        if kind == "repeats":
            return support.fit(repeats=3)
        if kind == "unequal_folds":
            # 403 rows over five folds give folds of 81 and 80 rows, so the fold curve's
            # rescale V n_v / n is not 1 on every fold.
            return support.fit(support.law_frame(403, 2))
        if kind == "clustered":
            frame = support.law_frame()
            rng = np.random.default_rng(5)
            sizes = rng.integers(1, 7, len(frame))
            cluster = np.repeat(np.arange(len(sizes)), sizes)[: len(frame)]
            frame = frame.assign(cluster=cluster)
            return (
                support.learned_tmle()
                .fit(frame, outcome="Y", treatment="A", covariates=support.COVARIATES, id="cluster")
                .single()
            )
        if kind == "in_sample":
            return support.fit(cross_fit=False, cv_evaluation=False)
        if kind == "optimal":
            return support.fit(estimands=["ey_optimal_rule"])
        if kind == "optimal_stacked":
            return support.fit(estimands=["ey_optimal_rule"], cv_evaluation=False)
    raise AssertionError(kind)


def _name(result: Any) -> str:
    return next(name for name in result.estimates if name.startswith(("ey_learned", "ey_optimal")))


def _fold_scores(result: Any, split: int = 0) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Each fold rule's Lemma 3 score at every row, rebuilt by hand, and the folds."""
    g = exact.bounded_mechanism(result, split)
    nuisance = result.repeats[split].nuisance
    rules = np.asarray(ov.fold_rules(nuisance))
    rows = np.arange(g.shape[0])
    observed = exact.at_observed(np.arange(g.shape[1])[None].repeat(g.shape[0], 0), result)
    scores = []
    for v in range(rules.shape[1]):
        rule = rules[:, v].astype(int)
        at_rule = g[rows, rule]
        scores.append(2.0 / at_rule - (observed == rule) / at_rule**2)
    tests = [np.asarray(test) for _, test in nuisance.folds]
    return scores, tests


class TestTheFoldNormScale:
    """W7: the fold-norm scale lies between the point and the diagonal scales."""

    def test_the_scale_lies_between_nu_and_nu_diag(self) -> None:
        result = _fit("fold")
        elements = ov.sensitivity_elements(result, NAME)
        scores, tests = _fold_scores(result)
        weights = np.asarray(result.data.weights, dtype=float)
        nu2_v = np.array(
            [
                np.average(score[test], weights=weights[test])
                for score, test in zip(scores, tests, strict=True)
            ]
        )
        omega = np.asarray(fold_weights(result, 0))
        nu_bar = float(omega @ np.sqrt(nu2_v))
        nu_diag = float(np.sqrt(omega @ nu2_v))
        assert elements.nu_limit == pytest.approx(nu_bar, rel=1e-12)
        assert elements.limit_scale == "fold_norm_mean"
        nu = float(np.sqrt(elements.nu2))
        assert nu_bar - nu > 1e-3
        assert nu_diag - nu_bar > 1e-3

    def test_each_fold_norm_reads_its_own_rows(self) -> None:
        """The mutation that averages each fold's score over every row moves its norm."""
        result = _fit("fold")
        scores, tests = _fold_scores(result)
        weights = np.asarray(result.data.weights, dtype=float)
        _, _, nu2_v = fold_norm_scale(scores, tests, weights, fold_weights(result, 0), False)
        for score, test, value in zip(scores, tests, nu2_v, strict=True):
            assert value == pytest.approx(np.average(score[test], weights=weights[test]), rel=1e-12)
            assert abs(np.average(score, weights=weights) - value) > 1e-3


def _synthetic(n: int = 300, n_folds: int = 4, seed: int = 0) -> SimpleNamespace:
    """Positive fold scores, unequal folds, lognormal weights and three strata."""
    rng = np.random.default_rng(seed)
    fold = rng.permutation(np.arange(n) % n_folds)
    fold[: n // 5] = 0  # unequal fold sizes
    tests = [np.flatnonzero(fold == v) for v in range(n_folds)]
    raw = [rng.uniform(0.5, 3.0, n) + v * 0.4 for v in range(n_folds)]
    weights = rng.lognormal(0.0, 0.6, n)
    weights = weights / weights.mean()
    stratum = rng.choice(3, n, p=(0.25, 0.35, 0.40))
    return SimpleNamespace(n=n, tests=tests, raw=raw, weights=weights, stratum=stratum)


def _nu_bar(case: SimpleNamespace, weights: np.ndarray, stacked: bool, level: int | None) -> float:
    """The fold-norm scale as a function of the row weights, the scores' rules held."""
    rows = np.ones(case.n) if level is None else (case.stratum == level).astype(float)
    share = float(np.average(rows, weights=weights))
    scores = [rows * raw / share**2 for raw in case.raw]
    if stacked:
        masses = np.array([weights[test].sum() for test in case.tests])
        omega = masses / masses.sum()
    else:
        omega = np.full(len(case.tests), 1.0 / len(case.tests))
    nu2 = np.array(
        [
            np.dot(weights[t], s[t]) / weights[t].sum()
            for s, t in zip(scores, case.tests, strict=True)
        ]
    )
    return float(omega @ np.sqrt(nu2))


def _curve(
    case: SimpleNamespace, stacked: bool, level: int | None, mutation: str = ""
) -> np.ndarray:
    rows = np.ones(case.n) if level is None else (case.stratum == level).astype(float)
    share = float(np.average(rows, weights=case.weights))
    scores = [rows * raw / share**2 for raw in case.raw]
    if stacked:
        masses = np.array([case.weights[test].sum() for test in case.tests])
        omega = masses / masses.sum()
    else:
        omega = np.full(len(case.tests), 1.0 / len(case.tests))
    nu_bar, curve, _ = fold_norm_scale(
        scores, case.tests, case.weights, omega, stacked and mutation != "stacked"
    )
    if mutation == "factor":
        # Drop the omega_v n w_i / W_v factor of each fold.
        for v, test in enumerate(case.tests):
            factor = omega[v] * case.n * case.weights[test] / case.weights[test].sum()
            curve[test] = curve[test] / factor * case.weights[test]
    if level is not None and mutation != "share":
        curve = curve + ov._conditioning_share_influence(nu_bar / 2.0, rows, share, case.weights)
    return curve


def _gateaux(
    case: SimpleNamespace, stacked: bool, level: int | None, step: float = 1e-6
) -> np.ndarray:
    base = _nu_bar(case, case.weights, stacked, level)
    out = np.empty(case.n)
    for i in range(case.n):
        moved = case.weights.copy()
        moved[i] += step
        out[i] = case.n * case.weights[i] * (_nu_bar(case, moved, stacked, level) - base) / step
    return out


class TestTheCurveIsTheGateauxDerivative:
    """W8: the curve of the fold-norm scale, with a mutation control for each term."""

    @pytest.mark.parametrize(
        ("stacked", "level"),
        [(False, None), (True, None), (False, 0), (False, 1), (False, 2), (True, 2)],
    )
    def test_the_curve_matches_a_finite_difference(self, stacked: bool, level: int | None) -> None:
        case = _synthetic()
        assert np.max(np.abs(_curve(case, stacked, level) - _gateaux(case, stacked, level))) < 1e-6

    @pytest.mark.parametrize(
        ("mutation", "stacked", "level"),
        [("factor", False, None), ("stacked", True, None), ("share", False, 0)],
    )
    def test_each_mutation_misses_it(self, mutation: str, stacked: bool, level: int | None) -> None:
        case = _synthetic()
        error = np.max(
            np.abs(_curve(case, stacked, level, mutation) - _gateaux(case, stacked, level))
        )
        assert error > 1e-3


class TestTheLimitsAtZeroStrength:
    """W8: at zero strength the limits are the estimate's interval, under its own rule."""

    @pytest.mark.parametrize("kind", ["fold", "unequal_folds", "stacked", "repeats", "clustered"])
    def test_the_limits_are_the_interval(self, kind: str) -> None:
        result = _fit(kind)
        name = _name(result)
        bounds = ov.omitted_variable_bounds(result, name, cf_y=0.0, cf_d=0.0, level=0.975)
        low, high = result[name].ci
        assert bounds.ci_lower == pytest.approx(low, abs=1e-12)
        assert bounds.ci_upper == pytest.approx(high, abs=1e-12)

    def test_the_row_rule_misses_the_clustered_interval(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = _fit("clustered")
        name = _name(result)
        monkeypatch.setattr(
            ov,
            "_bound_std_error",
            lambda curve, bias, fit, learned, centring, added: float(
                np.sqrt(
                    influence_variance(np.asarray(curve) + np.asarray(bias), fit.data.cluster)
                    + added
                )
            ),
        )
        bounds = ov.omitted_variable_bounds(result, name, cf_y=0.0, cf_d=0.0, level=0.975)
        assert abs(bounds.ci_lower - result[name].ci[0]) > 1e-6

    def test_the_in_sample_limits_read_the_point_scale(self) -> None:
        result = _fit("in_sample")
        elements = ov.sensitivity_elements(result, _name(result))
        assert elements.nu_limit is None and elements.limit_scale is None
        assert elements.psi_max_bias is not None


class TestTheMajorant:
    """W10: :math:`M_K \\ge \\nu^2_{\\sup}`, and its score's mean."""

    GRID = (0.2, 1.0 / 3.0, 0.5, 0.8)

    @staticmethod
    def _moments(
        g: np.ndarray, comparator: np.ndarray | None, natural: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        c = 1.0 / g
        kappa, offset = majorant_weights(g.shape[0], g.shape[1], comparator, natural)
        moment, _ = vertex_moments(c, comparator, natural)
        return moment, np.sum(kappa * c, axis=1) - offset

    @staticmethod
    def _rows(arms: int) -> np.ndarray:
        rows = []
        for first in TestTheMajorant.GRID:
            rest = (1.0 - first) / (arms - 1)
            rows.append([first, *([rest] * (arms - 1))])
            rows.append([rest] * (arms - 1) + [first])
        rows.append([1.0 / arms] * arms)
        return np.array(rows)

    @pytest.mark.parametrize("arms", [2, 3])
    @pytest.mark.parametrize("comparator", ["value", "static", "stochastic", "natural"])
    def test_it_bounds_the_vertex_moment(self, arms: int, comparator: str) -> None:
        g = self._rows(arms)
        k = None
        if comparator == "static":
            k = np.zeros_like(g)
            k[:, 0] = 1.0
        elif comparator == "stochastic":
            k = np.tile(
                np.linspace(0.7, 0.3, arms) / np.linspace(0.7, 0.3, arms).sum(), (g.shape[0], 1)
            )
        moment, majorant = self._moments(g, k, comparator == "natural")
        assert np.all(majorant >= moment - 1e-12)

    def test_the_declared_values(self) -> None:
        moment, majorant = self._moments(np.array([[0.5, 0.5], [0.2, 0.8]]), None, False)
        assert majorant == pytest.approx([3.0, 5.25])
        assert moment == pytest.approx([2.0, 5.0])

    def test_the_positive_part_is_needed(self) -> None:
        """Without the positive part a comparator above 1/2 breaks the bound."""
        g = np.array([[0.5, 0.5]])
        k = np.array([[0.9, 0.1]])
        moment, _ = self._moments(g, k, False)
        x = 1.0 - 2.0 * k
        wrong = np.sum((k**2 + x) / g, axis=1) - (x.sum(axis=1) - x.max(axis=1))
        assert np.all(wrong < moment - 0.1)

    @pytest.mark.parametrize("fitted", [(0.5, 0.5), (0.35, 0.65)])
    def test_the_score_mean_and_its_remainder(self, fitted: tuple[float, float]) -> None:
        truth = np.array([0.4, 0.6])
        g_hat = np.array(fitted)
        kappa, offset = majorant_weights(1, 2, None, False)
        mean = sum(
            truth[a] * (np.sum(2.0 * kappa[0] / g_hat) - kappa[0, a] / g_hat[a] ** 2 - offset[0])
            for a in range(2)
        )
        target = float(np.sum(kappa[0] / truth) - offset[0])
        remainder = float(np.sum(kappa[0] * truth * (1.0 / g_hat - 1.0 / truth) ** 2))
        assert mean == pytest.approx(target - remainder, abs=1e-12)
        if fitted != (0.5, 0.5) or not np.allclose(truth, g_hat):
            assert remainder > 0.0

    def test_the_fit_reads_the_majorant_with_an_estimated_mechanism(self) -> None:
        result = _fit("optimal")
        elements = ov.sensitivity_elements(result, _name(result))
        assert elements.limit_scale == "fold_norm_mean+majorant"
        g = exact.bounded_mechanism(result)
        assert elements.nu2_upper is not None and elements.nu2_upper_limit is not None
        assert elements.nu2_upper_limit > elements.nu2_upper
        # Rebuild the doubly robust majorant score by hand.  With two arms and no comparator,
        # kappa_a = 1 and k_0 = 1, so the score is sum_a 2 / g_a - 1 / g_A^2 - 1.
        arms = list(result.repeats[0].nuisance.arms)
        index = np.array([arms.index(float(a)) for a in np.asarray(result.data.treatment)])
        observed = 1.0 / g[np.arange(len(g)), index]
        score = np.sum(2.0 / g, axis=1) - observed**2 - 1.0
        assert elements.nu2_upper_limit == pytest.approx(float(np.mean(score)), rel=1e-8)


class TestCoherence:
    """W16: each limit lies outside its point bound."""

    STRENGTHS = (0.0, 0.05, 0.1, 0.2, 0.3)

    @pytest.mark.parametrize("kind", ["fold", "stacked", "repeats", "optimal", "optimal_stacked"])
    def test_on_the_grid(self, kind: str) -> None:
        result = _fit(kind)
        name = _name(result)
        for cf_y, cf_d, rho in itertools.product(self.STRENGTHS, self.STRENGTHS, (-1.0, 1.0)):
            bounds = ov.omitted_variable_bounds(result, name, cf_y=cf_y, cf_d=cf_d, rho=rho)
            assert bounds.ci_lower is not None and bounds.ci_upper is not None
            assert bounds.ci_lower <= bounds.lower + 1e-12
            assert bounds.ci_upper >= bounds.upper - 1e-12


def _covering(rule: str) -> VerdictEvidence:
    """A registry row that licenses one rule on every fit."""
    return VerdictEvidence(
        instrument=ov.OVB_LIMIT_INSTRUMENT,
        rule=rule,
        rung="L2",
        theory="test row",
        scope=CalibrationScope.unrestricted(),
        sentence="covered",
        exact=True,
    )


#: What a limit capped by its estimate's label says.
CAPPED = "the study does not cover the estimate that these limits adjust"


class TestTheEstimateCap:
    """W17: a learned-rule limit never reads better than its estimate."""

    @staticmethod
    def _read(monkeypatch: pytest.MonkeyPatch, rule: str, *, supported: bool) -> Resolution:
        monkeypatch.setattr(interpretation, "VERDICT_EVIDENCE", (_covering(rule),))
        return interpretation.read_limits(
            ov.OVB_LIMIT_INSTRUMENT, rule, None, 0.95, supported=supported
        )

    @pytest.mark.parametrize(
        "rule", ["learned_rule", "learned_rule+optimal_rule", "learned_rule+stacked_report"]
    )
    def test_an_experimental_estimate_caps_the_limit(
        self, monkeypatch: pytest.MonkeyPatch, rule: str
    ) -> None:
        reading = self._read(monkeypatch, rule, supported=False)
        assert not reading.licensed and reading.rung == "L0"
        assert CAPPED in reading.sentence
        assert self._read(monkeypatch, rule, supported=True).licensed

    @pytest.mark.parametrize("rule", ["intermediate", "msm", "response+stratum"])
    def test_other_readings_are_unchanged(self, monkeypatch: pytest.MonkeyPatch, rule: str) -> None:
        assert self._read(monkeypatch, rule, supported=False).licensed

    def test_a_fit_no_row_covers_does_not_name_the_cap(self) -> None:
        reading = interpretation.read_limits(
            ov.OVB_LIMIT_INSTRUMENT, "learned_rule", None, 0.95, supported=False
        )
        assert not reading.licensed and CAPPED not in reading.sentence

    def test_a_patched_row_does_not_license_an_experimental_fit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """S9-like: an optimal value with an estimated g reads experimental, so a row that
        covers it still prints unlicensed."""
        result = _fit("optimal")
        name = _name(result)
        features = ov.omitted_variable_bounds(result, name).features
        monkeypatch.setattr(interpretation, "VERDICT_EVIDENCE", (_covering("+".join(features)),))
        bounds = ov.omitted_variable_bounds(result, name, cf_y=0.1, cf_d=0.1)
        if result[name].support.label != "supported":
            assert bounds.limit_descriptive
            assert bounds.limit_reading is not None
            assert CAPPED in bounds.limit_reading.sentence
        else:
            assert not bounds.limit_descriptive


def test_the_combined_rule_regime_of_one_fold_is_its_rule() -> None:
    """The fold scale reads each fold's rule alone through the combined construction."""
    result = _fit("fold")
    nuisance = result.repeats[0].nuisance
    rules = np.asarray(ov.fold_rules(nuisance))
    unit = combined_rule_regimes(nuisance, (0.0, 1.0, 0.0, 0.0, 0.0))
    density = np.asarray(unit.values)[:, :, 0]
    assert np.array_equal(
        density[np.arange(rules.shape[0]), rules[:, 1].astype(int)], np.ones(rules.shape[0])
    )


def _true_g_fold(seed: int, rows: int, informative: int) -> tuple[np.ndarray, np.ndarray]:
    """One fold's Lemma 3 scores of a contrast under the true mechanism, g_1 ~ U(0.05, 0.95).

    The rule treats everyone and the comparator no one on the first ``informative`` rows, so
    the score there is ``2(1/g_1 + 1/g_0) - 1/g_A^2`` and 0 elsewhere.  No remainder enters.
    """
    rng = np.random.default_rng(seed)
    g1 = rng.uniform(0.05, 0.95, rows)
    treated = rng.uniform(size=rows) < g1
    g_received = np.where(treated, g1, 1.0 - g1)
    score = 2.0 * (1.0 / g1 + 1.0 / (1.0 - g1)) - 1.0 / g_received**2
    mask = np.arange(rows) < informative
    return np.where(mask, score, 0.0), mask


def _c6nu_spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[np.ndarray, ...]]:
    """Record the counts, fold means and standard errors each C6nu check reads."""
    seen: list[tuple[np.ndarray, ...]] = []
    original = ov.c6nu_failure

    def spy(counts: np.ndarray, means: np.ndarray, errors: np.ndarray) -> str | None:
        seen.append((counts, means, errors))
        return original(counts, means, errors)

    monkeypatch.setattr(ov, "c6nu_failure", spy)
    return seen


class TestTheFoldDisagreementCount:
    """M1 of the PR 2 re-reviews: C6nu reads each fold's count of informative held-out units,
    then each fold's t-ratio."""

    def test_the_count_is_the_kish_count_of_each_fold(self) -> None:
        tests = [np.arange(0, 50), np.arange(50, 100)]
        weights = np.ones(100)
        weights[:5] = 3.0
        informative = np.zeros(100, dtype=bool)
        informative[:20] = True
        informative[60:64] = True
        counts = disagreement_counts([informative, informative], tests, weights)
        # Fold 0: five rows of weight 3 and fifteen of weight 1, so (30)^2 / 60.
        assert counts == pytest.approx([30.0**2 / 60.0, 4.0])
        assert disagreement_counts([np.zeros(100, bool)] * 2, tests, weights).tolist() == [0, 0]

    def test_a_clustered_count_reads_cluster_totals(self) -> None:
        """m1 of re-review 3: twenty informative rows in two clusters count as two units."""
        tests = [np.arange(0, 50)]
        informative = np.zeros(50, dtype=bool)
        informative[:20] = True
        clusters = np.repeat(np.arange(25), 2)
        clusters[:20] = np.repeat([100, 101], 10)
        weights = np.ones(50)
        assert disagreement_counts([informative], tests, weights)[0] == pytest.approx(20.0)
        assert disagreement_counts([informative], tests, weights, clusters)[0] == pytest.approx(2.0)
        weights[:10] = 3.0
        # Cluster totals 30 and 10: (40)^2 / (900 + 100).
        counts = disagreement_counts([informative], tests, weights, clusters)
        assert counts[0] == pytest.approx(1.6)

    def test_the_fold_standard_error_reads_cluster_sums(self) -> None:
        tests = [np.arange(0, 4)]
        scores = [np.array([1.0, 3.0, 1.0, 3.0])]
        means, errors = fold_norm_precision(scores, tests, np.ones(4))
        assert means[0] == pytest.approx(2.0)
        # m3 of re-review 4: the G / (G - 1) factor of influence_variance, G = 4 rows.
        assert errors[0] == pytest.approx(np.sqrt(4.0 / 3.0 * 4.0) / 4.0)
        assert errors[0] ** 2 == pytest.approx(influence_variance(scores[0]))
        # One unit has no standard error, so it can never pass the t-ratio.
        _, single = fold_norm_precision(scores, tests, np.ones(4), np.zeros(4))
        assert single[0] == np.inf
        # Each cluster's deviations cancel, so the cluster-robust error is 0.
        _, clustered = fold_norm_precision(scores, tests, np.ones(4), np.array([0, 0, 1, 1]))
        assert clustered[0] == pytest.approx(0.0)

    @pytest.mark.parametrize(
        ("counts", "means", "errors", "key"),
        [
            ([9.99, 40.0], [1.0, 1.0], [0.1, 0.1], "fold_norm"),
            ([10.0, 40.0], [1.0, -0.21], [0.1, 0.1], "fold_norm_mechanism"),
            ([10.0, 40.0], [1.0, -0.19], [0.1, 0.1], "fold_norm_precision"),
            ([10.0, 40.0], [1.0, 0.2], [0.1, 0.1], "fold_norm_precision"),
            ([10.0, 40.0], [1.0, 0.21], [0.1, 0.1], None),
        ],
    )
    def test_each_branch_of_the_check(
        self, counts: list[float], means: list[float], errors: list[float], key: str | None
    ) -> None:
        """The count floor is inclusive at 10, and the t-ratio of 2 splits the other three."""
        assert c6nu_failure(np.array(counts), np.array(means), np.array(errors)) == key

    def test_noise_under_the_true_mechanism_reads_as_precision(self) -> None:
        """M1 of re-review 3: a fold with fifteen informative rows and the true g can sum below
        0 by noise alone, and the check then names precision, not the mechanism."""
        seed = next(seed for seed in range(10_000) if _true_g_fold(seed, 80, 15)[0].sum() < 0.0)
        score, mask = _true_g_fold(seed, 80, 15)
        tests = [np.arange(80)]
        counts = disagreement_counts([mask], tests, np.ones(80))
        means, errors = fold_norm_precision([score], tests, np.ones(80))
        assert counts[0] == pytest.approx(15.0) and means[0] < 0.0
        assert means[0] >= -FOLD_T_MIN * errors[0]
        assert c6nu_failure(counts, means, errors) == "fold_norm_precision"

    @pytest.mark.parametrize(
        ("fixture", "name"),
        [
            ("reference", "ate_optimal_rule[always 1 vs learned rule]"),
            ("known_regimes", "ate_optimal_rule[learned rule vs always 1]"),
        ],
    )
    def test_a_rule_equal_to_the_comparator_in_a_fold_refuses(
        self, fixture: str, name: str
    ) -> None:
        _, optimal = _composition_pairs(fixture)
        assert name in optimal.estimates
        rules = np.asarray(ov.fold_rules(optimal.repeats[0].nuisance))
        # The witness: some fold rule treats every row, as the comparator always 1 does.
        assert np.any(rules.all(axis=0))
        elements = ov.sensitivity_elements(optimal, name)
        assert elements.max_bias > 0.0
        assert elements.limit_refusal is not None
        assert elements.limit_refusal.key == "fold_norm"
        assert elements.limit_scale is None
        bounds = ov.omitted_variable_bounds(optimal, name)
        for accessor in ("ci_lower", "ci_upper", "robustness_value_ci"):
            with pytest.raises(CapabilityError) as caught:
                getattr(bounds, accessor)
            assert "a fold norm rests on too few held-out rows" in str(caught.value)
        text = " ".join(str(bounds.summary()).split())
        assert "none below 1" not in text
        assert "too few held-out rows carry the bias scale" in text
        assert "withheld as a pair" in text
        value = ov.robustness_value(optimal, name)
        assert "a fold norm rests on too few held-out rows" in value["limit_refusal"]
        assert "rule_limits" not in value

    def test_the_minimum_reads_the_count(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Control: the minimum at a passing fit's smallest count passes, one above refuses."""
        result = _fit("fold")
        name = _name(result)
        seen = _c6nu_spy(monkeypatch)
        assert ov.sensitivity_elements(result, name).limit_scale == "fold_norm_mean"
        smallest = float(np.min(seen[-1][0]))
        assert smallest >= FOLD_DISAGREEMENT_MIN
        monkeypatch.setattr(rule_bound, "FOLD_DISAGREEMENT_MIN", smallest)
        assert ov.sensitivity_elements(result, name).limit_refusal is None
        monkeypatch.setattr(rule_bound, "FOLD_DISAGREEMENT_MIN", smallest + 1.0)
        elements = ov.sensitivity_elements(result, name)
        assert elements.limit_refusal is not None and elements.limit_refusal.key == "fold_norm"

    def test_the_minimum_t_ratio_reads_each_fold(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Control: the t-ratio at a passing fit's smallest fold t-ratio refuses (the check is
        inclusive), and just below it passes."""
        result = _fit("fold")
        name = _name(result)
        seen = _c6nu_spy(monkeypatch)
        ov.sensitivity_elements(result, name)
        _, means, errors = seen[-1]
        smallest = float(np.min(means / errors))
        assert smallest > FOLD_T_MIN
        monkeypatch.setattr(rule_bound, "FOLD_T_MIN", smallest * (1.0 - 1e-9))
        assert ov.sensitivity_elements(result, name).limit_refusal is None
        monkeypatch.setattr(rule_bound, "FOLD_T_MIN", smallest)
        elements = ov.sensitivity_elements(result, name)
        assert elements.limit_refusal is ov._FOLD_NORM_PRECISION_REFUSAL

    def test_a_clustered_fit_counts_clusters(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """m1 of re-review 3, n6 of re-review 4: on a fit with ``id=`` the count is Kish over
        each fold's cluster totals; for a value at equal weights, over its cluster sizes."""
        result = _fit("clustered")
        name = _name(result)
        seen = _c6nu_spy(monkeypatch)
        ov.sensitivity_elements(result, name)
        counts = seen[-1][0]
        clusters = np.asarray(result.data.cluster)
        expected = []
        for _, test in result.repeats[0].nuisance.folds:
            sizes = np.unique(clusters[np.asarray(test)], return_counts=True)[1]
            expected.append(float(sizes.sum() ** 2 / np.sum(sizes**2)))
            assert expected[-1] < np.asarray(test).size
        assert counts == pytest.approx(expected, rel=1e-9)

    def test_a_clustered_fit_reads_the_cluster_standard_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """m2 of re-review 4: at a cutoff midway between the smallest fold t-ratio with cluster
        sums and with rows, the fit passes on its cluster error and refuses on row errors."""
        result = _fit("clustered")
        name = _name(result)
        calls: list[tuple[Any, ...]] = []
        original = ov.fold_norm_precision

        def spy(scores: Any, tests: Any, weights: Any, clusters: Any = None) -> Any:
            calls.append((scores, tests, weights, clusters))
            return original(scores, tests, weights, clusters)

        monkeypatch.setattr(ov, "fold_norm_precision", spy)
        ov.sensitivity_elements(result, name)
        scores, tests, weights, clusters = calls[-1]
        assert clusters is not None
        by_cluster = np.min(np.divide(*original(scores, tests, weights, clusters)))
        by_row = np.min(np.divide(*original(scores, tests, weights, None)))
        # The witness: the two errors give clearly different smallest t-ratios.
        assert by_cluster - by_row > 0.1
        monkeypatch.setattr(rule_bound, "FOLD_T_MIN", (by_cluster + by_row) / 2.0)
        assert ov.sensitivity_elements(result, name).limit_refusal is None

        def rows_only(scores: Any, tests: Any, weights: Any, clusters: Any = None) -> Any:
            return original(scores, tests, weights, None)

        monkeypatch.setattr(ov, "fold_norm_precision", rows_only)
        elements = ov.sensitivity_elements(result, name)
        assert elements.limit_refusal is ov._FOLD_NORM_PRECISION_REFUSAL

    @pytest.mark.parametrize(
        ("factor", "refusal", "phrase"),
        [
            (np.sqrt(2.0), "_FOLD_NORM_PRECISION_REFUSAL", "not distinguishable from 0"),
            (3.0, "_FOLD_NORM_MECHANISM_REFUSAL", "well below 0"),
        ],
    )
    def test_a_rescaled_representer_reads_its_branch(
        self, factor: float, refusal: str, phrase: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A fold representer scaled by ``c`` with ``m(O, alpha_v)`` kept moves the fold mean
        of ``2 m - alpha^2`` to about ``(2 - c^2) nu_v^2`` at unchanged counts: near 0 at
        ``sqrt(2)``, which reads as precision, and about ``-7 nu_v^2`` at 3, which reads as a
        mechanism fit."""
        _, optimal = _composition_pairs("known_regimes")
        name = "ate_optimal_rule[learned rule vs always 0]"
        repeat = optimal.repeats[0]
        parameter = ov.resolve_parameter(optimal, name)
        nu_bar, curve, found = ov._fold_norm_limit(optimal, repeat, parameter)
        assert found is None and nu_bar is not None and curve is not None
        original = ov._bound_rows

        def rescaled(*args: Any, **kwargs: Any) -> Any:
            rows = original(*args, **kwargs)
            return dataclasses.replace(rows, representer=factor * rows.representer)

        monkeypatch.setattr(ov, "_bound_rows", rescaled)
        nu_bar, curve, found = ov._fold_norm_limit(optimal, repeat, parameter)
        assert nu_bar is None and curve is None
        assert found is getattr(ov, refusal)
        assert phrase in found.text
        assert "comparator" not in found.text
        note = ov_summaries._limits_withheld(found)
        assert "withheld as a pair" in note.text

    def test_a_small_stratum_value_reads_no_comparator(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """m2 of re-review 3: a value refused by the count is told about its population's
        rows, and the note does not claim a comparator."""
        from tests.unit.test_optimal_rule_sensitivity import SETTING_PAIRS

        learned, _ = SETTING_PAIRS["strata"]()
        name = "ey_learned_rule[learned rule][W2=1.0]"
        monkeypatch.setattr(rule_bound, "FOLD_DISAGREEMENT_MIN", 1e6)
        elements = ov.sensitivity_elements(learned, name)
        assert elements.limit_refusal is ov._FOLD_NORM_LIMIT_REFUSAL
        assert "for a value, the fold's rows in the parameter's population" in (
            elements.limit_refusal.text
        )
        assert "agrees" not in elements.limit_refusal.text
        note = ov_summaries._limits_withheld(elements.limit_refusal)
        assert "or for a value the fold's rows in its population" in note.text


class TestTheSplitMeanLimitScale:
    """n1 of the PR 2 re-review: the mean over splits drops ``limit_scale`` under a refusal."""

    def test_a_refused_split_mean_has_no_limit_scale(self) -> None:
        _, optimal = _engine_pair(interventions=[Static(1)], reference="learned rule", repeats=2)
        name = "ate_optimal_rule[always 1 vs learned rule]"
        rules = [np.asarray(ov.fold_rules(item.nuisance)) for item in optimal.repeats]
        assert any(np.any(item.all(axis=0)) for item in rules)
        elements = ov.sensitivity_elements(optimal, name)
        assert elements.limit_refusal is not None
        assert elements.limit_refusal.key == "fold_norm"
        assert elements.limit_scale is None
        assert "rule_limits" not in ov.robustness_value(optimal, name)

    def test_a_later_refused_split_drops_the_first_splits_scale(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The first split passes C6nu and a later one fails it, so ``first.limit_scale`` is
        set and only the refusal can clear it."""
        result = _fit("repeats")
        name = _name(result)
        assert ov.sensitivity_elements(result, name).limit_scale == "fold_norm_mean"
        original = ov._fold_norm_limit

        def refuse_later(result: Any, repeat: Any, parameter: Any) -> Any:
            if repeat is not result._repeats[0]:
                return None, None, ov._FOLD_NORM_LIMIT_REFUSAL
            return original(result, repeat, parameter)

        monkeypatch.setattr(ov, "_fold_norm_limit", refuse_later)
        elements = ov.sensitivity_elements(result, name)
        assert elements.limit_refusal is ov._FOLD_NORM_LIMIT_REFUSAL
        assert elements.limit_scale is None


class TestTheClampAtThePointEnd:
    """m1 and m2 of the PR 2 re-review: a limit that would lie inside its point bound is
    clamped at the point end, and the scale it reads stays paired with its curve."""

    @staticmethod
    def _unclamped(monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(ov, "_reads_limit_scale", lambda elements, side: False)

    def _ends(self, result: Any, name: str, cf: float) -> tuple[float, float, float, float]:
        bounds = ov.omitted_variable_bounds(result, name, cf_y=cf, cf_d=cf)
        assert bounds.ci_lower is not None and bounds.ci_upper is not None
        return bounds.lower, bounds.upper, bounds.ci_lower, bounds.ci_upper

    def test_the_scale_is_the_stored_estimate(self) -> None:
        from tests.unit.test_optimal_rule_sensitivity import SETTING_PAIRS, _optimal_names

        _, optimal = SETTING_PAIRS["strata"]()
        below = 0
        for name in _optimal_names(optimal):
            elements = ov.sensitivity_elements(optimal, name)
            if elements.max_bias_limit is None:
                continue
            lower_side = -elements.sup_side
            scale, curve = ov._limit_scale(elements, lower_side)
            assert curve is elements.psi_max_bias_limit
            assert scale == elements.max_bias_limit
            below += elements.max_bias_limit < elements.max_bias
            if elements.max_bias_upper_limit is not None:
                upper, upper_curve = ov._limit_scale(elements, elements.sup_side)
                assert upper == elements.max_bias_upper_limit
                assert upper_curve is elements.psi_max_bias_upper_limit
        # The witness: the estimated fold-norm scale falls below the point scale somewhere.
        assert below > 0

    @pytest.mark.parametrize("side", [-1.0, 1.0])
    def test_the_clamp_holds_a_limit_at_its_point_end(
        self, side: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """On ``known_regimes`` the majorant estimate lies below the plug-in on the upper side
        (m2), but by less than the limit's z se, so no shipped fixture binds the clamp.  A
        limit scale shrunk tenfold, its curve kept, binds it on either side, and the limit
        unclamped then lies inside the point bound."""
        from tests.unit.test_optimal_rule_sensitivity import SETTING_PAIRS

        _, optimal = SETTING_PAIRS["known_regimes"]()
        name = "ate_optimal_rule[learned rule vs always 0]"
        elements = ov.sensitivity_elements(optimal, name)
        assert elements.sup_side > 0.0
        assert elements.max_bias_upper is not None and elements.max_bias_upper_limit is not None
        # The witness: the upper limit reads an estimate below the upper point scale.
        assert elements.max_bias_upper_limit < elements.max_bias_upper
        assert ov._limit_scale(elements, 1.0)[0] == elements.max_bias_upper_limit
        lower, upper, ci_lower, ci_upper = self._ends(optimal, name, 0.3)
        assert ci_lower < lower and ci_upper > upper
        original = ov._limit_scale

        def shrunk(elements: Any, at: float) -> Any:
            scale, curve = original(elements, at)
            return (0.1 * scale, curve) if at == side else (scale, curve)

        # n2 of re-review 3: the limit robustness value solves through the clamp, so on the
        # side facing a null 0.3 away it equals the point robustness value.
        null = float(optimal[name].psi) + 0.3 * side
        before = ov.omitted_variable_bounds(optimal, name, cf_y=0.3, cf_d=0.3, null_hypothesis=null)
        assert before.limit_clamped == (False, False)
        assert before.robustness_value_ci < before.robustness_value
        monkeypatch.setattr(ov, "_limit_scale", shrunk)
        lower, upper, ci_lower, ci_upper = self._ends(optimal, name, 0.3)
        # The allowance for regret (X331) goes on after the clamp, on the upper side here.
        regret = optimal[name].regret
        assert regret is not None and regret.below == 0.0 and regret.above > 0.0
        allowance = 0.0 if side < 0 else regret.above
        assert (ci_lower if side < 0 else ci_upper) == (lower if side < 0 else upper + allowance)
        clamped = ov.omitted_variable_bounds(
            optimal, name, cf_y=0.3, cf_d=0.3, null_hypothesis=null
        )
        assert clamped.limit_clamped == ((True, False) if side < 0 else (False, True))
        # n4 of re-review 4: the export says which limit is the point end, and what it reads.
        row = clamped.to_dict()
        assert row["limit_clamped"] == list(clamped.limit_clamped)
        assert clamped.limit_scale is not None
        assert row["limit_scale"] == clamped.limit_scale
        assert "limit_clamped" not in before.to_dict()
        nearer = ov.omitted_variable_bounds(
            optimal, name, cf_y=0.3, cf_d=0.3, null_hypothesis=null - allowance
        )
        assert clamped.robustness_value_ci == pytest.approx(nearer.robustness_value, abs=1e-9)
        self._unclamped(monkeypatch)
        _, _, raw_lower, raw_upper = self._ends(optimal, name, 0.3)
        assert (raw_lower > lower) if side < 0 else (raw_upper < upper)
        raw = ov.omitted_variable_bounds(optimal, name, cf_y=0.3, cf_d=0.3, null_hypothesis=null)
        assert raw.limit_clamped == (False, False)
        assert raw.robustness_value_ci > raw.robustness_value


def _reweighted(result: Any, row: int, eps: float) -> Any:
    """``result`` with row ``row``'s observation weight scaled by ``1 + eps``, nothing refitted.

    The stored rules, mechanisms and targeted regressions stay fixed, so the elements
    recomputed from it move only through the weighted means the bound takes.
    """
    weights = np.asarray(result.data.weights, dtype=float).copy()
    weights[row] *= 1.0 + eps
    out = copy.copy(result)
    # The result is a frozen dataclass; the copy alone takes the reweighted data.
    object.__setattr__(out, "data", dataclasses.replace(result.data, weights=weights))
    return out


def _fitted_gateaux_cases() -> list[tuple[str, Any]]:
    from tests.unit.test_optimal_rule_sensitivity import SETTING_PAIRS, _pair

    return [
        ("stacked_weighted", lambda: _fit("stacked")),
        ("repeats", lambda: _fit("repeats")),
        ("majorant", lambda: _fit("optimal")),
        ("known_g", lambda: _pair("known_g")[1]),
        ("strata", lambda: SETTING_PAIRS["strata"]()[1]),
        ("three_arms", lambda: SETTING_PAIRS["three_arms"]()[1]),
        ("intermediate", lambda: SETTING_PAIRS["intermediate_0"]()[1]),
    ]


class TestTheFittedCurves:
    """M1 of the PR 2 review (plan 4.2 W8 on fits): each limit scale's curve is its Gateaux
    derivative in the row weights, on the fitted path.

    The stored nuisances are held fixed and one row's weight moves by a factor ``1 + eps``,
    so the derivative of a weighted mean is ``curve[i] / n``.  This sees the sigma^2 term of
    the delta method, the fold-norm and upper-scale curves, the stacked fold weights, and the
    stratum share terms, none of which the zero-strength checks read.
    """

    ROWS = (3, 41, 177)
    FIELDS = (
        ("max_bias_limit", "psi_max_bias_limit"),
        ("max_bias_upper_limit", "psi_max_bias_upper_limit"),
    )

    @pytest.mark.parametrize("case", [name for name, _ in _fitted_gateaux_cases()])
    def test_each_curve_is_the_derivative(self, case: str, monkeypatch: pytest.MonkeyPatch) -> None:
        build = dict(_fitted_gateaux_cases())[case]
        result = build()
        stored = ov.fold_weights

        def masses(fit: Any, split: int) -> tuple[float, ...]:
            # The stacked report's fold weights W_v / W are means of the row weights, which
            # the fit stores; read them from the reweighted data, as the curve's term does.
            record = fit.extra.get("learned_rule")
            if getattr(record, "scheme", None) != "stacked":
                return stored(fit, split)
            w = np.asarray(fit.data.weights, dtype=float)
            folds = fit.repeats[split].nuisance.folds
            return tuple(float(w[np.asarray(test)].sum() / w.sum()) for _, test in folds)

        monkeypatch.setattr(ov, "fold_weights", masses)
        names = [
            name
            for name in result.estimates
            if name.startswith(("ey_learned", "ey_optimal", "ate_learned", "ate_optimal"))
        ]
        checked = 0
        eps = 1e-5
        for name in names:
            elements = ov.sensitivity_elements(result, name)
            if elements.limit_refusal is not None:
                continue
            n = elements.psi_sigma2.size
            up = [ov.sensitivity_elements(_reweighted(result, i, eps), name) for i in self.ROWS]
            down = [ov.sensitivity_elements(_reweighted(result, i, -eps), name) for i in self.ROWS]
            for field, curve_field in self.FIELDS:
                curve = getattr(elements, curve_field)
                if curve is None:
                    continue
                for k, row in enumerate(self.ROWS):
                    derivative = (getattr(up[k], field) - getattr(down[k], field)) / (2.0 * eps)
                    assert derivative * n == pytest.approx(curve[row], rel=1e-5, abs=1e-7), (
                        name,
                        field,
                        row,
                    )
                checked += 1
        assert checked > 0

    @pytest.mark.parametrize("mutation", ["drop_sigma2", "drop_upper_share"])
    def test_control_a_dropped_term_misses_the_derivative(
        self, mutation: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Plan W8's controls: without the sigma^2 term of the delta method, or without the
        stratum share term of the upper curve, the curve misses its derivative."""
        from tests.unit.test_optimal_rule_sensitivity import SETTING_PAIRS

        result = SETTING_PAIRS["strata"]()[1]
        names = [item for item in result.estimates if item.startswith("ey_optimal")]
        if mutation == "drop_sigma2":
            stored = ov._limit_scales
            monkeypatch.setattr(
                ov,
                "_limit_scales",
                lambda sigma2, psi_sigma2, *rest: stored(sigma2, np.zeros_like(psi_sigma2), *rest),
            )
            field, curve_field = "max_bias_limit", "psi_max_bias_limit"
        else:
            monkeypatch.setattr(
                ov, "_share_term", lambda value, rows, share, weights: np.zeros(rows.shape[0])
            )
            field, curve_field = "max_bias_upper_limit", "psi_max_bias_upper_limit"
        eps, worst = 1e-5, 0.0
        for name in names:
            elements = ov.sensitivity_elements(result, name)
            curve = getattr(elements, curve_field)
            if curve is None:
                continue
            n = curve.size
            for row in self.ROWS:
                up = ov.sensitivity_elements(_reweighted(result, row, eps), name)
                down = ov.sensitivity_elements(_reweighted(result, row, -eps), name)
                derivative = (getattr(up, field) - getattr(down, field)) / (2.0 * eps)
                worst = max(worst, abs(derivative * n - curve[row]))
        assert worst > 1e-3
