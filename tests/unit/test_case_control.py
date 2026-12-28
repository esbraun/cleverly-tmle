"""The case-control designs I and II of the point TMLE (X7 part B).

Design I reads a known prevalence ``q0`` and centres each curve within its outcome stratum;
design II reads ``P(Y = 1 | M = m)`` and takes the matched set as the independent unit.  The
point estimate is the weighted TMLE at the design weights, so every test compares the design
fit with the same fit at fixed weights and checks the curve map that separates them.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from cleverly import CaseControl
from cleverly._summary import vocabulary
from cleverly.estimators import DRTMLE, TMLE, two_phase
from cleverly.exceptions import CapabilityError, DataError, RefusalReason
from cleverly.interventions import Static
from tests.unit import _two_phase_support as law

pytestmark = pytest.mark.filterwarnings("ignore")

Q0 = law.prevalence()
ROLES = {"outcome": "Y", "treatment": "A", "covariates": ["W1", "W2"]}
ROLES_PREVIEW = {"outcome": "Y", "treatment": "A", "adjustment": ("W1", "W2")}


def _estimator(**overrides: Any) -> TMLE:
    options: dict[str, Any] = {
        "outcome_learner": LogisticRegression(max_iter=1000),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "cross_fit": False,
        "random_state": 0,
    }
    options.update(overrides)
    return TMLE(**options)


@functools.cache
def _sample() -> pd.DataFrame:
    return law.case_control_sample(400, 600, 2)


@functools.cache
def _fit(se: float = 0.0) -> Any:
    design = CaseControl(prevalence=Q0, prevalence_se=se)
    return _estimator().fit(_sample(), **ROLES, case_control=design).single()


@functools.cache
def _fixed() -> Any:
    """The same fit at the design weights held as fixed probability weights."""
    frame = _sample().assign(w=np.asarray(_fit().data.weights, dtype=float))
    return _estimator().fit(frame, **ROLES, weights="w").single()


def _uncorrected(estimate: Any) -> float:
    """The variance before the arm leverage correction (X151-F5), which the curve gives."""
    return float(estimate.variance / estimate.leverage.multiplier)


def _stratified_variance(curve: np.ndarray, case: np.ndarray) -> float:
    """``V-hat`` of the plan's Section 2.2, from the stratum sums."""
    n = curve.size
    total = 0.0
    for stratum in (case, ~case):
        values = curve[stratum]
        count = values.size
        total += count / (count - 1) * float(np.sum((values - values.mean()) ** 2))
    return total / n**2


class TestWeights:
    """T-B1 and T-B4: the design weights reproduce a population mean."""

    def test_design_one(self) -> None:
        sample = law.case_control_sample(20_000, 30_000, 5)
        record = two_phase.CaseControlRecord(CaseControl(prevalence=Q0))
        weights = record.weights(sample["Y"].to_numpy(), None)
        f = (sample["W2"] + sample["A"] * sample["W1"]).to_numpy()
        truth = sum(p * (w2 + a * w1) for (w1, w2, a, _), p in law.full_law().items())
        se = float(np.std(weights * f) / math.sqrt(f.size))
        assert np.average(f, weights=weights) == pytest.approx(truth, abs=5 * se)
        # The unweighted sample reads the case-control mixture, not the population.
        assert abs(float(np.mean(f)) - truth) > 10 * se

    def test_design_two(self) -> None:
        sample = law.matched_sample(6000, 2, 3)
        given = law.prevalence_given_w1()
        declaration = CaseControl(matched_set="set", matched_on="W1", prevalence_given_match=given)
        sets = sample["set"].to_numpy().astype(int)
        level = sample["W1"].to_numpy()
        record = two_phase.CaseControlRecord(
            declaration, matched_on=level, match_prevalence=np.vectorize(given.get)(level)
        )
        y = sample["Y"].to_numpy()
        weights = record.weights(y, sets)
        f = sample["W1"].to_numpy() + sample["W2"].to_numpy()
        truth = sum(p * (w1 + w2) for (w1, w2, _, _), p in law.full_law().items())
        se = float(np.std(weights * f) / math.sqrt(np.unique(sets).size))
        assert np.average(f, weights=weights) == pytest.approx(truth, abs=5 * se)
        # Mutation: a control weight of 1 - q0 in place of q0(0 | m) / q0(1 | m).
        wrong = np.where(y == 1.0, Q0, (1.0 - Q0) / 2.0)
        assert abs(float(np.average(f, weights=wrong)) - truth) > 5 * se


class TestStratifiedVariance:
    """T-B2: the reported variance is the within-stratum variance, the score is kept."""

    @pytest.mark.parametrize("name", ["ate", "ey1", "ey0", "att"])
    def test_in_sample(self, name: str) -> None:
        result, fixed = _fit(), _fixed()
        case = _sample()["Y"].to_numpy() == 1.0
        curve = np.asarray(fixed[name].influence_curve, dtype=float)
        assert result[name].psi == pytest.approx(fixed[name].psi, abs=1e-12)
        assert _uncorrected(result[name]) == pytest.approx(
            _stratified_variance(curve, case), rel=1e-12
        )
        assert result[name].score == pytest.approx(float(curve.mean()), abs=1e-12)
        # The decomposition with matching denominators: total = within + between.
        n = curve.size
        within = sum(float(np.sum((curve[s] - curve[s].mean()) ** 2)) for s in (case, ~case))
        between = sum(s.sum() * (curve[s].mean() - curve.mean()) ** 2 for s in (case, ~case))
        assert float(np.sum((curve - curve.mean()) ** 2)) == pytest.approx(
            within + between, rel=1e-12
        )
        # Mutations: the i.i.d.-row variance, and the map without sqrt((n - 1) / n).
        assert abs(fixed[name].variance - result[name].variance) > 1e-6 * result[name].variance
        dropped = sum(
            s.sum() / (s.sum() - 1) * float(np.sum((curve[s] - curve[s].mean()) ** 2))
            for s in (case, ~case)
        ) / (n * (n - 1))
        assert abs(dropped - _uncorrected(result[name])) > 1e-6 * result[name].variance

    @pytest.mark.parametrize("shift", [0.3, -0.2])
    def test_a_nonzero_score_is_kept(self, shift: float) -> None:
        """Review 1, minor 1: a targeted curve's mean is about 1e-15, so the score check above
        cannot see the restored mean.  A curve shifted off zero mean keeps its score, and its
        variance does not move.
        """
        result, fixed = _fit(), _fixed()
        moved = dataclasses.replace(
            fixed["ey1"], influence_curve=np.asarray(fixed["ey1"].influence_curve) + shift
        )
        mapped = two_phase.case_control_estimates({"ey1": moved}, result.data)["ey1"]
        assert mapped.score == pytest.approx(shift, abs=1e-12)
        assert float(np.mean(mapped.influence_curve)) == pytest.approx(shift, abs=1e-12)
        assert mapped.variance == pytest.approx(result["ey1"].variance, rel=1e-10)

    @pytest.mark.parametrize("name", ["ey1", "ey0"])
    def test_the_expectation_of_the_stratified_variance(self, name: str) -> None:
        """Review 1, minor 4: ``E[V-hat]`` is the variance of the mean under design I.

        For the design-weighted population curve ``D`` of an arm mean on the enumerable law,
        the mean of ``n1`` cases and ``n0`` controls drawn within strata has variance
        ``sum_y n_y Var(D | Y = y) / n^2``, enumerated.  ``V-hat``, which the fit reports
        (``test_in_sample``), averages to it over 4000 stratified draws; the i.i.d.-row
        variance adds the between-stratum term, which is as large as the within one for an
        arm mean (the ATE's is 1e-3 of it), and misses.
        """
        n1, n0 = 400, 600
        n = n1 + n0
        weight = {1: n * Q0 / n1, 0: n * (1.0 - Q0) / n0}
        cells = law.full_law()
        arm = 1 if name == "ey1" else 0
        psi = sum(p * float(law.outcome_mean(arm, w1, w2)) for (w1, w2, _, _), p in cells.items())

        def eif(w1: int, w2: int, a: int, y: int) -> float:
            g = float(law.propensity(w1, w2))
            share = g if arm else 1.0 - g
            q = float(law.outcome_mean(arm, w1, w2))
            return (a == arm) / share * (y - q) + q - psi

        strata = {}
        for y, count in ((1, n1), (0, n0)):
            keys = [cell for cell in cells if cell[3] == y]
            mass = np.array([cells[cell] for cell in keys])
            values = np.array([weight[y] * eif(*cell) for cell in keys])
            strata[y] = (values, mass / mass.sum(), count)
        truth = (
            sum(
                count * float(np.sum(p * (v - np.sum(p * v)) ** 2))
                for v, p, count in strata.values()
            )
            / n**2
        )
        rng = np.random.default_rng(3)
        replicates = 4000
        drawn = {
            y: v[rng.choice(v.size, size=(replicates, count), p=p)]
            for y, (v, p, count) in strata.items()
        }
        rows = np.concatenate([drawn[1], drawn[0]], axis=1)
        case = np.r_[np.ones(n1, dtype=bool), np.zeros(n0, dtype=bool)]
        stratified = np.array([_stratified_variance(row, case) for row in rows])
        iid = rows.var(axis=1, ddof=1) / n
        error = float(stratified.std(ddof=1)) / np.sqrt(replicates)
        assert abs(float(stratified.mean()) - truth) < 4.0 * error
        assert abs(float(iid.mean()) - truth) > 20.0 * error

    def test_the_ate_keeps_its_mover_interval(self) -> None:
        ate = _fit()["ate"]
        assert ate.interval_scale == "mover"
        minuend, subtrahend = ate.components
        np.testing.assert_allclose(
            minuend.influence_curve - subtrahend.influence_curve, ate.influence_curve, atol=1e-9
        )


class TestPrevalence:
    """T-B3: an estimated prevalence adds sigma^2 a0 a0^T."""

    SE = 0.01

    def test_the_covariance_adds_the_prevalence_term(self) -> None:
        result, plain, fixed = _fit(self.SE), _fit(), _fixed()
        case = _sample()["Y"].to_numpy() == 1.0
        weights = np.asarray(fixed.data.weights, dtype=float)
        a0 = {}
        for name in ("ey1", "ey0", "ate"):
            full = np.asarray(fixed[name].influence_curve, dtype=float) / weights
            a0[name] = float(full[case].mean() - full[~case].mean())
            assert _uncorrected(result[name]) == pytest.approx(
                _uncorrected(plain[name]) + self.SE**2 * a0[name] ** 2, rel=1e-12
            )
            assert result[name].score == pytest.approx(plain[name].score, abs=1e-12)
        # The contrast reads the difference of its arms' a0.
        assert a0["ate"] == pytest.approx(a0["ey1"] - a0["ey0"], abs=1e-10)
        stacked = np.column_stack([result["ey1"].influence_curve, result["ey0"].influence_curve])
        base = np.column_stack([plain["ey1"].influence_curve, plain["ey0"].influence_curve])
        n = stacked.shape[0]
        gain = np.cov(stacked, rowvar=False) / n - np.cov(base, rowvar=False) / n
        vector = np.array([a0["ey1"], a0["ey0"]])
        np.testing.assert_allclose(gain, self.SE**2 * np.outer(vector, vector), atol=1e-14)

    @pytest.mark.parametrize("name", ["ey1", "ey0", "ate", "att", "atc"])
    def test_the_derivative_in_psi_is_minus_one(self, name: str) -> None:
        """``d/dpsi P0 D_q0(psi) = -1`` by finite difference, so ``a0`` needs no rescaling.

        ``P0`` is the case-control law of design I with the code's own weights, enumerated:
        a case-control mean of ``w D`` is ``sum_y (n_y / n) w_y E[D | Y = y]``.  Its root is
        the population ``psi0``, which the design weights alone make so.
        """
        n1, n0 = 400, 600
        outcome = np.r_[np.ones(n1), np.zeros(n0)]
        weights = two_phase.CaseControlRecord(CaseControl(prevalence=Q0)).weights(outcome, None)
        share = {1: n1 / (n1 + n0) * weights[0], 0: n0 / (n1 + n0) * weights[-1]}
        cells = law.full_law()
        treated = sum(p for (_, _, a, _), p in cells.items() if a == 1)
        given = {y: sum(p for (_, _, _, yy), p in cells.items() if yy == y) for y in (0, 1)}

        def curve(cell: tuple[int, int, int, int], psi: float) -> float:
            w1, w2, a, y = cell
            g = float(law.propensity(w1, w2))
            q1, q0 = float(law.outcome_mean(1, w1, w2)), float(law.outcome_mean(0, w1, w2))
            arm1 = a / g * (y - q1) + q1
            arm0 = (1 - a) / (1 - g) * (y - q0) + q0
            if name == "ey1":
                return arm1 - psi
            if name == "ey0":
                return arm0 - psi
            if name == "ate":
                return arm1 - arm0 - psi
            if name == "att":
                return (a * (y - q0 - psi) - (1 - a) * g / (1 - g) * (y - q0)) / treated
            return ((1 - a) * (q1 - y - psi) + a * (1 - g) / g * (y - q1)) / (1 - treated)

        def mean(psi: float) -> float:
            return sum(
                share[y] * p / given[y] * curve((w1, w2, a, y), psi)
                for (w1, w2, a, y), p in cells.items()
            )

        step = 1e-4
        derivative = (mean(0.3 + step) - mean(0.3 - step)) / (2 * step)
        assert derivative == pytest.approx(-1.0, abs=1e-9)
        # The root is the population parameter: the design weights restore P^X.
        population = sum(p * curve(cell, 0.0) for cell, p in cells.items())
        assert 0.3 + mean(0.3) == pytest.approx(population, abs=1e-12)
        # Mutation: the unweighted case-control mean has another root.
        share = {1: n1 / (n1 + n0), 0: n0 / (n1 + n0)}
        assert abs(0.3 + mean(0.3) - population) > 1e-3

    def test_the_derivative_for_a_shift_on_a_discrete_dose(self) -> None:
        """Review 1, minor 4: the MTP mean family, ``d/dpsi P0 D_q0(psi) = -1`` too.

        A three-level dose ``A`` in ``{0, 1, 2}`` under ``d(a) = min(a + 1, 2)``, enumerated.
        The curve is ``r (y - Q(a, w)) + Q(d(a), w) - psi`` with ``r`` the ratio of the
        post-intervention dose law to the observed one.
        """
        doses = (0, 1, 2)

        def dose_law(w1: int, w2: int) -> np.ndarray:
            scores = np.array([0.0, 0.3 + 0.5 * w1, -0.2 + 0.6 * w2])
            return np.exp(scores) / np.exp(scores).sum()

        def mean_y(a: int, w1: int, w2: int) -> float:
            return float(1.0 / (1.0 + np.exp(-(-1.0 + 0.6 * a + 0.7 * w1 + 0.8 * w2))))

        def shifted(a: int) -> int:
            return min(a + 1, 2)

        cells: dict[tuple[int, int, int, int], float] = {}
        for w1, w2, a, y in itertools.product((0, 1), (0, 1), doses, (0, 1)):
            pw = 0.5 * (0.3 + 0.4 * w1 if w2 else 0.7 - 0.4 * w1)
            q = mean_y(a, w1, w2)
            cells[(w1, w2, a, y)] = pw * dose_law(w1, w2)[a] * (q if y else 1.0 - q)
        prevalence = sum(p for (_, _, _, y), p in cells.items() if y == 1)
        given = {y: sum(p for (_, _, _, yy), p in cells.items() if yy == y) for y in (0, 1)}
        n1, n0 = 400, 600
        outcome = np.r_[np.ones(n1), np.zeros(n0)]
        weights = two_phase.CaseControlRecord(CaseControl(prevalence=prevalence)).weights(
            outcome, None
        )
        share = {1: n1 / (n1 + n0) * weights[0], 0: n0 / (n1 + n0) * weights[-1]}

        def curve(cell: tuple[int, int, int, int], psi: float) -> float:
            w1, w2, a, y = cell
            g = dose_law(w1, w2)
            moved_to = sum(g[b] for b in doses if shifted(b) == a)
            return moved_to / g[a] * (y - mean_y(a, w1, w2)) + mean_y(shifted(a), w1, w2) - psi

        def mean(psi: float) -> float:
            return sum(share[c[3]] * p / given[c[3]] * curve(c, psi) for c, p in cells.items())

        step = 1e-4
        derivative = (mean(0.3 + step) - mean(0.3 - step)) / (2 * step)
        assert derivative == pytest.approx(-1.0, abs=1e-9)
        policy_mean = sum(p * mean_y(shifted(a), w1, w2) for (w1, w2, a, _), p in cells.items())
        assert 0.3 + mean(0.3) == pytest.approx(policy_mean, abs=1e-12)
        share = {1: n1 / (n1 + n0), 0: n0 / (n1 + n0)}
        assert abs(0.3 + mean(0.3) - policy_mean) > 1e-3

    def test_the_variance_matches_a_monte_carlo_over_the_prevalence(self) -> None:
        """Refit at draws of the prevalence: the spread of the estimate is sigma^2 a0^2.

        300 draws give the Monte Carlo variance a relative SD of about 8 percent; the
        deterministic delta method (a central difference in q) is held to 5 percent.
        """
        sigma = 0.02
        case = _sample()["Y"].to_numpy() == 1.0

        def estimate(q: float) -> float:
            design = CaseControl(prevalence=q)
            fit = _estimator(simultaneous=False).fit(_sample(), **ROLES, case_control=design)
            return float(fit.single()["ey1"].psi)

        draws = np.random.default_rng(0).normal(Q0, sigma, 300)
        spread = float(np.var([estimate(q) for q in draws], ddof=1))
        reported = (
            _estimator(simultaneous=False)
            .fit(_sample(), **ROLES, case_control=CaseControl(prevalence=Q0, prevalence_se=sigma))
            .single()["ey1"]
            .variance
            - _fit()["ey1"].variance
        )
        assert spread == pytest.approx(reported, rel=0.3)
        step = 1e-3
        slope = (estimate(Q0 + step) - estimate(Q0 - step)) / (2 * step)
        full = np.asarray(_fixed()["ey1"].influence_curve) / np.asarray(_fixed().data.weights)
        a0 = float(full[case].mean() - full[~case].mean())
        assert slope == pytest.approx(a0, rel=0.05)

    def test_an_uncentred_direction_moves_the_score(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def uncentred(case: np.ndarray) -> np.ndarray:
            values = case.astype(float)
            return values / float(np.std(values, ddof=1))

        monkeypatch.setattr(two_phase, "prevalence_direction", uncentred)
        design = CaseControl(prevalence=Q0, prevalence_se=self.SE)
        mutated = _estimator().fit(_sample(), **ROLES, case_control=design).single()
        assert abs(mutated["ey1"].score - _fit()["ey1"].score) > 1e-6

    def test_dropping_a0_fails(self) -> None:
        assert _fit(self.SE)["ey1"].variance > _fit()["ey1"].variance * (1.0 + 1e-6)

    def test_truncation_curve_at_the_fit_bound(self) -> None:
        result = _fit(self.SE)
        table = result.diagnostics.truncation_curve().to_frame()
        fitted = table[table["is_fitted_bound"] & (table["estimand"] == "ey1")]
        assert fitted["std_err"].iloc[0] == pytest.approx(result["ey1"].std_error, rel=1e-9)
        # Mutation: the shipped retarget, without the case-control map, gives another SE.
        engine = copy.copy(result.estimator)
        engine._design_pass = True
        shipped, _, _ = engine._retarget_detailed(
            result.data, result.nuisance, estimands=("ey1",), g_bounds=result.config.g_bounds
        )
        assert abs(shipped["ey1"].std_error - result["ey1"].std_error) > 1e-6

    def test_a_second_bound_rebuilds_the_retargeted_curves(self) -> None:
        result = _fit(self.SE)
        bounds = (0.1, 0.9)
        rebuilt, _, _ = two_phase.retarget_design(
            result.estimator, result.data, result.nuisance, estimands=("ey1",), g_bounds=bounds
        )
        engine = copy.copy(result.estimator)
        engine._design_pass = True
        raw, _, _ = engine._retarget_detailed(
            result.data, result.nuisance, estimands=("ey1",), g_bounds=bounds
        )
        direct = two_phase.case_control_estimates(raw, result.data)
        np.testing.assert_allclose(
            rebuilt["ey1"].influence_curve, direct["ey1"].influence_curve, atol=1e-12
        )

    def test_the_evalue_reads_the_rebuilt_ratio(self) -> None:
        result = _fit(self.SE)
        value = result.sensitivity.evalue("rr")
        rr = result["rr"]
        lower = float(rr.ci[0])
        expected = lower + math.sqrt(lower * (lower - 1.0)) if lower > 1.0 else 1.0
        assert value.limit == pytest.approx(expected, rel=1e-9)

    def test_evalue_of_the_ate_retargets_through_the_design(self) -> None:
        """Review 1, minor 2: ``evalue("ate")`` retargets to ``rr`` and rebuilds its curve.

        The retarget at the fit's bound reproduces the fit's ``rr``, prevalence term included,
        so both E-values agree; a retarget that skips the case-control rebuild moves the limit.
        """
        result = _fit(self.SE)
        derived, reported = result.sensitivity.evalue("ate"), result.sensitivity.evalue("rr")
        assert derived.point == pytest.approx(reported.point, rel=1e-10)
        assert derived.limit == pytest.approx(reported.limit, rel=1e-10)


class TestReport:
    """Review 1, minor 11: the summary states the design and names the design weights."""

    def test_design_one(self) -> None:
        facts = _fit(0.01).summary().facts
        assert (
            facts["Design"]
            == f"case-control; 400 cases, 600 controls; prevalence {Q0:.3g} (SE 0.01)"
        )
        assert facts["Weights"].startswith("case-control design weights; effective sample size")

    @pytest.mark.parametrize("matched", [False, True])
    def test_the_study_preview_names_the_design(self, matched: bool) -> None:
        """The preview's Design and Weights facts name the case-control design."""
        from cleverly import CausalStudy, PointTreatment

        if matched:
            sample = law.matched_sample(60, 2, 5)
            declaration = CaseControl(
                matched_set="set",
                matched_on="W1",
                prevalence_given_match=law.prevalence_given_w1(),
            )
            expected = "matched case-control; 60 sets, 60 cases"
        else:
            sample, declaration = _sample(), CaseControl(prevalence=Q0, prevalence_se=0.01)
            expected = f"case-control; 400 cases, 600 controls; prevalence {Q0:.3g} (SE 0.01)"
        design = PointTreatment(**ROLES_PREVIEW, case_control=declaration)
        facts = CausalStudy(sample, design=design).summary().facts
        assert facts["Design"] == f"one treatment decision; {expected}"
        assert facts["Weights"] == "case-control design weights"

    def test_the_weighted_population_note_names_the_design(self) -> None:
        """Review 2, nit 3: the note names the source population and the design weights."""
        text = _fit().summary().note("weighted_population").text
        assert text == vocabulary.WEIGHTED_POPULATION_DESIGN["case_control"]

    def test_design_two(self) -> None:
        sample = law.matched_sample(60, 2, 5)
        declaration = CaseControl(
            matched_set="set", matched_on="W1", prevalence_given_match=law.prevalence_given_w1()
        )
        result = _estimator().fit(sample, **ROLES, case_control=declaration).single()
        assert result.summary().facts["Design"] == "matched case-control; 60 sets, 60 cases"


class TestMatched:
    """T-B4: design II takes the matched set as its unit."""

    def test_the_variance_is_the_cluster_variance_over_sets(self) -> None:
        sample = law.matched_sample(300, 2, 4)
        declaration = CaseControl(
            matched_set="set", matched_on="W1", prevalence_given_match=law.prevalence_given_w1()
        )
        result = _estimator().fit(sample, **ROLES, case_control=declaration).single()
        frame = sample.assign(w=np.asarray(result.data.weights, dtype=float))
        clustered = _estimator().fit(frame, **ROLES, weights="w", id="set").single()
        for name in ("ate", "ey1", "ey0"):
            assert result[name].psi == pytest.approx(clustered[name].psi, abs=1e-12)
            assert result[name].variance == pytest.approx(clustered[name].variance, rel=1e-12)
        assert result.extra["case_control"]["n_sets"] == 300


def _refusing(**overrides: Any) -> TMLE:
    return _estimator(
        **{"outcome_learner": law.NoLearner(), "treatment_learner": law.NoLearner(), **overrides}
    )


#: The estimator-level refusals that a case-control fit shares with a two-phase one (review
#: 1, M4 and minors 5 and 7): the estimator, and the refusal its fit and its preview raise.
REFUSALS: dict[str, tuple[Any, Any]] = {
    "drtmle": (
        lambda: DRTMLE(
            outcome_learner=law.NoLearner(),
            treatment_learner=law.NoLearner(),
            cross_fit=False,
            random_state=0,
        ),
        two_phase.ESTIMATOR_REFUSAL,
    ),
    "fold_targeting": (
        lambda: _refusing(targeting_scheme="fold", cross_fit=True),
        two_phase.TARGETING_REFUSAL,
    ),
    "target_weights": (lambda: _refusing(target_weights=True), two_phase.TARGETING_REFUSAL),
    "regimes": (
        lambda: _refusing(interventions=[Static(0, name="never"), Static(1, name="always")]),
        two_phase.REGIME_REFUSAL,
    ),
    # A learner that ignores sample_weight would fit the sample as drawn, not the population.
    "sample_weight": (
        lambda: _refusing(outcome_learner=KNeighborsClassifier(15)),
        two_phase.SAMPLE_WEIGHT_REFUSAL,
    ),
}


class TestRefusals:
    """The case-control rows of Section 1, before any learner."""

    def test_a_ratio_hears_the_design_and_not_the_ratio(self) -> None:
        """Another estimand would not help, so the refusal must not suggest one."""
        design = CaseControl(prevalence=Q0)
        fit = _estimator(estimands=("rr",)).fit(_sample(), **ROLES, case_control=design).single()
        with pytest.raises(CapabilityError) as raised:
            fit.sensitivity.robustness_value()
        assert two_phase.BOUND_REFUSAL.condition in raised.value.refusal.condition

    @pytest.mark.parametrize("case", sorted(REFUSALS))
    @pytest.mark.parametrize("preview", [False, True])
    def test_shared_with_two_phase(self, case: str, preview: bool) -> None:
        build, refusal = REFUSALS[case]
        estimator = build()
        run = estimator._planned_fits if preview else estimator.fit
        with pytest.raises(CapabilityError) as caught:
            run(_sample(), **ROLES, case_control=CaseControl(prevalence=Q0))
        assert caught.value.refusal == refusal
        if refusal.reason == RefusalReason.IMPLEMENTATION_GAP:
            assert refusal.roadmap == "X7"

    @pytest.mark.parametrize("preview", [False, True])
    def test_a_cluster_gets_the_case_control_text(self, preview: bool) -> None:
        """X151-F10: not the two-phase text, which names C and V; the alternative drops ``id``."""
        frame = _sample().assign(cl=lambda f: np.arange(len(f)) // 4)
        estimator = _refusing()
        run = estimator._planned_fits if preview else estimator.fit
        with pytest.raises(CapabilityError) as caught:
            run(frame, **ROLES, id="cl", case_control=CaseControl(prevalence=Q0))
        refusal = caught.value.refusal
        assert refusal == two_phase.CASE_CONTROL_CLUSTER_REFUSAL
        assert refusal != two_phase.CLUSTER_REFUSAL
        assert "Case-control sampling inside clusters" in refusal.condition
        assert "Drop cluster=" in refusal.alternative

    def test_a_cluster_on_the_design_gets_the_case_control_text(self) -> None:
        from cleverly import PointTreatment

        with pytest.raises(CapabilityError) as caught:
            PointTreatment(**ROLES_PREVIEW, cluster="cl", case_control=CaseControl(prevalence=Q0))
        assert caught.value.refusal == two_phase.CASE_CONTROL_CLUSTER_REFUSAL
        with pytest.raises(CapabilityError) as caught:
            PointTreatment(**ROLES_PREVIEW, cluster="cl", phase_two="C", phase_one=("W1",))
        assert caught.value.refusal == two_phase.CLUSTER_REFUSAL

    def test_weights(self) -> None:
        frame = _sample().assign(w=1.0)
        with pytest.raises(CapabilityError) as caught:
            _estimator().fit(frame, **ROLES, weights="w", case_control=CaseControl(prevalence=Q0))
        assert caught.value.refusal == two_phase.CASE_CONTROL_WEIGHTS_REFUSAL

    def test_a_non_binary_outcome(self) -> None:
        frame = _sample().assign(Y=lambda f: f["Y"] * 2.0 + 1.0)
        with pytest.raises(CapabilityError) as caught:
            _estimator().fit(frame, **ROLES, case_control=CaseControl(prevalence=Q0))
        assert caught.value.refusal == two_phase.BINARY_OUTCOME_REFUSAL

    @pytest.mark.parametrize(
        ("declare", "refusal"),
        [
            (lambda: CaseControl(prevalence=1.2), two_phase.BINARY_OUTCOME_REFUSAL),
            (lambda: CaseControl(), two_phase.PREVALENCE_REFUSAL),
            (
                lambda: CaseControl(
                    matched_set="set",
                    matched_on="W1",
                    prevalence_given_match={0.0: 0.3},
                    prevalence_se=0.01,
                ),
                two_phase.MATCHED_SE_REFUSAL,
            ),
        ],
    )
    def test_the_declaration(self, declare: Any, refusal: Any) -> None:
        with pytest.raises(CapabilityError) as caught:
            declare()
        assert caught.value.refusal == refusal

    def test_a_missing_level(self) -> None:
        sample = law.matched_sample(50, 1, 6)
        declaration = CaseControl(
            matched_set="set", matched_on="W1", prevalence_given_match={0.0: 0.3}
        )
        with pytest.raises(CapabilityError) as caught:
            _estimator().fit(sample, **ROLES, case_control=declaration)
        assert caught.value.refusal == two_phase.MATCHED_LEVELS_REFUSAL

    def test_a_bootstrap_refutation(self) -> None:
        with pytest.raises(CapabilityError) as caught:
            _fit().diagnostics.refute(estimand="ate", tests=["bootstrap_stability"])
        assert caught.value.refusal.roadmap == "X7"

    def test_a_generated_outcome(self) -> None:
        with pytest.raises(CapabilityError) as caught:
            _fit().diagnostics.refute(estimand="ate", tests=["dummy_outcome"], n_replicates=2)
        assert two_phase.CASE_CONTROL_GENERATED_REFUSAL.condition in caught.value.refusal.condition

    def test_two_designs_at_once(self) -> None:
        with pytest.raises(DataError, match="two different sampling designs"):
            _estimator().fit(
                _sample().assign(C=1.0),
                **ROLES,
                phase_two="C",
                case_control=CaseControl(prevalence=Q0),
            )


def _placebo_law_gap(
    covariate: np.ndarray,
    outcome: np.ndarray,
    treatment: np.ndarray,
    weight: np.ndarray,
    groups: list[np.ndarray],
) -> float:
    """The largest ``|E_w[Y | A', W] - E_w[Y | W]|`` under the exact placebo law.

    Every permutation of ``treatment`` within each of ``groups`` is enumerated; each row of each
    permuted sample carries its design weight, and the pooled law is the target-population law of
    ``(W, Y, A')`` that the placebo refit estimates. A null placebo makes ``A'`` independent of
    ``(W, Y)`` under that law, so the gap is exactly 0.
    """
    mass: dict[tuple[float, float], list[float]] = {}
    for orders in itertools.product(*(itertools.permutations(group) for group in groups)):
        placebo = treatment.copy()
        for group, order in zip(groups, orders, strict=True):
            placebo[group] = treatment[list(order)]
        for row in range(len(outcome)):
            cell = mass.setdefault((float(covariate[row]), float(placebo[row])), [0.0, 0.0])
            cell[0] += weight[row] * outcome[row]
            cell[1] += weight[row]
    gap = 0.0
    for (level, _), (numerator, denominator) in mass.items():
        rows = covariate == level
        marginal = float(np.sum(weight[rows] * outcome[rows]) / np.sum(weight[rows]))
        gap = max(gap, abs(numerator / denominator - marginal))
    return gap


class TestRefutations:
    """The placebo is a null on both case-control designs (X172-F2); the subset draw keeps the
    design's counts."""

    def test_placebo_law_is_null_on_design_one(self) -> None:
        # Seven rows, three cases; the covariate predicts both the treatment and the outcome.
        covariate = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        outcome = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        treatment = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
        # Design I weights read only the outcome: q0 / P(case) and (1 - q0) / P(control).
        weight = np.where(outcome == 1.0, 0.1 / (3 / 7), 0.9 / (4 / 7))
        whole = [np.arange(7)]
        assert _placebo_law_gap(covariate, outcome, treatment, weight, whole) < 1e-12
        # Mutation control: the within-outcome permutation keeps P(A' | Y) = P(A | Y), the
        # crude association.
        strata = [np.flatnonzero(outcome == 1.0), np.flatnonzero(outcome == 0.0)]
        assert _placebo_law_gap(covariate, outcome, treatment, weight, strata) > 1e-3

    def test_placebo_law_is_null_on_design_two(self) -> None:
        # Two matched sets of one case and two controls; the covariate goes beyond the matching
        # variable, which is constant here.
        covariate = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 1.0])
        outcome = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        treatment = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        # Design II weights read the outcome (and the matching level, constant here).
        weight = np.where(outcome == 1.0, 0.1, 0.45)
        whole = [np.arange(6)]
        assert _placebo_law_gap(covariate, outcome, treatment, weight, whole) < 1e-12
        # Mutation control: within-set permutation leaks through the unit's own treatment.
        sets = [np.arange(3), np.arange(3, 6)]
        assert _placebo_law_gap(covariate, outcome, treatment, weight, sets) > 1e-3

    @pytest.mark.parametrize("matched", [False, True])
    def test_placebo_draw_law_ignores_the_design_groups(self, matched: bool) -> None:
        """Over repeated draws of the shipped placebo, ``P(A'_i = 1)`` does not follow the mean
        treatment of row ``i``'s outcome stratum (design I) or matched set (design II). The
        within-group permutation, the mutation control, follows it with slope 1."""
        from cleverly.validation.refute import _permuted_treatment, _placebo_data

        if matched:
            sample = law.matched_sample(60, 2, 5)
            declaration = CaseControl(
                matched_set="set", matched_on="W1", prevalence_given_match=law.prevalence_given_w1()
            )
            data = _estimator().fit(sample, **ROLES, case_control=declaration).single().data
            labels = np.asarray(data.cluster)
        else:
            data = _fit().data
            labels = np.asarray(data.outcome, dtype=float)
        treatment = np.asarray(data.treatment, dtype=float)
        groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
        group_mean = np.empty_like(treatment)
        for rows in groups:
            group_mean[rows] = treatment[rows].mean()

        def slope(draw: Any) -> float:
            rng = np.random.default_rng(0)
            share = np.mean([draw(rng) for _ in range(400)], axis=0)
            return float(np.polyfit(group_mean, share, 1)[0])

        def within_groups(rng: np.random.Generator) -> np.ndarray:
            permuted = treatment.copy()
            for rows in groups:
                permuted[rows] = rng.permutation(permuted[rows])
            return permuted

        assert abs(slope(lambda rng: _permuted_treatment(data, rng))) < 0.2
        assert slope(within_groups) == pytest.approx(1.0, abs=0.2)
        # The null rests on the design weights not reading the treatment: the placebo data
        # carry the fit's weights unchanged.
        placebo = _placebo_data(data, np.random.default_rng(1), None)
        np.testing.assert_array_equal(np.asarray(placebo.weights), np.asarray(data.weights))
        assert not np.array_equal(np.asarray(placebo.treatment), treatment)

    def test_subset_keeps_the_case_share(self) -> None:
        from cleverly.validation.refute import _subset_draw

        data = _fit().data
        index, _, _ = _subset_draw(data, np.random.default_rng(0), 0.5)
        case = np.asarray(data.outcome) == 1.0
        assert case[index].mean() == pytest.approx(case.mean(), abs=0.01)

    def test_the_supported_refutations_run(self) -> None:
        report = _fit().diagnostics.refute(
            estimand="ate", tests=["placebo", "subset", "random_common_cause"], n_replicates=2
        )
        assert len(report.to_frame()) == 3
