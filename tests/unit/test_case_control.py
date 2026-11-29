"""The case-control designs I and II of the point TMLE (X7 part B).

Design I reads a known prevalence ``q0`` and centres each curve within its outcome stratum;
design II reads ``P(Y = 1 | M = m)`` and takes the matched set as the independent unit.  The
point estimate is the weighted TMLE at the design weights, so every test compares the design
fit with the same fit at fixed weights and checks the curve map that separates them.
"""

from __future__ import annotations

import copy
import functools
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import CaseControl
from cleverly.estimators import TMLE, two_phase
from cleverly.exceptions import CapabilityError, DataError
from tests.unit import _two_phase_support as law

pytestmark = pytest.mark.filterwarnings("ignore")

Q0 = law.prevalence()
ROLES = {"outcome": "Y", "treatment": "A", "covariates": ["W1", "W2"]}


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
        assert result[name].variance == pytest.approx(_stratified_variance(curve, case), rel=1e-12)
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
        assert abs(dropped - result[name].variance) > 1e-6 * result[name].variance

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
            assert result[name].variance == pytest.approx(
                plain[name].variance + self.SE**2 * a0[name] ** 2, rel=1e-12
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


class TestRefusals:
    """The case-control rows of Section 1, before any learner."""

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


class TestRefutations:
    """The placebo and subset draws keep the design's counts."""

    def test_placebo_permutes_within_strata(self) -> None:
        from cleverly.validation.refute import _permuted_treatment

        data = _fit().data
        placebo = _permuted_treatment(data, np.random.default_rng(0))
        case = np.asarray(data.outcome) == 1.0
        for stratum in (case, ~case):
            assert sorted(placebo[stratum]) == sorted(np.asarray(data.treatment)[stratum])
        assert not np.array_equal(placebo, np.asarray(data.treatment))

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
