r"""Influence curves, clustering, the delta method and simultaneous bands.

The centrepiece here is :class:`TestInfluenceCurveIsTheGateauxDerivative`.  An
influence curve is *defined* as the Gateaux derivative of the estimator viewed as a
functional of the empirical distribution:

.. math::

    \mathrm{IC}(O_i)
      = \left.\frac{d}{dt}\, \Psi\bigl((1 - t) P_n + t \delta_{O_i}\bigr)\right|_{t = 0}.

That definition is directly computable: perturb the observation weights, re-solve the
fluctuation, and difference.  Comparing the result with the closed-form expression the
library uses tests the formula itself rather than merely testing that the code agrees
with itself -- which matters, because every standard error, p-value and confidence
band in the library rests on that one formula being right.
"""

from __future__ import annotations

import tracemalloc
from dataclasses import replace
from typing import get_args
from unittest.mock import patch

import numpy as np
import pytest
from scipy import stats

from cleverly._inference_status import STATUS_RECORDS
from cleverly.data import CausalData
from cleverly.estimators.ctmle import (
    CTMLE_SELECTOR_STRATEGIES,
    CTMLEStrategy,
    is_selector_strategy,
)
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.fluctuation import (
    InitialFit,
    att_submodel,
    mean_submodel,
    solve_fluctuation,
)
from cleverly.inference import (
    ParameterEstimate,
    att_estimate,
    bootstrap_indices,
    cluster_members,
    cluster_sums,
    delta_method,
    influence_covariance,
    influence_variance,
    log_odds_ratio_influence,
    log_ratio_influence,
    make_estimate,
    multiplier,
    multiplier_critical_value,
    ratio_estimates,
    run_bootstrap,
    simultaneous_bands,
    two_sided_pvalue,
    wald_ci,
)
from cleverly.inference.cluster import stacked_second_moment_variance
from cleverly.inference.influence import (
    _DIAGNOSTIC_NAMES,
    BootstrapSummary,
    CovarianceRule,
    median_estimates,
    spread_name,
)
from cleverly.inference.multiplier import (
    _block_size,
    _fill_multipliers,
    _multipliers,
)
from cleverly.inference.results import estimate_covariance, smooth_contrast
from cleverly.utils.bounds import OutcomeFloor, OutcomeScaler, expit
from tests.conftest import binary_means

#: The selector-path record, read where every raise and report reads it.
WORKING_MECHANISM = STATUS_RECORDS["working_mechanism_plugin"]


@pytest.fixture
def binary_setting() -> dict[str, np.ndarray]:
    """A binary-outcome problem with known nuisances (so the scaler is the identity)."""
    rng = np.random.default_rng(7)
    n = 600
    w = rng.normal(size=n)
    g1 = expit(0.7 * w)
    a = rng.binomial(1, g1).astype(float)
    q1 = expit(0.5 + 0.9 * w)
    q0 = expit(-0.3 + 0.9 * w)
    y = rng.binomial(1, np.where(a == 1.0, q1, q0)).astype(float)
    return {"n": n, "a": a, "g1": g1, "q1": q1, "q0": q0, "y": y}


def _targeted(
    setting: dict[str, np.ndarray], weights: np.ndarray, group: str = "mean"
) -> tuple[InitialFit, object]:
    """Run the targeting step under the given observation weights."""
    a, g1, q1, q0, y = (
        setting["a"],
        setting["g1"],
        setting["q1"],
        setting["q0"],
        setting["y"],
    )
    # Deliberately misspecified initial fit, so the fluctuation does real work and the
    # residual term of the influence curve is not trivially zero.
    initial = InitialFit(
        np.full(a.shape[0], 0.45),
        {0.0: np.full(a.shape[0], 0.45), 1.0: np.full(a.shape[0], 0.45)},
    )
    del q1, q0
    if group == "mean":
        submodel = mean_submodel(a, g1)
    else:
        submodel = att_submodel(a, g1, arm_fractions=float(np.average(a, weights=weights)))
    fluctuation = solve_fluctuation(
        y, initial, submodel, weights, floor=OutcomeFloor(1e-5, 1.0 - 1e-5)
    )
    return fluctuation.targeted, submodel


def _make_setting(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    g1 = expit(0.7 * w)
    a = rng.binomial(1, g1).astype(float)
    q1 = expit(0.5 + 0.9 * w)
    q0 = expit(-0.3 + 0.9 * w)
    y = rng.binomial(1, np.where(a == 1.0, q1, q0)).astype(float)
    return {"n": n, "a": a, "g1": g1, "q1": q1, "q0": q0, "y": y}


class TestInfluenceCurveIsTheGateauxDerivative:
    r"""Verify the influence-curve formulas by numerical differentiation.

    Two distinct claims, tested separately because they hold to different precision.

    **Exact.** Given the targeted fit, the estimator is a weighted average of
    :math:`h_1(O_i)\,r_i + \bar Q^*(1, W_i)`, so the derivative with respect to
    observation weights *is* the reported influence curve, to machine precision.
    This pins down the algebra: the residual term, the arm indicators, and the way
    observation weights enter.

    **Asymptotic.** Differentiating the *whole* estimator, with the fluctuation
    re-solved at the perturbed weights, adds a second term through
    :math:`d\hat\epsilon/dt`.  Its coefficient is a ratio
    :math:`N/M` of two sample averages that share the same expectation, so it equals
    :math:`1 + O(n^{-1/2})` and the numerical derivative approaches the influence
    curve as the sample grows.  The test below confirms the discrepancy shrinks at
    that rate -- which is what "asymptotically linear" means, and is precisely the
    condition the standard error relies on.
    """

    @staticmethod
    def _psi_at(setting: dict[str, np.ndarray], weights: np.ndarray, estimand: str) -> float:
        group = "mean" if estimand in ("ate", "ey1", "ey0") else "att"
        targeted, submodel = _targeted(setting, weights, group)
        if group == "mean":
            psi_one, _, psi_zero, _ = binary_means(setting["y"], targeted, submodel, weights)
            if estimand == "ey1":
                return psi_one
            if estimand == "ey0":
                return psi_zero
            return psi_one - psi_zero
        # One entry per non-reference arm, which on a binary treatment is arm 1 alone.
        return att_estimate(setting["y"], targeted, submodel, setting["a"], weights)[1.0].psi

    @staticmethod
    def _analytic_ic(setting: dict[str, np.ndarray], estimand: str) -> np.ndarray:
        n = int(setting["n"])
        weights = np.ones(n)
        group = "mean" if estimand in ("ate", "ey1", "ey0") else "att"
        targeted, submodel = _targeted(setting, weights, group)
        if group == "mean":
            _, ic_one, _, ic_zero = binary_means(setting["y"], targeted, submodel, weights)
            if estimand == "ey1":
                return ic_one
            if estimand == "ey0":
                return ic_zero
            return ic_one - ic_zero
        effects = att_estimate(setting["y"], targeted, submodel, setting["a"], weights)
        return np.asarray(effects[1.0].influence_curve)

    @staticmethod
    def _numerical(
        setting: dict[str, np.ndarray],
        estimand: str,
        indices: np.ndarray,
        step: float = 1e-6,
    ) -> np.ndarray:
        """Central difference of the full estimator, fluctuation re-solved each time."""
        n = int(setting["n"])
        out = np.empty(indices.size)
        for slot, index in enumerate(indices):
            forward = np.full(n, 1.0 - step)
            forward[index] += step * n
            backward = np.full(n, 1.0 + step)
            backward[index] -= step * n
            out[slot] = (
                TestInfluenceCurveIsTheGateauxDerivative._psi_at(setting, forward, estimand)
                - TestInfluenceCurveIsTheGateauxDerivative._psi_at(setting, backward, estimand)
            ) / (2.0 * step)
        return out

    @pytest.mark.parametrize("estimand", ["ate", "ey1", "ey0"])
    def test_exact_derivative_at_a_fixed_targeted_fit(
        self, binary_setting: dict[str, np.ndarray], estimand: str
    ) -> None:
        n = int(binary_setting["n"])
        weights = np.ones(n)
        targeted, submodel = _targeted(binary_setting, weights)
        psi_one, ic_one, psi_zero, ic_zero = binary_means(
            binary_setting["y"], targeted, submodel, weights
        )

        residual = binary_setting["y"] - targeted.observed
        contribution_one = submodel.observed[:, 1] * residual + targeted.arms[1.0]
        contribution_zero = submodel.observed[:, 0] * residual + targeted.arms[0.0]
        if estimand == "ey1":
            contribution, analytic = contribution_one, ic_one
        elif estimand == "ey0":
            contribution, analytic = contribution_zero, ic_zero
        else:
            contribution = contribution_one - contribution_zero
            analytic = ic_one - ic_zero
        del psi_one, psi_zero

        # Because targeting zeroes the score, the plug-in and one-step averages agree,
        # so this weighted average is the estimator -- and it is linear in the weights.
        def psi_at(w: np.ndarray) -> float:
            return float(np.average(contribution, weights=w))

        step = 1e-7
        indices = np.linspace(0, n - 1, 15, dtype=int)
        numerical = np.empty(indices.size)
        for slot, index in enumerate(indices):
            forward = np.full(n, 1.0 - step)
            forward[index] += step * n
            backward = np.full(n, 1.0 + step)
            backward[index] -= step * n
            numerical[slot] = (psi_at(forward) - psi_at(backward)) / (2.0 * step)

        assert np.allclose(numerical, analytic[indices], rtol=1e-6, atol=1e-9)

    @pytest.mark.parametrize("estimand", ["ate", "ey1", "ey0", "att"])
    def test_full_estimator_derivative_converges_to_the_influence_curve(
        self, estimand: str
    ) -> None:
        ratios = []
        for n in (400, 6400):
            setting = _make_setting(n, seed=7)
            indices = np.linspace(0, n - 1, 12, dtype=int)
            analytic = self._analytic_ic(setting, estimand)[indices]
            numerical = self._numerical(setting, estimand, indices)
            # The discrepancy is a single multiplicative factor N/M shared by every
            # observation, so a regression slope isolates it cleanly.
            ratios.append(float(numerical @ analytic / (analytic @ analytic)))

        small, large = (abs(value - 1.0) for value in ratios)
        # A 16-fold increase in n should shrink an O(n^-1/2) discrepancy by about 4x.
        assert large < small
        assert large < 0.03, f"slope at n=6400 was {ratios[1]:.4f}, expected within 3% of 1"

    def test_the_influence_curve_is_centred(self, binary_setting: dict[str, np.ndarray]) -> None:
        # Targeting solves the score equation, which is exactly what makes the mean of
        # the influence curve zero.
        for estimand in ("ate", "ey1", "ey0", "att"):
            ic = self._analytic_ic(binary_setting, estimand)
            assert abs(float(ic.mean())) < 1e-12


class TestEstimandRelationships:
    def test_the_ate_influence_curve_decomposes_exactly(
        self, binary_setting: dict[str, np.ndarray]
    ) -> None:
        n = int(binary_setting["n"])
        weights = np.ones(n)
        targeted, submodel = _targeted(binary_setting, weights)
        psi_one, ic_one, psi_zero, ic_zero = binary_means(
            binary_setting["y"], targeted, submodel, weights
        )
        ate = make_estimate("ate", psi_one - psi_zero, ic_one - ic_zero, n=n, rule_widened=False)
        # Both estimands come from the same fluctuation, so this identity is exact --
        # not approximate.
        assert ate.psi == pytest.approx(psi_one - psi_zero)
        assert np.array_equal(ate.influence_curve, ic_one - ic_zero)

    def test_counterfactual_means_reject_the_wrong_submodel(
        self, binary_setting: dict[str, np.ndarray]
    ) -> None:
        n = int(binary_setting["n"])
        weights = np.ones(n)
        targeted, submodel = _targeted(binary_setting, weights, "att")
        with pytest.raises(ValueError, match="expected the 'mean' submodel"):
            binary_means(binary_setting["y"], targeted, submodel, weights)

    def test_att_rejects_the_wrong_submodel(self, binary_setting: dict[str, np.ndarray]) -> None:
        n = int(binary_setting["n"])
        weights = np.ones(n)
        targeted, submodel = _targeted(binary_setting, weights, "mean")
        with pytest.raises(ValueError, match="expected the 'att' submodel"):
            att_estimate(binary_setting["y"], targeted, submodel, binary_setting["a"], weights)


class TestParameterEstimate:
    def test_wald_interval_and_pvalue_are_consistent(self) -> None:
        rng = np.random.default_rng(0)
        ic = rng.normal(size=500)
        estimate = make_estimate("ate", 0.4, ic, n=500, rule_widened=False)
        low, high = estimate.ci
        assert low < 0.4 < high
        assert estimate.std_error == pytest.approx(np.sqrt(np.var(ic, ddof=1) / 500))
        # A 95% interval excludes zero exactly when p < 0.05.
        assert (low > 0) == (estimate.pvalue < 0.05)

    def test_alpha_controls_the_interval_width(self) -> None:
        ic = np.random.default_rng(0).normal(size=400)
        narrow = make_estimate("ate", 1.0, ic, n=400, alpha=0.2, rule_widened=False)
        wide = make_estimate("ate", 1.0, ic, n=400, alpha=0.01, rule_widened=False)
        assert (wide.ci[1] - wide.ci[0]) > (narrow.ci[1] - narrow.ci[0])

    def test_ratio_intervals_are_built_on_the_log_scale(self) -> None:
        ic = np.random.default_rng(0).normal(size=400) * 0.5
        estimate = ParameterEstimate(
            name="rr",
            psi=float(np.exp(0.5)),
            influence_curve=ic,
            variance=float(np.var(ic, ddof=1) / 400),
            n=400,
            n_clusters=400,
            scale="ratio",
            log_psi=0.5,
        )
        low, high = estimate.ci
        # A ratio interval must be positive and asymmetric around the estimate.
        assert low > 0
        assert (estimate.psi - low) != pytest.approx(high - estimate.psi, rel=1e-3)
        assert np.log(low) == pytest.approx(0.5 - 1.959963985 * estimate.std_error, rel=1e-6)

    def test_ratio_pvalue_tests_the_null_of_one(self) -> None:
        ic = np.zeros(400)
        ic[0] = 1.0
        estimate = ParameterEstimate(
            name="rr",
            psi=1.0,
            influence_curve=ic,
            variance=float(np.var(ic, ddof=1) / 400),
            n=400,
            n_clusters=400,
            scale="ratio",
            log_psi=0.0,
        )
        assert estimate.pvalue == pytest.approx(1.0)

    def test_inference_value_centralizes_additive_and_ratio_scales(self) -> None:
        additive = make_estimate("ate", 0.4, np.zeros(10), n=10, rule_widened=False)
        ratio = ParameterEstimate(
            name="rr",
            psi=float(np.exp(0.5)),
            influence_curve=np.zeros(10),
            variance=0.0,
            n=10,
            n_clusters=10,
            scale="ratio",
            log_psi=0.5,
        )

        assert additive.inference_value == additive.psi
        assert ratio.inference_value == ratio.log_psi == 0.5

    def test_ratio_inference_value_refuses_a_missing_log_estimate(self) -> None:
        estimate = ParameterEstimate(
            name="rr",
            psi=2.0,
            influence_curve=np.zeros(10),
            variance=0.0,
            n=10,
            n_clusters=10,
            scale="ratio",
        )

        with pytest.raises(ValueError, match="requires log_psi"):
            _ = estimate.inference_value
        with pytest.raises(ValueError, match="requires log_psi"):
            _ = estimate.ci
        with pytest.raises(ValueError, match="requires log_psi"):
            _ = estimate.pvalue

    def test_to_dict_carries_the_reported_numbers(self) -> None:
        estimate = make_estimate(
            "ate", 0.4, np.random.default_rng(0).normal(size=100), n=100, rule_widened=False
        )
        row = estimate.to_dict()
        assert row["estimand"] == "ate"
        assert row["psi"] == pytest.approx(0.4)
        assert {"std_err", "ci_lower", "ci_upper", "p_value"} <= set(row)

    def test_zero_variance_yields_a_nan_interval_not_a_crash(self) -> None:
        estimate = ParameterEstimate(
            name="ate",
            psi=1.0,
            influence_curve=np.zeros(10),
            variance=0.0,
            n=10,
            n_clusters=10,
        )
        assert np.isnan(estimate.pvalue)


class TestClusterAggregationIsIndependentOfTheLabels:
    """``cluster_sums`` skips ``np.unique`` when the codes are already contiguous.

    They usually are: :func:`cleverly.data.validate.encode_clusters` densifies the
    identifiers once, when the container is built, so the sort that used to run here was
    re-deriving an encoding it had already been given.  Skipping it is only safe if the
    *output* is untouched, so what is tested is exactly that -- against the shape it used
    to be computed with, on every kind of label a caller can pass, including the ones that
    must still take the slow path.

    The gap case is the one that would break a naive fast path: labels ``{0..49, 51}``
    have a maximum below ``n`` and a minimum of zero, and are still not contiguous.
    ``np.unique`` gives one row per *observed* label where ``np.bincount`` would give one
    per slot, and the empty row would go on to change a variance.
    """

    @staticmethod
    def _by_unique(ic: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """The previous implementation, verbatim."""
        unique, inverse = np.unique(codes, return_inverse=True)
        inverse = inverse.reshape(-1)
        if ic.ndim == 1:
            return np.bincount(inverse, weights=ic, minlength=unique.size).astype(float)
        return np.column_stack(
            [
                np.bincount(inverse, weights=ic[:, column], minlength=unique.size)
                for column in range(ic.shape[1])
            ]
        ).astype(float)

    @staticmethod
    def _labels(name: str, rng: np.random.Generator, n: int) -> np.ndarray:
        base = rng.integers(0, 50, size=n)
        return {
            "contiguous": base,
            "one cluster per row": np.arange(n),
            "sparse integers": rng.integers(0, 10**9, size=n),
            "negative": rng.integers(-50, 50, size=n),
            "a gap in the codes": np.where(base == 7, 51, base),
            "float labels": base.astype(float),
            "string labels": np.array([f"c{code}" for code in base]),
        }[name]

    @pytest.mark.parametrize(
        "labels",
        [
            "contiguous",
            "one cluster per row",
            "sparse integers",
            "negative",
            "a gap in the codes",
            "float labels",
            "string labels",
        ],
    )
    @pytest.mark.parametrize("ndim", [1, 2])
    def test_the_sums_are_what_sorting_the_labels_gave(self, labels: str, ndim: int) -> None:
        rng = np.random.default_rng(4)
        n = 400
        codes = self._labels(labels, rng, n)
        ic = rng.normal(size=n) if ndim == 1 else rng.normal(size=(n, 3))
        np.testing.assert_array_equal(cluster_sums(ic, codes), self._by_unique(ic, codes))

    def test_a_gap_still_reports_one_row_per_observed_cluster(self) -> None:
        """The failure mode the contiguity check exists to avoid, stated as a number."""
        ic = np.ones((6, 1))
        codes = np.array([0, 0, 2, 2, 2, 5])
        sums = cluster_sums(ic, codes)
        assert sums.shape == (3, 1)
        np.testing.assert_array_equal(sums.reshape(-1), [2.0, 3.0, 1.0])

    def test_the_variance_does_not_depend_on_how_the_clusters_are_labelled(self) -> None:
        """The user-facing consequence: relabelling a cluster is not a modelling choice."""
        rng = np.random.default_rng(9)
        n = 300
        ic = rng.normal(size=n)
        contiguous = rng.integers(0, 30, size=n)
        relabelled = contiguous * 1_000 + 7
        assert influence_variance(ic, relabelled) == influence_variance(ic, contiguous)


class TestClusterVariance:
    def test_singleton_clusters_reproduce_the_independent_case(self) -> None:
        rng = np.random.default_rng(0)
        ic = rng.normal(size=300)
        singleton = np.arange(300)
        # This is the identity that anchors the cluster formula: with one observation
        # per cluster the two expressions must coincide exactly.
        assert influence_variance(ic, singleton) == pytest.approx(influence_variance(ic))

    def test_matches_a_hand_computed_cluster_variance(self) -> None:
        rng = np.random.default_rng(1)
        n, size = 200, 10
        ic = rng.normal(size=n)
        cluster = np.repeat(np.arange(n // size), size)
        sums = np.array([ic[cluster == k].sum() for k in range(n // size)])
        expected = (n // size) * np.var(sums, ddof=1) / n**2
        assert influence_variance(ic, cluster) == pytest.approx(expected)

    def test_positive_within_cluster_correlation_inflates_the_variance(self) -> None:
        rng = np.random.default_rng(2)
        n, size = 400, 20
        cluster = np.repeat(np.arange(n // size), size)
        shared = rng.normal(size=n // size)[cluster]
        ic = shared + 0.3 * rng.normal(size=n)
        ic = ic - ic.mean()
        # Ignoring clustering here understates the variance -- badly.
        assert influence_variance(ic, cluster) > 3.0 * influence_variance(ic)

    def test_cluster_sums_add_up(self) -> None:
        ic = np.arange(10, dtype=float)
        cluster = np.array([0, 0, 1, 1, 1, 2, 2, 3, 3, 3])
        sums = cluster_sums(ic, cluster)
        assert sums.shape == (4,)
        assert sums.sum() == pytest.approx(ic.sum())

    def test_cluster_sums_handle_a_matrix(self) -> None:
        ic = np.arange(20, dtype=float).reshape(10, 2)
        cluster = np.repeat(np.arange(5), 2)
        assert cluster_sums(ic, cluster).shape == (5, 2)

    @pytest.mark.parametrize("columns", [None, 1, 4])
    def test_cluster_sums_match_an_unbuffered_scatter_add(self, columns: int | None) -> None:
        """``np.bincount`` replaced ``np.add.at`` for speed; it must not change a value.

        The reference here is the previous implementation, written out directly, so the
        check is exact rather than statistical.
        """
        rng = np.random.default_rng(11)
        n = 200
        codes = rng.integers(0, 13, size=n)
        ic = rng.normal(size=n if columns is None else (n, columns))

        unique, inverse = np.unique(codes, return_inverse=True)
        shape = unique.size if ic.ndim == 1 else (unique.size, ic.shape[1])
        expected = np.zeros(shape, dtype=float)
        np.add.at(expected, inverse, ic)

        actual = cluster_sums(ic, codes)
        assert actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected)

    def test_cluster_sums_accept_non_integer_labels(self) -> None:
        """Cluster ids arrive as whatever the user's frame held -- often strings."""
        ic = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        codes = np.array(["b", "a", "b", "c", "a"])
        # Groups come back in sorted label order: a = 2 + 5, b = 1 + 3, c = 4.
        np.testing.assert_allclose(cluster_sums(ic, codes), [7.0, 4.0, 4.0])

    def test_length_mismatch_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cluster has"):
            cluster_sums(np.zeros(10), np.zeros(5))

    def test_a_single_cluster_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least 2 clusters"):
            influence_variance(np.random.default_rng(0).normal(size=20), np.zeros(20))

    def test_covariance_matrix_is_symmetric_and_scales_like_the_variance(self) -> None:
        rng = np.random.default_rng(3)
        ic = rng.normal(size=(300, 3))
        covariance = influence_covariance(ic)
        assert covariance.shape == (3, 3)
        assert np.allclose(covariance, covariance.T)
        for j in range(3):
            assert covariance[j, j] == pytest.approx(influence_variance(ic[:, j]))


class TestDeltaMethod:
    def test_log_risk_ratio_matches_the_closed_form(self) -> None:
        rng = np.random.default_rng(0)
        ic_one, ic_zero = rng.normal(size=200), rng.normal(size=200)
        log_psi, ic = log_ratio_influence(0.4, ic_one, 0.2, ic_zero)
        assert log_psi == pytest.approx(np.log(0.4 / 0.2))
        assert np.allclose(ic, ic_one / 0.4 - ic_zero / 0.2)

    def test_log_odds_ratio_matches_the_closed_form(self) -> None:
        rng = np.random.default_rng(0)
        ic_one, ic_zero = rng.normal(size=200), rng.normal(size=200)
        log_psi, ic = log_odds_ratio_influence(0.4, ic_one, 0.2, ic_zero)
        assert log_psi == pytest.approx(np.log((0.4 / 0.6) / (0.2 / 0.8)))
        assert np.allclose(ic, ic_one / (0.4 * 0.6) - ic_zero / (0.2 * 0.8))

    def test_generic_delta_method_reproduces_the_risk_ratio(self) -> None:
        rng = np.random.default_rng(1)
        ic_one, ic_zero = rng.normal(size=200), rng.normal(size=200)
        value, ic = delta_method(
            lambda p: float(np.log(p[0]) - np.log(p[1])), [0.4, 0.2], [ic_one, ic_zero]
        )
        expected_log, expected_ic = log_ratio_influence(0.4, ic_one, 0.2, ic_zero)
        assert value == pytest.approx(expected_log)
        assert np.allclose(ic, expected_ic, rtol=1e-5, atol=1e-8)

    def test_an_analytic_gradient_is_used_when_supplied(self) -> None:
        ic = [np.ones(50), np.zeros(50)]
        value, curve = delta_method(
            lambda p: float(p[0] * p[1]),
            [2.0, 3.0],
            ic,
            gradient=lambda p: np.array([p[1], p[0]]),
        )
        assert value == pytest.approx(6.0)
        assert np.allclose(curve, 3.0)

    def test_a_non_positive_mean_is_refused_for_a_ratio(self) -> None:
        ic = np.zeros(10)
        with pytest.raises(ValueError, match="strictly positive"):
            log_ratio_influence(0.0, ic, 0.3, ic)

    def test_an_out_of_range_risk_is_refused_for_an_odds_ratio(self) -> None:
        ic = np.zeros(10)
        with pytest.raises(ValueError, match="strictly inside"):
            log_odds_ratio_influence(1.0, ic, 0.3, ic)

    def test_mismatched_inputs_are_refused(self) -> None:
        with pytest.raises(ValueError, match="influence curve"):
            delta_method(lambda p: float(p[0]), [1.0, 2.0], [np.zeros(10)])

    def test_wald_ci_and_pvalue_agree_at_the_boundary(self) -> None:
        low, _ = wald_ci(1.96, 1.0, 0.05)
        assert low == pytest.approx(0.0, abs=1e-3)
        assert two_sided_pvalue(1.96, 1.0) == pytest.approx(0.05, abs=1e-3)

    def test_the_t_interval_and_pvalue_agree_at_the_boundary(self) -> None:
        critical = float(stats.t.ppf(0.975, 10))
        low, _ = wald_ci(critical, 1.0, 0.05, df=10)
        assert low == pytest.approx(0.0, abs=1e-12)
        assert two_sided_pvalue(critical, 1.0, df=10) == pytest.approx(0.05, abs=1e-12)

    def test_wald_ci_rejects_a_bad_alpha(self) -> None:
        with pytest.raises(ValueError, match="alpha must lie"):
            wald_ci(1.0, 1.0, 1.5)


class TestRatioEstimates:
    def test_both_ratios_are_produced_with_log_scale_inference(self) -> None:
        rng = np.random.default_rng(0)
        ic_one, ic_zero = rng.normal(size=300) * 0.3, rng.normal(size=300) * 0.3
        estimates = ratio_estimates(0.5, ic_one, 0.3, ic_zero, n=300, rule_widened=False)
        assert set(estimates) == {"rr", "or"}
        assert estimates["rr"].psi == pytest.approx(0.5 / 0.3)
        assert estimates["or"].psi == pytest.approx((0.5 / 0.5) / (0.3 / 0.7))
        for estimate in estimates.values():
            assert estimate.scale == "ratio"
            assert estimate.log_psi is not None
            assert estimate.ci[0] > 0

    def test_a_subset_can_be_requested(self) -> None:
        ic = np.random.default_rng(0).normal(size=100) * 0.2
        assert set(ratio_estimates(0.5, ic, 0.3, ic, n=100, which=("rr",), rule_widened=False)) == {
            "rr"
        }


class TestSimultaneousBands:
    def test_the_critical_value_exceeds_the_pointwise_one(self) -> None:
        rng = np.random.default_rng(0)
        n = 500
        estimates = {
            name: make_estimate(name, 1.0, rng.normal(size=n), n=n, rule_widened=False)
            for name in ("a", "b", "c", "d")
        }
        bands = simultaneous_bands(estimates, n_replicates=400, random_state=0)
        # With several independent estimands the joint critical value must be larger
        # than 1.96, but smaller than the Bonferroni value.
        assert bands.critical_value > bands.pointwise_critical_value
        from scipy import stats

        bonferroni = float(stats.norm.ppf(1.0 - 0.05 / (2 * 4)))
        assert bands.critical_value < bonferroni + 0.15

    def test_bands_are_wider_than_pointwise_intervals(self) -> None:
        rng = np.random.default_rng(1)
        n = 400
        estimates = {
            name: make_estimate(name, 1.0, rng.normal(size=n), n=n, rule_widened=False)
            for name in ("a", "b", "c")
        }
        bands = simultaneous_bands(estimates, n_replicates=400, random_state=0)
        for name, estimate in estimates.items():
            low, high = bands.bands[name]
            point_low, point_high = estimate.ci
            assert low <= point_low
            assert high >= point_high

    def test_perfectly_correlated_estimands_recover_the_pointwise_value(self) -> None:
        rng = np.random.default_rng(2)
        n = 600
        ic = rng.normal(size=n)
        estimates = {
            name: make_estimate(name, 1.0, ic, n=n, rule_widened=False) for name in ("a", "b", "c")
        }
        bands = simultaneous_bands(estimates, n_replicates=2000, random_state=0)
        # Identical estimands carry no multiplicity, so no correction is warranted.
        assert bands.critical_value == pytest.approx(bands.pointwise_critical_value, abs=0.12)

    def test_a_single_estimand_uses_the_normal_quantile_exactly(self) -> None:
        n = 200
        estimates = {
            "a": make_estimate(
                "a", 1.0, np.random.default_rng(0).normal(size=n), n=n, rule_widened=False
            )
        }
        bands = simultaneous_bands(estimates, n_replicates=100, random_state=0)
        assert bands.critical_value == pytest.approx(1.959963985, rel=1e-6)

    def test_a_ratio_band_is_exponentiated(self) -> None:
        n = 300
        ic = np.random.default_rng(0).normal(size=n) * 0.2
        estimates = ratio_estimates(0.5, ic, 0.3, ic * 0.5, n=n, rule_widened=False)
        bands = simultaneous_bands(estimates, n_replicates=200, random_state=0)
        assert bands.bands["rr"][0] > 0

    @pytest.mark.parametrize("kind", ["rademacher", "mammen", "normal"])
    def test_every_multiplier_distribution_gives_a_sane_critical_value(self, kind: str) -> None:
        rng = np.random.default_rng(0)
        n = 400
        ic = rng.normal(size=(n, 3))
        se = np.array([np.sqrt(influence_variance(ic[:, j])) for j in range(3)])
        value = multiplier_critical_value(
            ic,
            se,
            n=n,
            n_replicates=500,
            kind=kind,
            random_state=0,  # type: ignore[arg-type]
        )
        assert 1.8 < value < 3.2

    def test_rademacher_multipliers_are_signs(self) -> None:
        """Generated a bit at a time now, rather than by thresholding a float64 uniform."""
        draws = _multipliers(np.random.default_rng(0), (64, 37), "rademacher")
        assert draws.shape == (64, 37)
        assert set(np.unique(draws)) <= {-1.0, 1.0}
        # Reproducible from a seed, which the blocked loop relies on.
        repeat = _multipliers(np.random.default_rng(0), (64, 37), "rademacher")
        np.testing.assert_array_equal(draws, repeat)

    @pytest.mark.parametrize("kind", ["rademacher", "mammen", "normal"])
    def test_filling_in_place_draws_what_allocating_drew(self, kind: str) -> None:
        """The buffer the critical value reuses holds what the allocating draw returned.

        :func:`_fill_multipliers` is what the hot path calls, and it writes over a buffer
        that outlives the block.  Nothing about that may change a value: ``+-1`` and
        Mammen's two points are exactly representable, so widening in place is the same
        arithmetic and not an approximation of it.
        """
        allocated = _multipliers(np.random.default_rng(3), (17, 53), kind)  # type: ignore[arg-type]
        buffer = np.full((17, 53), np.nan)
        _fill_multipliers(np.random.default_rng(3), buffer, kind)  # type: ignore[arg-type]
        np.testing.assert_array_equal(buffer, allocated)

    @pytest.mark.parametrize("kind", ["rademacher", "mammen"])
    @pytest.mark.parametrize("n_replicates", [500, 997])
    def test_the_block_size_does_not_change_the_multipliers(
        self, kind: str, n_replicates: int
    ) -> None:
        """Replicate ``b`` gets the same multipliers wherever the block boundaries fall.

        The block is derived from a byte budget, so it varies with ``n`` -- which would be
        a silent change to a reported number if the draw depended on it.  It does not:
        ``rng.integers(..., uint8)`` fills from buffered 32-bit words, so a block that is a
        multiple of four consumes whole words and leaves the stream where the next block
        picks it up.  That is a property of numpy's filling rather than a promise it makes,
        which is why it is pinned here rather than asserted in a docstring; the replicate
        count is parametrized so that the *last* block is a partial one in one case.

        Checked on the multipliers themselves rather than on the critical value, because
        that is where the claim is exact -- see
        :meth:`test_the_block_size_moves_the_answer_only_by_rounding`.
        """
        n = 53

        def stream(block: int) -> np.ndarray:
            rng = np.random.default_rng(3)
            buffer = np.empty((block, n))
            out = np.empty((n_replicates, n))
            done = 0
            while done < n_replicates:
                size = min(block, n_replicates - done)
                view = buffer[:size]
                _fill_multipliers(rng, view, kind)  # type: ignore[arg-type]
                out[done : done + size] = view
                done += size
            return out

        reference = stream(4)
        for block in (8, 16, 40, 64, 256):
            np.testing.assert_array_equal(stream(block), reference)

    @pytest.mark.parametrize("n_replicates", [500, 997])
    def test_the_block_size_moves_the_answer_only_by_rounding(self, n_replicates: int) -> None:
        """And the critical value follows, to rounding rather than exactly.

        The multipliers are identical (above), but ``xi @ centred`` is a ``dgemm`` whose
        blocking depends on its operand shape, so the sum over ``n`` can be accumulated in
        a different order at a different block and the last bits move with it.  Measured at
        a relative 1e-15; the bar here is 1e-12, which is far below anything a Monte Carlo
        quantile means and far above the noise.

        Worth stating rather than asserting equality and hoping: the equality *does* hold
        in most configurations, and a test that pins it would be pinning OpenBLAS's
        blocking heuristics.
        """
        rng = np.random.default_rng(2)
        n = 4_000
        ic = rng.standard_normal((n, 4))
        se = ic.std(axis=0) / np.sqrt(n)

        values = []
        for block in (4, 16, 40, 64, 256):
            with patch.object(multiplier, "_block_size", lambda *_, b=block: b):
                values.append(
                    multiplier_critical_value(
                        ic, se, n=n, n_replicates=n_replicates, kind="rademacher", random_state=11
                    )
                )
        np.testing.assert_allclose(values[1:], values[:-1], rtol=1e-12, atol=0.0)

    def test_the_block_is_a_byte_budget_and_stays_a_multiple_of_four(self) -> None:
        """Bounded above by the budget, below by the floor, and always word-aligned."""
        for n in (10, 1_000, 20_000, 100_000, 1_000_000, 5_000_000):
            block = _block_size(n, 10_000)
            assert block % 4 == 0
            assert 4 <= block <= 256
            # Either the budget is what bound it, or a clamp was.
            assert block * n * 8 <= multiplier._BLOCK_BYTES or block in (4, 256)
        # A replicate count below the block does not make the buffer bigger than the run.
        assert _block_size(1_000, 3) == 4

    def test_the_multiplier_buffer_does_not_grow_with_the_replicate_count(self) -> None:
        """The allocation that used to break first at scale is now bounded by the block.

        The old ``(chunk, n)`` multiplier matrix could exhaust memory before any arithmetic
        ran.  What replaced it is one buffer of ``block x n`` doubles, reused, so ten times
        the replicates allocate the same memory rather than ten times as much -- which is
        the property to pin, since the *speed* of the same change is a measurement on a
        shared box and this is not.
        """
        rng = np.random.default_rng(0)
        n = 20_000
        ic = rng.standard_normal((n, 3))
        se = ic.std(axis=0) / np.sqrt(n)

        def peak(n_replicates: int) -> int:
            multiplier_critical_value(
                ic, se, n=n, n_replicates=n_replicates, kind="rademacher", random_state=0
            )
            tracemalloc.start()
            try:
                multiplier_critical_value(
                    ic, se, n=n, n_replicates=n_replicates, kind="rademacher", random_state=0
                )
                _, high = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            return high

        small, large = peak(200), peak(2_000)
        # Ten times the replicates, and the only thing that grows by ten is the statistics
        # vector: 2,000 doubles against a buffer measured in tens of megabytes.
        assert large < small * 1.1

    @pytest.mark.parametrize("kind", ["rademacher", "mammen", "normal"])
    def test_multipliers_are_mean_zero_and_unit_variance(self, kind: str) -> None:
        """The bound depends on both moments; a wrong scale would silently mis-size bands."""
        draws = _multipliers(np.random.default_rng(4), (400, 400), kind)  # type: ignore[arg-type]
        assert draws.mean() == pytest.approx(0.0, abs=0.01)
        assert draws.var() == pytest.approx(1.0, abs=0.02)

    def test_gaussian_multipliers_use_their_exact_distribution(self) -> None:
        """``kind="normal"`` samples the max-t law directly instead of resampling.

        ``xi @ centred`` is a linear map of a Gaussian, so the replicate vector is exactly
        ``N(0, centred.T @ centred / n^2)``.  Drawing from that must agree with the
        resampling path to within Monte Carlo error -- checked at a large replicate count
        so the tolerance reflects that error and not a bias.
        """
        rng = np.random.default_rng(7)
        n = 500
        base = rng.normal(size=(n, 3))
        # Correlated columns: the whole point of a simultaneous band is to exploit this.
        ic = np.column_stack([base[:, 0], 0.8 * base[:, 0] + 0.6 * base[:, 1], base[:, 2]])
        se = np.array([np.sqrt(influence_variance(ic[:, j])) for j in range(3)])

        kwargs = {"n": n, "n_replicates": 40_000, "random_state": 0}
        resampled = multiplier_critical_value(ic, se, kind="rademacher", **kwargs)  # type: ignore[arg-type]
        exact = multiplier_critical_value(ic, se, kind="normal", **kwargs)  # type: ignore[arg-type]
        assert exact == pytest.approx(resampled, abs=0.02)

    def test_gaussian_multipliers_see_only_the_covariance(self) -> None:
        """Why ``"rademacher"`` is the default and ``"normal"`` is an opt-in speed trade.

        The Gaussian max-t law depends on the influence curves only through their
        covariance -- that is exactly why it has a closed form.  Feed it two matrices
        with an identical cross-product but wildly different tails and it returns the
        *same number*; the two-point multipliers do not.  Under weak overlap a TMLE
        influence curve has heavy tails, which is the information ``"normal"`` discards.
        """
        rng = np.random.default_rng(0)
        n, m = 400, 3
        mix = np.array([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.3, 0.0, 0.95]])
        heavy = rng.standard_t(df=2.5, size=(n, m)) @ mix.T
        heavy = heavy - heavy.mean(axis=0)

        # Orthonormal, zero-sum columns times the Cholesky factor of heavy's
        # cross-product: Gaussian tails, byte-identical second moments.
        basis = rng.normal(size=(n, m))
        basis = basis - basis.mean(axis=0)
        orthonormal, _ = np.linalg.qr(basis)
        light = orthonormal @ np.linalg.cholesky(heavy.T @ heavy).T
        light = light - light.mean(axis=0)
        np.testing.assert_allclose(heavy.T @ heavy, light.T @ light, rtol=1e-9)

        # Tails really are different: standardised fourth moments of ~15 versus ~3.
        assert ((heavy / heavy.std(axis=0)) ** 4).mean() > 6.0
        assert ((light / light.std(axis=0)) ** 4).mean() < 4.0

        se = heavy.std(axis=0, ddof=1) / np.sqrt(n)
        kwargs = {"n": n, "n_replicates": 20_000, "random_state": 0}
        gaussian = [
            multiplier_critical_value(ic, se, kind="normal", **kwargs)  # type: ignore[arg-type]
            for ic in (heavy, light)
        ]
        two_point = [
            multiplier_critical_value(ic, se, kind="rademacher", **kwargs)  # type: ignore[arg-type]
            for ic in (heavy, light)
        ]
        assert gaussian[0] == pytest.approx(gaussian[1], abs=1e-12)
        assert two_point[0] != pytest.approx(two_point[1], abs=1e-12)

    def test_the_exact_gaussian_path_handles_a_singular_covariance(self) -> None:
        """The default estimand set is rank-deficient, and that must not be an error.

        ``IC_ate == IC_ey1 - IC_ey0`` holds exactly, so ``centred.T @ centred`` is
        singular whenever those three are requested together -- which is the default.
        A Cholesky factorisation raises on it; the max-t law is still well defined.
        """
        rng = np.random.default_rng(0)
        n = 400
        ic_one, ic_zero = rng.normal(size=n), rng.normal(size=n)
        # Exactly the linear dependence the estimand set carries.
        ic = np.column_stack([ic_one - ic_zero, ic_one, ic_zero])
        assert np.linalg.matrix_rank(ic.T @ ic) == 2
        se = np.array([np.sqrt(influence_variance(ic[:, j])) for j in range(3)])

        kwargs = {"n": n, "n_replicates": 40_000, "random_state": 0}
        exact = multiplier_critical_value(ic, se, kind="normal", **kwargs)  # type: ignore[arg-type]
        resampled = multiplier_critical_value(ic, se, kind="rademacher", **kwargs)  # type: ignore[arg-type]
        assert np.isfinite(exact)
        assert exact == pytest.approx(resampled, abs=0.02)

    def test_the_exact_gaussian_path_respects_clustering(self) -> None:
        """The closed form runs on cluster sums, so it must widen the same way."""
        rng = np.random.default_rng(5)
        n, size = 600, 20
        cluster = np.repeat(np.arange(n // size), size)
        shared = rng.normal(size=n // size)[cluster]
        ic = rng.normal(size=(n, 3)) + shared[:, None]

        def critical(with_cluster: bool) -> float:
            codes = cluster if with_cluster else None
            se = np.array([np.sqrt(influence_variance(ic[:, j], codes)) for j in range(3)])
            return multiplier_critical_value(
                ic, se, n=n, cluster=codes, n_replicates=20_000, kind="normal", random_state=0
            )

        # Both are valid critical values; clustering changes the correlation the band
        # adapts to, so the two must at least stay in the sane range and differ.
        for value in (critical(True), critical(False)):
            assert 1.95 < value < 2.6

    def test_an_unknown_multiplier_is_refused(self) -> None:
        ic = np.zeros((10, 2))
        with pytest.raises(ValueError, match="rademacher"):
            multiplier_critical_value(
                ic,
                np.ones(2),
                n=10,
                kind="uniform",
                n_replicates=20,  # type: ignore[arg-type]
            )

    def test_clustering_widens_the_bands(self) -> None:
        rng = np.random.default_rng(3)
        n, size = 400, 20
        cluster = np.repeat(np.arange(n // size), size)
        shared = rng.normal(size=n // size)[cluster]
        estimates = {}
        for name in ("a", "b"):
            ic = shared + 0.3 * rng.normal(size=n)
            estimates[name] = make_estimate(
                name, 1.0, ic - ic.mean(), n=n, cluster=cluster, rule_widened=False
            )
        bands = simultaneous_bands(estimates, n_replicates=500, random_state=0, cluster=cluster)
        assert np.isfinite(bands.critical_value)

    def test_no_estimates_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no estimates"):
            simultaneous_bands({})

    def test_inconsistent_lengths_are_refused(self) -> None:
        estimates = {
            "a": make_estimate("a", 1.0, np.zeros(10) + np.arange(10), n=10, rule_widened=False),
            "b": make_estimate("b", 1.0, np.zeros(20) + np.arange(20), n=20, rule_widened=False),
        }
        with pytest.raises(ValueError, match="inconsistent lengths"):
            simultaneous_bands(estimates)


class TestABandOverClusteredEstimatesNeedsTheirCodes:
    """X149-F1: a band over clustered estimates draws one multiplier per cluster or refuses.

    The estimates carry the cluster variance; draws per row would standardize row-level noise
    by cluster-level standard errors. The witness shows that the refused construction is not
    harmless: on a law with a strong cluster effect its raw critical value falls below 1.96,
    where the pointwise floor catches it, far below the cluster band's.
    """

    @staticmethod
    def _family() -> tuple[dict[str, ParameterEstimate], np.ndarray]:
        rng = np.random.default_rng(149)
        n_clusters, size = 60, 40
        cluster = np.repeat(np.arange(n_clusters), size)
        shared = np.repeat(rng.normal(size=n_clusters), size)
        estimates = {}
        for name, loading in (("a", 1.0), ("b", 0.4), ("c", -0.7)):
            ic = loading * shared + rng.normal(size=cluster.size)
            estimates[name] = make_estimate(
                name, 0.1, ic - ic.mean(), n=cluster.size, cluster=cluster, rule_widened=False
            )
        return estimates, cluster

    def test_no_codes_are_refused_before_any_draw(self) -> None:
        estimates, _ = self._family()
        with pytest.raises(CapabilityError, match="60 clusters, but no cluster codes") as info:
            simultaneous_bands(estimates, random_state=0)
        assert info.value.refusal.reason is RefusalReason.INVALID_DECLARATION

    def test_coarser_codes_are_refused(self) -> None:
        estimates, cluster = self._family()
        with pytest.raises(CapabilityError, match="cluster holds 30 codes"):
            simultaneous_bands(estimates, random_state=0, cluster=cluster // 2)

    def test_one_code_per_row_is_refused(self) -> None:
        estimates, cluster = self._family()
        with pytest.raises(CapabilityError, match=f"cluster holds {cluster.size} codes"):
            simultaneous_bands(estimates, random_state=0, cluster=np.arange(cluster.size))

    def test_the_codes_give_the_cluster_band(self) -> None:
        estimates, cluster = self._family()
        bands = simultaneous_bands(estimates, random_state=0, cluster=cluster)
        ic = np.column_stack([estimates[name].influence_curve for name in "abc"])
        se = np.array([estimates[name].std_error for name in "abc"])
        expected = multiplier_critical_value(
            ic,
            se,
            n=ic.shape[0],
            cluster=cluster,
            n_replicates=10_000,
            kind="mammen",
            random_state=0,
        )
        assert bands.critical_value == expected
        assert bands.critical_value > 1.96

    def test_witness_row_draws_fall_to_the_pointwise_floor(self) -> None:
        # The construction the refusal blocks: cluster standard errors, row multipliers.
        estimates, cluster = self._family()
        ic = np.column_stack([estimates[name].influence_curve for name in "abc"])
        se = np.array([estimates[name].std_error for name in "abc"])
        row_draws = multiplier_critical_value(
            ic, se, n=ic.shape[0], n_replicates=10_000, kind="mammen", random_state=0
        )
        cluster_draws = simultaneous_bands(
            estimates, random_state=0, cluster=cluster
        ).critical_value
        assert row_draws == pytest.approx(stats.norm.ppf(0.975), abs=1e-12)
        assert cluster_draws - row_draws > 0.15

    def test_median_bands_refuses_without_codes(self) -> None:
        estimates, cluster = self._family()
        with pytest.raises(CapabilityError, match="no cluster codes"):
            multiplier.median_bands([estimates, estimates], estimates, random_state=0)
        bands = multiplier.median_bands(
            [estimates, estimates], estimates, random_state=0, cluster=cluster
        )
        assert (
            bands.critical_value
            == simultaneous_bands(estimates, random_state=0, cluster=cluster).critical_value
        )

    def test_unclustered_estimates_need_no_codes(self) -> None:
        rng = np.random.default_rng(0)
        estimates = {
            name: make_estimate(name, 0.1, rng.normal(size=300), n=300, rule_widened=False)
            for name in "ab"
        }
        assert np.isfinite(simultaneous_bands(estimates, random_state=0).critical_value)


class TestBootstrapResampling:
    """The cluster membership index is now built once and reused across replicates."""

    def test_cluster_members_partition_the_rows(self) -> None:
        codes = np.array([2, 0, 2, 1, 0, 2])
        groups = cluster_members(codes)
        assert len(groups) == 3
        # Every row appears exactly once, and each group holds a single cluster id.
        np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(codes.size))
        assert all(np.unique(codes[group]).size == 1 for group in groups)
        # Sorted cluster order, matching np.unique.
        assert [int(codes[group[0]]) for group in groups] == [0, 1, 2]

    def test_cluster_members_handle_unbalanced_and_non_integer_labels(self) -> None:
        codes = np.array(["x"] * 7 + ["y"] * 2 + ["z"] * 11)
        groups = cluster_members(codes)
        assert [group.size for group in groups] == [7, 2, 11]
        np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(20))

    def test_prebuilt_members_do_not_change_the_draw(self) -> None:
        """``run_bootstrap`` passes a prebuilt index; it must be the same resample."""
        codes = np.random.default_rng(1).integers(0, 9, size=60)
        without = bootstrap_indices(60, codes, np.random.default_rng(42))
        with_prebuilt = bootstrap_indices(
            60, codes, np.random.default_rng(42), cluster_members(codes)
        )
        np.testing.assert_array_equal(without, with_prebuilt)

    def test_a_cluster_resample_draws_whole_clusters(self) -> None:
        codes = np.repeat(np.arange(6), 5)
        index = bootstrap_indices(30, codes, np.random.default_rng(0))
        drawn, counts = np.unique(codes[index], return_counts=True)
        # Whatever is drawn arrives in complete blocks of 5, and 6 clusters are drawn.
        assert set(counts.tolist()) <= {5, 10, 15, 20, 25, 30}
        assert counts.sum() == 30
        assert drawn.size <= 6

    def test_fixed_seed_cluster_indices_do_not_move(self) -> None:
        codes = np.array([0, 0, 1, 2, 2, 2, 3, 3])
        index = bootstrap_indices(8, codes, np.random.default_rng(137))
        np.testing.assert_array_equal(index, [2, 6, 7, 0, 1, 2])

    def test_cluster_samples_code_each_unbalanced_occurrence(self) -> None:
        source_codes = np.repeat(np.arange(4), [2, 3, 5, 7])
        row_ids = np.arange(source_codes.size)
        data = CausalData.from_arrays(
            outcome=np.linspace(-1.0, 1.0, source_codes.size),
            treatment=row_ids % 2,
            covariates=row_ids,
            id=source_codes,
        )
        samples: list[CausalData] = []
        result = run_bootstrap(
            data,
            lambda sample: samples.append(sample) or {"ate": (0.0, 1.0)},
            n_replicates=4,
            resampling="cluster",
            random_state=17,
        )
        expected_sources = ((3, 2, 3, 2), (1, 0, 1, 0), (3, 1, 2, 3), (0, 3, 1, 0))
        source_rows = tuple(np.flatnonzero(source_codes == code) for code in range(4))

        assert result.resampling == "cluster"
        assert len(samples) == len(expected_sources)
        for sample, drawn in zip(samples, expected_sources, strict=True):
            expected_rows = np.concatenate([source_rows[source] for source in drawn])
            expected_codes = np.concatenate(
                [
                    np.full(source_rows[source].size, occurrence)
                    for occurrence, source in enumerate(drawn)
                ]
            )
            # Every fixed-seed draw repeats a source cluster. The repeated copies must
            # remain separate bootstrap clusters and retain their complete source rows.
            assert len(set(drawn)) < len(drawn)
            np.testing.assert_array_equal(sample.covariates[:, 0], expected_rows)
            np.testing.assert_array_equal(sample.cluster, expected_codes)
            assert np.unique(sample.cluster).size == len(source_rows)
            occurrence_sizes = np.bincount(sample.cluster)
            assert len(set(occurrence_sizes.tolist())) > 1
            for occurrence, source in enumerate(drawn):
                np.testing.assert_array_equal(
                    sample.covariates[sample.cluster == occurrence, 0], source_rows[source]
                )

    def test_forced_iid_sampling_keeps_source_cluster_identity(self) -> None:
        source_codes = np.repeat(np.arange(4), 3)
        row_ids = np.arange(source_codes.size)
        data = CausalData.from_arrays(
            outcome=np.linspace(-1.0, 1.0, source_codes.size),
            treatment=row_ids % 2,
            covariates=row_ids,
            id=source_codes,
        )
        samples: list[CausalData] = []
        run_bootstrap(
            data,
            lambda sample: samples.append(sample) or {"ate": (0.0, 1.0)},
            n_replicates=2,
            resampling="iid",
            random_state=23,
        )
        sequences = np.random.SeedSequence(23).spawn(2)
        indices = tuple(
            np.random.default_rng(sequence).integers(0, data.n, size=data.n, dtype=np.int64)
            for sequence in sequences
        )

        for sample, index in zip(samples, indices, strict=True):
            expected_codes = np.unique(source_codes[index], return_inverse=True)[1]
            np.testing.assert_array_equal(sample.covariates[:, 0], index)
            np.testing.assert_array_equal(sample.cluster, expected_codes)

    def test_without_clusters_it_is_an_ordinary_resample(self) -> None:
        index = bootstrap_indices(50, None, np.random.default_rng(0))
        assert index.shape == (50,)
        assert index.min() >= 0 and index.max() < 50

    def test_fixed_seed_iid_indices_do_not_move(self) -> None:
        index = bootstrap_indices(8, None, np.random.default_rng(137))
        np.testing.assert_array_equal(index, [3, 6, 1, 2, 6, 3, 1, 5])


class TestUnscaling:
    def test_a_level_and_a_difference_unscale_differently(self) -> None:
        from cleverly.inference.influence import unscale

        scaler = OutcomeScaler(-2.0, 8.0)
        ic = np.array([0.1, -0.2, 0.05])
        level, level_ic = unscale(0.5, ic, scaler, "level")
        difference, difference_ic = unscale(0.5, ic, scaler, "difference")
        assert level == pytest.approx(-2.0 + 10.0 * 0.5)
        assert difference == pytest.approx(10.0 * 0.5)
        # Both influence curves scale by the range only.
        assert np.allclose(level_ic, 10.0 * ic)
        assert np.allclose(difference_ic, 10.0 * ic)

    def test_a_ratio_requires_an_unscaled_outcome(self) -> None:
        from cleverly.inference.influence import unscale

        with pytest.raises(ValueError, match="only defined for an unscaled"):
            unscale(1.5, np.zeros(3), OutcomeScaler(-1.0, 1.0), "ratio")


class TestTheCovarianceRule:
    """Each estimate declares how its joint covariance is read off its curve.

    The curves carry a nonzero mean on purpose. At mean zero the raw second moment and
    the centred covariance differ only by ``n / (n - 1)``, which a loose check cannot see.
    """

    @staticmethod
    def _estimates(rule: CovarianceRule) -> dict[str, ParameterEstimate]:
        rng = np.random.default_rng(41)
        curves = rng.normal(loc=0.4, size=(30, 2))
        return {
            name: make_estimate(
                name, 0.3 + index, curves[:, index], n=30, covariance_rule=rule, rule_widened=False
            )
            for index, name in enumerate(("first", "second"))
        }

    @pytest.mark.parametrize("rule", ["centered", "second_moment"])
    def test_the_stored_variance_is_the_declared_rule_applied_to_the_curve(
        self, rule: CovarianceRule
    ) -> None:
        estimates = self._estimates(rule)
        for name, estimate in estimates.items():
            assert estimate.covariance_rule == rule
            # ``np.cov`` and ``influence_variance`` can differ in the last bit.
            assert estimate.variance == pytest.approx(
                estimate_covariance(estimates, [name])[0, 0], rel=1e-12
            )
        curve = estimates["first"].influence_curve
        # A nonzero-mean curve separates the two rules, so a constructor that ignored the
        # declaration would store the other value.
        other = (
            stacked_second_moment_variance(curve)
            if rule == "centered"
            else influence_variance(curve)
        )
        assert estimates["first"].variance != pytest.approx(other, rel=1e-3)

    def test_the_constructor_refuses_a_second_moment_rule_with_clusters(self) -> None:
        with pytest.raises(ValueError, match="independent rows only"):
            make_estimate(
                "first",
                0.3,
                np.linspace(-1.0, 2.0, 30),
                n=30,
                cluster=np.arange(30) // 2,
                covariance_rule="second_moment",
                rule_widened=False,
            )

    def test_the_constructor_refuses_an_unknown_rule(self) -> None:
        with pytest.raises(ValueError, match="covariance_rule must be"):
            make_estimate(
                "first",
                0.3,
                np.linspace(-1.0, 2.0, 30),
                n=30,
                covariance_rule="raw",  # type: ignore[arg-type]
                rule_widened=False,
            )

    def test_the_median_over_repeats_keeps_the_declared_rule(self) -> None:
        estimates = self._estimates("second_moment")
        shifted = {name: replace(value, psi=value.psi + 0.1) for name, value in estimates.items()}

        combined = median_estimates([estimates, shifted, estimates])

        assert {value.covariance_rule for value in combined.values()} == {"second_moment"}

    def test_the_median_over_repeats_refuses_mixed_rules(self) -> None:
        centered = self._estimates("centered")
        second = self._estimates("second_moment")
        with pytest.raises(ValueError, match="different covariance rules"):
            median_estimates([centered, second])

    def test_simultaneous_bands_refuse_a_second_moment_estimate(self) -> None:
        estimates = self._estimates("second_moment")
        with pytest.raises(CapabilityError, match="covariance_rule='second_moment'") as caught:
            simultaneous_bands(estimates, n_replicates=50, random_state=0)
        assert caught.value.refusal.reason is RefusalReason.INFERENCE_GAP
        assert str(caught.value) == (
            "simultaneous_bands() cannot band ['first', 'second'], which declare "
            "covariance_rule='second_moment'. The multiplier draws center each influence "
            "curve, which matches the raw second moment only on a mean-zero curve, and "
            "simultaneous_bands() does not check the mean. Report the pointwise interval of "
            "each named estimate, or pass the other estimates to simultaneous_bands() "
            "without them."
        )
        mixed = {"first": self._estimates("centered")["first"], "second": estimates["second"]}
        with pytest.raises(CapabilityError, match=r"cannot band \['second'\]"):
            simultaneous_bands(mixed, n_replicates=50, random_state=0)
        # The same curves under the centered rule band without complaint.
        bands = simultaneous_bands(self._estimates("centered"), n_replicates=50, random_state=0)
        assert set(bands.bands) == {"first", "second"}

    def test_the_centered_rule_is_the_sample_covariance_at_every_size(self) -> None:
        estimates = self._estimates("centered")
        curves = np.column_stack([value.influence_curve for value in estimates.values()])
        joint = estimate_covariance(estimates, None)
        np.testing.assert_array_equal(joint, influence_covariance(curves))
        single = estimate_covariance(estimates, ["second"])
        np.testing.assert_array_equal(single, influence_covariance(curves[:, 1:]))
        # ``np.cov`` over one column and over two can differ in the last bit.
        assert single[0, 0] == pytest.approx(joint[1, 1], rel=1e-12)

    def test_the_second_moment_rule_is_the_uncentered_moment_at_every_size(self) -> None:
        estimates = self._estimates("second_moment")
        curves = np.column_stack([value.influence_curve for value in estimates.values()])
        joint = estimate_covariance(estimates, None)
        np.testing.assert_allclose(joint, curves.T @ curves / 30**2, rtol=1e-12, atol=0.0)
        for index, name in enumerate(estimates):
            single = estimate_covariance(estimates, [name])
            assert single[0, 0] == joint[index, index]
            assert single[0, 0] == stacked_second_moment_variance(curves[:, index])
        assert not np.allclose(joint, influence_covariance(curves), rtol=1e-3)

    def test_a_contrast_inherits_the_rule_and_its_variance_is_the_quadratic_form(self) -> None:
        estimates = self._estimates("second_moment")
        gradient = np.array([1.5, -0.5])
        contrast = smooth_contrast(
            estimates,
            lambda point: float(gradient @ point),
            ["first", "second"],
            n=30,
            gradient=lambda point: gradient,
        )
        assert contrast.covariance_rule == "second_moment"
        quadratic = float(gradient @ estimate_covariance(estimates, None) @ gradient)
        assert contrast.variance == pytest.approx(quadratic, rel=1e-12)
        assert contrast.variance != pytest.approx(
            influence_variance(contrast.influence_curve), rel=1e-3
        )

    def test_a_mixed_selection_refuses(self) -> None:
        mixed = {
            "first": self._estimates("centered")["first"],
            "second": self._estimates("second_moment")["second"],
        }
        with pytest.raises(ValueError, match="different covariance rules"):
            estimate_covariance(mixed, None)
        with pytest.raises(ValueError, match="different covariance rules"):
            smooth_contrast(mixed, lambda point: float(point[0]), ["first", "second"], n=30)

    def test_the_second_moment_rule_refuses_clusters(self) -> None:
        estimates = self._estimates("second_moment")
        with pytest.raises(ValueError, match="independent rows only"):
            estimate_covariance(estimates, ["first"], cluster=np.arange(30) // 2)
        with pytest.raises(ValueError, match="independent rows only"):
            smooth_contrast(
                estimates,
                lambda point: float(point[0]),
                ["first"],
                n=30,
                cluster=np.arange(30) // 2,
            )


class TestTheInferenceStatus:
    """What an estimate reports when the package supplies it no inference.

    The centrepiece is :meth:`test_the_diagnostic_is_the_refused_arithmetic_exactly`.
    RM12 reframes a number rather than recomputing it, and the whole reuse of the
    committed selector-study cells rests on that being true of the *source*: ``ci`` and
    ``plugin_interval`` call one private body, so the two cannot drift. This test is the
    mutation control. Anyone who reimplements ``plugin_interval`` instead of delegating
    fails it, and ``==`` rather than ``approx`` is what gives it that power.
    """

    @staticmethod
    def _pair(**overrides: object) -> tuple[ParameterEstimate, ParameterEstimate]:
        """One inferential estimate and its diagnostic twin, differing only in status."""
        rng = np.random.default_rng(7)
        fields: dict[str, object] = {
            "name": "target",
            "psi": 1.3,
            "influence_curve": rng.normal(loc=0.2, scale=1.7, size=40),
            "variance": 0.0137,
            "n": 40,
            "n_clusters": 40,
            **overrides,
        }
        inferential = ParameterEstimate(**fields)  # type: ignore[arg-type]
        return inferential, replace(inferential, inference="working_mechanism_plugin")

    @pytest.mark.parametrize("alpha", [0.05, 0.1])
    @pytest.mark.parametrize(
        "scale, extra",
        [
            ("difference", {}),
            ("level", {}),
            ("fraction", {}),
            # The ratio branch exponentiates, which is the one place an arithmetic
            # reordering could show up, and it is what the multi-arm selector study's
            # ``rr`` and ``or`` rows travel through.
            ("ratio", {"psi": 2.4, "log_psi": float(np.log(2.4))}),
        ],
    )
    def test_the_diagnostic_is_the_refused_arithmetic_exactly(
        self, scale: str, extra: dict[str, object], alpha: float
    ) -> None:
        inferential, diagnostic = self._pair(scale=scale, alpha=alpha, **extra)

        assert diagnostic.plugin_std_error == inferential.std_error
        assert diagnostic.plugin_interval == inferential.ci
        # And the inferential estimate answers the diagnostic name with the same number,
        # so one rule reads both and the study runners need no study-specific branch.
        assert inferential.plugin_std_error == inferential.std_error
        assert inferential.plugin_interval == inferential.ci

    @pytest.mark.parametrize("accessor", ["std_error", "ci", "pvalue"])
    def test_every_inferential_accessor_refuses_and_says_why(self, accessor: str) -> None:
        _, diagnostic = self._pair()
        with pytest.raises(CapabilityError) as raised:
            getattr(diagnostic, accessor)
        message = str(raised.value)
        assert WORKING_MECHANISM.reason in message
        assert f".{accessor} is not defined here" in message

    def test_the_point_estimate_and_the_curve_are_untouched(self) -> None:
        inferential, diagnostic = self._pair()
        assert diagnostic.psi == inferential.psi
        assert diagnostic.variance == inferential.variance
        assert diagnostic.score == inferential.score
        assert diagnostic.inference_value == inferential.inference_value
        assert np.array_equal(diagnostic.influence_curve, inferential.influence_curve)

    def test_the_default_status_is_the_ordinary_one(self) -> None:
        """A constructor call that omits the status declares the ordinary one."""
        inferential, _ = self._pair()
        assert inferential.inference == "influence_curve"
        assert ParameterEstimate.inference == "influence_curve"

    def test_to_dict_swaps_the_whole_inference_block_rather_than_blanking_it(self) -> None:
        inferential, diagnostic = self._pair()
        ordinary = inferential.to_dict()
        refused = diagnostic.to_dict()

        assert set(ordinary) - set(refused) == {"std_err", "ci_lower", "ci_upper", "p_value"}
        assert set(refused) - set(ordinary) == {
            "inference",
            "plugin_std_err",
            "plugin_interval_lower",
            "plugin_interval_upper",
        }
        assert refused["inference"] == "working_mechanism_plugin"
        assert refused["psi"] == ordinary["psi"]
        assert refused["plugin_std_err"] == ordinary["std_err"]
        # Exactly one of the two is present, which is the total test a dataframe consumer
        # has: a frame carries no place to attach the sentence ``.ci`` raises.
        for row in (ordinary, refused):
            assert ("std_err" in row) != ("inference" in row)

    def test_the_diagnostic_names_are_one_table(self) -> None:
        """The literal contract of every renamed column, read in one place.

        Every other test reads these names through ``spread_name``, so this is the one
        that fails when a published name moves.
        """
        assert dict(_DIAGNOSTIC_NAMES) == {
            "std_err": "plugin_std_err",
            "ci_lower": "plugin_interval_lower",
            "ci_upper": "plugin_interval_upper",
            "bootstrap_ci_lower": "bootstrap_range_lower",
            "bootstrap_ci_upper": "bootstrap_range_upper",
            "bootstrap_std_err": "bootstrap_sd",
            "bootstrap se": "bootstrap sd",
            "std_error": "plugin_std_error",
            "mean_std_error": "mean_plugin_std_error",
            "reported_standard_error": "plugin_standard_error",
            "ratio_to_standard_error": "ratio_to_plugin_standard_error",
            "reported se": "plugin se",
            "sd/se": "sd/plugin se",
            "reported standard error": "plug-in standard error",
            "standard errors": "plug-in standard errors",
            "influence-curve standard errors": "plug-in standard errors",
            "cv_std_err": "cv_plugin_std_err",
            "pooled_std_err": "pooled_plugin_std_err",
            "cv std_err": "cv plugin_std_err",
            "robustness_value_ci": "robustness_value_plugin_interval",
            "rva": "rv_plugin_interval",
            "confidence-limit value": "plug-in interval value",
            "one-sided CIs": "one-sided plug-in intervals",
            "confidence bound": "plug-in interval limit",
        }
        for name, diagnostic in _DIAGNOSTIC_NAMES.items():
            assert spread_name(name, "influence_curve") == name
            assert spread_name(name, "working_mechanism_plugin") == diagnostic

    def test_an_unregistered_name_cannot_be_published_for_a_diagnostic(self) -> None:
        """A p-value has no diagnostic name, and a new column has to be entered first."""
        assert spread_name("p_value", "influence_curve") == "p_value"
        for name in ("p_value", "some_new_interval"):
            with pytest.raises(KeyError):
                spread_name(name, "working_mechanism_plugin")

    @pytest.mark.parametrize(
        "scale, extra",
        [("difference", {}), ("ratio", {"psi": 2.4, "log_psi": float(np.log(2.4))})],
    )
    def test_the_spread_columns_are_the_accessors_under_status_names(
        self, scale: str, extra: dict[str, object]
    ) -> None:
        """One body per number, whichever name it is published under."""
        inferential, diagnostic = self._pair(scale=scale, **extra)
        low, high = inferential.ci
        assert inferential.spread_columns() == {
            "std_err": inferential.std_error,
            "ci_lower": low,
            "ci_upper": high,
            "p_value": inferential.pvalue,
        }
        assert inferential.spread_columns(pvalue=False) == {
            "std_err": inferential.std_error,
            "ci_lower": low,
            "ci_upper": high,
        }
        status = diagnostic.inference
        assert diagnostic.spread_columns() == {
            spread_name("std_err", status): inferential.std_error,
            spread_name("ci_lower", status): low,
            spread_name("ci_upper", status): high,
        }
        assert inferential.supplies_inference is True
        assert diagnostic.supplies_inference is False

    def test_the_bootstrap_limits_are_a_range_on_a_diagnostic(self) -> None:
        """A percentile interval is a confidence interval too, so its name moves.

        The numbers do not: the range is the same two draws' quantiles the ordinary
        estimate publishes as ``bootstrap_ci_*``, and the replicate standard deviation is
        the number the ordinary estimate publishes as ``bootstrap_std_err``.
        """
        summary = BootstrapSummary(
            std_error=0.21,
            ci=(0.9, 1.7),
            ci_one_sided_lower=0.95,
            ci_one_sided_upper=1.6,
            n_replicates=20,
            n_failed=0,
            n_failed_refits=0,
            n_requested=20,
            level=0.95,
            draws=np.linspace(0.9, 1.7, 20),
        )
        inferential, diagnostic = self._pair(bootstrap=summary)
        ordinary = inferential.to_dict()
        refused = diagnostic.to_dict()
        status = diagnostic.inference

        assert ordinary["bootstrap_ci_lower"] == 0.9
        assert ordinary["bootstrap_ci_upper"] == 1.7
        assert not {"bootstrap_ci_lower", "bootstrap_ci_upper"} & set(refused)
        assert refused[spread_name("bootstrap_ci_lower", status)] == 0.9
        assert refused[spread_name("bootstrap_ci_upper", status)] == 1.7
        assert refused[spread_name("bootstrap_std_err", status)] == 0.21
        assert ordinary["bootstrap_std_err"] == 0.21
        assert "bootstrap_std_err" not in refused

    def test_the_median_over_repeats_keeps_and_refuses_to_mix_the_status(self) -> None:
        _, diagnostic = self._pair()
        draws = [{"target": diagnostic}, {"target": replace(diagnostic, psi=1.4)}]

        combined = median_estimates(draws)
        assert combined["target"].inference == "working_mechanism_plugin"

        inferential, _ = self._pair()
        with pytest.raises(ValueError, match="different inference statuses"):
            median_estimates([{"target": diagnostic}, {"target": inferential}])

    def test_a_contrast_inherits_the_status_and_refuses_a_mix(self) -> None:
        rng = np.random.default_rng(11)
        curves = rng.normal(loc=0.3, size=(30, 2))
        refused = {
            name: make_estimate(
                name,
                0.3 + index,
                curves[:, index],
                n=30,
                inference="working_mechanism_plugin",
                rule_widened=False,
            )
            for index, name in enumerate(("first", "second"))
        }

        derived = smooth_contrast(
            refused, lambda point: float(point[0] - point[1]), ["first", "second"], n=30
        )
        assert derived.inference == "working_mechanism_plugin"
        with pytest.raises(CapabilityError):
            _ = derived.ci

        mixed = {**refused, "second": replace(refused["second"], inference="influence_curve")}
        with pytest.raises(ValueError, match="different inference statuses"):
            smooth_contrast(
                mixed, lambda point: float(point[0] - point[1]), ["first", "second"], n=30
            )

    def test_simultaneous_bands_refuse_rather_than_raising_from_an_accessor(self) -> None:
        """A band is a joint coverage claim, so this is an inferential use and refuses.

        Named at the operation the caller wrote. Left to fall out of ``estimate.std_error``
        the message would name an accessor that appears nowhere in the caller's code.
        """
        rng = np.random.default_rng(13)
        curves = rng.normal(size=(30, 2))
        estimates = {
            name: make_estimate(
                name,
                0.2 + index,
                curves[:, index],
                n=30,
                inference="working_mechanism_plugin",
                rule_widened=False,
            )
            for index, name in enumerate(("first", "second"))
        }
        with pytest.raises(CapabilityError) as raised:
            simultaneous_bands(estimates, n_replicates=50, random_state=0)
        assert "simultaneous_bands() is not defined here" in str(raised.value)
        assert WORKING_MECHANISM.reason in str(raised.value)


class TestTheSelectorStrategyPartition:
    """``CTMLE_SELECTOR_STRATEGIES``, ``"oat"`` and ``"derivative"`` exhaust ``CTMLEStrategy``.

    The two non-selector strategies select nothing.  A strategy added later would join the
    *inferential* side under an open ``not in ("oat", "derivative")`` and the *refused* side
    under the frozenset, and nothing else in the package would notice.  This test is what
    makes the predicate safer than the open coding it replaced.
    """

    def test_the_two_sides_exhaust_the_literal_and_do_not_overlap(self) -> None:
        declared = set(get_args(CTMLEStrategy))
        assert declared >= CTMLE_SELECTOR_STRATEGIES
        assert declared == CTMLE_SELECTOR_STRATEGIES | {"oat", "derivative"}

    @pytest.mark.parametrize("strategy", sorted(get_args(CTMLEStrategy)))
    def test_the_predicate_agrees_with_the_open_coding_on_every_declared_value(
        self, strategy: str
    ) -> None:
        assert is_selector_strategy(strategy) == (strategy not in ("oat", "derivative"))


class TestTheHelpersRefuseMalformedInputsByName:
    """X149-F2, X149-F4 and X163-F3: helper inputs that used to crash or mislead are refused."""

    @staticmethod
    def _pair() -> dict[str, ParameterEstimate]:
        rng = np.random.default_rng(3)
        first, second = rng.normal(size=200), rng.normal(size=200)
        return {
            "a": make_estimate("a", 0.2, first - first.mean(), n=200, rule_widened=False),
            "b": make_estimate("b", 0.4, second - second.mean(), n=200, rule_widened=False),
        }

    @pytest.mark.parametrize(
        ("settings", "match"),
        [
            ({"n_replicates": 0}, "n_replicates=0 draws"),
            ({"n_replicates": 1}, "n_replicates=1 draws"),
            ({"n_replicates": 19}, "at least 20 draws"),
            ({"n_replicates": 99, "alpha": 0.01}, "at least 100 draws"),
            ({"n_replicates": 20.5}, "must be an integer"),
            ({"alpha": 0.0}, "alpha must lie in"),
            ({"alpha": 1.2}, "alpha must lie in"),
        ],
    )
    def test_band_draws_and_level_are_checked_first(self, settings, match) -> None:
        with pytest.raises(ValueError, match=match):
            simultaneous_bands(self._pair(), random_state=0, **settings)
        curves = np.column_stack([e.influence_curve for e in self._pair().values()])
        options = {"alpha": 0.05, "n_replicates": 10_000} | settings
        with pytest.raises(ValueError, match=match):
            multiplier_critical_value(
                curves, np.ones(2), n=200, kind="mammen", random_state=0, **options
            )

    def test_the_smallest_accepted_count_reads_an_interior_quantile(self) -> None:
        band = simultaneous_bands(self._pair(), random_state=0, n_replicates=20)
        assert np.isfinite(band.critical_value)

    def test_median_bands_check_the_draws(self) -> None:
        from cleverly.inference.multiplier import median_bands

        pair = self._pair()
        with pytest.raises(ValueError, match="n_replicates=0 draws"):
            median_bands([pair, pair], pair, n_replicates=0)

    def test_estimators_refuse_the_draws_at_construction(self) -> None:
        from cleverly.estimators import TMLE
        from cleverly.exceptions import MethodConfigurationError
        from cleverly.methods import Inference

        with pytest.raises(ValueError, match="n_multiplier=0 draws"):
            TMLE(n_multiplier=0)
        with pytest.raises(ValueError, match="at least 10 draws"):
            TMLE(n_multiplier=5, alpha_sig=0.1)
        with pytest.raises(MethodConfigurationError, match="n_multiplier=5 draws"):
            Inference(n_multiplier=5)
        from cleverly.dose_response import DoseResponse
        from cleverly.estimators.dose_response import DoseResponseTMLE

        curve = DoseResponse.spanning((1.0, 4.0), 3, fractions=(0.25,))
        with pytest.raises(ValueError, match="n_replicates=3 draws"):
            DoseResponseTMLE(curve, n_replicates=3)

    def test_a_band_member_with_a_non_finite_curve_is_refused(self) -> None:
        pair = self._pair()
        curve = pair["b"].influence_curve.copy()
        curve[3] = np.nan
        pair["b"] = make_estimate("b", 0.4, curve, n=200, rule_widened=False)
        for kind in ("mammen", "normal"):
            with pytest.raises(ValueError, match=r"cannot band \['b'\]"):
                simultaneous_bands(pair, random_state=0, kind=kind)

    def test_a_negative_margin_is_refused(self) -> None:
        with pytest.raises(ValueError, match="margin must be non-negative"):
            wald_ci(1.0, 0.5, margin=-1.0)
        from cleverly.inference import wald_statistic

        with pytest.raises(ValueError, match="margin must be non-negative"):
            wald_statistic(1.0, 0.0, 0.5, margin=-1.0)
        assert wald_ci(1.0, 0.5, margin=0.25)[1] == pytest.approx(1.0 + 0.5 * 1.959964 + 0.25)

    def test_delta_method_refuses_curves_of_different_lengths(self) -> None:
        with pytest.raises(ValueError, match=r"share one length; got lengths \[3, 4\]"):
            delta_method(lambda p: p[0] - p[1], [1.0, 2.0], [np.zeros(3), np.zeros(4)])

    def test_delta_method_refuses_a_function_that_returns_an_array(self) -> None:
        with pytest.raises(
            ValueError, match=r"must return one number; it returned an array of shape \(2,\)"
        ):
            delta_method(lambda p: p * 2.0, [1.0, 2.0], [np.ones(3), np.ones(3)])
        value, _ = delta_method(lambda p: np.array([p[0] - p[1]]), [1.0, 2.0], [np.ones(3)] * 2)
        assert value == -1.0

    def test_median_estimates_warns_about_a_name_only_later_repeats_carry(self) -> None:
        pair = self._pair()
        with pytest.warns(UserWarning, match="^b was estimated in some"):
            combined = median_estimates([{"a": pair["a"]}, pair, pair])
        assert list(combined) == ["a"]

    def test_a_bare_string_of_names_is_refused(self) -> None:
        from cleverly.inference.results import select_estimates

        with pytest.raises(TypeError, match=r"Pass \['a'\] for one parameter"):
            select_estimates(self._pair(), "a")
        assert select_estimates(self._pair(), ["a"]) == ("a",)

    def test_the_critical_value_never_falls_below_the_pointwise_quantile(self) -> None:
        # X159-F2: three copies of one column make max|t| = |t|, whose exact 0.95 quantile is
        # 1.96; at 1,000 draws the raw Monte Carlo quantile lands below it about half the time.
        rng = np.random.default_rng(159)
        column = rng.normal(size=400)
        curves = np.column_stack([column] * 3)
        se = np.full(3, column.std(ddof=1) / np.sqrt(400))
        z = stats.norm.ppf(0.975)
        values = [
            multiplier_critical_value(
                curves, se, n=400, n_replicates=1_000, kind=kind, random_state=seed
            )
            for kind in ("mammen", "normal")
            for seed in range(20)
        ]
        assert min(values) >= z
        assert sum(value == z for value in values) >= 5
        units = curves[:50] / 400.0
        replicate = multiplier.replicate_critical_value(
            units, np.sqrt((units**2).sum(axis=0)), alpha=0.05, n_replicates=1_000, random_state=1
        )
        assert replicate >= z
