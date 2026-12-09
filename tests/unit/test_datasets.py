"""The synthetic processes and their reference values.

Anything that validates the estimator is only as good as the truth it compares
against, so the truth itself is tested: the quasi-Monte Carlo integration must be
deterministic, must agree with a large plain Monte Carlo draw, and must reproduce the
estimands that are known in closed form.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

from cleverly.datasets import (
    GENERATORS,
    available,
    binary_outcome_dgp,
    cde_dgp,
    clustered_dgp,
    heterogeneous_dgp,
    instrument_dgp,
    linear_dgp,
    make_biased_sample,
    make_binary_outcome,
    make_cde,
    make_clustered,
    make_instrument,
    make_linear_ate,
    make_missing_outcome,
    make_missing_outcome_binary,
    make_missing_outcome_bounded,
    make_multi_arm,
    make_nonlinear_ate,
    make_nonlinear_bounded,
    make_shift_dose,
    make_weak_overlap,
    missing_outcome_bounded_dgp,
    missing_outcome_dgp,
    multi_arm_dgp,
    navigation_data,
    nonlinear_bounded_dgp,
    nonlinear_dgp,
    nonlinear_logit,
    weak_overlap_dgp,
)
from cleverly.estimators import TMLE
from tests.conftest import FAST_KWARGS, IN_SAMPLE


class TestTruth:
    def test_a_constant_effect_makes_every_contrast_equal(self) -> None:
        truth = linear_dgp(effect=1.5).truth()
        # With a homogeneous effect the ATE, ATT and ATC coincide exactly, so this is a
        # closed-form check on the integration, not an approximation.
        assert truth["ate"] == pytest.approx(1.5, abs=1e-4)
        assert truth["att"] == pytest.approx(1.5, abs=1e-4)
        assert truth["atc"] == pytest.approx(1.5, abs=1e-4)

    def test_counterfactual_means_are_known_in_closed_form(self) -> None:
        # E[Y(a)] = 2 + 1.5a + E[linear in W] = 2 + 1.5a, since E[W] = 0.
        truth = linear_dgp(effect=1.5).truth()
        assert truth["ey0"] == pytest.approx(2.0, abs=1e-3)
        assert truth["ey1"] == pytest.approx(3.5, abs=1e-3)
        assert truth["ate"] == pytest.approx(truth["ey1"] - truth["ey0"], abs=1e-9)

    def test_heterogeneous_effects_separate_the_contrasts(self) -> None:
        truth = nonlinear_dgp().truth()
        # Treatment depends on W and the effect depends on W, so the treated and control
        # subpopulations must have different average effects.
        assert truth["att"] != pytest.approx(truth["atc"], abs=1e-3)
        assert min(truth["att"], truth["atc"]) < truth["ate"] < max(truth["att"], truth["atc"])

    def test_the_heterogeneous_process_orders_the_contrasts_in_a_known_direction(self) -> None:
        """``att > ate > atc``, in that order, by a margin no sampling error can cross.

        The check above says the three contrasts differ; it does not say which is which,
        so it passes for an estimator that conditions on the wrong arm.  Here the
        conditional effect and the propensity both increase in ``W1``, so the treated are
        drawn from the covariate values where the effect is larger and the ordering is
        fixed in advance by :math:`\\operatorname{Cov}(\\tau, g) > 0`.
        """
        truth = heterogeneous_dgp().truth()
        assert truth["att"] > truth["ate"] > truth["atc"]
        assert min(truth["att"] - truth["ate"], truth["ate"] - truth["atc"]) > 0.5
        # E[tau(W)] = 1 + slope * E[W1] = 1, in closed form.
        assert truth["ate"] == pytest.approx(1.0, abs=1e-3)

    def test_the_heterogeneous_ordering_is_produced_by_the_covariance(self) -> None:
        # Not a coincidence of the coefficients: recompute ATT and ATC from the defining
        # ratios by plain Monte Carlo and confirm they bracket the ATE the same way.
        dgp = heterogeneous_dgp()
        rng = np.random.default_rng(11)
        latent = rng.normal(size=(400_000, dgp.n_latent))
        g = dgp.propensity(latent)
        tau = dgp.outcome_mean(latent, 1.0, None) - dgp.outcome_mean(latent, 0.0, None)
        assert np.cov(tau, g)[0, 1] > 0.1
        truth = dgp.truth()
        assert truth["att"] == pytest.approx(float(np.average(tau, weights=g)), abs=0.01)
        assert truth["atc"] == pytest.approx(float(np.average(tau, weights=1.0 - g)), abs=0.01)

    def test_quasi_monte_carlo_agrees_with_plain_monte_carlo(self) -> None:
        dgp = nonlinear_dgp()
        truth = dgp.truth()
        rng = np.random.default_rng(0)
        latent = rng.normal(size=(400_000, dgp.n_latent))
        reference = dgp.sample_truth(latent)
        for key in ("ate", "att", "atc", "ey1", "ey0"):
            assert truth[key] == pytest.approx(reference[key], abs=0.01)

    def test_truth_is_deterministic(self) -> None:
        assert nonlinear_dgp().truth() == nonlinear_dgp().truth()

    def test_expectation_is_the_same_rule_the_truth_is_integrated_with(self) -> None:
        """Bit for bit, which is the whole reason the method exists rather than an approximation.

        A caller integrating a remainder term or a drift coefficient compares it against a
        ``truth()`` value, so a second quadrature -- a large random draw, or Sobol points at
        another seed -- would put a Monte Carlo error of its own between the two and leave a
        disagreement unattributable.  ``approx`` would pass against exactly that, so this
        asserts equality.
        """
        dgp = nonlinear_dgp()

        assert dgp.expectation(lambda w: dgp.outcome_mean(w, 1.0, None)) == dgp.truth()["ey1"]

    def test_expectation_refuses_an_integrand_of_the_wrong_length(self) -> None:
        """A scalar or a subsample would average to something plausible and wrong."""
        with pytest.raises(ValueError, match="one value per integration point"):
            nonlinear_dgp().expectation(lambda w: np.zeros(3))

    def test_the_grids_are_prefixes_of_one_another(self) -> None:
        """The property a convergence ladder rests on, and it is exact or it is nothing.

        Three grids that are not nested are three rules, and the movement between two of
        them is then reshuffling rather than refinement.  A caller reading a whole ladder off
        one companion by slicing prefixes gets the same integral at a coarser grid only
        because of this.
        """
        dgp = nonlinear_dgp()
        coarse, fine, whole = dgp.quadrature(2**10), dgp.quadrature(2**13), dgp.quadrature()

        assert np.array_equal(coarse, fine[: 2**10])
        assert np.array_equal(coarse, whole[: 2**10])

    def test_the_default_grid_is_the_rule_the_truth_is_integrated_with(self) -> None:
        """Bit for bit, and it is the *composition* being pinned rather than the point set.

        A remainder diagnostic integrates :math:`\\psi_0` on the companion's
        own grid so that it cancels against :math:`P_0\\hat D`'s plug-in half, and the whole
        cancellation rests on ``quadrature`` returning the points ``truth`` uses.  Those are
        two methods that could drift apart -- the reason there is one call rather than two
        literals -- so this asserts the identity rather than a tolerance.
        """
        dgp = nonlinear_dgp()

        levels = dgp.outcome_mean(dgp.quadrature(), 1.0, None)
        assert dgp.truth()["ey1"] == float(np.mean(levels))

    def test_a_grid_that_is_not_a_power_of_two_is_refused(self) -> None:
        """Nesting is only meaningful between powers of two, and so is Sobol's balance."""
        with pytest.raises(ValueError, match="positive power of two"):
            nonlinear_dgp().quadrature(1000)

    def test_the_default_scramble_is_bit_for_bit_what_it_was(self) -> None:
        """The regression pin protecting the reference study's only ``src/`` change and ``truth``.

        ``scramble=`` is additive or it is a silent change to every reference value in the
        package -- every ``truth()``, every committed drift coefficient, every fixture
        tolerance sized against ``1e-5``.  A default argument makes that true by
        construction, so what this pins is that the default *is* the constant the reference
        values were taken at rather than merely some constant.
        """
        dgp = nonlinear_dgp()

        assert np.array_equal(dgp.quadrature(2**10), dgp.quadrature(2**10, scramble=20240101))

    def test_two_scrambles_are_independent_randomisations_rather_than_two_grids(self) -> None:
        """Different points, same integral -- which is the whole of why a spread is an error.

        A second scramble is not a finer or a coarser rule and the difference between two of
        them is not a discretisation.  Both are unbiased for the same integral at the same
        point count, so they agree to the rule's own accuracy while sharing no point: that
        pairing is what makes an across-scramble spread a standard error rather than a
        comparison of two things that might be converging to different answers.
        """
        dgp = nonlinear_dgp()
        one, two = dgp.quadrature(2**13), dgp.quadrature(2**13, scramble=7)

        assert not np.array_equal(one, two)
        levels = [float(np.mean(dgp.outcome_mean(grid, 1.0, None))) for grid in (one, two)]
        assert levels[0] == pytest.approx(levels[1], abs=5e-3)

    def test_the_grids_nest_within_a_scramble_and_not_across_scrambles(self) -> None:
        """The ladder still works per scramble, which is what lets one fit carry both.

        The negative half is the point: a prefix of *another* scramble's grid is not a
        coarser version of this one, so a caller that slices a ladder out of a stack of
        scrambles has to slice within a block, and this is the property that makes a
        within-block window well defined.
        """
        dgp = nonlinear_dgp()

        assert np.array_equal(
            dgp.quadrature(2**10, scramble=7), dgp.quadrature(2**13, scramble=7)[: 2**10]
        )
        assert not np.array_equal(dgp.quadrature(2**10), dgp.quadrature(2**13, scramble=7)[: 2**10])

    def test_binary_outcome_truth_includes_marginal_ratios(self) -> None:
        truth = binary_outcome_dgp().truth()
        assert 0.0 < truth["ey0"] < truth["ey1"] < 1.0
        assert truth["rr"] == pytest.approx(truth["ey1"] / truth["ey0"])
        odds_one = truth["ey1"] / (1 - truth["ey1"])
        odds_zero = truth["ey0"] / (1 - truth["ey0"])
        assert truth["or"] == pytest.approx(odds_one / odds_zero)
        # The marginal odds ratio is attenuated relative to the conditional one (0.9 on
        # the log-odds scale in this process) -- a distinct estimand, not an error.
        assert truth["or"] < np.exp(0.9)

    def test_controlled_direct_effects_differ_across_the_intermediate(self) -> None:
        dgp = cde_dgp()
        # The process has an A-by-Z interaction of 0.6, so the CDE at z=1 exceeds the
        # CDE at z=0 by exactly that amount.
        at_zero = dgp.truth(0.0)["ate"]
        at_one = dgp.truth(1.0)["ate"]
        assert at_zero == pytest.approx(0.9, abs=1e-6)
        assert at_one == pytest.approx(1.5, abs=1e-6)
        assert at_one - at_zero == pytest.approx(0.6, abs=1e-9)

    def test_weak_overlap_pushes_propensities_into_the_tails(self) -> None:
        frame, _ = make_weak_overlap(n=4000, seed=0, strength=3.0)
        from cleverly.utils.bounds import expit

        w = frame[["W1", "W2"]].to_numpy()
        g = expit(3.0 * w[:, 0] + 2.1 * w[:, 1])
        assert np.mean((g < 0.01) | (g > 0.99)) > 0.2

    def test_the_instrument_process_separates_the_three_covariate_roles(self) -> None:
        # The process is only useful for demonstrating instrument inflation if the
        # roles really are disjoint, so check the structural functions directly rather
        # than trusting the docstring.
        dgp = instrument_dgp()
        rng = np.random.default_rng(0)
        latent = rng.normal(size=(2000, 3))

        def vary(column: int, fn) -> bool:
            moved = latent.copy()
            moved[:, column] += 1.0
            return not np.allclose(fn(latent), fn(moved))

        outcome = lambda w: dgp.outcome_mean(w, 1.0, None)  # noqa: E731
        # W1 confounds: it moves both. W2 is an instrument: treatment only. W3 is a
        # pure outcome predictor.
        assert vary(0, dgp.propensity) and vary(0, outcome)
        assert vary(1, dgp.propensity) and not vary(1, outcome)
        assert not vary(2, dgp.propensity) and vary(2, outcome)

    def test_the_instrument_effect_is_constant(self) -> None:
        truth = instrument_dgp().truth()
        assert truth["ate"] == pytest.approx(1.0, abs=1e-6)
        assert truth["att"] == pytest.approx(truth["ate"], abs=1e-6)
        assert truth["atc"] == pytest.approx(truth["ate"], abs=1e-6)

    def test_a_stronger_instrument_squeezes_the_propensity_harder(self) -> None:
        # The instrument is what causes the positivity strain, so the knob has to bite.
        rng = np.random.default_rng(1)
        latent = rng.normal(size=(20_000, 3))
        mild = instrument_dgp(instrument_strength=0.5).propensity(latent)
        severe = instrument_dgp(instrument_strength=3.0).propensity(latent)
        assert np.mean(mild < 0.05) < np.mean(severe < 0.05)

    def test_the_instrument_frame_carries_all_three_covariates(self) -> None:
        frame, truth = make_instrument(n=300, seed=0)
        assert {"Y", "A", "W1", "W2", "W3"} <= set(frame.columns)
        assert truth["ate"] == pytest.approx(1.0, abs=1e-6)

    def test_a_stronger_overlap_violation_is_worse(self) -> None:
        mild = weak_overlap_dgp(strength=1.0)
        severe = weak_overlap_dgp(strength=4.0)
        rng = np.random.default_rng(0)
        latent = rng.normal(size=(20_000, 3))
        assert np.mean(mild.propensity(latent) < 0.05) < np.mean(severe.propensity(latent) < 0.05)


class TestSampling:
    @pytest.mark.parametrize("name", sorted(GENERATORS))
    def test_every_generator_produces_a_usable_frame(self, name: str) -> None:
        frame, truth = GENERATORS[name](n=300, seed=0)
        assert len(frame) == 300
        assert {"Y", "A"} <= set(frame.columns)
        assert "ate" in truth
        assert "sample_ate" in truth

    @pytest.mark.parametrize("name", sorted(GENERATORS))
    def test_sampling_is_reproducible(self, name: str) -> None:
        first, _ = GENERATORS[name](n=200, seed=42)
        second, _ = GENERATORS[name](n=200, seed=42)
        assert first.equals(second)

    @pytest.mark.parametrize("name", sorted(GENERATORS))
    def test_different_seeds_give_different_data(self, name: str) -> None:
        first, _ = GENERATORS[name](n=200, seed=1)
        second, _ = GENERATORS[name](n=200, seed=2)
        assert not first.equals(second)

    @pytest.mark.parametrize(
        "backend,expected", [("pandas", pd.DataFrame), ("polars", pl.DataFrame)]
    )
    def test_the_requested_backend_is_produced(self, backend: str, expected: type) -> None:
        frame, _ = make_linear_ate(n=100, seed=0, backend=backend)
        assert isinstance(frame, expected)

    def test_the_sample_estimand_is_close_to_the_population_one(self) -> None:
        _, truth = make_nonlinear_ate(n=20_000, seed=0)
        assert truth["sample_ate"] == pytest.approx(truth["ate"], abs=0.05)

    def test_missing_outcomes_carry_a_delta_column(self) -> None:
        frame, _ = make_missing_outcome(n=500, seed=0)
        assert "Delta" in frame.columns
        observed = frame["Delta"].to_numpy()
        assert 0.0 < observed.mean() < 1.0
        # Y is NaN exactly where Delta is 0.
        assert np.array_equal(np.isnan(frame["Y"].to_numpy()), observed == 0.0)

    def test_strength_one_reproduces_the_original_process(self) -> None:
        # The `strength` parameter was added later; existing truths, seeds and any
        # threshold tuned against this process must be unaffected at the default.
        _, truth = make_missing_outcome(n=800, seed=17)
        assert truth["ate"] == pytest.approx(1.2, abs=1e-4)
        assert truth["att"] == pytest.approx(1.2, abs=1e-4)
        from cleverly.utils.bounds import expit

        dgp = missing_outcome_dgp()
        assert dgp.name == "missing_outcome"
        w = np.random.default_rng(0).normal(size=(200, 3))
        np.testing.assert_allclose(
            dgp.outcome_mean(w, 1.0, None),
            1.0 + 1.2 + 0.9 * w[:, 0] + 0.6 * w[:, 1] - 0.4 * w[:, 2],
        )
        np.testing.assert_allclose(
            dgp.missingness(w, 1.0), expit(1.8 - 0.8 * w[:, 0] + 0.3 * w[:, 2])
        )

    def test_raising_the_strength_sharpens_the_mechanism_and_bends_the_outcome(self) -> None:
        w = np.random.default_rng(1).normal(size=(20_000, 3))
        mild, sharp = missing_outcome_dgp(), missing_outcome_dgp(strength=2.0)
        # The mechanism reaches further towards zero, which is what puts the estimate on
        # the inverse-probability half of double robustness.
        assert np.quantile(sharp.missingness(w, 0.0), 0.01) < 0.5 * np.quantile(
            mild.missingness(w, 0.0), 0.01
        )
        # And the outcome mean is no longer a linear function of (A, W), so a GLM cannot
        # be correctly specified for it -- the point of the harder process.
        design = np.column_stack([np.ones(len(w)), w])
        for arm in (0.0, 1.0):
            target = sharp.outcome_mean(w, arm, None)
            residual = target - design @ np.linalg.lstsq(design, target, rcond=None)[0]
            assert float(np.std(residual)) > 0.1

    def test_a_binary_outcome_can_also_be_missing(self) -> None:
        frame, truth = make_missing_outcome_binary(n=1000, seed=18)
        assert "Delta" in frame.columns
        observed = frame["Delta"].to_numpy()
        assert 0.0 < observed.mean() < 1.0
        assert np.array_equal(np.isnan(frame["Y"].to_numpy()), observed == 0.0)
        assert set(np.unique(frame["Y"].to_numpy()[observed == 1.0])) <= {0.0, 1.0}
        # The combination is what gives the ratio estimands a truth under `delta=`.
        assert truth["rr"] == pytest.approx(truth["ey1"] / truth["ey0"], abs=1e-9)
        assert truth["or"] == pytest.approx(
            (truth["ey1"] / (1 - truth["ey1"])) / (truth["ey0"] / (1 - truth["ey0"])), abs=1e-9
        )

    def test_the_bounded_missing_outcome_law_keeps_the_mechanisms_on_a_known_support(
        self,
    ) -> None:
        w = np.random.default_rng(3).normal(size=(50_000, 3))
        base, bounded = missing_outcome_dgp(strength=2.0), missing_outcome_bounded_dgp()
        for arm in (0.0, 1.0):
            np.testing.assert_array_equal(bounded.missingness(w, arm), base.missingness(w, arm))
            mean = bounded.outcome_mean(w, arm, None)
            assert mean.min() > 0.06 and mean.max() < 0.94
            # The map is increasing, so the order of the base law's means survives.
            order = np.argsort(base.outcome_mean(w, arm, None))
            assert np.all(np.diff(mean[order]) >= 0.0)
        np.testing.assert_array_equal(bounded.propensity(w), base.propensity(w))
        frame, truth = make_missing_outcome_bounded(n=1000, seed=5)
        observed = frame["Y"].dropna().to_numpy()
        assert observed.min() > 0.0 and observed.max() < 1.0
        assert truth["att"] != pytest.approx(truth["atc"], abs=0.01)

    def test_the_bounded_law_separates_the_respondent_effect_from_the_ate(self) -> None:
        """Nonzero witness: complete-case standardization moves the target on this law."""
        dgp = missing_outcome_bounded_dgp()
        w = np.random.default_rng(4).normal(size=(400_000, 3))
        g = dgp.propensity(w)
        effect = dgp.outcome_mean(w, 1.0, None) - dgp.outcome_mean(w, 0.0, None)
        response = g * dgp.missingness(w, 1.0) + (1.0 - g) * dgp.missingness(w, 0.0)
        respondent_effect = float(np.average(effect, weights=response))
        assert respondent_effect - float(effect.mean()) > 0.015

    def test_the_intermediate_responds_to_treatment(self) -> None:
        frame, _ = make_cde(n=4000, seed=0)
        assert "Z" in frame.columns
        a = frame["A"].to_numpy()
        z = frame["Z"].to_numpy()
        # The process has a +1.1 coefficient on A, so Z must be commoner when treated.
        assert z[a == 1.0].mean() > z[a == 0.0].mean() + 0.1

    def test_clusters_share_a_latent_variable(self) -> None:
        frame, _ = make_clustered(n=1000, seed=0, cluster_size=10)
        assert "cluster" in frame.columns
        cluster = frame["cluster"].to_numpy()
        assert len(np.unique(cluster)) == 100
        # The shared effect is unobserved, so within-cluster outcomes correlate.
        y = frame["Y"].to_numpy()
        means = np.array([y[cluster == k].mean() for k in np.unique(cluster)])
        assert float(np.var(means)) > float(np.var(y)) / 10.0

    def test_the_declared_ate_is_the_one_the_covariates_identify(self) -> None:
        """The shared latent must not move ``A``, or ``truth`` is not what a fit estimates.

        It used to: the latent drove the propensity as well as the outcome, so the
        parameter identified from ``W1`` and ``W2`` was **1.83** against a declared truth of
        ``1.0``, and the coverage study reported exactly that bias. The gap is five orders
        of magnitude wider than the tolerance here, which is set by the Sobol rule rather
        than by anything statistical -- the ATE is now ``1 + 2.0 * E[w2]`` and the rule
        integrates ``E[w2]`` to about ``1.7e-7``.
        """
        dgp = clustered_dgp(cluster_size=10)
        assert dgp.truth()["ate"] == pytest.approx(1.0, abs=1e-5)

        frame, _ = make_clustered(n=200_000, seed=5, cluster_size=10)
        y = frame["Y"].to_numpy()
        a = frame["A"].to_numpy()
        design = np.column_stack(
            [np.ones_like(a), a, frame["W1"].to_numpy(), frame["W2"].to_numpy()]
        )
        # A working model with no A-by-latent term, which is what an analyst has: the
        # latent is not emitted, so the coefficient on A is the identified contrast.
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        assert float(coefficients[1]) == pytest.approx(1.0, abs=0.03)

    def test_the_shared_effect_actually_correlates_the_influence_curve(self) -> None:
        """The other half, and the one an identification fix can silently destroy.

        Taking the latent out of the propensity restores identification and -- on its own --
        leaves the influence curve i.i.d., because a shared *additive* residual reaches the
        curve only through ``E[H | W]``, which is zero for a correctly specified ``g``.
        The latent is an effect modifier for that reason, and this is the witness: without
        the ``a * w2`` term the design effect measured 1.00 rather than the 1.96 here.
        """
        frame, _ = make_clustered(n=20_000, seed=11, cluster_size=10)
        result = TMLE(**FAST_KWARGS, **IN_SAMPLE, estimands=("ate",)).fit(
            frame, outcome="Y", treatment="A", covariates=["W1", "W2"]
        )
        curve = np.asarray(result.single()["ate"].influence_curve)
        groups = curve.reshape(-1, 10)
        variance = float(np.var(curve, ddof=1))
        icc = (float(np.var(groups.mean(axis=1), ddof=1)) * 10 - variance) / (9 * variance)
        assert icc > 0.03

    def test_binary_outcomes_are_zero_one(self) -> None:
        frame, _ = make_binary_outcome(n=500, seed=0)
        assert set(np.unique(frame["Y"].to_numpy())) <= {0.0, 1.0}

    def test_a_tiny_cluster_size_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cluster_size must be an integer >= 2"):
            clustered_dgp(cluster_size=1).sample(100, seed=0)

    def test_the_registry_lists_every_generator(self) -> None:
        assert set(available()) == set(GENERATORS)
        assert len(available()) >= 7


class TestTheMultiArmBinomialLaw:
    r"""``family="binomial"`` on the three-armed process, and the clip it replaced.

    ``MultiArmDGP.sample`` used to ``np.clip`` the outcome mean into ``[0, 1]`` before
    drawing, while :meth:`MultiArmDGP.truth` went on integrating the *unclipped* mean.  On
    ``multi_arm_dgp()`` -- whose arm means are ``0``, ``0.6`` and ``1.44`` -- that reported
    ``ey[high] = 1.44`` as the counterfactual mean of a binary outcome, and drew the high
    arm as a constant one.  Nothing shipped reached it, which is exactly why it survived:
    a footgun with no caller has no failing test either.

    **Verified by mutation**: restoring the clip (``rng.binomial(1, np.clip(mean, 0, 1))``
    and deleting the guard call) turns :meth:`test_the_gaussian_law_declared_binomial_is_
    refused` red and leaves every other test in this file green -- including the ones about
    the gaussian law, which is the point.

    The binary law itself exists because ``rr`` and ``or``, and the E-value built on them,
    need a binomial outcome and there was no multi-arm law to ask them of.
    """

    def test_the_arm_means_are_probabilities(self) -> None:
        truth = multi_arm_dgp(family="binomial").truth()
        means = [truth[f"ey[{label}]"] for label in ("low", "medium", "high")]
        assert all(0.0 < mean < 1.0 for mean in means), means

    def test_the_middle_arm_is_still_not_halfway(self) -> None:
        """The property the gaussian law exists for, carried onto the logit scale.

        An estimator that treated the treatment as one numeric column has to be *biased*
        here rather than merely inefficient, and that needs the middle arm off centre.  The
        expit is close to linear over this range, so a step vector chosen for the gaussian
        law would have come out near halfway on the mean scale -- this asserts it did not.
        """
        truth = multi_arm_dgp(family="binomial").truth()
        low, middle, high = (truth[f"ey[{label}]"] for label in ("low", "medium", "high"))
        position = (middle - low) / (high - low)
        assert 0.2 < position < 0.4, position

    def test_the_draw_is_binary_and_the_gaussian_law_is_untouched(self) -> None:
        frame, truth = make_multi_arm(400, seed=0, family="binomial")
        assert set(np.unique(np.asarray(frame["Y"]))) == {0.0, 1.0}
        # The default is unchanged to the last digit: this added a family, not a law.
        _, gaussian = make_multi_arm(400, seed=0)
        assert gaussian["ey[high]"] == pytest.approx(1.44, abs=1e-6)
        assert truth["ey[high]"] != gaussian["ey[high]"]

    def test_the_gaussian_law_declared_binomial_is_refused(self) -> None:
        """The guard, at the configuration that used to lie.

        Refused rather than rescaled: a law on the gaussian scale is a *different law*,
        and squashing it would draw from one and report the other.
        """
        law = dataclasses.replace(multi_arm_dgp(), family="binomial")
        with pytest.raises(ValueError, match="needs an outcome_mean that is a probability"):
            law.sample(50, seed=0)

    def test_the_refusal_names_the_arm_and_the_range(self) -> None:
        law = dataclasses.replace(multi_arm_dgp(), family="binomial")
        with pytest.raises(ValueError) as raised:
            law.sample(50, seed=0)
        message = str(raised.value)
        assert "'low'" in message, message
        assert "multi_arm_dgp(family='binomial')" in message, message

    def test_the_verdict_does_not_depend_on_the_draw(self) -> None:
        """Checked on the quadrature points, not the sample.

        A law admissible at one ``n`` or seed and refused at the next would be worse than
        either verdict, because it would turn a property of the law into a flake.
        """
        law = dataclasses.replace(multi_arm_dgp(), family="binomial")
        for n, seed in ((10, 0), (10, 7), (5_000, 1)):
            with pytest.raises(ValueError):
                law.sample(n, seed=seed)

    def test_an_unknown_family_is_refused(self) -> None:
        with pytest.raises(ValueError, match="family must be"):
            multi_arm_dgp(family="poisson")


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_the_program_data_renames_the_nonlinear_draw_and_changes_nothing_else(
    backend: str,
) -> None:
    """``navigation_data`` is ``make_nonlinear_bounded`` under the program's names, row for row.

    The mapping is written out here rather than read from the module, so a swapped pair of
    covariate names fails even though the column set and every value still agree.

    The generator is the bounded one, so the program score has the known support ``(0, 1)``
    that a cross-fitted tutorial declares as its ``q_bounds``.
    """
    frame, truth = navigation_data(300, seed=21, backend=backend)
    raw, raw_truth = make_nonlinear_bounded(300, seed=21, backend=backend)
    expected = {
        "Y": "transition_score",
        "A": "transition_navigation",
        "W1": "discharge_risk",
        "W2": "prior_utilization",
        "W3": "medication_burden",
        "W4": "age",
    }
    assert type(frame) is type(raw)
    assert list(frame.columns) == list(expected.values())
    for generator_name, program_name in expected.items():
        np.testing.assert_array_equal(
            np.asarray(frame[program_name]), np.asarray(raw[generator_name])
        )
    assert truth == raw_truth


def _inverse_propensity_moment(propensity: Any, radius: float, arm: int) -> float:
    r"""``E[1 / g(W)]`` (``arm=1``) or ``E[1 / (1 - g(W))]`` (``arm=0``) over ``|W2| <= radius``.

    A deterministic product rule, so a growing integral is the integrand's tail and not a
    sampling draw. ``W1`` and ``W3`` use 40-point Gauss-Hermite nodes for the standard normal.
    ``W4`` enters the law only through ``1(W4 > 0)``, so two points of weight one half are
    exact. ``W2`` uses 400 Gauss-Legendre nodes on ``[-radius, radius]`` against the normal
    density, which keeps the window explicit: the full integral is the limit in ``radius``.
    """
    nodes, weights = np.polynomial.hermite_e.hermegauss(40)
    weights = weights / np.sqrt(2.0 * np.pi)
    unit, unit_weights = np.polynomial.legendre.leggauss(400)
    w2 = radius * unit
    w2_weights = radius * unit_weights * np.exp(-0.5 * w2**2) / np.sqrt(2.0 * np.pi)
    w1, w2_grid, w3, w4 = np.meshgrid(nodes, w2, nodes, np.array([-1.0, 1.0]), indexing="ij")
    weight = np.broadcast_to(
        weights[:, None, None, None]
        * w2_weights[None, :, None, None]
        * weights[None, None, :, None]
        * 0.5,
        w1.shape,
    ).ravel()
    grid = np.stack([w1.ravel(), w2_grid.ravel(), w3.ravel(), w4.ravel()], axis=1)
    g = np.asarray(propensity(grid), dtype=float)
    integrand = 1.0 / g if arm == 1 else 1.0 / (1.0 - g)
    return float(np.sum(weight * integrand))


class TestTheNonlinearLawIsStronglyPositive:
    r"""``nonlinear_dgp``'s propensity lies in ``[0.05, 0.95]``, so ``E[1/g]`` is finite.

    The raw logit ``0.6 W1 - 0.4 W2^2 + 0.5 W2 W3 + 0.3 1(W4 > 0)`` is unbounded below
    along ``|W2|``. With ``g = expit(logit)`` the conditional mean of ``exp(-logit)`` given
    ``W2`` grows like ``exp(0.525 W2^2)``, faster than the normal density decays, so
    ``E[1/g]``, the ATE efficiency bound, and the Riesz second moment ``nu^2`` are infinite.
    The squeeze ``0.05 + 0.90 expit(logit)`` bounds ``1/g`` by 20 pointwise.
    """

    #: Extreme covariate rows: every sign of W1 and W3, both W4 indicators, and |W2| out to
    #: 30, where the old propensity underflows to about 1e-157.
    _EXTREME = np.array(
        [
            [w1, w2, w3, w4]
            for w1 in (-10.0, 0.0, 10.0)
            for w2 in (-30.0, -10.0, -6.0, 0.0, 6.0, 10.0, 30.0)
            for w3 in (-10.0, 0.0, 10.0)
            for w4 in (-1.0, 1.0)
        ]
    )

    def test_the_propensity_lies_in_the_declared_interval_at_extreme_covariates(self) -> None:
        """The bound holds where the raw logit is largest in absolute value.

        The nonzero witness is that both endpoints are approached to within 1e-4. A tighter
        squeeze, or one bound applied on the wrong side, fails it.
        """
        for law in (nonlinear_dgp(), nonlinear_bounded_dgp()):
            g = law.propensity(self._EXTREME)
            assert float(g.min()) >= 0.05
            assert float(g.max()) <= 0.95
            assert float(g.min()) < 0.05 + 1e-4
            assert float(g.max()) > 0.95 - 1e-4

    def test_the_propensity_lies_in_the_declared_interval_on_a_large_draw(self) -> None:
        latent = np.random.default_rng(20261001).normal(size=(400_000, 4))
        g = nonlinear_dgp().propensity(latent)
        assert float(g.min()) >= 0.05
        assert float(g.max()) <= 0.95

    def test_the_inverse_propensity_moments_are_finite_and_below_twenty(self) -> None:
        """Widening the ``W2`` window from 8 to 32 must not move either moment.

        On the old law the treated-arm integral is 13.8 at ``|W2| <= 8`` and 2.7e7 at 32.
        The bound ``1/g <= 20`` makes the tail beyond 8 contribute below ``40 P(|W2| > 8)``,
        which is about 5e-14.
        """
        g = nonlinear_dgp().propensity
        for arm in (1, 0):
            near = _inverse_propensity_moment(g, 8.0, arm)
            far = _inverse_propensity_moment(g, 32.0, arm)
            assert far == pytest.approx(near, abs=1e-9)
            assert 1.0 < far < 20.0
        # nu^2 = E[1/g + 1/(1 - g)], the Riesz second moment of the ATE: 2.7526 + 2.0763.
        nu_squared = _inverse_propensity_moment(g, 32.0, 1) + _inverse_propensity_moment(g, 32.0, 0)
        assert nu_squared == pytest.approx(4.829, abs=1e-3)

    def test_only_the_assignment_contrasts_moved_with_the_propensity(self) -> None:
        """The outcome law is unchanged, so ``ey1``, ``ey0`` and ``ate`` are the old values.

        ``att`` and ``atc`` weight the conditional effect by ``g`` and ``1 - g``, so they
        are the witnesses that the propensity in the truth integral is the bounded one.
        """
        truth = nonlinear_bounded_dgp().truth()
        assert truth["ate"] == pytest.approx(0.1628580, abs=1e-7)
        assert truth["ey1"] == pytest.approx(0.5672858, abs=1e-7)
        assert truth["ey0"] == pytest.approx(0.4044277, abs=1e-7)
        assert truth["att"] == pytest.approx(0.1773, abs=1e-4)
        assert truth["atc"] == pytest.approx(0.1505, abs=1e-4)
        unbounded = nonlinear_dgp().truth()
        assert unbounded["ate"] == pytest.approx(1.7499995, abs=1e-7)

    def test_the_propensity_is_the_shipped_logit_squeezed(self) -> None:
        """The exposed predictor is the one the propensity squeezes, bit for bit."""
        latent = np.random.default_rng(7).normal(size=(10_000, 4))
        expected = 0.05 + 0.90 * (1.0 / (1.0 + np.exp(-nonlinear_logit(latent))))
        np.testing.assert_allclose(
            nonlinear_dgp().propensity(latent), expected, rtol=0.0, atol=1e-15
        )


class TestTheBetaFamily:
    r"""``DGP(family="beta")`` and :func:`make_nonlinear_bounded`.

    ``Y ~ Beta(phi * m, phi * (1 - m))`` has mean ``m`` and variance
    ``m (1 - m) / (1 + phi)``.  The truth integrates ``m`` and nothing else, so the draw is
    what has to be checked against it: a draw whose conditional mean is not ``m`` would
    leave the truth reporting a law nobody sampled.
    """

    def test_the_draw_has_the_outcome_mean_as_its_conditional_mean(self) -> None:
        """A large-``n`` moment check at a fixed seed, on the realised covariates.

        The second moment is the nonzero witness.  With the two shapes swapped the draw
        has mean ``1 - m``; the first moment then still averages near zero wherever ``m``
        sits symmetrically about one half, but ``E[(Y - m)(m - 1/2)]`` becomes
        ``-2 E[(m - 1/2)^2]``, which this law puts near ``-0.08``.
        """
        dgp = nonlinear_bounded_dgp()
        phi = 12.0
        frame, _ = dgp.sample(200_000, seed=3)
        latent = np.column_stack([frame[name].to_numpy() for name in dgp.covariate_names])
        a = frame["A"].to_numpy()
        y = frame["Y"].to_numpy()
        m = dgp._observed_mean(latent, a, None)
        standard_error = float(np.sqrt(np.mean(m * (1.0 - m) / (1.0 + phi)) / len(y)))
        assert abs(float(np.mean(y - m))) < 4.0 * standard_error
        assert abs(float(np.mean((y - m) * (m - 0.5)))) < 4.0 * standard_error
        assert float(np.mean((m - 0.5) ** 2)) > 0.02
        variance = float(np.mean((y - m) ** 2))
        assert variance == pytest.approx(float(np.mean(m * (1.0 - m))) / (1.0 + phi), rel=0.02)

    def test_the_draws_lie_inside_the_open_unit_interval(self) -> None:
        frame, _ = make_nonlinear_bounded(100_000, seed=4)
        y = frame["Y"].to_numpy()
        assert float(y.min()) > 0.0
        assert float(y.max()) < 1.0

    def test_every_mean_on_the_integration_rule_lies_in_the_documented_range(self) -> None:
        dgp = nonlinear_bounded_dgp()
        latent = dgp.quadrature()
        for a in (0.0, 1.0):
            means = dgp.outcome_mean(latent, a, None)
            assert float(means.min()) > 0.110
            assert float(means.max()) < 0.943

    def test_the_sobol_truth_agrees_with_plain_monte_carlo(self) -> None:
        dgp = nonlinear_bounded_dgp()
        truth = dgp.truth()
        latent = np.random.default_rng(0).normal(size=(400_000, dgp.n_latent))
        q1 = dgp.outcome_mean(latent, 1.0, None)
        q0 = dgp.outcome_mean(latent, 0.0, None)
        assert truth["ey1"] == pytest.approx(float(np.mean(q1)), abs=2e-3)
        assert truth["ate"] == pytest.approx(float(np.mean(q1 - q0)), abs=2e-3)
        assert truth["att"] != pytest.approx(truth["atc"], abs=1e-3)

    def test_the_truth_names_no_ratio_that_no_fit_of_the_draw_reports(self) -> None:
        """The ratio decision in ``_estimands_from``, and the fit behaviour behind it.

        A proportion resolves to ``family="gaussian"`` in a fit, and ``rr`` requires a
        binomial fit, so a truth keyed ``rr`` would name a parameter nothing estimates.
        """
        frame, truth = make_nonlinear_bounded(300, seed=0)
        assert not {"rr", "or", "sample_rr", "sample_or"} & set(truth)
        with pytest.raises(ValueError, match="require a binary outcome"):
            TMLE(**FAST_KWARGS, estimands=("rr",)).fit(
                frame, outcome="Y", treatment="A", covariates=["W1", "W2", "W3", "W4"]
            )

    def test_a_mean_outside_the_unit_interval_is_refused(self) -> None:
        law = dataclasses.replace(nonlinear_dgp(), family="beta", concentration=10.0)
        with pytest.raises(ValueError, match=r"inside the open interval \(0, 1\)") as raised:
            law.sample(50, seed=0)
        assert "A=0" in str(raised.value)

    def test_a_mean_on_the_boundary_is_refused(self) -> None:
        """The interval is open: a mean of exactly ``1`` has no beta law."""

        def outcome_mean(w: Any, a: float, z: float | None) -> Any:
            del z
            return np.where(w[:, 0] > 0.0, 1.0, 0.5) if a == 1.0 else np.full(len(w), 0.5)

        law = dataclasses.replace(
            nonlinear_bounded_dgp(), name="boundary", outcome_mean=outcome_mean
        )
        with pytest.raises(ValueError, match="at A=1 it reaches") as raised:
            law.sample(50, seed=0)
        assert "[0.5, 1]" in str(raised.value)

    def test_the_verdict_does_not_depend_on_the_draw(self) -> None:
        law = dataclasses.replace(nonlinear_dgp(), family="beta", concentration=10.0)
        for n, seed in ((10, 0), (10, 7), (5_000, 1)):
            with pytest.raises(ValueError, match="open interval"):
                law.sample(n, seed=seed)

    @pytest.mark.parametrize("concentration", [None, 0.0, -1.0, float("inf"), float("nan"), True])
    def test_an_unusable_concentration_is_refused(self, concentration: Any) -> None:
        with pytest.raises(ValueError, match="positive, finite concentration"):
            dataclasses.replace(nonlinear_bounded_dgp(), concentration=concentration)

    def test_a_concentration_on_another_family_is_refused(self) -> None:
        with pytest.raises(ValueError, match="nothing reads it for family='gaussian'"):
            dataclasses.replace(linear_dgp(), concentration=5.0)


class TestTheClusteredBinomialLaw:
    """``clustered_dgp(family="binomial")``, following ``multi_arm_dgp(family=)``."""

    def test_the_draw_is_binary_and_the_truth_holds_the_ratios(self) -> None:
        frame, truth = make_clustered(400, seed=0, family="binomial")
        assert set(np.unique(frame["Y"].to_numpy())) == {0.0, 1.0}
        assert len(np.unique(frame["cluster"].to_numpy())) == 40
        assert {"rr", "or"} <= set(truth)
        assert 0.0 < truth["ey0"] < truth["ey1"] < 1.0

    def test_the_declared_truths_are_the_registered_studys_own(self) -> None:
        """The quadrature truths the clustered evidence row publishes.

        The arm-by-latent coefficient is declared against the influence-curve design
        effect, so it is a number a later edit can move without breaking anything else
        here.  These two integrals are what a move would change, and the registered
        clustered study's committed rows carry them.
        """
        truth = clustered_dgp(10, family="binomial").truth()
        assert float(truth["ate"]) == pytest.approx(0.1040497, abs=1e-6)
        assert float(truth["rr"]) == pytest.approx(1.2512880, abs=1e-6)

    def test_the_shared_effect_correlates_outcomes_within_a_cluster(self) -> None:
        """The same law with the latent not shared is the control.

        Both draws use the same seed and the same contiguous blocks of ten rows.  Only the
        clustered one shares the third latent within a block, so only it shows a positive
        intraclass correlation.
        """

        def intraclass(y: Any, size: int = 10) -> float:
            groups = y.reshape(-1, size)
            variance = float(np.var(y, ddof=1))
            between = float(np.var(groups.mean(axis=1), ddof=1)) * size
            return (between - variance) / ((size - 1) * variance)

        law = clustered_dgp(10, family="binomial")
        clustered, _ = law.sample(20_000, seed=11)
        independent, _ = dataclasses.replace(law, cluster_size=None).sample(20_000, seed=11)
        assert intraclass(clustered["Y"].to_numpy()) > 0.05
        assert intraclass(independent["Y"].to_numpy()) < 0.02

    def test_the_shared_effect_reaches_the_influence_curve(self) -> None:
        """The witness the outcome ICC cannot supply, and the reason the ICC is not enough.

        The outcome intraclass correlation on these rows is ``0.135`` at an arm-by-latent
        coefficient of ``0.9`` and ``0.313`` at the declared ``8.0``, so it passes the rule
        above at both and says nothing about either.  What the clustered study rests on is the
        *influence curve's* correlation, which is ``0.014`` at ``0.9`` and ``0.099`` at
        ``8.0`` -- beside ``0.101`` for the Gaussian law, which the declared coefficient
        was chosen to match.  The floor sits between the two, so reverting the coefficient
        fails here.
        """
        frame, _ = make_clustered(n=20_000, seed=11, cluster_size=10, family="binomial")
        result = TMLE(**FAST_KWARGS, estimands=("ate",)).fit(
            frame, outcome="Y", treatment="A", covariates=["W1", "W2"]
        )
        curve = np.asarray(result.single()["ate"].influence_curve)
        groups = curve.reshape(-1, 10)
        variance = float(np.var(curve, ddof=1))
        icc = (float(np.var(groups.mean(axis=1), ddof=1)) * 10 - variance) / (9 * variance)
        assert icc > 0.05

    def test_the_shared_latent_stays_out_of_the_propensity(self) -> None:
        law = clustered_dgp(10, family="binomial")
        latent = law.quadrature(2**12)
        moved = latent.copy()
        moved[:, 2] += 1.0
        np.testing.assert_array_equal(law.propensity(latent), law.propensity(moved))
        assert not np.allclose(
            law.outcome_mean(latent, 1.0, None) - law.outcome_mean(latent, 0.0, None),
            law.outcome_mean(moved, 1.0, None) - law.outcome_mean(moved, 0.0, None),
        )

    def test_an_unknown_family_is_refused(self) -> None:
        with pytest.raises(ValueError, match="family must be"):
            clustered_dgp(family="beta")


#: Fingerprints of each existing law's draw, captured at base commit 0b75095 with
#: ``n=64`` (400 for the biased sample, whose frame keeps only the selected rows) and
#: ``seed=20260919``.  Numeric columns hold ``(first, last, sum of finite, count of NaN)``;
#: a string column holds the first letter of every label.  ``truth`` is the first key in
#: sorted order and its value.
_BASE_LAW_FINGERPRINTS: dict[str, dict[str, Any]] = {
    "biased_sample": {
        "rows": 171,
        "Y": (-0.20721816405848348, -0.5249555295676447, 393.72384968260076, 0),
        "A": (1.0, 0.0, 100.0, 0),
        "W1": (-0.39496352977016624, 0.8795319087042545, 74.99101420568579, 0),
        "W2": (-0.8704762306213993, -1.5700961784492875, -16.31250688219244, 0),
        "sampling_prob": (0.36459691485138934, 0.6437272948316866, 92.8036258186541, 0),
        "sampling_weight": (2.7427549692997335, 1.5534528487897457, 361.38467134506357, 0),
        "truth": ("atc", 0.7733966232599618),
    },
    "binary_outcome": {
        "rows": 64,
        "Y": (1.0, 0.0, 27.0, 0),
        "A": (0.0, 1.0, 24.0, 0),
        "W1": (-0.39496352977016624, -0.18473413023286256, -1.2901128392048022, 0),
        "W2": (-0.8704762306213993, 1.4038836273610036, 2.6557696043070003, 0),
        "W3": (-0.0709405048572203, 0.7561908692170293, -7.0616491183288606, 0),
        "truth": ("atc", 0.18414822762712732),
    },
    "cde": {
        "rows": 64,
        "Y": (0.8031698410753599, -0.7062381201990608, 122.85254052524198, 0),
        "A": (1.0, 0.0, 31.0, 0),
        "W1": (-0.39496352977016624, -0.18473413023286256, -1.2901128392048022, 0),
        "W2": (-0.8704762306213993, 1.4038836273610036, 2.6557696043070003, 0),
        "W3": (-0.0709405048572203, 0.7561908692170293, -7.0616491183288606, 0),
        "Z": (0.0, 0.0, 35.0, 0),
        "truth": ("atc", 0.8999999999999999),
    },
    "clustered": {
        "rows": 64,
        "Y": (3.300678843456933, -1.230261557490583, 95.95805928295357, 0),
        "A": (0.0, 1.0, 36.0, 0),
        "W1": (-0.39496352977016624, -0.18473413023286256, -1.2901128392048022, 0),
        "W2": (-0.8704762306213993, 1.4038836273610036, 2.6557696043070003, 0),
        "cluster": (0.0, 6.0, 174.0, 0),
        "truth": ("atc", 0.9999909338032076),
    },
    "heterogeneous": {
        "rows": 64,
        "Y": (1.2792186642733274, 4.714678252782257, 93.31460680577513, 0),
        "A": (0.0, 1.0, 34.0, 0),
        "W1": (-0.39496352977016624, 0.5181222963632465, 5.685077505546462, 0),
        "W2": (-0.8704762306213993, 1.0900449275043869, -7.923406562421488, 0),
        "truth": ("atc", 0.30870383505951265),
    },
    "instrument": {
        "rows": 64,
        "Y": (-0.00033841469840867333, 1.308302823999506, 74.92366804534366, 0),
        "A": (1.0, 1.0, 35.0, 0),
        "W1": (-0.39496352977016624, -0.18473413023286256, -1.2901128392048022, 0),
        "W2": (-0.8704762306213993, 1.4038836273610036, 2.6557696043070003, 0),
        "W3": (-0.0709405048572203, 0.7561908692170293, -7.0616491183288606, 0),
        "truth": ("atc", 1.0),
    },
    "linear_ate": {
        "rows": 64,
        "Y": (1.4694431939656984, 0.9990091427791946, 181.34342780793162, 0),
        "A": (1.0, 0.0, 36.0, 0),
        "W1": (-0.39496352977016624, -0.8732666471911562, -4.7648449284817485, 0),
        "W2": (-0.8704762306213993, 1.6387912297813598, 5.236705104917342, 0),
        "W3": (-0.0709405048572203, -0.1924254377796503, 1.0821042746943768, 0),
        "W4": (-0.593897222035972, -1.351140716157383, -10.524045352071877, 0),
        "truth": ("atc", 1.5),
    },
    "missing_outcome": {
        "rows": 64,
        "Y": (-1.2005174293804841, 1.5540444354953908, 54.190641749717784, 11),
        "A": (0.0, 1.0, 26.0, 0),
        "W1": (-0.39496352977016624, -0.18473413023286256, -1.2901128392048022, 0),
        "W2": (-0.8704762306213993, 1.4038836273610036, 2.6557696043070003, 0),
        "W3": (-0.0709405048572203, 0.7561908692170293, -7.0616491183288606, 0),
        "Delta": (1.0, 1.0, 53.0, 0),
        "truth": ("atc", 1.2000000000000004),
    },
    "missing_outcome_binary": {
        "rows": 64,
        "Y": (1.0, 0.0, 21.0, 10),
        "A": (0.0, 1.0, 24.0, 0),
        "W1": (-0.39496352977016624, -0.18473413023286256, -1.2901128392048022, 0),
        "W2": (-0.8704762306213993, 1.4038836273610036, 2.6557696043070003, 0),
        "W3": (-0.0709405048572203, 0.7561908692170293, -7.0616491183288606, 0),
        "Delta": (1.0, 1.0, 54.0, 0),
        "truth": ("atc", 0.18414822762712732),
    },
    "multi_arm": {
        "rows": 64,
        "Y": (0.38517391164318315, -0.11107671088981719, 33.65619781402709, 0),
        "A": "hmhhlmhlmhlmlmhhmmlllhhmhlhhlhhmlhllhlmhmhmlmmmhmmhmhhllhhhhlmmh",
        "W1": (-0.39496352977016624, -0.18473413023286256, -1.2901128392048022, 0),
        "W2": (-0.8704762306213993, 1.4038836273610036, 2.6557696043070003, 0),
        "W3": (-0.0709405048572203, 0.7561908692170293, -7.0616491183288606, 0),
        "truth": ("ate[low vs high]", -1.4399999999999997),
    },
    "multi_arm_binary": {
        "rows": 64,
        "Y": (0.0, 1.0, 35.0, 0),
        "A": "hmhhlmhlmhlmlmhhmmlllhhmhlhhlhhmlhllhlmhmhmlmmmhmmhmhhllhhhhlmmh",
        "W1": (-0.39496352977016624, -0.18473413023286256, -1.2901128392048022, 0),
        "W2": (-0.8704762306213993, 1.4038836273610036, 2.6557696043070003, 0),
        "W3": (-0.0709405048572203, 0.7561908692170293, -7.0616491183288606, 0),
        "truth": ("ate[low vs high]", -0.21297209783239207),
    },
    # Re-pinned when the propensity was bounded to [0.05, 0.95]: the treatment draw moved
    # one row (A sum 27 to 28), so the Y sum and the atc truth moved with it.
    "nonlinear_ate": {
        "rows": 64,
        "Y": (0.2048688473980358, 1.688310169368083, 177.7707712718119, 0),
        "A": (0.0, 0.0, 28.0, 0),
        "W1": (-0.39496352977016624, -0.8732666471911562, -4.7648449284817485, 0),
        "W2": (-0.8704762306213993, 1.6387912297813598, 5.236705104917342, 0),
        "W3": (-0.0709405048572203, -0.1924254377796503, 1.0821042746943768, 0),
        "W4": (-0.593897222035972, -1.351140716157383, -10.524045352071877, 0),
        "truth": ("atc", 1.6010963471754853),
    },
    "shift_dose": {
        "rows": 64,
        "Y": (6.100420610864968, -0.006330416434868702, 198.36622324826936, 0),
        "A": (3.5903097230947094, 0.09838030447131207, 123.02610158354929, 0),
        "W1": (-0.39496352977016624, -0.18473413023286256, -1.2901128392048022, 0),
        "W2": (-0.8704762306213993, 1.4038836273610036, 2.6557696043070003, 0),
        "W3": (-0.0709405048572203, 0.7561908692170293, -7.0616491183288606, 0),
        "truth": ("ate_policy[+0.5 vs natural course]", 0.7761697709710851),
    },
    "weak_overlap": {
        "rows": 64,
        "Y": (-0.8495324938626418, 2.485329190595401, 78.69793238514933, 0),
        "A": (1.0, 1.0, 34.0, 0),
        "W1": (-0.39496352977016624, -0.18473413023286256, -1.2901128392048022, 0),
        "W2": (-0.8704762306213993, 1.4038836273610036, 2.6557696043070003, 0),
        "W3": (-0.0709405048572203, 0.7561908692170293, -7.0616491183288606, 0),
        "truth": ("atc", 1.0),
    },
}


def _draw_existing_law(name: str) -> tuple[Any, dict[str, float]]:
    seed = 20260919
    if name == "multi_arm":
        return make_multi_arm(64, seed=seed, backend="pandas")
    if name == "multi_arm_binary":
        return make_multi_arm(64, seed=seed, backend="pandas", family="binomial")
    if name == "shift_dose":
        return make_shift_dose(64, seed=seed, backend="pandas")
    if name == "biased_sample":
        return make_biased_sample(400, seed=seed, backend="pandas")
    return GENERATORS[name](64, seed=seed, backend="pandas")


@pytest.mark.parametrize("name", sorted(_BASE_LAW_FINGERPRINTS))
def test_an_existing_law_draws_what_it_drew_before_the_beta_family(name: str) -> None:
    """Adding a family must not move the random stream of any existing family.

    The beta draw is a new branch after the gaussian and binomial ones, so an existing
    law consumes the generator exactly as before.  The tolerance only absorbs last-bit
    differences in transcendental functions across platforms.  A reordered or extra draw
    changes every value after it by far more.
    """
    expected = _BASE_LAW_FINGERPRINTS[name]
    frame, truth = _draw_existing_law(name)
    assert len(frame) == expected["rows"]
    assert list(frame.columns) == [key for key in expected if key not in {"rows", "truth"}]
    for column in frame.columns:
        values = frame[column].to_numpy()
        if isinstance(expected[column], str):
            assert "".join(str(value)[0] for value in values) == expected[column]
            continue
        values = np.asarray(values, dtype=float)
        finite = values[np.isfinite(values)]
        observed = (values[0], values[-1], float(np.sum(finite)), int(np.isnan(values).sum()))
        np.testing.assert_allclose(observed, expected[column], rtol=1e-12, atol=1e-12)
    key, value = expected["truth"]
    assert truth[key] == pytest.approx(value, rel=1e-10, abs=1e-12)
