r"""Equation (9) solved at the bounded mechanism the reported curve reads.

:func:`~cleverly.fluctuation.mechanism.solve_mechanism` drives
:math:`P_n[H_g(A - g^*)]` to zero at the raw :math:`\operatorname{expit}` tilt.
:func:`~cleverly.inference.influence.reduced_correction_parts` subtracts
:math:`Q_r/\bar g^*(1_a - \bar g^*)` at the **truncated** one.  Those are two expressions,
identical on every row the bound leaves alone and different on every row it clips, and the
gap between them was the centring defect: one clipped row of 600 left a reported curve uncentred at
``5.8e-04`` while the solver recorded ``1e-09``.
The bounded solve clips the probability in this residual while keeping the incoming denominator fixed.

Nothing here runs a fit.  The claim is about a solver and a pair of bounds, so it is checked
against arithmetic on arrays -- the identity that closes the defect end to end is
``tests/unit/test_drtmle_fit.py``'s, at the alternation's fixed point, because within a
single solve the covariate's denominator is still at the *pre-tilt* mechanism (which is
limitation 5 and is not what this closes).

**Three properties of the fixture are load-bearing and each is asserted rather than
assumed.**  The nuisances are wrong on purpose, because :math:`Q_r` vanishes row by row at
the truth and a zero covariate makes every solver agree.  The bound must *bind*, because
where it does not there is nothing here to test -- that is the whole content of
:class:`TestTheFastPathIsTheOldSolver`.  And a binding bound must still admit a **root**:
tighten it and this solver can miss tolerance, which is
:class:`TestNoRootIsNotReportedAsASolution` rather than a fixture to avoid.
"""

from __future__ import annotations

from dataclasses import replace
from math import fsum, log
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.special import expit, logit

from cleverly.estimators.iptw import _tilt_fold_slab
from cleverly.estimators.targeting import _solve_missing_observation_mechanism
from cleverly.fluctuation import _bounded_root
from cleverly.fluctuation import mechanism as solver
from cleverly.fluctuation.mechanism import (
    mechanism_score,
    solve_armwise_bounded_mechanism,
    solve_bounded_mechanism,
    solve_mechanism,
)
from cleverly.fluctuation.reduced import reduced_mechanism_covariate
from tests import discrete_law as law
from tests.unit.test_reduced_submodel import INERT, realised, reduced_at
from tests.unit.test_remainder_drtmle import WRONG_G, WRONG_Q

#: Binds on a fifth of the rows and still admits a root.  Both halves are measured below --
#: at ``(0.28, 0.72)`` the endpoint misses the score tolerance, and the gap between the two is
#: narrow, which is why this constant is not "some tight bound".
BINDING = (0.25, 0.75)

#: This endpoint pins rows and misses the tolerance on the bounded
#: score.  The state :class:`TestNoRootIsNotReportedAsASolution` exists for.
PINNING = (0.45, 0.55)


def setup(bounds: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(treatment, mechanism, covariate, weights)`` at nuisances that are wrong on purpose."""
    cell, treatment, _ = realised()
    covariate = reduced_mechanism_covariate(
        reduced_at(WRONG_G, WRONG_Q), WRONG_G[cell], bounds=bounds
    )
    return treatment, WRONG_G[cell], covariate, np.ones(law.N)


@pytest.fixture
def forbid_recovery(monkeypatch):
    def unexpected(*args):
        pytest.fail("recovery changed a legacy exit")

    monkeypatch.setattr(solver, "recover_bounded_root", unexpected)


@pytest.mark.usefixtures("forbid_recovery")
class TestTheFastPathIsTheOldSolver:
    """Keep a current, gradient-qualified free proposal or an explicit Newton failure.

    A missing early objective needs filling. A successful shortcut or small step
    can still miss its score criterion and need recovery.
    """

    def test_it_returns_the_unconstrained_solve_unchanged(self) -> None:
        treatment, mechanism, covariate, weights = setup(INERT)
        plain = solve_mechanism(treatment, mechanism, covariate, weights)
        bounded = solve_bounded_mechanism(treatment, mechanism, covariate, weights, bounds=INERT)

        np.testing.assert_array_equal(bounded.propensity, plain.propensity)
        np.testing.assert_array_equal(bounded.epsilon, plain.epsilon)
        np.testing.assert_array_equal(bounded.score, plain.score)
        assert bounded.loglik == plain.loglik
        assert bounded.hessian_condition == plain.hessian_condition
        assert bounded.failure is plain.failure

    @pytest.mark.parametrize("scale, qualified", [(1.0, True), (1e12, False)])
    def test_singular_free_exit_keeps_the_diagnosis_and_checks_the_gradient(self, scale, qualified):
        h = np.tile([scale, 0.0], (2, 1))
        args = np.array([0.0, 1.0]), np.full(2, 0.3), h, np.ones(2)
        plain = solve_mechanism(*args)
        assert plain.converged and plain.failure == "singular_hessian"
        assert bool(np.max(abs(plain.score)) <= 1e-12) is qualified
        fit = solve_bounded_mechanism(*args, bounds=BINDING)
        assert fit.converged is qualified and fit.failure == plain.failure
        assert fit.loglik == plain.loglik
        np.testing.assert_array_equal(fit.epsilon, plain.epsilon)
        np.testing.assert_array_equal(fit.propensity, plain.propensity)
        np.testing.assert_array_equal(fit.score, plain.score)

    def test_weighted_gradient_exit_uses_total_weight(self):
        args = np.array([0.0, 1.0]), np.full(2, 0.5 + 2.0**-42), np.ones((2, 1)), np.full(2, 16.0)
        plain = solve_mechanism(*args)
        assert plain.converged and abs(plain.score[0]) > 1e-12
        assert abs(plain.score[0]) / 16 < 1e-12
        fit = solve_bounded_mechanism(*args, bounds=BINDING)
        assert fit.converged and fit.loglik == plain.loglik
        np.testing.assert_array_equal(fit.propensity, plain.propensity)
        np.testing.assert_array_equal(fit.score, plain.score)
        np.testing.assert_array_equal(fit.epsilon, plain.epsilon)

    def test_and_the_fixture_would_have_noticed_a_difference(self) -> None:
        """The control: this bound is inert *for this tilt*, which is a fact about the draw."""
        treatment, mechanism, covariate, weights = setup(INERT)
        plain = solve_mechanism(treatment, mechanism, covariate, weights)

        assert np.min(plain.propensity) > INERT[0] and np.max(plain.propensity) < INERT[1]
        assert np.max(np.abs(plain.epsilon)) > 1.0, "an untilted mechanism would test nothing"

    def test_a_plain_solve_that_failed_is_returned_with_its_failure(self) -> None:
        """A one-step cap is an explicit failure even when a different solver could succeed."""
        treatment, mechanism, covariate, weights = setup(INERT)
        plain = solve_mechanism(treatment, mechanism, covariate, weights, max_iter=1)
        bounded = solve_bounded_mechanism(
            treatment, mechanism, covariate, weights, bounds=INERT, max_iter=1
        )

        assert plain.failure == "max_iter_reached" and not plain.converged
        assert bounded.failure == plain.failure and bounded.converged is plain.converged
        np.testing.assert_array_equal(bounded.propensity, plain.propensity)
        np.testing.assert_array_equal(bounded.score, plain.score)


class TestTheScoreIsTakenAtTheTruncatedResidual:
    """The equation this solves, stated as arithmetic rather than as a docstring."""

    def test_the_returned_score_is_the_truncated_one(self) -> None:
        treatment, mechanism, covariate, weights = setup(BINDING)
        bounded = solve_bounded_mechanism(treatment, mechanism, covariate, weights, bounds=BINDING)

        for column in range(covariate.shape[1]):
            longhand = np.mean(weights * covariate[:, column] * (treatment - bounded.propensity))
            np.testing.assert_allclose(bounded.score[column], longhand, atol=1e-15, rtol=0)

    def test_and_it_is_zero(self) -> None:
        treatment, mechanism, covariate, weights = setup(BINDING)
        bounded = solve_bounded_mechanism(treatment, mechanism, covariate, weights, bounds=BINDING)

        assert bounded.converged and bounded.failure is None
        assert np.max(np.abs(bounded.score)) < 1e-15

    def test_clipping_after_the_unconstrained_solve_does_not_solve_it(self) -> None:
        """Candidate A, and the test that tells it from what landed.

        R's ``fluctuateG`` clips its fitted values and returns *that*, which makes one array
        out of two and is internally consistent -- and does not solve the clipped state's
        score equation, because a hard clip is a projection applied *after* the
        optimisation.  Measured here at ``2.0e-04`` against ``2.4e-17``: twelve orders, on
        the same covariate and the same bound.
        """
        treatment, mechanism, covariate, weights = setup(BINDING)
        plain = solve_mechanism(treatment, mechanism, covariate, weights)
        after_the_clip, _ = mechanism_score(
            treatment, np.clip(plain.propensity, *BINDING), covariate, weights
        )
        bounded = solve_bounded_mechanism(treatment, mechanism, covariate, weights, bounds=BINDING)

        assert np.max(np.abs(after_the_clip)) > 1e-5
        assert np.max(np.abs(after_the_clip)) > 1e10 * np.max(np.abs(bounded.score))

    def test_the_bound_binds_here_and_the_epsilon_moved_because_of_it(self) -> None:
        """Both preconditions, so neither assertion above can pass for the wrong reason."""
        treatment, mechanism, covariate, weights = setup(BINDING)
        plain = solve_mechanism(treatment, mechanism, covariate, weights)
        bounded = solve_bounded_mechanism(treatment, mechanism, covariate, weights, bounds=BINDING)

        pinned = np.mean(bounded.propensity <= BINDING[0]) + np.mean(
            bounded.propensity >= BINDING[1]
        )
        assert pinned > 0.1, "the bound must bind or there is nothing here to solve"
        assert not np.allclose(bounded.epsilon, plain.epsilon)


class TestTheReturnedMechanismIsWhatTheCurveReads:
    """Inside the bounds on every row, which is what makes the identity structural."""

    def test_every_row_is_inside_the_bounds(self) -> None:
        treatment, mechanism, covariate, weights = setup(BINDING)
        bounded = solve_bounded_mechanism(treatment, mechanism, covariate, weights, bounds=BINDING)

        assert np.min(bounded.propensity) >= BINDING[0]
        assert np.max(bounded.propensity) <= BINDING[1]

    def test_a_vanishing_covariate_still_comes_back_truncated(self) -> None:
        r"""At the truth :math:`Q_r \equiv 0`, so nothing is tilted -- and the bound still applies.

        The array the curve divides by is the truncated one whether or not a tilt moved it,
        and this is the path where no root finder runs at all: a zero covariate has no
        derivative to hand one.
        """
        cell, treatment, _ = realised()
        weights = np.ones(law.N)
        covariate = reduced_mechanism_covariate(
            reduced_at(law.G, law.Q), law.G[cell], bounds=(0.3, 0.7)
        )
        bounded = solve_bounded_mechanism(
            treatment, law.G[cell], covariate, weights, bounds=(0.3, 0.7)
        )

        assert np.max(np.abs(covariate)) < 1e-14, "the fixture's whole point"
        np.testing.assert_array_equal(bounded.epsilon, np.zeros(2))
        assert np.min(bounded.propensity) == 0.3
        assert bounded.converged and bounded.failure is None


class TestNoRootIsNotReportedAsASolution:
    """Pinning describes an unsolved endpoint. A distant root can still exist."""

    def test_it_says_the_rows_are_pinned(self) -> None:
        treatment, mechanism, covariate, weights = setup(PINNING)
        bounded = solve_bounded_mechanism(treatment, mechanism, covariate, weights, bounds=PINNING)

        assert not bounded.converged
        assert bounded.failure == "bounds_pinned"
        assert np.max(np.abs(bounded.score)) > 1e-3

    def test_small_residual_still_fails_above_tolerance(self) -> None:
        treatment, mechanism, covariate, weights = setup((0.28, 0.72))
        bounded = solve_bounded_mechanism(
            treatment, mechanism, covariate, weights, bounds=(0.28, 0.72)
        )

        assert not bounded.converged
        assert bounded.failure == "bounds_pinned"
        assert 1e-6 < np.max(np.abs(bounded.score)) < 1e-4

    @pytest.mark.parametrize("bounds", [(0.0, 0.9), (0.1, 1.0), (0.6, 0.4), (-0.1, 0.9)])
    def test_a_bound_that_is_not_a_probability_interval_is_refused(self, bounds) -> None:
        treatment, mechanism, covariate, weights = setup(INERT)

        with pytest.raises(ValueError, match="0 < lo < hi < 1"):
            solve_bounded_mechanism(treatment, mechanism, covariate, weights, bounds=bounds)


def _bernoulli(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """Sum the contributions from actual rows, including misses near probability one."""
    return fsum(
        weight * log(prob if hit else 1 - prob) for hit, prob, weight in zip(y, p, w, strict=True)
    )


class TestMechanismEndpoint:
    @pytest.mark.parametrize("design", [np.empty((2, 0)), np.zeros((2, 1)), np.full((2, 1), 1e-11)])
    @pytest.mark.usefixtures("forbid_recovery")
    def test_free_early_return_fills_only_the_missing_objective(self, design) -> None:
        args = np.array([0.0, 1.0]), np.full(2, 0.5), design, np.ones(2)
        plain = solve_mechanism(*args)
        fit = solve_bounded_mechanism(*args, bounds=BINDING)
        assert np.isnan(plain.loglik)
        assert fit.loglik == 2 * np.log(0.5)
        np.testing.assert_array_equal(fit.epsilon, plain.epsilon)
        np.testing.assert_array_equal(fit.score, plain.score)
        np.testing.assert_array_equal(fit.propensity, plain.propensity)
        assert np.isnan(fit.hessian_condition) and fit.epsilon_std_error is None

    def test_only_the_carry_would_clip(self) -> None:
        args = np.array([0.0, 1.0]), np.full(2, 0.4), np.ones((2, 1)), np.ones(2)
        carry = (np.array([0.01, 0.98]),)
        plain = solve_mechanism(*args, carry=carry)
        fit = solve_bounded_mechanism(*args, carry=carry, bounds=BINDING)
        assert fit.carried[0][0] < BINDING[0] and fit.carried[0][1] > BINDING[1]
        np.testing.assert_array_equal(fit.carried[0], plain.carried[0])
        assert fit.loglik == plain.loglik
        assert fit.hessian_condition == plain.hessian_condition == 1
        np.testing.assert_array_equal(fit.epsilon_std_error, plain.epsilon_std_error)

    @pytest.mark.parametrize("columns", [0, 1])
    def test_zero_design_clips_before_scoring(self, columns: int) -> None:
        fit = solve_bounded_mechanism(
            np.array([1.0, 0.0]),
            np.array([0.02, 0.9]),
            np.zeros((2, columns)),
            np.array([2.0, 3.0]),
            bounds=BINDING,
        )
        assert fit.loglik == pytest.approx(5 * np.log(0.25))
        assert fit.converged and fit.hessian_condition is None and fit.epsilon_std_error is None

    @pytest.mark.usefixtures("forbid_recovery")
    def test_observation_warm_root_uses_the_actual_upper_bound(self) -> None:
        # The third row is unobserved in this arm. Its raw tilt rounds to one.
        # The last row belongs to another arm and has zero solve weight.
        delta = np.array([0.0, 1.0, 0.0, 1.0])
        g = np.array([0.5, 0.5, 1.0, 0.1])
        h = np.array([[1.0], [1.0], [100.0], [0.0]])
        w = np.array([1.0, 3.0, 0.001, 0.0])
        upper = np.nextafter(1.0, 0.0)
        plain = solve_mechanism(delta, g, h, w)
        fit = solve_bounded_mechanism(delta, g, h, w, bounds=(0.2, upper))
        assert plain.propensity[2] == 1 and fit.propensity[2] == upper
        assert plain.epsilon_std_error is not None and plain.hessian_condition == 1
        assert fit.converged and fit.hessian_condition is None and fit.epsilon_std_error is None
        np.testing.assert_array_equal(fit.epsilon, plain.epsilon)
        assert fit.loglik == pytest.approx(_bernoulli(delta, fit.propensity, w), abs=1e-13)
        assert abs(fit.loglik - plain.loglik) > 0.001

    def test_bounded_root_lowers_the_likelihood_while_the_proposal_raises_it(self) -> None:
        a = np.array([1.0, 0.0])
        g = np.array([0.8, 0.3])
        h = np.array([[0.5], [0.25]])
        w = np.ones(2)
        initial = _bernoulli(a, g, w)
        plain = solve_mechanism(a, g, h, w)
        fit = solve_bounded_mechanism(a, g, h, w, bounds=(0.2, 0.8), carry=(np.array([0.99, 0.3]),))
        assert plain.loglik > initial
        assert fit.converged and fit.failure is None
        np.testing.assert_allclose(fit.propensity, [0.8, 0.4], atol=1e-12, rtol=0)
        np.testing.assert_allclose(fit.carried[0], [0.8, 0.4], atol=1e-12, rtol=0)
        assert fit.score_initial[0] == pytest.approx(0.025 / 2)
        assert abs(fit.score[0]) <= 1e-12
        assert fit.loglik - initial == pytest.approx(np.log(0.6 / 0.7), abs=1e-12)
        assert fit.hessian_condition is None and fit.epsilon_std_error is None

    def test_failed_hybrid_keeps_the_raw_initial_score_and_the_final_objective(self) -> None:
        a, g, h, w = setup(PINNING)
        raw = h.T @ (w * (a - g)) / len(a)
        clipped = h.T @ (w * (a - np.clip(g, *PINNING))) / len(a)
        assert not np.allclose(raw, clipped)
        fit = solve_bounded_mechanism(a, g, h, w, bounds=PINNING, max_iter=50)
        assert fit.failure == "bounds_pinned" and not fit.converged and fit.n_iter == 50
        np.testing.assert_allclose(fit.score_initial, raw, atol=1e-14)
        np.testing.assert_allclose(fit.score, h.T @ (w * (a - fit.propensity)) / len(a), atol=1e-14)
        assert fit.loglik == pytest.approx(_bernoulli(a, fit.propensity, w), rel=1e-13)
        assert fit.hessian_condition is None and fit.epsilon_std_error is None

    @pytest.mark.parametrize("clipped", [False, True])
    def test_armwise_sum_includes_the_zero_design_arm(self, clipped: bool) -> None:
        arms = (2.0, 5.0, 7.0)
        a = np.array([2.0, 7.0, 5.0, 2.0])
        w = np.array([1.0, 3.0, 2.0, 0.0])
        g = np.tile([0.4, 0.05 if clipped else 0.3, 0.3], (4, 1))
        h = np.tile([1.0, 0.0, 1.0], (4, 1))
        fit = solve_armwise_bounded_mechanism(a, g, h, w, arms, bounds=(0.1, 0.9))
        assert fit.converged
        assert not np.allclose(fit.propensity.sum(axis=1), 1.0)
        assert fit.hessian_condition is None and fit.epsilon_std_error is None
        expected = sum(_bernoulli(a == arm, fit.propensity[:, j], w) for j, arm in enumerate(arms))
        assert fit.loglik == pytest.approx(expected, abs=1e-12)

    def test_zero_mass_is_a_valid_objective(self) -> None:
        a = np.array([0.0, 1.0])
        g = np.array([0.4, 0.6])
        h = np.ones(2)
        w = np.zeros(2)
        binary = solve_bounded_mechanism(a, g, h[:, None], w, bounds=BINDING)
        armwise = solve_armwise_bounded_mechanism(
            a, np.column_stack([1 - g, g]), np.column_stack([h, h]), w, (0.0, 1.0), bounds=BINDING
        )
        assert binary.loglik == armwise.loglik == 0.0

    @pytest.mark.parametrize("bad", [None, np.nan, np.inf])
    def test_invalid_objective_cannot_disappear_from_an_arm_sum(self, monkeypatch, bad) -> None:
        a = np.array([0.0, 1.0])
        g = np.full(2, 0.4)
        h = np.ones((2, 1))
        w = np.ones(2)
        broken = replace(solve_mechanism(a, g, h, w), loglik=bad)
        with monkeypatch.context() as patch:
            patch.setattr(solver, "solve_mechanism", lambda *args, **kwargs: broken)
            with pytest.raises(ValueError, match="log likelihood"):
                solve_bounded_mechanism(a, g, h, w, bounds=BINDING)

        def one_missing(response, *args, **kwargs):
            if np.array_equal(response, a):
                return broken
            return solve_bounded_mechanism(response, *args, **kwargs)

        monkeypatch.setattr(solver, "solve_bounded_mechanism", one_missing)
        with pytest.raises(ValueError, match="log likelihood"):
            solve_armwise_bounded_mechanism(
                a,
                np.column_stack([1 - g, g]),
                np.column_stack([h, h]),
                w,
                (0.0, 1.0),
                bounds=BINDING,
            )

    @pytest.mark.parametrize("invalid", [-1.0, np.nan, np.inf])
    def test_invalid_weights_are_rejected_even_for_zero_design(self, invalid: float) -> None:
        with pytest.raises(ValueError, match="weights"):
            solve_bounded_mechanism(
                np.array([0.0, 1.0]),
                np.full(2, 0.5),
                np.zeros((2, 1)),
                np.array([invalid, 1.0]),
                bounds=BINDING,
            )


LIMITS = (0.2, 0.8)


def _plateau():
    return np.array([1.0, 0.0]), np.array([0.995, 0.01]), np.array([[0.001], [0.0005]]), np.ones(2)


def _joint():
    a, g, h, w = _plateau()
    blocks = np.kron(np.eye(2), h)
    mixed = blocks @ np.array([[1.0, 2.0], [1.0, -1.0]])
    mixed[:, 1] *= 1e-9
    return np.r_[a, 1 - a], np.r_[g, 1 - g], mixed, np.r_[w, 3 * w]


def _check_root(fit, args):
    a, g, h, w = args
    assert fit.converged and fit.failure is None
    assert fit.epsilon_std_error is None and fit.hessian_condition is None
    p = np.clip(expit(logit(g) + h @ fit.epsilon), *LIMITS)
    np.testing.assert_allclose(fit.propensity, p, rtol=0, atol=1e-14)
    for j, column in enumerate(h.T):
        score = np.mean(w * column * (a - p))
        assert abs(score) <= 1e-12
        assert fit.score[j] == pytest.approx(score, abs=1e-17)
        assert fit.score_initial[j] == pytest.approx(np.mean(w * column * (a - g)), abs=1e-17)
        assert fit.score_scale[j] == pytest.approx(np.mean(w * abs(column)), rel=1e-13)
    assert fit.loglik == pytest.approx(_bernoulli(a, p, w), abs=1e-12)


class TestRecoverBoundedRoot:
    @pytest.mark.parametrize("scale,tol", [(1e12, 1e-12), (1e6, 1e-6)])
    def test_small_newton_step_can_hide_a_large_gradient(self, scale, tol):
        a = np.array([0.0, 1.0])
        g = np.full(2, 0.3)
        h = np.full((2, 1), scale)
        w = np.ones(2)
        plain = solve_mechanism(a, g, h, w, tol=tol)
        assert plain.converged and 0 < plain.epsilon[0] < tol
        np.testing.assert_allclose(
            plain.propensity, expit(logit(0.3) + 0.2 / 0.21), atol=1e-14, rtol=0
        )
        assert abs(plain.score[0]) > 0.02 * scale
        fit = solve_bounded_mechanism(a, g, h, w, bounds=LIMITS, tol=tol)
        assert fit.converged and fit.failure is None
        assert fit.hessian_condition is None and fit.epsilon_std_error is None
        assert fit.epsilon[0] * scale == pytest.approx(-logit(0.3), abs=1e-14)
        np.testing.assert_allclose(fit.propensity, 0.5, atol=1e-14, rtol=0)
        gradient = h.T @ (w * (a - fit.propensity)) / w.sum()
        assert abs(gradient[0]) <= tol and abs(fit.score[0]) <= tol
        assert fit.loglik == pytest.approx(2 * log(0.5), abs=1e-14)

    def test_recovered_step_must_also_pass_the_weight_normalized_gradient(self):
        args = np.array([0.0, 1.0]), np.full(2, 0.3), np.full((2, 1), 1e12), np.full(2, 1e-25)
        plain = solve_mechanism(*args)
        assert plain.converged and abs(plain.score[0]) < 1e-12
        assert abs(plain.score[0]) / 1e-25 > 2e10
        with patch.object(solver, "recover_bounded_root", return_value=plain.epsilon) as recover:
            fit = solve_bounded_mechanism(*args, bounds=LIMITS)
        recover.assert_called_once()
        assert not fit.converged and fit.failure == "max_iter_reached"
        assert fit.loglik == plain.loglik
        np.testing.assert_array_equal(fit.epsilon, plain.epsilon)
        np.testing.assert_array_equal(fit.propensity, plain.propensity)
        np.testing.assert_array_equal(fit.score, plain.score)

    @pytest.mark.parametrize("tiny", [False, True])
    def test_recovery_maps_epsilon_back_to_the_original_design_and_carry(self, tiny):
        if tiny:
            args = np.array([0.0, 1.0]), np.full(2, 0.3), np.full((2, 1), 1e-9), np.ones(2)
            epsilon = -logit(0.3) / 1e-9
            expected = [0.5, 0.5]
            assert solve_mechanism(*args).score[0] == pytest.approx(2e-10, abs=1e-22)
        else:
            args = _plateau()
            epsilon = (logit(0.4) - logit(0.01)) / 0.0005
            expected = [0.8, 0.4]
            a, g, h, w = args
            for step in (-100.0, 0.0, 100.0):
                pinned = np.clip(expit(logit(g) + step * h[:, 0]), *LIMITS)
                assert np.mean(w * h[:, 0] * (a - pinned)) == pytest.approx(0.00005)
        base = np.array([0.99, 0.4])
        own = np.array([[1.0], [-0.3]]) / epsilon
        fit = solve_bounded_mechanism(*args, bounds=LIMITS, tol=1e-12, carry=((base, own),))
        _check_root(fit, args)
        assert fit.n_iter == 50
        assert fit.epsilon[0] == pytest.approx(epsilon, rel=1e-8)
        np.testing.assert_allclose(fit.propensity, expected, atol=1e-8, rtol=0)
        moved = expit(logit(base) + own[:, 0] * epsilon)
        np.testing.assert_allclose(
            fit.carried[0], moved if tiny else np.clip(moved, *LIMITS), atol=1e-9
        )

    @pytest.mark.parametrize("joint", [False, True])
    def test_unchanged_hybrid_plateau_requires_recovery(self, joint):
        args = _joint() if joint else _plateau()
        trial = SimpleNamespace(x=np.zeros(args[2].shape[1]), success=True)
        with (
            patch.object(solver.optimize, "root", return_value=trial) as hybrid,
            patch.object(
                solver, "recover_bounded_root", wraps=solver.recover_bounded_root
            ) as recover,
        ):
            fit = solve_bounded_mechanism(*args, bounds=LIMITS)
        hybrid.assert_called_once()
        recover.assert_called_once()
        _check_root(fit, args)
        expected = [0.8, 0.4, 0.2, 0.6] if joint else [0.8, 0.4]
        np.testing.assert_allclose(fit.propensity, expected, atol=1e-8, rtol=0)

    def test_joint_hybrid_residual_in_original_units(self):
        args = _joint()
        _check_root(solve_bounded_mechanism(*args, bounds=LIMITS), args)

    def test_accepted_hybrid_is_preserved_even_with_a_weak_second_equation(self):
        args = _joint()
        # Leave block one pinned. Only block two moves, to (.2, 2/3).
        shift = (logit(2 / 3) - logit(0.99)) / 0.0005
        epsilon = np.array([2 * shift / 3, -shift / (3e-9)])
        trial = SimpleNamespace(x=epsilon.copy(), success=False)
        with (
            patch.object(solver.optimize, "root", return_value=trial),
            patch.object(solver, "recover_bounded_root") as recover,
        ):
            fit = solve_bounded_mechanism(*args, bounds=LIMITS)
        recover.assert_not_called()
        _check_root(fit, args)
        np.testing.assert_array_equal(fit.epsilon, epsilon)
        np.testing.assert_allclose(fit.propensity, [0.8, 0.2, 0.2, 2 / 3], atol=1e-13, rtol=0)
        assert fit.score[1] == pytest.approx(7.5e-14, abs=1e-24)

    def test_duplicate_reversed_and_inactive_columns_ignore_zero_mass_outlier(self):
        column = np.array([1e-9, 1e-9, 1e-8])
        h = np.column_stack([column, column, -column, [0.0, 0.0, 1e-8]])
        args = np.array([0.0, 1.0, 1.0]), np.full(3, 0.3), h, np.array([1.0, 1.0, 0.0])
        fit = solve_bounded_mechanism(*args, bounds=LIMITS)
        _check_root(fit, args)
        np.testing.assert_allclose(fit.propensity, [0.5, 0.5, 0.8], atol=1e-10, rtol=0)
        assert fit.epsilon[-1] == 0.0

    def test_nearest_edge_of_a_flat_solution(self):
        args = np.array([1.0, 0.0]), np.full(2, 0.5), np.full((2, 1), 1e-9), np.array([4.0, 1.0])
        fit = solve_bounded_mechanism(*args, bounds=LIMITS)
        _check_root(fit, args)
        assert fit.epsilon[0] * 1e-9 == pytest.approx(logit(0.8), abs=1e-10)

    @pytest.mark.parametrize("columns", [1, 2])
    def test_rounding_in_normalized_score_preserves_first_exact_plateau_root(self, columns):
        a = np.array([1.0, 0.0])
        g = np.full(2, 0.3)
        h = np.tile(np.array([[3.0], [5.0]]) * 2.0**-29, (1, columns))
        w = np.array([5.0, 3.0]) * 2.0**47
        base = np.full(2, 0.25)
        own = np.full_like(h, 2.0**-29)
        fit = solve_bounded_mechanism(a, g, h, w, bounds=(0.2, 0.5), carry=((base, own),))
        assert fit.converged and fit.failure is None
        # Both rows pin at .5 as soon as the slower first row reaches its upper knot.
        edge = -logit(0.3) / h[0, 0]
        assert np.isfinite(fit.epsilon).all()
        assert sum(fit.epsilon) == pytest.approx(edge, rel=5e-14)
        np.testing.assert_array_equal(fit.propensity, [0.5, 0.5])
        score = (w[:, None] * h * (a - fit.propensity)[:, None]).mean(axis=0)
        np.testing.assert_array_equal(score, np.zeros(columns))
        np.testing.assert_array_equal(fit.score, score)
        scaled = (h / h.max(axis=0)).T @ ((w / w.sum()) * (a - fit.propensity))
        assert np.max(abs(scaled)) <= 1e-12
        # A remote point on the plateau would change this interior carry.
        expected = expit(logit(base) + edge * 2.0**-29)
        np.testing.assert_allclose(fit.carried[0], expected, atol=1e-14, rtol=0)

    @pytest.mark.parametrize("route", ["direct", "hybrid_miss"])
    def test_rounded_directional_score_cannot_skip_an_interior_plateau(self, route):
        a = np.array([1.0, 0.0, 1.0, 0.0])
        g = np.array([0.3, 0.3, 0.01, 0.001])
        h = np.array([[3.0], [5.0], [1.0], [1.0]]) * 2.0**-29
        w = np.array([5 * 2.0**47, 3 * 2.0**47, 2.0**-6, 3 * 2.0**-6])
        bounds = (0.25, 0.5)
        edge = -logit(0.3) / h[0, 0]
        # The first pair pins at the ceiling while the second pair stays at
        # the floor. Taking the final knot instead misses the original tolerance.
        assert np.mean(w * h[:, 0] * (a - 0.5)) == -(2.0**-37)
        if route == "direct":
            epsilon = _bounded_root.recover_bounded_root(a, logit(g), h, w, bounds, 1e-12)
            assert epsilon is not None
        else:
            base = np.full(4, 0.25)
            own = np.full_like(h, 2.0**-29)
            trial = SimpleNamespace(x=np.zeros(1))
            with (
                patch.object(solver.optimize, "root", return_value=trial) as hybrid,
                patch.object(
                    solver, "recover_bounded_root", wraps=solver.recover_bounded_root
                ) as recover,
            ):
                fit = solve_bounded_mechanism(
                    a, g, h, w, bounds=bounds, tol=1e-12, carry=((base, own),)
                )
            hybrid.assert_called_once()
            recover.assert_called_once()
            assert fit.converged and fit.failure is None
            np.testing.assert_array_equal(fit.score, [0.0])
            np.testing.assert_array_equal(fit.propensity, [0.5, 0.5, 0.25, 0.25])
            expected = expit(logit(base) + edge * 2.0**-29)
            np.testing.assert_allclose(fit.carried[0], expected, atol=1e-14, rtol=0)
            epsilon = fit.epsilon

        assert epsilon[0] == pytest.approx(edge, rel=5e-14)
        p = np.clip(expit(logit(g) + h @ epsilon), *bounds)
        np.testing.assert_array_equal(p, [0.5, 0.5, 0.25, 0.25])
        assert np.mean(w * h[:, 0] * (a - p)) == 0.0
        scaled = (h / h.max()).T @ ((w / w.sum()) * (a - p))
        assert abs(scaled[0]) <= 1e-12

    @pytest.mark.parametrize("route", ["direct", "hybrid_miss"])
    @pytest.mark.parametrize("sign", [1.0, -1.0])
    @pytest.mark.parametrize("zero", [False, True])
    def test_normalization_can_reverse_or_erase_the_initial_direction(self, route, sign, zero):
        a = np.array([0.0, 1.0, 1.0, 0.0])
        g = np.array([0.9, 0.9, 0.01, 0.001])
        light_h, light_w = (5.0, 2.0**-4) if zero else (1.0, 2.0**-6)
        h = sign * np.array([[3.0], [5.0], [light_h], [light_h]]) * 2.0**-29
        w = np.array([5 * 2.0**47, 3 * 2.0**47, light_w, light_w])
        bounds = (0.25, 0.5)
        residual = a - np.clip(g, *bounds)
        assert sign * np.mean(w * h[:, 0] * residual) == (20 if zero else 1) * 2.0**-38
        # The heavy pair contributes -2**-55 after normalization for positive H.
        # With unit light slopes and masses 2**-54 the light pair cancels it.
        relative = w / w.max()
        mass = relative / relative.sum()
        x = h[:, 0] / abs(h).max()
        initial = fsum((mass * x) * residual)
        if zero:
            assert initial == 0
        else:
            assert sign * initial < 0

        edge = -logit(g[-1]) / h[-1, 0]
        if route == "direct":
            epsilon = _bounded_root.recover_bounded_root(a, logit(g), h, w, bounds, 1e-12)
            assert epsilon is not None
        else:
            base = np.full(4, 0.25)
            own = np.full_like(h, h[-1, 0] / 16)
            trial = SimpleNamespace(x=np.zeros(1))
            with (
                patch.object(solver.optimize, "root", return_value=trial) as hybrid,
                patch.object(
                    solver, "recover_bounded_root", wraps=solver.recover_bounded_root
                ) as recover,
            ):
                fit = solve_bounded_mechanism(
                    a, g, h, w, bounds=bounds, tol=1e-12, carry=((base, own),)
                )
            hybrid.assert_called_once()
            recover.assert_called_once()
            assert fit.converged and fit.failure is None
            np.testing.assert_array_equal(fit.score, [0.0])
            np.testing.assert_array_equal(fit.propensity, np.full(4, 0.5))
            expected = expit(logit(base) + own[:, 0] * edge)
            np.testing.assert_allclose(fit.carried[0], expected, atol=1e-14, rtol=0)
            epsilon = fit.epsilon

        assert epsilon[0] == pytest.approx(edge, rel=5e-14)
        p = np.clip(expit(logit(g) + h @ epsilon), *bounds)
        np.testing.assert_array_equal(p, np.full(4, 0.5))
        assert np.mean(w * h[:, 0] * (a - p)) == 0
        assert abs(x @ (mass * (a - p))) <= 1e-12

    def test_joint_separation_even_though_each_axis_has_a_root(self, monkeypatch):
        a = np.array([0.0, 1.0])
        g = np.full(2, 0.3)
        w = np.ones(2)
        h = 1e-9 * np.array([[1.0, 1.0], [1.0, 2.0]])
        for column in h.T:
            one = solve_bounded_mechanism(a, g, column[:, None], w, bounds=LIMITS)
            assert one.converged and abs(one.score[0]) <= 1e-12

        # The combination -3 H1 + 2 H2 points toward (0, 1) beyond both bounds.
        projection = h @ np.array([-3.0, 2.0])
        corner = np.where(projection > 0, LIMITS[1], LIMITS[0])
        assert np.mean(projection * (a - corner)) == pytest.approx(2e-10, abs=1e-24)
        line = _bounded_root._line
        separators = []

        def track_line(response, predictor, slope, mass, bounds, tol):
            try:
                return line(response, predictor, slope, mass, bounds, tol)
            except _bounded_root._Separated:
                separators.append(slope.copy())
                raise

        monkeypatch.setattr(_bounded_root, "_line", track_line)
        fit = solve_bounded_mechanism(a, g, h, w, bounds=LIMITS)
        assert not fit.converged and fit.failure == "max_iter_reached"
        assert separators, "an iteration cap alone cannot establish separation"
        direction = separators[0]
        tail = np.where(direction > 0, LIMITS[1], LIMITS[0])
        assert np.mean(direction * (a - tail)) > 0

    def test_free_shortcut_can_require_a_clipped_solution(self):
        args = np.array([1.0, 0.0]), np.array([0.8, 0.3]), np.array([[1e-9], [0.5e-9]]), np.ones(2)
        carry = ((np.full(2, 0.99), np.zeros((2, 1))),)
        fit = solve_bounded_mechanism(*args, bounds=LIMITS, carry=carry)
        _check_root(fit, args)
        np.testing.assert_allclose(fit.propensity, [0.8, 0.4], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(fit.carried[0], [0.8, 0.8])

    @pytest.mark.parametrize("joint", [False, True])
    def test_separated_targets_fail_at_the_free_shortcut(self, joint):
        # The sum of both columns isolates the first row, which needs p = 0.
        h = 1e-9 * (np.array([[1.0, 1.0], [1.0, -1.0]]) if joint else np.ones((2, 1)))
        args = np.array([0.0, float(joint)]), np.full(2, 0.3), h, np.ones(2)
        fit = solve_bounded_mechanism(*args, bounds=LIMITS)
        assert not fit.converged and fit.failure == "max_iter_reached"
        assert np.isnan(fit.hessian_condition)
        assert np.max(abs(fit.score)) > 1e-12
        np.testing.assert_array_equal(fit.epsilon, np.zeros(h.shape[1]))
        assert fit.loglik == pytest.approx(_bernoulli(args[0], args[1], args[3]))

    @pytest.mark.parametrize("trial, retained", [(np.nan, 0.0), (7000.0, 7000.0)])
    @pytest.mark.parametrize("candidate", [None, np.array([np.inf]), np.array([1.0])])
    def test_exhaustion_retains_last_valid_endpoint(self, trial, retained, candidate):
        a, g, h, w = _plateau()
        with (
            patch.object(
                solver.optimize, "root", return_value=SimpleNamespace(x=np.array([trial]))
            ),
            patch.object(solver, "recover_bounded_root", return_value=candidate) as recover,
        ):
            fit = solve_bounded_mechanism(a, g, h, w, bounds=LIMITS)
        recover.assert_called_once()
        assert not fit.converged and fit.failure == "bounds_pinned"
        assert fit.epsilon[0] == retained
        expected = np.clip(expit(logit(g) + h[:, 0] * retained), *LIMITS)
        np.testing.assert_array_equal(fit.propensity, expected)
        assert fit.score[0] == pytest.approx(np.mean(h[:, 0] * (a - expected)))
        assert fit.loglik == pytest.approx(_bernoulli(a, expected, w))


class TestRecoveryCallers:
    def test_armwise_stride_and_concatenation(self):
        a = np.array([0.0, 1.0, 0.0, 1.0])
        g = np.tile([0.3, 0.7], (4, 1))
        h = 1e-9 * np.repeat([[1.0, 2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 4.0]], 2, axis=0)
        fit = solve_armwise_bounded_mechanism(a, g, h, np.ones(4), (0.0, 1.0), bounds=LIMITS)
        assert fit.converged and fit.failure is None
        np.testing.assert_allclose(fit.propensity, 0.5, atol=1e-10, rtol=0)
        expected = logit(0.7) * np.array([1.0, 1 / 3, -0.5, -0.25])
        np.testing.assert_allclose(fit.epsilon * 1e-9, expected, atol=1e-10, rtol=0)
        np.testing.assert_allclose(fit.score_scale, np.array([1.0, 3.0, 2.0, 4.0]) * 5e-10)
        assert fit.loglik == pytest.approx(8 * log(0.5))

    @pytest.mark.parametrize("reverse", [False, True])
    def test_first_arm_failure_survives(self, reverse):
        arms = (1.0, 0.0) if reverse else (0.0, 1.0)
        h = np.tile([1e-9, 1.0], (2, 1))
        fit = solve_armwise_bounded_mechanism(
            np.zeros(2),
            np.full((2, 2), 0.5),
            h[:, ::-1] if reverse else h,
            np.ones(2),
            arms,
            bounds=LIMITS,
        )
        assert not fit.converged
        assert fit.failure == ("bounds_pinned" if reverse else "max_iter_reached")
        assert fit.loglik == pytest.approx(2 * (log(0.5) + log(0.8)))

    def test_observation_mask_includes_misses_and_excludes_other_arms(self):
        data = SimpleNamespace(
            treatment=np.array([0.0, 0.0, 1.0, 1.0]), observed=np.array([0.0, 1.0, 1.0, 0.0])
        )
        g = np.full((4, 2), 0.3)
        nuisance = SimpleNamespace(
            missingness=g,
            bounded_propensity=lambda bounds: np.full_like(g, 0.5),
            bounded_missingness=lambda lower: g,
        )
        reduced = SimpleNamespace(arms=(0.0, 1.0), e=0.5 * g * 1e-9)
        fit = _solve_missing_observation_mechanism(
            data,
            nuisance,
            reduced,
            np.array([1.0, 3.0, 2.0, 3.0]),
            bounds=LIMITS,
            missingness_bound=0.2,
            tol=1e-12,
        )
        assert fit.converged and fit.failure is None
        np.testing.assert_allclose(fit.propensity, np.tile([0.75, 0.4], (4, 1)), atol=1e-10, rtol=0)
        np.testing.assert_allclose(fit.score_scale, [1e-9, 1.25e-9])
        assert fit.loglik == pytest.approx(log(0.25) + 3 * log(0.75) + 2 * log(0.4) + 3 * log(0.6))

    def test_adaptive_iptw_replays_mapped_step_on_fold_designs(self):
        fit = solve_bounded_mechanism(
            np.array([0.0, 1.0]), np.full(2, 0.3), np.full((2, 1), 1e-9), np.ones(2), bounds=LIMITS
        )
        slab = _tilt_fold_slab(
            np.array([[0.3, 0.6], [0.4, 0.3]]),
            1e-9 * np.array([[[1.0], [3.0]], [[-0.5], [1.0]]]),
            fit.epsilon,
            bounds=LIMITS,
            assignment=np.array([0, 1]),
            production=fit.propensity,
        )
        np.testing.assert_allclose(
            slab, [[0.5, 0.8], [expit(logit(0.4) + 0.5 * logit(0.3)), 0.5]], atol=1e-10, rtol=0
        )
