r"""Equation (9) solved at the bounded mechanism the reported curve reads.

:func:`~cleverly.fluctuation.mechanism.solve_mechanism` drives
:math:`P_n[H_g(A - g^*)]` to zero at the raw :math:`\operatorname{expit}` tilt.
:func:`~cleverly.inference.influence.reduced_correction_parts` subtracts
:math:`Q_r/\bar g^*(1_a - \bar g^*)` at the **truncated** one.  Those are two expressions,
identical on every row the bound leaves alone and different on every row it clips, and the
gap between them was the centring defect: one clipped row of 600 left a reported curve uncentred at
``5.8e-04`` while the solver recorded ``1e-09``.
:func:`~cleverly.fluctuation.mechanism.solve_bounded_mechanism` solves the second.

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
tighten it and there is no :math:`\epsilon` at all, which is
:class:`TestNoRootIsNotReportedAsASolution` rather than a fixture to avoid.
"""

from __future__ import annotations

from dataclasses import replace
from math import fsum, log

import numpy as np
import pytest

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
#: at ``(0.28, 0.72)`` the equation has no solution at all, and the gap between the two is
#: narrow, which is why this constant is not "some tight bound".
BINDING = (0.25, 0.75)

#: No root: every row pins, so the derivative is zero everywhere and no epsilon moves the
#: score.  The state :class:`TestNoRootIsNotReportedAsASolution` exists for.
PINNING = (0.45, 0.55)


def setup(bounds: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(treatment, mechanism, covariate, weights)`` at nuisances that are wrong on purpose."""
    cell, treatment, _ = realised()
    covariate = reduced_mechanism_covariate(
        reduced_at(WRONG_G, WRONG_Q), WRONG_G[cell], bounds=bounds
    )
    return treatment, WRONG_G[cell], covariate, np.ones(law.N)


class TestTheFastPathIsTheOldSolver:
    """Where the bound does not bind, this **is** :func:`solve_mechanism`, array for array.

    Not an optimisation and not a tolerance: the clip is the identity on every row, so the
    unconstrained root *is* the bounded root, and the object is returned untouched.  That is
    what makes every module fitting at inert bounds a regression surface by construction --
    ``tests/unit/test_influence_gateaux_drtmle.py`` asserts ``1e-12`` with ``rtol=0`` on a
    real fit, and it is on this branch.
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

    def test_and_the_fixture_would_have_noticed_a_difference(self) -> None:
        """The control: this bound is inert *for this tilt*, which is a fact about the draw."""
        treatment, mechanism, covariate, weights = setup(INERT)
        plain = solve_mechanism(treatment, mechanism, covariate, weights)

        assert np.min(plain.propensity) > INERT[0] and np.max(plain.propensity) < INERT[1]
        assert np.max(np.abs(plain.epsilon)) > 1.0, "an untilted mechanism would test nothing"

    def test_a_plain_solve_that_failed_is_returned_with_its_failure(self) -> None:
        """The case that makes the fast path load-bearing rather than a shortcut.

        Where the bound never binds and the *plain* solve stopped short -- a singular
        Hessian, a cap, a line search that gave up -- the bounded branch would happily go
        looking for the root with a different solver and find it.  That would be a better
        answer to a different question: this function must not improve a fit whose bound
        does not bind, or the DRTMLE path stops being the surface it is here to stay.
        ``max_iter=1`` is the cheapest way to manufacture such a solve.
        """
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
    """The acceptance criterion the validation plan states in those words.

    A bounded equation need not have a solution: pin every row and the clip is flat
    everywhere, so no :math:`\\epsilon` moves the score at all.  Returning the last iterate
    with ``converged=True`` is the one outcome this must not have, because the reported
    interval would then rest on an equation nothing solved.
    """

    def test_it_says_the_rows_are_pinned(self) -> None:
        treatment, mechanism, covariate, weights = setup(PINNING)
        bounded = solve_bounded_mechanism(treatment, mechanism, covariate, weights, bounds=PINNING)

        assert not bounded.converged
        assert bounded.failure == "bounds_pinned"
        assert np.max(np.abs(bounded.score)) > 1e-3

    def test_a_bound_that_binds_without_a_root_is_not_the_same_state(self) -> None:
        """``(0.28, 0.72)`` leaves a *small* score and still has no root, which is the trap.

        A threshold on the score alone would call this converged at a looser tolerance and
        report an interval; what says otherwise is that the equation has no solution, and
        the endpoint -- half the rows pinned -- is what names it.
        """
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
