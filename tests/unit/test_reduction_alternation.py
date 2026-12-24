r"""The three-equation alternation, before any estimator reaches it.

:func:`~cleverly.estimators.targeting.solve_with_reduction` solves equation (8) -- the
ordinary outcome score -- beside equation (9), which fluctuates the mechanism, and equation
(10), which fluctuates the outcome regression a second time.  None of the three can be
solved once and left, and the reduced-dimension regressions the last two read are refitted
against the current pair on every round, which is what ``drtmle`` does and what the
starred :math:`Q_r^*`, :math:`g_r^*` in the source's statement of the equations mean.

The instrument here is the exact law with a **saturated** learner for the reductions, so a
refit is the exact conditional expectation given the design value and nothing is
approximate.  Two consequences shape every test below.

* At **deliberately wrong** nuisances all three equations are non-trivial, so this is where
  convergence, the endpoint objectives and the refit can be checked at all.
* At the **truth** the reductions are identically zero row by row, both extra coefficients
  are zero, and the alternation must reproduce a plain ``TMLE`` array for array.  That is
  the degeneracy every ``test_influence_gateaux*`` module would be reduced to, pinned here
  deliberately rather than relied on silently.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from cleverly.estimators import targeting
from cleverly.estimators._nuisance import NuisanceEstimates, Propensity
from cleverly.estimators.reduced import ReducedFamily, ReducedSet, fit_reduced
from cleverly.estimators.targeting import (
    _UNSOLVED,
    ReductionSpec,
    TargetingSpec,
    build_submodel,
    needs_reduction,
    solve_submodel,
    solve_with_reduction,
)
from cleverly.fluctuation._score import StopContext, score_columns
from cleverly.fluctuation.iterative import Fluctuation
from cleverly.fluctuation.reduced import reduced_mechanism_covariate, reduced_outcome_submodel
from cleverly.fluctuation.submodel import mean_submodel
from tests import discrete_law as law
from tests.discrete_law_longitudinal import CellMeans
from tests.unit import test_step_bound as bounded
from tests.unit.test_reduced_regressions import (
    ARMS,
    INERT_BOUNDS,
    causal_data,
    fitted,
    nuisances,
)
from tests.unit.test_remainder_drtmle import BOTH, WRONG_G, WRONG_Q

SPEC = TargetingSpec()

#: The lower bound on the missingness and intermediate mechanisms. Neither exists on this
#: law, so it never bites; spelled out rather than imported so the call reads completely.
NUISANCE_BOUND = 1e-8


def refit_closure(data, counter: list[NuisanceEstimates] | None = None):
    """A saturated refit of the three reduced regressions, recording what it was handed."""

    def refit(
        current: NuisanceEstimates, families: tuple[ReducedFamily, ...]
    ) -> tuple[ReducedSet, tuple[ReducedSet, ...], tuple[ReducedSet, ...]]:
        if counter is not None:
            counter.append(current)
        reduced, _, at_companion, at_slabs = fit_reduced(
            data,
            current,
            regression_learner=CellMeans(),
            classification_learner=CellMeans(),
            mechanism_residual_learner=CellMeans(),
            g_bounds=INERT_BOUNDS,
            families=families,
            companion=current.companion,
        )
        return reduced, at_companion, at_slabs

    return refit


def alternate(
    g_hat: np.ndarray,
    q_hat: np.ndarray,
    *,
    guard: tuple[str, ...] = BOTH,
    counter: list[NuisanceEstimates] | None = None,
    max_outer: int = 50,
) -> Fluctuation:
    """Run the alternation at the given nuisance guesses and return its fluctuation.

    ``max_outer`` is exposed so a test can stop the *refitting* rounds early and read what
    the closing pass leaves behind; the closing pass runs whatever this is set to.
    """
    data = causal_data()
    nuisance = replace(nuisances(g_hat, q_hat), reduced=fitted(g_hat, q_hat))
    _, fluctuation = solve_with_reduction(
        data,
        nuisance,
        "mean",
        SPEC,
        reduction=ReductionSpec(refit=refit_closure(data, counter), guard=guard),
        bounds=INERT_BOUNDS,
        nuisance_bound=NUISANCE_BOUND,
        scaled=nuisance.scaler.scale(data.outcome),
        weights=data.weights,
        observed=data.observed,
        max_outer=max_outer,
    )
    return fluctuation


def plain(g_hat: np.ndarray, q_hat: np.ndarray) -> Fluctuation:
    """The ordinary single-equation targeting step, for the comparisons that need one."""
    data = causal_data()
    nuisance = nuisances(g_hat, q_hat)
    submodel = build_submodel(
        data, nuisance, "mean", bounds=INERT_BOUNDS, nuisance_bound=NUISANCE_BOUND
    )
    return solve_submodel(
        nuisance.scaler.scale(data.outcome),
        nuisance.outcome,
        submodel,
        data.weights,
        data.observed,
        SPEC,
    )


class TestAllThreeEquationsAreSolved:
    """The point of the loop, and the thing a stale-score test would let through."""

    def test_every_score_reaches_the_tolerance(self) -> None:
        fluctuation = alternate(WRONG_G, WRONG_Q)
        reduction = fluctuation.reduction
        mechanism = fluctuation.mechanism

        assert fluctuation.relative_score_norm <= SPEC.tol
        assert reduction.relative_score <= SPEC.tol
        assert mechanism.relative_score <= SPEC.tol
        assert reduction.converged and reduction.failure is None

    def test_the_scores_it_reports_are_the_ones_at_the_pair_it_exits_at(self) -> None:
        r"""Recomputed rather than remembered, which is the whole of the stale-score trap.

        Equation (10) is solved and then equation (8) moves :math:`\bar Q^*` underneath it;
        equation (9)'s covariate reads a :math:`Q_r` refitted after both.  A loop reporting
        the scores where they were *solved* would exit having solved one equation and left
        two open, and every number it reported would look converged.
        """
        fluctuation = alternate(WRONG_G, WRONG_Q)
        reduction = fluctuation.reduction
        data = causal_data()

        # The outcome is binary here, so the scaler is the identity and this is the
        # scaled outcome the fluctuation was solved against.
        scaled = data.outcome
        submodel = reduced_outcome_submodel(data.treatment, reduction.reduced, bounds=INERT_BOUNDS)
        recomputed = score_columns(
            scaled,
            fluctuation.targeted.observed,
            submodel.observed,
            data.weights,
            np.asarray(data.observed, dtype=bool),
        )
        np.testing.assert_allclose(reduction.score, recomputed, rtol=0, atol=1e-14)

        indicator = (np.asarray(data.treatment, dtype=float) == 1.0).astype(float)
        covariate = reduced_mechanism_covariate(
            reduction.reduced, fluctuation.mechanism.propensity, bounds=INERT_BOUNDS
        )
        mechanism_score = np.mean(
            data.weights[:, None]
            * covariate
            * (indicator - fluctuation.mechanism.propensity)[:, None],
            axis=0,
        )
        np.testing.assert_allclose(fluctuation.mechanism.score, mechanism_score, rtol=0, atol=1e-14)

    def test_it_terminated_on_its_own(self) -> None:
        """Not on the outer cap, which would make the reported scores a truncation."""
        reduction = alternate(WRONG_G, WRONG_Q).reduction
        assert 1 <= reduction.n_outer < 50


class TestHowTheLoopExited:
    """Which of the three exits fired -- a fact nothing else on the record carries.

    ``rounds`` cannot separate a stall from a cap without ``max_outer``, which is a function
    default rather than a field.  And ``failure`` answers a different question: it is set
    from the *closing pass's* scores against a statistical threshold, without ever reading
    the round count.  The two therefore come apart in both directions, which is why one
    cannot stand in for the other and why the claim "such a fit runs to the outer cap" had
    nothing to be checked against before this was recorded.

    """

    def test_a_pair_that_settles_exits_on_the_tolerance(self) -> None:
        assert alternate(WRONG_G, WRONG_Q).reduction.exit_reason == "tolerance"

    def test_a_loop_that_runs_out_of_rounds_says_cap_where_failure_says_nothing(self) -> None:
        """The two disagreeing on one fit is the point, not an artefact of this one.

        Capped at a single refitting round the loop exits with rounds left unrun, and the
        closing pass then drives all three scores well under ``_UNSOLVED`` -- so ``failure``
        is ``None`` and ``converged`` is ``True`` on a fit that never terminated on its own.
        A reader inferring the cap from either of those would infer the opposite.
        """
        reduction = alternate(WRONG_G, WRONG_Q, max_outer=1).reduction

        assert reduction.exit_reason == "cap"
        assert reduction.n_outer == 1
        assert reduction.failure is None

    @pytest.mark.parametrize("max_outer", [1, 2, 50])
    def test_without_the_closing_pass_the_scores_would_fail(self, max_outer: int) -> None:
        """The pass is load-bearing on **every** fit here, not only on a capped one.

        "Remove the closing pass and the scores fail" is checkable off the record rather than
        by patching the function out, which is the better instrument because patching would
        have to rebuild the record the pass returns and could only be wrong in its own way.
        :attr:`ReductionFluctuation.trace` carries one row per **refitting** round and then
        one final row for the pass, so the loop's own last row *is* the state a fit without
        the pass would report -- and each row is ``(round, outcome, reduced, mechanism,
        joint)``, so the worst of the three scores is ``max(row[1:4])``.

        Measured across the cap: the loop's last row is ``4.4e-02`` at one round, ``3.7e-04``
        at two and ``2.2e-06`` at its own natural exit -- above :data:`_UNSOLVED` in all
        three -- against ``1.1e-11``, ``2.1e-10`` and ``5.4e-11`` after the pass.  So even the
        loop that terminated on its own tolerance leaves equations the reported curve would
        not satisfy, which is the whole reason the alternation does not simply stop.

        The reason is structural rather than a matter of tuning: the loop solves equation (9)
        at the *previous* round's reductions and equation (10) at the current round's first
        refit, then refits once more before the record is built -- so neither extra equation
        is ever solved at the arrays the curve is finally built from.
        """
        reduction = alternate(WRONG_G, WRONG_Q, max_outer=max_outer).reduction
        *loop, closing = reduction.trace

        assert len(loop) == reduction.rounds, "the trace's shape is not one row per round"
        assert max(loop[-1][1:4]) > _UNSOLVED, (
            "the loop's own exit already satisfies the equations, so this fixture cannot "
            "see whether the closing pass does anything"
        )
        assert max(closing[1:4]) <= _UNSOLVED
        assert reduction.failure is None

    def test_the_closing_pass_reports_its_own_cap_separately(self) -> None:
        """Equation (9)'s stage stops on ``max_steps`` or on the tolerance, and says which.

        Its covariate reads the mechanism it tilts, so each solve leaves a residual at the
        post-tilt covariate that iterating shrinks without removing.  Whether twenty steps
        were enough is therefore a property of the fit rather than a constant, and the flag
        is asserted here against the score it is a statement about -- at two refitting rounds
        the stage lands at ``2.1e-10`` and is capped, and at the loop's own exit it reaches
        ``4.2e-12`` and is not.
        """
        capped = alternate(WRONG_G, WRONG_Q, max_outer=2)
        settled = alternate(WRONG_G, WRONG_Q)

        assert capped.reduction.closing_capped
        assert capped.mechanism.relative_score > SPEC.tol
        assert not settled.reduction.closing_capped
        assert settled.mechanism.relative_score <= SPEC.tol


def _bernoulli(y, p, weights):
    return weights @ (y * np.log(p) + (1 - y) * np.log1p(-p))


def _score_norms(design, residual, weights):
    weighted = weights[:, None] * design
    absolute = np.abs((weighted * residual[:, None]).mean(axis=0))
    scale = np.mean(np.abs(weighted), axis=0)
    return np.max(absolute / np.maximum(scale, 1e-300)), np.max(absolute)


def _audit_exit(record, spec, rows, n, cap):
    """Predict the first exit independently, excluding the closing row."""
    prior = []
    for i, (value, scores) in enumerate(rows):
        relative, absolute = np.asarray(scores).T
        np.testing.assert_allclose(record.trace[i][1:4], relative, rtol=1e-10, atol=1e-13)
        met = (relative <= spec.tol) | (absolute <= 1e-3 / n)
        if spec.stopping == "sample_size":
            # Independent units, span two and a threshold of 1/n for each column.
            ratio = absolute[0] * 2 * n
            assert record.rule_trace[i][0] == pytest.approx(ratio, rel=1e-10, abs=1e-11)
            met[0] = ratio <= 1
            relative[0] = spec.tol * ratio
        worst = max(relative)
        if all(met):
            expected = "tolerance"
        elif (
            prior
            and value - rows[i - 1][0] <= spec.tol * (1 + abs(value))
            and worst > 0.95 * min(prior)
        ):
            expected = "stall"
        elif i + 1 == cap:
            expected = "cap"
        else:
            prior.append(worst)
            continue
        assert (record.rounds, record.exit_reason) == (i + 1, expected)
        return
    pytest.fail("the loop stopped before any exit condition held")


class TestRoundObjectives:
    """The trace reads the final solve of each round and the closing solve once."""

    @pytest.mark.parametrize(
        ("order", "guard", "options"),
        [
            (order, guard, {"fluctuation": kind})
            for order in ("drtmle", "benkeser")
            for guard in (BOTH, ("g",), ("Q",))
            for kind in ("logistic", "linear")
        ]
        + [
            ("benkeser", BOTH, {"iterate": "best", "step_bound": 0.3, "step_search": False}),
            ("drtmle", ("Q",), {"step_bound": 0.02}),
            ("benkeser", BOTH, {"targeting": "one_step", "step_size": 0.01, "tol": 1e-5}),
            ("benkeser", BOTH, {"stopping": "sample_size"}),
        ],
    )
    def test_each_endpoint(self, monkeypatch, order, guard, options):
        data = causal_data()
        initial = replace(nuisances(WRONG_G, WRONG_Q), reduced=fitted(WRONG_G, WRONG_Q))
        # With guard g the closing design has overlapping columns, which weighted
        # logistic targeting refuses. Linear fits always use the original weights.
        spec = TargetingSpec(target_weights="g" not in guard, max_iter=2, **options)
        stop = StopContext(None, 2.0) if spec.stopping == "sample_size" else None
        treatment = np.asarray(data.treatment, dtype=float)
        refits = {"qr": [], "gr1": []}
        refit = refit_closure(data)

        def capture(current, families):
            fresh, companion, slabs = refit(current, families)
            refits[families[0]].append(fresh)
            return fresh, companion, slabs

        weights = np.linspace(0.25, 2, data.n)
        mask = np.arange(data.n) % 7 != 0
        scaled = 0.1 + 0.8 * data.outcome
        outcomes = []
        mechanisms = []
        outcome_solve = targeting._solve_reduction_outcome
        mechanism_solve = targeting._solve_reduced_mechanism

        def outcome(y, offset, design, w, observed, *args, **kwargs):
            fit = outcome_solve(y, offset, design, w, observed, *args, **kwargs)
            q = fit.targeted.observed[mask]
            if spec.fluctuation == "linear":
                value = -0.5 * (weights[mask] @ (scaled[mask] - q) ** 2)
            else:
                mass = weights[mask]
                if spec.target_weights:
                    mass = mass * np.abs(design.observed[mask]).sum(axis=1)
                value = _bernoulli(scaled[mask], q, mass)
            assert fit.loglik == pytest.approx(value, rel=1e-12)
            outcomes.append((fit.targeted.observed, value))
            return fit

        def mechanism(*args, **kwargs):
            fit = mechanism_solve(*args, **kwargs)
            value = _bernoulli(np.asarray(data.treatment, dtype=float), fit.propensity, weights)
            mechanisms.append((fit.propensity, value))
            return fit

        monkeypatch.setattr(targeting, "_solve_reduction_outcome", outcome)
        monkeypatch.setattr(targeting, "_solve_reduced_mechanism", mechanism)
        _, fit = solve_with_reduction(
            data,
            initial,
            "mean",
            spec,
            reduction=ReductionSpec(refit=capture, guard=guard, order=order),
            bounds=INERT_BOUNDS,
            nuisance_bound=NUISANCE_BOUND,
            scaled=scaled,
            weights=weights,
            observed=mask,
            stop=stop,
            max_outer=3,
            warn=False,
        )
        # Skip the initial solve, then count either one or two outcome moves per
        # round. Closing can take several mechanism steps before its one outcome move.
        rounds = fit.reduction.rounds
        width = 2 if "g" in guard else 1
        assert len(outcomes) == rounds * width + 2
        assert len(fit.reduction.trace) == rounds + 1
        rows = []
        for i, row in enumerate(fit.reduction.trace):
            index = (i + 1) * width if i < rounds else -1
            q, expected = outcomes[index]
            g = initial.propensity.arm(1.0)
            if "Q" in guard:
                g, term = mechanisms[i if i < rounds else -1]
                expected += term
            assert row[4] == pytest.approx(expected, rel=1e-12)
            if i == rounds:
                continue
            # Rebuild the score designs from the refitted families at the round's
            # final pair, even when the outcome solve used the previous mechanism.
            h = np.column_stack(((1 - treatment) / (1 - g), treatment / g))
            primary = _score_norms(h, scaled - q, weights * mask)
            extra = mechanism_score = (0.0, 0.0)
            if "g" in guard:
                design = reduced_outcome_submodel(
                    treatment, refits["gr1"][i], bounds=INERT_BOUNDS, propensity=g
                )
                extra = _score_norms(design.observed, scaled - q, weights * mask)
            if "Q" in guard:
                columns = reduced_mechanism_covariate(refits["qr"][i], g, bounds=INERT_BOUNDS)
                mechanism_score = _score_norms(columns, treatment - g, weights)
            rows.append((expected, (primary, extra, mechanism_score)))
        _audit_exit(fit.reduction, spec, rows, data.n, cap=3)
        np.testing.assert_array_equal(fit.targeted.observed, outcomes[-1][0])
        assert fit.loglik == pytest.approx(outcomes[-1][1], rel=1e-12)
        if "Q" in guard:
            assert fit.mechanism.loglik == pytest.approx(mechanisms[-1][1], rel=1e-12)

    def test_best_iterate_objective_differs_from_the_last(self):
        # The overshooting fixed-step walk also used in test_best_iterate.
        s = bounded.setting(seed=3)
        design = mean_submodel(s["a"], s["g1"])
        args = (s["y"], s["initial"], design, s["ones"], np.ones(s["n"], dtype=bool))
        spec = TargetingSpec(step_bound=0.3, step_search=False, max_iter=12)
        last = solve_submodel(*args, spec, warn=False)
        best = targeting._solve_reduction_outcome(*args, replace(spec, iterate="best"), warn=False)
        assert best.best_iterate < best.n_iter == last.n_iter
        expected = _bernoulli(s["y"], best.targeted.observed, s["ones"])
        assert abs(expected - _bernoulli(s["y"], last.targeted.observed, s["ones"])) > 1e-6
        assert best.loglik == pytest.approx(expected, rel=1e-12)

    def test_changing_mechanism_and_best_previous_score_decide_different_rounds(self, monkeypatch):
        """Ignoring the mechanism stalls at two. Using the last score misses the stall at three."""
        data = causal_data()
        a = np.asarray(data.treatment, dtype=float)
        y = np.full(data.n, 0.9)
        w = np.ones(data.n)
        # Two independent, nearly constant columns keep the mechanism score
        # below the outcome score throughout these controlled outer updates.
        qr = np.column_stack((0.5 * w, 0.5 + 0.05 * (law.frame()["W"].to_numpy() == 0)))
        fixed = replace(fitted(WRONG_G, WRONG_Q), qr=qr)
        initial = replace(nuisances(WRONG_G, WRONG_Q), reduced=fixed)
        q = [np.full(data.n, p) for p in (0.4, 0.3, 0.35)]
        g = [np.full(data.n, p) for p in (0.05, 0.43, 0.1)]
        outcomes = [_bernoulli(y, p, w) for p in q]
        totals = [value + _bernoulli(a, p, w) for value, p in zip(outcomes, g, strict=True)]
        assert outcomes[1] < outcomes[0]
        assert totals[1] > totals[0] + SPEC.tol * (1 + abs(totals[1]))
        assert totals[2] < totals[1]

        # Keep the initial and closing solves, the score restatements and the
        # stopping logic intact. Only the outer move endpoints are prescribed.
        outcome_moves = iter([None, *q])
        mechanism_moves = iter(g)
        solve_mechanism = targeting._solve_reduced_mechanism

        def move_outcome(*args, **kwargs):
            fit = solve_submodel(*args, **kwargs)
            p = next(outcome_moves, None)
            if p is None:
                return fit
            return replace(
                fit, targeted=fit.targeted.map_arms(lambda _: p), loglik=_bernoulli(y, p, w)
            )

        def move_mechanism(*args, **kwargs):
            fit = solve_mechanism(*args, **kwargs)
            p = next(mechanism_moves, None)
            if p is None:
                return fit
            return replace(fit, propensity=p, loglik=_bernoulli(a, p, w))

        monkeypatch.setattr(targeting, "solve_submodel", move_outcome)
        monkeypatch.setattr(targeting, "_solve_reduced_mechanism", move_mechanism)
        _, fit = solve_with_reduction(
            data,
            initial,
            "mean",
            SPEC,
            reduction=ReductionSpec(refit=lambda *_: (fixed, (), ()), guard=("Q",)),
            bounds=INERT_BOUNDS,
            nuisance_bound=NUISANCE_BOUND,
            scaled=y,
            weights=w,
            observed=data.observed,
            max_outer=4,
            warn=False,
        )
        assert (fit.reduction.rounds, fit.reduction.exit_reason) == (3, "stall")
        rows = fit.reduction.trace[:-1]
        np.testing.assert_allclose([r[4] for r in rows], totals, rtol=1e-12)
        worst = [max(r[1:4]) for r in rows]
        np.testing.assert_allclose(worst, [0.5, 0.6, 0.55], rtol=1e-12)
        assert 0.95 * worst[0] < worst[2] <= 0.95 * worst[1]

    def test_shrinkage_changes_the_newton_objective(self):
        data = causal_data()
        initial = nuisances(WRONG_G, WRONG_Q)
        design = build_submodel(
            data, initial, "mean", bounds=INERT_BOUNDS, nuisance_bound=NUISANCE_BOUND
        )
        y = np.full(data.n, 0.9)
        args = (
            y,
            initial.outcome,
            design,
            data.weights,
            data.observed,
            TargetingSpec(alpha=0.55, max_iter=1),
        )
        raw = solve_submodel(*args, warn=False)
        fit = targeting._solve_reduction_outcome(*args, warn=False)
        np.testing.assert_array_equal(fit.targeted.observed, raw.targeted.observed)
        assert np.all(fit.targeted.observed == 0.55)
        expected = _bernoulli(y, fit.targeted.observed, data.weights)
        assert abs(raw.loglik - expected) > 1
        assert fit.loglik == pytest.approx(expected, rel=1e-12)

    def test_nonfinite_observed_prediction_is_rejected(self, monkeypatch):
        data = causal_data()
        initial = nuisances(WRONG_G, WRONG_Q)
        design = build_submodel(
            data, initial, "mean", bounds=INERT_BOUNDS, nuisance_bound=NUISANCE_BOUND
        )
        args = (data.outcome, initial.outcome, design, data.weights, data.observed, SPEC)
        raw = solve_submodel(*args, warn=False)
        invalid = raw.targeted.map_arms(lambda values: np.full_like(values, np.nan))
        monkeypatch.setattr(
            targeting, "solve_submodel", lambda *a, **kw: replace(raw, targeted=invalid)
        )
        with pytest.raises(ValueError, match="invalid reduction outcome"):
            targeting._solve_reduction_outcome(*args, warn=False)

    def test_linear_endpoint_keeps_predictions_above_one(self):
        data = causal_data()
        initial = nuisances(WRONG_G, WRONG_Q)
        design = build_submodel(
            data, initial, "mean", bounds=INERT_BOUNDS, nuisance_bound=NUISANCE_BOUND
        )
        y = np.ones(data.n)
        with pytest.warns(UserWarning, match="linear fluctuation produced"):
            fit = targeting._solve_reduction_outcome(
                y,
                initial.outcome,
                design,
                data.weights,
                data.observed,
                TargetingSpec(fluctuation="linear"),
                warn=False,
            )
        q = fit.targeted.observed
        assert q.max() > 1
        assert fit.loglik == pytest.approx(-0.5 * (data.weights @ (y - q) ** 2), rel=1e-12)

    @pytest.mark.parametrize(
        ("second_8", "second_10", "exit_reason"),
        [(0.12, 0.2001, "stall"), (0.10, 0.201, "cap")],
    )
    def test_only_the_last_update_decides_progress(
        self, monkeypatch, second_8, second_10, exit_reason
    ):
        """Control the two outcome moves while the loop restates both scores itself.

        Both endpoints improve by too little in score to pass the five percent test.
        The likelihood at (8) would make the opposite decision in each case.
        """
        data = causal_data()
        initial = replace(nuisances(WRONG_G, WRONG_Q), reduced=fitted(WRONG_G, WRONG_Q))
        weights = np.ones(data.n)
        y = np.full(data.n, 0.8)
        spec = TargetingSpec(tol=0.001)
        moves = iter([0.15, 0.1, 0.2, second_8, second_10])

        def objective(p):
            return _bernoulli(y, np.full(data.n, p), weights)

        def controlled_move(*args, **kwargs):
            result = solve_submodel(*args, **kwargs)
            p = next(moves, None)
            if p is None:
                # Leave the closing solve alone and check its starting predictions.
                np.testing.assert_array_equal(args[1].observed, np.full(data.n, second_10))
                return result
            targeted = result.targeted.map_arms(lambda values: np.full_like(values, p))
            return replace(result, targeted=targeted, loglik=objective(p))

        monkeypatch.setattr(targeting, "solve_submodel", controlled_move)
        _, fit = solve_with_reduction(
            data,
            initial,
            "mean",
            spec,
            reduction=ReductionSpec(refit=refit_closure(data), guard=("g",), order="benkeser"),
            bounds=INERT_BOUNDS,
            nuisance_bound=NUISANCE_BOUND,
            scaled=y,
            weights=weights,
            observed=data.observed,
            max_outer=2,
            warn=False,
        )
        first, second, closing = fit.reduction.trace
        assert max(second[1:4]) > 0.95 * max(first[1:4]) > spec.tol
        assert first[4] == pytest.approx(objective(0.2), rel=1e-12)
        assert second[4] == pytest.approx(objective(second_10), rel=1e-12)
        assert closing[4] == pytest.approx(_bernoulli(y, fit.targeted.observed, weights), rel=1e-12)
        gain = second[4] - first[4]
        stale_gain = objective(second_8) - objective(0.1)
        assert gain > spec.tol
        assert (gain <= spec.tol * (1 + abs(second[4]))) == (exit_reason == "stall")
        assert (stale_gain <= spec.tol * (1 + abs(objective(second_8)))) != (exit_reason == "stall")
        assert fit.reduction.exit_reason == exit_reason

    def test_the_trace_is_monotone_on_the_interior_law(self) -> None:
        """Restarting each round at the original Q drops the second value on this law."""
        reduction = alternate(WRONG_G, WRONG_Q).reduction
        joint = [row[4] for row in reduction.trace]

        assert len(joint) >= 2, "one round cannot show a monotone sequence"
        assert all(later >= earlier - 1e-9 for earlier, later in pairwise(joint))


class TestTheReductionsAreRefittedInsideTheLoop:
    """Seam 5, decided in favour of the source: the equations are stated at starred values."""

    def test_it_refits_against_the_targeted_pair(self) -> None:
        seen: list[NuisanceEstimates] = []
        data = causal_data()
        initial = replace(nuisances(WRONG_G, WRONG_Q), reduced=fitted(WRONG_G, WRONG_Q))
        _, fluctuation = solve_with_reduction(
            data,
            initial,
            "mean",
            SPEC,
            reduction=ReductionSpec(refit=refit_closure(data, seen), guard=BOTH),
            bounds=INERT_BOUNDS,
            nuisance_bound=NUISANCE_BOUND,
            scaled=initial.scaler.scale(data.outcome),
            weights=data.weights,
            observed=data.observed,
        )

        assert len(seen) >= 2, "both guards refit, so a round makes more than one call"
        # And the closing pass refits nothing -- that is the whole of what makes it a
        # *closing* pass rather than another round. Counted rather than assumed: a refit in
        # there would move the arrays out from under the equations it exists to solve at.
        assert len(seen) == 2 * fluctuation.reduction.n_outer
        for handed in seen:
            assert not np.allclose(handed.outcome.arms[1.0], initial.outcome.arms[1.0])
            assert not np.allclose(handed.propensity.arm(1.0), initial.propensity.arm(1.0))
        # And the split travels with them, which is what `fit_reduced` takes a whole
        # NuisanceEstimates for rather than two arrays.
        assert all(handed.folds is initial.folds for handed in seen)

        assert not np.allclose(fluctuation.reduction.reduced.qr, initial.reduced.qr)

    def test_the_reported_reductions_are_the_refitted_ones(self) -> None:
        """``result.nuisance.reduced`` keeps the initial fit, exactly as the mechanism does."""
        data = causal_data()
        nuisance = replace(nuisances(WRONG_G, WRONG_Q), reduced=fitted(WRONG_G, WRONG_Q))
        _, fluctuation = solve_with_reduction(
            data,
            nuisance,
            "mean",
            SPEC,
            reduction=ReductionSpec(refit=refit_closure(data), guard=BOTH),
            bounds=INERT_BOUNDS,
            nuisance_bound=NUISANCE_BOUND,
            scaled=nuisance.scaler.scale(data.outcome),
            weights=data.weights,
            observed=data.observed,
        )

        assert fluctuation.reduction.reduced is not nuisance.reduced
        np.testing.assert_array_equal(nuisance.reduced.qr, fitted(WRONG_G, WRONG_Q).qr)
        np.testing.assert_array_equal(
            nuisance.propensity.arm(1.0), nuisances(WRONG_G, WRONG_Q).propensity.arm(1.0)
        )

    @pytest.mark.parametrize(
        ("guard", "columns_per_round"),
        [
            (BOTH, 6),
            (("Q",), 2),
            (("g",), 4),
        ],
    )
    def test_each_round_fits_only_the_families_its_guard_consumes(
        self, monkeypatch, guard, columns_per_round
    ) -> None:
        """Two arms times one Qr or two reduced-mechanism families, never both twice."""
        from cleverly.estimators import reduced as reduced_module

        calls = 0
        original = reduced_module._reduced_column

        def counted(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(reduced_module, "_reduced_column", counted)
        fluctuation = alternate(WRONG_G, WRONG_Q, guard=guard)

        initial_columns = 3 * len(ARMS)
        assert calls == initial_columns + columns_per_round * fluctuation.reduction.rounds


class TestTheGuardSelectsTheEquations:
    """``drtmle``'s vocabulary, crossed: ``"Q"`` moves ``g`` and ``"g"`` moves ``Qbar``."""

    def test_guarding_against_a_wrong_outcome_regression_fluctuates_the_mechanism(self) -> None:
        fluctuation = alternate(WRONG_G, WRONG_Q, guard=("Q",))
        initial = nuisances(WRONG_G, WRONG_Q).propensity.arm(1.0)

        assert fluctuation.mechanism is not None
        assert not np.allclose(fluctuation.mechanism.propensity, initial)
        assert fluctuation.reduction.epsilon.size == 0, "equation (10) was not asked for"

    def test_guarding_against_a_wrong_mechanism_fluctuates_the_outcome_regression(self) -> None:
        fluctuation = alternate(WRONG_G, WRONG_Q, guard=("g",))
        reduction = fluctuation.reduction

        assert fluctuation.mechanism is None
        assert reduction.epsilon.size == 2
        # The regression moved, and the equation that moved it started somewhere. Neither
        # is a statement about `epsilon`, which is the *last round's* step and is near zero
        # at any converged fixed point -- see `ReductionFluctuation`.
        assert not np.allclose(
            fluctuation.targeted.arms[1.0], plain(WRONG_G, WRONG_Q).targeted.arms[1.0]
        )
        assert np.max(np.abs(reduction.score_initial)) > 1e-4
        assert np.max(np.abs(reduction.score)) < 1e-10
        assert reduction.trace[0][2] > reduction.trace[-1][2]

    def test_both_guards_solve_both(self) -> None:
        fluctuation = alternate(WRONG_G, WRONG_Q, guard=BOTH)

        assert fluctuation.mechanism is not None
        assert fluctuation.reduction.guard == BOTH
        assert fluctuation.reduction.names == ("h_dr0", "h_dr1")


class TestAtTheTruthItIsAPlainTMLE:
    r""":math:`Q_r \equiv g_{r,2} \equiv 0`, so both extra equations are already solved.

    Which is why the exact-law instruments this package leans on elsewhere cannot see what
    this estimator buys: they can only check that it has not broken the ordinary path.
    """

    def test_both_extra_coefficients_are_zero(self) -> None:
        fluctuation = alternate(law.G, law.Q)

        np.testing.assert_allclose(fluctuation.mechanism.epsilon, 0.0, atol=1e-14)
        np.testing.assert_allclose(fluctuation.reduction.epsilon, 0.0, atol=1e-14)
        np.testing.assert_array_equal(
            fluctuation.mechanism.propensity, nuisances(law.G, law.Q).propensity.arm(1.0)
        )

    def test_the_targeted_regression_is_the_plain_one(self) -> None:
        fluctuation = alternate(law.G, law.Q)
        once = plain(law.G, law.Q)

        for arm in ARMS:
            np.testing.assert_allclose(
                fluctuation.targeted.arms[arm], once.targeted.arms[arm], rtol=0, atol=1e-15
            )


class TestTheRefusals:
    def test_it_refuses_nuisances_with_no_reductions(self) -> None:
        data = causal_data()
        with pytest.raises(ValueError, match="reduced-dimension regressions"):
            solve_with_reduction(
                data,
                nuisances(WRONG_G, WRONG_Q),
                "mean",
                SPEC,
                reduction=ReductionSpec(refit=refit_closure(data)),
                bounds=INERT_BOUNDS,
                nuisance_bound=NUISANCE_BOUND,
                scaled=data.outcome,
                weights=data.weights,
                observed=data.observed,
            )

    def test_an_empty_guard_is_a_plain_tmle_and_must_not_arrive_here(self) -> None:
        """A fit wanting one carries no reductions at all, which is bit for bit the old path."""
        with pytest.raises(ValueError, match="empty guard"):
            alternate(WRONG_G, WRONG_Q, guard=())

    def test_inconsistent_data_and_nuisance_arms_are_refused(self) -> None:
        data = causal_data()
        three = replace(
            nuisances(WRONG_G, WRONG_Q),
            propensity=Propensity(np.full((law.N, 3), 1 / 3), (0.0, 1.0, 2.0)),
            reduced=ReducedSet(
                qr=np.zeros((law.N, 3)),
                gr1=np.full((law.N, 3), 0.3),
                gr2=np.zeros((law.N, 3)),
                arms=(0.0, 1.0, 2.0),
                g_bounds=INERT_BOUNDS,
            ),
        )
        with pytest.raises(ValueError, match="the two must describe the same ones"):
            solve_with_reduction(
                data,
                three,
                "mean",
                SPEC,
                reduction=ReductionSpec(refit=refit_closure(data)),
                bounds=INERT_BOUNDS,
                nuisance_bound=NUISANCE_BOUND,
                scaled=data.outcome,
                weights=data.weights,
                observed=data.observed,
            )


class TestTheDispatchPredicate:
    """Keyed on the nuisances, because the group is still ``"mean"``."""

    def test_it_reads_the_nuisances_rather_than_the_group_name(self) -> None:
        plain_nuisance = nuisances(WRONG_G, WRONG_Q)
        carrying = replace(plain_nuisance, reduced=fitted(WRONG_G, WRONG_Q))

        assert not needs_reduction(plain_nuisance, "mean")
        assert needs_reduction(carrying, "mean")
        # Every other group has no reduced-regression derivation behind it, and a fit that
        # reported one would be reporting a parameter nothing has derived.
        assert not needs_reduction(carrying, "att")
        assert not needs_reduction(carrying, "msm")
