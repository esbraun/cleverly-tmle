"""Deep rows of the continuous-time engine: survivals that underflow double precision.

An extrapolating hazard fit can take a unit's product-limit survival at its counterfactual arm,
or after it left follow-up, below 1e-308, where it reads zero.  The clever covariate's quotient
and the residual ratio then read 0 / 0.  On such a *deep* row the engine computes the quotient by
a recurrence that holds no survival, divides the residual ratio only where its numerator is
nonzero, and refuses a fit only where a nonzero residual would divide by a survival below
``SURVIVAL_UNDERFLOW``: at the arm a unit received, by its own observed time
(``cleverly.survival._targeting`` module docstring).

The witnesses compare each quantity on deep rows with an evaluation in decimal arithmetic whose
exponent range does not underflow, from the same float jumps.  The jumps vary over time and the
three causes differ, so a recurrence that used a constant factor, a factor one time off, or one
cause's own jump in place of the all-cause jump would fail.  Ordinary rows keep the old
expressions bit for bit.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from decimal import Decimal, localcontext
from functools import partial
from typing import Any, ClassVar

import numpy as np
import pytest
from sklearn.base import BaseEstimator

from cleverly.exceptions import DataError, PositivityWarning
from cleverly.survival import CoxHazard, _chunked, _memory, engine
from cleverly.survival import _targeting as T
from cleverly.survival.data import ContinuousSurvivalData

from . import _continuous_dense_reference as dense
from ._continuous_blocks_support import estimator, law

J, N, M = 3, 4, 100
#: Deep rows: units 0 and 1 at their counterfactual arm 0, unit 2 at its received arm 0 after
#: its own time.  Unit 3 and every arm-1 row are ordinary.
ARM = np.array([1, 1, 0, 0])
#: Each unit's own grid position and its event cause (0 for censored).
OWN = np.array([30, 50, 10, 70])
CAUSE = np.array([1, 0, 2, 3])
DEEP = ((0, 0), (0, 1), (0, 2))


def _decimal(value: float) -> Decimal:
    return Decimal(float(value))


def _context() -> Any:
    return localcontext(prec=60, Emin=-(10**7), Emax=10**7)


def _paths(seed: int = 3) -> np.ndarray:
    """``(2, J, N, M)`` jumps: three unequal causes everywhere, varying over time.

    On the deep rows, every even position from 20 on carries a combined jump of
    ``1 - 10**-u`` with ``u`` drawn in ``[7.5, 9]``, so the survival falls to zero near
    position 92 while the factors keep varying.
    """
    rng = np.random.default_rng(seed)
    dlam = rng.uniform(0.01, 0.25, size=(2, J, N, M)) * np.array([1.0, 0.6, 0.3])[:, None, None]
    for a, i in DEEP:
        for m in range(20, M, 2):
            share = rng.dirichlet(np.ones(J))
            dlam[a, :, i, m] = share * (1.0 - 10.0 ** -rng.uniform(7.5, 9.0))
    return dlam


def _problem(dlam: np.ndarray, rows: np.ndarray | None = None) -> T.Problem:
    """The fixed inputs of the four units, with a point row and a restricted-mean row."""
    grid = 0.1 * np.arange(1, M + 1)
    at_risk = np.arange(M)[None, :] <= OWN[:, None]
    events = np.zeros((J, N, M), dtype=bool)
    for i in range(N):
        if CAUSE[i]:
            events[CAUSE[i] - 1, i, OWN[i]] = True
    rng = np.random.default_rng(11)
    weight = rng.uniform(1.0, 3.0, size=(2, N, M))
    if rows is None:
        rows = np.vstack(
            [T.point_weights(np.array([95]), M), T.restricted_weights(grid, 8.0) / 8.0]
        )
    return T.Problem(ARM, at_risk, events, weight, rows)


def _factors(dlam: np.ndarray) -> np.ndarray:
    """``(2, N, M)`` the survival's own factors ``1 - dLambda``, as ``curves`` forms them."""
    return 1.0 - dlam.sum(axis=1)


def _exact_survival(factor: np.ndarray) -> list[Decimal]:
    out, s = [], Decimal(1)
    for f in factor:
        s *= _decimal(f)
        out.append(s)
    return out


def _exact_quotient(factor: np.ndarray, weighted: np.ndarray) -> list[Decimal]:
    """:math:`H(u_k) = \\sum_{s > k} x_s\\, S(u_{s-1}) / S(u_k)`, summed term by term."""
    f = [_decimal(v) for v in factor]
    x = [_decimal(v) for v in weighted]
    out = []
    for k in range(len(x)):
        total, ratio = Decimal(0), Decimal(1)
        for s in range(k + 1, len(x)):
            if s > k + 1:
                ratio *= f[s - 1]
            total += x[s] * ratio
        out.append(total)
    return out


def _close(actual: np.ndarray, exact: list[Decimal], rtol: float = 1e-12) -> None:
    expected = np.array([float(v) for v in exact])
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=1e-300)


def _old_quotient(survival: np.ndarray, dlam_cause: np.ndarray, tail: np.ndarray) -> np.ndarray:
    """The expression every row took before deep rows existed."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return T._after(tail * T._before(survival) * dlam_cause) / survival


def test_the_witness_rows_are_deep_and_the_old_quotient_fails_there() -> None:
    dlam = _paths()
    survival, _ = T.curves(dlam)
    deep = T.deep_rows(survival)
    assert {tuple(pair) for pair in np.argwhere(deep)} == set(DEEP)
    assert (survival[0, :3, -1] == 0.0).all()
    # The deep row at the received arm is ordinary up to its own time.
    assert survival[0, 2, OWN[2]] > 1e-8
    tail = np.cumsum(np.ones(M)[::-1])[::-1]
    assert np.isnan(_old_quotient(survival[0], dlam[0, 0], tail[None, :])[:3]).any()


def test_the_quotient_of_a_deep_row_is_exact() -> None:
    dlam = _paths()
    survival, _ = T.curves(dlam)
    factor = _factors(dlam)
    rng = np.random.default_rng(5)
    tail = np.cumsum(rng.uniform(0.0, 1.0, M)[::-1])[::-1]
    with _context():
        for a in (0, 1):
            for j in range(J):
                stable = T.conditional_risk(survival[a], dlam[a, j], tail[None, :], dlam[a])
                for i in range(N):
                    exact = _exact_quotient(factor[a, i], tail * dlam[a, j, i])
                    _close(stable[i], exact)


def test_the_martingale_rows_broadcast_the_recurrence_over_the_weight_rows() -> None:
    """``_martingale_block`` calls the quotient with ``(Q, 1, M)`` weights and ``(1, b, M)``
    survival: the deep rows are read over the units and the recurrence runs for each row."""
    dlam = _paths()
    survival, _ = T.curves(dlam)
    factor = _factors(dlam)
    tail = np.cumsum(_problem(dlam).target_weights[:, ::-1], axis=1)[:, ::-1]
    with _context():
        for j in range(J):
            stable = T.conditional_risk(
                survival[0][None], dlam[0, j][None], tail[:, None, :], dlam[0][:, None]
            )
            assert stable.shape == (2, N, M)
            for q in range(2):
                for i in range(N):
                    _close(stable[q, i], _exact_quotient(factor[0, i], tail[q] * dlam[0, j, i]))


def _exact_parts(problem: T.Problem, dlam: np.ndarray) -> np.ndarray:
    """``(N, P)`` the score parts of ``evaluate_rows`` in decimal arithmetic."""
    Q = problem.n_rows
    factor = _factors(dlam)
    out = np.zeros((N, 2 * J * Q))
    for a in (0, 1):
        for i in range(N):
            survival = _exact_survival(factor[a, i])
            before = [Decimal(1), *survival[:-1]]
            mask = Decimal(int(problem.arm[i] == a))
            w = [_decimal(v) for v in problem.weight[a, i]]
            residual = [
                [
                    mask
                    * w[m]
                    * (
                        Decimal(int(problem.events[l, i, m]))
                        - Decimal(int(problem.at_risk[i, m])) * _decimal(dlam[a, l, i, m])
                    )
                    for m in range(M)
                ]
                for l in range(J)
            ]
            ratio = [
                (sum(residual[l][m] for l in range(J)) / survival[m])
                if any(residual[l][m] != 0 for l in range(J))
                else Decimal(0)
                for m in range(M)
            ]
            cumulated, running = [], Decimal(0)
            for m in range(M):
                cumulated.append(running)
                running += ratio[m]
            for j in range(J):
                total, cum = Decimal(0), []
                for m in range(M):
                    total += residual[j][m] - before[m] * _decimal(dlam[a, j, i, m]) * cumulated[m]
                    cum.append(total)
                for q in range(Q):
                    p = (a * J + j) * Q + q
                    out[i, p] = float(
                        sum(_decimal(problem.target_weights[q, m]) * cum[m] for m in range(M))
                    )
    return out


def test_the_score_of_a_deep_row_is_exact() -> None:
    dlam = _paths()
    problem = _problem(dlam)
    survival, incidence = T.curves(dlam)
    parts, plugins = T.evaluate_rows(problem, dlam, survival, incidence)
    assert np.all(np.isfinite(parts)) and np.all(np.isfinite(plugins))
    with _context():
        exact = _exact_parts(problem, dlam)
    scale = float(np.max(np.abs(exact)))
    np.testing.assert_allclose(parts, exact, rtol=1e-10, atol=1e-12 * scale)


def _exact_moment(problem: T.Problem, dlam: np.ndarray, a: int) -> np.ndarray:
    """``(JQ, JQ)`` the martingale moment of arm ``a`` in decimal arithmetic."""
    Q = problem.n_rows
    factor = _factors(dlam)
    tail = np.cumsum(problem.target_weights[:, ::-1], axis=1)[:, ::-1]
    out = [[Decimal(0)] * (J * Q) for _ in range(J * Q)]
    for i in range(N):
        survival = _exact_survival(factor[a, i])
        before = [Decimal(1), *survival[:-1]]
        quotient = {
            (j, q): _exact_quotient(factor[a, i], tail[q] * dlam[a, j, i])
            for j in range(J)
            for q in range(Q)
        }
        for m in range(M):
            rho = before[m] * _decimal(problem.weight[a, i, m])
            jumps = [_decimal(dlam[a, l, i, m]) for l in range(J)]
            clever = [
                [
                    (_decimal(tail[q, m]) if l == j else Decimal(0)) - quotient[(j, q)][m]
                    for j in range(J)
                    for q in range(Q)
                ]
                for l in range(J)
            ]
            first = [sum(clever[l][p] * jumps[l] for l in range(J)) for p in range(J * Q)]
            for p in range(J * Q):
                for r in range(J * Q):
                    second = sum(clever[l][p] * clever[l][r] * jumps[l] for l in range(J))
                    out[p][r] += rho * (second - first[p] * first[r])
    return np.array([[float(v) for v in row] for row in out])


def test_the_martingale_moment_of_deep_rows_is_exact() -> None:
    dlam = _paths()
    problem = _problem(dlam)
    survival, incidence = T.curves(dlam)
    evaluation = T.Evaluation(T._EMPTY, T._EMPTY, T._EMPTY, survival, incidence)
    moment = T._martingale_block(problem, evaluation, dlam, None, 0)
    assert np.all(np.isfinite(moment))
    with _context():
        exact = _exact_moment(problem, dlam, 0)
    np.testing.assert_allclose(moment, exact, rtol=1e-10, atol=1e-12 * np.abs(exact).max())


def test_a_reduced_grid_with_a_restricted_mean_reads_the_full_grid() -> None:
    """Dropped times carry no jump, so the direction on the kept times is the full grid's."""
    dlam = _paths()
    # Odd positions only, so every deep row keeps its forty near-one jumps and underflows.
    dropped = np.arange(5, M, 14)
    dlam[..., dropped] = 0.0
    kept = np.setdiff1d(np.arange(M), dropped)
    full = _problem(dlam)
    expand = np.searchsorted(kept, np.arange(M), side="right") - 1
    reduced = T.Problem(
        full.arm,
        full.at_risk[:, kept],
        full.events[..., kept],
        full.weight[..., kept],
        full.target_weights,
        expand=expand,
        kept=kept,
    )
    v = np.random.default_rng(2).normal(size=2 * J * full.n_rows)
    survival, incidence = T.curves(dlam)
    small = dlam[..., kept]
    reduced_survival, reduced_incidence = T.curves(small)
    assert (reduced_survival[0, :3, -1] == 0.0).all()
    whole = T._direction(full, T.Evaluation(*[T._EMPTY] * 3, survival, incidence), v, dlam)
    part = T._direction(
        reduced, T.Evaluation(*[T._EMPTY] * 3, reduced_survival, reduced_incidence), v, small
    )
    assert np.all(np.isfinite(part))
    np.testing.assert_allclose(part, whole[..., kept], rtol=1e-12, atol=1e-14)


def test_ordinary_rows_keep_every_bit() -> None:
    """Without a deep row the quotient and the score are the old expressions, bit for bit."""
    rng = np.random.default_rng(8)
    dlam = rng.uniform(0.0, 0.05, size=(2, J, N, M))
    survival, incidence = T.curves(dlam)
    assert not T.deep_rows(survival).any()
    tail = np.cumsum(rng.uniform(size=M)[::-1])[::-1][None, :]
    new = T.conditional_risk(survival[0], dlam[0, 1], tail, dlam[0])
    assert new.tobytes() == _old_quotient(survival[0], dlam[0, 1], tail).tobytes()
    problem = _problem(dlam)
    parts, plugins = T.evaluate_rows(problem, dlam, survival, incidence)
    old = dense.evaluate(problem, dlam)
    assert (parts + plugins - plugins.mean(axis=0)).tobytes() == old.influence.tobytes()


def test_the_recurrence_computes_the_old_quotient_on_ordinary_rows() -> None:
    rng = np.random.default_rng(9)
    dlam = rng.uniform(0.0, 0.1, size=(J, N, M))
    survival = np.cumprod(1.0 - dlam.sum(axis=0), axis=-1)
    tail = np.cumsum(rng.uniform(size=M)[::-1])[::-1]
    index = np.nonzero(np.ones(N, dtype=bool))
    ratio = T.tail_ratio(tail[None, :] * dlam[1], dlam, index)
    recurrence = np.zeros_like(ratio)
    recurrence[:, :-1] = ratio[:, 1:]
    np.testing.assert_allclose(
        recurrence, _old_quotient(survival, dlam[1], tail[None, :]), rtol=1e-12, atol=1e-300
    )


def test_a_deep_pair_at_its_received_arm_is_held_at_its_own_time() -> None:
    """A step that would take unit 2's survival at its own time below the floor is low there,
    though its survival at the grid's end is zero before and after the step."""
    dlam = _paths()
    problem = _problem(dlam)
    plan = _chunked.DensePlan(problem, dlam)
    walker = _chunked._Walker(plan, resident=1, tilt="all")
    state = walker.state(0)
    deep = _chunked.deep_floor(state.jumps, state.survival, problem)
    assert deep is not None and deep.own_index is not None and deep.own_time is not None
    assert deep.own_index[2] == OWN[2] and np.isfinite(deep.own_time[2])
    # Only the own-time floor can read low here: no linear floor, and no log floor.
    floor = np.zeros((2, N))
    own_time = replace(deep, log_last=np.full((2, N), -np.inf))
    lowering = np.zeros_like(dlam)
    lowering[0, :, 2, : OWN[2] + 1] = 12.0
    v = np.zeros(2 * J * problem.n_rows)
    _, _, low, _ = walker.trial(0, state, lowering, 1.0, v, floor, None, None, own_time)
    assert low[0, 2] and low.sum() == 1
    _, _, still, _ = walker.trial(
        0, state, np.zeros_like(dlam), 1.0, v, floor, None, None, own_time
    )
    assert not still.any()
    # The deep floor as built also reads the pair low on the log scale.
    _, _, logged, _ = walker.trial(0, state, lowering, 1.0, v, floor, None, None, deep)
    assert logged[0, 2] and not logged[1].any()
    # The retry holds the low pair, whose step is then zero, so nothing reads low.
    _, _, again, _ = walker.trial(0, state, lowering, 1.0, v, floor, low, None, own_time)
    assert not again.any()


def test_a_held_pair_just_below_its_floor_does_not_stall_the_retry() -> None:
    """A held pair stays at its accepted fit, so the retry never reads it low.

    The floor is the initial fit's lowest survival, computed on another pass, and the pair that
    sets it can read an ulp below it (1e-35 below in a recorded bootstrap refit of
    ``continuous_survival_bootstrap``). The retry then read that held pair low at every step size,
    and the walk stalled at the initial fit with 24 halvings. Mutation control: drop the hold's
    mask from the retry's low pairs and ``again`` holds the pair.
    """
    dlam = _paths()
    problem = _problem(dlam)
    plan = _chunked.DensePlan(problem, dlam)
    walker = _chunked._Walker(plan, resident=1, tilt="all")
    state = walker.state(0)
    v = np.zeros(2 * J * problem.n_rows)
    last = state.survival[..., -1]
    pair = np.unravel_index(np.argmax(np.where(last > 0, last, -1.0)), last.shape)
    # The floor sits a rounding error above this pair's survival, below every other pair's.
    floor = np.zeros_like(last)
    floor[pair] = np.nextafter(last[pair], np.inf)
    rng = np.random.default_rng(3)
    direction = rng.normal(size=dlam.shape) * 0.01
    _, _, low, _ = walker.trial(0, state, direction, 1e-9, v, floor, None, None)
    assert low[pair] and low.sum() == 1
    _, _, again, _ = walker.trial(0, state, direction, 1e-9, v, floor, low, None)
    assert not again.any()


def test_an_accepted_step_keeps_a_deep_pair_s_survival_at_its_own_time() -> None:
    """A walk whose direction would drive the received-arm survival of the copies of unit 2 at
    their own time to about 1e-90 holds those pairs, and the accepted state keeps each at or
    above ``min(WALK_SURVIVAL_FLOOR, initial)``.  Ten jittered copies of the four units give
    the walk more units than targets."""
    copies = 10
    rng = np.random.default_rng(5)
    base = _paths()
    dlam = np.concatenate([base] * copies, axis=2)
    deep = T.deep_rows(T.curves(dlam)[0])
    ordinary = np.broadcast_to(~deep[:, None, :, None], dlam.shape)
    # Ordinary pairs jittered and far above the floor, so the walk accepts steps on them.
    dlam[ordinary] *= 0.1 * rng.uniform(0.9, 1.0, size=int(ordinary.sum()))
    assert deep[0, 2::N].all()
    small = _problem(base)
    problem = T.Problem(
        np.tile(ARM, copies),
        np.tile(small.at_risk, (copies, 1)),
        np.tile(small.events, (1, copies, 1)),
        np.tile(small.weight, (1, copies, 1)),
        small.target_weights,
    )
    twos = np.arange(2, N * copies, N)
    direction = _chunked._Walker.direction

    def steep(self: Any, k: int, state: Any, v: Any) -> Any:
        out = direction(self, k, state, v).copy()
        out[0][:, twos, : OWN[2] + 1] += 2000.0
        return out

    survival, _ = T.curves(dlam)
    floor = np.minimum(T.WALK_SURVIVAL_FLOOR, survival[0, twos, OWN[2]])
    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        patch.setattr(_chunked._Walker, "direction", steep)
        result = T.walk(problem, dlam, cutoff=1e-12, max_steps=5)
    assert result.steps >= 1 and result.frozen_share > 0
    accepted, _ = T.curves(result.dlam)
    assert (accepted[0, twos, OWN[2]] >= floor).all()
    moved = ~np.isclose(result.dlam, dlam, rtol=0, atol=0)
    assert moved[1].any()


def _reach_exact(dlam: np.ndarray, rows: np.ndarray, v: np.ndarray, ends: np.ndarray) -> Any:
    r"""The bound of ``_Walker.reach`` at unit dropped weights, in decimal arithmetic.

    At a run of dropped times ending at the kept time ``g`` the direction is
    :math:`\max_l W_l(g) - \sum_j G_j(g)`, with :math:`G_j(g) = \sum_{s \ge g} W_j(u_s)
    S(u_{s-1}) d\Lambda_j(u_s) / S(u_{g-1})` the inclusive sum, read here as
    :math:`x_g + \{1 - d\Lambda(u_g)\} H_j(u_g)`.
    """
    Q = rows.shape[0]
    out = np.zeros((2, N))
    for a in (0, 1):
        own = v[a * J * Q : (a + 1) * J * Q].reshape(J, Q) @ rows
        revs = np.cumsum(own[:, ::-1], axis=1)[:, ::-1]
        factor = _factors(dlam)[a]
        for i in range(N):
            best = []
            for g in ends:
                shared = Decimal(0)
                for j in range(J):
                    x = revs[j] * dlam[a, j, i]
                    H = _exact_quotient(factor[i], x)
                    shared += _decimal(x[g]) + _decimal(factor[i, g]) * H[g]
                best.append(_decimal(revs[:, g].max()) - shared)
            out[a, i] = max(float(max(best)), 0.0)
    return out


def test_the_overflow_bound_of_a_deep_row_is_exact() -> None:
    """``_Walker.reach`` reads the inclusive quotient at each run of dropped times; on a deep
    row before the run's end the survival is zero and the quotient comes from the recurrence.
    Mixed signs across causes keep the bound away from zero, so a quotient of any wrong size
    or sign moves it."""
    dlam = _paths()
    rows = T.point_weights(np.array([95]), M)
    problem = _problem(dlam, rows)
    survival, incidence = T.curves(dlam)
    ends = np.array([25, 61, 94])
    assert (survival[0, :3, ends[-1] - 1] < 1e-300).all()

    class Dropped:
        bounds: ClassVar = [(0, N)]

        def dropped_weight(self, k: int) -> np.ndarray:
            return np.ones((2, N))

        def gap_ends(self) -> np.ndarray:
            return ends

    state = _chunked._State(dlam, survival, incidence, 0, problem)
    walker = _chunked._Walker(Dropped(), resident=0, tilt="all")  # type: ignore[arg-type]
    v = np.tile([1.0, -1.0, 0.5], 2)
    bound = walker.reach(0, state, v)
    assert bound is not None and np.all(np.isfinite(bound))
    with _context():
        exact = _reach_exact(dlam, rows, v, ends)
    assert (exact[0, :3] > 0.1).all()
    np.testing.assert_allclose(bound, exact, rtol=1e-12, atol=1e-15)


def test_a_deep_pair_takes_its_own_floor_and_lowers_no_other() -> None:
    """The walk's floor of the other pairs reads them only; a deep pair's reads zero, since its
    floor is on the log scale, and the deep floor reaches every trial."""
    dlam = _paths()
    problem = _problem(dlam)
    floors: list[Any] = []
    trial_rows = _chunked._trial_rows

    def capture(walker: Any, v: Any, sizes: Any, floor: Any, *args: Any) -> Any:
        floors.append((floor, args[-2]))
        return trial_rows(walker, v, sizes, floor, *args)

    survival, _ = T.curves(dlam)
    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        patch.setattr(_chunked, "_trial_rows", capture)
        result = T.walk(problem, dlam, cutoff=1e-12, max_steps=2)
    assert np.all(np.isfinite(result.evaluation.influence))
    floor, deep = floors[0]
    floor = np.broadcast_to(floor, (2, N))  # a float when every pair shares it
    pairs = T.deep_rows(survival)
    others = min(T.WALK_SURVIVAL_FLOOR, float(survival[..., -1][~pairs].min()))
    assert np.array_equal(floor[pairs], np.zeros(pairs.sum()))
    assert (floor[~pairs] == others).all() and others > 0
    assert deep is not None and np.array_equal(deep.pairs, pairs)


def test_a_non_finite_initial_curve_is_refused() -> None:
    dlam = _paths()
    problem = _problem(dlam)
    evaluate_rows = T.evaluate_rows

    def broken(*args: Any) -> Any:
        parts, plugins = evaluate_rows(*args)
        parts[0, 0] = np.nan
        return parts, plugins

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(T, "evaluate_rows", broken)
        with pytest.raises(DataError, match="influence curve of 1 unit is not finite"):
            T.walk(problem, dlam, cutoff=1e-3)


# ----------------------------------------------------------------------- the engine


class Extrapolating(BaseEstimator):  # type: ignore[misc]
    """A Cox model that puts a cumulative hazard of ``30 m`` at grid position ``m`` on the rows
    with ``w0 < -1.8`` at arm 1, which those units did not receive, or, with ``x`` set, one run
    of such jumps on the received arm of the unit whose ``w0`` is ``x``.  With ``on_events``
    the first form counts ``m`` over the times at which the Cox model jumps."""

    def __init__(
        self, x: float | None = None, own: float = 0.0, end: int = 0, on_events: bool = False
    ) -> None:
        self.x = x
        self.own = own
        self.end = end
        self.on_events = on_events

    def fit(self, X: Any, time: Any, event: Any) -> Extrapolating:
        self.model_ = CoxHazard("main").fit(X, time, event)
        return self

    def cumulative_hazard(self, X: Any, times: Any) -> np.ndarray:
        X, times = np.asarray(X, dtype=float), np.asarray(times, dtype=float)
        out = np.array(self.model_.cumulative_hazard(X, times), dtype=float)
        if self.x is None:
            rows = (X[:, 1] < -1.8) & (X[:, 0] == 1.0)
            steps = np.arange(times.size)
            if self.on_events:
                # Only where the fitted model jumps, so times without an event stay off the
                # walk's grid.
                steps = np.cumsum(np.diff(out[0], prepend=0.0) > 0)
            out[rows] += 30.0 * steps[None, :]
            return out
        rows = X[:, 1] == self.x
        own = int(np.searchsorted(times, self.own))
        stop = own + self.end
        steps = np.clip(np.arange(times.size) - (stop - 32), 0, 32)
        out[rows] += 30.0 * steps[None, :]
        return out


def _counterfactual_law() -> ContinuousSurvivalData:
    """The two-cause blocks law, with every unit of ``w0 < -1.8`` moved to arm 0."""
    data = law(700, 2)
    a = np.where(data.baseline[:, 0] < -1.8, 0, data.treatment)
    return ContinuousSurvivalData(
        data.time, data.event, a, data.baseline, data.names, None, "pandas"
    )


def _fit(data: ContinuousSurvivalData, learner: Any, **extra: Any) -> Any:
    return estimator(
        "two causes", hazard_library=[learner], censoring_library=[CoxHazard("main")], **extra
    ).fit_data(data)


def test_a_counterfactual_survival_that_underflows_fits() -> None:
    """Main refused this fit ("survival falls below"); its deep pairs are all counterfactual."""
    data = _counterfactual_law()
    reaches: list[Any] = []
    reach = _chunked._Walker.reach

    def record(self: Any, k: int, state: Any, v: Any) -> Any:
        out = reach(self, k, state, v)
        reaches.append(out)
        return out

    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        patch.setattr(_chunked._Walker, "reach", record)
        result = _fit(data, Extrapolating())
    assert any(issubclass(w.category, PositivityWarning) for w in caught)
    assert result.record.survival_underflow_share > 0
    assert result.record.jump_bound_at_risk_share == 0
    frame = result.to_frame()
    assert np.isfinite(frame["psi"]).all() and np.isfinite(frame["std_err"]).all()
    # The quotient at dropped times is finite on the deep rows, so no bound reads infinity.
    assert reaches and all(r is None or np.isfinite(r).all() for r in reaches)
    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        patch.setattr(engine, "chunk_size", lambda n, causes, times: 150)
        blocked = _fit(data, Extrapolating(), max_memory_bytes=None)
    pd_frame = blocked.to_frame()
    assert np.array_equal(pd_frame["psi"], frame["psi"])
    assert np.array_equal(pd_frame["std_err"], frame["std_err"])


def _crossing(end: int) -> Any:
    """A fit whose received-arm survival of one unit crosses 1e-250 at its own time plus
    ``end`` grid times (``0``: at its own time)."""
    data = law(700, 2)
    events = np.flatnonzero((data.event == 1) & (data.time > 0.6) & (data.time < 1.5))
    unit = int(events[0])
    learner = Extrapolating(x=float(data.baseline[unit, 0]), own=float(data.time[unit]), end=end)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fit(data, learner, cross_fit=False)


def test_the_refusal_reads_the_received_arm_at_the_own_time() -> None:
    with pytest.raises(DataError, match="by its own observed time") as caught:
        _crossing(0)
    assert "1 unit at the arm each received" in str(caught.value)
    result = _crossing(1)
    assert result.record.survival_underflow_share > 0
    assert np.isfinite(result.to_frame()["psi"]).all()


def test_the_block_walk_of_a_fit_with_deep_pairs_is_the_dense_walk() -> None:
    """The engine's block walk on the reduced grid, its overflow bound at the dropped times
    included, against the dense walk on the full grid, whose deep-pair quotient, residual ratio
    and floors ``_continuous_dense_reference`` writes on its own."""
    from .test_continuous_survival_blocks import _close as within
    from .test_continuous_survival_blocks import _fit as block_fit
    from .test_continuous_survival_blocks import _reference, _walk_fields

    fit = block_fit(
        "two causes",
        data=_counterfactual_law(),
        hazard_library=[Extrapolating(on_events=True)],
        censoring_library=[CoxHazard("main")],
    )
    initial = fit.initial
    deep = T.deep_rows(T.curves(initial.hazards.jumps(0, initial.n))[0])
    assert deep[1].any() and not deep[0].any()
    assert initial.kept is not None and initial.kept.size < initial.grid.size
    assert fit.run.result.steps >= 1
    reference = _reference(fit, "two causes")
    assert within(_walk_fields(fit.run.result), _walk_fields(reference.result)) == []


def _traced_peak(call: Any) -> int:
    import tracemalloc

    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        with np.errstate(all="ignore"):
            call()
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        if started:
            tracemalloc.stop()


def _all_deep(shape: tuple[int, ...], deep: bool) -> np.ndarray:
    jumps = np.random.default_rng(0).uniform(0.001, 0.01, size=shape)
    if deep:
        jumps[..., ::2] = 1.0 - 1e-8
    return jumps


def test_the_deep_path_holds_no_more_than_the_memory_model_allows() -> None:
    """With one cause and every row deep, the overflow bound (``Walker.reach``, one run per
    walk-grid time) and the predictable pass's block (``_martingale_block``) peak where the
    ordinary rows peak, within the model's terms (``_memory._trial`` and ``_variation``)."""
    c, G, Q = 1500, 300, 3
    ends = np.arange(1, G)

    class Dropped:
        bounds: ClassVar = [(0, c)]

        def dropped_weight(self, k: int) -> np.ndarray:
            return np.ones((2, c))

        def gap_ends(self) -> np.ndarray:
            return ends

    reach, block = {}, {}
    rows = np.vstack([T.point_weights(np.array([G - 1]), G)] * Q)
    for deep in (False, True):
        jumps = _all_deep((2, 1, c, G), deep)
        survival, incidence = T.curves(jumps)
        assert T.deep_rows(survival).all() == deep
        problem = T.Problem(
            np.zeros(c, int), np.ones((c, G), bool), np.zeros((1, c, G), bool),
            np.ones((2, c, G)), rows,
        )  # fmt: skip
        state = _chunked._State(jumps, survival, incidence, 0, problem)
        walker = _chunked._Walker(Dropped(), resident=0, tilt="all")  # type: ignore[arg-type]
        reach[deep] = _traced_peak(partial(walker.reach, 0, state, np.ones(2 * Q)))
        light = T.Evaluation(T._EMPTY, T._EMPTY, T._EMPTY, survival, incidence)
        block[deep] = _traced_peak(partial(T._martingale_block, problem, light, jumps, None, 0))
    cG = 8 * c * G
    assert reach[True] <= reach[False] + 0.1 * cG
    assert reach[True] <= 16 * c * G + 48 * c * G  # the model's term, the direction included
    b = min(c, T.predictable_rows(1, Q, G))
    bM = 8 * b * G
    assert block[True] <= block[False] + 0.1 * bM
    assert block[True] <= _memory._variation(c, 1, G, G, Q)[1]


def test_a_nan_jump_on_a_bounded_pair_gets_no_numerical_failure_message() -> None:
    """A bounded pair (``own_floor``) whose jump is NaN has a NaN curve by construction, so the
    post-condition on a non-finite initial curve stays silent and the walk runs as before."""
    rng = np.random.default_rng(4)
    dlam = rng.uniform(0.0, 0.05, size=(2, J, 12, M))
    dlam[1, 0, 3, 40] = np.nan
    small = _problem(_paths())
    problem = T.Problem(
        np.tile(ARM, 3),
        np.tile(small.at_risk, (3, 1)),
        np.tile(small.events, (1, 3, 1)),
        np.tile(small.weight, (1, 3, 1)),
        small.target_weights,
    )
    own_floor = np.zeros((2, 12), dtype=bool)
    own_floor[1, 3] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = _chunked.run_walk(
            _chunked.DensePlan(problem, dlam), cutoff=1e-3, max_steps=2, own_floor=own_floor
        )
    assert not np.isfinite(run.result.initial.influence).all()
