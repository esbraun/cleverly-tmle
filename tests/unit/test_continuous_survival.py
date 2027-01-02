"""The continuous-time survival TMLE (X91 part G) on an exact law, plus refusals.

The law is the two-cause ``PointLaw`` of ``tests/discrete_law_point_survival.py`` restricted to
arms 0 and 1.  Its sample realises the law exactly, so the stratified Nelson-Aalen fit is the
law's own hazard, the g-formula is a quotient of cell masses, and the efficient influence
function is the complex-step Gateaux derivative of that quotient.  Censoring at node ``k`` is
time ``k - 1``, so censoring ties with the events of node ``k - 1``.
"""

from __future__ import annotations

import json
import warnings
from fractions import Fraction
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly import CausalStudy, RegimeContrast, RegimeMean, TimeToEvent
from cleverly.exceptions import (
    CapabilityError,
    ConvergenceWarning,
    DataError,
    MethodConfigurationError,
)
from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard, StratifiedNelsonAalen, _targeting
from cleverly.survival._targeting import Problem, evaluate, point_weights, walk
from cleverly.survival.cox import (
    _design,
    _loglik_parts,
    _risk_sets,
    partial_log_likelihood,
    select_hazard,
)
from tests.discrete_law_point_survival import PointLaw

HORIZONS = (1, 2, 3)
TARGETS = [(a, j, h) for a in (0, 1) for j in (1, 2) for h in HORIZONS]


@cache
def _law() -> dict[str, Any]:
    law = PointLaw("survival", 3, 2, False, False)
    frame = law.long_frame([1.0, 2.0, 3.0])
    keep = frame["A"].to_numpy() != 2
    arm_of = np.array([point[law.columns.index("A")] for point in law.support])
    points = np.flatnonzero(arm_of != 2)
    first = (np.cumsum(keep) - 1)[law.first_row_of()[points]]
    base = law.probs * (arm_of != 2)
    return {
        "law": law,
        "frame": frame[keep].reset_index(drop=True),
        "points": points,
        "first": first,
        "base": base / base.sum(),
    }


def _functional(probs: Any, arm: int, horizon: int, cause: int) -> Any:
    law = _law()["law"]
    total = sum(law._mass(probs, {"A": b}) for b in (0, 1))
    return sum(
        (law._mass(probs, {"W": w, "A": 0}) + law._mass(probs, {"W": w, "A": 1}))
        / total
        * law._regression(probs, {"W": w, "A": arm}, 1, horizon, cause, None)
        for w in (0, 1)
    )


def _truth(arm: int, horizon: int, cause: int) -> float:
    return float(np.real(_functional(_law()["base"].astype(float), arm, horizon, cause)))


@cache
def _gateaux(arm: int, horizon: int, cause: int) -> np.ndarray:
    data = _law()
    out = []
    for point in data["points"]:
        mass = np.zeros(data["base"].size, dtype=complex)
        mass[point] = 1.0
        perturbed = (1 - 1e-30j) * data["base"] + 1e-30j * mass
        out.append(np.imag(_functional(perturbed, arm, horizon, cause)) / 1e-30)
    return np.array(out)


def _arrays() -> tuple[np.ndarray, ...]:
    frame = _law()["frame"]
    W = frame["W"].to_numpy().astype(float)
    A = frame["A"].to_numpy().astype(int)
    T = frame["time"].to_numpy().astype(float)
    D = frame["event"].to_numpy().astype(int)
    return W, A, T, D


def _jumps(model: Any, X: np.ndarray, grid: np.ndarray) -> np.ndarray:
    out = np.zeros((2, X.shape[0], grid.size))
    for a in (0, 1):
        Xa = X.copy()
        Xa[:, 0] = a
        cumulative = model.cumulative_hazard(Xa, grid)
        out[a] = np.diff(np.concatenate([np.zeros((X.shape[0], 1)), cumulative], axis=1), axis=1)
    return out


def _problem(
    *, hazard_by: tuple[int, ...] = (0, 1), tie_rule: bool = True, before: bool = True
) -> tuple[Problem, np.ndarray]:
    """The exact-law problem: saturated or arm-only hazards, the law's own G."""
    W, A, T, D = _arrays()
    X = np.column_stack([A, W]).astype(float)
    grid = np.unique(T)
    dlam = np.zeros((2, 2, T.size, grid.size))
    for j in range(2):
        model = StratifiedNelsonAalen(by=hazard_by).fit(X, T, (j + 1 == D).astype(float))
        dlam[:, j] = _jumps(model, X, grid)
    censor_time = np.where(D > 0, T - 0.25, T) if tie_rule else T
    censoring = StratifiedNelsonAalen(by=(0, 1)).fit(X, censor_time, (D == 0).astype(float))
    retention = np.cumprod(1 - _jumps(censoring, X, grid), axis=-1)
    if before:
        retention = np.concatenate([np.ones((2, T.size, 1)), retention[..., :-1]], axis=-1)
    p1 = np.array([np.mean(A[w == W] == 1) for w in W])
    pi = np.stack([1 - p1, p1])
    at_risk = (T[:, None] >= grid[None, :]).astype(float)
    events = np.stack(
        [((T[:, None] == grid[None, :]) & (D[:, None] == j + 1)).astype(float) for j in range(2)]
    )
    index = np.searchsorted(grid, HORIZONS, side="right") - 1
    weights = point_weights(index, grid.size)
    return Problem(A, at_risk, events, 1.0 / (pi[:, :, None] * retention), weights), dlam


def _ic_error(problem: Problem, dlam: np.ndarray) -> float:
    first = _law()["first"]
    evaluation = evaluate(problem, dlam)
    return max(
        float(np.max(np.abs(evaluation.influence[first, p] - _gateaux(a, h, j))))
        for p, (a, j, h) in enumerate(TARGETS)
    )


def _bias(psi: np.ndarray) -> np.ndarray:
    return np.array([psi[p] - _truth(a, h, j) for p, (a, j, h) in enumerate(TARGETS)])


# ------------------------------------------------------------------ check 1 and 2


def test_the_saturated_fit_is_the_g_formula_and_needs_no_step() -> None:
    problem, dlam = _problem()
    result = walk(problem, dlam, cutoff=1e-12)
    assert result.steps == 0
    np.testing.assert_allclose(_bias(result.evaluation.psi), 0.0, atol=1e-14)
    np.testing.assert_allclose(result.evaluation.score, 0.0, atol=1e-14)


def test_the_influence_curve_is_the_gateaux_derivative() -> None:
    assert _ic_error(*_problem()) < 1e-12


@pytest.mark.parametrize(
    ("mutation", "kwargs"),
    [
        ("censoring risk set holds tied events", {"tie_rule": False}),
        ("S_c(u) in place of S_c(u-)", {"before": False}),
    ],
)
def test_each_censoring_mutation_breaks_the_influence_curve(
    mutation: str, kwargs: dict[str, bool]
) -> None:
    # The estimate never reads S_c at the saturated fit, so only the curve can see these.
    with np.errstate(divide="ignore", invalid="ignore"):
        error = _ic_error(*_problem(**kwargs))
    assert not error <= 0.1, mutation


def test_the_exponential_survival_mutation_breaks_the_curve_and_the_sum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem, dlam = _problem()

    def exponential(jumps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        survival = np.exp(-np.cumsum(jumps.sum(axis=1), axis=-1))
        before = np.concatenate([np.ones((*survival.shape[:-1], 1)), survival[..., :-1]], -1)
        return survival, np.cumsum(before[:, None] * jumps, axis=-1)

    monkeypatch.setattr(_targeting, "curves", exponential)
    assert _ic_error(problem, dlam) > 1e-3
    survival, incidence = exponential(dlam)
    assert np.max(np.abs(survival + incidence.sum(axis=1) - 1.0)) > 1e-3


# ------------------------------------------------------------------- check 3


@pytest.fixture(scope="module")
def wrong_hazard() -> tuple[Problem, np.ndarray]:
    return _problem(hazard_by=(0,))


@pytest.mark.parametrize("norm", ["covariance", "variance", "euclidean"])
def test_targeting_a_wrong_hazard_reaches_the_truth(
    wrong_hazard: tuple[Problem, np.ndarray], norm: str
) -> None:
    problem, dlam = wrong_hazard
    result = walk(problem, dlam, cutoff=1e-7, norm=norm, max_steps=20_000)  # type: ignore[arg-type]
    initial = np.abs(_bias(result.initial.psi))
    witnesses = initial > 1e-3
    assert witnesses.sum() >= 6
    assert result.converged
    assert np.max(np.abs(_bias(result.evaluation.psi))) < 1e-6 * np.max(initial) * 1e3


def test_tilting_only_the_received_arm_keeps_the_bias(
    wrong_hazard: tuple[Problem, np.ndarray],
) -> None:
    problem, dlam = wrong_hazard
    result = walk(problem, dlam, cutoff=1e-7, max_steps=20_000, tilt="factual")
    np.testing.assert_allclose(result.evaluation.score, 0.0, atol=1e-6)
    initial = np.abs(_bias(result.initial.psi))
    assert np.max(np.abs(_bias(result.evaluation.psi))[initial > 1e-3]) > 1e-3


def test_freezing_the_other_cause_keeps_the_bias(
    wrong_hazard: tuple[Problem, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    problem, dlam = wrong_hazard
    original = _targeting._direction

    def frozen(problem: Problem, evaluation: Any, v: np.ndarray, dlam: np.ndarray) -> np.ndarray:
        out = original(problem, evaluation, v, dlam)
        out[:, 1] = 0.0
        return out

    monkeypatch.setattr(_targeting, "_direction", frozen)
    result = walk(problem, dlam, cutoff=1e-7, max_steps=2_000)
    assert np.max(np.abs(_bias(result.evaluation.psi))) > 1e-3


def test_a_held_pair_that_still_reads_below_the_floor_halves_the_step(
    wrong_hazard: tuple[Problem, np.ndarray],
) -> None:
    import signal

    if not hasattr(signal, "SIGALRM"):
        # Windows has no alarm. A separate process lets us stop even a stuck trial.
        import subprocess
        import sys

        subprocess.run(
            [
                sys.executable,
                "-c",
                "from tests.unit.test_continuous_survival import _check_held_pair, _problem; "
                "_check_held_pair(_problem(hazard_by=(0,)))",
            ],
            timeout=60,
            check=True,
        )
        return
    previous = signal.signal(signal.SIGALRM, lambda *_: pytest.fail("the walk did not stop"))
    signal.alarm(60)
    try:
        _check_held_pair(wrong_hazard)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _check_held_pair(wrong_hazard: tuple[Problem, np.ndarray]) -> None:
    # A tilt of zero can round a held pair's survival down by an ulp.  Here every trial pushes
    # the lowest pair down, held or not, so holding it cannot help: the walk must halve, where
    # retrying the same step would loop forever.
    problem, dlam = wrong_hazard
    lowest = np.unravel_index(np.argmin(evaluate(problem, dlam).survival[..., -1]), (2, problem.n))
    original = _targeting.tilt_jumps

    def rounding(current: np.ndarray, increment: np.ndarray) -> np.ndarray:
        out = original(current, increment)
        out[lowest[0], :, lowest[1]] *= 1.01
        return out

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(_targeting, "WALK_SURVIVAL_FLOOR", 1.0)
        monkeypatch.setattr(_targeting, "tilt_jumps", rounding)
        result = walk(problem, dlam, cutoff=1e-7, max_steps=20_000)
    assert result.halvings > 0


# ------------------------------------------- the clever covariate where survival is tiny


def _steep_paths() -> tuple[np.ndarray, np.ndarray]:
    """``(J, M)`` hazard jumps whose survival falls to about 1e-20 at grid position 34 of 40.

    An extrapolating Cox fit gives such a path to a unit with extreme covariates; the old
    clever covariate differenced two incidences near one there and lost every digit.
    """
    M = 40
    dlam = np.zeros((2, M))
    dlam[0] = np.linspace(0.01, 0.03, M)
    dlam[1] = 0.01
    dlam[0, 20:35] = 0.9
    dlam[1, 20:35] = 0.05
    return dlam, np.cumprod(1.0 - dlam.sum(axis=0))


def _steep_weights() -> np.ndarray:
    """``(Q, M)`` risks at positions 30 and 39 and a restricted mean scaled by ``1 / tau``."""
    grid = np.linspace(0.1, 4.0, 40)
    return np.vstack(
        [point_weights(np.array([30, 39]), 40), _targeting.restricted_weights(grid, 3.75) / 3.75]
    )


def _exact_quotient(dlam: np.ndarray, omega: np.ndarray, j: int) -> list[Fraction]:
    """:math:`\\sum_{m \\ge k} \\omega_m \\{F_j(u_m) - F_j(u_k)\\} / S(u_k)` in exact rationals."""
    M = dlam.shape[1]
    d = [[Fraction(float(x)) for x in row] for row in dlam]
    w = [Fraction(float(x)) for x in omega]
    survival, incidence, s, f = [], [], Fraction(1), Fraction(0)
    for k in range(M):
        f += s * d[j][k]
        s *= 1 - sum(d[l][k] for l in range(len(d)))
        survival.append(s)
        incidence.append(f)
    return [
        sum((w[m] * (incidence[m] - incidence[k]) for m in range(k, M)), Fraction(0)) / survival[k]
        for k in range(M)
    ]


def test_the_conditional_risk_holds_every_digit_where_the_survival_is_tiny() -> None:
    dlam, survival = _steep_paths()
    assert 1e-21 < survival[34] < 1e-19
    worst = np.zeros(2)
    for omega in _steep_weights():
        tail = np.cumsum(omega[::-1])[::-1]
        for j in (0, 1):
            exact = np.array([float(x) for x in _exact_quotient(dlam, omega, j)])
            stable = _targeting.conditional_risk(survival, dlam[j], tail, dlam)
            np.testing.assert_allclose(stable, exact, rtol=1e-12, atol=1e-300)
            assert np.all(stable >= 0.0) and np.all(stable <= omega.sum() * (1 + 1e-12))
            # The cancelling form the engine used before, a difference of cumulative
            # incidences near one over the survival, agrees where the survival is ordinary.
            incidence = np.cumsum(_targeting._before(survival) * dlam[j])
            cancelling = (np.cumsum((omega * incidence)[::-1])[::-1] - tail * incidence) / survival
            ordinary = survival > 1e-3
            np.testing.assert_allclose(cancelling[ordinary], exact[ordinary], rtol=1e-9, atol=1e-12)
            tiny = survival < 1e-15
            worst[j] = max(worst[j], float(np.max(np.abs(cancelling - exact)[tiny])))
    # Mutation: where the survival is tiny that form is wrong by a tenth or more for both
    # causes, on a quotient that lies in [0, 1] for every row here.
    assert np.all(worst > 0.1)


def test_the_score_and_direction_hold_where_the_survival_is_tiny() -> None:
    # Unit 0 received arm 1, follows the steep path and is at risk while its survival is
    # ~1e-20 (its cause-2 event is at position 33), so its residuals there carry the quotient
    # into the score: a nonzero witness for evaluate and _direction past the old floor.
    paths, _ = _steep_paths()
    J, n, M = 2, 3, 40
    dlam = np.zeros((2, J, n, M))
    dlam[...] = np.array([0.02, 0.01])[None, :, None, None]
    dlam[1, :, 0] = paths
    arm = np.array([1, 0, 1])
    last = np.array([33, 20, 38])
    cause = np.array([1, 0, 1])
    at_risk = np.arange(M)[None, :] <= last[:, None]
    events = np.zeros((J, n, M), dtype=bool)
    for i in range(n):
        events[cause[i], i, last[i]] = True
    weight = np.broadcast_to(np.array([1.3, 1.1, 1.7])[None, :, None], (2, n, M)).copy()
    rows = _steep_weights()
    problem = Problem(arm, at_risk, events, weight, rows)
    evaluation = evaluate(problem, dlam)
    Q = rows.shape[0]
    v = np.random.default_rng(3).normal(size=problem.n_targets)
    direction = _targeting._direction(problem, evaluation, v, dlam)
    expected = np.zeros((2, J, n, M))
    for a in (0, 1):
        for i in range(n):
            # c_l = 1{l = j} W - H_j, summed over targets with v; the score part is
            # 1{A = a} sum_k sum_l c_l w (dN_l - Y dLam_l).
            residual = weight[a, i] * (events[:, i] - at_risk[i] * dlam[a, :, i])
            for j in range(J):
                for q in range(Q):
                    p = (a * J + j) * Q + q
                    tail = np.cumsum(rows[q][::-1])[::-1]
                    quotient = np.array(
                        [float(x) for x in _exact_quotient(dlam[a, :, i], rows[q], j)]
                    )
                    clever = -np.tile(quotient, (J, 1))
                    clever[j] += tail
                    part = float(np.sum(clever * residual)) if arm[i] == a else 0.0
                    plugin = evaluation.incidence[a, j, i] @ rows[q]
                    got = evaluation.influence[i, p] - plugin + evaluation.psi[p]
                    np.testing.assert_allclose(got, part, rtol=1e-10, atol=1e-12)
                    expected[a, :, i] += v[p] * weight[a, i] * clever
    assert np.all(np.isfinite(direction))
    np.testing.assert_allclose(direction, expected, rtol=1e-10, atol=1e-12)


def test_the_true_hazards_take_no_step_under_any_censoring_model() -> None:
    problem, dlam = _problem(tie_rule=False)
    assert walk(problem, dlam, cutoff=1e-12).steps == 0


# ------------------------------------------------------------------- check 4


@pytest.mark.parametrize("norm", ["covariance", "variance", "euclidean"])
def test_the_path_derivative_of_the_log_likelihood_is_the_score_norm(
    wrong_hazard: tuple[Problem, np.ndarray], norm: str
) -> None:
    problem, dlam = wrong_hazard
    evaluation = evaluate(problem, dlam)
    sigma = np.cov(evaluation.influence, rowvar=False, bias=True)
    metric = _targeting._metric(sigma, norm)  # type: ignore[arg-type]
    x = evaluation.score
    length = float(np.sqrt(x @ metric @ x))
    direction = _targeting._direction(problem, evaluation, metric @ x / length, dlam)
    factual = np.stack([(problem.arm == a) for a in (0, 1)])[:, None, :, None]

    def loglik(step: float) -> float:
        # The multinomial likelihood of each cell's jumps at the received arm.
        jumps = (_targeting.tilt_jumps(dlam, step * direction) * factual).sum(axis=0)
        none = 1.0 - jumps.sum(axis=0)
        stay = problem.at_risk - problem.events.sum(axis=0)
        return (
            float(
                np.sum(problem.events * np.log(np.where(problem.events > 0, jumps, 1.0)))
                + np.sum(stay * np.log(none))
            )
            / problem.n
        )

    h = 1e-6
    derivative = (loglik(h) - loglik(-h)) / (2 * h)
    assert derivative == pytest.approx(length, rel=1e-6)


# ------------------------------------------------------------------- check 5


def test_incidences_and_survival_add_to_one_along_the_walk(
    wrong_hazard: tuple[Problem, np.ndarray],
) -> None:
    problem, dlam = wrong_hazard
    result = walk(problem, dlam, cutoff=1e-7, max_steps=50)
    survival, incidence = _targeting.curves(result.dlam)
    np.testing.assert_allclose(survival + incidence.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(np.diff(incidence, axis=-1) >= -1e-15)


# ------------------------------------------------------------- check 6: Cox


def _cox_sample(n: int = 400, seed: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    A = rng.integers(0, 2, n)
    L = rng.normal(size=(n, 2))
    T = rng.exponential(1 / np.exp(0.5 * A - 0.3 * L[:, 0]))
    C = rng.exponential(2.0, n)
    time = np.round(np.minimum(T, C), 2)  # ties
    return np.column_stack([A, L]), time, (T <= C).astype(float)


def test_the_cox_fit_solves_its_score_with_the_exact_hessian() -> None:
    X, time, event = _cox_sample()
    model = CoxHazard("main").fit(X, time, event)
    Z = _design(X, "main")
    sets = _risk_sets(time, event)
    _, grad, info = _loglik_parts(model.coef_, Z, sets)
    assert np.max(np.abs(grad)) < 1e-9
    step = 1e-6
    numeric = np.array(
        [
            (
                _loglik_parts(model.coef_ + step * e, Z, sets)[1]
                - _loglik_parts(model.coef_ - step * e, Z, sets)[1]
            )
            / (2 * step)
            for e in np.eye(3)
        ]
    )
    np.testing.assert_allclose(-numeric, info, atol=1e-6)


def test_at_zero_coefficients_the_baseline_is_nelson_aalen_and_the_score_is_log_rank() -> None:
    X, time, event = _cox_sample()
    pooled = StratifiedNelsonAalen(by=()).fit(X, time, event)
    nearly_zero = CoxHazard("treatment", penalty=1e12).fit(X, time, event)
    grid = np.linspace(0.0, 3.0, 13)
    np.testing.assert_allclose(
        nearly_zero.cumulative_hazard(X[:2], grid), pooled.cumulative_hazard(X[:2], grid), atol=1e-9
    )
    sets = _risk_sets(time, event)
    _, grad, _ = _loglik_parts(np.zeros(1), X[:, :1], sets)
    observed = event[X[:, 0] == 1].sum()
    expected = sum(
        d * np.mean(X[time >= t, 0]) for t, d in zip(sets.times, sets.deaths, strict=True)
    )
    assert grad[0] == pytest.approx(observed - expected, rel=1e-12)


def test_a_hand_computed_tied_example() -> None:
    # Two events tie at t = 1 among four units at risk; one more at t = 2 among two.
    X = np.array([[0.0], [1.0], [0.0], [1.0]])
    time = np.array([1.0, 1.0, 2.0, 3.0])
    event = np.array([1.0, 1.0, 1.0, 0.0])
    model = CoxHazard("treatment").fit(X, time, event)
    beta = model.coef_[0]
    # Breslow: score = sum over events of x - (2 * S1/S0 at t=1) - (S1/S0 at t=2) = 0
    s0_1, s1_1 = 2 + 2 * np.exp(beta), 2 * np.exp(beta)
    s0_2, s1_2 = 1 + np.exp(beta), np.exp(beta)
    assert 1 - 2 * s1_1 / s0_1 - s1_2 / s0_2 == pytest.approx(0.0, abs=1e-10)
    jumps = model.cumulative_hazard(np.array([[0.0]]), np.array([1.0, 2.0]))[0]
    assert jumps[0] == pytest.approx(2 / s0_1, rel=1e-10)
    assert jumps[1] - jumps[0] == pytest.approx(1 / s0_2, rel=1e-10)


def test_the_selector_compares_like_with_like_and_refuses_a_mixed_library() -> None:
    X, time, event = _cox_sample()
    folds = np.arange(time.size) % 5
    selection = select_hazard(
        [CoxHazard("treatment"), CoxHazard("main"), CoxHazard("interaction")], X, time, event, folds
    )
    assert selection.chosen_name in {"CoxHazard('main')", "CoxHazard('interaction')"}
    assert np.isfinite(partial_log_likelihood(selection.model, X, time, event))
    with pytest.raises(CapabilityError, match="same risk sets"):
        select_hazard([CoxHazard("main"), StratifiedNelsonAalen((0,))], X, time, event, folds)


def test_a_member_with_a_non_finite_loss_never_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.survival import cox

    X, time, event = _cox_sample()
    folds = np.arange(time.size) % 5
    library = [CoxHazard("treatment"), CoxHazard("main"), CoxHazard("interaction")]
    original = cox.partial_log_likelihood

    def broken(model: Any, *args: Any) -> float:
        return float("nan") if model.terms != "treatment" else original(model, *args)

    monkeypatch.setattr(cox, "partial_log_likelihood", broken)
    assert select_hazard(library, X, time, event, folds).chosen_name == "CoxHazard('treatment')"
    monkeypatch.setattr(cox, "partial_log_likelihood", lambda *args: float("nan"))
    with pytest.raises(DataError, match="non-finite cross-validated loss"):
        select_hazard(library, X, time, event, folds)


def test_a_newton_step_that_fails_every_halving_is_not_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Away from zero the likelihood is not finite, as when a risk set's weights underflow at a
    # monotone-likelihood boundary: the fit stays at its last resolved coefficients and warns.
    from cleverly.survival import cox

    X, time, event = _cox_sample()
    original = cox._loglik

    # A halving trial reads the log likelihood alone.
    def overflowing(beta: np.ndarray, *args: Any) -> float:
        return original(beta, *args) if not np.any(beta) else float("nan")

    monkeypatch.setattr(cox, "_loglik", overflowing)
    with pytest.warns(ConvergenceWarning, match="last fit whose likelihood was resolved"):
        model = CoxHazard("main").fit(X, time, event)
    assert not model.converged_
    assert not model.monotone_likelihood_  # stuck at zero, not pinned at the range's edge
    np.testing.assert_array_equal(model.coef_, 0.0)


def test_a_trial_whose_likelihood_reads_plus_infinity_is_not_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An underflowed risk set gives log(0) = -inf and a likelihood of +inf, which a plain
    # "not lower" test accepts.
    from cleverly.survival import cox

    X, time, event = _cox_sample()
    original = cox._loglik

    def underflowing(beta: np.ndarray, *args: Any) -> float:
        return original(beta, *args) if not np.any(beta) else float("inf")

    monkeypatch.setattr(cox, "_loglik", underflowing)
    with pytest.warns(ConvergenceWarning, match="last fit whose likelihood was resolved"):
        model = CoxHazard("main").fit(X, time, event)
    np.testing.assert_array_equal(model.coef_, 0.0)


def _heavy_tailed_sample(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A regular law whose covariate is lognormal: one outlier dominates the risk weights."""
    rng = np.random.default_rng(seed)
    L = rng.lognormal(0.0, 2.5, n)
    A = rng.binomial(1, 0.5, n)
    hazard = np.exp(0.5 * A + np.log(L))
    T = rng.exponential(1 / hazard)
    C = rng.exponential(2 * np.median(1 / hazard), n)
    return np.column_stack([A, L]), np.minimum(T, C), (T <= C).astype(float)


@pytest.mark.parametrize(("n", "seed"), [(1000, 1), (2000, 3)])
def test_a_newton_step_past_the_resolved_range_on_regular_data_is_halved(
    monkeypatch: pytest.MonkeyPatch, n: int, seed: int
) -> None:
    # Newton's first steps on these draws spread the linear predictor past the bound, where risk
    # sets underflow to +inf, though the maximum is interior. Halving and carrying on reaches it;
    # taking the +inf trial (main) or stopping at the bound does not.
    from cleverly.survival import cox

    X, time, event = _heavy_tailed_sample(n, seed)
    reached: list[float] = []
    original = cox._loglik

    def recording(beta: np.ndarray, Z: np.ndarray, sets: Any) -> Any:
        reached.append(float(np.ptp(Z @ beta)))
        return original(beta, Z, sets)

    # Halving trials read the log likelihood alone.
    monkeypatch.setattr(cox, "_loglik", recording)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = CoxHazard("main").fit(X, time, event)
    assert model.converged_ and not model.monotone_likelihood_
    assert np.ptp(model.linear_predictor(X)) < 0.5 * cox._SPREAD_MAX
    _, grad, _ = cox._loglik_parts(
        model._zs_beta, model._standardize(_design(X, "main")), _risk_sets(time, event)
    )
    assert np.max(np.abs(grad)) < 1e-9
    # The witness is live: the bound turned a trial away before it was evaluated.
    monkeypatch.setattr(cox, "_SPREAD_MAX", np.inf)
    reached.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        CoxHazard("main").fit(X, time, event)
    assert max(reached) > 0.8 * float(np.log(np.finfo(float).max))


def _ordered_sample(n: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every row an event, in the order of covariate 1: a monotone partial likelihood."""
    rng = np.random.default_rng(1)
    L = rng.normal(size=(n, 2))
    A = rng.integers(0, 2, n)
    time = np.argsort(np.argsort(-L[:, 0])).astype(float) + 1.0
    return np.column_stack([A, L]), time, np.ones(n)


def test_a_separated_fit_stops_inside_the_resolved_range_and_says_why() -> None:
    from cleverly.survival import cox

    X, time, event = _ordered_sample()
    times = np.quantile(time, [0.1, 0.5, 0.9])
    for terms in ("main", "interaction"):
        with pytest.warns(ConvergenceWarning, match="coefficients of covariate 1 may be infinite"):
            model = CoxHazard(terms).fit(X, time, event)
        assert model.monotone_likelihood_ and not model.converged_
        # Pinned at the edge of the resolved range, not stalled short of it.
        reach = np.ptp(model.linear_predictor(X))
        assert 0.5 * cox._SPREAD_MAX < reach <= cox._SPREAD_MAX
        assert np.all(np.isfinite(model.baseline_jumps_)) and np.all(model.baseline_jumps_ > 0)
        # Finite on the rows and on both treatment-set copies the engine predicts at.
        for arm in (0, 1):
            Xa = X.copy()
            Xa[:, 0] = arm
            assert np.all(np.isfinite(model.cumulative_hazard(Xa, times)))
        # The run is along covariate 1, far past where a regular fit would sit.
        others = np.delete(np.abs(model.coef_), 1)
        assert abs(model.coef_[1]) > 10 * np.max(others)


def test_a_ridge_penalty_gives_the_separated_data_a_finite_maximum() -> None:
    X, time, event = _ordered_sample()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = CoxHazard("main", penalty=1.0).fit(X, time, event)
    assert model.converged_ and not model.monotone_likelihood_


def test_an_arm_without_events_is_reported_and_its_fit_is_unchanged_by_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The score tolerance is met with the treatment coefficient running to -infinity: the fit
    # is the likelihood's limit, and only coxph's infinite-coefficient test can tell.
    from cleverly.survival import cox

    X, time, event = _cox_sample()
    event = np.where(X[:, 0] == 1, 0.0, event)
    for terms in ("treatment", "interaction"):
        # Only the running column is named, not the columns coupled to it.
        with pytest.warns(
            ConvergenceWarning, match=r"coefficients of the treatment may be infinite\."
        ):
            CoxHazard(terms).fit(X, time, event)
    with pytest.warns(ConvergenceWarning, match=r"coefficients of the treatment may be infinite\."):
        model = CoxHazard("main").fit(X, time, event)
    assert model.converged_ and model.monotone_likelihood_
    assert model.coef_[0] < -10
    # Inside the resolved range the bound changes nothing, bit for bit.
    monkeypatch.setattr(cox, "_SPREAD_MAX", np.inf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        unbounded = CoxHazard("main").fit(X, time, event)
    np.testing.assert_array_equal(model.coef_, unbounded.coef_)
    # Control: without the infinite-coefficient test the separation goes unreported.
    monkeypatch.setattr(cox, "_INF_EPS", np.inf)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        silent = CoxHazard("main").fit(X, time, event)
    assert not silent.monotone_likelihood_


@pytest.mark.parametrize("code", [1, 0], ids=["outcome", "censoring"])
def test_a_hazard_without_events_in_one_arm_still_gives_finite_estimates(code: int) -> None:
    # One treated event of the modelled hazard (cause 1, or censoring) is kept, so the arm passes
    # the engine's checks while every training fold without that unit has none: the hazard's Cox
    # fits there are separated. Censored treated rows become deaths in the censoring case.
    frame = _sample()
    treated = (frame["Z"] == 1) & (frame["event"] == code)
    keep = frame.index[treated & (frame["time"] < 1.0)][0]
    frame.loc[treated & (frame.index != keep), "event"] = 1 if code == 0 else 0
    with pytest.warns(ConvergenceWarning, match="monotone partial likelihood"):
        fit = ContinuousSurvivalTMLE([1.0], n_folds=2, learner_folds=2, random_state=0).fit(
            frame, time="time", event="event", treatment="Z", baseline=["X3"]
        )
    assert all(np.isfinite(e.psi) and np.isfinite(e.std_error) for e in fit.values())


def test_a_regular_fit_reports_no_monotone_likelihood() -> None:
    X, time, event = _cox_sample()
    for terms in ("treatment", "main", "interaction"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model = CoxHazard(terms).fit(X, time, event)
        assert model.converged_ and not model.monotone_likelihood_


# --------------------------------------------------------- end to end and refusals


def _sample(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X3 = rng.normal(size=n)
    Z = rng.binomial(1, 1 / (1 + np.exp(-X3)))
    h1 = np.exp(-1.5 + 0.5 * X3 - Z)
    h2 = np.exp(-2.0 - 0.5 * X3 - 0.5 * Z)
    T = rng.exponential(1 / (h1 + h2))
    cause = np.where(rng.uniform(size=n) < h1 / (h1 + h2), 1, 2)
    C = rng.exponential(1 / 0.15, n)
    return pd.DataFrame(
        {"time": np.minimum(T, C), "event": np.where(T <= C, cause, 0), "Z": Z, "X3": X3}
    )


def _design_continuous(**extra: Any) -> TimeToEvent:
    return TimeToEvent(
        time="time", event="event", treatment="Z", baseline=["X3"], grid="continuous", **extra
    )


def test_the_study_route_reports_every_risk_and_contrast() -> None:
    study = CausalStudy(_sample(), design=_design_continuous(causes={1: "relapse", 2: "death"}))
    effect = study.identify(
        RegimeContrast({"treated": 1, "control": 0}, reference="control", horizons=[0.5, 1.0])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = effect.estimate(random_state=0, cross_fit=False)
    import inspect
    from typing import get_overloads

    assert len(result.curve()) == 12
    for estimate in (study.estimate, effect.estimate):
        general = get_overloads(inspect.unwrap(estimate))[-1]
        for fn in (general, estimate):
            assert type(result).__name__ in str(inspect.signature(fn).return_annotation)
    assert "cif_regimen[treated, death @ t=1]" in result
    assert "ate_regimen[treated vs control, relapse @ t=0.5]" in result
    assert result.record.converged
    assert not result.record.cross_fitted
    assert 0.0 <= result["cif_regimen[control, relapse @ t=1]"].psi <= 1.0


def test_a_study_fit_stamps_its_protocol_and_the_engine_its_data_and_folds() -> None:
    from tests.unit.summary_fixtures.setup import protocol

    frame = _sample(n=300)
    contrast = RegimeContrast({"treated": 1, "control": 0}, reference="control", horizons=[1.0])
    results = []
    for declared in (protocol(), protocol(horizon="60 days after discharge"), None):
        study = CausalStudy(frame, design=_design_continuous(), protocol=declared)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results.append(study.identify(contrast).estimate(random_state=0, cross_fit=False))
    first, second, plain = (result.provenance for result in results)
    assert first.protocol_fingerprint == protocol().fingerprint
    assert second.protocol_fingerprint not in (None, first.protocol_fingerprint)
    assert plain.protocol_fingerprint is None
    assert first.data_fingerprint == plain.data_fingerprint
    assert first.fold_fingerprint == plain.fold_fingerprint
    assert (first.n, first.n_covariates, first.random_state) == (300, 1, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        moved = (
            CausalStudy(frame.assign(X3=frame["X3"] + 1.0), design=_design_continuous())
            .identify(contrast)
            .estimate(random_state=0, cross_fit=False)
        )
    assert moved.provenance.data_fingerprint != plain.data_fingerprint


def test_the_fold_digest_reads_the_folds_and_the_run_id_and_seed_are_the_callers() -> None:
    from cleverly.provenance import fold_fingerprint

    frame = _sample(n=300)
    contrast = RegimeContrast({"treated": 1, "control": 0}, reference="control", horizons=[1.0])
    question = CausalStudy(frame, design=_design_continuous()).identify(contrast)
    fits = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in (0, 1, None):
            fits[seed] = question.estimate(random_state=seed, n_folds=2, run_id="job-42")
    zero, one, unseeded = fits[0], fits[1], fits[None]
    assert zero.provenance.fold_fingerprint == fold_fingerprint([zero.estimator._outer_folds])
    assert zero.provenance.fold_fingerprint != one.provenance.fold_fingerprint
    assert zero.provenance.run_id == "job-42"
    assert unseeded.provenance.random_state is None


def test_a_polars_frame_comes_back_as_polars_and_the_result_saves(tmp_path: Any) -> None:
    pl = pytest.importorskip("polars")
    import cleverly

    study = CausalStudy(pl.from_pandas(_sample(300)), design=_design_continuous())
    effect = study.identify(RegimeMean({"1": 1, "0": 0}, horizons=[1.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = effect.estimate(random_state=0, cross_fit=False)
    frame = result.to_frame()
    assert isinstance(frame, pl.DataFrame)
    assert list(frame["estimand"]) == list(result)
    loaded = cleverly.load(result.save(tmp_path / "fit.joblib"))
    assert {k: v.psi for k, v in loaded.items()} == {k: v.psi for k, v in result.items()}
    assert loaded.backend == "polars"


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({"cluster": "X3"}, "cluster"),
        ({"eliminate": ("death",), "causes": {1: "relapse", 2: "death"}}, "eliminate"),
        ({"continuous_treatment": True}, "continuous_treatment"),
    ],
)
def test_the_design_refuses_what_has_no_continuous_form(extra: dict[str, Any], match: str) -> None:
    with pytest.raises(CapabilityError, match=match):
        _design_continuous(**extra)


def test_other_methods_estimands_and_settings_refuse() -> None:
    study = CausalStudy(_sample(), design=_design_continuous())
    effect = study.identify(RegimeMean({"1": 1, "0": 0}, horizons=[1.0]))
    with pytest.raises(CapabilityError, match="only the one-step TMLE has a continuous-time"):
        effect.estimate(method="gcomp")
    with pytest.raises(MethodConfigurationError, match="q_bounds"):
        effect.estimate(q_bounds=(0.1, 0.9))
    with pytest.raises(CapabilityError, match="two static arms"):
        study.identify(RegimeMean({"1": 1}, horizons=[1.0]))
    with pytest.raises(DataError, match="horizons"):
        study.identify(RegimeMean({"1": 1, "0": 0}))


def test_a_flexible_treatment_learner_needs_cross_fitting() -> None:
    from sklearn.ensemble import RandomForestClassifier

    with pytest.raises(CapabilityError, match="cross_fit=True"):
        ContinuousSurvivalTMLE([1.0], cross_fit=False, treatment_learner=RandomForestClassifier())


def test_a_target_before_any_event_of_a_cause_in_an_arm_is_refused() -> None:
    frame = _sample()
    early = float(frame["time"][frame["event"] > 0].min()) / 2
    with pytest.raises(DataError, match="no event of cause"):
        ContinuousSurvivalTMLE([early], cross_fit=False).fit(
            frame, time="time", event="event", treatment="Z", baseline=["X3"]
        )


# ------------------------------------------------- the engine's own assembly (review items)


def _exact_propensity(learner, L, A, train, predict, folds, random_state):  # type: ignore[no-untyped-def]
    """The law's own treatment probability: the arm share at each covariate value."""
    p = np.array([np.mean(A[L[:, 0] == w] == 1) for w in L[:, 0]])
    return p[predict], None


def test_the_engine_assembles_the_exact_influence_curve(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_fit_arrays`` itself, not a hand-built problem: tie shift, S_c(u-), pi and weights.

    With saturated hazards and the law's own treatment probability the engine's influence
    curve is the Gateaux derivative.  Dropping the censoring tie shift, reading S_c(u) for
    S_c(u-), or swapping the arms of pi each moves it far past the tolerance.
    """
    from cleverly.survival import engine

    data = _law()
    frame = data["frame"]
    monkeypatch.setattr(engine, "_fit_propensity", _exact_propensity)
    fit = ContinuousSurvivalTMLE(
        list(HORIZONS),
        cross_fit=False,
        hazard_library=[StratifiedNelsonAalen((0, 1))],
        censoring_library=[StratifiedNelsonAalen((0, 1))],
        tol=1e-12,
        random_state=0,
        causes={1: "1", 2: "2"},
        arms={"0": 0, "1": 1},
        simultaneous=False,
    ).fit(frame, time="time", event="event", treatment="A", baseline=["W"])
    error = max(
        np.max(
            np.abs(
                fit[f"cif_regimen[{a}, {j} @ t={h}]"].influence_curve[data["first"]]
                - _gateaux(a, h, j)
            )
        )
        for a, j, h in TARGETS
    )
    assert error < 1e-10


def test_cross_fitting_trains_every_nuisance_without_the_held_out_fold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cleverly.survival import engine

    frame = _sample(300)
    sizes: list[int] = []
    original = engine.select_hazard

    def recording(library, X, time, event, folds):  # type: ignore[no-untyped-def]
        sizes.append(len(time))
        return original(library, X, time, event, folds)

    monkeypatch.setattr(engine, "select_hazard", recording)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ContinuousSurvivalTMLE([1.0], n_folds=3, learner_folds=3, random_state=0).fit(
            frame, time="time", event="event", treatment="Z", baseline=["X3"]
        )
    assert fit.record.cross_fitted and fit.n_folds == 3
    # Three folds, two causes and the censoring hazard: nine selections, each on two folds.
    assert len(sizes) == 9
    assert max(sizes) < 300 and min(sizes) >= 190
    assert all(np.isfinite(e.psi) and e.std_error > 0 for e in fit.values())


def test_a_walk_that_stops_early_warns_and_says_so() -> None:
    from cleverly.exceptions import ConvergenceWarning

    with pytest.warns(ConvergenceWarning, match="stopped after 1 steps"):
        fit = ContinuousSurvivalTMLE(
            [0.5, 1.0], cross_fit=False, max_iter=1, tol=1e-12, random_state=0
        ).fit(_sample(), time="time", event="event", treatment="Z", baseline=["X3"])
    assert not fit.record.converged and fit.record.steps == 1
    assert "continuous_not_converged" in fit.summary().note_codes


def test_a_floor_raised_until_it_binds_is_counted() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ContinuousSurvivalTMLE([1.0], cross_fit=False, g_bounds=0.6, random_state=0).fit(
            _sample(), time="time", event="event", treatment="Z", baseline=["X3"]
        )
    assert 0.0 < fit.record.bounded_share < 1.0
    assert 0.0 < fit.record.last_time_floor_share <= 1.0


def test_a_target_past_one_arms_follow_up_is_refused() -> None:
    rng = np.random.default_rng(1)
    n = 400
    X3 = rng.normal(size=n)
    Z = rng.binomial(1, 0.5, n)
    T = rng.exponential(1 / np.exp(-2 + 0.3 * X3 - 0.5 * Z))
    C = np.where(Z == 0, 3.0, 20.0)
    frame = pd.DataFrame(
        {"time": np.minimum(T, C), "event": (T <= C).astype(int), "Z": Z, "X3": X3}
    )
    with pytest.raises(DataError, match="followed only to"):
        ContinuousSurvivalTMLE([2.0, 6.0], cross_fit=False).fit(
            frame, time="time", event="event", treatment="Z", baseline=["X3"]
        )


@pytest.mark.parametrize(
    ("jump", "bounded", "match"),
    [
        (0.5, True, "falls below 1e-250 by its own observed time"),
        (0.45, False, "falls below 1e-250 by its own observed time"),
        (np.inf, False, "infinite hazard jump"),
    ],
)
def test_an_initial_fit_that_breaks_the_product_limit_is_a_data_failure(
    jump: float, bounded: bool, match: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Both checks read the fitted hazards of one draw, so they raise DataError, which a study
    # records as a failed replicate; a CapabilityError would stop the whole run.  Two causes at
    # 0.5 each sum to one at every cell: the jump bound scales every cell to 1 - 1e-8, and the
    # survival then underflows, as it does unbounded at 0.45 each.  An infinite jump has no
    # share to keep, so it is refused before any survival.
    from cleverly.survival import _chunked

    acted: list[bool] = []
    bound = _chunked.bound_jumps

    def recording(dlam: np.ndarray) -> np.ndarray | None:
        scaled = bound(dlam)
        acted.append(scaled is not None)
        return scaled

    monkeypatch.setattr(_chunked, "_jumps", lambda cumulative: np.full(cumulative.shape, jump))
    monkeypatch.setattr(_chunked, "bound_jumps", recording)
    with pytest.raises(DataError, match=match) as caught:
        ContinuousSurvivalTMLE([2.0], cross_fit=False).fit(
            _sample(), time="time", event="event", treatment="Z", baseline=["X3"]
        )
    assert acted and all(value == bounded for value in acted)
    # An underflow after the bound names the bound and the extrapolation.
    assert ("The hazard model also put a combined jump" in str(caught.value)) is bounded


def test_a_declared_cause_with_no_event_is_refused() -> None:
    frame = _sample()
    frame["event"] = np.where(frame["event"] == 2, 0, frame["event"])
    with pytest.raises(CapabilityError, match="have no event"):
        ContinuousSurvivalTMLE([1.0], cross_fit=False, causes={1: "relapse", 2: "death"}).fit(
            frame, time="time", event="event", treatment="Z", baseline=["X3"]
        )


def _fit_columns(estimator: ContinuousSurvivalTMLE, frame: pd.DataFrame, **columns: Any) -> Any:
    """Fit ``frame`` on the test sample's columns, any of them replaced by ``columns``."""
    named = {"time": "time", "event": "event", "treatment": "Z", "baseline": ["X3"]} | columns
    return estimator.fit(frame, **named)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda f: f.assign(event=0), "has no event"),
        (lambda f: f.assign(Z=1), "holds one level"),
    ],
)
def test_a_sample_without_events_or_a_second_arm_is_a_data_error(
    monkeypatch: pytest.MonkeyPatch, change: Any, match: str
) -> None:
    """X170-F1: both refuse before the nuisance phase, not deep in the walk."""

    def no_nuisance(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the nuisance phase ran")

    monkeypatch.setattr("cleverly.survival.engine.seed_unset", no_nuisance)
    with pytest.raises(DataError, match=match):
        _fit_columns(ContinuousSurvivalTMLE([1.0], cross_fit=False), change(_sample()))


def test_a_declared_arm_absent_from_the_sample_is_a_data_error() -> None:
    frame = _sample().assign(Z=1)
    estimator = ContinuousSurvivalTMLE([1.0], cross_fit=False, arms={"t": 1, "c": 0})
    with pytest.raises(DataError, match="No unit in this sample is in arm 'c'"):
        _fit_columns(estimator, frame)


def test_an_empty_baseline_or_a_missing_column_is_refused() -> None:
    estimator = ContinuousSurvivalTMLE([1.0], cross_fit=False)
    with pytest.raises(ValueError, match="baseline names at least one covariate"):
        _fit_columns(estimator, _sample(), baseline=[])
    with pytest.raises(DataError, match="no column for time 'stop'"):
        _fit_columns(estimator, _sample(), time="stop")
    with pytest.raises(DataError, match="baseline 'X9'"):
        _fit_columns(estimator, _sample(), baseline=["X3", "X9"])
    with pytest.raises(DataError, match="baseline 'X9'"):
        _fit_columns(estimator, _sample(), baseline=(name for name in ["X3", "X9"]))


@pytest.mark.parametrize(
    ("setting", "match"),
    [
        ({"n_folds": 1}, "n_folds is an integer of at least 2"),
        ({"learner_folds": 1}, "learner_folds is an integer of at least 2"),
        ({"g_bounds": 0}, "g_bounds is 'auto'"),
        ({"g_bounds": -1.0}, "g_bounds is 'auto'"),
        ({"g_bounds": 1.0}, "g_bounds is 'auto'"),
        ({"g_bounds": "none"}, "g_bounds is 'auto'"),
        ({"tilt": "bogus"}, "tilt is 'all' or 'factual'"),
        ({"step_size": 0.0}, "step_size is a positive finite number"),
        ({"step_size": float("inf")}, "step_size is a positive finite number"),
        ({"step_size": "x"}, "step_size is a positive finite number"),
        ({"tol": -1.0}, "tol is None or a positive finite number"),
        ({"tol": 0.0}, "tol is None or a positive finite number"),
        ({"tol": "x"}, "tol is None or a positive finite number"),
        ({"max_iter": -1}, "max_iter is a non-negative integer"),
        ({"max_iter": 2.5}, "max_iter is a non-negative integer"),
        ({"hazard_library": []}, "hazard_library names at least one learner"),
        ({"censoring_library": ()}, "censoring_library names at least one learner"),
    ],
)
def test_a_setting_outside_its_domain_is_refused_at_construction(
    setting: dict[str, Any], match: str
) -> None:
    """X170-F2: each setting is checked when the estimator is built, not run as another."""
    with pytest.raises(ValueError, match=match):
        ContinuousSurvivalTMLE([1.0], **setting)


def test_more_folds_than_the_data_allow_is_a_data_error() -> None:
    """X170-F2: the split would silently have fewer folds than the record states."""
    frame = _sample(n=300)
    largest = int(np.bincount(frame["event"]).max())
    with pytest.raises(DataError, match=f"the largest code holds {largest}"):
        _fit_columns(ContinuousSurvivalTMLE([1.0], n_folds=largest + 1), frame)


def test_the_study_route_answers_the_setup_questions_and_reads_the_band_default() -> None:
    from cleverly.sensitivity import evalue

    study = CausalStudy(_sample(300), design=_design_continuous())
    effect = study.identify(RegimeContrast({"t": 1, "c": 0}, reference="c", horizons=[1.0]))
    assert "continuous follow-up" in str(study.summary())
    assert "result.record.bounded_share" in str(effect.summary())
    methods = {record.name: record.available for record in effect.available_methods()}
    assert [name for name, ok in methods.items() if ok] == ["tmle"]
    with pytest.raises(MethodConfigurationError, match="upper bound is 1"):
        effect.estimate(g_bounds=(0.05, 0.95))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = effect.estimate(cross_fit=False, random_state=0)
    assert fit.simultaneous is not None
    with pytest.raises(CapabilityError, match="so it needs the pair"):
        evalue(fit)


def test_the_initial_estimates_are_the_plug_in_before_any_step() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ContinuousSurvivalTMLE([0.5, 1.0], cross_fit=False, tol=10.0, random_state=0).fit(
            _sample(), time="time", event="event", treatment="Z", baseline=["X3"]
        )
    assert fit.record.steps == 0
    initial = fit.initial_estimates
    assert set(initial) == {name for name in fit if not name.startswith("rr_regimen")}
    assert all(abs(initial[name] - fit[name].psi) < 1e-12 for name in initial)


# Under the raised floor convergence depends on the draw: seeds 0 to 5 converge at 0, 1, 2 and
# 5 with the hazards fitted on all follow-up, and at 1, 2 and 5 on the window (Fix-21), so the
# test reads two draws that converge under the window fit.
@pytest.mark.parametrize("seed", [1, 2])
def test_pairs_that_reach_the_survival_floor_are_held_and_the_walk_still_converges(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The floor is raised to the initial fit's smallest survival at the last target, so a step
    # that lowers that unit's survival meets it at once.  Rejecting such steps left the walk
    # halving to its minimum step unconverged (10 to 14 steps, 34 to 38 halvings); holding those
    # pairs for the step lets the others bring every score under the cutoff.
    from tests.studies import continuous_survival as study

    monkeypatch.setattr(_targeting, "WALK_SURVIVAL_FLOOR", 1.0)
    frame = study.sample(600, seed, law_name="dependent_censoring")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = study.fit_with(frame, study.engine(cross_fit=False, hazard_wrong=True))
    assert fit.record.frozen_share > 0.0
    assert fit.record.converged


def test_the_support_reads_the_measured_configuration_and_times() -> None:
    frame = _sample(1_000, seed=4)
    observed = frame.loc[frame["event"] > 0, "time"].to_numpy()
    early, middle, late = (float(np.quantile(observed, q)) for q in (0.25, 0.5, 0.75))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ContinuousSurvivalTMLE(
            [early, middle, late], simultaneous=True, n_multiplier=200, random_state=0
        ).fit(frame, time="time", event="event", treatment="Z", baseline=["X3"])
    labels = {name: estimate.support.label for name, estimate in fit.items()}
    for name, label in labels.items():
        gated = not name.startswith("rr_regimen") and f"t={early!r}]" not in name
        assert label == ("supported" if gated else "experimental"), name
    early_name = next(name for name in fit if f"t={early!r}]" in name)
    assert "9 of the 30 rows of the continuous-survival-variance study" in (
        fit[early_name].support.reason
    )
    assert fit.simultaneous is not None
    assert fit.simultaneous.support.label == "experimental"
    in_sample = ContinuousSurvivalTMLE([middle], cross_fit=False, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refit = in_sample.fit(frame, time="time", event="event", treatment="Z", baseline=["X3"])
    # The variance study's in-sample cell measures this configuration at n = 1,000 (Eric,
    # 2026-11-25): risks and differences read supported and name that study alone.
    for name, estimate in refit.items():
        if name.startswith("rr_regimen"):
            assert estimate.support.label == "experimental", name
        else:
            assert estimate.support.label == "supported", name
            assert estimate.support.evidence == ("continuous-survival-variance",), name
    smaller = ContinuousSurvivalTMLE([middle], cross_fit=False, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        half = smaller.fit(
            frame.iloc[:999], time="time", event="event", treatment="Z", baseline=["X3"]
        )
    assert all(estimate.support.label == "experimental" for estimate in half.values())
    assert all("in-sample and has 999 units" in e.support.reason for e in half.values())
    changed = ContinuousSurvivalTMLE([middle], step_size=0.05, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stepped = changed.fit(frame, time="time", event="event", treatment="Z", baseline=["X3"])
    assert all("step_size" in estimate.support.reason for estimate in stepped.values())
    small = ContinuousSurvivalTMLE([middle], n_folds=5, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        half = small.fit(
            frame.iloc[:600], time="time", event="event", treatment="Z", baseline=["X3"]
        )
    assert all("n_folds" in estimate.support.reason for estimate in half.values())
    # 600 units clear the size floor of 500 the variance study measured: only n_folds binds.
    assert not any("600 units" in estimate.support.reason for estimate in half.values())


# ---------------------------------------------------------------------- the fitting window


def _window_draw(seed: int, *, cause_switch: bool = False, n: int = 4000) -> pd.DataFrame:
    """Censoring proportional in L (coefficient 0.6), follow-up ended at day 30.

    ``cause_switch`` gives the death hazard ratio 2 on L before day 15 and 1 after, so a cause
    fit read past the window bends; otherwise death is proportional (0.3 on A and on L).
    """
    rng = np.random.default_rng(seed)
    L = rng.normal(size=n)
    A = (rng.random(n) < 0.5).astype(float)
    if cause_switch:
        rate = 0.03 * np.exp(np.log(2.0) * L)
        early = rng.exponential(1 / rate)
        death = np.where(early < 15.0, early, 15.0 + rng.exponential(1 / 0.03, n))
    else:
        death = rng.exponential(1 / (0.02 * np.exp(0.3 * A + 0.3 * L)), n)
    censor = rng.exponential(1 / (0.02 * np.exp(0.6 * L)), n)
    time = np.minimum.reduce([death, censor, np.full(n, 30.0)])
    return pd.DataFrame({"time": time, "event": np.where(time == death, 1, 0), "A": A, "L": L})


def _slope_on_l(model: Any) -> float:
    return float(np.diff(model.linear_predictor(np.array([[0.0, 0.0], [0.0, 1.0]])))[0])


def _window_fit(frame: pd.DataFrame, horizon: float) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousSurvivalTMLE(
            [horizon],
            cross_fit=False,
            random_state=0,
            max_iter=0,
            hazard_library=[CoxHazard("main")],
            censoring_library=[CoxHazard("main")],
        ).fit(frame, time="time", event="event", treatment="A", baseline=["L"])


def _direct_slope(frame: pd.DataFrame, occurred: np.ndarray, until: float) -> float:
    """A main-terms Cox fit on ``[A, L]`` with follow-up cut at ``until``, its slope on L."""
    X = frame[["A", "L"]].to_numpy(dtype=float)
    time = frame["time"].to_numpy(dtype=float)
    event = occurred & (time <= until)
    model = CoxHazard("main").fit(X, np.minimum(time, until), event.astype(float))
    return _slope_on_l(model)


@pytest.mark.parametrize("horizon", [15.0, 30.0])
def test_the_censoring_fit_stops_short_of_the_last_target_time(horizon: float) -> None:
    """Fix-21: an end of follow-up at day 30 enters no censoring fit, past or at the window.

    The witnesses show the law's feature: fits that read the mass of censorings at day 30
    (through all follow-up, or to day 30 with the mass kept) bend the coefficient to about 0.3.
    """
    frame = _window_draw(1)
    time = frame["time"].to_numpy()
    censored = frame["event"].to_numpy() == 0
    assert np.mean(censored & (time == 30.0)) > 0.2
    assert _direct_slope(frame, censored, np.inf) < 0.42
    if horizon == 30.0:
        assert _direct_slope(frame, censored, 30.0) < 0.42
    fit = _window_fit(frame, horizon)
    assert _slope_on_l(fit.record.censoring.model) == pytest.approx(0.6, abs=0.12)


def test_the_cause_hazards_are_fitted_on_the_window() -> None:
    """Fix-21: a cause hazard proportional on the window (log 2 on L) and not after it."""
    frame = _window_draw(1, cause_switch=True)
    died = frame["event"].to_numpy() == 1
    # Witness: read through all follow-up, the fit bends below the window's coefficient.
    assert _direct_slope(frame, died, np.inf) < np.log(2.0) - 0.12
    fit = _window_fit(frame, 15.0)
    assert _slope_on_l(fit.record.hazards[0].model) == pytest.approx(np.log(2.0), abs=0.12)


def test_a_restricted_horizon_past_the_last_target_time_sets_the_window() -> None:
    """Fix-21: the window runs to the last restricted horizon, 30, where follow-up ends.

    The censoring fit reads the censorings between the target time 15 and 30, and still stops
    short of the mass at 30.
    """
    frame = _window_draw(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ContinuousSurvivalTMLE(
            [15.0],
            restricted_horizons=[30.0],
            cross_fit=False,
            random_state=0,
            max_iter=0,
            hazard_library=[CoxHazard("main")],
            censoring_library=[CoxHazard("main")],
        ).fit(frame, time="time", event="event", treatment="A", baseline=["L"])
    model = fit.record.censoring.model
    cumulative = model.cumulative_hazard(np.zeros((1, 2)), np.array([15.0, 29.9]))
    assert np.diff(cumulative.ravel())[0] > 0.0
    assert _slope_on_l(model) == pytest.approx(0.6, abs=0.12)


def _seconds_fit(gap: int, *, reversal: bool = False, **settings: Any) -> Any:
    """Repeat each 50-person treatment by baseline cell ten times."""
    times = (604800, 1209600, 1209600 + gap, 2419200)
    relapses = ((3, 3, 1, 3), (2, 2, 7, 3)) if reversal else ((4,) * 4, (2,) * 4)
    deaths = (2,) * 4 if reversal else (2, 4, 4, 4)
    rows = []
    for a, counts in enumerate(relapses):
        for x in (0, 1):
            for t, r, d in zip(times, counts, deaths, strict=True):
                rows.extend([(a, x, t, 1)] * r + [(a, x, t, 2)] * d)
            rows.extend([(a, x, 3024000, 0)] * (50 - sum(counts) - sum(deaths)))
    data = pd.DataFrame(rows * 10, columns=["A", "x", "time", "event"]).sample(
        frac=1, random_state=51219
    )
    design = TimeToEvent(
        time="time",
        event="event",
        treatment="A",
        baseline=("x",),
        grid="continuous",
        causes={1: "relapse", 2: "death"},
    )
    target = RegimeContrast({"treated": 1, "control": 0}, reference="control", horizons=times[1:3])
    return CausalStudy(data, design=design).estimate(target, random_state=51219, **settings)


def _check_seconds_findings(row: Any, exported: dict[str, Any]) -> None:
    assert row.cautions == ", ".join(exported["cautions"])
    assert json.loads(row.caution_counts) == exported["caution_counts"]
    assert json.loads(row.assumptions) == exported["assumptions"]


def _check_seconds_curve(fit: Any, expected: list[Any], times: tuple[int, ...]) -> None:
    for chosen in (times, (times[0],), (times[1],)):
        frame = fit.curve(times=chosen)
        assert len(frame) == frame.parameter.nunique() == 6 * len(chosen)
        for arm, cause, time, scale, name, estimate in expected:
            if time not in chosen:
                continue
            (row,) = frame.loc[
                (frame.arm == arm)
                & (frame.cause == cause)
                & (frame.time == time)
                & (frame.scale == scale)
            ].itertuples()
            assert row.parameter == name
            assert (row.psi, row.std_err, row.ci_lower, row.ci_upper) == (
                estimate.psi,
                estimate.std_error,
                *estimate.ci,
            )
            _check_seconds_findings(row, estimate.to_dict())


@pytest.mark.parametrize("gap,second", [(10, "1209610"), (1, "1209601")])
@pytest.mark.parametrize("switched", [True, False])
def test_seconds_keep_each_built_estimate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, gap: int, second: str, switched: bool
) -> None:
    import cleverly
    from cleverly.survival import result
    from cleverly.validation._interpretation import continuous_survival_configuration

    built = []
    original = result.make_estimate

    def capture(*args: Any, **kwargs: Any) -> Any:
        estimate = original(*args, **kwargs)
        built.append(estimate)
        return estimate

    with monkeypatch.context() as patch:
        patch.setattr(result, "make_estimate", capture)
        fit = _seconds_fit(
            gap, cross_fit=False, **({} if switched else {"variance": "influence_curve"})
        )

    coords = [(cause, t) for cause in ("relapse", "death") for t in ("1209600", second)]
    levels = [
        (arm, cause, int(t), "level", f"cif_regimen[{arm}, {cause} @ t={t}]")
        for arm in ("control", "treated")
        for cause, t in coords
    ]
    pair = "treated vs control"
    contrasts = [
        (pair, cause, int(t), scale, f"{head}_regimen[{pair}, {cause} @ t={t}]")
        for cause, t in coords
        for head, scale in (("ate", "difference"), ("rr", "ratio"))
    ]
    names = [coord[-1] for coord in levels + contrasts]
    assert len(built) == 16
    assert [built[4].psi, built[5].psi] == pytest.approx([0.08, 0.12], abs=0.001)
    assert built[8].psi == pytest.approx(built[4].psi - built[0].psi)
    assert built[8].psi < 0
    assert list(fit) == names
    exported = fit.to_dict()["estimates"]
    assert list(exported) == names
    frame = fit.to_frame()
    assert list(frame.estimand) == names
    loaded = cleverly.load(fit.save(tmp_path / "seconds.joblib"))
    assert list(loaded) == names
    expected = []
    for coord, estimate, row in zip(levels + contrasts, built, frame.itertuples(), strict=True):
        name = coord[-1]
        assert fit[name] is estimate
        scope = continuous_survival_configuration(fit, name)
        # Per pair of 50-person cells, 24 then 38 of the 52 events have occurred.
        early = coord[2] == 1209600
        assert scope.min_event_count == (80 if early else 120)
        assert scope.event_share == pytest.approx((24 if early else 38) / 52)
        assert loaded[name].to_dict() == estimate.to_dict()
        for key in ("estimand", "psi", "std_err", "ci_lower", "ci_upper"):
            assert getattr(row, key) == exported[name][key] == estimate.to_dict()[key]
        _check_seconds_findings(row, exported[name])
        _check_seconds_findings(row, estimate.to_dict())
        if coord[3] != "ratio":
            expected.append((*coord, estimate))
    for obj in (fit, loaded):
        _check_seconds_curve(obj, expected, (1209600, 1209600 + gap))

    initial = fit.record.initial_psi
    assert list(fit.initial_estimates.values()) == pytest.approx(
        [*initial, *(np.subtract(initial[4:], initial[:4]))]
    )
    assert list(fit.initial_estimates) == names[:8] + names[8::2]
    cov = fit.predictable
    assert (cov is not None) == switched
    basis = np.eye(8)
    if switched:
        assert cov.targets == tuple(names[:8])
        for i, key in enumerate(names[:8]):
            np.testing.assert_array_equal(cov.gradients[key], basis[i])
    for i in range(4):
        pair_names = (names[4 + i], names[i])
        rr = built[4 + i].psi / built[i].psi
        assert fit.ratio(*pair_names).psi == pytest.approx(rr)
        assert fit.sensitivity.evalue(estimand=pair_names).risk_ratio == pytest.approx(rr)
        if switched:
            diff = basis[4 + i] - basis[i]
            np.testing.assert_array_equal(cov.gradients[names[8 + 2 * i]], diff)
            derived = fit.contrast(
                lambda z: z[0] - z[1], pair_names, gradient=lambda z: np.array([1.0, -1.0])
            )
            assert derived.switched.predictable_variance == pytest.approx(diff @ cov.matrix @ diff)
    with pytest.raises(CapabilityError, match="one cause and one time"):
        fit.ratio(names[4], names[1])
    with pytest.raises(
        CapabilityError, match="not the risks of two regimens at one cause and one horizon"
    ):
        fit.sensitivity.evalue(estimand=(names[4], names[1]))


def test_seconds_cross_fitted_difference_changes_sign() -> None:
    fit = _seconds_fit(1, reversal=True)
    first, second = (
        fit.curve()
        .loc[lambda df: (df.cause == "relapse") & (df.scale == "difference")]
        .itertuples()
    )
    assert (first.time, second.time) == (1209600, 1209601)
    assert first.psi < first.ci_upper < 0 < second.ci_lower < second.psi
