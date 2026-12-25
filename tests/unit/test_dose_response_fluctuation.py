"""Witnesses for the dose-response fluctuation and its standard error (X158-F6).

The fluctuation is :math:`\\operatorname{logit} \\bar Q_\\varepsilon = \\operatorname{logit} \\bar Q +
\\varepsilon w(a)`, scored with the weight :math:`H = w(A)/\\hat g(A \\mid W)`, so the shift at a
quadrature node is :math:`\\varepsilon w(a_k)` and stays bounded however small the density.  The
influence curve takes the residual at the initial regression.  Each check runs on a toy whose
initial regression is misspecified (so :math:`\\varepsilon` is of order one and the two residuals
differ) and whose clever covariate is heavy-tailed (a dose in the density's tail), and each pairs
with a mutation that fails it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from scipy.special import expit, logit
from scipy.stats import norm

from cleverly.dose_response import (
    BOUND,
    DoseResponse,
    _fluctuate,
    cap_score_weight,
    equivalent_kernel,
    influence_curve,
    plug_in,
    solve_fluctuation,
    target_pair,
)
from cleverly.estimators.dose_response import _clever_observed
from cleverly.utils.bounds import OutcomeFloor

FLOOR = OutcomeFloor(BOUND, 1.0 - BOUND)
SUPPORT = (0.0, 6.0)
SIGMA = 0.8


@dataclass(frozen=True)
class Toy:
    y: np.ndarray
    w: np.ndarray
    q_obs: np.ndarray
    q_nodes: np.ndarray
    h_obs: np.ndarray
    w_obs: np.ndarray
    g_nodes: np.ndarray
    node_weight: np.ndarray
    pair_weights: np.ndarray


def _toy(a0: float, *, n: int = 2_000, seed: int = 11, h: float = 0.5) -> Toy:
    """``A | W ~ N(2 + W, 0.8)``, a binary outcome, and an initial regression in ``A`` only."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    a = np.clip(2.0 + w + SIGMA * rng.normal(size=n), *SUPPORT)
    y = rng.binomial(1, expit(-1.0 + 0.5 * a + w)).astype(float)
    rule = DoseResponse((a0,), (h,), SUPPORT).quadrature()
    w_obs = equivalent_kernel(a, a0, h, SUPPORT)
    g_obs = norm.pdf(a, 2.0 + w, SIGMA)
    q_nodes = np.broadcast_to(expit(-0.3 + 0.1 * rule.nodes), (n, rule.nodes.size)).copy()
    return Toy(
        y=y,
        w=w,
        q_obs=expit(-0.3 + 0.1 * a),
        q_nodes=q_nodes,
        h_obs=_clever_observed(w_obs, g_obs),
        w_obs=w_obs,
        g_nodes=norm.pdf(rule.nodes[None, :], (2.0 + w)[:, None], SIGMA),
        node_weight=equivalent_kernel(rule.nodes, a0, h, SUPPORT),
        pair_weights=rule.weights[0],
    )


def _target(toy: Toy, omega: np.ndarray, fluctuation: str = "logistic"):  # type: ignore[no-untyped-def]
    return target_pair(
        toy.y,
        toy.q_obs,
        toy.q_nodes,
        toy.h_obs,
        toy.w_obs,
        toy.node_weight,
        toy.pair_weights,
        omega,
        fluctuation=fluctuation,
        floor=FLOOR,  # type: ignore[arg-type]
    )


def _capped(toy: Toy, omega: np.ndarray) -> np.ndarray:
    """The score weight :func:`target_pair` reads: on these tail toys the cap binds on 1-2 rows."""
    return cap_score_weight(toy.h_obs, omega)[0]


@pytest.fixture(scope="module")
def toy() -> Toy:
    return _toy(4.0)


def test_the_linear_fluctuation_is_the_hajek_one_step(toy: Toy) -> None:
    # psi = Pn[int w Q] + (int w^2) Pn[H (Y - Q)] / Pn[w^2 / g], exactly, with int w^2 from the
    # rule's own quadrature weights (m_k w(a_k) times w(a_k)).
    omega = np.ones_like(toy.y)
    fitted = _target(toy, omega, "linear")
    square = float(toy.pair_weights @ toy.node_weight)
    plug = float(np.mean(toy.q_nodes @ toy.pair_weights))
    h_obs = _capped(toy, omega)
    residual = float(np.mean(h_obs * (toy.y - toy.q_obs)))
    assert abs(residual) > 0.05  # a start far from solving the score
    expected = plug + square * residual / float(np.mean(h_obs * toy.w_obs))
    assert fitted.psi == pytest.approx(expected, rel=1e-12)


def test_the_node_shift_is_epsilon_times_the_weight(toy: Toy) -> None:
    omega = np.ones_like(toy.y)
    epsilon, _, converged = solve_fluctuation(
        toy.y,
        toy.q_obs,
        _capped(toy, omega),
        toy.w_obs,
        omega,
        floor=FLOOR,
    )
    assert converged
    assert abs(epsilon) > 0.1
    targeted = _fluctuate(toy.q_nodes, toy.node_weight, epsilon, "logistic", FLOOR)
    shift = logit(targeted) - logit(np.clip(toy.q_nodes, BOUND, 1.0 - BOUND))
    np.testing.assert_allclose(
        shift, np.broadcast_to(epsilon * toy.node_weight, shift.shape), atol=1e-9
    )
    # Each row's plug-in moves by at most |eps| (int w^2) / 4, since expit has slope <= 1/4.
    fitted = _target(toy, omega)
    plug = float(np.mean(toy.q_nodes @ toy.pair_weights))
    bound = abs(epsilon) * float(np.abs(toy.pair_weights * toy.node_weight).sum()) / 4.0
    assert abs(fitted.psi - plug) <= bound


def test_the_fluctuation_solves_the_efficient_score(toy: Toy) -> None:
    omega = np.ones_like(toy.y)

    def score_at(epsilon: float) -> float:
        fitted = _fluctuate(toy.q_obs, toy.w_obs, epsilon, "logistic", FLOOR)
        return float(np.mean(toy.h_obs * (toy.y - fitted)))

    scale = float(np.std(toy.h_obs * (toy.y - toy.q_obs))) / np.sqrt(toy.y.size)
    assert abs(score_at(0.0)) > 0.25 * scale
    epsilon, score, converged = solve_fluctuation(
        toy.y, toy.q_obs, toy.h_obs, toy.w_obs, omega, floor=FLOOR
    )
    assert converged
    assert abs(score_at(epsilon)) <= 1e-5 * scale
    assert score == pytest.approx(score_at(epsilon), abs=1e-15)
    # Mutation: scoring with w instead of H (dropping the 1/g weights) solves another score.
    dropped, _, _ = solve_fluctuation(toy.y, toy.q_obs, toy.w_obs, toy.w_obs, omega, floor=FLOOR)
    assert abs(score_at(dropped)) > 0.5 * scale


def test_each_stratum_solves_its_own_score(toy: Toy) -> None:
    def score_at(epsilon: float, mask: np.ndarray) -> float:
        fitted = _fluctuate(toy.q_obs, toy.w_obs, epsilon, "logistic", FLOOR)
        return float(np.mean(mask * toy.h_obs * (toy.y - fitted)))

    masks = [(toy.w > 0.0).astype(float), (toy.w <= 0.0).astype(float)]
    scale = float(np.std(toy.h_obs * (toy.y - toy.q_obs))) / np.sqrt(toy.y.size)
    epsilons = []
    for mask in masks:
        epsilon, _, converged = solve_fluctuation(
            toy.y,
            toy.q_obs,
            toy.h_obs,
            toy.w_obs,
            mask / mask.mean(),
            floor=FLOOR,
        )
        assert converged
        assert abs(score_at(epsilon, mask)) <= 1e-5 * scale
        epsilons.append(epsilon)
    # Mutation: one pooled epsilon leaves each stratum's score away from zero.
    pooled, _, _ = solve_fluctuation(
        toy.y,
        toy.q_obs,
        toy.h_obs,
        toy.w_obs,
        np.ones_like(toy.y),
        floor=FLOOR,
    )
    assert all(abs(score_at(pooled, mask)) > 0.3 * scale for mask in masks)
    assert abs(epsilons[0] - epsilons[1]) > 0.1


def test_the_curve_takes_the_initial_residual(toy: Toy) -> None:
    omega = np.ones_like(toy.y)
    fitted = _target(toy, omega)
    targeted = _fluctuate(toy.q_nodes, toy.node_weight, fitted.epsilon, "logistic", FLOOR)
    integral = plug_in(targeted, toy.pair_weights, omega)
    h_obs = _capped(toy, omega)
    residual = h_obs * (toy.y - toy.q_obs)
    expected = residual - residual.mean() + integral - fitted.psi
    np.testing.assert_allclose(fitted.influence_curve, expected, rtol=1e-12, atol=1e-12)
    assert abs(float(np.mean(fitted.influence_curve))) <= 1e-10 * float(np.std(expected))
    # Mutation: the targeted residual Y - Q* gives a materially different standard error here,
    # where the misspecified start puts Q* far from Q.
    star = _fluctuate(toy.q_obs, toy.w_obs, fitted.epsilon, "logistic", FLOOR)
    mutated = influence_curve(toy.y, star, h_obs, integral, fitted.psi, omega)
    ratio = float(np.std(mutated)) / float(np.std(fitted.influence_curve))
    assert abs(ratio - 1.0) > 0.05


def test_a_stratum_curve_is_centred_within_the_stratum(toy: Toy) -> None:
    mask = (toy.w > 0.0).astype(float)
    fitted = _target(toy, mask)
    assert np.all(fitted.influence_curve[mask == 0.0] == 0.0)
    assert abs(float(np.sum(fitted.influence_curve))) <= 1e-10 * float(
        np.abs(fitted.influence_curve).sum()
    )


def test_a_row_with_zero_weight_and_zero_density_stays_finite(toy: Toy) -> None:
    w_obs, h_obs = toy.w_obs.copy(), toy.h_obs.copy()
    g_obs = np.where(toy.w_obs == 0.0, 1.0, toy.w_obs / np.where(toy.h_obs == 0, 1.0, toy.h_obs))
    zero = int(np.flatnonzero(toy.w_obs == 0.0)[0])
    g_obs[zero] = 0.0
    with np.errstate(all="raise"):
        h_obs = _clever_observed(w_obs, g_obs)
    assert h_obs[zero] == 0.0
    fitted = target_pair(
        toy.y,
        toy.q_obs,
        toy.q_nodes,
        h_obs,
        w_obs,
        toy.node_weight,
        toy.pair_weights,
        np.ones_like(toy.y),
        fluctuation="logistic",
        floor=FLOOR,
    )
    assert np.isfinite(fitted.psi)
    assert np.all(np.isfinite(fitted.influence_curve))


@pytest.mark.parametrize("a0", [3.5, 4.0, 4.5])
def test_the_old_covariate_saturates_where_the_new_one_does_not(a0: float) -> None:
    # The pre-X158-F6 submodel, written here: logit Q + eps H, with H = w(a_k)/g(a_k | W) at
    # the nodes.  On the tail doses its node shift runs to thousands on the logit scale (the
    # node cells pin at the bound); the weighted submodel's is |eps| max w.
    toy = _toy(a0)
    start = logit(np.clip(toy.q_obs, BOUND, 1.0 - BOUND))
    old = 0.0
    for _ in range(200):
        fitted = expit(start + old * toy.h_obs)
        score = float(np.mean(toy.h_obs * (toy.y - fitted)))
        step = score / float(np.mean(toy.h_obs**2 * fitted * (1.0 - fitted)))
        for _half in range(40):
            trial = expit(start + (old + step) * toy.h_obs)
            if abs(float(np.mean(toy.h_obs * (toy.y - trial)))) < abs(score):
                break
            step *= 0.5
        old += step
    used = toy.node_weight != 0.0
    old_shift = float(np.abs(old * toy.node_weight[used] / toy.g_nodes[:, used]).max())
    new, _, converged = solve_fluctuation(
        toy.y,
        toy.q_obs,
        toy.h_obs,
        toy.w_obs,
        np.ones_like(toy.y),
        floor=FLOOR,
    )
    assert converged
    new_shift = float(np.abs(new * toy.node_weight).max())
    assert old_shift > 1_000.0
    assert new_shift < 3.0
    assert new_shift == pytest.approx(abs(new) * float(np.abs(toy.node_weight).max()), rel=1e-12)


# ------------------------------------------------------------------ the score-weight cap


def _central(seed: int = 11) -> Toy:
    """A pair at the centre of the dose law, where no row outweighs the rest."""
    return _toy(2.0, seed=seed)


def test_the_cap_is_a_no_op_bitwise_when_nothing_binds() -> None:
    toy = _central()
    omega = np.ones_like(toy.y)
    capped, count = cap_score_weight(toy.h_obs, omega)
    assert count == 0
    assert capped is toy.h_obs
    fitted = _target(toy, omega, "linear")
    square = float(toy.pair_weights @ toy.node_weight)
    plug = float(np.mean(toy.q_nodes @ toy.pair_weights))
    residual = float(np.mean(toy.h_obs * (toy.y - toy.q_obs)))
    expected = plug + square * residual / float(np.mean(toy.h_obs * toy.w_obs))
    assert fitted.psi == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_row_with_a_far_too_small_density_is_clipped_with_its_sign(sign: float) -> None:
    # A planted row whose fitted density is 100 times too small: H grows 100-fold.  A boundary
    # kernel can be negative, so the planted H is tried with either sign.
    toy = _central()
    omega = np.ones_like(toy.y)
    h_obs = toy.h_obs.copy()
    row = int(np.argmax(np.abs(toy.h_obs)))
    h_obs[row] = sign * 100.0 * abs(toy.h_obs[row])
    capped, count = cap_score_weight(h_obs, omega)
    assert count == 1
    rest = np.delete(np.abs(h_obs), row)
    assert capped[row] == sign * float(rest.max())
    np.testing.assert_array_equal(np.delete(capped, row), np.delete(h_obs, row))


def test_the_cap_keeps_one_bad_row_from_setting_the_point_and_the_curve() -> None:
    # The X158-F6 failure: the weighted fluctuation's epsilon is a Hajek ratio, so one row with
    # H in the thousands (a density 300 times too small here) sets it to that row's residual over its weight.
    toy = _central()
    omega = np.ones_like(toy.y)
    clean = _target(toy, omega, "linear")
    row = int(np.argmax(np.abs(toy.y - toy.q_obs) * (toy.w_obs > 0.5 * toy.w_obs.max())))
    planted = Toy(**{**toy.__dict__, "h_obs": toy.h_obs.copy()})
    planted.h_obs[row] *= 300.0
    fitted = _target(planted, omega, "linear")
    se = float(np.std(clean.influence_curve)) / np.sqrt(toy.y.size)
    assert abs(fitted.psi - clean.psi) < 0.5 * se
    assert (
        abs(float(np.std(fitted.influence_curve)) / float(np.std(clean.influence_curve)) - 1) < 0.2
    )
    # Mutation: without the cap the point moves by several standard errors and the curve's
    # spread grows many-fold.
    square = float(toy.pair_weights @ toy.node_weight)
    plug = float(np.mean(toy.q_nodes @ toy.pair_weights))
    h = planted.h_obs
    uncapped = plug + square * float(np.mean(h * (toy.y - toy.q_obs))) / float(
        np.mean(h * toy.w_obs)
    )
    assert abs(uncapped - clean.psi) > 3.0 * se
    integral = plug_in(toy.q_nodes, toy.pair_weights, omega)
    wide = influence_curve(toy.y, toy.q_obs, h, integral, fitted.psi, omega)
    assert float(np.std(wide)) > 3.0 * float(np.std(fitted.influence_curve))


def test_the_cap_reads_the_rows_own_stratum_and_survey_weights() -> None:
    toy = _central()
    h_obs = toy.h_obs.copy()
    order = np.argsort(-np.abs(h_obs))
    big, other = int(order[0]), int(order[1])
    h_obs[big] *= 100.0
    stratum = np.zeros_like(toy.y)
    stratum[: toy.y.size // 2] = 1.0
    stratum[big] = 1.0
    stratum[other] = 0.0
    inside, count = cap_score_weight(h_obs, stratum)
    assert count == 1
    # The cap is the stratum's own next row, not the pooled sample's.
    own = np.abs(h_obs[(stratum > 0) & (np.arange(h_obs.size) != big)])
    assert abs(inside[big]) == float(own.max())
    pooled, _ = cap_score_weight(h_obs, np.ones_like(toy.y))
    assert abs(pooled[big]) == abs(h_obs[other])
    assert abs(inside[big]) != abs(pooled[big])
    # A row outside the stratum is left as it is, however large.
    outside = stratum.copy()
    outside[big] = 0.0
    kept, count = cap_score_weight(h_obs, outside)
    assert count == 0 and kept[big] == h_obs[big]
    # A survey weight scales a row's share: a tiny one keeps the planted row inside the rest.
    survey = np.ones_like(toy.y)
    survey[big] = 1e-6
    assert cap_score_weight(h_obs, survey)[1] == 0


# The rule's limits, pinned so that a change to it is a deliberate one.


def test_two_comparably_bad_rows_escape_the_cap() -> None:
    toy = _central()
    h_obs = toy.h_obs.copy()
    order = np.argsort(-np.abs(h_obs))
    # Two bad rows whose H^2 differ by less than the ordinary rows' sum: the larger does not
    # outweigh the other plus the rest, so the scan stops at once.
    rest = float(np.sum(np.delete(h_obs, order[:2]) ** 2))
    h_obs[order[0]] = 4_000.0
    h_obs[order[1]] = np.sqrt(4_000.0**2 - 0.5 * rest)
    capped, count = cap_score_weight(h_obs, np.ones_like(h_obs))
    assert count == 0 and capped is h_obs
    # Further apart they form a chain and both are clipped; one of them alone is caught.
    h_obs[order[1]] = 2_500.0
    assert cap_score_weight(h_obs, np.ones_like(h_obs))[1] == 2
    h_obs[order[1]] = toy.h_obs[order[1]]
    assert cap_score_weight(h_obs, np.ones_like(h_obs))[1] == 1


def test_a_lightly_weighted_largest_row_stops_the_scan() -> None:
    # H = [10, 9, 1, ...] with survey weights [0.01, 100, 1, ...]: the first row's share is
    # small, so the scan stops there and the dominating second row is not clipped.
    h_obs = np.array([10.0, 9.0, *np.ones(50)])
    survey = np.array([0.01, 100.0, *np.ones(50)])
    assert 100.0 * 81.0 > 0.01 * 100.0 + 50.0
    capped, count = cap_score_weight(h_obs, survey)
    assert count == 0 and capped is h_obs
    # Without the first row the second is clipped to the ordinary rows.
    capped, count = cap_score_weight(h_obs[1:], survey[1:])
    assert count == 1 and capped[0] == 1.0


def test_a_cell_of_few_rows_is_flattened() -> None:
    # Two carrying rows of unequal size: the larger always outweighs the smaller.
    capped, count = cap_score_weight(np.array([2.0, -1.0]), np.ones(2))
    assert count == 1 and capped.tolist() == [1.0, -1.0]
    # A chain where every row outweighs all smaller ones together: the smallest sets the cap.
    capped, count = cap_score_weight(np.array([8.0, 4.0, 2.0, 1.0]), np.ones(4))
    assert count == 3 and capped.tolist() == [1.0, 1.0, 1.0, 1.0]
    # Ties do not bind, and a single carrying row is left alone.
    assert cap_score_weight(np.array([5.0, 5.0, 1.0, 1.0]), np.ones(4))[1] == 0
    assert cap_score_weight(np.array([7.0, 3.0]), np.array([1.0, 0.0]))[1] == 0


def test_the_cap_keeps_one_bad_row_from_setting_the_logistic_point() -> None:
    toy = _central()
    omega = np.ones_like(toy.y)
    clean = _target(toy, omega, "logistic")
    row = int(np.argmax(np.abs(toy.y - toy.q_obs) * (toy.w_obs > 0.5 * toy.w_obs.max())))
    planted = Toy(**{**toy.__dict__, "h_obs": toy.h_obs.copy()})
    planted.h_obs[row] *= 300.0
    fitted = _target(planted, omega, "logistic")
    se = float(np.std(clean.influence_curve)) / np.sqrt(toy.y.size)
    assert abs(fitted.psi - clean.psi) < 0.5 * se
    # Mutation: the logistic fluctuation solved on the uncapped weight moves by several SE.
    epsilon, _, converged = solve_fluctuation(
        toy.y,
        toy.q_obs,
        planted.h_obs,
        toy.w_obs,
        omega,
        fluctuation="logistic",
        floor=FLOOR,
    )
    assert converged
    nodes = _fluctuate(toy.q_nodes, toy.node_weight, epsilon, "logistic", FLOOR)
    uncapped = float(np.mean(plug_in(nodes, toy.pair_weights, omega)))
    assert abs(uncapped - clean.psi) > 3.0 * se
