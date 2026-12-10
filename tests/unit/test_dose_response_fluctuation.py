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
    equivalent_kernel,
    influence_curve,
    plug_in,
    solve_fluctuation,
    target_pair,
)
from cleverly.estimators.dose_response import _clever_observed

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
        fluctuation=fluctuation,  # type: ignore[arg-type]
    )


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
    residual = float(np.mean(toy.h_obs * (toy.y - toy.q_obs)))
    assert abs(residual) > 0.05  # a start far from solving the score
    expected = plug + square * residual / float(np.mean(toy.h_obs * toy.w_obs))
    assert fitted.psi == pytest.approx(expected, rel=1e-12)


def test_the_node_shift_is_epsilon_times_the_weight(toy: Toy) -> None:
    omega = np.ones_like(toy.y)
    epsilon, _, converged = solve_fluctuation(toy.y, toy.q_obs, toy.h_obs, toy.w_obs, omega)
    assert converged
    assert abs(epsilon) > 0.1
    targeted = _fluctuate(toy.q_nodes, toy.node_weight, epsilon, "logistic", BOUND)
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
        fitted = _fluctuate(toy.q_obs, toy.w_obs, epsilon, "logistic", BOUND)
        return float(np.mean(toy.h_obs * (toy.y - fitted)))

    scale = float(np.std(toy.h_obs * (toy.y - toy.q_obs))) / np.sqrt(toy.y.size)
    assert abs(score_at(0.0)) > 0.25 * scale
    epsilon, score, converged = solve_fluctuation(toy.y, toy.q_obs, toy.h_obs, toy.w_obs, omega)
    assert converged
    assert abs(score_at(epsilon)) <= 1e-5 * scale
    assert score == pytest.approx(score_at(epsilon), abs=1e-15)
    # Mutation: scoring with w instead of H (dropping the 1/g weights) solves another score.
    dropped, _, _ = solve_fluctuation(toy.y, toy.q_obs, toy.w_obs, toy.w_obs, omega)
    assert abs(score_at(dropped)) > 0.5 * scale


def test_each_stratum_solves_its_own_score(toy: Toy) -> None:
    def score_at(epsilon: float, mask: np.ndarray) -> float:
        fitted = _fluctuate(toy.q_obs, toy.w_obs, epsilon, "logistic", BOUND)
        return float(np.mean(mask * toy.h_obs * (toy.y - fitted)))

    masks = [(toy.w > 0.0).astype(float), (toy.w <= 0.0).astype(float)]
    scale = float(np.std(toy.h_obs * (toy.y - toy.q_obs))) / np.sqrt(toy.y.size)
    epsilons = []
    for mask in masks:
        epsilon, _, converged = solve_fluctuation(
            toy.y, toy.q_obs, toy.h_obs, toy.w_obs, mask / mask.mean()
        )
        assert converged
        assert abs(score_at(epsilon, mask)) <= 1e-5 * scale
        epsilons.append(epsilon)
    # Mutation: one pooled epsilon leaves each stratum's score away from zero.
    pooled, _, _ = solve_fluctuation(toy.y, toy.q_obs, toy.h_obs, toy.w_obs, np.ones_like(toy.y))
    assert all(abs(score_at(pooled, mask)) > 0.3 * scale for mask in masks)
    assert abs(epsilons[0] - epsilons[1]) > 0.1


def test_the_curve_takes_the_initial_residual(toy: Toy) -> None:
    omega = np.ones_like(toy.y)
    fitted = _target(toy, omega)
    targeted = _fluctuate(toy.q_nodes, toy.node_weight, fitted.epsilon, "logistic", BOUND)
    integral = plug_in(targeted, toy.pair_weights, omega)
    residual = toy.h_obs * (toy.y - toy.q_obs)
    expected = residual - residual.mean() + integral - fitted.psi
    np.testing.assert_allclose(fitted.influence_curve, expected, rtol=1e-12, atol=1e-12)
    assert abs(float(np.mean(fitted.influence_curve))) <= 1e-10 * float(np.std(expected))
    # Mutation: the targeted residual Y - Q* gives a materially different standard error here,
    # where the misspecified start puts Q* far from Q.
    star = _fluctuate(toy.q_obs, toy.w_obs, fitted.epsilon, "logistic", BOUND)
    mutated = influence_curve(toy.y, star, toy.h_obs, integral, fitted.psi, omega)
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
        toy.y, toy.q_obs, toy.h_obs, toy.w_obs, np.ones_like(toy.y)
    )
    assert converged
    new_shift = float(np.abs(new * toy.node_weight).max())
    assert old_shift > 1_000.0
    assert new_shift < 3.0
    assert new_shift == pytest.approx(abs(new) * float(np.abs(toy.node_weight).max()), rel=1e-12)
