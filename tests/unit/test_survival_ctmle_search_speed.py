"""The faster parts of ``SurvivalCTMLE``'s search give the bits of the parts they replace (X140).

A Newton step reads its design once, where it read it twice.  A trial of the search is scored
on the cells it can move, where it was built and targeted on every level and node.  Nothing the
search decides or reports may move, so every comparison here is for equality.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from scipy.special import expit

from cleverly.longitudinal import collaborative as module

# ------------------------------------------------------------------ one sweep a Newton step

Blocks = Callable[[], Iterator[tuple[slice, np.ndarray]]]


def _two_pass_newton(blocks: Blocks, active: Any, target: Any, weights: Any) -> module._Logistic:
    """``_newton_passes`` at eccc61e2: a deviance pass, then a score pass at the same point."""
    width = int(np.count_nonzero(active))
    coef = np.zeros(width)
    converged = False
    deviance = _two_pass_deviance(blocks, coef, target, weights)
    for _ in range(module._GLM_MAX_ITER):
        score = np.zeros(width)
        information = np.zeros((width, width))
        for at, x in blocks():
            mu = expit(x @ coef)
            w = weights[at]
            score += x.T @ (w * (target[at] - mu))
            information += (x * (w * mu * (1.0 - mu))[:, None]).T @ x
        try:
            move = np.linalg.solve(information, score)
        except np.linalg.LinAlgError:
            move = np.linalg.lstsq(information, score, rcond=None)[0]
        if not np.all(np.isfinite(move)):
            break
        # Halve a step whose deviance is not finite; a finite full step is taken as Newton
        # takes it, so a well-posed fit follows the GLM iteration exactly.
        for _ in range(module._GLM_HALVINGS):
            trial = _two_pass_deviance(blocks, coef + move, target, weights)
            if np.isfinite(trial):
                break
            move = move / 2.0
        else:
            break
        coef = coef + move
        deviance = trial
        if np.max(np.abs(move)) <= module._GLM_TOL * (1.0 + np.max(np.abs(coef))):
            converged = True
            break
    if not np.isfinite(deviance):
        converged = False
    for at, x in blocks():
        eta = x @ coef
        if np.any(np.abs(eta[weights[at] > 0]) > module._SEPARATION_ETA):
            converged = False
            break
    return module._Logistic(
        np.asarray(coef, dtype=float), np.asarray(active, dtype=bool), converged
    )


def _two_pass_deviance(blocks: Blocks, coef: Any, target: Any, weights: Any) -> float:
    total = 0.0
    with np.errstate(all="ignore"):
        for at, x in blocks():
            eta = x @ coef
            total += np.sum(weights[at] * (np.logaddexp(0.0, eta) - target[at] * eta))
        value = float(2.0 * total)
    return value if np.isfinite(value) else np.inf


def _fits(blocks: Blocks, active: Any, target: Any, weights: Any) -> module._Logistic:
    """The shipped fit, after a check that it equals the two-pass one."""
    with np.errstate(over="ignore", invalid="ignore"):
        fit = module._newton_passes(blocks, active, target, weights)
        reference = _two_pass_newton(blocks, active, target, weights)
    np.testing.assert_array_equal(fit.coef, reference.coef)
    assert fit.converged == reference.converged
    return fit


def _cut(x: np.ndarray, size: int) -> Blocks:
    return lambda: ((slice(a, a + size), x[a : a + size]) for a in range(0, len(x), size))


def test_a_newton_fit_keeps_the_bits_of_two_passes() -> None:
    """Heavy-tailed columns and strong effects, so that some fits are separated, halve a step
    or meet a near-singular information; a tenth of the weights are zero."""
    rng = np.random.default_rng(0)
    converged = {True: 0, False: 0}
    for draw in range(240):
        x = np.column_stack([np.ones(60), rng.standard_t(1.5, size=(60, 4))])
        if draw % 4 == 0:
            x[:, -1] = np.float32(1.8 * x[:, 1] + 32)
        effect = rng.normal(size=5) * rng.choice([0.5, 2.0, 8.0])
        target = (rng.random(60) < expit(x @ effect)).astype(float)
        weights = rng.exponential(size=60) * (rng.random(60) > 0.1)
        fit = _fits(_cut(x, 60 if draw % 2 else 17), np.ones(5, dtype=bool), target, weights)
        converged[fit.converged] += 1
    assert min(converged.values()) > 20


def test_a_halved_step_and_a_deviance_that_is_never_finite_keep_their_bits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = np.column_stack([np.ones(40), np.linspace(-1.0, 1.0, 40)])
    target = (np.arange(40) % 3 == 0).astype(float)
    active, weights = np.ones(2, dtype=bool), np.ones(40)
    solve = np.linalg.solve
    # Each fit solves its first step with a step so long that the deviance overflows.
    calls = iter(range(10**6))
    first: list[int] = []

    def long_first(a: Any, b: Any) -> Any:
        move = solve(a, b)
        fresh = bool(np.array_equal(a, first_information))
        first.append(int(fresh))
        next(calls)
        return move + 1e308 if fresh else move

    first_information = x.T @ (x * 0.25)
    monkeypatch.setattr(np.linalg, "solve", long_first)
    fit = _fits(_cut(x, 40), active, target, weights)
    assert sum(first) == 2 and np.all(np.isfinite(fit.coef)) and np.any(fit.coef != 0.0)
    monkeypatch.undo()
    # An infinite weight leaves no finite deviance: the fit stays at zero, unconverged.
    weights[3] = np.inf
    fit = _fits(_cut(x, 40), active, target, weights)
    assert not fit.converged and np.array_equal(fit.coef, np.zeros(2))


def test_a_newton_step_reads_its_design_once() -> None:
    """The start and each step are one pass, so a fit of k steps makes k + 1."""
    rng = np.random.default_rng(1)
    x = np.column_stack([np.ones(300), rng.normal(size=(300, 3))])
    target = rng.binomial(1, expit(x @ np.array([0.2, 0.5, -0.4, 0.1]))).astype(float)
    passes = {"new": 0, "old": 0}

    def counting(which: str) -> Blocks:
        def blocks() -> Iterator[tuple[slice, np.ndarray]]:
            passes[which] += 1
            return iter([(slice(None), x)])

        return blocks

    active, weights = np.ones(4, dtype=bool), np.ones(300)
    module._newton_passes(counting("new"), active, target, weights)
    _two_pass_newton(counting("old"), active, target, weights)
    # The two-pass fit adds a score pass a step and the separation pass at the end.
    steps = passes["new"] - 1
    assert steps >= 4 and passes["old"] == 2 * steps + 2
