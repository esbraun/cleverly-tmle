"""The C1 harness's traced Newton copies follow the shipped solvers bit for bit (X141 part 3).

``tests/diagnostics/x141_p3_c1/traced.py`` copies ``iterative._newton_logistic`` and
``_stacked._newton`` with each decision recorded. The C1 run also checks every solve's copy
against the shipped result (``fidelity``); these tests catch a drift before a run: the shipped
sources are pinned, and the copies are compared on problems that reach every exit.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from cleverly.fluctuation import _stacked, iterative
from tests.diagnostics.x141_p3_c1 import run, traced

#: The sources the copies follow. A change to one means updating ``traced.py`` to match and
#: then this pin.
PINNED = {
    "_newton_logistic": "8e11518900a0e0606c048aa547364d5ef5a7e3dfaffa0c80a81cb73b7785a227",
    "_newton": "22fb88255c7c7f16f4b3b5c2cb6d2f2b8d81f3c72837448a9753606b01212fe2",
    "observe": "814b01a267326c30329cae38c379febbd640a4a30c3be033a6725b40f47740c1",
}


def test_the_shipped_sources_are_the_ones_copied():
    found = {
        name: hashlib.sha256(source.encode()).hexdigest()
        for name, source in traced.shipped_sources().items()
    }
    assert found == PINNED


def _same_detail(left, right):
    assert left.failure == right.failure
    assert left.iterations == right.iterations
    assert left.loglik == right.loglik or (np.isnan(left.loglik) and np.isnan(right.loglik))
    assert left.hessian_condition == right.hessian_condition or (
        np.isnan(left.hessian_condition) and np.isnan(right.hessian_condition)
    )
    if left.epsilon_std_error is None:
        assert right.epsilon_std_error is None
    else:
        assert np.array_equal(left.epsilon_std_error, right.epsilon_std_error)


def _problem(seed: int, r: int, n: int, spread: float):
    rng = np.random.default_rng(seed)
    y = rng.uniform(size=(r, n))
    offset = rng.normal(scale=spread, size=(r, n))
    weights = rng.uniform(0.2, 2.0, size=n)
    return y, offset, np.tile(weights, r)


@pytest.mark.parametrize(
    ("seed", "r", "n", "spread", "max_iter", "tol"),
    [
        (1, 1, 50, 1.0, 50, 1e-12),
        (2, 3, 80, 2.0, 50, 1e-12),
        (3, 4, 40, 8.0, 50, 1e-12),
        (4, 2, 60, 1.0, 1, 1e-12),  # stops at max_iter
        (5, 2, 60, 1.0, 50, 1e-2),  # stops at the gradient test early
    ],
)
def test_the_copies_return_what_the_shipped_solvers_return(seed, r, n, spread, max_iter, tol):
    y, offset, flat = _problem(seed, r, n, spread)
    shipped = _stacked._newton(y, offset, flat, max_iter=max_iter, tol=tol)
    copied = traced.traced_newton(y, offset, flat, max_iter=max_iter, tol=tol)
    assert np.array_equal(shipped[0], copied[0])
    assert shipped[1] == copied[1]
    _same_detail(shipped[2], copied[2])

    design = np.kron(np.eye(r), np.ones((n, 1)))
    flat_y, flat_offset = y.reshape(-1), offset.reshape(-1)
    shipped = iterative._newton_logistic(
        design, flat_y, flat_offset, flat, max_iter=max_iter, tol=tol
    )
    copied = traced.traced_newton_logistic(
        design, flat_y, flat_offset, flat, max_iter=max_iter, tol=tol
    )
    assert np.array_equal(shipped[0], copied[0])
    assert shipped[1] == copied[1]
    _same_detail(shipped[2], copied[2])


def test_every_kind_of_decision_is_recorded():
    y, offset, flat = _problem(2, 3, 80, 2.0)
    traced.EVENTS.clear()
    traced.traced_newton(y, offset, flat)
    kinds = {event.kind for event in traced.EVENTS}
    assert kinds == {"gradient", "condition", "search", "step"}
    assert traced.EVENTS[-1].decision  # the solve stopped on a passing test


def test_a_differing_decision_inside_its_band_is_a_near_tie():
    point = ("score", 0, 0, 0)
    kron = [(*point, 1.0e-10 * (1 + 1e-14), 1e-10, False)]
    stacked = [(*point, 1.0e-10 * (1 - 1e-14), 1e-10, True)]
    found = run.first_difference(kron, stacked)
    assert found is not None
    assert found["near_tie"]
    # Far from the threshold with the two statistics close: a real mismatch.
    far = [(*point, 2e-10, 1e-10, False)]
    near = [(*point, 2e-10 * (1 + 1e-15), 1e-10, True)]
    found = run.first_difference(far, near)
    assert found is not None
    assert not found["near_tie"]
    assert run.first_difference(kron, kron) is None


def test_a_divergence_in_the_points_is_never_a_near_tie():
    kron = [("gradient", 0, 0, 0, 1.0, 1.0, True)]
    stacked = [("gradient", 0, 0, 0, 1.0, 1.0, True), ("search", 0, 0, 0, 0.0, 0.0, True)]
    found = run.first_difference(kron, stacked)
    assert found == {"index": 1, "kind": "length", "near_tie": False}


def test_a_stacked_solve_on_a_prefix_problem_matches_the_kron_one():
    from cleverly.fluctuation._stacked import solve_stacked

    rng = np.random.default_rng(7)
    r, n = 3, 400
    outcome = rng.uniform(size=(r, n))
    initial = np.clip(outcome + rng.normal(scale=0.1, size=(r, n)), 0.05, 0.95)
    loss = rng.uniform(0.5, 1.5, size=n)
    observed = rng.uniform(size=n) > 0.2
    names = tuple(f"e{j}" for j in range(r))
    run._STATE["solves"] = []
    returned = run.stacked_solve(
        outcome, initial, loss, observed, names, alpha=0.9995, max_iter=20, tol=1e-10
    )
    shipped = solve_stacked(
        outcome, initial, loss, observed, names, alpha=0.9995, max_iter=20, tol=1e-10
    )
    assert np.array_equal(returned.epsilon, shipped.epsilon)
    (solve,) = run._STATE["solves"]
    assert solve["fidelity"]
    assert solve["match"]
    assert solve["difference"] is None
