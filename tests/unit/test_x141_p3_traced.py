"""The C1 harness's traced Newton copies follow the shipped solvers bit for bit (X141 part 3).

``tests/diagnostics/x141_p3_c1/traced.py`` copies ``iterative._newton_logistic`` and
``_stacked._newton`` with each decision recorded. The C1 run also checks every solve's copy
against the shipped result (``fidelity``); these tests catch a drift before a run: the copies
are compared with the shipped solvers on problems that reach each exit and the ill-conditioned flag.
"""

from __future__ import annotations

import numpy as np
import pytest

from cleverly.fluctuation import _stacked, iterative
from cleverly.utils.bounds import OutcomeFloor
from tests.diagnostics.x141_p3_c1 import run, traced

pytestmark = pytest.mark.filterwarnings("ignore::cleverly.exceptions.ConvergenceWarning")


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
    ("seed", "r", "n", "spread", "max_iter", "tol", "first_row", "failure"),
    [
        (1, 1, 50, 1.0, 50, 1e-12, 1.0, None),
        (2, 3, 80, 2.0, 50, 1e-12, 1.0, None),
        (3, 4, 40, 8.0, 50, 1e-12, 1.0, None),
        (4, 2, 60, 1.0, 1, 1e-12, 1.0, "max_iter_reached"),
        (5, 2, 60, 1.0, 50, 1e-2, 1.0, None),  # stops at the gradient test early
        (6, 2, 60, 30.0, 50, 1e-12, 1.0, "line_search_exhausted"),
        (7, 2, 60, 1.0, 50, 1e-12, 1e-14, "singular_hessian"),  # one arm nearly weightless
        (8, 1, 60, 1.0, 50, 1e-12, 0.0, None),  # no weight at all
    ],
)
def test_the_copies_return_what_the_shipped_solvers_return(
    seed, r, n, spread, max_iter, tol, first_row, failure
):
    y, offset, flat = _problem(seed, r, n, spread)
    flat[:n] *= first_row
    shipped = _stacked._newton(y, offset, flat, max_iter=max_iter, tol=tol)
    copied = traced.traced_newton(y, offset, flat, max_iter=max_iter, tol=tol)
    assert np.array_equal(shipped[0], copied[0])
    assert shipped[1] == copied[1]
    _same_detail(shipped[2], copied[2])
    assert shipped[2].failure == failure  # the problem reaches the exit it is here for

    _logistic_copy_agrees(y, offset, flat, max_iter, tol)


def _logistic_copy_agrees(y, offset, flat, max_iter=50, tol=1e-12):
    r, n = y.shape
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


def test_the_copies_stop_on_the_step_as_the_shipped_solvers_do():
    """Offsets of 800 leave a flat likelihood: the step is below ``tol`` and the gradient not."""
    y, _, flat = _problem(9, 1, 60, 1.0)
    offset = np.full_like(y, 800.0)
    shipped = _stacked._newton(y, offset, flat)
    traced.EVENTS.clear()
    copied = traced.traced_newton(y, offset, flat)
    assert (traced.EVENTS[-1].kind, traced.EVENTS[-1].decision) == ("step", True)
    assert np.array_equal(shipped[0], copied[0]) and shipped[1] == copied[1]
    _same_detail(shipped[2], copied[2])
    _logistic_copy_agrees(y, offset, flat)


def test_the_copies_fail_on_an_unsolvable_step_as_the_shipped_solvers_do(monkeypatch):
    y, offset, flat = _problem(2, 3, 80, 2.0)
    for module in (_stacked, iterative, traced):
        monkeypatch.setattr(module, "_solve_step", lambda *args, **kwargs: None)
    shipped = _stacked._newton(y, offset, flat)
    copied = traced.traced_newton(y, offset, flat)
    assert shipped[2].failure == "nonfinite_step"
    assert np.array_equal(shipped[0], copied[0]) and shipped[1] == copied[1]
    _same_detail(shipped[2], copied[2])
    _logistic_copy_agrees(y, offset, flat)


def test_every_kind_of_decision_is_recorded():
    y, offset, flat = _problem(2, 3, 80, 2.0)
    traced.EVENTS.clear()
    traced.traced_newton(y, offset, flat)
    kinds = {event.kind for event in traced.EVENTS}
    assert kinds == {"gradient", "condition", "search", "step"}
    assert traced.EVENTS[-1].decision  # the solve stopped on a passing test


def _at(statistic: float, decision: bool, threshold: float = 1e-10) -> tuple:
    return ("score", 0, 0, 0, statistic, threshold, decision, threshold)


def test_a_differing_decision_inside_the_kron_rounding_band_is_a_near_tie():
    kron = [_at(1e-10 * (1 + 1e-14), False)]
    stacked = [_at(1e-10 * (1 - 1e-14), True)]
    reverse = [_at(1e-10 * (1 - 1e-14), True)]  # reordering alone flips the kron decision
    found = run.first_difference(kron, stacked, reverse)
    assert found is not None
    assert found["near_tie"]
    assert run.first_difference(kron, kron, kron) is None


def test_the_band_comes_from_the_kron_path_not_from_the_cross_path_gap():
    # Design review 1, blocker 1: two paths on opposite sides of the threshold are always
    # within 4 times their own gap of it, so that band would call every difference a tie.
    kron = [_at(2e-10, False)]
    stacked = [_at(0.5e-10, True)]
    reverse = [_at(2e-10 * (1 + 1e-15), False)]
    found = run.first_difference(kron, stacked, reverse)
    assert found is not None
    assert not found["near_tie"]
    # Near the threshold, but the stacked reading is far from the kron one: no tie either.
    kron = [_at(1e-10 * (1 + 1e-15), False)]
    stacked = [_at(0.9e-10, True)]
    found = run.first_difference(kron, stacked, [_at(1e-10 * (1 + 2e-15), False)])
    assert found is not None
    assert not found["near_tie"]


def test_a_divergence_in_the_points_is_never_a_near_tie():
    kron = [("gradient", 0, 0, 0, 1.0, 1.0, True, 1.0)]
    stacked = [*kron, ("search", 0, 0, 0, 0.0, 0.0, True, 1.0)]
    found = run.first_difference(kron, stacked, kron)
    assert found == {"index": 1, "kind": "length", "near_tie": False}


# -- the comparison of one solve: witnesses that must match and defects that must not


def _inputs(seed: int = 7, r: int = 3, n: int = 400, *, spread: float = 0.1, unobserved_loss=False):
    rng = np.random.default_rng(seed)
    outcome = rng.uniform(size=(r, n))
    initial = np.clip(outcome + rng.normal(scale=spread, size=(r, n)), 0.01, 0.99)
    loss = rng.uniform(0.5, 1.5, size=n)
    observed = rng.uniform(size=n) > 0.2
    if not unobserved_loss:
        loss = np.where(observed, loss, 0.0)
    outcome = np.where(observed, outcome, 0.0)
    return outcome, initial, loss, observed, tuple(f"e{j}" for j in range(r))


OPTIONS = {"floor": OutcomeFloor.fixed(0.9995), "max_iter": 20, "tol": 1e-10}


def _compare(*inputs, **options):
    run._CONTROL["name"] = options.pop("control", None)
    try:
        return run.compare_solve(*inputs, **(OPTIONS | options))
    finally:
        run._CONTROL["name"] = None


def test_a_stacked_solve_returns_the_shipped_result_and_matches_the_kron_one():
    from cleverly.fluctuation._stacked import solve_stacked

    inputs = _inputs()
    run._STATE["solves"] = []
    run._STATE["digests"] = []
    returned = run.stacked_solve(*inputs, **OPTIONS)
    shipped = solve_stacked(*inputs, **OPTIONS)
    assert np.array_equal(returned.epsilon, shipped.epsilon)
    (solve,) = run._STATE["solves"]
    assert solve["fidelity"] and solve["calibrated"] and solve["match"]
    assert solve["difference"] is None


@pytest.mark.parametrize(
    ("label", "inputs", "options"),
    [
        ("one component", _inputs(r=1), {}),
        ("loss on unobserved rows", _inputs(unobserved_loss=True), {}),
        ("unconverged at max_iter", _inputs(spread=1.0), {"max_iter": 1, "tol": 1e-300}),
        ("several outer iterations", _inputs(seed=3, spread=2.0), {"max_iter": 3, "tol": 1e-300}),
    ],
)
def test_the_witnesses_match(label, inputs, options):
    _, solve = _compare(*inputs, **options)
    assert solve["fidelity"], label
    assert solve["match"], (label, solve["fields"], solve["difference"])


def test_the_witnesses_reach_the_branches_they_name():
    _, solve = _compare(*_inputs(spread=1.0), max_iter=1, tol=1e-300)
    assert solve["converged"] == [False, False, False]
    assert solve["failure"][0] == solve["failure"][1] is not None
    _, solve = _compare(*_inputs(seed=3, spread=2.0), max_iter=3, tol=1e-300)
    assert solve["n_iter"] == [3, 3, 3]


def _separated(seed: int = 11, r: int = 2, n: int = 300):
    """Outcomes at the edge the initial fit sits far from: the fluctuation runs away."""
    rng = np.random.default_rng(seed)
    outcome = np.where(rng.uniform(size=(r, n)) < 0.999, 1.0, 0.0)
    initial = np.full((r, n), 0.02)
    loss = np.ones(n)
    observed = np.ones(n, dtype=bool)
    return outcome, initial, loss, observed, tuple(f"e{j}" for j in range(r))


def test_a_runaway_fluctuation_classifies_alike_on_both_paths():
    _, solve = _compare(*_separated(), max_iter=3, tol=1e-300)
    assert solve["converged"][:2] == [False, False]
    assert solve["failure"][:2] == ["separation_suspected"] * 2
    assert solve["match"], (solve["fields"], solve["difference"])


@pytest.mark.parametrize("control", run.CONTROLS)
@pytest.mark.parametrize("seed", [7, 8])
def test_each_deliberate_defect_is_a_mismatch(control, seed):
    _, solve = _compare(*_inputs(seed=seed), control=control)
    assert not solve["match"]


def test_a_score_defect_shows_in_the_score_fields_alone():
    # Design review 1, major 2: the score vanishes at convergence, so only the initial score
    # and the trace witness a wrong score; epsilon and the targeted values do not move.
    _, solve = _compare(*_inputs(), control="score")
    assert solve["fields"]["epsilon"]["ok"]
    assert solve["fields"]["targeted"]["ok"]
    assert not solve["fields"]["score_initial"]["ok"]


def test_an_unusable_self_gap_fails_the_solve(monkeypatch):
    monkeypatch.setattr(run, "CALIBRATION_LIMIT", -1.0)
    _, solve = _compare(*_inputs())
    assert not solve["calibrated"]
    assert not solve["match"]


def test_the_calibration_solve_moves_the_rounding():
    # Design review 2, major 1: reordering the components left every self gap at exactly 0;
    # permuting the units moves each per-component sum's rounding.
    _, solve = _compare(*_inputs(n=2000))
    gaps = [field["self"] for field in solve["fields"].values()]
    assert any(value > 0.0 for value in gaps)
    assert all(value <= run.CALIBRATION_LIMIT for value in gaps)


def test_the_score_fields_have_their_own_floor():
    _, solve = _compare(*_inputs())
    assert solve["fields"]["score"]["bound"] <= run.FACTOR * max(
        solve["fields"]["score"]["self"], run.ABSOLUTE_TOLERANCE
    )
    assert solve["fields"]["epsilon"]["bound"] >= run.FACTOR * run.TOLERANCE


def test_a_control_whose_defect_the_comparison_finds_is_caught():
    _, solve = _compare(*_inputs(), control="final-score")
    assert solve["fidelity"]
    assert run._caught(solve)
    assert not solve["fields"]["score"]["ok"]


def test_the_calibration_solve_reads_its_own_mask():
    # Design review 3, major 1: an unconverged permuted solve's pinned share must be read over
    # its own units, so its endpoint statistics equal the kron solve's up to rounding.
    _, solve = _compare(*_separated(), max_iter=3, tol=1e-300)
    assert solve["difference"] is None
    assert not solve["self_tie"]
    assert solve["match"]
