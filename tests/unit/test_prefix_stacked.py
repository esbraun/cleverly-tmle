"""The pre-node stage's stacked fluctuation against the kron design it replaces (X141 part 3).

:func:`cleverly.fluctuation._stacked.solve_stacked` solves the blip projection's pre-node
fluctuation without the indicator design ``kron(I_r, 1_n)``. :func:`tests.unit._prefix_kron.solve_kron`
solves the same problem as ``target_prefix`` did before, through ``solve_fluctuation``. The checks:

- every field of the two fits agrees: the decisions exactly (iterations, convergence, the failure
  label, names), the numbers within rounding, on fixtures that reach every failure label and on
  1,500 seeded random problems, about a tenth of which backtrack their line search;
- where the two read identical inputs (the score before any step, its scale) they agree to the
  last place, because the reductions follow the kron path's order;
- the inner Newton's sticky singular-Hessian flag and its pseudo-inverse step are the kron path's;
- each mutation of the stacked solver moves its fit away from the kron one;
- the stacked solver's memory grows linearly in the components, the kron path's quadratically;
- a blip fit keeps neither the design's loads nor a component-squared targeted array.

A control that solves each component's line search separately is not here: the problem
separates by component, so each component reaches the same root either way. The joint rules
(one line search, its halving and slack, one stopping test) show in the random problems that
backtrack, which the line-search mutations below are run against.
"""

from __future__ import annotations

import tracemalloc
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from cleverly.fluctuation import _stacked as stacked_module
from cleverly.fluctuation import iterative
from cleverly.fluctuation._stacked import solve_stacked
from cleverly.longitudinal import _prefix as prefix_module
from cleverly.utils.bounds import OutcomeFloor

from .. import discrete_law_blip as laws
from ._prefix_kron import solve_kron
from ._source_mutation import mutate
from .test_blip_projection_exact import fit

#: The rounding bound of a number the two paths compute in a different summation order.
RTOL = 1e-9

DISCRETE = ("n_iter", "converged", "failure", "names", "method", "n_solver_calls")
NUMBERS = (
    "epsilon",
    "score",
    "score_initial",
    "score_scale",
    "trace",
    "loglik",
    "hessian_condition",
    "epsilon_std_error",
)


def _problem(
    seed: int, r: int, n: int, *, observed: float = 0.85
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Outcomes in [0, 1] with some at 0 and 1, unequal loss weights, unobserved rows."""
    rng = np.random.default_rng(seed)
    seen = rng.uniform(size=n) < observed
    loss = np.where(seen, rng.gamma(2.0, 0.5, n), 0.0)
    y = rng.uniform(size=(r, n))
    y[0] = (rng.uniform(size=n) < 0.5).astype(float)
    y = np.where(seen, y, 0.0)
    start = rng.uniform(0.05, 0.95, (r, n))
    return y, start, loss, seen


def _fixtures() -> dict[str, tuple[tuple[Any, ...], dict[str, Any], str | None]]:
    """Each fixture's arguments, options and the failure it reaches (``None``: converged)."""
    out: dict[str, tuple[tuple[Any, ...], dict[str, Any], str | None]] = {}
    for r in (1, 2, 5):
        out[f"converged-r{r}"] = (_problem(r, r, 400), {"max_iter": 20}, None)
    y, start, loss, seen = _problem(7, 2, 400)
    out["max-iter"] = ((y, start, loss, seen), {"max_iter": 1, "tol": 1e-30}, "max_iter_reached")
    # Separation: a component whose observed outcomes are all 1.
    y, start, loss, seen = _problem(8, 2, 400)
    y[0] = np.where(seen, 1.0, 0.0)
    start[0] = 0.3
    out["separation"] = ((y, start, loss, seen), {"max_iter": 20}, "separation_suspected")
    # Bounds pinned: a component held at the shrink bound whose outcomes are 0.
    y, start, loss, seen = _problem(9, 2, 400)
    y[0] = 0.0
    start[0] = 1e-9
    out["bounds-pinned"] = (
        (y, start, loss, seen),
        {"max_iter": 1, "tol": 1e-12},
        "bounds_pinned",
    )
    # An exact zero pivot: subnormal weights and a component at the bound underflow its
    # Hessian entry to zero, so the step goes through the pseudo-inverse.
    y, start, loss, seen = _problem(10, 2, 400)
    start[0] = 1e-16
    out["zero-pivot"] = (
        (y, start, np.where(seen, 1e-310, 0.0), seen),
        {"max_iter": 3, "floor": OutcomeFloor.fixed(1 - 1e-14)},
        None,
    )
    return out


FIXTURES = _fixtures()

#: The random problems' seed and count: 1,500 reach every line-search mutation below.
RANDOM_SEED, RANDOM_COUNT = 3, 1_500


def _random_problem(rng: np.random.Generator) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """A problem with extreme starts, weights and tolerances, so some backtrack or stall."""
    r = int(rng.choice([1, 1, 2, 3, 7]))
    n = int(rng.choice([1, 2, 5, 50, 300]))
    kind = int(rng.integers(8))
    seen = rng.uniform(size=n) < rng.choice([1.0, 0.5, 0.05])
    if kind == 0:  # all but one unobserved
        seen[:] = False
        seen[rng.integers(n)] = True
    if not seen.any():
        seen[0] = True
    loss = rng.gamma(2, 0.5, n)
    if kind == 1:
        loss[rng.uniform(size=n) < 0.4] = 0.0
    if kind == 2:
        loss *= 1e-200
    if kind == 3:
        loss *= 1e150
    loss = np.where(seen, loss, rng.choice([0.0, 1.0]))
    y = rng.uniform(size=(r, n))
    if rng.uniform() < 0.5:
        y = (y < 0.5).astype(float)
    if kind == 4:
        y[:] = 1.0
    start = rng.uniform(0.001, 0.999, (r, n))
    if kind == 5:
        start = rng.choice([1e-12, 1 - 1e-12, 0.5], size=(r, n))
    if kind == 6:
        start[0] = 1e-300
    if kind == 7:
        y[-1] = start[-1]  # one component already solved
    options = {
        "max_iter": int(rng.choice([0, 1, 2, 5, 20])),
        "tol": float(rng.choice([1e-10, 1e-4, 1e-14])),
        "floor": OutcomeFloor.fixed(float(rng.choice([0.9995, 0.999, 1 - 1e-12]))),
    }
    return (y, start, loss, seen), options


RANDOM = [_random_problem(np.random.default_rng([RANDOM_SEED, k])) for k in range(RANDOM_COUNT)]


def _kron_random() -> list[Any]:
    if not _KRON_RANDOM:
        _KRON_RANDOM.extend(_solve(solve_kron, args, options) for args, options in RANDOM)
    return _KRON_RANDOM


_KRON_RANDOM: list[Any] = []


def _solve(solver: Callable[..., Any], args: tuple[Any, ...], options: dict[str, Any]) -> Any:
    y = args[0]
    names = [f"c{j}" for j in range(y.shape[0])]
    options = {"floor": OutcomeFloor.fixed(0.9995), **options}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solver(*args, names, **options)


def _assert_equivalent(a: Any, b: Any) -> None:
    """The decisions exactly; each number within its rounding.

    A number the two paths sum in a different order agrees to ``RTOL`` of itself, or, where it
    is a residual near zero (the score at convergence, its relative trace, a component's
    ``epsilon``), to ``RTOL`` of the scale it is a residual of.
    """
    for field in DISCRETE:
        assert getattr(a, field) == getattr(b, field), field
    scale = float(np.max(b.score_scale))
    floor = {
        "score": RTOL * scale,
        "trace": RTOL,
        "epsilon": RTOL * max(1.0, float(np.max(np.abs(b.epsilon), initial=0.0))),
    }
    for field in NUMBERS:
        x, y = getattr(a, field), getattr(b, field)
        if y is None:
            assert x is None, field
            continue
        np.testing.assert_allclose(
            np.asarray(x, dtype=float),
            np.asarray(y, dtype=float),
            rtol=RTOL,
            atol=floor.get(field, 0.0),
            err_msg=field,
        )
    np.testing.assert_allclose(a.targeted.observed, b.targeted.observed, rtol=0, atol=1e-12)
    assert a.absolute_score_weights is None


def _differs(a: Any, b: Any) -> bool:
    try:
        _assert_equivalent(a, b)
    except AssertionError:
        return True
    return False


def test_random_problems_fit_as_the_kron_path_fits() -> None:
    reference = _kron_random()
    differing = [
        k
        for k, (args, options) in enumerate(RANDOM)
        if _differs(_solve(solve_stacked, args, options), reference[k])
    ]
    assert not differing
    assert sum(fit_.n_iter > 1 for fit_ in reference) > 100


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_stacked_fit_equals_the_kron_fit(name: str) -> None:
    args, options, failure = FIXTURES[name]
    a, b = _solve(solve_stacked, args, options), _solve(solve_kron, args, options)
    _assert_equivalent(a, b)
    assert b.failure == failure


def test_the_line_search_exhausted_label_is_the_kron_path_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slack that no step can meet: both paths exhaust their line search at the same step."""
    monkeypatch.setattr(iterative, "_LINE_SEARCH_SLACK", -0.5)
    args, _, _ = FIXTURES["max-iter"]
    a, b = _solve(solve_stacked, args, {"max_iter": 3}), _solve(solve_kron, args, {"max_iter": 3})
    _assert_equivalent(a, b)
    assert b.failure == "line_search_exhausted"


def test_the_warning_text_is_the_kron_path_s() -> None:
    """On a fit whose relative score (about 5e-4) is far above rounding, so its text is exact."""
    args, options, _ = FIXTURES["bounds-pinned"]
    options = {**options, "floor": OutcomeFloor.fixed(0.9995)}
    names = ["c0", "c1"]
    with pytest.warns(Warning) as stacked:
        solve_stacked(*args, names, **options)
    with pytest.warns(Warning) as kron:
        solve_kron(*args, names, **options)
    assert [str(w.message) for w in stacked] == [str(w.message) for w in kron]


@pytest.mark.parametrize("r", [1, 2, 3, 6])
def test_identical_inputs_reduce_to_the_same_bits(r: int) -> None:
    """Before any step the two read the same doubles; their reductions agree to rounding.

    The bound is ``n`` units of the last place of the scale, the most any summation order can
    move a sum of ``n`` terms, so a NumPy that reorders a reduction does not fail it, while a
    wrong divisor or a dropped row (a change of about ``1 / n``) does.
    """
    args = _problem(20 + r, r, 600)
    a = _solve(solve_stacked, args, {"max_iter": 0})
    b = _solve(solve_kron, args, {"max_iter": 0})
    bound = 600 * np.finfo(float).eps * np.asarray(b.score_scale)
    for field in ("score_initial", "score_scale"):
        x, y = np.asarray(getattr(a, field)), np.asarray(getattr(b, field))
        assert np.all(np.abs(x - y) <= bound), field


def test_the_singular_hessian_flag_and_the_pseudo_inverse_are_the_kron_path_s() -> None:
    """The inner Newton on both designs: the sticky flag, the condition, the pinv step."""
    y, start, loss, seen = _problem(11, 2, 300)
    start[0] = 1e-16
    alpha = 1 - 1e-14
    shrunk = np.clip(start, 1 - alpha, alpha)
    offset = np.log(shrunk / (1 - shrunk))
    flat = np.tile(loss[seen], 2)
    eps, done, detail = stacked_module._newton(y[:, seen], offset[:, seen], flat, tol=1e-12)
    design = np.kron(np.eye(2), np.ones((int(seen.sum()), 1)))
    eps_k, done_k, detail_k = iterative._newton_logistic(
        design, y[:, seen].reshape(-1), offset[:, seen].reshape(-1), flat, tol=1e-12
    )
    assert detail.failure == detail_k.failure == "singular_hessian"
    assert done == done_k and detail.iterations == detail_k.iterations
    np.testing.assert_allclose(eps, eps_k, rtol=RTOL)
    np.testing.assert_allclose(detail.hessian_condition, detail_k.hessian_condition, rtol=RTOL)


def test_the_preconditions_are_refused() -> None:
    y, start, loss, seen = _problem(12, 2, 50)
    with pytest.raises(ValueError, match="no observed outcomes"):
        solve_stacked(
            y, start, loss, np.zeros_like(seen), ["a", "b"], floor=OutcomeFloor.fixed(0.9995)
        )
    with pytest.raises(ValueError, match="at least one component"):
        solve_stacked(y[:0], start[:0], loss, seen, [], floor=OutcomeFloor.fixed(0.9995))
    with pytest.raises(ValueError, match="must both be"):
        solve_stacked(y, start[:1], loss, seen, ["a", "b"], floor=OutcomeFloor.fixed(0.9995))
    with pytest.raises(ValueError, match="must both be"):
        solve_stacked(y[0], start[0], loss, seen, ["a"], floor=OutcomeFloor.fixed(0.9995))
    with pytest.raises(ValueError, match="one name per component"):
        solve_stacked(y, start, loss, seen, ["a"], floor=OutcomeFloor.fixed(0.9995))


def test_a_zero_total_weight_returns_the_start() -> None:
    y, start, loss, seen = _problem(13, 2, 100)
    fit_ = _solve(solve_stacked, (y, start, np.zeros_like(loss), seen), {"max_iter": 5})
    np.testing.assert_array_equal(fit_.epsilon, np.zeros(2))
    _assert_equivalent(
        fit_, _solve(solve_kron, (y, start, np.zeros_like(loss), seen), {"max_iter": 5})
    )


# ------------------------------------------------------------------ mutations

MUTATIONS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "a per-component stopping rule": (
        "_relative",
        [("float(np.max(np.abs(score)", "float(np.min(np.abs(score)")],
    ),
    "the Hessian's diagonal from another component": (
        "_newton",
        [
            (
                "hessian = np.diag(np.sum(variance, axis=1))",
                "hessian = np.diag(np.roll(np.sum(variance, axis=1), 1))",
            )
        ],
    ),
    "a dropped weight": (
        "_newton",
        [
            ("gradient = np.sum(weights * (y - p), axis=1)", "gradient = np.sum(y - p, axis=1)"),
            ("variance = weights * p * (1.0 - p)", "variance = p * (1.0 - p)"),
        ],
    ),
    "the observed mask ignored": (
        "solve_stacked",
        [
            (
                "y[:, mask], logit(current[:, mask]), flat_weights",
                "y, logit(current), np.tile(w, r)",
            )
        ],
    ),
    "only observed rows moved": (
        "solve_stacked",
        [
            (
                "current = floor.step(expit(logit(current) + step[:, None]))",
                "current = np.where(mask, floor.step(expit(logit(current) + step[:, None])), current)",
            )
        ],
    ),
    "the score divided by n in place of n r": (
        "_score",
        [("/ residual.size", "/ residual.shape[1]")],
    ),
}


#: Mutations of the line search and the outer loop, which only problems that backtrack or
#: stall show: each must move at least one random problem's fit away from the kron one.
RANDOM_MUTATIONS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "three halvings in place of thirty": (
        "_newton",
        [("for _ in range(30):", "for _ in range(3):")],
    ),
    "a quarter in place of a half": ("_newton", [("scale *= 0.5", "scale *= 0.25")]),
    "an absolute slack": (
        "_newton",
        [
            (
                "slack = _iterative._LINE_SEARCH_SLACK * max(1.0, abs(loglik))",
                "slack = _iterative._LINE_SEARCH_SLACK",
            )
        ],
    ),
    "no stop on a converged small step": (
        "solve_stacked",
        [
            (
                "if trace[-1] <= tol or (step_converged and np.max(np.abs(step)) <= tol):",
                "if trace[-1] <= tol:",
            )
        ],
    ),
    "the mask repeated in place of tiled": (
        "solve_stacked",
        [
            (
                "_classify(epsilon, targeted, detail, floor, iterations, max_iter, np.tile(mask, r))",
                "_classify(epsilon, targeted, detail, floor, iterations, max_iter, np.repeat(mask, r))",
            )
        ],
    ),
}


@pytest.mark.parametrize("mutation", sorted(RANDOM_MUTATIONS))
def test_each_line_search_mutation_moves_a_random_fit(
    mutation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = _kron_random()
    name, edits = RANDOM_MUTATIONS[mutation]
    mutate(monkeypatch, stacked_module, stacked_module, name, edits)
    assert any(
        _differs(_solve(stacked_module.solve_stacked, args, options), reference[k])
        for k, (args, options) in enumerate(RANDOM)
    )


@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_each_mutation_moves_the_stacked_fit(
    mutation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    name, edits = MUTATIONS[mutation]
    args, options, _ = FIXTURES["converged-r5"]
    if mutation == "a per-component stopping rule":
        # One component pinned at the bound never converges; the other does at once.
        args, options = FIXTURES["bounds-pinned"][0], {"max_iter": 5, "tol": 1e-12}
    if mutation == "the observed mask ignored":
        # Unobserved rows hold outcome 0 and loss 0: the mask shows only where the loss is not.
        args = (args[0], args[1], np.where(args[3], args[2], 1.0), args[3])
    reference = _solve(solve_kron, args, options)
    mutate(monkeypatch, stacked_module, stacked_module, name, edits)
    wrong = _solve(stacked_module.solve_stacked, args, options)
    moved = max(
        float(np.max(np.abs(wrong.targeted.observed - reference.targeted.observed))),
        float(
            np.max(np.abs(wrong.score_initial - reference.score_initial) / reference.score_scale)
        ),
        float(np.max(np.abs(wrong.epsilon_std_error - reference.epsilon_std_error)))
        if wrong.epsilon_std_error is not None and reference.epsilon_std_error is not None
        else 0.0,
        float(abs(wrong.n_iter - reference.n_iter)),
    )
    assert moved > 1e-6


# ------------------------------------------------------------------ memory


def _peak(solver: Callable[..., Any], r: int, n: int) -> int:
    args = _problem(30, r, n)
    tracemalloc.start()
    try:
        _solve(solver, args, {"max_iter": 3})
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.skipif(tracemalloc.is_tracing(), reason="another tracer is running")
def test_the_stacked_memory_is_linear_in_the_components() -> None:
    n = 1_000
    stacked = _peak(solve_stacked, 40, n) - _peak(solve_stacked, 10, n)
    kron = _peak(solve_kron, 40, n) - _peak(solve_kron, 10, n)
    # Linear: about a dozen (r, n) vectors for the 30 more components.
    assert stacked <= 16 * 8 * n * 30
    # Quadratic: at least the design's growth, 8 n (40^2 - 10^2).
    assert kron >= 8 * n * (40**2 - 10**2)


def test_a_blip_fit_keeps_neither_loads_nor_a_component_squared_array() -> None:
    result = fit(laws.law_q())
    stages = [stage for stage in result.prefix_fits if stage is not None]
    assert stages
    n = result.data.n
    for stage in stages:
        for fluctuation in stage.nodes:
            if fluctuation is None:
                continue
            assert fluctuation.absolute_score_weights is None
            r = len(fluctuation.names)
            assert fluctuation.targeted.observed.shape == (r * n,)
    assert prefix_module.solve_stacked is solve_stacked
