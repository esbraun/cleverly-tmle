"""The adaptive TMLE working-model selection against the dense algorithm it replaced (X141).

The selection now builds its R-loss problems from streamed moments. The reference is the dense
``bcf54f01`` algorithm, copied verbatim into ``tests/unit/_atmle_dense_reference.py``, so it
shares no solver code with the candidate. Selected sets and the chosen penalty's index are
compared exactly; risks, coefficients and residuals, which the two compute by different
arithmetic, to tolerances. The memory test is a bound.
"""

from __future__ import annotations

import dataclasses
import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly.estimators.atmle as atmle
from cleverly import (
    AdaptiveTMLEMethod,
    CapabilityError,
    CausalStudy,
    CrossFitting,
    ModelSpec,
    TrialATE,
    TrialWithExternalData,
)
from cleverly.estimators.atmle import (
    Selection,
    lasso_solutions,
    penalty_grid,
    select_working_model,
)
from tests.unit import _atmle_dense_basis_reference as dense_basis
from tests.unit import _atmle_dense_reference as dense


def _reference_select(
    basis: Any, multiplier: Any, response: Any, n_unpenalized: int, inner: Any, *_: Any
) -> Selection:
    """The selection as ``bcf54f01`` computed it, on the dense dictionary."""
    return dense.select_working_model(np.asarray(basis), multiplier, response, n_unpenalized, inner)


# --- fixtures ---------------------------------------------------------------------------------

Problem = tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]


def _problem(
    kind: str, k: int, *, folds: int = 5, n: int = 400, columns: int = 12, seed: int = 0
) -> Problem:
    rng = np.random.default_rng([seed, k, folds, sum(map(ord, kind))])
    w = rng.normal(size=(n, columns - 2))
    a = rng.binomial(1, 0.5, n).astype(float)
    basis = np.column_stack([np.ones(n), a, w])
    multiplier = a - 0.5 + 0.1 * rng.normal(size=n)
    signal = 0.8 * w[:, 0] - 0.5 * w[:, 1] + 0.3 * w[:, 2]
    response = multiplier * signal + rng.normal(size=n)
    if kind == "collinear":
        basis[:, 3] = basis[:, 2] + 1e-8 * rng.normal(size=n)
    elif kind == "rare":
        event = rng.random(n) < 0.02
        response = np.where(event, 1.0, 0.0) - 0.02 + 0.01 * multiplier * signal
    elif kind == "constant-column":
        basis[:, 4] = 3.0
    elif kind == "zero-multiplier":
        multiplier[rng.random(n) < 0.3] = 0.0
        response = multiplier * signal + rng.normal(size=n)
    elif kind == "no-usable-column":
        # Every penalized column is constant, so lambda_max is 0 and the grid is [0].
        basis[:, k:] = 3.0
    elif kind == "flat-risk":
        # Pure noise: the held-out risk is flat near lambda_max, so the minimum can tie.
        response = rng.normal(size=n)
        basis[:, 2:] = np.round(basis[:, 2:])
    inner = rng.integers(0, folds, n)
    inner[:folds] = np.arange(folds)
    if kind == "fold-indicator":
        # With two folds, a column that marks fold 1 varies on every row but is constant on
        # each fold's training rows. The fold paths then hold no penalized column, every
        # penalty scores the same, and the risk minimum ties at all 100 penalties.
        indicator = (inner == 1).astype(float)
        basis = np.column_stack([np.ones(n), indicator])
        response = multiplier * (0.5 * indicator) + rng.normal(size=n)
    return basis, multiplier, response, k, inner


KINDS = ("ordinary", "collinear", "rare", "constant-column", "zero-multiplier", "flat-risk")
CASES = [(kind, k, 5) for kind in KINDS for k in (1, 2)] + [
    ("ordinary", 1, 2),
    ("ordinary", 2, 10),
    ("no-usable-column", 1, 5),
    ("fold-indicator", 1, 2),
]


def _relative(left: np.ndarray, right: np.ndarray) -> float:
    scale = float(np.linalg.norm(right))
    return float(np.linalg.norm(left - right)) / (scale if scale > 0.0 else 1.0)


def _assert_same(left: Selection, right: Selection) -> None:
    assert left.grid.size == right.grid.size
    assert (
        np.flatnonzero(left.grid == left.penalty)[0]
        == np.flatnonzero(right.grid == right.penalty)[0]
    )
    assert np.array_equal(left.selected, right.selected)
    assert _relative(left.grid, right.grid) < 1e-12
    assert _relative(left.risk, right.risk) < 1e-10
    assert _relative(left.coef, right.coef) < 1e-8
    assert left.kkt <= atmle.KKT_TOLERANCE * max(left.grid[0], 1.0)


@pytest.mark.parametrize(("kind", "k", "folds"), CASES)
def test_the_selection_equals_the_dense_reference(kind: str, k: int, folds: int) -> None:
    problem = _problem(kind, k, folds=folds)
    _assert_same(select_working_model(*problem), _reference_select(*problem))


def test_the_witness_fixtures_choose_an_interior_penalty_on_a_varying_risk() -> None:
    # A defect that scores a fold on the wrong rows only shows where the risk varies and the
    # minimum is interior; at least one fixture must have both.
    interior = 0
    for kind, k, folds in CASES:
        selection = _reference_select(*_problem(kind, k, folds=folds))
        index = int(np.flatnonzero(selection.grid == selection.penalty)[0])
        if np.ptp(selection.risk) > 0.0 and 0 < index < selection.grid.size - 1:
            interior += 1
    assert interior >= 5


def test_one_witness_fixture_ties_the_risk_minimum() -> None:
    selection = _reference_select(*_problem("fold-indicator", 1, folds=2))
    assert selection.grid.size == atmle._N_LAMBDA
    assert np.count_nonzero(selection.risk == selection.risk.min()) > 1


def _mutant_risk(problem: Problem, *, slices_once: bool) -> np.ndarray:
    """The cross-validated risk, with the held slices of fold 0 reused for every fold."""
    basis, multiplier, response, k, inner = problem
    full = atmle._RLoss(basis, multiplier, response, k)
    grid = full.grid()
    loss = np.zeros(grid.size)
    first = inner == 0
    for fold in np.unique(inner):
        held = inner == fold
        scored = first if slices_once else held
        sub = atmle._RLoss(basis[~held], multiplier[~held], response[~held], k)
        for j, coef in enumerate(sub.path(grid)):
            fitted = multiplier[scored] * (basis[scored] @ coef)
            loss[j] += float(np.sum((response[scored] - fitted) ** 2))
    return loss / full.total


def test_the_equivalence_sees_the_defects_hoisting_could_introduce() -> None:
    # Deliberate mutations near the changed code, each of which the exact comparison must
    # detect on an ordinary fixture: held slices taken once before the fold loop, the final
    # path stopped one penalty short, and a path that drops its warm start.
    problem = _problem("ordinary", 1)
    reference = _reference_select(*problem)
    assert _relative(_mutant_risk(problem, slices_once=False), reference.risk) < 1e-10
    assert _relative(_mutant_risk(problem, slices_once=True), reference.risk) > 1e-6

    basis, multiplier, response, k, _ = problem
    full = atmle._RLoss(basis, multiplier, response, k)
    index = int(np.flatnonzero(reference.grid == reference.penalty)[0])
    assert index > 0
    assert _relative(full.path(reference.grid[: index + 1])[-1], reference.coef) < 1e-8
    assert _relative(full.path(reference.grid[:index])[-1], reference.coef) > 1e-6

    # On the ordinary fixture a cold start lands on the warm solution at all but about one
    # penalty, and that one by a single rounding step, so whether they differ there depends on
    # the BLAS kernel and the array alignment (main CI, Python 3.13). The near-collinear fixture
    # separates them at about 40 penalties, which no rounding change closes.
    basis, multiplier, response, k, _ = _problem("collinear", 1)
    full = atmle._RLoss(basis, multiplier, response, k)
    grid = full.grid()
    warm = full.path(grid)
    cold = [full.path(grid[j : j + 1])[-1] for j in range(grid.size)]
    differing = sum(not np.array_equal(a, b) for a, b in zip(warm, cold, strict=True))
    assert differing >= 10


def test_both_refuse_the_same_way_below_the_kkt_tolerance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(atmle, "KKT_TOLERANCE", 0.0)
    monkeypatch.setattr(dense, "KKT_TOLERANCE", 0.0)
    problem = _problem("ordinary", 1)
    with pytest.raises(CapabilityError) as shipped:
        select_working_model(*problem)
    with pytest.raises(CapabilityError) as reference:
        _reference_select(*problem)
    # The residuals the texts quote are computed by different arithmetic.
    head = "The working-model lasso did not reach its optimality tolerance at penalty"
    assert str(shipped.value).startswith(head) and str(reference.value).startswith(head)
    assert shipped.value.refusal.reason == reference.value.refusal.reason


def test_consecutive_selections_share_no_state() -> None:
    first = _problem("ordinary", 1, seed=1)
    second = _problem("collinear", 2, folds=3, seed=2, n=300, columns=9)
    third = (first[0], first[1], first[2] + 1.0, 1, np.roll(first[4], 7))
    for problem in (first, second, third, first):
        _assert_same(select_working_model(*problem), _reference_select(*problem))


@pytest.mark.parametrize(("kind", "k"), [("ordinary", 1), ("collinear", 2), ("rare", 1)])
def test_the_coefficient_path_equals_the_dense_path(kind: str, k: int) -> None:
    basis, multiplier, response, k, _ = _problem(kind, k)
    grid = penalty_grid(basis, multiplier, response, k)
    expected = dense._RLoss(basis, multiplier, response, k).path(grid)
    shipped = atmle._RLoss(basis, multiplier, response, k).path(grid)
    solutions = lasso_solutions(basis, multiplier, response, k, grid)
    for left, solution, right in zip(shipped, solutions, expected, strict=True):
        assert _relative(left, right) < 1e-8
        np.testing.assert_array_equal(left != 0.0, right != 0.0)
        assert np.array_equal(solution.coef, left)


# --- memory -----------------------------------------------------------------------------------


def _peak_copies(problem: Problem) -> float:
    basis, multiplier, response, k, inner = problem
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        start = tracemalloc.get_traced_memory()[0]
        select_working_model(basis, multiplier, response, k, inner)
        peak = tracemalloc.get_traced_memory()[1] - start
    finally:
        if not tracing:
            tracemalloc.stop()
    return peak / basis.nbytes


def test_a_streamed_selection_holds_less_than_one_copy_of_the_dictionary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # In copies of the dictionary, 8 n J bytes. The dense code peaked at 6.2 on this fixture
    # (8.6 before X106 E1). Streamed in blocks of 100 of its 4,000 rows the selection holds
    # one block's temporaries and the J x J moments (0.35 measured); in one block, the
    # block's temporaries stand in for the dense copies (5.3 measured).
    problem = _problem("ordinary", 1, n=4000, columns=40)
    assert _peak_copies(problem) <= 7.9
    monkeypatch.setattr(atmle._Columns, "block_rows", lambda self: 100)
    assert _peak_copies(problem) <= 1.0


# --- the public fit ---------------------------------------------------------------------------


def _frame(n: int, seed: int, kind: str = "continuous") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    s = rng.binomial(1, 0.5, n)
    w = rng.normal(size=(n, 2))
    a = np.where(s == 1, rng.binomial(1, 0.5, n), rng.binomial(1, 0.3, n))
    if kind == "controls-only":
        a = np.where(s == 1, a, 0)
    elif kind == "arm-dependent":
        # A three-level covariate and W2 equal to W1 on the treated rows, so the screens'
        # per-arm factors and the bias assembly decide what is kept (review 1, M3 and m3).
        w[:, 1] = np.where(a == 1, w[:, 0], w[:, 1])
    y = 1.0 + a + w[:, 0] + 0.5 * (1 - s) * (1 + a) * (1 + w[:, 1]) + rng.normal(size=n)
    frame = pd.DataFrame({"Y": y, "A": a, "W1": w[:, 0], "W2": w[:, 1], "S": s})
    if kind == "arm-dependent":
        frame["W3"] = rng.integers(0, 3, n).astype(float)
    return frame


class _DenseDictionary:
    """The ``bcf54f01`` dictionary, called as the candidate calls its own: ``fit`` takes the
    already fitted basis, and ``phi`` and ``psi`` a column subset."""

    def __init__(self, fitted: Any) -> None:
        self._dense = fitted

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dense, name)

    @classmethod
    def fit(cls, basis: Any, *args: Any, fitted: Any = None, **options: Any) -> Any:
        return cls(
            dense_basis.WorkingDictionary.fit(basis if fitted is None else fitted, *args, **options)
        )

    def phi(self, covariates: Any, columns: Any = None) -> Any:
        out = self._dense.phi(covariates)
        return out if columns is None else out[:, np.asarray(columns)]

    def psi(self, covariates: Any, treatment: Any, columns: Any = None) -> Any:
        out = self._dense.psi(covariates, treatment)
        return out if columns is None else out[:, np.asarray(columns)]


def _public_fit(frame: pd.DataFrame, form: str) -> Any:
    method = AdaptiveTMLEMethod(
        form=form,  # type: ignore[arg-type]
        models=ModelSpec(
            outcome_learner=LinearRegression(), treatment_learner=LogisticRegression()
        ),
        cross_fitting=CrossFitting(n_folds=3, learner_folds=3),
    ).with_overrides(random_state=11)
    adjustment = [column for column in frame.columns if column.startswith("W")]
    design = TrialWithExternalData(outcome="Y", treatment="A", adjustment=adjustment, source="S")
    return CausalStudy(frame, design=design).identify(TrialATE(population="trial")).estimate(method)


def _same(left: Any, right: Any) -> bool:
    """Exact equality through dataclasses, sequences, mappings and arrays."""
    if dataclasses.is_dataclass(left) and not isinstance(left, type):
        return type(left) is type(right) and all(
            _same(getattr(left, f.name), getattr(right, f.name)) for f in dataclasses.fields(left)
        )
    if isinstance(left, np.ndarray):
        return (
            isinstance(right, np.ndarray)
            and left.dtype == right.dtype
            and np.array_equal(left, right, equal_nan=left.dtype.kind in "fc")
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _same(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, float) and np.isnan(left):
        return isinstance(right, float) and np.isnan(right)
    if hasattr(left, "__dict__") and not isinstance(left, type):
        # A fitted transformer or learner: equal when its fitted state is.
        return type(left) is type(right) and _same(vars(left), vars(right))
    return bool(left == right)


def _close(left: Any, right: Any) -> bool:
    """Equal estimates, standard errors and influence curves to 1e-8, and the same selected
    columns in every working model."""
    if not (
        abs(left.estimate - right.estimate) <= 1e-8 * max(1.0, abs(right.estimate))
        and abs(left.std_error - right.std_error) <= 1e-8 * right.std_error
        and _relative(left.influence_curve, right.influence_curve) < 1e-8
    ):
        return False
    return all(
        _same(a.effect.selected, b.effect.selected) and _same(a.bias.selected, b.bias.selected)
        for a, b in zip(left.working_models, right.working_models, strict=True)
    )


@pytest.mark.parametrize("kind", ["continuous", "arm-dependent", "controls-only"])
@pytest.mark.parametrize("form", ["cv", "pooled"])
def test_a_public_fit_is_unchanged_when_the_reference_selects(
    form: str, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Plan test 9: the dense reference both screens the dictionary and selects.
    frame = _frame(600, seed=3, kind=kind)
    shipped = _public_fit(frame, form).fit
    select: Callable[..., Selection] = _reference_select
    monkeypatch.setattr(atmle, "select_working_model", select)
    monkeypatch.setattr(atmle, "WorkingDictionary", _DenseDictionary)
    reference = _public_fit(frame, form).fit
    assert _close(shipped, reference)


def test_the_public_comparison_sees_a_one_column_change(monkeypatch: pytest.MonkeyPatch) -> None:
    # Deliberate mutation: the fit must change when a selection loses its last column (or
    # gains the first penalized one, when it holds only the unpenalized columns), so the
    # comparison above has something to detect.
    frame = _frame(600, seed=3)
    shipped = _public_fit(frame, "cv").fit

    def changed(*args: Any) -> Selection:
        selection = _reference_select(*args)
        n_unpenalized = args[3]
        if selection.selected.size > n_unpenalized:
            selected = selection.selected[:-1]
        else:
            selected = np.append(selection.selected, n_unpenalized)
        return dataclasses.replace(selection, selected=selected)

    monkeypatch.setattr(atmle, "select_working_model", changed)
    assert not _close(shipped, _public_fit(frame, "cv").fit)
