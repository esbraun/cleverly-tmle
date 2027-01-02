"""The direct one-stage representer: its dictionary, its minimum-distance fit and its checks.

Plan section 4.3 for stage C3: the solver against a reference solve (T-DIRECT), the penalty scale
and grid (T-PENSCALE), ``l(n)`` (T-ELL), the appendix tuning (T-APPENDIX), the scaling without
centering (T-SCALE), the held-out loss and moments (T-LOSS, T-HELD), the fold provenance of each
row (T-SAMEFOLD, T-LEAK, T-PROV), the absence of a mechanism (T-NOPROP), the tail diagnostic
(T-TAIL), the default dictionary and the kinds (T-DICT, T-DENSE), the rate (T-RATE), the pooled
coefficient on unequal folds (T-D9), the variance condition (T-D10) and the support labels of a
direct modified treatment policy (T-MTP-LABEL).

Each mutation the plan names is written beside the check it must fail: a component that
vanishes at the truth gets a nonzero witness.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import pickle
import warnings
from collections import Counter
from collections.abc import Callable
from copy import copy as shallow_copy
from functools import cache
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import (
    ATE,
    CausalStudy,
    CounterfactualMean,
    LongitudinalTreatment,
    ModifiedTreatmentPolicy,
    PointTreatment,
    RegimeContrast,
    _support,
    plotting,
)
from cleverly.bases import (
    Additive,
    BSpline,
    Constant,
    Cosine,
    Indicators,
    Interactions,
    Linear,
    Sieve,
    Tensor,
    UserBasis,
)
from cleverly.datasets import make_binary_outcome
from cleverly.estimators import _nuisance
from cleverly.estimators._nuisance import UnfittedPropensity
from cleverly.exceptions import (
    CapabilityError,
    CleverlyError,
    ConvergenceWarning,
    DataError,
    MethodConfigurationError,
    PositivityWarning,
    RefusalReason,
)
from cleverly.interventions import ModifiedPolicy, Piece, Piecewise, PolicySet, Shift, Support
from cleverly.learners.crossfit import Folds, SplitPlan, random_partition
from cleverly.riesz import AnalyticRepresenter, DirectRiesz, min_distance
from cleverly.riesz import direct as direct_module
from cleverly.riesz._moments import ArraySource, Blocks, FoldMoments
from cleverly.riesz._refusals import (
    DICTIONARY_LIMIT,
    DIRECT_NO_BOUND,
    DIRECT_NO_PROPENSITY,
    DIRECT_POLICY_CONDITION,
    DIRECT_SUPPORT_CONDITION,
    R_D3,
)
from cleverly.riesz.diagnostics import TAIL_ESS_SHARE, TAIL_LEVERAGE, held_out_balance, tails
from cleverly.riesz.dictionary import (
    CELLS,
    default_columns,
    default_sieve,
    dictionary_kind,
    fit_dictionary,
    terms_per_column,
)
from cleverly.riesz.min_distance import (
    APPENDIX_GRID,
    APPENDIX_OFFSET,
    GRID,
    bounded,
    coordinate_descent,
    fit_direct,
    inflation,
    low_size,
    penalty_level,
)
from cleverly.sensitivity.balance import covariate_balance
from cleverly.sensitivity.positivity import positivity_report, truncation_refusal
from tests.unit._riesz_dense import column_scales, moments

INF = float("inf")
C2 = 0.1
FIXED = "riesz_fixed_dictionary_plugin"


# ------------------------------------------------------------------ laws and fits


def _arm_law(n: int, seed: int, k: float = 1.5) -> tuple[pd.DataFrame, np.ndarray]:
    """``W1, W2 ~ U(-1, 1)``, ``g = expit(k W1 - 0.4 W2)``: the frame and ``g``."""
    rng = np.random.default_rng(seed)
    w1, w2 = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    g = expit(k * w1 - 0.4 * w2)
    a = (rng.uniform(size=n) < g).astype(float)
    y = (rng.uniform(size=n) < expit(-0.3 + 0.6 * a + 0.5 * w1 - 0.4 * w2)).astype(float)
    return pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Y": y}), g


def _fit(
    frame: pd.DataFrame,
    estimand: Any = None,
    *,
    adjustment: tuple[str, ...] = ("W1", "W2"),
    learner: Any = None,
    design: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    declaration = {"outcome": "Y", "treatment": "A", "adjustment": adjustment} | (design or {})
    study = CausalStudy(frame, design=PointTreatment(**declaration))
    options = {"random_state": 0} | kwargs
    if "split_plan" not in options:
        options.setdefault("n_folds", 5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.identify(ATE() if estimand is None else estimand).estimate(
            method="riesz_tmle",
            outcome_learner=LogisticRegression(max_iter=1000) if learner is None else learner,
            **options,
        )


@cache
def _ate() -> Any:
    """The default direct ATE fit of the arm law, shared by the read-only checks."""
    return _fit(_arm_law(600, 0)[0])


def _arm_columns(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The treated arm's default dictionary on the arm law: observed, intervened, weights, cell."""
    frame, _ = _arm_law(n, seed)
    history = frame[["W1", "W2"]].to_numpy()
    dictionary = fit_dictionary(
        None,
        history,
        np.ones(n, dtype=bool),
        names=("W1", "W2"),
        declared_continuous=(False, False),
        n_max=n,
    )
    q = dictionary.evaluate(history)
    cell = frame["A"].to_numpy()
    return q * cell[:, None], q, np.ones(n), cell


def _scaled_problem(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """``G`` and ``M`` of the treated arm's scaled tensor, without the cell column.

    The default dictionary's cell column repeats the tensor's constant times the cell, so its
    ``rho`` is not unique (its ``alpha`` is). The solver checks drop it, so ``rho`` is.
    """
    observed, intervened, weights, _ = _arm_columns(n, seed)
    np.testing.assert_array_equal(observed[:, 0], observed[:, 1])
    observed, intervened = observed[:, 1:], intervened[:, 1:]
    scales = column_scales(observed, weights)
    gram, moment = moments(observed / scales, intervened / scales, weights)
    return gram, moment, n, observed.shape[1]


# ------------------------------------------------------------------ a reference solver


def _kkt(gram: np.ndarray, moment: np.ndarray, r: np.ndarray, rho: np.ndarray) -> float:
    """The largest violation of ``|(G rho - M)_k| <= r_k``, with equality where ``rho_k != 0``."""
    gradient = gram @ rho - moment
    on = rho != 0.0
    active = np.abs(gradient[on] + r[on] * np.sign(rho[on]))
    inactive = np.maximum(np.abs(gradient[~on]) - r[~on], 0.0)
    return float(max(np.max(active, initial=0.0), np.max(inactive, initial=0.0)))


def _reference(gram: np.ndarray, moment: np.ndarray, r: np.ndarray) -> np.ndarray:
    """The penalized quadratic by L-BFGS-B on ``rho = u - v``, polished on its active set."""
    p = moment.size

    def objective(z: np.ndarray) -> tuple[float, np.ndarray]:
        rho = z[:p] - z[p:]
        gradient = gram @ rho - moment
        value = 0.5 * rho @ gram @ rho - moment @ rho + r @ (z[:p] + z[p:])
        return float(value), np.concatenate([gradient + r, -gradient + r])

    solved = minimize(
        objective,
        np.zeros(2 * p),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * (2 * p),
        options={"ftol": 1e-16, "gtol": 1e-13, "maxiter": 20_000},
    )
    rough = solved.x[:p] - solved.x[p:]
    active = np.abs(rough) > 1e-7
    polished = np.zeros(p)
    block = np.ix_(active, active)
    polished[active] = np.linalg.solve(
        gram[block], moment[active] - r[active] * np.sign(rough[active])
    )
    assert np.array_equal(np.sign(polished[active]), np.sign(rough[active]))
    assert _kkt(gram, moment, r, polished) < 1e-10
    return polished


# ------------------------------------------------------------------ T-DIRECT


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_coordinate_descent_matches_a_reference_solve(seed: int) -> None:
    gram, moment, n, p = _scaled_problem(400, seed)
    r = np.full(p, penalty_level(n, p, 0.5, C2))
    solve = coordinate_descent(gram, moment, r)
    reference = _reference(gram, moment, r)
    assert solve.converged
    # A witness: some coefficients are zero and some are not.
    assert 0 < np.count_nonzero(reference) < p
    np.testing.assert_allclose(solve.rho, reference, rtol=0, atol=1e-8)
    assert _kkt(gram, moment, r, solve.rho) < 1e-8


def test_the_repeated_cell_column_leaves_alpha_unique() -> None:
    # The default dictionary's cell column repeats the tensor's constant times the cell, so
    # the active-set finish meets a singular block; alpha matches the reference without it.
    observed, intervened, weights, _ = _arm_columns(400, 0)
    scales = column_scales(observed, weights)
    bt, bst = observed / scales, intervened / scales
    gram, moment = moments(bt, bst, weights)
    n, p = observed.shape
    r = np.full(p, penalty_level(n, p, 0.5, C2))
    solve = coordinate_descent(gram, moment, r)
    assert solve.converged
    assert _kkt(gram, moment, r, solve.rho) < 1e-8
    reference = _reference(gram[1:, 1:], moment[1:], r[1:])
    np.testing.assert_allclose(bt @ solve.rho, bt[:, 1:] @ reference, rtol=0, atol=1e-8)


def test_a_warm_start_reaches_the_cold_solution() -> None:
    gram, moment, n, p = _scaled_problem(400, 3)
    r = np.full(p, penalty_level(n, p, 0.375, C2))
    cold = coordinate_descent(gram, moment, r)
    warm = coordinate_descent(gram, moment, r, np.random.default_rng(0).normal(size=p))
    np.testing.assert_allclose(warm.rho, cold.rho, rtol=0, atol=1e-8)


def test_the_warm_started_path_gives_the_cold_fit_at_the_chosen_penalty() -> None:
    observed, intervened, weights, _ = _arm_columns(500, 4)
    units = np.arange(500)
    common = {"tuning": "theorem", "c2": C2, "c3": 0.1, "max_iter": 10, "inner_folds": 5}
    path = fit_direct(
        observed, intervened, weights, units, penalty="cv", rng=np.random.default_rng(0), **common
    )
    # The default fit warm starts along the grid down to the chosen value; a fixed penalty
    # solves from zero.
    assert path.c1 != GRID[0]
    cold = fit_direct(
        observed,
        intervened,
        weights,
        units,
        penalty=path.c1,
        rng=np.random.default_rng(0),
        **common,
    )
    np.testing.assert_allclose(path.predict(observed), cold.predict(observed), rtol=0, atol=1e-8)


# ------------------------------------------------------------------ T-PENSCALE


def _meets_the_bound(gram: np.ndarray, moment: np.ndarray, r: float, rho: np.ndarray) -> bool:
    """``|(G rho - M)_k| <= r`` everywhere, with equality on a nonempty active set."""
    return bool(np.any(rho != 0.0)) and _kkt(gram, moment, np.full(rho.size, r), rho) < 1e-8


def test_the_solution_meets_the_printed_penalty_in_the_halved_form() -> None:
    gram, moment, n, p = _scaled_problem(800, 5)
    for c1 in GRID:
        r = inflation(n) * c1 * norm.ppf(1.0 - C2 / (2.0 * p)) / math.sqrt(n)
        assert penalty_level(n, p, c1, C2) == pytest.approx(r, rel=1e-14)
        solve = coordinate_descent(gram, moment, np.full(p, r))
        assert _meets_the_bound(gram, moment, r, solve.rho)
        # Mutation: the replication code's half penalty misses the bound's equality.
        half = coordinate_descent(gram, moment, np.full(p, r / 2.0))
        assert not _meets_the_bound(gram, moment, r, half.rho)


def test_the_grids_are_exact() -> None:
    assert GRID == (1.25, 1.0, 0.75, 0.5, 0.375, 0.25)
    assert APPENDIX_GRID == (1.25, 1.0, 0.75, 0.5)
    # Mutation: the rev-2 four-value default grid is not the default.
    assert GRID != (1.25, 1.0, 0.75, 0.5)
    assert APPENDIX_OFFSET == 0.2


@pytest.mark.parametrize(("tuning", "grid"), [("theorem", GRID), ("appendix", APPENDIX_GRID)])
def test_the_grid_is_searched_from_its_largest_value_with_warm_starts(
    monkeypatch: pytest.MonkeyPatch, tuning: str, grid: tuple[float, ...]
) -> None:
    observed, intervened, weights, cell = _arm_columns(400, 6)
    scales: list[float] = []
    starts: list[np.ndarray | None] = []
    solves: list[np.ndarray] = []
    level, descent = min_distance.penalty_level, min_distance.coordinate_descent

    def spy_level(n: int, p: int, c1: float, c2: float) -> float:
        scales.append(c1)
        return level(n, p, c1, c2)

    grams: list[np.ndarray] = []

    def spy_descent(*args: Any, **kwargs: Any) -> Any:
        start = args[3] if len(args) > 3 else kwargs.get("start")
        starts.append(None if start is None else np.array(start))
        # Each training set's G is one array, so it names the set's path.
        grams.append(args[0])
        solve = descent(*args, **kwargs)
        solves.append(solve.rho.copy())
        return solve

    monkeypatch.setattr(min_distance, "penalty_level", spy_level)
    monkeypatch.setattr(min_distance, "coordinate_descent", spy_descent)
    low = None
    if tuning == "appendix":
        low_obs = np.column_stack([cell, cell * observed[:, 2]])
        low = (low_obs, np.column_stack([np.ones(cell.size), intervened[:, 2]]))
    fit_direct(
        observed,
        intervened,
        weights,
        np.arange(400),
        penalty="cv",
        tuning=tuning,  # type: ignore[arg-type]
        c2=C2,
        c3=0.1,
        max_iter=10,
        inner_folds=5,
        rng=np.random.default_rng(0),
        low=low,
    )
    # Five inner paths and the final one, each over the whole grid, largest value first. The
    # theorem paths run one after another; the appendix paths in lockstep, one grid value at
    # a time, so a loading pass reads each block once for all six.
    if tuning == "theorem":
        assert scales == list(grid) * 6
    else:
        assert scales == [c1 for c1 in grid for _ in range(6)]
    paths = [[k for k in range(len(grams)) if grams[k] is gram] for gram in grams]
    assert len({tuple(path) for path in paths}) == 6
    # Each solve after the first of a path starts from the solve before it on that path.
    for path in {tuple(path) for path in paths}:
        first = starts[path[0]]
        assert first is not None and not np.any(first)
        for previous, index in itertools.pairwise(path):
            start = starts[index]
            assert start is not None
            if np.any(start):
                np.testing.assert_array_equal(start, solves[previous])


# ------------------------------------------------------------------ T-ELL


def test_the_penalty_inflation() -> None:
    for n in (2, 100, 999, 1000):
        assert inflation(n) == 1.0
    for n, value in ((3600, 1.088), (16_000, 1.174), (10**6, 1.359)):
        assert inflation(n) == pytest.approx(
            math.log(math.log(n)) / math.log(math.log(1000)), rel=1e-14
        )
        assert abs(inflation(n) - value) < 1e-3


def test_the_stored_penalty_reads_its_training_size() -> None:
    observed, intervened, weights, _ = _arm_columns(3600, 7)
    fit = fit_direct(
        observed,
        intervened,
        weights,
        np.arange(3600),
        penalty=0.5,
        tuning="theorem",
        c2=C2,
        c3=0.1,
        max_iter=10,
        inner_folds=5,
        rng=np.random.default_rng(0),
    )
    p = observed.shape[1]
    printed = 0.5 * norm.ppf(1.0 - C2 / (2.0 * p)) / math.sqrt(3600)
    assert fit.n_train == 3600
    assert fit.inflation == inflation(3600)
    assert fit.level == pytest.approx(inflation(3600) * printed, rel=1e-14)
    # Mutation: dropping l(n) gives the printed scale, 8.8% below.
    assert fit.level != pytest.approx(printed, rel=1e-3)
    # Each fold of a fit stores the penalty of its own training size and chosen c1.
    for stage in _ate().stacks[0]:
        for member_fit in stage.direct.member(stage.level).fits:
            assert member_fit.level == pytest.approx(
                penalty_level(member_fit.n_train, member_fit.scales.size, member_fit.c1, C2),
                rel=1e-14,
            )


# ------------------------------------------------------------------ T-APPENDIX


def _appendix_reference(
    observed: np.ndarray,
    intervened: np.ndarray,
    weights: np.ndarray,
    low: tuple[np.ndarray, np.ndarray],
    c1: float,
    *,
    c3: float = 0.1,
    max_iter: int = 10,
) -> tuple[np.ndarray, int]:
    """Appendix A.1.1 longhand: loadings ``D_k + 0.2``, ``c3`` on the cell, at most ``max_iter``."""
    n, p = observed.shape
    total = weights.sum()
    scales = np.sqrt(weights @ observed**2 / total)
    scales[scales == 0.0] = 1.0
    bt, bst = observed / scales, intervened / scales
    gram = (bt * weights[:, None]).T @ bt / total
    moment = weights @ bst / total
    r = inflation(n) * c1 * norm.ppf(1.0 - C2 / (2.0 * p)) / math.sqrt(n)
    low_obs, low_star = low
    low_gram = (low_obs * weights[:, None]).T @ low_obs / total
    alpha = low_obs @ np.linalg.solve(low_gram, weights @ low_star / total)
    rho = np.zeros(p)
    passes = 0
    for passes in range(1, max_iter + 1):
        loading = np.sqrt(weights @ (bt * alpha[:, None] - bst) ** 2 / total)
        penalties = r * (loading + 0.2)
        penalties[0] *= c3
        new = _reference(gram, moment, penalties)
        done = passes > 1 and np.max(np.abs(new - rho)) <= 1e-6 * (1 + np.max(np.abs(new)))
        rho, alpha = new, bt @ new
        if done:
            break
    return rho, passes


def _low(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    frame, _ = _arm_law(n, seed)
    history = frame[["W1", "W2"]].to_numpy()
    rows = np.ones(n, dtype=bool)
    dictionary = fit_dictionary(
        None, history, rows, names=("W1", "W2"), declared_continuous=(False, False), n_max=n
    )
    cell = frame["A"].to_numpy()
    keep = low_size(dictionary.n_columns)
    candidates = dictionary.low_columns(history)
    return candidates[:, :keep] * cell[:, None], candidates[:, :keep], cell, dictionary


@pytest.mark.parametrize("c1", [1.0, 0.5])
def test_the_appendix_tuning_matches_a_longhand_reference(c1: float) -> None:
    observed, intervened, weights, _ = _arm_columns(500, 8)
    low_obs, low_star, _, _ = _low(500, 8)
    fit = fit_direct(
        observed,
        intervened,
        weights,
        np.arange(500),
        penalty=c1,
        tuning="appendix",
        c2=C2,
        c3=0.1,
        max_iter=10,
        inner_folds=5,
        rng=np.random.default_rng(0),
        low=(low_obs, low_star),
    )
    rho, passes = _appendix_reference(observed, intervened, weights, (low_obs, low_star), c1)
    assert fit.tuning == "appendix"
    assert fit.passes == passes
    assert 1 < passes <= 10
    np.testing.assert_allclose(fit.rho, rho, rtol=0, atol=1e-8)


def test_the_start_columns_follow_the_replication_rule() -> None:
    for p in range(1, 400):
        assert low_size(p) == (max(1, math.ceil(p / 4)) if p <= 60 else math.ceil(p / 40))
    assert [low_size(p) for p in (17, 33, 51, 60, 61, 101)] == [5, 9, 13, 15, 2, 3]
    # Mutation: the printed dim(b)/40 keeps one column of a 33-column dictionary.
    assert math.ceil(33 / 40) != low_size(33)
    # Two continuous columns: p = 17 keeps all three candidates (the cell and two main terms).
    low_obs, _, cell, dictionary = _low(600, 9)
    assert dictionary.n_columns == 17
    assert low_obs.shape[1] == min(3, low_size(17)) == 3
    # Three continuous columns: p = 65 keeps ceil(65/40) = 2 of the four candidates.
    rng = np.random.default_rng(9)
    history = rng.uniform(-1, 1, (600, 3))
    wide = fit_dictionary(
        None,
        history,
        np.ones(600, dtype=bool),
        names=("W1", "W2", "W3"),
        declared_continuous=(False, False, False),
        n_max=600,
    )
    assert wide.n_columns == 65 and low_size(65) == 2
    for columns in (low_obs, wide.low_columns(history)[:, : low_size(65)] * cell[:, None]):
        gram = columns.T @ columns / cell.size
        assert np.linalg.matrix_rank(gram) == columns.shape[1]
        assert np.linalg.cond(gram) < 1e6


@pytest.mark.parametrize(
    ("strategy", "slots", "low", "high"),
    [
        (DirectRiesz(), 36, 24, 144),
        (DirectRiesz(dictionary=Linear(["W1", "W2", "W3"])), 36, 24, 144),
        (DirectRiesz(penalty=1.25), 1, 4, 4),
        (DirectRiesz(tuning="appendix"), 24, 48, 960),
        (DirectRiesz(tuning="appendix", penalty=1.25, max_iter=1), 1, 4, 4),
        (DirectRiesz(tuning="appendix", penalty=1.25, max_iter=2), 1, 8, 8),
    ],
)
def test_direct_plan_counts_optimizer_attempts(
    monkeypatch: pytest.MonkeyPatch, strategy: DirectRiesz, slots: int, low: int, high: int
) -> None:
    frame, _ = make_binary_outcome(n=300, seed=1)
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"))
    effect = CausalStudy(frame, design=design).identify(ATE())
    options = {
        "method": "riesz_tmle",
        "representer": strategy,
        "n_folds": 2,
        "random_state": 0,
        "outcome_learner": LogisticRegression(max_iter=1000, tol=1e-10),
    }
    checks, converged = [], []
    paths = []
    path = min_distance._path
    holds = min_distance.Boundedness.__call__
    solve = min_distance.coordinate_descent

    def checked(*args: Any, **kwargs: Any) -> bool:
        checks.append(holds(*args, **kwargs))
        return checks[-1]

    def traced(*args: Any, **kwargs: Any) -> Any:
        start = len(checks)
        result = path(*args, **kwargs)
        paths.append(checks[start:])
        return result

    def counted(*args: Any, **kwargs: Any) -> Any:
        result = solve(*args, **kwargs)
        converged.append(result.converged)
        return result

    monkeypatch.setattr(min_distance.Boundedness, "__call__", checked)
    monkeypatch.setattr(min_distance, "_path", traced)
    monkeypatch.setattr(min_distance, "coordinate_descent", counted)
    plan = effect.planned_fits(**options)
    assert not checks and not converged
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = effect.estimate(**options)
    assert sum(checks) == len(converged)
    assert low <= len(converged) <= high
    if strategy == DirectRiesz():
        # Two paths reject the fifth penalty and never check the sixth.
        assert paths.count([True] * 4 + [False]) == 2
        assert paths.count([True] * 6) == 22
        assert len(checks) == 142 and checks.count(False) == 2
        assert len(converged) == 140 and converged.count(False) == 1
        assert any(
            issubclass(w.category, ConvergenceWarning) and "inner fold" in str(w.message)
            for w in caught
        )
        fits = [f for member in result.stacks[0][0].direct.members for f in member.fits]
        assert [f.c1 for f in fits] == [0.75, 1.25, 0.75, 0.75]
        assert all(f.converged for f in fits)
        assert result.estimates["ate"].psi == pytest.approx(0.2352617762)
    elif strategy.tuning == "theorem":
        assert len(checks) == len(converged) == high
    elif strategy.penalty == "cv":
        assert len(converged) > 4 * slots

    (row,) = (r for r in plan.rows if r.role == "representer")
    assert row.fits == high and row.candidate_fits == 0
    assert plan.total_fits == high + 2 and plan.min_fits == low + 2
    assert plan.exact == (low == high)
    assert f"{slots} penalty slot" in row.scope
    table = plan.to_frame()
    shown = table[table["role"] == "representer"].iloc[0]
    assert shown["fits"] == high
    if low == high:
        assert row.bound == "exact" and row.why is None
    else:
        assert row.bound == "upper" and row.why
        assert shown["min_fits"] == row.min_fits == low
        assert shown["why"] == row.why
        assert f"at most {high + 2}" in repr(plan)
        text = str(plan.summary(detail="full"))
        assert f"at most {high}" in text and f"at least {low + 2}" in text


def test_the_appendix_tuning_reads_experimental() -> None:
    result = _fit(_arm_law(400, 10)[0], representer=DirectRiesz(tuning="appendix"))
    for stage in result.stacks[0]:
        record = stage.diagnostics.direct
        assert record.tuning == "appendix"
        assert all(fit.grid == APPENDIX_GRID for fit in stage.direct.member(stage.level).fits)
    support = result.estimates["ate"].support
    assert support.label == "experimental"
    assert "appendix tuning" in support.reason


# ------------------------------------------------------------------ T-SCALE


def _unpenalized(observed: np.ndarray, intervened: np.ndarray) -> np.ndarray:
    gram, moment = moments(observed, intervened, np.ones(observed.shape[0]))
    return observed @ np.linalg.lstsq(gram, moment, rcond=None)[0]


def test_scaling_keeps_the_span_and_the_zeros_off_the_cell() -> None:
    observed, intervened, weights, cell = _arm_columns(600, 11)
    scales = column_scales(observed, weights)
    assert np.all(scales > 0.0)
    np.testing.assert_allclose(
        _unpenalized(observed / scales, intervened / scales),
        _unpenalized(observed, intervened),
        rtol=0,
        atol=1e-10,
    )
    off = cell == 0.0
    assert np.all((observed / scales)[off] == 0.0)
    # Mutation: centering the columns, or adding (3.3)'s global constant, puts mass off the cell.
    centre = observed.mean(axis=0)
    centred = _unpenalized(observed - centre, intervened - centre)
    assert np.max(np.abs(centred[off])) > 1e-2
    # (3.3)'s constant is unpenalized beside penalized columns, so it takes up the shrinkage
    # of the cell column; without it the penalized fit stays exactly zero off the cell.
    bt, bst = observed / scales, intervened / scales
    ones = np.ones((cell.size, 1))
    gram, moment = moments(np.hstack([ones, bt]), np.hstack([ones, bst]), weights)
    r = np.full(moment.size, penalty_level(cell.size, bt.shape[1], 0.5, C2))
    r[0] = 0.0
    constant = coordinate_descent(gram, moment, r).rho
    assert np.max(np.abs((np.hstack([ones, bt]) @ constant)[off])) > 1e-2
    plain = coordinate_descent(*moments(bt, bst, weights), r[1:]).rho
    assert np.all((bt @ plain)[off] == 0.0)


def test_the_fitted_representer_is_exactly_zero_off_its_cell() -> None:
    result = _ate()
    a = result.data.treatment.reshape(-1)
    for stage in result.stacks[0]:
        off = a != stage.level
        assert np.all(stage.alpha[off] == 0.0)
        assert np.max(np.abs(stage.alpha_star[off])) > 0.5


# ------------------------------------------------------------------ T-LOSS and T-HELD


def test_the_held_out_loss_improves_on_both_baselines() -> None:
    for stage in _ate().stacks[0]:
        loss = stage.diagnostics.direct.loss
        assert loss.improved
        assert loss.fitted < loss.cell < loss.zero == 0.0


def test_a_moment_from_shuffled_rows_shows_no_improvement() -> None:
    # Mutation: the treatment shuffled across rows leaves the cell column the whole
    # representer, so the dictionary has nothing to learn and the diagnostic flags it.
    frame, _ = _arm_law(600, 0)
    frame["A"] = np.random.default_rng(1).permutation(frame["A"].to_numpy())
    for stage in _fit(frame).stacks[0]:
        assert not stage.diagnostics.direct.loss.improved


#: The declared bound on the largest standardized held-out moment imbalance.
BALANCE_BOUND = 0.4


def test_the_held_out_moments_balance_and_a_wrong_arm_does_not() -> None:
    result = _ate()
    weights = result.data.weights
    stages = {stage.level: stage for stage in result.stacks[0]}
    for stage in stages.values():
        assert stage.diagnostics.direct.balance < BALANCE_BOUND
    # Mutation: the control arm's representer read against the treated arm's moments.
    treated, control = stages[1.0], stages[0.0]
    representer = treated.direct
    worst = 0.0
    for fold, fit in enumerate(representer.member(1.0).fits):
        test = representer.folds == fold
        rows = np.flatnonzero(test)
        worst = max(
            worst,
            held_out_balance(
                representer.columns(fold, 1.0, None, rows) / fit.scales,
                representer.columns(fold, 1.0, 1.0, rows) / fit.scales,
                control.alpha[test],
                weights[test],
            ),
        )
    assert worst > 2 * BALANCE_BOUND


# ------------------------------------------------------------------ T-SAMEFOLD


def test_each_row_reads_the_fit_of_its_own_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, int]] = []
    predict = min_distance.DirectFit.predict

    def spy(self: Any, columns: Any) -> Any:
        calls.append((id(self), np.asarray(columns).shape[0]))
        return predict(self, columns)

    monkeypatch.setattr(min_distance.DirectFit, "predict", spy)
    result = _fit(_arm_law(400, 12)[0])
    representer = result.stacks[0][0].direct
    sizes = np.bincount(representer.folds)
    expected = []
    for member in representer.members:
        for fold, fit in enumerate(member.fits):
            # The observed state and each intervention state of the group.
            expected += [(id(fit), int(sizes[fold]))] * (1 + len(representer.members))
    assert sorted(calls) == sorted(expected)
    for member in representer.members:
        np.testing.assert_array_equal(representer.evaluate(member.level), member.alpha)
        # Nonzero witness: the next fold's coefficients give other values on these rows.
        fold, other = 0, member.fits[1]
        test = representer.folds == fold
        moved = other.predict(
            representer.columns(0, member.level, member.level, np.flatnonzero(test))
        )
        assert np.max(np.abs(moved - member.alpha_star[test])) > 1e-3


# ------------------------------------------------------------------ T-LEAK


class _Recording(LogisticRegression):
    """A logistic regression that records the design of each fit."""

    designs: ClassVar[list[np.ndarray]] = []

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        type(self).designs.append(np.array(X, dtype=float))
        return super().fit(X, y, sample_weight=sample_weight)


def _spy_fits(monkeypatch: pytest.MonkeyPatch) -> list[tuple[np.ndarray, Any]]:
    records: list[tuple[np.ndarray, Any]] = []
    original = direct_module.fit_members

    def spy(*args: Any, **kwargs: Any) -> Any:
        fits = original(*args, **kwargs)
        records.extend((np.array(args[2]), fit) for fit in fits)
        return fits

    monkeypatch.setattr(direct_module, "fit_members", spy)
    return records


def test_no_fit_that_predicts_a_row_saw_it(monkeypatch: pytest.MonkeyPatch) -> None:
    records = _spy_fits(monkeypatch)
    sizes: list[list[int]] = []
    level = min_distance.penalty_level

    def spy_level(n: int, p: int, c1: float, c2: float) -> float:
        if sizes:
            sizes[-1].append(n)
        return level(n, p, c1, c2)

    fit_direct_spied = direct_module.fit_members

    def open_record(*args: Any, **kwargs: Any) -> Any:
        sizes.append([])
        return fit_direct_spied(*args, **kwargs)

    monkeypatch.setattr(min_distance, "penalty_level", spy_level)
    monkeypatch.setattr(direct_module, "fit_members", open_record)
    _Recording.designs = []
    frame, _ = _arm_law(500, 13)
    result = _fit(frame, learner=_Recording(max_iter=1000))
    representer = result.stacks[0][0].direct
    folds = representer.folds
    # The regression: each fit's rows are one fold's training rows.
    w1 = frame["W1"].to_numpy()
    trains = [set(rows.tolist()) for rows in representer.train_rows]
    for fold, rows in enumerate(trains):
        assert rows == set(np.flatnonzero(folds != fold).tolist())
    regression_rows = []
    for design in _Recording.designs:
        column = next(c for c in range(design.shape[1]) if np.all(np.isin(design[:, c], w1)))
        regression_rows.append(set(np.flatnonzero(np.isin(w1, design[:, column])).tolist()))
    assert sorted(map(sorted, regression_rows)) == sorted(map(sorted, trains))
    # The representer: each member's fit on fold l reads fold l's training rows only.
    assert len(records) == len(representer.members) * len(trains)
    for index, (units, fit) in enumerate(records):
        fold = index // len(representer.members)
        assert set(units.tolist()) == trains[fold]
        assert fit.inner_folds is not None and fit.inner_folds.size == len(trains[fold])
        counts = np.bincount(fit.inner_folds, minlength=5)
        assert fit.inner_sizes == tuple(int(fit.n_train - c) for c in counts)
        # Each inner fit's penalty reads its own training size, and the final fit the fold's.
        # One record per outer fold: every member of the fold shares its rows.
        assert set(sizes[fold]) == {*fit.inner_sizes, fit.n_train}


def test_inner_folds_keep_each_cluster_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    records = _spy_fits(monkeypatch)
    frame, _ = _arm_law(480, 14)
    frame["C"] = np.repeat(np.arange(120), 4)
    result = _fit(frame, design={"cluster": "C"})
    folds = result.stacks[0][0].direct.folds
    cluster = frame["C"].to_numpy()
    for group in np.unique(cluster):
        assert np.unique(folds[cluster == group]).size == 1
    assert records
    for units, fit in records:
        assert set(units.tolist()) <= set(cluster.tolist())
        for group in np.unique(units):
            assert np.unique(fit.inner_folds[units == group]).size == 1


# ------------------------------------------------------------------ T-NOPROP


def _dose_law(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w1, w2 = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    dose = 2 + 0.4 * np.tanh(w1) + rng.uniform(-1.4, 1.4, size=n)
    y = (rng.uniform(size=n) < expit(-1 + 0.6 * dose - 0.4 * w1)).astype(float)
    return pd.DataFrame({"W1": w1, "W2": w2, "D": dose, "Y": y})


def _dose_fit(policy: Any, support: Any, **kwargs: Any) -> Any:
    design: dict[str, Any] = {"treatment": "D", "treatment_kind": "continuous"}
    if support is not None:
        design["treatment_support"] = support
    return _fit(_dose_law(400, 15), ModifiedTreatmentPolicy([policy]), design=design, **kwargs)


def test_a_direct_fit_reads_no_mechanism(monkeypatch: pytest.MonkeyPatch) -> None:
    targets: list[np.ndarray] = []
    companion = _nuisance.cross_fit_companion

    def spy(learner: Any, design: Any, target: Any, *args: Any, **kwargs: Any) -> Any:
        targets.append(np.array(target, dtype=float))
        return companion(learner, design, target, *args, **kwargs)

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a direct fit fitted a treatment mechanism")

    monkeypatch.setattr(_nuisance, "cross_fit_companion", spy)
    monkeypatch.setattr(_nuisance, "fit_conditional_density", refuse)
    monkeypatch.setattr(PolicySet, "evaluate_by_classifier", classmethod(refuse))
    arm = _fit(_arm_law(300, 16)[0])
    dose = _dose_fit(Shift(0.5, cap=None), DOSE_SUPPORT)
    for result in (arm, dose):
        assert isinstance(result.nuisance.propensity, UnfittedPropensity)
        assert result.nuisance.riesz is result.stacks[0][0].direct
    assert targets
    a, d = _arm_law(300, 16)[0]["A"].to_numpy(), _dose_law(400, 15)["D"].to_numpy()
    for target in targets:
        assert not (target.size == a.size and np.array_equal(target, a))
        assert not (target.size == d.size and np.array_equal(target, d))


def test_a_declared_mechanism_learner_is_refused() -> None:
    with pytest.raises(MethodConfigurationError) as raised:
        _fit(_arm_law(200, 17)[0], treatment_learner=LogisticRegression())
    assert raised.value.refusal == R_D3


# ------------------------------------------------------------------ T-PROV


def test_the_stored_representer_reproduces_its_arrays() -> None:
    result = _ate()
    representer = result.stacks[0][0].direct
    restored = pickle.loads(pickle.dumps(representer))
    for stage in result.stacks[0]:
        assert stage.direct is representer
        for copy in (representer, restored):
            assert np.array_equal(copy.evaluate(stage.level), stage.alpha)
            assert np.array_equal(copy.evaluate(stage.level, stage.level), stage.alpha_star)
            for state in representer.history.levels:
                assert np.array_equal(
                    copy.evaluate(stage.level, state), copy.member(stage.level).at[state]
                )
    # Nonzero witness: the stored knots are read; moving one fold's knots moves its rows.
    first = representer.dictionaries[0]
    moved = dataclasses.replace(first, knots=tuple(k + 0.3 for k in first.knots))
    altered = dataclasses.replace(representer, dictionaries=(moved, *representer.dictionaries[1:]))
    test = representer.folds == 0
    assert np.max(np.abs(altered.evaluate(1.0)[test] - representer.evaluate(1.0)[test])) > 1e-3


# ------------------------------------------------------------------ T-TAIL


@cache
def _tails(k: float) -> tuple[Any, Any]:
    """The treated arm's observed- and intervention-state tails on the arm law at ``k``."""
    frame, _ = _arm_law(800, 3, k)
    result = _fit(frame, CounterfactualMean())
    (stage,) = [s for s in result.stacks[0] if s.level == 1.0]
    return stage.diagnostics.tails, tails(
        stage.alpha_star, stage.residual_rows, result.data.weights
    )


def test_the_tail_diagnostic_moves_with_the_overlap() -> None:
    laws = (0.5, 2.0, 4.0, 6.0)
    records = [_tails(k)[0] for k in laws]
    for before, after in itertools.pairwise(records):
        assert after.max_abs > before.max_abs
        assert after.p99 > before.p99
        assert after.ess_share < before.ess_share
        assert after.leverage > before.leverage
    moderate, severe = _tails(2.0)[0], _tails(6.0)[0]
    assert not moderate.extreme
    assert severe.extreme
    assert severe.ess_share < TAIL_ESS_SHARE or severe.leverage > TAIL_LEVERAGE
    # Mutation: the tails of alpha_star alone miss the observed-state tail.
    assert not _tails(6.0)[1].extreme


# ------------------------------------------------------------------ T-DICT


def test_the_schedule_uses_exact_fifth_roots() -> None:
    assert [terms_per_column(n) for n in (3124, 7775, 16_806)] == [4, 5, 6]
    assert [terms_per_column(n) for n in (3125, 7776, 16_807)] == [5, 6, 7]
    assert [terms_per_column(n) for n in (2, 100, 1023, 1024)] == [4, 4, 4, 4]
    # Witness: a floating-point root adds a term one row below an exact fifth power.
    assert int((854**5 - 1) ** 0.2) == 854
    assert terms_per_column(854**5 - 1) == 853
    assert terms_per_column(854**5) == 854


def test_the_sieve_cap_never_binds() -> None:
    sizes = sorted({*np.geomspace(100, 10**6, 80).astype(int).tolist(), 3124, 3125, 10**6})
    largest = default_sieve(["W1", "W2"], 2, 10**6)
    for n in sizes:
        terms = terms_per_column(n)
        for sieve in (largest, default_sieve(["W1", "W2"], 2, n)):
            assert sieve.at(n).n_terms == default_columns(2, 2, terms) - 1 == 2 * terms**2


def test_the_column_count_and_bound() -> None:
    # W1, W2 continuous, W3 binary with eta = 1/2, f_min = 1 on the ECDF scale, and
    # g in [0.3, 0.7], so pi_min = 0.3 on either arm.
    n = 1000
    rng = np.random.default_rng(18)
    w1, w2 = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    w3 = (rng.uniform(size=n) < 0.5).astype(float)
    g = 0.5 + 0.2 * np.tanh(w1 + w2 * (2 * w3 - 1))
    a = (rng.uniform(size=n) < g).astype(float)
    history = np.column_stack([w1, w2, w3])
    dictionary = fit_dictionary(
        None,
        history,
        np.ones(n, dtype=bool),
        names=("W1", "W2", "W3"),
        declared_continuous=(False, False, False),
        n_max=n,
    )
    assert dictionary.continuous == (True, True, False)
    assert dictionary.n_columns == default_columns(2, 2, 4) == 33
    bound = 2.0 ** (2 / 2) / math.sqrt(0.5 * 1.0 * 0.3)
    q = dictionary.evaluate(history)
    for cell in (a, 1.0 - a):
        observed = q * cell[:, None]
        assert np.max(np.abs(observed / column_scales(observed, np.ones(n)))) <= bound


def _wide(n_continuous: int, n_binary: int) -> pd.DataFrame:
    rng = np.random.default_rng(19)
    n = 200
    columns = {f"W{c}": rng.uniform(-1, 1, n) for c in range(n_continuous)}
    columns |= {f"B{c}": (rng.uniform(size=n) < 0.5).astype(float) for c in range(n_binary)}
    columns["A"] = (rng.uniform(size=n) < 0.5).astype(float)
    columns["Y"] = (rng.uniform(size=n) < 0.5).astype(float)
    return pd.DataFrame(columns)


class _Refusing(LogisticRegression):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        raise AssertionError("a learner ran before the dictionary refusal")


@pytest.mark.parametrize(("continuous", "binary"), [(6, 0), (5, 2)])
def test_an_oversized_default_dictionary_is_refused_before_any_learner(
    continuous: int, binary: int
) -> None:
    frame = _wide(continuous, binary)
    adjustment = tuple(c for c in frame.columns if c not in ("A", "Y"))
    assert default_columns(continuous, 2**binary, 4) > DICTIONARY_LIMIT
    with pytest.raises(CapabilityError) as raised:
        _fit(frame, adjustment=adjustment, learner=_Refusing())
    assert raised.value.refusal.roadmap == "R2"
    assert f"{DICTIONARY_LIMIT:,}" in str(raised.value)
    effect = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=adjustment)
    ).identify(ATE())
    with pytest.raises(CapabilityError) as planned:
        effect.planned_fits("riesz_tmle", outcome_learner=_Refusing(), n_folds=5)
    assert planned.value.refusal == raised.value.refusal


def test_an_oversized_declared_dictionary_is_refused_before_any_learner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R-D4 holds for a declared dictionary too, with its own text (X155-F2).

    A tensor of two 70-term cosine bases is over the 4,096-column limit. Before the fix only
    the default dictionary was sized, so this one built its n x p Gram and, wider, died with
    numpy's bare ``MemoryError`` while ``planned_fits`` reported an exact plan.
    """

    def unnamed(self: Any) -> Any:
        raise AssertionError("the size guard named the tensor's terms")

    monkeypatch.setattr(Tensor, "terms", property(unnamed))
    frame = _arm_law(400, 3)[0]
    wide = Tensor(*(Cosine([name], 70, domains={name: (-1.0, 1.0)}) for name in ("W1", "W2")))
    assert 1 + wide.n_terms > DICTIONARY_LIMIT
    representer = DirectRiesz(dictionary=wide)
    with pytest.raises(CapabilityError) as raised:
        _fit(frame, learner=_Refusing(), representer=representer)
    assert raised.value.refusal.roadmap == "R2"
    assert "declared dictionary" in str(raised.value)
    assert f"{1 + wide.n_terms} columns" in str(raised.value)
    effect = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    ).identify(ATE())
    with pytest.raises(CapabilityError) as planned:
        effect.planned_fits(
            "riesz_tmle", outcome_learner=_Refusing(), n_folds=5, representer=representer
        )
    assert planned.value.refusal == raised.value.refusal


def test_a_wide_default_dictionary_is_sized_without_naming_its_terms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 30 continuous columns give 1 + 4**30 columns: naming them exhausted memory before the
    # size guard ran (X155-F1). The guard must count them, never enumerate them.
    def unnamed(self: Any) -> Any:
        raise AssertionError("the size guard named the tensor's terms")

    monkeypatch.setattr(Tensor, "terms", property(unnamed))
    frame = _wide(30, 0)
    adjustment = tuple(c for c in frame.columns if c not in ("A", "Y"))
    with pytest.raises(CapabilityError) as raised:
        _fit(frame, adjustment=adjustment, learner=_Refusing())
    assert f"has {default_columns(30, 1, 4)} columns" in str(raised.value)


def _growing(n: int) -> int:
    return max(3, int(n**0.2))


COSINES = {name: Cosine([name], 3, domains={name: (-1.0, 1.0)}) for name in ("W1", "W2")}
SPLINES = {name: BSpline([name], 2, domains={name: (-1.0, 1.0)}) for name in ("W1", "W2")}


@pytest.mark.parametrize(("k", "warns"), [(1.5, False), (4.0, True)])
def test_a_direct_fit_warns_when_its_weights_have_extreme_tails(k: float, warns: bool) -> None:
    """The direct fit's overlap flag reaches the reader as a ``PositivityWarning`` (X155-F6).

    A direct fit fits no propensity, so the shipped truncation warning never runs; the
    learned representer's ``Tails.extreme`` flag, which ``riesz-weak-overlap`` calibrated,
    was only in ``representer_frame()``. At ``k = 4`` the smallest propensity is 0.013 and
    the flag fires; at ``k = 1.5`` (smallest 0.13) it stays quiet.
    """
    frame = _arm_law(400, 3, k)[0]
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = study.identify(ATE()).estimate(
            "riesz_tmle", outcome_learner=LogisticRegression(), random_state=0, n_folds=5
        )
    messages = [str(w.message) for w in caught if issubclass(w.category, PositivityWarning)]
    frame_flags = result.diagnostics.nuisance_models().representer_frame()["extreme"]
    assert bool(frame_flags.any()) is warns
    assert len(messages) == int(warns)
    if warns:
        assert "extreme tails" in messages[0]
        assert "representer_frame()" in messages[0]
        # The analytic route keeps the shipped propensity warning and adds no tails warning.
        with warnings.catch_warnings(record=True) as analytic:
            warnings.simplefilter("always")
            study.identify(ATE()).estimate(
                "riesz_tmle",
                outcome_learner=LogisticRegression(),
                treatment_learner=LogisticRegression(),
                representer=AnalyticRepresenter(),
                random_state=0,
                n_folds=5,
            )
        assert not [w for w in analytic if "extreme tails" in str(w.message)]


def test_relabelling_the_arms_relabels_the_direct_representers() -> None:
    """Every member of a stage draws the same inner folds, so ``A -> 1 - A`` negates the ATE.

    Each arm's penalty search drew its inner folds by member position, so a relabelled arm
    searched another split and the ATE moved by 0.12 SE on the audit's law (X155-F3). The
    representers are now the same problems on the same folds; only the outcome learner's
    solver tolerance separates the two fits.
    """
    frame = _arm_law(400, 3)[0]
    flipped = frame.assign(A=1.0 - frame["A"])
    (ate,) = _fit(frame).estimates.values()
    (flip,) = _fit(flipped).estimates.values()
    assert abs(ate.psi + flip.psi) < 1e-4
    assert abs(ate.std_error - flip.std_error) < 1e-4


@pytest.mark.parametrize(
    ("dictionary", "kind"),
    [
        (None, "sieve"),
        (
            Sieve(Tensor(Tensor(COSINES["W1"], COSINES["W2"]), Indicators("W3", (0, 1))), _growing),
            "fixed",
        ),
        (
            Sieve(Tensor(Tensor(SPLINES["W1"], COSINES["W2"]), Indicators("W3", (0, 1))), _growing),
            "fixed",
        ),
        (Additive(COSINES["W1"], COSINES["W2"], Indicators("W3")), "fixed"),
        (Interactions(Additive(COSINES["W1"], COSINES["W2"], Indicators("W3")), 2), "fixed"),
        (
            UserBasis(
                lambda values: np.column_stack([values["W1"] * values["W2"]]),
                terms=("W1:W2",),
                columns=("W1", "W2"),
            ),
            "fixed",
        ),
        (Sieve(Tensor(COSINES["W1"], Indicators("W3", (0, 1))), _growing), "fixed"),
        (Sieve(Tensor(Tensor(COSINES["W1"], COSINES["W2"]), Indicators("W3", (0, 1))), 4), "fixed"),
        # Mutation: the rev-1 additive dictionary is not a dense sieve.
        (Sieve(Additive(SPLINES["W1"], SPLINES["W2"], Indicators("W3")), _growing), "fixed"),
    ],
    ids=[
        "default",
        "cosine tensor sieve",
        "bspline tensor sieve",
        "additive",
        "interactions",
        "user basis",
        "partial tensor",
        "integer size",
        "rev-1 additive",
    ],
)
def test_the_dictionary_kind(dictionary: Any, kind: str) -> None:
    assert dictionary_kind(dictionary, ("W1", "W2", "W3"), (True, True, False)) == kind
    if isinstance(dictionary, Sieve):
        expected = "declared_sieve" if callable(dictionary.size) else "fixed"
        assert DirectRiesz(dictionary=dictionary).support_dictionary(kind) == expected


def test_a_saturated_dictionary_needs_declared_levels_over_a_categorical_history() -> None:
    names, flags = ("B1", "B2"), (False, False)
    saturated = Tensor(Indicators("B1", (0, 1)), Indicators("B2", (0, 1)))
    assert dictionary_kind(saturated, names, flags) == "saturated"
    assert dictionary_kind(Tensor(Indicators("B1"), Indicators("B2")), names, flags) == "fixed"
    assert dictionary_kind(saturated, names, (True, False)) == "fixed"

    assert DirectRiesz(dictionary=saturated).support_dictionary("saturated") == "saturated"
    wrapper = Sieve(saturated, {1: 0, 2: 1})
    h = np.array([[0, 0], [1, 1]])
    for n, member in [(1, Constant()), (2, saturated)]:
        d = fit_dictionary(
            wrapper, h, np.arange(2) < n, names=names, declared_continuous=flags, n_max=2
        )
        assert d.kind == "fixed" and d.basis == member
        assert DirectRiesz(dictionary=wrapper).support_dictionary(d.kind) == "declared_sieve"


def _step(n: int) -> int:
    return 3 if n < 1024 else 4


def _slow(n: int) -> int:
    return 1 + int(n).bit_length() // 32


def _tensor(left: int, right: int) -> Tensor:
    return Tensor(
        dataclasses.replace(COSINES["W1"], size=left),
        dataclasses.replace(COSINES["W2"], size=right),
    )


@pytest.mark.parametrize(("left", "right", "after"), [(4, 4, 51), (3, 3, 33), (3, 4, 41)])
def test_scheduled_tensor_caps_each_factor(left: int, right: int, after: int) -> None:
    grid = (np.arange(32) + 0.5) / 16 - 1
    h = np.array(list(itertools.product(grid, grid, [0, 1])))
    basis = Tensor(_tensor(left, right), Indicators("Z", (0, 1)))

    def modes(j: int, size: int) -> list[np.ndarray]:
        return [
            np.ones(len(h)),
            *(np.sqrt(2) * np.cos(k * np.pi * (h[:, j] + 1) / 2) for k in range(1, size + 1)),
        ]

    for n, width in [(1023, 33), (1024, after), (1080, after)]:
        mask = np.arange(len(h)) < n
        columns = [
            a * b * z
            for a, b, z in itertools.product(
                modes(0, min(left, _step(n))),
                modes(1, min(right, _step(n))),
                [np.ones(len(h)), h[:, 2]],
            )
        ]
        expected = np.column_stack([np.ones(len(h)), *columns])
        for schedule in (_step, {1: 3, 1024: 4}):
            sieve = Sieve(basis, schedule)
            d, meta = (
                fit_dictionary(
                    sieve,
                    h,
                    mask,
                    names=("W1", "W2", "Z"),
                    declared_continuous=(True, True, False),
                    n_max=len(h),
                    metadata_only=metadata_only,
                )
                for metadata_only in (False, True)
            )
            assert d.kind == meta.kind == "fixed"
            assert d.n_columns == meta.n_columns == width
            matrix = d.evaluate(h)
            np.testing.assert_allclose(matrix, expected, atol=1e-14)
            fifth = modes(0, 5)[5]
            np.testing.assert_allclose(fifth @ matrix / len(h), 0, atol=1e-14)
            augmented = np.column_stack([matrix, fifth])
            assert (fifth @ augmented / len(h))[-1] == pytest.approx(1)


def test_declared_spline_cap_and_default_growth() -> None:
    assert [_slow(2**31 - 1), _slow(2**31)] == [1, 2]
    assert [terms_per_column(n) for n in (3124, 3125)] == [4, 5]
    h = np.linspace(-1, 1, 1080)[:, None]
    for size in (_step, 4):
        d = fit_dictionary(
            Sieve(SPLINES["W1"], size),
            h,
            np.ones(len(h), bool),
            names=("W1",),
            declared_continuous=(True,),
            n_max=len(h),
        )
        assert d.kind == "fixed"
        assert d.basis.n_interior_knots == 2


@pytest.mark.parametrize("panel", [False, True], ids=["point", "regimen"])
def test_scheduled_fits_withhold_inference_at_default_tuning(panel: bool) -> None:
    """The same history at both nodes makes every fold vulnerable to false growth."""
    # Ten folds, as the studies ran, each with about 1,080 (2,400) training rows.
    frame = _arm_law(2670 if panel else 1200, 20)[0]
    if panel:
        frame["A2"] = np.random.default_rng(9).integers(2, size=len(frame))
        study = CausalStudy(
            frame,
            design=LongitudinalTreatment(
                outcome="Y", treatment=["A", "A2"], baseline=["W1", "W2"], time_varying=[[], []]
            ),
        )
        target = RegimeContrast({"always": 1, "never": 0}, reference="never")
    calls: list[int] = []

    def spy(n: int) -> int:
        assert n not in (1000, 10**9)
        calls.append(n)
        return _step(n)

    tensor = _tensor(4, 4)
    scheduled = Sieve(tensor, spy)
    kind = dictionary_kind(scheduled, ("W1", "W2"), (True, True))
    assert DirectRiesz(dictionary=scheduled).support_dictionary(kind) == "declared_sieve"
    assert not calls
    display = None
    reference = None
    default_key = None
    result: Any  # Both engines expose Riesz-specific stage records on their fits.
    for dictionary, key, width in [
        (None, "sieve", 17),
        (scheduled, "declared_sieve", 26),
        (Sieve(tensor, {1: 3, 1024: 4}), "declared_sieve", 26),
        (Sieve(tensor, _growing), "declared_sieve", 26),
        (tensor, "fixed", 26),
        (Sieve(tensor, _slow), "declared_sieve", 5),
    ]:
        rep = DirectRiesz(dictionary=dictionary)
        if panel:
            result = study.identify(target).estimate(
                "riesz_tmle",
                representer=rep,
                n_folds=10,
                random_state=5,
                simultaneous=False,
                outcome_learner=LinearRegression(),
                pseudo_learner=LinearRegression(),
            )
            stages = [stage for fit in result.repeats[0].fits.values() for stage in fit.stages]
            assert len(stages) == 4
        else:
            result = _fit(frame, representer=rep, n_folds=10)
            stages = result.stacks[0]
            assert len(stages) == 2
        counts = set()
        kind = "sieve" if dictionary is None else "fixed"
        for stage in stages:
            record = stage.diagnostics.direct
            assert record.converged and record.kind == kind
            assert record.columns == (width,) * 10
            assert len(stage.direct.dictionaries) == 10
            for fold, d in enumerate(stage.direct.dictionaries):
                count = np.count_nonzero((stage.direct.folds != fold) & stage.moment_rows)
                counts.add(count)
                assert d.names == ("W1", "W2") and d.n_train == count > 1023
                assert (d.kind, d.n_columns) == (kind, width)
        if dictionary is scheduled:
            assert set(calls) == counts
        if panel:
            panel_key, learners = _support.longitudinal_key(
                result.estimator,
                result.data,
                outcome_kind="binary",
                outer_folds=10,
                repeats=1,
                known_factors=(),
                known_nodes=(),
                has_msm=False,
                regimen_kinds={"static"},
            )
            classification = _support.classify_key(panel_key, learners)
        else:
            classification = _support.classify(
                result.estimator, result.data, result.config.estimands
            )
        options = dict(classification.key.options)
        assert options["dictionary"] == key and options["tuning"] == "theorem"
        if dictionary is None:
            default_key = classification.key
            if not panel:
                assert classification.row is not None
                assert classification.row.id == "RZ01"
        else:
            assert default_key is not None
            assert classification.row is None
            assert (
                dataclasses.replace(classification.key, options=default_key.options) == default_key
            )
            assert options == dict(default_key.options) | {"dictionary": key}
        values = []
        assert result.estimates
        for estimate in result.estimates.values():
            low, high = estimate.plugin_interval
            values.append((estimate.psi, estimate.plugin_std_error, low, high))
            assert np.isfinite(values[-1]).all() and estimate.plugin_std_error > 0 and low < high
            if dictionary is None:
                assert estimate.supplies_inference
                assert np.isfinite([estimate.std_error, *estimate.ci, estimate.pvalue]).all()
            else:
                assert (estimate.support.label, estimate.support.row) == ("experimental", None)
                assert estimate.inference == FIXED and not estimate.supplies_inference
                if display is None:
                    display = tuple(estimate.spread_columns())
                assert tuple(estimate.spread_columns()) == display
                assert "p_value" not in display and "std_err" not in display
                for field in ("std_error", "ci", "pvalue"):
                    with pytest.raises(CapabilityError):
                        getattr(estimate, field)
        if width == 26:
            if reference is None:
                reference = values
            np.testing.assert_allclose(values, reference, rtol=1e-9, atol=1e-11)


@cache
def _studied_fit() -> Any:
    """The direct ATE on the studied defaults, which row ``RZ01`` covers."""
    return _fit(_arm_law(400, 3)[0], n_folds=10)


@pytest.mark.parametrize(
    ("representer", "dictionary", "tuning"),
    [
        (DirectRiesz(), "sieve", "theorem"),
        (DirectRiesz(penalty=0.5), "sieve", "user"),
        (DirectRiesz(c2=0.2), "sieve", "user"),
        (DirectRiesz(inner_folds=3), "sieve", "user"),
        (
            DirectRiesz(dictionary=Sieve(Tensor(COSINES["W1"], COSINES["W2"]), _growing)),
            "declared_sieve",
            "theorem",
        ),
    ],
    ids=["studied defaults", "fixed penalty", "c2", "inner folds", "declared sieve"],
)
def test_a_direct_key_sets_settings_off_the_studied_defaults_apart(
    representer: DirectRiesz, dictionary: str, tuning: str
) -> None:
    """Only the studied direct settings match ``RZ01`` (X155-F4).

    Every registered direct arm ran ``penalty="cv"``, ``c2=0.1``, five inner folds and the
    default sieve. A theorem tuning that changes any of them keys as ``user``, and a declared
    schedule keys as ``declared_sieve``, so neither borrows the row.
    """
    result = _studied_fit()
    estimator = shallow_copy(result.estimator)
    estimator.representer = representer
    classification = _support.classify(estimator, result.data, result.config.estimands)
    options = dict(classification.key.options)
    assert (options["dictionary"], options["tuning"]) == (dictionary, tuning)
    studied = (dictionary, tuning) == ("sieve", "theorem")
    assert (classification.row.id if classification.row else None) == ("RZ01" if studied else None)
    if not studied:
        assert classification.nearest == ("RZ01", ("options",))


@pytest.mark.usefixtures("without_arm_leverage")
def test_a_fixed_penalty_fit_reads_experimental() -> None:
    """A fit at a fixed penalty reads experimental and names the tuning (X155-F4).

    At ``penalty=5`` the probe's SE was two thirds of the cross-validated one, with no study
    of its coverage. The studied fit on the same law reads supported, so the label moves with
    the setting alone. Both fits run here without the arm leverage step (X151-F5), which labels
    every direct Riesz fit ``sparse_arm_plugin`` because it exposes no arm count.
    """
    (studied,) = _studied_fit.__wrapped__().estimates.values()
    assert (studied.support.label, studied.support.row) == ("supported", "RZ01")
    fixed = _fit(_arm_law(400, 3)[0], n_folds=10, representer=DirectRiesz(penalty=0.5))
    (estimate,) = fixed.estimates.values()
    assert estimate.support.label == "experimental"
    assert "tuning='user'" in estimate.support.reason


@pytest.mark.parametrize(
    ("dictionary", "fixed"),
    [
        (None, False),
        (Sieve(Tensor(SPLINES["W1"], COSINES["W2"]), _growing), True),
        (Sieve(Tensor(COSINES["W1"], COSINES["W2"]), 3), True),
        (Additive(COSINES["W1"], COSINES["W2"]), True),
    ],
    ids=["default", "bspline sieve", "integer sieve", "additive"],
)
def test_only_a_fixed_dictionary_withholds_the_interval(dictionary: Any, fixed: bool) -> None:
    # A fixed penalty: the status reads the dictionary's kind, not the tuning.
    representer = DirectRiesz(dictionary=dictionary, penalty=1.0)
    estimate = _fit(_arm_law(400, 20)[0], representer=representer).estimates["ate"]
    assert (estimate.inference == FIXED) == fixed
    if fixed:
        assert _support.STATUS_RECORDS[FIXED].interval == "withheld"
        with pytest.raises(CapabilityError):
            estimate.ci  # noqa: B018


# ------------------------------------------------------------------ T-DENSE


def _law_na_quadrature() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Law NA on a 64-point Gauss-Legendre grid: ECDF-scale columns, ``g`` and the weights."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    w1, w2 = (grid.ravel() for grid in np.meshgrid(nodes, nodes, indexing="ij"))
    mass = np.outer(weights, weights).ravel() / 8.0
    frames, gs = [], []
    for w3 in (0.0, 1.0):
        s = 2 * w3 - 1
        gs.append(expit(0.2 + 0.5 * w1 - 0.4 * w2 + 1.6 * w1 * w2 * s))
        frames.append({"W1": (w1 + 1) / 2, "W2": (w2 + 1) / 2, CELLS: np.full(w1.size, w3)})
    frame = {key: np.concatenate([f[key] for f in frames]) for key in frames[0]}
    return frame, np.concatenate(gs), np.concatenate([mass, mass])


def _projection_error(columns: np.ndarray, g: np.ndarray, mass: np.ndarray) -> float:
    """The relative ``L2`` error of the treated arm's ``1/g`` projected on the cell's columns."""
    measure = mass * g
    truth = 1.0 / g
    gram = (columns * measure[:, None]).T @ columns
    rho = np.linalg.lstsq(gram, (columns * measure[:, None]).T @ truth, rcond=None)[0]
    error = columns @ rho - truth
    return float(np.sqrt(np.sum(measure * error**2) / np.sum(measure * truth**2)))


def test_the_default_dictionary_is_dense_enough_for_a_non_additive_representer() -> None:
    frame, g, mass = _law_na_quadrature()
    ones = np.ones((g.size, 1))
    for n, terms in ((1000, 4), (3125, 5)):
        member = default_sieve(["W1", "W2"], 2, n).at(n)
        assert member.n_terms == 2 * terms**2
        columns = np.hstack([ones, np.asarray(member.evaluate(frame), dtype=float)])
        assert _projection_error(columns, g, mass) < 0.06
    # The nonzero witness: the rev-1 additive dictionary misses 1/g at every knot count.
    for knots in (2, 8, 16):
        splines = [
            BSpline([name], knots, domains={name: (0.0, 1.0)}).evaluate(frame)
            for name in ("W1", "W2")
        ]
        additive = np.column_stack([ones, *splines, frame[CELLS]])
        assert _projection_error(additive, g, mass) > 0.2


# ------------------------------------------------------------------ T-RATE


def test_the_held_out_error_falls_with_n() -> None:
    errors = []
    for n in (400, 1600, 6400):
        frame, g = _arm_law(n, 21, k=0.8)
        result = _fit(frame, CounterfactualMean())
        (stage,) = [s for s in result.stacks[0] if s.level == 1.0]
        truth = frame["A"].to_numpy() / g
        errors.append(float(np.sqrt(np.mean((stage.alpha - truth) ** 2))))
    assert errors[0] > errors[1] > errors[2]


# ------------------------------------------------------------------ T-D9


def test_one_coefficient_per_stage_group_on_unequal_folds() -> None:
    # Thirty clusters dealt ten to a fold, sized 5, 15 and 30 rows by the fold they land in:
    # the draw reads only the cluster labels and the seed, so the folds hold 50, 150 and 300.
    dealt = random_partition(30, 3, cluster=np.arange(30), seed=0).assignment
    groups = np.concatenate([np.full((5, 15, 30)[dealt[c]], c) for c in range(30)])
    plan = SplitPlan.from_folds([random_partition(groups.size, 3, cluster=groups, seed=0)])
    frame = _arm_law(500, 22)[0].assign(C=groups)
    result = _fit(frame, CounterfactualMean(), design={"cluster": "C"}, split_plan=plan)
    (stage,) = [s for s in result.stacks[0] if s.level == 1.0]
    rows = stage.residual_rows & (stage.omega_observed != 0.0)
    initial, targeted = stage.initial_observed[rows], stage.targeted_observed[rows]
    inside = (targeted > 1e-6) & (targeted < 1 - 1e-6)
    implied = (logit(targeted) - logit(initial))[inside] / stage.omega_observed[rows][inside]
    # One coefficient per member of the group; off the member's cell the others act alone.
    epsilon = float(np.ravel(stage.epsilon)[stage.column])
    np.testing.assert_allclose(implied, epsilon, rtol=1e-8, atol=1e-10)
    assert np.array_equal(np.bincount(stage.folds), [50, 150, 300])
    # Mutation: one coefficient per fold, each solving its own fold's score, differs.
    z, w = stage.residual_source, result.data.weights
    omega, q = stage.omega_observed, stage.initial_observed

    def score(e: float, mask: np.ndarray) -> float:
        return float(np.sum((w * omega * (z - expit(logit(q) + e * omega)))[mask]))

    per_fold = [
        brentq(score, -5.0, 5.0, args=(stage.residual_rows & (stage.folds == f),)) for f in range(3)
    ]
    assert abs(score(epsilon, stage.residual_rows)) < 1e-8 * stage.residual_rows.sum()
    assert max(abs(e - epsilon) for e in per_fold) > 1e-3


# ------------------------------------------------------------------ T-D10


# ------------------------------------------------------------------ T-MTP-LABEL


#: The dose law lies in [0.2, 3.8], so a shift by 0.5 and the map 0.9 a stay inside.
DOSE_SUPPORT = Support(0.0, 5.0)


def _mapped(lower: Any = -INF, upper: Any = INF) -> Piece:
    return Piece(lower, upper, lambda a, h: 0.9 * a, lambda b, h: b / 0.9, lambda b, h: 1 / 0.9)


def _pieces(*pieces: Piece) -> ModifiedPolicy:
    return ModifiedPolicy("pieces", pieces=pieces, policy_kind="known")


LABEL_FIXTURES: dict[str, tuple[Callable[[], Any], Any, str | None]] = {
    "covering piece": (lambda: _pieces(_mapped()), DOSE_SUPPORT, None),
    "identity and mapped": (
        lambda: _pieces(Piece(-INF, 2.0), _mapped(2.0, INF)),
        DOSE_SUPPORT,
        _support.POLICY_BREAKPOINT_REASON,
    ),
    "narrower piece": (
        lambda: _pieces(_mapped(0.1, 3.9)),
        DOSE_SUPPORT,
        _support.POLICY_UNCHECKED_REASON,
    ),
    "infinite support": (
        lambda: _pieces(_mapped()),
        Support(-INF, INF),
        _support.POLICY_UNCHECKED_REASON,
    ),
    "no support": (lambda: _pieces(_mapped()), None, _support.POLICY_UNCHECKED_REASON),
    "callable bound": (
        lambda: _pieces(_mapped(lambda h: np.zeros(len(h)), INF)),
        DOSE_SUPPORT,
        _support.POLICY_UNCHECKED_REASON,
    ),
    "uncapped shift": (
        lambda: Shift(0.5, cap=None),
        DOSE_SUPPORT,
        _support.POLICY_UNBOUNDED_REASON,
    ),
    "capped shift": (
        lambda: Shift(0.5, cap=3.5),
        DOSE_SUPPORT,
        _support.POLICY_BREAKPOINT_REASON,
    ),
    "piecewise": (
        lambda: Piecewise(
            pieces=((-INF, 2.0, Shift(0.5, cap=None)), (2.0, INF, Shift(0.0, cap=None)))
        ),
        DOSE_SUPPORT,
        _support.POLICY_BREAKPOINT_REASON,
    ),
}


def _classification(result: Any) -> Any:
    return _support.classify(result.estimator, result.data, result.config.estimands)


@cache
def _covering_row() -> Any:
    """A synthetic row keyed on the covering piece's direct fit, limited by the conditions."""
    policy, support, _ = LABEL_FIXTURES["covering piece"]
    classification = _classification(
        _dose_fit(policy(), support, representer=DirectRiesz(penalty=0.5))
    )
    return _support.SupportRow(
        id="synthetic.direct_mtp",
        key=classification.key,
        kinds=frozenset({"point", "wald"}),
        evidence=("synthetic",),
        cells=("synthetic",),
        limits=(DIRECT_SUPPORT_CONDITION, DIRECT_POLICY_CONDITION),
    )


@pytest.mark.parametrize("name", list(LABEL_FIXTURES))
def test_the_direct_policy_label(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    row = _covering_row()
    rows = _support.registered_rows()
    monkeypatch.setattr(_support, "registered_rows", lambda: (*rows, row))
    policy, support, reason = LABEL_FIXTURES[name]
    result = _dose_fit(policy(), support, representer=DirectRiesz(penalty=0.5))
    options = dict(_classification(result).key.options)
    assert options["representer"] == "direct"
    assert options["policy_form"] == ("single_covering_piece" if reason is None else "other")
    (estimate,) = result.estimates.values()
    if reason is None:
        assert estimate.support.label == "supported"
        assert estimate.support.row == row.id
        assert DIRECT_SUPPORT_CONDITION in estimate.support.limits
    else:
        assert estimate.support.label == "experimental"
        assert reason[0].upper() + reason[1:] in estimate.support.reason


@pytest.mark.parametrize("name", ["covering piece", "no support", "uncapped shift", "piecewise"])
def test_the_analytic_policy_label_is_the_shipped_one(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    row = _covering_row()
    rows = _support.registered_rows()
    monkeypatch.setattr(_support, "registered_rows", lambda: (*rows, row))
    policy, support, _ = LABEL_FIXTURES[name]
    treatment = {"treatment_learner": LogisticRegression(max_iter=1000)}
    analytic = _dose_fit(policy(), support, representer=AnalyticRepresenter(), **treatment)
    assert "policy_form" not in dict(_classification(analytic).key.options)
    design: dict[str, Any] = {"treatment": "D", "treatment_kind": "continuous"}
    if support is not None:
        design["treatment_support"] = support
    study = CausalStudy(
        _dose_law(400, 15),
        design=PointTreatment(outcome="Y", adjustment=("W1", "W2"), **design),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shipped = study.identify(ModifiedTreatmentPolicy([policy()])).estimate(
            method="tmle",
            outcome_learner=LogisticRegression(max_iter=1000),
            random_state=0,
            n_folds=5,
            **treatment,
        )
    for name_, estimate in analytic.estimates.items():
        assert estimate.support.label == shipped.estimates[name_].support.label
        assert estimate.support.row == shipped.estimates[name_].support.row


# ------------------------------------------------------------------ B1: a problem with no minimizer


@pytest.mark.parametrize(
    ("gram", "moment", "edge"),
    [
        ([[1.0, 0.0], [0.0, 0.0]], [1.0, 0.5], 0.5),
        ([[1.0, 1.0], [1.0, 1.0]], [1.0, 0.7], 0.15),
    ],
    ids=["zero column with a moment", "repeat that differs at the intervention state"],
)
def test_a_problem_is_bounded_exactly_when_its_penalty_covers_the_moment(
    gram: Any, moment: Any, edge: float
) -> None:
    """Along ``v`` with ``G v = 0`` the loss falls when ``M' v > sum r |v|``: here at ``edge``.

    The second case's direction ``(1, -1)`` has ``M' v = 0.3`` against ``2 r``, and the solver
    itself diverges below the edge, so the test and the solve agree on both sides.
    """
    g, m = np.array(gram), np.array(moment)
    for r, expected in ((0.9 * edge, False), (1.1 * edge, True)):
        assert bounded(g, m, np.full(2, r)) is expected
        solve = min_distance.coordinate_descent(g, m, np.full(2, r), max_sweeps=2_000)
        if expected:
            gradient = g @ solve.rho - m
            assert solve.converged and np.all(np.abs(gradient) <= r + 1e-9)
        else:
            gradient = g @ solve.rho - m
            assert not (solve.converged and np.all(np.abs(gradient) <= r + 1e-9))


def test_a_moment_in_the_range_is_bounded_at_any_penalty() -> None:
    assert bounded(np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([1.0, 1.0]), np.zeros(2))
    assert bounded(np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([1.0, 0.0]), np.zeros(2))


def test_a_dictionary_wider_than_the_cell_is_fitted_where_its_penalty_bounds_it() -> None:
    """With more columns than cell rows the small grid values are unbounded, not the fit.

    Three continuous covariates, 300 rows and two outer folds leave an inner fold's cell
    fewer rows than the 65 columns: the smallest ``c1`` of some inner folds has no minimizer
    and takes an infinite loss, a bounded one is chosen, and every solve converges.
    """
    frame = make_binary_outcome(n=300, seed=1)[0]
    result = _fit(frame, adjustment=("W1", "W2", "W3"), n_folds=2)
    fits = [fit for member in result.stacks[0][0].direct.members for fit in member.fits]
    assert any(math.isinf(loss) for fit in fits for loss in fit.losses)
    assert all(math.isfinite(fit.losses[fit.grid.index(fit.c1)]) for fit in fits)
    assert all(fit.converged for fit in fits)
    assert result.estimates["ate"].inference != "riesz_score_unsolved"


def _empty_level_law(n: int = 800) -> pd.DataFrame:
    """``W1`` binary with ``P(A = 1 | W1 = 1) = 0``: the treated cell never holds ``W1 = 1``."""
    rng = np.random.default_rng(23)
    w1 = (rng.uniform(size=n) < 0.5).astype(float)
    w2 = rng.uniform(-1, 1, n)
    a = np.where(w1 == 1.0, 0.0, (rng.uniform(size=n) < 0.5).astype(float))
    y = (rng.uniform(size=n) < expit(0.3 * a + w2)).astype(float)
    return pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Y": y})


@pytest.mark.parametrize("tuning", ["theorem", "appendix"])
def test_a_level_the_cell_never_holds_is_refused_before_its_solve(
    tuning: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The untreated member has a minimizer and may be solved; no unbounded problem is."""
    descent = min_distance.coordinate_descent

    def spy(gram: Any, moment: Any, penalties: Any, *args: Any, **kwargs: Any) -> Any:
        if not min_distance.bounded(gram, moment, penalties):
            pytest.fail("an unbounded problem was solved")
        return descent(gram, moment, penalties, *args, **kwargs)

    monkeypatch.setattr(min_distance, "coordinate_descent", spy)
    with pytest.raises(CleverlyError, match=r"member '1' at stage 0 \(paper stage 1\)"):
        _fit(_empty_level_law(), CounterfactualMean(), representer=DirectRiesz(tuning=tuning))


def test_a_solve_at_its_sweep_limit_warns_and_withholds(monkeypatch: pytest.MonkeyPatch) -> None:
    descent = min_distance.coordinate_descent

    def capped(*args: Any, **kwargs: Any) -> Any:
        return descent(*args, **(kwargs | {"max_sweeps": 1}))

    monkeypatch.setattr(min_distance, "coordinate_descent", capped)
    frame, _ = _arm_law(400, 24)
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    )
    with pytest.warns(ConvergenceWarning, match="coordinate-descent sweeps"):
        result = study.identify(ATE()).estimate(
            method="riesz_tmle",
            outcome_learner=LogisticRegression(max_iter=1000),
            random_state=0,
            n_folds=5,
        )
    assert result.estimates["ate"].inference == "riesz_score_unsolved"
    assert not all(fit.converged for m in result.stacks[0][0].direct.members for fit in m.fits)


@pytest.mark.parametrize("scheduled", [False, True])
def test_a_penalty_search_warning_alone_does_not_withhold_inference(
    monkeypatch: pytest.MonkeyPatch,
    scheduled: bool,
) -> None:
    """Review 2, m2: only the chosen outer solve determines whether the score is solved.

    ``fit_members`` runs each member's path per inner fold, then its outer path. Capping the inner
    paths' solves at one sweep leaves every outer solve exact.
    """
    path, descent = min_distance._path, min_distance.coordinate_descent
    fit = direct_module.fit_members

    def capped(*args: Any, **kwargs: Any) -> Any:
        return descent(*args, **(kwargs | {"max_sweeps": 1}))

    def inner_capped(*args: Any, **kwargs: Any) -> Any:
        calls = []

        def counted(*path_args: Any, **path_kwargs: Any) -> Any:
            calls.append(1)
            # Each member runs its inner paths, then its outer one.
            if (len(calls) - 1) % (kwargs["inner_folds"] + 1) == kwargs["inner_folds"]:
                return path(*path_args, **path_kwargs)
            with monkeypatch.context() as inner:
                inner.setattr(min_distance, "coordinate_descent", capped)
                return path(*path_args, **path_kwargs)

        with monkeypatch.context() as outer:
            outer.setattr(min_distance, "_path", counted)
            return fit(*args, **kwargs)

    monkeypatch.setattr(direct_module, "fit_members", inner_capped)
    frame, _ = _arm_law(400, 24)
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    )
    with pytest.warns(ConvergenceWarning) as caught:
        result = study.identify(ATE()).estimate(
            method="riesz_tmle",
            representer=DirectRiesz(dictionary=Sieve(_tensor(3, 3), _step) if scheduled else None),
            outcome_learner=LogisticRegression(max_iter=1000),
            random_state=0,
            n_folds=5,
        )
    estimate = result.estimates["ate"]
    if scheduled:
        assert estimate.inference == FIXED
    else:
        assert estimate.supplies_inference
    texts = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    assert any(
        "penalty search" in t and "warning alone does not withhold inference" in t for t in texts
    )
    assert not any("withheld" in t for t in texts)
    fits = [fit for m in result.stacks[0][0].direct.members for fit in m.fits]
    assert all(fit.converged for fit in fits)
    assert not any(fit.selection_converged for fit in fits)


def _wide_moments(p: int = 300, rows: int = 80) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A dictionary wider than its cell: ``rows`` cell rows of ``p`` columns, among more rows."""
    rng = np.random.default_rng(5)
    n = 4 * rows
    observed = rng.standard_normal((n, p))
    observed[rows:] = 0.0
    intervened = rng.standard_normal((n, p))
    return observed, intervened, np.ones(n)


def test_a_theorem_path_on_a_wide_dictionary_solves_at_most_one_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review 2, m1: a uniform penalty reads ``t_1 / r`` from one program per training set.

    Each grid value used to solve its own program over all ``p`` columns: 2 to 120 s each
    at ``p`` from 1,024 to 2,048, hundreds of times per fit.
    """
    calls = []
    program = min_distance.linprog

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return program(*args, **kwargs)

    monkeypatch.setattr(min_distance, "linprog", counted)
    observed, intervened, weights = _wide_moments()
    blocks = Blocks(
        ArraySource(observed, intervened), np.zeros(observed.shape[0], dtype=int), 1, cache=False
    )
    problem = FoldMoments.accumulate(blocks, weights, low=False).training(None)
    fits = min_distance._path(problem, min_distance.GRID, c2=0.1)
    assert fits
    assert len(calls) <= 1


def test_the_reduced_program_and_its_certificates_agree_with_the_full_program() -> None:
    """The rank-reduced program and the certificates decide as the ``p``-column program does."""
    from scipy.optimize import linprog

    observed, intervened, weights = _wide_moments(60, 20)
    gram, moment = moments(observed, intervened, weights)
    test = min_distance.Boundedness(gram, moment)
    p = moment.size
    rng = np.random.default_rng(8)
    decided = set()
    for r in np.geomspace(1e-3, 10.0, 25):
        penalties = r * rng.uniform(0.5, 1.5, p)
        full = linprog(
            np.r_[np.zeros(p), 1.0],
            A_ub=np.block([[-gram, -penalties[:, None]], [gram, -penalties[:, None]]]),
            b_ub=np.r_[-moment, moment],
            bounds=[(None, None)] * p + [(0.0, None)],
            method="highs",
        )
        assert full.status == 0
        if abs(full.x[-1] - 1.0) < 1e-4:
            continue
        expected = bool(full.x[-1] <= 1.0)
        assert test(penalties) is expected
        decided.add(expected)
    assert decided == {True, False}


def test_a_failed_program_is_a_failure_not_an_unbounded_problem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review 2, m1: a solver status other than 0 decides nothing and says so."""

    class Failed:
        status, message, x = 4, "numerical difficulties", np.array([np.nan])

    monkeypatch.setattr(min_distance, "linprog", lambda *args, **kwargs: Failed())
    gram, moment = np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([1.0, 0.7])
    with pytest.raises(CleverlyError, match="did not finish"):
        bounded(gram, moment, np.array([0.14, 0.16]))


# ------------------------------------------------------------------ M1: T-CF and T-DMAP


def test_an_arm_representer_is_zero_at_every_other_arm_state() -> None:
    representer = _ate().stacks[0][0].direct
    for member in representer.members:
        for state, values in member.at.items():
            if state != member.level:
                assert np.all(values == 0.0)
        assert np.max(np.abs(member.alpha_star)) > 0.5


def test_the_direct_ate_is_its_longhand_targeted_plug_in() -> None:
    # Each arm's targeted plug-in moves by its own coefficient and representer only; a
    # representer read at the wrong arm (cell_at returning 1) moves the other arm's plug-in.
    result = _ate()
    psi = 0.0
    for stage in result.stacks[0]:
        epsilon = float(np.ravel(stage.epsilon)[stage.column])
        longhand = expit(logit(stage.initial_plugin) + epsilon * stage.alpha_star)
        np.testing.assert_allclose(stage.targeted_plugin, longhand, rtol=0, atol=1e-12)
        psi += (1.0 if stage.level == 1.0 else -1.0) * float(np.mean(longhand))
    assert result.estimates["ate"].psi == pytest.approx(psi, abs=1e-12)


@cache
def _two_shifts() -> Any:
    policies = [Shift(0.5, cap=None, name="up"), Shift(-0.2, cap=None, name="down")]
    design = {"treatment": "D", "treatment_kind": "continuous", "treatment_support": DOSE_SUPPORT}
    return _fit(_dose_law(400, 15), ModifiedTreatmentPolicy(policies), design=design)


def test_reordering_the_policies_reorders_the_direct_representers() -> None:
    """Each policy member draws the stage's one inner split, so policy order is immaterial.

    Before X155-F3 the second policy drew another inner split and its mean moved.
    """
    design = {"treatment": "D", "treatment_kind": "continuous", "treatment_support": DOSE_SUPPORT}
    up, down = Shift(0.5, cap=None, name="up"), Shift(-0.2, cap=None, name="down")
    frame = _dose_law(400, 15)
    forward = _fit(frame, ModifiedTreatmentPolicy([up, down]), design=design)
    backward = _fit(frame, ModifiedTreatmentPolicy([down, up]), design=design)
    psi = {name: estimate.psi for name, estimate in forward.estimates.items()}
    assert psi
    for name, estimate in backward.estimates.items():
        assert estimate.psi == pytest.approx(psi[name], abs=1e-9)


def test_a_policy_representer_is_read_at_each_policy_state() -> None:
    result = _two_shifts()
    representer = result.stacks[0][0].direct
    ratio, ratio_at = result.nuisance.policies.ratio, result.nuisance.policies.ratio_at
    levels = representer.history.levels
    for k, member in enumerate(representer.members):
        assert np.array_equal(ratio[:, k], representer.evaluate(member.level))
        for s, state in enumerate(levels):
            assert np.array_equal(ratio_at[:, s, k], representer.evaluate(member.level, state))
        # Nonzero witnesses: the shifted dose differs from the observed one, and the two
        # policies' states differ, so an unshifted or a swapped state moves the block.
        assert np.max(np.abs(member.alpha_star - member.alpha)) > 1e-3
        other = levels[1 - k]
        assert np.max(np.abs(member.at[other] - member.alpha_star)) > 1e-3


def _population_arms() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A finite law over ``W1, W2, A`` in ``{0, 1}``: rows, weights, ``A`` and ``g``."""
    cells = np.array([(w1, w2, a) for w1 in (0, 1) for w2 in (0, 1) for a in (0, 1)], dtype=float)
    p_w = np.array([0.2, 0.3, 0.35, 0.15])[(2 * cells[:, 0] + cells[:, 1]).astype(int)]
    g = expit(-0.4 + 0.9 * cells[:, 0] - 0.7 * cells[:, 1] + 0.5 * cells[:, 0] * cells[:, 1])
    weight = p_w * np.where(cells[:, 2] == 1.0, g, 1.0 - g)
    return cells[:, :2], weight / weight.sum(), cells[:, 2], g


def _saturated_solve(observed: np.ndarray, star: np.ndarray, weights: np.ndarray) -> Any:
    gram, moment = moments(observed, star, weights)
    rho = np.linalg.lstsq(gram, moment, rcond=None)[0]
    return observed @ rho, star @ rho


def test_the_population_solve_on_a_saturated_dictionary_returns_the_arm_representer() -> None:
    history, weights, a, g = _population_arms()
    saturated = Tensor(Indicators("W1", (0, 1)), Indicators("W2", (0, 1)))
    rows = np.ones(a.size, dtype=bool)
    dictionary = fit_dictionary(
        saturated, history, rows, names=("W1", "W2"), declared_continuous=(False, False), n_max=8
    )
    assert dictionary.kind == "saturated"
    cells = {0.0: (a == 0.0).astype(float), 1.0: (a == 1.0).astype(float)}
    history_record = direct_module.PointHistory(
        ("W1", "W2"),
        history,
        (False, False),
        (0.0, 1.0),
        ("0", "1"),
        {0.0: history, 1.0: history},
        cells,
        False,
    )
    for level in (0.0, 1.0):
        observed = direct_module._columns(dictionary, history_record, level, None, np.arange(8))
        star = direct_module._columns(dictionary, history_record, level, level, np.arange(8))
        pi = g if level == 1.0 else 1.0 - g
        alpha, alpha_star = _saturated_solve(observed, star, weights)
        np.testing.assert_allclose(alpha, cells[level] / pi, rtol=0, atol=1e-12)
        np.testing.assert_allclose(alpha_star, 1.0 / pi, rtol=0, atol=1e-12)
        # Mutation: m evaluated at the observed state returns another alpha.
        wrong, _ = _saturated_solve(observed, observed, weights)
        assert np.max(np.abs(wrong - cells[level] / pi)) > 1e-3


def test_the_population_solve_on_a_saturated_dictionary_returns_the_policy_ratio() -> None:
    # D in {0, 1, 2} and the bijection d(a) = (a + 1) mod 3, so alpha_0(b, w) is
    # P(A = d^{-1}(b) | w) / P(A = b | w).
    rows = np.array([(w, d) for w in (0, 1) for d in (0, 1, 2)], dtype=float)
    p_a = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    w_of, d_of = rows[:, 0].astype(int), rows[:, 1].astype(int)
    weights = np.array([0.4, 0.6])[w_of] * p_a[w_of, d_of]
    shifted = np.column_stack([rows[:, 0], (rows[:, 1] + 1) % 3])
    dictionary = fit_dictionary(
        Tensor(Indicators("W1", (0, 1)), Indicators("D", (0, 1, 2))),
        rows,
        np.ones(6, dtype=bool),
        names=("W1", "D"),
        declared_continuous=(False, True),
        n_max=6,
    )
    record = direct_module.PointHistory(
        ("W1", "D"), rows, (False, True), (0.0,), ("up",), {0.0: shifted}, {0.0: np.ones(6)}, True
    )
    observed = direct_module._columns(dictionary, record, 0.0, None, np.arange(6))
    star = direct_module._columns(dictionary, record, 0.0, 0.0, np.arange(6))
    alpha, _ = _saturated_solve(observed, star, weights)
    truth = p_a[w_of, (d_of - 1) % 3] / p_a[w_of, d_of]
    np.testing.assert_allclose(alpha, truth, rtol=0, atol=1e-12)
    # Mutation: the unshifted dose at the intervention state gives alpha = 1.
    unshifted, _ = _saturated_solve(observed, observed, weights)
    assert np.max(np.abs(unshifted - truth)) > 1e-3


def test_the_default_codes_are_the_sorted_joint_levels_of_the_training_rows() -> None:
    """The array-held levels code each row as the sorted Python tuples did (X155-F5).

    Three binary columns (one of them ``{0, 2}`` with some ``-0.0``) beside one continuous
    column. Each row's code is its joint level's rank among the training rows'
    sorted distinct levels; a level held only off the training rows is unknown, zero on
    every crossed column.
    """
    rng = np.random.default_rng(5)
    n = 600
    history = np.column_stack(
        [
            rng.normal(size=n),
            rng.integers(0, 2, n),
            rng.integers(0, 2, n),
            rng.choice([0.0, 2.0], n),
        ]
    ).astype(float)
    history[:5, 3] = -0.0
    rows = np.ones(n, dtype=bool)
    rows[history[:, 1] + history[:, 2] + history[:, 3] == 4.0] = False  # (1, 1, 2) unseen
    names = ("W1", "B1", "B2", "C")
    dictionary = fit_dictionary(
        None, history, rows, names=names, declared_continuous=(True, False, False, False), n_max=n
    )
    reference = sorted({tuple(float(v) + 0.0 for v in row) for row in history[rows][:, 1:]})
    assert isinstance(dictionary.levels, np.ndarray)
    assert [tuple(level) for level in dictionary.levels] == reference
    codes, known = dictionary._codes(history)
    lookup = {level: code for code, level in enumerate(reference)}
    expected = [lookup.get(tuple(float(v) + 0.0 for v in row), -1) for row in history[:, 1:]]
    assert np.array_equal(known, np.array(expected) >= 0)
    assert np.array_equal(codes[known], np.array(expected, dtype=float)[known])
    assert not known.all()
    assert np.all(dictionary.evaluate(history)[~known, 1:] == 0.0)
    # The appendix start reads each categorical column's training values.
    assert [list(values) for values in dictionary.column_values] == [[0, 1], [0, 1], [0, 2]]


def test_a_declared_dictionary_holds_no_joint_levels() -> None:
    """A declared dictionary never codes the joint levels, so a fold keeps none (X155-F5).

    On 20,000 rows of 30 binary columns nearly every row is its own joint level. The fold's
    dictionary held them as about 20 MB of Python tuples, four times the design, before any
    learner; it now holds the knots of the one continuous column and the per-column values.
    """
    rng = np.random.default_rng(0)
    n, k = 20_000, 30
    history = np.column_stack([rng.normal(size=n), rng.integers(0, 2, (n, k))]).astype(float)
    names = tuple(f"X{c}" for c in range(k + 1))
    dictionary = fit_dictionary(
        Linear(list(names)),
        history,
        np.ones(n, dtype=bool),
        names=names,
        declared_continuous=(False,) * (k + 1),
        n_max=n,
    )
    assert dictionary.levels.shape == (0, k)
    assert len(pickle.dumps(dictionary)) < history.nbytes / 20


# ------------------------------------------------------------------ M2: no propensity to report


def test_a_direct_fit_refuses_the_propensity_readers_with_its_own_record() -> None:
    result = _ate()
    for call, record in (
        (lambda: positivity_report(result), DIRECT_NO_PROPENSITY),
        (lambda: plotting.overlap(result), DIRECT_NO_PROPENSITY),
    ):
        with pytest.raises(CapabilityError) as raised:
            call()
        assert raised.value.refusal == record
        assert "NaturalCourseMean" not in str(raised.value)
    for mechanism in (None, True, False):
        assert truncation_refusal(result, mechanism) == DIRECT_NO_BOUND


def test_a_direct_fit_balances_its_arms_under_the_learned_representer() -> None:
    result = _ate()
    balance = covariate_balance(result)
    assert balance.representer and balance.cross_fitted and balance.limits is None
    stages = result.stacks[0]
    alpha = {float(stage.level): stage.alpha for stage in stages}
    treatment = result.data.treatment
    own = np.where(treatment == 1.0, alpha[1.0], alpha[0.0])
    frame = _arm_law(600, 0)[0]
    for row in balance.rows:
        column = frame[row.covariate].to_numpy(dtype=float)
        treated = np.average(column[treatment == 1.0], weights=own[treatment == 1.0])
        control = np.average(column[treatment == 0.0], weights=own[treatment == 0.0])
        assert row.mean_group_weighted == pytest.approx(treated, rel=1e-12)
        assert row.mean_rest_weighted == pytest.approx(control, rel=1e-12)
        # Mutation: the treated weighted by the control arm's representer at the control
        # state, the inverse odds of the wrong arm, moves the means.
        crossed = np.asarray(
            stages[0].alpha_star if stages[0].level == 0.0 else stages[1].alpha_star
        )
        wrong = np.average(column[treatment == 1.0], weights=crossed[treatment == 1.0])
        assert abs(wrong - treated) > 1e-6
    assert "learned Riesz representer" in str(balance.summary())
    for estimand in ("att", "atc"):
        with pytest.raises(DataError) as raised:
            covariate_balance(result, estimand=estimand)
        assert raised.value.refusal.reason is RefusalReason.DIFFERENT_ESTIMAND
    plotting.balance(result)


def test_an_analytic_representer_balance_is_the_propensity_balance() -> None:
    from cleverly.sensitivity.balance import _representer_balance

    result = _fit(
        _arm_law(600, 0)[0],
        representer=AnalyticRepresenter(),
        treatment_learner=LogisticRegression(max_iter=1000),
    )
    shipped = covariate_balance(result)
    stacked = _representer_balance(result, shipped.threshold)
    assert len(shipped.rows) == len(stacked.rows)
    for left, right in zip(shipped.rows, stacked.rows, strict=True):
        assert left.covariate == right.covariate
        assert right.smd_weighted == pytest.approx(left.smd_weighted, rel=1e-10, abs=1e-12)


# ------------------------------------------------------------------ m2, m3


def test_a_rare_arm_with_perfect_overlap_reads_no_tail() -> None:
    rng = np.random.default_rng(25)
    a = (rng.uniform(size=4000) < 0.05).astype(float)
    record = tails(a / 0.05, np.ones(a.size, dtype=bool), np.ones(a.size))
    assert record.ess_share == pytest.approx(1.0)
    assert not record.extreme


def test_every_fold_reads_the_whole_sample_column_kinds() -> None:
    # W3 holds a third value on four rows, all in fold 0: fold 0's training rows hold two.
    rng = np.random.default_rng(26)
    n = 200
    w3 = (rng.uniform(size=n) < 0.5).astype(float)
    assignment = np.arange(n) % 4
    w3[np.flatnonzero(assignment == 0)[:4]] = 2.0
    history = np.column_stack([rng.uniform(-1, 1, n), w3])
    dictionaries = direct_module.plan_dictionaries(
        ("W1", "W3"), history, (False, False), Folds(assignment, 4), DirectRiesz()
    )
    assert {d.continuous for d in dictionaries} == {(True, True)}


# ------------------------------------------------------------------ Training support lifetime


def _resident_bytes(*roots: Any) -> int:
    """Union of live array owners reached through stored fields, never sequence iteration."""
    seen: set[int] = set()
    spans: list[tuple[int, int]] = []

    def visit(value: Any) -> None:
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, np.ndarray):
            if isinstance(value.base, np.ndarray):
                visit(value.base)
                return
            assert value.flags.c_contiguous or value.flags.f_contiguous
            start = value.ctypes.data
            spans.append((start, start + value.nbytes))
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                visit(getattr(value, field.name))
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for child in value.values():
                visit(child)

    visit(roots)
    total = end = 0
    for lo, hi in sorted(spans):
        total += max(0, hi - max(end, lo))
        end = max(end, hi)
    return total


def test_support_meter_counts_only_distinct_allocations() -> None:
    x = np.arange(20.0)
    assert _resident_bytes(x[:1]) == x.nbytes
    assert _resident_bytes(x, x, x[2:], x[:-2], x.copy()) == 2 * x.nbytes
    # Separate ndarray roots with overlapping buffer intervals.
    assert (
        _resident_bytes(np.frombuffer(x.data, count=15), np.frombuffer(x.data, offset=40))
        == x.nbytes
    )


def _check_compact(rep: Any, *inputs: Any) -> None:
    resident = (rep.history, rep.train_rows, inputs)
    assert _resident_bytes(resident, rep.dictionaries) == _resident_bytes(resident)


@pytest.mark.parametrize(
    "n,width,selected,folds", [(241, 6, 1, 2), (300, 10, 5, 5), (1000, 100, 5, 10)]
)
def test_declared_dictionary_retains_no_sorted_payload(
    n: int, width: int, selected: int, folds: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cleverly.riesz import dictionary

    rng = np.random.default_rng(19)
    names = tuple(f"W{i}" for i in range(width))
    frame = pd.DataFrame(rng.uniform(-1, 1, (n, width)), columns=names)
    frame["A"] = rng.binomial(1, 0.5, n)
    frame["Y"] = rng.binomial(1, 0.5, n)
    effect = CausalStudy(
        frame, design=PointTreatment(treatment="A", outcome="Y", adjustment=names)
    ).identify(ATE())
    options = {
        "method": "riesz_tmle",
        "n_folds": folds,
        "random_state": 0,
        "outcome_learner": LogisticRegression(max_iter=1000),
        "representer": DirectRiesz(dictionary=Linear(list(names[:selected]))),
    }

    with monkeypatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore")

        def unexpected(*args: Any, **kwargs: Any) -> None:
            pytest.fail("declared theorem fit or replay sorted training support")

        patch.setattr(dictionary, "_sorted_column", unexpected)
        effect.planned_fits(**options)
        stages = effect.estimate(**options).stacks[0]
        rep = stages[0].direct
        assert all(s.direct is rep for s in stages)
        inputs = [frame[c].to_numpy(copy=False) for c in frame]
        _check_compact(rep, inputs)
        for s in stages:
            np.testing.assert_array_equal(rep.evaluate(s.level), s.alpha)
        _check_compact(rep, inputs)

    h = rep.history.observed
    assert tuple(rep.history.names) == names
    eager = []
    for fold, (d, rows) in enumerate(zip(rep.dictionaries, rep.train_rows, strict=True)):
        np.testing.assert_array_equal(rows, np.flatnonzero(rep.folds != fold))
        knots = tuple(np.sort(h[rows, c]) for c in range(width))
        eager.append(dataclasses.replace(d, knots=knots))
        assert len(d.knots) == width
        for k, expected in zip(d.knots, knots, strict=True):
            np.testing.assert_array_equal(k, expected)
    expected_bytes = 8 * sum(len(r) * width for r in rep.train_rows)
    assert _resident_bytes(eager) == expected_bytes
    if width == 100:
        assert expected_bytes == 7_200_000
        assert _resident_bytes([d.knots[selected:] for d in eager]) == 6_840_000
    if n % folds:
        assert len({len(r) for r in rep.train_rows}) > 1
    _check_compact(rep, inputs)
    with pytest.raises(AssertionError):
        _check_compact(dataclasses.replace(rep, dictionaries=tuple(eager)), inputs)


@pytest.mark.parametrize("declared", [True, False])
def test_metadata_peak_stays_below_a_masked_history(declared: bool) -> None:
    import tracemalloc

    from cleverly.riesz.dictionary import history_kinds

    h = np.random.default_rng(12).normal(size=(2000, 128))
    mask = h[:, 0] > -0.6
    names = tuple(f"W{i}" for i in range(h.shape[1]))
    flags = (declared,) * len(names)
    basis = Linear([names[0]])
    matrix = 8 * int(mask.sum()) * len(names)

    def peak(operation: Callable[[], Any]) -> int:
        tracing = tracemalloc.is_tracing()
        if not tracing:
            tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            baseline = tracemalloc.get_traced_memory()[0]
            operation()
            return tracemalloc.get_traced_memory()[1] - baseline
        finally:
            if not tracing:
                tracemalloc.stop()

    assert peak(lambda: h[mask]) >= matrix
    assert peak(lambda: history_kinds(h, mask, continuous=flags)) < matrix // 4
    assert (
        peak(
            lambda: fit_dictionary(
                basis,
                h,
                mask,
                names=names,
                declared_continuous=flags,
                n_max=len(h),
                metadata_only=True,
            )
        )
        < matrix // 4
    )
    levels = np.array([[0, 0, 0], [1, 1, 0], [1, 2, 0], [2, 3, 0]], dtype=float)
    assert history_kinds(
        levels, np.array([True, True, True, False]), continuous=(False, False, True)
    ) == (False, True, True)


@pytest.mark.parametrize("size", [None, 1, 5, 13])
def test_appendix_prefix_uses_history_order_and_training_ties(size: int | None) -> None:
    from types import SimpleNamespace

    owner = np.array(
        [[0, 0, 2, 0], [1, 0, 2, 1], [1, 1, 2, 1], [2, 0, 2, 0], [99, 1, 3, 2], [-99, 0, 2, 1]],
        dtype=float,
    )
    h = owner.view()
    query = np.array([[1, 1, 2, 0], [0.5, 0, 3, 1], [1.5, 1, 2, 0.5]])
    names = ("x", "b", "a", "z")
    rows = np.arange(4, dtype=np.int64)
    basis: Any = None
    if size == 1:
        basis = Linear(["z"])
    elif size is not None:
        basis = Sieve(Cosine(["z"], 16, domains={"z": (-1.0, 3.0)}), {1: size, 5: 16})
    meta = fit_dictionary(
        basis,
        h,
        np.arange(6) < 4,
        names=names,
        declared_continuous=(False, False, False, True),
        n_max=6,
        metadata_only=True,
    )
    with pytest.raises(ValueError):
        meta.evaluate(query)
    (d,) = direct_module._bind_dictionaries((meta,), SimpleNamespace(observed=h), [rows.view()])
    assert rows.flags.writeable and owner.flags.writeable and h.flags.writeable
    assert d.continuous == (True, False, False, True)
    expected = np.column_stack(
        [
            np.ones(3),
            *((h[rows, c] <= query[:, c, None]).mean(axis=1) for c in (0, 3)),
            query[:, 1] == 1,
        ]
    )
    np.testing.assert_array_equal(d.low_columns(query), expected)
    keep = low_size(d.n_columns)
    if size:
        assert keep == {1: 1, 5: 2, 13: 4}[size]
    working = d._working("appendix")
    np.testing.assert_array_equal(working.low_columns(query), expected[:, :keep])
    moved = dataclasses.replace(d, knots=tuple(k + 100 for k in d.knots))
    if keep > 1:
        assert not np.array_equal(moved._working("appendix").low_columns(query), expected[:, :keep])
    if size:
        np.testing.assert_array_equal(moved.evaluate(query), d.evaluate(query))
        np.testing.assert_array_equal(
            d.evaluate(query)[:, 1:], d.basis.evaluate({"z": query[:, 3]})
        )
    else:
        assert not np.array_equal(moved.evaluate(query), d.evaluate(query))
        assert not np.any(d.evaluate(query)[1, 1:])
    owner[0, 0] = 100
    with pytest.raises(ValueError, match="training data changed"):
        d.low_columns(query)


def test_support_hash_reads_only_one_bounded_column_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.riesz import dictionary

    h = np.arange(9001 * 4, dtype=float).reshape(-1, 4)
    sha = dictionary.sha256
    sizes = []

    class Count:
        def __init__(self) -> None:
            self.inner = sha()

        def update(self, chunk: memoryview) -> None:
            sizes.append(chunk.nbytes)
            self.inner.update(chunk)

        def digest(self) -> bytes:
            return self.inner.digest()

    monkeypatch.setattr(dictionary, "sha256", Count)
    assert dictionary._column_digest(h, 2) == sha(h[:, 2].tobytes()).digest()
    assert sum(sizes) == 8 * len(h) and max(sizes) <= 8 * 4096


@pytest.mark.parametrize("declared", [False, True])
def test_only_active_fold_support_is_live(monkeypatch: pytest.MonkeyPatch, declared: bool) -> None:
    import weakref

    from cleverly.riesz import _moments, dictionary
    from cleverly.riesz.diagnostics import direct_diagnostics

    gather = dictionary._sorted_column
    column_digest = dictionary._column_digest
    rows_digest = dictionary._rows_digest
    digests = []
    indices = []
    gathers = []
    live: list[tuple[int, Any]] = []

    def gather_spy(h: Any, rows: Any, c: int) -> Any:
        assert all(ref() is None or owner == id(rows) for owner, ref in live)
        k = gather(h, rows, c)
        assert k.flags.owndata and k.flags.c_contiguous
        gathers.append((id(rows), c))
        live.append((id(rows), weakref.ref(k)))
        return k

    def digest_spy(h: Any, c: int) -> bytes:
        digests.append(c)
        return column_digest(h, c)

    def rows_spy(rows: Any) -> bytes:
        indices.append(id(rows))
        return rows_digest(rows)

    monkeypatch.setattr(dictionary, "_sorted_column", gather_spy)
    monkeypatch.setattr(dictionary, "_column_digest", digest_spy)
    monkeypatch.setattr(dictionary, "_rows_digest", rows_spy)
    monkeypatch.setattr(_moments, "_BLOCK_ROWS", 17)
    monkeypatch.setattr(_moments, "_NO_CACHE", True)
    basis = Cosine(["W2"], 5, domains={"W2": (-1.0, 1.0)}) if declared else None
    result = _fit(
        _arm_law(300, 3)[0],
        n_folds=2,
        representer=DirectRiesz(dictionary=basis, tuning="appendix", penalty=1.25),
    )
    rep = result.stacks[0][0].direct
    ids = list(map(id, rep.train_rows))
    # Solve, predict jointly, then two members' diagnostic traversals (two passes each).
    passes = 1 if declared else 4
    order = [(i, c) for i in ids for c in range(1 if declared else 2)]
    assert gathers and Counter(gathers) <= Counter(order * passes)
    # Each sort first checks that its column is unchanged.
    assert digests == [0, 1] + [c for _, c in gathers]
    assert set(indices) == set(ids)
    assert all(ref() is None for _, ref in live)
    gathers.clear()
    rep.evaluate(1.0)
    direct_diagnostics(rep, 1.0, result.data.weights)
    # A declared dictionary sorts nothing on replay.
    assert Counter(gathers) <= Counter([] if declared else order * 2)
    assert all(ref() is None for _, ref in live)
    digests.clear()
    indices.clear()
    rep.dictionaries[0].knots[-1]
    assert digests == [1] and indices == ids[:1]


def test_scheduled_tensor_still_reads_raw_values() -> None:
    h = np.random.default_rng(69).uniform(-1, 1, size=(100, 2))
    names = ("W1", "W2")
    sieve = Sieve(Tensor(COSINES["W1"], COSINES["W2"]), _growing)
    d = fit_dictionary(
        sieve,
        h,
        np.arange(len(h)) % 2 == 0,
        names=names,
        declared_continuous=(False, False),
        n_max=100,
    )
    assert d.kind == "fixed" and not d.default
    working = d._working("theorem")
    assert len(working.knots) == 0
    np.testing.assert_array_equal(
        working.evaluate(h)[:, 1:], sieve.at(50).evaluate({"W1": h[:, 0], "W2": h[:, 1]})
    )


def test_zero_mass_tail() -> None:
    w = np.r_[np.ones(100), np.zeros(901)]
    assert tails(np.ones_like(w), w >= 0, w) == tails(np.ones_like(w), w > 0, w)


def test_zero_mass_direction() -> None:
    from cleverly.riesz.targeting import StageName, check_direction
    from cleverly.utils.bounds import OutcomeFloor

    w = np.array([-0.0, np.nextafter(0.0, 1.0), 1.0])
    with pytest.raises(CleverlyError, match="zero on every residual row"):
        check_direction(
            np.array([[1.0], [0.0], [0.0]]),
            np.ones(3),
            w,
            w >= 0,
            members=["a"],
            stage=StageName(0, 1),
            kind="linear",
            floor=OutcomeFloor.fixed(0.99),
        )


@pytest.mark.parametrize(
    "strategy", [DirectRiesz(), DirectRiesz(tuning="appendix"), DirectRiesz(penalty=0.75)]
)
def test_zero_mass_training(strategy: DirectRiesz) -> None:
    data = _arm_law(400, 17)[0]
    data["wt"] = (np.arange(len(data)) % 5 != 0).astype(float)
    rep = _fit(data, design={"weights": "wt"}, representer=strategy, n_folds=2).stacks[0][0].direct
    for i, train in enumerate(rep.train_rows):
        np.testing.assert_array_equal(
            train, np.flatnonzero((rep.folds != i) & (data.wt.to_numpy() > 0))
        )
        assert rep.dictionaries[i].n_train == len(train)
        for member in rep.members:
            fit = member.fits[i]
            assert fit.n_train == len(train)
            if fit.inner_folds is not None:
                assert len(fit.inner_folds) == len(train)
                assert fit.inner_sizes == tuple(
                    int(np.sum(fit.inner_folds != j)) for j in range(strategy.inner_folds)
                )


def test_zero_mass_dictionary_support() -> None:
    from cleverly.riesz.dictionary import _ecdf

    folds = Folds(np.repeat([0, 1], 4), 2)
    x = np.array([[1, 0], [2, 1], [3, 1], [4, 0], [1, 0], [1, 1], [3, 1], [0, 2]], dtype=float)
    keep = np.arange(8) < 7
    d, _ = direct_module.plan_dictionaries(
        ("W1", "W2"), x, (False, False), folds, DirectRiesz(), positive=keep
    )
    assert d.continuous == (True, False)
    np.testing.assert_array_equal(d.levels[:, 0], [0, 1])
    np.testing.assert_array_equal(d.knots[0], [1, 1, 3])
    assert _ecdf(d.knots[0], np.array([1.0]))[0] == 2 / 3
    with pytest.raises(
        DataError, match="No positive-weight moment rows in outer training fold 0 at stage 0"
    ):
        direct_module.plan_dictionaries(
            ("W1", "W2"), x, (False, False), folds, DirectRiesz(), positive=folds.assignment == 0
        )
    with pytest.raises(CleverlyError, match="holds 4 units"):
        min_distance.inner_assignment(np.arange(4), 5, np.random.default_rng(123))


def test_zero_mass_capacity() -> None:
    folds = Folds(np.repeat([0, 1], 3125), 2)
    x = np.arange(12500, dtype=float).reshape(-1, 2)
    keep = np.arange(6250) % 3125 != 0
    args = (("W1", "W2"), x, (True, True), folds)
    for mask, terms, width in [(keep, 4, 17), (None, 5, 26)]:
        d, _ = direct_module.plan_dictionaries(*args, DirectRiesz(), positive=mask)
        assert (d.terms, d.n_columns) == (terms, width)
    seen = []

    def size(n: int) -> int:
        seen.append(n)
        return 3

    direct_module.plan_dictionaries(
        *args, DirectRiesz(dictionary=Sieve(_tensor(4, 4), size)), positive=keep
    )
    assert seen and set(seen) == {3124}
    assert inflation(1000) == 1 < inflation(1001)


def test_zero_mass_clips() -> None:
    from cleverly.riesz.diagnostics import clipping
    from cleverly.utils.bounds import OutcomeFloor

    x = np.array([0.0, 0.5, 1.0, 0.0])
    positive = np.array([True, True, True, False])
    shares = clipping(
        x, x, x, np.array([True, True, False, True]), OutcomeFloor.fixed(0.99), positive=positive
    )
    assert shares.observed == shares.outcome == 0.5
    assert shares.plugin == 2 / 3


def test_zero_mass_validation_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.riesz import diagnostics

    rep = _ate().stacks[0][0].direct
    w = (rep.folds != 0).astype(float)
    seen = []

    def balance(_rep: Any, fold: int, *args: Any) -> float:
        seen.append(fold)
        return 100.0 if fold == 0 else 0.5

    monkeypatch.setattr(diagnostics, "_streamed_balance", balance)
    assert diagnostics.direct_diagnostics(rep, rep.members[0].level, w).balance == 0.5
    assert 0 not in seen and seen


def test_zero_mass_mar_cell_moments() -> None:
    history, mass, arm, _ = _population_arms()
    x = np.repeat(history, 2, axis=0)
    w = np.repeat(mass, 2) * np.tile([0.75, 0.25], len(mass))
    observed = np.tile([True, False], len(mass))
    follower = (np.repeat(arm, 2) == 1) & observed
    x = np.vstack([x, [2.0, 2.0]])
    w = np.r_[w, -0.0]
    follower = np.r_[follower, True]
    d, _ = direct_module.plan_dictionaries(
        ("W1", "W2"),
        np.tile(x, (2, 1)),
        (False, False),
        Folds(np.repeat([0, 1], len(x)), 2),
        DirectRiesz(),
        positive=np.tile(w > 0, 2),
    )
    rows = w > 0
    star = d.evaluate(x[rows])
    alpha, _ = _saturated_solve(star * follower[rows, None], star, w[rows])
    for i in np.flatnonzero(rows & follower):
        cell = (x == x[i]).all(axis=1)
        assert alpha[i] == pytest.approx(w[cell].sum() / w[cell & follower].sum())
