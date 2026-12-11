"""Survivals that underflow in the continuous-time longitudinal node (X131).

A node's value :math:`Z^p_k(u)` is a quotient over the segment survival :math:`S_k(u)`.  Where
:math:`S_k` underflows to zero with every exit factor positive, the old guard substituted the
visit value, and where :math:`S_k` is subnormal the quotient kept few digits.  The engine now
computes a *deep* cell's value by the recurrence of
:mod:`cleverly.survival._longitudinal_targeting`, and keeps the guard after a certain exit.

Every witness asserts its own precondition, and that ``_main_node_curves`` or
``_main_node_direction`` (frozen copies of the functions before the fix) misses the exact value,
so each one fails on the old code.  The exact values are :class:`~fractions.Fraction`
evaluations of the survival's own factors ``1 - exits.sum(axis=0)``.  The rows of W1c and the
ordinary rows must equal the old functions byte for byte.  The mutation controls of the plan
(``rows/X131/plan-fix-underflow-longitudinal.md`` rev 3, M1-M9) each fail a named test here.
"""

from __future__ import annotations

import warnings
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator

from cleverly.exceptions import DataError
from cleverly.survival import ContinuousLongitudinalTMLE, CoxHazard
from cleverly.survival import _longitudinal_targeting as T
from cleverly.survival._targeting import tail_ratio
from tests.unit._continuous_longitudinal_support import CT_COLUMNS, handed, simulate_ct

pytestmark = pytest.mark.xdist_group("continuous_longitudinal_underflow")

CERTAIN = 2.0**-48


# --------------------------------------------------------------------- the code before the fix


def _main_node_curves(problem: Any, state: Any) -> Any:
    """``node_curves`` as it stood before the fix, the guard alone."""
    exits = state.exits
    _E, c, M = exits.shape
    P = problem.n_targets
    mask = T._mask(problem, M)
    survival = np.cumprod(1.0 - exits.sum(axis=0), axis=-1)
    before = T._before(survival)
    visit_value = np.zeros((P, c, M))
    incidence = nu = bin_survival = None
    if problem.has_visit:
        bin_survival, nu = T.continuation_curves(state.continuation)
        incidence = T._incidence(nu, problem.cause, problem.tau_bin)
        visit_value[:, :, problem.visit_grid] = incidence * mask[:, None, problem.visit_grid]
    values = np.empty((P, c, M))
    start = np.empty((c, P))
    with np.errstate(divide="ignore", invalid="ignore"):
        for p in range(P):
            gain = exits[problem.cause[p]] * mask[p][None, :]
            if problem.has_visit:
                gain = gain + visit_value[p] * exits[-1]
            weighted = before * gain
            start[:, p] = weighted.sum(axis=1)
            z = T._after(weighted) / survival
            values[p] = np.where(survival > 0, z, visit_value[p])
    return T._Parts(survival, values, visit_value, start, incidence, nu, bin_survival)


def _main_rest(problem: Any, state: Any, parts: Any) -> list[Any]:
    """The bins' quotient ``rest`` of each target, as ``node_direction`` formed it before."""
    lam = state.continuation
    B = lam.shape[-1]
    before = T._before(parts.bin_survival)
    out = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for p in range(problem.n_targets):
            inside = (np.arange(B) <= problem.tau_bin[p]).astype(float)
            later = T._after(before * lam[problem.cause[p]] * inside[None, None, :])
            out.append(np.where(parts.bin_survival > 0, later / parts.bin_survival, 0.0))
    return out


def _direction_from_rest(problem: Any, state: Any, rest: list[Any], v: Any) -> Any:
    """``node_direction``'s continuation part, from each target's ``rest``."""
    lam = state.continuation
    B = lam.shape[-1]
    h = problem.slot_weight[:, problem.visit_grid][:, :, None]
    direction = np.zeros_like(lam)
    for p in range(problem.n_targets):
        inside = (np.arange(B) <= problem.tau_bin[p]).astype(float)
        direction -= v[p] * (h * rest[p])[None]
        direction[problem.cause[p]] += v[p] * h * inside[None, None, :]
    return direction


# --------------------------------------------------------------------------- exact values


def _exact_values(problem: Any, state: Any, parts: Any, row: int) -> Any:
    """``(P, M)`` the exact :math:`Z^p_k` of one row, over the survival's own factors."""
    exits = state.exits
    M = exits.shape[-1]
    factor = [Fraction(float(f)) for f in 1.0 - exits[:, row].sum(axis=0)]
    mask = T._mask(problem, M)
    out = np.empty((problem.n_targets, M))
    for p in range(problem.n_targets):
        gain = exits[problem.cause[p], row] * mask[p]
        if problem.has_visit:
            gain = gain + parts.visit_value[p, row] * exits[-1, row]
        z = Fraction(0)
        out[p, M - 1] = 0.0
        for m in range(M - 2, -1, -1):
            z = Fraction(float(gain[m + 1])) + factor[m + 1] * z
            out[p, m] = float(z)
    return out


def _exact_rest(problem: Any, state: Any, cell: tuple[int, int]) -> list[Any]:
    """Each target's exact ``rest`` over the bins of one ``(row, visit time)`` cell."""
    lam = state.continuation[:, cell[0], cell[1]]
    B = lam.shape[-1]
    factor = [Fraction(float(f)) for f in 1.0 - lam.sum(axis=0)]
    out = []
    for p in range(problem.n_targets):
        inside = (np.arange(B) <= problem.tau_bin[p]).astype(float)
        x = lam[problem.cause[p]] * inside
        rest = np.empty(B)
        z = Fraction(0)
        rest[B - 1] = 0.0
        for b in range(B - 2, -1, -1):
            z = Fraction(float(x[b + 1])) + factor[b + 1] * z
            rest[b] = float(z)
        out.append(rest)
    return out


# ------------------------------------------------------------------------------ fixtures

J, M, B = 2, 120, 3
TAU = (M - 20, M - 1, 60)
CAUSE = (0, 1, 0)


def _problem(c: int, *, M: int = M, B: int = B, tau: Any = TAU, tau_bin: Any = None) -> Any:
    P = len(tau)
    visit_grid = np.arange(M)
    return T.NodeProblem(
        rows=np.arange(c),
        unit_weight=np.ones(c),
        total_weight=float(c),
        at_risk=np.ones((c, M), dtype=bool),
        events=np.zeros((J + 1, c, M), dtype=bool),
        follow=np.ones(c, dtype=bool),
        slot_weight=np.ones((c, M)),
        cause=np.array(CAUSE[:P] if P <= 3 else [p % J for p in range(P)]),
        tau=np.array(tau),
        tau_bin=np.array(tau_bin if tau_bin is not None else [min(p, B - 1) for p in range(P)]),
        bin_of=np.minimum(np.arange(M) * B // M, B - 1),
        n_bins=B,
        visit_grid=visit_grid,
        visit_at=np.full(c, -1),
        next_value=np.zeros((c, P)),
    )


def _ordinary(rng: Any, c: int, M: int = M) -> Any:
    """``(J + 1, c, M)`` exits of moderate size, the visit exit after the deaths."""
    exits = np.empty((J + 1, c, M))
    exits[:J] = rng.uniform(0.0, 0.08, (J, c, M))
    exits[J] = (1.0 - exits[:J].sum(axis=0)) * rng.uniform(0.0, 0.3, (c, M))
    return exits


def _continuation(rng: Any, c: int, U: int, B: int = B) -> Any:
    return rng.uniform(0.02, 0.2, (J, c, U, B))


def _bound(exits: Any, row: int, m: int, rng: Any, visit: float = 0.0) -> None:
    """A death cell bounded at ``1 - 1e-8``, with an optional visit jump ``visit`` after it."""
    s = rng.uniform(0.3, 0.7)
    total = 1.0 - 1e-8
    exits[0, row, m] = s * total
    exits[1, row, m] = total - exits[0, row, m]
    exits[J, row, m] = (1.0 - exits[:J, row, m].sum()) * visit


def _w1() -> tuple[Any, Any]:
    """Five rows: underflow to zero, subnormal, a certain column, residues, ordinary."""
    rng = np.random.default_rng(20261203)
    c = 5
    exits = _ordinary(rng, c)
    # Row 0: 42 bounded death cells interleaved with ordinary ones, some with a visit jump.
    for i, m in enumerate(range(3, 3 + 2 * 42, 2)):
        _bound(exits, 0, m, rng, visit=0.5 if i % 3 == 0 else 0.0)
    # Row 1: bounded cells until one more would pass 1e-319, then one cell that lands there.
    survival, m = 1.0, 2
    while survival * 1e-8 > 1e-319:
        _bound(exits, 1, m, rng)
        survival = float(np.prod(1.0 - exits[:, 1, : m + 1].sum(axis=0)))
        m += 1
    need = 1e-319 / survival
    exits[0, 1, m], exits[1, 1, m] = 0.5 * (1.0 - need), 0.5 * (1.0 - need)
    exits[J, 1, m] = 0.0
    # Row 2: a scheduled visit at column 30, its factor exactly zero.
    exits[J, 2, 30] = 1.0 - exits[:J, 2, 30].sum()
    # Row 3: 22 scheduled columns, each leaving a positive residue of a few ulps.
    for m in range(10, 10 + 3 * 22, 3):
        v = 1.0 - exits[:J, 3, m].sum()
        while True:
            v = np.nextafter(v, 0.0)
            exits[J, 3, m] = v
            if 1.0 - exits[:, 3, m].sum() > 0:
                break
    return _problem(c), T.NodeState(exits, _continuation(rng, c, M))


def _factor(state: Any) -> Any:
    return 1.0 - state.exits.sum(axis=0)


# ------------------------------------------------------------------------------ witnesses


def test_w1_a_survival_that_underflows_to_zero_reads_the_exact_value() -> None:
    problem, state = _w1()
    parts = T.node_curves(problem, state)
    factor, survival = _factor(state)[0], parts.survival[0]
    # Preconditions: zero at a named column, every factor positive and not certain.
    zero = int(np.flatnonzero(survival == 0)[0])
    assert zero == 81 and np.all((factor > CERTAIN) & (factor <= 1.0))
    deep = survival < 1e-250
    assert np.any(state.exits[J, 0][deep] > 0), "visit exits at deep cells (M1c)"
    tau = problem.tau[0]
    assert deep[:tau].any() and deep[tau:].any() and np.any(state.exits[0, 0, tau + 1 :] > 0)
    exact = _exact_values(problem, state, parts, 0)
    np.testing.assert_allclose(parts.values[:, 0], exact, rtol=1e-12, atol=1e-300)
    old = _main_node_curves(problem, state).values[:, 0]
    assert np.max(np.abs(old - exact)[:, deep]) > 0.01


def test_w1s_a_subnormal_survival_keeps_its_digits() -> None:
    problem, state = _w1()
    parts = T.node_curves(problem, state)
    survival, factor = parts.survival[1], _factor(state)[1]
    column = int(np.flatnonzero((survival > 0.9e-319) & (survival < 1.1e-319))[0])
    assert survival[column] < np.finfo(float).tiny and np.all(factor > CERTAIN)
    exact = _exact_values(problem, state, parts, 1)
    np.testing.assert_allclose(parts.values[:, 1], exact, rtol=1e-12, atol=1e-300)
    old = _main_node_curves(problem, state).values[:, 1, column]
    assert np.max(np.abs(old - exact[:, column]) / exact[:, column]) > 1e-6


def test_w1c_certain_cells_and_ordinary_rows_keep_the_old_bytes() -> None:
    problem, state = _w1()
    factor = _factor(state)
    survival = T.node_curves(problem, state).survival
    # Preconditions: row 2's certain factor is zero; row 3's 22 residues are positive and
    # certain, and compound below the threshold.
    assert factor[2, 30] == 0.0
    residues = factor[3, 10 : 10 + 3 * 22 : 3]
    assert residues.size == 22 and np.all((residues > 0) & (residues <= CERTAIN))
    assert np.all(factor[3] > 0) and survival[3, -1] < 1e-250
    new, old = T.node_curves(problem, state), _main_node_curves(problem, state)
    for row in (2, 3, 4):
        assert new.values[:, row].tobytes() == old.values[:, row].tobytes(), row
    assert new.start.tobytes() == old.start.tobytes()


def test_w2_the_score_and_the_direction_read_the_exact_values() -> None:
    problem, state = _w1()
    parts = T.node_curves(problem, state)
    exact_parts = T.node_curves(problem, state)
    for row in (0, 1):
        exact_parts.values[:, row] = _exact_values(problem, state, parts, row)
    v = np.array([0.5, -0.3, 0.8])
    got = T.node_scores(problem, state, parts)
    want = T.node_scores(problem, state, exact_parts)
    np.testing.assert_allclose(got[:2], want[:2], rtol=1e-10)
    old = T.node_scores(problem, state, _main_node_curves(problem, state))
    assert np.max(np.abs(old[:2] - want[:2])) > 0.01
    exits_dir, _ = T.node_direction(problem, state, v, parts)
    want_dir, _ = T.node_direction(problem, state, v, exact_parts)
    np.testing.assert_allclose(exits_dir[:, :2], want_dir[:, :2], rtol=1e-10, atol=1e-14)


def _w1b() -> tuple[Any, Any]:
    """Two rows over two visit times, 30 bins; cell (0, 0) has 24 bins of factor 2^-46."""
    rng = np.random.default_rng(7)
    c, M_, U, B_ = 2, 6, 2, 30
    exits = _ordinary(rng, c, M_)
    problem = _problem(c, M=M_, B=B_, tau=(M_ - 1, M_ - 1), tau_bin=(27, 26))
    problem = T.NodeProblem(**{**problem.__dict__, "visit_grid": np.array([1, 3])})
    lam = _continuation(rng, c, U, B_)
    for b in range(24):
        s = rng.uniform(0.3, 0.7)
        lam[0, 0, 0, b] = s * (1.0 - 2.0**-46)
        lam[1, 0, 0, b] = (1.0 - 2.0**-46) - lam[0, 0, 0, b]
    return problem, T.NodeState(exits, lam)


def test_w1b_the_bins_of_an_underflowed_continuation_read_the_exact_value() -> None:
    problem, state = _w1b()
    parts = T.node_curves(problem, state)
    factor = 1.0 - state.continuation[:, 0, 0].sum(axis=0)
    assert np.all(factor > CERTAIN) and int(np.flatnonzero(parts.bin_survival[0, 0] == 0)[0]) == 23
    v = np.array([0.7, -0.4])
    _, got = T.node_direction(problem, state, v, parts)
    rest = _main_rest(problem, state, parts)
    exact = _exact_rest(problem, state, (0, 0))
    for p in range(problem.n_targets):
        assert np.max(np.abs(rest[p][0, 0] - exact[p])) > 0.01
        rest[p][0, 0] = exact[p]
    want = _direction_from_rest(problem, state, rest, v)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)


# --------------------------------------------------------------------------- exactness


def _random_state(seed: int) -> tuple[Any, Any]:
    rng = np.random.default_rng(seed)
    c = 6
    exits = _ordinary(rng, c)
    exits[J, 1, 40] = 1.0 - exits[:J, 1, 40].sum()  # a certain visit, factor exactly zero
    for m in (20, 50, 80):  # a few residues, far from compounding below the threshold
        v = 1.0 - exits[:J, 2, m].sum()
        exits[J, 2, m] = np.nextafter(v, 0.0)
    return _problem(c), T.NodeState(exits, _continuation(rng, c, M))


@pytest.mark.parametrize("seed", range(6))
def test_e1_an_ordinary_node_is_bit_identical_and_never_takes_the_recurrence(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def sentinel(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the recurrence ran on an ordinary node")

    monkeypatch.setattr(T, "tail_ratio", sentinel)
    problem, state = _random_state(seed)
    new, old = T.node_curves(problem, state), _main_node_curves(problem, state)
    for name in ("survival", "values", "visit_value", "start", "bin_survival"):
        assert getattr(new, name).tobytes() == getattr(old, name).tobytes(), name
    v = np.linspace(-1.0, 1.0, problem.n_targets)
    _, lam = T.node_direction(problem, state, v, new)
    want = _direction_from_rest(problem, state, _main_rest(problem, state, old), v)
    assert lam.tobytes() == want.tobytes()


def test_e2_the_recurrence_forced_on_ordinary_cells_agrees_with_the_quotient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def counted(*args: Any) -> Any:
        calls.append(1)
        return tail_ratio(*args)

    monkeypatch.setattr(T, "tail_ratio", counted)
    monkeypatch.setattr(T, "SURVIVAL_UNDERFLOW", 2.0)
    problem, state = _random_state(0)
    new, old = T.node_curves(problem, state), _main_node_curves(problem, state)
    assert calls, "the forced deep path ran"
    certain = np.maximum.accumulate(_factor(state) <= CERTAIN, axis=-1)
    np.testing.assert_allclose(new.values[:, ~certain], old.values[:, ~certain], rtol=1e-12)
    assert new.values[:, certain].tobytes() == old.values[:, certain].tobytes()


def test_e2_the_recurrence_factor_has_the_survival_s_bits() -> None:
    _, state = _random_state(1)
    rows = np.arange(state.exits.shape[1])
    for m in (5, 41, 119):
        x = np.zeros((rows.size, M))
        x[:, m] = 1.0
        # G(u_{m-1}) = x_{m-1} + f_{m-1} * 1, a single product by one.
        got = tail_ratio(x, state.exits, (rows,))[:, m - 1]
        assert got.tobytes() == _factor(state)[:, m - 1].tobytes()


def test_underflow_cells_reads_only_non_certain_cells_below_the_threshold() -> None:
    _, state = _w1()
    survival = np.cumprod(_factor(state), axis=-1)
    (rows,), deep = T.underflow_cells(survival, state.exits)
    assert rows.tolist() == [0, 1]
    assert T.underflow_rows(state.exits) == 2
    assert np.array_equal(deep[0], survival[0] < 1e-250)


# --------------------------------------------------------------------- the engine (W3, 4(f), 4(g))


class _Wrapped(BaseEstimator):  # type: ignore[misc]
    """A clonable hazard learner around ``CoxHazard``, with a change to its cumulative hazard.

    ``change`` is ``"steep"`` (a hazard of 1e8 per day after day 5 for rows with L = 1, column
    3 of the design), ``"infinite"`` (infinite after day 12), or ``"nan"`` (NaN after day 12).
    """

    def __init__(self, change: str = "steep") -> None:
        self.change = change

    def fit(self, X: Any, time: Any, event: Any, entry: Any = None, **kwargs: Any) -> _Wrapped:
        self.model_ = CoxHazard("main").fit(X, time, event, entry=entry)
        return self

    def cumulative_hazard(self, X: Any, times: Any) -> Any:
        out = np.array(self.model_.cumulative_hazard(X, times), dtype=float)
        times = np.asarray(times, dtype=float)
        if self.change == "steep":
            steep = np.asarray(X)[:, 3] == 1
            out[steep] += 1e8 * np.maximum(times - 5.0, 0.0)[None, :]
        elif self.change == "infinite":
            out[:, times > 12.0] = np.inf
        else:
            out[:, times > 12.0] = np.nan
        return out


def _fit(**libraries: Any) -> Any:
    settings: dict[str, Any] = {
        "hazard_library": [CoxHazard("main")],
        "visit_library": [CoxHazard("main")],
        "censoring_library": [CoxHazard("main")],
    }
    settings.update(libraries)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousLongitudinalTMLE(
            [10.0, 20.0],
            regimens={"always": 1, "never": 0},
            reference="never",
            cross_fit=True,
            n_folds=2,
            random_state=0,
            **settings,
        ).fit(simulate_ct(300, 1), **CT_COLUMNS)


def test_w3_an_engine_fit_with_deep_cells_at_followed_rows_reads_the_exact_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[Any, Any]] = []
    original = T.walk_node

    def walk(problem: Any, initial: Any, **kwargs: Any) -> Any:
        state = handed(initial)  # read before the walk empties the list
        if not kwargs.get("walk", True):
            seen.append((problem, state))
        return original(problem, initial, **kwargs)

    monkeypatch.setattr(T, "walk_node", walk)
    result = _fit(hazard_library=[_Wrapped("steep")])
    assert result.record.survival_underflow_share > 0
    assert all(np.isfinite(e.psi) and np.isfinite(e.std_error) for e in result.estimates.values())
    checked = 0
    for problem, state in seen:
        parts = T.node_curves(problem, state)
        survival = parts.survival
        (rows,), deep = T.underflow_cells(survival, state.exits)
        reached = deep & problem.at_risk[rows] & problem.follow[rows, None]
        hits = rows[reached.any(axis=1)][:2]
        if not hits.size:
            continue
        old = _main_node_curves(problem, state)
        control = int(np.flatnonzero(survival[:, -1] >= 1e-250)[0])
        for row in (*hits.tolist(), control):
            exact = _exact_values(problem, state, parts, row)
            np.testing.assert_allclose(parts.values[:, row], exact, rtol=1e-12, atol=1e-300)
        others = np.setdiff1d(np.arange(survival.shape[0]), rows)
        assert parts.values[:, others].tobytes() == old.values[:, others].tobytes()
        cells = reached[np.isin(rows, hits)]
        exact_hits = np.stack([_exact_values(problem, state, parts, r) for r in hits], axis=1)
        assert np.max(np.abs(old.values[:, hits] - exact_hits)[:, cells]) > 0.01
        checked += 1
        break
    assert checked, "a node with deep cells at followed, at-risk rows"


def test_an_infinite_cause_hazard_jump_is_refused() -> None:
    with pytest.raises(DataError, match="infinite hazard jump"):
        _fit(hazard_library=[_Wrapped("infinite")])


def test_an_infinite_visit_hazard_jump_is_refused() -> None:
    with pytest.raises(DataError, match="infinite hazard jump"):
        _fit(visit_library=[_Wrapped("infinite")])


class _NaNTreatment:
    """A logistic treatment model that predicts NaN for three rows."""

    def __new__(cls) -> Any:
        from sklearn.linear_model import LogisticRegression

        class NaNLogit(LogisticRegression):
            def predict_proba(self, X: Any) -> Any:
                p = super().predict_proba(X)
                p[:3] = np.nan
                return p

        return NaNLogit()


def test_a_non_finite_treatment_prediction_is_refused() -> None:
    with pytest.raises(DataError, match="non-finite score"):
        _fit(treatment_learner=_NaNTreatment())


def test_an_infinite_censoring_hazard_is_refused() -> None:
    with pytest.raises(DataError, match="non-finite score"):
        _fit(censoring_library=[_Wrapped("infinite")])


def test_a_nan_cause_hazard_is_walked_not_refused() -> None:
    result = _fit(hazard_library=[_Wrapped("nan")])
    assert not all(np.isfinite(e.psi) for e in result.estimates.values())


def test_the_refusals_and_the_nan_walk_hold_on_every_walk_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """X139: the checks merged into the blocked walk hold whole, streamed and partly kept.

    A fit picks its kept blocks from free memory, so the tests above walk whole; small blocks and a
    forced count send the infinite-jump refusal, the regime-wide NaN exemption and the per-block
    underflow sum through the streamed paths too, with the same values on each.
    """
    from cleverly.survival._memory import LongitudinalMemory

    monkeypatch.setattr(T, "NODE_CELLS", 2**16)
    records = []
    for resident in (None, 0, 2):
        monkeypatch.setattr(
            LongitudinalMemory, "resident", lambda self, budget, r=resident: (r, self.whole)
        )
        with pytest.raises(DataError, match="infinite hazard jump"):
            _fit(hazard_library=[_Wrapped("infinite")])
        with pytest.raises(DataError, match="infinite hazard jump"):
            _fit(visit_library=[_Wrapped("infinite")])
        result = _fit(hazard_library=[_Wrapped("nan")])
        psi = np.array([e.psi for e in result.estimates.values()])
        assert not np.isfinite(psi).all()
        records.append((result.record.survival_underflow_share, psi.tobytes()))
    assert records[1] == records[0] and records[2] == records[0]
