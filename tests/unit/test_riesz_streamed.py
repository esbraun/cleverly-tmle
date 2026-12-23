"""The streamed direct representer against main's dense one (X141 part 2, plan section 4).

The solver reads its training rows a block at a time (:mod:`cleverly.riesz._moments`); main's
dense solver is kept in :mod:`tests.unit._riesz_dense`, itself pinned to records main wrote.
The checks:

- the dense baseline still gives main's records (discrete fields exactly, numbers to 1e-10 of
  each field's largest entry), checking policy-theorem sweeps exactly against the first
  eligible stop on the live inputs because rounding can change a duplicate's sign;
- a dictionary block equals those rows of a whole evaluation bit for bit;
- the streamed moments equal the dense ones within their rounding bound at any block size, and
  each row's representer, each held-out loss and each loading within theirs;
- the streamed fit takes every decision the dense one takes, and its representer is within
  rounding, at the default block, at small blocks and without the appendix cache, on the
  recorded fixtures and at the solver's edges (infinite losses, passes cut short, zero and
  negative weights, an all-zero column);
- each member fitted with the others equals it fitted alone, bit for bit;
- each mutation of a streamed part moves the answer far past that tolerance, and the loss read
  from a fold's moments breaks the loss bound under cancellation;
- the streamed diagnostics equal main's;
- the memory of one fit grows with ``n`` only by per-row vectors, the dense one's by ``n x p``,
  and no evaluation in a whole fit reads more than one block.
"""

from __future__ import annotations

import math
import tracemalloc
from collections.abc import Iterator
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from cleverly.interventions import Shift
from cleverly.riesz import DirectRiesz, _moments
from cleverly.riesz import direct as direct_module
from cleverly.riesz import min_distance as md
from cleverly.riesz._moments import ArraySource, Blocks, FoldMoments
from cleverly.riesz.diagnostics import direct_diagnostics, held_out_balance, held_out_loss
from cleverly.riesz.dictionary import StageDictionary, fit_dictionary
from cleverly.riesz.direct import PointHistory, stage_source
from cleverly.riesz.min_distance import fit_direct
from tests.unit import _riesz_dense as baseline
from tests.unit import test_riesz_direct as direct
from tests.unit._riesz_dense import (
    column_scales,
    direct_diagnostics_dense,
    fit_direct_dense,
    moments,
    riesz_loss,
)
from tests.unit._riesz_dense_record import FIELDS, GOLDEN, record
from tests.unit._riesz_stream_fixtures import Fixture, edge_fixtures, fixtures

EPS = float(np.finfo(float).eps)

#: The discrete fields of a fit: every decision the solver takes.
DISCRETE = ("c1", "passes", "converged", "selection_converged", "inner_sizes", "inner_folds")

#: The relative tolerance of the representer against the dense one: 4 times the 1e-12 floor
#: of the equivalence study's calibrated rule (plan section 5).
TOLERANCE = 4e-12

FIXTURES = fixtures()
EDGES = edge_fixtures()


@pytest.fixture
def block(request: pytest.FixtureRequest) -> Iterator[int | None]:
    """Fix the rows per block (``None``: the default), and restore it."""
    size = request.param
    saved = _moments._BLOCK_ROWS
    _moments._BLOCK_ROWS = size
    yield size
    _moments._BLOCK_ROWS = saved


def _fit(fixture: Fixture, solver: Any = fit_direct) -> Any:
    return solver(
        fixture.observed,
        fixture.intervened,
        fixture.weights,
        fixture.units,
        low=fixture.low,
        **fixture.kwargs(),
    )


def _gap(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def _alpha(fixture: Fixture, fit: Any) -> tuple[np.ndarray, np.ndarray]:
    return (fixture.observed / fit.scales) @ fit.rho, (fixture.intervened / fit.scales) @ fit.rho


# ------------------------------------------------------------------ the dense baseline


def _first_stop(g: np.ndarray, m: np.ndarray, r: np.ndarray, start: np.ndarray) -> int:
    """Freeze the sweep arithmetic and both stopping rules independently of the live solver."""
    rho = start.copy()
    gradient = g @ rho - m
    pattern = np.sign(rho)
    for sweep in range(1, md.MAX_SWEEPS + 1):
        largest = 0.0
        for j, diagonal in enumerate(np.diag(g)):
            if diagonal <= 0:
                if rho[j] != 0:
                    gradient -= g[:, j] * rho[j]
                    rho[j] = 0.0
                continue
            z = diagonal * rho[j] - gradient[j]
            value = math.copysign(max(abs(z) - r[j], 0.0), z) / diagonal
            delta = value - rho[j]
            if delta != 0:
                gradient += g[:, j] * delta
                rho[j] = value
                largest = max(largest, abs(delta))
        if largest <= md.SOLVER_TOL * (1.0 + float(np.max(np.abs(rho)))):
            return sweep

        signs = np.sign(rho)
        stable = np.array_equal(pattern, signs)
        pattern = signs
        active = signs != 0
        if not stable or not active.any():
            continue
        # A rejected candidate must leave the running gradient and raw iterate intact.
        block = g[np.ix_(active, active)]
        target = m[active] - r[active] * signs[active]
        values = np.linalg.lstsq(block, target, rcond=None)[0]
        if not np.isfinite(values).all() or not np.array_equal(np.sign(values), signs[active]):
            continue
        if np.max(abs(block @ values - target)) > md.SOLVER_TOL * (1 + np.max(abs(target))):
            continue
        candidate = np.zeros_like(m)
        candidate[active] = values
        rest = ~active & (np.diag(g) > 0)
        slack = md.SOLVER_TOL * (1 + r[rest] + abs(m[rest]))
        if np.all(abs((g @ candidate - m)[rest]) <= r[rest] + slack):
            return sweep
    pytest.fail("No eligible stop on the full policy path at the chosen penalty")


def test_active_finish_waits_for_stable_signs() -> None:
    """The second sign flips on sweep two and first stays negative on sweep three."""
    g = np.array([[1, 0.5, 0], [0.5, 1, 0.5], [0, 0.5, 1]])
    m = np.array([0.5, 0.5, 2])
    r = np.full(3, 0.25)
    for cap, state in [(1, [1 / 4, 1 / 8, 27 / 16]), (2, [3 / 16, -3 / 16, 59 / 32])]:
        raw = md.coordinate_descent(g, m, r, max_sweeps=cap)
        assert raw.sweeps == cap and not raw.converged
        np.testing.assert_array_equal(raw.rho, state)
    for solve in (md.coordinate_descent(g, m, r, max_sweeps=3), md.coordinate_descent(g, m, r)):
        assert solve.converged and solve.sweeps == 3
        np.testing.assert_allclose(solve.rho, [0.5, -0.5, 2], atol=md.SOLVER_TOL, rtol=0)


def _check_policy_stop(solve: md.Solve, inputs: tuple[np.ndarray, ...]) -> None:
    g, m, r, start = inputs
    k = solve.sweeps
    assert 1 <= k <= md.MAX_SWEEPS
    replay = md.coordinate_descent(*inputs, max_sweeps=k)
    assert replay.converged and replay.sweeps == k
    np.testing.assert_array_equal(replay.rho, solve.rho)
    before = md.coordinate_descent(*inputs, max_sweeps=k - 1)
    assert not before.converged and before.sweeps == k - 1
    if k == 1:
        np.testing.assert_array_equal(before.rho, start)
    assert _first_stop(g, m, r, start) == k

    gradient = g @ solve.rho - m
    active = solve.rho != 0
    signed = r[active] * np.sign(solve.rho[active])
    scale = 1 + np.max(abs(m[active] - signed), initial=0.0)
    assert np.all(abs(gradient[active] + signed) <= md.SOLVER_TOL * scale)
    rest = ~active & (np.diag(g) > 0)
    slack = md.SOLVER_TOL * (1 + r[rest] + abs(m[rest]))
    assert np.all(abs(gradient[rest]) <= r[rest] + slack)


def test_the_dense_baseline_gives_main_s_records(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check predictions to 1e-10 and the duplicate-sensitive policy count at its first stop."""
    path = baseline._path
    solver = baseline.coordinate_descent
    paths = []
    calls = []

    def capture_solve(*args: np.ndarray) -> md.Solve:
        inputs = tuple(a.copy(order="K") for a in args)
        solve = solver(*args)
        calls.append((solve, inputs))
        return solve

    def capture_path(
        observed: np.ndarray, intervened: np.ndarray, *args: Any, **kwargs: Any
    ) -> Any:
        if len(observed) != 1000 or kwargs["tuning"] != "theorem":
            return path(observed, intervened, *args, **kwargs)
        np.testing.assert_array_equal(observed[:, 0], observed[:, 1])
        np.testing.assert_array_equal(intervened[:, 0], intervened[:, 1])
        with monkeypatch.context() as patch:
            patch.setattr(baseline, "coordinate_descent", capture_solve)
            scales, fits = path(observed, intervened, *args, **kwargs)
        paths.append(fits)
        return scales, fits

    def capture_fit(observed: np.ndarray, *args: Any, **kwargs: Any) -> md.DirectFit:
        if len(observed) == 1000 and kwargs["tuning"] == "theorem":
            with monkeypatch.context() as patch:
                patch.setattr(baseline, "_path", capture_path)
                return fit_direct_dense(observed, *args, **kwargs)
        return fit_direct_dense(observed, *args, **kwargs)

    golden = np.load(GOLDEN)
    dense = record(capture_fit)
    counter = "policy-theorem/sweeps"
    assert counter in golden.files
    archived = golden[counter]
    assert archived.shape == () and archived.dtype.kind in "iu" and archived.item() == 3
    (fits,) = paths
    selected, _, level = fits[dense["policy-theorem/c1"].item()]
    assert level == dense["policy-theorem/level"].item()
    (inputs,) = [args for solve, args in calls if solve is selected]
    assert inputs[2][0] == inputs[2][1] == level
    assert selected.converged and dense["policy-theorem/converged"].item()
    np.testing.assert_array_equal(selected.rho, dense["policy-theorem/rho"])
    assert dense[counter].shape == () and dense[counter].dtype.kind in "iu"
    assert np.asarray(selected.sweeps).dtype.kind in "iu"
    assert selected.sweeps == dense[counter].item()
    _check_policy_stop(selected, inputs)

    assert set(golden.files) == set(dense)
    for key in golden.files:
        field = key.split("/")[1]
        if field == "rho":
            # The default dictionary repeats its cell column, so how ``rho`` splits between the
            # two copies is arbitrary: one BLAS thread moves it by half its size while ``alpha``
            # moves by 1e-14. The representer, recorded as ``alpha`` and ``alpha_star``, is
            # what is compared.
            continue
        if key == counter:
            continue  # Checked exactly above on this host's actual warm start.
        if field in DISCRETE:
            np.testing.assert_array_equal(dense[key], golden[key], err_msg=key)
        else:
            # Relative to the field's largest entry: a coefficient near zero carries the
            # rounding of the large ones, which a BLAS change alone moves past 1e-11.
            reference = np.asarray(golden[key], dtype=float)
            scale = max(float(np.max(np.abs(reference), initial=0.0)), 1e-300)
            gap = np.max(np.abs(np.asarray(dense[key], dtype=float) - reference), initial=0.0)
            assert gap <= 1e-10 * scale, key
    assert {key.split("/")[1] for key in golden.files} >= set(FIELDS)


# ------------------------------------------------------------------ block evaluation


@pytest.mark.parametrize("size", [1, 7, None])
def test_a_block_of_the_dictionary_equals_those_rows_of_a_whole_evaluation(
    size: int | None,
) -> None:
    rng = np.random.default_rng(3)
    n = 600
    history = np.column_stack(
        [rng.integers(0, 3, n).astype(float), rng.uniform(-1, 1, n), rng.normal(size=n)]
    )
    dictionary = fit_dictionary(
        None,
        history,
        np.ones(n, dtype=bool),
        names=("C", "W1", "W2"),
        declared_continuous=(False, True, True),
        n_max=n,
    )
    whole, low = dictionary.evaluate(history), dictionary.low_columns(history)
    step = size or _moments.block_rows(dictionary.n_columns)
    order = rng.permutation(n)
    for start in range(0, n, step):
        rows = order[start : start + step]
        np.testing.assert_array_equal(dictionary.evaluate(history[rows]), whole[rows])
        np.testing.assert_array_equal(dictionary.low_columns(history[rows]), low[rows])


# ------------------------------------------------------------------ moments


@pytest.mark.parametrize("block", [1, 7, 999, None], indirect=True)
@pytest.mark.parametrize("name", ["arm-theorem", "categorical-appendix"])
def test_streamed_moments_equal_the_dense_ones_within_rounding(
    block: int | None, name: str
) -> None:
    fixture = FIXTURES[name]
    folds = md.inner_assignment(fixture.units, 5, np.random.default_rng(0))
    blocks = Blocks(
        ArraySource(fixture.observed, fixture.intervened, fixture.low), folds, 5, cache=False
    )
    sums = FoldMoments.accumulate(blocks, fixture.weights, low=fixture.low is not None)
    w = fixture.weights
    for held in (*range(5), None):
        rows = np.ones(w.size, dtype=bool) if held is None else folds != held
        b, bs, wr = fixture.observed[rows], fixture.intervened[rows], w[rows]
        scales = column_scales(b, wr)
        gram, moment = moments(b / scales, bs / scales, wr)
        streamed = sums.training(held)
        n = int(np.count_nonzero(rows))
        assert streamed.count == n
        # |dS_ij| <= c n eps sum w |b_i b_j| <= c n eps W s_i s_j (Cauchy-Schwarz); G divides
        # by W s_i s_j, so each entry of G moves by at most c n eps, and M likewise.
        bound = 4 * n * EPS
        assert np.max(np.abs(streamed.gram - gram)) <= bound
        assert np.max(np.abs(streamed.moment - moment) / np.maximum(1.0, np.abs(moment))) <= bound
        assert np.max(np.abs(streamed.scales - scales) / scales) <= bound
        assert streamed.total == pytest.approx(float(np.sum(wr)), rel=bound)


# ------------------------------------------------------------------ the fit


@pytest.mark.parametrize("block", [97, 7, None], indirect=True)
@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_streamed_fit_takes_every_dense_decision(
    block: int | None, cache: bool, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_moments, "_NO_CACHE", not cache)
    fixture = FIXTURES[name]
    dense, streamed = _fit(fixture, fit_direct_dense), _fit(fixture)
    for field in DISCRETE:
        a, b = getattr(streamed, field), getattr(dense, field)
        if a is None or b is None:
            assert a is b
        else:
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=field)
    assert streamed.level == pytest.approx(dense.level, rel=1e-14)
    assert streamed.grid == dense.grid
    np.testing.assert_allclose(streamed.losses, dense.losses, rtol=TOLERANCE, atol=TOLERANCE)
    for a, b in zip(_alpha(fixture, streamed), _alpha(fixture, dense), strict=True):
        assert _gap(a, b) <= TOLERANCE
    if fixture.settings["tuning"] == "appendix":
        assert dense.passes > 1


def test_the_cache_is_kept_only_when_it_fits_and_only_for_the_appendix_tuning() -> None:
    fixture = FIXTURES["arm-appendix"]
    source = ArraySource(fixture.observed, fixture.intervened, fixture.low)
    folds = np.zeros(source.n, dtype=int)
    assert Blocks(source, folds, 1, cache=True).cached
    assert not Blocks(source, folds, 1, cache=False).cached
    with _moments.cache_limit(2 * source.n * source.p * 8 - 1):
        assert not Blocks(source, folds, 1, cache=True).cached
    with _moments.cache_limit(2 * source.n * source.p * 8):
        assert Blocks(source, folds, 1, cache=True).cached


# ------------------------------------------------------------------ mutations


def _moved(fixture: Fixture, monkeypatch: pytest.MonkeyPatch, mutate: Any) -> float:
    """The largest relative change of ``alpha`` that ``mutate`` makes, or 1 on a failed fit."""
    clean = _alpha(fixture, _fit(fixture))[0]
    with monkeypatch.context() as patch:
        mutate(patch)
        try:
            wrong = _alpha(fixture, _fit(fixture))[0]
        except Exception:
            return 1.0
    return _gap(wrong, clean)


def _drop_fold(patch: pytest.MonkeyPatch) -> None:
    training = FoldMoments.training

    def dropped(self: FoldMoments, held: int | None) -> Any:
        skip = 0 if held is None else (held + 1) % len(self.gram)
        kept = replace(self, gram=tuple(g if f != skip else 0 * g for f, g in enumerate(self.gram)))
        return training(kept, held)

    patch.setattr(FoldMoments, "training", dropped)


def _skip_block(patch: pytest.MonkeyPatch) -> None:
    init = Blocks.__init__

    def skipped(self: Blocks, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        self.parts = self.parts[:1] + self.parts[2:]
        if self._cache is not None:
            self._cache = self._cache[: len(self.parts)]

    patch.setattr(Blocks, "__init__", skipped)


def _outer_scales(patch: pytest.MonkeyPatch) -> None:
    training = FoldMoments.training

    def outer(self: FoldMoments, held: int | None) -> Any:
        own, whole = training(self, held), training(self, None)
        if held is None:
            return own
        ratio = own.scales / whole.scales
        return replace(
            own,
            scales=whole.scales,
            gram=own.gram * np.outer(ratio, ratio),
            moment=own.moment * ratio,
        )

    patch.setattr(FoldMoments, "training", outer)


def _penalty_from_weight(patch: pytest.MonkeyPatch) -> None:
    """The penalty's ``n`` read from ``W``; the fixtures' weights do not average one on the fold."""
    path = md._path

    def from_weight(problem: Any, grid: Any, *, c2: float) -> Any:
        return path(replace(problem, count=round(problem.total)), grid, c2=c2)

    patch.setattr(md, "_path", from_weight)


def _drop_weight(patch: pytest.MonkeyPatch) -> None:
    accumulate = FoldMoments.accumulate_members.__func__  # type: ignore[attr-defined]

    def unweighted(cls: Any, blocks: Blocks, weights: Any, *, low: bool) -> Any:
        return accumulate(cls, blocks, np.ones_like(weights), low=low)

    patch.setattr(FoldMoments, "accumulate_members", classmethod(unweighted))


def _own_held_out_scales(patch: pytest.MonkeyPatch) -> None:
    """Each held-out fold scaled by its own rows' scales, not its training set's."""
    losses = md._held_out_losses

    def own(blocks: Blocks, weights: Any, scales: Any, paths: Any, grid: Any) -> Any:
        sums = FoldMoments.accumulate(blocks, np.asarray(weights, dtype=float), low=False)
        held = []
        for fold in range(len(scales[0])):
            gram = _moments._unpack(sums.gram[fold], blocks.p)
            spread = np.sqrt(np.diag(gram) / sums.weight[fold])
            held.append(np.where(spread > 0.0, spread, 1.0))
        return losses(blocks, weights, [held], paths, grid)

    patch.setattr(md, "_held_out_losses", own)


@pytest.mark.parametrize(
    ("name", "mutate"),
    [
        ("arm-theorem", _drop_fold),
        ("arm-theorem", _skip_block),
        ("arm-fixed", _penalty_from_weight),
        ("arm-theorem", _drop_weight),
        ("arm-appendix", _drop_weight),
        ("categorical-appendix", _skip_block),
    ],
)
def test_each_mutation_of_a_streamed_part_moves_the_representer(
    name: str, mutate: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = _moments._BLOCK_ROWS
    _moments._BLOCK_ROWS = 97
    try:
        assert _moved(FIXTURES[name], monkeypatch, mutate) > 1e3 * TOLERANCE
    finally:
        _moments._BLOCK_ROWS = saved


@pytest.mark.parametrize("mutate", [_outer_scales, _own_held_out_scales])
def test_each_mutation_of_the_held_out_loss_moves_the_losses(
    mutate: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = FIXTURES["arm-theorem"]
    clean = np.asarray(_fit(fixture).losses)
    with monkeypatch.context() as patch:
        mutate(patch)
        wrong = np.asarray(_fit(fixture).losses)
    assert np.max(np.abs(wrong - clean) / (1.0 + np.abs(clean))) > 1e3 * TOLERANCE


# ------------------------------------------------------------------ diagnostics


def _diagnostics_case(case: str) -> Any:
    if case == "policy":
        return direct._dose_fit(Shift(0.5, cap=None), direct.DOSE_SUPPORT)
    frame = direct._arm_law(500, 21)[0]
    if case == "arm":
        return direct._fit(frame)
    frame["wt"] = np.random.default_rng(21).gamma(2.0, 0.5, frame.shape[0])
    return direct._fit(frame, design={"weights": "wt"})


@pytest.mark.parametrize("block", [5, None], indirect=True)
@pytest.mark.parametrize("case", ["arm", "weighted arm", "policy"])
def test_the_streamed_diagnostics_equal_main_s(block: int | None, case: str) -> None:
    result = _diagnostics_case(case)
    weights = np.asarray(result.data.weights, dtype=float)
    assert (case == "weighted arm") == bool(np.ptp(weights) > 0.0)
    for stage in result.stacks[0]:
        representer = stage.direct
        cell, cell_star, balance = direct_diagnostics_dense(representer, stage.level, weights)
        assert stage.diagnostics.direct.balance == pytest.approx(balance, rel=1e-12, abs=1e-14)
        recomputed = direct_diagnostics(representer, stage.level, weights)
        member = representer.member(stage.level)
        dense_loss = held_out_loss(member.alpha, member.alpha_star, cell, cell_star, weights)
        assert recomputed.loss == dense_loss
        assert recomputed.balance == pytest.approx(balance, rel=1e-12, abs=1e-14)


def test_the_balance_reads_the_member_s_own_representer() -> None:
    """Witness: the balance at another arm's representer is far from the member's own."""
    result = _diagnostics_case("arm")
    weights = np.asarray(result.data.weights, dtype=float)
    stages = result.stacks[0]
    assert len(stages) == 2
    own = [stage.diagnostics.direct.balance for stage in stages]
    for stage, other in ((stages[0], stages[1]), (stages[1], stages[0])):
        representer = stage.direct
        swapped = replace(
            representer.member(stage.level), alpha=other.direct.member(other.level).alpha
        )
        wrong = 0.0
        every = np.arange(weights.shape[0])
        for fold, fit in enumerate(swapped.fits):
            test = representer.folds == fold
            observed = representer.columns(fold, stage.level, None, every)[test] / fit.scales
            star = representer.columns(fold, stage.level, stage.level, every)[test] / fit.scales
            wrong = max(wrong, held_out_balance(observed, star, swapped.alpha[test], weights[test]))
        assert abs(wrong - own[stages.index(stage)]) > 1e-3 * own[stages.index(stage)]


def test_the_balance_mask_drops_constant_columns() -> None:
    """``held_out_balance``'s ``sd > 0`` mask: the cell column is constant on the arm's rows."""
    result = direct._fit(direct._arm_law(400, 22)[0])
    weights = np.asarray(result.data.weights, dtype=float)
    stage = result.stacks[0][0]
    _, _, balance = direct_diagnostics_dense(stage.direct, stage.level, weights)
    assert np.isfinite(balance)
    assert stage.diagnostics.direct.balance == pytest.approx(balance, rel=1e-12, abs=1e-14)


# ------------------------------------------------------------------ memory


def _peak(solver: Any, n: int) -> int:
    rng = np.random.default_rng(4)
    history = rng.uniform(-1, 1, (n, 3))
    dictionary = fit_dictionary(
        None,
        history,
        np.ones(n, dtype=bool),
        names=("W1", "W2", "W3"),
        declared_continuous=(True, True, True),
        n_max=16_000,
    )
    cell = (rng.uniform(size=n) < 0.5).astype(float)

    class Source:
        p = dictionary.n_columns
        members = 1

        def __init__(self) -> None:
            self.n = n

        def columns(self, rows: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
            q = dictionary.evaluate(history[rows])
            return [(q * cell[rows][:, None], q)]

    settings = {
        "penalty": "cv",
        "tuning": "theorem",
        "c2": 0.1,
        "c3": 0.1,
        "max_iter": 10,
        "inner_folds": 5,
        "rng": np.random.default_rng(0),
    }
    tracemalloc.start()
    try:
        if solver is fit_direct_dense:
            q = dictionary.evaluate(history)
            solver(q * cell[:, None], q, np.ones(n), np.arange(n), **settings)
        else:
            md.fit_streamed(Source(), np.ones(n), np.arange(n), **settings)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.skipif(tracemalloc.is_tracing(), reason="another tracer is running")
def test_the_streamed_fit_holds_no_n_by_p_array(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_moments, "_BLOCK_ROWS", 300)
    n, p = 4_000, 217  # J = 6 cosine terms of three columns, fixed by n_max
    streamed = _peak(md.fit_streamed, 4 * n) - _peak(md.fit_streamed, n)
    dense = _peak(fit_direct_dense, 4 * n) - _peak(fit_direct_dense, n)
    # Per-row vectors: the inner assignment and its order, the masks and the weights, at most
    # 12 of 8 bytes, plus a block.
    assert streamed <= 3 * n * 8 * 12 + 300 * p * 8 * 4
    assert dense >= 3 * n * p * 8


# ------------------------------------------------------------------ edges


@pytest.mark.parametrize("block", [13, None], indirect=True)
@pytest.mark.parametrize("name", sorted(EDGES))
def test_the_streamed_fit_takes_every_dense_decision_at_the_edges(
    block: int | None, name: str
) -> None:
    fixture = EDGES[name]
    dense, streamed = _fit(fixture, fit_direct_dense), _fit(fixture)
    for field in DISCRETE:
        a, b = getattr(streamed, field), getattr(dense, field)
        if a is None or b is None:
            assert a is b
        else:
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=field)
    losses, reference = np.asarray(streamed.losses), np.asarray(dense.losses)
    np.testing.assert_array_equal(np.isinf(losses), np.isinf(reference))
    finite = np.isfinite(reference)
    np.testing.assert_allclose(losses[finite], reference[finite], rtol=TOLERANCE, atol=TOLERANCE)
    for a, b in zip(_alpha(fixture, streamed), _alpha(fixture, dense), strict=True):
        if np.any(b):
            assert _gap(a, b) <= TOLERANCE
        else:
            assert not np.any(a)


def test_the_edge_fixtures_reach_their_edges() -> None:
    """Each edge fixture exercises the branch it names, so the comparison above reads it."""
    assert any(np.isinf(_fit(EDGES["wide-theorem"]).losses))
    assert _fit(EDGES["appendix-max-iter-2"]).passes == 2
    assert _fit(EDGES["appendix-max-iter-0"]).passes == 0
    zero = _fit(EDGES["zero-weights-zero-column"])
    assert zero.scales[5] == 1.0
    # Negative weights take the full-product Gram update in place of dsyrk.
    calls = {"dsyrk": 0}
    dsyrk = _moments.dsyrk

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls["dsyrk"] += 1
        return dsyrk(*args, **kwargs)

    fixture = EDGES["negative-weights"]
    folds = md.inner_assignment(fixture.units, 5, np.random.default_rng(0))
    blocks = Blocks(ArraySource(fixture.observed, fixture.intervened, None), folds, 5, cache=False)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_moments, "dsyrk", counted)
        FoldMoments.accumulate(blocks, fixture.weights, low=False)
    assert calls["dsyrk"] < len(blocks.parts)


# ------------------------------------------------------------------ members fitted together


def _members_case(policy: bool) -> tuple[Any, Any, np.ndarray, np.ndarray, np.ndarray]:
    """Three arms on a categorical history, or two policies that share one observed state.

    At ``n = 1,500`` the cross-validated paths stay bounded and solve in seconds; at a few
    hundred rows their small penalties approach the unbounded region and take minutes.
    """
    rng = np.random.default_rng(0)
    n = 1_500
    history = np.column_stack(
        [rng.integers(0, 3, n).astype(float), rng.uniform(-1, 1, n), rng.normal(size=n)]
    )
    a = rng.integers(0, 3, n).astype(float)
    seen = (rng.uniform(size=n) < 0.9).astype(float)
    weights = rng.gamma(2.0, 0.5, n)
    weights /= weights.mean()
    units = np.repeat(np.arange(n), rng.integers(1, 4, n))[:n]
    names: tuple[str, ...] = ("C", "W1", "W2")
    continuous = (False, True, True)
    if policy:
        dose = rng.normal(0.3 * history[:, 1], 1.0)
        observed = np.column_stack([history, dose])
        names, continuous = (*names, "D"), (*continuous, True)
        levels: tuple[float, ...] = (0.0, 1.0)
        states = {
            0.0: np.column_stack([history, dose + 0.5]),
            1.0: np.column_stack([history, dose - 0.3]),
        }
        cells = dict.fromkeys(levels, seen)
    else:
        observed = history
        levels = (0.0, 1.0, 2.0)
        states = dict.fromkeys(levels, history)
        cells = {level: (a == level) * seen for level in levels}
    point = PointHistory(
        names,
        observed,
        (False,) * len(names),
        levels,
        tuple(f"m{k}" for k in range(len(levels))),
        states,
        cells,
        policy,
    )
    dictionary = fit_dictionary(
        None, observed, np.ones(n, dtype=bool), names=names, declared_continuous=continuous, n_max=n
    )
    rows = np.flatnonzero(rng.uniform(size=n) < 0.8)
    return dictionary, point, rows, weights, units


MEMBER_SETTINGS = [
    {"penalty": penalty, "tuning": tuning}
    for tuning in ("theorem", "appendix")
    for penalty in ("cv", 0.75)
]


def _members(
    dictionary: Any, point: Any, rows: np.ndarray, weights: np.ndarray, units: np.ndarray, **kw: Any
) -> list[Any]:
    return md.fit_members(
        stage_source(dictionary, point, point.levels, rows),
        weights[rows],
        units[rows],
        c2=0.1,
        c3=0.1,
        max_iter=10,
        inner_folds=5,
        rng=np.random.default_rng(3),
        where=[str(level) for level in point.levels],
        **kw,
    )


@pytest.mark.parametrize("block", [97, None], indirect=True)
@pytest.mark.parametrize("settings", MEMBER_SETTINGS, ids=lambda s: f"{s['tuning']}-{s['penalty']}")
@pytest.mark.parametrize("policy", [False, True], ids=["arms", "policies"])
def test_each_member_fitted_with_the_others_equals_it_fitted_alone(
    block: int | None, settings: dict[str, Any], policy: bool
) -> None:
    """Bit for bit: the shared evaluation, the zero-row skip and the shared Gram change nothing."""
    dictionary, point, rows, weights, units = _members_case(policy)
    together = _members(dictionary, point, rows, weights, units, **settings)
    for level, fit in zip(point.levels, together, strict=True):
        alone = md.fit_streamed(
            stage_source(dictionary, point, (level,), rows),
            weights[rows],
            units[rows],
            c2=0.1,
            c3=0.1,
            max_iter=10,
            inner_folds=5,
            rng=np.random.default_rng(3),
            where=str(level),
            **settings,
        )
        for field in ("rho", "scales", "losses", "c1", "passes", "sweeps", "level"):
            np.testing.assert_array_equal(
                np.asarray(getattr(fit, field)), np.asarray(getattr(alone, field)), err_msg=field
            )


def _member_alphas(point: Any, dictionary: Any, rows: np.ndarray, fits: list[Any]) -> np.ndarray:
    source = stage_source(dictionary, point, point.levels, rows)
    columns = source.columns(np.arange(source.n))
    return np.concatenate(
        [(b / fit.scales) @ fit.rho for (b, _), fit in zip(columns, fits, strict=True)]
    )


def _member_moved(mutate: Any, monkeypatch: pytest.MonkeyPatch) -> float:
    """The largest relative change of the arms' representers that ``mutate`` makes."""
    case = _members_case(False)
    dictionary, point, rows, *_ = case
    clean = _member_alphas(point, dictionary, rows, _members(*case, penalty="cv", tuning="theorem"))
    with monkeypatch.context() as patch:
        mutate(patch)
        wrong = _members(*case, penalty="cv", tuning="theorem")
    return _gap(_member_alphas(point, dictionary, rows, wrong), clean)


def _cell_at_intervention(patch: pytest.MonkeyPatch) -> None:
    """The observed cell applied to the columns at the intervention state as well."""
    columns = direct_module._StageSource.columns

    def celled(self: Any, local: np.ndarray) -> Any:
        rows = self.rows[local]
        return [
            (b, bs * self.history.cells[level][rows][:, None])
            for (b, bs), level in zip(columns(self, local), self.levels, strict=True)
        ]

    patch.setattr(direct_module._StageSource, "columns", celled)


def _cell_weight(patch: pytest.MonkeyPatch) -> None:
    """Each arm's ``G``, ``M`` and scales divided by its cell's weight in place of ``W_T``."""
    training = FoldMoments.training

    def by_cell(self: FoldMoments, held: int | None) -> Any:
        # Column 0 of the default dictionary is 1, so its diagonal entry is the cell's weight.
        # The packed upper triangle starts with entry (0, 0).
        cell = tuple(float(g[0]) for g in self.gram)
        return training(replace(self, weight=cell), held)

    patch.setattr(FoldMoments, "training", by_cell)


@pytest.mark.parametrize("mutate", [_cell_at_intervention, _cell_weight])
def test_each_mutation_of_a_member_moves_the_arms(
    mutate: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _member_moved(mutate, monkeypatch) > 1e3 * TOLERANCE


def test_folds_dealt_by_row_move_the_representer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inner folds by row, not by unit: the fixture's clusters hold several rows."""
    fixture = FIXTURES["arm-theorem"]
    assert np.unique(fixture.units).size < fixture.units.size
    assign = md.inner_assignment

    def by_row(units: np.ndarray, folds: int, rng: np.random.Generator) -> np.ndarray:
        return assign(np.arange(np.asarray(units).shape[0]), folds, rng)

    assert _moved(
        fixture, monkeypatch, lambda patch: patch.setattr(md, "inner_assignment", by_row)
    ) > (1e3 * TOLERANCE)


def test_an_arm_read_at_another_arm_s_state_is_exactly_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prediction at another arm's state reads ``cell_at = 0``; the mutation reads 1."""
    case = _members_case(False)
    dictionary, point, *_ = case
    fits = _members(*case, penalty="cv", tuning="theorem")
    folds = np.zeros(point.observed.shape[0], dtype=np.int64)
    requests = [(0.0, 1.0), (0.0, 0.0)]
    by_level = {level: (fit,) for level, fit in zip(point.levels, fits, strict=True)}
    clean = direct_module._evaluate((dictionary,), by_level, folds, point, requests)
    assert not np.any(clean[(0.0, 1.0)]) and np.any(clean[(0.0, 0.0)])
    monkeypatch.setattr(type(point), "cell_at", lambda self, member, state: None)
    wrong = direct_module._evaluate((dictionary,), by_level, folds, point, requests)
    assert np.any(wrong[(0.0, 1.0)])


# ------------------------------------------------------------------ rounding bounds


def _row_bound(columns: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """``2 p eps sum_k |b_k / s_k| |rho_k|``: a row's product, by any summation order."""
    return 2 * columns.shape[1] * EPS * (np.abs(columns) @ np.abs(rho))


@pytest.mark.parametrize("block", [1, 7, None], indirect=True)
@pytest.mark.parametrize("policy", [False, True], ids=["arms", "policies"])
def test_the_library_s_representer_is_within_each_row_s_bound(
    block: int | None, policy: bool
) -> None:
    """``_evaluate``'s blockwise ``alpha`` and ``alpha*`` against the whole product, per row."""
    case = _members_case(policy)
    dictionary, point, *_ = case
    fits = _members(*case, penalty="cv", tuning="theorem")
    every = np.arange(point.observed.shape[0])
    folds = np.zeros(every.size, dtype=np.int64)
    by_level = {level: (fit,) for level, fit in zip(point.levels, fits, strict=True)}
    requests = [(level, state) for level in point.levels for state in (None, level)]
    streamed = direct_module._evaluate((dictionary,), by_level, folds, point, requests)
    for level, fit in by_level.items():
        (fit,) = fit
        for state in (None, level):
            columns = direct_module._columns(dictionary, point, level, state, every) / fit.scales
            whole = columns @ fit.rho
            gap = np.abs(streamed[(level, state)] - whole)
            assert np.all(gap <= _row_bound(columns, fit.rho)), (level, state)


@pytest.mark.parametrize("block", [1, 7, None], indirect=True)
@pytest.mark.parametrize("name", ["arm-theorem", "policy-theorem", "categorical-appendix"])
def test_the_held_out_losses_and_loadings_are_within_their_rounding_bounds(
    block: int | None, name: str
) -> None:
    fixture = FIXTURES[name]
    fit = _fit(fixture)
    w = fixture.weights
    folds = md.inner_assignment(fixture.units, 5, np.random.default_rng(0))
    blocks = Blocks(
        ArraySource(fixture.observed, fixture.intervened, fixture.low), folds, 5, cache=False
    )
    b, bs = fixture.observed / fit.scales, fixture.intervened / fit.scales
    alpha, star = b @ fit.rho, bs @ fit.rho
    d_alpha, d_star = _row_bound(b, fit.rho), _row_bound(bs, fit.rho)
    # Per held-out loss: the sum of w (2 |alpha| d_alpha + 2 d_alpha*) plus the summation's own.
    paths = [
        [{1.0: (SimpleNamespace(rho=fit.rho), 0, 0.0)} for _ in range(5)],
    ]
    streamed = md._held_out_losses(blocks, w, [[fit.scales] * 5], paths, [1.0])[0]
    for fold in range(5):
        held = folds == fold
        reference = riesz_loss(b[held], bs[held], w[held], fit.rho)
        aw = np.abs(w[held])
        bound = float(
            np.sum(aw * (2 * np.abs(alpha[held]) * d_alpha[held] + 2 * d_star[held]))
            + held.sum() * EPS * np.sum(aw * (alpha[held] ** 2 + 2 * np.abs(star[held])))
        )
        assert abs(streamed[fold][1.0] - reference) <= bound
    # Per loading: D_k^2 W is a weighted sum of t^2, t = bt_k alpha - bt*_k.
    problem = SimpleNamespace(held=0, scales=fit.scales, total=float(np.sum(w[folds != 0])))
    state = SimpleNamespace(problem=problem, member=0, current=fit.rho, low=None)
    (loading,) = md._loadings(blocks, w, [state])
    train = folds != 0
    t = b[train] * alpha[train, None] - bs[train]
    d_t = np.abs(b[train]) * d_alpha[train, None] + EPS * (np.abs(t) + np.abs(bs[train]))
    aw = np.abs(w[train])[:, None]
    bound = np.sum(aw * (2 * np.abs(t) * d_t + d_t**2), axis=0) + train.sum() * EPS * np.sum(
        aw * t**2, axis=0
    )
    reference = np.sum(w[train][:, None] * t**2, axis=0)
    assert np.all(np.abs(loading**2 * problem.total - reference) <= bound)


@pytest.mark.parametrize("case", ["arm theorem", "arm appendix", "policy"])
def test_no_library_evaluation_of_the_dictionary_exceeds_a_block(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end (fit, prediction, diagnostics): every evaluation reads one block or fewer."""
    monkeypatch.setattr(_moments, "_BLOCK_ROWS", 40)
    sizes: list[int] = []
    for name in ("evaluate", "low_columns"):
        method = getattr(StageDictionary, name)

        def spy(self: StageDictionary, history: Any, _method: Any = method) -> Any:
            sizes.append(int(np.asarray(history).shape[0]))
            return _method(self, history)

        monkeypatch.setattr(StageDictionary, name, spy)
    if case == "policy":
        direct._dose_fit(Shift(0.5, cap=None), direct.DOSE_SUPPORT)
    else:
        representer = DirectRiesz(tuning=case.split()[1])
        direct._fit(direct._arm_law(500, 1)[0], representer=representer)
    assert sizes
    assert max(sizes) <= 40


def test_the_loss_from_moments_breaks_the_bound_under_cancellation() -> None:
    """Control: the held-out loss must be summed row-wise, not read from the fold's moments.

    At the coefficients the L1 solver reaches, ``rho' S rho - 2 m' rho`` equals the row-wise
    sum within rounding. With a near-duplicate column and cancelling coefficients of 1e6, the
    row-wise loss stays within its bound, and the moment form, which squares the cancellation
    inside ``S``, breaks it.
    """
    fixture = FIXTURES["arm-theorem"]
    w = fixture.weights
    rng = np.random.default_rng(0)
    noise = 1e-6 * rng.standard_normal(fixture.observed.shape[0])
    observed = np.column_stack(
        [fixture.observed, fixture.observed[:, 1] + noise * fixture.observed[:, 0]]
    )
    intervened = np.column_stack(
        [
            fixture.intervened,
            fixture.intervened[:, 1] + 1e-6 * rng.standard_normal(observed.shape[0]),
        ]
    )
    scales = column_scales(observed, w)
    rho = np.zeros(observed.shape[1])
    rho[: fixture.observed.shape[1]] = _fit(fixture).rho
    rho[1] += 1e6
    rho[-1] -= 1e6
    folds = md.inner_assignment(fixture.units, 5, np.random.default_rng(0))
    blocks = Blocks(ArraySource(observed, intervened, None), folds, 5, cache=False)
    paths = [[{1.0: (SimpleNamespace(rho=rho), 0, 0.0)} for _ in range(5)]]
    rows = md._held_out_losses(blocks, w, [[scales] * 5], paths, [1.0])[0]
    sums = FoldMoments.accumulate(blocks, w, low=False)
    b, bs = observed / scales, intervened / scales
    alpha, star = b @ rho, bs @ rho
    d_alpha, d_star = _row_bound(b, rho), _row_bound(bs, rho)
    broken = 0
    for fold in range(5):
        held = folds == fold
        reference = riesz_loss(b[held], bs[held], w[held], rho)
        aw = np.abs(w[held])
        bound = float(
            np.sum(aw * (2 * np.abs(alpha[held]) * d_alpha[held] + 2 * d_star[held]))
            + held.sum() * EPS * np.sum(aw * (alpha[held] ** 2 + 2 * np.abs(star[held])))
        )
        gram = _moments._unpack(sums.gram[fold], blocks.p) / np.outer(scales, scales)
        moment = sums.moment[fold] / scales
        from_moments = float(rho @ gram @ rho - 2 * moment @ rho)
        assert abs(rows[fold][1.0] - reference) <= bound
        broken += abs(from_moments - reference) > bound
    assert broken == 5
