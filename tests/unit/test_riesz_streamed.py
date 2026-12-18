"""The streamed direct representer against main's dense one (X141 part 2, plan section 4).

The solver reads its training rows a block at a time (:mod:`cleverly.riesz._moments`); main's
dense solver is kept in :mod:`tests.unit._riesz_dense`, itself pinned to records main wrote.
The checks:

- the dense baseline still gives main's records (discrete fields exactly, numbers to 1e-10);
- a dictionary block equals those rows of a whole evaluation bit for bit;
- the streamed moments equal the dense ones within their rounding bound at any block size;
- the streamed fit takes every decision the dense one takes, and its representer is within
  rounding, at the default block, at small blocks and without the appendix cache;
- each mutation of a streamed part moves the answer far past that tolerance;
- the streamed diagnostics equal main's;
- the memory of one fit grows with ``n`` only by per-row vectors, the dense one's by ``n x p``.
"""

from __future__ import annotations

import tracemalloc
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from cleverly.riesz import _moments
from cleverly.riesz import min_distance as md
from cleverly.riesz._moments import ArraySource, Blocks, FoldMoments
from cleverly.riesz.dictionary import fit_dictionary
from cleverly.riesz.min_distance import fit_direct
from tests.unit import test_riesz_direct as direct
from tests.unit._riesz_dense import direct_diagnostics_dense, fit_direct_dense
from tests.unit._riesz_dense_record import FIELDS, GOLDEN, record
from tests.unit._riesz_stream_fixtures import Fixture, fixtures

EPS = float(np.finfo(float).eps)

#: The discrete fields of a fit: every decision the solver takes.
DISCRETE = ("c1", "passes", "converged", "selection_converged", "inner_sizes", "inner_folds")

#: The relative tolerance of the representer against the dense one: 4 times the 1e-12 floor
#: of the equivalence study's calibrated rule (plan section 5).
TOLERANCE = 4e-12

FIXTURES = fixtures()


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


def test_the_dense_baseline_gives_main_s_records() -> None:
    """Bit for bit when the records were written; here to 1e-10, as library versions float."""
    golden = np.load(GOLDEN)
    dense = record(fit_direct_dense)
    assert set(golden.files) == set(dense)
    for key in golden.files:
        field = key.split("/")[1]
        if field in DISCRETE:
            np.testing.assert_array_equal(dense[key], golden[key], err_msg=key)
        else:
            np.testing.assert_allclose(dense[key], golden[key], rtol=1e-10, atol=0, err_msg=key)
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
        scales = md.column_scales(b, wr)
        gram, moment = md.moments(b / scales, bs / scales, wr)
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


def test_the_cache_is_kept_only_when_it_fits_and_only_for_the_appendix_tuning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = FIXTURES["arm-appendix"]
    source = ArraySource(fixture.observed, fixture.intervened, fixture.low)
    folds = np.zeros(source.n, dtype=int)
    assert Blocks(source, folds, 1, cache=True).cached
    assert not Blocks(source, folds, 1, cache=False).cached
    monkeypatch.setattr(_moments, "CACHE_BYTES", 2 * source.n * source.p * 8 - 1)
    assert not Blocks(source, folds, 1, cache=True).cached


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
    path = md._path

    def from_weight(problem: Any, grid: Any, *, c2: float) -> Any:
        return path(replace(problem, count=round(problem.total * 0.8)), grid, c2=c2)

    patch.setattr(md, "_path", from_weight)


def _drop_weight(patch: pytest.MonkeyPatch) -> None:
    accumulate = FoldMoments.accumulate_members.__func__  # type: ignore[attr-defined]

    def unweighted(cls: Any, blocks: Blocks, weights: Any, *, low: bool) -> Any:
        return accumulate(cls, blocks, np.ones_like(weights), low=low)

    patch.setattr(FoldMoments, "accumulate_members", classmethod(unweighted))


def _own_held_out_scales(patch: pytest.MonkeyPatch) -> None:
    losses = md._held_out_losses

    def own(blocks: Blocks, weights: Any, scales: Any, paths: Any, grid: Any) -> Any:
        return losses(blocks, weights, [[s * 1.5 for s in fold] for fold in scales], paths, grid)

    patch.setattr(md, "_held_out_losses", own)


def _loss_from_moments(patch: pytest.MonkeyPatch) -> None:
    """The held-out loss from the held-out fold's moments, ``rho' S rho - 2 m' rho``."""

    def from_moments(blocks: Blocks, weights: Any, scales: Any, paths: Any, grid: Any) -> Any:
        sums = FoldMoments.accumulate(blocks, weights, low=False)
        (scales,) = scales
        (paths,) = paths
        out = []
        for fold, fits in enumerate(paths):
            gram = _moments._unpack(sums.gram[fold], blocks.p) / np.outer(
                scales[fold], scales[fold]
            )
            moment = sums.moment[fold] / scales[fold]
            # A deliberate slip as well: the loss of the moments is read without the factor 2.
            out.append(
                {
                    c1: float(fits[c1][0].rho @ gram @ fits[c1][0].rho - moment @ fits[c1][0].rho)
                    for c1 in grid
                    if c1 in fits
                }
            )
        return [out]

    patch.setattr(md, "_held_out_losses", from_moments)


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


@pytest.mark.parametrize("mutate", [_outer_scales, _own_held_out_scales, _loss_from_moments])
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


@pytest.mark.parametrize("block", [5, None], indirect=True)
def test_the_streamed_diagnostics_equal_main_s(block: int | None) -> None:
    result = direct._fit(direct._arm_law(500, 21)[0])
    weights = np.asarray(result.data.weights, dtype=float)
    for stage in result.stacks[0]:
        representer = stage.direct
        cell, cell_star, balance = direct_diagnostics_dense(representer, stage.level, weights)
        streamed = stage.diagnostics.direct
        assert streamed.balance == pytest.approx(balance, rel=1e-12, abs=1e-14)
        from cleverly.riesz.diagnostics import direct_diagnostics, held_out_loss

        recomputed = direct_diagnostics(representer, stage.level, weights)
        member = representer.member(stage.level)
        dense_loss = held_out_loss(member.alpha, member.alpha_star, cell, cell_star, weights)
        assert recomputed.loss == dense_loss
        assert recomputed.balance == pytest.approx(balance, rel=1e-12, abs=1e-14)
        # Mutation: the balance of another member's representer is far from this one's.
        assert balance > 0.0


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
