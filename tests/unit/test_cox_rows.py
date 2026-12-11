"""A Cox fit on rows read in place is the fit on the gathered rows, bit for bit (X171-F8).

``CoxHazard._fit_rows`` and ``select_hazard(rows=)`` read the rows of a shared design without
copying them; their standardization sums the column spreads a block of rows at a time. Each
number must be the one the plain fit on ``X[rows]`` computes, so the continuous-time
longitudinal results do not move.
"""

from __future__ import annotations

import numpy as np
import pytest

from cleverly.survival import CoxHazard, cox
from cleverly.survival.cox import _column_std, select_hazard


def _data(n: int = 900, p: int = 6, seed: int = 3) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    X[:, 0] = rng.integers(0, 2, n)
    X[:, 1] = rng.integers(0, 2, n)
    entry = rng.uniform(0, 1, n)
    time = entry + rng.exponential(np.exp(-0.4 * X[:, 0] + 0.3 * X[:, 2]))
    event = (rng.uniform(size=n) < 0.7).astype(float)
    return X, time, event, entry


def _same(a: CoxHazard, b: CoxHazard) -> None:
    left, right = vars(a), vars(b)
    assert left.keys() == right.keys()
    for key, value in left.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, right[key], err_msg=key)
        elif isinstance(value, float | int | str | bool):
            assert value == right[key], key


@pytest.mark.parametrize("terms", ["treatment", "main", "interaction"])
def test_fit_on_rows_is_the_fit_on_the_gathered_rows(terms: str, monkeypatch) -> None:
    X, time, event, entry = _data()
    rows = np.flatnonzero(np.arange(X.shape[0]) % 3 != 1)
    # Small blocks, so the block-wise gather and spread cross many block edges.
    monkeypatch.setattr(cox, "_block_rows", lambda q: 37)
    plain = CoxHazard(terms).fit(X[rows], time[rows], event[rows], entry=entry[rows])
    in_place = CoxHazard(terms)._fit_rows(X, rows, time[rows], event[rows], entry[rows])
    _same(plain, in_place)


def test_select_hazard_on_rows_is_bit_equal(monkeypatch) -> None:
    X, time, event, entry = _data()
    rows = np.flatnonzero(np.arange(X.shape[0]) % 4 != 0)
    folds = np.arange(rows.size) // 7 % 3
    monkeypatch.setattr(cox, "_block_rows", lambda q: 53)
    library = (CoxHazard("treatment"), CoxHazard("main"), CoxHazard("interaction"))
    plain = select_hazard(library, X[rows], time[rows], event[rows], folds, entry=entry[rows])
    in_place = select_hazard(
        library, X, time[rows], event[rows], folds, entry=entry[rows], rows=rows
    )
    assert plain.losses == in_place.losses
    assert plain.chosen == in_place.chosen
    _same(plain.model, in_place.model)


class _Counted(cox._DesignRows):
    """An array read by rows, counting the rows each read builds."""

    def __init__(self, X: np.ndarray) -> None:
        self.X, self.shape, self.largest = X, X.shape, 0

    def _rows(self, rows: np.ndarray) -> np.ndarray:
        self.largest = max(self.largest, rows.size)
        return self.X[rows]

    def _first(self, rows: np.ndarray) -> np.ndarray:
        return self.X[rows, :1]


def test_select_hazard_on_rows_built_on_read_is_bit_equal(monkeypatch) -> None:
    # X171-F8: the longitudinal segment design is read by rows, a block at a time; the
    # selection is the one on the array, and no read builds more than a block of whole rows.
    X, time, event, entry = _data()
    rows = np.flatnonzero(np.arange(X.shape[0]) % 4 != 0)
    folds = np.arange(rows.size) // 7 % 3
    monkeypatch.setattr(cox, "_block_rows", lambda q: 53)
    library = (CoxHazard("treatment"), CoxHazard("main"), CoxHazard("interaction"))
    on_array = select_hazard(
        library, X, time[rows], event[rows], folds, entry=entry[rows], rows=rows
    )
    source = _Counted(X)
    on_read = select_hazard(
        library, source, time[rows], event[rows], folds, entry=entry[rows], rows=rows
    )
    assert on_array.losses == on_read.losses
    assert on_array.chosen == on_read.chosen
    _same(on_array.model, on_read.model)
    # "main" gathers its training rows whole; every other read is a block.
    assert source.largest == rows.size
    with pytest.raises(ValueError, match="rows="):
        select_hazard(library, source, time, event, np.arange(X.shape[0]) % 3, entry=entry)


@pytest.mark.parametrize("shape", [(1, 3), (5, 2), (1000, 7), (4097, 3)])
def test_column_std_is_numpy_std(shape: tuple[int, int], monkeypatch) -> None:
    Z = np.random.default_rng(shape[0]).normal(3.0, 2.0, size=shape)
    monkeypatch.setattr(cox, "_block_rows", lambda q: 64)
    np.testing.assert_array_equal(_column_std(Z, Z.mean(axis=0)), Z.std(axis=0))


def test_fit_on_rows_holds_one_design_and_its_event_sums(monkeypatch) -> None:
    """Witness: a fit on rows read in place holds its standardized design, the risk-set sums
    of its event times (at most a design's size) and per-row vectors, with small blocks; a
    copy of the gathered rows, of the design or of the event sums adds about one more design.
    The plain fit on ``X[rows]`` peaks at about 3.4 designs here."""
    import gc
    import tracemalloc

    monkeypatch.setattr(cox, "_BLOCK_BYTES", 1 << 16)
    rng = np.random.default_rng(0)
    n, p = 20_000, 12
    X = rng.normal(size=(n, p))
    X[:, 0] = rng.integers(0, 2, n)
    rows = np.sort(rng.choice(n, 15_000, replace=False))
    entry = rng.uniform(0, 1, rows.size)
    time = entry + rng.exponential(1.0, rows.size)
    event = (rng.uniform(size=rows.size) < 0.7).astype(float)
    model = CoxHazard("interaction")
    gc.collect()
    tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        model._fit_rows(X, rows, time, event, entry)
        peak = tracemalloc.get_traced_memory()[1] - start
    finally:
        tracemalloc.stop()
    design = 8 * rows.size * model.coef_.size
    assert peak <= 2.85 * design
