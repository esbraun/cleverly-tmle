"""The classifier ratio's stacked design is built in place, with the values ``vstack`` gives (9y)."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from cleverly.learners import density_ratio


def _reference(parts: list[np.ndarray], h: np.ndarray, keep: np.ndarray) -> np.ndarray:
    return np.vstack([np.column_stack([part, h[keep]]) for part in parts])


@pytest.mark.parametrize("rows", [None, 1, 3, 7])
@pytest.mark.parametrize("n_parts", [1, 3])
@pytest.mark.parametrize(("n", "p"), [(0, 4), (1, 4), (40, 1), (57, 5)])
@pytest.mark.parametrize("part_dtype", [np.float64, np.float32])
def test_stacked_design_matches_vstack_bitwise(
    rows: int | None,
    n_parts: int,
    n: int,
    p: int,
    part_dtype: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if rows is not None:
        monkeypatch.setattr(density_ratio, "_STACK_ELEMENTS", rows * p)
    rng = np.random.default_rng(n * 10 + p)
    h = rng.standard_normal((n + 3, p))
    h[rng.random(h.shape) < 0.05] = -0.0
    # A strict subset of the rows, out of the identity order, as a fold's kept units are.
    keep = np.sort(rng.choice(n + 3, size=n, replace=False))
    parts = [rng.standard_normal((n, 2)).astype(part_dtype) for _ in range(n_parts)]
    expected = _reference(parts, h, keep)
    found = density_ratio._stacked_design(parts, h, keep)
    assert found.dtype == expected.dtype
    assert found.shape == expected.shape
    assert found.flags.c_contiguous
    assert found.tobytes() == expected.tobytes()


def test_stack_blocks_are_the_declared_size(monkeypatch: pytest.MonkeyPatch) -> None:
    # Three rows a block over seven kept rows: blocks end inside a part, at 3, 6 and 7.
    monkeypatch.setattr(density_ratio, "_STACK_ELEMENTS", 3 * 2)
    seen: list[int] = []

    class Recording(np.ndarray):
        def __getitem__(self, index):  # type: ignore[no-untyped-def]
            if isinstance(index, np.ndarray):
                seen.append(index.size)
            return super().__getitem__(index)

    h = np.arange(20.0).reshape(10, 2).view(Recording)
    keep = np.array([0, 2, 3, 5, 6, 8, 9])
    density_ratio._stacked_design([np.zeros((7, 1)), np.ones((7, 1))], h, keep)
    assert seen == [3, 3, 1, 3, 3, 1]


def test_stacked_design_holds_one_block_besides_the_design(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = 16
    p = 40
    monkeypatch.setattr(density_ratio, "_STACK_ELEMENTS", rows * p)
    rng = np.random.default_rng(5)
    h = rng.standard_normal((20_000, p))
    keep = np.arange(0, 20_000, 2)
    parts = [rng.standard_normal((keep.size, 1)) for _ in range(2)]
    tracemalloc.start()
    try:
        design = density_ratio._stacked_design(parts, h, keep)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # The design, one block of history rows and its index slice; stacking whole blocks held
    # a second design.
    assert peak <= design.nbytes + 2 * rows * p * 8 + 1024
