"""``default_points`` from a blockwise Gram against a full-SVD oracle (X142 part G1).

The oracle standardizes the whole design, takes the leading right singular vector of a full
SVD, and applies the same sign and tie rules as the library.  Points must be the same rows,
and scores must agree up to sign.  A design whose top two eigenvalues are equal has no
unique component, so it is checked only for determinism.
"""

from __future__ import annotations

import zlib

import numpy as np
import pytest

from cleverly.validation import _density_checks as dc

TOL = dc.POINT_TIE_TOLERANCE


def _standardized(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def _oracle(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows and scores from a full SVD with the library's sign and tie rules."""
    standardized = _standardized(x)
    _, _, vt = np.linalg.svd(standardized, full_matrices=False)
    loading = vt[0]
    size = np.abs(loading)
    lead = int(np.flatnonzero(size >= size.max() * (1.0 - TOL))[0])
    if loading[lead] < 0:
        loading = -loading
    score = standardized @ loading
    tolerance = TOL * float(np.abs(score).max())
    picks = []
    for q in (0.1, 0.5, 0.9):
        distance = np.abs(score - np.quantile(score, q))
        picks.append(int(np.flatnonzero(distance <= distance.min() + tolerance)[0]))
    return x[picks], score


def _library_score(x: np.ndarray) -> np.ndarray:
    standardized = _standardized(x)
    gram = standardized.T @ standardized
    return standardized @ np.linalg.eigh(gram)[1][:, -1]


def _design(name: str) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    if name == "gaussian":
        return rng.normal(size=(500, 6)) @ rng.normal(size=(6, 6))
    if name == "blocks":
        n = dc.BLOCK_ROWS * 2 + 37
        return rng.normal(size=(n, 4)) @ np.diag([3.0, 1.0, 0.5, 0.2])
    if name == "midpoint":
        # Even n with a median between two rows at equal distance: the lower index wins.
        score = np.array([-3.0, -1.0, 1.0, 3.0, -2.0, 2.0])
        return np.column_stack([score, 0.5 * score])
    if name == "p1":
        return rng.normal(size=(301, 1))
    if name == "duplicated":
        base = rng.normal(size=(400, 3)) @ np.diag([2.0, 1.0, 0.3])
        return np.column_stack([base, base[:, 0]])
    if name == "constant":
        base = rng.normal(size=(400, 3)) @ np.diag([2.0, 1.0, 0.3])
        return np.column_stack([np.full(400, 7.0), base, np.zeros(400)])
    if name == "ties":
        return np.repeat(rng.normal(size=(50, 3)) @ np.diag([2.0, 1.0, 0.3]), 4, axis=0)
    raise AssertionError(name)


NAMES = ("gaussian", "blocks", "midpoint", "p1", "duplicated", "constant", "ties")


@pytest.mark.parametrize("name", NAMES)
def test_points_match_full_svd_oracle(name: str) -> None:
    x = _design(name)
    expected, score = _oracle(x)
    np.testing.assert_array_equal(dc.default_points(x), expected)
    library = _library_score(x)
    sign = np.sign(library @ score) or 1.0
    np.testing.assert_allclose(sign * library, score, rtol=1e-10, atol=1e-10 * np.abs(score).max())


def test_midpoint_tie_takes_lowest_row() -> None:
    x = _design("midpoint")
    # Scores are a multiple of [-3, -1, 1, 3, -2, 2]; the median 0 is 1 from rows 1 and 2.
    points = dc.default_points(x)
    np.testing.assert_array_equal(points[1], x[1])


def test_points_are_rows_of_the_caller_design() -> None:
    x = _design("gaussian")
    before = x.copy()
    points = dc.default_points(x)
    np.testing.assert_array_equal(x, before)
    for row in points:
        assert np.any(np.all(x == row, axis=1))


def test_equal_top_eigenvalues_are_deterministic() -> None:
    # Two independent standardized columns with exactly equal variance and zero correlation:
    # the leading eigenspace is a plane, so only determinism is checked.
    a = np.array([1.0, -1.0, 1.0, -1.0] * 50)
    b = np.array([1.0, 1.0, -1.0, -1.0] * 50)
    x = np.column_stack([a, b])
    first = dc.default_points(x)
    for _ in range(3):
        np.testing.assert_array_equal(dc.default_points(x), first)
    assert first.shape == (3, 2)


def test_constant_design_returns_first_rows() -> None:
    x = np.ones((10, 3))
    np.testing.assert_array_equal(dc.default_points(x), x[:3])


def test_one_dimensional_input_is_a_column() -> None:
    x = np.random.default_rng(3).normal(size=200)
    np.testing.assert_array_equal(dc.default_points(x), dc.default_points(x.reshape(-1, 1)))
