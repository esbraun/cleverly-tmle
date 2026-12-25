"""X142 9z part E: the node pass's shared logit and the density read once per node.

Both are byte-identical rewrites of what they replace, so every check here is exact: a tile
read and fluctuated the new way holds the bytes the old way gave.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from cleverly.dose_response import _clipped_logit, _fluctuate, _fluctuate_from_logit
from cleverly.learners.crossfit import Folds
from cleverly.learners.density import _read_at, fit_conditional_density
from cleverly.utils.bounds import OutcomeFloor


def _density(n: int = 129, support: bool = True):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(11)
    w = rng.normal(size=(n, 3))
    a = w[:, 0] + rng.normal(size=n)
    lower = np.full(n, -np.inf)
    upper = np.full(n, np.inf)
    if support:
        # Some rows' supports cut bins away, so the closing-edge path and empty bins are read.
        cut = rng.random(n) < 0.3
        lower[cut] = np.quantile(a, 0.3)
        upper[cut] = np.quantile(a, 0.8)
    density, _ = fit_conditional_density(
        LogisticRegression(max_iter=500),
        w,
        a,
        np.ones(n),
        Folds(np.arange(n) % 2, 2),
        n_bins=9,
        support=(lower, upper) if support else None,
    )
    return density, a


@pytest.mark.parametrize("support", [True, False])
def test_the_grid_read_is_the_flat_read_byte_for_byte(support: bool) -> None:
    density, a = _density(support=support)
    edges = np.asarray(density.edges)
    # 37 values: inside bins, on every edge, outside the range on both sides, and a NaN.
    inside = np.linspace(edges[0], edges[-1], 37 - edges.size - 3)
    values = np.concatenate([inside, edges, [edges[0] - 1.0, edges[-1] + 1.0, np.nan]])
    assert values.size == 37
    rows = np.arange(a.size)
    grid = density._density_on(rows, values)
    flat = _read_at(
        density._knots(), np.repeat(rows, values.size), np.tile(values, rows.size)
    ).reshape(rows.size, values.size)
    assert grid.flags.c_contiguous
    np.testing.assert_array_equal(grid.view(np.uint64), flat.view(np.uint64))
    assert np.any(grid > 0.0) and np.any(grid == 0.0)


def test_a_subset_of_rows_reads_the_same_grid() -> None:
    density, a = _density()
    rows = np.arange(5, a.size, 3)
    values = np.linspace(a.min(), a.max(), 17)
    full = density._density_on(np.arange(a.size), values)
    np.testing.assert_array_equal(density._density_on(rows, values), full[rows])


def test_the_fluctuation_from_one_logit_is_the_fluctuation() -> None:
    rng = np.random.default_rng(5)
    # Two tiles of different heights, two cells with their own epsilon and node weights,
    # values at and beyond the bound: a logit kept from another tile or cell would differ.
    tiles = [rng.uniform(0.0, 1.0, size=(129, 37)), rng.uniform(0.0, 1.0, size=(61, 37))]
    tiles[0][0, :3] = [0.0, 1.0, 1e-9]
    cells = [(0.3, rng.normal(size=37)), (-1.7, rng.normal(size=37))]
    bound = 1e-6
    for q in tiles:
        log_odds = _clipped_logit(q, OutcomeFloor(bound, 1.0 - bound))
        np.testing.assert_array_equal(log_odds, logit(np.clip(q, bound, 1.0 - bound)))
        for epsilon, h in cells:
            shared = _fluctuate_from_logit(log_odds, h, epsilon)
            alone = _fluctuate(q, h, epsilon, "logistic", OutcomeFloor(bound, 1.0 - bound))
            np.testing.assert_array_equal(shared.view(np.uint64), alone.view(np.uint64))
            reference = expit(logit(np.clip(q, bound, 1.0 - bound)) + epsilon * h)
            np.testing.assert_array_equal(alone, reference)


def test_a_curve_fit_with_the_shared_logit_is_the_per_cell_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two pairs, several cells per pair and several tiles: the node pass gives the same bytes
    with one logit per tile as with ``_fluctuate`` per cell (the code before part E)."""
    import warnings

    import pandas as pd

    from cleverly.dose_response import DoseResponse
    from cleverly.estimators import DoseResponseTMLE
    from cleverly.estimators import dose_response as module

    rng = np.random.default_rng(2)
    n = 400
    w = rng.normal(size=(n, 3))
    a = 0.5 * w[:, 0] + rng.normal(size=n)
    y = rng.binomial(1, expit(0.4 * a + 0.3 * w.sum(axis=1))).astype(float)
    frame = pd.DataFrame({"W0": w[:, 0], "W1": w[:, 1], "W2": w[:, 2], "A": a, "Y": y})
    q = np.quantile(a, [0.05, 0.3, 0.5, 0.7, 0.95])
    sd = float(a.std())

    def fit() -> dict[str, np.ndarray]:
        estimator = DoseResponseTMLE(
            DoseResponse(
                doses=tuple(float(x) for x in q[1:4]),
                bandwidths=(0.5 * sd, sd),
                support=(float(q[0]), float(q[4])),
            ),
            outcome_learner=LogisticRegression(max_iter=500),
            treatment_learner=LogisticRegression(max_iter=500),
            random_state=0,
            n_folds=2,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = estimator.fit(frame, outcome="Y", treatment="A", covariates=["W0", "W1", "W2"])
        table = result.to_frame()
        return {c: table[c].to_numpy() for c in table.columns if table[c].dtype.kind == "f"}

    # Tiles of 64 rows, so a 400-row pass reads seven of them.
    monkeypatch.setattr(module, "_tile_height", lambda rule_nodes: 64)
    shared = fit()
    monkeypatch.setattr(module, "_clipped_logit", lambda q, bound: None)
    per_cell = fit()
    assert shared.keys() == per_cell.keys() and shared
    for column, values in shared.items():
        np.testing.assert_array_equal(values, per_cell[column], err_msg=column)
