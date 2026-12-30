"""Hand-built cells and an independent copy of the boundary-node rule (X353)."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
from scipy import stats

from cleverly.inference.node_variance import NodeLoadings
from cleverly.longitudinal import sequential as sequential_module
from cleverly.longitudinal.hazard import HazardInputs

ALPHA = 0.05
Z = float(stats.norm.ppf(1.0 - ALPHA / 2.0))


def limit(units: int) -> float:
    """The upper limit of a risk with no event among ``units``."""
    return 1.0 if units == 0 else 1.0 - (ALPHA / 2.0) ** (1.0 / units)


def reach_by_enumeration(
    units: np.ndarray, order: np.ndarray, mass: np.ndarray, size: np.ndarray, n: int
) -> float:
    """The reach read one cut at a time, with no sort and no cumulative sum."""
    level = np.array([float(f"{value:.8e}") for value in order])
    used = (mass > 0.0) | (size > 0.0)
    best = 0.0
    for cut in set(level[used]):
        above = used & (level >= cut)
        followers = len(set(units[above & (size > 0.0)]))
        best = max(best, limit(followers) * max(mass[above].sum(), size[above].sum()) / n)
    return best


def expected_loading(
    cell: Any, coefficient: np.ndarray, units: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Each unit's loading of one cell, rebuilt from its rows, order and mass."""
    rows = np.asarray(cell.rows, dtype=bool) & (weights > 0.0)
    size = np.abs(coefficient) * rows
    n, codes = len(size), np.arange(units.max() + 1)
    total = np.array([size[units == unit].sum() for unit in codes])
    if cell.mass is None or not size.any():
        h = limit(len(set(units[rows])))
        return cell.terms * np.sqrt(h * (1.0 - h)) * total
    order = size if cell.order is None else cell.order
    reach = reach_by_enumeration(units, order, cell.mass, size, n)
    if max(np.sum(size[units == unit] > 0.0) for unit in codes) > 1:
        reach = max(reach, reach_by_enumeration(codes, total, total, total, n))
    p = min(limit(int(np.sum(total > 0.0))), 0.5)
    own = cell.terms * np.sqrt(p * (1.0 - p)) * total
    return own * max(1.0, reach * n / (Z * np.sqrt(np.sum(own**2))))


class Group(NamedTuple):
    """``rows`` rows of one stratum, ``treated`` of them in the cell, none with an event."""

    rows: int
    treated: int
    #: The regimen's probability of the cell's treatment.
    share: float
    #: The fitted chance of the treatment.
    chance: float


def hand_inputs(
    groups: Sequence[Group], *, lower: float = 0.0, weights: np.ndarray | None = None
) -> HazardInputs:
    """One visit, two arms: the treated of every group are event-free, the others are not."""
    n = sum(group.rows for group in groups)
    columns = [np.repeat([group[k] for group in groups], [g.rows for g in groups]) for k in (2, 3)]
    share, chance = (np.asarray(column, dtype=float) for column in columns)
    treated = np.concatenate([np.arange(g.rows) < g.treated for g in groups])
    events = np.zeros((n, 1, 1))
    events[np.flatnonzero(~treated)[::7]] = 1.0
    raw = np.column_stack([1.0 - chance, chance])[:, None, :]
    with np.errstate(divide="ignore"):
        unbounded = 1.0 / raw
    return HazardInputs(
        at_risk=np.ones((n, 1), dtype=bool),
        events=events,
        observed=treated.astype(np.int64),
        inverse=1.0 / np.maximum(raw, max(lower, 1e-12)),
        q=np.column_stack([1.0 - share, share])[None],
        weights=np.ones(n) if weights is None else weights / weights.mean(),
        floor=None,
        empty=np.array([[[False], [True]]]),
        full=np.zeros((1, 2), dtype=bool),
        unbounded=unbounded,
    )


def loadings_of(
    clever: np.ndarray, cells: Any, weights: np.ndarray, cluster: np.ndarray | None = None
) -> NodeLoadings:
    """The shipped loadings of one level that reads ``cells`` with the ``clever`` weights."""
    fit = SimpleNamespace(
        hazard_clever=clever,
        hazard_boundary=cells,
        hazard_constant_nodes=tuple(cell.time for cell in cells),
        obs_weights=weights,
    )
    found = sequential_module.boundary_loadings(
        [("level", fit)],  # type: ignore[list-item]
        weights=weights,
        cluster=cluster,
        alpha=ALPHA,
    )
    assert found is not None
    return found


def hand_loadings(inputs: HazardInputs, cluster: np.ndarray | None = None) -> NodeLoadings:
    """The loadings of the one cell of :func:`hand_inputs`."""
    cells = inputs.boundary_cells(0, 1, np.ones((inputs.n, 1, 2)))
    clever = inputs.q_observed()[0][:, None] * inputs.inverse_observed()
    return loadings_of(clever, cells, inputs.weights, cluster)


def half_width(loadings: NodeLoadings) -> float:
    """What the interval of the cell alone reaches."""
    return Z * float(np.sqrt(loadings.bound(np.ones(1))))


def shipped_width(loadings: NodeLoadings) -> float:
    """What it reached with the binomial part alone."""
    return Z * float(np.sqrt(loadings.bound(np.ones(1), decision=True)))
