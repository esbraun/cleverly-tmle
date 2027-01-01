"""Observed first failures and the variation of a derived incidence across them."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import fsum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .influence import ParameterEstimate

_TIE = 1e-6


@dataclass(frozen=True)
class Path:
    """One draw's support, shared across causes and horizons of the same plan.

    Parameters
    ----------
    label : str
        Resolved regimen label.
    horizon : int
        Last fitted visit index.
    seen : tuple
        Observed pairs of cause and first failure visit.
    survivor : bool
        Whether an eligible terminal follower remains event-free.
    full : bool
        Whether the terminal set is nonempty and has no survivor.
    supplemented : bool
        Whether the carried hazard supplement covers that set.
    """

    label: str
    horizon: int
    seen: tuple[tuple[str, int], ...]
    survivor: bool
    full: bool
    supplemented: bool = False


@dataclass(frozen=True)
class Leaf:
    """One signed contribution to the slope in a cumulative incidence.

    Parameters
    ----------
    path : Path
        The draw's observed support for this plan.
    cause : str
        Declared cause.
    horizon : int
        Visit of this incidence.
    value : float
        Signed weight on the reported scale before cancellation.
    level : str
        Name of the level for checking its variance loading, empty on a projection.
    """

    path: Path
    cause: str
    horizon: int
    value: float
    level: str = ""


def loaded(estimate: ParameterEstimate, level: str, horizon: int, *, unit: bool) -> bool:
    """Check the carried column, including after a variance replacement."""
    node = estimate.node
    if node is None:
        return False
    loads = node.loadings
    if level not in loads.levels or horizon not in loads.times:
        return False
    k = loads.levels.index(level)
    gradient = node.gradient[k]
    return bool(
        (gradient == 1 if unit else gradient != 0)
        and np.any(loads.loadings[:, k, loads.times.index(horizon)] > 0)
    )


def combine(inputs: Sequence[ParameterEstimate], slopes: np.ndarray) -> tuple[Leaf, ...]:
    """Expand on the reported scale. A lost terminal loading affects the whole plan."""
    # A stored input may already have lost its exemption on a variance copy.
    # Check its terminal terms too if a sibling still carries the supplement.
    paid = {v.path.label for e in inputs for v in e._incidence if v.path.supplemented}
    missing = set()
    leaves = []
    for e, b in zip(inputs, slopes, strict=True):
        terminal: dict[tuple[Path, str], list[float]] = defaultdict(list)
        for leaf in e._incidence:
            value = float(b) * leaf.value
            leaves.append(replace(leaf, value=value))
            if leaf.path.label in paid and leaf.horizon == leaf.path.horizon:
                terminal[leaf.path, leaf.level].append(value)
        for (path, level), terms in terminal.items():
            if fsum(terms) != 0 and not loaded(e, level, path.horizon, unit=False):
                missing.add(path.label)
    if not missing:
        return tuple(leaves)
    unpaid = {
        leaf.path.label: replace(leaf.path, supplemented=False)
        for leaf in leaves
        if leaf.path.label in missing
    }
    return tuple(
        replace(leaf, path=unpaid[leaf.path.label]) if leaf.path.label in unpaid else leaf
        for leaf in leaves
    )


def withhold(leaves: tuple[Leaf, ...], zero: bool) -> bool:
    """Compare the largest missing move to the sum of within-plan ranges."""
    groups: dict[Path, list[Leaf]] = defaultdict(list)
    for leaf in leaves:
        if not leaf.path.supplemented:
            groups[leaf.path].append(leaf)
    gap = width = 0.0
    for path, group in groups.items():
        if (
            zero
            and path.full
            and {c for c, _ in path.seen} <= {v.cause for v in group if v.horizon == path.horizon}
        ):
            return True
        scores = [0.0] if path.survivor else []
        for cause, time in path.seen:
            # One first failure moves all subsequent cumulative indicators.
            values = [v.value for v in group if v.cause == cause and v.horizon >= time]
            score = fsum(values)
            scores.append(0.0 if abs(score) <= _TIE * fsum(map(abs, values)) else score)
        if scores:
            low, high = min(scores), max(scores)
            width += high - low
            if path.full:
                gap = max(gap, low, -high)
    return gap > 0 and width < (1 - _TIE) * gap
