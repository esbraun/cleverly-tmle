"""Independent cut calculation for the interval declarations, using fit records only."""

from __future__ import annotations

from collections.abc import Iterator
from copy import copy
from typing import Any

import numpy as np
from scipy.stats import norm, t

REASON = (
    "Few of the rows that decide this contrast show both outcomes, so its standard error "
    "was raised by a bound. With several treatment times that interval has no coverage evidence."
)


def bare(e: Any) -> Any:
    value = copy(e)
    object.__setattr__(value, "_added", 0.0)
    return value


def without_addition(rows: list[dict[str, Any]], result: Any) -> list[dict[str, Any]]:
    """The rows of a fit's estimates at the interval without the added variance."""
    out = []
    for row in rows:
        e = bare(result.estimates[row["estimand"]])
        lo, hi = e.ci
        out.append(
            dict(
                row,
                std_error=e.std_error,
                ci_lower=lo,
                ci_upper=hi,
                covered=int(lo <= row["truth"] <= hi),
            )
        )
    return out


def reach(
    order: np.ndarray, weights: np.ndarray, outcomes: np.ndarray, target: float | None = None
) -> float:
    if not len(order):
        return 0.0
    indices = np.argsort(-order, kind="stable")
    values = order[indices]
    y = outcomes[indices]
    seen = np.isfinite(y)
    count = np.cumsum(seen)
    lower = np.minimum.accumulate(np.where(seen, y, np.inf))
    upper = np.maximum.accumulate(np.where(seen, y, -np.inf))
    constant = lower == upper
    if target is not None:
        constant &= lower == target
    end = np.append(~np.isclose(values[1:], values[:-1], rtol=1e-9, atol=0), True)
    keep = end & ((count == 0) | constant)
    if not keep.any():
        return 0.0
    m = count[keep]
    chance = np.where(m, -np.expm1(np.log(0.025) / np.maximum(1, m)), 1.0)
    value = np.where(m, lower[keep], 0)
    return np.max(chance * np.maximum(value, 1 - value) * np.cumsum(weights[indices])[keep])


def cuts(weight: np.ndarray, mass: np.ndarray, y: np.ndarray, q: np.ndarray) -> float:
    return max(reach(weight, mass, y), reach(-q, mass, y, 0), reach(q, mass, y, 1))


def observed(node: Any, data: np.ndarray) -> np.ndarray:
    return np.where(node.taken < 0, 0, data[np.arange(len(data)), node.taken])


def ratio(node: Any, chance: np.ndarray) -> np.ndarray:
    return observed(node, chance) / np.where(node.taken < 0, 1, observed(node, node.bounded))


def groups(left: Any, right: Any) -> Iterator[tuple[int, int, np.ndarray, float]]:
    population = left.population
    nodes = population.nodes
    common = population.weights.copy()
    for j, node in enumerate(nodes):
        a, b = left.chances[j], right.chances[j]
        for sign, arm in [(1, left), (-1, right)]:
            gap = (a - b) * sign
            for level in range(gap.shape[1]):
                d = gap[:, level]
                mass = np.where(
                    node.active & (d > 1e-12 * np.maximum(a[:, level], b[:, level])),
                    common * d,
                    0.0,
                )
                use = mass > 0
                if not use.any():
                    continue
                h = np.where(
                    node.taken == level, mass / np.where(use, node.bounded[:, level], 1), 0
                )
                residual = h * arm.residuals[j]
                last = observed(node, arm.predictions[j])
                for k in range(j + 1, len(nodes)):
                    later = nodes[k]
                    h *= np.where(later.active, ratio(later, arm.chances[k]), 1.0)
                    residual += np.where(later.active, h * arm.residuals[k], 0.0)
                    last = np.where(later.active, observed(later, arm.predictions[k]), last)
                follow = (h > 0) & np.isfinite(population.outcome)
                y = np.where(follow, population.outcome, np.nan)
                g, raw, extra = arm.orders[j] if arm.orders else (node.bounded, node.raw, False)
                limit = 0.0
                if not node.continuous:
                    w = mass[use]
                    with np.errstate(divide="ignore"):
                        limit = max(
                            cuts(w / g[use, level], w, y[use], arm.predictions[j][use, level]),
                            reach(w / raw[use, level], w, y[use]),
                        )
                if node.continuous or extra or j + 1 < len(nodes):
                    limit = max(limit, cuts(h[follow], h[follow], y[follow], last[follow]))
                yield j, sign, residual, limit
        common *= np.where(node.active, ratio(node, np.minimum(a, b)), 0.0)


def variance(left: Any, right: Any, *, plain: bool = False) -> float:
    if left.splits:
        return (
            np.mean(
                [
                    np.sqrt(variance(a, b, plain=plain))
                    for a, b in zip(left.splits, right.splits, strict=True)
                ]
            )
            ** 2
        )
    pieces = list(groups(left, right))
    if not pieces:
        return 0.0
    squares = sum(e**2 for _, _, e, _ in pieces)
    total = sum(s * e for _, s, e, _ in pieces)
    credit = np.ones_like(total)
    if not plain:
        credit = np.minimum(1, np.divide(total**2, squares, out=credit, where=squares > 0))
    by_node = np.zeros(len(left.population.nodes))
    for j, _, e, bound in pieces:
        by_node[j] += max(0, (bound / norm.isf(0.025)) ** 2 - np.dot(credit, e**2))
    return (
        by_node.sum() if plain else np.sqrt(by_node).sum() ** 2
    ) / left.population.weights.sum() ** 2


def verify(e: Any) -> bool:
    """Reconstruct the variance, decision, label, asymmetric interval and option union."""
    left, right = (arm._record for arm in e.components)
    multiple = sum(not node.held for node in left.population.nodes) > 1
    hidden = max(0.0, variance(left, right) - (e.node.node_variance if e.node else 0.0))
    flag = multiple and np.sqrt(e.variance + hidden) > 1.3 * (1 + 1e-9) * np.sqrt(e.variance)
    applied = hidden if flag or not multiple else 0.0
    se = np.sqrt(e.variance + applied)
    curve = e.variance if e.policy is None else e.policy.influence_variance
    z = norm.isf(0.025)
    delta = e.acceleration * (2 * z * z + 1)
    distances = np.sqrt(curve + applied) * (
        t.isf(0.025, max(5, e.effective_df)) + np.maximum([-delta, delta], 0)
    )
    if e.policy is not None and e.policy.usable:
        distances = np.maximum(distances, z * np.sqrt(e.policy.policy_variance))
    ends = e.psi + distances * [-1, 1]
    expected_label = "experimental" if flag else e.support._ordinary.label
    return bool(
        np.allclose(
            [hidden, applied, se, *ends],
            [e._hidden, e._added, e.std_error, *e.ci],
            rtol=1e-8,
            atol=0,
        )
        and e.support.label == expected_label
        and (
            not multiple
            or (e._flag == (REASON if flag else "") and (not flag or REASON in e.support.reason))
        )
    )
