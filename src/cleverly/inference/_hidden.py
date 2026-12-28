"""Variance missing from the rows that distinguish two policies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from .delta import reference_quantile
from .node_variance import hazard_bound


@dataclass(frozen=True, eq=False)
class Node:
    """Columns index levels. A density ratio has just the observed column."""

    taken: IntArray
    bounded: FloatArray
    raw: FloatArray
    active: BoolArray
    continuous: bool = False


@dataclass(frozen=True, eq=False)
class Population:
    rows: IntArray
    weights: FloatArray
    outcome: FloatArray
    target: tuple[int, str | None]
    nodes: tuple[Node, ...]


@dataclass(frozen=True, eq=False)
class PolicyRecord:
    population: Population
    chances: tuple[FloatArray, ...]
    predictions: tuple[FloatArray, ...]
    residuals: Sequence[FloatArray]
    orders: tuple[tuple[FloatArray, FloatArray, bool], ...] = ()
    splits: tuple[PolicyRecord, ...] = ()
    factor_levels: tuple[int, ...] = ()

    def compatible(self, other: PolicyRecord) -> bool:
        if self.splits or other.splits:
            return len(self.splits) == len(other.splits) and all(
                a.compatible(b) for a, b in zip(self.splits, other.splits, strict=True)
            )
        a, b = self.population, other.population
        return a is b or (
            a.target == b.target and np.array_equal(a.rows, b.rows) and len(a.nodes) == len(b.nodes)
        )

    def shared(self, other: PolicyRecord) -> bool:
        if self.splits and other.splits:
            return any(a.shared(b) for a, b in zip(self.splits, other.splits, strict=False))

        def followers(record: PolicyRecord) -> list[IntArray]:
            p = record.population
            live = p.weights > 0
            rows = []
            for node, chance in zip(p.nodes, record.chances, strict=True):
                live = live & node.active & (_observed(chance, node) > 0)
                rows.append(p.rows[live])
            return rows

        return any(
            np.intersect1d(a, b).size
            for a, b in zip(followers(self), followers(other), strict=False)
        )

    def identical(self, other: PolicyRecord) -> bool:
        if self.factor_levels != other.factor_levels or not self.compatible(other):
            return False
        if self.splits:
            return all(a.identical(b) for a, b in zip(self.splits, other.splits, strict=True))
        for k, node in enumerate(self.population.nodes):
            if np.any(_gap(self.chances[k], other.chances[k])[node.active]):
                return False
            if node.continuous and np.any(
                _gap(self.predictions[k], other.predictions[k])[node.active]
            ):
                return False
        return True


def split_record(parts: list[PolicyRecord | None]) -> PolicyRecord | None:
    """Keep each split paired with the same split of the comparator."""
    from dataclasses import replace

    records = tuple(r for r in parts if r is not None)
    if not records or len(records) != len(parts):
        return None
    return replace(records[0], splits=records)


def fold_record(parts: list[PolicyRecord | None]) -> PolicyRecord | None:
    """Combine validation rows with the same equal-fold weights as the stored curve."""
    records = [part for part in parts if part is not None]
    if len(records) != len(parts) or not records:
        return None
    populations = [r.population for r in records]
    rows = np.concatenate([p.rows for p in populations])
    nodes = [p.nodes[0] for p in populations]
    node = Node(
        np.concatenate([x.taken for x in nodes]),
        np.vstack([x.bounded for x in nodes]),
        np.vstack([x.raw for x in nodes]),
        np.concatenate([x.active for x in nodes]),
        nodes[0].continuous,
    )
    population = Population(
        rows,
        np.concatenate([p.weights * (len(rows) / (len(parts) * len(p.rows))) for p in populations]),
        np.concatenate([p.outcome for p in populations]),
        populations[0].target,
        (node,),
    )
    return PolicyRecord(
        population,
        (np.vstack([r.chances[0] for r in records]),),
        (np.vstack([r.predictions[0] for r in records]),),
        (np.concatenate([r.residuals[0] for r in records]),),
        (
            (
                np.vstack([r.orders[0][0] for r in records]),
                np.vstack([r.orders[0][1] for r in records]),
                any(r.orders[0][2] for r in records),
            ),
        )
        if all(r.orders for r in records)
        else (),
    )


def _observed(x: FloatArray, node: Node) -> FloatArray:
    return np.where(node.taken >= 0, x[np.arange(len(x)), node.taken], 0.0)


def _gap(a: FloatArray, b: FloatArray) -> FloatArray:
    return np.where(np.abs(a - b) <= 1e-12 * np.maximum(a, b), 0.0, a - b)


def _reach(
    order: FloatArray, mass: FloatArray, y: FloatArray, alpha: float, value: int | None = None
) -> float:
    """Maximize over whole ties. Missing outcomes count towards mass only."""
    if not order.size:
        return 0.0
    idx = np.argsort(-order, kind="stable")
    c = order[idx]
    y = y[idx]
    seen = np.isfinite(y)
    m = np.cumsum(seen)
    lo = np.minimum.accumulate(np.where(seen, y, np.inf))
    hi = np.maximum.accumulate(np.where(seen, y, -np.inf))
    # A zero raw chance gives an infinite weight, distinct from every finite weight.
    with np.errstate(invalid="ignore"):
        distinct = np.abs(np.diff(c)) > 1e-9 * np.maximum(abs(c[1:]), abs(c[:-1]))
    end = np.r_[distinct | (np.isfinite(c[1:]) != np.isfinite(c[:-1])), True]
    hidden = lo == hi if value is None else (lo == value) & (hi == value)
    keep = end & ((m == 0) | hidden)
    if not keep.any():
        return 0.0
    counts = m[keep]
    v = np.where(counts, lo[keep], 0.0)
    q = np.fromiter((hazard_bound(int(i), alpha) if i else 1.0 for i in counts), float)
    return float(np.max(q * np.maximum(v, 1 - v) * np.cumsum(mass[idx])[keep]))


def _cuts(
    weight: FloatArray, mass: FloatArray, y: FloatArray, prediction: FloatArray, alpha: float
) -> float:
    return max(
        _reach(weight, mass, y, alpha),
        _reach(-prediction, mass, y, alpha, 0),
        _reach(prediction, mass, y, alpha, 1),
    )


def _groups(
    one: PolicyRecord, zero: PolicyRecord, alpha: float
) -> list[tuple[int, int, FloatArray, float]]:
    """The node, sign, residual and variance bound of each group."""
    p = one.population
    if not one.compatible(zero):
        return []
    total = p.weights.sum()
    share = p.weights.copy()
    groups: list[tuple[int, int, FloatArray, float]] = []
    z = reference_quantile(alpha)
    for k, node in enumerate(p.nodes):
        a, b = one.chances[k], zero.chances[k]
        gaps = _gap(a, b)
        for level, gap in enumerate(gaps.T):
            for sign, policy in ((1, one), (-1, zero)):
                mass = np.where(node.active, share * np.maximum(sign * gap, 0.0), 0.0)
                use = mass > 0
                if not use.any():
                    continue
                c = np.divide(mass, node.bounded[:, level], out=np.zeros_like(mass), where=use)
                h = np.where(node.taken == level, c, 0.0)
                bounded, before, omitted = (
                    policy.orders[k] if policy.orders else (node.bounded, node.raw, False)
                )
                if bounded is not node.bounded:
                    c = np.divide(mass, bounded[:, level], out=np.zeros_like(mass), where=use)
                e = h * policy.residuals[k]
                last = _observed(policy.predictions[k], node)
                for j in range(k + 1, len(p.nodes)):
                    later = p.nodes[j]
                    ratio = _observed(policy.chances[j], later) / _observed(later.bounded, later)
                    h = h * np.where(later.active, ratio, 1.0)
                    e += np.where(later.active, h * policy.residuals[j], 0.0)
                    last = np.where(later.active, _observed(policy.predictions[j], later), last)
                f = (h > 0) & np.isfinite(p.outcome)
                y = np.where(f, p.outcome, np.nan)
                reach = 0.0
                if not node.continuous:
                    reach = _cuts(
                        c[use], mass[use], y[use], policy.predictions[k][use, level], alpha
                    )
                    raw = before[use, level]
                    if not np.array_equal(raw, bounded[use, level]):
                        with np.errstate(divide="ignore"):
                            reach = max(reach, _reach(mass[use] / raw, mass[use], y[use], alpha))
                if omitted or node.continuous or k + 1 < len(p.nodes):
                    reach = max(reach, _cuts(h[f], h[f], y[f], last[f], alpha))
                groups.append((k, sign, e, float((reach / total / z) ** 2)))
        share = share * np.where(
            node.active, _observed(np.minimum(a, b), node) / _observed(node.bounded, node), 0.0
        )
    return groups


def hidden_variance(one: PolicyRecord, zero: PolicyRecord, alpha: float) -> float:
    """Credit all residuals together before summing within and across nodes."""
    if one.splits or zero.splits:
        if not one.compatible(zero):
            return 0.0
        return float(
            np.mean(
                [
                    np.sqrt(hidden_variance(a, b, alpha))
                    for a, b in zip(one.splits, zero.splits, strict=True)
                ]
            )
            ** 2
        )
    groups = _groups(one, zero, alpha)
    p = one.population
    total = p.weights.sum()
    share = p.weights
    if not groups:
        return 0.0
    squares = np.sum([e**2 for _, _, e, _ in groups], axis=0)
    combined = np.sum([sign * e for _, sign, e, _ in groups], axis=0)
    credit = np.minimum(
        1.0, np.divide(combined**2, squares, out=np.ones_like(share), where=squares > 0)
    )
    parts = np.zeros(len(p.nodes))
    for k, _, e, bound in groups:
        parts[k] += max(0.0, bound - np.sum(credit * e**2) / total**2)
    return float(np.sqrt(parts).sum() ** 2)
