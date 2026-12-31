"""Variance missing from the rows that distinguish two policies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, overload

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from .delta import reference_quantile
from .node_variance import hazard_bound

if TYPE_CHECKING:
    from ..longitudinal.separable import _FactorRecord


@dataclass(frozen=True, eq=False)
class Node:
    """Columns index levels. A density ratio has just the observed column."""

    taken: IntArray
    bounded: FloatArray
    raw: FloatArray
    active: BoolArray
    continuous: bool = False
    held: bool = False


@dataclass(frozen=True, eq=False)
class Population:
    rows: IntArray
    weights: FloatArray
    outcome: FloatArray
    target: tuple[int, str | None]
    nodes: tuple[Node, ...]


@dataclass(frozen=True, eq=False)
class PointPredictions(Sequence[FloatArray]):
    """Keep the fitted arm columns by reference and stack only when read."""

    columns: tuple[FloatArray, ...]

    def __len__(self) -> int:
        return 1

    @overload
    def __getitem__(self, index: int) -> FloatArray: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[FloatArray]: ...

    def __getitem__(self, index: int | slice) -> FloatArray | Sequence[FloatArray]:
        if isinstance(index, slice):
            return (np.column_stack(self.columns),)[index]
        if index not in (0, -1):
            raise IndexError(index)
        return np.column_stack(self.columns)


@dataclass(frozen=True, eq=False)
class PolicyRecord:
    population: Population
    chances: tuple[FloatArray, ...]
    predictions: Sequence[FloatArray]
    residuals: Sequence[FloatArray]
    orders: tuple[tuple[FloatArray, FloatArray, bool], ...] = ()
    splits: tuple[PolicyRecord, ...] = ()
    factor_levels: tuple[int, ...] = ()
    factors: _FactorRecord | None = None
    fold_scale: FloatArray | None = None
    representer: FloatArray | None = None

    @property
    def decisions(self) -> int:
        """Count decisions up to this outcome, including those shared by both plans."""
        if self.factors is not None:
            return 1
        return sum(not node.held for node in self.population.nodes)

    def _policy(self, k: int) -> FloatArray:
        """Read the policy without the fold's share of the estimate."""
        chance = self.chances[k]
        if k == 0 and self.fold_scale is not None:
            return chance / self.fold_scale[:, None]
        return chance

    def _factor_pair(self, other: PolicyRecord) -> bool:
        return (
            self.factors is not None
            and other.factors is not None
            and (len(set(self.factor_levels)) > 1 or len(set(other.factor_levels)) > 1)
        )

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

        if self._factor_pair(other) and self.compatible(other):
            common = set(self.factor_levels).intersection(other.factor_levels)
            p = self.population
            return bool(
                common and np.any((p.weights > 0) & np.isin(p.nodes[0].taken, tuple(common)))
            )

        def followers(record: PolicyRecord) -> list[BoolArray]:
            p = record.population
            live = p.weights > 0
            rows = []
            for k, node in enumerate(p.nodes):
                chance = record._policy(k)
                live = live & node.active & (_observed(chance, node) > 0)
                rows.append(live)
            return rows

        left, right = self.population.rows, other.population.rows
        return any(
            np.any(a & b) if left is right else np.intersect1d(left[a], right[b]).size
            for a, b in zip(followers(self), followers(other), strict=False)
        )

    def identical(self, other: PolicyRecord) -> bool:
        if self._factor_pair(other) and self.compatible(other):
            return not any(np.any(gap) for _, _, gap in _factor_gaps(self, other))
        if self.factor_levels != other.factor_levels or not self.compatible(other):
            return False
        if self.splits:
            return all(a.identical(b) for a, b in zip(self.splits, other.splits, strict=True))
        for k, node in enumerate(self.population.nodes):
            if np.any(_gap(self._policy(k), other._policy(k))[node.active]):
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


def _follower_ratio(chance: FloatArray, node: Node) -> FloatArray:
    """A missing treatment follows neither policy, even on a shared path."""
    observed = _observed(chance, node)
    return np.divide(
        observed, _observed(node.bounded, node), out=np.zeros_like(observed), where=node.taken >= 0
    )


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


def _factor_gaps(one: PolicyRecord, zero: PolicyRecord) -> list[tuple[int, int, FloatArray]]:
    """Combine signed numerators only where the factor reads the same level."""
    assert one.factors is not None and zero.factors is not None
    gaps = []
    for j, (x, y) in enumerate(
        zip(one.factors.numerators(), zero.factors.numerators(), strict=True)
    ):
        a, b = one.factor_levels[j], zero.factor_levels[j]
        if a == b:
            gap = np.where(abs(x - y) <= 1e-12 * np.maximum(abs(x), abs(y)), 0.0, x - y)
            gaps.append((j, a, gap))
        else:
            gaps.extend(((j, a, x), (j, b, -y)))
    return gaps


def _factor_groups(
    one: PolicyRecord, zero: PolicyRecord, alpha: float
) -> list[tuple[int, int, FloatArray, float]]:
    """Use visit trials for cuts and sum residuals within person for credit."""
    assert one.factors is not None
    trials = one.factors.trials
    p = one.population
    t = p.target[0]
    death, event = trials.targeted
    total = p.weights.sum()
    z = reference_quantile(alpha)
    groups = []
    for j, level, gap in _factor_gaps(one, zero):
        if not np.any(gap):
            continue
        d = death[:, :t, level]
        before = np.ones_like(d)
        before[:, 1:] = np.cumprod((1.0 - d[:, :-1]) * (1.0 - event[:, : t - 1, level]), axis=1)
        at = (p.nodes[0].taken == level)[:, None] & trials.at_risk[:, :t]
        if j:
            before *= 1.0 - d
            at &= ~trials.events[0][:, :t]
        y = trials.events[j][:, :t]
        residual = y - trials.targeted[j][:, :t, level]
        prediction = trials.initial(level, t)[j]
        denom = trials.bounded[level][:, :t] * before
        for sign in (1, -1):
            mass = p.weights[:, None] * np.maximum(sign * gap, 0.0)
            use = mass > 0
            if not use.any():
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                weight = np.divide(mass, denom, out=np.zeros_like(mass), where=use)
                raw = mass[use] / (trials.raw[level][:, :t] * before)[use]
            outcomes = np.where(at[use], y[use], np.nan)
            reach = max(
                _cuts(weight[use], mass[use], outcomes, prediction[use], alpha),
                _reach(raw, mass[use], outcomes, alpha),
            )
            contribution = np.multiply(
                weight, residual, out=np.zeros_like(weight), where=at & (denom > 0)
            )
            e = contribution.sum(axis=1)
            groups.append((j, sign, e, float((reach / total / z) ** 2)))
    return groups


def _groups(
    one: PolicyRecord, zero: PolicyRecord, alpha: float
) -> list[tuple[int, int, FloatArray, float]]:
    """The node, sign, residual and variance bound of each group."""
    p = one.population
    if not one.compatible(zero):
        return []
    if one._factor_pair(zero):
        return _factor_groups(one, zero, alpha)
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
                if policy.representer is not None:
                    # Direct static arms have one signed coefficient per row.
                    # Its sign affects the curve, never membership in a cut.
                    follower = (node.taken == level) & np.isfinite(p.outcome)
                    weight = mass * policy.representer
                    e = np.where(follower, weight * policy.residuals[k], 0.0)
                    y = np.where(follower, p.outcome, np.nan)
                    reach = _cuts(
                        np.abs(weight[use]),
                        mass[use],
                        y[use],
                        policy.predictions[k][use, level],
                        alpha,
                    )
                    groups.append((k, sign, e, float((reach / total / z) ** 2)))
                    continue
                c = np.divide(mass, node.bounded[:, level], out=np.zeros_like(mass), where=use)
                h = np.where(node.taken == level, c, 0.0)
                bounded, before, omitted = (
                    policy.orders[k] if policy.orders else (node.bounded, node.raw, False)
                )
                if bounded is not node.bounded:
                    c = np.divide(mass, bounded[:, level], out=np.zeros_like(mass), where=use)
                e = h * policy.residuals[k]
                prediction = policy.predictions[k]
                last = _observed(prediction, node)
                for j in range(k + 1, len(p.nodes)):
                    later = p.nodes[j]
                    ratio = _follower_ratio(policy.chances[j], later)
                    h = h * np.where(later.active, ratio, 1.0)
                    e += np.where(later.active, h * policy.residuals[j], 0.0)
                    last = np.where(later.active, _observed(policy.predictions[j], later), last)
                f = (h > 0) & np.isfinite(p.outcome)
                y = np.where(f, p.outcome, np.nan)
                reach = 0.0
                if not node.continuous:
                    reach = _cuts(c[use], mass[use], y[use], prediction[use, level], alpha)
                    raw = before[use, level]
                    if not np.array_equal(raw, bounded[use, level]):
                        with np.errstate(divide="ignore"):
                            reach = max(reach, _reach(mass[use] / raw, mass[use], y[use], alpha))
                if omitted or node.continuous or k + 1 < len(p.nodes):
                    reach = max(reach, _cuts(h[f], h[f], y[f], last[f], alpha))
                groups.append((k, sign, e, float((reach / total / z) ** 2)))
        share = share * np.where(node.active, _follower_ratio(np.minimum(a, b), node), 0.0)
    return groups


def hidden_variance(
    one: PolicyRecord, zero: PolicyRecord, alpha: float, *, require_group: bool = False
) -> float:
    """Credit all residuals together before summing within and across nodes.

    For a single split, ``require_group`` distinguishes an empty comparison (NaN)
    from a zero bound after residual credit.
    """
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
        return float("nan") if require_group else 0.0
    squares = np.sum([e**2 for _, _, e, _ in groups], axis=0)
    combined = np.sum([sign * e for _, sign, e, _ in groups], axis=0)
    credit = np.minimum(
        1.0, np.divide(combined**2, squares, out=np.ones_like(share), where=squares > 0)
    )
    parts = np.zeros(2 if one._factor_pair(zero) else len(p.nodes))
    for k, _, e, bound in groups:
        parts[k] += max(0.0, bound - np.sum(credit * e**2) / total**2)
    return float(np.sqrt(parts).sum() ** 2)
