"""Variance missing from the rows that distinguish two policies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum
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
    response: FloatArray | None = None
    tilt: FloatArray | None = None
    kappa: FloatArray | None = None
    # Actual weighted residual coefficient at the last visit, zero off the score.
    final_score: FloatArray | None = None
    ratio_route: str = ""
    natural: bool = False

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
        response=np.vstack([r.response for r in records if r.response is not None])
        if all(r.response is not None for r in records)
        else None,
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


_RatioComponent = tuple[int, float, float, FloatArray, FloatArray]
_Cuts = tuple[IntArray, IntArray, FloatArray, FloatArray]


def _ratio_inputs(
    arm: PolicyRecord,
    natural: PolicyRecord,
    ratio: tuple[_RatioComponent, ...],
    a: int,
    response_pair: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, float]:
    """Keep the two solves distinct. Only followers enter the natural mean."""
    J = arm.chances[0][:, a]
    K = (natural.population.nodes[0].taken == a).astype(float)
    F = np.concatenate([r[3] for r in ratio])
    D = np.concatenate([r[4] for r in ratio])
    if response_pair is not None:
        assert natural.tilt is not None
        return J, K, F, D, *response_pair, float(natural.tilt[a])
    return J, K, F, D, np.ones_like(J), np.ones_like(K), 0.0


def _two_sum(a: FloatArray, b: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the rounded sum and its rounding error."""
    s = a + b
    return s, np.where(abs(a) >= abs(b), (a - s) + b, (b - s) + a)


def _running_totals(x: FloatArray, carry: FloatArray | None = None) -> FloatArray:
    """Neumaier sums of every prefix, by column. Plain sums would blur the pole guard."""
    if carry is not None:
        x = np.vstack((carry[0], x))
    s = np.cumsum(x, axis=0)
    _, error = _two_sum(np.vstack([np.zeros_like(x[:1]), s[:-1]]), x)
    if carry is not None:
        # Keep the rounded sum and its correction separate across block boundaries.
        error[0] = carry[1]
    correction = np.cumsum(error, axis=0)
    if carry is not None:
        carry[0], carry[1] = s[-1], correction[-1]
    return s + correction


def _risk_moves(
    cuts: _Cuts,
    group: IntArray,
    u: FloatArray,
    J: FloatArray,
    K: FloatArray,
    F: FloatArray,
    D: FloatArray,
    PB: FloatArray,
    PO: FloatArray,
    t: float,
    block: slice = slice(None),
    carry: FloatArray | None = None,
) -> tuple[IntArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return one candidate per row: inclusive end, risk, and removed and added amounts.

    The amounts have one column per fold, up to the last fold with a row here. A cut
    without responders gives two candidates, risk 0 and then risk 1. Pass the same
    carry through consecutive blocks to avoid recomputing earlier prefixes.
    """
    from scipy.special import expit, logit

    idx, ends, values, qs = cuts
    start = ends[block.start - 1] + 1 if carry is not None and block.start else 0
    ends, values, qs = ends[block], values[block], qs[block]
    empty = np.isnan(values)
    both = np.repeat(np.arange(ends.size), np.where(empty, 2, 1))
    ends = ends[both]
    if carry is None:
        carry = np.zeros((int(group.max(initial=-1)) + 1, 2, 6))
    totals = np.empty((ends.size, len(carry), 6))
    if ends.size:
        use = idx[start : ends[-1] + 1]
        folds = group[use]
        for f, state in enumerate(carry):
            at = np.flatnonzero(folds == f)
            i = use[at]
            x, y = u[i] * J[i], u[i] * K[i]
            columns = np.column_stack((x, y, x * PB[i], y * PO[i], x * F[i], y * D[i]))
            run = _running_totals(columns, state)
            totals[:, f] = run[np.searchsorted(at, ends - start, side="right")]
    risk = np.where(empty, 0.0, np.where(values == 0, qs, 1 - qs))[both]
    risk[1:][both[1:] == both[:-1]] = 1.0
    mb, mo, rb, ro, cb, co = np.moveaxis(totals, 2, 0)
    target = risk[:, None]
    ab, ao = target * mb, target * mo
    if t:
        inner = (target > 0) & (target < 1)
        with np.errstate(divide="ignore"):
            missing = expit(logit(target) + t)
        ab = np.where(inner, target * rb + missing * (mb - rb), ab)
        ao = np.where(inner, target * ro + missing * (mo - ro), ao)
    return ends, risk, cb, co, ab, ao


def _moved_means(
    B: FloatArray, O: FloatArray, C_B: FloatArray, C_O: FloatArray, A_B: FloatArray, A_O: FloatArray
) -> tuple[FloatArray, FloatArray, BoolArray]:
    """Project the reference risk and reject cancellation at the denominator.

    Works elementwise. Folds are the last axis of the amounts.
    """

    def moved(mean: FloatArray, removed: FloatArray, added: FloatArray) -> FloatArray:
        s, first = _two_sum(mean, -removed)
        s, second = _two_sum(s, added)
        error, lost = _two_sum(first, second)
        result = s + error
        # Rounding the correction can turn a near tie into a tie.
        redo = (lost != 0) & np.isfinite(lost)
        if redo.any():
            x = np.broadcast_to(mean, result.shape)[redo]
            result[redo] = [fsum(row) for row in zip(x, -removed[redo], added[redo], strict=True)]
        return result

    o = moved(O, C_O, A_O)
    guard = 8 * np.spacing(np.maximum(np.maximum(O, C_O), A_O))
    return np.clip(moved(B, C_B, A_B), 0.0, 1.0), o, o > guard


_CUT_BLOCK = 8192


def _ratio_reach(
    cuts: _Cuts,
    group: IntArray,
    u: FloatArray,
    J: FloatArray,
    K: FloatArray,
    F: FloatArray,
    D: FloatArray,
    PB: FloatArray,
    PO: FloatArray,
    t: float,
    B: FloatArray,
    O: FloatArray,
    alpha: float,
) -> float:
    """Average signed changes across all folds before taking the absolute value."""
    carry = np.zeros((int(group.max(initial=-1)) + 1, 2, 6))
    # The mask can exclude every row of the last folds.
    B0, O0 = B[: len(carry)], O[: len(carry)]
    best = 0.0
    z = reference_quantile(alpha)
    for lo in range(0, len(cuts[1]), _CUT_BLOCK):
        block = slice(lo, lo + _CUT_BLOCK)
        _, _, cb, co, ab, ao = _risk_moves(cuts, group, u, J, K, F, D, PB, PO, t, block, carry)
        touched = (cb != 0) | (co != 0) | (ab != 0) | (ao != 0)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            b, o, valid = _moved_means(B0, O0, cb, co, ab, ao)
            change = np.where(touched, B0 / O0 - b / o, 0.0)
            finite = np.isfinite(change)
            change[~finite] = 0.0
            reach = abs(_running_totals(change.T)[-1]) / len(B)
            keep = ((valid | ~touched) & finite).all(axis=1) & np.isfinite((reach / z) ** 2)
        best = max(best, float(reach[keep].max(initial=0.0)))
    return best


def _qualifying_cuts(
    order: FloatArray,
    y: FloatArray,
    alpha: float,
    value: int | None,
    *,
    count_at_end: IntArray | None = None,
    prediction_atol: float = 0.0,
) -> _Cuts:
    """Return stable permutation, inclusive ends, common outcomes and opposite risks.

    Optional counts follow all whole-tie ends in sorted order, before eligibility.
    """
    if not order.size:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, y, y
    idx = np.argsort(-order, kind="stable")
    c = order[idx]
    y = y[idx]
    seen = np.isfinite(y)
    m = np.cumsum(seen)
    lo = np.minimum.accumulate(np.where(seen, y, np.inf))
    hi = np.maximum.accumulate(np.where(seen, y, -np.inf))
    # A zero raw chance gives an infinite weight, distinct from every finite weight.
    with np.errstate(invalid="ignore"):
        distinct = np.abs(np.diff(c)) > np.maximum(
            prediction_atol, 1e-9 * np.maximum(abs(c[1:]), abs(c[:-1]))
        )
    end = np.r_[distinct | (np.isfinite(c[1:]) != np.isfinite(c[:-1])), True]
    hidden = lo == hi if value is None else (lo == value) & (hi == value)
    keep = end & ((m == 0) | hidden)
    counts = m[keep] if count_at_end is None else count_at_end[keep[end]]
    v = np.where(counts, lo[keep], np.nan)
    q = np.fromiter((hazard_bound(int(i), alpha) if i else 1.0 for i in counts), float)
    return idx, np.flatnonzero(keep), v, q


def _reach(
    order: FloatArray,
    mass: FloatArray,
    y: FloatArray,
    alpha: float,
    value: int | None = None,
    *,
    prediction_atol: float = 0.0,
    exact: tuple[FloatArray, FloatArray, float] | None = None,
) -> float:
    """Maximize over whole ties. Missing outcomes count towards mass only."""
    if not order.size:
        return 0.0
    idx, keep, v, q = _qualifying_cuts(order, y, alpha, value, prediction_atol=prediction_atol)
    if not keep.size:
        return 0.0
    v = np.where(np.isnan(v), 0.0, v)
    if exact is not None:
        # Each cut has one q. Sum the observed and missing masses separately
        # so the exact calculation stays linear after the sort.
        from scipy.special import expit, logit

        base, pi, gamma = exact
        seen_mass = np.cumsum((base * pi)[idx])[keep]
        missing_mass = np.cumsum((base * (1 - pi))[idx])[keep]
        change = expit(logit(q) + np.where(v == 1, -gamma, gamma))
        return float(np.max(q * seen_mass + change * missing_mass))
    return float(np.max(q * np.maximum(v, 1 - v) * np.cumsum(mass[idx])[keep]))


def _cuts(
    weight: FloatArray,
    mass: FloatArray,
    y: FloatArray,
    prediction: FloatArray,
    alpha: float,
    *,
    prediction_atol: float = 0.0,
) -> float:
    return max(
        _reach(weight, mass, y, alpha),
        _reach(-prediction, mass, y, alpha, 0, prediction_atol=prediction_atol),
        _reach(prediction, mass, y, alpha, 1, prediction_atol=prediction_atol),
    )


@dataclass(frozen=True, eq=False)
class AdaptivePopulation:
    """Positive-weight rows of one complete-data solve in one scope."""

    rows: IntArray
    weights: FloatArray
    taken: IntArray
    outcome: FloatArray
    raw: FloatArray


@dataclass(frozen=True, eq=False)
class AdaptiveRecord:
    """Reduced predictions order cuts. Only observed columns carry residual loads."""

    population: AdaptivePopulation
    chances: FloatArray
    effective: FloatArray
    prediction: FloatArray
    load: FloatArray

    def identical(self, other: AdaptiveRecord) -> bool:
        return not np.any(_gap(self.chances, other.chances))


def _adaptive_levels(
    one: AdaptiveRecord, zero: AdaptiveRecord, alpha: float, expected: int
) -> list[tuple[BoolArray, float]] | None:
    """Price the final outcome coefficient, even at rows with equal probabilities."""
    pop = one.population
    n = pop.rows.size
    if (
        pop is not zero.population
        or pop.taken.shape != (n,)
        or pop.weights.shape != (n,)
        or pop.outcome.shape != (n,)
        or pop.raw.ndim != 2
        or pop.raw.shape[0] != n
        or not np.isfinite(pop.raw).all()
        or np.any(pop.raw < 0)
        or np.any((pop.taken < 0) | (pop.taken >= pop.raw.shape[1]))
        or not np.isin(pop.outcome, (0.0, 1.0)).all()
        or not np.isfinite(pop.weights.sum())
        or np.any(pop.weights <= 0)
        or any(
            m.shape != pop.raw.shape or not np.isfinite(m).all()
            for r in (one, zero)
            for m in (r.chances, r.effective, r.prediction, r.load)
        )
        or any(np.any((r.chances < 0) | (r.chances > 1)) for r in (one, zero))
        or any(np.any(r.effective <= 0) for r in (one, zero))
    ):
        return None
    col = (np.arange(n), pop.taken)
    # load includes the observed residual and is used only for credit below.
    # In I*(T-Q)/g the coefficient of Y is the policy probability divided by g.
    net = pop.weights * abs(
        one.chances[col] / one.effective[col] - zero.chances[col] / zero.effective[col]
    )
    if not np.isfinite(net).all():
        return None
    scale = pop.weights.sum() * reference_quantile(alpha)
    groups: dict[bytes, tuple[BoolArray, float]] = {}
    found = 0
    for r in (one, zero):
        active = r.chances[col] > 0
        if np.unique(pop.outcome[active]).size != 2:
            return None
        for level in np.unique(pop.taken[active]):
            rows = active & (pop.taken == level)
            if np.ptp(pop.outcome[rows]) != 0:
                continue
            found += 1
            rows &= net != 0
            if not rows.any():
                continue
            m = net[rows]
            reach = _cuts(
                m, m, pop.outcome[rows], r.prediction[rows, level], alpha, prediction_atol=1e-10
            )
            key = np.packbits(rows).tobytes()
            groups[key] = rows, max((reach / scale) ** 2, groups.get(key, (rows, 0.0))[1])
    if found != expected:
        return None
    return sorted(groups.values(), key=lambda t: (int(t[0].sum()), tuple(np.flatnonzero(t[0]))))


def adaptive_variance(
    one: AdaptiveRecord, zero: AdaptiveRecord, alpha: float, *, level_count: int = 0
) -> float | None:
    """Return None outside a shared, distinguishable pair, including separate solves."""
    pop = one.population
    if pop is not zero.population:
        return None
    levels = _adaptive_levels(one, zero, alpha, level_count) if level_count else []
    if levels is None:
        return None
    payments: list[tuple[BoolArray, float]] = []
    observed = (np.arange(pop.rows.size), pop.taken)
    if not np.any((one.chances[observed] > 0) & (zero.chances[observed] > 0)):
        return None
    gap = _gap(one.chances, zero.chances)
    if not gap.any():
        return None
    total = pop.weights.sum()
    z = reference_quantile(alpha)
    result = 0.0
    for level, delta in enumerate(gap.T):
        for owner, sign in ((one, 1), (zero, -1)):
            keep = sign * delta > 0
            if not keep.any():
                continue
            weights = pop.weights[keep]
            mass = weights * abs(delta[keep])
            y = np.where(pop.taken[keep] == level, pop.outcome[keep], np.nan)
            with np.errstate(divide="ignore"):
                raw = mass / pop.raw[keep, level]
            reach = max(
                _reach(raw, mass, y, alpha),
                _cuts(
                    mass / owner.effective[keep, level],
                    mass,
                    y,
                    owner.prediction[keep, level],
                    alpha,
                    prediction_atol=1e-10,
                ),
            )
            residual = one.load[keep, level] - zero.load[keep, level]
            credit = np.sum((weights * residual) ** 2) / total**2
            amount = max(0.0, (reach / total / z) ** 2 - credit)
            if levels:
                payments.append((keep & (pop.taken == level), float(amount)))
            result += amount
    if levels:
        return max(float(result), _replace_levels(levels, payments))
    return float(result)


def _factor_gaps(
    one: PolicyRecord, zero: PolicyRecord, slopes: tuple[float, float] = (1.0, -1.0)
) -> list[tuple[int, int, FloatArray]]:
    """Combine signed numerators only where the factor reads the same level."""
    assert one.factors is not None and zero.factors is not None
    gaps = []
    for j, (x, y) in enumerate(
        zip(one.factors.numerators(), zero.factors.numerators(), strict=True)
    ):
        a, b = one.factor_levels[j], zero.factor_levels[j]
        x, y = slopes[0] * x, -slopes[1] * y
        if a == b:
            gap = np.where(abs(x - y) <= 1e-12 * np.maximum(abs(x), abs(y)), 0.0, x - y)
            gaps.append((j, a, gap))
        else:
            gaps.extend(((j, a, x), (j, b, -y)))
    return gaps


def _factor_groups(
    one: PolicyRecord, zero: PolicyRecord, alpha: float, slopes: tuple[float, float] = (1.0, -1.0)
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
    for j, level, gap in _factor_gaps(one, zero, slopes):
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
    one: PolicyRecord,
    zero: PolicyRecord,
    alpha: float,
    slopes: tuple[float, float] = (1.0, -1.0),
    *,
    followers: list[BoolArray] | None = None,
) -> list[tuple[int, int, FloatArray, float]]:
    """The node, sign, residual and variance bound of each group."""
    p = one.population
    if not one.compatible(zero):
        return []
    if one._factor_pair(zero):
        return _factor_groups(one, zero, alpha, slopes)
    total = p.weights.sum()
    share = p.weights.copy()
    groups: list[tuple[int, int, FloatArray, float]] = []
    z = reference_quantile(alpha)
    for k, node in enumerate(p.nodes):
        a, b = one.chances[k], zero.chances[k]
        gaps = _gap(a, b)
        for level, gap in enumerate(gaps.T):
            for sign, policy in ((1, one), (-1, zero)):
                slope = slopes[0] if sign == 1 else slopes[1]
                amount = (
                    slopes[0] * a[:, level] + slopes[1] * b[:, level]
                    if k + 1 == len(p.nodes)
                    else slope * abs(gap)
                )
                signed = np.where(node.active & (sign * gap > 0), share * amount, 0.0)
                mass = np.asarray(abs(signed), dtype=np.float64)
                use = mass > 0
                if not use.any():
                    continue
                if followers is not None and k == len(p.nodes) - 1:
                    # A zero residual can still have nonzero weight.
                    followers.append(use & (node.taken == level) & np.isfinite(p.outcome))
                if policy.representer is not None:
                    # Direct static arms have one signed coefficient per row.
                    # Its sign affects the curve, never membership in a cut.
                    follower = (node.taken == level) & np.isfinite(p.outcome)
                    weight = sign * signed * policy.representer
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
                h = np.where(node.taken == level, c * sign * np.sign(signed), 0.0)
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
                f = (h != 0) & np.isfinite(p.outcome)
                y = np.where(f, p.outcome, np.nan)
                reach = 0.0
                if not node.continuous:
                    reach = _cuts(c[use], mass[use], y[use], prediction[use, level], alpha)
                    raw = before[use, level]
                    if not np.array_equal(raw, bounded[use, level]):
                        with np.errstate(divide="ignore"):
                            reach = max(reach, _reach(mass[use] / raw, mass[use], y[use], alpha))
                if omitted or node.continuous or k + 1 < len(p.nodes):
                    reach = max(reach, _cuts(abs(h[f]), abs(h[f]), y[f], last[f], alpha))
                groups.append((k, sign, e, float((reach / total / z) ** 2)))
        share = share * np.where(node.active, _follower_ratio(np.minimum(a, b), node), 0.0)
    return groups


def _shared_views(
    one: PolicyRecord, zero: PolicyRecord, alpha: float, slopes: tuple[float, float]
) -> tuple[FloatArray, list[list[tuple[BoolArray, float]]]]:
    """Read the same shared path over follow-up and by level at its last decision."""
    p = one.population
    scale = p.weights.sum() * reference_quantile(alpha)
    full = p.weights.copy()
    residual = np.zeros_like(full)
    prediction = np.zeros_like(full)
    levels: list[tuple[BoolArray, float]] = []
    known = np.isfinite(p.outcome)
    common = np.ones_like(known)
    for k, node in enumerate(p.nodes):
        a, b = one.chances[k], zero.chances[k]
        if k == len(p.nodes) - 1:
            gap = _gap(a, b)
            common = ~node.active | ((node.taken >= 0) & (_observed(gap, node) == 0))
            bounded, raw, _ = one.orders[k] if one.orders else (node.bounded, node.raw, False)
            for level in range(a.shape[1]):
                mass = full * a[:, level] * abs(sum(slopes))
                use = node.active & (gap[:, level] == 0) & (mass > 0)
                if not use.any():
                    continue
                followers = use & (node.taken == level) & known
                q = one.predictions[k][:, level]
                if node.continuous:
                    weight = mass[followers] / node.bounded[followers, level]
                    reach = _cuts(weight, weight, p.outcome[followers], q[followers], alpha)
                else:
                    y = np.where(followers, p.outcome, np.nan)[use]
                    with np.errstate(divide="ignore"):
                        reach = max(
                            _cuts(mass[use] / bounded[use, level], mass[use], y, q[use], alpha),
                            _reach(mass[use] / raw[use, level], mass[use], y, alpha),
                        )
                levels.append((followers, float((reach / scale) ** 2)))
        full *= np.where(node.active, _follower_ratio(np.minimum(a, b), node), 1.0)
        residual += np.where(
            node.active, full * (slopes[0] * one.residuals[k] + slopes[1] * zero.residuals[k]), 0.0
        )
        prediction = np.where(node.active, _observed(one.predictions[k], node), prediction)
    f = (full > 0) & common & known
    views = [levels]
    if len(p.nodes) > 1 and f.any():
        h = full[f] * abs(sum(slopes))
        views.append([(f, float((_cuts(h, h, p.outcome[f], prediction[f], alpha) / scale) ** 2))])
    return np.where(f, residual, 0.0), views


def _full_levels(
    one: PolicyRecord,
    zero: PolicyRecord,
    alpha: float,
    slopes: tuple[float, float],
    counts: tuple[int, int],
) -> list[tuple[BoolArray, float]] | None:
    """Use each mean's scored rows and the pair's actual final coefficient."""
    p = one.population
    x, y = one.final_score, zero.final_score
    if (
        x is None
        or y is None
        or one.natural
        or zero.natural
        or one.response is not None
        or zero.response is not None
        or one.splits
        or zero.splits
        or one.factors is not None
        or zero.factors is not None
        or not one.compatible(zero)
        or not p.nodes
        or x.shape != p.weights.shape
        or y.shape != x.shape
        or not np.array_equal(p.weights, zero.population.weights)
        or not np.array_equal(p.outcome, zero.population.outcome, equal_nan=True)
        or not np.isfinite(p.weights).all()
        or np.any(p.weights < 0)
        or not np.isfinite(p.weights.sum())
        or p.weights.sum() <= 0
    ):
        return None
    net = abs(slopes[0] * x + slopes[1] * y)
    if not np.isfinite(net).all():
        return None
    scale = p.weights.sum() * reference_quantile(alpha)
    groups: dict[tuple[int, bytes], tuple[BoolArray, float]] = {}
    for record, h, count in zip((one, zero), (x, y), counts, strict=True):
        scored = h != 0
        if np.any(scored & ((p.weights == 0) | ~np.isin(p.outcome, [0.0, 1.0]))):
            return None
        found = 0
        if np.unique(p.outcome[scored]).size != 2:
            return None
        prediction = _observed(record.predictions[-1], p.nodes[-1])
        for node in p.nodes:
            if node.held:
                continue
            if node.continuous or np.any(scored & (~node.active | (node.taken < 0))):
                return None
            for level in np.unique(node.taken[scored]):
                rows = scored & (node.taken == level)
                values = p.outcome[rows]
                if np.ptp(values) != 0:
                    continue
                found += 1
                rows &= net != 0
                if not rows.any():
                    continue
                m = net[rows]
                q = prediction[rows]
                if not np.isfinite(q).all():
                    return None
                key = (int(values[0]), np.packbits(rows).tobytes())
                variance = (_cuts(m, m, p.outcome[rows], q, alpha) / scale) ** 2
                # If two means order the same rows differently, cover both cuts.
                groups[key] = (rows, max(variance, groups.get(key, (rows, 0.0))[1]))
        if found != count:
            return None
    return sorted(groups.values(), key=lambda t: (int(t[0].sum()), tuple(np.flatnonzero(t[0]))))


def _replace_levels(
    levels: list[tuple[BoolArray, float]], payments: list[tuple[BoolArray, float]]
) -> float:
    """Assign a contained group once, to the smallest level then in row order."""
    subtotal = np.zeros(len(levels))
    rest = 0.0
    for rows, amount in payments:
        if rows.any():
            for j, (mask, _) in enumerate(levels):
                if not np.any(rows & ~mask):
                    subtotal[j] += amount
                    break
            else:
                rest += amount
        else:
            rest += amount
    return float(rest + sum(max(bound, subtotal[j]) for j, (_, bound) in enumerate(levels)))


def hidden_variance(
    one: PolicyRecord,
    zero: PolicyRecord,
    alpha: float,
    slopes: tuple[float, float] = (1.0, -1.0),
    *,
    require_group: bool = False,
    level_counts: tuple[int, int] | None = None,
) -> float:
    """Credit all residuals together before summing within and across nodes.

    For a single split, ``require_group`` distinguishes an empty comparison (NaN)
    from a zero bound after residual credit.
    """
    levels = None
    if level_counts is not None:
        levels = _full_levels(one, zero, alpha, slopes, level_counts)
        if levels is None:
            return float("nan")
    if one.splits or zero.splits:
        if not one.compatible(zero):
            return 0.0
        return float(
            np.mean(
                [
                    np.sqrt(hidden_variance(a, b, alpha, slopes))
                    for a, b in zip(one.splits, zero.splits, strict=True)
                ]
            )
            ** 2
        )
    if one.compatible(zero):
        if zero.response is not None and one.response is None:
            return observed_variance(one, zero, alpha, slopes)
        if one.response is not None and zero.response is None:
            return observed_variance(zero, one, alpha, (slopes[1], slopes[0]))
    masks: list[BoolArray] = []
    groups = (
        _groups(one, zero, alpha, slopes, followers=masks)
        if levels
        else _groups(one, zero, alpha, slopes)
    )
    if level_counts is not None and not groups:
        return float("nan")
    p = one.population
    total = p.weights.sum()
    share = p.weights
    views: list[list[tuple[BoolArray, float]]] = []
    if (
        one.compatible(zero)
        and not one._factor_pair(zero)
        and abs(sum(slopes)) > 1e-12 * max(map(abs, slopes))
    ):
        shared, views = _shared_views(one, zero, alpha, slopes)
        groups.append((len(p.nodes) - 1, 1, shared, 0.0))
    if not groups:
        return float("nan") if require_group else 0.0
    squares = np.sum([e**2 for _, _, e, _ in groups], axis=0)
    combined = np.sum([sign * e for _, sign, e, _ in groups], axis=0)
    credit = np.minimum(
        1.0, np.divide(combined**2, squares, out=np.ones_like(share), where=squares > 0)
    )
    parts = np.zeros(2 if one._factor_pair(zero) else len(p.nodes))
    last: list[tuple[BoolArray, float]] = []
    for k, _, e, bound in groups:
        amount = max(0.0, bound - np.sum(credit * e**2) / total**2)
        if levels and k == len(p.nodes) - 1 and len(last) < len(masks):
            last.append((masks[len(last)], float(amount)))
        else:
            parts[k] += amount
    if levels:
        # These are alternative views of one residual. Keep the larger
        # complete calculation, including replacements, across views.
        parts[-1] = max(
            _replace_levels(
                levels,
                last
                + [
                    (mask, max(0.0, bound - np.sum(credit[mask] * shared[mask] ** 2) / total**2))
                    for mask, bound in view
                ],
            )
            for view in views or [[]]
        )
    elif views:
        used = credit * shared**2
        parts[-1] += max(
            sum(max(0.0, bound - used[mask].sum() / total**2) for mask, bound in view)
            for view in views
        )
    return float(np.sqrt(parts).sum() ** 2)


def observed_variance(
    arm: PolicyRecord,
    natural: PolicyRecord,
    alpha: float,
    slopes: tuple[float | FloatArray, float | FloatArray],
    *,
    ratio: tuple[_RatioComponent, ...] | None = None,
    response_pair: tuple[FloatArray, FloatArray] | None = None,
    fraction: bool | None = None,
) -> float:
    """Largest applicable reach per arm, with the joint residual credit taken once."""
    if fraction is None:
        fraction = ratio is not None
    if natural.tilt is not None and (not ratio or len(ratio) != 1 or response_pair is None):
        raise ValueError("A tilted comparison needs one pair of solves")
    p = arm.population
    node = p.nodes[0]
    pi = natural.response
    assert pi is not None
    g = natural.chances[0]
    prediction = arm.predictions[0]
    total = p.weights.sum()
    z = reference_quantile(alpha)
    if ratio:
        group = np.repeat(np.arange(len(ratio)), [r[0] for r in ratio])
        B = np.array([r[1] for r in ratio])
        O = np.array([r[2] for r in ratio])
        sums = np.array(
            [fsum(w) for w in np.split(p.weights, np.cumsum([r[0] for r in ratio[:-1]], dtype=int))]
        )
        unit = p.weights / sums[group]
    bound = 0.0
    for a in range(g.shape[1]):
        on = slopes[0] * arm.chances[0][:, a]
        base = p.weights * abs(on + slopes[1] * g[:, a])
        use = base > 0
        if not use.any():
            continue
        k = 1.0 if natural.kappa is None else natural.kappa[:, a]
        mass = base * k
        left = p.weights * k * on / node.bounded[:, a]
        right = p.weights * k * slopes[1] / pi[:, a]
        f = (node.taken == a) & np.isfinite(p.outcome)
        y = np.where(f, p.outcome, np.nan)[use]
        amount = np.where(f, left * arm.residuals[0] + right * natural.residuals[0], 0.0)
        credit = np.sum(amount**2) / total**2
        with np.errstate(divide="ignore"):
            raw = mass / np.where(g[:, a] > 0, node.raw[:, a], 1.0)
        reach = 0.0
        if ratio:
            J, K, F, D, PB, PO, t = (
                _ratio_inputs(arm, natural, ratio, a)
                if response_pair is None
                else _ratio_inputs(arm, natural, ratio, a, response_pair)
            )
            # A stable sort by each order below preserves this order within exact ties.
            keys: tuple[FloatArray | IntArray, ...] = (
                group,
                p.weights,
                J,
                K,
                g[:, a],
                pi[:, a],
                prediction[:, a],
                F,
                D,
            )
            if response_pair is not None:
                keys = (*keys, PB, PO)
            perm = np.lexsort((y, *(key[use] for key in reversed(keys))))
            rows = np.flatnonzero(use)[perm]
        small = large = 0.0
        for order, value in (
            (abs(left + right), None),
            (raw, None),
            (-prediction[:, a], 0),
            (prediction[:, a], 1),
        ):
            small = max(small, _reach(order[use], mass[use], y, alpha, value))
            if ratio:
                cuts = _qualifying_cuts(order[rows], y[perm], alpha, value)
                idx, ends, v, q = cuts
                binary = np.isnan(v) | (v == 0) | (v == 1)
                args = (
                    (idx, ends[binary], v[binary], q[binary]),
                    group[rows],
                    unit[rows],
                    J[rows],
                    K[rows],
                    F[rows],
                    D[rows],
                    PB[rows],
                    PO[rows],
                    t,
                )
                if fraction:
                    reach = max(reach, _ratio_reach(*args, B, O, alpha))
                else:
                    # PAR remains defined even when the moved natural risk is zero.
                    carry = np.zeros((len(B), 2, 6))
                    for lo in range(0, len(args[0][1]), _CUT_BLOCK):
                        block = slice(lo, lo + _CUT_BLOCK)
                        _, _, cb, co, ab, ao = _risk_moves(*args, block, carry)
                        moved_b, moved_o, _ = _moved_means(B, O, cb, co, ab, ao)
                        change = (moved_o - moved_b) - (O - B)
                        finite = abs(change[np.isfinite(change)])
                        reach = max(reach, float(finite.max(initial=0.0)))
            if natural.tilt is not None:
                large = max(
                    large,
                    _reach(
                        order[use],
                        mass[use],
                        y,
                        alpha,
                        value,
                        exact=(base[use], pi[use, a], float(natural.tilt[a])),
                    ),
                )
        best = max(max(small, large) / total, reach)
        bound += max(0.0, (best / z) ** 2 - credit)
    return float(bound)


def _level_shift(x: FloatArray, mass: float, alpha: float) -> tuple[float, float]:
    """Maximize the hidden score over a log probability budget, then guard plan mass."""
    x = np.sort(x)[::-1]
    budget = np.log(2.0) - np.log(alpha)
    # Center at the largest weight. Extended precision keeps long tied prefixes stable.
    logs = np.log(x.astype(np.longdouble))
    logs -= logs[0]
    cuts = (np.cumsum(logs) - budget) / np.arange(1, x.size + 1)
    threshold = cuts[np.flatnonzero(cuts <= logs)[-1]]
    worst = float(np.sum(x * -np.expm1(np.minimum(0.0, threshold - logs))))
    h = -np.expm1(-budget / x.size)
    return worst, max(worst, float(mass * h))


def _mean_shift(record: PolicyRecord, prefix: bytes, n: int, alpha: float) -> float | None:
    """Price a single constant received level at the last decision only."""
    pop = record.population
    w, score = pop.weights, record.final_score
    visits = len(pop.nodes)
    if (
        visits not in (1, 2)
        or len(record.chances) != visits
        or score is None
        or score.shape != (n,)
        or w.shape != (n,)
        or pop.outcome.shape != (n,)
        or not np.array_equal(pop.rows, np.arange(n))
        or record.tilt is not None
        or record.fold_scale is not None
        or any(
            node.held
            or node.continuous
            or node.bounded.shape != (n, 2)
            or node.active.shape != (n,)
            or node.taken.shape != (n,)
            or chance.shape != (n, 2)
            or np.any((node.taken < -1) | (node.taken > 1))
            for node, chance in zip(pop.nodes, record.chances, strict=True)
        )
    ):
        return None
    groups = _full_levels(record, record, alpha, (1.0, 0.0), (1, 1))
    if not groups or len(groups) != 1:
        return None
    rows, _ = groups[0]
    last = pop.nodes[-1]
    level = last.taken[np.flatnonzero(rows)[0]]
    scored = (w > 0) & (score != 0)
    if not np.array_equal(rows, scored & (last.taken == level)):
        return None
    if visits == 2:
        if len(prefix) != 8 * n:
            return None
        carried = np.frombuffer(prefix, dtype=np.float64)
        first = pop.nodes[0]
        expected = np.where(last.active, _follower_ratio(record._policy(0), first), 0.0)
        if (
            not np.isfinite(carried).all()
            or np.any(carried < 0)
            or not np.allclose(carried, expected, rtol=1e-12, atol=0)
        ):
            return None
    else:
        if prefix:
            return None
        carried = np.ones(n)
    live = (carried > 0) & (w > 0)
    policy = record._policy(visits - 1)
    if (
        np.any(scored & ~live)
        or not np.isin(policy[live], [0.0, 1.0]).all()
        or not np.all(policy[live].sum(axis=1) == 1)
        or not np.all(policy[scored, last.taken[scored]] == 1)
    ):
        return None
    mass = float(np.sum(w[live] * carried[live] * policy[live, level]) / w.sum())
    x = np.abs(score[rows]) / w.sum()
    if not (np.isfinite(mass) and mass > 0 and np.isfinite(x).all() and np.all(x > 0)):
        return None
    return _level_shift(x, mass, alpha)[1]
