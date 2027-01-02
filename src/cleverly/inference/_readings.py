"""Read fitted weights and final curves for internal interval annotations."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from copy import copy
from typing import TYPE_CHECKING

import numpy as np

from .._cautions import REFIT, Caution, _Reading, fold_cautions, limit_caution, merge
from .._cautions import overlap_cautions as overlap_cautions
from .._typing import BoolArray, FloatArray, IntArray
from . import thin_data as counts

if TYPE_CHECKING:
    from ._hidden import PolicyRecord
    from .influence import ParameterEstimate


def with_readings(estimate: ParameterEstimate, readings: tuple[_Reading, ...]) -> ParameterEstimate:
    """Attach annotations to a fresh shallow copy without recomputing the interval."""
    result = copy(estimate)
    object.__setattr__(result, "_readings", readings)
    return result


def _marked(
    estimate: ParameterEstimate, cautions: tuple[Caution, ...], assumptions: tuple[str, ...]
) -> ParameterEstimate:
    result = copy(estimate)
    object.__setattr__(result, "cautions", cautions)
    object.__setattr__(result, "assumptions", assumptions)
    return result


def annotate(
    estimate: ParameterEstimate, items: Iterable[Caution] = (), notes: Iterable[str] = ()
) -> ParameterEstimate:
    """Keep an unchanged estimate when there is nothing to add."""
    if REFIT.get():
        return estimate
    cautions = merge((*estimate.cautions, *items))
    assumptions = tuple(dict.fromkeys((*estimate.assumptions, *notes)))
    if estimate.cautions == cautions and estimate.assumptions == assumptions:
        return estimate
    return _marked(estimate, cautions, assumptions)


def rows(estimate: ParameterEstimate, count: float, floor: float, where: str) -> ParameterEstimate:
    """Record a measured row shortfall separately from an unreadable count."""
    if np.isnan(count):
        return annotate(estimate, notes=(f"few_rows not checked for {where}.",))
    if count < floor:
        return annotate(estimate, [Caution("thin_data", "few_rows", count, floor, where)])
    return estimate


def fold_findings(
    where: str,
    groups: Sequence[IntArray],
    weights: FloatArray,
    cluster: IntArray | None,
    arm: BoolArray,
    *,
    update: bool,
) -> list[Caution]:
    """Count positive independent units for each fold of a separately fitted group."""
    if REFIT.get():
        return []
    items: list[Caution] = []
    units = []
    totals = []
    for j, idx in enumerate(groups):
        pos = idx[weights[idx] > 0]
        held = pos[arm[pos]]
        value = weights[held]
        if cluster is not None:
            totals.append(np.unique(cluster[pos]).size)
            value = np.bincount(np.unique(cluster[held], return_inverse=True)[1], weights=value)
        else:
            totals.append(len(pos))
        units.append(value)
        items.extend(fold_cautions(f"{where}, fold {j + 1}", counts.fold_rows(value)))
    sizes = np.array([len(u) for u in units], float)
    if units:
        bias = counts.fold_bias(np.concatenate(units), sizes)
        if bias is not None and bias >= 0.65:
            items.append(Caution("thin_data", "few_rows", bias, 0.65, f"{where}, fold bias"))
        split = counts.fold_split(sizes, np.asarray(totals, float))
        if update and split is not None and split < 0.8649:
            items.append(Caution("thin_data", "few_rows", split, 0.8649, f"{where}, fold split"))
    return items


def _cluster_cells(
    cluster: IntArray, taken: IntArray, level: IntArray, h: FloatArray, g: FloatArray, c: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Collapse follower mass only for treatment assigned at cluster level."""
    first, inverse = np.unique(cluster, return_index=True, return_inverse=True)[1:]
    if np.any(taken[first[inverse]] != taken):
        return h, g, c
    inverse = np.unique(inverse * (int(level.max()) + 1) + level, return_inverse=True)[1]
    mass = np.bincount(inverse, weights=h)
    chance = np.bincount(inverse, weights=h * g) / mass
    return mass, chance, np.bincount(inverse, weights=c)


def read_record(
    record: PolicyRecord,
    where: str,
    se: float,
    error: float,
    binary: bool,
    cluster: IntArray | None,
    *,
    longitudinal: bool = False,
    clipped: FloatArray | None = None,
    retain: list[_Reading] | None = None,
    overlap_se: float | None = None,
    bias_chances: FloatArray | None = None,
) -> tuple[list[Caution], list[str]]:
    """Read the two overlap counts at every decision using the mean's own error."""
    if REFIT.get():
        return [], []
    pop = record.population
    n = len(pop.weights)
    items: list[Caution] = []
    notes: list[str] = []
    prior = pop.weights
    visits = []
    if record.representer is not None or any(node.continuous for node in pop.nodes):
        return [], [
            f"poor_overlap not checked for {where}. No expected count exists.",
            f"limits_bind not checked for {where}.",
        ]
    if not record.chances:
        return [], [
            f"poor_overlap not checked for {where}.",
            f"limits_bind not checked for {where}.",
        ]
    for k, (node, chance) in enumerate(zip(pop.nodes, record.chances, strict=False)):
        place = f"{where} up to visit {k + 1}" if longitudinal else where
        live = node.active & (prior > 0)
        row, level = np.nonzero(live[:, None] & (chance > 0))
        h = prior[row] * chance[row, level]
        g = node.raw[row, level]
        limited = node.bounded[row, level]
        if (
            not len(row)
            or np.any(limited <= 0)
            or not np.isfinite(g).all()
            or not np.isfinite(limited).all()
        ):
            notes.append(f"poor_overlap not checked for {place}.")
            break
        c = h / limited
        own = node.taken[row] == level
        # A person can follow at any eligible level, once per visit.
        stay = None
        if longitudinal and len(record.chances) > 1:
            allowed = np.bincount(row, weights=g, minlength=n)
            stay = (prior[live], allowed[live])
        prior = np.bincount(row[own], weights=c[own], minlength=n)
        bias = None
        if not longitudinal:
            # Targeting can change follower weights independently of clipping.
            if bias_chances is not None:
                limited = bias_chances[row, level]
            q = (
                record.predictions[k][row, level]
                if binary and not np.array_equal(g, limited)
                else None
            )
            bias = counts.limit_bias(h, g, limited, q, error, 1.0, n=n)
        if cluster is not None:
            h, g, c = _cluster_cells(cluster[row], node.taken[row], level, h, g, c)
        visits.append((place, h, g, c, bias, stay))
    rho = 1.0
    for place, h, g, c, bias, stay in reversed(visits):
        followers = counts.half_weight_followers(c, g)
        share = counts.one_follower_shift(c, g, h, 1.0, n, rho)
        bias_place = None if longitudinal else place
        if longitudinal and place == visits[0][0]:
            bias = counts.cumulative_bias(clipped, error, 1.0, None)
            bias_place = where
        reading = _Reading(place, followers, share, error, bias, bias_place)
        if retain is not None:
            retain.append(reading)
        fresh, unavailable = reading.evaluate(se, overlap_se)
        items.extend(fresh)
        notes.extend(unavailable)
        if stay is not None:
            rho = counts.stay_chance(*stay, rho)
    if longitudinal and not visits:
        size = counts.cumulative_bias(clipped, error, se, None)
        items.extend(limit_caution(where, size))
        if size is None:
            notes.append(f"limits_bind not checked for {where}.")
    if binary:
        y = pop.outcome[(prior > 0) & np.isfinite(pop.outcome)]
        if y.size:
            count = counts.rarer_events(y)
            if count < 10:
                items.append(
                    Caution(
                        "thin_data",
                        "few_events",
                        count,
                        10,
                        where,
                        non_events=bool(y.sum() > y.size / 2),
                    )
                )
        else:
            notes.append(f"few_events not checked for {where}.")
    return items, notes


def design(
    estimate: ParameterEstimate,
    cluster: IntArray | None,
    binary: bool,
    *,
    longitudinal: bool = False,
) -> ParameterEstimate:
    """Read design and variance diagnostics on the reporting scale."""
    if REFIT.get():
        return estimate
    items = []
    notes: list[str] = []
    if cluster is not None:
        count = estimate.effective_clusters
        if count is None:
            count = float(estimate.n_clusters)
        floor = (estimate.estimand_floor or 40) if longitudinal else 20
        if count < floor:
            items.append(Caution("thin_data", "few_clusters", count, floor, estimate.name))
    df = estimate.design_df
    if df is not None and df < 15 and (not longitudinal or estimate.replicate is not None):
        items.append(Caution("thin_data", "few_clusters", df, 15, "design degrees of freedom"))
    if not binary:
        tail = counts.tail_rows(estimate.influence_curve, cluster)
        if tail is not None and tail < 10:
            items.append(Caution("thin_data", "heavy_tail", tail, 10, estimate.name))
    for part in estimate.deciding:
        if part.sparse:
            items.append(
                Caution(
                    "thin_data", "few_rows", part.row_count, part.design.row_floor, estimate.name
                )
            )
        if part.silent_label:
            items.append(Caution("thin_data", "few_events", 0, 10, estimate.name))
    return annotate(estimate, items, notes)


def fold_average(
    estimate: ParameterEstimate,
    parts: Sequence[ParameterEstimate],
    cluster: IntArray | None,
    outcome: FloatArray | None,
    *,
    binary: bool,
) -> ParameterEstimate:
    """Read equal-fold weights and the aggregate curve independently of the stacked fit."""
    result = design(estimate, cluster, binary)
    result = annotate(result, (v for v in parts[0].cautions if v.code == "experimental"))
    record = estimate._record
    if record is None or not parts[0]._readings or estimate.scale != "level":
        return result
    pop = record.population
    units = None if cluster is None else cluster[pop.rows]
    retained: list[_Reading] = []
    first = parts[0]._readings[0]
    error = first.error
    if outcome is not None and not binary:
        y = outcome[pop.rows]
        error = counts.unseen_error(y[np.isfinite(y)], binary=False) or 0.0
    items, notes = read_record(
        record,
        first.where,
        estimate.plugin_std_error,
        error,
        binary,
        units,
        retain=retained,
        overlap_se=estimate._overlap_se,
    )
    return annotate(with_readings(result, tuple(retained)), items, notes)


def refresh_inputs(estimates: dict[str, ParameterEstimate]) -> dict[str, ParameterEstimate]:
    """Refresh joint readings only from the rebuilt means they actually read."""
    if REFIT.get():
        return estimates
    owners = {
        id(r): item for item in estimates.values() if item.scale == "level" for r in item._readings
    }
    for name, item in estimates.items():
        if item.scale == "level":
            continue
        sources = [r for r in item._readings if id(r) in owners]
        if not sources:
            continue
        places = {p for r in sources for p in (r.where, r.bias_place)}
        keep = [
            v
            for v in item.cautions
            if v.where not in places or v.code not in ("poor_overlap", "limits_bind")
        ]
        stale = {
            text
            for r in sources
            for text in (
                f"poor_overlap not checked in full for {r.where}.",
                f"limits_bind not checked for {r.bias_place}.",
            )
        }
        notes = [note for note in item.assumptions if note not in stale]
        for parent in {id(owners[id(r)]): owners[id(r)] for r in sources}.values():
            keep.extend(
                v
                for v in parent.cautions
                if v.where in places and v.code in ("poor_overlap", "limits_bind")
            )
            notes.extend(n for n in parent.assumptions if n in stale)
        final = merge(keep)
        assumptions = tuple(dict.fromkeys(notes))
        if final != item.cautions or assumptions != item.assumptions:
            estimates[name] = _marked(item, final, assumptions)
    return estimates
