"""Read fitted weights and final curves for internal interval annotations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from typing import TYPE_CHECKING

import numpy as np

from .._cautions import (
    REFIT,
    Caution,
    Reading,
    fold_cautions,
    limit_caution,
    merge,
    overlap_cautions,
)
from .._typing import BoolArray, FloatArray, IntArray
from . import thin_data as counts

if TYPE_CHECKING:
    from ._hidden import PolicyRecord
    from .influence import ParameterEstimate


def with_readings(
    estimate: ParameterEstimate, readings: tuple[Reading, ...] = (), sources: tuple[str, ...] = ()
) -> ParameterEstimate:
    """Attach annotations to a fresh shallow copy without recomputing the interval."""
    result = copy(estimate)
    object.__setattr__(result, "_readings", readings)
    object.__setattr__(result, "_reading_sources", sources)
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
    readings: list[Reading] | None = None,
    longitudinal: bool = False,
    clipped: FloatArray | None = None,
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
        return [], [f"poor_overlap not checked for {where}. No expected count exists."]
    if not record.chances:
        return [], [f"poor_overlap not checked for {where}."]
    for k, (node, chance) in enumerate(zip(pop.nodes, record.chances, strict=False)):
        place = f"{where}, visit {k + 1}" if longitudinal else where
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
            q = (
                record.predictions[k][row, level]
                if binary and not np.array_equal(g, limited)
                else None
            )
            bias = counts.limit_bias(h, g, limited, q, error, 1.0, n=n)
            items.extend(limit_caution(place, _divide(bias, se)))
            if bias is None:
                notes.append(f"limits_bind not checked for {place}.")
        if cluster is not None:
            h, g, c = _cluster_cells(cluster[row], node.taken[row], level, h, g, c)
        visits.append((place, h, g, c, bias, stay))
    rho = 1.0
    for place, h, g, c, bias, stay in reversed(visits):
        followers = counts.half_weight_followers(c, g)
        share = counts.one_follower_shift(c, g, h, 1.0, n, rho)
        numerator = None if share is None else share * error
        if readings is not None:
            readings.append(Reading(place, followers, share, numerator, bias))
        shift = _divide(numerator, se)
        items.extend(overlap_cautions(place, followers, shift, share))
        if followers is None or shift is None:
            notes.append(f"poor_overlap not checked in full for {place}.")
        if stay is not None:
            rho = counts.stay_chance(*stay, rho)
    if longitudinal:
        total = counts.cumulative_bias(clipped, error, 1.0, None)
        if readings is not None:
            readings.append(Reading(where, None, None, None, total))
        size = _divide(total, se)
        items.extend(limit_caution(where, size))
        if size is None:
            notes.append(f"limits_bind not checked for {where}.")
    if binary:
        y = pop.outcome[(prior > 0) & np.isfinite(pop.outcome)]
        if y.size:
            count = counts.rarer_events(y)
            if count < 10:
                items.append(Caution("thin_data", "few_events", count, 10, where))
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


def remeasure(
    previous: ParameterEstimate, current: ParameterEstimate, cluster: IntArray | None = None
) -> ParameterEstimate:
    """Only the divisor changes. Never read the variance mechanism as a fitted chance."""
    if (
        REFIT.get()
        or not current._readings
        or previous.variance == current.variance
        or not current.supplies_inference
    ):
        return current
    places = {reading.where for reading in current._readings}
    items = [
        item
        for item in current.cautions
        if item.where not in places or item.code not in ("poor_overlap", "limits_bind")
    ]
    se = current.plugin_std_error
    for reading in current._readings:
        if reading.followers is not None or reading.share is not None:
            items.extend(
                overlap_cautions(
                    reading.where, reading.followers, _divide(reading.shift, se), reading.share
                )
            )
        items.extend(limit_caution(reading.where, _divide(reading.bias, se)))
    return _marked(current, merge(items), current.assumptions)


def finish(
    report: dict[str, ParameterEstimate],
    previous: Mapping[str, ParameterEstimate] | None = None,
) -> dict[str, ParameterEstimate]:
    """Replace provisional arm marks, including crossings that disappeared."""
    if REFIT.get():
        return report
    if previous is not None:
        for name, item in report.items():
            report[name] = remeasure(previous[name], item)
    for name, item in report.items():
        if not item._reading_sources:
            continue
        parents = [report[key] for key in item._reading_sources if key in report]
        places = {r.where for parent in parents for r in parent._readings}
        if not places:
            continue

        def measured(mark: Caution, places: set[str] = places) -> bool:
            return mark.where in places and mark.code in ("poor_overlap", "limits_bind")

        kept = [mark for mark in item.cautions if not measured(mark)]
        kept.extend(mark for parent in parents for mark in parent.cautions if measured(mark))
        final = merge(kept)
        if final != item.cautions:
            report[name] = _marked(item, final, item.assumptions)
    return report


def _divide(value: float | None, se: float) -> float | None:
    return None if value is None or not se > 0 or not np.isfinite(se) else value / se
