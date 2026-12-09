r"""Inverse-weight members of a continuous-time longitudinal fit (X132 plan C 2.4).

The engine weights a unit following regime :math:`r` by one over :math:`\prod_{m<k} \pi_m
S_{c,m} \cdot \pi_k(d_r) \cdot S_c(u^-)`, floored. The members are, per regime and decision
visit, Part A's treatment member on the units at risk there that have followed the regime so
far (label: following it at the visit; score: the probability of its level), and per regime the
cumulative member over each unit's decision and censoring steps in time order
(:class:`~cleverly.survival._step_runs.StepRuns`), in groups of the weight :math:`\Omega` a step
reaches.

The reference of the cumulative member is the independent-increment redraw: every decision
step's label is drawn from its probability, and the censoring steps of each run are drawn by
skipping along the run's cumulative hazard when the record keeps their :math:`\Omega` (at most
:data:`~cleverly.survival._censoring_steps.PAIR_CAP`), or as a Poisson process of the run's
hazard placed log-uniformly between its ends above that (the endpoint redraw). Units are
independent.
"""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any, Final

import numpy as np
from scipy.stats import chi2

from .._typing import FloatArray, IntArray
from ._weight_calibration import (
    IW_FLOOR,
    IW_IN_SAMPLE,
    IW_TOO_FEW,
    InverseWeightCalibration,
    InverseWeightTest,
    Spec,
    WeightGroup,
    _alpha,
    assemble,
    draw_plan,
    iw_stream,
    member,
    redraw_finding,
)
from ._weight_survival import IW_CENSORING_NULL, _merge, above_cap_note

__all__ = ["ABOVE_CAP_FORM", "IW_CL_FEW_ROWS", "cl_weight_reading", "runs_member"]

#: The cumulative member's reference above the pair cap: ``"endpoint"``, ``"chi_square"`` or
#: ``"no_p_value"``, decided apart from the survival member's, because a run here can cross
#: decision visits whose jumps the endpoint redraw spreads its points over. P0-C chose the
#: endpoint redraw: on 600 regimes of 200 learned fits its critical value's size under the exact
#: redraw's null was 0.00323 against a level of 0.00318, with 0.2% of regimes above 1.5 times.
ABOVE_CAP_FORM: Final = "endpoint"

#: A visit's treatment member with fewer rows than the visit models' minimum.
IW_CL_FEW_ROWS: Final = "fewer than {minimum} units follow the regime to this visit"

#: Batches of draws the redraw holds at once.
_BATCH: Final = 64


def runs_member(
    name: str,
    label: str,
    runs: Any,
    *,
    bound: tuple[float, float],
    omission: str | None = None,
    floor: float = IW_FLOOR,
    family: int = 1,
    draws: int | None = None,
    seed: int | None = None,
    work_rows: int | None = None,
    statistics: bool = True,
) -> InverseWeightTest:
    """The cumulative member of one regime: its decision and censoring steps.

    Parameters
    ----------
    name : str
        The member's name, which keys its redraw stream.
    label : str
        The regime's label.
    runs : StepRuns
        The regime's steps.
    bound : tuple of float
        The floor on the product, and 1.
    omission : str or None
        A label-free reason the member is not tested.
    floor : float
        The expected-count floor of the groups.
    family : int
        The Bonferroni family size.
    draws : int or None
        ``draws=``.
    seed : int or None
        The reading's resolved seed; required when the member redraws.
    work_rows : int or None
        The draws the reading's redraws cost, which the cap reads.
    statistics : bool
        ``False`` builds the eligibility and groups only.

    Returns
    -------
    InverseWeightTest
        The member.
    """
    G = runs.moment.shape[1]
    group_of = _merge(runs.expected[:, 0], runs.expected[:, 1], floor)
    reason = omission
    if reason is None and group_of.max() < 0:
        reason = IW_TOO_FEW
    count = int(group_of.max()) + 1
    before = np.asarray(runs.decision_before, dtype=float)
    pi = np.asarray(runs.decision_pi, dtype=float)
    follow = np.asarray(runs.decision_follow, dtype=bool)
    reached = before / pi
    # Each decision step's bin on its own unit's fold edges.
    unit_fold = np.asarray(runs.fold, dtype=np.int64)[
        np.asarray(runs.decision_unit, dtype=np.int64)
    ]
    logs = np.log(reached)
    decision_bin = np.empty(logs.size, dtype=np.int64)
    for f in range(runs.edges.shape[0]):
        here = unit_fold == f
        decision_bin[here] = np.searchsorted(runs.edges[f], logs[here], side="left")
    decision_bin = np.minimum(decision_bin, G - 1)
    decision_group = group_of[decision_bin] if before.size else np.empty(0, dtype=np.int64)
    pairs = runs.count
    pair_total = int(pairs.sum()) + int(before.size)
    floored = int(runs.floored.sum()) + int(np.sum(1.0 / reached < bound[0]))
    occupied = int(np.count_nonzero(pairs))
    expected_zeros = int(np.ceil(float(np.sum(runs.expected[:, 0]))))
    contradictions = int(np.sum(runs.contradictions))
    base = InverseWeightTest(
        name=name,
        mechanism="cumulative",
        level=label,
        role="estimated",
        statistic=float("nan"),
        df=0,
        p_value=float("nan"),
        tested=reason is None,
        finding=False,
        chi_square_error=float("nan"),
        chi_square_error_null=float("nan"),
        groups=(),
        contradictions=contradictions if statistics else 0,
        boundary=0,
        bound=(float(bound[0]), float(bound[1])),
        clipped_share=floored / pair_total if pair_total else float("nan"),
        omission=reason,
        work=int(before.size) + occupied + expected_zeros,
    )
    if count == 0:
        return base
    lower = np.full(count, np.inf)
    upper = np.full(count, -np.inf)
    n_group = np.zeros(count, dtype=np.int64)
    mass = np.zeros(count)
    variance = np.zeros(count)
    moment = np.zeros(count)
    inside = decision_group >= 0
    dg = decision_group[inside]
    np.add.at(n_group, dg, 1)
    np.add.at(mass, dg, before[inside])
    np.add.at(variance, dg, (before * (reached - before))[inside])
    np.minimum.at(lower, dg, before[inside])
    np.maximum.at(upper, dg, reached[inside])
    for b in range(G):
        g = group_of[b]
        if g < 0:
            continue
        here = pairs[:, b] > 0
        if not here.any():
            continue
        n_group[g] += int(pairs[here, b].sum())
        mass[g] += float(np.sum(runs.weight[here, b]))
        variance[g] += float(np.sum(runs.variance[here, b]))
        lower[g] = min(lower[g], float(np.min(runs.entry[here, b])))
        upper[g] = max(upper[g], float(np.max(runs.exit[here, b])))

    def groups(statistic: bool) -> tuple[WeightGroup, ...]:
        nan = float("nan")
        found = []
        for g in range(count):
            z = moment[g] / np.sqrt(variance[g]) if statistic and variance[g] > 0.0 else nan
            found.append(
                WeightGroup(
                    lower=float(lower[g]),
                    upper=float(upper[g]),
                    n=int(n_group[g]),
                    expected=float(mass[g]),
                    observed=float(mass[g] + moment[g]) if statistic else nan,
                    moment=float(moment[g]) if statistic else nan,
                    z=float(z),
                    clipped_share=nan,
                )
            )
        return tuple(found)

    if not statistics:
        return replace(base, groups=groups(False))
    np.add.at(moment, dg, (np.where(follow, reached, 0.0) - before)[inside])
    for b in range(G):
        g = group_of[b]
        if g >= 0:
            moment[g] += float(np.sum(runs.moment[:, b]))
    positive = variance > 0.0
    statistic = float(np.sum(moment[positive] ** 2 / variance[positive]))
    df = int(np.sum(positive))
    reference, chosen = draw_plan(
        family, int(base.work or 0) if work_rows is None else work_rows, draws, clustered=False
    )
    p_value = float("nan")
    exceeded: int | None = None
    finding = False
    eligible = reason is None
    used: str | None = reference
    if reference == "redraw" and df > 0:
        assert chosen is not None
        if seed is None:
            raise ValueError("the redraw reference needs a resolved seed.")
        exact = runs.omega is not None
        if exact or ABOVE_CAP_FORM == "endpoint":
            drawn = _redraws(
                runs, group_of, decision_group, variance, chosen, iw_stream(seed, name), exact
            )
            exceeded = int(np.sum(drawn >= statistic * (1.0 - 1e-12)))
            p_value = (1 + exceeded) / (chosen + 1)
            finding = eligible and redraw_finding(exceeded, chosen, family)
            used = "redraw" if exact else "endpoint_redraw"
        elif ABOVE_CAP_FORM == "chi_square":
            p_value = float(chi2.sf(statistic, df))
            finding = eligible and p_value < _alpha() / family
            used = "chi_square_large"
        else:
            used = None
    elif reference == "chi_square_large" and df > 0:
        p_value = float(chi2.sf(statistic, df))
        finding = eligible and p_value < _alpha() / family
    if contradictions:
        p_value, finding = 0.0, eligible
    share = mass / mass.sum() if mass.sum() > 0 else np.zeros(count)
    with np.errstate(divide="ignore", invalid="ignore"):
        error = float(np.nansum(share * (moment / mass) ** 2))
        error_null = float(np.nansum(share * variance / mass**2))
    return replace(
        base,
        statistic=statistic,
        df=df,
        p_value=p_value,
        finding=bool(finding),
        chi_square_error=error,
        chi_square_error_null=error_null,
        groups=groups(True),
        reference=used,  # type: ignore[arg-type]
        draws=chosen if used in ("redraw", "endpoint_redraw") else None,
        exceedances=exceeded,
    )


def _redraws(
    runs: Any,
    group_of: IntArray,
    decision_group: IntArray,
    variance: FloatArray,
    draws: int,
    rng: np.random.Generator,
    exact: bool,
) -> FloatArray:
    """``(draws,)`` the cumulative member's statistic under independent redraws of every label.

    A decision step draws its label from its probability. A run of censoring steps (one unit,
    one bin) sums to its span less each zero draw's :math:`\\Omega_k`; ``exact`` draws the zeros
    by skipping along the run's cumulative hazard, otherwise as a Poisson process of the run's
    hazard placed log-uniformly between its ends.
    """
    count = variance.size
    pairs = runs.count
    units, bins = np.nonzero(pairs > 0)
    keep = group_of[bins] >= 0
    units, bins = units[keep], bins[keep]
    run_group = group_of[bins]
    fixed = runs.span[units, bins]
    if exact and units.size:
        omega = runs.omega
        log_omega = np.log(omega)
        increment = np.diff(log_omega, prepend=0.0)
        heads = runs.heads
        increment[heads] = log_omega[heads] - np.log(runs.head_before)
        level = np.cumsum(increment)
        before_bins = np.cumsum(pairs, axis=1) - pairs
        start = runs.offsets[units] + before_bins[units, bins]
        end = start + pairs[units, bins]
        start_level = level[start] - increment[start]
    before = np.asarray(runs.decision_before, dtype=float)
    pi = np.asarray(runs.decision_pi, dtype=float)
    chosen = np.flatnonzero(decision_group >= 0)
    p, d_before, d_group = pi[chosen], before[chosen], decision_group[chosen]
    reached = d_before / p
    out = np.empty(draws)
    safe = np.where(variance > 0.0, variance, np.inf)
    for lo in range(0, draws, _BATCH):
        b = min(_BATCH, draws - lo)
        moments = np.zeros((b, count))
        hit = rng.random((b, chosen.size)) < p[None, :]
        values = np.where(hit, reached[None, :], 0.0) - d_before[None, :]
        for g in range(count):
            mask = d_group == g
            if mask.any():
                moments[:, g] += values[:, mask].sum(axis=1)
        zeros = np.zeros((b, units.size))
        if units.size:
            if exact:
                cur = np.broadcast_to(start_level, (b, units.size)).copy()
                active = np.ones((b, units.size), dtype=bool)
                ends = np.broadcast_to(end, (b, units.size))
                while active.any():
                    where = np.flatnonzero(active)
                    target = cur.flat[where] + rng.exponential(size=where.size)
                    k = np.searchsorted(level, target, side="left")
                    inside = k < ends.flat[where]
                    hits = where[inside]
                    zeros.flat[hits] += omega[k[inside]]
                    cur.flat[hits] = level[k[inside]]
                    active[:] = False
                    active.flat[hits] = True
            else:
                entry = runs.entry[units, bins]
                span = np.log(runs.exit[units, bins] / entry)
                counts = rng.poisson(np.broadcast_to(runs.hazard[units, bins], (b, units.size)))
                total = int(counts.sum())
                if total:
                    owner = np.repeat(np.arange(b * units.size), counts.reshape(-1))
                    run = owner % units.size
                    points = np.log(entry[run]) + span[run] * rng.random(total)
                    np.add.at(zeros.reshape(-1), owner, np.exp(points))
        run_values = fixed[None, :] - zeros
        for g in range(count):
            mask = run_group == g
            if mask.any():
                moments[:, g] += run_values[:, mask].sum(axis=1)
        out[lo : lo + b] = np.sum(moments**2 / safe[None, :], axis=1)
    return out


def cl_weight_reading(
    result: Any,
    *,
    slopes: int,
    floor: float = IW_FLOOR,
    seed: int | None = None,
    draws: int | None = None,
    statistics: bool = True,
) -> InverseWeightCalibration:
    """The members of a continuous-time longitudinal fit, in one family with ``slopes`` slopes.

    Parameters
    ----------
    result : ContinuousLongitudinalResult
        The fit.
    slopes : int
        The calibration slopes of the family's report the members join.
    floor : float
        The expected-count floor of the groups.
    seed : int or None
        An explicit seed for the redraws.
    draws : int or None
        ``draws=``.
    statistics : bool
        ``False`` builds the eligibility only.

    Returns
    -------
    InverseWeightCalibration
        The reading.
    """
    from ._learner_families import CL_MIN_VISIT_ROWS

    record = result.record
    in_sample = not bool(record.cross_fitted)
    fitted = IW_IN_SAMPLE if in_sample else None
    weight_floor = float(record.weight_floor)
    bound = (weight_floor, 1.0)
    specs: list[Spec] = []
    all_runs = record.step_runs
    notes = [IW_CENSORING_NULL]
    for label, runs in zip(record.regimes, all_runs, strict=True):
        visit = np.asarray(runs.decision_visit, dtype=np.int64)
        for k in np.unique(visit):
            rows = visit == k
            score = np.asarray(runs.decision_pi, dtype=float)[rows]
            indicator = np.asarray(runs.decision_follow, dtype=float)[rows]
            unit = np.asarray(runs.decision_unit, dtype=np.int64)[rows]
            fold = None if in_sample else np.asarray(runs.fold, dtype=np.int64)[unit]
            few = int(rows.sum()) < CL_MIN_VISIT_ROWS
            omission = IW_CL_FEW_ROWS.format(minimum=CL_MIN_VISIT_ROWS) if few else fitted
            specs.append(
                functools.partial(
                    member,
                    f"treatment[{label}, visit {int(k)}]",
                    "propensity",
                    f"{label}, visit {int(k)}",
                    "estimated",
                    indicator,
                    score,
                    np.ones(score.size),
                    None,
                    bound=bound,
                    clipped=score < weight_floor,
                    omission=omission,
                    floor=floor,
                    fold=fold,
                )
            )
        specs.append(
            functools.partial(
                runs_member,
                f"cumulative[{label}]",
                str(label),
                runs,
                bound=bound,
                omission=fitted,
                floor=floor,
            )
        )
        if runs.omega is None:
            notes.append(
                above_cap_note(ABOVE_CAP_FORM)
                + f" The largest step hazard of {label!r} is {runs.max_hazard:.3g}."
            )
    return assemble(
        result,
        specs,
        (),
        slopes=slopes,
        weights=np.ones(int(result.n)),
        clustered=False,
        in_sample=in_sample,
        n_repeats=1,
        floor=floor,
        seed=seed,
        draws=draws,
        statistics=statistics,
        backend=getattr(result, "backend", None),
        notes=tuple(notes),
        balance_tables=False,
    )
