r"""Inverse-weight members of a continuous-time survival fit (X132 plan C 2.2).

The engine divides by :math:`1/\max\{\pi(a \mid L) S_c(u^- \mid a, L), \text{floor}\}`. The
members are Part A's treatment member per arm on ``record.p1``, and per arm the cumulative
member over the treatment step and the censoring steps the record streams
(:class:`~cleverly.survival._censoring_steps.CensoringSteps`), in groups of the weight
:math:`\Omega` a step reaches.

Under a correct propensity and a correct crude censoring hazard each step's increment is a
martingale difference for the observed history, so every group moment has mean zero without
assuming independent censoring. The reference is the independent-increment redraw: exact, by
skipping along each run's cumulative :math:`-\log(1 - \lambda)`, when the record keeps the
steps' :math:`\Omega` (at most :data:`~cleverly.survival._censoring_steps.PAIR_CAP` of them);
above that, each run's zero draws are a unit-rate Poisson process in :math:`\log \Omega`
between its entry and exit (the endpoint redraw), which kept its size in the pilot P0-C.
"""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any, Final

import numpy as np
from scipy.stats import chi2

from .._typing import BoolArray, FloatArray, IntArray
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

__all__ = [
    "ABOVE_CAP_FORM",
    "IW_ABOVE_CAP_CHI_SQUARE",
    "IW_ABOVE_CAP_NUMBERS",
    "IW_CENSORING_NULL",
    "IW_ENDPOINT",
    "above_cap_note",
    "cs_weight_reading",
    "steps_member",
]

#: The reference above the pair cap: ``"endpoint"`` (the endpoint redraw), ``"chi_square"``
#: (the null-form Wald on the chi-square), or ``"no_p_value"`` (numbers only). P0-C chose the
#: endpoint redraw: on 12,500 heavy-weight data sets (step hazards up to about 0.55) each member's
#: rate at ``0.05/5`` was 0.55 to 0.92 times its level, its p-values correlated 0.999 with the exact
#: redraw's, and the family-wise rate was 0.032.
ABOVE_CAP_FORM: Final = "endpoint"

#: What the censoring members' null needs, and what it cannot show (plan C 2.2).
IW_CENSORING_NULL: Final = (
    "The cumulative members' censoring steps test the censoring model as a crude hazard given "
    "the history; a finding reads the censoring model or the propensity. Independent "
    "censoring, which identifies the estimand, cannot be read from these data."
)

#: The endpoint redraw's sentence.
IW_ENDPOINT: Final = (
    "Above the stored-step cap the cumulative members redraw each run's censorings as a "
    "Poisson process in the log weight between the run's ends, an approximation that kept its "
    "size in a pilot with step hazards up to about 0.5; the largest step hazard is printed."
)
#: The sentence of the chi-square reference above the cap.
IW_ABOVE_CAP_CHI_SQUARE: Final = (
    "Above the stored-step cap the cumulative members' p-values come from the chi-square on "
    "the groups, because the fit keeps too few step weights to redraw them exactly; the "
    "largest step hazard is printed."
)
#: The sentence of the numbers-only reading above the cap.
IW_ABOVE_CAP_NUMBERS: Final = (
    "Above the stored-step cap the cumulative members print their group moments with no "
    "p-value, because the fit keeps too few step weights to redraw them exactly and no "
    "approximate reference held its size; the largest step hazard is printed."
)


def above_cap_note(form: str) -> str:
    """The sentence a reading above the stored-step cap prints under ``form``.

    Parameters
    ----------
    form : str
        The module's above-cap reference: ``"endpoint"``, ``"chi_square"`` or numbers only.

    Returns
    -------
    str
        The note, without the largest step hazard.
    """
    if form == "endpoint":
        return IW_ENDPOINT
    if form == "chi_square":
        return IW_ABOVE_CAP_CHI_SQUARE
    return IW_ABOVE_CAP_NUMBERS


#: Batches of draws the redraw holds at once.
_BATCH: Final = 64


def _merge(effective: FloatArray, weight: FloatArray, floor: float) -> IntArray:
    """Each bin's group: bins accumulate from the lowest until the effective expected count
    :math:`(\\sum w c)^2/\\sum w^2 c` reaches ``floor``; a last short run joins the group
    below. ``-1`` for every bin when no group forms."""
    size = effective.size
    out = np.full(size, -1, dtype=np.int64)
    group = 0
    run_sum, run_square = 0.0, 0.0
    start = 0
    closed: list[tuple[int, int]] = []
    for b in range(size):
        run_sum += float(effective[b])
        run_square += float(weight[b])
        if run_square > 0.0 and run_sum**2 / run_square >= floor:
            closed.append((start, b))
            start = b + 1
            run_sum, run_square = 0.0, 0.0
    if not closed:
        return out
    if start < size:
        first, _ = closed[-1]
        closed[-1] = (first, size - 1)
    for group, (lo, hi) in enumerate(closed):
        out[lo : hi + 1] = group
    return out


def steps_member(
    name: str,
    arm: int,
    record: Any,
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
    """The cumulative member of ``arm``: the treatment step, then the censoring steps.

    Parameters
    ----------
    name : str
        The member's name, which keys its redraw stream.
    arm : int
        The arm code.
    record : ContinuousSurvivalRecord
        The fit's record, with ``censoring_steps``.
    bound : tuple of float
        The floor on :math:`\\pi S_c`, and 1.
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
    steps = record.censoring_steps
    A = np.asarray(record.arm, dtype=np.int64)
    p1 = np.asarray(record.p1, dtype=float)
    pi = p1 if arm == 1 else 1.0 - p1
    own = arm == A
    G = steps.moment.shape[1]
    # The treatment step reaches 1/pi(a) on every row whose pi(a) is positive, binned on its
    # own fold's edges.
    positive = pi > 0.0
    log_weight = -np.log(np.where(positive, pi, 1.0))
    fold = np.asarray(steps.fold, dtype=np.int64)
    treat_bin = np.empty(A.size, dtype=np.int64)
    for f in range(steps.edges.shape[1]):
        here = fold == f
        treat_bin[here] = np.searchsorted(steps.edges[arm, f], log_weight[here], side="left")
    c_treat = np.minimum(pi, 1.0 - pi)
    effective = steps.expected[arm, :, 0] + np.bincount(
        treat_bin[positive], weights=c_treat[positive], minlength=G
    )
    weight = steps.expected[arm, :, 1] + np.bincount(
        treat_bin[positive], weights=c_treat[positive], minlength=G
    )
    group_of = _merge(effective, weight, floor)
    contradictions = int(np.sum(steps.contradictions[own])) + int(np.sum(own & ~positive))
    reason = omission
    if reason is None and group_of.max() < 0:
        reason = IW_TOO_FEW
    count = int(group_of.max()) + 1
    pairs = steps.count[own]
    pair_total = int(pairs.sum()) + int(positive.sum())
    floored = int(steps.floored[own].sum()) + int(np.sum(positive & (pi < bound[0])))
    runs = int(np.sum(pairs > 0))
    expected_zeros = int(np.ceil(float(np.sum(steps.expected[arm, :, 0]))))
    base = InverseWeightTest(
        name=name,
        mechanism="cumulative",
        level=str(arm),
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
        boundary=int(np.sum(~positive)),
        bound=(float(bound[0]), float(bound[1])),
        clipped_share=floored / pair_total if pair_total else float("nan"),
        omission=reason,
        work=int(positive.sum()) + runs + expected_zeros,
    )
    if count == 0:
        return base
    # Per group: the treatment steps and each row's censoring sums over the group's bins.
    lower = np.full(count, np.inf)
    upper = np.full(count, -np.inf)
    n_group = np.zeros(count, dtype=np.int64)
    mass = np.zeros(count)
    variance = np.zeros(count)
    moment = np.zeros(count)
    treat_group = np.where(positive, group_of[np.minimum(treat_bin, G - 1)], -1)
    inside = treat_group >= 0
    np.add.at(n_group, treat_group[inside], 1)
    np.add.at(mass, treat_group[inside], 1.0)
    safe = np.where(positive, pi, 1.0)
    np.add.at(variance, treat_group[inside], ((1.0 - safe) / safe)[inside])
    observed_treat = np.where(own, 1.0 / safe, 0.0) - 1.0
    np.minimum.at(lower, treat_group[inside], (1.0 / safe)[inside])
    np.maximum.at(upper, treat_group[inside], (1.0 / safe)[inside])
    for b in range(G):
        g = group_of[b]
        if g < 0:
            continue
        here = steps.count[:, b] > 0
        here &= own
        if not here.any():
            continue
        n_group[g] += int(steps.count[here, b].sum())
        mass[g] += float(np.sum(steps.weight[here, b]))
        variance[g] += float(np.sum(steps.variance[here, b]))
        lower[g] = min(lower[g], float(np.min(steps.entry[here, b])))
        upper[g] = max(upper[g], float(np.max(steps.exit[here, b])))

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
    np.add.at(moment, treat_group[inside], observed_treat[inside])
    for b in range(G):
        g = group_of[b]
        if g >= 0:
            moment[g] += float(np.sum(steps.moment[own, b]))
    positive_v = variance > 0.0
    statistic = float(np.sum(moment[positive_v] ** 2 / variance[positive_v]))
    df = int(np.sum(positive_v))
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
        exact = steps.omega is not None
        if exact or ABOVE_CAP_FORM == "endpoint":
            drawn = _redraws(
                steps,
                arm,
                safe,
                positive,
                treat_group,
                group_of,
                variance,
                chosen,
                iw_stream(seed, name),
                exact=exact,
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
    steps: Any,
    arm: int,
    pi: FloatArray,
    positive: BoolArray,
    treat_group: IntArray,
    group_of: IntArray,
    variance: FloatArray,
    draws: int,
    rng: np.random.Generator,
    *,
    exact: bool,
) -> FloatArray:
    """``(draws,)`` the member's statistic under independent redraws of every step's label.

    A treatment step draws its arm from ``pi``. A run of censoring steps in one bin sums to
    ``exit - entry`` less each zero draw's :math:`\\Omega_k`; ``exact`` draws the zeros by
    skipping along the run's cumulative :math:`\\log \\Omega`, otherwise as a unit-rate Poisson
    process in :math:`\\log \\Omega` between the run's ends.
    """
    count = variance.size
    own_rows, own_bins = np.nonzero(steps.count > 0)
    keep = (np.asarray(steps.arm_codes, dtype=np.int64)[own_rows] == arm) & (
        group_of[own_bins] >= 0
    )
    own_rows, own_bins = own_rows[keep], own_bins[keep]
    run_group = group_of[own_bins]
    entry = steps.entry[own_rows, own_bins]
    exit_ = steps.exit[own_rows, own_bins]
    fixed = exit_ - entry
    if exact:
        omega = steps.omega
        offsets = steps.offsets
        before_bins = np.cumsum(steps.count, axis=1) - steps.count
        start = offsets[own_rows] + before_bins[own_rows, own_bins]
        end = start + steps.count[own_rows, own_bins]
        # Each row's step before its first is its treatment step, 1/pi at the received arm.
        heads = offsets[:-1][steps.count.sum(axis=1) > 0]
        log_omega = np.log(omega)
        increment = np.diff(log_omega, prepend=0.0)
        own_pi = np.asarray(steps.own_pi, dtype=float)
        rows_with = np.flatnonzero(steps.count.sum(axis=1) > 0)
        increment[heads] = log_omega[heads] + np.log(own_pi[rows_with])
        level = np.cumsum(increment)
        start_level = level[start] - increment[start]
    treat_rows = np.flatnonzero(positive & (treat_group >= 0))
    p = pi[treat_rows]
    tg = treat_group[treat_rows]
    out = np.empty(draws)
    for lo in range(0, draws, _BATCH):
        b = min(_BATCH, draws - lo)
        moments = np.zeros((b, count))
        # Treatment steps.
        hit = rng.random((b, treat_rows.size)) < p[None, :]
        values = np.where(hit, 1.0 / p[None, :], 0.0) - 1.0
        for g in range(count):
            mask = tg == g
            if mask.any():
                moments[:, g] += values[:, mask].sum(axis=1)
        zeros = np.zeros((b, own_rows.size))
        if own_rows.size:
            if exact:
                cur = np.broadcast_to(start_level, (b, own_rows.size)).copy()
                active = np.ones((b, own_rows.size), dtype=bool)
                ends = np.broadcast_to(end, (b, own_rows.size))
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
                span = np.log(exit_ / entry)
                counts = rng.poisson(np.broadcast_to(span, (b, own_rows.size)))
                total = int(counts.sum())
                if total:
                    owner = np.repeat(np.arange(b * own_rows.size), counts.reshape(-1))
                    run = owner % own_rows.size
                    points = np.log(entry[run]) + span[run] * rng.random(total)
                    np.add.at(zeros.reshape(-1), owner, np.exp(points))
        run_values = fixed[None, :] - zeros
        for g in range(count):
            mask = run_group == g
            if mask.any():
                moments[:, g] += run_values[:, mask].sum(axis=1)
        safe = np.where(variance > 0.0, variance, np.inf)
        out[lo : lo + b] = np.sum(moments**2 / safe[None, :], axis=1)
    return out


def cs_weight_reading(
    result: Any,
    *,
    slopes: int,
    floor: float = IW_FLOOR,
    seed: int | None = None,
    draws: int | None = None,
    statistics: bool = True,
) -> InverseWeightCalibration:
    """The members of a continuous-time survival fit, in one family with ``slopes`` slopes.

    Parameters
    ----------
    result : ContinuousSurvivalResult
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
    record = result.record
    A = np.asarray(record.arm, dtype=float)
    p1 = np.asarray(record.p1, dtype=float)
    n = A.size
    every = np.ones(n)
    in_sample = not bool(record.cross_fitted)
    fitted = IW_IN_SAMPLE if in_sample else None
    weight_floor = float(record.weight_floor)
    bound = (weight_floor, 1.0)
    labels = tuple(str(label) for label in result.arms)
    specs: list[Spec] = []
    for arm in (0, 1):
        score = p1 if arm == 1 else 1.0 - p1
        specs.append(
            functools.partial(
                member,
                f"propensity[{labels[arm]}]",
                "propensity",
                labels[arm],
                "estimated",
                np.asarray(arm == A, dtype=float),
                score,
                every,
                None,
                bound=bound,
                clipped=score < weight_floor,
                omission=fitted,
                floor=floor,
                fold=None if in_sample else record.censoring_steps.fold,
            )
        )
    steps = record.censoring_steps
    notes = [IW_CENSORING_NULL]
    steps_view = _StepsView(steps, A, p1)
    for arm in (0, 1):
        specs.append(
            functools.partial(
                _named_steps_member,
                f"cumulative[{labels[arm]}]",
                arm,
                labels[arm],
                _RecordView(record, steps_view),
                bound=bound,
                omission=fitted,
                floor=floor,
            )
        )
    if steps.omega is None:
        notes.append(
            above_cap_note(ABOVE_CAP_FORM) + f" The largest step hazard is {steps.max_hazard:.3g}."
        )
    return assemble(
        result,
        specs,
        (),
        slopes=slopes,
        weights=every,
        clustered=False,
        in_sample=in_sample,
        n_repeats=1,
        floor=floor,
        seed=seed,
        draws=draws,
        statistics=statistics,
        backend=getattr(result, "backend", None),
        notes=tuple(notes),
        balance_tables=True,
    )


class _StepsView:
    """The record's steps with the arms and the own-arm propensity the redraw reads."""

    def __init__(self, steps: Any, A: FloatArray, p1: FloatArray) -> None:
        self._steps = steps
        self.arm_codes = np.asarray(A, dtype=np.int64)
        self.own_pi = np.where(self.arm_codes == 1, p1, 1.0 - p1)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._steps, name)


class _RecordView:
    """The record with its steps viewed through :class:`_StepsView`."""

    def __init__(self, record: Any, steps: _StepsView) -> None:
        self._record = record
        self.censoring_steps = steps

    def __getattr__(self, name: str) -> Any:
        return getattr(self._record, name)


def _named_steps_member(
    name: str, arm: int, label: str, record: Any, **options: Any
) -> InverseWeightTest:
    test = steps_member(name, arm, record, **options)
    return replace(test, level=label)
