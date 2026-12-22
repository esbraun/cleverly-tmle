"""Overlap, weights and learners of a continuous-time survival fit, read off its record.

:class:`~cleverly.survival.ContinuousSurvivalRecord` keeps each row's estimated probability
of the treated arm, its estimated probability of staying uncensored just before each target
time under each arm, the floor the targeting weights applied, and the hazard and treatment
library selections. :func:`~cleverly.plotting.overlap`, :func:`~cleverly.plotting.weights`
and :func:`~cleverly.plotting.learners` hand such a fit here. Every value is one the fit
stored, before any floor; nothing is refitted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from .._survival_time import time_token
from . import _core
from ._overlap import Limit, _mirror

if TYPE_CHECKING:  # pragma: no cover - typing only
    from matplotlib.figure import Figure

    from ..survival.diagnostics import ContinuousSurvivalNuisances
    from ..survival.result import ContinuousSurvivalResult

#: The width one target time's boxes share.
_BOX_WIDTH = 0.7


# --------------------------------------------------------------------------- readers


def treatment_probabilities(record: Any) -> Any:
    """``(2, n)`` each row's probability of each arm, in arm-code order, as fitted.

    Row 0 is the reference arm, :math:`1 - \\hat\\pi(1 \\mid L)`, and row 1 the treated
    arm, :math:`\\hat\\pi(1 \\mid L)`, both before any floor.
    """
    p1 = np.asarray(record.p1, dtype=float)
    return np.stack([1.0 - p1, p1])


def retention_before(record: Any) -> Any:
    """``(2, n, K)`` each row's probability of staying uncensored just before each target.

    :math:`\\hat S_c(t_k^- \\mid a, L)`, axis 0 the arm code, before any floor.
    """
    return np.asarray(record.retention_before, dtype=float)


class Selection(NamedTuple):
    """One model's selection: its role, candidates, losses and the chosen position."""

    role: str
    members: tuple[str, ...]
    losses: tuple[float, ...]
    chosen: int


class Selections(NamedTuple):
    """Every selection of a fit, and whether the fit was cross-fitted."""

    rows: tuple[Selection, ...]
    cross_fitted: bool
    n_folds: int


def selections(source: Any) -> Selections:
    """The library selections of a fit's record, or of the report that names them.

    The record keeps each chosen position, which this reads. The report keeps the chosen
    candidate's name only, so a library that lists that name twice is refused.
    """
    from ..survival.longitudinal_result import ContinuousLongitudinalResult
    from ..survival.result import ContinuousSurvivalResult

    if isinstance(source, (ContinuousSurvivalResult, ContinuousLongitudinalResult)):
        record = source.record
        rows = [
            Selection(f"hazard of cause {cause}", h.names, h.losses, int(h.chosen))
            for cause, h in zip(source.causes, record.hazards, strict=True)
        ]
        # A longitudinal fit also selects its visit intensity.
        visit = getattr(record, "visit", None)
        if visit is not None:
            rows.append(Selection("visit intensity", visit.names, visit.losses, int(visit.chosen)))
        c = record.censoring
        rows.append(Selection("censoring hazard", c.names, c.losses, int(c.chosen)))
        p = record.propensity
        if p is None:
            rows.append(Selection("treatment", (), (), -1))
        else:
            rows.append(Selection("treatment", p.names, p.losses, int(p.chosen)))
        return Selections(tuple(rows), bool(record.cross_fitted), int(record.n_folds))
    report: ContinuousSurvivalNuisances = source
    found = []
    for row in report.rows:
        if not row.members:
            found.append(Selection(row.role, (), (), -1))
            continue
        if row.members.count(row.chosen) != 1:
            raise ValueError(
                f"the {row.role} selection names its chosen candidate {row.chosen!r}, which "
                "its library lists more than once, so the report cannot say which was chosen; "
                "pass the fit itself, whose record keeps the chosen position"
            )
        found.append(Selection(row.role, row.members, row.losses, row.members.index(row.chosen)))
    return Selections(tuple(found), bool(report.cross_fitted), int(report.n_folds))


def chosen_index(row: Selection) -> int:
    """The position of the candidate the selection chose."""
    return row.chosen


def _predictions(record: Any, noun: str) -> str:
    if record.cross_fitted:
        return f"Out-of-fold {noun}"
    return f"In-sample {noun} (the fit was not cross-fitted)"


def _target_index(result: ContinuousSurvivalResult, horizon: float | None) -> int:
    from ..exceptions import DataError

    times = np.asarray(result.horizons, dtype=float)
    if horizon is None:
        return int(times.size - 1)
    if isinstance(horizon, bool) or not isinstance(horizon, (int, float)):
        raise DataError(f"horizon= takes one of the fit's target times; got {horizon!r}")
    match = np.flatnonzero(times == float(horizon))
    if not match.size:
        held = [time_token(t) for t in times]
        raise DataError(f"the fit has no target time {horizon!r}; it has {held}")
    return int(match[0])


# --------------------------------------------------------------------------- overlap


def overlap(
    result: ContinuousSurvivalResult,
    *,
    treatment_label: str | None,
    labels: dict[Any, str] | None,
    censoring: bool,
    horizon: float | None,
) -> Figure:
    """The treated arm's probability, mirrored by received arm, and with ``censoring=True``
    each arm's product with the probability of staying uncensored, with the floor."""
    if horizon is not None and not censoring:
        raise ValueError(
            "horizon= chooses the target time of the panels censoring=True adds; pass "
            "censoring=True with it"
        )
    k = _target_index(result, horizon)
    record = result.record
    if censoring and np.all(retention_before(record) == 1.0):
        raise ValueError(
            "censoring=True draws the probability of staying uncensored, and this fit "
            "estimates it as 1 for every row before every target time: its data hold no "
            "censored row before the last target time"
        )
    arm = np.asarray(record.arm)
    pi = treatment_probabilities(record)
    reference, treated = result.arms
    floor = float(record.weight_floor)
    ones = np.ones(arm.size, dtype=float)

    def group(label: str) -> str:
        if labels is not None and label in labels:
            return str(labels[label])
        return f"Units given {label}"

    count = 3 if censoring else 1
    fig, axes = _core.new_figure(count, figsize=(7.0, 1.4 + 2.9 * count))
    _mirror(
        axes[0],
        pi[1],
        ones,
        arm == 1,
        names=(group(treated), group(reference)),
        bounds=(),
    )
    axes[0].set_ylabel("Share of units")
    axes[0].set_xlabel(f"Predicted probability of {treatment_label or treated}")
    time = float(result.horizons[k])
    if censoring:
        product = pi[:, :, None] * retention_before(record)
        limit = Limit(floor, None, "Floor the fit put on this product")
        for axis, code in zip(axes[1:], (1, 0), strict=True):
            label = result.arms[code]
            rows = arm == code
            _mirror(
                axis,
                product[code, rows, k],
                ones[rows],
                np.ones(int(rows.sum()), dtype=bool),
                names=(group(label), None),
                bounds=[limit],
            )
            axis.set_ylabel("Share of units")
            axis.set_xlabel(
                f"Probability of {label} and staying uncensored just before {time_token(time)}"
            )
    _core.header(
        axes[0],
        "Predicted probability of treatment, by arm",
        f"{_predictions(record, 'predictions')} of the treatment model, before any floor",
        key_sources=axes,
    )
    found = [
        "The fit's floor bounds the product of the treatment probability and the "
        "probability of staying uncensored, not the treatment probability alone, so no floor "
        "is drawn on it" + ("." if censoring else "; pass censoring=True to draw that product.")
    ]
    if censoring:
        found.append(
            f"The lower panels draw, for the units given each arm, that product just before "
            f"target time {time_token(time)}, before the floor ({floor:.3g}); the share below "
            "the floor is printed at its foot. It counts every unit given the arm, followed to "
            "that time or not, so it differs from result.record.bounded_share, which counts "
            "the times each unit was followed."
        )
    _core.add_notes(axes[-1], found)
    return fig


# --------------------------------------------------------------------------- weights


def weights(
    result: ContinuousSurvivalResult,
    *,
    regimens: Sequence[str] | None,
    horizon: int | None,
    cause: str | None,
    repeat: int,
    labels: dict[str, str] | None,
    time_label: str,
    counterfactual: bool,
    title: str | None,
) -> Figure:
    """Boxes of :math:`1 / (\\hat\\pi(a \\mid L)\\hat S_c(t_k^- \\mid a, L))` per target time."""
    from ._weights import _box, _chosen_regimens, _percent_text

    named = [key for key, value in (("horizon", horizon), ("cause", cause)) if value is not None]
    if named:
        raise ValueError(
            f"{'= and '.join(named)}= does not apply to a continuous-time survival fit: its "
            "weights do not depend on the cause, and every target time is drawn"
        )
    if repeat != 1:
        raise ValueError(
            "repeat= does not apply to a continuous-time survival fit, which has one draw"
        )
    record = result.record
    held = list(result.arms)
    names = held if regimens is None else _chosen_regimens(regimens, held)
    arm = np.asarray(record.arm)
    product = treatment_probabilities(record)[:, :, None] * retention_before(record)
    floor = float(record.weight_floor)
    times = tuple(float(t) for t in result.horizons)
    slots = np.arange(len(times), dtype=float)
    fig, (top,) = _core.new_figure(1, figsize=(7.0, 4.8))
    count = len(names)
    step = _BOX_WIDTH / count
    shown_names = [(labels or {}).get(name, name) for name in names]
    limit = 1.0 / floor
    for index, name in enumerate(names):
        code = held.index(name)
        color = _core.series_color(index)
        shown = shown_names[index]
        offset = (index - (count - 1) / 2.0) * step
        rows = arm != code if counterfactual else arm == code
        if not rows.any():
            continue
        cells = product[code, rows, :]
        stats, positions, peaks = [], [], []
        for k, slot in enumerate(slots):
            used = 1.0 / cells[:, k]
            used = used[np.isfinite(used) & (used > 0)]
            if not used.size:
                continue
            stats.append(_box(used))
            positions.append(slot + offset)
            peaks.append(float(used.max()))
        top.bxp(
            stats,
            positions=positions,
            widths=step * 0.85,
            patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": color, "alpha": 0.35, "edgecolor": color, "linewidth": 1.0},
            medianprops={"color": color, "linewidth": 1.6},
            whiskerprops={"color": color, "linewidth": 1.0},
            capprops={"color": color, "linewidth": 1.0},
            manage_ticks=False,
        )
        top.scatter(
            positions,
            peaks,
            marker="x",
            s=22,
            color=color,
            linewidths=1.2,
            zorder=3,
            gid="cleverly-weight-max",
        )
        if count > 1:
            # Identity never rests on colour alone: each box carries its arm's name.
            for position, box in zip(positions, stats, strict=True):
                top.annotate(
                    shown,
                    xy=(position, box["whislo"]),
                    xytext=(0.0, -3.0),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=_core.TICK_SIZE - 1.0,
                    color=_core.INK,
                    gid=_core.GID_SERIES_LABEL,
                )
        for k, slot in enumerate(slots):
            share = float(np.mean(cells[:, k] < floor))
            top.plot(
                [slot + offset - step * 0.5, slot + offset + step * 0.5],
                [limit, limit],
                color=_core.SECONDARY_INK,
                linestyle=(0, (1, 2)),
                linewidth=1.4,
                zorder=2.5,
                label=f"Largest weight the floor allows ({limit:.3g})",
                gid=_core.GID_MARKER,
            )
            top.annotate(
                _percent_text(share),
                xy=(slot + offset, limit),
                xytext=(0.0, 3.0),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=_core.TICK_SIZE - 1.0,
                color=_core.SECONDARY_INK,
                gid="cleverly-tail-share",
            )
    _core.log_axis(top, "y")
    top.set_ylabel("Weight before the floor (log scale)")
    low, high = top.get_ylim()
    top.set_ylim(low / (1.25 if count > 1 else 1.0), max(high, limit * 1.6))
    top.set_xticks(list(slots))
    top.set_xticklabels([time_token(t) for t in times])
    top.set_xlim(-0.7, len(times) - 0.3)
    top.set_xlabel(time_label)
    which = "it did not receive" if counterfactual else "it received"
    _core.header(
        top,
        title or "Weights over time",
        f"Each unit's weight under the arm {which}, just before each target time: "
        + ", ".join(shown_names),
        key_sources=[top],
    )
    population = "given the other arm" if counterfactual else "given that arm"
    found = [
        f"{_predictions(record, 'probabilities')}.",
        "Each weight is 1 / (pi(a | L) S_c(t- | a, L)) at a target time t, before the floor: "
        "the inverse of the probability of the arm times the probability of staying "
        "uncensored just before t. The fit's weights at the observed times up to t are at "
        "most this, because the probability of staying uncensored only falls.",
        "Boxes span the middle half of the weights, whiskers the 1st to 99th percentile, "
        "crosses the largest weight.",
        f"Each box holds every unit {population}, followed to that time or not: the fit's "
        "record keeps no follow-up times, so no effective sample size among the units still "
        "followed is drawn.",
        f"The percentage above each dotted line is the share of those units whose product "
        f"the floor ({floor:.3g}) raises. result.record.bounded_share counts only the times "
        "each unit was followed under the arm it received"
        + (
            ", and result.record.last_time_floor_share counts both arms at the last target time."
            if counterfactual
            else "."
        ),
        "Descriptive: the weights are read from the fit, with no interval.",
    ]
    if counterfactual:
        found.insert(
            1,
            "Each box is labelled by the arm whose weight it draws, over the units that "
            "received the other arm.",
        )
    _core.add_notes(top, found)
    return fig


# --------------------------------------------------------------------------- learners


def _role_title(role: str) -> str:
    if role == "treatment":
        return "Treatment model"
    return role[:1].upper() + role[1:]


def learners(source: Any) -> Figure:
    """One panel per hazard and the treatment model: each candidate's loss, the chosen marked."""
    from ._diagnostics import _finish

    report = selections(source)
    rows = [row for row in report.rows if row.members]
    supplied = [row for row in report.rows if not row.members]
    sizes = [len(row.members) for row in rows]
    fig, axes = _core.new_figure(
        len(rows),
        figsize=(7.0, 1.9 + sum(0.42 * size + 1.0 for size in sizes)),
        height_ratios=[size + 1.5 for size in sizes],
    )
    unscored = False
    labelled = False
    for axis, row in zip(axes, rows, strict=True):
        losses = np.asarray(row.losses, dtype=float)
        positions = np.arange(len(row.members), dtype=float)
        chosen = chosen_index(row)
        finite = np.isfinite(losses)
        others = finite & (positions != chosen)
        axis.scatter(
            losses[others],
            positions[others],
            s=42,
            color=_core.PALETTE[0],
            edgecolor=_core.FACE,
            linewidth=0.8,
            zorder=3,
            gid="cleverly-learner-loss",
        )
        if finite[chosen]:
            axis.scatter(
                [losses[chosen]],
                [positions[chosen]],
                s=130,
                color=_core.PALETTE[0],
                edgecolor=_core.INK,
                linewidth=1.3,
                zorder=4,
                label="Chosen candidate" if not labelled else "_nolegend_",
                gid="cleverly-learner-chosen",
            )
            labelled = True
        for position, value in zip(positions, losses, strict=True):
            if math.isfinite(float(value)):
                axis.annotate(
                    f"{value:.2f}",
                    xy=(float(value), position),
                    xytext=(7.0, 0.0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=_core.TICK_SIZE,
                    color=_core.INK,
                    gid="cleverly-value-label",
                )
        ticks = []
        for index, member in enumerate(row.members):
            if index == chosen and len(row.members) == 1:
                ticks.append(f"{member} (chosen, not cross-validated)")
                unscored = True
            elif index == chosen:
                ticks.append(f"{member} (chosen)")
            elif not finite[index]:
                ticks.append(f"{member} (no finite loss)")
            else:
                ticks.append(str(member))
        axis.set_yticks(positions)
        axis.set_yticklabels(ticks)
        axis.set_ylim(len(row.members) - 0.4, -0.6)
        if finite.any():
            low, high = float(losses[finite].min()), float(losses[finite].max())
            pad = 0.12 * (high - low) if high > low else 0.05 * max(abs(high), 1.0)
            axis.set_xlim(low - pad, high + 2.2 * pad)
        else:
            axis.set_xticks([])
        axis.set_xlabel(
            "Cross-validated log loss"
            if row.role == "treatment"
            else "Cross-validated negative log partial likelihood"
        )
        axis.set_title(
            _role_title(row.role), loc="left", fontsize=_core.LABEL_SIZE, color=_core.INK, pad=4.0
        )
        _core.style_axes(axis, grid="x")
    subtitle = "Each candidate's cross-validated loss; lower is better"
    if report.cross_fitted:
        subtitle += f". First fold's selection of {report.n_folds}"
    found = [
        "Descriptive: each candidate's cross-validated loss, summed over the folds; no "
        "interval is drawn. A hazard's loss is the cross-validated partial likelihood of "
        "Verweij and van Houwelingen: for each fold, the negative log partial likelihood "
        "over every row minus that over the training rows, with the model fitted on the "
        "training rows. The treatment model's loss is the log loss of its predictions on "
        "each fold's held-out rows.",
        "Each selection keeps one candidate, so the chosen one is marked and no weights are "
        "drawn. Each panel's axis spans its own losses and does not start at zero, so panels "
        "do not share a scale: read the printed values.",
    ]
    if report.cross_fitted:
        found.append(
            f"The fit selected each model inside each of its {report.n_folds} cross-fitting "
            "folds; result.record keeps the first fold's selections, which this figure draws."
        )
    if unscored:
        found.append(
            "A one-member library is not cross-validated: its candidate is chosen with no "
            "loss, so no point is drawn."
        )
    if supplied:
        found.append(
            "The treatment model is the supplied treatment_learner, which was not selected, "
            "so it has no panel."
        )
    _finish(fig, axes, "Hazard and treatment model selection", subtitle, found, owned=True)
    return fig


# --------------------------------------------------------------------------- calibration

#: The words of each censored PIT run in a panel title and the subtitle.
_CURVE_WORDS = {
    "survival": "All-cause survival curve",
    "censoring": "Censoring curve",
    "visit": "Visit intensity",
}


def _invalid(text: str) -> Exception:
    from .._refusal import RefusalReason
    from ..exceptions import CapabilityError

    return CapabilityError(text, reason=RefusalReason.INVALID_DECLARATION)


def _verdict_words(reading: Any) -> str:
    """A reading's verdict: a licensed rejection, a licensed non-rejection, or none."""
    if reading.passed is False:
        return "rejected at 5%"
    # A licensed non-rejection prints passed=None (fail-only) and carries its scope sentence.
    return "not rejected" if reading.scope_sentence is not None else "no verdict"


def _pit_words(reading: Any) -> str:
    """A reading's p-value and verdict, or why its test is withheld, for the subtitle."""
    name = _CURVE_WORDS[reading.curve]
    if reading.p_value is None:
        why = "an in-sample fit" if reading.in_sample else reading.reason
        return f"{name}: test withheld ({why})"
    verdict = _verdict_words(reading)
    return f"{name}: p = {reading.p_value:.3g} ({verdict})"


def _pit_panel(axis: Any, reading: Any) -> None:
    """One curve's PIT histogram against the uniform line, the merged groups shaded."""
    bins = reading.bins
    edges = np.asarray(reading.edges, dtype=float)
    masses = np.asarray(reading.masses, dtype=float)
    for position, (first, stop) in enumerate(reading.groups):
        if stop - first > 1:
            axis.axvspan(
                edges[first],
                edges[stop],
                color=_core.CONTEXT,
                alpha=0.35,
                linewidth=0.0,
                zorder=0.5,
                label="Merged bins" if position == 0 else "_nolegend_",
                gid="cleverly-merged-group",
            )
    bars = axis.bar(
        edges[:-1],
        masses,
        width=1.0 / bins,
        align="edge",
        color=_core.PALETTE[0],
        edgecolor=_core.FACE,
        linewidth=0.8,
        zorder=2,
    )
    for bar in bars:
        bar.set_gid("cleverly-pit-bin")
    # The key reads one bar, since it cannot draw the container.
    bars.patches[0].set_label("Bin mass")
    _core.reference_line(axis, 1.0 / bins, label="Uniform (calibrated curve)")
    top = float(masses.max()) if masses.size else 1.0 / bins
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, max(top, 1.0 / bins) * 1.3)
    axis.set_xlabel("Fitted curve at the row's time (PIT)")
    axis.set_ylabel("Mean mass per row")
    axis.set_title(
        _CURVE_WORDS[reading.curve],
        loc="left",
        fontsize=_core.LABEL_SIZE,
        color=_core.INK,
        pad=4.0,
    )
    _core.style_axes(axis, grid="y")


def _pit_notes(readings: Sequence[Any]) -> list[str]:
    first = readings[0]
    found = [
        "Each row spreads unit mass uniformly over an interval read off the fitted curve at "
        "its own time: an event over the curve's jump at its time, a censored row from 0 to "
        "the curve's value. Under a calibrated curve, and censoring independent of the event "
        "times given treatment and covariates, every bin's expected mass is its width, drawn "
        "as the uniform line.",
        f"The curves are tested up to {time_token(first.last)}, the last target time or restricted "
        f"horizon; a row followed past {time_token(first.grid_end)}, the last observed time "
        "there, is read as censored at it, and in the censoring run so is a censoring at "
        f"{time_token(first.last)}, which the censoring fit stops short of.",
        "The low bins are merged, from the lowest up, until each group holds enough observed "
        "occurrences for the test; shaded spans are merged groups, and the test compares each "
        "group's mass with its width.",
    ]
    for reading in readings:
        name = _CURVE_WORDS[reading.curve]
        if reading.reason is not None:
            found.append(f"{name}: {reading.reason}")
        if reading.scope_sentence is not None:
            found.append(f"{name}: {reading.scope_sentence}")
        if reading.censored_share is not None:
            found.append(
                f"{name}: {reading.censored_share:.0%} of rows are censored in this run and "
                f"{reading.events} occurrences are observed."
            )
    found.extend(dict.fromkeys(item for reading in readings for item in reading.caveats))
    return found


def _risk_panel(axis: Any, table: Any) -> None:
    """One cause's predicted against IPCW observed risk per decile of predicted risk."""
    x = np.asarray(table.predicted, dtype=float)
    y = np.asarray(table.observed, dtype=float)
    rows = np.asarray(table.rows, dtype=float)
    high = max(float(np.nanmax(np.concatenate([x, y]))), 1e-3) * 1.1
    axis.plot(
        [0.0, high],
        [0.0, high],
        color=_core.REFERENCE,
        linestyle=(0, (4, 3)),
        zorder=1,
        gid=_core.GID_REFERENCE,
    )
    axis.scatter(
        x,
        y,
        s=20 + 180 * rows / rows.max(),
        color=_core.PALETTE[0],
        edgecolor=_core.FACE,
        linewidth=0.8,
        zorder=3,
        gid="cleverly-risk-bin",
    )
    axis.set_xlim(0.0, high)
    axis.set_ylim(0.0, high)
    axis.set_xlabel("Mean predicted risk")
    axis.set_ylabel("IPCW observed risk")
    axis.set_title(
        f"Cause {table.cause}" if table.cause != "1" else "Event",
        loc="left",
        fontsize=_core.LABEL_SIZE,
        color=_core.INK,
        pad=4.0,
    )
    _core.style_axes(axis, grid="both")


def survival_calibration(
    source: Any,
    *,
    regimen: str | None,
    horizon: int | None,
    cause: str | None,
    title: str | None,
    ax: Any,
) -> Figure:
    """The censored PIT panels of a continuous-time survival fit, or its time-t risk table.

    ``source`` is the fit, its ``nuisance_models()`` report or one
    :class:`~cleverly.survival.CensoredPIT`. ``horizon=`` is an index into the fit's target
    times and draws the table at that time, one panel per cause unless ``cause=`` names one.
    """
    from ..survival.diagnostics import CensoredPIT
    from ._diagnostics import _finish

    if regimen is not None:
        raise _invalid("a continuous-time survival fit has no regimens; drop regimen=")
    if isinstance(source, dict):
        # The clocks a family withholds (an in-sample fit, no censored unit) have no
        # histogram: the dict draws the clocks that were read.
        drawn = tuple(reading for reading in source.values() if reading.masses)
        source = drawn or tuple(source.values())[:1]
    if isinstance(source, (CensoredPIT, tuple)):
        if horizon is not None or cause is not None:
            raise _invalid(
                "a censored PIT reading holds one curve's histogram; pass the fit or its "
                "nuisance_models() for the time-t risk table"
            )
        readings: tuple[Any, ...] = source if isinstance(source, tuple) else (source,)
        tables: tuple[Any, ...] = ()
    else:
        report = source.diagnostics.nuisance_models() if hasattr(source, "diagnostics") else source
        readings = tuple(report.calibration.values())
        tables = tuple(report.risk_calibration)
    if horizon is None and cause is not None:
        raise _invalid("cause= selects in the time-t risk table, which horizon= draws")
    if horizon is not None:
        return _risk_figure(tables, horizon, cause, title, ax)
    for reading in readings:
        if not reading.masses:
            # A reading withheld before any row was read (the result holds no data) has no
            # histogram to draw.
            raise _invalid(
                f"{reading.reason}, so the {reading.curve} curve's censored PIT has no "
                "histogram to draw; plot the fitted result, which holds its data"
            )
    count = len(readings)
    if ax is not None and count > 1:
        raise ValueError(
            "ax= takes one panel, but a continuous-time fit draws one per curve; pass one "
            "CensoredPIT from nuisance_models().calibration"
        )
    if count == 1:
        fig, axis = _core.figure_for(ax, figsize=(5.6, 4.6))
        axes = [axis]
    else:
        fig, axes = _core.new_figure(1, ncols=count, figsize=(5.0 * count, 4.8))
    for axis, reading in zip(axes, readings, strict=True):
        _pit_panel(axis, reading)
    subtitle = "; ".join(_pit_words(reading) for reading in readings)
    heading = title or "Calibration of the fitted curves"
    _finish(fig, axes, heading, subtitle, _pit_notes(readings), owned=ax is None)
    return fig


def _risk_figure(
    tables: tuple[Any, ...], horizon: Any, cause: str | None, title: str | None, ax: Any
) -> Figure:
    from ._diagnostics import _finish

    times = list(dict.fromkeys(table.horizon for table in tables))
    if not times:
        raise _invalid(
            "the result holds no data, so it has no time-t risk table to draw; drop horizon="
        )
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
        raise _invalid(
            f"horizon= is the index of one of the fit's {len(times)} target times; got {horizon!r}"
        )
    if not 0 <= int(horizon) < len(times):
        raise _invalid(
            f"horizon={horizon!r} is out of range: the fit has {len(times)} target times "
            f"({', '.join(time_token(t) for t in times)}), indexed from 0"
        )
    time = times[int(horizon)]
    chosen = [table for table in tables if table.horizon == time]
    if cause is not None:
        chosen = [table for table in chosen if table.cause == str(cause)]
        if not chosen:
            held = sorted({table.cause for table in tables})
            raise _invalid(f"the fit has no cause {cause!r}; it has {held}")
    if ax is not None and len(chosen) > 1:
        raise ValueError("ax= takes one panel; name one cause with cause=")
    if len(chosen) == 1:
        fig, axis = _core.figure_for(ax, figsize=(5.2, 5.2))
        axes = [axis]
    else:
        fig, axes = _core.new_figure(1, ncols=len(chosen), figsize=(4.2 * len(chosen) + 0.6, 4.8))
    for axis, table in zip(axes, chosen, strict=True):
        _risk_panel(axis, table)
    subtitle = f"Risk by time {time_token(time)}, binned at the deciles of the predicted risk"
    found = [
        "Each point is a bin of rows at the deciles of their predicted risk; its area shows "
        "the rows. The observed risk weighs each event at or before the target time by one "
        "over the fit's estimated probability of remaining uncensored just before it.",
        *chosen[0].caveats,
    ]
    if any(np.isnan(table.observed).any() for table in chosen):
        found.append(
            "A bin with no point holds an event row whose estimated probability of remaining "
            "uncensored is 0, so its weight is infinite and its observed risk undefined."
        )
    if chosen[0].in_sample:
        found.append(
            "The curves of an in-sample fit were fitted on the rows the table reads, so it "
            "reads optimistic."
        )
    heading = title or "Predicted against observed risk"
    _finish(fig, axes, heading, subtitle, found, owned=ax is None)
    return fig


def _local_words(reading: Any) -> str:
    """A local reading's statistic and verdict, or why its test is withheld."""
    name = _CURVE_WORDS[reading.curve]
    if reading.p_value is None:
        return f"{name}: test withheld ({reading.reason})"
    verdict = _verdict_words(reading)
    return f"{name}: t = {reading.statistic:.3g}, p = {reading.p_value:.3g} ({verdict})"


def _local_panel(axis: Any, reading: Any) -> None:
    """The predicted bin masses of the most and least deviating held-out rows."""
    rows = reading.where
    bins = sum(1 for key in rows[0] if key.startswith("predicted_"))
    edges = np.linspace(0.0, 1.0, bins + 1)
    width = 1.0 / bins
    groups = (
        (rows[-1], "Most deviating tenth", _core.PALETTE[0], 0.0),
        (rows[0], "Least deviating tenth", _core.PALETTE[1], width / 2),
    )
    top = width
    for row, label, colour, offset in groups:
        masses = np.asarray([row[f"predicted_{k + 1}"] for k in range(bins)], dtype=float)
        top = max(top, float(masses.max()))
        bars = axis.bar(
            edges[:-1] + offset,
            masses,
            width=width / 2,
            align="edge",
            color=colour,
            edgecolor=_core.FACE,
            linewidth=0.8,
            zorder=2,
        )
        for bar in bars:
            bar.set_gid("cleverly-local-bin")
        bars.patches[0].set_label(label)
    _core.reference_line(axis, width, label="Uniform (calibrated curve)")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, top * 1.3)
    axis.set_xlabel("Fitted curve at the row's time (PIT)")
    axis.set_ylabel("Predicted mean mass per row")
    axis.set_title(
        _CURVE_WORDS[reading.curve],
        loc="left",
        fontsize=_core.LABEL_SIZE,
        color=_core.INK,
        pad=4.0,
    )
    _core.style_axes(axis, grid="y")


def _step_panel(axis: Any, reading: Any) -> None:
    """The per-step test's held-out unit-steps by group: predicted and observed residuals.

    Under a calibrated hazard each group's mean residual :math:`dN - \\hat\\lambda` is 0; a
    group whose observed mean follows its predicted one away from 0 is where the hazard
    misses.
    """
    rows = reading.where
    groups = np.asarray([row["group"] for row in rows], dtype=float)
    width = 0.38
    for key, label, colour, offset in (
        ("predicted", "Predicted mean residual", _core.PALETTE[0], -width / 2),
        ("observed", "Observed mean residual", _core.PALETTE[1], width / 2),
    ):
        values = np.asarray([row[key] for row in rows], dtype=float)
        bars = axis.bar(
            groups + offset,
            values,
            width=width,
            color=colour,
            edgecolor=_core.FACE,
            linewidth=0.8,
            zorder=2,
        )
        for bar in bars:
            bar.set_gid("cleverly-local-step")
        bars.patches[0].set_label(label)
    _core.reference_line(axis, 0.0, label="Zero (calibrated hazard)")
    axis.set_xlabel("Group of held-out steps, by rising predicted residual")
    axis.set_ylabel("Mean residual, events less fitted hazard")
    axis.set_title(
        _CURVE_WORDS[reading.curve],
        loc="left",
        fontsize=_core.LABEL_SIZE,
        color=_core.INK,
        pad=4.0,
    )
    _core.style_axes(axis, grid="y")


def local_calibration_figure(
    source: Any,
    *,
    regimen: str | None,
    horizon: int | None,
    cause: str | None,
    title: str | None,
    ax: Any,
) -> Figure:
    """The local calibration panels: one :class:`~cleverly.survival.LocalCalibration` or both.

    Each panel draws the regressions' predicted bin masses for the tenth of held-out rows they
    predict furthest from uniform and the tenth they predict nearest, against the uniform
    line. Descriptive: no interval is drawn.
    """
    from ._diagnostics import _finish

    if regimen is not None or horizon is not None or cause is not None:
        raise _invalid(
            "a local calibration reading has no regimens, target times or causes; drop "
            "regimen=, horizon= and cause="
        )
    if isinstance(source, dict):
        # A withheld clock has no table: the dict draws the clocks that were read.
        drawn = tuple(reading for reading in source.values() if reading.where)
        source = drawn or tuple(source.values())[:1]
    readings = tuple(source) if isinstance(source, tuple) else (source,)
    for reading in readings:
        if not reading.where:
            raise _invalid(
                f"{reading.reason}, so the {reading.curve} curve's local calibration has no "
                "table to draw"
            )
    count = len(readings)
    if ax is not None and count > 1:
        raise _invalid(
            "ax= takes one panel, but the pair of readings draws one per curve; pass one "
            "LocalCalibration"
        )
    if count == 1:
        fig, axis = _core.figure_for(ax, figsize=(5.6, 4.6))
        axes = [axis]
    else:
        fig, axes = _core.new_figure(1, ncols=count, figsize=(5.0 * count, 4.8))
    for axis, reading in zip(axes, readings, strict=True):
        if getattr(reading, "form", "baseline") == "per_step":
            _step_panel(axis, reading)
        else:
            _local_panel(axis, reading)
    subtitle = "; ".join(_local_words(reading) for reading in readings)
    per_step = any(getattr(reading, "form", "baseline") == "per_step" for reading in readings)
    found = [
        "Each step's residual, the event less the fitted hazard, is regressed on the unit's "
        "observed history at the step on half of the units; the other half's steps are sorted "
        "into ten groups by their predicted residual, and the bars are each group's mean "
        "predicted and observed residual. Under a calibrated hazard every mean is near 0. "
        "Descriptive: no interval is drawn."
        if per_step
        else "Each bin's mass of the censored PIT is regressed on the received arm and the "
        "baseline covariates on half of the rows; the bars are the regressions' mean "
        "predictions over the tenth of the other half's rows they predict furthest from "
        "uniform, and over the tenth they predict nearest. Under a curve calibrated given the "
        "covariates every prediction is near the uniform line. Descriptive: no interval is "
        "drawn.",
    ]
    for reading in readings:
        name = _CURVE_WORDS[reading.curve]
        if reading.reason is not None:
            found.append(f"{name}: {reading.reason}")
        if reading.scope_sentence is not None:
            found.append(f"{name}: {reading.scope_sentence}")
    found.extend(dict.fromkeys(item for reading in readings for item in reading.caveats))
    heading = title or (
        "Local calibration of the fitted hazards"
        if per_step
        else "Local calibration of the fitted curves"
    )
    _finish(fig, axes, heading, subtitle, found, owned=ax is None)
    return fig
