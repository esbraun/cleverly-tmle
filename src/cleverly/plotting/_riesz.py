"""The weights of a ``riesz_tmle`` fit: the representer that multiplies each stage's residual.

A Riesz fit's weight is its representer (plan 6.3). At each stage it is ``omega_observed``, the
product of the stage representers from the outermost stage to this one, on the rows whose
residual enters the score. :func:`weights` draws its spread stage by stage and the Kish
effective sample size it leaves, read from the stored stage records, so an analytic and a
direct fit draw the same quantity: a direct fit has no propensity to divide by, and none is
reconstructed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _core

if TYPE_CHECKING:  # pragma: no cover - typing only
    from matplotlib.figure import Figure

    from ..riesz.result import RieszStageFit

__all__ = ["StageWeights", "member_stages", "stage_weights", "weights"]

#: The width one stage's boxes share.
_BOX_WIDTH = 0.7


@dataclass(frozen=True)
class StageWeights:
    """The representer weights one stage of one member reads.

    Parameters
    ----------
    stage : int
        The stage's index counted from the outermost stage, from one: the time point of a
        regimen fit.
    used : ndarray of float
        ``|omega_observed|`` on the residual rows where it is not zero.
    effective_n : float
        The Kish effective sample size of the data weight times ``|omega_observed|`` there.
    rows : int
        The rows it reads.
    extreme : bool
        The stored tail flag of the stage.
    """

    stage: int
    used: Any
    effective_n: float
    rows: int
    extreme: bool


def stage_weights(stage: RieszStageFit, weights: Any) -> StageWeights:
    """The weights a stage's residual is multiplied by, as the stage's tail check reads them.

    Parameters
    ----------
    stage : RieszStageFit
        The stored stage record.
    weights : ndarray of float
        The fit's mean-one data weights.

    Returns
    -------
    StageWeights
        The rows of ``R_j`` where ``omega_observed != 0``, the tail check's rows.
    """
    omega = np.asarray(stage.omega_observed, dtype=float)
    mask = np.asarray(stage.residual_rows, dtype=bool) & (omega != 0.0)
    used = np.abs(omega[mask])
    mass = used * np.asarray(weights, dtype=float)[mask]
    squared = float(np.sum(mass**2))
    effective = float(np.sum(mass)) ** 2 / squared if squared > 0.0 else 0.0
    checks = stage.diagnostics
    return StageWeights(
        stage=int(stage.paper_index),
        used=used,
        effective_n=effective,
        rows=int(mask.sum()),
        extreme=bool(checks.tails.extreme) if checks is not None else False,
    )


def member_stages(result: Any, repeat: int, horizon: int | None) -> dict[str, list[Any]]:
    """Each member's stored stages in one draw, outermost first, keyed by its label.

    Parameters
    ----------
    result : RieszResult or LongitudinalResult
        A ``riesz_tmle`` fit.
    repeat : int
        The draw, counted from one.
    horizon : int or None
        The horizon of a regimen curve fit; the largest when omitted.

    Returns
    -------
    dict of str to list of RieszStageFit
        Arms or policies of a point fit, regimens of a regimen fit.
    """
    stacks = getattr(result, "stacks", None)
    members: dict[str, list[Any]] = {}
    if stacks:
        for stage in stacks[repeat - 1]:
            members.setdefault(str(stage.member), []).append(stage)
    else:
        fits = list(result._repeats[repeat - 1].fits.values())
        reached = max(int(fit.horizon) for fit in fits) if horizon is None else int(horizon)
        for fit in fits:
            if int(fit.horizon) == reached:
                members.setdefault(str(fit.regimen.label), list(fit.stages))
    return {
        name: sorted(stages, key=lambda stage: stage.paper_index)
        for name, stages in members.items()
    }


def weights(
    result: Any,
    *,
    regimens: Sequence[str] | None,
    horizon: int | None,
    repeat: int,
    labels: dict[str, str] | None,
    time_label: str,
    title: str | None,
) -> Figure:
    """Draw a ``riesz_tmle`` fit's representer weights stage by stage.

    Parameters
    ----------
    result : RieszResult or LongitudinalResult
        A ``riesz_tmle`` fit.
    regimens : sequence of str or None
        The members to draw: arms or policies of a point fit, regimens of a regimen fit.
    horizon : int or None
        The horizon of a regimen curve fit.
    repeat : int
        The draw, counted from one.
    labels : dict or None
        Words for each member.
    time_label : str
        Words for a stage of a regimen fit.
    title : str or None
        The title.

    Returns
    -------
    Figure
        Two panels with a shared x axis.
    """
    from ..exceptions import DataError
    from ._weights import _box, _chosen_regimens, _end_labels

    point = bool(getattr(result, "stacks", None))
    draws = len(result.stacks) if point else len(result._repeats)
    if isinstance(repeat, bool) or not isinstance(repeat, int) or not 1 <= repeat <= draws:
        raise DataError(f"repeat must be an integer from 1 to {draws}; got {repeat!r}")
    if point and horizon is not None:
        raise ValueError("horizon= picks a regimen curve's horizon; a point fit has one")
    if not point and horizon is not None:
        held_horizons = {int(fit.horizon) for fit in result._repeats[repeat - 1].fits.values()}
        if int(horizon) not in held_horizons:
            raise DataError(
                f"horizon {horizon!r} is not in the result; it holds {sorted(held_horizons)}"
            )
    members = member_stages(result, repeat, horizon)
    held = list(members)
    if regimens is None:
        if len(held) > _core.MAX_SERIES:
            raise DataError(
                f"the result holds {len(held)} members and one panel draws at most "
                f"{_core.MAX_SERIES}; choose up to {_core.MAX_SERIES} of {held} with regimens="
            )
        names = held
    else:
        names = _chosen_regimens(regimens, held)
    data_weights = np.asarray(result.data.weights, dtype=float)
    series = {
        name: [stage_weights(stage, data_weights) for stage in members[name]] for name in names
    }
    stages = sorted({item.stage for items in series.values() for item in items})
    axis_words = time_label if not point else "Stage"
    fig, (top, bottom) = _core.new_figure(
        2, figsize=(7.0, 6.4), sharex=True, height_ratios=[3.0, 2.0]
    )
    count = len(names)
    step = _BOX_WIDTH / count
    shown = [(labels or {}).get(name, name) for name in names]
    ends: list[tuple[float, str, str]] = []
    flagged: list[str] = []
    for index, name in enumerate(names):
        color = _core.series_color(index)
        offset = (index - (count - 1) / 2.0) * step
        items = series[name]
        drawn = [item for item in items if item.used.size]
        if drawn:
            positions = [item.stage + offset for item in drawn]
            stats = [_box(item.used) for item in drawn]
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
                [float(item.used.max()) for item in drawn],
                marker="x",
                s=22,
                color=color,
                linewidths=1.2,
                zorder=3,
                gid="cleverly-weight-max",
            )
            if count > 1:
                for position, box in zip(positions, stats, strict=True):
                    top.annotate(
                        shown[index],
                        xy=(position, box["whislo"]),
                        xytext=(0.0, -3.0),
                        textcoords="offset points",
                        ha="center",
                        va="top",
                        fontsize=_core.TICK_SIZE - 1.0,
                        color=_core.INK,
                        gid=_core.GID_SERIES_LABEL,
                    )
        flagged.extend(
            f"{shown[index]}, {axis_words.lower()} {item.stage}" for item in items if item.extreme
        )
        x = [item.stage for item in items]
        rows = np.asarray([item.rows for item in items], dtype=float)
        effective = np.asarray([item.effective_n for item in items], dtype=float)
        bottom.plot(
            x,
            rows,
            marker="o",
            markersize=4,
            markerfacecolor=_core.FACE,
            markeredgecolor=color,
            color=color,
            linestyle=(0, (4, 2)),
            linewidth=1.0,
            gid="cleverly-followed",
        )
        bottom.plot(
            x, effective, marker="o", color=color, linewidth=1.8, gid="cleverly-effective-n"
        )
        if count > 1:
            ends.append((float(rows[-1]), f"{shown[index]}: units read", color))
            ends.append((float(effective[-1]), f"{shown[index]}: effective sample size", color))
        else:
            ends.append((float(rows[-1]), "Units read", color))
            ends.append((float(effective[-1]), "Effective sample size", color))
    _core.log_axis(top, "y")
    top.set_ylabel("|Representer| each unit carried (log scale)")
    if count > 1:
        low, high = top.get_ylim()
        top.set_ylim(low / 1.25, high)
    bottom.set_ylabel("Units")
    bottom.set_xlabel(axis_words)
    bottom.set_xticks(stages)
    bottom.set_xlim(stages[0] - 0.7, stages[-1] + 0.7)
    bottom.set_ylim(0.0, max(item.rows for items in series.values() for item in items) * 1.1)
    _core.header(
        top,
        title or ("Representer weights by stage" if point else "Representer weights over time"),
        "Riesz representer multiplying each residual, "
        + ("arm or policy " if point else "regimen ")
        + ", ".join(shown),
        key_sources=[top],
    )
    strategy = getattr(result, "strategy", None)
    if not isinstance(strategy, str):
        strategy = next(
            (fit.strategy for fit in result._repeats[repeat - 1].fits.values()), "analytic"
        )
    source = (
        "learned directly, with no treatment model"
        if strategy in ("direct", "provided")
        else "built from the fitted treatment model"
    )
    found = [
        f"Cross-fitting draw {repeat} of {draws}"
        + (f", horizon {max(_fit_horizons(result, repeat, horizon))}" if not point else "")
        + f". The representer was {source}.",
        "Each box holds |omega|, the product of the stage representers from the first "
        f"{'stage' if point else time_label.lower()} to this one, on the units whose residual "
        "enters the stage's score and whose representer is not zero. Boxes span the middle "
        "half, whiskers the 1st to 99th percentile, crosses the largest. In the lower panel, "
        "solid lines are the Kish effective sample size of the data weight times |omega| and "
        "dashed lines the units it reads.",
    ]
    if flagged:
        found.append(
            "The stored tail check flags extreme weights at "
            + ", ".join(flagged)
            + ": read result.diagnostics.nuisance_models().representer_frame()."
        )
    found.append("Descriptive: the weights are read from the fit, with no interval.")
    _core.add_notes(bottom, found)
    _end_labels(bottom, float(stages[-1]), ends)
    return fig


def _fit_horizons(result: Any, repeat: int, horizon: int | None) -> list[int]:
    """The horizons :func:`weights` draws on a regimen fit."""
    held = [int(fit.horizon) for fit in result._repeats[repeat - 1].fits.values()]
    return [int(horizon)] if horizon is not None else [max(held)]
