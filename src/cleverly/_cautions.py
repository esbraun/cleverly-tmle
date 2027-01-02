"""Internal annotations for intervals. Rendering is separate from fitting."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal, Protocol

if TYPE_CHECKING:
    from .inference.influence import ParameterEstimate

Name = Literal["thin_data", "fit_setting", "not_solved", "experimental"]

CODES: Final[dict[str, tuple[Name, str, str]]] = {
    "few_rows": (
        "thin_data",
        "Too few rows decide this estimate. Its interval can be too narrow.",
        "Compare with an estimate decided by more rows.",
    ),
    "few_events": (
        "thin_data",
        "Rare outcomes can make this interval too narrow.",
        "Check the counts of events and non-events.",
    ),
    "poor_overlap": (
        "thin_data",
        "Few followers carry half the expected squared weight. The interval can miss.",
        "Compare with an estimate for the people who could get either treatment.",
    ),
    "few_clusters": (
        "thin_data",
        "Too few independent groups can make the interval too narrow.",
        "Use CoverageStudy to examine the cluster design.",
    ),
    "heavy_tail": (
        "thin_data",
        "A few observations carry the variance. The interval can be too narrow.",
        "Use CoverageStudy to examine rare large outcomes.",
    ),
    "same_rows": (
        "fit_setting",
        "Fitting and evaluating on the same rows can make the interval too narrow.",
        "Try cross-fitting.",
    ),
    "limits_bind": (
        "fit_setting",
        "Limits on weights or chances can shift the estimate beyond its interval.",
        "Compare estimates across limits.",
    ),
    "fixed_weights": (
        "fit_setting",
        "The interval omits uncertainty in estimated weights and can be too narrow.",
        "Use CoverageStudy to examine the effect of estimating weights.",
    ),
    "not_solved": (
        "not_solved",
        "The interval can miss because the calculation was incomplete.",
        "Check the affected step before using this interval.",
    ),
    "experimental": (
        "experimental",
        "The theory does not establish the stated error rate here.",
        "Treat the reported uncertainty as exploratory.",
    ),
}


@dataclass(frozen=True)
class Caution:
    """Describe one reason for caution at one place.

    Parameters
    ----------
    name : str
        Caution family.
    code : str
        Reason key.
    count : float or None
        Measured value where available.
    line : float or None
        Comparison threshold where applicable.
    where : str
        Arm, level, visit, fold or calculation.
    share : float or None
        Fraction of the target in the one-follower group.
    level_outcome : tuple of int and int or None
        Constant outcome and number of units from the interval's level record.
    """

    name: Name
    code: str
    count: float | None
    line: float | None
    where: str
    share: float | None = None

    level_outcome: tuple[int, int] | None = None

    def sentence(self) -> str:
        """Describe the measurement and its consequence.

        Returns
        -------
        str
            Explanation for this place.
        """
        if self.count is None and self.line is not None:
            return f"{self.where} could not be checked."
        if self.level_outcome is not None:
            value, units = self.level_outcome
            who = "Everybody" if value else "Nobody"
            group = {"visit 1, level 1": "treated", "visit 1, level 0": "untreated"}.get(
                self.where, f"at {self.where}"
            )
            return (
                f"{who} among the {units} {group} had the outcome. "
                "The interval allows for that, and it can still be too narrow."
            )
        detail = CODES[self.code][1]
        if self.code == "poor_overlap" and self.line == 1:
            group = "" if self.share is None else f" ({self.share:.1%} of the target)"
            detail = f"Only one follower is expected in this group{group}. "
            detail += "If the effect differs there, the interval can miss."
        if self.count is None:
            return f"{self.where}. {detail}"
        return f"{self.where} measured {self.count:.4g}. {detail}"

    def advice(self) -> str:
        """Suggest one response to the finding.

        Returns
        -------
        str
            Advice independent of the availability of a fitted-data check.
        """
        return CODES[self.code][2]


@dataclass(frozen=True)
class _Reading:
    """Keep both candidates, including noncrossings, for a change of variance."""

    where: str
    followers: float | None
    share: float | None
    error: float
    bias: float | None
    bias_place: str | None
    check_overlap: bool = True

    shift: float | None = field(init=False)

    def __post_init__(self) -> None:
        value = None if self.share is None else self.share * self.error
        object.__setattr__(self, "shift", value)

    def evaluate(
        self, se: float, overlap_se: float | None = None
    ) -> tuple[list[Caution], list[str]]:
        from .inference import _readings

        usable = se > 0 and math.isfinite(se)
        notes = []
        divisor = se if overlap_se is None else overlap_se
        shift = (
            self.shift / divisor
            if self.shift is not None and divisor > 0 and math.isfinite(divisor)
            else None
        )
        items = list(_readings.overlap_cautions(self.where, self.followers, shift, self.share))
        if self.check_overlap and (self.followers is None or shift is None):
            notes.append(f"poor_overlap not checked in full for {self.where}.")
        if self.bias_place is not None:
            if self.bias is None or not usable:
                notes.append(f"limits_bind not checked for {self.bias_place}.")
            else:
                items.extend(_readings.limit_caution(self.bias_place, self.bias / se))
        return items, notes


def _distance(item: Caution) -> float:
    """Order readings from furthest past their line to least severe."""
    if item.line is None or item.count is None:
        return float("inf")
    low, high = sorted((abs(item.line), abs(item.count)))
    return low / high if high else 0.0


def worst_score(rows: list[Caution]) -> list[Caution]:
    """Report a single failed equation for the fit, wherever the result is read."""
    return [min(rows, key=_distance)] if rows else []


def merge(cautions: Iterable[Caution]) -> tuple[Caution, ...]:
    """Keep the most severe record for each reason and place.

    Parameters
    ----------
    cautions : iterable of Caution
        Readings from the inputs of an estimate.

    Returns
    -------
    tuple of Caution
        Records in first occurrence order.
    """
    kept: dict[tuple[str, str], Caution] = {}
    for item in cautions:
        key = item.code, item.where
        if key not in kept or _distance(item) < _distance(kept[key]):
            kept[key] = item
    return tuple(kept.values())


def overlap_cautions(
    where: str, followers: float | None, shift: float | None, share: float | None = None
) -> tuple[Caution, ...]:
    """Read the two overlap lines for one mean.

    Parameters
    ----------
    where : str
        Place of the reading.
    followers : float or None
        Followers holding half of the expected squared weight.
    shift : float or None
        Shift of the one-follower group in standard errors.
    share : float or None
        Fraction of the target in that group.

    Returns
    -------
    tuple of Caution
        Strongest observed crossing. Unavailable checks need a separate note.
    """
    items = []
    if followers is not None and followers < 12:
        items.append(Caution("thin_data", "poor_overlap", followers, 12, where))
    if shift is not None and shift > 1:
        items.append(Caution("thin_data", "poor_overlap", shift, 1, where, share))
    return merge(items)


def fold_cautions(where: str, rows: float) -> tuple[Caution, ...]:
    """Read a single arm or centring group's effective fold count.

    Parameters
    ----------
    where : str
        Fold and group.
    rows : float
        Effective units in this group.

    Returns
    -------
    tuple of Caution
        Fold finding below ten units.
    """
    if rows < 10:
        return (Caution("thin_data", "few_rows", rows, 10.0, where),)
    return ()


class Annotated(Protocol):
    """Read annotations without requiring a particular kind of interval."""

    @property
    def cautions(self) -> tuple[Caution, ...]: ...

    @property
    def assumptions(self) -> tuple[str, ...]: ...


def findings(inputs: Iterable[Annotated]) -> tuple[Caution, ...]:
    """Combine the findings of the inputs read by one calculation."""
    return merge(item for part in inputs for item in part.cautions)


def notes(inputs: Iterable[Annotated]) -> tuple[str, ...]:
    """Retain each assumption once in order of first appearance."""
    return tuple(dict.fromkeys(note for part in inputs for note in part.assumptions))


def repeated(parts: Iterable[ParameterEstimate]) -> tuple[Caution, ...]:
    """Take the lower middle reading of crossings in at least half the shown splits."""
    shown = [part for part in parts if part.supplies_inference]
    groups: dict[str, list[Caution]] = {}
    for part in shown:
        worst: dict[str, Caution] = {}
        for item in sorted(part.cautions, key=_distance):
            if item.where != "hidden variance":
                worst.setdefault(item.code, item)
        for code, item in worst.items():
            groups.setdefault(code, []).append(item)
    return tuple(
        sorted(items, key=_distance)[(len(items) - 1) // 2]
        for items in groups.values()
        if 2 * len(items) >= len(shown)
    )


def limit_caution(where: str, reach: float | None) -> tuple[Caution, ...]:
    """Read either a directional limit bias or a cumulative omission reach."""
    from .inference.influence import REACH_CUT

    if reach is not None and math.isfinite(reach) and reach >= REACH_CUT:
        return (Caution("fit_setting", "limits_bind", reach, REACH_CUT, where),)
    return ()


REFIT: ContextVar[bool] = ContextVar("variance_refit", default=False)


@contextmanager
def variance_refit() -> Iterator[None]:
    """Skip descriptive counts for a draw used solely to measure variance."""
    token = REFIT.set(True)
    try:
        yield
    finally:
        REFIT.reset(token)
