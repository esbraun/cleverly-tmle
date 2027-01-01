"""Internal annotations for intervals. Rendering is separate from fitting."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final, Literal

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
    """

    name: Name
    code: str
    count: float | None
    line: float | None
    where: str
    share: float | None = None

    def sentence(self) -> str:
        """Describe the measurement and its consequence.

        Returns
        -------
        str
            Explanation for this place.
        """
        if self.count is None and self.line is not None:
            return f"{self.where} could not be checked."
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


def _distance(item: Caution) -> float:
    """Order readings from furthest past their line to least severe."""
    if item.line is None or item.count is None:
        return float("inf")
    if item.code == "limits_bind" or (item.code == "poor_overlap" and item.line == 1):
        return item.line / item.count if item.count else float("inf")
    return item.count / item.line if item.line else 0.0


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
