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
        "a few observations carry most of the variance. The interval can be too narrow.",
        "Use CoverageStudy to examine rare large outcomes.",
    ),
    "same_rows": (
        "fit_setting",
        "the models were fitted and evaluated on the same rows. The interval can be too narrow.",
        "Try cross-fitting.",
    ),
    "limits_bind": (
        "fit_setting",
        "Limits on weights or chances can shift the estimate beyond its interval.",
        "Compare estimates across limits.",
    ),
    "fixed_weights": (
        "fit_setting",
        "the interval treats the estimated weights as known, so it can be too narrow or too wide.",
        "Use CoverageStudy to examine the effect of estimating weights.",
    ),
    "not_solved": (
        "not_solved",
        "The interval can miss because the calculation was incomplete.",
        "Check this step before you use the interval.",
    ),
    "experimental": (
        "experimental",
        "The theory does not establish the stated error rate here.",
        "Treat its uncertainty as exploratory.",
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
    non_events : bool
        Whether the rarer outcome is a non-event.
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

    non_events: bool = False

    def sentence(self) -> str:
        """Describe the measurement and its consequence.

        Returns
        -------
        str
            Explanation for this place.
        """
        return _phrase(self, _public(self.where))

    def advice(self) -> str:
        """Suggest one response to the finding.

        Returns
        -------
        str
            Advice independent of the availability of a fitted-data check.
        """
        return _advice(self)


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


def _public(text: str) -> str:
    return (
        text.replace(
            "an arm its clever covariate divides by, weighted by w / g",
            "a treatment group after weighting",
        )
        .replace("stored omission reach", "limits over follow-up")
        .replace("hidden variance", "unseen outcomes")
    )


def _rows_place(where: str) -> str:
    if any(word in where for word in ("dose", "window", "bandwidth")):
        return "window"
    if any(word in where for word in ("plan", "regimen", "follow", "history", "always", "never")):
        return "plan"
    if any(word in where for word in ("arm ", "level ", "exposure ", " arm")):
        return "arm"
    return "estimate"


def _advice(c: Caution) -> str:
    if c.code == "few_rows":
        return {
            "arm": (
                "Merge rare levels or choose a population with more of them, if "
                "that answers your question."
            ),
            "window": "Try a wider window.",
            "plan": "Compare with a plan that more people follow.",
            "estimate": "Compare with an estimate that more rows decide.",
        }[_rows_place(c.where)]
    if c.where == "Benjamini-Hochberg":
        return "Treat them as exploratory."
    return CODES[c.code][2]


def _description(c: Caution, place: str, n: int | None = None) -> str:
    where, count, line = _public(c.where), c.count, c.line
    below = f" (this note appears below {line:g})" if line is not None else ""
    if count is None and line is not None:
        return f"the {_SUBJECT[c.code]} could not be checked."
    if c.level_outcome is not None:
        value, units = c.level_outcome
        who = "Everybody" if value else "Nobody"
        group = {"visit 1, level 1": "treated", "visit 1, level 0": "untreated"}.get(
            where, f"at {where}"
        )
        return (
            f"{who} among the {units} {group} had the outcome. The interval "
            "allows for that, and it can still be too narrow."
        )
    if c.code == "few_rows" and count is not None:
        if where.endswith("fold bias"):
            return f"the fold bias could reach {count:.2g} standard errors."
        if where.endswith("fold split"):
            return "the folds contribute very unevenly."
        if line is not None and line < 1:
            return f"the relative standard deviation of the variance is {count:.1%}."
        if place:
            return f"{place} has about {count:,.0f} effective rows{below}."
        return f"about {count:,.0f} effective rows decide this estimate{below}."
    if c.code == "few_clusters" and count is not None:
        if where == "design degrees of freedom":
            return f"the design has {count:g} degrees of freedom."
        cluster_units = (
            "effective sampling units" if where == "effective PSUs" else "effective clusters"
        )
        return f"about {count:,.0f} {cluster_units} decide this estimate{below}."
    if c.code == "few_events" and count is not None:
        if line is not None and line < 1:
            return f"the event share at this time is {count:.1%}."
        if where in ("hidden variance", "boundary node"):
            return "some groups had no variation in the outcome."
        unit = "non-events" if c.non_events else "events"
        if count == 1:
            unit = unit[:-1]
        return f"{place or 'this group'} has {count:,.0f} {unit}{below}."
    if c.code == "poor_overlap":
        arm = place or "the treatment"
        if line == 1:
            people = (
                "a group of people"
                if c.share is None
                else f"{c.share:.1%} of the target population"
            )
            if n and c.share is not None:
                people = f"About {n * c.share:,.0f} people ({c.share:.1%})"
            return (
                f"{people} were so unlikely to get {arm} that only one person is "
                "expected to get it among them. If the effect differs there, this "
                "interval can miss."
            )
        if count is not None:
            prefix = f"{place}: " if place else ""
            return (
                f"{prefix}about half of the uncertainty of this estimate comes from "
                f"people so unlikely to get {arm} that only about {count:,.0f} of "
                "them are expected to get it."
            )
    if c.code == "limits_bind" and count is not None:
        if where.endswith(" cap") or where in ("visit bound", "weight floor"):
            return f"the limits over follow-up affected {count:.1%} of the observations."
        subject = "the limits on the treatment chances"
        if "weight" in where:
            subject = "the limits on weights"
        elif (
            "follow-up" in where
            or "regimen" in where
            or "visit" in where
            or where in ("always", "never")
        ):
            subject = "the limits over follow-up"
        elif place:
            subject += f" for {place}"
        return f"{subject} could shift this estimate by up to about {count:.2g} standard errors."
    if c.code == "not_solved":
        if "bootstrap" in where or "refit" in where or "draw" in where:
            return "the bootstrap did not finish every refit."
        if where == "quadrature":
            return "the numerical integration did not settle."
        if where == "extrapolated jumps":
            return "the fitted hazards required a bound on extrapolated jumps."
        if where == "separation":
            return "the targeting step had no finite solution."
        return "the targeting step did not finish."
    if c.code == "experimental":
        if where == "Benjamini-Hochberg":
            return (
                "The theory does not establish the false discovery rate of these adjusted p-values."
            )
        target = {
            "learned rule": "the value of a learned rule",
            "working model": "the working-model projection",
            "cross-fitted bootstrap": "the cross-fitted bootstrap",
            "continuous-time bootstrap": "the continuous-time bootstrap",
        }.get(where, where)
        return f"the theory does not establish the error rate of this interval for {target}."
    return CODES[c.code][1]


def _consequence(c: Caution) -> str:
    if c.level_outcome is not None:
        return ""
    if c.code == "poor_overlap":
        return "" if c.line == 1 else "The interval can miss."
    return {
        "few_events": "With so few, the interval can be too narrow.",
        "few_clusters": "With so few, the interval can be too narrow.",
        "few_rows": "Its interval can be too narrow.",
        "not_solved": "The interval can miss.",
    }.get(c.code, "")


def _place(c: Caution, name: str) -> str:
    if c.where == name or c.where in ("stored omission reach", "hidden variance", "boundary node"):
        return ""
    if c.where.endswith(" arm"):
        return "the smaller arm"
    if c.where.endswith(" leverage"):
        return "the treatment group"
    return _public(c.where)


def _phrase(c: Caution, place: str, n: int | None = None) -> str:
    return " ".join(filter(None, (_description(c, place, n), _consequence(c))))


_SUBJECT: Final = {
    "few_rows": "number of effective rows",
    "few_clusters": "number of effective clusters",
    "few_events": "number of events and non-events",
    "limits_bind": "effect of the limits",
    "poor_overlap": "overlap between treatment groups",
    "heavy_tail": "concentration of the variance",
    "same_rows": "use of the same rows",
    "fixed_weights": "uncertainty in the weights",
    "not_solved": "targeting step",
    "experimental": "theory of this interval",
}


def _assumption(text: str) -> str:
    if text.startswith("No outcome bounds were declared."):
        return "No outcome bounds were declared. Unseen extreme values can make the interval miss."
    text = _public(text)
    for code, subject in _SUBJECT.items():
        text = text.replace(code, "the " + subject)
    return text.replace(" not checked", " could not be checked").replace(" measured ", " had ")


def export(item: object, prefix: str = "", *, source: str = "") -> dict[str, list]:
    """Keep the exact readings in input order, with distinct codes in vocabulary order."""
    records = []
    for value in getattr(item, source + "cautions", ()):
        records.append(
            {
                "code": value.code,
                "count": value.count,
                "line": value.line,
                "where": _public(value.where),
                "share": value.share,
            }
        )
    present = {r["code"] for r in records}
    return {
        prefix + "cautions": [code for code in CODES if code in present],
        prefix + "caution_counts": records,
        prefix + "assumptions": list(
            dict.fromkeys(_assumption(t) for t in getattr(item, source + "assumptions", ()))
        ),
    }


def columns(items: Iterable[object], prefix: str = "", *, source: str = "") -> dict[str, list]:
    """Collect all three fields even on an empty table."""
    rows = [export(item, prefix, source=source) for item in items]
    return {
        prefix + k: [row[prefix + k] for row in rows]
        for k in ("cautions", "caution_counts", "assumptions")
    }


def _names(names: list[str]) -> str:
    suffix = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return ", ".join(names[:3]) + suffix


_CALLS: Final = {"few_rows", "few_events", "poor_overlap", "same_rows", "limits_bind", "not_solved"}


def lines(items: dict, result: object = None, *, omit: tuple[str, ...] = ()) -> list[str]:
    """Group identical messages and keep the worst reading for each place in print only."""
    groups: dict[tuple, dict[str, list[Caution]]] = {}
    assumptions: dict[str, list[str]] = {}
    for name, item in items.items():
        for c in getattr(item, "cautions", ()):
            if c.count is None and c.line is not None:
                assumptions.setdefault(_description(c, ""), []).append(name)
                continue
            key = (c.code, _advice(c), _consequence(c), c.level_outcome is not None)
            groups.setdefault(key, {}).setdefault(name, []).append(c)
        for note in getattr(item, "assumptions", ()):
            if note not in omit:
                assumptions.setdefault(_assumption(note), []).append(name)
    output = []
    called = set()
    for (code, advice, consequence, _), by_name in groups.items():
        worst: dict[tuple, tuple[str, Caution]] = {}
        for name, records in by_name.items():
            for c in records:
                place = _place(c, name)
                place_key = (place, c.line, c.non_events, c.level_outcome and c.level_outcome[0])
                if place_key not in worst or _distance(c) < _distance(worst[place_key][1]):
                    worst[place_key] = (name, c)
        names = list(by_name)
        phrases = []
        for name, c in worst.values():
            phrase = _description(c, _place(c, name), getattr(items[name], "n", None))
            if len(names) > 1:
                phrase = phrase.replace("this estimate", "these estimates")
                if (
                    len(worst) == 1
                    and len(by_name) > 1
                    and len({v.count for vs in by_name.values() for v in vs}) > 1
                ):
                    phrase = (
                        phrase.replace("about ", "as few as ", 1)
                        if code in ("few_rows", "few_clusters") and phrase.startswith("about ")
                        else phrase
                    )
            phrases.append(phrase)
        if len(names) > 1:
            consequence = consequence.replace("Its interval", "Their intervals").replace(
                "the interval can", "the intervals can"
            )
        text = " ".join(
            filter(None, (_names(names) + ":", *dict.fromkeys(phrases), consequence, advice))
        )
        if result is not None and code in _CALLS:
            from .validation.interval_check import interval_check_call, interval_check_refusal

            for name in names:
                if name not in called and interval_check_refusal(result, name) is None:
                    text += " " + interval_check_call(result, name)
                    called.add(name)
                    break
        output.append(text)
    if assumptions:
        parts = []
        for message, owners in assumptions.items():
            owners = list(dict.fromkeys(owners))
            parts.append(message if len(owners) == len(items) else f"{_names(owners)}: {message}")
        output.append("Assumptions: " + " ".join(parts))
    return output


def display_notes(
    items: dict,
    result: object = None,
    *,
    mark: bool = False,
    code: str = "interval_assumptions",
    omit: tuple[str, ...] = (),
) -> list:
    """Attach the key to the table whose intervals carry marks."""
    from ._summary import note

    texts = lines(items, result, omit=omit)
    if mark:
        texts.insert(0, "† Read the caution for this interval.")
    return [note(code, "\n".join(texts))] if texts else []


DR_ESTIMATED: Final = (
    "The interval needs both the outcome model and the treatment, missingness or censoring "
    "model to be close to right."
)
DR_KNOWN: Final = "With all mechanisms known, the outcome model can be wrong."
