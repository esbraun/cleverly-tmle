"""Internal annotations for intervals. Rendering is separate from fitting."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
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

    def __post_init__(self) -> None:
        if self.level_outcome is not None:
            object.__setattr__(self, "level_outcome", tuple(self.level_outcome))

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


def arm_name(label: object) -> str:
    """Name the supplied level without rounding numeric labels or coercing booleans."""
    if isinstance(label, float) and label.is_integer():
        label = int(label)
    return f"arm {label}"


_RECORDED: Final = "observed outcome"


def _public(text: str) -> str:
    if text.startswith(("arm ", "plan ", "exposure ", "trial arm ")):
        return text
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


def _event_share(c: Caution) -> bool:
    return c.code == "few_events" and c.line is not None and c.line < 1


def _advice(c: Caution) -> str:
    if _event_share(c):
        return ""
    if c.code == "few_rows" and ("smaller arm" in c.where or c.where.endswith(" arm")):
        return "More rows in the smaller arm would help."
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
    if c.code == "poor_overlap" and c.where == _RECORDED:
        return "Compare with an estimate for the people whose outcome is often recorded."
    if c.where == "Benjamini-Hochberg":
        return "Treat them as exploratory."
    return CODES[c.code][2]


def _description(c: Caution, place: str) -> str:
    where, count, line = _public(c.where), c.count, c.line
    below = f" (this note appears below {line:g})" if line is not None else ""
    if count is None and line is not None:
        return f"the {_SUBJECT[c.code]} could not be checked."
    if c.level_outcome is not None:
        value, units = c.level_outcome
        who = "Everybody" if value else "Nobody"
        group = {"visit 1, level 1": "treated", "visit 1, level 0": "untreated"}.get(
            where, f"counted for {where}"
        )
        return (
            f"{who} among the {units} {group} had the outcome. The interval "
            "allows for that, and it can still be too narrow."
        )
    if c.code == "few_rows" and count is not None:
        if where == "policy contrast" and count == 0:
            return f"no rows distinguish the policies{below}."
        if where.endswith("fold bias"):
            return f"the fold bias could reach {count:.2g} standard errors."
        if where.endswith("fold split"):
            return "the folds contribute very unevenly."
        if line is not None and line < 1:
            return (
                f"few rows carry the variance, so the variance itself could be off by about "
                f"{count:.0%} (this note appears above {line:.0%})."
            )
        number = "fewer than 1" if count < 1 else f"about {count:,.0f}"
        if place:
            verb = "have" if place.startswith("the followers") else "has"
            return f"{place} {verb} {number} effective rows{below}."
        return f"{number} effective rows decide this estimate{below}."
    if c.code == "few_clusters" and count is not None:
        if where == "training clusters":
            return f"as few as {count:,.0f} clusters were left to fit the models in one fold."
        if where == "design degrees of freedom":
            return f"the design has {count:g} degrees of freedom."
        cluster_units = (
            "effective sampling units" if where == "effective PSUs" else "effective clusters"
        )
        return f"about {count:,.0f} {cluster_units} decide this estimate{below}."
    if c.code == "few_events" and count is not None:
        if line is not None and line < 1:
            if count < line:
                return (
                    f"only {count:.0%} of the observed events happened by this time. "
                    "In the study, intervals this early could be too narrow "
                    f"(this note appears below {line:.0%})."
                )
            return (
                f"{count:.0%} of the observed events happened by this time, so few people "
                f"are left under observation (this note appears above {line:.0%})."
            )
        if c.where in ("hidden variance", "unseen outcomes", "boundary node"):
            return "some groups had no variation in the outcome."
        unit = "non-events" if c.non_events else "events"
        if count == 1:
            unit = unit[:-1]
        return f"{place or 'this group'} has {count:,.0f} {unit}{below}."
    if c.code == "poor_overlap":
        plan = place.startswith("plan ") or place == "the learned rule"
        place, _, group = place.partition(" among the people of ")
        action = f"follow {place}" if plan else f"get {place or 'the treatment'}"
        whose = f"people of {group}" if group else "people"
        repeat = "follow it" if plan else "get it"
        if place == _RECORDED:
            action, repeat = "have a recorded outcome", "have one"
        if line == 1:
            target = f"the people of {group}" if group else "the target population"
            people = "a group of people" if c.share is None else f"{c.share:.1%} of {target}"
            return (
                f"{people} were so unlikely to {action} that only one person is "
                f"expected to {repeat} among them. If the effect differs there, this "
                "interval can miss."
            )
        if count is not None:
            verb = "is" if count >= 1 and round(count) == 1 else "are"
            number = "fewer than 1" if count < 1 else f"only about {count:,.0f}"
            return (
                "about half of the uncertainty of this estimate comes from "
                f"{whose} so unlikely to {action} that {number} of "
                f"them {verb} expected to {repeat}."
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
        ) or where.startswith("plan "):
            subject = "the limits over follow-up"
        elif place == _RECORDED:
            subject = "the limits on the chances of a recorded outcome"
        elif place:
            subject += f" for {place}"
        return f"{subject} could shift this estimate by up to about {count:.2g} standard errors."
    if c.code == "not_solved":
        if (
            where == "incomplete inputs"
            or "bootstrap" in where
            or "refit" in where
            or "draw" in where
        ):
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
    if c.level_outcome is not None or _event_share(c):
        return ""
    if c.where in ("hidden variance", "unseen outcomes", "boundary node"):
        return "The interval can be too narrow."
    if c.code == "poor_overlap":
        return "" if c.line == 1 else "The interval can miss."
    return {
        "few_events": "With so few, the interval can be too narrow.",
        "few_clusters": "With so few, the interval can be too narrow.",
        "few_rows": "Its interval can be too narrow.",
        "not_solved": "The interval can miss.",
    }.get(c.code, "")


def _place(c: Caution, name: str) -> str:
    if c.where == name or c.where in (
        "stored omission reach",
        "limits over follow-up",
        "hidden variance",
        "unseen outcomes",
        "boundary node",
    ):
        return ""
    # A stratum's estimate carries the finding of its coefficient.
    if "[" in c.where and name.startswith(c.where + "["):
        return ""
    if c.where.endswith(" arm"):
        return "the smaller arm"
    if c.where.endswith(" leverage"):
        return "the treatment group"
    return _public(c.where).replace(", on the rows of ", " on the rows of ")


def _phrase(c: Caution, place: str) -> str:
    return " ".join(filter(None, (_description(c, place), _consequence(c))))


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
    if "mediator ratio" not in text and "for a score" not in text:
        if text.startswith("poor_overlap and limits_bind not checked"):
            return "Overlap and the effect of the limits could not be checked."
        if text.startswith("poor_overlap not checked in full"):
            return "Overlap could not be checked in full."
        if text.startswith("poor_overlap not checked"):
            return "Overlap could not be checked."
    if text.startswith("No outcome bounds were declared."):
        return "No outcome bounds were declared. Unseen extreme values can make the interval miss."
    text = _public(text)
    for code, subject in _SUBJECT.items():
        text = text.replace(code, "the " + subject)
    text = text.replace(" not checked", " could not be checked").replace(" measured ", " had ")
    return "The" + text[3:] if text.startswith("the ") else text


def export(item: object, prefix: str = "", *, source: str = "") -> dict[str, list]:
    """Keep the exact readings in input order, with distinct codes in vocabulary order."""
    records = []
    for value in () if item is None else getattr(item, source + "cautions"):
        records.append(
            {
                "code": value.code,
                "count": value.count,
                "line": value.line,
                "where": _public(value.where),
                "non_events": value.non_events,
                "level_outcome": value.level_outcome,
                "share": value.share,
            }
        )
    present = {r["code"] for r in records}
    return {
        prefix + "cautions": [code for code in CODES if code in present],
        prefix + "caution_counts": records,
        prefix + "assumptions": list(
            dict.fromkeys(
                _assumption(t)
                for t in (() if item is None else getattr(item, source + "assumptions"))
            )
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


def _rows(items: Mapping | Iterable[tuple[str, Annotated]]) -> dict[str, Annotated]:
    pairs = list(items.items() if isinstance(items, Mapping) else items)
    counts = Counter(name for name, _ in pairs)
    seen: Counter[str] = Counter()
    rows = {}
    for name, value in pairs:
        if not hasattr(value, "cautions") or not hasattr(value, "assumptions"):
            raise TypeError(f"{name} must provide cautions and assumptions")
        key = name
        if counts[name] > 1:
            while key in counts or key in rows:
                seen[name] += 1
                key = f"{name} ({seen[name]})"
        if getattr(value, "supplies_inference", True):
            rows[key] = value
    return rows


def _kind(c: Caution) -> tuple:
    """Group measurements that have the same unit, direction and consequence."""
    detail = ""
    if c.code in ("experimental", "not_solved"):
        detail = _description(c, "")
    elif c.code == "few_clusters" and c.where in (
        "effective PSUs",
        "training clusters",
        "design degrees of freedom",
    ):
        detail = c.where
    elif c.code == "few_events":
        if c.where in ("hidden variance", "unseen outcomes", "boundary node"):
            detail = "constant"
        elif _event_share(c):
            detail = "early" if (c.count or 0) < (c.line or 0) else "late"
    elif c.code == "few_rows" and c.line is not None and c.line < 1:
        detail = next((s for s in ("fold split", "fold bias") if c.where.endswith(s)), "variance")
    elif c.code == "poor_overlap" and c.where == _RECORDED:
        detail = c.where
    elif c.code == "limits_bind":
        detail = (
            "share"
            if c.where.endswith(" cap") or c.where in ("visit bound", "weight floor")
            else "shift"
        )
    return (
        c.code,
        detail,
        c.line if c.code.startswith("few_") or c.code == "poor_overlap" else None,
        c.non_events,
        (c.where, c.level_outcome) if c.level_outcome else None,
    )


def _severity(c: Caution) -> float:
    low = (
        c.code == "few_clusters"
        or (c.code == "poor_overlap" and c.line == 12)
        or (c.code == "few_rows" and (c.line or 0) >= 1)
        or (c.code == "few_events" and (not _event_share(c) or (c.count or 0) < (c.line or 0)))
    )
    return (c.count or 0) * (1 if low else -1)


def lines(
    items: Mapping | Iterable[tuple[str, Annotated]],
    result: object = None,
    *,
    omit: tuple[str, ...] = (),
    above: Iterable[Annotated] = (),
    target: str = "",
) -> list[str]:
    """Group identical messages and keep the worst reading for each place in print only."""
    items = _rows(items)
    shown = [e for e in above if getattr(e, "supplies_inference", True)]
    previous = {c for e in shown for c in e.cautions}
    omit = (*omit, *notes(shown))
    shared = False
    width_warnings: dict[str, list[str]] = {}
    groups: dict[tuple, dict[str, list[Caution]]] = {}
    assumptions: dict[str, list[str]] = {}
    for name, item in items.items():
        for c in item.cautions:
            if c in previous:
                shared = True
                continue
            if c.count is None and c.line is not None:
                assumptions.setdefault(_description(c, ""), []).append(name)
                continue
            if result is not None and c.code == "same_rows":
                from ._design_width import states_unread_width, states_wide_design

                reason = getattr(getattr(item, "support", None), "reason", "")
                if states_wide_design(reason):
                    width_warnings.setdefault("too many columns", []).append(name)
                    continue
                if states_unread_width(reason):
                    width_warnings.setdefault("columns that could not be counted", []).append(name)
                    continue
            key = _kind(c)
            groups.setdefault(key, {}).setdefault(name, []).append(c)
        for note in item.assumptions:
            if note not in omit:
                message = (
                    "The effect of the limits could not be checked."
                    if note.startswith("limits_bind not checked for ")
                    else _assumption(note)
                )
                assumptions.setdefault(message, []).append(name)
    output = [f"The cautions above apply to the {target} too."] if shared and target else []
    intervals = {k for k, e in items.items() if getattr(e, "supplies_inference", True)}
    for warning, owners in width_warnings.items():
        every = len(intervals) > 1 and intervals <= set(owners)
        label = "all intervals" if every else _names(list(dict.fromkeys(owners)))
        output.append(f"{label}: see the warning about {warning}.")
    call = ""
    for by_name in groups.values():
        rows = [(name, c) for name, records in by_name.items() for c in records]
        name, c = min(rows, key=lambda pair: _severity(pair[1]))
        names = list(by_name)
        code, advice, consequence = c.code, _advice(c), _consequence(c)
        place = _place(c, name)
        phrase = _description(c, place)
        # The largest shift in standard errors need not have the largest share.
        if (
            code == "poor_overlap"
            and c.line == 1
            and len(names) > 1
            and any(c not in records for records in by_name.values())
        ):
            phrase = f"for {name}, {phrase}"
        if code == "limits_bind" and _kind(c)[1] == "shift":
            # A limit over follow-up and an arm probability limit have different subjects.
            subjects: dict[str, str] = {}
            for owner, v in sorted(rows, key=lambda pair: _severity(pair[1])):
                description = _description(v, _place(v, owner))
                subjects.setdefault(description.split(" could shift")[0], description)
            phrase = " ".join(list(subjects.values())[:3])
            if len(subjects) > 3:
                phrase += f" The limits also affected {len(subjects) - 3} more places."
        several = len({item.count for _, item in rows}) > 1
        if several and code in ("few_rows", "few_clusters") and (c.line or 0) >= 1:
            phrase = phrase.replace("about ", "as few as ", 1)
        if len(names) > 1:
            phrase = phrase.replace("this estimate", "these estimates")
        if several and code == "few_events" and not _event_share(c) and c.level_outcome is None:
            phrase = phrase.replace(" has ", " has as few as ", 1)
        if c.where.startswith("plan ") and code in ("few_events", "poor_overlap", "limits_bind"):
            plans = list(
                dict.fromkeys(
                    item.where.rsplit(" up to visit ", 1)[0]
                    if code == "poor_overlap"
                    else item.where
                    for _, item in rows
                    if item.where.startswith("plan ")
                )
            )
            # A figure's rows start with the method, which a plan's name would drop.
            if plans and len(by_name) > 1 and not any(": " in owner for owner in by_name):
                names = plans
        plural = len(by_name) > 1
        if len(names) > 1 and sum(map(len, names[:3])) > 72:
            names = [f"{name if name in names else names[0]} and {len(names) - 1} more"]
        if plural:
            for one, many in (
                ("Its interval", "Their intervals"),
                ("The interval can", "The intervals can"),
                ("the interval can", "the intervals can"),
            ):
                consequence = consequence.replace(one, many)
        text = " ".join(filter(None, (_names(names) + ":", phrase, consequence, advice)))
        if result is not None and not call and code in _CALLS:
            from .validation.interval_check import interval_check_call, interval_check_refusal

            for name in by_name:
                if interval_check_refusal(result, name) is None:
                    call = interval_check_call(result, name)
                    break
        output.append(text)
    if assumptions:
        parts = []
        for message, owners in assumptions.items():
            owners = list(dict.fromkeys(owners))
            label = (
                _names(owners)
                if len(owners) == 1 or sum(map(len, owners[:3])) < 75
                else f"{owners[0]} and {len(owners) - 1} more"
            )
            parts.append(message if len(owners) == len(items) else f"{label}: {message}")
        output.append("Assumptions: " + " ".join(parts))
    if call:
        output.append(f"To test an interval on data like yours, run {call}.")
    return output


def display_notes(
    items: Mapping | Iterable[tuple[str, Annotated]],
    result: object = None,
    *,
    mark: bool = False,
    code: str = "interval_assumptions",
    omit: tuple[str, ...] = (),
    above: Iterable[Annotated] = (),
    target: str = "",
) -> list:
    """Attach the key to the table whose intervals carry marks."""
    from ._summary import note

    texts = lines(items, result, omit=omit, above=above, target=target)
    if mark and texts and not texts[0].startswith("The cautions above"):
        texts.insert(
            0,
            "† Read the caution for these adjusted p-values."
            if target == "adjusted p-values"
            else "† Read the caution for this interval.",
        )
    return [note(code, "\n".join(texts))] if texts else []


DR_ESTIMATED: Final = (
    "The interval needs both the outcome model and the treatment, missingness or censoring "
    "model to be close to right."
)
DR_KNOWN: Final = "With all mechanisms known, the outcome model can be wrong."
