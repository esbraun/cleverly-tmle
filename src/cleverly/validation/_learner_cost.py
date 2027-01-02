"""What the learner checks' refits cost, priced before the first check runs (X179-F1).

:func:`price_checks` prices each refitting check of a :func:`~cleverly.validation.
_learner_assessment.learner_assessment` call from the refit preview each engine defines beside
its ``refit`` (``_planned_refit``), on the estimator that check refits:

- ``overfit_gap``: the gap's own estimator, in the other fitting mode, once;
- ``drift``: the fit's estimator, counted at the check's upper bound; its refits train on a
  share of the rows, so the full-data price is a further upper bound;
- ``swaps``: each learner set, the baseline included, at the swaps' first seed, counted
  :data:`~cleverly.validation._learner_assessment.SWAP_SEEDS` times;
- ``subsample`` and ``reassignment``: the per-refit records
  :func:`~cleverly.validation.planned_refits` returns.

Only the default learner library's members carry a price, as in
:mod:`cleverly._cost_check`; a learner the user passes is counted but not priced. A preview
that raises, for any reason, leaves its set not priced and the check runs as before. When the
whole call's default-library fits take over :data:`cleverly._cost_check.LINE_HOURS` at best,
:func:`warn_if_long` raises one :class:`~cleverly.exceptions.CostWarning` before the first
check. The prices change no number.
"""

from __future__ import annotations

import inspect
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from .._planned_fits import PlannedFits, combined
from ..learners.crossfit import given_splits

__all__ = [
    "REFITTING_CHECKS",
    "CheckPrice",
    "call_record",
    "own_fits",
    "price_checks",
    "statement",
    "warn_if_long",
]

#: The checks that refit the fit, in the order the call runs them.
REFITTING_CHECKS: Final = ("overfit_gap", "drift", "swaps", "subsample", "reassignment")


@dataclass(frozen=True)
class CheckPrice:
    """The priced refits of one check.

    Parameters
    ----------
    name : str
        The check.
    parts : tuple of (PlannedFits, int)
        Each refit's record and how many times it runs.
    not_priced : tuple of str
        A sentence for each learner set whose refit could not be priced, and why.
    upper : bool
        Whether the count, or the price, is an upper bound (the drift).
    """

    name: str
    parts: tuple[tuple[PlannedFits, int], ...]
    not_priced: tuple[str, ...] = ()
    upper: bool = False

    @property
    def record(self) -> PlannedFits | None:
        """The check's refits as one record, or ``None`` when none is priced."""
        return combined(self.parts)


def _preview(estimator: Any, result: Any, random_state: int | None, **options: Any) -> Any:
    """The estimator's refit preview on the fit's rows, or a sentence on why there is none.

    Warnings, support records and the global random states are left as they were, and the
    preview's fits are marked nested, as :func:`cleverly._cost_check._plan_quietly` does.
    """
    from .._cost_check import marked
    from .._support import records_off
    from .._warnings import suppressed
    from .refute import _intermediate_option

    preview = getattr(estimator, "_planned_refit", None)
    if preview is None:
        return f"{type(estimator).__name__} has no preview of its refit"
    kwargs = {**_intermediate_option(result), "random_state": random_state, **options}
    parameters = inspect.signature(preview).parameters
    if not any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
        kwargs = {key: value for key, value in kwargs.items() if key in parameters}
    numpy_state = np.random.get_state()  # noqa: NPY002
    python_state = random.getstate()
    try:
        with suppressed(Warning), marked(), records_off():
            return preview(result.data, **kwargs)
    except Exception as error:  # a preview never stops the checks
        return f"{type(error).__name__}: {error}"
    finally:
        np.random.set_state(numpy_state)  # noqa: NPY002
        random.setstate(python_state)


def _priced(
    name: str, sets: Iterable[tuple[str, Any, int, int | None, Mapping[str, Any]]], result: Any
) -> CheckPrice:
    """Price each ``(label, estimator, times, seed, options)`` refit of one check."""
    parts: list[tuple[PlannedFits, int]] = []
    missing: list[str] = []
    for label, estimator, times, seed, options in sets:
        record = _preview(estimator, result, seed, **options)
        if isinstance(record, PlannedFits):
            parts.append((record, times))
        else:
            missing.append(f"{label} is not priced ({record}).")
    return CheckPrice(name=name, parts=tuple(parts), not_priced=tuple(missing))


def _repeat_options(result: Any) -> dict[str, Any]:
    repeats = getattr(result, "_repeats", None) or ()
    seeds = [item.seed for item in repeats]
    if (splits := given_splits(result)) is not None:
        # An in-sample draw has no seed.
        return {"frozen_folds": splits, "frozen_seeds": seeds}
    if seeds and all(seed is not None for seed in seeds):
        return {"frozen_seeds": seeds}
    return {}


def _gap_price(result: Any, seed: int) -> CheckPrice | None:
    from . import _learner_assessment as la
    from . import _learner_families as families
    from . import _learner_longitudinal as longitudinal

    if families.is_augmented_trial(result) and result.fit.form == "cv":
        return None
    if families.is_continuous_survival(result) and families.cs_gap_refusal(result) is not None:
        return None
    if longitudinal.is_longitudinal(result):
        estimator, other = longitudinal.gap_estimator(result)
        repeats = getattr(result, "_repeats", None) or ()
        options = (
            {"frozen_seeds": [repeats[0].seed]} if repeats and repeats[0].seed is not None else {}
        )
    else:
        estimator, other, options = la._point_gap_estimator(result)
    fit_seed = la._fit_seed(result)
    return _priced(
        "overfit_gap",
        [(f"The {other} refit", estimator, 1, seed if fit_seed is None else fit_seed, options)],
        result,
    )


def _drift_price(result: Any) -> CheckPrice | None:
    from . import _learner_assessment as la
    from . import _learner_families as families

    design = families.design_thinning(result.data)
    omitted = {} if design is None else families.design_preflight(design, la.DRIFT_SHARES)
    shares = [share for share in la.DRIFT_SHARES if share not in omitted]
    if not shares:
        return None
    fit_seed = la._fit_seed(result)
    times = len(shares) * la.DRIFT_MAX_DRAWS + (1 if fit_seed is None else 0)
    price = _priced(
        "drift",
        [
            (
                "The fit's refit",
                la._point_only_estimator(result),
                times,
                fit_seed,
                _repeat_options(result),
            )
        ],
        result,
    )
    return CheckPrice(price.name, price.parts, price.not_priced, upper=True)


def _swaps_price(result: Any, seed: int, alternatives: Mapping[str, Any] | None) -> CheckPrice:
    from . import _learner_assessment as la

    built = la._swap_sets(result, alternatives)
    if not built.chosen:
        return CheckPrice(name="swaps", parts=())
    first = la.swap_seeds(seed)[0]
    return _priced(
        "swaps",
        [
            (f"The {name} set", estimator, la.SWAP_SEEDS, first, {})
            for name, estimator in built.sets.items()
            if name not in built.refused
        ],
        result,
    )


def _refute_price(name: str, result: Any, request: Mapping[str, Any]) -> CheckPrice:
    from ._planned_refits import planned_refits

    try:
        plan = planned_refits(result, **request)
    except Exception as error:  # a preview never stops the checks
        return CheckPrice(name=name, parts=(), not_priced=(f"Not priced ({error}).",))
    parts = tuple((test.unit, test.refits) for test in plan.tests if test.unit is not None)
    missing = tuple(
        f"The {test.name} refits are not priced." for test in plan.tests if test.unit is None
    )
    return CheckPrice(name=name, parts=parts, not_priced=missing)


def price_checks(
    result: Any,
    names: Iterable[str],
    *,
    estimand: str,
    seeds: Mapping[str, int],
    alternatives: Mapping[str, Any] | None,
    n_replicates: int | None,
    reassignment: Any,
) -> dict[str, CheckPrice]:
    """Price the named refitting checks of one call, before any of them runs.

    Parameters
    ----------
    result : object
        The fit the checks read.
    names : iterable of str
        The refitting checks the call runs and does not refuse up front.
    estimand : str
        The alias the checks read.
    seeds : mapping of str to int
        Each check's seed, as the call draws it.
    alternatives : mapping or None
        The swaps' alternatives.
    n_replicates : int or None
        The reassignment check's draws.
    reassignment : object
        The reassignment law, or ``None``.

    Returns
    -------
    dict of str to CheckPrice
        By check; a check with nothing to price is left out.
    """
    from . import _learner_assessment as la

    found: dict[str, CheckPrice] = {}
    for name in names:
        try:
            price = _price_one(
                name, result, la, estimand, seeds, alternatives, n_replicates, reassignment
            )
        except Exception as error:  # building a set to price never stops the checks
            price = CheckPrice(name, (), (f"Not priced ({type(error).__name__}: {error}).",))
        if price is not None:
            found[name] = price
    return found


def _family_ladder(result: Any) -> bool:
    """Whether the fit's subsample check runs a family ladder of its own."""
    from . import _learner_families as families

    return bool(
        families.is_continuous_survival(result)
        or families.design_thinning(result.data) is not None
        or families.is_mediation(result)
        or families.is_blip(result)
        or families.is_augmented_trial(result)
    )


def _price_one(
    name: str,
    result: Any,
    la: Any,
    estimand: str,
    seeds: Mapping[str, int],
    alternatives: Mapping[str, Any] | None,
    n_replicates: int | None,
    reassignment: Any,
) -> CheckPrice | None:
    """One check's price; see :func:`price_checks`."""
    price: CheckPrice | None
    if name == "overfit_gap":
        price = _gap_price(result, seeds[name])
    elif name == "drift":
        price = _drift_price(result)
    elif name == "swaps":
        price = _swaps_price(result, seeds[name], alternatives)
    elif name == "subsample" and _family_ladder(result):
        # These families run their own ladder, not the refute() request priced here.
        price = CheckPrice(name, (), ("The ladder's refits are not priced.",))
    elif name == "subsample":
        price = _refute_price(name, result, la._subsample_request(result, estimand))
    elif name == "reassignment":
        from .refute import DEFAULT_OUTCOME_REPLICATES

        price = _refute_price(
            name,
            result,
            {
                "estimand": estimand,
                "tests": ("reassignment",),
                "reassignment": reassignment,
                "n_replicates": (
                    DEFAULT_OUTCOME_REPLICATES if n_replicates is None else int(n_replicates)
                ),
            },
        )
    else:
        price = None
    return price


def _cores(result: Any) -> tuple[Any, int]:
    from .._cost_check import fit_cores
    from . import _learner_assessment as la

    estimator = la._base_estimator(result)
    return estimator, fit_cores(estimator)


def own_fits(result: Any) -> int | None:
    """The learner fits of one refit of the fit as it stands, or ``None`` when not counted."""
    from . import _learner_assessment as la

    record = _preview(
        la._base_estimator(result), result, la._fit_seed(result), **_repeat_options(result)
    )
    return int(record.total_fits) if isinstance(record, PlannedFits) else None


def _library_fits(record: PlannedFits) -> int:
    """The record's default-library candidate fits, priced or not."""
    return sum(row.priced_fits + row.unpriced_fits for row in record.rows)


def statement(
    result: Any, record: PlannedFits | None, *, upper: bool = False, own: int | None = None
) -> tuple[str, dict[str, float]]:
    """The cost sentence of a record's default-library fits, and its numbers.

    Parameters
    ----------
    result : object
        The fit, read for its thread settings and cores.
    record : PlannedFits or None
        The priced refits.
    upper : bool
        Whether the record is an upper bound.
    own : int or None
        The learner fits of one refit of the fit, to set the count against.

    Returns
    -------
    tuple
        ``(text, values)``: the sentence (empty when no refit uses the default library) and
        ``default_library_fits``, with ``default_library_wall_hours`` (at best, at the
        estimate's point) and ``default_library_wall_hours_low`` (at best, at its low end)
        when the time is priced.
    """
    from .._cost_check import best_wall_hours
    from ..learners import _cost

    if record is None:
        return "", {}
    fits = _library_fits(record)
    if fits == 0:
        return "", {}
    bound = "up to about " if upper else ""
    values: dict[str, float] = {"default_library_fits": float(fits)}
    lead = f"Its refits make {bound}{fits:,} candidate fits of the default learner library"
    if own is not None:
        values["fit_learner_fits"] = float(own)
        lead += f", where one fit of yours makes {own:,} learner fits"
    lead += "."
    notes = " ".join(_cost.not_priced_notes(record))
    if record.default_core_hours is None:
        return f"{lead} Their time is not priced. {notes}", values
    if record.total_suppressed:
        return f"{lead} {_cost.suppressed_text(record)} {notes}", values
    estimator, cores = _cores(result)
    low = best_wall_hours(record, estimator, cores, end="low", serial=False)
    cpu, wall, _ = _cost.cost_lines(record, cores, low)
    values["default_library_wall_hours"] = best_wall_hours(record, estimator, cores, serial=False)
    values["default_library_wall_hours_low"] = low
    notes = " ".join((*_cost.extrapolation_notes(record), notes))
    point, cpu_low, cpu_high = record.default_core_hours
    values.update(
        {
            "default_library_core_hours": point,
            "default_library_core_hours_low": cpu_low,
            "default_library_core_hours_high": cpu_high,
            "cores": float(cores),
        }
    )
    return (
        f"{lead} The priced fits alone are estimated at {cpu}, a wall time of {wall} on {cores} "
        f"core{'s' if cores != 1 else ''}. {notes}"
    ), values


def call_record(prices: Mapping[str, CheckPrice]) -> PlannedFits | None:
    """Every priced check's refits as one record."""
    return combined([part for price in prices.values() for part in price.parts])


def warn_if_long(result: Any, prices: Mapping[str, CheckPrice]) -> None:
    """Warn once when the call's default-library fits take over the cost line at best."""
    from .. import _warnings
    from .._cost_check import LINE_HOURS, _user_stacklevel, best_wall_hours, may_use_default
    from ..exceptions import CostWarning

    record = call_record(prices)
    if record is None or record.default_core_hours is None or record.total_suppressed:
        return
    estimator, cores = _cores(result)
    if best_wall_hours(record, estimator, cores, serial=False) <= LINE_HOURS:
        return
    text, _ = statement(result, record)
    text = text.replace("Its refits make", "make", 1)
    checks = ", ".join(
        name
        for name, price in prices.items()
        if price.record is not None and _library_fits(price.record) > 0
    )
    without = "swaps" if "swaps" in prices else next(iter(prices))
    if may_use_default(estimator) and "drift" in prices:
        without += "' or 'drift"
    _warnings.warn(
        f"The learner checks ({checks}) {text} Cheaper options: alternatives= with one learner "
        "of a family your fit does not use, in place of the default library; checks= without "
        f"'{without}'; plan_only=True states each check's cost without fitting.",
        CostWarning,
        stacklevel=_user_stacklevel(),
        record=False,
    )
