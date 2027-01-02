"""How the assessment surface reads a ``riesz_tmle`` fit (plan 6.2).

A point Riesz fit is a :class:`~cleverly.riesz.RieszResult`, in the ``point`` assessment
family; a regimen fit is a :class:`~cleverly.LongitudinalResult` whose fits are
:class:`~cleverly.riesz.longitudinal.RieszRegimenFit`, in the ``longitudinal`` family. Both
declare ``riesz_tmle`` beside their family's other methods, and the operations they share read
the same stored arrays or call ``refit()``. The functions here name what differs: each returns
the record an operation raises on a Riesz fit, or ``None`` where the family's own rules answer.

What the records say, by strategy:

======================  ===================================  ================================
operation               analytic                             direct
======================  ===================================  ================================
truncation curve        R2: the bound sweep is not built     no mechanism bound to vary
support, positivity,    the shipped report                   no propensity; read the
overlap                                                      representer report
MNAR tilt               R2: the adapter is not built         no missingness model
marginal bounds         R2: the adapter is not built         no propensity
simulated confounding   R2                                   R2
plug-in ``nu^2``        the shipped rule                     no mechanism
======================  ===================================  ================================
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._refusal import Refusal, RefusalReason
from ..exceptions import CapabilityError
from ..fluctuation.submodel import Submodel
from ._refusals import (
    ANALYTIC_MARGINAL,
    ANALYTIC_TILT,
    ANALYTIC_TRUNCATION,
    DIRECT_MARGINAL,
    DIRECT_NO_BOUND,
    DIRECT_NO_PROPENSITY,
    DIRECT_PLUGIN_NU2,
    DIRECT_REGIMEN_BALANCE,
    DIRECT_TILT,
    SIMULATED,
)

__all__ = [
    "dictionary_columns",
    "direct_submodel",
    "is_riesz",
    "marginal_refusal",
    "plugin_nu2_refusal",
    "propensity_refusal",
    "refuse_propensity",
    "regimen_balance_refusal",
    "simulated_refusal",
    "strategy",
    "tilt_refusal",
    "truncation_refusal",
]


def is_riesz(result: Any) -> bool:
    """Whether ``result`` was fitted with ``method="riesz_tmle"``.

    Parameters
    ----------
    result : object
        A fitted result.

    Returns
    -------
    bool
        ``True`` for a point or regimen Riesz fit.
    """
    return getattr(result, "fitted_method", None) == "riesz_tmle"


def strategy(result: Any) -> str | None:
    """The representer strategy of a Riesz fit, or ``None`` for another fit.

    Parameters
    ----------
    result : object
        A fitted result.

    Returns
    -------
    str or None
        ``"analytic"``, ``"direct"`` or ``"provided"``.
    """
    if not is_riesz(result):
        return None
    declared = getattr(result, "strategy", None)
    if isinstance(declared, str):
        return declared
    for repeat in getattr(result, "_repeats", ()) or ():
        for fit in (getattr(repeat, "fits", None) or {}).values():
            found = getattr(fit, "strategy", None)
            if isinstance(found, str):
                return found
    return None


def _learned(result: Any) -> bool:
    """Whether the fit's representer was learned or supplied rather than built from a mechanism."""
    return strategy(result) in ("direct", "provided")


def truncation_refusal(result: Any) -> Refusal | None:
    """The truncation-curve record of a Riesz fit, or ``None`` for another fit.

    Parameters
    ----------
    result : object
        A fitted result.

    Returns
    -------
    Refusal or None
        ``DIRECT_NO_BOUND`` for a learned representer, ``ANALYTIC_TRUNCATION`` otherwise.
    """
    if not is_riesz(result):
        return None
    return DIRECT_NO_BOUND if _learned(result) else ANALYTIC_TRUNCATION


def propensity_refusal(result: Any) -> Refusal | None:
    """The record of a report or plot that reads a propensity, on a learned representer.

    Parameters
    ----------
    result : object
        A fitted result.

    Returns
    -------
    Refusal or None
        ``DIRECT_NO_PROPENSITY`` for a direct or provided Riesz fit, ``None`` otherwise.
    """
    return DIRECT_NO_PROPENSITY if is_riesz(result) and _learned(result) else None


def refuse_propensity(result: Any) -> None:
    """Raise :data:`DIRECT_NO_PROPENSITY` on a fit whose representer was learned or supplied.

    Every reader of a fitted treatment, censoring or cumulative mechanism calls it first, so
    a direct fit never reads the placeholder mechanism of its shipped record.

    Parameters
    ----------
    result : object
        A fitted result.

    Raises
    ------
    CapabilityError
        On a direct or provided Riesz fit.
    """
    refusal = propensity_refusal(result)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)


def regimen_balance_refusal(result: Any) -> Refusal | None:
    """The record of the balance over time of a direct regimen fit, or ``None``.

    Parameters
    ----------
    result : object
        A fitted result.

    Returns
    -------
    Refusal or None
        ``DIRECT_REGIMEN_BALANCE`` on a direct regimen fit; a point fit's balance reads its
        representer.
    """
    if not is_riesz(result) or not _learned(result) or getattr(result, "stacks", None):
        return None
    return DIRECT_REGIMEN_BALANCE


def tilt_refusal(result: Any) -> Refusal | None:
    """The MNAR-tilt record of a Riesz fit, or ``None`` for another fit.

    Parameters
    ----------
    result : object
        A fitted result.

    Returns
    -------
    Refusal or None
        ``DIRECT_TILT`` or ``ANALYTIC_TILT``.
    """
    if not is_riesz(result):
        return None
    return DIRECT_TILT if _learned(result) else ANALYTIC_TILT


def marginal_refusal(result: Any) -> Refusal | None:
    """The marginal-bounds record of a Riesz fit, or ``None`` for another fit.

    Parameters
    ----------
    result : object
        A fitted result.

    Returns
    -------
    Refusal or None
        ``DIRECT_MARGINAL`` or ``ANALYTIC_MARGINAL``.
    """
    if not is_riesz(result):
        return None
    return DIRECT_MARGINAL if _learned(result) else ANALYTIC_MARGINAL


def simulated_refusal(result: Any) -> Refusal | None:
    """The simulated-confounding record of a Riesz fit, or ``None`` for another fit.

    Parameters
    ----------
    result : object
        A fitted result.

    Returns
    -------
    Refusal or None
        ``SIMULATED`` on every Riesz fit.
    """
    return SIMULATED if is_riesz(result) else None


def plugin_nu2_refusal(result: Any) -> Refusal | None:
    """The record of the plug-in ``nu^2`` on a learned representer, or ``None``.

    Parameters
    ----------
    result : object
        A fitted result.

    Returns
    -------
    Refusal or None
        ``DIRECT_PLUGIN_NU2`` for a direct or provided Riesz fit.
    """
    return DIRECT_PLUGIN_NU2 if is_riesz(result) and _learned(result) else None


def dictionary_columns(result: Any) -> tuple[str, ...]:
    """The covariates a direct fit's declared dictionary reads by name, or ``()``.

    The default dictionary is built from the history the fit reads, so a refit on fewer
    covariates builds its own; a declared basis or sieve names its columns, and a refit
    without one of them cannot evaluate it.

    Parameters
    ----------
    result : object
        A fitted result.

    Returns
    -------
    tuple of str
        The declared dictionary's columns; ``()`` for another fit or the default dictionary.
    """
    if strategy(result) != "direct":
        return ()
    representer = getattr(getattr(result, "method", None), "representer", None)
    dictionary = getattr(representer, "dictionary", None)
    basis = getattr(dictionary, "basis", dictionary)
    return tuple(str(name) for name in getattr(basis, "columns", ()) or ())


def direct_submodel(representer: Any, group: str) -> Submodel:
    """The arm-mean covariate of a direct fit, read from its stored representer.

    It is the covariate :meth:`cleverly.riesz.engine.RieszTMLE._submodel` targeted the fit
    with: column ``a`` holds ``alpha_a`` at the observed state, and arm ``a``'s block holds
    ``alpha_star_a``. The omitted-variable bound reads its representer and ``m(O, alpha)``
    from it, as it reads the clever covariate of a TMLE fit.

    Parameters
    ----------
    representer : DirectRepresenter
        The stored direct representer of the fit's members.
    group : str
        The target group the bound reads.

    Returns
    -------
    Submodel
        The ``"mean"`` covariate.

    Raises
    ------
    CapabilityError
        For another group: a policy's direct representer is read through its ratios, and
        the bound reads arm means and their contrasts only.
    """
    if group != "mean":
        raise CapabilityError.from_refusal(
            Refusal(
                RefusalReason.IMPLEMENTATION_GAP,
                "the omitted-variable bound of a direct riesz_tmle fit reads the stored "
                f"representer of an arm mean, and a {group!r} parameter has none stored "
                "in that form.",
                alternative="Bound an arm mean or a contrast of arm means.",
                roadmap="R2",
            )
        )
    members = representer.members
    levels = tuple(member.level for member in members)
    return Submodel(
        np.column_stack([member.alpha for member in members]),
        {level: np.column_stack([member.at[level] for member in members]) for level in levels},
        tuple(f"h{level:g}" for level in levels),
        "mean",
        {level: column for column, level in enumerate(levels)},
    )
