"""Which fits the learner tools of roadmap X130 read, and the record of each refusal.

The tools cover TMLE estimators only (``guide`` decision of 2026-11-30, applying the
2026-11-14 decision that no new work extends a non-TMLE estimator). A non-TMLE fit refuses
with :attr:`~cleverly._refusal.RefusalReason.API_REDIRECTION` to its TMLE counterpart. A
TMLE family that a later part of X130 reaches refuses with
:attr:`~cleverly._refusal.RefusalReason.IMPLEMENTATION_GAP` until that part ships.

One function answers for every surface: :meth:`~cleverly.assessment.DiagnosticsFacade.learners`,
the tuple ``subset_fraction`` of the subset test, and the ``learners`` capability row, so a
row and a raise never disagree.
"""

from __future__ import annotations

from typing import Any, Final

from .._refusal import Refusal, RefusalReason

__all__ = [
    "NON_TMLE_CONDITION",
    "REPLICATE_DESIGN_CONDITION",
    "SAMPLING_DESIGN_CONDITION",
    "family_refusal",
    "learner_tools_refusal",
]

#: The condition of every non-TMLE refusal.
NON_TMLE_CONDITION: Final = (
    "the learner tools cover TMLE estimators only: they read the nuisance fits a targeted "
    "estimator's remainder depends on, and no new tool extends a non-TMLE estimator."
)

#: The TMLE counterpart each non-TMLE fitted method is redirected to.
_REDIRECTS: Final = {
    ("point", "adaptive_iptw"): "Fit the same estimand with TMLE.",
    ("longitudinal", "gcomp"): "Fit the regimen with LTMLE, SDR or IPSI.",
    ("longitudinal", "ipw"): "Fit the regimen with LTMLE, SDR or IPSI.",
    ("longitudinal", "parametric_gformula"): "Fit the regimen with LTMLE, SDR or IPSI.",
    ("structural", "snmm"): "Fit the static levels and contrasts with LTMLE or SDR.",
}

#: The X130 part that reaches each family the first part does not.
_LATER_PARTS: Final = {
    "augmented_trial": "D",
    "effect_modification": "D",
    "continuous_survival": "D",
    "continuous_longitudinal": "D",
    "dose_response": "D",
    "mediation": "D",
    "blip": "D",
}


def _fitted_method(result: Any) -> str:
    family = str(getattr(result, "assessment_family", "point"))
    if family == "longitudinal":
        return str(getattr(getattr(result, "config", None), "estimator", "tmle"))
    return str(getattr(result, "fitted_method", "unknown"))


def _gap(family: str, part: str, what: str, subject: str | None = None) -> Refusal:
    subject = f"a {family} fit" if subject is None else subject
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"{what} refuses {subject}: the learner tools for {family} are Part {part} of X130.",
        alternative=(
            "Read the out-of-fold nuisance fits with diagnostics.nuisance_models(), and "
            "refit on subsamples with refute(tests=('subset',))."
        ),
        roadmap="X130",
    )


def family_refusal(family: str, what: str = "learners()") -> Refusal | None:
    """The record a family's ``learners`` capability row declares before its fit is read.

    Parameters
    ----------
    family : str
        A result family of :data:`~cleverly.assessment.ASSESSMENT_CAPABILITIES`.
    what : str
        The request's name in the refusal text.

    Returns
    -------
    Refusal or None
        ``None`` for the point family, whose TMLE fits run the tools. The structural family
        redirects (the SNMM is its only method); every other family is a later part's gap.
        :func:`learner_tools_refusal` then resolves the row for the fit's own method.
    """
    if family == "structural":
        return Refusal(
            RefusalReason.API_REDIRECTION,
            f"{what} refuses a snmm fit: {NON_TMLE_CONDITION}",
            alternative=_REDIRECTS[("structural", "snmm")],
        )
    part = _LATER_PARTS.get(family)
    return None if part is None else _gap(family, part, what)


def learner_tools_refusal(result: Any, what: str = "the learner tools") -> Refusal | None:
    """The record that refuses ``what`` on ``result``, or ``None`` when it runs.

    Parameters
    ----------
    result : Any
        A fitted result.
    what : str
        The request's name in the refusal text, such as ``"learners()"``.

    Returns
    -------
    Refusal or None
        The record, or ``None`` on a point TMLE, CTMLE or DRTMLE fit, of an arm-coded
        treatment or of a continuous dose (alone or as a component of a vector), and on a
        longitudinal ``LTMLE``, ``SDR``, ``IPSI`` or ``RieszLTMLE`` fit and the collaborative
        and drift-corrected survival variants. A point fit with a sampling design (two-phase or
        case-control) and a point or longitudinal fit with replicate weights are Part D's gap.
    """
    family = str(getattr(result, "assessment_family", "point"))
    method = _fitted_method(result)
    redirect = _REDIRECTS.get((family, method))
    if redirect is not None:
        return Refusal(
            RefusalReason.API_REDIRECTION,
            f"{what} refuses a {method} fit: {NON_TMLE_CONDITION}",
            alternative=redirect,
        )
    part = _LATER_PARTS.get(family)
    if part is not None:
        return _gap(family, part, what)
    data = getattr(result, "data", None)
    if family == "point" and data is not None and _sampling_design(data):
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            SAMPLING_DESIGN_CONDITION.format(what=what),
            alternative="Read the out-of-fold nuisance fits with diagnostics.nuisance_models().",
            roadmap="X130",
        )
    if family in {"point", "longitudinal"} and getattr(data, "replicates", None) is not None:
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            REPLICATE_DESIGN_CONDITION.format(what=what),
            alternative="Read the out-of-fold nuisance fits with diagnostics.nuisance_models().",
            roadmap="X130",
        )
    return None


#: The refusal of a point fit with a sampling design (X130 Part B plan, R-B2).
SAMPLING_DESIGN_CONDITION: Final = (
    "{what} refuses a fit with a sampling design (two-phase or case-control): the share "
    "refits and the subsample reference treat the rows as draws from one law, and no "
    "derivation in X130 covers a design that fixed which rows were measured or sampled. The "
    "learner tools for sampling designs are Part D of X130."
)


#: The refusal of a point or longitudinal fit with replicate weights (``replicates=``).
REPLICATE_DESIGN_CONDITION: Final = (
    "{what} refuses a fit with replicate weights (replicates=): the share refits and the "
    "subsample reference thin the rows or their sampling units at random, across the design's "
    "strata, while the replicate columns were built on the full set of units, so a thinned "
    "refit's readings would be for a different design from the one the columns describe. The "
    "tools need design-unit thinning, which thins the design's own units so that the replicate "
    "columns still describe what is kept; it is planned for Part D of X130."
)


def _sampling_design(data: Any) -> bool:
    return getattr(data, "two_phase", None) is not None or (
        getattr(data, "case_control", None) is not None
    )
