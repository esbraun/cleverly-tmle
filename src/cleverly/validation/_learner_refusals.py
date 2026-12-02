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
    "longitudinal": "C",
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
        The record, or ``None`` on a point TMLE, CTMLE or DRTMLE fit of an arm-coded
        treatment. A continuous dose, alone or as a component of a vector, is Part B.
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
    if family == "point" and data is not None and not bool(getattr(data, "has_arms", True)):
        # A continuous dose, or a vector with a continuous component: its mechanism is a
        # density or a ratio, whose checks (the PIT and the ratio balance) are Part B.
        return _gap("a continuous dose", "B", what, subject="a fit with a continuous dose")
    return None
