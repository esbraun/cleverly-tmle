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
    "CURVE_NO_FIT_CONDITION",
    "NON_TMLE_CONDITION",
    "family_ladder_refusal",
    "family_refusal",
    "learner_tools_refusal",
    "with_article",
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
    "dose_response": "D",
}


def with_article(name: str) -> str:
    """``name`` after "a" or "an" by its first letter ("an adaptive_iptw", "a gcomp")."""
    return f"{'an' if name[:1].lower() in 'aeiou' else 'a'} {name}"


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
        and drift-corrected survival variants, with or without a sampling design (two-phase,
        case-control or replicate weights; X130 Part D plan, 1.2.7). A point fit of the
        complete-outcome natural-course mean alone ran no learner, and is refused.
    """
    from ..targets.population_intervention import (
        OBSERVED_LAW_NUISANCE_REFUSAL,
        is_observed_law_fit,
    )

    family = str(getattr(result, "assessment_family", "point"))
    if family == "point" and is_observed_law_fit(result):
        # The complete-outcome natural-course mean ran no learner to assess.
        return OBSERVED_LAW_NUISANCE_REFUSAL
    method = _fitted_method(result)
    redirect = _REDIRECTS.get((family, method))
    if redirect is not None:
        return Refusal(
            RefusalReason.API_REDIRECTION,
            f"{what} refuses {with_article(method)} fit: {NON_TMLE_CONDITION}",
            alternative=redirect,
        )
    part = _LATER_PARTS.get(family)
    if part is not None:
        return _gap(family, part, what)
    if family == "effect_modification":
        return _curve_refusal(result, what)
    return None


#: R-D5: a curve that keeps no producing fit (X130 Part D plan, sec. 1.3).
CURVE_NO_FIT_CONDITION: Final = (
    "{what} refuses this curve: it keeps no producing fit, and the learner tools read the "
    "fit's nuisances."
)


def _curve_refusal(curve: Any, what: str) -> Refusal | None:
    """A conditional effect curve resolves through the fit its checks read (plan 1.2.4)."""
    from ._learner_families import curve_route

    routed = curve_route(curve)
    if routed is None:
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            CURVE_NO_FIT_CONDITION.format(what=what),
            alternative="Refit the curve with this version, which keeps its producing fit.",
            roadmap="X130",
        )
    return learner_tools_refusal(routed[0], what)


#: The families whose subsample ladder X130 Part D reads in ``learners()``, not ``refute``.
_LADDER_IN_LEARNERS: Final = ("mediation", "continuous_survival", "blip", "augmented_trial")


def family_ladder_refusal(result: Any) -> Refusal | None:
    """Redirect a tuple ``subset_fraction`` on a Part D family to its own ladder.

    Parameters
    ----------
    result : Any
        A fitted result.

    Returns
    -------
    Refusal or None
        ``api_redirection`` on a mediation, continuous-time survival, blip projection or
        augmented-trial fit,
        whose ladder keeps each unit's fold label and reads Part A's reference with no flag;
        ``implementation_gap`` on ``X105`` for a continuous-time longitudinal fit, which no
        adapter refits; ``None`` on any other.
    """
    family = str(getattr(result, "assessment_family", "point"))
    data = getattr(result, "data", None)
    if getattr(data, "replicates", None) is not None:
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "the subsample ladder refuses a fit with replicate weights: its reference would "
            "treat PSUs within design strata as independent draws, which X130 has not shown "
            "for replicate designs.",
            alternative="Read drift and the swaps with diagnostics.learners().",
            roadmap="X130",
        )
    if (
        getattr(data, "two_phase", None) is not None
        or getattr(data, "case_control", None) is not None
    ):
        return Refusal(
            RefusalReason.API_REDIRECTION,
            "the subset ladder (a tuple subset_fraction) on a sampling design is read by "
            "diagnostics.learners(checks=('subsample',)), which thins within the design's "
            "strata and reads the per-stratum reference.",
            alternative="Call result.diagnostics.learners(checks=('subsample',)).",
        )
    if family == "continuous_longitudinal":
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "the subset ladder (a tuple subset_fraction) refuses a continuous_longitudinal "
            "fit: the checks that refit need a replay of the node passes, which "
            "ContinuousLongitudinalTMLE.refit refuses (roadmap X105 (d)).",
            alternative="Read calibration and the history test with diagnostics.learners().",
            roadmap="X105",
        )
    if family in _LADDER_IN_LEARNERS:
        return Refusal(
            RefusalReason.API_REDIRECTION,
            f"the subset ladder (a tuple subset_fraction) on a {family} fit is read by "
            "diagnostics.learners(checks=('subsample',)), which keeps each unit's fold label.",
            alternative="Call result.diagnostics.learners(checks=('subsample',)).",
        )
    return None
