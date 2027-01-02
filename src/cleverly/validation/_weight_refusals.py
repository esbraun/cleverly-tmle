"""Which fits the inverse-weight tools of roadmap X132 read, and the record of each refusal.

The tools are the inverse-weight calibration of
:func:`~cleverly.validation.inverse_weight_calibration` (also read by
:meth:`~cleverly.assessment.DiagnosticsFacade.nuisance_models`) and the balance tests of
:func:`~cleverly.sensitivity.covariate_balance`. Like the learner tools of X130
(:mod:`cleverly.validation._learner_refusals`), they cover TMLE estimators only: a non-TMLE
fit is redirected to its TMLE counterpart. A sampling or replicate-weight design, which a
later part of X132 reaches, refuses with
:attr:`~cleverly._refusal.RefusalReason.IMPLEMENTATION_GAP`. Part B reads longitudinal fits:
a g-computation fit and a sequential IPW fit are refused, a direct Riesz fit is redirected to
its representers, and every other longitudinal fit runs, with the nodes its members cannot
read omitted with their reasons. Part C reads the mediation, augmented-trial and
continuous-time families, routes an effect-modification curve to the fit it came from, and
redirects an exposure ranking to its kept fits.

One function answers for every surface, so a raise, an omission and a note quote one text.
``what`` names the surface: ``"inverse_weight_calibration()"`` on a raise, ``"the
inverse-weight calibration"`` in the model check and ``"the balance tests"`` in the balance
table.
"""

from __future__ import annotations

from typing import Any, Final

from .._refusal import Refusal, RefusalReason
from ._learner_refusals import _REDIRECTS, _fitted_method, with_article

__all__ = [
    "CONTINUOUS_TREATMENT_CONDITION",
    "NON_TMLE_WEIGHT_CONDITION",
    "weight_tools_refusal",
]

#: The condition of every non-TMLE refusal, after ``"{what} refuses a {method} fit: "``
#: (``"an"`` before a vowel).
NON_TMLE_WEIGHT_CONDITION: Final = (
    "the inverse-weight calibration and the balance tests cover TMLE estimators only, because "
    "they read the weights a targeted estimator divides by, and no new tool "
    "extends a non-TMLE estimator."
)

#: The condition of a continuous treatment, alone or in a vector.
CONTINUOUS_TREATMENT_CONDITION: Final = (
    "{what} reads the probability of a treatment arm, and a continuous treatment has none: "
    "its weight is a density ratio."
)

_GAP_ALTERNATIVE: Final = "Read the out-of-fold nuisance fits with diagnostics.nuisance_models()."


def _sampling_design(data: Any) -> bool:
    """Whether ``data`` is a two-phase or case-control sample."""
    return getattr(data, "two_phase", None) is not None or (
        getattr(data, "case_control", None) is not None
    )


def _gap(condition: str, alternative: str = _GAP_ALTERNATIVE) -> Refusal:
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP, condition, alternative=alternative, roadmap="X132"
    )


def _design_refusal(what: str, data: Any, *, design_forms: bool = False) -> Refusal | None:
    """The refusal of a sampling or replicate-weight design, on every family that runs.

    ``design_forms=True`` lets a two-phase, case-control or replicate-weight design through,
    for a request whose design forms are built (a point fit's members and balance bands,
    X132 plan C 2.6).
    """
    if data is None:
        return None
    if not design_forms and _sampling_design(data):
        return _gap(
            f"{what} refuses a fit with a sampling design (two-phase or case-control): the "
            "test's null variance treats each row's treatment as a draw from its fitted score, "
            "which sampling on the outcome breaks, and no design-weighted form is built for this "
            "fit. A point fit's members and balance bands read the design."
        )
    if not design_forms and getattr(data, "replicates", None) is not None:
        return _gap(
            f"{what} refuses a replicate-weight design: the design states its variance through "
            "replicate weights, and the replicate form of the test is not built for this fit. A "
            "point fit's members and balance bands read the design."
        )
    return None


def _redirect(what: str, method: str, alternative: str) -> Refusal:
    return Refusal(
        RefusalReason.API_REDIRECTION,
        f"{what} refuses {with_article(method)} fit: {NON_TMLE_WEIGHT_CONDITION}",
        alternative=alternative,
    )


def weight_tools_refusal(
    result: Any, what: str = "the inverse-weight calibration", *, design_forms: bool = False
) -> Refusal | None:
    """The record that refuses the inverse-weight tools on ``result``, or ``None`` when they run.

    Parameters
    ----------
    result : Any
        A fitted result.
    what : str
        The request's name in the refusal text.
    design_forms : bool
        Whether the request has its design forms, which lets a point fit with a two-phase or
        case-control or replicate-weight design through: a point fit's members and balance
        bands have them.

    Returns
    -------
    Refusal or None
        ``None`` on a point fit of ``TMLE`` (cross-fitted, in sample, repeated, CV-TMLE),
        ``CTMLE`` or ``DRTMLE`` with an arm-coded treatment and no case-control
        design, and, without such a design, on a longitudinal fit of ``LTMLE``, ``SDR``, ``IPSI``,
        ``SurvivalCTMLE``, ``SurvivalDRTMLE`` or an analytic ``RieszLTMLE``, whose members
        omit the nodes they cannot read, and on a blip projection, whose node fits and
        pre-node retention are read (X132 Part B), and on an augmented-trial, mediation,
        continuous-time survival or continuous-time longitudinal fit (X132 Part C); an
        effect-modification curve answers for the fit it came from.
        Every other fit gets the record of X132's
        refusal tables.
    """
    family = str(getattr(result, "assessment_family", "point"))
    method = _fitted_method(result)
    if family == "structural":
        return _redirect(what, "snmm", _REDIRECTS[("structural", "snmm")])
    if family == "longitudinal":
        if method in ("gcomp", "parametric_gformula"):
            return Refusal(
                RefusalReason.INVALID_DECLARATION,
                f"{what} reads a fit's treatment model; a g-computation or parametric g-formula "
                "fit estimates none.",
            )
        if method == "ipw":
            return _redirect(what, method, _REDIRECTS[("longitudinal", "ipw")])
        from ..riesz.assessment import strategy

        if strategy(result) == "direct":
            return Refusal(
                RefusalReason.API_REDIRECTION,
                f"{what} reads a fitted treatment mechanism, and a direct riesz_tmle fit learns "
                "each node's representer without one.",
                alternative=(
                    "Read the representers' held-out balance with "
                    "diagnostics.nuisance_models().representer_frame()."
                ),
            )
        return _design_refusal(what, getattr(result, "data", None))
    if family == "blip":
        return _blip_design_refusal(result, what)
    if family == "dose_response":
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"{what} reads the probability of a treatment arm, and a dose-response fit has a "
            "continuous treatment.",
        )
    if family == "exposure_ranking":
        return _ranking_redirect(result, what)
    if family == "effect_modification":
        # A conditional effect curve divides by its producing fit's weights: a projection
        # curve by the projection TMLE's, an EP curve by those of its nuisance fit (plan C 2.7).
        from ._learner_families import curve_route

        route = curve_route(result)
        if route is None:
            return Refusal(
                RefusalReason.API_REDIRECTION,
                f"{what} reads the weights of the fit a curve came from, and this curve keeps "
                "no producing fit.",
                alternative="Refit the curve with its producing fit kept.",
            )
        return weight_tools_refusal(route[0], what, design_forms=design_forms)
    if family in ("augmented_trial", "mediation", "continuous_survival", "continuous_longitudinal"):
        # The trial's g, 1 - g and missingness members (plan C 2.5), the mediation members
        # (plan C 2.1), and the continuous-time survival (2.2) and longitudinal (2.4) members.
        return None
    if method == "adaptive_iptw":
        return _redirect(what, method, _REDIRECTS[("point", "adaptive_iptw")])
    data = getattr(result, "data", None)
    design = _design_refusal(what, data, design_forms=design_forms)
    if design is not None:
        return design
    if data is not None and not bool(getattr(data, "has_arms", True)):
        return Refusal(
            RefusalReason.API_REDIRECTION,
            CONTINUOUS_TREATMENT_CONDITION.format(what=what),
            alternative=(
                'Run diagnostics.learners(checks=("ratio_balance",)) on a fit that declares a '
                "policy; it tests the ratio's balance identity."
            ),
        )
    nuisance = getattr(result, "nuisance", None)
    if getattr(nuisance, "riesz", None) is not None:
        return Refusal(
            RefusalReason.API_REDIRECTION,
            f"{what} reads a fitted treatment mechanism, and a direct riesz_tmle fit learns its "
            "representer without one.",
            alternative=(
                "Read the representer's held-out balance with "
                "diagnostics.nuisance_models().representer_frame()."
            ),
        )
    return None


def _blip_design_refusal(result: Any, what: str) -> Refusal | None:
    """A blip projection inherits its node fits' designs: refuse when any fit has one."""
    found = _design_refusal(what, getattr(result, "data", None))
    if found is not None:
        return found
    for fit in getattr(result, "_node_fits", None) or ():
        found = _design_refusal(what, getattr(fit, "data", None))
        if found is not None:
            return found
    return None


def _ranking_redirect(result: Any, what: str) -> Refusal:
    """R-C1: an exposure ranking divides by no weight itself; each kept fit has its reading.

    A ``keep_fits=False`` run kept no fit, so its record is the ranking's own
    :data:`~cleverly.exposure_ranking.KEEP_FITS_REFUSAL`.
    """
    from ..exposure_ranking import KEEP_FITS_REFUSAL

    if not bool(getattr(result, "keep_fits", True)):
        return KEEP_FITS_REFUSAL
    return Refusal(
        RefusalReason.API_REDIRECTION,
        f"{what} reads the weights one fit divides by, and an exposure ranking compares "
        "candidates' fits without dividing by a weight of its own. Each kept fit's reading has "
        "its own family, which does not correct the ranking's comparison across candidates.",
        alternative="Read ranking.fits[name].diagnostics.nuisance_models() for a candidate.",
    )
