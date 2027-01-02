r"""Sensitivity to a non-ignorable missingness mechanism.

Handling missing outcomes with a ``delta`` model assumes the outcome is missing at
random given ``(A, W)``: among units with the same treatment and covariates, whether
the outcome was recorded carries no information about what it would have been.  That
assumption is not testable from the observed data, and it is often the weakest link
in an analysis of a study with dropout.

This module makes the assumption a *dial* rather than a premise, in the style of
Scharfstein, Rotnitzky & Robins (1999).  On the ``[0, 1]`` outcome scale, the mean
among the *unobserved* units is tilted away from the mean among the observed ones:

.. math::

    \bar Q^{\text{miss}}_\gamma(a, W)
      = \operatorname{expit}\bigl(\operatorname{logit} \bar Q^*(a, W) + \gamma\bigr),

and the full-population regression mixes the two according to the estimated
missingness probability:

.. math::

    \bar Q^{\text{full}}_\gamma(a, W)
      = \pi_a(W)\, \bar Q^*(a, W)
      + \bigl(1 - \pi_a(W)\bigr) \bar Q^{\text{miss}}_\gamma(a, W).

:math:`\gamma = 0` is exactly the MAR analysis, so the curve passes through the
reported estimate by construction -- which is the property that makes it readable.
Positive :math:`\gamma` says the unobserved outcomes were systematically *higher*
than MAR implies; negative, lower.  A useful way to read the output is to find the
:math:`\gamma` at which the conclusion changes and ask whether departures of that
size are plausible given why data went missing.

**One tilt or one per arm.**  The formula above moves every arm's regression by the same
:math:`\gamma`, which is a modelling assumption and not an accident of the two-armed
case: it says the unobserved outcomes are displaced by the same amount whatever
treatment the unit received.  With more than two arms that assumption is easier to doubt
-- dropout after an ineffective arm need not mean what dropout after an effective one
does -- so ``arm_gamma=`` declares a *direction* instead, one multiplier per arm, and the
grid sweeps its magnitude.  It is required to name every arm, because an arm silently
defaulted to 1 would be the modelling choice made quietly that this keyword exists to
make loudly.

**Which parameters.**  Every functional of the tilted regressions that the fit reported
is re-mixed: the arm means and their linear contrasts, the ratios ``rr`` and ``or`` of two
tilted arm means, the natural-course mean ``ey_obs`` at the received arm, ``par`` and
``paf``, a regime mean (the regime density times the tilted arm regressions), and an MSM
coefficient (the working-model projection of the tilted regressions).  Each repeats the
arithmetic of the target that reported it, so every curve passes through the reported
estimate at :math:`\gamma = 0`.

**Intervals off** :math:`\gamma = 0`.  The tilted parameter is a different functional
from the MAR one, with its own influence function: off :math:`\gamma = 0` the outcome
residual is reweighted and a term in the missingness mechanism appears, and both vanish
only at :math:`\gamma = 0`.  The MAR standard error therefore does not measure the
sampling variability of a tilted estimate, and can understate it badly.  On an ordinary
``TMLE`` fit the arm means, contrasts, ``att``, ``atc``, ``rr``, ``or``, ``ey_obs``,
``par`` and ``paf`` are re-targeted at each :math:`\gamma`
(:mod:`cleverly.sensitivity._tilt_targeting`), and each row carries the estimate,
standard error and interval of that targeted tilt.  A registered study measured those
intervals at 95% and :math:`\gamma` = -1, 1 and 2, so a row outside that range, at another
level, or beside an in-sample outcome model past the width limit and wider than
the study ran reads descriptive.  So does every nonzero :math:`\gamma` of a fit with more
covariates for its rows, or a nuisance model with more columns for them, than the study ran
(:func:`missingness_tilt`).  A regime mean, an MSM coefficient,
and every parameter of a fit the targeted tilt excludes keep the plug-in point, and
report the MAR standard error on its inference scale, centred on the tilted point, under
the ``plugin_`` names: a diagnostic and not a confidence interval.  The row at
:math:`\gamma = 0` is the fit's own report, with its interval.

**What the tilt reports for a fit that has no interval.**  The curve is a plug-in
sweep of the point estimate, so the whole of it is defined for a fit at a
non-inferential status, such as a selector-path collaborative fit, whose targeted
regression and missingness mechanism this module reads directly.  Only the spread
columns depend on an influence curve the package refuses to claim there.  Such a fit
therefore receives ``plugin_std_err``, ``plugin_interval_lower`` and
``plugin_interval_upper`` in place of ``std_err``, ``ci_lower`` and ``ci_upper``, which
is the swap :func:`~cleverly.sensitivity.positivity.truncation_curve` already makes for
the same fit.  :func:`tipping_gamma` keeps its point-estimate search on such a fit, and
refuses ``use_ci=True`` there, as it does wherever the tilt claims no interval.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .. import _cautions as ca
from .._continuous_survival_family import refuse_continuous_survival
from .._inference_status import display_status
from .._refusal import NO_ALTERNATIVE, Refusal, RefusalReason
from .._trial_family import refuse_augmented_trial
from .._typing import FloatArray
from .._warnings import warn as _warn
from ..data.known_mechanism import known_score_fit, known_score_reader_refusal
from ..data.validate import MISSING_OUTCOME_DECLARATION
from ..estimators._nuisance import tilt_missingness
from ..estimators.iptw import OPERATION_REFUSALS
from ..exceptions import CapabilityError, ConvergenceWarning, refuse_inference
from ..inference.delta import log_odds_ratio_influence, log_ratio_influence
from ..inference.influence import (
    _DIAGNOSTIC_NAMES,
    ParameterEstimate,
    apply_leverage,
    median_estimates,
    spread_name,
)
from ..interventions.learned import LEARNED_RULE_TILT_REFUSAL
from ..msm import solve_projection
from ..targets.base import arm_alias, parameter_name, parameter_stem
from ..targets.population_intervention import NATURAL_COURSE_TARGET
from ..utils.bounds import expit, logit
from ..utils.grids import real_grid
from ._objects import MissingnessTilt
from ._parameters import ArmParameter, reported_arm_parameters, stratum_refusal
from ._tilt_targeting import (
    INFERENTIAL_KINDS,
    TiltInputs,
    TiltPoint,
    targeted_tilt_estimates,
    tilt_interval_exclusion,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..data import CausalData
    from ..estimators._nuisance import RepeatFit
    from ..estimators.base import TMLEResult
    from ..validation._interpretation import (
        FitConfiguration,
        Resolution,
        StudiedTilts,
        TiltCauses,
    )

__all__ = ["DEFAULT_TILT_GRID", "missingness_tilt", "tipping_gamma"]

#: Default tilt values.  On the logit scale, ``gamma = 1`` shifts a mean of 0.5 to
#: about 0.73 -- a substantial departure from MAR, so the grid spans well past the
#: range most analyses would consider plausible.
DEFAULT_TILT_GRID: tuple[float, ...] = (
    -2.0,
    -1.5,
    -1.0,
    -0.5,
    -0.25,
    0.0,
    0.25,
    0.5,
    1.0,
    1.5,
    2.0,
)


def _refuse_longitudinal(result: Any) -> Refusal | None:
    """Refuse any assessment family but ``point``.

    First in the table, and not by taste: :class:`~cleverly.longitudinal.LongitudinalData`
    declares no ``has_missing_outcome``, so a later rule would raise ``AttributeError`` on
    a longitudinal result instead of refusing it.  Two example notebooks print the
    sentence, so keep it stable.
    """
    if getattr(result, "assessment_family", None) != "point":
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "no longitudinal missingness-tilt adapter is implemented.",
            alternative=(
                "Call result.diagnostics.truncation_curve(bounds=[...]) for sensitivity to "
                "the cumulative treatment-and-censoring bound."
            ),
            roadmap="F16",
        )
    return None


def _refuse_adaptive_iptw(result: Any) -> Refusal | None:
    """Refuse an AdaptiveIPTW fit, which has no outcome regression to tilt."""
    if getattr(result, "fitted_method", None) == "adaptive_iptw":
        return OPERATION_REFUSALS["missingness_tilt"]
    return None


def _refuse_replicate_refit(result: Any) -> Refusal | None:
    """Refuse a ``replicate_variance="refit"`` fit, whose tilted points have no refit."""
    from ..inference.replicate import REFIT_LIMIT_REFUSAL, refit_fit

    return REFIT_LIMIT_REFUSAL if refit_fit(result) else None


def _refuse_learned_rule(result: Any) -> Refusal | None:
    """Refuse a learned-rule fit, for which no tilt was derived.

    Such a fit refuses missing outcomes before any learner, so it has no observation
    mechanism either.  This rule runs first, so the row names the learned-rule reason.
    """
    if result.config.parameter_axis != "learned_rule":
        return None
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        "missingness_tilt does not cover a learned-rule fit: " + LEARNED_RULE_TILT_REFUSAL + ".",
        alternative=NO_ALTERNATIVE,
        roadmap="F27",
    )


def _refuse_complete_outcome(result: Any) -> Refusal | None:
    """Refuse a fit with no missing outcome, which has no observation mechanism to tilt.

    The one rule whose row reads ``not_applicable`` rather than ``unavailable``: the
    question has no subject on this fit, whereas every other rule names a derivation the
    package does not have.  It reads the data flag that the omitted-variable bound's
    response rule reads, so the fit the bound sends to the tilt is a fit this rule admits.
    """
    if result.data.has_missing_outcome:
        return None
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        "the identified functional has no observation mechanism: missingness_tilt requires "
        "a fit with missing outcomes. Declare the indicator with "
        f"{MISSING_OUTCOME_DECLARATION}, so the missingness mechanism is estimated.",
    )


def _refuse_continuous(result: Any) -> Refusal | None:
    """Refuse a treatment with a dose, whose plug-in reads ``Qbar`` at a policy's dose."""
    if result.data.has_arms:
        return None
    dose = (
        "a vector treatment with a continuous component"
        if result.data.treatment_kind == "vector"
        else "a continuous dose"
    )
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        "missingness_tilt is written for the arm-indexed estimands; this fit declared "
        f"{dose} with policies= and reports ey_policy/ate_policy. The tilt "
        "re-mixes the targeted Qbar at each arm under a moved missingness mechanism, "
        "and a shift's plug-in is Qbar at the dose the policy assigns rather than at "
        "an arm. The tilt would have to move pi at that dose too, and whether "
        "the tilted parameter is still the shift parameter under a non-ignorable "
        "mechanism has not been derived here. docs/roadmap.md X57 tracks the tilt's "
        "point curve on a shift fit, with a plug-in spread and no interval.",
        alternative=(
            "Use truncation_curve(mechanism=True) for sensitivity to the missingness bound, "
            "or diagnostics.support() for the overlap question."
        ),
        roadmap="X57",
    )


def _refuse_incremental(result: Any) -> Refusal | None:
    """Refuse an incremental fit, whose targeting also solves a score in ``g``."""
    if result.nuisance.incremental is None:
        return None
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        "missingness_tilt is written for the arm-indexed estimands; this fit declared "
        "incremental interventions and reports ey_ipsi/ate_ipsi. The tilt reweights a "
        "targeted Qbar under a moved missingness mechanism, and on this axis the "
        "targeting is two alternating score equations rather than one. The second "
        "lives in the tangent space of g, which the tilt does not move but which the "
        "alternation re-solves against a Qbar that has. Whether the tilted parameter "
        "is that alternation's fixed point has not been derived, so reporting a curve "
        "would be guessing. docs/roadmap.md X57 tracks the tilt's point curve on an "
        "incremental fit, with a plug-in spread and no interval.",
        alternative=(
            "Use diagnostics.support() for the overlap question, or "
            "truncation_curve(mechanism=True) for sensitivity to the missingness bound."
        ),
        roadmap="X57",
    )


#: The kinds of reported parameter the tilt re-mixes.  ``arm`` is a mean or a linear
#: contrast of the arm means, which :func:`reported_arm_parameters` names.  The rest are
#: functionals of the same tilted regressions: ``ratio`` is ``rr`` or ``or`` of two tilted
#: arm means, ``natural_course`` is ``ey_obs``, ``par`` and ``paf`` read ``ey_obs`` and the
#: reference arm mean, ``regime`` is a regime mean or contrast, and ``msm`` is one working
#: model coefficient.
_TiltKind = Literal["arm", "ratio", "natural_course", "par", "paf", "regime", "msm"]


@dataclass(frozen=True)
class _TiltTarget:
    """One reported parameter the tilt can re-mix, and how to recompute it.

    Parameters
    ----------
    name : str
        The reported name, which indexes ``result.estimates``.
    kind : str
        One of :data:`_TiltKind`.
    group : str
        The fluctuation that carries the targeted regression the parameter reads.
    code : float or None
        The arm, regime or coefficient code the parameter is about.
    versus : float or None
        The code a regime or ratio contrast is taken against, or ``None`` for a level.
        Unset for the ``arm`` kind, whose contrast is ``parameter.versus``.
    parameter : ArmParameter or None
        The arm parameter, for the ``arm`` kind only.
    stem : str
        The registered target, ``"rr"`` or ``"or"``, for the ``ratio`` kind.
    """

    name: str
    kind: _TiltKind
    group: str
    code: float | None = None
    versus: float | None = None
    parameter: ArmParameter | None = None
    stem: str = ""


def _tilt_targets(result: Any) -> dict[str, _TiltTarget]:
    """Every reported parameter the tilt can re-mix, by name.

    On a fit with ``conditional_form="known_score"`` the ATT and ATC are left out: the tilt
    re-mixes them over the conditioning arm, which is the arm-mean form, so it refuses them.
    """
    out = _reported_tilt_targets(result)
    if known_score_fit(result):
        out = {
            name: target
            for name, target in out.items()
            if parameter_stem(name) not in ("att", "atc")
        }
    return out


def _reported_tilt_targets(result: Any) -> dict[str, _TiltTarget]:
    """Every reported parameter the tilt's algebra can re-mix, by name, whatever the form.

    Composed forward through :func:`~cleverly.targets.parameter_name` and
    :func:`~cleverly.targets.base.arm_alias` from the codes the fit carries, the rule
    :mod:`cleverly.sensitivity._parameters` follows.  A stratum alias is a different name,
    so it is never produced here.  The caller has already checked that the result is a
    point-treatment fit with arms and missing outcomes.
    """
    estimates = result.estimates
    out: dict[str, _TiltTarget] = {
        name: _TiltTarget(name, "arm", parameter.group, parameter=parameter)
        for name, parameter in reported_arm_parameters(result).items()
    }
    data = result.data
    nuisance = result.repeats[0].nuisance
    groups = result.repeats[0].fluctuations

    if nuisance.regimes is not None and "regime" in groups:
        regimes = nuisance.regimes
        label = dict(regimes.labels)
        for code in regimes.codes:
            name = parameter_name("ey_regime", arm=label[code])
            if name in estimates:
                out[name] = _TiltTarget(name, "regime", "regime", code)
            if code == regimes.reference:
                continue
            name = parameter_name("ate_regime", arm=label[code], versus=label[regimes.reference])
            if name in estimates:
                out[name] = _TiltTarget(name, "regime", "regime", code, regimes.reference)
        return out

    if nuisance.msm is not None and "msm" in groups:
        label = dict(nuisance.msm.labels)
        for code in nuisance.msm.codes:
            name = parameter_name("msm", arm=label[code])
            if name in estimates:
                out[name] = _TiltTarget(name, "msm", "msm", code)
        return out

    if "natural_course" in groups and NATURAL_COURSE_TARGET in estimates:
        out[NATURAL_COURSE_TARGET] = _TiltTarget(
            NATURAL_COURSE_TARGET, "natural_course", "natural_course"
        )
    if "mean" not in groups:
        return out
    reference = result.config.reference_arm
    collapse = data.is_binary_treatment
    for stem in ("par", "paf"):
        name = arm_alias(stem, arm=data.arm_label(reference), collapse=collapse)
        if name in estimates and "natural_course" in groups:
            out[name] = _TiltTarget(name, stem, "mean", reference)
    for arm in data.arm_codes:
        if arm == reference:
            continue
        for stem in ("rr", "or"):
            name = arm_alias(
                stem,
                arm=data.arm_label(arm),
                versus=data.arm_label(reference),
                collapse=collapse,
            )
            if name in estimates:
                out[name] = _TiltTarget(name, "ratio", "mean", arm, reference, stem=stem)
    return out


def _tilt_target_names(result: Any) -> tuple[str, ...]:
    """The reported names :func:`missingness_tilt` re-mixes, or ``()`` on a refused fit.

    The eligible set of ``tipping_gamma``, which the sensitivity facade reads to decide
    whether a bare call names one parameter.
    """
    if fit_wide_tilt_refusal(result) is not None:
        return ()
    return tuple(name for name in result.estimates if name in _tilt_targets(result))


def _refuse_untiltable_parameters(result: Any) -> Refusal | None:
    """Refuse a fit that reports no parameter the tilt can re-mix.

    :func:`_tilt_targets` names what the tilt re-mixes.  A shift fit on a discrete
    treatment reports none of them, so every call would refuse with "no tiltable
    estimands requested", and the rule refuses the fit first.  A fit that reports at
    least one keeps the rule silent, and the default sweep skips the rest.
    """
    if _tilt_targets(result):
        return None
    if known_score_fit(result) and _reported_tilt_targets(result):
        return known_score_reader_refusal("the MNAR tilt")
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        "missingness_tilt re-mixes the arm means and their contrasts and ratios, the "
        "natural-course mean and the attributable targets, the regime means, and the MSM "
        f"coefficients, and this fit reports none of them: {sorted(result.estimates)}.",
        alternative=(
            "Use truncation_curve(mechanism=True) for sensitivity to the missingness bound."
        ),
        roadmap="X57",
    )


def _refuse_riesz(result: Any) -> Refusal | None:
    """Refuse a regimen ``riesz_tmle`` fit, or a point one with a missing outcome (plan 6.2).

    A point fit with every outcome recorded meets the ``missing_outcome`` rule instead,
    which says the functional has no observation mechanism.
    """
    from ..riesz.assessment import tilt_refusal

    if getattr(result, "assessment_family", None) == "point" and _refuse_complete_outcome(result):
        return None
    return tilt_refusal(result)


#: Every missingness-tilt refusal that no argument of the call can lift, in the one order
#: the two entry points and the two capability rows use.  The table is ordered, and each
#: rule assumes its predecessors returned ``None``: ``longitudinal`` establishes that the
#: result carries point-treatment ``data``, which every later rule reads, and
#: ``missing_outcome`` establishes the observation mechanism that the arm-indexed rules
#: after it would tilt.  The names are the introspection contract: the capability row
#: reads the name to choose its status, and a test pins the order without respelling a
#: message.
_FIT_WIDE_TILT_RULES: tuple[tuple[str, Callable[[Any], Refusal | None]], ...] = (
    ("riesz_tmle", _refuse_riesz),
    ("longitudinal", _refuse_longitudinal),
    ("adaptive_iptw", _refuse_adaptive_iptw),
    ("replicate_refit", _refuse_replicate_refit),
    ("learned_rule", _refuse_learned_rule),
    ("missing_outcome", _refuse_complete_outcome),
    ("continuous", _refuse_continuous),
    ("incremental", _refuse_incremental),
    ("tiltable_parameters", _refuse_untiltable_parameters),
)


def _fit_wide_tilt_rule(result: Any) -> tuple[str, Refusal] | None:
    """The first rule of :data:`_FIT_WIDE_TILT_RULES` that refuses, with its reason."""
    for name, rule in _FIT_WIDE_TILT_RULES:
        refusal = rule(result)
        if refusal is not None:
            return name, refusal
    return None


def fit_wide_tilt_refusal(result: Any) -> Refusal | None:
    """Return the first missingness-tilt refusal that applies to the whole fit.

    Every boundary in :data:`_FIT_WIDE_TILT_RULES` is reachable from capability reporting
    and from execution, and no argument of the call can change its verdict.  One helper
    answers both callers, so a fit the tilt refuses is never advertised as available.
    Request-specific checks, a conditional stratum named in ``estimands=`` and an
    explicit request with no tiltable name, stay in :func:`missingness_tilt`.

    Parameters
    ----------
    result : Any
        Fitted result inspected by this module or by its assessment facade.

    Returns
    -------
    Refusal or None
        The first fit-wide refusal, or ``None`` when no fit-wide boundary applies.
    """
    rule = _fit_wide_tilt_rule(result)
    return None if rule is None else rule[1]


def missingness_tilt(
    result: TMLEResult,
    gamma: float | Sequence[float] | None = None,
    *,
    estimands: Sequence[str] | None = None,
    arm_gamma: Mapping[Any, float] | None = None,
) -> Any:
    """Estimate under a range of departures from missingness-at-random.

    Returns an object whose ``to_frame()`` is a tidy frame with one row per
    ``(gamma, estimand)``, and one
    ``gamma[<level>]`` column per arm giving the tilt that arm received -- equal to
    ``gamma`` throughout unless ``arm_gamma=`` says otherwise.  Only defined for a fit
    that supplied ``delta``; without missing outcomes there is nothing to tilt.

    Refuses first by ``fit_wide_tilt_refusal``, which the capability rows read too.  It
    refuses a longitudinal result, a learned-rule fit, a fit with no missing outcome, a
    continuous dose, an incremental fit, and a fit that reports no parameter the tilt
    re-mixes, such as a shift fit on a discrete treatment.

    The tilt re-mixes these reported parameters:

    ==================== =====================================================
    parameter            point curve at ``gamma``
    ==================== =====================================================
    arm mean, contrast   the mean or contrast of the tilted arm regressions
    ``rr``, ``or``       the ratio of two tilted arm means
    ``ey_obs``           the mean of the tilted regression at the received arm
    ``par``, ``paf``     ``ey_obs`` and the reference arm mean, both tilted
    regime mean          the regime density times the tilted arm regressions
    MSM coefficient      the working-model projection of the tilted regressions
    ==================== =====================================================

    At ``gamma = 0`` every curve passes through the reported estimate, and the row
    carries the fit's standard error and interval.  At ``gamma != 0`` the arm means, their
    contrasts, ``rr``, ``or``, ``ey_obs``, ``par`` and ``paf`` of an ordinary ``TMLE`` fit are
    targeted again, and the row carries that estimate's own ``std_err``, ``ci_lower`` and
    ``ci_upper``. For ``par`` and ``paf`` the limits and standard error are missing
    when too few responders show both outcome values and the exact change raises
    the standard error by more than 10% over the linear approximation.
    A regime mean, an MSM coefficient and every parameter of a fit the
    targeted tilt excludes report ``plugin_std_err``, ``plugin_interval_lower`` and
    ``plugin_interval_upper`` there instead: the reported standard error on the estimate's
    inference scale, centred on the tilted point.  That spread is a diagnostic and not a
    confidence interval, because the tilted parameter has its own sampling variance, which
    the MAR standard error does not measure.  A frame that holds both kinds of spread
    carries both sets of columns, with NaN where a row has no value.

    The registered study measured the targeted intervals at 95% and ``gamma`` -1, 1 and 2.
    On a fit it covers, those three intervals are licensed.  Another nonzero ``gamma``
    between -1 and 2 is licensed when the study covers the estimate. Every other
    ``gamma``, so -2 and -1.5 of the default grid, any other level and any ``arm_gamma``
    keeps its numbers and reads descriptive.  So does every nonzero ``gamma`` of an in-sample
    fit where the outcome model has too many columns, or where they
    could not be counted, because the tilt's standard error reads the same residuals.  So does
    every nonzero ``gamma`` of a fit with more covariates for its rows than the study ran, or
    with a nuisance model that builds more columns for them or columns that cannot be counted,
    because the bias of a tilted interval grows with both.
    :attr:`~cleverly.sensitivity.MissingnessTilt.descriptive` lists those rows, and the
    summary and the figure say why.

    A fit whose inference status supplies no inference, such as a selector-path
    ``CTMLE`` fit, receives ``plugin_std_err``,
    ``plugin_interval_lower`` and ``plugin_interval_upper`` in place of ``std_err``,
    ``ci_lower`` and ``ci_upper`` at every ``gamma``.

    Parameters
    ----------
    result : TMLEResult
        A fitted result whose outcomes are missing for some rows.
    gamma : float, sequence of float, or None
        Tilt values on the logit scale, each finite; one number is a grid of one, as
        :func:`~cleverly.sensitivity.marginal_sensitivity_bounds` reads its ``gamma``.
        ``None`` uses :data:`DEFAULT_TILT_GRID`.
    estimands : sequence of str or None
        Restrict to a subset.  ``None`` sweeps every reported parameter the tilt
        re-mixes and skips the rest.
    arm_gamma : mapping of level to float, or None
        One finite multiplier per arm, keyed by the treatment level as the caller wrote it, so
        that the tilt at arm ``a`` is ``arm_gamma[a] * gamma``.  ``None`` -- the default,
        and what a two-armed fit has always done -- tilts every arm by the same
        ``gamma``.  Every arm must appear; see this module's docstring for why the choice
        is not made silently.  The ``gamma`` column of the returned frame is then the
        magnitude the direction is scaled by rather than the tilt any one arm received,
        which is what the ``gamma[<level>]`` columns beside it report.

    Returns
    -------
    MissingnessTilt
        The tilt, whose ``to_frame()`` has one row per ``(gamma, estimand)``, with one
        ``gamma[<level>]`` column per arm giving the tilt that arm received, and whose
        ``summary()`` prints one table per estimand. The last column,
        ``interval_status``, distinguishes the original interval, a targeted interval
        within or outside the evidence, a withheld interval and a diagnostic spread. See
        :class:`~cleverly.sensitivity.MissingnessTilt` for the values.
    """
    refuse_augmented_trial(result, "missingness_tilt", "bound")
    refuse_continuous_survival(result, "missingness_tilt")
    withheld: list[bool] = []
    payload = _tilt_payload(result, gamma, estimands, arm_gamma, withheld=withheld)
    data = result.data
    names = tuple(dict.fromkeys(payload["estimand"]))
    targets = _tilt_targets(result)
    inferential_names = {
        target.name for target in _interval_targets(result, [targets[name] for name in names])
    }
    level = 1.0 - float(result.config.alpha_sig)
    evidence = {
        name: _tilt_evidence(result, targets[name], directed=arm_gamma is not None)
        for name in names
        if name in inferential_names
    }
    # One reading per interval off zero, in row order; a repeated gamma keeps one.
    reading_keys = {
        (name, float(value)): None
        for value, name, hide in zip(payload["gamma"], payload["estimand"], withheld, strict=True)
        if name in evidence and value != 0.0 and not hide
    }
    readings = tuple(
        (name, value, evidence[name].reading(value, level)) for name, value in reading_keys
    )
    declared = (
        None
        if arm_gamma is None
        else tuple(
            (data.arm_label(code), float(value))
            for code, value in _tilt_direction(data, arm_gamma).items()
        )
    )
    return MissingnessTilt.build(
        payload,
        cautions=ca.findings(result[n] for n in names),
        assumptions=ca.notes(result[n] for n in names),
        backend=data.backend,
        outcome=str(data.outcome_name),
        n_missing=int(np.sum(~np.asarray(data.observed, dtype=bool))),
        n=int(data.n),
        arm_gamma=declared,
        level=level,
        statuses=tuple((name, str(display_status(result[name].inference))) for name in names),
        scales=tuple((name, str(result[name].scale)) for name in names),
        ratios=tuple(
            name
            for name, target in _tilt_targets(result).items()
            if name in names and target.kind == "ratio"
        ),
        readings=readings,
        withheld=tuple(withheld),
        studied=tuple(
            (name, found)
            for name, item in evidence.items()
            if (found := item.studied()) is not None
        ),
    )


def _tilt_frame(
    result: TMLEResult,
    gamma: Sequence[float] | None = None,
    *,
    estimands: Sequence[str] | None = None,
    arm_gamma: Mapping[Any, float] | None = None,
    inputs: dict[int, TiltInputs] | None = None,
) -> Any:
    """The rows of :func:`missingness_tilt` as a frame, for the tipping search.

    ``inputs`` holds each draw's gamma-invariant tilt inputs by draw position, shared by
    every frame of one search.
    """
    payload = _tilt_payload(result, gamma, estimands, arm_gamma, inputs)
    return result.data.frame_like(payload)


def _interval_targets(
    result: TMLEResult, targets: Sequence[_TiltTarget]
) -> tuple[_TiltTarget, ...]:
    """The targets whose tilted parameter is estimated by its own TMLE, with an interval."""
    if tilt_interval_exclusion(result) is not None:
        return ()
    return tuple(
        target
        for target in targets
        if target.kind in INFERENTIAL_KINDS and result[target.name].supplies_inference
    )


#: The registry instrument of the targeted tilt's intervals off ``gamma = 0``.
TILT_INTERVAL_INSTRUMENT = "missingness_tilt_interval"


@dataclass(frozen=True)
class _TiltEvidence:
    """What the registry reads for the targeted tilt's intervals of one target.

    Parameters
    ----------
    rule : str
        The registry rule, as :func:`_tilt_evidence` composes it.
    fit : FitConfiguration or None
        The fit's configuration, without a tilt or a level, or ``None`` when unreadable.
    support : Support or None
        The support label of the fit's own estimate, or ``None`` when unreadable.
    """

    rule: str
    fit: FitConfiguration | None
    support: Any

    def reading(self, gamma: float, level: float) -> Resolution:
        """What the registry licenses for the interval at a nonzero ``gamma`` and ``level``."""
        from ..validation._interpretation import cap_tilt, resolve, tilt_width, without_columns

        fit = self.fit
        if fit is not None:
            # cap_tilt withdraws the reading of a fit with a width fault.
            fit = without_columns(replace(fit, tilt=gamma, level=level), tilt_width(self.support))
        reading = resolve(TILT_INTERVAL_INSTRUMENT, self.rule, fit)
        return cap_tilt(reading, self.support, gamma)

    def studied(self) -> StudiedTilts | None:
        """The gammas and levels the study of this kind of fit measured, if there is one."""
        from ..validation._interpretation import studied_tilts

        return studied_tilts(TILT_INTERVAL_INSTRUMENT, self.rule, self.fit, self.support)


def _tilt_evidence(result: TMLEResult, target: _TiltTarget, *, directed: bool) -> _TiltEvidence:
    """Compose the registry question of the targeted tilt's intervals of one target.

    The rule is the target's kind, ``level``, ``contrast``, ``conditional`` (``att`` and
    ``atc``), ``ratio``, ``natural_course``, ``par`` or ``paf``, followed by one feature per
    composition in this order: ``+continuous``, ``+multi_arm``, ``+cross_fit`` (the stacked
    report), ``+cv_evaluation``, ``+repeats``, ``+weighted``, ``+estimated_weights``,
    ``+clustered``, ``+stratified``, ``+targeting_variant`` (any update rule other than the
    default iterative logistic one) and ``+arm_direction``.  A rule no registered study
    covers reads descriptive.  Sample size, cross-fitting and a declared treatment mechanism
    are axes of the registered row's scope, read from the fit; no axis pins a learner, and an
    in-sample fit needs learners in the Donsker classes.  The interval's ``gamma`` and level
    are axes too, which :meth:`_TiltEvidence.reading` adds for each interval.
    """
    from ..validation._interpretation import fit_configuration

    data = result.data
    config = result.config
    if target.kind == "arm":
        parameter = target.parameter
        assert parameter is not None
        if parameter.conditions_on is not None:
            base = "conditional"
        elif parameter.versus is not None:
            base = "contrast"
        else:
            base = "level"
    else:
        base = target.kind
    features = [base]
    if data.family != "binomial":
        features.append("continuous")
    if not data.is_binary_treatment:
        features.append("multi_arm")
    if config.cross_fit:
        features.append("cv_evaluation" if config.cv_evaluation else "cross_fit")
    if len(result.repeats) > 1:
        features.append("repeats")
    # Constant weights fit the unweighted estimator.
    if data.is_weighted:
        features.append("weighted")
    if data.declares_estimated_weights:
        features.append("estimated_weights")
    if data.cluster is not None:
        features.append("clustered")
    if data.strata is not None:
        features.append("stratified")
    spec = config.targeting_spec
    if (
        spec.targeting != "iterative"
        or spec.fluctuation != "logistic"
        or spec.target_weights
        or spec.stopping != "relative"
        or spec.step_bound is not None
    ):
        # The fit's own update rule sets the starting point and, at gamma = 0, the row; a
        # study of the default update says nothing about another one.
        features.append("targeting_variant")
    if directed:
        features.append("arm_direction")
    try:
        fit = fit_configuration(result, target.name)
    except (AttributeError, KeyError, TypeError, ValueError):
        # An unreadable fit lies outside every restricted scope, so it reads descriptive.
        fit = None
    try:
        support = result[target.name].support
    except (AttributeError, KeyError, TypeError):
        support = None
    return _TiltEvidence("+".join(features), fit, support)


def _tilt_payload(
    result: TMLEResult,
    gamma: float | Sequence[float] | None,
    estimands: Sequence[str] | None,
    arm_gamma: Mapping[Any, float] | None,
    inputs: dict[int, TiltInputs] | None = None,
    *,
    withheld: list[bool] | None = None,
) -> dict[str, list[Any]]:
    """The columns of :func:`missingness_tilt`, after its refusals.

    ``inputs`` holds each draw's gamma-invariant tilt inputs by draw position; ``None``
    shares them across this call's grid only.
    """
    refusal = fit_wide_tilt_refusal(result)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    data = result.data

    tiltable = _tilt_targets(result)
    requested = tuple(estimands if estimands is not None else result.estimates)
    if estimands is not None:
        # Only an explicit request is refused. The default sweep skips whatever it cannot
        # tilt, such as a stratum alias, so asking for the whole report still returns the
        # tiltable part of it.
        for name in requested:
            conditional = stratum_refusal(result, name, "the MNAR tilt")
            if conditional is not None:
                raise CapabilityError.from_refusal(conditional)
            if known_score_fit(result) and parameter_stem(name) in ("att", "atc"):
                raise CapabilityError.from_refusal(known_score_reader_refusal("the MNAR tilt"))
        # A name the tilt cannot re-mix is refused even beside one it can, so an explicit
        # request is never answered in part.
        untiltable = [name for name in requested if name not in tiltable]
        if untiltable and len(untiltable) < len(requested):
            raise CapabilityError(
                f"estimands {untiltable} are not tiltable; the tilt applies to the parameters "
                f"{sorted(tiltable)} of this fit",
                reason=RefusalReason.INVALID_DECLARATION,
            )
    targets = tuple(tiltable[name] for name in requested if name in tiltable)
    if not targets:
        raise CapabilityError(
            "no tiltable estimands requested; the tilt applies to the parameters "
            f"{sorted(tiltable)} of this fit",
            reason=RefusalReason.INVALID_DECLARATION,
        )

    direction = _tilt_direction(data, arm_gamma)
    grid = DEFAULT_TILT_GRID if gamma is None else real_grid(gamma, "gamma")

    inferential = _interval_targets(result, targets)
    if inputs is None:
        inputs = {}

    rows: list[dict[str, Any]] = []
    for value in grid:
        targeted = (
            _targeted_tilt(result, inferential, value, direction, inputs) if value != 0.0 else {}
        )
        for target in targets:
            name = target.name
            estimate = result[name]
            if name in targeted:
                tilted = targeted[name]
                hide = tilted._withheld_tilt
                rows.append(
                    _row(
                        data,
                        value,
                        name,
                        tilted.psi,
                        {
                            "_withheld": hide,
                            "std_err": float("nan") if hide else tilted.std_error,
                            "ci_lower": float("nan") if hide else tilted.ci[0],
                            "ci_upper": float("nan") if hide else tilted.ci[1],
                        },
                        direction,
                    )
                )
                continue
            # Combined over the cross-fitting draws, as the fit's own report was. Each
            # draw has its own targeted Qbar and its own missingness mechanism, and the
            # tilt is a function of both, so a tilt read off one draw would sit at a
            # different level from the psi at gamma = 0 that the fit reported -- the curve
            # would step at its own origin. The median is taken on the estimate's
            # inference scale, the log scale for a ratio, as ``median_estimates`` takes it.
            center = float(
                np.median(
                    [
                        _tilted_value(result, repeat, target, value, direction)
                        for repeat in result.repeats
                    ]
                )
            )
            psi = float(np.exp(center)) if target.kind == "ratio" else center
            if value == 0.0:
                # The fit's own report.  The plug-in above matches it for the stacked
                # report; the fold-evaluated report of a conditional contrast averages fold
                # plug-ins with fold shares, which the whole-sample plug-in does not.
                psi = estimate.psi
                center = float(np.log(psi)) if target.kind == "ratio" else psi
            # A target with no targeted tilt keeps the diagnostic spread off gamma = 0.
            spread = _plugin_spread(estimate, psi, center, mar=value == 0.0)
            rows.append(_row(data, value, name, psi, spread, direction))

    # The gamma = 0 rows carry the fit's spread names and the others the plugin_ names,
    # so a frame that sweeps both has both sets of columns.
    columns: dict[str, None] = {}
    for row in rows:
        hide = row.pop("_withheld", False)
        if withheld is not None:
            withheld.append(bool(hide))
        columns.update(dict.fromkeys(row))
    nan = float("nan")
    return {key: [row.get(key, nan) for row in rows] for key in columns}


def _row(
    data: CausalData,
    value: float,
    name: str,
    psi: float,
    spread: Mapping[str, float],
    direction: Mapping[float, float],
) -> dict[str, Any]:
    """One row of the tilt frame."""
    return {
        "gamma": value,
        "estimand": name,
        "psi": psi,
        **spread,
        "is_mar": bool(value == 0.0),
        # The tilt each arm actually received, appended so the familiar columns stay where
        # they were. Without these the direction lives only in the call: a curve read back
        # off disk or handed to a plot could not say what it swept, and ``gamma`` alone is
        # a magnitude. Under the default direction they all equal ``gamma``, which is the
        # two-armed report saying that it tilted both arms alike.
        **{f"gamma[{data.arm_label(code)}]": value * direction[code] for code in data.arm_codes},
    }


def _targeted_tilt(
    result: TMLEResult,
    targets: Sequence[_TiltTarget],
    gamma: float,
    direction: Mapping[float, float],
    inputs: dict[int, TiltInputs] | None = None,
    *,
    point_only: bool = False,
) -> dict[str, Any]:
    """The targeted tilted estimate of each target at ``gamma``, combined over the draws.

    Each draw solves its own tilt fluctuation from its own targeted regression and
    mechanisms, and the draws combine by the rule the fit's report used
    (:func:`~cleverly.inference.influence.median_estimates`).  A solve that misses the
    fit's tolerance warns, as the fit's own targeting does.  ``inputs`` holds each draw's
    :class:`~cleverly.sensitivity._tilt_targeting.TiltInputs` by draw index; a caller that
    evaluates many ``gamma`` passes the same dict to every call, and a missing draw is built
    and added on first use.  ``point_only`` returns each target's
    :class:`~cleverly.sensitivity._tilt_targeting.TiltPoint` instead, for a fit of one draw.
    """
    if not targets:
        return {}
    if point_only and len(result.repeats) != 1:  # pragma: no cover - the caller checks
        raise ValueError("the point-only tilt reads a fit of one draw")
    per_repeat = []
    converged = True
    shared = {} if inputs is None else inputs
    for index, repeat in enumerate(result.repeats):
        if index not in shared:
            shared[index] = TiltInputs(result, repeat)
        estimates, solved = targeted_tilt_estimates(
            result, repeat, targets, gamma, direction, shared[index], point_only=point_only
        )
        per_repeat.append(estimates)
        converged = converged and solved
    if not converged:
        _warn(
            f"the tilt fluctuation at gamma = {gamma:g} did not reach the fit's tolerance "
            f"{result.config.targeting_spec.tol:g}; its estimates and intervals do not solve "
            "the tilted estimating equation exactly.",
            ConvergenceWarning,
            stacklevel=4,
        )
    if point_only:
        return per_repeat[0]
    combined = median_estimates(per_repeat)
    # The fit applies its arm leverage correction (X151-F5) to the combined draws, so the
    # combined tilted estimates take each reported estimate's record at the same step and the
    # tilt at zero reproduces the reported interval. The record keeps the fit's counts: the
    # tilt moves the response probabilities they read, and they are not recomputed.
    records = {name: result[name].leverage for name in combined}
    return {
        name: estimate if (record := records[name]) is None else apply_leverage(estimate, record)
        for name, estimate in combined.items()
    }


def _plugin_spread(
    estimate: ParameterEstimate, psi: float, center: float, *, mar: bool
) -> dict[str, float]:
    """The spread columns of a parameter that claims no interval off ``gamma = 0``.

    At ``gamma = 0`` the row is the fit's own report, so it carries the fit's spread under
    the names the fit's inference status gives.  At ``gamma != 0`` it carries the reported
    standard error on the estimate's inference scale, centred on the tilted point, under
    the ``plugin_`` names.  The reported influence curve is the MAR curve, and the tilted
    parameter has its own, so the spread is a diagnostic and not a confidence interval.
    """
    status = estimate.inference
    if mar:
        names = {key: spread_name(key, status) for key in _SPREAD_KEYS}
        low, high = estimate.plugin_interval
    else:
        names = {key: _DIAGNOSTIC_NAMES[key] for key in _SPREAD_KEYS}
        moved = replace(
            estimate, psi=psi, log_psi=center if estimate.scale == "ratio" else estimate.log_psi
        )
        low, high = moved.plugin_interval
    return {
        names["std_err"]: estimate.plugin_std_error,
        names["ci_lower"]: low,
        names["ci_upper"]: high,
    }


#: The inferential spread columns, in the order every tilt row publishes them.
_SPREAD_KEYS = ("std_err", "ci_lower", "ci_upper")


def _tilt_direction(data: CausalData, arm_gamma: Mapping[Any, float] | None) -> dict[float, float]:
    """The per-arm multipliers, keyed by arm *code* -- all ones unless declared.

    Keyed by code on the way out and by the user's own level on the way in, which is the
    convention every reported name follows: a caller writes ``{"low": 1.0, "high": 0.5}``
    and never sees ``0.0`` and ``2.0``.
    """
    codes = data.arm_codes
    if arm_gamma is None:
        return dict.fromkeys(codes, 1.0)
    levels = list(data.treatment_levels)
    direction: dict[float, float] = {}
    for label, multiplier in arm_gamma.items():
        matches = [index for index, level in enumerate(levels) if level == label]
        if not matches:
            raise ValueError(
                f"arm_gamma names {label!r}, which is not a level of "
                f"{data.treatment_name}; its levels are {levels}"
            )
        value = float(multiplier)
        if not np.isfinite(value):
            raise ValueError(
                f"arm_gamma multipliers must be finite; got {multiplier!r} for {label!r}"
            )
        direction[float(matches[0])] = value
    missing = [levels[int(code)] for code in codes if code not in direction]
    if missing:
        raise ValueError(
            f"arm_gamma must name every arm, and {missing} are missing. An arm left out "
            "would be tilted by the shared gamma after all, which is the assumption this "
            "keyword exists to state rather than inherit; pass 1.0 to say so."
        )
    return direction


def _tilted_value(
    result: TMLEResult,
    repeat: RepeatFit,
    target: _TiltTarget,
    gamma: float,
    direction: Mapping[float, float],
) -> float:
    """One parameter under one cross-fitting draw at tilt ``gamma``, on its inference scale.

    Reads the targeted ``Qbar`` and the missingness mechanism from the *same* draw, which
    is the whole reason :class:`~cleverly.estimators._nuisance.RepeatFit` holds them
    together: mixing one draw's regression with another's mechanism would produce a
    perfectly plausible number for a fit that never happened.

    Each branch repeats the arithmetic of the target that reported the parameter, on the
    tilted regressions in place of the targeted ones, so ``gamma = 0`` returns the
    reported value.  A ratio returns its logarithm, which is the scale the repeats are
    combined on.
    """
    data = result.data
    weights = data.weights
    scaler = repeat.nuisance.scaler
    if target.kind == "arm":
        assert target.parameter is not None
        return _tilted_arm_parameter(result, repeat, target.parameter, gamma, direction)
    if target.kind == "msm":
        return _tilted_msm(result, repeat, target, gamma, direction)
    if target.kind == "regime":
        arms = _tilted_arms(result, repeat, "regime", gamma, direction)
        assert repeat.nuisance.regimes is not None
        density = np.asarray(repeat.nuisance.regimes.values, dtype=float)
        levels = repeat.fluctuations["regime"].targeted.levels
        predictions = np.column_stack([arms[level] for level in levels])

        def regime_mean(code: float) -> float:
            mixture = np.einsum("ij,ij->i", density[:, :, int(code)], predictions)
            return float(np.average(mixture, weights=weights))

        assert target.code is not None
        if target.versus is None:
            return _unscale(scaler, regime_mean(target.code), "level")
        return _unscale(scaler, regime_mean(target.code) - regime_mean(target.versus), "difference")

    observed = (
        _tilted_natural_course(result, repeat, gamma, direction)
        if target.kind
        in {
            "natural_course",
            "par",
            "paf",
        }
        else None
    )
    if target.kind == "natural_course":
        assert observed is not None
        return _unscale(scaler, observed, "level")
    arms = _tilted_arms(result, repeat, target.group, gamma, direction)
    assert target.code is not None
    reference = float(np.average(arms[target.code], weights=weights))
    if target.kind == "par":
        assert observed is not None
        return _unscale(scaler, observed - reference, "difference")
    if target.kind == "paf":
        # On the scaled means, as the ``paf`` target computes it, and not unscaled.
        assert observed is not None
        return 1.0 - reference / observed
    # A ratio, on the scaled means as ``_ratio_contrasts`` reads them. The two helpers
    # refuse a mean the log cannot take, as the fit's own target does.
    assert target.versus is not None
    versus = float(np.average(arms[target.versus], weights=weights))
    log_ratio = log_ratio_influence if target.stem == "rr" else log_odds_ratio_influence
    zero = np.zeros(1)
    log_psi, _ = log_ratio(reference, zero, versus, zero)
    return log_psi


def _unscale(scaler: Any, value: float, scale: Literal["level", "difference"]) -> float:
    """Map a scaled mean or difference to the outcome's units, as ``finish`` does."""
    if scaler.is_identity:
        return value
    return scaler.unscale_level(value) if scale == "level" else scaler.unscale_difference(value)


def _tilted_arms(
    result: TMLEResult,
    repeat: RepeatFit,
    group: str,
    gamma: float,
    direction: Mapping[float, float],
) -> dict[float, FloatArray]:
    """The tilted full-population regression at every arm, on the scaled outcome.

    Every arm is reached by its code -- the column of the mechanism included, which is
    keyed by arm exactly as ``targeted.arms`` is -- rather than by position.
    """
    missingness = tilt_missingness(repeat.nuisance, result.config.missingness_bound)
    assert missingness is not None
    arms = repeat.nuisance.arms
    targeted = repeat.fluctuations[group].targeted
    return {
        arm: _tilted(targeted.arms[arm], missingness[:, arms.index(arm)], gamma * direction[arm])
        for arm in targeted.arms
    }


def _tilted_arm_parameter(
    result: TMLEResult,
    repeat: RepeatFit,
    parameter: ArmParameter,
    gamma: float,
    direction: Mapping[float, float],
) -> float:
    """An arm mean or a linear contrast of the arm means, on the reported scale."""
    data = result.data
    weights = data.weights
    scaler = repeat.nuisance.scaler
    arms = _tilted_arms(result, repeat, parameter.group, gamma, direction)
    if parameter.versus is None:
        return _unscale(scaler, float(np.average(arms[parameter.arm], weights=weights)), "level")
    contrast = arms[parameter.arm] - arms[parameter.versus]
    conditioning = parameter.conditions_on
    if conditioning is None:
        psi_scaled = float(np.average(contrast, weights=weights))
    else:
        # The ATT and ATC average the contrast over one arm only, so the arm indicator
        # multiplies the observation weights -- and which arm that is differs per
        # contrast for the ATT, which is why it is read off the parameter.
        indicator = np.asarray(data.treatment == conditioning, dtype=float)
        psi_scaled = float(np.average(contrast, weights=weights * indicator))
    return _unscale(scaler, psi_scaled, "difference")


def _tilted_natural_course(
    result: TMLEResult,
    repeat: RepeatFit,
    gamma: float,
    direction: Mapping[float, float],
) -> float:
    r"""The tilted natural-course mean on the scaled outcome.

    .. math::

        \hat\psi_\gamma = P_n\bigl[\pi(A, W)\,\bar Q^*(A, W)
          + \{1 - \pi(A, W)\}\,\operatorname{expit}\{\operatorname{logit}\bar Q^*(A, W)
          + \gamma_A\}\bigr]

    It reads the natural-course fluctuation's regression at the received arm and the
    mechanism at the received arm, which is the column the natural-course clever
    covariate divides by.  The plug-in replaces the empirical ``Delta Y`` of the observed
    rows by its regression, :math:`\pi \bar Q^*`, so the curve passes through the
    reported estimate at :math:`\gamma = 0`.  The two forms estimate one functional, and
    they differ by :math:`P_n[\Delta\{Y - \bar Q^*(A, W)\}]`, which does not depend on
    :math:`\gamma`.  The regression form is the other curve shifted by that constant.
    """
    data = result.data
    missingness = tilt_missingness(repeat.nuisance, result.config.missingness_bound)
    assert missingness is not None
    arms = repeat.nuisance.arms
    treatment = np.asarray(data.treatment, dtype=float)
    realised = np.zeros(treatment.shape[0], dtype=float)
    shift = np.zeros(treatment.shape[0], dtype=float)
    for column, arm in enumerate(arms):
        mask = treatment == arm
        realised[mask] = missingness[mask, column]
        shift[mask] = gamma * direction[arm]
    prediction = np.asarray(repeat.fluctuations["natural_course"].targeted.observed, dtype=float)
    tilted = np.where(
        shift == 0.0,
        prediction,
        realised * prediction + (1.0 - realised) * expit(logit(prediction) + shift),
    )
    return float(np.average(tilted, weights=data.weights))


def _tilted_msm(
    result: TMLEResult,
    repeat: RepeatFit,
    target: _TiltTarget,
    gamma: float,
    direction: Mapping[float, float],
) -> float:
    """One working-model coefficient, projected from the tilted arm regressions.

    The projection is :func:`~cleverly.msm.solve_projection` on the outcome's own scale,
    with the fitted design, weights and link, as
    :func:`~cleverly.inference.influence.msm_coefficients` solves it.  The tilt moves the
    counterfactual regression row by row, and the projection is then fixed.
    """
    msm = repeat.nuisance.msm
    assert msm is not None and target.code is not None
    scaler = repeat.nuisance.scaler
    arms = _tilted_arms(result, repeat, "msm", gamma, direction)
    levels = repeat.fluctuations["msm"].targeted.levels
    predictions = scaler.unscale_levels(np.column_stack([arms[level] for level in levels]))
    fit = solve_projection(msm.design, msm.weights, predictions, result.data.weights, str(msm.link))
    return float(fit.beta[int(target.code)])


def _tilted(targeted: FloatArray, observed_probability: FloatArray, gamma: float) -> FloatArray:
    """Mix the observed-data regression with a logit-tilted version for the missing."""
    if gamma == 0.0:
        return np.asarray(targeted, dtype=float)
    missing_mean = expit(logit(targeted) + gamma)
    return np.asarray(
        observed_probability * targeted + (1.0 - observed_probability) * missing_mean,
        dtype=float,
    )


#: The request ``tipping_gamma`` refuses on a fit that supplies no inference, named as the
#: caller writes it.  The raise and the argument-aware capability row both use it.
_TIPPING_INTERVAL_OPERATION = "tipping_gamma(use_ci=True)"


@dataclass(frozen=True)
class TippingClaim:
    """What ``tipping_gamma(use_ci=True)`` claims about the confidence limits it read.

    Parameters
    ----------
    span : tuple of float
        The lowest and highest gamma whose limits the returned value speaks for.
    level : float
        The confidence level of the limits.
    reading : Resolution
        The first unlicensed reading in the span, or a licensed one when there is none.
    studied : StudiedTilts or None
        What the study of this kind of fit measured, or ``None`` when no study covers it.
    causes : TiltCauses or None
        Why a covered fit's span is not licensed, or ``None`` when no study covers the fit.
    """

    span: tuple[float, float]
    level: float
    reading: Resolution
    studied: StudiedTilts | None
    causes: TiltCauses | None


def tipping_claim(
    result: Any,
    estimand: str | None,
    tipping: float | None,
    search: tuple[float, float],
    *,
    directed: bool = False,
) -> TippingClaim | None:
    """The span of limits a returned tipping value speaks for, and what the registry licenses.

    ``tipping_gamma`` returns the crossing nearest zero on either side, so a crossing ``g`` also
    claims that no limit between ``-|g|`` and ``|g|`` inside the search crosses. No crossing
    claims that of the whole search. The covered gammas form a range and
    :func:`~cleverly.validation._interpretation.cap_tilt` treats every unmeasured gamma in it
    alike, and withdraws all of them or none for the outcome model's width, so the ends of the
    span and one unmeasured gamma inside it decide for the whole span.

    Parameters
    ----------
    result : Any
        A fitted result the interval search admits.
    estimand : str or None
        The searched name; ``None`` reads the one estimand the tilt re-mixes, else ``ate``,
        as the assessment facade substitutes.
    tipping : float or None
        The value the search returned.
    search : tuple of float
        The lower and upper tilt it searched.
    directed : bool
        Whether the call passed ``arm_gamma``.

    Returns
    -------
    TippingClaim or None
        The claim. ``None`` for a returned zero, which reads the fit's own interval and no
        tilted limit, and for a name the tilt does not re-mix.
    """
    if tipping == 0.0:
        return None
    targets = _tilt_targets(result)
    if estimand is None:
        names = [name for name in result.estimates if name in targets]
        estimand = names[0] if len(names) == 1 else "ate"
    target = targets.get(estimand)
    if target is None:
        return None
    lower, upper = (float(bound) for bound in search)
    if tipping is not None:
        reach = abs(float(tipping))
        lower, upper = max(lower, -reach), min(upper, reach)
    level = 1.0 - float(result.config.alpha_sig)
    evidence = _tilt_evidence(result, target, directed=directed)
    studied = evidence.studied()
    probes = [value for value in (lower, upper) if value != 0.0]
    inside = None if studied is None else studied.unmeasured_between(lower, upper)
    if inside is not None:
        probes.append(inside)
    readings = [evidence.reading(value, level) for value in probes]
    return TippingClaim(
        span=(lower, upper),
        level=level,
        reading=next((item for item in readings if not item.licensed), readings[0]),
        studied=studied,
        causes=None if studied is None else studied.causes(probes, level),
    )


def tipping_interval_reading(
    result: Any,
    estimand: str | None,
    tipping: float | None,
    search: tuple[float, float],
    *,
    directed: bool = False,
) -> Resolution | None:
    """What the registry licenses for the limits ``tipping_gamma(use_ci=True)`` read.

    Parameters
    ----------
    result : Any
        A fitted result the interval search admits.
    estimand : str or None
        The searched name, as :func:`tipping_claim` resolves it.
    tipping : float or None
        The value the search returned.
    search : tuple of float
        The lower and upper tilt it searched.
    directed : bool
        Whether the call passed ``arm_gamma``.

    Returns
    -------
    Resolution or None
        The reading of the span :func:`tipping_claim` states, or ``None`` where it has none.
    """
    claim = tipping_claim(result, estimand, tipping, search, directed=directed)
    return None if claim is None else claim.reading


def tipping_interval_refusal(result: Any, estimand: str | None) -> Refusal | None:
    """Why ``tipping_gamma(use_ci=True)`` cannot follow an interval for ``estimand``.

    The interval search follows the confidence limit of the targeted tilt, which an arm
    mean, a linear contrast, ``rr``, ``or``, ``ey_obs``, ``par`` and ``paf`` carry off
    ``gamma = 0`` on the fits :func:`~cleverly.sensitivity._tilt_targeting.tilt_interval_exclusion`
    admits.  A regime mean, an MSM coefficient, and every parameter of an excluded fit
    keep the diagnostic spread there, so the search has no limit to follow and the point
    search answers.  ``None`` for a name the tilt does not re-mix, which the call refuses
    later with the list of the names it does, and for a parameter whose own status supplies
    no inference, which the call refuses by that status.

    Parameters
    ----------
    result : Any
        A fitted result that the fit-wide tilt rules admit.
    estimand : str or None
        The requested name.

    Returns
    -------
    Refusal or None
        The refusal, or ``None`` when the interval search can run or another rule answers.
    """
    if estimand is None or fit_wide_tilt_refusal(result) is not None:
        return None
    target = _tilt_targets(result).get(estimand)
    if target is None:
        return None
    excluded = tilt_interval_exclusion(result)
    if excluded is None and target.kind in INFERENTIAL_KINDS:
        return None
    reason = (
        excluded
        if excluded is not None
        else "the tilted curve of a regime mean or an MSM coefficient is not derived here"
    )
    if excluded is None and not result[estimand].supplies_inference:
        return None
    message = (
        f"{_TIPPING_INTERVAL_OPERATION} follows a confidence limit, and the tilt of "
        f"{estimand!r} claims no interval at gamma != 0: {reason}. Its spread off "
        "gamma = 0 is the MAR standard error centred on the tilted point, a diagnostic "
        "published under the plugin_ names."
    )
    alternative = f"Call tipping_gamma(result, {estimand!r}) for the point search."
    if "doubly robust" in reason:
        # No method gives this interval, so no roadmap item tracks it; only the point stands.
        return Refusal(RefusalReason.INFERENCE_GAP, message, alternative=alternative)
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP, message, alternative=alternative, roadmap="X57"
    )


def _resolve_tipping_estimand(result: Any, estimand: str | None, *, strict: bool = True) -> str:
    """The parameter a ``tipping_gamma`` call that names ``estimand`` searches.

    A named estimand is returned as given.  ``None`` resolves by the rule the sensitivity
    facade applies to every operation that answers for one parameter
    (:func:`~cleverly.assessment._default_estimand_candidates`): a reported ``"ate"``
    wins, otherwise the sole parameter the tilt re-mixes.  A fit with none falls back to
    ``"ate"``, which the request refusals then answer with the names the tilt does
    re-mix.  Several leave a choice only the caller can make.

    Parameters
    ----------
    result : Any
        A fitted result.
    estimand : str or None
        The requested name, or ``None``.
    strict : bool
        Whether several candidates raise.  ``False`` returns ``"ate"`` there, for a
        reader that only describes a request the gates have already settled.

    Returns
    -------
    str
        The name the search runs on.

    Raises
    ------
    CapabilityError
        When ``strict`` and ``estimand`` is ``None`` on a fit with several candidates.
    """
    if estimand is not None:
        return estimand
    from ..assessment import _default_estimand_candidates

    candidates = _default_estimand_candidates(result, _tilt_target_names(result))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1 and strict:
        raise CapabilityError.from_refusal(
            Refusal(
                RefusalReason.INVALID_DECLARATION,
                "tipping_gamma answers for one estimand, and this fit reports no 'ate' and "
                f"several parameters the tilt re-mixes: {list(candidates)}.",
                alternative=f"Name one, for example tipping_gamma(result, {candidates[0]!r}).",
            )
        )
    return "ate"


def _target_null(target: _TiltTarget, result: Any) -> float | None:
    """The value at which ``target``'s conclusion changes, or ``None`` for a level.

    A difference is null at 0 and a ratio at 1.  A mean has no null of its own: the
    conclusion about ``ey1`` changes at whatever threshold the caller cares about.  An arm
    parameter is a contrast when its :class:`ArmParameter` names the arm it is taken
    against; :attr:`_TiltTarget.versus` is not set for that kind.  Of a working model, only
    the treatment term of :meth:`~cleverly.msm.MSM.linear` and its interactions are
    contrasts, because only that design names the treatment ``a``.
    """
    if target.kind == "ratio":
        return 1.0
    if target.kind in ("par", "paf"):
        return 0.0
    if target.kind == "arm":
        assert target.parameter is not None
        return 0.0 if target.parameter.versus is not None else None
    if target.kind == "regime":
        return 0.0 if target.versus is not None else None
    if target.kind == "msm":
        msm = result.repeats[0].nuisance.msm
        term = dict(msm.labels)[target.code]
        linear = bool(getattr(msm, "linear", False))
        return 0.0 if linear and (term == "a" or term.startswith("a:")) else None
    return None


def tipping_null_refusal(result: Any, estimand: str | None) -> Refusal | None:
    """Why a ``tipping_gamma`` call needs an explicit ``null_hypothesis``.

    ``None`` when the parameter has a null of its own, and for a name the tilt does not
    re-mix, which the call refuses later with the names it does.

    Parameters
    ----------
    result : Any
        A fitted result that the fit-wide tilt rules admit.
    estimand : str or None
        The requested name, or ``None`` for the parameter a bare call resolves to.

    Returns
    -------
    Refusal or None
        The refusal for a level, otherwise ``None``.
    """
    if fit_wide_tilt_refusal(result) is not None:
        return None
    name = _resolve_tipping_estimand(result, estimand, strict=False)
    target = _tilt_targets(result).get(name)
    if target is None or _target_null(target, result) is not None:
        return None
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"tipping_gamma searches for the tilt at which {name!r} crosses its null, and "
        f"{name!r} is a level, not a contrast, so it has no null of its own.",
        alternative=(
            f"Pass the threshold that matters, e.g. tipping_gamma(result, {name!r}, "
            "null_hypothesis=0.5)."
        ),
    )


def tipping_null(result: Any, estimand: str | None, null_hypothesis: float | None) -> float | None:
    """The value a ``tipping_gamma`` call searches for a crossing of.

    An explicit ``null_hypothesis`` is returned as given.  Unset, it is the parameter's own
    null: 0 for a difference, ``par`` and ``paf``, 1 for ``rr`` and ``or``.  ``None`` for a
    level, which :func:`tipping_null_refusal` refuses, and for a name the tilt does not
    re-mix.  The call, its capability row and the combined report all read this one rule.

    Parameters
    ----------
    result : Any
        A fitted result.
    estimand : str or None
        The requested name, or ``None`` for the parameter a bare call resolves to.
    null_hypothesis : float or None
        The caller's value, or ``None``.

    Returns
    -------
    float or None
        The null, or ``None`` when the parameter has none.
    """
    if null_hypothesis is not None:
        return float(null_hypothesis)
    if fit_wide_tilt_refusal(result) is not None:
        return None
    name = _resolve_tipping_estimand(result, estimand, strict=False)
    target = _tilt_targets(result).get(name)
    return None if target is None else _target_null(target, result)


#: The coarse probe count of the tipping search, and the count whose spacing is the finest
#: the refinement descends to: the dense grid the search used to evaluate whole.
_COARSE_PROBES = 65
_FINEST_PROBES = 1025
#: ``max |expit''|``, which bounds the curvature of every tilted regression in its gamma.
_EXPIT_CURVATURE = 1.0 / (6.0 * np.sqrt(3.0))
#: The factor that covers the targeting step's own movement with gamma.
_TARGETING_SLACK = 2.0
#: The factor on the largest coarse second difference that the measured curvature floor
#: takes, beside the analytic one.
_MEASURED_SLACK = 2.0
#: An interval is refined when its nearer end lies within this many widths of the largest
#: secant slope nearby, the heuristic rule of :func:`_first_crossing`.
_SECANT_WIDTHS = 4.0


def _probe_grid(lower: float, upper: float, magnitudes: Sequence[float], count: int) -> FloatArray:
    """``count`` points over the search and over each magnitude's logit transition range.

    A multiplier reparameterizes gamma, so each magnitude gets its own grid over the range
    where its tilt moves the regression; outside +/-40 on that effective scale expit is at
    floating-point saturation.
    """
    parts = [np.linspace(lower, upper, count), np.asarray([0.0])]
    for magnitude in magnitudes:
        transition_lower = max(lower, -40.0 / magnitude)
        transition_upper = min(upper, 40.0 / magnitude)
        if transition_lower < transition_upper:
            parts.append(np.linspace(transition_lower, transition_upper, count))
    return np.unique(np.concatenate(parts))


def _finest_spacing(lower: float, upper: float, magnitudes: Sequence[float]) -> float:
    """The finest spacing of the dense grid: :data:`_FINEST_PROBES` over each range."""
    spans = [upper - lower]
    for magnitude in magnitudes:
        transition_lower = max(lower, -40.0 / magnitude)
        transition_upper = min(upper, 40.0 / magnitude)
        if transition_lower < transition_upper:
            spans.append(transition_upper - transition_lower)
    return min(spans) / (_FINEST_PROBES - 1)


def _tilt_points(
    result: Any,
    target: _TiltTarget,
    values: Sequence[float],
    direction: Mapping[float, float],
    arm_gamma: Mapping[Any, float] | None,
    inputs: dict[int, TiltInputs],
) -> list[TiltPoint]:
    """The tilted point of ``target`` at each gamma, as :func:`missingness_tilt` reports it.

    A target with its own targeted tilt on a fit of one draw is solved without its
    interval.  Any other reads the rows :func:`missingness_tilt` builds.  At ``gamma = 0``
    the point is the fit's own estimate, as in the curve; its ``parts`` stay the solved
    tilt's, which only the curvature floor's surrogate reads.
    """
    import narwhals as nw

    if len(result.repeats) != 1 or not _interval_targets(result, [target]):
        frame = nw.from_native(
            _tilt_frame(
                result, tuple(values), estimands=[target.name], arm_gamma=arm_gamma, inputs=inputs
            ),
            eager_only=True,
        )
        return [TiltPoint(float(value)) for value in frame["psi"]]
    reported = float(result[target.name].psi)
    points = []
    for value in values:
        point = _targeted_tilt(result, [target], float(value), direction, inputs, point_only=True)[
            target.name
        ]
        points.append(replace(point, psi=reported) if value == 0.0 else point)
    return points


def _curvature_bound(
    result: Any,
    target: _TiltTarget,
    null: float,
    direction: Mapping[float, float],
    inputs: dict[int, TiltInputs],
) -> tuple[float, Callable[[TiltPoint], float]] | None:
    """A curvature floor in gamma for a function that crosses 0 where the point crosses
    ``null``, and that function, or ``None`` where no floor is derived.

    The floor is a heuristic, not a bound.  It is derived at the starting mechanism and
    outcome regression, but the targeting step solves the tilted (q, p) again at each gamma,
    and on small fits with much missingness the measured curvature exceeds it (X176-F4
    review: 2x to 230x on laws of 200 to 300 rows with half the outcomes missing).
    :func:`_first_crossing` therefore takes the larger of it and the measured coarse
    curvature.

    Each tilted arm regression is ``pi Q + (1 - pi) expit(logit Q + m gamma)``, whose second
    derivative in gamma is at most ``(1 - pi) m^2 max|expit''|``, and whose first is at most
    ``(1 - pi) |m| / 4``.  A target that is linear in the arm means (an arm mean or contrast,
    ``ey_obs``, ``par``) inherits the weighted sum.  A ratio crosses ``c`` where
    ``m1 - c m0`` crosses 0, an odds ratio where ``m1 (1 - m0) - c m0 (1 - m1)`` does, and
    ``paf`` where ``(1 - c) ey_obs - m_ref`` does, each with a positive factor between them,
    so their floors follow from the arm means'.  :data:`_TARGETING_SLACK` stands in for the
    targeting step's movement with gamma, which has no derived bound.  A conditional
    contrast, a fit of several draws or of fold-evaluated estimates, and a target without a
    targeted tilt get no floor.
    """
    if len(result.repeats) != 1 or not _interval_targets(result, [target]):
        return None
    if 0 not in inputs:
        inputs[0] = TiltInputs(result, result.repeats[0])
    shared = inputs[0]
    if shared.folds is not None:
        return None
    weights = shared.weights / float(np.sum(shared.weights))
    unobserved = 1.0 - np.asarray(shared.mechanism, dtype=float)
    multiplier = np.array([direction[arm] for arm in shared.arms], dtype=float)
    share = weights @ unobserved
    curvature = _TARGETING_SLACK * _EXPIT_CURVATURE * multiplier**2 * share
    slope = _TARGETING_SLACK * np.abs(multiplier) * share / 4.0
    rows = np.arange(shared.received.size)
    natural = float(
        _TARGETING_SLACK
        * _EXPIT_CURVATURE
        * (weights @ (unobserved[rows, shared.received] * multiplier[shared.received] ** 2))
    )
    scale = float(result.repeats[0].nuisance.scaler.range)
    column = shared.column

    def linear(point: TiltPoint) -> float:
        return point.psi - null

    kind = target.kind
    if kind == "arm":
        parameter = target.parameter
        assert parameter is not None
        if parameter.conditions_on is not None:
            return None
        bound = curvature[column[parameter.arm]]
        if parameter.versus is not None:
            bound += curvature[column[parameter.versus]]
        return scale * float(bound), linear
    if kind == "natural_course":
        return scale * natural, linear
    if kind == "par":
        return scale * (natural + float(curvature[column[target.code]])), linear
    if kind == "paf":

        def fraction(point: TiltPoint) -> float:
            whole, base = point.parts
            return (1.0 - null) * whole - base

        # ``paf``, ``rr`` and ``or`` need a binary outcome, whose scale is 1.
        reference = float(curvature[column[target.code]])
        return abs(1.0 - null) * natural + reference, fraction
    if kind == "ratio":
        one = float(curvature[column[target.code]])
        zero = float(curvature[column[target.versus]])
        if target.stem == "rr":

            def risk(point: TiltPoint) -> float:
                arm, versus = point.parts
                return arm - null * versus

            return one + abs(null) * zero, risk

        def odds(point: TiltPoint) -> float:
            arm, versus = point.parts
            return arm * (1.0 - versus) - null * versus * (1.0 - arm)

        cross = 2.0 * float(slope[column[target.code]]) * float(slope[column[target.versus]])
        bound = one + abs(null) * zero + abs(null - 1.0) * (one + cross + zero)
        return bound, odds
    return None


def _nearby_slopes(secants: FloatArray) -> FloatArray:
    """The largest absolute secant slope over each coarse interval and its two neighbours.

    A symmetric dip has ends of equal value, so its own secant is flat; its neighbours'
    slopes are what say that the curve is moving there.
    """
    nearby = secants.copy()
    nearby[1:] = np.maximum(nearby[1:], secants[:-1])
    nearby[:-1] = np.maximum(nearby[:-1], secants[1:])
    return nearby


def _measured_floor(
    curvature: tuple[float, Callable[[TiltPoint], float]],
    coarse: FloatArray,
    points: Sequence[TiltPoint],
    finest: float,
) -> tuple[float, Callable[[TiltPoint], float]]:
    """The analytic floor, raised to :data:`_MEASURED_SLACK` times the largest second
    difference of the surrogate over the coarse grid.

    Triples with a non-finite value, or a spacing below the finest, are left out: the
    latter would read the solver's tolerance as curvature.
    """
    bound, surrogate = curvature
    values = np.array([surrogate(point) for point in points], dtype=float)
    steps = np.diff(coarse)
    with np.errstate(invalid="ignore", divide="ignore"):
        slopes = np.diff(values) / steps
        seconds = 2.0 * np.abs(np.diff(slopes)) / (steps[:-1] + steps[1:])
    usable = np.isfinite(seconds) & (steps[:-1] >= finest) & (steps[1:] >= finest)
    if np.any(usable):
        bound = max(bound, _MEASURED_SLACK * float(np.max(seconds[usable])))
    return bound, surrogate


def _first_crossing(
    evaluate: Callable[[Sequence[float]], list[TiltPoint]],
    null: float,
    lower: float,
    upper: float,
    magnitudes: Sequence[float],
    curvature: tuple[float, Callable[[TiltPoint], float]] | None,
) -> float | None:
    """The detected crossing of ``null`` nearest gamma = 0, or ``None``.

    An arm-specific direction can make a contrast nonmonotone even though each arm mean is
    monotone, so two crossings can share an interval whose ends have the same sign.  The
    search used to evaluate a dense grid (spacing :func:`_finest_spacing`) to find them.  It
    now evaluates a coarse grid and bisects, down to that spacing, only an interval where a
    crossing can hide.  Two heuristic rules say where.  The curvature floor (the point
    search only) is the larger of :func:`_curvature_bound` and twice the largest second
    difference of the coarse grid; it lets the curve reach the null between ends that do not
    when the nearer end lies within ``M h^2 / 8`` of it.  The secant rule fires where the
    ends lie within four interval-widths of the largest secant slope nearby, and is the only
    rule of the interval search, which follows a confidence limit.  An interval whose ends
    cross is bisected too, down to that spacing, so that a crossing nearer 0 inside it is
    found first, as the dense grid found it.  Intervals are visited outward from 0 on both
    sides, and none farther than a crossing already found is refined.  A bracket at the
    finest spacing is refined by ``brentq`` to ``xtol = 1e-4``.
    """
    from scipy import optimize

    finest = _finest_spacing(lower, upper, magnitudes) * (1.0 + 1e-9)
    coarse = _probe_grid(lower, upper, magnitudes, _COARSE_PROBES)
    points = evaluate(tuple(float(value) for value in coarse))
    deviations = np.array([point.psi - null for point in points], dtype=float)
    widths = np.diff(coarse)
    with np.errstate(invalid="ignore"):
        secants = np.abs(np.diff(deviations)) / widths
    nearby = _nearby_slopes(np.where(np.isfinite(secants), secants, 0.0))
    if curvature is not None:
        curvature = _measured_floor(curvature, coarse, points, finest)

    def deviation(value: float) -> float:
        return evaluate([value])[0].psi - null

    def hides(left: TiltPoint, right: TiltPoint, width: float, slope: float) -> bool:
        low = min(abs(left.psi - null), abs(right.psi - null))
        if low <= _SECANT_WIDTHS * width * slope:
            return True
        if curvature is None:
            return False
        bound, surrogate = curvature
        ends = (surrogate(left), surrogate(right))
        return not all(np.isfinite(ends)) or min(map(abs, ends)) <= bound * width**2 / 8.0

    def refine(a: float, b: float, left: TiltPoint, right: TiltPoint, slope: float) -> float | None:
        da, db = left.psi - null, right.psi - null
        width = b - a
        if np.isfinite(da) and np.isfinite(db):
            if da == 0.0 or db == 0.0:
                return a if (da == 0.0 and (db != 0.0 or abs(a) <= abs(b))) else b
            own = abs(db - da) / width
            if np.sign(da) != np.sign(db):
                if width <= finest:
                    try:
                        return float(optimize.brentq(deviation, a, b, xtol=1e-4, maxiter=100))
                    except (ValueError, RuntimeError):  # pragma: no cover - no sign change
                        return None
                # Wider than the dense grid's spacing: a crossing nearer 0 can share it, so
                # bisect, and the half whose ends agree is refined only where one can hide.
            elif width <= finest or not hides(left, right, width, max(slope, own)):
                return None
            slope = max(slope, own)
        elif width <= finest:
            # A non-finite end at the finest spacing is skipped, as the dense grid skipped it.
            # An exact zero beside it is lost here, which the dense grid kept; it needs a
            # non-finite neighbour at every level down, which no tilt seen so far has.
            return None
        middle = 0.5 * (a + b)
        centre = evaluate([middle])[0]
        halves = [(a, middle, left, centre), (middle, b, centre, right)]
        if b <= 0.0:
            halves.reverse()
        for low, high, low_point, high_point in halves:
            found = refine(low, high, low_point, high_point, slope)
            if found is not None:
                return found
        return None

    order = sorted(range(widths.size), key=lambda i: min(abs(coarse[i]), abs(coarse[i + 1])))
    best: float | None = None
    for i in order:
        near = min(abs(coarse[i]), abs(coarse[i + 1]))
        if best is not None and near >= abs(best):
            break
        found = refine(
            float(coarse[i]), float(coarse[i + 1]), points[i], points[i + 1], float(nearby[i])
        )
        if found is not None and (best is None or abs(found) < abs(best)):
            best = found
    return best


def tipping_gamma(
    result: TMLEResult,
    estimand: str | None = None,
    *,
    null_hypothesis: float | None = None,
    search: tuple[float, float] = (-8.0, 8.0),
    use_ci: bool = False,
    arm_gamma: Mapping[Any, float] | None = None,
) -> float | None:
    """The tilt at which the conclusion tips.

    Returns the detected crossing with the smallest ``|gamma|`` at which the estimate
    crosses ``null_hypothesis``, which defaults to the parameter's own null: 0 for a
    difference, ``par`` and ``paf``, and 1 for ``rr`` and ``or``.  A level (an arm mean,
    ``ey_obs``, a regime mean, an MSM intercept or modifier term) has no null of its own,
    so the call refuses it until ``null_hypothesis`` names the threshold.
    Returns ``None`` if the search detects no crossing. Reporting this single number is
    usually more informative than the whole curve: it converts "is MAR plausible?"
    into "would the unobserved outcomes have to differ by *this much*?".

    With ``arm_gamma=`` the number is the magnitude at which that *direction* tips the
    conclusion, which is what makes one scalar still meaningful when the arms are tilted
    by different amounts.

    Refuses first by ``fit_wide_tilt_refusal``, the table :func:`missingness_tilt`
    reads, because it searches over that same tilt.  The capability row quotes the same
    sentence.

    ``use_ci=True`` follows the confidence limit of the targeted tilt, which the arm means,
    contrasts, ratios, ``ey_obs``, ``par`` and ``paf`` of an ordinary ``TMLE`` fit carry
    off ``gamma = 0``.  It refuses a regime mean, an MSM coefficient and every parameter of
    a fit the targeted tilt excludes, whose spread there is a diagnostic, so the search has
    no confidence limit to follow.  ``use_ci=False``, the default, searches the point
    estimate and answers for every parameter the tilt re-mixes.

    Parameters
    ----------
    result : TMLEResult
        A fitted result with missing outcomes.
    estimand : str or None
        Alias to search over.  ``None`` takes a reported ``"ate"``, otherwise the one
        parameter the tilt re-mixes, and refuses a fit that leaves several.
    null_hypothesis : float or None
        The value the conclusion is said to tip at.  ``None`` takes the parameter's own
        null, and refuses a level, which has none.
    search : tuple of float
        Lower and upper tilt the search brackets. The pair must be increasing and
        contain zero. The search evaluates a coarse grid, with extra resolution for the
        declared arm-specific tilt magnitudes, and bisects an interval whose ends do not
        cross only where a crossing can hide inside it, down to the finest spacing of the
        dense grid the search used to evaluate whole.  Two heuristic rules decide where:
        a secant-slope rule, and for the point search of an arm mean or contrast,
        ``ey_obs``, ``par``, ``paf``, ``rr`` and ``or`` a curvature floor as well.  A
        crossing the coarse grid brackets is bisected the same way before it is solved.
    use_ci : bool
        Whether to tip when the confidence limit reaches the null rather than the
        point estimate. Follows the targeted tilt's limit, and refused for a parameter
        whose spread off ``gamma = 0`` is a diagnostic and not a confidence limit.
        The value also claims that no limit nearer zero, on either side, crosses, and
        ``None`` claims it of the whole ``search``. The registered study covers those limits
        only at 95% and ``gamma`` from -1 to 2 for the estimates and settings it
        measured. Otherwise the tipping value is descriptive, and the combined assessment
        row says so. A returned 0 reads the fit's own interval alone.
    arm_gamma : mapping of level to float, or None
        One multiplier per arm, as :func:`missingness_tilt` accepts.

    Returns
    -------
    float or None
        The nearest detected tilt at which the conclusion crosses its null, or ``None``
        when the search detects no crossing.
    """
    refuse_augmented_trial(result, "tipping_gamma", "bound")
    refuse_continuous_survival(result, "tipping_gamma")
    refusal = fit_wide_tilt_refusal(result)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    import narwhals as nw

    estimand = _resolve_tipping_estimand(result, estimand)

    lower_search, upper_search = (float(bound) for bound in search)
    if (
        not np.isfinite(lower_search)
        or not np.isfinite(upper_search)
        or not lower_search <= 0.0 <= upper_search
        or lower_search == upper_search
    ):
        raise ValueError(
            "search must be a finite, increasing (lower, upper) pair that contains gamma=0; "
            f"got {search!r}"
        )
    if use_ci:
        interval = tipping_interval_refusal(result, estimand)
        if interval is not None:
            raise CapabilityError.from_refusal(interval)
    if use_ci and estimand in result.estimates:
        # A parameter whose status supplies no inference has no confidence limit at any
        # gamma, so the status names the refusal before the first tilt.
        refuse_inference(
            result.estimates[estimand].inference, operation=_TIPPING_INTERVAL_OPERATION
        )
    if null_hypothesis is None:
        level = tipping_null_refusal(result, estimand)
        if level is not None:
            raise CapabilityError.from_refusal(level)
    # A name the tilt does not re-mix has no null; the first tilt refuses it with the names
    # it does, so the placeholder is never compared with anything.
    resolved_null = tipping_null(result, estimand, null_hypothesis)
    null_hypothesis = 0.0 if resolved_null is None else resolved_null

    # Every evaluation of the search reads the same draws, so their gamma-invariant inputs
    # are built once for the baseline, the probe grid and every root evaluation.
    inputs: dict[int, TiltInputs] = {}

    baseline_row = nw.from_native(
        _tilt_frame(result, [0.0], estimands=[estimand], arm_gamma=arm_gamma, inputs=inputs),
        eager_only=True,
    )
    field = "psi"
    if use_ci:
        low = float(baseline_row["ci_lower"][0])
        high = float(baseline_row["ci_upper"][0])
        if low <= null_hypothesis <= high:
            return 0.0
        # Follow the limit between the baseline interval and the null. Its signed
        # distance crosses zero exactly when that limit reaches the null.
        field = "ci_lower" if null_hypothesis < low else "ci_upper"
    baseline = float(baseline_row[field][0]) - null_hypothesis
    if baseline == 0.0:
        return 0.0

    target = _tilt_targets(result)[estimand]
    direction = _tilt_direction(result.data, arm_gamma)
    null = float(null_hypothesis)

    def evaluate(values: Sequence[float]) -> list[TiltPoint]:
        # The interval search reads a confidence limit, so it takes the full rows; the point
        # search reads the estimate alone.
        if use_ci:
            frame = nw.from_native(
                _tilt_frame(
                    result,
                    tuple(values),
                    estimands=[estimand],
                    arm_gamma=arm_gamma,
                    inputs=inputs,
                ),
                eager_only=True,
            )
            return [TiltPoint(float(value)) for value in frame[field]]
        return _tilt_points(result, target, values, direction, arm_gamma, inputs)

    curvature = None if use_ci else _curvature_bound(result, target, null, direction, inputs)
    return _first_crossing(
        evaluate,
        null,
        lower_search,
        upper_search,
        sorted({abs(value) for value in direction.values() if value != 0.0}),
        curvature,
    )
