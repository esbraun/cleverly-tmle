r"""Positivity and overlap diagnostics.

Positivity -- every unit having some chance of either treatment given ``W`` -- is the
assumption that fails quietly.  Unlike confounding, it leaves a visible fingerprint
in the estimated propensity scores, and unlike model misspecification it is not
fixed by a better learner: if no treated unit resembles a given control unit, no
estimator can say what would have happened to that control unit under treatment.

What to look at, in order of how much it tells you:

**Kish weight concentration.**  Kish's equivalent count,
:math:`(\sum_i \omega_i)^2 / \sum_i \omega_i^2` for
:math:`\omega_i = 1/g(W_i)` in the treated arm, describes how concentrated those
nonnegative weights are.  A value of 40 out of 500 treated units deserves attention,
but it is not estimator information or the sample size behind the standard error.

**Weight concentration.**  The share of total nonnegative diagnostic weight held by the
largest few weights.  It excludes the residual, so it is not a share of the realised
estimating equation or influence.

**Truncation load.**  How many propensity scores were clipped, and how far.  Truncation
trades variance for potential second-order bias.  It regularises the finite-sample
procedure, but it does not change the requested estimand.  A large clipped fraction
means that the estimate is sensitive to this regularisation in regions with limited
fitted overlap.

Observation weights are folded into :math:`\omega_i` rather than reported separately,
because the diagnostic should describe their joint weight profile with the mechanism
factor.  Their separately computed Kish ratios do not in general multiply.  For the
weighting profile on its own -- and for the
estimand statement that goes with it -- see
:meth:`~cleverly.data.CausalData.weight_report` and :mod:`cleverly.data.weighting`.

Use :func:`truncation_curve` to see how much the answer actually moves as the
truncation bound changes -- a flat curve is reassuring in a way that no single
diagnostic can be.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._continuous_survival_family import is_continuous_survival, refuse_continuous_survival
from .._refusal import Refusal, RefusalReason
from .._summary import Detail, Summary, check_detail
from .._support import support_conditions
from .._trial_family import refuse_augmented_trial
from .._typing import BoolArray, FloatArray
from .._warnings import suppressed
from ..data.known_mechanism import divides_by_declaration, moved_known_values_refusal
from ..data.validate import MISSING_OUTCOME_DECLARATION
from ..data.weighting import (
    ScoreLoadRow,
    effective_sample_size,
    score_load_row,
    top_weight_share,
    validate_score_loads,
    weighted_load_ratio,
)
from ..estimators._nuisance import KnownPropensity
from ..estimators._treatment_policy import evaluation_bound_refusal
from ..estimators.composite import composite_state
from ..estimators.direct_effect import targeted_rows
from ..estimators.targeting import build_submodel
from ..estimators.tmle import _retarget_repeat, _treatment_inputs
from ..exceptions import CapabilityError, DataError, OutcomeTailWarning
from ..inference.influence import median_estimates
from ..riesz._refusals import DIRECT_NO_PROPENSITY
from ..targets import TARGETS, parameter_stem
from ..targets.population_intervention import (
    NATURAL_COURSE_SUPPORT_REFUSAL,
    OBSERVED_LAW_NUISANCE_REFUSAL,
    is_observed_law_fit,
)
from ..utils.bounds import CONDITIONAL_GROUPS, g_bounds_for
from ..utils.frames import emit_frame

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..estimators._nuisance import NuisanceEstimates
    from ..estimators.base import TMLEResult
    from ..fluctuation.submodel import Submodel

__all__ = ["PositivityReport", "positivity_report", "truncation_curve"]

#: Quantiles reported for the propensity distribution in each arm.
_QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)

#: Thresholds at which the mass of extreme propensity scores is reported.
_THRESHOLDS = (0.01, 0.025, 0.05, 0.1)

#: The truncated share above which the overlap tier reads ``strain``.
STRAIN_SHARE = 0.01
#: The truncated share above which the overlap tier reads ``serious``.
SERIOUS_SHARE = 0.05
#: The effective share below which another probability in the weights earns the reading.
#: It reports and never grades.
MECHANISM_ESS_SHARE = 0.6


@dataclass(frozen=True)
class OverlapGrade:
    """The tier of an overlap check and the branch whose sentence reports it.

    Parameters
    ----------
    tier : {"adequate", "strain", "serious"}
        The graded tier, :attr:`PositivityReport.severity`.
    branch : str
        Which sentence reports it: the tier's own, or ``"mechanism_capped"`` or
        ``"mechanism_concentrated"`` when another probability in the weights fired.
    fraction : float
        The truncated share of the treatment probability the tier read, the marginal one
        or a group's when that group's is larger.
    limits : tuple of float
        The limits that share was capped at.
    group : str or None
        The group whose limits these are, or ``None`` for the fit's own.
    mechanism : str or None
        The other probability that fired, on a mechanism branch.
    """

    tier: Literal["adequate", "strain", "serious"]
    branch: str
    fraction: float
    limits: tuple[float, float]
    group: str | None
    mechanism: str | None = None


class GroupScoreLoadRow(ScoreLoadRow):
    """One equation's descriptive absolute residual-multiplier concentration.

    The ten shared concentration keys come from
    :class:`~cleverly.data.weighting.ScoreLoadRow`.  What a target-group row adds is the
    propensity bound that group was held to and how much of the mechanism that bound moved,
    neither of which an intervention row has: a regime, shift or tilt is described by the
    policy it declares rather than by an arm-level truncation interval.

    There is deliberately no draw count here.  A group row is held by a
    :class:`PositivityReport`, which records :attr:`PositivityReport.n_repeats` once for the
    whole fit, and a second copy on every row is a second place for it to disagree with the
    first.  The intervention rows carry their own because the reports that hold them do not
    have such a field.
    """

    lower_bound: float
    upper_bound: float
    clipped_count: float
    clipped_fraction: float


#: The derived denominators the clever covariate divides by: ``g_a(W) pi_a(W)`` when the
#: outcome can be missing, ``g_a(W) q_z(a, W)`` for a controlled direct effect, and the
#: three-factor product when a controlled direct effect also has missing outcomes.  Each is
#: a *product of separately truncated factors* rather than a fitted or targeted mechanism of
#: its own, which is why they are named once here: the report has to treat them differently
#: from the rows that were held to a single bound.
JOINT_MECHANISM = "P(A=a,Delta=1|W)"
JOINT_INTERMEDIATE = "P(A=a,Z=z|W)"
JOINT_MISSING_INTERMEDIATE = "P(A=a,Delta=1,Z=z|W)"
#: The composite mechanisms of a declared missing treatment, without and with ``delta=``:
#: the probability of the composite indicator ``Delta_A * Delta * 1{A = a}``.
COMPOSITE_TREATMENT = "P(A=a,Delta_A=1|W)"
COMPOSITE_MECHANISM = "P(A=a,Delta_A=1,Delta=1|W)"
#: The treatment observation factor of a declared missing treatment.
TREATMENT_OBSERVATION = "P(Delta_A=1|W)"

#: Which derived row a fit reports, keyed by ``(an observation mechanism was fitted, an
#: intermediate density was, a treatment observation mechanism was)``.  The two derived
#: facts below come from this one table, so a further composition is one entry rather than
#: three edits that have to agree.  A missing treatment with an intermediate is refused
#: before any fit, so it has no entry.
_COMPOSED_ROWS: dict[tuple[bool, bool, bool], str] = {
    (True, False, False): JOINT_MECHANISM,
    (False, True, False): JOINT_INTERMEDIATE,
    (True, True, False): JOINT_MISSING_INTERMEDIATE,
    (False, False, True): COMPOSITE_TREATMENT,
    (True, False, True): COMPOSITE_MECHANISM,
}

#: The conditioning sets of a per-arm outcome-adaptive design, without and with baseline
#: strata. Such a fit regresses every factor on ``Qbar(a, W)`` (and ``S``), not on ``W``,
#: so its product is the composite indicator's probability given that design.
_DESIGN_CONDITIONS = ("Qbar(a,W)", "Qbar(a,W),S")


def _on_design(name: str, condition: str) -> str:
    """A derived row's name with the per-arm design in place of ``W`` as the condition."""
    return name.replace("|W)", f"|{condition})")


#: The derived rows of a per-arm outcome-adaptive fit, keyed by the row they replace and
#: the design's conditioning set. A controlled direct effect has no per-arm design.
_DESIGN_ROWS: dict[tuple[str, str], str] = {
    (name, condition): _on_design(name, condition)
    for key, name in _COMPOSED_ROWS.items()
    if not key[1]
    for condition in _DESIGN_CONDITIONS
}

#: The derived rows of a missing treatment, which also report the share of unit-arm cells
#: below the propensity floor -- the scale R ``drtmle``'s ``tolg`` floors the product at.
_COMPOSITE_ROWS = frozenset(
    {COMPOSITE_TREATMENT, COMPOSITE_MECHANISM}
    | {
        design
        for (name, _), design in _DESIGN_ROWS.items()
        if name in (COMPOSITE_TREATMENT, COMPOSITE_MECHANISM)
    }
)

#: How many ``[nuisance_bound, 1]`` factors stand beside ``g`` in each derived row.
_COMPOSED_NUISANCE_FACTORS = {name: sum(key) for key, name in _COMPOSED_ROWS.items()} | {
    design: sum(key)
    for key, name in _COMPOSED_ROWS.items()
    for (base, _), design in _DESIGN_ROWS.items()
    if base == name
}

_COMPOSED_MECHANISMS = frozenset(_COMPOSED_ROWS.values()) | frozenset(_DESIGN_ROWS.values())

#: The target groups whose clever covariate really divides by ``g_a(W) pi_a(W) q_z(a, W)``
#: -- :func:`~cleverly.fluctuation.submodel.mean_submodel`, ``regime_submodel`` and
#: ``msm_submodel`` all build ``1 / (g * pi * pz)`` arm by arm.  The rest do not, and a
#: derived row would name a denominator they never form: ``att`` and ``atc`` divide by
#: ``P(A = a)`` in place of ``g_a`` and reweight the reference arm by the propensity odds,
#: ``ipsi`` discards the propensity outright, and ``mtp`` divides by a density ratio.
#: ``att`` and ``atc`` also read ``g_bounds_conditional`` where it applies, which is a
#: second bound this row does not quote.  A fit that targets none of the groups below
#: therefore reports its factor rows and no product.
_COMPOSED_GROUPS = frozenset({"mean", "regime", "msm"})

#: What each excluded group divides by instead, so that the omission explains itself.  A
#: silently absent row reads exactly like a fit with nothing to report, which is the one
#: thing it must not be confused with: the reader cannot tell "your denominator is fine"
#: from "this diagnostic does not cover your estimand" unless the report says which.
_COMPOSED_EXCLUSIONS: dict[str, str] = {
    "att": "P(A=a) rather than g(W), and reweights the reference arm by the propensity odds",
    "atc": "P(A=a) rather than g(W), and reweights the other arm by the propensity odds",
    "ipsi": "a tilted mechanism that discards the propensity",
    "mtp": "a density ratio rather than an arm probability",
}


@dataclass(frozen=True)
class PositivityReport:
    """Overlap diagnostics for a fitted TMLE.

    Parameters
    ----------
    propensity_quantiles : dict of str to dict of float to float
        Quantiles of ``g(W)``, overall and within each treatment arm.
    tail_mass : dict of float to dict of str to float
        Fraction of units with ``g(W)`` below each threshold, and above its mirror.
    effective_sample_size : dict of str to dict of str to float
        Kish ESS of the inverse-probability weights per arm, bounded at ``bounds``, with
        the nominal arm size alongside for comparison. On an ATT or ATC fit these are not
        the weights the estimate used (1 for the focal arm and the propensity odds for the
        other).
    weight_share : dict of str to dict of str to float
        Share of the total weight held by the largest 1% and 5% of weights.
    truncated : dict of str to float
        Count and fraction of propensity scores clipped by the truncation bounds, and
        the most extreme untruncated value.
    clever_covariate_max : dict of str to float
        Largest reconstructed absolute clever-covariate value per targeted estimand
        family.  This is a covariate-scale diagnostic, not a score contribution or an
        observation's influence on the estimate.
    group_score_load : dict of str to GroupScoreLoadRow
        Absolute residual-multiplier concentration for each targeted family.  A row holds
        fourteen keys: ``equation``, ``n_total``, ``n_targeted``, ``effective``,
        ``targeted_ratio``, ``total_ratio``, ``top_1pct``, ``top_5pct``, ``max_load``,
        ``zero_load``, ``lower_bound``, ``upper_bound``, ``clipped_count`` and
        ``clipped_fraction``.  It carries no draw count, which
        :attr:`PositivityReport.n_repeats` records once for the whole fit.  The fitted
        fluctuation retains ``abs(w_i * h_ij)`` on the
        exact rows and with the exact weights used to evaluate each score equation.  This
        report computes one Kish concentration ratio per column over its rows with a nonzero
        load (:func:`~cleverly.data.weighting.weighted_load_ratio`), then retains the most
        concentrated column and names it under ``equation``.  Every metric in a group row
        comes from that one column.  It never sums columns with different units.

        ``effective`` is the Kish-equivalent row count of that absolute load.  It is a
        descriptive concentration index.  It is not the estimator's information, actual
        influence, or the sample size used for its standard error.  ``targeted_ratio``
        divides it by the rows in the fitted score mask.  ``total_ratio`` divides it by
        the full data row count, so outcome missingness and intermediate selection remain
        visible.  The two top shares, ``max_load``, and ``zero_load`` describe the same
        selected column.

        ``n_targeted`` counts rows in the fitted score mask, including a row whose selected
        equation has a structural zero.  It does not count nonzero residual contributions.

        ``lower_bound``, ``upper_bound``, ``clipped_count``, and ``clipped_fraction``
        describe the treatment-mechanism bound used by that group.  ATT and ATC therefore
        report ``g_bounds_conditional`` rather than the marginal bound.

        The groups that reach this table through
        :meth:`~cleverly.assessment.DiagnosticsFacade.support` are ``mean``, ``att``,
        ``atc`` and ``msm``.  A regime, shift or incremental fit gets its own support
        report from that method instead and so gets no row here; ``regime`` and ``ipsi``
        appear only when :func:`positivity_report` is called directly.  ``mtp`` never
        appears at all, because ``policies=`` needs a continuous treatment and this report
        refuses one.
    group_score_load_omissions : dict of str to str
        Machine-readable reasons an exact group diagnostic or one of its components could
        not be reported.  Exact score-weight loads are never reconstructed from a generic
        submodel, and clipping for a targeted treatment mechanism is unavailable unless
        its fitted clipping mask was retained.
    bounds : tuple of float
        Truncation bounds the fit applied to the treatment mechanism: ``g_bounds``, or
        ``g_bounds_conditional`` when every reported estimate is an ATT or ATC (ignoring
        ``ipsi`` and ``natural_course``, which read no bounded propensity). ``truncated``,
        ``effective_sample_size`` and ``weight_share`` read the same pair.
    n : int
        Number of observations the diagnostics were computed over.
    mechanisms : dict of str to dict of str to float
        Overlap for the *other* denominators in the clever covariate:
        ``P(Delta = 1 | A, W)`` when outcomes are missing, and ``P(Z = z | A, W)`` for a
        controlled direct effect.  Every row carries the same nine keys: ``min``, ``q01``,
        ``q05`` and ``median`` of the mechanism as fitted; ``clipped`` and
        ``clipped_fraction`` for the cells the bound moved; and ``ess_ratio``,
        ``top_1pct`` and ``top_5pct`` for the load the weights leave behind.  Empty when
        neither applies.

        The three load measures are taken over the weights the estimating equation
        actually forms: the *bounded* mechanism at each unit's realised arm, times that
        unit's observation weight, over the rows whose residual it multiplies.  They are
        on the same scale as the propensity's :attr:`effective_sample_size` and
        :attr:`weight_share`, and fold in the design for the same reason those do, so the
        two tables can be read side by side.

        These deserve reporting for exactly the reason ``g`` does: they enter the
        estimating equation as a denominator, so a value near zero can give one
        observation a large residual multiplier.  Unlike ``g`` they are one-sided -- only
        the approach to zero matters -- and they are easy to overlook, because a fit can
        have perfectly
        healthy propensity overlap and still be resting on a handful of rows that were
        very unlikely to be observed at all.

        **A derived row reports the complete denominator** for a missing-outcome fit
        (``P(A=a,Delta=1|W)``), a controlled direct effect (``P(A=a,Z=z|W)``), or both at
        once (``P(A=a,Delta=1,Z=z|W)``).  The ``z`` in those names is the level the fit
        targets, which the factor row beside them states outright.  It is not a further
        fitted mechanism and it was never held to a bound of its own: the estimator
        truncates each factor separately and multiplies.  So its ``min`` and quantiles
        stay on the untruncated product, as the fitted rows' do, while its ``clipped``
        counts the cells where *any* factor moved -- which is the truncation this
        denominator underwent, and which a comparison of the two products would miss
        wherever a zero in one factor hides a clip in another.  A per-arm outcome-adaptive
        fit regresses each factor on ``Qbar(a, W)``, so its row names that design as the
        condition: ``P(A=a,Delta=1|Qbar(a,W))``, with ``,S`` added under baseline strata.

        The derived row is the reason this table exists.  Each factor can look
        comfortable on its own while their product concentrates the weight, because the
        denominator factors multiply.  That does not imply their Kish ratios multiply.
        Only the product is what the clever covariate divides by.
        It describes the fit's **marginal-mean** estimands -- the ``ey`` family, its
        contrasts, a regime, and a marginal structural model.  A fit that targets none of
        those gets its factor rows and no product row, because an ATT or ATC covariate
        divides by ``P(A = a)`` rather than ``g_a(W)`` and an incremental one drops the
        propensity entirely.
    composed_excluded : tuple of str
        Targeted groups the derived row does not describe, on a fit that has the factors
        to build one.  Empty when every targeted group forms the product, and empty when
        no factor stands beside ``g`` at all, because then there is no derived row for any
        group to be outside of.

        This is here so the omission explains itself.  A silently absent row reads exactly
        like a fit with nothing to report, and those are the two readings that must never
        be confused: one says the denominator is healthy, the other says this diagnostic
        does not cover the estimand asked for.  :meth:`summary` names these groups and
        what each divides by instead.
    nuisance_bound : float
        The lower bound applied to the *fitted* mechanisms above.  A derived row has no
        single such bound -- see :meth:`_bound_label`.
    simplex_deviation : float
        Largest ``|sum_a g(a | W) - 1|`` across rows *after* truncation, and ``0`` for a
        two-armed fit, where the complement form preserves the sum exactly.

        Non-zero is expected rather than alarming: with more than two arms the bounds are
        applied arm by arm and deliberately **not** renormalised, because rescaling a row
        back onto the simplex can push a column below the floor and so undo the only
        thing truncation is for.  The number is reported because it is the size of that
        deliberate inconsistency, and a large value says the bounds are binding hard --
        which is a positivity finding, not a bookkeeping one.  It does not bias the
        plug-in: the plug-in averages targeted predictions and contains no mechanism at
        all.

    n_repeats : int
        Cross-fitting draws the fit combined. Everything else here describes
        the **first** of them, because overlap is a property of one fitted
        mechanism and a combination of draws would describe one no estimate came from.
    backend : str or None
        Dataframe backend :meth:`to_frame` returns when ``data`` is omitted.
    treatment_mechanism : {"estimated", "known"}
        Whether ``g(W)`` is an estimate or the mechanism the data declares known.  A known
        mechanism never moves under the fitted bounds, because the fit refuses a bound pair
        that would move it.
    """

    propensity_quantiles: dict[str, dict[float, float]]
    tail_mass: dict[float, dict[str, float]]
    effective_sample_size: dict[str, dict[str, float]]
    weight_share: dict[str, dict[str, float]]
    truncated: dict[str, float]
    clever_covariate_max: dict[str, float]
    bounds: tuple[float, float]
    n: int
    mechanisms: dict[str, dict[str, float]] = field(default_factory=dict)
    composed_excluded: tuple[str, ...] = ()
    nuisance_bound: float = 0.0
    simplex_deviation: float = 0.0
    #: How many cross-fitting draws the fit combined. Everything above describes the
    #: **first** of them, and this is here so a reader knows that.  Overlap is a property
    #: of one fitted mechanism, and combining ``R`` propensity vectors would produce a
    #: perfectly good estimate of ``g`` that is nonetheless not the object any reported
    #: ``psi`` was computed from -- a different aggregation from the one the estimates use,
    #: under the same heading.  The draws share the data and differ only in the split, so
    #: their overlap is near identical in practice; when it is not, that is itself worth
    #: seeing rather than averaging away.
    n_repeats: int = 1
    #: Name of the dataframe backend the fit's data arrived in, so that
    #: :meth:`to_frame` honours "results come back in the backend you passed in"
    #: without a caller having to thread the container back in by hand.
    backend: str | None = None
    group_score_load: dict[str, GroupScoreLoadRow] = field(default_factory=dict)
    #: A fluctuation without exact per-column absolute score weights is omitted rather
    #: than reconstructed from a submodel that might not be the one the fit used (for
    #: example under fold-specific targeting).
    group_score_load_omissions: dict[str, str] = field(default_factory=dict)
    treatment_mechanism: str = "estimated"

    def to_frame(self, data: Any = None) -> Any:
        """Propensity quantiles as a tidy frame.

        Parameters
        ----------
        data : Any
            A dataframe or fitted container whose backend to match. ``None`` uses
            :attr:`backend`.

        Returns
        -------
        dataframe
            One row per ``(arm, quantile)`` of the treatment mechanism.
        """
        rows: list[tuple[str, float, float]] = [
            (group, quantile, value)
            for group, quantiles in self.propensity_quantiles.items()
            for quantile, value in quantiles.items()
        ]
        payload = {
            "group": [row[0] for row in rows],
            "quantile": [row[1] for row in rows],
            "propensity": [row[2] for row in rows],
        }
        return emit_frame(payload, data, backend=self.backend)

    def _bound_label(self, name: str) -> str:
        """How a mechanism row was truncated, as text a message can print.

        A derived row is the only kind with **more than one** bound: the estimator clips
        each factor separately and multiplies them, so naming any one alone -- which both
        call sites used to do, always ``nuisance_bound`` -- quotes a bound that row was
        never held to.  How many it names comes from
        :data:`_COMPOSED_NUISANCE_FACTORS`, so a further composition does not need a
        second place to agree with.
        """
        if name in _COMPOSED_MECHANISMS:
            nuisance_factors = _COMPOSED_NUISANCE_FACTORS[name]
            tail = " x ".join(f"[{self.nuisance_bound:.4g}, 1]" for _ in range(nuisance_factors))
            return f"[{self.bounds[0]:.4g}, {self.bounds[1]:.4g}] x {tail}, factor by factor"
        return f"[{self.nuisance_bound:.4g}, 1]"

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the overlap check.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"short"`` prints the tables, the notes and the reading. ``"full"`` adds the
            equation names, the largest correction-step weights and the limits of each
            other probability.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``, ``notes``
            and ``reading`` hold the same content as data.
        """
        from ._positivity_summary import positivity_summary

        return positivity_summary(self, check_detail(detail))

    @property
    def severity(self) -> Literal["adequate", "strain", "serious"]:
        """Which tier this report's own thresholds place the fit in.

        Returns
        -------
        {"adequate", "strain", "serious"}
            The tier behind :meth:`verdict`, for a caller that must branch on it.
        """
        return self._grade().tier

    def verdict(self) -> str:
        """The reading of the check: one sentence on what the cap means for the estimate.

        Returns
        -------
        str
            The summary's reading.
        """
        reading = self.summary().reading
        assert reading is not None
        return reading

    def _grade(self) -> OverlapGrade:
        """Decide the tier and the branch that reports it, in one place.

        A reader reads :meth:`verdict`; the combined assessment row reads
        :attr:`severity`.  Both come from here because the alternative is what shipped:
        the aggregate row re-derived its own thresholds and so reported ``passed`` for a
        fit this method called a serious positivity problem.  No caller outside this
        method may restate the numbers below.

        **The effective-sample-size ratio is reported and never graded.**  A Kish ratio
        is a descriptive quantity with no derived cutoff, so a tier keyed on it would be
        a house convention presented as a finding, and a reader would take ``passed`` as
        a positivity clearance this package cannot give.  The summary states the share
        instead, and the analyst judges it against the question.  What is graded is the
        truncated fraction, which is not a judgement about the data: it counts the rows
        the fit clipped at a bound the caller configured, and therefore identifies where
        the score used a bounded rather than fitted mechanism value.

        The **group** quantity from :attr:`group_score_load` is a different descriptive
        object: concentration of ``abs(w_i * h_ij)`` in one fitted score equation.  It is
        stated separately, never pooled with arm or mechanism ESS, and adds no tier or
        threshold.

        Returns
        -------
        OverlapGrade
            The tier, the branch whose sentence reports it, and the numbers it read.
        """
        fraction = float(self.truncated["fraction"])
        limits = (float(self.bounds[0]), float(self.bounds[1]))
        group: str | None = None
        for name, load in self.group_score_load.items():
            group_fraction = float(load["clipped_fraction"])
            if np.isfinite(group_fraction) and group_fraction > fraction:
                fraction = group_fraction
                limits = (float(load["lower_bound"]), float(load["upper_bound"]))
                group = name
        for name, stats in self.mechanisms.items():
            # Checked before the propensity tier, because this is the failure a reader
            # is least likely to be looking for: overlap in `g` can be immaculate while
            # the estimate rests on a few rows that were very unlikely to be observed.
            # Two triggers, one of which only reports.  A clipped fraction is truncation
            # and grades like the propensity's.  A low mechanism effective sample size
            # earns the *sentence*, because a reader who never sees the number cannot
            # weigh it, but it does not move the tier -- grading it would be the invented
            # cutoff this report refuses to apply to the propensity.
            #
            # A derived row's clipped cells are the union over its factors, and its
            # propensity factor is the one the branch below already reports -- accurately,
            # and against the curve that can move it.  So a derived row earns its sentence
            # on joint leverage only, which is the one thing neither its factor rows nor
            # the propensity branch can show.  Each factor's own clipping still triggers
            # on that factor's own row.
            composed = name in _COMPOSED_MECHANISMS
            clipped = not composed and stats["clipped_fraction"] > STRAIN_SHARE
            if clipped or stats["ess_ratio"] < MECHANISM_ESS_SHARE:
                tier: Literal["adequate", "strain", "serious"] = (
                    "serious"
                    if fraction > SERIOUS_SHARE
                    else "strain"
                    if fraction > STRAIN_SHARE or clipped
                    else "adequate"
                )
                return OverlapGrade(
                    tier,
                    "mechanism_capped" if clipped else "mechanism_concentrated",
                    fraction,
                    limits,
                    group,
                    name,
                )
        if fraction > SERIOUS_SHARE:
            return OverlapGrade("serious", "serious", fraction, limits, group)
        if fraction > STRAIN_SHARE:
            return OverlapGrade("strain", "strain", fraction, limits, group)
        return OverlapGrade("adequate", "adequate", fraction, limits, group)

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from ._positivity_summary import positivity_repr

        return positivity_repr(self)


def positivity_report(result: TMLEResult) -> PositivityReport:
    """Compute overlap diagnostics for a fitted TMLE.

    Two arms and more than two are reported by separate functions rather than one
    parameterised by arm count, because the *questions* differ.  With two arms there is
    one propensity and overlap is symmetric: ``g`` near zero and ``g`` near one are the
    same problem seen from either arm, and the interesting split is treated versus
    control.  With more there is no single margin and no mirror -- each arm has its own
    denominator, which has to be reported and truncated in its own right.  Collapsing
    the two into one function would mean picking definitions that read oddly in both.

    A **continuous** treatment is refused rather than given a third branch.  Every field
    of :class:`PositivityReport` is per arm -- quantiles of ``g(a | W)``, tail mass,
    effective sample size, weight share -- and a dose has none, so the report would come
    back empty with a ``simplex_deviation`` of ``1.0`` computed from a zero-column
    mechanism: the largest value the field can take, reported as a finding.  The question
    a shift fit actually has to answer is about the *density ratio* at the shifted dose,
    which :func:`~cleverly.interventions.check_policy_support` answers.

    Parameters
    ----------
    result : TMLEResult
        A fitted result.

    Returns
    -------
    PositivityReport
        Overlap read off the stored nuisance fits, without refitting.

    Raises
    ------
    CapabilityError
        If the fit estimated no treatment mechanism. A missing-outcome
        ``NaturalCourseMean`` fit has no propensity for an arm-wise support report to
        read; inspect the missingness row of ``diagnostics.nuisance_models()`` instead.
    DataError
        If the treatment is continuous, which has no per-arm propensity either.
    """
    _refuse_unreportable(result)
    if result.data.is_binary_treatment:
        return _binary_positivity_report(result)
    return _multi_arm_positivity_report(result)


def _refuse_unreportable(result: Any) -> None:
    """Raise the refusals of :func:`positivity_report` without computing the report.

    :func:`~cleverly.plotting.overlap` needs only these: an augmented-trial or
    continuous-time survival fit, a fit that estimated no treatment mechanism, and a
    continuous treatment.

    Parameters
    ----------
    result : TMLEResult
        A fitted result.

    Raises
    ------
    CapabilityError
        If the fit estimated no treatment mechanism.
    DataError
        If the treatment is continuous.
    """
    refuse_augmented_trial(result, "positivity_report", "report")
    refuse_continuous_survival(result, "positivity_report")
    if getattr(result.nuisance, "riesz", None) is not None:
        raise CapabilityError.from_refusal(DIRECT_NO_PROPENSITY)
    if is_observed_law_fit(result):
        raise CapabilityError.from_refusal(OBSERVED_LAW_NUISANCE_REFUSAL)
    if not result.nuisance.fits_treatment:
        raise CapabilityError.from_refusal(NATURAL_COURSE_SUPPORT_REFUSAL)
    if result.data.is_continuous_treatment:
        raise DataError(
            f"{result.data.treatment_name} is continuous, so there is no per-arm "
            "propensity to tabulate and this report has no rows to fill. A shift's "
            "positivity question is whether the density ratio g(a - delta | W) / "
            "g(a | W) stays bounded, not whether an arm probability does.",
            reason=RefusalReason.DIFFERENT_ESTIMAND,
            alternative=(
                "check_policy_support answers it, which res.diagnostics.support() reaches "
                "for a fit that declared policies=. Reaching this report instead means none "
                "were declared. With delta= or intermediate= there is a mechanism in the "
                "denominator as well, and it is the one bound this axis actually has: "
                "res.diagnostics.truncation_curve(mechanism=True) sweeps it."
            ),
        )


def _design_rows(result: TMLEResult) -> np.ndarray | None:
    """The phase-two rows of a two-phase fit, which recorded the treatment; else ``None``.

    The other rows hold fill values and weight zero, and the learners never saw them, so
    every overlap measure reads the phase-two rows only.
    """
    record = getattr(result.data, "two_phase", None)
    return None if record is None else np.asarray(record.phase_two, dtype=bool)


def _report_bounds(result: TMLEResult) -> tuple[float, float]:
    """The bound pair the report's headline, unit count and arm weights read.

    ``config.g_bounds``, unless every reported group that reads a bounded propensity (all but
    ``ipsi`` and ``natural_course``) is ``att`` or ``atc``: then no reported estimate applied
    ``g_bounds``, and the report reads the ``g_bounds_conditional`` those groups applied
    (X177-F5).
    """
    policy = getattr(result.nuisance.reduced, "treatment_policy", None)
    if policy is not None:
        return policy.working_bounds
    groups = [group for group in result.fluctuations if group not in ("ipsi", "natural_course")]
    if groups and all(group in CONDITIONAL_GROUPS for group in groups):
        return result.config.g_bounds_conditional
    return result.config.g_bounds


def _binary_positivity_report(result: TMLEResult) -> PositivityReport:
    """Overlap for a two-armed treatment, in terms of the single propensity ``g(W)``."""
    data = result.data
    bounds = _report_bounds(result)
    propensity = result.nuisance.propensity
    rows = _design_rows(result)
    keep = slice(None) if rows is None else rows
    raw = propensity.arm(1.0)[keep]
    # Each arm is the rows that recorded it.  A row with a missing treatment is in neither,
    # so the control arm is ``A == 0`` rather than the complement of the treated rows.
    treated = (data.treatment == 1.0)[keep]
    control = (data.treatment == 0.0)[keep]

    quantiles: dict[str, dict[float, float]] = {
        "overall": {q: float(np.quantile(raw, q)) for q in _QUANTILES},
        "treated": {q: float(np.quantile(raw[treated], q)) for q in _QUANTILES},
        "control": {q: float(np.quantile(raw[control], q)) for q in _QUANTILES},
    }

    tail_mass = {
        threshold: {
            "below": float(np.mean(raw < threshold)),
            "above": float(np.mean(raw > 1.0 - threshold)),
        }
        for threshold in _THRESHOLDS
    }

    # Both denominators come out of the one truncation the estimator applies, rather than
    # from a clip written here and a complement written beside it.  The two forms agree
    # only while the bound pair is symmetric.
    truncation = propensity.truncate(bounds)
    # The overlap distribution and projection count describe the input.
    # Inverse weights describe the closing equation.
    working, _ = _treatment_inputs(result.nuisance, result.config, result.fluctuations)
    bounded = (truncation.values if working is result.nuisance else working.propensity.values)[keep]
    row_weights = np.asarray(data.weights, dtype=float)[keep]
    ess: dict[str, dict[str, float]] = {}
    share: dict[str, dict[str, float]] = {}
    for arm, mask, weights in (
        ("treated", treated, 1.0 / bounded[:, propensity.column_for(1.0)]),
        ("control", control, 1.0 / bounded[:, propensity.column_for(0.0)]),
    ):
        arm_weights = weights[mask] * row_weights[mask]
        ess[arm] = {
            "n": float(mask.sum()),
            "effective": _kish_ess(arm_weights),
            "ratio": _kish_ess(arm_weights) / float(mask.sum()) if mask.any() else float("nan"),
        }
        share[arm] = {
            "top_1pct": top_weight_share(arm_weights, 0.01),
            "top_5pct": top_weight_share(arm_weights, 0.05),
        }

    clipped = truncation.units[keep]
    if propensity.simplex:
        # On the simplex the control denominator is the complement of ``g1``, so the most
        # extreme value is the nearer of ``g1`` to zero and to one.
        inside = raw[~clipped]
        most_extreme = float(min(inside.min(), 1.0 - inside.max())) if inside.size else float("nan")
    else:
        # Off the simplex each column is its own denominator and is clipped on its own, so
        # the most extreme value is the smallest untruncated cell of either column.
        cells = np.asarray(propensity.values, dtype=float)[keep][~truncation.clipped[keep]]
        most_extreme = float(cells.min()) if cells.size else float("nan")

    group_score_load, group_omissions = _group_score_load(result)
    return PositivityReport(
        propensity_quantiles=quantiles,
        tail_mass=tail_mass,
        effective_sample_size=ess,
        weight_share=share,
        truncated={
            "count": float(clipped.sum()),
            "fraction": float(clipped.mean()),
            "most_extreme": most_extreme,
        },
        clever_covariate_max={
            group: _max_abs_covariate(result, group) for group in result.fluctuations
        },
        bounds=bounds,
        n=data.n if rows is None else int(rows.sum()),
        mechanisms=_mechanism_overlap(result),
        composed_excluded=_composed_excluded(result),
        nuisance_bound=result.config.missingness_bound,
        n_repeats=result.n_repeats,
        backend=data.backend,
        group_score_load=group_score_load,
        group_score_load_omissions=group_omissions,
        treatment_mechanism=result.nuisance.treatment_mechanism,
    )


def _multi_arm_positivity_report(result: TMLEResult) -> PositivityReport:
    r"""Overlap for a ``K``-armed treatment, arm by arm.

    Each arm's probability :math:`g_a(W)` is summarised over **all** rows, not just the
    rows in that arm.  That is the distribution positivity actually depends on: the
    clever covariate divides by :math:`g_a` and the plug-in evaluates
    :math:`\bar Q(a, W)` at every unit, so a unit that could never have received arm
    ``a`` is a problem for arm ``a`` whichever arm it did receive.

    ``tail_mass`` loses its mirror here.  With two arms ``g > 1 - t`` is the same
    statement as ``g < t`` read from the control arm; with more arms an arm being
    *likely* is not another arm being unlikely, so ``below`` counts unit-arm pairs whose
    probability sits under the threshold and ``above`` counts the unit-arm pairs that are
    nearly deterministic -- related, but no longer the same number counted twice.
    """
    data = result.data
    bounds = _report_bounds(result)
    propensity = result.nuisance.propensity
    rows = _design_rows(result)
    keep = slice(None) if rows is None else rows
    raw = np.asarray(propensity.values, dtype=float)[keep]
    labels = {arm: str(data.arm_label(arm)) for arm in propensity.arms}

    quantiles: dict[str, dict[float, float]] = {
        f"g[{labels[arm]}]": {
            q: float(np.quantile(propensity.arm(arm)[keep], q)) for q in _QUANTILES
        }
        for arm in propensity.arms
    }

    tail_mass = {
        threshold: {
            "below": float(np.mean(raw < threshold)),
            "above": float(np.mean(raw > 1.0 - threshold)),
        }
        for threshold in _THRESHOLDS
    }

    truncation = propensity.truncate(bounds)
    # The overlap distribution and projection count describe the input.
    # Inverse weights describe the closing equation.
    working, _ = _treatment_inputs(result.nuisance, result.config, result.fluctuations)
    bounded = (truncation.values if working is result.nuisance else working.propensity.values)[keep]
    row_weights = np.asarray(data.weights, dtype=float)[keep]
    ess: dict[str, dict[str, float]] = {}
    share: dict[str, dict[str, float]] = {}
    for arm in propensity.arms:
        mask = (data.treatment == arm)[keep]
        column = bounded[:, propensity.column_for(arm)]
        arm_weights = (1.0 / column)[mask] * row_weights[mask]
        nominal = float(mask.sum())
        ess[labels[arm]] = {
            "n": nominal,
            "effective": _kish_ess(arm_weights),
            "ratio": _kish_ess(arm_weights) / nominal if mask.any() else float("nan"),
        }
        share[labels[arm]] = {
            "top_1pct": top_weight_share(arm_weights, 0.01),
            "top_5pct": top_weight_share(arm_weights, 0.05),
        }

    clipped_cells = truncation.clipped[keep]
    clipped_units = truncation.units[keep]
    inside = raw[~clipped_cells]
    # Only the approach to zero matters per arm, so the "most extreme" untruncated value
    # is the smallest surviving probability rather than the two-sided minimum the binary
    # report uses.
    most_extreme = float(inside.min()) if inside.size else float("nan")

    group_score_load, group_omissions = _group_score_load(result)
    return PositivityReport(
        propensity_quantiles=quantiles,
        tail_mass=tail_mass,
        effective_sample_size=ess,
        weight_share=share,
        truncated={
            "count": float(clipped_units.sum()),
            "fraction": float(clipped_units.mean()),
            "most_extreme": most_extreme,
        },
        clever_covariate_max={
            group: _max_abs_covariate(result, group) for group in result.fluctuations
        },
        bounds=bounds,
        n=data.n if rows is None else int(rows.sum()),
        mechanisms=_mechanism_overlap(result),
        composed_excluded=_composed_excluded(result),
        nuisance_bound=result.config.missingness_bound,
        simplex_deviation=float(np.max(np.abs(bounded.sum(axis=1) - 1.0))),
        n_repeats=result.n_repeats,
        backend=data.backend,
        group_score_load=group_score_load,
        group_score_load_omissions=group_omissions,
        treatment_mechanism=result.nuisance.treatment_mechanism,
    )


def _composed_excluded(result: TMLEResult) -> tuple[str, ...]:
    """Targeted groups a derived row would not describe, on a fit that could build one.

    The mirror of the gate in :func:`_mechanism_overlap`, and it reads the same two
    conditions: a fit with no fitted factor beside ``g`` has no derived row to be outside
    of, and a group in :data:`_COMPOSED_GROUPS` is described by the row rather than
    excluded from it.  Everything left over is what the report has to account for.
    """
    nuisance = result.nuisance
    has_factor = (
        nuisance.missingness is not None
        or nuisance.treatment_observation is not None
        or (nuisance.intermediate is not None and result.intermediate_value is not None)
    )
    if not has_factor:
        return ()
    return tuple(group for group in result.fluctuations if group not in _COMPOSED_GROUPS)


def _mechanism_overlap(result: TMLEResult) -> dict[str, dict[str, float]]:
    """Overlap for the denominators other than ``g`` -- ``pi`` and the intermediate density.

    Two views, because they answer different questions.  The quantiles pool every arm,
    since every column is used: each arm's covariate divides by the mechanism at that
    arm, so the union is the set of values that appear as denominators anywhere.  The
    effective sample size instead takes the weights the estimating equation *actually*
    forms -- ``1 / pi`` at each unit's realised arm, over the rows whose residual it
    multiplies -- and is reported on the same scale as the propensity's ESS so that the
    two can be read side by side.

    Beside each fitted mechanism the report carries the *product* the clever covariate
    divides by, named in :data:`_COMPOSED_ROWS`.  It is built here rather than stored on
    the nuisance state, so a cached product cannot go stale against the factors it came
    from, and each factor is bounded through the accessor that owns its rule before the
    multiplication -- which is the order the estimator uses.

    Which rows those are depends on the estimand.  A row with no recorded outcome
    contributes a genuine zero to the residual term, and so does a row whose intermediate
    is not the level being targeted; neither is weighted by any mechanism, so neither
    belongs in an effective sample size.  For a controlled direct effect that is a real
    difference rather than a technicality -- roughly half the sample is typically at the
    other level, and averaging it in would report an ESS for a weighting that never
    happened.
    """
    data = result.data
    nuisance = result.nuisance
    missingness_bound = result.config.missingness_bound
    # A row with an unrecorded treatment contributes a genuine zero to the residual term,
    # as a row with an unrecorded outcome does.
    contributing = (
        np.asarray(targeted_rows(data, result.intermediate_value), dtype=bool)
        & data.treatment_recorded
    )
    out: dict[str, dict[str, float]] = {}

    # Which column of an `(n, K)` mechanism each row realised.  Written as a gather rather
    # than as `np.where(treatment == 1, values[:, 1], values[:, 0])`, which reports arm 0's
    # denominator for every unit outside arms 0 and 1 -- silently, and on a report that is
    # otherwise per arm.  A two-armed fit gathers the same two columns that expression did.
    realised = np.zeros(data.n, dtype=int)
    for arm in nuisance.propensity.arms:
        realised[data.treatment == arm] = nuisance.propensity.column_for(arm)
    rows = np.arange(data.n)

    def summarize(
        raw: FloatArray, bounded: FloatArray, clipped: BoolArray | None = None
    ) -> dict[str, float]:
        """One mechanism row: raw quantiles, bounded-weight load, and the cells that moved.

        The two arrays are deliberately different.  Quantiles pool every column, because
        every column appears as a denominator somewhere, and they describe the mechanism
        as fitted.  The weights are the ones the estimating equation actually forms: the
        *bounded* array at each unit's realised arm, times that unit's observation weight,
        over the rows whose residual it multiplies.  ``clipped`` defaults to the cells the
        bound moved, which is the rule for a single factor; a derived row passes the union
        of its factors' masks instead, because its own product was never bounded.
        """
        flat = raw.reshape(-1)
        # A factor that does not depend on the arm is one column, read at every row.
        at_arm = bounded if bounded.ndim == 1 else bounded[rows, realised]
        weights = data.weights[contributing] / at_arm[contributing]
        changed = raw != bounded if clipped is None else clipped
        return {
            "min": float(flat.min()),
            "q01": float(np.quantile(flat, 0.01)),
            "q05": float(np.quantile(flat, 0.05)),
            "median": float(np.median(flat)),
            "ess_ratio": (
                _kish_ess(weights) / float(weights.size) if weights.size else float("nan")
            ),
            "top_1pct": top_weight_share(weights, 0.01),
            "top_5pct": top_weight_share(weights, 0.05),
            "clipped": float(np.count_nonzero(changed)),
            "clipped_fraction": float(np.mean(changed)),
        }

    # Each fitted nuisance factor, as the pair the report needs: the array as fitted, and
    # the same array as the estimator bounds it at targeting time.  Both come from the
    # accessors that own those rules -- `bounded_missingness`, and `intermediate_density`,
    # which is the one place the `z` / `1 - z` convention lives, so the row reports the
    # level the covariate actually divides by rather than its complement.
    level = result.intermediate_value
    has_observation = nuisance.missingness is not None
    has_intermediate = nuisance.intermediate is not None and level is not None
    has_recording = nuisance.treatment_observation is not None
    outcome_label, treatment_label = _observation_labels(result)
    factors: list[tuple[str, FloatArray, FloatArray]] = []
    if has_recording:
        recorded_raw = np.asarray(nuisance.treatment_observation, dtype=float)
        factors.append(
            (
                treatment_label,
                recorded_raw,
                np.clip(recorded_raw, missingness_bound, 1.0),
            )
        )
    if has_observation:
        factors.append(
            (
                outcome_label,
                np.asarray(nuisance.missingness, dtype=float),
                np.asarray(nuisance.bounded_missingness(missingness_bound), dtype=float),
            )
        )
    if has_intermediate and level is not None:
        factors.append(
            (
                f"P(Z={level:.0f}|A,W)",
                np.asarray(nuisance.intermediate_density(level, 0.0), dtype=float),
                np.asarray(nuisance.intermediate_density(level, missingness_bound), dtype=float),
            )
        )

    for name, raw, bounded_factor in factors:
        out[name] = summarize(raw, bounded_factor)

    # The product is a derived denominator, not a further fitted or targeted mechanism.
    # Report it without storing it on the nuisance state so the treatment, observation and
    # intermediate probabilities cannot become stale relative to a cached product.  It is
    # reported only for the groups that form it -- see `_COMPOSED_GROUPS`, whose comment
    # names what the others divide by instead.  Refusing the row there is the point: an
    # ATT fit's covariate never forms `g_a * pi_a`, so a row asserting that product is its
    # whole denominator would describe an estimand nobody asked for.
    if factors and not _COMPOSED_GROUPS.isdisjoint(result.fluctuations):
        # The estimator truncates each factor **separately** and multiplies -- see
        # `build_submodel`'s `1 / (g * pi * pz)` and the missing-outcome reductions -- so
        # `g_bounds[0] * missingness_bound` is a floor no code applies. Counting the cells
        # beneath it reports a strict subset of the cells truncation altered, because a
        # small factor beside a large one leaves the product above the product of the
        # floors: at the shipped defaults that floor is around 5e-4, so the row read zero
        # on fits where a third of the observation mechanism was pinned. What is reported
        # instead is the union of the factors' own clipped cells, which is the truncation
        # this row's denominator actually underwent -- and which still marks a cell that a
        # zero in another factor would have hidden from a product-level comparison.  The
        # propensity contributes `Truncation`'s mask rather than a rebuilt predicate,
        # because two arms on the simplex are clipped through `g1` and its complement, so
        # a cell can move without ever standing below the bound.
        truncation = nuisance.propensity.truncate(result.config.g_bounds)
        raws = [np.asarray(nuisance.propensity.values, dtype=float)]
        boundeds = [np.asarray(truncation.values, dtype=float)]
        masks = [np.asarray(truncation.clipped, dtype=bool)]
        width = raws[0].shape[1]
        for _, raw, bounded_factor in factors:
            # A factor that does not depend on the arm multiplies every arm's column.
            if raw.ndim == 1:
                raw = np.repeat(raw[:, None], width, axis=1)
                bounded_factor = np.repeat(bounded_factor[:, None], width, axis=1)
            raws.append(raw)
            boundeds.append(bounded_factor)
            masks.append(raw != bounded_factor)
        name = _composed_row(result, has_observation, has_intermediate, has_recording)
        product = np.prod(np.stack(boundeds), axis=0)
        out[name] = summarize(
            np.prod(np.stack(raws), axis=0),
            product,
            np.logical_or.reduce(np.stack(masks)),
        )
        if name in _COMPOSITE_ROWS:
            lower = float(result.config.g_bounds[0])
            factor_count = int(has_observation) + int(has_recording)
            out[name]["below_g_lower_fraction"] = float(np.mean(product < lower))
            out[name]["composite_lower"] = lower * float(missingness_bound) ** factor_count
    return out


def _kish_ess(weights: FloatArray) -> float:
    """Kish's ESS, answering ``nan`` for an arm with no rows rather than zero.

    The distinction is this module's own and is why it still has a wrapper: an arm nothing
    was selected for has no effective sample size to report, while an arm whose weights
    sum to zero has one and it is zero.  The formula itself is
    :func:`~cleverly.data.weighting.effective_sample_size`.
    """
    w = np.asarray(weights, dtype=float)
    if w.size == 0:
        return float("nan")
    return effective_sample_size(w, on_degenerate=0.0)


def _group_submodel(result: TMLEResult, group: str) -> Submodel:
    """The clever covariate one targeted family was fluctuated along.

    Rebuilt from the data, the nuisance estimates and the config rather than from the
    estimator, so this stays a real number on a result whose estimator is gone.

    Every reading of a group's covariate comes through here.  The largest absolute value
    and the load measures describe the same array by construction, which they would not
    if each caller rebuilt the submodel with bounds and a reference arm of its own.
    """
    nuisance, config = _treatment_inputs(result.nuisance, result.config, result.fluctuations)
    bounds = g_bounds_for(group, config.g_bounds, config.g_bounds_conditional)
    data = result.data
    if result.extra.get("missing_data") == "composite":
        # A composite fit was fluctuated along C_a / g_c, built at the derivation site at the
        # fit's own bounds.  Rebuilt here from the raw data, the covariate would omit the
        # treatment observation factor and read the codes of rows that are not C_a = 1.
        state = composite_state(
            data, nuisance, g_bounds=bounds, nuisance_bound=result.config.missingness_bound
        )
        data, nuisance, bounds = state.data, state.nuisance, state.bounds
    return build_submodel(
        data,
        nuisance,
        group,
        bounds=bounds,
        nuisance_bound=result.config.missingness_bound,
        intermediate_value=result.intermediate_value,
        # The fit's own reference, so a conditional-effect covariate is rebuilt with the
        # contrasts it was targeted with rather than with the lowest arm's.
        reference=result.config.reference_arm,
        # A working model with a non-identity link has a covariate that reads its own
        # coefficients, so "the covariate" is only defined once they are named. The ones
        # the fit *reports* at are the right choice and the only defensible one: they are
        # the equation this fit solved, and under fold-wise targeting they are the single
        # beta a per-fold covariate has no other summary of.
        msm_beta=_reported_beta(result, group),
    )


def _max_abs_covariate(result: TMLEResult, group: str) -> float:
    """Largest absolute clever-covariate value for one targeted family.

    On a two-phase fit, over the phase-two rows, the only rows the covariate weighs.
    """
    submodel = _group_submodel(result, group)
    rows = _design_rows(result)
    if rows is None:
        return submodel.max_abs
    values = np.asarray(submodel.observed, dtype=float)[rows]
    return float(np.max(np.abs(values))) if values.size else 0.0


def _group_score_load(
    result: TMLEResult,
) -> tuple[dict[str, GroupScoreLoadRow], dict[str, str]]:
    """Summarise the most concentrated fitted score equation in each target group.

    The fluctuation artifact is authoritative.  Rebuilding a generic submodel is not:
    fold-targeted ATT can use fold-specific arm fractions, and a nonlinear MSM can use a
    different beta in every fold.  A fluctuation without the exact absolute score
    weights is therefore omitted with a reason rather than approximated.

    Each score column is considered separately.  Kish and top-share concentration are
    invariant to a scalar change of that column's units, while an L1 sum across columns is
    not.  The retained group row is the column with the smallest targeted-row Kish ratio,
    and every metric in that row is computed from that same column.

    The guards and the ten concentration values are
    :func:`~cleverly.data.weighting.validate_score_loads` and
    :func:`~cleverly.data.weighting.score_load_row`, shared with the intervention reports.
    Adopting them adds one refusal this path did not have: a block with more rows than the
    fit had is now omitted with a reason, where before it was described and published a
    ``total_ratio`` above one.
    """
    rows: dict[str, GroupScoreLoadRow] = {}
    omissions: dict[str, str] = {}
    for group, fluctuation in result.fluctuations.items():
        loads, reason = validate_score_loads(
            getattr(fluctuation, "absolute_score_weights", None),
            len(fluctuation.names),
            result.data.n,
        )
        if loads is None:
            assert reason is not None  # returned together; narrows the type
            omissions[group] = reason
            continue

        design = _design_rows(result)
        n_total = result.data.n
        if design is not None:
            # A two-phase fit's score reads the phase-two rows; the others carry weight zero.
            loads = loads[design]
            n_total = int(np.count_nonzero(design))
        columns = [
            score_load_row(loads[:, index], name, n_total)
            for index, name in enumerate(fluctuation.names)
        ]
        # The most concentrated column over the rows that carry a load, so an arm-indexed
        # equation is not ranked by its arm's size.  Stable first-column selection in an exact
        # tie.  A zero-load equation has ratio zero and is correctly the one the report must
        # expose rather than average away.
        selected = int(np.argmin([weighted_load_ratio(column) for column in columns]))

        clipping = group_clipping(result, group)
        lower, upper = clipping.bounds
        clipped_count, clipped_fraction = clipping.count, clipping.fraction
        if clipping.omission is not None:
            omissions[f"{group}.clipping"] = clipping.omission

        rows[group] = {
            **columns[selected],
            "lower_bound": float(lower),
            "upper_bound": float(upper),
            "clipped_count": clipped_count,
            "clipped_fraction": clipped_fraction,
        }
    return rows, omissions


#: Why a group's clipping is unknown when its score used a mechanism changed in targeting.
TARGETED_MECHANISM_CLIPPING = (
    "the score used a targeted treatment mechanism whose exact clipping mask was not retained"
)


@dataclass(frozen=True)
class GroupClipping:
    """How many units one target group's treatment-probability bound moved.

    Parameters
    ----------
    bounds : tuple of float
        The bound pair the group's clever covariate reads; ``nan`` for a group that reads
        no arm probability.
    count : float
        The units the pair moved, ``nan`` when the mask was not retained.
    fraction : float
        The same as a share of the rows.
    omission : str or None
        Why the count is unknown, or ``None``.
    """

    bounds: tuple[float, float]
    count: float
    fraction: float
    omission: str | None = None


def group_clipping(
    result: TMLEResult, group: str, nuisance: NuisanceEstimates | None = None
) -> GroupClipping:
    """How many units the treatment-probability bound of one target group moved.

    The one rule the positivity report and the result summary read. ``att`` and ``atc``
    read ``g_bounds_conditional``; every other arm-probability group reads ``g_bounds``.
    The ``ipsi`` group discards the propensity, so its bound moves nothing.

    Parameters
    ----------
    result : TMLEResult
        A fit whose treatment mechanism was fitted or declared.
    group : str
        A key of ``result.fluctuations``.
    nuisance : NuisanceEstimates or None
        One draw's nuisance predictions; ``None`` reads ``result.nuisance``, the first
        draw.

    Returns
    -------
    GroupClipping
        The pair, the count and the share.
    """
    if group == "ipsi":
        return GroupClipping((float("nan"), float("nan")), 0.0, 0.0)
    pair = g_bounds_for(group, result.config.g_bounds, result.config.g_bounds_conditional)
    fluctuation = result.fluctuations.get(group)
    if fluctuation is not None and (
        fluctuation.reduction is not None or fluctuation.mechanism is not None
    ):
        policy = getattr(fluctuation.reduction, "treatment_policy", None)
        if policy is not None:
            pair = policy.working_bounds
        # These fits solve the outcome equation against a treatment mechanism changed
        # during targeting.  The retained initial nuisance cannot recover which cells the
        # bound moved, and reporting initial-g clipping here would attach the right
        # numerical bound to the wrong mechanism.
        return GroupClipping(pair, float("nan"), float("nan"), TARGETED_MECHANISM_CLIPPING)
    propensity = (result.nuisance if nuisance is None else nuisance).propensity
    clipped = propensity.truncate(pair).units
    rows = _design_rows(result)
    if rows is not None:
        clipped = clipped[rows]
    return GroupClipping(pair, float(np.count_nonzero(clipped)), float(np.mean(clipped)))


def _reported_beta(result: TMLEResult, group: str) -> Any:
    """The working model's coefficients, or ``None`` where the covariate does not read them."""
    projection = getattr(result.fluctuations.get(group), "projection", None)
    return None if projection is None else projection.beta


def truncation_axis(result: TMLEResult, mechanism: bool | None) -> bool:
    """Resolve the axis a truncation curve sweeps.

    ``None`` resolves to the only axis the fit has when it has one: the observation
    mechanism on a fit that estimates no treatment law, which is the missing-outcome
    natural-course mean, and ``g(W)`` on every other fit.  It asks the nuisances rather
    than the estimand name, because a module-level caller can hold a result that an
    estimand-name test would not recognise.  An explicit value is kept, so a caller who
    names an axis the fit does not have hears a refusal rather than a redirection.

    Parameters
    ----------
    result : TMLEResult
        A fitted point-treatment result.
    mechanism : bool or None
        The ``mechanism=`` argument as the caller passed it.

    Returns
    -------
    bool
        ``True`` to sweep the observation or intermediate mechanism, ``False`` to sweep
        ``g(W)``.
    """
    if mechanism is None:
        return not result.nuisance.fits_treatment
    return bool(mechanism)


def _refuse_direct_representer(result: TMLEResult, axis: bool) -> Refusal | None:
    """Refuse either axis of a Riesz fit (plan 6.2).

    A direct representer truncates no mechanism, and an analytic one has no bound sweep
    through the Riesz contract yet.
    """
    from ..riesz.assessment import truncation_refusal as riesz_truncation

    return riesz_truncation(result)


def _refuse_observation_axis(result: TMLEResult, axis: bool) -> Refusal | None:
    """Refuse the mechanism axis on a fit with no mechanism in its clever covariate."""
    fitted = (
        result.nuisance.missingness is not None
        or result.nuisance.intermediate is not None
        or result.nuisance.treatment_observation is not None
    )
    if not axis or fitted:
        return None
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        "mechanism=True needs a fit with missing outcomes or an intermediate "
        "variable; without one there is no mechanism in the clever covariate to "
        f"truncate. Declare the indicator with {MISSING_OUTCOME_DECLARATION}, or the "
        "intermediate variable with intermediate=<column> on PointTreatment or fit().",
    )


def _refuse_incremental(result: TMLEResult, axis: bool) -> Refusal | None:
    """Refuse the propensity axis of an incremental fit, whose estimand contains ``g``."""
    if axis or result.nuisance.incremental is None:
        return None
    return Refusal(
        RefusalReason.DIFFERENT_ESTIMAND,
        "the propensity g is *inside* the estimand for an incremental intervention, "
        "so a propensity-bound curve would compare different parameters.",
        alternative=(
            "Use diagnostics.support(), or pass mechanism=True when a separate observation "
            "mechanism was fitted."
        ),
    )


def _refuse_observed_law(result: TMLEResult, axis: bool) -> Refusal | None:
    """Refuse either axis of a fit that reads the observed law alone.

    The complete-outcome natural-course mean fits no nuisance, so no mechanism enters its
    estimate and no bound can move it.
    """
    del axis
    return OBSERVED_LAW_NUISANCE_REFUSAL if is_observed_law_fit(result) else None


def _refuse_natural_course(result: TMLEResult, axis: bool) -> Refusal | None:
    """Refuse the propensity axis of a fit that estimates no treatment mechanism.

    Refused here rather than left to ``Propensity.truncate``, which would raise a bare
    ``ValueError`` naming an internal staging invariant, and only after the whole grid had
    been retargeted once.  The sentence names the axis the fit does have.  It does not
    reuse the support report's sentence, which sends the reader to ``nuisance_models()``
    instead, because this caller can have the curve by changing one argument.
    """
    if axis or result.nuisance.fits_treatment:
        return None
    return Refusal(
        RefusalReason.API_REDIRECTION,
        "NaturalCourseMean with missing outcomes fits no treatment propensity, so "
        "there is no g(W) bound to sweep.",
        alternative=(
            "Pass mechanism=True to sweep the bound on P(Delta = 1 | A, W), which is the "
            "only mechanism this fit truncates."
        ),
    )


def _refuse_learned_rule_splits(result: TMLEResult, axis: bool) -> Refusal | None:
    """Refuse a learned-rule fit of several splits, whose sweep would take their median.

    The curve combines the retargeted draws by the median rule, and a learned-rule fit
    reports their mean: the median of the split values estimates no defined parameter.
    """
    del axis
    if result.config.parameter_axis != "learned_rule":
        return None
    from ..interventions.learned import learned_rule_splits_refusal

    return learned_rule_splits_refusal(
        "truncation_curve",
        result.n_repeats,
        reads="combines the retargeted splits by their median",
        instead="The median of the split values estimates no defined parameter.",
    )


def _refuse_policy_ratio(result: TMLEResult, axis: bool) -> Refusal | None:
    """Refuse the propensity axis of a policy fit whose ratios read no bounded probability.

    ``g_bounds`` reaches a policy's clever covariate only through a categorical factor
    that the policy changes (:attr:`~cleverly.interventions.PolicySet.reads_bounded_probability`).
    On a continuous or vector dose a point fit fits no propensity ``g(W)``, and the density
    ratio is its only treatment weight; a classifier ratio reads no probability either; and
    a factor that cancels moves nothing. Each leaves every point of the curve equal to the
    fit. The density route at a vector whose categorical component a policy moves is the
    case that sweeps.
    """
    policies = result.nuisance.policies
    if axis or policies is None or policies.reads_bounded_probability:
        return None
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        "this fit's policies divide by a density ratio that no g(W) bound reaches: a point "
        "fit fits no propensity g(W) on a continuous or vector dose, a classifier ratio "
        "reads no treatment probability, and a categorical factor reaches the ratio only "
        "where a policy changes the value, so every point of the curve would equal the fit.",
        alternative=(
            "Read the policy weights with diagnostics.support(). To trim the ratio, declare "
            "the treatment as a one-node LongitudinalTreatment and sweep its ratio_trim= with "
            "longitudinal_truncation_curve(), or pass mechanism=True where the fit has "
            "missing outcomes."
        ),
    )


#: Every refusal of a point-treatment truncation curve that the requested axis decides, in
#: the one order the module call and the capability row both use.  Each rule reads the
#: resolved axis from :func:`truncation_axis`.  The names are the introspection contract,
#: so a test pins the order without respelling a message.
_TRUNCATION_RULES: tuple[tuple[str, Callable[[TMLEResult, bool], Refusal | None]], ...] = (
    ("observed_law", _refuse_observed_law),
    ("direct_representer", _refuse_direct_representer),
    ("observation_axis", _refuse_observation_axis),
    ("incremental", _refuse_incremental),
    ("natural_course", _refuse_natural_course),
    ("learned_rule_splits", _refuse_learned_rule_splits),
    ("policy_ratio", _refuse_policy_ratio),
)


def refits_reduced_regressions(result: TMLEResult) -> bool:
    """Whether a truncation curve of ``result`` refits the reduced regressions at each bound.

    A guarded DR-TMLE fit alternates its targeting against the reduced regressions, and
    :func:`truncation_curve` refits them inside ``retarget``.  The capability row prices
    that curve as a refit, and :func:`truncation_refusal` asks the estimator whether its
    reduction settings admit that refit.  An ``AdaptiveIPTW`` fit refits its reduced
    regression of the outcome on the clipped propensity in every round of every key's
    targeting loop, at each bound and in each draw, so its curve is refitting work too.

    Parameters
    ----------
    result : TMLEResult
        A fitted point-treatment result.

    Returns
    -------
    bool
        ``True`` for a DR-TMLE fit that solved its correction equations, and for every
        ``AdaptiveIPTW`` fit except the complete-data natural-course mean alone, which is the
        sample mean of the outcome and refits nothing.
    """
    method = getattr(result, "fitted_method", None)
    if method == "adaptive_iptw":
        from ..estimators.iptw import AdaptiveIPTW

        # A complete-data ``ey_obs`` alone reads no key, so its curve fits no learner.
        return not AdaptiveIPTW._closed_form_only(result.data, tuple(result.estimates))
    return method == "drtmle" and bool(getattr(result, "solved_corrections", False))


def truncation_refusal(result: TMLEResult, mechanism: bool | None = None) -> Refusal | None:
    """Return the refusal a point-treatment truncation curve meets on one axis.

    :func:`truncation_curve` raises the sentence this function returns, and the
    ``truncation_curve`` capability row of :class:`~cleverly.assessment.DiagnosticsFacade`
    quotes it for the same request.  The row defers on ``mechanism`` when the default
    axis is refused and the other one runs, so a combined report names the argument
    instead of calling a curve the call refuses.

    A guarded DR-TMLE curve retargets the cached primary nuisances and refits the reduced
    regressions under the estimator's live reduction settings.  It is refused on either
    axis when a fit refuses those settings.  A setting that only the primary split reads,
    such as ``stratify_folds``, does not reach the curve and is not asked.

    Parameters
    ----------
    result : TMLEResult
        A fitted point-treatment result.
    mechanism : bool or None
        The ``mechanism=`` argument as the caller passed it.  ``None`` is resolved by
        :func:`truncation_axis`.

    Returns
    -------
    Refusal or None
        The refusal, or ``None`` when the requested axis can be swept.
    """
    from ..estimators.drtmle import DRTMLE
    from ..inference.cluster_jackknife import JACKKNIFE_TRUNCATION_REFUSAL, jackknife_fit
    from ..inference.replicate import REFIT_LIMIT_REFUSAL, refit_fit

    if jackknife_fit(result):
        return JACKKNIFE_TRUNCATION_REFUSAL
    if refit_fit(result):
        return REFIT_LIMIT_REFUSAL
    if refits_reduced_regressions(result) and isinstance(result.estimator, DRTMLE):
        settings = result.estimator._reduction_configuration_refusal(
            result.extra.get("drtmle"), result.nuisance
        )
        if settings is not None:
            return replace(
                settings,
                condition=(
                    "a guarded DR-TMLE truncation curve refits the reduced regressions under "
                    "this estimator's reduction settings, and it refuses those settings: "
                    + settings.condition
                ),
            )
    axis = truncation_axis(result, mechanism)
    for _name, rule in _TRUNCATION_RULES:
        refusal = rule(result, axis)
        if refusal is not None:
            return refusal
    return None


# The parent fit already warned. Retargeting each draw or grid point is internal.
@suppressed(OutcomeTailWarning)
def truncation_curve(
    result: TMLEResult,
    bounds: Any = None,
    *,
    estimands: Any = None,
    mechanism: bool | None = None,
) -> Any:
    r"""Re-estimate across a grid of truncation bounds.

    Returns a tidy frame with one row per evaluated bound pair and estimand, giving the
    point estimate and confidence interval.  A fit whose inference status supplies no
    inference, such as a selector-path collaborative fit, has no interval, so its frame
    carries ``plugin_std_err``, ``plugin_interval_lower`` and
    ``plugin_interval_upper`` in place of ``std_err``, ``ci_lower`` and ``ci_upper``.
    A scalar bound supplied by the caller remains
    shorthand for the symmetric treatment-mechanism pair ``(bound, 1 - bound)``; an
    observation- or intermediate-mechanism sweep uses ``(bound, 1)``.  On an ordinary,
    collaborative, or unguarded
    doubly-robust fit only the targeting step is re-run -- the nuisance fits are cached
    -- so each bound costs a small fraction of the original fit.  A
    ``CTMLE(strategy="derivative")`` fit also re-runs its derivative update at each bound,
    because both of its mechanisms are bounded there.

    A **guarded DR-TMLE** fit is the exception, and it is why the combined report prices
    this operation per result rather than per operation.  Its targeting step alternates
    against the reduced-dimension regressions, so every bound refits them.  The ordinary
    closure refits them at the fitted reduced bounds; the missing-outcome construction is
    handed the swept bounds instead, because they define two of its regression targets.
    For a complete-data Q guard the default grid includes the fitted policy. On an
    automatic fit that row reports its reference pair with ``treatment_rule="free"``.
    A requested numeric pair always constrains treatment, even at that reference.
    The fitted reduced bounds stay fixed, so the sweep does not represent full refits.
    The primary outcome regression and the propensity stay cached, so one bound costs
    less than a fit -- but the default grid has several of them, so the **whole curve can
    cost more than the fit it describes**.  Budget it as refitting work.

    An **AdaptiveIPTW** fit has no outcome regression.  At each bound pair every key clips its
    cached initial mechanism to the pair, refits the reduced regression on the clipped index,
    and reruns the targeting loop, on the fold slabs of a cross-fitted fit and in every draw of
    a repeated one, so each point is the fit at that bound and the curve is refitting work.  At
    a bound that leaves the true mechanism :math:`g_0` unclipped, WP302 Lemma 2 covers the
    point under the conditions at that bound: the norm-product rate conditions for
    :math:`R_{1,n}` and :math:`R_{2,n}`, with the reduced learner's rate on the clipped index
    as an assumption, and for :math:`R_{3,n}` cross-fitting or a Donsker class of :math:`g_n`
    and of the reduced learner on the clipped index, the latter an assumption at that bound.
    At a bound that clips :math:`g_0`, a Horvitz-Thompson mean divides by the truncated
    mechanism, so the point is the package's truncated functional, with no limit claim and no
    source.  The curve makes no joint statement across bounds and names no preferred bound.
    Only a known complete-data mechanism reports intervals, at the admitted pairs, which leave
    the declared mechanism unclipped.  The registered calibration cells measured bounds that do
    not bind; at a pair that touches the declared mechanism the interval rests on the
    derivation on the contract page and on the unit identity of the bounded solver, as a direct
    fit at that bound does.

    A **continuous-time survival** fit refits its initial hazards once from the stored
    estimator and data, proves that the replay reproduces the fit at its own floor, and reruns
    the targeting walk at each floor on :math:`\pi(a \mid L) S_c(u^- \mid a, L)`
    (:func:`cleverly.survival.diagnostics.continuous_truncation_curve`, which documents its
    grid and columns).  It refuses ``mechanism=True``.

    A **modified treatment policy** fit moves under the treatment bound only through a
    categorical component's fitted probability, on the density route, that some policy
    maps to another value.  A dose's density ratio and a classifier ratio read no bound, so
    the curve refuses a fit whose policies all read one: each point would equal the fit.

    A curve that is flat over the plausible range of bounds says the estimate does not
    hinge on the truncation choice.  A curve that drifts monotonically says the estimate
    is sensitive to this finite-sample regularisation.  It does not change the requested
    estimand.  The bound should be reported with the estimate.

    Parameters
    ----------
    result : TMLEResult
        A fitted result.
    bounds : sequence of float or (lower, upper) pairs, or None
        Lower truncation values to try.  ``None`` uses a grid from 0.001 to 0.2 and adds
        every exact bound pair the requested parameters used.  An explicit sequence is
        evaluated exactly as requested and is never expanded with fitted points; a repeated
        entry is evaluated once, and an empty one is refused.  On ``g(W)`` an entry may also
        be a ``(lower, upper)`` pair with ``0 < lower < upper < 1``, such as an asymmetric
        fitted pair.  On a
        declared known treatment mechanism, a ``g(W)`` pair that moves a declared value is
        one the fit refuses: an explicit one is refused, and the default grid omits it.
    estimands : sequence of str or None
        Restrict the emitted rows to these parameters.  ``None`` uses every parameter the
        fit reported.  Two forms are accepted.  A reported parameter selects its own row,
        so ``"ey[high]"`` gives one row per bound pair.  A registered target name selects
        every reported alias of that target, in report order, so ``"ey"`` on a three-armed
        fit gives three rows per bound pair and on a two-armed fit gives one.  A name that
        is neither is refused, because it has no fitted pair and no fitted estimate for a
        row to reference, and an empty selection is refused because it names no row.
    mechanism : bool or None
        Sweep the bound on ``P(Delta = 1 | A, W)`` (and the intermediate density)
        instead of the one on ``g(W)``.  ``None`` resolves to the only axis the fit
        has: the observation mechanism on a natural-course fit, which estimates no
        treatment law, and ``g(W)`` on every other fit.  That probability divides the
        clever covariate exactly as the propensity does, so it has a truncation curve
        for exactly the same reason -- and it is the one that goes unexamined, because
        it has no familiar name.  Requires a fit with ``delta=`` or ``intermediate=``.
        An incremental fit refuses the ``g(W)`` axis, including the default, because its
        estimand contains ``g``.  ``truncation_refusal`` states every refusal, and
        the capability row reads it too.

        Note what the curve does and does not show.  On a TMLE fit, truncating a mechanism
        cannot move the *estimand*: the plug-in is an average of targeted predictions and
        contains no mechanism at all.  What moves is the second-order remainder, so a curve
        that drifts is saying the estimate is leaning on rows the bound is holding up.  An
        AdaptiveIPTW estimate divides by the truncated mechanism, so there a bound that clips
        the true mechanism also moves the point toward a truncated functional.

    Returns
    -------
    dataframe
        One row per evaluated bound pair and estimand, with the point estimate, interval,
        fitted pair and estimate, and signed movement from that fitted estimate.

    Raises
    ------
    CapabilityError
        When the requested axis is refused, as :func:`truncation_refusal` states, or when an
        explicit ``g(W)`` bound moves a value of a declared known mechanism.  A modified
        treatment policy fit whose ratios read no bounded probability refuses the ``g(W)``
        axis, as the paragraph on those fits above says.
    """
    refuse_augmented_trial(result, "truncation_curve", "truncation")
    if is_continuous_survival(result):
        from ..survival.diagnostics import MECHANISM_REFUSAL, continuous_truncation_curve

        if mechanism:
            raise CapabilityError.from_refusal(MECHANISM_REFUSAL)
        return continuous_truncation_curve(result, bounds, estimands=estimands)  # type: ignore[arg-type]
    estimator = result.estimator
    if estimator is None:
        raise CapabilityError(
            "truncation_curve needs the fitted estimator that produced the result",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    # One predicate for the call and for the capability row, as ``tipping_gamma``'s
    # ``use_ci=True`` has.  The facade reads the same function to resolve its row, so a
    # request the row calls available is a request this line admits.
    refusal = truncation_refusal(result, mechanism)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    mechanism = truncation_axis(result, mechanism)

    # Every reported alias against the target that answers it, in report order. The
    # selection below reads it, and so does the row loop, so the registry is asked once.
    reported_targets = {name: _target_name(result, name) for name in result.estimates}
    reported = (
        tuple(result.estimates) if estimands is None else _select(estimands, reported_targets)
    )

    def pair_for(lower: float) -> tuple[float, float]:
        """One lower bound as the pair the sweep evaluates, in the documented shorthand."""
        return (lower, 1.0 if mechanism else 1.0 - lower)

    # `retarget` takes *target* names, while `result.estimates` is keyed by the parameter
    # names those targets reported -- the same thing for a two-armed fit, and `ey[high]`
    # against `ey` for a wider one. The rows narrow back to `reported`: an arm-narrowed fit
    # reports `ey[high]` alone while the estimator still retargets every arm of `ey`.
    targets = {name: reported_targets[name] for name in reported}
    names = tuple(dict.fromkeys(targets.values()))
    pairs = {
        name: _fitted_bound_pair(result, target, mechanism=mechanism)
        for name, target in targets.items()
    }
    fitted_psi = {name: float(result.estimates[name].psi) for name in reported}

    # A g(W) bound that moves a declared value is a bound the fit refuses, so the sweep
    # never evaluates one.  The default grid omits such a canned pair, and an explicit one
    # is refused.  The fitted pairs passed the fit's own check.
    # The fit's own source decides: the declaration on the data, not the stored propensity,
    # which a guarded DR-TMLE may replace with its fluctuated mechanism.
    # A declaration read in the sample beside weights is not what the fit divided by.
    declared = (
        result.data.known_treatment
        if not mechanism and divides_by_declaration(result.data)
        else None
    )
    known = declared is not None
    canned = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2)
    if bounds is None:
        admitted_pairs = {
            pair
            for pair in (pair_for(lower) for lower in canned)
            if not known or _known_bound_refusal(result, pair) is None
        }
        grid = sorted({*admitted_pairs, *pairs.values()})
    else:
        grid = _explicit_grid(bounds, pair_for, mechanism=mechanism)
        for pair in grid if known else ():
            refusal = _known_bound_refusal(result, pair)
            if refusal is not None:
                raise CapabilityError.from_refusal(
                    replace(
                        refusal,
                        condition=(
                            "a truncation curve evaluates only the bound pairs that a fit "
                            "admits, and a fit refuses this one: " + refusal.condition
                        ),
                        alternative=(
                            "Remove the bound from the grid, or pass bounds=None for the "
                            "default grid, which omits every pair that moves a known value."
                        ),
                    )
                )

    policy = None if mechanism else getattr(result.nuisance.reduced, "treatment_policy", None)
    # Tag the inserted automatic row independently of the grid's numeric
    # pairs. A requested pair at its reference is a different intervention.
    automatic = policy is not None and policy.automatic
    trials = [(pair, False) for pair in grid]
    if bounds is None and automatic:
        trials = [(pair, False) for pair in admitted_pairs]
        trials.append((result.config.g_bounds, True))
        trials.sort()

    rows: list[dict[str, Any]] = []
    for (lower, upper), free in trials:
        if not 0.0 < lower < upper <= 1.0:  # pragma: no cover - fitted config is validated
            raise RuntimeError(f"invalid fitted truncation pair {(lower, upper)}")
        pair = (lower, upper)
        # Every draw, then combined the way the fit combines them. Sweeping one draw and
        # calling the answer the fit's would compare a bound's effect on one split against
        # a reported estimate that came from R -- and the difference between the two curves
        # would read as sensitivity to the bound. Costs R times the sweep, which is still a
        # fraction of one refit.
        retargeted = [
            _retarget_repeat(
                result,
                index,
                trial_pair=pair,
                trial_automatic=free,
                estimands=names,
                intermediate_value=result.intermediate_value,
                g_bounds=None if mechanism or free else pair,
                g_bounds_conditional=None if mechanism or free else pair,
                nuisance_bound=lower if mechanism else None,
                conditions=result.config.support_conditions,
            )
            for index in range(len(result.repeats))
        ]
        estimates = median_estimates([draw[0] for draw in retargeted])
        # The fit's arm leverage correction, at the counts this bound gives (X151-F5), so the
        # row at the fitted bound reports the fit's interval.
        estimates = estimator._retarget_leverage(
            result,
            estimates,
            g_bounds=None if mechanism or free else pair,
            g_bounds_conditional=None if mechanism or free else pair,
            nuisance_bound=lower if mechanism else None,
            fluctuations=[draw[1] for draw in retargeted],
            requested_stems=names,
        )
        # A retarget of `ey` answers every arm, and a fit narrowed to one arm asked for
        # one row. Dropping the extra names is the ordinary case; missing a requested one
        # is an internal inconsistency, so it is raised rather than silently omitted.
        missing = [name for name in reported if name not in estimates]
        if missing:
            raise RuntimeError(
                f"retargeting at bounds {pair} reported {sorted(estimates)}, which leaves "
                f"{missing} of the requested parameters {list(reported)} unanswered"
            )
        # One truncation load per bound pair: it reads the pair and the mechanism flag,
        # and nothing that varies between the parameters sharing that pair.
        truncated_fraction = 0.0 if free else _clipped_fraction(result, pair, mechanism)
        moved = _moved_factor(result, mechanism)
        for name in reported:
            estimate = estimates[name]
            # The columns ``ParameterEstimate.to_dict`` publishes, for the same reason: a
            # selector-path collaborative fit supplies no interval, so this frame reports
            # its retained diagnostic under names that make no coverage claim rather than
            # raising halfway through the sweep.  One call names and computes all three,
            # so the error and the interval cannot come from different branches.
            fitted_lower, fitted_upper = pairs[name]
            reference = fitted_psi[name]
            rows.append(
                {
                    "bound": lower,
                    "estimand": name,
                    "psi": estimate.psi,
                    **estimate.spread_columns(pvalue=False),
                    "truncated_fraction": truncated_fraction,
                    "is_fitted_bound": free if automatic else pair == (fitted_lower, fitted_upper),
                    **(
                        {
                            "treatment_rule": "free" if free else "constrained",
                            "fitted_treatment_rule": policy.rule,
                            "reduced_lower_bound": policy.reduced_bounds[0],
                            "reduced_upper_bound": policy.reduced_bounds[1],
                        }
                        if policy is not None
                        else {}
                    ),
                    # The upper bound and the fitted-reference columns follow the row's
                    # lower bound, estimate, spread and truncation columns.
                    "upper_bound": upper,
                    "fitted_lower_bound": fitted_lower,
                    "fitted_upper_bound": fitted_upper,
                    "fitted_psi": reference,
                    "delta_from_fitted": float(estimate.psi - reference),
                    # What a reader of the row needs to draw it: the null follows the scale,
                    # and the interval columns hold this coverage level.
                    "scale": str(estimate.scale),
                    "level": 1.0 - float(estimate.alpha),
                    # A composite fit divides by a product of factors, and a bound moves
                    # some of them only, so the row names the factors it truncated.
                    **({} if moved is None else {"truncated_factor": moved}),
                    **({"treatment_mechanism": "known"} if known else {}),
                    # The retarget classified the swept fit again, so an experimental
                    # configuration keeps its label and the sentence that names the condition.
                    **(
                        {"support": "experimental"}
                        if estimate.support.label == "experimental"
                        else {}
                    ),
                    **(
                        {"support_reason": estimate.support.reason}
                        if estimate.support.label == "experimental"
                        or support_conditions(estimate.support.reason)
                        else {}
                    ),
                }
            )

    keys = list(dict.fromkeys(key for row in rows for key in row))
    payload = {key: [row.get(key) for row in rows] for key in keys}
    return result.data.frame_like(payload)


def _explicit_grid(
    bounds: Any, pair_for: Callable[[float], tuple[float, float]], *, mechanism: bool
) -> list[tuple[float, float]]:
    """An explicit point grid as sorted, distinct bound pairs, or a ``ValueError`` naming the entry.

    A number ``b`` is the documented shorthand (``(b, 1 - b)`` on ``g(W)``, ``(b, 1)`` on the
    observation axis) and must lie in (0, 0.5), the range the estimator's own bounds accept. On
    ``g(W)`` an entry may also be a ``(lower, upper)`` pair with ``0 < lower < upper < 1``, the
    form an asymmetric fitted pair takes. A repeated pair is evaluated once, as the default grid
    and the longitudinal curve do, and an empty grid is refused because it names no row.
    """
    pairs: set[tuple[float, float]] = set()
    for entry in bounds:
        if isinstance(entry, (str, bytes)):
            raise ValueError(
                f"a truncation bound must be a number or a (lower, upper) pair; got {entry!r}"
            )
        if np.ndim(entry) == 0:
            lower = float(entry)
            if not 0.0 < lower < 0.5:
                raise ValueError(f"truncation bounds must lie in (0, 0.5); got {lower}")
            pairs.add(pair_for(lower))
            continue
        if mechanism:
            raise ValueError(
                "the observation-axis curve takes a number b for the pair (b, 1), not a "
                f"pair; got {entry!r}"
            )
        values = tuple(float(value) for value in np.ravel(entry))
        if len(values) != 2 or not 0.0 < values[0] < values[1] < 1.0:
            raise ValueError(
                "a truncation bound pair must be (lower, upper) with 0 < lower < upper < 1; "
                f"got {entry!r}"
            )
        pairs.add((values[0], values[1]))
    if not pairs:
        raise ValueError(
            "bounds is empty, so the curve has no row to evaluate; pass at least one bound, "
            "or bounds=None for the default grid"
        )
    return sorted(pairs)


def _known_bound_refusal(result: TMLEResult, pair: tuple[float, float]) -> Refusal | None:
    """A numeric trial must respect the declarations on both populations."""
    known = result.data.known_treatment
    if known is None:
        return None
    mechanism = KnownPropensity(np.asarray(known.values, dtype=float), result.data.arm_codes)
    count = int(np.count_nonzero(mechanism.truncate(pair).units))
    if count:
        return moved_known_values_refusal(count, pair, known.values)
    for repeat in result.repeats:
        companion = repeat.nuisance.companion
        if companion is not None and getattr(repeat.nuisance.reduced, "treatment_policy", None):
            refusal = evaluation_bound_refusal(companion.data, pair)
            if refusal is not None:
                return refusal
    return None


def _select(estimands: Any, reported_targets: dict[str, str]) -> tuple[str, ...]:
    """The reported parameters an ``estimands=`` request selects, in report order.

    A reported parameter selects its own row.  A registered target name selects every
    reported alias of that target, because the two spellings coincide only on a two-armed
    fit: ``estimands=["ey"]`` has to keep working on a fit that reports ``ey[low]``,
    ``ey[medium]`` and ``ey[high]``, where the target is the name a caller has.

    Every other name is refused here, before the first retarget.  It has no fitted pair
    and no fitted estimate, so every row it would fill is undefined.  A typed arm label
    the fit does not carry, such as ``ey[nope]``, is one of those: it is not stemmed back
    to ``ey`` and answered with the whole target.  An empty request is refused for the
    same reason, and at the same point, because it names no row for the sweep to emit.
    """
    requested = tuple(dict.fromkeys(estimands))
    if not requested:
        raise CapabilityError(
            "estimands= selected no parameter; pass at least one of "
            f"{list(reported_targets)}, or None for every parameter this fit reported",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    targets = [
        name for name in dict.fromkeys(reported_targets.values()) if name not in reported_targets
    ]
    unknown = [
        name
        for name in requested
        if name not in reported_targets and name not in reported_targets.values()
    ]
    if unknown:
        also = f"; or a target name whose reported arms it selects: {targets}" if targets else ""
        raise CapabilityError(
            f"parameter(s) {unknown} were not reported by this fit; "
            f"choose from {list(reported_targets)}{also}",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    selected = [
        alias
        for name in requested
        for alias in (
            (name,)
            if name in reported_targets
            else tuple(a for a, target in reported_targets.items() if target == name)
        )
    ]
    return tuple(dict.fromkeys(selected))


def _target_name(result: TMLEResult, name: str) -> str:
    """Return a reported alias's target, using its stem when no key was recorded."""
    # A direct estimator result can leave the mapping empty. Its alias stem is then
    # the only available target name.
    keys = result.parameter_keys
    key = keys.get(name) if keys else None
    return key.estimand if key is not None else parameter_stem(name)


def _fitted_bound_pair(result: TMLEResult, target: str, *, mechanism: bool) -> tuple[float, float]:
    """The fitted mechanism pair applicable to one registered target."""
    if mechanism:
        return float(result.config.missingness_bound), 1.0
    group = TARGETS[target].group
    return g_bounds_for(group, result.config.g_bounds, result.config.g_bounds_conditional)


def _moved_factor(result: TMLEResult, mechanism: bool) -> str | None:
    """Which factors of a composite mechanism the swept bound truncates, or ``None``.

    Only a composite-indicator fit divides by a product that a bound moves in part.  The
    ``g_bounds`` axis truncates the treatment factor alone.  The mechanism axis truncates
    each observation factor.  The composite itself is clipped inside the product of the
    factor floors, which follows both.
    """
    if result.extra.get("missing_data") != "composite":
        return None
    name = result.data.treatment_name
    design = _design_factors(result)
    if not mechanism:
        if design:
            return design[0]
        conditioning = ", Delta_A=1" if result.data.has_missing_treatment else ""
        return f"P({name}=a|W{conditioning})"
    outcome_label, treatment_label = _observation_labels(result)
    factors = []
    if result.nuisance.missingness is not None:
        factors.append(outcome_label if design else f"P(Delta=1|{name}=a,W)")
    if result.nuisance.treatment_observation is not None:
        factors.append(treatment_label)
    return " and ".join(factors)


def _design_factors(result: TMLEResult) -> tuple[str, ...]:
    """The factor labels of a per-arm outcome-adaptive fit, or an empty tuple.

    Such a fit regresses each factor on ``Qbar(a, W)``, not on ``W``, so the report names
    the factor it fitted. :class:`~cleverly.estimators.ctmle.CTMLEOutcomeAdaptiveFit`
    lists them, the treatment factor first.
    """
    return tuple(getattr(result.ctmle_selection, "factors", ()))


def _composed_row(
    result: TMLEResult, has_observation: bool, has_intermediate: bool, has_recording: bool
) -> str:
    """The name of a fit's derived denominator row.

    A per-arm outcome-adaptive fit regresses each factor on ``Qbar(a, W)``, and inside each
    baseline stratum with ``strata=``. Its product is the composite indicator's probability
    given that design, so the row names the design's conditioning set, which the fit's
    treatment factor label states. Every other fit names ``W``.
    """
    name = _COMPOSED_ROWS[has_observation, has_intermediate, has_recording]
    design = _design_factors(result)
    if not design or has_intermediate:
        return name
    condition = _DESIGN_CONDITIONS[1] if design[0].endswith(",S)") else _DESIGN_CONDITIONS[0]
    return _DESIGN_ROWS[name, condition]


def _observation_labels(result: TMLEResult) -> tuple[str, str]:
    """The labels of the outcome and of the treatment observation factor of a fit."""
    design = _design_factors(result)
    outcome = next((f for f in design if f.startswith("P(Delta=1|")), "P(Delta=1|A,W)")
    treatment = next((f for f in design if f.startswith("P(Delta_A=1|")), TREATMENT_OBSERVATION)
    return outcome, treatment


def _clipped_fraction(result: TMLEResult, pair: tuple[float, float], mechanism: bool) -> float:
    """Share of the nuisance the bound would clip, for whichever bound is swept.

    The treatment branch asks :meth:`~cleverly.estimators._nuisance.Propensity.truncate`
    and reports the share of **units** it moves at ``pair``.  A unit is one row of the
    mechanism, and one binding denominator is enough to make that row use a bounded
    rather than fitted mechanism value.  The share therefore belongs to the pair it was
    evaluated at, and it
    equals the :func:`positivity_report` figure only at that report's own pair.  A
    continuous treatment fits no arms at all, and the share is ``nan`` there rather than
    a claim that the bound moved nothing.

    The mechanism branch has one column per arm as well, but its bound is applied cell by
    cell and is reported that way.
    """
    if not mechanism:
        truncation = result.nuisance.propensity.truncate(pair)
        rows = _design_rows(result)
        if rows is None or np.asarray(truncation.clipped).shape[1] == 0:
            return truncation.fraction
        # A two-phase fit's mechanism is read on the phase-two rows only (X7).
        return float(np.mean(truncation.units[rows]))
    lower, upper = pair
    # The intermediate entry must be the density for the level being targeted, not the
    # raw P(Z = 1 | A, W): at z = 0 the covariate divides by the complement, so reading
    # the array directly counts the wrong tail and reports a mirror-inverted fraction.
    # This column is not a nicety -- it is the only part of the mechanism truncation
    # curve that can detect a q_z positivity problem at all.  A density that is clipped
    # to a constant rescales both clever-covariate columns by the same factor, and the
    # fluctuation ``epsilon * h`` is invariant to that, so ``psi`` sits flat across the
    # whole sweep however badly the bound is binding.
    missingness = (
        result.nuisance.missingness_at_realised_arm(result.data.treatment)
        if not result.nuisance.fits_treatment
        else result.nuisance.missingness
    )
    candidates = [missingness, result.nuisance.treatment_observation]
    if result.nuisance.intermediate is not None and result.intermediate_value is not None:
        candidates.append(result.nuisance.intermediate_density(result.intermediate_value, 0.0))
    parts = [
        np.asarray(values, dtype=float).reshape(-1) for values in candidates if values is not None
    ]
    divisor = np.concatenate(parts)
    return float(np.mean((divisor < lower) | (divisor > upper)))
