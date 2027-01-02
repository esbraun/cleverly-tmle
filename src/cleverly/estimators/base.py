"""Shared estimator infrastructure: configuration, results and reporting.

Every TMLE variant in this library produces the same shape of result -- a set of
:class:`~cleverly.inference.ParameterEstimate` objects plus the nuisance fits and
targeting details that produced them -- so sensitivity analysis, validation and
reporting are written once, here, rather than per estimator.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

from .._assessment_cache import AssessmentCache, result_cache_token
from .._inference_status import (
    FEW_DECIDING_UNITS_STATUS,
    InferenceStatus,
    is_labelled,
    status_record,
    supplies_inference,
)
from .._interval import IntervalCheckMixin
from .._ratio_route import RatioRoute
from .._refusal import Refusal
from .._summary import Detail, Summary, check_detail
from .._support import (
    Classification,
    Support,
    SupportKey,
    Target,
    TargetInterval,
    arm_targets,
    band_shape,
    band_support,
    before_target_check,
    classify_point_fit,
    combine_support,
    declares_targets,
    experimental_for,
    kept_conditions,
    point_contrast_gap,
    qualify_derived,
    registered_rows,
    resolved_policy_maps,
    with_reference_advice,
    without_truncation,
)
from .._typing import BoolArray, FloatArray, ParameterAxis
from .._warnings import FitWarning
from ..data.causal_data import CausalData
from ..exceptions import (
    CapabilityError,
    DataError,
    RefusalReason,
    refuse_after_repeats,
    refuse_inference,
)
from ..fluctuation.iterative import Fluctuation
from ..inference.bootstrap import BootstrapResult
from ..inference.cluster import (
    EffectiveClusters,
    effective_clusters,
)
from ..inference.delta import Transform, log_odds_ratio_influence, log_ratio_influence
from ..inference.influence import (
    ClusterReference,
    LeverageCorrection,
    ParameterEstimate,
    Scale,
    apply_leverage,
    combined_leverage,
    deciding_reference,
    make_estimate,
    median_estimates,
    minimum_reference_df,
    spread_name,
    stamp_inference,
    with_precedent_status,
    without_leverage,
)
from ..inference.multiplier import SimultaneousBands, band_columns
from ..inference.results import (
    _DEFAULT_DIFFERENCE,
    RatioKind,
    RepeatSpread,
    as_reported,
    check_transform_scale,
    estimand_floor_reasons,
    estimand_floors,
    estimate_covariance,
    estimate_curves,
    leverage_scaled,
    median_covariance,
    median_derived,
    ratio_contrast,
    ratio_function,
    refuse_odds_ratio,
    reported_status,
    select_estimates,
    shared_family,
    smooth_contrast,
    sole_estimate,
    with_derived_bootstrap,
)
from ..inference.results import repeat_spread as shared_repeat_spread
from ..learners.crossfit import CrossFitPlan, SplitPlan
from ..provenance import Provenance
from ..targets import TARGETS, all_names, resolve_estimands
from ..targets.base import arm_alias, parameter_name
from ..utils.frames import columns_of, emit_frame
from ..utils.memos import without_memos
from ._nuisance import NuisanceEstimates, PointSplit, RepeatFit, point_split
from .targeting import TargetingSpec

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._design_width import ModelName
    from ..assessment import (
        AssessmentReport,
        DiagnosticsFacade,
        Replayability,
        SensitivityFacade,
        ValidationReport,
    )
    from ..learners.kept import FittedLearners
    from ..validation.score import ScoreCheck
    from .ctmle import CTMLEDerivativeFit, CTMLEOutcomeAdaptiveFit, CTMLESelection

__all__ = [
    "ALL_ESTIMANDS",
    "DEFAULT_ESTIMANDS",
    "MEAN_GROUP_ESTIMANDS",
    "CVTargeting",
    "TMLEConfig",
    "TMLEResult",
    "TMLEResultSet",
    "resolve_estimands",
]

#: Estimands available from a classic point-treatment fit, in report order.  Derived
#: from the registry rather than declared here, so a registered target appears in it
#: automatically and the two cannot disagree.
ALL_ESTIMANDS: tuple[str, ...] = all_names()

#: Estimands produced by the two-column ``mean`` fluctuation.
MEAN_GROUP_ESTIMANDS: frozenset[str] = frozenset(
    name for name, target in TARGETS.items() if target.group == "mean"
)

#: The default report for a continuous outcome.  A binary outcome additionally gets
#: ``rr`` and ``or``, which are only defined when the means are probabilities.
#:
#: Spans every parameter axis, so it is a *listing* rather than a report any one fit
#: produces: no fit reports ``ate`` and ``ey_regime`` and ``ey_policy`` together, because
#: declaring ``interventions=`` or ``policies=`` switches which axis is in scope.  Use
#: :func:`~cleverly.targets.default_names` with the fit's axis for the report itself.
DEFAULT_ESTIMANDS: tuple[str, ...] = tuple(
    name for name, target in TARGETS.items() if target.in_default_set
)


#: The two summaries of the ATT and ATC after targeting (``TMLE(conditional_form=)``).
CONDITIONAL_FORMS: tuple[str, ...] = ("arm_mean", "known_score")


class _DrawCorrection:
    """The arm leverage correction of an estimate derived after repeated splits.

    A repeated fit corrects its median report, and its stored draws carry no correction. Each
    draw's inputs take theirs at that draw's own counts, so the derived estimate reads its arms,
    the draw enters the median at its uncorrected variance, and the median takes one correction
    over the draws, as a fitted estimate does. The methods run in the order the draws do. A
    case-control fit, which maps its curves after the correction, refuses repeated splits.
    """

    def __init__(self, result: Any) -> None:
        self._counts = result.estimator._correction_counts(result)
        self._reference = result.estimator._leverage_reference(result.data, result.estimates)
        self._started = 0
        self._records: list[LeverageCorrection] = []

    def corrected(
        self, estimates: Mapping[str, ParameterEstimate]
    ) -> Mapping[str, ParameterEstimate]:
        """The next draw's estimates under the correction at its own counts."""
        from ._arm_leverage import with_draw_leverage

        index = self._started
        self._started += 1
        return (
            estimates
            if self._counts is None
            else with_draw_leverage(estimates, self._counts[index], self._reference)
        )

    def uncorrected(self, estimate: ParameterEstimate) -> ParameterEstimate:
        """A draw's derived estimate at its uncorrected variance; its record is kept."""
        raw, record = without_leverage(estimate)
        if record is not None:
            self._records.append(record)
        return raw

    def applied(self, median: ParameterEstimate) -> ParameterEstimate:
        """The median under the one correction of its draws."""
        if self._records:
            record = replace(
                combined_leverage(self._records), total_variance=float(median.variance)
            )
            median = apply_leverage(median, record)
        return median


def _same_log_interval(
    ratio: ParameterEstimate, native: ParameterEstimate, *, reverse: bool
) -> bool:
    """Verify the registered interval, allowing inversion on the log scale."""
    if (
        native.scale != "ratio"
        or native.transform is not None
        or ratio.log_psi is None
        or native.log_psi is None
        or ratio.interval_scale != native.interval_scale
        or ratio.alpha != native.alpha
        or ratio.inference != native.inference
        or ratio.covariance_rule != native.covariance_rule
        or ratio.reference_df != native.reference_df
        or ratio.curve_t_reference != native.curve_t_reference
        or (ratio.leverage is None) != (native.leverage is None)
        or (ratio.centring is None) != (native.centring is None)
    ):
        return False
    if (
        ratio.centring is not None
        and native.centring is not None
        and not np.array_equal(ratio.centring, native.centring)
    ):
        return False
    sign = -1 if reverse else 1
    if not np.allclose(
        ratio.influence_curve, sign * native.influence_curve, rtol=1e-12, atol=1e-14
    ):
        return False
    if (
        ratio.leverage is not None
        and native.leverage is not None
        and not np.isclose(
            ratio.leverage.multiplier, native.leverage.multiplier, rtol=1e-12, atol=0
        )
    ):
        return False
    lower, upper = native.plugin_interval
    if reverse:
        if lower <= 0 or upper <= 0:
            return False
        lower, upper = 1 / upper, 1 / lower
    return bool(
        np.allclose(
            (ratio.log_psi, ratio.variance, ratio.effective_df or 0, *ratio.plugin_interval),
            (sign * native.log_psi, native.variance, native.effective_df or 0, lower, upper),
            rtol=1e-12,
            atol=0,
        )
    )


#: The two fold-level reports of a :class:`CVTargeting`.
_FoldReport = Literal["fold_evaluated", "pooled"]


@dataclass(frozen=True)
class TMLEConfig:
    """A snapshot of the settings a fit actually used.

    Recorded on the result so a reported number can always be traced back to the
    bounds, folds and submodel that produced it -- including values the estimator
    resolved itself, such as ``g_bounds="auto"``.
    """

    family: str
    #: Everything the targeting step needs that is not data.  Held as one object
    #: rather than as loose fields so that re-solving a fluctuation -- the truncation
    #: curve, the MNAR tilt, the C-TMLE search -- needs the config and not the live
    #: estimator that produced it.
    targeting_spec: TargetingSpec
    targeting_scheme: str
    cross_fit: bool
    n_folds: int
    g_bounds: tuple[float, float]
    g_bounds_conditional: tuple[float, float]
    missingness_bound: float
    q_bounds: tuple[float, float] | None
    screen_treatment: bool
    estimands: tuple[str, ...]
    alpha_sig: float
    random_state: int | None = None
    n_bootstrap: int = 0
    cv_evaluation: bool = False
    auto_bounds_n: float | None = None
    #: Which mechanisms ``missingness_bound`` was actually applied to -- empty when the
    #: fit had neither missing outcomes nor an intermediate variable, in which case the
    #: bound exists on the config but never touched anything.
    bounded_mechanisms: tuple[str, ...] = ()
    #: Whether a treatment mechanism was estimated.  ``False`` only for the
    #: missing-outcome natural-course mean, whose clever covariate divides by the
    #: response probability alone.  Recorded rather than re-derived from the estimand
    #: list, because "reports ey_obs and bounded some mechanism" is true of fits that
    #: did estimate and truncate ``g`` -- and those fits must still print the bound they
    #: applied.
    fits_treatment: bool = True
    #: Whether an outcome regression was fitted.  ``False`` for an AdaptiveIPTW fit and
    #: for a fit whose only estimand reads the observed law alone (the complete-outcome
    #: natural-course mean), which runs no learner; the summary then names no outcome
    #: model and no out-of-fold predictions.
    fits_outcome: bool = True
    #: Whether the fit ran no learner at all (the complete-outcome natural-course mean,
    #: which reads the observed law alone).  The summary then reports no folds; a fit
    #: that skips only some nuisances (AdaptiveIPTW's missingness model) still has them.
    fits_no_learner: bool = False
    #: ``"known"`` when the fit divided by a mechanism the data declares known
    #: (:attr:`~cleverly.data.CausalData.known_treatment`), else ``"estimated"``.  Recorded
    #: so a result read back from disk says which one its interval rests on.
    treatment_mechanism: str = "estimated"
    #: The route of a policy fit's density ratio and the rule that chose it
    #: (:func:`~cleverly._ratio_route.resolve_ratio`); ``None`` for a fit with no policy.
    ratio_route: RatioRoute | None = None
    #: Whether the outcome regression was fitted once per treatment arm
    #: (``outcome_by_arm=True``) rather than once on the covariates and the treatment.
    outcome_by_arm: bool = False
    #: How the ATT and ATC were summarized (``TMLE(conditional_form=)``): ``"arm_mean"``,
    #: the mean over the conditioning arm, or ``"known_score"``, the plug-in weighted by
    #: the declared mechanism.
    conditional_form: str = "arm_mean"
    #: Whether the treatment is a continuous dose, whose policy ratio reads a density that
    #: no bound truncates.  A categorical treatment's policy ratio reads the bounded
    #: propensity, so its summary prints the bound.
    continuous_treatment: bool = False
    #: The arm code every contrast estimand is taken against.  Part of the *estimand*
    #: rather than a setting: ``ate[medium vs low]`` and ``ate[medium vs high]`` are
    #: different parameters, so which one was reported has to be recorded alongside the
    #: number.  ``0.0`` -- the lowest arm -- unless the caller chose otherwise.
    reference_arm: float = 0.0
    #: What this fit's parameters are indexed by -- see
    #: :attr:`~cleverly.Target.parameter_axis`.  Recorded rather than inferred from the
    #: estimand names, so a result read back from disk can say what it reported without
    #: parsing them.
    parameter_axis: ParameterAxis = "arm"
    #: The fold policy the caller *declared*, as against ``n_folds`` above, which is the
    #: count the fit actually ran.  The two come apart without leaving a trace otherwise:
    #: ``resolve_n_folds`` caps the count at the rarest stratum and again at the cluster
    #: count, each with a warning that is gone by the time anyone reads the result.
    #: Defaulted so that every existing construction and ``dataclasses.replace`` keeps
    #: working untouched.
    crossfit: CrossFitPlan = field(default_factory=CrossFitPlan)
    #: The support key the fit was classified under, read before any learner ran. Saved
    #: with the result, so a result read back from disk says what its label rested on.
    #: ``None`` on a config built outside a classified fit.
    support_key: SupportKey | None = None
    #: The group-A conditions the fit met when it was preflighted. Saved with the result, so a
    #: retarget of the fit's nuisances labels its estimates with the conditions of the fit
    #: instead of preflighting again on data that may have changed.
    support_conditions: tuple[Refusal, ...] = ()
    #: The most covariate columns that a nuisance model of the fit built
    #: (:func:`~cleverly._design_width.fitted_columns`), read when the fit ran. A user may
    #: change the result's own learners to refit it, and the predictions do not change with them.
    #: ``"unread"`` on a config that no point fit completed.
    fitted_columns: float | Literal["unread"] | None = "unread"
    #: The nuisance models of the fit that hold a part with no column count, such as a tree
    #: (:func:`~cleverly._design_width.uncounted_models`), read with ``fitted_columns``.
    uncounted_models: frozenset[ModelName] | Literal["unread"] = "unread"

    # Read-through to the spec, so the settings appear once and cannot drift.
    @property
    def fluctuation(self) -> str:
        return self.targeting_spec.fluctuation

    @property
    def targeting(self) -> str:
        return self.targeting_spec.targeting

    @property
    def alpha(self) -> float | str:
        return self.targeting_spec.alpha

    @property
    def target_weights(self) -> bool:
        return self.targeting_spec.target_weights

    @property
    def estimator_name(self) -> str:
        """Which of the three cross-fitting constructions this fit actually ran.

        Worth naming rather than reporting the raw settings: one common update over the
        validation losses is the source CV-TMLE targeting step, while a separate update
        per fold is an optional extension with different finite-sample behavior.
        """
        if not self.cross_fit:
            return "TMLE (in-sample nuisances)"
        if self.targeting_scheme == "pooled":
            return "fold-evaluated CV-TMLE" if self.cv_evaluation else "stacked CV-TMLE (Levy)"
        return (
            "fold-specific fold-evaluated TMLE"
            if self.cv_evaluation
            else "fold-specific targeted TMLE"
        )


def _other_report(
    estimates: dict[str, ParameterEstimate], report: _FoldReport, headline: _FoldReport
) -> dict[str, ParameterEstimate]:
    """A fold-level report, experimental when it is not the construction the result reports.

    The fit's classification describes the result, so its row speaks for the report that the
    result carries. The other report is a different estimator, and takes no label from it.

    Parameters
    ----------
    estimates : dict of str to ParameterEstimate
        The report, stamped with the fit's classification.
    report, headline : {"fold_evaluated", "pooled"}
        Which report this is, and which one the result carries.

    Returns
    -------
    dict of str to ParameterEstimate
        ``estimates`` when the two agree. Otherwise each supported record is experimental and
        cites no study, and an experimental one keeps its own reason. No number changes.
    """
    if report == headline:
        return estimates
    reason = (
        f"This is the {report.replace('_', '-')} report of a fit whose result is the "
        f"{headline.replace('_', '-')} one. The studies behind the result's label did not score "
        "this report."
    )
    return {
        name: replace(
            estimate,
            support=replace(
                estimate.support,
                label="experimental",
                reason=" ".join([reason, *kept_conditions(estimate.support)]),
                evidence=(),
            ),
        )
        if estimate.support.label == "supported"
        else estimate
        for name, estimate in estimates.items()
    }


@dataclass(frozen=True)
class CVTargeting:
    """Fold-level detail from a cross-validated TMLE fit.

    The original CV-TMLE evaluates updated fold-specific distributions one fold at a
    time.  Its usual pooled targeting step fits one common ``epsilon`` by minimising the
    equal average of their validation losses; :attr:`epsilon` records that update.  Levy's
    easy implementation instead stacks the out-of-fold predictions, targets and evaluates
    them just like one ordinary TMLE. That stacked construction is the package default,
    defined here by Levy (2018). The pinned ``tmle3`` source snapshot in the references
    implements the same path by requesting its ``"validation"`` likelihood in
    ``tmle3_Update``; it is corroborating implementation evidence, not the specification.
    The optional ``targeting_scheme="fold"`` extension fits one update per fold; those
    coefficients are kept separately in :attr:`fold_epsilon`.

    The two reports here are genuinely different estimators, not two views of one.
    :attr:`pooled` stitches the updated validation predictions together and evaluates the
    estimand once over the whole sample; :attr:`fold_evaluated` evaluates it inside each
    fold and averages, which is the construction Zheng & van der Laan (2011) analyse.  They
    coincide exactly for estimands linear in the targeted predictions at equal fold
    sizes -- ``ate``, ``ey1``, ``ey0`` -- and diverge for ``rr``, ``or``, ``att`` and
    ``atc``, where a ratio of means is not a mean of ratios and the pooled conditional
    effects weight by the whole sample's arm share rather than each fold's.  Which one
    ``result[name]`` carries is set by ``TMLE(cv_evaluation=...)``.

    The fit builds this object only under ``cv_evaluation=True`` or
    ``targeting_scheme="fold"``.  A default stacked fit returns ``result.cv_targeting``
    as ``None``, and ``result[name]`` is then the stacked (Levy) report.  :attr:`pooled`
    is the whole-sample plug-in at the fitted fluctuation.  Under ``cv_evaluation=True``
    that fluctuation minimises the fold-reweighted loss, which multiplies each fold's
    weights by ``n / (V * sum(w_fold))``.  :attr:`pooled` therefore equals the stacked
    report only when every fold has equal weight mass, which for unweighted rows means
    equal fold sizes.  Under ``targeting_scheme="fold"`` it is the stitched report of the
    fold-targeted predictions.

    The evidence label belongs to the construction the result reports, which :attr:`headline`
    names. The estimates of the other report therefore read ``experimental`` on every fit,
    whatever label the result carries. The estimates of the named report have the points of the
    result, without its correction for few rows in an arm, and none of them reads ``supported``
    where the result's estimate is experimental.

    Under ``repeats=R`` the fields divide by what they are.  The three that are
    *estimates* -- :attr:`pooled`, :attr:`fold_evaluated` and :attr:`variance` -- follow every
    draw, exactly as the headline report does. The four that are indexed *by fold* --
    :attr:`n_folds`, :attr:`fold_sizes`, :attr:`fold_estimates`, :attr:`fold_epsilon` --
    describe the first draw alone, because fold 3 of one draw is not fold 3 of another
    and there is no correspondence along which to combine them. :attr:`repeats` says how
    many draws the first three cover.

    Attributes
    ----------
    variance : dict of str to float
        The cross-validated variance of Zheng & van der Laan (2011) -- the fold-averaged
        second moment of the fold-specific influence curves -- per estimand.  Its square
        root is the standard error attached to :attr:`fold_evaluated`; the pooled report
        carries the ordinary influence-curve one.  The two agree when the folds are
        balanced and the score equation is solved, so a gap between them is itself
        informative. Over ``R`` draws, the median aggregation adds each point's squared
        displacement before taking the median across draws, and the mean aggregation of
        a learned-rule fit is the second moment of the mean curve. :attr:`std_error` returns
        the square root at ``"influence_curve"`` and refuses at every other status;
        :attr:`plugin_std_error` returns it at every status.
    std_error : dict of str to float
    fold_estimates:
        Per-estimand tuple of fold-specific plug-in estimates, from the first draw.
        Estimands that some fold could not evaluate (a fold without positive weight, a
        boundary counterfactual mean, a fold whose rows do not identify the coefficients of
        ``msm=`` or ``effect_modification=``) are absent, and their omission was warned about at
        fit time.
    epsilon:
        Per-targeting-group common fluctuation coefficient.  For the fold-specific
        extension this is only the mass-weighted summary reported by ``Fluctuation``.
    fold_epsilon:
        Per-targeting-group tuple of fold-specific fluctuation coefficients, from the
        first draw. Empty for common pooled-validation targeting.
    headline : {"fold_evaluated", "pooled"}
        The report that ``result[name]`` carries, which ``TMLE(cv_evaluation=...)`` sets.
    pooled, fold_evaluated:
        The two reports, per estimand, combined over every draw by :attr:`aggregate`.
    repeats:
        How many cross-fitting draws :attr:`pooled`, :attr:`fold_evaluated` and
        :attr:`variance` cover.
    aggregate : {"median", "mean"}
        How the draws combine. ``"median"`` is the rule above. A learned-rule fit takes
        ``"mean"``: the mean point, and each report's own variance rule applied to the
        mean of the draws' curves, because each draw defines its own target and the median
        of the draw estimates estimates no defined parameter.
    inference : str
    plugin_std_error : dict of str to float
    """

    n_folds: int
    fold_sizes: tuple[int, ...]
    variance: dict[str, float]
    fold_estimates: dict[str, tuple[float, ...]]
    epsilon: dict[str, tuple[float, ...]]
    fold_epsilon: dict[str, tuple[tuple[float, ...], ...]]
    headline: Literal["fold_evaluated", "pooled"]
    pooled: dict[str, ParameterEstimate] = field(default_factory=dict)
    fold_evaluated: dict[str, ParameterEstimate] = field(default_factory=dict)
    repeats: int = 1
    aggregate: Literal["median", "mean"] = "median"
    #: Name of the dataframe backend the fit's data arrived in, as on every other
    #: report here.
    backend: str | None = None

    @property
    def inference(self) -> InferenceStatus:
        """The inference status both reports declare.

        Read off the stamped estimates of :attr:`pooled` and :attr:`fold_evaluated` rather than
        stored, so the fold-level report cannot claim a status its own estimates do not
        carry. ``"influence_curve"`` when neither report holds an estimate. A mix raises
        :class:`ValueError`, as :attr:`TMLEResult.inference_status` does.
        """
        reports = {
            f"{label}[{name}]": estimate
            for label, report in (
                ("pooled", self.pooled),
                ("fold_evaluated", self.fold_evaluated),
            )
            for name, estimate in report.items()
        }
        return reported_status(reports)

    @property
    def std_error(self) -> dict[str, float]:
        """Cross-validated standard error per estimand.

        It reads the fit's curve, at the calibrated propensity on a point ``TMLE`` fit that
        calibrates (``calibrate_propensity``), without the arm leverage factor (X151-F5) that
        the reported ``ParameterEstimate.std_error`` holds. So the two differ on a fit that
        takes the factor, and :attr:`pooled` carries none either.

        Raises
        ------
        CapabilityError
            When :attr:`inference` supplies no inference. Read :attr:`plugin_std_error`
            for the same numbers as a diagnostic.
        """
        refuse_inference(self.inference, operation="CVTargeting.std_error")
        return self.plugin_std_error

    @property
    def plugin_std_error(self) -> dict[str, float]:
        """The square root of :attr:`variance` per estimand, at every inference status.

        :attr:`std_error` under a name that makes no coverage claim. At a
        non-inferential status it is a diagnostic and not a standard error.
        """
        return {name: float(np.sqrt(value)) for name, value in self.variance.items()}

    def stamped(
        self,
        status: InferenceStatus | Mapping[str, InferenceStatus],
        reference: ClusterReference | None = None,
        classification: Classification | None = None,
    ) -> CVTargeting:
        """This report with both fold-level reports declaring ``status``.

        The one stamp for the fold-level reports. ``TMLE._retarget_detailed`` applies it
        when it builds the report, and the fit's score check applies it again. The
        classification describes the result, so only the report that :attr:`headline` names
        takes its label. A supported estimate of the other report becomes experimental.

        Parameters
        ----------
        status : str or mapping of str to str
            One of :data:`~cleverly.inference.influence.InferenceStatus`, or one per estimand
            (:func:`~cleverly.inference.influence.stamp_inference`).
        reference : ClusterReference or None, default=None
            The rows each estimate reads on a clustered fit, which set the Student t
            reference of an inferential estimate. The fold-evaluated report reads it with
            :meth:`~cleverly.inference.influence.ClusterReference.with_fold_evaluated`.
        classification : Classification or None, default=None
            The classification of the fit, which gives each estimate its support.

        Returns
        -------
        CVTargeting
            A copy whose :attr:`pooled` and :attr:`fold_evaluated` estimates are stamped by
            :func:`~cleverly.inference.influence.stamp_inference`, with every number
            unchanged and no supported estimate in the report that is not the result's.
        """
        fold_reference = (
            None
            if reference is None
            else reference.with_fold_evaluated(self.fold_evaluated, self.n_folds)
        )
        return replace(
            self,
            pooled=_other_report(
                stamp_inference(self.pooled, status, reference, classification),
                "pooled",
                self.headline,
            ),
            fold_evaluated=_other_report(
                stamp_inference(self.fold_evaluated, status, fold_reference, classification),
                "fold_evaluated",
                self.headline,
            ),
        )

    def to_frame(self, data: CausalData | None = None) -> Any:
        """One row per estimand: both reports, the CV standard error and the spread.

        The two standard-error columns take their names from
        :func:`~cleverly.inference.influence.spread_name`. At a labelled status the frame
        also carries an ``inference`` column naming it. At a status that withholds its
        interval the columns read ``cv_plugin_std_err`` and ``pooled_plugin_std_err``.
        ``fold_evaluated_support`` and ``pooled_support`` hold the evidence label of each
        report's estimate.
        """
        names = list(self.variance)
        errors = self.plugin_std_error
        status = self.inference
        payload: dict[str, Any] = {"estimand": names}
        if is_labelled(status):
            payload["inference"] = [status for _ in names]
        payload |= {
            "fold_evaluated_psi": [self.fold_evaluated[name].psi for name in names],
            "pooled_psi": [self.pooled[name].psi for name in names],
            spread_name("cv_std_err", status): [errors[name] for name in names],
            spread_name("pooled_std_err", status): [
                self.pooled[name].plugin_std_error for name in names
            ],
            "fold_sd": [
                float(np.std(self.fold_estimates[name], ddof=1))
                if len(self.fold_estimates.get(name, ())) > 1
                else float("nan")
                for name in names
            ],
            "fold_evaluated_support": [self.fold_evaluated[name].support.label for name in names],
            "pooled_support": [self.pooled[name].support.label for name in names],
        }
        return emit_frame(payload, data, backend=self.backend)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """A printable report of both cross-validated reports, like a statsmodels summary.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds a Settings section.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text, with the parts as data.
        """
        from .._summary import check_detail
        from ._method_summary import cv_summary

        return cv_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._method_summary import cv_repr

        return cv_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


@dataclass(frozen=True)
class TMLEResult(IntervalCheckMixin, Mapping[str, ParameterEstimate]):
    """Store a fitted point-treatment TMLE result.

    Behaves like a mapping from estimand name to
    :class:`~cleverly.inference.ParameterEstimate`, and carries the nuisance fits so
    that sensitivity and validation analyses can be run without refitting.

    Parameters
    ----------
    estimates : dict of str to ParameterEstimate
        Estimates keyed by stable parameter alias.
    _repeats : tuple of RepeatFit
        One :class:`~cleverly.estimators._nuisance.RepeatFit` per draw of the
        cross-fitting split -- a one-element tuple for an ordinary fit, ``R`` of them
        under ``repeats=R``.  This is where the nuisances and the fluctuations actually
        live; :attr:`nuisance` and :attr:`fluctuations` read through to the first entry,
        which is what keeps every analysis written against a single fit working unchanged.
        Anything that must account for *all* the draws -- and every analysis that produces
        a number, as against one that describes a mechanism, must -- iterates this.
    data : CausalData
        Validated study data and dataframe backend.
    config : TMLEConfig
        Normalized implementation configuration.
    estimator : Any or None
        Fitted estimator that produced this result.
    provenance : Provenance or None
        Runtime, dependency, and data fingerprints.
    simultaneous : SimultaneousBands or None
        Joint confidence bands for multi-parameter fits.
    bootstrap : BootstrapResult or None
        Optional refit-bootstrap draws and failure counts.
    intermediate_value : float or None
        The level of the intermediate variable this fit targets, as its 0/1 code, or
        ``None`` for an ordinary point-treatment fit. On a column not coded 0/1 the code
        stands for a column value, ``data.intermediate_levels[int(intermediate_value)]``,
        which ``summary()`` and the ``intermediate`` column of ``to_frame()`` report. It is
        part of the *estimand*, not a setting: every estimate here is a controlled direct
        effect holding ``Z`` at this level, and the same data yields a different parameter
        at the other one.  See
        :mod:`cleverly.estimators.direct_effect`.
    extra : dict
        Method-specific fitted artifacts.
    identified_effect : IdentifiedEffect or None
        Causal question and identifying assumptions.
    method : EstimationMethod or None
        Typed public method configuration.
    parameter_keys : dict of str to ParameterKey
        Structured identities for reported aliases.
    fitted_method : str
        Method identity stamped by the estimator; unknown for unstamped artifacts.
    solved_corrections : bool
        Whether the fit participated in the guarded correction system.
    fit_warnings : tuple of FitWarning
        The package warnings the fit raised, in first-seen order, which :meth:`summary`
        prints as notes. Set by the fit entry point.

    Attributes
    ----------
    assessment_cache : AssessmentCache
        Saved diagnostic and sensitivity outputs. Not a constructor argument, so every
        constructed result owns its own cache. A result derived with
        :func:`dataclasses.replace` therefore starts empty and cannot serve the original
        result's verdicts. Persistence restores the mapping without the constructor.

    See Also
    --------
    cleverly.ParameterEstimate : One entry of :attr:`estimates`.
    cleverly.assessment.DiagnosticsFacade : Reached as ``result.diagnostics``.
    cleverly.assessment.SensitivityFacade : Reached as ``result.sensitivity``.
    cleverly.longitudinal.LongitudinalResult : The same contract for a sequential fit.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly import ATE, CausalStudy, PointTreatment
    >>> from cleverly.datasets import make_linear_ate
    >>> frame, _ = make_linear_ate(n=200, seed=0)
    >>> study = CausalStudy(
    ...     frame,
    ...     design=PointTreatment(
    ...         outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
    ...     ),
    ... )
    >>> result = study.identify(ATE()).estimate(
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(max_iter=1000),
    ...     cross_fit=False,
    ...     random_state=0,
    ... )

    The result is a mapping from estimand alias to
    :class:`~cleverly.inference.ParameterEstimate`:

    >>> sorted(result.estimates)
    ['ate']
    >>> low, high = result["ate"].ci
    >>> low < high
    True

    The interval bounds are ordered. The default validation battery reads the fitted
    artifacts without refitting:

    >>> result["ate"].std_error > 0
    True
    >>> len(result.validate().items) > 0
    True
    """

    estimates: dict[str, ParameterEstimate]
    _repeats: tuple[RepeatFit, ...] = field(repr=False)
    data: CausalData
    config: TMLEConfig
    estimator: Any = None
    provenance: Provenance | None = None
    simultaneous: SimultaneousBands | None = None
    bootstrap: BootstrapResult | None = None
    intermediate_value: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    #: Fits made through ``CausalStudy`` record this effect. Direct estimator calls
    #: leave it unset.
    identified_effect: Any = None
    #: The normalized typed method configuration used by ``IdentifiedEffect.estimate``.
    method: Any = None
    #: Alias-to-structured-key mapping. Routing must read this rather than parse aliases.
    parameter_keys: dict[str, Any] = field(default_factory=dict)
    fitted_method: str = "unknown"
    solved_corrections: bool = False
    #: The warnings the fit raised (:mod:`cleverly._warnings`), so a summary printed later
    #: still names them.
    fit_warnings: tuple[FitWarning, ...] = ()
    #: Persistent assessment results, keyed by operation plus normalized arguments.
    #: Filling this mapping never changes the fitted parameter or its summary.
    #:
    #: ``init=False`` because the key records the operation and its arguments and nothing
    #: about the result that answered them.  ``dataclasses.replace`` used to pass the
    #: original's mapping straight through, so a result derived by ``attach_bootstrap`` --
    #: which changes ``estimates``, and therefore every sensitivity answer -- served the
    #: original's cached verdicts under a different method stamp.  A constructed result
    #: now owns an empty cache, and joblib persistence restores the saved mapping with the
    #: instance state rather than through ``__init__``.
    assessment_cache: AssessmentCache = field(default_factory=AssessmentCache, init=False)

    #: Which family of assessment declarations applies to this result.  A class constant
    #: rather than a property: the family is a property of the result *type*, and nothing
    #: a fit can do changes it.  ``cleverly.assessment`` reads it to pick the capability
    #: table.  The method identity is :attr:`fitted_method`, which is the only name for
    #: it, because two names for one value drift.
    assessment_family: ClassVar[str] = "point"

    @property
    def repeats(self) -> tuple[RepeatFit, ...] | tuple[PointSplit, ...]:
        """One raw draw for a solo fit, otherwise diagnostics without split intervals."""
        if len(self._repeats) < 2:
            return self._repeats
        return tuple(point_split(draw) for draw in self._repeats)

    # --------------------------------------------------------------- repeats

    @property
    def nuisance(self) -> NuisanceEstimates:
        """The first draw's nuisance predictions.

        The attribute every sensitivity analysis and validation diagnostic was written
        against, kept pointing at one object so that a fit with no repeats behaves exactly
        as it always has.  On a repeated fit this is draw zero of ``R`` and *nothing
        else*: it is the right thing to describe a fitted mechanism with, and the wrong
        thing to compute a reported number from.  Use :attr:`repeats` for the latter.
        """
        return self._repeats[0].nuisance

    @property
    def fitted_learners(self) -> FittedLearners | None:
        """The first draw's fitted fold learners under ``keep_learners=True``, else ``None``.

        Each draw's are on :attr:`repeats` (``result.repeats[r].nuisance.fitted_learners``);
        see :mod:`cleverly.learners.kept`.
        """
        return self._repeats[0].nuisance.fitted_learners

    @property
    def fluctuations(self) -> dict[str, Fluctuation]:
        """The first draw's solved fluctuations, keyed by target group.

        Reads through to :attr:`repeats` for the reason :attr:`nuisance` does, and carries
        the same warning: on a repeated fit this is one draw's ``epsilon`` and one draw's
        targeted ``Qbar``.
        """
        return self._repeats[0].fluctuations

    @property
    def nuisances(self) -> tuple[NuisanceEstimates, ...]:
        """Every draw's nuisance predictions, in fit order."""
        return tuple(repeat.nuisance for repeat in self._repeats)

    @property
    def estimand_floors(self) -> dict[str, int]:
        """Each estimate's own few-cluster floor, keyed by name.

        The cluster count below which the estimate reads its few-cluster label: the measured
        floor of its kind, or 40 when no study sets it (X54 (l)). Empty for an unclustered
        fit. :attr:`estimand_floor_reasons` says why an estimate reads 40.
        """
        return estimand_floors(self.estimates)

    @property
    def estimand_floor_reasons(self) -> dict[str, str]:
        """Why each estimate without a measured floor reads 40, keyed by name.

        One of :data:`~cleverly._inference_status.UNMEASURED_REASONS` per such estimate.
        """
        return estimand_floor_reasons(self.estimates)

    @property
    def n_repeats(self) -> int:
        """How many draws of the cross-fitting split this fit combined."""
        return len(self._repeats)

    @property
    def _median_draws(self) -> int:
        """How many draws the reported estimates combine by their median.

        :attr:`n_repeats` on every fit but a learned-rule one, which reports the mean over
        its splits and stores the mean of the split curves, the curve that gives its
        variance (:func:`~cleverly.interventions.learned.mean_over_splits`).  The mean is
        linear, so the joint operations read that curve as they read the one curve of a
        single draw, and the operations that refuse a median-combined fit take ``1`` here.
        """
        return 1 if self.config.parameter_axis == "learned_rule" else self.n_repeats

    @property
    def split_plan(self) -> SplitPlan:
        """Return immutable assignments for every fitted repeat.

        Bound to the rows that produced it, through the same data fingerprint
        :attr:`provenance` records.  A fold label is a *position*, so a plan is only
        meaningful for the rows it was realised on: reordering or replacing rows can change which
        units the labels refer to without changing the row count.
        :meth:`~cleverly.SplitPlan.validate` refuses a fingerprint mismatch. If the same
        units remain in the same order after a column change, reuse the labels with
        :meth:`~cleverly.SplitPlan.unbound`.

        The plan carries each repeat's :class:`~cleverly.learners.FoldOrigin` when
        :func:`~cleverly.learners.random_partition` drew every repeat, and a fit accepts
        only such a plan.  A stratified or in-sample fit returns a plan whose
        :attr:`~cleverly.SplitPlan.provenance` is ``None``: it records the split the fit
        ran, and no fit accepts it back.
        """
        return SplitPlan.from_folds(
            (repeat.folds for repeat in self._repeats),
            source_fingerprint=(
                None if self.provenance is None else self.provenance.data_fingerprint
            ),
        )

    def repeat_spread(self) -> RepeatSpread:
        r"""Split spread of the estimate across the cross-fitting draws, per estimand.

        A *diagnostic*, and emphatically not a standard error.  It measures how much the
        arbitrary fold assignment moved the answer: the ``R`` draws differ in nothing but
        the split, so this is the size of the fold noise a single fit carries silently.

        Reported **on the inference scale**, which is the scale
        :attr:`~cleverly.ParameterEstimate.std_error` is on: the original outcome scale
        for a level or a difference, and the log scale for a ratio.  A ``ratio`` estimand
        therefore contributes :math:`\mathrm{sd}(\log\hat\psi_r)`.  Read against
        :attr:`~cleverly.ParameterEstimate.std_error`: a spread that is an appreciable
        fraction of the standard error means the split mattered, and one near zero means
        the nuisance fits were stable enough that repeating bought little.  That is a way
        to read the number and not a threshold on it.  No rule in this package assigns the
        ratio a status, and
        :class:`~cleverly.validation.RepeatSpreadRow` reports it without one.  A spread taken
        on ``psi`` itself would not be comparable with the standard error of an ``rr`` or
        an ``or``, and would be wrong by roughly the estimate's own magnitude.

        A draw whose ``psi`` is not finite, or whose ratio-scale ``psi`` is not positive,
        yields ``nan`` for that estimand rather than ``-inf`` or an exception.  There is no
        spread on the inference scale to report there, and the caller needs the other
        estimands.

        What it must not be used for is inference.  It says nothing about the *sampling*
        variability of the estimand, so it is not an alternative to the reported standard
        error. The median variance rule already includes between-draw displacement. The
        mean of a learned-rule fit does not add it: each split has its own target, and the
        fit estimates their mean.

        Raises when there is only one draw, since the standard deviation of one number is
        not a diagnostic but an artefact.

        Returns
        -------
        RepeatSpread
            Standard deviation across the cross-fitting draws, per estimand, on the
            inference scale of that estimand: a ``dict`` whose ``summary()`` sets each
            spread beside the standard error it is read against.
        """
        return shared_repeat_spread(
            self.estimates,
            [repeat.psi for repeat in self._repeats],
            aggregate="mean" if self.config.parameter_axis == "learned_rule" else "median",
        )

    # ------------------------------------------------------------- accessors

    def __getitem__(self, name: str) -> ParameterEstimate:
        try:
            return self.estimates[name]
        except KeyError:
            raise KeyError(
                f"estimand {name!r} was not requested; available: {list(self.estimates)}"
            ) from None

    def __contains__(self, name: object) -> bool:
        return name in self.estimates

    def __iter__(self) -> Iterator[str]:
        return iter(self.estimates)

    def __len__(self) -> int:
        return len(self.estimates)

    @property
    def estimate(self) -> ParameterEstimate:
        """The sole parameter estimate, with an explicit refusal for multi-parameter fits."""
        return sole_estimate(self.estimates)

    @property
    def inference_status(self) -> InferenceStatus:
        """The inference status every reported estimate declares.

        One status per fit: the estimator stamps it on every estimate it produces, and
        :func:`~cleverly.inference.results.inference_status` refuses a mix with
        :class:`ValueError`. ``"influence_curve"`` when the fit reports no estimate,
        because such a fit refuses nothing.
        """
        return reported_status(self.estimates)

    def psi(self, name: str | None = None) -> float:
        """Return one point estimate.

        Parameters
        ----------
        name : str or None
            Parameter alias. ``None`` requires a single-parameter result.

        Returns
        -------
        float
            Point estimate on its reported scale.
        """
        return self.estimate.psi if name is None else self[name].psi

    @property
    def ate(self) -> ParameterEstimate:
        """The average treatment effect, the most commonly wanted estimand."""
        return self["ate"]

    @property
    def n(self) -> int:
        """Return the number of observations."""
        return self.data.n

    @property
    def influence_curves(self) -> dict[str, FloatArray]:
        """Return influence curves by parameter alias."""
        return estimate_curves(self.estimates)

    @property
    def cv_targeting(self) -> CVTargeting | None:
        """Fold-level detail for fold evaluation or fold-specific targeting.

        Carries both the stacked and original fold-evaluated reports whichever one
        ``result[name]`` was configured to show, so the two can always be compared.
        """
        value = self.extra.get("cv_tmle")
        return value if isinstance(value, CVTargeting) else None

    @property
    def ctmle_selection(
        self,
    ) -> CTMLESelection | CTMLEOutcomeAdaptiveFit | CTMLEDerivativeFit | None:
        """The collaborative selection artifact a C-TMLE fit retained, if any.

        The sibling of :attr:`cv_targeting` for the ``ctmle`` key, and typed for the same
        reason: a reader who reaches into ``extra`` gets ``Any`` and has to re-assert the
        type at every call site.  ``None`` covers both an ordinary fit and a collaborative
        result whose artifact is absent, which the reports distinguish by
        :attr:`fitted_method`.

        The two classes are imported inside the property because
        :mod:`cleverly.estimators.ctmle` imports this module, so the dependency only runs
        in the direction the package already has.
        """
        from .ctmle import CTMLEDerivativeFit, CTMLEOutcomeAdaptiveFit, CTMLESelection

        value = self.extra.get("ctmle")
        kinds = CTMLESelection | CTMLEOutcomeAdaptiveFit | CTMLEDerivativeFit
        return value if isinstance(value, kinds) else None

    # ------------------------------------------------------------- contrasts

    def covariance(self, names: Sequence[str] | None = None) -> FloatArray:
        """Return joint covariance for selected estimates.

        The estimands are *not* independent -- they are functionals of one targeted
        distribution and share most of their influence curve -- so a contrast built
        from two of them needs this rather than the two variances.  Computed from the
        influence curves at the right independent unit, so a clustered fit gets the
        cluster-level covariance.

        Each estimate declares its ``covariance_rule``, and every selection size applies
        that rule before corrections. The ordinary rule is the sample covariance of
        the curves. A fold-evaluated CV-TMLE fit declares
        ``"fold_evaluated"``: the matrix its cross-validated variance is the diagonal of,
        which sums each validation fold's cluster-robust covariance on a clustered fit
        (:func:`~cleverly.inference.cluster.fold_evaluated_covariance`). The stacked
        cross-fitted natural-course mean declares the raw second moment. A selection that
        mixes rules, or a raw second-moment selection on a clustered result, raises
        ``ValueError``.

        Within a draw, any extra variance for hidden outcomes is added only to the
        diagonal after leverage scaling. For ordinary fixed targets with inference
        this gives ``std_error**2``, which can exceed ``variance``. The addition can
        affect which draw is selected below.
        For a fitted difference read its own standard error. A custom :meth:`contrast`
        checks for hidden outcomes only where supported.

        On a fit whose :attr:`inference_status` supplies no inference, the matrix is the
        plug-in covariance of the reported curves. It is a diagnostic and it licenses no
        interval, for the reason that status records.

        On a fit that reports the median of several cross-fitting draws it is the matrix
        rule of Chernozhukov et al. (2018, equation 3.14) over the draws' estimates on their
        inference scales: each draw's covariance plus the outer product of its displacement
        from the coordinatewise median, and the draw whose matrix has the median operator
        norm (the mean of the two central ones at an even count). That matrix depends on the
        selection, so an entry can differ between two selections and from the reported
        variance; a one-name selection is the reported variance exactly. Where a selected
        name withholds inference it is the same rule over the draws' plug-in matrices, a
        diagnostic. A learned-rule fit of several splits reports the mean over its splits
        and stores the mean of their curves, so the matrix reads that curve as it reads the
        curve of one split.

        Parameters
        ----------
        names : sequence of str or None
            Aliases in output order. ``None`` selects all estimates.

        Returns
        -------
        ndarray
            Covariance matrix in the requested order.
        """
        if self._median_draws > 1:
            chosen = select_estimates(self.estimates, names)
            # The matrix rule of equation 3.14 over each draw's estimates (P1 plan 2.3 for
            # a projection fit), as LongitudinalResult.covariance applies it.
            # The fit corrects the median for arm leverage (X151-F5), so the matrix of the
            # draws takes the same scaling.
            return leverage_scaled(
                median_covariance(
                    self._draws_of(chosen, "covariance()"), chosen, cluster=self.data.cluster
                ),
                self.estimates,
                chosen,
            )
        return estimate_covariance(self.estimates, names, cluster=self.data.cluster)

    def _draws_of(self, names: Sequence[str], operation: str) -> list[dict[str, ParameterEstimate]]:
        """Each draw's estimates of ``names``, under the reported status and support record.

        A derived estimate reads every draw under the reported estimate's status, the
        precedent of the draws (:func:`~cleverly.inference.results.as_reported`), so its
        draws carry one record and the median can combine them. A fit whose draws do not
        hold every name, such as a draw built by hand, refuses ``operation``.
        """
        draws = [repeat.estimates for repeat in self._repeats]
        if any(draw is None or any(name not in draw for name in names) for draw in draws):
            refuse_after_repeats(
                self._median_draws,
                operation=operation,
                text=(
                    f"Its draws do not hold their own estimates of {list(names)}, which the "
                    "median rule over draws reads."
                ),
                reason=RefusalReason.INFERENCE_GAP,
                alternative=(
                    "For inference on a drawn split with at least five realized folds, fit "
                    "separately with repeats=1 and random_state=result.repeats[r].seed, "
                    "subject to the fit's own checks. Supply matching folds for supplied "
                    "or frozen splits."
                ),
            )
        return [
            {name: as_reported(draw[name], self.estimates[name]) for name in names}  # type: ignore[index]
            for draw in draws
        ]

    def _withheld_projection_status(self, names: Sequence[str]) -> str | None:
        """The first status among ``names`` that withholds inference from all, or ``None``.

        :data:`~cleverly._inference_status.FEW_DECIDING_UNITS_STATUS` is about one coefficient:
        the others, and each point of the curve, have their own deciding rows or clusters.

        It reads the reported estimates and, on a repeated projection fit, each name's
        precedent status over the draws (:func:`with_precedent_status`), so a coefficient
        that withholds inference in one draw withholds the matrix, the test and the curve's
        intervals of the median report.
        """
        draws = self._projection_draws()
        stamped = with_precedent_status(draws)[0] if self._median_draws > 1 and draws else {}
        for name in names:
            for estimate in (self.estimates.get(name), stamped.get(name)):
                if (
                    estimate is not None
                    and not supplies_inference(estimate.inference)
                    and estimate.inference != FEW_DECIDING_UNITS_STATUS
                ):
                    return str(estimate.inference)
        return None

    def _projection_draws(self) -> tuple[Mapping[str, ParameterEstimate], ...]:
        """Each draw's projection estimates, or ``()`` on a fit that is not a projection."""
        if self.config.parameter_axis != "effect_modification":
            return ()
        draws = tuple(repeat.estimates for repeat in self._repeats)
        if not draws or any(draw is None for draw in draws):
            return ()
        return draws  # type: ignore[return-value]

    @property
    def se_without_displacement(self) -> dict[str, float]:
        r"""Each projection coefficient's standard error without the split displacement.

        On a projection fit with ``repeats`` above 1 the reported standard error of
        coefficient :math:`j` is the median rule
        :math:`\{\operatorname{median}_r(\sigma_{j,r}^2 + d_{j,r}^2)\}^{1/2}`, with
        :math:`d_{j,r}` draw :math:`r`'s distance from the median point.  This is
        :math:`\operatorname{median}_r \sigma_{j,r}`, the same rule with
        :math:`d_{j,r} = 0`; the gap between the two is what the split variability adds.
        Empty on any other fit. A coefficient whose status withholds its standard error, in
        the reported fit or in any draw, has no entry, as it has no standard error.

        Returns
        -------
        dict of str to float
            One standard error per coefficient name.
        """
        draws = self._projection_draws()
        if len(draws) < 2:
            return {}
        return {
            name: float(np.median([draw[name].std_error for draw in draws]))
            for name in draws[0]
            if name in self.estimates
            and self.estimates[name].supplies_inference
            and all(draw[name].supplies_inference for draw in draws)
        }

    def contrast(
        self,
        function: Callable[[FloatArray], float],
        names: Sequence[str],
        *,
        name: str | None = None,
        scale: Scale = _DEFAULT_DIFFERENCE,
        gradient: Callable[[FloatArray], FloatArray] | None = None,
        transform: Transform | None = None,
    ) -> ParameterEstimate:
        r"""A smooth function of several estimands, with correct inference.

        Applies the delta method to the *joint* influence curve, so the correlation
        between the estimands is handled rather than ignored:
        :math:`D_\phi = \nabla\phi(\hat\psi)^\top D`. For example,
        ``result.contrast(lambda p: p[0] - p[1], ["ey1", "ey0"])`` compares two
        means already stored on ``result``. For AdaptiveIPTW subtract the two regime
        levels directly to retain the shared-follower check. Subtracting derived
        differences discards their allowances. A custom function has experimental support.
        Its name, value and local derivative cannot establish that a study measured
        the function and its interval. For a registered difference read the fitted ATE.

        When some binary outcomes are missing, a contrast of risks fitted on
        the same rows checks how much those outcomes could change the answer.
        It combines the risks using the signed derivatives. Adding a constant
        leaves this allowance unchanged. A multiple of a single risk or a risk
        difference keeps the fitted rule, including its interval shape when
        the function agrees with a line on the checked points.

        For a nonlinear function this check covers only its local linear
        approximation. The actual change can be larger. Use :meth:`ratio` for
        risk or odds ratios. Request ``par`` or ``paf`` at fit time for
        population attributable risk or fraction.

        Pass ``gradient`` when the function's derivative is known in closed form.  The
        default is a central difference, which is accurate to about ``1e-10`` relative
        -- fine for reporting, but not for a test asserting agreement at ``1e-12``.

        The result is an ordinary :class:`~cleverly.inference.ParameterEstimate`, so it
        carries its own influence curve and can itself be fed back into a contrast.
        It inherits the inference status of the estimates it reads, so a contrast of
        non-inferential estimates refuses an interval exactly as they do.

        On a fit that reports the median of several cross-fitting draws, the contrast is
        computed in every draw from that draw's estimates and combined by the median rule
        on its inference scale (Chernozhukov et al. 2018, equation 3.13), with the status
        the draws' precedence gives. It is not the function of the median estimates, which
        need not obey the function's algebra. It carries no bootstrap summary: a bootstrap
        replicate of the median report is itself a median of draws. A learned-rule fit of
        several splits reads the mean over the splits, which is linear, as one split.

        ``scale="ratio"`` reports a positive contrast with its interval on the log scale.
        ``transform=`` computes the interval and the test on the scale of a declared
        monotone map and maps the interval back with the inverse, as
        ``ci(contrast = list(f, f_inv, h, fh_grad))`` in R ``drtmle`` 1.1.2 does.

        Parameters
        ----------
        function : callable
            Smooth scalar function of the selected estimates.
        names : sequence of str
            Aliases passed to ``function`` in order.
        name : str or None
            Alias for the derived estimate.
        scale : str
            Reported scale of the derived estimate. With ``transform=`` it must be
            ``"level"`` or ``"difference"``.
            Omitting the scale uses difference inference. Forest plots then say
            "Contrast" unless the estimate records the two means it subtracts.
        gradient : callable or None
            Analytic gradient. ``None`` uses central differences.
        transform : Transform or None
            The map the interval and the test are computed on. ``None`` computes them on
            the reported scale, or on the log scale for ``scale="ratio"``.

        Returns
        -------
        ParameterEstimate
            Derived estimate with influence-curve inference.
        """
        if self._median_draws > 1:
            # Computed in every draw from that draw's estimates and combined by the median
            # rule (equation 3.13), not the function of the medians. No bootstrap is
            # attached: a bootstrap replicate of the median report is a median of draws, and
            # the function of it is a different estimator.
            check_transform_scale(scale, transform)
            chosen = select_estimates(self.estimates, names)
            correction = _DrawCorrection(self)

            def per_draw(estimates: Mapping[str, ParameterEstimate]) -> ParameterEstimate:
                draw = smooth_contrast(
                    correction.corrected(estimates),
                    function,
                    chosen,
                    n=self.n,
                    cluster=self.data.cluster,
                    alpha=self.config.alpha_sig,
                    name=name,
                    scale=scale,
                    gradient=gradient,
                    own_target=False,
                )
                return correction.uncorrected(draw)

            median = median_derived(
                self._draws_of(chosen, "contrast()"),
                per_draw,
                reported_inputs={key: self.estimates[key] for key in chosen},
                transform=transform,
                cluster=self.data.cluster,
            )
            median = correction.applied(median)
            return self._target_checked(self._point_callback(median, chosen), chosen)
        derived = smooth_contrast(
            self.estimates,
            function,
            names,
            n=self.n,
            cluster=self.data.cluster,
            alpha=self.config.alpha_sig,
            name=name,
            scale=scale,
            gradient=gradient,
            transform=transform,
            own_target=False,
        )
        attached = with_derived_bootstrap(
            derived,
            self.estimates,
            self.bootstrap,
            names,
            function,
            cluster=self.data.cluster,
        )
        return self._target_checked(self._point_callback(attached, names), names)

    def _point_callback(
        self, estimate: ParameterEstimate, names: Sequence[str]
    ) -> ParameterEstimate:
        """Identify a point fit even when no input matched a registered row."""
        parents = [self.estimates[name].support for name in names]
        if any(item.row is not None for item in parents):
            # The shared helper already qualified the registered inputs.
            return estimate
        ordinary = estimate.support._ordinary
        support = point_contrast_gap(ordinary, parents, custom=True, point_fit=True)
        summary = estimate.bootstrap
        if summary is not None:
            support_boot = point_contrast_gap(
                summary.support, parents, custom=True, bootstrap=True, point_fit=True
            )
            summary = replace(summary, support=support_boot, _measured=None)
        return replace(estimate, support=support, bootstrap=summary)

    def _target_checked(
        self,
        derived: ParameterEstimate,
        names: Sequence[str],
        kind: RatioKind | None = None,
    ) -> ParameterEstimate:
        """``derived`` experimental where the row of its inputs did not measure its target.

        ``names`` are the inputs. With ``kind`` the estimate is the ratio of the two, whose
        target is composed from theirs and never read from its name. Without it the estimate is
        an arbitrary function, which no study scored. A fit whose row declares no targets is
        returned as it is.
        """
        parents = [self.estimates[name].support for name in names]
        if not any(declares_targets(parent) for parent in parents):
            return derived
        arms = arm_targets(self.data, self.config.reference_arm)
        target = None
        if kind is not None:
            top, bottom = (arms.targets.get(name) for name in names)
            if top is not None and bottom is not None:
                target = Target(
                    "risk_ratio" if kind == "rr" else "odds_ratio",
                    (*top.regimens, *bottom.regimens),
                    None,
                )
        interval: TargetInterval = "wald" if derived.supplies_inference else "point"
        support = qualify_derived(derived.support, parents, target, interval, arms)
        bootstrap = derived.bootstrap
        if bootstrap is not None:
            drawn = qualify_derived(bootstrap.support, parents, target, bootstrap.interval, arms)
            bootstrap = replace(bootstrap, support=drawn)
        return replace(derived, support=support, bootstrap=bootstrap)

    def ratio(
        self,
        numerator: str,
        denominator: str,
        *,
        kind: RatioKind = "rr",
        name: str | None = None,
    ) -> ParameterEstimate:
        """The risk ratio or odds ratio of two level estimates of this fit.

        Policies that share rows use a skew-widened t on the log scale when the
        fit has no separate reference. For two distinct static arms with a binary
        outcome, the unclustered risk ratio can widen one log limit when twice
        the absolute acceleration exceeds its standard error. The test then
        inverts that interval. A custom function does not identify an arm pair.

        The interval is computed on the log scale and exponentiated, as
        ``lmtp_contrast(type = "rr")`` and ``type = "or"`` in R ``lmtp`` 1.5.4 compute
        it. The p-value tests a ratio of one. :meth:`ParameterEstimate.wald_test` tests
        any positive null. The ratio inherits the inference status of its inputs. On a fit of
        several cross-fitting draws it is computed per draw and combined by the median rule,
        with no bootstrap summary, as :meth:`contrast` is. Support requires a study of
        the arm comparison and its log-scale interval. Renaming the result does not
        change that check. A bootstrap interval needs separate evidence.

        Parameters
        ----------
        numerator : str
            The name of the level in the numerator, such as ``"ey1"``.
        denominator : str
            The name of the level in the denominator, such as ``"ey0"``.
        kind : {"rr", "or"}, default="rr"
            A ratio of the levels, or a ratio of their odds. ``"or"`` needs a binary
            outcome.
        name : str or None, default=None
            The name of the derived estimate. ``None`` gives the registered name when
            the inputs are an arm and the reference arm, such as ``"rr"`` for
            ``ratio("ey[1]", "ey[0]")`` on a two-armed fit. Otherwise it gives
            ``"rr[<numerator> vs <denominator>]"``.

        Returns
        -------
        ParameterEstimate
            The ratio, on the ``"ratio"`` scale.

        Raises
        ------
        CapabilityError
            When ``kind="or"`` and the outcome is not binary.
        ValueError
            When an input is not a level, or a level is outside the domain of the log.

        See Also
        --------
        cleverly.inference.ParameterEstimate.wald_test : Test the ratio at a null.

        Examples
        --------
        >>> from sklearn.linear_model import LogisticRegression
        >>> from cleverly import CausalStudy, CounterfactualMean, PointTreatment
        >>> from cleverly.datasets import make_binary_outcome
        >>> frame, _ = make_binary_outcome(n=200, seed=0)
        >>> study = CausalStudy(
        ...     frame,
        ...     design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2")),
        ... )
        >>> result = study.identify(CounterfactualMean()).estimate(
        ...     outcome_learner=LogisticRegression(max_iter=1000),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     cross_fit=False,
        ...     random_state=0,
        ... )
        >>> rr = result.ratio("ey[1]", "ey[0]")
        >>> rr.name, rr.scale, rr.psi > 0
        ('rr', 'ratio', True)
        """
        if kind == "or":
            refuse_odds_ratio(self.config.family)
        label = name or self._ratio_name(numerator, denominator, kind)
        # A reciprocal has a generic display name. Verify its log interval in _point_ratio.
        arm_ratio = kind if self._ratio_arms(numerator, denominator) is not None else None
        static_rr = (
            arm_ratio == "rr" and self.config.family == "binomial" and self.data.cluster is None
        )
        if self._median_draws > 1:
            # Per draw, then the median rule, as contrast() does; no bootstrap is attached.
            select_estimates(self.estimates, (numerator, denominator))
            verified: list[bool] = []
            correction = _DrawCorrection(self)

            def per_draw(estimates: Mapping[str, ParameterEstimate]) -> ParameterEstimate:
                corrected = ratio_contrast(
                    correction.corrected(estimates),
                    numerator,
                    denominator,
                    kind=kind,
                    arm_ratio=arm_ratio,
                    n=self.n,
                    cluster=self.data.cluster,
                    alpha=self.config.alpha_sig,
                    name=label,
                    own_target=True,
                )
                if static_rr:
                    corrected = replace(corrected, _static_rr=True)
                draw = correction.uncorrected(corrected)

                # Keep a common provisional record for median_estimates. A failed check
                # in any split rules out a claim even when the median is unchanged.
                report = self._repeats[len(verified)].estimates
                checked = self._point_ratio(draw, numerator, denominator, kind, report=report)
                verified.append(checked.support.label == "supported")
                return draw

            median = median_derived(
                self._draws_of((numerator, denominator), "ratio()"),
                per_draw,
                cluster=self.data.cluster,
            )
            median = correction.applied(median)
            if all(verified):
                median = self._point_ratio(median, numerator, denominator, kind)
            return self._target_checked(median, (numerator, denominator), kind)
        derived = ratio_contrast(
            self.estimates,
            numerator,
            denominator,
            kind=kind,
            arm_ratio=arm_ratio,
            n=self.n,
            cluster=self.data.cluster,
            alpha=self.config.alpha_sig,
            name=label,
            own_target=True,
        )
        if static_rr:
            derived = replace(derived, _static_rr=True)
        attached = with_derived_bootstrap(
            self._point_ratio(derived, numerator, denominator, kind),
            self.estimates,
            self.bootstrap,
            (numerator, denominator),
            ratio_function(kind, complement=False),
            cluster=self.data.cluster,
            own_target=True,
            arm_ratio=arm_ratio,
        )
        return self._target_checked(attached, (numerator, denominator), kind)

    def _point_ratio(
        self,
        ratio: ParameterEstimate,
        numerator: str,
        denominator: str,
        kind: RatioKind,
        *,
        report: Mapping[str, ParameterEstimate] | None = None,
    ) -> ParameterEstimate:
        """Narrow the input verdict to evidence for this fitted arm ratio alone."""
        from .._support_rows import declares_point_ratio, point_ratio_study

        config = self.config
        key = config.support_key
        pair = self._ratio_arms(numerator, denominator)
        inputs = [self.estimates[name] for name in (numerator, denominator)]
        # The ratio has a target of its own, which _target_checked reads next.
        parents = [before_target_check(item.support) for item in inputs]
        combined = combine_support(
            parents,
            kind="derived",
            interval="wald" if ratio.supplies_inference else "point",
            arm_ratio=kind if pair is not None else None,
        )
        if ratio.support.label == "supported":
            # A rowless license on a shared helper cannot identify a fitted arm pair.
            ratio = replace(ratio, support=point_contrast_gap(combined, parents, point_fit=True))
        if (
            combined.label != "supported"
            or key is None
            or pair is None
            or config.family != "binomial"
            or config.cv_evaluation
            or config.crossfit.aggregate != "median"
            or config.crossfit.repeats != self._median_draws
            or any(draw.folds.n_folds != config.n_folds for draw in self._repeats)
            or not ratio.supplies_inference
            or ratio.covariance_rule != "centered"
            or ratio.transform is not None
            or not (
                ratio.interval_scale == "log"
                or (kind == "rr" and ratio._static_rr and ratio.interval_scale == "log_skew_t")
            )
            or ratio.log_psi is None
            or (self.data.cluster is not None) != (key.dependence == "clustered")
            or any(item.transform is not None for item in inputs)
        ):
            return ratio
        row = next((r for r in registered_rows() if r.id == combined.row), None)
        expected = "binary" if self.data.n_arms == 2 else f"arms{self.data.n_arms}"
        if row is None or key.treatment != (expected,):
            return ratio
        top, bottom = pair
        study_at = partial(
            point_ratio_study,
            row,
            key,
            kind=kind,
            top=top,
            bottom=bottom,
            stacked=config.cross_fit,
            folds=config.n_folds,
            repeats=self._median_draws,
            alpha=ratio.alpha,
            intermediate=self.intermediate_value,
        )
        study = study_at(reference=config.reference_arm)
        if study is None or study not in combined.evidence:
            declared = declares_point_ratio(row, kind, top, bottom)
            if declared and study is None and study_at(reference=bottom) is not None:
                ratio = replace(ratio, support=with_reference_advice(ratio.support))
            return ratio
        reverse = top == config.reference_arm
        forward = (denominator, numerator) if reverse else (numerator, denominator)
        registered = self._ratio_name(*forward, kind)
        native = (self.estimates if report is None else report).get(registered)
        if native is not None:
            if report is None:
                if native.support.label == "experimental":
                    return replace(ratio, support=native.support)
                if native.support.row != row.id:
                    return ratio
        elif kind in config.estimands:
            return ratio
        else:
            native = self._unreported_ratio(registered, forward, kind, report)
        if native is None or not _same_log_interval(ratio, native, reverse=reverse):
            return ratio
        quantity = "risk ratio" if kind == "rr" else "odds ratio"
        claim = f"Row {row.id} measures this {quantity} and its 95% log-scale Wald interval."
        if ratio._static_rr and ratio.reads_skew_t:
            claim += " The reported interval widens one side of that base interval for skewness."
        reason = " ".join((claim, *kept_conditions(combined)))
        return replace(ratio, support=replace(combined, reason=reason, evidence=(study,)))

    def _unreported_ratio(
        self,
        name: str,
        forward: tuple[str, str],
        kind: RatioKind,
        report: Mapping[str, ParameterEstimate] | None,
    ) -> ParameterEstimate | None:
        """Rebuild the registered interval from the saved binary arm fits.

        Each registered log target projects the two arm curves before the median.
        Its reference is the ratio curve's own reference. The correction is applied
        once to the report, using the stored variance mechanisms of every split.
        """
        from ._arm_leverage import arm_counts, with_arm_leverage
        from .tmle import _stored_variance, _targeted_outcome

        data = self.data
        config = self.config
        reference = (
            None
            if data.cluster is None
            else ClusterReference(
                data.cluster,
                weights=data.weights if data.is_weighted else None,
                arms=treatment_arms(data),
            )
        )
        project = log_ratio_influence if kind == "rr" else log_odds_ratio_influence
        draws = []
        reports: list[Mapping[str, ParameterEstimate] | None] = (
            [report] if report is not None else [draw.estimates for draw in self._repeats]
        )
        for estimates in reports:
            if estimates is None or any(key not in estimates for key in forward):
                return None
            a, b = (estimates[key] for key in forward)
            try:
                value, curve = project(a.psi, a.influence_curve, b.psi, b.influence_curve)
            except ValueError:
                return None
            expected = make_estimate(
                name,
                float(np.exp(value)),
                curve,
                n=self.n,
                cluster=data.cluster,
                scale="ratio",
                alpha=config.alpha_sig,
                log_psi=value,
                reference_df=None if reference is None else reference.reference_df(name, curve),
                centring=None if reference is None else reference.centring(name),
                outcome_family=shared_family((a, b)),
                rule_widened=a.rule_widened or b.rule_widened,
            )
            if kind == "rr" and config.family == "binomial" and data.cluster is None:
                expected = replace(expected, _static_rr=True)
            draws.append({name: expected})
        if report is not None:
            return draws[0][name]
        combined = median_estimates(draws)
        if (
            self.intermediate_value is not None
            or self._repeats[0].nuisance.treatment_observation is not None
        ):
            # The composition routes carry a common sparse-arm label, without a
            # variance correction. The parents have already passed that check.
            return combined[name]
        counts = [
            arm_counts(
                draw.nuisance,
                data,
                config,
                config.reference_arm,
                variance=_stored_variance(draw.fluctuations),
                targeted=_targeted_outcome(draw.fluctuations),
            )
            for draw in self._repeats
        ]
        corrected = with_arm_leverage(
            combined,
            counts,
            cross_fit=config.cross_fit,
            classification=None,
            draws=draws,
            reference=reference,
        )
        if data.case_control is not None:
            # Saved draws precede the case-control curve map. The native report
            # applies it after leverage and keeps the correction at design weights.
            from .two_phase import case_control_estimates

            corrected = case_control_estimates(corrected, data)
        return corrected[name]

    def _ratio_arms(self, numerator: str, denominator: str) -> tuple[float, float] | None:
        """Resolve only arm means actually selected for this fit."""
        data = self.data
        if (
            self.config.parameter_axis != "arm"
            or data.is_vector_treatment
            or data.is_continuous_treatment
        ):
            return None
        selected = self.config.estimands
        levels = {
            parameter_name("ey", arm=data.arm_label(code)): code
            for code in data.arm_codes
            if "ey" in selected
        }
        if data.is_binary_treatment:
            levels.update(
                {name: code for name, code in (("ey1", 1.0), ("ey0", 0.0)) if name in selected}
            )
        top, bottom = levels.get(numerator), levels.get(denominator)
        if top is None or bottom is None or top == bottom:
            return None
        for name, code in ((numerator, top), (denominator, bottom)):
            parameter = self.parameter_keys.get(name)
            if parameter is not None and (
                parameter.axis != "arm"
                or parameter.estimand not in ("ey", "ey1", "ey0")
                or parameter.value != data.arm_label(code)
            ):
                return None
        return top, bottom

    def _ratio_name(self, numerator: str, denominator: str, kind: str) -> str:
        """The registered name of an arm ratio, or the generic one.

        Built forward from the arm labels, never parsed out of the inputs. The registered
        name is used when the inputs are the registered level names of two arms. On a
        two-armed fit, where the registered name drops the arms, the denominator must
        also be the reference arm.
        """
        generic = f"{kind}[{numerator} vs {denominator}]"
        data = self.data
        pair = self._ratio_arms(numerator, denominator)
        if pair is None:
            return generic
        top, bottom = pair
        collapse = data.is_binary_treatment
        if collapse and bottom != self.config.reference_arm:
            return generic
        return arm_alias(
            kind,
            arm=data.arm_label(top),
            versus=data.arm_label(bottom),
            collapse=collapse,
        )

    def _names(self, names: Sequence[str] | None) -> tuple[str, ...]:
        return select_estimates(self.estimates, names)

    # ----------------------------------------------------------- diagnostics

    @cached_property
    def sensitivity(self) -> SensitivityFacade:
        """Capability-aware sensitivity analyses for this fitted method."""
        from ..assessment import SensitivityFacade

        return SensitivityFacade(self)

    @cached_property
    def diagnostics(self) -> DiagnosticsFacade:
        """Unified support, nuisance, score, and refutation diagnostics."""
        from ..assessment import DiagnosticsFacade

        return DiagnosticsFacade(self)

    def validate(self) -> ValidationReport:
        """Run validation, including applicable inverse-weight calibration.

        Calibration can simulate indicators or bootstrap replicates and, for
        two-phase designs, fit augmentation models.

        Returns
        -------
        ValidationReport
            One item per check the fitted method declares, read off stored artifacts.

        Raises
        ------
        CapabilityError
            When the fit is an AdaptiveIPTW fit, which has no outcome regression to check.

        See Also
        --------
        cleverly.ValidationReport : The returned validation statuses.
        cleverly.assessment.DiagnosticsFacade.run_all : Run the broader diagnostic set.

        Examples
        --------
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly import ATE, CausalStudy, PointTreatment
        >>> from cleverly.datasets import make_linear_ate
        >>> frame, _ = make_linear_ate(n=80, seed=1)
        >>> study = CausalStudy(
        ...     frame,
        ...     design=PointTreatment(
        ...         outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
        ...     ),
        ... )
        >>> result = study.identify(ATE()).estimate(
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     cross_fit=False,
        ...     random_state=0,
        ... )
        >>> report = result.validate()
        >>> len(report.items) > 0
        True
        """
        from ..assessment import validate_result
        from .iptw import OPERATION_REFUSALS

        if self.fitted_method == "adaptive_iptw":
            raise CapabilityError.from_refusal(OPERATION_REFUSALS["validate"])
        return validate_result(self)

    def assessment_work(self) -> dict[str, Any]:
        """Estimate inverse-weight simulation work before a default assessment.

        This summarizes stored scores and forms groups without fitting models,
        drawing random numbers or reading or changing cached reports. The estimate
        also applies to explicit include_refits=False. It does not predict time.

        Returns
        -------
        dict
            A fresh mapping with sample size, adjustment width, operation availability,
            omission reason, (name, grouped rows) pairs, joint family size, reference,
            draws per member and cap rows. The unit for per_reading and
            per_assessment_upper_bound is indicator draws or bootstrap replicates.
            A finite cache budget allows two readings through eviction between
            validation and diagnostics. Cache flags show current residency only.
            Reuse is expected with the nuisance answer or both aggregate answers,
            cold otherwise and uncertain under a budget. The mapping also flags
            possible two-phase augmentation fits and gives the call to skip this row.
        """
        from ..assessment import _assessment_work

        return _assessment_work(self)

    def assess(
        self,
        *,
        include_redraws: bool = True,
        include_refits: bool = False,
        include_retargets: bool = False,
        arguments: Mapping[str, Mapping[str, Any]] | None = None,
        random_state: int | None = None,
    ) -> AssessmentReport:
        """Run the applicable post-fit assessment battery.

        Parameters
        ----------
        include_redraws : bool
            By default, include inverse-weight calibration even with refits off.
            False defers the entire nuisance_models operation on both surfaces,
            even for cached or analytic answers. This skips predictive performance,
            split diagnostics and calibration slopes as well as inverse-weight
            calibration, preserving the joint testing family on a later full call.
        include_refits : bool
            Run requested operations that refit nuisance models. This requires
            redraws enabled. Two-phase calibration can fit augmentation models
            even when this flag is False.
        include_retargets : bool
            Include moderate retargets; cheap E-value retargets run by default.
        arguments : mapping or None
            Per-operation keyword arguments.
        random_state : int or None
            Common seed for stochastic refit operations.

        Returns
        -------
        cleverly.AssessmentReport
            Validation, diagnostics, and sensitivity in one report.

        See Also
        --------
        TMLEResult.assessment_work : Preview the default simulation cost.
        TMLEResult.validate : Run the stored-artifact validation checks.
        cleverly.assessment.DiagnosticsFacade.run_all : Run diagnostics alone.

        Examples
        --------
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly import ATE, CausalStudy, PointTreatment
        >>> from cleverly.datasets import make_linear_ate
        >>> frame, _ = make_linear_ate(n=80, seed=1)
        >>> result = CausalStudy(
        ...     frame,
        ...     design=PointTreatment(
        ...         outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
        ...     ),
        ... ).identify(ATE()).estimate(
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     cross_fit=False,
        ...     random_state=0,
        ... )
        >>> result.assessment_work()["n"]
        80
        >>> result.assess().validation.passed
        True
        """
        from ..assessment import assess_result

        return assess_result(
            self,
            include_redraws=include_redraws,
            include_refits=include_refits,
            include_retargets=include_retargets,
            arguments=arguments,
            random_state=random_state,
        )

    @property
    def replayability(self) -> Replayability:
        """Which post-fit operations this in-memory or loaded result can replay."""
        from ..assessment import replayability

        return replayability(self)

    @cached_property
    def score_verdict(self) -> ScoreCheck:
        """This fit's own answer to whether its interval is licensed.

        The same object ``result.diagnostics.score_equations()`` returns, at the default
        tolerance, held here because :meth:`summary` reports it and because a caller
        should not have to know which subsystem owns the question.  **Derived, never
        stored**: it is recomputed from the fluctuations a result carries, so a fit
        reloaded from disk answers with its own records rather than with a flag written
        at fit time that nothing could check afterwards. Whole-result persistence retains
        those records directly instead of rebuilding a partial result graph.
        :meth:`__getstate__` is what makes that true across a save, because the memo this
        property writes is otherwise part of the artifact.

        Free: it reads cached arrays and refits nothing.
        """
        from ..validation.score import score_check

        return score_check(self)

    # ----------------------------------------------------------- persistence

    def __getstate__(self) -> dict[str, Any]:
        """Persist the result without the values it derived.

        ``save`` pickles the result whole, and every
        :func:`~functools.cached_property` here writes its answer into ``__dict__``.
        ``summary()`` reads :attr:`score_verdict`, so the ordinary ``fit``, ``summary``,
        ``save`` order would bake that verdict into the file. Derived state is not
        persisted: the loaded result computes each memo again when it is first read.

        :attr:`sensitivity` and :attr:`diagnostics` go with it.  Each facade already
        drops its own memoized verdicts, so what a stored facade pins is one derived
        object graph rather than a stale answer, and rebuilding it costs one
        constructor call.  Dropping every memo rather than the three by name, because a
        fourth is stale in the artifact written the day it is added.

        Returns
        -------
        dict of str to Any
            The instance state, without the entries a ``cached_property`` owns.
        """
        return without_memos(type(self), self.__dict__)

    # ---------------------------------------------------------------- output

    def save(self, path: Any) -> Any:
        """Write this result to a trusted joblib artifact; see :func:`cleverly.load`.

        Loading joblib data can execute arbitrary Python code. Only load files from a
        trusted source in a compatible Python and dependency environment. The artifact
        records :data:`cleverly.__version__`. A load by a different version warns with
        :class:`~cleverly.exceptions.VersionMismatchWarning` and does not migrate the result.

        Parameters
        ----------
        path : path-like
            Destination file.

        Returns
        -------
        Path
            The destination path, as given.
        """
        from .serialize import save as _save

        return _save(self, path)

    def to_frame(self) -> Any:
        """Tidy results, one row per estimand, in the caller's dataframe backend.

        An ordinary fit emits ``std_err``, ``ci_lower``, ``ci_upper`` and ``p_value``.
        A fit whose :attr:`inference_status` supplies no inference emits an
        ``inference`` column naming that status, and ``plugin_std_err``,
        ``plugin_interval_lower`` and ``plugin_interval_upper`` in their place. Those
        three are a diagnostic and they are not a confidence interval. Exactly one of
        ``std_err`` and ``inference`` is present in any frame, so a consumer that has to
        tell the two apart has a total test.  A fit that divided by a declared known
        treatment mechanism adds a ``treatment_mechanism`` column that reads ``"known"``.
        A projection fit with ``repeats`` above 1 adds ``se_without_displacement``
        (:attr:`se_without_displacement`).

        A fit with a simultaneous band adds ``simultaneous_lower`` and ``simultaneous_upper``,
        and the label of the band as a whole in ``simultaneous_support``,
        ``simultaneous_support_reason``, ``simultaneous_support_evidence`` and
        ``simultaneous_support_limits``. That label can be ``experimental`` where the row's own
        ``support`` is ``supported``. The columns are null on a row the band leaves out, and
        absent on a fit with no band.

        Returns
        -------
        dataframe
            One row per estimand, in the backend the data arrived in.
        """
        rows = [estimate.to_dict() for estimate in self.estimates.values()]
        payload: dict[str, Any] = {}
        keys: list[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        for key in keys:
            payload[key] = [row.get(key, None) for row in rows]
        payload.update(band_columns(self.simultaneous, list(self.estimates), "simultaneous"))
        without = self.se_without_displacement
        if without:
            # Only on a repeated projection fit, which also prints it in the summary.
            payload["se_without_displacement"] = [without.get(name) for name in self.estimates]
        if self.intermediate_value is not None:
            # The column's own value, which the reader declared, not the engine's 0/1 code.
            level = self.data.intermediate_levels[round(self.intermediate_value)]
            if isinstance(level, (int, float, np.integer, np.floating)) and not isinstance(
                level, (bool, np.bool_)
            ):
                level = float(level)
            payload["intermediate"] = [level] * len(rows)
        if self.config.treatment_mechanism == "known":
            # Only on a fit that divided by a declared mechanism, so an ordinary frame
            # keeps its columns.
            payload["treatment_mechanism"] = ["known"] * len(rows)
        return self.data.frame_like(payload)

    def coefficients(self, scale: str = "link") -> Any:
        """A working model's coefficients, on the link scale or exponentiated.

        ``scale="link"`` reports what the fit estimated: :math:`\\hat\\beta`, with a Wald
        interval on the scale the model is linear on.  ``scale="ratio"`` reports
        :math:`e^{\\hat\\beta}` with the interval exponentiated from that same scale, which
        is how the applied literature reports a log- or logit-link marginal structural
        model and the reason those links exist here.

        **What the exponential means depends on the link, and the two are not
        interchangeable.**  Under ``link="log"`` a coefficient exponentiates to a risk (or
        rate) ratio; under ``link="logit"`` to an *odds* ratio.  Reporting one as the other
        is a real error rather than a wording preference, so the ``scale`` column of the
        returned frame names which it is, row by row.  The **intercept** is a third thing
        again: :math:`e^{\\beta_0}` is a baseline mean (log) or a baseline odds (logit),
        not a ratio of anything, and its p-value tests :math:`\\beta_0 = 0` rather than any
        absence of effect.  It is reported rather than dropped -- it is a coefficient of
        the declared model like the others -- and labelled ``"baseline"``.

        Refused on an identity-link fit, where :math:`\\beta` is a risk difference and
        :math:`e^\\beta` is not a quantity; and on a fit with no working model at all,
        whose parameters are counterfactual means rather than coefficients.

        Nothing is re-estimated: the interval and the p-value come from the influence
        curve the fit already reported, read on the scale ``scale`` names.  This is a
        *view*, in the sense :meth:`cleverly.longitudinal.LTMLEResult.curve` is one.

        Parameters
        ----------
        scale : {"link", "ratio"}
            Coefficient scale to report.

        Returns
        -------
        dataframe
            One row per working-model coefficient in the input backend.
        """
        if scale not in ("link", "ratio"):
            raise ValueError(f"scale must be 'link' or 'ratio'; got {scale!r}")
        if self.config.parameter_axis == "effect_modification":
            return self._projection_coefficients(scale)
        msm = self.nuisance.msm
        if msm is None:
            raise CapabilityError(
                "this fit has no working model, so it reports counterfactual means rather "
                "than coefficients; result.to_frame() is its report.",
                reason=RefusalReason.API_REDIRECTION,
                alternative=(
                    "Declare msm= to project those means onto a model whose coefficients "
                    "are the parameters."
                ),
            )
        if scale == "ratio" and msm.link == "identity":
            raise CapabilityError(
                "an identity-link working model's coefficients are risk differences, and "
                "exp() of a difference is not a quantity anybody reports.",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative=(
                    "Declare link='log' for coefficients that are log risk ratios, or "
                    "link='logit' for log odds ratios, and this view exponentiates those."
                ),
            )
        # Term to reported name, composed *forward* through the same rule that named the
        # parameters, never split back out of one: a term may legitimately contain a
        # bracket, and a name parsed back would then be filed under a term that does not
        # exist rather than failing.
        from ..targets import parameter_name

        ratio = "risk ratio" if msm.link == "log" else "odds ratio"
        rows: list[dict[str, Any]] = []
        for column, term in enumerate(msm.terms):
            estimate = self.estimates[parameter_name("msm", arm=term)]
            if scale == "link":
                rows.append(estimate.to_dict())
                continue
            # scale="ratio" with log_psi=beta *is* the exponentiated view: psi becomes
            # exp(beta), the interval is built on the log scale and exponentiated, and the
            # null moves from zero to one. No arithmetic of its own -- see
            # cleverly.inference.ParameterEstimate.ci.
            exponentiated = replace(
                estimate, psi=float(np.exp(estimate.psi)), log_psi=estimate.psi, scale="ratio"
            )
            row = exponentiated.to_dict()
            # An intercept is found by its column being constant one at every arm, not by
            # its name: the term names are the user's own, and "(intercept)" is a
            # convention rather than a promise.
            row["scale"] = "baseline" if _is_intercept(msm.design[..., column]) else ratio
            rows.append(row)
        return self.data.frame_like(columns_of(rows))

    def _projection_names(self, stratum: Any = None) -> tuple[Any, tuple[str, ...]]:
        """The evaluated projection of a conditional contrast and its reported names.

        ``stratum`` is a baseline stratum's label as the fit prints it, such as
        ``"S=1"``; ``None`` reads the marginal names.

        Raises
        ------
        CapabilityError
            If this fit projects no conditional contrast.
        DataError
            If ``stratum`` is not a stratum label of this fit.
        """
        from ..targets import parameter_name
        from ..targets.base import stratum_alias

        contrast = self.nuisance.effect_modification
        if self.config.parameter_axis != "effect_modification" or contrast is None:
            raise CapabilityError(
                "this fit projects no conditional contrast, so it has no effect curve and no "
                "heterogeneity test.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative=(
                    "Request ConditionalContrast(modifiers=..., model=...) and fit method='tmle'."
                ),
            )
        stem = "cate_projection" if contrast.scale == "difference" else "log_crr_projection"
        names = tuple(parameter_name(stem, arm=term) for term in contrast.terms)
        if stratum is None:
            return contrast, names
        labels = (
            [self.data.stratum_label(code) for code in range(self.data.n_strata)]
            if self.data.has_strata
            else []
        )
        if str(stratum) not in labels:
            raise DataError(
                f"stratum={stratum!r} is not a baseline stratum of this fit; its strata are "
                f"{labels}"
            )
        return contrast, tuple(stratum_alias(name, stratum) for name in names)

    def _projection_coefficients(self, scale: str) -> Any:
        """:meth:`coefficients` of a conditional contrast's projection."""
        contrast, names = self._projection_names()
        if scale == "ratio" and contrast.scale == "difference":
            raise CapabilityError(
                "a CATE projection's coefficients are differences of means, and exp() of a "
                "difference is not a quantity anybody reports.",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative=(
                    "Request ConditionalContrast(..., scale='log_ratio') for coefficients that "
                    "exponentiate to ratios of conditional risks."
                ),
            )
        rows: list[dict[str, Any]] = []
        intercepts = contrast.intercept_columns
        for column, name in enumerate(names):
            estimate = self.estimates[name]
            if scale == "link":
                rows.append(estimate.to_dict())
                continue
            exponentiated = replace(
                estimate, psi=float(np.exp(estimate.psi)), log_psi=estimate.psi, scale="ratio"
            )
            row = exponentiated.to_dict()
            if column in intercepts:
                row["scale"] = "baseline ratio"
            elif (
                contrast.spec is not None
                and contrast.terms[column] in contrast.spec.modifiers.columns
            ):
                row["scale"] = "ratio per unit"
            else:
                row["scale"] = "ratio per unit of the basis term"
            rows.append(row)
        return self.data.frame_like(columns_of(rows))

    def heterogeneity_test(self, stratum: Any = None) -> Any:
        """The joint Wald test that every non-constant coefficient of the projection is zero.

        The degrees of freedom are the number of non-constant basis terms; the intercept
        is left out.  The test reads the joint covariance of the coefficients, so a
        clustered fit gets the cluster-level test.  A small p-value says the conditional
        contrast varies along the declared basis.  A large one does not say the contrast is
        constant: it can vary in a direction the basis cannot express.

        On a fit with ``repeats`` above 1 the statistic reads the reported (median)
        coefficients and their matrix-rule covariance (:meth:`covariance`).

        The reference allows for the estimated covariance.  Where some rows or clusters hold
        much of a term's variance, the p-value averages over covariances simulated from the
        units that decide the coefficients, with a fixed seed; elsewhere it is the chi-square's.
        Below 40 effective clusters it is at least the Hotelling F p-value.

        Parameters
        ----------
        stratum : str or None
            A baseline stratum's label as the fit prints it, such as ``"S=1"``, to test that
            stratum's coefficients; ``None`` tests the marginal coefficients.

        Returns
        -------
        HeterogeneityTest
            The statistic, its degrees of freedom and its p-value.

        Raises
        ------
        CapabilityError
            If this fit projects no conditional contrast, its basis has no intercept column or
            no non-constant term, or fewer than 3 rows or clusters decide a tested coefficient.
        DataError
            If the tested coefficients' joint covariance is singular, as when the outcome is
            constant within each arm.
        """
        from ..effect_curves import heterogeneity_test

        contrast, names = self._projection_names(stratum)
        withheld = self._withheld_projection_status(names)
        if withheld is not None:
            refuse_inference(withheld, operation="heterogeneity_test()")
        intercepts = contrast.intercept_columns
        covariance = None
        if self._median_draws > 1:
            tested = [name for j, name in enumerate(names) if j not in intercepts]
            if tested:
                covariance = np.asarray(self.covariance(tested))
        return heterogeneity_test(
            self.estimates,
            names,
            tuple(contrast.terms),
            intercepts,
            scale=contrast.scale,
            cluster=self.data.cluster,
            covariance=covariance,
        )

    def effect_curve(
        self,
        grid: Any = None,
        *,
        alpha: float = 0.05,
        n_replicates: int = 1000,
        kind: str = "rademacher",
        random_state: int | None = None,
        stratum: Any = None,
    ) -> Any:
        """The projection curve of a conditional contrast, with a band over ``grid``.

        The curve is :math:`\\varphi(v)^\\top\\hat\\beta`, the projection of the
        conditional contrast onto the declared basis.  Its pointwise intervals come from
        :meth:`EffectCurveResult.predict <cleverly.effect_curves.EffectCurveResult.predict>`
        with ``interval=True``.  With ``grid`` the result also carries a simultaneous band
        over those points, the shipped multiplier band of the curves at each point.

        Parameters
        ----------
        grid : dataframe or mapping or None
            Declared points, one row each, holding the modifier columns.
        alpha : float
            The band holds jointly at ``1 - alpha``.
        n_replicates : int
            Multiplier draws for the band.
        kind : {"rademacher", "mammen", "normal"}
            The multiplier distribution.
        random_state : int or None
            Seed for the draws.
        stratum : str or None
            A baseline stratum's label as the fit prints it, such as ``"S=1"``, for that
            stratum's curve; ``None`` gives the marginal curve.

        Returns
        -------
        EffectCurveResult
            The fitted curve.  On a fit with ``repeats`` above 1 the curve at a point is
            the median rule over the draws' curves at that point, and the band is the
            median of the draws' critical values around it.

        Raises
        ------
        CapabilityError
            If this fit projects no conditional contrast.
        ValueError
            If ``alpha`` is not in ``(0, 1)``.
        """
        from ..effect_curves import EffectCurveResult, ProjectionCurve, ProjectionDraw

        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must lie in (0, 1); got {alpha}")

        contrast, names = self._projection_names(stratum)
        spec = contrast.spec
        beta = np.array([self.estimates[name].psi for name in names])
        draws = (
            tuple(
                ProjectionDraw(
                    beta=np.array([draw[name].psi for name in names]),
                    covariance=estimate_covariance(draw, list(names), cluster=self.data.cluster),
                    influence=np.column_stack(
                        [np.asarray(draw[name].influence_curve) for name in names]
                    ),
                    centring=draw[names[0]].centring,
                )
                for draw in with_precedent_status(self._projection_draws())
            )
            if self._median_draws > 1
            else ()
        )
        # What decides each coefficient, by draw: each point of the curve combines them.
        records = [self.estimates[name].deciding for name in names]
        deciding = tuple(zip(*records, strict=True)) if all(records) else ()
        designs = [self.estimates[name].design_df for name in names]
        # The records of the coefficients that enough rows decide hold what applies to the whole
        # fit, so a point that enough rows decide reads those alone.
        dense = [
            name
            for name in names
            if self.estimates[name].supplies_inference
            and deciding_reference(self.estimates[name].deciding) == (None, None)
            and not any(part.sparse or part.silent_label for part in self.estimates[name].deciding)
        ] or list(names)
        supports = tuple(dict.fromkeys(self.estimates[name].support for name in dense))
        curve = ProjectionCurve(
            basis=spec.basis,
            modifiers=spec.modifiers,
            scale=contrast.scale,
            terms=tuple(contrast.terms),
            beta=beta,
            covariance=(
                median_covariance(self._projection_draws(), list(names), cluster=self.data.cluster)
                if draws
                else estimate_covariance(self.estimates, list(names), cluster=self.data.cluster)
            ),
            influence=np.column_stack(
                [np.asarray(self.estimates[name].influence_curve) for name in names]
            ),
            cluster=self.data.cluster,
            replicate=any(self.estimates[name].replicate is not None for name in names),
            reference_df=(
                min((d for d in designs if d is not None), default=None)
                if deciding
                else minimum_reference_df([self.estimates[name] for name in names])
            ),
            rule_widened=any(self.estimates[name].rule_widened for name in names),
            outcome_family=(
                families.pop()
                if len(families := {self.estimates[name].outcome_family for name in names}) == 1
                else None
            ),
            covariance_rule=self.estimates[names[0]].covariance_rule,
            draws=draws,
            centring=self.estimates[names[0]].centring,
            inference=self._withheld_projection_status(names) or "influence_curve",
            scores=np.array([self.estimates[name].score for name in names]),
            deciding=deciding,
            supports=supports,
        )
        band_reason = "" if grid is None else curve.band_refusal(grid) or ""
        band = (
            None
            if grid is None or band_reason
            else curve.band(
                grid,
                alpha=alpha,
                n_replicates=n_replicates,
                kind=kind,  # type: ignore[arg-type]
                random_state=random_state,
            )
        )
        if band is not None:
            band = replace(band, support=self._projection_band_support(dense, band, draws))
        lower, upper = self.nuisance.scaler.unscale_levels(np.array([0.0, 1.0]))
        support = combine_support(
            [
                # The support of a withheld coefficient is that of its point estimate alone.
                *(
                    experimental_for(
                        self.estimates[name].support,
                        status_record(FEW_DECIDING_UNITS_STATUS).reason,
                    )
                    if self.estimates[name].inference == FEW_DECIDING_UNITS_STATUS
                    else self.estimates[name].support
                    for name in names
                ),
                *(() if grid is None else dict.fromkeys(curve.point_supports(grid))),
            ]
        )
        stem = (
            "conditional average treatment effect"
            if contrast.scale == "difference"
            else ("log conditional risk ratio")
        )
        given = ", ".join(spec.modifiers.columns)
        result = EffectCurveResult(
            estimand_name="cate" if contrast.scale == "difference" else "log_crr",
            modifiers=spec.modifiers,
            model=curve,
            scale=contrast.scale,
            in_sample=curve.at_design(contrast.design),
            target_sentence=(
                f"the projection of the {stem} given {given} onto the declared basis "
                f"({', '.join(contrast.terms)})"
                + ("" if stratum is None else f", within the baseline stratum {stratum}")
                + (
                    ""
                    if self.intermediate_value is None
                    else f", with the intermediate {self.data.intermediate_name or 'Z'} held "
                    f"at {self.data.intermediate_label(self.intermediate_value)}"
                )
            ),
            inference_status=str(self.inference_status),
            status=support.label,
            status_reason=support.reason,
            lower_bound=float(lower),
            upper_bound=float(upper),
            band=band,
            band_reason=band_reason,
            backend=str(self.data.backend),
            identified_effect=self.identified_effect,
            provenance=self.provenance,
            fit=self,
            fitted_method=self.fitted_method,
        )
        register = getattr(self.identified_effect, "_register_curve", None)
        if register is not None:
            register(result.in_sample)
        return result

    def _projection_band_support(
        self, names: Sequence[str], band: Any, draws: Sequence[Any]
    ) -> Support | None:
        """The support of a projection band: the coefficients' row read for kind ``band``.

        ``names`` are the coefficients that the band's points can rest on. A band exists only
        where enough rows decide every point, so a coefficient that few rows decide is not one.
        The fit is classified again from its estimator, which reads no learner, so the band
        meets the row its coefficients were labelled under.  The triple is the multiplier, the
        identity scale (a projection curve is not transformed) and the normal reference.
        ``None`` when the result carries no estimator.
        """
        if self.estimator is None:
            return None
        classification = classify_point_fit(
            self.estimator,
            self.data,
            self.config.estimands,
            source="TMLEResult.effect_curve",
            conditions=self.config.support_conditions,
        )
        policies = getattr(self.nuisance, "policies", None)
        if policies is not None and not policies.reads_bounded_probability:
            # As in the fit: a policy that reads no bounded probability has no truncation
            # condition, which the classification before the policies were built assumes.
            classification = without_truncation(classification)
        verify_grid = (
            classification is not None
            and classification.row is not None
            and classification.row.id in ("T21", "T-point-shift-learned-density")
        )
        classification = resolved_policy_maps(
            classification,
            self.estimator,
            self.nuisances if verify_grid else (self.nuisance,),
            self.config.estimands,
        )
        carried = [str(self.estimates[name].inference) for name in names]
        status = str(self.inference_status)
        return band_support(
            classification,
            status if status in carried else carried[0],
            (self.estimates[name].support for name in names),
            options=(band.kind, "identity", "normal"),
            draws=int(band.n_replicates),
            shape=band_shape(
                cluster=self.data.cluster, weighted=self.data.is_weighted, repeated=bool(draws)
            ),
        )

    def influence_frame(self) -> Any:
        """One column per estimand of per-observation influence-curve values.

        On a fit whose :attr:`inference_status` supplies no inference, no result shows
        the column is the estimator's influence curve, so this frame emits curves and
        not inference.

        Returns
        -------
        dataframe
            One column per estimand of per-observation influence-curve values.
        """
        return self.data.frame_like(
            {name: estimate.influence_curve for name, estimate in self.estimates.items()}
        )

    def plot(self, **kwargs: Any) -> Any:
        """Plot the fit's estimates with their intervals (a forest plot).

        Parameters
        ----------
        **kwargs
            Passed to :func:`cleverly.plotting.forest`: ``labels=``, ``title=``,
            ``subtitle=``, ``outcome_label=``, ``units=``, ``truth=``, ``include_null=``
            and ``ax=``.

        Returns
        -------
        Figure
            One row per estimate, one panel per scale.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import matplotlib.pyplot as plt
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly import ATE, CausalStudy, PointTreatment
        >>> from cleverly.datasets import make_linear_ate
        >>> frame, _ = make_linear_ate(n=200, seed=0)
        >>> study = CausalStudy(
        ...     frame,
        ...     design=PointTreatment(
        ...         outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
        ...     ),
        ... )
        >>> result = study.identify(ATE()).estimate(
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     cross_fit=False,
        ...     random_state=0,
        ... )
        >>> fig = result.plot()
        >>> [text.get_text() for text in fig.axes[0].get_yticklabels()]
        ['ate']
        >>> plt.close(fig)
        """
        from ..plotting import forest

        return forest(self, **kwargs)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """A printable report of the fit, like a statsmodels summary.

        The header names the question, the data and the models; the table gives each
        estimate with its standard error, interval and p-value; numbered notes say what
        changes how to read a number on this fit only.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"short"`` prints the analysis. ``"full"`` adds the assumptions behind a
            causal reading, the settings that bounded the fit, the method's own details and
            the study description.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``header``, ``tables``,
            ``notes`` and ``sections`` hold the same content as data, and ``as_html()``
            renders it for a notebook.
        """
        from ._point_summary import base_summary_facts, point_summary

        check_detail(detail)
        hook = getattr(self.estimator, "_summary_facts", None)
        facts = hook(self) if callable(hook) else base_summary_facts(self)
        return point_summary(self, facts, detail)

    def __repr__(self) -> str:
        from ._point_summary import point_repr

        return point_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def _cache_token(self) -> dict[str, Any]:
        """The content an assessment cache key reads when this result is an argument.

        The repr is a rounded one-line summary that two different fits can share.
        """
        return result_cache_token(
            self, fitted_method=self.fitted_method, config=repr(self.config), n=self.data.n
        )


@dataclass(frozen=True)
class TMLEResultSet(Mapping["float | None", TMLEResult]):
    """What :meth:`~cleverly.TMLE.fit` returns: one result per parameter it estimated.

    A controlled direct effect is defined *per* value of the intermediate: "the
    effect of ``A`` on ``Y`` holding ``Z`` fixed at ``z``" is a different quantity for
    each ``z``.  Fitting with ``intermediate=`` therefore yields one
    :class:`TMLEResult` per level, exactly as R's ``tmle()`` returns a ``tmle.list``.

    ``fit`` returns this **always**, and an ordinary fit -- no intermediate variable, one
    parameter -- is the single-entry case, keyed ``None``.  It used to return
    ``TMLEResult | TMLEResultSet``, which pushed an ``isinstance`` check onto every caller
    that could not know in advance which it would get; :class:`CoverageStudy
    <cleverly.validation.simulation.CoverageStudy>` carried one, and any user code
    branching on ``intermediate=`` carried another.  ``None`` is the key rather than an
    invented level because it is what the estimator already calls the absence of one.

    Use :meth:`single` for the ordinary case.  Attribute access is deliberately *not*
    forwarded to a lone result: ``__getitem__`` is taken by the level key and cannot also
    mean an estimand name, and implicit forwarding would be invisible to a type checker.

    The two levels of a controlled direct effect do *not* decompose the total effect into
    direct and indirect parts, and their difference is an interaction contrast rather than
    a mediated effect.  :mod:`cleverly.estimators.direct_effect` writes the parameter
    down, derives its influence function, and states the assumptions -- in particular the
    one that separates a controlled direct effect from an average treatment effect, that
    ``W`` suffices to deconfound ``Z -> Y`` as well as ``A -> Y``.
    """

    results: dict[float | None, TMLEResult]
    intermediate_name: str | None = None

    @property
    def levels(self) -> tuple[float | None, ...]:
        """The keys, ascending, with the no-intermediate key first."""
        return tuple(sorted(self.results, key=_level_order))

    def single(self) -> TMLEResult:
        """The sole result.

        Raises when the set holds more than one, because there is no defensible choice
        between two controlled direct effects: they are different parameters, and picking
        one silently is how a script ends up reporting the effect at ``Z = 0`` while its
        author believes they asked about ``Z = 1``.
        """
        if len(self.results) != 1:
            raise KeyError(
                f"this fit produced {len(self.results)} results, one per level of "
                f"{self.intermediate_name or 'the intermediate'} ({list(self.levels)}), so "
                "there is no single one to return. A controlled direct effect is a "
                "different parameter at each level; index the level you mean, e.g. "
                f"result[{self.levels[0]!r}]."
            )
        return next(iter(self.results.values()))

    def __getitem__(self, value: float | None) -> TMLEResult:
        if isinstance(value, str):
            # The likeliest mistake, and worth catching by name: ``TMLEResult`` is indexed
            # by estimand and this is indexed by level, so a caller who has not noticed
            # which of the two they hold reaches for res["ate"] first.  Left to itself,
            # float() reports 'could not convert string to float', which says nothing
            # about what went wrong.
            raise KeyError(
                f"a result *set* is indexed by intermediate level, not by estimand: "
                f"{value!r} is an estimand name. Use .single()[{value!r}] for an ordinary "
                f"fit, or result[<level>][{value!r}] for a controlled direct effect."
            )
        key = None if value is None else float(value)
        try:
            return self.results[key]
        except KeyError:
            raise KeyError(
                f"no result for {self.intermediate_name or 'intermediate'} = {value}; "
                f"available: {list(self.levels)}"
            ) from None

    def __iter__(self) -> Iterator[float | None]:
        return iter(self.levels)

    def __len__(self) -> int:
        return len(self.results)

    def to_frame(self) -> Any:
        """Stacked results with an intermediate-value column."""
        frames = [self.results[value].to_frame() for value in self.levels]
        if len(frames) == 1:
            return frames[0]
        import narwhals as nw

        stacked = nw.concat([nw.from_native(frame, eager_only=True) for frame in frames])
        return stacked.to_native()

    def plot(self, **kwargs: Any) -> Any:
        """Plot every level's estimates with their intervals (a forest plot).

        Parameters
        ----------
        **kwargs
            Passed to :func:`cleverly.plotting.forest`.

        Returns
        -------
        Figure
            One row per estimate and level of the intermediate variable.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import matplotlib.pyplot as plt
        >>> import numpy as np, pandas as pd
        >>> from sklearn.linear_model import LogisticRegression
        >>> from cleverly.estimators import TMLE
        >>> rng = np.random.default_rng(0)
        >>> w = rng.normal(size=400)
        >>> a = rng.binomial(1, 1 / (1 + np.exp(-w)))
        >>> z = rng.binomial(1, 1 / (1 + np.exp(-(w + a))))
        >>> y = rng.binomial(1, 1 / (1 + np.exp(-(w + a + z - 1))))
        >>> frame = pd.DataFrame({"W": w, "A": a, "Z": z, "Y": y})
        >>> fits = TMLE(
        ...     outcome_learner=LogisticRegression(),
        ...     treatment_learner=LogisticRegression(),
        ...     random_state=0,
        ... ).fit(frame, outcome="Y", treatment="A", covariates=["W"], intermediate="Z")
        >>> fig = fits.plot()
        >>> [text.get_text() for text in fig.axes[0].get_yticklabels()][:2]
        ['Z = 0: ate', 'Z = 0: att']
        >>> plt.close(fig)
        """
        from ..plotting import forest

        return forest(self, **kwargs)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """The results as one summary: a single result's own, or one table over the levels.

        A single-entry set prints exactly what its result prints. Several levels of the
        intermediate variable print one estimates table with a row per estimand and level,
        the facts the levels share, and each level's notes.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds each result's sections.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text, with the parts as data.
        """
        from ._method_summary import result_set_summary

        return result_set_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._method_summary import result_set_repr

        return result_set_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


def _level_order(value: float | None) -> tuple[int, float]:
    """Sort key that tolerates the ``None`` an ordinary fit is keyed by.

    ``sorted`` on a mix of ``None`` and floats raises, and a set is only ever homogeneous
    by construction -- but relying on that would make the ordering an invariant enforced
    nowhere.
    """
    return (0, 0.0) if value is None else (1, float(value))


def _is_intercept(column: FloatArray) -> bool:
    """Whether a design column is the constant one at every arm and every row."""
    return bool(np.all(np.asarray(column, dtype=float) == 1.0))


def treatment_arms(data: CausalData) -> tuple[BoolArray, ...]:
    """The arm indicators the effective cluster count of a point fit reads.

    One indicator per observed treatment code for an arm-coded treatment, the binary and
    multi-arm point families and a categorical vector, whose arms are its declared tuples; none
    for a continuous treatment or a vector with a dose, whose effective count falls back to the
    weight count alone (:func:`~cleverly.inference.cluster.effective_clusters`).

    Parameters
    ----------
    data : CausalData
        The prepared data.

    Returns
    -------
    tuple of ndarray of bool
        One ``(n,)`` indicator per level, or the empty tuple.
    """
    if not data.has_arms:
        return ()
    treatment = np.asarray(data.treatment, dtype=float).reshape(-1)
    return tuple(treatment == code for code in np.unique(treatment[np.isfinite(treatment)]))


def conditional_mass(
    data: CausalData,
    arm: float,
    *,
    known_score: Mapping[float, FloatArray] | None = None,
    stratum: int | None = None,
) -> FloatArray:
    """The centring mass of an effect on the units of one arm.

    The curve of an ATT or ATC is ``phi - c psi`` with ``c`` the weight of the units its plug-in
    averages over: the observation weight on the rows of arm ``arm``, or under
    ``conditional_form="known_score"`` the weight times the declared ``g_0(arm | W)`` on every
    row. A clustered variance reads ``c`` as its centring
    (:func:`~cleverly.inference.influence_variance`).

    Parameters
    ----------
    data : CausalData
        The fit's data.
    arm : float
        The arm code conditioned on: the contrast's own arm for an ATT, the reference arm for
        an ATC.
    known_score : mapping of float to ndarray or None, default=None
        The declared mechanism by arm code of a known-score plug-in.
    stratum : int or None, default=None
        A baseline stratum's code, whose rows alone carry mass.

    Returns
    -------
    ndarray
        ``(n,)`` the mass of each row.
    """
    mass = np.asarray(data.weights, dtype=float).reshape(-1)
    if known_score is None:
        mass = mass * (np.asarray(data.treatment, dtype=float).reshape(-1) == arm)
    else:
        mass = mass * np.asarray(known_score[arm], dtype=float).reshape(-1)
    if stratum is not None:
        mass = mass * (np.asarray(data.strata) == stratum)
    return np.asarray(mass, dtype=float)


def fit_effective_clusters(
    data: CausalData,
    *,
    centring: FloatArray | None = None,
    arms: bool = True,
) -> EffectiveClusters:
    """The design-only effective cluster count of a clustered point fit.

    The conservative reading over the whole fit and each baseline stratum, on the fit's
    weights and treatment arms (:func:`treatment_arms`).

    Parameters
    ----------
    data : CausalData
        Data with declared clusters.
    centring : ndarray or None, default=None
        The centring mass of the estimate, ``None`` for the weights.
    arms : bool, default=True
        Whether the count reads the treatment arms.

    Returns
    -------
    EffectiveClusters
        The counts the status reads.
    """
    assert data.cluster is not None
    return effective_clusters(
        data.cluster,
        weights=data.weights if data.is_weighted else None,
        strata=data.strata,
        centring=centring,
        arms=(treatment_arms(data) or None) if arms else None,
    )
