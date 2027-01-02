"""Capability-aware post-fit diagnostics, validation, and replay metadata.

Assessment lives on a fitted result because its questions depend on the artifacts the
method actually produced.  The facades in this module do not infer support from a result
class and hope for the best: every public operation has a declaration for every public
scalar result family, including deliberate refusals.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Container, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum, StrEnum
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .sensitivity import (
        BenchmarkResult,
        EValue,
        MarginalSensitivityBounds,
        MissingnessTilt,
        RobustnessValue,
        SensitivityBounds,
        SensitivityContour,
        SensitivityElements,
        SimulatedConfoundingResult,
    )
    from .sensitivity.missingness import TippingClaim
    from .validation._interpretation import LimitCauses

from ._assessment_cache import (
    _EVICTION_RULE,
    _RETAIN_PACKED,
    AssessmentCache,
    CacheEntry,
    NoExactKey,
    _cache_key,
    _cached,
    _file,
    _frame_payload,
    _is_evictable,
    _normalize,
    _pack_cached,
    _result_backend,
    _unpack_cached,
)
from ._continuous_longitudinal_family import (
    CONTINUOUS_LONGITUDINAL_FAMILY,
    continuous_longitudinal_refusal,
    is_continuous_longitudinal,
)
from ._continuous_longitudinal_family import (
    SCORE_TOLERANCE_REFUSAL as LONGITUDINAL_SCORE_TOLERANCE_REFUSAL,
)
from ._continuous_survival_family import (
    CONTINUOUS_SURVIVAL_FAMILY,
    SCORE_TOLERANCE_REFUSAL,
    continuous_survival_refusal,
    is_continuous_survival,
)
from ._declarations import declarations_pass
from ._inference_status import is_labelled, precedent_status, status_record, supplies_inference
from ._summary import Detail, Summary, check_detail
from ._support import stated_support
from ._trial_family import (
    AUGMENTED_TRIAL_FAMILY,
    augmented_trial_refusal,
    is_augmented_trial,
    score_tolerance_refusal,
)
from ._typing import CumulativeGBounds
from .data.weighting import REPORTED_DRAW, format_score_load, positive_rows
from .exceptions import (
    NO_ALTERNATIVE,
    CapabilityError,
    DataError,
    Refusal,
    RefusalReason,
    inference_refusal,
)
from .inference.influence import spread_name
from .targets.population_intervention import (
    NATURAL_COURSE_SUPPORT_REFUSAL,
    OBSERVED_LAW_NUISANCE_REFUSAL,
    is_natural_course_fit,
    is_observed_law_fit,
)
from .utils.frames import emit_frame
from .utils.memos import without_memos
from .utils.text import format_draw
from .validation.drtmle import IDENTITY_TOLERANCE
from .validation.longitudinal import (
    LONGITUDINAL_CENSORING_NOT_FITTED,
    LONGITUDINAL_CONSTANT_TARGET,
    LONGITUDINAL_CONSTANT_TARGET_IN_FOLD,
    LONGITUDINAL_HELD_DECISION,
    LONGITUDINAL_KNOWN_MECHANISM,
    LONGITUDINAL_NO_CENSORING,
    LONGITUDINAL_NO_CENSORING_IN_FOLD,
    LONGITUDINAL_NO_OUTCOME_REGRESSION,
    LONGITUDINAL_NO_PREVENTED,
    LONGITUDINAL_NO_PREVENTED_IN_FOLD,
    LONGITUDINAL_SIMULATED_MODELS,
    LongitudinalDiagnostics,
    LongitudinalNuisanceDiagnostics,
    LongitudinalNuisanceOmission,
    LongitudinalNuisanceRow,
    LongitudinalScoreDiagnostics,
    LongitudinalScoreRow,
    LongitudinalStageRow,
    _longitudinal_nuisances,
    _longitudinal_scores,
    _longitudinal_stagewise,
)
from .validation.score import DEFAULT_TOLERANCE

__all__ = [
    "ASSESSMENT_CAPABILITIES",
    "CURVE_OPERATIONS",
    "LONGITUDINAL_CENSORING_NOT_FITTED",
    "LONGITUDINAL_CONSTANT_TARGET",
    "LONGITUDINAL_CONSTANT_TARGET_IN_FOLD",
    "LONGITUDINAL_HELD_DECISION",
    "LONGITUDINAL_KNOWN_MECHANISM",
    "LONGITUDINAL_NO_CENSORING",
    "LONGITUDINAL_NO_CENSORING_IN_FOLD",
    "LONGITUDINAL_NO_OUTCOME_REGRESSION",
    "LONGITUDINAL_NO_PREVENTED",
    "LONGITUDINAL_NO_PREVENTED_IN_FOLD",
    "LONGITUDINAL_SIMULATED_MODELS",
    "SENSITIVITY_ROUTES",
    "VALIDATION_OPERATIONS",
    "AssessmentCache",
    "AssessmentCapability",
    "AssessmentItem",
    "AssessmentReport",
    "AssessmentStatus",
    "CacheEntry",
    "CandidateReports",
    "DiagnosticReport",
    "DiagnosticsFacade",
    "LongitudinalDiagnostics",
    "LongitudinalNuisanceDiagnostics",
    "LongitudinalNuisanceOmission",
    "LongitudinalNuisanceRow",
    "LongitudinalScoreDiagnostics",
    "LongitudinalScoreRow",
    "LongitudinalStageRow",
    "Replayability",
    "SensitivityFacade",
    "SensitivityRoute",
    "TruncationCurve",
    "ValidationReport",
    "assessment_capabilities",
    "replayability",
    "validate_result",
]


#: The operations the validation battery owns, in the order it runs them.
#:
#: :func:`validate_result` runs each one argument-free, and
#: :meth:`AssessmentReport._presented` shows the validation row rather than the
#: diagnostics row of the same name.  A caller argument for one of these names would
#: therefore be answered on the diagnostics surface and then discarded, so
#: :func:`assess_result` refuses it instead.  That refusal needs a name here *and* a
#: parameter the caller could fill: ``support`` and ``nuisance_models`` take none, so an
#: argument for either is a ``TypeError`` from the signature rather than a composition
#: this module has to rule out.
VALIDATION_OPERATIONS: tuple[str, ...] = ("score_equations", "support", "nuisance_models")


class AssessmentStatus(StrEnum):  # numpydoc ignore=PR01,PR02
    """Status returned by a diagnostic or validation operation.

    ``DEFERRED`` means that the operation can run after the caller supplies a
    required choice or cost opt-in. ``NOT_APPLICABLE`` means that the operation
    does not apply to the fitted estimand. ``UNAVAILABLE`` means that the operation
    applies, but this fit cannot run it. Four causes reach that status: a missing
    method, a missing derivation, a missing replay artifact, and a requested variant
    that has no support. An operation that raises a capability refusal after the
    combined report invoked it is unavailable for the same reason.

    Reach a status by name, as ``AssessmentStatus.PASSED``.

    The synthetic constructor that :class:`enum.StrEnum` gives every member is not a
    caller argument, and its parameters *differ by interpreter*: 3.11 exposes ``value``,
    ``names``, ``module``, ``qualname``, ``type``, ``start`` and ``boundary``, while 3.12
    collapses several into ``*values``.  Documenting either one satisfies numpydoc on that
    version and fails it on the other, which is how a ``Parameters`` block written for 3.12
    left `PR01` and `PR02` firing on the 3.11 build.  Ignoring both is the version-independent
    answer, and ``docs/development/contributing.md`` tells a contributor to build the
    documentation on whichever interpreter they have.
    """

    PASSED = "passed"
    FAILED = "failed"
    WARNING = "warning"
    COMPLETED = "completed"
    DEFERRED = "deferred"
    NOT_APPLICABLE = "not_applicable"
    UNAVAILABLE = "unavailable"


# How a combined report presents one status.  The three sets below partition
# ``AssessmentStatus``, and ``tests/unit/test_assessment_contract.py`` asserts that
# partition, so a new member lands in exactly one of them rather than in none of them.
# The three groupings were spelled inline at three call sites with nothing tying them
# together, and adding ``DEFERRED`` reached two of the three by hand.
#
# Presentation policy belongs beside the enum rather than on it: which bucket a status
# falls into is a decision ``AssessmentReport`` makes, not a property of the status.  A
# member on a ``StrEnum``, beside a class attribute of the same shape, also reads as one
# more status at every call site.

#: A row the reader has to act on.  Both statuses come from a check that ran and reached a
#: verdict, which is why ``WARNING`` is here and no omission is.
_ATTENTION: frozenset[AssessmentStatus] = frozenset(
    {AssessmentStatus.FAILED, AssessmentStatus.WARNING}
)

#: A row that produced no verdict, whether the caller, the fitted estimand, or the fit's
#: artifacts are the reason.  These are omissions the report keeps visible.
_OMISSIONS: frozenset[AssessmentStatus] = frozenset(
    {
        AssessmentStatus.DEFERRED,
        AssessmentStatus.NOT_APPLICABLE,
        AssessmentStatus.UNAVAILABLE,
    }
)

#: A row that ran and asks nothing of the reader.  ``COMPLETED`` is a descriptive analysis
#: with no pass criterion, and ``PASSED`` is a check whose condition holds.
_SETTLED: frozenset[AssessmentStatus] = frozenset(
    {AssessmentStatus.PASSED, AssessmentStatus.COMPLETED}
)

#: Compact check rows follow returned descriptive results.  A failed check comes first,
#: then a warning and a passed check.  ``test_every_status_is_presented_by_exactly_one_grouping``
#: in ``tests/unit/test_assessment_contract.py`` pins two separate claims about this tuple
#: and ``_SUMMARY_OMISSION_ORDER``: every status other than ``COMPLETED`` belongs to exactly
#: one of them, and each tuple equals the literal sequence written here.  Membership alone
#: would leave the reading order free, and the order is what a reader sees first.
_SUMMARY_CHECK_ORDER: tuple[AssessmentStatus, ...] = (
    AssessmentStatus.FAILED,
    AssessmentStatus.WARNING,
    AssessmentStatus.PASSED,
)

#: Compact omission rows follow checks.  Caller-deferred work comes first because the
#: caller can resolve it.  A fit limitation follows, then a question that does not apply.
#: The test named above pins this membership and this literal order too.
_SUMMARY_OMISSION_ORDER: tuple[AssessmentStatus, ...] = (
    AssessmentStatus.DEFERRED,
    AssessmentStatus.UNAVAILABLE,
    AssessmentStatus.NOT_APPLICABLE,
)

#: What stops :attr:`ValidationReport.passed`.  This one cuts across the three above rather
#: than refining one of them: a ``WARNING`` is actionable and still passes, a
#: ``NOT_APPLICABLE`` is an omission and still passes, and a ``DEFERRED`` required check is
#: an unanswered question rather than evidence that validation succeeded.
_BLOCKING: frozenset[AssessmentStatus] = frozenset(
    {
        AssessmentStatus.FAILED,
        AssessmentStatus.DEFERRED,
        AssessmentStatus.UNAVAILABLE,
    }
)


@dataclass(frozen=True)
class AssessmentCapability:
    """Describe whether and how a result supports one assessment operation.

    Parameters
    ----------
    operation : str
        Public operation name on a diagnostics or sensitivity facade.
    result_family : str
        Result family for which the declaration applies.
    methods : tuple of str
        Estimation methods covered by the declaration.
    available : bool
        Whether the operation can run on the result family.
    status : AssessmentStatus
        Status to report when the operation cannot run. ``DEFERRED`` means that the caller
        lifts the refusal by passing every name in ``requires_arguments``.
    required_artifacts : tuple of str
        Fitted artifacts that the operation reads.
    execution : {"summarize", "retarget", "refit"}
        Most expensive work the operation performs.
    deterministic_from_saved : bool
        Whether saved artifacts determine the result without a refit.
    interpretation : str
        Statistical question that the operation answers.
    cost : {"cheap", "moderate", "expensive"}
        Relative cost category used by combined reports.
    refusal : Refusal or None
        The record of why the operation is not available: its reason code, the failed
        condition and the alternative. :attr:`reason` is its text, and a raise of the
        operation carries the same record.
    requires_arguments : tuple of str
        Arguments the caller must pass. An entry either has no default, or has a
        default that the operation refuses on this result family.
    accepts_random_state : bool
        Whether a combined run can forward its top-level seed.
    requires_replay : str or None
        Name of the :class:`Replayability` field the operation needs. ``None`` means the
        operation reads stored artifacts only.
    """

    operation: str
    result_family: str
    methods: tuple[str, ...]
    available: bool
    status: AssessmentStatus
    required_artifacts: tuple[str, ...]
    execution: Literal["summarize", "retarget", "refit"]
    deterministic_from_saved: bool
    interpretation: str
    cost: Literal["cheap", "moderate", "expensive"]
    refusal: Refusal | None = None
    #: Arguments the caller must supply, so a combined report cannot run this operation.
    #: An entry covers two cases: the operation has no default for it, or the operation
    #: refuses its own default on this fit. ``simulated_confounding`` is the second case,
    #: because a continuous fit refuses the bare ``estimand="ate"`` default. Declared
    #: here rather than special-cased by name in ``run_all``, which knows nothing about
    #: any particular operation.
    requires_arguments: tuple[str, ...] = ()
    accepts_random_state: bool = False
    #: The :class:`Replayability` field this operation needs from the stored result.
    #: One declaration per row, applied once in :meth:`_CapabilityFacade._capability_map`,
    #: because two facades each patching their own rows left ``refute`` claiming
    #: ``available=True`` on a result with no estimator while ``truncation_curve``,
    #: ``benchmark`` and ``simulated_confounding`` beside it reported the truth.
    requires_replay: str | None = None

    @property
    def reason(self) -> str | None:
        """The text of :attr:`refusal`, or ``None`` when the row declares none."""
        return None if self.refusal is None else self.refusal.message()

    def __repr__(self) -> str:
        from ._assessment_summary import capability_repr

        return capability_repr(self)


#: The fitted methods each result family declares by default.
_FAMILY_METHODS: dict[str, tuple[str, ...]] = {
    # A riesz_tmle fit declares the operations its family's methods share; the operations
    # that read a mechanism or a replay its adapter lacks carry the Riesz records
    # (:mod:`cleverly.riesz.assessment`, plan 6.2).
    "point": ("tmle", "collaborative_tmle", "drtmle", "riesz_tmle"),
    "longitudinal": ("tmle", "sdr", "ipsi", "gcomp", "ipw", "parametric_gformula", "riesz_tmle"),
    "structural": ("snmm",),
    "blip": ("tmle",),
    AUGMENTED_TRIAL_FAMILY: ("atmle",),
    # DR-TMLE fits a difference-scale projection, and the per-arm outcome-adaptive C-TMLE a
    # point estimate of one (P1 PR 3).
    "effect_modification": ("tmle", "drtmle", "collaborative_tmle", "ep"),
    CONTINUOUS_SURVIVAL_FAMILY: ("tmle",),
    CONTINUOUS_LONGITUDINAL_FAMILY: ("tmle",),
    "dose_response": ("tmle",),
    "mediation": ("tmle",),
    # Every candidate of an exposure-ranking run is a point fit by one shared estimator,
    # and the run admits the point methods that supply inference.
    "exposure_ranking": ("tmle", "collaborative_tmle", "drtmle"),
}


def _capability(
    operation: str,
    family: str,
    *,
    artifacts: Sequence[str],
    interpretation: str,
    execution: Literal["summarize", "retarget", "refit"] = "summarize",
    deterministic: bool = True,
    cost: Literal["cheap", "moderate", "expensive"] = "cheap",
    available: bool = True,
    status: AssessmentStatus = AssessmentStatus.PASSED,
    refusal: Refusal | None = None,
    requires_arguments: Sequence[str] = (),
    methods: Sequence[str] | None = None,
    accepts_random_state: bool = False,
    requires_replay: str | None = None,
) -> AssessmentCapability:
    return AssessmentCapability(
        operation=operation,
        result_family=family,
        methods=tuple(methods if methods is not None else _FAMILY_METHODS[family]),
        available=available,
        status=status,
        required_artifacts=tuple(artifacts),
        execution=execution,
        deterministic_from_saved=deterministic,
        interpretation=interpretation,
        cost=cost,
        refusal=refusal,
        requires_arguments=tuple(requires_arguments),
        accepts_random_state=accepts_random_state,
        requires_replay=requires_replay,
    )


def projection_sensitivity_refusal(operation: str) -> Refusal:
    """R9 of the P1 plan: a sensitivity analysis or refutation of a projection coefficient.

    Parameters
    ----------
    operation : str
        The refused operation.

    Returns
    -------
    Refusal
        An ``IMPLEMENTATION_GAP`` record with roadmap ``X82``, whose parts F to H hold these
        rows.
    """
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"{operation} is defined for a mean or a contrast of means, and a working-model "
        "coefficient of a conditional contrast has no derivation of it.",
        alternative="Run it on ATE() or RiskRatio() on the same study.",
        roadmap="X82",
    )


#: R-evalue-slope of the P1 PR 3 plan: an E-value of a working-model coefficient.
EVALUE_PROJECTION_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "An E-value maps a risk ratio, and a working-model coefficient of a conditional contrast "
    "other than the constant term on the log-ratio scale is not one.",
    alternative="Bound the CATE projection with omitted_confounding() on scale='difference'.",
)

#: R-evalue-constant: the constant of a log-ratio projection on the constant basis.
EVALUE_PROJECTION_CONSTANT_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "The constant term of a log-ratio projection on the constant basis is the marginal log "
    "risk ratio.",
    alternative="Identify RiskRatio() on the same study and run the E-value there.",
)

#: The sensitivity rows of a projection fit that keep R9: no derivation for a coefficient
#: has been read (P1 PR 3 plan, 1.4).
PROJECTION_R9_SENSITIVITY = (
    "missingness",
    "tipping_gamma",
    "simulated_confounding",
    "marginal_bounds",
)


def projection_evalue_refusal(result: Any) -> Refusal:
    """The E-value refusal of a projection fit: R-evalue-constant or R-evalue-slope.

    Parameters
    ----------
    result : TMLEResult
        A fit of a conditional contrast's projection.

    Returns
    -------
    Refusal
        R-evalue-constant for a log-ratio fit on the constant basis alone, and
        R-evalue-slope otherwise.
    """
    spec = getattr(getattr(result, "nuisance", None), "effect_modification", None)
    constant_only = (
        spec is not None and len(spec.terms) == 1 and tuple(spec.intercept_columns) == (0,)
    )
    return _evalue_record(None if spec is None else str(spec.scale), constant_only)


def _evalue_record(scale: str | None, constant_only: bool) -> Refusal:
    """R-evalue-constant on the log ratio's constant basis alone, R-evalue-slope otherwise."""
    if scale == "log_ratio" and constant_only:
        return EVALUE_PROJECTION_CONSTANT_REFUSAL
    return EVALUE_PROJECTION_REFUSAL


#: The fitted methods that declare a point-treatment operation by default, and the same
#: methods with AdaptiveIPTW, which declares the operations it supports one by one.
POINT_METHODS = ("tmle", "collaborative_tmle", "drtmle")
POINT_METHODS_WITH_IPTW = (*POINT_METHODS, "adaptive_iptw", "riesz_tmle")

#: The refusal of ``refute`` on an effect curve (R-curve-refute of the P1 PR 3 plan): the fit
#: that produced the curve is what a refutation refits.  This is the static row's record; a
#: curve's own row names one of its coefficients, or, for an EP curve, the same-basis
#: projection (:func:`_curve_refute_row`).
CURVE_REFUTE_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "refute refits an estimator and compares one reported estimate. A curve is computed from a "
    "fit and reports no estimand of its own.",
    alternative="Run refute on the fit that produced the curve, naming one of its coefficients.",
)

#: The ``truncation_curve`` row of an EP curve: the truncation curve reports an interval at
#: each bound, and the projection on the same basis has one.  An EP curve's own row names
#: its basis (:func:`_ep_truncation_row`).
EP_TRUNCATION_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "The truncation curve reports an estimate and its interval at each bound, and an EP curve "
    "has no interval. The projection on the same basis has both.",
    alternative=(
        "Fit ConditionalContrast(..., model=basis) with method='tmle' and call "
        "truncation_curve() on that fit."
    ),
)

#: The ``truncation_curve`` row of a projection curve, which reads the producing fit's curve.
_CURVE_TRUNCATION_ROUTED = _capability(
    "truncation_curve",
    "effect_modification",
    artifacts=("the producing fit's nuisance predictions", "its targeting state"),
    execution="retarget",
    cost="moderate",
    requires_replay="summarize_existing_artifacts",
    interpretation=(
        "the producing fit's truncation curve: its coefficients retargeted at each declared "
        "mechanism bound"
    ),
)


#: Why a DR-TMLE fit with ``guard=()``, and its curve, have no ``corrections`` row.
_NO_CORRECTION_TERM = "the fitted DR-TMLE guard subtracts no correction term"

#: The ``corrections`` row of a DR-TMLE projection curve, which reads the producing fit's.
_CURVE_CORRECTIONS_ROUTED = _capability(
    "corrections",
    "effect_modification",
    artifacts=("the producing fit's doubly-robust correction state",),
    requires_replay="summarize_existing_artifacts",
    interpretation=(
        "the producing fit's correction identities: one row per arm, basis term and equation"
    ),
)


# This is intentionally data rather than branches hidden inside the facade.  Contract tests
# check both directions: every operation covers every family, and no declaration names a
# family or operation that the public result surface no longer exposes.
ASSESSMENT_CAPABILITIES: tuple[AssessmentCapability, ...] = (
    _capability(
        "support",
        "point",
        artifacts=("fitted analytic mechanism", "targeting weights"),
        interpretation="arm, regimen, shift, or incremental support for the identified functional",
        methods=POINT_METHODS_WITH_IPTW,
    ),
    _capability(
        "nuisance_models",
        "point",
        artifacts=(
            "out-of-fold nuisance predictions",
            "method selection state",
            "repeat-specific point estimates",
            "reported standard errors",
        ),
        interpretation=(
            "held-out nuisance fit, collaborative selection, and descriptive split spread"
        ),
        methods=POINT_METHODS_WITH_IPTW,
    ),
    _capability(
        "score_equations",
        "point",
        artifacts=("targeting state", "influence curves"),
        interpretation="the score equations the selected method actually solved",
        methods=POINT_METHODS_WITH_IPTW,
    ),
    _capability(
        "corrections",
        "point",
        artifacts=("doubly-robust correction state",),
        interpretation="the correction identities solved by guarded doubly-robust targeting",
        methods=("drtmle",),
    ),
    _capability(
        "truncation_curve",
        "point",
        artifacts=("fitted nuisance predictions", "targeting state"),
        execution="retarget",
        cost="moderate",
        interpretation="estimate stability across declared mechanism bounds",
        requires_replay="retarget_cached_nuisances",
        methods=POINT_METHODS_WITH_IPTW,
    ),
    _capability(
        "refute",
        "point",
        artifacts=("fitted estimator configuration", "analysis data"),
        execution="refit",
        deterministic=False,
        cost="expensive",
        accepts_random_state=True,
        interpretation="behavior under placebo, noise, and subsampling perturbations",
        # AdaptiveIPTW refits through its estimator (X82 part I), and the request gate
        # reads ``refute_refusal``, so a test the call refuses is refused by name.
        methods=POINT_METHODS_WITH_IPTW,
        requires_replay="refit_nuisances",
    ),
    _capability(
        "support",
        "longitudinal",
        artifacts=("cumulative mechanism products", "regimen histories"),
        interpretation="history-specific support and cumulative leverage at every node",
    ),
    _capability(
        "nuisance_models",
        "longitudinal",
        artifacts=(
            "observed-law treatment predictions",
            "observed-law censoring predictions",
            "node pseudo-outcomes",
            "initial node predictions",
            "nuisance learner diagnostics",
        ),
        interpretation=(
            "weighted treatment, censoring, outcome, and pseudo-outcome fit by node and "
            "fitted recursion"
        ),
    ),
    _capability(
        "score_equations",
        "longitudinal",
        artifacts=("stagewise targeting state",),
        interpretation="one targeting score and convergence record per regimen and node",
    ),
    _capability(
        "corrections",
        "longitudinal",
        artifacts=(),
        available=False,
        status=AssessmentStatus.NOT_APPLICABLE,
        refusal=Refusal(
            RefusalReason.INVALID_DECLARATION,
            "longitudinal targeting does not use the point-treatment correction system",
        ),
        interpretation="the correction identities solved by guarded doubly-robust targeting",
    ),
    _capability(
        "truncation_curve",
        "longitudinal",
        artifacts=(
            "raw sequential mechanism predictions, out of fold when cross-fitted",
            "unfitted recursive learner templates",
            "resolved regimen plans",
        ),
        execution="refit",
        cost="expensive",
        requires_arguments=("bounds",),
        requires_replay="refit_nuisances",
        interpretation=(
            "estimate stability across declared mechanism bounds; on a repeated fit, the "
            "median over draws at each bound"
        ),
    ),
    _capability(
        "refute",
        "longitudinal",
        artifacts=("fitted sequential estimator configuration", "analysis panel"),
        execution="refit",
        deterministic=False,
        cost="expensive",
        accepts_random_state=True,
        requires_replay="rerun_configuration",
        interpretation=(
            "behavior under a Markov treatment placebo, noise covariates, subsampling, and "
            "bootstrap resampling of the panel"
        ),
    ),
    # The structural nested mean model (X82 part D). The fit keeps its own positivity and
    # learner record in ``result.structural_diagnostics``, so the two summaries redirect there.
    _capability(
        "support",
        "structural",
        artifacts=(
            "standardized Jacobian eigenvalues",
            "extreme class-probability shares",
            "the least-informed cell of each node",
        ),
        available=False,
        status=AssessmentStatus.UNAVAILABLE,
        refusal=Refusal(
            RefusalReason.API_REDIRECTION,
            "a structural fit records its positivity in its own diagnostics: the smallest "
            "standardized eigenvalue of each diagonal Jacobian block, below which the fit "
            "refuses, the share of extreme class probabilities at each node, and the cell of "
            "each node with the least information on its blip.",
            alternative=(
                "Read result.structural_diagnostics.smallest_eigenvalue, "
                "result.structural_diagnostics.extreme_share and "
                "result.structural_diagnostics.limiting_cell."
            ),
        ),
        interpretation="whether each node's treatment varies given the history",
    ),
    _capability(
        "nuisance_models",
        "structural",
        artifacts=("nuisance learner diagnostics",),
        available=False,
        status=AssessmentStatus.UNAVAILABLE,
        refusal=Refusal(
            RefusalReason.API_REDIRECTION,
            "a structural fit builds no held-out nuisance report. Its own diagnostics record the "
            "inner cross-validated risks of a Super Learner for every outcome and product-mean "
            "regression, and nothing about the fit of a plain learner, which you compare on "
            "held-out rows yourself. The count of constant fits covers the classification "
            "regressions with a fold of one class, and does not check the outcome fits.",
            alternative=(
                "Read result.structural_diagnostics.learner_diagnostics and "
                "result.structural_diagnostics.n_constant_fits."
            ),
        ),
        interpretation="held-out fit of the outcome means and the product means",
    ),
    _capability(
        "score_equations",
        "structural",
        artifacts=(),
        available=False,
        status=AssessmentStatus.NOT_APPLICABLE,
        refusal=Refusal(
            RefusalReason.INVALID_DECLARATION,
            "g-estimation solves its linear estimating equations exactly, by a backward linear "
            "solve over the nodes, and no targeting step iterates toward them.",
        ),
        interpretation="the score equations the selected method actually solved",
    ),
    _capability(
        "corrections",
        "structural",
        artifacts=(),
        available=False,
        status=AssessmentStatus.NOT_APPLICABLE,
        refusal=Refusal(
            RefusalReason.INVALID_DECLARATION,
            "g-estimation does not use the point-treatment correction system.",
        ),
        interpretation="the correction identities solved by guarded doubly-robust targeting",
    ),
    _capability(
        "truncation_curve",
        "structural",
        artifacts=(),
        available=False,
        status=AssessmentStatus.NOT_APPLICABLE,
        refusal=Refusal(
            RefusalReason.INVALID_DECLARATION,
            "no mechanism bound enters a g-estimation fit: positivity_margin counts extreme "
            "probabilities and truncates nothing, so no bound moves the estimate.",
        ),
        interpretation="estimate stability across declared mechanism bounds",
    ),
    _capability(
        "refute",
        "structural",
        artifacts=("fitted structural estimator configuration", "analysis panel"),
        execution="refit",
        deterministic=False,
        cost="expensive",
        accepts_random_state=True,
        requires_replay="rerun_configuration",
        interpretation=(
            "behavior under a Markov treatment placebo, noise covariates, subsampling, and "
            "bootstrap resampling of the panel"
        ),
    ),
    # The projection of each node's blip (X99). Each node is a pooled working-model LTMLE
    # on its sub-panel, which the result keeps, so each diagnostic reads those fits.
    _capability(
        "support",
        "blip",
        artifacts=("each node's working-model fit", "bounded cumulative probabilities"),
        interpretation=(
            "per node and cell, the cumulative-probability and truncation summary of the "
            "node's working-model fit"
        ),
    ),
    _capability(
        "nuisance_models",
        "blip",
        artifacts=("each node's nuisance learner diagnostics",),
        interpretation="the held-out fit of each node's outcome regressions and mechanisms",
    ),
    _capability(
        "score_equations",
        "blip",
        artifacts=("each node's stacked working-model scores",),
        interpretation="every stacked node score of each node's fit, against the fit's tol",
    ),
    _capability(
        "corrections",
        "blip",
        artifacts=(),
        available=False,
        status=AssessmentStatus.NOT_APPLICABLE,
        refusal=Refusal(
            RefusalReason.INVALID_DECLARATION,
            "a blip projection does not use the point-treatment correction system.",
        ),
        interpretation="the correction identities solved by guarded doubly-robust targeting",
    ),
    _capability(
        "truncation_curve",
        "blip",
        artifacts=("fitted blip estimator configuration", "outer split", "fit seed"),
        execution="refit",
        cost="expensive",
        requires_arguments=("bounds",),
        requires_replay="refit_nuisances",
        interpretation=(
            "coefficient stability across declared cumulative mechanism bounds, each node "
            "refitted on the fit's own split and seed"
        ),
    ),
    _capability(
        "refute",
        "blip",
        artifacts=(),
        available=False,
        status=AssessmentStatus.UNAVAILABLE,
        refusal=Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "no refutation reference is derived for a blip projection; the Markov placebo of "
            "the node-t treatment, whose reference is zero for every coefficient, is not "
            "built for this result.",
            alternative=(
                "For a full node use result.node_fit(t).diagnostics.refute(...) on the regimen "
                "cells. At 2 to 4 folds use the overlap, weights, calibration or learners plot."
            ),
            roadmap="X82",
        ),
        interpretation="behavior under placebo, noise, and subsampling perturbations",
    ),
    # Adaptive TMLE of a trial with external data (X90). The fit keeps the engine's own
    # record, so each diagnostic reads it; no mechanism bound and no refutation is derived.
    _capability(
        "support",
        AUGMENTED_TRIAL_FAMILY,
        artifacts=("cross-fitted trial-membership probabilities", "bounded trial propensities"),
        interpretation=(
            "whether the trial covers the external rows: P(S = 1 | W) on the external rows "
            "(A3), and the treatment probabilities in the trial"
        ),
    ),
    _capability(
        "nuisance_models",
        AUGMENTED_TRIAL_FAMILY,
        artifacts=("resolved learners", "per-fold working-model selections"),
        interpretation=(
            "the learners of each role and the working models each fold selected, with their "
            "cross-validated penalty and risk"
        ),
    ),
    _capability(
        "score_equations",
        AUGMENTED_TRIAL_FAMILY,
        artifacts=("score residuals at the end of the fit", "influence curve"),
        interpretation=(
            "the effect-model, bias-model and trial-membership scores, and the mean of the "
            "influence function against the fit's stopping rule"
        ),
    ),
    _capability(
        "corrections",
        AUGMENTED_TRIAL_FAMILY,
        artifacts=("trial-membership fluctuations", "working-model steps"),
        interpretation=(
            "the Pi fluctuation epsilon and the Pi/beta_S passes after the working models "
            "were selected"
        ),
    ),
    _capability(
        "truncation_curve",
        AUGMENTED_TRIAL_FAMILY,
        artifacts=(),
        available=False,
        status=AssessmentStatus.UNAVAILABLE,
        refusal=augmented_trial_refusal("truncation_curve", "truncation"),
        interpretation="estimate stability across declared mechanism bounds",
    ),
    _capability(
        "refute",
        AUGMENTED_TRIAL_FAMILY,
        artifacts=(),
        available=False,
        status=AssessmentStatus.UNAVAILABLE,
        refusal=augmented_trial_refusal("refute", "refutation"),
        interpretation="behavior under placebo, noise, subsampling and bootstrap refits",
    ),
    # The continuous-time survival TMLE (X6, X101). Its diagnostics read the engine's own
    # record; the refutation and the truncation curve refit the stored estimator, and so does
    # the simulated common cause among the sensitivity rows.
    _capability(
        "support",
        CONTINUOUS_SURVIVAL_FAMILY,
        artifacts=("estimated treatment probabilities", "estimated censoring survival"),
        interpretation=(
            "overlap of the treatment and censoring fits, and the share of cells the floor "
            "on pi(a | L) S_c(u- | a, L) raised"
        ),
    ),
    _capability(
        "nuisance_models",
        CONTINUOUS_SURVIVAL_FAMILY,
        artifacts=("hazard selections", "censoring selection", "treatment selection"),
        interpretation=(
            "the cross-validated selection of each cause's hazard, the censoring hazard and "
            "the treatment model"
        ),
    ),
    _capability(
        "score_equations",
        CONTINUOUS_SURVIVAL_FAMILY,
        artifacts=("standardized scores at the end of the walk", "targeting record"),
        interpretation=(
            "each target's |P_n D*| / sigma against the stopping cutoff of the one-step walk"
        ),
    ),
    _capability(
        "corrections",
        CONTINUOUS_SURVIVAL_FAMILY,
        artifacts=(),
        available=False,
        status=AssessmentStatus.NOT_APPLICABLE,
        refusal=continuous_survival_refusal("corrections"),
        interpretation="the correction identities solved by guarded doubly-robust targeting",
    ),
    _capability(
        "truncation_curve",
        CONTINUOUS_SURVIVAL_FAMILY,
        artifacts=("estimator configuration", "analysis data"),
        execution="refit",
        cost="expensive",
        requires_replay="refit_nuisances",
        interpretation=(
            "estimate stability across floors on pi(a | L) S_c(u- | a, L), rerun from "
            "refitted initial hazards after an exact replay of the fit at its own floor"
        ),
    ),
    _capability(
        "refute",
        CONTINUOUS_SURVIVAL_FAMILY,
        artifacts=("estimator configuration", "analysis data"),
        execution="refit",
        deterministic=False,
        cost="expensive",
        accepts_random_state=True,
        requires_replay="rerun_configuration",
        interpretation=(
            "behavior under a treatment placebo on a contrast, a noise covariate and "
            "subsampling on the fit's folds, read descriptively"
        ),
    ),
    # The continuous-time longitudinal TMLE (X6 part (e)). Its diagnostics read the engine's
    # own record; no adapter replays or refits the node passes (X105 part (d)).
    _capability(
        "support",
        CONTINUOUS_LONGITUDINAL_FAMILY,
        artifacts=("weight floor and bounded share", "visit caps and followers"),
        interpretation=(
            "the share of followed cells the floor on the treatment-censoring product raised, "
            "the bounded hazard and visit jumps, and each regime's visit cap and followers"
        ),
    ),
    _capability(
        "nuisance_models",
        CONTINUOUS_LONGITUDINAL_FAMILY,
        artifacts=(
            "hazard selections",
            "visit selection",
            "censoring selection",
            "treatment selection",
        ),
        interpretation=(
            "the cross-validated selection of each cause's hazard, the visit intensity, the "
            "censoring hazard and the treatment model"
        ),
    ),
    _capability(
        "score_equations",
        CONTINUOUS_LONGITUDINAL_FAMILY,
        artifacts=("standardized scores at the end of the node walks", "node scores"),
        interpretation=(
            "each target's |P_n D*| / sigma against the cutoff s_n, and each node's score"
        ),
    ),
    _capability(
        "corrections",
        CONTINUOUS_LONGITUDINAL_FAMILY,
        artifacts=(),
        available=False,
        status=AssessmentStatus.NOT_APPLICABLE,
        refusal=continuous_longitudinal_refusal("corrections"),
        interpretation="the correction identities solved by guarded doubly-robust targeting",
    ),
    _capability(
        "truncation_curve",
        CONTINUOUS_LONGITUDINAL_FAMILY,
        artifacts=(),
        available=False,
        status=AssessmentStatus.UNAVAILABLE,
        refusal=continuous_longitudinal_refusal("truncation_curve"),
        interpretation="estimate stability across floors on the treatment-censoring product",
    ),
    _capability(
        "refute",
        CONTINUOUS_LONGITUDINAL_FAMILY,
        artifacts=(),
        available=False,
        status=AssessmentStatus.UNAVAILABLE,
        refusal=continuous_longitudinal_refusal("refute"),
        interpretation="behavior under placebo, noise and subsampling refits",
    ),
    # An effect curve (P1 plan 3.5).  It shares the six operations of every family, read off
    # the producing fit, and declares four of its own, which only a curve has.
    _capability(
        "support",
        "effect_modification",
        artifacts=("the producing fit's mechanism",),
        requires_replay="summarize_existing_artifacts",
        interpretation="overlap of the producing fit's mechanism, as the point support report",
    ),
    _capability(
        "nuisance_models",
        "effect_modification",
        artifacts=("the producing fit's out-of-fold nuisance predictions",),
        requires_replay="summarize_existing_artifacts",
        interpretation="the producing fit's held-out nuisance fit",
    ),
    _capability(
        "score_equations",
        "effect_modification",
        artifacts=("the producing fit's targeting or debiasing state",),
        requires_replay="summarize_existing_artifacts",
        interpretation=(
            "the score equations the producing fit solved: the projection's targeting, or the "
            "EP learner's debiasing regression"
        ),
    ),
    _capability(
        "corrections",
        "effect_modification",
        artifacts=(),
        available=False,
        status=AssessmentStatus.NOT_APPLICABLE,
        refusal=Refusal(
            RefusalReason.INVALID_DECLARATION,
            "a projection curve fitted by TMLE or the per-arm C-TMLE, and an EP curve fitted "
            "by one debiasing regression, solve no doubly-robust correction equations.",
        ),
        interpretation="the correction identities solved by guarded doubly-robust targeting",
    ),
    _capability(
        "truncation_curve",
        "effect_modification",
        artifacts=(),
        available=False,
        status=AssessmentStatus.UNAVAILABLE,
        refusal=EP_TRUNCATION_REFUSAL,
        interpretation="estimate stability across declared mechanism bounds",
    ),
    _capability(
        "refute",
        "effect_modification",
        artifacts=(),
        available=False,
        status=AssessmentStatus.UNAVAILABLE,
        refusal=CURVE_REFUTE_REFUSAL,
        interpretation="behavior under placebo, noise, and subsampling perturbations",
    ),
    *(
        _capability(
            operation,
            "effect_modification",
            artifacts=("the producing estimator", "analysis data", "out-of-fold refits"),
            execution="refit",
            deterministic=True,
            cost="expensive",
            accepts_random_state=True,
            requires_replay="refit_nuisances",
            interpretation=interpretation,
        )
        for operation, interpretation in (
            (
                "calibration",
                "out-of-fold calibration slope and binned table against the doubly robust "
                "pseudo-outcome; point readings",
            ),
            (
                "risk_comparison",
                "out-of-fold doubly robust risk against the constant, the T-learner and the "
                "DR-learner; point readings",
            ),
            ("stability", "spread of the curve across split seeds and the alternative basis"),
            ("modifier_stability", "change in out-of-fold risk without each modifier"),
        )
    ),
    # X92 PR-5: the targeting curve of the curve refit on a declared split.  Its draws are
    # seeded by ``random_state``, so one seed gives one frame.
    _capability(
        "targeting_curve",
        "effect_modification",
        artifacts=("the producing estimator", "analysis data", "a refit on a declared split"),
        execution="refit",
        deterministic=True,
        cost="expensive",
        accepts_random_state=True,
        requires_replay="refit_nuisances",
        interpretation=(
            "TOC, cumulative gain, AUTOC and Qini of the curve refit on a training split, "
            "evaluated on the other rows with half-sample bootstrap intervals"
        ),
    ),
    # The kernel-smoothed dose-response curve (X104). Each declared pair is targeted by its own
    # one-dimensional fluctuation; the result keeps the pairs' support records, their scores
    # and the outcome regression at the observed dose, and no estimator to refit.
    _capability(
        "support",
        "dose_response",
        artifacts=("the declared pairs' support records",),
        interpretation=(
            "the Kish effective size of each pair's clever covariate against the declaration's "
            "support floor, and the smallest fitted density"
        ),
    ),
    _capability(
        "score_equations",
        "dose_response",
        artifacts=("each pair's mean score at its solution", "each pair's standard error"),
        interpretation=(
            "each pair's fluctuation score on the scaled outcome against the package's score "
            "threshold; the fit refuses an unsolved pair, so this restates convergence"
        ),
    ),
    _capability(
        "nuisance_models",
        "dose_response",
        artifacts=("the outcome regression at the observed dose", "the fold assignment"),
        interpretation=(
            "the fit of the outcome regression at the observed dose: out of fold on a "
            "cross-fitted fit, in sample otherwise"
        ),
    ),
    _capability(
        "corrections",
        "dose_response",
        artifacts=(),
        available=False,
        status=AssessmentStatus.NOT_APPLICABLE,
        refusal=Refusal(
            RefusalReason.INVALID_DECLARATION,
            "each declared pair is targeted by its own one-dimensional fluctuation, and no "
            "doubly-robust correction system is solved.",
        ),
        interpretation="the correction identities solved by guarded doubly-robust targeting",
    ),
    _capability(
        "truncation_curve",
        "dose_response",
        artifacts=(),
        available=False,
        status=AssessmentStatus.NOT_APPLICABLE,
        refusal=Refusal(
            RefusalReason.INVALID_DECLARATION,
            "no mechanism bound enters a dose-response fit: the clever covariate divides by "
            "the fitted density without a floor, and support_floor labels the pairs below it "
            "and truncates nothing.",
        ),
        interpretation="estimate stability across declared mechanism bounds",
    ),
    _capability(
        "refute",
        "dose_response",
        artifacts=(),
        available=False,
        status=AssessmentStatus.UNAVAILABLE,
        refusal=Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "no refutation test is derived for a kernel-smoothed dose-response curve: each "
            "pair is a smoothed mean outcome at a dose, the placebo, common-cause and subset "
            "references of refute are written for a contrast or an arm mean of a point "
            "treatment, and the result keeps no estimator to refit.",
            alternative=NO_ALTERNATIVE,
            roadmap="X82",
        ),
        interpretation="behavior under placebo, noise, and subsampling perturbations",
    ),
    # The static mediation effects (X5). The result keeps each fold's models, the out-of-fold
    # nuisances and the solved tilts, and no estimator configuration to refit.
    _capability(
        "support",
        "mediation",
        artifacts=("the out-of-fold g, h and r", "the truncation bound"),
        interpretation=(
            "the positivity floors of each block's clever covariates: the smallest g, h and "
            "r it divides by, and the Kish size of the g and h part of its outcome covariate"
        ),
    ),
    _capability(
        "score_equations",
        "mediation",
        artifacts=("each tilt's relative score at its solution",),
        interpretation=(
            "each tilt column's score under the package's relative rule; the fit refuses an "
            "unsolved tilt, so this restates convergence"
        ),
    ),
    _capability(
        "nuisance_models",
        "mediation",
        artifacts=("the out-of-fold g, h, q, r and b", "the fold assignment"),
        interpretation=(
            "the fits of g, h, q, r and b at the observed data: out of fold on a cross-fitted "
            "fit, in sample otherwise"
        ),
    ),
    _capability(
        "corrections",
        "mediation",
        artifacts=(),
        available=False,
        status=AssessmentStatus.NOT_APPLICABLE,
        refusal=Refusal(
            RefusalReason.INVALID_DECLARATION,
            "a mediation fit solves one logistic fluctuation per nuisance and building "
            "block, and no doubly-robust correction system.",
        ),
        interpretation="the correction identities solved by guarded doubly-robust targeting",
    ),
    _capability(
        "truncation_curve",
        "mediation",
        artifacts=(),
        available=False,
        status=AssessmentStatus.UNAVAILABLE,
        refusal=Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "the truncation curve is not built for a mediation fit yet: a static fit "
            "truncates g, h and r at one bound, and refitting it at other bounds needs the "
            "fit's configuration kept (X5).",
            alternative=NO_ALTERNATIVE,
            roadmap="X5",
        ),
        interpretation="estimate stability across declared mechanism bounds",
    ),
    _capability(
        "refute",
        "mediation",
        artifacts=(),
        available=False,
        status=AssessmentStatus.UNAVAILABLE,
        refusal=Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "no refutation test is derived for mediation effects: the placebo, common-cause "
            "and subset references of refute are written for a contrast of a point "
            "treatment, and the result keeps no estimator to refit.",
            alternative=NO_ALTERNATIVE,
            roadmap="X82",
        ),
        interpretation="behavior under placebo, noise, and subsampling perturbations",
    ),
)


def _learners_rows() -> tuple[AssessmentCapability, ...]:
    """The ``learners`` row of every family (X130).

    The point row runs on TMLE, C-TMLE and DR-TMLE fits; :func:`assessment_capabilities`
    refuses it on an AdaptiveIPTW fit with the record the call raises. Every other family
    declares the record :func:`~cleverly.validation._learner_refusals.family_refusal` gives,
    and a longitudinal row is resolved again for the fit's own method.
    """
    from .validation._learner_refusals import family_refusal

    rows = []
    for family in _FAMILY_METHODS:
        if family == "exposure_ranking":
            continue
        refusal = family_refusal(family)
        rows.append(
            _capability(
                "learners",
                family,
                artifacts=(
                    ("fitted estimator configuration", "analysis data", "fold labels and seeds")
                    if refusal is None
                    else ()
                ),
                execution="refit",
                deterministic=False,
                cost="expensive",
                accepts_random_state=True,
                available=refusal is None,
                status=AssessmentStatus.PASSED if refusal is None else AssessmentStatus.UNAVAILABLE,
                refusal=refusal,
                interpretation=(
                    "the nuisance learners' calibration, overfit gap, training-size drift and "
                    "swaps, read through their effect on the estimate"
                ),
                methods=POINT_METHODS_WITH_IPTW if family == "point" else None,
                # A continuous-time longitudinal fit's checks read its stored treatment
                # rows and each refit check refuses itself (X130 R-D2); a mediation
                # artifact without its estimator, or an ATMLE fit without working models,
                # still reads calibration and history, and its refit checks refuse (R-D3,
                # R-D7). An ATMLE refit runs through the learner tools' own adapter.
                requires_replay=(
                    "refit_nuisances"
                    if refusal is None
                    and family
                    not in (CONTINUOUS_LONGITUDINAL_FAMILY, "mediation", AUGMENTED_TRIAL_FAMILY)
                    else None
                ),
                # The default checks refit tens of times, and a swap to the default library
                # costs a Super Learner fit per seed, so a combined report runs them only when
                # the caller names the checks it pays for.
                requires_arguments=("checks",) if refusal is None else (),
            )
        )
    return tuple(rows)


ASSESSMENT_CAPABILITIES = (*ASSESSMENT_CAPABILITIES, *_learners_rows())

#: The operations only an effect curve declares.
CURVE_OPERATIONS = (
    "calibration",
    "risk_comparison",
    "stability",
    "modifier_stability",
    "targeting_curve",
)


@dataclass(frozen=True)
class SensitivityRoute:
    """Where one sensitivity operation is implemented, and how its estimand is supplied.

    ``needs_estimand`` is a property of the target's *signature*, not of the operation's
    name: four omitted-variable analyses and :func:`tipping_gamma` all take ``estimand``
    as their second positional argument, so the facade can fill that position in for a fit
    that reports no bare ``"ate"``.  :func:`tipping_gamma` defaults it to ``None`` and
    resolves that by the facade's own rule, so a filled name and the call's resolution
    agree; it keeps the positional flag because a caller may pass the name there.
    ``benchmark`` and ``missingness`` take ``covariates``
    and ``gamma`` there, and ``evalue`` selects for itself from a ``None`` sentinel --
    injecting a name into any of those positions would silently pass it as something else.

    It does not say whether the operation takes an estimand at all.  ``benchmark`` takes
    one as a keyword-only argument with the same ambiguous ``"ate"`` default, and the
    facade fills that in by keyword.  :func:`_defaults_to_ambiguous_estimand` answers that
    second question from the signature, and it is the one the deferral reads.
    """

    module: str
    function: str
    needs_estimand: bool = False


#: Data for the same reason ``ASSESSMENT_CAPABILITIES`` is, and paired with it by a contract
#: test in both directions: every declared sensitivity capability has a route, and every
#: route is declared.  The alternative -- a ``module``/``function`` pair passed by each
#: method plus an ``operation in {...}`` set inside the dispatcher -- is a second registry
#: that no test can see, and it is how ``tipping_gamma`` came to be the one operation of its
#: signature shape that did not get a default estimand.
SENSITIVITY_ROUTES: dict[str, SensitivityRoute] = {
    "omitted_confounding": SensitivityRoute(
        "omitted_variable", "omitted_variable_bounds", needs_estimand=True
    ),
    "robustness_value": SensitivityRoute(
        "omitted_variable", "robustness_value", needs_estimand=True
    ),
    "elements": SensitivityRoute("omitted_variable", "sensitivity_elements", needs_estimand=True),
    "benchmark": SensitivityRoute("omitted_variable", "benchmark"),
    "contour": SensitivityRoute("omitted_variable", "contour_data", needs_estimand=True),
    "evalue": SensitivityRoute("evalue", "evalue"),
    "missingness": SensitivityRoute("missingness", "missingness_tilt"),
    "tipping_gamma": SensitivityRoute("missingness", "tipping_gamma", needs_estimand=True),
    "simulated_confounding": SensitivityRoute(
        "simulated_confounding", "simulated_confounding", needs_estimand=True
    ),
    "marginal_bounds": SensitivityRoute("marginal", "marginal_sensitivity_bounds"),
}


#: Why an SDR fit has no score-equation report.
SDR_SCORE_EQUATIONS_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "the SDR estimator fits no fluctuation, so no node solves a score equation.",
    alternative="diagnostics.support() reports each node's transform range and bound share.",
)

#: Why a sequential baseline fit has no score-equation report.
BASELINE_SCORE_EQUATIONS_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "the sequential g-computation, IPW and parametric g-formula estimators fit no fluctuation, "
    "so no node solves a score equation.",
    alternative="diagnostics.support() reports each node's weights and bound share.",
)

#: Why an IPSI fit has no score-equation report.
IPSI_SCORE_EQUATIONS_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "the IPSI estimator fits no fluctuation, so no node solves a score equation.",
    alternative=(
        "diagnostics.support() reports each node's weights, bound share and mechanism term."
    ),
)


def _recorded_rows(data: Any) -> Any:
    """The phase-two rows of a two-phase cohort, the only rows with a recorded treatment.

    ``None`` on any other data, where every row is read.
    """
    record = getattr(data, "two_phase", None)
    return None if record is None else np.asarray(record.phase_two, dtype=bool)


def _family(result: Any) -> str:
    family = getattr(result, "assessment_family", None)
    if not isinstance(family, str) or not family:
        raise TypeError(
            "assessment requires the fitted artifact to declare a non-empty assessment_family"
        )
    return family


def _method(result: Any) -> str:
    declared = getattr(result, "fitted_method", None)
    if isinstance(declared, str) and declared:
        return declared
    raise TypeError("assessment requires the fitted artifact to declare its fitted method")


def _is_projection(result: Any) -> bool:
    """Whether ``result`` is a point fit of a conditional contrast's projection."""
    return getattr(getattr(result, "config", None), "parameter_axis", None) == (
        "effect_modification"
    )


def _is_ep_curve(curve: Any) -> bool:
    """Whether ``curve`` came from the EP learner, which has no truncation curve."""
    return getattr(curve, "fitted_method", None) == "ep"


def _curve_fit_wide_rules(
    result: Any, rows: tuple[AssessmentCapability, ...]
) -> tuple[AssessmentCapability, ...]:
    """Refuse each curve row whose call this curve refuses whatever the arguments.

    Each rule reads the predicate its call raises from (:mod:`cleverly._curve_assessment`)
    and carries the call's own record, so a row never reads available where the call
    refuses.  A curve that keeps no producing fit or estimator meets no rule here: the replay
    gate refuses its rows.
    """
    from ._curve_assessment import (
        modifier_stability_refusal,
        stability_refusal,
        targeting_curve_refusal,
    )

    rules = {
        "modifier_stability": modifier_stability_refusal,
        "stability": stability_refusal,
        "targeting_curve": targeting_curve_refusal,
    }
    from .effect_modification import curve_tools_refusal

    method = getattr(result, "fitted_method", None)
    tools = curve_tools_refusal(method)
    if bool(
        getattr(getattr(result, "fit", None), "data", None) and result.fit.data.has_intermediate
    ):
        # A controlled direct effect projection: every held-out tool builds the total effect's
        # pseudo-outcome, so each row refuses but ``learners``, which reads the producing fit
        # and builds no curve pseudo-outcome (X130 Part D plan, sec. 1.2.4).
        from .effect_modification import CDE_CURVE_TOOLS_REFUSAL

        return tuple(
            row
            if row.operation == "learners"
            else replace(
                row,
                available=False,
                status=AssessmentStatus.UNAVAILABLE,
                refusal=CDE_CURVE_TOOLS_REFUSAL,
            )
            for row in rows
        )
    resolved = []
    for row in rows:
        if row.operation == "truncation_curve" and not _is_ep_curve(result):
            # A projection curve reads its producing fit's truncation curve (P1 PR 3, 3.3).
            resolved.append(_CURVE_TRUNCATION_ROUTED)
            continue
        if row.operation == "truncation_curve":
            resolved.append(_ep_truncation_row(result, row))
            continue
        if row.operation == "refute":
            resolved.append(_curve_refute_row(result, row))
            continue
        if row.operation == "corrections" and method == "drtmle":
            # A DR-TMLE projection solves the correction equations per arm and term, so its
            # curve reads the producing fit's corrections (P1 PR 3, 3.1 step 8).  A fit with
            # guard=() solves none, and the curve's row says what the fit's row says.
            fit = getattr(result, "fit", None)
            routed = _CURVE_CORRECTIONS_ROUTED
            if fit is not None and not getattr(fit, "solved_corrections", False):
                routed = replace(
                    routed,
                    available=False,
                    status=AssessmentStatus.NOT_APPLICABLE,
                    refusal=Refusal(
                        RefusalReason.INVALID_DECLARATION,
                        _NO_CORRECTION_TERM,
                    ),
                )
            resolved.append(routed)
            continue
        rule = rules.get(row.operation)
        refusal = None if rule is None or not row.available else rule(result)
        if tools is not None and row.available and row.operation in CURVE_OPERATIONS:
            # The held-out rows rebuild the TMLE pseudo-outcome, which a DR-TMLE or per-arm
            # C-TMLE projection's estimate does not solve (P1 PR 3).
            refusal = tools
        resolved.append(
            row
            if refusal is None
            else replace(row, available=False, status=AssessmentStatus.UNAVAILABLE, refusal=refusal)
        )
    return tuple(resolved)


def _curve_refute_row(curve: Any, row: AssessmentCapability) -> AssessmentCapability:
    """The ``refute`` row of a curve, naming what this curve's refutation refits.

    A projection curve redirects to its producing fit and names one of that fit's
    coefficients.  An EP curve's producing fit reports no coefficients, so the row redirects
    to the projection by ``method="tmle"`` on the curve's basis, as its sensitivity rows do.
    """
    if _is_ep_curve(curve):
        basis = _ep_basis(curve)
        refusal = replace(
            CURVE_REFUTE_REFUSAL,
            condition=(
                f"{CURVE_REFUTE_REFUSAL.condition} An EP curve's fit reports no coefficients on "
                "the curve's basis. "
                f"The projection on the same basis, {basis}, does."
            ),
            alternative=(
                "Fit ConditionalContrast(..., model=curve.model.basis) with method='tmle' and "
                "run refute on that fit."
            ),
        )
    else:
        refusal = replace(
            CURVE_REFUTE_REFUSAL,
            alternative=(
                "Run refute on the fit that produced the curve, naming a coefficient such as "
                f"'{_projection_coefficient(curve)}'."
            ),
        )
    return replace(row, refusal=refusal)


def _ep_truncation_row(curve: Any, row: AssessmentCapability) -> AssessmentCapability:
    """The ``truncation_curve`` row of an EP curve, resolved by the same-basis projection.

    The projection by ``method="tmle"`` on the curve's basis, at the size the curve used, has
    an interval at each bound.  The EP fit's nuisance fit is that projection on the constant
    basis, so its live truncation gate says whether the call runs: where it runs, the row
    redirects to it and names the basis; where it refuses, the row carries its record.
    """
    from .sensitivity.positivity import truncation_refusal

    if curve.fit is None:
        return row
    nuisance_fit = getattr(curve.fit, "nuisance_fit", None)
    assert nuisance_fit is not None, "an EP fit keeps its constant-basis projection"
    target = {item.operation: item for item in assessment_capabilities(nuisance_fit)}.get(
        "truncation_curve"
    )
    # The static row says whether the method has the call; the live gate is what the call
    # raises for this fit's settings (an adaptive or jackknife fit refuses it).
    blocked = target.refusal if target is not None and not target.available else None
    if blocked is None:
        blocked = truncation_refusal(nuisance_fit, None)
    if blocked is not None:
        refusal = _same_basis_record(curve, blocked)
    else:
        basis = _ep_basis(curve)
        refusal = replace(
            EP_TRUNCATION_REFUSAL,
            condition=EP_TRUNCATION_REFUSAL.condition.replace(
                "the same basis", f"the same basis, {basis},"
            ),
            alternative=(
                "Fit ConditionalContrast(..., model=curve.model.basis) with method='tmle' and "
                "call truncation_curve() on that fit."
            ),
        )
    return replace(row, refusal=refusal)


def assessment_capabilities(result: Any) -> tuple[AssessmentCapability, ...]:
    """All operation declarations for the result's family."""
    rows = _family_capabilities(result)
    from .validation._learner_refusals import learner_tools_refusal

    # The learner tools cover TMLE fits only, and a later part of X130 reaches the other
    # TMLE families. The row carries the record ``learners()`` raises, so the two agree.
    refusal = learner_tools_refusal(result, "learners()")
    refused = (
        AssessmentStatus.NOT_APPLICABLE
        if refusal is OBSERVED_LAW_NUISANCE_REFUSAL
        else AssessmentStatus.UNAVAILABLE
    )
    return tuple(
        replace(
            row,
            available=refusal is None,
            status=AssessmentStatus.PASSED if refusal is None else refused,
            refusal=refusal,
        )
        if row.operation == "learners" and (refusal is not None or not row.available)
        else row
        for row in rows
    )


def _family_capabilities(result: Any) -> tuple[AssessmentCapability, ...]:
    """The operation declarations for the result's family, before the learner-tools rule."""

    family = _family(result)
    rows = tuple(item for item in ASSESSMENT_CAPABILITIES if item.result_family == family)
    if family in (
        AUGMENTED_TRIAL_FAMILY,
        CONTINUOUS_SURVIVAL_FAMILY,
        CONTINUOUS_LONGITUDINAL_FAMILY,
        "dose_response",
        "blip",
        "mediation",
    ):
        # The rows read the engine's own record; none of the point-treatment or
        # longitudinal rules below reads an adaptive TMLE, continuous-time or dose-response
        # fit.
        return rows
    if family == "effect_modification":
        # A curve has its own fit-wide rules; none of the point rules below reads a curve.
        return _curve_fit_wide_rules(result, rows)
    if family == "point" and is_observed_law_fit(result):
        # The complete-outcome natural-course mean ran no learner: no nuisance to report.
        rows = tuple(
            replace(
                row,
                available=False,
                status=AssessmentStatus.NOT_APPLICABLE,
                refusal=OBSERVED_LAW_NUISANCE_REFUSAL,
            )
            if row.operation in ("support", "truncation_curve", "nuisance_models")
            else row
            for row in rows
        )
    if family == "point" and is_natural_course_fit(result):
        rows = tuple(
            replace(
                row,
                available=False,
                status=AssessmentStatus.UNAVAILABLE,
                refusal=NATURAL_COURSE_SUPPORT_REFUSAL,
            )
            if row.operation == "support"
            else row
            for row in rows
        )
    if family == "point" and getattr(result.config, "parameter_axis", None) == "learned_rule":
        # The support report reads one rule per row, and a learned-rule fit of several
        # splits has one rule per row in each split.
        from .interventions.learned import learned_rule_splits_refusal

        splits = learned_rule_splits_refusal("diagnostics.support()", result.n_repeats)
        if splits is not None:
            rows = tuple(
                replace(
                    row,
                    available=False,
                    status=AssessmentStatus.UNAVAILABLE,
                    refusal=splits,
                )
                if row.operation == "support"
                else row
                for row in rows
            )
    estimator = getattr(result.config, "estimator", "tmle") if family == "longitudinal" else None
    if estimator in ("sdr", "ipsi", "gcomp", "ipw", "parametric_gformula"):
        # An SDR, IPSI or baseline fit has no fluctuation, so no node solves a score
        # equation.  The support report carries its weights and bound shares instead.
        refusal = {
            "sdr": SDR_SCORE_EQUATIONS_REFUSAL,
            "ipsi": IPSI_SCORE_EQUATIONS_REFUSAL,
            "gcomp": BASELINE_SCORE_EQUATIONS_REFUSAL,
            "ipw": BASELINE_SCORE_EQUATIONS_REFUSAL,
            "parametric_gformula": BASELINE_SCORE_EQUATIONS_REFUSAL,
        }[estimator]
        rows = tuple(
            replace(
                row,
                available=False,
                status=AssessmentStatus.NOT_APPLICABLE,
                refusal=refusal,
            )
            if row.operation == "score_equations"
            else row
            for row in rows
        )
    truncation = None
    if family == "longitudinal":
        # A g-computation or g-formula estimate reads no treatment mechanism, so no bound
        # moves it; a SurvivalCTMLE or SurvivalDRTMLE replay would rerun a selection or a
        # drift loop that no study measures. The call reads the same helper.
        from .longitudinal.estimator import longitudinal_truncation_refusal

        truncation = longitudinal_truncation_refusal(result)
        # A learned-regimen fit refuses every surface that runs the fit again (F27): the
        # truncation call raises this record before any other, and the facade's refute
        # call raises it from this row. The free refute() reaches it at the refit, after
        # its request checks.
        from .longitudinal.learned import learned_regimen_refusal

        learned = learned_regimen_refusal(result, "the truncation curve")
        if learned is not None:
            truncation = learned
            refit = learned_regimen_refusal(result, "a refit")
            rows = tuple(
                replace(row, available=False, status=AssessmentStatus.UNAVAILABLE, refusal=refit)
                if row.operation == "refute"
                else row
                for row in rows
            )
    if truncation is not None:
        rows = tuple(
            replace(
                row,
                available=False,
                status=AssessmentStatus.UNAVAILABLE,
                refusal=truncation,
            )
            if row.operation == "truncation_curve"
            else row
            for row in rows
        )
    if family == "longitudinal":
        from .longitudinal.estimator import hazard_replay

        # The truncation replay does not rebuild a hazard fit's regressions of the future on
        # covariates after baseline (H31), nor the weighted walk of each modified treatment
        # policy (H25). The call raises the method's own refusal above before it reaches the
        # replay, so that one stands.
        walk = hazard_replay(result)
        if walk is not None and truncation is None:
            rows = tuple(
                replace(
                    row,
                    available=False,
                    status=AssessmentStatus.UNAVAILABLE,
                    refusal=walk,
                )
                if row.operation == "truncation_curve"
                else row
                for row in rows
            )
    if (
        family == "point"
        and result.data.treatment_kind == "continuous"
        and result.config.parameter_axis == "msm"
    ):
        # The arm positivity report cannot interpret a continuous density. No
        # dose-grid support diagnostic is implemented for this projection axis.
        rows = tuple(
            replace(
                row,
                available=False,
                status=AssessmentStatus.UNAVAILABLE,
                refusal=Refusal(
                    RefusalReason.IMPLEMENTATION_GAP,
                    "a continuous MSM has no implemented dose-grid support diagnostic.",
                    alternative=NO_ALTERNATIVE,
                    roadmap="X65",
                ),
            )
            if row.operation == "support"
            else row
            for row in rows
        )
    rows = tuple(
        replace(
            row,
            available=False,
            status=AssessmentStatus.NOT_APPLICABLE,
            refusal=Refusal(
                RefusalReason.INVALID_DECLARATION,
                _NO_CORRECTION_TERM
                if _method(result) == "drtmle"
                else "the fitted method does not use the correction system",
            ),
        )
        if row.operation == "corrections"
        and row.available
        and not getattr(result, "solved_corrections", False)
        else row
        for row in rows
    )
    if family in ("point", "longitudinal"):
        rows = _riesz_rows(result, rows)
    from .sensitivity.positivity import refits_reduced_regressions

    if refits_reduced_regressions(result):
        # A guarded DR-TMLE truncation curve retargets cached primary nuisances and
        # refits reduced regressions inside that step. It does not call the outer
        # estimator.refit(), whose configuration preflight controls refit_nuisances.
        # The ordinary reduction uses its fitted bounds; missing-outcome reductions
        # receive the swept bounds because those define two regression targets.
        # `truncation_refusal` asks the reduction settings that step reads.  An
        # AdaptiveIPTW curve refits each key's reduced regression in every targeting round
        # at every bound, so it is priced the same way.
        #
        # Declared here rather than as a second registry row because a family may declare
        # each operation once, and the cost is a fact about the fitted result rather than
        # about the family.  `reason` stays unset: it is documented, and contract-tested,
        # as the explanation an *unavailable* row owes its caller, and this row runs.
        rows = tuple(
            replace(
                row,
                execution="refit",
                cost="expensive",
                requires_replay="retarget_cached_nuisances",
            )
            if row.operation == "truncation_curve" and row.available
            else row
            for row in rows
        )
    return rows


def _riesz_rows(
    result: Any, rows: tuple[AssessmentCapability, ...]
) -> tuple[AssessmentCapability, ...]:
    """The support and truncation rows of a ``riesz_tmle`` fit carry the Riesz records.

    A learned representer fits no mechanism, so the support report, which tabulates one,
    redirects to the representer report; no Riesz fit has a truncation curve (plan 6.2).
    The calls raise the same records.
    """
    from .riesz.assessment import propensity_refusal, truncation_refusal

    records = {
        "support": propensity_refusal(result),
        "truncation_curve": truncation_refusal(result),
    }
    resolved = []
    for row in rows:
        record = records.get(row.operation)
        if record is None:
            resolved.append(row)
            continue
        status = (
            AssessmentStatus.NOT_APPLICABLE
            if record.reason is RefusalReason.API_REDIRECTION
            else AssessmentStatus.UNAVAILABLE
        )
        resolved.append(replace(row, available=False, status=status, refusal=record))
    return tuple(resolved)


class _AbsentReport(Enum):
    TOKEN = "absent report"


#: What an interpreter reads when nobody supplied arguments for its operation.
_NO_ARGUMENTS: Mapping[str, Any] = MappingProxyType({})


@dataclass(frozen=True)
class AssessmentItem:
    """One immutable result in a combined diagnostic or validation report.

    Parameters
    ----------
    name : str
        Operation name.
    status : AssessmentStatus
        Outcome or omission status.
    detail : str
        Interpreted findings or the omission reason.
    next_steps : tuple of str
        Suggested follow-up actions.
    _report : Any
        Retained payload, including a legitimate None, or the private absence sentinel.
        Excluded from equality. Dataframes use immutable cached storage.
    arguments : mapping of str to Any
        The invocation this row describes, and empty when there is none. A row whose
        operation ran, and a row whose operation refused after it was invoked, carry the
        effective arguments, which include the signature defaults and the resolved seed. A
        row that its request refuses before any invocation carries its request with the
        signature defaults bound. A deferred row carries the request as supplied, plus the
        combined run's seed when the operation accepts one. It binds no signature default,
        because the default is what such a row refuses: an ambiguous ``estimand="ate"``
        recorded as effective would name an argument the operation declines. A row this fit
        refuses outright carries nothing, because no request was considered and none can
        make it run. Excluded from equality because argument values can contain arrays.
    refusal : Refusal or None
        The record of the refusal behind an omission: its reason code, the failed condition
        and the alternative. ``None`` for an operation that ran, and for a deferral that
        no refusal causes, such as a cost the caller has not paid for.
    """

    name: str
    status: AssessmentStatus
    detail: str
    next_steps: tuple[str, ...] = ()
    _report: Any = field(default=_AbsentReport.TOKEN, compare=False, repr=False)
    arguments: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)
    refusal: Refusal | None = None

    @property
    def report(self) -> Any:
        """Return the retained payload, or None when this operation did not run."""
        if self._report is _AbsentReport.TOKEN:
            return None
        payload = _unpack_cached(self._report)
        # The row keeps the frame, which the cache packs; the caller gets the curve. An
        # exposure-ranking row keeps each candidate's curve as it was returned.
        if self.name == "truncation_curve" and not isinstance(payload, CandidateReports):
            return TruncationCurve(payload)
        return payload

    def __repr__(self) -> str:
        from ._assessment_summary import item_repr

        return item_repr(self)


@dataclass(frozen=True, eq=False)
class TruncationCurve:
    """The estimate re-computed at other limits on the probabilities that weight it.

    ``result.diagnostics.truncation_curve()`` returns one. It holds the frame the curve
    computes and reads like it: attribute access, ``[]``, ``len`` and iteration go to the
    frame, so ``curve["psi"]`` and ``curve.columns`` work. Pass :meth:`to_frame` where a
    dataframe itself is needed, such as ``isinstance`` or a frame comparison. Two curves
    compare by identity.

    Parameters
    ----------
    frame : dataframe
        One row per limits pair and estimand. A point-treatment curve carries the estimate,
        its spread, the share of units capped and the fitted reference; a longitudinal curve
        carries the estimate, the fitted reference and the capped score-cell counts.

    See Also
    --------
    cleverly.sensitivity.positivity.truncation_curve : The frame of a point-treatment fit.
    cleverly.plotting.sensitivity : The plot :meth:`plot` draws.
    """

    frame: Any

    def to_frame(self) -> Any:
        """Return the curve's frame.

        Returns
        -------
        dataframe
            The frame, in the fit's backend.
        """
        return self.frame

    def plot(self, **kwargs: Any) -> Any:
        """Plot the estimate against the probability limits, with the share of units capped.

        Parameters
        ----------
        **kwargs
            Passed to :func:`cleverly.plotting.sensitivity`: ``estimand=``,
            ``outcome_label=``, ``units=`` and ``title=``.

        Returns
        -------
        Figure
            Two panels with a shared x axis.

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
        >>> fig = result.diagnostics.truncation_curve().plot()
        >>> fig.axes[0].get_ylabel()
        'Average effect'
        >>> plt.close(fig)
        """
        from .plotting import sensitivity

        return sensitivity(self, **kwargs)

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the curve.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"short"`` prints one row per estimand and limits, with the change from the
            fitted estimate and how much the limits capped. ``"full"`` adds every limits
            pair to six significant figures.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``,
            ``notes`` and ``reading`` hold the parts as data.
        """
        from ._truncation_summary import curve_summary

        return curve_summary(self, check_detail(detail))

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from ._truncation_summary import curve_repr

        return curve_repr(self)

    def __getattr__(self, name: str) -> Any:
        # Dunder lookups (copy, pickle, numpy protocols) stay on the curve, and ``frame``
        # is absent only while an unpickled curve is being rebuilt.
        if name.startswith("__") or name == "frame":
            raise AttributeError(name)
        return getattr(self.frame, name)

    def __getitem__(self, key: Any) -> Any:
        return self.frame[key]

    def __len__(self) -> int:
        return len(self.frame)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.frame)


def _item_columns(items: Sequence[AssessmentItem], **extra: Any) -> dict[str, Any]:
    """The frame payload every assessment surface emits, after any leading columns."""
    return {
        **extra,
        "check": [item.name for item in items],
        "status": [item.status.value for item in items],
        "detail": [item.detail for item in items],
        "next_steps": ["; ".join(item.next_steps) for item in items],
    }


def _retained(item: AssessmentItem, what: str) -> Any:
    """The payload an operation kept, or a ``KeyError`` naming what did not run."""
    if item._report is _AbsentReport.TOKEN:
        raise KeyError(f"{what} {item.name!r} did not run")
    return item.report


def _distinct_steps(items: Sequence[AssessmentItem]) -> tuple[str, ...]:
    """Every suggested next step across ``items``, in its first-seen order."""
    return tuple(dict.fromkeys(step for item in items for step in item.next_steps))


@dataclass(frozen=True)
class DiagnosticReport:
    """Collect statuses from a combined diagnostic or sensitivity run.

    Parameters
    ----------
    items : tuple of AssessmentItem
        Results for the requested operations.
    include_refits : bool
        Whether the run allowed operations that refit nuisance models.
    include_retargets : bool
        Whether the run allowed moderate retargets, beyond the default cheap retargets.
    backend : str or None
        Dataframe backend used by :meth:`to_frame` when ``data`` is omitted.
    surface : {"diagnostics", "sensitivity"}
        The facade whose ``run_all()`` made the report, which titles its summary.

    See Also
    --------
    ValidationReport : The battery that reads stored artifacts only.
    cleverly.assessment.DiagnosticsFacade : What produces this report.
    cleverly.AssessmentCapability : The declaration behind one item.

    Notes
    -----
    A skipped or refused item remains in the report. Caller-deferred work has its own
    status. A capability known to be unsupported is an omission. A refusal raised during
    an aggregate run remains unavailable, and later operations still run.

    Examples
    --------
    >>> from cleverly import AssessmentStatus, DiagnosticReport
    >>> from cleverly.assessment import AssessmentItem
    >>> item = AssessmentItem("support", AssessmentStatus.PASSED, "no material warning")
    >>> report = DiagnosticReport(items=(item,))
    >>> report["support"].status == AssessmentStatus.PASSED
    True
    """

    items: tuple[AssessmentItem, ...]
    #: The two cost classes a caller can opt into, declared separately because they are
    #: disjoint: ``refute`` and ``benchmark`` refit nuisances without retargeting, and
    #: ``truncation_curve``, ``missingness`` and ``tipping_gamma`` retarget cached
    #: nuisances without refitting any.  Folding them into one flag made whichever class
    #: it did not name a silent rider on the other.
    include_refits: bool = False
    include_retargets: bool = False
    backend: str | None = None
    surface: str = "diagnostics"

    def __getitem__(self, name: str) -> AssessmentItem:
        """Return the report item named ``name``.

        Parameters
        ----------
        name
            Operation name to retrieve.

        Returns
        -------
        AssessmentItem
            Matching report item.

        Raises
        ------
        KeyError
            If the report does not contain ``name``.
        """
        for item in self.items:
            if item.name == name:
                return item
        raise KeyError(f"no diagnostic named {name!r}; have {[item.name for item in self.items]}")

    def to_frame(self, data: Any = None) -> Any:
        """Return report items as a dataframe.

        Parameters
        ----------
        data : Any
            Optional dataframe whose backend selects the output type.

        Returns
        -------
        Any
            A pandas or Polars dataframe with one row per operation.
        """
        return emit_frame(_item_columns(self.items), data, backend=self.backend)

    def report(self, name: str) -> Any:
        """Return the retained object for an operation that ran.

        Parameters
        ----------
        name : str
            Operation name.

        Returns
        -------
        Any
            The operation's retained report or dataframe.

        Raises
        ------
        KeyError
            If the operation did not run.
        """
        return _retained(self[name], "diagnostic")

    def reports(self) -> dict[str, Any]:
        """Return retained objects for operations that ran.

        Returns
        -------
        dict of str to Any
            Operation names mapped to their retained reports.
        """
        return {
            item.name: item.report for item in self.items if item._report is not _AbsentReport.TOKEN
        }

    def next_steps(self) -> tuple[str, ...]:
        """Return de-duplicated next steps in report order.

        Returns
        -------
        tuple of str
            Suggested follow-up actions in their first-seen order.
        """
        return _distinct_steps(self.items)

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the report.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"short"`` prints one row per check with its result and one finding, the
            reading and the notes. ``"full"`` adds every row with its whole reason.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``,
            ``notes`` and ``reading`` hold the parts as data.
        """
        from ._assessment_summary import diagnostic_summary

        return diagnostic_summary(self, check_detail(detail))

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from ._assessment_summary import diagnostic_repr

        return diagnostic_repr(self)


@dataclass(frozen=True)
class ValidationReport:
    """Collect results from the inexpensive validation battery.

    Parameters
    ----------
    items : tuple of AssessmentItem
        Validation checks and their statuses.
    backend : str or None
        Dataframe backend used by :meth:`to_frame` when ``data`` is omitted.

    See Also
    --------
    DiagnosticReport : The combined run, which may retarget or refit.
    cleverly.estimators.TMLEResult : Carries the artifacts this battery reads.
    cleverly.validation.score_check : One of the checks the battery runs.

    Notes
    -----
    The default battery reads stored artifacts. It does not refit nuisance
    models.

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
    >>> report = result.validate()
    >>> len(report.items) > 0
    True
    """

    items: tuple[AssessmentItem, ...]
    backend: str | None = None

    @property
    def passed(self) -> bool:
        """Return whether every required check passed."""
        return all(item.status not in _BLOCKING for item in self.items)

    def __bool__(self) -> bool:
        return self.passed

    def __getitem__(self, name: str) -> AssessmentItem:
        """Return the validation item named ``name``.

        Parameters
        ----------
        name
            Check name to retrieve.

        Returns
        -------
        AssessmentItem
            Matching validation item.

        Raises
        ------
        KeyError
            If the report does not contain ``name``.
        """
        for item in self.items:
            if item.name == name:
                return item
        raise KeyError(f"no validation check named {name!r}")

    def report(self, name: str) -> Any:
        """Return the retained object for a check that ran.

        Parameters
        ----------
        name : str
            Check name.

        Returns
        -------
        Any
            The check's retained report or dataframe.

        Raises
        ------
        KeyError
            If the report has no check ``name``, or the check did not run.
        """
        return _retained(self[name], "validation check")

    def reports(self) -> dict[str, Any]:
        """Return retained objects for checks that ran.

        Returns
        -------
        dict of str to Any
            Check names mapped to their retained reports.
        """
        return {
            item.name: item.report for item in self.items if item._report is not _AbsentReport.TOKEN
        }

    def next_steps(self) -> tuple[str, ...]:
        """Return de-duplicated next steps in report order.

        Returns
        -------
        tuple of str
            Suggested follow-up actions in their first-seen order.
        """
        return _distinct_steps(self.items)

    def to_frame(self, data: Any = None) -> Any:
        """Return validation items as a dataframe.

        Parameters
        ----------
        data : Any
            Optional dataframe whose backend selects the output type.

        Returns
        -------
        Any
            A pandas or Polars dataframe with one row per check.
        """
        return emit_frame(_item_columns(self.items), data, backend=self.backend)

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the report.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"short"`` prints one row per check with its result and one finding, the
            reading and the notes. ``"full"`` adds every row with its whole reason.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``,
            ``notes`` and ``reading`` hold the parts as data.
        """
        from ._assessment_summary import validation_summary

        return validation_summary(self, check_detail(detail))

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from ._assessment_summary import validation_repr

        return validation_repr(self)


@dataclass(frozen=True)
class AssessmentReport:
    """Collect validation, diagnostics, and sensitivity in one post-fit battery.

    Parameters
    ----------
    validation : ValidationReport
        Checks that read stored fitted artifacts.
    diagnostics : DiagnosticReport
        Method and support diagnostics.
    sensitivity : DiagnosticReport
        Sensitivity analyses and explicit omissions.
    """

    validation: ValidationReport
    diagnostics: DiagnosticReport
    sensitivity: DiagnosticReport

    @property
    def backend(self) -> str | None:
        """Return the backend inherited from the validation surface."""
        return self.validation.backend

    def _presented(self) -> tuple[tuple[str, AssessmentItem], ...]:
        owned = {item.name for item in self.validation.items}
        return (
            *(("validation", item) for item in self.validation.items),
            *(("diagnostics", item) for item in self.diagnostics.items if item.name not in owned),
            *(("sensitivity", item) for item in self.sensitivity.items),
        )

    @property
    def attention(self) -> tuple[AssessmentItem, ...]:
        """Return rows with an explicit failure or warning."""
        return tuple(item for _, item in self._presented() if item.status in _ATTENTION)

    @property
    def omissions(self) -> tuple[AssessmentItem, ...]:
        """Return rows that were deferred, not applicable, or unavailable."""
        return tuple(item for _, item in self._presented() if item.status in _OMISSIONS)

    def next_steps(self) -> tuple[str, ...]:
        """Return de-duplicated next steps in presentation order.

        Returns
        -------
        tuple of str
            Suggested follow-up actions in their first-seen order.
        """
        return _distinct_steps([item for _, item in self._presented()])

    def report(self, name: str, *, surface: str | None = None) -> Any:
        """Return one retained report by operation and optional surface.

        Parameters
        ----------
        name : str
            Operation name.
        surface : {"validation", "diagnostics", "sensitivity"} or None
            Surface to select when names overlap.

        Returns
        -------
        Any
            Retained operation report.
        """
        if surface is not None:
            if surface not in {"validation", "diagnostics", "sensitivity"}:
                raise KeyError(f"unknown assessment surface {surface!r}")
            candidates = tuple((surface, item) for item in getattr(self, surface).items)
        else:
            candidates = self._presented()
        matches = [(owner, item) for owner, item in candidates if item.name == name]
        if not matches:
            raise KeyError(f"no presented assessment report named {name!r}")
        if len(matches) > 1:
            owners = [owner for owner, _ in matches]
            raise KeyError(
                f"assessment report {name!r} is ambiguous across {owners}; pass surface="
            )
        return _retained(matches[0][1], "assessment operation")

    def to_frame(self, data: Any = None) -> Any:
        """Return one row per presented surface and operation.

        Parameters
        ----------
        data : Any
            Optional dataframe whose backend selects the output type.

        Returns
        -------
        Any
            A pandas or Polars dataframe with a ``surface`` column.
        """
        rows = self._presented()
        return emit_frame(
            _item_columns([item for _, item in rows], surface=[surface for surface, _ in rows]),
            data,
            backend=self.validation.backend,
        )

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the report.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"short"`` prints one row per check with its result and one finding, the
            reading and the notes. ``"full"`` adds every row with its whole reason.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``,
            ``notes`` and ``reading`` hold the parts as data.
        """
        from ._assessment_summary import assessment_summary

        return assessment_summary(self, check_detail(detail))

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from ._assessment_summary import assessment_repr

        return assessment_repr(self)


@dataclass(frozen=True)
class Replayability:
    """Describe which post-fit actions a saved result can reproduce.

    Parameters
    ----------
    summarize_existing_artifacts : bool
        Whether stored diagnostics can be summarized.
    retarget_cached_nuisances : bool
        Whether targeting can run again from cached primary nuisances. A guarded DR-TMLE
        curve can refit reduced regressions inside that step.
    evaluate_stored_representer : bool
        Whether the stored representer can evaluate another parameter.
    refit_nuisances : bool
        Whether the result retains enough configuration for nuisance refits.
    evaluate_new_data : bool
        Whether the fitted result can score new observations.
    unreconstructible : tuple of str
        Missing components that prevent reconstruction.
    rerun_configuration : bool
        Whether the stored estimator configuration can fit changed data, without the
        promise of an exact reproduction. A longitudinal fit with unseeded learners reruns
        and cannot replay; a refutation needs only the rerun.
    """

    summarize_existing_artifacts: bool
    retarget_cached_nuisances: bool
    evaluate_stored_representer: bool
    refit_nuisances: bool
    evaluate_new_data: bool
    unreconstructible: tuple[str, ...] = ()
    rerun_configuration: bool = False

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of what the saved result can redo.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"short"`` prints each action and whether it is possible, the reading and a
            note naming what the result lacks. ``"full"`` adds what each action needs.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``,
            ``notes`` and ``reading`` hold the parts as data.
        """
        from ._assessment_summary import replay_summary

        return replay_summary(self, check_detail(detail))

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from ._assessment_summary import replay_repr

        return replay_repr(self)


def replayability(result: Any) -> Replayability:
    """Derive replay capabilities from stored artifacts and the normalized method."""

    if _family(result) == AUGMENTED_TRIAL_FAMILY:
        # An adaptive TMLE fit keeps its method, its split and its study, so it reruns on
        # changed data. It stores no point-treatment targeting state or representer, and a
        # refit selects its own working model, so nothing retargets or refits in place.
        return Replayability(True, False, False, False, False, (), rerun_configuration=True)
    if _family(result) == CONTINUOUS_SURVIVAL_FAMILY:
        # A continuous-time fit keeps its estimator, with the seed resolved, and its data,
        # so it refits its nuisances and reruns on changed data. It keeps no hazard jumps,
        # so nothing retargets in place, and no representer.
        absent = tuple(
            name
            for name, held in (
                ("estimator configuration", getattr(result, "estimator", None)),
                ("analysis data", getattr(result, "data", None)),
            )
            if held is None
        )
        ok = not absent
        return Replayability(True, False, False, ok, False, absent, rerun_configuration=ok)
    if _family(result) == CONTINUOUS_LONGITUDINAL_FAMILY:
        # A continuous-time longitudinal fit keeps its record and its estimates. No adapter
        # replays or refits its node passes (X105 part (d)), so nothing retargets, refits or
        # reruns.
        return Replayability(True, False, False, False, False, ("node-pass replay adapter",))
    if _family(result) == "effect_modification":
        return _curve_replayability(result)
    if _family(result) == "mediation":
        # A mediation fit keeps its blocks' estimates, each fold's models, the solved tilts
        # and its estimator, so its nuisances refit (MediationResult.refit). Nothing
        # retargets in place.
        held = getattr(result, "estimator", None) is not None
        return Replayability(
            True, False, False, held, False, () if held else ("estimator configuration",)
        )
    if _family(result) == "dose_response":
        # A dose-response fit keeps its pairs' estimates, support records, scores and the
        # outcome regression at the observed dose. It keeps no estimator, data or node
        # predictions, so nothing refits, retargets or reruns.
        return Replayability(True, False, False, False, False, ("estimator configuration",))
    if _family(result) == "exposure_ranking":
        return _exposure_ranking_replayability(result)
    if _family(result) == "blip":
        # A blip projection keeps its settings, its split and its seed, so it refits every
        # node at another bound or reruns on a changed panel. It retargets nothing.
        rerun = getattr(result, "estimator", None) is not None
        return Replayability(
            True,
            False,
            False,
            rerun,
            False,
            () if rerun else ("estimator configuration",),
            rerun_configuration=rerun,
        )
    if _family(result) == "structural":
        # A structural fit keeps its settings and its split. It reruns on a changed panel;
        # it stores no targeting state or representer to retarget or evaluate.
        rerun = getattr(result, "estimator", None) is not None
        return Replayability(
            True,
            False,
            False,
            False,
            False,
            () if rerun else ("estimator configuration",),
            rerun_configuration=rerun,
        )
    if _family(result) == "longitudinal":
        from .longitudinal.estimator import (
            LONGITUDINAL_REPLAY_MSM_DECLARATION,
            LONGITUDINAL_REPLAY_REGIMEN_DECLARATION,
        )
        from .longitudinal.msm import refuse_evaluated_msm_functions
        from .longitudinal.regimen import refuse_regimen_rules

        # Every draw of a repeated fit is replayed, so a reason any draw carries applies.
        missing = list(
            dict.fromkeys(item for draw in result._repeats for item in draw.replay_recipe.omissions)
        )
        # These are the same guards the replay runs. A modified result may retain every
        # learner template and evaluated array yet lack the declarations needed to use
        # them as a new fitted result.
        try:
            refuse_regimen_rules(result.config.regimens)
        except (CapabilityError, DataError):
            missing.append(LONGITUDINAL_REPLAY_REGIMEN_DECLARATION)
        try:
            refuse_evaluated_msm_functions(result.msm)
        except (CapabilityError, DataError):
            missing.append(LONGITUDINAL_REPLAY_MSM_DECLARATION)
        # A rerun needs the stored template and the declarations a fit checks. It does not
        # need seeded learners, because no rerun promises the fitted numbers.
        declared = not {
            LONGITUDINAL_REPLAY_REGIMEN_DECLARATION,
            LONGITUDINAL_REPLAY_MSM_DECLARATION,
        } & set(missing)
        rerun = declared and getattr(result, "estimator", None) is not None
        return Replayability(
            True, False, False, not missing, False, tuple(missing), rerun_configuration=rerun
        )

    estimator = getattr(result, "estimator", None)
    if estimator is None:
        return Replayability(True, False, False, False, False, ("estimator configuration",))
    refuse_functions = getattr(estimator, "_refuse_undeclared_functions", None)
    if callable(refuse_functions) and not declarations_pass(refuse_functions):
        return Replayability(True, False, False, False, False, (POINT_REPLAY_DECLARATION,))
    # The checks a refit runs before any learner, read without fitting. A result whose
    # estimator was modified to a configuration that refit() refuses keeps its cached
    # nuisances, so it still retargets, and only the refit slot reads false.
    refit_refusal = getattr(estimator, "_refit_configuration_refusal", None)
    data = getattr(result, "data", None)
    if callable(refit_refusal) and data is not None and refit_refusal(data) is not None:
        return Replayability(True, True, False, False, False, (POINT_REPLAY_REFIT_CONFIGURATION,))
    return Replayability(True, True, False, True, False, rerun_configuration=True)


def _curve_replayability(curve: Any) -> Replayability:
    """What an effect curve can redo: it reads and refits through its producing fit.

    The summaries read the producing fit, so they need it kept.  The refits rerun its
    estimator; a projection's producing fit also passes its own refit preflight, so a
    configuration ``refit()`` refuses before a learner is refused here as well.
    """
    fit = getattr(curve, "fit", None)
    if fit is None:
        return Replayability(False, False, False, False, False, (CURVE_REPLAY_NO_FIT,))
    if getattr(fit, "estimator", None) is None:
        return Replayability(True, False, False, False, False, (CURVE_REPLAY_NO_ESTIMATOR,))
    if getattr(fit, "assessment_family", None) == "point":
        producer = replayability(fit)
        refit = producer.refit_nuisances
        return Replayability(
            True,
            False,
            False,
            refit,
            False,
            () if refit else producer.unreconstructible,
            rerun_configuration=refit,
        )
    return Replayability(True, False, False, True, False, rerun_configuration=True)


def _exposure_ranking_replayability(result: Any) -> Replayability:
    """What an exposure-ranking run can redo: what every candidate's fit can redo.

    A ``keep_fits=False`` run keeps no fit, so it redoes nothing.  The composed facades do
    not gate on this record: each candidate's own facade applies its own replay gate.
    """
    if not result.keep_fits:
        return Replayability(False, False, False, False, False, ("candidate fits",))
    # ``fits`` rebuilds one candidate's fit at a time, and each is dropped once read.
    slots = [replayability(fit) for fit in result.fits.values()]
    flags = (
        "summarize_existing_artifacts",
        "retarget_cached_nuisances",
        "evaluate_stored_representer",
        "refit_nuisances",
        "evaluate_new_data",
        "rerun_configuration",
    )
    held = {flag: all(getattr(slot, flag) for slot in slots) for flag in flags}
    missing = tuple(dict.fromkeys(code for slot in slots for code in slot.unreconstructible))
    return Replayability(unreconstructible=missing, **held)


#: What each :class:`Replayability` slot lets an operation do, in the words a refusal uses.
_REPLAY_WORK: dict[str, str] = {
    "summarize_existing_artifacts": "summarizing the stored artifacts",
    "retarget_cached_nuisances": "retargeting the cached nuisances",
    "evaluate_stored_representer": "evaluating the stored representer",
    "refit_nuisances": "refitting the nuisance models",
    "rerun_configuration": "rerunning the fitted estimator configuration",
    "evaluate_new_data": "scoring new observations",
}


def _require_argument_mapping(arguments: Any) -> None:
    """Refuse a per-operation argument block that is not a mapping.

    Owned here rather than restated per caller: ``assess_result`` has to split the block
    across two facades before either can validate it, so it reaches the same wrong type
    first and must refuse it in the same words.
    """
    if arguments is not None and not isinstance(arguments, Mapping):
        raise TypeError("arguments must be a mapping from operation names to mappings")


def _accepts_arguments(facade: _CapabilityFacade, operation: str) -> bool:
    """Whether ``operation`` declares a parameter a caller could fill.

    Read from the routed callable rather than from a list of names, so an operation that
    gains or loses a parameter needs no second edit here.  The first parameter is the
    result or the facade itself, which no caller supplies.
    """
    function, _ = facade._routed_callable(operation)
    return len(inspect.signature(function).parameters) > 1


def _tilt_methods(item: AssessmentCapability, method: str) -> AssessmentCapability:
    """List ``ipsi`` on an IPSI fit only, and only ``ipsi`` there.

    An odds-tilt plan refits only by IPSI, so an IPSI fit names IPSI alone.  A fit by
    another method keeps its own family, which does not include IPSI.
    """
    if "ipsi" not in item.methods or item.result_family != "longitudinal":
        return item
    admitted = tuple(name for name in item.methods if (name == "ipsi") == (method == "ipsi"))
    return replace(item, methods=admitted)


def _method_gated(item: AssessmentCapability, method: str) -> AssessmentCapability:
    """Refuse a row the fitted method does not declare."""
    if (
        not item.available
        or method in item.methods
        or (method == "unknown" and item.execution == "summarize")
    ):
        return item
    text = (
        # An artifact records a method or it does not. Reading "the fitted method
        # 'unknown' does not support this operation" sent a reader to look up a method
        # named ``unknown``, when the cause is that the artifact names no method at all.
        "this artifact records no fitted method, so its support for this operation "
        "cannot be established"
        if method == "unknown"
        else f"the fitted method {method!r} does not support this operation"
    )
    return replace(
        item,
        available=False,
        status=AssessmentStatus.NOT_APPLICABLE,
        refusal=Refusal(RefusalReason.INVALID_DECLARATION, text),
    )


#: What a code means when nothing is missing from the artifact.  Most omissions are a
#: component the stored result does not carry, and the default sentence below says so.  An
#: unseeded or object-seeded learner is the exception: the template *is* retained, and what
#: it cannot do is come back from a clone with the same draws.  Saying "no longer carries"
#: there sends a reader to look for a field that nothing dropped.
_REPLAY_ARTIFACT_MISSING = "this stored result no longer carries the components it needs"
POINT_REPLAY_DECLARATION = "point_replay_function_declaration"
POINT_REPLAY_REFIT_CONFIGURATION = "point_replay_refit_configuration"
#: An effect curve that keeps no producing fit, or whose producing fit keeps no estimator.
CURVE_REPLAY_NO_FIT = "curve_replay_no_producing_fit"
CURVE_REPLAY_NO_ESTIMATOR = "curve_replay_no_producing_estimator"

#: The working call a replay refusal names, for the codes that have one.  A curve built by
#: :meth:`~cleverly.estimators.TMLEResult.effect_curve` or the EP learner keeps its producing
#: fit and estimator, and so does a saved one, so a refit of the curve restores both.
_REPLAY_ALTERNATIVES: dict[str, str] = {
    CURVE_REPLAY_NO_FIT: (
        "Fit the curve again with effect_curve() or the EP learner, which keep the producing "
        "fit and its estimator."
    ),
    CURVE_REPLAY_NO_ESTIMATOR: (
        "Fit the curve again with effect_curve() or the EP learner, which keep the producing "
        "fit and its estimator."
    ),
}


def _replay_omission_causes() -> dict[str, str]:
    """Return the per-code explanations that are not a missing component.

    Returns
    -------
    dict of str to str
        Stable omission code to the sentence a refusal uses for it.
    """
    from .longitudinal.estimator import (
        LONGITUDINAL_REPLAY_MSM_DECLARATION,
        LONGITUDINAL_REPLAY_RANDOM_STATE_NON_INTEGER,
        LONGITUDINAL_REPLAY_RANDOM_STATE_UNSEEDED,
        LONGITUDINAL_REPLAY_REGIMEN_DECLARATION,
    )

    return {
        POINT_REPLAY_DECLARATION: (
            "a stored regime or MSM function lacks an accepted known-function declaration; "
            "refit with the original functions declared known to restore recomputation"
        ),
        POINT_REPLAY_REFIT_CONFIGURATION: (
            "this result's estimator holds a configuration that refit() refuses before a "
            "learner, such as a stratified fold policy or an undeclared scale for a "
            "cross-fitted continuous outcome; the cached nuisances still retarget, and a new "
            "fit under a supported configuration restores refits"
        ),
        LONGITUDINAL_REPLAY_RANDOM_STATE_UNSEEDED: (
            "a retained learner template has a random_state of None that neither the fit's "
            "random_state nor an enclosing seeded SuperLearner reaches, so a clone of it "
            "cannot repeat this fit's draws; set the fit's random_state or the learner's own"
        ),
        LONGITUDINAL_REPLAY_RANDOM_STATE_NON_INTEGER: (
            "a retained learner template carries a random generator object rather than an "
            "integer seed, so a clone of it cannot repeat this fit's draws"
        ),
        LONGITUDINAL_REPLAY_REGIMEN_DECLARATION: (
            "a stored regimen rule lacks an accepted known-function declaration; refit the "
            "original regimen with rule_kind='known' to restore replay"
        ),
        LONGITUDINAL_REPLAY_MSM_DECLARATION: (
            "a stored MSM projection lacks proof that its design and weights were declared "
            "known; refit the original MSM with known functions to restore replay"
        ),
        CURVE_REPLAY_NO_FIT: (
            "this curve keeps no producing fit, so nothing can be read from it or refitted"
        ),
        CURVE_REPLAY_NO_ESTIMATOR: (
            "this curve's producing fit keeps no estimator, so nothing can be refitted"
        ),
    }


def _replay_gated(item: AssessmentCapability, replay: Replayability) -> AssessmentCapability:
    """Refuse a row whose declared replay slot this stored result cannot supply."""
    slot = item.requires_replay
    if not item.available or slot is None or getattr(replay, slot):
        return item
    return replace(
        item,
        available=False,
        status=AssessmentStatus.UNAVAILABLE,
        refusal=replay_refusal(slot, replay),
    )


def replay_refusal(slot: str, replay: Replayability) -> Refusal:
    """The record of a refusal for want of one :class:`Replayability` slot.

    The replay gate refuses a row with it, and an operation that checks the slot itself
    raises the same record, so the row and the call give one text.

    Parameters
    ----------
    slot : str
        The :class:`Replayability` field the operation needs.
    replay : Replayability
        What the stored result can redo.

    Returns
    -------
    Refusal
        An ``INVALID_DECLARATION`` record naming the work, the causes and the reported codes,
        with the working call when a code has one.
    """
    codes = list(replay.unreconstructible)
    explained = _replay_omission_causes()
    # One sentence per distinct cause, in the order the codes are reported, so a result
    # blocked for two reasons states both rather than the first one twice.
    causes = dict.fromkeys(explained.get(code, _REPLAY_ARTIFACT_MISSING) for code in codes)
    # No declared row pairs a false slot with an empty code list today, so this branch is
    # hardening.  Without it the sentence reads "is unavailable: . reported codes: []", which
    # a reader takes for a rendering defect rather than for the refusal it is.
    detail = (
        f"{'; '.join(causes)}. reported codes: {codes}"
        if causes
        else "this stored result reports no cause for it"
    )
    alternatives = dict.fromkeys(
        _REPLAY_ALTERNATIVES[code] for code in codes if code in _REPLAY_ALTERNATIVES
    )
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"{_REPLAY_WORK[slot]} is unavailable: {detail}",
        alternative=" ".join(alternatives) or None,
    )


def _argument_resolved(
    capability: AssessmentCapability,
    argument: str,
    requested: Any,
    refusal: Callable[[Any], Refusal | None],
    alternatives: Sequence[Any],
) -> AssessmentCapability:
    """Resolve a row whose call refuses some values of one argument and not others.

    ``refusal`` is the predicate the call raises from, read at one value of ``argument``,
    and ``None`` stands for the omitted argument.  The row follows the one rule that
    ``tipping_gamma(use_ci=True)`` follows.

    ======================================================= ===================================
    request                                                 row
    ======================================================= ===================================
    the argument is omitted, and the default runs           unchanged
    the argument is omitted, the default is refused, and    ``deferred`` on ``argument``, with
    a value in ``alternatives`` runs                        the call's sentence
    the argument is omitted, and no value runs              ``unavailable``, with the
                                                            default's sentence
    the argument has a value the call refuses               ``unavailable``, with the call's
                                                            sentence
    ======================================================= ===================================

    A deferral lifts once the caller names the argument, because each request resolves
    the row afresh.

    Parameters
    ----------
    capability : AssessmentCapability
        The row after every gate no argument can lift.
    argument : str
        The name of the argument the rule resolves.
    requested : Any
        The value the request supplies, or ``None`` when it omits the argument.
    refusal : callable
        The call's predicate at one value of ``argument``: the exact refusal record, or
        ``None`` when that value runs.
    alternatives : sequence
        The values that could lift a deferral of the omitted argument.

    Returns
    -------
    AssessmentCapability
        The row this request reads.
    """
    declared = refusal(requested)
    if declared is None:
        return capability
    if requested is None and any(refusal(value) is None for value in alternatives):
        return replace(
            capability,
            available=False,
            status=AssessmentStatus.DEFERRED,
            refusal=declared,
            requires_arguments=(*capability.requires_arguments, argument),
        )
    return replace(
        capability, available=False, status=AssessmentStatus.UNAVAILABLE, refusal=declared
    )


#: The estimand default that a fit reporting no bare ``"ate"`` leaves ambiguous.
_AMBIGUOUS_ESTIMAND = "ate"


def _defaults_to_ambiguous_estimand(function: Callable[..., Any]) -> bool:
    """Whether calling ``function`` without an estimand asks for the bare ``"ate"``.

    Read from the signature rather than from a list of operation names, so the next
    operation that ships this default is gated the day it is written.  It is a different
    question from :attr:`SensitivityRoute.needs_estimand`, which says *where* the estimand
    goes: ``benchmark`` takes ``covariates`` positionally and ``estimand="ate"`` by
    keyword, so the positional flag is ``False`` while the default is as ambiguous as any
    other.  Gating on that flag left ``benchmark`` reporting ``unavailable`` beside six
    rows that reported ``deferred`` for the identical missing choice.

    Parameters
    ----------
    function : callable
        The routed implementation an operation dispatches to.

    Returns
    -------
    bool
        True when the target declares an ``estimand`` parameter defaulting to ``"ate"``.
    """
    parameter = inspect.signature(function).parameters.get("estimand")
    return parameter is not None and parameter.default == _AMBIGUOUS_ESTIMAND


def _default_estimand_candidates(result: Any, eligible: Container[str]) -> tuple[str, ...]:
    """Reported parameters an operation defaulting to ``"ate"`` is left to choose between.

    Eight operations across the two facades answer for one parameter and default to
    ``"ate"``: the five omitted-variable analyses, ``simulated_confounding`` and ``refute``
    declare it, and ``tipping_gamma`` declares ``estimand=None`` and resolves it by this
    rule inside the call.  A fit that reports a bare ``"ate"`` settles
    the choice, and this returns nothing.  A fit that reports none has to be asked which
    one, and the answer separates three cases a combined report has to tell apart:

    ============ =============================================================
    length       what the caller is owed
    ============ =============================================================
    ``0``        nothing the operation applies to, so no argument makes it run
    ``1``        one facade fills this name in, another defers on it
    ``2`` upward the ambiguity only the caller can settle, which is a deferral
    ============ =============================================================

    Length one is therefore not one answer.  ``_CapabilityFacade._substitutes_estimand``
    says which facade this fit is asking, because a facade that supplies nothing leaves
    the operation to run on its ambiguous default and refuse.

    The length-zero and the length-two answers are the two the report used to give one
    status.  A multi-arm fit reports ``ate[high vs low]`` and ``ate[medium vs low]``, and
    the bound refuses the bare default with "estimand 'ate' was not requested in this
    fit", which is also what an incremental fit hears when the bound applies to nothing it
    reports.  The first is a choice; the second is a missing derivation.

    Parameters
    ----------
    result : Any
        Fitted result whose reported parameters settle the choice.
    eligible : container of str
        Names the operation can answer for. Reported parameters outside it are not
        choices, so they are not counted towards the ambiguity.

    Returns
    -------
    tuple of str
        The eligible reported names, in the order the fit reports them.
    """
    if "ate" in result.estimates:
        return ()
    return tuple(name for name in result.estimates if name in eligible)


class _CapabilityFacade:
    """Lookup, refusal, and combined-report machinery shared by both public facades.

    The two facades answer different questions from different declarations, but the way
    they *route* a question is one algorithm: find the operation's row, refuse by that row
    when it is unavailable, and in a combined report skip what the caller has not paid for.
    Written twice, it drifted five ways -- the availability and cost checks in opposite
    orders, two spellings of the cost gate, one refusal that re-derived a reason the record
    already carried, different caught-exception sets, and one side that discarded what its
    operations returned and so could only ever report ``passed``.  Subclasses supply
    :attr:`_declared` and the two labels below; everything else is settled here.

    A subclass declares what its operations *are*.  It does not decide whether this stored
    result can run them: the method gate and the replay gate live here and run over every
    row.  Both were once written per facade, and ``refute`` reached the shipped surface
    claiming ``available=True`` on a result with no estimator because the diagnostics side
    patched one row by name and forgot the other.
    """

    #: What an operation of this kind is called in a refusal: ``diagnostic 'refute' is ...``.
    _kind: str
    #: The attribute a caller reaches it through, for the ``next_steps`` of a skipped row.
    _attribute: str
    #: Whether this facade supplies the sole eligible estimand on the caller's behalf.
    #: It settles what one candidate means. A facade that substitutes runs the row under
    #: that name and defers only at two, and a facade that substitutes nothing has to
    #: defer at one: nothing else fills the gap, so the operation would be invoked on its
    #: ambiguous default and refuse. ``refute`` did exactly that and reported
    #: ``unavailable`` on a fit where naming its one reported alias runs it.
    _substitutes_estimand: bool = False

    def __init__(self, result: Any) -> None:
        self._result = result

    def __getstate__(self) -> dict[str, Any]:
        """Persist the facade without the verdicts it memoized.

        A result carries its facades in ``__dict__``, and ``save`` pickles the whole result,
        so every :func:`~functools.cached_property` on a facade the caller has touched is
        written into the artifact.  Those memos are derived state: ``_declared``,
        ``_capability_map`` and ``_evalue_selections`` all restate what this version of the
        package concludes from the stored artifacts, so derived state is not persisted.

        Dropping every memo rather than the three by name, because the next one added is
        stale in an artifact the moment it is written, and recomputing costs one pass over
        the declarations.

        Returns
        -------
        dict of str to Any
            The instance state, without the entries a ``cached_property`` owns.
        """
        return without_memos(type(self), self.__dict__)

    @property
    def _declared(self) -> tuple[AssessmentCapability, ...]:
        raise NotImplementedError  # pragma: no cover - subclasses declare their own

    @property
    def capabilities(self) -> tuple[AssessmentCapability, ...]:
        """Return declared operations, gated by the fitted method and by replayability."""
        return tuple(self._capability_map.values())

    def _repr_html_(self) -> str:
        from ._assessment_summary import facade_summary

        return facade_summary(self._attribute, self.capabilities).as_html()

    def __repr__(self) -> str:
        from ._assessment_summary import facade_repr

        return facade_repr(type(self).__name__, self.capabilities)

    @cached_property
    def _gated_map(self) -> dict[str, AssessmentCapability]:
        """Every declared row after the method gate and the replay gate, before any request.

        The two gates that no argument can lift.  :meth:`_request_gated` resolves a request
        on top of this map, so a row that an argument can lift is never stored lifted or
        refused: the replay gate still sees it, and each request resolves it afresh.
        """
        method = _method(self._result)
        replay = replayability(self._result)
        return {
            item.operation: _replay_gated(
                _method_gated(_tilt_methods(item, method), method), replay
            )
            for item in self._declared
        }

    @cached_property
    def _capability_map(self) -> dict[str, AssessmentCapability]:
        """Every row resolved for the bare request, which supplies no argument.

        The estimand gate and the request gate both apply, as they do to any request.
        """
        return {operation: self._resolved(row, {}) for operation, row in self._gated_map.items()}

    def _lookup(
        self, rows: Mapping[str, AssessmentCapability], operation: str
    ) -> AssessmentCapability:
        """One row of ``rows``, refused by name when the facade declares none."""
        try:
            return rows[operation]
        except KeyError:
            raise KeyError(f"unknown {self._kind} {operation!r}") from None

    def _gated(self, operation: str) -> AssessmentCapability:
        """One row of :attr:`_gated_map`, refused by name when the facade declares none."""
        return self._lookup(self._gated_map, operation)

    #: The request gate of each operation whose call refuses some argument values and not
    #: others, as the name of the method that resolves it.  The method is looked up by name
    #: at each request, so a test that replaces it on the class replaces the gate.
    _request_gates: ClassVar[Mapping[str, str]] = {}

    def _request_gated(
        self, capability: AssessmentCapability, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        """Resolve a row for the arguments of one request.

        A row whose call refuses some argument values and not others is resolved here, from
        the predicate that the call raises from, by the method that :attr:`_request_gates`
        names for the operation.  The bare request, a combined report's request and a
        direct call each pass their own arguments, so each reads the answer the call gives.
        A row with no gate is returned unchanged.  So is a row that a gate no argument
        lifts has already refused.

        Parameters
        ----------
        capability : AssessmentCapability
            The row after the method gate and the replay gate.
        arguments : mapping of str to Any
            Arguments the caller supplied for this operation.

        Returns
        -------
        AssessmentCapability
            The row this request reads.
        """
        gate = self._request_gates.get(capability.operation)
        if gate is None or not capability.available:
            return capability
        resolved: AssessmentCapability = getattr(self, gate)(capability, arguments)
        return resolved

    def _resolved(
        self, capability: AssessmentCapability, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        """The estimand gate and then the request gate, applied to one gated row.

        The estimand gate runs first, so a request that names no estimand defers on the
        estimand before any other argument is read.
        """
        return self._request_gated(self._estimand_gated(capability, arguments), arguments)

    def capability(self, operation: str) -> AssessmentCapability:
        """Return the row of one operation, resolved for a request that supplies no argument.

        The row passes the method gate, the replay gate, the estimand gate and the request
        gate.  So an operation whose ``estimand`` default this fit leaves ambiguous reads
        ``deferred`` on ``estimand``, and a call that names no estimand refuses.  A direct
        call that names one resolves its own request and does not read this row.

        Parameters
        ----------
        operation : str
            A declared operation of this facade.

        Returns
        -------
        AssessmentCapability
            The row of the bare request.

        Raises
        ------
        KeyError
            If this facade declares no such operation.
        """
        return self._lookup(self._capability_map, operation)

    def _argument_default(self, operation: str, argument: str) -> Any:
        """The value a call of ``operation`` that omits ``argument`` runs with.

        Read from the routed signature, after the substitution this facade makes, so a
        request gate resolves an omitted argument exactly as the call does.
        """
        bound = self._bind_arguments(operation, {}, partial=True)
        bound.apply_defaults()
        return bound.arguments[argument]

    def _require(
        self,
        operation: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        called_as: str | None = None,
    ) -> AssessmentCapability:
        """Refuse a direct call by the row its request resolves to.

        A call whose row an argument can lift or refuse passes its own arguments, so a
        request the bare row defers still runs once the caller names the argument.
        ``arguments=None`` stands for a call that supplies none, which is what an
        operation whose row no argument changes needs.

        The estimand gate applies only on a facade that fills in no estimand.  There a call
        that names none runs on the bare ``"ate"`` default, which a fit reporting only
        other names refuses with a sentence that names none of them, so the call raises the
        row's deferral instead: the sentence :meth:`capability` gives, naming the estimands
        to choose from.  The sensitivity facade substitutes a sole eligible estimand, and
        its analyses refuse an ambiguous default in sentences that name every candidate,
        so the gate is left to them.  A call that names an estimand passes the gate
        unchanged on either facade.

        ``called_as`` names the method the caller used when it previews ``operation``
        rather than running it, as :meth:`planned_refits` previews ``refute``, so the
        message names both.
        """
        supplied = arguments or {}
        gated = self._gated(operation)
        if not self._substitutes_estimand:
            gated = self._estimand_gated(gated, supplied)
        item = self._request_gated(gated, supplied)
        if not item.available:
            # ``reason`` first, and ``interpretation`` only as a fallback: the record knows
            # why *this* operation is refused, and re-deriving one from the result family
            # gave an E-value on a longitudinal fit a rationale about pseudo-outcome
            # recursion, which is a true sentence about a different operation.
            # The raise carries the row's own record, so the code and the alternative the
            # row declares are the ones the caller sees.
            declared = item.refusal
            if declared is None:
                declared = Refusal(RefusalReason.INVALID_DECLARATION, item.interpretation)
            subject = (
                f"{self._kind} {operation!r} is"
                if called_as is None
                else f"{self._kind} {called_as!r} previews {operation!r}, which is"
            )
            raise CapabilityError.from_refusal(
                replace(
                    declared,
                    condition=f"{subject} {item.status.value}: {declared.condition}",
                )
            )
        return item

    def _require_call(
        self, operation: str, args: tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> None:
        """Raise the refusal a direct call of ``operation`` with these arguments meets first.

        A diagnostic call refuses by the row its request resolves to.  The sensitivity
        facade lets an explicit estimand past the rows that cannot read it, and overrides
        this method with that rule, which its own calls apply.
        """
        self._require(operation, kwargs)

    def _estimand_candidates(self, operation: str) -> tuple[str, ...]:
        """Reported parameters this operation is left to choose between, or ``()``.

        The one place either facade decides whether a fit leaves an operation's estimand
        ambiguous.  :meth:`_estimand_gated` reads it to defer the row, and
        :meth:`SensitivityFacade._with_default_parameter` reads it to substitute the sole
        eligible name.  Written twice, the two disagreed: the substitution declined to
        guess between two contrasts and the row still advertised itself as runnable, so a
        combined report invoked the operation and published the refusal as ``unavailable``
        with a next step that named no argument.

        An operation that takes no ``estimand``, or whose default this fit settles,
        returns ``()`` and is never gated.  :func:`_default_estimand_candidates` states
        what each length means.

        Parameters
        ----------
        operation : str
            Declared operation on this facade.

        Returns
        -------
        tuple of str
            Eligible reported names, empty for an operation that faces no choice.
        """
        return ()

    def _estimand_gated(
        self, capability: AssessmentCapability, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        """Defer a row whose ``estimand`` default this fit leaves ambiguous.

        The deferral is resolved per request, exactly as the E-value's is.  A caller who
        names a supported estimand gets the row back untouched and the operation runs, so
        the row cannot stay deferred once the argument that lifts it is supplied. That
        matters because :meth:`_skipped` defers unconditionally on the status.

        Only the ambiguity moves.  An operation the fit refuses outright keeps its own
        ``unavailable`` answer, because no argument makes a missing derivation, a missing
        replay artifact or an unsupported contrast run.

        Parameters
        ----------
        capability : AssessmentCapability
            The declared row, already gated by method and by replayability.
        arguments : mapping of str to Any
            Arguments the caller supplied for this operation.

        Returns
        -------
        AssessmentCapability
            The row, deferred on the estimand when this request leaves it ambiguous.
        """
        if not capability.available:
            # An availability refusal outranks a choice: the caller cannot name their way
            # past a derivation this family does not have.
            return capability
        if "estimand" in capability.requires_arguments:
            # ``simulated_confounding`` already declares the argument, so the
            # missing-argument gate reports it and names ``grid`` beside it.
            return capability
        if arguments.get("estimand") is not None:
            # Read the value, not the key. ``estimand=None`` is the documented public
            # default, so that spelling has to defer exactly as the bare request does.
            return capability
        candidates = self._estimand_candidates(capability.operation)
        if len(candidates) < (2 if self._substitutes_estimand else 1):
            # One candidate is a deferral or a substitution, and which one it is belongs
            # to the facade rather than to the count. See ``_substitutes_estimand``.
            return capability
        return replace(
            capability,
            available=False,
            status=AssessmentStatus.DEFERRED,
            refusal=Refusal(
                RefusalReason.INVALID_DECLARATION,
                f"{capability.operation} answers for one estimand; choose an explicit "
                f"estimand from {list(candidates)}",
            ),
            requires_arguments=(*capability.requires_arguments, "estimand"),
        )

    def _capability_for_arguments(
        self, operation: str, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        """Resolve request-specific availability and cost before aggregate execution."""
        return self._resolved(self._gated(operation), arguments)

    def _skipped(
        self,
        capability: AssessmentCapability,
        arguments: Mapping[str, Any],
        *,
        include_refits: bool,
        include_retargets: bool,
    ) -> AssessmentItem | None:
        """The row a combined report owes an operation, or ``None`` to run it.

        A deferred row first, then availability, then the missing argument, and the cost
        last. Every gate above the cost gate refuses for a reason no flag can pay off, and a
        report that named the cost first sent the caller to ``include_refits=True`` and
        then, on the very next call, to the argument it never mentioned. A refusal has to
        name the first thing that is wrong.

        Each gate decides the sentence alone, and this method attaches the request once on
        the way out. Two of the three branches used to copy ``arguments`` themselves and
        the third dropped them, so a combined report published two omissions that named the
        caller's request and one that did not.

        The availability branch tells two refusals apart by the gated row, which no argument
        changes.  A row refused fit-wide equals its gated row and describes no invocation,
        so it carries no arguments to replay.  A row that this request refuses, such as
        ``truncation_curve(mechanism=False)`` on an incremental fit, differs from its gated
        row.  It carries the invocation the request describes, with the signature defaults
        bound, as an item whose call refused after it was invoked does.  Its sentence names
        the refused value, so it needs no next step of its own.

        Parameters
        ----------
        capability : AssessmentCapability
            The row resolved for this request, not the bare declaration.
        arguments : mapping of str to Any
            Arguments the caller supplied for this operation.
        include_refits : bool
            Whether the caller paid for operations that refit nuisance models.
        include_retargets : bool
            Whether the caller paid for moderate retargets.

        Returns
        -------
        AssessmentItem or None
            The omission to report, or ``None`` when the operation may run.
        """
        item: AssessmentItem | None
        missing = tuple(name for name in capability.requires_arguments if name not in arguments)
        if capability.status is AssessmentStatus.DEFERRED and capability.requires_arguments:
            # A deferred row is refused by this request, not by the fit: the operation runs
            # once the caller names the argument the row declares.  Routed by status rather
            # than by key membership, because the E-value defers on the *value* -- an
            # explicit ``estimand=None`` is the documented public default and stays
            # ambiguous.  Testing membership alone let that spelling past both gates, into
            # the invocation, and out through the generic refusal handler as ``unavailable``
            # with no argument to act on, while the bare call reported ``deferred``.
            item = _missing_argument_item(
                capability,
                self._attribute,
                capability.requires_arguments,
                reason=capability.reason,
                refusal=capability.refusal,
            )
        elif not capability.available:
            item = _item_from_capability(capability)
            if capability == self._gated(capability.operation):
                # Refused fit-wide, before any request was considered: the operation did
                # not run, and no argument makes it run. Stamping the caller's request onto
                # it, seed included, would report "no longitudinal benchmarking derivation
                # is registered" beside a ``random_state`` that nothing ever drew from.
                return item
            return replace(
                item, arguments=self._invocation_arguments(capability.operation, arguments)
            )
        elif missing:
            item = _missing_argument_item(capability, self._attribute, missing)
        else:
            item = _cost_refusal(capability, self._attribute, include_refits, include_retargets)
        if item is None:
            return item
        return replace(item, arguments=dict(arguments))

    def _invocation_arguments(self, operation: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """The invocation a request describes, with the signature defaults bound.

        A partial binding, because a request that a row refuses need not name every
        required argument: the bare ``benchmark`` request of a fit with one covariate names
        none.
        """
        return _bound_arguments(self._bind_arguments(operation, arguments, partial=True))

    # Only a fresh diagnostics facade for a single point assessment can defer this row.
    _defer_nuisance = False

    def _deferred_nuisance(self, capability: AssessmentCapability) -> AssessmentItem | None:
        if not (
            self._defer_nuisance
            and capability.available
            and capability.operation == "nuisance_models"
        ):
            return None
        step = "Run result.assess() for the full checks."
        return AssessmentItem(
            capability.operation,
            AssessmentStatus.DEFERRED,
            "Nuisance checks deferred, including model performance, split diagnostics, "
            f"calibration slopes and inverse-weight calibration. {step}",
            next_steps=(step,),
        )

    def _run_all(
        self,
        *,
        include_refits: bool,
        include_retargets: bool,
        supplied: Mapping[str, Mapping[str, Any]],
        random_state: int | None,
    ) -> DiagnosticReport:
        """Execute the combined report from arguments :meth:`_validated_arguments` cleared.

        Validation is the caller's job because binding every supplied operation's signature
        is not free, and the battery reaches this method through ``assess_result``, which
        has already had to validate both facades to fail before either one runs.  Doing it
        again here bound each signature a second and a third time per ``assess()`` call.
        """

        def compute() -> DiagnosticReport:
            return self._compose_report(
                include_refits=include_refits,
                include_retargets=include_retargets,
                supplied=supplied,
                random_state=random_state,
            )

        if self._defer_nuisance:
            return compute()
        return _cached(
            self._result,
            f"{self._attribute}.run_all",
            (),
            {
                "include_refits": include_refits,
                "include_retargets": include_retargets,
                "arguments": {
                    operation: _cache_arguments(operation, dict(values))
                    for operation, values in supplied.items()
                },
                "random_state": random_state,
            },
            compute,
        )

    def _compose_report(
        self,
        *,
        include_refits: bool,
        include_retargets: bool,
        supplied: Mapping[str, Mapping[str, Any]],
        random_state: int | None,
    ) -> DiagnosticReport:
        """Run every declared operation once, in declared order, into one combined report.

        :meth:`_run_all` caches what this returns.  The exposure-ranking composer overrides
        it to visit its candidates one at a time.
        """
        items = []
        for declared in self.capabilities:
            operation_arguments = dict(supplied.get(declared.operation, {}))
            capability = self._capability_for_arguments(declared.operation, operation_arguments)
            if capability.accepts_random_state and random_state is not None:
                # Before the gates, not after them. The seed is part of the request for
                # every row that accepts one, and injecting it inside the invocation
                # branch left a deferred ``refute`` row reporting ``arguments == {}``
                # after ``run_all(random_state=7)``. That row is not deterministic, so a
                # caller replaying it from ``item.arguments`` reproduced a different
                # draw from the one the report would have taken.
                operation_arguments["random_state"] = random_state
            skipped = self._deferred_nuisance(capability) or self._skipped(
                capability,
                operation_arguments,
                include_refits=include_refits,
                include_retargets=include_retargets,
            )
            if skipped is not None:
                items.append(skipped)
                continue
            try:
                token = _RETAIN_PACKED.set(True)
                try:
                    report = getattr(self, capability.operation)(**operation_arguments)
                finally:
                    _RETAIN_PACKED.reset(token)
                # The row keeps the curve's frame, as the cache does.
                if isinstance(report, TruncationCurve):
                    report = report.to_frame()
            except CapabilityError as error:
                # A capability refusal is an expected result of asking a broad battery to
                # inspect one fitted object.  Keep it visible as an omission and continue to
                # later rows.  Catch only the refusal type: ``KeyError`` and ``TypeError``
                # are structural defects, and turning either into a scientific-sounding
                # report row would hide an implementation error.
                items.append(self._declined(capability.operation, operation_arguments, error))
            else:
                effective = self._effective_arguments(
                    capability.operation, operation_arguments, report
                )
                interpreted = _interpreted(
                    capability.operation, report, self._result, operation_arguments
                )
                items.append(
                    replace(
                        interpreted,
                        _report=_pack_cached(report, _result_backend(self._result)),
                        arguments=effective,
                    )
                )
        return DiagnosticReport(
            tuple(items),
            include_refits=include_refits,
            include_retargets=include_retargets,
            backend=_result_backend(self._result),
            surface=self._attribute,
        )

    def _declined(
        self, operation: str, arguments: Mapping[str, Any], error: CapabilityError
    ) -> AssessmentItem:
        """The combined-report row of an operation whose call refused this request."""
        return AssessmentItem(
            operation,
            AssessmentStatus.UNAVAILABLE,
            f"the operation declined this request: {error}",
            (f"call result.{self._attribute}.{operation}() directly for the refusal in full",),
            arguments=self._effective_arguments(operation, arguments, None),
            refusal=error.refusal,
        )

    def _validated_arguments(
        self,
        arguments: Mapping[str, Mapping[str, Any]] | None,
        random_state: int | None,
    ) -> dict[str, dict[str, Any]]:
        _require_argument_mapping(arguments)
        if arguments is None:
            return {}
        declared = {row.operation for row in self.capabilities}
        unknown = sorted(set(arguments) - declared)
        if unknown:
            raise KeyError(f"unknown {self._kind} operation(s): {unknown}")
        validated: dict[str, dict[str, Any]] = {}
        for operation, values in arguments.items():
            if not isinstance(values, Mapping):
                raise TypeError(f"arguments[{operation!r}] must be a mapping")
            _, kwargs = _single_pass((), values)
            capability = self.capability(operation)
            if random_state is not None and "random_state" in kwargs:
                raise ValueError(
                    f"random_state was supplied both to run_all and arguments[{operation!r}]"
                )
            if "random_state" in kwargs and not capability.accepts_random_state:
                raise TypeError(f"{operation!r} does not accept random_state")
            bound = self._bind_arguments(
                operation, kwargs, partial=True, resolve=capability.available
            )
            if operation == "refute":
                _validate_refute_arguments(bound)
            elif operation == "benchmark":
                _validate_benchmark_arguments(self._result, bound)
            validated[operation] = kwargs
        return validated

    def _routed_callable(self, operation: str) -> tuple[Callable[..., Any], bool]:
        if self._attribute == "sensitivity":
            route = SENSITIVITY_ROUTES[operation]
            module = importlib.import_module(f".sensitivity.{route.module}", __package__)
            return getattr(module, route.function), True
        if operation == "refute":
            from .validation.refute import refute

            return refute, True
        if operation == "learners":
            from .validation._learner_assessment import learner_assessment

            return learner_assessment, True
        return getattr(type(self), operation), False

    def _with_default_parameter(
        self, operation: str, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Resolve a sensitivity parameter in the subclass that owns those routes."""
        raise NotImplementedError  # pragma: no cover - diagnostics never need this route

    def _bind_arguments(
        self,
        operation: str,
        kwargs: Mapping[str, Any],
        *,
        partial: bool,
        args: tuple[Any, ...] = (),
        resolve: bool = True,
    ) -> inspect.BoundArguments:
        function, result_first = self._routed_callable(operation)
        if resolve and self._attribute == "sensitivity":
            # Every routed operation, not the positional ones alone: the substitution
            # decides for itself whether this target takes an estimand and where it goes.
            args, kwargs = self._with_default_parameter(operation, args, dict(kwargs))
        first = self._result if result_first else self
        signature = inspect.signature(function)
        binder = signature.bind_partial if partial else signature.bind
        return binder(first, *args, **kwargs)

    def _effective_arguments(
        self,
        operation: str,
        kwargs: Mapping[str, Any],
        report: Any,
        *,
        args: tuple[Any, ...] = (),
    ) -> dict[str, Any]:
        bound = self._bind_arguments(operation, kwargs, partial=False, args=args)
        effective = _cache_arguments(operation, _bound_arguments(bound, report))
        if operation == "evalue" and effective.get("estimand") is None:
            # Explicit OR requests choose the approximation; keep None replayable there.
            source = getattr(report, "source_estimand", None)
            if source is not None:
                from .sensitivity.evalue import _DERIVED_RR

                selection = self._evalue_selection(None)
                if (
                    selection.branch != _DERIVED_RR
                    or _arm_source_target(self._result, source) != "or"
                ):
                    effective["estimand"] = source
        return effective

    def _evalue_selection(self, estimand: str | None) -> Any:
        raise NotImplementedError

    def _invoke(self, operation: str, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        function, _ = self._routed_callable(operation)
        bound = self._bind_arguments(operation, kwargs, partial=False, args=args)
        effective = _cache_arguments(operation, _bound_arguments(bound))

        def compute() -> Any:
            return function(*bound.args, **bound.kwargs)

        if operation == "evalue":
            from .sensitivity.evalue import _evalue_from_selection

            selection = self._evalue_selection(effective["estimand"])

            def compute() -> Any:
                return _evalue_from_selection(self._result, selection)

        name = f"{self._attribute}.{operation}"
        report = _cached(self._result, name, (), effective, compute)
        resolved = _cache_arguments(operation, _bound_arguments(bound, report))
        try:
            aliased = _normalize(resolved) != _normalize(effective)
        except NoExactKey:
            # A request with no exact key filed nothing, so it has nothing to alias (X178-F1).
            aliased = False
        if aliased:
            # The alias is pinned when the answer it repeats is kept and pinned. An answer the
            # budget did not keep leaves an evictable alias, which the budget drops as well.
            # The alias files the stored answer itself, not the caller's copy, so the two
            # keys share one object.
            cache = self._result.assessment_cache
            primary = _cache_key(name, (), effective)
            _file(
                cache,
                _cache_key(name, (), resolved),
                cache[primary]
                if primary in cache
                else _pack_cached(report, _result_backend(self._result)),
                evictable=primary not in cache or _is_evictable(cache, primary),
            )
        return report


#: Keywords that change where an operation keeps its work, or what it reports while it runs,
#: and never its answer. The cache key and the alias filing leave them out, so a call with them
#: and one without share one answer (X106 G3).
_UNKEYED_ARGUMENTS: Final[dict[str, tuple[str, ...]]] = {"refute": ("checkpoint", "progress")}


def _cache_arguments(operation: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """``arguments`` without the keywords that never change ``operation``'s answer."""
    for name in _UNKEYED_ARGUMENTS.get(operation, ()):
        arguments.pop(name, None)
    return arguments


def _arm_source_target(result: Any, source: str) -> str:
    from .sensitivity._parameters import arm_parameter_keys

    return str(arm_parameter_keys(result)[source].estimand)


def _bound_arguments(bound: inspect.BoundArguments, report: Any = None) -> dict[str, Any]:
    """Canonicalize one public invocation for execution, caching, and replay."""
    bound.apply_defaults()
    effective = dict(bound.arguments)
    effective.pop(next(iter(bound.signature.parameters)), None)
    for name, parameter in bound.signature.parameters.items():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            effective.update(effective.pop(name, {}))
    if effective.get("random_state") is None:
        resolved = getattr(report, "random_state", getattr(report, "root_seed", None))
        if resolved is not None:
            effective["random_state"] = resolved
    # ``omitted_variable_bounds`` resolves an omitted strength to 0.03 itself, because a
    # ``benchmark=`` must be told apart from an explicit strength. Record what it ran, except
    # beside a benchmark, where a replay passing both strengths would conflict with it.
    if effective.get("benchmark") is None:
        for name in ("cf_y", "cf_d"):
            if name in effective and effective[name] is None:
                resolved = getattr(report, name, None)
                if resolved is not None:
                    effective[name] = resolved
    return effective


def _single_pass(
    args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Read each one-shot iterator argument once, into a tuple.

    A facade checks an argument before it calls the operation, a combined report records
    it for replay, and the assessment cache keys the answer by it.  A generator is empty
    after its first read, so the call then ran on no names and the report recorded an
    exhausted iterator.  Its ``repr`` names a memory address that CPython reuses, so a
    cache key built from it could return the answer of another generator.  Every other
    value passes through unchanged.
    """

    def once(value: Any) -> Any:
        return tuple(value) if isinstance(value, Iterator) else value

    return tuple(once(value) for value in args), {
        name: once(value) for name, value in kwargs.items()
    }


def _validate_refute_arguments(bound: inspect.BoundArguments) -> None:
    """Check a bound refutation request before a facade starts any operation."""
    from .validation.refute import (
        _validated_checkpoint,
        _validated_random_state,
        _validated_tests,
    )

    bound.apply_defaults()
    _validated_checkpoint(bound.arguments["checkpoint"], bound.arguments["progress"])
    _validated_random_state(bound.arguments["random_state"])
    _validated_tests(
        bound.arguments["tests"],
        bound.arguments["n_replicates"],
        bound.arguments["negative_control_outcome"],
        bound.arguments["placebo_mode"],
        bound.arguments["negative_control_kind"],
        bound.arguments["negative_control_floor"],
        bound.arguments["future_treatment_control"],
        bound.arguments["future_treatment_node"],
        bound.arguments["sample_limit"],
        bound.arguments["sampling"],
    )


def _validate_benchmark_arguments(result: Any, bound: inspect.BoundArguments) -> None:
    """Check benchmark names before a combined report can skip or refit an operation."""
    if _family(result) == "point" and "covariates" in bound.arguments:
        from .sensitivity.omitted_variable import _benchmark_names

        _benchmark_names(result, bound.arguments["covariates"])


def _missing_argument_item(
    capability: AssessmentCapability,
    attribute: str,
    missing: tuple[str, ...],
    *,
    reason: str | None = None,
    refusal: Refusal | None = None,
) -> AssessmentItem:
    """The skip a combined report owes an operation whose argument it cannot choose.

    A combined report cannot run an operation until every required argument is present.
    Choosing a value here -- which covariates to benchmark against -- would be a scientific
    choice made silently on the caller's behalf.

    A row may declare more than one argument, so the sentence has to agree in number.
    ``", ".join`` alone rendered "an explicit grid, estimand argument", which reads as one
    argument named "grid, estimand".

    ``reason`` is the sentence *this* deferral prints, and the gate passes it in rather than
    this builder reading ``capability.reason``, which means something else: the explanation
    a refused row owes its caller.  The two coincide on the one row that carries both, and
    the printed sentence must not depend on that coincidence.  ``None`` keeps the generic
    sentence, which is what a row with a declared but unsupplied argument -- ``benchmark``
    without ``covariates`` -- has to say.
    """
    needed = missing[0] if len(missing) == 1 else f"{', '.join(missing[:-1])} and {missing[-1]}"
    phrase = (
        f"an explicit {needed} argument" if len(missing) == 1 else f"explicit {needed} arguments"
    )
    return AssessmentItem(
        capability.operation,
        AssessmentStatus.DEFERRED,
        reason or f"needs {phrase}, which a combined report has no basis to choose",
        (f"call result.{attribute}.{capability.operation}() directly with {needed}",),
        refusal=refusal,
    )


def _cost_refusal(
    capability: AssessmentCapability,
    attribute: str,
    include_refits: bool,
    include_retargets: bool,
) -> AssessmentItem | None:
    """The skip a combined report owes an operation the caller has not paid for.

    Two flags rather than one because the two costs are disjoint: refutation and
    benchmarking refit nuisances without retargeting, and the missingness tilt retargets
    cached nuisances without refitting any.  One flag made whichever class it did not name
    run silently under the other's permission.

    The class is read off the row rather than off the operation name, because the same
    operation is in different classes on different fits.  A point-treatment
    ``truncation_curve`` retargets the cached nuisances.  A guarded DR-TMLE fit resolves it
    into the ``refit`` class, its targeting alternation refitting the reduced regressions at
    every bound, and a longitudinal fit resolves it there too, repeating the complete
    backward recursion per bound.  See :func:`assessment_capabilities`.
    """
    allowed = {
        "summarize": True,
        "refit": include_refits,
        "retarget": include_retargets or capability.cost == "cheap",
    }
    if allowed[capability.execution]:
        return None
    work = "refits the models" if capability.execution == "refit" else "retargets the fit"
    flag = "include_refits" if capability.execution == "refit" else "include_retargets"
    return AssessmentItem(
        capability.operation,
        AssessmentStatus.DEFERRED,
        f"not run by default because it {work}; pass {flag}=True",
        (f"call result.{attribute}.{capability.operation}() directly, or pass {flag}=True",),
    )


class DiagnosticsFacade(_CapabilityFacade):
    """Access diagnostics supported by a fitted causal result.

    Parameters
    ----------
    result : TMLEResult or LongitudinalResult
        Fitted point-treatment or longitudinal result.

    See Also
    --------
    SensitivityFacade : The analyses that ask what would overturn the estimate.
    cleverly.AssessmentCapability : One row of :attr:`capabilities`.
    cleverly.DiagnosticReport : What :meth:`run_all` returns.

    Notes
    -----
    Access this facade through ``result.diagnostics``. Inspect
    :attr:`capabilities` before optional or potentially expensive operations.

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
    >>> support = result.diagnostics.support()
    >>> support.n
    200
    """

    _kind = "diagnostic"
    _attribute = "diagnostics"

    @cached_property
    def _declared(self) -> tuple[AssessmentCapability, ...]:
        return assessment_capabilities(self._result)

    #: ``truncation_curve`` resolves ``mechanism`` and ``refute`` resolves ``tests``.
    _request_gates: ClassVar[Mapping[str, str]] = {
        "truncation_curve": "_truncation_gated",
        "refute": "_refute_gated",
    }

    def _truncation_gated(
        self, capability: AssessmentCapability, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        """Resolve the point-treatment ``truncation_curve`` row from the call's predicate.

        :func:`~cleverly.sensitivity.positivity.truncation_refusal` is what the call raises
        from, and :func:`_argument_resolved` applies the request rule to ``mechanism``.
        An incremental fit with missing outcomes defers on ``mechanism``, because the
        default axis is refused and ``mechanism=True`` runs.  An incremental fit with
        complete outcomes reads ``unavailable``, because neither axis runs.

        A longitudinal row is returned as it is.  The longitudinal curve has its own two
        refusals.
        """
        if capability.result_family != "point":
            return capability
        from .sensitivity.positivity import truncation_refusal

        return _argument_resolved(
            capability,
            "mechanism",
            arguments.get("mechanism"),
            lambda axis: truncation_refusal(self._result, axis),
            (True, False),
        )

    def _refute_gated(
        self, capability: AssessmentCapability, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        """Resolve the ``refute`` row from the call's predicate.

        :func:`~cleverly.validation.refute.refute_refusal` is what the call raises from, and
        :func:`_argument_resolved` applies the request rule to ``tests``.  An omitted
        ``tests`` means the default tests.  The natural-course mean defers on ``tests``:
        it refuses ``placebo``, and the other default tests still run.  A fit given
        ``split_plan=`` runs every default test, since ``subset`` keeps its own folds.

        The row resolves for the estimand the call would refit, which is the signature
        default when the request names none.  The estimand gate runs before this one and
        defers a request that leaves the estimand ambiguous, so only a direct call reads
        the refusal of an unreported default here, in the call's own sentence.  The other
        arguments that decide a refusal, such as ``n_replicates`` and the generated-outcome
        and measurement-error declarations, are read from the request as it stands.
        """
        if capability.result_family == AUGMENTED_TRIAL_FAMILY:
            # Refused outright: no refutation is derived for an adaptive working-model fit.
            return capability
        from .validation.refute import DEFAULT_TESTS, refute_refusal

        estimand = arguments.get("estimand")
        if estimand is None:
            estimand = self._argument_default(capability.operation, "estimand")
        read = inspect.signature(refute_refusal).parameters
        declared = {
            name: value
            for name, value in arguments.items()
            if name in read and name not in ("estimand", "tests")
        }

        def request_refusal(tests: Sequence[str] | None) -> Refusal | None:
            chosen = DEFAULT_TESTS if tests is None else tests
            return refute_refusal(self._result, estimand=estimand, tests=chosen, **declared)

        return _argument_resolved(
            capability,
            "tests",
            arguments.get("tests"),
            request_refusal,
            tuple((name,) for name in DEFAULT_TESTS),
        )

    def _estimand_candidates(self, operation: str) -> tuple[str, ...]:
        """The reported aliases ``refute`` may be asked to choose between.

        ``refute`` refits under one alias and refuses every name the fit did not report,
        so its eligible set is the reported set itself.  Which diagnostics face the choice
        is read from the routed signature, exactly as the sensitivity side reads it:
        ``refute`` is the one diagnostic today whose ``estimand`` defaults to the bare
        ``"ate"``, and a second one is gated the day it is written rather than the day
        somebody remembers this method.  :data:`SENSITIVITY_ROUTES` answers a different
        question, which is where in :mod:`cleverly.sensitivity` an analysis is
        implemented, and this facade routes to :func:`cleverly.validation.refute`.

        No substitution follows from a single candidate here, which is why
        ``_substitutes_estimand`` stays false and one candidate defers the row.  The
        sensitivity facade may fill in a sole eligible parameter because its analyses
        answer for whichever contrast they are given and it has always done so;
        ``refute`` refits, and refitting under a name the caller never wrote is a
        scientific choice made on their behalf.

        Parameters
        ----------
        operation : str
            Declared diagnostic operation.

        Returns
        -------
        tuple of str
            Reported aliases for ``refute``, and ``()`` for every other diagnostic.
        """
        function, _ = self._routed_callable(operation)
        if not _defaults_to_ambiguous_estimand(function):
            return ()
        return _default_estimand_candidates(self._result, self._result.estimates)

    def support(self) -> Any:
        """Return the support diagnostic for the fitted intervention.

        Returns
        -------
        PositivityReport or LongitudinalDiagnostics or SupportReport or dict
            Support diagnostic specialized for arms, regimens, shifts, or incremental
            interventions.
        """
        self._require("support")
        if _family(self._result) == AUGMENTED_TRIAL_FAMILY:
            return _cached(self._result, "diagnostics.support", (), {}, self._result.support_report)
        if _family(self._result) == CONTINUOUS_SURVIVAL_FAMILY:
            from .survival.diagnostics import support_report

            return _cached(
                self._result, "diagnostics.support", (), {}, lambda: support_report(self._result)
            )
        if _family(self._result) == CONTINUOUS_LONGITUDINAL_FAMILY:
            from .survival.longitudinal_diagnostics import support_report as longitudinal_support

            return _cached(
                self._result,
                "diagnostics.support",
                (),
                {},
                lambda: longitudinal_support(self._result),
            )
        if _family(self._result) == "blip":
            return _cached(self._result, "diagnostics.support", (), {}, self._result.support_report)
        if _family(self._result) == "mediation":
            from .estimators._mediation_assessment import mediation_support_report

            return _cached(
                self._result,
                "diagnostics.support",
                (),
                {},
                lambda: mediation_support_report(self._result),
            )
        if _family(self._result) == "dose_response":
            from .estimators.dose_response import dose_support_report

            return _cached(
                self._result,
                "diagnostics.support",
                (),
                {},
                lambda: dose_support_report(self._result),
            )
        if _family(self._result) == "longitudinal":
            return _cached(
                self._result,
                "diagnostics.support",
                (),
                {},
                lambda: _longitudinal_stagewise(self._result),
            )

        def compute() -> Any:
            nuisance = self._result.nuisance
            from .interventions import (
                check_incremental_support,
                check_policy_support,
                check_support,
            )
            from .interventions.policy import declared_support_bounds
            from .sensitivity.positivity import positivity_report

            def score_arguments(group: str) -> dict[str, Any]:
                """The fitted score artifact for one group, as ``check_*`` keywords.

                A group with no fluctuation at all reports no equations, which is a
                different state from a fluctuation that retains no score weights, and the
                two get different reasons in the report.
                """
                fluctuation = self._result.fluctuations.get(group)
                return {
                    "absolute_score_weights": getattr(fluctuation, "absolute_score_weights", None),
                    "equations": () if fluctuation is None else tuple(fluctuation.names),
                    "n_repeats": self._result.n_repeats,
                }

            if nuisance.regimes is not None:
                report = check_support(
                    nuisance.regimes,
                    self._result.data.treatment,
                    nuisance.propensity.values,
                    backend=self._result.data.backend,
                    **score_arguments("regime"),
                )
                # The natural course beside a learned rule has no density, so no row; the
                # report names it so a reader does not take it for a dropped regime.
                natural = getattr(self._result.extra.get("learned_rule"), "natural_course", None)
                return report if natural is None else replace(report, natural_course=natural)
            # ``shifts`` alone, not ``shifts and density``: a shift fit without a fitted
            # density is a broken shift fit, and the density-ratio report says so by name.
            # Adding the second condition sent it to the arm-level report instead, which
            # answers a different question or refuses for an unrelated reason.
            if nuisance.policies is not None:
                bound = self._result.config.missingness_bound
                level = self._result.intermediate_value
                mechanisms = [
                    values
                    for values in (
                        nuisance.bounded_missingness(bound),
                        None if level is None else nuisance.intermediate_density(level, bound),
                    )
                    if values is not None
                ]
                rows = _recorded_rows(self._result.data)
                if nuisance.density is not None or nuisance.policies.joint is not None:
                    rows = positive_rows(self._result.data.weights, rows)
                return check_policy_support(
                    nuisance.policies,
                    nuisance.density,
                    self._result.data.treatment,
                    propensity=(nuisance.propensity.values if self._result.data.has_arms else None),
                    mechanisms=mechanisms,
                    folds=nuisance.folds,
                    declared_support=declared_support_bounds(self._result.data),
                    rows=rows,
                    **score_arguments("mtp"),
                )
            if nuisance.incremental is not None:
                return check_incremental_support(
                    nuisance.incremental,
                    self._result.data.treatment,
                    levels=self._result.data.treatment_levels,
                    **score_arguments("ipsi"),
                )
            return positivity_report(self._result)

        return _cached(self._result, "diagnostics.support", (), {}, compute)

    def nuisance_models(self) -> Any:
        """Return method-aware held-out nuisance and split diagnostics.

        Returns
        -------
        NuisanceDiagnostics or LongitudinalNuisanceDiagnostics
            Held-out diagnostics for point or sequential nuisance models. Point-treatment
            reports also retain C-TMLE selection state and pair repeated-split spread with
            each reported standard error when those artifacts exist. A point TMLE report and
            a longitudinal one carry the inverse-weight calibration reading
            (``weight_calibration``), whose findings join the calibration-slope findings in
            one Bonferroni family; on a longitudinal fit it reads each node's factors and
            each regimen's cumulative weight.
        """
        self._require("nuisance_models")

        def compute() -> Any:
            if _family(self._result) == AUGMENTED_TRIAL_FAMILY:
                return self._result.nuisance_report()
            if _family(self._result) == CONTINUOUS_SURVIVAL_FAMILY:
                from .survival.diagnostics import nuisance_report

                return nuisance_report(self._result)
            if _family(self._result) == CONTINUOUS_LONGITUDINAL_FAMILY:
                from .survival.longitudinal_diagnostics import nuisance_report as longitudinal

                return longitudinal(self._result)
            if _family(self._result) == "blip":
                return self._result.nuisance_report()
            if _family(self._result) == "mediation":
                from .estimators._mediation_assessment import mediation_nuisance_report

                return mediation_nuisance_report(self._result)
            if _family(self._result) == "dose_response":
                from .estimators.dose_response import dose_nuisance_report

                return dose_nuisance_report(self._result)
            if _family(self._result) == "longitudinal":
                from .validation._weight_longitudinal import attach_longitudinal_weights

                return attach_longitudinal_weights(
                    self._result, _longitudinal_nuisances(self._result)
                )
            from .validation.nuisance import nuisance_diagnostics

            return nuisance_diagnostics(self._result)

        return _cached(self._result, "diagnostics.nuisance_models", (), {}, compute)

    def influence(self) -> Any:
        """How few rows carry each estimate's influence curve.

        A direct call only. The operation is not part of :meth:`run_all` or the assessment
        battery, so adding it moves no combined report. The fit already warns with
        :class:`~cleverly.exceptions.SparseInfluenceWarning` when a Wald fit needs it.
        With clusters every measure reads the cluster sums of the curve.

        Returns
        -------
        InfluenceReport
            One row per estimate (:mod:`cleverly.inference.sparse`): the Kish count, the
            skewness, the raw kurtosis, the relative SD of the variance estimate, the
            Edgeworth-predicted Wald coverage loss, and, with an attached bootstrap, the BCa
            bias correction and acceleration.

        Examples
        --------
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly.datasets import make_longitudinal
        >>> from cleverly.longitudinal import LTMLE
        >>> frame, _ = make_longitudinal(n=200, seed=0)
        >>> result = LTMLE(
        ...     {"always": 1, "never": 0},
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     censoring_learner=LogisticRegression(max_iter=1000),
        ... ).fit(
        ...     frame,
        ...     outcome="Y",
        ...     treatment=["A1", "A2"],
        ...     baseline=["W1", "W2"],
        ...     time_varying=[[], ["L2"]],
        ...     censoring=["C1", "C2"],
        ... )
        >>> report = result.diagnostics.influence()
        >>> report.sparse
        ('ey_regimen[always]', 'ey_regimen[never]', 'ate_regimen[never vs always]')
        """

        def compute() -> Any:
            from .inference.sparse import influence_report

            family = _family(self._result)
            if family == AUGMENTED_TRIAL_FAMILY:
                alpha = float(self._result.method.inference.alpha)
            elif family in (CONTINUOUS_SURVIVAL_FAMILY, CONTINUOUS_LONGITUDINAL_FAMILY):
                # Every estimate of the fit carries the one alpha the engine was given.
                alpha = float(next(iter(self._result.estimates.values())).alpha)
            elif family in ("dose_response", "mediation"):
                alpha = float(self._result.alpha)
            else:
                alpha = float(getattr(self._result.config, "alpha_sig", 0.05))
            report = influence_report(
                self._result.estimates,
                alpha=alpha,
                backend=_result_backend(self._result),
                cluster=getattr(getattr(self._result, "data", None), "cluster", None),
            )
            warned = any(
                record.category == "SparseInfluenceWarning"
                for record in getattr(self._result, "fit_warnings", ())
            )
            return replace(report, warned=warned)

        return _cached(self._result, "diagnostics.influence", (), {}, compute)

    def tuning(self) -> tuple[Any, ...]:
        """The record of each data-tuned cap the fit resolved (X75 plan 2.1, Diagnostics).

        A direct call only, as :meth:`influence` is: the operation is not part of
        :meth:`run_all` or the assessment battery.  The fit already warns with
        :class:`~cleverly.exceptions.TuningEdgeWarning` when a map sits near condition A3
        or A4.

        Returns
        -------
        tuple of TuningRecord
            One :class:`~cleverly.interventions.tuning.TuningRecord` per tuned map: the map
            at :math:`\\theta_n` of a population target, and each fold's map of a
            fold-average target, in the order of the declared policies, nodes and
            components.

        Raises
        ------
        CapabilityError
            ``invalid_declaration`` when the fit resolved no data-tuned cap.
        """
        records: tuple[Any, ...] = ()
        if _family(self._result) == "longitudinal":
            plans = getattr(self._result.replay_recipe, "plans", None) or ()
            records = tuple(
                record
                for plan in plans
                for tuning in getattr(plan, "tuning", ())
                for record in tuning.records
            )
        else:
            nuisance = getattr(self._result, "nuisance", None)
            policies = getattr(nuisance, "policies", None)
            records = tuple(getattr(policies, "tuning", ()))
        if not records:
            # A fit that takes no policies, such as a dose-response curve, has no cap to
            # declare, so it is offered no alternative it cannot follow (X158-F5).
            takes_policies = _family(self._result) == "longitudinal" or hasattr(
                getattr(self._result, "estimator", None), "policies"
            )
            raise CapabilityError(
                "the fit resolved no data-tuned cap, so it has no tuning record",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative=(
                    "Declare a policy whose cap is DoseQuantile or SupportBoundary."
                    if takes_policies
                    else None
                ),
            )
        return records

    def score_equations(self, *, tolerance: float | None = None) -> Any:
        """Whether targeting solved the score equations this fit relies on.

        Parameters
        ----------
        tolerance : float or None, default=None
            Relative tolerance used to evaluate the fitted score equations. ``None`` takes
            :data:`~cleverly.validation.score.DEFAULT_TOLERANCE`. An adaptive TMLE fit
            gates on its own stopping rule and refuses an explicit value.

        Returns
        -------
        ScoreCheck or LongitudinalScoreDiagnostics
            Score-equation checks for the fitted result family.

        Notes
        -----
        ``tolerance`` gates both families but on the scale each one's score lives on, and
        the two are not interchangeable.  A point-treatment fit compares the score in the
        outcome's own units against ``tolerance * se / sqrt(n)``
        (:data:`~cleverly.validation.score.DEFAULT_TOLERANCE` says why that shape).  A
        longitudinal fit bounds each node's *relative* score -- the largest component as a
        fraction of its maximum possible magnitude -- which is the quantity the sequential
        targeting loop gates on, and it can only tighten a node's verdict beyond the fit's
        own convergence flag.

        **A cross-fitted longitudinal fit gets one row per node**, as a single-fold fit
        does, or one per node and term on a working model.  Its one pooled fluctuation per
        node solves the node's score over every follower, so the ``"solver"`` row gates
        that score with ``tolerance``.
        """
        self._require("score_equations")
        if tolerance is not None and _family(self._result) == AUGMENTED_TRIAL_FAMILY:
            raise CapabilityError.from_refusal(score_tolerance_refusal())
        if tolerance is not None and _family(self._result) == CONTINUOUS_SURVIVAL_FAMILY:
            raise CapabilityError.from_refusal(SCORE_TOLERANCE_REFUSAL)
        if tolerance is not None and _family(self._result) == CONTINUOUS_LONGITUDINAL_FAMILY:
            raise CapabilityError.from_refusal(LONGITUDINAL_SCORE_TOLERANCE_REFUSAL)
        resolved = DEFAULT_TOLERANCE if tolerance is None else tolerance

        def compute() -> Any:
            if _family(self._result) == AUGMENTED_TRIAL_FAMILY:
                # The fit's own stopping rule gates the report; ``tolerance`` is the
                # point-treatment relative bound and has no meaning here.
                return self._result.score_report()
            if _family(self._result) == CONTINUOUS_SURVIVAL_FAMILY:
                # The walk's own cutoff gates the report, as for an adaptive TMLE fit.
                from .survival.diagnostics import score_report

                return score_report(self._result)
            if _family(self._result) == CONTINUOUS_LONGITUDINAL_FAMILY:
                from .survival.longitudinal_diagnostics import score_report as longitudinal

                return longitudinal(self._result)
            if _family(self._result) == "blip":
                # Each node's fit gates its scores on its own tol; ``tolerance`` replaces it.
                return self._result.score_report(tolerance=tolerance)
            if _family(self._result) == "mediation":
                from .estimators._mediation_assessment import mediation_score_report

                return mediation_score_report(self._result, tolerance=self._result.tol)
            if _family(self._result) == "dose_response":
                from .estimators.dose_response import dose_score_report

                return dose_score_report(self._result, tolerance=resolved)
            if _family(self._result) == "longitudinal":
                return _longitudinal_scores(self._result, tolerance=resolved)
            from .validation.score import score_check

            return score_check(self._result, tolerance=resolved)

        return _cached(
            self._result,
            "diagnostics.score_equations",
            (),
            {"tolerance": resolved},
            compute,
        )

    def corrections(
        self,
        *,
        tolerance: float = DEFAULT_TOLERANCE,
        identity_tolerance: float = IDENTITY_TOLERANCE,
    ) -> Any:
        """Return correction-equation checks for a DRTMLE fit.

        Parameters
        ----------
        tolerance : float
            Tolerance for the reduced correction score.
        identity_tolerance : float
            Tolerance for the correction identity.

        Returns
        -------
        CorrectionCheck
            Correction diagnostics for the fitted result.

        Raises
        ------
        CapabilityError
            If the fitted method does not use the correction system.
        """
        self._require("corrections")
        if _family(self._result) == "effect_modification":
            # The row reads available only for a DR-TMLE projection curve that keeps its fit.
            return self._result.fit.diagnostics.corrections(
                tolerance=tolerance, identity_tolerance=identity_tolerance
            )
        if _family(self._result) == AUGMENTED_TRIAL_FAMILY:
            return _cached(
                self._result, "diagnostics.corrections", (), {}, self._result.corrections_report
            )
        from .validation.drtmle import correction_check

        return _cached(
            self._result,
            "diagnostics.corrections",
            (),
            {"tolerance": tolerance, "identity_tolerance": identity_tolerance},
            lambda: correction_check(
                self._result,
                tolerance=tolerance,
                identity_tolerance=identity_tolerance,
            ),
        )

    def truncation_curve(
        self,
        bounds: Sequence[float] | Sequence[CumulativeGBounds] | None = None,
        *,
        estimands: Sequence[str] | None = None,
        mechanism: bool | None = None,
    ) -> Any:
        r"""Evaluate fitted estimates across a sequence of mechanism bounds.

        Point-treatment and longitudinal results intentionally have different
        contracts. A point-treatment curve retargets the stored nuisance fits. A
        longitudinal curve repeats the complete backward recursion while reusing the
        fitted treatment/censoring mechanism, folds, prepared data, scaler, and frozen
        resolved regimen plans.

        A continuous-time survival curve refits the initial hazards from the stored estimator,
        replays the fit at its own floor exactly, and reruns the targeting walk at each floor
        on :math:`\pi(a \mid L) S_c(u^- \mid a, L)`; it refuses ``mechanism=True``, and its
        default grid is the fitted floor times 1/4, 1/2, 1, 2 and 4
        (:func:`cleverly.survival.diagnostics.continuous_truncation_curve`).

        A longitudinal fit refuses ``mechanism=True``. It has one cumulative
        treatment-and-censoring bound, so there is no separate observation mechanism for a
        second axis to vary. It also requires an explicit ``bounds`` grid, because it has no
        per-parameter fitted pair to build a default grid around.

        Parameters
        ----------
        bounds : sequence of float or cumulative bound pairs, or None
            For a point-treatment result, lower bounds to evaluate; treatment-mechanism
            scalars use symmetric ``(bound, 1 - bound)`` bounds, while observation- and
            intermediate-mechanism scalars use ``(bound, 1)``. A treatment-mechanism
            entry may also be a ``(lower, upper)`` pair, kept exactly. Point-treatment
            defaults, including each requested parameter's exact fitted pair, are used when
            omitted; an explicit point grid is evaluated once per distinct pair and must not
            be empty. A longitudinal result requires an explicit, non-empty sequence. Each
            longitudinal scalar ``b`` is cumulative ``(b, 1)`` shorthand and each
            ``(lower, upper)`` pair is preserved exactly.
        estimands : sequence of str or None
            Reported estimands to include. All compatible estimands are the default.
        mechanism : bool or None
            Vary the observation mechanism rather than treatment. ``None`` resolves to
            the only axis the fit has: the observation mechanism for a missing-outcome
            ``NaturalCourseMean`` fit, which estimates no treatment law, and treatment
            for every other fit. Passing ``False`` explicitly on a natural-course fit
            names an axis that fit does not have, and is refused rather than redirected.
            An incremental fit refuses the treatment axis, because its estimand contains
            the propensity. Its row defers on ``mechanism`` when the fit also estimated an
            observation mechanism, and reads ``unavailable`` when it did not.

        Returns
        -------
        TruncationCurve
            The curve, whose frame :meth:`TruncationCurve.to_frame` returns.
            Point-treatment output contains retargeted estimates and uncertainty at each
            requested bound. Longitudinal output is descriptive only: replayed point
            estimates, the exact fitted reference and movement from it, and score-cell
            truncation counts; it contains no standard errors or confidence intervals.

        Raises
        ------
        CapabilityError
            If the requested curve changes the estimand, names an axis the fit does not
            have, or cannot be replayed. The sentence is the one
            ``cleverly.sensitivity.positivity.truncation_refusal`` returns. A
            longitudinal result also refuses an omitted ``bounds`` grid and
            ``mechanism=True``, which are the two requests its contract above has no answer
            to. On a declared known mechanism, either family refuses an explicit bound pair
            that the fit itself refuses, because that pair would truncate a declared value.
            The point-treatment default grid omits such a pair.
        """
        # The row this request resolves to, not the bare row. It carries every
        # point-treatment refusal of the axis, read from the predicate the module call
        # raises from, and it is checked before the cache, so an unanswerable request is
        # refused whether or not the cache already holds a curve.
        self._require("truncation_curve", {"mechanism": mechanism})
        if _family(self._result) == "effect_modification":
            # The row reads available only for a projection curve that keeps its fit.
            return self._result.fit.diagnostics.truncation_curve(
                bounds, estimands=estimands, mechanism=mechanism
            )
        # The cache key holds these arguments, so a one-shot iterator is read once here.
        (bounds, estimands), _ = _single_pass((bounds, estimands), {})
        if _family(self._result) == CONTINUOUS_SURVIVAL_FAMILY:
            from .survival.diagnostics import MECHANISM_REFUSAL, continuous_truncation_curve

            if mechanism:
                raise CapabilityError.from_refusal(MECHANISM_REFUSAL)
            return TruncationCurve(
                _cached(
                    self._result,
                    "diagnostics.truncation_curve",
                    (bounds,),
                    {"estimands": estimands, "mechanism": mechanism},
                    lambda: continuous_truncation_curve(self._result, bounds, estimands=estimands),
                )
            )
        if _family(self._result) == "blip":
            if bounds is None or mechanism:
                raise CapabilityError(
                    "a blip projection's truncation curve requires an explicit bounds grid of "
                    "its one cumulative treatment-and-censoring bound; mechanism=True is a "
                    "point-treatment option",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
            return TruncationCurve(
                _cached(
                    self._result,
                    "diagnostics.truncation_curve",
                    (bounds,),
                    {"estimands": estimands, "mechanism": mechanism},
                    lambda: self._result.truncation_report(bounds, estimands=estimands),
                )
            )
        longitudinal = _family(self._result) == "longitudinal"
        if longitudinal and bounds is None:
            raise CapabilityError(
                "a longitudinal truncation curve requires an explicit bounds grid",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if longitudinal and mechanism:
            raise CapabilityError(
                "a longitudinal fit has one cumulative treatment-and-censoring bound; "
                "mechanism=True is a point-treatment option",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if not longitudinal:
            from .sensitivity.positivity import truncation_axis

            # Resolved for the cache key, so the omitted argument and the axis it resolves
            # to share one entry. An explicit value is kept, and the row above has already
            # refused one this fit cannot sweep.
            mechanism = truncation_axis(self._result, mechanism)
        # The longitudinal call takes no ``None``, and the refusal above is eager, so the
        # empty fallback here is unreachable on that path.
        grid: Sequence[CumulativeGBounds] = () if bounds is None else bounds

        def compute() -> Any:
            if longitudinal:
                from .longitudinal.estimator import longitudinal_truncation_curve

                return longitudinal_truncation_curve(self._result, grid, estimands=estimands)
            from .sensitivity.positivity import truncation_curve

            return truncation_curve(self._result, bounds, estimands=estimands, mechanism=mechanism)

        # One call with the family branch inside ``compute``, as ``nuisance_models`` and
        # ``score_equations`` are: two calls were two key shapes for one operation, and the
        # longitudinal one omitted ``mechanism`` from a key whose caller can pass it.
        # The cache holds the frame, which it packs by backend; the curve wraps it on the
        # way out.
        return TruncationCurve(
            _cached(
                self._result,
                "diagnostics.truncation_curve",
                (bounds,),
                {"estimands": estimands, "mechanism": mechanism},
                compute,
            )
        )

    def refute(self, **kwargs: Any) -> Any:
        """Refit the analysis under the requested data perturbations.

        Parameters
        ----------
        **kwargs
            Options forwarded to :func:`cleverly.validation.refute`. The answer is cached
            without ``checkpoint`` and ``progress``, so a repeated request returns the cached
            answer without reading the checkpoint's draws or calling ``progress``. An
            exposure-ranking run still records its candidates' names in the directory.

        Returns
        -------
        RefutationResult
            Refutation results for each requested perturbation.

        Raises
        ------
        TypeError
            If an argument is not one :func:`cleverly.validation.refute` takes.
        ValueError
            If a test name is unknown, ``n_replicates`` is invalid, or the requested
            negative-control test has no outcome. These checks precede every refusal.
        CapabilityError
            If the fitted estimator cannot be reconstructed, or the row this request
            resolves to is refused. The natural-course mean refuses ``placebo``, so its row
            defers on ``tests``.
            A call that omits ``tests`` raises the deferral with the refused test's
            sentence, and a call that names ``tests`` without that test runs.
        """
        # The malformed arguments first, through the check the function runs first, so the
        # facade and the function report a misspelled test before any refusal.
        _, kwargs = _single_pass((), kwargs)
        bound = self._bind_arguments("refute", kwargs, partial=False)
        _validate_refute_arguments(bound)
        # The row this request resolves to, not the bare row, so a request that names
        # ``tests`` runs where the bare row defers on it. Its replay gate refuses a result
        # whose estimator cannot refit.
        self._require("refute", kwargs)
        return self._invoke("refute", (), kwargs)

    def learners(self, **kwargs: Any) -> Any:
        """Assess the nuisance learners through their effect on the estimate (X130).

        You bring the nuisance learners and own their validation; this runs the checks that
        read them. The default checks are the outcome calibration, the overfit gap, the
        training-size drift and the learner swaps. On a continuous dose the defaults add the
        density coverage tests where the fit stores a dose density and the ratio balance check
        where it declares a policy. On a cross-fitted, unweighted arm-coded point fit and on a
        longitudinal fit they add the history test of each estimated binary or categorical
        mechanism. ``checks=("subsample",)`` adds the subsample ladder,
        ``checks=("reassignment",)`` adds the reassignment plasmode, which reports a confident
        fail or nothing (its ``flagged`` is ``True`` or ``None``), and
        ``plan_only=True`` counts the refits without running them, with the default learner
        library's fits inside them and their time where the cost model prices it. A run whose
        default-library refits take over an hour at best raises one
        :class:`~cleverly.CostWarning` before the first check. Each check keeps the warnings of
        its own refits as ``refit_warnings``, and the call shows one warning per distinct issue
        when the checks have finished. No check certifies a learner.

        Parameters
        ----------
        **kwargs
            ``checks`` (a sequence of check names, ``"all"``, or ``None`` for the defaults),
            ``estimand`` (the reported alias to read; the first by default),
            ``alternatives`` (name to learner for the swaps), ``n_replicates`` (the draws of
            the reassignment plasmode, 400 by default), ``reassignment`` (a
            :class:`~cleverly.validation.ReassignmentLaw`), ``random_state``,
            ``plan_only`` (count and price the refits without fitting), ``density_points`` and
            ``coverage_basis`` (the coverage tests' local points and basis), and
            ``balance_functions`` (bounded functions added to the balance check's) and
            ``history_basis`` (the history test's regressors).

        Returns
        -------
        LearnerAssessment
            One record per check, with a summary and a drift plot.

        Raises
        ------
        TypeError
            If an argument is not one the assessment takes.
        CapabilityError
            If the fit is not a TMLE fit (redirected to its TMLE counterpart), its family is a
            later part of X130, or it has a sampling design (two-phase or case-control).
        Warning
            If a filter turns a refit warning into an error. The checks have finished by then,
            and the exception's ``assessment`` attribute holds the report.
        """
        _, kwargs = _single_pass((), kwargs)
        self._bind_arguments("learners", kwargs, partial=False)
        self._require("learners", kwargs)
        return self._invoke("learners", (), kwargs)

    def planned_refits(self, **kwargs: Any) -> Any:
        """Count the refits and model fits :meth:`refute` would make, without fitting.

        Takes exactly :meth:`refute`'s keywords and raises the refusal :meth:`refute` would
        raise before its first refit, with a message that names this preview. Nothing is
        cached, so a later :meth:`refute` call runs as usual.

        Parameters
        ----------
        **kwargs
            Options forwarded to :func:`cleverly.validation.planned_refits`.

        Returns
        -------
        PlannedRefits
            One record per requested test.

        Raises
        ------
        TypeError
            If an argument is not one :func:`cleverly.validation.refute` takes.
        ValueError
            If an argument is malformed, as :meth:`refute` raises it.
        CapabilityError
            If :meth:`refute` would refuse this request.
        """
        from .validation._planned_refits import planned_refits

        _, kwargs = _single_pass((), kwargs)
        bound = self._bind_arguments("refute", kwargs, partial=False)
        _validate_refute_arguments(bound)
        self._require("refute", kwargs, called_as="planned_refits")
        return planned_refits(self._result, **kwargs)

    def _validation_items(self) -> tuple[AssessmentItem, ...]:
        """The rows of :func:`validate_result`: each validation operation, run or refused.

        The exposure-ranking composer overrides it to visit its candidates one at a time.
        """
        items = []
        for name in VALIDATION_OPERATIONS:
            capability = self.capability(name)
            if not capability.available:
                items.append(_item_from_capability(capability))
                continue
            deferred = self._deferred_nuisance(capability)
            if deferred is not None:
                items.append(deferred)
                continue
            report = getattr(self, name)()
            items.append(
                replace(
                    _interpreted(name, report, self._result, _NO_ARGUMENTS),
                    _report=_pack_cached(report, _result_backend(self._result)),
                )
            )
        return tuple(items)

    def _validated_with(
        self,
        sensitivity: SensitivityFacade,
        diagnostic_arguments: Mapping[str, Mapping[str, Any]],
        sensitivity_arguments: Mapping[str, Mapping[str, Any]],
        random_state: int | None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Clear ``assess()``'s argument blocks on this facade and on ``sensitivity``.

        The diagnostics block is checked first.  The exposure-ranking composer overrides it
        to check both blocks on each candidate in one visit.
        """
        return (
            self._validated_arguments(diagnostic_arguments, random_state),
            sensitivity._validated_arguments(sensitivity_arguments, random_state),
        )

    def run_all(
        self,
        *,
        include_refits: bool = False,
        include_retargets: bool = False,
        arguments: Mapping[str, Mapping[str, Any]] | None = None,
        random_state: int | None = None,
    ) -> DiagnosticReport:
        """Run available diagnostics that need no new arguments.

        Parameters
        ----------
        include_refits : bool
            Include operations that refit nuisance models.
        include_retargets : bool
            Include moderate retargets; cheap E-value retargets run by default.
        arguments : mapping or None
            Per-operation keyword arguments.
        random_state : int or None
            Common seed for stochastic refit operations.

        Returns
        -------
        DiagnosticReport
            One item for every diagnostic operation included in the combined report.

        See Also
        --------
        cleverly.DiagnosticReport : The combined operation statuses.
        DiagnosticsFacade.capabilities : Declare availability and cost before execution.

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
        >>> report = result.diagnostics.run_all()
        >>> report.include_refits, report.include_retargets
        (False, False)
        """
        return self._run_all(
            include_refits=include_refits,
            include_retargets=include_retargets,
            supplied=self._validated_arguments(arguments, random_state),
            random_state=random_state,
        )


def _item_from_capability(capability: AssessmentCapability) -> AssessmentItem:
    return AssessmentItem(
        capability.operation,
        capability.status,
        capability.reason or capability.interpretation,
        refusal=capability.refusal,
    )


def _augmented_trial_item(operation: str, report: Any) -> AssessmentItem:
    """The combined-report row of one adaptive TMLE diagnostic, read off its report."""
    if operation == "support":
        _, _, median = report.external_source_quantiles
        low, high = report.trial_row_treatment_range
        detail = (
            f"smallest P(S = 1 | W) on an external row {report.external_source_min:.3g}, "
            f"median {median:.3g}; share below {report.floor:g}: "
            f"{report.external_source_below_floor:.3g}; treatment probability on trial rows in "
            f"[{low:.3g}, {high:.3g}]"
        )
        if report.population == "trial":
            # The trial-population effect never evaluates Q at an uncovered row (no A3).
            detail += "; not limiting for the effect averaged over the trial rows"
        if report.adequate:
            return AssessmentItem(operation, AssessmentStatus.PASSED, detail)
        return AssessmentItem(
            operation,
            AssessmentStatus.WARNING,
            detail,
            (
                "external rows the trial does not cover rest on the bias model; inspect "
                "result.diagnostics.support()",
            ),
        )
    if operation == "score_equations":
        detail = (
            f"|P_n D| {report.influence:.3g} against the stopping rule {report.tolerance:.3g}; "
            f"effect-model score {report.effect_model:.3g}, bias-model score "
            f"{report.bias_model:.3g}, trial-membership score {report.source:.3g}"
        )
        if report.passed:
            return AssessmentItem(operation, AssessmentStatus.PASSED, detail)
        return AssessmentItem(
            operation,
            AssessmentStatus.WARNING,
            detail,
            ("inspect result.diagnostics.score_equations()",),
        )
    if operation == "nuisance_models":
        effect = max(len(fold.effect_columns) for fold in report.folds)
        bias = max(len(fold.bias_columns) for fold in report.folds)
        learners = ", ".join(f"{role}: {name}" for role, name in report.learners)
        detail = (
            f"{len(report.folds)} working-model selection(s); at most {effect} effect and "
            f"{bias} bias term(s); {learners}"
        )
        return AssessmentItem(operation, AssessmentStatus.COMPLETED, detail)
    detail = (
        f"{report.passes} trial-membership pass(es); last epsilon "
        f"{report.epsilon[-1]:.3g}; stopping rule "
        f"{'met' if report.converged else 'not met'}"
    )
    if report.converged:
        return AssessmentItem(operation, AssessmentStatus.PASSED, detail)
    return AssessmentItem(
        operation,
        AssessmentStatus.WARNING,
        detail,
        ("inspect result.diagnostics.corrections()",),
    )


def _continuous_survival_item(operation: str, report: Any) -> AssessmentItem:
    """The combined-report row of one continuous-time diagnostic, read off its report."""
    if operation == "support":
        overall = report.propensity_quantiles["overall"]
        floors = (
            f"floor {report.weight_floor:.3g} on pi(a | L) S_c(u- | a, L) raised "
            f"{report.bounded_share:.1%} of the followed cells"
        )
        censoring = min(min(values.values()) for values in report.censoring_quantiles.values())
        ess = min(values["ratio"] for values in report.effective_sample_size.values())
        detail = (
            f"P(treated | L) in [{overall[0.0]:.3g}, {overall[1.0]:.3g}]; smallest "
            f"S_c(t- | A, L) at a target time {censoring:.3g}; {floors}; "
            f"{report.last_time_floor_share:.1%} of (unit, arm) pairs below it at the last "
            f"target time; minimum effective-sample-size ratio {ess:.1%}"
        )
        if report.severity == "adequate":
            return AssessmentItem(operation, AssessmentStatus.COMPLETED, detail)
        return AssessmentItem(
            operation,
            AssessmentStatus.WARNING,
            f"{detail}; {_POSITIVITY_SEVERITY_REASON[report.severity]}",
            ("inspect result.diagnostics.support()",),
        )
    if operation == "score_equations":
        detail = (
            f"{len(report.standardized_score)} score row(s); worst |P_n D*| / sigma = "
            f"{report.worst_ratio:.3g} x the cutoff {report.cutoff:.3g}; "
            f"{report.steps} step(s), {report.halvings} halving(s)"
        )
        if report.passed:
            return AssessmentItem(operation, AssessmentStatus.PASSED, detail)
        return AssessmentItem(
            operation,
            AssessmentStatus.FAILED,
            detail,
            ("inspect result.diagnostics.score_equations()",),
        )
    chosen = "; ".join(f"{row.role}: {row.chosen}" for row in report.rows)
    where = f"first of {report.n_folds} folds" if report.cross_fitted else "full sample"
    detail = f"{len(report.rows)} selection(s) ({where}); {chosen}"
    readings = []
    for reading in report.calibration.values():
        if reading.p_value is None:
            readings.append(f"{reading.curve} curve test withheld")
        else:
            # Fail-only: a licensed non-rejection prints passed=None and certifies nothing; the
            # detail names where its evidence is.
            if reading.passed is False:
                verdict = "rejected; see its scope_sentence"
            elif reading.scope_sentence is not None:
                verdict = "not rejected; see its scope_sentence and caveats"
            else:
                verdict = "no verdict"
            readings.append(f"{reading.curve} curve p = {reading.p_value:.3g} ({verdict})")
    detail = f"{detail}; censored PIT: {', '.join(readings)}"
    # Only a licensed rejection warns: a non-rejection never certifies a curve.
    if any(reading.passed is False for reading in report.calibration.values()):
        return AssessmentItem(
            operation,
            AssessmentStatus.WARNING,
            detail,
            ("inspect result.diagnostics.nuisance_models().calibration",),
        )
    return AssessmentItem(operation, AssessmentStatus.COMPLETED, detail)


def _continuous_longitudinal_item(operation: str, report: Any) -> AssessmentItem:
    """The combined-report row of one continuous-time longitudinal diagnostic."""
    if operation == "support":
        caps = ", ".join(f"{r} K*={report.caps[r]}" for r in report.regimes)
        followers = min(report.followers_at_last.values())
        past = max((max(v, default=0.0) for v in report.past_cap_share.values()), default=0.0)
        detail = (
            f"floor {report.weight_floor:.3g} on the treatment-censoring product raised "
            f"{report.bounded_share:.1%} of the followed cells; {report.jump_bound_share:.1%} "
            f"of node rows had a death jump and {report.visit_bound_share:.1%} a visit jump "
            f"bounded below one; visit caps {caps}; fewest followers at the last target time "
            f"{followers}; largest estimated share past the cap {past:.1%}"
        )
        if report.severity == "adequate":
            return AssessmentItem(operation, AssessmentStatus.COMPLETED, detail)
        return AssessmentItem(
            operation,
            AssessmentStatus.WARNING,
            f"{detail}; {_POSITIVITY_SEVERITY_REASON[report.severity]}",
            ("inspect result.diagnostics.support()",),
        )
    if operation == "score_equations":
        nodes = sum(len(steps) for steps in report.steps.values())
        detail = (
            f"{len(report.standardized_score)} score row(s); worst |P_n D*| / sigma = "
            f"{report.worst_ratio:.3g} x the cutoff {report.cutoff:.3g}; {nodes} node walk(s)"
        )
        if report.passed:
            return AssessmentItem(operation, AssessmentStatus.PASSED, detail)
        return AssessmentItem(
            operation,
            AssessmentStatus.FAILED,
            detail,
            ("inspect result.diagnostics.score_equations()",),
        )
    chosen = "; ".join(f"{row.role}: {row.chosen}" for row in report.rows)
    where = f"first of {report.n_folds} folds" if report.cross_fitted else "full sample"
    detail = f"{len(report.rows)} selection(s) ({where}); {chosen}"
    return AssessmentItem(operation, AssessmentStatus.COMPLETED, detail)


def _debiasing_score_item(report: Any) -> AssessmentItem:
    """The row of an EP curve's debiasing scores: completed, with no pass rule.

    The EP curve carries no standard error, so no tolerance on the raw scores is derived,
    and a pass rule here would be a new verdict.
    """
    detail = (
        f"{len(report.features)} debiasing feature(s); largest abs(score) after the "
        f"debiasing regression {report.max_after:.3g}; the regression solves these equations, "
        "and no tolerance is derived for them"
    )
    return AssessmentItem("score_equations", AssessmentStatus.COMPLETED, detail)


def _dose_score_item(report: Any) -> AssessmentItem:
    """The row of a dose-response fit's pair scores against the package threshold."""
    worst = float(np.max(report.ratios)) if len(report.names) else float("nan")
    detail = (
        f"{len(report.names)} pair score(s); worst abs(score) / threshold = {worst:.3g}; the "
        "fit refuses a pair whose fluctuation did not solve its score, so this restates "
        "convergence"
    )
    if report.passed:
        return AssessmentItem("score_equations", AssessmentStatus.PASSED, detail)
    return AssessmentItem(
        "score_equations",
        AssessmentStatus.FAILED,
        detail,
        ("inspect result.diagnostics.score_equations()",),
    )


def _score_item(
    report: Any, result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    from .estimators._mediation_assessment import MediationScoreReport
    from .estimators.dose_response import DoseResponseScoreReport
    from .estimators.ep import DebiasingScores

    if is_augmented_trial(result):
        return _augmented_trial_item("score_equations", report)
    if is_continuous_survival(result):
        return _continuous_survival_item("score_equations", report)
    if is_continuous_longitudinal(result):
        return _continuous_longitudinal_item("score_equations", report)
    if isinstance(report, DebiasingScores):
        return _debiasing_score_item(report)
    if isinstance(report, DoseResponseScoreReport):
        return _dose_score_item(report)
    ratios = []
    if isinstance(report, MediationScoreReport):
        ratios = [float(value) / float(report.tolerance) for value in report.scores]
    for row in getattr(report, "rows", ()):
        if hasattr(row, "ratio"):
            ratios.append(float(row.ratio))
        else:
            ratios.append(float(row.relative_score) / float(report.tolerance))
    passed = bool(getattr(report, "passed", False))
    conditioning = _reduction_conditioning_warning(result) if passed else None
    status = (
        AssessmentStatus.WARNING
        if conditioning
        else AssessmentStatus.PASSED
        if passed
        else AssessmentStatus.FAILED
    )
    worst = max((value for value in ratios if np.isfinite(value)), default=float("nan"))
    detail = f"{len(ratios)} score row(s); worst abs(score) / threshold = {worst:.3g}"
    if conditioning:
        detail += f"; {conditioning}"
    if not passed:
        bounds = [
            fit.hazard.coding_bound
            for draw in (result._repeats if hasattr(result, "msm_fits") else ())
            for fit in draw.msm_fits
            if fit.hazard is not None
            and fit.hazard.coding_bound is not None
            and fit.hazard.coding_bound > fit.hazard.tol
        ]
        if bounds:
            detail += f"; coefficient score bound {max(bounds):.3g}"
        detail += _constant_cell_cause(result)
    steps = (
        ("inspect result.repeats[*].fluctuations['mean'].reduction.ill_conditioned",)
        if conditioning
        else ()
        if passed
        else ("inspect result.diagnostics.score_equations()",)
    )
    return AssessmentItem("score_equations", status, detail, steps)


def _constant_cell_cause(result: Any) -> str:
    """What leaves a score unsolved, as a clause, or ``""`` when no estimate names a cause.

    An arm whose observed outcomes hold one value leaves every residual of that arm one sign,
    so a logistic fluctuation has no finite step and its equation stays unsolved.  The
    estimates that read the arm already withhold their intervals.  A combination of arms,
    strata or design columns that separates the outcomes does the same.
    """
    from ._inference_status import SEPARATED_SCORE_STATUS
    from .inference.influence import CONSTANT_ARM_CELL_STATUS

    causes = {
        CONSTANT_ARM_CELL_STATUS: (
            "read an arm with one observed outcome value",
            "where a logistic fluctuation has no finite step",
        ),
        SEPARATED_SCORE_STATUS: (
            "read a score column whose rows separate the outcomes",
            "so it has no finite solution",
        ),
    }
    clause = ""
    for status, (what, why) in causes.items():
        names = [
            name
            for name, estimate in getattr(result, "estimates", {}).items()
            if getattr(estimate, "inference", None) == status
        ]
        if names:
            clause += f"; {', '.join(names)} {what} ({status}), {why}, and withhold their intervals"
    return clause


def _intervention_rows(report: Any) -> tuple[tuple[str, Any], ...]:
    """Every per-intervention record of a support report, whichever shape it arrived in.

    A shift or incremental report *is* the mapping of its rows; a regime report keeps them
    under ``regimes``. Both spellings reach the same records, and two readers that
    enumerate them separately can come to disagree about which rows exist.
    """
    interventions = report.items() if isinstance(report, Mapping) else ()
    regimes = getattr(report, "regimes", {}).items()
    return (*interventions, *regimes)


def _support_metrics(report: Any) -> tuple[float | None, float | None]:
    truncated: list[float] = []
    ess: list[float] = []
    if hasattr(report, "truncated"):
        truncated.append(float(report.truncated.get("fraction", 0.0)))
        for values in getattr(report, "effective_sample_size", {}).values():
            if "ratio" in values:
                ess.append(float(values["ratio"]))
        for values in getattr(report, "mechanisms", {}).values():
            if "ess_ratio" in values:
                ess.append(float(values["ess_ratio"]))
        # Group rows carry two facts that must not be conflated. Their clipping fraction is
        # the action of an estimand-specific propensity bound and belongs in the maximum.
        # Their targeted ratio is concentration of absolute score load, not arm/mechanism
        # effective sample size, so it is deliberately excluded from the pooled minimum.
        for values in getattr(report, "group_score_load", {}).values():
            if "clipped_fraction" in values:
                clipped = float(values["clipped_fraction"])
                if np.isfinite(clipped):
                    truncated.append(clipped)
    if isinstance(report, LongitudinalDiagnostics):
        truncated.extend(float(row.share_truncated) for row in report.rows)
        ess.extend(float(row.effective_n / row.n_followed) for row in report.rows if row.n_followed)
    if isinstance(report, Mapping):
        # Only the shift and incremental rows carry a cap. A regime row has no
        # `capped_fraction`, and defaulting one to zero for it would turn "this report
        # truncates nothing" into a reported maximum of 0.0%.
        truncated.extend(
            float(capped)
            for row in report.values()
            if (capped := getattr(row, "capped_fraction", None)) is not None
        )
    ess.extend(float(getattr(row, "ess_ratio", np.nan)) for _, row in _intervention_rows(report))
    clean_ess = [value for value in ess if np.isfinite(value)]
    return (max(truncated) if truncated else None, min(clean_ess) if clean_ess else None)


def _support_facts(truncated: float | None, ess: float | None) -> list[str]:
    """Present the two support metrics, on one scale, for every row that reports them."""
    facts = []
    if truncated is not None:
        facts.append(f"maximum truncated fraction {truncated:.1%}")
    if ess is not None:
        facts.append(f"minimum effective-sample-size ratio {ess:.1%}")
    return facts


def _group_load_fact(report: Any) -> str | None:
    """The score equation with the smallest Kish ratio over its mask rows, apart from ESS.

    The ratio and the printed denominator are the score mask's rows, structural zeros
    included, as :func:`~cleverly.data.weighting.format_score_load` labels them.

    A target-group row has no draw count of its own, so this reads the report's. Reading it
    from the row instead printed "draw 01 of 01" for every repeated fit, which contradicted
    the draw count :meth:`~cleverly.sensitivity.PositivityReport.summary` printed from the
    same report. Copying the count onto each row would have made the two agree by making
    the same number storable in two places, which is what let them disagree.
    """
    group_draw = (REPORTED_DRAW, int(getattr(report, "n_repeats", 1)))
    rows: list[tuple[str, str, Any, tuple[int, int] | None]] = [
        ("group", group, values, group_draw)
        for group, values in getattr(report, "group_score_load", {}).items()
        if np.isfinite(float(values.get("targeted_ratio", np.nan)))
    ]
    # An intervention row records its own draw, so it is read from the row.
    rows.extend(
        ("intervention", str(name), values, None)
        for name, item in _intervention_rows(report)
        if (values := getattr(item, "score_load", None)) is not None
        and np.isfinite(float(values.get("targeted_ratio", np.nan)))
    )
    if not rows:
        return None
    kind, name, values, draw = min(rows, key=lambda item: float(item[2]["targeted_ratio"]))
    rendered = format_score_load(values, style="detail", draw=draw)
    return f"{kind} load: {name}:{values['equation']} {rendered}; not estimator ESS"


def _dose_support_item(report: Any) -> AssessmentItem:
    """The row of a dose-response fit's pair support: completed, or a warning, never passed.

    The Kish floor bounds a label measured on simulated laws, not a positivity test of this
    sample, so no pair clears positivity by passing it.  A pair below it is a restatement of the
    fit's own label, not a new finding (X95).
    """
    facts = [
        f"minimum Kish effective size {report.min_kish:.3g} against the floor "
        f"{report.support_floor:g}",
        f"{report.below_floor} of {len(report.pairs)} pair(s) below the floor",
        f"smallest fitted density {min(float(pair.min_density) for pair in report.pairs):.3g}",
        f"quadrature-doubling shift {report.quadrature_shift:.3g} standard errors",
    ]
    if not report.below_floor:
        return AssessmentItem("support", AssessmentStatus.COMPLETED, "; ".join(facts))
    facts.append(
        f"{report.below_floor} pair(s) carry the experimental low_dose_support_plugin "
        "interval (X95); the floor bounds a label, not a positivity test"
    )
    return AssessmentItem(
        "support",
        AssessmentStatus.WARNING,
        "; ".join(facts),
        ("inspect result.diagnostics.support()",),
    )


def _support_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    from .estimators.dose_response import DoseResponseSupportReport

    if is_augmented_trial(_result):
        return _augmented_trial_item("support", report)
    if is_continuous_survival(_result):
        return _continuous_survival_item("support", report)
    if is_continuous_longitudinal(_result):
        return _continuous_longitudinal_item("support", report)
    if isinstance(report, DoseResponseSupportReport):
        return _dose_support_item(report)
    warning = _support_warning(report)
    facts = _support_facts(*_support_metrics(report))
    group_fact = _group_load_fact(report)
    if group_fact is not None:
        facts.append(group_fact)
    if warning:
        facts.append(warning)
    detail = "; ".join(facts) if facts else "stored support report completed"
    if isinstance(report, LongitudinalDiagnostics) and report.n_repeats > 1:
        # The leverage facts read the rows, which describe one draw; the warning grades all.
        detail += f"; the rows describe {format_draw(report.reported_repeat, report.n_repeats)}"
    return AssessmentItem(
        "support",
        # `COMPLETED` rather than `PASSED`, because support has no pass criterion once the
        # effective-sample-size ratio is reported rather than graded.  What this row can
        # still assert is a breach: truncation above the fitted bound's tolerance, or an
        # intervention with estimated zero support.  Absent one, the honest statement is
        # that the check ran and produced numbers, and `PASSED` would read as a positivity
        # clearance that no threshold here is entitled to give.  `_nuisance_item` returns
        # `COMPLETED` for the same reason.
        AssessmentStatus.WARNING if warning else AssessmentStatus.COMPLETED,
        detail,
        () if warning is None else ("inspect result.diagnostics.support()",),
    )


def _experimental_note(result: Any) -> str:
    """The experimental reasons and outcome qualifications of the estimates."""
    estimates = getattr(result, "estimates", None)
    if not estimates:
        return ""
    conditions: list[str] = []
    reasons: list[str] = []
    for estimate in estimates.values():
        support = getattr(estimate, "support", None)
        if support is None:
            continue
        stated, reason = stated_support(support)
        conditions.extend(stated)
        if support.label == "experimental":
            reasons.append(f"experimental: {reason}")
    return "".join(f"; {reason}" for reason in dict.fromkeys([*reasons, *conditions]))


def _nuisance_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    if is_augmented_trial(_result):
        return _augmented_trial_item("nuisance_models", report)
    if is_continuous_survival(_result):
        return _continuous_survival_item("nuisance_models", report)
    if is_continuous_longitudinal(_result):
        return _continuous_longitudinal_item("nuisance_models", report)
    findings = tuple(getattr(report, "findings", ()))
    if isinstance(report, LongitudinalNuisanceDiagnostics):
        finite = [row.loss for row in report.rows if np.isfinite(row.loss)]
        if not finite:
            return AssessmentItem(
                "nuisance_models",
                AssessmentStatus.WARNING,
                "no finite longitudinal nuisance loss is available",
                ("inspect result.diagnostics.nuisance_models()",),
            )
        detail = f"{len(finite)} longitudinal nuisance loss value(s) are available"
        if report.omissions:
            detail += f"; {len(report.omissions)} role omission(s) are recorded"
        if findings:
            detail += "; " + "; ".join(findings)
        # The note a point-treatment report carries for the same status. The longitudinal
        # report publishes no spread and holds no status, so the note is read off the
        # result here. An interpreter called without a result adds none.
        status = "influence_curve" if _result is None else _result.inference_status
        if is_labelled(status):
            detail += f"; {status_record(status).assessment_note}"
        elif _result is not None:
            # A parameter status sits beside an inferential fit status, so it is read per
            # estimate: the note names how many parameters carry it.
            flagged: dict[str, int] = {}
            for estimate in _result.estimates.values():
                if is_labelled(estimate.inference):
                    flagged[estimate.inference] = flagged.get(estimate.inference, 0) + 1
            for flagged_status, count in flagged.items():
                detail += f"; {count} parameter(s): {status_record(flagged_status).assessment_note}"
        if report.n_repeats > 1:
            detail += f"; the rows describe {format_draw(report.reported_repeat, report.n_repeats)}"
            finite_spread = [
                row for row in report.repeat_spread if np.isfinite(row.ratio_to_standard_error)
            ]
            if finite_spread:
                largest = max(finite_spread, key=lambda row: row.ratio_to_standard_error)
                ratio_name = spread_name(
                    "sd/se", "influence_curve" if _result is None else _result.inference_status
                )
                detail += (
                    f"; split spread for {len(report.repeat_spread)} parameter(s) across "
                    f"{report.n_repeats} draws; largest {ratio_name} "
                    f"{largest.ratio_to_standard_error:.3g} for {largest.estimand}"
                )
    else:
        facts = [
            "; ".join(findings)
            if findings
            else f"{len(getattr(report, 'models', ()))} nuisance model report(s) are available"
        ]
        n_repeats = int(getattr(report, "n_repeats", 1))
        selection = getattr(report, "selection", None)
        if selection is not None:
            # The artifact says what it is. Discriminating a selector from an
            # outcome-adaptive fit here as well is what let this line and the one in
            # `NuisanceDiagnostics.summary` drift into two spellings of one fact.
            reported = int(getattr(report, "reported_repeat", REPORTED_DRAW))
            draw = f" on {format_draw(reported, n_repeats)}" if n_repeats > 1 else ""
            facts.append(f"{selection.describe()}{draw}")
        elif getattr(report, "selection_omission", None) is not None:
            facts.append(f"C-TMLE selection unavailable: {report.selection_omission}")
        # The report's own note, which is keyed on the declared inference status and not
        # on the selection artifact: the outcome-adaptive path has one of those too and
        # has a status of its own.
        note = getattr(report, "inference_note", None)
        if note is not None:
            facts.append(note)
        spread = tuple(getattr(report, "repeat_spread", ()))
        if spread:
            # The name the report's own table heads the column with.
            ratio = spread_name("sd/se", getattr(report, "inference", "influence_curve"))
            finite_rows: list[Any] = [
                row for row in spread if np.isfinite(row.ratio_to_standard_error)
            ]
            if finite_rows:
                largest_row = max(finite_rows, key=lambda row: row.ratio_to_standard_error)
                facts.append(
                    f"split spread for {len(spread)} parameter(s) across "
                    f"{n_repeats} draws; largest {ratio} "
                    f"{largest_row.ratio_to_standard_error:.3g} for {largest_row.estimand}"
                )
            else:
                facts.append(
                    f"split spread for {len(spread)} parameter(s) across "
                    f"{n_repeats} draws; {ratio} unavailable"
                )
        spread_omission = getattr(report, "repeat_spread_omission", None)
        if n_repeats > 1 and spread_omission is not None:
            # Guarded on the draw count for the reason `NuisanceDiagnostics.summary` is:
            # the one-draw reason is the ordinary state and states nothing a reader of an
            # ordinary fit needs.
            facts.append(f"split spread unavailable: {spread_omission}")
        detail = "; ".join(facts)
    detail += _experimental_note(_result)
    return AssessmentItem(
        "nuisance_models",
        AssessmentStatus.WARNING if findings else AssessmentStatus.COMPLETED,
        detail,
        ("inspect result.diagnostics.nuisance_models()",) if findings else (),
    )


def _correction_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    if is_augmented_trial(_result):
        return _augmented_trial_item("corrections", report)
    identity = [abs(float(row.residual)) for row in report.rows if np.isfinite(row.residual)]
    magnitude = [abs(float(row.reported)) for row in report.rows]
    detail = (
        f"contract={report.contract}; maximum identity residual "
        f"{max(identity, default=float('nan')):.3g}; maximum reported correction magnitude "
        f"{max(magnitude, default=float('nan')):.3g}"
    )
    return AssessmentItem(
        "corrections",
        AssessmentStatus.PASSED if report.passed else AssessmentStatus.FAILED,
        detail,
        () if report.passed else ("inspect result.diagnostics.corrections()",),
    )


def _finite(value: Any) -> bool:
    """True when a cell carries a number a range or a baseline can use."""
    return value is not None and bool(np.isfinite(value))


def _range(values: Sequence[Any]) -> tuple[float, float] | None:
    finite = [float(value) for value in values if _finite(value)]
    return (min(finite), max(finite)) if finite else None


def _format_range(values: tuple[float, float] | None) -> str:
    return "no finite values" if values is None else f"[{values[0]:.4g}, {values[1]:.4g}]"


def _alias_rows(aliases: Sequence[Any]) -> dict[str, list[int]]:
    """Row positions of each parameter, keyed by alias in first-seen order."""
    groups: dict[str, list[int]] = {}
    for index, value in enumerate(aliases):
        groups.setdefault(str(value), []).append(index)
    return groups


def _format_alias_ranges(ranges: Mapping[str, tuple[float, float] | None]) -> str:
    """One comma-separated ``alias [low, high]`` list, in the order the mapping holds."""
    return ", ".join(f"{alias} {_format_range(value)}" for alias, value in ranges.items())


def _evaluated_bound_detail(payload: Mapping[str, Sequence[Any]]) -> str:
    """Describe the one-dimensional point grid or two-dimensional cumulative grid."""

    if "lower_bound" not in payload or "upper_bound" not in payload:
        bounds = _range(payload.get("bound", payload.get("g_bound", ())))
        return f"evaluated lower bounds {_format_range(bounds)}"
    pairs: list[tuple[float, float]] = []
    for lower, upper in zip(payload["lower_bound"], payload["upper_bound"], strict=True):
        pair = (float(lower), float(upper))
        if pair not in pairs:
            pairs.append(pair)
    rendered = ", ".join(f"({lower:.4g}, {upper:.4g})" for lower, upper in pairs)
    return f"evaluated cumulative bound pairs [{rendered}]"


def _truncation_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    payload = _frame_payload(report)
    evaluated = _evaluated_bound_detail(payload)
    psi = payload.get("psi", payload.get("estimate", ()))
    aliases = payload.get("estimand")
    if not aliases:
        detail = f"{evaluated}; estimate range {_format_range(_range(psi))}"
    else:
        groups = _alias_rows(aliases)
        deltas = payload.get("delta_from_fitted")
        markers = payload.get("is_fitted_bound")
        # One signed range for each parameter, against that parameter's own fitted
        # estimate.  The maximum absolute movement is the larger endpoint's magnitude, so
        # reporting the signed range keeps the direction and loses nothing.  The fitted
        # estimate and the fitted pair stay columns of the retained frame, and
        # ``result.psi(name)`` returns the first: this row presents the movement on one
        # scale rather than reprinting the curve.
        scale = f"{len(groups)} parameter(s) over {evaluated}"
        if deltas is None:
            movement = _format_alias_ranges(
                {alias: _range([psi[index] for index in rows]) for alias, rows in groups.items()}
            )
            detail = f"{scale}; estimate range: {movement}"
        else:
            movement = _format_alias_ranges(
                {alias: _range([deltas[index] for index in rows]) for alias, rows in groups.items()}
            )
            detail = f"{scale}; signed movement from the fitted estimate: {movement}"
        if markers is not None:
            # An explicit ``bounds=`` grid keeps its cardinality, so it can omit a
            # parameter's fitted pair.  A count says how many curves start away from the
            # estimate the fit reported.  A missing column says nothing either way, so the
            # clause is written only when the markers are there to read.  The deltas are a
            # separate column, so the markers decide this clause on their own.
            omitted = sum(
                not any(bool(markers[index]) for index in rows) for rows in groups.values()
            )
            if omitted:
                detail += f"; fitted pair not evaluated for {omitted} of {len(groups)}"
    return AssessmentItem(
        "truncation_curve",
        AssessmentStatus.COMPLETED,
        detail,
    )


def _learners_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    """A learner assessment's row: its findings, which never certify a learner."""
    if report.plan_only:
        return AssessmentItem(
            "learners",
            AssessmentStatus.COMPLETED,
            f"planned {report.planned_refits} refits; nothing was run"
            + (f". {report.cost}" if getattr(report, "cost", None) else ""),
        )
    flagged = [check.name for check in report.checks if check.flagged]
    unread = [
        f"{check.name} {check.status}"
        for check in report.checks
        if check.status in ("failed", "refused")
    ]
    tail = f"; not read: {', '.join(unread)}" if unread else ""
    if flagged or unread:
        # A finding is a reading to act on, never a verdict that a learner fails.
        found = f"findings on {', '.join(flagged)}" if flagged else "no finding"
        return AssessmentItem(
            "learners",
            AssessmentStatus.WARNING,
            f"{found}{tail}; read the checks' notes",
        )
    return AssessmentItem(
        "learners",
        AssessmentStatus.COMPLETED,
        f"{len(report.checks)} check(s) read; no finding",
    )


def _refute_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    # Imported here because the validation package imports this module.
    from .validation._refute_summary import _fail_only_kind

    failed = [test.name for test in report.tests if test.passed is False]
    if failed:
        return AssessmentItem(
            "refute",
            AssessmentStatus.FAILED,
            f"failed tests {failed}; inspect their retained draws",
            tuple(f"inspect result.diagnostics.refute().draws_frame({name!r})" for name in failed),
        )
    open_tests = [test for test in report.tests if test.passed is None]
    # A fail-only check reports a confident fail or nothing, so it is never "descriptive" and
    # never counts toward "all passed".
    quiet = [test.name for test in open_tests if test.fail_only]
    withheld = [test for test in open_tests if not test.fail_only and _fail_only_kind(test)]
    descriptive = [test.name for test in open_tests if not _fail_only_kind(test)]
    parts = []
    if quiet:
        parts.append(
            f"fail-only tests {quiet} found no reading confidently outside its band; "
            "they never report a pass"
        )
    for test in withheld:
        reason = test.withheld or "no calibration covers this kind of fit"
        parts.append(
            f"the {test.name} test reports a confident fail or nothing, and gives neither "
            f"here because {reason}"
        )
    if descriptive:
        parts.append(
            f"descriptive tests {descriptive} state no verdict: no registered calibration "
            "covers this fit; read their statistics and scope sentences"
        )
    if parts:
        return AssessmentItem("refute", AssessmentStatus.COMPLETED, "; ".join(parts))
    return AssessmentItem("refute", AssessmentStatus.PASSED, "all refutation tests passed")


def _omitted_item(
    report: Any, _result: Any, arguments: Mapping[str, Any] | None = None
) -> AssessmentItem:
    """Interpret one omitted-confounding bound, and say which strengths produced it.

    The bound is a statement about an assumed confounder, so a reader who did not choose
    ``cf_y`` and ``cf_d`` has to be told that the library did.  The prefix is written here
    rather than by the combined report because it is a fact about *this* operation, and a
    name-matching branch in generic routing machinery is what the declaration tables exist
    to remove.

    ``arguments=None`` means the caller's choices are unknown rather than absent, so the
    row claims no provenance.  ``run_all`` always passes the mapping it cleared, so only a
    direct call reaches that case.
    """
    spans = report.lower <= report.null_hypothesis <= report.upper
    defaults = [] if arguments is None else [n for n in ("cf_y", "cf_d") if n not in arguments]
    provenance = ""
    benchmark = None if arguments is None else arguments.get("benchmark")
    if benchmark is not None:
        provenance = f"at the strengths of the benchmark against {list(benchmark.covariates)}; "
    elif defaults:
        provenance = (
            "at the default strengths; "
            if len(defaults) == 2
            else f"at the default {defaults[0]} strength; "
        )
    return AssessmentItem(
        "omitted_confounding",
        AssessmentStatus.WARNING if spans else AssessmentStatus.COMPLETED,
        f"{provenance}"
        f"cf_y={report.cf_y:.3g}, cf_d={report.cf_d:.3g}, rho={report.rho:.3g}; "
        f"bias-adjusted interval [{report.lower:.4g}, {report.upper:.4g}]",
        () if not spans else ("inspect the retained omitted-confounding bounds",),
    )


def _limit_reason(causes: LimitCauses | None, instrument: str, level: float) -> str:
    """Why a sensitivity limit is descriptive, as one clause that names every cause."""
    from .validation._interpretation import limit_cause_clauses

    clauses = [] if causes is None else limit_cause_clauses(causes, instrument, level)
    if causes is None or causes.configuration or not clauses:
        clauses.insert(0, "no coverage evidence covers this configuration")
    return "; ".join(clauses)


def _robustness_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    # ``robustness_value`` keys its limit value through ``spread_name`` and names a
    # non-inferential status in the report itself, so a saved report reads the same name
    # and prints the same noun with no fit at hand.
    # Imported here because the sensitivity module imports this one.
    from .sensitivity.omitted_variable import _UNREACHABLE_RV

    status = report.get("inference", "influence_curve")
    point = (
        f"point robustness value unavailable: {_UNREACHABLE_RV}"
        if report["rv"] is None
        else f"point robustness value {report['rv']:.4g}"
    )
    if "limit_refusal" in report:
        return AssessmentItem(
            "robustness_value",
            AssessmentStatus.COMPLETED,
            f"{point}; no confidence-limit value: {report['limit_refusal']}",
        )
    limit_value = report[spread_name("rva", status)]
    limit_detail = (
        f"unavailable: {_UNREACHABLE_RV}" if limit_value is None else f"{limit_value:.4g}"
    )
    noun = spread_name("confidence-limit value", status)
    detail = f"{point}; {noun} {limit_detail}"
    if report.get("limit_licensed") is False:
        detail += (
            f"; the {noun} is descriptive: "
            f"{_limit_reason(report.causes, 'ovb_limit', report.level)}"
        )
    return AssessmentItem("robustness_value", AssessmentStatus.COMPLETED, detail)


def _elements_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    return AssessmentItem(
        "elements",
        AssessmentStatus.COMPLETED,
        f"sigma2={report.sigma2:.4g}, nu2={report.nu2:.4g}, max_bias={report.max_bias:.4g}",
    )


def _contour_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    payload = _frame_payload(report)
    return AssessmentItem(
        "contour",
        AssessmentStatus.COMPLETED,
        f"grid {len(set(payload['cf_d']))} x {len(set(payload['cf_y']))}; "
        f"cf_d range {_format_range(_range(payload['cf_d']))}; "
        f"cf_y range {_format_range(_range(payload['cf_y']))}; "
        f"value range {_format_range(_range(payload['value']))}; inspect the retained frame",
    )


def _benchmark_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    return AssessmentItem(
        "benchmark",
        AssessmentStatus.COMPLETED,
        f"covariates={report.covariates}; cf_y={report.cf_y:.3g}, cf_d={report.cf_d:.3g}, "
        f"rho={report.rho:.3g}, delta_psi={report.delta_psi:.4g}",
    )


def _conditioning_population(report: Any) -> tuple[float | None, float | None, bool]:
    """The conditioning arm's smallest and unperturbed share, and whether it collapsed.

    A surface whose target population is ``"perturbed_treatment_group"`` rebuilds its ATT
    or ATC population in every cell, so a cell can move because its population changed and
    not because a confounding path opened.  A one-line report that gives only the movement
    hides that third channel.

    **The collapse rule.**  The anchor cell perturbs nothing, so its
    ``target_population_fraction`` is the unperturbed share of the conditioning arm.  A
    surface has collapsed when its smallest cell keeps **less than half** of that anchor
    share.  The rule is relative to the fit's own anchor rather than an absolute cut, so a
    study whose treated arm is a tenth of the sample is not warned about for that alone;
    the constant is the half, which names "most of the group is gone" and is not tuned to
    any dataset.  A surface that averages over its baseline population never collapses,
    because every cell reports a fraction of one.

    **Every cell, not every successful cell.**  The cell that collapses hardest is the one
    whose conditioning arm emptied, and that cell fails: its refit raises
    :exc:`~cleverly.exceptions.DataError` because the arm keeps no positive-weight row.
    ``simulated_confounding`` records ``target_population_fraction`` from the perturbed
    treatment *before* it refits, so a failed cell still carries the fraction that explains
    the failure.  A minimum over ``successful_cells`` therefore drops exactly the collapse
    this rule exists to name, and where only the anchor survives it reports the anchor
    against itself.  The minimum below runs over every cell that recorded a fraction.  A
    cell that failed before the surface built its treatment records ``None`` and is
    skipped, because it measured no population.

    Parameters
    ----------
    report : Any
        A :class:`~cleverly.sensitivity.SimulatedConfoundingResult`.

    Returns
    -------
    tuple of (float or None, float or None, bool)
        The smallest recorded cell fraction, the anchor fraction, and whether the
        conditioning population collapsed.
    """
    fractions = [
        cell.target_population_fraction
        for cell in report.cells
        if cell.target_population_fraction is not None
    ]
    from .sensitivity.simulated_confounding import _is_anchor

    anchor = next(
        (
            cell.target_population_fraction
            for cell in report.cells
            if _is_anchor(cell.treatment_strength, cell.outcome_strength)
        ),
        None,
    )
    minimum = min(fractions, default=None)
    collapsed = (
        report.population == "perturbed_treatment_group"
        and minimum is not None
        and anchor is not None
        and minimum < 0.5 * anchor
    )
    return minimum, anchor, collapsed


def _simulated_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    movements = [
        abs(float(cell.displacement))
        for cell in report.successful_cells
        if cell.displacement is not None
    ]
    corner = report.cells[-1].induced_treatment_association if report.cells else None
    minimum, anchor, collapsed = _conditioning_population(report)
    detail = (
        f"maximum successful displacement {max(movements, default=float('nan')):.4g}; "
        f"movement scale {report.movement_scale}; "
        f"failed cells {len(report.failures)}; corner association {corner}; "
        + "; ".join(report.population_lines())
        + f"; minimum target population fraction {_format_fraction(minimum)}"
        + f" against anchor {_format_fraction(anchor)}"
    )
    advice = []
    if report.failures:
        advice.append("inspect the retained cell failures")
    if collapsed:
        advice.append(
            "read target_population_fraction beside the movement; the conditioning group "
            "keeps under half its unperturbed share, so part of the movement is a change "
            "of population"
        )
    return AssessmentItem(
        "simulated_confounding",
        AssessmentStatus.WARNING if report.failures or collapsed else AssessmentStatus.COMPLETED,
        detail,
        tuple(advice),
    )


def _format_fraction(value: float | None) -> str:
    """Render one population fraction, or name its absence.

    Parameters
    ----------
    value : float or None
        A conditioning-arm share, or ``None`` when no cell recorded one.

    Returns
    -------
    str
        The share to four significant figures, or ``"n/a"``.
    """
    return "n/a" if value is None else f"{value:.4g}"


def _evalue_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    detail = (
        f"point={report.point:.4g}, limit={report.limit:.4g}, source scale={report.scale}; "
        + ("approximate conversion" if report.approximate else "exact risk-ratio branch")
    )
    if report.limit == 1.0:
        detail += "; the interval already includes the null"
    if getattr(report, "bias_factor", "single") == "per_arm_product":
        detail += "; a bounding factor per arm, so both E-values invert sqrt(RR)"
    if getattr(report, "limit_descriptive", False):
        reading = report.limit_reading
        reason = _limit_reason(reading.causes, "evalue_limit", report.level)
        detail += f"; the limit is descriptive: {reason}"
    truncated = getattr(report, "truncated_bound", None)
    if truncated is not None:
        # The reported lower bound is the boundary of the parameter space, not a converted
        # confidence limit.  A row that shows only ``point`` and ``limit`` would hide that.
        detail += f"; the lower risk-ratio bound is truncated at 0 from {float(truncated):.4g}"
    return AssessmentItem("evalue", AssessmentStatus.COMPLETED, detail)


def _missingness_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    payload = _frame_payload(report)
    psi = payload["psi"]
    facts = [f"gamma range {_format_range(_range(payload['gamma']))}"]
    aliases = payload.get("estimand")
    if not aliases:
        facts.append(f"estimate range {_format_range(_range(psi))}")
    else:
        # The frame holds one row for each ``(gamma, estimand)`` pair, so a pooled minimum
        # and maximum can belong to two different parameters and describe neither.  The
        # ``gamma == 0`` row is the estimate the fit itself reported, which makes it the
        # baseline the tilted rows move away from.
        groups = _alias_rows(aliases)
        markers = payload.get("is_mar")
        # ``missingness_tilt`` drops an untiltable estimand from the default sweep, so the
        # count is what tells a reader that the curve covers fewer parameters than the fit.
        facts.append(f"{len(groups)} parameter(s)")
        if markers is None:
            # A missing column says nothing about which row the fit itself reported, so
            # the row states the levels it can read and claims no baseline.  Inferring an
            # absent baseline here would deny a retained ``gamma == 0`` row.
            levels = {
                alias: _range([psi[index] for index in rows]) for alias, rows in groups.items()
            }
            facts.append(f"estimate range: {_format_alias_ranges(levels)}")
        else:
            movement: dict[str, tuple[float, float] | None] = {}
            unavailable: dict[str, tuple[float, float] | None] = {}
            for alias, rows in groups.items():
                # A marked row whose estimate is not finite is no more usable as a
                # baseline than an absent one, and every delta taken from it is not
                # finite.  Both cases report the level instead.
                baseline = next(
                    (index for index in rows if bool(markers[index]) and _finite(psi[index])),
                    None,
                )
                if baseline is None:
                    # The default grid contains zero, but an explicit ``gamma=`` grid need
                    # not.  The row then reports the level it has and names what is
                    # missing, rather than treating one tilted estimate as the estimate the
                    # fit made.
                    unavailable[alias] = _range([psi[index] for index in rows])
                else:
                    mar = float(psi[baseline])
                    movement[alias] = _range([psi[index] - mar for index in rows])
            if movement:
                ranges = _format_alias_ranges(movement)
                facts.append(f"signed movement from the MAR estimate: {ranges}")
            if unavailable:
                ranges = _format_alias_ranges(unavailable)
                facts.append(f"no MAR estimate retained; estimate range: {ranges}")
    return AssessmentItem("missingness", AssessmentStatus.COMPLETED, "; ".join(facts))


def _tipping_qualification(claim: TippingClaim, *, crossed: bool) -> str:
    """Why the limits an interval tipping search read are descriptive, as one clause."""
    if claim.studied is None or claim.causes is None:
        follows = (
            "the confidence limit it follows is"
            if crossed
            else "the confidence limits the search read are"
        )
        return f"; {follows} descriptive: no coverage evidence covers this configuration"
    from ._summary import distinct_texts
    from .validation._interpretation import (
        CROWDING_CLAUSES,
        TILT_NARROW,
        WIDTH_CLAUSES,
        level_texts,
    )

    studied, causes = claim.studied, claim.causes
    gammas = studied.gammas or ()
    levels = studied.levels or ()
    texts = distinct_texts((*claim.span, *gammas))
    measured = ", ".join(texts[value] for value in gammas)
    reasons = []
    if causes.level:
        reasons.append(
            f"it measured {level_texts(levels)} limits and not "
            f"{level_texts([claim.level], beside=levels)}"
        )
    if causes.width is not None:
        reasons.append(WIDTH_CLAUSES[causes.width].format(narrow=TILT_NARROW))
    if causes.crowding is not None:
        reasons.append(CROWDING_CLAUSES[causes.crowding])
    if causes.outside:
        reasons.append(f"it covers no gamma outside {texts[gammas[0]]} to {texts[gammas[-1]]}")
    if causes.between:
        reasons.append(
            f"it measured gamma {measured} only, and a gamma between them is covered only when "
            "the estimate itself is supported"
        )
    low, high = claim.span
    return (
        f"; this reads the confidence limits at gamma {texts[low]} to {texts[high]}, which are "
        f"descriptive because the study does not cover all of them: {'; '.join(reasons)}"
    )


def _tipping_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    from .sensitivity.missingness import tipping_null

    # The null the call searched, by the resolver the call reads, so the report cannot name
    # a different one.
    null = tipping_null(_result, _arguments.get("estimand"), _arguments.get("null_hypothesis"))
    shown = "the null" if null is None else f"{null:g}"
    search = _arguments.get("search", (-8.0, 8.0))
    lower, upper = search
    detail = (
        f"no crossing of {shown} in [{float(lower):g}, {float(upper):g}]"
        if report is None
        else f"tipping gamma {float(report):.4g} (null {shown})"
    )
    if _arguments.get("use_ci"):
        from .sensitivity.missingness import tipping_claim

        claim = tipping_claim(
            _result,
            _arguments.get("estimand"),
            None if report is None else float(report),
            search,
            directed=_arguments.get("arm_gamma") is not None,
        )
        if claim is not None and not claim.reading.licensed:
            detail += _tipping_qualification(claim, crossed=report is not None)
    return AssessmentItem("tipping_gamma", AssessmentStatus.COMPLETED, detail)


def _marginal_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    from .sensitivity._summaries import gamma_texts

    rows = report.rows
    texts = gamma_texts(report)
    facts = [
        f"{report.estimand} bounds at gamma={texts[rows[-1].gamma]}: "
        f"[{rows[-1].lower:.4g}, {rows[-1].upper:.4g}]",
        f"{len(rows)} gamma value(s)",
    ]
    if report.null is not None:
        breakdown = None if report.breakdown is None else texts[report.breakdown]
        facts.append(f"breakdown gamma {breakdown}")
    return AssessmentItem("marginal_bounds", AssessmentStatus.COMPLETED, "; ".join(facts))


def _curve_calibration_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    # A point reading: no interval and no derived cutoff, so no row can pass or fail it.
    detail = (
        f"out-of-fold calibration slope {report.slope:.3g} and intercept "
        f"{report.intercept:.3g} on the {report.scale} scale over {report.n_folds} folds; "
        "point readings"
    )
    return AssessmentItem("calibration", AssessmentStatus.COMPLETED, detail)


def _curve_risk_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    curve = report.risks["curve"]
    others = ", ".join(
        f"{name} {value - curve:+.3g}" for name, value in report.risks.items() if name != "curve"
    )
    detail = (
        f"out-of-fold doubly robust risk of the curve {curve:.4g}; each comparator minus the "
        f"curve: {others}; point readings"
    )
    if report.omitted:
        detail += f"; {report.omitted}"
    return AssessmentItem("risk_comparison", AssessmentStatus.COMPLETED, detail)


def _curve_stability_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    from ._curve_assessment import STABILITY_WARNING

    detail = (
        f"relative SD {report.relative_sd:.3g} across {len(report.seeds)} split seeds; "
        f"alternative basis: {report.alternative}"
    )
    if report.alternative_relative_sd is not None:
        detail += f" (relative change {report.alternative_relative_sd:.3g})"
    if not report.warning:
        return AssessmentItem("stability", AssessmentStatus.COMPLETED, detail)
    return AssessmentItem(
        "stability",
        AssessmentStatus.WARNING,
        f"{detail}; the relative SD exceeds {STABILITY_WARNING:g}",
        ("inspect curve.diagnostics.stability() and the alternative basis",),
    )


def _modifier_stability_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    full = report.risks["(none)"]
    changes = ", ".join(
        f"{name} {value - full:+.3g}" for name, value in report.risks.items() if name != "(none)"
    )
    detail = (
        f"out-of-fold risk {full:.4g} with every modifier; change without each: {changes}; "
        "point readings"
    )
    return AssessmentItem("modifier_stability", AssessmentStatus.COMPLETED, detail)


def _targeting_item(
    report: Any, _result: Any, _arguments: Mapping[str, Any] = _NO_ARGUMENTS
) -> AssessmentItem:
    area = report.area("autoc")
    interval = (
        "interval withheld"
        if not np.isfinite(float(area["lower"]))
        else f"interval [{area['lower']:.3g}, {area['upper']:.3g}]"
    )
    detail = (
        f"AUTOC {area['estimate']:.3g} ({interval}) of the curve refit on {report.n_train} "
        f"rows and evaluated on {report.n_eval}; {report.status}"
    )
    return AssessmentItem("targeting_curve", AssessmentStatus.COMPLETED, detail)


#: How each operation's own report becomes one report row.
#:
#: The third argument is what the caller supplied for that operation.  An interpreter that
#: has to say how its answer was parameterized reads it here, so that the combined report
#: keeps no branch on an operation name.
#:
#: Internal routing rather than a caller surface: the values take report objects this module
#: builds, so it is deliberately absent from ``__all__``.
INTERPRETERS: dict[str, Callable[[Any, Any, Mapping[str, Any]], AssessmentItem]] = {
    "score_equations": _score_item,
    "support": _support_item,
    "nuisance_models": _nuisance_item,
    "corrections": _correction_item,
    "truncation_curve": _truncation_item,
    "refute": _refute_item,
    "learners": _learners_item,
    "omitted_confounding": _omitted_item,
    "robustness_value": _robustness_item,
    "elements": _elements_item,
    "contour": _contour_item,
    "benchmark": _benchmark_item,
    "simulated_confounding": _simulated_item,
    "evalue": _evalue_item,
    "missingness": _missingness_item,
    "tipping_gamma": _tipping_item,
    "marginal_bounds": _marginal_item,
    # The readings only an effect curve declares (``CURVE_OPERATIONS``).
    "calibration": _curve_calibration_item,
    "risk_comparison": _curve_risk_item,
    "stability": _curve_stability_item,
    "modifier_stability": _modifier_stability_item,
    "targeting_curve": _targeting_item,
}


@dataclass(frozen=True)
class CandidateReports(Mapping[str, Any]):
    """One operation's report for each candidate of an exposure-ranking run.

    A read-only mapping from candidate to that candidate's own report, in candidate order.
    Each report is what ``result.fits[candidate]`` returns for the same call, with that
    fit's own estimate and unadjusted interval, not the multiplicity-adjusted test.

    Parameters
    ----------
    operation : str
        The operation that produced the reports.
    reports : mapping of str to Any
        Each candidate's report.
    backend : str or None
        The dataframe library :meth:`to_frame` returns.
    """

    operation: str
    reports: Mapping[str, Any]
    backend: str | None = None

    def __getitem__(self, candidate: str) -> Any:
        return self.reports[candidate]

    def __iter__(self) -> Iterator[str]:
        return iter(self.reports)

    def __len__(self) -> int:
        return len(self.reports)

    def to_frame(self) -> Any:
        """Every candidate's table, stacked under a leading ``candidate`` column.

        Returns
        -------
        dataframe
            Each candidate's rows in candidate order. A column one candidate's table lacks
            reads missing on its rows.

        Raises
        ------
        CapabilityError
            If some candidate's report has no table, such as the number ``tipping_gamma``
            returns; read it from the mapping instead.
        """
        tables = {}
        for candidate, report in self.reports.items():
            if not callable(getattr(report, "to_frame", None)):
                raise CapabilityError(
                    f"candidate {candidate!r}'s {self.operation} report has no table.",
                    reason=RefusalReason.API_REDIRECTION,
                    alternative=f"Read it as reports[{candidate!r}].",
                )
            tables[candidate] = _frame_payload(report.to_frame())
        columns = list(dict.fromkeys(name for table in tables.values() for name in table))
        payload: dict[str, list[Any]] = {"candidate": []}
        payload.update({name: [] for name in columns if name != "candidate"})
        for candidate, table in tables.items():
            rows = len(next(iter(table.values()), ()))
            payload["candidate"].extend([candidate] * rows)
            for name in payload:
                if name != "candidate":
                    payload[name].extend(table.get(name, [None] * rows))
        return emit_frame(payload, backend=self.backend)

    def __repr__(self) -> str:
        from ._summary import short_repr

        return short_repr(
            "CandidateReports", [("operation", self.operation), ("candidates", len(self))]
        )


#: How a composed exposure-ranking row reads its candidates' statuses: the first status of
#: this order that any candidate reached.  A failure outranks a warning, a verdict outranks
#: a descriptive reading, and any reading outranks an omission.
_CANDIDATE_STATUS_ORDER: tuple[AssessmentStatus, ...] = (
    AssessmentStatus.FAILED,
    AssessmentStatus.WARNING,
    AssessmentStatus.PASSED,
    AssessmentStatus.COMPLETED,
    *_SUMMARY_OMISSION_ORDER,
)


def _combined_candidate_item(operation: str, items: Mapping[str, AssessmentItem]) -> AssessmentItem:
    """One row for an operation read on every candidate, named after the candidates.

    The status is the first of :data:`_CANDIDATE_STATUS_ORDER` that any candidate reached.
    The detail names each candidate whose row asks for attention, or every candidate when
    none does, and the next steps are the candidates' own, each once.
    """
    status = next(
        status
        for status in _CANDIDATE_STATUS_ORDER
        if any(item.status is status for item in items.values())
    )
    flagged = {name: item for name, item in items.items() if item.status in _ATTENTION}
    shown = flagged or items
    detail = "; ".join(f"{name}: {item.detail}" for name, item in shown.items())
    return AssessmentItem(
        operation,
        status,
        detail,
        _distinct_steps(list(items.values())),
    )


def _pre_node_learner_item(record: Mapping[str, Any]) -> AssessmentItem:
    """The nuisance row of one node's pre-node learners: its retention factors and regressions.

    A Super Learner fit that dropped a candidate, or whose ensemble risk is not finite, asks
    for attention; a learner that is not a Super Learner records no diagnostics.
    """
    fits = [
        (s, role, diagnostics)
        for s, entry in record.items()
        for role in ("retention_learners", "competing_learners", "regression_learners")
        for diagnostics in entry[role]
    ]
    problems = [
        f"{s} {role.split('_')[0]}: "
        + (
            f"candidate(s) {list(diagnostics.failed)} failed"
            if diagnostics.failed
            else "ensemble risk is not finite"
        )
        for s, role, diagnostics in fits
        if diagnostics.failed or not np.isfinite(diagnostics.ensemble_cv_risk)
    ]
    if problems:
        return AssessmentItem(
            "nuisance_models",
            AssessmentStatus.WARNING,
            "pre-node learners: " + "; ".join(problems),
            ("inspect result.nuisance_report()",),
        )
    detail = (
        f"{len(fits)} pre-node Super Learner fit(s) are reported"
        if fits
        else "the pre-node learners are not Super Learners and record no diagnostics"
    )
    return AssessmentItem("nuisance_models", AssessmentStatus.COMPLETED, detail)


def _pre_node_support_item(smallest: float, floor: float) -> AssessmentItem:
    """The support row of one node's retention before it, against the ``g_bounds`` floor."""
    detail = f"smallest retention before the node {smallest:.3g}"
    if smallest <= floor * (1.0 + 1e-12):
        return AssessmentItem(
            "support",
            AssessmentStatus.WARNING,
            f"{detail}, at the g_bounds floor {floor:.3g}: the inverse retention is truncated",
            ("inspect result.support_report()",),
        )
    return AssessmentItem("support", AssessmentStatus.COMPLETED, detail)


def _blip_weight_item(result: Any) -> AssessmentItem:
    """The nuisance row of a blip projection's inverse-weight members, read in one family."""
    from .validation._weight_calibration import weight_finding
    from .validation._weight_longitudinal import blip_weight_reading

    reading = blip_weight_reading(result)
    findings = [weight_finding(test, reading.level) for test in reading.tests if test.finding]
    if findings:
        return AssessmentItem(
            "nuisance_models",
            AssessmentStatus.WARNING,
            "; ".join(findings),
            ("inspect inverse_weight_calibration(result)",),
        )
    tested = sum(1 for test in reading.tests if test.tested)
    return AssessmentItem(
        "nuisance_models",
        AssessmentStatus.COMPLETED,
        f"{tested} inverse-weight member(s) tested in a family of {reading.family_size}, "
        "no finding",
    )


def _blip_item(
    operation: str, report: Any, result: Any, arguments: Mapping[str, Any]
) -> AssessmentItem:
    """The combined-report row of one blip projection diagnostic.

    The support and nuisance reports hold one node fit's report per declared node, and each
    is read by the longitudinal interpreter against that node's fit, then combined as the
    candidates of an exposure ranking are.  A node with a pre-node stage adds a candidate:
    its retention against the ``g_bounds`` floor for support, its retention and stage-B
    learners for the nuisance models.  The score report is one frame over every node.
    """
    interpret = INTERPRETERS[operation]
    if operation in ("support", "nuisance_models"):
        items: dict[str, AssessmentItem] = {}
        floor = float(result.config.g_bounds[0])
        for (label, entry), fit in zip(report.items(), result._node_fits, strict=True):
            if operation == "support":
                items[label] = interpret(entry["diagnostics"], fit, arguments)
                if "smallest_retention" in entry:
                    items[f"{label} pre-node"] = _pre_node_support_item(
                        float(entry["smallest_retention"]), floor
                    )
            else:
                items[label] = interpret(entry["stage_a"], fit, arguments)
                if entry["pre_node"]:
                    items[f"{label} pre-node"] = _pre_node_learner_item(entry["pre_node"])
        if operation == "nuisance_models":
            items["inverse weights"] = _blip_weight_item(result)
        return _combined_candidate_item(operation, items)
    if operation == "score_equations":
        payload = _frame_payload(report)
        scores = np.abs(np.asarray(payload["score"], dtype=float))
        tolerance = np.asarray(payload["tolerance"], dtype=float)
        passed = bool(np.all(np.asarray(payload["passed"], dtype=bool)))
        worst = float(np.max(scores / tolerance)) if scores.size else float("nan")
        detail = f"{scores.size} score row(s); worst abs(score) / tol = {worst:.3g}"
        if passed:
            return AssessmentItem(operation, AssessmentStatus.PASSED, detail)
        return AssessmentItem(
            operation,
            AssessmentStatus.FAILED,
            detail,
            ("inspect result.diagnostics.score_equations()",),
        )
    return interpret(report, result, arguments)


def _interpreted(
    operation: str, report: Any, result: Any, arguments: Mapping[str, Any]
) -> AssessmentItem:
    """The combined-report row of one operation's report.

    An exposure-ranking run reads each candidate's report against that candidate's fit in
    its own pass (:mod:`cleverly._exposure_ranking_assessment`), so this reads one fit.
    """
    if getattr(result, "assessment_family", None) == "blip":
        return _blip_item(operation, report, result, arguments)
    return INTERPRETERS[operation](report, result, arguments)


#: What the combined row says when the point support report is not in its ``adequate``
#: tier.  The tier itself is decided by
#: :attr:`~cleverly.sensitivity.positivity.PositivityReport.severity`; these are only its
#: words on this surface, and the numbers behind them are already in the detail that
#: ``_support_facts`` builds.
#:
#: Both tiers describe truncation, because truncation is what that report grades.  The
#: effective-sample-size ratio reaches this row as a *fact* through ``_support_facts`` and
#: never as a status, which is why an unbreached row is ``COMPLETED`` rather than ``PASSED``.
_POSITIVITY_SEVERITY_REASON: dict[Literal["serious", "strain"], str] = {
    "serious": "the support report reports that truncation is carrying the estimate",
    "strain": "the support report reports material truncation",
}


def _support_warning(report: Any) -> str | None:
    from .sensitivity.positivity import PositivityReport

    if isinstance(report, PositivityReport):
        # Delegated rather than re-derived.  This branch used to threshold the truncated
        # fraction and the *fitted mechanism* effective sample sizes, and `mechanisms` is
        # empty unless the fit declared `delta=` or `intermediate=`.  So on an ordinary ATE
        # fit it applied one check, and reached a status the retained report contradicted.
        severity = report.severity
        return None if severity == "adequate" else _POSITIVITY_SEVERITY_REASON[severity]
    # Every branch below grades truncation and estimated zero support, and none grades an
    # effective-sample-size ratio.  A Kish ratio has no derived cutoff, so a status keyed
    # on one would present a house convention as a finding and let a reader take `passed`
    # for a positivity clearance.  `_support_facts` reports the minimum ratio on every row
    # instead, which is the number an analyst has to judge.
    if isinstance(report, LongitudinalDiagnostics):
        # Every draw is graded, not only the draw the rows describe: a breach in a later
        # draw reaches the combined estimate through the median.
        shares = report.draw_max_share_truncated or (
            max(
                (row.share_truncated for row in report.rows if row.share_truncated > 0.0),
                default=0.0,
            ),
        )
        breached = [draw for draw, share in enumerate(shares, start=1) if share > 0.05]
        # The units at risk, not only the followers: a follower took an arm it was likely
        # to take, so a plan the data cannot support shows here and not in the truncation.
        at_risk = report.draw_max_share_at_risk_below_bound or (
            max(
                (
                    row.share_at_risk_below_bound
                    for row in report.rows
                    if row.share_at_risk_below_bound is not None
                ),
                default=float("nan"),
            ),
        )
        uncovered = [
            draw
            for draw, share in enumerate(at_risk, start=1)
            if np.isfinite(share) and share > 0.05
        ]
        if not breached and not uncovered:
            return None

        def where(draws: list[int]) -> str:
            if report.n_repeats == 1:
                return ""
            return " in " + ", ".join(format_draw(draw, report.n_repeats) for draw in draws)

        reasons = []
        if uncovered:
            graded = [
                (float(row.share_at_risk_below_bound), row)
                for row in report.rows
                if row.share_at_risk_below_bound is not None
            ]
            top = max(graded, key=lambda pair: pair[0], default=None)
            named = (
                ""
                if top is None or not top[0] > 0.05
                else f" (most: plan {top[1].regimen!r} at t={top[1].time}, {top[0]:.0%})"
            )
            reasons.append(
                "more than 5% of the units at risk at one or more nodes"
                + (
                    ", or of the treatments a policy gives them, have almost no counterpart in the "
                    "data"
                    if any(
                        share > 0.05 and row.node_kind in ("policy", "mtp") for share, row in graded
                    )
                    else " have almost no chance of following the plan there"
                )
                + f"{where(uncovered)}{named}"
            )
        if breached:
            reasons.append(
                f"cumulative mechanism truncation exceeds 5% at one or more nodes{where(breached)}"
            )
        return "; ".join(reasons)
    if isinstance(report, Mapping):
        # A shift or IPSI fit reports one support record per declared intervention rather
        # than a single object, so none of the attribute probes above sees it.  These
        # dataclasses carry the same quantities the other branches grade; read them by
        # field so the two classes need no separate branches -- ``IncrementalSupport`` has
        # an ``ess_ratio`` but no ``unsupported`` or ``capped_fraction``, and a missing
        # field must not read as a breach.  The ``ess_ratio`` is reported, never graded.
        for name, item in report.items():
            unsupported = getattr(item, "unsupported", None)
            if unsupported is not None and int(unsupported) > 0:
                return f"intervention {name!r} has units with estimated zero support"
            capped = getattr(item, "capped_fraction", None)
            if capped is not None and float(capped) > 0.05:
                return f"intervention {name!r} had more than 5% of its weights capped"
        return None
    regimes = getattr(report, "regimes", None)
    if regimes and any(item.unsupported for item in regimes.values()):
        return "one or more declared regimes has estimated zero support"
    return None


def _assessment_work(result: Any) -> dict[str, Any]:
    """Project default point calibration and inspect keys without retrieving answers."""
    from .validation.nuisance import _nuisance_diagnostics

    capability = result.diagnostics.capability("nuisance_models")
    work: dict[str, Any] = {
        "n": result.n,
        "adjustment_width": result.data.covariates.shape[1],
        "operation": "diagnostics.nuisance_models",
        "available": capability.available,
        "reason": capability.reason,
        "members": (),
        "family_size": 0,
        "reference": None,
        "draws_per_member": 0,
        "work_rows": 0,
        "unit": "indicator_draws",
        "per_reading": 0,
        "may_fit_augmentation": False,
        "skip_call": "result.assess(include_redraws=False)",
    }
    if capability.available:
        report = _nuisance_diagnostics(result, weight_reading=False, preview=work)
        if report.weight_calibration is None:
            work.update(
                reason=report.weight_calibration_omission,
                family_size=len(report._calibration_tested),
            )

    cache = result.assessment_cache
    validation = _cache_key("validate", (), {}) in cache
    diagnostics = (
        _cache_key(
            "diagnostics.run_all",
            (),
            {
                "include_refits": False,
                "include_retargets": False,
                "arguments": {},
                "random_state": None,
            },
        )
        in cache
    )
    nuisance = _cache_key(work["operation"], (), {}) in cache
    # With a byte budget even the answer just produced by validation may be gone
    # before diagnostics asks for it. Residency only predicts reuse at this instant.
    resident = nuisance or (validation and diagnostics)
    budget = cache.max_bytes
    work.update(
        validation_cached=validation,
        diagnostics_cached=diagnostics,
        nuisance_cached=nuisance,
        cache_budget_bytes=budget,
        reuse="uncertain" if budget is not None else "expected" if resident else "cold",
        per_assessment_upper_bound=work["per_reading"] * (1 if budget is None else 2),
    )
    return work


def validate_result(result: Any, diagnostics: DiagnosticsFacade | None = None) -> ValidationReport:
    """Run the validation checks appropriate to this fitted method."""

    def compute() -> ValidationReport:
        facade = result.diagnostics if diagnostics is None else diagnostics
        return ValidationReport(facade._validation_items(), _result_backend(result))

    if diagnostics is not None and diagnostics._defer_nuisance:
        return compute()
    return _cached(result, "validate", (), {}, compute)


def assess_result(
    result: Any,
    *,
    include_redraws: bool = True,
    include_refits: bool = False,
    include_retargets: bool = False,
    arguments: Mapping[str, Mapping[str, Any]] | None = None,
    random_state: int | None = None,
) -> AssessmentReport:
    """Compose a battery from one pair of operation facades."""
    _require_argument_mapping(arguments)
    supplied = {} if arguments is None else dict(arguments)
    if not isinstance(include_redraws, bool):
        raise TypeError("include_redraws must be a bool.")
    if not include_redraws and include_refits:
        raise ValueError(
            "include_redraws=False cannot be combined with include_refits=True because "
            "learner checks can request calibration. Run result.assess() with redraws "
            "enabled or request individual refits directly."
        )
    if include_redraws:
        diagnostics = result.diagnostics
    else:
        # Never change the result's shared facade or consult its full aggregate answers.
        diagnostics = DiagnosticsFacade(result)
        diagnostics._defer_nuisance = True
    sensitivity = result.sensitivity
    diagnostic_names = set(diagnostics._capability_map)
    sensitivity_names = set(sensitivity._capability_map)
    unknown = sorted(set(supplied) - diagnostic_names - sensitivity_names)
    if unknown:
        raise KeyError(f"unknown assessment operation(s): {unknown}")
    # Only an operation that would really hide an answer is refused.  An empty mapping
    # applies nothing, so nothing can be hidden, and an operation with no parameters can
    # take no argument at all.  For those two, ``_validated_arguments`` below reports the
    # precise ``TypeError`` from binding the caller's own keywords, which names the
    # signature rather than substituting a vaguer refusal.
    owned = [
        name
        for name in VALIDATION_OPERATIONS
        if supplied.get(name) and _accepts_arguments(diagnostics, name)
    ]
    if owned:
        # The battery presents the validation row for these names and hides the
        # diagnostics row of the same name.  Running the caller's arguments would answer
        # the caller's question on the hidden row and then show the argument-free answer,
        # so a check that failed at the requested tolerance would never reach
        # ``attention``.  Refuse the composition and name the call that does answer it.
        calls = ", ".join(f"result.diagnostics.{name}(...)" for name in owned)
        raise CapabilityError(
            f"the validation battery owns {owned} and runs each one argument-free, so "
            "assess() cannot apply arguments to them.",
            reason=RefusalReason.API_REDIRECTION,
            alternative=(
                f"Call {calls} for one answer, or "
                "result.diagnostics.run_all(arguments=...) for the diagnostics surface."
            ),
        )
    # Validate both surfaces before either one runs, and carry the cleared arguments
    # forward.  A block that is wrong for the sensitivity facade must not first make the
    # diagnostics facade refit anything.
    diagnostic_arguments, sensitivity_arguments = diagnostics._validated_with(
        sensitivity,
        {k: v for k, v in supplied.items() if k in diagnostic_names},
        {k: v for k, v in supplied.items() if k in sensitivity_names},
        random_state,
    )
    return AssessmentReport(
        validation=validate_result(result, diagnostics),
        diagnostics=diagnostics._run_all(
            include_refits=include_refits,
            include_retargets=include_retargets,
            supplied=diagnostic_arguments,
            random_state=random_state,
        ),
        sensitivity=sensitivity._run_all(
            include_refits=include_refits,
            include_retargets=include_retargets,
            supplied=sensitivity_arguments,
            random_state=random_state,
        ),
    )


def _reduction_conditioning_warning(result: Any) -> str | None:
    """Summarize successful equation-(10) solves that needed an ill-conditioned step."""
    ill_conditioned = 0
    rounds = 0
    affected = 0
    repeats = tuple(getattr(result, "_repeats", ()))
    for repeat in repeats:
        fluctuation = getattr(repeat, "fluctuations", {}).get("mean")
        reduction = getattr(fluctuation, "reduction", None)
        count = int(getattr(reduction, "ill_conditioned", 0))
        rounds += int(getattr(reduction, "rounds", 0))
        if count <= 0:
            continue
        ill_conditioned += count
        affected += 1
    if ill_conditioned == 0:
        return None
    fraction = ill_conditioned / rounds if rounds else float("nan")
    draws = f" across {affected} of {len(repeats)} repeat(s)" if len(repeats) > 1 else ""
    return (
        f"all stored score checks converged, but equation (10) reported numerical difficulty in "
        f"{ill_conditioned} of {rounds} refitting round(s) ({fraction:.1%}){draws}; "
        "one or more inner solves were ill-conditioned or stopped at their numerical "
        "tolerance even though the returned score equations passed"
    )


#: Why a structural fit has no omitted-variable analysis. The bound needs the Riesz
#: representer of the estimand, and no representer of a g-estimation blip is derived.
_STRUCTURAL_BOUND_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "no omitted-variable bound is derived for a structural nested mean model: the bound "
    "needs the Riesz representer of the estimand, and no representer of a g-estimated blip "
    "or of a regimen contrast read from the blips is derived.",
    alternative=NO_ALTERNATIVE,
    roadmap="F16",
)

#: Why a structural fit has no E-value.
_STRUCTURAL_EVALUE_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "no E-value conversion is derived for a structural nested mean model: a blip "
    "coefficient is a model parameter on the outcome scale, and no source gives the risk "
    "ratio scale it would convert from.",
    alternative=NO_ALTERNATIVE,
    roadmap="F16",
)

#: Why a structural fit has no simulated common cause.
_STRUCTURAL_SIMULATED_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "no simulated-confounding replay is derived for a structural nested mean model: the "
    "pinned DoWhy law perturbs one treatment, and the longitudinal latent of X82 part F "
    "covers the sequential estimators only.",
    alternative=NO_ALTERNATIVE,
    roadmap="F13",
)

#: Why the missingness tilt does not apply to a structural fit.
_STRUCTURAL_TILT_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "a structural fit has no missing outcome and no censoring, because the estimator refuses "
    "both, so no observation mechanism exists to tilt.",
)


#: The artifacts and the reading of the marginal sensitivity model row, one record for
#: every family.
_MARGINAL_ARTIFACTS = ("out-of-fold treatment mechanism", "out-of-fold outcome regression")
_MARGINAL_INTERPRETATION = "arm-mean and ATE bounds under a marginal sensitivity model"


def _marginal_structural_refusal() -> Refusal:
    from .sensitivity.marginal import STRUCTURAL_REFUSAL

    return STRUCTURAL_REFUSAL


def _marginal_row(result: Any, family: str) -> AssessmentCapability:
    """The marginal sensitivity model row, declared from the bound's own refusal."""
    from .sensitivity.marginal import marginal_bound_refusal, marginal_estimand_refusal

    refusal = marginal_bound_refusal(result)
    if refusal is None:
        # The row reads the default estimand, as the E-value row does; an explicit one is
        # the call's to answer (``_dispatch``).
        refusal = marginal_estimand_refusal(result)
    # A binary outcome's quantile and tail are closed forms of the outcome regression. A
    # continuous one fits a quantile and a tail regression per fold half, side, arm and
    # Gamma, each a selection over the default candidates: many times the fit at large n.
    data = getattr(result, "data", None)
    continuous = refusal is None and getattr(data, "family", "binomial") != "binomial"
    return _capability(
        "marginal_bounds",
        family,
        artifacts=_MARGINAL_ARTIFACTS,
        interpretation=_MARGINAL_INTERPRETATION,
        # It fits quantile and tail regressions on the fit's folds; the estimator is not
        # refitted.
        execution="refit",
        cost="expensive" if continuous else "moderate",
        available=refusal is None,
        status=AssessmentStatus.PASSED if refusal is None else AssessmentStatus.UNAVAILABLE,
        refusal=refusal,
    )


def _structural_sensitivity_rows() -> tuple[AssessmentCapability, ...]:
    """Every sensitivity row of a structural fit, each refused with its record."""

    def refused(
        operation: str,
        refusal: Refusal,
        *,
        artifacts: Sequence[str],
        interpretation: str,
        status: AssessmentStatus = AssessmentStatus.UNAVAILABLE,
    ) -> AssessmentCapability:
        return _capability(
            operation,
            "structural",
            artifacts=artifacts,
            interpretation=interpretation,
            available=False,
            status=status,
            refusal=refusal,
        )

    representer = ("fitted representer", "outcome residuals")
    return (
        refused(
            "omitted_confounding",
            _STRUCTURAL_BOUND_REFUSAL,
            artifacts=representer,
            interpretation="omitted-confounder bias for the fitted orthogonal score",
        ),
        refused(
            "robustness_value",
            _STRUCTURAL_BOUND_REFUSAL,
            artifacts=representer,
            interpretation="confounding strength needed to move the estimate to its null",
        ),
        refused(
            "elements",
            _STRUCTURAL_BOUND_REFUSAL,
            artifacts=representer,
            interpretation="raw components of the omitted-confounder bias bound",
        ),
        refused(
            "benchmark",
            _STRUCTURAL_BOUND_REFUSAL,
            artifacts=("fitted estimator configuration",),
            interpretation="calibration against named observed covariates",
        ),
        refused(
            "simulated_confounding",
            _STRUCTURAL_SIMULATED_REFUSAL,
            artifacts=("fitted estimator configuration", "analysis data"),
            interpretation="estimate movement under a simulated common cause",
        ),
        refused(
            "contour",
            _STRUCTURAL_BOUND_REFUSAL,
            artifacts=representer,
            interpretation="bias bounds over a grid of confounding strengths",
        ),
        refused(
            "evalue",
            _STRUCTURAL_EVALUE_REFUSAL,
            artifacts=("structured arm contrast", "ratio or derivation artifacts"),
            interpretation=(
                "equal-strength risk-ratio associations needed to explain away an effect"
            ),
        ),
        refused(
            "missingness",
            _STRUCTURAL_TILT_REFUSAL,
            artifacts=("observation mechanism", "published tilt identification"),
            interpretation="departure from missing-at-random identification",
            status=AssessmentStatus.NOT_APPLICABLE,
        ),
        refused(
            "tipping_gamma",
            _STRUCTURAL_TILT_REFUSAL,
            artifacts=("observation mechanism", "published tilt identification"),
            interpretation="missingness departure at which the conclusion reaches its null",
            status=AssessmentStatus.NOT_APPLICABLE,
        ),
        refused(
            "marginal_bounds",
            _marginal_structural_refusal(),
            artifacts=_MARGINAL_ARTIFACTS,
            interpretation=_MARGINAL_INTERPRETATION,
        ),
    )


#: The sensitivity declarations of a structural fit (X82 part D).
_STRUCTURAL_SENSITIVITY: tuple[AssessmentCapability, ...] = _structural_sensitivity_rows()


def _augmented_trial_sensitivity_rows() -> tuple[AssessmentCapability, ...]:
    """Every sensitivity row of an adaptive TMLE fit, each refused: no bound is derived."""
    rows = []
    for row in _STRUCTURAL_SENSITIVITY:
        refusal = augmented_trial_refusal(row.operation, "bound")
        rows.append(
            _capability(
                row.operation,
                AUGMENTED_TRIAL_FAMILY,
                artifacts=row.required_artifacts,
                interpretation=row.interpretation,
                available=False,
                status=AssessmentStatus.UNAVAILABLE,
                refusal=refusal,
            )
        )
    return tuple(rows)


#: The sensitivity declarations of an adaptive TMLE fit of a trial with external data (X90).
_AUGMENTED_TRIAL_SENSITIVITY: tuple[AssessmentCapability, ...] = _augmented_trial_sensitivity_rows()


def _continuous_survival_sensitivity_rows() -> tuple[AssessmentCapability, ...]:
    """Every refused sensitivity row of a continuous-time survival fit.

    The omitted-variable, marginal and tilt rows name F16
    (:func:`~cleverly._continuous_survival_family.continuous_survival_refusal`).  The E-value
    reads the fit's risk ratio and the simulated common cause refits the stored estimator
    (X101 part (b)), so :meth:`SensitivityFacade._evalue_row` and
    :meth:`SensitivityFacade._continuous_simulated_row` build their rows.
    """
    return tuple(
        _capability(
            row.operation,
            CONTINUOUS_SURVIVAL_FAMILY,
            artifacts=row.required_artifacts,
            interpretation=row.interpretation,
            available=False,
            status=AssessmentStatus.UNAVAILABLE,
            refusal=continuous_survival_refusal(row.operation),
        )
        for row in _STRUCTURAL_SENSITIVITY
        if row.operation not in ("evalue", "simulated_confounding")
    )


#: The refused sensitivity declarations of a continuous-time survival fit.
_CONTINUOUS_SURVIVAL_SENSITIVITY: tuple[AssessmentCapability, ...] = (
    _continuous_survival_sensitivity_rows()
)


def _continuous_longitudinal_sensitivity_rows() -> tuple[AssessmentCapability, ...]:
    """Every sensitivity row of a continuous-time longitudinal fit, each an inference gap."""
    return tuple(
        _capability(
            row.operation,
            CONTINUOUS_LONGITUDINAL_FAMILY,
            artifacts=row.required_artifacts,
            interpretation=row.interpretation,
            available=False,
            status=AssessmentStatus.UNAVAILABLE,
            refusal=continuous_longitudinal_refusal(row.operation),
        )
        for row in _STRUCTURAL_SENSITIVITY
    )


#: The sensitivity declarations of a continuous-time longitudinal fit (X6 part (e)).
_CONTINUOUS_LONGITUDINAL_SENSITIVITY: tuple[AssessmentCapability, ...] = (
    _continuous_longitudinal_sensitivity_rows()
)


#: The families whose every sensitivity row is declared refused, so no request lifts one.
_REFUSED_SENSITIVITY_FAMILIES = (
    "structural",
    "blip",
    AUGMENTED_TRIAL_FAMILY,
    CONTINUOUS_LONGITUDINAL_FAMILY,
    "effect_modification",
    "dose_response",
    "mediation",
)


#: The first sentence of every record an EP curve carries from its same-basis projection.
EP_NO_INFLUENCE_CURVE = "An EP curve has no influence curve."


def _ep_basis(curve: Any) -> str:
    """How a record names the fixed basis of an EP curve's same-basis projection.

    It is the sieve member the debiasing regression used, at the size the fit chose or was
    given, held on the curve as ``curve.model.basis``.  A projection fitted on it is not
    refused for a cross-validated size, because the basis object itself has a fixed size.
    """
    terms = len(tuple(getattr(curve.model, "terms", ())))
    return f"curve.model.basis, the basis the curve used at its size ({terms} terms)"


def _projection_coefficient(curve: Any) -> str:
    """One coefficient name of the producing fit, for a redirection's example call."""
    from .effect_modification import TARGET_OF_SCALE

    terms = tuple(getattr(curve.model, "terms", ()))
    from .bases import INTERCEPT

    return f"{TARGET_OF_SCALE[str(curve.scale)]}[{terms[-1] if terms else INTERCEPT}]"


def _same_basis_record(curve: Any, record: Refusal) -> Refusal:
    """A same-basis projection's refusal, as an EP curve carries it: prefixed, code kept."""
    condition = record.condition
    if len(condition) > 1 and condition[0].isupper() and condition[1].islower():
        condition = condition[0].lower() + condition[1:]
    return replace(
        record,
        condition=f"{EP_NO_INFLUENCE_CURVE} On the projection on the same basis, {condition}",
    )


def _curve_target_sensitivity(curve: Any) -> dict[str, AssessmentCapability] | None:
    """The sensitivity rows of the fit a curve's rows resolve against, or ``None``.

    A projection curve reads its producing fit.  An EP curve reads the projection on the
    same basis by ``method="tmle"`` at the curve's scale, without a refit: the EP fit's
    nuisance fit is that projection on the constant basis, on the same rows and settings,
    and the rows that read the basis (the E-value) are resolved for the curve's own basis.
    A curve that keeps no producing fit has nothing to resolve against.
    """
    fit = getattr(curve, "fit", None)
    if fit is None:
        return None
    if not _is_ep_curve(curve):
        return dict(SensitivityFacade(fit)._gated_map)
    nuisance_fit = getattr(fit, "nuisance_fit", None)
    assert nuisance_fit is not None, "an EP fit keeps its constant-basis projection"
    from .bases import INTERCEPT

    rows = dict(SensitivityFacade(nuisance_fit)._gated_map)
    terms = tuple(getattr(curve.model, "terms", ()))
    evalue = _evalue_record(str(curve.scale), terms == (INTERCEPT,))
    rows["evalue"] = replace(
        rows["evalue"], available=False, status=AssessmentStatus.UNAVAILABLE, refusal=evalue
    )
    return rows


def curve_sensitivity_record(
    curve: Any, operation: str, target: AssessmentCapability | None
) -> Refusal:
    """The record of one sensitivity row of a curve, resolved by the target fit's row.

    A curve reports no estimand of its own, so no sensitivity analysis runs on it.  Where
    the target fit's row runs, the curve redirects to it.  Where that row refuses, the curve
    carries its record, so a redirection never points at a call that refuses.  An EP curve
    has no influence curve, so its target is the projection on the same basis, named at the
    size the curve used.

    Parameters
    ----------
    curve : EffectCurveResult
        The curve.
    operation : str
        The sensitivity operation.
    target : AssessmentCapability or None
        The target fit's row for ``operation``, or ``None`` when the curve keeps no
        producing fit.

    Returns
    -------
    Refusal
        An ``API_REDIRECTION`` record, or the target fit's own record.
    """
    if target is None:
        return replay_refusal("summarize_existing_artifacts", replayability(curve))
    ep = _is_ep_curve(curve)
    if not target.available:
        assert target.refusal is not None
        return _same_basis_record(curve, target.refusal) if ep else target.refusal
    if ep:
        basis = _ep_basis(curve)
        return Refusal(
            RefusalReason.API_REDIRECTION,
            f"{EP_NO_INFLUENCE_CURVE[:-1]}, and {operation} is defined for a fit that has one. "
            f"The projection on the same basis, {basis}, is the related estimand it is "
            "defined for.",
            alternative=(
                "Fit ConditionalContrast(..., model=curve.model.basis) with method='tmle' and "
                f"run {operation} on that fit."
            ),
        )
    return Refusal(
        RefusalReason.API_REDIRECTION,
        "A curve is computed from a fit and reports no estimand of its own. Run "
        f"{operation} on the fit that produced the curve.",
        alternative=(
            f"Call it on the producing fit, naming a coefficient such as "
            f"'{_projection_coefficient(curve)}'."
        ),
    )


def curve_sensitivity_rows(curve: Any) -> tuple[AssessmentCapability, ...]:
    """Every sensitivity row of an effect curve, each refused with its resolved record.

    Parameters
    ----------
    curve : EffectCurveResult
        The curve.

    Returns
    -------
    tuple of AssessmentCapability
        One unavailable row per operation of the structural catalog, in its order.
    """
    targets = _curve_target_sensitivity(curve)
    return tuple(
        _capability(
            row.operation,
            "effect_modification",
            artifacts=row.required_artifacts,
            interpretation=row.interpretation,
            available=False,
            status=AssessmentStatus.UNAVAILABLE,
            refusal=curve_sensitivity_record(
                curve, row.operation, None if targets is None else targets[row.operation]
            ),
        )
        for row in _STRUCTURAL_SENSITIVITY
    )


#: Why a dose-response pair has no omitted-variable or marginal bound.
_DOSE_RESPONSE_BOUND_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "no omitted-variable or marginal sensitivity bound is implemented for a kernel-smoothed "
    "dose-response pair.",
    alternative=NO_ALTERNATIVE,
    roadmap="X82",
)

#: Why a dose-response curve has no simulated common cause.
_DOSE_RESPONSE_SIMULATED_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "no simulated-confounding replay of a dose-response curve is implemented.",
    alternative=NO_ALTERNATIVE,
    roadmap="X66",
)

#: Why a dose-response pair has no E-value.
_DOSE_RESPONSE_EVALUE_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "each pair is a smoothed mean outcome at one dose, not a contrast, so there is no ratio "
    "to convert.",
)

#: Why the missingness tilt does not apply to a dose-response fit.
_DOSE_RESPONSE_TILT_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "this fit has no missing outcome, so no observation mechanism exists to tilt; the "
    "estimator does not yet accept one (X10).",
)


def _dose_response_sensitivity_rows() -> tuple[AssessmentCapability, ...]:
    """Every sensitivity row of a dose-response fit, each refused with its record."""
    records = {
        "simulated_confounding": (_DOSE_RESPONSE_SIMULATED_REFUSAL, AssessmentStatus.UNAVAILABLE),
        "evalue": (_DOSE_RESPONSE_EVALUE_REFUSAL, AssessmentStatus.NOT_APPLICABLE),
        "missingness": (_DOSE_RESPONSE_TILT_REFUSAL, AssessmentStatus.NOT_APPLICABLE),
        "tipping_gamma": (_DOSE_RESPONSE_TILT_REFUSAL, AssessmentStatus.NOT_APPLICABLE),
    }
    rows = []
    for row in _STRUCTURAL_SENSITIVITY:
        refusal, status = records.get(
            row.operation, (_DOSE_RESPONSE_BOUND_REFUSAL, AssessmentStatus.UNAVAILABLE)
        )
        rows.append(
            _capability(
                row.operation,
                "dose_response",
                artifacts=row.required_artifacts,
                interpretation=row.interpretation,
                available=False,
                status=status,
                refusal=refusal,
            )
        )
    return tuple(rows)


#: Why a blip projection has no omitted-variable or marginal bound (X82 part M).
_BLIP_BOUND_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the bounds need the linear program solved for a coefficient of the projection rather "
    "than for a mean.",
    alternative=NO_ALTERNATIVE,
    roadmap="X82",
)

#: Why a blip projection has no E-value.
_BLIP_EVALUE_REFUSAL = Refusal(
    RefusalReason.DIFFERENT_ESTIMAND,
    "a projection coefficient is a difference-scale summary of a conditional effect, not a "
    "risk ratio.",
    alternative=NO_ALTERNATIVE,
)

#: Why a blip projection has no missingness tilt.
_BLIP_TILT_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "no missingness tilt is derived for a blip projection.",
    alternative=NO_ALTERNATIVE,
    roadmap="X82",
)

#: Why a blip projection has no simulated common cause.
_BLIP_SIMULATED_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the replay would have to refit every node's sub-panel at each strength; it is not built.",
    alternative=NO_ALTERNATIVE,
    roadmap="X82",
)


def _blip_sensitivity_rows() -> tuple[AssessmentCapability, ...]:
    """Every sensitivity row of a blip projection, each refused with its record."""
    records = {
        "simulated_confounding": _BLIP_SIMULATED_REFUSAL,
        "evalue": _BLIP_EVALUE_REFUSAL,
        "missingness": _BLIP_TILT_REFUSAL,
        "tipping_gamma": _BLIP_TILT_REFUSAL,
    }
    return tuple(
        _capability(
            row.operation,
            "blip",
            artifacts=row.required_artifacts,
            interpretation=row.interpretation,
            available=False,
            status=AssessmentStatus.UNAVAILABLE,
            refusal=records.get(row.operation, _BLIP_BOUND_REFUSAL),
        )
        for row in _STRUCTURAL_SENSITIVITY
    )


#: The sensitivity declarations of a blip projection (X99).
_BLIP_SENSITIVITY: tuple[AssessmentCapability, ...] = _blip_sensitivity_rows()


#: The sensitivity declarations of a dose-response fit.
_DOSE_RESPONSE_SENSITIVITY: tuple[AssessmentCapability, ...] = _dose_response_sensitivity_rows()

#: Why a mediation fit has no sensitivity bound (X82 part L).
_MEDIATION_BOUND_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "no sensitivity bound is derived for a mediation effect, whose identification has three "
    "no-confounding conditions (and a cross-world one for natural effects).",
    alternative=NO_ALTERNATIVE,
    roadmap="X82",
)

#: Why a mediation fit has no simulated-confounding replay (X66 part (n)).
_MEDIATION_SIMULATED_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "no simulated-confounding replay is derived for a mediation fit: it needs a declared "
    "latent law for each of the three no-confounding conditions and a replay of the fit "
    "(X66 part (n)).",
    alternative=NO_ALTERNATIVE,
    roadmap="X66",
)

#: Why a mediation fit has no observation-mechanism tilt.
_MEDIATION_TILT_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "this fit has no missing outcome, so no observation mechanism exists to tilt; the "
    "estimator does not accept one (X5).",
)


def _mediation_sensitivity_rows() -> tuple[AssessmentCapability, ...]:
    """Every sensitivity row of a mediation fit, each refused with its record."""
    records = {
        "simulated_confounding": (_MEDIATION_SIMULATED_REFUSAL, AssessmentStatus.UNAVAILABLE),
        "missingness": (_MEDIATION_TILT_REFUSAL, AssessmentStatus.NOT_APPLICABLE),
        "tipping_gamma": (_MEDIATION_TILT_REFUSAL, AssessmentStatus.NOT_APPLICABLE),
    }
    return tuple(
        _capability(
            row.operation,
            "mediation",
            artifacts=row.required_artifacts,
            interpretation=row.interpretation,
            available=False,
            status=records.get(row.operation, (None, AssessmentStatus.UNAVAILABLE))[1],
            refusal=records.get(row.operation, (_MEDIATION_BOUND_REFUSAL,))[0],
        )
        for row in _STRUCTURAL_SENSITIVITY
    )


#: The sensitivity declarations of a mediation fit.
_MEDIATION_SENSITIVITY: tuple[AssessmentCapability, ...] = _mediation_sensitivity_rows()


def family_bound_refusal(result: Any) -> Refusal | None:
    """The refusal a dose-response or mediation fit declares for the marginal bounds.

    Those families declare every bound refused with one record each, and
    :func:`~cleverly.sensitivity.marginal.marginal_bound_refusal` raises the same record,
    so a direct call and the facade refuse with one sentence (X176-F6).

    Parameters
    ----------
    result : Any
        A fitted result.

    Returns
    -------
    Refusal or None
        The family's record, or ``None`` for any other family.
    """
    family = getattr(result, "assessment_family", None)
    if family == "dose_response":
        return _DOSE_RESPONSE_BOUND_REFUSAL
    if family == "mediation":
        return _MEDIATION_BOUND_REFUSAL
    return None


def family_simulated_refusal(result: Any) -> Refusal | None:
    """The refusal the ``simulated_confounding`` row declares for a family with no replay.

    A structural, dose-response or effect-curve fit has no simulated-confounding law, and
    its capability row says why.  The free function raises the same record, so a direct
    call and the facade refuse with one sentence.

    Parameters
    ----------
    result : Any
        The fitted result.

    Returns
    -------
    Refusal or None
        The row's refusal, or ``None`` for a family this table does not hold.
    """
    family = getattr(result, "assessment_family", None)
    if family == "structural":
        return _STRUCTURAL_SIMULATED_REFUSAL
    if family == "blip":
        return _BLIP_SIMULATED_REFUSAL
    if family == "dose_response":
        return _DOSE_RESPONSE_SIMULATED_REFUSAL
    if family == "mediation":
        return _MEDIATION_SIMULATED_REFUSAL
    if family == "effect_modification":
        for row in curve_sensitivity_rows(result):
            if row.operation == "simulated_confounding":
                return row.refusal
    return None


class SensitivityFacade(_CapabilityFacade):
    """Access sensitivity analyses supported by a fitted causal result.

    Parameters
    ----------
    result : TMLEResult or LongitudinalResult
        Fitted point-treatment or longitudinal result.

    See Also
    --------
    DiagnosticsFacade : The checks that ask whether the fit itself is sound.
    cleverly.AssessmentCapability : One row of :attr:`capabilities`.
    cleverly.sensitivity.evalue.evalue : The same analysis as a free function.

    Notes
    -----
    Access this facade through ``result.sensitivity``. Methods use the fitted
    estimate and nuisance artifacts as their first input. Their remaining
    arguments match the corresponding functions in :mod:`cleverly.sensitivity`.
    Inspect :attr:`capabilities` to distinguish an unsupported analysis from one
    that needs additional arguments or expensive work.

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
    >>> capability = result.sensitivity.capability("omitted_confounding")
    >>> capability.available, capability.cost
    (True, 'cheap')
    """

    _kind = "sensitivity"
    _attribute = "sensitivity"
    #: This facade fills in the sole eligible estimand, through
    #: :meth:`_with_default_parameter`, so one candidate settles the choice and only two
    #: defer the row.
    _substitutes_estimand = True

    def _tilt_rule(self) -> tuple[str, Refusal] | None:
        """The first fit-wide tilt rule that refuses this result, with its reason.

        One seam over :func:`~cleverly.sensitivity.missingness._fit_wide_tilt_rule`, which
        ``missingness_tilt`` and ``tipping_gamma`` raise from.  Both tilt rows read it, so
        a test that replaces it proves that the rows follow the predicate rather than a
        flag of their own.
        """
        from .sensitivity.missingness import _fit_wide_tilt_rule

        return _fit_wide_tilt_rule(self._result)

    @cached_property
    def _declared(self) -> tuple[AssessmentCapability, ...]:
        family = _family(self._result)
        if family == "structural":
            return _STRUCTURAL_SENSITIVITY
        if family == "blip":
            return _BLIP_SENSITIVITY
        if family == AUGMENTED_TRIAL_FAMILY:
            return _AUGMENTED_TRIAL_SENSITIVITY
        if family == "effect_modification":
            # Before the tilt rule and every read of the result's data, which a curve lacks.
            return curve_sensitivity_rows(self._result)
        if family == "dose_response":
            return _DOSE_RESPONSE_SENSITIVITY
        if family == "mediation":
            return _MEDIATION_SENSITIVITY
        if family == CONTINUOUS_LONGITUDINAL_FAMILY:
            return _CONTINUOUS_LONGITUDINAL_SENSITIVITY
        if family == CONTINUOUS_SURVIVAL_FAMILY:
            refused = {row.operation: row for row in _CONTINUOUS_SURVIVAL_SENSITIVITY}
            refused["simulated_confounding"] = self._continuous_simulated_row()
            return (
                *(
                    refused[row.operation]
                    for row in _STRUCTURAL_SENSITIVITY
                    if row.operation in refused
                ),
                self._evalue_row(),
            )
        if family == "point" and _is_projection(self._result):
            return self._projection_rows()
        longitudinal = family == "longitudinal"
        # The two tilt rows read the table both tilt entry points raise from.  Its
        # ``missing_outcome`` rule reads the data flag the bound's response rule reads, so
        # every fit offered the tilt is a fit the bound refuses for its response mechanism.
        tilt_rule = self._tilt_rule()
        # ``simulated_confounding`` refuses the bare ``ate`` default on a continuous fit.
        # A binary arm, fixed-regime, incremental, or MSM fit can use the facade's sole-
        # parameter substitution. Several eligible aliases require an explicit choice.
        # ``LongitudinalData`` declares neither treatment-family flag, so the family guards
        # both reads.  Neither one needs a ``getattr`` default: a default would answer for a
        # point result whose data lack the flag, and no such result exists, because both are
        # properties of ``CausalData``.
        # A vector treatment with a continuous component has no arms either, so it takes
        # the continuous branch: every eligible parameter is a named policy parameter.
        continuous = not longitudinal and not self._result.data.has_arms
        from .sensitivity._simulated_confounding_request import (
            _eligible_binary_parameter_names,
            _fit_wide_refusal,
        )
        from .sensitivity.omitted_variable import fit_wide_bound_refusal

        simulated_refusal = _fit_wide_refusal(self._result)
        if longitudinal or continuous:
            needs_estimand = False
        elif not self._result.data.is_binary_treatment:
            # A multi-arm fit reports no bare ``ate`` that this surface could assess, so the
            # truthful argument list names an estimand.  The row is unavailable, and its
            # declared arguments still describe the call a caller would have to write.
            needs_estimand = True
        else:
            binary_parameters = _eligible_binary_parameter_names(self._result)
            needs_estimand = "ate" not in binary_parameters and len(binary_parameters) > 1
        # The four omitted-variable rows carry the refusal the bound itself would raise,
        # declared rather than executed.  ``run_all`` publishes its own wrapper sentence
        # around a raised refusal, and it pays ``contour``'s moderate cost before hearing
        # one.  The first rule of the table returns the longitudinal literal, so that
        # reason stays byte-identical to the one this facade published before.
        bound_refusal = fit_wide_bound_refusal(self._result)
        available = bound_refusal is None
        status = AssessmentStatus.PASSED if available else AssessmentStatus.UNAVAILABLE
        declared_refusal = bound_refusal
        # A benchmark refits, so its longitudinal stop names the derivation it would have
        # needed rather than the bound's.  Every other fit-wide boundary is the bound's
        # own: a benchmark compares two sets of the same elements, so a fit with no nu^2
        # has no calibration either.  Whether a *point* fit is replayable is settled by
        # ``requires_replay`` below.
        benchmark_refusal_row = (
            Refusal(
                RefusalReason.IMPLEMENTATION_GAP,
                "no longitudinal benchmarking derivation is registered",
                alternative=NO_ALTERNATIVE,
                # F16 part (c) holds the omitted-variable bound on a longitudinal fit,
                # which a benchmark calibrates.
                roadmap="F16",
            )
            if longitudinal
            else declared_refusal
        )

        def standard(
            operation: str,
            *,
            artifacts: Sequence[str],
            interpretation: str,
            cost: Literal["cheap", "moderate", "expensive"] = "cheap",
            requires_arguments: Sequence[str] = (),
        ) -> AssessmentCapability:
            return _capability(
                operation,
                family,
                artifacts=artifacts,
                interpretation=interpretation,
                cost=cost,
                available=available,
                status=status,
                refusal=declared_refusal,
                requires_arguments=requires_arguments,
            )

        def tilt(operation: str, *, interpretation: str) -> AssessmentCapability:
            """The two MNAR analyses, which share every field but their interpretation.

            Three cases, not two.  A fit the tilt table admits can run the tilt.  A fit
            with no missing outcome is answering a question about a functional with no
            observation mechanism in it, which is ``not_applicable``.  Every other rule
            names a derivation the package does not have, which is ``unavailable``.  The
            reason is the sentence the call raises, so the row cannot advertise a fit the
            call then refuses.
            """
            if tilt_rule is None:
                status = AssessmentStatus.PASSED
            elif tilt_rule[0] == "missing_outcome":
                status = AssessmentStatus.NOT_APPLICABLE
            else:
                status = AssessmentStatus.UNAVAILABLE
            return _capability(
                operation,
                family,
                artifacts=("observation mechanism", "published tilt identification"),
                execution="retarget",
                cost="moderate",
                interpretation=interpretation,
                available=tilt_rule is None,
                status=status,
                refusal=None if tilt_rule is None else tilt_rule[1],
            )

        rows = (
            standard(
                "omitted_confounding",
                artifacts=("fitted representer", "outcome residuals"),
                interpretation="omitted-confounder bias for the fitted orthogonal score",
            ),
            standard(
                "robustness_value",
                artifacts=("fitted representer", "outcome residuals"),
                interpretation="confounding strength needed to move the estimate to its null",
            ),
            standard(
                "elements",
                artifacts=("fitted representer", "outcome residuals"),
                interpretation="raw components of the omitted-confounder bias bound",
                # The elements describe one draw, so a fit with several names the draw.
                requires_arguments=(
                    ("repeat",) if int(getattr(self._result, "n_repeats", 1)) > 1 else ()
                ),
            ),
            _capability(
                "benchmark",
                artifacts=("fitted estimator configuration",),
                execution="refit",
                deterministic=False,
                cost="expensive",
                interpretation="calibration against named observed covariates",
                available=available,
                status=status,
                refusal=benchmark_refusal_row,
                requires_arguments=("covariates",),
                accepts_random_state=True,
                requires_replay="refit_nuisances",
                family=family,
            ),
            _capability(
                "simulated_confounding",
                artifacts=("fitted estimator configuration", "analysis data"),
                execution="refit",
                deterministic=False,
                cost="expensive",
                interpretation="estimate movement under a simulated common cause",
                # AdaptiveIPTW declares the replay (``simulated_confounding_replay``), and
                # the call's own rules refuse what it cannot replay.
                methods=POINT_METHODS_WITH_IPTW if family == "point" else None,
                available=simulated_refusal is None,
                status=(
                    AssessmentStatus.PASSED
                    if simulated_refusal is None
                    else AssessmentStatus.UNAVAILABLE
                ),
                refusal=simulated_refusal,
                # A longitudinal fit reports no bare ``ate``, so the call names its estimand.
                requires_arguments=("grid", "estimand")
                if continuous or needs_estimand or longitudinal
                else ("grid",),
                accepts_random_state=True,
                requires_replay="refit_nuisances",
                family=family,
            ),
            standard(
                "contour",
                artifacts=("fitted representer", "outcome residuals"),
                interpretation="bias bounds over a grid of confounding strengths",
                cost="moderate",
            ),
            self._evalue_row(),
            tilt(
                "missingness",
                interpretation="departure from missing-at-random identification",
            ),
            tilt(
                "tipping_gamma",
                interpretation="missingness departure at which the conclusion reaches its null",
            ),
            _marginal_row(self._result, family),
        )
        return rows

    def _projection_rows(self) -> tuple[AssessmentCapability, ...]:
        """The rows of a projection fit (P1 PR 3).

        The five omitted-variable rows read the bound's own fit-wide refusals, which admit a
        difference-scale coefficient and refuse the log ratio and strata. ``evalue`` refuses
        with R-evalue-slope or R-evalue-constant, and the other four rows keep R9, before
        any of their fit-wide rules reads an axis it has no entry for.
        """
        from .sensitivity.omitted_variable import fit_wide_bound_refusal

        family = _family(self._result)
        bound_refusal = fit_wide_bound_refusal(self._result)
        available = bound_refusal is None
        status = AssessmentStatus.PASSED if available else AssessmentStatus.UNAVAILABLE
        bound = {
            "omitted_confounding": (
                "omitted-confounder bias for the fitted orthogonal score",
                "cheap",
            ),
            "robustness_value": (
                "confounding strength needed to move the estimate to its null",
                "cheap",
            ),
            "elements": ("raw components of the omitted-confounder bias bound", "cheap"),
            "contour": ("bias bounds over a grid of confounding strengths", "moderate"),
        }
        rows = []
        for operation in SENSITIVITY_ROUTES:
            if operation in bound:
                interpretation, cost = bound[operation]
                repeats = int(getattr(self._result, "n_repeats", 1)) > 1
                rows.append(
                    _capability(
                        operation,
                        family,
                        artifacts=("fitted representer", "outcome residuals"),
                        interpretation=interpretation,
                        cost=cost,  # type: ignore[arg-type]
                        available=available,
                        status=status,
                        refusal=bound_refusal,
                        requires_arguments=(
                            ("repeat",) if operation == "elements" and repeats else ()
                        ),
                    )
                )
            elif operation == "benchmark":
                rows.append(
                    _capability(
                        "benchmark",
                        artifacts=("fitted estimator configuration",),
                        execution="refit",
                        deterministic=False,
                        cost="expensive",
                        interpretation="calibration against named observed covariates",
                        available=available,
                        status=status,
                        refusal=bound_refusal,
                        requires_arguments=("covariates",),
                        accepts_random_state=True,
                        requires_replay="refit_nuisances",
                        family=family,
                    )
                )
            else:
                refusal = (
                    projection_evalue_refusal(self._result)
                    if operation == "evalue"
                    else projection_sensitivity_refusal(operation)
                )
                rows.append(
                    _capability(
                        operation,
                        family,
                        artifacts=(),
                        interpretation="not defined for a projection coefficient",
                        available=False,
                        status=AssessmentStatus.UNAVAILABLE,
                        refusal=refusal,
                    )
                )
        return tuple(rows)

    @cached_property
    def _evalue_selections(self) -> dict[str | None, Any]:
        return {}

    def _evalue_selection(self, estimand: str | None) -> Any:
        from .sensitivity.evalue import _EValueRefusal, _select_evalue

        if estimand not in self._evalue_selections:
            try:
                selected: Any = _select_evalue(self._result, estimand)
            except _EValueRefusal as error:
                selected = (error.status, error.refusal)
            self._evalue_selections[estimand] = selected
        selected = self._evalue_selections[estimand]
        if isinstance(selected, tuple):
            status, cached = selected
            raise _EValueRefusal(
                status,
                cached.condition,
                reason=cached.reason,
                alternative=cached.alternative,
                roadmap=cached.roadmap,
            )
        return selected

    def _continuous_simulated_row(self) -> AssessmentCapability:
        """The ``simulated_confounding`` row of a continuous-time survival fit (X101 part (b)).

        The surface replays event and censoring times under a latent shift of the
        cause-specific hazards and refits the stored estimator in every cell.  It is refused
        only on a result that holds no estimator or data.
        """
        from .sensitivity._simulated_confounding_continuous import (
            continuous_survival_simulated_refusal,
        )

        refusal = continuous_survival_simulated_refusal(self._result)
        return _capability(
            "simulated_confounding",
            CONTINUOUS_SURVIVAL_FAMILY,
            artifacts=("fitted estimator configuration", "analysis data"),
            execution="refit",
            deterministic=False,
            cost="expensive",
            interpretation="estimate movement under a simulated common cause",
            available=refusal is None,
            status=AssessmentStatus.PASSED if refusal is None else AssessmentStatus.UNAVAILABLE,
            refusal=refusal,
            # A continuous-time fit reports no bare ``ate``, so the call names its estimand.
            requires_arguments=("grid", "estimand"),
            accepts_random_state=True,
            requires_replay="refit_nuisances",
        )

    def _evalue_row(self, estimand: str | None = None) -> AssessmentCapability:
        from .sensitivity.evalue import _DERIVED_RR, _EValueRefusal
        from .sensitivity.positivity import refits_reduced_regressions

        expensive = False
        status: AssessmentStatus
        refusal: Refusal | None
        execution: Literal["summarize", "retarget", "refit"]
        requires_arguments: tuple[str, ...]
        try:
            selected = self._evalue_selection(estimand)
        except _EValueRefusal as error:
            # A refused row is refused, whichever status it carries.  Reporting
            # ``available=True`` beside a deferral published ``available: True | status:
            # passed | reason: an E-value needs one contrast`` on a multi-arm fit, and the
            # bare call the row invited then raised.  ``_dispatch`` skips ``_require`` for
            # an explicit ``estimand``, so a caller who supplies one still runs.
            available = False
            status = error.status
            refusal = error.refusal
            execution = "summarize"
            # The argument that lifts the deferral. Only a deferral has one: an
            # unsupported contrast is not a choice the caller can make.
            requires_arguments = ("estimand",) if status is AssessmentStatus.DEFERRED else ()
        else:
            available, status, refusal = True, AssessmentStatus.PASSED, None
            execution = "retarget" if selected.branch == _DERIVED_RR else "summarize"
            if "response_sd" in selected.features:
                # One more outcome regression, of Y^2, fitted on the fit's folds.
                execution = "refit"
            if selected.branch == _DERIVED_RR and refits_reduced_regressions(self._result):
                # A guarded DR-TMLE fit refits every reduced regression on every fold to
                # retarget the ratio, and an AdaptiveIPTW fit refits its reduced regression in
                # each targeting round, as their truncation curves do (X178-F2). So the default
                # run defers it and the cache pins its answer.
                execution, expensive = "refit", True
            requires_arguments = ()
        return _capability(
            "evalue",
            _family(self._result),
            artifacts=("structured arm contrast", "ratio or derivation artifacts"),
            interpretation=(
                "equal-strength risk-ratio associations needed to explain away an effect"
            ),
            methods=POINT_METHODS_WITH_IPTW if _family(self._result) == "point" else None,
            available=available,
            status=status,
            refusal=refusal,
            execution=execution,
            cost="expensive" if expensive else "moderate" if execution == "refit" else "cheap",
            requires_arguments=requires_arguments,
            requires_replay="retarget_cached_nuisances" if expensive else None,
        )

    def _capability_for_arguments(
        self, operation: str, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        if (
            operation == "evalue"
            and _family(self._result) not in _REFUSED_SENSITIVITY_FAMILIES
            and not _is_projection(self._result)
        ):
            # The E-value selects for itself from a ``None`` sentinel rather than through
            # ``SENSITIVITY_ROUTES``, so its row is rebuilt for the requested estimand. A
            # projection fit keeps its declared R9 row, which its call raises (Fix-15).
            return self._evalue_row(arguments.get("estimand"))
        return super()._capability_for_arguments(operation, arguments)

    #: ``benchmark`` resolves ``covariates``, ``marginal_bounds`` and
    #: ``simulated_confounding`` resolve ``estimand``, and ``tipping_gamma`` resolves
    #: ``use_ci``.
    _request_gates: ClassVar[Mapping[str, str]] = {
        "benchmark": "_benchmark_gated",
        "marginal_bounds": "_marginal_estimand_gated",
        "simulated_confounding": "_simulated_confounding_gated",
        "tipping_gamma": "_tipping_interval_gated",
    }

    #: The operations whose call takes ``assume_consistent_mechanism=True``.
    _CONSISTENT_MECHANISM_OPERATIONS: ClassVar[frozenset[str]] = frozenset(
        {"omitted_confounding", "robustness_value", "contour"}
    )

    def _request_gated(
        self, capability: AssessmentCapability, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        """Lift the bound's fit-wide refusal for a consistent-mechanism request first.

        A DR-TMLE or a selecting C-TMLE fit refuses the bare bound, and
        ``assume_consistent_mechanism=True`` lifts that one rule.  The row then reads
        :func:`~cleverly.sensitivity.omitted_variable.consistent_mechanism_refusal`, which
        the call raises from too.  A row refused for any other reason stays refused.  This
        gate runs before the base request gate, so the base gate sees the lifted row.
        """
        if capability.operation in self._CONSISTENT_MECHANISM_OPERATIONS and arguments.get(
            "assume_consistent_mechanism"
        ):
            capability = self._consistent_mechanism_gated(capability, arguments)
        return super()._request_gated(capability, arguments)

    def _consistent_mechanism_gated(
        self, capability: AssessmentCapability, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        """Resolve an omitted-variable row for ``assume_consistent_mechanism=True``."""
        from .sensitivity.omitted_variable import (
            _FIT_WIDE_BOUND_RULES,
            CONSISTENT_MECHANISM_METHODS,
            consistent_mechanism_refusal,
            fit_wide_bound_refusal,
        )

        method = getattr(self._result, "fitted_method", None)
        if capability.available or method not in CONSISTENT_MECHANISM_METHODS:
            return capability
        lifted = dict(_FIT_WIDE_BOUND_RULES)[method](self._result)
        if lifted is None or capability.refusal != fit_wide_bound_refusal(self._result):
            return capability
        declared = consistent_mechanism_refusal(self._result, arguments.get("mechanism_learner"))
        if declared is not None:
            return replace(capability, refusal=declared)
        runnable = replace(capability, available=True, status=AssessmentStatus.PASSED, refusal=None)
        # The replay gate skipped the refused row in ``_gated_map``, so it applies here.
        return _replay_gated(runnable, replayability(self._result))

    def _benchmark_gated(
        self, capability: AssessmentCapability, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        """Resolve the ``benchmark`` row from the call's predicate.

        :func:`~cleverly.sensitivity.omitted_variable.benchmark_refusal` is what the call
        raises from, and :func:`_argument_resolved` applies the request rule to
        ``covariates``.  A fit with one covariate reads ``unavailable``, because the refit
        cannot drop the only covariate and no other value exists.  On a fit with two or
        more, the bare row keeps its declared ``covariates`` argument, and a request that
        names every covariate reads ``unavailable``.  A named ``estimand`` reaches the
        predicate too, which refuses a strata covariate on a learned-rule stratum value.
        """
        from .sensitivity.omitted_variable import _benchmark_covariates, benchmark_refusal

        return _argument_resolved(
            capability,
            "covariates",
            arguments.get("covariates"),
            lambda covariates: benchmark_refusal(
                self._result, covariates, arguments.get("estimand")
            ),
            tuple((name,) for name in _benchmark_covariates(self._result.data)),
        )

    def _marginal_estimand_gated(
        self, capability: AssessmentCapability, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        """Resolve the ``marginal_bounds`` row for a named estimand from the call's predicate.

        The bare row already reads the default estimand (:func:`_marginal_row`). A request
        that names one reads
        :func:`~cleverly.sensitivity.marginal.marginal_estimand_refusal` at it, which the call
        raises from: an estimate whose status withholds the interval, or that carries
        ``"few_cluster_estimand_plugin"`` or ``"unmeasured_estimand_plugin"``, reads
        ``unavailable`` with the call's sentence.
        """
        from .sensitivity.marginal import marginal_estimand_refusal

        def declared(estimand: str | None) -> Refusal | None:
            return None if estimand is None else marginal_estimand_refusal(self._result, estimand)

        return _argument_resolved(capability, "estimand", arguments.get("estimand"), declared, ())

    def _simulated_confounding_gated(
        self, capability: AssessmentCapability, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        """Resolve the ``simulated_confounding`` row from the call's predicate.

        :func:`~cleverly.sensitivity._simulated_confounding_request.simulated_confounding_refusal`
        is what the call raises from, and :func:`_argument_resolved` applies the request
        rule to ``estimand``.  The request's ``benchmark_covariates`` stay fixed, so a
        request that names a categorical or a constant covariate reads ``unavailable``
        with the call's sentence.  So does a request for a natural-course mean or a
        zero-delta policy mean.  An omitted estimand is the one the call reports: the sole
        eligible parameter this facade fills in, or the signature default ``"ate"``.  The
        bare row of a natural-course fit therefore reads ``unavailable``, because no
        reported parameter runs.
        """
        from .sensitivity._simulated_confounding_request import simulated_confounding_refusal

        covariates = arguments.get("benchmark_covariates", ())

        def declared(estimand: str | None) -> Refusal | None:
            if estimand is None:
                estimand = self._argument_default(capability.operation, "estimand")
            return simulated_confounding_refusal(self._result, estimand, covariates)

        return _argument_resolved(
            capability,
            "estimand",
            arguments.get("estimand"),
            declared,
            tuple(self._result.estimates),
        )

    def _tipping_interval_gated(
        self, capability: AssessmentCapability, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        """Resolve the ``tipping_gamma`` row for its ``null_hypothesis`` and ``use_ci``.

        A request whose parameter is a level, which has no null of its own, defers on
        ``null_hypothesis`` in the sentence
        :func:`~cleverly.sensitivity.missingness.tipping_null_refusal` gives, the one the
        call raises.  The argument joins ``requires_arguments`` on this deferred row only:
        on the declared row it would turn every bare call into a missing argument.

        The interval search follows the limit of the targeted tilt, which some tilted
        parameters carry off ``gamma = 0`` and others do not.  A parameter without one makes
        the row unavailable in the sentence
        :func:`~cleverly.sensitivity.missingness.tipping_interval_refusal` gives, before the
        call.  A fit with an estimate that supplies no inference, such as a constant-node
        parameter, makes the row unavailable with the inference refusal.  The default point
        search stays available, which is why a request without ``use_ci`` reads the row
        unchanged.

        The interval refusals come first, as in the call: an availability refusal outranks
        a missing argument.
        """
        from .sensitivity.missingness import (
            _TIPPING_INTERVAL_OPERATION,
            _resolve_tipping_estimand,
            tipping_interval_refusal,
        )

        # The estimand the call searches: the named one, else the one the call resolves a
        # bare request to.  The estimand gate has already deferred an ambiguous one.
        estimand = _resolve_tipping_estimand(self._result, arguments.get("estimand"), strict=False)
        if not arguments.get("use_ci"):
            return self._tipping_null_gated(capability, arguments, estimand)
        if capability.available:
            target = tipping_interval_refusal(self._result, estimand)
            if target is not None:
                return replace(
                    capability,
                    available=False,
                    status=AssessmentStatus.UNAVAILABLE,
                    refusal=target,
                )

        status = precedent_status(
            estimate.inference for estimate in self._result.estimates.values()
        )
        if supplies_inference(status):
            return self._tipping_null_gated(capability, arguments, estimand)
        return replace(
            capability,
            available=False,
            status=AssessmentStatus.UNAVAILABLE,
            refusal=inference_refusal(_TIPPING_INTERVAL_OPERATION, status),
        )

    def _tipping_null_gated(
        self, capability: AssessmentCapability, arguments: Mapping[str, Any], estimand: str
    ) -> AssessmentCapability:
        """Defer an available ``tipping_gamma`` row whose parameter has no null of its own."""
        from .sensitivity.missingness import tipping_null_refusal

        if not capability.available or arguments.get("null_hypothesis") is not None:
            return capability
        level = tipping_null_refusal(self._result, estimand)
        if level is None:
            return capability
        return replace(
            capability,
            available=False,
            status=AssessmentStatus.DEFERRED,
            refusal=level,
            requires_arguments=(*capability.requires_arguments, "null_hypothesis"),
        )

    def _estimand_candidates(self, operation: str) -> tuple[str, ...]:
        """The reported parameters a routed sensitivity analysis may be asked to choose.

        The gate is the target's signature: a route whose ``estimand`` defaults to the
        bare ``"ate"`` faces the choice, and ``evalue``, which defaults to ``None``, and
        ``missingness``, which takes no estimand, do not.  It is not
        ``needs_estimand``, which answers where the estimand goes rather than whether
        there is one.  ``benchmark`` takes ``covariates`` positionally and the same
        ambiguous default by keyword, and reading the positional flag left its row alone.

        ``simulated_confounding`` answers for ratio and population attributable contrasts
        too, so it consults its own eligible set first and falls back to the linear set
        when that set names no single parameter. The rest are functionals of one linear
        contrast, and their eligible set is the arm-indexed one, with the regime, shift
        and MSM parameters that the omitted-variable bound covers.

        Parameters
        ----------
        operation : str
            Declared sensitivity operation.

        Returns
        -------
        tuple of str
            Eligible reported names, empty when the route settles its own estimand.
        """
        if operation == "marginal_bounds":
            # Its ``estimand=None`` resolves to the fit's own reported parameter, and the
            # call raises when that leaves a choice (Fix-15), so the row defers on the same
            # candidates rather than run on a parameter the fit did not report.
            from .sensitivity.marginal import default_estimand_candidates

            candidates = default_estimand_candidates(self._result)
            return () if len(candidates) == 1 else candidates
        if operation == "tipping_gamma":
            # Its ``estimand=None`` resolves by this same rule inside the call, which raises
            # on several candidates, so the row defers on them and a sole one is filled.
            from .sensitivity.missingness import _tilt_target_names

            return _default_estimand_candidates(self._result, _tilt_target_names(self._result))
        function, _ = self._routed_callable(operation)
        if not _defaults_to_ambiguous_estimand(function):
            return ()
        if operation == "simulated_confounding" and _family(self._result) == (
            CONTINUOUS_SURVIVAL_FAMILY
        ):
            # Every reported continuous-time estimate runs, so each one is a candidate.
            return tuple(self._result.estimates)
        if operation == "simulated_confounding":
            from .sensitivity._simulated_confounding_request import (
                _eligible_binary_parameter_names,
            )

            binary = _default_estimand_candidates(
                self._result, _eligible_binary_parameter_names(self._result)
            )
            if len(binary) == 1:
                return binary
        from .sensitivity._parameters import arm_parameters
        from .sensitivity.omitted_variable import axis_parameters

        # A regime, shift or MSM fit reports no arm parameter, and the bound answers for
        # its own parameters (X82 part G).
        eligible = {**arm_parameters(self._result), **axis_parameters(self._result)}
        return _default_estimand_candidates(self._result, eligible)

    def omitted_confounding(self, *args: Any, **kwargs: Any) -> SensitivityBounds:
        """Bound omitted-confounder bias for a reported estimand.

        Parameters
        ----------
        *args, **kwargs
            Forwarded to :func:`cleverly.sensitivity.omitted_variable_bounds`, without its
            first argument, which this facade supplies from the fitted result.

        Returns
        -------
        SensitivityBounds
            Bias bounds for each requested estimand.

        See Also
        --------
        cleverly.sensitivity.omitted_variable_bounds : The same bound as a free function.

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
        >>> bounds = result.sensitivity.omitted_confounding(cf_y=0.05, cf_d=0.05)
        >>> bounds.lower < result["ate"].psi < bounds.upper
        True
        """
        return self._dispatch("omitted_confounding", args, kwargs)

    def robustness_value(self, *args: Any, **kwargs: Any) -> RobustnessValue:
        """Return the confounding strength needed to cross the null.

        Parameters
        ----------
        *args, **kwargs
            Forwarded to :func:`cleverly.sensitivity.robustness_value`, without its
            first argument, which this facade supplies from the fitted result.

        Returns
        -------
        RobustnessValue
            A ``dict`` of the null-crossing strengths for the estimate and confidence
            limit, plus the maximum-bias scale, with a printed ``summary()``.

        See Also
        --------
        cleverly.sensitivity.robustness_value : The same value as a free function.
        """
        return self._dispatch("robustness_value", args, kwargs)

    def elements(self, *args: Any, **kwargs: Any) -> SensitivityElements:
        """Return the variance elements used by omitted-variable bounds.

        Parameters
        ----------
        *args, **kwargs
            Forwarded to :func:`cleverly.sensitivity.sensitivity_elements`, without its
            first argument, which this facade supplies from the fitted result.

        Returns
        -------
        SensitivityElements
            The variance elements the omitted-variable bounds are built from.

        See Also
        --------
        cleverly.sensitivity.sensitivity_elements : The same elements as a free function.
        """
        return self._dispatch("elements", args, kwargs)

    def benchmark(self, *args: Any, **kwargs: Any) -> BenchmarkResult:
        """Benchmark confounding strength against observed covariates.

        Parameters
        ----------
        *args, **kwargs
            Forwarded to :func:`cleverly.sensitivity.benchmark`, without its
            first argument, which this facade supplies from the fitted result.

        Returns
        -------
        BenchmarkResult
            Confounding strength expressed in units of the named observed covariates.

        See Also
        --------
        cleverly.sensitivity.benchmark : The same benchmark as a free function.

        Notes
        -----
        A name the fit does not adjust for raises ``DataError`` before any refusal, as the
        free function raises it.
        """
        # The malformed argument first, through the check the function runs first, so the
        # facade and the function report an unknown name before any refusal. A
        # longitudinal, curve or dose-response fit has no covariate list to check a name
        # against, and its row refuses every request.
        args, kwargs = _single_pass(args, kwargs)
        if _family(self._result) not in (
            "longitudinal",
            AUGMENTED_TRIAL_FAMILY,
            CONTINUOUS_SURVIVAL_FAMILY,
            CONTINUOUS_LONGITUDINAL_FAMILY,
            "effect_modification",
            "dose_response",
            "mediation",
        ):
            bound = self._bind_arguments("benchmark", kwargs, partial=True, args=args)
            _validate_benchmark_arguments(self._result, bound)
        return self._dispatch("benchmark", args, kwargs)

    def contour(self, *args: Any, **kwargs: Any) -> SensitivityContour:
        """Evaluate bias bounds over a confounding-strength grid.

        Parameters
        ----------
        *args, **kwargs
            Forwarded to :func:`cleverly.sensitivity.contour_data`, without its
            first argument, which this facade supplies from the fitted result.

        Returns
        -------
        SensitivityContour
            Bias bounds over the requested grid of confounding strengths; ``to_frame()``
            gives the long frame.

        See Also
        --------
        cleverly.sensitivity.contour_data : The same grid as a free function.
        """
        return self._dispatch("contour", args, kwargs)

    def simulated_confounding(self, *args: Any, **kwargs: Any) -> SimulatedConfoundingResult:
        """Refit across a simulated common-cause strength grid.

        Parameters
        ----------
        *args, **kwargs
            Forwarded to :func:`cleverly.sensitivity.simulated_confounding`, without its
            first argument, which this facade supplies from the fitted result.

        Returns
        -------
        SimulatedConfoundingResult
            Qualitative estimate movements on the scale of the surface, and retained cell
            failures.

        See Also
        --------
        cleverly.sensitivity.simulated_confounding : The same surface as a free function.
        """
        return self._dispatch("simulated_confounding", args, kwargs)

    def evalue(self, *args: Any, **kwargs: Any) -> EValue:
        """Return an E-value on the risk-ratio scale.

        Parameters
        ----------
        *args, **kwargs
            Forwarded to :func:`cleverly.sensitivity.evalue`, without its
            first argument, which this facade supplies from the fitted result.

        Returns
        -------
        EValue
            The risk ratio that a confounder's associations with the treatment and with the
            outcome would each need, if equal, to explain the effect away. Unequal
            associations can trade off.

        See Also
        --------
        cleverly.sensitivity.evalue : The same E-value as a free function.
        """
        return self._dispatch("evalue", args, kwargs)

    def marginal_bounds(self, *args: Any, **kwargs: Any) -> MarginalSensitivityBounds:
        """Bound an arm mean or the ATE under the marginal sensitivity model.

        Parameters
        ----------
        *args, **kwargs
            Forwarded to :func:`cleverly.sensitivity.marginal_sensitivity_bounds`, without
            its first argument, which this facade supplies from the fitted result.

        Returns
        -------
        MarginalSensitivityBounds
            One row of bounds per sensitivity parameter value.

        See Also
        --------
        cleverly.sensitivity.marginal_sensitivity_bounds : The same bounds as a free function.
        """
        return self._dispatch("marginal_bounds", args, kwargs)

    def missingness(self, *args: Any, **kwargs: Any) -> MissingnessTilt:
        """Vary unobserved-outcome odds under a missingness tilt.

        Parameters
        ----------
        *args, **kwargs
            Forwarded to :func:`cleverly.sensitivity.missingness_tilt`, without its
            first argument, which this facade supplies from the fitted result.

        Returns
        -------
        MissingnessTilt
            The tilt. Each row of ``to_frame()`` gives one tilt value and estimand.
            The final ``interval_status`` column tells how to read its bounds.

        See Also
        --------
        cleverly.sensitivity.missingness_tilt : The same tilt as a free function.
        """
        return self._dispatch("missingness", args, kwargs)

    def tipping_gamma(self, *args: Any, **kwargs: Any) -> float | None:
        """Find the missingness tilt at which the estimate crosses its null.

        Parameters
        ----------
        *args, **kwargs
            Forwarded to :func:`cleverly.sensitivity.tipping_gamma`, without its
            first argument, which this facade supplies from the fitted result.

        Returns
        -------
        float or None
            The tilt at which the requested estimand reaches its null.

        See Also
        --------
        cleverly.sensitivity.tipping_gamma : The same search as a free function.
        """
        return self._dispatch("tipping_gamma", args, kwargs)

    def _dispatch(self, operation: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """Refuse by the declared capability, then call the declared implementation."""
        args, kwargs = _single_pass(args, kwargs)
        self._require_call(operation, args, kwargs)
        return self._invoke(operation, args, kwargs)

    def _require_call(
        self, operation: str, args: tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> None:
        """Refuse a call by its row, unless an explicit estimand is the call's to answer."""
        explicit_evalue = operation == "evalue" and (bool(args) or "estimand" in kwargs)
        # The marginal bounds refuse a withheld default estimand by row; a named one is the
        # call's to answer, and the call asks the fit-level refusal itself.
        explicit_evalue = explicit_evalue or (
            operation == "marginal_bounds" and kwargs.get("estimand") is not None
        )
        # A structural, adaptive TMLE, curve, dose-response or projection fit declares every
        # row refused, and a continuous-time survival fit every row but the E-value, so an
        # explicit estimand lifts none of those.
        if (
            not explicit_evalue
            or _family(self._result) in _REFUSED_SENSITIVITY_FAMILIES
            or (_family(self._result) == CONTINUOUS_SURVIVAL_FAMILY and operation != "evalue")
            or _is_projection(self._result)
        ):
            # The omitted-variable rows read the request, which can lift their refusal, and the
            # benchmark row reads its covariates, which a projection fit refuses or runs by
            # whether the declared basis reads them.
            request: Mapping[str, Any] | None = None
            if operation in self._CONSISTENT_MECHANISM_OPERATIONS:
                request = kwargs
            elif operation == "benchmark":
                # The row reads the covariates however they are passed: a positional one is
                # benchmark's first argument after the result.
                request = {"covariates": args[0], **kwargs} if args else kwargs
            elif operation == "tipping_gamma":
                # The row reads the estimand, ``null_hypothesis`` and ``use_ci``; a positional
                # estimand is the first argument after the result.
                request = {"estimand": args[0], **kwargs} if args else kwargs
            self._require(operation, request)

    def _with_default_parameter(
        self, operation: str, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Supply the estimand only when the fit leaves no choice about which one.

        These analyses default to ``"ate"``, which a multi-arm fit never reports under that
        bare name -- it reports ``"ate[medium vs low]"``.  Filling the gap is worth doing
        when exactly one reported parameter is one the analysis applies to, and is a
        scientific choice made on the caller's behalf as soon as there are two: picking the
        first would answer about ``ey1`` on an ``ey1``/``ey0`` fit, silently returning a
        statement about a counterfactual mean to someone who asked about an effect.

        Which parameters are eligible is :meth:`_estimand_candidates`, and a combined
        report reads the same method to decide that the row is deferred rather than
        unavailable.  Both answers have to come from one predicate: while they did not,
        this method declined to guess between two contrasts and the row beside it still
        said the analysis was runnable.

        A direct call still hears the analysis refuse for itself when the choice stays
        ambiguous, and that refusal names every parameter it could have answered for.
        :func:`~cleverly.sensitivity.omitted_variable.resolve_parameter` and
        :func:`~cleverly.sensitivity.missingness.missingness_tilt` write those lists.
        :func:`~cleverly.sensitivity.simulated_confounding.simulated_confounding` refuses on
        its own ``"ate"`` default instead. Its binary selection message lists only the
        arm, fixed-regime, and identity-MSM aliases the stored estimator can replay.
        Every alias that estimator's own
        boundary refuses is dropped, not natural-course means alone. Its continuous
        selection message omits a zero-delta policy mean, which is the natural course and
        which the surface cannot assess.

        Parameters
        ----------
        operation : str
            Routed sensitivity operation, which selects the eligible parameter set.
        args : tuple
            Positional arguments the caller gave the facade method.
        kwargs : dict
            Keyword arguments the caller gave the facade method.

        Returns
        -------
        tuple
            The positional and keyword arguments, one of them naming the estimand when
            this fit leaves exactly one eligible parameter.
        """
        positional = SENSITIVITY_ROUTES[operation].needs_estimand
        # Where the name goes is ``needs_estimand``; whether there is one to supply is the
        # signature, which :meth:`_estimand_candidates` reads. ``benchmark`` takes its
        # estimand by keyword, so a positional substitution would pass a parameter name
        # as ``covariates``, and a positional argument the caller wrote there is not an
        # estimand and does not settle the choice.
        if "estimand" in kwargs or (positional and args):
            return args, kwargs
        candidates = self._default_candidates(operation)
        if len(candidates) != 1:
            return args, kwargs
        if positional:
            return (candidates[0], *args), kwargs
        return args, {**kwargs, "estimand": candidates[0]}

    def _default_candidates(self, operation: str) -> tuple[str, ...]:
        """The parameters :meth:`_with_default_parameter` picks the sole one of.

        :meth:`_estimand_candidates` here; the exposure-ranking composer binds a request as
        its first candidate's facade does, so it answers with that candidate's.
        """
        return self._estimand_candidates(operation)

    def run_all(
        self,
        *,
        include_refits: bool = False,
        include_retargets: bool = False,
        arguments: Mapping[str, Mapping[str, Any]] | None = None,
        random_state: int | None = None,
    ) -> DiagnosticReport:
        """Run available sensitivity analyses that need no new arguments.

        Parameters
        ----------
        include_refits : bool
            Include operations that refit nuisance models.
        include_retargets : bool
            Include moderate retargets; cheap E-value retargets run by default.
        arguments : mapping or None
            Per-operation keyword arguments.
        random_state : int or None
            Common seed for stochastic refit operations.

        Returns
        -------
        DiagnosticReport
            One item for every declared sensitivity operation.
        """
        return self._run_all(
            include_refits=include_refits,
            include_retargets=include_retargets,
            supplied=self._validated_arguments(arguments, random_state),
            random_state=random_state,
        )


# ------------------------------------------------------------------------- cache eviction

#: Operations whose answer is computed again bit for bit from stored artifacts and stored
#: answers alone. A combined report reads its rows back from their own entries.
_EVICTABLE_OPERATIONS: frozenset[str] = frozenset(
    {"validate", "diagnostics.influence", "diagnostics.run_all", "sensitivity.run_all"}
)


def _cache_eviction_rule(
    result: Any, operation: str, args: Sequence[Any], kwargs: Mapping[str, Any]
) -> bool:
    """Whether an answer to this request may be dropped from a budgeted cache.

    Only a request that resolves to a ``summarize`` or ``retarget`` row declared
    deterministic from saved artifacts qualifies. Every refit is kept, whatever its seed: a
    seed fixes only the randomness the package routes through it, and a learner's nested
    splitter or a user callback can read global state. A bound under an assumed consistent
    mechanism refits the treatment learner on a selecting C-TMLE fit, so it is kept too, as is
    the nuisance report of a two-phase fit, whose inverse-weight reading refits the
    ``phase_one_learner`` for its augmentation.
    """
    if operation in _EVICTABLE_OPERATIONS:
        return True
    surface, _, name = operation.partition(".")
    if surface not in ("diagnostics", "sensitivity"):
        return False
    if kwargs.get("assume_consistent_mechanism"):
        return False
    if operation == "diagnostics.nuisance_models" and _recorded_rows(result.data) is not None:
        return False
    facade = getattr(result, surface)
    if name not in {row.operation for row in facade.capabilities}:
        return False
    row = facade._capability_for_arguments(name, dict(kwargs))
    return row.execution in ("summarize", "retarget") and bool(row.deterministic_from_saved)


_EVICTION_RULE[:] = [_cache_eviction_rule]
