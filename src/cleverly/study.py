"""Causal-question-first public workflow and typed scientific contracts."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Sized
from contextlib import suppress
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType, SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    Protocol,
    cast,
    overload,
    runtime_checkable,
)

import narwhals as nw
import numpy as np

from ._planned_fits import PlannedFits
from ._summary import Detail, Summary
from ._support import Support, combine_support
from ._typing import Family, FloatArray
from ._warnings import records_fit
from .bases import Constant, Modifiers, Sieve
from .data import CausalData
from .data.causal_data import (
    _label_list,
    _level_repr,
    _level_text,
    _require_string_labels,
    _vector_components,
)
from .data.known_mechanism import (
    KNOWN_CTMLE_REFUSAL,
    KNOWN_POLICY_CLASSIFIER_REFUSAL,
    KNOWN_SAMPLE_ADAPTIVE_IPTW_REFUSAL,
    KNOWN_SAMPLE_DRTMLE_GUARD_REFUSAL,
    MechanismLaw,
    check_mechanism_law,
    divided_treatment_at,
    divides_by_declaration,
    probability_columns,
)
from .data.mediation_data import MediationData
from .data.replicates import ReplicateDesign
from .data.treatment_covariates import (
    check_treatment_covariates,
    known_and_restricted,
    treatment_mechanism_restriction,
)
from .data.validate import RANDOMIZED_INTERCEPT
from .dose_response import DoseResponse
from .effect_modification import (
    CDE_CURVE_TOOLS_REFUSAL,
    TARGET_OF_SCALE,
    EffectModification,
    EffectModificationSet,
    conditional_contrast_alternative,
    effect_modification_data_refusal,
    effect_modification_ep_refusal,
    no_projection_target,
)
from .estimators import (
    CTMLE,
    DRTMLE,
    TMLE,
    AdaptiveIPTW,
    DoseResponseResult,
    DoseResponseTMLE,
    MediationResult,
    MediationTMLE,
    TMLEResult,
)
from .estimators import iptw as iptw_estimator
from .estimators._strata import check_stratified_projection_rank, check_stratified_targets
from .estimators.composite import missing_treatment_design_refusal
from .estimators.dose_response import dose_response_preflight
from .exceptions import (
    CapabilityError,
    CleverlyError,
    DataError,
    MethodConfigurationError,
    Refusal,
    RefusalReason,
)
from .inference.bootstrap import bootstrap_band
from .inference.multiplier import (
    SimultaneousBands,
    band_member,
    constant_arm_members,
    median_bands,
    simultaneous_bands,
)
from .interventions import Incremental, IPSISet, Policy, PolicySet, RegimeSet, Stochastic
from .interventions.base import (
    InterventionKind,
    NaturalCourse,
    refuse_mixed_interventions,
    split_natural_course,
)
from .interventions.learned import (
    LearnedRule,
    natural_course_intermediate_refusal,
    refuse_learned_rule_composition,
)
from .learners._settled import already_settled, own_copy
from .longitudinal import (
    IPSI,
    LTMLE,
    SDR,
    LongitudinalData,
    LongitudinalResult,
    ParametricGFormula,
    Repeated,
    SequentialGComputation,
    SequentialIPW,
    SurvivalCTMLE,
    SurvivalDRTMLE,
)
from .longitudinal import estimator as _sequential
from .longitudinal._target_descriptors import _regimen_roles
from .longitudinal.data import check_markov_order, markov_restriction
from .longitudinal.drift import RESTRICTED_MEAN_CONDITION
from .longitudinal.estimator import (
    BASELINE_MSM_REFUSAL,
    BASELINE_TILT_REFUSAL,
    GFORMULA_MARKOV_REFUSAL,
    GFORMULA_MIXED_NODE_REFUSAL,
    IPW_MTP_REFUSAL,
    _ReportedRows,
    _restricted_times,
    refuse_curve_functional,
    restriction,
)
from .longitudinal.regimen import (
    declares_mtp,
    declares_policy,
    declares_separable,
    declares_tilt,
    refuse_later_decisions,
    tilt_nodes,
)
from .longitudinal.separable import (
    SEPARABLE_COMBINATION_REFUSAL,
    SEPARABLE_METHOD_REFUSAL,
    separable_data_refusal,
)
from .methods import (
    ADAPTIVE_IPTW_LONGITUDINAL_REFUSAL,
    BASELINE_POINT_REFUSAL,
    IPSI_POINT_REFUSAL,
    IPW_POINT_REFUSAL,
    LTMLE_TILT_REFUSAL,
    SDR_POINT_REFUSAL,
    SDR_TILT_REFUSAL,
    AdaptiveIPTWMethod,
    AdaptiveTMLEMethod,
    CollaborativeTMLEMethod,
    DRTMLEMethod,
    EPMethod,
    EstimationMethod,
    GComputationMethod,
    IPSIMethod,
    IPWMethod,
    MethodAvailabilities,
    MethodAvailability,
    ParametricGFormulaMethod,
    RieszTMLEMethod,
    Runtime,
    SDRMethod,
    TMLEMethod,
    dose_response_estimator_kwargs,
    mediation_estimator_kwargs,
)
from .msm import (
    MSM,
    MSMSet,
    reads_numeric_levels,
    refuse_continuous_msm_mechanisms,
    tuple_level_refusal,
)
from .protocol import StudyProtocol, protocol_summary_lines
from .provenance import fingerprint_array
from .survival import ContinuousSurvivalResult, ContinuousSurvivalTMLE
from .survival.data import ContinuousSurvivalData, continuous_kwargs, static_arms
from .targets import TARGETS
from .targets.base import (
    INTERMEDIATE_MECHANISM,
    MEDIATED_INTERMEDIATE_MECHANISM,
    MEDIATED_TREATMENT_MECHANISM,
    MISSINGNESS_MECHANISM,
    OUTCOME_REGRESSION,
    PSEUDO_REGRESSION,
    TREATMENT_MECHANISM,
    TREATMENT_OBSERVATION_MECHANISM,
    TRIAL_MEMBERSHIP_MECHANISM,
    Identification,
    Interpretation,
    arm_alias,
    parameter_name,
    stratum_alias,
)
from .targets.builtin import (
    COMPLETE_OUTCOME_PREFIX,
    CONDITIONING_EVENT_PREFIX,
    CONSISTENCY_PREFIX,
    DR_DESIGN_CONDITIONAL_CLAUSE,
    DR_MECHANISM_HEAD,
    INTERMEDIATE_CAVEAT_PREFIX,
    MISSINGNESS_CAVEAT_PREFIX,
    NO_CONFOUNDING_PREFIX,
    REFERENCE_ONLY_POSITIVITY_PREFIX,
    TWO_ARM_POSITIVITY_PREFIX,
)
from .targets.population_intervention import (
    NATURAL_COURSE_TARGET,
    POPULATION_INTERVENTION_TARGETS,
)
from .utils.frames import as_frame, is_dataframe, numeric_column, own_frame

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .assessment import AssessmentReport
    from .effect_curves import EffectCurveResult
    from .estimators.atmle_result import AdaptiveTMLEResult
    from .estimators.ep import EPEstimator

__all__ = [
    "ATC",
    "ATE",
    "ATT",
    "BackdoorMeanContrast",
    "CausalResult",
    "CausalStudy",
    "ControlledDirectEffect",
    "CounterfactualMean",
    "DoseResponseCurve",
    "Estimand",
    "ExplicitAdjustmentProvider",
    "IdentificationProvider",
    "IdentifiedEffect",
    "IncrementalEffect",
    "IncrementalMean",
    "IncrementalMediation",
    "InterventionalMediation",
    "LearnedRuleContrast",
    "LearnedRuleValue",
    "LongPanel",
    "LongitudinalTreatment",
    "MSMProjection",
    "MediatedTreatment",
    "ModifiedTreatmentPolicy",
    "ModifiedTreatmentPolicyEffect",
    "NaturalCourseMean",
    "NaturalMediation",
    "OddsRatio",
    "OptimalRuleContrast",
    "OptimalRuleValue",
    "ParameterKey",
    "PointTreatment",
    "PopulationAttributableFraction",
    "PopulationAttributableRisk",
    "RegimeContrast",
    "RegimeMean",
    "RiskRatio",
    "StudyProtocol",
    "TimeToEvent",
    "TrialATE",
    "TrialWithExternalData",
]


@runtime_checkable
class Estimand(Protocol):
    """Define the public contract for a typed causal question.

    Parameters
    ----------
    *args, **kwargs
        Present because :func:`typing.runtime_checkable` gives a protocol a synthetic
        constructor. A protocol is implemented, not instantiated.

    Attributes
    ----------
    name : str
        Stable name used in parameter aliases and method dispatch.
    definition : str
    """

    name: str

    @property
    def definition(self) -> str:
        """Return the causal quantity in readable notation."""
        ...


@runtime_checkable
class CausalResult(Protocol):
    """Define operations shared by fitted causal-result families.

    Concrete point-treatment and longitudinal results provide this interface. Use the
    protocol when application code accepts either result family.

    Parameters
    ----------
    *args, **kwargs
        Present because :func:`typing.runtime_checkable` gives a protocol a synthetic
        constructor. A protocol is implemented, not instantiated.

    Attributes
    ----------
    estimates : mapping of str to ParameterEstimate
        Estimates keyed by stable parameter alias.
    identified_effect : IdentifiedEffect
        Causal question and identifying assumptions used for the fit.
    method : EstimationMethod
        Method configuration used for estimation.
    parameter_keys : mapping of str to ParameterKey
        Structured identities for the reported aliases.
    provenance : Provenance
        Runtime and dependency information for the fit.
    assessment_cache : mapping
        Saved diagnostic and sensitivity artifacts.
    assessment_family : str
        Result-owned capability family declaration.
    fitted_learners : FittedLearners or None
        The reported fit's fold learners under ``keep_learners=True``
        (:mod:`cleverly.learners.kept`), else ``None``. A family that keeps none returns
        ``None``.
    estimate : ParameterEstimate
        The sole parameter estimate. A concrete result raises ``ValueError`` here when it
        reports more than one parameter, so ``isinstance`` does not presence-check it.
        Use :meth:`psi` or item access to name the parameter you want.

    Notes
    -----
    :func:`typing.runtime_checkable` gives ``isinstance`` a presence check over every
    member this class body declares. On Python 3.11 that check reads each member with
    :func:`hasattr`, which *calls* a property and swallows only ``AttributeError``. A
    member whose read can raise anything else therefore turns ``isinstance`` into an
    exception. ``estimate`` is such a member, so this class declares it under
    :data:`typing.TYPE_CHECKING`: a type checker still sees it, and the runtime check
    does not read it. Add a new member here only when reading it on every supported
    result cannot raise.
    """

    estimates: Mapping[str, Any]
    identified_effect: Any
    method: Any
    parameter_keys: Mapping[str, Any]
    provenance: Any
    assessment_cache: Mapping[str, Any]
    assessment_family: str
    fitted_learners: Any

    if TYPE_CHECKING:  # pragma: no cover - kept out of the runtime presence check

        @property
        def estimate(self) -> Any:
            """Return the primary parameter estimate."""
            ...

    def psi(self, name: str | None = None) -> float:
        """Return one point estimate by alias.

        Parameters
        ----------
        name : str or None
            Parameter alias. Use ``None`` only when the result has one estimate.

        Returns
        -------
        float
            Point estimate on the parameter's reported scale.
        """
        ...

    @property
    def influence_curves(self) -> Mapping[str, Any]:
        """Return influence curves keyed by parameter alias."""
        ...

    def covariance(self, names: Sequence[str] | None = None) -> Any:
        """Estimate covariance for selected parameters.

        Parameters
        ----------
        names : sequence of str or None
            Parameter aliases in output order. ``None`` selects every estimate.

        Returns
        -------
        ndarray
            Covariance matrix in the requested order.
        """
        ...

    def contrast(self, function: Any, names: Sequence[str], **kwargs: Any) -> Any:
        """Apply the delta method to a smooth function of estimates.

        Parameters
        ----------
        function : callable
            Function from a parameter vector to one scalar.
        names : sequence of str
            Parameter aliases passed to ``function`` in order.
        **kwargs : Any
            Options forwarded to the concrete result implementation.

        Returns
        -------
        ParameterEstimate
            Transformed estimate and influence-curve inference.
        """
        ...

    def ratio(self, numerator: str, denominator: str, **kwargs: Any) -> Any:
        """Return the risk ratio or odds ratio of two level estimates.

        Parameters
        ----------
        numerator : str
            Alias of the level in the numerator.
        denominator : str
            Alias of the level in the denominator.
        **kwargs : Any
            Options forwarded to the concrete result implementation.

        Returns
        -------
        ParameterEstimate
            The ratio, with its interval on the log scale.
        """
        ...

    def summary(self, *, detail: Detail = "short") -> Summary:
        """Return a printable fit summary.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"short"`` prints the analysis. ``"full"`` also prints the fields of the study
            protocol record, or that the fit had none.

        Returns
        -------
        str
            The estimates, the settings, and the recorded facts of the fit.
        """
        ...

    def to_frame(self) -> Any:
        """Return estimates in the input dataframe backend."""
        ...

    def save(self, path: Any) -> Any:
        """Serialize the fitted result.

        Parameters
        ----------
        path : path-like
            Destination for the serialized result.

        Returns
        -------
        Path
            The destination path, as given.
        """
        ...

    @property
    def diagnostics(self) -> Any:
        """Return the diagnostics facade for saved fit artifacts."""
        ...

    def validate(self) -> Any:
        """Run validation checks available without new arguments."""
        ...

    def assess(
        self,
        *,
        include_refits: bool = False,
        include_retargets: bool = False,
        arguments: Mapping[str, Mapping[str, Any]] | None = None,
        random_state: int | None = None,
    ) -> AssessmentReport:
        """Run the applicable post-fit assessment battery.

        Parameters
        ----------
        include_refits : bool
            Run requested operations that refit nuisance models.
        include_retargets : bool
            Include moderate retargets; cheap E-value retargets run by default.
        arguments : mapping or None
            Per-operation keyword arguments.
        random_state : int or None
            Common seed for stochastic refit operations.

        Returns
        -------
        AssessmentReport
            Validation, diagnostics, and sensitivity in one report.
        """
        ...

    @property
    def sensitivity(self) -> Any:
        """Return the sensitivity-analysis facade for this result."""
        ...

    @property
    def replayability(self) -> Any:
        """Report which analyses this result can replay."""
        ...


@runtime_checkable
class IdentificationProvider(Protocol):
    """Convert a causal estimand into an observed-data functional.

    Implement this protocol to add an identification strategy. The provider must return an
    :class:`IdentifiedEffect` with explicit assumptions and nuisance requirements.

    Parameters
    ----------
    *args, **kwargs
        Present because :func:`typing.runtime_checkable` gives a protocol a synthetic
        constructor. A protocol is implemented, not instantiated.

    Attributes
    ----------
    name : str
    """

    @property
    def name(self) -> str:
        """Return the provider name used in reports."""
        ...

    def identify(self, study: CausalStudy, estimand: Any) -> IdentifiedEffect:
        """Identify one estimand for a study.

        Parameters
        ----------
        study : CausalStudy
            Validated observed data and design.
        estimand : Estimand
            Typed causal quantity to identify.

        Returns
        -------
        IdentifiedEffect
            Estimand bound to an observed-data functional and assumptions.
        """
        ...


@dataclass(frozen=True)
class PointTreatment:
    """Declare column roles for a point-treatment study.

    Parameters
    ----------
    outcome : str
        Outcome column.
    treatment : str or sequence of str
        Discrete treatment or continuous dose column, or the columns of a vector
        treatment.  A vector of categorical columns is one categorical treatment over the
        observed tuples.  A vector with a column in ``continuous_treatment`` takes
        ``ModifiedTreatmentPolicy`` and ``ModifiedTreatmentPolicyEffect`` with
        :class:`~cleverly.interventions.JointPolicy` declarations only.
    adjustment : sequence of str
        Baseline adjustment columns. Supply at least one unless ``randomized=True``.
    randomized : bool
        Whether the treatment was randomized and an empty adjustment set is intentional.
    missingness : str or None
        Outcome-observation indicator. One means observed.
    intermediate : str or None
        Binary intermediate column for a controlled direct effect.
    weights : str or None
        Probability-weight column.
    weights_type : {"probability"}
        Interpretation of ``weights``.
    weights_estimated : bool
        Whether the supplied weights were estimated from these data.
    cluster : str or None
        Independent-cluster identifier used for variance estimation. Beside ``replicates``,
        the PSU or variance pseudo-PSU the replicate weights were built on.
    strata : sequence of str
        Baseline strata columns, each also an adjustment column.  They define
        stratum-specific parameters, such as ``ate[S=1]``, reported beside the marginal
        ones.  :meth:`CausalStudy.identify` refuses a stratum that lacks a treatment arm
        beside an incremental estimand, and an ``MSMProjection`` whose design is singular
        inside a stratum.
    treatment_kind : {"discrete", "continuous"}
        Treatment support used to select supported estimands, for a treatment of one
        column.  A vector treatment keeps ``"discrete"`` and names its doses in
        ``continuous_treatment``.
    outcome_family : {"auto", "gaussian", "binomial"}
        Outcome family. ``"auto"`` infers it from observed values.
    treatment_missingness : str or None
        Treatment-observation indicator. One means the treatment is recorded. It declares
        a treatment missing at random. The composite indicator identifies the arm means and
        their contrasts on in-sample TMLE and DRTMLE fits, and their point estimates on the
        in-sample per-arm outcome-adaptive CTMLE. It also identifies regime means and arm
        MSMs on in-sample TMLE fits.
    treatment_probabilities : mapping of level to str, or None
        The known treatment mechanism of a randomized design (a tuple of ``(level, column)``
        pairs, the form the design stores, is also accepted): each treatment level mapped to
        the column that holds ``P(A = level | W)``.  Every method then divides by these
        probabilities in place of an estimate, and the columns are not adjustment
        covariates.  A design names columns, so the array forms of
        :meth:`cleverly.TMLE.fit` are refused here.  ``CollaborativeTMLEMethod`` is
        unavailable on such a design, because there is no mechanism to select.  Beside a
        non-constant ``weights`` column it needs ``mechanism_law``.
    mechanism_law : {"target", "sample"} or None
        How ``treatment_probabilities`` is read beside non-constant weights, where it is
        required.  ``"target"``: the probabilities hold in the population the weights
        restore (randomization before sampling, as in a case-cohort subsample of a trial,
        or weights that read the covariates only), and every method divides by them.
        ``"sample"``: they hold in the rows as drawn and the weights may read the
        treatment, so the fit estimates the weight-tilted mechanism from them with the
        treatment learner and counts it as estimated.  :meth:`cleverly.TMLE.fit` states
        the condition its interval then needs.  It needs ``treatment_probabilities``.
    treatment_adjustment : sequence of str or None
        The adjustment columns that the treatment mechanism reads, a subset of
        ``adjustment``.  ``None`` reads all of them.  The outcome regression and every
        other nuisance keep the full set.  The declaration restricts the observed-data
        model and does not change the estimand.  The interval is claimed only under that
        restriction, and the identification record prints it.  An empty sequence declares a
        marginal treatment mechanism.  To exclude instruments, omit them from
        ``adjustment`` instead.  The declaration is refused beside
        ``treatment_probabilities``, which supplies a known mechanism, and beside an
        incremental estimand, which shifts the fitted propensity score.
    continuous_treatment : sequence of str
        The columns of a vector ``treatment`` that hold a continuous dose.
    treatment_support : Support, mapping of str to Support, or None
        The declared conditional support of a continuous dose, as
        :meth:`cleverly.TMLE.fit` takes it.  A vector treatment maps each continuous
        component to its support.  A modified treatment policy must assign each row a dose
        inside it, the density route reads the dose's density over it, and every pair of a
        :class:`DoseResponseCurve` must have its kernel inside it on every row.
    dose_atoms : sequence of float, or mapping of str to sequence of float
        The doses of a continuous treatment with a recorded point mass, as
        :meth:`cleverly.TMLE.fit` takes them.  A vector treatment maps each continuous
        component to its atoms.
    replicates : ReplicateDesign or None
        The survey's replicate weight columns, which carry its design.  The weight column
        is the full-sample weight, and the variance comes from the replicate columns
        applied to the influence curve.  ``cluster`` then names the PSU the replicates
        were built on; without it the PSUs are read from the replicate pattern.
    phase_two : str or None
        The 0/1 phase-two indicator of a two-phase cohort, as :meth:`cleverly.TMLE.fit`
        takes it.  The point TMLE then fits the augmented two-phase TMLE of
        :mod:`cleverly.estimators.two_phase`.
    phase_one : sequence of str
        The columns recorded on every row of a two-phase cohort.
    sampling_probability : str or None
        The column of a two-phase design's known sampling probability.
    certain : str or None
        The 0/1 column of the rows a two-phase design samples with certainty.
    case_control : CaseControl or None
        A case-control sample with a known prevalence, :class:`~cleverly.CaseControl`.

    Attributes
    ----------
    treatment_columns : tuple of str
    treatment_name : str
    support : {"discrete", "continuous", "vector"}

    See Also
    --------
    LongitudinalTreatment : The same declaration for time-varying treatment.
    CausalStudy : What a design is handed to along with the data.
    cleverly.datasets.make_linear_ate : A frame with the columns this example names.

    Examples
    --------
    >>> from cleverly import PointTreatment
    >>> design = PointTreatment(
    ...     outcome="Y", treatment="A", adjustment=("age", "baseline_score")
    ... )
    >>> design.treatment
    'A'

    A randomized trial declares that its empty adjustment set is deliberate:

    >>> PointTreatment(outcome="Y", treatment="A", randomized=True).adjustment
    ()

    A trial that knows its allocation probabilities names their columns:

    >>> PointTreatment(
    ...     outcome="Y",
    ...     treatment="A",
    ...     adjustment=("age",),
    ...     treatment_probabilities={0: "p_control", 1: "p_treated"},
    ... ).treatment_probabilities
    ((0, 'p_control'), (1, 'p_treated'))

    A design can let the treatment mechanism read a subset of the adjustment set:

    >>> PointTreatment(
    ...     outcome="Y",
    ...     treatment="A",
    ...     adjustment=("age", "baseline_score"),
    ...     treatment_adjustment=("age",),
    ... ).treatment_adjustment
    ('age',)
    """

    outcome: str
    treatment: str | tuple[str, ...]
    adjustment: Sequence[str] = field(default_factory=tuple)
    randomized: bool = False
    missingness: str | None = None
    intermediate: str | None = None
    weights: str | None = None
    weights_type: Literal["probability"] = "probability"
    weights_estimated: bool = False
    cluster: str | None = None
    strata: Sequence[str] = field(default_factory=tuple)
    treatment_kind: Literal["discrete", "continuous"] = "discrete"
    outcome_family: Family = "auto"
    treatment_missingness: str | None = None
    treatment_probabilities: Any = None
    mechanism_law: MechanismLaw | None = None
    treatment_adjustment: Sequence[str] | None = None
    continuous_treatment: Sequence[str] = field(default_factory=tuple)
    treatment_support: Any = None
    dose_atoms: Sequence[float] | Mapping[str, Sequence[float]] = field(default_factory=tuple)
    replicates: ReplicateDesign | None = None
    phase_two: str | None = None
    phase_one: Sequence[str] = field(default_factory=tuple)
    sampling_probability: str | None = None
    certain: str | None = None
    case_control: Any = None

    def __post_init__(self) -> None:
        check_mechanism_law(self.mechanism_law)
        object.__setattr__(
            self,
            "phase_one",
            (self.phase_one,) if isinstance(self.phase_one, str) else tuple(self.phase_one),
        )
        if self.mechanism_law is not None and self.treatment_probabilities is None:
            raise DataError(
                "PointTreatment(mechanism_law=) says how treatment_probabilities= is read "
                "beside weights, and this design declares no treatment_probabilities. Drop "
                "mechanism_law=, or declare the probabilities."
            )
        # A bare string names one column in every role that takes several, as
        # ``phase_one=`` and ``continuous_treatment=`` already read it; ``tuple("W1")``
        # would split it into characters.
        object.__setattr__(self, "adjustment", tuple(_label_list(self.adjustment)))
        object.__setattr__(self, "strata", tuple(_label_list(self.strata)))
        _require_string_labels(
            [
                self.outcome,
                *_label_list(self.treatment),
                *self.adjustment,
                *self.strata,
                *_label_list(self.treatment_adjustment),
                *_label_list(self.continuous_treatment),
                self.missingness,
                self.intermediate,
                self.weights,
                self.cluster,
                self.treatment_missingness,
            ],
            "PointTreatment names",
        )
        object.__setattr__(self, "dose_atoms", _point_atoms(self.dose_atoms))
        continuous = self.continuous_treatment
        object.__setattr__(
            self,
            "continuous_treatment",
            (str(continuous),) if isinstance(continuous, str) else tuple(map(str, continuous)),
        )
        vector = not isinstance(self.treatment, str)
        if vector:
            object.__setattr__(self, "treatment", tuple(str(name) for name in self.treatment))
        # The container's own rules, so a design and the data it prepares refuse alike.
        _vector_components(
            self.treatment,
            self.continuous_treatment,
            None if vector and self.treatment_kind == "discrete" else self.treatment_kind,
        )
        if self.treatment_probabilities is not None:
            columns = probability_columns(_stored_pairs(self.treatment_probabilities))
            if columns is None:
                raise DataError(
                    "PointTreatment(treatment_probabilities=) maps each treatment level to "
                    "the column that holds its probability, as every other design field "
                    "names columns. Put the probabilities in the frame, or pass the arrays "
                    "to TMLE.fit(treatment_probabilities=)."
                )
            object.__setattr__(self, "treatment_probabilities", columns)
        if not self.outcome or not self.treatment:
            raise DataError("outcome and treatment must be non-empty column names")
        if self.outcome in self.treatment_columns:
            raise DataError("outcome and treatment must name different columns")
        if len(set(self.adjustment)) != len(self.adjustment):
            raise DataError(f"adjustment contains duplicate columns: {list(self.adjustment)}")
        if not self.adjustment and not self.randomized:
            raise DataError(
                "declare a non-empty adjustment set or randomized=True; an empty set is "
                "an identification claim, not a nuisance-model default"
            )
        if self.treatment_adjustment is not None:
            object.__setattr__(
                self,
                "treatment_adjustment",
                check_treatment_covariates(
                    self.treatment_adjustment,
                    self.adjustment,
                    argument="treatment_adjustment",
                    base="adjustment",
                ),
            )
            if self.treatment_probabilities is not None:
                raise known_and_restricted("treatment_adjustment")
        self._check_sampling_design()

    def _check_sampling_design(self) -> None:
        """Refuse a malformed or unsupported two-phase or case-control declaration (X7)."""
        from .estimators import two_phase

        two_phase.check_design_declaration(
            phase_two=self.phase_two,
            phase_one=self.phase_one,
            sampling_probability=self.sampling_probability,
            certain=self.certain,
            case_control=self.case_control,
            cluster=self.cluster,
            delta=self.missingness,
            treatment_delta=self.treatment_missingness,
            weights=self.weights,
            mechanism_law=self.mechanism_law,
            roles=(self.outcome, *self.treatment_columns, *self.adjustment),
        )
        if (self.phase_two is not None or self.case_control is not None) and (
            self.strata or self.intermediate is not None
        ):
            raise CapabilityError.from_refusal(two_phase.OPTION_REFUSAL)

    @property
    def sampling_design(self) -> bool:
        """Whether the design declares a two-phase or case-control sample."""
        return self.phase_two is not None or self.case_control is not None

    @property
    def treatment_columns(self) -> tuple[str, ...]:
        """The treatment's columns: one, or the components of a vector."""
        return (self.treatment,) if isinstance(self.treatment, str) else self.treatment

    @property
    def treatment_name(self) -> str:
        """The treatment's name: its column, or its components joined by ``+``."""
        return "+".join(self.treatment_columns)

    @property
    def _role_columns(self) -> frozenset[str]:
        """The columns the design reads and the prepared data holds, which ``_source`` drops.

        A ``phase_one`` column that has no other role, and a known treatment-probability
        column, are left out: the prepared data does not hold them as supplied, and each can
        be an external score, a function of the adjustment columns.
        """
        replicates = self.replicates
        case_control = self.case_control
        return _column_names(
            self.outcome,
            self.treatment_columns,
            self.adjustment,
            self.missingness,
            self.intermediate,
            self.weights,
            self.cluster,
            self.strata,
            self.treatment_missingness,
            self.treatment_adjustment,
            self.continuous_treatment,
            self.phase_two,
            self.sampling_probability,
            self.certain,
            None if replicates is None else (replicates.columns, replicates.strata),
            None if case_control is None else (case_control.matched_set, case_control.matched_on),
        )

    @property
    def support(self) -> Literal["discrete", "continuous", "vector"]:
        """What the prepared treatment is, as :attr:`CausalData.treatment_kind` records it.

        ``"vector"`` is a vector with a continuous component, which has no arms.  An
        all-categorical vector is ``"discrete"``: one categorical treatment over its tuples.
        """
        if isinstance(self.treatment, str):
            return self.treatment_kind
        return "vector" if self.continuous_treatment else "discrete"

    def prepare(self, data: Any) -> CausalData:
        """Validate data and encode the declared column roles.

        Parameters
        ----------
        data : dataframe or CausalData
            Pandas, Polars, or prepared causal data.

        Returns
        -------
        CausalData
            Validated internal representation.
        """
        if isinstance(data, CausalData):
            self._check_prepared(data)
            return data
        covariates = self.adjustment
        if self.randomized and not covariates:
            frame = as_frame(data)
            if RANDOMIZED_INTERCEPT in frame.columns:
                raise DataError(
                    f"reserved internal column {RANDOMIZED_INTERCEPT!r} is already present; "
                    "rename it"
                )
            data = frame.with_columns(nw.lit(0.0).alias(RANDOMIZED_INTERCEPT)).to_native()
            covariates = (RANDOMIZED_INTERCEPT,)
        if self.sampling_design:
            return self._prepare_sampling_design(data, covariates)
        return self._from_frame(data, covariates)

    def _from_frame(self, data: Any, covariates: Sequence[str], cluster: Any = ...) -> CausalData:
        """The ``CausalData`` of this design's roles, read from a frame."""
        vector = not isinstance(self.treatment, str)
        return CausalData.from_frame(
            data,
            outcome=self.outcome,
            treatment=list(self.treatment) if vector else self.treatment,
            covariates=covariates,
            delta=self.missingness,
            intermediate=self.intermediate,
            weights=self.weights,
            weights_type=self.weights_type,
            weights_estimated=self.weights_estimated,
            id=self.cluster if cluster is ... else cluster,
            strata=self.strata,
            family=self.outcome_family,
            treatment_kind=None if vector else self.treatment_kind,
            continuous_treatment=self.continuous_treatment,
            treatment_delta=self.treatment_missingness,
            treatment_probabilities=(
                None if self.treatment_probabilities is None else dict(self.treatment_probabilities)
            ),
            mechanism_law=self.mechanism_law,
            treatment_covariates=self.treatment_adjustment,
            replicates=self.replicates,
        ).with_dose_declarations(self.treatment_support, _declared_atoms(self.dose_atoms))

    def _prepare_sampling_design(self, data: Any, covariates: Sequence[str]) -> CausalData:
        """The cohort or case-control ``CausalData`` of a sampling design (X7)."""
        from .estimators import two_phase

        if self.case_control is not None:
            return two_phase.prepare_case_control(
                data,
                design=self.case_control,
                build=lambda frame, cluster: self._from_frame(frame, covariates, cluster),
            )
        assert self.phase_two is not None
        return two_phase.prepare_two_phase(
            data,
            outcome=self.outcome,
            treatment=self.treatment_columns,
            roles=[
                self.outcome,
                *self.treatment_columns,
                *covariates,
                *([self.weights] if self.weights else []),
            ],
            weights=self.weights,
            phase_two=self.phase_two,
            phase_one=self.phase_one,
            sampling_probability=self.sampling_probability,
            certain=self.certain,
            build=lambda frame: self._from_frame(frame, covariates),
        )

    def _check_prepared(self, data: CausalData) -> None:
        """Reconcile an already-built container with the roles this design declares.

        A ``CausalData`` handed straight to ``CausalStudy`` used to be adopted as-is, so
        every field here was a claim nothing checked. The design is what
        ``IdentifiedEffect.functional`` records and what ``summary()`` prints, so a design
        naming ``adjustment=("Z1",)`` over a container fitted on ``W1..W3`` reported an
        adjustment set no estimate came from -- and, since this PR, persisted it.
        """
        if data.source is not None:
            # The one point-treatment reader of a container that marks trial membership:
            # every point estimator would read the pooled rows as one population.
            raise DataError(
                f"the supplied CausalData marks trial membership in {data.source_name!r}, and "
                "a point-treatment design reads every row as one population; declare "
                "TrialWithExternalData to estimate the trial's effect with external data"
            )
        record = data.two_phase
        held_design = (
            None if record is None else record.phase_two_name,
            None if data.case_control is None else data.case_control.declaration,
        )
        if held_design != (self.phase_two, self.case_control):
            raise DataError(
                "the supplied CausalData declares the sampling design "
                f"phase_two={held_design[0]!r}, case_control={held_design[1]!r}, but this "
                f"design declares phase_two={self.phase_two!r}, "
                f"case_control={self.case_control!r}; build the data from this design"
            )
        matched_set = (
            None
            if data.case_control is None or data.case_control.design != "matched"
            else data.case_control.declaration.matched_set
        )
        expected: tuple[tuple[str, Any, Any], ...] = (
            ("outcome", self.outcome, data.outcome_name),
            ("treatment", self.treatment_name, data.treatment_name),
            (
                "continuous_treatment",
                tuple(sorted(self.continuous_treatment)),
                tuple(
                    sorted(
                        name
                        for name, levels in zip(
                            data.component_names, data.component_levels, strict=True
                        )
                        if not levels
                    )
                ),
            ),
            ("missingness", self.missingness, data.delta_name),
            ("treatment_missingness", self.treatment_missingness, data.treatment_delta_name),
            ("intermediate", self.intermediate, data.intermediate_name),
            ("cluster", self.cluster if matched_set is None else matched_set, data.cluster_name),
            ("weights", self.weights, data.weights_name),
            ("strata", tuple(self.strata), tuple(data.strata_names)),
            ("treatment_kind", self.support, data.treatment_kind),
            (
                "treatment_support",
                _point_support(self.treatment_support),
                _point_support(data.treatment_support),
            ),
            ("dose_atoms", _point_atoms(self.dose_atoms), _point_atoms(data.dose_atoms)),
            # Not role names, but they change what the reported variance means, so a
            # disagreement here is as consequential as a mis-named column.
            ("weights_type", self.weights_type, data.weight_spec.kind),
            ("weights_estimated", self.weights_estimated, data.weight_spec.estimated),
            (
                "replicates",
                None
                if self.replicates is None
                else (self.replicates.columns, self.replicates.type),
                None
                if data.replicates is None
                else (data.replicates.columns, data.replicates.type),
            ),
        )
        for role, declared, held in expected:
            if declared != held:
                raise DataError(
                    f"the supplied CausalData was built with {role}={held!r}, but this design "
                    f"declares {role}={declared!r}; build the data from this design, or "
                    "correct the design"
                )
        held = None if data.known_treatment is None else dict(data.known_treatment.columns)
        declared = (
            None if self.treatment_probabilities is None else dict(self.treatment_probabilities)
        )
        if held != declared:
            raise DataError(
                f"the supplied CausalData declares treatment_probabilities={held!r}, but this "
                f"design declares treatment_probabilities={declared!r}; build the data from "
                "this design, or correct the design"
            )
        held_law = None if data.known_treatment is None else data.known_treatment.law
        if held_law != self.mechanism_law:
            raise DataError(
                f"the supplied CausalData declares mechanism_law={held_law!r}, but this "
                f"design declares mechanism_law={self.mechanism_law!r}; build the data from "
                "this design, or correct the design"
            )
        # ``outcome_family`` is inferred when the design does not state one, so only a
        # stated disagreement is a disagreement.
        if self.outcome_family != "auto" and self.outcome_family != data.family:
            raise DataError(
                f"the supplied CausalData has family={data.family!r}, but this design "
                f"declares outcome_family={self.outcome_family!r}"
            )
        # ``covariate_names`` is post-encoding, so compare the columns the caller named:
        # a categorical adjustment variable arrives as several generated columns, and a
        # degenerate one may have been dropped entirely.
        generated = data.indicator_sources
        sources = {generated.get(name, name) for name in data.covariate_names}
        sources.update(data.dropped_sources)
        declared_adjustment = set(self.adjustment) or {RANDOMIZED_INTERCEPT}
        if sources != declared_adjustment:
            raise DataError(
                f"the supplied CausalData adjusts for {sorted(sources)}, but this design "
                f"declares {sorted(declared_adjustment)}; an identification claim and the "
                "data it is claimed about have to be the same set"
            )
        # The mechanism's covariates are a restriction the interval depends on, so a
        # container that reads another subset is refused like any other mismatch.  The
        # comparison is over the encoded columns each declaration reads: a declaration of the
        # whole adjustment set is no restriction, a covariate dropped as constant is read by
        # neither, and one dropped as a duplicate is read through the column it copies.
        restricted = (
            None
            if self.treatment_adjustment is None
            else data.resolve_treatment_covariates(self.treatment_adjustment)
        )
        held = data.treatment_covariate_names
        used = data.treatment_adjustment_sources
        if (restricted is None) != (held is None) or (
            held is not None and restricted is not None and set(held) != set(restricted)
        ):
            raise DataError(
                f"the supplied CausalData has treatment_adjustment={used!r}, but this design "
                f"declares treatment_adjustment={self.treatment_adjustment!r}; build the data "
                "from this design, or correct the design"
            )


#: Why a trial pooled with external data takes a binary treatment only. Shared by the
#: declaration of a vector treatment and the data check of a treatment with more levels.
TRIAL_BINARY_TREATMENT_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "Adaptive TMLE for a trial with external data is derived for a binary treatment "
    "(arXiv:2405.07186v2, Sec 2).",
    alternative=("Fit the trial rows alone with PointTreatment, which takes more than two arms."),
    roadmap="F40",
)


#: Why a mediation design refuses a missingness, weights, cluster or strata column (X5).
_MEDIATION_ROLE_TEXT = (
    "MediatedTreatment({role}=) is not implemented: the mediation targeting step of Díaz et "
    "al. (2021) is fitted on complete, unweighted, independent rows, and no {what} enters "
    "its clever covariates or its influence curve."
)

_MEDIATION_ROLES: Mapping[str, str] = MappingProxyType(
    {
        "missingness": "observation mechanism",
        "weights": "sampling weight",
        "cluster": "cluster structure",
        "strata": "stratum",
    }
)


@dataclass(frozen=True)
class MediatedTreatment:
    """Declare column roles for a point treatment whose effect runs through mediators.

    The design of the interventional and natural mediation effects of Díaz, Hejazi, Rudolph
    and van der Laan (2021): a discrete treatment ``A`` given once, baseline covariates
    ``W``, mediators ``M`` and an optional binary mediator-outcome confounder ``Z`` that the
    treatment affects.  It is separate from ``PointTreatment(intermediate=)``, which holds
    one binary intermediate fixed for a controlled direct effect.

    Parameters
    ----------
    outcome : str
        Outcome column.  A continuous outcome is read on the range that
        ``Targeting(q_bounds=)`` declares.
    treatment : str
        Discrete treatment column.
    mediators : sequence of str
        The mediator columns ``M``, at least one, of any type.
    adjustment : sequence of str
        Baseline adjustment columns ``W``.  Supply at least one unless ``randomized=True``.
    intermediate_confounder : str or None
        The binary mediator-outcome confounder ``Z`` that the treatment affects, or
        ``None``.  With it only the interventional effects are identified.
    randomized : bool
        Whether the treatment was randomized and an empty adjustment set is intentional.
    outcome_family : {"auto", "gaussian", "binomial"}
        The outcome family.
    missingness : None
        Refused when set: not implemented (roadmap X5).
    weights : None
        Refused when set: not implemented (roadmap X5).
    cluster : None
        Refused when set: not implemented (roadmap X5).
    strata : None
        Refused when set: not implemented (roadmap X5).

    See Also
    --------
    InterventionalMediation : The interventional direct and indirect effects.
    NaturalMediation : The natural direct and indirect effects, without a confounder.
    PointTreatment : The design of a controlled direct effect.

    Examples
    --------
    >>> from cleverly import MediatedTreatment
    >>> design = MediatedTreatment(
    ...     outcome="Y", treatment="A", mediators=("M",), adjustment=("W",)
    ... )
    >>> design.mediators
    ('M',)
    """

    outcome: str
    treatment: str
    mediators: Sequence[str]
    adjustment: Sequence[str] = field(default_factory=tuple)
    intermediate_confounder: str | None = None
    randomized: bool = False
    outcome_family: Family = "auto"
    missingness: None = None
    weights: None = None
    cluster: None = None
    strata: None = None

    def __post_init__(self) -> None:
        for role, what in _MEDIATION_ROLES.items():
            if getattr(self, role) is not None:
                raise CapabilityError(
                    _MEDIATION_ROLE_TEXT.format(role=role, what=what),
                    reason=RefusalReason.IMPLEMENTATION_GAP,
                    alternative=f"Drop {role}=.",
                    roadmap="X5",
                )
        if not isinstance(self.treatment, str):
            if isinstance(self.treatment, Sequence) and not isinstance(self.treatment, bytes):
                raise DataError(
                    "MediatedTreatment(treatment=) takes one discrete treatment column",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
            _require_string_labels([self.treatment], "MediatedTreatment(treatment=)")
        mediators = (self.mediators,) if isinstance(self.mediators, str) else self.mediators
        mediators = tuple(mediators)
        adjustment = tuple(_label_list(self.adjustment))
        _require_string_labels(
            [self.outcome, *mediators, *adjustment, self.intermediate_confounder],
            "MediatedTreatment column names",
        )
        object.__setattr__(self, "mediators", mediators)
        object.__setattr__(self, "adjustment", adjustment)
        if not self.adjustment and not self.randomized:
            raise DataError(
                "MediatedTreatment: declare a non-empty adjustment set or randomized=True; an "
                "empty set is an identification claim, not a nuisance-model default",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if not self.mediators:
            raise DataError(
                "MediatedTreatment(mediators=) names at least one mediator column",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        roles = [self.outcome, self.treatment, *self.mediators, *self.adjustment]
        if self.intermediate_confounder is not None:
            roles.append(self.intermediate_confounder)
        repeated = sorted({name for name in roles if roles.count(name) > 1})
        if repeated:
            raise DataError(
                f"MediatedTreatment gives the columns {repeated} more than one role",
                reason=RefusalReason.INVALID_DECLARATION,
            )

    @property
    def treatment_name(self) -> str:
        """The treatment column."""
        return self.treatment

    def prepare(self, data: Any) -> MediationData:
        """Validate data and encode the declared column roles.

        Parameters
        ----------
        data : dataframe or MediationData
            Pandas or Polars data, or a container built for these roles.

        Returns
        -------
        MediationData
            The validated container.

        Raises
        ------
        DataError
            When a prepared container's roles differ from this design's, or the data refuse.
        """
        if isinstance(data, CausalData):
            if not (
                isinstance(data, MediationData)
                and data.outcome_name == self.outcome
                and data.treatment_name == self.treatment
                and tuple(data.mediator_columns) == self.mediators
                and data.confounder_name == self.intermediate_confounder
            ):
                raise DataError(
                    "the supplied container was not built for this MediatedTreatment's "
                    "roles; pass the dataframe instead",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
            return data
        covariates = self.adjustment
        if self.randomized and not covariates:
            frame = as_frame(data)
            if RANDOMIZED_INTERCEPT in frame.columns:
                raise DataError(
                    f"reserved internal column {RANDOMIZED_INTERCEPT!r} is already present; "
                    "rename it"
                )
            data = frame.with_columns(nw.lit(0.0).alias(RANDOMIZED_INTERCEPT)).to_native()
            covariates = (RANDOMIZED_INTERCEPT,)
        return MediationData.from_design(
            data,
            outcome=self.outcome,
            treatment=self.treatment,
            covariates=covariates,
            mediators=self.mediators,
            confounder=self.intermediate_confounder,
            family=self.outcome_family,
        )


def _trial_role_refusal(role: str, reason: str) -> Refusal:
    """The record of one ``TrialWithExternalData`` role the adaptive TMLE has no form for."""
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"Adaptive TMLE for a trial with external data {reason}",
        alternative=f"Fit the trial rows alone with PointTreatment({role}=...).",
        roadmap="F40",
    )


def _trial_role_declared(value: object, default: object) -> bool:
    """Whether a refused role holds anything other than its default.

    Compared with the default rather than read for truth, so an array of weights is refused
    instead of raising on its ambiguous truth value, and ``0`` or ``{}`` is refused too.
    """
    if value is None or default is None:
        return value is not default
    if isinstance(value, (list, tuple)) and isinstance(default, tuple):
        return tuple(value) != default
    # A value of another type than the default, an array among them, is a declaration.
    return type(value) is not type(default) or bool(value != default)


#: The roles of :class:`PointTreatment` that the pooled design declares only to refuse, in the
#: order ``TrialWithExternalData.__post_init__`` checks them: the field, then its record.
TRIAL_ROLE_REFUSALS: Final[tuple[tuple[str, Refusal], ...]] = (
    (
        "weights",
        _trial_role_refusal(
            "weights",
            "fits its working-model selection and the projection its interval covers "
            "without weights; no weighted form is derived here.",
        ),
    ),
    (
        "cluster",
        _trial_role_refusal(
            "cluster",
            "treats the pooled rows as independent: its cross-validated working-model "
            "selection does not split by cluster, and its influence curve is not summed "
            "within clusters; no clustered form is derived here.",
        ),
    ),
    (
        "strata",
        _trial_role_refusal(
            "strata",
            "reports the effect over the population that population= names; a stratum effect "
            "would need its own working-model projection, which no form here derives.",
        ),
    ),
    (
        "intermediate",
        _trial_role_refusal(
            "intermediate",
            "identifies the total effect of the randomized treatment; a direct effect with an "
            "intermediate held fixed has no adaptive form here.",
        ),
    ),
    (
        "treatment_missingness",
        _trial_role_refusal(
            "treatment_missingness",
            "reads the treatment of every row; a missing-treatment mechanism has no adaptive "
            "form here.",
        ),
    ),
    (
        "replicates",
        _trial_role_refusal(
            "replicates",
            "treats the pooled rows as independent draws; its interval reads no survey "
            "replicate weights, and no replicate form is derived here.",
        ),
    ),
    (
        "treatment_probabilities",
        Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "Adaptive TMLE for a trial with external data estimates the pooled treatment "
            "mechanism P(A = 1 | W) and the trial-membership mechanism P(S = 1 | W, A) over "
            "trial and external rows (doi:10.1515/jci-2024-0025, read as arXiv:2405.07186v2, "
            "Algorithm 1), and the trial's randomization probability P(A = 1 | W, S = 1) fixes "
            "neither. When that probability is known, a smaller influence function exists for "
            "the working-model parameter if the external rows are biased, and no estimator "
            "that attains it is derived here (docs/technical-reference/adaptive-tmle.md, "
            "Influence functions).",
            alternative=(
                "Fit the trial rows alone with PointTreatment(treatment_probabilities=...), "
                "which divides by the known probability."
            ),
            roadmap="F40",
        ),
    ),
)


@dataclass(frozen=True)
class TrialWithExternalData:
    """Declare a randomized trial pooled with external data on the same outcome.

    The pooled frame holds the trial's rows and the external rows, such as the controls of
    a registry or an earlier study, with one column marking trial membership. The design
    claims two things about the trial and nothing about the external rows: the treatment
    was randomized in the trial given the adjustment columns, and every trial row could get
    either arm. The adaptive TMLE (``method="atmle"``) learns how the external outcomes
    differ from the trial's and removes that bias. After the fit it reports how well the
    trial covers the external rows' covariates.

    Parameters
    ----------
    outcome : str
        Outcome column.
    treatment : str
        Binary treatment column. A treatment with more than two levels, a continuous dose
        and a vector treatment are refused, because the estimator is derived for a binary
        treatment only.
    adjustment : sequence of str
        Baseline covariate columns. At least one is required: the bias of the external rows
        is learned as a function of them.
    source : str
        The column that marks trial membership.
    trial : Any, default=1
        The value of ``source`` on trial rows. Every other value marks an external row.
    missingness : str or None, default=None
        Outcome-observation indicator. One means observed. The design then assumes the
        outcome is missing at random given the covariates and the arm in the trial, and
        assumes nothing about why external outcomes are missing.
    outcome_family : {"auto", "gaussian", "binomial"}, default="auto"
        Outcome family. ``"auto"`` infers it from observed values.
    weights : str or None, default=None
        Refused when set: the adaptive TMLE has no weighted form here
        (``cleverly.study.TRIAL_ROLE_REFUSALS``).
    cluster : str or None, default=None
        Refused when set: the adaptive TMLE treats the pooled rows as independent.
    strata : sequence of str, default=()
        Refused when not empty: a stratum effect would need its own working-model projection.
    intermediate : str or None, default=None
        Refused when set: the design identifies the total effect of the treatment.
    treatment_missingness : str or None, default=None
        Refused when set: the adaptive TMLE reads the treatment of every row.
    treatment_probabilities : None
        Refused for any other value. Adaptive TMLE estimates the pooled treatment and
        trial-membership mechanisms, which a known trial probability does not fix. To use
        the probability, fit the trial rows alone with
        ``PointTreatment(treatment_probabilities=...)``.
    replicates : ReplicateDesign or None, default=None
        Refused when set: the adaptive TMLE treats the pooled rows as independent draws.

    Raises
    ------
    DataError
        When two roles name one column, or ``adjustment`` is empty or repeats a column.
    CapabilityError
        When ``treatment`` names more than one column, or one of the refused roles above
        is set.

    See Also
    --------
    TrialATE : The effect this design identifies.
    AdaptiveTMLEMethod : The method that estimates it.
    PointTreatment : The design for the trial rows alone.

    Examples
    --------
    >>> from cleverly import TrialWithExternalData
    >>> design = TrialWithExternalData(
    ...     outcome="Y", treatment="A", adjustment=("W1", "W2"), source="S"
    ... )
    >>> design.source, design.trial
    ('S', 1)
    """

    outcome: str
    treatment: str
    adjustment: Sequence[str]
    source: str
    trial: Any = 1
    missingness: str | None = None
    outcome_family: Family = "auto"
    weights: str | None = field(default=None, kw_only=True)
    cluster: str | None = field(default=None, kw_only=True)
    strata: Sequence[str] = field(default=(), kw_only=True)
    intermediate: str | None = field(default=None, kw_only=True)
    treatment_missingness: str | None = field(default=None, kw_only=True)
    treatment_probabilities: Any = field(default=None, kw_only=True)
    replicates: ReplicateDesign | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        # Every refused role has a plain default; a default_factory would read MISSING here.
        defaults = {item.name: item.default for item in fields(self)}
        for role, refusal in TRIAL_ROLE_REFUSALS:
            if _trial_role_declared(getattr(self, role), defaults[role]):
                raise CapabilityError.from_refusal(refusal)
        # An empty list of strata declares nothing; store it as the default.
        object.__setattr__(self, "strata", ())
        object.__setattr__(self, "adjustment", tuple(_label_list(self.adjustment)))
        if not isinstance(self.treatment, str):
            raise CapabilityError.from_refusal(TRIAL_BINARY_TREATMENT_REFUSAL)
        if not self.outcome or not self.treatment or not self.source:
            raise DataError("outcome, treatment and source must be non-empty column names")
        if not self.adjustment:
            raise DataError(
                "TrialWithExternalData needs a non-empty adjustment set: the bias of the "
                "external rows is learned as a function of the adjustment columns"
            )
        if len(set(self.adjustment)) != len(self.adjustment):
            raise DataError(f"adjustment contains duplicate columns: {list(self.adjustment)}")
        roles = [self.outcome, self.treatment, self.source, *self.adjustment]
        if self.missingness is not None:
            roles.append(self.missingness)
        if len(set(roles)) != len(roles):
            raise DataError(
                "outcome, treatment, source, missingness and adjustment must name different "
                f"columns; got {roles}"
            )

    @property
    def treatment_name(self) -> str:
        """The treatment's column."""
        return self.treatment

    def prepare(self, data: Any) -> CausalData:
        """Validate the pooled data and encode the declared column roles.

        Parameters
        ----------
        data : dataframe or CausalData
            Pandas, Polars, or prepared causal data.

        Returns
        -------
        CausalData
            Validated internal representation, with trial membership in ``source``.

        Raises
        ------
        CapabilityError
            When the treatment takes more than two values.
        DataError
            When the data hold no trial row, no external row, or a trial with one arm, or
            when a supplied ``CausalData`` was built with other roles.
        """
        if isinstance(data, CausalData):
            prepared = data
            self._check_prepared(prepared)
        else:
            frame = as_frame(data)
            if self.treatment in frame.columns:
                values = frame[self.treatment].drop_nulls().unique()
                if len(values) > 2:
                    raise CapabilityError.from_refusal(TRIAL_BINARY_TREATMENT_REFUSAL)
            prepared = CausalData.from_frame(
                data,
                outcome=self.outcome,
                treatment=self.treatment,
                covariates=self.adjustment,
                delta=self.missingness,
                family=self.outcome_family,
                source=self.source,
                trial=self.trial,
            )
        if prepared.n_arms != 2:
            raise CapabilityError.from_refusal(TRIAL_BINARY_TREATMENT_REFUSAL)
        source = prepared.source
        assert source is not None
        if not np.any(source):
            raise DataError(
                f"no row has {self.source}={self.trial!r}, so the pooled data hold no trial row"
            )
        if np.all(source):
            raise DataError(
                f"every row has {self.source}={self.trial!r}, so the pooled data hold no "
                "external row. Declare PointTreatment for a trial alone"
            )
        if np.unique(prepared.treatment[source]).size < 2:
            raise DataError("the trial rows hold one arm only; the trial must randomize both arms")
        return prepared

    def _check_prepared(self, data: CausalData) -> None:
        """Reconcile an already-built container with the roles this design declares."""
        expected: tuple[tuple[str, Any, Any], ...] = (
            ("outcome", self.outcome, data.outcome_name),
            ("treatment", self.treatment, data.treatment_name),
            ("missingness", self.missingness, data.delta_name),
            ("source", self.source, data.source_name),
        )
        for role, declared, held in expected:
            if declared != held:
                raise DataError(
                    f"the supplied CausalData was built with {role}={held!r}, but this design "
                    f"declares {role}={declared!r}; build the data from this design, or "
                    "correct the design"
                )
        generated = data.indicator_sources
        sources = {generated.get(name, name) for name in data.covariate_names}
        sources.update(data.dropped_sources)
        if sources != set(self.adjustment):
            raise DataError(
                f"the supplied CausalData adjusts for {sorted(sources)}, but this design "
                f"declares {sorted(self.adjustment)}"
            )
        if self.outcome_family != "auto" and self.outcome_family != data.family:
            raise DataError(
                f"the supplied CausalData has family={data.family!r}, but this design "
                f"declares outcome_family={self.outcome_family!r}"
            )


def _stored_pairs(supplied: Any) -> Any:
    """Read the stored form of a mapping field, a tuple of key and value pairs, as a mapping.

    A frozen design stores each declared mapping as a tuple of pairs, so that the design is
    hashable.  ``dataclasses.replace`` hands every stored field back to ``__init__``, so each
    normalizer has to read the form it stores.  Any other value is returned unchanged.  Pairs
    that repeat a key, or hold an unhashable key, say what a mapping cannot say, so they raise
    :class:`~cleverly.exceptions.DataError`.
    """
    if isinstance(supplied, tuple) and all(
        isinstance(pair, tuple) and len(pair) == 2 for pair in supplied
    ):
        keys = [key for key, _ in supplied]
        try:
            distinct = len(set(keys))
        except TypeError:
            raise DataError(
                f"a mechanism declared as pairs needs hashable keys; got {keys!r}"
            ) from None
        if distinct != len(keys):
            repeated = next(key for key in keys if keys.count(key) > 1)
            raise DataError(
                f"a mechanism declared as pairs repeats the key {repeated!r}; a mapping "
                "holds one column for each key"
            )
        return dict(supplied)
    return supplied


def _node_probability_columns(supplied: Any) -> tuple[tuple[str, tuple[tuple[Any, str], ...]], ...]:
    """A longitudinal design's treatment declaration, as hashable column pairs by node."""
    pairs = None
    supplied = _stored_pairs(supplied)
    if isinstance(supplied, Mapping):
        pairs = tuple(
            (str(node), probability_columns(_stored_pairs(per_node)))
            for node, per_node in supplied.items()
        )
    if pairs is None or any(columns is None for _, columns in pairs):
        raise DataError(
            "LongitudinalTreatment(treatment_probabilities=) maps each treatment node to a "
            "mapping of its levels to the columns that hold their probabilities, as every "
            "other design field names columns. Put the probabilities in the frame, or pass "
            "the arrays to LTMLE.fit(treatment_probabilities=)."
        )
    return tuple((node, columns) for node, columns in pairs if columns is not None)


def _censoring_probability_columns(supplied: Any) -> tuple[tuple[str, str], ...]:
    """A longitudinal design's censoring declaration, as hashable column pairs."""
    supplied = _stored_pairs(supplied)
    if not isinstance(supplied, Mapping) or not all(
        isinstance(column, str) for column in supplied.values()
    ):
        raise DataError(
            "LongitudinalTreatment(censoring_probabilities=) maps each censoring column to the "
            "column that holds its retention probability. Put the probabilities in the frame, "
            "or pass the arrays to LTMLE.fit(censoring_probabilities=)."
        )
    return tuple((str(node), str(column)) for node, column in supplied.items())


def _held_censoring(data: LongitudinalData) -> dict[float, str] | None:
    """The column-name censoring declaration of a held container, by grid time, or ``None``.

    Node :math:`j + 1`'s factor is declared at grid time :math:`g_j`, as
    :meth:`~cleverly.longitudinal.LongitudinalData.from_time_to_event` reads it.
    """
    known = data.known_mechanisms
    grid = data.time_grid
    if known is None or grid is None or not known.censoring_columns:
        return None
    held = {
        float(grid[node - 1]): column
        for node, column in enumerate(known.censoring_columns)
        if column is not None and node >= 1
    }
    return held or None


def _held_law(data: LongitudinalData) -> MechanismLaw | None:
    """The ``mechanism_law`` a prepared container's declarations carry, or ``None``."""
    known = data.known_mechanisms
    return None if known is None else known.law


def _check_node_law(design: Any) -> None:
    """Refuse a longitudinal design's ``mechanism_law`` that is malformed or reads nothing."""
    check_mechanism_law(design.mechanism_law)
    if (
        design.mechanism_law is not None
        and design.treatment_probabilities is None
        and design.censoring_probabilities is None
    ):
        raise DataError(
            f"{type(design).__name__}(mechanism_law=) says how treatment_probabilities= and "
            "censoring_probabilities= are read beside weights, and this design declares "
            "neither. Drop mechanism_law=, or declare the probabilities."
        )


def _held_node_columns(
    data: LongitudinalData,
) -> tuple[tuple[str, tuple[tuple[Any, str], ...]], ...] | None:
    """The treatment column declaration a prepared container holds, as the design spells it."""
    known = data.known_mechanisms
    if known is None or not known.treatment_columns:
        return None
    return tuple(
        (name, pairs)
        for name, pairs in zip(data.treatment_names, known.treatment_columns, strict=False)
        if pairs
    )


def _held_censoring_columns(data: LongitudinalData) -> tuple[tuple[str, str], ...] | None:
    """The censoring column declaration a prepared container holds, as the design spells it."""
    known = data.known_mechanisms
    if known is None or not known.censoring_columns:
        return None
    return tuple(
        (name, column)
        for name, column in zip(data.censoring_names, known.censoring_columns, strict=False)
        if column is not None
    )


@dataclass(frozen=True)
class LongitudinalTreatment:
    """Declare time-ordered roles for a longitudinal study.

    Parameters
    ----------
    outcome : str, sequence of str, mapping of str to sequence of str, or Repeated
        End-of-study outcome, survival event nodes, competing-risk event nodes, or a
        :class:`~cleverly.longitudinal.Repeated` outcome measured at every node.
    treatment : str or sequence of str
        Treatment nodes in time order.  One column name declares one baseline decision
        held over every node.  The node count then comes from a survival or repeated
        outcome, else from ``censoring``, else from ``time_varying``, else it is one.
    baseline : sequence of str
        Covariates observed before the first treatment.  The list names at least one column.
    time_varying : sequence of sequence of str or None
        Covariate blocks observed before each treatment node.
    censoring : sequence of str or None
        Observation indicators in time order. One means observed.
    cluster : str or None
        Independent-cluster identifier.
    weights : str or None
        Probability-weight column.
    weights_type : {"probability"}
        Interpretation of ``weights``.
    weights_estimated : bool
        Whether the supplied weights were estimated from these data.
    outcome_family : {"auto", "gaussian", "binomial"}
        Outcome family used by the sequential regressions.
    continuous_treatment : sequence of str, or mapping of str to Support or None
        The treatment nodes that hold a continuous dose.  Each such node takes a modified
        treatment policy, such as :class:`~cleverly.interventions.Shift`.  A mapping
        also declares the conditional support of each dose, as
        :meth:`cleverly.longitudinal.LTMLE.fit` takes it.
    dose_atoms : mapping of str to sequence of float, or None
        The doses of each continuous node with a recorded point mass, as
        :meth:`cleverly.longitudinal.LTMLE.fit` takes them.
    eliminate : sequence of str
        The competing causes to prevent, by label.  The estimand is then the risk of each
        remaining cause had the named causes been prevented (Young et al. 2020): their events
        are treated as censoring, and the fit models them beside the censoring.  Needs
        competing causes.
    treatment_probabilities : mapping or None
        The known treatment mechanism (a tuple of pairs, the form the design stores, is also
        accepted) of a sequentially randomized design: each treatment
        node mapped to a mapping of its levels to the column of
        ``P(A_t = level | observed past)``.  A declared node fits no treatment learner.
    censoring_probabilities : mapping or None
        The known retention probabilities (a tuple of pairs is also accepted): each censoring
        column mapped to the column of ``P(C_t = 1 | observed past)``.  A declared node fits no
        censoring learner.
    mechanism_law : {"target", "sample"} or None
        How the declared probabilities are read beside a non-constant ``weights`` column,
        where they are required unless their every value is 0 or 1.  ``"target"``: they hold
        in the population the weights restore (randomization before sampling, or weights
        that read the baseline covariates only), and every method divides by them.
        ``"sample"``: they hold in the rows as drawn and the weights may read the treatment
        or later data, so at each declared node the fit estimates the weight-tilted
        probabilities from them with the node's learner and counts the node as estimated.
        :meth:`cleverly.longitudinal.LTMLE.fit` states the condition its interval then
        needs.  It needs ``treatment_probabilities`` or ``censoring_probabilities``.
    markov_order : int or None
        A statistical-model restriction of order ``k``.  Every nuisance model at node ``t``
        reads the baseline covariates and the last ``k + 1`` nodes only.  The estimand does
        not change.  ``None`` uses the full history.
    replicates : ReplicateDesign or None
        The survey's replicate weight columns, one value per unit
        (:mod:`cleverly.data.replicates`).  Their PSU groups become the clusters, and
        ``LTMLE``, ``SDR`` and ``IPSI`` report the replicate variance of every estimate
        (:mod:`cleverly.inference.replicate`).

    See Also
    --------
    PointTreatment : The same declaration for treatment given once.
    TimeToEvent : A baseline treatment with one time and one event column.
    CausalStudy : What a design is handed to along with the data.
    cleverly.datasets.make_longitudinal : A frame with the nodes this example names.

    Examples
    --------
    Two treatment nodes, with the covariates measured before each one and an observation
    indicator per node:

    >>> from cleverly import LongitudinalTreatment
    >>> design = LongitudinalTreatment(
    ...     outcome="Y",
    ...     treatment=["A1", "A2"],
    ...     baseline=["W1", "W2"],
    ...     time_varying=[[], ["L2"]],
    ...     censoring=["C1", "C2"],
    ... )
    >>> design.treatment
    ('A1', 'A2')

    ``time_varying`` is indexed by treatment node, so the first block is empty here: no
    covariate is measured between baseline and the first treatment.

    >>> design.time_varying
    ((), ('L2',))
    """

    outcome: str | Sequence[str] | Mapping[str, Sequence[str]] | Repeated
    treatment: str | Sequence[str]
    baseline: Sequence[str]
    time_varying: Sequence[Sequence[str]] | None = None
    censoring: Sequence[str] | None = None
    cluster: str | None = None
    weights: str | None = None
    weights_type: Literal["probability"] = "probability"
    weights_estimated: bool = False
    outcome_family: Family = "auto"
    continuous_treatment: Sequence[str] | Mapping[str, Any] = ()
    treatment_probabilities: Any = None
    censoring_probabilities: Any = None
    mechanism_law: MechanismLaw | None = None
    markov_order: int | None = None
    dose_atoms: Mapping[str, Sequence[float]] | None = None
    eliminate: Sequence[str] = ()
    replicates: ReplicateDesign | None = None

    def __post_init__(self) -> None:
        _check_node_law(self)
        object.__setattr__(self, "eliminate", tuple(str(cause) for cause in self.eliminate))
        check_markov_order(self.markov_order)
        continuous = self.continuous_treatment
        object.__setattr__(
            self,
            "continuous_treatment",
            tuple((str(name), support) for name, support in continuous.items())
            if isinstance(continuous, Mapping)
            else tuple(continuous),
        )
        if self.dose_atoms is not None:
            object.__setattr__(
                self,
                "dose_atoms",
                tuple(
                    (str(name), tuple(sorted(float(atom) for atom in atoms)))
                    for name, atoms in dict(self.dose_atoms).items()
                ),
            )
        if self.treatment_probabilities is not None:
            object.__setattr__(
                self,
                "treatment_probabilities",
                _node_probability_columns(self.treatment_probabilities),
            )
        if self.censoring_probabilities is not None:
            object.__setattr__(
                self,
                "censoring_probabilities",
                _censoring_probability_columns(self.censoring_probabilities),
            )
        if not isinstance(self.treatment, str):
            object.__setattr__(self, "treatment", tuple(self.treatment))
        object.__setattr__(self, "baseline", tuple(_label_list(self.baseline)))
        if self.time_varying is not None:
            object.__setattr__(
                self, "time_varying", tuple(tuple(block) for block in self.time_varying)
            )
        if self.censoring is not None:
            object.__setattr__(self, "censoring", tuple(_label_list(self.censoring)))
        if not self.treatment:
            raise DataError("a longitudinal design needs at least one treatment node")

    def prepare(self, data: Any) -> LongitudinalData:
        """Validate data and construct its ordered longitudinal representation.

        Parameters
        ----------
        data : dataframe or LongitudinalData
            Pandas, Polars, or prepared longitudinal data.

        Returns
        -------
        LongitudinalData
            Validated time-ordered representation.
        """
        if isinstance(data, LongitudinalData) and data.eliminated:
            raise DataError(
                "the supplied LongitudinalData already eliminates "
                f"{list(data.eliminated)}; pass the container built without eliminate= and "
                "declare eliminate= on the design"
            )
        if isinstance(data, LongitudinalData):
            if self.markov_order is not None and data.markov_order is None:
                data = data.with_markov_order(self.markov_order)
            self._check_prepared(data)
            return data.eliminating(self.eliminate)
        prepared = LongitudinalData.from_frame(
            data,
            outcome=self.outcome,
            treatment=self.treatment,
            baseline=self.baseline,
            time_varying=self.time_varying,
            censoring=self.censoring,
            id=self.cluster,
            weights=self.weights,
            weights_type=self.weights_type,
            weights_estimated=self.weights_estimated,
            family=self.outcome_family,
            continuous_treatment=_declared_continuous(self.continuous_treatment),
            treatment_probabilities=(
                None
                if self.treatment_probabilities is None
                else {node: dict(pairs) for node, pairs in self.treatment_probabilities}
            ),
            censoring_probabilities=(
                None if self.censoring_probabilities is None else dict(self.censoring_probabilities)
            ),
            mechanism_law=self.mechanism_law,
            dose_atoms=None if self.dose_atoms is None else dict(self.dose_atoms),
            eliminate=self.eliminate,
            replicates=self.replicates,
        )
        if self.markov_order is None:
            return prepared
        return prepared.with_markov_order(self.markov_order)

    def _outcome_roles(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The event nodes and cause labels this outcome declaration implies.

        One field spells three designs: a name is an end-of-study outcome, a sequence is a
        survival process, and a mapping of cause to sequence is competing risks. The
        container records them as ``event_names`` plus ``cause_labels``, so composing them
        forward is what makes the three comparable without inspecting arrays.
        """
        if isinstance(self.outcome, (str, Repeated)):
            return (), ()
        if isinstance(self.outcome, Mapping):
            causes = tuple(self.outcome)
            return tuple(node for cause in causes for node in self.outcome[cause]), causes
        return tuple(self.outcome), ()

    def _check_prepared(self, data: LongitudinalData) -> None:
        """Reconcile an already-built container with the roles this design declares.

        The point-treatment reasoning applies unchanged, and the node ordering makes it
        sharper: ``functional.adjustment`` records this design's baseline, and a sequential
        fit's history is not recoverable from the arrays afterwards.
        """
        events, causes = self._outcome_roles()
        empty: tuple[str, ...] = ()
        held = isinstance(self.treatment, str)
        # A vector node is declared as its list of columns and named by their join.
        declared_treatment = (
            (self.treatment,)
            if held
            else tuple(node if isinstance(node, str) else "+".join(node) for node in self.treatment)
        )
        blocks = (
            tuple(empty for _ in range(data.n_times if held else len(declared_treatment)))
            if self.time_varying is None
            else tuple(_kept(data, block) for block in self.time_varying)
        )
        repeated = self.outcome.columns if isinstance(self.outcome, Repeated) else ()
        # The container records Y_s as the first covariate of node s + 1, unless the covariate
        # screen dropped a constant copy.  The repeated nodes are compared on their own below,
        # so they are removed from both sides of the covariate comparison.
        unmatched = {*repeated, *data.repeated_names}
        blocks = tuple(tuple(name for name in block if name not in unmatched) for block in blocks)
        prepared_blocks = tuple(
            _source_names(data, [name for name in block if name not in unmatched])
            for block in data.time_varying_names
        )
        expected: tuple[tuple[str, Any, Any], ...] = (
            ("treatment", declared_treatment, tuple(data.treatment_names)),
            ("held treatment", held, data.treatment_held),
            ("markov_order", self.markov_order, data.markov_order),
            ("time grid", None, data.time_grid),
            ("baseline", _kept(data, self.baseline), _source_names(data, data.baseline_names)),
            ("time_varying", blocks, prepared_blocks),
            ("censoring", tuple(self.censoring or ()), tuple(data.censoring_names)),
            ("cluster", self.cluster, data.cluster_name),
            ("weights", self.weights, data.weights_name),
            ("weights_type", self.weights_type, data.weight_spec.kind),
            ("weights_estimated", self.weights_estimated, data.weight_spec.estimated),
            ("replicates", _replicate_facts(self.replicates), _replicate_facts(data.replicates)),
            ("outcome event nodes", events, tuple(data.event_names)),
            ("repeated outcome nodes", repeated, tuple(data.repeated_names)),
            ("outcome causes", causes, tuple(data.cause_labels)),
            (
                "continuous_treatment",
                _continuous_names(self.continuous_treatment),
                data.continuous_columns,
            ),
            (
                "the declared dose supports",
                _named_declarations(self.continuous_treatment),
                _held_supports(data),
            ),
            (
                "dose_atoms",
                dict(self.dose_atoms or ()),
                _held_atoms(data),
            ),
            (
                "treatment_probabilities",
                self.treatment_probabilities,
                _held_node_columns(data),
            ),
            (
                "censoring_probabilities",
                self.censoring_probabilities,
                _held_censoring_columns(data),
            ),
            ("mechanism_law", self.mechanism_law, _held_law(data)),
        )
        for role, declared, held in expected:
            if declared != held:
                raise DataError(
                    f"the supplied LongitudinalData was built with {role}={held!r}, but this "
                    f"design declares {role}={declared!r}; build the data from this design, "
                    "or correct the design"
                )
        if not events and isinstance(self.outcome, str) and self.outcome != data.outcome_name:
            raise DataError(
                f"the supplied LongitudinalData was built with outcome={data.outcome_name!r}, "
                f"but this design declares outcome={self.outcome!r}"
            )
        if self.outcome_family != "auto" and self.outcome_family != data.family:
            raise DataError(
                f"the supplied LongitudinalData has family={data.family!r}, but this design "
                f"declares outcome_family={self.outcome_family!r}"
            )


@dataclass(frozen=True)
class TimeToEvent:
    r"""Declare a baseline treatment with one follow-up time and one event code per unit.

    The data hold one row per unit.  The time is binned onto a grid
    :math:`0 = g_0 < g_1 < \dots < g_K`, node :math:`k` covers :math:`(g_{k-1}, g_k]`, and
    the treatment is one decision held over every node.
    :meth:`cleverly.longitudinal.LongitudinalData.from_time_to_event` states the binning
    rules and the refusals.  The estimand is a risk or a cumulative incidence at the grid
    times, as for a survival :class:`LongitudinalTreatment`.  At a grid time before which
    no follower of a regimen had the event, the risk is zero and reports no interval
    (status ``"constant_node_plugin"``).

    Parameters
    ----------
    time : str
        The follow-up time column.  Every time is a positive finite number.
    event : str
        The event-code column: ``0`` for censored, and a positive integer per cause.
    treatment : str
        The baseline treatment column.
    baseline : sequence of str
        Covariates measured before the treatment.  The list names at least one column.
    grid : sequence of float, "continuous", or None
        The grid times, which are the visit times.  ``None`` needs integer times and uses
        :math:`g_k = k` up to the largest event time.  The fit costs :math:`K(K+1)/2`
        sequential regressions per regimen and cause, so a default grid on day-level times
        can hold thousands of nodes.  ``"continuous"`` bins nothing: the times stay as
        observed and ``TMLEMethod`` runs the continuous-time one-step TMLE of
        :class:`cleverly.survival.ContinuousSurvivalTMLE` on a binary treatment, at the
        target times that ``horizons=`` names.
    causes : mapping of int to str or None
        The label of each nonzero event code.  ``None`` reads codes ``{0, 1}`` as one event
        and any other codes as competing causes labelled ``str(code)``.
    cluster : str or None
        Independent-cluster identifier.
    weights : str or None
        Probability-weight column.
    weights_type : {"probability"}
        Interpretation of ``weights``.
    weights_estimated : bool
        Whether the supplied weights were estimated from these data.
    time_varying : None
        Not accepted.  One row per unit holds no covariate measured after baseline, so any
        other value raises :class:`~cleverly.exceptions.CapabilityError` with code
        ``api_redirection``.
    continuous_treatment : bool
        Whether the treatment is a continuous dose.  A regimen is then a modified treatment
        policy at baseline.
    treatment_probabilities : mapping of level to str, or None
        The known baseline treatment mechanism (a tuple of ``(level, column)`` pairs is also
        accepted) of a randomized design: each treatment level
        mapped to the column that holds :math:`P(A = \text{level} \mid W)`.  The fit then
        divides by these probabilities and fits no treatment learner.  A design names
        columns, so the array forms of :meth:`cleverly.longitudinal.LTMLE.fit` are refused
        here.
    treatment_support : Support or None
        The declared conditional support of a continuous treatment.
    dose_atoms : sequence of float
        The doses of a continuous treatment with a recorded point mass.
    eliminate : sequence of str
        The competing causes to prevent, by the labels of ``causes``.  The estimand is
        then the risk of each remaining cause had the named causes been prevented (Young
        et al. 2020): their events are treated as censoring, and the fit models them beside
        the censoring.  Needs competing causes.
    censoring_probabilities : mapping of float to str, or None
        Known censoring probabilities: each grid time before the last mapped to the column
        that holds the probability of still being observed after it, given the treatment
        received, the covariates and being event-free and observed through it.  The fit then
        divides by these probabilities at that time and fits no censoring learner there.
    mechanism_law : {"target", "sample"} or None
        How the declared probabilities are read beside a non-constant ``weights`` column,
        where they are required unless their every value is 0 or 1.  ``"target"``: they hold
        in the population the weights restore (randomization before sampling, or weights
        that read the baseline covariates only), and every method divides by them.
        ``"sample"``: they hold in the rows as drawn and the weights may read the treatment
        or later data, so at each declared node the fit estimates the weight-tilted
        probabilities from them with the node's learner and counts the node as estimated.
        :meth:`cleverly.longitudinal.LTMLE.fit` states the condition its interval then
        needs.  It needs ``treatment_probabilities`` or ``censoring_probabilities``.
    replicates : ReplicateDesign or None
        The survey's replicate weight columns, one value per unit
        (:mod:`cleverly.data.replicates`).  The binned survival estimators report the
        replicate variance of every estimate.  Refused under ``grid="continuous"``
        (roadmap X6).

    Attributes
    ----------
    outcome : str

    See Also
    --------
    LongitudinalTreatment : The wide layout, which also takes post-baseline covariates.
    CausalStudy : What a design is handed to along with the data.
    cleverly.longitudinal.LongitudinalData.from_time_to_event : The container it builds.

    Examples
    --------
    >>> from cleverly import TimeToEvent
    >>> design = TimeToEvent(
    ...     time="ftime", event="ftype", treatment="arm", baseline=["age"], grid=[30, 60, 90]
    ... )
    >>> design.grid
    (30.0, 60.0, 90.0)
    """

    time: str
    event: str
    treatment: str
    baseline: Sequence[str]
    grid: Sequence[float] | Literal["continuous"] | None = None
    causes: Mapping[int, str] | None = None
    cluster: str | None = None
    weights: str | None = None
    weights_type: Literal["probability"] = "probability"
    weights_estimated: bool = False
    time_varying: None = None
    continuous_treatment: bool = False
    treatment_probabilities: Any = None
    treatment_support: Any = None
    dose_atoms: Sequence[float] = ()
    eliminate: Sequence[str] = ()
    censoring_probabilities: Mapping[float, str] | None = None
    mechanism_law: MechanismLaw | None = None
    replicates: ReplicateDesign | None = None

    def __post_init__(self) -> None:
        _check_node_law(self)
        object.__setattr__(self, "dose_atoms", tuple(float(atom) for atom in self.dose_atoms))
        object.__setattr__(self, "eliminate", tuple(str(cause) for cause in self.eliminate))
        if self.censoring_probabilities is not None:
            if not isinstance(self.censoring_probabilities, Mapping) or not all(
                isinstance(column, str) for column in self.censoring_probabilities.values()
            ):
                raise DataError(
                    "TimeToEvent(censoring_probabilities=) maps each grid time to the column "
                    "that holds the retention probability there, as every other design field "
                    "names columns."
                )
            object.__setattr__(
                self,
                "censoring_probabilities",
                {float(g): str(column) for g, column in self.censoring_probabilities.items()},
            )
        if self.treatment_probabilities is not None:
            columns = probability_columns(_stored_pairs(self.treatment_probabilities))
            if columns is None:
                raise DataError(
                    "TimeToEvent(treatment_probabilities=) maps each treatment level to the "
                    "column that holds its probability, as every other design field names "
                    "columns. Put the probabilities in the frame, or pass the arrays to "
                    "LTMLE.fit(treatment_probabilities=)."
                )
            object.__setattr__(self, "treatment_probabilities", columns)
        if self.time_varying is not None:
            raise CapabilityError(
                "TimeToEvent reads one row per unit, so it has no covariate measured after "
                "baseline.",
                reason=RefusalReason.API_REDIRECTION,
                alternative=(
                    "Use LongitudinalTreatment(treatment='A', time_varying=...) on the wide layout."
                ),
            )
        if not isinstance(self.treatment, str):
            raise TypeError(
                "TimeToEvent takes one baseline treatment column; a treatment that changes "
                "over time needs LongitudinalTreatment on the wide layout"
            )
        object.__setattr__(self, "baseline", tuple(_label_list(self.baseline)))
        if isinstance(self.grid, str):
            if self.grid != "continuous":
                raise ValueError("TimeToEvent(grid=) is a sequence of times, 'continuous' or None")
            declared = [
                name
                for name, value, default in (
                    ("cluster", self.cluster, None),
                    ("weights", self.weights, None),
                    ("weights_estimated", self.weights_estimated, False),
                    ("continuous_treatment", self.continuous_treatment, False),
                    ("treatment_probabilities", self.treatment_probabilities, None),
                    ("treatment_support", self.treatment_support, None),
                    ("dose_atoms", self.dose_atoms, ()),
                    ("eliminate", self.eliminate, ()),
                    ("censoring_probabilities", self.censoring_probabilities, None),
                    ("replicates", self.replicates, None),
                )
                if value != default
            ]
            if declared:
                raise CapabilityError(
                    f"TimeToEvent(grid='continuous') cannot take {declared}: the "
                    "continuous-time TMLE has no source or study for clusters, weights, a "
                    "dose, declared mechanisms or eliminated causes (roadmap X6).",
                    reason=RefusalReason.IMPLEMENTATION_GAP,
                    alternative=(
                        "Declare grid= for the binned survival estimators, which take them."
                    ),
                    roadmap="X6",
                )
        elif self.grid is not None:
            object.__setattr__(self, "grid", tuple(float(g) for g in self.grid))
        if self.causes is not None:
            object.__setattr__(self, "causes", dict(self.causes))

    @property
    def outcome(self) -> str:
        """The event-code column, which the identified functional names as the outcome."""
        return self.event

    @property
    def continuous(self) -> bool:
        """Whether the times stay as observed (``grid="continuous"``)."""
        return self.grid == "continuous"

    def prepare(self, data: Any) -> LongitudinalData:
        """Validate data and construct its held survival representation.

        Parameters
        ----------
        data : dataframe or LongitudinalData
            Pandas, Polars, or prepared longitudinal data.

        Returns
        -------
        LongitudinalData
            The held container with its time grid.
        """
        if self.continuous:
            if not is_dataframe(data):
                raise DataError(
                    "TimeToEvent(grid='continuous') reads a pandas or polars frame; a "
                    "LongitudinalData container is already binned"
                )
            return ContinuousSurvivalData.from_frame(  # type: ignore[return-value]
                data,
                time=self.time,
                event=self.event,
                treatment=self.treatment,
                baseline=self.baseline,
                causes=self.causes,
            )
        if isinstance(data, LongitudinalData) and data.eliminated:
            raise DataError(
                "the supplied LongitudinalData already eliminates "
                f"{list(data.eliminated)}; pass the container built without eliminate= and "
                "declare eliminate= on the design"
            )
        if isinstance(data, LongitudinalData):
            self._check_prepared(data)
            return data.eliminating(self.eliminate)
        built = LongitudinalData.from_time_to_event(
            data,
            time=self.time,
            event=self.event,
            treatment=self.treatment,
            baseline=self.baseline,
            grid=None if isinstance(self.grid, str) else self.grid,
            causes=self.causes,
            id=self.cluster,
            weights=self.weights,
            weights_type=self.weights_type,
            weights_estimated=self.weights_estimated,
            continuous_treatment=self.continuous_treatment,
            treatment_probabilities=(
                None if self.treatment_probabilities is None else dict(self.treatment_probabilities)
            ),
            eliminate=self.eliminate,
            replicates=self.replicates,
            censoring_probabilities=self.censoring_probabilities,
            mechanism_law=self.mechanism_law,
        )
        return _declare_every_node(built, self.treatment_support, self.dose_atoms)

    def _check_prepared(self, data: LongitudinalData) -> None:
        """Reconcile an already-built container with the roles this design declares."""
        held_columns = dict(_held_node_columns(data) or ()).get(self.treatment)
        expected: tuple[tuple[str, Any, Any], ...] = (
            ("treatment_probabilities", self.treatment_probabilities, held_columns),
            ("censoring_probabilities", self.censoring_probabilities, _held_censoring(data)),
            ("mechanism_law", self.mechanism_law, _held_law(data)),
            ("time", self.time, data.time_name),
            ("event", self.event, data.event_name),
            ("treatment", (self.treatment,), tuple(data.treatment_names)),
            ("held treatment", True, data.treatment_held),
            ("baseline", _kept(data, self.baseline), _source_names(data, data.baseline_names)),
            ("cluster", self.cluster, data.cluster_name),
            ("weights", self.weights, data.weights_name),
            ("weights_type", self.weights_type, data.weight_spec.kind),
            ("weights_estimated", self.weights_estimated, data.weight_spec.estimated),
            ("replicates", _replicate_facts(self.replicates), _replicate_facts(data.replicates)),
            ("continuous_treatment", self.continuous_treatment, data.is_continuous_node(1)),
            ("treatment_support", self.treatment_support, data.node_support(1)),
            ("dose_atoms", tuple(sorted(self.dose_atoms)), data.node_atoms(1)),
        )
        for role, declared, held in expected:
            if declared != held:
                raise DataError(
                    f"the supplied LongitudinalData was built with {role}={held!r}, but this "
                    f"design declares {role}={declared!r}; build the data from this design, "
                    "or correct the design"
                )
        grid = self.grid if self.grid is not None else _default_grid(data)
        if tuple(grid) != data.time_grid:
            declared_grid = "the default grid " if self.grid is None else ""
            raise DataError(
                f"the supplied LongitudinalData was built with grid={data.time_grid!r}, but "
                f"this design declares {declared_grid}grid={tuple(grid)!r}"
            )
        held_causes = (
            dict(zip(data.event_codes, data.cause_labels, strict=True))
            if data.cause_labels
            else None
        )
        declared_causes = (
            dict(self.causes)
            if self.causes is not None
            else None
            if set(data.event_codes) <= {1}
            else {code: str(code) for code in data.event_codes}
        )
        if declared_causes != held_causes:
            raise DataError(
                f"the supplied LongitudinalData was built with causes={held_causes!r}, but "
                f"this design declares causes={self.causes!r}; build the data from this "
                "design, or correct the design"
            )


@dataclass(frozen=True)
class LongPanel:
    """Declare a longitudinal study read from a long panel: one row per unit and time.

    Each row holds the covariates measured before that row's decision, the decision, and
    whether the unit is still observed after it.
    :meth:`cleverly.longitudinal.LongitudinalData.from_long_panel` states the layout, the
    generated column names and the refusals.  The estimands are those of
    :class:`LongitudinalTreatment`, and one unit's rows are one observation.

    Parameters
    ----------
    unit : str
        The unit identifier column.
    time : str
        The decision-time column.
    treatment : str or sequence of str
        The decision at each row.  A list of columns is one vector node per time.
    baseline : sequence of str
        Unit-level covariates measured before the first decision.  The list names at least one
        column.
    time_varying : sequence of str
        Covariates measured at each row before that row's decision.
    censoring : str or None
        ``1`` where the unit is still observed after the row's decision.
    outcome : str or None
        An end-of-study outcome, one value per unit.
    event : str or mapping of str to str or None
        A survival event indicator on each row, or one column per competing cause.
        Declare exactly one of ``outcome`` and ``event``.
    times : sequence or None
        Every decision time, in time order.  ``None`` uses the times the panel holds, sorted,
        and needs numbers, dates or durations.
    cluster : str or None
        Independent-cluster identifier, constant within a unit.
    weights : str or None
        Unit-level probability-weight column.
    weights_type : {"probability"}
        Interpretation of ``weights``.
    weights_estimated : bool
        Whether the supplied weights were estimated from these data.
    outcome_family : {"auto", "gaussian", "binomial"}
        Outcome family used by the sequential regressions.
    continuous_treatment : bool
        Whether the treatment holds a continuous dose at every node.
    treatment_support : Support or None
        The declared conditional support of the dose at every node.
    dose_atoms : sequence of float
        The doses with a recorded point mass at every node.
    treatment_probabilities : mapping of level to str, or None
        The known treatment mechanism: each level mapped to the column that holds
        ``P(A_t = level | past)`` on each row.  A tuple of ``(level, column)`` pairs, the form
        the design stores, is also accepted.
    censoring_probabilities : str or None
        The column that holds ``P(C_t = 1 | past)`` on each row.
    mechanism_law : {"target", "sample"} or None
        How the declared probabilities are read beside a non-constant ``weights`` column,
        where they are required unless their every value is 0 or 1.  ``"target"``: they hold
        in the population the weights restore (randomization before sampling, or weights
        that read the baseline covariates only), and every method divides by them.
        ``"sample"``: they hold in the rows as drawn and the weights may read the treatment
        or later data, so at each declared node the fit estimates the weight-tilted
        probabilities from them with the node's learner and counts the node as estimated.
        :meth:`cleverly.longitudinal.LTMLE.fit` states the condition its interval then
        needs.  It needs ``treatment_probabilities`` or ``censoring_probabilities``.
    eliminate : sequence of str
        The competing causes to prevent, by label.  The estimand is then the risk of each
        remaining cause had the named causes been prevented (Young et al. 2020): their events
        are treated as censoring, and the fit models them beside the censoring.  Needs the
        mapping form of ``event=``.
    replicates : ReplicateDesign or None
        The survey's replicate weight columns, one value per unit
        (:mod:`cleverly.data.replicates`).  Their PSU groups become the clusters, and
        ``LTMLE``, ``SDR`` and ``IPSI`` report the replicate variance of every estimate
        (:mod:`cleverly.inference.replicate`).

    See Also
    --------
    LongitudinalTreatment : The same declaration on a wide frame.
    CausalStudy : What a design is handed to along with the data.
    cleverly.longitudinal.LongitudinalData.from_long_panel : The container it builds.

    Examples
    --------
    >>> from cleverly import LongPanel
    >>> design = LongPanel(
    ...     unit="customer",
    ...     time="week",
    ...     treatment="offer",
    ...     baseline=["age"],
    ...     time_varying=["engagement"],
    ...     censoring="active",
    ...     outcome="bought",
    ... )
    >>> design.time_varying
    ('engagement',)
    """

    unit: str
    time: str
    treatment: str | Sequence[str]
    baseline: Sequence[str]
    time_varying: Sequence[str] = ()
    censoring: str | None = None
    outcome: str | None = None
    event: str | Mapping[str, str] | None = None
    times: Sequence[Any] | None = None
    cluster: str | None = None
    weights: str | None = None
    weights_type: Literal["probability"] = "probability"
    weights_estimated: bool = False
    outcome_family: Family = "auto"
    continuous_treatment: bool = False
    treatment_probabilities: Mapping[Any, str] | None = None
    censoring_probabilities: str | None = None
    mechanism_law: MechanismLaw | None = None
    treatment_support: Any = None
    dose_atoms: Sequence[float] = ()
    eliminate: Sequence[str] = ()
    replicates: ReplicateDesign | None = None

    def __post_init__(self) -> None:
        _check_node_law(self)
        object.__setattr__(self, "dose_atoms", tuple(float(atom) for atom in self.dose_atoms))
        object.__setattr__(self, "eliminate", tuple(str(cause) for cause in self.eliminate))
        if (self.outcome is None) == (self.event is None):
            raise DataError(
                "LongPanel declares exactly one of outcome= (one end-of-study value per unit) "
                "and event= (an event indicator on each row)"
            )
        if not isinstance(self.treatment, str):
            object.__setattr__(self, "treatment", tuple(self.treatment))
        object.__setattr__(self, "baseline", tuple(_label_list(self.baseline)))
        object.__setattr__(self, "time_varying", tuple(self.time_varying))
        if isinstance(self.event, Mapping):
            object.__setattr__(self, "event", tuple(self.event.items()))
        if self.times is not None:
            object.__setattr__(self, "times", tuple(self.times))
        if self.treatment_probabilities is not None:
            declared = _stored_pairs(self.treatment_probabilities)
            object.__setattr__(self, "treatment_probabilities", tuple(declared.items()))

    @property
    def outcome_role(self) -> Any:
        """The outcome the identified functional names: the outcome or the event columns."""
        if self.outcome is not None:
            return self.outcome
        return dict(self.event) if isinstance(self.event, tuple) else self.event

    def prepare(self, data: Any) -> LongitudinalData:
        """Validate a long panel and construct its trajectory representation.

        Parameters
        ----------
        data : dataframe or LongitudinalData
            A pandas or polars long panel, or data that this design prepared.

        Returns
        -------
        LongitudinalData
            Validated time-ordered representation.
        """
        if isinstance(data, LongitudinalData) and data.eliminated:
            raise DataError(
                "the supplied LongitudinalData already eliminates "
                f"{list(data.eliminated)}; pass the container built without eliminate= and "
                "declare eliminate= on the design"
            )
        if isinstance(data, LongitudinalData):
            self._check_prepared(data)
            return data.eliminating(self.eliminate)
        built = LongitudinalData.from_long_panel(
            data,
            unit=self.unit,
            time=self.time,
            treatment=self.treatment,
            baseline=self.baseline,
            time_varying=self.time_varying,
            censoring=self.censoring,
            outcome=self.outcome,
            event=dict(self.event) if isinstance(self.event, tuple) else self.event,
            times=self.times,
            cluster=self.cluster,
            weights=self.weights,
            weights_type=self.weights_type,
            weights_estimated=self.weights_estimated,
            family=self.outcome_family,
            continuous_treatment=self.continuous_treatment,
            treatment_probabilities=(
                None if self.treatment_probabilities is None else dict(self.treatment_probabilities)
            ),
            censoring_probabilities=self.censoring_probabilities,
            mechanism_law=self.mechanism_law,
            eliminate=self.eliminate,
            replicates=self.replicates,
        )
        return _declare_every_node(built, self.treatment_support, self.dose_atoms)

    def _check_prepared(self, data: LongitudinalData) -> None:
        """Reconcile an already-built container with the roles this design declares."""
        layout = data.panel
        if layout is None:
            raise DataError(
                "the supplied LongitudinalData was built from a wide frame, but this design "
                "declares a long panel; pass the panel, or use LongitudinalTreatment"
            )
        role: Any = None if self.event is None else self.outcome_role
        event = () if role is None else (role,) if isinstance(role, str) else tuple(role.values())
        expected: tuple[tuple[str, Any, Any], ...] = (
            ("unit", self.unit, layout.unit),
            ("time", self.time, layout.time),
            (
                "treatment",
                (self.treatment,) if isinstance(self.treatment, str) else self.treatment,
                layout.treatment,
            ),
            ("baseline", _kept(data, self.baseline), _source_names(data, layout.baseline)),
            (
                "time_varying",
                _kept(data, self.time_varying),
                _source_names(data, layout.time_varying),
            ),
            ("censoring", self.censoring, layout.censoring),
            ("outcome", self.outcome, layout.outcome),
            ("event", event, layout.event),
            ("cluster", self.cluster, layout.cluster),
            ("weights", self.weights, layout.weights),
            (
                "treatment_probabilities",
                None
                if self.treatment_probabilities is None
                else dict(self.treatment_probabilities),
                None
                if layout.treatment_probabilities is None
                else dict(layout.treatment_probabilities),
            ),
            (
                "censoring_probabilities",
                self.censoring_probabilities,
                layout.censoring_probabilities,
            ),
            ("mechanism_law", self.mechanism_law, _held_law(data)),
            ("weights_type", self.weights_type, data.weight_spec.kind),
            ("weights_estimated", self.weights_estimated, data.weight_spec.estimated),
            ("replicates", _replicate_facts(self.replicates), _replicate_facts(data.replicates)),
            ("continuous_treatment", self.continuous_treatment, data.is_continuous_node(1)),
            ("treatment_support", self.treatment_support, data.node_support(1)),
            ("dose_atoms", tuple(sorted(self.dose_atoms)), data.node_atoms(1)),
        )
        if self.times is not None:
            expected += (("times", tuple(self.times), layout.decision_times),)
        if self.outcome_family != "auto":
            expected += (("outcome_family", self.outcome_family, data.family),)
        for role, declared, held in expected:
            if declared != held:
                raise DataError(
                    f"the supplied LongitudinalData was built with {role}={held!r}, but this "
                    f"design declares {role}={declared!r}; build the data from this design, "
                    "or correct the design"
                )


def _continuous_names(declared: Any) -> tuple[str, ...]:
    """The node names of a normalized ``continuous_treatment``: names, or (name, support)."""
    return tuple(item[0] if isinstance(item, tuple) else item for item in declared)


def _named_declarations(declared: Any) -> dict[str, Any]:
    """The declared supports of a normalized ``continuous_treatment``, without ``None``."""
    return {
        item[0]: item[1] for item in declared if isinstance(item, tuple) and item[1] is not None
    }


def _declared_continuous(declared: Any) -> Sequence[str] | Mapping[str, Any]:
    """A normalized ``continuous_treatment`` in the form ``from_frame`` reads."""
    if declared and isinstance(declared[0], tuple):
        return dict(declared)
    return declared


def _point_atoms(declared: Any) -> Any:
    """Declared point atoms in one form: sorted floats, or sorted ``(component, atoms)`` pairs.

    A vector treatment declares its atoms by component, as a mapping or as the pairs
    :attr:`cleverly.data.CausalData.dose_atoms` holds.
    """
    if isinstance(declared, Mapping):
        declared = tuple(declared.items())
    pairs = [entry for entry in declared if isinstance(entry, tuple)]
    if pairs:
        return tuple(
            sorted((str(name), tuple(sorted(float(a) for a in atoms))) for name, atoms in pairs)
        )
    return tuple(sorted(float(atom) for atom in declared))


def _declared_atoms(declared: Any) -> Any:
    """The atoms as ``with_dose_declarations`` takes them: a mapping for a vector."""
    if declared and isinstance(declared[0], tuple):
        return dict(declared)
    return declared


def _point_support(declared: Any) -> Any:
    """A point support for comparison: a vector's component supports become a dict."""
    return dict(declared) if isinstance(declared, Mapping | tuple) else declared


def _held_supports(data: LongitudinalData) -> dict[str, Any]:
    """The declared support of each continuous node or component of ``data``, by name."""
    if data.treatment_held:
        support = data.node_support(1)
        return {} if support is None else {data.treatment_names[0]: support}
    held = {
        name: data.node_support(time)
        for time, name in enumerate(data.treatment_names, start=1)
        if data.node_support(time) is not None
    }
    for time in range(1, data.n_times + 1):
        held.update(data.component_supports(time))
    return held


def _held_atoms(data: LongitudinalData) -> dict[str, tuple[float, ...]]:
    """The declared atoms of each continuous node or component of ``data``, by name."""
    if data.treatment_held:
        atoms = data.node_atoms(1)
        return {data.treatment_names[0]: atoms} if atoms else {}
    held = {
        name: data.node_atoms(time)
        for time, name in enumerate(data.treatment_names, start=1)
        if data.node_atoms(time)
    }
    for time in range(1, data.n_times + 1):
        held.update(data.component_atoms(time))
    return held


def _declare_every_node(
    data: LongitudinalData, support: Any, atoms: Sequence[float]
) -> LongitudinalData:
    """Declare one support and one atom set at every treatment node of ``data``."""
    if support is None and not atoms:
        return data
    names = tuple(dict.fromkeys(data.treatment_names))
    return data.with_dose_declarations(
        {} if support is None else dict.fromkeys(names, support),
        {} if not atoms else dict.fromkeys(names, atoms),
    )


def _default_grid(data: LongitudinalData) -> tuple[float, ...]:
    """The grid ``grid=None`` gives on this container's times: 1 to the largest event time."""
    times, codes = data.to_time_to_event()
    events = times[codes > 0]
    last = float(events.max()) if events.size else 0.0
    if not last.is_integer():
        return ()
    return tuple(float(g) for g in range(1, int(last) + 1))


@dataclass(frozen=True)
class ATE:
    """Compare population counterfactual means against one reference arm.

    Parameters
    ----------
    reference : Any or None
        Treatment level used as the reference. ``None`` uses the design default.

    See Also
    --------
    ATT : The same contrast restricted to the units in each comparison arm.
    ATC : The same contrast restricted to the units in the reference arm.
    RiskRatio : The same comparison on the ratio scale.
    CounterfactualMean : The arm means the contrast is taken between.

    Examples
    --------
    >>> from cleverly import ATE
    >>> estimand = ATE(reference=0)
    >>> estimand.reference
    0
    """

    reference: Any = None
    name: str = field(default="ate", init=False)

    @property
    def definition(self) -> str:
        """Return the population-average contrast definition."""
        return "average treatment effect, E[Y^a] - E[Y^reference]"


#: The populations a :class:`TrialATE` averages the trial's conditional effect over.
TrialPopulation = Literal["pooled", "trial"]


@dataclass(frozen=True)
class TrialATE:
    """The trial's treatment effect, estimated with external data pooled in.

    The trial's conditional effect at covariates ``W`` is the difference in the trial's
    mean outcome between the arms among trial rows with those covariates. ``population``
    says over whose covariates it is averaged. The contrast is the second treatment level
    against the first, in sorted order, as :class:`ATE` takes it by default. The estimand
    is on the difference scale only.

    Parameters
    ----------
    population : {"pooled", "trial"}
        ``"trial"`` averages over the trial's covariates, which is the trial's average
        treatment effect. ``"pooled"`` averages over the covariates of every row, trial and
        external; it also needs every external row's covariates to occur in the trial.
        Required, because the two differ whenever trial membership depends on the
        covariates.

    Raises
    ------
    ValueError
        When ``population`` is neither ``"pooled"`` nor ``"trial"``.

    See Also
    --------
    TrialWithExternalData : The design this estimand is identified on.
    AdaptiveTMLEMethod : The method that estimates it.
    ATE : The average treatment effect of a single study.

    Examples
    --------
    >>> from cleverly import TrialATE
    >>> TrialATE(population="trial").definition
    'trial effect averaged over the trial covariates, E[Y^1 - Y^0 | S = 1]'
    """

    population: TrialPopulation
    name: str = field(default="ate", init=False)

    def __post_init__(self) -> None:
        if self.population not in ("pooled", "trial"):
            raise ValueError(f"population must be 'pooled' or 'trial'; got {self.population!r}")

    @property
    def definition(self) -> str:
        """Return the effect's definition for the declared population."""
        if self.population == "trial":
            return "trial effect averaged over the trial covariates, E[Y^1 - Y^0 | S = 1]"
        return (
            "trial effect averaged over the covariates of every row, trial and external, "
            "E_W[E(Y^1 - Y^0 | S = 1, W)]"
        )


@dataclass(frozen=True)
class ATT:
    """Compare counterfactual means among units in each comparison arm.

    Parameters
    ----------
    reference : Any or None
        Treatment level used as the reference. ``None`` uses the design default.

    See Also
    --------
    ATE : The same contrast over the whole population.
    ATC : The same contrast restricted to the units in the reference arm.
    cleverly.ControlledDirectEffect : An arm contrast holding an intermediate fixed.

    Examples
    --------
    >>> from cleverly import ATT
    >>> estimand = ATT(reference=0)
    >>> estimand.reference
    0
    """

    reference: Any = None
    name: str = field(default="att", init=False)

    @property
    def definition(self) -> str:
        """Return the treated-population contrast definition."""
        return "average treatment effect among units receiving each comparison arm"


@dataclass(frozen=True)
class ATC:
    """Compare counterfactual means among units in the reference arm.

    Parameters
    ----------
    reference : Any or None
        Treatment level that defines the target population and comparison reference.

    See Also
    --------
    ATE : The same contrast over the whole population.
    ATT : The same contrast restricted to the units in each comparison arm.
    CounterfactualMean : The arm means the contrast is taken between.

    Examples
    --------
    >>> from cleverly import ATC
    >>> estimand = ATC(reference=0)
    >>> estimand.reference
    0
    """

    reference: Any = None
    name: str = field(default="atc", init=False)

    @property
    def definition(self) -> str:
        """Return the reference-population contrast definition."""
        return "average treatment effect among units receiving the reference arm"


@dataclass(frozen=True)
class CounterfactualMean:
    """Request counterfactual outcome means by treatment level.

    Parameters
    ----------
    treatment : Any or None
        One treatment level to retain. ``None`` reports every supported level.

    See Also
    --------
    ATE : The contrast between these means.
    RegimeMean : Means under declared regimens rather than fixed levels.
    ModifiedTreatmentPolicy : Means under modified treatment policies.

    Examples
    --------
    >>> from cleverly import CounterfactualMean
    >>> estimand = CounterfactualMean(treatment=1)
    >>> estimand.treatment
    1
    """

    treatment: Any = None
    name: str = field(default="ey", init=False)

    @property
    def definition(self) -> str:
        """Return the counterfactual-mean definition."""
        return (
            "counterfactual mean under each treatment, E[Y^a]"
            if self.treatment is None
            else f"counterfactual mean under treatment {self.treatment!r}, E[Y^a]"
        )


@dataclass(frozen=True)
class NaturalCourseMean:
    """Request the observed-course outcome mean.

    With complete outcomes this is the empirical mean of ``Y``. It reads the observed
    law alone, so it estimates no nuisance and makes no exchangeability assumption. A
    TMLE fit of this target alone, without baseline strata, runs no learner:
    ``planned_fits()`` counts none, the estimate is the weighted mean of ``Y`` and its
    influence curve is ``w (Y - psi)``. The diagnostics that read a nuisance
    (``support()``, ``truncation_curve()``, ``learners()`` and ``nuisance_models()``) do
    not apply to it. Requested beside an arm target, the same mean is
    reported from a fit that does run the learners its other targets need.

    When some outcome is actually missing and ``missingness=`` is declared, the same
    target is ``E[m(A, W)]``, where ``m(A, W) = E(Y | Delta = 1, A, W)``. The
    complete-case mean is a different parameter. That form estimates the outcome
    regression and the response mechanism, and still estimates no treatment mechanism.
    It needs missingness at random given ``(A, W)`` and response positivity. See
    :doc:`observed-data extensions </technical-reference/point-treatment-tmle>` for the
    supported compositions. The in-sample estimator accepts a binary outcome or a bounded
    continuous outcome with declared ``q_bounds``. The cross-fitted estimator accepts a
    binary outcome and one package-generated unstratified V-fold partition with at least
    two folds. It uses one pooled fluctuation and evaluates the point and influence curve
    on all stacked held-out rows. One fold would be the in-sample estimator, so the
    cross-fitted estimator refuses it rather than report that estimate under the stacked
    contract and its second-moment covariance rule. The in-sample estimator is ordinary
    TMLE. The cross-fitted estimator is stacked CV-TMLE. Both are scalar estimators with
    binary treatment. A fit outside these two estimators raises ``CapabilityError``
    before any learner is fitted. A method declaration that is invalid on its own raises
    ``MethodConfigurationError`` when it is constructed. A sample without enough
    respondents or nonrespondents for cross-fitting raises ``DataError`` before any
    learner is fitted. The
    :doc:`scope and refusals </technical-reference/scope-and-refusals>` page lists each
    refusal, including joint targets, bootstrap inference, and linear or one-step
    targeting.

    Which of the two forms runs is settled by the data, not by the declaration. An
    observation indicator that is one on every row leaves nothing missing, so the fit
    takes the complete-outcome branch above and the narrow boundary does not apply to
    it. The two agree there: with no missing outcome the empirical mean *is*
    ``E[m(A, W)]``. That branch is not the stacked estimator, so it follows the ordinary
    cross-fitting rules rather than the contract above. Those rules include the outcome
    scale: a cross-fitted fit of a continuous outcome needs a declared ``q_bounds``, or
    ``cross_fit=False``.
    """

    name: str = field(default="ey_obs", init=False)
    definition: str = field(default="natural-course outcome mean, E[Y]", init=False)


@dataclass(frozen=True)
class PopulationAttributableRisk:
    """Request the natural-course risk minus a reference counterfactual risk.

    Parameters
    ----------
    reference : Any or None
        Treatment level representing removal of the exposure.
    """

    reference: Any = None
    name: str = field(default="par", init=False)
    definition: str = field(default="E[Y] - E[Y^reference]", init=False)


@dataclass(frozen=True)
class PopulationAttributableFraction:
    """Request the preventable fraction relative to the natural-course risk.

    Parameters
    ----------
    reference : Any or None
        Treatment level representing removal of the exposure.
    """

    reference: Any = None
    name: str = field(default="paf", init=False)
    definition: str = field(default="1 - E[Y^reference] / E[Y]", init=False)


@dataclass(frozen=True)
class RiskRatio:
    """Compare counterfactual risks on the ratio scale.

    Parameters
    ----------
    reference : Any or None
        Denominator treatment level. ``None`` uses the design default.

    See Also
    --------
    OddsRatio : The same comparison on the odds scale.
    ATE : The same comparison on the difference scale.
    cleverly.sensitivity.evalue.evalue : How much confounding would explain a ratio away.

    Examples
    --------
    >>> from cleverly import RiskRatio
    >>> estimand = RiskRatio(reference=0)
    >>> estimand.reference
    0
    """

    reference: Any = None
    name: str = field(default="rr", init=False)
    definition: str = field(default="counterfactual risk ratio", init=False)


@dataclass(frozen=True)
class OddsRatio:
    """Compare counterfactual odds for a binary outcome.

    Parameters
    ----------
    reference : Any or None
        Denominator treatment level. ``None`` uses the design default.
    """

    reference: Any = None
    name: str = field(default="or", init=False)
    definition: str = field(default="counterfactual odds ratio", init=False)


@dataclass(frozen=True)
class RegimeMean:
    """Request mean outcomes under declared treatment regimens.

    Parameters
    ----------
    regimens : Any
        Point-treatment interventions or longitudinal regimens.  On a point-treatment
        design, a sequence of treatment levels and regimes, such as ``(0, Static(1))``.
        ``CausalStudy.identify`` refuses a ``Shift`` or an ``Incremental`` here.
    reference : str or None
        Regimen label used as the reference for related contrasts.
    horizons : sequence of float or None
        Follow-up times to report for a longitudinal outcome: grid times on a binned
        design, any times within every arm's follow-up on ``TimeToEvent(grid="continuous")``.
    restricted_horizons : sequence of float, default=()
        Restriction times ``tau`` of a time to an event. Each adds every regimen's
        restricted mean survival time ``rmst_regimen[d @ t=.]`` and its restricted mean time
        lost to each cause ``rmtl_regimen[d, cause @ t=.]``. On a binned grid each
        ``tau`` is a grid time (a node index on the wide layout), the name carries its
        node index, and the fit reads it from the targeted risks at every grid time below
        it. A regimen name must differ from every stored comparison name, even
        when you ask for means alone. With ``TimeToEvent(grid="continuous")`` the
        continuous-time walk targets it, and
        the name carries ``tau`` itself.
    """

    regimens: Any
    reference: str | None = None
    horizons: Sequence[int] | None = None
    restricted_horizons: Sequence[float] = ()
    name: str = field(default="ey_regime", init=False)
    definition: str = field(default="mean outcome under each declared regime", init=False)

    def __post_init__(self) -> None:
        _refuse_short_request(self.regimens, type(self).__name__, "regimens", minimum=1)
        object.__setattr__(self, "restricted_horizons", _restricted_times(self.restricted_horizons))


@dataclass(frozen=True)
class RegimeContrast:
    """Compare each declared regimen against one reference regimen.

    Parameters
    ----------
    regimens : Any
        Point-treatment interventions or longitudinal regimens: at least two, since each is
        compared with a reference regimen.  On a point-treatment design, a sequence of
        treatment levels and regimes, such as ``(0, Static(1))``.
        ``CausalStudy.identify`` refuses a ``Shift`` or an ``Incremental`` here.
    reference : str or None
        Reference regimen label. ``None`` uses the first regimen.
    horizons : sequence of float or None
        Follow-up times to report for a longitudinal outcome: grid times on a binned
        design, any times within every arm's follow-up on ``TimeToEvent(grid="continuous")``.
    restricted_horizons : sequence of float, default=()
        Restriction times ``tau`` of a time to an event. Each adds the difference of
        each regimen's restricted mean survival time from the reference's,
        ``rmst_regimen[d vs ref @ t=.]``, and of its restricted mean time lost to each cause,
        ``rmtl_regimen[d vs ref, cause @ t=.]``. On a binned grid each ``tau`` is a
        grid time (a node index on the wide layout), the name carries its node index, and
        the fit reads it from the targeted risks at every grid time below it. The
        grid fit stores levels before selecting differences, so no regimen can
        have a comparison's name, such as ``always vs never`` when ``never`` is the
        reference and ``always`` is another regimen. With
        ``TimeToEvent(grid="continuous")`` the continuous-time walk targets it.

    See Also
    --------
    RegimeMean : The regimen means this contrast is taken between.
    ATE : The same comparison when treatment is given once.
    cleverly.LongitudinalTreatment : The design a regimen is declared against.

    Examples
    --------
    Two static longitudinal regimens, compared against never treating:

    >>> from cleverly import RegimeContrast
    >>> estimand = RegimeContrast(
    ...     regimens={"always": 1, "never": 0}, reference="never"
    ... )
    >>> estimand.reference
    'never'

    The difference in restricted mean survival time up to grid time 4, on a binned
    survival design:

    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly import CausalStudy, TimeToEvent
    >>> from cleverly.datasets import make_point_survival
    >>> frame, _ = make_point_survival(n=300, seed=4, n_times=4)
    >>> design = TimeToEvent(
    ...     time="time", event="event", treatment="A", baseline=("W1", "W2"),
    ...     grid=(1, 2, 3, 4),
    ... )
    >>> result = CausalStudy(frame, design=design).estimate(
    ...     RegimeContrast(
    ...         {"arm1": 1, "arm0": 0}, reference="arm0", restricted_horizons=(4,)
    ...     ),
    ...     outcome_learner=LinearRegression(),
    ...     pseudo_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(max_iter=1000),
    ...     cross_fit=False,
    ... )
    >>> result.rmst("arm1", 4, versus="arm0").name
    'rmst_regimen[arm1 vs arm0 @ t=4]'
    """

    regimens: Any
    reference: str | None = None
    horizons: Sequence[int] | None = None
    restricted_horizons: Sequence[float] = ()
    name: str = field(default="ate_regime", init=False)
    definition: str = field(default="contrast of each regime against the reference", init=False)

    def __post_init__(self) -> None:
        _refuse_short_request(
            self.regimens, type(self).__name__, "regimens", minimum=2, mean="RegimeMean"
        )
        object.__setattr__(self, "restricted_horizons", _restricted_times(self.restricted_horizons))


def _check_learned_rule_level(owner: str, level: Any) -> None:
    """Refuse a held level of the intermediate that cannot be one value of a column.

    Which values the column takes is known only once the data is read, so identification
    maps the level onto its code and refuses a value the column does not take
    (:meth:`cleverly.data.causal_data.CausalData.intermediate_code`).
    """
    if level is not None and (isinstance(level, (list, tuple, set, dict)) or np.ndim(level) > 0):
        raise DataError(
            f"{owner}(intermediate=...) holds a binary intermediate at one of its two values, "
            f"or takes None for a design without one; got {level!r}"
        )


@dataclass(frozen=True)
class LearnedRuleValue:
    """Request the value of the treatment rules learned inside each training fold.

    The target is data-adaptive.  It is a weighted average over the outer folds of the
    value of the rule learned on each fold's training rows, so it depends on the realized
    split and on the fitted rules.  It is not the value of one rule fitted on all rows, and
    it is not the value of the optimal rule.  Van der Laan and Luedtke (2015), Section 7 and
    Appendix B, define it and its cross-validated TMLE.  The interval can under-cover when
    the effect is zero or near zero for a share of units, where no limiting rule exists, and
    no number of the fit shows it.  So every fit reads experimental.

    A cross-fitted fit needs at least five folds.  Without cross-fitting the target is the value
    of the one rule learned on all rows.  The fold-evaluated report,
    ``CrossFitting(fold_evaluation=True)``, weights each fold by ``1/V``.  The default
    ``CrossFitting()`` gives the stacked report, which weights each fold by its share of
    the rows (of the weight mass under weights).  "The label of a learned rule's value" in
    ``docs/technical-reference/point-treatment-tmle.md`` gives the measured coverage.

    With ``intermediate=z`` on a design that declares ``PointTreatment(intermediate=...)``,
    the binary intermediate is held at ``z``: each fold learns the best treatment given
    ``Z = z`` from the outcome regression at ``(a, z)``, and the target is the value of those
    rules with ``Z`` set to ``z``.  The plug-in rule only; a rule learner refuses.

    Parameters
    ----------
    rule : LearnedRule
        The rule class, and the label the reported parameter carries.
    intermediate : Any
        The value of the declared binary intermediate's column at which it is held: ``0``
        or ``1`` on a 0/1 column, the value itself on any other coding. Required on a design
        with an intermediate and refused on one without.

    See Also
    --------
    cleverly.interventions.LearnedRule : The rule this estimand holds.
    OptimalRuleValue : The value of the optimal rule, read from the same fit under further
        conditions.
    RegimeMean : The value of a known rule, fixed before the fit.
    cleverly.CrossFitting : The cross-fitting that chooses the fold-evaluated or stacked report.

    Examples
    --------
    >>> from cleverly import LearnedRuleValue
    >>> estimand = LearnedRuleValue()
    >>> estimand.name, estimand.rule.name
    ('ey_learned_rule', 'learned rule')
    """

    rule: LearnedRule = field(default_factory=LearnedRule)
    intermediate: Any = None
    name: str = field(default="ey_learned_rule", init=False)
    definition: str = field(
        default=(
            "weighted average over the outer folds of the value of the rule learned on each "
            "fold's training rows"
        ),
        init=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.rule, LearnedRule):
            raise DataError(
                "LearnedRuleValue(rule=...) takes a cleverly.interventions.LearnedRule, not "
                f"{self.rule!r}"
            )
        _check_learned_rule_level("LearnedRuleValue", self.intermediate)
        if self.intermediate is not None:
            object.__setattr__(
                self,
                "definition",
                f"{self.definition}, with the intermediate held at "
                f"{_level_text(self.intermediate)}",
            )


@dataclass(frozen=True)
class OptimalRuleValue:
    """Request the value of the optimal treatment rule, estimated from rules learned in folds.

    The target is a fixed parameter: the mean outcome :math:`\\Psi_{d_0}(P_0)` had every
    unit received the arm with the best mean outcome given its covariates,
    :math:`d_0(w) = \\arg\\max_a \\bar Q_0(a, w)`.  The estimator is the TMLE
    of :class:`LearnedRuleValue`, so on the same data and settings the point and the interval
    are that fit's, reported under ``ey_optimal_rule``.  Van der Laan and Luedtke (2015),
    Section 7.2, give the conditions under which it estimates the optimal value: the fold
    rules converge to :math:`d_0`, the effect is zero for almost no unit (a non-exceptional
    law), and the rules approach :math:`d_0` fast enough that the regret is
    :math:`o_P(n^{-1/2})`.  Over more than two arms the package reads the second condition as
    the best arm tying with another for almost no unit, its own step.  At an exceptional law
    nothing is guaranteed, and the interval can under-cover.

    The fit runs under either report and in sample (``CrossFitting(enabled=False)``, whose
    interval needs the Donsker condition C5a of van der Laan and Luedtke 2015, Theorem 5).
    With ``weights=`` on the design the target is the optimal value of the population the
    weights describe, whose optimal rule can differ from the unweighted one; with ``strata=``
    each stratum reports its own optimal value beside the marginal one; with
    ``intermediate=z`` the target is the value of the best treatment with the intermediate
    held at ``z``.  Under weights known treatment probabilities (``treatment_probabilities=``)
    must be the weighted population's own, which no check reads.

    Every fit reads experimental.  On two arms a cross-fitted fit adds an estimate of the regret
    to the end of the interval that faces the optimal value
    (:class:`~cleverly.inference.RegretAllowance`).  Where effects are small the interval can
    still miss more often than its level allows, and no number of the fit shows it.

    Parameters
    ----------
    rule : LearnedRule
        The rule class whose fold rules estimate the optimal rule, and the label the
        reported parameter carries.
    intermediate : Any
        The value of the declared binary intermediate's column at which it is held (``0`` or
        ``1`` on a 0/1 column, the value itself on any other coding): the
        target is :math:`E_0\\bar Q_0(d^z_0(W), z, W)` with
        :math:`d^z_0(w) = \\arg\\max_a \\bar Q_0(a, z, w)`.  Required on a design with an
        intermediate and refused on one without.

    See Also
    --------
    LearnedRuleValue : The value of the learned rules themselves, a data-adaptive target.
    cleverly.interventions.LearnedRule : The rule this estimand holds.

    Examples
    --------
    >>> from cleverly import OptimalRuleValue
    >>> estimand = OptimalRuleValue()
    >>> estimand.name, estimand.rule.name
    ('ey_optimal_rule', 'learned rule')
    """

    rule: LearnedRule = field(default_factory=LearnedRule)
    intermediate: Any = None
    name: str = field(default="ey_optimal_rule", init=False)
    definition: str = field(
        default=(
            "value of the optimal rule, which gives each unit the arm with the best mean "
            "outcome given its covariates"
        ),
        init=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.rule, LearnedRule):
            raise DataError(
                "OptimalRuleValue(rule=...) takes a cleverly.interventions.LearnedRule, not "
                f"{self.rule!r}"
            )
        _check_learned_rule_level("OptimalRuleValue", self.intermediate)
        if self.intermediate is not None:
            object.__setattr__(
                self,
                "definition",
                f"{self.definition}, with the intermediate held at "
                f"{_level_text(self.intermediate)}",
            )


def _check_against(owner: str, against: Any) -> None:
    """Refuse an empty ``against`` and a second learned rule in it (R-d2, R-d5).

    A mapping, an iterator or one bare item is refused where the estimand is identified,
    with the message every point set of interventions gets.
    """
    if isinstance(against, (Mapping, Iterator, str, bytes)) or not isinstance(against, Iterable):
        return
    items = list(against)
    if not items:
        raise DataError(
            f"{owner}(against=...) needs at least one comparator: a treatment level, a known "
            "regime or NaturalCourse(). For the value of the learned rule alone, request "
            "LearnedRuleValue()."
        )
    for position, item in enumerate(items, start=1):
        if isinstance(item, LearnedRule):
            raise CapabilityError(
                f"{owner}.against holds a second learned rule, item {position}. A learned-rule "
                "fit holds one learned column on its folds, so it cannot report a contrast of "
                "two learned rules (X11 (c3) in docs/roadmap.md).",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative=(
                    "Fit LearnedRuleValue(rule=...) for each rule. Their intervals do not hold "
                    "jointly."
                ),
                roadmap="X11",
            )


@dataclass(frozen=True)
class LearnedRuleContrast:
    """Compare the rules learned inside each training fold with known regimes or current practice.

    The question is "how much better does the learned rule do than a fixed plan, or than
    what is done now?".  The fit learns a rule in each training fold, as
    :class:`LearnedRuleValue` does, and reports its value ``ey_learned_rule``, each
    comparator's value and each contrast ``ate_learned_rule[<rule> vs <comparator>]``, the
    rule minus the comparator.  The learned value is data-adaptive: a weighted average over
    the outer folds of the value of each fold's rule, ``1/V`` per fold under the
    fold-evaluated report and the fold's share of the rows under the default stacked one.
    The interval can under-cover when the effect is zero or near zero for a share of units.

    A comparator is a treatment level (read as ``Static``), a ``Static``, a known ``Rule``,
    a ``Stochastic`` or a user-written known regime, each reported as
    ``ey_known_regime[<name>]``, or :class:`~cleverly.interventions.NaturalCourse`, the
    observed course, reported as ``ey_natural_course[<name>]``.  Every comparator is fitted
    on the learned rule's folds, and each contrast's interval comes from the difference of
    the two influence curves, so it accounts for their correlation.

    The contrast with a known regime has the conditions of the learned-rule value and of
    the regime.  The contrast with the natural course is exact when the outcome regression
    is consistent or the treatment mechanism is declared; with a misspecified outcome
    regression and a fitted treatment mechanism no result says its variance is
    conservative.  The learned rule's value and the contrast read
    experimental, for the reason :class:`LearnedRuleValue` gives.  The comparator's own value
    reads experimental because no registered row covers a fit with a learned rule.  Request the
    comparator in a fit of its own to read its label there.  The "Learned rules" section of
    ``docs/technical-reference/point-treatment-tmle.md`` says which compositions a study
    measured.

    Parameters
    ----------
    against : sequence
        The comparators, at least one, as a tuple such as ``(0, NaturalCourse())``.
    rule : LearnedRule
        The rule class, and the label the reported parameters carry.
    intermediate : Any
        The value of the declared binary intermediate's column at which it is held in the
        rule's value and in every known regime (``0`` or ``1`` on a 0/1 column).  The natural
        course refuses it.

    See Also
    --------
    LearnedRuleValue : The value of the learned rules alone.
    OptimalRuleContrast : The value of the optimal rule against the same comparators.
    RegimeContrast : The contrast of two known regimes, with no learned rule.
    cleverly.interventions.NaturalCourse : The observed course as a comparator.

    Examples
    --------
    >>> from cleverly import LearnedRuleContrast
    >>> from cleverly.interventions import NaturalCourse
    >>> estimand = LearnedRuleContrast(against=(0, NaturalCourse()))
    >>> estimand.name, estimand.rule.name
    ('ate_learned_rule', 'learned rule')
    """

    against: Any
    rule: LearnedRule = field(default_factory=LearnedRule)
    intermediate: Any = None
    name: str = field(default="ate_learned_rule", init=False)
    definition: str = field(
        default=(
            "value of the rules learned inside each training fold minus the value of each "
            "comparator, on the same folds"
        ),
        init=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.rule, LearnedRule):
            raise DataError(
                "LearnedRuleContrast(rule=...) takes a cleverly.interventions.LearnedRule, not "
                f"{self.rule!r}"
            )
        _check_learned_rule_level("LearnedRuleContrast", self.intermediate)
        _check_against("LearnedRuleContrast", self.against)
        if self.intermediate is not None:
            object.__setattr__(
                self,
                "definition",
                f"{self.definition}, with the intermediate held at "
                f"{_level_text(self.intermediate)}",
            )


@dataclass(frozen=True)
class OptimalRuleContrast:
    """Compare the value of the optimal rule with known regimes or current practice.

    The target is the fixed parameter :math:`\\Psi_{d_0}(P_0)` of :class:`OptimalRuleValue`
    minus the value of each comparator.  The estimator is the fit of
    :class:`LearnedRuleContrast` on the same data and settings, so the points and intervals
    are that fit's, reported as ``ey_optimal_rule``, each comparator's value and
    ``ate_optimal_rule[<rule> vs <comparator>]``.  It estimates the optimal contrast under
    :class:`OptimalRuleValue`'s conditions: the fold rules converge to the optimal rule fast
    enough, on a law where the effect is zero for almost no unit.  The known regime's value
    and the natural course carry no regret.

    The fold-evaluated fit beside a ``Static`` level, with known treatment probabilities,
    reads supported; every other composition, a random plan or the natural course among
    them, reads experimental.

    Parameters
    ----------
    against : sequence
        The comparators, at least one, as for :class:`LearnedRuleContrast`.
    rule : LearnedRule
        The rule class whose fold rules estimate the optimal rule, and the label the
        reported parameters carry.
    intermediate : Any
        The value of the declared binary intermediate's column at which it is held (``0`` or
        ``1`` on a 0/1 column).  The natural course refuses it.

    See Also
    --------
    OptimalRuleValue : The value of the optimal rule alone.
    LearnedRuleContrast : The contrast of the learned rules, a data-adaptive target.

    Examples
    --------
    >>> from cleverly import OptimalRuleContrast
    >>> estimand = OptimalRuleContrast(against=(0,))
    >>> estimand.name, estimand.rule.name
    ('ate_optimal_rule', 'learned rule')
    """

    against: Any
    rule: LearnedRule = field(default_factory=LearnedRule)
    intermediate: Any = None
    name: str = field(default="ate_optimal_rule", init=False)
    definition: str = field(
        default="value of the optimal rule minus the value of each comparator",
        init=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.rule, LearnedRule):
            raise DataError(
                "OptimalRuleContrast(rule=...) takes a cleverly.interventions.LearnedRule, not "
                f"{self.rule!r}"
            )
        _check_learned_rule_level("OptimalRuleContrast", self.intermediate)
        _check_against("OptimalRuleContrast", self.against)
        if self.intermediate is not None:
            object.__setattr__(
                self,
                "definition",
                f"{self.definition}, with the intermediate held at "
                f"{_level_text(self.intermediate)}",
            )


@dataclass(frozen=True)
class ConditionalContrast:
    """Ask how the effect of the treatment changes with the modifiers ``V``.

    On the difference scale the question is the conditional average treatment effect
    (CATE), :math:`E[Y^t - Y^r \\mid V]`.  On the log-ratio scale it is the log
    conditional risk ratio, :math:`\\log(E[Y^t \\mid V] / E[Y^r \\mid V])`.  Every modifier
    must be an adjustment column.

    With ``model=`` the target is the projection of that contrast onto the declared basis
    :math:`\\varphi(V)`: on the difference scale the best linear approximation
    :math:`\\varphi(V)^\\top\\beta` in mean square, and on the log-ratio scale the
    minimiser of the log-ratio risk over the same span.  ``method="tmle"`` estimates
    :math:`\\beta` with Wald intervals, a joint covariance and a test of the non-constant
    terms.  When the contrast is not in the span of the basis the coefficients describe
    the best approximation, not the contrast itself.  With ``model=None`` the target is the
    conditional contrast as a function, which has no interval and no TMLE fit yet.

    Parameters
    ----------
    modifiers : cleverly.bases.Modifiers
        The modifier columns, with each continuous modifier's domain and each categorical
        one's levels.
    scale : {"difference", "log_ratio"}
        The scale of the contrast.  The log ratio needs a binary outcome or a
        nonnegative one declared on ``q_bounds=(0, upper)``.
    model : basis, cleverly.bases.Sieve or None
        The working model: a basis from :mod:`cleverly.bases`, or a sieve with a declared
        size.  ``None`` asks for the conditional contrast itself.
    treatment : Any
        The treated arm ``t`` of a treatment with more than two levels.  A binary
        treatment contrasts its second level with its first.
    reference : Any
        The reference arm ``r`` of a treatment with more than two levels.

    See Also
    --------
    cleverly.bases.Modifiers : The modifier schema.
    cleverly.bases.Linear : The basis that needs no domain.
    ATE : The marginal effect, which a constant basis reproduces.
    cleverly.estimators.TMLEResult.heterogeneity_test : The test of the non-constant terms.

    Examples
    --------
    >>> from cleverly import ConditionalContrast
    >>> from cleverly.bases import Linear, Modifiers
    >>> estimand = ConditionalContrast(Modifiers(["W1"]), model=Linear(["W1"]))
    >>> estimand.name, estimand.model.terms
    ('cate', ('(intercept)', 'W1'))
    """

    modifiers: Modifiers
    scale: Literal["difference", "log_ratio"] = "difference"
    model: Any = None
    treatment: Any = None
    reference: Any = None
    name: str = field(default="cate", init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.modifiers, Modifiers):
            raise DataError(
                "ConditionalContrast(modifiers=...) takes a cleverly.bases.Modifiers, not "
                f"{self.modifiers!r}"
            )
        if self.scale not in ("difference", "log_ratio"):
            raise DataError(f"scale must be 'difference' or 'log_ratio'; got {self.scale!r}")
        if (self.treatment is None) != (self.reference is None):
            raise DataError(
                "ConditionalContrast declares its pair with both treatment= and reference=, "
                "or with neither for a binary treatment"
            )
        if self.model is not None and not isinstance(self.model, Sieve):
            # Resolves the basis against the schema, so a basis read off the sample is
            # refused here (R3), before any study is built.
            object.__setattr__(
                self, "model", EffectModification(self.model, self.modifiers, self.scale).basis
            )
        object.__setattr__(self, "name", "cate" if self.scale == "difference" else "log_crr")

    @property
    def definition(self) -> str:
        """Return the contrast in words."""
        contrast = (
            "conditional average treatment effect"
            if self.scale == "difference"
            else "log conditional risk ratio"
        )
        given = ", ".join(self.modifiers.columns)
        if self.model is None:
            return f"{contrast} given {given}"
        return f"projection of the {contrast} given {given} onto a declared basis"


#: The typed estimands whose fit learns a rule inside each training fold.
LEARNED_RULE_ESTIMANDS: tuple[
    type[LearnedRuleValue],
    type[OptimalRuleValue],
    type[LearnedRuleContrast],
    type[OptimalRuleContrast],
] = (
    LearnedRuleValue,
    OptimalRuleValue,
    LearnedRuleContrast,
    OptimalRuleContrast,
)

#: The learned-rule estimands that compare the rule with comparators (``against=``).
LEARNED_RULE_CONTRASTS: tuple[type[LearnedRuleContrast], type[OptimalRuleContrast]] = (
    LearnedRuleContrast,
    OptimalRuleContrast,
)

#: The learned-rule estimands that target the value of the optimal rule.
OPTIMAL_RULE_ESTIMANDS: tuple[type[OptimalRuleValue], type[OptimalRuleContrast]] = (
    OptimalRuleValue,
    OptimalRuleContrast,
)


@dataclass(frozen=True)
class ModifiedTreatmentPolicy:
    """Request mean outcomes under modified treatment policies.

    Parameters
    ----------
    policies : sequence of Policy
        Named policies to evaluate, at least one, with distinct names: ``Shift``, ``Scale``,
        ``Piecewise`` or ``ModifiedPolicy``.  A ``RiskRatioTilt`` reports its own estimand,
        ``ey_rr_tilt``, which has no typed request; this class refuses it.
    reference : str or None
        Policy label retained as the comparison reference.

    See Also
    --------
    ModifiedTreatmentPolicyEffect : The contrast between these means.
    cleverly.interventions.Shift : The additive dose shift, the simplest policy.
    cleverly.interventions.check_policy_support : Whether the shifted dose is supported.

    Examples
    --------
    Raise every dose by one unit without imposing a cap:

    >>> from cleverly import ModifiedTreatmentPolicy
    >>> from cleverly.interventions import Shift
    >>> estimand = ModifiedTreatmentPolicy(policies=[Shift(delta=1.0, cap=None, name="up1")])
    >>> estimand.policies[0].cap is None
    True
    """

    policies: Sequence[Policy]
    reference: str | None = None
    name: str = field(default="ey_policy", init=False)
    definition: str = field(default="mean outcome under each modified treatment policy", init=False)

    def __post_init__(self) -> None:
        _refuse_short_request(self.policies, type(self).__name__, "policies", minimum=1)
        _refuse_typed_tilts(self.policies, type(self).__name__)
        _refuse_repeated_names(self.policies, type(self).__name__)


@dataclass(frozen=True)
class ModifiedTreatmentPolicyEffect:
    """Compare modified treatment policies.

    Parameters
    ----------
    policies : sequence of Policy
        Named policies to compare: at least two, with distinct names, since each policy is
        compared with a reference policy.  A ``RiskRatioTilt`` is refused, as in
        :class:`ModifiedTreatmentPolicy`.
    reference : str or None
        Reference policy label. ``None`` uses the first policy.
    """

    policies: Sequence[Policy]
    reference: str | None = None
    name: str = field(default="ate_policy", init=False)
    definition: str = field(default="contrast of modified treatment policies", init=False)

    def __post_init__(self) -> None:
        _refuse_short_request(
            self.policies,
            type(self).__name__,
            "policies",
            minimum=2,
            mean="ModifiedTreatmentPolicy",
            natural="Shift(0.0, cap=None), the natural course",
        )
        _refuse_typed_tilts(self.policies, type(self).__name__)
        _refuse_repeated_names(self.policies, type(self).__name__)


def _refuse_short_request(
    items: Any,
    holder: str,
    field_name: str,
    *,
    minimum: int,
    mean: str | None = None,
    natural: str | None = None,
) -> None:
    """Refuse a request that names fewer items than it can estimate, before any data are read.

    A mean needs one item. A contrast against a reference needs two: with one there is nothing
    to compare, and the fit would run every nuisance model to return no estimate (X156-F1,
    X157-F1). An argument that is not a sized collection, such as a longitudinal plan object,
    is left to the fit's own checks.
    """
    if isinstance(items, (str, bytes)) or not isinstance(items, Sized):
        return
    try:
        count = len(items)
    except TypeError:  # a 0-d array is Sized but has no length; the fit's checks handle it
        return
    if count >= minimum:
        return
    if minimum == 1:
        raise CapabilityError(
            f"{holder}({field_name}=...) is empty, so there is no mean to estimate.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative=f"Declare at least one item in {field_name}=.",
        )
    fixes = [f"add the comparison to {field_name}= (the first item is the reference by default)"]
    if natural is not None:
        fixes[0] = f"add the comparison to {field_name}=, such as {natural}"
    if mean is not None:
        fixes.append(f"request {mean} for the mean under each item alone")
    raise CapabilityError(
        f"{holder} compares each item of {field_name}= with a reference item, so it needs at "
        f"least two; got {count}.",
        reason=RefusalReason.INVALID_DECLARATION,
        alternative=(lambda text: text[0].upper() + text[1:] + ".")("; or ".join(fixes)),
    )


def _refuse_repeated_names(policies: Sequence[Any], holder: str) -> None:
    """Refuse two policies with one name: each estimate is labelled by its policy's name.

    A default name reads only the shift or factor, so ``Shift(0.5, cap=None)`` and
    ``Shift(0.5, cap=1.5)`` share ``+0.5`` (X156-F3).
    """
    names = [str(getattr(policy, "name", "")) for policy in policies]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise DataError(
            f"{holder}: policy names must be distinct, and {repeated} is used more than once. "
            "A default name reads only the shift or the factor, not the cap; pass name= to "
            "each policy that shares one, such as Shift(0.5, cap=1.5, name='+0.5 capped')."
        )


def _refuse_typed_tilts(policies: Sequence[Any], holder: str) -> None:
    """Refuse a risk-ratio tilt in a typed policy request, which reports ``ey_policy``."""
    from .interventions import RiskRatioTilt

    tilts = [getattr(item, "name", "") for item in policies if isinstance(item, RiskRatioTilt)]
    if tilts:
        raise CapabilityError(
            f"{holder} holds the risk-ratio tilt(s) {tilts}. A tilt reports its own estimands, "
            "ey_rr_tilt and ate_rr_tilt, and no typed study request reports them.",
            reason=RefusalReason.API_REDIRECTION,
            alternative=(
                "Fit TMLE(policies=[RiskRatioTilt(1.0), RiskRatioTilt(delta)]) directly and "
                "read estimates['ey_rr_tilt[...]']."
            ),
        )


@dataclass(frozen=True)
class IncrementalMean:
    """Request means under incremental propensity-score interventions.

    Parameters
    ----------
    interventions : sequence of Incremental
        Odds multipliers to evaluate.
    reference : str or None
        Intervention label retained as the comparison reference.
    horizons : sequence of int or None
        Follow-up times to report for a longitudinal outcome.  On a repeated outcome, each
        horizon is the end-of-study fit of the panel truncated after it.  A
        point-treatment design refuses it.
    """

    interventions: Sequence[Incremental]
    reference: str | None = None
    horizons: Sequence[int] | None = None
    name: str = field(default="ey_ipsi", init=False)
    definition: str = field(
        default="mean under each incremental propensity intervention", init=False
    )

    def __post_init__(self) -> None:
        _refuse_short_request(self.interventions, type(self).__name__, "interventions", minimum=1)


@dataclass(frozen=True)
class IncrementalEffect:
    """Compare incremental propensity-score interventions.

    Parameters
    ----------
    interventions : sequence of Incremental
        Odds multipliers to compare: at least two, since each is compared with a reference
        multiplier. ``Incremental(1.0)`` is the natural course.
    reference : str or None
        Reference intervention label. ``None`` uses the first intervention.
    horizons : sequence of int or None
        Follow-up times to report for a longitudinal outcome, as for
        :class:`IncrementalMean`.

    See Also
    --------
    IncrementalMean : The intervention means this contrast is taken between.
    cleverly.interventions.Incremental : The odds multiplier an intervention applies.
    ATE : The same comparison for a treatment set to a fixed level.

    Examples
    --------
    Double the odds of treatment, and compare that against halving them:

    >>> from cleverly import IncrementalEffect
    >>> from cleverly.interventions import Incremental
    >>> estimand = IncrementalEffect(
    ...     interventions=[
    ...         Incremental(delta=0.5, name="halved"),
    ...         Incremental(delta=2.0, name="doubled"),
    ...     ],
    ...     reference="halved",
    ... )
    >>> estimand.reference
    'halved'
    """

    interventions: Sequence[Incremental]
    reference: str | None = None
    horizons: Sequence[int] | None = None
    name: str = field(default="ate_ipsi", init=False)
    definition: str = field(default="contrast of incremental propensity interventions", init=False)

    def __post_init__(self) -> None:
        _refuse_short_request(
            self.interventions,
            type(self).__name__,
            "interventions",
            minimum=2,
            mean="IncrementalMean",
            natural="Incremental(1.0), the natural course",
        )


@dataclass(frozen=True)
class MSMProjection:
    """Project counterfactual means onto a marginal structural model.

    Parameters
    ----------
    model : MSM
        Working model that defines the projection terms and weights.
    regimens : Any or None
        Longitudinal regimen cells. Leave unset for a point-treatment projection.
    horizons : sequence of int or None
        Follow-up times included in a longitudinal projection.
    """

    model: MSM
    regimens: Any = None
    horizons: Sequence[int] | None = None
    name: str = field(default="msm", init=False)
    definition: str = field(
        default="projection of counterfactual means onto a working model", init=False
    )


@dataclass(frozen=True)
class DoseResponseCurve:
    """Ask for the dose-response curve of a continuous dose, smoothed at declared bandwidths.

    Each (bandwidth, dose) pair of the declaration is the mean counterfactual outcome averaged
    over doses near the declared dose with the declared kernel weight, not the curve at that
    dose. Declare the doses, the bandwidths, the dose range and the kernel before reading the
    data.

    Parameters
    ----------
    curve : DoseResponse
        The declaration: doses, bandwidths, dose range and kernel.

    See Also
    --------
    cleverly.dose_response.DoseResponse : The declaration this estimand wraps.
    cleverly.estimators.DoseResponseTMLE : The estimator the study route fits.
    MSMProjection : A working-model summary of the curve over a dose grid.

    Examples
    --------
    >>> from cleverly import DoseResponseCurve
    >>> from cleverly.dose_response import DoseResponse
    >>> estimand = DoseResponseCurve(
    ...     DoseResponse(doses=(1.0, 2.0), bandwidths=(0.5,), support=(0.0, 3.0))
    ... )
    >>> estimand.definition
    'kernel-smoothed dose-response curve at 2 doses and 1 bandwidth on [0, 3]'
    """

    curve: DoseResponse
    name: str = field(default="dose_response", init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.curve, DoseResponse):
            raise DataError(
                "DoseResponseCurve(curve=...) takes a cleverly.dose_response.DoseResponse, "
                f"not {self.curve!r}"
            )

    @property
    def definition(self) -> str:
        """Return the curve's definition."""
        doses = len(self.curve.doses)
        widths = len(self.curve.bandwidths)
        low, high = self.curve.support
        return (
            f"kernel-smoothed dose-response curve at {doses} dose{'s' if doses != 1 else ''} "
            f"and {widths} bandwidth{'s' if widths != 1 else ''} on [{low:g}, {high:g}]"
        )


def _check_mediation_scale(owner: str, scale: str, treated: Any, control: Any) -> None:
    if scale not in ("difference", "ratio"):
        raise DataError(
            f"{owner}(scale=) is 'difference' or 'ratio'; got {scale!r}",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    if treated == control:
        raise DataError(
            f"{owner}(treated=, control=) name two different treatment levels",
            reason=RefusalReason.INVALID_DECLARATION,
        )


@dataclass(frozen=True)
class InterventionalMediation:
    """Ask for the interventional direct and indirect effects of a discrete treatment.

    The effects of Díaz, Hejazi, Rudolph and van der Laan (2021), from the building blocks
    ``theta(a', a*)``: the mean outcome with treatment at ``a'`` and the mediators drawn from
    their law under ``a*`` given the covariates.  ``ide = theta(1, 0) - theta(0, 0)``,
    ``iie = theta(1, 1) - theta(1, 0)``, and ``ite`` is their sum.

    Parameters
    ----------
    treated : Any
        The treated level ``a'``.
    control : Any
        The control level ``a*``.
    scale : {"difference", "ratio"}
        The effect scale.  ``"ratio"`` reports ``ide_rr``, ``iie_rr`` and ``ite_rr`` and
        needs a binary outcome.

    See Also
    --------
    NaturalMediation : The natural effects, identified only without a confounder.
    MediatedTreatment : The design these effects are identified on.

    Examples
    --------
    >>> from cleverly import InterventionalMediation
    >>> InterventionalMediation().definition
    'interventional direct and indirect effects of 1 against 0'
    """

    treated: Any = 1
    control: Any = 0
    scale: Literal["difference", "ratio"] = "difference"
    name: str = field(default="interventional_mediation", init=False)

    def __post_init__(self) -> None:
        _check_mediation_scale(type(self).__name__, self.scale, self.treated, self.control)

    @property
    def definition(self) -> str:
        """Return the effects' definition."""
        return (
            f"interventional direct and indirect effects of {self.treated} against {self.control}"
        )


@dataclass(frozen=True)
class NaturalMediation:
    """Ask for the natural direct and indirect effects of a discrete treatment.

    Without a treatment-affected mediator-outcome confounder, the natural effects are
    identified by the same building blocks as the interventional ones and are reported as
    ``nde``, ``nie`` and ``nte``.  They also need the cross-world independence of the
    potential outcomes and mediators, which no experiment can check.

    Parameters
    ----------
    treated : Any
        The treated level.
    control : Any
        The control level.
    scale : {"difference", "ratio"}
        The effect scale; ``"ratio"`` needs a binary outcome.

    See Also
    --------
    InterventionalMediation : The effects identified with a confounder too.
    MediatedTreatment : The design these effects are identified on.

    Examples
    --------
    >>> from cleverly import NaturalMediation
    >>> NaturalMediation(scale="ratio").definition
    'natural direct and indirect effects of 1 against 0, as ratios'
    """

    treated: Any = 1
    control: Any = 0
    scale: Literal["difference", "ratio"] = "difference"
    name: str = field(default="natural_mediation", init=False)

    def __post_init__(self) -> None:
        _check_mediation_scale(type(self).__name__, self.scale, self.treated, self.control)

    @property
    def definition(self) -> str:
        """Return the effects' definition."""
        tail = ", as ratios" if self.scale == "ratio" else ""
        return f"natural direct and indirect effects of {self.treated} against {self.control}{tail}"


@dataclass(frozen=True)
class IncrementalMediation:
    """Ask for the incremental direct and indirect effects of a binary treatment.

    The effects of Hejazi, Rudolph, van der Laan and Díaz (2023) under incremental
    propensity score interventions, which multiply the odds of treatment by ``delta``.  The
    building blocks are ``theta_{1,0}``, the mean outcome under the natural course;
    ``theta_{1,delta}``, the mean with treatment drawn from the shifted propensity and the
    confounder and mediators following it; and ``theta_{2,delta}``, the same with the
    mediators drawn from their natural law.  For each intervention ``L``, ``de_ipsi[L] =
    theta_{2,delta} - theta_{1,0}``, ``ie_ipsi[L] = theta_{1,delta} - theta_{2,delta}`` and
    ``te_ipsi[L]`` is their sum: intervention minus natural, the negative of the paper's
    ``psi_D`` and ``psi_I``.

    Parameters
    ----------
    interventions : sequence of Incremental
        The odds multipliers, each with its own name.

    See Also
    --------
    InterventionalMediation : The effects of two fixed treatment levels.
    MediatedTreatment : The design these effects are identified on.

    Examples
    --------
    >>> from cleverly import IncrementalMediation
    >>> from cleverly.interventions import Incremental
    >>> IncrementalMediation([Incremental(2.0)]).definition
    'incremental direct and indirect effects of odds x2'
    """

    interventions: Sequence[Incremental]
    name: str = field(default="incremental_mediation", init=False)

    def __post_init__(self) -> None:
        holder = "IncrementalMediation.interventions"
        items = self.interventions
        if isinstance(items, (Mapping, Iterator, str, bytes)) or not isinstance(items, Iterable):
            raise DataError(
                f"{holder} must be a sequence of Incremental, such as a tuple; it received "
                f"{type(items).__name__}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        items = tuple(items)
        if not items or not all(isinstance(item, Incremental) for item in items):
            raise DataError(
                f"{holder} needs at least one Incremental, and only Incremental",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        names = [item.name for item in items]
        if len(set(names)) != len(names):
            raise DataError(
                f"{holder} names an intervention twice ({names}); give each Incremental its "
                "own name=",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        object.__setattr__(self, "interventions", items)

    @property
    def definition(self) -> str:
        """Return the effects' definition."""
        names = ", ".join(item.name for item in self.interventions)
        return f"incremental direct and indirect effects of {names}"


#: The mediation estimands, which only :class:`MediatedTreatment` identifies.
MEDIATION_ESTIMANDS = (InterventionalMediation, NaturalMediation, IncrementalMediation)


@dataclass(frozen=True)
class ControlledDirectEffect:
    """Compare treatments while fixing a binary intermediate variable.

    Parameters
    ----------
    intermediate : Any
        The level at which the binary intermediate is held, as a value of its column: ``0``
        or ``1`` on a 0/1 column, and the value itself on any other two-level column, such as
        ``2`` on a 1/2 column or ``"yes"`` on a ``"no"``/``"yes"`` column. A value the column
        does not take raises ``DataError`` when the effect is identified.
    contrast : ATE, ATT, ATC, RiskRatio, OddsRatio, or ConditionalContrast
        Arm contrast evaluated at the fixed intermediate level.  A
        :class:`ConditionalContrast` with ``model=`` declared is the projection of the
        controlled direct effect given its modifiers onto that model.

    See Also
    --------
    ATE : The same contrast with nothing held fixed.
    cleverly.PointTreatment : Where the ``intermediate`` column is declared.
    cleverly.datasets.make_cde : A process with a known controlled direct effect.

    Examples
    --------
    >>> from cleverly import ATE, ControlledDirectEffect
    >>> estimand = ControlledDirectEffect(intermediate=0.0, contrast=ATE())
    >>> estimand.intermediate
    0.0
    """

    intermediate: Any
    contrast: ATE | ATT | ATC | RiskRatio | OddsRatio | ConditionalContrast = field(
        default_factory=ATE
    )
    name: str = field(default="controlled_direct_effect", init=False)

    def __post_init__(self) -> None:
        # Identification reads ``self.contrast.name`` before anything else, so a string here
        # would surface as ``AttributeError: 'str' object has no attribute 'name'`` from deep
        # inside the provider rather than as a refusal naming what to pass instead.
        if not isinstance(
            self.contrast, (ATE, ATT, ATC, RiskRatio, OddsRatio, ConditionalContrast)
        ):
            raise DataError(
                "ControlledDirectEffect(contrast=...) takes a typed arm contrast: "
                "ATE(), ATT(), ATC(), RiskRatio(), OddsRatio(), or ConditionalContrast(...), "
                f"not {self.contrast!r}"
            )

    @property
    def definition(self) -> str:
        """Return the controlled-direct-effect definition."""
        return f"controlled direct effect with the intermediate fixed at {self.intermediate}"


PointEstimand = (
    ATE
    | ATT
    | ATC
    | CounterfactualMean
    | NaturalCourseMean
    | PopulationAttributableRisk
    | PopulationAttributableFraction
    | RiskRatio
    | OddsRatio
    | RegimeMean
    | RegimeContrast
    | LearnedRuleValue
    | OptimalRuleValue
    | LearnedRuleContrast
    | OptimalRuleContrast
    | ModifiedTreatmentPolicy
    | ModifiedTreatmentPolicyEffect
    | IncrementalMean
    | IncrementalEffect
    | MSMProjection
    | DoseResponseCurve
    | InterventionalMediation
    | NaturalMediation
    | IncrementalMediation
    | ControlledDirectEffect
    | TrialATE
    | ConditionalContrast
)

#: The typed object to reach for when a caller passes a string spelling.  Only the
#: names ``TMLE(estimands=(...,))`` accepts as strings are listed; anything else gets the
#: generic pointer to the roster in ``cleverly.__all__``.
_STRING_ESTIMANDS: dict[str, str] = {
    "ate": "ATE()",
    "att": "ATT()",
    "atc": "ATC()",
    "ey": "CounterfactualMean()",
    "ey1": "CounterfactualMean(treatment=1)",
    "ey0": "CounterfactualMean(treatment=0)",
    "ey_obs": "NaturalCourseMean()",
    "par": "PopulationAttributableRisk()",
    "paf": "PopulationAttributableFraction()",
    "rr": "RiskRatio()",
    "or": "OddsRatio()",
    "ey_regime": "RegimeMean(regimens=...)",
    "ate_regime": "RegimeContrast(regimens=...)",
    "ey_learned_rule": "LearnedRuleValue()",
    "ey_optimal_rule": "OptimalRuleValue()",
    "ate_learned_rule": "LearnedRuleContrast(against=...)",
    "ate_optimal_rule": "OptimalRuleContrast(against=...)",
    "ey_natural_course": "LearnedRuleContrast(against=(NaturalCourse(),))",
    "ey_policy": "ModifiedTreatmentPolicy(policies=...)",
    "ate_policy": "ModifiedTreatmentPolicyEffect(policies=...)",
    "ey_ipsi": "IncrementalMean(interventions=...)",
    "ate_ipsi": "IncrementalEffect(interventions=...)",
    "msm": "MSMProjection(model=...)",
    "cate_projection": "ConditionalContrast(modifiers=..., model=...)",
    "log_crr_projection": "ConditionalContrast(modifiers=..., scale='log_ratio', model=...)",
}


#: Why the EP method does not fit an estimand other than a conditional contrast (R11).
EP_OTHER_ESTIMAND_REFUSAL = Refusal(
    RefusalReason.DIFFERENT_ESTIMAND,
    "EP estimates a ConditionalContrast.",
    alternative="Fit method='tmle' for this estimand.",
)

#: Why the EP method does not take a model whose size cross-validation chooses.
EP_CV_MODEL_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "With model= declared, the EP curve estimates the projection onto that model, and a model "
    "whose size cross-validation chooses would make the projection's target move with the "
    "sample.",
    alternative=(
        "Declare model=None and EPMethod(sieve=Sieve(basis, size='cv')) for the curve, or fix "
        "the model's size."
    ),
)

#: Why a declared final learner does not fit a projection.
EP_FINAL_LEARNER_PROJECTION_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "With model= declared, the EP curve is the projection onto that model, whose final stage "
    "is least squares on the model's basis; another final learner would estimate a different "
    "curve.",
    alternative="Declare model=None to fit the curve with a final learner of your choice.",
)

#: Why ``tmle`` does not fit a conditional contrast with no working model (R2).
TMLE_WITHOUT_MODEL_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "TMLE estimates a finite-dimensional parameter, and with model=None this estimand is the "
    "conditional effect given the modifiers, a function that is not pathwise differentiable.",
    alternative=(
        "Declare model=, a basis from cleverly.bases, for the projection with intervals, or "
        "fit method='ep' for the curve without intervals."
    ),
)

#: Why ``tmle`` does not fit a sieve whose size cross-validation chooses (R4).
TMLE_CV_SIEVE_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "The projection's interval holds for a basis fixed before the fit. A basis size chosen by "
    "cross-validation makes the target data-adaptive, and no reviewed result covers inference "
    "after that selection.",
    alternative=(
        "Fix the size before the fit, for example Sieve(basis, size=3), or fit method='ep'."
    ),
)


#: Why :class:`~cleverly.longitudinal.IPSI` is unavailable for a plan with a policy node.
IPSI_POLICY_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "IPSI estimates no density ratio for a modified treatment policy, a joint policy or a "
    "risk-ratio tilt, so it has no estimator for a plan with such a node.",
    alternative="Fit the plans by LTMLE or SDR.",
    roadmap="F33",
)


#: Why ``method="drtmle"`` is unavailable for an estimand that declares restricted means.
RESTRICTED_DRTMLE_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    RESTRICTED_MEAN_CONDITION,
    alternative="Fit method='tmle'.",
    roadmap="X62",
)

#: Why the longitudinal baselines are unavailable for an estimand that declares restricted
#: means. Their engines' ``result.rmst()`` from the risks is unchanged.
RESTRICTED_BASELINE_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "restricted_horizons= adds restricted means to the targeted fits: LTMLE, SDR and the "
    "collaborative TMLE. The sequential g-computation, IPW and parametric g-formula baselines "
    "are comparators for those fits, and take no restricted means.",
    alternative="Fit method='tmle' or method='sdr'.",
)

#: Why ``method="ipsi"`` is unavailable for an estimand that declares restricted means.  Its
#: ``result.rmst()`` from the risks is unchanged.
RESTRICTED_IPSI_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "restricted_horizons= adds restricted means to the targeted fits: LTMLE, SDR and the "
    "collaborative TMLE. IPSI takes no restricted means.",
    alternative=(
        "Identify RegimeMean(...) without horizons= or restricted_horizons=, fit method='ipsi' "
        "and call result.rmst(). For regimens without an odds tilt, fit method='tmle' or "
        "method='sdr'."
    ),
)


def _tilts_declared(data: Any, regimens: Any) -> bool:
    """Whether the design declares the mechanism of every decision that a plan tilts.

    A held node repeats the baseline decision, and the design declares no mechanism for it.  A
    declaration read in the sample beside weights is estimated, so it fixes no tilt.
    """
    return getattr(data, "known_mechanisms", None) is not None and all(
        divided_treatment_at(data, time) is not None
        for time in tilt_nodes(regimens, data.n_times)
        if not data.is_held_node(time)
    )


def _narrow_bands(
    result: Any, retained: Mapping[str, Any], method: EstimationMethod
) -> SimultaneousBands | None:
    """Joint bands over the parameters this effect reports, not the ones the engine computed.

    A typed estimand can ask for a subset of what its engine produces: ``CounterfactualMean``
    naming an arm of a multi-arm fit, or a longitudinal target whose engine reports means and
    contrasts together. Filtering ``estimates`` alone left ``simultaneous`` behind, so the
    result carried a critical value quantifying a family it no longer contained and bands
    keyed to parameters it could not index -- and ``summary()`` printed them.

    The bands are recomputed rather than dropped, from the same influence curves and the same
    ``alpha``, draw count, multiplier distribution, seed and cluster structure the engine used.
    That makes them the bands the engine itself would have produced had it been asked for this
    family alone. Below two parameters there is no joint question left, and both engines
    already return ``None`` there rather than a one-parameter band.

    A parameter that supplies no inference on its own, such as a constant-node risk of a
    longitudinal fit, stays out of the family, as the engine's band leaves it out.  An estimate
    on or outside its range stays in, as in the engine's band
    (:func:`~cleverly.inference.multiplier.band_member`).  The band is a joint statement over
    the retained members.

    A longitudinal fit with ``repeats > 1`` takes the engine's own repeat rule,
    :func:`~cleverly.inference.multiplier.median_bands`: the median of the draws' critical
    values over the narrowed family, from each draw's own curves, around the split-adjusted
    estimates, with the multiplier seed the fit recorded.
    """
    bands = result.simultaneous
    if bands is None:
        return None
    if constant_arm_members(retained):
        return None
    family = {name: estimate for name, estimate in retained.items() if band_member(estimate)}
    if set(family) == set(bands.bands):
        return bands
    if len(family) < 2:
        return None
    if getattr(result, "n_repeats", 1) > 1:
        narrowed = median_bands(
            [{name: draw.estimates[name] for name in family} for draw in result.repeats],
            family,
            alpha=bands.alpha,
            n_replicates=bands.n_replicates,
            kind=bands.kind,
            random_state=result.config.multiplier_seed,
            cluster=result.data.cluster,
            band_scale=bands.band_scale,
            band_reference=bands.reference,
        )
    else:
        narrowed = simultaneous_bands(
            family,
            alpha=bands.alpha,
            n_replicates=bands.n_replicates,
            kind=bands.kind,
            random_state=getattr(method, "runtime", Runtime()).random_state,
            cluster=result.data.cluster,
            band_scale=bands.band_scale,
            band_reference=bands.reference,
        )
    # No study measures a band over a narrowed family, so the band is experimental whatever its
    # row licenses for the engine's own band.
    return replace(
        narrowed,
        support=combine_support(
            [bands.support, _NARROWED_BAND], interval="wald", width_kind="band"
        ),
    )


#: The support of a band narrowed to the parameters an effect reports.
_NARROWED_BAND: Final[Support] = Support(
    "experimental",
    "The band covers a subset of the parameters of the fit's own band, and no study measures a "
    "band over that subset.",
)


def _narrow_bootstrap(bootstrap: Any, retained: Mapping[str, Any]) -> Any:
    """Bootstrap draws for the parameters this effect reports, and no others.

    Unlike a joint band, per-parameter draws stay correct under narrowing -- each estimand's
    resampling distribution is its own. What they must not do is outlive their parameter: a
    result narrowed to one arm would still hand out ``bootstrap.draws`` for the arms it
    dropped, keyed by names it cannot itself index.
    """
    if bootstrap is None:
        return None
    return replace(
        bootstrap,
        draws={name: values for name, values in bootstrap.draws.items() if name in retained},
        std_errors={
            name: values for name, values in bootstrap.std_errors.items() if name in retained
        },
    )


def _narrow_bootstrap_band(result: Any, retained: Mapping[str, Any]) -> Any:
    """The studentized bootstrap band over the parameters this effect reports.

    The engine bands every estimate it computed, so a contrast identified from a fit that
    also computed the plan means carried a band over rows it no longer reported, and
    ``summary()`` counted them.  As for :func:`_narrow_bands`, the band is recomputed over the
    retained members of the engine's family from the same replicate draws, replicate standard
    errors and ``alpha``, which makes it the band the engine would have built for that family
    alone.  Below two members there is no joint question left, and the engine builds none.
    """
    band = getattr(result, "bootstrap_band", None)
    if band is None:
        return None
    family = {name: estimate for name, estimate in retained.items() if name in band.bands}
    if set(family) == set(band.bands):
        return band
    if len(family) < 2:
        return None
    narrowed = bootstrap_band(
        result.bootstrap,
        {name: estimate.psi for name, estimate in family.items()},
        {name: estimate.plugin_std_error for name, estimate in family.items()},
        alpha=band.alpha,
    )
    if narrowed is None:
        return None
    return replace(
        narrowed,
        support=combine_support(
            [band.support, _NARROWED_BAND], interval="wald", width_kind="bootstrap_band"
        ),
    )


@dataclass(frozen=True)
class BackdoorMeanContrast:
    """Store a normalized observed-data functional for an estimator adapter.

    Users normally receive this object through :meth:`CausalStudy.identify`.

    Parameters
    ----------
    outcome : Any
        Outcome column declaration.
    treatment : Any
        Treatment column declaration.
    adjustment : tuple of str
        Adjustment columns or baseline history.
    target : str
        Registered engine target.
    axis : str
        Parameter axis, such as ``"arm"``, ``"regimen"``, or ``"policy"``.
    reference : Any or None
        Reference level or label.
    interventions : Any
        Interventions, shifts, or regimens evaluated by the target.
    horizons : tuple of int or None
        Requested longitudinal follow-up times.
    msm : MSM or None
        Marginal structural model for a projection target.
    effect_modification : EffectModification or None
        The declared projection of a conditional contrast, resolved to one basis.
    intermediate : float or None
        The 0/1 code of the fixed intermediate level for a controlled direct effect.
    longitudinal : bool
        Whether the functional uses sequential identification.
    missingness : str or None
        Outcome-observation indicator used by the observed-data regression.
    treatment_missingness : str or None
        Treatment-observation indicator used by the observed-data regression.
    intermediate_name : str or None
        Intermediate column fixed by a controlled direct effect.
    intermediate_level : Any
        The held level as a value of the intermediate column, as the estimand declared it.
        :attr:`intermediate` holds its 0/1 code; the two differ on a column not coded 0/1.
    treatment_levels : tuple
        Declared treatment levels, in the data container's stable order.
    treatment_value : Any or None
        One retained treatment level for a targeted counterfactual mean.
    history : tuple of tuple
        For a longitudinal functional, each treatment node with the set that its treatment
        mechanism conditions on: the covariates measured before the node, then the earlier
        treatment nodes. Empty for a point treatment.
    restricted_horizons : tuple of float
        The restriction times of the restricted means a time-to-event functional reports
        beside its risks. Empty when the estimand declares none.
    """

    outcome: Any
    treatment: Any
    adjustment: tuple[str, ...]
    target: str
    axis: str = "arm"
    reference: Any = None
    interventions: Any = ()
    horizons: tuple[int, ...] | None = None
    msm: MSM | None = None
    effect_modification: EffectModification | None = None
    intermediate: float | None = None
    longitudinal: bool = False
    missingness: str | None = None
    intermediate_name: str | None = None
    treatment_levels: tuple[Any, ...] = ()
    treatment_missingness: str | None = None
    treatment_value: Any = None
    history: tuple[tuple[str, tuple[str, ...]], ...] = ()
    restricted_horizons: tuple[float, ...] = ()
    intermediate_level: Any = None

    @property
    def intermediate_text(self) -> str:
        """Return the held intermediate level as display text, in the column's own values.

        ``intermediate_level`` is the value the estimand declared; a record built without
        it falls back to the 0/1 code. Empty when no level is held.
        """
        if self.intermediate is None:
            return ""
        if self.intermediate_level is not None:
            return _level_text(self.intermediate_level)
        return f"{self.intermediate:g}"

    @property
    def reference_arm(self) -> Any:
        """Return the arm this functional's contrasts are taken against.

        One implementation, because the printed expression and the printed positivity
        statement both resolve it and a reader who saw them disagree could not tell which
        arm the fit used. ``"reference"`` stands in when the record declares no reference
        and no :attr:`treatment_levels`, as on a continuous treatment, which leaves
        nothing to name.
        """
        if self.reference is not None:
            return self.reference
        if self.treatment_levels:
            return self.treatment_levels[0]
        return "reference"

    @property
    def selected_arm(self) -> Any:
        """Return the one arm an evaluated-mean functional reports, or ``None`` for all.

        ``ey1`` and ``ey0`` name an arm through the target rather than through
        ``treatment_value``, which is why the rule is written here rather than at each of
        the three places that used to repeat it.
        """
        if self.treatment_value is not None:
            return self.treatment_value
        if self.target in {"ey1", "ey0"} and self.treatment_levels:
            return self.treatment_levels[1 if self.target == "ey1" else 0]
        return None

    @property
    def expression(self) -> str:
        """Return a readable expression for the identified functional.

        Raises
        ------
        CapabilityError
            When an arm-indexed target has no entry below. The alternative is to print
            some other estimand's functional into the record that ``summary()`` shows and
            ``save()`` persists, which is a wrong answer rather than a missing one.
        """
        if self.longitudinal:
            expression = "sequential g-formula under the declared treatment regimen"
            if self.restricted_horizons:
                shown = ", ".join(f"{tau:g}" for tau in self.restricted_horizons)
                expression += f", with the restricted means up to {shown}"
            return expression
        if self.axis == "dose_response":
            pairs = ", ".join(f"({h:g}, {a0:g})" for h, a0 in self.interventions)
            return (
                f"int_D w_{{h,a0}}(a) E_W[E({self.outcome} | {self.treatment}=a, W)] da "
                f"for each declared pair (h, a0) in {pairs}, with D the declared dose range"
            )
        if self.axis == "trial":
            treated, control = self.treatment_levels[1], self.treatment_levels[0]
            observed = "" if self.missingness is None else f", {self.missingness}=1"
            arm = "E({Y} | S=1, {A}={a}, W{d})"
            effect = (
                arm.format(Y=self.outcome, A=self.treatment, a=repr(treated), d=observed)
                + " - "
                + arm.format(Y=self.outcome, A=self.treatment, a=repr(control), d=observed)
            )
            if self.target == "ate_trial":
                return f"E_{{W | S=1}}[{effect}], with S the trial-membership indicator"
            return f"E_W[{effect}] over every row, with S the trial-membership indicator"

        def regression(arm: Any = "a") -> str:
            conditions = [f"{self.treatment}={arm}"]
            if self.intermediate is not None:
                name = self.intermediate_name or "Z"
                conditions.append(f"{name}={self.intermediate_text}")
            if self.treatment_missingness is not None:
                conditions.append(f"{self.treatment_missingness}=1")
            if self.missingness is not None:
                conditions.append(f"{self.missingness}=1")
            conditions.append("W")
            return f"E({self.outcome} | {', '.join(conditions)})"

        support = f" for a in {list(self.treatment_levels)!r}" if self.treatment_levels else ""
        if self.axis == "learned_rule" and self.target in ("ate_learned_rule", "ate_optimal_rule"):
            # The value of the rule, then one clause per kind of comparator.
            value = replace(
                self,
                target=self.target.replace("ate_", "ey_"),
                interventions=self.interventions[:1],
            ).expression
            comparators = self.interventions[1:]
            natural = [item for item in comparators if isinstance(item, NaturalCourse)]
            clauses = []
            if len(natural) < len(comparators):
                clauses.append(
                    f"E_W[sum_a g*(a | W) {regression('a')}] for each known regime g*, on the "
                    "rule's folds"
                )
            if natural:
                clauses.append(
                    f"E({self.outcome}) for the natural course, under the same fold weights"
                )
            return f"{value}, minus the value of each comparator: {', and '.join(clauses)}"
        if self.axis == "learned_rule" and self.target == "ey_optimal_rule":
            # A fixed parameter: the value of the optimal rule, the best arm at each W.
            return (
                f"E_W[{regression('d0(W)')}], where d0(W) is the arm a{support} with the "
                f"largest {regression('a')}, a tie going to the first arm in sorted order"
            )
        if self.axis == "learned_rule":
            treated, control = self.treatment_levels[1], self.treatment_levels[0]
            blip = f"{regression(repr(treated))} - {regression(repr(control))}"
            loss = getattr(next(iter(self.interventions), None), "loss", "plug_in")
            learned = {
                "plug_in": f"{blip} > 0 as learned",
                "blip": f"a regression of a doubly robust pseudo-outcome for {blip} is "
                "positive, fitted",
                "weighted_classification": "a classifier of the sign of a doubly robust "
                f"pseudo-outcome for {blip}, weighted by its size, predicts a positive sign "
                "with probability above 1/2, fitted",
                "ep": f"the EP curve of {blip} given the declared modifiers is positive, fitted",
            }[loss]
            return (
                f"sum_v omega_v E_W[{regression('d_v(W)')}], where d_v(W) = 1 when "
                f"{learned} on the training rows of outer fold v, and omega_v is 1/V under "
                "fold evaluation and fold v's share of the rows (of the weight mass under "
                "weights=) under the stacked report"
            )
        if self.axis == "arm":
            reference = self.reference_arm
            comparisons = tuple(level for level in self.treatment_levels if level != reference)
            comparison_domain = f" for a in {list(comparisons)!r}" if comparisons else ""

            def marginal_mean(arm: Any) -> str:
                return f"E_W[{regression(arm)}]"

            if self.target == "ey_obs":
                if self.missingness is not None:
                    return (
                        f"E_{{{self.treatment},W}}[E({self.outcome} | "
                        f"{self.missingness}=1, {self.treatment}, W)]"
                    )
                return f"E({self.outcome}) under the observed treatment course"
            if self.target == "att":
                return (
                    f"E_{{W | {self.treatment}=a}}[{regression('a')} - "
                    f"{regression(repr(reference))}]{comparison_domain}"
                )
            if self.target == "atc":
                return (
                    f"E_{{W | {self.treatment}={reference!r}}}[{regression('a')} - "
                    f"{regression(repr(reference))}]{comparison_domain}"
                )
            if self.target in {"par", "paf"}:
                counterfactual = marginal_mean(repr(reference))
                observed = (
                    f"E_{{{self.treatment},W}}[E({self.outcome} | "
                    f"{self.missingness}=1, {self.treatment}, W)]"
                    if self.missingness is not None
                    else f"E({self.outcome})"
                )
                if self.target == "par":
                    return f"{observed} - {counterfactual}"
                return f"1 - {counterfactual} / {observed}"
            if self.target in {"ey", "ey1", "ey0"}:
                selected = self.selected_arm
                if selected is not None:
                    return marginal_mean(repr(selected))
                return f"{marginal_mean('a')}{support}"
            if self.target == "ate":
                return f"{marginal_mean('a')} - {marginal_mean(repr(reference))}{comparison_domain}"
            if self.target == "rr":
                return f"{marginal_mean('a')} / {marginal_mean(repr(reference))}{comparison_domain}"
            if self.target == "or":
                mean_a = marginal_mean("a")
                mean_r = marginal_mean(repr(reference))
                return (
                    f"({mean_a} / (1 - {mean_a})) / ({mean_r} / (1 - {mean_r})){comparison_domain}"
                )
            raise CapabilityError(
                f"the arm-indexed target {self.target!r} has no identified expression; add "
                "one beside the estimands above rather than reporting the counterfactual "
                "mean's functional under another estimand's name. This is a package defect; "
                "report it.",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if self.axis == "effect_modification" and self.effect_modification is not None:
            spec = self.effect_modification
            contrast = (
                "E[Y | A = t, W] - E[Y | A = r, W]"
                if spec.scale == "difference"
                else "log E[E[Y | A = t, W] | V] - log E[E[Y | A = r, W] | V]"
            )
            return (
                f"the projection of {contrast} onto the declared basis "
                f"({', '.join(spec.terms)}) of the modifiers V, with the outcome regression "
                f"{regression()}{support}, corrected by its influence function"
            )
        return (
            f"identified {self.axis}-indexed plug-in functional of {regression()}{support} "
            "corrected by its influence function"
        )


@dataclass(frozen=True)
class MediationFunctional(BackdoorMeanContrast):
    """The observed-data functional of a mediation estimand: three building blocks.

    Users normally receive this object through :meth:`CausalStudy.identify`.  The blocks are
    ``theta(a', a*) = E sum_z int b(a', z, m, W) q(z | a', W) p(m | a*, W) dm`` at
    ``(treated, treated)``, ``(treated, control)`` and ``(control, control)``.

    Parameters
    ----------
    outcome : Any
        Outcome column.
    treatment : Any
        Treatment column.
    adjustment : tuple of str
        Baseline adjustment columns.
    target : str
        ``"mediation"``.
    axis : str
        ``"mediation"``.
    reference : Any or None
        The control level.
    interventions : Any
        The ``(treated, control)`` levels, or the incremental interventions.
    horizons : tuple of int or None
        ``None``.
    msm : MSM or None
        ``None``.
    effect_modification : EffectModification or None
        ``None``.
    intermediate : float or None
        ``None``.
    longitudinal : bool
        ``False``.
    missingness : str or None
        ``None``.
    treatment_missingness : str or None
        ``None``.
    intermediate_name : str or None
        ``None``; the confounder is :attr:`confounder`.
    treatment_levels : tuple
        The declared treatment levels.
    treatment_value : Any or None
        ``None``.
    history : tuple of tuple
        Empty.
    restricted_horizons : tuple of float
        Empty.
    mediators : tuple of str
        The mediator columns.
    confounder : str or None
        The mediator-outcome confounder, or ``None``.
    functional : {"interventional", "natural", "incremental"}
        Which effects the blocks are contrasted into.
    scale : {"difference", "ratio"}
        The effect scale.
    family : str
        The outcome family.
    """

    mediators: tuple[str, ...] = ()
    confounder: str | None = None
    functional: str = "interventional"
    scale: str = "difference"
    family: str = "auto"

    @property
    def expression(self) -> str:
        """Return a readable expression for the three building blocks."""
        mediators = ", ".join(self.mediators)
        if self.functional == "incremental":
            names = ", ".join(item.name for item in self.interventions)
            return (
                "theta_{1,0}, theta_{1,delta} and theta_{2,delta} of Hejazi et al. (2023) with "
                f"M = ({mediators}), for {names}"
            )
        treated, control = self.interventions
        z = "" if self.confounder is None else f"sum_z q({self.confounder}=z | A=a', W) "
        b = f"E({self.outcome} | A=a'{'' if self.confounder is None else ', Z=z'}, M=m, W)"
        return (
            f"theta(a', a*) = E_W[{z}int {b} p(M=m | A=a*, W) dm] with M = ({mediators}), "
            f"at (a', a*) = ({treated!r}, {treated!r}), ({treated!r}, {control!r}) and "
            f"({control!r}, {control!r})"
        )


@dataclass(frozen=True)
class ParameterKey:
    """Describe the structured identity behind a parameter alias.

    Parameters
    ----------
    alias : str
        Stable key used in result mappings.
    estimand : str
        Registered estimand name.
    axis : str
        Dimension indexed by ``value``.
    value : Any or None
        Arm, intervention, or cell value.
    reference : Any or None
        Reference value used by a contrast.
    stratum : tuple or None
        Target stratum values.
    regimen : str or None
        Longitudinal regimen label.
    horizon : int or None
        Follow-up time.
    cause : str or None
        Competing-risk cause label.
    term : str or None
        Marginal structural model term.
    measure : {"rmst", "rmtl"} or None
        On a restricted mean, whether it is the restricted mean survival time or the
        restricted mean time lost to ``cause``; ``horizon`` is then the node index of its
        restriction time. ``None`` on every other parameter.
    bandwidth : float or None
        Kernel bandwidth of a dose-response pair.
    """

    alias: str
    estimand: str
    axis: str = "arm"
    value: Any = None
    reference: Any = None
    stratum: tuple[Any, ...] | None = None
    regimen: str | None = None
    horizon: int | None = None
    cause: str | None = None
    term: str | None = None
    measure: Literal["rmst", "rmtl"] | None = None
    bandwidth: float | None = None


def _unwrapped_contrast(estimand: Any) -> Any:
    """The contrast a :class:`ControlledDirectEffect` holds at its level, or ``estimand``.

    The sites that read a :class:`ConditionalContrast` read it through here, so a CDE
    projection reaches them as its contrast while its level stays on the functional.
    """
    return estimand.contrast if isinstance(estimand, ControlledDirectEffect) else estimand


def _point_target(estimand: PointEstimand, data: CausalData) -> tuple[Any, str]:
    """Return the engine estimand and target selected by one typed point question."""
    actual = estimand.contrast if isinstance(estimand, ControlledDirectEffect) else estimand
    target = actual.name
    if isinstance(actual, ConditionalContrast):
        return actual, TARGET_OF_SCALE[actual.scale]
    if (
        isinstance(actual, CounterfactualMean)
        and actual.treatment is not None
        and data.is_binary_treatment
        and actual.treatment in data.treatment_levels
    ):
        code = float(data.treatment_levels.index(actual.treatment))
        target = "ey1" if code == 1.0 else "ey0"
    return actual, target


@dataclass(frozen=True)
class _ArmScope:
    """The arms one point-treatment functional evaluates, resolved once.

    ``_point_positivity`` and ``_point_mechanism_scope`` were the same ladder twice --
    same unwrap of a controlled direct effect, same reference-arm default, same
    selected-arm rule, same order of cases -- and they had already drifted apart. They
    now share this resolution and differ only in the sentence each case writes.

    Parameters
    ----------
    treatment : str
        The treatment column, as the design names it.
    reference : Any
        The arm contrasts are taken against.
    selected : Any or None
        The one arm an evaluated-mean functional reports, or ``None`` for all arms.
    levels : tuple
        The supported treatment levels, empty for a continuous dose.
    continuous : bool
        Whether the design declared a continuous dose rather than arms.
    """

    treatment: str
    reference: Any
    selected: Any
    levels: tuple[Any, ...]
    continuous: bool


def _all_arm_statements(scope: _ArmScope) -> tuple[str, str]:
    """State support at every declared arm: the shared case for ``ate``, ``rr`` and ``or``."""
    return (
        f"positivity: P({scope.treatment} = a | W) > 0 almost surely for every "
        f"supported treatment level a in {list(scope.levels)!r}",
        f"for every supported treatment level b in {list(scope.levels)!r} "
        "almost surely over the target population",
    )


def _evaluated_arm_statements(scope: _ArmScope) -> tuple[str, str]:
    """State support at the one arm a counterfactual mean evaluates."""
    if scope.selected is None:
        return _all_arm_statements(scope)
    return (
        f"positivity for the evaluated arm: P({scope.treatment} = {scope.selected!r} | W) "
        "> 0 almost surely",
        f"at b = {scope.selected!r} almost surely over the target population",
    )


def _treated_population_statements(scope: _ArmScope) -> tuple[str, str]:
    """State the reference-arm support the effect on the treated needs."""
    return (
        f"positivity for the reference arm within each comparison population: "
        f"P({scope.treatment} = {scope.reference!r} | W) > 0 wherever "
        f"P({scope.treatment} = a | W) > 0, for every comparison arm a",
        f"for b in {{a, {scope.reference!r}}} wherever P({scope.treatment} = a | W) > 0",
    )


def _reference_population_statements(scope: _ArmScope) -> tuple[str, str]:
    """State the comparison-arm support the effect on the controls needs."""
    return (
        f"positivity for each comparison arm within the reference population: "
        f"P({scope.treatment} = a | W) > 0 wherever "
        f"P({scope.treatment} = {scope.reference!r} | W) > 0, for every comparison arm a",
        f"for b in {{a, {scope.reference!r}}} wherever "
        f"P({scope.treatment} = {scope.reference!r} | W) > 0",
    )


def _reference_intervention_statements(scope: _ArmScope) -> tuple[str, str]:
    """State the support an attributable effect needs at its reference intervention."""
    return (
        f"positivity for the reference intervention: P({scope.treatment} = "
        f"{scope.reference!r} | W) > 0 almost surely",
        _all_arm_statements(scope)[1],
    )


#: One row per target that can reach :func:`_arm_scope`: the treatment support that
#: target's functional needs, and the arm and population cells a fitted intermediate or
#: response mechanism must cover.  Every estimand's prose is its own auditable entry.  A
#: target reaching :func:`_arm_scope` without a row is refused rather than given the
#: counterfactual mean's sentence under its own name.
#:
#: ``ey_obs`` is the one registered arm target with no row, and it needs none: its record
#: keeps only the complete-outcome assumption, so the two-arm positivity sentence that
#: resolves the arms is dropped before the branch that would resolve them.  Its functional
#: asks nothing of the treatment mechanism, so it has no treatment support to state.  A
#: row that returned an empty sentence instead was dropped in silence by the caller, which
#: is the shape :func:`_arm_scope` now refuses.
#: ``test_the_arm_statement_rows_cover_every_target_that_can_reach_them`` compares these
#: keys with the registry and pins that exclusion.
_ARM_STATEMENTS: dict[str, Callable[[_ArmScope], tuple[str, str]]] = {
    "ate": _all_arm_statements,
    "rr": _all_arm_statements,
    "or": _all_arm_statements,
    "msm": _all_arm_statements,
    "ey": _evaluated_arm_statements,
    "ey1": _evaluated_arm_statements,
    "ey0": _evaluated_arm_statements,
    "att": _treated_population_statements,
    "atc": _reference_population_statements,
    "par": _reference_intervention_statements,
    "paf": _reference_intervention_statements,
}

_CONTINUOUS_DOSE_STATEMENTS = (
    "positivity for the evaluated doses: the conditional treatment density is "
    "positive wherever the target functional gives a dose positive weight",
    "wherever the target functional gives a dose positive weight",
)


def _design_has_arms(design: PointTreatment) -> bool:
    """Whether the design's treatment has arms, read from :attr:`PointTreatment.support`.

    Every axis reader asks this one function, and it names each support it knows.  A
    support it does not know raises, so a new kind of treatment cannot take the arm branch
    of a reader written before it existed.
    """
    support = design.support
    if support == "discrete":
        return True
    if support in ("continuous", "vector"):
        return False
    raise CleverlyError(
        f"treatment support {support!r} has no reading in the study spine; the supports "
        "are 'discrete', 'continuous' and 'vector'"
    )


def _vector_statements(design: PointTreatment) -> tuple[str, str]:
    """The positivity sentence and the mechanism scope of a vector with a dose."""
    columns = ", ".join(design.treatment_columns)
    return (
        f"positivity for the evaluated treatment values: the joint conditional law of "
        f"({columns}) given W has a positive density wherever the target functional gives "
        "a value positive weight",
        "wherever the target functional gives a value positive weight",
    )


def _arm_scope(
    design: PointTreatment, functional: BackdoorMeanContrast
) -> tuple[_ArmScope, str, str]:
    """Resolve the arms once, and return the two statements the target's row writes.

    Returns
    -------
    tuple
        The resolved scope, the positivity sentence, and the mechanism-scope phrase.
        The positivity sentence is empty for a target that needs none.

    Raises
    ------
    CapabilityError
        When the target has no row in :data:`_ARM_STATEMENTS`, or when its row states no
        treatment support. An empty sentence is not a statement that the target needs
        none: the caller cannot tell it from a row nobody wrote, and appending it would
        put a blank assumption in the record.
    """
    scope = _ArmScope(
        treatment=design.treatment_name,
        reference=functional.reference_arm,
        selected=functional.selected_arm,
        levels=functional.treatment_levels,
        continuous=not _design_has_arms(design),
    )
    if design.support == "vector":
        return (scope, *_vector_statements(design))
    if scope.continuous:
        return (scope, *_CONTINUOUS_DOSE_STATEMENTS)
    row = _ARM_STATEMENTS.get(functional.target)
    if row is None:
        raise CapabilityError(
            f"the target {functional.target!r} declares the two-arm positivity assumption "
            "but states no design-bound support of its own; add its row beside the "
            "estimands in _ARM_STATEMENTS rather than printing another estimand's "
            "positivity statement under its name. This is a package defect; report it.",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    positivity, cells = row(scope)
    if not positivity:
        raise CapabilityError(
            f"the row for {functional.target!r} in _ARM_STATEMENTS states no treatment "
            "support; a target that reaches here declares the two-arm positivity "
            "assumption, so write the support its functional needs rather than an empty "
            "sentence the record would drop without saying so. This is a package defect; "
            "report it.",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    return (scope, positivity, cells)


def _conditioning_event_statement(design: PointTreatment, scope: _ArmScope, target: str) -> str:
    """State which conditioning event a conditional effect needs to be defined.

    Raises
    ------
    CapabilityError
        For a target that declares the conditioning-event assumption but names no
        population of its own.
    """
    if target == "att":
        return (
            f"the conditioning event has positive probability: "
            f"P({design.treatment_name} = a) > 0 for every comparison arm a"
        )
    if target == "atc":
        return (
            f"the reference conditioning event has positive probability: "
            f"P({design.treatment_name} = {scope.reference!r}) > 0"
        )
    raise CapabilityError(
        f"the target {target!r} declares a conditioning event but names no population "
        "it conditions on; state which arm's units carry the parameter rather than "
        "keeping another estimand's sentence. This is a package defect; report it.",
        reason=RefusalReason.INVALID_DECLARATION,
    )


def _bound_dr_condition(
    base: Identification,
    design: PointTreatment,
    functional: BackdoorMeanContrast,
    *,
    direct: bool,
) -> str:
    """State the double-robustness condition this design leaves, in one sentence.

    A design decides which mechanisms enter the remainder, and the registry cannot: a
    declared response mechanism or a fixed intermediate makes the mechanism half a
    *product*, so reporting "either Qbar or g" would name a fit where g alone is
    sufficient when it is not.

    Only the opening clause is the design's to write.  A registry that states the
    mechanism half as a condition carries
    :data:`~cleverly.targets.builtin.DR_DESIGN_CONDITIONAL_CLAUSE`, and the design-bound
    statement resolves it, so the whole sentence goes.  Anything else a registered
    sentence says is a fact about the estimand: the extra term ``att`` and ``atc`` carry
    for the randomness of the conditioning event, and the note ``msm`` carries that beta
    is a projection whatever the working model does.  Those tails follow
    :data:`~cleverly.targets.builtin.DR_MECHANISM_HEAD`, so the head is replaced and the
    tail is kept.  Replacing the whole string deleted the target-specific half of every
    conditional and projection record under a ``missingness=`` design.  A registered
    sentence carrying neither is extended rather than rewritten, because a study that
    cannot find the head it would replace still must not delete the sentence.

    Parameters
    ----------
    base : Identification
        The registered theory for the target.
    design : PointTreatment
        The declared column roles and mechanisms.
    functional : BackdoorMeanContrast
        The design-bound functional the study identified.
    direct : bool
        Whether the design fixes an intermediate level.

    Returns
    -------
    str
        The condition under which this fit's estimate stays consistent.
    """
    target = functional.target
    missingness = functional.missingness
    if target == "ey_obs" and missingness is None:
        return "the complete-data empirical mean has no nuisance-model remainder"
    if target == "ey_obs":
        return (
            "consistent if either m(A, W) = E(Y | Delta = 1, A, W) is consistent "
            f"or P({missingness} = 1 | {design.treatment_name}, W) is consistent; no "
            "treatment mechanism enters the remainder"
        )
    if target in POPULATION_INTERVENTION_TARGETS and missingness is not None:
        treatment, reference = design.treatment_name, functional.reference_arm
        return (
            f"consistent if m({treatment}, W) = E({design.outcome} | {missingness} = 1, "
            f"{treatment}, W) is consistent, or if both P({missingness} = 1 | {treatment}, W) "
            f"and the product P({treatment} = {reference!r} | W) P({missingness} = 1 | "
            f"{treatment} = {reference!r}, W) are consistent; a correct product with a wrong "
            "response mechanism does not rescue the natural-course term"
        )
    if direct:
        mechanism = "g * q_z" + (" * pi" if missingness is not None else "")
        bound = (
            "consistent if either Qbar(A, z, W) is consistent or the full mechanism "
            f"product {mechanism} is consistent"
        )
    elif (
        missingness is not None
        and functional.axis in {"arm", "msm"}
        and target not in POPULATION_INTERVENTION_TARGETS
    ):
        bound = (
            "consistent if either Qbar(A, W) is consistent or the full mechanism product "
            f"g * P({missingness} = 1 | {design.treatment_name}, W) is consistent; a consistent "
            "treatment mechanism alone is not sufficient once outcomes are missing"
        )
    else:
        return base.dr_condition
    if base.dr_condition.endswith(DR_DESIGN_CONDITIONAL_CLAUSE):
        return bound
    kept = base.dr_condition.removeprefix(DR_MECHANISM_HEAD)
    if kept != base.dr_condition:
        return bound + kept
    return f"{base.dr_condition}. Under this design, {bound}"


def _point_identification(
    base: Identification,
    design: PointTreatment,
    functional: BackdoorMeanContrast,
) -> Identification:
    """Bind registered theory to the treatment levels and active design mechanisms.

    The target registry owns estimand-level theory.  A study owns the treatment support
    and whether outcome observation or an intermediate variable enters that theory.  A
    fresh record combines the two so identifying one study cannot mutate another target's
    shared registry entry.

    Every fact this needs is read off ``functional``, which
    :func:`_point_functional` has already resolved.  Reading the estimand and the data a
    second time gave two implementations of the reference arm, and they printed different
    answers into the same record.

    Parameters
    ----------
    base : Identification
        The registered theory for the target.
    design : PointTreatment
        The declared column roles and mechanisms.
    functional : BackdoorMeanContrast
        The design-bound functional the study identified.

    Returns
    -------
    Identification
        The registered theory, narrowed to this design.
    """
    target = functional.target
    axis = functional.axis
    missingness = functional.missingness
    declared_level = functional.intermediate
    direct = declared_level is not None
    level = float(declared_level) if declared_level is not None else None
    # The statements name the held level as the column's own value, not its 0/1 code.
    shown = (
        None
        if level is None
        else _level_text(functional.intermediate_level)
        if functional.intermediate_level is not None
        else f"{level:g}"
    )
    resolved: tuple[_ArmScope, str, str] | None = None

    def arms() -> tuple[_ArmScope, str, str]:
        """Resolve the arm scope at most once, and only for a target that needs it."""
        nonlocal resolved
        if resolved is None:
            resolved = _arm_scope(design, functional)
        return resolved

    assumptions: list[str] = []
    for item in base.assumptions:
        if item.startswith(MISSINGNESS_CAVEAT_PREFIX):
            # The registry writes this as a condition because it does not know whether a
            # response mechanism is declared.  Drop it only where the design-bound MAR and
            # response-positivity statements below replace it; otherwise the reader keeps
            # the registry's own paragraph rather than nothing.
            if design.missingness is None:
                assumptions.append(item)
            continue
        if item.startswith(INTERMEDIATE_CAVEAT_PREFIX):
            if design.intermediate is None:
                assumptions.append(item)
            continue
        if target == "ey_obs":
            if missingness is None and item.startswith(COMPLETE_OUTCOME_PREFIX):
                assumptions.append(item)
            continue
        if target in {"att", "atc"} and item.startswith(REFERENCE_ONLY_POSITIVITY_PREFIX):
            continue
        if item.startswith(CONDITIONING_EVENT_PREFIX):
            scope, _, _ = arms()
            assumptions.append(_conditioning_event_statement(design, scope, target))
            continue
        if direct and item.startswith(CONSISTENCY_PREFIX):
            assert level is not None
            assumptions.append(
                f"consistency: {design.outcome} = {design.outcome}(a, {shown}) when "
                f"{design.treatment_name} = a and {design.intermediate} = {shown}"
            )
            continue
        if direct and item.startswith(NO_CONFOUNDING_PREFIX):
            assumptions.extend(
                (
                    "no unmeasured treatment confounding: Y(a, z) is independent of A given W",
                    "no unmeasured intermediate confounding: Y(a, z) is independent of Z "
                    "given (A, W)",
                )
            )
            continue
        if item.startswith(TWO_ARM_POSITIVITY_PREFIX):
            _, positivity, cells = arms()
            assumptions.append(positivity)
            if direct:
                assert level is not None
                assumptions.append(
                    f"intermediate positivity at {design.intermediate} = {shown}: "
                    f"P({design.intermediate} = {shown} | {design.treatment_name} = b, W) > 0 "
                    f"{cells}"
                )
            continue
        assumptions.append(item)
    projection = target in TARGET_OF_SCALE.values()
    if direct and projection:
        # The projection's record states its treatment support for the compared arms (C2)
        # and carries no two-arm positivity item, so the held level gets its own sentence:
        # the clever covariate divides by q(z | b, W) at both compared arms.
        assert level is not None
        assumptions.append(
            f"intermediate positivity at {design.intermediate} = {shown}: "
            f"P({design.intermediate} = {shown} | {design.treatment_name} = b, W) > 0 "
            "almost surely for both compared arms b"
        )
    if direct and axis == "learned_rule":
        # The learned-rule records carry no two-arm positivity item (C2 states positivity
        # for every arm), so the positivity of the held level gets its own sentence: the
        # level's clever covariate divides by q(z | a, W) at every arm a rule can choose.
        assert level is not None
        assumptions.append(
            f"intermediate positivity at {design.intermediate} = {shown}: "
            f"P({design.intermediate} = {shown} | {design.treatment_name} = a, W) >= delta > 0 "
            "for every arm a almost surely"
        )

    nuisances = (
        [OUTCOME_REGRESSION]
        if target == "ey_obs" and missingness is not None
        else []
        if target == "ey_obs"
        else list(base.required_nuisances)
    )
    if direct:
        nuisances.append(INTERMEDIATE_MECHANISM)
    if missingness is not None:
        conditioning = (
            f"({design.treatment_name}, {design.intermediate}, W)"
            if direct
            else f"({design.treatment_name}, W)"
        )
        assumptions.append(
            f"missingness at random for {missingness}: {design.outcome} is independent "
            f"of {missingness} given {conditioning}"
        )
        if target == "ey_obs":
            assumptions.append(
                f"response positivity for {missingness}: P({missingness} = 1 | "
                f"{design.treatment_name}, W) > 0 almost surely"
            )
        elif target in POPULATION_INTERVENTION_TARGETS:
            reference = functional.reference_arm
            assumptions.append(
                f"response positivity for {missingness}: P({missingness} = 1 | "
                f"{design.treatment_name}, W) > 0 almost surely, for the natural-course term"
            )
            assumptions.append(
                f"product positivity at the reference arm: P({design.treatment_name} = "
                f"{reference!r} | W) P({missingness} = 1 | {design.treatment_name} = "
                f"{reference!r}, W) > 0 almost surely"
            )
        elif axis == "policy":
            assumptions.append(
                f"response positivity for {missingness}: P({missingness} = 1 | "
                f"{design.treatment_name} = d(a, W), W) > 0 almost surely wherever a declared "
                "shift sends an observed dose"
            )
        elif projection:
            assumptions.append(
                f"response positivity for {missingness}: P({missingness} = 1 | "
                f"{design.treatment_name} = b, W) > 0 almost surely for both compared arms b"
            )
        elif direct or target in {"att", "atc", "ey", "ey1", "ey0"}:
            _, _, cells = arms()
            assumptions.append(
                f"response positivity for {missingness}: P({missingness} = 1 | "
                f"{design.treatment_name} = b, W) > 0 {cells}"
            )
        else:
            assumptions.append(
                f"response positivity for {missingness}: P({missingness} = 1 | "
                f"{design.treatment_name} = a, W) > 0 almost surely wherever the target "
                "functional evaluates arm a"
            )
        if direct:
            assumptions.append(
                f"observation-mechanism restriction: {missingness} is independent of "
                f"{design.intermediate} given ({design.treatment_name}, W), so the fitted "
                f"response mechanism excludes {design.intermediate}"
            )
        nuisances.append(MISSINGNESS_MECHANISM)
    treatment_missingness = functional.treatment_missingness
    if treatment_missingness is not None:
        # The composite indicator's conditions: Y(a) independent of the treatment's
        # recording given (A, W), and the composite probability bounded away from zero.
        recorded = f"{treatment_missingness} = 1"
        response = f", {missingness} = 1" if missingness is not None else ""
        assumptions.append(
            f"treatment missing at random for {treatment_missingness}: "
            f"{design.outcome}(a) is independent of {treatment_missingness} given "
            f"({design.treatment_name}, W); the recording may depend on "
            f"{design.treatment_name}, so "
            f"P({design.treatment_name} = a | W) is not identified and only "
            f"P({design.treatment_name} = a | {recorded}, W) is"
        )
        assumptions.append(
            f"composite positivity: P({design.treatment_name} = a, {recorded}{response} | W) > 0 "
            "almost surely for every arm a"
        )
        nuisances.append(TREATMENT_OBSERVATION_MECHANISM)
    # Definedness, stated for each estimand a boundary value leaves undefined.  The three
    # are one class of condition, and `cleverly.inference.delta` raises on each of them.
    if target == "paf":
        assumptions.append(
            f"the natural-course risk E({design.outcome}) is strictly positive, so the "
            "attributable fraction is defined"
        )
    if target == "rr":
        assumptions.append(
            f"both counterfactual risks are strictly positive: "
            f"E_W[E({design.outcome} | {design.treatment_name} = a, W)] > 0 for every "
            f"comparison arm a and at {design.treatment_name} = "
            f"{functional.reference_arm!r}, so the log risk ratio is defined"
        )
    if target == "or":
        assumptions.append(
            f"both counterfactual risks lie strictly inside (0, 1): "
            f"0 < E_W[E({design.outcome} | {design.treatment_name} = a, W)] < 1 for every "
            f"comparison arm a and at {design.treatment_name} = "
            f"{functional.reference_arm!r}, so the odds are finite"
        )
    if target == "ey_obs" and missingness is None:
        assumptions.append(
            "the natural-course mean is a functional of the observed law alone: neither "
            f"the adjustment set {list(design.adjustment)} nor a treatment mechanism "
            "enters it, so this question needs no model of either"
        )
    elif target == "ey_obs":
        assumptions.append(
            "the natural-course mean averages m(A, W) over the empirical joint law of "
            "(A, W); the response and outcome regressions enter, but no treatment "
            "mechanism or treatment-exchangeability assumption does"
        )
    references = base.references
    if target == "ey_obs" and missingness is not None:
        references = (*references, "Díaz, Carone & van der Laan (2016)")
    if target in POPULATION_INTERVENTION_TARGETS and missingness is not None:
        references = (
            *references,
            "Díaz, Carone & van der Laan (2016)",
            "Díaz & van der Laan (2017)",
        )
    restrictions: list[str] = []
    if design.treatment_adjustment is not None and set(design.treatment_adjustment) != set(
        design.adjustment
    ):
        restrictions.append(treatment_mechanism_restriction(design.treatment_adjustment))
    return Identification(
        assumptions=tuple(assumptions),
        required_nuisances=tuple(nuisances),
        dr_condition=_bound_dr_condition(base, design, functional, direct=direct),
        references=references,
        interpretations=base.interpretations,
        model_restrictions=tuple(restrictions),
    )


def _declared_interventions(actual: Any) -> tuple[str, InterventionKind] | None:
    """The field that holds a typed estimand's interventions, and their kind."""
    if isinstance(actual, (RegimeMean, RegimeContrast)):
        return "regimens", "regime"
    if isinstance(actual, (ModifiedTreatmentPolicy, ModifiedTreatmentPolicyEffect)):
        return "policies", "policy"
    if isinstance(actual, (IncrementalMean, IncrementalEffect)):
        return "interventions", "incremental"
    if isinstance(actual, LEARNED_RULE_CONTRASTS):
        return "against", "regime"
    return None


def _method_refusal(method: str, estimand: str, declared: Refusal | None) -> Refusal:
    """The refusal of ``estimate(method=...)``: the method record's refusal, named in context.

    Parameters
    ----------
    method : str
        The requested method name.
    estimand : str
        The class name of the identified estimand.
    declared : Refusal or None
        The refusal of the method's :class:`~cleverly.methods.MethodAvailability` record.
        ``None`` means the study declares no record for the method.

    Returns
    -------
    Refusal
        The record's code, alternative and roadmap id, with a condition that names the method
        and the estimand.
    """
    if declared is None:
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            f"method {method!r} cannot estimate {estimand}: the method does not declare support.",
            alternative="Choose a method that available_methods() lists as available.",
            roadmap="X64",
        )
    return replace(
        declared, condition=f"method {method!r} cannot estimate {estimand}: {declared.condition}"
    )


_CONTINUOUS_DOSE_ALTERNATIVE = (
    "Each of these pathwise-differentiable targets answers a different question. "
    "ModifiedTreatmentPolicy([Shift(0.5, cap=None)]) is the mean outcome when every received "
    "dose rises by 0.5. MSMProjection(MSM.linear(doses=[0.0, 0.5, 1.0])) projects the "
    "dose-response curve at those doses onto a line. DoseResponseCurve(DoseResponse("
    "doses=[0.5], bandwidths=[0.2], support=(0.0, 1.0))) averages the dose-response curve over "
    "doses within 0.2 of 0.5."
)


def _continuous_dose_refusal(actual: Any, axis: str) -> Refusal:
    """The refusal of an estimand a continuous dose cannot index, by the estimand's axis.

    Parameters
    ----------
    actual : Any
        The typed estimand.
    axis : str
        The estimand's parameter axis.

    Returns
    -------
    Refusal
        One record: the mean under a fixed dose or a deterministic rule is not pathwise
        differentiable, a known stochastic density has no estimator here, and an odds tilt,
        a risk-ratio tilt or another axis cannot index a dose at all.
    """
    name = type(actual).__name__
    declared = _declared_interventions(actual)
    items = () if declared is None else tuple(getattr(actual, declared[0]))
    if axis == "arm":
        return Refusal(
            RefusalReason.DIFFERENT_ESTIMAND,
            f"{name} is indexed by treatment arm, and on a continuous dose an arm is one "
            "fixed dose. The mean outcome under a fixed dose is not pathwise differentiable, "
            "so no regular estimator of it exists.",
            alternative=_CONTINUOUS_DOSE_ALTERNATIVE,
        )
    if axis == "regime" and any(isinstance(item, Stochastic) for item in items):
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            f"{name} sets the continuous dose by a known stochastic density. That target is "
            "well posed, and this package has no estimator for a stochastic intervention on a "
            "continuous dose.",
            alternative=(
                "A randomized modified policy with a finite known randomizer is supported: "
                "ModifiedTreatmentPolicy([ModifiedPolicy(name, pieces={...}, "
                "randomizer=Randomizer(values, probabilities), policy_kind='known')]). "
                "MSMProjection(MSM.linear(doses=[0.0, 0.5, 1.0])) is the other route."
            ),
            roadmap="X64",
        )
    if axis == "regime":
        return Refusal(
            RefusalReason.DIFFERENT_ESTIMAND,
            f"{name} sets the continuous dose by a fixed value or a deterministic rule. That "
            "parameter is not pathwise differentiable, so no regular estimator of it exists.",
            alternative=_CONTINUOUS_DOSE_ALTERNATIVE,
        )
    if axis == "ipsi":
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"{name} tilts the odds of treatment, and a continuous dose has no odds. Declare "
            "a modified treatment policy, an MSM projection or a DoseResponseCurve.",
        )
    if axis == "rr_tilt":
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"{name} is a risk-ratio tilt, which sets a binary treatment, and a continuous "
            "dose is not binary. Declare a modified treatment policy, an MSM projection or a "
            "DoseResponseCurve.",
        )
    if axis == "learned_rule":
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            f"{name} over a continuous treatment is not implemented.",
            alternative=(
                "A fixed policy is available: ModifiedTreatmentPolicy([ModifiedPolicy(..., "
                "policy_kind='known')])."
            ),
            roadmap="F27",
        )
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"{name} is indexed by {axis}, which a continuous dose does not provide; a "
        "continuous-dose design supports modified treatment policies, MSM projections and "
        "DoseResponseCurve.",
    )


def _variant_roadmap(method: str, functional: Any, design: Any) -> str:
    """The roadmap item that holds a DR-TMLE or C-TMLE fit of a functional.

    Parameters
    ----------
    method : {"drtmle", "collaborative_tmle"}
        The refused variant.
    functional : Any
        The identified functional, with its ``axis``, ``target`` and ``longitudinal``.
    design : Any
        The declared design, or ``None`` for an effect built without a study.

    Returns
    -------
    str
        F5 for the compositions it keeps, X50 or X51 for the ones that moved there, and X62
        for the natural course with complete outcomes.

    Notes
    -----
    A longitudinal C-TMLE or DR-TMLE on a study reads its refusal from
    :func:`~cleverly.longitudinal.collaborative.survival_design_refusal` or
    :func:`~cleverly.longitudinal.drift.drift_design_refusal` instead, which name X62 for a
    survival composition the source does not cover and F5 for a sequential score; the F5 here
    is the fallback for an effect without a longitudinal panel.
    """
    axis, target = functional.axis, functional.target
    # F5 keeps a longitudinal functional, a continuous dose, and ATT, ATC, incremental,
    # modified-policy and risk-ratio-tilt fits under both variants.
    if (
        functional.longitudinal
        or getattr(design, "treatment_kind", None) == "continuous"
        or axis in {"ipsi", "policy", "rr_tilt"}
        or (axis == "arm" and target in {"att", "atc"})
    ):
        return "F5"
    moved = {"drtmle": "X50", "collaborative_tmle": "X51"}[method]
    if axis in {"regime", "msm"}:
        return moved
    natural_course = target == NATURAL_COURSE_TARGET or target in POPULATION_INTERVENTION_TARGETS
    if natural_course and getattr(design, "missingness", None) is not None:
        return moved
    # X62 part (d): the natural course with complete outcomes.
    return "X62"


def _intermediate_code(data: CausalData, level: Any) -> float | None:
    """The 0/1 code of a held intermediate level, or ``None`` when no level is held.

    A design without an intermediate column has nothing to map, so the level passes through
    as a float for the refusals downstream to name.
    """
    if level is None:
        return None
    if not data.has_intermediate:
        return float(level)
    return data.intermediate_code(level)


def _point_functional(
    design: PointTreatment,
    data: CausalData,
    estimand: PointEstimand,
) -> BackdoorMeanContrast:
    """Construct the canonical design-bound functional for one point estimand."""
    actual, target = _point_target(estimand, data)
    registered = TARGETS.get(target)
    if registered is None:
        raise CapabilityError(
            f"{type(estimand).__name__} is not an evidenced point estimand",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    declared = _declared_interventions(actual)
    interventions: tuple[Any, ...] = () if declared is None else tuple(getattr(actual, declared[0]))
    if isinstance(actual, LEARNED_RULE_ESTIMANDS):
        # The rule rides where a regime would, so the engine adapter reads it off the
        # functional as it reads every other axis's declaration. The comparators of a
        # contrast follow it, in their declared order, the natural course among them.
        interventions = (actual.rule, *interventions)
    msm = actual.model if isinstance(actual, MSMProjection) else None
    projection = (
        _effect_modification_spec(actual, data) if isinstance(actual, ConditionalContrast) else None
    )
    return BackdoorMeanContrast(
        outcome=design.outcome,
        treatment=design.treatment_name,
        adjustment=tuple(design.adjustment),
        target=target,
        axis=registered.parameter_axis,
        reference=getattr(actual, "reference", None),
        interventions=interventions,
        msm=msm,
        effect_modification=projection,
        # The functional holds the engine's 0/1 code of the held level; the column's own
        # value, which the reader asked for, stays on ``intermediate_level`` for display.
        intermediate=(
            _intermediate_code(data, estimand.intermediate)
            if isinstance(estimand, (ControlledDirectEffect, *LEARNED_RULE_ESTIMANDS))
            else None
        ),
        intermediate_level=(
            estimand.intermediate
            if isinstance(estimand, (ControlledDirectEffect, *LEARNED_RULE_ESTIMANDS))
            else None
        ),
        missingness=design.missingness,
        treatment_missingness=design.treatment_missingness,
        intermediate_name=design.intermediate,
        treatment_levels=(tuple(data.treatment_levels) if _design_has_arms(design) else ()),
        treatment_value=(actual.treatment if isinstance(actual, CounterfactualMean) else None),
    )


def _effect_modification_spec(
    estimand: ConditionalContrast, data: CausalData
) -> EffectModification | None:
    """The one basis a TMLE fit of ``estimand`` projects onto, or ``None``.

    ``None`` when the estimand declares no model, or a sieve whose size cross-validation
    chooses: neither is a fixed basis, and :meth:`IdentifiedEffect.available_methods`
    refuses ``tmle`` for each (R2, R4).  A sieve with a declared size or schedule resolves
    at the sample size of ``data``.
    """
    model = estimand.model
    if model is None:
        return None
    if isinstance(model, Sieve):
        if model.chosen_by_cv:
            return None
        model = model.at(data.n)
    return EffectModification(
        model,
        estimand.modifiers,
        estimand.scale,
        treatment=estimand.treatment,
        reference=estimand.reference,
    )


#: R13 (iii): the declaration an interval for a fixed score rests on.
SCORE_KIND_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "assess_score gives an interval only for a score that was not fitted on this study's "
    "outcomes or treatments, and the score's source cannot be read from the column.",
    alternative=(
        "Pass score_kind='external' when the score was fitted on other rows; for a score "
        "fitted on these rows, use effect.assess('calibration')."
    ),
)

#: R13 (ii): the score must be a known function of adjustment columns.
SCORE_INPUTS_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "The score must be a known function of adjustment columns for its calibration to be "
    "identified from the outcome regression given W.",
    alternative=(
        "Pass computed_from=[...] naming the adjustment columns the score was computed from."
    ),
)

#: R13 (i): a score fitted on the rows it would be assessed on.
SCORE_IN_SAMPLE_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "This score was fitted on the rows it would be assessed on, so its calibration "
    "projection is a regression on an estimated index and its interval does not hold.",
    alternative=(
        "Read effect.assess('calibration') for out-of-fold point readings, or assess the "
        "score on a held-out study."
    ),
)

#: Why assess_score compares two scores and no more (X97 plan, section 8 question 1).
SCORE_MANY_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "assess_score compares one score with one other; a simultaneous comparison of three or "
    "more scores, with a joint interval over every pair, is not built.",
    alternative="Pass one column as compare=. Intervals from separate calls do not hold jointly.",
    roadmap="X98",
)

#: Why the assessment fits one cross-fitting split.
SCORE_REPEATS_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "The assessment targets one cross-fitting split's outcome regression; a median over "
    "repeated splits of jointly targeted risks has no reviewed joint covariance, and no study "
    "measures it.",
    alternative="Fit with repeats=1.",
)

#: Why the assessment reports Wald intervals only.
SCORE_BOOTSTRAP_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "The refit bootstrap of the score assessment is not built; its intervals come from the "
    "influence curves.",
    alternative="Fit with n_bootstrap=0; the Wald intervals are reported.",
)

#: Why the assessment refuses the cluster jackknife and the replicate refit.
SCORE_REFIT_VARIANCE_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "The assessment does not refit its own fluctuation and projections with a cluster left out "
    "or under each replicate weight column, so its intervals come from the influence curves "
    "whatever variance the ATE fit declares.",
    alternative=(
        "Fit with cluster_variance='influence_curve' and replicate_variance='linearized', the "
        "defaults."
    ),
)

#: Why the assessment's fluctuation carries no observation weight in the covariate.
SCORE_TARGET_WEIGHTS_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "The assessment fluctuates along several score columns at once, and every row loads "
    "several of them, which the weighted form of the fluctuation cannot carry.",
    alternative="Fit with target_weights=False.",
    roadmap="X98",
)

#: Why the assessment solves under the relative stopping test.
SCORE_STOPPING_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "The assessment solves its fluctuation under the shipped relative stopping test; a "
    "declared stopping rule needs a stopping context the assessment does not build.",
    alternative="Fit with stopping='relative'.",
    roadmap="X98",
)

#: Why the assessment refuses fold-wise targeting and fold evaluation.
SCORE_SCHEME_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "The assessment fits one pooled fluctuation over every row from the cross-fitted "
    "nuisances, so fold-wise targeting or fold evaluation of the ATE fit would be ignored.",
    alternative="Fit with targeting_scheme='pooled' and cv_evaluation=False.",
    roadmap="X98",
)


#: Why the assessment refuses a missing treatment, which the projection admits in sample.
SCORE_MISSING_TREATMENT_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "The score assessment fits one pooled fluctuation over the ATE fit's mechanism, and its "
    "composite form is not built.",
    alternative=(
        "Assess the score on the rows with a recorded treatment if it is missing completely at "
        "random, or fit the projection with model= declared."
    ),
    roadmap="X98",
)

#: Why the assessment refuses baseline strata, which the projection admits.
SCORE_STRATA_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "The score assessment fits one pooled fluctuation over every row, and its form with one "
    "block per baseline stratum is not built.",
    alternative="Declare the study without strata= to assess the score on every row.",
    roadmap="X98",
)


def _check_score_settings(estimator: Any) -> None:
    """Refuse the ATE fit's settings the score assessment cannot honour, before any learner."""
    spec = estimator.targeting_spec()
    for refused, refusal in (
        (int(estimator.repeats) > 1, SCORE_REPEATS_REFUSAL),
        (int(estimator.n_bootstrap) > 0, SCORE_BOOTSTRAP_REFUSAL),
        (
            estimator.cluster_variance == "jackknife" or estimator.replicate_variance == "refit",
            SCORE_REFIT_VARIANCE_REFUSAL,
        ),
        (bool(spec.target_weights), SCORE_TARGET_WEIGHTS_REFUSAL),
        (spec.stopping != "relative", SCORE_STOPPING_REFUSAL),
        (
            estimator.targeting_scheme != "pooled" or bool(estimator.cv_evaluation),
            SCORE_SCHEME_REFUSAL,
        ),
    ):
        if refused:
            raise CapabilityError.from_refusal(refusal)


#: Why a modifier must be an adjustment column (R6 of the P1 plan).
MODIFIER_ADJUSTMENT_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "Each modifier must be an adjustment column: the conditional effect given V is "
    "identified from the outcome regression given W only when V is part of W, and adding a "
    "column to W can break no unmeasured confounding.",
    alternative=(
        "Add the column to PointTreatment(adjustment=...) after checking that it is a "
        "baseline covariate."
    ),
)


_BOUNDS_HINT = "q_bounds=(lower, upper)"
_IN_SAMPLE_HINT = "cross_fit=False (this turns off cross-fitting)"

#: The longitudinal baselines, which a point-treatment conditional contrast refuses with the
#: record that names their longitudinal fit.
_BASELINE_METHODS = {
    cls._estimator: cls for cls in (SequentialGComputation, SequentialIPW, ParametricGFormula)
}


def _refuse_conditional_contrast(
    estimand: ConditionalContrast, design: PointTreatment, data: CausalData
) -> None:
    """Refuse what a conditional contrast cannot be identified or fitted on, before learners.

    A dose (R7-ct), strata beside an intermediate (R-int-strata) and a modifier outside the
    adjustment set (R6).  A
    declared basis is then evaluated on the rows, which checks the domains, the levels,
    the pair of arms and the rank of the Gram matrix, in every baseline stratum too
    (R7-strata-rank), without fitting anything.
    """
    refusal = effect_modification_data_refusal(data)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    outside = [c for c in estimand.modifiers.columns if c not in tuple(design.adjustment)]
    if outside:
        raise CapabilityError.from_refusal(
            replace(
                MODIFIER_ADJUSTMENT_REFUSAL,
                condition=f"{outside} are not adjustment columns. "
                f"{MODIFIER_ADJUSTMENT_REFUSAL.condition}",
            )
        )
    spec = _effect_modification_spec(estimand, data)
    if spec is not None:
        check_stratified_projection_rank(EffectModificationSet.evaluate(spec, data), data)


def _matches_registered_point_identification(
    actual: Identification,
    registered: Identification,
    identified: Any,
    data: CausalData,
    axis: str,
) -> bool:
    """Match a complete record against the one the registered design reconstructs."""
    functional = getattr(identified, "functional", None)
    study = getattr(identified, "_study", None)
    design = getattr(study, "design", None)
    if type(functional) is not BackdoorMeanContrast or type(design) is not PointTreatment:
        return False
    # Both calls sit inside the guard.  A tampered estimand reaches the narrowing as well
    # as the functional -- a controlled direct effect whose intermediate is not a number
    # raises from ``float(...)`` -- and an exception out of a provenance matcher is a
    # different failure from the refusal it is asked for.
    try:
        expected_functional = _point_functional(design, data, identified.estimand)
        expected_registered = TARGETS[expected_functional.target]
        if registered != expected_registered.identification or axis != expected_functional.axis:
            return False
        expected = _point_identification(registered, design, expected_functional)
    except (AttributeError, CapabilityError, DataError, KeyError, TypeError, ValueError):
        return False
    # ``actual == expected`` compares every field of the record, ``model_restrictions``
    # included, so a design-level restriction dropped or added after the fact is refused.
    return functional == expected_functional and actual == expected


_LONGITUDINAL_IDENTIFICATION = Identification(
    assumptions=(
        "consistency: each observed history equals the potential history under its "
        "realized regimen",
        "no interference: one unit's potential history does not depend on other units' regimens",
        "sequential exchangeability given the recorded history at every node",
        "sequential positivity for treatment and remaining under observation",
    ),
    required_nuisances=("sequential_outcome_regressions", "treatment_and_censoring_mechanisms"),
    dr_condition=(
        "the longitudinal remainder is a sum of stagewise products of outcome-regression "
        "and cumulative mechanism errors"
    ),
    references=("van der Laan & Gruber (2012)",),
)

#: The identification of a regimen set with a known policy node.  Positivity is required
#: wherever the plan puts mass, which at a policy node is every arm the policy can draw,
#: and the policy history excludes the current arm, so Assumption 2 of Díaz, Williams,
#: Hoffman and Schenck (2023) suffices.
_LONGITUDINAL_POLICY_IDENTIFICATION = Identification(
    assumptions=(
        *_LONGITUDINAL_IDENTIFICATION.assumptions[:3],
        "sequential positivity for treatment and remaining under observation, wherever a "
        "regimen or its known policy puts mass",
        "each policy density is known and fixed before the fit, and reads the history "
        "before its node but not the treatment at that node",
    ),
    required_nuisances=_LONGITUDINAL_IDENTIFICATION.required_nuisances,
    dr_condition=_LONGITUDINAL_IDENTIFICATION.dr_condition,
    references=(
        "van der Laan & Gruber (2012)",
        "Díaz, Williams, Hoffman & Schenck (2023)",
    ),
)


#: The identification of a regimen set with a :class:`~cleverly.longitudinal.Separable` plan.
#: Stensrud, Young, Didelez, Robins and Hernán (2022), Section 5.1 (arXiv:1901.09472v3): the
#: longitudinal conditions, the split of the treatment into a component for each cause, and
#: the dismissible-component conditions Delta 1 and Delta 2.
_LONGITUDINAL_SEPARABLE_IDENTIFICATION = Identification(
    assumptions=(
        *_LONGITUDINAL_IDENTIFICATION.assumptions,
        "separable components: the treatment splits into a component that acts on the event "
        "of interest and a component that acts on the competing event, and each could be set "
        "to its own level",
        "dismissible components (Delta 1 and Delta 2): the component for the competing event "
        "changes the event of interest only through the competing event, and the component "
        "for the event of interest changes the competing event only through the event of "
        "interest",
    ),
    required_nuisances=_LONGITUDINAL_IDENTIFICATION.required_nuisances,
    dr_condition=_LONGITUDINAL_IDENTIFICATION.dr_condition,
    references=(
        "van der Laan & Gruber (2012)",
        "Stensrud, Young, Didelez, Robins & Hernán (2022)",
    ),
)


#: The two readings of the longitudinal policy functional (X40 part (d)).  Díaz, Williams,
#: Hoffman and Schenck (2023), Theorem 1: under strong sequential randomization (Assumption 3)
#: the functional identifies the LMTP, and under standard sequential randomization
#: (Assumption 2) it identifies the LMTP-SI.  Williams and Díaz (2025) correct the software
#: paper's exchangeability to the strong form.
_LONGITUDINAL_MTP_INTERPRETATIONS = (
    Interpretation(
        label="modified treatment policy effect",
        meaning=(
            "the mean outcome had each node's natural dose a_t been replaced by "
            "d_t(a_t, h_t), with the history the earlier replacements produce"
        ),
        assumptions=(
            "strong sequential randomization: at every node, every common cause of the dose, "
            "the outcome, and the later covariates and doses is in the recorded history "
            "(Díaz et al. 2023, Assumption 3; the strong exchangeability of Williams & Díaz "
            "2025, A_t independent of Y(a_t, d_{t+1}(A_{t+1}(a_t), H_{t+1}(a_t))) given H_t)",
        ),
        references=(
            "Díaz, Williams, Hoffman & Schenck (2023), Theorem 1 (ii) and Assumption 3",
            "Williams & Díaz (2025)",
        ),
    ),
    Interpretation(
        label="stochastic intervention (LMTP-SI)",
        meaning=(
            "the mean outcome had each node's dose been drawn from the law of d_t(A_t, H_t) "
            "given the history"
        ),
        assumptions=(
            "standard sequential randomization: at every node, every common cause of the dose "
            "and the next covariates, which at the last node are the outcome, is in the "
            "recorded history (Díaz et al. 2023, Assumption 2)",
        ),
        references=("Díaz, Williams, Hoffman & Schenck (2023), Theorem 1 (i) and Assumption 2",),
    ),
)

#: The identification of a regimen set with a modified treatment policy node.  The shared
#: assumptions are what both readings of :data:`_LONGITUDINAL_MTP_INTERPRETATIONS` need,
#: and one line that names the exchangeability each reading adds.
_LONGITUDINAL_MTP_IDENTIFICATION = Identification(
    assumptions=(
        *_LONGITUDINAL_IDENTIFICATION.assumptions[:2],
        "sequential exchangeability in the form the chosen interpretation names: strong "
        "sequential randomization (Díaz et al. 2023, Assumption 3) for the modified "
        "treatment policy effect, or standard sequential randomization (Assumption 2) for "
        "the LMTP-SI of their Theorem 1 (i)",
        "positivity: the dose a policy assigns, d(a_t, h_t), lies in the support of A_t given "
        "h_t wherever a_t does (Díaz et al. 2023, Assumption 1, which Williams & Díaz 2025 "
        "leave unchanged), and so does remaining under observation",
        "each policy is known and fixed before the fit, or its cap is a declared tuner with a "
        "declared target, and on a continuous node it is piecewise smooth "
        "invertible (Assumption 4); a policy reads the history and the unit's own treatment "
        "at its node, and its earlier treatment columns stand for the intervened values",
    ),
    required_nuisances=_LONGITUDINAL_IDENTIFICATION.required_nuisances,
    dr_condition=(
        "the remainder is a sum over nodes of the products of the density ratio error and "
        "the outcome regression error (Díaz et al. 2023, Theorem 3), with bounded ratios"
    ),
    references=("Díaz, Williams, Hoffman & Schenck (2023)", "Williams & Díaz (2025)"),
    interpretations=_LONGITUDINAL_MTP_INTERPRETATIONS,
)


#: The identification of a regimen set with an odds tilt node.  Kennedy (2019), Theorem 1:
#: under consistency and exchangeability (Assumptions 1 and 2) the tilt is identified with
#: no treatment positivity at its nodes.  Under dropout, Kim, Kennedy and Naimi (2021) add
#: missingness at random (Assumption A2-M) and positivity of remaining under observation
#: (Assumption A3).  A label, rule or policy node beside a tilt keeps its own positivity.
_LONGITUDINAL_TILT_IDENTIFICATION = Identification(
    assumptions=(
        *_LONGITUDINAL_IDENTIFICATION.assumptions[:3],
        "no treatment positivity at a tilt node: the tilt keeps each arm's support "
        "(Kennedy 2019, Theorem 1). A label, rule or policy node needs positivity wherever "
        "its plan puts mass",
        "dropout is missing at random given the recorded history, and each unit at risk "
        "remains under observation with positive probability (Kim, Kennedy & Naimi 2021, "
        "Assumptions A2-M and A3)",
    ),
    required_nuisances=_LONGITUDINAL_IDENTIFICATION.required_nuisances,
    dr_condition=(
        "not doubly robust: at each tilt node the remainder holds the product of the "
        "treatment-mechanism error with the sum of the outcome-regression and "
        "treatment-mechanism errors (Kennedy 2019, Section 3.3 and Theorem 3)"
    ),
    references=("Kennedy (2019)", "Kim, Kennedy & Naimi (2021)"),
)


#: Why ``atmle`` does not fit a point-treatment design.
ATMLE_POINT_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "adaptive TMLE needs trial membership; declare TrialWithExternalData(source=).",
)

#: Why every method other than ``atmle`` is refused on the pooled design.
TRIAL_METHOD_REFUSAL = Refusal(
    RefusalReason.DIFFERENT_ESTIMAND,
    "this method reads the pooled rows as one population, and a trial pooled with external "
    "data identifies the trial's effect only.",
    alternative="Fit method='atmle'.",
)

#: Why :class:`TrialATE` needs the pooled design.
TRIAL_DESIGN_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "TrialATE needs the trial-membership column. Declare TrialWithExternalData(source=...).",
)

#: Why the pooled design identifies :class:`TrialATE` only.
TRIAL_ESTIMAND_REFUSAL = Refusal(
    RefusalReason.DIFFERENT_ESTIMAND,
    "A trial pooled with external data identifies the trial's effect, not a population "
    "effect of the external rows.",
    alternative="Request TrialATE(population='pooled') or TrialATE(population='trial').",
)

#: Why the pooled design has no ratio-scale effect.
TRIAL_RATIO_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "Only the difference scale is derived; the source gives no working model for a ratio.",
    alternative="Request TrialATE(population='pooled') or TrialATE(population='trial').",
    roadmap="F40",
)


def _trial_identification(
    population: TrialPopulation, design: TrialWithExternalData
) -> Identification:
    """The identification record of :class:`TrialATE` on the pooled design.

    A1 and A2 of arXiv:2405.07186v2, Sec 2.2, are claims about the trial and nothing is
    assumed about the external rows. The pooled average also needs A3, which the fit reports
    on after it runs.
    """
    assumptions = [
        "consistency: Y = Y^a when A = a",
        "no interference: one unit's potential outcome does not depend on other units' "
        "treatment assignments",
        "randomization in the trial: Y^a is independent of A given W among trial rows (S = 1) (A1)",
        "positivity in the trial: 0 < P(A = 1 | S = 1, W) < 1 almost surely (A2)",
    ]
    if population == "pooled":
        assumptions.append(
            "trial support: P(S = 1 | W) > 0 wherever the pooled covariates fall, so the "
            "trial's conditional effect is defined at every pooled row (A3); the fit reports "
            "the external rows' estimated P(S = 1 | W)"
        )
    if design.missingness is not None:
        assumptions.append(
            "outcomes missing at random in the trial (missingness= declared): whether Y is "
            "recorded is independent of Y given (W, A) among trial rows; nothing is assumed "
            "about why external outcomes are missing"
        )
    return Identification(
        assumptions=tuple(assumptions),
        required_nuisances=(
            OUTCOME_REGRESSION,
            TREATMENT_MECHANISM,
            TRIAL_MEMBERSHIP_MECHANISM,
            *((MISSINGNESS_MECHANISM,) if design.missingness is not None else ()),
        ),
        dr_condition=(
            "the remainder is a sum of products of nuisance errors; the interval covers the "
            "trial effect itself only when the selected working models approximate the "
            "conditional effect and the external bias well enough (the oracle-approximation "
            "condition of arXiv:2405.07186v2, Theorem 1)"
        ),
        references=(
            "van der Laan, Qiu, Tarp & van der Laan (2026), J. Causal Inference 14(1), "
            "doi:10.1515/jci-2024-0025; read as arXiv:2405.07186v2",
        ),
    )


#: Adaptive IPTW on a :class:`DoseResponseCurve`.
_DOSE_RESPONSE_IPTW_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "AdaptiveIPTW weights each row by the probability of its own treatment arm, and a "
    "continuous dose has no arms.",
)

#: The design refusals of :class:`DoseResponseCurve`, by design class.
_DOSE_RESPONSE_TRIAL_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "DoseResponseCurve is a curve over a continuous dose, and a trial pooled with external "
    "data compares two arms; it declares no dose.",
)


def _dose_response_design_refusal(design: Any, data: Any) -> Refusal | None:
    """The refusal of a design a :class:`DoseResponseCurve` cannot be identified on, or ``None``.

    Parameters
    ----------
    design : Any
        The study design.
    data : Any
        The study's validated data.

    Returns
    -------
    Refusal or None
        The record, or ``None`` on a point treatment with one continuous dose.
    """
    if isinstance(design, TrialWithExternalData):
        return _DOSE_RESPONSE_TRIAL_REFUSAL
    if isinstance(design, (LongitudinalTreatment, TimeToEvent, LongPanel)):
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "DoseResponseCurve is a curve over one continuous dose given once. A smoothed "
            f"curve over a dose in a {type(design).__name__} design is not implemented.",
            alternative=(
                "Declare PointTreatment(treatment_kind='continuous') with the dose given once."
            ),
            roadmap="X95",
        )
    assert isinstance(data, CausalData)
    if data.is_vector_treatment:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"DoseResponseCurve is a curve over one dose, and treatment {data.treatment_name!r} "
            "is a vector.",
            alternative=(
                "A vector design supports ModifiedTreatmentPolicy with "
                "policies=[JointPolicy(...), ...]."
            ),
        )
    if not data.is_continuous_treatment:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            "DoseResponseCurve is a curve over a continuous dose, and treatment "
            f"{data.treatment_name!r} is declared discrete.",
            alternative=(
                "Declare PointTreatment(treatment_kind='continuous'), or fit the levels as "
                "arms with CounterfactualMean()."
            ),
        )
    return None


def _dose_response_identification(design: PointTreatment, curve: DoseResponse) -> Identification:
    """The identification record of :class:`DoseResponseCurve` on a point treatment.

    The conditions are those ``docs/technical-reference/dose-response.md`` states under
    "Estimand" and "Influence function and remainder"; the record restates them.

    Parameters
    ----------
    design : PointTreatment
        The design, read for its strata and its treatment-mechanism subset.
    curve : DoseResponse
        The declaration.

    Returns
    -------
    Identification
        The assumptions, the nuisances, the remainder condition and the sources.
    """
    low, high = curve.support
    assumptions = [
        f"consistency: Y = Y^a when A = a, for every dose a in the declared interval D = "
        f"[{low:g}, {high:g}]",
        "no interference: one unit's potential outcome does not depend on other units' doses",
        "no unmeasured confounding: Y^a is independent of A given W for every dose a in D",
        "positivity over the dose interval: g(a | W) >= c > 0 for every dose a inside a "
        "declared pair's kernel, almost surely, so units at every covariate value receive "
        "doses near each declared dose",
        "the dose interval, the doses, the bandwidths and the kernel are declared without "
        "reading the data: an interval read from sample quantiles of the dose moves the "
        "target at boundary pairs by a term the interval omits",
        "each pair's target is the curve averaged over doses near a0 with the declared kernel "
        "weight, not the curve at a0; the two differ by O(h^2) where the curve is twice "
        "differentiable",
    ]
    if design.strata:
        assumptions.append(
            "each stratum's curve conditions on the baseline stratum V = v, and positivity "
            "holds within each stratum"
        )
    restrictions: list[str] = []
    if design.treatment_adjustment is not None and set(design.treatment_adjustment) != set(
        design.adjustment
    ):
        restrictions.append(treatment_mechanism_restriction(design.treatment_adjustment))
    return Identification(
        assumptions=tuple(assumptions),
        required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
        dr_condition=(
            "the remainder is the kernel-weighted integral of the density error times the "
            "outcome-regression error; the interval needs both consistent, with the product "
            "small next to the pair's standard error, about (nh)^(-1/2); with one inconsistent "
            "the estimate stays consistent and the interval is not claimed"
        ),
        references=(
            "Bibaut & van der Laan (2017), arXiv:1706.07408v2, Section 1.3",
            "Zheng & van der Laan (2011), Theorems 1 and 2",
        ),
        model_restrictions=tuple(restrictions),
    )


def _mediation_identification(
    design: MediatedTreatment,
    estimand: InterventionalMediation | NaturalMediation | IncrementalMediation,
) -> Identification:
    """The identification record of a mediation estimand on :class:`MediatedTreatment`.

    The conditions are those of Díaz, Hejazi, Rudolph and van der Laan (2021), Section 2, and
    the robustness statement is the corrected second-order remainder that
    ``tests/unit/test_remainder_mediation.py`` pins on a finite law.

    Parameters
    ----------
    design : MediatedTreatment
        The design.
    estimand : InterventionalMediation or NaturalMediation or IncrementalMediation
        The estimand.

    Returns
    -------
    Identification
        The assumptions, the nuisances, the remainder condition and the sources.
    """
    if isinstance(estimand, IncrementalMediation):
        return _incremental_mediation_identification(design)
    z = design.intermediate_confounder
    assumptions = [
        "consistency: the outcome, the mediators and the confounder equal their potential "
        "values under the treatment received, and the outcome its value under the received "
        "treatment and mediators",
        "no interference between units",
        "no unmeasured treatment-outcome confounding given W",
        "no unmeasured treatment-mediator confounding given W",
        "no unmeasured mediator-outcome confounding given the treatment, W"
        + ("" if z is None else f" and {z}"),
        "positivity: g(a | W) and P(A = a | M, W) are bounded away from zero at the treated "
        "and control levels"
        + ("" if z is None else f", and so is P({z} = z | A, M, W) at both levels"),
    ]
    if isinstance(estimand, NaturalMediation):
        assumptions.append(
            "cross-world independence: Y(a, m) is independent of M(a*) given W, for every "
            "a, a* and m, which no experiment can check"
        )
    return Identification(
        assumptions=tuple(assumptions),
        required_nuisances=(
            OUTCOME_REGRESSION,
            TREATMENT_MECHANISM,
            MEDIATED_TREATMENT_MECHANISM,
            *(() if z is None else (INTERMEDIATE_MECHANISM, MEDIATED_INTERMEDIATE_MECHANISM)),
            PSEUDO_REGRESSION,
        ),
        dr_condition=(
            "the remainder of each block is second order in the nuisance errors: the estimate "
            "is consistent when any one of g, q, h, r, b and the pseudo-regressions is wrong, "
            "and under the pairs g+h, g+r, q+h, q+r, h+r, h+p, r+p and b+p; the pairs g+q, "
            "g+b, g+p, q+b, q+p, h+b and r+b are not robust; the interval needs every "
            "product of errors below n^(-1/2)"
        ),
        references=(
            "Díaz, Hejazi, Rudolph & van der Laan (2021), arXiv:1912.09936v2, Sections 2-4",
            "Avin, Shpitser & Pearl (2005), for the natural effects under a confounder",
        ),
    )


def _incremental_mediation_identification(design: MediatedTreatment) -> Identification:
    """The identification record of :class:`IncrementalMediation` (Hejazi et al. 2023).

    The conditions are those of the paper's Section 2.3 and Theorem 2.1, with its Assumption
    A3 (positivity of the propensity and of the mediator law), and the robustness statement is
    the table ``tests/unit/test_remainder_mediation.py`` pins on a finite law (plan X5 2.5).
    """
    z = design.intermediate_confounder
    assumptions = [
        "consistency: the outcome, the mediators and the confounder equal their potential "
        "values under the treatment received, and the outcome its value under the received "
        "treatment and mediators",
        "no interference between units",
        "no unmeasured treatment-outcome confounding given W",
        "no unmeasured treatment-mediator confounding given W",
        "no unmeasured mediator-outcome confounding given the treatment, W"
        + ("" if z is None else f" and {z}"),
        "positivity (Assumption A3 of Hejazi et al. 2023): 0 < g(1 | W) < 1, and every "
        "mediator value with positive probability given W has positive probability given A"
        + ("" if z is None else f" and given A and {z}")
        + ", which bounds P(A = a | M, W) away from zero",
        "the interval needs the rate condition C4 of Theorem 4.1 of Hejazi et al. (2023) on "
        "the propensity error, which no study measures",
    ]
    return Identification(
        assumptions=tuple(assumptions),
        required_nuisances=(
            OUTCOME_REGRESSION,
            TREATMENT_MECHANISM,
            MEDIATED_TREATMENT_MECHANISM,
            *(() if z is None else (INTERMEDIATE_MECHANISM, MEDIATED_INTERMEDIATE_MECHANISM)),
            PSEUDO_REGRESSION,
        ),
        dr_condition=(
            "every configuration needs g: the estimate is consistent when any one of q, h, "
            "r, b and the pseudo-regressions is wrong with g right, and under the pairs q+h, "
            "q+r, h+r, h+p, r+p and b+p; a wrong g, and the pairs q+b, q+p, h+b and r+b, are "
            "not robust; the interval needs every product of errors below n^(-1/2)"
        ),
        references=(
            "Hejazi, Rudolph, van der Laan & Díaz (2023), Biostatistics 24(3), Sections 2-4",
        ),
    )


def _static_mediation_keys(result: MediationResult, levels: Any) -> dict[str, ParameterKey]:
    """The keys of a static mediation fit: each block's ``(a', a*)``, each effect's control."""
    treated, control = levels
    blocks = dict(
        zip(
            list(result.estimates)[:3],
            ((treated, treated), (treated, control), (control, control)),
            strict=True,
        )
    )
    return {
        name: ParameterKey(
            name,
            "mediation",
            axis="mediation",
            value=blocks.get(name),
            reference=None if name in blocks else control,
        )
        for name in result.estimates
    }


def _incremental_mediation_keys(result: MediationResult) -> dict[str, ParameterKey]:
    """The keys of an incremental mediation fit.

    A block's value is the intervention it draws treatment from (``"natural"`` for
    ``theta_{1,0}``) and, for ``theta_{2,delta}``, ``"<L>|natural mediator"``; an effect's
    value is its intervention and its reference the natural course.
    """
    labels = [item.name for item in result.interventions]
    values = {"ey_med_ipsi[natural]": "natural"}
    for label in labels:
        values[f"ey_med_ipsi[{label}]"] = label
        values[f"ey_med_ipsi[{label}|natural mediator]"] = f"{label}|natural mediator"
    keys = {}
    for name in result.estimates:
        if name in values:
            keys[name] = ParameterKey(name, "mediation", axis="mediation", value=values[name])
        else:
            label = name[name.index("[") + 1 : -1]
            keys[name] = ParameterKey(
                name, "mediation", axis="mediation", value=label, reference="natural"
            )
    return keys


@dataclass(frozen=True)
class ExplicitAdjustmentProvider:
    """Identify effects from declared adjustment sets or sequential histories.

    Parameters
    ----------
    name : str
        Provider name recorded in the identified effect.
    """

    name: str = "explicit-adjustment"

    def identify(self, study: CausalStudy, estimand: PointEstimand) -> IdentifiedEffect:
        """Bind a supported estimand to the design's observed-data functional.

        Parameters
        ----------
        study : CausalStudy
            Validated observed data and design.
        estimand : Estimand
            Typed causal quantity.

        Returns
        -------
        IdentifiedEffect
            Functional, assumptions, and method availability for the question.
        """
        design = study.design
        if isinstance(design, MediatedTreatment) or isinstance(estimand, MEDIATION_ESTIMANDS):
            return self._identify_mediation(study, estimand)
        if isinstance(estimand, DoseResponseCurve):
            return self._identify_dose_response(study, estimand)
        if isinstance(design, TrialWithExternalData):
            return self._identify_trial(study, estimand)
        if isinstance(estimand, TrialATE):
            raise CapabilityError.from_refusal(TRIAL_DESIGN_REFUSAL)
        if isinstance(design, TimeToEvent) and design.continuous:
            return self._identify_continuous(study, estimand)
        if isinstance(design, (LongitudinalTreatment, TimeToEvent, LongPanel)):
            return self._identify_longitudinal(study, estimand)
        return self._identify_point(study, estimand)

    def _identify_dose_response(
        self, study: CausalStudy, estimand: DoseResponseCurve
    ) -> IdentifiedEffect:
        """Bind a kernel-smoothed dose-response curve, refusing before any learner."""
        design = study.design
        data = study.data
        refusal = _dose_response_design_refusal(design, data)
        if refusal is not None:
            raise CapabilityError.from_refusal(refusal)
        assert isinstance(design, PointTreatment) and isinstance(data, CausalData)
        dose_response_preflight(data, estimand.curve)
        functional = BackdoorMeanContrast(
            outcome=design.outcome,
            treatment=design.treatment,
            adjustment=tuple(design.adjustment),
            target="dose_response",
            axis="dose_response",
            interventions=estimand.curve.pairs,
        )
        return IdentifiedEffect(
            estimand=estimand,
            functional=functional,
            identification=_dose_response_identification(design, estimand.curve),
            provider=self,
            _study=study,
        )

    def _identify_incremental_mediation(
        self, study: CausalStudy, estimand: IncrementalMediation
    ) -> IdentifiedEffect:
        """Bind an incremental mediation estimand, refusing a treatment that is not binary."""
        design = study.design
        data = study.data
        assert isinstance(design, MediatedTreatment) and isinstance(data, MediationData)
        if data.n_arms != 2:
            raise CapabilityError(
                f"incremental mediation effects multiply the odds of a binary treatment; "
                f"{data.treatment_name!r} has {data.n_arms} levels.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Identify InterventionalMediation(treated=, control=) instead.",
            )
        for item in estimand.interventions:
            item.factors(data.treatment_levels, subject=repr(data.treatment_name))
        functional = MediationFunctional(
            outcome=design.outcome,
            treatment=design.treatment,
            adjustment=tuple(design.adjustment),
            target="mediation",
            axis="mediation",
            reference=None,
            interventions=tuple(estimand.interventions),
            treatment_levels=tuple(data.treatment_levels),
            mediators=tuple(design.mediators),
            confounder=design.intermediate_confounder,
            functional="incremental",
            scale="difference",
            family=data.family,
        )
        return IdentifiedEffect(
            estimand=estimand,
            functional=functional,
            identification=_mediation_identification(design, estimand),
            provider=self,
            _study=study,
        )

    def _identify_mediation(self, study: CausalStudy, estimand: PointEstimand) -> IdentifiedEffect:
        """Bind a mediation estimand, redirecting any other pairing of design and estimand."""
        design = study.design
        if not isinstance(design, MediatedTreatment):
            raise CapabilityError(
                f"{type(estimand).__name__} is identified on a design that declares mediators, "
                f"and {type(design).__name__} declares none.",
                reason=RefusalReason.API_REDIRECTION,
                alternative=(
                    "Declare MediatedTreatment(outcome=, treatment=, mediators=, adjustment=)."
                ),
            )
        if isinstance(estimand, ControlledDirectEffect):
            raise CapabilityError(
                "ControlledDirectEffect holds one binary intermediate fixed, which "
                "PointTreatment(intermediate=) declares; MediatedTreatment identifies the "
                "interventional and natural effects.",
                reason=RefusalReason.API_REDIRECTION,
                alternative="Declare PointTreatment(intermediate=...).",
            )
        if not isinstance(estimand, MEDIATION_ESTIMANDS):
            raise CapabilityError(
                "MediatedTreatment identifies InterventionalMediation, NaturalMediation and "
                f"IncrementalMediation; "
                f"{type(estimand).__name__} reads no mediator.",
                reason=RefusalReason.API_REDIRECTION,
                alternative=f"Declare PointTreatment to estimate {type(estimand).__name__}.",
            )
        data = study.data
        assert isinstance(data, MediationData)
        if isinstance(estimand, IncrementalMediation):
            return self._identify_incremental_mediation(study, estimand)
        if isinstance(estimand, NaturalMediation) and data.has_confounder:
            raise CapabilityError(
                "a natural effect is not identified when a mediator-outcome confounder is "
                "affected by treatment (Avin, Shpitser and Pearl 2005); the interventional "
                "effects are.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Identify InterventionalMediation().",
            )
        for role in ("treated", "control"):
            level = getattr(estimand, role)
            if level not in data.treatment_levels:
                raise DataError(
                    f"{role}={level!r} is not a level of {data.treatment_name!r}; choose from "
                    f"{list(data.treatment_levels)}",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
        if estimand.scale == "ratio" and data.family != "binomial":
            raise CapabilityError(
                "the ratio scale needs a binary outcome.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Report the effects on scale='difference'.",
            )
        functional = MediationFunctional(
            outcome=design.outcome,
            treatment=design.treatment,
            adjustment=tuple(design.adjustment),
            target="mediation",
            axis="mediation",
            reference=estimand.control,
            interventions=(estimand.treated, estimand.control),
            treatment_levels=tuple(data.treatment_levels),
            mediators=tuple(design.mediators),
            confounder=design.intermediate_confounder,
            functional="natural" if isinstance(estimand, NaturalMediation) else "interventional",
            scale=estimand.scale,
            family=data.family,
        )
        return IdentifiedEffect(
            estimand=estimand,
            functional=functional,
            identification=_mediation_identification(design, estimand),
            provider=self,
            _study=study,
        )

    def _identify_continuous(self, study: CausalStudy, estimand: PointEstimand) -> IdentifiedEffect:
        """Bind two static arms and their target times on a continuous-time design."""
        design = study.design
        data = study.data
        assert isinstance(design, TimeToEvent) and isinstance(data, ContinuousSurvivalData)
        if not isinstance(estimand, (RegimeMean, RegimeContrast)):
            raise CapabilityError(
                f"{type(estimand).__name__} has no continuous-time form. "
                "TimeToEvent(grid='continuous') estimates the risks of two static arms "
                "(RegimeMean) and their contrasts (RegimeContrast) at declared times "
                "(roadmap X6).",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative="Declare grid= for the binned survival estimators.",
                roadmap="X6",
            )
        if not estimand.horizons:
            raise DataError(
                "TimeToEvent(grid='continuous') needs horizons=, the target times: there is "
                "no grid to default to"
            )
        arms = static_arms(estimand.regimens, np.unique(data.treatment))
        if estimand.reference is not None and estimand.reference not in arms:
            raise DataError(f"reference {estimand.reference!r} is not one of {list(arms)}")
        functional = BackdoorMeanContrast(
            outcome=design.outcome,
            treatment=(design.treatment,),
            adjustment=tuple(design.baseline),
            target=estimand.name,
            axis="regimen",
            reference=estimand.reference,
            interventions=arms,
            horizons=tuple(float(t) for t in estimand.horizons),
            longitudinal=True,
            history=((design.treatment, tuple(design.baseline)),),
            restricted_horizons=tuple(float(t) for t in estimand.restricted_horizons),
        )
        return IdentifiedEffect(
            estimand=estimand,
            functional=functional,
            identification=_LONGITUDINAL_IDENTIFICATION,
            provider=self,
            _study=study,
        )

    def _identify_trial(self, study: CausalStudy, estimand: PointEstimand) -> IdentifiedEffect:
        """Bind :class:`TrialATE` to the pooled design, and refuse every other estimand."""
        design = study.design
        data = study.data
        assert isinstance(design, TrialWithExternalData) and isinstance(data, CausalData)
        if isinstance(estimand, (RiskRatio, OddsRatio)):
            raise CapabilityError.from_refusal(TRIAL_RATIO_REFUSAL)
        if not isinstance(estimand, TrialATE):
            raise CapabilityError.from_refusal(TRIAL_ESTIMAND_REFUSAL)
        levels = tuple(data.treatment_levels)
        functional = BackdoorMeanContrast(
            outcome=design.outcome,
            treatment=design.treatment,
            adjustment=tuple(design.adjustment),
            target=f"ate_{estimand.population}",
            axis="trial",
            reference=levels[0],
            missingness=design.missingness,
            treatment_levels=levels,
        )
        return IdentifiedEffect(
            estimand=estimand,
            functional=functional,
            identification=_trial_identification(estimand.population, design),
            provider=self,
            _study=study,
        )

    def _identify_point(self, study: CausalStudy, estimand: PointEstimand) -> IdentifiedEffect:
        design = study.design
        assert isinstance(design, PointTreatment)
        data = study.data
        assert isinstance(data, CausalData)
        actual, target = _point_target(estimand, data)
        if (
            isinstance(actual, CounterfactualMean)
            and actual.treatment is not None
            and actual.treatment not in data.treatment_levels
        ):
            raise DataError(
                f"treatment {actual.treatment!r} is not available; "
                f"choose from {list(data.treatment_levels)}"
            )
        if target not in TARGETS:
            raise CapabilityError(
                f"{type(estimand).__name__} is not an evidenced point estimand",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if isinstance(actual, ConditionalContrast):
            # Before the generic design checks below, whose sentences name other remedies.
            _refuse_conditional_contrast(actual, design, data)
        if isinstance(actual, LEARNED_RULE_ESTIMANDS):
            # The rows of the learned-rule refusal table that the data decide, before the generic
            # axis and design checks below: their sentences name other remedies.
            refuse_learned_rule_composition(
                data, rule=actual.rule, optimal=isinstance(actual, OPTIMAL_RULE_ESTIMANDS)
            )
        # The kinds of the items are a property of the estimand, so they are checked before
        # the design.  Not in ``_point_functional``: the provenance matcher calls that inside
        # a ``try`` that reads a refusal as a mismatch.
        declared = _declared_interventions(actual)
        if declared is not None:
            field_name, kind = declared
            items = getattr(actual, field_name)
            holder = f"{type(actual).__name__}.{field_name}"
            # Refused rather than read: an iterator is empty after its first read, and
            # ``_point_functional`` and the provenance matcher each read the set again.
            problem = None
            if isinstance(items, Mapping):
                problem = (
                    "It is a mapping, and a point-treatment design reads no mapping key. Give "
                    "each item its name with name="
                )
            elif isinstance(items, Iterator):
                problem = (
                    f"It is an iterator, {type(items).__name__}, and an iterator is empty "
                    "after its first read"
                )
            elif (
                isinstance(items, (str, bytes))
                or getattr(items, "ndim", 1) == 0
                or not isinstance(items, Iterable)
            ):
                problem = f"It received one item, {items!r}. Write one item as a one-item tuple"
            if problem is not None:
                raise DataError(f"{holder} must be a sequence, such as a tuple. {problem}")
            if isinstance(actual, LEARNED_RULE_CONTRASTS):
                # The natural course is a comparator of the learned rule, not a regime, so it
                # leaves the set before the regime checks, which refuse it anywhere else.
                items, natural = split_natural_course(list(items), holder=holder)
                if natural is not None and actual.intermediate is not None:
                    raise CapabilityError.from_refusal(
                        natural_course_intermediate_refusal(
                            str(design.intermediate or "Z"),
                            holder=(
                                f"{type(actual).__name__}(intermediate={_level_repr(actual.intermediate)})"
                            ),
                            level=actual.intermediate,
                        )
                    )
            refuse_mixed_interventions(items, kind=kind, holder=holder)
        if data.has_missing_treatment:
            refusal = missing_treatment_design_refusal(
                data,
                target=target,
                axis=TARGETS[target].parameter_axis,
                intermediate=design.intermediate is not None,
            )
            if refusal is not None:
                raise refusal
        axis = TARGETS[target].parameter_axis
        # The rule is about the parameter *axis*, not about a list of target names.  Naming
        # targets refused `msm` -- whose axis is `msm`, indexed by working-model term, and
        # which the density-ratio path fits happily on a dose (tests/unit/test_continuous_msm.py)
        # -- while telling the caller it was "arm-indexed", which it is not.  A regime is a
        # density over arms and an incremental intervention tilts an odds, so those two stay
        # refused; both statements now come from the axis rather than from a spelling.
        if design.support == "vector" and axis != "policy":
            reason = (
                "MSMProjection projects the dose-response curve of one dose over a grid on "
                "that dose, and a vector has no one dose axis and no integration grid here"
                if axis == "msm"
                else f"it is indexed by {axis}, and such a treatment has no arms"
            )
            raise CapabilityError(
                f"treatment {design.treatment_name!r} is a vector with a continuous "
                f"component, and {type(actual).__name__} is refused: {reason}.",
                reason=(
                    RefusalReason.DIFFERENT_ESTIMAND
                    if axis in {"arm", "regime"}
                    else RefusalReason.INVALID_DECLARATION
                ),
                alternative=(
                    "A vector design supports ModifiedTreatmentPolicy and "
                    "ModifiedTreatmentPolicyEffect with policies=[JointPolicy(...), ...]."
                ),
            )
        if design.treatment_kind == "continuous" and axis not in {"policy", "msm"}:
            raise CapabilityError.from_refusal(_continuous_dose_refusal(actual, axis))
        if getattr(actual, "horizons", None) is not None:
            raise CapabilityError(
                f"{type(actual).__name__}(horizons=...) selects follow-up times from a "
                "sequential fit, and a point-treatment design has one time point; declare "
                "LongitudinalTreatment to ask that question",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if getattr(actual, "restricted_horizons", ()):
            raise CapabilityError(
                f"{type(actual).__name__}(restricted_horizons=...) asks for restricted means "
                "of a time to an event, and a point-treatment design has one outcome and no "
                "follow-up time; declare TimeToEvent to ask that question",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if (
            isinstance(actual, MSMProjection)
            and reads_numeric_levels(actual.model)
            and len(design.treatment_columns) > 1
        ):
            raise CapabilityError.from_refusal(
                tuple_level_refusal(f"treatment {design.treatment_name!r}")
            )
        if isinstance(actual, MSMProjection) and actual.regimens is not None:
            raise CapabilityError(
                "MSMProjection(regimens=...) projects over longitudinal regimen cells; on a "
                "point-treatment design the projection is over the declared arms or doses. "
                "Drop regimens=, or declare LongitudinalTreatment",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        reference = getattr(actual, "reference", None)
        if (
            reference is not None
            and _design_has_arms(design)
            and axis == "arm"
            and reference not in data.treatment_levels
        ):
            raise DataError(
                f"reference {reference!r} is not a treatment level; "
                f"available: {list(data.treatment_levels)}"
            )
        if isinstance(estimand, ControlledDirectEffect):
            if design.intermediate is None:
                raise CapabilityError(
                    "ControlledDirectEffect needs PointTreatment(intermediate=...)",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
            # The level is a value of the intermediate column; the data maps it onto the
            # 0/1 code the engine holds, and refuses a value the column does not take.
            data.intermediate_code(estimand.intermediate)
        elif isinstance(actual, LEARNED_RULE_ESTIMANDS) and (
            design.intermediate is not None or actual.intermediate is not None
        ):
            if design.intermediate is None:
                raise CapabilityError(
                    f"{type(actual).__name__}(intermediate={_level_repr(actual.intermediate)}) "
                    "holds an intermediate at a level, and this design declares none",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative=(
                        "Declare the column with PointTreatment(intermediate=...), or drop "
                        "intermediate= from the estimand."
                    ),
                )
            if actual.intermediate is None:
                raise CapabilityError(
                    f"{type(actual).__name__} on a design with PointTreatment(intermediate=...) "
                    "needs the level at which the intermediate is held: the fit learns one set "
                    "of rules per level, from the outcome regression at (a, z)",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative=(
                        f"Request {type(actual).__name__}"
                        f"(intermediate={_level_repr(data.intermediate_levels[0])}) or "
                        f"{type(actual).__name__}"
                        f"(intermediate={_level_repr(data.intermediate_levels[1])})."
                    ),
                )
        elif design.intermediate is not None:
            raise CapabilityError(
                "a design with intermediate= must identify ControlledDirectEffect explicitly",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if isinstance(actual, MSMProjection):
            refuse_continuous_msm_mechanisms(
                data, subject="MSMProjection", missingness="PointTreatment(missingness=...)"
            )
        # The estimand and the design decide these data conditions, so they refuse here.
        check_stratified_targets(
            data,
            incremental=isinstance(actual, (IncrementalMean, IncrementalEffect)),
            msm=actual.model if isinstance(actual, MSMProjection) else None,
        )

        functional = _point_functional(design, data, estimand)
        return IdentifiedEffect(
            estimand=estimand,
            functional=functional,
            identification=_point_identification(
                TARGETS[target].identification, design, functional
            ),
            provider=self,
            _study=study,
        )

    def _identify_longitudinal(
        self, study: CausalStudy, estimand: PointEstimand
    ) -> IdentifiedEffect:
        design = study.design
        assert isinstance(design, (LongitudinalTreatment, TimeToEvent, LongPanel))
        if isinstance(estimand, LEARNED_RULE_ESTIMANDS):
            raise CapabilityError(
                f"{type(estimand).__name__} is a point-treatment target. A learned "
                "regimen (X11 (b)) has no study estimand: CausalStudy.identify does not "
                "declare one (X11 (b2) in docs/roadmap.md).",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative=(
                    "LTMLE(regimens=LearnedRegimen()) from cleverly.longitudinal fits a learned "
                    "regimen at two or more nodes, and DynamicRegimen(..., rule_kind='known') a "
                    "fixed one."
                ),
                roadmap="X11",
            )
        if isinstance(estimand, (IncrementalMean, IncrementalEffect)):
            regimens: Any = _longitudinal_tilts(estimand)
            horizons = estimand.horizons
        elif isinstance(estimand, (RegimeMean, RegimeContrast, MSMProjection)):
            regimens = estimand.regimens
            horizons = estimand.horizons
        else:
            raise CapabilityError(
                f"{type(estimand).__name__} is not a longitudinal regimen functional",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if regimens is None:
            raise DataError("a longitudinal estimand must declare regimens")
        target = "msm_regimen" if isinstance(estimand, MSMProjection) else estimand.name
        data = study.data
        assert isinstance(data, LongitudinalData)
        if data.treatment_held:
            refuse_later_decisions(regimens, data.n_times)
        restricted: tuple[float, ...] = tuple(getattr(estimand, "restricted_horizons", ()))
        if restricted:
            # R-g2 and R-g3, from the held data before any learner.
            refuse_curve_functional(
                data, msm=False, what="restricted_horizons=", subject="this design"
            )
            for tau in restricted:
                restriction(tau, data.n_times, data.time_grid, "RMST")
        # The conditioning set of the treatment mechanism at each decision, in the column
        # order of ``LongitudinalData.history_design``: the covariate history up to that
        # node, then every earlier treatment.  A held design has one decision, at node 1.
        history = tuple(
            (node, (*data.history_names(time), *data.treatment_names[: time - 1]))
            for time, node in enumerate(data.treatment_names, start=1)
        )
        functional = BackdoorMeanContrast(
            outcome=design.outcome_role if isinstance(design, LongPanel) else design.outcome,
            treatment=tuple(data.treatment_names),
            adjustment=tuple(design.baseline),
            target=target,
            axis="regimen" if target != "msm_regimen" else "msm",
            reference=getattr(estimand, "reference", None),
            interventions=regimens,
            horizons=None if horizons is None else tuple(horizons),
            msm=estimand.model if isinstance(estimand, MSMProjection) else None,
            longitudinal=True,
            history=history,
            restricted_horizons=restricted,
        )
        identification = (
            _LONGITUDINAL_SEPARABLE_IDENTIFICATION
            if declares_separable(regimens)
            else _LONGITUDINAL_TILT_IDENTIFICATION
            if declares_tilt(regimens)
            else _LONGITUDINAL_MTP_IDENTIFICATION
            if declares_mtp(regimens)
            else _LONGITUDINAL_POLICY_IDENTIFICATION
            if declares_policy(regimens)
            else _LONGITUDINAL_IDENTIFICATION
        )
        markov_order = getattr(design, "markov_order", None)
        if markov_order is not None:
            identification = replace(
                identification,
                model_restrictions=(
                    *identification.model_restrictions,
                    markov_restriction(markov_order),
                ),
            )
        return IdentifiedEffect(
            estimand=estimand,
            functional=functional,
            identification=identification,
            provider=self,
            _study=study,
        )


def _longitudinal_tilts(estimand: IncrementalMean | IncrementalEffect) -> dict[str, Incremental]:
    """The plans of an incremental estimand on a longitudinal design, one per tilt.

    Each tilt sets every node, under its own ``name``, as ``IPSI([...])`` reads a sequence.
    """
    holder = f"{type(estimand).__name__}.interventions"
    items = estimand.interventions
    if isinstance(items, (Mapping, Iterator, str, bytes)) or not isinstance(items, Iterable):
        raise DataError(
            f"{holder} must be a sequence of Incremental, such as a tuple. It received "
            f"{type(items).__name__}"
        )
    items = tuple(items)
    refuse_mixed_interventions(items, kind="incremental", holder=holder)
    names = [item.name for item in items]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise DataError(
            f"two tilts share the name {repeated[0]!r}; a name labels a parameter, so give "
            "each Incremental its own name="
        )
    return {item.name: item for item in items}


#: Every design a :class:`CausalStudy` accepts.
#: Why ``assess_score`` and ``targeting_curve`` do not apply to a mediation effect.
_MEDIATION_CURVE_TOOLS_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "assess_score and targeting_curve rank rows by a score of the modifiers of a conditional "
    "contrast; a mediation effect is a marginal contrast of building blocks and has no "
    "modifiers, so neither applies to it.",
    alternative="Read the blocks and effects from estimate().",
)


StudyDesign = (
    PointTreatment
    | MediatedTreatment
    | LongitudinalTreatment
    | TimeToEvent
    | LongPanel
    | TrialWithExternalData
)


class CausalStudy:
    """Validate observed data against an immutable causal-study design.

    Parameters
    ----------
    data : dataframe, CausalData, or LongitudinalData
        Observed study data: a pandas (numpy- or Arrow-backed) or polars dataframe, or a
        pyarrow Table. The study copies the columns it reads, so a later edit of the frame
        does not change it.
    design : StudyDesign
        One of PointTreatment, MediatedTreatment, LongitudinalTreatment, TimeToEvent, LongPanel
        or TrialWithExternalData: the column roles and treatment-time structure.
    protocol : StudyProtocol or None
        Scientific study protocol. ``None`` records that no protocol was supplied.

    Attributes
    ----------
    data : CausalData or LongitudinalData
    design : PointTreatment, LongitudinalTreatment, TimeToEvent, LongPanel, or TrialWithExternalData
    protocol : StudyProtocol or None

    See Also
    --------
    PointTreatment : The design declaration for treatment given once.
    LongitudinalTreatment : The design declaration for time-varying treatment.
    TimeToEvent : The design declaration for one follow-up time and one event code per unit.
    LongPanel : The design declaration for one row per unit and decision time.
    IdentifiedEffect : What :meth:`identify` returns.

    Examples
    --------
    >>> from cleverly import ATE, CausalStudy, PointTreatment
    >>> from cleverly.datasets import make_linear_ate
    >>> frame, _ = make_linear_ate(n=40, seed=1)
    >>> study = CausalStudy(
    ...     frame,
    ...     design=PointTreatment(
    ...         outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
    ...     ),
    ... )
    >>> study.identify(ATE()).estimand.name
    'ate'
    """

    _protocol: StudyProtocol | None

    def __init__(
        self,
        data: Any,
        *,
        design: StudyDesign,
        protocol: StudyProtocol | None = None,
    ) -> None:
        if protocol is not None and not isinstance(protocol, StudyProtocol):
            raise MethodConfigurationError("protocol must be a StudyProtocol or None")
        # A repeated outcome is declared as a list, which the caller could still edit.
        design = own_copy(design, {})
        self._design = design
        self._data = design.prepare(data)
        self._protocol = protocol
        # The caller's columns that the design does not read, kept so that a fixed external
        # score can be read by IdentifiedEffect.assess_score.  The columns the design reads
        # are held once, in the prepared data, so a saved result stores the data once.
        self._source = _unused_columns(data, design)

    @property
    def design(self) -> StudyDesign:
        """Return the immutable study design."""
        return self._design

    @property
    def data(self) -> CausalData | LongitudinalData:
        """Return the validated internal data representation."""
        return self._data

    @property
    def protocol(self) -> StudyProtocol | None:
        """Return the scientific study protocol, if one was supplied."""
        return self._protocol

    def summary(self, *, detail: Detail = "short") -> Summary:
        """Return the printed summary of the study design and its data.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"short"`` prints the design, the data's size and the columns in each role.
            ``"full"`` also prints the study protocol's fields, or that there is none.

        Returns
        -------
        Summary
            A ``str`` whose text is the printed summary. Its ``header``, ``tables`` and
            ``notes`` hold the same facts as data, and a notebook renders it as HTML.
        """
        from ._summary._setup import study_summary

        return study_summary(self, detail)

    def __repr__(self) -> str:
        from ._summary._setup import study_repr

        return study_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def identify(
        self,
        estimand: PointEstimand,
        *,
        provider: IdentificationProvider | None = None,
    ) -> IdentifiedEffect:
        """Bind one typed estimand to an observed-data functional.

        Parameters
        ----------
        estimand : Estimand
            Typed causal quantity, such as ``ATE()``. String aliases are not accepted.
        provider : IdentificationProvider or None
            Identification strategy. ``None`` uses explicit adjustment or history.

        Returns
        -------
        IdentifiedEffect
            Question, functional, assumptions, and available methods before fitting.

        Raises
        ------
        CapabilityError
            If the estimand type or its composition with the design or the data is
            unsupported, or if a typed estimand holds an intervention of another kind.
        DataError
            If the estimand names a value that the data lack, or if the set of a point
            estimand is a mapping, an iterator, a string, or a single item.

        See Also
        --------
        IdentifiedEffect : The identified question returned by this method.
        CausalStudy.estimate : Identify and estimate in one call.

        Notes
        -----
        Pass a typed estimand such as ``ATE()``. String aliases are refused with a
        :class:`CapabilityError` so the failure identifies the required public object.

        Examples
        --------
        >>> from cleverly import ATE, CausalStudy, PointTreatment
        >>> from cleverly.datasets import make_linear_ate
        >>> frame, _ = make_linear_ate(n=40, seed=1)
        >>> study = CausalStudy(
        ...     frame,
        ...     design=PointTreatment(
        ...         outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
        ...     ),
        ... )
        >>> effect = study.identify(ATE(reference=0))
        >>> effect.estimand.reference
        0
        """
        if not isinstance(estimand, PointEstimand):
            raise CapabilityError(
                f"{estimand!r} is not a typed causal estimand.",
                reason=RefusalReason.API_REDIRECTION,
                alternative=(
                    "Pass one of the objects exported by cleverly, such as ATE()"
                    + (
                        f". For {estimand!r}, that is {_STRING_ESTIMANDS[estimand]}"
                        if isinstance(estimand, str) and estimand in _STRING_ESTIMANDS
                        else ""
                    )
                    + "."
                ),
            )
        # The effect keeps the estimand, and so does every result of it.
        estimand = own_copy(estimand, {})
        effect = (provider or ExplicitAdjustmentProvider()).identify(self, estimand)
        return replace(effect, protocol=self.protocol, _study=self)

    @overload
    def estimate(
        self,
        estimand: DoseResponseCurve,
        method: str | EstimationMethod | None = None,
        **overrides: Any,
    ) -> DoseResponseResult: ...

    @overload
    def estimate(
        self,
        estimand: InterventionalMediation | NaturalMediation | IncrementalMediation,
        method: str | EstimationMethod | None = None,
        **overrides: Any,
    ) -> MediationResult: ...

    @overload
    def estimate(
        self, estimand: PointEstimand, method: Literal["ep"] | EPMethod, **overrides: Any
    ) -> EffectCurveResult: ...

    @overload
    def estimate(
        self,
        estimand: PointEstimand,
        method: str | EstimationMethod | None = None,
        **overrides: Any,
    ) -> TMLEResult | LongitudinalResult | AdaptiveTMLEResult | ContinuousSurvivalResult: ...

    def estimate(
        self,
        estimand: PointEstimand,
        method: str | EstimationMethod | None = None,
        **overrides: Any,
    ) -> (
        TMLEResult
        | LongitudinalResult
        | EffectCurveResult
        | AdaptiveTMLEResult
        | DoseResponseResult
        | MediationResult
        | ContinuousSurvivalResult
    ):
        """Identify and estimate one causal quantity.

        Parameters
        ----------
        estimand : Estimand
            Typed causal quantity.
        method : str, EstimationMethod or None
            Named method or configured method object. ``None`` takes ``"atmle"`` on a
            :class:`TrialWithExternalData` design and ``"tmle"`` on every other design.
        **overrides : Any
            Method fields overridden for this fit.

        Returns
        -------
        TMLEResult, LongitudinalResult, EffectCurveResult, AdaptiveTMLEResult, \
DoseResponseResult, MediationResult or ContinuousSurvivalResult
            Fitted result for the declared design; an EP fit returns its curve, a trial
            pooled with external data returns an adaptive TMLE result, a
            :class:`DoseResponseCurve` returns the fitted curve, a mediation estimand
            returns a :class:`~cleverly.estimators.MediationResult`, and a
            :class:`TimeToEvent` design in continuous time returns a
            :class:`~cleverly.survival.ContinuousSurvivalResult`. Point, longitudinal,
            mediation and adaptive results satisfy :class:`CausalResult`; the dose-response,
            EP curve and continuous-survival results do not, and
            :doc:`/api/results-assessment` lists the surface each one has.
        """
        return self.identify(estimand).estimate(method=method, **overrides)

    def planned_fits(
        self,
        estimand: PointEstimand,
        method: str | EstimationMethod | None = None,
        **overrides: Any,
    ) -> PlannedFits:
        """Identify one causal quantity and count the model fits its estimate would make.

        The shortcut for ``study.identify(estimand).planned_fits(method, **overrides)``,
        beside :meth:`estimate`, so the same call previews a fit before it runs.

        Parameters
        ----------
        estimand : Estimand
            Typed causal quantity.
        method : str, EstimationMethod or None
            Named method or configured method object, as :meth:`estimate` takes it.
        **overrides : Any
            Method fields overridden for this fit.

        Returns
        -------
        PlannedFits
            One row per model and scope, with the fits and the candidate fits.
        """
        return self.identify(estimand).planned_fits(method=method, **overrides)


#: Study fingerprint -> the in-sample predictions of every effect curve fitted on those rows
#: in this process (R13 (i)).  Detection is best effort: the interval of an external score
#: rests on ``score_kind="external"``.
_FITTED_CURVES: dict[str, list[FloatArray]] = {}


@dataclass(frozen=True)
class IdentifiedEffect:  # numpydoc ignore=PR01
    """Bind an estimand to a functional and its identification assumptions.

    Parameters
    ----------
    estimand : Estimand
        Typed causal quantity.
    functional : BackdoorMeanContrast
        Normalized observed-data target.
    identification : Identification
        Assumptions, nuisance requirements, and remainder condition.
    provider : IdentificationProvider
        Provider that performed identification.
    protocol : StudyProtocol or None
        Scientific study protocol stamped by :class:`CausalStudy`.

    See Also
    --------
    CausalStudy.identify : What returns this object.
    MethodAvailability : One row of :meth:`available_methods`.
    cleverly.EstimationMethod : The configuration :meth:`estimate` accepts.

    Notes
    -----
    ``_study`` is the bound study, kept private because it is not part of the reported
    causal question.  An effect built without a study leaves it ``None``, and such an
    effect cannot be refitted.

    Examples
    --------
    :meth:`CausalStudy.identify` returns this object.  It carries the assumptions the
    estimate will rest on, and it is what an estimation method is passed to.

    >>> from cleverly import ATE, CausalStudy, PointTreatment
    >>> from cleverly.datasets import make_linear_ate
    >>> frame, _ = make_linear_ate(n=40, seed=1)
    >>> study = CausalStudy(
    ...     frame,
    ...     design=PointTreatment(
    ...         outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
    ...     ),
    ... )
    >>> effect = study.identify(ATE())
    >>> effect.estimand.name
    'ate'
    >>> sorted(method.name for method in effect.available_methods())[:2]
    ['adaptive_iptw', 'atmle']
    """

    estimand: PointEstimand
    functional: BackdoorMeanContrast
    identification: Identification
    provider: IdentificationProvider
    protocol: StudyProtocol | None = None
    _study: CausalStudy | None = field(repr=False, compare=False, default=None)

    def _study_fingerprint(self) -> str | None:
        """The digest of the study's rows, which the curve registry is keyed by."""
        if self._study is None or not isinstance(self._study.data, CausalData):
            return None
        data = self._study.data
        return fingerprint_array(
            np.asarray(data.outcome), np.asarray(data.treatment), np.asarray(data.covariates)
        )

    def _register_curve(self, in_sample: FloatArray) -> None:
        """Record the in-sample predictions of a curve fitted on this study's rows.

        The registry is keyed by the study fingerprint, so a later ``identify`` of the same
        rows, through this study or another built on the same data, sees the curve too.
        :meth:`assess_score` refuses a score that matches one (R13 (i)): a curve fitted on
        these rows is not an external score.
        """
        key = self._study_fingerprint()
        if key is not None:
            _FITTED_CURVES.setdefault(key, []).append(np.asarray(in_sample, dtype=float).copy())

    @property
    def _curves(self) -> list[FloatArray]:
        """The in-sample curves registered under this study's fingerprint."""
        key = self._study_fingerprint()
        return [] if key is None else list(_FITTED_CURVES.get(key, ()))

    def _external_score(
        self, column: str, computed_from: Sequence[str] | None, score_kind: str | None
    ) -> FloatArray:
        """Check a calibration score on the rows that carry weight."""
        assert self._study is not None
        data = self._study.data
        assert isinstance(data, CausalData)
        return self._external_score_on(
            column, computed_from, score_kind, np.asarray(data.weights) > 0
        )

    def _external_score_on(
        self,
        column: str,
        computed_from: Sequence[str] | None,
        score_kind: str | None,
        on: np.ndarray | slice,
    ) -> FloatArray:
        """A study column declared as an external score, after the three R13 checks.

        The column must be declared ``score_kind="external"`` (R13 (iii)), computed from
        adjustment columns (R13 (ii)), and match no curve fitted on these rows, nor carry the
        ``effect_curve:`` prefix (R13 (i)).  :meth:`assess_score` and
        :meth:`targeting_curve` read every score through here.
        """
        from .effect_curves import PREDICTION_PREFIX

        assert self._study is not None
        _require_string_labels([column], "the score column names")
        if score_kind != "external":
            raise CapabilityError.from_refusal(SCORE_KIND_REFUSAL)
        adjustment = tuple(getattr(self._study.design, "adjustment", ()))
        if (
            computed_from is None
            or isinstance(computed_from, str)
            or not set(computed_from) <= set(adjustment)
        ):
            raise CapabilityError.from_refusal(SCORE_INPUTS_REFUSAL)
        data = self._study.data
        assert isinstance(data, CausalData)
        source = None if self._study._source is None else as_frame(self._study._source)
        if source is not None and column in source.columns:
            score = numeric_column(source, column, "score")
        else:
            score = _design_score(self._study.design, data, column)
        if score.shape[0] != data.n or not np.all(np.isfinite(score)):
            raise DataError(f"the score column {column!r} must hold one finite value per study row")
        if column.startswith(PREDICTION_PREFIX) or any(
            np.allclose(score[on], curve[on])
            for curve in self._curves
            if curve.shape == score.shape
        ):
            raise CapabilityError.from_refusal(SCORE_IN_SAMPLE_REFUSAL)
        return np.asarray(score, dtype=float)

    def assess_score(
        self,
        column: str,
        *,
        computed_from: Sequence[str] | None = None,
        score_kind: str | None = None,
        compare: str | None = None,
        compare_computed_from: Sequence[str] | None = None,
        scale: str | None = None,
        alpha: float = 0.05,
        **overrides: Any,
    ) -> Any:
        """Assess a fixed external score of the modifiers, or compare two, with intervals.

        The score ``s`` is a column of the study's data that was computed from adjustment
        columns by a rule fitted on other rows.  Two parameters are estimated, each with a
        Wald interval.  The risk difference compares the score's risk with that of the
        best constant, the ATE: on the difference scale
        :math:`E[s^2] - 2E[s\\tau] + ATE^2`, which is negative when the score predicts
        the conditional effect better than the constant does.  The calibration is the
        projection of the conditional contrast onto ``(1, s)``: a slope of 1 and an
        intercept of 0 say the score is calibrated.

        With ``compare=``, a second external score is assessed on the same rows, and the
        paired risk difference ``risk_difference[<column> - <compare>]`` is the risk of
        ``column`` minus that of ``compare``.  On the difference scale it is the difference of
        the two scores' mean squared errors for the conditional effect, so a negative value
        says ``column`` predicts it better.  Its interval covers that difference for this one
        pair, named before the fit; it does not cover the best of several pairs tried.

        Every estimate is a TMLE: one pooled fluctuation of the cross-fitted outcome regression
        of an ATE fit along the span of the scores' columns, and a substitution from the
        targeted fit, with the influence curves of
        ``docs/technical-reference/conditional-effects.md``.  The column's own rows can differ
        slightly with and without ``compare=``, because the span grows; both are valid.

        The interval rests on ``score_kind="external"``, a declaration no code can check:
        a score fitted on these rows is a regression on an estimated index.  A column whose
        values match a curve fitted from this effect, or whose name carries the
        ``effect_curve:`` prefix, is refused as a best-effort check.

        Parameters
        ----------
        column : str
            The score column in the study's data.
        computed_from : sequence of str
            The adjustment columns the score was computed from.
        score_kind : {"external"}
            The declaration that the scores were fitted on other rows.
        compare : str or None
            A second external score to compare with ``column`` on the same rows.
        compare_computed_from : sequence of str or None
            The adjustment columns ``compare`` was computed from.
        scale : {"difference", "log_ratio"} or None
            The scale the scores predict.  ``None`` takes the estimand's.
        alpha : float
            The intervals hold at ``1 - alpha``.
        **overrides : Any
            Settings of the ATE fit, as :meth:`estimate` takes them.

        Returns
        -------
        ScoreAssessment
            ``risk_difference``, ``calibration[(intercept)]`` and ``calibration[<column>]``;
            with ``compare=``, also the paired row, and the second score's parameters in
            ``compared``.

        Raises
        ------
        CapabilityError
            If the estimand is not a :class:`ConditionalContrast`, a score is not declared
            external (R13), ``compare=`` names several columns, or the ATE fit repeats its
            split, bootstraps, weights its targeting, declares a stopping rule, or targets by
            fold.
        DataError
            If a score is missing or nonfinite on any row, or constant up to rounding or outside
            the numerical range on rows of positive weight. Also if ``compare=`` repeats the score
            on those rows, the loss difference is constant, or the fit loses too much of the
            difference to estimate the paired risk reliably.

        See Also
        --------
        targeting_curve : How much treating by a score first gains over treating at random.
        cleverly.effect_curves.ScoreAssessment : The result.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly import CausalStudy, ConditionalContrast, PointTreatment
        >>> from cleverly.bases import Modifiers
        >>> rng = np.random.default_rng(0)
        >>> n = 500
        >>> w1, w2 = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
        >>> a = rng.binomial(1, 0.5, n)
        >>> y = w2 + a * (1 + w1) + rng.normal(0, 0.5, n)
        >>> frame = pd.DataFrame({"Y": y, "A": a, "W1": w1, "W2": w2})
        >>> frame["S"], frame["S0"] = 1 + w1, 1 + w2
        >>> study = CausalStudy(
        ...     frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
        ... )
        >>> effect = study.identify(ConditionalContrast(Modifiers(["W1"])))
        >>> check = effect.assess_score(
        ...     "S",
        ...     computed_from=["W1"],
        ...     score_kind="external",
        ...     compare="S0",
        ...     compare_computed_from=["W2"],
        ...     random_state=0,
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(),
        ...     outcome_by_arm=True,
        ...     q_bounds=(-5.0, 6.0),
        ... )
        >>> bool(check["risk_difference[S - S0]"].psi < 0)
        True
        >>> [score for score, _, _ in check.rows()]
        ['S', 'S', 'S', 'S0', 'S0', 'S0', 'S - S0']
        """
        assessment, _, _ = self._assess_score_with_fit(
            column,
            computed_from=computed_from,
            score_kind=score_kind,
            compare=compare,
            compare_computed_from=compare_computed_from,
            scale=scale,
            alpha=alpha,
            **overrides,
        )
        return assessment

    def _assess_score_with_fit(
        self,
        column: str,
        *,
        computed_from: Sequence[str] | None,
        score_kind: str | None,
        compare: str | None,
        compare_computed_from: Sequence[str] | None,
        scale: str | None,
        alpha: float,
        **overrides: Any,
    ) -> tuple[Any, Any, Any]:
        """:meth:`assess_score`, with the ATE fit it targeted and the rows it read.

        The ``score-assessment`` study reads the fit's initial arm regressions for its
        one-step and plug-in columns without fitting twice.
        """
        from .effect_curves import score_assessment
        from .effect_modification import _resolve_pair, log_ratio_scale_refusal

        estimand = self.estimand
        if isinstance(estimand, ControlledDirectEffect):
            raise CapabilityError.from_refusal(CDE_CURVE_TOOLS_REFUSAL)
        if isinstance(estimand, MEDIATION_ESTIMANDS):
            raise CapabilityError.from_refusal(_MEDIATION_CURVE_TOOLS_REFUSAL)
        if not isinstance(estimand, ConditionalContrast) or self._study is None:
            raise CapabilityError(
                "assess_score assesses a score of the modifiers of a ConditionalContrast "
                "bound to a study.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Identify ConditionalContrast(modifiers=...) on a CausalStudy.",
            )
        data = self._study.data
        assert isinstance(data, CausalData)
        scores = {column: self._external_score(column, computed_from, score_kind)}
        if compare is not None:
            if not isinstance(compare, str):
                if not isinstance(compare, Sequence):
                    raise DataError(f"compare= takes one column name as a string; got {compare!r}.")
                if len(compare) < 2:
                    raise DataError(
                        f"compare= takes one column name; got {list(compare)!r}. Pass the "
                        "column itself."
                    )
                raise CapabilityError.from_refusal(SCORE_MANY_REFUSAL)
            if compare == column:
                raise DataError("compare= names the same column as the score")
            scores[compare] = self._external_score(compare, compare_computed_from, score_kind)
            on = np.asarray(data.weights) > 0
            if np.array_equal(scores[column][on], scores[compare][on]):
                raise DataError(
                    f"the score column {column!r} and the compare= column {compare!r} hold the "
                    "same value on every row that has a weight, so their risk difference is 0 "
                    "with no spread"
                )
        if data.has_missing_treatment:
            raise CapabilityError.from_refusal(SCORE_MISSING_TREATMENT_REFUSAL)
        if data.has_strata:
            raise CapabilityError.from_refusal(SCORE_STRATA_REFUSAL)
        chosen = estimand.scale if scale is None else scale
        if chosen not in ("difference", "log_ratio"):
            raise DataError(f"scale must be 'difference' or 'log_ratio'; got {chosen!r}")
        pair = _resolve_pair(
            EffectModification(
                Constant(),
                estimand.modifiers,
                chosen,  # type: ignore[arg-type]
                treatment=estimand.treatment,
                reference=estimand.reference,
            ),
            data,
        )
        kwargs = TMLEMethod().with_overrides(**overrides).estimator_kwargs()
        refusal = log_ratio_scale_refusal(data, chosen, kwargs.get("q_bounds"))
        if refusal is not None:
            raise CapabilityError.from_refusal(refusal)
        kwargs.update({"estimands": ("ate",), "reference": pair[1]})
        estimator = TMLE(**kwargs)
        _check_score_settings(estimator)
        fit = estimator.fit(data).single()
        return score_assessment(fit, data, scores, scale=chosen, pair=pair, alpha=alpha), fit, data

    def targeting_curve(
        self,
        column: str,
        *,
        computed_from: Sequence[str] | None = None,
        score_kind: str | None = None,
        compare: str | None = None,
        compare_computed_from: Sequence[str] | None = None,
        grid: Sequence[float] | None = None,
        groups: int | Sequence[float] | None = 5,
        n_half_samples: int = 2000,
        alpha: float = 0.05,
        random_state: int | None = None,
        max_memory_bytes: int | None = None,
        **overrides: Any,
    ) -> Any:
        """How much treating by an external priority score first gains over treating at random.

        The score is a column of the study's data computed from adjustment columns by a rule
        fitted on other rows, as :meth:`assess_score` takes it.  The curve ranks the rows by
        the score and estimates, at each treated fraction ``q`` of the grid, the targeting
        operator characteristic ``TOC(q)`` (the mean effect among the top fraction minus the
        average effect) and the cumulative gain ``G(q) = q * (TOC(q) + ATE)``, with the two
        areas AUTOC and Qini and the effect within each group of ranks.  Every estimate is a
        TMLE from the cross-fitted nuisances of one ATE fit, on the difference scale whatever
        the score's scale, with a half-sample bootstrap interval and a sup-t band over the grid
        (``docs/technical-reference/conditional-effects.md``).

        Parameters
        ----------
        column : str
            The score column; higher values are treated first.
        computed_from : sequence of str
            The adjustment columns the score was computed from.
        score_kind : {"external"}
            The declaration that the score was fitted on other rows.
        compare : str or None
            A second external score to compare on the same rows and the same draws.
        compare_computed_from : sequence of str or None
            The adjustment columns ``compare`` was computed from.
        grid : sequence of float or None
            Treated fractions in ``(0, 1]``, increasing; ``0.1, 0.2, ..., 1.0`` when omitted.
        groups : int, sequence of float or None
            Group effects: a number of equal groups, or their upper edges, which must lie on
            the grid; ``None`` for none.
        n_half_samples : int
            Half-sample bootstrap draws.
        alpha : float
            The intervals hold at ``1 - alpha``, and the band jointly over the grid.
        random_state : int or None
            Seed of the ATE fit's folds and of the draws.
        max_memory_bytes : int or None
            The most memory the half-sample draws may add above the arrays already held, in
            bytes; ``None`` uses the memory available now.  The draws run in blocks sized to
            it, and a request whose setup, outputs and one draw would exceed it is refused
            before the ATE fit.
            It bounds the draws only, not the ATE fit, and never lowers ``n_half_samples``.
        **overrides : Any
            Settings of the ATE fit, as :meth:`estimate` takes them.

        Returns
        -------
        TargetingCurve
            The curve.

        Raises
        ------
        CapabilityError
            If the estimand is not a :class:`ConditionalContrast` bound to a study, a score is
            not declared external (R13), or the fit repeats its cross-fitting split, targets
            by fold, evaluates by fold or bootstraps.
        MethodConfigurationError
            If one half-sample draw at a time is predicted to exceed the memory budget.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly import CausalStudy, ConditionalContrast, PointTreatment
        >>> from cleverly.bases import Modifiers
        >>> rng = np.random.default_rng(0)
        >>> n = 500
        >>> w1, w2 = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
        >>> a = rng.binomial(1, 0.5, n)
        >>> y = w2 + a * (1 + w1) + rng.normal(0, 0.5, n)
        >>> frame = pd.DataFrame({"Y": y, "A": a, "W1": w1, "W2": w2, "S": w1})
        >>> study = CausalStudy(
        ...     frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
        ... )
        >>> effect = study.identify(ConditionalContrast(Modifiers(["W1"])))
        >>> curve = effect.targeting_curve(
        ...     "S",
        ...     computed_from=["W1"],
        ...     score_kind="external",
        ...     n_half_samples=200,
        ...     random_state=0,
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(),
        ...     outcome_by_arm=True,
        ...     q_bounds=(-5.0, 6.0),
        ... )
        >>> bool(curve.area("autoc")["estimate"] > 0)
        True
        >>> [round(q, 1) for q in curve.grid][:3]
        [0.1, 0.2, 0.3]
        """
        from .effect_modification import _resolve_pair
        from .estimators import _memory as point_memory
        from .targeting_curves import (
            TARGETING_REPEATS_REFUSAL,
            check_draw_memory,
            check_grid,
            check_groups,
            check_targeting_settings,
            targeting_fit,
        )

        estimand = self.estimand
        if isinstance(estimand, ControlledDirectEffect):
            raise CapabilityError.from_refusal(CDE_CURVE_TOOLS_REFUSAL)
        if isinstance(estimand, MEDIATION_ESTIMANDS):
            raise CapabilityError.from_refusal(_MEDIATION_CURVE_TOOLS_REFUSAL)
        if not isinstance(estimand, ConditionalContrast) or self._study is None:
            raise CapabilityError(
                "targeting_curve ranks the rows by a score of the modifiers of a "
                "ConditionalContrast bound to a study.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Identify ConditionalContrast(modifiers=...) on a CausalStudy.",
            )
        scores = {column: self._external_score_on(column, computed_from, score_kind, slice(None))}
        if compare is not None:
            if compare == column:
                raise DataError("compare= names the same column as the score")
            scores[compare] = self._external_score_on(
                compare, compare_computed_from, score_kind, slice(None)
            )
        data = self._study.data
        assert isinstance(data, CausalData)
        if data.replicates is not None:
            # Before the ATE fit: the half-sample draws cannot read the design (X2).
            from .inference.replicate import TARGETING_CURVE_REFUSAL

            raise CapabilityError(refusal=TARGETING_CURVE_REFUSAL)
        pair = _resolve_pair(
            EffectModification(
                Constant(),
                estimand.modifiers,
                "difference",
                treatment=estimand.treatment,
                reference=estimand.reference,
            ),
            data,
        )
        kwargs = TMLEMethod().with_overrides(**overrides).estimator_kwargs()
        if int(kwargs.get("repeats", 1)) > 1:
            raise CapabilityError(refusal=TARGETING_REPEATS_REFUSAL)
        kwargs.update({"estimands": ("ate",), "reference": pair[1]})
        if random_state is not None:
            kwargs["random_state"] = random_state
        estimator = TMLE(**kwargs)
        check_targeting_settings(estimator)
        grid_ = check_grid(grid)
        check_draw_memory(
            n=data.n,
            units=data.n if data.cluster is None else int(np.unique(data.cluster).size),
            blocks=max(int(np.unique(np.asarray(values)).size) for values in scores.values()),
            scores=len(scores),
            draws=int(n_half_samples),
            grid=grid_,
            edges=check_groups(groups, grid_),
            max_memory_bytes=max_memory_bytes,
        )
        # The diagnostic's budget governs its ATE fit, so the point check does not run on it.
        with point_memory.suppressed():
            fit = estimator.fit(data).single()
        return targeting_fit(
            fit,
            data,
            scores,
            pair=pair,
            grid=grid,
            groups=groups,
            n_half_samples=n_half_samples,
            alpha=alpha,
            random_state=random_state,
            route="external",
            max_memory_bytes=max_memory_bytes,
        )

    def available_methods(self) -> MethodAvailabilities:
        """Report estimation methods available for this functional.

        Returns
        -------
        MethodAvailabilities
            A tuple of one capability record for each named method, including refusal
            reasons. Its ``summary()`` prints the methods as a table and ``to_frame()``
            returns them as a dataframe.

        Notes
        -----
        The result includes unavailable methods and their refusal reasons. It checks
        declared designs, including sampling corrections and fixed continuous doses.
        The preview can still reject a configuration or a realized split. Failures that
        depend on a fitted model can only be detected during fitting.

        ``available`` is per method name. A configuration of an available method can still
        refuse before any learner. On a design that admits :class:`LearnedRuleValue`
        and the method, the default ``TMLEMethod()`` fits the stacked report when the
        outcome scale is fixed.
        Declare bounds for a continuous outcome. With the same scale,
        ``TMLEMethod(cross_fitting=CrossFitting(fold_evaluation=True))`` fits the
        fold-evaluated report; ``CrossFitting(enabled=False)`` fits the value of the one rule
        learned on every row, a different target.
        """
        records = self._listed_methods()
        # Table output comes back in the study's backend (X147-F9).
        return MethodAvailabilities(
            self._design_methods(records), question=records.question, backend=self._output_backend()
        )

    def _design_methods(self, records: MethodAvailabilities) -> tuple[MethodAvailability, ...]:
        """Refine the public listing without moving engine checks ahead of option validation."""
        from .estimators import ctmle, drtmle
        from .estimators.tmle import _adaptive_replicate_refusal, _incremental_pool_refusal
        from .estimators.two_phase import _sampling_design_refusal
        from .longitudinal.estimator import _baseline_replicate_refusal, _needs_outcome_bounds

        data = getattr(self._study, "data", None)
        family_refusal = None
        if isinstance(data, CausalData) and self.functional.axis == "arm":
            from .targets import resolve_estimands

            try:
                resolve_estimands((self.functional.target,), data.family, data.n_arms)
            except CapabilityError as exc:
                family_refusal = exc.refusal
        projection = self.functional.effect_modification
        support = None
        if isinstance(data, CausalData) and self.functional.axis == "effect_modification":
            from .effect_modification import _log_ratio_support_refusal

            # EP can estimate the curve without a fixed projection model.
            contrast = _unwrapped_contrast(self.estimand)
            assert isinstance(contrast, ConditionalContrast)
            support = _log_ratio_support_refusal(data, contrast.scale)
        fixed = gformula_refusal = None
        if isinstance(data, LongitudinalData) and not declares_separable(
            self.functional.interventions
        ):
            from .longitudinal.estimator import _check_gformula_plans
            from .longitudinal.regimen import refuse_continuous_assignments, resolve_regimens

            regimens: tuple[Any, ...] = ()
            # Malformed declarations belong to the planner.
            with suppress(CapabilityError, DataError):
                regimens = resolve_regimens(
                    self.functional.interventions,
                    data.n_decisions,
                    held_nodes=data.n_times if data.treatment_held else None,
                )
            if data.has_continuous_node and self.functional.axis == "regimen":
                try:
                    for regimen in regimens:
                        refuse_continuous_assignments(regimen, data)
                except CapabilityError as exc:
                    if exc.refusal.reason == RefusalReason.DIFFERENT_ESTIMAND:
                        fixed = exc.refusal
                except DataError:
                    pass
            try:
                _check_gformula_plans(data, [SimpleNamespace(regimen=item) for item in regimens])
            except CapabilityError as exc:
                gformula_refusal = exc.refusal
            if any(data.node_kind(time) == "mixed" for time in range(1, data.n_times + 1)):
                gformula_refusal = gformula_refusal or GFORMULA_MIXED_NODE_REFUSAL

        # Neither a training fold nor a pair of folds can supply a response
        # class absent from the entire treatment-recorded sample.
        no_nonrespondent = (
            isinstance(data, CausalData)
            and data.has_missing_treatment
            and data.has_missing_outcome
            and not np.any(ctmle._recorded_nonrespondents(data.treatment_recorded, data.observed))
        )
        result = []
        for row in records:
            refusal = None
            if row.available:
                if isinstance(data, CausalData):
                    refusal = _sampling_design_refusal(
                        data,
                        ordinary=row.name == "tmle",
                        estimands=(self.functional.target,),
                        axis=self.functional.axis,
                    ) or _adaptive_replicate_refusal(data, row.name)
                    if refusal is None and row.name == "tmle" and self.functional.axis == "ipsi":
                        refusal = _incremental_pool_refusal(data)
                    if refusal is None and row.name == "collaborative_tmle":
                        # Projections and composite indicators require per-arm OAT.
                        oat_only = projection is not None or data.has_missing_treatment
                        if data.has_missing_treatment and family_refusal:
                            # The composite preflight resolves the arm estimands first.
                            refusal = family_refusal
                        elif (
                            family_refusal
                            or oat_only
                            or ctmle._stratified_derivative(data, "derivative")
                        ):
                            refusal = ctmle._cluster_refusal(
                                data,
                                "oat"
                                if data.has_missing_treatment
                                else CollaborativeTMLEMethod.strategy,
                                (self.functional.target,),
                                projection,
                            )
                        if refusal is None and oat_only:
                            refusal = ctmle._oat_pool_refusal(data)
                            if refusal is None and no_nonrespondent:
                                refusal = ctmle._NO_NONRESPONDENT_REFUSAL
                    if refusal is None and data.has_intermediate:
                        if row.name == "drtmle":
                            refusal = drtmle._INTERMEDIATE_REFUSAL
                        elif row.name == "collaborative_tmle":
                            refusal = ctmle._INTERMEDIATE_REFUSAL
                    refusal = refusal or family_refusal or support
                elif isinstance(data, LongitudinalData):
                    if row.name in {"tmle", "sdr", "ipsi", "gcomp", "ipw"}:
                        refusal = fixed
                    if row.name in _BASELINE_METHODS:
                        refusal = (
                            _baseline_replicate_refusal(
                                data, row.name, _BASELINE_METHODS[row.name].__name__
                            )
                            or refusal
                        )
                    if row.name == "parametric_gformula":
                        refusal = refusal or gformula_refusal
            if refusal:
                row = MethodAvailability(row.name, False, refusal)
            elif row.available:
                if isinstance(data, CausalData):
                    hint = (
                        _IN_SAMPLE_HINT
                        if row.name == "adaptive_iptw" and no_nonrespondent
                        else self._point_settings(data, row.name)
                    )
                    row = replace(row, only=hint or row.only)
                elif isinstance(data, LongitudinalData) and _needs_outcome_bounds(data, None):
                    if row.name in {"gcomp", "riesz_tmle"}:
                        row = replace(row, only=_BOUNDS_HINT)
                    elif row.name in {"tmle", "sdr", "ipsi"}:
                        hint = _BOUNDS_HINT
                        if not declares_mtp(self.functional.interventions):
                            hint += " or " + _IN_SAMPLE_HINT
                        row = replace(row, only=hint)
                elif (
                    row.name == "tmle"
                    and isinstance(data, LongitudinalData)
                    and declares_separable(self.functional.interventions)
                ):
                    from .longitudinal.estimator import _SEPARABLE_TARGETING, _needs_hazard

                    if (
                        _needs_hazard(row.name, TMLEMethod.models.survival_model)
                        or TMLEMethod.targeting.algorithm != _SEPARABLE_TARGETING
                    ):
                        row = replace(row, only="survival_model='hazard', targeting='one_step'")
            result.append(row)
        return tuple(result)

    def _point_settings(self, data: CausalData, name: str) -> str | None:
        """Combine declaration checks without drawing a split or preparing a learner."""
        from .estimators.composite import _composite_needs_in_sample
        from .estimators.ctmle import _cluster_conflict, _oat_pool_refusal
        from .estimators.drtmle import _missing_crossfit, _uses_foldwise
        from .estimators.tmle import (
            _is_arm_indexed_missing_crossfit,
            _missing_off_contract,
            _natural_course_needs_bounds,
            _needs_scale,
            _reads_natural_course,
        )
        from .methods import CrossFitting

        if name not in {"tmle", "drtmle", "collaborative_tmle", "riesz_tmle", "ep"}:
            return None
        scale = _needs_scale(data, True, None)
        bounds = _BOUNDS_HINT
        full = _IN_SAMPLE_HINT
        composite = _composite_needs_in_sample(data, name)
        if self.functional.axis == "effect_modification":
            from .effect_modification import log_ratio_scale_refusal

            contrast = _unwrapped_contrast(self.estimand)
            assert isinstance(contrast, ConditionalContrast)
            ratio = log_ratio_scale_refusal(data, str(contrast.scale), None)
            if ratio:
                bounds = "q_bounds=(0, upper)"
            if name == "collaborative_tmle":
                if not scale:
                    return None
                return (
                    "method=CollaborativeTMLEMethod(strategy='oat', oat_design='per_arm') "
                    "(point estimate only) and "
                    + (bounds if ratio else "either " + bounds + " or " + full)
                )
            if name == "drtmle" and self._estimated_declaration():
                return "method=DRTMLEMethod(guard=()) (ordinary TMLE)" + (
                    " and either " + bounds + " or " + full if scale else ""
                )
            if composite or _missing_off_contract(data, name, True, self.functional.axis):
                return full + (" and " + bounds if scale and ratio else "")
            if ratio or name == "ep":
                return bounds if scale else None
        if composite:
            if name == "collaborative_tmle":
                return (
                    "method=CollaborativeTMLEMethod(strategy='oat', oat_design='per_arm') "
                    "(point estimate only) and " + full
                )
            return full
        if name == "riesz_tmle":
            if scale:
                return (
                    f"{bounds} for direct learning with cross-fitting, or "
                    f"representer=AnalyticRepresenter(), {full}"
                )
            return None
        if self.functional.axis in {"learned_rule", "mediation"}:
            # In-sample learning changes which rule the target evaluates, and the mediation
            # TMLE rescales the outcome in sample too.
            return bounds if scale else None
        if (
            name == "tmle"
            and _natural_course_needs_bounds(data, None)
            and _reads_natural_course(data, (self.functional.target,))
        ):
            return bounds
        if _missing_off_contract(data, name, True, self.functional.axis):
            return full
        if name == "drtmle":
            if _missing_crossfit(data, True):
                return full
            rw = data.replicates
            if rw is not None and rw.strata is not None and data.cluster is not None:
                from .estimators._strata import _LEAVE_TWO_OUT_EMPTY
                from .learners.crossfit import _psu_layout

                count = _psu_layout(data.cluster, rw.strata, CrossFitting().n_folds, rw.positive)[
                    -1
                ]
                if (
                    _uses_foldwise(DRTMLEMethod.guard, True, DRTMLEMethod.reduced_crossfit)
                    and count == _LEAVE_TWO_OUT_EMPTY
                ):
                    pooled = "method=DRTMLEMethod(reduced_crossfit='pooled')"
                    return (
                        pooled
                        + (", " + bounds if scale else "")
                        + " (predictions can depend on the held-out fold) or "
                        + full
                    )
        if name == "collaborative_tmle":
            cluster = _cluster_conflict(data, CollaborativeTMLEMethod.strategy)

            if _is_arm_indexed_missing_crossfit(
                data, (self.functional.target,), cross_fit=True, axis="arm"
            ):
                if cluster:
                    return "method=CollaborativeTMLEMethod(strategy='derivative'), " + full
                if _oat_pool_refusal(data):
                    return full
                return (
                    "method=CollaborativeTMLEMethod(strategy='oat', oat_design='per_arm')"
                    + (", " + bounds if scale else "")
                    + " (point estimate only) or "
                    + full
                )
            if cluster:
                return "method=CollaborativeTMLEMethod(strategy='derivative')" + (
                    " and either " + bounds + " or " + full if scale else ""
                )
        return bounds + " or " + full if scale else None

    def _listed_methods(self) -> MethodAvailabilities:
        """Functional admission before the engine checks the configured request."""
        if self.functional.axis == "trial":
            return self._trial_methods()
        if self.functional.axis == "dose_response":
            return self._dose_response_methods()
        if self.functional.axis == "mediation":
            return self._mediation_methods()
        if isinstance(getattr(self._study, "data", None), ContinuousSurvivalData):
            return self._continuous_methods()
        point = not self.functional.longitudinal
        target = self.functional.target
        blocker = (
            Refusal(
                RefusalReason.IMPLEMENTATION_GAP,
                "no collaborative or doubly robust learned-rule result was reviewed.",
                alternative="Fit method='tmle'.",
                roadmap="F27",
            )
            if self.functional.axis == "learned_rule"
            else Refusal(
                RefusalReason.IMPLEMENTATION_GAP,
                "a controlled direct effect fixes an intermediate variable, and neither "
                "variant's score is derived for that functional.",
                alternative="Fit method='tmle'.",
                roadmap="F5",
            )
            if self.functional.intermediate is not None
            else None
        )
        variants = (
            blocker is None
            and point
            and self.functional.axis == "arm"
            and target in {"ate", "ey", "ey1", "ey0", "rr", "or"}
        )
        # Read off the declared design rather than off a fitted result, so a caller who
        # asks which methods are available before fitting is told the same thing the fit
        # would tell them. An effect built without a study cannot answer this, and it
        # claims nothing.
        design = getattr(self._study, "design", None)
        # A design that declares its mechanism leaves C-TMLE nothing to select. A design that
        # declares clusters keeps the method: strategy="derivative" (C-TMLE0) selects
        # nothing and has the ordinary TMLE's clustered result, and every other strategy
        # refuses id= before its first learner.
        known = getattr(design, "treatment_probabilities", None) is not None
        collaborative_item = _variant_roadmap("collaborative_tmle", self.functional, design)
        drtmle_item = _variant_roadmap("drtmle", self.functional, design)
        collaborative_blocker = (
            KNOWN_CTMLE_REFUSAL
            if known
            else blocker
            or Refusal(
                RefusalReason.IMPLEMENTATION_GAP,
                "no collaborative score is evidenced for this functional.",
                alternative="Fit method='tmle'.",
                roadmap=collaborative_item,
            )
        )
        collaborative = variants and not known
        if self.functional.longitudinal and blocker is None:
            survival_refusal = self._survival_collaborative_refusal()
            collaborative = survival_refusal is None
            if survival_refusal is not None:
                collaborative_blocker = survival_refusal
        drtmle_blocker = blocker or Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "no reduced-dimension correction is evidenced for this functional.",
            alternative="Fit method='tmle'.",
            roadmap=drtmle_item,
        )
        drtmle = variants
        if self.functional.longitudinal and blocker is None:
            drift_refusal = self._survival_drift_refusal()
            drtmle = drift_refusal is None
            if drift_refusal is not None:
                drtmle_blocker = drift_refusal
        # A declaration read in the sample beside non-constant weights is an estimated
        # mechanism, which the guarded reduced regressions (the default guard) and adaptive
        # IPTW read as fixed, so both fits refuse it; the study holds its data and says so
        # here.  An unguarded DRTMLE is the TMLE fit, which method="tmle" gives.
        estimated_declaration = point and self._estimated_declaration()
        if estimated_declaration and blocker is None:
            drtmle = False
            drtmle_blocker = KNOWN_SAMPLE_DRTMLE_GUARD_REFUSAL
        if isinstance(design, PointTreatment) and design.support == "vector":
            # A vector with a dose has no arms, as a continuous dose has none; each variant
            # refuses it with the reason its engine gives a continuous treatment.
            from .estimators.ctmle import vector_discrete_treatment_refusal
            from .estimators.drtmle import drtmle_axis_refusal

            collaborative_blocker = vector_discrete_treatment_refusal(design.treatment_name)
            drtmle_blocker = drtmle_axis_refusal("policies")
        tmle, tmle_reason, sdr, sdr_reason, ipsi, ipsi_reason = self._sequential_methods()
        gcomp, gcomp_reason, ipw, ipw_reason = self._baseline_methods()
        gformula, gformula_reason = self._gformula_method()
        if self.functional.longitudinal and declares_separable(self.functional.interventions):
            # Every longitudinal estimator but the hazard-engine LTMLE refuses a Separable
            # regimen before any learner, so the table gives each the record its fit raises,
            # with the method-spec alternative.
            sdr = ipsi = gcomp = ipw = gformula = False
            sdr_reason = ipsi_reason = gcomp_reason = ipw_reason = gformula_reason = (
                SEPARABLE_METHOD_REFUSAL
            )
            # The estimand, then the data, can refuse every separable fit, the hazard-engine
            # LTMLE's too, in the order the fit checks them. Either replaces an earlier tmle
            # reason on purpose: the fit raises it before any other.
            data = getattr(self._study, "data", None)
            data_refusal = None if data is None else separable_data_refusal(data)
            if self.functional.msm is not None:
                tmle, tmle_reason = False, SEPARABLE_COMBINATION_REFUSAL
            elif data_refusal is not None:
                tmle, tmle_reason = False, data_refusal
        if self.functional.restricted_horizons:
            # After every other blocker, so a method already unavailable keeps its reason.
            if drtmle:
                drtmle, drtmle_blocker = False, RESTRICTED_DRTMLE_REFUSAL
            if ipsi:
                ipsi, ipsi_reason = False, RESTRICTED_IPSI_REFUSAL
            if gcomp:
                gcomp, gcomp_reason = False, RESTRICTED_BASELINE_REFUSAL
            if ipw:
                ipw, ipw_reason = False, RESTRICTED_BASELINE_REFUSAL
            if gformula:
                gformula, gformula_reason = False, RESTRICTED_BASELINE_REFUSAL
        iptw_reason = self._adaptive_iptw_refusal(design)
        if iptw_reason is None and estimated_declaration:
            iptw_reason = KNOWN_SAMPLE_ADAPTIVE_IPTW_REFUSAL
        records: tuple[MethodAvailability, ...] = (
            MethodAvailability("tmle", tmle, tmle_reason),
            MethodAvailability("adaptive_iptw", iptw_reason is None, iptw_reason),
            MethodAvailability(
                "collaborative_tmle",
                collaborative,
                None if collaborative else collaborative_blocker,
            ),
            MethodAvailability(
                "drtmle",
                drtmle,
                None if drtmle else drtmle_blocker,
            ),
            MethodAvailability("sdr", sdr, sdr_reason),
            MethodAvailability("ipsi", ipsi, ipsi_reason),
            MethodAvailability("gcomp", gcomp, gcomp_reason),
            MethodAvailability("ipw", ipw, ipw_reason),
            MethodAvailability(
                "parametric_gformula",
                gformula,
                gformula_reason,
                only=self._gformula_only() if gformula else None,
            ),
            self._riesz_availability(),
            MethodAvailability("ep", False, EP_OTHER_ESTIMAND_REFUSAL),
            MethodAvailability("atmle", False, ATMLE_POINT_REFUSAL),
        )
        if self.functional.axis == "effect_modification":
            records = self._effect_modification_methods(records)
        from ._summary._setup import question_text

        return MethodAvailabilities(records, question=question_text(self))

    def _riesz_availability(self) -> MethodAvailability:
        """The ``riesz_tmle`` record: the first matching row of the Riesz catalog.

        :data:`cleverly.riesz.adapters.CATALOG` is read in order, and a functional that no
        row matches is refused by default (R-G0), so a new estimand or design is never
        fitted by an adapter that was not written for it.
        """
        from .riesz.adapters import availability

        return availability(self)

    def _continuous_methods(self) -> MethodAvailabilities:
        """The methods of ``TimeToEvent(grid="continuous")``: the one-step TMLE alone (X91 G).

        Every other method has no continuous-time form and refuses, as the fit does.
        """
        from ._summary._setup import question_text
        from .survival.data import CONTINUOUS_METHOD_REFUSAL

        names = (
            "adaptive_iptw",
            "collaborative_tmle",
            "drtmle",
            "sdr",
            "ipsi",
            "gcomp",
            "ipw",
            "parametric_gformula",
            "riesz_tmle",
            "ep",
            "atmle",
        )
        records = (
            MethodAvailability("tmle", True, None),
            *(MethodAvailability(name, False, CONTINUOUS_METHOD_REFUSAL) for name in names),
        )
        return MethodAvailabilities(records, question=question_text(self))

    def _dose_response_methods(self) -> MethodAvailabilities:
        """The methods of a :class:`DoseResponseCurve`: the cross-validated TMLE alone.

        The variants have no score for a kernel-smoothed curve, adaptive IPTW needs arms, and
        every other method keeps the record it gives any point-treatment functional.
        """
        from ._summary._setup import question_text

        _, _, sdr, sdr_reason, ipsi, ipsi_reason = self._sequential_methods()
        gcomp, gcomp_reason, ipw, ipw_reason = self._baseline_methods()
        gformula, gformula_reason = self._gformula_method()
        variant = Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "no collaborative or reduced-dimension score is derived for the kernel-smoothed "
            "dose-response curve.",
            alternative="Fit method='tmle'.",
            roadmap="F5",
        )
        records = (
            MethodAvailability("tmle", True, None),
            MethodAvailability("adaptive_iptw", False, _DOSE_RESPONSE_IPTW_REFUSAL),
            MethodAvailability("collaborative_tmle", False, variant),
            MethodAvailability("drtmle", False, variant),
            MethodAvailability("sdr", sdr, sdr_reason),
            MethodAvailability("ipsi", ipsi, ipsi_reason),
            MethodAvailability("gcomp", gcomp, gcomp_reason),
            MethodAvailability("ipw", ipw, ipw_reason),
            MethodAvailability(
                "parametric_gformula",
                gformula,
                gformula_reason,
                only=self._gformula_only() if gformula else None,
            ),
            self._riesz_availability(),
            MethodAvailability("ep", False, EP_OTHER_ESTIMAND_REFUSAL),
            MethodAvailability("atmle", False, ATMLE_POINT_REFUSAL),
        )
        return MethodAvailabilities(records, question=question_text(self))

    def _mediation_methods(self) -> MethodAvailabilities:
        """The methods of a mediation estimand: the cross-fitted TMLE alone (plan X5 3.1)."""
        from ._summary._setup import question_text

        def gap(text: str, roadmap: str = "X5") -> Refusal:
            return Refusal(
                RefusalReason.IMPLEMENTATION_GAP,
                text,
                alternative="Fit method='tmle'.",
                roadmap=roadmap,
            )

        variant = gap(
            "no collaborative or doubly robust variant is derived for the three mediation "
            "building blocks."
        )
        plug_in = gap(
            "a substitution or weighting estimator of the mediation building blocks needs the "
            "mediator density, and none is built; the TMLE reads the mediators through "
            "P(A | M, W) instead."
        )
        not_longitudinal = gap(
            "the sequential estimators fit a longitudinal design; a mediation effect is a "
            "point-treatment functional with its own targeting step."
        )
        records = (
            MethodAvailability("tmle", True, None),
            MethodAvailability("adaptive_iptw", False, plug_in),
            MethodAvailability("collaborative_tmle", False, variant),
            MethodAvailability("drtmle", False, variant),
            MethodAvailability("sdr", False, not_longitudinal),
            MethodAvailability(
                "ipsi",
                False,
                gap(
                    "the ipsi method fits longitudinal incremental means; the incremental "
                    "mediation effects of Hejazi, Rudolph, van der Laan and Díaz (2023) are "
                    "fitted by method='tmle' with IncrementalMediation."
                ),
            ),
            MethodAvailability("gcomp", False, plug_in),
            MethodAvailability("ipw", False, plug_in),
            MethodAvailability("parametric_gformula", False, plug_in),
            # The Riesz catalog has no mediation row, so its default deny (R-G0, R2) answers,
            # as for every functional the catalog does not list.
            self._riesz_availability(),
            MethodAvailability("ep", False, EP_OTHER_ESTIMAND_REFUSAL),
            MethodAvailability("atmle", False, ATMLE_POINT_REFUSAL),
        )
        return MethodAvailabilities(records, question=question_text(self))

    def _trial_methods(self) -> MethodAvailabilities:
        """The methods of a trial pooled with external data: ``atmle`` and nothing else.

        Every other method reads the pooled rows as one population, so each is refused with
        the design's estimand refusal.
        """
        from ._summary._setup import question_text

        names = (
            "tmle",
            "adaptive_iptw",
            "collaborative_tmle",
            "drtmle",
            "sdr",
            "ipsi",
            "gcomp",
            "ipw",
            "parametric_gformula",
            "riesz_tmle",
            "ep",
        )
        records = (
            MethodAvailability("atmle", True, None),
            *(MethodAvailability(name, False, TRIAL_METHOD_REFUSAL) for name in names),
        )
        return MethodAvailabilities(records, question=question_text(self))

    def _survival_collaborative_refusal(self) -> Refusal | None:
        """Why :class:`~cleverly.longitudinal.SurvivalCTMLE` refuses this functional, or ``None``.

        Returns
        -------
        Refusal or None
            The engine's refusal of the declared panel and interventions, read before any
            learner, so ``available_methods()`` and the fit agree.
        """
        from .longitudinal import collaborative

        data = getattr(self._study, "data", None)
        functional = self.functional
        if not isinstance(data, LongitudinalData):
            return Refusal(
                RefusalReason.IMPLEMENTATION_GAP,
                "collaborative TMLE fits a declared time-to-event panel, and this effect has "
                "no panel to read.",
                alternative="Fit method='tmle'.",
                roadmap="F5",
            )
        if functional.msm is not None:
            return collaborative.PROJECTION_REFUSAL
        if functional.target in {"ey_ipsi", "ate_ipsi"}:
            return collaborative.POLICY_REFUSAL
        return collaborative.survival_design_refusal(data, functional.interventions)

    def _survival_drift_refusal(self) -> Refusal | None:
        """Why :class:`~cleverly.longitudinal.SurvivalDRTMLE` refuses this functional, or ``None``.

        Returns
        -------
        Refusal or None
            The engine's refusal of the declared panel and interventions, read before any
            learner, so ``available_methods()`` and the fit agree.
        """
        from .longitudinal import drift

        data = getattr(self._study, "data", None)
        functional = self.functional
        if not isinstance(data, LongitudinalData):
            return Refusal(
                RefusalReason.IMPLEMENTATION_GAP,
                "the drift-corrected TMLE fits a declared time-to-event panel, and this effect "
                "has no panel to read.",
                alternative="Fit method='tmle'.",
                roadmap="F5",
            )
        if functional.msm is not None:
            return drift.PROJECTION_REFUSAL
        if functional.target in {"ey_ipsi", "ate_ipsi"}:
            return drift.POLICY_REFUSAL
        return drift.drift_design_refusal(data, functional.interventions)

    def _effect_modification_methods(
        self, records: tuple[MethodAvailability, ...]
    ) -> tuple[MethodAvailability, ...]:
        """The methods of a conditional contrast: ``tmle`` with a fixed basis, and ``ep``.

        ``tmle`` needs a fixed basis: with ``model=None`` the target is not pathwise
        differentiable (R2), and a sieve sized by cross-validation makes it data-adaptive
        (R4).  ``ep`` fits the curve, with or without a model, but not a model whose size
        cross-validation chooses.  ``collaborative_tmle`` fits the same fixed basis by the
        per-arm outcome-adaptive design, as a point estimate, and ``drtmle`` fits it on the
        difference scale with one block of reduced regressions per basis term (P1 PR 3).
        Both read the TMLE refusal when the model is not a fixed basis.  The longitudinal
        baselines keep their own records; every other method, the adaptive TMLE among them,
        has no projection target and is redirected
        (:func:`~cleverly.effect_modification.no_projection_target`).
        """
        estimand = _unwrapped_contrast(self.estimand)
        assert isinstance(estimand, ConditionalContrast)
        tmle_refusal = (
            None
            if self.functional.effect_modification is not None
            else TMLE_WITHOUT_MODEL_REFUSAL
            if estimand.model is None
            else TMLE_CV_SIEVE_REFUSAL
        )
        data = None if self._study is None else self._study.data
        data_ep_refusal = (
            effect_modification_ep_refusal(data) if isinstance(data, CausalData) else None
        )
        ep_refusal = data_ep_refusal
        if ep_refusal is None and isinstance(estimand.model, Sieve) and estimand.model.chosen_by_cv:
            ep_refusal = EP_CV_MODEL_REFUSAL
        # A redirection names ``ep`` only where the data let it fit the curve: a model that
        # cross-validation sizes is a declaration the caller changes with ``model=None``.
        ep_fits = data_ep_refusal is None
        alternative = conditional_contrast_alternative(ep=ep_fits)
        out = []
        for record in records:
            if record.name == "tmle":
                out.append(MethodAvailability("tmle", tmle_refusal is None, tmle_refusal))
            elif record.name == "ep":
                out.append(MethodAvailability("ep", ep_refusal is None, ep_refusal))
            elif record.name in ("collaborative_tmle", "drtmle"):
                if tmle_refusal is not None:
                    # Both fit the projection on a fixed basis, as TMLE does, so a model they
                    # cannot fit is the declaration TMLE refuses (R2, R4).
                    out.append(MethodAvailability(record.name, False, tmle_refusal))
                elif record.name == "collaborative_tmle":
                    out.append(self._collaborative_projection_record())
                else:
                    out.append(self._drtmle_projection_record(str(estimand.scale)))
            elif record.name in _BASELINE_METHODS and record.refusal is not None:
                # The longitudinal baselines keep their own true record, with the working
                # call of a conditional contrast in place of the point-treatment one.
                out.append(
                    replace(
                        record,
                        refusal=replace(record.refusal, alternative=alternative),
                    )
                )
            else:
                # ``atmle`` lands here too: its own record asks for trial membership, and a
                # trial with external data refuses a conditional contrast.
                out.append(
                    MethodAvailability(
                        record.name, False, no_projection_target(record.name, ep=ep_fits)
                    )
                )
        return tuple(out)

    def _collaborative_projection_record(self) -> MethodAvailability:
        """The per-arm outcome-adaptive C-TMLE of a projection, points only (P1 PR 3).

        The record reads the data: R-ct-data on strata or a missing outcome or treatment,
        and the shipped refusal of a declared mechanism, which leaves the design nothing to
        adapt. The strategy is an option of the method, so the fit raises R-ct-strategy
        before any learner for every strategy but ``strategy="oat"`` with
        ``oat_design="per_arm"``.
        """
        from .estimators.ctmle import PROJECTION_DATA_REFUSAL

        data = None if self._study is None else self._study.data
        design = getattr(self._study, "design", None)
        if getattr(design, "treatment_probabilities", None) is not None:
            return MethodAvailability("collaborative_tmle", False, KNOWN_CTMLE_REFUSAL)
        if isinstance(data, CausalData) and (
            data.has_strata or data.has_missing_outcome or data.has_missing_treatment
        ):
            return MethodAvailability("collaborative_tmle", False, PROJECTION_DATA_REFUSAL)
        # Every other strategy refuses before any learner (R-ct-strategy, X147-F8).
        return MethodAvailability(
            "collaborative_tmle", True, None, only="strategy='oat', oat_design='per_arm'"
        )

    def _drtmle_projection_record(self, scale: str) -> MethodAvailability:
        """The DR-TMLE projection on the difference scale (P1 PR 3).

        The record reads the scale and the data: R-dr-ratio on the log ratio, then R-dr-missing
        and R-dr-strata. ``reduction``, ``targeting`` and ``evaluation`` are options of the
        method, so the fit raises R-dr-bivariate and R-dr-one-step before any learner.
        """
        from .estimators.drtmle import projection_data_refusal

        data = None if self._study is None else self._study.data
        refusal = projection_data_refusal(scale, data if isinstance(data, CausalData) else None)
        return MethodAvailability("drtmle", refusal is None, refusal)

    def _estimated_declaration(self) -> bool:
        """Whether the study's declared mechanism is read in the sample beside weights.

        Such a fit estimates the weight-tilted mechanism from the declaration
        (:func:`~cleverly.data.known_mechanism.divides_by_declaration`).  An effect built
        without a study, or on data with no declaration, claims nothing.

        Returns
        -------
        bool
            ``True`` when the study's point data declares a mechanism that it does not
            divide by.
        """
        data = getattr(self._study, "data", None)
        return (
            isinstance(data, CausalData)
            and data.known_treatment is not None
            and not divides_by_declaration(data)
        )

    def _adaptive_iptw_refusal(self, design: Any) -> Refusal | None:
        """Why ``adaptive_iptw`` does not fit this functional, or ``None`` where it does.

        The estimator reports arm means, the means of known regimes, the natural-course mean,
        and the targets built from them. Every other axis, and ATT and ATC, belong to TMLE,
        except a trial pooled with external data, which belongs to ATMLE. Each is an API
        redirection. An intermediate variable needs an outcome regression, which the
        estimator does not fit.

        Parameters
        ----------
        design : Any
            The declared design, or ``None`` for an effect built without a study.

        Returns
        -------
        Refusal or None
            The refusal of the first rule that applies.

        Raises
        ------
        RuntimeError
            If the functional's axis has no rule here, which is a defect of this method.
        """
        functional = self.functional
        if functional.longitudinal:
            return ADAPTIVE_IPTW_LONGITUDINAL_REFUSAL
        if getattr(design, "treatment_kind", None) == "continuous" or (
            isinstance(design, PointTreatment) and design.support == "vector"
        ):
            return iptw_estimator.R1
        axis, target = functional.axis, functional.target
        if functional.intermediate is not None:
            return iptw_estimator.R4
        if axis == "learned_rule":
            return iptw_estimator.axis_refusal("learned_rule=")
        if axis in {"policy", "rr_tilt"}:
            return iptw_estimator.axis_refusal("policies=")
        if axis == "ipsi":
            return iptw_estimator.axis_refusal("incremental=")
        if axis == "msm":
            return iptw_estimator.target_refusal("an MSM")
        if axis == "arm" and target in {"att", "atc"}:
            return iptw_estimator.target_refusal(target)
        if axis in {"arm", "regime"} and target in TARGETS:
            return None
        if axis == "effect_modification":
            return iptw_estimator.axis_refusal("a conditional-contrast projection")
        if axis == "dose_response":
            return iptw_estimator.axis_refusal("a dose-response curve")
        if axis == "trial":
            return Refusal(
                RefusalReason.API_REDIRECTION,
                "AdaptiveIPTW estimates arm means, the means of known regimes, the "
                "natural-course mean, and the targets built from them. For a trial pooled "
                "with external data, use method='atmle', which estimates it.",
                alternative="Fit method='atmle'.",
            )
        # Every axis a functional constructs has a branch above, and the test of every
        # constructed axis holds that.  Reaching this line is a defect in this table, not a
        # gap a caller can work around, so it raises rather than returning a refusal.
        raise RuntimeError(
            f"AdaptiveIPTW has no record for the {axis!r} axis; add a branch to "
            "IdentifiedEffect._adaptive_iptw_refusal."
        )

    def _sequential_methods(
        self,
    ) -> tuple[bool, Refusal | None, bool, Refusal | None, bool, Refusal | None]:
        """Whether ``tmle``, ``sdr`` and ``ipsi`` fit this functional, each with its refusal.

        An odds tilt reads the treatment mechanism.  ``LTMLE`` fits it only as a known
        policy, when every tilt node's mechanism is declared (R1), and ``SDR`` never fits it
        (R2).  ``IPSI`` fits every longitudinal plan set, with or without a tilt node.  On a
        repeated outcome, a method is available only when its kind is in the allowlist of
        estimators with a per-horizon reduction (``REPEATED_OUTCOME_KINDS``).
        """
        if not self.functional.longitudinal:
            return True, None, False, SDR_POINT_REFUSAL, False, IPSI_POINT_REFUSAL
        data = getattr(self._study, "data", None)
        tmle, tmle_reason, sdr, sdr_reason, ipsi, ipsi_reason = self._tilt_methods(data)
        # The fit refuses a repeated outcome on a kind outside the allowlist before any
        # learner (R7), so the listing must not offer it, and its reason is the fit's.
        if getattr(data, "is_repeated", False):
            kinds = _sequential.REPEATED_OUTCOME_KINDS
            if "tmle" not in kinds:
                tmle, tmle_reason = False, _sequential.repeated_outcome_refusal("LTMLE")
            if "sdr" not in kinds:
                sdr, sdr_reason = False, _sequential.repeated_outcome_refusal("SDR")
            if "ipsi" not in kinds:
                ipsi, ipsi_reason = False, _sequential.repeated_outcome_refusal("IPSI")
        # A time-to-event design holds one baseline decision over every node, which IPSI
        # refuses at every setting before any learner (X147-F8).
        if getattr(data, "treatment_held", False):
            ipsi, ipsi_reason = False, _sequential.IPSI_HELD_TREATMENT_REFUSAL
        return tmle, tmle_reason, sdr, sdr_reason, ipsi, ipsi_reason

    def _tilt_methods(
        self, data: Any
    ) -> tuple[bool, Refusal | None, bool, Refusal | None, bool, Refusal | None]:
        """The three sequential methods' availability as the plan set's odds tilts allow."""
        regimens = self.functional.interventions
        # IPSI estimates no density ratio, so a plan with a policy node has no IPSI fit.
        ipsi, ipsi_reason = (False, IPSI_POLICY_REFUSAL) if declares_mtp(regimens) else (True, None)
        if not declares_tilt(regimens):
            return True, None, True, None, ipsi, ipsi_reason
        declared = _tilts_declared(data, regimens)
        return (
            declared,
            None if declared else LTMLE_TILT_REFUSAL,
            False,
            SDR_TILT_REFUSAL,
            ipsi,
            ipsi_reason,
        )

    def _baseline_methods(self) -> tuple[bool, Refusal | None, bool, Refusal | None]:
        """Whether ``gcomp`` and ``ipw`` fit this functional, each with its reason.

        Both baselines fit longitudinal regimen means and contrasts only.  They refuse a
        working model over regimens and an odds tilt whose mechanism is estimated.  ``ipw``
        also refuses a modified treatment policy, which needs a density ratio it does not fit.
        On a repeated outcome each is available only when its kind is in
        ``REPEATED_OUTCOME_KINDS``, as the fit refuses it before any learner.
        """
        if not self.functional.longitudinal:
            return False, BASELINE_POINT_REFUSAL, False, IPW_POINT_REFUSAL
        if self.functional.msm is not None:
            return False, BASELINE_MSM_REFUSAL, False, BASELINE_MSM_REFUSAL
        gcomp, gcomp_reason, ipw, ipw_reason = self._baseline_plan_methods()
        if getattr(getattr(self._study, "data", None), "is_repeated", False):
            kinds = _sequential.REPEATED_OUTCOME_KINDS
            if "gcomp" not in kinds:
                gcomp = False
                gcomp_reason = _sequential.repeated_outcome_refusal("SequentialGComputation")
            if "ipw" not in kinds:
                ipw, ipw_reason = False, _sequential.repeated_outcome_refusal("SequentialIPW")
        return gcomp, gcomp_reason, ipw, ipw_reason

    def _gformula_method(self) -> tuple[bool, Refusal | None]:
        """Whether ``parametric_gformula`` fits this functional, with its reason.

        It fits longitudinal regimen means and contrasts only, and refuses a working model over
        regimens.  It accepts every plan kind, an odds tilt included, because it models the
        natural treatment itself.  On a repeated outcome or a declared Markov order it is
        unavailable, as the fit refuses each before any learner.
        """
        if not self.functional.longitudinal:
            return False, BASELINE_POINT_REFUSAL
        if self.functional.msm is not None:
            return False, BASELINE_MSM_REFUSAL
        data = getattr(self._study, "data", None)
        if getattr(data, "is_repeated", False):
            kinds = _sequential.REPEATED_OUTCOME_KINDS
            if "parametric_gformula" not in kinds:
                return False, _sequential.repeated_outcome_refusal("ParametricGFormula")
        if getattr(data, "markov_order", None) is not None:
            return False, GFORMULA_MARKOV_REFUSAL
        return True, None

    def _gformula_only(self) -> str | None:
        """The declaration ``parametric_gformula`` needs on this data, or ``None``.

        A time-varying column after the first node that is not coded 0/1 has no inferred
        law, so the fit refuses it at the default ``covariate_types=None`` before any
        learner; the listing names the declaration rather than offering a default that
        refuses (X147-F8).
        """
        from .longitudinal.data import LongitudinalData
        from .longitudinal.gformula import resolve_covariates

        data = getattr(self._study, "data", None)
        if not isinstance(data, LongitudinalData):
            return None
        names = [
            name
            for node in range(2, data.n_times + 1)
            for name in data.time_varying_names[node - 1]
        ]
        if not names:
            return None
        try:
            resolve_covariates(data, None)
        except CapabilityError:
            pass
        else:
            return None
        # The columns with no inferred law: observed values outside {0, 1} at nodes 2..T.
        unknown: list[str] = []
        for node in range(2, data.n_times + 1):
            block = data.time_varying[node - 1]
            rows = data.uncensored_through(node - 1) & data.event_free_through(node - 1)
            for position, name in enumerate(data.time_varying_names[node - 1]):
                values = block[rows, position]
                finite = values[np.isfinite(values)]
                if finite.size and not np.all(np.isin(finite, (0.0, 1.0))):
                    unknown.append(name)
        listed = ", ".join(repr(name) for name in unknown) or "each time-varying column"
        return f"covariate_types= declaring the law of {listed}"

    def _baseline_plan_methods(self) -> tuple[bool, Refusal | None, bool, Refusal | None]:
        """The two baselines' availability as the plan set allows."""
        regimens = self.functional.interventions
        if declares_tilt(regimens):
            data = getattr(self._study, "data", None)
            declared = _tilts_declared(data, regimens)
            if not declared:
                return False, BASELINE_TILT_REFUSAL, False, BASELINE_TILT_REFUSAL
        if declares_mtp(regimens):
            return True, None, False, IPW_MTP_REFUSAL
        return True, None, True, None

    def summary(self, *, detail: Detail = "short") -> Summary:
        """Return the printed summary of the identified question.

        It states the question in plain words, the conditions the answer rests on (which
        the data can partly probe and which they cannot), and the methods that can estimate
        it.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"short"`` prints the question. ``"full"`` also prints every identification
            statement as written, why each method that does not fit does not, and the
            study protocol's fields, or that the study had none.

        Returns
        -------
        Summary
            A ``str`` whose text is the printed summary. Its ``header``, ``tables`` and
            ``notes`` hold the same facts as data, and a notebook renders it as HTML.
        """
        from ._summary._setup import question_summary

        return question_summary(self, detail)

    def __repr__(self) -> str:
        from ._summary._setup import question_repr

        return question_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def _assumption_lines(self, fitted_method: str | None = None) -> list[str]:
        """The lines of an Assumptions section: every statement this question rests on.

        Parameters
        ----------
        fitted_method : str or None
            The method that fitted a result. An ``"adaptive_iptw"`` fit leaves the model
            restriction to its own lines.

        Returns
        -------
        list of str
            The lead sentence, then one line per statement, reading and restriction.
        """
        from ._summary._setup import assumption_lines

        return assumption_lines(self, fitted_method)

    def _result_summary_lines(
        self, *, detail: Detail = "short", fitted_method: str | None = None
    ) -> tuple[str, ...]:
        """Return identification facts for the longitudinal result summary.

        Kept for :meth:`~cleverly.LongitudinalResult.summary` until that summary is built
        on the shared summary layer; a summary built on that layer reads
        :meth:`_assumption_lines`.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"short"`` gives the analysis. ``"full"`` also gives the fields of the study
            protocol record, or that the fit had none.
        fitted_method : str or None
            The method that fitted the result. An ``"adaptive_iptw"`` fit fits no outcome
            regression, so its lines name the reduced regression in place of the outcome
            regression and leave the shipped model restriction to the fit's own line.

        Returns
        -------
        tuple of str
            The same facts as lines, for a result summary to append.
        """
        iptw = fitted_method == "adaptive_iptw"
        nuisances = self.identification.required_nuisances
        if iptw:
            nuisances = tuple(
                "reduced_outcome_regression" if name == "outcome_regression" else name
                for name in nuisances
            )
        return (
            f"causal estimand: {self.estimand.definition}",
            f"identification: {self.provider.name}; {self.functional.expression}",
            "required nuisances: " + ", ".join(nuisances),
            "identification assumptions: " + "; ".join(self.identification.assumptions),
            *(
                f"interpretation {reading.label}: {reading.meaning}; needs "
                + "; ".join(reading.assumptions)
                for reading in self.identification.interpretations
            ),
            *(
                ("model restrictions: " + "; ".join(self.identification.model_restrictions),)
                if self.identification.model_restrictions and not iptw
                else ()
            ),
            *protocol_summary_lines(self.protocol, detail),
        )

    @overload
    def estimate(self, method: Literal["ep"] | EPMethod, **overrides: Any) -> EffectCurveResult: ...

    @overload
    def estimate(
        self, method: str | EstimationMethod | None = None, **overrides: Any
    ) -> (
        TMLEResult
        | LongitudinalResult
        | AdaptiveTMLEResult
        | DoseResponseResult
        | MediationResult
        | ContinuousSurvivalResult
    ): ...

    @records_fit
    def estimate(
        self,
        method: str | EstimationMethod | None = None,
        **overrides: Any,
    ) -> (
        TMLEResult
        | LongitudinalResult
        | EffectCurveResult
        | AdaptiveTMLEResult
        | DoseResponseResult
        | MediationResult
        | ContinuousSurvivalResult
    ):
        """Estimate the identified functional.

        Parameters
        ----------
        method : str, EstimationMethod or None
            Named method or configured method object. ``None`` takes ``"atmle"`` on a
            :class:`TrialWithExternalData` design and ``"tmle"`` on every other design.
        **overrides : Any
            Method fields overridden for this fit.

        Returns
        -------
        TMLEResult, LongitudinalResult, EffectCurveResult, AdaptiveTMLEResult, \
DoseResponseResult, MediationResult or ContinuousSurvivalResult
            Fitted result matching the study design: an effect curve for
            ``method="ep"``, an adaptive TMLE result for a trial pooled with external data,
            the fitted curve for a :class:`DoseResponseCurve`, a
            :class:`~cleverly.estimators.MediationResult` for mediation, or a
            :class:`~cleverly.survival.ContinuousSurvivalResult` for continuous event times.

        Raises
        ------
        CapabilityError
            If the method is unavailable or the effect has no bound study.
        MethodConfigurationError
            If ``method`` does not satisfy the estimation-method contract.

        See Also
        --------
        IdentifiedEffect.available_methods : Report supported methods before fitting.
        TMLEMethod : Configure the default estimation method.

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
        >>> effect = study.identify(ATE())
        >>> result = effect.estimate(
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     cross_fit=False,
        ...     random_state=0,
        ... )
        >>> sorted(result.estimates)
        ['ate']
        """
        # One memo, so the result's estimator, method and effect hold the same copies, and two
        # results of one effect share none.
        memo: dict[int, Any] = {}
        normalized = own_copy(self._checked_method(method, overrides), memo)
        effect = own_copy(self, memo)
        with already_settled(memo):
            return effect._run_method(normalized)

    def _run_method(self, normalized: EstimationMethod) -> Any:
        """Fit by the route of the functional. Not named ``_estimate_*``, which marks a route."""
        assert self._study is not None
        if self.functional.axis == "trial":
            return self._estimate_trial(normalized)
        if self.functional.axis == "dose_response":
            return self._estimate_dose_response(normalized)
        if self.functional.axis == "mediation":
            return self._estimate_mediation(normalized)
        if isinstance(self._study.data, ContinuousSurvivalData):
            return self._estimate_continuous(normalized)
        if self.functional.longitudinal:
            return self._estimate_longitudinal(normalized)
        if isinstance(normalized, EPMethod):
            return self._estimate_effect_curve(normalized)
        return self._estimate_point(normalized)

    def planned_fits(
        self,
        method: str | EstimationMethod | None = None,
        **overrides: Any,
    ) -> PlannedFits:
        """Count the model fits :meth:`estimate` would make, without fitting any.

        Takes the arguments of :meth:`estimate`, so the same call previews a fit before it
        runs.  It refuses what :meth:`estimate` refuses before its first learner, draws the
        cross-fitting folds as the fit draws them, and counts every fit of every nuisance
        model, with the candidate fits inside a Super Learner.

        Parameters
        ----------
        method : str, EstimationMethod or None
            Named method or configured method object, as :meth:`estimate` takes it.
        **overrides : Any
            Method fields overridden for this fit.

        Returns
        -------
        PlannedFits
            One row per model and scope, with the fits and the candidate fits.  Counts that
            depend on draws not made yet, such as bootstrap resamples, are upper bounds.

        Raises
        ------
        CapabilityError
            If the method is unavailable or the effect has no bound study.
        MethodConfigurationError
            If ``method`` does not satisfy the estimation-method contract.

        See Also
        --------
        IdentifiedEffect.estimate : Run the fit that this counts.
        PlannedFits : The record this returns.

        Examples
        --------
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly import ATE, CausalStudy, PointTreatment
        >>> from cleverly.datasets import make_linear_ate
        >>> frame, _ = make_linear_ate(n=200, seed=1)
        >>> study = CausalStudy(
        ...     frame,
        ...     design=PointTreatment(
        ...         outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
        ...     ),
        ... )
        >>> plan = study.identify(ATE()).planned_fits(
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(),
        ...     n_folds=5,
        ...     repeats=2,
        ...     random_state=0,
        ...     q_bounds=(-20.0, 20.0),
        ... )
        >>> [(row.role, row.fits) for row in plan.rows]
        [('treatment_learner', 10), ('outcome_learner', 10)]
        """
        plan = self._counted_fits(method, overrides)
        # Table output comes back in the study's backend (X147-F9).
        return replace(plan, backend=self._output_backend())

    def _output_backend(self) -> str | None:
        """The backend the study's data came from, or ``None`` with no study."""
        return getattr(getattr(self._study, "data", None), "backend", None)

    def _counted_fits(self, method: str | EstimationMethod | None, overrides: Any) -> PlannedFits:
        """The record :meth:`planned_fits` returns, before the output backend is set."""
        normalized = self._checked_method(method, overrides)
        if self.functional.axis == "trial":
            from .estimators.atmle_result import plan_trial_effect

            return plan_trial_effect(self, self._trial_method(normalized))
        assert self._study is not None
        if self.functional.axis == "dose_response":
            return self._dose_response_estimator(normalized)._planned_fits(self._study.data)
        if self.functional.axis == "mediation":
            assert isinstance(self._study.data, MediationData)
            return self._mediation_estimator(normalized)._planned_fits(self._study.data)
        if isinstance(self._study.data, ContinuousSurvivalData):
            return self._continuous_engine(normalized)._planned_fit_data(self._study.data)
        if self.functional.longitudinal:
            return cast(
                "PlannedFits",
                self._longitudinal_engine(normalized)._planned_fits(self._study.data),
            )
        if isinstance(normalized, EPMethod):
            assert isinstance(self._study.data, CausalData)
            return self._effect_curve_estimator(normalized)._planned_fits(self._study.data)
        estimator = self._point_engine(normalized)
        if self.functional.intermediate is not None:
            # The study fits only the level its estimand reads (:meth:`_estimate_point`).
            return estimator._planned_fit_levels(self._study.data, (self.functional.intermediate,))
        return cast("PlannedFits", estimator._planned_fits(self._study.data))

    def _checked_method(
        self, method: str | EstimationMethod | None, overrides: dict[str, Any]
    ) -> EstimationMethod:
        """The method :meth:`estimate` and :meth:`planned_fits` run, with its refusals."""
        if self._study is None:
            raise CapabilityError(
                "this effect is not bound to analysis data; "
                "construct a new CausalStudy to estimate it again",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if method is None:
            method = "atmle" if self.functional.axis == "trial" else "tmle"
        normalized = self._method(method, overrides)
        refusal = self._unused_ratio_refusal(normalized)
        if refusal is None and isinstance(normalized, RieszTMLEMethod):
            from .riesz.adapters import configuration_refusal

            refusal = configuration_refusal(normalized, self)
        if refusal is not None:
            raise MethodConfigurationError.from_refusal(refusal)
        return normalized

    def _estimate_effect_curve(self, method: EPMethod) -> EffectCurveResult:
        """Fit the EP learner of a conditional contrast (P1 part (b))."""
        assert self._study is not None and isinstance(self._study.data, CausalData)
        result = self._effect_curve_estimator(method).fit(self._study.data).effect_curve()
        provenance = result.provenance
        return replace(
            result,
            provenance=(
                None
                if provenance is None
                else replace(
                    provenance,
                    protocol_fingerprint=(
                        None if self.protocol is None else self.protocol.fingerprint
                    ),
                )
            ),
        )

    def _effect_curve_estimator(self, method: EPMethod) -> EPEstimator:
        """The EP learner :meth:`_estimate_effect_curve` fits and :meth:`planned_fits` counts.

        Every refusal here runs before any learner: two declarations of the basis, a final
        learner beside a declared model, a log-ratio final learner that is not a weighted
        classifier, and a sieve that reads an undeclared domain or level.
        """
        from .estimators.ep import EPEstimator, ratio_learner_refusal

        assert self._study is not None and isinstance(self._study.data, CausalData)
        estimand = _unwrapped_contrast(self.estimand)
        assert isinstance(estimand, ConditionalContrast)
        model = estimand.model
        if model is not None and method.sieve is not None:
            raise CapabilityError(
                "the estimand declares model= and the method declares sieve=, two bases for one "
                "fit; with model= the model is the sieve",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Keep one: model= for the projection, or sieve= with model=None.",
            )
        if method.final_learner is not None and model is not None:
            raise CapabilityError.from_refusal(EP_FINAL_LEARNER_PROJECTION_REFUSAL)
        if method.final_learner is not None and estimand.scale == "log_ratio":
            ratio_refusal = ratio_learner_refusal(method.final_learner)
            if ratio_refusal is not None:
                raise CapabilityError.from_refusal(ratio_refusal)
        if model is None:
            sieve = method.sieve if method.sieve is not None else Sieve.default(estimand.modifiers)
            target = "curve"
        else:
            # A fixed basis is a sieve of one member: its own full size.
            sieve = model if isinstance(model, Sieve) else Sieve(model, size=int(model.max_size))
            target = "projection"
        spec = EffectModification(
            sieve.basis,
            estimand.modifiers,
            estimand.scale,
            treatment=estimand.treatment,
            reference=estimand.reference,
        )
        return EPEstimator(
            method.estimator_kwargs(),
            spec,
            sieve.size,
            target=target,
            final_learner=method.final_learner,
            identified_effect=self,
        )

    def _dose_response_estimator(self, method: EstimationMethod) -> DoseResponseTMLE:
        """The engine :meth:`_estimate_dose_response` fits and :meth:`planned_fits` counts.

        :func:`~cleverly.methods.dose_response_estimator_kwargs` refuses, before any
        learner, every method field the curve does not read.
        """
        assert isinstance(self.estimand, DoseResponseCurve)
        if not isinstance(method, TMLEMethod):
            raise CapabilityError(
                f"a method named {method.name!r} that is not TMLEMethod cannot fit "
                "DoseResponseCurve: only the cross-validated TMLE is derived for the "
                "kernel-smoothed curve.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Pass method='tmle' or a TMLEMethod.",
            )
        return DoseResponseTMLE(self.estimand.curve, **dose_response_estimator_kwargs(method))

    def _estimate_dose_response(self, method: EstimationMethod) -> DoseResponseResult:
        """Fit the curve on the study's data and stamp the study's record onto the result."""
        assert self._study is not None and isinstance(self._study.data, CausalData)
        data = self._study.data
        result = self._dose_response_estimator(method).fit(data)
        # A pair's stratum is the stratum's level tuple, as ``_point_parameter_keys`` writes it.
        levels = {
            data.stratum_label(code): data.strata_levels[code] for code in range(data.n_strata)
        }
        keys = {
            row.name: ParameterKey(
                row.name,
                "dose_response",
                axis="dose",
                value=row.dose,
                bandwidth=row.bandwidth,
                stratum=None if row.stratum is None else levels[row.stratum],
            )
            for row in result.pair_support
        }
        provenance = result.provenance
        return replace(
            result,
            identified_effect=self,
            method=method,
            parameter_keys=keys,
            provenance=(
                None
                if provenance is None
                else replace(
                    provenance,
                    protocol_fingerprint=(
                        None if self.protocol is None else self.protocol.fingerprint
                    ),
                )
            ),
        )

    def _mediation_estimator(self, method: EstimationMethod) -> MediationTMLE:
        """The engine :meth:`_estimate_mediation` fits and :meth:`planned_fits` counts.

        :func:`~cleverly.methods.mediation_estimator_kwargs` refuses, before any learner,
        every method field a mediation fit does not read.
        """
        functional = self.functional
        assert isinstance(functional, MediationFunctional)
        if not isinstance(method, TMLEMethod):
            raise CapabilityError(
                f"a method named {method.name!r} that is not TMLEMethod cannot fit a "
                "mediation effect: only the cross-fitted TMLE is built for its blocks.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Pass method='tmle' or a TMLEMethod.",
            )
        if functional.functional == "incremental":
            return MediationTMLE(
                functional="incremental",
                interventions=tuple(functional.interventions),
                **mediation_estimator_kwargs(method, incremental=True),
            )
        treated, control = functional.interventions
        return MediationTMLE(
            functional=cast("Any", functional.functional),
            treated=treated,
            control=control,
            scale=cast("Any", functional.scale),
            **mediation_estimator_kwargs(method),
        )

    def _estimate_mediation(self, method: EstimationMethod) -> MediationResult:
        """Fit the blocks on the study's data and stamp the study's record onto the result."""
        assert self._study is not None and isinstance(self._study.data, MediationData)
        result = self._mediation_estimator(method).fit(self._study.data)
        if result.functional == "incremental":
            keys = _incremental_mediation_keys(result)
        else:
            keys = _static_mediation_keys(result, self.functional.interventions)
        provenance = result.provenance
        return replace(
            result,
            identified_effect=self,
            method=method,
            parameter_keys=keys,
            provenance=(
                None
                if provenance is None
                else replace(
                    provenance,
                    protocol_fingerprint=(
                        None if self.protocol is None else self.protocol.fingerprint
                    ),
                )
            ),
        )

    def _estimate_trial(self, method: EstimationMethod) -> AdaptiveTMLEResult:
        from .estimators.atmle_result import fit_trial_effect

        return fit_trial_effect(self, self._trial_method(method))

    def _trial_method(self, method: EstimationMethod) -> AdaptiveTMLEMethod:
        """The adaptive TMLE method a trial fit runs, refusing any other method."""
        assert self._study is not None and isinstance(self._study.data, CausalData)
        assert isinstance(self.estimand, TrialATE)
        if not isinstance(method, AdaptiveTMLEMethod):
            raise CapabilityError(
                f"a method named {method.name!r} that is not AdaptiveTMLEMethod cannot fit "
                "TrialATE: only adaptive TMLE is derived for a trial pooled with external "
                f"data, and a {type(method).__name__} carries none of its settings.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Pass method='atmle' or an AdaptiveTMLEMethod.",
            )
        return method

    def _unused_ratio_refusal(self, method: EstimationMethod) -> Refusal | None:
        """Why ``ratio="classifier"`` would change nothing on this fit, or ``None``.

        The setting selects how a policy's density ratio is estimated.  A fit that
        estimates no such ratio refuses it before any learner, rather than ignore it.  A
        point fit estimates one for ``policies=`` only, and not with a declared mechanism,
        which fixes the ratio.  A longitudinal fit estimates one at a continuous or vector
        node only.
        """
        models = getattr(method, "models", None)
        if getattr(models, "ratio", "density") != "classifier":
            return None
        assert self._study is not None
        data = self._study.data
        if isinstance(data, LongitudinalData):
            kinds = {data.node_kind(time) for time in range(1, data.n_times + 1)}
            if kinds & {"continuous", "mixed"}:
                return None
            return Refusal(
                RefusalReason.INVALID_DECLARATION,
                "ratio='classifier' sets how the policy ratio of a continuous or vector node "
                "is estimated, and every node of this design is categorical: its ratio is "
                "the fitted probability of the assigned level.",
                alternative="Drop ratio=.",
            )
        if self.functional.axis != "policy":
            return Refusal(
                RefusalReason.INVALID_DECLARATION,
                "ratio='classifier' sets how a modified treatment policy's density ratio is "
                f"estimated, and {type(self.estimand).__name__} declares no policy.",
                alternative="Drop ratio=.",
            )
        if data.known_treatment is not None:
            return KNOWN_POLICY_CLASSIFIER_REFUSAL
        return None

    def _method(
        self, method: str | EstimationMethod, overrides: dict[str, Any]
    ) -> EstimationMethod:
        if isinstance(method, str):
            availability = {item.name: item for item in self._listed_methods()}
            record = availability.get(method)
            if record is None:
                raise CapabilityError(
                    f"unknown estimation method {method!r}; declarations: {list(availability)}",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
            if not record.available:
                raise CapabilityError.from_refusal(
                    _method_refusal(method, type(self.estimand).__name__, record.refusal)
                )
            constructors: dict[str, type[TMLEMethod] | type[RieszTMLEMethod]] = {
                "tmle": TMLEMethod,
                "collaborative_tmle": CollaborativeTMLEMethod,
                "drtmle": DRTMLEMethod,
                "adaptive_iptw": AdaptiveIPTWMethod,
                "sdr": SDRMethod,
                "ipsi": IPSIMethod,
                "gcomp": GComputationMethod,
                "ipw": IPWMethod,
                "parametric_gformula": ParametricGFormulaMethod,
                "riesz_tmle": RieszTMLEMethod,
                "ep": EPMethod,
                "atmle": AdaptiveTMLEMethod,
            }
            return constructors[method]().with_overrides(**overrides)
        if not isinstance(method, EstimationMethod):
            raise MethodConfigurationError("method must be a named preset or an EstimationMethod")
        declared = {item.name: item for item in self._listed_methods()}.get(method.name)
        if declared is None or not declared.available:
            raise CapabilityError.from_refusal(
                _method_refusal(
                    method.name,
                    type(self.estimand).__name__,
                    None if declared is None else declared.refusal,
                )
            )
        return method.with_overrides(**overrides)

    def _estimate_point(self, method: EstimationMethod) -> TMLEResult:
        assert self._study is not None and isinstance(self._study.data, CausalData)
        functional = self.functional
        estimator = self._point_engine(method)
        # A level of the intermediate is fitted alone: the request reads that level, and
        # the other level's cells do not decide it (R6 of the X11 (f4, j4) plan).
        result_set = (
            estimator._fit_levels(self._study.data, (functional.intermediate,))
            if functional.intermediate is not None
            else estimator.fit(self._study.data)
        )
        raw = (
            result_set[functional.intermediate]
            if functional.intermediate is not None
            else result_set.single()
        )
        raw = self._select_point_parameters(raw, method)
        return replace(
            raw,
            identified_effect=self,
            provenance=(
                None
                if raw.provenance is None
                else replace(
                    raw.provenance,
                    protocol_fingerprint=(
                        None if self.protocol is None else self.protocol.fingerprint
                    ),
                )
            ),
            method=method,
            parameter_keys=self._point_parameter_keys(raw),
        )

    def _point_engine(self, method: EstimationMethod) -> Any:
        """The point-treatment engine :meth:`_estimate_point` fits and :meth:`planned_fits` counts.

        Constructing it runs the engine's constructor checks, so both refuse alike.
        """
        functional = self.functional
        kwargs = method.estimator_kwargs()
        kwargs.update({"estimands": (functional.target,), "reference": functional.reference})
        if functional.axis == "regime":
            kwargs["interventions"] = functional.interventions
        elif functional.axis == "learned_rule":
            rule, *against = functional.interventions
            kwargs["learned_rule"] = rule
            if functional.target in ("ate_learned_rule", "ate_optimal_rule"):
                # The comparators ride as interventions=, the natural course among them, which
                # the engine splits off. The learned-rule contrast reports its default set:
                # the value, each comparator's value and each contrast. The optimal contrast
                # names ey_optimal_rule, which reports the same rows on the optimal family.
                kwargs["interventions"] = list(against)
                kwargs["estimands"] = (
                    ("ey_optimal_rule",) if functional.target == "ate_optimal_rule" else None
                )
        elif functional.axis == "policy":
            kwargs["policies"] = functional.interventions
        elif functional.axis == "ipsi":
            kwargs["incremental"] = functional.interventions
        elif functional.axis == "msm":
            kwargs["msm"] = functional.msm
        elif functional.axis == "effect_modification":
            # The pair rides on the declaration, so the engine's reference= stays unset.
            kwargs["effect_modification"] = functional.effect_modification
            kwargs["reference"] = None

        if isinstance(method, RieszTMLEMethod):
            from .riesz.engine import RieszTMLE

            return RieszTMLE(**kwargs)
        if isinstance(method, CollaborativeTMLEMethod):
            from .estimators.base import MEAN_GROUP_ESTIMANDS
            from .estimators.ctmle import is_selector_strategy

            estimands = kwargs.get("estimands")
            if (
                method.selection_estimand is None
                and is_selector_strategy(method.strategy)
                and functional.axis != "effect_modification"
                and isinstance(estimands, tuple)
                and len(estimands) == 1
                and estimands[0] in MEAN_GROUP_ESTIMANDS
            ):
                # The selection is made for the point mean estimand the study reports
                # (X147-F2), so a listed method fits at its defaults for each of them.  Any
                # other target keeps the engine's default, and the engine refuses what it
                # cannot fit with its own reason.
                kwargs["selection_estimand"] = estimands[0]
            return CTMLE(**kwargs)
        if isinstance(method, DRTMLEMethod):
            return DRTMLE(**kwargs)
        if isinstance(method, AdaptiveIPTWMethod):
            return AdaptiveIPTW(**kwargs)
        return TMLE(**kwargs)

    def _select_point_parameters(self, result: TMLEResult, method: EstimationMethod) -> TMLEResult:
        if (
            not isinstance(self.estimand, CounterfactualMean)
            or self.estimand.treatment is None
            or self.functional.target != "ey"
        ):
            return result
        data = result.data
        if self.estimand.treatment not in data.treatment_levels:
            raise DataError(
                f"treatment {self.estimand.treatment!r} is not available; "
                f"choose from {list(data.treatment_levels)}"
            )
        # Compose the alias from the arm label the estimator itself used, not from the value
        # the caller typed.  A numeric arm arrives as a float level, so ``treatment=1`` built
        # ``ey[1]`` while the fit reported ``ey[1.0]``; nothing matched, and the narrowing
        # returned an empty result rather than raising.  Resolving through ``arm_label`` is
        # the same "compose the known names forward" rule the parameter keys follow.
        code = float(data.treatment_levels.index(self.estimand.treatment))
        alias = parameter_name("ey", arm=data.arm_label(code))
        estimates = {
            name: value
            for name, value in result.estimates.items()
            if name == alias or name.startswith(f"{alias}[")
        }
        if not estimates:
            raise CleverlyError(
                f"selecting {self.estimand.treatment!r} kept none of the estimator's "
                f"parameters {list(result.estimates)}; expected {alias!r}"
            )
        return replace(
            result,
            estimates=estimates,
            simultaneous=_narrow_bands(result, estimates, method),
            bootstrap=_narrow_bootstrap(result.bootstrap, estimates),
        )

    def _point_parameter_keys(self, result: TMLEResult) -> dict[str, ParameterKey]:
        data = result.data
        target = self.functional.target
        reference_code = result.config.reference_arm
        reference = data.arm_label(reference_code) if self.functional.axis == "arm" else None
        base: dict[str, ParameterKey] = {}
        if self.functional.axis == "arm":
            if target == "ey":
                for code in data.arm_codes:
                    value = data.arm_label(code)
                    alias = parameter_name("ey", arm=value)
                    base[alias] = ParameterKey(alias, target, value=value)
            elif target == "ey1":
                base[target] = ParameterKey(target, target, value=data.arm_label(1.0))
            elif target == "ey0":
                base[target] = ParameterKey(target, target, value=data.arm_label(0.0))
            elif target in {"ate", "att", "atc", "rr", "or"}:
                for code in data.arm_codes:
                    if code == reference_code:
                        continue
                    value = data.arm_label(code)
                    alias = arm_alias(
                        target,
                        arm=value,
                        versus=reference,
                        collapse=data.is_binary_treatment,
                    )
                    base[alias] = ParameterKey(alias, target, value=value, reference=reference)
            elif target in {"par", "paf"}:
                alias = arm_alias(target, arm=reference, collapse=data.is_binary_treatment)
                base[alias] = ParameterKey(alias, target, value=reference)
            elif target == "ey_obs":
                base[target] = ParameterKey(target, target)
        else:
            state = {
                "regime": result.nuisance.regimes,
                # The fold-local rule is carried as a one-regime set named by the rule.
                "learned_rule": result.nuisance.regimes,
                "policy": result.nuisance.policies,
                "rr_tilt": result.nuisance.policies,
                "ipsi": result.nuisance.incremental,
                "msm": result.nuisance.msm,
                "effect_modification": result.nuisance.effect_modification,
            }[self.functional.axis]
            if state is None:
                raise CleverlyError(f"the {self.functional.axis} fit lost its structured state")
            if self.functional.axis in ("msm", "effect_modification"):
                assert isinstance(state, (MSMSet, EffectModificationSet))
                names = state.terms
            else:
                assert isinstance(state, (RegimeSet, PolicySet, IPSISet))
                names = state.names
            reference_name = names[int(state.reference)] if hasattr(state, "reference") else None
            if self.functional.axis == "learned_rule" and target.startswith("ate_"):
                base.update(self._learned_contrast_keys(result, tuple(names)))
            elif target.startswith("ey_"):
                for name in names:
                    alias = parameter_name(target, arm=name)
                    base[alias] = ParameterKey(alias, target, self.functional.axis, value=name)
            elif target.startswith("ate_"):
                for name in names:
                    if name == reference_name:
                        continue
                    alias = parameter_name(target, arm=name, versus=reference_name)
                    base[alias] = ParameterKey(
                        alias, target, self.functional.axis, value=name, reference=reference_name
                    )
            else:
                stem = "msm" if self.functional.axis == "msm" else target
                for term in names:
                    alias = parameter_name(stem, arm=term)
                    base[alias] = ParameterKey(alias, target, self.functional.axis, term=term)

        keys = dict(base)
        if data.has_strata:
            for code in range(data.n_strata):
                stratum = data.strata_levels[code]
                label = data.stratum_label(code)
                for alias, key in base.items():
                    conditional = stratum_alias(alias, label)
                    keys[conditional] = replace(key, alias=conditional, stratum=stratum)
        selected = {name: keys[name] for name in result.estimates if name in keys}
        if set(selected) != set(result.estimates):
            raise CleverlyError(
                "structured parameter keys disagree with the point estimator output: "
                f"{list(selected)} != {list(result.estimates)}"
            )
        return selected

    def _learned_contrast_keys(
        self, result: TMLEResult, names: tuple[str, ...]
    ) -> dict[str, ParameterKey]:
        """The keys of a learned-rule or optimal-rule contrast fit, one per reported name.

        ``names`` are the regime set's: the rule, then the known regimes.  The natural course
        sits outside the set, so its name comes from the engine.
        """
        target = self.functional.target
        axis = self.functional.axis
        rule, known = names[0], names[1:]
        natural = getattr(result.estimator, "natural_course", None)
        comparators = (*known, *(() if natural is None else (str(natural.name),)))
        value_stem = "ey_optimal_rule" if target == "ate_optimal_rule" else "ey_learned_rule"
        keys: dict[str, ParameterKey] = {}
        alias = parameter_name(value_stem, arm=rule)
        keys[alias] = ParameterKey(alias, value_stem, axis, value=rule)
        for name in known:
            alias = parameter_name("ey_known_regime", arm=name)
            keys[alias] = ParameterKey(alias, "ey_known_regime", axis, value=name)
        if natural is not None:
            alias = parameter_name("ey_natural_course", arm=str(natural.name))
            keys[alias] = ParameterKey(alias, "ey_natural_course", axis, value=str(natural.name))
        for name in comparators:
            alias = parameter_name(target, arm=rule, versus=name)
            keys[alias] = ParameterKey(alias, target, axis, value=rule, reference=name)
        return keys

    def _estimate_continuous(self, method: EstimationMethod) -> ContinuousSurvivalResult:
        """Fit the continuous-time one-step TMLE (X91 part G)."""
        assert self._study is not None
        data = self._study.data
        assert isinstance(data, ContinuousSurvivalData)
        result = self._continuous_engine(method).fit_data(data)
        if result.provenance is None or self.protocol is None:
            return result
        return replace(
            result,
            provenance=replace(result.provenance, protocol_fingerprint=self.protocol.fingerprint),
        )

    def _continuous_engine(self, method: EstimationMethod) -> ContinuousSurvivalTMLE:
        """The engine :meth:`_estimate_continuous` fits and :meth:`planned_fits` counts."""
        functional = self.functional
        return ContinuousSurvivalTMLE(
            functional.horizons or (),
            arms=functional.interventions,
            reference=functional.reference,
            restricted_horizons=functional.restricted_horizons,
            **continuous_kwargs(method),
        )

    def _longitudinal_engine(self, method: EstimationMethod) -> Any:
        """The engine :meth:`_estimate_longitudinal` fits and :meth:`planned_fits` counts."""
        functional = self.functional
        if isinstance(method, RieszTMLEMethod):
            from .riesz.longitudinal import RieszLTMLE

            return RieszLTMLE(
                functional.interventions,
                reference=functional.reference,
                **method.estimator_kwargs(longitudinal=True),
            )
        engine: type[Any] = (
            SDR
            if isinstance(method, SDRMethod)
            else IPSI
            if isinstance(method, IPSIMethod)
            else SequentialGComputation
            if isinstance(method, GComputationMethod)
            else SequentialIPW
            if isinstance(method, IPWMethod)
            else ParametricGFormula
            if isinstance(method, ParametricGFormulaMethod)
            else SurvivalCTMLE
            if isinstance(method, CollaborativeTMLEMethod)
            else SurvivalDRTMLE
            if isinstance(method, DRTMLEMethod)
            else LTMLE
        )
        restricted: dict[str, Any] = {}
        if functional.restricted_horizons:
            # Every grid time below the largest restriction time joins the fitted horizons,
            # since each restricted mean sums the risks there; ``None`` already fits them all.
            restricted = {
                "restricted_horizons": functional.restricted_horizons,
                "horizons": self._restricted_fit_horizons(),
            }
        return engine(
            functional.interventions,
            reference=functional.reference,
            msm=functional.msm,
            **{"horizons": functional.horizons, **restricted},
            **method.estimator_kwargs(longitudinal=True),
        )

    def _restricted_fit_horizons(self) -> tuple[float, ...] | None:
        """The declared horizons and every grid time below the largest restriction time.

        Grid times on a time grid and node indices on the wide layout, as ``horizons=``
        names them. ``None`` when the estimand declares no horizons, which fits every node.
        """
        functional = self.functional
        if functional.horizons is None:
            return None
        assert self._study is not None and isinstance(self._study.data, LongitudinalData)
        data = self._study.data
        node = max(
            restriction(tau, data.n_times, data.time_grid, "RMST")[0]
            for tau in functional.restricted_horizons
        )
        grid = data.time_grid
        below = [t if grid is None else grid[t - 1] for t in range(1, node)]
        if grid is None:
            return tuple(sorted({*(int(h) for h in functional.horizons), *below}))
        return tuple(sorted({*(float(h) for h in functional.horizons), *below}))

    def _estimate_longitudinal(self, method: EstimationMethod) -> LongitudinalResult:
        assert self._study is not None and isinstance(self._study.data, LongitudinalData)
        functional = self.functional
        estimator = self._longitudinal_engine(method)
        prefixes = {
            "ey_regime": ("ey_regimen[", "risk_regimen[", "cif_regimen["),
            "ate_regime": ("ate_regimen[", "risk_difference["),
            "ey_ipsi": ("ey_regimen[", "risk_regimen[", "cif_regimen["),
            "ate_ipsi": ("ate_regimen[", "risk_difference["),
            "msm_regimen": ("msm_regimen[",),
        }[functional.target]
        # The risks at grid times the fit added for the restricted means only are dropped too.
        declared = None
        if functional.horizons is not None and functional.restricted_horizons:
            declared = tuple(float(horizon) for horizon in functional.horizons)
        reported = _ReportedRows(prefixes, declared)
        # The engine's sparse-influence warning reads the rule, so it names a flagged row the
        # result drops as one, with the reported contrasts whose interval reads it.
        estimator._reported_rows = reported
        raw = estimator.fit(self._study.data)
        estimates = {
            name: raw.estimates[name]
            for name in reported.select(raw.estimates, raw.parameter_index, raw.data)
        }
        # The band narrows over the risks alone: a restricted mean never joins a band.
        banded = dict(estimates)
        contrast = functional.target in ("ate_regime", "ate_ipsi")
        restricted_index = {
            name: key
            for name, key in raw.restricted_index.items()
            if (key[1] is not None) == contrast
        }
        estimates.update({name: raw.estimates[name] for name in restricted_index})
        index = None
        if raw.parameter_index is not None:
            index = {name: raw.parameter_index[name] for name in banded}
        # Every draw keeps the same names as the report, so a per-draw functional, the
        # repeat spread and the narrowed band read the identified target's family only.
        repeats = tuple(
            replace(
                draw,
                estimates={name: draw.estimates[name] for name in estimates},
                replaced_support={
                    name: support
                    for name, support in draw.replaced_support.items()
                    if name in estimates
                },
                replaced_components={
                    (name, position): support
                    for (name, position), support in draw.replaced_components.items()
                    if name in estimates
                },
            )
            for draw in raw.repeats
        )
        raw = replace(
            raw,
            estimates=estimates,
            parameter_index=index,
            simultaneous=_narrow_bands(raw, banded, method),
            bootstrap=_narrow_bootstrap(raw.bootstrap, estimates),
            bootstrap_band=_narrow_bootstrap_band(raw, banded),
            repeats=repeats,
            restricted_index=restricted_index,
            restricted_weights={name: raw.restricted_weights[name] for name in restricted_index},
        )
        return replace(
            raw,
            identified_effect=self,
            provenance=replace(
                raw.provenance,
                protocol_fingerprint=(None if self.protocol is None else self.protocol.fingerprint),
            ),
            method=method,
            parameter_keys=self._longitudinal_parameter_keys(raw),
        )

    def _longitudinal_parameter_keys(self, result: LongitudinalResult) -> dict[str, ParameterKey]:
        """Structured keys read from the index the engine composed, not rebuilt beside it.

        ``LongitudinalResult.parameter_index`` already holds ``(label, cause, horizon)`` for
        every reported parameter, recorded where the name was built. This used to rebuild that
        grid as a cartesian product and zip it against the estimates positionally, so the
        length guard could catch a missing cell but never a mis-*pairing*: swapping the cause
        and horizon loops relabels every parameter of a competing-risks fit and raises nothing.
        The reference was recovered by looking for ``"ate_"`` in the alias, which is the
        display-name parsing the result contract forbids.

        The index's label is the regimen for a mean and the engine's composed contrast label
        for a contrast, so both spellings are composed forward from the declared regimens and
        matched -- never split apart again.
        """
        keys: dict[str, ParameterKey] = {}
        if result.parameter_index:
            reference = result.config.reference
            regimens = _regimen_roles(
                (item.label for item in (*result.config.regimens, *result.config.separable)),
                reference,
            )
            for alias, (
                regimen_label,
                versus,
                cause,
                node,
                measure,
            ) in result.restricted_index.items():
                keys[alias] = ParameterKey(
                    alias,
                    self.functional.target,
                    "regimen",
                    value=regimen_label,
                    reference=versus,
                    regimen=regimen_label,
                    cause=cause,
                    horizon=node,
                    measure="rmst" if measure == "rmst" else "rmtl",
                )
            for alias in result.estimates:
                if alias in result.restricted_index:
                    continue
                if alias not in result.parameter_index:
                    raise CleverlyError(
                        f"the longitudinal estimator reported {alias!r} with no entry in its "
                        "parameter index, so its regimen, cause, and horizon are unknown"
                    )
                label, cause, horizon = result.parameter_index[alias]
                role = (result.estimates[alias].scale, label)
                if role not in regimens:
                    raise CleverlyError(
                        f"parameter {alias!r} is indexed by {label!r}, which is neither a "
                        f"declared regimen nor a contrast against {reference!r}"
                    )
                sides = regimens[role]
                regimen, against = sides[0], sides[1] if len(sides) == 2 else None
                keys[alias] = ParameterKey(
                    alias,
                    self.functional.target,
                    "regimen",
                    value=regimen,
                    reference=against,
                    regimen=regimen,
                    cause=cause,
                    horizon=horizon,
                )
        elif result.msm is not None:
            # A working-model fit has no parameter index -- its parameters are indexed by
            # term -- so the names are composed forward from the declared terms and causes and
            # matched. The previous rule took the term at ``position % len(terms)``, which
            # assumed terms cycle fastest and dropped the cause entirely, so every parameter
            # of a competing-risks projection claimed to be about no cause in particular.
            composed = {
                (f"msm_regimen[{term}]" if cause is None else f"msm_regimen[{term}, {cause}]"): (
                    term,
                    cause,
                )
                for cause in (result.config.causes or (None,))
                for term in result.msm.terms
            }
            for name in result.estimates:
                if name not in composed:
                    raise CleverlyError(
                        f"working-model parameter {name!r} is not composed from the declared "
                        f"terms {list(result.msm.terms)}, so its term is unknown"
                    )
                term, cause = composed[name]
                keys[name] = ParameterKey(name, "msm_regimen", "msm", term=term, cause=cause)
        if set(keys) != set(result.estimates):
            raise CleverlyError(
                "structured parameter keys disagree with the longitudinal estimator output"
            )
        return keys


def _kept(data: Any, declared: Sequence[str]) -> tuple[str, ...]:
    """``declared`` without the text or category covariates the container screened away.

    A one-level text column is encoded as one indicator, which the constant-covariate screen
    drops with its warning; the design still names the column, and the comparison with the
    prepared container skips it rather than refusing a container built from that design.
    """
    held: set[str] = set(data.baseline_names)
    for block in data.time_varying_names:
        held.update(block)
    stems = {name.rpartition("@")[0] for name in held if "@" in name}
    screened = {
        encoding.column
        for encoding in getattr(data, "encodings", ())
        if not (set(encoding.generated) & (held | stems))
    }
    return tuple(name for name in declared if name not in screened)


def _column_names(*roles: Any) -> frozenset[str]:
    """The column names in ``roles``: names, sequences of them, and mappings to them."""
    names: set[str] = set()
    for role in roles:
        if role is None:
            continue
        if isinstance(role, str):
            names.add(role)
        elif isinstance(role, Mapping):
            names |= _column_names(*role.values())
        else:
            names |= _column_names(*role)
    return frozenset(names)


def _unused_columns(data: Any, design: StudyDesign) -> Any:
    """The columns of the caller's frame that ``design`` does not read, or ``None``.

    Only an external score (:meth:`IdentifiedEffect.assess_score`) reads them, and only a
    :class:`PointTreatment` study can assess one, so every other design keeps none.  The
    selection holds the unused columns alone, so a saved result does not store the used ones
    twice: they are in the prepared data.  The selection is a copy
    (:func:`~cleverly.utils.frames.own_frame`), so an edit of the caller's frame does not reach
    a score, and it does not pin the caller's whole block in memory.  ``None`` when every
    column is used or ``data`` is already prepared.
    """
    if not isinstance(design, PointTreatment) or not is_dataframe(data):
        return None
    roles = design._role_columns
    frame = as_frame(data)
    # By position: narwhals selects by string names only, and an unused column may carry any
    # label, such as the integer 7 beside the string "7".
    unused = [index for index, name in enumerate(frame.columns) if name not in roles]
    if not unused:
        return None
    return own_frame(frame[:, unused])


def _design_score(design: StudyDesign, data: CausalData, column: str) -> FloatArray:
    """An external score that names a column the design reads, from the prepared data.

    The study keeps a used column only as prepared, so a numeric adjustment column is read
    from the covariates, which hold it as supplied (a duplicate reads its retained twin).
    A two-phase adjustment column that is not in ``phase_one`` is held filled outside phase
    two, so it is refused.
    """
    if not isinstance(design, PointTreatment) or column not in design._role_columns:
        raise DataError(f"the score column {column!r} is not in the study's data")
    filled = () if data.two_phase is None else data.two_phase.filled
    if column in filled and column in design.adjustment:
        raise DataError(
            f"the score column {column!r} is an adjustment column recorded in phase two only, "
            "so the study holds it filled outside phase two. If it is recorded on every row, "
            "name it in phase_one="
        )
    twin = dict(data.duplicate_covariates).get(column, column)
    if column in design.adjustment and twin in data.covariate_names:
        return np.asarray(data.covariates[:, data.covariate_names.index(twin)], dtype=float)
    raise DataError(
        f"the score column {column!r} has a role in the design, and the study keeps such a "
        "column only as prepared, where only a retained numeric adjustment column holds its "
        "values as supplied. An external score is computed from adjustment columns by a rule "
        "fitted on other rows: add it to the data as a column of its own"
    )


def _source_names(data: Any, names: Sequence[str]) -> tuple[str, ...]:
    """``names`` with each generated indicator read as the covariate it encodes, in order."""
    return tuple(data.source_names(names))


def _replicate_facts(design: Any) -> tuple[tuple[str, ...], str] | None:
    """The columns and type of a declared or resolved replicate design, or ``None``."""
    return None if design is None else (tuple(design.columns), str(design.type))
