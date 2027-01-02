"""Typed estimation-method configuration for the causal-workflow API."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from dataclasses import fields as dataclass_fields
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, runtime_checkable

import numpy as np

from ._ratio_route import refuse_classifier_settings
from ._signature import hide_parameters
from ._typing import (
    ConditionalForm,
    FluctuationKind,
    FoldStrata,
    GBounds,
    IterateChoice,
    StoppingRule,
    SurvivalModel,
    TargetingMethod,
    TargetingScheme,
)
from .exceptions import MethodConfigurationError, Refusal, RefusalReason
from .fluctuation._score import (
    STEP_BOUND_ONE_STEP_REFUSAL,
    TARGETING_STEP_BOUND_ONE_STEP_REFUSAL,
    check_iterate,
    check_step_bound,
    check_stopping_rule,
)
from .inference.bootstrap import Resampling
from .inference.cluster_jackknife import (
    CLUSTER_VARIANCES,
    IPSI_JACKKNIFE_CONSTRUCTION,
    SDR_JACKKNIFE_CONSTRUCTION,
    ClusterVariance,
    jackknife_learner_refusal,
)
from .inference.multiplier import (
    DEFAULT_BAND_REFERENCE,
    DEFAULT_BAND_SCALE,
    DEFAULT_KIND,
    DEFAULT_N_REPLICATES,
    BandReference,
    BandScale,
    MultiplierKind,
    check_band_draws,
)
from .inference.replicate import (
    BOOTSTRAP_REFUSAL,
    POLICY_WEIGHTED_REFUSAL,
    REPLICATE_VARIANCES,
    ReplicateRoute,
    baseline_refusal,
    jackknife_beside_replicates,
)
from .learners._keeping import LATER_RELEASE_REFUSAL, check_keep_learners, refuse_keeping
from .learners._threads import check_threads_per_fit
from .learners.crossfit import SplitPlan, _cross_fit_policy_refusal
from .learners.library import _validate_learner
from .longitudinal.hazard import HAZARD_STEP_BOUND_ONE_STEP_REFUSAL
from .longitudinal.pooled_hazards import check_hazard_pooling
from .longitudinal.ratio_trim import check_ratio_trim
from .riesz._refusals import R_D1, R_O1, R_O2, R_O3, mechanism_learner_refusal
from .riesz.representers import (
    AnalyticRepresenter,
    DirectRiesz,
    ProvidedRepresenter,
    Representer,
)
from .utils.bounds import resolve_g_bounds
from .utils.memory import check_max_memory_bytes

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ._summary import Summary

__all__ = [
    "ADAPTIVE_IPTW_LONGITUDINAL_REFUSAL",
    "ATMLE_CV_FOLDS_REFUSAL",
    "ATMLE_CV_OFF_REFUSAL",
    "ATMLE_FIELDS",
    "ATMLE_REPEATS_REFUSAL",
    "BASELINE_BCA_REFUSAL",
    "BASELINE_HAZARD_POOLING_REFUSAL",
    "BASELINE_POINT_REFUSAL",
    "BASELINE_POLICY_VARIANCE_REFUSAL",
    "BASELINE_RATIO_TRIM_REFUSAL",
    "DOSE_RESPONSE_FIELDS",
    "DOSE_RESPONSE_FOLD_FIELDS",
    "DOSE_RESPONSE_FOLD_REFUSAL",
    "DOSE_RESPONSE_GAP_FIELDS",
    "ENGINE_ONLY",
    "IPSI_NO_FLUCTUATION",
    "IPSI_POINT_REFUSAL",
    "IPSI_POLICY_VARIANCE_REFUSAL",
    "IPSI_RATIO_TRIM_REFUSAL",
    "IPW_POINT_REFUSAL",
    "LTMLE_TILT_REFUSAL",
    "NODE_BOUNDS_MSM_REFUSAL",
    "REPEATED_OUTCOME_REFUSAL",
    "RIESZ_TARGETING_SHORTCUTS",
    "SDR_POINT_REFUSAL",
    "SDR_TILT_REFUSAL",
    "SHORTCUTS",
    "AdaptiveIPTWMethod",
    "AdaptiveTMLEMethod",
    "CollaborativeTMLEMethod",
    "CrossFitting",
    "DRTMLEMethod",
    "EPMethod",
    "EstimationMethod",
    "GComputationMethod",
    "IPSIMethod",
    "IPWMethod",
    "Inference",
    "MethodAvailabilities",
    "MethodAvailability",
    "ModelSpec",
    "ParametricGFormulaMethod",
    "RieszTMLEMethod",
    "RieszTargeting",
    "Runtime",
    "SDRMethod",
    "TMLEMethod",
    "Targeting",
    "baseline_no_fluctuation_refusal",
    "dose_response_estimator_kwargs",
    "memory_budget_refusal",
    "node_bounds_refusal",
    "sdr_no_fluctuation_refusal",
]


#: Why the SDR estimator refuses a fluctuation setting. The setting has no meaning on an
#: estimator with no fluctuation, so the code is the one :data:`IPSI_NO_FLUCTUATION` takes.
#: The alternative holds ``{name}``, the engine's own name for the setting, which
#: :func:`sdr_no_fluctuation_refusal` fills in.
_SDR_NO_FLUCTUATION = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "the SDR estimator fits no fluctuation, so it has no logistic shrink, iteration limit or "
    "score tolerance.",
    alternative="LTMLE takes {name}=, so pass the setting there.",
)
#: Why a baseline estimator refuses a fluctuation setting.  The alternative holds ``{name}``,
#: which :func:`baseline_no_fluctuation_refusal` fills in.
_BASELINE_NO_FLUCTUATION = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "{estimator} fits no fluctuation, so it has no logistic shrink, iteration limit or score "
    "tolerance.",
    alternative="LTMLE takes {name}=, so pass the setting there.",
)
#: Why a baseline estimator refuses ``ratio_trim=``.
BASELINE_RATIO_TRIM_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "the baseline estimators (sequential g-computation, sequential IPW and the parametric "
    "g-formula) do not apply ratio_trim=. The trim follows lmtp's rule for the per-node "
    "density ratios of a targeted fit.",
    alternative="Omit ratio_trim=, or trim the ratios of an LTMLE or SDR fit.",
)
#: Why a baseline estimator refuses ``hazard_pooling="pooled"``.
BASELINE_HAZARD_POOLING_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "the baseline estimators (sequential g-computation, sequential IPW and the parametric "
    "g-formula) fit their own per-node parametric models and do not read a pooled "
    "censoring hazard.",
    alternative="Pass hazard_pooling='node', or fit LTMLE or SDR for a pooled censoring hazard.",
)
#: Why a point-treatment functional refuses ``method="gcomp"``, ``method="ipw"`` and
#: ``method="parametric_gformula"``.
BASELINE_POINT_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "sequential g-computation, sequential IPW and the parametric g-formula are the baselines "
    "of a longitudinal fit.",
    alternative="A point-treatment functional fits tmle, drtmle or collaborative_tmle.",
)
#: Why a point-treatment functional refuses ``method="ipw"`` (Q30). It names the point-treatment
#: IPW estimate beside the targeted estimators.
IPW_POINT_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "sequential IPW is the baseline of a longitudinal fit.",
    alternative=(
        "A point-treatment functional fits tmle, drtmle or collaborative_tmle. "
        "adaptive_iptw is the point-treatment IPW estimate."
    ),
)
#: Why a longitudinal design refuses ``method="adaptive_iptw"`` (R12).
ADAPTIVE_IPTW_LONGITUDINAL_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "Adaptive IPTW has no longitudinal derivation.",
    alternative="Use SequentialIPW (method='ipw').",
)
#: Why a point-treatment functional refuses ``method="sdr"`` (R4).
SDR_POINT_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "the SDR estimator is the sequential regression of a longitudinal fit.",
    alternative="A point-treatment functional fits tmle, drtmle or collaborative_tmle.",
)
#: Why ``LTMLE`` refuses an odds tilt with an estimated mechanism (R1 in ``test_ipsi_e2e.py``).
LTMLE_TILT_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "an odds tilt reads the estimated treatment mechanism, so its influence function has a "
    "mechanism term at every node (Kennedy 2019, Theorem 2), and LTMLE fits no mechanism "
    "fluctuation over time.",
    alternative=(
        "Fit IPSI(regimens=[Incremental(2.0), ...]), which runs Kennedy's cross-fitted "
        "estimator. With a known treatment mechanism, LTMLE fits the tilt as a known "
        "stochastic policy."
    ),
)
#: Why ``SDR`` refuses an odds tilt (R2 in ``test_ipsi_e2e.py``).
SDR_TILT_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "the SDR estimator needs a policy that does not depend on the observed-data law (Díaz, "
    "Williams, Hoffman and Schenck 2023, Section 4). An odds tilt reads the treatment "
    "mechanism, so its estimator is not doubly robust (Kennedy 2019, Section 3.3).",
    alternative="Fit IPSI(regimens=[...]).",
)
#: Why an estimator outside ``REPEATED_OUTCOME_KINDS`` refuses a repeated outcome (R7,
#: ``refuse_repeated_outcome``).  ``{name}`` is the refusing class and ``{kinds}`` the
#: estimators that fit one, which ``repeated_outcome_refusal`` fills in.
REPEATED_OUTCOME_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "{name} has no per-horizon reduction for a repeated outcome (outcome=Repeated([...])).",
    alternative=(
        "{kinds} fit{verb} one. Each horizon is the end-of-study fit of the panel truncated "
        "after it."
    ),
)
#: Why an estimator with no logistic node fluctuation refuses ``node_bounds=``. The condition
#: holds ``{estimator}``, which :func:`node_bounds_refusal` fills in.
_NODE_BOUNDS_NO_FLUCTUATION = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "{estimator} fits no logistic node fluctuation, so a node bound has nothing to bound.",
    alternative="LTMLE(node_bounds=...) bounds the logistic fluctuation of each node.",
)
#: Why ``node_bounds=`` meets a working model over regimens (``msm=``) today.
NODE_BOUNDS_MSM_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "node_bounds= bounds the intercept fluctuation of a per-regimen mean. A working model over "
    "regimens pools one fluctuation across the regimens, and its bounded form is not built.",
    alternative="Fit node_bounds= without msm=, and report the regimen levels.",
    roadmap="X78",
)
#: Why the IPSI estimator refuses a fluctuation setting (R5 in ``test_ipsi_e2e.py``).
IPSI_NO_FLUCTUATION = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "IPSI fits no fluctuation: Kennedy's estimator averages the influence function at the "
    "fitted nuisances, so it has no logistic shrink, iteration limit, score tolerance or "
    "submodel.",
)
#: Why the IPSI estimator refuses ``ratio_trim=``.
IPSI_RATIO_TRIM_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "IPSI does not apply ratio_trim=. The trim follows lmtp's rule for a per-node density "
    "ratio, and an IPSI tilt node has no such ratio in its weight.",
    alternative="Omit ratio_trim=, or trim a static, dynamic or policy regimen with LTMLE or SDR.",
)
#: Why ``method="sdr"`` and ``method="ipsi"`` refuse the hazard and isotonic settings.
SURVIVAL_CURVE_TMLE_ONLY = (
    "survival_model=, a hazard targeting= algorithm, step_size= and isotonic= are settings of "
    "the targeted fit, method='tmle'. The {method} estimator fits no hazard, and no "
    "registered study measures its projected curve. Fit method='tmle', or remove them"
)
#: Why a point treatment refuses the IPSI estimator (R8 in ``test_ipsi_e2e.py``).
IPSI_POINT_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "IPSI fits a LongitudinalData panel.",
    alternative="For a point treatment fit TMLE(incremental=[...]), or pass a one-node panel.",
)


def baseline_no_fluctuation_refusal(name: str, estimator: str) -> Refusal:
    """The refusal of a fluctuation setting on a baseline fit.

    Parameters
    ----------
    name : str
        The engine's name for the refused setting, such as ``"alpha"``.
    estimator : str
        The refusing estimator's class name, such as ``"ParametricGFormula"``.

    Returns
    -------
    Refusal
        An :attr:`~cleverly.exceptions.RefusalReason.INVALID_DECLARATION` record that names
        ``estimator``, whose alternative names ``name`` as the setting ``LTMLE`` takes.
    """
    return replace(
        _BASELINE_NO_FLUCTUATION,
        condition=str(_BASELINE_NO_FLUCTUATION.condition).format(estimator=estimator),
        alternative=str(_BASELINE_NO_FLUCTUATION.alternative).format(name=name),
    )


def node_bounds_refusal(estimator: str) -> Refusal:
    """The refusal of ``node_bounds=`` on an estimator with no logistic node fluctuation.

    Parameters
    ----------
    estimator : str
        The refusing estimator, such as ``"the SDR estimator"``.

    Returns
    -------
    Refusal
        An :attr:`~cleverly.exceptions.RefusalReason.INVALID_DECLARATION` record whose
        alternative names ``LTMLE(node_bounds=...)``.
    """
    return replace(
        _NODE_BOUNDS_NO_FLUCTUATION,
        condition=str(_NODE_BOUNDS_NO_FLUCTUATION.condition).format(estimator=estimator),
    )


def sdr_no_fluctuation_refusal(name: str) -> Refusal:
    """The refusal of a fluctuation setting on an SDR fit.

    Parameters
    ----------
    name : str
        The engine's name for the refused setting, such as ``"alpha"``.

    Returns
    -------
    Refusal
        An :attr:`~cleverly.exceptions.RefusalReason.INVALID_DECLARATION` record, as
        :data:`IPSI_NO_FLUCTUATION` is, whose alternative names ``name`` as the setting
        ``LTMLE`` takes.
    """
    return replace(
        _SDR_NO_FLUCTUATION,
        alternative=str(_SDR_NO_FLUCTUATION.alternative).format(name=name),
    )


@hide_parameters()
@dataclass(frozen=True)
class MethodAvailability:
    """Report whether a method can estimate an identified effect.

    Parameters
    ----------
    name : str
        Method name accepted by ``estimate(method=...)``.
    available : bool
        Whether the method supports the identified functional. The record is per method
        name. A configuration of an available method can still refuse before any learner.
    refusal : Refusal or None
        The record of the refusal when ``available`` is false: its reason code, the failed
        condition and the alternative. :attr:`reason` is its text, and a selection of the
        method can add the method and estimand names to the condition.
    only : str or None, default=None
        When ``available`` is true but the method's default configuration refuses, the
        setting it needs. Pass strategy options on a method object, such as
        ``CollaborativeTMLEMethod(strategy='derivative')``. Ordinary TMLE generally needs
        ``q_bounds=(lower, upper)`` for cross-fitting a continuous outcome. With missing
        continuous outcomes, the natural-course mean and attributable risk need bounds
        even with ``cross_fit=False``. A continuous conditional log ratio requires a
        nonnegative outcome and a lower bound of zero. ``None`` when the default fits.
    """

    name: str
    available: bool
    refusal: Refusal | None = None
    only: str | None = None
    _rule_value: bool = field(default=False, repr=False, compare=False)

    @property
    def interval_note(self) -> str | None:
        """The interval condition or theory gap determined by this method."""
        from ._cautions import DR_ESTIMATED, DR_KNOWN

        if not self.available:
            return None
        if self._rule_value:
            return "The interval for a learned rule value or contrast is experimental."
        if self.name in {"drtmle", "survival_drtmle"}:
            return f"{DR_ESTIMATED} {DR_KNOWN}"
        if self.name == "atmle":
            return "The working-model interval with external data is experimental."
        return None

    @property
    def reason(self) -> str | None:
        """The text of :attr:`refusal`, or ``None`` when the method is available."""
        return None if self.refusal is None else self.refusal.message()

    def __repr__(self) -> str:
        from ._summary import short_repr

        if self.available:
            return short_repr("MethodAvailability", (("", self.name), ("", "fits")))
        code = getattr(getattr(self.refusal, "reason", None), "value", None)
        state = "does not fit" if code is None else f"does not fit: {code}"
        return short_repr("MethodAvailability", (("", self.name), ("", state)))


class MethodAvailabilities(tuple[MethodAvailability, ...]):
    """The methods that can and cannot estimate one identified question.

    A tuple of :class:`MethodAvailability`, one per method name, so iteration, indexing
    and comparison with a tuple work as on any tuple; slicing and ``+`` give plain tuples.
    :meth:`summary` prints them as a table and :meth:`to_frame` returns them as a
    dataframe. :meth:`cleverly.IdentifiedEffect.available_methods` returns one.

    Parameters
    ----------
    records : iterable of MethodAvailability
        One record per method.
    question : str or None, default=None
        The question in plain words, which the summary prints. Equality ignores it.
    backend : str or None, default=None
        The dataframe backend of the study the records came from, which :meth:`to_frame`
        returns by default. Equality ignores it.

    See Also
    --------
    cleverly.IdentifiedEffect.available_methods : What returns this object.

    Examples
    --------
    >>> from cleverly import MethodAvailability
    >>> from cleverly.methods import MethodAvailabilities
    >>> methods = MethodAvailabilities([MethodAvailability("tmle", True)])
    >>> [record.name for record in methods if record.available]
    ['tmle']
    >>> methods.summary().facts["Methods that fit"]
    '1 of 1'
    """

    question: str | None
    backend: str | None

    def __new__(
        cls,
        records: Iterable[MethodAvailability] = (),
        *,
        question: str | None = None,
        backend: str | None = None,
    ) -> MethodAvailabilities:
        made = super().__new__(cls, records)
        made.question = question
        made.backend = backend
        return made

    def __getnewargs_ex__(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        return (tuple(self),), {"question": self.question, "backend": self.backend}

    def summary(self, *, detail: Literal["short", "full"] = "short") -> Summary:
        """Return the printed table of the methods.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds why each method that does not fit does not.

        Returns
        -------
        Summary
            A ``str`` whose text is the printed table; a notebook renders it as HTML.
        """
        from ._summary._setup import methods_summary

        return methods_summary(self, self.question, detail)

    def to_frame(self, backend: str | None = None) -> Any:
        """Return one row per method.

        Parameters
        ----------
        backend : {"pandas", "polars", "pyarrow"} or None, default=None
            Dataframe backend to return. ``None`` uses the backend of the study the records
            came from, else pandas when installed, then the first available backend.

        Returns
        -------
        dataframe
            Columns ``method``, ``available``, ``only``, ``interval_note``,
            ``reason_code`` and ``reason``.
        """
        from .utils.frames import frame_from_dict

        return frame_from_dict(
            {
                "method": [record.name for record in self],
                "available": [record.available for record in self],
                "only": [record.only for record in self],
                "interval_note": [record.interval_note for record in self],
                "reason_code": [
                    None
                    if record.refusal is None
                    else getattr(record.refusal.reason, "value", str(record.refusal.reason))
                    for record in self
                ],
                "reason": [record.reason for record in self],
            },
            backend=backend if backend is not None else self.backend,
        )

    def __repr__(self) -> str:
        from ._summary import short_repr

        fitting = [record.name for record in self if record.available]
        others = len(self) - len(fitting)
        return short_repr(
            "MethodAvailabilities",
            (("fit", ", ".join(fitting) or "none"), ("", f"{others} do not")),
        )

    def _repr_html_(self) -> str:
        return self.summary().as_html()


@dataclass(frozen=True)
class ModelSpec:
    """Configure nuisance learning for TMLE methods.

    Parameters
    ----------
    outcome_learner : estimator or None
        Outcome-regression learner. ``None`` uses the default library.
    treatment_learner : estimator or None
        Treatment-mechanism learner.
    missingness_learner : estimator or None
        Observation learner.  It fits the outcome observation mechanism and, for a declared
        missing treatment, the treatment observation mechanism ``P(Delta_A = 1 | W)``.
    intermediate_learner : estimator or None
        Intermediate-variable learner for controlled direct effects.
    pseudo_learner : estimator or None
        Sequential pseudo-outcome learner.  A mediation fit regresses its pseudo-outcomes
        ``u`` and ``v`` on the treatment and the covariates with it.
    mediated_treatment_learner : estimator or None
        The learner of ``P(A = a | M, W)`` in a mediation fit; ``None`` takes
        ``treatment_learner``.  Every other fit refuses it.
    mediated_intermediate_learner : estimator or None
        The learner of ``P(Z = 1 | A, M, W)`` in a mediation fit; ``None`` takes
        ``intermediate_learner``, which fits ``P(Z = 1 | A, W)`` there.  Every other fit
        refuses it.
    censoring_learner : estimator or None
        Longitudinal observation-mechanism learner.
    competing_learner : estimator or None
        Learner of the prevented-cause factor of a design that declares ``eliminate=``.
        ``None`` uses the censoring learner.
    sampling_learner : estimator or None
        Classifier of the phase-two indicator on the phase-one columns of a two-phase design,
        fitted when no ``sampling_probability=`` is declared.  ``None`` uses the default
        library.  Only the point TMLE reads it; see :mod:`cleverly.estimators.two_phase`.
    phase_one_learner : estimator or None
        Regression of each full-data curve on the phase-one columns among the phase-two rows
        of a two-phase design.  ``None`` uses the default library.  Only the point TMLE reads
        it.
    density_bins : int or None
        The core bin count of a continuous-treatment conditional density: that many
        equal-mass bins, whose wide outer bins are then refined so that each refined bin
        still holds at least 20 rows (:func:`~cleverly.learners.bin_edges`).  ``None`` grows
        the core count with the sample, ``max(20, ceil(2 n^(1/3)))``.  A growing count is
        necessary for a consistent density, and the hazard learner must also be consistent.
        It applies only where the density route runs, and setting it makes ``ratio=None``
        resolve to that route.
    ratio : {"density", "classifier"} or None
        How a modified treatment policy's density ratio is estimated.  ``"density"`` divides
        two fitted conditional densities.  ``"classifier"`` reads the odds of a stacked
        classifier (Díaz et al. 2023, Section 5.4).  It applies to a point fit with
        ``ModifiedTreatmentPolicy`` and to a longitudinal fit with a continuous or vector
        node.  ``None``, the default, chooses per fit: the classifier for a policy on a
        continuous or vector dose, and the density otherwise, or when ``density_bins`` is
        set, the treatment learner declares ``bin_design``, the treatment mechanism is
        declared, or the method reads the density only.  The result records the route and
        the rule that chose it.  ``"classifier"`` with ``density_bins`` or a ``bin_design``
        learner is refused, and a study refuses it where no policy ratio is estimated.
    screen_treatment : bool
        Whether to keep only the treatment-model covariates that predict the outcome with
        the treatment held fixed, selected inside each training set by a cross-validated
        lasso (:func:`~cleverly.learners.screen_by_outcome`), as R's ``prescreenW.g``.
    min_retain : int or None
        The fewest covariates screening keeps.  ``None`` is R's
        ``min(ceil(n_eff / 20), p)``, which keeps every covariate unless ``p`` is large
        next to the effective sample size.
    hazard_pooling : {"node", "pooled"}
        How a longitudinal fit estimates its censoring mechanism.  ``"node"`` fits one model
        per node.  ``"pooled"`` fits one model over every at-risk unit and node, with the
        node's grid time as a column, as ``survtmle`` does.  Under
        ``survival_model="hazard"`` it also fits each cause's hazard once over the eligible
        rows of every node.  It needs one baseline treatment and no time-varying covariate.
    outcome_by_arm : bool
        Whether to fit one outcome regression per treatment arm, each on the arm's rows and
        the covariates alone (R's ``drtmle(stratify=TRUE)``).  The default fits one regression
        on the covariates and the treatment.  A continuous dose has no arms and is refused,
        and so is a longitudinal design.
    survival_model : {"iterated_mean", "hazard"} or None
        How a longitudinal fit models a survival curve.  ``"hazard"`` targets the
        cause-specific hazards of a held baseline treatment; see
        :class:`~cleverly.longitudinal.LTMLE`.  ``None``, the default, is the method's own
        model: ``"hazard"`` for :class:`CollaborativeTMLEMethod` and :class:`DRTMLEMethod` on
        an event outcome over time (the :class:`~cleverly.longitudinal.SurvivalCTMLE` and
        :class:`~cleverly.longitudinal.SurvivalDRTMLE` routes), and ``"iterated_mean"``
        everywhere else.  A point-treatment fit refuses ``"hazard"``.
    hazard_library : tuple or None
        The hazard learners of every cause on ``TimeToEvent(grid="continuous")``, from which
        cross-validation selects; see :class:`~cleverly.survival.ContinuousSurvivalTMLE`.
        ``None`` takes three unstratified Cox models. Any other design refuses it, because a
        binned fit regresses with ``outcome_learner``.
    censoring_library : tuple or None
        The hazard learners of the censoring hazard on ``TimeToEvent(grid="continuous")``.
        ``None`` takes the same three Cox models. Any other design refuses it, because a
        binned fit models censoring with ``censoring_learner``.

    See Also
    --------
    TMLEMethod : Method configuration this object is the model half of.
    cleverly.SuperLearner : Ensemble to pass when one learner is not enough.
    CrossFitting : How the learners set here are fitted out of fold.

    Examples
    --------
    >>> from cleverly import ModelSpec
    >>> from sklearn.linear_model import LinearRegression
    >>> models = ModelSpec(outcome_learner=LinearRegression())
    >>> type(models.outcome_learner).__name__
    'LinearRegression'

    Fit one outcome regression for each treatment arm, as ``drtmle(stratify=TRUE)`` does:

    >>> ModelSpec(outcome_learner=LinearRegression(), outcome_by_arm=True).outcome_by_arm
    True
    """

    outcome_learner: Any = None
    treatment_learner: Any = None
    missingness_learner: Any = None
    intermediate_learner: Any = None
    pseudo_learner: Any = None
    mediated_treatment_learner: Any = None
    mediated_intermediate_learner: Any = None
    censoring_learner: Any = None
    competing_learner: Any = None
    sampling_learner: Any = None
    phase_one_learner: Any = None
    density_bins: int | None = None
    ratio: Literal["density", "classifier"] | None = None
    screen_treatment: bool = False
    min_retain: int | None = None
    hazard_pooling: str = "node"
    outcome_by_arm: bool = False
    survival_model: SurvivalModel | None = None
    hazard_library: tuple[Any, ...] | None = None
    censoring_library: tuple[Any, ...] | None = None

    def __post_init__(self) -> None:
        check_hazard_pooling(self.hazard_pooling)
        for name in ("hazard_library", "censoring_library"):
            library = getattr(self, name)
            if library is None:
                continue
            if isinstance(library, (str, bytes)) or not isinstance(library, Iterable):
                raise MethodConfigurationError(
                    f"{name}= takes a sequence of hazard learners or None; got {library!r}",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
            library = tuple(library)
            if not library:
                raise MethodConfigurationError(
                    f"{name}= holds at least one hazard learner; None takes the default library",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
            object.__setattr__(self, name, library)
        for name in (
            "outcome_learner",
            "treatment_learner",
            "missingness_learner",
            "intermediate_learner",
            "pseudo_learner",
            "mediated_treatment_learner",
            "mediated_intermediate_learner",
            "censoring_learner",
            "competing_learner",
            "sampling_learner",
            "phase_one_learner",
        ):
            _validate_learner(getattr(self, name), name)
        if self.ratio not in (None, "density", "classifier"):
            raise MethodConfigurationError(
                f"ratio must be None, 'density' or 'classifier'; got {self.ratio!r}"
            )
        refuse_classifier_settings(self.ratio, self.density_bins, self.treatment_learner)


@dataclass(frozen=True)
class CrossFitting:
    """Configure outer and learner-level sample splitting.

    Parameters
    ----------
    enabled : bool, default=True
        Whether to estimate nuisances out of fold.
    n_folds : int, default=10
        Number of outer folds. One split needs at least five realized folds for ``TMLE``,
        ``LTMLE``, ``SDR`` and ``IPSI``.
    learner_folds : int, default=5
        Folds of the model selection inside each training set: the default Super Learner's
        scoring of its candidates, and the penalty or library selection of the adaptive,
        collaborative and survival fits. An explicit :class:`~cleverly.learners.SuperLearner`
        keeps its own ``n_folds``. At least 2.
    repeats : int, default=1
        Independent outer-fold assignments to combine by their median, on a point-treatment
        or a longitudinal design. A learned-rule value combines them by their mean. A value
        above one requires ``enabled=True``.
    stratify_by : {"none", "treatment", "treatment+outcome"}, default="none"
        Fold-stratification policy. ``"none"`` draws folds that read neither the
        treatment nor the outcome, and it is the only value a fit that draws a split
        accepts. ``"treatment"`` and ``"treatment+outcome"`` are refused with
        ``enabled=True``, and refused at every setting by selector-based
        :class:`CollaborativeTMLEMethod` fits, whose search draws selection folds without
        cross-fitting. In-sample outcome-adaptive fits draw no such split and accept the
        unused declaration. No shipped result covers a partition read off the data the
        fit then conditions on.
    targeting_scheme : {"pooled", "fold"}, default="pooled"
        Pooled or fold-specific targeting scheme. Under ``"fold"`` a working model's rows
        must identify the update in every validation fold. A fold without its own
        coefficients leaves the estimate and drops them from the fold-evaluated report.
    fold_evaluation : bool, default=False
        Whether to retain fold-evaluated CV-TMLE estimates.
    split_plan : SplitPlan, optional
        Reusable outer-fold assignments in repeat-major order. The plan must record
        how :func:`~cleverly.learners.random_partition` drew each repeat, as
        ``result.split_plan`` from an unstratified fit does. A plan without that record
        is refused here.

    See Also
    --------
    TMLEMethod : Method configuration this object is the splitting half of.
    Targeting : Whether the fluctuation is pooled or fitted per fold.
    SplitPlan : Reusable outer-fold assignments accepted by this configuration.
    cleverly.learners.make_folds : The partition this configuration asks for.

    Examples
    --------
    Fewer folds, combined over three independent splits:

    >>> from cleverly import CrossFitting
    >>> folds = CrossFitting(n_folds=5, repeats=3)
    >>> folds.n_folds, folds.repeats
    (5, 3)

    Turn cross-fitting off to fit every nuisance on all the rows:

    >>> CrossFitting(enabled=False).enabled
    False
    """

    enabled: bool = True
    n_folds: int = 10
    learner_folds: int = 5
    repeats: int = 1
    stratify_by: FoldStrata = "none"
    targeting_scheme: TargetingScheme = "pooled"
    fold_evaluation: bool = False
    split_plan: SplitPlan | None = None

    def __post_init__(self) -> None:
        # One ordered message source, two exception contracts: the engine raises
        # ValueError for the same inputs. ``n_bootstrap`` lives on ``Inference``, so
        # ``TMLEMethod.__post_init__`` asks the bootstrap question, and whether the
        # method is a collaborative one is a fact about the method rather than about
        # this group, so ``CollaborativeTMLEMethod`` asks the selection-fold question.
        # See ``_cross_fit_policy_refusal``.
        refusal = _cross_fit_policy_refusal(
            cross_fit=self.enabled,
            n_folds=self.n_folds,
            repeats=self.repeats,
            split_plan=self.split_plan,
            stratify_folds=self.stratify_by,
            option_name="enabled",
        )
        if refusal is not None:
            raise MethodConfigurationError.from_refusal(refusal)
        folds = self.learner_folds
        if isinstance(folds, bool) or not isinstance(folds, (int, np.integer)) or folds < 2:
            raise MethodConfigurationError(
                "CrossFitting(learner_folds=...) sets the folds a learner's own cross-validation "
                f"splits each training set into, which needs at least 2; got {folds!r}.",
                alternative="Pass an integer of at least 2; the default is 5.",
            )


#: The sample size a construction-time ``g_bounds`` check resolves ``"auto"`` at: any size
#: of at least three, since only the form of the value is checked there.
_CHECK_N = 100.0


def _check_targeting_bounds(targeting: Targeting) -> None:
    """Refuse a malformed ``g_bounds``, ``q_bounds`` or ``submodel_alpha`` at construction.

    The checks are the ones every engine shares, so a value that fails here would fail in
    the fit, some only after the learners (X150-F1). The ranges an engine narrows further
    (a point propensity bound below one half) stay with that engine.
    """
    alpha = targeting.submodel_alpha
    if alpha != "auto" and (
        isinstance(alpha, bool) or not (isinstance(alpha, Real) and 0.5 < alpha < 1.0)
    ):
        raise MethodConfigurationError(
            f"submodel_alpha must be 'auto' or lie in (0.5, 1); got {alpha!r}. A number bounds "
            "predicted probabilities into [1 - submodel_alpha, submodel_alpha].",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    spec = targeting.g_bounds
    if isinstance(spec, Real) and not isinstance(spec, bool):
        if not 0.0 < spec < 1.0:
            resolve_g_bounds(spec, _CHECK_N)
    else:
        pair = None if isinstance(spec, str) else _finite_pair(spec)
        # A pair with upper bound one is a cumulative longitudinal bound, which the point
        # rule refuses and the longitudinal engines read; every other form must pass the
        # point rule, whose message names the form the value fails.
        if pair is None or not 0.0 < pair[0] < pair[1] == 1.0:
            resolve_g_bounds(spec, _CHECK_N)
    if targeting.q_bounds is not None:
        pair = _finite_pair(targeting.q_bounds)
        if pair is None or not pair[0] < pair[1]:
            raise MethodConfigurationError(
                "q_bounds must be None or a pair (lower, upper) of finite numbers with "
                f"lower < upper; got {targeting.q_bounds!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )


def _finite_pair(spec: object) -> tuple[float, float] | None:
    """``spec`` as two finite floats, or ``None`` when it is not such a pair."""
    if isinstance(spec, str):
        return None
    try:
        values = [float(value) for value in spec]  # type: ignore[attr-defined]
    except (TypeError, ValueError):
        return None
    if len(values) != 2 or not bool(np.all(np.isfinite(values))):
        return None
    return values[0], values[1]


@dataclass(frozen=True)
class Targeting:
    """Configure fluctuation, nuisance bounds, and solver behavior.

    Parameters
    ----------
    fluctuation : {"logistic", "linear"}, default="logistic"
        Fluctuation submodel family.
    algorithm : {"iterative", "one_step"}, default="iterative"
        Targeting algorithm.
    g_bounds : {"auto"}, float, or tuple of float, default="auto"
        Treatment or cumulative-mechanism bounds. On a point fit ``"auto"`` is the
        sample-size rule of :func:`~cleverly.utils.bounds.resolve_g_bounds`; on a
        longitudinal fit it is that rate capped at ``0.01``
        (:func:`~cleverly.utils.bounds.resolve_cumulative_g_bounds`).
    q_bounds : tuple of float or None, default=None
        The known support of a continuous outcome. ``None`` widens the observed range by
        ten percent, which reads every observed outcome, so a cross-fitted fit of a
        continuous outcome requires the support here. Refused on a binary outcome, which
        the estimator does not rescale. ``cleverly.datasets.make_nonlinear_bounded`` draws
        a proportion, for which ``q_bounds=(0.0, 1.0)`` states a fact about the law.
    nuisance_bound : float, default=0.01
        Lower bound used by auxiliary nuisance regressions.
    submodel_alpha : float or "auto", default="auto"
        Bound on the logistic outcome predictions that targeting starts from. ``"auto"``
        resolves one interval per solve from the outcome: at most 0.0005 from either end of
        the outcome range, and closer when events are rare or outcomes fill a small part of
        ``q_bounds``. A number in (0.5, 1) gives the fixed interval
        ``[1 - submodel_alpha, submodel_alpha]``, applied after every step.
        Linear updates ignore the setting.
        ``g_bounds`` limits treatment probabilities separately. ``Inference.alpha``
        sets the significance level.
    target_weights : bool, default=False
        Whether probability weights enter the targeting score.
    step_size : float, default=1e-3
        Step size for compatible targeting. For the working model or the conditional
        contrast of a point treatment it is the root mean square change of the logit, with
        each row weighted by its weight times ``q (1 - q)`` at the initial fit, so it does not
        depend on how the basis is coded.
    max_iter : int, default=20
        Maximum targeting iterations.
    tol : float, default=1e-10
        Score-equation convergence tolerance. It is the bar of ``stopping="relative"``,
        and the tolerance of the inner Newton solve under every rule.
    stopping : {"relative", "scaled_var", "sample_size"}, default="relative"
        The rule that decides the score equation is solved. ``"relative"`` is the
        shipped test: the largest score over the mean absolute clever covariate is at
        most ``tol``. ``"scaled_var"`` and ``"sample_size"`` are the ``tmle3``
        ``convergence_type`` rules. Each compares the score, in the outcome's units, with
        ``sd / (sqrt(n_u) * min(log(n_u), 10))`` or ``1 / n_u``, where ``n_u`` counts the
        distinct units among the rows the solver receives and ``sd`` is the sample SD of
        the column's per-unit influence curve. For a working model or a conditional
        contrast the rule is asked of every combination of the columns at once, and
        ``Fluctuation.rule_ratio`` holds the ratio that decides it. A declared rule is
        refused beside ``fluctuation="linear"``, which has no iteration to stop.
    step_bound : float or None, default=None
        The longest step of one targeting iteration, in the units of the fluctuation
        coefficient. ``None`` takes the full Newton step. A positive number replaces the
        Newton step by the ``tmle3`` constrained step: the iteration moves along the
        normalised score vector ``s / ||s||`` and goes no further than ``step_bound``.
        For a working model or a conditional contrast, also at the nodes of ``LTMLE``, the
        direction and the length are measured in the design's own scale.
        It needs ``algorithm="iterative"`` and ``fluctuation="logistic"``. A bounded walk
        can stop short of ``tol``. Then the fit warns, reports ``converged=False`` and
        ``failure="max_iter_reached"``, and ``score_check`` fails it. The ``tmle3`` pairing
        is ``stopping="sample_size"`` with a larger ``max_iter``. The walk converges
        linearly, and a walk over several targets can need more than the default
        ``max_iter``. The six arm-mean fits of
        ``tests/unit/test_step_bound.py::TestRelativeReachability`` check the score
        criterion and recovery with a larger iteration budget.
        A fit whose initial regression already meets the rule takes no step.
    step_search : bool, default=True
        Under ``step_bound``, ``True`` takes the length in ``(0, step_bound]`` that
        minimises the weighted mean quasi-loss along the step, as ``tmle3`` does with
        ``optim_delta_epsilon``. ``False`` takes the whole bound, as ``delta_epsilon`` does.
        It needs ``step_bound``.
    iterate : {"last", "best"}, default="last"
        Which iterate of the targeting walk the fit reports. ``"last"`` reports the iterate
        at which the walk stopped. ``"best"`` normally reports the
        iterate ``k >= 1`` whose raw score vector has the smallest 2-norm, the first of any
        tie. For a working model or a conditional contrast the norm is that of the score
        whitened by the design's information. With ``step_bound`` on either projection,
        a step that meets the stopping rule takes precedence over the minimum. The initial
        fit is reported only if the walk takes no step. The rule still stops the walk.
        ``n_iter`` and ``trace`` describe the whole walk. The fit judges ``converged`` at the
        reported iterate.
        ``Fluctuation.best_iterate`` records the index. The
        best iterate can differ from the last on a walk that oscillates, such as
        ``step_search=False``. On ``algorithm="one_step"`` the norm never rises, so the best
        iterate is the last. It is refused beside ``fluctuation="linear"``, which has no
        iterates.
    conditional_form : {"arm_mean", "known_score"}, default="arm_mean"
        How a point-treatment fit summarizes the ATT and the ATC after targeting.
        ``"arm_mean"`` averages the targeted contrast over the units in the conditioning arm.
        ``"known_score"`` weights every unit's targeted contrast by the declared probability
        of the conditioning arm, and needs a declared treatment mechanism
        (``treatment_probabilities=``); see :class:`~cleverly.TMLE`. A longitudinal fit
        refuses it.
    isotonic : bool, default=False
        Whether a longitudinal survival fit projects each curve's levels and band limits
        onto a non-decreasing curve; see :class:`~cleverly.longitudinal.LTMLE`.  A
        point-treatment fit refuses ``True``.
    ratio_trim : float or None, default=None
        A longitudinal fit's per-node density ratios are trimmed at this quantile of all of
        them, as ``lmtp_control(.trim=)`` does, on the iterated-mean and the hazard model
        alike. A fit whose trim moves a ratio reports its point estimate with the
        ``"trimmed_ratio_plugin"`` status and no interval. ``None`` trims nothing. A
        point-treatment fit and a ``Separable`` regimen refuse it.
    node_bounds : mapping or None, default=None
        A declared outcome range for chosen nodes of a longitudinal fit.
        The keys are grid times and the values are ``(lower, upper)`` pairs on the reported
        outcome scale. A competing-risk fit takes one such mapping for each cause name.
        A named node regresses the outcome rescaled to ``[0, 1]`` by its bounds. It fluctuates
        along the logit of the rescaled prediction, as Gruber and van der Laan (2010) do for
        a bounded continuous outcome. Its targeted prediction stays inside the bounds. A node
        with no entry takes the shipped fit, bit for bit. The fit warns and reports the node
        as not converged, with ``failure="bound_excludes_data"``, when the weighted mean
        outcome of the node's followers lies outside the bounds, because no fluctuation
        inside the bounds solves the score equation. ``node_bounds`` needs no ``msm=``. Under
        ``survival_model="hazard"`` the bounds are on each cause-specific hazard, and a named
        node bounds every cause. A point-treatment fit, ``SDR``, ``IPSI`` and the baselines
        refuse it. See :class:`~cleverly.longitudinal.LTMLE`.
    norm : {"covariance", "variance", "euclidean"} or None, default=None
        The inner product of the universal submodel of the continuous-time one-step TMLE on
        ``TimeToEvent(grid="continuous")``; see
        :class:`~cleverly.survival.ContinuousSurvivalTMLE`. ``None`` is that engine's default,
        ``"covariance"``. Any other design refuses a value, because no other fit walks a
        universal submodel.
    sampling_bounds : float or None, default=None
        The lower bound of the sampling probability of a two-phase design, on the rows not
        declared certain.  ``None`` takes ``5 / (sqrt(n) log n)`` at the cohort ``n``.  Only
        the point TMLE reads it; see :mod:`cleverly.estimators.two_phase`.

    See Also
    --------
    TMLEMethod : Method configuration this object is the targeting half of.
    Inference : Interval settings, which own ``alpha`` rather than ``submodel_alpha``.
    cleverly.sensitivity.truncation_curve : What the estimate does across ``g_bounds``.

    Examples
    --------
    Truncate the treatment mechanism at a fixed bound rather than the data-driven one:

    >>> from cleverly import Targeting
    >>> Targeting(g_bounds=0.025).g_bounds
    0.025

    >>> Targeting().g_bounds
    'auto'

    Stop the targeting step by the ``tmle3`` ``scaled_var`` rule instead of the shipped
    relative score:

    >>> Targeting(stopping="scaled_var").stopping
    'scaled_var'
    """

    fluctuation: FluctuationKind = "logistic"
    algorithm: TargetingMethod = "iterative"
    g_bounds: GBounds = "auto"
    q_bounds: tuple[float, float] | None = None
    nuisance_bound: float = 0.01
    submodel_alpha: float | str = "auto"
    target_weights: bool = False
    step_size: float = 1e-3
    max_iter: int = 20
    tol: float = 1e-10
    stopping: StoppingRule = "relative"
    step_bound: float | None = None
    step_search: bool = True
    iterate: IterateChoice = "last"
    conditional_form: ConditionalForm = "arm_mean"
    isotonic: bool = False
    ratio_trim: float | None = None
    node_bounds: Mapping[Any, Any] | None = None
    norm: Literal["covariance", "variance", "euclidean"] | None = None
    sampling_bounds: float | None = None

    def __post_init__(self) -> None:
        if self.norm not in (None, "covariance", "variance", "euclidean"):
            raise MethodConfigurationError(
                f"norm must be 'covariance', 'variance', 'euclidean' or None; got {self.norm!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        check_iterate(self.iterate, self.fluctuation)
        check_stopping_rule(self.stopping, self.fluctuation)
        check_step_bound(
            self.step_bound, self.step_search, self.fluctuation, self.algorithm, keyword="algorithm"
        )
        check_ratio_trim(self.ratio_trim)
        _check_targeting_bounds(self)


@dataclass(frozen=True)
class Inference:
    """Configure confidence intervals and resampling.

    Parameters
    ----------
    alpha : float, default=0.05
        Significance level for reported intervals.
    n_bootstrap : int, default=0
        Bootstrap fits. Zero disables full-refit bootstrap inference.
    bootstrap_resampling : {"auto", "iid", "cluster"}, default="auto"
        Unit or cluster resampling policy.
    simultaneous : bool or None, default=None
        Whether multi-parameter results include simultaneous bands.  ``None`` is the
        method's own default: no band for :class:`CollaborativeTMLEMethod` and
        :class:`DRTMLEMethod` on an event outcome over time (the
        :class:`~cleverly.longitudinal.SurvivalCTMLE` and
        :class:`~cleverly.longitudinal.SurvivalDRTMLE` routes), and a band wherever the
        engine can build one elsewhere.  A repeated point or Riesz fit (``repeats`` above
        1) builds one only for an effect-modification projection or a learned rule's
        stratified value; ``True`` refuses the other repeated fits that report several
        estimates, before any learner where the targets show the count, even when the band
        would have been skipped for another reason (a Student t reference, say).
    n_multiplier : int, default=10_000
        Multiplier draws for simultaneous bands, on every engine.
    multiplier_kind : {"rademacher", "mammen", "normal"}, default="mammen"
        Distribution of multiplier weights.
    band_scale : {"logit", "identity"}, default="logit"
        The scale of the band of a probability or of a difference of two probabilities.
        ``"logit"`` builds it on the logit of the estimate's position in its range, so it
        stays inside the range and can be asymmetric; ``"identity"`` builds it on the
        estimate's own scale (:func:`~cleverly.inference.simultaneous_bands`).
    band_reference : {"normal", "t"}, default="normal"
        ``"normal"`` bands every estimate at the multiplier critical value; ``"t"`` bands each
        estimate at the same tail of its own Student t reference, with degrees of freedom
        from its influence curve (:func:`~cleverly.inference.simultaneous_bands`).
    bootstrap_interval : {"percentile", "bca"}, default="percentile"
        The interval the full-refit bootstrap reports: the percentile interval of the
        replicate estimates, or the bias-corrected and accelerated interval, with the
        acceleration read from the estimate's influence curve. ``"bca"`` needs
        ``n_bootstrap``. A longitudinal TMLE, SDR or IPSI fit and the continuous-time TMLE
        take it. A point-treatment fit and the sequential baselines refuse ``"bca"``.
    variance : {"influence_curve", "policy_weighted", "switched"} or None, default=None
        The variance of the reported intervals. ``None`` is the engine's default. A
        longitudinal TMLE or SDR fit takes ``"influence_curve"`` (its default) or
        ``"policy_weighted"`` (see :class:`~cleverly.longitudinal.LTMLE`). The continuous-time
        TMLE takes ``"switched"`` (its default) or ``"influence_curve"`` (see
        :class:`~cleverly.survival.ContinuousSurvivalTMLE`). A value the selected engine does
        not take is refused. A point-treatment fit refuses every value; IPSI and the
        baselines take ``"influence_curve"`` and refuse ``"policy_weighted"``.
        With ``"policy_weighted"`` an unset ``simultaneous`` reads ``False``, because that
        fit has no covariance to band.
    cluster_variance : {"influence_curve", "jackknife"}, default="influence_curve"
        The variance of a clustered fit. ``"jackknife"`` refits once per cluster with that
        cluster left out (:mod:`cleverly.inference.cluster_jackknife`). A longitudinal TMLE
        fit takes it, with the conditions :class:`~cleverly.longitudinal.LTMLE` states. The
        point-treatment engines refuse it, each with its own reason
        (:mod:`cleverly.inference.cluster_jackknife`), and SDR, IPSI and the baselines refuse
        it.
    replicate_variance : {"linearized", "refit"}, default="linearized"
        The variance of a fit on data with replicate weight columns (``replicates=``,
        :mod:`cleverly.data.replicates`). ``"linearized"`` replicates each estimate's influence
        curve under every replicate weight column. ``"refit"`` refits the whole estimator
        once per column (:mod:`cleverly.inference.replicate`); a point-treatment ``TMLE`` takes
        it in sample with GLM nuisances at or above the design-df floor, and every other
        engine refuses it. A fit without ``replicates=`` reads the default.
    calibrate_propensity : bool, default=True
        Read the influence curve and the arm counts of a point TMLE fit at a calibrated
        propensity, with the point estimate unchanged (X151-F18); see
        :class:`~cleverly.TMLE`. Every other engine, DR-TMLE included, reads its own mechanism
        and ignores it, and a longitudinal fit refuses ``False``.

    See Also
    --------
    TMLEMethod : Method configuration this object is the inference half of.
    Targeting : Owns ``submodel_alpha``, which is not a significance level.
    cleverly.inference.run_bootstrap : The full-refit bootstrap ``n_bootstrap`` requests.

    Examples
    --------
    Report 99 percent intervals and add a cluster bootstrap:

    >>> from cleverly import Inference
    >>> inference = Inference(alpha=0.01, n_bootstrap=200, bootstrap_resampling="cluster")
    >>> inference.alpha, inference.n_bootstrap, inference.bootstrap_resampling
    (0.01, 200, 'cluster')

    ``alpha`` is the significance level. The confidence level is ``1 - alpha``. The
    logistic-submodel bound lives on
    :class:`Targeting` and is spelled differently for that reason:

    >>> from cleverly import Targeting
    >>> Targeting().submodel_alpha
    'auto'
    """

    #: Significance level of the reported intervals, and what the ``alpha=`` shortcut sets.
    #: Not to be confused with :attr:`Targeting.submodel_alpha`, which bounds the logistic
    #: submodel and is reached as ``submodel_alpha=``.
    alpha: float = 0.05
    n_bootstrap: int = 0
    bootstrap_resampling: Resampling = "auto"
    simultaneous: bool | None = None
    #: Multiplier-bootstrap draws behind the simultaneous bands, the same on every engine.
    n_multiplier: int = DEFAULT_N_REPLICATES
    multiplier_kind: MultiplierKind = DEFAULT_KIND
    band_scale: BandScale = DEFAULT_BAND_SCALE
    band_reference: BandReference = DEFAULT_BAND_REFERENCE
    bootstrap_interval: Literal["percentile", "bca"] = "percentile"
    variance: Literal["influence_curve", "policy_weighted", "switched"] | None = None
    cluster_variance: ClusterVariance = "influence_curve"
    replicate_variance: ReplicateRoute = "linearized"
    calibrate_propensity: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.calibrate_propensity, bool):
            raise MethodConfigurationError(
                f"calibrate_propensity must be True or False; got {self.calibrate_propensity!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if isinstance(self.alpha, bool) or not (
            isinstance(self.alpha, Real) and 0.0 < self.alpha < 1.0
        ):
            raise MethodConfigurationError(
                f"alpha (the interval significance level) must lie in (0, 1); got {self.alpha!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        try:
            check_band_draws(self.n_multiplier, self.alpha, draws="n_multiplier")
        except ValueError as error:
            raise MethodConfigurationError(
                str(error), reason=RefusalReason.INVALID_DECLARATION
            ) from None
        if self.bootstrap_interval not in ("percentile", "bca"):
            raise MethodConfigurationError(
                "bootstrap_interval must be 'percentile' or 'bca'; got "
                f"{self.bootstrap_interval!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if self.variance not in (None, "influence_curve", "policy_weighted", "switched"):
            raise MethodConfigurationError(
                "variance must be 'influence_curve', 'policy_weighted', 'switched' or None; "
                f"got {self.variance!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if self.cluster_variance not in CLUSTER_VARIANCES:
            raise MethodConfigurationError(
                f"cluster_variance must be one of {list(CLUSTER_VARIANCES)}; got "
                f"{self.cluster_variance!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if self.replicate_variance not in REPLICATE_VARIANCES:
            raise MethodConfigurationError(
                f"replicate_variance must be one of {list(REPLICATE_VARIANCES)}; got "
                f"{self.replicate_variance!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if self.replicate_variance == "refit":
            # Each replaces the variance the refit route replaces (X2).
            if self.cluster_variance == "jackknife":
                raise MethodConfigurationError.from_refusal(jackknife_beside_replicates())
            if self.n_bootstrap:
                raise MethodConfigurationError.from_refusal(BOOTSTRAP_REFUSAL)
            if self.variance == "policy_weighted":
                raise MethodConfigurationError.from_refusal(POLICY_WEIGHTED_REFUSAL)
        if self.bootstrap_interval != "percentile" and not self.n_bootstrap:
            raise MethodConfigurationError(
                f"bootstrap_interval={self.bootstrap_interval!r} names an interval of the "
                "full-refit bootstrap, and n_bootstrap=0 runs none. Set n_bootstrap= too, "
                "such as n_bootstrap=199.",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if self.cluster_variance == "jackknife" and (
            self.n_bootstrap or self.variance == "policy_weighted"
        ):
            other = "n_bootstrap" if self.n_bootstrap else f"variance={self.variance!r}"
            raise MethodConfigurationError(
                f"cluster_variance='jackknife' and {other} both replace the influence-curve "
                "variance, so the fit would report two variances for one interval.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative=(
                    "Choose one variance: the default variance= and n_bootstrap=0, or "
                    "cluster_variance='influence_curve'."
                ),
            )


@dataclass(frozen=True)
class Runtime:
    """Configure reproducibility, provenance, and resources.

    Parameters
    ----------
    random_state : int or None, default=None
        Seed for folds, learners, and resampling.
    run_id : str or None, default=None
        User-defined identifier stored in provenance.
    n_jobs : int, default=1
        How many nuisance-model fits run at once (worker processes or threads). Adaptive TMLE
        also runs its ``"cv"`` form's working-model selections, or a wide selection's inner
        fold paths, in up to this many worker processes, as many as its memory budget allows.
    threads_per_fit : int or None, default=None
        Native threads each nuisance-model fit may use: its BLAS, OpenMP and torch pools, in
        this process and in every job ``n_jobs`` starts. ``None`` keeps the setting in force,
        :func:`cleverly.learners.set_thread_limit` or an enclosing
        :func:`cleverly.learners.thread_limit` block, which by default limits nothing. An
        integer also sets the ``n_jobs`` of the default learner library's forests and
        cross-validated penalties while they fit; a learner you configure keeps its own thread
        argument (a forest's ``n_jobs``, for example). CatBoost's training ``thread_count``
        does not set the count for ``predict_proba``. At an integer setting,
        results are bitwise equal across ``n_jobs`` unless a learner sets its own thread count.
    max_memory_bytes : int or None, default=None
        The memory budget, in bytes, of the memory guard that a longitudinal TMLE, SDR, IPSI or
        drift-corrected survival TMLE fit, sequential g-computation, longitudinal IPW and the
        parametric g-formula, the continuous-time TMLE and a point-treatment
        :class:`~cleverly.TMLE` fit of a binary or categorical treatment or of a
        continuous-dose MSM, the Riesz-representer TMLE (:class:`RieszTMLEMethod`), and the
        smoothed dose-response curve (:class:`~cleverly.estimators.DoseResponseTMLE`), run
        before any learner. ``None``
        reads the memory available when the fit starts. The budget sets how a fit runs, never
        what it returns; see :class:`~cleverly.longitudinal.LTMLE`,
        :class:`~cleverly.survival.ContinuousSurvivalTMLE` and :class:`~cleverly.TMLE`. Every
        other fit runs no memory guard and refuses a value. The ``max_memory_bytes=`` keyword of
        :meth:`cleverly.IdentifiedEffect.targeting_curve` is a separate budget, for the curve.
    keep_learners : bool, default=False
        Keep each fold's fitted learner of every nuisance on the result, as
        ``result.fitted_learners`` (:class:`~cleverly.learners.kept.FittedLearners`). Keeping
        changes no reported number. CTMLE, the continuous-time survival engine, a mediation
        fit and :func:`cleverly.rank_exposures` refuse it.

    See Also
    --------
    TMLEMethod : Method configuration this object is the runtime half of.
    cleverly.Provenance : Where ``run_id`` and the fit fingerprints are recorded.
    cleverly.learners.set_thread_limit : The process default of ``threads_per_fit``.

    Examples
    --------
    >>> from cleverly import Runtime
    >>> runtime = Runtime(random_state=0, run_id="pilot-2026-03", n_jobs=4)
    >>> runtime.random_state, runtime.run_id, runtime.n_jobs
    (0, 'pilot-2026-03', 4)
    """

    random_state: int | None = None
    run_id: str | None = None
    n_jobs: int = 1
    threads_per_fit: int | None = None
    max_memory_bytes: int | None = None
    keep_learners: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "threads_per_fit", check_threads_per_fit(self.threads_per_fit))
        object.__setattr__(self, "max_memory_bytes", check_max_memory_bytes(self.max_memory_bytes))
        object.__setattr__(self, "keep_learners", check_keep_learners(self.keep_learners))


@runtime_checkable
class EstimationMethod(Protocol):
    """Define the contract for an evidenced estimation method.

    Parameters
    ----------
    *args, **kwargs
        Present because :func:`typing.runtime_checkable` gives a protocol a synthetic
        constructor. A protocol is implemented, not instantiated.

    Attributes
    ----------
    name : str

    See Also
    --------
    TMLEMethod : The analytic point-treatment implementation.
    CollaborativeTMLEMethod : Adds collaborative treatment-mechanism selection.
    DRTMLEMethod : Adds the reduced-dimension doubly robust correction.
    cleverly.IdentifiedEffect : What a method is handed to in order to fit.

    Examples
    --------
    Every shipped method satisfies the protocol, so application code can accept any of
    them and read the same members:

    >>> from cleverly import DRTMLEMethod, EstimationMethod, TMLEMethod
    >>> methods = [TMLEMethod(), DRTMLEMethod()]
    >>> [method.name for method in methods]
    ['tmle', 'drtmle']
    >>> all(isinstance(method, EstimationMethod) for method in methods)
    True
    """

    @property
    def name(self) -> str:
        """Return the stable method name."""
        ...

    def with_overrides(self, **overrides: Any) -> EstimationMethod:
        """Return a normalized copy after applying convenience options.

        Parameters
        ----------
        **overrides : Any
            Supported flat configuration shortcuts.

        Returns
        -------
        EstimationMethod
            New immutable method configuration.
        """

    def estimator_kwargs(self, *, longitudinal: bool = False) -> dict[str, Any]:
        """Translate public configuration into an engine request.

        Parameters
        ----------
        longitudinal : bool
            Whether to translate for the sequential estimator.

        Returns
        -------
        dict of str to Any
            Validated keyword arguments for the implementation engine.
        """


#: Flat keyword shortcut to ``(configuration group, field)``, read by
#: :meth:`TMLEMethod.with_overrides`.  Module level so the invariant that keeps it honest is
#: testable: a shortcut spelled the same as one of the groups' fields must set *that* field.
#: ``tests.unit.test_causal_study`` checks it, after ``alpha=`` was found routing to
#: :attr:`Targeting.submodel_alpha` while :attr:`Inference.alpha` was the significance level.
SHORTCUTS: dict[str, dict[str, str]] = {
    "models": {
        "outcome_learner": "outcome_learner",
        "treatment_learner": "treatment_learner",
        "missingness_learner": "missingness_learner",
        "intermediate_learner": "intermediate_learner",
        "pseudo_learner": "pseudo_learner",
        "mediated_treatment_learner": "mediated_treatment_learner",
        "mediated_intermediate_learner": "mediated_intermediate_learner",
        "censoring_learner": "censoring_learner",
        "competing_learner": "competing_learner",
        "sampling_learner": "sampling_learner",
        "phase_one_learner": "phase_one_learner",
        "density_bins": "density_bins",
        "ratio": "ratio",
        "screen_treatment": "screen_treatment",
        "min_retain": "min_retain",
        "hazard_pooling": "hazard_pooling",
        "outcome_by_arm": "outcome_by_arm",
        "survival_model": "survival_model",
        "hazard_library": "hazard_library",
        "censoring_library": "censoring_library",
    },
    "cross_fitting": {
        "cross_fit": "enabled",
        "n_folds": "n_folds",
        "learner_folds": "learner_folds",
        "repeats": "repeats",
        "stratify_folds": "stratify_by",
        "targeting_scheme": "targeting_scheme",
        "cv_evaluation": "fold_evaluation",
        "split_plan": "split_plan",
    },
    "targeting": {
        "fluctuation": "fluctuation",
        "targeting": "algorithm",
        "g_bounds": "g_bounds",
        "q_bounds": "q_bounds",
        "nuisance_bound": "nuisance_bound",
        "submodel_alpha": "submodel_alpha",
        "target_weights": "target_weights",
        "step_size": "step_size",
        "max_iter": "max_iter",
        "tol": "tol",
        "ratio_trim": "ratio_trim",
        "stopping": "stopping",
        "step_bound": "step_bound",
        "step_search": "step_search",
        "iterate": "iterate",
        "conditional_form": "conditional_form",
        "isotonic": "isotonic",
        "node_bounds": "node_bounds",
        "norm": "norm",
        "sampling_bounds": "sampling_bounds",
    },
    "inference": {
        "alpha": "alpha",
        "n_bootstrap": "n_bootstrap",
        "bootstrap_resampling": "bootstrap_resampling",
        "simultaneous": "simultaneous",
        "n_multiplier": "n_multiplier",
        "multiplier_kind": "multiplier_kind",
        "band_scale": "band_scale",
        "band_reference": "band_reference",
        "bootstrap_interval": "bootstrap_interval",
        "variance": "variance",
        "cluster_variance": "cluster_variance",
        "replicate_variance": "replicate_variance",
        "calibrate_propensity": "calibrate_propensity",
    },
    "runtime": {
        "random_state": "random_state",
        "run_id": "run_id",
        "n_jobs": "n_jobs",
        "threads_per_fit": "threads_per_fit",
        "max_memory_bytes": "max_memory_bytes",
        "keep_learners": "keep_learners",
    },
}


#: Point-engine settings with no longitudinal implementation. The public names are kept beside
#: their normalized fields so an error names the declaration the caller wrote. ``cross_fit`` is
#: deliberately absent: the longitudinal translation supports it by resolving ``False`` to
#: ``n_folds=1``. Each setting below must either acquire a longitudinal derivation or remain
#: an explicit refusal; dropping one from the translation is never a supported interpretation.
_LONGITUDINAL_POINT_ONLY: tuple[tuple[str, str, str], ...] = (
    ("models", "missingness_learner", "missingness_learner"),
    ("models", "intermediate_learner", "intermediate_learner"),
    ("models", "sampling_learner", "sampling_learner"),
    ("models", "phase_one_learner", "phase_one_learner"),
    ("models", "screen_treatment", "screen_treatment"),
    ("models", "min_retain", "min_retain"),
    ("models", "outcome_by_arm", "outcome_by_arm"),
    ("cross_fitting", "stratify_by", "stratify_folds"),
    ("cross_fitting", "targeting_scheme", "targeting_scheme"),
    ("cross_fitting", "fold_evaluation", "cv_evaluation"),
    ("cross_fitting", "split_plan", "split_plan"),
    ("targeting", "fluctuation", "fluctuation"),
    ("targeting", "nuisance_bound", "nuisance_bound"),
    ("targeting", "target_weights", "target_weights"),
    ("targeting", "conditional_form", "conditional_form"),
    ("targeting", "sampling_bounds", "sampling_bounds"),
    ("inference", "calibrate_propensity", "calibrate_propensity"),
)


#: The refusal of ``ratio_trim=`` on a point-treatment fit, which names the bound it has.
_POINT_RATIO_TRIM = Refusal(
    RefusalReason.API_REDIRECTION,
    "ratio_trim= trims the per-node density ratios of a longitudinal fit, as lmtp's .trim "
    "does. A point-treatment fit bounds its fitted treatment probabilities with g_bounds=, "
    "which reach a policy's ratio only through a categorical value the policy changes; no "
    "option trims the ratio itself.",
    alternative=(
        "Declare the point treatment as a one-node LongitudinalTreatment to trim its ratio."
    ),
)

#: The refusal of ``hazard_pooling=`` other than ``"node"`` on a point-treatment fit.
_POINT_HAZARD_POOLING = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "point-treatment TMLE cannot apply longitudinal option(s): ['hazard_pooling']. "
    "hazard_pooling= pools the censoring model of a longitudinal fit over its nodes, and a "
    "point-treatment fit has one censoring indicator.",
    alternative="Remove it, or use a LongitudinalTreatment design.",
)

#: The refusal of ``node_bounds=`` on a point-treatment functional (R-i5).
_POINT_NODE_BOUNDS = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "node_bounds= bounds the logistic fluctuation of each node of a longitudinal "
    "iterated-mean fit, and a point-treatment functional has no such nodes.",
    alternative="Remove it, or declare a longitudinal or TimeToEvent design.",
)

#: The refusal of ``variance=`` on a point-treatment fit, which reports the influence-curve
#: variance and has no variance choice.
_POINT_VARIANCE = Refusal(
    RefusalReason.API_REDIRECTION,
    "variance= chooses the variance of a longitudinal fit ('influence_curve' or "
    "'policy_weighted') or of the continuous-time TMLE ('switched' or 'influence_curve'). A "
    "point-treatment fit reports the influence-curve variance and takes no variance choice.",
    alternative=(
        "Remove it, or declare the point treatment as a one-node LongitudinalTreatment for "
        "variance='policy_weighted'."
    ),
)

#: The refusal of ``bootstrap_interval="bca"`` on a point-treatment fit.
_POINT_BOOTSTRAP_INTERVAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "bootstrap_interval='bca' reads the bias-corrected and accelerated interval from the "
    "full-refit bootstrap of a longitudinal or continuous-time fit. The point-treatment TMLE's "
    "bootstrap reports the percentile interval only.",
    alternative="Remove it, or declare the point treatment as a one-node LongitudinalTreatment.",
)

#: The refusal of a continuous-time setting on a binned or point-treatment fit. ``{names}``
#: lists the settings given.
_CONTINUOUS_ONLY_TEXT = (
    "hazard_library=, censoring_library= and norm= configure the continuous-time one-step TMLE "
    "of TimeToEvent(grid='continuous'). This fit regresses with outcome_learner= and "
    "censoring_learner= and fits no universal submodel: {names}."
)

#: The continuous-time settings, as ``(group, field, public name)``, that every other fit
#: refuses. They are read only by :func:`cleverly.survival.data.continuous_kwargs`.
_CONTINUOUS_ONLY: tuple[tuple[str, str, str], ...] = (
    ("models", "hazard_library", "hazard_library"),
    ("models", "censoring_library", "censoring_library"),
    ("targeting", "norm", "norm"),
)

#: The refusal of ``variance="switched"`` on a binned longitudinal fit.
_LONGITUDINAL_SWITCHED = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "variance='switched' raises the continuous-time TMLE's variance to the predictable "
    "variation of its martingale part where the curve is sparse. A binned longitudinal fit "
    "takes variance='influence_curve' or 'policy_weighted'.",
    alternative=(
        "Use variance='policy_weighted' for a modified treatment policy, or declare "
        "TimeToEvent(grid='continuous')."
    ),
)

#: The policy-weighted fold refusal, spelled for the method route: the engine's own text asks
#: for ``n_folds=1``, which a method spells ``cross_fit=False``.
_POLICY_VARIANCE_CROSS_FIT = Refusal(
    RefusalReason.API_REDIRECTION,
    "the policy-weighted variance needs fold-wise variance regressions, which no registered "
    "study measures.",
    alternative="Pass cross_fit=False (n_folds=1 on the engine).",
)

#: Why IPSI refuses ``variance="policy_weighted"``, on the engine and on :class:`IPSIMethod`.
IPSI_POLICY_VARIANCE_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "variance='policy_weighted' computes the variance of an influence curve made of node "
    "residuals weighted by the policy ratio. IPSI's influence function (Kennedy 2019, "
    "Theorem 2) adds a term for the estimated treatment mechanism, which that computation does "
    "not read, so no policy-weighted variance is derived for it.",
    alternative="Use the default variance (variance='influence_curve').",
)

#: Why the sequential baselines refuse ``variance="policy_weighted"``.
BASELINE_POLICY_VARIANCE_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "variance='policy_weighted' is the variance of the targeted LTMLE and SDR fits. The "
    "sequential g-computation, IPW and parametric g-formula baselines report their own "
    "variance, and would ignore the setting.",
    alternative="Remove it, or fit LTMLE or SDR.",
)

#: Why the sequential baselines refuse ``bootstrap_interval="bca"``.
BASELINE_BCA_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "bootstrap_interval='bca' asks for the bias-corrected and accelerated bootstrap interval. "
    "The sequential g-computation, IPW and parametric g-formula baselines report the "
    "percentile bootstrap interval only.",
    alternative="Fit LTMLE or SDR (method='tmle' or method='sdr') for the BCa interval.",
)

#: Why the sequential baselines refuse ``cluster_variance="jackknife"``.
_BASELINE_JACKKNIFE = Refusal(
    RefusalReason.INFERENCE_GAP,
    "cluster_variance='jackknife' is available for LTMLE. The sequential "
    "g-computation, IPW and parametric g-formula baselines report the cluster-robust "
    "influence-curve variance only.",
    alternative="Use cluster_variance='influence_curve', or fit method='tmle'.",
)


def memory_budget_refusal(estimator: str) -> Refusal:
    """The refusal of ``max_memory_bytes=`` on a fit that runs no memory guard.

    Parameters
    ----------
    estimator : str
        The fit, as the condition names it, such as ``"A point-treatment fit"``.

    Returns
    -------
    Refusal
        Code ``invalid_declaration``.
    """
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        "max_memory_bytes= is the budget of the memory guard of the LTMLE, SDR, IPSI, "
        "SurvivalDRTMLE, SurvivalCTMLE and adaptive TMLE fits, of the sequential "
        "g-computation, IPW and parametric g-formula baselines, of BlipProjection and "
        "StructuralNestedMean, of the continuous-time TMLE, "
        "of the TMLE point-treatment fit of a binary or categorical treatment or of a "
        "continuous-dose MSM, of the Riesz-representer TMLE, and of the smoothed "
        "dose-response curve. "
        f"{estimator} runs no memory guard, so the setting would change nothing. The "
        "max_memory_bytes= keyword of targeting_curve() is a separate budget for the "
        "targeting curve.",
        alternative="Remove it.",
    )


#: The engine settings that no method object carries, each with the refusal
#: :meth:`TMLEMethod.with_overrides` raises for it. ``tests.unit.test_method_engine_options``
#: checks that every engine parameter is either translated, set by the study, or listed here.
ENGINE_ONLY: Mapping[str, Refusal] = {
    "joint_learner": Refusal(
        RefusalReason.API_REDIRECTION,
        "joint_learner= replaces every sequential regression and unset mechanism of an LTMLE "
        "fit with one Deep LTMLE network per fold. No method object carries it.",
        alternative=(
            "Fit the estimator: LTMLE(regimens, joint_learner=TDTransformer()).fit(frame, ...), "
            "with TDTransformer from cleverly.learners.torch."
        ),
    ),
    "joint_initial": Refusal(
        RefusalReason.API_REDIRECTION,
        'joint_initial="stack" chooses how the joint_learner= fit forms each initial sequential '
        "mean, so it exists only beside joint_learner=, which no method object carries.",
        alternative=(
            "Fit the estimator: LTMLE(regimens, joint_learner=TDTransformer(), "
            'joint_initial="stack").fit(frame, ...).'
        ),
    ),
    "restricted_horizons": Refusal(
        RefusalReason.API_REDIRECTION,
        "restricted_horizons= declares restricted means, which are targets of the estimand, not "
        "a method setting.",
        alternative=(
            "Declare them on the estimand: RegimeMean(regimens, horizons=..., "
            "restricted_horizons=(tau,)) or RegimeContrast(..., restricted_horizons=(tau,)), then "
            "read result.rmst(arm, tau) or result.rmtl(arm, tau, cause)."
        ),
    ),
    "tilt": Refusal(
        RefusalReason.INVALID_DECLARATION,
        "tilt='factual' reproduces the concrete 1.0.5 update, which tilts only each unit's "
        "received arm. That update loses the double robustness of the walk: the factual-tilt "
        "controls of the continuous-survival-causes study stay biased when the event hazards "
        "are wrong. It exists as a mutation control, and no method object carries it.",
    ),
}


def _refuse_continuous_only(method: TMLEMethod) -> None:
    """Refuse a continuous-time setting on a fit that is not the continuous-time TMLE."""
    given = [
        public
        for group_name, field_name, public in _CONTINUOUS_ONLY
        if getattr(getattr(method, group_name), field_name) is not None
    ]
    if given:
        raise MethodConfigurationError(
            _CONTINUOUS_ONLY_TEXT.format(names=given),
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Remove them, or declare TimeToEvent(grid='continuous').",
        )


#: The learners only a mediation fit reads, as ``(group, field, public name)``.
_MEDIATION_ONLY: tuple[tuple[str, str, str], ...] = (
    ("models", "mediated_treatment_learner", "mediated_treatment_learner"),
    ("models", "mediated_intermediate_learner", "mediated_intermediate_learner"),
)


def _refuse_mediation_only(method: TMLEMethod) -> None:
    """Refuse a mediation learner on a fit that is not a mediation fit."""
    given = [
        public
        for group_name, field_name, public in _MEDIATION_ONLY
        if getattr(getattr(method, group_name), field_name) is not None
    ]
    if given:
        raise MethodConfigurationError(
            f"{', '.join(given)} fit P(A | M, W) and P(Z | A, M, W) of a mediation fit, "
            "and this fit reads no mediator.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Remove them, or declare MediatedTreatment.",
        )


def _refuse_unguarded_memory(method: TMLEMethod, estimator: str) -> None:
    """Refuse ``max_memory_bytes=`` on an engine that runs no memory guard."""
    if method.runtime.max_memory_bytes is not None:
        raise MethodConfigurationError.from_refusal(memory_budget_refusal(estimator))


def _refuse_jackknife(method: TMLEMethod, refusal: Refusal) -> None:
    """Refuse ``cluster_variance="jackknife"`` on an engine that has no jackknife."""
    if method.inference.cluster_variance != "influence_curve":
        raise MethodConfigurationError.from_refusal(refusal)


def _refuse_replicate_refit(method: TMLEMethod, refusal: Refusal) -> None:
    """Refuse ``replicate_variance="refit"`` on an engine that takes no replicate refit."""
    if method.inference.replicate_variance != "linearized":
        raise MethodConfigurationError.from_refusal(refusal)


def _refuse_baseline_inference(method: TMLEMethod) -> None:
    """Refuse the interval settings the sequential baselines do not read.

    Raised at construction and again by the translation, the path every route runs, so a
    subclass that skips the construction check cannot drop a declaration silently.
    """
    _refuse_jackknife(method, _BASELINE_JACKKNIFE)
    _refuse_replicate_refit(method, baseline_refusal(type(method).__name__))
    if method.inference.variance == "policy_weighted":
        raise MethodConfigurationError.from_refusal(BASELINE_POLICY_VARIANCE_REFUSAL)
    if method.inference.bootstrap_interval != "percentile":
        raise MethodConfigurationError.from_refusal(BASELINE_BCA_REFUSAL)


def _refuse_ipsi_variance(method: TMLEMethod) -> None:
    """Refuse the variances IPSI has no derivation for."""
    _refuse_jackknife(method, jackknife_learner_refusal(IPSI_JACKKNIFE_CONSTRUCTION))
    _refuse_replicate_refit(method, jackknife_learner_refusal(IPSI_JACKKNIFE_CONSTRUCTION, "refit"))
    if method.inference.variance == "policy_weighted":
        raise MethodConfigurationError.from_refusal(IPSI_POLICY_VARIANCE_REFUSAL)


def _point_over_time_learners(names: list[str]) -> Refusal:
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"{', '.join(names)} fit the backward regressions, follow-up and competing events of a "
        "fit over time, and a point-treatment fit has none of them.",
        alternative=(
            "Remove them, or declare a longitudinal design or a TimeToEvent design on a grid."
        ),
    )


def _differs_from_default(value: Any, default: Any) -> bool:
    """Compare normalized settings without asking learner objects to compare to ``None``."""
    if default is None:
        return value is not None
    return bool(value != default)


def _refuse_node_bounds(method: TMLEMethod, estimator: str) -> None:
    """Refuse ``node_bounds=`` on an estimator that fits no logistic node fluctuation."""
    if method.targeting.node_bounds is not None:
        raise MethodConfigurationError.from_refusal(node_bounds_refusal(estimator))


def _step_bound_one_step_refusal(survival_model: str | None) -> Refusal:
    """Return the step-bound refusal beside one-step targeting in the study's own keywords.

    :class:`Targeting` names its ``algorithm=`` field.  A study user who typed ``targeting=``
    meets the same refusal in that keyword, and in the hazard keywords (H13) under
    ``survival_model="hazard"``.
    """
    if survival_model == "hazard":
        return HAZARD_STEP_BOUND_ONE_STEP_REFUSAL
    return TARGETING_STEP_BOUND_ONE_STEP_REFUSAL


def _refuse_curve_settings(method: TMLEMethod, name: str) -> None:
    """Refuse a hazard or isotonic setting on an estimator that is not the targeted fit."""
    if (
        method.models.survival_model not in (None, "iterated_mean")
        or method.targeting.algorithm != "iterative"
        or method.targeting.step_size != Targeting().step_size
        or method.targeting.isotonic
    ):
        raise MethodConfigurationError(SURVIVAL_CURVE_TMLE_ONLY.format(method=name))


@dataclass(frozen=True)
class TMLEMethod:
    """Normalized configuration for the built-in analytic TMLE method.

    ``IdentifiedEffect.estimate(method="tmle", ...)`` normalizes keyword shortcuts into
    this object before fitting. Passing one directly gives the same computational path.

    Parameters
    ----------
    models : ModelSpec
        Nuisance learners and related model settings.
    cross_fitting : CrossFitting
        Sample-splitting settings.
    targeting : Targeting
        Fluctuation and solver settings.
    inference : Inference
        Interval and resampling settings.
    runtime : Runtime
        Seed, run identifier, and parallelism.
    name : str
        Stable method name.

    See Also
    --------
    CollaborativeTMLEMethod : Selects the treatment mechanism against the targeted loss.
    DRTMLEMethod : Corrects both nuisances with reduced-dimension regressions.
    ModelSpec : The learners this configuration fits with.
    cleverly.IdentifiedEffect : What this configuration is passed to.

    Examples
    --------
    >>> from cleverly import CrossFitting, TMLEMethod
    >>> method = TMLEMethod(cross_fitting=CrossFitting(n_folds=5), name="tmle")
    >>> method.cross_fitting.n_folds
    5

    The flat shortcuts route to the same fields, so the two spellings agree:

    >>> TMLEMethod().with_overrides(n_folds=5) == method
    True
    """

    #: Whether this method can draw collaborative selection folds. The fold-policy
    #: refusal also checks the strategy: OAT selects nothing and draws none of them.
    _collaborative: ClassVar[bool] = False
    #: Why this method refuses ``ratio="classifier"``: ``None`` where it estimates a policy
    #: ratio.  A method that fits no policy ratio refuses the setting at construction rather
    #: than ignore it.
    _ratio_refusal: ClassVar[Refusal | None] = None
    #: Why this method refuses ``density_bins=``: ``None`` where it fits a density.
    _density_bins_refusal: ClassVar[Refusal | None] = None

    models: ModelSpec = ModelSpec()
    cross_fitting: CrossFitting = CrossFitting()
    targeting: Targeting = Targeting()
    inference: Inference = Inference()
    runtime: Runtime = Runtime()
    name: str = "tmle"

    def __post_init__(self) -> None:
        """Run the ordered cross-fitting refusal with the bootstrap setting included.

        The check repeats every rule :class:`CrossFitting` already applied, and adds the one
        rule that group cannot apply alone: a supplied ``split_plan`` lives on
        :class:`CrossFitting` and ``n_bootstrap`` on :class:`Inference`. A cross-group rule
        belongs to the object that holds both groups, and it belongs at construction:
        :meth:`estimator_kwargs` is a translation, and a refusal buried in a translation fires
        later than the declaration that earned it. ``DRTMLEMethod.__post_init__`` is the
        precedent. The reason comes from the same ordered refusal the engine reads, so both
        layers name one reason for one input.
        """
        cross = self.cross_fitting
        refusal = _cross_fit_policy_refusal(
            cross_fit=cross.enabled,
            n_folds=cross.n_folds,
            repeats=cross.repeats,
            split_plan=cross.split_plan,
            n_bootstrap=self.inference.n_bootstrap,
            stratify_folds=cross.stratify_by,
            collaborative=self._collaborative
            and getattr(self, "strategy", None) not in ("oat", "derivative"),
            option_name="enabled",
        )
        if refusal is not None:
            raise MethodConfigurationError.from_refusal(refusal)
        if self.models.ratio == "classifier" and self._ratio_refusal is not None:
            raise MethodConfigurationError.from_refusal(self._ratio_refusal)
        if self.models.density_bins is not None and self._density_bins_refusal is not None:
            raise MethodConfigurationError.from_refusal(self._density_bins_refusal)

    def with_overrides(self, **overrides: Any) -> TMLEMethod:
        """Return a copy with flat shortcuts normalized by concern.

        Parameters
        ----------
        **overrides : Any
            Fields listed in the public shortcut table, such as ``n_folds`` or ``alpha``.

        Returns
        -------
        TMLEMethod
            New immutable configuration.

        Raises
        ------
        MethodConfigurationError
            If an option is not supported by the method.

        Notes
        -----
        ``alpha=`` sets :attr:`Inference.alpha`, the reported interval's significance
        level. Use ``submodel_alpha=`` for :attr:`Targeting.submodel_alpha`, the separate
        logistic-submodel bound.

        An engine setting that no configuration group carries, such as
        ``restricted_horizons=`` or ``tilt=``, raises the refusal that :data:`ENGINE_ONLY`
        records for it.
        """
        groups = SHORTCUTS
        known = {name for fields in groups.values() for name in fields}
        unknown = sorted(set(overrides) - known)
        for name in unknown:
            if name in ENGINE_ONLY:
                raise MethodConfigurationError.from_refusal(ENGINE_ONLY[name])
        if unknown:
            raise MethodConfigurationError(
                f"unsupported tmle option(s): {unknown}.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative=(
                    "Study-design roles belong on the design. cleverly.methods.SHORTCUTS lists "
                    "the method keywords, and cleverly.methods.ENGINE_ONLY the engine settings "
                    "that no method object carries."
                ),
            )
        method = self
        for group_name, fields in groups.items():
            changes = {
                attribute: overrides[shortcut]
                for shortcut, attribute in fields.items()
                if shortcut in overrides
            }
            if changes:
                try:
                    group = replace(getattr(method, group_name), **changes)
                except MethodConfigurationError as exc:
                    if exc.refusal is STEP_BOUND_ONE_STEP_REFUSAL and "targeting" in overrides:
                        raise MethodConfigurationError.from_refusal(
                            _step_bound_one_step_refusal(method.models.survival_model)
                        ) from None
                    raise
                method = replace(method, **{group_name: group})
        return method

    def estimator_kwargs(self, *, longitudinal: bool = False) -> dict[str, Any]:
        """Translate normalized groups into the selected engine API.

        Parameters
        ----------
        longitudinal : bool
            Whether to target the longitudinal engine.

        Returns
        -------
        dict of str to Any
            Engine keyword arguments.
        """
        models = self.models
        cross = self.cross_fitting
        targeting = self.targeting
        inference = self.inference
        runtime = self.runtime
        split_plan = cross.split_plan
        _refuse_continuous_only(self)
        _refuse_mediation_only(self)
        common = {
            "outcome_learner": models.outcome_learner,
            "n_folds": cross.n_folds,
            "learner_folds": cross.learner_folds,
            "g_bounds": targeting.g_bounds,
            "q_bounds": targeting.q_bounds,
            "alpha": targeting.submodel_alpha,
            "max_iter": targeting.max_iter,
            "tol": targeting.tol,
            "alpha_sig": inference.alpha,
            "simultaneous": True if inference.simultaneous is None else inference.simultaneous,
            "n_multiplier": inference.n_multiplier,
            "multiplier_kind": inference.multiplier_kind,
            "band_scale": inference.band_scale,
            "band_reference": inference.band_reference,
            "random_state": runtime.random_state,
            "run_id": runtime.run_id,
            "n_jobs": runtime.n_jobs,
            "threads_per_fit": runtime.threads_per_fit,
        }
        if runtime.keep_learners:
            common["keep_learners"] = True
        if longitudinal:
            defaults = TMLEMethod()
            refused = [
                public_name
                for group_name, field_name, public_name in _LONGITUDINAL_POINT_ONLY
                if _differs_from_default(
                    getattr(getattr(self, group_name), field_name),
                    getattr(getattr(defaults, group_name), field_name),
                )
            ]
            if refused:
                raise MethodConfigurationError(
                    "longitudinal TMLE cannot apply point-treatment option(s): "
                    f"{refused}. Remove them or use a PointTreatment design."
                )
            if not cross.enabled:
                common["n_folds"] = 1
            common.update(
                {
                    "pseudo_learner": models.pseudo_learner,
                    "treatment_learner": models.treatment_learner,
                    "censoring_learner": models.censoring_learner,
                    "competing_learner": models.competing_learner,
                    "n_bootstrap": inference.n_bootstrap,
                    "bootstrap_resampling": inference.bootstrap_resampling,
                    "repeats": cross.repeats,
                    "stopping": targeting.stopping,
                    "step_bound": targeting.step_bound,
                    "step_search": targeting.step_search,
                    "iterate": targeting.iterate,
                    "density_bins": models.density_bins,
                    "ratio": models.ratio,
                    "survival_model": models.survival_model or "iterated_mean",
                    "targeting": targeting.algorithm,
                    "step_size": targeting.step_size,
                    "isotonic": targeting.isotonic,
                    "node_bounds": targeting.node_bounds,
                    "bootstrap_interval": inference.bootstrap_interval,
                    "cluster_variance": inference.cluster_variance,
                    "replicate_variance": inference.replicate_variance,
                    "max_memory_bytes": runtime.max_memory_bytes,
                }
            )
            if inference.variance == "switched":
                raise MethodConfigurationError.from_refusal(_LONGITUDINAL_SWITCHED)
            common["variance"] = inference.variance or "influence_curve"
            if inference.variance == "policy_weighted":
                if cross.enabled:
                    raise MethodConfigurationError.from_refusal(_POLICY_VARIANCE_CROSS_FIT)
                if inference.simultaneous is None:
                    # The policy-weighted fit defines each variance as a maximum, which is
                    # not a covariance, so it has no band to build.
                    common["simultaneous"] = False
            common["ratio_trim"] = targeting.ratio_trim
            common["hazard_pooling"] = models.hazard_pooling
            return common
        if targeting.ratio_trim is not None:
            raise MethodConfigurationError.from_refusal(_POINT_RATIO_TRIM)
        if models.hazard_pooling != TMLEMethod().models.hazard_pooling:
            raise MethodConfigurationError.from_refusal(_POINT_HAZARD_POOLING)
        if targeting.node_bounds is not None:
            raise MethodConfigurationError.from_refusal(_POINT_NODE_BOUNDS)
        over_time = [
            name
            for name in ("pseudo_learner", "censoring_learner", "competing_learner")
            if getattr(models, name) is not None
        ]
        if over_time:
            raise MethodConfigurationError.from_refusal(_point_over_time_learners(over_time))
        if inference.variance is not None:
            raise MethodConfigurationError.from_refusal(_POINT_VARIANCE)
        if inference.bootstrap_interval != "percentile":
            raise MethodConfigurationError.from_refusal(_POINT_BOOTSTRAP_INTERVAL)
        if models.survival_model not in (None, "iterated_mean") or targeting.isotonic:
            raise MethodConfigurationError(
                "survival_model= and isotonic= apply to a survival curve over time nodes, and "
                "a point-treatment functional has no curve. Remove them, or declare a "
                "longitudinal or TimeToEvent design"
            )
        common.update(
            {
                "treatment_learner": models.treatment_learner,
                "missingness_learner": models.missingness_learner,
                "intermediate_learner": models.intermediate_learner,
                "sampling_learner": models.sampling_learner,
                "phase_one_learner": models.phase_one_learner,
                "density_bins": models.density_bins,
                # The point fit's memory guard reads it; an engine without one refuses it.
                "max_memory_bytes": runtime.max_memory_bytes,
                "ratio": models.ratio,
                "screen_treatment": models.screen_treatment,
                "min_retain": models.min_retain,
                "outcome_by_arm": models.outcome_by_arm,
                "cross_fit": cross.enabled,
                "repeats": cross.repeats,
                "split_plan": split_plan,
                "stratify_folds": cross.stratify_by,
                "targeting_scheme": cross.targeting_scheme,
                "cv_evaluation": cross.fold_evaluation,
                "fluctuation": targeting.fluctuation,
                "targeting": targeting.algorithm,
                "nuisance_bound": targeting.nuisance_bound,
                "target_weights": targeting.target_weights,
                "step_size": targeting.step_size,
                "stopping": targeting.stopping,
                "step_bound": targeting.step_bound,
                "step_search": targeting.step_search,
                "iterate": targeting.iterate,
                "conditional_form": targeting.conditional_form,
                "sampling_bounds": targeting.sampling_bounds,
                "n_bootstrap": inference.n_bootstrap,
                "bootstrap_resampling": inference.bootstrap_resampling,
                "cluster_variance": inference.cluster_variance,
                "replicate_variance": inference.replicate_variance,
                "calibrate_propensity": inference.calibrate_propensity,
            }
        )
        if inference.simultaneous is None and cross.repeats > 1:
            # A repeated point fit defines a band only for a projection, which the engine
            # alone can tell, so an unset value reaches it as "a band where one is defined"
            # rather than as a request it would refuse (X150-F3).
            common["simultaneous"] = None
        return common


#: The targeting settings an EP fit reads: the bounds of the nuisances it debiases.  Every
#: other :class:`Targeting` field configures a fluctuation, which the EP learner does not fit.
_EP_TARGETING_FIELDS = ("g_bounds", "q_bounds", "nuisance_bound", "submodel_alpha")


def _ep_setting_refusal(names: list[str], why: str) -> Refusal:
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"EPMethod does not read {', '.join(names)}: {why}",
        alternative=(
            "Remove these settings, or declare model= and fit method='tmle', which reads them."
        ),
    )


@dataclass(frozen=True)
class EPMethod(TMLEMethod):
    """Configure the EP learner of a conditional effect curve.

    The EP learner (van der Laan, Carone and Luedtke, arXiv:2402.01972v2, a preprint) fits the
    outcome regressions and the treatment model out of fold, adjusts the outcome regressions
    by one weighted logistic regression on a sieve of the modifiers, and fits the curve to the
    adjusted contrast.  The curve has no confidence interval.  It estimates a
    :class:`cleverly.ConditionalContrast`; with ``model=None`` the target is the conditional
    effect itself, approximated within the final learner's class.

    Parameters
    ----------
    models : ModelSpec
        Nuisance learners and related model settings.
    cross_fitting : CrossFitting
        Sample-splitting settings.  The fit needs out-of-fold nuisances, so
        ``enabled=False``, ``repeats`` above 1 and ``fold_evaluation=True`` (the
        ``cv_evaluation=True`` shortcut) are refused.
    targeting : Targeting
        Only ``g_bounds``, ``q_bounds``, ``nuisance_bound`` and ``submodel_alpha`` are read;
        the EP learner fits no fluctuation, and any other non-default setting is refused.
    inference : Inference
        Must be the default: the EP curve has no interval (R1 of the P1 plan).
    runtime : Runtime
        Seed, run identifier, and parallelism.
    name : str
        Stable method name.
    sieve : Sieve or None
        The debiasing sieve of a fit with ``model=None``.  ``None`` uses
        ``Sieve.default(modifiers)``: additive cosines of the continuous modifiers and
        indicators of the categorical ones, sizes 1 to 6, chosen by cross-validation.  A
        fixed size or a declared schedule ``n -> size`` skips the cross-validation.  With
        ``model=`` declared on the estimand, the model is the sieve and this stays ``None``.
    final_learner : Any
        A learner of the curve on the modifier columns, in place of the default final stage
        on the sieve basis; ``model=None`` only.  On the difference scale it is a regressor
        fitted to the adjusted contrast.  On the log-ratio scale it is a classifier with
        ``predict_proba`` whose ``fit`` accepts ``sample_weight``: each row becomes a pair,
        label 1 weighted by the row weight times the adjusted treated mean and label 0 by
        the row weight times the adjusted reference mean, and the curve is the logit of the
        class-1 probability, clipped to the range of the fitted shares.  The two rows of a
        pair share a ``groups`` code.  ``HistGradientBoostingClassifier`` turns on early
        stopping above 10,000 rows, which the doubled data reach above 5,000 rows, and then
        validates on a random split that separates pairs; declare ``early_stopping=False``
        to keep every pair in the fit.

    See Also
    --------
    cleverly.ConditionalContrast : The estimand this method fits.
    cleverly.bases.Sieve : The sieve and its size rule.
    TMLEMethod : The projection fit with intervals, for a declared model.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from sklearn.linear_model import LogisticRegression
    >>> from cleverly import CausalStudy, ConditionalContrast, EPMethod, PointTreatment
    >>> from cleverly.bases import Cosine, Modifiers, Sieve
    >>> rng = np.random.default_rng(0)
    >>> w = rng.uniform(0.0, 1.0, 400)
    >>> a = rng.binomial(1, 0.5, 400)
    >>> y = rng.binomial(1, 0.3 + 0.3 * a * w)
    >>> study = CausalStudy(
    ...     pd.DataFrame({"W": w, "A": a, "Y": y}),
    ...     design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",)),
    ... )
    >>> effect = study.identify(ConditionalContrast(Modifiers(["W"], domains={"W": (0.0, 1.0)})))
    >>> method = EPMethod(sieve=Sieve(Cosine(["W"], size=3), size=2)).with_overrides(
    ...     outcome_learner=LogisticRegression(),
    ...     treatment_learner=LogisticRegression(),
    ...     random_state=0,
    ... )
    >>> curve = effect.estimate(method)
    >>> curve.fitted_method, curve.inference_status, curve.sieve.chosen
    ('ep', 'no_interval', 2)
    """

    name: str = "ep"
    sieve: Any = None
    final_learner: Any = None

    def __post_init__(self) -> None:
        super().__post_init__()
        from .bases import Sieve

        if self.sieve is not None and not isinstance(self.sieve, Sieve):
            raise MethodConfigurationError(
                f"EPMethod(sieve=...) takes a cleverly.bases.Sieve; got {self.sieve!r}",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Pass Sieve(basis, size=...), or None for the default sieve.",
            )
        if self.inference != Inference():
            from .estimators.ep import EP_INTERVAL_REFUSAL

            raise MethodConfigurationError.from_refusal(EP_INTERVAL_REFUSAL)
        defaults = Targeting()
        targeting = [
            name
            for name in Targeting.__dataclass_fields__
            if name not in _EP_TARGETING_FIELDS
            and _differs_from_default(getattr(self.targeting, name), getattr(defaults, name))
        ]
        if targeting:
            raise MethodConfigurationError.from_refusal(
                _ep_setting_refusal(
                    targeting,
                    "the EP learner fits no fluctuation, so these settings would change nothing.",
                )
            )
        cross = self.cross_fitting
        unread = [
            name
            for name, refused in (
                ("cross_fit=False", not cross.enabled),
                ("repeats above 1", cross.repeats != 1),
                ("cv_evaluation=True", cross.fold_evaluation),
                (
                    f"targeting_scheme={cross.targeting_scheme!r}",
                    cross.targeting_scheme != CrossFitting().targeting_scheme,
                ),
            )
            if refused
        ]
        if unread:
            raise MethodConfigurationError.from_refusal(
                _ep_setting_refusal(
                    unread,
                    "the debiasing regression pools every row with its own out-of-fold "
                    "nuisances from one split, and fits no fold-level update.",
                )
            )

    def estimator_kwargs(self, *, longitudinal: bool = False) -> dict[str, Any]:
        """The point translation's keywords, refusing a memory budget the EP learner never reads.

        Parameters
        ----------
        longitudinal : bool
            Passed through to :meth:`TMLEMethod.estimator_kwargs`.

        Returns
        -------
        dict
            The keywords.
        """
        _refuse_unguarded_memory(self, "The EP learner")
        return super().estimator_kwargs(longitudinal=longitudinal)

    def with_overrides(self, **overrides: Any) -> EPMethod:
        """Return a copy with flat shortcuts normalized by concern.

        Parameters
        ----------
        **overrides : Any
            The shortcuts :meth:`TMLEMethod.with_overrides` takes, plus ``sieve`` and
            ``final_learner``.

        Returns
        -------
        EPMethod
            New immutable configuration.
        """
        own = {key: overrides.pop(key) for key in ("sieve", "final_learner") if key in overrides}
        method = super().with_overrides(**overrides)
        assert isinstance(method, EPMethod)
        return replace(method, **own) if own else method


@dataclass(frozen=True)
class CollaborativeTMLEMethod(TMLEMethod):
    """Configure collaborative treatment-mechanism selection.

    Parameters
    ----------
    models : ModelSpec
        Nuisance learners and related model settings.
    cross_fitting : CrossFitting
        Sample-splitting settings.
    targeting : Targeting
        Fluctuation and solver settings.
    inference : Inference
        Interval and resampling settings.
    runtime : Runtime
        Seed, run identifier, and parallelism.
    name : str
        Stable method name.
    strategy : {"greedy", "ordered", "discrete", "lasso", "learners", "derivative", "oat"}, \
default="greedy"
        Collaborative search strategy. ``"greedy"``, ``"ordered"``, ``"discrete"``,
        ``"lasso"`` and ``"learners"`` report no confidence interval, no p-value and no
        standard error, with two exceptions that the Notes state. F18 in the roadmap holds
        the reason. ``"oat"`` reports no interval, for the reason F19 holds, except on a
        per-arm fit with ``ParametricOutcome`` and ``ParametricMechanism`` that
        ``cleverly.estimators.ctmle.per_arm_parametric_support`` admits (X58), in sample or
        cross-fitted, with any number of arms and with observation weights. That fit reports
        pointwise intervals and a simultaneous band. ``"derivative"`` is C-TMLE0. It
        selects nothing and reports the ordinary TMLE interval.
    preorder : {"logistic", "partial_correlation"} or None, default=None
        Preordering rule for candidate covariates.
    ordering : tuple of str or None, default=None
        Explicit covariate order.
    candidates : tuple of tuple of str or None, default=None
        Explicit nested adjustment candidates.
    selection_folds : int, default=5
        Outer folds used to select a candidate.
    selection_inner_folds : int, default=2
        Inner folds used to evaluate learners during selection.
    loss : {"auto", "loglik", "squared"}, default="auto"
        Candidate-selection loss.
    penalty : bool, default=True
        Whether to apply the collaborative complexity penalty.
    selection_estimand : str or None, default=None
        Estimand used by the selector.  ``None`` selects for the estimand the fit reports:
        the identified point mean estimand (``"ate"``, ``"rr"``, ``"or"``, ``"ey"``,
        ``"ey1"`` or ``"ey0"``) when a study fits the method, ``"ate"`` when the method is
        translated alone for the point-treatment engine, and the per-arm selection of
        :class:`~cleverly.longitudinal.SurvivalCTMLE` on the time-to-event route.  An
        explicit value has to be one of the estimands the fit reports.
    oat_design : {"per_arm", "shared"} or None, default=None
        The treatment design of ``strategy="oat"``. ``None`` resolves to ``"per_arm"``.
        ``"shared"`` fits the one categorical mechanism of ``ctmle3`` and reports no
        interval, for the reason F19 in the roadmap holds. ``"per_arm"`` reports an interval
        only on the fits that the ``strategy`` entry names.
    lambdas : tuple of float or None, default=None
        The penalty grid of ``strategy="lasso"``: two or more penalties, strictly
        decreasing, with 0 allowed only as the last value. ``None`` uses ``glmnet``'s default
        grid with 0 appended. Under ``strategy="derivative"``, the pair ``(mechanism,
        partner)`` of two different penalties, or ``None`` to choose the mechanism penalty by
        cross-validation.
    treatment_candidates : tuple or None, default=None
        The declared candidates of ``strategy="learners"``, from the least to the most
        adaptive: unfitted learners, or :class:`~cleverly.estimators.PropensityArrays`
        pairs. ``treatment_learner`` on every covariate is appended as the last candidate.
        Under ``strategy="derivative"``, the pair ``(mechanism, partner)`` of two unfitted
        learners or two arrays of treatment probabilities.
    selection_split : tuple of int or None, default=None
        Fold labels ``0`` to ``V - 1``, one for each row, used in place of the random
        selection split. ``selection_folds`` must equal ``V``.
    patience : int or None, default=None
        Stop the cross-validated scoring of the candidate path after this many candidates
        score worse than the best so far, as ``patience`` does in R ``ctmle``. ``None`` reads
        the whole path. It applies to ``"greedy"``, ``"ordered"``, ``"discrete"``,
        ``"lasso"`` and ``"learners"``. The fit keeps its ``working_mechanism_plugin`` status.

    See Also
    --------
    TMLEMethod : The base configuration, without covariate selection.
    DRTMLEMethod : Extra score equations against one inconsistent nuisance, valid in the cases its
        contract lists.
    cleverly.estimators.ctmle : Why selection is made against the targeted loss.

    Notes
    -----
    The default ``"greedy"`` strategy selects a working treatment mechanism, and so do
    ``"ordered"``, ``"discrete"``, ``"lasso"`` and ``"learners"``. No result shows that the
    reported curve is the estimator's influence curve at that mechanism. Their estimates
    therefore raise :class:`~cleverly.exceptions.CapabilityError` from ``std_error``, ``ci``
    and ``pvalue``. Each estimate keeps ``plugin_std_error`` and ``plugin_interval`` as a
    diagnostic, which is not a confidence statement. For an interval, use
    :class:`TMLEMethod`. There are two exceptions. A ``"discrete"`` fit whose one declared
    candidate is the full adjustment set, and a ``"learners"`` fit with an empty
    ``treatment_candidates`` list, select nothing, equal the ordinary TMLE, and report the
    ordinary interval.

    ``strategy="oat"`` selects nothing, and it keeps the diagnostic only on either design:
    condition (v) of Benkeser, Cai and van der Laan (2020), Theorem 1, fails for an
    estimated outcome regression. The exception is a per-arm fit with the pair
    :class:`~cleverly.learners.ParametricOutcome` and
    :class:`~cleverly.learners.ParametricMechanism` that ``per_arm_parametric_support``
    admits, which reports an interval from a stacked influence curve.

    ``strategy="derivative"`` adds a derivative column for each arm to one TMLE update.
    The columns contain the clever covariates, so the update solves the efficient influence
    curve equation, and the fit reports the ordinary TMLE interval.

    Examples
    --------
    >>> from cleverly import CollaborativeTMLEMethod
    >>> method = CollaborativeTMLEMethod(strategy="greedy", selection_folds=3)
    >>> method.name, method.selection_folds
    ('collaborative_tmle', 3)

    Stop the scoring of the candidate path once two candidates score worse than the best so far:

    >>> CollaborativeTMLEMethod(strategy="greedy", patience=2).patience
    2

    The collaborative fields are additions.  Everything :class:`TMLEMethod` configures is
    still configured the same way:

    >>> from cleverly import CrossFitting
    >>> CollaborativeTMLEMethod(cross_fitting=CrossFitting(n_folds=5)).cross_fitting.n_folds
    5
    """

    _collaborative: ClassVar[bool] = True
    _ratio_refusal: ClassVar[Refusal | None] = Refusal(
        RefusalReason.INVALID_DECLARATION,
        "ratio='classifier' sets how a modified treatment policy's density ratio is "
        "estimated, and collaborative TMLE fits no policies=: its collaborative score is "
        "derived for arm means.",
        alternative="Drop ratio=, or fit ModifiedTreatmentPolicy with TMLEMethod.",
    )

    strategy: str = "greedy"
    preorder: str | None = None
    ordering: tuple[str, ...] | None = None
    candidates: tuple[tuple[str, ...], ...] | None = None
    selection_folds: int = 5
    selection_inner_folds: int = 2
    loss: str = "auto"
    penalty: bool = True
    selection_estimand: str | None = None
    oat_design: str | None = None
    lambdas: tuple[float, ...] | None = None
    treatment_candidates: tuple[Any, ...] | None = None
    selection_split: tuple[int, ...] | None = None
    patience: int | None = None
    name: str = "collaborative_tmle"

    def __post_init__(self) -> None:
        super().__post_init__()
        from .estimators.ctmle import PropensityArrays, _is_array_like

        for name in ("lambdas", "treatment_candidates", "selection_split"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, tuple):
                object.__setattr__(self, name, tuple(value))
        # A lone array entry passes through, so the engine names the ctmleGeneral pair.
        for index, entry in enumerate(self.treatment_candidates or ()):
            if not isinstance(entry, PropensityArrays) and not _is_array_like(entry):
                _validate_learner(entry, f"treatment_candidates[{index}]")

    def estimator_kwargs(self, *, longitudinal: bool = False) -> dict[str, Any]:
        """Translate this configuration for the point-treatment CTMLE engine.

        Parameters
        ----------
        longitudinal : bool
            Whether to translate for
            :class:`~cleverly.longitudinal.SurvivalCTMLE`, the time-to-event engine.

        Returns
        -------
        dict of str to Any
            CTMLE or SurvivalCTMLE engine keyword arguments.

        Notes
        -----
        The time-to-event engine fits hazards and reports no band, so the unset
        ``survival_model=None`` and ``simultaneous=None`` resolve to ``"hazard"`` and
        ``False`` there, and the unset ``selection_estimand=None`` is the engine's per-arm
        selection.  On the point-treatment engine it resolves to ``"ate"``, the engine's own
        default; a study resolves it to the identified estimand instead.  An explicit value
        passes through, including
        ``survival_model="iterated_mean"`` and ``simultaneous=True``, and the engine refuses
        what it cannot fit.
        """
        if longitudinal:
            kwargs = TMLEMethod.estimator_kwargs(self, longitudinal=True)
            if self.models.survival_model is None:
                kwargs["survival_model"] = "hazard"
            if self.inference.simultaneous is None:
                kwargs["simultaneous"] = False
            return {
                **kwargs,
                "strategy": self.strategy,
                "preorder": self.preorder,
                "ordering": self.ordering,
                "candidates": self.candidates,
                "selection_folds": self.selection_folds,
                "selection_inner_folds": self.selection_inner_folds,
                "loss": self.loss,
                "penalty": self.penalty,
                "selection_estimand": self.selection_estimand,
                "oat_design": self.oat_design,
                "lambdas": self.lambdas,
                "treatment_candidates": self.treatment_candidates,
                "selection_split": self.selection_split,
                "patience": self.patience,
            }
        return {
            **super().estimator_kwargs(),
            "strategy": self.strategy,
            "preorder": self.preorder,
            "ordering": self.ordering,
            "candidates": self.candidates,
            "selection_folds": self.selection_folds,
            "selection_inner_folds": self.selection_inner_folds,
            "loss": self.loss,
            "penalty": self.penalty,
            "selection_estimand": (
                "ate" if self.selection_estimand is None else self.selection_estimand
            ),
            "oat_design": self.oat_design,
            "lambdas": self.lambdas,
            "treatment_candidates": self.treatment_candidates,
            "selection_split": self.selection_split,
            "patience": self.patience,
        }


#: The iteration cap of the survival drift loop, the default of ``SurvivalDRTMLE``.
SURVIVAL_DRIFT_MAX_ITER = 200


@dataclass(frozen=True)
class DRTMLEMethod(TMLEMethod):
    """Configure the reduced-dimension DR-TMLE correction.

    Parameters
    ----------
    models : ModelSpec
        Nuisance learners and related model settings.
    cross_fitting : CrossFitting
        Sample-splitting settings.
    targeting : Targeting
        Fluctuation and solver settings.
    inference : Inference
        Interval and resampling settings.
    runtime : Runtime
        Seed, run identifier, and parallelism.
    name : str
        Stable method name.
    guard : tuple of {"Q", "g"}, default=("Q", "g")
        The extra score equations to solve, named by the nuisance whose misspecification each
        one corrects: ``"Q"`` adds equation (9) and ``"g"`` adds equation (10).  A survival
        outcome over time takes both or none: ``()`` runs hazard ``LTMLE``
        (:class:`~cleverly.longitudinal.SurvivalDRTMLE`).
    reduction : {"univariate", "bivariate"}, default="univariate"
        Reduced-regression family.
    reduced_outcome_learner : estimator or None, default=None
        Learner for the reduced outcome regression ``Q_r``.
    reduced_treatment_learner : estimator or None, default=None
        Learner for the reduced treatment probability ``g_{r,1}``.
    reduced_mechanism_residual_learner : estimator or None, default=None
        Learner for the reduced mechanism-residual regression ``g_{r,2}``. ``None`` uses
        the default regression learner, also when ``reduced_outcome_learner`` is set.
    reduced_crossfit : {"foldwise", "pooled"}, default="foldwise"
        Cross-fitting construction for the reduced regressions. ``"foldwise"`` keeps each
        fold's reduced regressions apart from that fold's data; ``"pooled"`` is R
        ``drtmle``'s ``cvFolds`` construction.
    update_order : {"drtmle", "benkeser"}, default="drtmle"
        Order of reduced targeting updates.
    evaluation : dataframe or None, default=None
        Optional evaluation data for a companion fit.
    randomized : bool, default=False
        Whether treatment was randomized, for a fit with missing outcomes.  ``False`` fits an
        observational missing outcome with the composite indicator.  Known treatment
        probabilities belong to the design:
        ``PointTreatment(treatment_probabilities=...)``.

    See Also
    --------
    TMLEMethod : The base configuration, without the reduced-dimension correction.
    CollaborativeTMLEMethod : A treatment mechanism selected for the targeted estimate.
    ModelSpec : Owns the first-stage learners the reduced regressions correct.

    Examples
    --------
    >>> from cleverly import DRTMLEMethod
    >>> method = DRTMLEMethod(guard=("Q", "g"))
    >>> method.name, method.guard
    ('drtmle', ('Q', 'g'))

    A randomized trial knows its own treatment mechanism, so only the outcome regression
    needs guarding:

    >>> DRTMLEMethod(guard=("Q",), randomized=True).guard
    ('Q',)
    """

    _ratio_refusal: ClassVar[Refusal | None] = Refusal(
        RefusalReason.INVALID_DECLARATION,
        "ratio='classifier' sets how a modified treatment policy's density ratio is "
        "estimated, and DR-TMLE fits no policies=: its reduced-dimension regressions are "
        "derived for counterfactual means under static treatment.",
        alternative="Drop ratio=, or fit ModifiedTreatmentPolicy with TMLEMethod.",
    )

    guard: tuple[str, ...] = ("Q", "g")
    reduction: str = "univariate"
    reduced_outcome_learner: Any = None
    reduced_treatment_learner: Any = None
    reduced_mechanism_residual_learner: Any = None
    reduced_crossfit: str = "foldwise"
    update_order: str = "drtmle"
    evaluation: Any = None
    randomized: bool = False
    name: str = "drtmle"

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_learner(self.reduced_outcome_learner, "reduced_outcome_learner")
        _validate_learner(self.reduced_treatment_learner, "reduced_treatment_learner")
        _validate_learner(
            self.reduced_mechanism_residual_learner, "reduced_mechanism_residual_learner"
        )

    def estimator_kwargs(self, *, longitudinal: bool = False) -> dict[str, Any]:
        """Translate this configuration for the point-treatment DR-TMLE engine.

        Parameters
        ----------
        longitudinal : bool
            Whether to translate for :class:`~cleverly.longitudinal.SurvivalDRTMLE`, the
            time-to-event engine.

        Returns
        -------
        dict of str to Any
            DRTMLE or SurvivalDRTMLE engine keyword arguments.

        Notes
        -----
        The time-to-event engine fits hazards and reports no band, so the unset
        ``survival_model=None`` and ``simultaneous=None`` resolve to ``"hazard"`` and
        ``False`` there, and the default ``Targeting.max_iter`` resolves to the drift loop's
        cap of 200 iterations.  The engine refuses a panel with the F5 text, and every
        point-only setting it cannot read.
        """
        if longitudinal:
            kwargs = TMLEMethod.estimator_kwargs(self, longitudinal=True)
            if self.models.survival_model is None:
                kwargs["survival_model"] = "hazard"
            if self.inference.simultaneous is None:
                kwargs["simultaneous"] = False
            if self.targeting.max_iter == Targeting().max_iter:
                # The drift loop's own cap; Targeting's default caps a hazard solve.
                kwargs["max_iter"] = SURVIVAL_DRIFT_MAX_ITER
            return {
                **kwargs,
                "guard": self.guard,
                "reduction": self.reduction,
                "reduced_outcome_learner": self.reduced_outcome_learner,
                "reduced_treatment_learner": self.reduced_treatment_learner,
                "reduced_mechanism_residual_learner": self.reduced_mechanism_residual_learner,
                "reduced_crossfit": self.reduced_crossfit,
                "update_order": self.update_order,
                "evaluation": self.evaluation,
                "randomized": self.randomized,
            }
        return {
            **super().estimator_kwargs(),
            "guard": self.guard,
            "reduction": self.reduction,
            "reduced_outcome_learner": self.reduced_outcome_learner,
            "reduced_treatment_learner": self.reduced_treatment_learner,
            "reduced_mechanism_residual_learner": self.reduced_mechanism_residual_learner,
            "reduced_crossfit": self.reduced_crossfit,
            "update_order": self.update_order,
            "evaluation": self.evaluation,
            "randomized": self.randomized,
        }


@dataclass(frozen=True)
class AdaptiveIPTWMethod(TMLEMethod):
    """Configure the adaptive-propensity IPTW estimator.

    The estimator reports the Horvitz-Thompson mean of each arm with a propensity that is
    targeted along the reduced regression of the outcome on the fitted propensity (van der
    Laan 2012, WP302, Theorem 1). It fits no outcome regression, so the fluctuation settings
    of :class:`Targeting` and the ``ratio`` and ``density_bins`` settings of :class:`ModelSpec`
    stay at their defaults. An interval needs a known treatment mechanism. Otherwise the
    fit reports point estimates under the status ``estimated_mechanism_plugin``.

    Parameters
    ----------
    models : ModelSpec
        Nuisance learners and related model settings.
    cross_fitting : CrossFitting
        Sample-splitting settings.
    targeting : Targeting
        Mechanism-tilt and solver settings.
    inference : Inference
        Interval and resampling settings.
    runtime : Runtime
        Seed, run identifier, and parallelism.
    name : str
        Stable method name.
    form : {"targeted", "one_step"}, default="targeted"
        The reported form. ``"targeted"`` is the Horvitz-Thompson mean at the tilted
        propensity. ``"one_step"`` is the estimating-equation correction at the initial
        nuisances. A fit computes both and records the other.
    reduced_outcome_learner : estimator or None, default=None
        Learner for the reduced regression of the outcome on the fitted propensity. ``None``
        takes ``models.outcome_learner``, and then the default Super Learner.

    See Also
    --------
    TMLEMethod : Fits an outcome regression and a fluctuation of it.
    DRTMLEMethod : Corrects both nuisances with reduced-dimension regressions.
    ModelSpec : Owns the treatment learner the propensity is fitted with.

    Examples
    --------
    >>> from cleverly import ATE, AdaptiveIPTWMethod, CausalStudy, ModelSpec, PointTreatment
    >>> from cleverly.datasets import make_nonlinear_ate
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> frame, _ = make_nonlinear_ate(n=200, seed=0)
    >>> study = CausalStudy(
    ...     frame,
    ...     design=PointTreatment(
    ...         outcome="Y", treatment="A", adjustment=["W1", "W2", "W3", "W4"]
    ...     ),
    ... )
    >>> models = ModelSpec(
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(max_iter=1000),
    ... )
    >>> result = study.identify(ATE()).estimate(
    ...     method=AdaptiveIPTWMethod(models=models), cross_fit=False, random_state=0
    ... )
    >>> sorted(result.estimates), result.inference_status
    (['ate'], 'estimated_mechanism_plugin')
    """

    _ratio_refusal: ClassVar[Refusal | None] = Refusal(
        RefusalReason.INVALID_DECLARATION,
        "AdaptiveIPTW fits no outcome regression, so ratio= does not apply. Remove it.",
    )
    _density_bins_refusal: ClassVar[Refusal | None] = Refusal(
        RefusalReason.INVALID_DECLARATION,
        "AdaptiveIPTW fits no outcome regression, so density_bins= does not apply. Remove it.",
    )

    form: str = "targeted"
    reduced_outcome_learner: Any = None
    name: str = "adaptive_iptw"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.form not in ("targeted", "one_step"):
            raise ValueError(f"form must be 'targeted' or 'one_step'; got {self.form!r}")
        _validate_learner(self.reduced_outcome_learner, "reduced_outcome_learner")

    def estimator_kwargs(self, *, longitudinal: bool = False) -> dict[str, Any]:
        """Translate this configuration for the point-treatment adaptive IPTW engine.

        Parameters
        ----------
        longitudinal : bool
            Must be false because adaptive IPTW has no longitudinal derivation.

        Returns
        -------
        dict of str to Any
            Engine keyword arguments.

        Raises
        ------
        MethodConfigurationError
            When ``longitudinal`` is true, or ``max_memory_bytes`` is set: adaptive IPTW runs
            no memory guard.
        """
        if longitudinal:
            raise MethodConfigurationError.from_refusal(ADAPTIVE_IPTW_LONGITUDINAL_REFUSAL)
        _refuse_unguarded_memory(self, "AdaptiveIPTW")
        return {
            **super().estimator_kwargs(),
            "form": self.form,
            "reduced_outcome_learner": self.reduced_outcome_learner,
        }


#: The settings of the shared configuration groups that :class:`AdaptiveTMLEMethod` reads,
#: as ``(group, field)``. Every other field of :class:`ModelSpec`, :class:`CrossFitting`,
#: :class:`Targeting`, :class:`Inference` and :class:`Runtime` must keep its default, so a
#: field added to a group later is refused until it is read here.
ATMLE_FIELDS: frozenset[tuple[str, str]] = frozenset(
    {
        ("models", "outcome_learner"),
        ("models", "treatment_learner"),
        ("models", "missingness_learner"),
        ("cross_fitting", "enabled"),
        ("cross_fitting", "n_folds"),
        ("cross_fitting", "learner_folds"),
        ("cross_fitting", "split_plan"),
        ("targeting", "g_bounds"),
        ("inference", "alpha"),
        ("runtime", "random_state"),
        ("runtime", "threads_per_fit"),
        ("runtime", "run_id"),
        ("runtime", "keep_learners"),
        ("runtime", "max_memory_bytes"),
        ("runtime", "n_jobs"),
    }
)

#: Why adaptive TMLE takes one outer split.
ATMLE_REPEATS_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "No source combines adaptive working-model fits across repeated splits; a median of fits "
    "with different working models has no derived variance.",
    alternative="Use CrossFitting(repeats=1).",
)

#: Why the adaptive CV-TMLE needs three folds.
ATMLE_CV_FOLDS_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "The adaptive CV-TMLE selects each fold's working model with nuisances that read neither "
    "that fold nor the row's own fold, which needs at least three folds. Use n_folds=3 or "
    "more, or form='pooled'.",
)


#: Why the adaptive CV-TMLE cannot run with cross-fitting off.
ATMLE_CV_OFF_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "The adaptive CV-TMLE selects and targets each fold's working models on the other folds, "
    "so it needs folds; cross-fitting is off.",
    alternative="Use CrossFitting(enabled=True) with three or more folds, or form='pooled'.",
)

#: Why each unread setting group does not apply to adaptive TMLE.
_ATMLE_UNREAD_REASONS: dict[str, str] = {
    "models": (
        "adaptive TMLE reads the outcome, treatment and missingness learners and nothing "
        "else of ModelSpec"
    ),
    "cross_fitting": (
        "adaptive TMLE has one outer split and its own targeting scheme, so this setting "
        "has no effect"
    ),
    "targeting": "adaptive TMLE fits no outcome fluctuation",
    "inference": (
        "adaptive TMLE reports one influence-curve interval and draws no bootstrap or "
        "simultaneous band"
    ),
    "runtime": (
        "adaptive TMLE reads the seed, run identifier, n_jobs, threads_per_fit, "
        "keep_learners and max_memory_bytes of Runtime"
    ),
}


@dataclass(frozen=True)
class AdaptiveTMLEMethod(TMLEMethod):
    """Configure adaptive TMLE for a randomized trial pooled with external data.

    The estimator of van der Laan, Qiu, Tarp and van der Laan (arXiv:2405.07186v2) learns two
    working models by lasso over a dictionary of covariate functions: one for the treatment
    effect on the pooled rows, and one for how the external outcomes differ from the trial's.
    It then targets the trial's effect, removing the bias the second model describes. The
    interval covers the effect within the selected working models, so every estimate carries
    the status ``working_model_projection``. Only :class:`~cleverly.TrialWithExternalData`
    takes this method.

    The method reads the learners of :class:`ModelSpec`, ``enabled``, ``n_folds``,
    ``learner_folds`` and ``split_plan`` of :class:`CrossFitting`, ``g_bounds`` of
    :class:`Targeting`, ``alpha`` of :class:`Inference` and ``random_state`` and ``run_id``
    of :class:`Runtime`. Every other field of those groups must keep its default, and a
    changed one is refused by name with the reason it has no effect.

    Parameters
    ----------
    models : ModelSpec
        ``outcome_learner`` fits the outcome regressions, ``treatment_learner`` the pooled
        treatment mechanism, and ``missingness_learner`` the outcome-observation mechanism.
        ``None`` takes the default Super Learner library.
    cross_fitting : CrossFitting, default=CrossFitting(n_folds=5)
        The outer split, drawn stratified by trial membership (and by the outcome when it is
        binary) so that each fold holds trial and external rows in proportion.
        ``learner_folds`` also sets the folds of the cross-validation that
        chooses each lasso penalty. ``form="cv"`` needs ``enabled=True`` and at least three
        folds. ``form="pooled"`` with ``enabled=False`` fits every nuisance on every row. A
        ``split_plan`` supplies the outer folds in place of a drawn split. ``repeats`` above
        one is refused.
    targeting : Targeting
        ``g_bounds`` bounds the treatment, trial-membership and observation probabilities.
    inference : Inference
        ``alpha`` sets the interval's level.
    runtime : Runtime
        Seed, run identifier, ``n_jobs`` (worker processes for the nuisance fits, the
        ``"cv"`` form's working-model selections and wide inner fold paths, as the memory
        budget allows), ``threads_per_fit``, ``keep_learners`` and ``max_memory_bytes``.
    name : str
        Stable method name.
    form : {"cv", "pooled"}, default="cv"
        ``"cv"`` is the adaptive CV-TMLE (Appendix C, Theorem 2), which selects each fold's
        working models on the other folds. ``"pooled"`` is Algorithm 1 (Section 7,
        Theorem 1), which selects them on every row with cross-fitted nuisances.
    working_basis : scikit-learn transformer or None, default=None
        Maps the covariates to the dictionary the working models are selected from.
        ``None`` takes a standardized linear term, hinge terms at five quantile knots and
        pairwise products for each continuous covariate, and indicators for a covariate with
        few values.
    source_learner : estimator or None, default=None
        Learner for the trial-membership probabilities ``P(S = 1 | W, A)`` and
        ``P(S = 1 | W)``. ``None`` takes ``models.treatment_learner``, then the default
        Super Learner.
    force_arm : bool, default=False
        Leave the arm column ``A`` of the bias model unpenalized, as the ``atmle`` package
        does by default (``force_A = TRUE``). ``False`` penalizes it like every other column
        except the constant, which is the default here because a forced ``A`` gives each
        external arm a free mean shift: the external rows then carry no information on the
        effect's level, and the efficiency bound is the trial-only one (on the exact law
        ``a0`` the standard deviation of the influence function is 0.48 of the trial-only
        bound with ``A`` penalized and 1.00 with ``A`` forced). With controls-only external
        data there is no arm column and the setting has no effect.

    Raises
    ------
    MethodConfigurationError
        When ``form`` is not ``"cv"`` or ``"pooled"``, when ``force_arm`` is not a bool, when
        ``repeats`` is above one, when ``form="cv"`` has fewer than three folds or
        cross-fitting off, or when a field the method does not read differs from its default.

    See Also
    --------
    TrialWithExternalData : The design this method fits.
    TrialATE : The effect it estimates.
    cleverly.estimators.atmle_result.AdaptiveTMLEResult : What a fit returns.

    Examples
    --------
    >>> from cleverly import AdaptiveTMLEMethod, CrossFitting
    >>> method = AdaptiveTMLEMethod(form="pooled", cross_fitting=CrossFitting(n_folds=3))
    >>> method.name, method.form, method.cross_fitting.n_folds
    ('atmle', 'pooled', 3)

    A setting the method does not read is refused before any fit:

    >>> from cleverly import MethodConfigurationError
    >>> try:
    ...     AdaptiveTMLEMethod().with_overrides(n_bootstrap=200)
    ... except MethodConfigurationError as error:
    ...     print(str(error).split(";")[1].strip())
    inference.n_bootstrap does not apply. Remove it.
    """

    _ratio_refusal: ClassVar[Refusal | None] = None
    _density_bins_refusal: ClassVar[Refusal | None] = None

    cross_fitting: CrossFitting = CrossFitting(n_folds=5)
    form: Literal["cv", "pooled"] = "cv"
    working_basis: Any = None
    source_learner: Any = None
    force_arm: bool = False
    name: str = "atmle"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.form not in ("cv", "pooled"):
            raise MethodConfigurationError(
                f"form must be 'cv' or 'pooled'; got {self.form!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        cross = self.cross_fitting
        if cross.repeats > 1:
            raise MethodConfigurationError.from_refusal(ATMLE_REPEATS_REFUSAL)
        if self.form == "cv" and not cross.enabled:
            raise MethodConfigurationError.from_refusal(ATMLE_CV_OFF_REFUSAL)
        if self.form == "cv" and cross.split_plan is None and cross.n_folds < 3:
            raise MethodConfigurationError.from_refusal(ATMLE_CV_FOLDS_REFUSAL)
        defaults = AdaptiveTMLEMethod.__dataclass_fields__
        for group in ("models", "cross_fitting", "targeting", "inference", "runtime"):
            value = getattr(self, group)
            default = defaults[group].default
            for item in dataclass_fields(value):
                if (group, item.name) in ATMLE_FIELDS:
                    continue
                if _differs_from_default(getattr(value, item.name), getattr(default, item.name)):
                    raise MethodConfigurationError(
                        f"{_ATMLE_UNREAD_REASONS[group]}; {group}.{item.name} does not "
                        "apply. Remove it.",
                        reason=RefusalReason.INVALID_DECLARATION,
                    )
        if self.working_basis is not None and not (
            callable(getattr(self.working_basis, "fit", None))
            and callable(getattr(self.working_basis, "transform", None))
        ):
            raise MethodConfigurationError(
                "working_basis must be a scikit-learn transformer with fit and transform, or "
                f"None; got {type(self.working_basis).__name__}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if not isinstance(self.force_arm, bool):
            raise MethodConfigurationError(
                f"force_arm must be True or False; got {self.force_arm!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        _validate_learner(self.source_learner, "source_learner")

    def estimator_kwargs(self, *, longitudinal: bool = False) -> dict[str, Any]:
        """Translate this configuration for the adaptive TMLE engine.

        The learners are returned as declared: the fit resolves ``None`` to the default
        library once it knows the outcome family, and ``g_bounds="auto"`` once it knows the
        number of rows.

        Parameters
        ----------
        longitudinal : bool
            Must be false, because adaptive TMLE is derived for one treatment decision.

        Returns
        -------
        dict of str to Any
            Engine keyword arguments.

        Raises
        ------
        MethodConfigurationError
            When ``longitudinal`` is true.
        """
        if longitudinal:
            raise MethodConfigurationError(
                "adaptive TMLE is derived for one treatment decision in a trial pooled with "
                "external data; declare TrialWithExternalData",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        models = self.models
        cross = self.cross_fitting
        return {
            "outcome_learner": models.outcome_learner,
            "treatment_learner": models.treatment_learner,
            "source_learner": (
                self.source_learner if self.source_learner is not None else models.treatment_learner
            ),
            "missingness_learner": models.missingness_learner,
            "g_bounds": self.targeting.g_bounds,
            "basis": self.working_basis,
            "form": self.form,
            "force_arm": self.force_arm,
            "n_folds": cross.n_folds,
            "cross_fit": cross.enabled,
            "split_plan": cross.split_plan,
            "inner_folds": cross.learner_folds,
            "random_state": self.runtime.random_state,
            "n_jobs": self.runtime.n_jobs,
            "threads_per_fit": self.runtime.threads_per_fit,
            "keep_learners": self.runtime.keep_learners,
            "max_memory_bytes": self.runtime.max_memory_bytes,
        }


#: The fields of :class:`TMLEMethod` a kernel-smoothed dose-response curve reads, which
#: ``CausalStudy`` forwards to :class:`~cleverly.estimators.DoseResponseTMLE`.
DOSE_RESPONSE_FIELDS: frozenset[tuple[str, str]] = frozenset(
    {
        ("models", "outcome_learner"),
        ("models", "treatment_learner"),
        ("models", "density_bins"),
        ("cross_fitting", "enabled"),
        ("cross_fitting", "n_folds"),
        ("cross_fitting", "learner_folds"),
        ("targeting", "fluctuation"),
        ("targeting", "q_bounds"),
        ("inference", "alpha"),
        ("inference", "n_multiplier"),
        ("inference", "multiplier_kind"),
        ("inference", "band_reference"),
        ("inference", "simultaneous"),
        ("runtime", "random_state"),
        ("runtime", "threads_per_fit"),
        ("runtime", "run_id"),
        ("runtime", "n_jobs"),
        ("runtime", "keep_learners"),
        ("runtime", "max_memory_bytes"),
    }
)

#: The well-posed fields the dose-response curve does not take yet, with why (X95 part (e)).
DOSE_RESPONSE_GAP_FIELDS: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        ("cross_fitting", "repeats"): (
            "a median over repeated splits of each pair's CV-TMLE is not implemented"
        ),
        ("cross_fitting", "split_plan"): "the curve draws its own folds",
        # Unreachable through a built CrossFitting, which refuses every stratified split.
        ("cross_fitting", "stratify_by"): "the curve draws unstratified folds",
        ("inference", "n_bootstrap"): (
            "the curve reports influence-curve intervals and a multiplier band, and no bootstrap"
        ),
        ("inference", "bootstrap_resampling"): (
            "the curve reports influence-curve intervals and a multiplier band, and no bootstrap"
        ),
        ("inference", "bootstrap_interval"): (
            "the curve reports influence-curve intervals and a multiplier band, and no bootstrap"
        ),
        ("models", "screen_treatment"): (
            "the dose density reads every adjustment column, or the declared "
            "treatment_adjustment= subset"
        ),
        ("models", "min_retain"): (
            "the dose density reads every adjustment column, or the declared "
            "treatment_adjustment= subset"
        ),
    }
)

#: The fold-specific targeting fields, which no reviewed interval covers for a smoothed pair.
DOSE_RESPONSE_FOLD_FIELDS: frozenset[tuple[str, str]] = frozenset(
    {("cross_fitting", "targeting_scheme"), ("cross_fitting", "fold_evaluation")}
)

#: Why the dose-response curve refuses a fold-specific fluctuation or a fold-evaluated report.
DOSE_RESPONSE_FOLD_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "each declared pair is fluctuated once over every row's out-of-fold predictions, the "
    "pooled CV-TMLE of Zheng and van der Laan (2011); a fold-specific fluctuation or a "
    "fold-evaluated report of a smoothed pair has no reviewed interval.",
    alternative="Keep targeting_scheme='pooled' and fold_evaluation=False.",
)

#: Why each group's other fields do not apply to the dose-response curve.
_DOSE_RESPONSE_UNREAD_REASONS: dict[str, str] = {
    "models": (
        "the dose-response curve fits an outcome regression and a conditional dose density "
        "and reads nothing else of ModelSpec"
    ),
    "targeting": (
        "each declared pair takes one pooled one-dimensional fluctuation solved to its score, "
        "and no mechanism bound enters its clever covariate"
    ),
    "inference": (
        "the curve reports influence-curve intervals and a multiplier band on the identity "
        "scale, from unclustered rows"
    ),
}


def dose_response_estimator_kwargs(method: Any) -> dict[str, Any]:
    """Translate a :class:`TMLEMethod` for the kernel-smoothed dose-response curve.

    The curve reads the fields of :data:`DOSE_RESPONSE_FIELDS`.  Every other field must keep
    its default; a changed one is refused by name, before any learner, as an implementation
    gap (:data:`DOSE_RESPONSE_GAP_FIELDS`), an inference gap (a fold-specific fluctuation),
    or a field that does not apply.

    Parameters
    ----------
    method : TMLEMethod
        The method of a ``CausalStudy`` fit of a dose-response curve.

    Returns
    -------
    dict of str to Any
        Keyword arguments of :class:`~cleverly.estimators.DoseResponseTMLE`.

    Raises
    ------
    MethodConfigurationError
        When ``method`` is not a ``TMLEMethod`` named ``"tmle"``, or when a field the curve
        does not read differs from its default, or when ``simultaneous=False``.
    """
    if type(method) is not TMLEMethod or method.name != "tmle":
        raise MethodConfigurationError(
            "the dose-response curve is fitted by TMLEMethod alone; got "
            f"{type(method).__name__} named {getattr(method, 'name', None)!r}",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    default = TMLEMethod()
    for group in ("models", "cross_fitting", "targeting", "inference", "runtime"):
        value, baseline = getattr(method, group), getattr(default, group)
        for item in dataclass_fields(value):
            key = (group, item.name)
            if key in DOSE_RESPONSE_FIELDS or not _differs_from_default(
                getattr(value, item.name), getattr(baseline, item.name)
            ):
                continue
            label = f"{group}.{item.name}"
            if key in DOSE_RESPONSE_GAP_FIELDS:
                raise MethodConfigurationError(
                    f"the dose-response curve does not yet take {label}: "
                    f"{DOSE_RESPONSE_GAP_FIELDS[key]}.",
                    reason=RefusalReason.IMPLEMENTATION_GAP,
                    alternative="Fit with the default of this field.",
                    roadmap="X95",
                )
            if key in DOSE_RESPONSE_FOLD_FIELDS:
                raise MethodConfigurationError.from_refusal(DOSE_RESPONSE_FOLD_REFUSAL)
            if group not in _DOSE_RESPONSE_UNREAD_REASONS:  # pragma: no cover - a new field
                raise RuntimeError(f"{label} is not classified for the dose-response curve")
            raise MethodConfigurationError(
                f"{_DOSE_RESPONSE_UNREAD_REASONS[group]}; {label} does not apply. Remove it.",
                reason=RefusalReason.INVALID_DECLARATION,
            )
    inference = method.inference
    if inference.simultaneous is False:
        raise MethodConfigurationError(
            "the curve always reports its band over the declared pairs; simultaneous=False "
            "would not remove it.",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    models, cross = method.models, method.cross_fitting
    return {
        "outcome_learner": models.outcome_learner,
        "treatment_learner": models.treatment_learner,
        "density_bins": models.density_bins,
        "cross_fit": cross.enabled,
        "n_folds": cross.n_folds,
        "learner_folds": cross.learner_folds,
        "fluctuation": method.targeting.fluctuation,
        "q_bounds": method.targeting.q_bounds,
        "alpha": inference.alpha,
        "n_replicates": inference.n_multiplier,
        "multiplier_kind": inference.multiplier_kind,
        "band_reference": inference.band_reference,
        "random_state": method.runtime.random_state,
        "run_id": method.runtime.run_id,
        "n_jobs": method.runtime.n_jobs,
        "threads_per_fit": method.runtime.threads_per_fit,
        "max_memory_bytes": method.runtime.max_memory_bytes,
        **({"keep_learners": True} if method.runtime.keep_learners else {}),
    }


#: The method fields a mediation fit reads (plan X5 3.2).
MEDIATION_FIELDS: frozenset[tuple[str, str]] = frozenset(
    {
        ("models", "outcome_learner"),
        ("models", "treatment_learner"),
        ("models", "intermediate_learner"),
        ("models", "mediated_treatment_learner"),
        ("models", "mediated_intermediate_learner"),
        ("models", "pseudo_learner"),
        ("cross_fitting", "enabled"),
        ("cross_fitting", "n_folds"),
        ("cross_fitting", "learner_folds"),
        ("targeting", "g_bounds"),
        ("targeting", "q_bounds"),
        ("targeting", "submodel_alpha"),
        ("targeting", "tol"),
        ("inference", "alpha"),
        ("runtime", "random_state"),
        ("runtime", "threads_per_fit"),
        ("runtime", "run_id"),
    }
)

#: The well-posed settings a mediation fit does not take yet, with why (X5).
MEDIATION_GAP_FIELDS: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        ("targeting", "fluctuation"): (
            "each tilt is a logistic submodel on the [0, 1] scale, and no linear tilt is "
            "derived for the q and r ratios of the clever covariates"
        ),
        (
            "targeting",
            "algorithm",
        ): "each tilt is solved to its score, and no one-step form is built",
        ("targeting", "stopping"): "every tilt is solved under the relative score rule",
        ("targeting", "step_bound"): "every tilt takes the backtracking Newton step",
        ("targeting", "iterate"): "the static tilts run once each, in the order q, b, v",
        ("targeting", "max_iter"): (
            "the static tilts run once each, each Newton solve to its own cap, so no outer "
            "pass count is read"
        ),
        ("cross_fitting", "targeting_scheme"): (
            "each tilt is fitted once over every row's out-of-fold predictions"
        ),
        ("cross_fitting", "fold_evaluation"): "a fold-evaluated report is not built",
        ("cross_fitting", "repeats"): "a median over repeated splits is not built",
        ("cross_fitting", "split_plan"): "the fit draws its own folds, stratified by treatment",
        ("inference", "simultaneous"): (
            "the blocks and effects report pointwise intervals and no simultaneous band"
        ),
    }
)

#: Why each group's other fields do not apply to a mediation fit.
_MEDIATION_UNREAD_REASONS: dict[str, str] = {
    "models": (
        "a mediation fit reads the outcome, treatment, intermediate, mediated and pseudo "
        "learners and nothing else of ModelSpec"
    ),
    "targeting": (
        "a mediation fit bounds g, h and r at g_bounds and reads no other bound or weight"
    ),
    "inference": "a mediation fit reports influence-curve intervals from unclustered rows",
    "runtime": "a mediation fit runs serially with no memory guard",
    "cross_fitting": "a mediation fit draws treatment-stratified folds",
}


def mediation_estimator_kwargs(method: Any, *, incremental: bool = False) -> dict[str, Any]:
    """Translate a :class:`TMLEMethod` for a mediation fit.

    A mediation fit reads the fields of :data:`MEDIATION_FIELDS`.  Every other field must
    keep its default; a changed one is refused by name, before any learner.  An incremental
    fit also reads ``Targeting.max_iter``, the passes of its targeting loop, where the default
    20 resolves to 2,000.

    Parameters
    ----------
    method : TMLEMethod
        The method of a ``CausalStudy`` fit of a mediation estimand.
    incremental : bool
        Whether the estimand is :class:`~cleverly.IncrementalMediation`.

    Returns
    -------
    dict of str to Any
        Keyword arguments of :class:`~cleverly.estimators.MediationTMLE`, less the
        estimand's ``functional``, ``treated``, ``control`` and ``scale``.

    Raises
    ------
    MethodConfigurationError
        When ``method`` is not a ``TMLEMethod`` named ``"tmle"``, or a field a mediation
        fit does not read differs from its default.
    """
    if type(method) is not TMLEMethod or method.name != "tmle":
        raise MethodConfigurationError(
            "a mediation effect is fitted by TMLEMethod alone; got "
            f"{type(method).__name__} named {getattr(method, 'name', None)!r}",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    default = TMLEMethod()
    for group in ("models", "cross_fitting", "targeting", "inference", "runtime"):
        value, baseline = getattr(method, group), getattr(default, group)
        for item in dataclass_fields(value):
            key = (group, item.name)
            if incremental and key == ("targeting", "max_iter"):
                continue
            if key in MEDIATION_FIELDS or not _differs_from_default(
                getattr(value, item.name), getattr(baseline, item.name)
            ):
                continue
            label = f"{group}.{item.name}"
            if key == ("inference", "n_bootstrap"):
                raise MethodConfigurationError(
                    "a mediation fit reports influence-curve intervals; no bootstrap of the "
                    "three-tilt targeting step is built.",
                    reason=RefusalReason.INFERENCE_GAP,
                    alternative="Use the default n_bootstrap=0.",
                    roadmap="F2",
                )
            if key == ("runtime", "keep_learners"):
                refuse_keeping(LATER_RELEASE_REFUSAL.format(cls="MediationTMLE"))
            if key in MEDIATION_GAP_FIELDS:
                raise MethodConfigurationError(
                    f"a mediation fit does not yet take {label}: {MEDIATION_GAP_FIELDS[key]}.",
                    reason=RefusalReason.IMPLEMENTATION_GAP,
                    alternative="Fit with the default of this field.",
                    roadmap="X5",
                )
            raise MethodConfigurationError(
                f"{_MEDIATION_UNREAD_REASONS[group]}; {label} does not apply. Remove it.",
                reason=RefusalReason.INVALID_DECLARATION,
            )
    models, cross, targeting = method.models, method.cross_fitting, method.targeting
    return {
        "outcome_learner": models.outcome_learner,
        "treatment_learner": models.treatment_learner,
        "intermediate_learner": models.intermediate_learner,
        "mediated_treatment_learner": models.mediated_treatment_learner,
        "mediated_intermediate_learner": models.mediated_intermediate_learner,
        "pseudo_learner": models.pseudo_learner,
        "cross_fit": cross.enabled,
        "n_folds": cross.n_folds,
        "learner_folds": cross.learner_folds,
        "g_bounds": targeting.g_bounds,
        "submodel_alpha": targeting.submodel_alpha,
        "q_bounds": targeting.q_bounds,
        "tol": targeting.tol,
        "alpha": method.inference.alpha,
        "random_state": method.runtime.random_state,
        "run_id": method.runtime.run_id,
        "threads_per_fit": method.runtime.threads_per_fit,
        **({"max_iter": targeting.max_iter} if incremental else {}),
    }


@dataclass(frozen=True)
class SDRMethod(TMLEMethod):
    """Configure the sequentially doubly robust longitudinal estimator.

    The estimator of Díaz, Williams, Hoffman and Schenck (2023, Section 5.3), fitted by
    :class:`cleverly.longitudinal.SDR`.  It runs the sequential regression of a longitudinal
    fit and fits no fluctuation, so the fluctuation settings of :class:`Targeting` stay at
    their defaults.  ``g_bounds`` bounds each partial path probability.  A point-treatment
    functional refuses the method.

    Parameters
    ----------
    models : ModelSpec
        Nuisance learners.  ``pseudo_learner`` fits a real-valued target, and its default is
        a regression Super Learner with no clip.
    cross_fitting : CrossFitting
        Sample-splitting settings.  Above one fold, each fold fits every nuisance on its
        training rows.
    targeting : Targeting
        ``g_bounds`` and ``q_bounds``.  ``submodel_alpha``, ``max_iter``, ``tol``,
        ``stopping``, ``step_bound``, ``step_search`` and ``iterate`` are refused, because the
        estimator fits no fluctuation.
    inference : Inference
        Interval and resampling settings.  The bootstrap publishes a percentile or BCa
        interval (``bootstrap_interval``) and a sup-t band beside the fit's own interval.
        A cross-fitted bootstrap interval is experimental. Read the cautions on
        the bootstrap separately from those on the original estimate.
    runtime : Runtime
        Seed, run identifier, and parallelism.
    name : str
        Stable method name.

    See Also
    --------
    TMLEMethod : The targeted estimator of the same longitudinal parameters.
    cleverly.longitudinal.SDR : The engine this configuration is translated for.
    cleverly.LongitudinalTreatment : The design whose functionals take this method.

    Examples
    --------
    >>> from cleverly import CrossFitting, SDRMethod
    >>> method = SDRMethod(cross_fitting=CrossFitting(n_folds=5))
    >>> method.name, method.cross_fitting.n_folds
    ('sdr', 5)
    >>> "alpha" in method.estimator_kwargs(longitudinal=True)
    False
    """

    name: str = "sdr"

    def __post_init__(self) -> None:
        """Refuse the jackknife and the replicate refit, which SDR cannot linearize."""
        super().__post_init__()
        _refuse_jackknife(self, jackknife_learner_refusal(SDR_JACKKNIFE_CONSTRUCTION))
        _refuse_replicate_refit(
            self, jackknife_learner_refusal(SDR_JACKKNIFE_CONSTRUCTION, "refit")
        )

    def estimator_kwargs(self, *, longitudinal: bool = False) -> dict[str, Any]:
        """Translate this configuration for the longitudinal SDR engine.

        Parameters
        ----------
        longitudinal : bool
            Must be true, because the estimator is a longitudinal sequential regression.

        Returns
        -------
        dict of str to Any
            SDR engine keyword arguments.

        Raises
        ------
        MethodConfigurationError
            When ``longitudinal`` is false, or when a fluctuation setting differs from its
            default.
        """
        if not longitudinal:
            raise MethodConfigurationError.from_refusal(SDR_POINT_REFUSAL)
        defaults = Targeting()
        for field_name, engine_name in (
            ("submodel_alpha", "alpha"),
            ("max_iter", "max_iter"),
            ("tol", "tol"),
            ("stopping", "stopping"),
            ("step_bound", "step_bound"),
            ("step_search", "step_search"),
            ("iterate", "iterate"),
        ):
            if _differs_from_default(
                getattr(self.targeting, field_name), getattr(defaults, field_name)
            ):
                raise MethodConfigurationError.from_refusal(sdr_no_fluctuation_refusal(engine_name))
        _refuse_node_bounds(self, "the SDR estimator")
        _refuse_curve_settings(self, "SDR")
        _refuse_jackknife(self, jackknife_learner_refusal(SDR_JACKKNIFE_CONSTRUCTION))
        _refuse_replicate_refit(
            self, jackknife_learner_refusal(SDR_JACKKNIFE_CONSTRUCTION, "refit")
        )
        kwargs = super().estimator_kwargs(longitudinal=True)
        # The engine reads replicate_variance; the refusal above leaves only "linearized".
        del kwargs["cluster_variance"]
        for engine_name in (
            "alpha",
            "max_iter",
            "tol",
            "stopping",
            "step_bound",
            "step_search",
            "iterate",
            "survival_model",
            "targeting",
            "step_size",
            "isotonic",
            "node_bounds",
        ):
            del kwargs[engine_name]
        return kwargs


#: The engine each baseline method configures, as the curve-setting refusal names it.
_BASELINE_ENGINES = {
    "gcomp": "SequentialGComputation",
    "ipw": "SequentialIPW",
    "parametric_gformula": "ParametricGFormula",
}


@dataclass(frozen=True)
class _BaselineMethod(TMLEMethod):
    """The settings the two sequential baseline methods share.

    The baselines fit in sample, so ``cross_fitting`` defaults to ``enabled=False``.  They fit
    no fluctuation, so the fluctuation settings of :class:`Targeting` stay at their defaults.
    """

    #: Why this baseline refuses a point-treatment functional.
    _point_refusal: ClassVar[Refusal] = BASELINE_POINT_REFUSAL

    cross_fitting: CrossFitting = CrossFitting(enabled=False)

    def __post_init__(self) -> None:
        """Refuse the interval and memory settings the baselines do not read."""
        super().__post_init__()
        _refuse_baseline_inference(self)

    def estimator_kwargs(self, *, longitudinal: bool = False) -> dict[str, Any]:
        """Translate this configuration for a longitudinal baseline engine.

        Parameters
        ----------
        longitudinal : bool
            Must be true, because the baselines are longitudinal estimators.

        Returns
        -------
        dict of str to Any
            Engine keyword arguments.

        Raises
        ------
        MethodConfigurationError
            When ``longitudinal`` is false, when ``ratio_trim`` or ``hazard_pooling`` is set,
            when a fluctuation setting differs from its default, or when a survival-curve
            setting of the targeted fit is set.
        """
        if not longitudinal:
            raise MethodConfigurationError.from_refusal(self._point_refusal)
        if self.targeting.ratio_trim is not None:
            raise MethodConfigurationError.from_refusal(BASELINE_RATIO_TRIM_REFUSAL)
        if self.models.hazard_pooling != "node":
            raise MethodConfigurationError.from_refusal(BASELINE_HAZARD_POOLING_REFUSAL)
        defaults = Targeting()
        for field_name, engine_name in (
            ("submodel_alpha", "alpha"),
            ("max_iter", "max_iter"),
            ("tol", "tol"),
            ("stopping", "stopping"),
            ("step_bound", "step_bound"),
            ("step_search", "step_search"),
            ("iterate", "iterate"),
        ):
            if _differs_from_default(
                getattr(self.targeting, field_name), getattr(defaults, field_name)
            ):
                raise MethodConfigurationError.from_refusal(
                    baseline_no_fluctuation_refusal(engine_name, _BASELINE_ENGINES[self.name])
                )
        _refuse_node_bounds(self, _BASELINE_ENGINES[self.name])
        _refuse_curve_settings(self, _BASELINE_ENGINES[self.name])
        _refuse_baseline_inference(self)
        kwargs = super().estimator_kwargs(longitudinal=True)
        # Neither engine parameter exists on a baseline; the refusal above guarantees both are
        # at their defaults. ``variance`` and ``bootstrap_interval`` stay, so the engine's own
        # refusals back this one up.
        del kwargs["cluster_variance"], kwargs["replicate_variance"]
        for engine_name in (
            "alpha",
            "max_iter",
            "tol",
            "stopping",
            "step_bound",
            "step_search",
            "iterate",
            "survival_model",
            "targeting",
            "step_size",
            "isotonic",
            "node_bounds",
        ):
            del kwargs[engine_name]
        return kwargs


@dataclass(frozen=True)
class GComputationMethod(_BaselineMethod):
    """Configure sequential g-computation of a longitudinal regimen.

    The iterated conditional expectation of Bang and Robins (2005, Section 4), fitted by
    :class:`cleverly.longitudinal.SequentialGComputation`.  The method fits in sample, so
    ``cross_fitting`` defaults to ``CrossFitting(enabled=False)``, and above one fold the
    engine refuses.  It fits no fluctuation, so the fluctuation settings of
    :class:`Targeting` stay at their defaults.  Every learner left at ``None`` is a
    main-terms GLM.  A point-treatment functional, a working model over regimens, and an
    odds tilt with an estimated mechanism refuse the method.

    Parameters
    ----------
    models : ModelSpec
        Nuisance learners.  ``outcome_learner`` fits each backward regression.
    cross_fitting : CrossFitting
        Sample-splitting settings.  The default is in sample, and the engine refuses more
        than one fold.
    targeting : Targeting
        ``g_bounds`` and ``q_bounds``.  ``g_bounds`` moves the positivity diagnostics only.
        ``submodel_alpha``, ``max_iter``, ``tol``, ``stopping``, ``step_bound``,
        ``step_search`` and ``iterate`` are refused, because the estimator fits no
        fluctuation.
    inference : Inference
        Interval and resampling settings.
    runtime : Runtime
        Seed, run identifier, and parallelism.
    name : str
        Stable method name.

    See Also
    --------
    IPWMethod : The inverse-probability-weighted baseline.
    SDRMethod : The sequentially doubly robust estimator of the same parameters.
    cleverly.longitudinal.SequentialGComputation : The engine this configuration is translated for.
    cleverly.LongitudinalTreatment : The design whose functionals take this method.

    Examples
    --------
    >>> from cleverly import GComputationMethod
    >>> method = GComputationMethod()
    >>> method.name, method.cross_fitting.enabled
    ('gcomp', False)
    >>> kwargs = method.estimator_kwargs(longitudinal=True)
    >>> kwargs["n_folds"], "alpha" in kwargs
    (1, False)
    """

    name: str = "gcomp"


@dataclass(frozen=True)
class IPWMethod(_BaselineMethod):
    """Configure sequential inverse probability weighting of a longitudinal regimen.

    The estimator fitted by :class:`cleverly.longitudinal.SequentialIPW`.  It reads the
    treatment and censoring mechanisms only, and fits no outcome regression.  The method
    fits in sample, so ``cross_fitting`` defaults to ``CrossFitting(enabled=False)``.  It
    fits no fluctuation, so the fluctuation settings of :class:`Targeting` stay at their
    defaults.  A point-treatment functional, a working model over regimens, a modified
    treatment policy, and an odds tilt with an estimated mechanism refuse the method.

    Parameters
    ----------
    models : ModelSpec
        Nuisance learners.  ``treatment_learner`` and ``censoring_learner`` fit the
        mechanisms.  ``outcome_learner`` and ``pseudo_learner`` are refused.
    cross_fitting : CrossFitting
        Sample-splitting settings.  The default is in sample, and the engine refuses more
        than one fold.
    targeting : Targeting
        ``g_bounds`` and ``q_bounds``.  ``submodel_alpha``, ``max_iter``, ``tol``,
        ``stopping``, ``step_bound``, ``step_search`` and ``iterate`` are refused, because
        the estimator fits no fluctuation.
    inference : Inference
        Interval and resampling settings.
    runtime : Runtime
        Seed, run identifier, and parallelism.
    name : str
        Stable method name.
    normalization : {"hajek", "horvitz_thompson"}, default="hajek"
        ``"hajek"`` divides the weighted outcome sum by the weight sum.
        ``"horvitz_thompson"`` divides by ``n``.

    See Also
    --------
    GComputationMethod : The outcome-regression baseline.
    SDRMethod : The sequentially doubly robust estimator of the same parameters.
    cleverly.longitudinal.SequentialIPW : The engine this configuration is translated for.
    cleverly.LongitudinalTreatment : The design whose functionals take this method.

    Examples
    --------
    >>> from cleverly import IPWMethod
    >>> method = IPWMethod(normalization="horvitz_thompson")
    >>> method.name, method.cross_fitting.enabled
    ('ipw', False)
    >>> method.estimator_kwargs(longitudinal=True)["normalization"]
    'horvitz_thompson'
    """

    _point_refusal: ClassVar[Refusal] = IPW_POINT_REFUSAL

    name: str = "ipw"
    normalization: Literal["hajek", "horvitz_thompson"] = "hajek"

    def estimator_kwargs(self, *, longitudinal: bool = False) -> dict[str, Any]:
        """Translate this configuration for the longitudinal IPW engine.

        Parameters
        ----------
        longitudinal : bool
            Must be true, because the estimator is longitudinal.

        Returns
        -------
        dict of str to Any
            IPW engine keyword arguments, with ``normalization``.

        Raises
        ------
        MethodConfigurationError
            When ``longitudinal`` is false, or when a fluctuation setting differs from its
            default.
        """
        kwargs = super().estimator_kwargs(longitudinal=longitudinal)
        kwargs["normalization"] = self.normalization
        return kwargs


@dataclass(frozen=True)
class ParametricGFormulaMethod(_BaselineMethod):
    """Configure the parametric g-formula of a longitudinal regimen.

    Forward simulation of fitted covariate, outcome and hazard laws (Robins 1986; McGrath et
    al. 2020), fitted by :class:`cleverly.longitudinal.ParametricGFormula`.  The method fits in
    sample, so ``cross_fitting`` defaults to ``CrossFitting(enabled=False)``, and above one fold
    the engine refuses.  It fits no fluctuation, so the fluctuation settings of
    :class:`Targeting` stay at their defaults.  A point-treatment functional and a working model
    over regimens refuse the method.

    Parameters
    ----------
    models : ModelSpec
        Nuisance learners.  ``outcome_learner`` fits the outcome model, and
        ``treatment_learner`` fits the natural-treatment models.  ``pseudo_learner`` is refused.
    cross_fitting : CrossFitting
        Sample-splitting settings.  The default is in sample, and the engine refuses more
        than one fold.
    targeting : Targeting
        ``g_bounds`` and ``q_bounds``.  ``g_bounds`` moves the positivity diagnostics only.
    inference : Inference
        Interval and resampling settings.
    runtime : Runtime
        Seed, run identifier, and parallelism.
    name : str
        Stable method name.
    n_draws : int
        The simulated histories per unit behind the estimate.
    n_derivative_draws : int or None
        The simulated histories per unit behind the derivatives.  ``None`` takes the larger of
        ``n_draws`` and ten.
    covariate_types : mapping or None
        The type of each time-varying column at nodes ``2..T``.
    covariate_learner : estimator or None
        The template of every covariate model.  ``None`` is a main-terms GLM.
    hazard_learner : estimator or None
        The template of every hazard model of a survival outcome.  ``None`` is a GLM.

    See Also
    --------
    GComputationMethod : The iterated conditional expectation form of the same parameter.
    cleverly.longitudinal.ParametricGFormula : The engine this configuration is translated for.
    cleverly.LongitudinalTreatment : The design whose functionals take this method.

    Examples
    --------
    >>> from cleverly import ParametricGFormulaMethod
    >>> method = ParametricGFormulaMethod(n_draws=20)
    >>> method.name, method.cross_fitting.enabled
    ('parametric_gformula', False)
    >>> kwargs = method.estimator_kwargs(longitudinal=True)
    >>> kwargs["n_draws"], kwargs["n_folds"], "alpha" in kwargs
    (20, 1, False)
    """

    name: str = "parametric_gformula"
    n_draws: int = 10
    n_derivative_draws: int | None = None
    covariate_types: Any = None
    covariate_learner: Any = None
    hazard_learner: Any = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_learner(self.covariate_learner, "covariate_learner")
        _validate_learner(self.hazard_learner, "hazard_learner")

    def estimator_kwargs(self, *, longitudinal: bool = False) -> dict[str, Any]:
        """Translate this configuration for the longitudinal g-formula engine.

        Parameters
        ----------
        longitudinal : bool
            Must be true, because the estimator is longitudinal.

        Returns
        -------
        dict of str to Any
            Engine keyword arguments, with the simulation settings.

        Raises
        ------
        MethodConfigurationError
            When ``longitudinal`` is false, or when a fluctuation setting differs from its
            default.
        """
        kwargs = super().estimator_kwargs(longitudinal=longitudinal)
        kwargs.update(
            n_draws=self.n_draws,
            n_derivative_draws=self.n_derivative_draws,
            covariate_types=self.covariate_types,
            covariate_learner=self.covariate_learner,
            hazard_learner=self.hazard_learner,
        )
        return kwargs


@dataclass(frozen=True)
class IPSIMethod(TMLEMethod):
    """Configure Kennedy's estimator of incremental propensity-score interventions.

    The estimator of Kennedy (2019, Algorithm 1), with the dropout weights of Kim, Kennedy
    and Naimi (2021), fitted by :class:`cleverly.longitudinal.IPSI`.  It averages the
    influence function at the fitted nuisances and fits no fluctuation, so the fluctuation
    settings of :class:`Targeting` stay at their defaults.  ``g_bounds`` bounds the
    cumulative censoring factor.  The tilt factor is never bounded.  A point-treatment
    functional refuses the method.

    Parameters
    ----------
    models : ModelSpec
        Nuisance learners.  ``pseudo_learner`` fits a real-valued target, and its default is
        a regression Super Learner with no clip.
    cross_fitting : CrossFitting
        Sample-splitting settings.  Above one fold, each fold fits every nuisance on its
        training rows.
    targeting : Targeting
        ``g_bounds`` and ``q_bounds``.  ``submodel_alpha``, ``max_iter``, ``tol``,
        ``stopping``, ``step_bound``, ``step_search`` and ``iterate`` are refused, because the
        estimator fits no fluctuation.
    inference : Inference
        Interval and resampling settings.  The bootstrap publishes a percentile or BCa
        interval (``bootstrap_interval``) and a sup-t band beside the fit's own interval.
        A cross-fitted bootstrap interval is experimental. Read the cautions on
        the bootstrap separately from those on the original estimate.
    runtime : Runtime
        Seed, run identifier, and parallelism.
    name : str
        Stable method name.

    See Also
    --------
    SDRMethod : The sequential regression of static, dynamic and known-policy plans.
    cleverly.longitudinal.IPSI : The engine this configuration is translated for.
    cleverly.IncrementalEffect : The functional that takes this method.

    Examples
    --------
    >>> from cleverly import CrossFitting, IPSIMethod
    >>> method = IPSIMethod(cross_fitting=CrossFitting(n_folds=5))
    >>> method.name, method.cross_fitting.n_folds
    ('ipsi', 5)
    >>> "alpha" in method.estimator_kwargs(longitudinal=True)
    False
    """

    _ratio_refusal: ClassVar[Refusal | None] = Refusal(
        RefusalReason.INVALID_DECLARATION,
        "ratio='classifier' sets how a modified treatment policy's density ratio is "
        "estimated, and IPSI estimates none: an odds tilt's ratio is a closed form in the "
        "fitted propensity of a binary node.",
        alternative="Drop ratio=, or fit the policy with TMLEMethod or SDRMethod.",
    )
    _density_bins_refusal: ClassVar[Refusal | None] = Refusal(
        RefusalReason.INVALID_DECLARATION,
        "density_bins= sets the bins of a continuous node's conditional density, and IPSI "
        "fits no density: it tilts the odds of a binary node.",
        alternative="Drop density_bins=, or fit the continuous node with TMLEMethod or SDRMethod.",
    )

    name: str = "ipsi"

    def __post_init__(self) -> None:
        """Refuse the cluster jackknife and the policy-weighted variance, which IPSI lacks."""
        super().__post_init__()
        _refuse_ipsi_variance(self)

    def estimator_kwargs(self, *, longitudinal: bool = False) -> dict[str, Any]:
        """Translate this configuration for the longitudinal IPSI engine.

        Parameters
        ----------
        longitudinal : bool
            Must be true, because the estimator fits a longitudinal panel.

        Returns
        -------
        dict of str to Any
            IPSI engine keyword arguments.

        Raises
        ------
        MethodConfigurationError
            When ``longitudinal`` is false, when a fluctuation setting differs from its
            default, or when ``ratio_trim`` is set.
        """
        if not longitudinal:
            raise MethodConfigurationError.from_refusal(IPSI_POINT_REFUSAL)
        defaults = Targeting()
        for field_name in (
            "submodel_alpha",
            "max_iter",
            "tol",
            "stopping",
            "step_bound",
            "step_search",
            "iterate",
        ):
            if _differs_from_default(
                getattr(self.targeting, field_name), getattr(defaults, field_name)
            ):
                raise MethodConfigurationError.from_refusal(IPSI_NO_FLUCTUATION)
        if self.targeting.ratio_trim is not None:
            raise MethodConfigurationError.from_refusal(IPSI_RATIO_TRIM_REFUSAL)
        _refuse_node_bounds(self, "IPSI")
        _refuse_curve_settings(self, "IPSI")
        _refuse_ipsi_variance(self)
        kwargs = super().estimator_kwargs(longitudinal=True)
        # IPSI names variance= itself and refuses "policy_weighted" there too, so the
        # resolved "influence_curve" passes through as a backstop. The engine reads
        # replicate_variance, and refuses the refit itself.
        del kwargs["cluster_variance"]
        for engine_name in (
            "alpha",
            "max_iter",
            "tol",
            "stopping",
            "step_bound",
            "step_search",
            "iterate",
            "survival_model",
            "targeting",
            "step_size",
            "isotonic",
            "node_bounds",
        ):
            del kwargs[engine_name]
        return kwargs


@dataclass(frozen=True)
class RieszTargeting:
    """Configure the stage-wise fluctuation of the Riesz-representer TMLE.

    Parameters
    ----------
    submodel : {"covariate", "weighted"}, default="covariate"
        ``"covariate"`` regresses each stage's residual on its representer, the submodel of
        Balkus, Testa and Hejazi (2026, Algorithm 1). ``"weighted"`` keeps the representer's
        sign as the regressor and moves its magnitude into the loss weight, which solves the
        same score equation and is the shipped LTMLE update.
    kind : {"logistic", "linear"}, default="logistic"
        The fluctuation's link on the outcome's bounded scale.
    submodel_alpha : float or "auto", default="auto"
        The bound on the logistic submodel's predictions, as on :class:`Targeting`.
        ``"auto"`` resolves one interval per stage group from its own outcome.
    max_iter : int, default=20
        The most Newton steps of each stage group's solve.
    tol : float, default=1e-10
        The solver's tolerance on the score.
    q_bounds : tuple of float or None, default=None
        The known support of the outcome, which the fluctuation's ``[0, 1]`` scale is mapped
        from. ``None`` takes the observed range, which a cross-fitted fit of an unbounded
        outcome refuses, as the shipped engines do.

    See Also
    --------
    RieszTMLEMethod : The method this configures.
    Targeting : The fluctuation settings of the shipped TMLE engines.

    Examples
    --------
    >>> from cleverly import RieszTargeting
    >>> RieszTargeting(submodel="weighted").submodel
    'weighted'
    """

    submodel: Literal["covariate", "weighted"] = "covariate"
    kind: Literal["logistic", "linear"] = "logistic"
    submodel_alpha: float | str = "auto"
    max_iter: int = 20
    tol: float = 1e-10
    q_bounds: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.submodel not in ("covariate", "weighted"):
            raise MethodConfigurationError(
                f"submodel must be 'covariate' or 'weighted'; got {self.submodel!r}"
            )
        if self.kind not in ("logistic", "linear"):
            raise MethodConfigurationError(
                f"fluctuation kind must be 'logistic' or 'linear'; got {self.kind!r}"
            )
        if self.submodel_alpha != "auto" and not 0.5 < float(self.submodel_alpha) < 1.0:
            raise MethodConfigurationError(
                f"submodel_alpha must be 'auto' or lie inside (0.5, 1); got {self.submodel_alpha!r}"
            )
        if (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, int)
            or self.max_iter < 1
        ):
            raise MethodConfigurationError(
                f"max_iter must be a positive integer; got {self.max_iter!r}"
            )
        if not (np.isfinite(self.tol) and self.tol > 0):
            raise MethodConfigurationError(f"tol must be a positive number; got {self.tol!r}")


#: The flat shortcuts :meth:`RieszTMLEMethod.with_overrides` routes into
#: :class:`RieszTargeting`, by keyword. The other groups route as :data:`SHORTCUTS` does.
RIESZ_TARGETING_SHORTCUTS: Mapping[str, str] = MappingProxyType(
    {
        "submodel": "submodel",
        "fluctuation": "kind",
        "submodel_alpha": "submodel_alpha",
        "max_iter": "max_iter",
        "tol": "tol",
        "q_bounds": "q_bounds",
    }
)


def _shipped_fluctuation_refusal(name: str) -> Refusal:
    """The refusal of a shipped-TMLE fluctuation keyword passed to the Riesz method."""
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"{name}= configures the fluctuation of the shipped TMLE engines (Targeting), which the "
        "Riesz engine replaces by one fluctuation per stage group, so the setting would be "
        "ignored.",
        alternative=(
            "Remove it. RieszTargeting holds the Riesz fluctuation: submodel=, fluctuation=, "
            "submodel_alpha=, max_iter=, tol= and q_bounds=."
        ),
    )


def _unread_settings_refusal(names: list[str]) -> Refusal:
    """The refusal of settings no step of the Riesz engine reads."""
    shown = ", ".join(f"{name}=" for name in names)
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"{shown} configure a step of the shipped engines that the Riesz engine does not run, "
        "so the setting would be ignored.",
        alternative=(
            "Remove them. RieszTMLEMethod reads the outcome, pseudo-outcome, treatment, "
            "missingness and censoring learners, the policy ratio route, the cross-fitting "
            "plan, RieszTargeting, the influence-curve interval and band settings, and the "
            "runtime."
        ),
    )


#: The fields of the shared groups that no step of the Riesz engine reads, by group. Each one
#: is refused at construction when it differs from its default, rather than ignored.
_RIESZ_UNREAD: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "models": (
            "intermediate_learner",
            "competing_learner",
            "screen_treatment",
            "min_retain",
            "hazard_pooling",
            "outcome_by_arm",
            "survival_model",
            "hazard_library",
            "censoring_library",
        ),
        "inference": ("variance", "cluster_variance", "calibrate_propensity"),
    }
)

#: The bootstrap settings of :class:`Inference`, each refused under R-O1.
_RIESZ_BOOTSTRAP: tuple[str, ...] = ("n_bootstrap", "bootstrap_resampling", "bootstrap_interval")

#: The mechanism settings a representer that fits no mechanism refuses under R-D3.
_RIESZ_MECHANISM: tuple[str, ...] = (
    "treatment_learner",
    "missingness_learner",
    "censoring_learner",
    "density_bins",
    "ratio",
)


@dataclass(frozen=True)
class RieszTMLEMethod:
    """Normalized configuration for the Riesz-representer TMLE, ``method="riesz_tmle"``.

    The engine targets each stage of a nested linear functional with a Riesz representer
    that is learned without a treatment model by default (:class:`~cleverly.riesz.DirectRiesz`),
    built from the fitted mechanisms (:class:`~cleverly.riesz.AnalyticRepresenter`), or
    supplied (:class:`~cleverly.riesz.ProvidedRepresenter`). It is a separate class from
    :class:`TMLEMethod` because most of that class's fluctuation options have no meaning
    here. A setting the engine would ignore is refused at construction.

    Parameters
    ----------
    models : ModelSpec
        The regression learners, and for the analytic representer the mechanism learners.
    cross_fitting : CrossFitting
        One fold plan shared by the regressions and the representers.
    targeting : RieszTargeting
        The stage-wise fluctuation.
    inference : Inference
        The influence-curve interval and the simultaneous band.
    runtime : Runtime
        Seed, run identifier, parallelism, and the memory budget (``max_memory_bytes``) the
        memory guard checks before any learner.
    representer : AnalyticRepresenter, DirectRiesz or ProvidedRepresenter
        Where each stage's representer comes from.
    name : str
        Stable method name.

    Raises
    ------
    MethodConfigurationError
        When ``targeting`` is not a :class:`RieszTargeting`, a setting has no Riesz
        implementation (a bootstrap, fold evaluation or fold
        targeting, independent representer folds), a direct fit turns cross-fitting off, a
        representer that fits no mechanism is given a mechanism setting, or a setting would
        be ignored.

    See Also
    --------
    TMLEMethod : The analytic TMLE whose clever covariate the analytic representer reproduces.
    RieszTargeting : The fluctuation settings of this method.
    cleverly.IdentifiedEffect.available_methods : Which questions the method fits.

    Examples
    --------
    >>> from cleverly import RieszTMLEMethod
    >>> from cleverly.riesz import AnalyticRepresenter
    >>> RieszTMLEMethod().representer.kind
    'direct'
    >>> RieszTMLEMethod().with_overrides(representer=AnalyticRepresenter(), n_folds=5).name
    'riesz_tmle'
    """

    models: ModelSpec = ModelSpec()
    cross_fitting: CrossFitting = CrossFitting()
    targeting: RieszTargeting = RieszTargeting()
    inference: Inference = Inference()
    runtime: Runtime = Runtime()
    representer: Representer = field(default_factory=DirectRiesz)
    name: str = "riesz_tmle"

    def __post_init__(self) -> None:
        """Refuse, in order, each setting the Riesz engine has no implementation for."""
        if not isinstance(
            self.representer, (AnalyticRepresenter, DirectRiesz, ProvidedRepresenter)
        ):
            raise MethodConfigurationError(
                "representer must be AnalyticRepresenter(), DirectRiesz() or a "
                f"ProvidedRepresenter; got {self.representer!r}"
            )
        if not isinstance(self.targeting, RieszTargeting):
            raise MethodConfigurationError(
                f"targeting must be a RieszTargeting instance, got {type(self.targeting).__name__}"
            )
        defaults = {
            "models": ModelSpec(),
            "cross_fitting": CrossFitting(),
            "inference": Inference(),
            "runtime": Runtime(),
        }

        def changed(group: str, names: tuple[str, ...]) -> list[str]:
            return [
                name
                for name in names
                if _differs_from_default(
                    getattr(getattr(self, group), name), getattr(defaults[group], name)
                )
            ]

        if changed("inference", _RIESZ_BOOTSTRAP):
            raise MethodConfigurationError.from_refusal(R_O1)
        cross = self.cross_fitting
        if cross.fold_evaluation or cross.targeting_scheme != "pooled":
            raise MethodConfigurationError.from_refusal(R_O2)
        if isinstance(self.representer, ProvidedRepresenter) and (
            cross.split_plan is None
            or cross.split_plan.assignments != self.representer.folds.assignments
        ):
            raise MethodConfigurationError.from_refusal(R_O3)
        if isinstance(self.representer, DirectRiesz) and not cross.enabled:
            raise MethodConfigurationError.from_refusal(R_D1)
        if not isinstance(self.representer, AnalyticRepresenter) and changed(
            "models", _RIESZ_MECHANISM
        ):
            raise MethodConfigurationError.from_refusal(
                mechanism_learner_refusal(self.representer.kind)
            )
        unread = [name for group, names in _RIESZ_UNREAD.items() for name in changed(group, names)]
        if unread:
            raise MethodConfigurationError.from_refusal(_unread_settings_refusal(unread))

    def with_overrides(self, **overrides: Any) -> RieszTMLEMethod:
        """Return a copy with flat shortcuts normalized by concern.

        Parameters
        ----------
        **overrides : Any
            ``representer=``, the keywords of :data:`RIESZ_TARGETING_SHORTCUTS`, and the
            model, cross-fitting, inference and runtime keywords of :data:`SHORTCUTS`.

        Returns
        -------
        RieszTMLEMethod
            New immutable configuration.

        Raises
        ------
        MethodConfigurationError
            For a keyword of the shipped fluctuation, an engine-only setting, or an unknown
            keyword, and for every refusal of construction.
        """
        groups = {group: fields for group, fields in SHORTCUTS.items() if group != "targeting"} | {
            "targeting": dict(RIESZ_TARGETING_SHORTCUTS)
        }
        known = {name for fields in groups.values() for name in fields} | {"representer"}
        for name in sorted(set(overrides) - known):
            if name in SHORTCUTS["targeting"]:
                raise MethodConfigurationError.from_refusal(_shipped_fluctuation_refusal(name))
            if name in ENGINE_ONLY:
                raise MethodConfigurationError.from_refusal(ENGINE_ONLY[name])
            raise MethodConfigurationError(
                f"unsupported riesz_tmle option {name!r}.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative=(
                    "cleverly.methods.SHORTCUTS and RIESZ_TARGETING_SHORTCUTS list the method "
                    "keywords; representer= sets the representer."
                ),
            )
        changes: dict[str, Any] = {}
        for group_name, fields in groups.items():
            group_changes = {
                attribute: overrides[shortcut]
                for shortcut, attribute in fields.items()
                if shortcut in overrides
            }
            if group_changes:
                changes[group_name] = replace(getattr(self, group_name), **group_changes)
        if "representer" in overrides:
            changes["representer"] = overrides["representer"]
        return replace(self, **changes) if changes else self

    def estimator_kwargs(self, *, longitudinal: bool = False) -> dict[str, Any]:
        """Translate the configuration into the Riesz engine's request.

        Parameters
        ----------
        longitudinal : bool
            Whether the request is for a regimen functional, whose stage regressions read
            the pseudo-outcome and censoring learners instead of the missingness learner.

        Returns
        -------
        dict of str to Any
            The engine's keyword arguments.
        """
        models, cross, inference, runtime = (
            self.models,
            self.cross_fitting,
            self.inference,
            self.runtime,
        )
        kwargs: dict[str, Any] = {
            "representer": self.representer,
            "submodel": self.targeting.submodel,
            "fluctuation": self.targeting.kind,
            "alpha": self.targeting.submodel_alpha,
            "max_iter": self.targeting.max_iter,
            "tol": self.targeting.tol,
            "q_bounds": self.targeting.q_bounds,
            "outcome_learner": models.outcome_learner,
            "treatment_learner": models.treatment_learner,
            "ratio": models.ratio,
            "density_bins": models.density_bins,
            "cross_fit": cross.enabled,
            "n_folds": cross.n_folds,
            "learner_folds": cross.learner_folds,
            "repeats": cross.repeats,
            "stratify_folds": cross.stratify_by,
            "split_plan": cross.split_plan,
            "alpha_sig": inference.alpha,
            "simultaneous": True if inference.simultaneous is None else inference.simultaneous,
            "n_multiplier": inference.n_multiplier,
            "multiplier_kind": inference.multiplier_kind,
            "band_scale": inference.band_scale,
            "band_reference": inference.band_reference,
            "random_state": runtime.random_state,
            "run_id": runtime.run_id,
            "n_jobs": runtime.n_jobs,
            "threads_per_fit": runtime.threads_per_fit,
            "max_memory_bytes": runtime.max_memory_bytes,
        }
        if inference.simultaneous is None and cross.repeats > 1:
            # The same reading as the point route: an unset value on a repeated fit asks
            # for a band only where the engine defines one (X150-F3).
            kwargs["simultaneous"] = None
        if runtime.keep_learners:
            # Forwarded so the engine refuses it with its own record (``RieszTMLE``).
            kwargs["keep_learners"] = True
        if longitudinal:
            if models.missingness_learner is not None:
                raise MethodConfigurationError(
                    "missingness_learner= fits the observation model of a point-treatment "
                    "outcome, and a regimen functional reads censoring_learner= instead. Remove "
                    "it, or use a PointTreatment design"
                )
            point_only = [
                name
                for name, value in (
                    ("split_plan", cross.split_plan is not None),
                    ("stratify_folds", cross.stratify_by != "none"),
                )
                if value
            ]
            if point_only:
                raise MethodConfigurationError(
                    f"{point_only} set the folds of a point-treatment fit; the longitudinal "
                    "engine draws its own folds of units, as LTMLE does. Remove them, or use a "
                    "PointTreatment design"
                )
            for name in ("cross_fit", "split_plan", "stratify_folds"):
                kwargs.pop(name)
            kwargs["pseudo_learner"] = models.pseudo_learner
            kwargs["censoring_learner"] = models.censoring_learner
            return kwargs
        over_time = [
            name
            for name in ("pseudo_learner", "censoring_learner")
            if getattr(models, name) is not None
        ]
        if over_time:
            raise MethodConfigurationError.from_refusal(_point_over_time_learners(over_time))
        kwargs["missingness_learner"] = models.missingness_learner
        return kwargs
