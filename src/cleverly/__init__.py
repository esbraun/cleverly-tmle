"""cleverly: targeted maximum likelihood estimation for Python.

Quickstart
----------
>>> from cleverly import ATE, CausalStudy, PointTreatment
>>> from cleverly.datasets import make_nonlinear_ate
>>> from sklearn.linear_model import LinearRegression, LogisticRegression
>>> frame, _ = make_nonlinear_ate(n=200, seed=0)
>>> study = CausalStudy(
...     frame,
...     design=PointTreatment(
...         outcome="Y",
...         treatment="A",
...         adjustment=["W1", "W2", "W3", "W4"],
...     ),
... )
>>> result = study.identify(ATE()).estimate(
...     outcome_learner=LinearRegression(),
...     treatment_learner=LogisticRegression(max_iter=1000),
...     cross_fit=False,
...     random_state=0,
... )
>>> sorted(result.estimates)
['ate']

The estimator takes pandas or polars dataframes interchangeably and returns results
in whichever backend it was given. Every result carries the fitted artifacts used by
its cache-only validation and diagnostic operations. Other assessments declare when
they retarget or refit.
"""

from __future__ import annotations

from ._planned_fits import PlannedFits
from ._version import __version__
from .assessment import (
    AssessmentCapability,
    AssessmentReport,
    AssessmentStatus,
    DiagnosticReport,
    Replayability,
    TruncationCurve,
    ValidationReport,
)
from .data import ReplicateDesign
from .estimators._working_basis import WorkingBasis
from .estimators.atmle_result import AdaptiveTMLEResult
from .estimators.serialize import load
from .estimators.two_phase import CaseControl
from .exceptions import (
    CapabilityError,
    CleverlyError,
    ConvergenceWarning,
    DataError,
    InSampleLearnerWarning,
    MethodConfigurationError,
    MonteCarloWarning,
    NotFittedError,
    ParameterSpaceWarning,
    PositivityWarning,
    SparseInfluenceWarning,
    TuningEdgeWarning,
    UngroupedResamplingWarning,
    VersionMismatchWarning,
    WeightingWarning,
)
from .exposure_ranking import (
    ExposureRankingEntry,
    ExposureRankingFacts,
    ExposureRankingResult,
    rank_exposures,
    rank_exposures_plan,
)
from .inference import ParameterEstimate
from .learners import SplitPlan, SuperLearner
from .longitudinal import Repeated
from .methods import (
    AdaptiveIPTWMethod,
    AdaptiveTMLEMethod,
    CollaborativeTMLEMethod,
    CrossFitting,
    DRTMLEMethod,
    EPMethod,
    EstimationMethod,
    GComputationMethod,
    Inference,
    IPSIMethod,
    IPWMethod,
    MethodAvailabilities,
    MethodAvailability,
    ModelSpec,
    ParametricGFormulaMethod,
    RieszTargeting,
    RieszTMLEMethod,
    Runtime,
    SDRMethod,
    Targeting,
    TMLEMethod,
)
from .protocol import StudyProtocol
from .provenance import Provenance
from .study import (
    ATC,
    ATE,
    ATT,
    BackdoorMeanContrast,
    CausalResult,
    CausalStudy,
    ConditionalContrast,
    ControlledDirectEffect,
    CounterfactualMean,
    DoseResponseCurve,
    Estimand,
    ExplicitAdjustmentProvider,
    IdentificationProvider,
    IdentifiedEffect,
    IncrementalEffect,
    IncrementalMean,
    IncrementalMediation,
    InterventionalMediation,
    LearnedRuleContrast,
    LearnedRuleValue,
    LongitudinalTreatment,
    LongPanel,
    MediatedTreatment,
    ModifiedTreatmentPolicy,
    ModifiedTreatmentPolicyEffect,
    MSMProjection,
    NaturalCourseMean,
    NaturalMediation,
    OddsRatio,
    OptimalRuleContrast,
    OptimalRuleValue,
    ParameterKey,
    PointTreatment,
    PopulationAttributableFraction,
    PopulationAttributableRisk,
    RegimeContrast,
    RegimeMean,
    RiskRatio,
    TimeToEvent,
    TrialATE,
    TrialWithExternalData,
)

__all__ = [
    "ATC",
    "ATE",
    "ATT",
    "AdaptiveIPTWMethod",
    "AdaptiveTMLEMethod",
    "AdaptiveTMLEResult",
    "AssessmentCapability",
    "AssessmentReport",
    "AssessmentStatus",
    "BackdoorMeanContrast",
    "CapabilityError",
    "CaseControl",
    "CausalResult",
    "CausalStudy",
    "CleverlyError",
    "CollaborativeTMLEMethod",
    "ConditionalContrast",
    "ControlledDirectEffect",
    "ConvergenceWarning",
    "CounterfactualMean",
    "CrossFitting",
    "DRTMLEMethod",
    "DataError",
    "DiagnosticReport",
    "DoseResponseCurve",
    "EPMethod",
    "Estimand",
    "EstimationMethod",
    "ExplicitAdjustmentProvider",
    "ExposureRankingEntry",
    "ExposureRankingFacts",
    "ExposureRankingResult",
    "GComputationMethod",
    "IPSIMethod",
    "IPWMethod",
    "IdentificationProvider",
    "IdentifiedEffect",
    "InSampleLearnerWarning",
    "IncrementalEffect",
    "IncrementalMean",
    "IncrementalMediation",
    "Inference",
    "InterventionalMediation",
    "LearnedRuleContrast",
    "LearnedRuleValue",
    "LongPanel",
    "LongitudinalTreatment",
    "MSMProjection",
    "MediatedTreatment",
    "MethodAvailabilities",
    "MethodAvailability",
    "MethodConfigurationError",
    "ModelSpec",
    "ModifiedTreatmentPolicy",
    "ModifiedTreatmentPolicyEffect",
    "MonteCarloWarning",
    "NaturalCourseMean",
    "NaturalMediation",
    "NotFittedError",
    "OddsRatio",
    "OptimalRuleContrast",
    "OptimalRuleValue",
    "ParameterEstimate",
    "ParameterKey",
    "ParameterSpaceWarning",
    "ParametricGFormulaMethod",
    "PlannedFits",
    "PointTreatment",
    "PopulationAttributableFraction",
    "PopulationAttributableRisk",
    "PositivityWarning",
    "Provenance",
    "RegimeContrast",
    "RegimeMean",
    "Repeated",
    "Replayability",
    "ReplicateDesign",
    "RieszTMLEMethod",
    "RieszTargeting",
    "RiskRatio",
    "Runtime",
    "SDRMethod",
    "SparseInfluenceWarning",
    "SplitPlan",
    "StudyProtocol",
    "SuperLearner",
    "TMLEMethod",
    "Targeting",
    "TimeToEvent",
    "TrialATE",
    "TrialWithExternalData",
    "TruncationCurve",
    "TuningEdgeWarning",
    "UngroupedResamplingWarning",
    "ValidationReport",
    "VersionMismatchWarning",
    "WeightingWarning",
    "WorkingBasis",
    "__version__",
    "load",
    "rank_exposures",
    "rank_exposures_plan",
]
