"""Validation: score diagnostics, nuisance quality, refutation and simulation studies."""

from __future__ import annotations

from ._learner_assessment import LearnerAssessment, LearnerCheck
from ._planned_refits import PlannedRefits, PlannedRefitTest, planned_refits
from ._reassignment import FrozenReassignment, PropensitySelection, ReassignmentLaw
from ._refute_checkpoint import RefutationCheckpoint, RefutationProgress
from ._sampled_refute import RefutationSample
from ._weight_calibration import (
    InverseWeightCalibration,
    InverseWeightTest,
    WeightGroup,
    inverse_weight_calibration,
)
from .drtmle import (
    IDENTITY_TOLERANCE,
    MARGIN_ACTIVE,
    CorrectionCheck,
    CorrectionRow,
    correction_check,
)
from .nuisance import (
    NuisanceDiagnostics,
    NuisanceModelReport,
    RepeatSpreadRow,
    nuisance_diagnostics,
)
from .outcome_processes import (
    BernoulliAdjustmentOutcome,
    BoundedAdjustmentOutcome,
    LogisticHazardOutcome,
    MultinomialHazardOutcome,
)
from .refute import (
    DEFAULT_OUTCOME_REPLICATES,
    DEFAULT_TESTS,
    BandReading,
    BootstrapMeasurementError,
    EmpiricalInclusionRule,
    EmpiricalRefitRecord,
    EquivalenceBands,
    GaussianAdjustmentOutcome,
    GaussianIndependentOutcome,
    GaussianNoise,
    RefutationResult,
    RefutationTest,
    RelativeGaussianNoise,
    refute,
)
from .score import DEFAULT_TOLERANCE, ScoreCheck, ScoreCheckRow, score_check
from .simulation import (
    CoverageStudy,
    DirectoryCheckpoint,
    EstimandSummary,
    ReplicationCheckpoint,
    ReplicationFailure,
    ReplicationRecord,
    StudyResult,
    summarize_replications,
)

__all__ = [
    "DEFAULT_OUTCOME_REPLICATES",
    "DEFAULT_TESTS",
    "DEFAULT_TOLERANCE",
    "IDENTITY_TOLERANCE",
    "MARGIN_ACTIVE",
    "BandReading",
    "BernoulliAdjustmentOutcome",
    "BootstrapMeasurementError",
    "BoundedAdjustmentOutcome",
    "CorrectionCheck",
    "CorrectionRow",
    "CoverageStudy",
    "DirectoryCheckpoint",
    "EmpiricalInclusionRule",
    "EmpiricalRefitRecord",
    "EquivalenceBands",
    "EstimandSummary",
    "FrozenReassignment",
    "GaussianAdjustmentOutcome",
    "GaussianIndependentOutcome",
    "GaussianNoise",
    "InverseWeightCalibration",
    "InverseWeightTest",
    "LearnerAssessment",
    "LearnerCheck",
    "LogisticHazardOutcome",
    "MultinomialHazardOutcome",
    "NuisanceDiagnostics",
    "NuisanceModelReport",
    "PlannedRefitTest",
    "PlannedRefits",
    "PropensitySelection",
    "ReassignmentLaw",
    "RefutationCheckpoint",
    "RefutationProgress",
    "RefutationResult",
    "RefutationSample",
    "RefutationTest",
    "RelativeGaussianNoise",
    "RepeatSpreadRow",
    "ReplicationCheckpoint",
    "ReplicationFailure",
    "ReplicationRecord",
    "ScoreCheck",
    "ScoreCheckRow",
    "StudyResult",
    "WeightGroup",
    "correction_check",
    "inverse_weight_calibration",
    "nuisance_diagnostics",
    "planned_refits",
    "refute",
    "score_check",
    "summarize_replications",
]
