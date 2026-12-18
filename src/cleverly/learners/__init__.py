"""Nuisance-model machinery: cross-fitting, screening and the Super Learner."""

from __future__ import annotations

from ._fitting import (
    accepts_groups,
    fit_learner,
    infer_task,
    predict_mean,
    supports_sample_weight,
)
from ._threads import (
    get_thread_limit,
    refresh_thread_pools,
    set_thread_limit,
    thread_limit,
)
from .crossfit import (
    CrossFitPlan,
    FoldOrigin,
    Folds,
    SplitPlan,
    check_integrity,
    make_folds,
    random_partition,
    refuse_scheme,
    resolve_n_folds,
)
from .density import (
    ConditionalDensity,
    DensityDiagnostics,
    DoseCluster,
    bin_edges,
    fit_conditional_density,
    isolated_dose_clusters,
)
from .glm import GLM
from .library import default_library
from .parametric import ParametricFitDiagnostics, ParametricMechanism, ParametricOutcome
from .pooled_hazard import PooledHazardLogistic
from .screeners import screen_by_outcome
from .super_learner import SuperLearner, SuperLearnerDiagnostics

__all__ = [
    "GLM",
    "ConditionalDensity",
    "CrossFitPlan",
    "DensityDiagnostics",
    "DoseCluster",
    "FoldOrigin",
    "Folds",
    "ParametricFitDiagnostics",
    "ParametricMechanism",
    "ParametricOutcome",
    "PooledHazardLogistic",
    "SplitPlan",
    "SuperLearner",
    "SuperLearnerDiagnostics",
    "accepts_groups",
    "bin_edges",
    "check_integrity",
    "default_library",
    "fit_conditional_density",
    "fit_learner",
    "get_thread_limit",
    "infer_task",
    "isolated_dose_clusters",
    "make_folds",
    "predict_mean",
    "random_partition",
    "refresh_thread_pools",
    "refuse_scheme",
    "resolve_n_folds",
    "screen_by_outcome",
    "set_thread_limit",
    "supports_sample_weight",
    "thread_limit",
]
