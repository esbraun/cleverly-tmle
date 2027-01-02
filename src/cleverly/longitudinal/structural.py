r"""Structural nested mean models: g-estimation of the effect of each treatment node.

:class:`StructuralNestedMean` fits the linear structural nested mean model (SNMM) of Robins
by cross-fitted g-estimation, in the Neyman orthogonal form of Lewis and Syrgkanis (2021).
The blip of node :math:`t` is the effect of the treatment at node :math:`t` on the end-of-study
outcome, with every later treatment at its reference level:

.. math::

    \gamma_t(h_t, a_t) = E[Y(\bar a_{t-1}, a_t, 0) - Y(\bar a_{t-1}, 0, 0) \mid H_t = h_t,
        A_t = a_t] = c(a_t)^\top \Psi_t \phi_t(h_t).

:math:`c(a_t)` is the coding of the level and :math:`\phi_t` is a declared finite feature map.
:math:`\Psi_t` is a matrix of constants.  This is a model and not a nonparametric target: the
coefficients are blips of the law only when the model holds.  A level or contrast of static
regimens read from the blips is regular under the model, and
:meth:`StructuralNestedMeanResult.check_model` compares it with the nonparametric
:class:`~cleverly.longitudinal.LTMLE` contrast on the same rows.

The nuisances condition on the full history :math:`H_t`.  They are the outcome mean
:math:`q_t(H_t) = E[Y \mid H_t]` and, for each :math:`j \ge t`, the product means
:math:`m_{j,t}(H_t) = E[Z_j \mid H_t]` with :math:`Z_j = \phi_j(H_j) \otimes c(A_j)`.  The
score of node :math:`t` is :math:`\tilde Z_{t,t}(\tilde Y_t - \sum_{j \ge t}
\tilde Z_{j,t}^\top \psi_j)`, and the nodes are solved from the last to the first.  A design
with a declared ``markov_order`` is refused: its restriction does not cover these means.
``docs/technical-reference/structural-dynamic-effects.md`` gives the derivation, the influence
curves and the conditions.
"""

from __future__ import annotations

import copy
import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple

import numpy as np
from scipy import stats

from .._assessment_cache import AssessmentCache
from .._cost_check import cost_checked, fit_threads, nested
from .._inference_status import (
    ADAPTIVE_BASELINE_STATUS,
    ATT_ARM_FLOOR,
    CONSTANT_OUTCOME_REASON,
    DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS,
    FEW_CLUSTER_THRESHOLD,
    FEW_DECIDING_UNITS_STATUS,
    PARAMETER_STATUSES,
    SPARSE_ARM_STATUS,
    SPARSE_ROWS_REASON,
    TRUNCATED_CUMULATIVE_STATUS,
    InferenceStatus,
    display_status,
    precedent_status,
    status_record,
    supplies_inference,
)
from .._interval import IntervalCheckMixin
from .._signature import hide_parameters
from .._summary import Detail, Summary, check_detail
from .._support import (
    UNCLASSIFIED,
    Classification,
    Descriptor,
    Support,
    SupportKey,
    Target,
    band_shape,
    band_support,
    classify_structural_fit,
    combine_support,
    experimental_for,
    record_fit,
    support_for,
)
from .._typing import BoolArray, FloatArray, IntArray, Learner
from .._warnings import FitWarning, records_fit
from .._warnings import suppressed as _suppressed
from .._warnings import warn as _warn
from ..estimators._nuisance import Design, cross_fit_predictions
from ..exceptions import (
    CapabilityError,
    DataError,
    MethodConfigurationError,
    PositivityWarning,
    Refusal,
    RefusalReason,
    refuse_after_repeats,
)
from ..inference._projection_leverage import combination_df
from ..inference._silent_outcomes import LABELLED_SHARE, WITHHELD_SHARE
from ..inference.cluster import (
    _centring_shares,
    cleared_sum,
    cluster_inference_status,
    cluster_sums,
    deciding_clusters_df,
    influence_covariance,
    rounded_clusters,
)
from ..inference.delta import Transform
from ..inference.influence import (
    ParameterEstimate,
    Scale,
    _central_draws,
    bars_default_band,
    deciding_df_reference,
    family_of,
    make_estimate,
    median_estimates,
    restamp_cluster_reference,
    satterthwaite_df,
    with_precedent_status,
)
from ..inference.multiplier import (
    DEFAULT_BAND_REFERENCE,
    DEFAULT_BAND_SCALE,
    DEFAULT_KIND,
    DEFAULT_N_REPLICATES,
    SimultaneousBands,
    band_columns,
    band_member,
    check_band_draws,
    check_band_reference,
    constant_arm_members,
    median_bands,
    out_of_range,
    simultaneous_bands,
)
from ..inference.replicate import baseline_refusal
from ..inference.results import (
    _DEFAULT_DIFFERENCE,
    DerivedReference,
    DerivedStamp,
    RepeatSpread,
    SplitPoint,
    check_transform_scale,
    estimate_covariance,
    estimate_curves,
    median_covariance,
    median_derived,
    repeat_spread,
    reported_status,
    select_estimates,
    smooth_contrast,
    sole_estimate,
    split_points,
)
from ..learners._fitting import only_classifies, refuse_classifier_outcome
from ..learners._keeping import check_keep_learners, keeps_learners, kept_as
from ..learners._keeping import draw as keeping_draw
from ..learners._settled import fits_a_copy
from ..learners._threads import carries_threads, check_threads_per_fit
from ..learners.crossfit import (
    MIN_SINGLE_SPLIT_FOLDS,
    CrossFitPlan,
    Folds,
    _fresh_seed,
    check_integrity,
    random_partition,
    refuse_repeated_seeds,
)
from ..learners.crossfit import row_partition as _partition
from ..learners.glm import GLM
from ..learners.kept import FittedLearners
from ..learners.library import _validate_learner
from ..learners.super_learner import SuperLearner, resolve_learner
from ..provenance import Provenance, design_fingerprint, fingerprint_array
from ..provenance import build as provenance_build
from ..targets.base import _check_parameter_names
from ..utils.frames import columns_of
from ..utils.memory import check_max_memory_bytes
from ..utils.text import distinct_texts
from . import _memory_guard, _structural_memory
from ._blip_features import (
    _coding,
    _encode,
    _Factor,
    _invalid,
    _is_dose,
    _level_labels,
    _Node,
    _parse_blip_features,
    _phi,
    _product,
    _reads_covariate,
)
from ._fit_cache import fit_cache
from ._structural_leverage import (
    Leverage,
    corrected_scores,
    events_behind,
    largest_shares,
    node_bases,
    one_value_rows,
)
from .data import HistoryRows, LongitudinalData, Repeated
from .estimator import (
    LTMLE,
    _cluster_reference,
    _effective,
    _reference_df,
    clips_materially,
    refuse_unsupported,
    with_target_check,
)
from .regimen import DynamicRegimen, Regimen, _same_label, resolve_regimens

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._planned_fits import PlannedFits

__all__ = [
    "SNMM_LABEL",
    "StructuralConfig",
    "StructuralDiagnostics",
    "StructuralModelCheck",
    "StructuralNestedMean",
    "StructuralNestedMeanResult",
    "snmm",
]

#: The condition that every estimate of a :class:`StructuralNestedMean` fit carries beside its
#: inference status.  The status says that the interval is an influence-curve interval.  The
#: label says what the interval is valid for.
SNMM_LABEL = "valid under the linear structural nested mean model with the declared blip features"

#: The smallest eigenvalue of a standardized diagonal block of the Jacobian, relative to one,
#: below which the fit refuses.  A block that small holds no treatment variation given the
#: history.
DEFAULT_MIN_EIGENVALUE = 1e-8

#: The ratio of the smallest eigenvalue of the model check's difference covariance to the
#: largest eigenvalue of the two contrast covariances, below which the check reports no test.
RANK_FLOOR = 1e-6

#: The name of the reference-level mean in a result.
REFERENCE_NAME = "ey_reference"

#: The key a derived estimate is read under in its own :class:`ClusterReference`.
_DERIVED = "derived"

#: Minimum full-sample information for each discrete cell contrast before any learner fits
#: (:func:`_refuse_weak_cells`). For contrast vector ``v``, the proxy is ``1 / (v' J^+ v)``,
#: where ``J^+`` is the pseudoinverse of the information matrix built from effective counts
#: (:func:`_cell_measure`). With unequal weights this matrix can differ from the fitted score
#: Jacobian. For a separate binary contrast in each group, the proxy reduces to
#: ``n1 * n0 / (n1 + n0)`` for that group's effective counts at the two levels.
CELL_INFORMATION_FLOOR = 5

#: The information of a node's thinnest cell below which a fit warns and names the cell and the
#: estimates that rest on it (:func:`_warn_thin_cell`).  It is twice the floor, and the lowest
#: band edge at which the interval without the leverage correction covered 0.95 on average in
#: the cell-floor study.  It decides a message and no number.
THIN_CELL_INFORMATION = 10
#: The share of a contrast's variance at which :func:`_deciding_groups` stops naming rows.
_DECIDING_SHARE = 0.75

#: The largest share of the Jacobian one unit may hold at a node on a fit that reports an
#: interval (:func:`_refuse_sole_unit`).  At 1 the unit alone identifies a direction of the
#: blip, and the leverage correction does not exist.
_SOLE_UNIT_SHARE = 1.0 - 1e-8

#: Whether a fit enforces :data:`CELL_INFORMATION_FLOOR`.  A private hook for the study that
#: calibrates the floor, which must fit below it; the cell rule and the training-fold check
#: run either way.  Nothing in the package sets it.
_ENFORCE_CELL_FLOOR = True

#: The fewest realized outer folds of a cross-fitted fit that draws fewer than
#: :data:`_MIN_REPEATS` splits (:func:`_refuse_few_fold_split`).  One split at two folds adds a
#: variance that the influence-curve standard error and the Satterthwaite degrees of freedom do
#: not see, and its intervals under-cover at moderate n; Chernozhukov et al. (2018, Remark 3.1)
#: find that few folds do worse than a moderate number.  The floor of five is the library's own
#: measured floor for one split.  ``n_folds=1`` fits in sample and is not refused.
_MIN_SINGLE_SPLIT_FOLDS = MIN_SINGLE_SPLIT_FOLDS

#: The fewest cross-fitting splits that a fit with two to four realized folds combines
#: (:func:`_refuse_few_fold_split`).  The median rule of Chernozhukov et al. (2018, equation
#: 3.14) adds the between-split displacement that one split's standard error omits, and it
#: needs enough splits for their median to be stable.
_MIN_REPEATS = 11

#: The draws of the split a repeated fit may make in all, as a multiple of ``repeats``.  A
#: draw whose training rows cannot identify a blip (:func:`_refuse_unidentified_training_folds`)
#: is replaced by a fresh one; past this cap the fit raises that refusal.
_REDRAW_FACTOR = 3

#: The entropy that the replacement draws of a seeded repeated fit are spawned with, beside
#: ``random_state``, so a seeded fit that replaces a draw stays reproducible.
_REDRAW_ENTROPY = 0x2EDA

#: The kinds of reported parameter.
_KINDS = ("blip", "reference", "level", "contrast")

# ---------------------------------------------------------------------------- refusals

_DYNAMIC_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "a rule, a modified treatment policy or a known stochastic plan is identified from the "
    "blips and the law of the history under the policy (Lewis and Syrgkanis 2021, supplement "
    "Lemma 6). StructuralNestedMean does not estimate that law, so it reports static levels "
    "and contrasts only.",
    alternative="Fit the regimen with LTMLE or SDR.",
)
_TILT_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "an incremental policy depends on the observed treatment law, which StructuralNestedMean "
    "does not use for a regimen value.",
    alternative="Fit IPSI(regimens=[...]).",
)
_CENSORING_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "StructuralNestedMean fits an end-of-study outcome with no censoring. A g-estimator with "
    "inverse probability of censoring weights has derivative terms for the estimated weights "
    "that this estimator does not build.",
    alternative="Fit LTMLE or SDR, which model censoring.",
)
_SURVIVAL_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "StructuralNestedMean fits one end-of-study outcome. A structural nested failure-time or "
    "cumulative model is a different model, and the blip of this estimator is a mean "
    "difference.",
    alternative="Fit LTMLE, which has survival and competing-risk paths.",
)
_REPEATED_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "StructuralNestedMean fits one end-of-study outcome and no repeated outcome.",
    alternative="Fit LTMLE, which fits a repeated outcome with one pass per horizon.",
)
_HELD_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "a design with one baseline decision held over every node has no treatment variation "
    "after node 1 for the blips of the later nodes to use.",
    alternative="Fit LTMLE or SDR, which read a held decision.",
)
#: Why a fit refuses a declared Markov order.  The restriction of
#: :func:`~cleverly.longitudinal.data.markov_restriction` names the regimen outcome regression and
#: the treatment and censoring mechanisms.  The g-estimation nuisances are other conditional
#: means, so a window on them would rest on a restriction nobody declared.
_MARKOV_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "StructuralNestedMean conditions the outcome mean E[Y | H_t] and the product means "
    "E[Z_j | H_t] on the full history. The Markov restriction of markov_order= covers the "
    "regimen outcome regressions and the treatment and censoring mechanisms only, and not "
    "these means.",
    alternative="Omit markov_order=, or fit LTMLE or SDR, whose nuisances read the window.",
)
_KNOWN_MECHANISM_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "StructuralNestedMean estimates every treatment nuisance and reads no declared mechanism.",
    alternative="Fit LTMLE, which reads a declared treatment mechanism.",
)
_MSM_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "a working model over regimens is a setting of the regimen estimators, and the blips of "
    "this estimator are the structural model.",
    alternative="Declare it where the regimens are: LTMLE(regimens, msm=MSM(...)).",
)
_COVARIATE_FEATURE_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "a blip feature reads a time-varying covariate, so a static level needs the counterfactual "
    "law of that covariate under the regimen, which this estimator does not estimate. The "
    "blips and the reference mean E[Y(0)] are reported.",
    alternative="Fit the static contrast with LTMLE or SDR, or declare blip features that read "
    "baseline columns and earlier treatments only.",
)


def _mixed_refusal(data: LongitudinalData) -> Refusal:
    """The refusal of a vector node with a continuous component, naming the first one."""
    time = next(t for t in range(1, data.n_times + 1) if data.node_kind(t) == "mixed")
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"node {data.treatment_names[time - 1]!r} at time {time} is a vector with a continuous "
        "component. StructuralNestedMean codes a node as one dose or one set of level "
        "indicators, and the blip of a flag with a dose has no coding here.",
        alternative="Fit LTMLE or SDR, which read a mixed node, or declare the flag and the "
        "dose as separate nodes.",
    )


# ------------------------------------------------------------------- blip feature layout


def band_family(kinds: Mapping[str, str]) -> list[str]:
    """The names a structural fit's band covers: its levels and contrasts, or its blips.

    Parameters
    ----------
    kinds : mapping of str to str
        Each reported name's kind.

    Returns
    -------
    list of str
        The band's family, in report order.
    """
    family = [name for name, kind in kinds.items() if kind in ("level", "contrast")]
    return family or [name for name, kind in kinds.items() if kind == "blip"]


def _outer(phi: FloatArray, coding: FloatArray) -> FloatArray:
    """:math:`\\phi \\otimes c` with the component :math:`k d + l`: ``(n, p d)``."""
    return (phi[:, :, None] * coding[:, None, :]).reshape(phi.shape[0], -1)


def _z_observed(data: LongitudinalData, node: _Node) -> FloatArray:
    return _outer(_phi(data, node), _coding(data, node.time))


# --------------------------------------------------------------------------- nuisances


def _treatment_design(data: LongitudinalData, time: int) -> Design:
    """The design of the treatment-side nuisances :math:`m_{j,t}`: the history :math:`H_t`.

    Its own seam beside :func:`_history`, the design of :math:`q_t`, so a mutation control
    can coarsen the treatment side alone.
    """
    return _history(data, time)


def _history(data: LongitudinalData, time: int) -> Design:
    """:math:`H_t` as a row source, built for the rows a cross-fit asks for.

    A history with no column is a constant column, so a learner is never handed zero
    covariates.
    """
    if data.history_width(time):
        return HistoryRows(data, time)
    return np.ones((data.n, 1))


class _Learners:
    """The learners of a fit, resolved on first use for each role and task."""

    def __init__(
        self,
        outcome: Learner | None,
        treatment: Learner | None,
        *,
        learner_folds: int,
        random_state: int | None,
        regression: Learner | None = None,
    ) -> None:
        self._specs = {"outcome": outcome, "treatment": treatment, "regression": regression}
        self._folds = learner_folds
        self._seed = random_state
        self._cache: dict[tuple[str, str], Learner] = {}

    def get(self, role: str, task: str, target: FloatArray | None = None) -> Learner:
        # A regression with no learner of its own is the outcome learner's.
        if role == "regression" and self._specs["regression"] is None:
            role = "outcome"
        spec = self._specs[role]
        if (
            target is not None
            and task == "regression"
            and isinstance(spec, GLM)
            and spec.family in ("binomial", "multinomial")
            and target.size
            and (float(np.nanmin(target)) < 0.0 or float(np.nanmax(target)) > 1.0)
        ):
            # cleverly's GLM serves either task, and a fixed classification family fits a
            # target on [0, 1] as a quasi-likelihood mean; a target outside [0, 1] it cannot
            # fit (X165-F3).
            raise CapabilityError(
                f"{self.field(role)}=GLM(family={spec.family!r}) fits a target on [0, 1] "
                "only, but this structural nested mean regresses a target outside [0, 1] (a "
                "non-binary outcome, a continuous treatment, or a blip feature product with a "
                "dose or a continuous feature) with it.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative=(
                    "Pass a regressor as regression_learner=, such as "
                    'GLM(family="gaussian") or LinearRegression().'
                ),
            )
        key = (role, task)
        if key not in self._cache:
            spec = self._specs[role]
            if spec is None:
                # A regression target is not on [0, 1], so the default ensemble clips only a
                # probability.
                self._cache[key] = SuperLearner(
                    task=task,  # type: ignore[arg-type]
                    n_folds=self._folds,
                    clip=(0.0, 1.0) if task == "classification" else None,
                    random_state=self._seed,
                    n_jobs=1,
                )
            else:
                if task == "regression" and only_classifies(spec):
                    # A target outside {0, 1} (a non-binary outcome, a dose, or a product with a
                    # dose or a continuous feature) needs a conditional mean, and a classifier's
                    # predict() returns a class label.
                    raise CapabilityError(
                        f"{self.field(role)}={type(spec).__name__} only classifies, but a "
                        "structural nested mean regresses every target outside {0, 1} (a "
                        "non-binary outcome, a continuous treatment, or a blip feature product "
                        "with a dose or a continuous feature) with it, and a classifier's "
                        "predict() returns a class label.",
                        reason=RefusalReason.INVALID_DECLARATION,
                        alternative=(
                            "Pass a regressor as regression_learner=, such as "
                            "LinearRegression() or CatBoostRegressor()."
                        ),
                    )
                self._cache[key] = resolve_learner(
                    spec,
                    task=task,  # type: ignore[arg-type]
                    n_folds=self._folds,
                    random_state=self._seed,
                )
        return self._cache[key]

    def field(self, role: str) -> str:
        """The method field a role's learner is read from, for its kept key."""
        if role == "regression" and self._specs["regression"] is None:
            role = "outcome"
        return f"{role}_learner"

    @property
    def used(self) -> list[Learner]:
        return list(self._cache.values())


@dataclass
class _Nuisances:
    """The out-of-fold nuisances of a fit.

    Parameters
    ----------
    q : list of ndarray
        ``q[t - 1]`` is :math:`\\hat q_t(H_t)`, ``(n,)``.
    m : dict
        ``m[(t, j)]`` is :math:`\\hat m_{j,t}(H_t)` for ``j >= t``, ``(n, p_j d_j)``.
    own : list of ndarray
        ``own[t - 1]`` is the ``(n, d_t)`` estimated class probabilities of the coding of a
        categorical node, and an empty array for a dose.
    n_constant : int
        The count of regressions with a fold whose training rows held one class.
    diagnostics : list
        The Super Learner diagnostics of every regression, in fitting order.
    """

    q: list[FloatArray]
    m: dict[tuple[int, int], FloatArray]
    own: list[FloatArray]
    n_constant: int
    diagnostics: list[Any] = field(default_factory=list)


def _is_binary(target: FloatArray) -> bool:
    return bool(np.all((target == 0.0) | (target == 1.0)))


class _SplitLearnerError(DataError):  # numpydoc ignore=PR01
    """A nuisance learner's :class:`~cleverly.exceptions.DataError` on one split's training rows.

    It carries the learner's refusal unchanged.  :meth:`StructuralNestedMean.fit` reads it to
    draw the split again on a repeated fit; every other path sees the learner's ``DataError``.
    A check on the full data never raises it.
    """


def _regress(
    data: LongitudinalData,
    learners: _Learners,
    role: str,
    design: Design,
    target: FloatArray,
    folds: Folds,
    n_jobs: int,
    sink: _Nuisances,
) -> FloatArray:
    """One out-of-fold regression of ``target`` on ``design``.

    A target in {0, 1} is a classification.  The outcome of a binary-outcome fit is one, and
    so is a treatment indicator.  Any other target is a regression.
    """
    classification = _is_binary(target)
    task = "classification" if classification else "regression"
    constant: list[int] = []
    # A classifier is the treatment learner for a treatment indicator and the outcome learner
    # for a binary outcome.  Any regression is the regression learner's, which defaults to the
    # outcome learner, because a treatment learner may be a classifier that takes no target
    # outside {0, 1}.
    with kept_as(role=learners.field(role if classification else "regression")):
        learner = learners.get(role if classification else "regression", task, target)
        try:
            predictions, diagnostics = cross_fit_predictions(
                learner,
                design,
                target,
                data.weights,
                folds,
                task=task,  # type: ignore[arg-type]
                predict_designs={"history": design},
                groups=data.cluster,
                n_jobs=n_jobs,
                constant_folds=constant if classification else None,
            )
        except DataError as error:
            # The learner failed on the training rows of one of this split's folds.
            raise _SplitLearnerError(refusal=error.refusal) from error
    sink.n_constant += len(constant)
    sink.diagnostics.extend(diagnostics)
    return np.asarray(predictions["history"], dtype=float)


def _fit_nuisances(
    data: LongitudinalData,
    nodes: Sequence[_Node],
    learners: _Learners,
    folds: Folds,
    n_jobs: int,
) -> _Nuisances:
    """Cross-fit :math:`q_t` and every :math:`m_{j,t}`, ``j >= t``, on the history :math:`H_t`.

    A feature of node ``j`` splits into the factors the history :math:`H_t` holds and the
    factors it does not hold.  The regression is of the undetermined product times the
    coding on :math:`H_t`, and the mean multiplies the determined product back in.  Regressions
    that share a target are fitted once.
    """
    sink = _Nuisances(q=[], m={}, own=[np.empty((data.n, 0)) for _ in nodes], n_constant=0)
    y = np.asarray(data.outcome, dtype=float)
    codings = {node.time: _coding(data, node.time) for node in nodes}
    for t in range(1, len(nodes) + 1):
        with kept_as(nuisance="outcome", node=t):
            sink.q.append(
                _regress(data, learners, "outcome", _history(data, t), y, folds, n_jobs, sink)
            )
        design = _treatment_design(data, t)
        cache: dict[tuple[int, tuple[_Factor, ...], int], FloatArray] = {}
        for j in range(t, len(nodes) + 1):
            node = nodes[j - 1]
            mean = np.empty((data.n, node.size))
            for k, feature in enumerate(node.features):
                held = tuple(f for f in feature.factors if f.determined_at(t))
                rest = tuple(f for f in feature.factors if not f.determined_at(t))
                determined = _product(data, held)
                undetermined = _product(data, rest)
                for l in range(node.d):
                    key = (j, rest, l)
                    if key not in cache:
                        with kept_as(
                            nuisance="treatment",
                            node=t,
                            horizon=j,
                            component=_factor_label(rest, l),
                        ):
                            cache[key] = _regress(
                                data,
                                learners,
                                "treatment",
                                design,
                                undetermined * codings[j][:, l],
                                folds,
                                n_jobs,
                                sink,
                            )
                    mean[:, k * node.d + l] = determined * cache[key]
            sink.m[(t, j)] = mean
        if not nodes[t - 1].continuous:
            sink.own[t - 1] = np.column_stack([cache[(t, (), l)] for l in range(nodes[t - 1].d)])
    return sink


# ---------------------------------------------------------------------- second stage


@dataclass(frozen=True)
class _Stage:
    """The residuals the g-estimating equations read.

    Parameters
    ----------
    z : list of ndarray
        ``z[j - 1]`` is :math:`Z_j = \\phi_j \\otimes c(A_j)`, ``(n, P_j)``.
    y_res : list of ndarray
        ``y_res[t - 1]`` is :math:`\\tilde Y_t`.
    z_res : dict
        ``z_res[(t, j)]`` is :math:`\\tilde Z_{j,t}` for ``j >= t``.
    y : ndarray
        The outcome.
    """

    y: FloatArray
    z: list[FloatArray]
    y_res: list[FloatArray]
    z_res: dict[tuple[int, int], FloatArray]

    @property
    def sizes(self) -> list[int]:
        return [block.shape[1] for block in self.z]

    @property
    def offsets(self) -> list[int]:
        return [0, *np.cumsum(self.sizes).tolist()]


def _build_stage(data: LongitudinalData, nodes: Sequence[_Node], nuisances: _Nuisances) -> _Stage:
    y = np.asarray(data.outcome, dtype=float)
    z = [_z_observed(data, node) for node in nodes]
    y_res = [y - q for q in nuisances.q]
    z_res = {key: z[key[1] - 1] - mean for key, mean in nuisances.m.items()}
    return _Stage(y=y, z=z, y_res=y_res, z_res=z_res)


def _g_estimation(
    y_res: Sequence[FloatArray], z_res: Mapping[tuple[int, int], FloatArray], w: FloatArray
) -> list[FloatArray]:
    r"""Solve the g-estimating equations from the last node to the first.

    Node :math:`t` regresses :math:`\tilde Y_t - \sum_{j>t} \tilde Z_{j,t}^\top \psi_j` on
    :math:`\tilde Z_{t,t}` with weights ``w``.  Pure numpy on the residuals, so a test can
    perturb the weights with the nuisances held fixed.
    """
    n_times = len(y_res)
    n = w.shape[0]
    psi: list[FloatArray] = [np.empty(0)] * n_times
    for t in range(n_times, 0, -1):
        adjusted = y_res[t - 1].copy()
        for j in range(t + 1, n_times + 1):
            adjusted = adjusted - z_res[(t, j)] @ psi[j - 1]
        own = z_res[(t, t)]
        gram = (own * w[:, None]).T @ own / n
        rhs = (own * w[:, None]).T @ adjusted / n
        psi[t - 1] = np.linalg.solve(gram, rhs)
    return psi


def _jacobian(
    z_res: Mapping[tuple[int, int], FloatArray],
    w: FloatArray,
    offsets: Sequence[int],
    bases: Sequence[FloatArray] | None = None,
) -> FloatArray:
    r"""The Jacobian :math:`G = E_n[-\partial s / \partial \psi]`, block upper triangular.

    Block :math:`(t, j)` is :math:`E_n[w \tilde Z_{t,t} \tilde Z_{j,t}^\top]` for
    :math:`j \ge t`: the derivative of the score of node :math:`t` in :math:`\psi_j`.
    With ``bases`` each residual :math:`\tilde Z_{j,t}` is read in the basis of node :math:`j`.
    """
    n_times = len(offsets) - 1
    n = w.shape[0]
    size = offsets[-1]
    gram = np.zeros((size, size))
    for t in range(1, n_times + 1):
        own = z_res[(t, t)] if bases is None else z_res[(t, t)] @ bases[t - 1]
        for j in range(t, n_times + 1):
            later = z_res[(t, j)] if bases is None else z_res[(t, j)] @ bases[j - 1]
            block = (own * w[:, None]).T @ later / n
            gram[offsets[t - 1] : offsets[t], offsets[j - 1] : offsets[j]] = block
    return gram


def _residuals(stage: _Stage, psi: Sequence[FloatArray]) -> list[FloatArray]:
    r"""The fitted residual :math:`\tilde Y_t - \sum_{j \ge t} \tilde Z_{j,t}^\top \psi_j`."""
    n_times = len(stage.y_res)
    out = []
    for t in range(1, n_times + 1):
        residual = stage.y_res[t - 1].copy()
        for j in range(t, n_times + 1):
            residual = residual - stage.z_res[(t, j)] @ psi[j - 1]
        out.append(residual)
    return out


def _scores(
    stage: _Stage,
    residuals: Sequence[FloatArray],
    w: FloatArray,
    bases: Sequence[FloatArray],
) -> FloatArray:
    """The per-row scores of all nodes, stacked, in the basis of each node: ``(n, P)``."""
    return np.hstack(
        [
            (w * residual)[:, None] * (stage.z_res[(t, t)] @ basis)
            for t, (residual, basis) in enumerate(zip(residuals, bases, strict=True), start=1)
        ]
    )


@dataclass(frozen=True)
class _Solution:
    """The second-stage solution on one set of residuals and weights.

    ``psi_curve`` and ``mu0_curve`` are the first-order influence curves: the derivative of
    the estimate in each row's weight.  ``reported_curve`` and ``reported_mu0_curve`` carry the
    leverage correction (:mod:`._structural_leverage`), and every reported variance, interval
    and band reads them.  They are the first-order curves when no correction was asked for.
    """

    weights: FloatArray
    psi: list[FloatArray]
    gram: FloatArray
    psi_curve: FloatArray
    mu0: float
    mu0_curve: FloatArray
    mu0_loading: _Loading
    reported_curve: FloatArray
    reported_mu0_curve: FloatArray
    residuals: list[FloatArray]


@dataclass(frozen=True)
class _Loading:
    r"""What an estimate's curve reads: ``psi_curve @ gradient + w * own``.

    Parameters
    ----------
    gradient : ndarray
        The ``(P,)`` gradient of the estimate in the stacked coefficients.
    own : ndarray
        The ``(n,)`` own term, before the weight.
    """

    gradient: FloatArray
    own: FloatArray


def _reference_curve(
    stage: _Stage, psi: Sequence[FloatArray], w: FloatArray, psi_curve: FloatArray
) -> tuple[float, FloatArray, _Loading]:
    r"""The reference mean :math:`E[Y(0)]`, its curve and what the curve reads.

    The mean is :math:`E_n[w(Y - \sum_t Z_t^\top \psi_t)]`.  Its curve is the centered
    summand minus :math:`E_n[w Z]` times the curve of :math:`\psi`.
    """
    adjusted = stage.y.copy()
    for t, block in enumerate(stage.z):
        adjusted = adjusted - block @ psi[t]
    mu0 = float(np.mean(w * adjusted))
    mean_z = np.concatenate([np.mean(w[:, None] * block, axis=0) for block in stage.z])
    own = w * (adjusted - mu0)
    curve = cleared_sum(own - psi_curve @ mean_z, np.abs(own) + np.abs(psi_curve) @ np.abs(mean_z))
    return mu0, curve, _Loading(gradient=-mean_z, own=adjusted - mu0)


def _centring_factor(cluster: IntArray, centring: FloatArray | None) -> FloatArray:
    r"""The factor :math:`(1 - s_g) \sqrt{J / (J - 1)}` of each row's cluster.

    The clustered variance (:func:`~cleverly.inference.influence_variance`) divides the sum of
    cluster :math:`g` by one minus its share :math:`s_g` of the centring mass.  That is itself a
    leverage correction, for the centring alone.  The corrected curve already carries the whole
    leverage of the cluster, so this factor cancels the divisor.  ``centring`` is the mass the
    reported variance reads: the weights of a weighted fit, and ``None`` otherwise.  :math:`J`
    counts the clusters that variance reads, so a cluster whose weights are all zero is out.
    """
    codes = np.unique(np.asarray(cluster).reshape(-1), return_inverse=True)[1].reshape(-1)
    shares = _centring_shares(codes, centring, int(codes.max()) + 1)
    count = int(np.count_nonzero(shares > 0.0))
    return np.asarray(((1.0 - shares) * math.sqrt(count / (count - 1)))[codes], dtype=float)


def _leverage(stage: _Stage, weights: FloatArray, cluster: IntArray | None) -> Leverage:
    """The design the shares of the Jacobian are read from, with the weights of mean one."""
    w = np.asarray(weights, dtype=float)
    w = w / np.mean(w)
    bases = node_bases(stage.z_res, w, len(stage.sizes))
    return Leverage(
        z_res=stage.z_res,
        weights=w,
        bases=bases,
        gram=_jacobian(stage.z_res, w, stage.offsets, bases),
        offsets=stage.offsets,
        cluster=cluster,
    )


def _solve(
    stage: _Stage,
    weights: FloatArray,
    *,
    correct: bool = False,
    cluster: IntArray | None = None,
    centring: FloatArray | None = None,
) -> _Solution:
    """Solve the equations and build the curves of :math:`\\psi` and of :math:`E[Y(0)]`.

    The weights are normalized to mean one inside, so a caller may pass any positive weights.
    ``correct`` adds the leverage correction to the reported curves, by row or by ``cluster``;
    ``centring`` is the mass the clustered variance is centred on (:func:`_centring_factor`).

    The curves are solved in the basis where each node's own design is orthonormal, and an entry
    whose terms cancel is set to 0 (:func:`~cleverly.inference.cluster.cleared_sum`), so a row
    that a coefficient does not read has an exact 0 whatever the scales of the features and the
    order of the rows.
    """
    leverage = _leverage(stage, weights, cluster)
    w = leverage.weights
    psi = _g_estimation(stage.y_res, stage.z_res, w)
    gram = _jacobian(stage.z_res, w, stage.offsets)
    residuals = _residuals(stage, psi)

    back = np.zeros_like(gram)
    for t, basis in enumerate(leverage.bases, start=1):
        back[leverage.block(t), leverage.block(t)] = basis

    def solved(scores: FloatArray) -> FloatArray:
        # One solve for both curves, so a zero score is a zero of either curve.
        inner = np.linalg.solve(leverage.gram, scores.T).T
        return cleared_sum(inner @ back.T, np.abs(inner) @ np.abs(back.T))

    psi_curve = solved(_scores(stage, residuals, w, leverage.bases))
    mu0, mu0_curve, mu0_loading = _reference_curve(stage, psi, w, psi_curve)
    reported_curve, reported_mu0_curve = psi_curve, mu0_curve
    if correct:
        stacked = np.column_stack(residuals)
        sigma = (w[:, None] * stacked).T @ stacked / w.sum()
        reported_curve = solved(corrected_scores(leverage, residuals, sigma))
        if cluster is not None:
            reported_curve = reported_curve * _centring_factor(cluster, centring)[:, None]
        reported_mu0_curve = _reference_curve(stage, psi, w, reported_curve)[1]
    return _Solution(
        weights=w,
        psi=psi,
        gram=gram,
        psi_curve=psi_curve,
        mu0=mu0,
        mu0_curve=mu0_curve,
        mu0_loading=mu0_loading,
        reported_curve=reported_curve,
        reported_mu0_curve=reported_mu0_curve,
        residuals=residuals,
    )


@dataclass(frozen=True)
class _RegimenInputs:
    """The feature rows and codings of one static regimen.

    Parameters
    ----------
    phi : list of ndarray
        ``phi[t - 1]`` is :math:`\\phi_t(X_0, \\bar a_{t-1})` for every row, ``(n, p_t)``.
    coding : list of ndarray
        ``coding[t - 1]`` is :math:`c(a_t)`, ``(d_t,)``.
    """

    phi: list[FloatArray]
    coding: list[FloatArray]


def _level_curve(
    solution: _Solution,
    inputs: _RegimenInputs,
    psi_curve: FloatArray,
    mu0_curve: FloatArray,
) -> tuple[float, FloatArray, FloatArray, _Loading]:
    r"""The level :math:`L(a) = \mu_0 + \sum_t c(a_t)^\top \Psi_t \bar\phi_t(a)` and its curve.

    The curve is the curve of :math:`\mu_0`, plus :math:`w(\phi_t - \bar\phi_t)` times the
    blip :math:`\Psi_t c(a_t)`, plus :math:`g(a)` times the curve of :math:`\psi`, where
    :math:`g_t(a) = \bar\phi_t(a) \otimes c(a_t)`.  ``psi_curve`` and ``mu0_curve`` are either
    the first-order curves of ``solution`` or its reported ones.  The third value sums the
    absolute values of the curve's terms, which
    :func:`~cleverly.inference.cluster.cleared_sum` reads, and the fourth is what the curve reads.
    """
    w = solution.weights
    value = solution.mu0
    curve = mu0_curve.copy()
    size = np.abs(curve)
    own = solution.mu0_loading.own.copy()
    gradient = []
    for t, phi in enumerate(inputs.phi):
        coding = inputs.coding[t]
        mean_phi = np.mean(w[:, None] * phi, axis=0)
        blip = solution.psi[t].reshape(phi.shape[1], coding.shape[0])
        term = (w[:, None] * (phi - mean_phi)) @ (blip @ coding)
        curve = curve + term
        size = size + np.abs(term)
        own = own + (phi - mean_phi) @ (blip @ coding)
        gradient.append(np.kron(mean_phi, coding))
        value += float(mean_phi @ blip @ coding)
    slopes = np.concatenate(gradient)
    size = size + np.abs(psi_curve) @ np.abs(slopes)
    curve = cleared_sum(curve + psi_curve @ slopes, size)
    loading = _Loading(gradient=solution.mu0_loading.gradient + slopes, own=own)
    return value, curve, size, loading


#: The least events behind an estimate that shows an interval
#: (:func:`._structural_leverage.events_behind`): half of an average deciding row with another
#: outcome value.  In the laws measured for X327 the fits whose deciding rows have one value lie
#: at most at .41, and every other fit at least at .78, except where one heavy row decides.
_MINIMUM_EVENTS = 0.5


class _Decided(NamedTuple):
    """What decides one linear combination of the estimates of a split.

    ``df`` is one less than its deciding units, ``rows`` its deciding rows, ``events`` the
    events behind it and ``silent`` its share of variance in cells whose outcome never varies.
    ``floor`` is the row count below which it is labelled, 0 where the label does not apply.
    """

    df: float
    rows: float
    events: float
    silent: float
    floor: float

    @property
    def withheld(self) -> bool:
        """Whether the outcomes of the deciding rows cannot show the variance."""
        return self.events < _MINIMUM_EVENTS or self.silent > WITHHELD_SHARE

    @property
    def sparse(self) -> bool:
        """Whether the row count is under the floor, rounded as the switch to a t is."""
        if self.floor < FEW_CLUSTER_THRESHOLD:
            return self.rows < self.floor
        return 0 <= rounded_clusters(self.rows) < self.floor


def _label_note(decided: Sequence[_Decided]) -> str | None:
    """Why an estimate that shows an interval is experimental, or ``None``.

    One record a split.  The fewest rows and the largest silent share are read.
    """
    notes = []
    sparse = [part for part in decided if part.sparse]
    if sparse:
        fewest = min(sparse, key=lambda part: part.rows)
        held, floor = distinct_texts(fewest.rows, fewest.floor, spec=".0f")
        notes.append(f"{SPARSE_ROWS_REASON} About {held} rows decide it (floor {floor}).")
    if any(part.silent > LABELLED_SHARE for part in decided):
        notes.append(CONSTANT_OUTCOME_REASON)
    return " ".join(notes) or None


@dataclass(frozen=True)
class _ReferenceDesign:
    r"""What sizes the reference of each estimate of one split that shows intervals (X318, X327).

    With the nuisances held fixed, the first-order curve of an estimate in row :math:`i` is
    :math:`H_i^\top x_i`.  Here :math:`x_i` holds the node residuals and the estimate's own term,
    and :math:`H_i = w_i (\tilde Z_{1,1,i}^\top h_1, \ldots, \tilde Z_{T,T,i}^\top h_T, 1)` with
    :math:`h = G^{-\top} l` for the gradient :math:`l`.  The working model gives every row one
    covariance :math:`\Sigma` of :math:`x_i` and no correlation between rows, so the working
    variance of cluster :math:`g`, or of the row on data without clusters, is
    :math:`\sum_{i \in g} H_i^\top \Sigma H_i`.  It sets the
    degrees of freedom only: the reported variance stays the one of the corrected curve.

    The outcome enters the count through the pooled :math:`\Sigma` alone, so no unit's own
    residual can move it.  The outcome's values are read apart from it, to find an estimate whose
    deciding rows show no variation (:meth:`events`, :meth:`silent_share`).

    Parameters
    ----------
    design : ndarray
        The ``(n, P)`` own-node residuals :math:`\tilde Z_{t,t}` of every node, side by side.
    residuals : ndarray
        The ``(n, T)`` fitted node residuals.
    weights : ndarray
        The ``(n,)`` weights of mean one.
    cluster : ndarray or None
        The dense cluster code of each row, or ``None`` where every row is its own unit.
    gram : ndarray
        The ``(P, P)`` Jacobian.
    offsets : tuple of int
        The first column of each node, and ``P``.
    own : ndarray
        The ``(n, K)`` own terms: the reference mean's, then each level's.
    loadings : dict of str to ndarray
        For each estimate its ``P`` gradient entries, then its ``K`` coefficients on ``own``.
    silent : ndarray of bool
        The ``(n, T)`` rows that read, at each node, a direction which only rows of their outcome
        value read (:func:`._structural_leverage.one_value_rows`).
    outcome : ndarray of int
        The ``(n,)`` codes of the observed outcome's values.
    row_floor : float
        The deciding rows below which an estimate takes the sparse label, and 0 on a fit whose
        thin intervals are measured: a continuous outcome with equal weights.
    """

    design: FloatArray
    residuals: FloatArray
    weights: FloatArray
    cluster: IntArray | None
    gram: FloatArray
    offsets: tuple[int, ...]
    own: FloatArray
    loadings: dict[str, FloatArray]
    silent: BoolArray
    outcome: IntArray
    row_floor: float

    def _curve_parts(self, coefficients: Mapping[str, float]) -> tuple[FloatArray, FloatArray]:
        """``H`` and ``x`` of the linear combination ``coefficients`` of the estimates."""
        size = self.offsets[-1]
        loading = np.zeros(size + self.own.shape[1])
        for name, coefficient in coefficients.items():
            loading += coefficient * self.loadings[name]
        h = np.linalg.solve(self.gram.T, loading[:size])
        columns = [
            self.design[:, start:stop] @ h[start:stop]
            for start, stop in itertools.pairwise(self.offsets)
        ]
        rows = np.column_stack([*columns, np.ones(self.weights.shape[0])])
        return (
            self.weights[:, None] * rows,
            np.column_stack([self.residuals, self.own @ loading[size:]]),
        )

    def deciding_df(self, coefficients: Mapping[str, float]) -> float:
        """The degrees of freedom of the clusters, or rows, that decide a combination.

        Parameters
        ----------
        coefficients : mapping of str to float
            The coefficient of each estimate, by name; one entry of 1 for the estimate itself.

        Returns
        -------
        float
            :func:`~cleverly.inference.cluster.deciding_clusters_df` of the units' working
            variances.
        """
        return self.decided(coefficients).df

    def decided(self, coefficients: Mapping[str, float]) -> _Decided:
        """The units, the events and the silent share behind a combination of the estimates.

        Parameters
        ----------
        coefficients : mapping of str to float
            The coefficient of each estimate, by name.

        Returns
        -------
        _Decided
            The record.
        """
        h, x = self._curve_parts(coefficients)
        sigma = (self.weights[:, None] * x).T @ x / self.weights.sum()

        def variances(rows: FloatArray) -> FloatArray:
            return np.asarray(np.maximum(np.sum((rows @ sigma) * rows, axis=1), 0.0), dtype=float)

        shares = variances(h)
        rows = deciding_clusters_df(shares)
        total = float(shares.sum())
        silent = 0.0
        if total > 0.0 and self.silent.any():
            times = self.silent.shape[1]
            seen = h.copy()
            seen[:, :times][self.silent] = 0.0
            silent = max(0.0, 1.0 - float(variances(seen).sum()) / total)
        elif np.any(h[:, : self.silent.shape[1]][self.silent]):
            # Every residual the estimate reads is exactly 0, and rows of one outcome value are
            # among them.  An estimate that reads no node, such as a zero contrast, stays.
            silent = 1.0
        return _Decided(
            df=rows if self.cluster is None else combination_df(h, sigma, self.cluster),
            rows=rows + 1.0,
            events=events_behind(shares, self.outcome),
            silent=silent,
            floor=self.row_floor,
        )


def _reference_design(
    stage: _Stage,
    solution: _Solution,
    cluster: IntArray | None,
    blips: Mapping[str, int],
    levels: Mapping[str, _Loading],
    contrasts: Mapping[str, tuple[str, str]],
    features: Iterable[FloatArray],
    row_floor: float = 0.0,
) -> _ReferenceDesign:
    """The record of one split that shows intervals.

    ``blips`` gives the column of each blip name, ``levels`` the loading of each level name, and
    ``contrasts`` the level names of each contrast, minuend first.  ``features`` holds the
    features of each node.  They join the treatment terms in the design whose cells are read,
    because an outcome that never varies at the reference level hides variance too.
    """
    size = stage.offsets[-1]
    owns = [solution.mu0_loading.own, *(loading.own for loading in levels.values())]

    def loading(gradient: FloatArray, column: int | None) -> FloatArray:
        tail = np.zeros(len(owns))
        if column is not None:
            tail[column] = 1.0
        return np.concatenate([gradient, tail])

    loadings = {name: loading(np.eye(size)[index], None) for name, index in blips.items()}
    loadings[REFERENCE_NAME] = loading(solution.mu0_loading.gradient, 0)
    for column, (name, item) in enumerate(levels.items(), start=1):
        loadings[name] = loading(item.gradient, column)
    for name, (first, second) in contrasts.items():
        loadings[name] = loadings[first] - loadings[second]
    return _ReferenceDesign(
        design=np.hstack([stage.z_res[(t, t)] for t in range(1, len(stage.sizes) + 1)]),
        residuals=np.column_stack(solution.residuals),
        weights=solution.weights,
        cluster=None
        if cluster is None
        else np.unique(np.asarray(cluster).reshape(-1), return_inverse=True)[1].reshape(-1),
        gram=solution.gram,
        offsets=tuple(stage.offsets),
        own=np.column_stack(owns),
        loadings=loadings,
        silent=np.column_stack(
            [
                one_value_rows(np.hstack([phi, z]), solution.weights, stage.y)
                for phi, z in zip(features, stage.z, strict=True)
            ]
        ),
        outcome=np.unique(stage.y, return_inverse=True)[1].reshape(-1).astype(np.int32),
        row_floor=row_floor,
    )


def _is_clustered(data: LongitudinalData) -> bool:
    """Whether a cluster holds two or more rows; clusters of one row are independent rows."""
    return data.cluster is not None and data.n_clusters < data.n


def _row_floor(data: LongitudinalData, cross_fitted: bool) -> float:
    """The deciding rows below which an estimate takes the sparse label (X327).

    The pair that a projection coefficient reads, for a binary outcome and for unequal weights.
    0, no label, for a continuous outcome with equal weights, which the registered studies
    measure down to six rows.
    """
    positive = data.weights[data.weights > 0.0]
    if family_of(data) != "binomial" and np.allclose(positive, positive[0]):
        return 0.0
    return ATT_ARM_FLOOR if cross_fitted else float(FEW_CLUSTER_THRESHOLD)


def _sized(
    estimates: Mapping[str, ParameterEstimate],
    decided: Mapping[str, _Decided],
    support_of: Callable[[InferenceStatus], Support],
    *,
    clustered: bool,
) -> dict[str, ParameterEstimate]:
    """Each estimate withheld where its deciding rows cannot show its variance, else sized.

    A clustered estimate has its degrees of freedom already
    (:func:`~cleverly.inference.influence.restamp_cluster_reference`).
    """
    out = {}
    for name, estimate in estimates.items():
        out[name] = estimate
        if not estimate.supplies_inference:
            continue
        own = decided[name]
        status, df = (None, None) if clustered else deciding_df_reference(own.df)
        if status is not None or own.withheld:
            out[name] = replace(
                estimate,
                inference=FEW_DECIDING_UNITS_STATUS,
                design_status=estimate.inference,
                reference_df=None,
                deciding_df=None,
                support=support_of(FEW_DECIDING_UNITS_STATUS),
            )
        elif df is not None and estimate.reference_df is not None:
            out[name] = replace(estimate, reference_df=min(df, estimate.reference_df))
        elif df is not None:
            out[name] = replace(estimate, deciding_df=df)
    return out


def _labelled(
    estimates: Mapping[str, ParameterEstimate], designs: Sequence[_ReferenceDesign | None]
) -> dict[str, ParameterEstimate]:
    """The report with the sparse label where few rows, or cells of one outcome value, decide it.

    It is read after the splits are combined, because each split has counts of its own and the
    splits of one estimate share one support record.
    """
    out = dict(estimates)
    for name, estimate in estimates.items():
        out[name] = _with_label(
            estimate, [d.decided({name: 1.0}) for d in designs if d is not None]
        )
    return out


def _with_label(estimate: ParameterEstimate, decided: Sequence[_Decided]) -> ParameterEstimate:
    """``estimate`` with the sparse label if its records, one a split, give a reason for it."""
    from .._cautions import Caution
    from ..inference._readings import annotate

    items = []
    for part in decided:
        if part.sparse:
            items.append(Caution("thin_data", "few_rows", part.rows, part.floor, estimate.name))
        if part.silent > LABELLED_SHARE:
            items.append(Caution("thin_data", "few_events", 0, 10, estimate.name))
    estimate = annotate(estimate, items)
    note = _label_note(decided)
    if note is None or not estimate.supplies_inference:
        return estimate
    return replace(
        estimate,
        inference=precedent_status((estimate.inference, SPARSE_ARM_STATUS)),
        support=experimental_for(estimate.support, note),
    )


def _regimen_inputs(
    data: LongitudinalData, nodes: Sequence[_Node], codes: Sequence[float]
) -> _RegimenInputs:
    """The features and codings of the static regimen with treatment codes ``codes``."""
    phi = []
    coding = []
    for node in nodes:
        overrides = {s: np.full(data.n, codes[s - 1], dtype=float) for s in range(1, node.time)}
        phi.append(_phi(data, node, overrides))
        coding.append(
            _encode(
                np.asarray([codes[node.time - 1]], dtype=float),
                node.n_levels,
                node.continuous,
            )[0]
        )
    return _RegimenInputs(phi=phi, coding=coding)


# --------------------------------------------------------------------- the regimens


@dataclass(frozen=True)
class _StaticRegimen:
    """A static regimen, resolved against the levels of each node.

    Parameters
    ----------
    label : str
        The name the regimen is reported under.
    values : tuple
        The label or dose the regimen assigns at each node.
    codes : tuple of float
        The dense level code, or the dose, at each node.
    """

    label: str
    values: tuple[object, ...]
    codes: tuple[float, ...]


def _regimen_targets(
    data: LongitudinalData,
    regimens: Sequence[_StaticRegimen],
    reference: _StaticRegimen | None,
) -> dict[str, Target]:
    """Identify static targets by resolved codes, keeping each dose and the actual reference."""
    plans: dict[str, Descriptor] = {}
    for regimen in regimens:
        path = tuple(
            f"dose={code or 0.0!r}" if _is_dose(data, time) else str(int(code))
            for time, code in enumerate(regimen.codes, 1)
        )
        plans[regimen.label] = path[0] if len(set(path)) == 1 else path
    targets = {}
    for label, plan in plans.items():
        targets[f"ey_regimen[{label}]"] = Target("level", (plan,), data.n_times)
        if reference is not None and label != reference.label:
            name = f"ate_regimen[{label} vs {reference.label}]"
            targets[name] = Target("difference", (plan, plans[reference.label]), data.n_times)
    return targets


def _check_regimens(estimates: dict[str, ParameterEstimate], targets: Mapping[str, Target]) -> None:
    """Check only static estimates. Blips and the reference mean keep the configuration label."""
    for name, target in targets.items():
        estimates[name] = with_target_check(estimates[name], target)


def _code_of(data: LongitudinalData, regimen: Regimen, time: int) -> float:
    value = regimen.values[time - 1]
    if _is_dose(data, time):
        try:
            dose = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raise DataError(
                f"regimen {regimen.label!r} assigns {value!r} at node {time}, which holds a "
                "dose; a static dose is a number"
            ) from None
        observed = np.asarray(data.node_codes(time), dtype=float)
        low, high = float(np.nanmin(observed)), float(np.nanmax(observed))
        if not low <= dose <= high:
            raise _invalid(
                f"regimen {regimen.label!r} assigns the dose {dose:g} at node {time}, outside "
                f"the observed range [{low:g}, {high:g}]. The static dose level is regular "
                "under the structural model only inside that range"
            )
        return dose
    levels = _level_labels(data, time)
    for index, level in enumerate(levels):
        if _same_label(value, level):
            return float(index)
    raise DataError(
        f"regimen {regimen.label!r} assigns {value!r} at node {time}, which has the levels "
        f"{list(levels)}"
    )


def _static_regimens(spec: Any, data: LongitudinalData) -> tuple[_StaticRegimen, ...]:
    """The static regimens of ``regimens=``, refusing a rule or a policy."""
    if spec is None:
        return ()
    resolved = resolve_regimens(spec, data.n_decisions)
    for regimen in resolved:
        if isinstance(regimen, DynamicRegimen):
            if regimen.has_tilt:
                raise CapabilityError.from_refusal(_TILT_REFUSAL)
            raise CapabilityError.from_refusal(_DYNAMIC_REFUSAL)
    return tuple(
        _StaticRegimen(
            label=regimen.label,
            values=tuple(regimen.values),
            codes=tuple(_code_of(data, regimen, t) for t in range(1, data.n_times + 1)),
        )
        for regimen in resolved
        if isinstance(regimen, Regimen)
    )


# ------------------------------------------------------------------ result containers


@dataclass(frozen=True)
class StructuralConfig:
    """The settings a fit ran with.

    Parameters
    ----------
    n_times : int
        The number of treatment nodes.
    treatment_names : tuple of str
        The treatment column of each node.
    nodes : tuple
        The blip layout of each node: features and coding components.
    regimens : tuple
        The static regimens reported, as ``(label, values)`` pairs.
    reference : str or None
        The regimen every contrast is taken against, or ``None`` with no regimen.
    n_folds : int
        The number of outer folds.
    min_eigenvalue : float
        The refusal floor of the diagonal Jacobian blocks.
    positivity_margin : float
        The distance from 0 or 1 that the positivity share counts.
    alpha_sig : float
        The significance level of the intervals.
    family : str
        The outcome family.
    random_state : int or None
        The seed of the folds and of the default learners.
    reads_covariates : bool
        Whether a blip feature reads a time-varying covariate.
    support_key : SupportKey or None, default None
        The support key the fit was classified under, read before any nuisance was fitted.
    fit_seed : int or None, default None
        The seed the fit drew its outer split and seeded its default learners with:
        ``random_state`` on a seeded fit, and a drawn seed on an unseeded one. A refit given
        it reproduces both (:meth:`StructuralNestedMean.refit`). ``None`` on a fit that
        combines several splits, whose seeds are on :attr:`StructuralNestedMeanResult.repeats`.
    repeats : int, default 1
        The number of cross-fitting splits the fit combined by the median rule.
    multiplier_seed : int or None, default None
        The seed of the multiplier draws behind every split's band critical value on a fit
        that combines several splits: ``random_state``, or a drawn seed on an unseeded fit.
        ``None`` on a one-split fit, whose band reads ``random_state``.
    split_source : {"drawn", "frozen"}, default "drawn"
        ``"frozen"`` when the splits were passed as ``frozen_folds`` to
        :meth:`StructuralNestedMean.refit` (or sliced by a refuter from such a fit), and
        ``"drawn"`` when the fit drew them from seeds, its own or ``frozen_seeds``.
    """

    n_times: int
    treatment_names: tuple[str, ...]
    nodes: tuple[_Node, ...]
    regimens: tuple[tuple[str, tuple[object, ...]], ...]
    reference: str | None
    n_folds: int
    min_eigenvalue: float
    positivity_margin: float
    alpha_sig: float
    family: str
    random_state: int | None
    reads_covariates: bool
    support_key: SupportKey | None = None
    fit_seed: int | None = None
    repeats: int = 1
    multiplier_seed: int | None = None
    split_source: Literal["drawn", "frozen"] = "drawn"


@dataclass(frozen=True)
class DecidingRows:
    """The rows of one cell that take one level, among those that decide a contrast.

    Parameters
    ----------
    cell : str
        The pattern of the cell, such as ``"A1 = 1"``; empty when the node has one cell.
    level : str
        The level that the rows take.
    rows : int
        The number of rows.
    """

    cell: str
    level: str
    rows: int


@dataclass(frozen=True)
class LimitingCell:
    """The least-informed cell of a discrete node, and the estimates that rest on it.

    A cell is the rows that share one pattern of the node's discrete blip features.

    Parameters
    ----------
    node : int
        The node, counted from one.
    treatment : str
        The treatment column of the node.
    information : float
        The rows' worth of information behind the least-informed contrast of one level
        against the reference in one cell.  A fit refuses a value below 5
        (:data:`CELL_INFORMATION_FLOOR`) and warns below 10.
    cell : str
        The pattern of the cell, such as ``"A1 = 1"``; empty when the node has one cell.
    level : str
        The level that the least-informed contrast compares with ``reference``.
    reference : str
        The reference level of the node.
    decided_by : tuple of DecidingRows
        The fewest groups of rows that supply at least three quarters of the variance of that
        contrast, by the effective counts alone.  They can lie in another cell: with additive
        features a cell with no row at a level borrows the contrast from the cells that have one.
    variance_shares : dict of str to float
        For each estimate, the share of its reported variance that those rows hold.  It is read
        from the fitted curve, so a coefficient of the cell can fall below its expected share.
    """

    node: int
    treatment: str
    information: float
    cell: str
    level: str
    reference: str
    decided_by: tuple[DecidingRows, ...]
    variance_shares: dict[str, float]

    @property
    def rows(self) -> int:
        """The number of rows that decide the contrast."""
        return sum(group.rows for group in self.decided_by)

    @property
    def affected(self) -> tuple[str, ...]:
        """The estimates that take more than half of their variance from those rows."""
        return tuple(name for name, share in self.variance_shares.items() if share > 0.5)


@dataclass(frozen=True)
class StructuralDiagnostics:
    """What the fit measured about positivity and nuisance fits.

    Parameters
    ----------
    smallest_eigenvalue : tuple of float
        For each node, the smallest eigenvalue of its diagonal Jacobian block after the block
        is standardized to unit diagonal.  A value near zero says that the treatment varies
        little given the history.
    extreme_share : tuple of float
        For each categorical node, the weighted share of rows whose estimated class
        probability lies within ``positivity_margin`` of 0 or 1.  ``nan`` for a dose.
    n_constant_fits : int
        The count of classification regressions with a fold whose training rows held one
        class.
    learner_diagnostics : tuple
        The Super Learner diagnostics of every regression, empty for other learners.
    class_probabilities : tuple of ndarray
        For each node, the ``(n, d_t)`` out-of-fold estimated probability of each
        non-reference level given the history, the centring of the g-estimating equation
        that :attr:`extreme_share` reads.  The reference level's probability is one minus
        the row sum.  A dose node holds an ``(n, 0)`` array.
    identification_ratio : tuple of ndarray
        For each node, one ratio per coefficient, in the order of the node's coefficients:
        the weighted mean squared out-of-fold residual of the coefficient's column of the
        g-estimating equation over the feature's second moment times the coding's marginal
        variance.  Near 1 when the history barely predicts the treatment, near 0 when it
        determines it on the feature's rows; below ``positivity_margin`` the fit warns.
    limiting_cell : tuple of LimitingCell or None
        For each node, its least-informed cell.  ``None`` for a dose, and for a node with no
        discrete blip feature.
    largest_share : tuple of float
        For each node, the largest share of the node's diagonal Jacobian block that one row, or
        one cluster, holds in any direction of the node's blip.  Near 1, one unit decides a
        coefficient.
    """

    smallest_eigenvalue: tuple[float, ...]
    extreme_share: tuple[float, ...]
    n_constant_fits: int
    learner_diagnostics: tuple[Any, ...] = ()
    class_probabilities: tuple[FloatArray, ...] = ()
    identification_ratio: tuple[FloatArray, ...] = ()
    limiting_cell: tuple[LimitingCell | None, ...] = ()
    largest_share: tuple[float, ...] = ()

    def summary(self, *, detail: Detail = "short") -> Summary:
        """The smallest eigenvalue, identification ratio and extreme share at each time.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds what each column measures.

        Returns
        -------
        Summary
            The summary.
        """
        from ._record_summary import structural_diagnostics_summary

        return structural_diagnostics_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._record_summary import structural_diagnostics_repr

        return structural_diagnostics_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


@dataclass(frozen=True)
class StructuralRepeat:
    """One draw of the cross-fitting split of a structural fit, and what it produced.

    A fit of one split holds it in :attr:`StructuralNestedMeanResult.repeats`. A fit with
    ``repeats=R`` above 1 keeps ``R`` of these for its own calculations, and the attribute gives
    each split's points and diagnostics without an interval, test or caution.
    Read the cautions on the combined estimates.
    Each is the complete one-split fit at its own fold assignment and seed, so draw ``r``
    equals a fit with ``repeats=1`` at ``random_state=seed``.

    Parameters
    ----------
    folds : Folds
        The realized outer-fold assignment of the draw.
    seed : int
        The seed of the draw's split and of its default learners.
    estimates : dict of str to ParameterEstimate
        Every estimate the draw reports, with its influence curve and its own status.
    coefficients : tuple of ndarray
        The draw's blip coefficients of each node, shape ``(p_t, d_t)``.
    psi_curve : ndarray
        The draw's ``(n, P)`` first-order influence curves of the stacked coefficients, before
        the leverage correction that the curves in ``estimates`` carry.
    pure_curves : dict of str to ndarray
        The first-order influence curve of each ``ate_regimen`` contrast, before the
        correction.  :meth:`StructuralNestedMeanResult.check_model` reads them.
    structural_diagnostics : StructuralDiagnostics
        The positivity and learner record of the draw.
    fold_redraws : int, default 0
        How many drawn splits this draw replaced because the training rows of a fold could not
        identify a blip (the training-fold check, before any learner).
    learner_redraws : int, default 0
        How many drawn splits this draw replaced because a nuisance learner raised a
        :class:`~cleverly.exceptions.DataError` while fitting on a fold's training rows, for
        example at separation.
    fitted_learners : FittedLearners or None, default None
        The draw's fitted fold learners under ``keep_learners=True``, else ``None``.
    reference_design : _ReferenceDesign or None, default None
        On a draw that shows intervals, what sizes the reference of each estimate and of each
        contrast of them, and which of their deciding rows have one outcome value.  ``None`` on
        a draw that shows none.
    """

    folds: Folds
    seed: int
    estimates: dict[str, ParameterEstimate]
    coefficients: tuple[FloatArray, ...]
    psi_curve: FloatArray
    pure_curves: dict[str, FloatArray]
    structural_diagnostics: StructuralDiagnostics
    fold_redraws: int = 0
    learner_redraws: int = 0
    fitted_learners: FittedLearners | None = field(default=None, repr=False, compare=False)
    reference_design: _ReferenceDesign | None = field(default=None, repr=False, compare=False)

    @property
    def redraws(self) -> int:
        """Every drawn split this draw replaced: ``fold_redraws + learner_redraws``."""
        return self.fold_redraws + self.learner_redraws


@dataclass(frozen=True, slots=True)
class StructuralSplit:
    """Descriptive results and fitted objects from one split."""

    folds: Folds
    seed: int
    estimates: dict[str, SplitPoint]
    coefficients: tuple[FloatArray, ...]
    psi_curve: FloatArray
    pure_curves: dict[str, FloatArray]
    structural_diagnostics: StructuralDiagnostics
    fold_redraws: int = 0
    learner_redraws: int = 0
    fitted_learners: FittedLearners | None = field(default=None, repr=False, compare=False)
    redraws: int = field(kw_only=True)
    context: str = field(default="one split", init=False)


class _FitSplits(tuple[Folds, ...]):
    """The splits of a fit, sliced to the rows of a refuter's refit, as ``frozen_folds``.

    :func:`cleverly.validation._structural_refute.structural_frozen_folds` returns them.  A
    subset or a clustered resample keeps each drawn unit's fold label and compacts the labels
    the draw leaves empty, so a split of a valid five-fold fit can realize four folds in the
    refit.  The fold floor (:func:`_refuse_few_fold_split`) protects the interval of the fit
    that a user reports.  A refuter's refit reports no interval of its own: it measures how far
    the estimate moves on the fit's own splits.  :meth:`StructuralNestedMean.refit` therefore
    exempts these splits from the floor and from the distinct-split rule.  Frozen splits in any
    other sequence still meet both.

    The splits carry the source of the fit they were sliced from, ``"drawn"`` or ``"frozen"``,
    so the refit keys the same ``split_source`` as that fit
    (:attr:`StructuralConfig.split_source`).
    """

    source: str

    def __new__(cls, splits: Iterable[Folds], source: str = "drawn") -> _FitSplits:
        """The splits, and the source of the fit they were sliced from."""
        made = super().__new__(cls, splits)
        made.source = source
        return made


def _combined_diagnostics(parts: Sequence[StructuralDiagnostics]) -> StructuralDiagnostics:
    """The diagnostics a repeated fit reports: the worst value of each measure over draws.

    The smallest eigenvalue and the identification ratio take their minimum over draws, and
    the extreme share and the count of constant fits their maximum, so a warning or a summary
    that reads them describes the weakest draw.  So does the largest share.  The limiting cell of
    a node is a property of the data, and its variance shares are those of the draw where they
    are largest.  The learner record and the class
    probabilities are rows of one fit, so they are the first draw's.  One draw is returned
    unchanged.
    """
    if len(parts) == 1:
        return parts[0]
    first = parts[0]
    return StructuralDiagnostics(
        smallest_eigenvalue=tuple(
            float(value) for value in np.min([part.smallest_eigenvalue for part in parts], axis=0)
        ),
        extreme_share=tuple(
            float(value) for value in np.max([part.extreme_share for part in parts], axis=0)
        ),
        n_constant_fits=max(part.n_constant_fits for part in parts),
        learner_diagnostics=first.learner_diagnostics,
        class_probabilities=first.class_probabilities,
        identification_ratio=tuple(
            np.asarray(
                np.min([part.identification_ratio[index] for part in parts], axis=0), dtype=float
            )
            for index in range(len(first.identification_ratio))
        ),
        limiting_cell=tuple(
            None if cells[0] is None else max(cells, key=_largest_variance_share)
            for cells in zip(*(part.limiting_cell for part in parts), strict=True)
        ),
        largest_share=tuple(
            float(value) for value in np.max([part.largest_share for part in parts], axis=0)
        ),
    )


def _largest_variance_share(cell: LimitingCell | None) -> float:
    return -math.inf if cell is None else max(cell.variance_shares.values(), default=0.0)


def _median_coefficients(
    nodes: Sequence[_Node],
    estimates: Mapping[str, ParameterEstimate],
    parts: Sequence[StructuralRepeat],
) -> tuple[tuple[FloatArray, ...], FloatArray]:
    """The coefficient matrices and the joint curve of a repeated fit, from its estimates.

    Each blip coefficient is the median over the splits that its reported estimate holds.  Its
    curve is the first-order curve of the coefficient's central split, or the mean over the two
    central splits, as :func:`~cleverly.inference.influence.median_estimates` chooses them, so
    the columns can come from different splits.  The matrices and the columns of the curve keep
    the layout of one split's (node, then feature, then level).

    Parameters
    ----------
    nodes : sequence of _Node
        The blip layout of each node.
    estimates : mapping of str to ParameterEstimate
        The median-combined estimates.
    parts : sequence of StructuralRepeat
        The draws.

    Returns
    -------
    tuple
        The ``(p, d)`` coefficient matrix of each node, and the ``(n, sum p d)`` curve.
    """
    matrices: list[FloatArray] = []
    columns: list[FloatArray] = []
    for node in nodes:
        matrix = np.empty((node.p, node.d))
        for k, feature in enumerate(node.features):
            for l, level in enumerate(node.levels):
                name = blip_name(node, level, feature.name)
                matrix[k, l] = estimates[name].psi
                central = _central_draws(np.array([part.estimates[name].psi for part in parts]))
                index = len(columns)
                columns.append(
                    np.mean([parts[int(draw)].psi_curve[:, index] for draw in central], axis=0)
                )
        matrices.append(matrix)
    return tuple(matrices), np.column_stack(columns)


def _split_seeds(random_state: int | None, count: int) -> list[int]:
    """The seeds of the further fold splits of a model check.

    A seeded fit derives them from its seed, so the check is reproducible.  An unseeded fit
    draws them from operating-system entropy.
    """
    if random_state is None:
        return [_fresh_seed() for _ in range(count)]
    sequence = np.random.SeedSequence([int(random_state), 0x5EED])
    return [int(seed) % (2**31 - 1) for seed in sequence.generate_state(count)]


def _split_covariance(
    differences: FloatArray,
    curves: Sequence[FloatArray],
    cluster: Any,
    centring: FloatArray | None = None,
) -> FloatArray:
    """The covariance of the split-averaged difference of a model check.

    ``differences`` is the ``(S, k)`` difference of the contrasts on each split, and
    ``curves`` holds the ``(n, k)`` difference curve of each split.  Given the data, the
    splits are independent, so the variance of the mean difference is the variance of its
    conditional mean plus the between-split covariance over ``S``.  The first part is the
    mean covariance of curves from two different splits: each curve's own split noise is
    independent of the other's, so the cross terms do not carry it.  One split reads its
    own curve.  ``centring`` is the centring mass a clustered covariance reads: the weights of
    a weighted fit, ``None`` for one per row.
    """
    positive_count = None if centring is None else int(np.count_nonzero(centring))
    count = len(curves)
    if count == 1:
        return influence_covariance(
            curves[0], cluster, centring=centring, positive_count=positive_count
        )
    total = influence_covariance(
        np.sum(curves, axis=0), cluster, centring=centring, positive_count=positive_count
    )
    own = np.sum(
        [
            influence_covariance(curve, cluster, centring=centring, positive_count=positive_count)
            for curve in curves
        ],
        axis=0,
    )
    first_order = (total - own) / (count * (count - 1))
    k = differences.shape[1]
    between = np.cov(differences, rowvar=False, ddof=1).reshape(k, k)
    covariance = first_order + between / count
    return np.asarray((covariance + covariance.T) / 2.0, dtype=float)


def _satterthwaite_df(
    differences: FloatArray, curves: Sequence[FloatArray], cluster: Any, covariance: FloatArray
) -> float:
    """The Welch-Satterthwaite degrees of freedom of the model-check covariance.

    The Wald statistic has its chi-squared law only when the covariance is estimated with
    negligible error.  Each diagonal entry is a sum of per-unit terms plus, over several
    splits, the between-split variance over ``S``.  Under weak positivity a few rows carry
    large inverse weights, and they carry most of that sum.  Its relative error is then
    large at any number of splits.  The Satterthwaite (1946) value is ``2 v**2 / var(v)``.
    It uses the empirical variance of the per-unit terms and ``2 b**2 / (S - 1)`` for the
    between-split part ``b``.  It approximates each entry by a scaled chi-squared law, as
    Bell and McCaffrey (2002) and Imbens and Kolesar (2016) do for a robust variance with
    high-leverage rows.  The joint test takes the smallest value over the contrasts.  One
    split reads :func:`~cleverly.inference.satterthwaite_df` of each contrast's unit sums.
    On unequal clusters the diagonal is the leverage-corrected (V3) covariance of
    :func:`~cleverly.inference.cluster.influence_covariance` while the term variances are on
    the de-meaned (V0) scale, a mix the value accepts.
    """
    count = len(curves)
    units = [
        np.asarray(curve if cluster is None else cluster_sums(curve, cluster), dtype=float)
        for curve in curves
    ]
    if count == 1:
        columns = units[0].reshape(units[0].shape[0], -1).T
        return float(min(satterthwaite_df(column) for column in columns))
    centered = [unit - unit.mean(axis=0) for unit in units]
    m = centered[0].shape[0]
    n = curves[0].shape[0]
    # The per-unit terms read the de-meaned (V0) scale m / ((m - 1) n**2). influence_covariance
    # gives that scale at equal cluster shares and unclustered, and the leverage-corrected V3
    # otherwise, so on unequal clusters the ratio below sets a V3 diagonal against V0 term
    # variances. V3 is at least V0 to first order there, so the df errs high by that ratio.
    scale = m / ((m - 1) * n**2)
    diagonal = np.diag(covariance)
    total = np.sum(centered, axis=0)
    terms = (total**2 - np.sum([unit**2 for unit in centered], axis=0)) / (count * (count - 1))
    between = np.var(differences, axis=0, ddof=1) / count
    between_variance = 2.0 * between**2 / (count - 1)
    term_variance = scale**2 * np.sum((terms - terms.mean(axis=0)) ** 2, axis=0)
    error = term_variance + between_variance
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.where(error > 0.0, 2.0 * diagonal**2 / error, np.inf)
    return float(np.min(values))


def _wald_pvalue(statistic: float, k: int, reference_df: float) -> float:
    """The tail probability of a Wald statistic over ``k`` contrasts.

    The covariance has ``reference_df`` degrees of freedom.  The Hotelling law gives
    ``T (nu - k + 1) / (nu k)`` the law ``F(k, nu - k + 1)``.  An infinite ``nu`` reads
    chi-squared on ``k``.  With ``nu`` at most ``k - 1`` there is no reference law, and the
    value is ``nan``.
    """
    if not np.isfinite(reference_df):
        return float(stats.chi2.sf(statistic, df=k))
    if reference_df <= k - 1:
        return float("nan")
    ratio = statistic * (reference_df - k + 1) / (reference_df * k)
    return float(stats.f.sf(ratio, k, reference_df - k + 1))


def _smallest_eigenvalue(block: FloatArray) -> float:
    """The smallest eigenvalue of ``block`` standardized to unit diagonal."""
    diagonal = np.diag(block)
    if not np.all(np.isfinite(block)) or np.any(diagonal <= 0.0):
        return 0.0
    scale = 1.0 / np.sqrt(diagonal)
    standardized = block * scale[:, None] * scale[None, :]
    return float(np.linalg.eigvalsh((standardized + standardized.T) / 2.0)[0])


def _extreme_share(own: FloatArray, weights: FloatArray, margin: float) -> float:
    if own.shape[1] == 0:
        return float("nan")
    full = np.column_stack([1.0 - own.sum(axis=1), own])
    flagged = np.any((full < margin) | (full > 1.0 - margin), axis=1)
    return float(np.average(flagged, weights=weights))


# ----------------------------------------------------------------------- the estimator


class StructuralNestedMean:
    """G-estimation of a linear structural nested mean model over treatment nodes.

    The estimator reports the blip coefficients of each node, the mean outcome with every
    treatment at its reference level, and, for declared static regimens, their means and
    contrasts.  The coefficients are the parameters of a restricted model.  A level or a
    contrast is the same estimand as the one :class:`~cleverly.longitudinal.LTMLE` reports
    only when the model holds.

    Parameters
    ----------
    regimens : mapping, sequence, or None
        Static regimens, as for :class:`~cleverly.longitudinal.LTMLE`.  ``None`` reports the
        blips and the reference mean only.  A rule, a modified treatment policy or an incremental
        policy is refused.
    reference : str or None, default=None
        The regimen every contrast is taken against.  ``None`` takes the first.
    blip_features : mapping or None, default=None
        The features :math:`\\phi_t` of each node.  A key is a node counted from one or the
        treatment column.  A value lists terms.  A term is a column name, or a tuple of names
        for a product.  A blip may read baseline columns, earlier treatments and the
        time-varying covariates through its own node.  The intercept is always included.  A
        feature that reads a time-varying covariate allows the blips and ``ey_reference``
        only. Each ``treatment:level:feature`` must name one coefficient across all nodes.
        For example, rename column ``A:b`` to ``A-b`` if its level ``c`` would otherwise
        share a coefficient name with level ``b:c`` of ``A``.
    outcome_learner : learner or None, default=None
        The learner of :math:`q_t`.  ``None`` fits a Super Learner.
    treatment_learner : learner or None, default=None
        The learner of the treatment-side nuisances :math:`m_{j,t}`.  A target in {0, 1}
        takes this learner as a classifier.  ``None`` fits a Super Learner.
    regression_learner : learner or None, default=None
        The learner of every target outside {0, 1}: a continuous outcome, a dose, a product
        with a dose or with a continuous feature.  ``None`` takes ``outcome_learner``.  A
        binary outcome with a dose node or a continuous feature needs this setting when
        ``outcome_learner`` is a classifier.
    n_folds : int, default=10
        The outer folds, drawn over trajectories.  ``1`` fits in sample.  A cross-fitted fit
        that draws one split needs at least five realized folds: the row count and the cluster
        count cap a request, and a fit that realizes two to four folds is refused unless it
        combines at least eleven splits (``repeats``), because one split with that few folds
        gives intervals that under-cover.
    repeats : int, default=1
        The number of independent splits into folds to draw and combine.  Each split is a
        complete fit, nuisances included, at its own seed: ``random_state`` when ``repeats=1``,
        and otherwise seeds spawned from ``random_state``, or drawn fresh per split on an
        unseeded fit, which every learner of the split receives too.  Every reported estimate
        is the median over the splits on its inference scale, and its variance is the median
        rule of Chernozhukov et al. (2018, equation 3.14),
        :math:`\\operatorname{median}_r\\{\\hat\\sigma_r^2 + (\\hat t_r - \\tilde t)^2\\}`, so it
        carries the spread between splits that one split's standard error omits.  Each
        estimate's influence curve and degrees of freedom come from its own central split.
        A regimen contrast is computed in each split and then combined, and so is every
        :meth:`StructuralNestedMeanResult.contrast` and
        :meth:`StructuralNestedMeanResult.covariance`: the median of the per-split contrasts,
        not the contrast of the medians.  A fit that realizes two to four folds needs
        ``repeats >= 11``.  ``repeats=1`` is the one-split fit, bit for bit.  An in-sample fit
        has no split to draw, so ``n_folds=1`` takes only ``repeats=1``.  A drawn split is
        replaced by a fresh draw when its training rows cannot identify a blip, or when a
        nuisance learner raises a :class:`~cleverly.exceptions.DataError` while fitting on a
        fold's training rows (for example at separation).  The two share one pool of
        ``2 * repeats`` replacements, past which the last error is raised, and each split
        records its count of each kind (``fold_redraws``, ``learner_redraws``).  A data
        check (the cell rule, the declaration checks) is never redrawn, nor is the positivity
        check on a split's fitted equations, which fails the whole fit; a one-split fit
        replaces nothing.  For distinct partitions, the repeated-fit rows cover drawn
        two-fold fits with an odd number of at least 11 splits and at least 500 units
        when the other row conditions hold.  Each regimen mean and contrast needs its
        own validation check.  Copies of one partition keep the single-split labels.
    learner_folds : int, default=5
        The inner folds of a default Super Learner.
    positivity_margin : float, default=0.01
        The distance from 0 or 1 that the diagnostic share of extreme class probabilities
        counts, and the floor of the identification ratio below which the fit warns that a
        coefficient is weakly identified.  It truncates nothing, and it refuses nothing.  A
        feature whose rows never take some level of its node is refused before any learner, and
        so is a discrete node whose weakest cell contrast holds less information than
        :data:`CELL_INFORMATION_FLOOR`, which no setting lowers.  Below
        :data:`THIN_CELL_INFORMATION` the fit warns and names the estimates that rest on the
        cell, whatever this margin is.
    min_eigenvalue : float, default=1e-8
        The floor of the smallest standardized eigenvalue of each diagonal Jacobian block.
        A smaller block raises.
    alpha_sig : float, default=0.05
        The significance level of the intervals.
    simultaneous : bool, default=True
        Whether to report simultaneous bands.
    n_multiplier : int, default=10_000
        Multiplier draws of the bands.
    multiplier_kind : str, default="mammen"
        The multiplier law.
    band_scale : str, default="logit"
        The scale of the band of a bounded estimate
        (:func:`~cleverly.inference.simultaneous_bands`).
    band_reference : str, default="normal"
        ``"t"`` bands each estimate on its own Student t reference
        (:func:`~cleverly.inference.simultaneous_bands`).
    random_state : int or None, default=None
        The seed of the folds, the default learners and the bands.
    run_id : str or None, default=None
        A label for the provenance record.
    n_jobs : int, default=1
        How many folds of one nuisance regression are fitted at the same time, in worker
        processes; the regressions run one after another. Each worker holds its fold's training
        rows and learner, so memory grows with ``n_jobs``. With a thread count set
        (``threads_per_fit``, or :func:`cleverly.learners.set_thread_limit`), the result does
        not depend on ``n_jobs`` unless a learner sets its own thread count.
    threads_per_fit : int or None, default=None
        Native threads each nuisance-model fit may use (its BLAS, OpenMP and torch pools), in
        this process and in every job ``n_jobs`` starts. ``None`` keeps the setting in force:
        :func:`cleverly.learners.set_thread_limit`, or an enclosing
        :func:`cleverly.learners.thread_limit` block.
    keep_learners : bool, default=False
        Keep each fold's fitted nuisance learner on the result, as
        ``result.fitted_learners`` (:class:`~cleverly.learners.kept.FittedLearners`).
        Keeping changes no reported number.
    max_memory_bytes : int or None, default=None
        The memory budget of one fit, in bytes.  Before any learner the fit predicts its peak
        from the counts it fixes (units, nodes, history columns, blip coefficients, folds,
        repeats, regimens and the band) and raises
        :class:`~cleverly.longitudinal.LongitudinalMemoryError` when the prediction exceeds the
        budget.  ``None`` reads the memory available when the fit starts.  The prediction does
        not count a learner's own working memory beyond its design and predictions.
    msm : None
        Refused.  A working model over regimens is declared on ``LTMLE`` or ``SDR``.
    pseudo_learner : None
        Refused.  The estimator builds no pseudo-outcome.
    censoring_learner : None
        Refused.  The estimator fits an end-of-study outcome with no censoring.
    horizons : None
        Refused.  The outcome is one end-of-study value.
    **refused : Any
        A point-treatment keyword, refused by name.

    Raises
    ------
    CapabilityError
        When a refused setting is passed, with the reason code of the refusal.
    MethodConfigurationError
        When :meth:`fit` or :meth:`refit` realizes two to four outer folds and combines fewer
        than eleven splits.
    ValueError
        When ``repeats`` is not an integer of at least 1, or when ``repeats > 1`` with
        ``n_folds=1``.

    See Also
    --------
    snmm : The one-call form.
    cleverly.longitudinal.LTMLE : The nonparametric estimator of static regimen values.
    StructuralNestedMeanResult.check_model : The comparison with ``LTMLE``.

    Notes
    -----
    Each cross-fit builds the history :math:`H_t` for the rows it asks for, so a fit holds one
    node's history at a time rather than one design per node.  Building the rows on demand
    gathers them from the baseline and the time-varying blocks, which made a fit 1.5 to 1.8
    times slower than holding every history at 100,000 rows by 100 covariates.

    A unit pulls the linear fit toward itself, so its residual is too small by its own leverage.
    The reported curves undo that pull exactly for noise with one covariance of the node
    residuals in every row and no correlation between rows, whatever the weights are: a root of
    the unit's leverage scales its scores (a cluster's, with ``id=``).  The correction vanishes
    with ``n`` where every cell holds many rows.  A fit in which one row or cluster alone
    identifies a blip is refused.  ``result.psi_curve`` is the curve without the correction.

    Each estimate counts the rows that decide it, or the clusters with ``id=``.  Under 40 its
    interval reads a Student t at that count less one, or at a smaller reference of the fit or
    the curve.  It reports no interval (``few_deciding_units_plugin``) in three cases: under 3
    units decide it, less than half an event lies behind it, or cells whose outcome never varies
    hold more than 10% of its working variance.  Its interval needs caution
    (``sparse_arm_plugin``) when such cells hold 1% to 10%.  With a binary outcome or unequal
    weights it also needs caution when fewer than 24 rows decide it, or 40 with ``n_folds=1``.

    Examples
    --------
    >>> from cleverly.datasets import make_longitudinal
    >>> from cleverly.learners import GLM
    >>> from cleverly.longitudinal import StructuralNestedMean
    >>> frame, _ = make_longitudinal(n=300, seed=0, censoring=False)
    >>> result = StructuralNestedMean(
    ...     {"always": 1, "never": 0},
    ...     outcome_learner=GLM(family="binomial"),
    ...     treatment_learner=GLM(family="binomial"),
    ...     n_folds=5,
    ...     random_state=0,
    ... ).fit(
    ...     frame,
    ...     outcome="Y",
    ...     treatment=["A1", "A2"],
    ...     baseline=["W1", "W2"],
    ...     time_varying=[[], ["L2"]],
    ... )
    >>> sorted(result)  # doctest: +NORMALIZE_WHITESPACE
    ['ate_regimen[never vs always]', 'blip[A1:1.0:intercept]', 'blip[A2:1.0:intercept]',
     'ey_reference', 'ey_regimen[always]', 'ey_regimen[never]']
    """

    #: The outer splits that a refit uses instead of drawing them (:meth:`refit`).
    _frozen_folds: tuple[Folds, ...] | None = None
    #: The seed of each of a refit's splits and default learners, in place of the drawn seeds.
    _frozen_seeds: tuple[int | None, ...] | None = None
    #: Whether a refit's frozen splits skip the fold floor: set only for the splits of a fit
    #: that a refuter slices (:class:`_FitSplits`).
    _exempt_fold_floor: bool = False
    #: Where the fit's splits come from, as the support key reads it: ``"frozen"`` for a
    #: refit on user ``frozen_folds`` (or a refuter's slice of such a fit), else ``"drawn"``.
    _split_source: Literal["drawn", "frozen"] = "drawn"

    def __init__(
        self,
        regimens: Any = None,
        *,
        reference: str | None = None,
        blip_features: Mapping[Any, Any] | None = None,
        outcome_learner: Learner | None = None,
        treatment_learner: Learner | None = None,
        regression_learner: Learner | None = None,
        n_folds: int = 10,
        repeats: int = 1,
        learner_folds: int = 5,
        positivity_margin: float = 0.01,
        min_eigenvalue: float = DEFAULT_MIN_EIGENVALUE,
        alpha_sig: float = 0.05,
        simultaneous: bool = True,
        n_multiplier: int = DEFAULT_N_REPLICATES,
        multiplier_kind: str = DEFAULT_KIND,
        band_scale: str = DEFAULT_BAND_SCALE,
        band_reference: str = DEFAULT_BAND_REFERENCE,
        random_state: int | None = None,
        run_id: str | None = None,
        n_jobs: int = 1,
        threads_per_fit: int | None = None,
        keep_learners: bool = False,
        max_memory_bytes: int | None = None,
        msm: Any = None,
        pseudo_learner: Any = None,
        censoring_learner: Any = None,
        horizons: Any = None,
        **refused: Any,
    ) -> None:
        refuse_unsupported(refused, where="StructuralNestedMean")
        if msm is not None:
            raise CapabilityError.from_refusal(_MSM_REFUSAL)
        for name, value in (
            ("pseudo_learner", pseudo_learner),
            ("censoring_learner", censoring_learner),
            ("horizons", horizons),
        ):
            if value is not None:
                reasons = {
                    "pseudo_learner": "builds no pseudo-outcome, so it has no learner for one",
                    "censoring_learner": "fits an end-of-study outcome with no censoring",
                    "horizons": "fits one end-of-study outcome",
                }
                raise _invalid(
                    f"StructuralNestedMean {reasons[name]}, so {name}= has nothing to set"
                )
        _validate_learner(outcome_learner, "outcome_learner")
        _validate_learner(treatment_learner, "treatment_learner")
        _validate_learner(regression_learner, "regression_learner")
        if not 0.0 < alpha_sig < 0.5:
            raise ValueError(f"alpha_sig must lie in (0, 0.5); got {alpha_sig}")
        check_band_draws(n_multiplier, alpha_sig, draws="n_multiplier", level="alpha_sig")
        if n_folds < 1:
            raise ValueError(f"n_folds must be at least 1; got {n_folds}")
        if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
            raise ValueError(f"repeats must be an integer of at least 1; got {repeats!r}")
        if repeats > 1 and n_folds <= 1:
            raise ValueError(
                f"repeats={repeats} draws the split into folds again, and n_folds=1 fits in "
                "sample, so there is no split to draw. Pass n_folds > 1 to combine several "
                "cross-fitted splits, or repeats=1 to fit in sample."
            )
        if not 0.0 < positivity_margin < 0.5:
            raise ValueError(f"positivity_margin must lie in (0, 0.5); got {positivity_margin}")
        if not min_eigenvalue >= 0.0:
            raise ValueError(f"min_eigenvalue must not be negative; got {min_eigenvalue}")
        self.regimens = regimens
        self.reference = reference
        self.blip_features = blip_features
        self.outcome_learner = outcome_learner
        self.treatment_learner = treatment_learner
        self.regression_learner = regression_learner
        self.n_folds = n_folds
        self.repeats = int(repeats)
        self.learner_folds = learner_folds
        self.positivity_margin = positivity_margin
        self.min_eigenvalue = min_eigenvalue
        self.alpha_sig = alpha_sig
        self.simultaneous = simultaneous
        self.n_multiplier = n_multiplier
        self.multiplier_kind = multiplier_kind
        self.band_scale = band_scale
        self.band_reference = band_reference
        check_band_reference(band_reference)
        self.random_state = random_state
        self.run_id = run_id
        self.n_jobs = n_jobs
        self.threads_per_fit = check_threads_per_fit(threads_per_fit)
        self.keep_learners = check_keep_learners(keep_learners)
        self.max_memory_bytes = check_max_memory_bytes(max_memory_bytes)

    # ------------------------------------------------------------------ fit

    @fits_a_copy
    @records_fit
    @keeps_learners
    @carries_threads
    @cost_checked()
    def fit(
        self,
        data: Any,
        *,
        outcome: str | Sequence[str] | Mapping[str, Sequence[str]] | Repeated | None = None,
        treatment: str | Sequence[str] | None = None,
        baseline: Sequence[str] | None = None,
        time_varying: Sequence[Sequence[str]] | None = None,
        censoring: Sequence[str] | None = None,
        id: str | None = None,
        weights: str | None = None,
        weights_type: str = "probability",
        weights_estimated: bool = False,
        family: str = "auto",
        continuous_treatment: Sequence[str] = (),
        **refused: Any,
    ) -> StructuralNestedMeanResult:
        """Fit on a wide dataframe, or on an already-built :class:`LongitudinalData`.

        The columns are read as :meth:`cleverly.longitudinal.LTMLE.fit` reads them.  The
        design must hold one end-of-study outcome and no censoring.  ``weights=`` names known
        observation weights: every nuisance is fitted with them, every mean is weighted, and
        the curve carries the weight of its row.  ``id=`` names a cluster column: the folds
        hold whole clusters and the variance sums the curve within a cluster.

        Parameters
        ----------
        data : DataFrame or LongitudinalData
            One wide frame, or a container that has already read the columns.
        outcome : str or None
            The end-of-study outcome column.
        treatment : str, sequence of str, or None
            The treatment column of each node, in time order.
        baseline : sequence of str or None
            The covariates measured before any treatment.
        time_varying : sequence of sequence of str or None
            The covariates measured before the treatment of each node.
        censoring : sequence of str or None
            Refused when it names a column.
        id : str or None
            A cluster column.
        weights : str or None
            A column of known observation weights.
        weights_type : str
            How to read ``weights``.
        weights_estimated : bool
            Declare that the weights came out of a fitted model.  The fit then takes the
            ``estimated_weight_plugin`` status.
        family : {"auto", "binomial", "gaussian"}
            The outcome family.
        continuous_treatment : sequence of str
            The treatment columns that hold a dose.  A dose enters the blip linearly, and the
            reference dose 0 must lie in the observed range.
        **refused : Any
            A point-treatment keyword, refused by name.

        Returns
        -------
        StructuralNestedMeanResult
            The blips, the reference mean, and the declared regimen means and contrasts.
        """
        if refused.pop("eliminate", None):
            # Eliminating a competing cause declares a survival estimand, which this
            # estimator does not fit.
            raise CapabilityError.from_refusal(_SURVIVAL_REFUSAL)
        refuse_unsupported(refused, where="StructuralNestedMean.fit")
        from .estimator import _SequentialEstimator

        prepared = _SequentialEstimator._prepare(
            data,
            outcome=outcome,
            treatment=treatment,
            baseline=baseline,
            time_varying=time_varying,
            censoring=censoring,
            id=id,
            weights=weights,
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            family=family,
            continuous_treatment=continuous_treatment,
        )
        self._refuse_design(prepared)
        self._refuse_classifier_regression(prepared)
        nodes = _parse_blip_features(prepared, self.blip_features)
        _check_blip_names(nodes)
        regimens = _static_regimens(self.regimens, prepared)
        reads_covariates = _reads_covariate(nodes)
        if regimens and reads_covariates:
            raise CapabilityError.from_refusal(_COVARIATE_FEATURE_REFUSAL)
        reference = self._reference(regimens)
        self._refuse_reference_dose(prepared)
        _refuse_unsupported_levels(prepared, nodes)
        _refuse_weak_cells(prepared, nodes)
        draws, replacements, available = self._draws(prepared, nodes)
        taken = {_partition(folds) for folds, _, _ in draws}
        # No refusal of this estimator is a composition that the code computes and no study
        # covers, so the classification carries no condition: the label rests on the rows.
        # A replacement split never repeats a kept partition, so the distinct count read here
        # holds after any learner redraw below.
        classification = classify_structural_fit(
            self,
            prepared,
            source="StructuralNestedMean.fit",
            cross_fitted=not draws[0][0].is_single,
            has_regimens=bool(regimens),
            covariate_features=reads_covariates,
            outer_folds=min(folds.n_folds for folds, _, _ in draws),
            distinct_splits=len(taken),
            combined_splits=len(draws),
            split_source=self._split_source,
        )
        # Before any learner, and after every refusal: the predicted peak of the whole call
        # against the budget (X141 part 3).
        _structural_memory.check_structural(
            self.max_memory_bytes,
            self._memory_counts(prepared, nodes, regimens, len(draws), draws[0][0].n_folds),
        )
        limiting = _limiting_rows(prepared, nodes)
        targets = _regimen_targets(prepared, regimens, reference)
        parts: list[StructuralRepeat] = []
        statuses: list[InferenceStatus] = []
        kinds: dict[str, str] = {}
        for folds, seed, fold_redraws in draws:
            learner_redraws = 0
            while True:
                try:
                    fitted = self._fit_draw(
                        prepared, nodes, regimens, reference, folds, seed, classification, limiting
                    )
                    break
                except _SplitLearnerError as error:
                    # A learner that fails on this split's training rows is a property of the
                    # split, not of the data: a repeated fit draws the split again from the
                    # pool the training-fold check draws from.  A one-split fit, a frozen
                    # refit, or an exhausted pool raises the learner's error.
                    replacement = self._replacement_split(
                        prepared, nodes, len(draws), replacements, taken, available
                    )
                    if replacement is None:
                        cause = error.__cause__
                        if isinstance(cause, DataError):
                            raise cause from cause.__cause__
                        raise
                    folds, seed, extra = replacement
                    taken.add(_partition(folds))
                    fold_redraws += extra
                    learner_redraws += 1
            part, kinds, status = fitted
            # Cluster restamping has now set or withheld each interval.
            _check_regimens(part.estimates, targets)
            parts.append(replace(part, fold_redraws=fold_redraws, learner_redraws=learner_redraws))
            statuses.append(status)
        repeated = len(parts) > 1
        diagnostics = _combined_diagnostics([part.structural_diagnostics for part in parts])
        _warn_weak_identification(nodes, diagnostics.identification_ratio, self.positivity_margin)
        # One draw passes through both unchanged, so ``repeats=1`` is the one-split fit.
        estimates = median_estimates(with_precedent_status([part.estimates for part in parts]))
        _check_regimens(estimates, targets)
        estimates = _labelled(estimates, [part.reference_design for part in parts])
        status = precedent_status(statuses)
        _warn_thin_cell(
            diagnostics.limiting_cell,
            estimates,
            clustered=_is_clustered(prepared),
        )
        _warn_statuses(estimates)
        multiplier_seed = self._multiplier_seed(len(parts))
        config = StructuralConfig(
            n_times=prepared.n_times,
            treatment_names=tuple(prepared.treatment_names),
            nodes=nodes,
            regimens=tuple((r.label, r.values) for r in regimens),
            reference=None if reference is None else reference.label,
            n_folds=parts[0].folds.n_folds,
            min_eigenvalue=self.min_eigenvalue,
            positivity_margin=self.positivity_margin,
            alpha_sig=self.alpha_sig,
            family=prepared.family,
            random_state=self.random_state,
            reads_covariates=reads_covariates,
            support_key=None if classification is None else classification.key,
            fit_seed=None if repeated else parts[0].seed,
            repeats=len(parts),
            multiplier_seed=multiplier_seed,
            split_source=self._split_source,
        )
        if repeated:
            coefficients, psi_curve = _median_coefficients(nodes, estimates, parts)
        else:
            coefficients, psi_curve = parts[0].coefficients, parts[0].psi_curve
        result = StructuralNestedMeanResult(
            estimates=estimates,
            kinds=kinds,
            coefficients=coefficients,
            psi_curve=psi_curve,
            data=prepared,
            config=config,
            _repeats=tuple(parts),
            provenance=self._provenance(prepared, [part.folds for part in parts]),
            simultaneous=self._bands(
                estimates,
                kinds,
                prepared,
                status,
                classification,
                per_draw=[part.estimates for part in parts],
                multiplier_seed=multiplier_seed,
            ),
            structural_diagnostics=diagnostics,
            static_regimens=regimens,
            estimator=self._template(),
            label=SNMM_LABEL,
        )
        record_fit(classification, result, source="StructuralNestedMean.fit")
        return result

    # -------------------------------------------------------------- internals

    def _template(self) -> StructuralNestedMean:
        """The settings a result keeps: a copy that holds no frozen split or seed."""
        template = copy.copy(self)
        template._frozen_folds = None
        template._frozen_seeds = None
        template._exempt_fold_floor = False
        template._split_source = "drawn"
        return template

    def _memory_counts(
        self,
        data: LongitudinalData,
        nodes: Sequence[_Node],
        regimens: Sequence[_StaticRegimen],
        repeats: int,
        folds: int,
    ) -> _structural_memory.StructuralCounts:
        """The counts the memory guard and the planned-fit preview read."""
        return _structural_memory.structural_counts(
            data,
            nodes,
            folds=folds,
            repeats=repeats,
            regimens=len(regimens),
            simultaneous=self.simultaneous,
            n_multiplier=self.n_multiplier,
            jobs=_memory_guard.effective_jobs(self.n_jobs),
        )

    def _fit_draw(
        self,
        data: LongitudinalData,
        nodes: Sequence[_Node],
        regimens: Sequence[_StaticRegimen],
        reference: _StaticRegimen | None,
        folds: Folds,
        seed: int,
        classification: Classification | None,
        limiting: Sequence[_LimitingRows | None],
    ) -> tuple[StructuralRepeat, dict[str, str], InferenceStatus]:
        """Fit one split: its nuisances, its g-estimating equations and its estimates.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        nodes : sequence of _Node
            The blip layout of each node.
        regimens : sequence of _StaticRegimen
            The declared static regimens.
        reference : _StaticRegimen or None
            The regimen every contrast is taken against.
        folds : Folds
            The split, already checked.
        seed : int
            The seed of the split's default learners.
        classification : Classification or None
            The fit's classification, which stamps each estimate's support record.
        limiting : sequence of _LimitingRows or None
            The least-informed cell of each node and its rows.

        Returns
        -------
        tuple
            The draw's record, the kind of each reported name, and the draw's fit status.
        """
        learners = _Learners(
            self.outcome_learner,
            self.treatment_learner,
            learner_folds=self.learner_folds,
            random_state=seed,
            regression=self.regression_learner,
        )
        # One fit's scope: the panel's finite-block flags are scanned once for all its history
        # fills (``LongitudinalData._finite_covariates``).
        with keeping_draw(folds, self) as kept, fit_cache():
            nuisances = _fit_nuisances(data, nodes, learners, folds, self.n_jobs)
        stage = _build_stage(data, nodes, nuisances)
        status = _status(
            data,
            folds,
            parametric=all(isinstance(learner, GLM) for learner in learners.used),
        )
        eigenvalues = self._check_positivity(nodes, stage, data)
        # A status that withholds the interval keeps the first-order curve as its diagnostic.
        correct = supplies_inference(status)
        shares = largest_shares(_leverage(stage, data.weights, data.cluster))
        if correct:
            _refuse_sole_unit(shares, clustered=data.cluster is not None)
        ratios = _identification_ratios(nodes, stage, data)
        solution = _solve(
            stage,
            data.weights,
            correct=correct,
            cluster=data.cluster,
            centring=data.weights if data.is_weighted else None,
        )
        estimates, kinds, pure_curves, design = self._estimates(
            data,
            nodes,
            regimens,
            reference,
            stage,
            solution,
            status,
            classification,
            cross_fitted=not folds.is_single,
        )
        diagnostics = StructuralDiagnostics(
            smallest_eigenvalue=tuple(eigenvalues),
            extreme_share=tuple(
                _extreme_share(nuisances.own[node.time - 1], data.weights, self.positivity_margin)
                for node in nodes
            ),
            n_constant_fits=nuisances.n_constant,
            learner_diagnostics=tuple(nuisances.diagnostics),
            class_probabilities=tuple(nuisances.own[node.time - 1] for node in nodes),
            identification_ratio=ratios,
            limiting_cell=tuple(
                None if rows is None else rows.cell(estimates, data.cluster) for rows in limiting
            ),
            largest_share=shares,
        )
        part = StructuralRepeat(
            folds=folds,
            seed=seed,
            estimates=estimates,
            coefficients=tuple(
                solution.psi[node.time - 1].reshape(node.p, node.d) for node in nodes
            ),
            psi_curve=solution.psi_curve,
            pure_curves=pure_curves,
            structural_diagnostics=diagnostics,
            fitted_learners=None if kept is None else kept.learners,
            reference_design=design,
        )
        return part, kinds, status

    def _refuse_classifier_regression(self, data: LongitudinalData) -> None:
        """Refuse a classifier as the regression of a non-binomial outcome, before any learner.

        A non-binomial outcome is regressed with ``regression_learner``, which defaults to
        ``outcome_learner``; a classifier there returns class labels from ``predict()``.  On a
        binary outcome a dose or continuous-feature target is checked when its regression
        learner is resolved (``_Learners.get``).

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        """
        if self.regression_learner is not None:
            refuse_classifier_outcome(
                self.regression_learner, data.family, slot="regression_learner"
            )
        else:
            refuse_classifier_outcome(self.outcome_learner, data.family)

    @staticmethod
    def _refuse_design(data: LongitudinalData) -> None:
        if data.replicates is not None:
            # A structural nested mean is not a TMLE: no replicate variance is read (X2).
            raise CapabilityError.from_refusal(baseline_refusal("StructuralNestedMean"))
        if data.is_competing:
            raise CapabilityError.from_refusal(_SURVIVAL_REFUSAL)
        if data.is_survival:
            raise CapabilityError.from_refusal(_SURVIVAL_REFUSAL)
        if data.is_repeated:
            raise CapabilityError.from_refusal(_REPEATED_REFUSAL)
        if data.censoring_names or data.has_censoring:
            raise CapabilityError.from_refusal(_CENSORING_REFUSAL)
        if data.treatment_held:
            raise CapabilityError.from_refusal(_HELD_REFUSAL)
        if data.known_mechanisms is not None:
            raise CapabilityError.from_refusal(_KNOWN_MECHANISM_REFUSAL)
        if data.markov_order is not None:
            raise CapabilityError.from_refusal(_MARKOV_REFUSAL)
        if data.has_mixed_node:
            raise CapabilityError.from_refusal(_mixed_refusal(data))

    def _reference(self, regimens: Sequence[_StaticRegimen]) -> _StaticRegimen | None:
        if not regimens:
            if self.reference is not None:
                raise _invalid("reference= names a regimen, and no regimen is declared")
            return None
        if self.reference is None:
            return regimens[0]
        for regimen in regimens:
            if regimen.label == self.reference:
                return regimen
        raise KeyError(
            f"reference={self.reference!r} is not one of the declared regimens "
            f"{[regimen.label for regimen in regimens]}"
        )

    @staticmethod
    def _refuse_reference_dose(data: LongitudinalData) -> None:
        """The reference dose 0 of a continuous node must lie in the observed range."""
        for node in range(1, data.n_times + 1):
            if not _is_dose(data, node):
                continue
            observed = np.asarray(data.node_codes(node), dtype=float)
            low, high = float(np.nanmin(observed)), float(np.nanmax(observed))
            if not low <= 0.0 <= high:
                raise _invalid(
                    f"the dose at node {node} ({data.treatment_names[node - 1]}) has the "
                    f"observed range [{low:g}, {high:g}], which excludes the reference dose "
                    "0. The blip is the effect of a dose against dose 0, and E[Y(0)] sets "
                    "every dose to 0",
                    alternative="Center the dose so that the reference lies in the range.",
                )

    def _planned_seeds(self, count: int) -> list[int]:
        """The seed of each of ``count`` splits, before any frozen seed or replacement.

        One split takes ``random_state``, or a drawn seed on an unseeded fit, which the result
        records so a refutation can rerun the fit under the same split and learner seeds.
        Several take the seeds of ``CrossFitPlan(random_state=..., repeats=count).seeds()``,
        spawned from ``random_state``, with each ``None`` replaced by a drawn seed.
        """
        if count == 1:
            return [_fresh_seed() if self.random_state is None else int(self.random_state)]
        planned = CrossFitPlan(
            n_folds=self.n_folds,
            learner_folds=self.learner_folds,
            random_state=self.random_state,
            repeats=count,
        ).seeds()
        return [_fresh_seed() if seed is None else int(seed) for seed in planned]

    def _replacement_seeds(self, count: int, used: Sequence[int]) -> Iterator[int]:
        """The seeds of the splits that replace drawn ones a repeated fit cannot use.

        A seeded fit spawns them from ``random_state`` and :data:`_REDRAW_ENTROPY`, so it
        replaces the same splits on every run.  An unseeded fit draws each one fresh.  No seed
        repeats one in ``used``, the fit's planned seeds, or an earlier replacement, so no
        replacement duplicates a split the fit already holds.
        """
        extra = (_REDRAW_FACTOR - 1) * count
        seen = {int(seed) for seed in used}
        if self.random_state is None:
            for _ in range(extra):
                seed = _fresh_seed()
                while seed in seen:
                    seed = _fresh_seed()
                seen.add(seed)
                yield seed
            return
        # A longer ``generate_state`` extends the same stream, so the margin moves no seed
        # that does not collide.
        state = np.random.SeedSequence([int(self.random_state), _REDRAW_ENTROPY])
        yielded = 0
        for value in state.generate_state(2 * extra + len(seen)):
            seed = int(value) % (2**31 - 1)
            if seed in seen:
                continue
            seen.add(seed)
            yield seed
            yielded += 1
            if yielded == extra:
                return

    def _multiplier_seed(self, count: int) -> int | None:
        """The seed of the multiplier draws of every split's band on a repeated fit."""
        if count == 1:
            return None
        return _fresh_seed() if self.random_state is None else int(self.random_state)

    def _folds(self, data: LongitudinalData, seed: int) -> Folds:
        """One draw of the outer split at ``seed``, or the in-sample single fold."""
        if self.n_folds <= 1:
            return Folds.single(data.n)
        return random_partition(data.n, self.n_folds, cluster=data.cluster, seed=seed)

    def _draw_count(self) -> int:
        """How many splits the fit combines: one per frozen entry, else ``repeats``."""
        if self._frozen_folds is not None:
            return len(self._frozen_folds)
        if self._frozen_seeds is not None:
            return len(self._frozen_seeds)
        return int(self.repeats)

    def _draws(
        self, data: LongitudinalData, nodes: Sequence[_Node]
    ) -> tuple[list[tuple[Folds, int, int]], Iterator[int], int]:
        """Every split of the fit, its seed, and how many drawn splits it replaced.

        Each split passes the few-fold rule (:func:`_refuse_few_fold_split`), the cluster
        integrity check and the training-fold check before any learner.  A frozen split or a
        frozen seed is used as given, so a refit reproduces the fit.  On a repeated fit that
        draws its splits, a split whose training rows cannot identify a blip, or that holds out
        the same groups of rows as an earlier split (:func:`_partition`), is replaced by the
        next seed of :meth:`_replacement_seeds`, up to :data:`_REDRAW_FACTOR` times ``repeats``
        draws in all; past that, the refusal of the last draw is raised.  A repeat is kept only
        when the data admit no other partition, or when the pool is spent at five folds or
        more, where one split is valid on its own.  A one-split fit replaces nothing.  The
        seeds left in the pool serve the splits whose nuisance learner fails later
        (:meth:`_replacement_split`).

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        nodes : sequence of _Node
            The blip layout of each node.

        Returns
        -------
        list of tuple
            ``(folds, seed, fold_redraws)`` per split, in draw order.
        iterator of int
            The replacement seeds the splits left in the pool, which a split whose learner
            fails draws from (:meth:`_replacement_split`); empty when the fit replaces nothing.
        int
            The number of distinct partitions the drawn splits admit (:func:`_partition_count`).

        Raises
        ------
        ValueError
            When ``frozen_folds`` and ``frozen_seeds`` hold different counts, or a frozen split
            labels another number of rows than ``data`` holds.
        MethodConfigurationError
            When a split realizes two to four folds and the fit combines fewer than
            :data:`_MIN_REPEATS` distinct splits: too few splits, frozen splits of which two
            are one partition, or units that cannot supply enough distinct splits.
        DataError
            When the training rows of a split cannot identify a blip and no replacement is
            left.
        """
        frozen_folds = self._frozen_folds
        frozen_seeds = self._frozen_seeds
        count = self._draw_count()
        if (
            frozen_folds is not None
            and frozen_seeds is not None
            and len(frozen_seeds) != len(frozen_folds)
        ):
            raise ValueError(
                "frozen_seeds must hold one seed per frozen split; "
                f"got {len(frozen_seeds)} for {len(frozen_folds)} split(s)"
            )
        seeds = self._planned_seeds(count)
        if frozen_seeds is not None:
            seeds = [
                planned if given is None else int(given)
                for planned, given in zip(seeds, frozen_seeds, strict=True)
            ]
        available = 1
        if frozen_folds is None and not self._exempt_fold_floor:
            available = _refuse_short_partitions(data, self.n_folds, count)
        replaceable = count > 1 and frozen_folds is None and frozen_seeds is None
        # One pool serves every split, so a split that needs several replacements can use up
        # draws another split would have had; each split's result records its own redraws.
        replacements = self._replacement_seeds(count, seeds) if replaceable else iter(())
        draws: list[tuple[Folds, int, int]] = []
        taken: set[bytes] = set()
        for index, seed in enumerate(seeds):
            redraws = 0
            while True:
                if frozen_folds is not None:
                    folds = frozen_folds[index]
                    if folds.n != data.n:
                        raise ValueError(
                            f"a frozen split labels {folds.n} rows and the refit has {data.n}"
                        )
                else:
                    folds = self._folds(data, seed)
                if not self._exempt_fold_floor:
                    _refuse_few_fold_split(folds, count)
                check_integrity(folds, cluster=data.cluster)
                if replaceable and _repeats_partition(folds, taken, available):
                    # A split that holds out the same rows as a kept one is that split: the
                    # median would count it twice and carry less spread than it reports.
                    replacement = next(replacements, None)
                    if replacement is not None:
                        seed = replacement
                        redraws += 1
                        continue
                    if _few_folds(folds):
                        raise _too_few_partitions(data, folds.n_folds, count, distinct=len(taken))
                try:
                    _refuse_unidentified_training_folds(data, nodes, folds)
                except DataError:
                    replacement = next(replacements, None)
                    if replacement is None:
                        raise
                    seed = replacement
                    redraws += 1
                    continue
                break
            taken.add(_partition(folds))
            draws.append((folds, seed, redraws))
        if not self._exempt_fold_floor:
            _refuse_repeated_partitions([folds for folds, _, _ in draws])
        return draws, replacements, available

    def _replacement_split(
        self,
        data: LongitudinalData,
        nodes: Sequence[_Node],
        count: int,
        replacements: Iterator[int],
        taken: set[bytes],
        available: int,
    ) -> tuple[Folds, int, int] | None:
        """The next split of the pool that passes the checks, its seed and the draws it skipped.

        A repeated fit replaces a split whose nuisance learner raised a
        :class:`~cleverly.exceptions.DataError` on its training rows with the next seed of
        :meth:`_replacement_seeds`, the pool the training-fold check draws from, so the fit
        still makes at most :data:`_REDRAW_FACTOR` times ``repeats`` draws.  A drawn
        replacement that fails the training-fold check, or that holds out the same groups of
        rows as a split in ``taken`` (:func:`_repeats_partition`), is skipped and counted.
        ``None`` when the pool is spent (a one-split fit and a frozen refit hold an empty
        pool).

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        nodes : sequence of _Node
            The blip layout of each node.
        count : int
            How many splits the fit combines.
        replacements : iterator of int
            The pool's remaining seeds.
        taken : set of bytes
            The partitions of every split the fit has drawn (:func:`_partition`).
        available : int
            How many distinct partitions the data admit (:func:`_partition_count`).

        Returns
        -------
        tuple or None
            ``(folds, seed, fold_redraws)``, or ``None``.
        """
        skipped = 0
        for seed in replacements:
            folds = self._folds(data, seed)
            if not self._exempt_fold_floor:
                _refuse_few_fold_split(folds, count)
            check_integrity(folds, cluster=data.cluster)
            if _repeats_partition(folds, taken, available):
                skipped += 1
                continue
            try:
                _refuse_unidentified_training_folds(data, nodes, folds)
            except DataError:
                skipped += 1
                continue
            return folds, seed, skipped
        return None

    def _preflight_policies(self, prepared: LongitudinalData) -> None:
        """Run the declaration checks of :meth:`fit` on ``prepared``, fitting nothing.

        The band-rank placebo of :func:`cleverly.validation.refute` calls this on each placebo
        panel before any refit. A placebo dose moves the observed range of a node, so a static
        dose or the reference dose 0 that lay inside the range of the fit can lie outside the
        range of a placebo panel. The checks are the declaration checks :meth:`fit` runs on the
        prepared panel, plus the learner-free data checks on its levels and cells (the per-feature
        count, the cell rule and the cell information floor). The training-fold check needs the
        refit's split and runs in the refit.

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.

        Raises
        ------
        CapabilityError
            If a static dose or the reference dose lies outside a node's observed range, or
            if the design is one this estimator refuses.
        DataError
            If a static regimen assigns a value that is not a dose or a level, or if the panel's
            levels or cells do not identify the blip or carry too little information.
        """
        self._refuse_design(prepared)
        self._refuse_classifier_regression(prepared)
        nodes = _parse_blip_features(prepared, self.blip_features)
        _check_blip_names(nodes)
        _refuse_unsupported_levels(prepared, nodes)
        _refuse_weak_cells(prepared, nodes)
        _static_regimens(self.regimens, prepared)
        self._refuse_reference_dose(prepared)

    @carries_threads
    @nested
    def refit(
        self,
        data: LongitudinalData,
        *,
        random_state: int | None = None,
        frozen_folds: Sequence[Folds] | None = None,
        frozen_seeds: Sequence[int | None] | None = None,
    ) -> StructuralNestedMeanResult:
        """Run the whole fit again, nuisances included, on a prepared container.

        :func:`cleverly.validation.refute` calls this on a structural result. It changes a
        column, draws units, or appends a covariate, and then refits. The estimator is not
        modified: every setting applies to a copy, and the copy builds no simultaneous band.

        Parameters
        ----------
        data : LongitudinalData
            The prepared container to fit, usually ``result.data`` with one array changed.
        random_state : int or None
            Seed of the refit's split and default learners. ``None`` keeps this estimator's
            own.
        frozen_folds : sequence of Folds or None
            The realized outer splits, for the rows of ``data``, one per split the refit
            combines: one entry refits one split, and ``R`` entries refit ``R`` splits, as
            ``[repeat.folds for repeat in result.repeats]`` gives them.  ``None`` draws the
            splits as usual.
        frozen_seeds : sequence of int or None
            The seed of each split, in place of the drawn seeds, for its outer split and for
            every learner the estimator seeds in it.  With ``frozen_folds`` it holds as many
            entries.  Given ``[repeat.seed for repeat in result.repeats]``, a refit on data
            with the same row count draws the original splits and the original learner seeds.
            A ``None`` entry takes the split's planned seed.

        Returns
        -------
        StructuralNestedMeanResult
            The result of the whole fit on ``data``.

        Raises
        ------
        ValueError
            When ``frozen_folds`` or ``frozen_seeds`` is empty, when both are given with
            different counts, or when a frozen split labels another number of rows than
            ``data`` holds.
        MethodConfigurationError
            When a frozen or a drawn split cross-fits with two to four folds and the refit
            combines fewer than eleven distinct splits: two frozen splits that hold out the
            same groups of rows are one split, whatever their fold labels.  Also when
            ``frozen_seeds`` repeats a seed without ``frozen_folds``.  The splits of a fit that
            :func:`cleverly.validation.refute` slices to a subset or a resample are exempt:
            the refit measures that fit, which met the floor.
        """
        settings = self._refit_settings(random_state, frozen_folds, frozen_seeds)
        with _suppressed():
            # A refit on a perturbed panel repeats the original fit's status warnings.
            return settings.fit(data)

    def _refit_settings(
        self,
        random_state: int | None,
        frozen_folds: Sequence[Folds] | None,
        frozen_seeds: Sequence[int | None] | None,
    ) -> StructuralNestedMean:
        """The configured copy :meth:`refit` fits."""
        settings = copy.copy(self)
        settings.simultaneous = False
        # A refit is not the reported fit: it keeps no learners.
        settings.keep_learners = False
        if random_state is not None:
            settings.random_state = int(random_state)
        if frozen_folds is not None:
            folds = tuple(frozen_folds)
            if not folds:
                raise ValueError("frozen_folds must hold at least one split")
            # A refuter's slice of a fit's own splits measures that fit, which met the floor.
            settings._exempt_fold_floor = isinstance(frozen_folds, _FitSplits)
            settings._split_source = (
                "drawn"
                if isinstance(frozen_folds, _FitSplits) and frozen_folds.source == "drawn"
                else "frozen"
            )
            if not settings._exempt_fold_floor:
                for split in folds:
                    _refuse_few_fold_split(split, len(folds))
                _refuse_repeated_partitions(folds)
            settings._frozen_folds = folds
            settings.repeats = len(folds)
        if frozen_seeds is not None:
            seeds = tuple(None if seed is None else int(seed) for seed in frozen_seeds)
            if not seeds:
                raise ValueError("frozen_seeds must hold at least one seed")
            if frozen_folds is not None and len(seeds) != len(tuple(frozen_folds)):
                raise ValueError(
                    "frozen_seeds must hold one seed per frozen split; "
                    f"got {len(seeds)} for {len(tuple(frozen_folds))} split(s)"
                )
            if frozen_folds is None:
                refuse_repeated_seeds(seeds)
            settings._frozen_seeds = seeds
            settings.repeats = len(seeds)
        return settings

    def _planned_fits(
        self,
        data: Any,
        *,
        outcome: str | Sequence[str] | Mapping[str, Sequence[str]] | Repeated | None = None,
        treatment: str | Sequence[str] | None = None,
        baseline: Sequence[str] | None = None,
        time_varying: Sequence[Sequence[str]] | None = None,
        censoring: Sequence[str] | None = None,
        id: str | None = None,
        weights: str | None = None,
        weights_type: str = "probability",
        weights_estimated: bool = False,
        family: str = "auto",
        continuous_treatment: Sequence[str] = (),
        nominal: bool = False,
        **refused: Any,
    ) -> PlannedFits:
        """The learner fits :meth:`fit` would make on the same arguments, counted unfitted.

        Takes :meth:`fit`'s arguments and runs its checks before the first learner. Per node
        ``t`` the fit cross-fits one outcome regression and one regression for each distinct
        target of the treatment means :math:`m_{j,t}`, ``j >= t``, on the outer folds; a
        classification fold whose training rows hold one class is fitted as a constant.

        Parameters
        ----------
        data : DataFrame or LongitudinalData
            As :meth:`fit`.
        outcome : str or None
            As :meth:`fit`.
        treatment : str, sequence of str, or None
            As :meth:`fit`.
        baseline : sequence of str or None
            As :meth:`fit`.
        time_varying : sequence of sequence of str or None
            As :meth:`fit`.
        censoring : sequence of str or None
            As :meth:`fit`.
        id : str or None
            As :meth:`fit`.
        weights : str or None
            As :meth:`fit`.
        weights_type : str
            As :meth:`fit`.
        weights_estimated : bool
            As :meth:`fit`.
        family : {"auto", "binomial", "gaussian"}
            As :meth:`fit`.
        continuous_treatment : sequence of str
            As :meth:`fit`.
        nominal : bool
            Count every regression at its learner's nominal counts with no constant-fold
            skip, so the record bounds a fit of any panel drawn like ``data``.
        **refused : Any
            As :meth:`fit`.

        Returns
        -------
        PlannedFits
            The record.
        """
        if refused.pop("eliminate", None):
            raise CapabilityError.from_refusal(_SURVIVAL_REFUSAL)
        refuse_unsupported(refused, where="StructuralNestedMean.fit")
        from .estimator import _SequentialEstimator

        prepared = _SequentialEstimator._prepare(
            data,
            outcome=outcome,
            treatment=treatment,
            baseline=baseline,
            time_varying=time_varying,
            censoring=censoring,
            id=id,
            weights=weights,
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            family=family,
            continuous_treatment=continuous_treatment,
        )
        return self._plan_prepared(prepared, nominal=nominal)

    @carries_threads
    def _planned_refit(
        self,
        data: LongitudinalData,
        *,
        random_state: int | None = None,
        frozen_folds: Sequence[Folds] | None = None,
        frozen_seeds: Sequence[int | None] | None = None,
        nominal: bool = False,
    ) -> PlannedFits:
        """The learner fits :meth:`refit` would make on the same arguments, counted unfitted.

        :func:`cleverly._planned_fits.refit_plan` reads it.  ``nominal`` counts at the
        learners' nominal counts, as :meth:`_planned_fits` does.
        """
        settings = self._refit_settings(random_state, frozen_folds, frozen_seeds)
        return settings._plan_prepared(data, nominal=nominal)

    def _plan_prepared(self, prepared: LongitudinalData, *, nominal: bool) -> PlannedFits:
        """The record of :meth:`_planned_fits` on a prepared panel."""
        from .._planned_fits import FitCounter, PlanBuilder, history_shapes
        from .._summary._learners import learner_name

        self._refuse_design(prepared)
        self._refuse_classifier_regression(prepared)
        nodes = _parse_blip_features(prepared, self.blip_features)
        _check_blip_names(nodes)
        regimens = _static_regimens(self.regimens, prepared)
        if regimens and _reads_covariate(nodes):
            raise CapabilityError.from_refusal(_COVARIATE_FEATURE_REFUSAL)
        self._reference(regimens)
        self._refuse_reference_dose(prepared)
        frozen_seeds = self._frozen_seeds
        known = self.random_state is not None or (
            frozen_seeds is not None and all(seed is not None for seed in frozen_seeds)
        )
        # An unseeded fit draws its seeds when it runs, so the preview counts one draw of each
        # split.  A repeated fit that replaces a split it cannot use fits no more learners per
        # split, so the replacement is not counted.
        count = self._draw_count()
        seeds = self._planned_seeds(count)
        if frozen_seeds is not None:
            seeds = [
                planned if given is None else int(given)
                for planned, given in zip(seeds, frozen_seeds, strict=True)
            ]
        # The preview refuses what :meth:`_draws` refuses before any learner: too few units
        # for distinct splits, and frozen splits of which two are one partition.  A drawn
        # repeat is redrawn from the same pool, so the preview counts the fit's splits.
        available = 1
        if self._frozen_folds is None and not self._exempt_fold_floor:
            available = _refuse_short_partitions(prepared, self.n_folds, count)
        replaceable = count > 1 and self._frozen_folds is None and frozen_seeds is None
        replacements = self._replacement_seeds(count, seeds) if replaceable else iter(())
        taken: set[bytes] = set()
        splits: list[tuple[Folds, int]] = []
        for index, seed in enumerate(seeds):
            while True:
                if self._frozen_folds is not None:
                    split = self._frozen_folds[index]
                    if split.n != prepared.n:
                        raise ValueError(
                            f"a frozen split labels {split.n} rows and the refit has {prepared.n}"
                        )
                else:
                    split = self._folds(prepared, seed)
                if not self._exempt_fold_floor:
                    _refuse_few_fold_split(split, count)
                if replaceable and _repeats_partition(split, taken, available):
                    replacement = next(replacements, None)
                    if replacement is not None:
                        seed = replacement
                        continue
                    if _few_folds(split):
                        raise _too_few_partitions(
                            prepared, split.n_folds, count, distinct=len(taken)
                        )
                break
            taken.add(_partition(split))
            splits.append((split, seed))
        if not self._exempt_fold_floor:
            _refuse_repeated_partitions([split for split, _ in splits])
        repeated = count > 1
        why = (
            "drawn-data refits are counted at their nominal folds, with no fold of a binary "
            "target fitted as a constant and no node's split compacted"
            if nominal
            else None
        )
        builder = PlanBuilder()
        # ``regress`` reads the split, its learners and its counter that the loop below binds.
        per = "per node, fold and repeat" if repeated else "per node and fold"

        def regress(role: str, what: str, target: FloatArray) -> None:
            classification = _is_binary(target)
            task: Literal["classification", "regression"] = (
                "classification" if classification else "regression"
            )
            used = role if classification else "regression"
            learner = learners.get(used, task, target)
            spec = {
                "outcome": self.outcome_learner,
                "treatment": self.treatment_learner,
                "regression": self.regression_learner or self.outcome_learner,
            }[used]
            field_name = {"outcome": "outcome_learner", "treatment": "treatment_learner"}.get(
                used, "regression_learner"
            )
            count = counter.cross(learner, target, folds, task=task, constant_skip=classification)
            builder.add(
                field_name,
                f"{what}, {per}",
                learner_name(spec if spec is not None else learner),
                count,
                upper=why,
                # A drawn split can hold fewer folds at a node than the nominal count.
                min_fits=0 if nominal else None,
            )

        y = np.asarray(prepared.outcome, dtype=float)
        codings = {node.time: _coding(prepared, node.time) for node in nodes}
        for entry in splits:
            folds, seed = entry
            learners = _Learners(
                self.outcome_learner,
                self.treatment_learner,
                learner_folds=self.learner_folds,
                random_state=seed,
                regression=self.regression_learner,
            )
            counter = FitCounter(
                weights=prepared.weights,
                groups=prepared.cluster,
                seed_fixed=known and not nominal,
                nominal=nominal,
            )
            for t in range(1, len(nodes) + 1):
                regress("outcome", "outcome mean q_t", y)
                seen: set[tuple[int, tuple[_Factor, ...], int]] = set()
                for j in range(t, len(nodes) + 1):
                    node = nodes[j - 1]
                    for feature in node.features:
                        rest = tuple(f for f in feature.factors if not f.determined_at(t))
                        undetermined = _product(prepared, rest)
                        for level in range(node.d):
                            key = (j, rest, level)
                            if key in seen:
                                continue
                            seen.add(key)
                            regress(
                                "treatment",
                                "treatment mean m_jt",
                                undetermined * codings[j][:, level],
                            )
        if repeated:
            builder.multiply("repeats", count)
        builder.note(
            _structural_memory.structural_note(
                _structural_memory.structural_prediction(
                    self._memory_counts(prepared, nodes, regimens, count, splits[0][0].n_folds)
                )
            )
        )
        builder.multiply("outer folds", splits[0][0].n_folds)
        builder.multiply("nodes", len(nodes))
        return builder.build(
            "realized" if known else "one draw",
            shape=history_shapes(prepared),
            threads=fit_threads(self),
        )

    def _check_positivity(
        self, nodes: Sequence[_Node], stage: _Stage, data: LongitudinalData
    ) -> list[float]:
        eigenvalues = []
        w = data.weights
        for node in nodes:
            own = stage.z_res[(node.time, node.time)]
            block = (own * w[:, None]).T @ own / data.n
            value = _smallest_eigenvalue(block)
            eigenvalues.append(value)
            if not value > self.min_eigenvalue:
                raise _invalid(
                    f"the diagonal Jacobian block of node {node.time} "
                    f"({node.treatment}) has the smallest standardized eigenvalue "
                    f"{value:.3g}, below the floor {self.min_eigenvalue:g}. The treatment "
                    "varies too little given the history, or a blip feature is collinear "
                    "with the other features given the history, so the node's blip is not "
                    "identified",
                    alternative="Drop a feature, merge treatment levels, or check positivity.",
                )
        return eigenvalues

    def _estimates(
        self,
        data: LongitudinalData,
        nodes: Sequence[_Node],
        regimens: Sequence[_StaticRegimen],
        reference: _StaticRegimen | None,
        stage: _Stage,
        solution: _Solution,
        status: InferenceStatus,
        classification: Classification | None = None,
        *,
        cross_fitted: bool = True,
    ) -> tuple[
        dict[str, ParameterEstimate],
        dict[str, str],
        dict[str, FloatArray],
        _ReferenceDesign | None,
    ]:
        """The estimates on the reported curves, their kinds, and the contrasts' pure curves.

        The last value sizes the references of a split that shows intervals.
        """
        df = _reference_df(data, status)
        support = support_for(classification, status, df)
        # A continuous outcome reads the skew-widened t at the curve's degrees of freedom, and a
        # clustered fit its own reference.  An independent binary outcome would read the normal
        # reference, which is too short where a few rows decide a blip.
        curve_t = data.n_clusters == data.n and df is None and family_of(data) == "binomial"

        def build(name: str, value: float, curve: FloatArray, scale: Scale) -> ParameterEstimate:
            return make_estimate(
                name,
                value,
                curve,
                n=data.n,
                positive_count=int(np.count_nonzero(data.weights)),
                cluster=data.cluster,
                scale=scale,
                alpha=self.alpha_sig,
                inference=status,
                reference_df=df,
                support=support,
                outcome_family=family_of(data),
                curve_t_reference=curve_t,
                # The blip estimating equations are solved exactly; no stopping rule.
                rule_widened=False,
            )

        estimates: dict[str, ParameterEstimate] = {}
        kinds: dict[str, str] = {}
        columns: dict[str, int] = {}
        offsets = stage.offsets
        for node in nodes:
            for l, level in enumerate(node.levels):
                for k, feature in enumerate(node.features):
                    name = blip_name(node, level, feature.name)
                    index = offsets[node.time - 1] + k * node.d + l
                    estimates[name] = build(
                        name,
                        float(solution.psi[node.time - 1][k * node.d + l]),
                        solution.reported_curve[:, index],
                        "difference",
                    )
                    kinds[name] = "blip"
                    columns[name] = index
        estimates[REFERENCE_NAME] = build(
            REFERENCE_NAME, solution.mu0, solution.reported_mu0_curve, "level"
        )
        kinds[REFERENCE_NAME] = "reference"
        levels: dict[str, tuple[float, FloatArray, FloatArray]] = {}
        loadings: dict[str, _Loading] = {}
        pairs: dict[str, tuple[str, str]] = {}
        pure_levels: dict[str, tuple[FloatArray, FloatArray]] = {}
        for regimen in regimens:
            inputs = _regimen_inputs(data, nodes, regimen.codes)
            value, curve, size, loading = _level_curve(
                solution, inputs, solution.reported_curve, solution.reported_mu0_curve
            )
            levels[regimen.label] = (value, curve, size)
            loadings[f"ey_regimen[{regimen.label}]"] = loading
            pure_levels[regimen.label] = _level_curve(
                solution, inputs, solution.psi_curve, solution.mu0_curve
            )[1:3]
        pure_curves: dict[str, FloatArray] = {}
        for regimen in regimens:
            name = f"ey_regimen[{regimen.label}]"
            estimates[name] = build(name, *levels[regimen.label][:2], "level")
            kinds[name] = "level"
        if reference is not None:
            base_value, base_curve, base_size = levels[reference.label]
            pure_base, pure_base_size = pure_levels[reference.label]
            for regimen in regimens:
                if regimen.label == reference.label:
                    continue
                value, curve, size = levels[regimen.label]
                pure, pure_size = pure_levels[regimen.label]
                name = f"ate_regimen[{regimen.label} vs {reference.label}]"
                difference = cleared_sum(curve - base_curve, size + base_size)
                estimates[name] = build(name, value - base_value, difference, "difference")
                kinds[name] = "contrast"
                pairs[name] = (f"ey_regimen[{regimen.label}]", f"ey_regimen[{reference.label}]")
                pure_curves[name] = cleared_sum(pure - pure_base, pure_size + pure_base_size)
        clusters = _cluster_reference(data)
        design: _ReferenceDesign | None = None
        # Clusters of one row each are independent rows.  Such a fit keeps the reference of the
        # unclustered fit, which ParameterEstimate reads from the curve.  Both count every row, so
        # a row of weight zero that joins another row's cluster makes the fit a clustered one.
        clustered = _is_clustered(data)
        decided: dict[str, _Decided] = {}
        if supplies_inference(status):
            design = _reference_design(
                stage,
                solution,
                data.cluster if clustered else None,
                columns,
                loadings,
                pairs,
                (_phi(data, node) for node in nodes),
                _row_floor(data, cross_fitted),
            )
            decided = {name: design.decided({name: 1.0}) for name in estimates}
            if clusters is not None and clustered:
                clusters = replace(
                    clusters, deciding_df={name: own.df for name, own in decided.items()}
                )
        estimates = restamp_cluster_reference(
            estimates,
            clusters,
            lambda own, own_df: support_for(classification, own, own_df),
            minimum=DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS,
        )
        if design is not None:
            estimates = _sized(
                estimates,
                decided,
                lambda own: support_for(classification, own),
                clustered=clustered,
            )
        return estimates, kinds, pure_curves, design

    def _bands(
        self,
        estimates: Mapping[str, ParameterEstimate],
        kinds: Mapping[str, str],
        data: LongitudinalData,
        status: InferenceStatus,
        classification: Classification | None = None,
        *,
        per_draw: Sequence[Mapping[str, ParameterEstimate]] = (),
        multiplier_seed: int | None = None,
    ) -> SimultaneousBands | None:
        """Joint bands over the regimen means and contrasts, or over the blips with none.

        The band takes the support of :func:`~cleverly._support.band_support`: ``supported``
        only when a row licenses a ``band`` and every estimate is supported on that row.  On a
        repeated fit (``per_draw`` holds two or more splits' estimates) the band is
        :func:`~cleverly.inference.multiplier.median_bands`: the median of the splits' critical
        values around the median-combined estimates, with ``multiplier_seed`` in every split.
        """
        family = band_family(kinds)
        if constant_arm_members({name: estimates[name] for name in family}):
            return None
        chosen = {name: estimates[name] for name in family if band_member(estimates[name])}
        if (
            not self.simultaneous
            or len(chosen) < 2
            or bars_default_band(chosen, self.band_reference)
        ):
            return None
        # A logit band needs every bounded estimate strictly inside its range.
        if out_of_range(chosen, self.band_scale):
            return None
        repeated = len(per_draw) > 1

        def draw(**options: Any) -> SimultaneousBands:
            # One call site carries the options, so every band reads the same ones.
            if repeated:
                return median_bands(per_draw, chosen, random_state=multiplier_seed, **options)
            return simultaneous_bands(chosen, random_state=self.random_state, **options)

        bands = draw(
            alpha=self.alpha_sig,
            n_replicates=self.n_multiplier,
            kind=self.multiplier_kind,
            cluster=data.cluster,
            band_scale=self.band_scale,
            band_reference=self.band_reference,
        )
        return replace(
            bands,
            support=band_support(
                classification,
                status,
                (estimate.support for estimate in chosen.values()),
                options=(self.multiplier_kind, self.band_scale, self.band_reference),
                draws=int(self.n_multiplier),
                shape=band_shape(
                    weighted=data.is_weighted, repeated=repeated, cluster=data.cluster
                ),
            ),
        )

    def _provenance(self, data: LongitudinalData, splits: Sequence[Folds]) -> Provenance:
        return provenance_build(
            n=data.n,
            n_covariates=len(data.baseline_names)
            + sum(len(names) for names in data.time_varying_names),
            n_clusters=None if data.cluster is None else data.n_clusters,
            data_fingerprint=fingerprint_array(
                data.outcome,
                data.treatment,
                data.baseline,
                data.weights,
                *data.time_varying,
                np.asarray(
                    [repr(level) for levels in data.treatment_levels for level in levels],
                    dtype=str,
                ),
            ),
            fold_fingerprint=fingerprint_array(*(folds.assignment for folds in splits)),
            design_fingerprint=design_fingerprint(data),
            learners=(self,),
            random_state=self.random_state,
            run_id=self.run_id,
        )


def _check_blip_names(nodes: Sequence[_Node]) -> None:
    _check_parameter_names(
        (
            blip_name(node, level, feature.name),
            f"node {node.time} ({node.treatment!r}), level {level!r}, feature {feature.name!r}",
        )
        for node in nodes
        for level in node.levels
        for feature in node.features
    )


def blip_name(node: _Node, level: str, feature: str) -> str:
    """The reported name of one blip coefficient.

    Parameters
    ----------
    node : _Node
        The node.
    level : str
        The coding component: a non-reference level label, or ``"dose"``.
    feature : str
        The feature name, ``"intercept"`` for the constant.

    Returns
    -------
    str
        ``blip[<treatment>:<level>:<feature>]``.
    """
    return f"blip[{node.treatment}:{level}:{feature}]"


def _status(data: LongitudinalData, folds: Folds, *, parametric: bool) -> InferenceStatus:
    """The fit status of a structural fit.

    A cross-fitted fit takes ``influence_curve`` for any learner.  An in-sample fit takes it
    when every learner is a :class:`~cleverly.learners.GLM`, and
    ``adaptive_baseline_plugin`` otherwise.  Known weights declared estimated take
    ``estimated_weight_plugin``, and few clusters take ``few_cluster_plugin``.
    """
    cluster = cluster_inference_status(
        _effective(data),
        minimum=DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS,
    )
    adaptive = (
        "influence_curve" if (not folds.is_single or parametric) else ADAPTIVE_BASELINE_STATUS
    )
    weighted = "estimated_weight_plugin" if data.weight_spec.estimated else "influence_curve"
    return precedent_status((cluster, adaptive, weighted))


def _level_text(data: LongitudinalData, time: int, code: int) -> str:
    return str(_level_labels(data, time)[code])


def _node_rows(data: LongitudinalData, node: _Node) -> tuple[FloatArray, np.ndarray]:
    """The level codes of a discrete node and its rows: present, with positive weight."""
    w = np.asarray(data.weights, dtype=float)
    codes = np.asarray(data.node_codes(node.time), dtype=float)
    present = np.asarray(data.node_present(node.time), dtype=bool) & (w > 0.0)
    return codes, present


def _refuse_unsupported_levels(data: LongitudinalData, nodes: Sequence[_Node]) -> None:
    """Refuse a blip coefficient whose feature's rows never take some level of the node.

    Among the rows where a feature of node ``t`` is nonzero (and the weight positive), every
    level of the node's treatment, the reference included, must occur, or the treatment is
    determined there and the coefficient of that feature is not identified.  The standardized
    eigenvalue of :meth:`StructuralNestedMean._check_positivity` cannot see this:
    standardizing removes the scale of a column whose residual vanishes on its support.  The
    count needs no learner, so it runs before the first nuisance fit.  A dose node has no
    levels to count. Its fitted residual ratio can warn of weak variation.  The refusal is a
    :class:`~cleverly.exceptions.DataError` with the ``INVALID_DECLARATION`` code: it reads the
    sample, not the declaration.
    """
    for node in nodes:
        if node.continuous:
            continue
        codes, present = _node_rows(data, node)
        _refuse_unidentified_rows(data, node, codes, present)


def _refuse_unidentified_rows(
    data: LongitudinalData,
    node: _Node,
    codes: FloatArray,
    present: np.ndarray,
    full: _CellTable | None = None,
) -> None:
    """Run the per-feature count and the cell rule of one discrete node on ``present``."""
    for feature in node.features:
        with np.errstate(over="ignore", invalid="ignore"):
            values = _product(data, feature.factors)
        if not np.isfinite(values[present]).all():
            raise _unresolved_cells(node)
        rows = present & (values != 0.0)
        seen = set(np.unique(codes[rows]).astype(int).tolist())
        missing = [code for code in range(node.n_levels) if code not in seen]
        if not missing:
            continue
        where = "no row" if not feature.factors else f"no row with {feature.name} != 0"
        levels = ", ".join(_level_text(data, node.time, code) for code in missing)
        raise DataError(
            f"at node {node.time} ({node.treatment}) {where} takes the level(s) {levels}, "
            f"so where the blip feature {feature.name!r} is nonzero the contrast against the "
            "missing level(s) is not identified and the feature's coefficients are not "
            "identified (positivity fails on the feature's rows).",
            alternative="Drop the feature, merge treatment levels, or check positivity.",
        )
    _refuse_unidentified_cells(data, node, codes, present, full)


def _unresolved_cells(node: _Node) -> DataError:
    return DataError(
        f"cannot resolve the blip feature values at node {node.time} ({node.treatment}).",
        alternative="Rescale the features.",
    )


def _is_discrete_factor(data: LongitudinalData, factor: _Factor, rows: np.ndarray) -> bool:
    """Whether a factor has at most two finite values on the eligible rows."""
    if factor.kind == "treatment" and _is_dose(data, factor.node):
        return False
    values = _product(data, (factor,))[rows]
    return bool(np.isfinite(values).all() and np.unique(values).size <= 2)


@dataclass(frozen=True)
class _CellTable:
    """The cells of a discrete node: the rows sharing one pattern of eligible blip features.

    Parameters
    ----------
    features : tuple of str
        The features with at most two values per non-dose factor, in the node's order.
    named : tuple of tuple of (int, str)
        The column of ``cells`` and the name of each such feature other than the intercept.
    cells : FloatArray
        ``(C, p)``: the distinct patterns ``phi_c`` on the rows.
    counts : FloatArray
        ``(C, K)``: the Kish effective count ``(sum w)^2 / sum w^2`` of each cell's rows at
        each level, 0 where the cell has no row at the level.  With equal weights it is the
        row count.
    takes : ndarray or None
        Membership by cell and level, before accumulating weights.
    groups : tuple or None
        Cell index, level and original normalized weight for each row, for exact decisions.
        Synthetic tables supplied as counts alone omit both optional fields.
    """

    features: tuple[str, ...]
    named: tuple[tuple[int, str], ...]
    cells: FloatArray
    counts: FloatArray
    takes: np.ndarray | None = None
    groups: tuple[np.ndarray, np.ndarray, FloatArray] | None = None

    def where(self, cell: int) -> str:
        """The pattern of cell ``cell``, such as ``"A1 = 0, B = 1"``; empty for one cell."""

        def display(x: float) -> str:
            return repr(float(x)).removesuffix(".0")

        return ", ".join(f"{name} = {display(self.cells[cell, i])}" for i, name in self.named)


def _cell_table(
    data: LongitudinalData, node: _Node, codes: FloatArray, rows: np.ndarray
) -> _CellTable | None:
    """The cells of ``node`` on ``rows``; ``None`` with no row, no eligible feature or one level."""
    discrete = [
        f for f in node.features if all(_is_discrete_factor(data, g, rows) for g in f.factors)
    ]
    if not rows.any() or not discrete or node.n_levels < 2:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        phi = np.column_stack([_product(data, f.factors) for f in discrete])[rows]
    if not np.isfinite(phi).all():
        raise _unresolved_cells(node)
    level = codes[rows].astype(int)
    w = np.asarray(data.weights, dtype=float)[rows]
    cells, cell_of = np.unique(phi, axis=0, return_inverse=True)
    cell_of = np.asarray(cell_of).reshape(-1)
    mass = np.zeros((len(cells), node.n_levels))
    square = np.zeros_like(mass)
    group = (cell_of, level)
    takes = np.zeros_like(mass, dtype=bool)
    takes[group] = True
    original = w
    # In each arm at risk of subnormal squares, force at least one unit term.
    # The scale cancels in Kish's ratio. Leave ordinary arms byte-for-byte alone.
    tiny = w < math.sqrt(np.finfo(float).tiny)
    if tiny.any():
        marked = np.zeros_like(takes)
        marked[cell_of[tiny], level[tiny]] = True
        maximum = np.zeros_like(mass)
        np.maximum.at(maximum, group, w)
        with np.errstate(under="ignore"):
            w = w / np.where(marked[group], maximum[group], 1.0)
    np.add.at(mass, group, w)
    with np.errstate(under="ignore", divide="ignore", invalid="ignore"):
        np.add.at(square, group, w**2)
        counts = np.where(square > 0.0, mass**2 / square, 0.0)
    if not np.all(np.isfinite(counts[takes]) & (counts[takes] > 0)):
        raise _unresolved_cells(node)
    return _CellTable(
        features=tuple(f.name for f in discrete),
        named=tuple((i, f.name) for i, f in enumerate(discrete) if f.factors),
        cells=cells,
        counts=counts,
        takes=takes,
        groups=(cell_of, level, original),
    )


def _cell_coordinates(cells: FloatArray) -> FloatArray:
    """Recode completed products in the span of the intercept and declared columns."""
    scaled = cells.copy()
    for j in range(1, cells.shape[1]):
        x = cells[:, j]
        levels = np.unique(x)
        if len(levels) <= 2:
            if len(levels) == 2:
                scaled[:, j] = x == levels[1]
            elif levels[0] not in (0, 1):
                scaled[:, j] = 0
        else:
            # Scale first only when opposite signs could overflow the range.
            if levels[0] < 0 < levels[-1]:
                x = x / max(-levels[0], levels[-1])
            scaled[:, j] = (x - x.min()) / (x.max() - x.min())
    return scaled


def _reduce_exact(matrix: np.ndarray, width: int) -> list[int]:
    """Reduce rational rows in place, pivoting only in the first width columns."""
    pivots: list[int] = []
    for j in range(width):
        i = len(pivots)
        nonzero = np.flatnonzero(matrix[i:, j])
        if not nonzero.size:
            continue
        pivot = i + int(nonzero[0])
        matrix[[i, pivot]] = matrix[[pivot, i]]
        matrix[i] = matrix[i] / matrix[i, j]
        for other in np.flatnonzero(matrix[:, j]):
            if other != i:
                matrix[other] -= matrix[other, j] * matrix[i]
        pivots.append(j)
    return pivots


def _cell_rank(raw: FloatArray, scaled: FloatArray) -> int:
    """Resolve near dependence on the represented values before any change of basis."""
    if not raw.size:
        return 0
    try:
        singular = np.linalg.svd(scaled, compute_uv=False)
    except np.linalg.LinAlgError:
        pass  # Fall through to the exact rank if the decomposition fails.
    else:
        if singular[-1] > math.sqrt(np.finfo(float).eps) * singular[0]:
            return len(singular)
    exact = np.array([[Fraction(float(x)) for x in row] for row in raw], dtype=object)
    return len(_reduce_exact(exact, raw.shape[1]))


def _refuse_unidentified_cells(
    data: LongitudinalData,
    node: _Node,
    codes: FloatArray,
    present: np.ndarray,
    full_table: _CellTable | None = None,
) -> None:
    """Refuse blip coefficients that the node's discrete cells cannot identify.

    The per-feature count of :func:`_refuse_unsupported_levels` reads the rows where a feature
    is nonzero, which for the intercept is every row.  But with features ``{1, A1}`` the
    intercept is identified only by the ``A1 = 0`` rows, and a treatment determined there leaves
    it unidentified while every per-feature count passes.  Group the rows into cells, one per
    pattern ``phi_c`` of products of binary or constant non-dose factors, and record the
    set of levels each cell takes. Treatment variation cannot identify these features when
    some contrast vector ``u`` (one ``u_l`` per non-reference level) makes ``phi_c' u_l`` equal
    across the levels a cell takes, and zero where the cell takes the reference, in every cell.
    So the coefficients need the rows ``kron(phi_c, e_s - e_r)``, over the pairs of levels a cell
    takes, to reach rank ``rank(cells) * (K - 1)``.  For two levels this is the condition that
    the cells where the treatment varies span the design, so an additive design with an empty
    joint cell still fits.  It is a necessary condition only: a feature with a continuous factor
    joins no cell, and a continuous history variable that determines the treatment inside a
    cell is invisible here. A fitted residual ratio need not detect either failure.
    """
    table = _cell_table(data, node, codes, present)
    if table is None:
        return
    cells = table.cells
    scaled = _cell_coordinates(cells)
    k = node.n_levels
    takes = table.takes
    assert takes is not None
    rank = _cell_rank(cells, scaled)
    if full_table is not None and (
        len(cells) < len(full_table.cells) or table.features != full_table.features
    ):
        # Extra fold-local features can split surviving patterns. Compare only the
        # full design columns, then check the larger local design for joint support.
        columns = [table.features.index(name) for name in full_table.features]
        target = full_table.cells
        subset = cells[:, columns]
        if _cell_rank(subset, _cell_coordinates(subset)) < _cell_rank(
            target, _cell_coordinates(target)
        ):
            raise DataError(
                "training rows do not span the full blip design "
                f"at node {node.time} ({node.treatment}).",
                alternative="Drop the feature or collect more data.",
            )

    def contrasts(phi: FloatArray, levels: np.ndarray) -> list[np.ndarray]:
        taken = np.flatnonzero(levels)
        out = []
        for s in taken[1:]:
            e = np.zeros(k)
            e[s], e[taken[0]] = 1.0, -1.0
            out.append(np.kron(phi, e[1:]))
        return out

    def joint_rank(sets: np.ndarray) -> int:
        def stack(design: FloatArray) -> FloatArray:
            return np.asarray(
                [r for c, phi in enumerate(design) for r in contrasts(phi, sets[c])], dtype=float
            )

        return _cell_rank(stack(cells), stack(scaled))

    if joint_rank(takes) == rank * (k - 1):
        return

    def subject(c: int, quantifier: str) -> str:
        where = table.where(c)
        return f"{quantifier} row with {where}" if where else f"{quantifier} row"

    def listed(clauses: list[str]) -> str:
        more = f"; and {len(clauses) - 3} more cells" if len(clauses) > 3 else ""
        return "; ".join(clauses[:3]) + more

    features = list(table.features)
    for code in range(k):
        varies = takes[:, code] & (takes.sum(axis=1) > 1)
        rank_l = _cell_rank(cells[varies], scaled[varies])
        if rank_l == rank:
            continue
        label = _level_text(data, node.time, code)
        needed = [
            c
            for c in np.flatnonzero(~varies).tolist()
            if _cell_rank(
                np.vstack([cells[varies], cells[c]]), np.vstack([scaled[varies], scaled[c]])
            )
            > rank_l
        ]
        clauses = [
            f"{subject(c, 'no')} takes level {label}"
            if not takes[c, code]
            else f"{subject(c, 'every')} takes level {label}"
            for c in needed
        ]
        raise DataError(
            f"at node {node.time} ({node.treatment}) {listed(clauses)}, so the cells where "
            f"level {label} varies do not identify every coefficient of the blip features "
            f"{features!r} (positivity fails on those rows).",
            alternative="Drop the feature, merge treatment levels, or check positivity.",
        )
    full = joint_rank(takes)
    clauses = []
    for c in np.flatnonzero(~takes.all(axis=1)).tolist():
        widened = takes.copy()
        widened[c] = True
        if joint_rank(widened) > full:
            levels = " and ".join(
                _level_text(data, node.time, s) for s in np.flatnonzero(takes[c]).tolist()
            )
            where = table.where(c)
            clauses.append(
                f"rows with {where} take only levels {levels}"
                if where
                else f"rows take only levels {levels}"
            )
    raise DataError(
        f"at node {node.time} ({node.treatment}) {listed(clauses)}, so taken together the "
        f"levels each cell takes do not identify every coefficient of the blip features "
        f"{features!r} (positivity fails on those rows).",
        alternative="Drop the feature, merge treatment levels, or check positivity.",
    )


def _exact_information(table: _CellTable) -> tuple[Fraction, int, int]:
    """Solve on independent declared columns, retaining exact represented weights."""
    raw = np.array([[Fraction(float(x)) for x in row] for row in table.cells], dtype=object)
    columns = _reduce_exact(raw.copy(), raw.shape[1])
    cells = raw[:, columns]
    if table.groups is None:
        counts = np.array([[Fraction(float(x)) for x in row] for row in table.counts], dtype=object)
    else:
        mass = np.full(table.counts.shape, Fraction(0), dtype=object)
        square = mass.copy()
        for c, level, weight in zip(*table.groups, strict=True):
            w = Fraction(float(weight))
            mass[c, level] += w
            square[c, level] += w * w
        counts = mass.copy()
        used = square != 0
        counts[used] = mass[used] ** 2 / square[used]

    # The same covariance and contrast quadratics as in the floating-point path.
    # With dependent columns removed, a singular system means missing support.
    width = counts.shape[1] - 1
    size = len(columns) * width
    augmented = np.full((size, 2 * size), Fraction(0), dtype=object)
    np.fill_diagonal(augmented[:, size:], Fraction(1))
    for phi, n in zip(cells, counts, strict=True):
        covariance = np.diag(n[1:]) - np.outer(n[1:], n[1:]) / n.sum()
        augmented[:, :size] += np.kron(np.outer(phi, phi), covariance)
    if len(_reduce_exact(augmented, size)) != size:
        return Fraction(0), 0, 1
    inverse = augmented[:, size:]
    worst, attained = Fraction(0), (0, 1)
    for c, phi in enumerate(cells):
        for j in range(width):
            quadratic = phi @ inverse[j::width, j::width] @ phi
            if quadratic > worst:
                worst, attained = quadratic, (c, j + 1)
    return Fraction(1) / worst, *attained


def _cell_information(table: _CellTable) -> tuple[float, int, int]:
    """Return the floating-point study statistic even at an ambiguous floor tie."""
    value, cell, level = _cell_measure(table, decide=False)
    return float(value), cell, level


def _cell_measure(table: _CellTable, *, decide: bool) -> tuple[float | Fraction, int, int]:
    """The effective count ``k_eff`` of a node's cells, and the cell and level that attain it.

    With ``n_{c,l}`` the effective count of cell ``c`` at level ``l``, ``n_c`` its sum over the
    levels and ``p_c`` the cell's shares of the non-reference levels, the learner-free
    information is ``J = sum_c n_c kron(phi_c phi_c', diag(p_c) - p_c p_c')``. This
    effective-count proxy can differ from the fitted score Jacobian under unequal weights.
    ``k_eff = 1 / max_{c, l} v' J^+ v`` over the occurring cells and the non-reference levels,
    with ``v = kron(phi_c, e_l)``: the rows' worth of information behind the least-informed
    contrast of one level against the reference in one cell.  For a binary node a saturated
    design's term is ``n_{c,1} n_{c,0} / n_c``.  An additive design reads the cells that
    identify a joint cell through additivity, so one form covers both.  A ``J`` of less than
    full rank on the cells' span (a design the cell rule refuses) reads 0.

    Returns
    -------
    tuple of (float or Fraction, int, int)
        ``k_eff``, the row of ``table.cells`` and the level code that attain it.
        With ``decide``, resolve possible floor ties before rounding.
    """
    cells, counts = _cell_coordinates(table.cells), table.counts
    k = counts.shape[1]
    size = cells.shape[1] * (k - 1)
    jacobian = np.zeros((size, size))
    for phi, n in zip(cells, counts, strict=True):
        total = float(n.sum())
        share = n[1:] / total
        jacobian += total * np.kron(np.outer(phi, phi), np.diag(share) - np.outer(share, share))
    try:
        singular = np.linalg.svd(jacobian, compute_uv=False)
        inverse = np.linalg.pinv(jacobian)
    except np.linalg.LinAlgError:
        return _exact_information(table)
    eps = np.finfo(float).eps
    # Dependent columns can leave the information well conditioned on the
    # declared span. Keep the original pseudoinverse and study arithmetic there.
    full = _cell_rank(table.cells, cells) * (k - 1)
    smallest = singular[full - 1]
    if smallest <= math.sqrt(eps) * singular[0] or (
        full < size and singular[full] > 1e-15 * singular[0]
    ):
        return _exact_information(table)
    worst, attained = 0.0, (0, 1)
    for c, phi in enumerate(cells):
        for level in range(1, k):
            unit = np.zeros(k - 1)
            unit[level - 1] = 1.0
            v = np.kron(phi, unit)
            quadratic = float(v @ inverse @ v)
            if quadratic > worst:
                worst, attained = quadratic, (c, level)
    if not math.isfinite(worst) or not worst > 0.0:
        return _exact_information(table)
    value = 1.0 / worst
    if decide:
        # Allow for accumulation of weights and amplification by the solve.
        # This window selects exact arithmetic. It never relaxes the floor.
        rows = len(table.groups[0]) if table.groups is not None else len(cells)
        uncertainty = 32 * eps * (rows + size) * singular[0] / smallest
        if abs(value - CELL_INFORMATION_FLOOR) <= uncertainty * max(value, CELL_INFORMATION_FLOOR):
            return _exact_information(table)
    return value, *attained


def _refuse_weak_cells(data: LongitudinalData, nodes: Sequence[_Node]) -> None:
    """Refuse a discrete node whose least-informed cell contrast is below the floor.

    Identification alone can leave a contrast dependent on very few rows, with risks
    of separation and unstable intervals. Apply the floor to full-sample information
    before fitting. Kish counts can be near one even with many rows if one row carries
    nearly all the weight. This check says nothing about dose nodes or variation within
    cells, and a fitted residual ratio need not reveal those failures.
    """
    if not _ENFORCE_CELL_FLOOR:
        return
    for node in nodes:
        if node.continuous:
            continue
        codes, present = _node_rows(data, node)
        table = _cell_table(data, node, codes, present)
        if table is None:
            continue
        value, cell, level = _cell_measure(table, decide=True)
        if value >= CELL_INFORMATION_FLOOR:
            continue
        where = table.where(cell)
        subject = f"the rows with {where}" if where else "the rows"
        raise DataError(
            f"at node {node.time} ({node.treatment}) {subject} hold about {float(value):.1f} rows' "
            "worth of information on the contrast of level "
            f"{_level_text(data, node.time, level)} against level "
            f"{_level_text(data, node.time, 0)}; each cell needs at least "
            f"{CELL_INFORMATION_FLOOR}, so the blip at node {node.time} is too weakly "
            "identified for an interval.",
            alternative="Drop the feature, merge treatment levels, or collect more data.",
        )


@dataclass(frozen=True)
class _LimitingRows:
    """The least-informed cell of a node, with ``rows`` marking those that decide its contrast.

    The record is a :class:`LimitingCell` before any estimate exists.
    """

    record: LimitingCell
    rows: np.ndarray

    def cell(
        self, estimates: Mapping[str, ParameterEstimate], cluster: IntArray | None
    ) -> LimitingCell:
        """The record with each estimate's variance share.

        The share is that of the sum of squared curve values.  On a clustered fit it is that of
        the sum of squared cluster totals, each cross term split evenly.
        """
        shares = {}
        for name, estimate in estimates.items():
            curve = np.asarray(estimate.influence_curve, dtype=float)
            part = np.where(self.rows, curve, 0.0)
            if cluster is not None:
                curve, part = cluster_sums(curve, cluster), cluster_sums(part, cluster)
            total = float(curve @ curve)
            shares[name] = float(part @ curve) / total if total > 0.0 else 0.0
        return replace(self.record, variance_shares=shares)


def _deciding_groups(table: _CellTable, cell: int, level: int) -> list[tuple[int, int]]:
    """The fewest groups that supply most of the variance of one contrast of :func:`_cell_measure`.

    A group is the rows of one cell at one level.  With ``v`` the contrast and ``J`` the
    information there, a row of group ``(c, l)`` enters the efficient estimate of the contrast
    with weight ``a = v' J^+ kron(phi_c, e_l - p_c)``, and ``sum n a^2 = v' J^+ v``, so the share of
    the group is ``n a^2`` over the sum.  Groups are taken from the largest share down until
    they reach :data:`_DECIDING_SHARE`, which an exact 1 to 3 split does whatever its rounding.

    Returns
    -------
    list of (int, int)
        The rows of ``table.cells`` and the level codes.
    """
    cells, counts = _cell_coordinates(table.cells), table.counts
    k = counts.shape[1]
    levels = np.eye(k)[:, 1:]
    # Row (c, l) of the design is kron(phi_c, e_l - p_c), e_0 = 0.
    centred = levels[None] - (counts @ levels / counts.sum(axis=1, keepdims=True))[:, None]
    design = np.einsum("cp,clj->clpj", cells, centred).reshape(len(cells), k, -1)
    jacobian = np.einsum("cl,clp,clq->pq", counts, design, design)
    contrast = np.kron(cells[cell], levels[level])
    share = counts * (design @ (np.linalg.pinv(jacobian) @ contrast)) ** 2
    order = np.argsort(-share, axis=None, kind="stable")
    held = np.cumsum(share.ravel()[order]) / share.sum()
    chosen = order[: int(np.searchsorted(held, _DECIDING_SHARE - 1e-9)) + 1]
    return sorted((int(index) // k, int(index) % k) for index in chosen)


def _limiting_rows(
    data: LongitudinalData, nodes: Sequence[_Node]
) -> tuple[_LimitingRows | None, ...]:
    """The least-informed cell of each node, ``None`` for a dose or a node with no cells."""
    out: list[_LimitingRows | None] = []
    for node in nodes:
        codes, present = _node_rows(data, node)
        table = None if node.continuous else _cell_table(data, node, codes, present)
        if table is None or table.groups is None:
            out.append(None)
            continue
        value, cell, level = _cell_information(table)
        cell_of, taken, _ = table.groups
        rows = np.zeros(data.n, dtype=bool)
        decided_by = []
        for c, taking in _deciding_groups(table, cell, level):
            group = (cell_of == c) & (taken == taking)
            rows[np.flatnonzero(present)[group]] = True
            decided_by.append(
                DecidingRows(table.where(c), _level_text(data, node.time, taking), int(group.sum()))
            )
        out.append(
            _LimitingRows(
                LimitingCell(
                    node=node.time,
                    treatment=node.treatment,
                    information=value,
                    cell=table.where(cell),
                    level=_level_text(data, node.time, level),
                    reference=_level_text(data, node.time, 0),
                    decided_by=tuple(decided_by),
                    variance_shares={},
                ),
                rows,
            )
        )
    return tuple(out)


def _refuse_sole_unit(shares: Sequence[float], *, clustered: bool) -> None:
    """Refuse an interval where one row or cluster alone identifies a direction of a blip.

    The fit passes through such a unit, so its residual there is 0 whatever the outcome, and no
    correction recovers its variance.
    """
    for time, share in enumerate(shares, start=1):
        if share > _SOLE_UNIT_SHARE:
            raise DataError(
                f"one {'cluster' if clustered else 'row'} alone identifies a blip coefficient "
                f"at node {time}, so its interval has no residual to read.",
                alternative="Drop the feature, merge treatment levels, or check positivity.",
            )


def _refuse_few_fold_split(folds: Folds, n_draws: int) -> None:
    """Refuse a split with two to four folds in a fit of fewer than :data:`_MIN_REPEATS` splits.

    The check reads the realized split, so a request that the row count or the cluster count
    caps below the floor is refused too: ``n_folds=10`` over three clusters realizes three
    folds.  A split with at least :data:`_MIN_SINGLE_SPLIT_FOLDS` folds passes, and so does an
    in-sample fit.  So does any split of a fit that combines at least :data:`_MIN_REPEATS`
    splits, whose median-rule variance carries the spread between splits.

    Parameters
    ----------
    folds : Folds
        One realized outer split of the fit.
    n_draws : int
        How many splits the fit combines.

    Raises
    ------
    MethodConfigurationError
        If the split cross-fits with fewer than :data:`_MIN_SINGLE_SPLIT_FOLDS` folds and the
        fit combines fewer than :data:`_MIN_REPEATS` splits.
    """
    if folds.is_single or folds.n_folds >= _MIN_SINGLE_SPLIT_FOLDS or n_draws >= _MIN_REPEATS:
        return
    combined = "one split" if n_draws == 1 else f"{n_draws} splits"
    raise MethodConfigurationError(
        f"the fit cross-fits {combined} of {folds.n_folds} folds. A split with few folds adds "
        "variance that the influence-curve standard error and the Satterthwaite degrees of "
        "freedom do not see, and its intervals under-cover; Chernozhukov et al. (2018, Remark "
        "3.1) find that few folds do worse than a moderate number. The library's coverage "
        f"measurements set the floor of one split at {_MIN_SINGLE_SPLIT_FOLDS} folds: a "
        f"structural fit needs at least {_MIN_SINGLE_SPLIT_FOLDS} realized folds, or at least "
        f"{_MIN_REPEATS} combined splits, whose median-rule variance carries the spread "
        "between splits. The row count and the cluster count cap the folds a request realizes.",
        alternative=(
            f"Pass n_folds >= {_MIN_SINGLE_SPLIT_FOLDS} with at least "
            f"{_MIN_SINGLE_SPLIT_FOLDS} clusters, repeats >= {_MIN_REPEATS}, or n_folds=1 to "
            "fit in sample."
        ),
    )


#: The unit count above which :func:`_partition_count` stops counting: past it every drawn split
#: of two or more folds admits far more distinct partitions than any fit combines.
_COUNTED_UNITS = 64


def _partition_count(units: int, n_folds: int) -> int:
    """How many distinct partitions a drawn split of ``units`` into ``n_folds`` folds admits.

    :func:`~cleverly.learners.random_partition` cuts the permuted units (rows, or whole
    clusters) into ``n_folds`` contiguous blocks whose sizes differ by at most one, so the
    count is the multinomial coefficient of the block sizes over the orderings of equal blocks:
    3 for four units in two folds, 10 for six, 35 for seven or eight, and 1 when every unit is
    its own fold.  Above :data:`_COUNTED_UNITS` units it returns a count no fit reaches.

    Parameters
    ----------
    units : int
        The rows, or the clusters of a clustered panel.
    n_folds : int
        The realized fold count, at most ``units``.

    Returns
    -------
    int
        The number of distinct partitions.
    """
    if n_folds >= units:
        return 1
    if units > _COUNTED_UNITS:
        return 2**63 - 1
    small, extra = divmod(units, n_folds)
    sizes = [small + 1] * extra + [small] * (n_folds - extra)
    count = math.factorial(units)
    for size in sizes:
        count //= math.factorial(size)
    return count // (math.factorial(extra) * math.factorial(n_folds - extra))


def _repeats_partition(folds: Folds, taken: set[bytes], available: int) -> bool:
    """Whether ``folds`` repeats a partition in ``taken`` that the fit must not keep.

    At five folds or more, once ``taken`` holds every partition the data admit
    (``available``), as on a split capped at one unit per fold, a repeat is kept: no draw could
    differ, and one split is valid on its own.  At two to four folds a repeat is never kept, so
    a learner redraw that finds only repeats spends the pool and raises the learner's error, and
    the distinct count the support key read stays true.
    """
    if _partition(folds) not in taken:
        return False
    return len(taken) < available or _few_folds(folds)


def _few_folds(folds: Folds) -> bool:
    """Whether a split cross-fits with fewer folds than one split may (two to four)."""
    return not folds.is_single and folds.n_folds < _MIN_SINGLE_SPLIT_FOLDS


def _too_few_partitions(
    data: LongitudinalData, n_folds: int, count: int, *, distinct: int | None = None
) -> MethodConfigurationError:
    """The refusal of a repeated fit whose units cannot supply ``count`` distinct splits.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    n_folds : int
        The realized fold count of the drawn splits.
    count : int
        How many splits the fit combines.
    distinct : int or None, default None
        How many distinct splits the fit found before its pool of replacement draws was
        spent, or ``None`` when the count is known short before any draw.

    Returns
    -------
    MethodConfigurationError
        The error to raise.
    """
    units = data.n_clusters
    noun = "clusters" if data.cluster is not None else "rows"
    available = _partition_count(units, n_folds)
    splits = "split" if available == 1 else "splits"
    admit = (
        f"which admit only {available} distinct {n_folds}-fold {splits}"
        if units <= _COUNTED_UNITS
        else ""
    )
    if distinct is None:
        held = f"The data hold {units} {noun}, {admit}"
    else:
        counted = f", {admit.replace('only ', '')}," if admit else ""
        held = (
            f"The fit split the data's {units} {noun}{counted} and spent its "
            f"{(_REDRAW_FACTOR - 1) * count} replacement draws with only {distinct} distinct "
            f"{n_folds}-fold splits"
        )
    return MethodConfigurationError(
        f"{held}; a repeated fit at 2 to {_MIN_SINGLE_SPLIT_FOLDS - 1} folds needs at least "
        f"{_MIN_REPEATS} distinct splits, and this one combines {count}. Two splits that hold "
        "out the same groups of rows are one split, whatever their fold labels or seeds, so "
        "their median would carry no spread between splits.",
        alternative=(
            f"Pass n_folds >= {_MIN_SINGLE_SPLIT_FOLDS} with at least "
            f"{_MIN_SINGLE_SPLIT_FOLDS} clusters, or n_folds=1 to fit in sample."
        ),
    )


def _refuse_short_partitions(data: LongitudinalData, n_folds: int, count: int) -> int:
    """Refuse, before any draw, a repeated few-fold fit the units cannot supply.

    A repeated fit at two to four realized folds that combines at least :data:`_MIN_REPEATS`
    splits needs that many distinct partitions.  Two clusters at two folds admit one, and four
    admit three, so no redraw can find them.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    n_folds : int
        The requested outer fold count.
    count : int
        How many splits the fit combines.

    Returns
    -------
    int
        The number of distinct partitions the drawn splits admit
        (:func:`_partition_count`); 1 for an in-sample fit.

    Raises
    ------
    MethodConfigurationError
        If the realized fold count is two to four, ``count`` is at least
        :data:`_MIN_REPEATS`, and the units admit fewer than ``count`` distinct splits.
    """
    if n_folds <= 1:
        return 1
    units = data.n_clusters
    realized = min(int(n_folds), units)
    available = _partition_count(units, realized)
    few = 2 <= realized < _MIN_SINGLE_SPLIT_FOLDS
    if few and count >= _MIN_REPEATS and available < count:
        raise _too_few_partitions(data, realized, count)
    return available


def _refuse_repeated_partitions(splits: Sequence[Folds]) -> None:
    """Refuse few-fold splits of which two are the same partition.

    A split the user froze, or drew from a frozen seed, cannot be redrawn, so a repeat among
    them is refused here.  A drawn fit redraws a repeat before this check
    (:meth:`StructuralNestedMean._draws`), which then guards that redraw.  At five folds or
    more one split is valid on its own, so a repeat only lowers the distinct count the support
    key reads.

    Parameters
    ----------
    splits : sequence of Folds
        The fit's splits.

    Raises
    ------
    MethodConfigurationError
        If more than one split is given, one of them cross-fits with two to four folds, and two
        of them hold out the same groups of rows.
    """
    if len(splits) < 2 or not any(_few_folds(split) for split in splits):
        return
    distinct = len({_partition(split) for split in splits})
    if distinct == len(splits):
        return
    raise MethodConfigurationError(
        f"the fit combines {len(splits)} splits, of which only {distinct} are distinct: "
        "two splits that hold out the same groups of rows are one split, whatever their fold "
        "labels, so their median would carry no spread between splits. A repeated fit at 2 to "
        f"{_MIN_SINGLE_SPLIT_FOLDS - 1} folds needs at least {_MIN_REPEATS} distinct splits.",
        alternative=(
            "Freeze distinct splits, let the fit draw them (repeats=), or pass "
            f"n_folds >= {_MIN_SINGLE_SPLIT_FOLDS}."
        ),
    )


def _refuse_unidentified_training_folds(
    data: LongitudinalData, nodes: Sequence[_Node], folds: Folds
) -> None:
    """Refuse a split whose training rows of some fold cannot identify a node's blip.

    Each fold's nuisances are fitted on the other folds' rows.  When the rows that identify a
    cell contrast all fall in one fold, its training rows hold none of them, and a
    :class:`~cleverly.learners.GLM` treatment model separates there.  The per-feature count
    and the cell rule run on the training rows of every fold, before any learner, and on a
    refit's frozen split too.  A learner can still separate on its history design where every
    cell varies, or inside its own inner folds; that failure stays the learner's.
    """
    if folds.is_single:
        return
    assignment = np.asarray(folds.assignment)
    for node in nodes:
        if node.continuous:
            continue
        codes, present = _node_rows(data, node)
        full = _cell_table(data, node, codes, present)
        for fold in range(folds.n_folds):
            try:
                _refuse_unidentified_rows(data, node, codes, present & (assignment != fold), full)
            except DataError as error:
                raise DataError(
                    f"the training rows of fold {fold} (every row outside it) cannot identify "
                    f"the blip at node {node.time} ({node.treatment}): the rows that identify "
                    f"it all fall in fold {fold}, so its training fold cannot fit. On those "
                    f"training rows, {error.refusal.condition}",
                    alternative="Drop the feature, merge treatment levels, or collect more data.",
                ) from error


def _node_cell_information(
    data: Any, blip_features: Mapping[Any, Any] | None = None, **columns: Any
) -> dict[int, float]:
    """The effective count ``k_eff`` of each discrete node with cells, as the floor reads it.

    A private helper for the study that calibrates :data:`CELL_INFORMATION_FLOOR` and records
    ``k_eff`` on every draw.  It runs no check and fits nothing.

    Parameters
    ----------
    data : DataFrame or LongitudinalData
        The data, as :meth:`StructuralNestedMean.fit` reads it.
    blip_features : mapping or None, default=None
        The blip features, as :class:`StructuralNestedMean` reads them.
    **columns : Any
        The column keywords of :meth:`StructuralNestedMean.fit`: ``outcome``, ``treatment``,
        ``baseline``, ``time_varying``, ``weights`` and the rest.

    Returns
    -------
    dict of int to float
        ``k_eff`` keyed by node, counted from one.  A dose node, and a node with no eligible
        feature, has no entry.
    """
    from .estimator import _SequentialEstimator

    settings: dict[str, Any] = {
        "baseline": None,
        "time_varying": None,
        "censoring": None,
        "id": None,
        "weights": None,
        "weights_type": "probability",
        "weights_estimated": False,
        "family": "auto",
        **columns,
    }
    prepared = _SequentialEstimator._prepare(data, **settings)
    out: dict[int, float] = {}
    for node in _parse_blip_features(prepared, blip_features):
        if node.continuous:
            continue
        codes, present = _node_rows(prepared, node)
        table = _cell_table(prepared, node, codes, present)
        if table is not None:
            out[node.time] = _cell_information(table)[0]
    return out


def _identification_ratios(
    nodes: Sequence[_Node], stage: _Stage, data: LongitudinalData
) -> tuple[FloatArray, ...]:
    """Return the scale-free identification ratio of each coefficient of each node."""
    w = np.asarray(data.weights, dtype=float)
    total = float(w.sum())
    out = []
    for node in nodes:
        own = stage.z_res[(node.time, node.time)]
        phi = _phi(data, node)
        coding = _coding(data, node.time)
        mean_c = (w @ coding) / total
        var_c = (w @ (coding - mean_c) ** 2) / total
        second_phi = (w @ phi**2) / total
        numerator = (w @ own**2) / total
        denominator = np.kron(second_phi, var_c)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(denominator > 0.0, numerator / denominator, np.nan)
        out.append(ratio)
    return tuple(out)


def _warn_weak_identification(
    nodes: Sequence[_Node], ratios: Sequence[FloatArray], margin: float
) -> None:
    weak = []
    for node, ratio in zip(nodes, ratios, strict=True):
        for k, feature in enumerate(node.features):
            for j, level in enumerate(node.levels):
                value = ratio[k * node.d + j]
                if np.isfinite(value) and value < margin:
                    weak.append(f"node {node.time} {feature.name} at {level} ({value:.2g})")
    if weak:
        _warn(
            "the history nearly determines the treatment where these blip features are "
            f"nonzero: {'; '.join(weak)}. Each ratio of the out-of-fold treatment residual to "
            f"the treatment's own variance is below positivity_margin={margin:g}, so these "
            "coefficients are weakly identified and their intervals can cover less often than "
            "stated. Check positivity on the feature's rows, or drop the feature.",
            PositivityWarning,
            stacklevel=3,
        )


def _warn_thin_cell(
    cells: Sequence[LimitingCell | None],
    estimates: Mapping[str, ParameterEstimate],
    *,
    clustered: bool,
) -> None:
    """Name each node's cell with less information than :data:`THIN_CELL_INFORMATION`.

    The sentence on the intervals speaks of the affected estimates that show one.  Each carries
    the leverage correction.  Where few units decide it, it reads a Student t sized by those
    clusters, or rows on data without clusters.  An affected estimate that is withheld is named
    as withheld.
    """
    clauses = []
    affected: dict[str, None] = {}
    for cell in cells:
        # The tolerance keeps rounding from warning at the threshold itself.
        if cell is None or not cell.information < THIN_CELL_INFORMATION * (1.0 - 1e-9):
            continue
        groups = " and ".join(
            f"{group.rows:,} row{'' if group.rows == 1 else 's'}"
            f"{f' with {group.cell}' if group.cell else ''} at level {group.level}"
            for group in cell.decided_by
        )
        clause = (
            f"at node {cell.node} ({cell.treatment}), the contrast of level {cell.level} against "
            f"level {cell.reference}{f' where {cell.cell}' if cell.cell else ''} holds about "
            f"{cell.information:.1f} rows' worth of information. It rests on {groups}."
        )
        if cell.affected:
            clause += (
                " These estimates take more than half of their variance from those rows: "
                f"{', '.join(cell.affected)}."
            )
            affected.update(dict.fromkeys(cell.affected))
        clauses.append(clause)
    if clauses:
        # With no affected estimate the sentence speaks of the fit's intervals in general.
        read = list(affected) or list(estimates)
        withheld = [name for name in read if not estimates[name].supplies_inference]
        if len(withheld) < len(read):
            intervals = (
                "The intervals there carry a small-sample correction"
                + (
                    f" and read a t distribution sized by the {'clusters' if clustered else 'rows'}"
                    " that decide them"
                    if clustered or any(estimates[name].deciding_df is not None for name in read)
                    else ""
                )
                + ", but a few rows decide them and the learners see few examples there."
            )
            if withheld and affected:
                intervals += f" No interval is reported for {', '.join(withheld)}."
        else:
            intervals = "A few rows decide the estimates there, and the learners see few examples."
        _warn(
            f"{' '.join(clauses)} {intervals} Check positivity on those rows, or drop the feature.",
            PositivityWarning,
            stacklevel=3,
        )


def _warn_statuses(estimates: Mapping[str, ParameterEstimate]) -> None:
    """Warn once per status that withholds an interval.

    A parameter status belongs to the estimates it names, and any other status to the fit.
    """
    statuses = {estimate.inference for estimate in estimates.values()}
    for status in sorted(s for s in statuses if not supplies_inference(s)):
        subject = "this StructuralNestedMean fit takes"
        if status in PARAMETER_STATUSES:
            names = [name for name, item in estimates.items() if item.inference == status]
            subject = f"{', '.join(names)} of this StructuralNestedMean fit " + (
                "takes" if len(names) == 1 else "take"
            )
        _warn(
            f"{subject} the {status!r} status: " + status_record(status).reason,
            UserWarning,
            stacklevel=3,
        )


# ------------------------------------------------------------------------ the result


@hide_parameters("support")
@dataclass(frozen=True)
class StructuralModelCheck:
    """The comparison of the structural contrasts with the nonparametric ones.

    The difference of the two contrast vectors has mean zero when the structural model holds.
    The statistic is a joint Wald statistic over the contrasts against the reference.  It is a
    necessary-condition check and not a test of the model.  On a cross-fitted fit, every
    estimate is the mean over ``n_splits`` fold splits, the first of which is the fit's own.

    Parameters
    ----------
    names : tuple of str
        The contrasts, ``ate_regimen[<regimen> vs <reference>]``.
    structural : ndarray
        The structural point estimates, averaged over the splits.
    nonparametric : ndarray
        The :class:`~cleverly.longitudinal.LTMLE` point estimates on the same rows and
        splits, averaged over the splits.
    covariance : ndarray
        The covariance of the split-averaged difference: the cross-split covariance of the
        difference curves plus the between-split covariance of the difference over
        ``n_splits``.
    statistic : float
        The Wald statistic, ``nan`` when no test is reported.
    df : int
        The degrees of freedom: the number of contrasts.
    pvalue : float
        The tail probability of the Hotelling-type reference law, ``nan`` when no test is
        reported.
    reason : str or None
        Why no test is reported, or ``None``.
    ltmle : LongitudinalResult or None
        The nonparametric fit on the folds of the structural fit, on the first split of a
        repeated one.  ``None`` where that split has two to four folds: ``LTMLE`` reports no
        interval on one such split, and ``nonparametric`` holds the estimates over all splits.
    n_splits : int
        The fold splits behind the estimates: ``1`` for an in-sample fit.
    cautions : tuple
        Findings from both sets of contrasts.
    assumptions : tuple of str
        Conditions of the compared estimates.
    reference_df : float, default=nan
        The Welch-Satterthwaite degrees of freedom of the covariance, the smallest over the
        contrasts.  The p-value reads the Hotelling-type law
        ``F(df, reference_df - df + 1)`` of the scaled statistic, and ``inf`` reads
        chi-squared.  ``nan`` when no statistic is reported.
    """

    cautions: tuple[Any, ...]
    assumptions: tuple[str, ...]
    names: tuple[str, ...]
    structural: FloatArray
    nonparametric: FloatArray
    covariance: FloatArray
    statistic: float
    df: int
    pvalue: float
    reason: str | None
    ltmle: Any
    n_splits: int
    reference_df: float = float("nan")
    support: Support = field(default=UNCLASSIFIED, repr=False)

    @property
    def difference(self) -> FloatArray:
        """The structural minus the nonparametric contrasts."""
        return np.asarray(self.structural - self.nonparametric)

    @property
    def tested(self) -> bool:
        """Whether the check reports a statistic."""
        return self.reason is None

    def summary(self, *, detail: Detail = "short") -> Summary:
        """The two sets of contrasts, the joint test, and how to read it.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds how the check works and what its degrees of freedom mean.

        Returns
        -------
        Summary
            The summary. It prints as text; ``reading`` says what the test means.
        """
        from ._structural_summary import check_summary

        return check_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._structural_summary import check_repr

        return check_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


@dataclass
class StructuralNestedMeanResult(IntervalCheckMixin):
    """The fitted blips, the reference mean and the declared regimen values.

    Behaves as a mapping from parameter name to
    :class:`~cleverly.inference.ParameterEstimate`.  The names are
    ``blip[<treatment>:<level>:<feature>]``, ``ey_reference``, ``ey_regimen[<label>]`` and
    ``ate_regimen[<label> vs <reference>]``.

    Parameters
    ----------
    estimates : dict of str to ParameterEstimate
        The estimates in report order.
    kinds : dict of str to str
        ``"blip"``, ``"reference"``, ``"level"`` or ``"contrast"`` for each name.
    coefficients : tuple of ndarray
        The blip coefficients of each node as :math:`\\Psi_t^\\top`, shape ``(p_t, d_t)``:
        one row per feature and one column per coding component.  On a repeated fit each is
        the reported median.
    psi_curve : ndarray
        The ``(n, P)`` first-order influence curves of the stacked coefficients, before the
        leverage correction that the curves in ``estimates`` carry.  On a repeated fit each
        column is the curve of that coefficient's central split, so columns can come from
        different splits.
    data : LongitudinalData
        The prepared data.
    config : StructuralConfig
        The settings of the fit.
    _repeats : tuple of StructuralRepeat
        One record per split the fit combined: its folds, its seed, its own estimates and
        coefficients, its diagnostics and how many drawn splits it replaced.  One entry on a
        fit with ``repeats=1``.
    provenance : Provenance
        The runtime and data record.
    simultaneous : SimultaneousBands or None
        Joint bands over the regimen parameters, or over the blips with no regimen.
    structural_diagnostics : StructuralDiagnostics
        The positivity and learner record the fit measured: the smallest standardized
        eigenvalue of each diagonal Jacobian block, the share of extreme class
        probabilities, and the learner diagnostics.
    static_regimens : tuple
        The resolved static regimens.
    estimator : StructuralNestedMean
        The settings the fit ran with, which :meth:`check_model` reuses.
    label : str
        The structural condition under which the intervals are valid.
    fit_warnings : tuple of FitWarning
        The package warnings the fit raised, in first-seen order. Set by the fit entry
        point.

    Attributes
    ----------
    assessment_cache : AssessmentCache
        Saved diagnostic and sensitivity outputs. Not a constructor argument, so every
        constructed result owns its own cache.

    See Also
    --------
    StructuralNestedMean : The estimator.
    cleverly.longitudinal.LongitudinalResult : The result of the nonparametric estimators.
    """

    estimates: dict[str, ParameterEstimate]
    kinds: dict[str, str]
    coefficients: tuple[FloatArray, ...]
    psi_curve: FloatArray
    data: LongitudinalData
    config: StructuralConfig
    _repeats: tuple[StructuralRepeat, ...] = field(repr=False)
    provenance: Provenance
    structural_diagnostics: StructuralDiagnostics
    static_regimens: tuple[_StaticRegimen, ...]
    estimator: StructuralNestedMean
    label: str
    simultaneous: SimultaneousBands | None = None
    #: The warnings the fit raised (:mod:`cleverly._warnings`), so a summary printed later
    #: still names them.
    fit_warnings: tuple[FitWarning, ...] = ()
    #: Assessment results keyed by operation and normalized arguments. ``init=False``, as
    #: on :class:`~cleverly.longitudinal.LongitudinalResult`, so a mapping handed to the
    #: constructor by ``dataclasses.replace`` cannot answer for another fit.
    assessment_cache: AssessmentCache = field(
        default_factory=AssessmentCache, init=False, repr=False
    )

    #: The assessment family: one declaration per assessment operation in
    #: :data:`cleverly.assessment.ASSESSMENT_CAPABILITIES`. A structural fit is not a
    #: :class:`~cleverly.longitudinal.LongitudinalResult`: it holds no regimen plans and
    #: no targeting state, so the longitudinal declarations do not describe it.
    assessment_family: ClassVar[str] = "structural"
    #: The method identity of the result.
    fitted_method: ClassVar[str] = "snmm"

    # ------------------------------------------------------------------ repeats

    @property
    def repeats(self) -> tuple[StructuralRepeat, ...] | tuple[StructuralSplit, ...]:
        """One raw draw for a solo fit, otherwise diagnostics without split intervals."""
        if len(self._repeats) < 2:
            return self._repeats
        return tuple(
            StructuralSplit(
                folds=draw.folds,
                seed=draw.seed,
                estimates=split_points(draw.estimates),
                coefficients=draw.coefficients,
                psi_curve=draw.psi_curve,
                pure_curves=draw.pure_curves,
                structural_diagnostics=draw.structural_diagnostics,
                fold_redraws=draw.fold_redraws,
                learner_redraws=draw.learner_redraws,
                fitted_learners=draw.fitted_learners,
                redraws=draw.redraws,
            )
            for draw in self._repeats
        )

    @property
    def n_repeats(self) -> int:
        """How many splits into folds the fit combined."""
        return len(self._repeats)

    @property
    def folds(self) -> Folds:
        """The realized outer folds of a fit that drew one split.

        Raises
        ------
        CapabilityError
            On a repeated fit, which holds one split per entry of :attr:`repeats` and no
            single split of its own.
        """
        refuse_after_repeats(
            self.n_repeats,
            operation="result.folds",
            text=(
                f"the fit combines {self.n_repeats} splits into folds, and no one of them is "
                "the fit's split"
            ),
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Read result.repeats[r].folds for the split of draw r.",
        )
        return self._repeats[0].folds

    @property
    def fitted_learners(self) -> FittedLearners | None:
        """The fitted fold learners under ``keep_learners=True``, else ``None``.

        Each fold's fitted nuisance learners (:class:`~cleverly.learners.kept.FittedLearners`)
        of a fit that drew one split.

        Raises
        ------
        CapabilityError
            On a repeated fit, whose learners belong to its splits.
        """
        refuse_after_repeats(
            self.n_repeats,
            operation="result.fitted_learners",
            text=(
                f"the fit combines {self.n_repeats} splits into folds, each with its own "
                "fitted learners, and no one set is the fit's"
            ),
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Read result.repeats[r].fitted_learners for the learners of draw r.",
        )
        return self._repeats[0].fitted_learners

    def repeat_spread(self) -> RepeatSpread:
        """Split spread of each estimate across the splits of a repeated fit.

        A diagnostic and not a standard error: the standard deviation of the splits'
        estimates on the inference scale.  The reported variance already carries this spread
        through the median rule.

        Returns
        -------
        RepeatSpread
            The standard deviation across the splits, per reported estimand.

        Raises
        ------
        CapabilityError
            On a fit with one split.
        """
        return repeat_spread(
            self.estimates,
            [
                {name: estimate.psi for name, estimate in repeat.estimates.items()}
                for repeat in self._repeats
            ],
        )

    def _draw_estimates(self) -> list[dict[str, ParameterEstimate]]:
        """Each split's estimates of the reported names, under the precedent of their statuses.

        They carry no sparse label: the report takes it after the splits are combined, and a
        derived estimate reads it for itself (:meth:`contrast`).
        """
        return with_precedent_status(
            [{name: repeat.estimates[name] for name in self} for repeat in self._repeats]
        )

    # ------------------------------------------------------------- mapping API

    def __getitem__(self, name: str) -> ParameterEstimate:
        try:
            return self.estimates[name]
        except KeyError:
            raise KeyError(
                f"{name!r} was not estimated; this fit reports {list(self.estimates)}"
            ) from None

    def __iter__(self) -> Iterator[str]:
        return iter(self.estimates)

    def __len__(self) -> int:
        return len(self.estimates)

    def keys(self) -> Any:
        """The parameter names in report order.

        Returns
        -------
        KeysView of str
            The keys of ``estimates``.
        """
        return self.estimates.keys()

    def values(self) -> Any:
        """The estimates in report order.

        Returns
        -------
        ValuesView of ParameterEstimate
            The values of ``estimates``.
        """
        return self.estimates.values()

    def items(self) -> Any:
        """The ``(name, estimate)`` pairs in report order.

        Returns
        -------
        ItemsView of (str, ParameterEstimate)
            The items of ``estimates``.
        """
        return self.estimates.items()

    def __contains__(self, name: object) -> bool:
        return name in self.estimates

    # --------------------------------------------------------------- inference

    @property
    def estimate(self) -> ParameterEstimate:
        """The sole estimate, refusing ambiguity on a multi-parameter result."""
        return sole_estimate(self.estimates)

    @property
    def inference_status(self) -> InferenceStatus:
        """The inference status of the fit.

        ``"influence_curve"`` is the interval status.  The structural condition
        :attr:`label` states what the interval is valid for.
        """
        return reported_status(self.estimates)

    @property
    def n(self) -> int:
        """The number of rows."""
        return self.data.n

    def psi(self, name: str | None = None) -> float:
        """Return a point estimate by parameter name.

        Parameters
        ----------
        name : str or None
            The parameter name.  ``None`` is allowed when the fit reported one.

        Returns
        -------
        float
            The point estimate.
        """
        return self.estimate.psi if name is None else self[name].psi

    @property
    def influence_curves(self) -> dict[str, FloatArray]:
        """The influence curves by parameter name."""
        return estimate_curves(self.estimates)

    def covariance(self, names: Sequence[str] | None = None) -> FloatArray:
        """Return the joint covariance of selected estimates.

        Parameters
        ----------
        names : sequence of str or None
            Names in output order.  ``None`` selects all estimates.

        Returns
        -------
        ndarray
            The covariance of the estimators, at the cluster level on a clustered fit.  On a
            repeated fit it is the matrix rule of Chernozhukov et al. (2018, equation 3.14) for
            the selected vector: each split's covariance plus the outer product of its
            displacement from the coordinatewise median, at the split whose matrix has the
            median operator norm.  A one-name selection is the reported variance exactly.
        """
        if self.n_repeats > 1:
            chosen = select_estimates(self.estimates, names)
            return median_covariance(self._draw_estimates(), chosen, cluster=self.data.cluster)
        return estimate_covariance(self.estimates, names, cluster=self.data.cluster)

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
        """Return a smooth function of estimates with joint delta-method inference.

        Parameters
        ----------
        function : callable
            A smooth scalar function of the selected estimates.
        names : sequence of str
            The names passed to ``function`` in order.
        name : str or None
            The name of the derived estimate.
        scale : str
            The reported scale.
            Omitting the scale uses difference inference. Forest plots then say
            "Contrast" unless the estimate records the two means it subtracts.
        gradient : callable or None
            The analytic gradient.  ``None`` uses central differences.
        transform : Transform or None
            The map the interval is computed on.

        Returns
        -------
        ParameterEstimate
            The derived estimate.  It counts the rows or clusters that decide the contrast
            itself, so its degrees of freedom, its label and whether its interval is withheld
            can differ from its inputs' (Notes of :class:`StructuralNestedMean`).  On a
            repeated fit it is computed in every split from that split's estimates and
            combined by the median rule on its inference scale: the median of the per-split
            values, not the function of the median estimates.
        """
        records: list[_Decided] = []
        check_transform_scale(scale, transform)
        select_estimates(self.estimates, names)

        def per_draw(index: int, estimates: Mapping[str, ParameterEstimate]) -> ParameterEstimate:
            return smooth_contrast(
                estimates,
                function,
                names,
                n=self.n,
                cluster=self.data.cluster,
                alpha=self.config.alpha_sig,
                name=name,
                scale=scale,
                gradient=gradient,
                transform=None if self.n_repeats > 1 else transform,
                reference_of=self._derived_reference(index, names, records),
            )

        draws = self._draw_estimates()
        if self.n_repeats > 1:
            derived = median_derived(
                draws, indexed=per_draw, transform=transform, cluster=self.data.cluster
            )
        else:
            derived = per_draw(0, draws[0])
        return _with_label(derived, records)

    def _derived_reference(
        self, index: int, names: Sequence[str], records: list[_Decided]
    ) -> DerivedReference | None:
        """The status and degrees of freedom of a function of ``names`` on one split.

        The smallest degrees of freedom of the inputs is the wrong rule.  A difference of two
        levels cancels their dense own terms and keeps the thin noise, so it can rest on fewer
        units than either level, and a combination of two withheld blips can rest on many.  The
        derived estimate therefore reads its own gradient and its own curve, as every reported
        estimate does.  What decides it is added to ``records``, for its label.  ``None`` keeps
        the rule of the inputs: a split with no :attr:`StructuralRepeat.reference_design`.
        """
        design = self._repeats[index].reference_design
        if design is None:
            return None
        clusters = _cluster_reference(self.data)
        clustered = _is_clustered(self.data)

        def reference(slopes: Sequence[float], curve: FloatArray) -> DerivedStamp:
            coefficients: dict[str, float] = {}
            for name, slope in zip(names, slopes, strict=True):
                coefficients[name] = coefficients.get(name, 0.0) + float(slope)
            decided = design.decided(coefficients)
            records.append(decided)
            withheld, df = deciding_df_reference(decided.df)
            if withheld is not None or decided.withheld:
                return DerivedStamp(withheld=FEW_DECIDING_UNITS_STATUS)
            if clusters is None:
                return DerivedStamp(deciding_df=df)
            if clustered:
                own = replace(clusters, deciding_df={_DERIVED: decided.df})
                return DerivedStamp(reference_df=own.reference_df(_DERIVED, curve))
            # Clusters of one row each: the fields of the fit without clusters, as in _sized.
            fitted = clusters.reference_df(_DERIVED, curve)
            if df is None or fitted is None:
                return DerivedStamp(reference_df=fitted, deciding_df=df)
            return DerivedStamp(reference_df=min(df, fitted))

        return reference

    def blip(self, node: int | str) -> FloatArray:
        """The blip coefficients of one node, as :math:`\\Psi_t^\\top`.

        Parameters
        ----------
        node : int or str
            The node counted from one, or its treatment column.

        Returns
        -------
        ndarray
            The ``(p_t, d_t)`` matrix: one row per feature and one column per coding component.
            It is the transpose of :math:`\\Psi_t` in the model, which has one row per coding
            component.
        """
        time = node if isinstance(node, int) else self.config.treatment_names.index(node) + 1
        return np.asarray(self.coefficients[time - 1])

    # -------------------------------------------------------------- model check

    def check_model(
        self,
        *,
        q_bounds: tuple[float, float] | None = None,
        rank_floor: float = RANK_FLOOR,
        n_splits: int | None = None,
    ) -> StructuralModelCheck:
        """Compare the structural contrasts with the nonparametric contrasts.

        The check fits :class:`~cleverly.longitudinal.LTMLE` on the same rows, weights,
        clusters and folds.  Both estimators are asymptotically linear, so the difference of
        the two contrast vectors is asymptotically normal with the covariance of the
        difference of the two curves.  The mean is zero under the structural model.  The
        joint Wald statistic has one degree of freedom per contrast.  A rejection says that
        the model fails for these contrasts.  A non-rejection does not confirm the model.

        The two contrasts nearly cancel, so the difference has a much smaller variance than
        either estimator.  On a cross-fitted fit, the second-order remainder of each
        estimator depends on the fold split, and the curves do not carry it.  It is
        negligible against either estimator but not against the difference, so at 2 folds a
        check on one split rejects a correct model too often.  The check therefore
        refits both estimators on ``n_splits - 1`` further splits and tests the mean
        difference (Chernozhukov et al. 2018, *Econometrics Journal* 21(1), Section 3.4).
        Given the data, the splits are independent draws, so the between-split covariance
        over ``n_splits`` is the split part of the variance.  The covariance of curves from
        two different splits estimates the first-order part, free of each curve's own split
        noise.  An in-sample fit has no split, and its check reads the curves of the fit.
        A repeated fit already holds independent splits: the check reads each split's
        structural estimates and curves (:attr:`repeats`), fits the nonparametric estimator on
        each of those splits, and refits no structural estimator, so it refuses an
        ``n_splits`` other than its own count of splits.

        The covariance is itself an estimate.  Under weak positivity a few rows carry large
        inverse weights and most of the variance, so the covariance has few effective degrees
        of freedom, and a chi-squared reference rejects a correct model too often.  The check
        computes the Welch-Satterthwaite degrees of freedom ``nu`` of each diagonal entry and
        takes the smallest.  It reads ``T (nu - k + 1) / (nu k)`` against ``F(k, nu - k + 1)``,
        the Hotelling law of a Wald statistic whose covariance has ``nu`` degrees of freedom.
        With ``nu`` at most ``k - 1`` it reports no test.  For large ``nu`` this is the
        chi-squared law.  The correction concerns the reference law only.  When the
        nonparametric estimator under-covers at this sample size, a non-rejection carries
        less information, and ``reference_df`` says how much.

        Parameters
        ----------
        q_bounds : tuple of float or None, default=None
            The known support of a continuous outcome.  A cross-fitted fit of a continuous
            outcome needs it, as :class:`~cleverly.longitudinal.LTMLE` does.
        rank_floor : float, default=1e-6
            The ratio of the smallest eigenvalue of the difference covariance to the largest
            eigenvalue of the two contrast covariances, below which the check reports no
            test.  A feature map that saturates the contrasts makes the two curves nearly
            equal.
        n_splits : int or None, default=None
            The fold splits of a cross-fitted check, the fit's own included; ``None`` takes 5
            on a one-split fit.  It must be at least 2, because one split cannot estimate the
            between-split covariance.  Each further split refits both estimators.  An
            in-sample fit ignores it.  A repeated fit uses its own ``R`` splits, so it takes
            ``None`` or ``R`` only.

        Returns
        -------
        StructuralModelCheck
            The contrasts, their difference, the covariance and the statistic.

        Raises
        ------
        CapabilityError
            For a continuous node (``INVALID_DECLARATION``), a blip feature that reads a
            time-varying covariate (``IMPLEMENTATION_GAP``), a status that supplies no
            inference (``INFERENCE_GAP``), fewer than two regimens, or a cross-fitted
            continuous outcome with no ``q_bounds``.
        ValueError
            For ``n_splits`` below 2, or for an ``n_splits`` other than ``R`` on a fit of
            ``R`` splits.
        """
        if n_splits is not None and (
            isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2
        ):
            raise ValueError(f"n_splits must be an integer of at least 2; got {n_splits!r}")
        if self.n_repeats > 1 and n_splits is not None and n_splits != self.n_repeats:
            raise ValueError(
                f"the check of a repeated fit uses the fit's {self.n_repeats} splits, so it "
                f"takes no n_splits={n_splits}. Omit n_splits, or refit with "
                f"repeats={n_splits}."
            )
        if n_splits is None:
            n_splits = 5
        data = self.data
        if self.config.reads_covariates:
            raise CapabilityError.from_refusal(_COVARIATE_FEATURE_REFUSAL)
        if any(node.continuous for node in self.config.nodes):
            raise _invalid(
                "the model check compares the structural contrast with the nonparametric "
                "contrast, and a continuous static dose has no nonparametric counterpart: it is "
                "not pathwise differentiable in the nonparametric model. The structural "
                "model is what makes the static dose level regular"
            )
        if len(self.static_regimens) < 2:
            raise _invalid(
                "the model check compares contrasts, so it needs at least two static regimens"
            )
        names = tuple(name for name, kind in self.kinds.items() if kind == "contrast")
        # A withheld blip that no tested contrast reads leaves the check alone.
        tested = {name: self.estimates[name].inference for name in names}
        for subject, status in [
            ("the fit", self.inference_status),
            *((f"the contrast {name!r}", status) for name, status in tested.items()),
        ]:
            if not supplies_inference(status):
                record = status_record(status)
                raise CapabilityError(
                    f"{subject} takes the {status!r} status, so its curve is a "
                    "diagnostic and a Wald statistic over it has no reference law.",
                    reason=RefusalReason.INFERENCE_GAP,
                    alternative=record.alternative or "Cross-fit the structural fit.",
                )
        own = self._repeats[0].folds
        if data.family != "binomial" and not own.is_single and q_bounds is None:
            raise _invalid(
                "a cross-fitted nonparametric fit of a continuous outcome needs the known "
                "outcome support",
                alternative="Pass q_bounds=(lower, upper) to check_model.",
            )
        splits = [repeat.folds for repeat in self._repeats]
        if self.n_repeats == 1 and not own.is_single:
            splits += [
                random_partition(data.n, own.n_folds, cluster=data.cluster, seed=seed)
                for seed in _split_seeds(self.estimator.random_state, n_splits - 1)
            ]
        structural_rows: list[FloatArray] = []
        nonparametric_rows: list[FloatArray] = []
        curves: list[FloatArray] = []
        first: Any = None
        compared: list[ParameterEstimate] = []
        for index, folds in enumerate(splits):
            try:
                structural_fit = (
                    self._repeats[index]
                    if index < self.n_repeats
                    else self._refit(folds)._repeats[0]
                )
                fit = self._nonparametric(folds, q_bounds)
            except DataError as error:
                if index == 0:
                    raise
                raise DataError(
                    f"the model check refits both estimators on {len(splits) - 1} further "
                    f"fold splits, and split {index + 1} failed: {error}"
                ) from error
            clipped = clips_materially(fit)
            for name in names:
                compared.extend((structural_fit.estimates[name], fit[name]))
                own_status = structural_fit.estimates[name].inference
                if not supplies_inference(own_status):
                    # The reported statuses passed above, so this is one of the further splits.
                    raise CapabilityError(
                        f"the model check refits on {len(splits) - 1} further fold splits, and on "
                        f"split {index + 1} the contrast {name!r} takes the {own_status!r} status, "
                        "so it supplies no interval to compare with.",
                        reason=RefusalReason.INFERENCE_GAP,
                        alternative=status_record(own_status).alternative
                        or "Drop the regimen that rests on few rows.",
                    )
                if clipped or not fit[name].supplies_inference:
                    status = TRUNCATED_CUMULATIVE_STATUS if clipped else fit[name].inference
                    raise CapabilityError(
                        f"the nonparametric fit takes the {status!r} status, so "
                        "its curve supplies no interval to compare with.",
                        reason=RefusalReason.INFERENCE_GAP,
                        alternative=(
                            "Compare the point estimates."
                            if clipped
                            else "Fit LTMLE with more clusters, or compare the point estimates."
                        ),
                    )
            if index == 0:
                first = fit
            structural_rows.append(np.array([structural_fit.estimates[name].psi for name in names]))
            nonparametric_rows.append(np.array([fit[name].psi for name in names]))
            curves.append(
                np.column_stack(
                    [
                        # The first-order curves: the difference can be exactly zero, and a
                        # correction of one side alone would give it a variance.
                        structural_fit.pure_curves[name] - fit[name].influence_curve
                        for name in names
                    ]
                )
            )
        structural = np.mean(structural_rows, axis=0)
        nonparametric = np.mean(nonparametric_rows, axis=0)
        cluster = data.cluster
        centring = data.weights if data.is_weighted else None
        covariance = _split_covariance(
            np.asarray(structural_rows) - np.asarray(nonparametric_rows),
            curves,
            cluster,
            centring,
        )
        scale = max(
            float(
                np.linalg.eigvalsh(
                    influence_covariance(
                        np.column_stack([self._repeats[0].pure_curves[n] for n in names]),
                        cluster,
                        centring=centring,
                        positive_count=int(np.count_nonzero(data.weights)),
                    )
                )[-1]
            ),
            float(
                np.linalg.eigvalsh(
                    influence_covariance(
                        np.column_stack([first[n].influence_curve for n in names]),
                        cluster,
                        centring=centring,
                        positive_count=int(np.count_nonzero(data.weights)),
                    )
                )[-1]
            ),
        )
        eigenvalues = np.linalg.eigvalsh(covariance)
        reason: str | None = None
        statistic = pvalue = reference_df = float("nan")
        if not eigenvalues[0] > rank_floor * scale:
            reason = (
                f"the difference covariance has the smallest eigenvalue {eigenvalues[0]:.3g}, "
                f"below {rank_floor:g} times the contrast covariance scale {scale:.3g}. The "
                "blip features make the structural contrasts nearly equal to the "
                "nonparametric ones, so the difference carries no information"
            )
            if len(splits) > 1:
                remedy = "Fit with more repeats" if self.n_repeats > 1 else "Pass a larger n_splits"
                reason += (
                    f", or {len(splits)} splits estimate the covariance too coarsely. "
                    f"{remedy} to tell the two apart"
                )
        else:
            gap = structural - nonparametric
            statistic = float(gap @ np.linalg.solve(covariance, gap))
            k = len(names)
            reference_df = _satterthwaite_df(
                np.asarray(structural_rows) - np.asarray(nonparametric_rows),
                curves,
                cluster,
                covariance,
            )
            pvalue = _wald_pvalue(statistic, k, reference_df)
            if np.isnan(pvalue):
                statistic = float("nan")
                reason = (
                    f"the difference covariance has {reference_df:.2f} Satterthwaite degrees "
                    f"of freedom, not more than {k - 1}, so the Wald statistic over {k} "
                    "contrasts has no reference law. A few rows carry most of the variance, "
                    "which weak positivity of a regimen causes"
                )
        from .._cautions import findings, notes

        return StructuralModelCheck(
            cautions=findings(compared),
            assumptions=notes(compared),
            names=names,
            structural=structural,
            nonparametric=nonparametric,
            covariance=covariance,
            statistic=statistic,
            df=len(names),
            pvalue=pvalue,
            reason=reason,
            ltmle=None if 1 < splits[0].n_folds < MIN_SINGLE_SPLIT_FOLDS else first,
            n_splits=len(splits),
            reference_df=reference_df,
            support=combine_support(
                [
                    *(self[name].support for name in names),
                    *(first[name].support for name in names),
                ]
            ),
        )

    def _refit(self, folds: Folds) -> StructuralNestedMeanResult:
        """Refit the structural estimator on these rows with another fold split."""
        # The check reads the curves and the estimates; the refit builds no band.
        return self.estimator.refit(self.data, frozen_folds=(folds,))

    def _nonparametric(self, folds: Folds, q_bounds: tuple[float, float] | None) -> Any:
        """Fit LTMLE for the static regimens on these rows with this fold split."""
        settings = self.estimator
        nonparametric_fit = LTMLE(
            [Regimen(r.label, r.values) for r in self.static_regimens],
            reference=self.config.reference,
            outcome_learner=settings.outcome_learner,
            treatment_learner=settings.treatment_learner,
            n_folds=folds.n_folds,
            learner_folds=settings.learner_folds,
            q_bounds=q_bounds,
            alpha_sig=settings.alpha_sig,
            simultaneous=False,
            random_state=settings.random_state,
            n_jobs=settings.n_jobs,
        )
        # The split is the structural fit's own, so both estimators hold out the same rows. The
        # structural fit passed its fold rule, and the check adds the spread between its splits.
        nonparametric_fit._exempt_fold_floor = True
        nonparametric_fit._folds = lambda _data, _seed=None: folds  # type: ignore[assignment]
        # The test reads curves and not intervals, so the bound ratio marks no estimate here.
        # ``clips_materially`` refuses for the bound, and every other status stays visible.
        nonparametric_fit._truncation_mode = lambda: "off"  # type: ignore[method-assign]
        with _suppressed():
            return nonparametric_fit.fit(self.data)

    # ----------------------------------------------------------------- reports

    @property
    def diagnostics(self) -> Any:
        """The diagnostics facade: ``refute`` runs, and every other row refuses or redirects.

        The positivity and learner record the fit measured is
        :attr:`structural_diagnostics`, to which the ``support`` and ``nuisance_models`` rows
        redirect.
        """
        from ..assessment import DiagnosticsFacade

        return DiagnosticsFacade(self)

    def validate(self) -> Any:
        """Run the inexpensive default battery without refitting.

        Returns
        -------
        ValidationReport
            One item per validated check; on a structural fit each states its refusal or
            redirect.
        """
        from ..assessment import validate_result

        return validate_result(self)

    def assess(
        self,
        *,
        include_refits: bool = False,
        include_retargets: bool = False,
        arguments: Mapping[str, Mapping[str, Any]] | None = None,
        random_state: int | None = None,
    ) -> Any:
        """Run the applicable post-fit assessment battery.

        ``refute`` refits the structural estimator, so it runs only with
        ``include_refits=True``; every sensitivity row refuses on a structural fit.

        Parameters
        ----------
        include_refits : bool
            Run requested operations that refit nuisance models.
        include_retargets : bool
            Include moderate retargets.
        arguments : mapping or None
            Per-operation keyword arguments.
        random_state : int or None
            Common seed for stochastic refit operations.

        Returns
        -------
        AssessmentReport
            Validation, diagnostics, and sensitivity in one report.
        """
        from ..assessment import assess_result

        return assess_result(
            self,
            include_refits=include_refits,
            include_retargets=include_retargets,
            arguments=arguments,
            random_state=random_state,
        )

    @property
    def sensitivity(self) -> Any:
        """The sensitivity-analysis facade.

        Every row refuses on a structural fit, with its reason code and the roadmap item
        that tracks the derivation.
        """
        from ..assessment import SensitivityFacade

        return SensitivityFacade(self)

    @property
    def replayability(self) -> Any:
        """Which assessment operations survive from the stored structural artifacts."""
        from ..assessment import replayability

        return replayability(self)

    def save(self, path: Any) -> Any:
        """Persist the fitted result to a trusted joblib artifact.

        The artifact records :data:`cleverly.__version__`.  A load by a different version
        warns with :class:`~cleverly.exceptions.VersionMismatchWarning`.

        Parameters
        ----------
        path : path-like
            Destination file.

        Returns
        -------
        Path
            The destination path.
        """
        from ..estimators.serialize import save as _save

        return _save(self, path)

    def to_frame(self) -> Any:
        """One row per reported parameter, in the backend the data came from.

        Returns
        -------
        dataframe
            The columns of a point-treatment report, plus ``kind`` (``blip``, ``reference``,
            ``level`` or ``contrast``) and ``model``, the structural condition under which the
            interval is valid.
            A fit with a simultaneous band adds ``simultaneous_lower``, ``simultaneous_upper``
            and the band's ``simultaneous_cautions``,
            ``simultaneous_caution_counts`` and ``simultaneous_assumptions``.
            These are null on a row the band leaves out.
        """
        rows = [estimate.to_dict() for estimate in self.estimates.values()]
        keys = list(dict.fromkeys(key for row in rows for key in row))
        for row, estimate in zip(rows, self.estimates.values(), strict=True):
            if "inference" in keys:
                row.setdefault("inference", display_status(estimate.inference))
        payload = columns_of(rows)
        payload["kind"] = [self.kinds[name] for name in self.estimates]
        payload["model"] = [self.label for _ in self.estimates]
        payload.update(band_columns(self.simultaneous, list(self.estimates), "simultaneous"))
        return self.data.frame_like(payload)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """The estimates, what each row means, the blip features and the model condition.

        Parameters
        ----------
        detail : {"short", "full"}, default="short"
            ``"full"`` adds the assumptions, the settings and diagnostics in words, the
            method and the study description.

        Returns
        -------
        Summary
            The summary. It prints as text and renders as HTML in a notebook.
        """
        from ._structural_summary import structural_summary

        return structural_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._structural_summary import structural_repr

        return structural_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


# ---------------------------------------------------------------------- one-call form


def snmm(
    data: Any,
    *,
    outcome: str,
    treatment: Sequence[str],
    baseline: Sequence[str],
    regimens: Any = None,
    time_varying: Sequence[Sequence[str]] | None = None,
    censoring: Sequence[str] | None = None,
    id: str | None = None,
    weights: str | None = None,
    weights_type: str = "probability",
    weights_estimated: bool = False,
    family: str = "auto",
    continuous_treatment: Sequence[str] = (),
    **kwargs: Any,
) -> StructuralNestedMeanResult:
    """One-call structural nested mean model, mirroring :func:`cleverly.longitudinal.ltmle`.

    Parameters
    ----------
    data : DataFrame or LongitudinalData
        One wide frame, or a container that has already read the columns.
    outcome : str
        The end-of-study outcome column.
    treatment : sequence of str
        The treatment column of each node, in time order.
    baseline : sequence of str
        The covariates measured before any treatment.
    regimens : mapping, sequence, or None
        Static regimens, as for :class:`StructuralNestedMean`.
    time_varying : sequence of sequence of str or None
        The covariates measured before the treatment of each node.
    censoring : sequence of str or None
        Refused when it names a column.
    id : str or None
        A cluster column.
    weights : str or None
        A column of known observation weights.
    weights_type : str
        How to read ``weights``.
    weights_estimated : bool
        Declare that the weights came out of a fitted model.
    family : {"auto", "binomial", "gaussian"}
        The outcome family.
    continuous_treatment : sequence of str
        The treatment columns that hold a dose.
    **kwargs : Any
        The remaining :class:`StructuralNestedMean` settings.

    Returns
    -------
    StructuralNestedMeanResult
        The blips, the reference mean, and the declared regimen means and contrasts.

    See Also
    --------
    StructuralNestedMean : The estimator class and its settings.

    Examples
    --------
    >>> from cleverly.datasets import make_longitudinal
    >>> from cleverly.learners import GLM
    >>> from cleverly.longitudinal import snmm
    >>> frame, _ = make_longitudinal(n=300, seed=0, censoring=False)
    >>> result = snmm(
    ...     frame,
    ...     outcome="Y",
    ...     treatment=["A1", "A2"],
    ...     baseline=["W1", "W2"],
    ...     time_varying=[[], ["L2"]],
    ...     outcome_learner=GLM(family="binomial"),
    ...     treatment_learner=GLM(family="binomial"),
    ...     n_folds=5,
    ...     random_state=0,
    ... )
    >>> "ey_reference" in result
    True
    """
    return StructuralNestedMean(regimens, **kwargs).fit(
        data,
        outcome=outcome,
        treatment=treatment,
        baseline=baseline,
        time_varying=time_varying,
        censoring=censoring,
        id=id,
        weights=weights,
        weights_type=weights_type,
        weights_estimated=weights_estimated,
        family=family,
        continuous_treatment=continuous_treatment,
    )


def _factor_label(rest: tuple[_Factor, ...], level: int) -> str:
    """The kept-learner name of one treatment-side regression: its factors and coding level."""
    factors = "*".join(f"{f.kind}{f.node}.{f.index}" for f in rest) or "1"
    return f"{factors}[{level}]"
