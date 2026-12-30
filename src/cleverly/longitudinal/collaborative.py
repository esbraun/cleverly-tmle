r"""Collaborative TMLE for a time-to-event outcome under a baseline treatment.

Stitelman and van der Laan (2010), *The International Journal of Biostatistics* 6(1),
Article 21, Sections 10 and 11.  The parameter is the treatment-specific risk
:math:`F_a(t) = 1 - \psi_a(t)`, with :math:`\psi_a(t) = E_W S(t \mid a, W)` the survival of
their (4), for one binary baseline treatment held over every node, baseline covariates,
one event type and right censoring.  The targeting step is the hazard fluctuation of
:func:`~cleverly.longitudinal.hazard.solve_per_horizon`, their (16): the treatment
mechanism :math:`g_1` and the censoring hazard :math:`g_2` are held fixed while the event
hazard moves.

What the collaborative step selects is the pair :math:`(g_1, g_2)`.  For each horizon
:math:`t` and each static arm :math:`a` the selector builds a greedy sequence of moves.
:math:`M_0` is an intercept-only main-term logistic :math:`g_1` and a :math:`g_2` pooled over
the person-nodes at risk of censoring with one indicator per node.  Each move adds one
baseline covariate to :math:`g_1`, or one term of :math:`\{A\} \cup W` to :math:`g_2`,
whichever gives the targeted fit with the smallest penalized risk.  When no move lowers the
risk strictly, the current targeted hazards become the new initial fit and the search runs
again from them.  If that pass finds no strict improvement either, its best move is taken
(van der Laan and Gruber 2010; the source states no rule for this case).  The number of moves
is chosen by ``selection_folds``-fold cross-validation of the penalized risk, summed over the
folds, and the full-data sequence is cut there.

The risk of a targeted fit on a set of rows :math:`V` is the negative weighted binomial
log-likelihood of its event hazard over the person-nodes at risk at :math:`k \le t`, plus the
printed penalty (24) of the source,

.. math::

    \operatorname{pen}_a(V) = \frac{1}{|V|} \sum_{i \in V} \sum_{k \le t}
        \frac{1}{\pi_k(a, W_i)} \frac{\hat S(t \mid a, W_i)}{\hat S(k \mid a, W_i)}
        \hat\lambda_k(a, W_i)\bigl(1 - \hat\lambda_k(a, W_i)\bigr),

where :math:`\pi_k` is the candidate's bounded cumulative :math:`g_1 \prod_{s \le k} c_s`
that the targeting divides by, and :math:`\hat\lambda`, :math:`\hat S` are the initial
hazards.  The penalty is not the influence-curve variance: that variance squares the survival
ratio and carries an at-risk factor.  The printed form is the one the source's simulations
used.

The source orders the event before censoring within an interval.  The container orders
censoring at node :math:`k` before the event there, so the container's :math:`c_k` is the
source's :math:`1 - g_2(k - 1)`, and :math:`G_k` is the source's product when
:math:`c_1 \equiv 1`, which every :meth:`~cleverly.longitudinal.LongitudinalData.from_time_to_event`
container holds.

The source states no theorem, so a fit reports points: every estimate takes the
``"working_mechanism_plugin"`` status, with the hazard influence curve at the selected state
kept as ``plugin_std_error`` and ``plugin_interval``.  F18 in ``docs/roadmap.md`` reopens
inference.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, NamedTuple

import numpy as np
from scipy.special import expit, xlogy

from .._inference_status import InferenceStatus, precedent_status
from .._planned_fits import PlanBuilder, SearchWork, SerialWork
from .._refusal import NO_ALTERNATIVE, Refusal, RefusalReason
from .._typing import BoolArray, FloatArray, Learner
from .._warnings import warn as _warn
from ..exceptions import (
    CapabilityError,
    ConvergenceWarning,
    LongitudinalError,
    MethodConfigurationError,
)
from ..inference.multiplier import (
    DEFAULT_BAND_REFERENCE,
    DEFAULT_BAND_SCALE,
    DEFAULT_KIND,
    DEFAULT_N_REPLICATES,
)
from ..learners.crossfit import Folds, make_folds
from ..learners.glm import _active_columns, _active_columns_blocked
from ..utils.bounds import bound
from ._fit_cache import frozen
from ._selection_cost import SplitShape, selection_core_seconds
from .data import LongitudinalData
from .estimator import (
    LTMLE,
    LongitudinalResult,
    _fit_key,
    _frozen_plans,
    _HazardBlock,
    _HazardReplay,
    _LongitudinalReplayRecipe,
    _Preflight,
    _Reported,
)
from .hazard import (
    FallbackNeeded,
    HazardFit,
    HazardInputs,
    HazardState,
    InitialHazards,
    ScoredRows,
    fit_hazards,
    hazard_floors,
    hazard_inputs,
    influence,
    level_label,
    plan_hazards,
    solve_per_horizon,
    walk_cells,
    walk_loss,
)
from .msm import RegimenMSM
from .regimen import DynamicRegimen, Plan, resolve_regimens
from .separable import split_separable
from .sequential import Mechanism, NodeBound, RegimenFit

if TYPE_CHECKING:
    from .._summary import Detail, Summary

__all__ = [
    "PENALTY_FORM",
    "SurvivalCTMLE",
    "SurvivalSelection",
    "source_penalty",
    "survival_design_refusal",
]

#: The penalty the selector adds: the printed (24) of Stitelman and van der Laan (2010).
PENALTY_FORM: Final = "printed_24"
#: How the penalty enters the risk: the loss summed over the scored rows, plus the penalty.
COMBINATION: Final = "sum_loss_plus_penalty"
#: The clip of each hazard inside the selection loss, as point ``CTMLE.loss`` clips.
_LOSS_EPS: Final = 1e-12
#: The retention a fold node holds when every eligible training row is censored there.
_HELD_RETENTION: Final = 1e-12
#: The kind of a node a mechanism holds instead of fitting.
NO_CENSORING: Final = "no_censoring"
ALL_CENSORED: Final = "all_censored"
#: The Newton settings of the main-term logistic fits, those of :class:`~cleverly.learners.GLM`.
_GLM_MAX_ITER: Final = 100
_GLM_TOL: Final = 1e-10
_SEPARATION_ETA: Final = 30.0
_GLM_HALVINGS: Final = 30
#: The most rows of one block of the pooled censoring design (:class:`_StackedDesign`).
_G2_BLOCK_ROWS: Final = 65_536
#: The treatment column's name in the censoring pool.
TREATMENT_TERM: Final = "A"

_ESTIMATOR_ALTERNATIVE = (
    "Fit LTMLE(survival_model='hazard') for the hazard TMLE with a fitted treatment and "
    "censoring mechanism."
)

# ----------------------------------------------------------------------------- refusals

CAUSES_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE selects the mechanisms of a time-to-event outcome with one event type, "
    "and this fit declares two or more causes. Stitelman and van der Laan (2010) define one "
    "event type, and no source states a cause-specific penalty.",
    alternative=_ESTIMATOR_ALTERNATIVE,
    roadmap="X62",
)
ELIMINATE_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE does not take eliminate=. An eliminated cause adds a third mechanism, the "
    "competing factor, which the moves of the source do not cover.",
    alternative=_ESTIMATOR_ALTERNATIVE,
    roadmap="X62",
)
SEPARABLE_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE does not fit a Separable regimen. A separable effect needs the factor-wise "
    "hazard targeting of LTMLE, and no source selects its mechanism collaboratively.",
    alternative=(
        "Fit the Separable regimen with LTMLE(survival_model='hazard', targeting='one_step')."
    ),
    roadmap="X62",
)
ARMS_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE fits static arms of a binary baseline treatment. Stitelman and van der "
    "Laan (2010) define the selection for a static arm of a binary treatment, so a rule, a "
    "known stochastic policy and a treatment with more than two levels are not built.",
    alternative=_ESTIMATOR_ALTERNATIVE,
    roadmap="X62",
)
POLICY_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE does not fit a modified treatment policy or an odds tilt. Each candidate "
    "treatment mechanism of the collaborative search would define a different parameter.",
    alternative=_ESTIMATOR_ALTERNATIVE,
    roadmap="F5",
)
SEQUENTIAL_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE fits one baseline treatment held over every node with baseline covariates "
    "only. A treatment at several nodes, or a covariate measured after baseline, needs a "
    "sequential collaborative score that no read source derives.",
    alternative="Fit LTMLE, which supports a treatment at several nodes and later covariates.",
    roadmap="F5",
)
DOSE_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE needs a categorical baseline treatment. A continuous dose needs a "
    "collaborative sequence of conditional density estimators that no read source derives.",
    alternative="Fit LTMLE with a modified treatment policy for a dose.",
    roadmap="F5",
)
OUTCOME_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE selects the mechanisms of a time-to-event outcome, and this fit declares an "
    "end-of-study or repeated outcome. The source scores each candidate by the likelihood of "
    "the event hazard, which such an outcome does not have.",
    alternative="Fit LTMLE for an end-of-study or repeated outcome.",
    roadmap="X62",
)
KNOWN_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "SurvivalCTMLE selects the treatment and censoring mechanisms, and this fit declares "
    "them known, so there is nothing to select.",
    alternative=(
        "Fit LTMLE(survival_model='hazard'), which reads the declared treatment and "
        "censoring probabilities."
    ),
)
CLUSTER_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE does not take id=. The collaborative search has no clustered result, as "
    "point CTMLE has none for its selector paths.",
    alternative="Fit LTMLE(survival_model='hazard') for a clustered panel.",
    roadmap="X51",
)
REPLICATES_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE does not take a replicate-weight design (replicates=). The collaborative "
    "search has no design-based variance, as it has no clustered one.",
    alternative="Fit LTMLE(survival_model='hazard') on the same design.",
    roadmap="X51",
)
SURVIVAL_MODEL_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "SurvivalCTMLE targets the event hazard, the per-horizon fluctuation (16) of the source, "
    "so survival_model is 'hazard'.",
    alternative="Fit LTMLE(survival_model='iterated_mean') for the iterated-mean recursion.",
)
ONE_STEP_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE runs the per-horizon fluctuation of the source. targeting='one_step' walks "
    "every horizon together, which would make the selection joint across horizons, and no "
    "source gives that selection.",
    alternative=(
        "Keep targeting='iterative', or fit LTMLE(targeting='one_step') for a monotone curve."
    ),
    roadmap="X62",
)
STRATEGY_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE builds the greedy sequence of Stitelman and van der Laan (2010). The "
    "ordered, discrete, lasso, learners, derivative and oat strategies have no survival "
    "source.",
    alternative="Keep strategy='greedy'.",
    roadmap="X62",
)
BAND_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "SurvivalCTMLE builds no simultaneous band. A band is a joint confidence statement, and no "
    "result supports a confidence statement after the collaborative selection.",
    alternative="Leave simultaneous=False; the plug-in curve stays as a diagnostic.",
    roadmap="F18",
)
BOOTSTRAP_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "SurvivalCTMLE draws no bootstrap and no repeated split. The source offers a bootstrap "
    "but gives no evidence for it, and no result supports an interval after the "
    "collaborative selection.",
    alternative="Fit with repeats=1 and n_bootstrap=0; the estimate is a point.",
    roadmap="F18",
)
RULES_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE measures the targeting of each candidate at the default stopping rule, "
    "step and iterate only, so stopping=, step_bound= and iterate= keep their defaults.",
    alternative="Drop the targeting rule, or fit LTMLE(survival_model='hazard') with it.",
    roadmap="X62",
)
PROJECTION_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "SurvivalCTMLE does not take msm=, node_bounds=, ratio_trim= or isotonic=True. None of "
    "them is in the source, and a projection of separately selected points has no source.",
    alternative="Fit LTMLE(survival_model='hazard') with the setting.",
    roadmap="X62",
)
LEARNERS_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "SurvivalCTMLE fits its candidate mechanisms as the main-term logistic models of the "
    "source, so it takes no treatment_learner=, censoring_learner=, competing_learner= or "
    "pseudo_learner=. outcome_learner= fits the initial event hazard.",
    alternative="Pass the hazard learner as outcome_learner=.",
)
Q_BOUNDS_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "SurvivalCTMLE does not take q_bounds=. The outcome is an event indicator on [0, 1], so "
    "there is no outcome range to declare.",
)
DOSE_SETTINGS_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "SurvivalCTMLE does not take density_bins= or ratio='classifier'. Both set how a "
    "continuous dose or a policy ratio is estimated, and the fit reads static arms of a "
    "binary treatment.",
)
LOSS_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "SurvivalCTMLE scores each candidate by the hazard log-likelihood penalized by (24) of the "
    "source, so loss='squared' is not taken; 'auto' and 'loglik' both mean that likelihood. "
    "The source reports that a squared-error loss did worse.",
)
INNER_FOLDS_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "SurvivalCTMLE does not take selection_inner_folds=. The source fits the initial hazard "
    "once on the full data and holds it fixed in every selection fold, so there is no inner "
    "split.",
)
ESTIMAND_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "SurvivalCTMLE does not take selection_estimand=. It selects once per arm and horizon, as "
    "the source does, and each contrast combines the two arms' selections.",
)
TRUNCATION_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "A SurvivalCTMLE result has no truncation curve. Each bound would rerun the collaborative "
    "selection, and no study measures that replay.",
    alternative="Fit LTMLE(survival_model='hazard') at each bound for a curve.",
    roadmap="X62",
)
SIMULATED_CONFOUNDING_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "simulated_confounding has no replay for a SurvivalCTMLE result. Each replayed panel would "
    "rerun the collaborative selection, and no study measures that replay.",
    alternative=NO_ALTERNATIVE,
    roadmap="X62",
)


def settings_refusal(name: str) -> Refusal:
    """The refusal of a setting that belongs to a point C-TMLE strategy SurvivalCTMLE refuses.

    Parameters
    ----------
    name : str
        The keyword, such as ``"patience"``.

    Returns
    -------
    Refusal
        An ``invalid_declaration`` refusal that names the keyword.
    """
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"SurvivalCTMLE does not take {name}=. It is a setting of a point CTMLE strategy other "
        "than the greedy sequence, which SurvivalCTMLE builds.",
    )


def all_censored_refusal(node: int, time: float) -> Refusal:
    """The refusal of a node at which every eligible row is censored, at or before a horizon.

    Parameters
    ----------
    node : int
        The node, counted from one.
    time : float
        Its grid time, or the node itself on a wide panel.

    Returns
    -------
    Refusal
        An ``invalid_declaration`` refusal.
    """
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"every row at risk of censoring at node {node} (time {time:g}) is censored there, so "
        "no unit is at risk of the event at that node or after it, and the censoring model has "
        "no retained row to fit.",
        alternative="Set horizons= to times before that node.",
    )


def survival_design_refusal(data: LongitudinalData, regimens: Any) -> Refusal | None:
    """The refusal a prepared panel and its regimens meet, or ``None`` when SurvivalCTMLE fits them.

    One function for the estimator and for ``IdentifiedEffect.available_methods()``, so the listing
    and the fit name one reason.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel, with any eliminated cause applied.
    regimens : Any
        The ``regimens=`` argument, or the resolved regimens.

    Returns
    -------
    Refusal or None
        The first refusal of the design, in the order of the section 1 table of the design.
    """
    _, separable = split_separable(regimens)
    if separable:
        return SEPARABLE_REFUSAL
    if not data.treatment_held and data.n_decisions > 1:
        return SEQUENTIAL_REFUSAL
    if any(names for names in data.time_varying_names):
        return SEQUENTIAL_REFUSAL
    if data.node_kind(1) != "categorical":
        return DOSE_REFUSAL
    if not data.is_survival:
        return OUTCOME_REFUSAL
    if data.eliminated:
        return ELIMINATE_REFUSAL
    if len(data.cause_labels) > 1:
        return CAUSES_REFUSAL
    if len(data.treatment_levels[0]) != 2:
        return ARMS_REFUSAL
    resolved = resolve_regimens(
        regimens,
        data.n_decisions,
        held_nodes=data.n_times if data.treatment_held else None,
    )
    for regimen in resolved:
        if isinstance(regimen, DynamicRegimen):
            if regimen.has_mtp or regimen.has_tilt:
                return POLICY_REFUSAL
            return ARMS_REFUSAL
    if data.known_mechanisms is not None:
        return KNOWN_REFUSAL
    if data.replicates is not None:
        return REPLICATES_REFUSAL
    if data.cluster is not None:
        return CLUSTER_REFUSAL
    return None


def eligible_censoring(data: LongitudinalData) -> tuple[BoolArray, BoolArray]:
    """``(n, T)`` the rows at risk of censoring at each node, and whether each was censored.

    A unit is at risk of censoring at node :math:`k` when it is uncensored and event-free
    through :math:`k - 1`, the rows :func:`~cleverly.longitudinal.sequential.fit_mechanism`
    fits a censoring factor on.

    Parameters
    ----------
    data : LongitudinalData
        A survival panel.

    Returns
    -------
    tuple of BoolArray
        The eligible rows, and the censoring indicator :math:`1 - C_k` on them.
    """
    masks = data.regimen_masks(data.treatment)
    eligible = masks.uncensored[:, :-1] & masks.event_free[:, :-1]
    censored = eligible & ~np.asarray(data.censoring_target, dtype=bool)
    return eligible, censored


def all_censored_nodes(data: LongitudinalData, through: int) -> tuple[int, ...]:
    """The nodes up to ``through`` at which every eligible row of positive weight is censored.

    Parameters
    ----------
    data : LongitudinalData
        A survival panel.
    through : int
        The last node to check, counted from one.

    Returns
    -------
    tuple of int
        The nodes, counted from one.
    """
    if not data.censoring_names:
        return ()
    eligible, censored = eligible_censoring(data)
    positive = (data.weights > 0.0)[:, None]
    out = []
    for k in range(through):
        rows = eligible[:, k] & positive[:, 0]
        if rows.any() and bool(np.all(censored[rows, k])):
            out.append(k + 1)
    return tuple(out)


# ------------------------------------------------------------------------- the penalty


def source_penalty(
    inverse: FloatArray,
    survival: FloatArray,
    hazards: FloatArray,
    weights: FloatArray,
    horizon: int,
) -> float:
    r"""The printed penalty (24) of Stitelman and van der Laan (2010) for one arm.

    .. math::

        \frac{\sum_i w_i \sum_{k \le t} \pi_k^{-1}(a, W_i)
            \frac{\hat S(t \mid a, W_i)}{\hat S(k \mid a, W_i)}
            \hat\lambda_k(a, W_i)(1 - \hat\lambda_k(a, W_i))}{\sum_i w_i},

    averaged over every row of positive weight, with no at-risk or :math:`A = a` indicator, as
    printed.  :math:`\pi_k` is the candidate's jointly bounded cumulative mechanism, and
    :math:`\hat S`, :math:`\hat\lambda` are the initial fit.  A ratio whose denominator is zero
    counts as zero, because its numerator is zero too.

    Parameters
    ----------
    inverse : FloatArray
        ``(n, T)`` :math:`1 / \pi_k(a, W_i)`, ``HazardInputs.inverse[:, :, a]``.
    survival : FloatArray
        ``(n, T)`` initial :math:`\hat S(k \mid a, W_i)`.
    hazards : FloatArray
        ``(n, T)`` initial :math:`\hat\lambda_k(a, W_i)`.
    weights : FloatArray
        ``(n,)`` the weights of the scored rows, zero elsewhere.
    horizon : int
        The horizon :math:`t`, counted from one.

    Returns
    -------
    float
        The penalty.  Zero when no row has positive weight.
    """
    w = np.asarray(weights, dtype=float)
    total = float(np.sum(w))
    if total <= 0.0:
        return 0.0
    s = np.asarray(survival, dtype=float)[:, :horizon]
    ratio = np.divide(s[:, -1:], s, out=np.zeros_like(s), where=s > 0.0)
    lam = np.asarray(hazards, dtype=float)[:, :horizon]
    terms = np.asarray(inverse, dtype=float)[:, :horizon] * ratio * lam * (1.0 - lam)
    return float(np.sum(w * terms.sum(axis=1)) / total)


def selection_loss(
    state: HazardState, inputs: HazardInputs, horizon: int, *, eps: float = _LOSS_EPS
) -> tuple[float, int]:
    """The selection loss of a targeted state on the rows of positive weight, and its clip count.

    The negative weighted binomial log-likelihood of the event hazard over the person-nodes at
    risk at :math:`k \\le t`, :func:`~cleverly.longitudinal.hazard.walk_loss` with
    ``last_node=horizon``.  Each hazard at an observed level is clipped into
    ``[eps, 1 - eps]`` first, as point ``CTMLE.loss`` clips.  No hazard reaches the clip in an
    ordinary fit: a held cell is held from the full data, and every other logit lies in the
    walk's interval.  The clip is a backstop, and the count says how often it acted.

    Parameters
    ----------
    state : HazardState
        The targeted hazards.
    inputs : HazardInputs
        The targeting inputs, with the weights of the scored rows and zero elsewhere.
    horizon : int
        The horizon, counted from one.
    eps : float, default=1e-12
        The clip.

    Returns
    -------
    tuple of float and int
        The loss, and the count of person-nodes whose hazard the clip moved.
    """
    rows, levels = inputs.rows, inputs.observed
    hazards = state.hazards[rows, :, levels][:, :, 0]
    counted = _loss_mask(inputs, horizon)
    count = int(np.count_nonzero(_outside_clip(hazards, counted, eps)))
    if count == 0:
        return walk_loss(state, inputs, last_node=horizon), 0
    return -float(np.sum(_clipped_cells(hazards, inputs, counted, eps))), count


def _loss_mask(inputs: HazardInputs, horizon: int) -> BoolArray:
    """``(n, T)`` the person-nodes the selection loss counts."""
    return np.asarray(
        inputs.at_risk
        & (inputs.weights != 0.0)[:, None]
        & (np.arange(inputs.n_times) < horizon)[None, :]
    )


def _outside_clip(hazards: FloatArray, counted: BoolArray, eps: float) -> BoolArray:
    """The counted person-nodes whose hazard the loss clip moves."""
    return np.asarray(counted & ((hazards < eps) | (hazards > 1.0 - eps)))


def _clipped_cells(
    hazards: FloatArray, inputs: HazardInputs, counted: BoolArray, eps: float
) -> FloatArray:
    """:func:`~cleverly.longitudinal.hazard.walk_cells` with each hazard clipped first."""
    lam = np.clip(hazards, eps, 1.0 - eps)
    events = inputs.events[:, :, 0]
    terms = xlogy(events, lam) + xlogy(1.0 - events, 1.0 - lam)
    return np.asarray(np.where(counted, inputs.weights[:, None] * terms, 0.0), dtype=float)


# --------------------------------------------------------------------- the mechanisms


@dataclass(frozen=True)
class _Logistic:
    """One main-term logistic fit: its coefficients, its active columns and its convergence."""

    coef: FloatArray
    active: BoolArray
    converged: bool


def _logistic(design: FloatArray, target: FloatArray, weights: FloatArray) -> _Logistic:
    """Fit an unpenalized weighted logistic regression with an intercept, by Newton's method.

    The iteration of :class:`~cleverly.learners.GLM` (binomial): a column that is a linear
    combination of the earlier columns on the rows of positive weight is aliased and enters
    with coefficient zero, Newton starts from zero, and it stops when the largest step is at
    most ``1e-10`` times one plus the largest coefficient.  Where ``GLM`` raises, at a
    non-converged or separated fit, this keeps the last iterate and reports
    ``converged=False``, so the bounded cumulative product of the candidate is used.  A
    step that is not finite ends the iteration, and a step whose deviance is not finite is
    halved, so the iterate kept is always finite.
    """
    # Overflow is handled by the finiteness checks below, so numpy need not warn of it.
    with np.errstate(over="ignore", invalid="ignore"):
        return _newton(design, target, weights)


def _logistic_blocked(design: _StackedDesign, target: FloatArray, weights: FloatArray) -> _Logistic:
    """:func:`_logistic` of a design held as row blocks (:func:`_newton_blocked`)."""
    with np.errstate(over="ignore", invalid="ignore"):
        return _newton_blocked(design, target, weights)


class _StackedDesign:
    """The pooled censoring design of one fit, made one row block at a time.

    The stack has one row per member of each fitted node, node by node in node order: the
    intercept, one indicator per fitted node after the first, then the terms
    (:meth:`_Mechanisms._g2_design` at the observed treatment).  It holds only references to
    the baseline, the observed treatment and each node's member rows, and fills a block of at
    most ``block_rows`` rows into one reused buffer, so the stack is never built.  A block
    yielded by :meth:`blocks` is valid only until the next one is made.

    Parameters
    ----------
    baseline : FloatArray
        The ``(n, w)`` baseline covariates.
    observed : numpy.ndarray
        Each unit's observed treatment level.
    members : list of numpy.ndarray
        Per fitted node, the indices of its member rows.
    fitted : tuple of int
        The fitted nodes, in node order.
    columns : list of int or None
        Per term, its baseline column, or ``None`` for the treatment term.
    block_rows : int
        The most rows of one block.
    """

    def __init__(
        self,
        baseline: FloatArray,
        observed: Any,
        members: list[Any],
        fitted: tuple[int, ...],
        columns: list[int | None],
        block_rows: int = _G2_BLOCK_ROWS,
    ) -> None:
        self.baseline = baseline
        self.observed = observed
        self.members = members
        self.fitted = fitted
        self.columns = columns
        self.block_rows = int(block_rows)
        self.n_columns = len(fitted) + len(columns)
        self.n_rows = int(sum(len(rows) for rows in members))

    def blocks(self, active: BoolArray | None) -> Iterator[tuple[slice, FloatArray]]:
        """``(stack rows, design block)``, of the ``active`` columns (every column if ``None``)."""
        keep = np.ones(self.n_columns, dtype=bool) if active is None else active
        width = int(np.count_nonzero(keep))
        buffer = np.empty((min(self.block_rows, max(self.n_rows, 1)), width))
        indicators = len(self.fitted) - 1
        start = 0
        for position, rows in enumerate(self.members):
            for low in range(0, len(rows), self.block_rows):
                chunk = rows[low : low + self.block_rows]
                size = len(chunk)
                block = buffer[:size]
                out = 0
                for column in range(self.n_columns):
                    if not keep[column]:
                        continue
                    if column == 0:
                        block[:, out] = 1.0
                    elif column <= indicators:
                        block[:, out] = float(position == column)
                    else:
                        source = self.columns[column - 1 - indicators]
                        if source is None:
                            block[:, out] = self.observed[chunk]
                        else:
                            block[:, out] = self.baseline[chunk, source]
                    out += 1
                yield slice(start, start + size), block
                start += size


def _newton(design: FloatArray, target: FloatArray, weights: FloatArray) -> _Logistic:
    full = np.column_stack([np.ones(design.shape[0]), design])
    active = _active_columns(full, weights)
    x = full[:, active]

    def blocks() -> Iterator[tuple[slice, FloatArray]]:
        yield slice(None), x

    return _newton_passes(blocks, active, target, weights)


def _newton_blocked(design: _StackedDesign, target: FloatArray, weights: FloatArray) -> _Logistic:
    """:func:`_newton` on a design held as row blocks, never stacked.

    The aliasing is :func:`~cleverly.learners.glm._active_columns_blocked` and each Newton
    pass sums the blocks' information, score and deviance, so the iteration is the one of
    :func:`_newton` and only the order of its sums differs.
    """
    active = _active_columns_blocked(
        ((xb, weights[at]) for at, xb in design.blocks(None)), design.n_columns
    )
    return _newton_passes(lambda: design.blocks(active), active, target, weights)


def _newton_passes(
    blocks: Callable[[], Iterator[tuple[slice, FloatArray]]],
    active: BoolArray,
    target: FloatArray,
    weights: FloatArray,
) -> _Logistic:
    """Newton's iteration of :func:`_newton` over a design's row blocks of the active columns.

    ``blocks()`` yields ``(rows, x)``, ``x`` the active columns of the design on ``rows``.  A
    design passed as one block gives the sums of a dense fit bit for bit.  Each trial reads the
    design once (:func:`_sweep`), and the accepted one's score and information give the next
    step, so an iteration without a halving is one pass over the blocks.  The last step makes
    neither, since no step follows it.
    """
    coef = np.zeros(int(np.count_nonzero(active)))
    converged = False
    current = _sweep(blocks, coef, target, weights)
    for iteration in range(1, _GLM_MAX_ITER + 1):
        try:
            move = np.linalg.solve(current.information, current.score)
        except np.linalg.LinAlgError:
            move = np.linalg.lstsq(current.information, current.score, rcond=None)[0]
        if not np.all(np.isfinite(move)):
            break
        # Halve a step whose deviance is not finite; a finite full step is taken as Newton
        # takes it, so a well-posed fit follows the GLM iteration exactly.
        for _ in range(_GLM_HALVINGS):
            ahead = coef + move
            converged = bool(np.max(np.abs(move)) <= _GLM_TOL * (1.0 + np.max(np.abs(ahead))))
            trial = _sweep(
                blocks,
                ahead,
                target,
                weights,
                sums="none" if converged or iteration == _GLM_MAX_ITER else "finite",
            )
            if np.isfinite(trial.deviance):
                break
            move = move / 2.0
        else:
            converged = False
            break
        coef = ahead
        current = trial
        if converged:
            break
    if not np.isfinite(current.deviance) or current.separated:
        converged = False
    return _Logistic(np.asarray(coef, dtype=float), np.asarray(active, dtype=bool), converged)


class _Sweep(NamedTuple):
    """What Newton's iteration reads at one coefficient vector, from one pass over the design."""

    deviance: float
    score: FloatArray
    information: FloatArray
    #: Whether a row of positive weight has a linear predictor past the separation limit.
    separated: bool


def _sweep(
    blocks: Callable[[], Iterator[tuple[slice, FloatArray]]],
    coef: FloatArray,
    target: FloatArray,
    weights: FloatArray,
    sums: Literal["all", "finite", "none"] = "all",
) -> _Sweep:
    """The deviance, score, information and separation check at ``coef``, summed over blocks.

    ``sums`` says which blocks enter the score and the information: ``"all"``, those read while
    the deviance is ``"finite"``, or ``"none"``.  A step with a deviance that is not finite is
    rejected, and nothing reads its sums, so they stop at the first block that shows it.
    """
    total = 0.0
    score = np.zeros(coef.size)
    information = np.zeros((coef.size, coef.size))
    separated = False
    for at, x in blocks():
        w, y = weights[at], target[at]
        with np.errstate(all="ignore"):
            eta = x @ coef
            total += _deviance_sum(eta, y, w)
        if sums == "all" or (sums == "finite" and np.isfinite(_finite_deviance(total))):
            mu = expit(eta)
            score += x.T @ (w * (y - mu))
            information += (x * (w * mu * (1.0 - mu))[:, None]).T @ x
        separated = separated or bool(np.any(np.abs(eta[w > 0]) > _SEPARATION_ETA))
    return _Sweep(_finite_deviance(total), score, information, separated)


def _deviance_sum(eta: FloatArray, target: FloatArray, weights: FloatArray) -> float:
    """Half the weighted binomial deviance at the linear predictor ``eta``."""
    with np.errstate(all="ignore"):
        return float(np.sum(weights * (np.logaddexp(0.0, eta) - target * eta)))


def _finite_deviance(total: float) -> float:
    """Twice ``total``, ``inf`` where that is not finite."""
    value = 2.0 * total
    return value if np.isfinite(value) else np.inf


def _deviance(x: FloatArray, coef: FloatArray, target: FloatArray, weights: FloatArray) -> float:
    """The weighted binomial deviance at ``coef``, ``inf`` where any term is not finite."""
    with np.errstate(all="ignore"):
        eta = x @ coef
    return _finite_deviance(_deviance_sum(eta, target, weights))


def _finite_argmin(values: Sequence[float] | FloatArray) -> int:
    """The first index of the least finite value; a non-finite value is never the least.

    Returns ``-1`` when no value is finite.
    """
    array = np.asarray(values, dtype=float)
    finite = np.isfinite(array)
    if not finite.any():
        return -1
    return int(np.argmin(np.where(finite, array, np.inf)))


def _active_design(fit: _Logistic, design: FloatArray) -> FloatArray:
    """The intercept and ``design``, cut to the active columns of ``fit``."""
    return np.asarray(np.column_stack([np.ones(design.shape[0]), design])[:, fit.active])


def _predict(fit: _Logistic, design: FloatArray) -> FloatArray:
    return np.asarray(expit(_active_design(fit, design) @ fit.coef), dtype=float)


@dataclass(frozen=True)
class _Treatment:
    """``(n, L)`` :math:`\\hat g_1(l \\mid W)` of one branch and term set."""

    probabilities: FloatArray
    converged: bool
    dropped: int


@dataclass(frozen=True)
class _Retention:
    """``(n, T, L)`` :math:`\\hat c_k(l, W) = 1 - \\hat g_2(k \\mid l, W)` of one branch."""

    retention: FloatArray
    converged: bool
    dropped: int
    #: ``(fold, node, kind)`` of each node held rather than fitted, fold 0 for one fit.
    held: tuple[tuple[int, int, str], ...]


@dataclass(frozen=True)
class _TreatmentFits:
    """The fits behind :math:`\\hat g_1` of one branch and term set, without row predictions.

    ``parts`` holds ``(predicted rows, fit, share)`` per split; ``fit`` is ``None`` at
    :math:`M_0`, whose prediction is the weighted share.
    """

    parts: tuple[tuple[BoolArray, _Logistic | None, float], ...]
    converged: bool
    dropped: int


@dataclass(frozen=True)
class _RetentionFits:
    """The fits behind :math:`\\hat c_k` of one branch and term set, without row predictions.

    ``parts`` holds ``(predicted rows, all-censored nodes, fit, fitted nodes)`` per split, with
    nodes counted from zero; ``fit`` is ``None`` when the split fits no node.
    """

    parts: tuple[tuple[BoolArray, tuple[int, ...], _Logistic | None, tuple[int, ...]], ...]
    converged: bool
    dropped: int
    held: tuple[tuple[int, int, str], ...]


@dataclass(frozen=True)
class Candidate:
    """One candidate pair of mechanisms, evaluated at every treatment level.

    Parameters
    ----------
    g1_terms : tuple of str
        The baseline covariates of the treatment model, in data order.
    g2_terms : tuple of str
        The terms of the censoring model, ``"A"`` first, then covariates in data order.
    treatment : FloatArray
        ``(n, L)`` :math:`\\hat g_1(l \\mid W_i)`.
    retention : FloatArray
        ``(n, T, L)`` :math:`\\hat c_k(l, W_i)`, the censoring model evaluated at
        :math:`A = l` for every unit.
    unbounded : tuple of FloatArray
        One ``(n, T)`` raw cumulative :math:`g_1 \\prod_{s \\le k} c_s` per level.
    cumulative : tuple of FloatArray
        The same, bounded into ``g_bounds`` on each prefix.
    converged : bool
        Whether both logistic fits converged.
    dropped : int
        The terms the two fits aliased with earlier columns.
    held : tuple of tuple
        ``(fold, node, kind)`` of each censoring node held rather than fitted.
    """

    g1_terms: tuple[str, ...]
    g2_terms: tuple[str, ...]
    treatment: FloatArray
    retention: FloatArray
    unbounded: tuple[FloatArray, ...]
    cumulative: tuple[FloatArray, ...]
    converged: bool
    dropped: int
    held: tuple[tuple[int, int, str], ...]

    @property
    def inverse(self) -> FloatArray:
        """``(n, T, L)`` one over the bounded cumulative, as :func:`hazard_inputs` builds it."""
        return np.stack([1.0 / np.asarray(c, dtype=float) for c in self.cumulative], axis=2)


class _Mechanisms:
    """The candidate mechanisms of one fit.

    The two fitted models are cached by branch, mechanism and term set, since every arm and
    horizon reads them.  A candidate pair's cumulative products are not: they cost one pass
    over ``(n, T, L)`` to rebuild, and a cache of every pair the searches reach held most of
    a fit's memory.
    """

    def __init__(
        self,
        data: LongitudinalData,
        outer: Folds,
        bounds: tuple[float, float],
        *,
        evaluate_at_observed: bool = False,
    ) -> None:
        self.data = data
        self.outer = outer
        self.bounds = bounds
        self.covariates = tuple(data.baseline_names)
        self.observed = np.asarray(np.nan_to_num(data.treatment[:, 0], nan=0.0), dtype=np.int64)
        self.n_levels = len(data.treatment_levels[0])
        self.eligible, self.censored = eligible_censoring(data)
        self.positive = np.asarray(data.weights > 0.0)
        #: A mutation hook for the full-set check: evaluate the censoring model at each unit's
        #: observed treatment rather than at every level.  Never set by a fit.
        self.evaluate_at_observed = evaluate_at_observed
        #: The most rows of one block of the pooled censoring design; a test lowers it.
        self.block_rows = _G2_BLOCK_ROWS
        self._g1: dict[tuple[str, tuple[str, ...]], _TreatmentFits] = {}
        self._g2: dict[tuple[str, tuple[str, ...]], _RetentionFits] = {}
        self._split_memo: dict[
            str, tuple[BoolArray | None, list[tuple[int, BoolArray, BoolArray]]]
        ] = {}

    # -- branches

    def _splits(
        self, branch: str, train: BoolArray | None
    ) -> list[tuple[int, BoolArray, BoolArray]]:
        """``(fold, fit rows, predicted rows)`` of a branch.

        The full branch fits on every row in sample, or out of fold on the outer split.  A
        selection-fold branch fits on its training rows and predicts every row.  The masks are
        made once per branch and shared, read-only, by every cached fit of that branch, so the
        caches hold no per-term-set copy of them.
        """
        memo = self._split_memo.get(branch)
        if memo is not None:
            seen, splits = memo
            same = (
                seen is None if train is None else seen is not None and np.array_equal(seen, train)
            )
            if same:
                return splits
        splits = self._make_splits(train)
        for _, fit_rows, predict in splits:
            fit_rows.flags.writeable = False
            predict.flags.writeable = False
        self._split_memo[branch] = (None if train is None else train.copy(), splits)
        return splits

    def _make_splits(self, train: BoolArray | None) -> list[tuple[int, BoolArray, BoolArray]]:
        n = self.data.n
        everyone = np.ones(n, dtype=bool)
        if train is not None:
            return [(0, train & self.positive, everyone)]
        if self.outer.is_single:
            return [(0, self.positive.copy(), everyone)]
        out = []
        for fold, (fit_rows, test) in enumerate(self.outer, start=1):
            mask = np.zeros(n, dtype=bool)
            mask[fit_rows] = True
            predict = np.zeros(n, dtype=bool)
            predict[test] = True
            out.append((fold, mask & self.positive, predict))
        return out

    # -- g1

    def treatment(self, branch: str, train: BoolArray | None, terms: tuple[str, ...]) -> _Treatment:
        """:math:`\\hat g_1` of a branch and term set, predicted from its cached fits."""
        key = (branch, terms)
        cached = self._g1.get(key)
        if cached is None:
            cached = self._fit_treatment(branch, train, terms)
            self._g1[key] = cached
        data = self.data
        columns = [self.covariates.index(name) for name in terms]
        design = np.asarray(data.baseline[:, columns], dtype=float).reshape(data.n, len(columns))
        p = np.empty(data.n)
        for predict, fit, share in cached.parts:
            if fit is None:
                p[predict] = share
            else:
                p[predict] = _predict(fit, design[predict])
        return _Treatment(np.column_stack([1.0 - p, p]), cached.converged, cached.dropped)

    def _fit_treatment(
        self, branch: str, train: BoolArray | None, terms: tuple[str, ...]
    ) -> _TreatmentFits:
        data = self.data
        target = (self.observed == 1).astype(float)
        columns = [self.covariates.index(name) for name in terms]
        design = np.asarray(data.baseline[:, columns], dtype=float).reshape(data.n, len(columns))
        parts: list[tuple[BoolArray, _Logistic | None, float]] = []
        converged, dropped = True, 0
        for _, fit_rows, predict in self._splits(branch, train):
            w = data.weights[fit_rows]
            if not terms:
                # M0: the weighted share treated, by hand, as point _intercept_propensity does.
                parts.append((predict, None, float(np.sum(w * target[fit_rows]) / np.sum(w))))
                continue
            fit = _logistic(design[fit_rows], target[fit_rows], w)
            converged = converged and fit.converged
            dropped = max(dropped, int(np.count_nonzero(~fit.active[1:])))
            parts.append((predict, fit, 0.0))
        return _TreatmentFits(tuple(parts), converged, dropped)

    # -- g2

    def retention(self, branch: str, train: BoolArray | None, terms: tuple[str, ...]) -> _Retention:
        """:math:`\\hat c_k(l, W)` of a branch and term set, predicted from its cached fits."""
        cached = self._retention_fits(branch, train, terms)
        data = self.data
        retention = np.ones((data.n, data.n_times, self.n_levels))
        for predict, all_censored, fit, fitted in cached.parts:
            for k in all_censored:
                retention[predict, k, :] = _HELD_RETENTION
            if fit is None:
                continue
            index = np.flatnonzero(predict)
            for k in fitted:
                for level in range(self.n_levels):
                    at = None if self.evaluate_at_observed else level
                    hazard = _predict(fit, self._g2_design(index, k, fitted, terms, at))
                    retention[index, k, level] = 1.0 - hazard
        return _Retention(retention, cached.converged, cached.dropped, cached.held)

    def _retention_fits(
        self, branch: str, train: BoolArray | None, terms: tuple[str, ...]
    ) -> _RetentionFits:
        """The fits behind :meth:`retention`, made once per branch and term set."""
        key = (branch, terms)
        cached = self._g2.get(key)
        if cached is None:
            cached = self._fit_retention(branch, train, terms)
            self._g2[key] = cached
        return cached

    def retention_at(
        self,
        branch: str,
        train: BoolArray | None,
        terms: tuple[str, ...],
        level: int,
        horizon: int,
    ) -> FloatArray:
        """``retention(...)[:, :horizon, level]``, bit for bit, without the other cells.

        The design of a split differs between nodes in the node indicators alone.  So it is
        made once, by the steps of :meth:`retention`, and the indicators are overwritten from
        node to node.  Each product then reads the same matrix as there, in the same shape and
        memory order.  One product of the shared columns would add the terms in another order.
        """
        out = np.ones((self.data.n, horizon))
        for predict, all_censored, fit, fitted in self._retention_fits(branch, train, terms).parts:
            for k in all_censored:
                if k < horizon:
                    out[predict, k] = _HELD_RETENTION
            nodes = [k for k in fitted if k < horizon]
            if fit is None or not nodes:
                continue
            index = np.flatnonzero(predict)
            at = None if self.evaluate_at_observed else level
            design = _active_design(fit, self._g2_design(index, nodes[0], fitted, terms, at))
            # The column of each design column among the active ones.
            place = np.cumsum(fit.active) - 1
            for position, k in enumerate(nodes):
                if position > 0:
                    # Column j > 0 of the design is the indicator of the fitted node j.
                    for column, value in ((position - 1, 0.0), (position, 1.0)):
                        if column > 0 and fit.active[column]:
                            design[:, place[column]] = value
                out[index, k] = 1.0 - np.asarray(expit(design @ fit.coef), dtype=float)
        return out

    def _fit_retention(
        self, branch: str, train: BoolArray | None, terms: tuple[str, ...]
    ) -> _RetentionFits:
        data = self.data
        parts: list[tuple[BoolArray, tuple[int, ...], _Logistic | None, tuple[int, ...]]] = []
        converged, dropped = True, 0
        held: list[tuple[int, int, str]] = []
        if data.censoring_names:
            for fold, fit_rows, predict in self._splits(branch, train):
                fitted, all_censored, fold_held = self.node_status(fold, fit_rows)
                held.extend(fold_held)
                if not fitted:
                    parts.append((predict, tuple(all_censored), None, ()))
                    continue
                members = [np.flatnonzero(self.eligible[:, k] & fit_rows) for k in fitted]
                design = _StackedDesign(
                    data.baseline,
                    self.observed,
                    members,
                    tuple(fitted),
                    [
                        None if term == TREATMENT_TERM else self.covariates.index(term)
                        for term in terms
                    ],
                    self.block_rows,
                )
                target = np.concatenate(
                    [self.censored[rows, k] for rows, k in zip(members, fitted, strict=True)]
                ).astype(float)
                weights = np.concatenate([data.weights[rows] for rows in members])
                fit = _logistic_blocked(design, target, weights)
                converged = converged and fit.converged
                indicators = len(fitted) - 1
                dropped = max(dropped, int(np.count_nonzero(~fit.active[1 + indicators :])))
                parts.append((predict, tuple(all_censored), fit, tuple(fitted)))
        return _RetentionFits(tuple(parts), converged, dropped, tuple(held))

    def node_status(
        self, fold: int, fit_rows: BoolArray
    ) -> tuple[list[int], list[int], list[tuple[int, int, str]]]:
        """The fitted nodes, the all-censored nodes and the held nodes of one split.

        A node is held when no eligible fit row is censored there, or when every one is;
        the others are fitted.  A split with no fitted node makes no Newton fit.
        """
        fitted: list[int] = []
        all_censored: list[int] = []
        held: list[tuple[int, int, str]] = []
        for k in range(self.data.n_times):
            rows = self.eligible[:, k] & fit_rows
            if not rows.any() or not self.censored[rows, k].any():
                held.append((fold, k + 1, NO_CENSORING))
            elif bool(np.all(self.censored[rows, k])):
                held.append((fold, k + 1, ALL_CENSORED))
                all_censored.append(k)
            else:
                fitted.append(k)
        return fitted, all_censored, held

    def fitting_splits(self, train: BoolArray | None) -> tuple[int, int]:
        """``(g1, g2)``: the splits of a branch that make a Newton fit of each mechanism.

        Every split fits ``g1`` at a non-empty term set; a split fits ``g2`` when the panel
        is censored and the split has a fitted node.
        """
        splits = self._make_splits(train)
        if not self.data.censoring_names:
            return len(splits), 0
        g2 = sum(bool(self.node_status(fold, rows)[0]) for fold, rows, _ in splits)
        return len(splits), g2

    def _g2_design(
        self,
        rows: Any,
        node: int,
        fitted: Sequence[int],
        terms: tuple[str, ...],
        level: int | None,
    ) -> FloatArray:
        """The pooled censoring design of ``rows`` at ``node``.

        One indicator per fitted node after the first, then the terms.  ``level=None`` reads
        each row's observed treatment, which is what the fit trains on.
        """
        size = len(rows) if not isinstance(rows, slice) else self.data.n
        columns = [np.full(size, float(node == other)) for other in fitted[1:]]
        for term in terms:
            if term == TREATMENT_TERM:
                values = self.observed[rows] if level is None else np.full(size, level)
                columns.append(np.asarray(values, dtype=float))
            else:
                columns.append(
                    np.asarray(self.data.baseline[rows, self.covariates.index(term)], dtype=float)
                )
        if not columns:
            return np.zeros((size, 0))
        return np.column_stack(columns)

    # -- pairs

    def candidate(
        self,
        branch: str,
        train: BoolArray | None,
        g1_terms: tuple[str, ...],
        g2_terms: tuple[str, ...],
    ) -> Candidate:
        """The candidate pair, with its cumulative mechanism at every level.

        Built afresh on each call from the cached fits, so a candidate lives only as long as
        the position that holds it.
        """
        g1 = self.treatment(branch, train, g1_terms)
        g2 = self.retention(branch, train, g2_terms)
        data = self.data
        lower, upper = self.bounds
        unbounded, cumulative = [], []
        for level in range(self.n_levels):
            # The product first and the bound on each prefix, in the order of
            # Mechanism._cumulative_with_unbounded, so hazard LTMLE's driver handed this
            # candidate's factors forms the same cumulative at rtol=0 (check 1).
            running = np.ones(data.n)
            raw_columns, bounded_columns = [], []
            for k in range(data.n_times):
                if k == 0:
                    running = running * g1.probabilities[:, level]
                if data.censoring_names:
                    running = running * g2.retention[:, k, level]
                raw_columns.append(running)
                bounded_columns.append(bound(running, lower, upper))
            unbounded.append(np.column_stack(raw_columns))
            cumulative.append(np.column_stack(bounded_columns))
        return Candidate(
            g1_terms=g1_terms,
            g2_terms=g2_terms,
            treatment=g1.probabilities,
            retention=g2.retention,
            unbounded=tuple(unbounded),
            cumulative=tuple(cumulative),
            converged=g1.converged and g2.converged,
            dropped=g1.dropped + g2.dropped,
            held=g2.held,
        )


# ----------------------------------------------------------------------- the selector


@dataclass(frozen=True)
class _PathCounts:
    """The work of one selection path.

    Parameters
    ----------
    solves : int
        The start, the trials the path scored, one targeting solve each, and the ``rebuilt``
        positions.  The second solve of a pass's best trial, by :meth:`_HazardSelector.position`,
        is not counted here but in ``full``.
    candidates : int
        The distinct candidate pairs of mechanisms it targeted.
    rebuilt : int
        The positions built when the rule accepted them, because their pass had not kept them.
        Zero under :func:`greedy_rule`, whose choices the retention follows.
    full : int
        The calls of :meth:`_HazardSelector.position`: the start, one per pass, each trial that
        needed the fallback fluctuation, and the ``rebuilt`` positions.
    """

    solves: int
    candidates: int
    rebuilt: int
    full: int = 0


@dataclass(frozen=True)
class _Position:
    """One position of a selection path: a candidate and its targeted fit."""

    move: tuple[str, str] | None
    candidate: Candidate
    state: HazardState
    record: HazardFit
    inputs: HazardInputs
    n_steps: int
    loss: float
    penalty: float
    clipped: int

    @property
    def risk(self) -> float:
        return self.loss + self.penalty


_Move = tuple[str, str]
#: ``(accepted moves, move, restarts)``: one scored position of a path.
_Key = tuple[tuple[_Move, ...], _Move | None, int]


def _finite(value: float) -> float:
    """``value``, or ``inf`` where it is not finite."""
    return float(value) if np.isfinite(value) else np.inf


def greedy_rule(
    pools: Sequence[Sequence[tuple[str, str]]],
    score: Callable[[tuple[tuple[str, str], ...], tuple[str, str] | None, int], float],
) -> list[tuple[tuple[str, str] | None, int]]:
    """The greedy move sequence of the source with the forced addition of van der Laan and Gruber.

    A scripted form of the rule :class:`_HazardSelector` follows, which a test drives with a
    risk table.  ``pools`` lists the moves in try order.  ``score(accepted, move, n_steps)``
    returns the risk of the candidate built from the ``accepted`` moves plus ``move``,
    targeted after ``n_steps`` restarts (``move=None`` scores the accepted candidate itself).
    A move is accepted when its risk is strictly below the current candidate's.  Otherwise the
    search restarts once from the current targeted fit and accepts that pass's best move,
    whatever its risk.  Ties go to the first move in try order, where point ``CTMLE``'s
    ``_forward_path`` reads its own tie rule.  A non-finite risk counts as ``inf``: it never
    beats a finite one, and it is forced in only when every remaining move is non-finite.
    :meth:`_HazardSelector.path` runs this function with a ``score`` that solves each
    candidate as a trial, and builds the whole fit of the best one, so the test of the rule is
    a test of the fit's path.

    Parameters
    ----------
    pools : sequence of sequence of tuple
        One pool per mechanism, each a sequence of ``(mechanism, term)`` moves in try order.
    score : callable
        The risk of a move after the accepted moves, at a restart count.

    Returns
    -------
    list of tuple
        ``(move, n_steps)`` per position, starting with ``(None, 0)``.
    """
    remaining = [move for pool in pools for move in pool]
    accepted: list[tuple[str, str]] = []
    path: list[tuple[tuple[str, str] | None, int]] = [(None, 0)]
    current = _finite(score((), None, 0))
    steps = 0
    stepped = False
    while remaining:
        risks = [_finite(score(tuple(accepted), move, steps)) for move in remaining]
        best = int(np.argmin(risks))
        if not risks[best] < current and not stepped:
            steps += 1
            stepped = True
            continue
        stepped = False
        move = remaining.pop(best)
        accepted.append(move)
        path.append((move, steps))
        current = risks[best]
    return path


class _Scored(NamedTuple):
    """The scalars of one trial, equal to those of its :class:`_Position`."""

    risk: float
    clipped: int
    converged: bool
    n_iter: int


class _Trials:
    """The trials of one path, scored on the cells they can move (X140).

    Targeting arm :math:`a` at horizon :math:`t` moves no other level and no later node, and
    reads neither.  A trial runs the operations of :meth:`_HazardSelector.position` on level
    :math:`a` and the nodes up to :math:`t`, so its risk is that position's risk bit for bit,
    and the search's exact ties stay exact.  Four things keep the bits:

    - every row stays, because the finite-difference step of the solve reads the largest
      clever covariate over all rows;
    - the rows that cannot score have exact zeros in the score's means (:class:`ScoredRows`);
    - the loss is summed over the whole ``(n, T)`` array, whose other cells do not move within a
      pass and are filled once;
    - the penalty is :func:`source_penalty` on every row.

    A solve that needs the fallback fluctuation is not run here: :meth:`score` returns ``None``
    and the caller scores the trial by :meth:`_HazardSelector.position`.  A step that
    raises the trial's loss above its limit asks for the fallback too.  A step the trial accepts
    is accepted there as well, because the other cells add the same constant to both losses and
    can only widen the relative slack of :func:`~cleverly.longitudinal.hazard.loss_limit`.

    Parameters
    ----------
    selector : _HazardSelector
        The selector of the fit.
    plan : Plan
        The arm's regimen plan.
    horizon : int
        The horizon the trials are scored at.
    branch : str
        The branch of the path.
    train : BoolArray or None
        The branch's training rows, or ``None`` for every row.
    begun : HazardInputs
        The branch's inputs with their interval (:meth:`_HazardSelector.begin`).  The weights
        are zero outside the scored rows.
    initial : HazardState
        The initial hazards clipped into that interval, which the penalty reads.
    """

    def __init__(
        self,
        selector: _HazardSelector,
        plan: Plan,
        horizon: int,
        branch: str,
        train: BoolArray | None,
        begun: HazardInputs,
        initial: HazardState,
    ) -> None:
        self.selector = selector
        self.plan = plan
        self.horizon = horizon
        self.branch = branch
        self.train = train
        self.initial = initial
        self.weights = weights = begun.weights
        self.level = selector.arm(plan)
        self.whole = begun
        # Level a and the nodes up to t.  A row on another arm is never at risk here.
        level = [self.level]
        on = self.whole.observed == self.level
        self.on = on
        self.inputs = replace(
            self.whole,
            at_risk=self.whole.at_risk[:, :horizon] & on[:, None],
            events=self.whole.events[:, :horizon],
            observed=np.zeros_like(self.whole.observed),
            q=np.ascontiguousarray(self.whole.q[:, :, level]),
            empty=self.whole.empty[:horizon, level],
            full=self.whole.full[:horizon, level],
        )
        self.rows = np.flatnonzero(self.inputs.at_risk[:, 0] & (weights != 0.0))
        self.scored = replace(
            self.inputs,
            at_risk=self.inputs.at_risk[self.rows],
            events=self.inputs.events[self.rows],
            observed=self.inputs.observed[self.rows],
            q=self.inputs.q[:, self.rows],
            weights=weights[self.rows],
        )
        #: The predictions at the accepted term sets, which the trials of a pass share.
        self.shared: dict[tuple[str, tuple[str, ...]], FloatArray] = {}
        self.accepted: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())

    def begin(self, start: HazardState, accepted: tuple[tuple[str, ...], tuple[str, ...]]) -> None:
        """Set the start state and the accepted term sets of the pass whose trials follow."""
        horizon = self.horizon
        self.accepted = accepted
        wanted = {("g1", accepted[0]), ("g2", accepted[1])}
        self.shared = {key: value for key, value in self.shared.items() if key in wanted}
        # In C order, so that every element-wise loop runs over the memory layout it has there.
        self.start = HazardState(
            np.ascontiguousarray(start.logits[:, :horizon, [self.level]]),
            None if start.full is None else start.full[:horizon, [self.level]],
        )
        self.whole_start = start
        # The loss terms of the other arm's rows, per form of :func:`selection_loss`, made when
        # a trial first needs that form: the unclipped terms are not all finite where the clip
        # acts, so it is formed only where :func:`selection_loss` forms it.
        self.cells: dict[bool, FloatArray] = {}
        outside = _outside_clip(self._observed(), _loss_mask(self.whole, horizon), _LOSS_EPS)
        self.others = int(np.count_nonzero(outside[~self.on]))

    def _observed(self) -> FloatArray:
        """``(n, T)`` the start's hazards at each row's own level."""
        whole = self.whole
        return self.whole_start.hazards[whole.rows, :, whole.observed][:, :, 0]

    def _other_cells(self, clipped: bool) -> FloatArray:
        """``(n, T)`` the pass's loss terms of the other arm's rows, zero on the arm's rows."""
        cells = self.cells.get(clipped)
        if cells is None:
            if clipped:
                counted = _loss_mask(self.whole, self.horizon)
                cells = _clipped_cells(self._observed(), self.whole, counted, _LOSS_EPS)
            else:
                cells = walk_cells(self.whole_start, self.whole, last_node=self.horizon)
            cells[self.on] = 0.0
            self.cells[clipped] = cells
        return cells

    def _factor(self, mechanism: str, terms: tuple[str, ...]) -> FloatArray:
        """``(n,)`` :math:`\\hat g_1(a)` or ``(n, t)`` :math:`\\hat c_k(a)` at a term set."""
        key = (mechanism, terms)
        kept = self.shared.get(key)
        if kept is not None:
            return kept
        mechanisms = self.selector.mechanisms
        if mechanism == "g1":
            value = mechanisms.treatment(self.branch, self.train, terms).probabilities[
                :, self.level
            ]
        else:
            value = mechanisms.retention_at(
                self.branch, self.train, terms, self.level, self.horizon
            )
        if terms == self.accepted[0 if mechanism == "g1" else 1]:
            self.shared[key] = value
        return value

    def inverse(self, terms: tuple[tuple[str, ...], tuple[str, ...]]) -> FloatArray:
        """``(n, t, 1)`` one over the bounded cumulative, as :meth:`_Mechanisms.candidate`."""
        mechanisms = self.selector.mechanisms
        treatment = self._factor("g1", terms[0])
        censored = bool(mechanisms.data.censoring_names)
        retention = self._factor("g2", terms[1]) if censored else None
        out = np.empty((treatment.size, self.horizon, 1))
        running = np.ones(treatment.size)
        for k in range(self.horizon):
            if k == 0:
                running = running * treatment
            if retention is not None:
                running = running * retention[:, k]
            out[:, k, 0] = 1.0 / bound(running, *mechanisms.bounds)
        return out

    def score(self, terms: tuple[tuple[str, ...], tuple[str, ...]]) -> _Scored | None:
        """The scalars of the trial at ``terms``, or ``None`` where it needs the fallback."""
        selector, horizon = self.selector, self.horizon
        inverse = self.inverse(terms)
        scored = replace(self.scored, inverse=inverse[self.rows])
        inputs = replace(self.inputs, inverse=inverse, cut=ScoredRows(self.rows, scored))
        try:
            state, record = solve_per_horizon(
                self.start,
                inputs,
                horizon,
                ((self.plan.label, None, horizon),),
                max_iter=selector.max_iter,
                tol=selector.tol,
                warn=False,
            )
        except FallbackNeeded:
            return None
        loss, clipped = self._loss(HazardState(state.logits[self.rows], state.full), scored)
        penalty = 0.0
        if selector.penalty:
            penalty = source_penalty(
                inverse[:, :, 0],
                self.initial.survival[:, :, self.level],
                self.initial.hazards[:, :, self.level, 0],
                self.weights,
                horizon,
            )
        return _Scored(loss + penalty, clipped, bool(record.converged), int(record.n_iter))

    def _loss(self, state: HazardState, scored: HazardInputs) -> tuple[float, int]:
        """:func:`selection_loss` of the state at the scored rows and the start elsewhere."""
        hazards = state.hazards[:, :, 0, 0]
        counted = scored.at_risk
        clipped = self.others + int(np.count_nonzero(_outside_clip(hazards, counted, _LOSS_EPS)))
        cells = self._other_cells(clipped > 0)
        if clipped == 0:
            own = walk_cells(state, scored)
        else:
            own = _clipped_cells(hazards, scored, counted, _LOSS_EPS)
        # The own arm's other cells stay zero: no person-node there is counted.
        cells[self.rows, : self.horizon] = own
        return -float(np.sum(cells)), clipped


class _HazardSelector:
    """The collaborative selection of one fit: every arm and horizon, with their folds."""

    def __init__(
        self,
        data: LongitudinalData,
        plans: Sequence[Plan],
        initial: InitialHazards,
        *,
        outer: Folds,
        selection: Folds,
        bounds: tuple[float, float],
        alpha: float | str,
        max_iter: int,
        tol: float,
        penalty: bool,
        mechanisms: _Mechanisms | None = None,
    ) -> None:
        self.data = data
        self.plans = tuple(plans)
        self.initial = initial
        self.outer = outer
        self.selection = selection
        self.bounds = bounds
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.penalty = penalty
        self.mechanisms = mechanisms if mechanisms is not None else _Mechanisms(data, outer, bounds)
        covariates = self.mechanisms.covariates
        self.pools: tuple[tuple[tuple[str, str], ...], ...] = (
            tuple(("g1", name) for name in covariates),
            (("g2", TREATMENT_TERM), *(("g2", name) for name in covariates)),
        )
        ones = [np.ones((data.n, data.n_times)) for _ in range(self.mechanisms.n_levels)]
        self.base: dict[str, HazardInputs] = {
            plan.label: hazard_inputs(data, [plan], ones, alpha=alpha) for plan in self.plans
        }
        #: ``(label, horizon, branch)`` to the solve and candidate counts of each path run.
        self.counts: dict[tuple[str, int, str], _PathCounts] = {}
        #: The interval and the clipped initial hazards of the branch and horizon in work.
        self._begun: tuple[tuple[str, int, str], HazardInputs, HazardState] | None = None

    # -- one candidate

    def arm(self, plan: Plan) -> int:
        """The level code a static plan assigns."""
        return int(np.asarray(plan.values)[0, 0])

    def begin(
        self, plan: Plan, horizon: int, branch: str, train: BoolArray | None
    ) -> tuple[HazardInputs, HazardState]:
        """The branch's inputs with their interval, and the initial hazards clipped into it.

        The interval reads the branch's own rows
        (:func:`~cleverly.longitudinal.hazard.hazard_floors`).  Every candidate of the branch
        is targeted and scored in it.
        """
        key = (plan.label, int(horizon), branch)
        if self._begun is None or self._begun[0] != key:
            weights = self.data.weights * (1.0 if train is None else train.astype(float))
            inputs = replace(self.base[plan.label], weights=weights)
            floors = hazard_floors(self.alpha, inputs, self.initial.hazards, (horizon,))
            inputs = replace(inputs, floor=floors[horizon])
            start = HazardState.from_hazards(
                self.initial.hazards, inputs.bounds, inputs.empty, inputs.full
            )
            self._begun = (key, inputs, start)
        return self._begun[1], self._begun[2]

    def target(
        self,
        plan: Plan,
        candidate: Candidate,
        start: HazardState,
        horizon: int,
        begun: HazardInputs,
    ) -> tuple[HazardState, HazardFit, HazardInputs]:
        """Target arm ``plan`` alone at ``horizon`` from ``start``, on the rows of ``begun``."""
        inputs = replace(begun, inverse=candidate.inverse)
        state, record = solve_per_horizon(
            start,
            inputs,
            horizon,
            ((plan.label, None, horizon),),
            max_iter=self.max_iter,
            tol=self.tol,
            warn=False,
        )
        return state, record, inputs

    def score(
        self,
        plan: Plan,
        candidate: Candidate,
        state: HazardState,
        horizon: int,
        weights: FloatArray,
        start: HazardState,
    ) -> tuple[float, float, int]:
        """``(loss, penalty, clipped)`` of a targeted state on the rows of positive weight.

        The penalty reads ``start``, the clipped initial hazards of the branch.
        """
        inputs = replace(self.base[plan.label], inverse=candidate.inverse, weights=weights)
        loss, clipped = selection_loss(state, inputs, horizon)
        if not self.penalty:
            return loss, 0.0, clipped
        level = self.arm(plan)
        penalty = source_penalty(
            inputs.inverse[:, :, level],
            start.survival[:, :, level],
            start.hazards[:, :, level, 0],
            weights,
            horizon,
        )
        return loss, penalty, clipped

    def position(
        self,
        plan: Plan,
        branch: str,
        train: BoolArray | None,
        terms: tuple[tuple[str, ...], tuple[str, ...]],
        move: tuple[str, str] | None,
        start: HazardState,
        horizon: int,
        n_steps: int,
    ) -> _Position:
        candidate = self.mechanisms.candidate(branch, train, terms[0], terms[1])
        begun, initial = self.begin(plan, horizon, branch, train)
        state, record, inputs = self.target(plan, candidate, start, horizon, begun)
        loss, penalty, clipped = self.score(plan, candidate, state, horizon, begun.weights, initial)
        return _Position(move, candidate, state, record, inputs, n_steps, loss, penalty, clipped)

    # -- one path

    def _ordered(self, mechanism: int, terms: set[str]) -> tuple[str, ...]:
        """A term set in try order, so one model has one cache key whatever the move order."""
        return tuple(name for _, name in self.pools[mechanism] if name in terms)

    def path(
        self,
        plan: Plan,
        horizon: int,
        branch: str,
        train: BoolArray | None,
        visit: Callable[[int, _Position], None] | None = None,
    ) -> list[_Position]:
        """The greedy sequence of ``plan`` at ``horizon`` on one branch's training rows.

        :func:`greedy_rule` decides every move; this method supplies its ``score``.  When the
        rule asks for the first move of a pass, every move of the pass is scored as a trial
        (:class:`_Trials`), from the pass's start.  The best trial, the first minimum in try
        order as the rule's ``np.argmin`` takes it, is then built by :meth:`position`, and
        everything the search hands on comes from there.  A restart count the rule has not used
        yet starts from the targeted fit of the candidate it has accepted so far.

        The two risks of the best trial are equal by construction.  If they ever differ, on a
        platform whose arithmetic reads more than the values, shape and memory order, the pass
        is scored again by :meth:`position`.

        Every scored risk is kept, but a position's row arrays only while the search can still
        read them: the latest accepted position (the first position before any move), and the
        best of the pass in progress.  Each path position is handed to ``visit(index, position)``
        in order as soon as the rule has accepted it, and is then released unless ``visit`` keeps
        it.  Without ``visit``, every path position is kept and returned.  A position the rule
        accepts that its pass did not keep is built then, from the same start.  The solve and
        candidate counts land in :attr:`counts`.

        Parameters
        ----------
        plan : Plan
            The arm's regimen plan.
        horizon : int
            The horizon the risks are scored at.
        branch : str
            ``"full"`` or a selection-fold branch; it names the counts and the cached fits.
        train : BoolArray or None
            The branch's training rows, or ``None`` for every row.
        visit : callable or None
            Called as ``visit(index, position)`` with each path position in order.

        Returns
        -------
        list of _Position
            Every path position when ``visit`` is ``None``, otherwise an empty list.
        """
        out: list[_Position] = []
        if visit is None:

            def keep_all(index: int, position: _Position) -> None:
                out.append(position)

            visit = keep_all
        begun, initial = self.begin(plan, horizon, branch, train)
        trials = _Trials(self, plan, horizon, branch, train, begun, initial)
        origin: _Key = ((), None, 0)
        risks: dict[_Key, float] = {}
        # The latest accepted position, and the best of the pass in progress.
        kept: dict[_Key, _Position] = {}
        visited: list[_Key] = []
        # The restart count and start state of the pass in progress.
        steps, start = [0], [initial]
        targeted: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
        tally = {"rebuilt": 0, "full": 0}

        def terms_of(
            accepted: tuple[_Move, ...], move: _Move | None
        ) -> tuple[tuple[str, ...], tuple[str, ...]]:
            chosen: tuple[set[str], set[str]] = (set(), set())
            for mechanism, name in (*accepted, *(() if move is None else (move,))):
                chosen[0 if mechanism == "g1" else 1].add(name)
            return self._ordered(0, chosen[0]), self._ordered(1, chosen[1])

        def build(key: _Key) -> _Position:
            accepted, move, n_steps = key
            if n_steps != steps[0]:
                # Every position is built in the pass that scores it, from that pass's start.
                raise RuntimeError(f"position {key} built outside the pass that scores it")
            tally["full"] += 1
            return self.position(
                plan,
                branch,
                train,
                terms_of(accepted, move),
                move,
                start[0],
                horizon,
                n_steps,
            )

        def accept(key: _Key) -> None:
            """Hand the accepted ``key`` to ``visit`` and make it the latest accepted."""
            if key not in risks:
                raise RuntimeError(f"the rule accepted {key} without scoring it")
            position = kept.get(key)
            if position is None:
                tally["rebuilt"] += 1
                position = build(key)
            visit(len(visited), position)
            visited.append(key)
            kept.clear()
            kept[key] = position

        def run_pass(accepted: tuple[_Move, ...], n_steps: int) -> None:
            """Score every remaining move after ``accepted``, and keep the best one's arrays."""
            for key in [key for key in kept if key != visited[-1]]:
                # The best of a pass that lowered no risk.
                del kept[key]
            moves = [move for pool in self.pools for move in pool if move not in accepted]
            keys: list[_Key] = [(accepted, move, n_steps) for move in moves]
            built: dict[_Key, float] = {}
            best: list[_Key] = []

            def offer(key: _Key) -> None:
                """Build ``key``, and keep it when it is the first minimum of those built."""
                position = build(key)
                built[key] = position.risk
                rank = (_finite(position.risk), keys.index(key))
                if not best or rank < (_finite(built[best[0]]), keys.index(best[0])):
                    if best:
                        del kept[best[0]]
                    best[:] = [key]
                    kept[key] = position

            trials.begin(start[0], terms_of(accepted, None))
            for key in keys:
                terms = terms_of(accepted, key[1])
                targeted.add(terms)
                scored = trials.score(terms)
                if scored is None:
                    offer(key)
                risks[key] = built[key] if scored is None else scored.risk
            winner = keys[int(np.argmin([_finite(risks[key]) for key in keys]))]
            if winner in built:
                return
            offer(winner)
            if built[winner] == risks[winner] or (
                np.isnan(built[winner]) and np.isnan(risks[winner])
            ):
                return
            for key in keys:
                if key not in built:
                    offer(key)
                risks[key] = built[key]

        def score(accepted: tuple[_Move, ...], move: _Move | None, n_steps: int) -> float:
            key = (accepted, move, n_steps)
            if key == origin:
                if key not in risks:
                    targeted.add(terms_of((), None))
                    kept[key] = build(key)
                    risks[key] = kept[key].risk
                    accept(key)
                return risks[key]
            if accepted and len(accepted) == len(visited):
                # The rule accepted its last move in the pass that scored it.
                accept((accepted[:-1], accepted[-1], n_steps))
            if n_steps != steps[0]:
                # No move lowered the risk: the current targeted fit becomes the initial
                # fit, and the search runs again from it.
                steps[0], start[0] = n_steps, kept[visited[-1]].state
            if key not in risks:
                run_pass(accepted, n_steps)
            return risks[key]

        rule = greedy_rule(self.pools, score)
        moves = [move for move, _ in rule[1:] if move is not None]
        keys = [origin] + [
            (tuple(moves[:index]), move, n_steps) for index, (move, n_steps) in enumerate(rule[1:])
        ]
        if len(visited) < len(keys):
            accept(keys[-1])
        if visited != keys:
            # The positions visited must be the rule's path, in its order.
            raise RuntimeError(f"visited {visited}, but the rule's path is {keys}")
        self.counts[(plan.label, int(horizon), branch)] = _PathCounts(
            len(risks) + tally["rebuilt"], len(targeted), tally["rebuilt"], tally["full"]
        )
        return out

    def cross_validate(
        self, plan: Plan, horizon: int
    ) -> tuple[FloatArray, tuple[tuple[int, int, str], ...]]:
        """The cross-validated penalized risk of every move count, summed over the folds.

        Each fold's path positions are scored on the fold's test rows as the search accepts
        them, so no fold keeps a path.
        """
        n_positions = sum(len(pool) for pool in self.pools) + 1
        risk = np.zeros(n_positions)
        held: list[tuple[int, int, str]] = []
        for fold, (fit_rows, _test) in enumerate(self.selection, start=1):
            train = np.zeros(self.data.n, dtype=bool)
            train[fit_rows] = True
            branch = f"cv{fold}"
            weights = self.data.weights * (~train).astype(float)

            _, initial = self.begin(plan, horizon, branch, train)

            def scored(
                index: int,
                position: _Position,
                fold: int = fold,
                weights: FloatArray = weights,
                initial: HazardState = initial,
            ) -> None:
                loss, penalty, _ = self.score(
                    plan, position.candidate, position.state, horizon, weights, initial
                )
                risk[index] += loss + penalty
                if index == 0:
                    held.extend((fold, node, kind) for _, node, kind in position.candidate.held)

            self.path(plan, horizon, branch, train, scored)
        return risk, tuple(sorted(set(held)))


# ------------------------------------------------------------------------ the record


@dataclass(frozen=True)
class SurvivalSelection:
    """The collaborative selection of one arm at one horizon.

    Parameters
    ----------
    arm : str
        The regimen label.
    horizon : int
        The horizon, counted from one.
    moves : tuple
        The move of each path position: ``None`` at :math:`M_0`, then ``("g1", term)`` or
        ``("g2", term)``.
    g1_terms : tuple of tuple of str
        The treatment-model covariates at each position.
    g2_terms : tuple of tuple of str
        The censoring-model terms at each position, beside the node indicators.
    n_steps : tuple of int
        The restarts the search had made when it reached each position.
    train_loss : FloatArray
        The selection loss of each position on the full data.
    train_penalty : FloatArray
        The penalty (24) of each position on the full data, zero without a penalty.
    train_risk : FloatArray
        Their sum.
    cv_risk : FloatArray
        The cross-validated penalized risk of each move count, summed over the folds.  It
        chooses :attr:`selected`.
    converged : tuple of bool
        Whether each position's targeting solve converged on the full data.
    clipped : tuple of int
        The person-nodes whose hazard the loss clip moved at each position.
    dropped_terms : tuple of int
        The terms each position's two fits aliased with earlier columns.
    selected : int
        The position the cross-validated risk chose, the first of ties.
    penalized : bool
        Whether the risk adds the penalty.
    penalty_form : str
        ``"printed_24"``: the printed (24) of the source, not the influence-curve variance.
    combination : str
        ``"sum_loss_plus_penalty"``: the loss summed over the scored rows plus the penalty.
    folds : Folds
        The realized selection split, with its origin.
    fold_held_nodes : tuple of tuple
        ``(fold, node, kind)`` of each censoring node a selection fold held rather than fitted:
        ``"no_censoring"`` at retention one, ``"all_censored"`` at retention ``1e-12``.
    covariates : tuple of str
        The baseline covariates the search drew from, in data order.
    diagnostic_horizon : int
        The horizon whose selections ``result.mechanism`` reports.
    target_solves : tuple of int
        The candidates the search scored, one hazard targeting solve each: the full-data path
        first, then each selection fold's path.  Restarts are included; the second solve of
        each pass's best candidate, which builds its whole fit, is not.
    candidate_pairs : tuple of int
        The distinct candidate pairs of mechanisms each of those paths targeted.  Regimens on
        one arm share its search and report the same counts.
    """

    arm: str
    horizon: int
    moves: tuple[tuple[str, str] | None, ...]
    g1_terms: tuple[tuple[str, ...], ...]
    g2_terms: tuple[tuple[str, ...], ...]
    n_steps: tuple[int, ...]
    train_loss: FloatArray
    train_penalty: FloatArray
    train_risk: FloatArray
    cv_risk: FloatArray
    converged: tuple[bool, ...]
    clipped: tuple[int, ...]
    dropped_terms: tuple[int, ...]
    selected: int
    penalized: bool
    folds: Folds
    covariates: tuple[str, ...]
    diagnostic_horizon: int
    fold_held_nodes: tuple[tuple[int, int, str], ...] = ()
    target_solves: tuple[int, ...] = ()
    candidate_pairs: tuple[int, ...] = ()
    penalty_form: str = PENALTY_FORM
    combination: str = COMBINATION

    @property
    def selected_terms(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The treatment-model covariates and the censoring-model terms of the selected position."""
        return self.g1_terms[self.selected], self.g2_terms[self.selected]

    @property
    def move_labels(self) -> tuple[str, ...]:
        """The move of each path position in words: ``"M0"``, then ``"+<term> in <g1|g2>"``."""
        return tuple(self._label(index) for index in range(len(self.moves)))

    def _label(self, index: int) -> str:
        move = self.moves[index]
        return "M0" if move is None else f"+{move[1]} in {move[0]}"

    def to_frame(self, data: LongitudinalData | None = None) -> Any:
        """One row per path position.

        Parameters
        ----------
        data : LongitudinalData or None
            When given, the rows come back in that data's frame type.

        Returns
        -------
        dict or frame
            The columns ``position``, ``move``, ``g1_terms``, ``g2_terms``, ``n_steps``,
            ``train_loss``, ``train_penalty``, ``train_risk``, ``cv_risk``, ``converged``,
            ``clipped``, ``dropped_terms`` and ``selected``.
        """
        size = len(self.moves)
        payload: dict[str, Any] = {
            "position": list(range(size)),
            "move": [self._label(index) for index in range(size)],
            "g1_terms": [", ".join(terms) or "intercept" for terms in self.g1_terms],
            "g2_terms": [", ".join(terms) or "nodes only" for terms in self.g2_terms],
            "n_steps": list(self.n_steps),
            "train_loss": self.train_loss.tolist(),
            "train_penalty": self.train_penalty.tolist(),
            "train_risk": self.train_risk.tolist(),
            "cv_risk": self.cv_risk.tolist(),
            "converged": list(self.converged),
            "clipped": list(self.clipped),
            "dropped_terms": list(self.dropped_terms),
            "selected": [index == self.selected for index in range(size)],
        }
        if data is None:
            return payload
        return data.frame_like(payload)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """A printable report of the selection path.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            Accepted for symmetry with the other records; both print the same.

        Returns
        -------
        Summary
            The path, one row per position, and the chosen position.
        """
        from .._summary import Cell, Summary, SummaryTable, check_detail

        check_detail(detail)
        rows = []
        for index in range(len(self.moves)):
            g1 = ", ".join(self.g1_terms[index]) or "intercept"
            g2 = ", ".join(self.g2_terms[index]) or "nodes only"
            mark = "chosen" if index == self.selected else ""
            rows.append(
                (
                    Cell(index, str(index)),
                    Cell(g1, g1),
                    Cell(g2, g2),
                    Cell(float(self.train_risk[index]), f"{self.train_risk[index]:.3f}"),
                    Cell(float(self.cv_risk[index]), f"{self.cv_risk[index]:.3f}"),
                    Cell(mark, mark),
                )
            )
        table = SummaryTable(
            ("moves", "treatment model", "censoring model", "risk", "cv risk", ""),
            tuple(rows),
            kind="other",
        )
        chosen_g1, chosen_g2 = self.selected_terms
        header: tuple[tuple[str, str], ...] = (
            ("Arm", self.arm),
            ("Horizon", str(self.horizon)),
            ("Penalty", "printed (24)" if self.penalized else "none"),
            ("Folds", str(self.folds.n_folds)),
            ("Chosen", f"{self.selected} moves"),
            ("Treatment model", ", ".join(chosen_g1) or "intercept"),
            ("Censoring model", ", ".join(chosen_g2) or "nodes only"),
        )
        if self.target_solves:
            solves = f"{sum(self.target_solves)}, {self.target_solves[0]} on full data"
            header += (("Solves", solves),)
        return Summary.build(
            title="Collaborative survival selection", header=header, tables=(table,)
        )

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        g1, g2 = self.selected_terms
        return (
            f"SurvivalSelection(arm={self.arm!r}, horizon={self.horizon}, "
            f"selected={self.selected}, g1={list(g1)}, g2={list(g2)})"
        )


# ------------------------------------------------------------------------ the estimator


class SurvivalCTMLE(LTMLE):  # numpydoc ignore=PR01,PR02
    r"""Collaborative TMLE of a treatment-specific risk curve (Stitelman and van der Laan 2010).

    For each horizon and each static arm of a binary baseline treatment, the fit selects a
    main-term logistic treatment model and a main-term pooled logistic censoring model by the
    greedy collaborative search of the source, and reports the risk of the arm from that
    selection's targeted event hazard.  The module docstring of
    :mod:`cleverly.longitudinal.collaborative` states the search, the loss and the penalty.
    Every estimate is a point: ``std_error``, ``ci`` and ``pvalue`` raise, and
    ``plugin_std_error`` and ``plugin_interval`` keep the hazard influence curve at the
    selected state as a diagnostic.  Before any learner, a memory guard of its own predicts the
    peak of the call from the units, nodes, covariate columns, arms and horizons, and refuses
    a call above ``max_memory_bytes``.

    Parameters
    ----------
    regimens : mapping or sequence
        Static arms of the binary baseline treatment, such as ``{"a1": 1, "a0": 0}``.
    reference : str or None, default=None
        The regimen every contrast is taken against; the first declared by default.
    horizons : sequence of int or None, default=None
        The nodes the curve is reported at.  Each horizon runs its own selections, so naming
        the horizons you need saves time.
    outcome_learner : estimator or None, default=None
        The learner of the initial event hazard :math:`\hat Q_2`, fitted once on the full data
        and held fixed through the selection.  ``None`` uses the default Super Learner.
    n_folds : int, default=1
        The outer split.  ``1`` fits :math:`\hat Q_2` and every candidate in sample, the
        source's setting.  At ``2`` or more, :math:`\hat Q_2` and each full-data candidate are
        fitted out of fold.
    learner_folds : int, default=5
        The internal folds of a Super Learner outcome learner.
    g_bounds : "auto", float or tuple of float, default="auto"
        The bound of each cumulative mechanism product, resolved as on hazard ``LTMLE``.
    alpha : float or "auto", default="auto"
        The probability bound of every hazard.
    alpha_sig : float, default=0.05
        The significance level of the plug-in diagnostic interval.
    max_iter : int, default=20
        Outer iterations of each targeting solve.
    tol : float, default=1e-10
        The relative-score tolerance of each targeting solve.
    selection_folds : int, default=5
        The folds of the cross-validated move count.  The source does not state its count.
    selection_split : sequence of int or None, default=None
        Fold labels ``0`` to ``V - 1`` per row, in place of the random selection split.
    penalty : bool, default=True
        Whether the risk adds the printed penalty (24) of the source.
    hazard_pooling : {"node", "pooled"}, default="node"
        How :math:`\hat Q_2` pools the nodes.  The censoring candidates always pool the nodes
        with one indicator per node.
    random_state : int or None, default=None
        Seeds the outer split, the selection split and the outcome learner.
    run_id : str or None, default=None
        A label for the run record.
    n_jobs : int, default=1
        Workers of the outcome learner.
    threads_per_fit : int or None, default=None
        Native threads each nuisance-model fit may use (its BLAS, OpenMP and torch pools), in
        this process and in every job ``n_jobs`` starts. ``None`` keeps the setting in force:
        :func:`cleverly.learners.set_thread_limit`, or an enclosing
        :func:`cleverly.learners.thread_limit` block.
    keep_learners : bool, default=False
        Keep each fold's fitted learner of every nuisance, in every draw, on the result as
        ``result.fitted_learners`` (:class:`~cleverly.learners.kept.FittedLearners`).
        Keeping changes no reported number.
    max_memory_bytes : int or None, default=None
        The memory budget, in bytes, that the guard reads before any learner.  It predicts the
        peak of the call from the units, nodes, baseline covariate columns, arms, horizons and
        stacked censoring rows, and raises ``LongitudinalMemoryError``, a
        :class:`~cleverly.exceptions.MethodConfigurationError`, naming the largest part when
        the prediction exceeds the budget.  With ``None`` it reads the memory available when
        the fit starts (:func:`~cleverly.utils.memory.available_memory`), and checks nothing
        where the platform does not report it.

    See Also
    --------
    cleverly.longitudinal.LTMLE : Hazard targeting with a fitted mechanism, with intervals.
    cleverly.estimators.CTMLE : Collaborative TMLE of a point-treatment mean.

    Notes
    -----
    The other keywords of :class:`~cleverly.longitudinal.LTMLE` and of point
    :class:`~cleverly.estimators.CTMLE` are accepted only at their defaults, and every other
    value raises before any learner with the reason the design records: a band, a bootstrap,
    a repeated split, a non-greedy strategy, a learner for the mechanisms, a projection and a
    targeting rule each have no source here.  ``loss="loglik"`` equals the default ``"auto"``.

    The search is serial and its cost grows fast.  With :math:`w` baseline covariates the
    pools hold :math:`M = 2w + 1` terms, and each path targets :math:`1 + M(M + 1)/2` distinct
    candidate pairs with between that many and :math:`1 + M(M + 1)` targeting solves.  A fit
    runs one path per arm, horizon and selection fold plus one, one after another, so the
    pairs grow with the square of :math:`w` and linearly in the horizons and
    ``selection_folds``; the mechanism Newton fits also grow with ``n_folds``.  At 100,000
    rows, 100 covariates and 20 horizons that is 4,872,480 pairs.
    ``CausalStudy(...).planned_fits(...)`` with ``CollaborativeTMLEMethod()`` counts the
    pairs, solves and Newton fits before any model is fitted, and prices them as serial
    work: about 2,000 core-hours (650 to 14,000) at 100,000 rows, 100 covariates and 20
    horizons.  A fit whose price passes an hour raises a
    :class:`~cleverly.exceptions.CostWarning` before the search, whatever its learners, naming
    fewer ``horizons``, :class:`~cleverly.longitudinal.LTMLE` on the same design and
    :class:`~cleverly.longitudinal.SurvivalDRTMLE` as cheaper routes.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from sklearn.linear_model import LogisticRegression
    >>> from cleverly.longitudinal import LongitudinalData, SurvivalCTMLE
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> w1, w2 = rng.normal(size=n), rng.normal(size=n)
    >>> a = rng.binomial(1, 1 / (1 + np.exp(-0.5 * w1)))
    >>> event = rng.binomial(1, 1 / (1 + np.exp(0.5 - 0.6 * w1 + 0.5 * a)))
    >>> time = np.where(event == 1, rng.integers(1, 3, size=n), 2).astype(float)
    >>> frame = pd.DataFrame({"time": time, "event": event, "A": a, "W1": w1, "W2": w2})
    >>> data = LongitudinalData.from_time_to_event(
    ...     frame, time="time", event="event", treatment="A", baseline=["W1", "W2"]
    ... )
    >>> result = SurvivalCTMLE(
    ...     {"a1": 1, "a0": 0},
    ...     reference="a0",
    ...     outcome_learner=LogisticRegression(),
    ...     selection_folds=3,
    ...     random_state=0,
    ... ).fit(data)
    >>> sorted(result.selection)
    [('a0', 1), ('a0', 2), ('a1', 1), ('a1', 2)]
    >>> result.inference_status
    'working_mechanism_plugin'
    """

    #: The support-record engine, read in place of :attr:`_estimator`, which keeps ``"tmle"``
    #: for the status and the hazard machinery.
    _support_engine: ClassVar[tuple[str, ...]] = ("collaborative_tmle", "greedy")
    _density_only_ratio: ClassVar[str | None] = "this estimator reads static arms only"
    #: A constant node keeps the constant-node status: the mechanism is selected along the
    #: fit, and no study measures the boundary-node supplement with that selection.
    _boundary_kind: ClassVar[str | None] = "collaborative"
    #: Its memory is its own (X106 J1), outside the J2d calibration, so the base class's
    #: retention check is off; :meth:`_memory_check` checks the selection's model instead
    #: (X169-F2).
    _retention_guard: ClassVar[bool] = False
    #: The two-fold study measured ``LTMLE`` itself, and this class targets another correction
    #: (X310).
    _exempt_fold_floor = True
    #: The selection is priced serial work, so the cost check plans the fit whatever its
    #: learners are (X169-F1, :func:`cleverly._cost_check.check`).
    _cost_serial_work: ClassVar[bool] = True

    def __init__(
        self,
        regimens: Any,
        *,
        reference: str | None = None,
        horizons: Sequence[int] | None = None,
        outcome_learner: Learner | None = None,
        n_folds: int = 1,
        learner_folds: int = 5,
        g_bounds: Any = "auto",
        alpha: float | str = "auto",
        alpha_sig: float = 0.05,
        max_iter: int = 20,
        tol: float = 1e-10,
        selection_folds: int = 5,
        selection_split: Sequence[int] | None = None,
        penalty: bool = True,
        hazard_pooling: str = "node",
        random_state: int | None = None,
        run_id: str | None = None,
        n_jobs: int = 1,
        threads_per_fit: int | None = None,
        keep_learners: bool = False,
        survival_model: str = "hazard",
        targeting: str = "iterative",
        simultaneous: bool = False,
        n_multiplier: int = DEFAULT_N_REPLICATES,
        multiplier_kind: str = DEFAULT_KIND,
        band_scale: str = DEFAULT_BAND_SCALE,
        band_reference: str = DEFAULT_BAND_REFERENCE,
        repeats: int = 1,
        n_bootstrap: int = 0,
        bootstrap_resampling: Any = "auto",
        bootstrap_interval: Any = "percentile",
        stopping: Any = "relative",
        step_bound: float | None = None,
        step_search: bool = True,
        iterate: Any = "last",
        step_size: float = 1e-3,
        q_bounds: tuple[float, float] | None = None,
        msm: Any = None,
        node_bounds: Mapping[Any, Any] | None = None,
        ratio_trim: float | None = None,
        isotonic: bool = False,
        pseudo_learner: Learner | None = None,
        treatment_learner: Learner | None = None,
        censoring_learner: Learner | None = None,
        competing_learner: Learner | None = None,
        density_bins: int | None = None,
        ratio: str | None = None,
        strategy: str = "greedy",
        patience: int | None = None,
        candidates: Any = None,
        ordering: Any = None,
        preorder: str | None = None,
        lambdas: Any = None,
        treatment_candidates: Any = None,
        oat_design: str | None = None,
        selection_inner_folds: int = 2,
        selection_estimand: str | None = None,
        loss: str = "auto",
        max_memory_bytes: int | None = None,
        **refused: Any,
    ) -> None:
        self.selection_folds = selection_folds
        self.selection_split = None if selection_split is None else tuple(selection_split)
        self.penalty = penalty
        self.strategy = strategy
        self.patience = patience
        self.candidates = candidates
        self.ordering = ordering
        self.preorder = preorder
        self.lambdas = lambdas
        self.treatment_candidates = treatment_candidates
        self.oat_design = oat_design
        self.selection_inner_folds = selection_inner_folds
        self.selection_estimand = selection_estimand
        self.loss = loss
        self._pending: dict[tuple[str, int], SurvivalSelection] | None = None
        super().__init__(
            regimens,
            reference=reference,
            horizons=horizons,
            msm=msm,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            treatment_learner=treatment_learner,
            censoring_learner=censoring_learner,
            competing_learner=competing_learner,
            n_folds=n_folds,
            learner_folds=learner_folds,
            g_bounds=g_bounds,
            q_bounds=q_bounds,
            alpha=alpha,
            alpha_sig=alpha_sig,
            simultaneous=simultaneous,
            n_multiplier=n_multiplier,
            multiplier_kind=multiplier_kind,
            band_scale=band_scale,
            band_reference=band_reference,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            run_id=run_id,
            n_jobs=n_jobs,
            threads_per_fit=threads_per_fit,
            keep_learners=keep_learners,
            n_bootstrap=n_bootstrap,
            bootstrap_resampling=bootstrap_resampling,
            bootstrap_interval=bootstrap_interval,
            density_bins=density_bins,
            ratio=ratio,
            repeats=repeats,
            stopping=stopping,
            step_bound=step_bound,
            step_search=step_search,
            iterate=iterate,
            survival_model=survival_model,
            targeting=targeting,
            step_size=step_size,
            isotonic=isotonic,
            ratio_trim=ratio_trim,
            hazard_pooling=hazard_pooling,
            node_bounds=node_bounds,
            max_memory_bytes=max_memory_bytes,
            **refused,
        )

    def _curve_columns(self, data: LongitudinalData) -> tuple[float, float]:
        """Infinite: the censoring model is selected with the treatment model at each horizon."""
        return float("inf"), float("inf")

    def _memory_check(self, prepared: LongitudinalData, **counts: Any) -> Any:
        """Check the selection's own memory model, in place of the guard of :class:`LTMLE`.

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.
        **counts : Any
            The preflight's counts; ``plans``, ``horizons`` and ``folds`` are read.

        Returns
        -------
        SelectionPrediction
            The prediction the call was admitted with.

        Raises
        ------
        LongitudinalMemoryError
            When the predicted peak exceeds ``max_memory_bytes``, or the memory available now.
        """
        from . import _memory_guard

        return _memory_guard.check_selection(
            self,
            prepared,
            plans=counts["plans"],
            horizons=counts["horizons"],
            folds=counts["folds"],
        )

    # -- refusals

    def _validate_settings(self) -> None:
        """Refuse every setting section 1 of the design refuses, then run the shared checks."""
        refusal = self._settings_refusal()
        if refusal is not None:
            # One convention with point CTMLE: every refusal is a CapabilityError, whether it
            # names a missing implementation or redirects to another estimator.
            raise CapabilityError.from_refusal(refusal)
        if isinstance(self.selection_folds, bool) or not (
            isinstance(self.selection_folds, (int, np.integer)) and self.selection_folds >= 2
        ):
            raise MethodConfigurationError(
                f"selection_folds must be an integer of at least 2; got {self.selection_folds!r}.",
                alternative=(
                    "Pass selection_folds=5 (the default) or another integer of at least 2."
                ),
            )
        if not isinstance(self.penalty, bool):
            raise MethodConfigurationError(
                f"penalty must be True or False; got {self.penalty!r}.",
                alternative="Pass penalty=True (the default) or penalty=False.",
            )
        if self.selection_split is not None:
            from ..estimators.ctmle import _declared_fold_count

            declared = _declared_fold_count(self.selection_split)
            if declared is not None and declared != self.selection_folds:
                raise MethodConfigurationError(
                    f"selection_split= declares {declared} folds, and selection_folds= is "
                    f"{self.selection_folds}. The two must agree.",
                    alternative=f"Pass selection_folds={declared} with this split.",
                )
        super()._validate_settings()

    def _settings_refusal(self) -> Refusal | None:
        """The first refused setting, in the order of the design's table."""
        if self.survival_model != "hazard":
            return SURVIVAL_MODEL_REFUSAL
        if self.targeting != "iterative":
            return ONE_STEP_REFUSAL
        if self.strategy != "greedy":
            return STRATEGY_REFUSAL
        for name in (
            "patience",
            "candidates",
            "ordering",
            "preorder",
            "lambdas",
            "treatment_candidates",
            "oat_design",
        ):
            if getattr(self, name) is not None:
                return settings_refusal(name)
        if self.selection_inner_folds != 2:
            return INNER_FOLDS_REFUSAL
        if self.selection_estimand is not None:
            return ESTIMAND_REFUSAL
        if self.loss not in ("auto", "loglik"):
            return LOSS_REFUSAL
        if (
            self.simultaneous
            or self.n_multiplier != DEFAULT_N_REPLICATES
            or self.multiplier_kind != DEFAULT_KIND
            or self.band_scale != DEFAULT_BAND_SCALE
            or self.band_reference != DEFAULT_BAND_REFERENCE
        ):
            return BAND_REFUSAL
        if (
            self.repeats != 1
            or self.n_bootstrap
            or self.bootstrap_resampling != "auto"
            or self.bootstrap_interval != "percentile"
        ):
            return BOOTSTRAP_REFUSAL
        if self.stopping != "relative" or self.step_bound is not None or self.iterate != "last":
            return RULES_REFUSAL
        if self.q_bounds is not None:
            return Q_BOUNDS_REFUSAL
        if (
            self.msm is not None
            or self.node_bounds is not None
            or self.ratio_trim is not None
            or self.isotonic
        ):
            return PROJECTION_REFUSAL
        if any(
            learner is not None
            for learner in (
                self.treatment_learner,
                self.censoring_learner,
                self.competing_learner,
                self.pseudo_learner,
            )
        ):
            return LEARNERS_REFUSAL
        if self.density_bins is not None or self.ratio == "classifier":
            return DOSE_SETTINGS_REFUSAL
        return None

    def _refuse_prepared(self, data: LongitudinalData) -> None:
        """Refuse a design section 1 of the design refuses, and a node every row leaves at.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        """
        refusal = survival_design_refusal(data, self.regimens)
        if refusal is not None:
            raise CapabilityError.from_refusal(refusal)
        horizons = self._horizons(data)
        nodes = all_censored_nodes(data, max(horizons))
        if nodes:
            grid = data.time_grid
            time = float(grid[nodes[0] - 1]) if grid is not None else float(nodes[0])
            raise CapabilityError.from_refusal(all_censored_refusal(nodes[0], time))

    # -- the selection

    def _selection_partition(self, data: LongitudinalData) -> Folds:
        """The selection split: the declared labels, or one draw from ``random_state``."""
        if self.selection_split is not None:
            from ..estimators.ctmle import _declared_split

            return _declared_split(self.selection_split, data.n)
        return make_folds(data.n, self.selection_folds, random_state=self.random_state)

    def _hazard_block(
        self,
        prepared: LongitudinalData,
        plans: tuple[Plan, ...],
        levels: tuple[Plan, ...],
        folds: Folds,
        *,
        learners: tuple[Learner, Learner, Learner, Learner, Learner | None],
        horizons: tuple[int, ...],
        bounds: tuple[float, float],
        targeting: dict[str, Any],
        replay_recipe: _LongitudinalReplayRecipe,
        node_bounds: dict[str | None, dict[int, NodeBound]] | None,
        separable: tuple[Any, ...],
        msm: RegimenMSM | None = None,
    ) -> _HazardBlock:
        """Fit :math:`\\hat Q_2` once, select each arm's mechanisms at each horizon, and report.

        No Super Learner mechanism is fitted.  The reported mechanism is assembled from the
        selections at the last horizon (:func:`assemble_mechanism`).  The at-risk positivity
        check reads the full-set candidate instead (:func:`full_set_mechanism`).

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The static plans.
        levels : tuple of Plan
            One static plan per treatment level.
        folds : Folds
            The realized outer split.
        learners : tuple
            The resolved learners; only the outcome learner is read.
        horizons : tuple of int
            The reported horizons.
        bounds : tuple of float
            The cumulative mechanism bounds.
        targeting : dict
            The fluctuation settings.
        replay_recipe : _LongitudinalReplayRecipe
            The draw's replay recipe.
        node_bounds : dict or None
            Always ``None``: the constructor refuses node bounds.
        separable : tuple
            Always empty: the design refusal refuses a separable regimen.
        msm : RegimenMSM or None, default None
            Always ``None``: the constructor refuses ``msm=``.

        Returns
        -------
        _HazardBlock
            The assembled mechanism, the fits, the initial hazards and the recipe.
        """
        initial = fit_hazards(
            prepared,
            levels,
            learner=learners[0],
            folds=folds,
            n_jobs=self.n_jobs,
            hazard_pooling=self.hazard_pooling,
        )
        selector = _HazardSelector(
            prepared,
            plans,
            initial,
            outer=folds,
            selection=self._selection_partition(prepared),
            bounds=bounds,
            alpha=targeting["alpha"],
            max_iter=targeting["max_iter"],
            tol=targeting["tol"],
            penalty=self.penalty,
        )
        fits, selections, positions = run_selection(selector, horizons)
        self._pending = selections
        mechanism = assemble_mechanism(prepared, plans, positions, horizons[-1], selector)
        at_risk = full_set_mechanism(prepared, plans, selector)
        replay_recipe = replace(
            replay_recipe,
            omissions=(),
            hazard=_HazardReplay(
                _frozen_plans(levels),
                "per_horizon",
                float(self.step_size),
                targeting["alpha"],
                targeting["max_iter"],
                targeting["tol"],
                (),
            ),
        )
        return _HazardBlock(
            mechanism, fits, initial, replay_recipe, plans, True, at_risk_mechanism=at_risk
        )

    def _plan_hazard_block(
        self,
        state: _Preflight,
        mechanism_plans: tuple[Any, ...],
        plans: tuple[Any, ...],
        levels: tuple[Plan, ...],
        folds: Folds,
        learners: dict[str, Any],
        counter: Any,
        add: Callable[..., None],
        builder: PlanBuilder,
    ) -> None:
        """The fits of :meth:`_hazard_block`: the initial hazards, and the selection's work.

        The collaborative selection fits its mechanisms by its own Newton solver, which is no
        learner, so only :func:`~cleverly.longitudinal.hazard.fit_hazards` is counted as
        learner fits.  The selection's candidate pairs, targeting solves and Newton fits go
        to ``builder`` as a search (:func:`plan_selection`).

        Parameters
        ----------
        state : _Preflight
            The resolved preflight.
        mechanism_plans : tuple
            The plans a mechanism fit would read; unused here.
        plans : tuple
            The resolved plans; unused here.
        levels : tuple of Plan
            The static plans of the treatment levels; unused here.
        folds : Folds
            The realized outer split.
        learners : dict
            The resolved learners; only the outcome learner is read.
        counter : FitCounter
            Counts each fit.
        add : callable
            Adds a count to the record.
        builder : PlanBuilder
            Takes the selection's work.
        """
        prepared = state.prepared
        partition = self._selection_partition(prepared)
        work = plan_selection(prepared, plans, state.horizons, folds, partition)
        # Every path takes all M = 2w + 1 moves: the rule never stops a path early.
        moves = 2 * len(prepared.baseline_names) + 1
        paths = work.pairs // (1 + moves * (moves + 1) // 2)
        builder.search(SELECTION_SEARCH, paths * moves, False, 0, work=work)
        builder.note(SELECTION_NOTE)
        builder.serial(price_selection(prepared, plans, state.horizons, folds, partition, work))
        add(
            "outcome",
            "initial hazard by node",
            plan_hazards(
                state.prepared,
                learner=learners["outcome"],
                folds=folds,
                counter=counter,
                hazard_pooling=self.hazard_pooling,
            ),
        )

    def _draw_status(
        self,
        prepared: LongitudinalData,
        folds: Folds,
        parametric: bool,
        mechanism: Mechanism,
    ) -> InferenceStatus:
        """``"working_mechanism_plugin"``: the source states no theorem (F18).

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.
        folds : Folds
            The realized outer split.
        parametric : bool
            Not read.
        mechanism : Mechanism
            Not read: no trim is accepted.

        Returns
        -------
        str
            The working-mechanism status, unless an earlier withheld status applies.
        """
        return precedent_status(
            (
                super()._draw_status(prepared, folds, parametric, mechanism),
                "working_mechanism_plugin",
            )
        )

    def _finish(
        self,
        result: LongitudinalResult,
        reported: _Reported,
        fits: Mapping[str, RegimenFit],
    ) -> LongitudinalResult:
        """Attach the selection records.

        Parameters
        ----------
        result : LongitudinalResult
            The result before any bootstrap.
        reported : _Reported
            The names, estimates and contributing fits.
        fits : mapping of str to RegimenFit
            The fits of the selection.

        Returns
        -------
        LongitudinalResult
            The result with :attr:`~cleverly.longitudinal.LongitudinalResult.selection` set.
        """
        selections, self._pending = self._pending, None
        return replace(result, selection=selections)

    def _refit_template(self) -> SurvivalCTMLE:
        """The configuration a result keeps, without the pending selection of this fit.

        Returns
        -------
        SurvivalCTMLE
            The template.
        """
        template = super()._refit_template()
        assert isinstance(template, SurvivalCTMLE)
        template._pending = None
        return template


#: The search name :meth:`SurvivalCTMLE._plan_hazard_block` records.
SELECTION_SEARCH: Final = "collaborative selection"

SELECTION_NOTE: Final = (
    "The collaborative selection fits no learner: it targets candidate pairs of a treatment "
    "and a censoring logistic model, fitted by Newton's method. With w baseline covariates "
    "each path scores 1 + M(M + 1)/2 pairs, M = 2w + 1, and a fit runs one path per arm, "
    "horizon and selection fold plus one, one after another. The pairs grow with the "
    "square of w and linearly in the horizons and selection_folds; the Newton fits also grow "
    "with n_folds. Name fewer horizons= to shorten it."
)


def plan_selection(
    data: LongitudinalData,
    plans: Sequence[Plan],
    horizons: Sequence[int],
    outer: Folds,
    selection: Folds,
) -> SearchWork:
    """The work of :func:`run_selection`, counted from the design before any fit.

    A path over M = 2w + 1 moves (w treatment terms, w + 1 censoring terms) scores
    1 + M(M + 1)/2 distinct candidate pairs: the start, then every remaining move at each
    step.  A step restarts at most once, so the targeting solves lie between the pairs and
    1 + M(M + 1).  There is one path per distinct arm level and horizon on the full branch
    and on each selection fold (regimens on one arm share their path).

    Along one path the treatment model reaches exactly 1 + w(w + 1)/2 term sets (the empty
    one is a weighted share, no Newton fit) and the censoring model 1 + (w + 1)(w + 2)/2.
    The fitted models are cached per branch and term set, so the paths of one branch share
    the sets every path reaches (the empty set and the single terms) and may share more: one
    path's sets is the fewest a branch fits, and every path's own sets, capped at every
    subset, the most.  Each fitted set costs one Newton fit per split of its branch: the
    outer folds on the full branch, the training rows on a selection fold, and none on a
    censoring split with no fitted node.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The static plans of the regimens.
    horizons : sequence of int
        The reported horizons.
    outer : Folds
        The realized outer split.
    selection : Folds
        The selection split.

    Returns
    -------
    SearchWork
        The exact pair count and the ranges of solves and Newton fits.
    """
    w = len(data.baseline_names)
    v = w + 1
    m = w + v
    arms = len({int(np.asarray(plan.values)[0, 0]) for plan in plans})
    per_branch = arms * len(tuple(horizons))
    paths = per_branch * (selection.n_folds + 1)
    pairs = paths * (1 + m * (m + 1) // 2)
    solves = (pairs, paths * (1 + m * (m + 1)))
    # Term sets of one path with a Newton fit, and those every path of a branch shares.
    g1_path, g1_shared = w * (w + 1) // 2, w
    g2_path, g2_shared = 1 + v * (v + 1) // 2, 1 + v
    g1_sets = (g1_path, min(g1_shared + per_branch * (g1_path - g1_shared), 2**w - 1))
    g2_sets = (g2_path, min(g2_shared + per_branch * (g2_path - g2_shared), 2**v))
    # The splits only, so the cumulative bounds are never read.
    mechanisms = _Mechanisms(data, outer, (0.0, 1.0))
    g1_splits = g2_splits = 0
    for fit_rows, _test in selection:
        train = np.zeros(data.n, dtype=bool)
        train[fit_rows] = True
        one, two = mechanisms.fitting_splits(train)
        g1_splits, g2_splits = g1_splits + one, g2_splits + two
    one, two = mechanisms.fitting_splits(None)
    g1_splits, g2_splits = g1_splits + one, g2_splits + two
    return SearchWork(
        SELECTION_SEARCH,
        pairs,
        solves,
        (
            ("treatment", g1_sets[0] * g1_splits, g1_sets[1] * g1_splits),
            ("censoring", g2_sets[0] * g2_splits, g2_sets[1] * g2_splits),
        ),
    )


def _split_shapes(
    data: LongitudinalData, outer: Folds, selection: Folds
) -> tuple[list[SplitShape], int]:
    """The rows each split of every branch fits the two mechanisms on, as the fit splits them,
    and the treatment levels the candidates are built at."""
    mechanisms = _Mechanisms(data, outer, (0.0, 1.0))
    trains: list[BoolArray | None] = [None]
    for fit_rows, _test in selection:
        selected = np.zeros(data.n, dtype=bool)
        selected[fit_rows] = True
        trains.append(selected)
    shapes = []
    for train in trains:
        for fold, fit_rows, _ in mechanisms._make_splits(train):
            rows = int(np.count_nonzero(fit_rows))
            stacked, nodes = 0, 0
            if data.censoring_names:
                fitted = mechanisms.node_status(fold, fit_rows)[0]
                nodes = len(fitted)
                stacked = sum(
                    int(np.count_nonzero(mechanisms.eligible[:, k] & fit_rows)) for k in fitted
                )
            shapes.append(SplitShape(rows, stacked, nodes))
    return shapes, mechanisms.n_levels


def price_selection(
    data: LongitudinalData,
    plans: Sequence[Plan],
    horizons: Sequence[int],
    outer: Folds,
    selection: Folds,
    work: SearchWork,
) -> SerialWork:
    """The selection's work of :func:`plan_selection`, priced on one core (X169-F1).

    The paths run one after another and each step waits on the last, so the price is wall
    time whatever ``n_jobs`` is.  :mod:`~cleverly.longitudinal._selection_cost` holds the
    calibrated terms.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The static plans of the regimens.
    horizons : sequence of int
        The reported horizons.
    outer : Folds
        The realized outer split.
    selection : Folds
        The selection split.
    work : SearchWork
        The counted work, from :func:`plan_selection`.

    Returns
    -------
    SerialWork
        The priced selection, with the cheaper options it names.
    """
    w = len(data.baseline_names)
    m = 2 * w + 1
    paths = work.pairs // (1 + m * (m + 1) // 2)
    arms = len({int(np.asarray(plan.values)[0, 0]) for plan in plans})
    n_horizons = len(tuple(horizons))
    splits, levels = _split_shapes(data, outer, selection)
    core, extrapolated = selection_core_seconds(
        n=data.n,
        n_times=data.n_times,
        levels=levels,
        w=w,
        horizons=[int(t) for t in horizons],
        paths=paths,
        branch_paths=arms * n_horizons,
        splits=splits,
    )
    beyond = (
        "The price is extrapolated past the calibrated sizes, and the paths' sharing of "
        "their models moves it. "
        if extrapolated
        else "The paths' sharing of their models moves the price. "
    )
    why = (
        f"{beyond}It targets {work.pairs:,} candidate pairs: 1 + M(M + 1)/2 per path with "
        f"M = 2w + 1 = {m} moves for the w = {w} baseline covariates, on {paths:,} paths "
        f"({arms} arm{'s' if arms != 1 else ''} x {n_horizons} "
        f"horizon{'s' if n_horizons != 1 else ''} x {selection.n_folds + 1}, the "
        "selection folds plus the full data). Each pair solves a targeting over every unit "
        "and the nodes up to its horizon. The work grows faster than the square of w, and about "
        "linearly in the horizons, the selection folds and the units."
    )
    options = (
        "Cheaper options: name only the horizons= you need, since each adds about one "
        "horizon's searches and the default is every node; LTMLE on the same TimeToEvent "
        "design, hazard targeting with a fitted mechanism and intervals, whose cost is its "
        "learner fits; SurvivalDRTMLE, for risk curves with doubly robust inference; or, as "
        "analysis choices, fewer covariates or selection_folds."
    )
    return SerialWork(
        name="the collaborative selection", core_seconds=core, why=why, options=options
    )


def run_selection(
    selector: _HazardSelector, horizons: Sequence[int]
) -> tuple[
    dict[str, RegimenFit],
    dict[tuple[str, int], SurvivalSelection],
    dict[tuple[str, int], _Position],
]:
    """Run every arm's selection at every horizon, and report each selected targeted fit.

    Parameters
    ----------
    selector : _HazardSelector
        The selector of the fit.
    horizons : sequence of int
        The reported horizons.

    Returns
    -------
    tuple
        The fits keyed by ``_fit_key``, the selection records keyed by ``(label, horizon)``,
        and the selected full-data position of each.
    """
    data = selector.data
    fits: dict[str, RegimenFit] = {}
    records: dict[tuple[str, int], SurvivalSelection] = {}
    positions: dict[tuple[str, int], _Position] = {}
    diagnostic = int(horizons[-1])
    unconverged: list[str] = []
    glm_unconverged = 0
    by_arm: dict[tuple[int, int], tuple[SurvivalSelection, int, _Position] | None] = {}
    for plan in selector.plans:
        arm = selector.arm(plan)
        for t in horizons:
            key = (arm, int(t))
            if key not in by_arm:
                # The folds first, so the full-data path knows which position to keep as it
                # runs.  Every solve is a pure function of its inputs, so the order moves no
                # number.  Only the record's scalars and the chosen position outlive the search.
                cv_risk, held = selector.cross_validate(plan, t)
                chosen = _finite_argmin(cv_risk)
                by_arm[key] = None
                if chosen >= 0:
                    rows, position = _full_path(selector, plan, int(t), chosen)
                    record = _selection_record(
                        selector, plan, int(t), rows, (cv_risk, held, chosen), diagnostic
                    )
                    unfitted = sum(not row.candidate_converged for row in rows)
                    by_arm[key] = (record, unfitted, position)
            searched = by_arm[key]
            if searched is None:
                raise LongitudinalError(
                    f"every cross-validated risk of {plan.label} at horizon {t} is not finite, "
                    "so no move count can be selected. Check the overlap of the arms and of "
                    "censoring, or bind g_bounds further from zero"
                )
            record, unfitted, position = searched
            positions[(plan.label, int(t))] = position
            glm_unconverged += unfitted
            if not position.record.converged:
                unconverged.append(f"{plan.label} at horizon {t}")
            records[(plan.label, int(t))] = replace(record, arm=plan.label)
            fits[_fit_key(plan.label, None, int(t), True)] = _regimen_fit(
                data, plan, position, int(t)
            )
    if glm_unconverged:
        _warn(
            f"{glm_unconverged} candidate mechanism fit(s) of the collaborative search did not "
            "converge or reached separation; each used its last Newton iterate, bounded by "
            "g_bounds. Fewer or binarized covariates usually help",
            ConvergenceWarning,
            stacklevel=4,
        )
    if unconverged:
        _warn(
            "the hazard targeting of the selected candidate did not converge for "
            f"{', '.join(unconverged)}. Raise max_iter, or check result.selection for a "
            "positivity problem",
            ConvergenceWarning,
            stacklevel=4,
        )
    return fits, records, positions


def _full_path(
    selector: _HazardSelector, plan: Plan, horizon: int, chosen: int
) -> tuple[list[_PathRow], _Position]:
    """The scalars of every full-data path position, and the chosen position itself."""
    rows: list[_PathRow] = []
    kept: list[_Position] = []

    def summarize(index: int, position: _Position) -> None:
        rows.append(_PathRow.of(position))
        if index == chosen:
            kept.append(position)

    selector.path(plan, horizon, "full", None, summarize)
    return rows, kept[0]


class _PathRow(NamedTuple):
    """The scalars a :class:`SurvivalSelection` reads from one full-data path position."""

    move: tuple[str, str] | None
    g1_terms: tuple[str, ...]
    g2_terms: tuple[str, ...]
    n_steps: int
    loss: float
    penalty: float
    risk: float
    converged: bool
    clipped: int
    dropped: int
    candidate_converged: bool

    @classmethod
    def of(cls, position: _Position) -> _PathRow:
        candidate = position.candidate
        return cls(
            position.move,
            candidate.g1_terms,
            candidate.g2_terms,
            position.n_steps,
            position.loss,
            position.penalty,
            position.risk,
            bool(position.record.converged),
            position.clipped,
            candidate.dropped,
            candidate.converged,
        )


def _selection_record(
    selector: _HazardSelector,
    plan: Plan,
    horizon: int,
    path: Sequence[_PathRow],
    folds: tuple[FloatArray, tuple[tuple[int, int, str], ...], int],
    diagnostic: int,
) -> SurvivalSelection:
    """The record of one arm's selection at ``horizon``, from its full-data path and folds.

    ``folds`` is the cross-validated risk, the fold-held nodes and the chosen position.
    """
    cv_risk, held, chosen = folds
    branches = ["full", *(f"cv{fold}" for fold in range(1, selector.selection.n_folds + 1))]
    missing = [b for b in branches if (plan.label, horizon, b) not in selector.counts]
    if missing:
        raise RuntimeError(f"no path count for {plan.label} at {horizon} on {missing}")
    runs = [selector.counts[(plan.label, horizon, branch)] for branch in branches]
    return SurvivalSelection(
        arm=plan.label,
        horizon=horizon,
        moves=tuple(p.move for p in path),
        g1_terms=tuple(p.g1_terms for p in path),
        g2_terms=tuple(p.g2_terms for p in path),
        n_steps=tuple(p.n_steps for p in path),
        train_loss=np.array([p.loss for p in path]),
        train_penalty=np.array([p.penalty for p in path]),
        train_risk=np.array([p.risk for p in path]),
        cv_risk=np.asarray(cv_risk, dtype=float),
        converged=tuple(p.converged for p in path),
        clipped=tuple(p.clipped for p in path),
        dropped_terms=tuple(p.dropped for p in path),
        selected=chosen,
        penalized=selector.penalty,
        folds=selector.selection,
        covariates=selector.mechanisms.covariates,
        diagnostic_horizon=diagnostic,
        fold_held_nodes=held,
        target_solves=tuple(run.solves for run in runs),
        candidate_pairs=tuple(run.candidates for run in runs),
    )


def _regimen_fit(
    data: LongitudinalData, plan: Plan, position: _Position, horizon: int
) -> RegimenFit:
    """The fit record of one arm at one horizon, from its selected targeted state."""
    inputs = position.inputs
    # The scores and the curve are read on every row, whatever rows the solve was fitted on.
    inputs = replace(inputs, weights=np.asarray(data.weights, dtype=float))
    levels, curves = influence(position.state, inputs, (horizon,))
    rows = np.arange(data.n)
    observed = inputs.observed
    candidate = position.candidate
    unbounded = np.stack(candidate.unbounded, axis=2)[rows, :, observed]
    bounded = np.stack(candidate.cumulative, axis=2)[rows, :, observed]
    q = inputs.q_observed()
    clever = frozen(
        np.where(
            inputs.at_risk[:, :horizon],
            q[0][:, None] * inputs.inverse_observed()[:, :horizon],
            0.0,
        )
    )
    return RegimenFit(
        regimen=plan.regimen,
        psi_scaled=float(levels[0, 0, 0]),
        influence_curve_scaled=np.asarray(curves[0, 0, 0], dtype=float),
        horizon=horizon,
        cause=None,
        steps=(),
        cumulative_unbounded=unbounded,
        cumulative=bounded,
        assignment=np.asarray(plan.values),
        obs_weights=np.asarray(data.weights, dtype=float),
        policy=plan.policy,
        hazard=position.record,
        hazard_clever=clever,
        hazard_constant_nodes=inputs.constant_nodes(0, horizon),
    )


def assemble_mechanism(
    data: LongitudinalData,
    plans: Sequence[Plan],
    positions: Mapping[tuple[str, int], _Position],
    horizon: int,
    selector: _HazardSelector,
) -> Mechanism:
    """The mechanism of the selections at the diagnostic horizon, for the diagnostics.

    ``treatment[0][label]`` and ``censoring[k][label]`` of a regimen come from its arm's
    selected candidate at its level, and the later treatment nodes hold ones, as on every held
    design.  Each level's internal label reads the selection of a regimen at that level, or the
    first regimen's candidate evaluated at that level when no regimen assigns it.  The observed
    arrays read, row by row, the selection of the level the row received.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The static plans.
    positions : mapping
        The selected full-data position of each ``(label, horizon)``.
    horizon : int
        The diagnostic horizon, the last reported one.
    selector : _HazardSelector
        The selector, for the held nodes of the full data.

    Returns
    -------
    Mechanism
        The assembled mechanism.
    """
    chosen: dict[str, Candidate] = {
        plan.label: positions[(plan.label, horizon)].candidate for plan in plans
    }
    return _assembled(data, plans, chosen, selector)


def full_set_mechanism(
    data: LongitudinalData, plans: Sequence[Plan], selector: _HazardSelector
) -> Mechanism:
    """The full-set candidate's mechanism, which the at-risk positivity check reads.

    Positivity is a condition for identifying the risk on the declared adjustment set, not a
    property of the weights the selection chose: an arm whose selected treatment model drops
    a covariate the treatment is collinear with leaves the estimate resting on the outcome
    model's extrapolation, which is exactly what the check reports.  So every level reads the
    candidate with every covariate in :math:`\\hat g_1` and the treatment and every
    covariate in :math:`\\hat g_2`, built from the cached fits (out of fold on an outer
    split).  Those are the selection's own unpenalized main-term logistic fits, so the
    mechanism equals a hazard LTMLE fit's only when that fit uses the same unpenalized
    learners; a penalized learner, such as scikit-learn's default ``LogisticRegression``,
    moves the factors, and the two checks can then disagree near the threshold.  Only
    :func:`~cleverly.longitudinal.sequential.at_risk_positivity` reads it; every other
    diagnostic reads :func:`assemble_mechanism`.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The static plans.
    selector : _HazardSelector
        The selector, whose candidate builder holds the cached fits.

    Returns
    -------
    Mechanism
        The full-set mechanism, keyed as :func:`assemble_mechanism` keys it.
    """
    covariates = selector.mechanisms.covariates
    full = selector.mechanisms.candidate("full", None, covariates, (TREATMENT_TERM, *covariates))
    return _assembled(data, plans, {plan.label: full for plan in plans}, selector)


def _assembled(
    data: LongitudinalData,
    plans: Sequence[Plan],
    chosen: Mapping[str, Candidate],
    selector: _HazardSelector,
) -> Mechanism:
    """The mechanism of one candidate per plan, keyed by plan label and level label."""
    n, n_times = data.n, data.n_times
    n_levels = selector.mechanisms.n_levels
    by_level: dict[int, Candidate] = {}
    for plan in plans:
        by_level.setdefault(selector.arm(plan), chosen[plan.label])
    first = chosen[plans[0].label]
    for level in range(n_levels):
        by_level.setdefault(level, first)
    labels: list[tuple[str, int, Candidate]] = [
        (plan.label, selector.arm(plan), chosen[plan.label]) for plan in plans
    ]
    labels += [(level_label(level), level, by_level[level]) for level in range(n_levels)]
    treatment: list[dict[str, FloatArray]] = []
    censoring: list[dict[str, FloatArray]] = []
    observed = selector.mechanisms.observed
    rows = np.arange(n)
    treatment_observed: list[FloatArray] = []
    censoring_observed: list[FloatArray] = []
    for k in range(n_times):
        if k == 0:
            treatment.append({label: c.treatment[:, level] for label, level, c in labels})
            matrix = np.empty((n, n_levels))
            for level in range(n_levels):
                received = observed == level
                matrix[received] = by_level[level].treatment[received]
            treatment_observed.append(matrix)
        else:
            treatment.append({label: np.ones(n) for label, _, _ in labels})
            treatment_observed.append(np.zeros((n, 0)))
        censoring.append({label: c.retention[:, k, level] for label, level, c in labels})
        if data.censoring_names:
            retained = np.empty(n)
            for level in range(n_levels):
                received = observed == level
                retained[received] = by_level[level].retention[rows[received], k, level]
            censoring_observed.append(retained)
    held = first.held
    no_censoring_nodes = tuple(
        sorted({node for fold, node, kind in held if fold == 0 and kind == NO_CENSORING})
    )
    no_censoring_folds: dict[int, tuple[int, ...]] = {}
    for fold, node, kind in held:
        if fold > 0 and kind == NO_CENSORING:
            no_censoring_folds[node] = tuple(sorted({*no_censoring_folds.get(node, ()), fold}))
    return Mechanism(
        treatment=tuple(treatment),
        censoring=tuple(censoring),
        treatment_observed=tuple(treatment_observed),
        censoring_observed=tuple(censoring_observed),
        treatment_diagnostics=tuple(() for _ in range(n_times)),
        censoring_diagnostics=tuple(() for _ in range(len(censoring_observed))),
        no_censoring_nodes=no_censoring_nodes,
        no_censoring_folds=no_censoring_folds,
    )


#: Exposed for the full-set check: the candidate builder and the selector.
CandidateBuilder = _Mechanisms
Selector = _HazardSelector
