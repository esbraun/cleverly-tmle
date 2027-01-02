r"""Hazard-based targeting of a survival curve.

The iterated-mean recursion of :mod:`cleverly.longitudinal.sequential` reports each
horizon from its own backward pass, so its curve can decrease.  This module models the
curve through its discrete cause-specific hazards instead,

.. math::

    \lambda_l(k \mid a, W) = P(\text{event of cause } l \text{ at } k \mid
        \text{uncensored through } k,\ \text{event-free before } k,\ A = a,\ W),

with :math:`S(k \mid a, W) = \prod_{s \le k}(1 - \sum_l \lambda_l(s \mid a, W))` and
:math:`F_j(t \mid a, W) = \sum_{k \le t} S(k - 1 \mid a, W)\,\lambda_j(k \mid a, W)`.  The
parameter of regimen :math:`r` and cause :math:`j` at horizon :math:`t` is
:math:`\psi_{r,j}(t) = E \sum_a q_r(a \mid W) F_j(t \mid a, W)`, where :math:`q_r` is a
static arm, a known rule or a known policy at the one baseline decision.  A modified
treatment policy :math:`d` has the parameter
:math:`\psi_{d,j}(t) = E \sum_b p_b F_j(t \mid d_b(A, W), W)` and its own weighted walk
(:func:`target_mtp`).

A categorical treatment at several nodes (:func:`is_multinode`) is held as slots, one full
treatment path :math:`u` per slot for every unit (:func:`path_slots`), with the parameter
:math:`\psi_{r,j}(t) = E \sum_u q_r(u \mid W) F_j(t \mid u, W)` and the hazard
:math:`\lambda_l(k \mid \bar u_k, W)` of each path's prefix.  The clever covariate of
node :math:`k` sums :math:`q_r(u \mid W) / \prod_{s \le k} g_s c_s` times the bracket
below over the paths that agree with the observed history through :math:`k`, the
discrete-time special case of Rytgaard, Gerds and van der Laan (2022), Theorem 1.  The
direction is summed over each prefix class, so every copy of one hazard moves alike and the
state stays one law.

The efficient influence function (Moore and van der Laan 2009, Section 4.1, (11)-(16);
Rytgaard and van der Laan 2024, Section 3.1) is

.. math::

    D_{r,j,t} = \sum_{k \le t} \sum_l h^{r,j,t}_l(k, A, W)\, R_k\,
        \bigl(dN_l(k) - \lambda_l(k \mid A, W)\bigr)
        + \sum_a q_r(a \mid W) F_j(t \mid a, W) - \psi_{r,j}(t),

    h^{r,j,t}_l(k, a, W) = \frac{q_r(a \mid W)}{g(a \mid W)\, G_k(a, W)}
        \Bigl[1\{l = j\} - \frac{F_j(t \mid a, W) - F_j(k \mid a, W)}{S(k \mid a, W)}\Bigr],

with :math:`R_k` the indicator of being uncensored through :math:`k` and event-free before
:math:`k`, and :math:`G_k = \prod_{s \le k} c_s` the retention through node :math:`k`.  A
unit is censored at node :math:`k` before its event there can be seen, which is the
convention of :class:`~cleverly.longitudinal.data.LongitudinalData`.

``LTMLE(ratio_trim=q)`` trims the clever covariate's weight
:math:`w_{r,k} = q_r / (g G_k) = \prod_{s \le k} e_{r,s}`, whose per-node factors
:math:`e_{r,s} = q_{r,s} / (g_s c_s)` are, at the observed arm of a unit at risk, the entries
of ``lmtp``'s ratio matrix (:mod:`cleverly.longitudinal.ratio_trim`).  Every factor is capped
at the regimen's threshold :math:`Q`, at every arm or path, and a cell that a cap touched
takes the weight :math:`m_{r,k} / B_r(m_{r,k} / \prod_{s \le k} \min(e_{r,s}, Q))`, with
:math:`m_{r,k}` the regimen's density mass through :math:`k` and :math:`B_r` the bounds of the
iterated-mean trim.  On a path slot the weight also carries the policy mass
:math:`\prod_{s > k} q_{r,s}` of the later nodes, as the untrimmed slot weight does, so the
weights of the slots that carry one observed prefix sum to the iterated-mean trimmed weight.
A cell no cap touched keeps the untrimmed weight.  The score, the influence curve and the
direction read the trimmed weight, so the fit solves the trimmed score, as the iterated-mean
trim does.  With a binding trim the remainder does not vanish, so a regimen's limit would
depend on which other scores one set of hazards solves; each regimen is then targeted by its
own walk on its own copy of the initial hazards, and its fit is its fit alone, as the
iterated-mean trim's recursions are per regimen.  A working model (``msm=``) targets its
coefficients jointly and keeps one walk.

The hazards are held as softmax logits :math:`\eta_l = \log(\lambda_l / \lambda_0)`, with
:math:`\lambda_0` the probability of no event.  The fluctuation is the multinomial
logistic submodel :math:`\eta_l(\epsilon) = \eta_l + \sum_m \epsilon_m h^m_l`, which at one
cause is Moore's (10).  Each logit is clipped into
the walk's interval (:func:`hazard_floors`) on the logit scale after every
update, so :math:`\sum_l \lambda_l < 1` always holds and nothing is renormalised.

Two algorithms target the hazards.

``per_horizon`` (Moore and van der Laan 2009, Section 4.1; ``survtmle``
``method = "hazard"``) targets every regimen's and cause's parameter at one horizon by
Newton steps on the fluctuation, rebuilding :math:`h` after each, and restarts from the
initial hazards at the next horizon.

``one_step`` (Cai and van der Laan 2020, Section 5, Algorithm 2; Rytgaard and van der Laan
2024, Section 3.4) walks one set of hazards along the universal least favorable submodel
until every target's score is solved.  The direction is
:math:`\Sigma^{-1} s / \lVert s \rVert_\Sigma` with :math:`s = P_n D^{(1)}` and the fixed
:math:`\Sigma = \operatorname{diag}(P_n D_m^2)` of the initial fit (Rytgaard and van der Laan
2024, Remark 2).  Every horizon then reads one set of hazards, so each curve is monotone.

``LTMLE(node_bounds=)`` bounds the cause-specific hazards of the named nodes (Benkeser,
Carone and Gilbert 2018, Section 3, eq. (3); ``survtmle`` ``bounds=``).  At a bounded node
cause :math:`j` holds :math:`\theta_j = \operatorname{logit}((\lambda_j - l_j) / s_j)` with
the fixed scale :math:`s_j = u_j - l_j`, clipped as a softmax logit is.  The fluctuation adds
:math:`s_j \sum_m \epsilon_m h^m_j` to :math:`\theta_j`, and the loss of the node is the
quasi-binomial loss of :math:`(dN_j - l_j) / s_j`.  Its derivative in :math:`\epsilon_m` is
:math:`h^m_j (dN_j - \lambda_j)`, the efficient-influence-function hazard score, so both
algorithms solve the same score equations.  The upper bounds of a node sum to at most one,
so the clip keeps :math:`\sum_j \lambda_j < 1`.  Every other node keeps the softmax logits.

Every plug-in mean over the horizons reduces its column in one value-independent order shared
by every horizon.  The incidence :math:`F_j(t)` of each unit is a running sum of non-negative
terms, a policy mixture of such sums is a sum of non-negative products, and a weighted mean
of non-decreasing columns reduced in one order is non-decreasing, because rounding to
nearest is monotone.  So a one-step curve is non-decreasing in floating point with no
tolerance, and ``tests/unit/test_survival_monotone.py`` pins it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, Literal, NamedTuple

import numpy as np
from scipy.linalg import block_diag
from scipy.special import expit, xlogy

from .._typing import BoolArray, FloatArray, IntArray, Learner
from .._warnings import warn as _warn
from ..estimators._nuisance import Design, cross_fit_predictions
from ..estimators._outcome_floor import design_levels
from ..exceptions import (
    CapabilityError,
    ConvergenceWarning,
    DataError,
    MethodConfigurationError,
    Refusal,
    RefusalReason,
)
from ..fluctuation._basis import RULE_TOL, Whitening
from ..fluctuation._score import (
    STOP_CONTEXT_MISSING,
    BestIterate,
    StopContext,
    iterate_norm,
    joint_rule_ratio,
    relative_score,
    rule_ratio_at,
    rule_thresholds,
)
from ..fluctuation.iterative import TargetingFailure, _line_step, _Visited
from ..inference._projection_leverage import (
    EventCovariance,
    ScorePiece,
    correct_working_model,
    in_block,
    working_model_piece,
)
from ..inference._silent_outcomes import OutcomeRows, outcome_block
from ..interventions.policy import declares_fitted
from ..learners._keeping import kept_as
from ..learners.crossfit import Folds
from ..msm import ProjectionFit, link_for, solve_projection
from ..utils.bounds import OutcomeFloor, combined_floor, resolve_hazard_floors
from ._fit_cache import frozen
from ._node_widths import width_log
from .data import LongitudinalData, PlanRows
from .msm import MSMRegimenFit, RegimenMSM, read_constant_cells, silent_cell_parts
from .pooled_hazards import refuse_pooled_designs, stacked_design
from .ratio_trim import TrimmedWeights, trimmed_level_weights
from .regimen import Plan, RegimenSpec, declares_data_dependent
from .sequential import BoundaryCell, Mechanism, NodeBound, RegimenFit

__all__ = [
    "HAZARD_BOUND_EXCLUDES_DATA",
    "HAZARD_MARKOV_ORDER_REFUSAL",
    "HAZARD_STEP_BOUND_ONE_STEP_REFUSAL",
    "PATH_DESIGN_BYTES",
    "PATH_PEAK_LIMIT",
    "PATH_SLOT_BYTES",
    "PATH_STATE_BYTES",
    "SIGMA_FLOOR",
    "WALK_LOSS_TOLERANCE",
    "HazardAlgorithm",
    "HazardBounds",
    "HazardFit",
    "HazardInputs",
    "HazardState",
    "InitialHazards",
    "MTPSlots",
    "PathSlots",
    "check_hazard_node_bounds",
    "clip_logits",
    "clipped_shares",
    "fit_hazards",
    "hazard_bounds",
    "hazard_declared_mechanism_refusal",
    "hazard_first_node_mtp_refusal",
    "hazard_floors",
    "hazard_inputs",
    "hazard_later_mtp_refusal",
    "hazard_msm_mtp_refusal",
    "hazard_mtp_replay_refusal",
    "hazard_node_kind_refusal",
    "hazard_path_cap_refusal",
    "hazard_separable_mtp_refusal",
    "hazard_tuned_cap_refusal",
    "is_multinode",
    "mtp_inputs",
    "mtp_slots",
    "path_label",
    "path_peak",
    "path_slots",
    "project_curves",
    "refuse_hazard_design",
    "refuse_hazard_settings",
    "refuse_multinode_design",
    "refuse_multinode_time_varying",
    "refuse_separable_mtp",
    "slot_design",
    "softmax_logits",
    "solve_per_horizon",
    "target_mtp",
    "target_regimens",
    "walk_curve",
    "walk_loss",
]

#: The two hazard targeting algorithms.
HazardAlgorithm = Literal["per_horizon", "one_step", "untargeted"]

#: The ``(n, T)`` cumulative mechanism at each unit's observed history: raw and bounded.
ObservedCumulative = tuple[FloatArray, FloatArray]

#: The refusal of ``step_bound=`` beside the one-step hazard walk, which already walks the
#: universal least favorable submodel in steps of ``step_size``.  The same code and shape as
#: :data:`~cleverly.fluctuation._score.STEP_BOUND_ONE_STEP_REFUSAL`, in the hazard keywords.
HAZARD_STEP_BOUND_ONE_STEP_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "targeting='one_step' with survival_model='hazard' already walks the universal "
    "least-favorable submodel in steps of step_size.",
    "step_bound= bounds the steps of targeting='iterative'.",
)

#: The refusal of ``msm=`` beside ``isotonic=True`` (H5).
HAZARD_MSM_ISOTONIC_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "msm= with isotonic=True is not built. The isotonic projection moves the levels of one "
    "curve and leaves their influence curves as they were, and a working model fitted to "
    "projected levels has no influence curve this package derives.",
    "Set isotonic=False. survival_model='iterated_mean' takes msm= on every design, and "
    "survival_model='hazard' with targeting='one_step' takes it where the design admits a "
    "hazard fit and projects monotone curves.",
)

#: The refusal of ``msm=`` beside the per-horizon hazard algorithm (H14).
HAZARD_MSM_PER_HORIZON_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "msm= with survival_model='hazard' needs targeting='one_step'. A working model's cells "
    "span the horizons, and the per-horizon algorithm restarts from the initial hazards at "
    "each horizon, so no one set of hazards solves the coefficient scores.",
    "Set targeting='one_step'.",
)


def hazard_tuned_cap_refusal(label: str, *, fitted: bool = False) -> Refusal:
    """The refusal of a tuned cap or a fitted policy on a hazard fit (H16).

    Parameters
    ----------
    label : str
        The regimen's label.
    fitted : bool
        Whether the regimen holds a :class:`~cleverly.interventions.FittedPolicy` node.

    Returns
    -------
    Refusal
        An ``api_redirection``.
    """
    if fitted:
        return Refusal(
            RefusalReason.API_REDIRECTION,
            f"regimen {label!r} holds a fitted policy, and survival_model='hazard' does not "
            "build the fold-average parameter of a policy fitted on each fold.",
            "Use survival_model='iterated_mean', which builds it.",
        )
    return Refusal(
        RefusalReason.API_REDIRECTION,
        f"regimen {label!r} tunes its cap from the treatment law, and survival_model='hazard' "
        "does not build the tuner's term in the influence curve.",
        "Use survival_model='iterated_mean', which builds it.",
    )


def hazard_msm_mtp_refusal(label: str) -> Refusal:
    """The refusal of ``msm=`` beside a modified treatment policy on a hazard fit (H19).

    Parameters
    ----------
    label : str
        The policy regimen's label.

    Returns
    -------
    Refusal
        An ``api_redirection``.
    """
    return Refusal(
        RefusalReason.API_REDIRECTION,
        f"msm= with survival_model='hazard' cannot take the modified treatment policy "
        f"{label!r}. Each such policy is targeted by its own weighted walk, and a coefficient "
        "score sums cells of every regimen, so no one walk solves it.",
        "Fit msm= with survival_model='iterated_mean', which takes a modified treatment "
        "policy cell.",
    )


def hazard_separable_mtp_refusal(label: str) -> Refusal:
    """The refusal of a separable regimen beside a modified treatment policy (H20).

    Parameters
    ----------
    label : str
        The policy regimen's label.

    Returns
    -------
    Refusal
        An ``api_redirection``.
    """
    return Refusal(
        RefusalReason.API_REDIRECTION,
        f"a Separable regimen and the modified treatment policy {label!r} cannot share one "
        "fit. A separable fit targets every regimen of the fit on the two hazard factors, and "
        "a modified treatment policy needs its own weighted walk.",
        "Fit the separable regimens and the modified treatment policy in two LTMLE calls.",
    )


def hazard_mtp_replay_refusal(label: str) -> Refusal:
    """The refusal of a truncation replay of a fit with a modified treatment policy walk (H25).

    Parameters
    ----------
    label : str
        The policy regimen's label.

    Returns
    -------
    Refusal
        An ``api_redirection``.
    """
    return Refusal(
        RefusalReason.API_REDIRECTION,
        "the truncation replay re-targets the retained initial hazards of one shared walk, and "
        f"regimen {label!r} was targeted by its own weighted walk, whose slot hazards and loss "
        "weights the replay does not rebuild.",
        "Refit with each g_bounds= value, or replay a fit without a modified treatment policy.",
    )


def refuse_separable_mtp(regimens: Sequence[object]) -> None:
    """Refuse a modified treatment policy beside a separable regimen (H20), before any learner.

    Called before the companion check of
    :func:`~cleverly.longitudinal.separable.refuse_separable_companions`, so a policy meets
    the hazard refusal that names its own walk.

    Parameters
    ----------
    regimens : sequence of Regimen or DynamicRegimen
        The resolved regimens declared beside the separable entries.

    Raises
    ------
    CapabilityError
        When a regimen holds a modified treatment policy.
    """
    for regimen in regimens:
        if bool(getattr(regimen, "has_mtp", False)):
            raise CapabilityError.from_refusal(
                hazard_separable_mtp_refusal(getattr(regimen, "label", ""))
            )


#: The width :math:`u_j - l_j` below which a bounded hazard node warns: its fluctuation moves
#: the hazard by at most that much, so the score there barely responds to a step.
SMALL_SCALE = 1e-4

#: The variance floor of a one-step target whose initial influence curve is zero, so that
#: the fixed metric :math:`\Sigma` stays invertible.
SIGMA_FLOOR = 1e-12

#: Inner Newton iterations of one per-horizon fluctuation, with :math:`h` held fixed.
_NEWTON_ITER = 50

#: The logit increment of the forward differences behind a per-horizon Newton step.
_DIFFERENCE = 1e-6

#: The relative rise above the loss of its start that a hazard walk may take.  A root near a
#: start that was already targeted, as in a later collaborative link, can lie slightly above it,
#: and a refused step would leave only the slow maximum-likelihood fallback.  A run to a hazard
#: of one raises the loss many times over.
_LOSS_SLACK = 1e-3

#: The same rise when a node is bounded.  The fluctuation there follows the quasi-binomial loss,
#: so the likelihood can rise on the way to the right root: by up to 1.7% in simulated samples
#: under tight bounds, against several times its start for a run to a hazard of one.  The
#: maximum-likelihood fallback of :func:`solve_per_horizon` is not held to it.
_BOUNDED_LOSS_SLACK = 5e-2

#: The shortest one-step step before the walk gives up, as in ``solve_one_step``.
_MIN_STEP = 1e-14

#: Rows per block of the walk's row-local arithmetic (X137 part 2c).  Each block's state
#: arrays and temporaries are this many rows, and every cross-unit reduction runs once on a
#: full per-row array, so the results do not depend on it.  4096 rows keep a block's
#: temporaries in cache: timed faster and leaner than 65,536 at 30k rows, bit for bit.
_WALK_BLOCK = 4096

#: The walk-loss tolerance of the walk.  A finite Euler step carries an :math:`O(dx^2)` term,
#: so the accepted walk loss is non-increasing only to within it.
WALK_LOSS_TOLERANCE = 1e-8


@dataclass(frozen=True)
class HazardBounds:
    """The declared bounds of the bounded hazard nodes, on the hazard scale.

    Parameters
    ----------
    bounded : BoolArray
        ``(T,)`` whether each node is bounded.  A bounded node bounds every cause.
    lower : FloatArray
        ``(T, J)`` lower bound :math:`l_j(k)`, zero at an unbounded node.
    scale : FloatArray
        ``(T, J)`` fixed scale :math:`s_j(k) = u_j(k) - l_j(k)`, one at an unbounded node.
        It multiplies the logit step of each cause, so an unbounded node takes the shipped
        step.
    """

    bounded: BoolArray
    lower: FloatArray
    scale: FloatArray

    @property
    def active(self) -> bool:
        """Whether some node is bounded."""
        return bool(np.any(self.bounded))

    def hazards(self, logits: FloatArray) -> FloatArray:
        """``l + s expit(theta)`` at the bounded nodes of ``(n, T, L, J)`` logits.

        Returns
        -------
        FloatArray
            ``(n, K, L, J)`` hazards of the ``K`` bounded nodes.
        """
        k = self.bounded
        return np.asarray(
            self.lower[k][None, :, None, :] + self.scale[k][None, :, None, :] * expit(logits[:, k]),
            dtype=float,
        )


def hazard_bounds(
    node_bounds: dict[str | None, dict[int, NodeBound]] | None,
    n_times: int,
    causes: Sequence[str | None],
) -> HazardBounds | None:
    """The hazard-scale bounds of a fit, from the resolved ``node_bounds=``.

    Parameters
    ----------
    node_bounds : dict or None
        The resolved bounds by cause (``None`` for one cause) and one-based node.  The
        estimator has checked that a node bounds every cause or none.
    n_times : int
        The node count.
    causes : sequence of str or None
        The cause labels in event-code order, ``(None,)`` for one cause.

    Returns
    -------
    HazardBounds or None
        ``None`` when no node is bounded.
    """
    if not node_bounds:
        return None
    bounded = np.zeros(n_times, dtype=bool)
    lower = np.zeros((n_times, len(causes)))
    scale = np.ones((n_times, len(causes)))
    for j, cause in enumerate(causes):
        for node, bound in node_bounds.get(cause, {}).items():
            bounded[node - 1] = True
            lower[node - 1, j] = bound.lower
            scale[node - 1, j] = bound.upper - bound.lower
    return HazardBounds(bounded, lower, scale)


def check_hazard_node_bounds(
    by_node: dict[int, dict[str | None, tuple[float, float]]],
    grid: Sequence[float],
    causes: Sequence[str | None],
) -> None:
    """Refuse hazard-scale node bounds that the bounded fluctuation cannot hold (R-i2, R-i6).

    A bounded node holds every cause on the fixed scale :math:`s_j = u_j - l_j`.  A cause left
    unbounded would share the mass the bounded causes leave, so its scale would move with
    theirs (R-i6).  The clip keeps each hazard below its upper bound, so upper bounds that sum
    to at most one keep :math:`\\sum_j \\lambda_j < 1` (R-i2).  A width below
    :data:`SMALL_SCALE` warns.

    Parameters
    ----------
    by_node : dict
        The declared ``(lower, upper)`` of each cause, by one-based node.
    grid : sequence of float
        The grid time of each node.
    causes : sequence of str or None
        The cause labels, ``(None,)`` for one cause.

    Raises
    ------
    CapabilityError
        When a node bounds some causes and not others, or when its upper bounds sum to more
        than one.
    """
    for node in sorted(by_node):
        bounds = by_node[node]
        time = grid[node - 1]
        missing = [cause for cause in causes if cause not in bounds]
        if missing:
            named = [cause for cause in causes if cause in bounds]
            raise CapabilityError(
                refusal=Refusal(
                    RefusalReason.INVALID_DECLARATION,
                    f"node_bounds bounds cause(s) {named} at {time!r} and not {missing}; a "
                    "hazard fit bounds every cause of a node or none. A bounded node holds each "
                    "cause on a fixed scale, and an unbounded cause there would share the mass "
                    "the bounded causes leave.",
                    alternative=f"Bound every cause at {time!r}, or none of them.",
                )
            )
        total = float(sum(upper for _, upper in bounds.values()))
        if total > 1.0:
            raise CapabilityError(
                refusal=Refusal(
                    RefusalReason.INVALID_DECLARATION,
                    f"node_bounds at {time!r} has upper bounds summing to {total:g}; a hazard "
                    "fit needs them to sum to at most 1, so that the bounded hazards leave room "
                    "for no event.",
                    alternative=(
                        f"Lower the upper bounds at {time!r} so that they sum to at most 1."
                    ),
                )
            )
        for cause, (lower, upper) in bounds.items():
            if upper - lower < SMALL_SCALE:
                which = "" if cause is None else f" for cause {cause!r}"
                _warn(
                    f"node_bounds at {time!r}{which} has a width of {upper - lower:.3g} on the "
                    f"hazard scale, below {SMALL_SCALE:g}. The fluctuation moves that hazard by "
                    "at most the width, so its score barely responds to a step.",
                    ConvergenceWarning,
                    stacklevel=4,
                )


@dataclass(frozen=True)
class InitialHazards:
    """The initial cause-specific hazards at every level of the baseline treatment.

    Parameters
    ----------
    hazards : FloatArray
        ``(n, T, L, J)`` initial hazards :math:`\\lambda_l(k \\mid a, W)`, by unit, node,
        level and cause.
    no_event_nodes : tuple of tuple of int
        ``(node, cause index)`` pairs whose training rows held no event, so the fit
        predicts zero there and fits no learner.
    diagnostics : tuple
        Super Learner diagnostics per node and cause, in cause order.
    slots : dict of str to FloatArray
        By regimen label, the ``(n, T, U, J)`` hazards at each slot of a modified treatment
        policy at a continuous or mixed baseline node (:class:`MTPSlots`).  Empty on every
        other fit.
    observed : FloatArray or None
        ``(n, T, J)`` the hazards at each unit's observed treatment on a fit whose baseline
        node is continuous or mixed, which has no levels, and on a fit with a treatment at
        several nodes, whose level axis holds treatment paths that an observed path need not
        follow.  ``None`` on a held categorical node, where the observed level of ``hazards``
        holds them.
    """

    hazards: FloatArray
    no_event_nodes: tuple[tuple[int, int], ...] = ()
    diagnostics: tuple[tuple[object, ...], ...] = ()
    slots: dict[str, FloatArray] = field(default_factory=dict)
    observed: FloatArray | None = None


@dataclass(frozen=True)
class HazardLimits:
    """Follower limits by regimen, cause and horizon.

    Parameters
    ----------
    zero : BoolArray
        No follower event of this cause through the horizon.
    one : BoolArray
        A full node and no competing follower event.
    excluded : BoolArray
        A declared hazard bound rules out this limit.
    """

    zero: BoolArray
    one: BoolArray
    excluded: BoolArray

    def mask(self, horizons: Sequence[int]) -> BoolArray:
        """Targets omitted from the score equations."""
        return (self.zero | self.one)[:, :, np.asarray(horizons) - 1]


def follower_limits(
    followers: Sequence[BoolArray], events: FloatArray, bounds: HazardBounds | None
) -> HazardLimits | None:
    """Count positive-weight followers before accumulating over time."""
    counts = np.stack([np.sum(f, axis=0) for f in followers])[:, None, :]
    cases = np.stack([np.sum(events * f[:, :, None], axis=0).T for f in followers])
    seen = np.cumsum(cases, axis=2)
    zero = seen == 0
    full = (counts > 0) & (cases == counts)
    one = np.logical_or.accumulate(full, axis=2) & (seen == seen.sum(axis=1, keepdims=True))
    if not (zero.any() or one.any()):
        return None
    excluded = np.zeros_like(zero)
    if bounds is not None:
        positive = (bounds.lower.T > 0)[None] & (counts > 0)
        other = positive.sum(axis=1, keepdims=True) > positive
        free = full & ((bounds.lower + bounds.scale).T == 1)[None]
        possible = free & ~np.logical_or.accumulate(other, axis=2)
        excluded = (zero & np.logical_or.accumulate(positive, axis=2)) | (
            one & ~np.logical_or.accumulate(possible, axis=2)
        )
    return HazardLimits(zero, one, excluded)


@dataclass(frozen=True)
class HazardInputs:
    """Everything the targeting reads besides the hazards themselves.

    Parameters
    ----------
    at_risk : BoolArray
        ``(n, T)`` :math:`R_k`: uncensored through ``k`` and event-free before ``k``.
    events : FloatArray
        ``(n, T, J)`` :math:`dN_l(k)`, the event of each cause at each node, on the rows at
        risk and zero elsewhere.  A fraction in ``[0, 1]`` on the node panel of a fit with
        covariates after baseline: the walk loss and the scores are linear in it.
    observed : IntArray
        ``(n,)`` dense code of the baseline treatment each unit received.
    inverse : FloatArray
        ``(n, T, L)`` :math:`1 / (g(a \\mid W) G_k(a, W))` at every level, after
        ``g_bounds``.
    q : FloatArray
        ``(R, n, L)`` intervention probability :math:`q_r(a \\mid W)` of each regimen.
    weights : FloatArray
        ``(n,)`` observation weights, mean one.
    floor : OutcomeFloor or None
        The interval of the walk (:func:`hazard_floors`); each softmax logit is clipped into
        its logits after every step.  ``None`` until the caller has resolved it, under
        ``alpha="auto"``.
    empty : BoolArray
        ``(T, L, J)`` cells whose rows at risk with that observed level, of positive weight,
        exist and hold no event of that cause.  The hazard there is held at zero.
    full : BoolArray
        ``(T, L)`` cells whose rows at risk with that observed level, of positive weight,
        exist and all hold an event.  The all-cause hazard there is held at one.
    node_bounds : HazardBounds or None
        The bounded nodes, ``None`` when the fit declared none.
    excluded : BoolArray or None
        ``(T, L, J)`` cells of a bounded node whose maximum-likelihood hazard lies outside
        the bound: an empty cell under a positive lower bound, and every cause of a full
        cell.  No such cell is held, so the fluctuation pins it at the clip.  ``None`` when
        no node is bounded.
    loss_weight : FloatArray or None
        ``(n, T)`` loss weight :math:`\\omega_k = w\\, r(A, W) / G_k(A, W)` of a modified
        treatment policy walk, ``None`` on every other fit.  When it is set the clever
        covariate is :math:`\\kappa_{j,t}` alone, with no :math:`q / (g G)` factor, the loss
        and the score of node :math:`k` are weighted by :math:`\\omega_k`, ``inverse`` holds
        :math:`r / G_k` at every slot (only the observed slot is read), and ``q`` carries the
        branch probabilities of the plug-in alone.
    cells : IntArray or None
        ``(n, L)`` the held-cell key of each unit's slot, ``None`` when the slots are the
        treatment levels.  On a slot state the cell arrays ``empty``, ``full`` and
        ``excluded`` are indexed by key in place of level, and every slot whose key is ``c``
        takes the hold of cell ``c``.  On a design with a treatment at several nodes it is
        ``(n, T, U)``: the key of each slot's prefix value at each node.
    prefix : IntArray or None
        ``(n, T, U)`` on a design with a treatment at several nodes (:class:`PathSlots`):
        the flat index into ``(n, T, U)`` of the first slot that shares this slot's prefix
        through the node.  The direction sums the slots of one prefix and gives each copy the
        sum.  ``None`` on every other fit.
    observed_match : BoolArray or None
        ``(n, T, U)`` on a design with a treatment at several nodes: whether the unit's
        observed treatment prefix through the node is the slot's.  ``at_risk`` then holds
        only the person-nodes at risk whose observed prefix some slot carries, the ones
        whose residual enters a score or the loss, and ``inverse`` and ``q`` run along the
        slots.  ``None`` on every other fit.
    observed_cells : IntArray or None
        ``(n, T)`` on a design with a treatment at several nodes: the held-cell key of each
        unit's observed prefix through the node on the person-nodes at risk, ``-1`` elsewhere.
        These are the rows :func:`_held_cells` read each cell from, a unit whose observed
        prefix no slot of its own carries included.  ``None`` on every other fit.
    weight : FloatArray or None
        ``(R, n, T, L)`` the trimmed clever weight :math:`\\tilde w_{r,k}` of a fit with
        ``ratio_trim=`` (:func:`~cleverly.longitudinal.ratio_trim.trimmed_level_weights`).
        Where it is set, it replaces :math:`q_r / (g G_k)`, ``q`` times ``inverse``, in the
        clever covariate, the score, the influence curve and the direction; ``q`` still
        weights the plug-in.  ``None`` keeps the untrimmed arithmetic.
    limits : HazardLimits or None
        Targets at a follower limit, including those outside declared bounds.
    unbounded : FloatArray or None
        ``(n, T, L)`` :math:`1 / (g(a \\mid W) G_k(a, W))` before ``g_bounds``, ``inf`` where
        the chance is zero, in the layout of ``inverse``.  :meth:`boundary_cells` orders the rows
        of a held cell by it.  ``None`` on a fit without a held cell and on a weighted walk.
    cut : ScoredRows or None
        The rows whose score is not exactly zero, set by a trial of the collaborative search
        alone (:class:`~cleverly.longitudinal.collaborative._Trials`).  :func:`scores` then
        computes those rows and leaves exact zeros at the others, and :func:`solve_per_horizon`
        raises :class:`FallbackNeeded` where it would take the fallback fluctuation.
    """

    at_risk: BoolArray
    events: FloatArray
    observed: IntArray
    inverse: FloatArray
    q: FloatArray
    weights: FloatArray
    floor: OutcomeFloor | None
    empty: BoolArray
    full: BoolArray
    node_bounds: HazardBounds | None = None
    excluded: BoolArray | None = None
    loss_weight: FloatArray | None = None
    cells: IntArray | None = None
    prefix: IntArray | None = None
    observed_match: BoolArray | None = None
    observed_cells: IntArray | None = None
    weight: FloatArray | None = None
    cut: ScoredRows | None = None
    _paths: tuple[FloatArray, ...] = field(default=(), repr=False, kw_only=True)
    limits: HazardLimits | None = None
    unbounded: FloatArray | None = None

    def follows(self, regimen: int) -> BoolArray:
        """Positive-weight followers at risk at each node."""
        if self.multinode:
            mass = self.path_weight()[regimen]
        elif self.loss_weight is not None:
            mass = self.loss_weight
        else:
            mass = self.q_observed()[regimen, :, None] * self.inverse_observed()
        return self.at_risk & (self.weights[:, None] > 0) & (mass > 0)

    def with_limits(self) -> HazardInputs:
        """Attach the follower limits for a direct risk fit."""
        followers = [self.follows(r) for r in range(self.n_regimens)]
        limits = follower_limits(followers, self.events, self.node_bounds)
        return replace(self, limits=limits) if limits is not None else self

    @property
    def n(self) -> int:
        return int(self.at_risk.shape[0])

    @property
    def n_times(self) -> int:
        return int(self.at_risk.shape[1])

    @property
    def n_levels(self) -> int:
        return int(self.inverse.shape[2])

    @property
    def n_causes(self) -> int:
        return int(self.events.shape[2])

    @property
    def n_regimens(self) -> int:
        return int(self.q.shape[0])

    @property
    def bounds(self) -> tuple[float, float]:
        """The clip interval of every softmax logit."""
        if self.floor is None:
            raise RuntimeError("the walk's floor is not resolved; see hazard_floors")
        return self.floor.logits

    @property
    def rows(self) -> IntArray:
        return np.arange(self.n)

    @property
    def weighted(self) -> bool:
        """Whether the walk weights its loss (a modified treatment policy walk)."""
        return self.loss_weight is not None

    def node_weights(self) -> FloatArray:
        """``(n, T)`` the weight of each unit's loss term at each node.

        The observation weight, or the loss weight :math:`\\omega_k` of a weighted walk.
        """
        if self.loss_weight is not None:
            return np.asarray(self.loss_weight, dtype=float)
        return np.broadcast_to(self.weights[:, None], self.at_risk.shape)

    def q_observed(self) -> FloatArray:
        """``(R, n)`` :math:`q_r(A \\mid W)` at the observed level.

        A weighted walk carries its ratio in ``inverse`` and in its loss weight, so its
        factor here is one.
        """
        if self.weighted:
            return np.ones((self.n_regimens, self.n))
        return np.asarray(self.q[:, self.rows, self.observed], dtype=float)

    @property
    def multinode(self) -> bool:
        """Whether the slots are treatment paths of a design with several treatment nodes."""
        return self.prefix is not None

    def excess(self, share: FloatArray) -> HazardInputs:
        """The inputs whose score terms are what the cumulative bound leaves out.

        The score terms are linear in the clever weight at each row and node, so the terms at
        the weight times ``share`` are the terms at the raw weight less those at the bounded
        one.

        Parameters
        ----------
        share : FloatArray
            ``(n, T)``, or ``(R, n, T)`` on a trimmed fit, from :func:`excess_share`.

        Returns
        -------
        HazardInputs
            The inputs with the clever weight multiplied by ``share``.
        """
        if self.weight is None:
            return replace(self, inverse=self.inverse * share[:, :, None])
        by_regimen = np.broadcast_to(share, (self.n_regimens, *self.at_risk.shape))
        return replace(self, weight=self.weight * by_regimen[..., None])

    def observed_slot(self) -> IntArray:
        """``(n, T)`` a slot carrying each unit's observed prefix at each node.

        The first such slot, or slot zero where none does; ``at_risk`` is false there.
        """
        assert self.observed_match is not None
        return np.asarray(np.argmax(self.observed_match, axis=2), dtype=np.int64)

    def at_observed(self, array: FloatArray) -> FloatArray:
        """``(n, T, ...)`` the values of an ``(n, T, L, ...)`` slot array at the observed slot.

        On a held design the slot is each unit's observed level at every node.  On a design
        with several treatment nodes it is a slot carrying the observed prefix at the node,
        and every such slot holds the same hazard there.

        Parameters
        ----------
        array : FloatArray
            A state array with the slot on its third axis.

        Returns
        -------
        FloatArray
            The array at each unit's observed slot.
        """
        if self.prefix is None:
            return np.asarray(array[self.rows, :, self.observed])
        slot = self.observed_slot()
        nodes = np.arange(self.n_times)
        return np.asarray(array[self.rows[:, None], nodes[None, :], slot])

    def share_copies(self, array: FloatArray) -> FloatArray:
        """``(n, T, U, J)`` each slot's value replaced by that of its prefix's first slot.

        The initial hazards of two slots with one prefix through a node come from one
        regression at one design row; this makes the copies bit-equal, as the one-law
        argument needs.  Identity on every other fit.

        Parameters
        ----------
        array : FloatArray
            ``(n, T, U, J)`` values by slot.

        Returns
        -------
        FloatArray
            The values with every copy of one hazard equal.
        """
        if self.prefix is None:
            return array
        flat = np.asarray(array, dtype=float).reshape(-1, array.shape[-1])
        return np.asarray(flat[self.prefix], dtype=float)

    def prefix_sum(self, contribution: FloatArray) -> FloatArray:
        """``(n, T, U, J)`` the sum of ``contribution`` over the slots of each prefix class.

        Every copy of one hazard receives the same sum, read from one entry, so the copies
        stay bit-equal after a step.

        Parameters
        ----------
        contribution : FloatArray
            ``(n, T, U, J)`` each slot's own term.

        Returns
        -------
        FloatArray
            The summed terms, gathered back onto every slot.
        """
        assert self.prefix is not None
        ids = self.prefix.reshape(-1)
        size = ids.size
        flat = np.asarray(contribution, dtype=float).reshape(size, -1)
        total = np.empty_like(flat)
        for j in range(flat.shape[1]):
            total[:, j] = np.bincount(ids, weights=flat[:, j], minlength=size)
        return np.asarray(total[self.prefix], dtype=float)

    def block(self, start: int, stop: int) -> HazardInputs:
        """The inputs of rows ``start`` to ``stop``, every per-unit array sliced.

        The cell arrays ``empty``, ``full`` and ``excluded`` are shared by every unit and
        kept whole.  The flat ``prefix`` ids are rebased onto the block's own ``(n, T, U)``
        slots: a prefix class lies within one unit, so every id stays in the block and the
        sums of :meth:`prefix_sum` add the same terms in the same order.

        Parameters
        ----------
        start : int
            The first row.
        stop : int
            One past the last row.

        Returns
        -------
        HazardInputs
            The inputs of the rows.
        """

        def rows(array: Any) -> Any:
            return None if array is None else array[start:stop]

        prefix = self.prefix
        if prefix is not None:
            per_unit = int(prefix.shape[1] * prefix.shape[2])
            prefix = prefix[start:stop] - start * per_unit
            assert prefix.size == 0 or (
                int(prefix.min()) >= 0 and int(prefix.max()) < (stop - start) * per_unit
            ), "a prefix class spans two units"
        return replace(
            self,
            at_risk=self.at_risk[start:stop],
            events=self.events[start:stop],
            observed=self.observed[start:stop],
            inverse=self.inverse[start:stop],
            q=self.q[:, start:stop],
            weights=self.weights[start:stop],
            loss_weight=rows(self.loss_weight),
            cells=rows(self.cells),
            _paths=tuple(path[start:stop] for path in self._paths),
            prefix=prefix,
            observed_match=rows(self.observed_match),
            observed_cells=rows(self.observed_cells),
            weight=None if self.weight is None else self.weight[:, start:stop],
            cut=None,
            unbounded=rows(self.unbounded),
        )

    def path_weight(self) -> FloatArray:
        r"""``(R, n, T)`` :math:`\sum_{u:\, \bar u_k = \bar A_k} q_r(u) / (\bar g \bar c)_k(u)`.

        The inverse-weight factor of each unit's observed residual at each node on a design
        with several treatment nodes: the sum over the slots that carry the observed prefix.
        On a trimmed fit it sums the trimmed weight :attr:`weight` over the same slots.
        """
        assert self.observed_match is not None
        if self.weight is not None:
            return np.stack([self.carried(r).sum(axis=2) for r in range(self.n_regimens)])
        weight = np.where(self.at_risk[:, :, None] & self.observed_match, self.inverse, 0.0)
        return np.asarray(np.einsum("rnu,nku->rnk", self.q, weight), dtype=float)

    def carried(self, regimen: int) -> FloatArray:
        """``(n, T, U)`` the trimmed weight of ``regimen`` at the slots of the observed prefix.

        Zero at every other slot and off the scored person-nodes.  Read only on a trimmed fit
        with a treatment at several nodes.

        Parameters
        ----------
        regimen : int
            The regimen's index in report order.

        Returns
        -------
        FloatArray
            The weight on the scored slots, zero elsewhere.
        """
        assert self.weight is not None and self.observed_match is not None
        scored = self.at_risk[:, :, None] & self.observed_match
        return np.asarray(np.where(scored, self.weight[regimen], 0.0), dtype=float)

    def weight_observed(self) -> FloatArray:
        """``(R, n, T)`` the trimmed weight :attr:`weight` at each unit's observed level.

        Read only on a trimmed fit of a held design.  It takes no parameter.

        Returns
        -------
        FloatArray
            Each regimen's weight at the observed level of every unit and node.
        """
        assert self.weight is not None
        return np.asarray(np.moveaxis(self.weight, 3, 2)[:, self.rows, self.observed], dtype=float)

    def held_cells(self) -> tuple[BoolArray, BoolArray]:
        """``empty`` and ``full`` in the shape the state reads.

        On a level state these are the ``(T, L, J)`` and ``(T, L)`` cell arrays.  On a slot
        state each unit's slot reads the cell of its key, so they are ``(n, T, L, J)`` and
        ``(n, T, L)``.  On a design with several treatment nodes the key depends on the node.

        Returns
        -------
        tuple of BoolArray
            The held-at-zero and held-at-one arrays.
        """
        if self.cells is None:
            return self.empty, self.full
        if self.cells.ndim == 3:
            nodes = np.arange(self.n_times)[None, :, None]
            return (
                np.asarray(self.empty[nodes, self.cells], dtype=bool),
                np.asarray(self.full[nodes, self.cells], dtype=bool),
            )
        empty = np.moveaxis(self.empty[:, self.cells], 0, 1)
        full = np.moveaxis(self.full[:, self.cells], 0, 1)
        return np.asarray(empty, dtype=bool), np.asarray(full, dtype=bool)

    def inverse_observed(self) -> FloatArray:
        """``(n, T)`` the inverse mechanism at the observed level."""
        return np.asarray(self.inverse[self.rows, :, self.observed], dtype=float)

    def _read_slots(self, regimen: int) -> BoolArray:
        """Slots with positive regimen probability on positive-weight histories."""
        return (self.q[regimen] > 0.0) & (self.weights > 0.0)[:, None]

    def _read_levels(self, regimen: int) -> BoolArray:
        """Levels read by a regimen when the slot keys are the same at every node."""
        owned = self._read_slots(regimen)
        if self.cells is None:
            return np.any(owned, axis=0)
        read = np.zeros(self.full.shape[1], dtype=bool)
        read[np.unique(self.cells[owned])] = True
        return read

    def constant_nodes(self, regimen: int, horizon: int) -> tuple[int, ...]:
        """The nodes up to ``horizon`` with an empty or full cell at a level ``regimen`` reads.

        A regimen reads a level when it puts mass on it for a unit of positive weight. The
        influence curve term of such a cell is identically zero, which is the case
        :func:`~cleverly.longitudinal.sequential.constant_nodes` reports.  A cell of a
        bounded node that the bound excludes is not held, so it is left out.
        """
        held = self.empty.any(axis=2) | self.full
        if self.cells is not None and self.cells.ndim == 3:
            owned = self._read_slots(regimen)
            flagged = np.array(
                [bool(np.any(held[k, self.cells[:, k, :][owned]])) for k in range(horizon)],
                dtype=bool,
            )
            return tuple(int(k) + 1 for k in np.flatnonzero(flagged))
        read = self._read_levels(regimen)
        flagged = held[:horizon][:, read].any(axis=1)
        return tuple(int(k) + 1 for k in np.flatnonzero(flagged))

    def boundary_cells(
        self, regimen: int, horizon: int, survival: FloatArray | None = None
    ) -> tuple[BoundaryCell, ...]:
        """The cells of :meth:`constant_nodes`, each with its rows, for the node supplement.

        A cell is a node and a cell key ``regimen`` reads: an observed level, or on a slot
        state the key of a unit's observed slot.  Its rows are the rows at risk at the node
        with that key and positive weight, the rows :func:`_held_cells` found it from.  Its
        dropped residuals are the causes held at zero, plus one when the all-cause hazard is
        held at one.  With ``survival``, the ``(n, T, L)`` probability of no event through each
        node at the reported hazards, a cell in which some row carries the regimen's weight also
        gets its order and its mass (:meth:`_weighed`).
        """
        if self.cells is not None and self.cells.ndim == 3:
            return self._multinode_boundary_cells(regimen, horizon, survival)
        keys = self.observed if self.cells is None else self.cells[:, 0]
        read = self._read_levels(regimen)
        cells: list[BoundaryCell] = []
        for k in range(min(horizon, self.n_times)):
            for level in np.flatnonzero(read):
                empty = int(np.sum(self.empty[k, level]))
                full = bool(self.full[k, level])
                if not (empty or full):
                    continue
                rows = self.at_risk[:, k] & (keys == level) & (self.weights > 0.0)
                cells.append(
                    BoundaryCell(k + 1, rows, 1.0 if full and not empty else 0.0, empty + full)
                )
                if survival is not None:
                    slots: Any = (
                        np.arange(self.n_levels) == level
                        if self.cells is None
                        else self.cells == level
                    )
                    cells[-1] = self._weighed(cells[-1], regimen, slots, survival)
        return tuple(cells)

    def _weighed(
        self, cell: BoundaryCell, regimen: int, slots: BoolArray, survival: FloatArray
    ) -> BoundaryCell:
        """``cell`` with the order and the mass of every row, where a row of it carries weight.

        ``slots`` marks the levels or slots with the cell's key, ``(L,)`` or ``(n, L)``.  The mass
        is the plug-in's: a policy at a continuous dose sums the slots its branches assign, and
        its observed slot has probability zero.  A weighted walk has no order: its ratio is known at
        the observed treatment and not at the policy's, so the cuts run by the clever weight.
        """
        k = cell.time - 1
        q = np.asarray(self.q[regimen], dtype=float)
        chosen = np.broadcast_to(slots, q.shape) & (q > 0.0)
        if self.observed_match is not None:
            follows = (chosen & self.observed_match[:, k]).any(axis=1) & self.at_risk[:, k]
        elif self.loss_weight is not None:
            follows = self.loss_weight[:, k] > 0.0
        else:
            follows = q[self.rows, self.observed] > 0.0
        if not np.any(cell.rows & follows):
            return cell
        share = np.where(chosen, q, 0.0)
        before = share if k == 0 else share * survival[:, k - 1]
        mass = self.weights * before.sum(axis=1)
        if self.weighted:
            return cell._replace(order=None, mass=mass)
        if self.unbounded is None:  # pragma: no cover - caller contract
            raise AssertionError("a held cell is ordered by the treatment chance before the bound")
        # A slot of probability zero adds nothing, also where its chance is zero.
        terms = np.zeros(q.shape)
        np.multiply(share, self.unbounded[:, k], out=terms, where=chosen)
        order = np.zeros(self.n)
        np.multiply(self.weights, terms.sum(axis=1), out=order, where=self.weights > 0.0)
        return cell._replace(order=order, mass=mass)

    def _multinode_boundary_cells(
        self, regimen: int, horizon: int, survival: FloatArray | None = None
    ) -> tuple[BoundaryCell, ...]:
        """:meth:`boundary_cells` on a design with a treatment at several nodes.

        Slot keys depend on the node. At each node, take the keys of the slots that
        :meth:`_read_slots` selects, as in :meth:`constant_nodes`.
        A cell's rows are the units at risk at the node whose observed prefix has the
        cell's key, the rows :func:`_held_cells` counted, so ``m`` counts the units the hold
        was read from.
        """
        assert self.cells is not None and self.observed_cells is not None
        owned = self._read_slots(regimen)
        cells: list[BoundaryCell] = []
        for k in range(min(horizon, self.n_times)):
            for key in np.unique(self.cells[:, k, :][owned]):
                empty = int(np.sum(self.empty[k, key]))
                full = bool(self.full[k, key])
                if not (empty or full):
                    continue
                rows = (self.observed_cells[:, k] == key) & (self.weights > 0.0)
                cells.append(
                    BoundaryCell(k + 1, rows, 1.0 if full and not empty else 0.0, empty + full)
                )
                if survival is not None:
                    slots = self.cells[:, k, :] == key
                    cells[-1] = self._weighed(cells[-1], regimen, slots, survival)
        return tuple(cells)


@dataclass(frozen=True)
class ScoredRows:
    """The rows of a trial that can score, and the inputs of those rows alone.

    Parameters
    ----------
    rows : IntArray
        The rows, in increasing order.
    inputs : HazardInputs
        The trial's inputs at ``rows``, on a held design with no bounded node.
    """

    rows: IntArray
    inputs: HazardInputs


class FallbackNeeded(Exception):
    """A trial's Newton step did not reduce its score, so the whole solve must score it."""


def clip_logits(
    logits: FloatArray, bounds: tuple[float, float], bounded: BoolArray | None = None
) -> FloatArray:
    """Clip softmax cause logits into ``bounds`` without losing the ratios between causes.

    Where a unit's largest cause logit at a node exceeds the upper bound, every cause logit of
    that unit and node moves down by the same constant, so the largest sits at the bound and
    :math:`\\lambda_j / \\lambda_l` is kept.  Each logit is then clipped into ``bounds``, so a
    cause that the shift pushes under the lower bound comes back up to it.  With one cause the
    shift is the clip.  A node of ``bounded``, ``(T,)``, holds independent per-cause logits and
    takes the per-cause clip alone.

    Parameters
    ----------
    logits : FloatArray
        ``(n, T, ..., J)`` cause logits, the node on the second axis.
    bounds : tuple of float
        The clip interval.
    bounded : BoolArray or None, default=None
        ``(T,)`` the bounded nodes.

    Returns
    -------
    FloatArray
        The clipped logits.  A logit at :math:`-\\infty` comes back at the lower bound.
    """
    eta = np.asarray(logits, dtype=float)
    return _clip_logits_into(np.array(eta, dtype=float, copy=True), eta, bounds, bounded)


def _clip_logits_into(
    out: FloatArray,
    eta: FloatArray,
    bounds: tuple[float, float],
    bounded: BoolArray | None = None,
) -> FloatArray:
    """:func:`clip_logits` of ``eta`` written over ``out``, a float copy of it the caller owns.

    The values are those of the shipped ``np.clip(np.where(over, (eta - top) + high, eta))``,
    element for element: the shifted cells take ``(eta - top) + high``, every other cell keeps
    ``eta``, and the clip runs in place, so no full-size temporary is made (X137 part 2b).
    ``out`` may be ``eta`` itself.
    """
    low, high = bounds
    top = np.max(eta, axis=-1)
    over = np.isfinite(top) & (top > high)
    if bounded is not None:
        node = np.asarray(bounded, dtype=bool).reshape((1, -1) + (1,) * (eta.ndim - 3))
        over = over & ~node
    if over.any():
        with np.errstate(invalid="ignore"):
            # (eta - top) + high puts the largest logit at exactly ``high``, as the clip would.
            out[over] = (eta[over] - top[over][..., None]) + high
    np.clip(out, low, high, out=out)
    return out


def _per_unit(cells: BoolArray, ndim: int) -> BoolArray:
    """A cell array with a unit axis: shared cells gain a leading axis of one.

    A level state holds one ``(T, L, ...)`` cell array for every unit, and a slot state one
    per unit, ``(n, T, L, ...)``, already of ``ndim`` axes.
    """
    return cells if cells.ndim == ndim else cells[None]


def softmax_logits(hazards: FloatArray, high: float, full: BoolArray | None = None) -> FloatArray:
    """``(n, T, L, J)`` softmax logits of hazards, before the clip into the bounds.

    A unit with some mass left on no event takes :math:`\\log(\\lambda_j / \\lambda_0)`.  A
    unit with none left, which is every unit of a ``full`` cell, ``(T, L)``, and any other unit
    whose fitted hazards sum to one or more, has no finite reference.  It takes
    :math:`\\log(\\lambda_j / \\max_l \\lambda_l) + \\text{high}`, the ratio-keeping upper
    clip of :func:`clip_logits`: the largest cause sits at ``high`` and every ratio
    :math:`\\lambda_j / \\lambda_l` is kept down to the lower bound.  A full cell's softmax has
    no no-event category, so the common constant does not move its split.

    Parameters
    ----------
    hazards : FloatArray
        ``(n, T, L, J)`` hazards.
    high : float
        The upper clip of a logit.
    full : BoolArray or None, default=None
        ``(T, L)`` cells whose all-cause hazard is held at one.

    Returns
    -------
    FloatArray
        The logits, unclipped.  A zero hazard has a logit of :math:`-\\infty`.
    """
    lam = np.asarray(hazards, dtype=float)
    reference = 1.0 - lam.sum(axis=-1)
    largest = lam.max(axis=-1)
    spent = reference <= 0.0
    if full is not None:
        spent = spent | _per_unit(np.asarray(full, dtype=bool), 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = np.log(lam) - np.log(reference)[..., None]
        topped = np.log(lam) - np.log(largest)[..., None] + high
    return np.asarray(np.where((spent & (largest > 0.0))[..., None], topped, eta), dtype=float)


def _row_blocks(n: int) -> list[tuple[int, int]]:
    """``(start, stop)`` of each row block of ``n`` rows, :data:`_WALK_BLOCK` rows at most."""
    size = max(int(_WALK_BLOCK), 1)
    return [(start, min(start + size, n)) for start in range(0, n, size)]


def _state_arrays(
    logits: FloatArray, full: BoolArray | None, node_bounds: HazardBounds | None
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The hazards, survival and incidence of :class:`HazardState` from its fields.

    Every operation is element-wise, a sum over the causes, or a running product or sum
    along the nodes, so the arrays of a row slice of ``logits`` are that slice of the
    arrays of the whole, bit for bit.
    """
    eta = np.asarray(logits, dtype=float)
    # The arrays are reused in place where the shipped expressions made a new one, so a
    # state holds its four arrays and at most one temporary of their size.
    expo = np.exp(eta)
    events = expo.sum(axis=-1)
    if full is None:
        denominator = np.add(events, 1.0, out=events)
        none = 1.0 / denominator
    else:
        held = _per_unit(np.asarray(full, dtype=bool), 3)
        denominator = np.where(held, events, 1.0 + events)
        none = np.where(held, 0.0, 1.0 / denominator)
    if eta.flags.c_contiguous:
        # Every operand is C-ordered, so the quotient written over ``expo`` has the layout
        # of the new array the shipped expression made.
        hazards = np.divide(expo, denominator[..., None], out=expo)
    else:
        hazards = expo / denominator[..., None]
    del expo, denominator, events
    if node_bounds is not None and node_bounds.active:
        bounded = node_bounds.hazards(eta)
        hazards[:, node_bounds.bounded] = bounded
        none = np.array(none, dtype=float)
        none[:, node_bounds.bounded] = 1.0 - bounded.sum(axis=-1)
    survival = np.cumprod(none, axis=1)
    del none
    before = np.empty_like(survival)
    before[:, :1] = 1.0
    before[:, 1:] = survival[:, :-1]
    # A running sum of non-negative terms, so every unit's incidence is non-decreasing
    # over the nodes in floating point.
    incidence = np.multiply(before[..., None], hazards)
    del before
    np.cumsum(incidence, axis=1, out=incidence)
    return hazards, survival, incidence


def _levels_of(mixtures: FloatArray, weights: FloatArray) -> FloatArray:
    """``(R, J, T)`` the weighted mean over the units of ``(R, J, n, T)`` mixtures.

    One reduction per regimen and cause, over an ``(n, T)`` array in one order shared by
    every horizon, which keeps a curve non-decreasing in floating point.
    """
    out = np.empty((mixtures.shape[0], mixtures.shape[1], mixtures.shape[3]))
    for r in range(mixtures.shape[0]):
        for j in range(mixtures.shape[1]):
            out[r, j] = np.average(mixtures[r, j], axis=0, weights=weights)
    return out


@dataclass(frozen=True)
class HazardState:
    """One set of hazards, held as clipped softmax logits.

    The state holds its logits alone.  ``hazards``, ``survival`` and ``incidence`` are
    computed from them on first read and kept.  The walk reads none of them: it reads the
    arrays of one row block at a time through :meth:`block`, so a state it walks past holds
    only its logits (X137 part 2c).

    Parameters
    ----------
    logits : FloatArray
        ``(n, T, L, J)`` :math:`\\eta_l = \\log(\\lambda_l / \\lambda_0)`, clipped by
        :func:`clip_logits`.
    full : BoolArray or None
        ``(T, L)`` cells whose no-event probability :math:`\\lambda_0` is held at exactly
        zero, or ``(n, T, L)`` on a slot state.  The logits there split the event among the
        causes, :math:`\\lambda_l = e^{\\eta_l} / \\sum_m e^{\\eta_m}`, so a common
        constant added to them leaves the split unchanged.
    node_bounds : HazardBounds or None
        The bounded nodes.  There ``logits`` holds
        :math:`\\theta_j = \\operatorname{logit}((\\lambda_j - l_j) / s_j)` for every cause.

    Attributes
    ----------
    hazards : FloatArray
    survival : FloatArray
    incidence : FloatArray
    """

    logits: FloatArray
    full: BoolArray | None = None
    node_bounds: HazardBounds | None = None

    def _arrays(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """The three state arrays, computed once and kept in the instance."""
        kept = self.__dict__
        if "incidence" not in kept:
            hazards, survival, incidence = _state_arrays(self.logits, self.full, self.node_bounds)
            # The frozen dataclass forbids attribute assignment; the cache is the instance
            # dictionary that ``cached_property`` reads, so the three arrays fill together.
            kept.setdefault("hazards", hazards)
            kept.setdefault("survival", survival)
            kept.setdefault("incidence", incidence)
        return kept["hazards"], kept["survival"], kept["incidence"]

    @cached_property
    def hazards(self) -> FloatArray:
        """``(n, T, L, J)`` :math:`\\lambda_l`, the hazard of each cause."""
        return self._arrays()[0]

    @cached_property
    def survival(self) -> FloatArray:
        """``(n, T, L)`` :math:`S(k)`, the probability of no event through node ``k``."""
        return self._arrays()[1]

    @cached_property
    def incidence(self) -> FloatArray:
        """``(n, T, L, J)`` :math:`F_j(k)`, the cumulative incidence of each cause."""
        return self._arrays()[2]

    def __getstate__(self) -> dict[str, Any]:
        # The three arrays are recomputed from the logits on first read, bit for bit, so an
        # artifact holds the logits alone.
        state = dict(self.__dict__)
        for name in ("hazards", "survival", "incidence"):
            state.pop(name, None)
        return state

    def block(self, start: int, stop: int) -> HazardState:
        """The state of rows ``start`` to ``stop``, its arrays computed apart.

        The arrays are those :func:`_state_arrays` gives on the slice of the logits, which
        are the slice of the whole state's arrays bit for bit.  A per-unit ``full`` of a slot
        state is sliced with the rows, and a shared ``(T, L)`` one is kept whole.  When this
        state already holds its arrays, the block reads slices of them.

        Parameters
        ----------
        start : int
            The first row.
        stop : int
            One past the last row.

        Returns
        -------
        HazardState
            The state of the rows.
        """
        full = self.full
        if full is not None and np.ndim(full) == 3:
            full = full[start:stop]
        part = HazardState(self.logits[start:stop], full, self.node_bounds)
        kept = self.__dict__
        if "incidence" in kept:
            for name in ("hazards", "survival", "incidence"):
                part.__dict__[name] = kept[name][start:stop]
        return part

    @classmethod
    def from_hazards(
        cls,
        hazards: FloatArray,
        bounds: tuple[float, float],
        empty: BoolArray | None = None,
        full: BoolArray | None = None,
        node_bounds: HazardBounds | None = None,
    ) -> HazardState:
        """The state of ``(n, T, L, J)`` hazards, with the logits clipped by :func:`clip_logits`.

        A cell of ``empty``, ``(T, L, J)``, holds the hazard at exactly zero for every unit,
        its logit at :math:`-\\infty`.  A cell of ``full``, ``(T, L)``, holds the all-cause
        hazard at exactly one for every unit, and its logits are those of
        :func:`softmax_logits`, which keep the fitted ratios :math:`\\lambda_j / \\lambda_l`
        among the causes down to the lower bound.  No fluctuation moves either hold.
        At a node of ``node_bounds`` the logit is
        :math:`\\operatorname{logit}((\\lambda_j - l_j) / s_j)`, clipped into ``bounds``, so the
        hazard lies in :math:`[l_j + \\delta s_j, l_j + \\upsilon s_j]`, with
        :math:`(\\delta, \\upsilon)` the interval of the walk.
        """
        lam = np.asarray(hazards, dtype=float)
        low, high = bounds
        eta = softmax_logits(lam, high, full)
        bounded = None
        if node_bounds is not None and node_bounds.active:
            k = bounded = node_bounds.bounded
            share = np.clip(
                (lam[:, k] - node_bounds.lower[k][None, :, None, :])
                / node_bounds.scale[k][None, :, None, :],
                0.0,
                1.0,
            )
            with np.errstate(divide="ignore"):
                eta[:, k] = np.log(share) - np.log(1.0 - share)
        eta = clip_logits(np.nan_to_num(eta, nan=low, posinf=high, neginf=low), bounds, bounded)
        if empty is not None:
            eta = np.where(_per_unit(np.asarray(empty, dtype=bool), 4), -np.inf, eta)
        return cls(eta, full, node_bounds)

    def moved(self, delta: FloatArray, bounds: tuple[float, float]) -> HazardState:
        """The state after adding ``delta`` to every logit, then clipping by :func:`clip_logits`.

        A logit at :math:`-\\infty`, a hazard held at zero, stays there, and so does a held
        all-cause hazard of one.  The bounded nodes stay bounded: ``delta`` there is the
        step on :math:`\\theta_j`, which :func:`direction` has scaled by :math:`s_j`.
        """
        # In place on the one new array, element for element the shipped
        # ``np.where(isneginf(logits), -inf, clip_logits(logits + delta))`` (X137 part 2b).
        return self._settled(np.add(self.logits, delta), bounds)

    def reclipped(self, bounds: tuple[float, float]) -> HazardState:
        """The state clipped into narrower ``bounds``, as if it were built at them.

        Parameters
        ----------
        bounds : tuple of float
            The clip interval, inside the one the state was built at.

        Returns
        -------
        HazardState
            The clipped state, or this one when no logit moves.
        """
        state = self._settled(np.array(self.logits, copy=True), bounds)
        return self if np.array_equal(state.logits, self.logits) else state

    def moved_into(self, delta: FloatArray, bounds: tuple[float, float]) -> HazardState:
        """:meth:`moved`, with the new logits written over ``delta``, which the caller owns.

        Element for element the logits of :meth:`moved`, so the walk holds one candidate
        array, not a step and a candidate (X137 part 2c).
        """
        return self._settled(np.add(self.logits, delta, out=delta), bounds)

    def _settled(self, logits: FloatArray, bounds: tuple[float, float]) -> HazardState:
        """The state of moved ``logits``, clipped in place, the held zeros put back."""
        node_bounds = self.node_bounds
        bounded = node_bounds.bounded if node_bounds is not None and node_bounds.active else None
        _clip_logits_into(logits, logits, bounds, bounded)
        logits[np.isneginf(self.logits)] = -np.inf
        return HazardState(logits, self.full, self.node_bounds)

    def levels(self, q: FloatArray, weights: FloatArray) -> FloatArray:
        """``(R, J, T)`` plug-in incidence of every regimen and cause at every node.

        One reduction per regimen and cause, over an ``(n, T)`` array in one order shared by
        every horizon, which keeps a curve non-decreasing in floating point.
        """
        return _levels_of(self.mixtures(q), weights)

    def mixture(self, q: FloatArray, cause: int) -> FloatArray:
        """``(n, T)`` :math:`\\sum_a q(a \\mid W) F_j(\\cdot \\mid a, W)`, summed in level order."""
        return self._mixtures(q[None], (cause,))[0, 0]

    def mixtures(self, q: FloatArray) -> FloatArray:
        """``(R, J, n, T)`` :meth:`mixture` of every regimen of ``(R, n, L)`` ``q`` and cause."""
        return self._mixtures(q, tuple(range(self.logits.shape[-1])))

    def _mixtures(self, q: FloatArray, causes: tuple[int, ...]) -> FloatArray:
        """The mixtures of ``causes``, read one row block of the incidence at a time."""
        n, n_times = self.logits.shape[:2]
        out = np.empty((q.shape[0], len(causes), n, n_times))
        for start, stop in _row_blocks(n):
            incidence = self.block(start, stop).incidence
            for r in range(q.shape[0]):
                weight = q[r, start:stop]
                for c, cause in enumerate(causes):
                    # The shipped running sum in level order, into the regimen's rows.
                    total = out[r, c, start:stop]
                    np.multiply(weight[:, 0, None], incidence[:, :, 0, cause], out=total)
                    for level in range(1, q.shape[2]):
                        total += weight[:, level, None] * incidence[:, :, level, cause]
        return out


class BoundPass(NamedTuple):
    """Follower limit and convergence of its separate bounded backward pass."""

    limit: int
    converged: bool
    n_iter: int
    failure: str | None


@dataclass(frozen=True)
class HazardFit:
    """The targeting record of a hazard fit.

    A one-step fit has one record shared by every reported parameter.  A per-horizon fit
    has one record per horizon.

    Parameters
    ----------
    algorithm : {"per_horizon", "one_step"}
        The targeting algorithm.
    targets : tuple of tuple
        ``(regimen, cause, horizon)`` of every target, in score order.  A separable-effects
        fit targets each hazard factor apart and appends the factor,
        ``(regimen, cause, horizon, factor)``.  A working-model fit targets the score of
        every coefficient, ``(term, cause)``.
    converged : bool
        Whether every target's relative score reached ``tol`` at the reported hazards.  Under
        a declared stopping rule, whether the rule ratio is at most one there.
    n_iter : int
        Outer iterations of a per-horizon fit, or accepted steps of a one-step walk.
    score_initial : FloatArray
        The score of every target at the initial hazards.
    score : FloatArray
        The score of every target at the reported hazards.
    score_scale : FloatArray
        The largest each score could be, ``mean(|w| sum_l |h_l|)`` over the rows at risk.
    trace : tuple of float
        The relative score after each iteration or accepted step, starting at the initial
        fit.
    initial_levels : FloatArray
        The plug-in value of every target at the initial hazards.  For a working-model fit,
        the coefficients projected from the initial hazards.
    sigma : FloatArray or None
        The fixed diagonal metric of a one-step walk.  A working-model walk uses the full
        covariance of its targets' curves, and this is that covariance's floored diagonal.
    norm_trace : tuple of float
        The accepted :math:`\\Sigma`-norm of the score of a one-step walk.
    walk_loss_trace : tuple of float
        The accepted walk loss of a one-step walk: the negative weighted log-likelihood at
        the unbounded nodes plus the quasi-binomial loss at the bounded nodes.
    failure : str or None
        Why the targeting stopped short, ``None`` when it converged.
    tol : float
        The relative-score tolerance.
    stopping : {"relative", "scaled_var", "sample_size"}
        The stopping rule the targeting stopped by.
    thresholds : FloatArray or None
        The threshold of every target under a declared rule, at the reported hazards.
    rule_ratio : float or None
        The largest score over its threshold under a declared rule, at the reported hazards.
    best_iterate : int or None
        The reported iterate under ``iterate="best"``, ``None`` under ``"last"``.
    bound_excludes_data : tuple of tuple of int
        ``(node, level code, cause index)`` of every cell that a node bound excludes, with
        the node counted from one. A negative code counts regimens from -1 when the
        exclusion spans levels.
    share_clipped : tuple of tuple
        ``(node, cause index, share)`` at every bounded node and cause: the share of the
        ``(unit, level)`` initial hazards that the bound clipped.
    phase : {"walk", "iterative", "jacobian"} or None
        For a separable fit, the targeting phase that reached the reported state: the
        one-step walk, the iterative TMLE, or Newton steps on the full score Jacobian.
        ``None`` for every other fit.
    nodes : tuple of HazardFit
        On a fit with covariates after baseline, the record of each node walk of the regimen's
        backward pass, node 1 first (:mod:`cleverly.longitudinal.hazard_backward`).  The
        regimen's record then sums the node scores and scales, each multiplied by
        :math:`n_k / n`, ``n_iter`` is the total of accepted steps, ``trace`` holds the final
        relative score of each node walk in walk order (the last node first), and
        ``initial_levels`` is node 1's initial plug-in.  That plug-in's continuation was
        fitted on the *targeted* later nodes, so it is not the untargeted estimator's
        plug-in; :func:`~cleverly.longitudinal.hazard_backward.untargeted` gives that one.
        The summed score of a stalled node is divided by the scale summed over every node and
        can cancel against another node's, so :attr:`relative_score` reads the largest node
        relative score instead.  Empty on every other fit.
    coding_bound : float or None
        Bound across coefficient codings at the reported hazards under relative stopping.
        Infinite on numerical failure of the bound, absent when the bound was not evaluated.
    limit_targets : tuple
        Regimen, cause, horizon and follower limit for each unsolved target.
    outcome_floor : OutcomeFloor or None
        The interval the walk clipped its hazards into, ``None`` on an untargeted record.
    """

    algorithm: HazardAlgorithm
    targets: tuple[
        tuple[str, str | None, int] | tuple[str, str | None, int, str] | tuple[str, str | None],
        ...,
    ]
    converged: bool
    n_iter: int
    score_initial: FloatArray
    score: FloatArray
    score_scale: FloatArray
    trace: tuple[float, ...]
    initial_levels: FloatArray
    sigma: FloatArray | None = None
    norm_trace: tuple[float, ...] = ()
    walk_loss_trace: tuple[float, ...] = ()
    failure: TargetingFailure | None = None
    tol: float = 0.0
    stopping: str = "relative"
    thresholds: FloatArray | None = None
    rule_ratio: float | None = None
    best_iterate: int | None = None
    bound_excludes_data: tuple[tuple[int, int, int], ...] = ()
    share_clipped: tuple[tuple[int, int, float], ...] = ()
    phase: Literal["walk", "iterative", "jacobian"] | None = None
    nodes: tuple[HazardFit, ...] = ()
    outcome_floor: OutcomeFloor | None = None
    limit_targets: tuple[tuple[str, str | None, int, int | BoundPass], ...] = ()
    coding_bound: float | None = None

    @property
    def relative_score(self) -> float:
        """The largest target score relative to its scale, at the reported hazards.

        On a backward pass the largest over the node walks, each read on its own score and
        scale, so a stalled node walk is not diluted by the others.
        """
        if self.nodes:
            return max(node.relative_score for node in self.nodes)
        return relative_score(self.score, self.score_scale)


# ----------------------------------------------------------------------- nuisances


def level_plans(data: LongitudinalData) -> tuple[Plan, ...]:
    """One static plan per level of the baseline treatment, for the mechanism at each level.

    Each plan holds its level's code at every node, as the static plan of that arm does on
    a held design.  Its label cannot clash with a regimen's, since a regimen label never
    starts with a NUL character.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel of a held design.

    Returns
    -------
    tuple of Plan
        One plan per level, in code order.
    """
    from .regimen import Regimen

    out = []
    for code, level in enumerate(data.treatment_levels[0]):
        regimen = Regimen(level_label(code), (level,) * data.n_decisions)
        # Read-only and owned, so a recipe keeps the arm without a copy (X137 part 2c).
        values = np.full((data.n, data.n_times), float(code))
        values.setflags(write=False)
        out.append(Plan(regimen, values))
    return tuple(out)


def level_label(code: int) -> str:
    """The internal label of the mechanism evaluated at level ``code``."""
    return f"\x00hazard-level-{code}"


def regimen_weights(data: LongitudinalData, plans: Sequence[Plan]) -> FloatArray:
    """``(R, n, L)`` :math:`q_r(a \\mid W)` of every regimen at the baseline decision.

    A static arm and a rule are one-hot at the arm they assign; a policy is its evaluated
    density.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel of a held design.
    plans : sequence of Plan
        The regimens' plans.

    Returns
    -------
    FloatArray
        One ``(n, L)`` matrix per regimen.
    """
    n_levels = len(data.treatment_levels[0])
    out = np.zeros((len(plans), data.n, n_levels))
    for r, plan in enumerate(plans):
        if plan.is_policy_node(1):
            out[r] = np.asarray(plan.policy_at(1), dtype=float)
        else:
            codes = np.asarray(plan.values[:, 0], dtype=np.int64)
            out[r, np.arange(data.n), codes] = 1.0
    return out


def event_indicators(data: LongitudinalData) -> tuple[BoolArray, FloatArray]:
    """``R_k`` and ``dN_l(k)`` of every unit, node and cause.

    Parameters
    ----------
    data : LongitudinalData
        A survival panel.

    Returns
    -------
    tuple
        ``(n, T)`` at-risk indicator and ``(n, T, J)`` event indicator, zero off the risk
        set.
    """
    assert data.event is not None
    n, n_times = data.n, data.n_times
    free = np.ones((n, n_times + 1), dtype=bool)
    free[:, 1:] = ~data.event
    uncensored = np.cumprod(data.uncensored, axis=1).astype(bool)
    at_risk = uncensored & free[:, :-1]
    cumulative = data.event[:, :, None] if data.cause_event is None else data.cause_event
    previous = np.concatenate(
        [np.zeros((n, 1, cumulative.shape[2]), dtype=bool), cumulative[:, :-1]], axis=1
    )
    events = (cumulative & ~previous & at_risk[:, :, None]).astype(float)
    return at_risk, events


def fit_hazards(
    data: LongitudinalData,
    levels: Sequence[Plan],
    *,
    learner: Learner,
    folds: Folds,
    n_jobs: int = 1,
    hazard_pooling: str = "node",
    cause_order: Sequence[int] | None = None,
    slots: Sequence[MTPSlots] = (),
    fit_rows: BoolArray | None = None,
    current_levels: bool = False,
) -> InitialHazards:
    """Fit the sequential pseudo-hazards at every node and cause, out of fold.

    Cause :math:`j` at node :math:`k` regresses its event on the rows at risk that had no
    event of an earlier cause at :math:`k`, which is ``survtmle``'s
    :math:`\\rho_j`; then :math:`\\lambda_j = \\rho_j (1 - \\sum_{i < j} \\lambda_i)`
    (``hazards_estimate.R``).  The design is the node's mechanism history, the baseline
    covariates and the baseline treatment, and every level is predicted for every unit.

    Parameters
    ----------
    data : LongitudinalData
        A survival panel of a held design.  A covariate block at a node up to ``k`` enters
        the node-``k`` design through the mechanism history.
    levels : sequence of Plan
        One plan per treatment level, from :func:`level_plans`.
    learner : object
        The hazard learner, a classifier.
    folds : Folds
        The outer split.
    n_jobs : int
        Worker count.
    hazard_pooling : {"node", "pooled"}
        ``"pooled"`` fits each cause's :math:`\\rho_j` once over the eligible rows of every
        node, with the node's grid time as a numeric column, as ``survtmle``'s ``glm.ftime``
        reads ``t``.  A unit keeps its fold at every node.  A cause with no event at any node
        pools nothing and has zero hazard.
    cause_order : sequence of int or None
        The cause indices in fit order, ``None`` for code order.  A separable fit fits its
        declared first cause first, so that :math:`\\rho` of the second cause is its hazard
        among those free of the first.
    slots : sequence of MTPSlots
        The slots of each modified treatment policy at a continuous or mixed baseline node.
        Every slot is predicted from the same fit, at :func:`slot_design`, and the observed
        treatment is predicted at the fit's own design, as it is on a multi-node design
        without slots.  ``"pooled"`` is refused beside one (H24).
    fit_rows : BoolArray or None
        ``(n,)`` the rows every regression may train on, ``None`` for every row.  An outer
        fold's untargeted backward pass of a fit with covariates after baseline trains on its
        own training rows with the single fold, and predicts every row.
    current_levels : bool, default False
        Predict node :math:`k` at each unit's observed earlier treatments with the node-:math:`k`
        treatment set to each of node :math:`k`'s levels, the slot hazards a design with a
        treatment at several nodes and covariates after baseline reads (X70 part (b2)).
        ``levels`` must then be empty.  ``hazards[:, k - 1, a]`` holds level ``a`` of node
        ``k``, the level axis is the largest level count over the nodes, and the entries past a
        node's own count stay zero.  The fit design and the fit rows are the ones of every other
        mode, so the learners fitted are the same; only the prediction points move.

    Returns
    -------
    InitialHazards
        The hazards and the cells that held no event.  Under ``"pooled"`` a cause with no event
        lists every node, and a node without an event of a cause is a row of the pool.
    """
    at_risk, events = event_indicators(data)
    n_causes = events.shape[2]
    if hazard_pooling == "pooled":
        return _fit_pooled_hazards(
            data,
            levels,
            at_risk,
            events,
            learner=learner,
            folds=folds,
            n_jobs=n_jobs,
            cause_order=cause_order,
        )
    if current_levels and (levels or slots or hazard_pooling == "pooled"):
        raise ValueError(
            "current_levels=True predicts its own levels, without level plans, slots or pooling"
        )
    n_levels = max(len(codes) for codes in data.treatment_levels) if current_levels else len(levels)
    hazards = np.zeros((data.n, data.n_times, n_levels, n_causes))
    slot_hazards = {
        entry.label: np.zeros((data.n, data.n_times, entry.n_slots, n_causes)) for entry in slots
    }
    # The hazards at each unit's observed treatment, which the nuisance report scores: on a
    # continuous or mixed baseline node there are no levels, and on a multi-node design the
    # level axis holds path plans, which a unit's observed path need not follow.
    observes = bool(slots) or is_multinode(data)
    observed = np.zeros((data.n, data.n_times, n_causes)) if observes else None
    no_events: list[tuple[int, int]] = []
    diagnostics: list[tuple[object, ...]] = []
    for time in range(1, data.n_times + 1):
        # One read-only observed design for the fit, and each level's design by row from it
        # (PlanRows), not one full design per level (X163-F9).
        design = data.history_design(time, include_current=True)
        design.flags.writeable = False
        predict: dict[str, Design] = dict(
            data.plan_designs(
                time, {plan.label: plan.values for plan in levels}, design, include_current=True
            )
        )
        # Not ``keys``: the slot loop below binds that name for each slot entry.
        level_keys = tuple(plan.label for plan in levels)
        if current_levels:
            predict.update(_current_level_designs(data, time, design))
            level_keys = tuple(
                current_level_label(code) for code in range(len(data.treatment_levels[time - 1]))
            )
        slot_keys = _slot_predictions(data, time, slots, design, predict)
        earlier = np.zeros(data.n, dtype=bool)
        taken = np.zeros((data.n, len(level_keys)))
        observed_taken = np.zeros(data.n)
        slot_taken = {label: np.zeros((data.n, len(keys))) for label, keys in slot_keys.items()}
        # Filed by cause index, so the nuisance report reads cause order whatever the fit
        # order.
        node_diagnostics: dict[int, tuple[object, ...]] = {}
        for cause in range(n_causes) if cause_order is None else cause_order:
            rows = at_risk[:, time - 1] & ~earlier
            if fit_rows is not None:
                rows = rows & fit_rows
            target = events[:, time - 1, cause]
            if not np.any(target[rows] * data.weights[rows] > 0):
                no_events.append((time, cause))
                node_diagnostics[cause] = ()
                rho = np.zeros((data.n, len(level_keys)))
                predictions = None
            else:
                log = width_log()
                if log is not None and folds.is_single and fit_rows is None:
                    log.hazard(
                        (data.cause_labels or (None,))[cause],
                        time,
                        learner=learner,
                        columns=design.shape[1],
                        rows=rows,
                        target=target,
                    )
                constant: list[int] = []
                with kept_as(
                    nuisance="hazard",
                    role="outcome_learner",
                    node=time,
                    cause=(data.cause_labels or (None,))[cause],
                ):
                    predictions, fold_diagnostics = cross_fit_predictions(
                        learner,
                        design,
                        target,
                        data.weights,
                        folds,
                        task="classification",
                        predict_designs=predict,
                        fit_mask=rows,
                        groups=data.cluster,
                        units=np.arange(data.n, dtype=np.int64),
                        clip=(0.0, 1.0),
                        n_jobs=n_jobs,
                        constant_folds=constant,
                    )
                node_diagnostics[cause] = tuple(fold_diagnostics)
                rho = (
                    np.column_stack([predictions[key] for key in level_keys])
                    if level_keys
                    else np.zeros((data.n, 0))
                )
            node_hazards = rho * (1.0 - taken)
            hazards[:, time - 1, : len(level_keys), cause] = node_hazards
            taken = taken + node_hazards
            for label, keys in slot_keys.items():
                slot_rho = (
                    np.zeros((data.n, len(keys)))
                    if predictions is None
                    else np.column_stack([predictions[key] for key in keys])
                )
                slot_hazards[label][:, time - 1, :, cause] = slot_rho * (1.0 - slot_taken[label])
                slot_taken[label] = slot_taken[label] + slot_hazards[label][:, time - 1, :, cause]
            if slots:
                # Slot 0 of every policy is the observed treatment.
                assert observed is not None
                observed[:, time - 1, cause] = slot_hazards[slots[0].label][:, time - 1, 0, cause]
            elif observed is not None:
                observed_rho = (
                    np.zeros(data.n) if predictions is None else predictions[_OBSERVED_SLOT]
                )
                observed[:, time - 1, cause] = observed_rho * (1.0 - observed_taken)
                observed_taken = observed_taken + observed[:, time - 1, cause]
            earlier = earlier | (target > 0)
        diagnostics.extend(node_diagnostics[cause] for cause in range(n_causes))
    return InitialHazards(
        hazards, tuple(sorted(no_events)), tuple(diagnostics), slot_hazards, observed
    )


def plan_hazards(
    data: LongitudinalData,
    *,
    learner: Learner,
    folds: Folds,
    counter: Any,
    hazard_pooling: str = "node",
    cause_order: Sequence[int] | None = None,
    fit_rows: BoolArray | None = None,
) -> Any:
    """The fits :func:`fit_hazards` makes, counted without fitting.

    One cross-fitted classification per node and cause with an event on its rows, each
    training fold whose positive-weight rows hold one value fitting nothing; under
    ``"pooled"`` one per cause with an event at some node.  The rows do not depend on the
    plans or the slots, which only add predictions.

    Parameters
    ----------
    data : LongitudinalData
        The prepared survival panel.
    learner : Learner
        The resolved hazard learner.
    folds : Folds
        The outer split, or the single fold with ``fit_rows``.
    counter : FitCounter
        Counts each fit.
    hazard_pooling : {"node", "pooled"}
        As :func:`fit_hazards`.
    cause_order : sequence of int or None
        As :func:`fit_hazards`.
    fit_rows : ndarray of bool or None
        As :func:`fit_hazards`.

    Returns
    -------
    Count
        The fits.
    """
    from .._planned_fits import Count

    at_risk, events = event_indicators(data)
    n_causes = events.shape[2]
    order = range(n_causes) if cause_order is None else cause_order
    weights = np.asarray(data.weights, dtype=float)
    out = Count()
    if hazard_pooling == "pooled":
        n_times = data.n_times
        stacked = Folds(np.tile(folds.assignment, n_times), folds.n_folds)
        stacked_earlier = np.zeros((data.n, n_times), dtype=bool)
        for cause in order:
            cells = at_risk & ~stacked_earlier
            target = events[:, :, cause]
            if np.any((target * weights[:, None])[cells] > 0):
                out.add(
                    counter.cross(
                        learner,
                        target.T.reshape(-1),
                        stacked,
                        task="classification",
                        fit_mask=cells.T.reshape(-1),
                        stack=n_times,
                    )
                )
            stacked_earlier = stacked_earlier | (target > 0)
        return out
    for time in range(1, data.n_times + 1):
        earlier = np.zeros(data.n, dtype=bool)
        for cause in order:
            rows = at_risk[:, time - 1] & ~earlier
            if fit_rows is not None:
                rows = rows & fit_rows
            target = events[:, time - 1, cause]
            if np.any(target[rows] * weights[rows] > 0):
                out.add(
                    counter.cross(
                        learner,
                        target,
                        folds,
                        task="classification",
                        fit_mask=rows,
                        constant_skip=True,
                    )
                )
            earlier = earlier | (target > 0)
    return out


#: The prediction key of the observed treatment's design, shared by every policy's slot 0.
_OBSERVED_SLOT = "\x00hazard-observed"


def current_level_label(code: int) -> str:
    """The internal prediction key of level ``code`` of the current node (X70 part (b2))."""
    return f"\x00hazard-current-{code}"


def _current_level_designs(
    data: LongitudinalData, time: int, design: FloatArray
) -> dict[str, FloatArray | PlanRows]:
    """Node ``time``'s design at each of its levels, the earlier treatments as observed.

    The treatment matrix is the observed one with column ``time - 1`` set to the level's code;
    a missing earlier entry fills with code 0 in :meth:`LongitudinalData.history_design`, on a
    row that no fit or score reads.  Each is built by row from ``design``, the node's
    observed design (:class:`~cleverly.longitudinal.data.PlanRows`).
    """
    observed = np.asarray(data.treatment, dtype=float)
    assignments: dict[str, np.ndarray] = {}
    for code in range(len(data.treatment_levels[time - 1])):
        values = np.array(observed, copy=True)
        values[:, time - 1] = float(code)
        assignments[current_level_label(code)] = values
    return data.plan_designs(time, assignments, design, include_current=True)


def _slot_predictions(
    data: LongitudinalData,
    time: int,
    slots: Sequence[MTPSlots],
    design: FloatArray,
    predict: dict[str, Design],
) -> dict[str, tuple[str, ...]]:
    """Add each policy slot's design at node ``time`` to ``predict``; the keys by policy.

    The observed slot reads the fit's own design, so its prediction is the out-of-fold fit
    at the observed treatment.  A multi-node design predicts it too, without slots, for the
    hazards at the observed treatment path.  A key never clashes with a level plan's label.
    """
    out: dict[str, tuple[str, ...]] = {}
    if slots or is_multinode(data):
        predict[_OBSERVED_SLOT] = design
    for entry in slots:
        keys = [_OBSERVED_SLOT]
        for slot in range(1, entry.n_slots):
            key = f"\x00hazard-slot-{entry.label}-{slot}"
            predict[key] = slot_design(data, time, entry, slot)
            keys.append(key)
        out[entry.label] = tuple(keys)
    return out


def _fit_pooled_hazards(
    data: LongitudinalData,
    levels: Sequence[Plan],
    at_risk: BoolArray,
    events: FloatArray,
    *,
    learner: Learner,
    folds: Folds,
    n_jobs: int,
    cause_order: Sequence[int] | None = None,
) -> InitialHazards:
    """One regression per cause over the eligible rows of every node."""
    n, n_times, n_causes = data.n, data.n_times, events.shape[2]
    nodes = tuple(range(1, n_times + 1))
    refuse_pooled_designs(data)
    stacked_folds = Folds(np.tile(folds.assignment, n_times), folds.n_folds)
    groups = None if data.cluster is None else np.tile(data.cluster, n_times)
    weights = np.tile(data.weights, n_times)
    designs = {plan.label: stacked_design(data, nodes, plan) for plan in levels}
    observed_key = "\0observed_hazard"
    designs[observed_key] = stacked_design(data, nodes)
    hazards = np.zeros((n, n_times, len(levels), n_causes))
    no_events: list[tuple[int, int]] = []
    by_cause: dict[int, tuple[object, ...]] = {}
    earlier = np.zeros((n, n_times), dtype=bool)
    taken = np.zeros((n, n_times, len(levels)))
    for cause in range(n_causes) if cause_order is None else cause_order:
        rows = at_risk & ~earlier
        target = events[:, :, cause]
        if not np.any((target * data.weights[:, None])[rows] > 0):
            no_events.extend((time, cause) for time in nodes)
            by_cause[cause] = ()
            rho = np.zeros((n, n_times, len(levels)))
        else:
            log = width_log()
            if log is not None and folds.is_single:
                log.hazard(
                    (data.cause_labels or (None,))[cause],
                    None,
                    learner=learner,
                    columns=designs[observed_key].shape[1],
                    rows=rows,
                    target=target,
                )
            # Node-major stacking, as stacked_design orders its blocks.
            with kept_as(
                nuisance="hazard",
                role="outcome_learner",
                cause=(data.cause_labels or (None,))[cause],
            ):
                predictions, fold_diagnostics = cross_fit_predictions(
                    learner,
                    designs[observed_key],
                    target.T.reshape(-1),
                    weights,
                    stacked_folds,
                    task="classification",
                    predict_designs=designs,
                    fit_mask=rows.T.reshape(-1),
                    groups=groups,
                    units=np.tile(np.arange(n, dtype=np.int64), n_times),
                    clip=(0.0, 1.0),
                    n_jobs=n_jobs,
                )
            by_cause[cause] = tuple(fold_diagnostics)
            rho = np.stack(
                [
                    np.asarray(predictions[plan.label], dtype=float).reshape(n_times, n).T
                    for plan in levels
                ],
                axis=2,
            )
        hazards[:, :, :, cause] = rho * (1.0 - taken)
        taken = taken + hazards[:, :, :, cause]
        earlier = earlier | (target > 0)
    # The nuisance report reads one entry per node and cause, node-major, as the per-node
    # path writes them. Each node of a cause repeats that cause's one pooled fit.
    diagnostics = tuple(by_cause[cause] for _ in nodes for cause in range(n_causes))
    return InitialHazards(hazards, tuple(sorted(no_events)), diagnostics)


def _given_floor(alpha: float | str) -> OutcomeFloor | None:
    """The fixed interval of a number, ``None`` under ``"auto"``, which reads the hazards."""
    return None if alpha == "auto" else OutcomeFloor.fixed(float(alpha))


def hazard_floors(
    alpha: float | str,
    inputs: HazardInputs,
    hazards: FloatArray,
    horizons: Sequence[int],
    *,
    drawn: FloatArray | None = None,
    levels: Sequence[BoolArray] = (),
) -> dict[int, OutcomeFloor]:
    """The interval of the walk of each horizon.

    A group is a set of person-visits whose risk is reported: the followers of each regimen,
    weighted by its probability of the observed treatment path, and the units at each
    observed baseline level that a regimen reads.  Each group runs up to the horizon, so a
    rare early risk sets its own floor (:func:`~cleverly.utils.bounds.resolve_hazard_floors`).

    Parameters
    ----------
    alpha : float or "auto"
        The ``alpha`` of the fit.
    inputs : HazardInputs
        The targeting inputs.  Their inverse probabilities are not read.
    hazards : FloatArray
        ``(n, T, L, J)`` the initial hazards at each slot, before any clip.
    horizons : sequence of int
        The reported horizons, counted from one.
    drawn : FloatArray or None
        ``(n, T)`` the probability with which a policy draws the observed path, on a walk of
        one policy (:meth:`~cleverly.longitudinal.regimen.Plan.drawn_probability`).
    levels : sequence of BoolArray
        ``(n,)`` masks of the levels of a discrete modifier, each of which splits each group.

    Returns
    -------
    dict
        One interval per horizon.
    """
    if drawn is not None:
        shares = [np.asarray(drawn, dtype=float)]
    elif inputs.observed_match is not None:
        shares = [
            np.einsum("nu,nku->nk", inputs.q[r], inputs.observed_match)
            for r in range(inputs.n_regimens)
        ]
    else:
        shares = [
            np.broadcast_to(row[:, None], inputs.at_risk.shape) for row in inputs.q_observed()
        ]
    if inputs.prefix is None and inputs.cells is None:
        read = np.any([share > 0.0 for share in shares], axis=0)
        shares += [read * (inputs.observed == level)[:, None] for level in range(inputs.n_levels)]
    visits = np.where(inputs.at_risk, inputs.weights[:, None], 0.0)
    groups = [visits * share for share in shares]
    groups += [group * level[:, None] for group in groups for level in levels]
    floors = resolve_hazard_floors(
        alpha,
        inputs.events,
        inputs.at_observed(np.asarray(hazards, dtype=float)),
        groups,
        horizons,
    )
    return dict(zip(horizons, floors, strict=True))


def walk_floor(
    floors: Mapping[int, OutcomeFloor], inputs: HazardInputs, hazards: FloatArray
) -> OutcomeFloor:
    """The interval of one walk over every horizon: the widest over the horizons.

    Parameters
    ----------
    floors : mapping of int to OutcomeFloor
        The interval of each horizon, from :func:`hazard_floors`.
    inputs : HazardInputs
        The targeting inputs.
    hazards : FloatArray
        ``(n, T, L, J)`` the initial hazards, before any clip.

    Returns
    -------
    OutcomeFloor
        The interval, with the share of the person-visits at risk that it moves.
    """
    widest = combined_floor(list(floors.values()), [1] * len(floors))
    visits = inputs.at_risk & (inputs.weights > 0.0)[:, None]
    visits = visits & (np.arange(inputs.n_times) < max(floors))[None, :]
    at = inputs.at_observed(np.asarray(hazards, dtype=float))[visits]
    outside = ((at < widest.lower) | (at > widest.upper)).any(axis=-1)
    return replace(widest, moved=float(np.mean(outside)) if outside.size else 0.0)


def hazard_inputs(
    data: LongitudinalData,
    plans: Sequence[Plan],
    cumulative: Sequence[FloatArray],
    *,
    alpha: float | str,
    node_bounds: HazardBounds | None = None,
) -> HazardInputs:
    """Assemble the targeting inputs from the panel, the plans and the bounded mechanism.

    At a bounded node an empty cell is held at zero only under a lower bound of zero, and
    no full cell is held (finding M3 of the bounded-hazard design).  Every other such cell
    is an ordinary cell that the bound excludes.
    On a design with a treatment at several nodes the slots are rebuilt without the path cap
    (H17): the fit checks it on the same panel and plans before any learner, with its
    ``max_memory_bytes=``, and a caller outside a fit checks it with :func:`path_slots`.

    Parameters
    ----------
    data : LongitudinalData
        A survival panel of a held design.
    plans : sequence of Plan
        The regimens' plans, in report order.
    cumulative : sequence of FloatArray
        One ``(n, T)`` bounded cumulative :math:`g(a \\mid W) G_k(a, W)` per level.
    alpha : float or "auto"
        The probability bound.
    node_bounds : HazardBounds or None
        The bounded nodes.

    Returns
    -------
    HazardInputs
        The targeting inputs.
    """
    at_risk, events = event_indicators(data)
    # Each level's reciprocal is written into its slice, with no per-level temporary.
    inverse = np.empty((data.n, data.n_times, len(cumulative)))
    for level, column in enumerate(cumulative):
        np.divide(1.0, np.asarray(column, dtype=float), out=inverse[:, :, level])
    weights = np.asarray(data.weights, dtype=float)
    if is_multinode(data):
        return _path_inputs(
            data, plans, inverse, at_risk, events, alpha=alpha, node_bounds=node_bounds
        )
    observed = np.asarray(np.nan_to_num(data.treatment[:, 0], nan=0.0), dtype=np.int64)
    empty, full, excluded = _held_cells(
        at_risk, events, weights, observed, inverse.shape[2], node_bounds
    )
    return HazardInputs(
        at_risk=at_risk,
        events=events,
        observed=observed,
        inverse=inverse,
        q=regimen_weights(data, plans),
        weights=weights,
        floor=_given_floor(alpha),
        empty=empty,
        full=full,
        node_bounds=node_bounds,
        excluded=excluded,
    )


def _path_inputs(
    data: LongitudinalData,
    plans: Sequence[Plan],
    inverse: FloatArray,
    at_risk: BoolArray,
    events: FloatArray,
    *,
    alpha: float | str,
    node_bounds: HazardBounds | None,
) -> HazardInputs:
    """The targeting inputs of a design with a treatment at several nodes (X70 part (a)).

    A held cell is (node, prefix value, cause): its followers are the rows at risk at the
    node, of positive weight, whose observed prefix is that value, and its hold applies to
    every slot copy with that prefix (plan 2.4.5).
    """
    slots = path_slots(data, plans, capped=False)
    if inverse.shape[2] != slots.n_slots:  # pragma: no cover - caller contract
        raise AssertionError("one cumulative mechanism per path slot is expected")
    weights = np.asarray(data.weights, dtype=float)
    empty, full, excluded = _held_cells(
        at_risk, events, weights, slots.observed_cells, slots.n_cells, node_bounds
    )
    scored = at_risk & slots.observed_match.any(axis=2)
    return HazardInputs(
        at_risk=scored,
        events=np.where(scored[:, :, None], events, 0.0),
        observed=np.asarray(np.argmax(slots.observed_match[:, 0, :], axis=1), dtype=np.int64),
        inverse=inverse,
        q=slots.q,
        _paths=tuple(p.values for p in slots.plans),
        weights=weights,
        floor=_given_floor(alpha),
        empty=empty,
        full=full,
        node_bounds=node_bounds,
        excluded=excluded,
        cells=slots.cells,
        prefix=slots.prefix,
        observed_match=slots.observed_match,
        observed_cells=np.where(at_risk, slots.observed_cells, -1),
    )


@dataclass(frozen=True)
class MTPSlots:
    """The slots of a modified treatment policy at a continuous or mixed baseline node.

    Slot 0 is each unit's observed treatment and slot ``b`` the treatment branch ``b`` of
    the policy assigns it, all of the unit's own values.  Every unit has its own values, so
    the hazards are predicted at each slot for each unit.

    Parameters
    ----------
    label : str
        The regimen's label.
    kind : {"continuous", "mixed"}
        The kind of the baseline node.
    values : tuple of FloatArray
        One entry per slot: the ``(n,)`` dose at a continuous node, the ``(n, d)`` component
        values at a mixed one.
    probabilities : FloatArray
        ``(n, B)`` the probability of each branch, the plug-in's mixture weights.
    keys : IntArray
        ``(n, 1 + B)`` the held-cell key of each slot: zero at a continuous node, whose
        cell is (node, cause), and the code of the slot's categorical component values at a
        mixed node, whose cell is (node, categorical values, cause).
    n_keys : int
        The number of keys.
    """

    label: str
    kind: str
    values: tuple[FloatArray, ...]
    probabilities: FloatArray
    keys: IntArray
    n_keys: int

    @property
    def n_slots(self) -> int:
        """The slots: the observed treatment and one per branch."""
        return len(self.values)


def mtp_slots(data: LongitudinalData, plan: Plan) -> MTPSlots | None:
    """The slots of ``plan``'s modified treatment policy at a continuous or mixed node.

    At a categorical node every slot value is a treatment level, so the walk keeps the
    level state and reads the policy's level map through its carry weights; this returns
    ``None`` there, and on a plan with no policy at the baseline decision.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel of a held design.
    plan : Plan
        A resolved plan.

    Returns
    -------
    MTPSlots or None
        The slots, built from the plan's branch targets (``Plan.carry_targets(1)``).
    """
    kind = data.node_kind(1)
    if kind == "categorical" or not plan.is_mtp_node(1):
        return None
    targets = plan.carry_targets(1)
    assert targets is not None
    observed = np.nan_to_num(np.asarray(data.node_values(1), dtype=float), nan=0.0)
    if kind == "continuous":
        values: tuple[FloatArray, ...] = (
            observed[:, 0],
            *(np.asarray(dose, dtype=float).reshape(-1) for dose in targets),
        )
        keys = np.zeros((data.n, len(values)), dtype=np.int64)
        n_keys = 1
    else:
        values = (observed, *(np.asarray(block, dtype=float) for block in targets))
        # The categorical components of each slot, which key its held cell.
        labelled = [index for index, levels in enumerate(data.component_levels[0]) if levels]
        if labelled:
            stacked = np.stack([block[:, labelled] for block in values], axis=1)  # (n, U, c)
            codes, inverse = np.unique(
                stacked.reshape(-1, len(labelled)), axis=0, return_inverse=True
            )
            keys = np.asarray(inverse, dtype=np.int64).reshape(data.n, len(values))
            n_keys = int(codes.shape[0])
        else:
            # A vector of doses alone: its cell is (node, cause), as at a continuous node.
            keys = np.zeros((data.n, len(values)), dtype=np.int64)
            n_keys = 1
    probabilities = np.asarray(plan.policy_at(1), dtype=float)
    return MTPSlots(plan.label, kind, values, probabilities, keys, n_keys)


def slot_design(data: LongitudinalData, time: int, slots: MTPSlots, slot: int) -> FloatArray:
    """The hazard design of node ``time`` at slot ``slot`` of a modified treatment policy.

    At a continuous node it is :meth:`~LongitudinalData.history_design` at the slot's dose.
    At a mixed node :meth:`~LongitudinalData.history_design` ignores an assignment and
    reads the observed components, so the node-1 component block of the observed design is
    replaced by :meth:`~LongitudinalData.component_design` at the slot's values.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel of a held design.
    time : int
        The node, counted from one.
    slots : MTPSlots
        The policy's slots.
    slot : int
        The slot, zero for the observed treatment.

    Returns
    -------
    FloatArray
        The design, one row per unit.
    """
    values = slots.values[slot]
    if slots.kind == "continuous":
        assigned = np.repeat(values[:, None], data.n_times, axis=1)
        return data.history_design(time, treatment=assigned, include_current=True)
    observed = data.history_design(time, include_current=True)
    block = data.component_design(1)
    width = block.shape[1]
    # On a held design the node-1 block is the last one: every later node is held.
    if not np.array_equal(observed[:, -width:], block):  # pragma: no cover - layout guard
        raise AssertionError("the node-1 component block is not the last block of the design")
    return np.hstack([observed[:, :-width], data.component_design(1, values=values)])


def mtp_inputs(
    data: LongitudinalData,
    plan: Plan,
    slots: MTPSlots | None,
    cumulative: FloatArray,
    level_cumulative: Sequence[FloatArray],
    *,
    alpha: float | str,
    node_bounds: HazardBounds | None = None,
) -> HazardInputs:
    r"""The weighted targeting inputs of one modified treatment policy regimen.

    The loss weight of node :math:`k` is
    :math:`\omega_k = w \cdot` ``plan.cumulative_numerator(data)[:, k]`` /
    ``cumulative[:, k]``, the convention of the iterated-mean fit of the same plan: at a
    categorical node the numerator is :math:`g^d(A \mid W)` and the bounded cumulative holds
    :math:`g(A \mid W) G_k`, and at a continuous or mixed node the numerator is the ratio
    :math:`r` and the treatment factor of the cumulative is one.

    At a categorical node the slots are the treatment levels and the cells are the shipped
    level cells.  At a continuous node every slot of a unit shares the (node, cause) cell, and
    at a mixed node the (node, categorical values, cause) cell of its categorical values.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel of a held design.
    plan : Plan
        The policy's plan, with its ratio numerator attached.
    slots : MTPSlots or None
        The slots at a continuous or mixed node, ``None`` at a categorical one.
    cumulative : FloatArray
        ``(n, T)`` the bounded cumulative mechanism of the plan, evaluated at the plan
        alone.
    level_cumulative : sequence of FloatArray
        One ``(n, T)`` bounded :math:`g G_k` per level at a categorical node, empty
        elsewhere.  Only the cells are read from it.
    alpha : float or "auto"
        The probability bound.
    node_bounds : HazardBounds or None
        The bounded nodes.

    Returns
    -------
    HazardInputs
        The inputs of the policy's own walk.
    """
    numerator = plan.cumulative_numerator(data)
    assert numerator is not None
    denominator = np.asarray(cumulative, dtype=float)
    ratio = np.divide(
        numerator, denominator, out=np.zeros(denominator.shape), where=denominator > 0.0
    )
    weights = np.asarray(data.weights, dtype=float)
    loss_weight = weights[:, None] * ratio
    at_risk, events = event_indicators(data)
    if slots is None:
        # The slots are the levels: the observed level keys each unit's cell, and the
        # policy's carry over the levels is ``q``.
        n_slots = len(level_cumulative)
        observed = np.asarray(
            np.nan_to_num(np.asarray(data.node_values(1), dtype=float)[:, 0], nan=0.0),
            dtype=np.int64,
        )
        cell_keys, n_cells, cells = observed, n_slots, None
        q = regimen_weights(data, [plan])
    else:
        n_slots = slots.n_slots
        observed = np.zeros(data.n, dtype=np.int64)
        cell_keys, n_cells, cells = slots.keys[:, 0], slots.n_keys, slots.keys
        q = np.concatenate([np.zeros((data.n, 1)), slots.probabilities], axis=1)[None]
    empty, full, excluded = _held_cells(at_risk, events, weights, cell_keys, n_cells, node_bounds)
    return HazardInputs(
        at_risk=at_risk,
        events=events,
        observed=observed,
        inverse=np.repeat(ratio[:, :, None], n_slots, axis=2),
        q=q,
        weights=weights,
        floor=_given_floor(alpha),
        empty=empty,
        full=full,
        node_bounds=node_bounds,
        excluded=excluded,
        loss_weight=loss_weight,
        cells=cells,
    )


# ------------------------------------------------------- several treatment nodes (X70 (a))


def is_multinode(data: LongitudinalData) -> bool:
    """Whether ``data`` has a treatment decision at more than one node.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.

    Returns
    -------
    bool
        ``True`` when the hazard fit builds its slots from treatment paths (X70 part (a)).
    """
    return not data.treatment_held and data.n_decisions > 1


#: The traced peak of a multi-node hazard fit at ``iterate="best"`` is modelled as
#: ``(PATH_SLOT_BYTES + PATH_STATE_BYTES * J) * nTU + PATH_DESIGN_BYTES * nUp`` (plan 2.4.3):
#: the walk state, its candidate and temporaries, the best iterate and the retained initial
#: hazards hold ``(n, T, U, J)`` arrays, and the survival curve, weights and copy structure hold
#: ``(n, T, U)`` arrays that do not grow with the causes.  Calibrated with ``tracemalloc`` over
#: eight whole one-step fits of a known policy with full support at every node (logistic
#: learners, one fold): least squares on ``(nTU, nTUJ)`` gave 145 and 132 bytes, raised to 165
#: and 150.  Re-measured after each horizon's state was released (X106 J2c) in both targeting
#: modes, and at ten folds with both ``iterate`` values, recorded in
#: ``tests/unit/test_hazard_multinode.py`` as ``PEAKS``: with the design floor the prediction
#: exceeds every measured peak by 18 to 53 per cent (18 to 31 per cent except the 44-column
#: fixture, where the floor adds); the bytes per value did not grow with ``T`` or ``U`` across
#: the fixtures (``U`` up to 128), and ten folds peaked no higher than one.
PATH_SLOT_BYTES = 165.0

#: Bytes per value of an ``(n, T, U, J)`` array in the traced peak; see :data:`PATH_SLOT_BYTES`.
PATH_STATE_BYTES = 150.0

#: The traced peak in bytes per value of the ``(n, U, p)`` slot prediction designs.  A fixture
#: with 44 design columns peaked no higher than one with 5, so the designs are held one node at
#: a time; one float per value is kept as the floor.
PATH_DESIGN_BYTES = 8.0

#: The added bytes per ``(n, T, U)`` value of a fit with ``ratio_trim=``.  Its walks hold the
#: trimmed weight, the implied cumulative, its bound (three float arrays), the moved cells (one
#: bool array) and the regimen's summed weight in the score (one float array) of
#: :class:`~cleverly.longitudinal.ratio_trim.TrimmedWeights`.  A binding trim targets each
#: regimen by its own walk over its own slots, so these arrays hold one regimen's planes, at
#: most ``U`` slots.  Counted from the array sizes, not calibrated.
PATH_TRIM_BYTES = 33.0

#: The added bytes per ``(n, T, U, J)`` value of a fit with ``ratio_trim=``: each regimen's
#: walk starts from its own copy of its slots' initial hazards.  Counted, not calibrated.
PATH_TRIM_STATE_BYTES = 8.0

#: The traced-peak limit of a multi-node hazard fit, 2 GiB, above which H17 refuses a fit
#: whose regimens draw from a known policy.
PATH_PEAK_LIMIT = 2.0 * 1024.0**3


def path_peak(
    n: int, n_times: int, n_paths: int, n_causes: int, n_columns: int, *, trimmed: bool = False
) -> float:
    """The predicted traced peak, in bytes, of a multi-node hazard fit (plan 2.4.3).

    Parameters
    ----------
    n : int
        Units.
    n_times : int
        Nodes.
    n_paths : int
        Slots: the treatment paths of every regimen.
    n_causes : int
        Causes.
    n_columns : int
        Columns of the widest node's hazard design.
    trimmed : bool, default False
        Whether the fit has ``ratio_trim=``.

    Returns
    -------
    float
        :data:`PATH_SLOT_BYTES` times :math:`nTU`, plus :data:`PATH_STATE_BYTES` times
        :math:`nTUJ`, plus :data:`PATH_DESIGN_BYTES` times :math:`nUp`; with ``trimmed``,
        plus :data:`PATH_TRIM_BYTES` times :math:`nTU` and :data:`PATH_TRIM_STATE_BYTES`
        times :math:`nTUJ`.
    """
    slots = float(n) * n_times * n_paths
    design = float(n) * n_paths * n_columns
    per_slot = PATH_SLOT_BYTES + PATH_STATE_BYTES * n_causes
    if trimmed:
        per_slot += PATH_TRIM_BYTES + PATH_TRIM_STATE_BYTES * n_causes
    return per_slot * slots + PATH_DESIGN_BYTES * design


def hazard_path_cap_refusal(
    label: str,
    nodes: int,
    paths: int,
    *,
    n: int,
    n_times: int,
    n_slots: int,
    n_causes: int,
    n_columns: int,
    peak: float,
    max_memory_bytes: int | None = None,
) -> Refusal:
    """The refusal of a multi-node hazard fit whose enumerated paths exceed the cap (H17).

    Parameters
    ----------
    label : str
        The policy regimen whose paths pushed the fit over the cap.
    nodes : int
        The nodes at which that regimen draws from a known policy.
    paths : int
        That regimen's treatment paths with positive probability.
    n : int
        Units.
    n_times : int
        Nodes.
    n_slots : int
        The paths of every regimen of the fit.
    n_causes : int
        Causes.
    n_columns : int
        Columns of the widest node's hazard design.
    peak : float
        The predicted traced peak in bytes, :func:`path_peak`.
    max_memory_bytes : int or None
        The fit's ``max_memory_bytes=``, or ``None`` for :data:`PATH_PEAK_LIMIT`.

    Returns
    -------
    Refusal
        An ``api_redirection``.
    """
    at = "1 node" if nodes == 1 else f"{nodes} nodes"
    limit = (
        f"the limit of {PATH_PEAK_LIMIT / 1024.0**3:.0f} GiB"
        if max_memory_bytes is None
        else f"max_memory_bytes={max_memory_bytes} ({max_memory_bytes / 1024.0**3:.1f} GiB)"
    )
    return Refusal(
        RefusalReason.API_REDIRECTION,
        f"regimen {label!r} draws its treatment from a known policy at {at}, which "
        f"gives {paths} treatment paths with positive probability. The hazard fit holds the "
        f"hazards of every path for every unit and cause, and {n} units, {n_times} nodes, "
        f"{n_slots} paths, {n_causes} causes and {n_columns} design columns give a predicted "
        f"traced peak of {peak / 1024.0**3:.1f} GiB, above {limit}.",
        "Use survival_model='iterated_mean', which needs no path enumeration, or pass "
        "max_memory_bytes= a limit the machine can hold (an argument of LTMLE, and a keyword "
        "of estimate() or a field of Runtime on a study).",
    )


def path_label(regimen: int, path: int) -> str:
    """The internal label of slot ``path`` of regimen ``regimen`` on a multi-node design."""
    return f"\x00hazard-path-{regimen}-{path}"


@dataclass(frozen=True)
class PathSlots:
    r"""The slots of a hazard fit with a treatment decision at several nodes (X70 part (a)).

    Every slot is a full treatment path for every unit, built from its regimen on every row,
    including the rows that left the study, because the plug-in
    :math:`\sum_u q_r(u \mid W) F_j(t \mid u, W)` reads every unit's counterfactual paths.
    Each regimen owns its slots: a path that two regimens share is two slots, each with its
    own regimen's mass.  One hazard :math:`\lambda(k \mid \bar a_k, W)` appears in every
    slot whose prefix through :math:`k` is :math:`\bar a_k`; ``prefix`` names those copies.

    Parameters
    ----------
    plans : tuple of Plan
        One internal static plan per slot, whose ``values`` are the slot's ``(n, T)`` codes.
        The mechanism and the hazards are evaluated at it.
    q : FloatArray
        ``(R, n, U)`` the probability :math:`q_r(u \mid W)` of each slot under each regimen,
        zero at a slot another regimen owns.
    owner : IntArray
        ``(U,)`` the regimen that owns each slot.
    prefix : IntArray
        ``(n, T, U)`` the flat index ``(i * T + k) * U + s`` of the first slot ``s`` whose
        prefix through node ``k + 1`` equals this slot's, for unit ``i``.
    observed_match : BoolArray
        ``(n, T, U)`` whether the unit is at risk at the node and its observed treatment
        prefix through the node equals the slot's.
    cells : IntArray
        ``(n, T, U)`` the held-cell key of each slot: its prefix value at the node.
    observed_cells : IntArray
        ``(n, T)`` the held-cell key of each unit's observed prefix at the node.
    n_cells : int
        The number of keys at the node with the most.
    draws : tuple of int
        Per regimen, the nodes at which it draws from a known policy.
    """

    plans: tuple[Plan, ...]
    q: FloatArray
    owner: IntArray
    prefix: IntArray
    observed_match: BoolArray
    cells: IntArray
    observed_cells: IntArray
    n_cells: int
    draws: tuple[int, ...]

    @property
    def n_slots(self) -> int:
        """The slots: the treatment paths of every regimen."""
        return len(self.plans)


def _codes_of(data: LongitudinalData, time: int, column: object, label: str) -> FloatArray:
    """``(n,)`` dense codes of node ``time`` for the labels ``column``, on every row."""
    raw = np.asarray(column, dtype=object)
    if raw.ndim == 0:
        raw = np.full(data.n, column, dtype=object)
    codes = np.full(data.n, -1.0)
    for code, level in enumerate(data.treatment_levels[time - 1]):
        codes[np.asarray(raw == level, dtype=bool) & (codes < 0)] = float(code)
    if np.any(codes < 0):
        value = raw[np.flatnonzero(codes < 0)[0]]
        raise DataError(
            f"regimen {label!r} assigns {value!r} at time {time}; treatment column "
            f"{data.decision_name(time)!r} has levels {list(data.treatment_levels[time - 1])!r}. "
            "survival_model='hazard' reads every unit's counterfactual path, so a rule must "
            "return a level on every row"
        )
    return codes


def _hazard_columns(data: LongitudinalData) -> int:
    """Columns of the last node's hazard design, the widest on a design without later covariates."""
    return data.history_width(data.n_times, include_current=True)


def path_slots(
    data: LongitudinalData,
    plans: Sequence[Plan],
    max_memory_bytes: int | None = None,
    *,
    capped: bool = True,
    trimmed: bool = False,
) -> PathSlots:
    """The slots of every regimen on a design with a treatment decision at several nodes.

    A static arm broadcasts its labels and a known rule is evaluated on ``[W]`` for every
    row (the design has no covariate after baseline).  A known policy contributes every
    path with positive probability for some unit, enumerated node by node, with the density
    evaluated at each counterfactual prefix on every row
    (:func:`~cleverly.longitudinal.regimen.counterfactual_policy_density`) and each prefix of
    zero mass for every unit pruned.  ``Plan.values`` is never read: it holds code zero off the
    risk set and the collapsed arms of a one-hot policy.  A known odds tilt is read only at
    the first node, where its attached density holds every row.  The cap (H17) is checked
    as the paths grow, before any learner.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel of a multi-node design with categorical treatment nodes.
    plans : sequence of Plan
        The regimens' plans, in report order.
    max_memory_bytes : int or None
        The limit of the predicted traced peak, or ``None`` for :data:`PATH_PEAK_LIMIT`.
    capped : bool
        Whether to check the cap.  The targeting and its replays rebuild the slots of a fit
        whose cap was checked before its learners, on the same panel and plans, and pass
        ``False``, so a fit admitted under a ``max_memory_bytes=`` above the fixed limit
        replays under it.
    trimmed : bool, default False
        Whether the fit has ``ratio_trim=``, whose walks hold the trimmed arrays the
        predicted peak counts (:func:`path_peak`).

    Returns
    -------
    PathSlots
        The slots, their masses and their prefix classes.

    Raises
    ------
    CapabilityError
        When the predicted traced peak exceeds the limit (H17).
    """
    if not capped:
        limit = float("inf")
    elif max_memory_bytes is None:
        limit = PATH_PEAK_LIMIT
    else:
        limit = float(max_memory_bytes)
    paths, masses, owners, draws = _enumerate_paths(
        data, plans, limit=limit, max_memory_bytes=max_memory_bytes, trimmed=trimmed
    )
    return _path_structure(data, len(plans), paths, masses, owners, draws)


def _enumerate_paths(
    data: LongitudinalData,
    plans: Sequence[Plan],
    *,
    limit: float,
    max_memory_bytes: int | None,
    trimmed: bool = False,
) -> tuple[list[FloatArray], list[FloatArray], list[int], tuple[int, ...]]:
    """Every regimen's ``(n, T)`` treatment paths, their ``(n,)`` masses and owners.

    Each regimen's paths are built from the regimen on every row (:func:`path_slots`).  The
    cap (H17) applies when some regimen draws from a policy, and it reads the paths of every
    regimen whatever their order: during a policy's enumeration it counts the paths so far
    plus one for each regimen that never draws (a lower bound of the final count, so a
    refusal there is final and the enumeration stops early), and once all paths are built it
    is checked on the full count.  The fourth entry counts, per regimen, the nodes at which
    it draws from a known policy.
    """
    from .regimen import DynamicRegimen, Regimen, counterfactual_policy_density

    n, n_times = data.n, data.n_times
    n_causes = len(data.cause_labels) if data.cause_labels else 1
    n_columns = _hazard_columns(data)
    paths: list[FloatArray] = []
    masses: list[FloatArray] = []
    owners: list[int] = []
    draws: list[int] = []
    fixed = [not _draws_from_policy(plan.regimen, n_times) for plan in plans]

    def check(label: str, drawn: int, own: int, total: int) -> None:
        peak = path_peak(n, n_times, total, n_causes, n_columns, trimmed=trimmed)
        if peak > limit:
            raise CapabilityError.from_refusal(
                hazard_path_cap_refusal(
                    label,
                    drawn,
                    own,
                    n=n,
                    n_times=n_times,
                    n_slots=total,
                    n_causes=n_causes,
                    n_columns=n_columns,
                    peak=peak,
                    max_memory_bytes=max_memory_bytes,
                )
            )

    for r, plan in enumerate(plans):
        regimen = plan.regimen
        current: list[tuple[FloatArray, FloatArray]] = [(np.zeros((n, n_times)), np.ones(n))]
        drawn = 0
        for time in range(1, n_times + 1):
            node = regimen.at(time) if isinstance(regimen, Regimen) else regimen.plan[time - 1]
            density: FloatArray | None = None
            column: FloatArray | None = None
            if isinstance(regimen, DynamicRegimen) and regimen.is_policy(time):
                drawn += 1
            elif isinstance(regimen, DynamicRegimen) and regimen.is_tilt(time):
                # A tilt needs a declared mechanism, which refuse_multinode_design admits at
                # the first node only (H26); there its attached density holds every row.
                drawn += 1
                density = np.asarray(plan.policy_at(time), dtype=float)
            elif isinstance(regimen, DynamicRegimen) and regimen.is_rule(time):
                arms = regimen._evaluate(
                    node,  # type: ignore[arg-type]
                    data,
                    time,
                    np.ones(n, dtype=bool),
                )
                column = _codes_of(data, time, arms, plan.label)
            else:
                column = _codes_of(data, time, node, plan.label)
            grown: list[tuple[FloatArray, FloatArray]] = []
            for codes, mass in current:
                if column is not None:
                    codes = codes.copy()
                    codes[:, time - 1] = column
                    grown.append((codes, mass))
                    continue
                at = (
                    density
                    if density is not None
                    else counterfactual_policy_density(
                        regimen,  # type: ignore[arg-type]
                        data,
                        time,
                        codes,
                    )
                )
                for code in range(at.shape[1]):
                    branch = mass * at[:, code]
                    if not np.any(branch > 0.0):
                        continue
                    extended = codes.copy()
                    extended[:, time - 1] = float(code)
                    grown.append((extended, branch))
            current = grown
            if column is not None:
                # A static arm or a rule adds one path per regimen, as the held engine adds
                # one level per arm, and that engine fits any number of rows uncapped.  The
                # cap guards the growth that only a draw from a policy causes.
                continue
            pending = sum(fixed[r + 1 :])
            check(plan.label, drawn, len(current), len(paths) + len(current) + pending)
        for codes, mass in current:
            paths.append(codes)
            masses.append(mass)
            owners.append(r)
        draws.append(drawn)
    if not all(fixed):
        widest = max((r for r in range(len(plans)) if not fixed[r]), key=lambda r: owners.count(r))
        check(plans[widest].label, draws[widest], owners.count(widest), len(paths))
    return paths, masses, owners, tuple(draws)


def _draws_from_policy(regimen: object, n_times: int) -> bool:
    """Whether a regimen draws its treatment from a known policy or a tilt at some node."""
    from .regimen import DynamicRegimen

    return isinstance(regimen, DynamicRegimen) and any(
        regimen.is_policy(time) or regimen.is_tilt(time) for time in range(1, n_times + 1)
    )


def _path_structure(
    data: LongitudinalData,
    n_regimens: int,
    paths: Sequence[FloatArray],
    masses: Sequence[FloatArray],
    owners: Sequence[int],
    draws: tuple[int, ...],
) -> PathSlots:
    """The masses, prefix classes, observed matches and held-cell keys of the paths."""
    from .regimen import Regimen

    n, n_times = data.n, data.n_times
    n_slots = len(paths)
    q = np.zeros((n_regimens, n, n_slots))
    for u, (owner, mass) in enumerate(zip(owners, masses, strict=True)):
        q[owner, :, u] = mass
    stacked = np.stack(paths, axis=2)  # (n, T, U)
    observed = np.asarray(np.nan_to_num(data.treatment, nan=0.0), dtype=float)
    at_risk, _ = event_indicators(data)
    prefix = np.empty((n, n_times, n_slots), dtype=np.int64)
    match = np.empty((n, n_times, n_slots), dtype=bool)
    cells = np.empty((n, n_times, n_slots), dtype=np.int64)
    observed_cells = np.empty((n, n_times), dtype=np.int64)
    n_cells = 1
    rows = np.arange(n)
    # (n, 1 + U) dense id of each prefix value through the node: column 0 the observed
    # prefix, then the slots.  Ids are shared across units, so they key the held cells.
    previous = np.zeros((n, 1 + n_slots), dtype=np.int64)
    columns = np.concatenate([observed[:, None, :], np.moveaxis(stacked, 2, 1)], axis=1)
    for k in range(n_times):
        pairs = np.stack([previous.reshape(-1), columns[:, :, k].reshape(-1)], axis=1)
        _, inverse = np.unique(pairs, axis=0, return_inverse=True)
        keys = np.asarray(inverse, dtype=np.int64).reshape(n, 1 + n_slots)
        previous = keys
        observed_cells[:, k] = keys[:, 0]
        cells[:, k, :] = keys[:, 1:]
        n_cells = max(n_cells, int(keys.max()) + 1)
        # The first slot of each unit with each prefix value: np.unique returns the first
        # position in the unit-major order, which is the unit's smallest slot.
        own = np.stack([np.repeat(rows, n_slots), keys[:, 1:].reshape(-1)], axis=1)
        _, first_index, back = np.unique(own, axis=0, return_index=True, return_inverse=True)
        first = (np.asarray(first_index, dtype=np.int64) % n_slots)[np.asarray(back).reshape(-1)]
        prefix[:, k, :] = (rows[:, None] * n_times + k) * n_slots + first.reshape(n, n_slots)
        match[:, k, :] = (keys[:, 1:] == keys[:, :1]) & at_risk[:, k, None]
    slot_plans = []
    for u in range(n_slots):
        values_u = stacked[:, :, u]
        regimen_u = Regimen(
            path_label(owners[u], u),
            tuple(data.treatment_levels[k][0] for k in range(n_times)),
        )
        slot_plans.append(Plan(regimen_u, np.asarray(values_u, dtype=float)))
    return PathSlots(
        plans=tuple(slot_plans),
        q=q,
        owner=np.asarray(owners, dtype=np.int64),
        prefix=prefix,
        observed_match=match,
        cells=cells,
        observed_cells=observed_cells,
        n_cells=n_cells,
        draws=draws,
    )


def _held_cells(
    at_risk: BoolArray,
    events: FloatArray,
    weights: FloatArray,
    observed: IntArray,
    n_cells: int,
    node_bounds: HazardBounds | None,
) -> tuple[BoolArray, BoolArray, BoolArray | None]:
    """The ``(T, K, J)`` empty, ``(T, K)`` full and excluded cells over ``n_cells`` keys.

    A cell is the rows at risk of positive weight whose observed key is ``c``: the
    treatment level on a level state, and the key of the observed slot on a slot state.
    At a bounded node an empty cell is held at zero only under a lower bound of zero, and
    no full cell is held (finding M3 of the bounded-hazard design).  Every other such cell
    is an ordinary cell that the bound excludes.
    """
    # The followers of cell (node, key) are the rows at risk of positive weight at the node
    # whose observed key there is ``key``.  A key that depends on the node, the prefix value of
    # a design with several treatment nodes, is ``(n, T)``.  The cells are counted by key with
    # ``bincount`` over the ``(node, key)`` index of each follower, so nothing of size
    # ``n * T * K`` is built: on a path fit K is the number of distinct observed prefixes, which
    # grows with n and T (X106 J2g).  Counts of 0/1 values are exact, so the cells are the
    # same as from the dense indicator.
    n_times = at_risk.shape[1]
    keys = observed if observed.ndim == 2 else np.broadcast_to(observed[:, None], at_risk.shape)
    rows, nodes = np.nonzero(at_risk & (weights > 0.0)[:, None] & (keys >= 0) & (keys < n_cells))
    index = nodes * n_cells + keys[rows, nodes]
    size = n_times * n_cells
    present = (np.bincount(index, minlength=size) > 0).reshape(n_times, n_cells)
    happened = events[rows, nodes] > 0.0
    with_event = np.stack(
        [
            np.bincount(index, weights=happened[:, j], minlength=size).reshape(n_times, n_cells)
            for j in range(happened.shape[1])
        ],
        axis=-1,
    )
    without_event = np.bincount(index, weights=~happened.any(axis=-1), minlength=size).reshape(
        n_times, n_cells
    )
    empty = present[:, :, None] & (with_event == 0)
    full = present & (without_event == 0)
    excluded = None
    if node_bounds is not None and node_bounds.active:
        at = node_bounds.bounded[:, None, None]
        floor = (node_bounds.lower > 0.0)[:, None, :]
        held = empty & ~(at & floor)
        excluded = at & ((empty & floor) | (full[:, :, None] & ~held))
        empty = held
        full = full & ~node_bounds.bounded[:, None]
    return empty, full, excluded


# ------------------------------------------------------------------- the EIF algebra


def _per_survivor(value: FloatArray, survival: FloatArray) -> FloatArray:
    """``value / survival``, and zero where a held all-cause hazard of one left no survivor.

    Each numerator is zero where the survival is zero, so the ratio is zero there as well.
    """
    return _per_survivor_into(
        value, survival, np.zeros(np.broadcast_shapes(value.shape, survival.shape))
    )


def _per_survivor_into(value: FloatArray, survival: FloatArray, out: FloatArray) -> FloatArray:
    """:func:`_per_survivor` written into ``out``, which may be ``value`` itself."""
    alive = survival > 0.0
    np.divide(value, survival, out=out, where=alive)
    if out is value:
        np.copyto(out, 0.0, where=~alive)
    return np.asarray(out, dtype=float)


@dataclass(frozen=True)
class _Observed:
    """The state read at each unit's observed level."""

    incidence: FloatArray  # (n, T, J)
    survival: FloatArray  # (n, T)
    residual: FloatArray  # (n, T, J), zero off the risk set
    total: FloatArray  # (n, T)


def _observed(state: HazardState, inputs: HazardInputs) -> _Observed:
    hazards = inputs.at_observed(state.hazards)
    residual = np.where(inputs.at_risk[:, :, None], inputs.events - hazards, 0.0)
    return _Observed(
        incidence=inputs.at_observed(state.incidence),
        survival=inputs.at_observed(state.survival),
        residual=residual,
        total=residual.sum(axis=-1),
    )


def _score_terms(
    state: HazardState, inputs: HazardInputs, horizons: Sequence[int]
) -> tuple[FloatArray, FloatArray]:
    """``(R, J, H, n)`` score term of every unit, and ``(R, J, H)`` score scale."""
    terms, scale, _ = _score_parts(state, inputs, horizons)
    return terms, scale


def _terms_buffer(shape: tuple[int, ...], memory: tuple[int, ...]) -> FloatArray:
    """An empty ``(R, J, H, n)`` array whose axes lie in memory in the order ``memory``.

    The score terms keep the memory order the shipped expressions gave them: ``scores``
    reduces over the unit axis, and the order a reduction adds in follows the layout.
    """
    held = np.empty(tuple(shape[axis] for axis in memory))
    return np.asarray(held.transpose(tuple(int(axis) for axis in np.argsort(memory))))


def _score_parts(
    state: HazardState, inputs: HazardInputs, horizons: Sequence[int]
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The score terms and scale of :func:`_score_terms`, and each unit's scale row.

    The third array is ``(R, J, H, n)``: the term of each unit in the mean that gives the
    scale, which a working-model fit sums over the cells with weights of its own.

    The terms and rows of each row block of :data:`_WALK_BLOCK` units are computed apart,
    from that block's state arrays, so no array of the state's size is held (X137 part 2c).
    Every operation in a block is row-local, and the scale is one mean over the full rows.
    """
    multinode = inputs.multinode
    part = _path_score_block if multinode else _score_block
    # The memory order of the shipped terms: (H, n, R, J) on a held design, and
    # (R, H, n, J) on a trimmed one and on a design with several treatment nodes.
    memory = (0, 2, 3, 1) if multinode or inputs.weight is not None else (2, 3, 0, 1)
    shape = (inputs.n_regimens, inputs.n_causes, len(horizons), inputs.n)
    terms = _terms_buffer(shape, memory)
    rows = np.empty(shape)
    if inputs.cut is None:
        for start, stop in _row_blocks(inputs.n):
            terms[..., start:stop], rows[..., start:stop] = part(
                state.block(start, stop), inputs.block(start, stop), horizons
            )
    else:
        # A trial's other rows have an exactly zero term and scale.  They stay in both arrays,
        # because the means below group their sums by the arrays' length.
        terms[...] = 0.0
        rows[...] = 0.0
        for start, stop in _row_blocks(inputs.cut.rows.size):
            at = inputs.cut.rows[start:stop]
            terms[..., at], rows[..., at] = _score_block(
                HazardState(state.logits[at], state.full),
                inputs.cut.inputs.block(start, stop),
                horizons,
            )
    # Each mean runs over an (R, n) row in the memory order of the shipped row.  On a held
    # design that row follows the q or trimmed weight gathered at the observed level, which
    # puts the units first in memory; a weighted walk's q of ones is C-ordered.
    if multinode or (inputs.weight is None and inputs.weighted):
        row = np.empty(shape[::3])
    else:
        row = np.empty(shape[::3][::-1]).T
    scale = np.empty(shape[:3])
    for h in range(len(horizons)):
        for j in range(inputs.n_causes):
            row[...] = rows[:, j, h]
            scale[:, j, h] = row.mean(axis=1)
    return terms, scale, rows


def _score_block(
    state: HazardState, inputs: HazardInputs, horizons: Sequence[int]
) -> tuple[FloatArray, FloatArray]:
    """The score terms and scale rows of :func:`_score_parts` on a held design.

    The score term of target ``(r, j, t)`` is
    :math:`q_r(A) \\sum_{k \\le t} \\frac{R_k}{g G_k}[\\mathrm{res}_j(k) -
    \\frac{F_j(t) - F_j(k)}{S(k)} \\sum_l \\mathrm{res}_l(k)]`, read through two running
    sums over the nodes.  On a trimmed fit :math:`q_r(A) / (g G_k)` is the trimmed weight
    :attr:`HazardInputs.weight` at the observed level.
    """
    obs = _observed(state, inputs)
    ratio = _per_survivor(obs.total, obs.survival)
    index = [t - 1 for t in horizons]

    def unweighted(inverse: FloatArray) -> FloatArray:
        """``(n, J, H)`` the bracket's running sums, weighted by ``inverse`` at each node."""
        running_j = np.cumsum(
            inverse[:, :, None] * (obs.residual + obs.incidence * ratio[:, :, None]), axis=1
        )
        running = np.cumsum(inverse * ratio, axis=1)
        return np.asarray(
            running_j[:, index, :].transpose(0, 2, 1)
            - obs.incidence[:, index, :].transpose(0, 2, 1) * running[:, index][:, None, :],
            dtype=float,
        )

    if inputs.weight is None:
        inverse = inputs.inverse_observed()
        q = inputs.q_observed()
        terms = q[:, None, None, :] * unweighted(inverse).transpose(1, 2, 0)[None]
    else:
        trimmed = inputs.weight_observed()
        terms = np.stack([unweighted(trimmed[r]).transpose(1, 2, 0) for r in range(len(trimmed))])
    weight = np.abs(inputs.weights)
    rows = np.empty((inputs.n_regimens, inputs.n_causes, len(horizons), inputs.n))
    if _scale_is_closed(state, inputs):
        rows[...] = (weight[None, :] * q)[:, None, None, :] * _closed_scale(
            np.where(inputs.at_risk, inverse, 0.0), obs.survival, inputs.n_causes, horizons
        )
        return terms, rows
    # The scale: sum_l |h_l| = q / (g G) (|1 - c| + (J - 1)|c|) on the rows at risk.
    n_causes = inputs.n_causes
    mask = inputs.at_risk
    for h, t in enumerate(horizons):
        nodes = np.arange(inputs.n_times) < t
        for j in range(n_causes):
            c = _per_survivor(
                obs.incidence[:, t - 1, j][:, None] - obs.incidence[:, :, j], obs.survival
            )
            size = np.abs(1.0 - c) + (n_causes - 1) * np.abs(c)
            if inputs.weight is None:
                per_row = np.where(mask & nodes[None, :], inverse * size, 0.0).sum(axis=1)
                row = weight[None, :] * q * per_row[None, :]
            else:
                scored = (mask & nodes[None, :])[None]
                row = weight[None, :] * np.where(scored, trimmed * size[None], 0.0).sum(axis=2)
            rows[:, j, h] = row
    return terms, rows


def _scale_is_closed(state: HazardState, inputs: HazardInputs) -> bool:
    """Whether :func:`_closed_scale` gives the score scale.

    With three causes or more the closed form would subtract two large sums where the survival
    is small, so the loop over the nodes stays.
    """
    bounds = state.node_bounds
    return inputs.weight is None and inputs.n_causes <= 2 and (bounds is None or not bounds.active)


def _closed_scale(
    mass: FloatArray, survival: FloatArray, n_causes: int, horizons: Sequence[int]
) -> FloatArray:
    r"""``(H, n)`` score scale before the arm and observation weights, for one or two causes.

    The scale of target ``(j, t)`` is
    :math:`\sum_{k \le t} m_k (|1 - c| + (J - 1)|c|)` with
    :math:`c = (F_j(t) - F_j(k)) / S(k)` and :math:`m_k` the ``(n, T)`` ``mass``, the inverse
    weight on the risk set.  The hazards at a node sum to at most one, so
    :math:`0 \le c \le 1` and the bracket is :math:`1 + (J - 2) c`.  With two causes the sum is
    :math:`\sum_{k \le t} m_k`.  With one, :math:`1 - c = S(t) / S(k)`, and
    :math:`a_t = \sum_{k \le t} m_k S(t) / S(k)` obeys
    :math:`a_t = a_{t - 1} S(t) / S(t - 1) + m_t`.  A node that left no survivor has
    :math:`c = 0`, so its :math:`m_k` stays in the sum at every later horizon.  Neither form
    reads the cause.
    """
    if n_causes == 2:
        return np.asarray(np.cumsum(mass, axis=1)[:, [t - 1 for t in horizons]].T, dtype=float)
    alive = survival > 0.0
    total = np.where(alive, mass, 0.0)
    step = _per_survivor(survival[:, 1:], survival[:, :-1])
    for k in range(1, mass.shape[1]):
        total[:, k] += total[:, k - 1] * step[:, k - 1]
    if not alive.all():
        total += np.cumsum(np.where(alive, 0.0, mass), axis=1)
    return np.asarray(total[:, [t - 1 for t in horizons]].T, dtype=float)


def _path_score_block(
    state: HazardState, inputs: HazardInputs, horizons: Sequence[int]
) -> tuple[FloatArray, FloatArray]:
    r""":func:`_score_block` on a design with a treatment at several nodes (X70 part (a)).

    The score term of target ``(r, j, t)`` is
    :math:`\sum_{k \le t} R_k \sum_{u:\, \bar u_k = \bar A_k} \frac{q_r(u)}{(\bar g
    \bar c)_k(u)} [\mathrm{res}_j(k) - \frac{F_j(t \mid u) - F_j(k \mid u)}{S(k \mid u)}
    \sum_l \mathrm{res}_l(k)]`: the residual is the observed one, shared by every slot
    that carries the observed prefix, and :math:`F` and :math:`S` are read on each slot's own
    curve.  A slot whose prefix differs from the observed one adds nothing at that node.  On a
    trimmed fit :math:`q_r(u) / (\bar g \bar c)_k(u)` is the trimmed weight
    :attr:`HazardInputs.weight` of the slot.
    """
    obs = _observed(state, inputs)
    assert inputs.observed_match is not None
    incidence, survival = state.incidence, state.survival  # (n, T, U, J), (n, T, U)
    ratio = _per_survivor(obs.total[:, :, None], survival)  # (n, T, U)
    index = [t - 1 for t in horizons]

    def unweighted(carried: FloatArray) -> FloatArray:
        """``(n, U, J, H)`` the bracket's running sums, weighted by ``carried`` per slot."""
        running_j = np.cumsum(
            carried[..., None] * (obs.residual[:, :, None, :] + incidence * ratio[..., None]),
            axis=1,
        )
        running = np.cumsum(carried * ratio, axis=1)
        return np.asarray(
            running_j[:, index].transpose(0, 2, 3, 1)
            - incidence[:, index].transpose(0, 2, 3, 1)
            * running[:, index].transpose(0, 2, 1)[:, :, None],
            dtype=float,
        )

    if inputs.weight is None:
        # (n, T, U) the inverse weight of every slot carrying the observed prefix at the node.
        carried = np.where(inputs.at_risk[:, :, None] & inputs.observed_match, inputs.inverse, 0.0)
        terms = np.einsum("rnu,nujh->rjhn", inputs.q, unweighted(carried))
    else:
        by_regimen = [inputs.carried(r) for r in range(inputs.n_regimens)]
        terms = np.stack([np.einsum("nujh->jhn", unweighted(w)) for w in by_regimen])
    n_causes = inputs.n_causes
    weight = np.abs(inputs.weights)
    rows = np.empty((inputs.n_regimens, n_causes, len(horizons), inputs.n))
    for h, t in enumerate(horizons):
        nodes = (np.arange(inputs.n_times) < t)[None, :, None]
        for j in range(n_causes):
            c = _per_survivor(incidence[:, t - 1, None, :, j] - incidence[..., j], survival)
            size = np.abs(1.0 - c) + (n_causes - 1) * np.abs(c)
            if inputs.weight is None:
                per_slot = np.where(nodes, carried * size, 0.0).sum(axis=1)  # (n, U)
                row = weight[None, :] * np.einsum("rnu,nu->rn", inputs.q, per_slot)
            else:
                row = weight[None, :] * np.stack(
                    [np.where(nodes, w * size, 0.0).sum(axis=(1, 2)) for w in by_regimen]
                )
            rows[:, j, h] = row
    return np.asarray(terms, dtype=float), rows


def scores(
    state: HazardState, inputs: HazardInputs, horizons: Sequence[int]
) -> tuple[FloatArray, FloatArray]:
    """``(R, J, H)`` weighted score :math:`P_n D^{(1)}` of every target, and its scale.

    Parameters
    ----------
    state : HazardState
        The current hazards.
    inputs : HazardInputs
        The targeting inputs.
    horizons : sequence of int
        The target horizons, counted from one.

    Returns
    -------
    tuple of FloatArray
        The scores and the per-target scale :func:`~cleverly.fluctuation._score.score_scale`
        would give.
    """
    terms, scale = _score_terms(state, inputs, horizons)
    result = np.asarray((terms * inputs.weights).mean(axis=-1), dtype=float)
    if inputs.limits is not None:
        result[inputs.limits.mask(horizons)] = 0
    return result, scale


def influence(
    state: HazardState, inputs: HazardInputs, horizons: Sequence[int]
) -> tuple[FloatArray, FloatArray]:
    """The plug-in levels and the weighted influence curve of every target.

    Parameters
    ----------
    state : HazardState
        The reported hazards.
    inputs : HazardInputs
        The targeting inputs.
    horizons : sequence of int
        The target horizons, counted from one.

    Returns
    -------
    tuple of FloatArray
        ``(R, J, H)`` levels and ``(R, J, H, n)`` influence curves
        :math:`(w / E[w]) D^*(P_w)`.
    """
    terms, _ = _score_terms(state, inputs, horizons)
    index = [t - 1 for t in horizons]
    # One pass over the row blocks gives every mixture, which the levels and the plug-ins
    # both read, so the state's incidence is never held whole.
    mixtures = state.mixtures(inputs.q)
    levels = _levels_of(mixtures, inputs.weights)[:, :, index]
    curves = np.empty_like(terms)
    for r in range(inputs.n_regimens):
        for j in range(inputs.n_causes):
            plug = mixtures[r, j][:, index].T  # (H, n)
            curves[r, j] = terms[r, j] + plug - levels[r, j][:, None]
    del mixtures
    if inputs.limits is not None:
        mask = inputs.limits.mask(horizons)
        levels[mask] = inputs.limits.one[:, :, index][mask]
        curves[mask] = 0
    return levels, curves * inputs.weights


def excess_share(unbounded: FloatArray, bounded: FloatArray) -> FloatArray:
    r"""``(n, T)`` :math:`g_b / g - 1`, what the raw weight adds to the bounded one, relatively.

    Zero where the bound does not bind.

    Parameters
    ----------
    unbounded : FloatArray
        ``(n, T)`` raw cumulative mechanism at each unit's observed history.
    bounded : FloatArray
        ``(n, T)`` the same after the bound.

    Returns
    -------
    FloatArray
        The shares.  A raw probability of 0 gives 0 here, and :func:`filed_omitted` makes the
        curve of a row that reads it infinite.
    """
    share = np.zeros(np.shape(bounded))
    np.divide(bounded, unbounded, out=share, where=(bounded != unbounded) & (unbounded > 0.0))
    return np.where(share != 0.0, share - 1.0, 0.0)


def filed_omitted(
    curve: FloatArray | None,
    clever: FloatArray,
    observed: ObservedCumulative,
    weights: FloatArray,
) -> FloatArray | None:
    """A cell's omitted curve as its :class:`RegimenFit` files it.

    Parameters
    ----------
    curve : FloatArray or None
        ``(n,)`` the cell's omitted curve, ``None`` when the walk computed none.
    clever : FloatArray
        ``(n, t)`` the cell's clever weight at each node up to its horizon.
    observed : tuple of FloatArray
        The raw and bounded cumulative mechanism the cell reads.
    weights : FloatArray
        ``(n,)`` the observation weights.

    Returns
    -------
    FloatArray or None
        ``None`` when no scored row is clipped, else the curve, infinite on a scored row of
        nonzero weight whose raw probability is 0, because its raw weight does not exist.
    """
    unbounded, bounded = (array[:, : clever.shape[1]] for array in observed)
    clipped = (clever != 0.0) & (unbounded != bounded)
    if not clipped.any():
        return None
    zero = clipped & (unbounded <= 0.0)
    if curve is None:
        # The walk computes no curve when every row that the bound moves reads a 0.
        assert not (clipped & ~zero).any()
        curve = np.zeros(clever.shape[0])
    return np.where(zero.any(axis=1) & (weights != 0.0), np.inf, curve)


def omitted_curves(
    state: HazardState,
    inputs: HazardInputs,
    horizons: Sequence[int],
    share: FloatArray | None,
) -> FloatArray | None:
    """``(R, J, H, n)`` what the cumulative bound leaves out of each influence curve.

    Parameters
    ----------
    state : HazardState
        The reported hazards.
    inputs : HazardInputs
        The targeting inputs.
    horizons : sequence of int
        The target horizons, counted from one.
    share : FloatArray or None
        :func:`excess_share` of the fit, ``None`` when the bound clips no row.

    Returns
    -------
    FloatArray or None
        The curves on the scale of :func:`influence`, ``None`` without a share.
    """
    if share is None:
        return None
    terms, _ = _score_terms(state, inputs.excess(share), horizons)
    return np.asarray(terms * inputs.weights, dtype=float)


def direction(
    state: HazardState, inputs: HazardInputs, horizons: Sequence[int], coefficients: FloatArray
) -> FloatArray:
    """``(n, T, L, J)`` :math:`\\sum_m c_m h^m_l(k, a, W)` at every unit, node, level and cause.

    With :math:`D_{rj}(k) = \\sum_{t \\ge k} c_{rjt}` and
    :math:`E_{rj}(k, a) = \\sum_{t \\ge k} c_{rjt} F_j(t \\mid a)`, the sum is
    :math:`\\frac{1}{g G_k} \\sum_r q_r(a) \\sum_j [1\\{l = j\\} D_{rj}(k) -
    \\frac{E_{rj}(k, a) - F_j(k \\mid a) D_{rj}(k)}{S(k \\mid a)}]`, so no per-target
    covariate is materialised.  At a bounded node the increment of :math:`\\theta_j` is that
    sum times the fixed scale :math:`s_j`.

    Parameters
    ----------
    state : HazardState
        The current hazards.
    inputs : HazardInputs
        The targeting inputs.
    horizons : sequence of int
        The target horizons, counted from one.
    coefficients : FloatArray
        ``(R, J, H)`` coefficient of every target, or ``(n, R, J, H)`` coefficients that
        differ by unit, as the cell coefficients of a working-model target do
        (:class:`MSMTargets`).

    Returns
    -------
    FloatArray
        The logit increment per unit coefficient.
    """
    # A shared coefficient is a unit axis of length one, which broadcasts over the units
    # with the same arithmetic as the per-unit array.
    per_unit = coefficients if coefficients.ndim == 4 else coefficients[None]
    # The step is written one row block at a time, so the state arrays and the buffers
    # below are of a block's size (X137 part 2c).
    step = np.empty_like(state.logits)
    for start, stop in _row_blocks(state.logits.shape[0]):
        rows = per_unit if per_unit.shape[0] == 1 else per_unit[start:stop]
        step[start:stop] = _direction_block(state, inputs, horizons, rows, start, stop)
    return step


def _direction_block(
    state: HazardState,
    inputs: HazardInputs,
    horizons: Sequence[int],
    per_unit: FloatArray,
    start: int,
    stop: int,
) -> FloatArray:
    """:func:`direction` at rows ``start`` to ``stop``, from that block's state arrays.

    ``per_unit`` is the block's ``(n, R, J, H)`` coefficients, or a shared ``(1, R, J, H)``.
    """
    _, n_regimens, n_causes, _ = per_unit.shape
    by_node = np.zeros((per_unit.shape[0], n_regimens, n_causes, inputs.n_times))
    for h, t in enumerate(horizons):
        by_node[..., t - 1] += per_unit[..., h]
    # Sums over t >= k: a reversed running sum over the nodes.
    tail = np.flip(np.cumsum(np.flip(by_node, axis=3), axis=3), axis=3)
    block = state.block(start, stop)
    incidence, survival = block.incidence, block.survival
    out = np.zeros_like(block.logits)
    inner = np.empty_like(block.logits)
    # Each expression below is the shipped one, evaluated into a reused buffer, so the step is
    # the same bits with at most two temporaries of a cause's size alive.
    for r in range(n_regimens):
        inner[...] = 0.0
        for j in range(n_causes):
            weighted = np.multiply(by_node[:, r, j][:, :, None], incidence[..., j])
            expected = np.flip(np.cumsum(np.flip(weighted, axis=1), axis=1), axis=1)
            np.multiply(incidence[..., j], tail[:, r, j][:, :, None], out=weighted)
            # Into the contiguous buffer, not the reversed view of ``expected``: the ratio
            # below then runs over contiguous memory.
            np.subtract(expected, weighted, out=weighted)
            del expected
            spill = _per_survivor_into(weighted, survival, weighted)
            inner -= spill[..., None]
            del spill, weighted
            inner[..., j] += tail[:, r, j][:, :, None]
        if inputs.weighted:
            # The weight sits in the loss, so the covariate at every slot is kappa alone.
            out += inner
        elif inputs.weight is not None:
            # A trimmed fit's weight is one array per regimen, with no common inverse factor.
            np.multiply(inputs.weight[r][start:stop][..., None], inner, out=inner)
            out += inner
        else:
            np.multiply(inputs.q[r][start:stop][:, None, :, None], inner, out=inner)
            out += inner
    del inner, incidence, survival, block
    if inputs.weighted or inputs.weight is not None:
        step = out
    else:
        step = np.asarray(inputs.inverse[start:stop][..., None] * out, dtype=float)
    if inputs.multinode:
        # One hazard function sits in every slot whose prefix through the node is the same,
        # so each copy moves by the sum over those slots (plan 2.4).  A prefix class lies
        # within one unit, so the block's sums are the whole's.
        step = inputs.block(start, stop).prefix_sum(step)
    bounds = state.node_bounds
    if bounds is not None and bounds.active:
        step = step * bounds.scale[None, :, None, :]
    return step


def _quasi_terms(events: FloatArray, logits: FloatArray, bounds: HazardBounds) -> FloatArray:
    """``(n, K)`` quasi-binomial log-likelihood of the ``K`` bounded nodes, summed over causes.

    The outcome of cause :math:`j` is :math:`(dN_j - l_j) / s_j` and its mean is
    :math:`\\operatorname{expit}(\\theta_j)`.  The outcome lies outside ``[0, 1]`` when
    :math:`l_j > 0` and no event occurs, which the quasi-likelihood allows.
    """
    k = bounds.bounded
    p = expit(logits[:, k])
    y = (events[:, k] - bounds.lower[k][None]) / bounds.scale[k][None]
    return np.asarray((xlogy(y, p) + xlogy(1.0 - y, 1.0 - p)).sum(axis=-1), dtype=float)


def walk_loss(state: HazardState, inputs: HazardInputs, *, last_node: int | None = None) -> float:
    """The walk loss of the observed events on the risk set.

    It is the negative weighted multinomial log-likelihood at every unbounded node, plus the
    negative weighted quasi-binomial log-likelihood of :func:`_quasi_terms` at every bounded
    node.  A one-step walk records it after each accepted step.

    Parameters
    ----------
    state : HazardState
        The current hazards.
    inputs : HazardInputs
        The targeting inputs.
    last_node : int or None, default=None
        Count only the person-nodes ``k <= last_node``, counted from one.  The collaborative
        survival selector scores a fluctuation at one horizon, which leaves the later nodes
        unchanged.  ``None`` counts every node.

    Returns
    -------
    float
        The loss.
    """
    return -float(np.sum(walk_cells(state, inputs, last_node=last_node)))


def walk_cells(
    state: HazardState, inputs: HazardInputs, *, last_node: int | None = None
) -> FloatArray:
    """``(n, T)`` the weighted log-likelihood term of each person-node, zero where uncounted.

    :func:`walk_loss` is minus its sum.  Parameters are those of :func:`walk_loss`.
    """
    counted, base = _walk_weights(inputs, last_node=last_node)
    terms = _walk_terms(state, inputs)
    # Only the counted cells are multiplied: elsewhere a weight of zero can meet an infinite term.
    return np.multiply(base, terms, out=np.zeros(terms.shape), where=counted)


def event_loss(state: HazardState, inputs: HazardInputs) -> float:
    """The loss that :func:`loss_limit` bounds: minus the log-likelihood of the hazards.

    It is :func:`walk_loss` without a bounded node.  At a bounded node the walk loss is
    quasi-binomial on the scale of the bounds.  It can take either sign, and it can change by
    much as a hazard nears its bound, although the hazard itself hardly moves.  A right step that
    puts more units on the bound can then raise it past the limit.  This loss reads the hazard
    :math:`l + s p` itself.

    Parameters
    ----------
    state : HazardState
        The current hazards.
    inputs : HazardInputs
        The targeting inputs.

    Returns
    -------
    float
        The loss.
    """
    bounds = state.node_bounds
    if bounds is None or not bounds.active:
        return walk_loss(state, inputs)
    counted, base = _walk_weights(inputs)
    terms = np.empty(inputs.at_risk.shape)
    for start, stop in _row_blocks(inputs.n):
        block = inputs.block(start, stop)
        terms[start:stop] = _event_terms(state.block(start, stop), block)
    return -float(np.sum(np.where(counted, base * np.where(counted, terms, 0.0), 0.0)))


def loss_limit(initial: float, *, bounded: bool = False) -> float:
    """The largest loss a hazard walk may reach: the loss of its start, with a small slack.

    Parameters
    ----------
    initial : float
        The :func:`event_loss` of the initial hazards.
    bounded : bool, default=False
        Whether a node is bounded, which allows the wider :data:`_BOUNDED_LOSS_SLACK`.

    Returns
    -------
    float
        The limit.
    """
    return initial + (_BOUNDED_LOSS_SLACK if bounded else _LOSS_SLACK) * abs(initial)


def _start_limit(state: HazardState, inputs: HazardInputs) -> float:
    """:func:`loss_limit` of a walk that starts at ``state``."""
    bounds = state.node_bounds
    return loss_limit(event_loss(state, inputs), bounded=bounds is not None and bounds.active)


def _walk_weights(
    inputs: HazardInputs, *, last_node: int | None = None
) -> tuple[BoolArray, FloatArray]:
    """``(n, T)`` the person-nodes the walk loss counts, and the weight of each.

    A person-node counts when the unit is at risk there with a nonzero weight, and, under
    ``last_node``, when the node is at most ``last_node``.  The weight is
    :meth:`HazardInputs.node_weights`: the observation weight, or the loss weight
    :math:`\\omega_k` of a modified treatment policy walk.  The weight is not zeroed outside
    the mask: a term there can be infinite (a unit not at risk at a full cell), and
    ``0 * inf`` warns.  Every reader takes ``np.where(counted, base * x, 0.0)``.

    Parameters
    ----------
    inputs : HazardInputs
        The targeting inputs.
    last_node : int or None, default=None
        The last node counted, counted from one.  ``None`` counts every node.

    Returns
    -------
    counted : BoolArray
        The counted person-nodes.
    base : FloatArray
        The weight of each person-node.
    """
    base = inputs.node_weights()
    counted = inputs.at_risk & (base != 0.0)
    if last_node is not None:
        counted = counted & (np.arange(inputs.n_times) < last_node)[None, :]
    return counted, base


def _walk_terms(state: HazardState, inputs: HazardInputs) -> FloatArray:
    """``(n, T)`` the log-likelihood term of each person-node at its observed level.

    The multinomial term at an unbounded node and the quasi-binomial term of
    :func:`_quasi_terms` at a bounded one, before the weights and the risk set.
    """
    terms = np.empty(inputs.at_risk.shape)
    for start, stop in _row_blocks(inputs.n):
        terms[start:stop] = _walk_terms_block(state.block(start, stop), inputs.block(start, stop))
    return terms


def _event_terms(state: HazardState, inputs: HazardInputs) -> FloatArray:
    """The multinomial log-likelihood term of each person-node of one row block."""
    hazards = inputs.at_observed(state.hazards)
    none = 1.0 - hazards.sum(axis=-1)
    return np.asarray(
        xlogy(inputs.events, hazards).sum(axis=-1) + xlogy(1.0 - inputs.events.sum(axis=-1), none),
        dtype=float,
    )


def _walk_terms_block(state: HazardState, inputs: HazardInputs) -> FloatArray:
    """:func:`_walk_terms` of one row block, from the block's state and inputs."""
    terms = _event_terms(state, inputs)
    bounds = state.node_bounds
    if bounds is not None and bounds.active:
        terms[:, bounds.bounded] = _quasi_terms(
            inputs.events, inputs.at_observed(state.logits), bounds
        )
    return np.asarray(terms, dtype=float)


def _clip_tangent(
    logits: FloatArray,
    move: FloatArray,
    bounds: tuple[float, float],
    bounded: BoolArray | None = None,
) -> FloatArray:
    """The right derivative in ``t`` of ``clip_logits(logits + t * move)`` at ``t = 0``.

    ``logits`` are the logits before the clip, finite or :math:`-\\infty`.  Per unit and node:
    the top cause is the largest logit, ties broken toward the largest ``move``, which stays
    largest for ``t`` just above 0.  The ratio-keeping shift is active when the top lies above
    ``high``, or at ``high`` and moving up, except at a node of ``bounded``.  Under the shift
    each cause moves at its own rate less the top's, so the top stays at ``high``.  A cause at
    or past a bound and moving outward is held (0), as is a logit at :math:`-\\infty`.

    The derivative is one-sided from the right because the step moves to ``t > 0``.  Clipped
    logits start exactly on a bound, and the left derivative would count a logit at ``high``
    moving up as moving, although the clip holds it.

    Parameters
    ----------
    logits : FloatArray
        ``(n, T, ..., J)`` logits, the node on the second axis.
    move : FloatArray
        The move, the same shape.
    bounds : tuple of float
        The clip interval.
    bounded : BoolArray or None, default=None
        ``(T,)`` the bounded nodes.

    Returns
    -------
    FloatArray
        The tangent, the same shape.
    """
    z = np.asarray(logits, dtype=float)
    m = np.asarray(move, dtype=float)
    low, high = bounds
    finite = np.isfinite(z)
    top = np.max(z, axis=-1)
    ties = np.where(finite & (z == top[..., None]), m, -np.inf)
    leader = np.take_along_axis(m, np.argmax(ties, axis=-1)[..., None], axis=-1)[..., 0]
    over = np.isfinite(top) & ((top > high) | ((top == high) & (leader > 0.0)))
    if bounded is not None:
        node = np.asarray(bounded, dtype=bool).reshape((1, -1) + (1,) * (z.ndim - 3))
        over = over & ~node
    with np.errstate(invalid="ignore"):
        shifted = np.where(over[..., None], (z - top[..., None]) + high, z)
    rate = np.where(over[..., None], m - leader[..., None], m)
    free = (shifted > low) & (shifted < high)
    rising = (shifted == low) & (rate > 0.0)
    falling = (shifted == high) & (rate < 0.0)
    tangent = np.where(free | rising | falling, rate, 0.0)
    return np.asarray(np.where(finite, tangent, 0.0), dtype=float)


@dataclass(frozen=True)
class _WalkLine:
    """The walk loss along one move, and its exact slope in the length.

    Parameters
    ----------
    state : HazardState
        The hazards at length 0.
    inputs : HazardInputs
        The targeting inputs.
    move : FloatArray
        ``(n, T, L, J)`` the logit move of unit length.
    logits : FloatArray
        ``(n, T, J)`` the state's logits at the observed level.
    step : FloatArray
        ``(n, T, J)`` the move at the observed level.
    counted : BoolArray
        ``(n, T)`` the counted person-nodes of :func:`_walk_weights`.
    base : FloatArray
        ``(n, T)`` their weights.
    total : float
        The sum of the observation weights, which divides the loss.
    bounded : BoolArray or None
        ``(T,)`` the bounded nodes, ``None`` when no node is bounded.
    """

    state: HazardState
    inputs: HazardInputs
    move: FloatArray
    logits: FloatArray
    step: FloatArray
    counted: BoolArray
    base: FloatArray
    total: float
    bounded: BoolArray | None

    @classmethod
    def along(cls, state: HazardState, inputs: HazardInputs, move: FloatArray) -> _WalkLine:
        """The line from ``state`` along ``move``."""
        counted, base = _walk_weights(inputs)
        node_bounds = state.node_bounds
        bounded = node_bounds.bounded if node_bounds is not None and node_bounds.active else None
        return cls(
            state,
            inputs,
            move,
            np.asarray(inputs.at_observed(state.logits), dtype=float),
            np.asarray(inputs.at_observed(move), dtype=float),
            counted,
            base,
            float(np.sum(inputs.weights)),
            bounded,
        )

    def loss(self, t: float) -> float:
        """The walk loss at length ``t``, divided by the total weight."""
        return walk_loss(self.state.moved(t * self.move, self.inputs.bounds), self.inputs) / (
            self.total
        )

    def slope(self, t: float) -> float:
        """The right derivative of :meth:`loss` at length ``t``.

        It is :math:`-\\sum W G \\tau / \\sum w`.  :math:`G` is the derivative of a
        person-node's term in its clipped logit: :math:`dN_j - \\lambda_j` at an unbounded
        node, full cells included, and :math:`(dN_j - l_j) / s_j - \\operatorname{expit}
        (\\theta_j)` at a bounded one.  :math:`\\tau` is :func:`_clip_tangent` of the
        moved logits.
        """
        inputs = self.inputs
        moved = self.state.moved(t * self.move, inputs.bounds)
        logits = np.where(np.isneginf(self.logits), -np.inf, self.logits + t * self.step)
        tangent = _clip_tangent(logits, self.step, inputs.bounds, self.bounded)
        grad = inputs.events - inputs.at_observed(moved.hazards)
        node_bounds = self.state.node_bounds
        if self.bounded is not None and node_bounds is not None:
            k = self.bounded
            outcome = (inputs.events[:, k] - node_bounds.lower[k][None]) / node_bounds.scale[k][
                None
            ]
            grad[:, k] = outcome - expit(inputs.at_observed(moved.logits)[:, k])
        summand = self.base[..., None] * grad * tangent
        return -float(np.sum(np.where(self.counted[..., None], summand, 0.0))) / self.total

    def mass(self) -> float:
        """The absolute mass of the loss at length 0, which scales the descent check."""
        terms = _walk_terms(self.state, self.inputs)
        return float(np.sum(np.abs(np.where(self.counted, self.base * terms, 0.0)))) / self.total


def _clever_observed(state: HazardState, inputs: HazardInputs, horizon: int) -> FloatArray:
    """``(R * J, n, T, J)`` :math:`h^m_l(k, A, W)` at the observed level, for one horizon."""
    if inputs.multinode:
        return _path_clever_observed(state, inputs, horizon)
    obs = _observed(state, inputs)
    if inputs.weight is not None:
        factor = inputs.weight_observed()
    else:
        # A weighted walk's covariate is kappa alone: its ratio sits in the loss weight.
        inverse = np.ones(inputs.at_risk.shape) if inputs.weighted else inputs.inverse_observed()
        q = inputs.q_observed()
        factor = np.stack([q[r][:, None] * inverse for r in range(inputs.n_regimens)])
    nodes = (np.arange(inputs.n_times) < horizon)[None, :]
    out = []
    for r in range(inputs.n_regimens):
        for j in range(inputs.n_causes):
            c = _per_survivor(
                obs.incidence[:, horizon - 1, j][:, None] - obs.incidence[:, :, j], obs.survival
            )
            h = -np.repeat(c[:, :, None], inputs.n_causes, axis=2)
            h[:, :, j] += 1.0
            out.append(np.where(nodes[:, :, None], factor[r][:, :, None] * h, 0.0))
    return np.asarray(out, dtype=float)


def _path_clever_observed(state: HazardState, inputs: HazardInputs, horizon: int) -> FloatArray:
    r""":func:`_clever_observed` on a design with a treatment at several nodes.

    The covariate of each unit's observed hazard at a node sums
    :math:`q_r(u) / (\bar g \bar c)_k(u)` times :math:`\kappa` over the slots that carry
    the observed prefix, each :math:`\kappa` on its slot's own curve.  On a trimmed fit the
    weight of a slot is :attr:`HazardInputs.weight`.
    """
    assert inputs.observed_match is not None
    carried = np.where(inputs.at_risk[:, :, None] & inputs.observed_match, inputs.inverse, 0.0)
    nodes = (np.arange(inputs.n_times) < horizon)[None, :, None]
    incidence, survival = state.incidence, state.survival
    out = []
    for r in range(inputs.n_regimens):
        if inputs.weight is not None:
            weight = np.where(nodes, inputs.carried(r), 0.0)
        else:
            weight = np.where(nodes, carried * inputs.q[r][:, None, :], 0.0)  # (n, T, U)
        for j in range(inputs.n_causes):
            c = _per_survivor(incidence[:, horizon - 1, None, :, j] - incidence[..., j], survival)
            spill = np.einsum("nku,nku->nk", weight, c)
            h = -np.repeat(spill[:, :, None], inputs.n_causes, axis=2)
            h[:, :, j] += weight.sum(axis=2)
            out.append(h)
    return np.asarray(out, dtype=float)


def _classify(
    state: HazardState, inputs: HazardInputs, steps: int, max_steps: int, horizon: int
) -> TargetingFailure:
    """The cause of an unconverged hazard fit through node ``horizon``.

    An excluded cell enters the scores only at a node at or before the horizon, so a cell
    after it does not explain the failure and the step count is read instead.
    """
    if inputs.excluded is not None and inputs.excluded[:horizon].any():
        return "bound_excludes_data"
    if steps >= max_steps:
        return "max_iter_reached"
    low, high = inputs.bounds
    eta = inputs.at_observed(state.logits)[inputs.at_risk]
    eta = eta[np.isfinite(eta)]
    if eta.size and np.mean((eta <= low) | (eta >= high)) > 0.01:
        return "bounds_pinned"
    return "line_search_exhausted"


# --------------------------------------------------------------------- algorithms


def solve_per_horizon(
    initial: HazardState,
    inputs: HazardInputs,
    horizon: int,
    targets: tuple[tuple[str, str | None, int], ...],
    *,
    max_iter: int,
    tol: float,
    warn: bool = True,
    stopping: str = "relative",
    stop: StopContext | None = None,
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
) -> tuple[HazardState, HazardFit]:
    """Target every regimen's and cause's parameter at one horizon (part (a)).

    Each outer iteration moves every level's hazards along the current clever covariates
    by :math:`\\epsilon \\in \\mathbb R^{RJ}`, then rebuilds :math:`h`.  The step is a
    Newton step on the scores themselves (:func:`_secant_step`).  When that step does not
    reduce the scores, or takes the loss past :func:`loss_limit`, the iteration takes the
    maximum-likelihood fluctuation with :math:`h` held fixed instead (Moore and van der Laan
    2009, (13)).  That fluctuation has no limit of its own.  Without a bounded node it cannot raise
    the loss.  With one it can take the loss past the limit, also at a solution.  The loop stops
    when every target's relative score is at most ``tol``, or after ``max_iter`` iterations.

    Under a declared ``stopping`` rule the loop stops when the largest score over its
    threshold is at most one (:func:`~cleverly.fluctuation._score.rule_ratio_at`), and the
    inner fallback fit tightens its tolerance to ``min(tol, 1e-12)``.  Under ``step_bound``
    every step is the constrained step of :func:`_bounded_hazard_step`, and under its search the
    loop also stops when the logits return to a state it has visited, since the step is a
    function of the state and the loop would repeat the cycle.  Under
    ``iterate="best"`` the fit reports the iterate ``k >= 1`` with the smallest raw score
    2-norm, the first of tied iterates, or the start when no step was taken, and judges
    ``converged``, ``failure`` and the rule ratio there.

    Parameters
    ----------
    initial : HazardState
        The initial hazards.
    inputs : HazardInputs
        The targeting inputs.
    horizon : int
        The horizon, counted from one.
    targets : tuple of tuple
        ``(regimen, cause, horizon)`` of each target, in ``(R, J)`` order.
    max_iter : int
        Outer iterations.
    tol : float
        Relative-score tolerance.
    warn : bool
        Whether a fit that stops short raises a ``ConvergenceWarning``.
    stopping : {"relative", "scaled_var", "sample_size"}
        The stopping rule.
    stop : StopContext or None
        The units and the span a declared rule reads.
    step_bound : float or None
        The longest step in :math:`\\epsilon`, ``None`` for the shipped step.
    step_search : bool
        Whether a bounded step searches its length.
    iterate : {"last", "best"}
        Which iterate the fit reports.

    Returns
    -------
    tuple
        The targeted state and its record.
    """
    declared = stopping != "relative"
    if declared and stop is None:
        raise ValueError(STOP_CONTEXT_MISSING)
    horizons = (horizon,)
    bounds = inputs.bounds
    state = initial
    score, scale = scores(state, inputs, horizons)
    first = score.reshape(-1).copy()
    trace = [relative_score(score.reshape(-1), scale.reshape(-1))]
    initial_levels = state.levels(inputs.q, inputs.weights)[:, :, horizon - 1].reshape(-1)
    iterations = 0
    limit = _start_limit(state, inputs)
    shape = (inputs.n_regimens, inputs.n_causes, 1)
    thresholds: FloatArray | None = None
    ratio: float | None = None
    if declared:
        assert stop is not None
        thresholds, ratio = _rule_state(state, inputs, horizons, score, stop, stopping)
    best = BestIterate() if iterate == "best" else None
    inner_tol = min(tol, 1e-12) if declared else tol * 1e-2
    visited = _Visited(state.logits) if step_bound is not None and step_search else None

    def met() -> bool:
        # ``not > tol`` rather than ``<= tol``: a NaN relative score stops the default rule,
        # as the shipped ``while trace[-1] > tol`` did.
        return ratio <= 1.0 if ratio is not None else not trace[-1] > tol

    while not met() and iterations < max_iter:
        size = inputs.n_regimens * inputs.n_causes
        # One stacked ``(size, n, T, L, J)`` array, filled once per outer step: every probe,
        # halving and fallback reads it, and no list of the same directions sits beside it.
        leading = direction(state, inputs, horizons, np.eye(size)[0].reshape(shape))
        basis = np.empty((size, *leading.shape))
        basis[0] = leading
        del leading
        for m in range(1, size):
            basis[m] = direction(state, inputs, horizons, np.eye(size)[m].reshape(shape))
        if inputs.limits is not None:
            basis[inputs.limits.mask(horizons).ravel()] = 0
        if step_bound is not None:
            moved = _bounded_hazard_step(state, inputs, basis, score, step_bound, step_search)
            if moved is None:
                break
        else:
            moved = _secant_step(state, inputs, horizons, basis, score, scale, limit)
        if moved is None:
            # The score equations did not move toward zero along the Newton step, so fall
            # back to the maximum-likelihood fluctuation with h held fixed (Moore (13)).
            if inputs.cut is not None:
                raise FallbackNeeded
            clever = _clever_observed(state, inputs, horizon)
            if inputs.limits is not None:
                clever[inputs.limits.mask(horizons).ravel()] = 0
            epsilon = _newton(state, inputs, clever, inner_tol)
            if not np.all(np.isfinite(epsilon)):
                break
            moved = state.moved(np.tensordot(epsilon, basis, axes=1), bounds)
            if np.array_equal(moved.logits, state.logits):
                # The step is a function of the state, so every later iteration would repeat it.
                break
        state = moved
        iterations += 1
        score, scale = scores(state, inputs, horizons)
        trace.append(relative_score(score.reshape(-1), scale.reshape(-1)))
        if declared:
            assert stop is not None
            thresholds, ratio = _rule_state(state, inputs, horizons, score, stop, stopping)
        if best is not None:
            best.offer(iterations, iterate_norm(score), (state, score, scale, thresholds, ratio))
        if visited is not None and not met() and visited.seen(state.logits):
            # The searched step is a function of the state: a revisit would repeat its cycle.
            break
    reported: int | None = None
    if best is not None:
        reported = iterations
        if best.state is not None and best.k is not None:
            reported = best.k
            state, score, scale, thresholds, ratio = best.state
    relative = relative_score(score.reshape(-1), scale.reshape(-1))
    converged = bool(ratio <= 1.0) if ratio is not None else bool(relative <= tol)
    if not converged and warn:
        detail = (
            f"stopped after {iterations} iteration(s) with a relative score of "
            f"{relative:.3g} > {tol:g}"
            if ratio is None
            else f"did not meet the {stopping} stopping rule after {iterations} iteration(s) "
            f"(largest score over its threshold = {ratio:.3g})"
        )
        _warn(
            f"hazard targeting at horizon {horizon} {detail}. Raise max_iter, or check "
            "result.diagnostics for a positivity problem",
            ConvergenceWarning,
            stacklevel=3,
        )
    return state, HazardFit(
        algorithm="per_horizon",
        targets=targets,
        converged=converged,
        n_iter=iterations,
        score_initial=first,
        score=score.reshape(-1),
        score_scale=scale.reshape(-1),
        trace=tuple(trace),
        initial_levels=initial_levels,
        failure=None if converged else _classify(state, inputs, iterations, max_iter, horizon),
        tol=tol,
        stopping=stopping,
        thresholds=thresholds,
        rule_ratio=ratio,
        best_iterate=reported,
        outcome_floor=inputs.floor,
    )


def _secant_step(
    state: HazardState,
    inputs: HazardInputs,
    horizons: tuple[int, ...],
    basis: FloatArray,
    score: FloatArray,
    scale: FloatArray,
    limit: float = np.inf,
) -> HazardState | None:
    r"""One Newton step on every target's score along the current clever covariates.

    The fluctuation moves the logits by :math:`\sum_m \epsilon_m h^m`, with :math:`h`
    taken at the current hazards.  The Jacobian of the scores in :math:`\epsilon` is read
    by forward differences, so it carries the change of :math:`h` with the hazards that a
    fluctuation with :math:`h` held fixed leaves out.  This departs from Moore and van der
    Laan (2009, eq. 13), which fits :math:`\\epsilon` by maximum likelihood with :math:`h`
    held fixed.  That fit is the fallback, :func:`_newton`, and both endpoints solve the
    same score equations.  The step is halved until the scaled score norm
    falls, and ``None`` comes back when no halving makes it fall.

    A hazard driven to one also has a small score, so a small score is no evidence of the
    right root.  Each maximum-likelihood step lowers :func:`walk_loss`, so the iterated
    maximum-likelihood fit ends at or below that loss of the initial hazards.  A step whose
    :func:`event_loss` is above ``limit`` (:func:`loss_limit`) is therefore taken to head for
    another root of the same scores, and ``None`` comes back so that the fallback runs.  At a
    bounded node the two losses differ and the argument is only approximate, so the limit is
    wider there.
    """
    bounds = inputs.bounds
    current = (score / scale).reshape(-1)
    norm = float(np.linalg.norm(current))
    size = len(basis)
    jacobian = np.empty((size, size))
    for m, delta in enumerate(basis):
        reach = _DIFFERENCE / max(float(np.max(np.abs(delta))), 1e-300)
        probe, _ = scores(state.moved(reach * delta, bounds), inputs, horizons)
        jacobian[:, m] = ((probe / scale).reshape(-1) - current) / reach
    step = -np.linalg.lstsq(jacobian, current, rcond=None)[0]
    if not np.all(np.isfinite(step)):
        return None
    length = 1.0
    while length > _MIN_STEP:
        candidate = state.moved(np.tensordot(length * step, basis, axes=1), bounds)
        moved, _ = scores(candidate, inputs, horizons)
        if float(np.linalg.norm((moved / scale).reshape(-1))) < norm:
            return None if event_loss(candidate, inputs) > limit else candidate
        length *= 0.5
    return None


def _newton(
    state: HazardState, inputs: HazardInputs, clever: FloatArray, inner_tol: float
) -> FloatArray:
    """Fit the fluctuation coefficients with :math:`h` held fixed, from zero.

    At an unbounded node the loss is the multinomial log-likelihood, over the causes alone in a
    full cell.  At a bounded node it is
    the quasi-binomial loss of each cause, the logit moves by :math:`s_j \\epsilon \\cdot h_j`,
    and the information is :math:`\\sum_j (s_j h_j)^2 p_j (1 - p_j)` with no cross-cause
    term.  The gradient is the score :math:`h_j (dN_j - \\lambda_j)` at both kinds of node.
    The fit stops when every relative gradient is at most ``inner_tol``.
    """
    levels = inputs.observed
    base = inputs.at_observed(state.logits)
    held = np.isneginf(base)
    cut = inputs.bounds
    # (n, 1), or the (n, T) loss weight of a weighted walk: every use broadcasts over nodes.
    w = inputs.node_weights() if inputs.weighted else inputs.weights[:, None]
    mask = inputs.at_risk
    n = inputs.n
    epsilon = np.zeros(clever.shape[0])
    bounds = state.node_bounds
    # (n, T) the observed cells whose all-cause hazard is held at one: their softmax has no
    # no-event category, as in HazardState.  hazard_inputs holds no full cell at a bounded node.
    if state.full is None:
        full = np.zeros(mask.shape, dtype=bool)
    elif np.ndim(state.full) == 3:
        full = inputs.at_observed(np.asarray(state.full, dtype=bool))
    else:
        full = np.asarray(state.full, dtype=bool)[:, levels].T

    def softmax(eta: FloatArray) -> tuple[FloatArray, FloatArray]:
        expo = np.exp(eta)
        events = expo.sum(axis=-1)
        denom = np.where(full, events, 1.0 + events)
        return expo / denom[..., None], np.where(full, 0.0, 1.0 / denom)

    def evaluate(eps: FloatArray) -> tuple[float, FloatArray, FloatArray]:
        eta = np.where(held, -np.inf, clip_logits(base + np.tensordot(eps, clever, axes=1), cut))
        lam, none = softmax(eta)
        terms = xlogy(inputs.events, lam).sum(-1) + xlogy(1.0 - inputs.events.sum(-1), none)
        value = float(np.sum(np.where(mask & (w != 0.0), w * terms, 0.0)))
        residual = np.where(mask[..., None], inputs.events - lam, 0.0)
        gradient = np.einsum("mnkl,nkl->m", clever, w[..., None] * residual) / n
        mean = np.einsum("mnkl,nkl->mnk", clever, lam)
        weighted = np.where(mask, w, 0.0)[None, ..., None]
        info = (
            np.einsum("mnkl,pnkl->mp", clever * weighted, clever * lam[None])
            - np.einsum("mnk,pnk->mp", mean * weighted[..., 0], mean)
        ) / n
        return value, gradient, info

    def evaluate_bounded(eps: FloatArray) -> tuple[float, FloatArray, FloatArray]:
        assert bounds is not None
        k = bounds.bounded
        step = bounds.scale[None] * np.tensordot(eps, clever, axes=1)
        eta = np.where(held, -np.inf, clip_logits(base + step, cut, k))
        lam, none = softmax(eta)
        p = expit(eta)
        lam[:, k] = bounds.lower[k][None] + bounds.scale[k][None] * p[:, k]
        none[:, k] = 1.0 - lam[:, k].sum(axis=-1)
        terms = xlogy(inputs.events, lam).sum(-1) + xlogy(1.0 - inputs.events.sum(-1), none)
        y = (inputs.events[:, k] - bounds.lower[k][None]) / bounds.scale[k][None]
        terms[:, k] = (xlogy(y, p[:, k]) + xlogy(1.0 - y, 1.0 - p[:, k])).sum(-1)
        value = float(np.sum(np.where(mask & (w != 0.0), w * terms, 0.0)))
        residual = np.where(mask[..., None], inputs.events - lam, 0.0)
        gradient = np.einsum("mnkl,nkl->m", clever, w[..., None] * residual) / n
        free = np.where(mask & ~k[None, :], w, 0.0)[None, ..., None]
        mean = np.einsum("mnkl,nkl->mnk", clever, lam)
        info_free = np.einsum("mnkl,pnkl->mp", clever * free, clever * lam[None]) - np.einsum(
            "mnk,pnk->mp", mean * free[..., 0], mean
        )
        tied = np.where(mask & k[None, :], w, 0.0)[None, ..., None]
        scaled = clever * bounds.scale[None, None]
        info_bounded = np.einsum("mnkl,pnkl->mp", scaled * tied, scaled * (p * (1.0 - p))[None])
        return value, gradient, (info_free + info_bounded) / n

    solve = evaluate if bounds is None or not bounds.active else evaluate_bounded
    value, gradient, info = solve(epsilon)
    scale = np.maximum(np.abs(clever).sum(-1)[:, mask].sum(-1) / n, 1e-300)
    for _ in range(_NEWTON_ITER):
        if np.max(np.abs(gradient) / scale) <= inner_tol:
            break
        step = np.linalg.lstsq(info, gradient, rcond=None)[0]
        accepted = False
        length = 1.0
        while length > _MIN_STEP:
            candidate = epsilon + length * step
            new_value, new_gradient, new_info = solve(candidate)
            if new_value >= value - 1e-12 * abs(value):
                epsilon, value, gradient, info = candidate, new_value, new_gradient, new_info
                accepted = True
                break
            length *= 0.5
        if not accepted:
            break
    return epsilon


def _unit_weights(weights: FloatArray, stop: StopContext) -> bool:
    """Check for unit weights on the scale of the positive sample."""
    if stop.positive is not None and stop.share is not None:
        weights = weights[stop.positive] * stop.share
    return bool(np.allclose(weights, 1.0, rtol=0.0, atol=1e-12))


def _rule_state(
    state: HazardState,
    inputs: HazardInputs,
    horizons: Sequence[int],
    score: FloatArray,
    stop: StopContext,
    stopping: str,
) -> tuple[FloatArray, float]:
    """Thresholds and the largest score over its threshold, at ``state``.

    The contribution of a target is its influence curve under unit weights, and its score
    part under other weights, as declared difference D4 of the targeting options reads a
    point fit (finding M4 of the bounded-hazard design).
    """
    if _unit_weights(inputs.weights, stop):
        _, curves = influence(state, inputs, horizons)
    else:
        terms, _ = _score_terms(state, inputs, horizons)
        curves = terms * inputs.weights
    contributions = curves.reshape(-1, inputs.n).T
    return rule_ratio_at(score.reshape(-1), contributions, stop, stopping)


def _bounded_hazard_step(
    state: HazardState,
    inputs: HazardInputs,
    basis: FloatArray,
    score: FloatArray,
    step_bound: float,
    step_search: bool,
) -> HazardState | None:
    r"""The constrained step of ``tmle3`` on the per-horizon fluctuation.

    With :math:`d = s / \lVert s \rVert_2` and :math:`s` the raw score of every target at
    the horizon, the step is :math:`t^* d` in :math:`\epsilon`.  Under ``step_search`` the
    length minimises :func:`walk_loss` along :math:`d` with :math:`h` held fixed, over
    :math:`t \in [0, \delta]`.  :func:`~cleverly.fluctuation.iterative._line_step` finds it
    as the root of the exact slope of :class:`_WalkLine`, to machine precision.  The slope is
    the right derivative at the kinks of the clip, because the step moves forward.

    With no logit held at a bound against the move, the slope at zero is
    :math:`-\lVert s \rVert` (weights have mean one).  A logit held at a bound drops out of
    the slope but not out of the score, so the slope at zero can be larger, and even
    non-negative: the length is then 0.  The clip can also make the line loss non-unimodal,
    so the step is checked for descent, :math:`L(t^*) \le L(0) + 64\,\epsilon\,A` with
    :math:`A` the absolute mass of the loss, and halves until it passes.  Without the search
    the length is :math:`\delta`.  ``None`` comes back when the score is zero or the length
    is zero, so nothing moves.
    """
    current = score.reshape(-1)
    norm = float(np.linalg.norm(current))
    if norm == 0.0:
        return None
    move = np.tensordot(current / norm, basis, axes=1)
    bounds = inputs.bounds
    length = float(step_bound)
    if step_search:
        line = _WalkLine.along(state, inputs, move)
        length = _line_step(line.slope, length, loss=line.loss, mass=line.mass())
    if length <= 0.0:
        return None
    return state.moved(length * move, bounds)


@dataclass(frozen=True)
class MSMTargets:
    r"""The coefficient scores of a working model, as per-unit sums of the cell scores.

    Cell :math:`c = (r, t)` of the working model reads target ``(r, j, t)`` of the walk for
    each cause :math:`j`.  With :math:`C_{icm} = h(c, V_i)\varphi_m(c, V_i)`, the model's
    :attr:`~cleverly.longitudinal.msm.RegimenMSM.weighted_design`, the score of coefficient
    :math:`m` of cause :math:`j` is :math:`P_n\, w \sum_c C_{icm}\, \mathrm{term}_{cj}(O_i)`,
    and the walk's direction along a coefficient vector :math:`\gamma_j` is :func:`direction`
    with the per-unit cell coefficients :math:`\sum_m \gamma_{jm} C_{icm}`.  Targeting the
    cells instead solves these scores only when :math:`h\varphi` does not vary with
    :math:`V`.

    Parameters
    ----------
    model : RegimenMSM
        The evaluated working model.
    regimen : IntArray
        ``(C,)`` regimen index of each cell, in the walk's regimen order.
    horizon : IntArray
        ``(C,)`` index of each cell's horizon among the walk's horizons.
    n_regimens : int
        The regimens the walk targets.
    n_horizons : int
        The horizons the walk targets.
    """

    model: RegimenMSM
    regimen: IntArray
    horizon: IntArray
    n_regimens: int
    n_horizons: int

    @classmethod
    def of(cls, model: RegimenMSM, labels: Sequence[str], horizons: Sequence[int]) -> MSMTargets:
        """The targets of ``model`` over regimens ``labels`` and ``horizons``.

        Parameters
        ----------
        model : RegimenMSM
            The evaluated working model.
        labels : sequence of str
            The regimen labels, in the walk's order.
        horizons : sequence of int
            The walk's horizons, counted from one.

        Returns
        -------
        MSMTargets
            The cell maps.
        """
        labels, horizons = list(labels), list(horizons)
        return cls(
            model,
            np.array([labels.index(cell.label) for cell in model.cells], dtype=np.int64),
            np.array([horizons.index(cell.horizon) for cell in model.cells], dtype=np.int64),
            len(labels),
            len(horizons),
        )

    def combine(self, primitive: FloatArray, *, absolute: bool = False) -> FloatArray:
        r"""``(J, p, n)`` per-unit coefficient sums of ``(R, J, H, n)`` per-unit cell arrays.

        Parameters
        ----------
        primitive : FloatArray
            One value per regimen, cause, horizon and unit.
        absolute : bool, default False
            Whether to sum with :math:`|C|`, as a score scale does.

        Returns
        -------
        FloatArray
            :math:`\sum_c C_{icm}\, x_{r_c j h_c i}` for every cause, coefficient and unit.
        """
        design = self.model.weighted_design
        if absolute:
            design = np.abs(design)
        gathered = primitive[self.regimen, :, self.horizon]  # (C, J, n)
        return np.asarray(np.einsum("cjn,ncm->jmn", gathered, design), dtype=float)

    def coefficients(self, gamma: FloatArray) -> FloatArray:
        r"""``(n, R, J, H)`` per-unit cell coefficients of the coefficient direction ``gamma``.

        Parameters
        ----------
        gamma : FloatArray
            ``(J, p)`` weight of every coefficient score.

        Returns
        -------
        FloatArray
            :math:`\sum_m \gamma_{jm} C_{icm}` filed at each cell's regimen and horizon.
        """
        per_cell = np.einsum("ncm,jm->ncj", self.model.weighted_design, gamma)
        out = np.zeros((per_cell.shape[0], self.n_regimens, gamma.shape[0], self.n_horizons))
        for c, (r, h) in enumerate(zip(self.regimen, self.horizon, strict=True)):
            out[:, r, :, h] += per_cell[:, c]
        return out

    def plug_ins(
        self, state: HazardState, inputs: HazardInputs, horizons: Sequence[int], cause: int
    ) -> FloatArray:
        r"""``(n, C)`` plug-in :math:`\Psi_{c,j}(W_i)` of every cell for cause ``cause``.

        Parameters
        ----------
        state : HazardState
            The hazards.
        inputs : HazardInputs
            The targeting inputs.
        horizons : sequence of int
            The walk's horizons, counted from one.
        cause : int
            The cause index.

        Returns
        -------
        FloatArray
            :math:`\sum_a q_r(a \mid W_i) F_j(t \mid a, W_i)` at each cell :math:`(r, t)`.
        """
        mixtures = {int(r): state.mixture(inputs.q[r], cause) for r in set(self.regimen)}
        return np.column_stack(
            [
                mixtures[int(r)][:, horizons[h] - 1]
                for r, h in zip(self.regimen, self.horizon, strict=True)
            ]
        )

    def project(
        self, state: HazardState, inputs: HazardInputs, horizons: Sequence[int], cause: int
    ) -> tuple[FloatArray, ProjectionFit]:
        """The plug-ins of :meth:`plug_ins` and their projection onto the working model.

        Parameters
        ----------
        state : HazardState
            The hazards.
        inputs : HazardInputs
            The targeting inputs.
        horizons : sequence of int
            The walk's horizons, counted from one.
        cause : int
            The cause index.

        Returns
        -------
        tuple
            The ``(n, C)`` plug-ins and the :func:`cleverly.msm.solve_projection` fit.
        """
        plug = self.plug_ins(state, inputs, horizons, cause)
        model = self.model
        return plug, solve_projection(
            model.design, model.weights, plug, inputs.weights, str(model.link)
        )

    def _walk_design(
        self,
        state: HazardState,
        inputs: HazardInputs,
        horizons: Sequence[int],
        design: FloatArray | None = None,
        shows: BoolArray | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        r"""The two parts of the covariate that multiplies each residual in the solved scores.

        The residual of cause :math:`l` at node :math:`k` enters the score of coefficient
        :math:`m` of cause :math:`j` with
        :math:`1\{l = j\} P_{im}(k) - A_{ijm}(k)`, where, over the slots :math:`u` that carry
        the observed prefix,

        .. math::

            P_{im}(k) = \sum_c C_{icm} 1\{k \le t_c\} \sum_u \omega_{r_c u}(k), \qquad
            A_{ijm}(k) = \sum_c C_{icm} 1\{k \le t_c\} \sum_u \omega_{r_c u}(k)
                \frac{F_j(t_c \mid u) - F_j(k \mid u)}{S(k \mid u)}

        and :math:`\omega` is the weight of :func:`_score_block` and :func:`_path_score_block`.
        A held design has one such slot, the observed level.

        Parameters
        ----------
        state : HazardState
            The hazards.
        inputs : HazardInputs
            The targeting inputs.
        horizons : sequence of int
            The walk's horizons, counted from one.
        design : FloatArray or None, default None
            ``(n, C, p)`` rows read in place of the working model's design.
        shows : BoolArray or None, default None
            ``(n, C, T)``: the nodes at which each cell is read.  ``None`` reads every node up to
            its horizon.

        Returns
        -------
        tuple of FloatArray
            ``(n, T, p)`` and ``(n, T, J, p)``, zero off the risk set.
        """
        model = self.model
        design = model.design if design is None else design
        same = np.zeros((inputs.n, inputs.n_times, model.n_terms))
        every = np.zeros((inputs.n, inputs.n_times, inputs.n_causes, model.n_terms))
        for start, stop in _row_blocks(inputs.n):
            here, own = state.block(start, stop), inputs.block(start, stop)
            if own.multinode:
                assert own.observed_match is not None
                incidence, survival = here.incidence, here.survival
                carried = np.where(own.at_risk[:, :, None] & own.observed_match, own.inverse, 0.0)
            else:
                incidence = own.at_observed(here.incidence)[:, :, None, :]
                survival = own.at_observed(here.survival)[:, :, None]
                carried = np.where(own.at_risk, own.inverse_observed(), 0.0)[:, :, None]
            for r in range(inputs.n_regimens):
                if inputs.weight is None:
                    mass = own.q[r] if own.multinode else own.q_observed()[r][:, None]
                    weight = carried * mass[:, None, :]
                elif own.multinode:
                    weight = own.carried(r)
                else:
                    weight = np.where(own.at_risk, own.weight_observed()[r], 0.0)[:, :, None]
                for c in np.flatnonzero(self.regimen == r):
                    t = horizons[self.horizon[c]]
                    read = weight * (np.arange(inputs.n_times) < t)[None, :, None]
                    if shows is not None:
                        read = read * shows[start:stop, c, :, None]
                    left = _per_survivor(incidence[:, t - 1, None] - incidence, survival[..., None])
                    cell = model.weights[start:stop, c, None] * design[start:stop, c]
                    same[start:stop] += read.sum(axis=2)[:, :, None] * cell[:, None, :]
                    every[start:stop] += (
                        np.einsum("nku,nkuj->nkj", read, left)[..., None] * cell[:, None, None, :]
                    )
        return same, every

    def covariate(
        self, state: HazardState, inputs: HazardInputs, horizons: Sequence[int]
    ) -> Callable[[IntArray], FloatArray]:
        """The covariate of every coefficient at the observed slot, read a set of rows at a time.

        Parameters
        ----------
        state : HazardState
            The hazards the covariate is read at.
        inputs : HazardInputs
            The targeting inputs.
        horizons : sequence of int
            The walk's horizons, counted from one.

        Returns
        -------
        callable
            Maps row indices to ``(m, T J, J p)`` values: a residual per node and cause by a
            coefficient per cause and term, zero off the risk set.  The weighted mean of the
            covariate times the residuals is the score the walk solves.
        """
        same, every = self._walk_design(state, inputs, horizons)
        causes, times = inputs.n_causes, inputs.n_times

        def design(rows: IntArray) -> FloatArray:
            out = np.repeat(-every[rows][:, :, None], causes, axis=2)
            for cause in range(causes):
                out[:, :, cause, cause] += same[rows]
            return np.asarray(out.reshape(rows.size, times * causes, -1), dtype=float)

        return design

    def reported_contributions(
        self,
        terms: FloatArray,
        plug: FloatArray,
        projection: ProjectionFit,
        cause: int,
        w: FloatArray,
    ) -> FloatArray:
        r"""``(n, p)`` contributions to the reported coefficients of ``cause``.

        :math:`w \sum_c C_{icm}\{\mathrm{term}_{cj}(O_i) + \Psi_{c,j}(W_i) - m(c, V_i; \beta_j)\}`,
        the influence curve of :math:`\beta_j` before its inverse Jacobian.

        Parameters
        ----------
        terms : FloatArray
            ``(R, J, H, n)`` cell scores.
        plug : FloatArray
            ``(n, C)`` plug-ins of the cells, from :meth:`project`.
        projection : ProjectionFit
            Their projection, from :meth:`project`.
        cause : int
            The cause index.
        w : FloatArray
            ``(n,)`` observation weights.

        Returns
        -------
        FloatArray
            The contributions, whose weighted-mean part beyond the score is zero at the
            projection.
        """
        residual = terms[self.regimen, cause, self.horizon].T  # (n, C)
        bracket = residual + plug - self.model.fitted(projection.beta)
        return np.asarray(
            np.einsum("ikp,ik->ip", self.model.weighted_design, w[:, None] * bracket), dtype=float
        )

    def walk_piece(
        self, state: HazardState, inputs: HazardInputs, horizons: Sequence[int]
    ) -> ScorePiece:
        """The residuals of the whole walk, every node and cause together, as one piece.

        The walk solves one set of scores, summed over the nodes.  It moves the logits along the
        covariate of the scores, so a residual moves by the covariance of its events times that
        covariate.

        Parameters
        ----------
        state : HazardState
            The targeted hazards.
        inputs : HazardInputs
            The targeting inputs.
        horizons : sequence of int
            The walk's horizons, counted from one.

        Returns
        -------
        ScorePiece
            ``T J`` residuals and ``J p`` terms, cause by cause.
        """
        n, times, causes = inputs.events.shape
        hazards = np.empty((n, times, causes))
        for start, stop in _row_blocks(n):
            own = inputs.block(start, stop)
            hazards[start:stop] = own.at_observed(state.block(start, stop).hazards)
        hazards = np.where(inputs.at_risk[:, :, None], hazards, 0.0)
        events = np.where(inputs.at_risk[:, :, None], inputs.events, 0.0)
        weights = np.asarray(inputs.weights, dtype=float)

        return ScorePiece(
            self.covariate(state, inputs, horizons),
            lambda rows: np.broadcast_to(weights[rows, None], (rows.size, times * causes)),
            None,
            (events - hazards).reshape(n, -1),
            EventCovariance(hazards),
            np.eye(causes * self.model.n_terms),
            rows=np.arange(n),
        )

    def outcome_rows(
        self,
        state: HazardState,
        inputs: HazardInputs,
        horizons: Sequence[int],
        piece: ScorePiece,
        data: LongitudinalData,
        fits: Sequence[Sequence[RegimenFit]],
    ) -> tuple[OutcomeRows, ...]:
        """The rows at risk at each node with the event of each cause, one block for each pair.

        The walk solves every node and cause together, so a coefficient of one cause has a
        loading on the residuals of the others too.  The loadings are those of the walk
        (:meth:`_walk_design`) and not the clever weights of the cells, in which two cells can
        cancel.

        Parameters
        ----------
        state : HazardState
            The targeted hazards.
        inputs : HazardInputs
            The targeting inputs.
        horizons : sequence of int
            The walk's horizons, counted from one.
        piece : ScorePiece
            :meth:`walk_piece` at the same hazards.
        data : LongitudinalData
            The fitted container.
        fits : sequence of sequence of RegimenFit
            The fit of each cell, cause by cause.

        Returns
        -------
        tuple of OutcomeRows
            Loadings in the ``J p`` scores of the walk, cause by cause.
        """
        n, times, causes = inputs.events.shape
        weights = np.asarray(inputs.weights, dtype=float)
        terms = self.model.n_terms
        same, every = self._walk_design(state, inputs, horizons)
        residual = np.asarray(piece.residual, dtype=float).reshape(n, times, causes)
        clever = np.zeros((n, times))
        # A cell of projection weight 0 has no loading, so it adds no row.
        for cell, fit in enumerate(fits[0]):
            read = np.asarray(self.model.weights[:, cell], dtype=float) > 0.0
            for node in fit.scored_nodes:
                at = node.time - 1
                own = np.abs(node.clever) * (node.trained_on & read)
                clever[:, at] = np.maximum(clever[:, at], own)
        gone = np.column_stack(
            [np.asarray(data.event_by(time), dtype=float) > 0.0 for time in range(1, times + 1)]
        )
        ends = np.array([fit.horizon for fit in fits[0]])[:, None] == np.arange(1, times + 1)
        shows = gone[:, None, :] | ends[None]

        def loading(own: FloatArray, others: FloatArray, time: int, cause: int) -> FloatArray:
            out = -others[:, time].reshape(n, causes * terms)
            out[:, cause * terms : (cause + 1) * terms] += own[:, time]
            return np.asarray(weights[:, None] * out, dtype=float)

        blocks = []
        for cause in range(causes):
            parts = silent_cell_parts(data, self.model, fits[cause])
            silent = None
            if parts is not None:
                silent = self._walk_design(state, inputs, horizons, parts, shows)
            for time in range(times):
                rows = (clever[:, time] > 0.0) & (weights > 0.0)
                if not rows.any():
                    continue
                blocks.append(
                    outcome_block(
                        loading(same, every, time, cause),
                        weights * clever[:, time],
                        np.asarray(data.event_by(time + 1, fits[cause][0].cause), dtype=float),
                        residual[:, time, cause] ** 2,
                        float(np.mean(residual[rows, time, cause] ** 2)),
                        None if silent is None else loading(*silent, time, cause),
                        rows,
                        cause=cause,
                    )
                )
        return tuple(blocks)

    def projection_piece(
        self, projected: Sequence[tuple[FloatArray, ProjectionFit]], weights: FloatArray
    ) -> ScorePiece:
        """The projection residuals of every cause as one piece.

        Parameters
        ----------
        projected : sequence of tuple
            Each cause's plug-ins and fit (:meth:`project`).
        weights : FloatArray
            ``(n,)`` observation weights.

        Returns
        -------
        ScorePiece
            ``J C`` residuals and ``J p`` terms, cause by cause.
        """
        spec = link_for(str(self.model.link))
        fitted = np.column_stack([self.model.fitted(fit.beta) for _, fit in projected])
        return working_model_piece(
            self.model.design,
            self.model.weights,
            weights,
            lambda rows: np.asarray(spec.slope(fitted[rows]), dtype=float),
            np.column_stack([plug for plug, _ in projected]) - fitted,
            causes=len(projected),
        )


def _full_metric(curves: FloatArray, sigma: FloatArray) -> FloatArray:
    """The ``(m, m)`` empirical covariance of the walked targets' curves, floored on its diagonal.

    A working model's coefficient scores are strongly correlated (an intercept, a dose and a
    trend share most of their cells), and a diagonal metric then walks a narrow valley in
    thousands of steps.  The full covariance whitens the scores, so every direction of the
    score decays at about the same rate along the submodel.  The metric is fixed at the
    initial fit, as Rytgaard and van der Laan (2024), Remark 2, fix their diagonal one.  It
    changes the direction of each step and not where the walk may stop: a step is accepted
    only when the metric norm of the score does not rise, the walk stops on the relative
    score, which does not read the metric, and the norm of a positive definite metric is
    zero only at a zero score.
    """
    flat = curves.reshape(-1, curves.shape[-1])
    metric = flat @ flat.T / flat.shape[1]
    index = np.arange(metric.shape[0])
    metric[index, index] = sigma.reshape(-1)
    # A ridge of the floor keeps a singular covariance (a coefficient whose curve is a
    # combination of the others') invertible.
    return np.asarray(metric + SIGMA_FLOOR * np.eye(metric.shape[0]), dtype=float)


def _whitened(
    combination: MSMTargets, state: HazardState, inputs: HazardInputs, horizons: Sequence[int]
) -> tuple[Whitening, Callable[[IntArray], FloatArray]]:
    """The whitened Gram matrix of the covariate at ``state``, and that covariate."""
    covariate = combination.covariate(state, inputs, horizons)
    weights = np.asarray(inputs.weights, dtype=float) / inputs.n
    # The triangular factor of each row block carries its part of G.
    factors = []
    for start, end in _row_blocks(inputs.n):
        rows = np.sqrt(weights[start:end])[:, None, None] * covariate(np.arange(start, end))
        factors.append(np.linalg.qr(rows.reshape(-1, rows.shape[-1]), mode="r"))
    stacked = np.vstack(factors)
    return Whitening.of(stacked, np.ones(stacked.shape[0]), 1), covariate


def _coding_bound(
    combination: MSMTargets,
    state: HazardState,
    inputs: HazardInputs,
    horizons: Sequence[int],
    flat: FloatArray,
) -> float:
    r"""A bound on the relative score at ``state`` of every column of every coding.

    :math:`L \sqrt{s^\top G^+ s}` with :math:`G` and the largest leverage :math:`L^2` of the
    covariate at ``state``, as :meth:`~cleverly.fluctuation._basis.FreeBasis.state` has it for
    a point fit.  A small score on the coded columns can arise because an
    intercept hides a rare feature.
    """
    gram, covariate = _whitened(combination, state, inputs, horizons)
    largest = 0.0
    for start, end in _row_blocks(inputs.n):
        rows = covariate(np.arange(start, end)[inputs.weights[start:end] > 0.0])
        leverage = np.square(rows @ gram.transform).sum(axis=-1)
        largest = max(largest, float(np.max(leverage, initial=0.0)))
    return float(np.sqrt(largest) * np.linalg.norm(gram.transform.T @ flat))


class _TermRule:
    r"""A declared stopping rule on a working model's coefficient scores, at every coding at once.

    The coefficients are those of a basis the user codes, so the rule is asked of every
    combination of them (:func:`~cleverly.fluctuation._score.joint_rule_ratio`).  Two matrices
    are built once, at the initial hazards:

    - :math:`G = P_n w \sum_{k,l} h h^\top` over the nodes :math:`k` where the unit is at risk and
      the causes :math:`l`, with :math:`h` the covariate of the scores
      (:meth:`MSMTargets.covariate`).  ``sample_size`` reads it;
    - the walk's metric :math:`C + 10^{-12} t G`, with :math:`C` the covariance of
      :func:`_full_metric` and :math:`t = \operatorname{tr}(G^+ C) / p`.  A recoding of the basis
      carries both terms along and leaves :math:`t` alone, so a walk that stops short of the root
      stops at the same hazards.  A ridge on the raw columns would not.

    Parameters
    ----------
    state : HazardState
        The initial hazards.
    inputs : HazardInputs
        The targeting inputs.
    horizons : sequence of int
        The walk's horizons, counted from one.
    combination : MSMTargets
        The working model.
    curves : FloatArray
        ``(J, p, n)`` the coefficients' cell-centred curves at the initial hazards.
    stop : StopContext
        The units of the rows.
    stopping : {"scaled_var", "sample_size"}
        The rule.
    tol : float
        The fit's tolerance.  A solved equation meets every rule, and solved is a relative
        score of at most ``min(tol, 1e-10)`` in every column of every coding.
    """

    def __init__(
        self,
        state: HazardState,
        inputs: HazardInputs,
        horizons: Sequence[int],
        combination: MSMTargets,
        curves: FloatArray,
        stop: StopContext,
        stopping: str,
        tol: float,
    ) -> None:
        self._combination = combination
        self._stop = stop
        self._stopping = stopping
        self._solved = min(tol, RULE_TOL)
        self.gram, _ = self._whitened(state, inputs, horizons)
        count = curves.shape[-1]
        flat = self.gram.transform.T @ curves.reshape(-1, count)
        spread = flat @ flat.T / count
        ridge = SIGMA_FLOOR * float(np.trace(spread)) / (curves.shape[0] * curves.shape[1])
        self._spread = spread + (ridge or 1.0) * np.eye(spread.shape[0])

    def _whitened(
        self, state: HazardState, inputs: HazardInputs, horizons: Sequence[int]
    ) -> tuple[Whitening, Callable[[IntArray], FloatArray]]:
        return _whitened(self._combination, state, inputs, horizons)

    def _statistic(
        self, state: HazardState, inputs: HazardInputs, horizons: Sequence[int], flat: FloatArray
    ) -> float:
        return _coding_bound(self._combination, state, inputs, horizons, flat)

    def solve(self, flat: FloatArray) -> FloatArray:
        """The metric's generalized inverse times ``flat``."""
        transform = self.gram.transform
        return np.asarray(
            transform @ np.linalg.solve(self._spread, transform.T @ flat), dtype=float
        )

    def judge(
        self,
        state: HazardState,
        inputs: HazardInputs,
        horizons: Sequence[int],
        score: FloatArray,
        scale: FloatArray,
    ) -> tuple[FloatArray, float]:
        """The thresholds of the coefficients and the ratio the rule judges, at ``state``.

        Under unit weights the contributions are those of the reported coefficients, so the
        ratio is against the standard error the fit reports.  Under other weights they are the
        score parts, as in :func:`_rule_state`.
        """
        terms, _ = _score_terms(state, inputs, horizons)
        weights = np.asarray(inputs.weights, dtype=float)
        if _unit_weights(weights, self._stop):
            contributions = np.hstack(
                [
                    self._combination.reported_contributions(
                        terms,
                        *self._combination.project(state, inputs, horizons, j),
                        j,
                        weights,
                    )
                    for j in range(inputs.n_causes)
                ]
            )
        else:
            contributions = self._combination.combine(terms * weights).reshape(-1, inputs.n).T
        thresholds = rule_thresholds(contributions, self._stop, self._stopping)
        if self._stopping == "sample_size":
            thresholds = thresholds * np.sqrt(np.square(self.gram.factor).sum(axis=0))
        flat, transform = score.reshape(-1), self.gram.transform
        span = self._stop.span
        ratio = joint_rule_ratio(
            span * (transform.T @ flat), contributions @ transform, self._stop, self._stopping
        )
        bar = scale.reshape(-1)
        # The relative score is at most the statistic, so it screens the steps that need one.
        if ratio > 1.0 and relative_score(flat, bar) <= self._solved:
            statistic = self._statistic(state, inputs, horizons, flat) / self._solved
            if statistic <= 1.0:
                ratio = statistic
        return np.maximum(thresholds, self._solved * span * bar), ratio


def _metric_solve(metric: FloatArray | _TermRule, flat: FloatArray) -> FloatArray:
    """The inverse of the walk's metric times ``flat``."""
    if isinstance(metric, _TermRule):
        return metric.solve(flat)
    return np.asarray(np.linalg.solve(metric, flat), dtype=float)


def _metric_norm(
    score: FloatArray, sigma: FloatArray, metric: FloatArray | _TermRule | None
) -> float:
    """The walk's score norm: diagonal ``sigma``, or the full ``metric`` when one is set."""
    if metric is None:
        return float(np.sqrt(np.sum(score**2 / sigma)))
    flat = score.reshape(-1)
    return float(np.sqrt(max(float(flat @ _metric_solve(metric, flat)), 0.0)))


def _walk_scores(
    state: HazardState,
    inputs: HazardInputs,
    horizons: Sequence[int],
    combination: MSMTargets | None,
) -> tuple[FloatArray, FloatArray]:
    """The scores and scales the walk targets: of the cells, or of the coefficients."""
    if combination is None:
        return scores(state, inputs, horizons)
    terms, _, rows = _score_parts(state, inputs, horizons)
    score = combination.combine(terms * inputs.weights).mean(axis=-1)
    scale = combination.combine(rows, absolute=True).mean(axis=-1)
    return np.asarray(score, dtype=float), np.asarray(scale, dtype=float)


def walk_curve(
    initial: HazardState,
    inputs: HazardInputs,
    horizons: Sequence[int],
    targets: tuple[tuple[str, str | None, int], ...] | tuple[tuple[str, str | None], ...],
    *,
    step_size: float,
    tol: float,
    max_steps: int = 20_000,
    warn: bool = True,
    stopping: str = "relative",
    stop: StopContext | None = None,
    iterate: str = "last",
    combination: MSMTargets | None = None,
) -> tuple[HazardState, HazardFit]:
    """Walk the universal least favorable submodel over every target (part (b)).

    The walk accepts a step only when the :math:`\\Sigma`-norm of the score does not rise and
    :func:`event_loss` stays within the limit set by the initial hazards (:func:`loss_limit`).
    Under a declared ``stopping`` rule it stops when the largest score over its threshold,
    over every target, is at most one.  With ``combination`` the largest is over every
    combination of the coefficients, and the metric's ridge follows the basis
    (:class:`_TermRule`), so the walk does not depend on how the basis is coded.
    Relative stopping on coefficients requires both the coded relative score and its bound
    across codings to meet ``tol``.
    The trace records the coded score alone.  Under
    ``iterate="best"`` it reports the step ``k >= 1`` with the smallest
    :math:`\\Sigma`-norm, the last of tied steps, which is the last accepted step (finding M5 of
    the bounded-hazard design).  ``converged``, ``failure`` and the rule ratio are judged at the
    reported step.

    Parameters
    ----------
    initial : HazardState
        The initial hazards.
    inputs : HazardInputs
        The targeting inputs.
    horizons : sequence of int
        Every reported horizon, counted from one.
    targets : tuple of tuple
        ``(regimen, cause, horizon)`` of each target, in ``(R, J, H)`` order.
    step_size : float
        The first step length.
    tol : float
        Relative-score tolerance.
    max_steps : int
        The step cap.
    warn : bool
        Whether a walk that stops short raises a ``ConvergenceWarning``.
    stopping : {"relative", "scaled_var", "sample_size"}
        The stopping rule.
    stop : StopContext or None
        The units and the span a declared rule reads.
    iterate : {"last", "best"}
        Which step the walk reports.
    combination : MSMTargets or None, default None
        A working model whose coefficient scores the walk targets in place of the cell
        scores.  ``targets`` then names ``(term, cause)`` of every coefficient.

    Returns
    -------
    tuple
        The targeted state and its record.
    """
    declared = stopping != "relative"
    if declared and stop is None:
        raise ValueError(STOP_CONTEXT_MISSING)
    bounds = inputs.bounds
    # The walk holds the start state only as its first iterate, so a caller that hands it
    # over (``_target``) has it released at the first accepted step.
    state = initial
    del initial
    levels, curves = influence(state, inputs, horizons)
    if inputs.limits is not None:
        levels = state.levels(inputs.q, inputs.weights)[:, :, np.asarray(horizons) - 1]
    if combination is not None:
        # The metric of a coefficient target is its cell-centred curve, and its initial
        # level the coefficients projected from the initial hazards.
        curves = combination.combine(curves)
        levels = np.stack(
            [
                combination.project(state, inputs, horizons, j)[1].beta
                for j in range(inputs.n_causes)
            ]
        )
    if declared and stop is not None and stop.positive is not None and stop.share is not None:
        # The initial metric uses second moments. Undo the full-row weight
        # normalization before squaring, also for the coefficient covariance.
        curves = curves[..., stop.positive] * stop.share
    sigma = np.maximum(np.mean(curves**2, axis=-1), SIGMA_FLOOR)
    metric: FloatArray | _TermRule | None = None
    if combination is not None:
        metric = (
            _TermRule(state, inputs, horizons, combination, curves, stop, stopping, tol)
            if declared and stop is not None
            else _full_metric(curves, sigma)
        )
    score, scale = _walk_scores(state, inputs, horizons, combination)
    first = score.reshape(-1).copy()
    norm = _metric_norm(score, sigma, metric)
    trace = [relative_score(score.reshape(-1), scale.reshape(-1))]
    norms = [norm]
    losses = [walk_loss(state, inputs)]
    limit = _start_limit(state, inputs)
    # Whether a node is bounded, where the recorded walk loss is not the loss of the check.
    tied = state.node_bounds is not None and state.node_bounds.active
    thresholds: FloatArray | None = None
    ratio: float | None = None

    def judged() -> tuple[FloatArray, float]:
        assert stop is not None
        if isinstance(metric, _TermRule):
            return metric.judge(state, inputs, horizons, score, scale)
        return _rule_state(state, inputs, horizons, score, stop, stopping)

    if declared:
        thresholds, ratio = judged()
    best = BestIterate(last_on_ties=True) if iterate == "best" else None

    def verdict(raw: float) -> tuple[bool, float | None]:
        """Whether to stop, and the bound if the relative rule evaluated it."""
        if ratio is not None:
            return bool(ratio <= 1.0), None
        if combination is None:
            return not raw > tol, None
        if not np.isfinite(raw):
            return True, None
        if raw > tol:
            return False, None
        try:
            bound = _coding_bound(combination, state, inputs, horizons, score.reshape(-1))
        except np.linalg.LinAlgError:
            return True, np.inf
        if not np.isfinite(bound):
            return True, np.inf
        return bound <= tol, bound

    dx = float(step_size)
    steps = 0
    stopped, last_bound = verdict(trace[-1])
    while not stopped and steps < max_steps and norm > 0.0:
        if combination is None:
            coefficients = score / sigma / norm
        else:
            assert metric is not None
            gamma = _metric_solve(metric, score.reshape(-1)).reshape(score.shape) / norm
            coefficients = combination.coefficients(gamma)
        # The candidate's logits are written over the step, so the walk holds the state's
        # logits and one candidate array.  A rejected candidate is rebuilt from a new
        # step, as every pass of the loop computes one (X137 part 2c).
        step = direction(state, inputs, horizons, coefficients)
        step *= dx
        candidate = state.moved_into(step, bounds)
        del step
        candidate_score, candidate_scale = _walk_scores(candidate, inputs, horizons, combination)
        candidate_norm = _metric_norm(candidate_score, sigma, metric)
        candidate_loss = np.inf if candidate_norm > norm else event_loss(candidate, inputs)
        if candidate_norm > norm or candidate_loss > limit:
            # A rejected candidate is released before the next is built, so the walk holds
            # two states at a time, not three (X137 part 2b).
            del candidate, candidate_score, candidate_scale
            dx *= 0.5
            if dx < _MIN_STEP:
                break
            continue
        state, score, scale, norm = candidate, candidate_score, candidate_scale, candidate_norm
        steps += 1
        trace.append(relative_score(score.reshape(-1), scale.reshape(-1)))
        norms.append(norm)
        losses.append(walk_loss(state, inputs) if tied else candidate_loss)
        if declared:
            thresholds, ratio = judged()
        if best is not None:
            best.offer(steps, norm, (state, score, scale, thresholds, ratio))
        stopped, last_bound = verdict(trace[-1])
    reported: int | None = None
    if best is not None:
        reported = steps
        if best.state is not None and best.k is not None:
            reported = best.k
            state, score, scale, thresholds, ratio = best.state
    relative = relative_score(score.reshape(-1), scale.reshape(-1))
    stopped, coding_bound = verdict(relative)
    if last_bound == np.inf:
        coding_bound = np.inf
    numerical = (
        ratio is None
        and combination is not None
        and (not np.isfinite(relative) or coding_bound == np.inf)
    )
    converged = stopped and not numerical and (ratio is not None or bool(relative <= tol))
    if not converged and warn:
        if ratio is not None:
            scope = "" if combination is None else ", over every combination of the terms,"
            detail = (
                f"without meeting the {stopping} stopping rule (largest score over its "
                f"threshold{scope} = {ratio:.3g})"
            )
        elif numerical:
            detail = "with a numerical failure in the coefficient score or its coding bound"
        elif coding_bound is not None:
            detail = (
                f"with a coefficient score bound of {coding_bound:.3g} > {tol:g}, although "
                f"the coded relative score is {relative:.3g}"
            )
        else:
            detail = f"with a relative score of {relative:.3g} > {tol:g}"
        _warn(
            f"one-step hazard targeting stopped after {steps} step(s) {detail}. Try a smaller "
            "step_size, or check result.diagnostics for a positivity problem",
            ConvergenceWarning,
            stacklevel=3,
        )
    return state, HazardFit(
        algorithm="one_step",
        targets=targets,
        converged=converged,
        n_iter=steps,
        score_initial=first,
        score=score.reshape(-1),
        score_scale=scale.reshape(-1),
        trace=tuple(trace),
        initial_levels=levels.reshape(-1),
        sigma=sigma.reshape(-1),
        norm_trace=tuple(norms),
        walk_loss_trace=tuple(losses),
        failure=None if converged else _classify(state, inputs, steps, max_steps, max(horizons)),
        tol=tol,
        stopping=stopping,
        thresholds=thresholds,
        rule_ratio=ratio,
        best_iterate=reported,
        outcome_floor=inputs.floor,
        coding_bound=coding_bound,
    )


# ------------------------------------------------------------------ isotonic projection


def project_curves(values: FloatArray) -> FloatArray:
    """Unit-weight isotonic (non-decreasing) regression of each row, in column order.

    Westling, van der Laan and Carone (2020), Section 2.1: on a grid in one dimension the
    projection is the pool-adjacent-violators algorithm.  A row that is already
    non-decreasing comes back bit for bit.

    Parameters
    ----------
    values : FloatArray
        ``(m, H)`` curves over ``H`` ordered horizons.

    Returns
    -------
    FloatArray
        The projected curves.
    """
    from scipy.optimize import isotonic_regression

    array = np.atleast_2d(np.asarray(values, dtype=float))
    out = array.copy()
    for row in range(array.shape[0]):
        if np.all(np.diff(array[row]) >= 0.0):
            continue
        out[row] = isotonic_regression(array[row], increasing=True).x
    return out


# ------------------------------------------------------------------------- the driver


#: The warning of a bounded hazard fit with a cell that its bound excludes.
HAZARD_BOUND_EXCLUDES_DATA = (
    "the declared node bound at node(s) {nodes} excludes the data: {count} cell(s) of a "
    "treatment level and a cause hold no event under a positive lower bound, or an event in "
    "every row at risk. The hazard of such a cell is pinned at the clip of its bound, and "
    "HazardFit.bound_excludes_data lists the cells. Widen node_bounds at those nodes."
)


def clipped_shares(
    hazards: FloatArray, inputs: HazardInputs, floor: OutcomeFloor
) -> tuple[tuple[int, int, float], ...]:
    """The share of initial hazards that the bound clips, at every bounded node and cause.

    At a bounded node the clipped logit keeps the hazard of cause :math:`j` in
    :math:`[l_j + \\delta s_j, l_j + \\upsilon s_j]`, with :math:`(\\delta, \\upsilon)` the
    interval of the walk.  The share counts the
    ``(unit, level)`` initial hazards outside that interval.  A cell held at zero is not
    clipped and is left out of both counts.

    Parameters
    ----------
    hazards : FloatArray
        ``(n, T, L, J)`` initial hazards.
    inputs : HazardInputs
        The targeting inputs of a bounded fit.
    floor : OutcomeFloor
        The interval of the walk.

    Returns
    -------
    tuple of tuple
        ``(node, cause index, share)`` with the node counted from one, in node then cause
        order.  Empty when no node is bounded.
    """
    bounds = inputs.node_bounds
    if bounds is None or not bounds.active:
        return ()
    out: list[tuple[int, int, float]] = []
    for k in np.flatnonzero(bounds.bounded):
        for j in range(inputs.n_causes):
            lower = bounds.lower[k, j] + floor.lower * bounds.scale[k, j]
            upper = bounds.lower[k, j] + floor.upper * bounds.scale[k, j]
            values = np.asarray(hazards[:, k, :, j], dtype=float)
            held = inputs.empty[k, :, j]
            # A slot state reads the hold of each slot's cell key.
            if inputs.cells is None:
                counted = ~np.broadcast_to(held[None, :], values.shape)
            elif inputs.cells.ndim == 3:
                counted = ~held[inputs.cells[:, k, :]]
            else:
                counted = ~held[inputs.cells]
            outside = counted & ((values < lower) | (values > upper))
            total = int(np.count_nonzero(counted))
            share = float(np.count_nonzero(outside)) / total if total else 0.0
            out.append((int(k) + 1, j, share))
    return tuple(out)


def limit_exclusions(
    limits: HazardLimits,
    bounds: HazardBounds,
    horizons: Sequence[int],
    existing: tuple[tuple[int, int, int], ...],
) -> tuple[tuple[int, int, int], ...]:
    """Add exclusions across levels. Negative keys identify regimens in report order."""
    cells = list(existing)
    for r, j, h in np.argwhere(limits.excluded[:, :, np.asarray(horizons) - 1]):
        t = horizons[h]
        if limits.zero[r, j, t - 1]:
            nodes = np.flatnonzero(bounds.lower[:t, j] > 0)
        else:
            k = int(np.argmax(limits.one[r, j, :t]))
            nodes = (
                np.array([k])
                if bounds.lower[k, j] + bounds.scale[k, j] < 1
                else np.flatnonzero(np.any(np.delete(bounds.lower[: k + 1], j, axis=1) > 0, axis=1))
            )
        for node in nodes:
            cell = (int(node) + 1, -int(r) - 1, int(j))
            if not any(a == cell[0] and c == j and (b >= 0 or b == cell[1]) for a, b, c in cells):
                cells.append(cell)
    return tuple(cells)


def _bounded_records(
    reports: dict[int, tuple[_Report, HazardFit]],
    hazards: FloatArray,
    inputs: HazardInputs,
    data: LongitudinalData,
) -> dict[int, tuple[_Report, HazardFit]]:
    """Stamp the clipped shares and the excluded cells on every record, and warn once.

    Each record reads the interval of its own walk.
    """
    excluded: tuple[tuple[int, int, int], ...] = ()
    if inputs.excluded is not None:
        excluded = tuple(
            (int(k) + 1, int(level), int(j)) for k, level, j in np.argwhere(inputs.excluded)
        )
    if inputs.limits is not None and inputs.node_bounds is not None:
        excluded = limit_exclusions(inputs.limits, inputs.node_bounds, tuple(reports), excluded)
    if excluded:
        grid = data.time_grid
        nodes = sorted({cell[0] for cell in excluded})
        named = ", ".join(f"{grid[k - 1] if grid is not None else k:g}" for k in nodes)
        _warn(
            HAZARD_BOUND_EXCLUDES_DATA.format(nodes=named, count=len(excluded)),
            ConvergenceWarning,
            stacklevel=3,
        )
    stamped: dict[int, HazardFit] = {}
    out: dict[int, tuple[_Report, HazardFit]] = {}
    for t, (report, record) in reports.items():
        if id(record) not in stamped:
            assert record.outcome_floor is not None
            stamped[id(record)] = replace(
                record,
                bound_excludes_data=excluded,
                share_clipped=clipped_shares(hazards, inputs, record.outcome_floor),
            )
        out[t] = (report, stamped[id(record)])
    return out


def target_regimens(
    data: LongitudinalData,
    plans: Sequence[Plan],
    initial: InitialHazards,
    cumulative: list[FloatArray],
    observed_cumulative: ObservedCumulative,
    *,
    horizons: Sequence[int],
    algorithm: HazardAlgorithm,
    alpha: float | str,
    max_iter: int,
    tol: float,
    step_size: float,
    node_bounds: HazardBounds | None = None,
    stopping: str = "relative",
    stop: StopContext | None = None,
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
    trimmed: TrimmedWeights | None = None,
    unbounded: list[FloatArray],
) -> dict[tuple[str, str | None, int], RegimenFit]:
    """Target the hazards and report one fit per regimen, cause and horizon.

    At a bounded node the initial hazards are clipped into the bound, and every record holds
    the clipped share and the cells the bound excludes.  A fit with such a cell warns once.

    Parameters
    ----------
    data : LongitudinalData
        A survival panel of a held design.
    plans : sequence of Plan
        The regimens' plans, in report order.
    initial : InitialHazards
        The initial hazards from :func:`fit_hazards`.
    cumulative : list of FloatArray
        One ``(n, T)`` bounded :math:`g G_k` per treatment level.  The list is handed over:
        it is emptied once the targeting inputs are built, so a caller that holds no other
        reference has the columns released before the walk.
    observed_cumulative : tuple of FloatArray
        The raw and bounded ``(n, T)`` :math:`g G_k` at each unit's observed level,
        for the diagnostics.
    horizons : sequence of int
        The reported horizons, counted from one.
    algorithm : {"per_horizon", "one_step"}
        The targeting algorithm.
    alpha : float or "auto"
        The probability bound.
    max_iter : int
        Outer iterations per horizon of a per-horizon fit.
    tol : float
        Relative-score tolerance.
    step_size : float
        The first step of a one-step walk.
    node_bounds : HazardBounds or None
        The bounded nodes, from :func:`hazard_bounds`.
    stopping : {"relative", "scaled_var", "sample_size"}
        The stopping rule of both algorithms.
    stop : StopContext or None
        The units and the span a declared rule reads.
    step_bound : float or None
        The longest per-horizon step in :math:`\\epsilon`.  The caller refuses it beside
        the one-step walk.
    step_search : bool
        Whether a bounded step searches its length.
    iterate : {"last", "best"}
        Which iterate each algorithm reports.
    trimmed : TrimmedWeights or None
        The trimmed clever weights of a fit with ``ratio_trim=``, from
        :func:`trimmed_weights`, ``None`` when the trim moves no weight.
    unbounded : list of FloatArray
        The columns of ``cumulative`` before ``g_bounds``, handed over in the same way.  Their
        reciprocals are kept only on a fit with a held cell.

    Returns
    -------
    dict
        One :class:`~cleverly.longitudinal.sequential.RegimenFit` per
        ``(regimen, cause, horizon)``, regimen-outer, then cause, then horizon.
    """
    inputs = hazard_inputs(data, plans, cumulative, alpha=alpha, node_bounds=node_bounds)
    # The inputs hold the reciprocals; nothing below reads the columns (X137 part 2c).
    cumulative.clear()
    if inputs.empty.any() or inputs.full.any():
        raw = np.stack(unbounded, axis=2)
        reciprocal = np.full(raw.shape, np.inf)
        np.divide(1.0, raw, out=reciprocal, where=raw > 0.0)
        inputs = replace(inputs, unbounded=reciprocal)
        del raw, reciprocal
    unbounded.clear()
    if trimmed is not None:
        inputs = replace(inputs, weight=trimmed.weight)
    inputs = inputs.with_limits()
    horizons = tuple(horizons)
    floors = hazard_floors(alpha, inputs, initial.hazards, horizons)
    inputs = replace(inputs, floor=walk_floor(floors, inputs, initial.hazards))
    if inputs.multinode:
        empty, full = inputs.held_cells()
        start = HazardState.from_hazards(
            inputs.share_copies(initial.hazards), inputs.bounds, empty, full, node_bounds
        )
    else:
        start = HazardState.from_hazards(
            initial.hazards, inputs.bounds, inputs.empty, inputs.full, node_bounds
        )
    # Handed over in a list that ``_target`` empties, so the walk holds the only reference
    # and the start state is released at its first accepted step.
    handoff = [start]
    del start
    reports = _target(
        data,
        [plan.label for plan in plans],
        handoff,
        inputs,
        floors,
        share=_fit_share(inputs, observed_cumulative, trimmed),
        algorithm=algorithm,
        max_iter=max_iter,
        tol=tol,
        step_size=step_size,
        stopping=stopping,
        stop=stop,
        step_bound=step_bound,
        step_search=step_search,
        iterate=iterate,
    )
    if inputs.node_bounds is not None:
        reports = _bounded_records(reports, initial.hazards, inputs, data)
    return _cell_fits(
        data,
        plans,
        inputs,
        reports,
        horizons,
        observed_cumulative,
        initial=initial.hazards,
        trimmed=trimmed,
    )


def _bound_state(state: HazardState, inputs: HazardInputs, r: int, j: int, t: int) -> HazardState:
    """Set every slot, including the observed residual slot, to the declared endpoint."""
    assert inputs.limits is not None and inputs.node_bounds is not None
    logits = state.logits.copy()
    full = np.zeros(logits.shape[:-1], dtype=bool)
    if state.full is not None:
        full[:] = state.full
    if inputs.limits.zero[r, j, t - 1]:
        logits[:, :t, :, j] = -np.inf
        # An assigned slot can be full entirely from non-followers of this cause.
        # Removing its last nonzero hazard also removes its full-cell constraint.
        full[:, :t] &= np.isfinite(logits[:, :t]).any(axis=-1)
    else:
        followers = inputs.follows(r)[:, :t]
        nodes = followers.any(axis=0) & np.all(~followers | (inputs.events[:, :t, j] > 0), axis=0)
        for k in np.flatnonzero(nodes):
            logits[:, k] = -np.inf
            # A bounded node uses expit. A free one uses the full-cell softmax.
            bounded = inputs.node_bounds.bounded[k]
            logits[:, k, :, j] = np.log(np.finfo(float).max) if bounded else 0.0
            full[:, k] = not bounded
    return HazardState(logits, full, inputs.node_bounds)


def _target(
    data: LongitudinalData,
    labels: Sequence[str],
    handoff: list[HazardState],
    inputs: HazardInputs,
    floors: Mapping[int, OutcomeFloor],
    *,
    share: FloatArray | None,
    algorithm: HazardAlgorithm,
    max_iter: int,
    tol: float,
    step_size: float,
    stopping: str,
    stop: StopContext | None,
    step_bound: float | None,
    step_search: bool,
    iterate: str,
) -> dict[int, tuple[_Report, HazardFit]]:
    """One walk over every horizon, or one per-horizon fit per horizon, by horizon.

    Each report holds the targeted state's levels and influence curves, from
    :func:`influence` over every horizon, and not the state: a per-horizon fit keeps only its
    own horizon's slice, so the targeted states of earlier horizons are released as the loop
    moves on rather than held until every horizon is solved.  With ``share``
    (:func:`_fit_share`) a report also holds the omitted curves of the same state.

    ``floors`` holds the reported horizons with the interval of each one's own walk.  The
    start is built at the widest of them, the interval of ``inputs``, and a per-horizon fit
    clips it again into its own.
    """
    horizons = tuple(floors)
    causes: tuple[str | None, ...] = data.cause_labels or (None,)
    reports: dict[int, tuple[_Report, HazardFit]] = {}
    previous: dict[tuple[int, int], HazardState] = {}

    def report_limits(
        state: HazardState,
        record: HazardFit,
        levels: FloatArray,
        curves: FloatArray,
        times: Sequence[int],
    ) -> HazardFit:
        limits = inputs.limits
        assert limits is not None
        entries = []
        for r, label in enumerate(labels):
            for j, cause in enumerate(causes):
                for t in times:
                    if not (limits.zero[r, j, t - 1] or limits.one[r, j, t - 1]):
                        if limits.one[r, j, t:].any() and limits.excluded[r, j, t:].any():
                            previous[r, j] = state
                        continue
                    entries.append((label, cause, t, int(limits.one[r, j, t - 1])))
                    if limits.excluded[r, j, t - 1]:
                        source = previous.get((r, j), state) if limits.one[r, j, t - 1] else state
                        endpoint = _bound_state(source, inputs, r, j, t)
                        values, eif = influence(endpoint, replace(inputs, limits=None), (t,))
                        h = horizons.index(t)
                        levels[r, j, h] = values[r, j, 0]
                        curves[r, j, h] = eif[r, j, 0]
        return replace(record, limit_targets=tuple(entries))

    if algorithm == "one_step":
        targets = tuple((label, cause, t) for label in labels for cause in causes for t in horizons)
        state, record = walk_curve(
            handoff.pop(),
            inputs,
            horizons,
            targets,
            step_size=step_size,
            tol=tol,
            stopping=stopping,
            stop=stop,
            iterate=iterate,
        )
        levels, curves = influence(state, inputs, horizons)
        if inputs.limits is not None:
            record = report_limits(state, record, levels, curves, horizons)
        omitted = omitted_curves(state, inputs, horizons, share)
        pieces = _node_scores(state, inputs, horizons)
        cells = _reported_cells(state, inputs, horizons)
        del state
        columns = {t: h for h, t in enumerate(horizons)}
        shared = (_Report(levels, curves, omitted, columns, cells, pieces), record)
        return dict.fromkeys(horizons, shared)
    start = handoff.pop()
    for t in horizons:
        targets = tuple((label, cause, t) for label in labels for cause in causes)
        own_inputs = replace(inputs, floor=floors[t])
        state, record = solve_per_horizon(
            start.reclipped(own_inputs.bounds),
            own_inputs,
            t,
            targets,
            max_iter=max_iter,
            tol=tol,
            stopping=stopping,
            stop=stop,
            step_bound=step_bound,
            step_search=step_search,
            iterate=iterate,
        )
        levels, curves = influence(state, inputs, horizons)
        if inputs.limits is not None:
            record = report_limits(state, record, levels, curves, (t,))
        omitted = omitted_curves(state, inputs, (t,), share)
        pieces = _node_scores(state, inputs, (t,))
        cells = _reported_cells(state, inputs, (t,))
        del state
        h = horizons.index(t)
        own = _Report(
            levels[:, :, h : h + 1].copy(),
            curves[:, :, h : h + 1].copy(),
            omitted,
            {t: 0},
            cells,
            pieces,
        )
        del levels, curves
        reports[t] = (own, record)
    return reports


class _Report(NamedTuple):
    """The levels and influence curves of one targeted state, by reported horizon.

    ``levels`` is ``(R, J, K)``, ``curves`` and ``omitted`` (:func:`omitted_curves`) are
    ``(R, J, K, n)``, with ``omitted`` ``None`` when the bound clips no row.  ``column`` maps a
    horizon to its index ``k`` along the third axis: every horizon of a one-step walk, whose
    one state serves them all, or the one horizon a per-horizon fit solved.  ``cells`` holds the
    held cells of each regimen and horizon (:func:`_reported_cells`).  ``residuals`` holds the
    final score brackets by horizon, shared across plans for a single treatment node.
    """

    levels: FloatArray
    curves: FloatArray
    omitted: FloatArray | None
    column: dict[int, int]
    cells: dict[tuple[int, int], tuple[BoundaryCell, ...]]
    residuals: tuple[tuple[FloatArray, ...], ...] = ()


def _node_scores(
    state: HazardState, inputs: HazardInputs, horizons: Sequence[int]
) -> tuple[tuple[FloatArray, ...], ...]:
    """Fill the final score brackets by row block, sharing a held arm across plans."""
    count = inputs.n_regimens if inputs.multinode else 1
    pieces = tuple(
        tuple(np.empty((inputs.n, t, inputs.n_causes)) for _ in range(count)) for t in horizons
    )
    for start, stop in _row_blocks(inputs.n):
        block = state.block(start, stop)
        design = inputs.block(start, stop)
        obs = _observed(block, design)
        for t, rows in zip(horizons, pieces, strict=True):
            if design.observed_match is None:
                tail = _per_survivor(
                    obs.incidence[:, t - 1 : t] - obs.incidence[:, :t], obs.survival[:, :t, None]
                )
                rows[0][start:stop] = obs.residual[:, :t] - tail * obs.total[:, :t, None]
                continue
            tail = _per_survivor(
                block.incidence[:, t - 1 : t] - block.incidence[:, :t],
                block.survival[:, :t, :, None],
            )
            for r, q in enumerate(design.q):
                w = (
                    design.carried(r)[:, :t]
                    if design.weight is not None
                    else q[:, None, :] * design.observed_match[:, :t] * design.inverse[:, :t]
                )
                total = w.sum(axis=2)
                average = np.einsum("nku,nkuj->nkj", w, tail)
                average /= np.where(total > 0, total, 1.0)[:, :, None]
                rows[r][start:stop] = obs.residual[:, :t] - average * obs.total[:, :t, None]
        del block, obs, tail
    return pieces


def _reported_cells(
    state: HazardState | None, inputs: HazardInputs, horizons: Sequence[int]
) -> dict[tuple[int, int], tuple[BoundaryCell, ...]]:
    """The held cells of each regimen up to each horizon, with their order and mass.

    Built where the reported state is at hand, so that no report keeps it.  The cells of the last
    horizon serve the earlier ones, so horizons of one state share their arrays.  Without a
    ``state`` the cells carry no order and no mass, as for a working model, which takes no
    supplement.
    """
    out = {}
    held = bool(inputs.empty.any() or inputs.full.any())
    survival = state.survival if held and state is not None else None
    for r in range(inputs.n_regimens):
        cells = inputs.boundary_cells(r, max(horizons), survival) if held else ()
        for t in horizons:
            out[r, t] = tuple(cell for cell in cells if cell.time <= t)
    return out


def _fit_share(
    inputs: HazardInputs, observed: ObservedCumulative, trimmed: TrimmedWeights | None
) -> FloatArray | None:
    """:func:`excess_share` of a fit, ``None`` when the bound clips no row at risk.

    ``(n, T)``, or ``(R, n, T)`` under a trim, whose implied mechanism is each regimen's own.
    """
    if trimmed is None:
        share = excess_share(*observed)
    else:
        share = np.stack(
            [
                excess_share(*_trimmed_observed(inputs, trimmed, r, observed))
                for r in range(inputs.n_regimens)
            ]
        )
    return share if bool(np.any(share * inputs.at_risk)) else None


def target_mtp(
    data: LongitudinalData,
    plan: Plan,
    initial: InitialHazards,
    inputs: HazardInputs,
    observed_cumulative: ObservedCumulative,
    *,
    node_ratio: FloatArray | None,
    horizons: Sequence[int],
    alpha: float | str,
    algorithm: HazardAlgorithm,
    max_iter: int,
    tol: float,
    step_size: float,
    stopping: str = "relative",
    stop: StopContext | None = None,
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
) -> dict[tuple[str, str | None, int], RegimenFit]:
    r"""Target one modified treatment policy regimen by its own weighted walk.

    The clever covariate is :math:`\kappa_{j,t}(k, a, W)` at every slot and the loss of node
    :math:`k` is weighted by :math:`\omega_k = w\, r(A, W) / G_k(A, W)` at the observed
    treatment (:func:`mtp_inputs`), so a walk that solves the weighted scores solves the
    efficient influence function of
    :math:`\psi_{d,j}(t) = E \sum_b p_b F_j(t \mid d_b(A, W), W)` (Díaz Muñoz and van der
    Laan 2012, Result 1, with the chain rule), and the plug-in mixes the branch slots.  Every
    horizon and cause of the regimen share the walk, so its curve is monotone.

    Parameters
    ----------
    data : LongitudinalData
        A survival panel of a held design.
    plan : Plan
        The policy's plan, with its ratio numerator attached.
    initial : InitialHazards
        The initial hazards from :func:`fit_hazards`.
    inputs : HazardInputs
        The policy's weighted inputs from :func:`mtp_inputs`.
    observed_cumulative : tuple of FloatArray
        The raw and bounded ``(n, T)`` cumulative mechanism of the plan, for the
        diagnostics.
    node_ratio : FloatArray or None
        The plan's raw per-node ratio, for the diagnostics.
    horizons : sequence of int
        The reported horizons, counted from one.
    alpha : float or "auto"
        The probability bound.
    algorithm : {"per_horizon", "one_step"}
        The targeting algorithm.
    max_iter : int
        Outer iterations per horizon of a per-horizon fit.
    tol : float
        Relative-score tolerance.
    step_size : float
        The first step of a one-step walk.
    stopping : {"relative", "scaled_var", "sample_size"}
        The stopping rule.
    stop : StopContext or None
        The units and the span a declared rule reads.
    step_bound : float or None
        The longest per-horizon step in :math:`\epsilon`.
    step_search : bool
        Whether a bounded step searches its length.
    iterate : {"last", "best"}
        Which iterate each algorithm reports.

    Returns
    -------
    dict
        One :class:`~cleverly.longitudinal.sequential.RegimenFit` per ``(regimen, cause,
        horizon)``, cause-outer, then horizon.
    """
    inputs = inputs.with_limits()
    hazards = initial.hazards if inputs.cells is None else initial.slots[plan.label]
    empty, full = inputs.held_cells()
    horizons = tuple(horizons)
    floors = hazard_floors(alpha, inputs, hazards, horizons, drawn=plan.drawn_probability(data))
    inputs = replace(inputs, floor=walk_floor(floors, inputs, hazards))
    start = HazardState.from_hazards(hazards, inputs.bounds, empty, full, inputs.node_bounds)
    handoff = [start]
    del start
    reports = _target(
        data,
        [plan.label],
        handoff,
        inputs,
        floors,
        share=_fit_share(inputs, observed_cumulative, None),
        algorithm=algorithm,
        max_iter=max_iter,
        tol=tol,
        step_size=step_size,
        stopping=stopping,
        stop=stop,
        step_bound=step_bound,
        step_search=step_search,
        iterate=iterate,
    )
    if inputs.node_bounds is not None:
        reports = _bounded_records(reports, hazards, inputs, data)
    return _cell_fits(
        data,
        [plan],
        inputs,
        reports,
        horizons,
        observed_cumulative,
        initial=hazards,
        numerator=plan.cumulative_numerator(data),
        node_ratio=node_ratio,
    )


def _initial_predictions(
    data: LongitudinalData, inputs: HazardInputs, initial: FloatArray, r: int, t: int, j: int
) -> list[FloatArray]:
    """Risk given survival to the decision and the level assigned there.

    At a path node average only over future draws, conditional on the observed
    prefix before the node and on the group's level at the node itself.
    """
    predictions = []
    risk = np.zeros_like(initial[:, 0, :, j])
    for k in reversed(range(t)):
        hazards = initial[:, k]
        risk = hazards[:, :, j] + (1.0 - hazards.sum(axis=2)) * risk
        if inputs.observed_match is None:
            # After a held decision the arm is known. For continuous policies
            # only the observed slot contributes to the follower cuts.
            if k == 0 and inputs.cells is None:
                predictions.append(risk)
            else:
                predictions.append(risk[np.arange(inputs.n), inputs.observed, None])
            continue
        weights = inputs.q[r]
        if k:
            weights = weights * inputs.observed_match[:, k - 1]
        levels = np.column_stack([path[:, k] for path in inputs._paths])
        prediction = np.zeros((inputs.n, len(data.treatment_levels[k])))
        for a in range(prediction.shape[1]):
            selected = weights * (levels == a)
            mass = selected.sum(axis=1)
            np.divide((selected * risk).sum(axis=1), mass, out=prediction[:, a], where=mass > 0)
        predictions.append(prediction)
    return predictions[::-1]


def _plan_predictions(
    data: LongitudinalData,
    inputs: HazardInputs,
    initial: FloatArray,
    r: int,
    horizons: tuple[int, ...],
) -> dict[tuple[int, int], list[FloatArray]]:
    """Recover the clipped starting hazards from the fit in row blocks after the walk."""
    predictions: dict[tuple[int, int], list[FloatArray]] = {}
    for start, stop in _row_blocks(inputs.n):
        design = inputs.block(start, stop)
        empty, full = design.held_cells()
        state = HazardState.from_hazards(
            design.share_copies(initial[start:stop]), design.bounds, empty, full, design.node_bounds
        )
        hazards = state.hazards
        del state
        for j in range(inputs.n_causes):
            for t in horizons:
                rows = _initial_predictions(data, design, hazards, r, t, j)
                if stop - start == inputs.n:
                    predictions[j, t] = rows
                else:
                    if not start:
                        predictions[j, t] = [np.empty((inputs.n, x.shape[1])) for x in rows]
                    for values, part in zip(predictions[j, t], rows, strict=True):
                        values[start:stop] = part
        del hazards
    return predictions


def _limit_cells(
    inputs: HazardInputs, r: int, j: int, t: int, cells: tuple[BoundaryCell, ...]
) -> tuple[BoundaryCell, ...]:
    """Preserve held cells wherever they account for the follower limit."""
    limits = inputs.limits
    assert limits is not None
    if limits.excluded[r, j, t - 1]:
        return ()
    one = limits.one[r, j, t - 1]
    if not (one or limits.zero[r, j, t - 1]):
        return cells
    followers = inputs.follows(r)
    result = []
    for k in range(t):
        rows = followers[:, k]
        existing = [cell for cell in cells if cell.time == k + 1]
        if not rows.any() or (one and not np.all(inputs.events[rows, k, j])):
            result.extend(existing)
            continue
        if inputs.observed_cells is not None:
            keys = inputs.observed_cells[rows, k]
        elif inputs.cells is not None:
            keys = inputs.cells[rows, 0]
        else:
            keys = inputs.observed[rows]
        # A full cell alone holds only the sum over causes. A competing cause
        # seen among non-followers can still leave the split free.
        held = (
            inputs.full[k, keys] & (inputs.empty[k, keys].sum(axis=1) == inputs.n_causes - 1)
            if one
            else inputs.empty[k, keys, j]
        )
        if held.all():
            result.extend(existing)
        else:
            result.append(BoundaryCell(k + 1, rows, float(one)))
    return tuple(result)


def _cell_fits(
    data: LongitudinalData,
    plans: Sequence[Plan],
    inputs: HazardInputs,
    reports: dict[int, tuple[_Report, HazardFit]],
    horizons: tuple[int, ...],
    observed_cumulative: ObservedCumulative,
    *,
    initial: FloatArray | None = None,
    numerator: FloatArray | None = None,
    node_ratio: FloatArray | None = None,
    trimmed: TrimmedWeights | None = None,
) -> dict[tuple[str, str | None, int], RegimenFit]:
    """One :class:`RegimenFit` per regimen, cause and horizon, at each horizon's report.

    A modified treatment policy's fit also files the plan's cumulative ratio numerator and
    its raw per-node ratio, as the iterated-mean fit of the plan does.  On a trimmed fit the
    clever weight is the trimmed one, and each regimen's cumulative mechanism is the one its
    trimmed ratio implies at the observed level or path (:func:`_trimmed_observed`).
    """
    causes: tuple[str | None, ...] = data.cause_labels or (None,)
    if inputs.multinode:
        # The weight of each unit's observed residual: the sum over the slots that carry its
        # observed prefix.
        carried = inputs.path_weight()
    elif inputs.weight is not None:
        weighted = inputs.weight_observed()
    else:
        inverse = inputs.inverse_observed()
        q = inputs.q_observed()
    out: dict[tuple[str, str | None, int], RegimenFit] = {}
    by_target: dict[tuple[int, int], list[FloatArray]] = {}
    for r, plan in enumerate(plans):
        if initial is not None and (r == 0 or inputs.multinode):
            by_target = _plan_predictions(data, inputs, initial, r, horizons)
        # One read-only clever weight per regimen: every cause and horizon reads the same
        # base, and each record keeps the view of its nodes up to the horizon.
        if inputs.multinode:
            base = frozen(np.array(carried[r], dtype=float))
        elif inputs.weight is not None:
            base = frozen(np.where(inputs.at_risk, weighted[r], 0.0))
        else:
            base = frozen(np.where(inputs.at_risk, q[r][:, None] * inverse, 0.0))
        # A policy node keeps the rows whose observed arm the policy can draw, which the
        # at-risk positivity check reads; the support is the plan's, not the numerator's.
        support = plan.support(data) if plan.has_policy else None
        own = (
            observed_cumulative
            if trimmed is None
            else _trimmed_observed(inputs, trimmed, r, observed_cumulative)
        )
        unbounded, bounded = own
        for j, cause in enumerate(causes):
            for t in horizons:
                report, record = reports[t]
                levels, curves = report.levels, report.curves
                h = report.column[t]
                clever = base[:, :t]
                predictions = by_target.get((j, t), [])
                residuals: list[FloatArray] = []
                if report.residuals:
                    scores = report.residuals[h][r if inputs.multinode else 0]
                    residuals = [scores[:, k, j] for k in range(t)]
                cells = report.cells[r, t]
                nodes = inputs.constant_nodes(r, t)
                excluded = False
                if inputs.limits is not None:
                    excluded = bool(inputs.limits.excluded[r, j, t - 1])
                    cells = _limit_cells(inputs, r, j, t, cells)
                    if inputs.limits.zero[r, j, t - 1] or inputs.limits.one[r, j, t - 1]:
                        # The interval is withheld at a limit. Its diagnostic standard error
                        # keeps the binomial part alone, as on an iterated-mean fit at 0 or 1.
                        cells = tuple(cell._replace(order=None, mass=None) for cell in cells)
                    nodes = tuple(sorted({cell.time for cell in cells}))
                out[(plan.label, cause, t)] = RegimenFit(
                    regimen=plan.regimen,
                    psi_scaled=float(levels[r, j, h]),
                    influence_curve_scaled=np.asarray(curves[r, j, h], dtype=float),
                    horizon=t,
                    cause=cause,
                    steps=(),
                    cumulative_unbounded=unbounded,
                    cumulative=bounded,
                    assignment=np.asarray(plan.values),
                    obs_weights=np.asarray(data.weights, dtype=float),
                    policy=plan.policy,
                    hazard=record,
                    _hazard_predictions=tuple(predictions),
                    _hazard_residuals=tuple(residuals),
                    hazard_clever=clever,
                    hazard_constant_nodes=nodes,
                    hazard_boundary=cells,
                    hazard_limit_excluded=excluded,
                    cumulative_numerator=numerator,
                    node_ratio=node_ratio,
                    at_risk_support=support,
                    omitted_curve_scaled=filed_omitted(
                        None if report.omitted is None else report.omitted[r, j, h],
                        clever,
                        own,
                        data.weights,
                    ),
                )
    return out


def _trimmed_observed(
    inputs: HazardInputs,
    trimmed: TrimmedWeights,
    regimen: int,
    shared: ObservedCumulative,
) -> ObservedCumulative:
    """The raw and bounded ``(n, T)`` cumulative mechanism of one regimen of a trimmed fit.

    Where the trim moved the cell of the observed level, or of a slot of the regimen that
    carries the observed prefix, it is the implied cumulative of that cell and its bound;
    every slot of one prefix class has the same implied cumulative, since it reads the
    prefix alone.  Elsewhere it is the shared observed pair of the untrimmed fit.
    """
    rows = inputs.rows
    if inputs.multinode:
        assert inputs.observed_match is not None and trimmed.owner is not None
        own = inputs.observed_match & (trimmed.owner == regimen)[None, None, :]
        slot = np.argmax(own, axis=2)
        carried = own.any(axis=2)
        nodes = np.arange(inputs.n_times)[None, :]
        moved = carried & trimmed.moved[regimen][rows[:, None], nodes, slot]
        implied = trimmed.implied[regimen][rows[:, None], nodes, slot]
        bounded = trimmed.bounded[regimen][rows[:, None], nodes, slot]
    else:
        moved = trimmed.moved[regimen][rows, :, inputs.observed]
        implied = trimmed.implied[regimen][rows, :, inputs.observed]
        bounded = trimmed.bounded[regimen][rows, :, inputs.observed]
    return (
        np.where(moved, implied, shared[0]),
        np.where(moved, bounded, shared[1]),
    )


def trimmed_weights(
    data: LongitudinalData,
    plans: Sequence[Plan],
    slots: Sequence[Plan],
    mechanism: Mechanism,
    g_bounds: tuple[float, float],
) -> TrimmedWeights | None:
    """The trimmed clever weights of a hazard fit with ``ratio_trim=``, or ``None``.

    The regimens' masses are :func:`regimen_weights` on a held design and the path masses of
    :func:`path_slots` on a design with a treatment at several nodes, where each slot also
    names its regimen.

    Parameters
    ----------
    data : LongitudinalData
        A survival panel of a held design or of a treatment at several nodes.
    plans : sequence of Plan
        The regimens' plans, in report order.
    slots : sequence of Plan
        The level plans, or the path slots' plans.
    mechanism : Mechanism
        The fitted mechanism, with the trims attached.
    g_bounds : tuple of float
        The cumulative bounds.

    Returns
    -------
    TrimmedWeights or None
        The weights of :func:`~cleverly.longitudinal.ratio_trim.trimmed_level_weights`, or
        ``None`` when no regimen has a trim or the trim moves no weight at any level or slot,
        so that such a fit keeps the untrimmed arithmetic.
    """
    if not any(plan.label in mechanism.ratio_trims for plan in plans):
        return None
    if is_multinode(data):
        paths = path_slots(data, plans, capped=False)
        q, owner = paths.q, paths.owner
    else:
        q, owner = regimen_weights(data, plans), None
    trimmed = trimmed_level_weights(data, plans, slots, mechanism, g_bounds, q=q, owner=owner)
    return trimmed if trimmed.moved.any() else None


def target_hazard_msm(
    data: LongitudinalData,
    plans: Sequence[Plan],
    initial: InitialHazards,
    cumulative: Sequence[FloatArray],
    observed_cumulative: ObservedCumulative,
    model: RegimenMSM,
    *,
    horizons: Sequence[int],
    alpha: float | str,
    tol: float,
    step_size: float,
    stopping: str = "relative",
    stop: StopContext | None = None,
    iterate: str = "last",
    max_steps: int = 20_000,
    trimmed: TrimmedWeights | None = None,
    cross_fitted: bool,
) -> tuple[dict[tuple[str, str | None, int], RegimenFit], tuple[MSMRegimenFit, ...]]:
    r"""Target the coefficient scores of a working model, and project each cause's curve.

    One walk of :func:`walk_curve` moves the hazards along the coefficient scores
    :math:`P_n\, w \sum_c h\varphi\, D^{(1)}_{c,j}` of every cause together
    (:class:`MSMTargets`).  At the targeted hazards each cause's plug-ins
    :math:`\Psi^*_{c,j}(W_i)` are projected by :func:`cleverly.msm.solve_projection`, and
    the coefficients' influence curve is

    .. math::

        D^*_\beta = M^{-1} \sum_c h\varphi\, w\,
            \big[D^{(1)}_{c,j} + \Psi^*_{c,j}(W) - m(c, V; \hat\beta)\big],

    the curve of :func:`~cleverly.longitudinal.msm.fit_regimens_msm` with the cell
    residual replaced by the hazard part of the cell's curve (Rosenblum and van der Laan
    2010, (17)).  A hazard fit has no outcome scaler, so the plug-ins enter raw.

    Parameters
    ----------
    data : LongitudinalData
        A survival panel of a held design.
    plans : sequence of Plan
        The regimens' plans, in report order.
    initial : InitialHazards
        The initial hazards from :func:`fit_hazards`.
    cumulative : sequence of FloatArray
        One ``(n, T)`` bounded :math:`g G_k` per treatment level.
    observed_cumulative : tuple of FloatArray
        The raw and bounded ``(n, T)`` :math:`g G_k` at each unit's observed level.
    model : RegimenMSM
        The working model, evaluated at every ``(regimen, horizon)`` cell.
    horizons : sequence of int
        The reported horizons, counted from one.
    alpha : float or "auto"
        The probability bound.
    tol : float
        Relative-score tolerance.
    step_size : float
        The first step of the walk.
    stopping : {"relative", "scaled_var", "sample_size"}
        The stopping rule.
    stop : StopContext or None
        The units and the span a declared rule reads.
    iterate : {"last", "best"}
        Which step the walk reports.
    max_steps : int
        The step cap of the walk.
    trimmed : TrimmedWeights or None
        The trimmed clever weights of a fit with ``ratio_trim=``, from
        :func:`trimmed_weights`, ``None`` when the trim moves no weight.
    cross_fitted : bool
        Whether the initial hazards are out of fold.

    Returns
    -------
    tuple
        One :class:`~cleverly.longitudinal.sequential.RegimenFit` per regimen, cause and
        horizon, for the diagnostics, and one
        :class:`~cleverly.longitudinal.msm.MSMRegimenFit` per cause.
    """
    # No node is bounded: ``node_bounds=`` beside ``msm=`` is refused at construction (R-i3).
    inputs = hazard_inputs(data, plans, cumulative, alpha=alpha)
    if trimmed is not None:
        inputs = replace(inputs, weight=trimmed.weight)
    horizons = tuple(horizons)
    floors = hazard_floors(
        alpha,
        inputs,
        initial.hazards,
        horizons,
        levels=design_levels(model.fluctuation_design),
    )
    inputs = replace(inputs, floor=walk_floor(floors, inputs, initial.hazards))
    if inputs.multinode:
        empty, full = inputs.held_cells()
        start = HazardState.from_hazards(
            inputs.share_copies(initial.hazards), inputs.bounds, empty, full
        )
    else:
        start = HazardState.from_hazards(initial.hazards, inputs.bounds, inputs.empty, inputs.full)
    causes: tuple[str | None, ...] = data.cause_labels or (None,)
    combination = MSMTargets.of(model, [plan.label for plan in plans], horizons)
    targets = tuple((term, cause) for cause in causes for term in model.terms)
    shared = walk_curve(
        start,
        inputs,
        horizons,
        targets,
        step_size=step_size,
        tol=tol,
        max_steps=max_steps,
        stopping=stopping,
        stop=stop,
        iterate=iterate,
        combination=combination,
    )
    state, record = shared
    levels, curves = influence(state, inputs, horizons)
    omitted = omitted_curves(
        state, inputs, horizons, _fit_share(inputs, observed_cumulative, trimmed)
    )
    # A working model takes no supplement, so its cells need no order and no mass.
    cells = _reported_cells(None, inputs, horizons)
    report = _Report(levels, curves, omitted, {t: h for h, t in enumerate(horizons)}, cells)
    reports = dict.fromkeys(horizons, (report, record))
    fits = _cell_fits(data, plans, inputs, reports, horizons, observed_cumulative, trimmed=trimmed)
    terms, _ = _score_terms(state, inputs, horizons)
    weights = np.asarray(inputs.weights, dtype=float)
    out: list[MSMRegimenFit] = []
    projected = [combination.project(state, inputs, horizons, j) for j in range(len(causes))]
    by_cause = [
        tuple(fits[(cell.label, cause, cell.horizon)] for cell in model.cells) for cause in causes
    ]
    walked = combination.walk_piece(state, inputs, horizons)
    corrected = correct_working_model(
        [
            walked,
            combination.projection_piece(projected, weights),
        ],
        block_diag(*(projection.jacobian for _, projection in projected)),
        data,
        unread=tuple(
            entry
            for j, cells in enumerate(by_cause)
            for entry in in_block(read_constant_cells(data, model, cells), j, len(causes))
        ),
        outcomes=combination.outcome_rows(state, inputs, horizons, walked, data, by_cause),
        cross_fitted=cross_fitted,
    )
    for j, cause in enumerate(causes):
        plug, projection = projected[j]
        contribution = combination.reported_contributions(terms, plug, projection, j, weights)
        curves = np.linalg.solve(projection.jacobian, contribution.T).T
        out.append(
            MSMRegimenFit(
                model=model,
                cause=cause,
                beta=projection.beta,
                influence_curves=np.asarray(curves, dtype=float),
                corrected=corrected,
                corrected_from=j * model.n_terms,
                projection=projection,
                fits=by_cause[j],
                nodes=(),
                fluctuation_design=model.fluctuation_design,
                hazard=record,
            )
        )
    return fits, tuple(out)


# ------------------------------------------------------------------------ refusals


def refuse_hazard_settings(
    *,
    survival_model: str,
    targeting: str,
    step_size: float,
    isotonic: bool,
    msm: bool,
    step_bound: float | None = None,
) -> None:
    """Refuse a hazard or isotonic setting that needs no data (H4, H5, H8, H13, H14).

    ``pseudo_learner=`` (H6) reads the design, so :func:`refuse_hazard_design` refuses it.

    ``iterate=`` and ``stopping=`` apply to both hazard algorithms, and ``step_bound=`` to
    ``targeting="iterative"``.  The one-step walk takes its steps in ``step_size``, so a step
    bound beside it is refused as a redirection.

    Parameters
    ----------
    survival_model : str
        The ``survival_model=`` value.
    targeting : str
        The ``targeting=`` value.
    step_size : float
        The ``step_size=`` value.
    isotonic : bool
        The ``isotonic=`` value.
    msm : bool
        Whether ``msm=`` was passed.
    step_bound : float or None, default=None
        The ``step_bound=`` value. The caller has validated it.

    Raises
    ------
    ValueError
        On a malformed setting.
    CapabilityError
        On a combination that is not built.
    MethodConfigurationError
        On ``step_bound=`` beside the one-step hazard walk, or ``msm=`` beside the
        per-horizon hazard algorithm.
    """
    if survival_model not in ("iterated_mean", "hazard"):
        raise ValueError(
            f"survival_model must be 'iterated_mean' or 'hazard'; got {survival_model!r}"
        )
    if targeting not in ("iterative", "one_step"):
        raise ValueError(f"targeting must be 'iterative' or 'one_step'; got {targeting!r}")
    if isinstance(step_size, bool) or not (
        isinstance(step_size, (int, float)) and np.isfinite(step_size) and step_size > 0
    ):
        raise ValueError(f"step_size must be a positive finite number; got {step_size!r}")
    if not isinstance(isotonic, bool):
        raise ValueError(f"isotonic must be True or False; got {isotonic!r}")
    if targeting == "one_step" and survival_model != "hazard":
        raise ValueError(
            "targeting='one_step' requires survival_model='hazard'. The one-step walk moves "
            "one set of hazards toward the score equations of every horizon together (Cai "
            "and van der Laan 2020). A one-step update of the iterated-mean recursion is not "
            "built. Set survival_model='hazard' on a survival design, or keep "
            "targeting='iterative' and set isotonic=True for a monotone curve"
        )
    if msm and isotonic:
        raise CapabilityError.from_refusal(HAZARD_MSM_ISOTONIC_REFUSAL)
    if msm and survival_model == "hazard" and targeting != "one_step":
        raise MethodConfigurationError.from_refusal(HAZARD_MSM_PER_HORIZON_REFUSAL)
    if survival_model == "hazard" and targeting == "one_step" and step_bound is not None:
        raise MethodConfigurationError.from_refusal(HAZARD_STEP_BOUND_ONE_STEP_REFUSAL)


#: The refusal of ``markov_order=`` on a multi-node hazard fit (H23).
HAZARD_MARKOV_ORDER_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "markov_order= restricts each node's hazard to the last nodes of the history, and "
    "survival_model='hazard' on a design with a treatment at several nodes builds its paths "
    "and their hazards on the whole treatment history. Its influence curve under that "
    "restriction is not derived here.",
    "Use survival_model='iterated_mean' with markov_order=, or drop markov_order=.",
)


def hazard_node_kind_refusal(time: int, name: str, what: str) -> Refusal:
    """The refusal of a continuous or mixed later node on a multi-node hazard fit (H22).

    Parameters
    ----------
    time : int
        The node, counted from one.
    name : str
        The node's treatment column.
    what : str
        What the node holds, such as ``"is continuous"``.

    Returns
    -------
    Refusal
        An ``api_redirection``.
    """
    return Refusal(
        RefusalReason.API_REDIRECTION,
        "survival_model='hazard' on a design with a treatment at several nodes needs a "
        f"categorical treatment at every node, and node {time} ({name!r}) {what}.",
        "Use survival_model='iterated_mean'.",
    )


def hazard_first_node_mtp_refusal(label: str, n_decisions: int) -> Refusal:
    """The refusal of a modified treatment policy at node 1 of a multi-node design (H21).

    Parameters
    ----------
    label : str
        The regimen's label.
    n_decisions : int
        The treatment decisions of the design.

    Returns
    -------
    Refusal
        An ``api_redirection``.
    """
    return Refusal(
        RefusalReason.API_REDIRECTION,
        f"regimen {label!r} holds a modified treatment policy at the first of {n_decisions} "
        "decisions. survival_model='hazard' targets a modified treatment policy on one "
        "baseline treatment held over every node, and this design has a treatment at each "
        "node.",
        "Use survival_model='iterated_mean'.",
    )


def hazard_later_mtp_refusal(label: str, time: int) -> Refusal:
    """The refusal of a modified treatment policy after the first node (H15).

    Parameters
    ----------
    label : str
        The regimen's label.
    time : int
        The node, counted from one.

    Returns
    -------
    Refusal
        An ``api_redirection``.
    """
    return Refusal(
        RefusalReason.API_REDIRECTION,
        f"regimen {label!r} holds a modified treatment policy at node {time}, after the first "
        "decision. The policy reads the treatment each unit would have received at that node "
        "under the earlier intervention, so the hazard plug-in would need the law of that "
        "natural treatment as a targeted factor.",
        "Use survival_model='iterated_mean', which supports a modified treatment policy at "
        "every node.",
    )


def hazard_declared_mechanism_refusal(factor: str, time: int, name: str, first: str) -> Refusal:
    """The refusal of a declared mechanism factor that depends on the treatment history (H26).

    Parameters
    ----------
    factor : {"treatment", "censoring"}
        Which factor is declared.
    time : int
        The node, counted from one.
    name : str
        The treatment or censoring column of that node.
    first : str
        The treatment column of the first node, named in the mapping form that declares it
        alone.

    Returns
    -------
    Refusal
        An ``api_redirection``.
    """
    keyword = "treatment_probabilities=" if factor == "treatment" else "censoring_probabilities="
    what = "treatment probabilities" if factor == "treatment" else "retention probabilities"
    return Refusal(
        RefusalReason.API_REDIRECTION,
        f"{keyword} declares the {what} of {name!r} at node {time}, one value per row at the "
        "observed treatment history. survival_model='hazard' on a design with a treatment at "
        "several nodes weights the hazards of every treatment path a regimen follows by the "
        "mechanism along that path's own treatment history, which a declared value does not "
        "give. Only the treatment probabilities of the first node, which follow no earlier "
        "treatment, can be declared on this fit.",
        "Leave this factor to be estimated by its learner, or use "
        "survival_model='iterated_mean', which reads declared factors at the observed history. "
        f"To declare the treatment probabilities of the first node alone, pass the mapping form "
        f"treatment_probabilities="
        f"{{{first!r}: {{level: column or array, ...}}}}; an array over every node is refused "
        "even when its later columns are missing.",
    )


def _refuse_node_kinds(data: LongitudinalData) -> None:
    """Refuse a continuous or mixed node after the first on a multi-node hazard fit (H22)."""
    for time in range(2, data.n_times + 1):
        kind = data.node_kind(time)
        if kind != "categorical":
            what = "is continuous" if kind == "continuous" else "is a vector with a dose"
            raise CapabilityError.from_refusal(
                hazard_node_kind_refusal(time, data.decision_name(time), what)
            )


def refuse_multinode_design(data: LongitudinalData, regimens: Sequence[RegimenSpec]) -> None:
    """Refuse what the path engine of a design with several treatment nodes does not build.

    The path engine of X70 part (a) fits a design with a treatment at several nodes and
    baseline covariates only (a block at node 1 included).  Checked before any learner, in
    the order H23, H22, H26, then per regimen H21 and H15, so a continuous or mixed later node
    gets the node-kind refusal even though it can hold only a modified treatment policy.  H26
    refuses a declared treatment factor after the first node and a declared retention factor at
    any node: each is given at the observed history only, and the walk weights every slot by
    the mechanism along the slot's own history.  H23 and H26 belong to the path engine: a design
    with covariates after baseline runs the backward pass instead, which evaluates every node
    at the observed history, and :func:`refuse_multinode_time_varying` checks it.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel of a multi-node design.
    regimens : sequence of Regimen or DynamicRegimen
        The resolved regimens, before any rule is evaluated.

    Raises
    ------
    CapabilityError
        On any refused design.
    """
    if data.markov_order is not None:
        raise CapabilityError.from_refusal(HAZARD_MARKOV_ORDER_REFUSAL)
    _refuse_node_kinds(data)
    known = data.known_mechanisms
    if known is not None:
        for time in range(2, data.n_times + 1):
            if known.treatment_at(time) is not None:
                raise CapabilityError.from_refusal(
                    hazard_declared_mechanism_refusal(
                        "treatment", time, data.decision_name(time), data.decision_name(1)
                    )
                )
        for time in range(1, data.n_times + 1):
            if known.censoring_at(time) is not None:
                raise CapabilityError.from_refusal(
                    hazard_declared_mechanism_refusal(
                        "censoring", time, data.censoring_names[time - 1], data.decision_name(1)
                    )
                )
    for regimen in regimens:
        label = getattr(regimen, "label", "")
        is_mtp = getattr(regimen, "is_mtp", None)
        if is_mtp is not None and is_mtp(1):
            raise CapabilityError.from_refusal(
                hazard_first_node_mtp_refusal(label, data.n_decisions)
            )
        for time in range(2, data.n_times + 1):
            if is_mtp is not None and is_mtp(time):
                raise CapabilityError.from_refusal(hazard_later_mtp_refusal(label, time))


def refuse_multinode_time_varying(data: LongitudinalData, regimens: Sequence[RegimenSpec]) -> None:
    """Refuse what the backward pass of a multi-node design with later covariates does not build.

    A design with a categorical treatment at several nodes and a covariate block at a node
    after the first is fitted by the backward pass of
    :mod:`cleverly.longitudinal.hazard_backward` (X70 part (b2)) under static arms, rules and
    known policies.  Checked before any learner, after H28 to H30: H22, then H27 per regimen and
    node, a modified treatment policy before an odds tilt at each node.  The check reads the
    declared regimen, because :meth:`~cleverly.longitudinal.LTMLE._resolve_tilts` later turns a
    tilt into a known policy.  A regimen with a tilt node whose treatment factor is not
    declared is not checked: ``_resolve_tilts`` refuses it on every LTMLE route
    (:data:`~cleverly.methods.LTMLE_TILT_REFUSAL`), so H27 never recommends a route that refuses
    the same regimen.  H23 and H26 do not apply: the pass evaluates every node, its declared
    factors and its windows at the observed history and builds no treatment path.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel of a multi-node design with a covariate after baseline.
    regimens : sequence of Regimen or DynamicRegimen
        The declared regimens, before any rule is evaluated.

    Raises
    ------
    CapabilityError
        On any refused design.
    """
    from ..data.known_mechanism import divided_treatment_at
    from .hazard_backward import hazard_time_varying_regimen_refusal

    _refuse_node_kinds(data)
    for regimen in regimens:
        label = getattr(regimen, "label", "")
        is_mtp = getattr(regimen, "is_mtp", None)
        is_tilt = getattr(regimen, "is_tilt", None)
        tilts = (
            [time for time in range(1, data.n_times + 1) if is_tilt(time)]
            if is_tilt is not None
            else []
        )
        if any(divided_treatment_at(data, time) is None for time in tilts):
            continue
        for time in range(1, data.n_times + 1):
            if is_mtp is not None and is_mtp(time):
                raise CapabilityError.from_refusal(
                    hazard_time_varying_regimen_refusal(label, "mtp", time)
                )
            if time in tilts:
                raise CapabilityError.from_refusal(
                    hazard_time_varying_regimen_refusal(label, "tilt", time)
                )


def refuse_hazard_design(
    data: LongitudinalData,
    regimens: Sequence[RegimenSpec],
    *,
    survival_model: str,
    isotonic: bool,
    msm: bool = False,
    targeting: str = "one_step",
    stopping: str = "relative",
    pseudo_learner: bool = False,
) -> None:
    """Refuse a design the hazard model or the projection does not support.

    Called after the data and the regimens are read, before any learner: H6, H16, H19 and,
    on a design with covariates after baseline, H28 to H30.  A modified treatment policy at
    the baseline decision is fitted on a categorical, continuous or mixed node (X70 part
    (c)), except with a tuned cap (H16) or beside ``msm=`` (H19).  A design with covariates
    after baseline is fitted by the backward pass of
    :mod:`cleverly.longitudinal.hazard_backward`, held (X70 part (b1)) or with a categorical
    treatment at several nodes (part (b2)), where :func:`refuse_multinode_time_varying`
    refuses what the pass does not take (H22, H27).  A categorical treatment at several nodes
    with baseline covariates only is fitted by the path engine (X70 part (a)), and
    :func:`refuse_multinode_design` refuses what that design does not take (H15, H21 to
    H23, H26).

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    regimens : sequence of Regimen or DynamicRegimen
        The resolved regimens, before any rule is evaluated.
    survival_model : str
        The ``survival_model=`` value.
    isotonic : bool
        The ``isotonic=`` value.
    msm : bool, default False
        Whether ``msm=`` was passed.
    targeting : str, default "one_step"
        The ``targeting=`` value.
    stopping : str, default "relative"
        The ``stopping=`` value.
    pseudo_learner : bool, default False
        Whether ``pseudo_learner=`` was passed.

    Raises
    ------
    CapabilityError
        On any refused design.
    MethodConfigurationError
        On the per-horizon algorithm (H28) or a declared stopping rule (H30) beside covariates
        after baseline.
    ValueError
        On ``pseudo_learner=`` beside a design without covariates after baseline (H6).
    """
    if survival_model == "hazard" and not data.is_survival:
        raise CapabilityError(
            "survival_model='hazard' needs an event indicator at every node, and this fit "
            "declares one end-of-study outcome. A hazard is the chance of the event at a node "
            "among the units still at risk, so an outcome measured once has none.",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    if isotonic and not data.is_survival:
        raise CapabilityError(
            "isotonic=True makes a curve over the horizons monotone, and an end-of-study fit "
            "reports one horizon.",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    if survival_model != "hazard":
        return
    from .hazard_backward import (
        hazard_iterative_refusal,
        hazard_msm_refusal,
        hazard_stopping_refusal,
        later_covariates,
    )

    later = later_covariates(data)
    if later:
        if targeting != "one_step":
            raise MethodConfigurationError.from_refusal(hazard_iterative_refusal(later))
        if msm:
            raise CapabilityError.from_refusal(hazard_msm_refusal())
        if stopping != "relative":
            raise MethodConfigurationError.from_refusal(hazard_stopping_refusal(stopping))
    elif pseudo_learner:
        raise ValueError(
            "pseudo_learner= is not used with survival_model='hazard' on a design with "
            "baseline covariates only. Such a fit regresses the event indicator at each node "
            "and fits no pseudo-outcome. Pass the hazard learner as outcome_learner="
        )
    if is_multinode(data) and later:
        refuse_multinode_time_varying(data, regimens)
    elif is_multinode(data):
        refuse_multinode_design(data, regimens)
    for regimen in regimens:
        label = getattr(regimen, "label", "")
        if declares_data_dependent([regimen]):
            raise CapabilityError.from_refusal(
                hazard_tuned_cap_refusal(
                    label, fitted=declares_fitted(getattr(regimen, "plan", ()))
                )
            )
        if msm and bool(getattr(regimen, "has_mtp", False)):
            raise CapabilityError.from_refusal(hazard_msm_mtp_refusal(label))
