r"""Did a sequential fit's targeting work, node by node?

The counterpart of :mod:`cleverly.validation.score` for a longitudinal fit.  The
point-treatment battery asks one question of one solved score equation.  A sequential fit
poses the question once per regimen and node, so the verdicts arrive as frames rather than
as a scalar.

Three reports live here, one per question a stored sequential fit can answer without
refitting anything:

========================================  =====================================================
report                                    what one row says
========================================  =====================================================
:class:`LongitudinalDiagnostics`          how much data a node had, and how hard it leaned on it
:class:`LongitudinalScoreDiagnostics`     whether that node's fluctuation reached its root
:class:`LongitudinalNuisanceDiagnostics`  the loss of every retained nuisance fit
========================================  =====================================================

:mod:`cleverly.assessment` routes a caller to these and re-exports every public name, so
``from cleverly.assessment import LongitudinalDiagnostics`` still works.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._summary import Detail, Summary, check_detail
from .._typing import BoolArray, FloatArray
from ..data.weighting import REPORTED_DRAW, effective_sample_size
from ..longitudinal.sequential import (
    at_risk_lower,
    at_risk_positivity,
    at_risk_threshold,
    constant_target,
)
from ..utils.bounds import OutcomeFloor
from ..utils.frames import emit_frame
from ..utils.records import sentinel_equality
from .nuisance import (
    EvaluationBasis,
    NuisanceModelReport,
    RepeatSpreadRow,
    _aggregate_learner_info,
    _binary_report,
    _continuous_report,
    _metric_names,
    _spread_rows,
)
from .score import floor_columns

__all__ = [
    "LONGITUDINAL_CENSORING_NOT_FITTED",
    "LONGITUDINAL_CLASSIFIER_RATIO",
    "LONGITUDINAL_CONSTANT_TARGET",
    "LONGITUDINAL_CONSTANT_TARGET_IN_FOLD",
    "LONGITUDINAL_CONTINUATION_NOT_SCORED",
    "LONGITUDINAL_HELD_DECISION",
    "LONGITUDINAL_KNOWN_MECHANISM",
    "LONGITUDINAL_NO_CENSORING",
    "LONGITUDINAL_NO_CENSORING_IN_FOLD",
    "LONGITUDINAL_NO_OUTCOME_REGRESSION",
    "LONGITUDINAL_NO_PREVENTED",
    "LONGITUDINAL_NO_PREVENTED_IN_FOLD",
    "LONGITUDINAL_SIMULATED_MODELS",
    "LongitudinalDiagnostics",
    "LongitudinalNuisanceDiagnostics",
    "LongitudinalNuisanceOmission",
    "LongitudinalNuisanceRow",
    "LongitudinalScoreDiagnostics",
    "LongitudinalScoreRow",
    "LongitudinalStageRow",
    "SDRNodeRow",
]


#: The data has no censoring columns, so the estimator made no censoring fit.
LONGITUDINAL_CENSORING_NOT_FITTED = "complete data has no censoring learner"

#: The estimator fits no outcome regression, as sequential IPW reads the mechanisms only.
LONGITUDINAL_NO_OUTCOME_REGRESSION = "inverse probability weighting fits no outcome regression"

#: The estimator fits no sequential regression, as the parametric g-formula fits the laws it
#: simulates from.
LONGITUDINAL_SIMULATED_MODELS = (
    "the parametric g-formula fits no sequential regression; its models are listed in "
    "result.simulation"
)

#: A continuous node on the classifier ratio route fits no density, so there is no
#: treatment likelihood to report there.
LONGITUDINAL_CLASSIFIER_RATIO = "continuous node ratio estimated by classification, no density"

#: Every follower at the node holds 0, such as a grid node at which no follower had the
#: event, or every follower holds 1.  The node's regression is that value, so no learner ran.
LONGITUDINAL_CONSTANT_TARGET = (
    "every follower holds the same 0 or 1 target, regression is that value"
)

#: A hazard fit with covariates after baseline regresses the future of each node as a hazard
#: curve over the later nodes, fitted on soft events read from the targeted later nodes.  Its
#: loss is a soft-label log-likelihood with no observed label to score against, so the report
#: lists one omission per node, regimen and cause in place of a row.
LONGITUDINAL_CONTINUATION_NOT_SCORED = (
    "the regression of the future is a soft-label hazard fit, which this report does not score"
)

#: A training fold of a cross-fitted fit held one target value, 0 or 1, at the node while the
#: sample did not.  That fold's regression is the value, so the fold fitted no learner and
#: its held-out rows start the pooled fluctuation there.  The node's model row stays, from the
#: folds that did fit, and the omission names the folds.
LONGITUDINAL_CONSTANT_TARGET_IN_FOLD = (
    "a training fold holds the same 0 or 1 target, its regression is that value"
)

#: The node is an identity node of a held design: it repeats the baseline decision, its
#: factor is exactly one, and the estimator fitted no treatment model there.
LONGITUDINAL_HELD_DECISION = "baseline decision held at this node, factor one, no model"

#: The data declares the node's factor known, so the estimator read the declaration and
#: fitted no learner there.
LONGITUDINAL_KNOWN_MECHANISM = "factor declared known on the data, no learner"

#: No eligible unit was censored at the node, so its retention factor is exactly one and the
#: estimator fitted no censoring learner there.
LONGITUDINAL_NO_CENSORING = "no unit censored at this node, retention factor one, no learner"

#: A training fold of a cross-fitted fit held no censored unit at the node.  That fold
#: predicts retention one, its empirical rate, and fits no learner.  Its held-out fold then
#: holds every censored unit at the node.  The node's model row stays, from the folds that
#: did fit.
LONGITUDINAL_NO_CENSORING_IN_FOLD = "a training fold had no censored unit, that fold predicts one"

#: On a fit that eliminates competing causes, no unit that passed the censoring node had a
#: prevented event, so the prevented-cause factor is exactly one and no learner is fitted.
LONGITUDINAL_NO_PREVENTED = "no unit had a prevented event at this node, factor one, no learner"

#: A training fold held no prevented event at the node, so that fold predicts one.
LONGITUDINAL_NO_PREVENTED_IN_FOLD = "a training fold had no prevented event, that fold predicts one"


@dataclass(frozen=True)
class LongitudinalStageRow:
    regimen: str
    cause: str | None
    horizon: int | None
    time: int
    node_kind: str
    n_followed: int
    assignment: float | str
    max_weight: float
    effective_n: float
    share_truncated: float
    #: The fitted fluctuation parameters; ``()`` on a node with no fluctuation.
    epsilon: tuple[float, ...]
    #: Whether the fluctuation solved its score; ``None`` on a node with no fluctuation.
    converged: bool | None
    share_trimmed: float | None = None
    #: On an SDR fit, the node's transform diagnostics; ``None`` on a TMLE fit.
    sdr: SDRNodeRow | None = None
    #: On an IPSI fit, the node's tilt diagnostics; ``None`` on every other fit.
    ipsi: IPSINodeRow | None = None
    #: The share of the units at risk at the node whose probability of the plan's
    #: treatment, or of staying uncensored, is below the threshold of
    #: :func:`~cleverly.longitudinal.sequential.at_risk_threshold`, the larger of the
    #: two.  At a policy node a unit counts by the probability that the plan gives to such
    #: treatments.  ``None`` where the check does not apply: a tilt node, a dose node with a
    #: shift, and a fit with neither a backward recursion nor a hazard fit.
    share_at_risk_below_bound: float | None = None
    #: The share of a policy's population in treatment histories through the node that no
    #: unit following the plan has (:mod:`cleverly.longitudinal.unseen_history`).  ``None`` on
    #: a plan that draws no treatment.
    unseen_history_share: float | None = None


@dataclass(frozen=True)
class SDRNodeRow:
    """How far one SDR node's regression left the outcome range.

    Parameters
    ----------
    target_outside : float
        The share of the node's regression targets, on its followers, outside ``[0, 1]``.
    target_min : float
        The smallest regression target on the followers.
    target_max : float
        The largest regression target on the followers.
    prediction_outside : float
        The share of the node's predictions at the observed arm, on the rows at risk,
        outside ``[0, 1]``.
    bound_binding : float
        The share of the ``(row, t, s)`` paths where ``g_bounds`` moved a partial path
        probability.
    """

    target_outside: float
    target_min: float
    target_max: float
    prediction_outside: float
    bound_binding: float


@dataclass(frozen=True)
class IPSINodeRow:
    """The tilt diagnostics of one node of an IPSI fit.

    Parameters
    ----------
    tilt_factor_min : float
        The smallest node factor :math:`\\delta_{t,A_t}/D_t` on the rows at risk, ``nan`` off a
        tilt node, with :math:`D_t = \\sum_b \\delta_{t,b}\\pi_t(b \\mid H_t)`.  It lies in
        :math:`[\\min_a \\delta_{t,a}/\\max_a \\delta_{t,a},
        \\max_a \\delta_{t,a}/\\min_a \\delta_{t,a}]` by construction.  With two levels it is
        :math:`(\\delta A + 1 - A)/(\\delta\\pi + 1 - \\pi)` with
        :math:`\\delta = \\delta_{t,1}/\\delta_{t,0}`.
    tilt_factor_max : float
        The largest node factor on the rows at risk, ``nan`` off a tilt node.
    mechanism_share : float
        The variance of the node's mechanism term over the variance of the influence
        curve.  It is 0 off a tilt node and at a declared treatment mechanism.
    propensity_degenerate : float
        The share of the rows at risk where some level has mechanism
        :math:`\\hat\\pi_t(a \\mid H_t)` exactly 0 (equivalently some tilted probability
        :math:`q_t(a)` is 0 or 1), ``nan`` off a tilt node.  With two levels it is the share
        whose :math:`\\hat\\pi_t` is exactly 0 or 1.  A tilt needs no positivity, so this is
        reported and not warned.
    """

    tilt_factor_min: float
    tilt_factor_max: float
    mechanism_share: float
    propensity_degenerate: float


@dataclass(frozen=True)
class LongitudinalDiagnostics:
    """A row per regimen and node: how much data it had, and how hard it leaned on it.

    ``n_followed`` is the number of units that followed the regimen and stayed under
    observation through the node -- the sample the regression there was fitted on.
    ``max_weight`` and ``effective_n`` describe the cumulative clever covariate, which is
    where sequential positivity shows up: they are properties of the *product* of the
    node-by-node mechanisms and can be alarming while every node looks fine.  On a weighted
    fit they describe ``w / prod g`` rather than ``1 / prod g``, because the two
    reweightings multiply -- see
    :attr:`~cleverly.longitudinal.sequential.RegimenFit.leverage`.  For the weighting's own
    cost, and the estimand statement that goes with it, see ``result.data.weight_report()``.

    ``share_assigned_1`` is the fraction of the units at risk at that node whom the regimen
    would treat.  For a static regimen it is exactly ``0`` or ``1``, so the column doubles
    as a check on the plan the fit actually ran; for a dynamic rule it is the number a
    reader needs, since what a rule assigns is a property of the data rather than of the
    declaration and appears nowhere in the settings report.

    **When any treatment node is categorical the column is** ``assigned_shares``
    **instead**, holding ``"active=0.62, none=0.38"`` in that node's label order -- the
    presentation a point-treatment summary's "Arm shares" fact uses for the same
    question.  A single share cannot answer it at three arms: "the fraction
    assigned arm 1" is the fraction assigned whichever label happens to sort second, which
    is not a quantity anybody asked for, and a static plan on a third arm would report ``0``
    exactly as a plan on the first arm does.  A wholly two-level panel keeps
    ``share_assigned_1`` and its values unchanged, so the switch is visible in the columns
    rather than hidden in them.

    ``share_truncated`` compares the raw and bounded cumulative probabilities on the same
    ``trained_on`` rows as the node's score.  Unlike ``max_weight``, it reveals when the
    configured cap replaced every contributing row.

    ``share_at_risk_below_bound`` reads every unit at risk at the node, not only the
    followers: the share whose probability of the plan's treatment there, or of staying
    uncensored after it, is below the larger of the lower ``g_bounds`` limit and the point
    family's automatic bound ``5 / (sqrt(n) log n)`` at the effective sample size n
    (:func:`~cleverly.longitudinal.sequential.at_risk_threshold`), the larger share of the two.
    A follower took an arm it was likely to take, so ``share_truncated`` cannot see a node
    where many units had almost no chance of following the plan; this column can, and a fit
    warns when it passes 5%.  It counts units, unweighted, as the point family's positivity
    check does.  On a hazard fit, whose scored rows are the followers, it reads the
    panel's rows at risk under the plan; on a separable run, the rows at risk under each
    level's static arm, the larger share of the levels; and on a collaborative survival fit,
    the full-set candidate mechanism, since positivity concerns the declared adjustment set
    and not the selected weights.  At a policy node a unit counts by the probability that the
    plan gives to the treatments below the threshold.  The column is ``nan`` at a tilt node, at
    a dose node with a shift, and on a fit with neither a backward recursion nor a hazard fit.

    ``unseen_history_share`` is present when some plan draws its treatment from a policy, a
    modified treatment policy or a tilt.  It is the share of that plan's population in treatment
    histories, through the node, that no unit following the plan has.  The outcome model
    extrapolates there, and where an error of one outcome standard deviation in those histories
    could move an estimate by half a standard error or more, the fit withholds the interval with
    the status ``unseen_history_plugin``.  With a tilt of a fitted treatment model it is the move of
    the estimate per unit of such an error, which can be smaller than the population share.  It is
    ``nan`` on a plan that draws nothing, and where a treatment or censoring model gave a
    probability that is zero or not finite.

    ``node_kind`` says what decided the node's arm: ``"label"``, ``"rule"``,
    ``"policy"``, ``"tilt"``, ``"mtp"``, or ``"held"``.  ``"held"`` marks a later node of a
    held design whose regimen declares a one-node rule, policy or modified treatment policy;
    the node repeats the baseline decision and reports the arms its units at risk hold.  A
    static arm reports ``"label"`` at every node.  The
    column is present when some node is a policy node, as ``cause`` is
    present on a competing-risk fit only.  So a policy that is one-hot on one sample, and so
    resolves as a rule, and not on another changes which columns the report has.  At a
    ``"policy"`` node the assignment columns
    report the mean policy probability of each level over the units at risk, which is what
    the policy would draw, and not the shares of the observed arms the fit is evaluated at.
    At such a node
    ``n_followed`` counts the units whose observed arm has positive policy probability, and
    ``max_weight`` and ``effective_n`` describe the cumulative ratio.  ``share_truncated``
    counts the rows whose *denominator* the bounds replaced, because ``g_bounds`` bounds the
    cumulative mechanism and not the ratio.  A truncated row therefore need not carry a large
    ratio.

    ``share_trimmed`` is present on a fit with ``ratio_trim=``, as ``cause`` is present on a
    competing-risk fit only.  It is the share of the node's ``trained_on`` rows whose node
    ratio the trim moved (:mod:`cleverly.longitudinal.ratio_trim`).  On a hazard fit these
    are the rows at risk at the node with a nonzero clever weight.

    **On an SDR fit** the targeting columns ``epsilon`` and ``converged`` are absent,
    because the estimator fits no fluctuation.  Five columns take their place.
    **On a fit with no fluctuation** the targeting columns ``epsilon`` and ``converged`` are
    absent, because no node holds a fluctuation parameter or a solver verdict.  This holds
    for ``SequentialGComputation`` and ``SequentialIPW``, whose nodes are untargeted, and for
    SDR and IPSI.  A row of such a node has ``epsilon=()`` and ``converged=None``.  A frame
    that mixes such rows with targeted rows holds ``nan`` and ``None`` in the bare rows.

    **On an SDR fit** five columns replace the targeting columns.
    ``target_outside``, ``target_min`` and ``target_max`` describe the node's regression
    targets on its followers.  ``prediction_outside`` is the share of the node's predictions
    at the observed arm outside ``[0, 1]``.  ``bound_binding`` is the share of partial
    paths whose probability ``g_bounds`` moved.

    **On an IPSI fit** the five SDR columns describe the node regressions as well.  An
    odds-tilt node reports ``node_kind`` ``"tilt"``, and its assignment columns report the
    mean tilted probability :math:`q_t` over the units at risk.  Four columns follow.
    ``tilt_factor_min`` and ``tilt_factor_max`` give the range of the node's tilt factor,
    which ``g_bounds`` never bounds.  ``mechanism_share`` is the share of the influence
    curve's variance held by the node's mechanism term.  ``propensity_degenerate`` is the
    share of the rows at risk with a fitted mechanism of exactly 0 or 1.

    **On a fit with** ``repeats > 1`` the rows describe draw :attr:`reported_repeat` of
    :attr:`n_repeats`, for the reason
    :attr:`~cleverly.validation.NuisanceDiagnostics.n_repeats` gives: a node's leverage is a
    property of one fitted recursion.  ``result.repeats`` holds every draw.  The ``converged``
    column is the reported draw's.  Two fields cover every draw:
    :attr:`draw_max_share_truncated` and :attr:`draw_converged` hold one value per draw, so a
    truncation breach or a failed targeting step in a later draw reaches ``assess``.
    """

    rows: tuple[LongitudinalStageRow, ...]
    epsilon_names: tuple[str, ...]
    categorical: bool
    horizon_indexed: bool
    competing: bool
    backend: str | None = None
    #: How many cross-fitting draws the fit combined.
    n_repeats: int = 1
    #: The one-based draw the rows describe.
    reported_repeat: int = REPORTED_DRAW
    #: The largest ``share_truncated`` over the nodes of each draw, in draw order.  ``nan``
    #: for a draw with no node that reads a mechanism.
    draw_max_share_truncated: tuple[float, ...] = ()
    #: Whether every targeting step of each draw converged, in draw order.
    draw_converged: tuple[bool, ...] = ()
    #: The largest ``share_at_risk_below_bound`` over the nodes of each draw, in draw order.
    #: ``nan`` for a draw with no node the check covers.
    draw_max_share_at_risk_below_bound: tuple[float, ...] = ()

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the check.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"short"`` prints one row per regimen and time point, the reading and the
            notes. ``"full"`` adds the columns and explanations that the short form leaves
            out.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``,
            ``notes`` and ``reading`` hold the parts as data.
        """
        from ._longitudinal_summary import stage_summary

        return stage_summary(self, check_detail(detail))

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from ._longitudinal_summary import stage_repr

        return stage_repr(self)

    def to_frame(self, data: Any = None) -> Any:
        assignment = "assigned_shares" if self.categorical else "share_assigned_1"
        payload: dict[str, Any] = {
            "regimen": [row.regimen for row in self.rows],
            **({"cause": [row.cause for row in self.rows]} if self.competing else {}),
            **({"horizon": [row.horizon for row in self.rows]} if self.horizon_indexed else {}),
            "time": [row.time for row in self.rows],
            **(
                {"node_kind": [row.node_kind for row in self.rows]}
                if any(row.node_kind in ("policy", "tilt") for row in self.rows)
                else {}
            ),
            "n_followed": [row.n_followed for row in self.rows],
            assignment: [row.assignment for row in self.rows],
            "max_weight": [row.max_weight for row in self.rows],
            "effective_n": [row.effective_n for row in self.rows],
            "share_truncated": [row.share_truncated for row in self.rows],
            "share_at_risk_below_bound": [
                float("nan")
                if row.share_at_risk_below_bound is None
                else row.share_at_risk_below_bound
                for row in self.rows
            ],
            **(
                {"share_trimmed": [row.share_trimmed for row in self.rows]}
                if any(row.share_trimmed is not None for row in self.rows)
                else {}
            ),
            **(
                {
                    "unseen_history_share": [
                        float("nan")
                        if row.unseen_history_share is None
                        else row.unseen_history_share
                        for row in self.rows
                    ]
                }
                if any(row.unseen_history_share is not None for row in self.rows)
                else {}
            ),
        }
        if self.rows and all(row.sdr is not None for row in self.rows):
            for name in (
                "target_outside",
                "target_min",
                "target_max",
                "prediction_outside",
                "bound_binding",
            ):
                payload[name] = [getattr(row.sdr, name) for row in self.rows]
            if all(row.ipsi is not None for row in self.rows):
                for name in (
                    "tilt_factor_min",
                    "tilt_factor_max",
                    "mechanism_share",
                    "propensity_degenerate",
                ):
                    payload[name] = [getattr(row.ipsi, name) for row in self.rows]
            return emit_frame(payload, data, backend=self.backend)
        if any(row.epsilon for row in self.rows):
            for position, name in enumerate(self.epsilon_names):
                payload[name] = [
                    row.epsilon[position] if row.epsilon else float("nan") for row in self.rows
                ]
            payload["converged"] = [row.converged for row in self.rows]
        return emit_frame(payload, data, backend=self.backend)


@dataclass(frozen=True)
class LongitudinalScoreRow:
    """One verdict about one node's targeting.

    ``converged`` is the fit's own flag: whether that node's Newton step settled against
    the targeting tolerance it was configured with.  ``passed`` additionally holds the row
    to the tolerance the *caller* asked for.  They are kept apart because they can
    disagree, and because only their conjunction is safe -- a caller tolerance may tighten
    the verdict and may never license a fluctuation whose step failed.

    ``kind`` is ``"solver"``: did the fluctuation reach the root of the node's score?
    There is one such row per node, in sample or cross-fitted.  A cross-fitted node's one
    pooled fluctuation solves the node's score over every follower, so that score is the
    equation the node solved and ``relative_score`` is it.  A failure here is a solver
    failure.

    ``component`` names an MSM score component. Such a row pools all live regimen cells,
    so ``regimen`` and ``horizon`` are ``None``. Ordinary regimen rows have no component.

    ``draw`` is the one-based draw of the cross-fitting split on a fit with ``repeats > 1``,
    whose report holds one row per node and draw.  ``None`` on a fit with one draw.

    ``rule_ratio`` is, under a declared stopping rule (``scaled_var``, ``sample_size``), the
    largest score over the threshold the walk stopped at; the rule is met when it is at most
    one.  ``None`` under ``stopping="relative"``.

    ``outcome_floor`` is the interval the node's predictions started in, on the ``[0, 1]``
    scale, with the smallest effective number of events and the share of scored rows it moved.
    ``None`` for a node that was not targeted.
    """

    regimen: str | None
    cause: str | None
    horizon: int | None
    time: int
    component: str | None
    kind: str
    score: float
    relative_score: float
    converged: bool
    passed: bool
    n_iter: int
    failure: str | None
    draw: int | None = None
    rule_ratio: float | None = None
    outcome_floor: OutcomeFloor | None = None


@dataclass(frozen=True)
class LongitudinalScoreDiagnostics:
    """Stagewise targeting verdicts, gated at the tolerances they were asked for.

    ``tolerance`` bounds a ``"solver"`` row's *relative* score -- the largest score
    component as a fraction of its maximum possible magnitude, which is the quantity the
    sequential targeting loop itself gates on.  The point-treatment report answers the same
    question on a different scale, comparing the score in the outcome's own units against
    ``tolerance * se / sqrt(n)``; see :data:`~cleverly.validation.score.DEFAULT_TOLERANCE`.
    The number is carried here so a report says which gate produced its verdict.
    """

    rows: tuple[LongitudinalScoreRow, ...]
    tolerance: float
    backend: str | None = None

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the check.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"short"`` prints one row per equation, the reading and the notes. ``"full"``
            adds the columns and explanations that the short form leaves out.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``,
            ``notes`` and ``reading`` hold the parts as data.
        """
        from ._longitudinal_summary import score_summary

        return score_summary(self, check_detail(detail))

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from ._longitudinal_summary import score_repr

        return score_repr(self)

    @property
    def passed(self) -> bool:
        return all(row.passed for row in self.rows)

    def to_frame(self, data: Any = None) -> Any:
        draws = (
            {"draw": [row.draw for row in self.rows]}
            if any(row.draw is not None for row in self.rows)
            else {}
        )
        return emit_frame(
            {
                **draws,
                "regimen": [row.regimen for row in self.rows],
                "cause": [row.cause for row in self.rows],
                "horizon": [row.horizon for row in self.rows],
                "time": [row.time for row in self.rows],
                "component": [row.component for row in self.rows],
                "kind": [row.kind for row in self.rows],
                "score": [row.score for row in self.rows],
                "relative_score": [row.relative_score for row in self.rows],
                "converged": [row.converged for row in self.rows],
                "passed": [row.passed for row in self.rows],
                "n_iter": [row.n_iter for row in self.rows],
                "failure": [row.failure for row in self.rows],
                **floor_columns(row.outcome_floor for row in self.rows),
            },
            data,
            backend=self.backend,
        )


@sentinel_equality
@dataclass(frozen=True)
class LongitudinalNuisanceRow:
    """Fit quality for one longitudinal nuisance role at one node.

    ``mse`` is the regression MSE when that metric applies. ``loss_name`` and ``loss``
    give the role-specific proper loss, and ``model`` retains the shared calibration and
    learner-library report. Every loss averages under the observation weights.

    Parameters
    ----------
    regimen : str or None
        Regimen label for an outcome recursion. Mechanism rows use ``None``.
    cause : str or None
        Cause label for a competing-risk recursion.
    horizon : int or None
        Survival horizon for a recursive regression.
    time : int
        One-based node index.
    n : int
        Number of rows used to evaluate the fit.
    mse : float
        Weighted square loss. Binary outcome rows carry their Brier value here.
        Mechanism rows use ``nan``.
    role : str
        Nuisance role at this node.
    evaluation : {"out_of_fold", "in_sample"}
        Whether the row's predictions were made out of fold, from the fitted split count.
    loss_name : str
        Name of the role-specific proper loss.
    loss : float
        Weighted value of the role-specific proper loss.
    model : NuisanceModelReport or None
        Shared metric, calibration, and learner-library report.
    """

    regimen: str | None
    cause: str | None
    horizon: int | None
    time: int
    n: int
    mse: float
    role: str = "pseudo_outcome"
    evaluation: EvaluationBasis = "in_sample"
    loss_name: str = "mse"
    loss: float = float("nan")
    model: NuisanceModelReport | None = None


@dataclass(frozen=True)
class LongitudinalNuisanceOmission:
    """A nuisance role the fitted artifact cannot report.

    Parameters
    ----------
    role : str
        Nuisance role that is absent.
    time : int or None
        One-based node index. ``None`` means the whole role is inapplicable.
    reason : str
        Stable reason that the role is absent.
    regimen : str or None
        The regimen of an outcome or pseudo-outcome role, ``None`` for a mechanism role.
    cause : str or None
        The cause of a competing-risk outcome role, else ``None``.
    horizon : int or None
        The horizon of a survival or repeated outcome role, else ``None``.
    folds : tuple of int
        The one-based outer folds the omission applies to, for a fold-level reason. Empty
        otherwise.
    """

    role: str
    time: int | None
    reason: str
    regimen: str | None = None
    cause: str | None = None
    horizon: int | None = None
    folds: tuple[int, ...] = ()


@dataclass(frozen=True)
class LongitudinalNuisanceDiagnostics:
    """Fit quality for every treatment, censoring, outcome, and pseudo-outcome fit.

    Parameters
    ----------
    rows : tuple of LongitudinalNuisanceRow
        One row per fitted nuisance and longitudinal coordinate.
    backend : str or None
        Dataframe backend used when :meth:`to_frame` receives no data.
    omissions : tuple of LongitudinalNuisanceOmission
        Machine-readable reasons for roles the result cannot report.
    n_repeats : int
        How many cross-fitting draws the fit combined.  The rows describe draw
        ``reported_repeat`` only.
    reported_repeat : int
        The one-based draw the rows describe.
    repeat_spread : tuple of RepeatSpreadRow
        One split-sensitivity row per reported parameter on a fit with ``repeats > 1``,
        read off every draw.  Empty on a fit with one draw.
    repeat_spread_omission : str or None
        Machine-readable reason no split-spread row is available.
    representers : tuple of RepresenterRow
        On a ``riesz_tmle`` fit, one row per regimen, member and node of the first draw
        (:mod:`cleverly.riesz.report`). Empty on another fit.
    networks : tuple of NetworkDiagnostics
        On a ``joint_learner=`` fit, what each outer fold's network training did in draw
        ``reported_repeat``: its epochs, kept epoch and loss curves.  Empty otherwise.
    stacks : dict
        On a ``joint_initial="stack"`` fit, by ``(regimen label, horizon)``, how draw
        ``reported_repeat`` chose each node's stacked initial
        (:class:`~cleverly.longitudinal.joint.StackRecord`): the network's weight, each
        candidate's held-out risk and constant folds.  Empty otherwise.
    weight_calibration : InverseWeightCalibration or None
        The inverse-weight calibration of every factor the fit divides by, per node and
        cumulative per regimen (:func:`~cleverly.validation.inverse_weight_calibration`),
        whose tested members share one Bonferroni family with the fit's calibration slopes.
        ``None`` when the fit carries no reading.
    weight_calibration_omission : str or None
        Why ``weight_calibration`` is ``None``: the refusal's text, or ``None``.

    Attributes
    ----------
    findings : tuple of str
    """

    rows: tuple[LongitudinalNuisanceRow, ...]
    backend: str | None = None
    omissions: tuple[LongitudinalNuisanceOmission, ...] = ()
    n_repeats: int = 1
    reported_repeat: int = REPORTED_DRAW
    repeat_spread: tuple[RepeatSpreadRow, ...] = ()
    repeat_spread_omission: str | None = None
    representers: tuple[Any, ...] = ()
    networks: tuple[Any, ...] = ()
    stacks: dict[tuple[str, int], Any] = field(default_factory=dict)
    weight_calibration: Any = field(default=None, compare=False)
    weight_calibration_omission: str | None = None

    @property
    def findings(self) -> tuple[str, ...]:
        """The inverse-weight members that are findings, one sentence each."""
        reading = self.weight_calibration
        if reading is None:
            return ()
        from ._weight_calibration import weight_finding

        return tuple(weight_finding(test, reading.level) for test in reading.tests if test.finding)

    def weight_calibration_frame(self, data: Any = None) -> Any:
        """Return one row per inverse-weight member.

        Parameters
        ----------
        data : Any
            A dataframe or fitted container whose backend to match. ``None`` uses the
            backend recorded on the reading.

        Returns
        -------
        dataframe
            The reading's :meth:`~cleverly.validation.InverseWeightCalibration.to_frame`.

        Raises
        ------
        ValueError
            When the fit has no inverse-weight reading; the message gives the reason.
        """
        return self._weights().to_frame(data)

    def weight_groups_frame(self, name: str, data: Any = None) -> Any:
        """Return one row per group of one inverse-weight member.

        Parameters
        ----------
        name : str
            The member, such as ``"cumulative (always)"``.
        data : Any
            A dataframe or fitted container whose backend to match.

        Returns
        -------
        dataframe
            The member's groups, from the lowest score up.

        Raises
        ------
        ValueError
            When the fit has no inverse-weight reading; the message gives the reason.
        """
        return self._weights().groups_frame(name, data)

    def _weights(self) -> Any:
        if self.weight_calibration is None:
            raise ValueError(
                "this fit has no inverse-weight reading: "
                f"{self.weight_calibration_omission or 'none was built'}"
            )
        return self.weight_calibration

    def representer_frame(self, data: Any = None) -> Any:
        """Return one row per regimen, member and node of a ``riesz_tmle`` fit's representer.

        Parameters
        ----------
        data : Any
            A dataframe or fitted container whose backend to match. ``None`` uses the
            backend recorded on this object.

        Returns
        -------
        dataframe
            The fields of :class:`~cleverly.riesz.report.RepresenterRow`; no rows on a fit
            of another method.
        """
        from ..riesz.report import representer_frame

        return representer_frame(self.representers, data, self.backend)

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the check.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"short"`` prints one row per model, the reading and the notes. ``"full"``
            adds the columns and explanations that the short form leaves out.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``,
            ``notes`` and ``reading`` hold the parts as data.
        """
        from ._longitudinal_summary import models_summary

        return models_summary(self, check_detail(detail))

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from ._longitudinal_summary import models_repr

        return models_repr(self)

    def to_frame(self, data: Any = None) -> Any:
        """Return one row per retained nuisance fit, in the input dataframe backend.

        Parameters
        ----------
        data : Any
            A dataframe or fitted container whose backend to match. ``None`` uses the
            backend recorded on this object.

        Returns
        -------
        dataframe
            The row identity, evaluation, loss, and model columns, then the union of the
            metrics the nested reports carry.
        """
        payload: dict[str, Any] = {
            "regimen": [row.regimen for row in self.rows],
            "cause": [row.cause for row in self.rows],
            "horizon": [row.horizon for row in self.rows],
            "time": [row.time for row in self.rows],
            "n": [row.n for row in self.rows],
            "mse": [row.mse for row in self.rows],
            "role": [row.role for row in self.rows],
            "evaluation": [row.evaluation for row in self.rows],
            "loss_name": [row.loss_name for row in self.rows],
            "loss": [row.loss for row in self.rows],
            "model": [None if row.model is None else row.model.name for row in self.rows],
            "kind": [None if row.model is None else row.model.kind for row in self.rows],
        }
        # ``mse`` is already a column, and it holds the row's ``mse`` field rather than the
        # metric of that name. The skip keeps one meaning under one name, and loses nothing:
        # ``_continuous_report`` is the only report that emits an ``mse`` metric, and every
        # row carrying one puts the same value in the ``mse`` field.
        for name in _metric_names(row.model for row in self.rows):
            if name in payload:
                continue
            payload[name] = [
                float("nan") if row.model is None else row.model.metrics.get(name, float("nan"))
                for row in self.rows
            ]
        return emit_frame(
            payload,
            data,
            backend=self.backend,
        )


def _assigned_shares(assigned: FloatArray, levels: Sequence[object]) -> str:
    """What a regimen assigns at one node, as ``"active=0.62, none=0.38"``.

    The categorical counterpart of ``share_assigned_1``, and written in the *labels* rather
    than the dense codes for the reason every user-facing string in this package is: a
    reader asked to translate ``2.0`` back to ``"none"`` has been handed the encoding rather
    than the answer.  Every level appears, including one the regimen never assigns, so the
    shares in a row sum to one and a zero is legible as "not this arm" rather than as a
    level the fit forgot about.

    Deliberately a string and not a column per level: the level sets are per node, so
    numeric columns would be ragged across a frame whose rows are ``(regimen, time)`` pairs,
    and most of them empty.
    """
    if not assigned.size:
        return ""
    return ", ".join(
        f"{level}={float(np.mean(assigned == float(code))):.3g}"
        for code, level in enumerate(levels)
    )


def _node_kind(fit: Any, time: int) -> str:
    """``"mtp"``, ``"tilt"``, ``"policy"``, ``"rule"``, ``"held"`` or ``"label"``.

    The kind says what decided the arm at ``time``.  A modified treatment policy reads the
    unit's own treatment, and reports ``"mtp"``.  A policy node whose density was one-hot on
    every reachable row was resolved as a rule, and is reported as one, because the fit ran
    that rule's code.  On a held design a regimen with a rule, policy or modified treatment
    policy declares one node, the baseline decision.  Every later node repeats that decision
    and reports ``"held"``.
    """
    regimen = fit.regimen
    plan = getattr(regimen, "plan", None)
    if plan is not None and time > len(plan):
        return "held"
    if hasattr(regimen, "is_mtp") and regimen.is_mtp(time):
        return "mtp"
    if hasattr(regimen, "is_tilt") and regimen.is_tilt(time):
        return "tilt"
    if fit.policy and fit.policy[time - 1] is not None:
        return "policy"
    regimen = fit.regimen
    if hasattr(regimen, "is_rule") and (regimen.is_rule(time) or regimen.is_policy(time)):
        return "rule"
    return "label"


def _policy_shares(density: FloatArray, levels: Sequence[object], categorical: bool) -> float | str:
    """The mean policy probability of each level over the at-risk rows of a policy node."""
    if not density.shape[0]:
        return "" if categorical else float("nan")
    means = np.mean(density, axis=0)
    if not categorical:
        return float(means[1])
    return ", ".join(
        f"{level}={float(mean):.3g}" for level, mean in zip(levels, means, strict=True)
    )


def _share_trimmed(fit: Any, node: Any) -> float | None:
    """The share of the node's scored rows whose node ratio the trim moved, or ``None``.

    Rows of observation weight zero are left out, as they are from the threshold.  ``node`` is
    one of :attr:`~cleverly.longitudinal.RegimenFit.scored_nodes`: the followers of an
    iterated-mean step, or on a hazard fit the rows at risk with a nonzero clever weight.
    """
    trim = fit.ratio_trim
    if trim is None:
        return None
    moved = trim.trimmed[node.trained_on, node.time - 1]
    if trim.rows is not None:
        moved = moved[trim.rows[node.trained_on]]
    return float(np.mean(moved)) if moved.size else float("nan")


def _longitudinal_stagewise(result: Any) -> LongitudinalDiagnostics:
    """One row per node: how heavy the weights got and how much the bounds moved.

    ``max_weight`` and ``effective_n`` read ``step.clever``, and ``share_truncated`` reads
    ``fit.cumulative``.  These agree: ``1 / cumulative`` is ``step.clever`` on the
    followers, because a cross-fitted fit targets with the out-of-fold prefixes it reports.
    On a plan with a policy node ``step.clever`` is ``numerator / cumulative`` on the rows
    whose observed arm the plan supports.
    They are still read separately, because ``step.clever`` carries no unbounded
    counterpart, and a truncation share needs the bounded prefix against
    :attr:`~cleverly.longitudinal.RegimenFit.cumulative_unbounded` to say how far the
    bounds moved it.  ``share_at_risk_below_bound`` reads every unit at risk, not the
    scored rows: on a hazard fit those are the panel's rows at risk under the plan
    (:func:`~cleverly.longitudinal.sequential.at_risk_positivity`).
    """
    terms = () if result.msm is None else result.msm.terms
    epsilon_names = ("epsilon",) if result.msm is None else tuple(f"epsilon[{t}]" for t in terms)
    # One column shape for the whole frame rather than one per row: the level sets are a
    # property of the data, so whether a share is answerable by a single number is settled
    # before any node is read.
    # A mixed node has no level set (its components carry their own), and its policy is a
    # joint MTP, so it reads no levels below.
    data = result.data
    categorical = any(
        len(levels) > 2
        for time, levels in enumerate(data.treatment_levels, start=1)
        if data.node_kind(time) != "mixed"
    )
    rows = []
    lower = at_risk_threshold(
        at_risk_lower(result.config.g_bounds, result.config.g_bounds_spec),
        result.data.effective_n,
    )
    repeats = tuple(getattr(result, "_repeats", ()))
    at_risk = _at_risk_mechanism(repeats[0] if repeats else result)
    memo: dict[Any, Any] = {}
    # Read off the fit's own fields rather than the key it is filed under: on a curve fit
    # that key is the regimen *and* the horizon, and a ``regimen`` column carrying both would
    # be the one column here nobody could group by.
    for fit in result.fits.values():
        # A hazard fit has no fluctuation per node: one score per target sums over the
        # nodes, so its node rows carry no fitted ``epsilon`` and the fit's own verdict.
        hazard = fit.hazard
        # A separable run reads two levels at a node, and the column holds the larger share.
        positivity: dict[int, float] = {}
        for record in at_risk_positivity(fit, at_risk, lower, data, memo=memo) or ():
            share = max(record.treatment, record.censoring)
            positivity[record.time] = max(positivity.get(record.time, share), share)
        for step, node in zip(fit.steps or (None,) * fit.horizon, fit.scored_nodes, strict=True):
            positive = fit.obs_weights > 0
            followers = node.trained_on & positive
            eligible = node.at_risk & positive
            weights = (fit.obs_weights * node.clever)[followers]
            assigned = fit.assignment[eligible, node.time - 1]
            kind = _node_kind(fit, node.time)
            levels = (
                () if data.node_kind(node.time) == "mixed" else data.treatment_levels[node.time - 1]
            )
            assignment: float | str
            if kind == "mtp":
                # A modified treatment policy assigns no arm; its column reports the mean
                # raw ratio of the node over the at-risk rows, whose expectation is one when
                # the policy preserves the support.
                ratio = (
                    float(np.mean(fit.node_ratio[eligible, node.time - 1]))
                    if fit.node_ratio is not None and eligible.any()
                    else float("nan")
                )
                assignment = f"mean ratio={ratio:.3g}" if categorical else ratio
            elif kind in ("policy", "tilt"):
                density = fit.policy[node.time - 1][eligible]
                assignment = _policy_shares(density, levels, categorical)
            elif categorical:
                assignment = _assigned_shares(assigned, levels)
            else:
                assignment = float(np.mean(assigned == 1.0)) if assigned.size else float("nan")
            raw = fit.cumulative_unbounded[:, node.time - 1][followers]
            bounded = fit.cumulative[:, node.time - 1][followers]
            rows.append(
                LongitudinalStageRow(
                    regimen=fit.regimen.label,
                    cause=fit.cause,
                    horizon=fit.horizon if result.data.reports_curve else None,
                    time=node.time,
                    node_kind=kind,
                    n_followed=int(followers.sum()),
                    assignment=assignment,
                    max_weight=float(np.max(weights)) if weights.size else float("nan"),
                    effective_n=effective_sample_size(weights, on_degenerate=0.0),
                    share_truncated=_share_truncated(raw, bounded),
                    epsilon=(
                        (float("nan"),) * len(epsilon_names)
                        if step is None
                        else ()
                        if step.fluctuation is None
                        else tuple(float(value) for value in step.fluctuation.epsilon)
                    ),
                    converged=(
                        bool(hazard.converged)
                        if step is None
                        else None
                        if step.fluctuation is None
                        else bool(step.fluctuation.converged)
                    ),
                    sdr=None if step is None else _sdr_node_row(step, positive),
                    ipsi=None if step is None else _ipsi_node_row(result, fit, step),
                    share_trimmed=_share_trimmed(fit, node),
                    share_at_risk_below_bound=positivity.get(node.time),
                    unseen_history_share=(
                        None
                        if fit.unseen_history is None
                        else fit.unseen_history.nodes[node.time - 1].share
                    ),
                )
            )
    draws = [repeat.fits for repeat in repeats] or [result.fits]
    mechanisms = [_at_risk_mechanism(repeat) for repeat in repeats] or [at_risk]
    return LongitudinalDiagnostics(
        tuple(rows),
        epsilon_names,
        categorical,
        result.data.reports_curve,
        result.data.is_competing,
        result.data.backend,
        n_repeats=int(getattr(result, "n_repeats", 1)),
        draw_max_share_truncated=tuple(_max_share_truncated(fits) for fits in draws),
        draw_max_share_at_risk_below_bound=tuple(
            _max_share_at_risk(fits, mechanism, lower, data, memo)
            for fits, mechanism in zip(draws, mechanisms, strict=True)
        ),
        draw_converged=tuple(
            all(
                step.fluctuation is None or bool(step.fluctuation.converged)
                for fit in fits.values()
                for step in fit.steps
            )
            for fits in draws
        ),
    )


def _share_truncated(raw: FloatArray, bounded: FloatArray) -> float:
    """The share of rows whose cumulative probability the bounds moved.

    ``nan`` with no row, and when a mechanism that could not fit left a probability ``nan``:
    ``nan != nan`` would count every such row as truncated (X166-F4).  One non-finite row makes
    the share ``nan`` on purpose: a fitted mechanism leaves every trained row finite, so a
    partial ``nan`` means the share is not defined.
    """
    if not raw.size or not (np.isfinite(raw).all() and np.isfinite(bounded).all()):
        return float("nan")
    return float(np.mean(raw != bounded))


def _max_share_truncated(fits: Any) -> float:
    """The largest share of trained rows whose cumulative probability the bounds moved.

    The ``share_truncated`` column of :class:`LongitudinalDiagnostics`, read over the fits of
    one draw.  ``nan`` when no node has a trained row or no node's share is defined.
    """
    shares = [
        share
        for fit in fits.values()
        for step in fit.steps
        if not np.isnan(
            share := _share_truncated(
                fit.cumulative_unbounded[:, step.time - 1][step.trained_on & (fit.obs_weights > 0)],
                fit.cumulative[:, step.time - 1][step.trained_on & (fit.obs_weights > 0)],
            )
        )
    ]
    return max(shares) if shares else float("nan")


def _max_share_at_risk(
    fits: Any, mechanism: Any, lower: float, data: Any, memo: dict[Any, Any] | None = None
) -> float:
    """The largest ``share_at_risk_below_bound`` over the fits of one draw, or ``nan``."""
    shares = [
        max(record.treatment, record.censoring)
        for fit in fits.values()
        for record in at_risk_positivity(fit, mechanism, lower, data, memo=memo) or ()
    ]
    return max(shares) if shares else float("nan")


def _at_risk_mechanism(holder: Any) -> Any:
    """The mechanism the at-risk positivity check reads for a draw or a result.

    A collaborative survival fit's draw carries its full-set candidate
    (:attr:`~cleverly.longitudinal.LongitudinalRepeat.at_risk_mechanism`); every other fit
    reads the mechanism its diagnostics read.
    """
    mechanism = getattr(holder, "at_risk_mechanism", None)
    return holder.mechanism if mechanism is None else mechanism


def _sdr_node_row(step: Any, positive: np.ndarray) -> SDRNodeRow | None:
    """The transform diagnostics of one SDR node, or ``None`` on a targeted node."""
    if step.fluctuation is not None or step.regression_target is None:
        return None
    target = step.regression_target[step.trained_on & positive]
    predicted = step.initial[step.at_risk & positive]
    return SDRNodeRow(
        target_outside=_share_outside(target),
        target_min=float(np.min(target)) if target.size else float("nan"),
        target_max=float(np.max(target)) if target.size else float("nan"),
        prediction_outside=_share_outside(predicted),
        bound_binding=float("nan") if step.bound_binding is None else float(step.bound_binding),
    )


def _ipsi_node_row(result: Any, fit: Any, step: Any) -> IPSINodeRow | None:
    """The tilt diagnostics of one IPSI node, or ``None`` on any other fit."""
    if fit.mechanism_term is None:
        return None
    curve = np.var(fit.influence_curve_scaled)
    term = np.asarray(result.data.weights, dtype=float) * fit.mechanism_term[:, step.time - 1]
    share = float(np.var(term) / curve) if curve > 0.0 else float("nan")
    regimen = fit.regimen
    if not (hasattr(regimen, "is_tilt") and regimen.is_tilt(step.time)):
        return IPSINodeRow(float("nan"), float("nan"), share, float("nan"))
    odds = regimen.plan[step.time - 1].factors(result.data.treatment_levels[step.time - 1])
    q = np.asarray(fit.policy[step.time - 1], dtype=float)[step.at_risk]
    arm = np.nan_to_num(result.data.node_codes(step.time)[step.at_risk], nan=0.0)
    if q.shape[1] == 2:
        delta = float(odds[1] / odds[0])
        # The plan's tilt density inverts to the mechanism: pi = q / (delta (1 - q) + q).
        q1 = q[:, 1]
        pi = q1 / (delta * (1.0 - q1) + q1)
        factor = (delta * arm + 1.0 - arm) / (delta * pi + 1.0 - pi)
        degenerate = (q1 == 0.0) | (q1 == 1.0)
    else:
        # The density inverts to the mechanism by pi_a proportional to q_a / delta_a, and
        # sum_b q_b / delta_b = 1 / D, so the node factor delta_A / D is
        # delta_A sum_b q_b / delta_b.
        factor = odds[arm.astype(np.int64)] * (q / odds[None, :]).sum(axis=1)
        degenerate = np.any((q == 0.0) | (q == 1.0), axis=1)
    if not factor.size:
        return IPSINodeRow(float("nan"), float("nan"), share, float("nan"))
    return IPSINodeRow(
        tilt_factor_min=float(np.min(factor)),
        tilt_factor_max=float(np.max(factor)),
        mechanism_share=share,
        propensity_degenerate=float(np.mean(degenerate)),
    )


def _share_outside(values: FloatArray) -> float:
    """The share of ``values`` outside ``[0, 1]``, ``nan`` on an empty array."""
    if not values.size:
        return float("nan")
    return float(np.mean((values < 0.0) | (values > 1.0)))


def _msm_node_contributions(
    result: Any, msm_fit: Any, time: int
) -> tuple[FloatArray, FloatArray, Any]:
    """Per-unit pooled score and scale contributions for one longitudinal MSM node."""
    model = msm_fit.model
    weights = np.asarray(result.data.weights, dtype=float)
    contribution = np.zeros((result.data.n, model.n_terms), dtype=float)
    maximum = np.zeros_like(contribution)
    fluctuation = None
    for cell_index, (cell, cell_fit) in enumerate(zip(model.cells, msm_fit.fits, strict=True)):
        if cell.horizon < time:
            continue
        step = next(item for item in cell_fit.steps if item.time == time)
        fluctuation = step.fluctuation
        multiplier = weights * model.weights[:, cell_index] * step.clever
        design = msm_fit.fluctuation_design[:, cell_index, :]
        residual = step.pseudo_outcome - step.targeted
        contribution += multiplier[:, None] * design * residual[:, None]
        maximum += np.abs(multiplier[:, None] * design)
    if fluctuation is None:  # pragma: no cover - a model cell always reaches its own nodes
        raise RuntimeError(f"the longitudinal MSM has no live cell at time {time}")
    return contribution, maximum, fluctuation


def _longitudinal_msm_scores(result: Any, *, tolerance: float) -> LongitudinalScoreDiagnostics:
    """Pooled component-wise node diagnostics for a longitudinal working model.

    One ``"solver"`` row per node and term, in sample or cross-fitted.  The score is taken
    against :attr:`~cleverly.longitudinal.msm.MSMRegimenFit.fluctuation_design`, the
    covariate the last pass fluctuated along.
    """
    rows = []
    for draw, msm_fits in _draw_artifacts(result, "msm_fits"):
        rows.extend(_msm_score_rows(result, msm_fits, tolerance=tolerance, draw=draw))
    return LongitudinalScoreDiagnostics(tuple(rows), tolerance, result.data.backend)


def _draw_artifacts(result: Any, field: str) -> list[tuple[int | None, Any]]:
    """``(draw, artifact)`` per draw of the split: ``draw`` is ``None`` on a one-draw fit."""
    repeats = tuple(getattr(result, "_repeats", ()))
    if len(repeats) <= 1:
        return [(None, getattr(result, field))]
    return [(index, getattr(repeat, field)) for index, repeat in enumerate(repeats, start=1)]


def _msm_score_rows(
    result: Any, msm_fits: Any, *, tolerance: float, draw: int | None
) -> list[LongitudinalScoreRow]:
    """The working-model solver rows of one draw."""
    rows = []
    for msm_fit in msm_fits:
        if msm_fit.hazard is not None:
            rows.extend(_hazard_msm_score_rows(result, msm_fit, tolerance=tolerance, draw=draw))
            continue
        times = sorted({step.time for fit in msm_fit.fits for step in fit.steps})
        for time in times:
            contribution, maximum, fluctuation = _msm_node_contributions(result, msm_fit, time)
            pooled_score = np.mean(contribution, axis=0)
            pooled_scale = np.mean(maximum, axis=0)
            for component, term in enumerate(msm_fit.model.terms):
                converged = bool(fluctuation.converged)
                solver_score = abs(float(pooled_score[component]))
                solver_relative = solver_score / max(float(pooled_scale[component]), 1e-300)
                rows.append(
                    LongitudinalScoreRow(
                        None,
                        msm_fit.cause,
                        None,
                        time,
                        term,
                        "solver",
                        float(result.scaler.range * solver_score),
                        solver_relative,
                        converged,
                        converged and solver_relative <= tolerance,
                        int(fluctuation.n_iter),
                        fluctuation.failure,
                        draw,
                        getattr(fluctuation, "rule_ratio", None),
                        getattr(fluctuation, "outcome_floor", None),
                    )
                )
    return rows


def _hazard_msm_score_rows(
    result: Any, msm_fit: Any, *, tolerance: float, draw: int | None
) -> list[LongitudinalScoreRow]:
    """One solver row per term of a hazard working model, at its last horizon.

    The walk solves one score per coefficient and cause, summed over every cell and node,
    so each row reads the walk's record for ``(term, cause)``.
    """
    record = msm_fit.hazard
    time = max(cell.horizon for cell in msm_fit.model.cells)
    converged = bool(record.converged)
    rows = []
    for term in msm_fit.model.terms:
        index = record.targets.index((term, msm_fit.cause))
        score = abs(float(record.score[index]))
        relative = score / max(float(record.score_scale[index]), 1e-300)
        rows.append(
            LongitudinalScoreRow(
                None,
                msm_fit.cause,
                None,
                time,
                term,
                "solver",
                float(result.scaler.range * score),
                relative,
                converged,
                converged and relative <= tolerance,
                int(record.n_iter),
                record.failure,
                draw,
                getattr(record, "rule_ratio", None),
                getattr(record, "outcome_floor", None),
            )
        )
    return rows


def _hazard_score_row(result: Any, fit: Any, *, tolerance: float) -> LongitudinalScoreRow:
    """The one solver row of a hazard fit's target.

    A hazard fit solves one score per regimen, cause and horizon, summed over the nodes up
    to the horizon, so the row sits at the horizon node.  A separable fit solves one per
    hazard factor, and the row reports the larger relative score of the two.  ``converged``
    is the targeting record's verdict over every target it solved together: a one-step walk and a
    per-horizon Newton solve stop on the largest relative score of their targets.  On a
    backward pass (covariates after baseline) the row's relative score is the largest of the
    target's node walks, each on its own scale, and its score stays the share-weighted sum.
    """
    record = fit.hazard
    # A separable fit records one score per hazard factor, ``(label, cause, horizon, factor)``;
    # the row reports the factor whose relative score is larger.
    key = (fit.regimen.label, fit.cause, fit.horizon)
    indices = [i for i, entry in enumerate(record.targets) if tuple(entry[:3]) == key]
    if not indices:
        # A regimen that shares another's walk (``SurvivalCTMLE`` runs one search per arm,
        # so two regimens on one arm hold the same record) reads the targets filed under the
        # regimen that ran it, at its own cause and horizon.
        owners = {entry[0] for entry in record.targets if tuple(entry[1:3]) == key[1:]}
        if len(owners) != 1:
            raise ValueError(
                f"the targeting record of {fit.regimen.label!r} holds no target at cause "
                f"{fit.cause!r} and horizon {fit.horizon} that one regimen owns"
            )
        key = (owners.pop(), fit.cause, fit.horizon)
        indices = [i for i, entry in enumerate(record.targets) if tuple(entry[:3]) == key]
    for label, cause, horizon, value in record.limit_targets:
        if (label, cause, horizon) != key:
            continue
        separate = not isinstance(value, int)
        if separate:
            kind = "at a bound, from a separate pass"
        elif fit.hazard_limit_excluded:
            kind = f"at a bound that excludes limit {value}, not solved"
        else:
            kind = f"at limit {value}, not solved"
        ok = value.converged if separate else True
        return LongitudinalScoreRow(
            fit.regimen.label,
            fit.cause,
            fit.horizon,
            fit.horizon,
            kind,
            "solver",
            0.0,
            0.0,
            ok,
            ok,
            value.n_iter if separate else 0,
            value.failure if separate else None,
        )
    scores = [abs(float(record.score[i])) for i in indices]
    relatives = [
        score / max(float(record.score_scale[i]), 1e-300)
        for i, score in zip(indices, scores, strict=True)
    ]
    worst = int(np.argmax(relatives))
    score, relative = scores[worst], relatives[worst]
    if record.nodes:
        # A backward pass sums each node walk's score and scale; a stalled node would be
        # diluted by the others, so the row reads the largest node relative score.
        relative = max(
            abs(float(node.score[i])) / max(float(node.score_scale[i]), 1e-300)
            for node in record.nodes
            for i, entry in enumerate(node.targets)
            if tuple(entry[:3]) == key
        )
    converged = bool(record.converged)
    return LongitudinalScoreRow(
        fit.regimen.label,
        fit.cause,
        fit.horizon,
        fit.horizon,
        None,
        "solver",
        float(result.scaler.range * score),
        relative,
        converged,
        converged and relative <= tolerance,
        int(record.n_iter),
        record.failure,
        rule_ratio=getattr(record, "rule_ratio", None),
        outcome_floor=getattr(record, "outcome_floor", None),
    )


def _longitudinal_scores(result: Any, *, tolerance: float) -> LongitudinalScoreDiagnostics:
    """Every node's targeting verdicts: one row per question the node's fit poses.

    The solver gate is a *conjunction*, and deliberately so.  Sequential targeting settles
    against its own ``tol`` -- ``1e-10``, far tighter than the default asked for here -- so
    requiring ``converged`` as well leaves the default verdict exactly what it was while
    letting a caller tighten it.  Gating on the relative score alone would do the opposite: a
    node whose Newton step failed but whose residual score happens to sit under a loose
    tolerance would be reported as passing, which is the one answer this diagnostic must
    never give.

    A node gets one solver row, in sample or cross-fitted, per regimen or per working-model
    term.  A cross-fitted node's one pooled fluctuation solves the node's score over every
    follower against the stitched out-of-fold predictions, so that score is the equation
    the node solved.  A misplaced fold changes the stitched ``initial`` array itself, which
    ``tests/unit/test_pooled_longitudinal_targeting.py`` checks against a longhand
    recursion.
    """
    if result.msm is not None:
        return _longitudinal_msm_scores(result, tolerance=tolerance)

    rows = []
    for draw, fits in _draw_artifacts(result, "fits"):
        rows.extend(_score_rows(result, fits, tolerance=tolerance, draw=draw))
    return LongitudinalScoreDiagnostics(tuple(rows), tolerance, result.data.backend)


@dataclass(frozen=True)
class _FittedDraws:
    """The parts of a longitudinal fit its score rows read, before the result is built."""

    data: Any
    scaler: Any
    msm: Any
    _repeats: tuple[Any, ...]

    @property
    def fits(self) -> Any:
        return self._repeats[0].fits

    @property
    def msm_fits(self) -> Any:
        return self._repeats[0].msm_fits


def _fitted_scores(
    data: Any, scaler: Any, msm: Any, repeats: Sequence[Any], *, tolerance: float
) -> LongitudinalScoreDiagnostics:
    """The score rows of a fit's draws, as ``diagnostics.score_equations()`` reports them.

    The fit reads them before it builds its result, so its support label states the verdict
    of the report a caller sees (X182-F10).
    """
    return _longitudinal_scores(
        _FittedDraws(data, scaler, msm, tuple(repeats)), tolerance=tolerance
    )


def _score_rows(
    result: Any, fits: Any, *, tolerance: float, draw: int | None
) -> list[LongitudinalScoreRow]:
    """The solver rows of one draw."""
    rows = []
    for fit in fits.values():
        if fit.hazard is not None:
            rows.append(_hazard_score_row(result, fit, tolerance=tolerance))
            continue
        for step in fit.steps:
            fluctuation = step.fluctuation
            horizon = fit.horizon if result.data.reports_curve else None
            converged = bool(fluctuation.converged)
            solver_relative = float(fluctuation.relative_score_norm)
            rows.append(
                LongitudinalScoreRow(
                    fit.regimen.label,
                    fit.cause,
                    horizon,
                    step.time,
                    None,
                    "solver",
                    float(result.scaler.range * float(fluctuation.score_norm)),
                    solver_relative,
                    converged,
                    converged and solver_relative <= tolerance,
                    int(fluctuation.n_iter),
                    fluctuation.failure,
                    draw,
                    getattr(fluctuation, "rule_ratio", None),
                    getattr(fluctuation, "outcome_floor", None),
                )
            )
    return rows


def _nuisance_row(
    *,
    role: str,
    time: int,
    report: NuisanceModelReport,
    loss_name: str,
    evaluation: EvaluationBasis,
    n: int,
    regimen: str | None = None,
    cause: str | None = None,
    horizon: int | None = None,
) -> LongitudinalNuisanceRow:
    """Bind one shared nuisance report to its longitudinal coordinates.

    ``mse`` holds one quantity: the square loss of a node regression.  A mechanism row has
    no square loss, so it reports ``nan`` rather than borrowing the Brier value that
    :func:`~cleverly.validation.nuisance._binary_report` also emits.  ``frame["mse"].max()``
    therefore answers about node regressions alone.
    """
    regression = role in {"outcome", "pseudo_outcome", "hazard"}
    return LongitudinalNuisanceRow(
        regimen=regimen,
        cause=cause,
        horizon=horizon,
        time=time,
        n=n,
        mse=(
            report.metrics.get("mse", report.metrics.get("brier", float("nan")))
            if regression
            else float("nan")
        ),
        role=role,
        evaluation=evaluation,
        loss_name=loss_name,
        loss=report.metrics[loss_name],
        model=report,
    )


def _treatment_report(result: Any, time: int, mask: BoolArray) -> NuisanceModelReport | None:
    """Observed-law treatment report, including multinomial negative log likelihood.

    A continuous node reports the negative log likelihood of its binned density, and
    ``None`` on the classifier route, which fits no density.  A mixed node on the density
    route reports the negative log likelihood of its joint law, the categorical factor times
    each dose's density at the observed value, and ``None`` on the classifier route.
    """
    mechanism = result.mechanism
    data = result.data
    if data.node_kind(time) == "mixed":
        components = data.node_components(time)
        doses = [component.name for component in components if component.continuous]
        if (time, doses[0]) not in mechanism.densities or data.component_atoms(time):
            # The classifier route fits no density.  A dose with declared atoms has a mixed
            # factor whose atom probabilities the mechanism does not keep, so its
            # likelihood against the dominating measure is not reported.
            return None
        natural = np.nan_to_num(data.node_values(time), nan=0.0)
        # Every plan's denominator factor at a mixed node on the density route is the
        # categorical factor at the observed cell.
        observed = np.array(next(iter(mechanism.treatment[time - 1].values())), dtype=float)
        for index, component in enumerate(components):
            if component.continuous:
                density = mechanism.densities[(time, component.name)]
                observed = observed * density.density_at(natural[:, index])
        values = np.clip(observed, 1e-300, None)
        log_loss = float(-np.average(np.log(values[mask]), weights=data.weights[mask]))
        learner_weights, learner_risks = _aggregate_learner_info(
            mechanism.treatment_diagnostics[time - 1]
        )
        return NuisanceModelReport(
            name=f"treatment[t={time}]",
            kind="conditional density",
            metrics={"log_loss": log_loss},
            calibration={},
            learner_weights=learner_weights,
            learner_risks=learner_risks,
        )
    if data.is_continuous_node(time):
        density = mechanism.densities.get((time, data.treatment_names[time - 1]))
        if density is None:
            return None
        dose = np.nan_to_num(data.node_codes(time), nan=0.0)
        values = np.clip(density.density_at(dose), 1e-300, None)
        log_loss = float(-np.average(np.log(values[mask]), weights=result.data.weights[mask]))
        learner_weights, learner_risks = _aggregate_learner_info(())
        return NuisanceModelReport(
            name=f"treatment[t={time}]",
            kind="conditional density",
            metrics={"log_loss": log_loss},
            calibration={},
            learner_weights=learner_weights,
            learner_risks=learner_risks,
        )
    probabilities = np.asarray(mechanism.treatment_observed[time - 1], dtype=float)
    actual = np.nan_to_num(result.data.node_codes(time), nan=0.0).astype(np.int64)
    diagnostics = (
        mechanism.treatment_diagnostics[time - 1]
        if time <= len(mechanism.treatment_diagnostics)
        else ()
    )
    name = f"treatment[t={time}]"
    if probabilities.shape[1] == 2:
        return _binary_report(
            name,
            probabilities[:, 1],
            actual == 1,
            result.data.weights,
            diagnostics,
            mask=mask,
            folds=result.folds.assignment,
            cluster=result.data.cluster,
        )

    # A multinomial fit has no privileged arm. Report its source-backed proper loss and
    # do not manufacture binary AUC or calibration-slope semantics from top-class
    # confidence. Armwise calibration is a separate report design, not a scalar model row.
    #
    # The clip is the one ``_binary_report`` uses, so a row labelled ``log_loss`` names the
    # same formula whichever branch its node took.
    rows = np.arange(result.data.n)
    observed = np.clip(probabilities[rows, actual], 1e-12, 1.0 - 1e-12)
    log_loss = float(-np.average(np.log(observed[mask]), weights=result.data.weights[mask]))
    learner_weights, learner_risks = _aggregate_learner_info(diagnostics)
    return NuisanceModelReport(
        name=name,
        kind="multinomial probability",
        metrics={"log_loss": log_loss},
        calibration={},
        learner_weights=learner_weights,
        learner_risks=learner_risks,
    )


def _censoring_row(
    result: Any,
    time: int,
    at_risk: Any,
    rows: list[LongitudinalNuisanceRow],
    omissions: list[LongitudinalNuisanceOmission],
    evaluation: EvaluationBasis,
) -> None:
    """The censoring factor's row at ``time``, or the omission that replaces it."""
    mechanism = result.mechanism
    if not result.data.censoring_names:
        return
    if time in mechanism.no_censoring_nodes:
        omissions.append(LongitudinalNuisanceOmission("censoring", time, LONGITUDINAL_NO_CENSORING))
        return
    if time in mechanism.known_censoring_nodes:
        omissions.append(
            LongitudinalNuisanceOmission("censoring", time, LONGITUDINAL_KNOWN_MECHANISM)
        )
        return
    if time in mechanism.no_censoring_folds:
        omissions.append(
            LongitudinalNuisanceOmission("censoring", time, LONGITUDINAL_NO_CENSORING_IN_FOLD)
        )
    diagnostics = (
        mechanism.censoring_diagnostics[time - 1]
        if time <= len(mechanism.censoring_diagnostics)
        else ()
    )
    # On a fit that eliminates causes, ``censoring_observed`` is the product of the two
    # retention factors; the censoring row scores the censoring factor alone.
    alone = mechanism.censoring_factor_observed
    report = _binary_report(
        f"censoring[t={time}]",
        alone[time - 1] if alone else mechanism.censoring_observed[time - 1],
        result.data.censoring_target[:, time - 1],
        result.data.weights,
        diagnostics,
        mask=at_risk,
        folds=result.folds.assignment,
        cluster=result.data.cluster,
    )
    rows.append(
        _nuisance_row(
            role="censoring",
            time=time,
            report=report,
            loss_name="log_loss",
            evaluation=evaluation,
            n=int(at_risk.sum()),
        )
    )


def _competing_row(
    result: Any,
    time: int,
    at_risk: Any,
    rows: list[LongitudinalNuisanceRow],
    omissions: list[LongitudinalNuisanceOmission],
    evaluation: EvaluationBasis,
) -> None:
    r"""The prevented-cause factor's row at ``time``, on a fit that eliminates causes.

    The factor :math:`P(D_t = 0 \mid H_t, C_t = 1)` is fitted on the rows that passed the
    censoring node, against the composite retention, so it is scored there.
    """
    data = result.data
    mechanism = result.mechanism
    if not data.eliminated or data.retained is None:
        return
    if time in mechanism.no_competing_nodes:
        omissions.append(LongitudinalNuisanceOmission("competing", time, LONGITUDINAL_NO_PREVENTED))
        return
    if time in mechanism.no_competing_folds:
        omissions.append(
            LongitudinalNuisanceOmission("competing", time, LONGITUDINAL_NO_PREVENTED_IN_FOLD)
        )
    passed = at_risk & data.retained[:, time - 1]
    diagnostics = (
        mechanism.competing_diagnostics[time - 1]
        if time <= len(mechanism.competing_diagnostics)
        else ()
    )
    report = _binary_report(
        f"competing[t={time}]",
        mechanism.competing_observed[time - 1],
        data.uncensored[:, time - 1],
        data.weights,
        diagnostics,
        mask=passed,
        folds=result.folds.assignment,
        cluster=data.cluster,
    )
    rows.append(
        _nuisance_row(
            role="competing",
            time=time,
            report=report,
            loss_name="log_loss",
            evaluation=evaluation,
            n=int(passed.sum()),
        )
    )


def _longitudinal_nuisances(result: Any) -> LongitudinalNuisanceDiagnostics:
    from ..riesz.assessment import strategy
    from ..riesz.report import REPRESENTER_OMISSION, representer_rows

    rows: list[LongitudinalNuisanceRow] = []
    omissions: list[LongitudinalNuisanceOmission] = []
    evaluation: EvaluationBasis = "out_of_fold" if result.folds.n_folds > 1 else "in_sample"
    mechanism = result.mechanism
    fit_masks = result.data.regimen_masks(result.data.treatment)
    # A direct riesz_tmle fit learns each node's representer without a mechanism, so it
    # has no treatment or censoring model to report (plan 6.2).
    learned = strategy(result) == "direct"
    if learned:
        omissions.append(LongitudinalNuisanceOmission("treatment", None, REPRESENTER_OMISSION))
        if result.data.censoring_names:
            omissions.append(LongitudinalNuisanceOmission("censoring", None, REPRESENTER_OMISSION))
    for time in range(1, result.data.n_times + 1 if not learned else 1):
        at_risk = fit_masks.uncensored[:, time - 1] & fit_masks.event_free[:, time - 1]
        held = result.data.is_held_node(time)
        declared = time in mechanism.known_treatment_nodes
        report = None if held or declared else _treatment_report(result, time, at_risk)
        if held:
            omissions.append(
                LongitudinalNuisanceOmission("treatment", time, LONGITUDINAL_HELD_DECISION)
            )
        elif declared:
            omissions.append(
                LongitudinalNuisanceOmission("treatment", time, LONGITUDINAL_KNOWN_MECHANISM)
            )
        elif report is None:
            omissions.append(
                LongitudinalNuisanceOmission("treatment", time, LONGITUDINAL_CLASSIFIER_RATIO)
            )
        else:
            rows.append(
                _nuisance_row(
                    role="treatment",
                    time=time,
                    report=report,
                    loss_name="log_loss",
                    evaluation=evaluation,
                    n=int(at_risk.sum()),
                )
            )

        _censoring_row(result, time, at_risk, rows, omissions, evaluation)
        _competing_row(result, time, at_risk, rows, omissions, evaluation)

    if not result.data.censoring_names:
        omissions.append(
            LongitudinalNuisanceOmission("censoring", None, LONGITUDINAL_CENSORING_NOT_FITTED)
        )

    if result.config.estimator == "ipw":
        omissions.append(
            LongitudinalNuisanceOmission("outcome", None, LONGITUDINAL_NO_OUTCOME_REGRESSION)
        )
        return LongitudinalNuisanceDiagnostics(tuple(rows), result.data.backend, tuple(omissions))
    if result.config.estimator == "parametric_gformula":
        omissions.append(
            LongitudinalNuisanceOmission("outcome", None, LONGITUDINAL_SIMULATED_MODELS)
        )
        return LongitudinalNuisanceDiagnostics(tuple(rows), result.data.backend, tuple(omissions))

    for fit in result.fits.values():
        for step in fit.steps:
            mask = step.trained_on
            role = "outcome" if step.time == fit.horizon else "pseudo_outcome"
            name = (
                f"{role}[regimen={fit.regimen.label}, t={step.time}"
                + (f", cause={fit.cause}" if fit.cause is not None else "")
                + (f", horizon={fit.horizon}" if result.data.reports_curve else "")
                + "]"
            )
            binary = role == "outcome" and result.data.family == "binomial"
            # What the regression was fitted to.  On a cross-fitted fit each fold regresses
            # its own untargeted recursion, so the pooled-targeted `pseudo_outcome` is not
            # that target and scoring `initial` against it would mix two recursions.
            target = (
                step.pseudo_outcome if step.regression_target is None else step.regression_target
            )
            if constant_target(target, mask & (fit.obs_weights > 0.0)) is not None:
                omissions.append(
                    LongitudinalNuisanceOmission(
                        role,
                        step.time,
                        LONGITUDINAL_CONSTANT_TARGET,
                        regimen=fit.regimen.label,
                        cause=fit.cause,
                        horizon=fit.horizon if result.data.reports_curve else None,
                    )
                )
                continue
            if step.constant_folds:
                omissions.append(
                    LongitudinalNuisanceOmission(
                        role,
                        step.time,
                        LONGITUDINAL_CONSTANT_TARGET_IN_FOLD,
                        regimen=fit.regimen.label,
                        cause=fit.cause,
                        horizon=fit.horizon if result.data.reports_curve else None,
                        folds=step.constant_folds,
                    )
                )
            report = (
                _binary_report(
                    name,
                    step.initial,
                    target,
                    result.data.weights,
                    step.learner_diagnostics,
                    mask=mask,
                    folds=result.folds.assignment,
                    cluster=result.data.cluster,
                )
                if binary
                else _continuous_report(
                    name,
                    step.initial,
                    target,
                    result.data.weights,
                    step.learner_diagnostics,
                    mask=mask,
                    # A cross-fitted regression is tested against its fold's own composed
                    # target, with one intercept per fold (X130 Part C plan, sec. 2.3); an
                    # in-sample one keeps the untested slope alone.
                    folds=result.folds.assignment if evaluation == "out_of_fold" else None,
                    cluster=result.data.cluster,
                )
            )
            rows.append(
                _nuisance_row(
                    role=role,
                    time=step.time,
                    report=report,
                    loss_name="brier" if binary else "mse",
                    evaluation=evaluation,
                    n=int(mask.sum()),
                    regimen=fit.regimen.label,
                    cause=fit.cause,
                    horizon=fit.horizon if result.data.reports_curve else None,
                )
            )
    spread_rows, spread_omission = _spread_rows(result)
    if result.initial_hazards is not None:
        _hazard_nuisances(result, evaluation, rows, omissions)
    return LongitudinalNuisanceDiagnostics(
        tuple(rows),
        result.data.backend,
        tuple(omissions),
        n_repeats=int(result.n_repeats),
        repeat_spread=spread_rows,
        repeat_spread_omission=spread_omission,
        representers=representer_rows(result),
        networks=_networks(result),
        stacks=_stacks(result),
    )


def _reported_joint(result: Any) -> Any:
    """The reported draw's joint-path record, ``None`` off a joint fit."""
    repeats = getattr(result, "_repeats", ())
    return getattr(repeats[REPORTED_DRAW - 1], "joint", None) if repeats else None


def _networks(result: Any) -> tuple[Any, ...]:
    """The reported draw's per-fold network training records on a joint fit."""
    joint = _reported_joint(result)
    return () if joint is None else tuple(joint.networks)


def _stacks(result: Any) -> dict[tuple[str, int], Any]:
    """The reported draw's stack records on a ``joint_initial="stack"`` fit."""
    joint = _reported_joint(result)
    return {} if joint is None else dict(joint.stacks)


def _hazard_nuisances(
    result: Any,
    evaluation: EvaluationBasis,
    rows: list[LongitudinalNuisanceRow],
    omissions: list[LongitudinalNuisanceOmission],
) -> None:
    """One ``"hazard"`` row per node and cause of a hazard fit.

    Each row scores the regression the learner fitted: the pseudo-hazard
    :math:`\\rho_j = \\lambda_j / (1 - \\sum_{i < j} \\lambda_i)` at the observed treatment,
    against the event of cause ``j``, on the rows at risk with no event of an earlier cause
    at the node.  A node and cause whose training rows held no event fits no learner and
    reports :data:`LONGITUDINAL_CONSTANT_TARGET`.
    """
    from ..longitudinal.hazard import event_indicators

    initial = result.initial_hazards
    at_risk, events = event_indicators(result.data)
    if initial.observed is not None:
        # The fit kept the hazards at each unit's observed treatment: a continuous or mixed
        # baseline node has no levels, and the slots of a treatment at several nodes are
        # regimen paths, which a unit's observed path need not follow.
        hazards = initial.observed
    else:
        # A held design: the observed baseline level is the unit's treatment at every node.
        observed = np.asarray(np.nan_to_num(result.data.treatment[:, 0], nan=0.0), dtype=np.int64)
        hazards = initial.hazards[np.arange(result.data.n), :, observed, :]
    causes: tuple[str | None, ...] = result.data.cause_labels or (None,)
    empty = set(initial.no_event_nodes)
    position = 0
    for time in range(1, result.data.n_times + 1):
        earlier = np.zeros(result.data.n, dtype=bool)
        taken = np.zeros(result.data.n)
        for index, cause in enumerate(causes):
            mask = at_risk[:, time - 1] & ~earlier
            event = events[:, time - 1, index]
            target = event > 0
            hazard = hazards[:, time - 1, index]
            diagnostics = initial.diagnostics[position] if initial.diagnostics else ()
            position += 1
            if (time, index) in empty:
                omissions.append(
                    LongitudinalNuisanceOmission(
                        "hazard", time, LONGITUDINAL_CONSTANT_TARGET, cause=cause
                    )
                )
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    rho = np.where(taken < 1.0, hazard / (1.0 - taken), 0.0)
                report = _binary_report(
                    f"hazard[t={time}" + (f", cause={cause}" if cause is not None else "") + "]",
                    np.clip(rho, 0.0, 1.0),
                    event,
                    result.data.weights,
                    diagnostics,
                    mask=mask,
                    folds=result.folds.assignment,
                    cluster=result.data.cluster,
                )
                rows.append(
                    _nuisance_row(
                        role="hazard",
                        time=time,
                        report=report,
                        loss_name="log_loss",
                        evaluation=evaluation,
                        n=int(mask.sum()),
                        cause=cause,
                    )
                )
            taken = taken + hazard
            earlier = earlier | target
    _continuation_omissions(result, causes, omissions)


def _continuation_omissions(
    result: Any,
    causes: tuple[str | None, ...],
    omissions: list[LongitudinalNuisanceOmission],
) -> None:
    """One omission per node before the last horizon, regimen and cause of a fit whose
    covariates after baseline give it continuation fits."""
    from ..longitudinal.hazard_backward import later_covariates

    if not later_covariates(result.data):
        return
    labels: dict[str, int] = {}
    for fit in result.fits.values():
        label = fit.regimen.label
        labels[label] = max(labels.get(label, 0), int(fit.horizon))
    for label, t_max in labels.items():
        for time in range(1, t_max):
            omissions.extend(
                LongitudinalNuisanceOmission(
                    "continuation",
                    time,
                    LONGITUDINAL_CONTINUATION_NOT_SCORED,
                    regimen=label,
                    cause=cause,
                )
                for cause in causes
            )
