r"""Sequential regression: the backward recursion a longitudinal fit is built on.

The longitudinal g-formula is an iterated conditional expectation.  With
:math:`H_t = (W, L_1, A_1, C_1, \ldots, L_t)` the history just before the treatment
decision at time :math:`t`, and :math:`\bar a` a regimen,

.. math::

    \bar Q_{T+1} &= Y \\
    \bar Q_t(H_t) &= E\bigl[\bar Q_{t+1} \bigm| H_t,\, A_t = a_t,\, C_t = 1\bigr],
        \qquad t = T, \ldots, 1 \\
    \Psi(P) &= E\bigl[\bar Q_1(H_1)\bigr]

so the whole parameter is :math:`T` ordinary regressions run backwards, each one's
prediction the next one's outcome (Bang & Robins 2005).  Each regression is fitted on the
units that followed :math:`\bar a` and stayed under observation through :math:`t`, and
predicts for the units that did so through :math:`t - 1` -- which are exactly the units
the *previous* step is fitted on, and is what makes the recursion close.

That is the untargeted substitution estimator.  It does not generally solve the efficient
influence-curve equation.  Targeting solves that equation.  At each step the initial regression
is fluctuated along

.. math::

    \operatorname{logit} \bar Q^*_t = \operatorname{logit} \bar Q_t + \epsilon_t,

by logistic loss weighted with

.. math::

    h_t = \frac{\mathbb 1\{\bar A_t = \bar a_t,\, \bar C_t = 1\}}
               {\prod_{s \le t} g_s(a_s \mid H_s)\, c_s(H_s, a_s)}

whose score is the :math:`t`-th term of the efficient influence function

.. math::

    D^*(O) = \sum_{t=1}^{T} h_t \bigl(\bar Q^*_{t+1} - \bar Q^*_t\bigr)
             + \bar Q^*_1(H_1) - \Psi.

Solving all :math:`T` of them makes the estimator solve :math:`P_n D^* = 0`, which is
what buys the asymptotic linearity the reported variance assumes.  This placement of
:math:`h_t` in the loss follows the canonical ``ltmle::UpdateQ`` algorithm.  Putting it
in the submodel gives the same score at zero but a different finite-sample substitution
path.  Note the recursion
carries the *targeted* prediction forward, not the initial one: the outcome of step
:math:`t` is :math:`\bar Q^*_{t+1}`, so a residual left by one step is regressed away by
the next rather than accumulating.

With outer cross-fitting the recursion splits in two, following the cross-fitted
construction of Díaz, Williams, Hoffman and Schenck (2023, *JASA* 118(542), Section 5.2,
Steps 1-4).  First,
fold :math:`k` runs an *untargeted* backward recursion on its training complement: each
node regresses fold :math:`k`'s own untargeted prediction from the node after it, so no
held-out row enters any regression that predicts it.  The held-out predictions of the
``K`` folds are stitched into one out-of-fold initial estimate per node.  Second, one
pooled fluctuation per node, from :math:`t = T` down to :math:`1`, targets those stitched
predictions over *every* follower.  Its offset is the stitched initial prediction, its
outcome is the pooled targeted prediction from :math:`t + 1`, and its loss weight is the
out-of-fold cumulative mechanism.  Each fold's initial nuisance fit is therefore fixed given its
training rows, which is the conditional-independence step in the proof of the paper's
Theorem 3.  The pooled coefficient still depends on the full sample, as the theorem permits,
and its fluctuation solves :math:`P_n D^* = 0` exactly as the single-fold fit does.

The clever covariate is the reciprocal of a **cumulative** product, and that is the whole
positivity story of a longitudinal fit: :math:`T` probabilities multiply, so a mechanism
that looks harmless node by node can leave a handful of units carrying most of the
weight.  :attr:`RegimenFit.max_weight` and the effective sample size it implies are
reported for that reason rather than as decoration.

**A survival outcome** puts an absorbing :math:`Y_t` at every node, and the parameter
becomes the cumulative risk at a horizon :math:`k`,
:math:`\Psi_k(P) = P(Y_k^{\bar a} = 1)`.  The recursion above generalises by seeding
:math:`\bar Q_{k+1} = 0` and composing the event indicator into the pseudo-outcome:

.. math::

    Z_t &= Y_t + (1 - Y_t)\, \bar Q^*_{t+1} \\
    \bar Q_t(H_t) &= E\bigl[Z_t \bigm| H_t,\, A_t = a_t,\, C_t = 1\bigr]

fitted on the units at risk entering :math:`t` -- event-free through :math:`t - 1`, which
is one node *earlier* than the censoring factor, because a unit that has the event at
:math:`t` is exactly the observation that it happened and belongs in that regression.  So
one backward pass answers one horizon, and a curve is :math:`k` of them; the mechanism is
fitted once and shared across all of them, which is where the cost would otherwise be.

Note what does **not** change.  ``1{event-free through t-1}`` is a function of
:math:`H_t` -- it is part of the history, not an intervened node -- so it enters the
*indicator* of :math:`h_t` and never its denominator.  The cumulative product is still
over the :math:`2T` treatment and censoring factors, and the positivity assumption a
survival fit makes is the one an end-of-study fit makes.

**A known policy** at a node replaces the assigned arm by a draw from a density
:math:`q_t(\cdot \mid H_t)` that is fixed before the fit (Díaz, Williams, Hoffman and
Schenck 2023, Section 2 and Theorem 3, with the randomizer integrated out).  Write
:math:`\pi_t(a \mid H_t)` for the node's intervention density: the indicator of the assigned
arm at a label or rule node, and :math:`q_t` at a policy node.  Three things change.  The
regression at a policy node is fitted once with the current arm as a column, and the node
carries the policy-weighted mean of its per-arm predictions,
:math:`\bar Q_t(H_t) = \sum_a q_t(a \mid H_t)\, Q_t(a, H_t)`.  The clever covariate becomes
the ratio :math:`\prod_{s \le t} \pi_s(A_s \mid H_s) / \prod_{s \le t} g_s c_s` at the
observed arms, whose denominator alone is bounded.  And a row stays in the plan while its
observed arm has positive intervention density, which generalises "followed".  The
fluctuation keeps its intercept, offset and loss-weight placement, and moves every arm's
prediction by the same coefficient, as ``lmtp``'s update does.  A plan without a policy node
runs none of this, and its arrays are the ones it had before policies existed.

**Observation weights** are a tilt of the population and not a further node.  Every
regression here -- each mechanism factor, the outcome, every pseudo-outcome -- is fitted by
weighted loss, each node's fluctuation solves the weighted score
:math:`\sum_i w_i h_t(i) (Z_t(i) - \bar Q^*_t(i)) = 0`, the plug-in is a weighted average,
and the reported curve is :math:`w_i D^*(O_i)` with :math:`w` normalised to mean one.  So
the parameter is the one :mod:`cleverly.data.weighting` states, evaluated on the tilted law
at every node at once.  What a weight is emphatically **not** is a factor in
:math:`h_t`: the clever covariate's denominator is the :math:`2T` mechanism factors and
nothing else, and putting :math:`w` there would divide the estimating equation by the tilt
it is supposed to apply.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from .._refusal import Refusal
from .._typing import BoolArray, FloatArray, IntArray, Learner
from .._warnings import warn as _warn
from ..data.known_mechanism import (
    divided_censoring_at,
    divided_treatment_at,
    tilted_censoring_at,
    tilted_treatment_at,
)
from ..data.validate import arm_indicators, component_dose_layout
from ..data.weighting import effective_sample_size, positive_rows
from ..estimators._nuisance import ConstantFit, Design, cross_fit_predictions, fit_mixed_density
from ..exceptions import (
    CapabilityError,
    ConvergenceWarning,
    DataError,
    LongitudinalError,
    RefusalReason,
)
from ..fluctuation._score import (
    STOP_CONTEXT_MISSING,
    StopContext,
    relative_score,
    rule_ratio_at,
    score_columns,
    score_scale,
)
from ..fluctuation.iterative import (
    Fluctuation,
    FoldFluctuation,
    InitialFit,
    joined_floor,
    joined_separation,
    solve_fluctuation,
)
from ..fluctuation.submodel import Submodel
from ..inference.fold_covariance import FoldTransfer
from ..interventions.joint_density import (
    JointBranch,
    JointDensityParts,
    JointEvaluation,
    NodeLayout,
    evaluate_joint_density,
    warn_unsupported_values,
)
from ..interventions.policy import (
    JointPolicy,
    _atom_index,
    _policy_steps,
    _refuse_undeclared_atoms,
    branch_ratio,
    check_component_atoms,
    check_declared_atoms,
    check_observed_support,
    component_atom_layout,
    component_support_layout,
    induced_probabilities,
    joint_branches,
    joint_policy_moves,
    lazy_frame,
    policy_branches,
    policy_moves_dose,
    refuse_component_atoms,
)
from ..learners._keeping import file_constant, held_out, kept_as
from ..learners.crossfit import Folds
from ..learners.density import (
    ConditionalDensity,
    MixedDensity,
    bin_edges,
    bin_occupancy,
    default_density_bins,
    fit_conditional_density,
)
from ..learners.density_ratio import classifier_ratio
from ..learners.super_learner import SuperLearnerDiagnostics
from ..utils.bounds import (
    CUMULATIVE_BOUND_CAP,
    OutcomeFloor,
    OutcomeScaler,
    bound,
    resolve_g_bounds,
    resolve_outcome_floor,
)
from ..utils.parallel import map_parallel
from ..utils.phases import (
    PhaseProfile,
    collect_phases,
    merge_worker_phases,
    phase,
    profiling,
)
from ._fit_cache import cached
from ._node_widths import width_log
from .data import CovariateHistoryRows, HistoryRows, LongitudinalData, PlanRows, RegimenMasks
from .pooled_hazards import PooledCensoring, fit_pooled_censoring
from .ratio_trim import RatioTrim, bound_implied
from .regimen import DynamicRegimen, Plan, Regimen, RegimenSpec

if TYPE_CHECKING:
    from ..inference.node_variance import NodeLoadings
    from .hazard import HazardFit
    from .separable import _FactorRecord
    from .unseen_history import UnseenHistory

__all__ = [
    "BOUND_EXCLUDES_DATA",
    "AtRiskPositivity",
    "FitSimulation",
    "FoldRecursionCell",
    "Mechanism",
    "NodeBound",
    "NodeInputs",
    "RegimenFit",
    "SequentialStep",
    "StitchedInitial",
    "at_risk_lower",
    "at_risk_positivity",
    "at_risk_threshold",
    "fit_mechanism",
    "fit_regimen",
    "known_product_refusal",
    "node_stop_context",
    "outcome_design",
    "preflight_declared_doses",
    "preflight_known_mechanisms",
    "preflight_mechanism_support",
    "preflight_terminal_outcomes",
    "prepare_node",
    "seed_carried",
    "stitch_fold_assignments",
    "untargeted_fold_recursions",
    "untargeted_recursion",
]


#: Filler for a prediction at a row the estimator never reads -- a unit censored before
#: the node in question.  Any finite number in ``(0, 1)`` would do; a half keeps ``logit``
#: at zero, so a filled row cannot make a Newton step look large.
_FILLER = 0.5

#: What a refusal about one outer training fold may offer.  The split is drawn from the
#: seed and, with ``id=``, the cluster labels, and reads no treatment, outcome or
#: covariate, so a fold count or a seed found by trying them until one fits would choose
#: the partition by the values it must not read.  ``n_folds=1`` is the in-sample fit,
#: which draws no split at all.
_CROSS_FIT_NODE_REMEDY = (
    "The split reads no treatment, outcome or covariate, so trying fold counts or seeds "
    "until one fits would choose the partition by the values it must not read. Fit in sample "
    "(CrossFitting(enabled=False), or n_folds=1 on the engine), or {alternative}."
)

#: The key under which a node's single counterfactual prediction is filed on its
#: :class:`~cleverly.fluctuation.iterative.InitialFit` and
#: :class:`~cleverly.fluctuation.submodel.Submodel`.
#:
#: An index, **not a treatment level**, and that is the point: under a dynamic rule
#: different units are assigned different arms at the same node, so there is no level to
#: key by.  ``mtp_submodel`` keys by shift index for the same reason.  Nothing observable
#: depends on the value -- ``check_arms`` requires only that it be a float, and
#: ``check_matching_arms`` only that the fit and the submodel agree on it.
_REGIMEN_ARM = 0.0


def _probe_arms(width: int) -> tuple[float, ...]:
    """The fluctuation keys of a tuned node's ``width`` probe predictions.

    Each tuning slot of the node (:func:`_probe_slots`) has two: its boundary and its last
    moved dose.  The keys are negative, so they collide with neither the observed arm nor a
    policy arm.
    """
    return tuple(-1.0 - float(index) for index in range(width))


def _policy_arm(code: int) -> float:
    """The fluctuation key of a policy node's per-arm prediction at level ``code``.

    Offset by one from :data:`_REGIMEN_ARM`, which keeps the observed-arm prediction, so the
    two kinds of key cannot collide.  Like that key it is an index and not a treatment
    level.  :func:`~cleverly.fluctuation.iterative.apply_logistic` moves every key by the
    same step along the same covariate, and the score reads the observed key alone, so a
    per-arm key changes no coefficient.
    """
    return 1.0 + float(code)


def _internal_prediction_key(labels: Sequence[str], role: str) -> str:
    """Return a private prediction key that cannot collide with a regimen label."""
    occupied = set(labels)
    key = f"__cleverly_{role}__"
    while key in occupied:
        key += "_"
    return key


@dataclass(frozen=True)
class Mechanism:
    """Out-of-fold treatment and censoring probabilities, evaluated at each regimen.

    ``treatment[t][label]`` is
    :math:`P(A_t = d_t(H_t) \\mid H_t, \\bar A_{t-1} = \\bar d_{t-1})`
    with the earlier treatments set to the plan's ``values``, and
    ``censoring[t][label]`` is :math:`P(C_t = 1 \\mid H_t, \\bar A_t = \\bar a_t)`.  At a
    label or rule node ``values`` is what the regimen would have assigned.  At a policy node
    it is the observed arm, so both are evaluated at the observed history there.  One
    model per node serves every regimen: the *fit* is shared, and only where it is
    evaluated differs.

    Both are indexed from zero by node, so ``treatment[0]`` is the mechanism at
    :math:`t = 1`.

    Parameters
    ----------
    treatment : tuple of dict of str to FloatArray
        Regimen treatment probabilities at each node.
    censoring : tuple of dict of str to FloatArray
        Regimen retention probabilities at each node.
    treatment_observed : tuple of FloatArray
        Out-of-fold treatment probability matrices at the observed histories.
    censoring_observed : tuple of FloatArray
        Out-of-fold retention probabilities at the observed treatment histories.
    treatment_diagnostics : tuple of tuple of SuperLearnerDiagnostics
        Learner diagnostics from each treatment node and fitted fold.
    censoring_diagnostics : tuple of tuple of SuperLearnerDiagnostics
        Learner diagnostics from each censoring node and fitted fold.
    policy_numerators : dict of str to dict of int to FloatArray
        Ratio numerators of the modified treatment policy nodes, by plan and node.
    densities : dict of int to ConditionalDensity
        Out-of-fold conditional densities of the continuous nodes.
    no_censoring_nodes : tuple of int
        Censoring nodes with no censored unit in the eligible sample.
    no_censoring_folds : dict of int to tuple of int
        By censoring node, the training folds with no censored unit.
    known_treatment_nodes : tuple of int
        Treatment nodes whose factor is the declared known mechanism.
    known_censoring_nodes : tuple of int
        Censoring nodes whose factor is the declared known retention probability.
    ratio_trims : dict of str to RatioTrim
        By plan label, the trimmed per-node density ratios of a fit with ``ratio_trim=``.
    treatment_models : tuple
        The in-sample fitted treatment model of each node, or ``None`` at a node that fits
        none.  Empty unless :func:`fit_mechanism` was asked to keep them.
    censoring_models : tuple
        The in-sample fitted censoring model of each censoring node, or ``None`` at a node
        that fits none.  Empty unless :func:`fit_mechanism` was asked to keep them.
    """

    treatment: tuple[dict[str, FloatArray], ...]
    censoring: tuple[dict[str, FloatArray], ...]
    #: Out-of-fold probability matrix at the observed history and treatment, one per
    #: node. Empty only on a hand-built mechanism.
    treatment_observed: tuple[FloatArray, ...] = ()
    #: Out-of-fold retention probability at the observed treatment history, one per
    #: censoring node. Empty for complete data and on a hand-built mechanism.
    censoring_observed: tuple[FloatArray, ...] = ()
    #: Super Learner diagnostics from the same treatment fits that produced
    #: ``treatment_observed``. The inner tuple contains one record per fitted fold.
    treatment_diagnostics: tuple[tuple[SuperLearnerDiagnostics, ...], ...] = ()
    #: Super Learner diagnostics from the same censoring fits that produced
    #: ``censoring_observed``. Empty for complete data and for a non-Super-Learner fit.
    censoring_diagnostics: tuple[tuple[SuperLearnerDiagnostics, ...], ...] = ()
    #: By plan label, by node counted from one, the ratio numerator of a modified treatment
    #: policy node: :math:`g^d_t(A_t \mid H_t)` read from the out-of-fold multinomial at a
    #: categorical node, and :math:`r_t = g^d_t / g_t` from the out-of-fold density or
    #: classifier at a continuous one.  Empty without a policy node.
    policy_numerators: dict[str, dict[int, FloatArray]] = field(default_factory=dict)
    #: The out-of-fold conditional density of each continuous component on the density
    #: route, keyed by ``(node counted from one, component column)``.  A continuous node
    #: has one key, its treatment column; a mixed node has one per dose, each the density of
    #: the dose given the history, the categorical components and the earlier doses.  Empty
    #: without a continuous component.
    densities: dict[tuple[int, str], ConditionalDensity | MixedDensity] = field(
        default_factory=dict
    )
    #: The censoring nodes, counted from one, at which no eligible unit was censored.  The
    #: eligible sample is the rows at risk before the node, with positive weight.  Such a
    #: node's factor is exactly one at every plan, and no learner is fitted there
    #: (``survtmle`` sets ``G_dC = 1`` at ``t = 1`` and has a ``noCens`` branch for the same
    #: case).  The nuisance report shows an omission in place of a model row.
    no_censoring_nodes: tuple[int, ...] = ()
    #: By censoring node, counted from one, the one-based training folds of a cross-fitted
    #: fit that held no censored unit while the eligible sample did.  Each such fold predicts
    #: retention exactly one, which is its empirical rate, and fits no learner.
    no_censoring_folds: dict[int, tuple[int, ...]] = field(default_factory=dict)
    #: The treatment nodes, counted from one, whose factor is the mechanism the data declares
    #: known (:attr:`~cleverly.longitudinal.data.LongitudinalData.known_mechanisms`).  No
    #: learner is fitted there, and the nuisance report shows an omission.
    known_treatment_nodes: tuple[int, ...] = ()
    #: The censoring nodes, counted from one, whose factor is a declared retention probability.
    known_censoring_nodes: tuple[int, ...] = ()
    #: By plan label, the trimmed per-node density ratios of a fit with ``ratio_trim=``
    #: (:mod:`cleverly.longitudinal.ratio_trim`).  Empty without a trim, and then every
    #: cumulative product is the shipped one.
    ratio_trims: dict[str, RatioTrim] = field(default_factory=dict)
    #: By node, the in-sample fitted treatment model, which a stacked estimating equation
    #: reads (:mod:`cleverly.longitudinal.baselines`).  ``None`` at a node that fits no model.
    treatment_models: tuple[Any, ...] = ()
    #: By censoring node, the in-sample fitted retention model, as ``treatment_models``.
    censoring_models: tuple[Any, ...] = ()
    #: By node, the ``(n, K_t)`` retention at each arm of the node, after the observed earlier
    #: history, at a node where some plan draws its arm from a stochastic policy.  It is the
    #: product with the competing factor, as :attr:`censoring`.  ``None`` at every other node,
    #: where nothing predicts it (a declared or pooled retention) and where the estimator has no
    #: rule that reads it.  Empty for complete data.
    retention_by_arm: tuple[FloatArray | None, ...] = ()
    #: On data that eliminates competing causes, by node, the competing factor
    #: :math:`P(D_t = 0 \mid H_t, C_t = 1)` at each plan's arms.  :attr:`censoring` already
    #: holds its product with the censoring factor.  Empty on every other fit.
    competing: tuple[dict[str, FloatArray], ...] = ()
    #: The competing factor at the observed history, one per node, as
    #: :attr:`censoring_observed`.
    competing_observed: tuple[FloatArray, ...] = ()
    #: The censoring factor alone at the observed history, one per node, before the product
    #: with the competing factor.  The mechanism diagnostics score it against
    #: :attr:`~cleverly.longitudinal.data.LongitudinalData.censoring_target`.  Empty on
    #: every fit that eliminates no cause, where :attr:`censoring_observed` is that factor.
    censoring_factor_observed: tuple[FloatArray, ...] = ()
    #: Super Learner diagnostics of the competing factor's fits.
    competing_diagnostics: tuple[tuple[SuperLearnerDiagnostics, ...], ...] = ()
    #: By node, the in-sample fitted competing-factor model, as ``censoring_models``.
    competing_models: tuple[Any, ...] = ()
    #: The nodes, counted from one, at which no eligible unit had an eliminated event, so
    #: the competing factor is exactly one and no learner is fitted.
    no_competing_nodes: tuple[int, ...] = ()
    #: By node, the training folds of a cross-fitted fit with no eliminated event.
    no_competing_folds: dict[int, tuple[int, ...]] = field(default_factory=dict)
    #: By plan label, by continuous node counted from one, by ``(source plan label, branch)``,
    #: the plan's ratio :math:`r_t` evaluated at the source plan's policy dose
    #: :math:`d_t(A_t, H_t)` of that branch: what the policy-weighted variance reads
    #: (:mod:`cleverly.longitudinal.policy_variance`).  Filled only when
    #: :func:`fit_mechanism` is asked for it, and empty on every other fit.
    shifted_ratios: dict[str, dict[int, dict[tuple[str, int], FloatArray]]] = field(
        default_factory=dict
    )
    #: By node column, the Kish effective sample size of the tilt classifier's weights
    #: ``v = w / g0`` on its training rows, at each node whose declaration is read in the
    #: sample beside weights (``mechanism_law="sample"``).  It is the overlap diagnostic of
    #: the tilt: a value far below the rows at risk means a few rows carry the classifier.
    #: Empty on every other fit.
    tilt_effective_n: dict[str, float] = field(default_factory=dict)

    def cumulative(
        self, data: LongitudinalData, plan: Plan, bounds: tuple[float, float]
    ) -> FloatArray:
        r"""``(n, T)`` cumulative product :math:`\prod_{s \le t} g_s c_s`, bounded.

        The raw factors are multiplied first and each cumulative prefix is then truncated
        into ``bounds``.  This is the ``CalcCumG`` convention of R's canonical ``ltmle``
        implementation and the meaning of that package's ``gbounds`` argument: bounds on
        estimated *cumulative* probabilities.  Bounding every factor first is a different
        regularisation whose discrepancy is invisible at one time point and grows with
        the number of treatment and censoring nodes.

        The arm is read per *unit*, since a dynamic rule assigns different units
        different arms at the same node.  That selection has already happened by the time
        this runs: :func:`fit_mechanism` picks each row's assigned column out of the
        node's multinomial, so what is multiplied here is
        :math:`g_t(d_t(H_t) \mid H_t)` itself.  There is no branch on the arm left to
        take, which is what makes the categorical case the same expression as the binary
        one rather than a generalisation of it.
        """
        return self.cumulative_with_unbounded(data, plan, bounds)[1]

    def cumulative_with_unbounded(
        self,
        data: LongitudinalData,
        plan: Plan,
        bounds: tuple[float, float],
    ) -> tuple[FloatArray, FloatArray]:
        """Raw and bounded cumulative mechanism probabilities for one regimen.

        Keeping the raw prefix is not optional diagnostic bookkeeping: without it a
        result cannot distinguish a naturally small path probability from one replaced
        by the configured floor.  :meth:`cumulative` retains its historical bounded-only
        interface and delegates here.  An odds tilt node's factor is never bounded, so the
        product leaves it out.

        On a plan with a ratio trim (:attr:`ratio_trims`) the raw prefix is the cumulative
        mechanism the trimmed ratio implies, :meth:`RatioTrim.implied_cumulative`, and the
        bound applies to it.  On a row whose ratios were never trimmed it is the raw prefix.
        On a trimmed row of a plan with a policy node only the lower bound applies: there
        the implied mechanism :math:`\\pi / \\tilde R` is no probability, since the policy
        density sits in the numerator, and an upper bound of one would restore the
        untrimmed weight.
        """
        return cached(
            "cumulative",
            (self, data, plan),
            tuple(bounds),
            lambda: self._trimmed_cumulative(data, plan, bounds),
        )

    def _trimmed_cumulative(
        self,
        data: LongitudinalData,
        plan: Plan,
        bounds: tuple[float, float],
    ) -> tuple[FloatArray, FloatArray]:
        """:meth:`cumulative_with_unbounded`, computed."""
        raw, bounded = self._cumulative_with_unbounded(data, plan, bounds)
        trim = self.ratio_trims.get(plan.label)
        if trim is None:
            return raw, bounded
        density = plan.intervention_density(data)
        implied = trim.implied_cumulative(np.cumprod(density, axis=1, dtype=np.float64), raw)
        touched = np.logical_or.accumulate(trim.trimmed, axis=1)
        return implied, bound_implied(implied, touched, bounds, has_policy=plan.has_policy)

    def _cumulative_with_unbounded(
        self,
        data: LongitudinalData,
        plan: Plan,
        bounds: tuple[float, float],
    ) -> tuple[FloatArray, FloatArray]:
        """The shipped raw and bounded cumulative products, before any ratio trim."""
        lower, upper = bounds
        running = np.ones(data.n)
        raw_columns = []
        bounded_columns = []
        for time in range(1, data.n_times + 1):
            treatment = self.treatment[time - 1][plan.label]
            censoring = self.censoring[time - 1][plan.label]
            if not plan.is_tilt_node(time):
                running = running * treatment
            if data.censoring_names:
                running = running * censoring
            raw_columns.append(running)
            bounded_columns.append(bound(running, lower, upper))
        return np.column_stack(raw_columns), np.column_stack(bounded_columns)


#: The warning and the failure text of a node whose declared bound excludes the data.
BOUND_EXCLUDES_DATA = (
    "the declared node bound at {t!r} excludes the data: the weighted mean outcome of the "
    "{arm} followers at that node, {m:.4g}, lies outside ({l:g}, {u:g}), so no fluctuation "
    "inside the bound solves the score equation. Widen node_bounds at {t!r}."
)


@dataclass(frozen=True)
class NodeBound:
    """One node's declared outcome bound, on the fit's ``[0, 1]`` scale and as declared.

    Parameters
    ----------
    lower : float
        The lower bound on the ``[0, 1]`` scale the recursion works in.
    upper : float
        The upper bound on that scale.  It exceeds ``lower``.
    time : float
        The grid time the bound was declared at, as the refusal and the warning name it.
    reported : tuple of float
        The ``(lower, upper)`` pair on the reported outcome scale.
    outcome : OutcomeScaler
        The outcome transformation, which maps a mean back to the reported scale.
    """

    lower: float
    upper: float
    time: float
    reported: tuple[float, float]
    outcome: OutcomeScaler

    @property
    def span(self) -> float:
        """The width ``upper - lower`` on the ``[0, 1]`` scale."""
        return self.upper - self.lower

    def scale(self, values: FloatArray) -> FloatArray:
        """Map values from the node's bound onto ``[0, 1]``: ``(v - lower) / span``."""
        return np.asarray((values - self.lower) / self.span, dtype=float)

    def unscale(self, values: FloatArray) -> FloatArray:
        """Map values from ``[0, 1]`` back into the bound: ``lower + span * v``."""
        return np.asarray(self.lower + self.span * values, dtype=float)


@dataclass(frozen=True)
class _NodeRegression:
    """One node's fitted regression, before any targeting quantities are built."""

    time: int
    at_risk: BoolArray
    trained_on: BoolArray
    fitted_on: BoolArray
    pseudo_outcome: FloatArray
    initial: FloatArray
    learner_diagnostics: tuple[SuperLearnerDiagnostics, ...] = ()
    #: ``(n, K_t)`` per-arm predictions at a policy node, ``None`` elsewhere.
    initial_by_arm: FloatArray | None = None
    #: The policy-weighted mean of ``initial_by_arm``, ``None`` off a policy node.
    initial_marginal: FloatArray | None = None
    #: ``(n, 2)`` predictions at the boundary :math:`c_t(H_t)` and at the last moved dose
    #: :math:`e_t(H_t)` of a tuned node with the population target, ``None`` elsewhere.
    probes: FloatArray | None = None
    #: The policy-weighted mean under the carry plan, a cross-fitted tuned plan's map at
    #: the fold's own training tuner, which the fold's earlier regression reads.  ``None``
    #: when the fold carries ``initial_marginal``.
    carry_marginal: FloatArray | None = None
    #: ``(n, K_t)`` predictions at every arm of a deterministic horizon, from the regression
    #: a plan assigning that arm there fits, when the caller asked for them.  ``None``
    #: elsewhere.
    arm_predictions: FloatArray | None = None
    #: The in-sample fitted model, when the caller asked to keep it: the learner, a
    #: :class:`~cleverly.estimators._nuisance.ConstantFit`, or ``None`` at a node whose
    #: target held one value 0 or 1 on every fit row.
    model: Any = None


@dataclass(frozen=True)
class NodeInputs:
    """Everything one node of the backward recursion needs before it is fluctuated.

    The split exists because *what* is fluctuated at a node is not always one regimen.
    A plain fit solves one score equation per node per regimen and can do the regression
    and the fluctuation in one breath; a working model over regimens
    (:mod:`cleverly.longitudinal.msm`) solves ``p`` equations per node **pooled across
    the declared plans**, so it needs every plan's regression at a node in hand before
    any of them is updated.  Both read the same regressions, from here.

    ``counterfactual`` is :math:`1/\\prod g` on the at-risk set and zero elsewhere -- the
    inverse-probability loss weight the *update* is fitted with.  ``clever`` is that
    masked down to the units that actually followed, which is the multiplier in the EIF
    and score.  On a plan with a policy node both carry the ratio numerator
    :math:`\\prod \\pi`, and "followed" means that the observed arm has positive
    intervention density at every node so far.  The logistic submodel itself is an
    intercept shift; putting ``clever`` in that submodel instead would solve the same
    score along a different path and cease to match the loss-weighted update in canonical
    R ``ltmle``.

    Parameters
    ----------
    time : int
        One-based node index.
    at_risk : BoolArray
        Rows whose histories remain observed and regimen-consistent at this node.
    trained_on : BoolArray
        Rows that followed the regimen through this node.
    fitted_on : BoolArray
        Rows this node's regression was fitted on, and the rows its fluctuation solves
        over. A node built here is a single-fold node, so these are the followers.
    pseudo_outcome : FloatArray
        Target supplied to the node regression.
    initial : FloatArray
        Initial node prediction before targeting.
    counterfactual : FloatArray
        Cumulative inverse-probability loss weight on the at-risk rows.
    clever : FloatArray
        Counterfactual weight restricted to rows that followed the regimen.
    learner_diagnostics : tuple of SuperLearnerDiagnostics
        Learner diagnostics from each fitted fold of the node regression.
    initial_by_arm : FloatArray or None
        ``(n, K_t)`` initial predictions at each level of a policy node, ``None`` elsewhere.
    initial_marginal : FloatArray or None
        The policy-weighted mean of ``initial_by_arm``, ``None`` off a policy node.
    policy : FloatArray or None
        The ``(n, K_t)`` policy density at a policy node, ``None`` elsewhere.
    """

    time: int
    at_risk: BoolArray
    #: Every row that followed the regimen through this node.  ``clever`` is nonzero
    #: exactly here, whichever rows the regression was fitted on.
    trained_on: BoolArray
    #: The rows the regression was fitted on, which equal ``trained_on`` here.  A
    #: cross-fitted fit builds no node inputs inside a fold: its one pooled fluctuation per
    #: node solves over every follower, against the stitched out-of-fold predictions.
    fitted_on: BoolArray
    pseudo_outcome: FloatArray
    initial: FloatArray
    counterfactual: FloatArray
    clever: FloatArray
    #: Super Learner diagnostics from this node's regression, one per fitted fold.
    learner_diagnostics: tuple[SuperLearnerDiagnostics, ...] = ()
    initial_by_arm: FloatArray | None = None
    initial_marginal: FloatArray | None = None
    policy: FloatArray | None = None
    #: ``(n, 2)`` initial predictions at :math:`c_t` and :math:`e_t` of a tuned node with
    #: the population target, moved by the node's fluctuation.  ``None`` elsewhere.
    probes: FloatArray | None = None


@dataclass(frozen=True)
class SequentialStep:
    """One retained node of the backward recursion.

    ``trained_on``, ``at_risk`` and ``clever`` may be shared with the same node's step at
    another horizon or cause and read-only, and ``targeted`` may be the same array as the
    fluctuation record's observed and regimen-arm results; copy before writing.

    Parameters
    ----------
    time : int
        One-based node index.
    trained_on : BoolArray
        Rows eligible for the node regression.
    at_risk : BoolArray
        Rows whose history is observed and consistent with the regimen.
    pseudo_outcome : FloatArray
        Outcome of the node fluctuation and of the influence curve's node term.
    initial : FloatArray
        Initial node prediction before targeting.
    targeted : FloatArray
        Node prediction after targeting, at the arm the row took under the plan.  At a
        policy node that is the observed arm, and the influence curve's residual reads it.
    clever : FloatArray
        Cumulative inverse-probability multiplier on regimen followers.  On a plan with a
        policy node it is the cumulative ratio, the policy numerator over the bounded
        mechanism.
    fluctuation : Fluctuation or None
        Targeting solve retained for this node.  ``None`` on a sequentially doubly robust
        fit, which solves no fluctuation (:mod:`cleverly.longitudinal.sdr`).
    learner_diagnostics : tuple of SuperLearnerDiagnostics
        Learner diagnostics from each fitted fold of the node regression.
    constant_folds : tuple of int
        The one-based outer folds whose training rows held one target value, 0 or 1.
    regression_target : FloatArray or None
        Target the node regression was fitted to, when it differs from ``pseudo_outcome``.
    marginal : FloatArray or None
        At a policy node, the policy-weighted mean of the targeted per-arm predictions,
        which the node carries to the earlier node and which the plug-in reads at the first
        node.  ``None`` elsewhere.
    targeted_by_arm : FloatArray or None
        ``(n, K_t)`` targeted predictions at each level of a policy node, ``None``
        elsewhere.
    initial_by_arm : FloatArray or None
        ``(n, K_t)`` initial predictions at each level of a policy node, the arrays the
        fluctuation moved into ``targeted_by_arm``.  ``None`` elsewhere.
    transform : FloatArray or None
        On a sequentially doubly robust fit, the node's transformed outcome
        :math:`\\varphi_t` of Díaz, Williams, Hoffman and Schenck (2023, Equation (4)),
        filled with ``0.5`` off ``at_risk``.  ``None`` on a targeted fit.
    bound_binding : float or None
        On a sequentially doubly robust fit, the share of the followed paths that start at
        this node whose partial mechanism product ``g_bounds`` moved.  ``None`` on a
        targeted fit.

    Attributes
    ----------
    n_trained : int
    value : FloatArray
    """

    time: int
    #: Rows eligible for the regression: followed the regimen and stayed under
    #: observation through this node.  With cross-fitting, each outer model uses the
    #: eligible rows in its training complement, and the one pooled fluctuation of the
    #: node solves its score over all of them.
    trained_on: BoolArray
    #: Rows whose history at this node is observed and regimen-consistent -- the set the
    #: regression *predicts* for, and the population the assigned arm is a statement
    #: about.  Equal to the previous node's ``trained_on`` on an end-of-study fit, which
    #: is what closes the recursion; on a survival fit it is that set less the units that
    #: had the event there, which closes it just as well and is the general statement.
    at_risk: BoolArray
    #: What this node's fluctuation was fitted *to*: the later node's targeted prediction
    #: on an end-of-study fit, and on a survival one the composition
    #: :math:`Z_t = Y_t + (1 - Y_t)\\,\\bar{Q}^*_{t+1}`.  Stored rather than recomputed
    #: because the influence curve's ``t``-th term needs the same quantity, and the one
    #: place this recursion could silently disagree with itself is by composing the
    #: pseudo-outcome twice and composing it differently.  On a single-fold fit the node
    #: regression was fitted to this array too.
    pseudo_outcome: FloatArray
    #: The stitched out-of-fold regression on a cross-fitted fit, and the in-sample one at
    #: a single fold.  Filled with ``0.5`` off ``at_risk``.
    initial: FloatArray
    targeted: FloatArray
    clever: FloatArray
    #: ``None`` on a sequentially doubly robust fit, which targets nothing: its
    #: ``targeted`` is ``initial`` and its estimate is the mean of :attr:`transform`.
    fluctuation: Fluctuation | None
    #: Super Learner diagnostics retained from the regression that produced ``initial``.
    learner_diagnostics: tuple[SuperLearnerDiagnostics, ...] = ()
    #: On a cross-fitted fit, the one-based outer folds whose positive-weight training
    #: rows held one target value, 0 or 1, at this node.  Each such fold's regression is
    #: that value (:func:`constant_target`), and the nuisance report records the folds.
    constant_folds: tuple[int, ...] = ()
    #: What the node regression was fitted to, where that is not ``pseudo_outcome``.  On a
    #: cross-fitted fit each fold regresses its own *untargeted* recursion, so row ``i``
    #: holds the target that row ``i``'s held-out fold composed from that fold's untargeted
    #: prediction at the later node.  A nuisance-loss diagnostic compares ``initial``
    #: against this array.  ``None`` on a single-fold fit, whose regression target is
    #: ``pseudo_outcome``.
    regression_target: FloatArray | None = None
    marginal: FloatArray | None = None
    targeted_by_arm: FloatArray | None = None
    initial_by_arm: FloatArray | None = None
    #: The transformed outcome of a sequentially doubly robust fit.  The node's regression
    #: was fitted to it composed with the node's event, and its first-node mean is the
    #: estimate.
    transform: FloatArray | None = None
    #: The share of followed ``(row, s)`` paths from this node whose partial mechanism
    #: product the bounds moved, on a sequentially doubly robust fit.
    bound_binding: float | None = None
    #: ``(n, 2)`` predictions at the boundary :math:`c_t(H_t)` and at the last moved dose
    #: :math:`e_t(H_t)` of a tuned node with the population target: targeted on a targeted
    #: fit, the fold regression's on a sequentially doubly robust one.  ``None`` elsewhere.
    probes: FloatArray | None = None
    #: On a fold-average plan, the coefficient of each outer fold's own fluctuation at this
    #: node, in fold order.  Empty elsewhere.
    fold_epsilon: tuple[float, ...] = ()

    @property
    def n_trained(self) -> int:
        return int(self.trained_on.sum())

    @property
    def value(self) -> FloatArray:
        """What the node carries: ``marginal`` at a policy node, else ``targeted``."""
        return self.targeted if self.marginal is None else self.marginal


class BoundaryCell(NamedTuple):
    """One node cell whose regression read a constant 0 or 1, as the node supplement reads it."""

    #: The one-based node.
    time: int
    #: ``(n,)`` the rows the cell's regression was fitted on.
    rows: BoolArray
    #: The value the cell's target held there, 0 or 1.
    value: float
    #: How many residuals of the cell the curve drops: one at an iterated-mean node, and on a
    #: hazard fit the number of causes held at zero plus one when the all-cause hazard is held
    #: at one.
    terms: int = 1
    #: ``(n,)`` :math:`\omega_i`, the clever weight the regimen would give each row in this cell,
    #: with the treatment chance before ``g_bounds`` and a ratio trim: ``inf`` where that chance
    #: is zero.  ``None`` with a :attr:`mass` where that weight is not known for a row that does
    #: not follow: the rows are then ordered by their coefficient in the cell.
    order: FloatArray | None = None
    #: ``(n,)`` :math:`M_i`, the plug-in mass of each row in this cell: its weight times the
    #: regimen's probability of the cell times the fitted probability of being event-free before
    #: the node.  ``None`` keeps the binomial part of the supplement alone.
    mass: FloatArray | None = None


class ScoredNode(NamedTuple):
    """One node whose score a fit solved, as the diagnostics read it."""

    #: The one-based node.
    time: int
    #: The rows at risk at the node.
    at_risk: BoolArray
    #: The rows the node's score sums over.
    trained_on: BoolArray
    #: ``(n,)`` the clever covariate, zero off ``trained_on``.
    clever: FloatArray


class AtRiskPositivity(NamedTuple):
    """How many units at risk at one node have a plan factor below the lower bound.

    :func:`at_risk_positivity` returns one per checked node of a fit, and on a separable
    run one per checked node of each treatment level the target reads.
    """

    #: The one-based node.
    time: int
    #: The rows at risk at the node: observed, and following the plan through ``time - 1``.
    n_at_risk: int
    #: The share of those rows whose probability of the plan's treatment at the node is
    #: below the lower bound.  At a node that draws, the mean probability the plan gives the
    #: levels whose own probability is below the bound.
    treatment: float
    #: The same share for the probability of staying uncensored (and, with an eliminated
    #: competing event, of not having it) at the node; ``0.0`` without censoring.
    censoring: float
    #: Whether the node's treatment factor is a declared known mechanism.
    treatment_known: bool
    #: Whether the node's censoring factor is a declared known retention probability.
    censoring_known: bool
    #: On a separable run, the treatment level code whose static arm the record reads;
    #: ``None`` on every other fit.
    level: int | None = None
    #: Whether the plan draws its treatment at the node, from a policy or a modified
    #: treatment policy over a categorical treatment.
    drawn: bool = False


def _decision_node(fit: RegimenFit, time: int) -> int:
    """The node whose decision ``time`` carries.

    On a held design the plan declares the baseline decision only, and every later node
    repeats it, so a later node is read at the decision it repeats.
    """
    plan = getattr(fit.regimen, "plan", None)
    return min(time, len(plan)) if plan else time


def _policy_density(fit: RegimenFit, time: int) -> FloatArray | None:
    """The ``(n, K_t)`` density the plan draws from at node ``time``, or ``None``."""
    return fit.policy[time - 1] if time <= len(fit.policy) else None


def _skips_positivity(fit: RegimenFit, data: LongitudinalData, time: int) -> bool:
    """Whether node ``time`` of ``fit`` is a tilt, or decides a dose.

    A tilt gives a level with a small probability a small weight, and a dose has a density
    rather than a probability, so no share of :func:`at_risk_positivity` is defined there.  A
    held node repeating such a decision is skipped with it.
    """
    regimen = fit.regimen
    decision = _decision_node(fit, time)
    if hasattr(regimen, "is_tilt") and regimen.is_tilt(decision):
        return True
    return data.node_kind(decision) != "categorical"


def at_risk_lower(bounds: tuple[float, float], spec: object) -> float:
    """The lower limit :func:`at_risk_threshold` reads for a fit's cumulative bound.

    An ``"auto"`` bound reads ``0.01``, the cap the rule never exceeds, so the warning does
    not loosen when the bound shrinks above an effective size of 3,702: it is a warning
    about the data, not about the bound.  An explicit bound reads its own lower limit.

    Parameters
    ----------
    bounds : tuple of float
        The resolved cumulative ``(lower, upper)`` pair the fit ran at.
    spec : object
        The fit's ``g_bounds`` specification, ``"auto"`` or an explicit bound.

    Returns
    -------
    float
        The lower limit.
    """
    if isinstance(spec, str) and spec == "auto":
        return max(float(bounds[0]), CUMULATIVE_BOUND_CAP)
    return float(bounds[0])


def at_risk_threshold(lower: float, n: float) -> float:
    """The probability below which :func:`at_risk_positivity` counts a unit's plan factor.

    The larger of the fit's lower ``g_bounds`` limit and ``5 / (sqrt(n) log n)``, the
    automatic bound the point family's positivity warning reads
    (:func:`~cleverly.utils.bounds.resolve_g_bounds`).  An ``"auto"`` cumulative bound reads
    the limit 0.01 here (:func:`at_risk_lower`), and a penalized logistic fit floors a
    separated arm's probability just above it (about 0.012 for scikit-learn's default on a
    deterministic node of 2000 units), so the fixed limit alone would miss the violation the
    point family reports.  As in the point family, ``n`` is the Kish effective sample size,
    which equals the number of units when the weights are constant.

    Parameters
    ----------
    lower : float
        The lower ``g_bounds`` limit.
    n : float
        The Kish effective sample size.

    Returns
    -------
    float
        The threshold.
    """
    automatic = resolve_g_bounds("auto", n)[0] if n >= 3 else 0.0
    return float(max(lower, automatic))


def at_risk_positivity(
    fit: RegimenFit,
    mechanism: Mechanism,
    lower: float,
    data: LongitudinalData,
    *,
    memo: dict[Any, RegimenMasks] | None = None,
) -> tuple[AtRiskPositivity, ...] | None:
    """The share of units at risk at each node whose plan factor is below a threshold.

    A unit at risk at node :math:`t` is observed there, has followed the plan through
    :math:`t - 1` and, on a survival outcome, is event-free through :math:`t - 1`.  Its node
    factor is the probability of the plan's treatment at :math:`t`,
    :math:`g_t(d_t \\mid H_t)`, times the probability of staying uncensored after it.  A
    factor below ``lower`` (:func:`at_risk_threshold`) means the data hold almost no
    followers like the unit.  The followers alone cannot show that: a unit follows the plan
    by taking an arm it was likely to take, so the units whose plan arm is nearly impossible
    are the ones that stop following, and only the rows at risk see them.  The factors are
    read off the mechanism, never divided out of the cumulative product, so an exact zero is
    counted rather than raising.

    At a node where the plan draws, from a policy or from a modified treatment policy over a
    categorical treatment, a unit has no one arm.  Its part of the share is the probability
    that the plan gives to the levels the data hardly hold,

    .. math::

        \\sum_a q_t(a \\mid H_t) 1\\{g_t(a \\mid H_t) < \\text{lower}\\},

    which is the indicator above when :math:`q_t` puts all its mass on one level.  The
    probability of staying uncensored is read at the unit's own treatment there.

    An iterated-mean fit reads each step's ``step.at_risk``.  A hazard fit's scored rows
    (:attr:`RegimenFit.scored_nodes`) are the followers, uncensored through the node, so it
    reads the panel's rows instead, ``data.at_risk(fit.assignment, t)`` for
    :math:`t = 1, \\ldots,` ``fit.horizon``, the population ``step.at_risk`` holds.  On a plan
    with a policy node a row follows through a policy node when the policy can draw its
    observed arm, and through a modified treatment policy node when it has a treatment
    there, as :meth:`~cleverly.longitudinal.regimen.Plan.masks` says; both hazard engines
    file the plan's support as :attr:`RegimenFit.at_risk_support`.  Every fit of a
    separable run (:attr:`RegimenFit.at_risk_levels`) holds the observed arm as its
    assignment, so it reads each level's static arm instead: the rows at risk under that
    arm, and the factors of that level's internal label.  That is the treatment and
    censoring part of the separable positivity condition (Stensrud et al. 2022): each
    level's factors among the units at risk under its static arm, so a mixed target's
    records are its two levels' records.  The cross-arm condition on the hazard of the
    second cause, their positivity (7), is a refusal of
    :func:`~cleverly.longitudinal.separable.target_separable`.

    Returns ``None`` on a fit with neither a backward recursion nor a hazard fit, such as a
    parametric g-formula cell.  A tilt node and a dose node with a shift are skipped, and so
    is a node with no row at risk, a regimen the mechanism does not
    evaluate, and a node whose plan-arm factor the mechanism does not hold (every value
    ``nan``, as on a Riesz fit that learns the weight directly).

    Parameters
    ----------
    fit : RegimenFit
        One regimen's fit.
    mechanism : Mechanism
        The mechanism the fit divided by: out of fold on a cross-fitted fit.  A
        collaborative survival fit passes its full-set candidate instead.
    lower : float
        The threshold, :func:`at_risk_threshold` of the lower ``g_bounds`` limit.
    data : LongitudinalData
        The prepared panel the fit ran on, which a hazard fit reads its rows from.
    memo : dict, optional
        The prefix masks of the plans read so far, shared by the fits of one pass so that
        the records of one plan at several causes and horizons scan the panel once.

    Returns
    -------
    tuple of AtRiskPositivity or None
        One record per checked node, in time order, and on a separable run by level
        within a node.
    """
    if fit.hazard_clever is None:
        if not fit.steps:
            return None
        steps = {step.time: step for step in fit.steps}
        return tuple(
            _node_records(
                fit,
                data,
                mechanism,
                lower,
                fit.regimen.label,
                tuple(steps),
                lambda time: np.asarray(steps[time].at_risk, dtype=bool),
            )
        )
    memo = {} if memo is None else memo
    times = tuple(range(1, fit.horizon + 1))
    if fit.at_risk_levels is None:
        return tuple(
            _node_records(
                fit,
                data,
                mechanism,
                lower,
                fit.regimen.label,
                times,
                lambda time: _hazard_rows(fit, data, time, None, memo),
            )
        )
    from .hazard import level_label

    records = [
        record
        for level in fit.at_risk_levels
        for record in _node_records(
            fit,
            data,
            mechanism,
            lower,
            level_label(level),
            times,
            partial(_hazard_rows, fit, data, level=level, memo=memo),
            level=level,
        )
    ]
    return tuple(sorted(records, key=lambda record: (record.time, record.level)))


def _hazard_rows(
    fit: RegimenFit,
    data: LongitudinalData,
    time: int,
    level: int | None = None,
    memo: dict[Any, RegimenMasks] | None = None,
) -> BoolArray:
    """The rows at risk at node ``time`` of a hazard fit, for :func:`at_risk_positivity`.

    Uncensored, consistent with the plan and event-free through ``time - 1``: the rows
    :meth:`~cleverly.longitudinal.data.LongitudinalData.at_risk` returns.  ``level=None``
    reads the fit's own plan, ``fit.assignment``, with a policy node's support read off
    ``fit.at_risk_support``, the plan's own
    :meth:`~cleverly.longitudinal.regimen.Plan.support`; a level code reads that level's
    static arm, as every fit of a separable run does.  The prefix masks of a plan are
    scanned once and kept in ``memo``, so the records of one plan at several causes and
    horizons share them.
    """
    support = None if level is not None else fit.at_risk_support
    # The fits of one pass are alive while the memo is, so the identity of a plan's arrays
    # names the plan without copying them.
    key = (
        id(data),
        ("level", level) if level is not None else id(fit.assignment),
        None if support is None else id(support),
    )
    masks = None if memo is None else memo.get(key)
    if masks is None:
        assignment = (
            np.full(data.n_times, float(level))
            if level is not None
            else np.asarray(fit.assignment, dtype=float)
        )
        masks = data.regimen_masks(assignment, support=support)
        if memo is not None:
            memo[key] = masks
    index = time - 1
    return np.asarray(
        masks.uncensored[:, index] & masks.followed[:, index] & masks.event_free[:, index],
        dtype=bool,
    )


def _node_records(
    fit: RegimenFit,
    data: LongitudinalData,
    mechanism: Mechanism,
    lower: float,
    label: str,
    times: Sequence[int],
    rows_at: Callable[[int], BoolArray],
    *,
    level: int | None = None,
) -> list[AtRiskPositivity]:
    """The records of :func:`at_risk_positivity` at ``times``, reading factors at ``label``.

    ``rows_at(t)`` returns the rows at risk at node ``t``.  Both the iterated-mean and the
    hazard branches count through here, so they share the skip rules and the ``nan`` guard.
    """
    records = []
    for time in times:
        if _skips_positivity(fit, data, time):
            continue
        treatment = mechanism.treatment[time - 1].get(label) if mechanism.treatment else None
        if treatment is None:
            continue
        rows = positive_rows(data.weights, rows_at(time))
        n_at_risk = int(rows.sum())
        if not n_at_risk:
            continue
        density = _policy_density(fit, time)
        # At a policy node every level counts, by the probability the plan gives it.
        factor = np.asarray(
            treatment if density is None else mechanism.treatment_observed[time - 1], dtype=float
        )[rows]
        if np.all(np.isnan(factor)):
            continue  # no factor at the plan's arm (a direct Riesz route): not covered
        below = factor < lower
        treatment_share = float(
            np.mean(below if density is None else np.sum(density[rows] * below, axis=1))
        )
        censoring_share = 0.0
        if mechanism.censoring and time - 1 < len(mechanism.censoring):
            retention = mechanism.censoring[time - 1].get(label)
            if retention is not None:
                censoring_share = float(np.mean(np.asarray(retention, dtype=float)[rows] < lower))
        records.append(
            AtRiskPositivity(
                time=time,
                n_at_risk=n_at_risk,
                treatment=treatment_share,
                censoring=censoring_share,
                treatment_known=time in mechanism.known_treatment_nodes,
                censoring_known=time in mechanism.known_censoring_nodes,
                level=level,
                drawn=density is not None,
            )
        )
    return records


@dataclass(frozen=True)
class FitSimulation:
    """What a parametric g-formula cell simulated, for the Monte Carlo share of its curve.

    Parameters
    ----------
    n_draws : int
        The simulated histories per unit behind the estimate.
    n_derivative_draws : int
        The simulated histories per unit behind the derivatives.
    variance : FloatArray
        ``(n,)`` within-unit sample variance of the outcome functional over the
        ``n_derivative_draws`` copies of the derivative stream, on the ``[0, 1]`` scale.
    contrast_variance : FloatArray or None
        ``(n,)`` within-unit sample variance of the difference between this regimen's copies and
        the reference regimen's copies.  The two share their uniforms, so the difference carries
        the contrast's own simulation variance.  ``None`` for the reference.
    exact : bool
        Whether a test supplied the exact terms in place of the simulation.
    report : object
        The ``GFormulaReport`` of the fit, shared by every cell of it.
    """

    n_draws: int
    n_derivative_draws: int
    variance: FloatArray
    contrast_variance: FloatArray | None = None
    exact: bool = False
    report: Any = None


@dataclass(frozen=True)
class RegimenFit:
    """The estimate under one regimen, with the pieces that produced it.

    The arrays a fit reads at several horizons or causes (the cumulative products, the policy
    numerator, and each step's masks and clever covariate) may be shared between records and
    read-only; copy before writing. For a learned regimen, ``folds`` holds the moves on the
    unit outcome scale. The reported level scales them by the outcome range.
    """

    regimen: RegimenSpec
    #: On the ``[0, 1]`` outcome scale, as everything inside the recursion is.
    psi_scaled: float
    influence_curve_scaled: FloatArray
    #: The node this fit's parameter is indexed by: ``T`` for an end-of-study outcome,
    #: and the horizon of the cumulative risk for a survival one.  Carried as a field
    #: rather than parsed back out of a report name, so ``diagnostics()`` and
    #: ``summary()`` read the regimen and the horizon rather than reconstructing them.
    horizon: int
    #: Which absorbing cause this fit's parameter is the incidence of, or ``None`` on a
    #: fit with a single event or an end-of-study outcome.  Carried as a field for the
    #: reason :attr:`horizon` is: ``diagnostics()`` and ``summary()`` read it rather than
    #: parsing it back out of a report name, so the two cannot drift.
    cause: str | None
    steps: tuple[SequentialStep, ...]
    #: Raw cumulative treatment-and-censoring probability before ``g_bounds``.
    cumulative_unbounded: FloatArray
    #: The same prefixes after applying ``g_bounds``.
    #:
    #: On a cross-fitted fit these are the out-of-fold prefixes, and they are the only
    #: mechanism the fit divides by: the pooled fluctuation at each node reads
    #: ``1 / cumulative[:, t - 1]`` on the followers and nothing else.  So
    #: ``step.clever`` is exactly that reciprocal on ``step.trained_on`` and zero elsewhere,
    #: on a cross-fitted fit and a single-fold one alike.  On a plan with a policy node it
    #: is ``cumulative_numerator[:, t - 1] / cumulative[:, t - 1]`` there: the bound applies
    #: to the denominator only.  A diagnostic that wants how much
    #: of the mechanism the bounds moved reads this against :attr:`cumulative_unbounded`.
    cumulative: FloatArray
    #: The ``(n, T)`` arms this regimen assigned *this* sample.  Constant down each
    #: column for a static plan; for a rule it is the thing ``diagnostics()`` reports,
    #: since what share of the at-risk units a rule would treat is a property of the
    #: data rather than of the declaration.
    assignment: FloatArray
    #: The observation weights the fit ran under, normalised to mean one and all-ones on
    #: an unweighted fit.  Held so the leverage below can be reported at
    #: :math:`w_i / \\prod g`: the weighting's cost and the clever covariate's *multiply*,
    #: and a diagnostic showing only one of them reads as comfortable on a fit that is thin
    #: on both -- the reasoning :mod:`cleverly.sensitivity.positivity` already applies at
    #: one time point.
    obs_weights: FloatArray
    #: The plan's evaluated policy densities, one entry per node and ``None`` off a policy
    #: node.  Empty on a plan without one.  At a policy node :attr:`assignment` holds the
    #: observed arm, and this holds what the policy would draw.
    policy: tuple[FloatArray | None, ...] = ()
    #: ``(n, T)`` running product of the intervention density at the observed arms, the
    #: numerator of the cumulative ratio.  ``None`` on a plan without a policy node.
    cumulative_numerator: FloatArray | None = None
    #: ``(n, T)`` raw per-node ratio of a plan with a modified treatment policy: the node's
    #: numerator over its unbounded treatment probability at the observed arm, which at a
    #: continuous node is the density ratio :math:`r_t` itself.  Not bounded by
    #: ``g_bounds``.  ``None`` on a plan without such a node.
    node_ratio: FloatArray | None = None
    #: The plan's trimmed per-node density ratios on a fit with ``ratio_trim=``, and
    #: ``None`` without a trim.  :attr:`cumulative_unbounded` is then the cumulative
    #: mechanism the trimmed ratio implies.
    ratio_trim: RatioTrim | None = None
    #: Weighted fold moves on the unit outcome scale for a learned regimen.
    folds: FoldTransfer | None = None

    @property
    def trim_threshold(self) -> float | None:
        """``Q_q``, the value the per-node ratios were trimmed at, or ``None`` without a trim."""
        return None if self.ratio_trim is None else self.ratio_trim.threshold

    @property
    def trimmed_share(self) -> float:
        """The share of the positive per-node ratios that the trim moved; zero without one."""
        return 0.0 if self.ratio_trim is None else self.ratio_trim.trimmed_share

    #: The targeting record of a fit with ``survival_model="hazard"``, and ``None`` on an
    #: iterated-mean fit.  Such a fit runs no backward recursion, so :attr:`steps` is empty.
    #: A one-step fit shares one record between every reported parameter.
    hazard: HazardFit | None = None
    _hazard_predictions: tuple[FloatArray, ...] = field(default=(), repr=False, kw_only=True)
    _hazard_residuals: tuple[FloatArray, ...] = field(default=(), repr=False, kw_only=True)
    _factors: _FactorRecord | None = field(default=None, repr=False, kw_only=True)
    _factor_levels: tuple[int, ...] = field(default=(), repr=False, kw_only=True)
    #: ``(n, horizon)`` the hazard fit's clever weight at each node up to the horizon, at
    #: the observed level: :math:`q_r(A) / (g(A) G_k(A))` on the rows at risk at the node,
    #: and zero elsewhere.  It stands in for each node's clever covariate in
    #: :attr:`scored_nodes` and :attr:`leverage`.  Read-only as a fit returns it: the records
    #: of one regimen (of one level pair on a separable fit) hold views of one array across
    #: causes and horizons, and a collaborative fit's record holds its own.  A loaded result
    #: holds unshared copies.  ``None`` on an iterated-mean fit.
    #:
    #: On a hazard fit :attr:`cumulative` and :attr:`cumulative_unbounded` hold
    #: :math:`g(A) G_k(A)` at the observed level, which is the mechanism the fit divides by.
    hazard_clever: FloatArray | None = None
    _stacked_rows: BoolArray | None = None
    _level_hits: tuple[str, ...] = ()
    #: The one-based nodes up to the horizon at which a hazard fit holds a cell constant:
    #: the rows at risk with a level the regimen reads hold no event of a cause there, or
    #: all hold an event.  :func:`constant_nodes` reports them.  Empty on an iterated-mean
    #: fit.
    hazard_constant_nodes: tuple[int, ...] = ()
    #: The cells of :attr:`hazard_constant_nodes` at the levels the regimen reads, each with
    #: its rows, for the boundary-node supplement (:func:`boundary_cells`).  Empty on an
    #: iterated-mean fit.
    hazard_boundary: tuple[BoundaryCell, ...] = ()
    #: A declared hazard bound excludes the limit of this target's followers.
    hazard_limit_excluded: bool = False
    #: On every fit of a separable run, the treatment level codes its target reads:
    #: ``(a,)`` for a static arm and ``(a_D, a_Y)`` for a mixed target.  Such a fit holds
    #: the observed arm as :attr:`assignment`, so :func:`at_risk_positivity` reads the rows
    #: at risk under each level's static arm instead.  ``None`` on every other fit.
    at_risk_levels: tuple[int, ...] | None = None
    #: On a hazard fit of a plan with a policy node, the plan's ``(n, T)``
    #: :meth:`~cleverly.longitudinal.regimen.Plan.support`: whether each row's observed arm
    #: stays on the plan at each node.  :func:`at_risk_positivity` reads it to find the rows
    #: that follow the plan through a policy node.  ``None`` on every other fit.
    at_risk_support: BoolArray | None = None
    #: On an :class:`~cleverly.longitudinal.IPSI` fit, the ``(n, T)`` mechanism term of the
    #: influence function at each node (Kennedy 2019, Appendix Lemmas 3 and 4): zero at a
    #: node that is not a tilt or whose treatment mechanism is declared.  The uncentered
    #: influence function adds the row sum.  ``None`` on every other fit.
    mechanism_term: FloatArray | None = None
    #: On a plan with a tuned cap and the population target, the ``(n,)`` term
    #: :math:`w \\sum_t \\partial_t\\Phi_n' \\mathrm{IF}_t` that :attr:`influence_curve_scaled`
    #: holds beside the curve of the map at :math:`\\theta_n`.
    #: ``None`` elsewhere.
    tuning_term: FloatArray | None = None
    #: The kernel estimate :math:`\\partial_t\\Phi_n` of each tuned node, by node in time
    #: order, on the ``[0, 1]`` scale.  Empty without a population-target tuned node.
    tuning_derivatives: tuple[FloatArray, ...] = ()
    #: On a fold-average plan, each outer fold's estimate on its own held-out rows, on the
    #: ``[0, 1]`` scale.  :attr:`psi_scaled` is their equal average.  Empty elsewhere.
    fold_estimates: tuple[float, ...] = ()
    #: ``(n,)`` what the cumulative bound leaves out of :attr:`influence_curve_scaled`, on its
    #: scale: the sum over the scored rows that the bound clips of the residual times the raw
    #: weight minus the bounded one (:func:`omitted_curve`).  Added to the curve it gives the
    #: curve at the raw weights with the same residuals.  ``None`` when the bound clips no
    #: scored row.
    omitted_curve_scaled: FloatArray | None = None
    #: On the unit scale of the targeting, the error that the cumulative bound could hide in
    #: the estimate (:mod:`cleverly.longitudinal._omission`): ``inf`` where that has no
    #: definition, and ``None`` where the rule does not run.
    omission_error_scaled: float | None = None
    #: On an inverse probability weighted fit, the nodes whose term read a constant event
    #: indicator or outcome among the followers, which :func:`constant_nodes` returns.  Such
    #: a fit has no node regression to read.  ``None`` on every other fit.
    constant_terms: tuple[int, ...] | None = None
    #: On a parametric g-formula fit, the simulation behind the cell.  ``None`` on every other fit.
    simulation: FitSimulation | None = None
    #: On a regimen that draws its treatment, the share of its population in treatment histories
    #: that no unit following it has (:mod:`cleverly.longitudinal.unseen_history`).  ``None`` on
    #: every other fit, and on a parametric g-formula fit, whose method is to extrapolate.
    unseen_history: UnseenHistory | None = None

    @property
    def scored_nodes(self) -> tuple[ScoredNode, ...]:
        """Every node whose score the targeting solved, in time order.

        A node of an iterated-mean fit is one :class:`SequentialStep`.  A hazard fit
        solves one score per target that sums over the nodes up to the horizon.  Its rows
        at a node are the rows at risk there whose observed level the regimen puts mass
        on, which are the rows with a nonzero clever weight.
        """
        if self.hazard_clever is None:
            return tuple(
                ScoredNode(step.time, step.at_risk, step.trained_on, step.clever)
                for step in self.steps
            )
        return tuple(
            ScoredNode(
                time,
                self.hazard_clever[:, time - 1] != 0.0,
                self.hazard_clever[:, time - 1] != 0.0,
                self.hazard_clever[:, time - 1],
            )
            for time in range(1, self.horizon + 1)
        )

    @property
    def leverage(self) -> FloatArray:
        """Final node's clever covariate, weighted: :math:`w_i / \\prod_{s} g_s c_s`.

        What one unit can contribute to the estimating equation, which is the product of
        the two reweightings a fit applies and not either alone.  A hazard fit reads its
        clever weight at the horizon.
        """
        return np.asarray(self.obs_weights * self.scored_nodes[-1].clever, dtype=float)

    @property
    def max_weight(self) -> float:
        """Largest weighted clever-covariate value at the final node.

        The reciprocal of the smallest cumulative probability of following the regimen,
        times the unit's observation weight, so it is the leverage a single unit can have
        on the estimate.
        """
        weights = self.leverage
        return float(np.max(weights)) if weights.size else float("nan")

    @property
    def effective_n(self) -> float:
        """Kish effective sample size of the final node's weighted clever covariate.

        How many units the estimate is really averaging over once the weighting by
        :math:`w / \\prod g` is taken into account.  A number far below ``n`` says the
        regimen is supported by few units, whatever the reported standard error.
        """
        return effective_sample_size(self.leverage, on_degenerate=0.0)

    @property
    def converged(self) -> bool:
        if self.hazard is not None:
            return bool(self.hazard.converged)
        return all(step.fluctuation is None or step.fluctuation.converged for step in self.steps)


def _check_categorical_fold_support(
    target: FloatArray,
    fit_mask: BoolArray,
    folds: Folds,
    classes: Sequence[float],
    levels: Sequence[object],
    node_name: str,
    *,
    every_level: bool = False,
    alternative: str = "collect more observations at the rare level",
) -> None:
    """Refuse a mechanism fit whose training law omits an observed treatment level.

    A missing class cannot be repaired by aligning a learner's probability columns: the
    requested assigned-arm probability is unidentified in that training fold.  Checking
    here also gives the analyst the original label, rather than a downstream matrix-shape
    error involving its internal dense code.

    **A two-level node is left alone by default**, and that is a compatibility decision
    rather than an oversight.  At two classes
    :func:`~cleverly.learners._fitting.predict_probabilities` delegates to ``predict_mean``
    and a degenerate training fold yields that fold's constant, which is the behaviour
    every binary fit has had; the diagnosis a binary panel reaches instead is
    :func:`prepare_node`'s "no unit followed regimen" refusal, which names the regimen
    rather than the fold.  Refusing here at ``K = 2`` as well would change an error a
    binary fit already had, for a case the existing path already reports.

    At three or more levels the fallback is not benign: the missing arm's column comes
    back zero, so its clever covariate is a division by zero and the cumulative product's
    reciprocal is infinite.  That is why the check exists at all, and why it starts here.

    ``every_level=True`` drops the two-level exemption, and the **first** node is where it
    is used.  Every unit is at risk there, so the first node's arms are the one stratum an
    unstratified split can be held to at all, and a split that loses an arm at the first
    node has lost it for every regimen the fit reports.  The later binary nodes keep the
    documented fallback, because their at-risk sets are regimen-dependent and the refusal
    a reader needs there names the regimen.

    Parameters
    ----------
    target : ndarray
        The node's arm code for every row.
    fit_mask : ndarray
        Which rows the node's mechanism is fitted on.
    folds : Folds
        The realized outer split.
    classes : sequence of float
        Every arm code the node declares.
    levels : sequence of object
        The caller-facing label of each code, in the same order.
    node_name : str
        The node's name, for the refusal.
    every_level : bool, default=False
        Whether to check a two-level node as well.
    alternative : str
        The remedy besides an in-sample fit, in lower case.
    """
    if len(classes) < 3 and not every_level:
        return
    eligible = np.asarray(fit_mask, dtype=bool)
    training_sets: list[tuple[int, IntArray]]
    if folds.is_single:
        training_sets = [(0, np.flatnonzero(eligible))]
    else:
        training_sets = [
            (fold, train[eligible[train]]) for fold, (train, _) in enumerate(folds, start=1)
        ]
    for fold, training in training_sets:
        present = set(np.asarray(target[training], dtype=float).tolist())
        missing = [levels[index] for index, code in enumerate(classes) if code not in present]
        if missing:
            where = "the eligible sample" if folds.is_single else f"training fold {fold}"
            remedy = (
                alternative[:1].upper() + alternative[1:]
                if folds.is_single
                else _CROSS_FIT_NODE_REMEDY.format(alternative=alternative)
            )
            raise LongitudinalError(
                f"treatment node {node_name!r} is missing level(s) {missing!r} in {where}; "
                "every treatment-mechanism training set must contain every observed level. "
                + remedy
            )


def preflight_mechanism_support(
    data: LongitudinalData,
    fit_masks: RegimenMasks,
    folds: Folds,
    *,
    ratio: str = "density",
) -> None:
    """Check every node's mechanism training support before the first learner is fitted.

    The per-node check used to run inside the node loop, so node 3's missing arm was
    reported after two nodes had been fitted and a Super Learner library had run twice.
    Nothing it reads depends on a fit, so every node is asked here instead and a fit that
    cannot finish spends no learner time finding that out.

    The first node is checked at any level count, the later ones only from three levels
    up.  :func:`_check_categorical_fold_support` says why the two differ.  A node whose
    declared mechanism the fit divides by fits no learner and is not checked.

    A mixed node on the density route fits :math:`g_C`, one multinomial over the observed
    cells of its categorical components (:func:`_mixed_node_density`).  A training fold
    that lacks a cell predicts probability zero for it, and a plan that moves mass into the
    cell then gets a zero ratio there.  So each cell is a level, checked at every node
    with every-level semantics.  The classifier route fits no cell probabilities.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    fit_masks : RegimenMasks
        The masks :func:`fit_mechanism` builds for the observed treatment.
    folds : Folds
        The realized outer split.
    ratio : {"density", "classifier"}
        The route a mixed node's ratio takes.
    """
    for time in range(1, data.n_times + 1):
        if data.is_held_node(time):
            continue
        if divided_treatment_at(data, time) is not None:
            # A divided declaration fits no learner, so no training fold can lack a level
            # there.  A declaration read in the sample fits its tilt classifier.
            continue
        at_risk = fit_masks.uncensored[:, time - 1] & fit_masks.event_free[:, time - 1]
        if data.node_kind(time) != "categorical":
            at_risk = positive_rows(data.weights, at_risk)
        if data.node_kind(time) == "mixed":
            if ratio == "density":
                _check_mixed_cell_support(data, time, at_risk, folds)
            if data.component_atoms(time):
                # R-b2 of each component's declared atoms, in every training fold, and on
                # the density route within every cell that records the atom.
                check_component_atoms(
                    np.nan_to_num(data.node_values(time), nan=0.0),
                    data.node_components(time),
                    at_risk,
                    data.component_atoms(time),
                    folds,
                    ratio=ratio,
                )
            continue
        if data.node_kind(time) != "categorical":
            if data.node_atoms(time):
                # R-b2: each declared atom needs rows in every training fold, on both
                # routes, since both read P(A = a_k | H) from those rows.
                check_declared_atoms(
                    np.nan_to_num(data.node_codes(time), nan=0.0),
                    at_risk,
                    data.node_atoms(time),
                    folds,
                    node=data.treatment_names[time - 1],
                )
            continue
        arm = np.nan_to_num(data.node_codes(time), nan=0.0)
        classes = tuple(float(code) for code in range(len(data.treatment_levels[time - 1])))
        _check_categorical_fold_support(
            arm,
            at_risk,
            folds,
            classes,
            data.treatment_levels[time - 1],
            data.decision_name(time),
            every_level=time == 1 and not folds.is_single,
        )


def preflight_declared_doses(
    data: LongitudinalData,
    regimens: Sequence[RegimenSpec],
    *,
    ratio: str,
    density_bins: int | None,
    undeclared_atoms: bool = True,
) -> None:
    """The declared-support and atom checks of every continuous node, before any plan.

    At each continuous node, in order: an observed dose outside the declared support
    (R-a2), an undeclared recorded atom where some regimen's policy moves
    a dose (R-b4), and a declared atom with no row at risk (R-b2).  The policy's own checks
    under the declared support and atoms (R-a1, R-b1, R-b3) run when the plans resolve, and
    the training-fold half of R-b2 runs in :func:`preflight_mechanism_support`.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    regimens : sequence of RegimenSpec
        The resolved regimens, before their plans are evaluated.
    ratio : {"density", "classifier"}
        The ratio route, which decides whether the bin count rule applies.
    density_bins : int or None
        The declared bin count of the density route, or ``None`` for the default.
    undeclared_atoms : bool, default True
        Whether R-b4 runs. It guards the density ratio, so an estimator that reads no
        ratio passes ``False``.

    Raises
    ------
    DataError
        If a declaration contradicts the data, or a node has an undeclared atom.
    """
    for time in range(1, data.n_times + 1):
        if data.is_held_node(time):
            continue
        if data.node_kind(time) == "mixed":
            # R-b4 refuses a recorded atom a dose of the node does not declare, wherever
            # some regimen moves a component of the node, and R-b2 a declared atom with no
            # row at risk.
            values = np.nan_to_num(data.node_values(time), nan=0.0)
            reachable = data.uncensored_through(time - 1) & data.event_free_through(time - 1)
            reachable = positive_rows(data.weights, reachable)
            if undeclared_atoms:
                refuse_component_atoms(
                    values,
                    data.node_components(time),
                    reachable,
                    moved=any(
                        joint_policy_moves(regimen.plan[time - 1])
                        for regimen in regimens
                        if isinstance(regimen, DynamicRegimen)
                        and isinstance(regimen.plan[time - 1], JointPolicy)
                    ),
                    ratio=ratio,
                    density_bins=density_bins,
                    atoms=data.component_atoms(time),
                )
            if data.component_atoms(time):
                check_component_atoms(
                    values,
                    data.node_components(time),
                    reachable,
                    data.component_atoms(time),
                    None,
                    ratio=ratio,
                )
            continue
        if data.node_kind(time) != "continuous":
            continue
        reachable = data.uncensored_through(time - 1) & data.event_free_through(time - 1)
        dose = np.nan_to_num(data.node_codes(time), nan=0.0)
        name = data.treatment_names[time - 1]
        support = data.node_support(time)
        if support is not None:
            check_observed_support(
                dose, lazy_frame(partial(data.policy_frame, time)), reachable, support, node=name
            )
        atoms = data.node_atoms(time)
        moved = any(
            policy_moves_dose(regimen.plan[time - 1])
            for regimen in regimens
            if isinstance(regimen, DynamicRegimen) and regimen.is_mtp(time)
        )
        reachable = positive_rows(data.weights, reachable)
        at_risk = dose[reachable]
        bins: int | None = None
        if ratio == "density":
            continuous = at_risk[_atom_index(at_risk, atoms) < 0] if atoms else at_risk
            bins = (
                density_bins if density_bins is not None else default_density_bins(continuous.size)
            )
        if undeclared_atoms:
            _refuse_undeclared_atoms(at_risk, atoms=atoms, moved=moved, bins=bins, where=name)
        if atoms:
            check_declared_atoms(dose, reachable, atoms, None, node=name)


def _check_mixed_cell_support(
    data: LongitudinalData, time: int, at_risk: BoolArray, folds: Folds
) -> None:
    """Refuse a mixed node whose training fold lacks a cell of its categorical components."""
    levels = data.component_levels[time - 1]
    categorical = [index for index, labels in enumerate(levels) if labels]
    if not categorical or not at_risk.any():
        return
    codes = np.nan_to_num(data.node_values(time), nan=0.0)[:, categorical].astype(np.int64)
    cells = np.unique(codes[at_risk], axis=0)
    lookup = {tuple(int(v) for v in cell): float(k) for k, cell in enumerate(cells)}
    target = np.array([lookup.get(tuple(int(v) for v in row), -1.0) for row in codes])
    names = [data.component_names(time)[index] for index in categorical]
    labels = [
        "cell ("
        + ", ".join(
            f"{name}={levels[index][int(code)]!r}"
            for name, index, code in zip(names, categorical, cell, strict=True)
        )
        + ")"
        for cell in cells
    ]
    _check_categorical_fold_support(
        target,
        at_risk,
        folds,
        tuple(float(k) for k in range(len(cells))),
        labels,
        data.treatment_names[time - 1],
        every_level=True,
        alternative=(
            "collect more observations at the rare cell, or pass ratio='classifier', which "
            "fits no cell probabilities"
        ),
    )


@dataclass(frozen=True)
class SuppliedFactors:
    r"""Out-of-fold mechanism factors produced outside :func:`fit_mechanism`.

    The Deep LTMLE joint learner (:mod:`cleverly.longitudinal.joint`) supplies its treatment
    and censoring heads here, and :func:`fit_mechanism` places them where it would place a
    fitted factor.

    Parameters
    ----------
    treatment : dict of int to tuple
        By node counted from one, ``(by_plan, observed)``: each plan's
        :math:`P(A_t = d_t \mid H_t)` at the plan's history, and the ``(n, 2)`` probability
        matrix at the observed history.
    censoring : dict of int to tuple
        By node counted from one, ``(by_plan, observed, constant_folds)``: each plan's retention
        probability, the retention at the observed history, and the one-based outer folds whose
        training rows held no censored unit (their held-out retention is one).
    """

    treatment: dict[int, tuple[dict[str, FloatArray], FloatArray]] = field(default_factory=dict)
    censoring: dict[int, tuple[dict[str, FloatArray], FloatArray, tuple[int, ...]]] = field(
        default_factory=dict
    )


@contextmanager
def _naming_fit(model: str) -> Iterator[None]:
    """Prefix a :class:`DataError` raised in the block with the model it fitted (X166-F6).

    A learner's own refusal, such as a singular ``GLM``, names no node; the estimators that
    share these fits report which model failed, as the parametric g-formula does.
    """
    try:
        yield
    except DataError as error:
        # Keep the inner refusal's reason code and alternative (as the split plan's does).
        raise DataError.from_refusal(
            replace(error.refusal, condition=f"{model}: {error.refusal.condition}")
        ) from error


def fit_mechanism(
    data: LongitudinalData,
    plans: Sequence[Plan],
    *,
    treatment_learner: Learner,
    censoring_learner: Learner,
    folds: Folds,
    n_jobs: int = 1,
    density_bins: int | None = None,
    ratio: str = "density",
    fit_rows: BoolArray | None = None,
    hazard_pooling: str = "node",
    keep_models: bool = False,
    competing_learner: Learner | None = None,
    shifted_ratios: bool = False,
    supplied: SuppliedFactors | None = None,
    arm_retention: bool = False,
) -> Mechanism:
    r"""Fit the treatment and censoring mechanisms at every node, out of fold.

    Each node's model is fitted on the units still in the study *before* that node's
    decision -- not on the regimen's followers.  The conditioning set carries the earlier
    treatments as columns, so one model answers for every regimen and is simply evaluated
    at each one's arms.  Under a dynamic rule those arms differ by row, which changes
    where the model is *evaluated* and nothing about how it is fitted.

    On a survival fit "still in the study" excludes the units that have already had the
    event, and that exclusion is not cosmetic: such a unit has no treatment at this node,
    so its ``A_t`` is missing, and the design fills a missing arm with zero.  Left in the
    fit mask it would be trained on as an untreated observation and bias ``g_t`` -- and
    with it every clever covariate downstream of it.

    Both factors are fitted by weighted loss when the data carries observation weights, so
    what they estimate is the *tilted* law's mechanism -- which is what that law's
    influence function is built from, and what a weighted learner converges to.

    A factor the data declares known
    (:attr:`~cleverly.longitudinal.data.LongitudinalData.known_mechanisms`) fits no learner.
    The node's ``treatment[t][label]`` is the declared probability of the arm each row is
    *assigned*, ``plan.arm(time)``, and ``treatment_observed[t]`` is the declared matrix.  A
    declared value describes the observed history, and the clever covariate is nonzero only
    where the plan's history equals the observed one, so the assigned arm is read where the
    two agree.  That is the meaning of ``ltmle``'s numeric ``gform``.  A declared retention
    probability fills ``censoring[t]`` for every plan and ``censoring_observed[t]``.  Values
    on rows that are not at risk are never read; :func:`preflight_known_mechanisms` checks
    the rows that are.

    A declaration read in the sample beside weights that tilt the law
    (``mechanism_law="sample"``) is not divided by.  The tilted factor is
    :math:`P_w(A_t = a \mid H_t) \propto g_{0,t}(a \mid H_t)\, E[w \mid A_t = a, H_t]` by
    Bayes' rule, and :math:`E[w \mid A_t = a, H_t]` is proportional over ``a`` to
    :math:`\hat r_t(a \mid H_t)`, the treatment learner's classification of :math:`A_t` on the
    history with weights :math:`v = w / g_{0,t}(A_t \mid H_t)`.  :math:`\hat r_t` is fitted on
    the same rows, folds and cluster groups as an estimated factor, with :math:`v` zero off
    the risk set and rescaled to mean one on each training fold, and predicted at each
    plan's history as an estimated factor is.  The node's factor is
    :math:`g_{0,t} \hat r_t / \sum_a g_{0,t} \hat r_t`, with :math:`g_{0,t}` read at the
    observed row as for a divided declaration.  A declared retention composes the same way
    with the censoring learner's classification of the retention on :math:`(H_t, A_t)`, with
    weights ``w`` over the declared probability of what each row did, normalised over the
    two outcomes.  Such a node is estimated: it is not in ``known_treatment_nodes`` or
    ``known_censoring_nodes``, it is not pooled, and a kept model is the classifier wrapped
    in :class:`TiltedNodeModel`.

    ``fit_rows`` restricts every learner to those rows, with ``folds`` the single in-sample
    fold, and the fitted models still predict every row.  That is one outer training fold's
    own mechanism, which the cross-fitted sequentially doubly robust recursion reads at its
    training rows (:mod:`cleverly.longitudinal.sdr`).  The support preflight then belongs to
    the caller, which ran it on the realized outer split.  ``None`` fits on every eligible row.

    With ``hazard_pooling="pooled"`` one censoring model serves every node whose retention
    is not declared known (:func:`~cleverly.longitudinal.pooled_hazards.fit_pooled_censoring`).
    ``keep_models=True`` keeps each node's in-sample fitted model on the result, for a
    stacked estimating equation that reads the coefficients.  It needs the single fold.

    On data that eliminates competing causes
    (:attr:`~cleverly.longitudinal.data.LongitudinalData.eliminated`) each node's retention
    is the product of two factors fitted separately: the censoring factor
    :math:`P(C_t = 1 \mid H_t)` on the rows at risk, with target
    :attr:`~cleverly.longitudinal.data.LongitudinalData.retained`, and the competing factor
    :math:`P(D_t = 0 \mid H_t, C_t = 1)` on the rows at risk that passed the censoring node,
    with the composite :attr:`~cleverly.longitudinal.data.LongitudinalData.uncensored` as
    target.  ``censoring[t]`` and ``censoring_observed[t]`` hold the product, so every reader
    of the retention reads both; the competing factor alone is kept on the ``competing``
    fields for diagnostics and the stacked estimating equation.  ``competing_learner``
    fits it, and ``None`` uses ``censoring_learner``.

    ``shifted_ratios=True`` also evaluates, at every continuous node, each plan's fitted
    ratio at every plan's policy doses, from the same density or classifier, and keeps them
    in ``Mechanism.shifted_ratios`` for the policy-weighted variance.

    ``arm_retention=True`` also predicts each fitted retention at every arm of a node where some
    plan draws its arm, for :attr:`Mechanism.retention_by_arm`.  No model is fitted for it.

    ``supplied`` holds out-of-fold factors that another fit produced, the heads of the Deep
    LTMLE joint learner (:mod:`cleverly.longitudinal.joint`), at binary nodes.  A supplied node
    fits no learner and keeps every other rule above: a declared factor still wins, and a
    censoring node at which no eligible unit was censored still has the factor one.  ``None``
    supplies nothing, and every node is the shipped fit.
    """
    if fit_rows is not None and not folds.is_single:
        raise ValueError("fit_rows= is one training fold's restriction; pass the single fold")
    treatment: list[dict[str, FloatArray]] = []
    censoring: list[dict[str, FloatArray]] = []
    treatment_observed: list[FloatArray] = []
    censoring_observed: list[FloatArray] = []
    treatment_diagnostics: list[tuple[SuperLearnerDiagnostics, ...]] = []
    censoring_diagnostics: list[tuple[SuperLearnerDiagnostics, ...]] = []
    numerators: dict[str, dict[int, FloatArray]] = {
        plan.label: {} for plan in plans if plan.has_mtp
    }
    shifted: dict[str, dict[int, dict[tuple[str, int], FloatArray]]] | None = (
        {plan.label: {} for plan in plans} if shifted_ratios else None
    )
    densities: dict[tuple[int, str], ConditionalDensity | MixedDensity] = {}
    no_censoring_nodes: list[int] = []
    no_censoring_folds: dict[int, tuple[int, ...]] = {}
    known_treatment_nodes: list[int] = []
    known_censoring_nodes: list[int] = []
    treatment_models: list[Any] = []
    censoring_models: list[Any] = []
    competing: list[dict[str, FloatArray]] = []
    competing_observed: list[FloatArray] = []
    censoring_factor_observed: list[FloatArray] = []
    competing_diagnostics: list[tuple[SuperLearnerDiagnostics, ...]] = []
    competing_models: list[Any] = []
    no_competing_nodes: list[int] = []
    no_competing_folds: dict[int, tuple[int, ...]] = {}
    tilt_effective_n: dict[str, float] = {}
    retention_by_arm: list[FloatArray | None] = []
    competing_role = "censoring_learner" if competing_learner is None else "competing_learner"
    competing_learner = censoring_learner if competing_learner is None else competing_learner
    # Neither factor depends on a regimen, so one scan serves every node.  `followed` is
    # unused here and the all-true assignment makes that explicit rather than implicit.
    with phase("mask_construction"):
        fit_masks = data.regimen_masks(data.treatment)
    if fit_rows is None:
        preflight_mechanism_support(data, fit_masks, folds, ratio=ratio)
    with kept_as(nuisance="censoring", role="censoring_learner"):
        pooled = (
            _pooled_censoring(data, plans, fit_masks, censoring_learner, folds, n_jobs, fit_rows)
            if hazard_pooling == "pooled" and data.censoring_names
            else None
        )
    with kept_as(nuisance="competing", role=competing_role):
        pooled_competing = (
            _pooled_competing(data, plans, fit_masks, competing_learner, folds, n_jobs, fit_rows)
            if hazard_pooling == "pooled" and data.eliminated
            else None
        )
    # One read-only factor of exactly one serves every plan at every node that fits no model
    # (a held or density-ratio node's treatment, every node's censoring without censoring),
    # rather than one n-vector per plan and node (X137 part 2b).
    held_ones = np.ones(data.n)
    held_ones.flags.writeable = False
    for time in range(1, data.n_times + 1):
        at_risk = fit_masks.uncensored[:, time - 1] & fit_masks.event_free[:, time - 1]
        # The rows a learner trains on.  The same array as ``at_risk`` on a fit of every
        # eligible row, so that path is bit for bit the one it was.
        fit_at = at_risk if fit_rows is None else at_risk & fit_rows
        node_models: list[Any] | None = [] if keep_models else None
        if data.is_held_node(time):
            # An identity node of a held design: its factor is exactly one in the
            # numerator and the denominator, and it fits no model.
            treatment.append({plan.label: held_ones for plan in plans})
            treatment_observed.append(np.zeros((data.n, 0)))
            treatment_diagnostics.append(())
        elif tilted_treatment_at(data, time) is not None:
            with (
                _naming_fit(f"the treatment model at node {time}"),
                kept_as(nuisance="treatment", node=time, role="treatment_learner"),
            ):
                _categorical_node(
                    data,
                    plans,
                    time,
                    at_risk,
                    fit_at,
                    np.nan_to_num(data.node_codes(time), nan=0.0),
                    treatment,
                    treatment_observed,
                    treatment_diagnostics,
                    numerators,
                    treatment_learner=treatment_learner,
                    folds=folds,
                    n_jobs=n_jobs,
                    models=node_models,
                    declared=_filled_matrix(tilted_treatment_at(data, time)),
                    tilt_effective_n=tilt_effective_n,
                )
        elif divided_treatment_at(data, time) is not None:
            declared = _filled_matrix(divided_treatment_at(data, time))
            rows = np.arange(data.n)
            treatment.append(
                {plan.label: declared[rows, plan.arm(time).astype(np.int64)] for plan in plans}
            )
            treatment_observed.append(declared)
            treatment_diagnostics.append(())
            known_treatment_nodes.append(time)
            _mtp_numerators(
                data, plans, time, at_risk, {plan.label: declared for plan in plans}, numerators
            )
        elif data.node_kind(time) == "mixed" and ratio == "density":
            with (
                _naming_fit(f"the treatment density at node {time}"),
                phase("mechanism_fit"),
                kept_as(nuisance="density", node=time, role="treatment_learner"),
            ):
                parts = _mixed_node_density(
                    data,
                    plans,
                    time,
                    at_risk,
                    numerators,
                    fit_at=fit_at,
                    treatment_learner=treatment_learner,
                    folds=folds,
                    density_bins=density_bins,
                    n_jobs=n_jobs,
                )
            # The categorical factor goes into the bounded running denominator, as at a
            # categorical node; the doses' factors sit in the numerator, unbounded.
            observed_cell = parts.targets[:, 0]
            rows = np.arange(data.n)
            g_cell = np.where(
                observed_cell >= 0,
                parts.cell_probabilities[rows, np.maximum(observed_cell, 0)],
                1.0,
            )
            treatment.append({plan.label: g_cell for plan in plans})
            treatment_observed.append(parts.cell_probabilities)
            treatment_diagnostics.append(parts.cell_diagnostics)
            for name, component_density in parts.densities.items():
                densities[(time, name)] = component_density
        elif data.node_kind(time) != "categorical":
            with (
                _naming_fit(f"the treatment density at node {time}"),
                phase("mechanism_fit"),
                kept_as(node=time, role="treatment_learner"),
            ):
                density = _continuous_node_ratios(
                    data,
                    plans,
                    time,
                    at_risk,
                    numerators,
                    fit_at=fit_at,
                    treatment_learner=treatment_learner,
                    folds=folds,
                    density_bins=density_bins,
                    ratio=ratio,
                    n_jobs=n_jobs,
                    shifted=shifted,
                )
            if density is not None:
                densities[(time, data.treatment_names[time - 1])] = density
            # The density ratio is the whole treatment factor at a continuous node, and at a
            # mixed node on the classifier route, carried in the numerator; the
            # denominator's treatment factor is one there, so the bound applies to the
            # censoring product and the categorical factors only.
            treatment.append({plan.label: held_ones for plan in plans})
            treatment_observed.append(np.zeros((data.n, 0)))
            treatment_diagnostics.append(())
        elif supplied is not None and time in supplied.treatment:
            by_plan, observed_matrix = supplied.treatment[time]
            treatment.append({plan.label: by_plan[plan.label] for plan in plans})
            treatment_observed.append(observed_matrix)
            treatment_diagnostics.append(())
        else:
            with (
                _naming_fit(f"the treatment model at node {time}"),
                kept_as(nuisance="treatment", node=time, role="treatment_learner"),
            ):
                _categorical_node(
                    data,
                    plans,
                    time,
                    at_risk,
                    fit_at,
                    np.nan_to_num(data.node_codes(time), nan=0.0),
                    treatment,
                    treatment_observed,
                    treatment_diagnostics,
                    numerators,
                    treatment_learner=treatment_learner,
                    folds=folds,
                    n_jobs=n_jobs,
                    models=node_models,
                )
        treatment_models.append(node_models[0] if node_models else None)
        if not data.censoring_names:
            censoring.append({plan.label: held_ones for plan in plans})
            continue
        arms = _policy_arms(data, plans, time) if arm_retention else 0
        retention_by_arm.append(None)
        divided = divided_censoring_at(data, time)
        tilted = tilted_censoring_at(data, time)
        if divided is not None:
            retention = np.nan_to_num(np.asarray(divided, dtype=float), nan=1.0)
            censoring.append({plan.label: retention for plan in plans})
            censoring_observed.append(retention)
            censoring_diagnostics.append(())
            known_censoring_nodes.append(time)
            censoring_models.append(None)
        elif supplied is not None and time in supplied.censoring and tilted is None:
            ones = np.ones(data.n)
            if _retains_every_eligible_unit(data, fit_at, data.censoring_target[:, time - 1]):
                censoring.append({plan.label: ones for plan in plans})
                censoring_observed.append(ones)
                no_censoring_nodes.append(time)
            else:
                by_plan, observed_retention, constant = supplied.censoring[time]
                censoring.append({plan.label: by_plan[plan.label] for plan in plans})
                censoring_observed.append(observed_retention)
                if constant:
                    no_censoring_folds[time] = constant
            censoring_diagnostics.append(())
            censoring_models.append(None)
        elif pooled is not None and tilted is None:
            censoring.append(pooled.by_plan[time])
            censoring_observed.append(pooled.observed[time])
            censoring_diagnostics.append(pooled.diagnostics)
            if pooled.constant_folds:
                no_censoring_folds[time] = pooled.constant_folds
            censoring_models.append(None)
        else:
            with (
                _naming_fit(f"the censoring model at node {time}"),
                kept_as(nuisance="censoring", node=time, role="censoring_learner"),
            ):
                factor = _retention_factor(
                    data,
                    plans,
                    time,
                    fit_at,
                    target=data.censoring_target[:, time - 1],
                    learner=censoring_learner,
                    folds=folds,
                    n_jobs=n_jobs,
                    keep_models=keep_models,
                    key="observed_censoring",
                    declared=tilted,
                    arms=arms,
                )
            retention_by_arm[-1] = factor.by_arm
            censoring.append(factor.by_plan)
            censoring_observed.append(factor.observed)
            censoring_diagnostics.append(factor.diagnostics)
            censoring_models.append(factor.model)
            if factor.tilt_effective_n is not None:
                tilt_effective_n[data.censoring_names[time - 1]] = factor.tilt_effective_n
            if factor.constant:
                no_censoring_nodes.append(time)
            if factor.constant_folds:
                no_censoring_folds[time] = factor.constant_folds
        if not data.eliminated:
            continue
        # The competing factor: P(D_t = 0 | H_t, C_t = 1), on the rows that passed the
        # censoring node.  It multiplies into the node's retention, so every reader of
        # ``censoring`` reads the product.
        assert data.retained is not None
        passed = fit_at & data.retained[:, time - 1]
        if pooled_competing is not None:
            by_plan = pooled_competing.by_plan[time]
            observed = pooled_competing.observed[time]
            competing_diagnostics.append(pooled_competing.diagnostics)
            if pooled_competing.constant_folds:
                no_competing_folds[time] = pooled_competing.constant_folds
            competing_models.append(None)
            retention_by_arm[-1] = None
        else:
            with (
                _naming_fit(f"the competing-event model at node {time}"),
                kept_as(nuisance="competing", node=time, role=competing_role),
            ):
                factor = _retention_factor(
                    data,
                    plans,
                    time,
                    passed,
                    target=data.uncensored[:, time - 1],
                    learner=competing_learner,
                    folds=folds,
                    n_jobs=n_jobs,
                    keep_models=keep_models,
                    key="observed_competing",
                    arms=arms,
                )
            retained_arms = retention_by_arm[-1]
            if retained_arms is not None:
                assert factor.by_arm is not None
                retention_by_arm[-1] = retained_arms * factor.by_arm
            by_plan, observed = factor.by_plan, factor.observed
            competing_diagnostics.append(factor.diagnostics)
            competing_models.append(factor.model)
            if factor.constant:
                no_competing_nodes.append(time)
            if factor.constant_folds:
                no_competing_folds[time] = factor.constant_folds
        competing.append(by_plan)
        competing_observed.append(observed)
        censoring_factor_observed.append(censoring_observed[-1])
        censoring[-1] = {label: censoring[-1][label] * by_plan[label] for label in censoring[-1]}
        censoring_observed[-1] = censoring_observed[-1] * observed
    return Mechanism(
        tuple(treatment),
        tuple(censoring),
        tuple(treatment_observed),
        tuple(censoring_observed),
        tuple(treatment_diagnostics),
        tuple(censoring_diagnostics),
        numerators,
        densities,
        tuple(no_censoring_nodes),
        no_censoring_folds,
        tuple(known_treatment_nodes),
        tuple(known_censoring_nodes),
        treatment_models=tuple(treatment_models) if keep_models else (),
        censoring_models=tuple(censoring_models) if keep_models else (),
        competing=tuple(competing),
        competing_observed=tuple(competing_observed),
        censoring_factor_observed=tuple(censoring_factor_observed),
        competing_diagnostics=tuple(competing_diagnostics),
        competing_models=tuple(competing_models) if keep_models else (),
        no_competing_nodes=tuple(no_competing_nodes),
        no_competing_folds=no_competing_folds,
        shifted_ratios={} if shifted is None else shifted,
        tilt_effective_n=tilt_effective_n,
        retention_by_arm=tuple(retention_by_arm),
    )


def _policy_arms(data: LongitudinalData, plans: Sequence[Plan], time: int) -> int:
    """The arms of node ``time`` when some plan draws its arm there from a stochastic policy.

    0 at every other node.  A modified treatment policy and an odds tilt hold no density of the
    arm before the mechanism is fitted, so they do not count.
    """
    drawn = data.node_kind(time) == "categorical" and any(
        plan.is_policy_node(time) and not plan.is_mtp_node(time) and not plan.is_tilt_node(time)
        for plan in plans
    )
    return len(data.treatment_levels[time - 1]) if drawn else 0


def plan_mechanism(
    data: LongitudinalData,
    plans: Sequence[Plan],
    *,
    treatment_learner: Learner,
    censoring_learner: Learner,
    folds: Folds,
    counter: Any,
    density_bins: int | None = None,
    ratio: str = "density",
    fit_rows: BoolArray | None = None,
    hazard_pooling: str = "node",
    competing_learner: Learner | None = None,
    unresolved: int = 0,
    n_jobs: int | None = None,
) -> list[tuple[str, str, Any]]:
    """The fits :func:`fit_mechanism` makes, counted without fitting.

    Each branch of :func:`fit_mechanism` is followed on the same rows: a held, divided or
    declared node fits nothing, a retention node where no eligible unit leaves fits nothing,
    and a training fold whose positive-weight rows hold one retention value fits nothing.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The resolved plans, as the fit receives them.
    treatment_learner : Learner
        The resolved treatment learner.
    censoring_learner : Learner
        The resolved censoring learner.
    folds : Folds
        The outer split, or the single fold with ``fit_rows``.
    counter : FitCounter
        Counts each fit, realized or at nominal counts.
    density_bins : int or None
        As :func:`fit_mechanism`.
    ratio : {"density", "classifier"}
        As :func:`fit_mechanism`.
    fit_rows : ndarray of bool or None
        As :func:`fit_mechanism`.
    hazard_pooling : {"node", "pooled"}
        As :func:`fit_mechanism`.
    competing_learner : Learner or None
        As :func:`fit_mechanism`.
    unresolved : int
        Plans not resolved yet, each holding a modified treatment policy at every continuous
        or mixed node: the tuned plans of a preview, whose maps need a fitted tuner.

    n_jobs : int or None
        As :func:`fit_mechanism`.  With it, a dose density's bins and memory refusal run
        as the fit runs them; ``None`` skips them.
    Returns
    -------
    list of tuple
        ``(factor, what, Count)``, with ``factor`` one of ``"treatment"``, ``"censoring"`` and
        ``"competing"``.
    """
    from ..interventions.joint_density import joint_density_inputs, plan_joint_density
    from ..learners.density import plan_conditional_density
    from ..learners.density_ratio import plan_classifier_ratio

    nominal = None if not counter.nominal else (1 if folds.is_single else folds.n_folds)
    seed_fixed = counter.seed_fixed
    competing_learner = censoring_learner if competing_learner is None else competing_learner
    out: list[tuple[str, str, Any]] = []
    fit_masks = data.regimen_masks(data.treatment)
    n_times = data.n_times

    def covariates_at(time: int) -> int | None:
        # The history the density conditions on, whose width the memory refusal reads.
        if n_jobs is None or nominal is not None:
            return None
        return data.history_width(time)

    def pooled(
        nodes: tuple[int, ...], at_risk: dict[int, BoolArray], target: Any, learner: Learner
    ) -> Any:
        if fit_rows is not None:
            at_risk = {time: rows & fit_rows for time, rows in at_risk.items()}
        stayed = np.concatenate(
            [np.where(at_risk[t], target[:, t - 1].astype(float), 0.0) for t in nodes]
        )
        mask = np.concatenate([at_risk[t] for t in nodes])
        stacked = Folds(np.tile(folds.assignment, len(nodes)), folds.n_folds)
        return counter.cross(
            learner,
            stayed,
            stacked,
            task="classification",
            fit_mask=mask,
            constant_skip=True,
            stack=len(nodes),
        )

    pooled_censoring = hazard_pooling == "pooled" and bool(data.censoring_names)
    pooled_competing = hazard_pooling == "pooled" and data.eliminated
    if pooled_censoring:
        known = data.known_mechanisms
        nodes = tuple(
            time
            for time in range(1, n_times + 1)
            if known is None or known.censoring_at(time) is None
        )
        rows = {
            time: fit_masks.uncensored[:, time - 1] & fit_masks.event_free[:, time - 1]
            for time in nodes
        }
        out.append(
            (
                "censoring",
                "pooled censoring mechanism",
                pooled(nodes, rows, data.censoring_target, censoring_learner),
            )
        )
    if pooled_competing:
        assert data.retained is not None
        nodes = tuple(range(1, n_times + 1))
        rows = {
            time: fit_masks.uncensored[:, time - 1]
            & fit_masks.event_free[:, time - 1]
            & data.retained[:, time - 1]
            for time in nodes
        }
        out.append(
            (
                "competing",
                "pooled competing-event mechanism",
                pooled(nodes, rows, data.uncensored, competing_learner),
            )
        )

    def classifier(target: FloatArray, fit_at: BoolArray) -> Any:
        return counter.cross(
            treatment_learner, target, folds, task="classification", fit_mask=fit_at
        )

    def ratio_classifier(fit_at: BoolArray, dose_columns: tuple[int, ...]) -> Any:
        return plan_classifier_ratio(
            treatment_learner,
            data.n,
            None if nominal is not None else folds,
            fit_mask=fit_at,
            groups=data.cluster,
            seed_fixed=seed_fixed,
            nominal_folds=nominal,
            dose_columns=dose_columns,
        )

    def retention(target: BoolArray, fit_at: BoolArray, learner: Learner) -> Any:
        if _retains_every_eligible_unit(data, fit_at, target):
            return None
        stayed = np.where(fit_at, target.astype(float), 0.0)
        return counter.cross(
            learner, stayed, folds, task="classification", fit_mask=fit_at, constant_skip=True
        )

    for time in range(1, n_times + 1):
        at_risk = fit_masks.uncensored[:, time - 1] & fit_masks.event_free[:, time - 1]
        fit_at = at_risk if fit_rows is None else at_risk & fit_rows
        kind = data.node_kind(time)
        retention_rows = fit_at
        if (
            kind in ("continuous", "mixed")
            and ratio == "density"
            and tilted_treatment_at(data, time) is None
        ):
            at_risk = positive_rows(data.weights, at_risk)
            fit_at = positive_rows(data.weights, fit_at)
        if data.is_held_node(time) or (
            tilted_treatment_at(data, time) is None and divided_treatment_at(data, time) is not None
        ):
            pass
        elif tilted_treatment_at(data, time) is not None or kind == "categorical":
            arm = np.nan_to_num(data.node_codes(time), nan=0.0)
            out.append(("treatment", "treatment mechanism", classifier(arm, fit_at)))
        elif kind == "mixed" and ratio == "density":
            layout, branches, _, _, evaluations = _mixed_node_inputs(data, plans, time, at_risk)
            inputs = joint_density_inputs(
                layout, branches, evaluations, n_bins=density_bins, fit_rows=fit_at
            )
            for what, count in plan_joint_density(
                layout,
                inputs,
                learner=treatment_learner,
                weights=data.weights,
                folds=None if nominal is not None else folds,
                n_bins=density_bins,
                groups=data.cluster,
                seed_fixed=seed_fixed,
                nominal_folds=nominal,
                n_jobs=n_jobs,
            ):
                out.append(("treatment", what, count))
        elif kind == "mixed" or ratio == "classifier":
            dose_columns = (
                component_dose_layout(
                    data.component_levels[time - 1],
                    data.component_names(time),
                    data.component_atoms(time),
                )[0]
                if kind == "mixed"
                else (0,)
            )
            for _ in range(len(plans) + unresolved):
                out.append(
                    (
                        "treatment",
                        "treatment density-ratio classifier",
                        ratio_classifier(fit_at, dose_columns),
                    )
                )
        else:
            dose = np.nan_to_num(data.node_codes(time), nan=0.0)
            atoms = data.node_atoms(time)
            edges = None
            if atoms:
                index = _atom_index(dose, tuple(float(atom) for atom in atoms))
                label = np.where(index >= 0, index + 1, 0).astype(float)
                out.append(("treatment", "dose atom classifier", classifier(label, fit_at)))
                none = fit_at & (index < 0)
                if none.any():
                    if not np.array_equal(fit_at, at_risk):
                        source = dose[at_risk & (index < 0)]
                        bins = (
                            default_density_bins(source.size)
                            if density_bins is None
                            else density_bins
                        )
                        edges = bin_edges(source, bins).tolist()
                    out.append(
                        (
                            "treatment",
                            "dose density",
                            plan_conditional_density(
                                treatment_learner,
                                dose,
                                data.weights,
                                None if nominal is not None else folds,
                                n_bins=density_bins,
                                edges=edges,
                                occupied=None
                                if edges is None
                                else bin_occupancy(source, np.asarray(edges)),
                                groups=data.cluster,
                                fit_mask=none,
                                seed_fixed=seed_fixed,
                                nominal_folds=nominal,
                                n_covariates=covariates_at(time),
                                n_jobs=1 if n_jobs is None else n_jobs,
                            ),
                        )
                    )
            else:
                if not np.array_equal(fit_at, at_risk):
                    source = dose[at_risk]
                    bins = (
                        default_density_bins(source.size) if density_bins is None else density_bins
                    )
                    edges = bin_edges(source, bins).tolist()
                out.append(
                    (
                        "treatment",
                        "dose density",
                        plan_conditional_density(
                            treatment_learner,
                            dose,
                            data.weights,
                            None if nominal is not None else folds,
                            n_bins=density_bins,
                            edges=edges,
                            occupied=None
                            if edges is None
                            else bin_occupancy(source, np.asarray(edges)),
                            groups=data.cluster,
                            fit_mask=fit_at,
                            seed_fixed=seed_fixed,
                            nominal_folds=nominal,
                            n_covariates=covariates_at(time),
                            n_jobs=1 if n_jobs is None else n_jobs,
                        ),
                    )
                )
        fit_at = retention_rows
        if not data.censoring_names:
            continue
        declared = divided_censoring_at(data, time) is not None
        pooled_here = pooled_censoring and tilted_censoring_at(data, time) is None
        if not (declared or pooled_here):
            count = retention(data.censoring_target[:, time - 1], fit_at, censoring_learner)
            if count is not None:
                out.append(("censoring", "censoring mechanism", count))
        if not data.eliminated:
            continue
        assert data.retained is not None
        if not pooled_competing:
            passed = fit_at & data.retained[:, time - 1]
            count = retention(data.uncensored[:, time - 1], passed, competing_learner)
            if count is not None:
                out.append(("competing", "competing-event mechanism", count))
    return out


@dataclass(frozen=True)
class _Retention:
    """One node's fitted retention factor: the censoring or the competing factor."""

    by_plan: dict[str, FloatArray]
    observed: FloatArray
    diagnostics: tuple[SuperLearnerDiagnostics, ...]
    model: Any
    constant: bool
    constant_folds: tuple[int, ...]
    #: The Kish effective sample size of a tilt classifier's weights on its training rows.
    tilt_effective_n: float | None = None
    #: ``(n, K)`` the factor at each arm of the node, when asked for.
    by_arm: FloatArray | None = None


def _retention_factor(
    data: LongitudinalData,
    plans: Sequence[Plan],
    time: int,
    fit_at: BoolArray,
    *,
    target: BoolArray,
    learner: Learner,
    folds: Folds,
    n_jobs: int,
    keep_models: bool,
    key: str,
    declared: FloatArray | None = None,
    arms: int = 0,
) -> _Retention:
    """Fit one retention factor at ``time`` on the rows ``fit_at``, out of fold.

    When no eligible row left (``target`` false), the factor is exactly one and no learner
    is fitted: the learner would see a constant target, which a standard classifier refuses.
    This is the first node of every default integer grid.

    ``declared`` is a declared retention read in the sample beside weights.  The learner
    then classifies the retention with weights ``w`` over the declared probability of what
    each row did, and the factor is ``r0 r / (r0 r + (1 - r0)(1 - r))`` with ``r0`` the
    declaration at the observed row and ``r`` the classifier at each plan's history
    (:func:`fit_mechanism`).  With no eligible row leaving, the classifier's limit is one and
    so is the factor.

    ``arms`` asks for the factor at that many arms of the node as well, each after the observed
    earlier history (:attr:`Mechanism.retention_by_arm`).  A declaration is known at what each
    row did and not at another arm, so it gives none.
    """
    ones = np.ones(data.n)
    if _retains_every_eligible_unit(data, fit_at, target):
        everywhere = np.ones((data.n, arms)) if arms else None
        return _Retention(
            {plan.label: ones for plan in plans}, ones, (), None, True, (), by_arm=everywhere
        )
    stayed = np.where(fit_at, target.astype(float), 0.0)
    weights = data.weights
    declared_retention = None
    if declared is not None:
        declared_retention = np.nan_to_num(np.asarray(declared, dtype=float), nan=1.0)
        weights = _tilt_weights(
            data,
            np.where(np.asarray(target, dtype=bool), declared_retention, 1.0 - declared_retention),
            fit_at,
            f"censoring_probabilities at {data.censoring_names[time - 1]!r} gives probability "
            "0 to what {count} at-risk unit(s) did",
        )
    designs = {
        plan.label: HistoryRows(data, time, plan.values, include_current=True) for plan in plans
    }
    observed_key = _internal_prediction_key(tuple(designs), key)
    observed_design = HistoryRows(data, time, include_current=True)
    prediction_designs = {**designs, observed_key: observed_design}
    arm_keys: list[str] = []
    for code in range(arms if declared is None else 0):
        arm_keys.append(_internal_prediction_key(tuple(prediction_designs), f"{key}_arm_{code}"))
        path = np.nan_to_num(np.asarray(data.treatment, dtype=float), nan=0.0)
        path[:, time - 1] = code
        prediction_designs[arm_keys[-1]] = HistoryRows(data, time, path, include_current=True)
    constant_folds: list[int] = []
    models: list[Any] | None = [] if keep_models else None
    with phase("mechanism_fit"):
        predictions, diagnostics = cross_fit_predictions(
            learner,
            observed_design,
            stayed,
            weights,
            folds,
            task="classification",
            predict_designs=prediction_designs,
            fit_mask=fit_at,
            groups=data.cluster,
            units=np.arange(data.n, dtype=np.int64),
            clip=(0.0, 1.0),
            n_jobs=n_jobs,
            constant_folds=constant_folds,
            models=models,
            mean_one_weights=declared is not None,
        )
    model = models[0] if models else None
    if declared_retention is not None:
        predictions = {
            name: _composed_retention(declared_retention, values)
            for name, values in predictions.items()
        }
        model = None if model is None else TiltedNodeModel(model)
    observed = np.asarray(predictions.pop(observed_key), dtype=float)
    by_arm = [np.asarray(predictions.pop(name), dtype=float) for name in arm_keys]
    return _Retention(
        predictions,
        observed,
        tuple(diagnostics),
        model,
        False,
        tuple(sorted(constant_folds)),
        None if declared is None else effective_sample_size(weights[fit_at], on_degenerate=0.0),
        np.column_stack(by_arm) if by_arm else None,
    )


@dataclass(frozen=True)
class TiltedNodeModel:
    """The kept classifier of a node whose declaration is read in the sample.

    The node's factor is the declaration composed with this classifier
    (:func:`fit_mechanism`), not the classifier's prediction, so a reader of a kept GLM
    factor's coefficients, such as the stacked equations of sequential IPW, does not read
    it as the factor's model.

    Parameters
    ----------
    classifier : object
        The fitted classifier of the tilt.
    """

    classifier: Any


def _tilt_weights(
    data: LongitudinalData, chance: FloatArray, fit_at: BoolArray, contradiction: str
) -> FloatArray:
    """The weights ``w / chance`` of a tilt classifier on ``fit_at``, zero elsewhere.

    ``chance`` is the declared probability of what each row did at the node.  A zero on a
    training row is a unit the declaration says could not have done what it did.
    """
    impossible = fit_at & (chance <= 0.0)
    if np.any(impossible):
        raise DataError(
            contradiction.format(count=int(np.count_nonzero(impossible)))
            + "; the data contradicts the declared mechanism"
        )
    weights = np.asarray(data.weights, dtype=float)
    return np.where(fit_at, weights / np.where(fit_at, chance, 1.0), 0.0)


def _composed(declared: FloatArray, ratio: FloatArray) -> FloatArray:
    """``declared * ratio`` normalised over the levels of each row.

    A row whose product is zero at every level keeps the declaration, which is then
    one-hot on a level the classifier gives no mass, and the tilt cannot move it.
    """
    product = np.asarray(declared, dtype=float) * np.asarray(ratio, dtype=float)
    total = product.sum(axis=1, keepdims=True)
    return np.where(total > 0.0, product / np.where(total > 0.0, total, 1.0), declared)


def _composed_retention(declared: FloatArray, ratio: FloatArray) -> FloatArray:
    """The tilted retention ``r0 r / (r0 r + (1 - r0)(1 - r))``, ``r0`` where it is 0 / 0."""
    stayed = declared * ratio
    total = stayed + (1.0 - declared) * (1.0 - ratio)
    return np.where(total > 0.0, stayed / np.where(total > 0.0, total, 1.0), declared)


def _pooled_competing(
    data: LongitudinalData,
    plans: Sequence[Plan],
    fit_masks: RegimenMasks,
    learner: Learner,
    folds: Folds,
    n_jobs: int,
    fit_rows: BoolArray | None = None,
) -> PooledCensoring:
    r"""The pooled competing factor of data that eliminates competing causes.

    One model of :math:`P(D_t = 0 \mid H_t, C_t = 1)` over every node, fitted on the rows at
    risk that passed each node's censoring, as :func:`_pooled_censoring` pools the
    censoring factor.
    """
    assert data.retained is not None
    nodes = tuple(range(1, data.n_times + 1))
    at_risk = {
        time: fit_masks.uncensored[:, time - 1]
        & fit_masks.event_free[:, time - 1]
        & data.retained[:, time - 1]
        for time in nodes
    }
    if fit_rows is not None:
        at_risk = {time: rows & fit_rows for time, rows in at_risk.items()}
    with phase("mechanism_fit"):
        return fit_pooled_censoring(
            data,
            plans,
            nodes,
            at_risk,
            learner=learner,
            folds=folds,
            n_jobs=n_jobs,
            target=data.uncensored,
        )


def _pooled_censoring(
    data: LongitudinalData,
    plans: Sequence[Plan],
    fit_masks: RegimenMasks,
    learner: Learner,
    folds: Folds,
    n_jobs: int,
    fit_rows: BoolArray | None = None,
) -> PooledCensoring:
    """The pooled censoring fit over the nodes whose retention is not declared known.

    ``fit_rows`` restricts the fit to one outer training fold's rows, as it restricts each
    per-node model; the fitted model still predicts every row.
    """
    known = data.known_mechanisms
    nodes = tuple(
        time
        for time in range(1, data.n_times + 1)
        if known is None or known.censoring_at(time) is None
    )
    at_risk = {
        time: fit_masks.uncensored[:, time - 1] & fit_masks.event_free[:, time - 1]
        for time in nodes
    }
    if fit_rows is not None:
        at_risk = {time: rows & fit_rows for time, rows in at_risk.items()}
    with phase("mechanism_fit"):
        return fit_pooled_censoring(
            data,
            plans,
            nodes,
            at_risk,
            learner=learner,
            folds=folds,
            n_jobs=n_jobs,
            target=data.censoring_target,
        )


def _filled_matrix(values: FloatArray | None) -> FloatArray:
    """A declared node matrix with each row that is not at risk filled uniformly.

    Such a row is never read: every reader masks it out first.  The fill keeps the
    arithmetic finite, as :data:`_FILLER` does for an unread prediction.
    """
    matrix = np.asarray(values, dtype=float)
    rows = ~np.all(np.isfinite(matrix), axis=1)
    if not np.any(rows):
        return matrix
    filled = np.array(matrix, copy=True)
    filled[rows] = 1.0 / matrix.shape[1]
    return filled


def preflight_known_mechanisms(
    data: LongitudinalData, plans: Sequence[Plan], bounds: tuple[float, float]
) -> None:
    """Check every declared factor before the first learner is fitted.

    Four checks, in order.  A declared value must be finite on every row at risk at its
    node.  A declared probability of zero for the arm an at-risk unit took, or a declared
    retention of zero for a unit that stayed, is refused, because the unit's data
    contradicts it; so is a retention of one for a unit that left, at a retention read in
    the sample beside weights, whose classifier divides by it.  These checks hold under both
    readings of ``mechanism_law``, since the tilt changes probabilities and not support.  A
    regimen that the declared design cannot identify is refused: see
    :func:`_refuse_unidentified_regimens`.  And the running product of the declared factors
    on every row that follows a plan must lie inside ``bounds``: truncating a known product
    moves the estimate with no variance reason.  An odds tilt node's factor is never bounded,
    so it is not part of that product.  With estimated factors beside declared
    ones, the product is over the declared factors alone, and the estimated factors keep
    the shipped truncation; a declaration read in the sample is not in the product.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel, which declares some factors known.
    plans : sequence of Plan
        The resolved plans.
    bounds : tuple of float
        The cumulative bound pair ``g_bounds`` resolves to.

    Raises
    ------
    CapabilityError
        For a product outside ``bounds``.
    DataError
        For a missing declared value on an at-risk row, for a contradicted zero, and for a
        regimen that the declared design does not identify.
    """
    known = data.known_mechanisms
    if known is None:
        return
    fit_masks = data.regimen_masks(data.treatment)
    for time in range(1, data.n_times + 1):
        at_risk = fit_masks.uncensored[:, time - 1] & fit_masks.event_free[:, time - 1]
        declared = None if data.is_held_node(time) else known.treatment_at(time)
        if declared is not None:
            node = data.decision_name(time)
            matrix = np.asarray(declared, dtype=float)
            missing = at_risk & ~np.all(np.isfinite(matrix), axis=1)
            if np.any(missing):
                raise DataError(
                    f"treatment_probabilities at node {node!r} is missing on "
                    f"{int(np.count_nonzero(missing))} row(s) at risk there; a declared "
                    "mechanism must give every at-risk unit its probabilities"
                )
            taken = np.nan_to_num(data.node_codes(time), nan=0.0).astype(np.int64)
            filled = _filled_matrix(matrix)
            contradicted = at_risk & (filled[np.arange(data.n), taken] <= 0.0)
            if np.any(contradicted):
                raise DataError(
                    f"treatment_probabilities at node {node!r} gives probability 0 to the arm "
                    f"that {int(np.count_nonzero(contradicted))} at-risk unit(s) took; the "
                    "data contradicts the declared mechanism"
                )
        retention = known.censoring_at(time) if data.censoring_names else None
        if retention is not None:
            name = data.censoring_names[time - 1]
            observed = at_risk & data.node_present(time)
            values = np.asarray(retention, dtype=float)
            missing = observed & ~np.isfinite(values)
            if np.any(missing):
                raise DataError(
                    f"censoring_probabilities at {name!r} is missing "
                    f"on {int(np.count_nonzero(missing))} row(s) at risk there"
                )
            # The censoring factor alone: a unit that passed censoring and then had a
            # prevented event still contradicts a declared retention of zero.
            passed = data.censoring_target[:, time - 1]
            stayed = observed & passed & (np.nan_to_num(values) <= 0.0)
            if np.any(stayed):
                raise DataError(
                    f"censoring_probabilities at {name!r} gives retention probability 0 to "
                    f"{int(np.count_nonzero(stayed))} unit(s) that stayed under observation; "
                    "the data contradicts the declared mechanism"
                )
            # A tilted retention divides each unit's weight by the declared probability of
            # what it did, so a unit that left where the declaration says it stays is refused
            # here, before its classifier.
            left = observed & ~passed & (np.nan_to_num(values) >= 1.0)
            if tilted_censoring_at(data, time) is not None and np.any(left):
                raise DataError(
                    f"censoring_probabilities at {name!r} gives retention probability 1 to "
                    f"{int(np.count_nonzero(left))} unit(s) that left; the data contradicts "
                    "the declared mechanism"
                )
    _refuse_unidentified_regimens(data, plans)
    refusal = known_product_refusal(data, plans, bounds)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)


def known_product_refusal(
    data: LongitudinalData, plans: Sequence[Plan], bounds: tuple[float, float]
) -> Refusal | None:
    """Return the refusal a cumulative bound pair meets on the declared factors, if any.

    The running product of the declared factors on every row that follows a plan must lie
    inside ``bounds``, because truncating a known product moves the estimate with no
    variance reason.  An odds tilt node's factor is never bounded, so it is not part of that
    product.  With estimated factors beside declared ones, the product is over the declared
    factors alone, and the estimated factors keep the shipped truncation.  A declaration
    read in the sample beside weights enters an estimated factor and is not in the product.

    :func:`preflight_known_mechanisms` raises this refusal for the fit's ``g_bounds``.
    :func:`~cleverly.longitudinal.estimator.longitudinal_truncation_curve` raises it for
    each pair of its grid, so the curve never replays a pair that the fit refuses.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The resolved plans.
    bounds : tuple of float
        The cumulative bound pair.

    Returns
    -------
    Refusal or None
        The refusal, or ``None`` when the panel declares no factor or every declared product
        lies inside ``bounds``.
    """
    if data.known_mechanisms is None:
        return None
    lower, upper = bounds
    for plan in plans:
        masks = plan.masks(data)
        running = np.ones(data.n)
        for time in range(1, data.n_times + 1):
            # A declaration read in the sample is the input of an estimated factor, which
            # the bounds truncate as any estimate, so it stays out of the product too.
            declared = None if data.is_held_node(time) else divided_treatment_at(data, time)
            # An odds tilt's factor is never bounded, so it stays out of the product.
            if declared is not None and not plan.is_tilt_node(time):
                filled = _filled_matrix(declared)
                running = running * filled[np.arange(data.n), plan.arm(time).astype(np.int64)]
            retention = divided_censoring_at(data, time) if data.censoring_names else None
            if retention is not None:
                running = running * np.nan_to_num(np.asarray(retention, dtype=float), nan=1.0)
            rows = positive_rows(data.weights, masks.following(time))
            moved = rows & ((running < lower) | (running > upper))
            if np.any(moved):
                values = running[rows]
                return Refusal(
                    RefusalReason.INVALID_DECLARATION,
                    f"the declared mechanism's cumulative probability under regimen "
                    f"{plan.label!r} leaves the truncation bounds g_bounds=[{lower:.4g}, "
                    f"{upper:.4g}] first at node {time} on {int(np.count_nonzero(moved))} "
                    f"following row(s) (smallest {float(np.min(values)):.4g}). Truncating a "
                    "known design mechanism moves the estimate with no variance reason.",
                    alternative=(
                        "Pass g_bounds=(lower, upper) that contains every declared cumulative "
                        "probability, such as a lower bound below the smallest one."
                    ),
                )
    return None


def _refuse_unidentified_regimens(data: LongitudinalData, plans: Sequence[Plan]) -> None:
    """Refuse a regimen that the declared design gives no unit a chance to follow.

    The check reads, for each plan and node, the rows that followed the plan through the
    previous node and are at risk at this one.  On those rows a declared zero is refused
    when the regimen needs the zero-probability event:

    =============================  ==========================================================
    node                           refused when, on a row at risk under the plan
    =============================  ==========================================================
    label or rule                  the declared probability of the assigned arm is 0
    odds tilt                      never: the tilt gives an arm of probability 0 no mass
    stochastic policy              the policy puts mass on an arm whose declared value is 0
    modified treatment policy      the policy sends a unit to a level whose declared value
                                   is 0
    declared censoring             the declared retention of a unit that took the regimen's
                                   arm is 0
    =============================  ==========================================================

    Such a unit's history occurs under the design, and no unit with it can follow the
    regimen.  Its mean there is then an extrapolation of the outcome regression, and an
    interval for it would describe no identified parameter.  A zero on a row that is not
    at risk under the plan is never read.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel, which declares some factors known.
    plans : sequence of Plan
        The resolved plans.

    Raises
    ------
    DataError
        For the first plan and node at which the declared design does not identify the
        regimen.
    """
    known = data.known_mechanisms
    assert known is not None
    rows = np.arange(data.n)
    for plan in plans:
        masks = plan.masks(data)
        stays = plan.support(data)
        for time in range(1, data.n_times + 1):
            at_risk = masks.at_risk(time)
            declared = None if data.is_held_node(time) else known.treatment_at(time)
            # An odds tilt puts no mass on an arm the mechanism gives probability 0.
            if declared is not None and not plan.is_tilt_node(time):
                filled = _filled_matrix(declared)
                if plan.is_mtp_node(time):
                    branches = plan.mtp_assignments[time - 1]
                    assert branches is not None
                    induced = np.zeros_like(filled)
                    for probability, level_map in branches:
                        induced = induced + np.asarray(probability).reshape(
                            -1, 1
                        ) * induced_probabilities(level_map, filled)
                    unsupported = at_risk & np.any((induced > 0.0) & (filled <= 0.0), axis=1)
                    reason = "sends a unit to a level the declared mechanism gives probability 0"
                elif plan.is_policy_node(time):
                    density = plan.policy_at(time)
                    unsupported = at_risk & np.any((density > 0.0) & (filled <= 0.0), axis=1)
                    reason = "draws an arm the declared mechanism gives probability 0"
                else:
                    assigned = filled[rows, plan.arm(time).astype(np.int64)]
                    unsupported = at_risk & (assigned <= 0.0)
                    reason = "assigns an arm the declared mechanism gives probability 0"
                if np.any(unsupported):
                    raise DataError(
                        _unidentified_message(
                            plan.label,
                            f"node {data.decision_name(time)!r}",
                            reason,
                            int(np.count_nonzero(unsupported)),
                        )
                    )
            retention = known.censoring_at(time) if data.censoring_names else None
            if retention is not None:
                values = np.nan_to_num(np.asarray(retention, dtype=float), nan=1.0)
                unsupported = at_risk & stays[:, time - 1] & (values <= 0.0)
                if np.any(unsupported):
                    raise DataError(
                        _unidentified_message(
                            plan.label,
                            f"censoring node {data.censoring_names[time - 1]!r}",
                            "needs a unit to stay where the declared retention is 0",
                            int(np.count_nonzero(unsupported)),
                        )
                    )


def _unidentified_message(label: str, node: str, reason: str, count: int) -> str:
    """The refusal of a regimen that the declared design does not identify."""
    return (
        f"regimen {label!r} is not identified under the declared design: at {node} it "
        f"{reason}, on {count} row(s) at risk under the regimen. No unit with those histories "
        "can follow the regimen, so its mean would extrapolate the outcome regression. "
        "Remove the regimen, or check the declared probabilities at that node."
    )


def _retains_every_eligible_unit(
    data: LongitudinalData, at_risk: BoolArray, stayed: BoolArray
) -> bool:
    """Whether no unit at risk before a retention node, with positive weight, left.

    ``stayed`` is the node's ``(n,)`` retention target.  A zero-weight row is in no weighted
    fit, so it cannot make the node's retention rate differ from one.
    """
    eligible = at_risk & (data.weights > 0.0)
    return not bool(np.any(eligible & ~stayed))


def _categorical_node(
    data: LongitudinalData,
    plans: Sequence[Plan],
    time: int,
    at_risk: BoolArray,
    fit_at: BoolArray,
    arm: FloatArray,
    treatment: list[dict[str, FloatArray]],
    treatment_observed: list[FloatArray],
    treatment_diagnostics: list[tuple[SuperLearnerDiagnostics, ...]],
    numerators: dict[str, dict[int, FloatArray]],
    *,
    treatment_learner: Learner,
    folds: Folds,
    n_jobs: int,
    models: list[Any] | None = None,
    declared: FloatArray | None = None,
    tilt_effective_n: dict[str, float] | None = None,
) -> None:
    r"""One categorical node's multinomial mechanism, and its policy nodes' numerators.

    At a modified treatment policy node the numerator is the discrete formula of Díaz,
    Williams, Hoffman and Schenck (2023, Section 4), :math:`g^d(A_t \mid H_t) =
    \sum_e p(e) \sum_s 1\{d_e(s, H_t) = A_t\}\, g(s \mid H_t)`, read from the same
    out-of-fold multinomial the denominator selects from.  It is not bounded; the bound
    applies to the running denominator, as for a known policy's :math:`q`.

    ``declared`` is a declaration read in the sample beside weights: the multinomial is then
    the tilt classifier, fitted with weights ``w / declared(A_t | H_t)``, and every
    prediction is composed with the declaration (:func:`fit_mechanism`), and the Kish effective
    sample size of those weights on ``fit_at`` goes into ``tilt_effective_n`` under the node's
    column.
    """
    designs = {plan.label: HistoryRows(data, time, plan.values) for plan in plans}
    observed_key = _internal_prediction_key(tuple(designs), "observed_treatment")
    observed_design = HistoryRows(data, time)
    prediction_designs = {**designs, observed_key: observed_design}
    weights = data.weights
    if declared is not None:
        weights = _tilt_weights(
            data,
            declared[np.arange(data.n), arm.astype(np.int64)],
            fit_at,
            f"treatment_probabilities at node {data.decision_name(time)!r} gives probability 0 "
            "to the arm that {count} at-risk unit(s) took",
        )
        if tilt_effective_n is not None:
            tilt_effective_n[data.decision_name(time)] = effective_sample_size(
                weights[fit_at], on_degenerate=0.0
            )
    with phase("mechanism_fit"):
        classes = tuple(float(code) for code in range(len(data.treatment_levels[time - 1])))
        probabilities, diagnostics = cross_fit_predictions(
            treatment_learner,
            observed_design,
            arm,
            weights,
            folds,
            task="classification",
            predict_designs=prediction_designs,
            fit_mask=fit_at,
            groups=data.cluster,
            units=np.arange(data.n, dtype=np.int64),
            clip=(0.0, 1.0),
            classes=classes,
            n_jobs=n_jobs,
            models=models,
            mean_one_weights=declared is not None,
        )
    if declared is not None:
        probabilities = {
            name: _composed(declared, values) for name, values in probabilities.items()
        }
        if models:
            models[0] = TiltedNodeModel(models[0])
    treatment_observed.append(np.asarray(probabilities.pop(observed_key), dtype=float))
    treatment_diagnostics.append(tuple(diagnostics))
    rows = np.arange(data.n)
    treatment.append(
        {
            plan.label: probabilities[plan.label][rows, plan.arm(time).astype(np.int64)]
            for plan in plans
        }
    )
    _mtp_numerators(data, plans, time, at_risk, probabilities, numerators)


def _mtp_numerators(
    data: LongitudinalData,
    plans: Sequence[Plan],
    time: int,
    at_risk: BoolArray,
    mechanisms: dict[str, FloatArray],
    numerators: dict[str, dict[int, FloatArray]],
) -> None:
    r"""Each modified treatment policy's ratio numerator at categorical node ``time``.

    The discrete formula :math:`g^d(A_t \mid H_t)` reads ``mechanisms[plan.label]``, the
    ``(n, K)`` mechanism of the plan: the fitted one, or the declared one at a known node.
    A known mechanism is the degenerate estimate :math:`g_n = g_0`, so the remainder, a
    product of the ratio error and the outcome error, is zero there.
    """
    rows = np.arange(data.n)
    codes = np.nan_to_num(data.node_codes(time), nan=0.0).astype(np.int64)
    for plan in plans:
        if not plan.is_mtp_node(time):
            continue
        assigned = plan.mtp_assignments[time - 1]
        assert assigned is not None
        g = np.asarray(mechanisms[plan.label], dtype=float)
        numerator = np.zeros(data.n)
        for probability, level_map in assigned:
            numerator = numerator + probability * induced_probabilities(level_map, g)[rows, codes]
        numerators[plan.label][time] = np.where(at_risk, numerator, 0.0)


def _continuous_node_ratios(
    data: LongitudinalData,
    plans: Sequence[Plan],
    time: int,
    at_risk: BoolArray,
    numerators: dict[str, dict[int, FloatArray]],
    *,
    fit_at: BoolArray,
    treatment_learner: Learner,
    folds: Folds,
    density_bins: int | None,
    ratio: str,
    n_jobs: int,
    shifted: dict[str, dict[int, dict[tuple[str, int], FloatArray]]] | None = None,
) -> ConditionalDensity | MixedDensity | None:
    """A continuous or mixed node's policy ratios, by the binned density or by classification.

    The density route fits one pooled-hazard density of the dose given the observed
    history on the rows at risk, with bin edges from those rows of the whole sample, and
    evaluates each plan's policy by Equation (3) of Díaz, Williams, Hoffman and Schenck
    (2023).  The classifier route fits one stacked classifier per plan (their Section 5.4).
    Both are cross-fitted on ``folds``, so every row's ratio comes from a model that did not
    train on it.  Every plan holds a modified treatment policy at a continuous node, since
    :func:`~cleverly.longitudinal.regimen.refuse_continuous_assignments` refuses the rest.

    A mixed node, a vector with a continuous component, reaches this function on the
    classifier route; :func:`_mixed_node_density` is its density route.  Its stacked
    design is :meth:`~cleverly.longitudinal.LongitudinalData.component_design` of the
    observed components and of each branch's assigned components: every dose as
    itself and every categorical component as its own indicators.  The odds of the label
    are then the ratio of the joint law the policy induces to the observed one, with
    respect to counting measure on the categorical cells times Lebesgue measure on the
    doses (their Section 5.4 holds for any common dominating measure).

    With ``shifted``, each plan's ratio is also read at every plan's branch doses, from the
    same fitted density or classifier, and filed there by plan, node and
    ``(source plan, branch)``.  A mixed node has none.
    """
    if data.node_kind(time) == "mixed":
        _mixed_node_ratios(
            data,
            plans,
            time,
            at_risk,
            numerators,
            fit_at=fit_at,
            treatment_learner=treatment_learner,
            folds=folds,
            ratio=ratio,
            n_jobs=n_jobs,
        )
        return None
    dose = np.nan_to_num(data.node_codes(time), nan=0.0)
    history = data.history_design(time)
    frame = lazy_frame(lambda: data.policy_frame(time))
    atoms = data.node_atoms(time)
    density: ConditionalDensity | MixedDensity | None = None
    declared = data.node_support(time)
    # The node's declared support, on the observed history: the density reads each row over
    # it (``learners.density``).  The hazard fit does not read it.
    support = None if declared is None or ratio != "density" else declared.bounds(frame, data.n)
    # The classifier's step columns read the same declared support on the observed history.
    steps_support = (
        None if declared is None or ratio == "density" else declared.bounds(frame, data.n)
    )
    if ratio == "density":
        at_risk = positive_rows(data.weights, at_risk)
        fit_at = positive_rows(data.weights, fit_at)
    active = positive_rows(data.weights) if ratio == "density" else None
    if ratio == "density" and atoms:
        # A dose with declared atoms: the multinomial "which atom, or none" and the binned
        # density of the rows with no atom, on the same folds.  A
        # training fold's own fit reads its bin edges from every row at risk.
        with kept_as(nuisance="density"):
            density, _ = fit_mixed_density(
                treatment_learner,
                history,
                dose,
                data.weights,
                folds,
                atoms=atoms,
                n_bins=density_bins,
                groups=data.cluster,
                n_jobs=n_jobs,
                fit_mask=fit_at,
                edge_rows=None if np.array_equal(fit_at, at_risk) else at_risk,
                support=support,
            )
    elif ratio == "density":
        edges = None
        occupied = None
        if not np.array_equal(fit_at, at_risk):
            # One outer training fold's own density (``fit_rows=``).  Its bin edges are the
            # out-of-fold fit's, read from every row at risk, and so is the occupancy that
            # breaks its segments, so at the fold's held-out rows it is the model the
            # out-of-fold mechanism uses there.
            grid_values = dose[at_risk]
            bins = default_density_bins(grid_values.size) if density_bins is None else density_bins
            grid = bin_edges(grid_values, bins)
            edges = grid.tolist()
            occupied = bin_occupancy(grid_values, grid)
        with kept_as(nuisance="density"):
            density, _ = fit_conditional_density(
                treatment_learner,
                history,
                dose,
                data.weights,
                folds,
                n_bins=density_bins,
                edges=edges,
                occupied=occupied,
                support=support,
                groups=data.cluster,
                n_jobs=n_jobs,
                fit_mask=fit_at,
            )
    if shifted is not None:
        # variance="policy_weighted": the same ratios, and each plan's ratio at every plan's
        # branch doses.  The default runs the shipped loop below.
        sources = [
            ((source.label, branch), target)
            for source in plans
            for branch, target in enumerate(source.carry_targets(time) or ())
        ]
        for plan in plans:
            targets = plan.carry_targets(time)
            assert targets is not None
            if density is not None:
                numerator = _density_numerator(plan, time, dose, frame, density, active)
                moved = [
                    _density_numerator(plan, time, target, frame, density, active)
                    for _, target in sources
                ]
            else:
                with kept_as(nuisance="ratio", regimen=plan.label):
                    numerator, *moved = _classifier_numerators(
                        plan,
                        time,
                        targets,
                        [target for _, target in sources],
                        treatment_learner=treatment_learner,
                        history=history,
                        dose=dose,
                        weights=data.weights,
                        folds=folds,
                        fit_at=fit_at,
                        groups=data.cluster,
                        n_jobs=n_jobs,
                        atoms=atoms,
                        frame=frame,
                        support=steps_support,
                    )
            numerators[plan.label][time] = np.where(at_risk, numerator, 0.0)
            shifted[plan.label][time] = {
                key: np.where(at_risk, value, 0.0)
                for (key, _), value in zip(sources, moved, strict=True)
            }
        return density
    for plan in plans:
        targets = plan.carry_targets(time)
        assert targets is not None
        if density is not None:
            numerator = _density_numerator(plan, time, dose, frame, density, active)
        else:
            with kept_as(nuisance="ratio", regimen=plan.label):
                numerator = _classifier_numerator(
                    plan,
                    time,
                    targets,
                    treatment_learner=treatment_learner,
                    history=history,
                    dose=dose,
                    weights=data.weights,
                    folds=folds,
                    fit_at=fit_at,
                    groups=data.cluster,
                    n_jobs=n_jobs,
                    atoms=atoms,
                    frame=frame,
                    support=steps_support,
                )
        numerators[plan.label][time] = np.where(at_risk, numerator, 0.0)
    return density


def _node_branches(plan: Plan, time: int) -> tuple[tuple[float, Any], ...]:
    """The branches of a plan's policy at a node: the resolved map the plan was built from."""
    return policy_branches(plan.regimen.plan[time - 1])  # type: ignore[union-attr]


def _density_numerator(
    plan: Plan,
    time: int,
    dose: FloatArray,
    frame: Any,
    density: ConditionalDensity | MixedDensity,
    active: BoolArray | None = None,
) -> FloatArray:
    """The density-route ratio of one plan at a continuous node, at the observed doses.

    The density is out of fold, so row ``i`` reads the model of the fold that holds it out.
    A fold-average plan evaluates that model under the same fold's map.  Every other plan, a
    population-target plan included, evaluates it under the plan's own map: the full-sample
    tuner :math:`\\theta_n` (``test_t_e7_each_fold_trains_at_its_own_tuner``).
    """

    def ratio(source: Plan) -> FloatArray:
        numerator = np.zeros(dose.size)
        for probability, branch in _node_branches(source, time):
            numerator = numerator + probability * branch_ratio(branch, dose, frame, density, active)
        return numerator

    if not plan.fold_average:
        return ratio(plan)
    assert plan.folds is not None
    owner = np.asarray(plan.folds.assignment)
    out = np.zeros(dose.size)
    for k, fold_plan in enumerate(plan.fold_plans):
        out = np.where(owner == k, ratio(fold_plan), out)
    return out


def _node_steps(
    plan: Plan,
    time: int,
    folds: Folds,
    frame: Any,
    support: tuple[FloatArray, FloatArray] | None,
    dose: FloatArray,
    atoms: tuple[float, ...] = (),
) -> Any:
    """A node's step columns for a plan's classifier (``classifier_ratio(steps=)``).

    Every branch of the plan's policy at the node lowers on the node's policy frame.  A plan
    with fold plans on several folds lowers each fold's own map.  The bounds are the node's
    declared support, or else the one-sided observed bound of the fold's fitted training
    rows with positive weight, at risk and off the node's declared atoms.
    """
    if frame is None:
        return None
    sources = plan.fold_plans if plan.fold_plans and not folds.is_single else (plan,)
    branch_sets = [[branch for _, branch in _node_branches(source, time)] for source in sources]
    return _policy_steps(branch_sets, frame, dose.size, support, dose, atoms)


def _classifier_assignments(
    plan: Plan, time: int, targets: tuple[FloatArray, ...], folds: Folds
) -> tuple[tuple[tuple[float, FloatArray], ...], list[tuple[tuple[float, FloatArray], ...]] | None]:
    """Pair each fold's assigned doses with that same fold's branch probabilities."""

    def pairs(source: Plan, doses: tuple[FloatArray, ...]) -> tuple[tuple[float, FloatArray], ...]:
        return tuple(
            (probability, target)
            for (probability, _), target in zip(_node_branches(source, time), doses, strict=True)
        )

    if not plan.fold_plans or folds.is_single:
        return pairs(plan, targets), None
    by_fold = []
    for source in plan.fold_plans:
        own = source.carry_targets(time)
        assert own is not None
        by_fold.append(pairs(source, own))
    # classifier_ratio uses the per-fold blocks for every cross-fitted model.
    return by_fold[0], by_fold


def _classifier_numerator(
    plan: Plan,
    time: int,
    targets: tuple[FloatArray, ...],
    *,
    treatment_learner: Learner,
    history: FloatArray,
    dose: FloatArray,
    weights: FloatArray,
    folds: Folds,
    fit_at: BoolArray,
    groups: Any,
    n_jobs: int,
    atoms: Sequence[float],
    frame: Any = None,
    support: tuple[FloatArray, FloatArray] | None = None,
) -> FloatArray:
    """The classifier-route ratio of one plan at a continuous node, at the observed doses.

    For a tuned or fitted policy, each classifier stacks the doses assigned by
    the map learned on its training rows. Each branch contributes its probability
    under that map, even when other folds have different numbers of branches.
    """
    assigned, by_fold = _classifier_assignments(plan, time, targets, folds)
    steps = _node_steps(plan, time, folds, frame, support, dose, tuple(atoms))
    (numerator,) = classifier_ratio(
        treatment_learner,
        history,
        dose,
        assigned,
        weights,
        folds,
        evaluate_at=[dose],
        fit_mask=fit_at,
        groups=groups,
        n_jobs=n_jobs,
        atoms=atoms,
        assigned_by_fold=by_fold,
        steps=steps,
        dose_columns=(0,),
    )
    return numerator


def _classifier_numerators(
    plan: Plan,
    time: int,
    targets: tuple[FloatArray, ...],
    extra: Sequence[FloatArray],
    *,
    treatment_learner: Learner,
    history: FloatArray,
    dose: FloatArray,
    weights: FloatArray,
    folds: Folds,
    fit_at: BoolArray,
    groups: Any,
    n_jobs: int,
    atoms: Sequence[float],
    frame: Any = None,
    support: tuple[FloatArray, FloatArray] | None = None,
) -> list[FloatArray]:
    """:func:`_classifier_numerator`, and the same classifier's ratio at each dose of ``extra``.

    Only ``variance="policy_weighted"`` calls it. It shares the branch assignments of
    :func:`_classifier_numerator`.

    Returns the ratio at the observed doses, then the ratio at each dose of ``extra``.
    """
    assigned, by_fold = _classifier_assignments(plan, time, targets, folds)
    steps = _node_steps(plan, time, folds, frame, support, dose, tuple(atoms))
    return classifier_ratio(
        treatment_learner,
        history,
        dose,
        assigned,
        weights,
        folds,
        evaluate_at=[dose, *extra],
        fit_mask=fit_at,
        groups=groups,
        n_jobs=n_jobs,
        atoms=atoms,
        assigned_by_fold=by_fold,
        steps=steps,
        dose_columns=(0,),
    )


def _mixed_node_ratios(
    data: LongitudinalData,
    plans: Sequence[Plan],
    time: int,
    at_risk: BoolArray,
    numerators: dict[str, dict[int, FloatArray]],
    *,
    fit_at: BoolArray,
    treatment_learner: Learner,
    folds: Folds,
    ratio: str,
    n_jobs: int,
) -> None:
    """Each plan's ratio at a mixed node, by one stacked classifier per plan.

    The classifier reads :meth:`~cleverly.longitudinal.LongitudinalData.component_design`
    beside the history, so it sees every component of the node.  The density route is
    :func:`_mixed_node_density`, which :func:`fit_mechanism` calls instead; the check here
    keeps a direct caller from reaching a density of one column.
    """
    if ratio != "classifier":
        raise ValueError("the density route at a mixed node is _mixed_node_density")
    history = data.history_design(time)
    observed = data.component_design(time)
    dose_columns, atom_columns = component_dose_layout(
        data.component_levels[time - 1], data.component_names(time), data.component_atoms(time)
    )

    def stacked(source: Plan) -> tuple[tuple[float, FloatArray], ...]:
        targets = source.carry_targets(time)
        assert targets is not None
        node = source.regimen.plan[time - 1]  # type: ignore[union-attr]
        assert isinstance(node, JointPolicy)
        return tuple(
            (probability, data.component_design(time, target))
            for (probability, _), target in zip(joint_branches(node), targets, strict=True)
        )

    for plan in plans:
        # Only the resolved fold knows both its branch law and its assigned components.
        by_fold = None
        if plan.fold_plans and not folds.is_single:
            by_fold = [stacked(source) for source in plan.fold_plans]
        with kept_as(nuisance="ratio", regimen=plan.label):
            (numerator,) = classifier_ratio(
                treatment_learner,
                history,
                observed,
                stacked(plan) if by_fold is None else by_fold[0],
                data.weights,
                folds,
                evaluate_at=[observed],
                fit_mask=fit_at,
                groups=data.cluster,
                n_jobs=n_jobs,
                assigned_by_fold=by_fold,
                dose_columns=dose_columns,
                atom_columns=atom_columns,
            )
        numerators[plan.label][time] = np.where(at_risk, numerator, 0.0)


def _mixed_node_density(
    data: LongitudinalData,
    plans: Sequence[Plan],
    time: int,
    at_risk: BoolArray,
    numerators: dict[str, dict[int, FloatArray]],
    *,
    fit_at: BoolArray,
    treatment_learner: Learner,
    folds: Folds,
    density_bins: int | None,
    n_jobs: int,
) -> JointDensityParts:
    r"""A mixed node's law by the chain rule, and each plan's numerator, on the density route.

    The node's law factors as :math:`g_C(c \mid H_t) \prod_k g_k(d_k \mid d_{<k}, c, H_t)`
    (:mod:`~cleverly.interventions.joint_density`).  The numerator of a plan is
    :math:`g^d(C_t, D_t \mid H_t) / \prod_k g_k(D_t \mid \ldots)` at the observed value,
    and :func:`fit_mechanism` puts :math:`g_C(C_t \mid H_t)` into the bounded running
    denominator, as a categorical node does.  The cumulative weight is then
    :math:`g^d / g` with the categorical factor bounded.  Each branch's assigned value is
    also evaluated, for the positivity warning of :func:`warn_unsupported_values`.
    """
    at_risk = positive_rows(data.weights, at_risk)
    fit_at = positive_rows(data.weights, fit_at)
    layout, branches, owners, targets, evaluations = _mixed_node_inputs(data, plans, time, at_risk)
    parts = evaluate_joint_density(
        layout,
        branches,
        evaluations,
        learner=treatment_learner,
        weights=data.weights,
        folds=folds,
        n_bins=density_bins,
        groups=data.cluster,
        n_jobs=n_jobs,
        fit_rows=fit_at,
    )
    from ..interventions.policy import Scale, Shift, _is_identity_map

    cell = parts.targets[:, 0]
    observed = parts.cell_probabilities[np.arange(data.n), np.maximum(cell, 0)]
    g_cell = parts.cell_probabilities
    induced = np.einsum("ibk,ik->ib", parts.induced[:, 0], g_cell)
    doses = parts.observed[:, 0]
    safe = np.where(doses > 0.0, doses, 1.0)
    for plan in plans:
        numerator = np.zeros(data.n)
        owner = None if plan.folds is None else np.asarray(plan.folds.assignment)
        for label, probability, branch, fold in owners:
            if label != plan.label:
                continue
            term = probability * induced[:, branch]
            if fold is not None:
                assert owner is not None
                term = np.where(owner == fold, term, 0.0)
            numerator = numerator + term
        ratio = np.where(doses > 0.0, numerator / safe, 0.0)
        # The joint density cancels only for a declared identity of the whole
        # vector. Keep the cell factor for the ordinary categorical bound.
        valid = (
            (cell >= 0) & (doses > 0) & np.isfinite(doses) & (observed > 0) & np.isfinite(observed)
        )
        for fold in {k for label, _, _, k in owners if label == plan.label}:
            active = [
                branches[j]
                for label, p, j, k in owners
                if label == plan.label and k == fold and p > 0
            ]
            if active and all(
                isinstance(move, (Shift, Scale)) and _is_identity_map(move)
                for item in active
                for move in item.declared.values()
            ):
                use = valid if fold is None else valid & (owner == fold)
                ratio[use] = observed[use]
        numerators[plan.label][time] = np.where(at_risk, ratio, 0.0)
    for (_, _, branch, _), target, index in zip(
        owners, targets, range(1, len(targets) + 1), strict=True
    ):
        moved = at_risk & np.any(np.asarray(target) != layout.natural, axis=1)
        warn_unsupported_values(branches[branch].name, parts, index, moved, layout.where)
    return parts


def _mixed_node_inputs(
    data: LongitudinalData, plans: Sequence[Plan], time: int, at_risk: BoolArray
) -> tuple[
    NodeLayout,
    list[JointBranch],
    list[tuple[str, float, int, int | None]],
    list[FloatArray],
    list[JointEvaluation],
]:
    """The layout, branches, owners, targets and evaluations of :func:`_mixed_node_density`.

    It fits nothing, so :func:`plan_mechanism` reads the same node.
    """
    components = data.node_components(time)
    natural = np.nan_to_num(data.node_values(time), nan=0.0)
    layout = NodeLayout(
        components,
        natural,
        at_risk,
        lambda extra: data.policy_frame(time, extra),
        data.history_design(time),
        f"node {data.treatment_names[time - 1]!r} at time {time}",
        component_atom_layout(components, data.component_atoms(time)),
        component_support_layout(components, data.component_supports(time)),
    )
    branches: list[JointBranch] = []
    # ``(plan, probability, branch, fold)``: the fold whose rows a branch's ratio serves,
    # ``None`` for every row.  A fold-average plan reads, at a row of fold k, fold k's map
    # at its training tuner; every other plan reads its own map.
    owners: list[tuple[str, float, int, int | None]] = []
    sources: list[tuple[Plan, int | None]] = []
    for plan in plans:
        own: list[tuple[Plan, int | None]] = (
            [(fold_plan, k) for k, fold_plan in enumerate(plan.fold_plans)]
            if plan.fold_average
            else [(plan, None)]
        )
        for source, fold in own:
            node = source.regimen.plan[time - 1]  # type: ignore[union-attr]
            assert isinstance(node, JointPolicy)
            for probability, mapping in joint_branches(node):
                owners.append((plan.label, probability, len(branches), fold))
                branches.append(JointBranch(node.name, mapping, node.order))
            sources.append((source, fold))
    targets = [target for source, _ in sources for target in (source.carry_targets(time) or ())]
    evaluations = [JointEvaluation(natural, tuple(range(len(branches))))] + [
        JointEvaluation(np.asarray(target, dtype=float)) for target in targets
    ]
    return layout, branches, owners, targets, evaluations


def seed_carried(data: LongitudinalData, scaler: OutcomeScaler, *, horizon: int) -> FloatArray:
    r""":math:`\bar Q_{h+1}`, what the backward recursion from horizon ``h`` starts from.

    On a survival fit it is zero, so that the composition at the first node visited
    returns :math:`Y_h` exactly and the two statements of the recursion are one.  On an
    end-of-study fit it is the scaled outcome, filled at the rows no node reads, and the
    only horizon is ``T``.  On a repeated outcome it is the scaled :math:`Y_h`, the outcome
    of the panel truncated after node ``h``, filled where the unit was censored by then.

    ``horizon`` is required, so that a caller cannot seed every horizon of a repeated
    outcome with the last node's value by omission.
    """
    if data.is_survival:
        return np.zeros(data.n)
    if not data.is_repeated and horizon != data.n_times:
        raise LongitudinalError(
            f"an end-of-study outcome has one horizon, t={data.n_times}; got t={horizon}"
        )
    observed_outcome = data.uncensored_through(horizon)
    values = np.nan_to_num(data.outcome_at(horizon), nan=0.0)
    scaled = np.where(observed_outcome, scaler.scale(values), _FILLER)
    return np.clip(scaled, 0.0, 1.0)


def preflight_terminal_outcomes(
    data: LongitudinalData,
    plans: Sequence[Plan],
    horizons: Sequence[int],
    folds: Folds,
) -> None:
    """Check that every reported horizon has followers, before any mechanism learner fits.

    Who follows a regimen through a horizon does not depend on a fitted nuisance, so a
    regimen, horizon or outer training complement with no follower is refused now.  A
    horizon whose followers all hold one event value is not refused: its regression is that
    value (:func:`constant_target`).

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        Resolved regimen assignments.
    horizons : sequence of int
        Reported outcome or event times.
    folds : Folds
        The realized outer split.
    """
    preflight_policy_support(data, plans, horizons, folds)
    for plan in plans:
        masks = plan.masks(data)
        for horizon in horizons:
            at_risk = masks.at_risk(horizon)
            followers = masks.following(horizon)
            for outer_fold, train_rows in _fit_rows(data, folds):
                _require_regimen_followers(
                    data, plan, horizon, at_risk, followers & train_rows, outer_fold=outer_fold
                )


def _fit_rows(data: LongitudinalData, folds: Folds) -> list[tuple[int | None, BoolArray]]:
    """Each outer training set as a row mask, with its fold index, or ``None`` in sample."""
    if folds.is_single:
        return [(None, np.ones(data.n, dtype=bool))]
    rows: list[tuple[int | None, BoolArray]] = []
    for fold, (train, _) in enumerate(folds):
        train_rows = np.zeros(data.n, dtype=bool)
        train_rows[train] = True
        rows.append((fold, train_rows))
    return rows


def preflight_policy_support(
    data: LongitudinalData,
    plans: Sequence[Plan],
    horizons: Sequence[int],
    folds: Folds,
) -> None:
    """Check every policy node's regression support before any learner is fitted.

    A policy node's regression predicts every level the policy can draw.  A level with
    positive policy probability on an at-risk row and no fitted row at that level has an
    all-zero design column, so the regression would extrapolate to it.  Nothing here reads a
    fit, so every policy node up to the last horizon, and every outer training set, is
    checked now.  The checks are the ones :func:`_fit_node_regression` repeats.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        Resolved regimen assignments.
    horizons : sequence of int
        Reported outcome or event times.
    folds : Folds
        The realized outer split.
    """
    last = max(horizons)
    for plan in plans:
        if not plan.has_policy:
            continue
        masks = plan.masks(data)
        for time in range(last, 0, -1):
            if not plan.is_policy_node(time):
                continue
            at_risk = masks.at_risk(time)
            followers = masks.following(time)
            for outer_fold, train_rows in _fit_rows(data, folds):
                fitted_on = followers & train_rows
                _require_regimen_followers(
                    data, plan, time, at_risk, fitted_on, outer_fold=outer_fold
                )
                # Fold k's regression predicts only the levels fold k's own policy draws.
                fold_plans = () if outer_fold is None else plan.fold_plans
                own = fold_plans[outer_fold] if fold_plans else plan  # type: ignore[index]
                _check_policy_arm_support(
                    data, own, time, at_risk, fitted_on, outer_fold=outer_fold
                )


def _check_policy_arm_support(
    data: LongitudinalData,
    plan: Plan,
    time: int,
    at_risk: BoolArray,
    fitted_on: BoolArray,
    *,
    outer_fold: int | None,
) -> None:
    """Check positive-weight demand at risk against positive-weight training recipients.

    The residuals of the influence curve read the observed arms only, so they cannot see
    the bias of a prediction at a level no fitted row received.  This check is the only
    guard against it.
    """
    if not plan.is_policy_node(time) or data.node_kind(time) != "categorical":
        return
    positive = data.weights > 0
    at_risk = at_risk & positive
    fitted_on = fitted_on & positive
    density = plan.policy_at(time)
    observed = plan.arm(time)
    for code, level in enumerate(data.treatment_levels[time - 1]):
        if not np.any(density[at_risk, code] > 0.0):
            continue
        if np.any(fitted_on & (observed == float(code))):
            continue
        where = "" if outer_fold is None else f" in outer training fold {outer_fold + 1}"
        if data.weights_name is not None or not positive.all():
            where = " of positive weight" + where
        raise LongitudinalError(
            f"regimen {plan.label!r} puts probability on {level!r} at time {time}, but no "
            f"unit{where} that remains on the policy through time {time} received "
            f"{level!r} there. The regression at that node would predict {level!r} with no "
            "row to fit it on, so the policy is not supported by this sample."
            + (
                ""
                if outer_fold is None
                else " "
                + _CROSS_FIT_NODE_REMEDY.format(alternative="choose a policy this sample supports")
            )
        )


def _require_regimen_followers(
    data: LongitudinalData,
    plan: Plan,
    time: int,
    at_risk: BoolArray,
    fitted_on: BoolArray,
    *,
    outer_fold: int | None,
) -> None:
    """Require a positive-weight follower in the sample or training complement."""
    positive = data.weights > 0
    if (fitted_on & positive).any():
        return
    at_risk = at_risk & positive
    where = (
        "while remaining in the study"
        if outer_fold is None
        else f"in outer training fold {outer_fold + 1}"
    )
    unit = (
        "unit of positive weight" if data.weights_name is not None or not positive.all() else "unit"
    )
    opening = (
        f"no {unit}'s observed treatment history through time {time} has positive "
        f"probability under regimen {plan.label!r} {where}, so no unit there can be "
        "regressed on or weighted. The policy is not supported by this sample."
        if plan.has_policy
        else f"no {unit} followed regimen {plan.label!r} through time {time} {where}, so "
        "no unit there can be regressed on or weighted. The regimen is not "
        "supported by this sample."
    )
    from .learned import LearnedRegimen

    if outer_fold is None:
        remedy = ""
    elif isinstance(plan.regimen, LearnedRegimen):
        # A learned regimen refuses the in-sample fit, so the general remedy would point at
        # a refusal (X165-F9).
        remedy = (
            " A learned regimen fits each node's regression on the training rows of every "
            "treatment prefix, so every branch needs followers in every training fold, and "
            "a learned regimen has no in-sample fit. This branch has no followers in that "
            "training fold, so the learned regimen is not supported by this sample: every "
            "branch has to be observed in every training fold. The fold count is not a "
            "remedy, because choosing it after this refusal picks the split by the data."
        )
    else:
        remedy = " " + _CROSS_FIT_NODE_REMEDY.format(alternative="choose a supported regimen")
    raise LongitudinalError(
        opening + remedy + _risk_set_hint(data, plan, time) + _rule_hint(plan, data, at_risk, time)
    )


def outcome_design(
    data: LongitudinalData,
    plan: Plan,
    time: int,
    arm: int | None = None,
    *,
    dose: FloatArray | None = None,
    component: int | None = None,
) -> FloatArray:
    """The outcome regression's design at node ``time`` of ``plan``.

    Without a policy node it is :meth:`~cleverly.longitudinal.LongitudinalData.covariate_history`
    bit for bit, which ``tests/unit/test_sequential_design.py`` pins.  With one it adds a
    drop-first indicator block for the observed arm of every earlier **policy** node and,
    at a policy node, a block for the current arm.  A label or rule node adds no column: on
    the rows that remain on the plan its arm is a function of columns this design already
    holds, the argument of :meth:`~cleverly.longitudinal.LongitudinalData.history_design`.
    A policy node's arm is not.  It is drawn, so the regression must see it, and the node
    predicts each level by setting the current block.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The resolved plan.
    time : int
        The node, counted from one.
    arm : int or None
        The level code to set the current policy node's block to, for a prediction, or at a
        continuous policy node the branch whose assigned dose to set.  ``None`` uses the
        observed arm.
    dose : FloatArray or None
        At a continuous policy node, the ``(n,)`` dose to set the current block to, in
        place of a branch's: a tuned node's boundary or last moved dose.  ``None`` reads
        ``arm``.  At a mixed node it sets the dose component ``component`` of branch
        ``arm`` (default the first), and every other component keeps the value the branch
        assigns.
    component : int or None
        At a mixed node, the column of the dose component that ``dose`` sets.

    Returns
    -------
    FloatArray
        The design matrix, one row per unit.
    """
    if data.markov_order is not None:
        return _window_outcome_design(data, plan, time, arm, dose, component)
    history = data.covariate_history(time)
    if not plan.has_policy:
        return history
    blocks = [history]
    for node in outcome_block_nodes(data, plan, time):
        blocks.append(_policy_block(data, plan, node, time, arm, dose, component))
    return np.hstack(blocks)


def outcome_block_nodes(data: LongitudinalData, plan: Plan, time: int) -> tuple[int, ...]:
    """The nodes whose treatment block :func:`outcome_design` holds at node ``time``.

    Every policy node through ``time``. Under a Markov order only the nodes of the window, and
    its rule nodes too (:func:`_window_outcome_design`).

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The resolved plan.
    time : int
        The node, counted from one.

    Returns
    -------
    tuple of int
        The nodes in order, counted from one.
    """
    if data.markov_order is None:
        return tuple(node for node in range(1, time + 1) if plan.is_policy_node(node))
    return tuple(
        node
        for node in range(_outcome_arm_start(data, time), time + 1)
        if not data.is_held_node(node) and (plan.is_policy_node(node) or _is_rule_node(plan, node))
    )


def _window_outcome_design(
    data: LongitudinalData,
    plan: Plan,
    time: int,
    arm: int | None,
    dose: FloatArray | None = None,
    component: int | None = None,
) -> FloatArray:
    """The outcome regression's design at node ``time`` under a Markov order.

    It holds ``W`` and the covariates of the window nodes ``[t-k, t]``.  The arms start one
    node earlier, at :func:`_outcome_arm_start`, as the mechanism's arms
    ``A_{t-k-1}, ..., A_{t-1}`` do.  ``lmtp``'s ``LmtpVars$history`` starts its mechanism's
    arms there too, but its outcome history starts them at ``t-k``, so this window holds one
    more arm than ``lmtp``'s outcome regression at the same ``k``.  A policy
    node in ``[t-k-1, t]`` adds the block :func:`outcome_design` gives it.  A rule node there
    adds a drop-first block of its assigned arm, because its arm is a function of the full
    history, and the window's covariates do not determine it.  A static node adds no block,
    because its arm is one constant among the rows that remain on the plan.  The arms of
    nodes before ``t-k-1`` are dropped, as the restriction states.  On a held design the
    node-1 decision is the arm of every window node, so its block stays at every node.
    """
    blocks = [data.window_covariates(time)]
    for node in outcome_block_nodes(data, plan, time):
        if plan.is_policy_node(node):
            blocks.append(_policy_block(data, plan, node, time, arm, dose, component))
        else:
            codes = np.nan_to_num(plan.values[:, node - 1], nan=0.0)
            blocks.append(arm_indicators(codes, len(data.treatment_levels[node - 1])))
    return np.hstack(blocks)


def _outcome_arm_start(data: LongitudinalData, time: int) -> int:
    """The first node whose arm the windowed outcome design at ``time`` reads.

    It is :meth:`~cleverly.longitudinal.LongitudinalData.window_arm_start`, the first arm of
    :meth:`~cleverly.longitudinal.LongitudinalData.history_design` under the same order, so
    the outcome regression and the mechanisms read the arms of one window: ``max(1, t-k-1)``,
    or node 1 on a held design, whose decision is the arm of every node.
    """
    return data.window_arm_start(time)


def _is_rule_node(plan: Plan, node: int) -> bool:
    """Whether ``plan`` assigns node ``node`` by a rule of the history.

    A dynamic regimen's rule node is one.  So is a policy node whose density was one-hot on
    every reachable row, because it was resolved as the rule it equals.
    """
    if node in plan.point_mass_nodes:
        return True
    return isinstance(plan.regimen, DynamicRegimen) and plan.regimen.is_rule(node)


def _policy_block(
    data: LongitudinalData,
    plan: Plan,
    node: int,
    time: int,
    arm: int | None,
    dose: FloatArray | None = None,
    component: int | None = None,
) -> FloatArray:
    """The outcome design's block for policy node ``node`` at regression node ``time``.

    ``arm``, ``dose`` and ``component`` set the current node's block as
    :func:`outcome_design` documents.
    """
    current = node == time and (arm is not None or dose is not None)
    if data.node_kind(node) == "mixed":
        # Every component enters: each dose as itself and each categorical component as
        # its own indicators.  At the current node a prediction sets the components to
        # the values one branch of the joint policy assigns.
        targets = plan.carry_targets(node)
        values = None
        if current and targets is not None:
            values = np.array(targets[0 if arm is None else int(arm)], dtype=float)
            if dose is not None:
                # A tuned component's probe: the full assigned vector with that
                # component set to the boundary or to the last moved dose.
                assert component is not None
                values[:, component] = np.asarray(dose, dtype=float)
        return np.asarray(data.component_design(node, values), dtype=float)
    if data.is_continuous_node(node):
        # A dose enters as itself.  At the current node a prediction sets it to the dose
        # one branch of the policy assigns, d_e(A_t, H_t), per row.
        targets = plan.carry_targets(node)
        if current and dose is not None:
            value = np.asarray(dose, dtype=float)
        elif current and targets is not None:
            value = targets[int(arm)]  # type: ignore[arg-type]
        else:
            value = np.nan_to_num(plan.values[:, node - 1], nan=0.0)
        # With declared atoms the block adds the indicator of each atom, read from the
        # dose set here: the assigned dose in a counterfactual design.
        return np.asarray(data.dose_block(node, value), dtype=float)
    codes = np.full(data.n, float(arm)) if current else plan.values[:, node - 1]  # type: ignore[arg-type]
    return arm_indicators(codes, len(data.treatment_levels[node - 1]))


def _carried(policy: FloatArray, by_arm: FloatArray) -> FloatArray:
    r""":math:`\sum_j q_t(j \mid H_t)\, Q_t(j, H_t)`, the policy-weighted mean of a node.

    The one place a policy node's carried value is formed, from the initial per-arm
    predictions in an untargeted recursion and from the targeted ones after a fluctuation.
    """
    return np.asarray(np.sum(policy * by_arm, axis=1), dtype=float)


def _arm_designs(
    data: LongitudinalData, plan: Plan, time: int, design: Design, levels: range
) -> dict[str, FloatArray | PlanRows]:
    """A policy node's per-arm prediction designs, keyed ``arm_{code}``.

    At a categorical policy node of a full-history design, ``outcome_design(..., arm=code)``
    is ``design`` with its trailing block (the current node's indicators) set to ``code``,
    so each arm is a :class:`~cleverly.longitudinal.data.PlanRows` over the shared
    ``design`` that builds only the rows a prediction asks for: the node holds one design rather
    than ``1 + K`` (X137 part 4, audit finding X157-F6).  A mixed or continuous node, and a
    Markov window design, build each arm's design whole as before.
    """
    if data.markov_order is not None or data.node_kind(time) != "categorical":
        return {f"arm_{code}": outcome_design(data, plan, time, arm=code) for code in levels}
    # A policy plan's design is built whole (``outcome_design``), never as covariate rows.
    assert isinstance(design, np.ndarray)
    width = len(data.treatment_levels[time - 1])
    return {
        f"arm_{code}": PlanRows(design, arm_indicators(np.full(data.n, float(code)), width))
        for code in levels
    }


def _fit_node_regression(
    data: LongitudinalData,
    plan: Plan,
    carried: FloatArray,
    time: int,
    horizon: int,
    *,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    folds: Folds,
    cause: str | None = None,
    masks: RegimenMasks | None = None,
    fit_rows: BoolArray | None = None,
    outer_fold: int | None = None,
    n_jobs: int = 1,
    clip: tuple[float, float] | None = (0.0, 1.0),
    carry_plan: Plan | None = None,
    keep_model: bool = False,
    bound: NodeBound | None = None,
    both_arms: bool = False,
) -> _NodeRegression:
    """Fit one node's regression without constructing targeting-only arrays.

    ``carry_plan`` is one outer fold's plan at its own training tuner, on a cross-fitted
    tuned plan.  The regression is also predicted at that
    plan's doses, and :attr:`_NodeRegression.carry_marginal` is their policy-weighted
    mean, which the fold's earlier regression reads on its training rows.  A tuned node
    with the population target is also predicted at its boundary and last moved dose
    (:attr:`_NodeRegression.probes`), which the curve's derivative term reads.

    The outer cross-fitted recursion needs only this result: it stitches the held-out
    predictions and builds the clever covariate once in the parent during pooled targeting.
    Keeping that path here prevents each worker from constructing and profiling arrays that it
    immediately discards.

    ``clip`` bounds the predictions.  A targeted fit regresses ``[0, 1]``-valued targets and
    keeps the default.  The sequentially doubly robust recursion passes ``None``: its targets
    are transformed outcomes that can leave ``[0, 1]``, and ``lmtp`` predicts them unbounded.

    ``keep_model=True`` keeps the in-sample fitted model on the result.  It needs the single
    fold.

    ``bound`` is the node's declared outcome bound.  The node then regresses
    ``(target - lower) / (upper - lower)`` with ``pseudo_learner``, clips the prediction to
    ``[0, 1]`` and maps it back to ``lower + (upper - lower) * p``.  ``None`` is the shipped
    regression.

    ``both_arms=True`` also predicts the horizon of a deterministic categorical node at every
    arm (:attr:`_NodeRegression.arm_predictions`, by :func:`_single_arm_predictions`).  The
    node's own regression, ``initial`` and every other field are unchanged by it.  Every
    other node refuses it (:func:`_check_arm_node`), a policy node because its per-arm
    predictions are ``initial_by_arm``.
    """
    if masks is None:
        with phase("mask_construction"):
            masks = plan.masks(data)
    at_risk = masks.at_risk(time)
    trained_on = masks.following(time)
    fitted_on = trained_on if fit_rows is None else trained_on & fit_rows
    _require_regimen_followers(data, plan, time, at_risk, fitted_on, outer_fold=outer_fold)
    # ``plan`` holds every fold's policy, and this fold's rows are carried under its own.
    own = plan if carry_plan is None else carry_plan
    _check_policy_arm_support(data, own, time, at_risk, fitted_on, outer_fold=outer_fold)
    with phase("pseudo_outcome"):
        next_outcome = _pseudo_outcome(data, carried, time, cause)
    policy_node = plan.is_policy_node(time)
    # Without a policy block the design is the covariate history alone, built for the rows a
    # cross-fit asks for rather than held at full size beside the learner's training copy.
    design: Design = (
        CovariateHistoryRows(data, time)
        if data.markov_order is None and not plan.has_policy
        else outcome_design(data, plan, time)
    )
    if both_arms:
        # Before the node's own fit, so a refused request costs no regression.
        _check_arm_node(data, plan, time, horizon)
    levels = range(plan.policy_at(time).shape[1] if policy_node else 0)
    continuous_node = policy_node and data.node_kind(time) != "categorical"
    predict_designs: dict[str, Design] = (
        dict(_arm_designs(data, plan, time, design, levels)) if policy_node else {"history": design}
    )
    if continuous_node:
        # A dose has no level to select the observed-arm prediction from, so it is
        # predicted at the observed dose; the branches are predicted at their own doses.
        predict_designs["history"] = design
    slots = _probe_slots(plan, time)
    for index, (tuning, branch, _) in enumerate(slots):
        column = tuned_column(data, tuning)
        for side, dose in enumerate((tuning.boundary, tuning.edge)):
            predict_designs[f"probe_{2 * index + side}"] = outcome_design(
                data, plan, time, arm=branch, dose=dose, component=column
            )
    atom_columns = _atom_probe_columns(slots)
    for (index, move), pair in atom_columns.items():
        tuning, branch, _ = slots[index]
        column = tuned_column(data, tuning)
        for key, value in zip(pair, tuning.moves[move][::-1], strict=True):
            predict_designs[f"probe_{key}"] = outcome_design(
                data, plan, time, arm=branch, dose=np.full(data.n, value), component=column
            )
    carry = carry_plan if carry_plan is not None and policy_node else None
    if carry is not None:
        carry_levels = range(carry.policy_at(time).shape[1])
        for code in carry_levels:
            predict_designs[f"carry_{code}"] = outcome_design(data, carry, time, arm=code)
    learner = outcome_learner if time == horizon and bound is None else pseudo_learner
    task = (
        "classification"
        if time == horizon and data.family == "binomial" and bound is None
        else "regression"
    )
    fitted_target = next_outcome if bound is None else bound.scale(next_outcome)
    constant = constant_target(fitted_target, fitted_on & (data.weights > 0.0))
    models: list[Any] | None = [] if keep_model else None
    keyed = kept_as(
        nuisance="outcome" if time == horizon else "pseudo_outcome",
        role="outcome_learner" if learner is outcome_learner else "pseudo_learner",
        node=time,
        horizon=horizon,
        regimen=plan.label,
        cause=cause,
    )
    if constant is not None:
        # Every positive-weight fitted row holds 0, as at a visit with no event,
        # or every such row holds 1.  The maximum-likelihood regression is
        # that value, so the node fits no learner, and the node's score is zero there.  The
        # constant is kept under each fold label in the learner's place.
        with keyed:
            file_constant(ConstantFit(constant), folds)
        predictions = {name: np.full(data.n, constant) for name in predict_designs}
        diagnostics: list[SuperLearnerDiagnostics] = []
    else:
        log = width_log()
        if log is not None and folds.is_single and fit_rows is None:
            log.outcome_node(
                plan,
                cause,
                horizon,
                time,
                learner=learner,
                columns=design.shape[1],
                rows=fitted_on,
                target=next_outcome,
            )
        regression = "outcome" if time == horizon else "pseudo-outcome"
        with (
            _naming_fit(f"the {regression} regression of regimen {plan.label!r} at node {time}"),
            phase("outcome_learner_fit"),
            keyed,
        ):
            predictions, diagnostics = cross_fit_predictions(
                learner,
                design,
                fitted_target,
                data.weights,
                folds,
                task=task,  # type: ignore[arg-type]
                predict_designs=predict_designs,
                fit_mask=fitted_on,
                groups=data.cluster,
                units=np.arange(data.n, dtype=np.int64),
                clip=clip,
                n_jobs=n_jobs,
                # A training fold whose rows hold one class predicts that class.
                constant_folds=[] if task == "classification" else None,
                models=models,
            )
    if bound is not None:
        predictions = {name: bound.unscale(values) for name, values in predictions.items()}
    model = models[0] if models else None
    if not policy_node:
        arm_predictions = (
            _single_arm_predictions(
                data,
                plan,
                carried,
                time,
                horizon,
                outcome_learner=outcome_learner,
                pseudo_learner=pseudo_learner,
                folds=folds,
                cause=cause,
                fit_rows=fit_rows,
                outer_fold=outer_fold,
                n_jobs=n_jobs,
                clip=clip,
                bound=bound,
            )
            if both_arms
            else None
        )
        return _NodeRegression(
            time=time,
            at_risk=at_risk,
            trained_on=trained_on,
            fitted_on=fitted_on,
            pseudo_outcome=next_outcome,
            initial=np.where(at_risk, predictions["history"], _FILLER),
            learner_diagnostics=tuple(diagnostics),
            model=model,
            arm_predictions=arm_predictions,
        )
    # One pooled fit, predicted at every level.  The observed-arm prediction is *selected*
    # from the per-arm predictions rather than predicted again, so the offset of the
    # fluctuation and the arm it moves are the same array bit for bit.
    by_arm = np.column_stack(
        [np.where(at_risk, predictions[f"arm_{code}"], _FILLER) for code in levels]
    )
    observed = (
        np.where(at_risk, predictions["history"], _FILLER)
        if continuous_node
        else by_arm[np.arange(data.n), plan.arm(time).astype(np.int64)]
    )
    probes = (
        None
        if not slots
        else np.column_stack(
            [
                np.where(at_risk, predictions[f"probe_{index}"], _FILLER)
                for index in range(2 * len(slots) + 2 * len(atom_columns))
            ]
        )
    )
    carry_marginal = None
    if carry is not None:
        carried_by_arm = np.column_stack(
            [np.where(at_risk, predictions[f"carry_{code}"], _FILLER) for code in carry_levels]
        )
        carry_marginal = np.where(at_risk, _carried(carry.policy_at(time), carried_by_arm), _FILLER)
    return _NodeRegression(
        time=time,
        at_risk=at_risk,
        trained_on=trained_on,
        fitted_on=fitted_on,
        pseudo_outcome=next_outcome,
        initial=observed,
        learner_diagnostics=tuple(diagnostics),
        initial_by_arm=by_arm,
        initial_marginal=np.where(at_risk, _carried(plan.policy_at(time), by_arm), _FILLER),
        probes=probes,
        carry_marginal=carry_marginal,
        model=model,
    )


def _check_arm_node(data: LongitudinalData, plan: Plan, time: int, horizon: int) -> None:
    """Refuse a request for every arm's prediction at a node that has no such regression.

    Only the horizon of a deterministic categorical node qualifies.  Below the horizon the
    later node's regression is fitted under this node's assignment, and its outcome design
    holds no block for this node's arm (:func:`outcome_design`).  A regression of that
    prediction among the rows that took arm ``a`` is then not the node's regression at
    ``a``: under the observed arm it pools both arms of this node, and under a static or
    rule arm it reads a filled value on the other arm's rows.  Each arm needs its own
    later-node branch, which this recursion does not build.

    Raises
    ------
    ValueError
        At a node outside ``1..horizon``, below the horizon, at a policy, modified treatment
        policy or tilt node, or at a node that is not categorical.
    """
    where = f"node {time} of regimen {plan.label!r}"
    if not 1 <= time <= horizon:
        raise ValueError(f"{where} is outside the recursion's nodes 1..{horizon}")
    if plan.is_policy_node(time) or plan.is_mtp_node(time):
        raise ValueError(f"{where} draws its arm, so its per-arm predictions are initial_by_arm")
    if plan.is_tilt_node(time) or data.node_kind(time) != "categorical":
        raise ValueError(
            f"{where} is not a deterministic categorical node, so it has no per-arm "
            "regression to predict"
        )
    if time < horizon:
        raise ValueError(
            f"{where} is below the horizon {horizon}. The later node's regression would not "
            "condition on this node's arm, so a per-arm prediction here needs each arm's own "
            "later-node branch, which this recursion does not build"
        )


def _single_arm_predictions(
    data: LongitudinalData,
    plan: Plan,
    carried: FloatArray,
    time: int,
    horizon: int,
    *,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    folds: Folds,
    cause: str | None,
    fit_rows: BoolArray | None,
    outer_fold: int | None,
    n_jobs: int,
    clip: tuple[float, float] | None,
    bound: NodeBound | None,
) -> FloatArray:
    """``(n, K_t)`` the horizon's prediction at every arm, one regression per arm.

    Column ``a`` is the ``initial`` of the single-arm call: :func:`_fit_node_regression` on
    ``plan`` with node ``time`` assigned arm ``a`` on every row, the same ``carried`` and
    the same fit rows.  The outcome design carries no arm at a deterministic node, so the
    arm enters only through the rows each regression is fitted on: those that follow
    ``plan`` before ``time`` and took ``a`` at ``time``.  Arm ``a`` is then a stratified
    fit, as a static arm is, and a row whose plan assigns ``a`` reads the regression a
    plan assigning ``a`` everywhere fits.  Only the horizon is admitted
    (:func:`_check_arm_node`), where ``carried`` is the seed on every row.

    Raises
    ------
    ValueError
        Where :func:`_check_arm_node` refuses.
    """
    _check_arm_node(data, plan, time, horizon)
    columns = []
    for code in range(len(data.treatment_levels[time - 1])):
        values = np.array(plan.values, dtype=float, copy=True)
        values[:, time - 1] = float(code)
        single = plan.with_assignment(values)
        with kept_as(arm=float(code)):
            node = _fit_node_regression(
                data,
                single,
                carried,
                time,
                horizon,
                outcome_learner=outcome_learner,
                pseudo_learner=pseudo_learner,
                folds=folds,
                cause=cause,
                masks=single.masks(data),
                fit_rows=fit_rows,
                outer_fold=outer_fold,
                n_jobs=n_jobs,
                clip=clip,
                bound=bound,
            )
        columns.append(node.initial)
    return np.column_stack(columns)


def tuned_column(data: LongitudinalData, tuning: Any) -> int | None:
    """The column of a tuned dose component among its node's components, or ``None``.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    tuning : NodeTuning
        The tuned node.

    Returns
    -------
    int or None
        ``None`` at a node of one dose.
    """
    if tuning.component is None:
        return None
    names = [component.name for component in data.node_components(tuning.time)]
    return names.index(tuning.component)


def tuned_dose(data: LongitudinalData, tuning: Any) -> FloatArray:
    """``(n,)`` the natural value of a tuned dose: the node's dose, or the component's.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    tuning : NodeTuning
        The tuned node.

    Returns
    -------
    ndarray
        The natural dose, zero where the node is missing.
    """
    column = tuned_column(data, tuning)
    if column is None:
        return np.nan_to_num(data.node_codes(tuning.time), nan=0.0)
    return np.nan_to_num(data.node_values(tuning.time)[:, column], nan=0.0)


def _atom_probe_columns(
    slots: Sequence[tuple[Any, int, float]],
) -> dict[tuple[int, int], tuple[int, int]]:
    """The probe columns of each slot's moved atoms: at the image, then at the atom.

    They follow the two columns of every slot, in slot order and then in the order of the
    slot's :attr:`~cleverly.longitudinal.regimen.NodeTuning.moves` (X75 part (a)).
    """
    out: dict[tuple[int, int], tuple[int, int]] = {}
    column = 2 * len(slots)
    for index, (tuning, _, _) in enumerate(slots):
        for move in range(len(tuning.moves)):
            out[index, move] = (column, column + 1)
            column += 2
    return out


def _probe_slots(plan: Plan, time: int) -> tuple[tuple[Any, int, float], ...]:
    """``(tuning, branch, probability)`` of each population-target tuning slot of a node.

    A node regression's probes hold two columns per slot, in this order: the prediction at
    the branch's assigned values with the tuned dose at its boundary, and at its last moved
    dose.
    """
    return tuple(
        (tuning, branch, probability)
        for tuning in plan.tuning
        if tuning.time == time and tuning.influence is not None
        for branch, probability in tuning.slots
    )


def prepare_node(
    data: LongitudinalData,
    plan: Plan,
    cumulative: FloatArray,
    carried: FloatArray,
    time: int,
    horizon: int,
    *,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    folds: Folds,
    cause: str | None = None,
    masks: RegimenMasks | None = None,
    numerator: FloatArray | None = None,
    n_jobs: int = 1,
    bound: NodeBound | None = None,
) -> NodeInputs:
    """One node's masks, pseudo-outcome, regression and clever covariate.

    Everything the recursion does at a node *except* the fluctuation, which is split out
    because a working model over regimens pools that step across the declared plans and
    so has to hold every plan's regression at a node before any of them is updated.
    :func:`fit_regimen` calls this and fluctuates immediately, which is the recursion it
    always was.

    ``masks`` is this plan's prefix scans, built **once per regimen** by the caller.
    Rebuilding them here would be :math:`O(T^2 n)` over the pass, and on a survival fit
    that again per horizon; they are the same arrays either way, which is what
    ``tests/unit/test_longitudinal_masks.py`` checks and what makes the default -- build
    them for this one node -- a convenience rather than a second code path.

    This is the single-fold node.  A cross-fitted fit runs
    :func:`untargeted_fold_recursions` instead, whose fold regressions narrow the rows
    each regression is fitted on and build no clever covariate.

    ``numerator`` is the plan's :meth:`~cleverly.longitudinal.regimen.Plan.cumulative_numerator`,
    built once per regimen by the caller, as ``masks`` is.  On a plan with a policy node it
    enters both the loss weight and the curve multiplier.  ``None`` builds it here.

    ``bound`` is the node's declared outcome bound, as :func:`_fit_node_regression` reads it.
    """
    if numerator is None:
        numerator = plan.cumulative_numerator(data)
    regression = _fit_node_regression(
        data,
        plan,
        carried,
        time,
        horizon,
        outcome_learner=outcome_learner,
        pseudo_learner=pseudo_learner,
        folds=folds,
        cause=cause,
        masks=masks,
        n_jobs=n_jobs,
        bound=bound,
    )
    with phase("clever_covariate"):
        counterfactual, clever = _clever_covariate(
            regression.at_risk,
            regression.trained_on,
            cumulative,
            time,
            numerator=None if numerator is None else numerator[:, time - 1],
        )
    return NodeInputs(
        time=regression.time,
        at_risk=regression.at_risk,
        trained_on=regression.trained_on,
        fitted_on=regression.fitted_on,
        pseudo_outcome=regression.pseudo_outcome,
        initial=regression.initial,
        counterfactual=counterfactual,
        clever=clever,
        learner_diagnostics=regression.learner_diagnostics,
        initial_by_arm=regression.initial_by_arm,
        initial_marginal=regression.initial_marginal,
        policy=plan.policy_at(time) if plan.is_policy_node(time) else None,
        probes=regression.probes,
    )


def _clever_covariate(
    at_risk: BoolArray,
    trained_on: BoolArray,
    cumulative: FloatArray,
    time: int,
    numerator: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Node ``time``'s inverse-probability loss weight and its follower-masked copy.

    One expression for the single-fold node and the pooled cross-fitted one, so the two
    cannot divide by different things.  Only a cross-fitted fit's *caller* differs: it
    hands in the out-of-fold cumulative prefixes.

    Parameters
    ----------
    at_risk : BoolArray
        Rows whose history at the node is observed and regimen-consistent.
    trained_on : BoolArray
        Rows that followed the regimen through the node.
    cumulative : FloatArray
        ``(n, T)`` bounded cumulative mechanism probabilities.
    time : int
        One-based node index.
    numerator : FloatArray or None
        The plan's cumulative intervention density at the observed arms through ``time``,
        on a plan with a policy node.  ``None`` keeps the numerator one, which is the
        expression a deterministic plan has always had.

    Returns
    -------
    tuple of FloatArray
        ``counterfactual``, which is ``numerator / cumulative[:, time - 1]`` on ``at_risk``
        and zero elsewhere, and ``clever``, which is that weight on ``trained_on`` and zero
        elsewhere.  Only the denominator is bounded.
    """
    if numerator is None:
        sources: tuple[Any, ...] = (at_risk, trained_on, cumulative)
        extra: tuple[Any, ...] = (time, None)
    else:
        base = numerator if numerator.base is None else numerator.base
        sources = (at_risk, trained_on, cumulative, base)
        # The view's own data pointer, shape and strides: two columns of one numerator, or
        # two views of one buffer, never share a key.
        extra = (
            time,
            numerator.__array_interface__["data"][0],
            numerator.shape,
            numerator.strides,
        )
    # Two entries on the same key, so a record that keeps ``clever`` shares it although
    # nothing keeps ``counterfactual``.
    counterfactual = cached(
        "counterfactual",
        sources,
        extra,
        lambda: _counterfactual_weight(at_risk, cumulative, time, numerator),
    )
    clever = cached("clever", sources, extra, lambda: np.where(trained_on, counterfactual, 0.0))
    return counterfactual, clever


def _counterfactual_weight(
    at_risk: BoolArray, cumulative: FloatArray, time: int, numerator: FloatArray | None
) -> FloatArray:
    """The weight of :func:`_clever_covariate` on ``at_risk``, computed."""
    denominator = np.where(at_risk, cumulative[:, time - 1], 1.0)
    if numerator is None:
        return np.where(at_risk, 1.0 / denominator, 0.0)
    return np.where(at_risk, numerator / denominator, 0.0)


def node_floor(
    alpha: float | str,
    node: NodeInputs,
    weights: FloatArray,
    drawn: FloatArray | None,
    *,
    rows: BoolArray | None = None,
    bound: NodeBound | None = None,
    levels: Sequence[BoolArray] = (),
) -> OutcomeFloor:
    """The outcome floor of one node's fluctuation, from the followers' own outcomes.

    The group is the set of rows that carries the node's reported mean: the followers, and
    under a policy the followers weighted by their cumulative policy probability.  No
    inverse probability enters (:func:`~cleverly.utils.bounds.resolve_outcome_floor`).

    Parameters
    ----------
    alpha : float or "auto"
        The ``alpha`` of the fit.
    node : NodeInputs
        The node.
    weights : ndarray
        ``(n,)`` the observation weights.
    drawn : ndarray or None
        ``(n, T)`` the probability with which the plan draws the observed path
        (:meth:`~cleverly.longitudinal.regimen.Plan.drawn_probability`).
    rows : ndarray of bool, optional
        A subset of the followers that is solved alone, such as an outer fold.
    bound : NodeBound, optional
        The node's declared outcome bound, whose scale the floor is then on.
    levels : sequence of ndarray of bool, optional
        The levels of a discrete modifier, each of which has a reported mean.

    Returns
    -------
    OutcomeFloor
        The interval of the solve.
    """
    scored = np.asarray(node.fitted_on, dtype=bool)
    if rows is not None:
        scored = scored & rows
    index = np.flatnonzero(scored)
    outcome, initial = node.pseudo_outcome[index], node.initial[index]
    if bound is not None:
        outcome, initial = bound.scale(outcome), bound.scale(initial)
    share = np.ones(index.size) if drawn is None else drawn[index, node.time - 1]
    return resolve_outcome_floor(
        alpha,
        outcome,
        initial,
        np.asarray(weights, dtype=float)[index],
        groups=[share, *(share * level[index] for level in levels)],
    )


def _fluctuate_node(
    pseudo_outcome: FloatArray,
    initial: FloatArray,
    loss_weights: FloatArray,
    fitted_on: BoolArray,
    *,
    obs_weights: FloatArray,
    label: str,
    time: int,
    floor: OutcomeFloor,
    max_iter: int,
    tol: float,
    arms: FloatArray | None = None,
    probes: FloatArray | None = None,
    stopping: str = "relative",
    stop: StopContext | None = None,
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
    bound: NodeBound | None = None,
) -> Fluctuation:
    """Solve one node's intercept fluctuation with the clever covariate in the loss weight.

    Canonical longitudinal TMLE uses an intercept fluctuation with the cumulative inverse
    probability in the *loss weight* (``ltmle::UpdateQ``), not as the logistic submodel's
    covariate.  Both choices solve :math:`\\sum H (Y - Q^*) = 0`.  They do not produce the
    same finite-sample substitution estimator when ``epsilon`` is nonzero, which is why the
    distinction is explicit here.

    Parameters
    ----------
    pseudo_outcome : FloatArray
        The node's outcome on the ``[0, 1]`` scale.
    initial : FloatArray
        The node's initial predictions, used as the offset.
    loss_weights : FloatArray
        Observation weight times the node's inverse-probability weight.
    fitted_on : BoolArray
        Rows the score is summed over.
    obs_weights : FloatArray
        Observation weights of this fit. The endpoint and initial prediction must agree
        on every fitted row with positive observation weight.
    label : str
        Regimen label, used to name the coefficient.
    time : int
        One-based node index, used to name the coefficient.
    floor : OutcomeFloor
        The interval of the logistic submodel (:func:`node_floor`).  At a node with a declared
        bound it is on the scale of the bound.
    max_iter : int
        Largest number of Newton iterations.
    tol : float
        Relative-score convergence tolerance.
    arms : FloatArray or None
        ``(n, K_t)`` per-arm initial predictions at a policy node.  Each column is moved by
        the same coefficient as ``initial`` and is filed under :func:`_policy_arm`.  The
        score reads ``initial`` alone, so the columns change no coefficient.
    probes : FloatArray or None
        ``(n, 2S)`` predictions of a tuned node at the boundary and last moved dose of each
        of its ``S`` tuning slots, moved by the same coefficient and filed under
        :func:`_probe_arms`.
    stopping : {"relative", "scaled_var", "sample_size"}
        The rule that decides the node's score equation is solved.  ``"relative"`` runs the
        shipped solve untouched.  A declared rule runs :func:`_fluctuate_node_ruled`.
    stop : StopContext, optional
        The units of the rows the node receives and the outcome range, which a declared rule
        computes its threshold from.  A declared rule without one raises ``ValueError``.
    step_bound : float, optional
        The longest step of one iteration.  ``None`` runs the shipped solve untouched.  A bound
        runs :func:`_fluctuate_node_ruled`, whose solver takes the constrained step along
        ``sign(s)``: the node has one coefficient.
    step_search : bool
        Under a bound, whether the step minimises the quasi-loss over ``[0, step_bound]``.
    iterate : {"last", "best"}
        Which iterate of the node's walk is reported.  ``"last"`` runs the shipped solve
        untouched.  ``"best"`` runs :func:`_fluctuate_node_ruled`, whose solver reports the
        iterate of smallest raw score norm.
    bound : NodeBound, optional
        The node's declared outcome bound.  ``None`` runs the shipped solve untouched.  A bound
        runs :func:`_fluctuate_node_bounded`.

    Returns
    -------
    Fluctuation
        The solved fluctuation.  Its targeted predictions are filed under the regimen key.
    """
    if bound is not None:
        return _fluctuate_node_bounded(
            pseudo_outcome,
            initial,
            loss_weights,
            fitted_on,
            obs_weights=obs_weights,
            bound=bound,
            label=label,
            time=time,
            floor=floor,
            max_iter=max_iter,
            tol=tol,
            arms=arms,
            probes=probes,
            stopping=stopping,
            stop=stop,
            step_bound=step_bound,
            step_search=step_search,
            iterate=iterate,
        )
    if stopping != "relative" or step_bound is not None or iterate == "best":
        return _fluctuate_node_ruled(
            pseudo_outcome,
            initial,
            loss_weights,
            fitted_on,
            obs_weights=obs_weights,
            label=label,
            time=time,
            floor=floor,
            max_iter=max_iter,
            tol=tol,
            arms=arms,
            probes=probes,
            stopping=stopping,
            stop=stop,
            step_bound=step_bound,
            step_search=step_search,
            iterate=iterate,
        )
    intercept = np.ones((len(pseudo_outcome), 1))
    initial_arms = {_REGIMEN_ARM: initial}
    submodel_arms = {_REGIMEN_ARM: intercept}
    if arms is not None:
        for code in range(arms.shape[1]):
            initial_arms[_policy_arm(code)] = arms[:, code]
            submodel_arms[_policy_arm(code)] = intercept
    if probes is not None:
        for key, column in zip(_probe_arms(probes.shape[1]), probes.T, strict=True):
            initial_arms[key] = column
            submodel_arms[key] = intercept
    rows = fitted_on & (obs_weights > 0.0)
    constant = constant_target(pseudo_outcome, rows)
    if constant is not None and np.all(np.asarray(initial)[rows] == constant):
        # The regression already equals its one target value on every row the score reads,
        # so the score is zero at epsilon = 0.  The logistic solver would first shrink a
        # prediction of 0 or 1 into the bounds and then chase it, so it is not called.
        names = (f"epsilon[{label}, t={time}]",)
        zero = np.zeros(1)
        return Fluctuation(
            epsilon=zero,
            targeted=InitialFit(initial, initial_arms),
            score=zero,
            converged=True,
            n_iter=0,
            trace=(0.0,),
            method="iterative",
            names=names,
            score_initial=zero,
        )
    return solve_fluctuation(
        pseudo_outcome,
        InitialFit(initial, initial_arms),
        Submodel(
            intercept,
            submodel_arms,
            (f"epsilon[{label}, t={time}]",),
            "sequential",
        ),
        loss_weights,
        fitted_on,
        floor=floor,
        max_iter=max_iter,
        tol=tol,
    )


def _root_exists(mean: float) -> bool:
    """Whether the bounded score equation has a root: the weighted mean lies in ``(0, 1)``.

    The quasi-likelihood along ``logit(Q) + epsilon H`` has a maximiser only then.  At a mean
    of 0 or 1, or outside, the score keeps one sign for every ``epsilon``.
    """
    return 0.0 < mean < 1.0


def _fluctuate_node_bounded(
    pseudo_outcome: FloatArray,
    initial: FloatArray,
    loss_weights: FloatArray,
    fitted_on: BoolArray,
    *,
    obs_weights: FloatArray,
    bound: NodeBound,
    label: str,
    time: int,
    floor: OutcomeFloor,
    max_iter: int,
    tol: float,
    arms: FloatArray | None,
    probes: FloatArray | None,
    stopping: str,
    stop: StopContext | None,
    step_bound: float | None,
    step_search: bool,
    iterate: str,
) -> Fluctuation:
    r""":func:`_fluctuate_node` on a node with a declared outcome bound :math:`(l, u)`.

    The node is the logistic fluctuation of the rescaled outcome
    :math:`\tilde Y = (Y - l) / (u - l)` along :math:`\mathrm{logit}((Q - l)/(u - l)) +
    \epsilon H`, which is the bounded fluctuation of Gruber and van der Laan (2010).  The
    shipped solver runs on the rescaled outcome, offset and arms, so the stopping rule, the
    step bound, the best iterate and the constant-node shortcut act as they do on an unbounded
    node.  The targeted predictions map back to :math:`l + (u - l) \tilde Q^*`.  The score is
    reported in the units of the ``[0, 1]`` outcome scale, :math:`P_n H (Y - Q^*)`, which is
    :math:`(u - l)` times the score of the rescaled problem.

    The score equation has a root only when the weighted mean of :math:`\tilde Y` over the
    followers lies in :math:`(0, 1)`.  The check runs first.  When it fails, no Newton step
    runs: the fluctuation is the initial fit, unconverged, with
    ``failure="bound_excludes_data"``, and a :class:`~cleverly.exceptions.ConvergenceWarning`
    carries :data:`BOUND_EXCLUDES_DATA`.  A node whose regression already equals its one
    target value has a zero score, needs no root, and skips the check.

    Parameters
    ----------
    obs_weights : FloatArray
        Observation weights for the constant-target check.
    pseudo_outcome, initial, loss_weights, fitted_on, label, time, floor, max_iter, tol, arms
        As :func:`_fluctuate_node` reads them, on the ``[0, 1]`` outcome scale.
    bound : NodeBound
        The node's bound.
    probes, stopping, stop, step_bound, step_search, iterate
        As :func:`_fluctuate_node` reads them.

    Returns
    -------
    Fluctuation
        The solved fluctuation, or the unconverged initial fit when the bound excludes the data.
    """
    rescaled_outcome = bound.scale(pseudo_outcome)
    rescaled_initial = bound.scale(initial)
    rows = fitted_on & (obs_weights > 0.0)
    constant = constant_target(rescaled_outcome, rows)
    at_constant = constant is not None and bool(
        np.all(np.asarray(rescaled_initial)[rows] == constant)
    )
    weights = np.where(fitted_on, loss_weights, 0.0)
    total = float(weights.sum())
    mean = float(np.sum(weights * rescaled_outcome) / total) if total > 0.0 else 0.5
    if not at_constant and not _root_exists(mean):
        names = (f"epsilon[{label}, t={time}]",)
        initial_arms = {_REGIMEN_ARM: initial}
        if arms is not None:
            for code in range(arms.shape[1]):
                initial_arms[_policy_arm(code)] = arms[:, code]
        if probes is not None:
            for key, column in zip(_probe_arms(probes.shape[1]), probes.T, strict=True):
                initial_arms[key] = column
        intercept = np.ones((len(pseudo_outcome), 1))
        score = score_columns(pseudo_outcome, initial, intercept, loss_weights, fitted_on)
        scale = score_scale(intercept, loss_weights, fitted_on)
        text = BOUND_EXCLUDES_DATA.format(
            t=bound.time,
            arm=label,
            m=bound.outcome.unscale_level(float(bound.lower + bound.span * mean)),
            l=bound.reported[0],
            u=bound.reported[1],
        )
        _warn(text, ConvergenceWarning, stacklevel=2)
        return Fluctuation(
            epsilon=np.zeros(1),
            targeted=InitialFit(initial, initial_arms),
            score=score,
            converged=False,
            n_iter=0,
            trace=(relative_score(score, scale),),
            method="iterative",
            names=names,
            score_scale=scale,
            score_initial=score,
            failure="bound_excludes_data",
            stopping=stopping,
            best_iterate=0 if iterate == "best" else None,
        )
    rescaled_stop = (
        None if stop is None else StopContext(stop.units, stop.span * bound.span, stop.positive)
    )
    solved = _fluctuate_node(
        rescaled_outcome,
        rescaled_initial,
        loss_weights,
        fitted_on,
        obs_weights=obs_weights,
        label=label,
        time=time,
        floor=floor,
        max_iter=max_iter,
        tol=tol,
        arms=None if arms is None else bound.scale(arms),
        probes=None if probes is None else bound.scale(probes),
        stopping=stopping,
        stop=rescaled_stop,
        step_bound=step_bound,
        step_search=step_search,
        iterate=iterate,
    )
    return replace(
        solved,
        targeted=solved.targeted.map_arms(bound.unscale),
        score=solved.score * bound.span,
        score_initial=None if solved.score_initial is None else solved.score_initial * bound.span,
        score_scale=None if solved.score_scale is None else solved.score_scale * bound.span,
    )


def _fluctuate_node_ruled(
    pseudo_outcome: FloatArray,
    initial: FloatArray,
    loss_weights: FloatArray,
    fitted_on: BoolArray,
    *,
    obs_weights: FloatArray,
    label: str,
    time: int,
    floor: OutcomeFloor,
    max_iter: int,
    tol: float,
    arms: FloatArray | None,
    stopping: str,
    stop: StopContext | None,
    probes: FloatArray | None = None,
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
) -> Fluctuation:
    """:func:`_fluctuate_node` under a declared stopping rule, a step bound, a best iterate, or any.

    The node is the same intercept fluctuation with the same loss weight.  What changes is the
    outer test of :func:`~cleverly.fluctuation.iterative.solve_fluctuation`: the node stops when
    its largest score over its threshold is at most one.  The score column is the
    contribution of the node (declared difference D4 of the options plan, because the loss
    weight is not one), summed over the rows ``stop`` describes.  Those are all the rows the solver
    receives, and the rows that are not followers contribute zero, so the threshold is the
    standard error of the node's score ``P_n S``.

    A step bound takes the ``tmle3`` constrained step at the node.  The node has one coefficient,
    so the step direction is ``sign(s)`` and the step is ``t* sign(s)`` with ``t*`` in
    ``(0, step_bound]`` (:func:`~cleverly.fluctuation.iterative.solve_fluctuation`).  Under
    ``stopping="relative"`` a bounded node needs no context and tests ``tol`` on the relative
    score.

    A node whose regression already equals its one target value has a zero score at
    ``epsilon = 0``.  It is not solved, and it meets any rule, so it records ratio zero.

    Parameters
    ----------
    obs_weights : FloatArray
        Observation weights for the constant-target check.
    pseudo_outcome, initial, loss_weights, fitted_on, label, time, floor, max_iter, tol, arms
        As :func:`_fluctuate_node` reads them.
    stopping : {"relative", "scaled_var", "sample_size"}
        The rule.
    stop : StopContext, optional
        The units and the outcome range.  ``None`` raises ``ValueError`` under a declared rule.
    probes : FloatArray or None
        As :func:`_fluctuate_node` reads them.
    step_bound : float, optional
        The longest step of one iteration.
    step_search : bool
        Whether a bounded step searches its length.
    iterate : {"last", "best"}
        Which iterate of the node's walk is reported.  A node that needs no solve took no step
        and records ``best_iterate=0``.

    Returns
    -------
    Fluctuation
        The solved fluctuation, with :attr:`~cleverly.fluctuation.iterative.Fluctuation.stopping`,
        ``thresholds`` and ``rule_ratio`` filled.
    """
    declared = stopping != "relative"
    if declared and stop is None:
        raise ValueError(STOP_CONTEXT_MISSING)
    intercept = np.ones((len(pseudo_outcome), 1))
    initial_arms = {_REGIMEN_ARM: initial}
    submodel_arms = {_REGIMEN_ARM: intercept}
    if arms is not None:
        for code in range(arms.shape[1]):
            initial_arms[_policy_arm(code)] = arms[:, code]
            submodel_arms[_policy_arm(code)] = intercept
    if probes is not None:
        for key, column in zip(_probe_arms(probes.shape[1]), probes.T, strict=True):
            initial_arms[key] = column
            submodel_arms[key] = intercept
    rows = fitted_on & (obs_weights > 0.0)
    constant = constant_target(pseudo_outcome, rows)
    if constant is not None and np.all(np.asarray(initial)[rows] == constant):
        names = (f"epsilon[{label}, t={time}]",)
        zero = np.zeros(1)
        thresholds: FloatArray | None = None
        ratio: float | None = None
        if declared and stop is not None:
            thresholds, ratio = rule_ratio_at(
                zero, np.zeros((len(pseudo_outcome), 1)), stop, stopping
            )
        return Fluctuation(
            epsilon=zero,
            targeted=InitialFit(initial, initial_arms),
            score=zero,
            converged=True,
            n_iter=0,
            trace=(0.0,),
            method="iterative",
            names=names,
            score_initial=zero,
            stopping=stopping,
            thresholds=thresholds,
            rule_ratio=ratio,
            best_iterate=0 if iterate == "best" else None,
        )
    return solve_fluctuation(
        pseudo_outcome,
        InitialFit(initial, initial_arms),
        Submodel(
            intercept,
            submodel_arms,
            (f"epsilon[{label}, t={time}]",),
            "sequential",
        ),
        loss_weights,
        fitted_on,
        floor=floor,
        max_iter=max_iter,
        tol=tol,
        stopping=stopping,
        stop=stop,
        step_bound=step_bound,
        step_search=step_search,
        iterate=iterate,
    )


def node_stop_context(data: LongitudinalData, scaler: OutcomeScaler) -> StopContext:
    """The context of a declared stopping rule at every node of a per-regimen recursion.

    A node's solver receives all ``n`` rows of the panel, and the rows that are not followers
    contribute zero to the score. Only positive observation weights count for stopping,
    including positive weights of nonfollowers. The unit of a row is its cluster
    (:attr:`~cleverly.longitudinal.LongitudinalData.cluster`), else the row, and the span is the
    outcome range the ``[0, 1]`` scale was mapped from.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    scaler : OutcomeScaler
        The outcome transformation.

    Returns
    -------
    StopContext
        The units of the rows and the outcome range.
    """
    return StopContext(data.cluster, scaler.range, positive_rows(data.weights))


def _targeted_policy(
    fluctuation: Fluctuation, policy: FloatArray, at_risk: BoolArray
) -> tuple[FloatArray, FloatArray]:
    """The targeted per-arm predictions of a policy node and their policy-weighted mean.

    Parameters
    ----------
    fluctuation : Fluctuation
        The node's solve, with one :func:`_policy_arm` key per level.
    policy : FloatArray
        ``(n, K_t)`` policy density at the node.
    at_risk : BoolArray
        The rows the node predicts for.

    Returns
    -------
    tuple of FloatArray
        ``(n, K_t)`` targeted per-arm predictions, and the marginal, filled with ``0.5``
        off ``at_risk``.
    """
    by_arm = np.column_stack(
        [fluctuation.targeted.arms[_policy_arm(code)] for code in range(policy.shape[1])]
    )
    return by_arm, np.where(at_risk, _carried(policy, by_arm), _FILLER)


def _pseudo_outcome(
    data: LongitudinalData, carried: FloatArray, time: int, cause: str | None
) -> FloatArray:
    """What node ``time`` regresses: the carried prediction, composed with the event."""
    if data.is_survival:
        # The numerator is *this* cause's event and the survival factor is
        # **all-cause**: a unit that left through a competing cause contributes a zero
        # here and carries nothing forward, because it is not going to have this
        # cause's event either.  Writing ``1 - event_by(time, cause)`` instead -- the
        # cause's own survival -- is the mistake competing risks invite, and it is
        # wrong by exactly the mass that left through the other causes.  With one
        # cause the two calls return the same array and this is the line it was.
        failed = data.event_by(time, cause)
        return np.asarray(failed + (1.0 - data.event_by(time)) * carried)
    return carried


def scored_rows(data: LongitudinalData, fit: RegimenFit) -> BoolArray:
    """Rows contributing a nonzero final outcome score at this horizon."""
    h = fit.horizon
    rows = data.uncensored_through(h) & (data.weights > 0)
    if data.is_survival:
        rows &= data.event_free_through(h - 1)
    if fit._stacked_rows is not None:
        return rows & fit._stacked_rows
    if fit.hazard_clever is not None:
        return rows & (fit.hazard_clever[:, h - 1] != 0)
    step = next(step for step in fit.steps if step.time == h)
    return rows & step.trained_on & (step.clever != 0)


def _checks_levels(fit: RegimenFit) -> bool:
    return not (
        fit.at_risk_levels is not None
        or fit.simulation is not None
        or (not fit.steps and fit.hazard_clever is None)
    )


def _level_scale(data: LongitudinalData, fit: RegimenFit, support: BoolArray) -> float:
    """Use the same outcome units for every part a coefficient reads in one cell."""
    if not _checks_levels(fit):
        return 0.0
    h = fit.horizon
    outcome = data.event_by(h, fit.cause) if data.is_survival else data.outcome_at(h)
    rows = scored_rows(data, fit) & np.isfinite(outcome) & support
    return float(np.max(np.abs(outcome[rows]), initial=0.0))


def constant_levels(
    data: LongitudinalData,
    fit: RegimenFit,
    *,
    support: BoolArray | None = None,
    scale: float | None = None,
) -> tuple[tuple[int, object, float, int], ...]:
    """Visit, received level, outcome and unit count on each flat part of a varying node."""
    return tuple(
        (time, label, value, int(mask.sum()))
        for time, label, value, mask in _level_rows(data, fit, support, scale)
    )


def _level_rows(
    data: LongitudinalData,
    fit: RegimenFit,
    support: BoolArray | None = None,
    scale: float | None = None,
) -> tuple[tuple[int, object, float, BoolArray], ...]:
    """Keep the exact final score rows, including for levels received earlier."""
    from ..inference.influence import one_value

    if not _checks_levels(fit):
        return ()
    h = fit.horizon
    outcome = data.event_by(h, fit.cause) if data.is_survival else data.outcome_at(h)
    rows = scored_rows(data, fit) & np.isfinite(outcome)
    node_scale = float(np.max(np.abs(outcome[rows]), initial=0.0))
    if one_value(outcome[rows], node_scale):
        return ()
    if support is not None:
        rows &= support
    if scale is None:
        scale = node_scale if support is None else float(np.max(np.abs(outcome[rows]), initial=0.0))
    hits = []
    for time in range(1, h + 1):
        if data.is_held_node(time) or data.node_kind(time) != "categorical":
            continue
        codes = data.treatment[:, time - 1]
        for code in np.unique(codes[rows]):
            selected = rows & (codes == code)
            values = outcome[selected]
            if one_value(values, scale):
                label = data.treatment_levels[time - 1][int(code)]
                hits.append((time, label, float(values[0]), selected))
    return tuple(hits)


def constant_last_outcome(data: LongitudinalData, fit: RegimenFit) -> bool:
    """Check the observed outcome at this horizon, never a carried prediction.

    A parametric g-formula simulation uses a pooled model. Its steps are diagnostic.
    """
    if (
        data.is_survival
        or data.family == "binomial"
        or fit.simulation is not None
        or not fit.steps
        or fit.hazard_clever is not None
    ):
        return False
    from ..inference.influence import one_value, scored_outcome_scale

    # Rounding is judged against every observed outcome, not the scored ones alone.
    outcome = data.outcome_at(fit.horizon)
    scale = scored_outcome_scale(outcome, data.uncensored_through(fit.horizon), data.weights)
    return one_value(outcome[scored_rows(data, fit)], scale)


def constant_nodes(fit: RegimenFit) -> tuple[int, ...]:
    """The nodes of ``fit`` whose regression read only 0 or only 1 on positive-weight fitted rows.

    The target is the one the regression was fitted to: the untargeted recursion's on a
    cross-fitted fit, else the pseudo-outcome. The pooled check uses the stored observation
    weights across folds. A constant training complement alone does not flag a node.
    A parameter that reads a flagged node needs the boundary supplement or a status
    that withholds inference.

    Parameters
    ----------
    fit : RegimenFit
        One regimen's fit at one cause and horizon.

    Returns
    -------
    tuple of int
        The one-based nodes, in time order.  A hazard fit reports
        :attr:`RegimenFit.hazard_constant_nodes`.  On an inverse probability weighted fit,
        the nodes whose term read a constant (:attr:`RegimenFit.constant_terms`).
    """
    if fit.hazard_clever is not None:
        return fit.hazard_constant_nodes
    if fit.constant_terms is not None:
        return fit.constant_terms
    return tuple(time for time, _ in _constant_endpoints(fit))


def _constant_endpoints(fit: RegimenFit) -> tuple[tuple[int, float], ...]:
    """Iterated regression nodes and the endpoint needed to explain each one."""
    live = fit.obs_weights > 0.0
    endpoints = []
    for step in fit.steps:
        value = constant_target(
            step.pseudo_outcome if step.regression_target is None else step.regression_target,
            step.trained_on & live,
        )
        if value is not None:
            endpoints.append((step.time, value))
    return tuple(endpoints)


def boundary_cells(fit: RegimenFit) -> tuple[BoundaryCell, ...]:
    """The flagged cells of a targeted ``LTMLE`` fit, with their rows and coefficients' source.

    An iterated-mean fit flags each node whose regression target held one value on its fitted
    rows with positive observation weight (:func:`constant_nodes`), with those rows and what
    :func:`_iterated_mass` reads.  A hazard fit flags each cell of
    :attr:`RegimenFit.hazard_boundary`.

    A fit at 0 or 1 withholds its interval, so its cells carry no order and no mass and its
    diagnostic standard error keeps the binomial part of the supplement alone, on both
    algorithms.

    Parameters
    ----------
    fit : RegimenFit
        One regimen's fit at one cause and horizon, iterated-mean or hazard.

    Returns
    -------
    tuple of BoundaryCell
        The cells, in time order.
    """
    if fit.hazard_clever is not None:
        if fit.hazard_constant_nodes and not fit.hazard_boundary:
            # A hazard fit inside the supplement's reach that flags a node must carry its
            # cells, or the supplement drops the node's variance without a word.
            raise AssertionError(
                f"the hazard fit of {fit.regimen.label!r} at t={fit.horizon} flags the nodes "
                f"{fit.hazard_constant_nodes} but carries no boundary cell"
            )
        return fit.hazard_boundary
    inside = 0.0 < fit.psi_scaled < 1.0
    cells = []
    for step in fit.steps:
        target = step.pseudo_outcome if step.regression_target is None else step.regression_target
        rows = step.trained_on & (fit.obs_weights > 0.0)
        value = constant_target(target, rows)
        if value is not None:
            cell = BoundaryCell(step.time, rows, value)
            if inside:
                order, mass = _iterated_mass(fit, step)
                cell = cell._replace(order=order, mass=mass)
            cells.append(cell)
    return tuple(cells)


def _iterated_mass(fit: RegimenFit, step: SequentialStep) -> tuple[FloatArray | None, FloatArray]:
    r"""``(n,)`` the order and the mass of a flagged node of an iterated-mean fit.

    The recursion has no hazard for the earlier nodes, so the mass is the clever weight of the
    node before on the rows still at risk, :math:`w_i C_{t-1,i} 1\{i \text{ at risk at } t\}` with
    :math:`C_0 = 1`.  The order is the observation weight over the cumulative treatment chance at
    the plan's arm, before any bound, times the ratio numerator of the nodes before: a row that
    does not follow at ``t`` has the weight it would have had there.  It is ``None``, the row's own
    clever weight, at a node that draws its treatment, whose cell mixes the levels, and under
    ``ratio_trim=``, whose chance before the bound is trimmed on the followers alone.
    """
    weights = np.asarray(fit.obs_weights, dtype=float)
    column = step.time - 1
    if column == 0:
        carried = weights
    else:
        before = next(other for other in fit.steps if other.time == column)
        carried = weights * np.abs(before.clever)
    mass = np.where(step.at_risk, carried, 0.0)
    drawn = len(fit.policy) > column and fit.policy[column] is not None
    if drawn or fit.ratio_trim is not None:
        return None, mass
    top = weights
    if fit.cumulative_numerator is not None and column > 0:
        top = weights * fit.cumulative_numerator[:, column - 1]
    chance = np.asarray(fit.cumulative_unbounded[:, column], dtype=float)
    positive = top > 0.0
    order = np.zeros(weights.size)
    np.divide(top, chance, out=order, where=positive & (chance > 0.0))
    order[positive & (chance == 0.0)] = np.inf
    return order, mass


def boundary_coefficient(fit: RegimenFit, time: int) -> FloatArray:
    """``(n,)`` :math:`C_{t,i}`, the coefficient of node ``time``'s residual in the scaled curve.

    The observation weight times the clever covariate of the node: the step's ``clever`` on
    an iterated-mean fit, and the hazard fit's clever weight at the node, which bounds the
    absolute coefficient of every residual of the node's cell (the survival factor that
    multiplies it lies in ``[-1, 1]``).
    """
    weights = np.asarray(fit.obs_weights, dtype=float)
    if fit.hazard_clever is not None:
        return np.asarray(weights * fit.hazard_clever[:, time - 1], dtype=float)
    step = next(step for step in fit.steps if step.time == time)
    return np.asarray(weights * step.clever, dtype=float)


def boundary_loadings(
    levels: Sequence[tuple[str, RegimenFit]],
    *,
    weights: FloatArray,
    cluster: IntArray | None,
    alpha: float,
    scale: float = 1.0,
) -> NodeLoadings | None:
    r"""The boundary-node loadings of a fit's levels, or ``None`` when no level read a flagged node.

    For each flagged cell of each level fit (:func:`boundary_cells`), :math:`m` is the number of
    independent units, rows or clusters, that carry the regimen's weight in the cell.  The loading
    of unit :math:`u` is :math:`\ell = \kappa\,s \sum_{i \in R_t \cap u} k\,|C_{t,i}|`, with
    :math:`s^2 = p(1 - p)` at :math:`p = \min(\hat h(m), 1/2)` of
    :func:`~cleverly.inference.node_variance.hazard_bound`, :math:`k` the cell's dropped residuals
    (Minkowski over them) and :math:`C_{t,i}` the node coefficient (:func:`boundary_coefficient`),
    times ``scale``, the outcome range that carries the scaled curve onto the outcome's scale.
    :math:`\kappa \ge 1` is the smallest factor at which the normal interval of the cell alone
    reaches the error the cell can hide (:func:`~cleverly.inference.node_variance.cell_reach`),
    cut by the rows' weight at the plan, or by :math:`|C_{t,i}|` in a cell with a mass and no order,
    and, where a cluster has more than one row that carries
    weight in the cell, by the clusters' total weight too.

    The ``decision`` loadings are the binomial part alone: :math:`s^2 = \hat h(1 - \hat h)` over
    every unit with a positive-weight row in the cell, and :math:`\kappa = 1`.  A cell without a
    mass, or in which no row carries the regimen's weight, has these loadings and no other.

    Parameters
    ----------
    levels : sequence of tuple
        ``(name, fit)`` of every reported level, in report order.
    weights : ndarray
        ``(n,)`` the observation weights of the fit.
    cluster : ndarray or None
        ``(n,)`` cluster codes, or ``None`` for independent rows.
    alpha : float
        The two-sided level of the fit's intervals.
    scale : float, default=1.0
        The outcome range.

    Returns
    -------
    NodeLoadings or None
        The loadings of the levels with at least one flagged cell.
    """
    from ..inference.delta import normal_quantile
    from ..inference.node_variance import BoundaryNode, NodeLoadings, cell_reach, hazard_bound

    flagged = [(name, fit, boundary_cells(fit)) for name, fit in levels]
    flagged = [(name, fit, cells) for name, fit, cells in flagged if cells]
    if not flagged:
        return None
    w = np.asarray(weights, dtype=float)
    n = int(w.shape[0])
    if cluster is None:
        units = np.arange(n)
        n_units = n
    else:
        _, units = np.unique(np.asarray(cluster), return_inverse=True)
        n_units = int(units.max()) + 1
    times = tuple(sorted({cell.time for _, _, cells in flagged for cell in cells}))
    column = {time: position for position, time in enumerate(times)}
    loadings = np.zeros((n_units, len(flagged), len(times)))
    decision = np.zeros_like(loadings)
    critical = normal_quantile(1.0 - alpha / 2.0)
    # The weights sum to the rows, those of weight zero included.  The cuts read the order to nine
    # digits, so it is put on the scale the fit has without those rows.
    per_row = np.count_nonzero(w > 0.0) / n
    nodes: list[BoundaryNode] = []
    for position, (name, fit, cells) in enumerate(flagged):
        for cell in cells:
            rows = np.asarray(cell.rows, dtype=bool) & (w > 0.0)
            m = int(np.unique(units[rows]).size)
            if m == 0:
                continue
            bound = hazard_bound(m, alpha)
            coefficient = np.abs(boundary_coefficient(fit, cell.time)) * rows
            per_unit = np.bincount(units, weights=coefficient, minlength=n_units)
            node = column[cell.time]
            binomial = abs(scale) * cell.terms * np.sqrt(bound * (1.0 - bound)) * per_unit
            decision[:, position, node] += binomial
            carried = coefficient > 0.0
            if cell.mass is None or not carried.any():
                capped = min(bound, 0.5)
                loadings[:, position, node] += (
                    abs(scale) * cell.terms * np.sqrt(capped * (1.0 - capped)) * per_unit
                )
                nodes.append(BoundaryNode(name, cell.time, cell.value, m, bound))
                continue
            carriers = np.bincount(units[carried], minlength=n_units)
            m = int(np.count_nonzero(carriers))
            bound = hazard_bound(m, alpha)
            order = per_row * (coefficient if cell.order is None else cell.order)
            reach = cell_reach(units, order, cell.mass, coefficient, alpha=alpha, n=n)
            if carriers.max() > 1:
                every = np.arange(n_units)
                by_unit = cell_reach(
                    every, per_row * per_unit, per_unit, per_unit, alpha=alpha, n=n
                )
                reach = max(reach, by_unit)
            risk = min(bound, 0.5)
            # The largest coefficient is taken out: the square of a tiny one would be zero.
            largest = float(per_unit.max())
            shape = per_unit / largest
            own = cell.terms * np.sqrt(risk * (1.0 - risk)) * largest
            own = shape * max(own, reach * n / (critical * float(np.linalg.norm(shape))))
            loadings[:, position, node] += abs(scale) * own
            nodes.append(BoundaryNode(name, cell.time, cell.value, m, bound, abs(scale) * reach))
    return NodeLoadings(
        levels=tuple(name for name, _, _ in flagged),
        loadings=loadings,
        times=times,
        clustered=cluster is not None,
        n=n,
        nodes=tuple(nodes),
        decision=decision,
    )


def constant_target(target: FloatArray, fitted_on: BoolArray) -> float | None:
    """``0.0`` or ``1.0`` when ``target`` holds that one value on ``fitted_on``, else ``None``.

    Callers select the positive-weight fitted rows, except for the pooled working-model
    refusal, which checks all fitted rows. A node whose selected rows all hold 0, as
    at a visit with no event, or all hold 1, has that value as its maximum-likelihood
    regression and fits no learner. The nuisance report shows
    ``LONGITUDINAL_CONSTANT_TARGET`` in place of its row. A constant strictly inside
    ``(0, 1)``, such as an intercept-only prediction carried back from a later node,
    still goes through regression and targeting.
    """
    values = np.unique(np.asarray(target, dtype=float)[np.asarray(fitted_on, dtype=bool)])
    if values.size == 1 and values[0] in (0.0, 1.0):
        return float(values[0])
    return None


def omitted_curve(
    steps: Sequence[SequentialStep],
    unbounded: FloatArray,
    bounded: FloatArray,
    factor: FloatArray,
) -> FloatArray | None:
    r"""What the cumulative bound leaves out of an iterated-mean influence curve.

    :math:`\sum_t I_t\, e_t\, (1 / g_t - 1 / g_{b,t})` over the scored rows that the bound
    clips, with :math:`e_t` the node's residual.  On a policy node :attr:`SequentialStep.clever`
    holds the ratio's numerator, so the same sum serves it.

    Parameters
    ----------
    steps : sequence of SequentialStep
        The retained steps.
    unbounded : FloatArray
        ``(n, T)`` raw cumulative probabilities.
    bounded : FloatArray
        ``(n, T)`` the same after the bound, which the clever covariates divide by.
    factor : FloatArray
        ``(n,)`` what multiplies a residual term in the influence curve: the weights, and
        the fold factor on a fold-average plan.

    Returns
    -------
    FloatArray or None
        The ``(n,)`` curve, ``None`` when no scored row is clipped.  It is infinite on a row
        of nonzero factor whose raw probability is 0, whatever its residual.  A learner that
        never saw the arm in a cell of its training rows predicts 0 there, and the raw weight
        of a held-out row that took it does not exist.
    """
    total: FloatArray | None = None
    unknown = np.zeros(unbounded.shape[0], dtype=bool)
    for step in steps:
        column = step.time - 1
        # Two comparisons, so that the missing mechanism of a direct Riesz fit is not clipped.
        raw, limited = unbounded[:, column], bounded[:, column]
        clipped = np.asarray(step.trained_on, dtype=bool) & ((raw < limited) | (raw > limited))
        if not clipped.any():
            continue
        total = np.zeros(clipped.size) if total is None else total
        weight = factor * step.clever
        unknown |= clipped & (raw <= 0.0) & (weight != 0.0)
        rows = clipped & (raw > 0.0)
        term = weight[rows] * (step.pseudo_outcome - step.targeted)[rows]
        total[rows] += term * (limited[rows] / raw[rows] - 1.0)
    # Set once and last, because the terms of two visits could be infinite with opposite signs.
    return None if total is None else np.where(unknown, np.inf, total)


def _finish_regimen_fit(
    data: LongitudinalData,
    plan: Plan,
    steps: Sequence[SequentialStep],
    cumulative_unbounded: FloatArray,
    cumulative: FloatArray,
    *,
    horizon: int,
    cause: str | None,
    numerator: FloatArray | None = None,
) -> RegimenFit:
    """Assemble one regimen estimate and influence curve from its targeted steps."""
    retained = tuple(steps)
    if plan.fold_average:
        return _finish_fold_average(
            data,
            plan,
            retained,
            cumulative_unbounded,
            cumulative,
            horizon=horizon,
            cause=cause,
            numerator=numerator,
        )
    # Every unit is at risk at the first node, so this averages predictions rather than
    # fillers. ``np.average`` against mean-one weights is bit-for-bit the old unweighted
    # mean when the weights are constant.
    # ``value`` is the carried prediction: the targeted one, or at a policy node the
    # policy-weighted mean of the targeted per-arm predictions.  The residual below reads
    # ``targeted``, the prediction at the arm the row took.
    psi = float(np.average(retained[0].value, weights=data.weights))
    influence = retained[0].value - psi
    for step in retained:
        # The t-th term reads the target the t-th regression was fitted to: the later
        # targeted prediction, or that prediction composed with this node's event.
        influence = influence + step.clever * (step.pseudo_outcome - step.targeted)
    # The weighted EIF is (w / E[w]) D*(P_w). The weight multiplies the whole centred
    # curve, not only its residual terms.
    influence = data.weights * influence
    term, derivatives = tuning_term(data, plan, retained)
    if term is not None:
        influence = influence + term
    return RegimenFit(
        regimen=plan.regimen,
        psi_scaled=psi,
        influence_curve_scaled=influence,
        horizon=horizon,
        cause=cause,
        steps=retained,
        cumulative_unbounded=cumulative_unbounded,
        cumulative=cumulative,
        assignment=np.asarray(plan.values),
        obs_weights=np.asarray(data.weights, dtype=float),
        policy=plan.policy,
        cumulative_numerator=numerator,
        tuning_term=term,
        tuning_derivatives=derivatives,
        omitted_curve_scaled=omitted_curve(
            retained, cumulative_unbounded, cumulative, data.weights
        ),
    )


def tuning_term(
    data: LongitudinalData, plan: Plan, steps: Sequence[SequentialStep]
) -> tuple[FloatArray | None, tuple[FloatArray, ...]]:
    r"""The tuners' term of a population-target curve, and each node's derivative estimate.

    :math:`w_i \sum_t \partial_t\Phi_n' \mathrm{IF}_t(O_i)`, the chain-rule term of
    :math:`D_\Psi = D_\Phi(\theta_0) + \sum_t \partial_t\Phi(\theta_0)' \mathrm{IF}_t`.
    :math:`\partial_t\Phi_n` is :func:`~cleverly.interventions.tuning.cap_derivative` with
    :math:`W_{1:t-1}` the cumulative ratio of the node before (one at the first node)
    and :math:`m_t` the node's predictions at its boundary and last moved dose: the
    targeted ones on a targeted fit, and the fold regressions' on a sequentially doubly
    robust one.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The resolved plan.
    steps : sequence of SequentialStep
        The retained steps, in time order.

    Returns
    -------
    tuple
        The ``(n,)`` term, ``None`` without a population-target tuned node, and the
        ``(p,)`` derivative of each such node, in time order.
    """
    from ..interventions.tuning import atom_cap_derivative, cap_derivative

    tunings = [tuning for tuning in plan.tuning if tuning.influence is not None]
    if not tunings:
        return None, ()
    by_time = {step.time: step for step in steps}
    term = np.zeros(data.n)
    derivatives = []
    for tuning in tunings:
        step = by_time.get(tuning.time)
        if step is None:
            # The node lies past the horizon of this parameter, which then reads no map
            # there.
            continue
        assert step.probes is not None
        assert tuning.influence is not None
        influence = tuning.influence
        before = by_time.get(tuning.time - 1)
        prefix = np.ones(data.n) if before is None else np.asarray(before.clever, dtype=float)
        # The node's value is linear in its slots' terms: each tuned component of each
        # branch adds its own Leibniz term, weighted by the branch probability.
        derivative = np.zeros(np.shape(tuning.gradient)[1])
        slots = _probe_slots(plan, tuning.time)
        atom_columns = _atom_probe_columns(slots)
        dose = tuned_dose(data, tuning)
        for index, (slot, _, probability) in enumerate(slots):
            if slot is not tuning:
                continue
            derivative = derivative + probability * cap_derivative(
                weights=data.weights,
                prefix=prefix,
                dose=dose,
                edge=tuning.edge,
                high=step.probes[:, 2 * index],
                low=step.probes[:, 2 * index + 1],
                gradient=tuning.gradient,
                slope=tuning.slope,
                at_risk=step.at_risk,
                rule=tuning.fitted.tuner.bandwidth,
                atoms=tuning.atoms,
            )
            for move, (atom, image) in enumerate(tuning.moves):
                at_image, at_atom = atom_columns[index, move]
                derivative = derivative + probability * atom_cap_derivative(
                    weights=data.weights,
                    prefix=prefix,
                    dose=dose,
                    boundary=tuning.boundary,
                    atom=atom,
                    image=image,
                    moved=step.probes[:, at_image],
                    held=step.probes[:, at_atom],
                    gradient=tuning.gradient,
                    at_risk=step.at_risk,
                    rule=tuning.fitted.tuner.bandwidth,
                )
        derivatives.append(derivative)
        term = term + data.weights * (influence @ derivative)
    return term, tuple(derivatives)


def _finish_fold_average(
    data: LongitudinalData,
    plan: Plan,
    steps: tuple[SequentialStep, ...],
    cumulative_unbounded: FloatArray,
    cumulative: FloatArray,
    *,
    horizon: int,
    cause: str | None,
    numerator: FloatArray | None,
) -> RegimenFit:
    r"""The fold-average estimate and curve.

    Fold ``k``'s estimate :math:`\hat\psi_k` is the weighted mean of its held-out rows'
    targeted values.  The estimate is :math:`V^{-1} \sum_k \hat\psi_k`.  Row ``i`` in fold
    ``k`` carries :math:`n w_i (D_i - \hat\psi_k) / (V W_k)`, with :math:`W_k` the fold's
    weight mass, so the reported variance :math:`n^{-2} \sum_i IC_i^2` is
    :math:`V^{-2} \sum_k W_k^{-2} \sum_{i \in k} w_i^2 (D_i - \hat\psi_k)^2`, the variance
    of Hubbard, Kherad-Pajouh and van der Laan (2016), Theorem 1, with each fold's curve
    centred at its own estimate.
    """
    assert plan.folds is not None
    owner = np.asarray(plan.folds.assignment)
    n_folds = plan.folds.n_folds
    raw = np.array(steps[0].value, dtype=float, copy=True)
    for step in steps:
        raw = raw + step.clever * (step.pseudo_outcome - step.targeted)
    estimates = []
    influence = np.zeros(data.n)
    factor = np.zeros(data.n)
    for k in range(n_folds):
        rows = owner == k
        mass = float(np.sum(data.weights[rows]))
        factor = np.where(rows, data.n * data.weights / (n_folds * mass), factor)
        psi_k = float(np.average(steps[0].value[rows], weights=data.weights[rows]))
        estimates.append(psi_k)
        influence = np.where(
            rows,
            data.n * data.weights * (raw - psi_k) / (n_folds * mass),
            influence,
        )
    return RegimenFit(
        regimen=plan.regimen,
        psi_scaled=float(np.mean(estimates)),
        influence_curve_scaled=influence,
        horizon=horizon,
        cause=cause,
        steps=steps,
        cumulative_unbounded=cumulative_unbounded,
        cumulative=cumulative,
        assignment=np.asarray(plan.values),
        obs_weights=np.asarray(data.weights, dtype=float),
        policy=plan.policy,
        cumulative_numerator=numerator,
        fold_estimates=tuple(estimates),
        omitted_curve_scaled=omitted_curve(steps, cumulative_unbounded, cumulative, factor),
    )


def node_ratios(data: LongitudinalData, plan: Plan, mechanism: Mechanism) -> FloatArray | None:
    """``(n, T)`` raw per-node ratio of a plan with a modified treatment policy, else ``None``.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The resolved plan, with its policy numerators attached.
    mechanism : Mechanism
        The fitted mechanism.

    Returns
    -------
    FloatArray or None
        The node's intervention density over its unbounded treatment probability at the
        observed arm, zero where that probability is zero.
    """
    if not plan.has_mtp:
        return None
    density = plan.intervention_density(data)
    columns = []
    for time in range(1, data.n_times + 1):
        denominator = np.asarray(mechanism.treatment[time - 1][plan.label], dtype=float)
        safe = np.where(denominator > 0.0, denominator, 1.0)
        columns.append(np.where(denominator > 0.0, density[:, time - 1] / safe, 0.0))
    return np.column_stack(columns)


def fit_regimen(
    data: LongitudinalData,
    plan: Plan,
    mechanism: Mechanism,
    *,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    folds: Folds,
    scaler: OutcomeScaler,
    g_bounds: tuple[float, float],
    horizon: int | None = None,
    cause: str | None = None,
    alpha: float | str = "auto",
    max_iter: int = 20,
    tol: float = 1e-10,
    n_jobs: int = 1,
    stopping: str = "relative",
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
    node_bounds: Mapping[int, NodeBound] | None = None,
    stitched: StitchedInitial | None = None,
) -> RegimenFit:
    """Run the backward recursion for one regimen, targeting at every node.

    ``outcome_learner`` regresses the outcome itself at the last node and
    ``pseudo_learner`` the ``[0, 1]``-valued predictions at every earlier one.  They are
    separate arguments because the two regressions have different *types*: a binary
    outcome is a classification problem, and the pseudo-outcome that replaces it one node
    earlier never is, whatever the outcome's family.

    ``horizon`` says which node the parameter is indexed by.  On an end-of-study fit it
    is ``T`` and the recursion is the one Bang & Robins wrote down.  On a survival fit it
    is the horizon of a cumulative risk, the recursion starts there rather than at ``T``,
    and the pseudo-outcome carried back is composed with that node's event indicator:
    a unit that had the event contributes a one and a unit that did not contributes the
    later node's targeted prediction.  Seeding :math:`\\bar{Q}_{k+1} = 0` makes the two
    statements one, since at ``k`` the composition is exactly :math:`Y_k`.  On a repeated
    fit it is the horizon ``h`` of a mean :math:`E[Y_h^d]`.  The recursion starts at ``h``
    seeded with the observed :math:`Y_h`, which is the end-of-study recursion on the panel
    truncated after ``h``.

    ``cause`` names which absorbing state the parameter is the incidence *of*, on a fit
    that declared competing risks, and is ``None`` when there is one.  It changes the
    pseudo-outcome and nothing else: the masks, the mechanism and the clever covariate are
    all-cause, because a competing event is part of the history rather than a node anyone
    intervenes on.  So the causes share every nuisance fit and differ only in what is
    regressed, which is also why a curve per cause costs ``J`` backward passes and one
    mechanism rather than ``J`` of each.

    Observation weights reach every regression, the fluctuation's score and the plug-in,
    and multiply the returned curve row-wise -- the module docstring says what that is and
    what it is not.

    ``stopping`` is the rule that decides each node's score equation is solved.
    ``"relative"`` is the shipped test.  A declared rule gives every node the context of
    :func:`node_stop_context`, so each node's threshold is the standard error of its own score.

    ``step_bound`` bounds the step of each node's targeting iteration (``None`` takes the full
    Newton step), and ``step_search`` chooses whether a bounded step searches its length.  See
    :func:`_fluctuate_node_ruled`.

    ``iterate="best"`` reports, at each node, the iterate of smallest raw score norm instead of
    the last, and judges the node's ``converged`` there.

    ``node_bounds`` maps a one-based node to its declared outcome bound.  A named node runs the
    bounded regression and the bounded fluctuation (:func:`_fluctuate_node_bounded`); an unnamed
    node, and ``None``, run the shipped node bit for bit.

    ``stitched`` is an untargeted initial fit produced outside the recursion, the Deep LTMLE
    joint learner's (:func:`cleverly.longitudinal.joint.joint_fold_fits`).  The pooled
    per-node fluctuation of the cross-fitted path then targets it as it targets the stitched
    fold recursions, on one fold as on several, and no outcome learner is fitted here.  Under
    ``joint_initial="stack"`` it is the stacked combination of the network's and the shipped
    recursion's initials (:func:`cleverly.longitudinal.joint.stack_cell`), whose recursion
    :func:`~cleverly.longitudinal.joint.joint_fold_fits` fits before this call.  ``None`` runs
    the shipped recursion.
    """
    horizon = data.n_times if horizon is None else horizon
    if not 1 <= horizon <= data.n_times:
        raise LongitudinalError(f"horizon {horizon} is outside 1..{data.n_times}")
    if not folds.is_single or stitched is not None:
        return _fit_regimen_crossfit(
            data,
            plan,
            mechanism,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            folds=folds,
            scaler=scaler,
            g_bounds=g_bounds,
            horizon=horizon,
            cause=cause,
            alpha=alpha,
            max_iter=max_iter,
            tol=tol,
            n_jobs=n_jobs,
            stopping=stopping,
            step_bound=step_bound,
            step_search=step_search,
            iterate=iterate,
            node_bounds=node_bounds,
            stitched=stitched,
        )
    stop = None if stopping == "relative" else node_stop_context(data, scaler)
    cumulative_unbounded, cumulative = mechanism.cumulative_with_unbounded(data, plan, g_bounds)
    carried = seed_carried(data, scaler, horizon=horizon)
    # Once per regimen, not once per node: the masks are prefix scans of one conjunction,
    # and rebuilding them at every node is what made this pass quadratic in T.
    masks = plan.masks(data)
    numerator = plan.cumulative_numerator(data)
    bounds = {} if node_bounds is None else node_bounds

    steps: list[SequentialStep] = []
    for time in range(horizon, 0, -1):
        node = prepare_node(
            data,
            plan,
            cumulative,
            carried,
            time,
            horizon,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            folds=folds,
            cause=cause,
            masks=masks,
            numerator=numerator,
            n_jobs=n_jobs,
            bound=bounds.get(time),
        )
        with phase("fluctuation"):
            fluctuation = _fluctuate_node(
                node.pseudo_outcome,
                node.initial,
                data.weights * node.counterfactual,
                node.fitted_on,
                obs_weights=data.weights,
                label=plan.label,
                time=time,
                floor=node_floor(
                    alpha, node, data.weights, plan.drawn_probability(data), bound=bounds.get(time)
                ),
                max_iter=max_iter,
                tol=tol,
                arms=node.initial_by_arm,
                probes=node.probes,
                stopping=stopping,
                step_bound=step_bound,
                step_search=step_search,
                iterate=iterate,
                stop=stop,
                bound=bounds.get(time),
            )
        step = _targeted_step(node, fluctuation, regression_target=None)
        steps.append(step)
        carried = np.where(node.at_risk, step.value, _FILLER)

    steps.reverse()
    return _finish_regimen_fit(
        data,
        plan,
        steps,
        cumulative_unbounded,
        cumulative,
        horizon=horizon,
        cause=cause,
        numerator=numerator,
    )


def _targeted_step(
    node: NodeInputs,
    fluctuation: Fluctuation,
    *,
    regression_target: FloatArray | None,
    constant_folds: tuple[int, ...] = (),
) -> SequentialStep:
    """One retained step from a node's inputs and its solved fluctuation.

    The one place a step is assembled for the per-regimen recursion, single-fold and
    pooled alike.  At a policy node it also holds the targeted per-arm predictions and their
    policy-weighted mean, which :attr:`SequentialStep.value` then returns.
    """
    targeted = fluctuation.targeted.arms[_REGIMEN_ARM]
    by_arm: FloatArray | None = None
    marginal: FloatArray | None = None
    if node.policy is not None:
        by_arm, marginal = _targeted_policy(fluctuation, node.policy, node.at_risk)
    probes = (
        None
        if node.probes is None
        else np.column_stack(
            [fluctuation.targeted.arms[key] for key in _probe_arms(node.probes.shape[1])]
        )
    )
    return SequentialStep(
        time=node.time,
        trained_on=node.trained_on,
        at_risk=node.at_risk,
        pseudo_outcome=node.pseudo_outcome,
        initial=node.initial,
        targeted=targeted,
        clever=node.clever,
        fluctuation=fluctuation,
        learner_diagnostics=node.learner_diagnostics,
        regression_target=regression_target,
        marginal=marginal,
        targeted_by_arm=by_arm,
        initial_by_arm=node.initial_by_arm,
        constant_folds=constant_folds,
        probes=probes,
    )


@dataclass(frozen=True)
class FoldRecursionCell:
    """One backward recursion that every outer fold runs: a regimen, to one horizon.

    Parameters
    ----------
    plan : Plan
        The resolved regimen.
    masks : RegimenMasks
        The regimen's prefix scans, built once by the caller.
    horizon : int
        The node the recursion starts from.
    bounds : mapping of int to NodeBound or None
        The declared outcome bound of each bounded node, or ``None`` for the shipped regressions.
    fold_assignments : tuple of FloatArray
        Per outer fold, the ``(n, T)`` dense codes that fold's recursion assigns every row:
        a fold's own rule, read on its training rows and on the rows it holds out.  Fold
        ``k`` then runs under ``plan.with_assignment(fold_assignments[k])`` and that plan's
        masks, and ``masks`` is used by no fold.  Each fold's assignment must be a rule of
        the covariate history at every deterministic node whose arm a later regression
        needs, because the outcome design holds no block for such a node's arm.  A Markov
        order is refused, because its windowed design decides a rule node from the
        declaration rather than from the assignment.  The caller builds the targeting plan
        from :func:`stitch_fold_assignments`, so each row's masks read the rule of the fold
        that held it out.  That stitched plan serves the masks, the mechanism and the clever
        covariate, and is never a plan to regress under.  Empty runs every fold under
        ``plan`` and ``masks``.
    arm_nodes : frozenset of int
        The nodes at which each fold also predicts every arm
        (:attr:`StitchedInitial.arm_predictions` and
        :attr:`StitchedInitial.fold_arm_predictions`).  Only ``horizon`` is admitted, at a
        deterministic categorical node: below it the later node's regression does not
        condition on this node's arm (:func:`_check_arm_node`).  It changes no other output.
        Empty predicts none.
    keep_first : bool
        Whether each fold also returns its untargeted node-1 prediction on every row, training
        and held-out alike (:attr:`StitchedInitial.fold_first`).  It changes no other output.
    """

    plan: Plan
    masks: RegimenMasks
    horizon: int
    bounds: Mapping[int, NodeBound] | None = None
    fold_assignments: tuple[FloatArray, ...] = ()
    arm_nodes: frozenset[int] = frozenset()
    keep_first: bool = False


@dataclass(frozen=True)
class StitchedInitial:
    """The untargeted out-of-fold recursion of one cell, stitched from the held-out rows.

    Parameters
    ----------
    initial : dict of int to FloatArray
        By node, row ``i``'s prediction from the fold that held row ``i`` out.  Filled with
        ``0.5`` off the node's at-risk rows.
    regression_target : dict of int to FloatArray
        By node, the target that row ``i``'s held-out fold composed from its own untargeted
        prediction at the later node.
    diagnostics : dict of int to tuple of SuperLearnerDiagnostics
        By node, the learner diagnostics of every fold's regression, in fold order.
    initial_by_arm : dict of int to FloatArray
        At each policy node, row ``i``'s ``(K_t,)`` per-arm predictions from the fold that
        held row ``i`` out.  ``initial`` at that node is the observed-arm column of it.
        Empty on a plan without a policy node.
    constant_folds : dict of int to tuple of int
        By node, the one-based outer folds whose training rows held one target value, 0 or
        1, so that the fold's regression is that value.  A node with no such fold is absent.
    probes : dict of int to FloatArray
        At each tuned node with the population target, row ``i``'s ``(2,)`` predictions at
        the boundary and at the last moved dose, from the fold that held row ``i`` out.
    arm_predictions : dict of int to FloatArray
        At each of a cell's ``arm_nodes``, row ``i``'s ``(K_t,)`` predictions at every arm
        from the fold that held row ``i`` out.  Empty otherwise.
    fold_arm_predictions : dict of int to tuple of FloatArray
        At each of a cell's ``arm_nodes``, every fold's ``(n, K_t)`` predictions at every
        arm on every row, in fold order: what a fold's rule reads on its own training rows
        as well as on the rows it holds out.  Empty otherwise.
    fold_first : FloatArray or None
        With :attr:`FoldRecursionCell.keep_first`, the ``(K, n)`` untargeted node-1
        prediction of each fold's models on every row, in fold order and on the targeting
        scale.  Fold ``k``'s row is a function of fold ``k``'s training rows alone.  ``None``
        otherwise.
    """

    initial: dict[int, FloatArray]
    regression_target: dict[int, FloatArray]
    diagnostics: dict[int, tuple[SuperLearnerDiagnostics, ...]]
    initial_by_arm: dict[int, FloatArray] = field(default_factory=dict)
    constant_folds: dict[int, tuple[int, ...]] = field(default_factory=dict)
    probes: dict[int, FloatArray] = field(default_factory=dict)
    arm_predictions: dict[int, FloatArray] = field(default_factory=dict)
    fold_arm_predictions: dict[int, tuple[FloatArray, ...]] = field(default_factory=dict)
    fold_first: FloatArray | None = None


def stitch_fold_assignments(assignments: Sequence[FloatArray], folds: Folds) -> FloatArray:
    """``(n, T)`` each row's arms from the fold that holds it out.

    Row ``i`` takes ``assignments[k][i]`` for the fold ``k`` whose test rows hold ``i``.
    With :meth:`~cleverly.longitudinal.regimen.Plan.with_assignment` it builds the masks
    of a regimen whose rule differs by fold, such as a rule each fold learns on its own
    training rows: each row follows the rule of the fold that held it out.

    Parameters
    ----------
    assignments : sequence of FloatArray
        One ``(n, T)`` assignment per outer fold, in fold order.
    folds : Folds
        The outer split.

    Returns
    -------
    FloatArray
        The stitched assignment.

    Raises
    ------
    ValueError
        If the count of assignments differs from the count of folds, or their shapes differ.
    """
    if len(assignments) != folds.n_folds:
        raise ValueError(
            f"one assignment per outer fold is needed: {folds.n_folds} folds, "
            f"{len(assignments)} assignments"
        )
    shapes = {np.shape(values) for values in assignments}
    if len(shapes) != 1:
        raise ValueError(f"the fold assignments differ in shape: {sorted(shapes)}")
    stitched = np.array(assignments[0], dtype=float, copy=True)
    for fold, (_, test) in enumerate(folds):
        stitched[test] = np.asarray(assignments[fold], dtype=float)[test]
    return stitched


_FoldOutputs = dict[
    int,
    tuple[
        FloatArray,
        FloatArray,
        tuple[SuperLearnerDiagnostics, ...],
        FloatArray | None,
        bool,
        FloatArray | None,
        FloatArray | None,
        FloatArray | None,
    ],
]


def untargeted_recursion(
    data: LongitudinalData,
    plan: Plan,
    *,
    masks: RegimenMasks,
    horizon: int,
    scaler: OutcomeScaler,
    cause: str | None,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    fit_rows: BoolArray | None = None,
    outer_fold: int | None = None,
    keep_models: bool = False,
    carry_plan: Plan | None = None,
    bounds: Mapping[int, NodeBound] | None = None,
    arm_nodes: frozenset[int] = frozenset(),
) -> list[_NodeRegression]:
    """Run one regimen's untargeted backward recursion, on one set of fit rows.

    Each node regresses the later node's untargeted prediction, composed with the node's
    event on a survival fit.  At a policy node the prediction carried back is the
    policy-weighted mean of the per-arm predictions.  This is the recursion of each outer
    fold of a cross-fitted targeted fit (:func:`untargeted_fold_recursions`), and with every
    row as ``fit_rows`` it is the sequential g-computation estimator
    (:mod:`cleverly.longitudinal.baselines`).  One function serves both, so the two cannot
    differ.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The resolved plan.
    masks : RegimenMasks
        The plan's prefix scans.
    horizon : int
        The node the recursion starts from.
    scaler : OutcomeScaler
        The outcome transformation.
    cause : str or None
        The absorbing cause, on a competing-risk fit.
    outcome_learner : Learner
        The regression at the horizon.
    pseudo_learner : Learner
        The regression at every earlier node.
    fit_rows : BoolArray or None
        The rows every regression may train on.  ``None`` is every row.
    outer_fold : int or None
        The outer fold, for the refusal text, or ``None`` in sample.
    keep_models : bool
        Whether each node keeps its fitted model.
    carry_plan : Plan or None
        The plan whose policy-weighted mean each node carries back, when it is not
        ``plan``: a cross-fitted tuned plan's map at the fold's own training tuner.
    bounds : mapping of int to NodeBound or None
        The declared outcome bound of each bounded node.  ``None`` fits the shipped regressions.
    arm_nodes : frozenset of int
        The nodes also predicted at every arm: the horizon of a deterministic categorical
        node, and no other (:func:`_check_arm_node`).  The recursion still carries each
        node's own prediction, so no other output moves.

    Returns
    -------
    list
        One node regression per node, from the horizon down to node 1.
    """
    inner = Folds.single(data.n)
    carried = seed_carried(data, scaler, horizon=horizon)
    nodes: list[_NodeRegression] = []
    for time in range(horizon, 0, -1):
        node = _fit_node_regression(
            data,
            plan,
            carried,
            time,
            horizon,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            folds=inner,
            cause=cause,
            masks=masks,
            fit_rows=fit_rows,
            outer_fold=outer_fold,
            keep_model=keep_models,
            carry_plan=carry_plan,
            bound=None if bounds is None else bounds.get(time),
            both_arms=time in arm_nodes,
        )
        nodes.append(node)
        # The fold's *untargeted* prediction is what the earlier node regresses.  Steps 1-4
        # of the Section 5.2 construction carry the untargeted prediction and target only in
        # the pooled pass.  Targeting here would make the fold's earlier regressions read a
        # fluctuation fitted on the fold's own training rows.  At a policy node the untargeted
        # prediction carried is the fold's policy-weighted mean of its per-arm predictions.
        untargeted = node.initial if node.initial_marginal is None else node.initial_marginal
        if node.carry_marginal is not None:
            untargeted = node.carry_marginal
        carried = np.where(node.at_risk, untargeted, _FILLER)
    return nodes


def plan_recursion(
    data: LongitudinalData,
    masks: RegimenMasks,
    *,
    horizon: int,
    cause: str | None,
    scaler: OutcomeScaler,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    counter: Any,
    fit_rows: BoolArray | None = None,
    bounds: Mapping[int, NodeBound] | None = None,
) -> list[tuple[str, bool, Any]]:
    """The fits of one cell's backward recursion on one set of fit rows, counted unfitted.

    One regression per node from ``horizon`` down to 1, each on the node's followers
    (:func:`_fit_node_regression`), as every recursion of the iterated-mean, sequentially
    doubly robust, incremental and g-computation estimators fits it.  The horizon node
    regresses data. It fits no learner when its positive-weight fitted rows all hold
    one endpoint (:func:`constant_target`). The classifier also checks for a single class.
    Every earlier node regresses the later node's prediction, which may turn
    out constant, so its fit is the most the node can make.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    masks : RegimenMasks
        The plan's prefix scans.
    horizon : int
        The node the recursion starts from.
    cause : str or None
        The absorbing cause, on a competing-risk fit.
    scaler : OutcomeScaler
        The outcome transformation.
    outcome_learner : Learner
        The regression at the horizon.
    pseudo_learner : Learner
        The regression at every earlier node.
    counter : FitCounter
        Counts each fit.
    fit_rows : ndarray of bool or None
        The rows every regression may train on, ``None`` for every row.
    bounds : mapping or None
        The declared outcome bound of each bounded node.

    Returns
    -------
    list of tuple
        ``(learner, exact, Count)`` per fitted node, with ``learner`` ``"outcome"`` or
        ``"pseudo"`` and ``exact`` true at the horizon node.
    """
    out: list[tuple[str, bool, Any]] = []
    weights = np.asarray(data.weights, dtype=float)
    carried = seed_carried(data, scaler, horizon=horizon)
    filler = np.arange(data.n, dtype=float)
    for time in range(horizon, 0, -1):
        fitted_on = masks.following(time)
        if fit_rows is not None:
            fitted_on = fitted_on & fit_rows
        rows = np.flatnonzero(fitted_on)
        bound = None if bounds is None else bounds.get(time)
        if time != horizon:
            out.append(
                ("pseudo", False, counter.one(pseudo_learner, filler, rows, task="regression"))
            )
            continue
        target = _pseudo_outcome(data, carried, time, cause)
        if bound is not None:
            target = bound.scale(target)
        if constant_target(target, fitted_on & (weights > 0.0)) is not None:
            continue
        classify = data.family == "binomial" and bound is None
        if classify and not counter.nominal:
            informative = rows[weights[rows] > 0.0]
            if np.unique(np.asarray(target, dtype=float)[informative]).size == 1:
                continue
        learner = outcome_learner if bound is None else pseudo_learner
        task = "classification" if classify else "regression"
        out.append(
            (
                "outcome" if bound is None else "pseudo",
                True,
                counter.one(learner, target, rows, task=task),
            )
        )
    return out


def _untargeted_recursion_in_fold(
    data: LongitudinalData,
    cell: FoldRecursionCell,
    *,
    scaler: OutcomeScaler,
    cause: str | None,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    outer_train: BoolArray,
    fold: int,
    test: IntArray,
) -> _FoldOutputs:
    """Run one cell's untargeted recursion on one fold's training rows.

    The recursion is :func:`untargeted_recursion` with the fold's training complement as
    ``fit_rows``.  Each node regression is then a fit on the named rows and a prediction
    everywhere, which is what an outer fold's model is.  So both refusal hints, and every
    mask, are the ones the single-fold pass uses.  Only the held-out slices are returned.
    """
    # A cross-fitted tuned plan: the fold's own recursion runs under the map at its own
    # training tuner, so its regressions are fixed given its training rows.  The held-out
    # predictions read the plan's own doses.
    carry_plan = cell.plan.fold_plans[fold] if cell.plan.fold_plans else None
    # A fold with its own assignment, such as a fold's learned rule, runs under that
    # assignment's masks on its training and held-out rows alike.
    plan, masks = cell.plan, cell.masks
    if cell.fold_assignments:
        plan = cell.plan.with_assignment(cell.fold_assignments[fold])
        masks = plan.masks(data)
    nodes = untargeted_recursion(
        data,
        plan,
        masks=masks,
        horizon=cell.horizon,
        scaler=scaler,
        cause=cause,
        outcome_learner=outcome_learner,
        pseudo_learner=pseudo_learner,
        fit_rows=outer_train,
        outer_fold=fold,
        carry_plan=carry_plan,
        bounds=cell.bounds,
        arm_nodes=cell.arm_nodes,
    )
    return {
        node.time: (
            node.initial[test],
            node.pseudo_outcome[test],
            node.learner_diagnostics,
            None if node.initial_by_arm is None else node.initial_by_arm[test],
            constant_target(node.pseudo_outcome, node.fitted_on & (data.weights > 0.0)) is not None,
            None if node.probes is None else node.probes[test],
            # Every row, not only the held-out ones: a fold's rule is read on its own
            # training rows too.
            node.arm_predictions,
            # Every row as well: a caller that regresses the fold's own node-1 values further
            # back reads them on the fold's training rows.
            node.initial.copy() if cell.keep_first and node.time == 1 else None,
        )
        for node in nodes
    }


def _check_cell(data: LongitudinalData, cell: FoldRecursionCell, folds: Folds) -> None:
    """Refuse a cell's assignments and arm nodes before any fold starts.

    Raises
    ------
    ValueError
        If ``fold_assignments`` is neither empty nor one per fold, an assignment's shape is
        not ``(n, T)``, an assignment code at a deterministic categorical node is not a level
        code, a Markov order is declared with ``fold_assignments``, or an arm node is one
        :func:`_check_arm_node` refuses.
    """
    plan, where = cell.plan, f"regimen {cell.plan.label!r}"
    assignments = cell.fold_assignments
    if assignments:
        if len(assignments) != folds.n_folds:
            raise ValueError(
                f"{where} has {len(assignments)} fold assignments for {folds.n_folds} folds; "
                "pass one per outer fold or none"
            )
        if data.markov_order is not None:
            raise ValueError(
                f"{where} has fold assignments under a Markov order, whose windowed outcome "
                "design reads rule nodes from the declaration rather than from the assignment"
            )
        for fold, values in enumerate(assignments):
            values = np.asarray(values, dtype=float)
            if values.shape != plan.values.shape:
                raise ValueError(
                    f"fold {fold} of {where} assigns shape {values.shape}; the plan's values "
                    f"have shape {plan.values.shape}"
                )
            for time in range(1, values.shape[1] + 1):
                drawn = plan.is_policy_node(time) or plan.is_mtp_node(time)
                if drawn or plan.is_tilt_node(time) or data.node_kind(time) != "categorical":
                    continue
                codes = values[:, time - 1]
                codes = codes[~np.isnan(codes)]
                width = len(data.treatment_levels[time - 1])
                if np.any((codes != np.round(codes)) | (codes < 0) | (codes >= width)):
                    raise ValueError(
                        f"fold {fold} of {where} assigns a code outside the {width} level "
                        f"codes 0..{width - 1} at node {time}"
                    )
    for time in sorted(cell.arm_nodes):
        _check_arm_node(data, plan, time, cell.horizon)


def untargeted_fold_recursions(
    data: LongitudinalData,
    cells: Sequence[FoldRecursionCell],
    *,
    folds: Folds,
    scaler: OutcomeScaler,
    cause: str | None,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    n_jobs: int = 1,
) -> list[StitchedInitial]:
    """Run every cell's untargeted recursion in every outer fold, and stitch the held-out rows.

    Step 1 of the cross-fitted construction of Díaz, Williams, Hoffman and Schenck (2023,
    *JASA* 118(542), Section 5.2).  There is one job per outer fold, and each job runs the
    recursion of **every** cell on that fold's training rows.  So a fit over ``C`` cells
    still fans out ``K`` jobs and not ``K * C``.  The cells do not interact inside a fold:
    no fold solves a fluctuation, and no fold reads another cell's predictions.  So cell
    ``c``'s stitched arrays are the ones a call with ``c`` alone returns.

    A cell with ``fold_assignments`` runs fold ``k`` under its own assignment, and a cell with
    ``arm_nodes`` also returns each fold's prediction at every arm there.  Neither moves any
    other array, and a cell with neither runs the recursion as before
    (``tests/unit/test_longitudinal_fold_assignments.py``).

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    cells : sequence of FoldRecursionCell
        The recursions to run, in the order the result lists them.
    folds : Folds
        The realized outer split, with at least two folds.
    scaler : OutcomeScaler
        The outcome transformation.
    cause : str or None
        The absorbing cause, on a competing-risk fit.
    outcome_learner : Learner
        The regression at each cell's horizon.
    pseudo_learner : Learner
        The regression at every earlier node.
    n_jobs : int, default=1
        Parallel workers across the outer folds.

    Returns
    -------
    list of StitchedInitial
        One per cell, in the order of ``cells``.
    """
    for cell in cells:
        _check_cell(data, cell, folds)
    # Read once, in the parent: a worker process has no collector of its own and so
    # cannot tell whether anybody asked for a profile.
    wanted = profiling()

    def run_fold(
        fold: int, train: IntArray, test: IntArray
    ) -> tuple[IntArray, list[_FoldOutputs], PhaseProfile | None]:
        outer_train = np.zeros(data.n, dtype=bool)
        outer_train[train] = True
        with collect_phases(wanted) as profile, held_out(fold, folds):
            outputs = [
                _untargeted_recursion_in_fold(
                    data,
                    cell,
                    scaler=scaler,
                    cause=cause,
                    outcome_learner=outcome_learner,
                    pseudo_learner=pseudo_learner,
                    outer_train=outer_train,
                    fold=fold,
                    test=test,
                )
                for cell in cells
            ]
        return test, outputs, profile

    jobs = [(fold, train, test) for fold, (train, test) in enumerate(folds)]
    # One parent phase over the whole fan-out, with the workers' phases merged underneath
    # it rather than into it.  Adding worker time to the parent's own totals would break
    # `sum(exclusive) <= total_seconds`: K folds running at once accumulate more processor
    # time than the parent spent waiting for them.
    with phase("outer_fold_recursion"):
        outcomes = map_parallel(run_fold, jobs, n_jobs=n_jobs)
    for _, _, profile in outcomes:
        merge_worker_phases(profile)
    stitched: list[StitchedInitial] = []
    for position, cell in enumerate(cells):
        nodes = range(1, cell.horizon + 1)
        initial = {time: np.full(data.n, _FILLER, dtype=float) for time in nodes}
        regression_target = {time: np.full(data.n, _FILLER, dtype=float) for time in nodes}
        diagnostics: dict[int, list[SuperLearnerDiagnostics]] = {time: [] for time in nodes}
        by_arm = {
            time: np.full((data.n, cell.plan.policy_at(time).shape[1]), _FILLER, dtype=float)
            for time in nodes
            if cell.plan.is_policy_node(time)
        }
        constant_folds: dict[int, list[int]] = {}
        probes: dict[int, FloatArray] = {}
        arm_predictions: dict[int, FloatArray] = {}
        fold_arm_predictions: dict[int, list[FloatArray]] = {}
        fold_first: list[FloatArray] = []
        for fold, (test, outputs, _) in enumerate(outcomes):
            for time, entry in outputs[position].items():
                # The probes are the sixth entry of a population-target node and the
                # per-arm predictions the seventh, and an entry without one reads as a node
                # with none.
                held, target, fold_diagnostics, arms, constant, *rest = entry
                probe = rest[0] if rest else None
                every_arm = rest[1] if len(rest) > 1 else None
                first = rest[2] if len(rest) > 2 else None
                if first is not None:
                    fold_first.append(first)
                if every_arm is not None:
                    fold_arm_predictions.setdefault(time, []).append(every_arm)
                    if time not in arm_predictions:
                        arm_predictions[time] = np.full(np.shape(every_arm), _FILLER)
                    arm_predictions[time][test] = every_arm[test]
                initial[time][test] = held
                regression_target[time][test] = target
                diagnostics[time].extend(fold_diagnostics)
                if arms is not None:
                    by_arm[time][test] = arms
                if constant:
                    constant_folds.setdefault(time, []).append(fold + 1)
                if probe is not None:
                    width = np.shape(probe)[1]
                    probes.setdefault(time, np.full((data.n, width), _FILLER))[test] = probe
        stitched.append(
            StitchedInitial(
                initial=initial,
                regression_target=regression_target,
                diagnostics={time: tuple(values) for time, values in diagnostics.items()},
                initial_by_arm=by_arm,
                constant_folds={time: tuple(folds) for time, folds in constant_folds.items()},
                probes=probes,
                arm_predictions=arm_predictions,
                fold_arm_predictions={
                    time: tuple(values) for time, values in fold_arm_predictions.items()
                },
                fold_first=np.stack(fold_first) if cell.keep_first else None,
            )
        )
    return stitched


def _fit_regimen_crossfit(
    data: LongitudinalData,
    plan: Plan,
    mechanism: Mechanism,
    *,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    folds: Folds,
    scaler: OutcomeScaler,
    g_bounds: tuple[float, float],
    horizon: int,
    cause: str | None,
    alpha: float | str,
    max_iter: int,
    tol: float,
    n_jobs: int,
    stopping: str = "relative",
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
    node_bounds: Mapping[int, NodeBound] | None = None,
    stitched: StitchedInitial | None = None,
) -> RegimenFit:
    """Run untargeted fold recursions, stitch them, and target once per node over all rows.

    This is the cross-fitted construction of Díaz, Williams, Hoffman and Schenck (2023,
    *JASA* 118(542), Section 5.2, Steps 1-4).  Each outer fold runs a complete *untargeted*
    backward recursion on its training complement: node ``t - 1`` of fold ``k`` regresses
    fold ``k``'s own untargeted prediction at node ``t``.  So fold ``k``'s initial nuisance
    fits are fixed given its training rows, which is the conditional-independence step the
    proof of the paper's Theorem 3 uses.  No fold solves a fluctuation.  The parent stitches
    each fold's held-out predictions into one out-of-fold initial estimate per node, and
    :func:`_pooled_targeting` then solves one fluctuation per node over every follower.

    The fold recursions are :func:`untargeted_fold_recursions`, which the cross-fitted
    working model in :mod:`cleverly.longitudinal.msm` runs over every cell at once.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The resolved regimen.
    mechanism : Mechanism
        The out-of-fold mechanism fit.
    outcome_learner : Learner
        The regression at the horizon.
    pseudo_learner : Learner
        The regression at every earlier node.
    folds : Folds
        The realized outer split, with at least two folds.
    scaler : OutcomeScaler
        The outcome transformation.
    g_bounds : tuple of float
        The cumulative mechanism bounds.
    horizon : int
        The node the parameter is indexed by.
    cause : str or None
        The absorbing cause, on a competing-risk fit.
    alpha : float or "auto"
        Probability bound of the logistic submodel.
    max_iter : int
        Largest number of Newton iterations per node.
    tol : float
        Relative-score convergence tolerance.
    n_jobs : int
        Parallel workers across the outer folds.
    stopping : {"relative", "scaled_var", "sample_size"}
        The rule that decides each node's pooled score equation is solved.
    step_bound : float or None
        The longest step of one iteration of a node's targeting.
    step_search : bool
        Whether a bounded step searches its length.
    iterate : {"last", "best"}
        Which iterate of a node's walk is reported.
    node_bounds : mapping of int to NodeBound or None
        The declared outcome bound of each bounded node.  A bounded node's fold regressions and
        its pooled fluctuation are bounded.
    stitched : StitchedInitial or None
        An untargeted initial fit produced elsewhere, which replaces the fold recursions; the
        learners are then not fitted.  ``None`` runs the fold recursions.

    Returns
    -------
    RegimenFit
        The pooled-targeted fit.
    """
    # The out-of-fold pair is the only mechanism this fit divides by.
    cumulative_unbounded, cumulative = mechanism.cumulative_with_unbounded(data, plan, g_bounds)
    with phase("mask_construction"):
        masks = plan.masks(data)
    if stitched is None:
        (stitched,) = untargeted_fold_recursions(
            data,
            (FoldRecursionCell(plan, masks, horizon, node_bounds),),
            folds=folds,
            scaler=scaler,
            cause=cause,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            n_jobs=n_jobs,
        )
    numerator = plan.cumulative_numerator(data)
    steps = _pooled_targeting(
        data,
        plan,
        masks,
        cumulative,
        stitched,
        numerator=numerator,
        scaler=scaler,
        horizon=horizon,
        cause=cause,
        alpha=alpha,
        max_iter=max_iter,
        tol=tol,
        stopping=stopping,
        step_bound=step_bound,
        step_search=step_search,
        iterate=iterate,
        node_bounds=node_bounds,
    )
    return _finish_regimen_fit(
        data,
        plan,
        steps,
        cumulative_unbounded,
        cumulative,
        horizon=horizon,
        cause=cause,
        numerator=numerator,
    )


def _pooled_targeting(
    data: LongitudinalData,
    plan: Plan,
    masks: RegimenMasks,
    cumulative: FloatArray,
    stitched: StitchedInitial,
    *,
    numerator: FloatArray | None,
    scaler: OutcomeScaler,
    horizon: int,
    cause: str | None,
    alpha: float | str,
    max_iter: int,
    tol: float,
    stopping: str = "relative",
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
    node_bounds: Mapping[int, NodeBound] | None = None,
) -> tuple[SequentialStep, ...]:
    r"""Solve one fluctuation per node over every follower, from the horizon backwards.

    Steps 2-4 of the Section 5.2 construction that :func:`_fit_regimen_crossfit` follows.
    Node ``t``'s fluctuation takes the stitched out-of-fold prediction as its offset.  Its
    outcome is :func:`_pseudo_outcome` applied to the pooled targeted prediction of node
    ``t + 1``, so a residual left at one node is regressed away at the next, as on a
    single-fold fit.  Its loss weight is the
    observation weight times the out-of-fold inverse cumulative mechanism.  The score is
    summed over every follower, so each node solves
    :math:`\sum_i w_i h_t(i) (Z_t(i) - \bar Q^*_t(i)) = 0` exactly, and the fit solves
    :math:`P_n D^* = 0` as a single-fold fit does.

    At a policy node the fluctuation also moves the stitched per-arm predictions by the same
    coefficient, and the node carries their policy-weighted mean.  The loss weight then
    carries the policy numerator.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The resolved regimen.
    masks : RegimenMasks
        The regimen's prefix scans.
    cumulative : FloatArray
        ``(n, T)`` bounded out-of-fold cumulative mechanism probabilities.
    stitched : StitchedInitial
        The stitched out-of-fold initial predictions, regression targets and diagnostics.
    numerator : FloatArray or None
        The plan's cumulative intervention density, ``None`` without a policy node.
    scaler : OutcomeScaler
        The outcome transformation.
    horizon : int
        The node the parameter is indexed by.
    cause : str or None
        The absorbing cause, on a competing-risk fit.
    alpha : float or "auto"
        Probability bound of the logistic submodel.
    max_iter : int
        Largest number of Newton iterations per node.
    tol : float
        Relative-score convergence tolerance.
    stopping : {"relative", "scaled_var", "sample_size"}
        The rule that decides each node's pooled score equation is solved.  A declared rule
        reads the units of all ``n`` rows, because the score is summed over every follower and
        averaged over every row (:func:`node_stop_context`).
    step_bound : float or None
        The longest step of one iteration of a node's targeting.
    step_search : bool
        Whether a bounded step searches its length.
    iterate : {"last", "best"}
        Which iterate of a node's walk is reported.
    node_bounds : mapping of int to NodeBound or None
        The declared outcome bound of each bounded node.

    Returns
    -------
    tuple of SequentialStep
        One step per node, in time order.
    """
    stop = None if stopping == "relative" else node_stop_context(data, scaler)
    steps: list[SequentialStep] = []
    carried = seed_carried(data, scaler, horizon=horizon)
    for time in range(horizon, 0, -1):
        node = pooled_node_inputs(
            data, plan, stitched, masks, cumulative, numerator, carried, time, cause
        )
        # One phase entry per node, as on a single-fold fit, and always in the parent.
        fold_epsilon: tuple[float, ...] = ()
        bound = None if node_bounds is None else node_bounds.get(time)
        with phase("fluctuation"):
            if plan.fold_average:
                fluctuation, fold_epsilon = _fold_fluctuations(
                    data,
                    plan,
                    node,
                    time=time,
                    alpha=alpha,
                    max_iter=max_iter,
                    tol=tol,
                    stopping=stopping,
                    stop=stop,
                    step_bound=step_bound,
                    step_search=step_search,
                    iterate=iterate,
                    bound=bound,
                )
            else:
                fluctuation = _fluctuate_node(
                    node.pseudo_outcome,
                    node.initial,
                    data.weights * node.counterfactual,
                    node.fitted_on,
                    obs_weights=data.weights,
                    label=plan.label,
                    time=time,
                    floor=node_floor(
                        alpha, node, data.weights, plan.drawn_probability(data), bound=bound
                    ),
                    max_iter=max_iter,
                    tol=tol,
                    arms=node.initial_by_arm,
                    probes=node.probes,
                    stopping=stopping,
                    step_bound=step_bound,
                    step_search=step_search,
                    iterate=iterate,
                    stop=stop,
                    bound=bound,
                )
        step = _targeted_step(
            node,
            fluctuation,
            regression_target=stitched.regression_target[time],
            constant_folds=stitched.constant_folds.get(time, ()),
        )
        if fold_epsilon:
            step = replace(step, fold_epsilon=fold_epsilon)
        steps.append(step)
        carried = np.where(node.at_risk, step.value, _FILLER)
    steps.reverse()
    return tuple(steps)


def _fold_fluctuations(
    data: LongitudinalData,
    plan: Plan,
    node: NodeInputs,
    *,
    time: int,
    alpha: float | str,
    max_iter: int,
    tol: float,
    stopping: str = "relative",
    stop: StopContext | None = None,
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
    bound: NodeBound | None = None,
) -> tuple[Fluctuation, tuple[float, ...]]:
    """One fluctuation per outer fold, each solved on that fold's own held-out rows.

    The fold-average target: fold ``k``'s estimator is a TMLE on its
    validation rows, with nuisances from its training rows and its own coefficient at
    every node, so each fold's estimate is asymptotically linear given its training rows
    (Hubbard, Kherad-Pajouh and van der Laan 2016, Theorem 1).  The targeted predictions
    are stitched by row.  The returned fluctuation reports the mass-weighted mean
    coefficient, the pooled score, and each fold's solve under ``folds``.

    A declared ``stopping`` rule, step bound and iterate apply to each fold's walk (X75
    part (f)).  ``stop`` is the all-rows context of :func:`node_stop_context`: a fold's
    score is a mean over all ``n`` rows of a column that is zero off the fold, so the
    ``sample_size`` threshold ``1/n`` reads ``|P_{n,v} S_v| <= 1/n_v``, the rule per fold.
    """
    assert plan.folds is not None
    owner = np.asarray(plan.folds.assignment)
    weights = data.weights * node.counterfactual
    observed = np.array(node.initial, dtype=float, copy=True)
    arms: dict[float, FloatArray] = {}
    records: list[FoldFluctuation] = []
    masses: list[float] = []
    solves: list[Fluctuation] = []
    for k in range(plan.folds.n_folds):
        rows = owner == k
        solve = _fluctuate_node(
            node.pseudo_outcome,
            node.initial,
            weights,
            node.fitted_on & rows,
            obs_weights=data.weights,
            label=f"{plan.label}, fold {k + 1}",
            time=time,
            floor=node_floor(
                alpha, node, data.weights, plan.drawn_probability(data), rows=rows, bound=bound
            ),
            max_iter=max_iter,
            tol=tol,
            arms=node.initial_by_arm,
            stopping=stopping,
            step_bound=step_bound,
            step_search=step_search,
            iterate=iterate,
            stop=stop,
            bound=bound,
        )
        solves.append(solve)
        observed = np.where(rows, solve.targeted.observed, observed)
        for key, values in solve.targeted.arms.items():
            arms[key] = np.where(rows, values, arms.get(key, values))
        records.append(
            FoldFluctuation(
                index=np.flatnonzero(rows),
                epsilon=np.asarray(solve.epsilon, dtype=float),
                score=np.asarray(solve.score, dtype=float),
                converged=bool(solve.converged),
                n_iter=int(solve.n_iter),
                trace=tuple(solve.trace),
                score_scale=solve.score_scale,
                outcome_floor=solve.outcome_floor,
                separation=(
                    None
                    if solve.separation is None
                    else replace(solve.separation, rows=solve.separation.rows[rows])
                ),
            )
        )
        masses.append(float(data.weights[rows & node.fitted_on].sum()))
    epsilon = tuple(float(solve.epsilon[0]) for solve in solves)
    targeted = arms[_REGIMEN_ARM]
    fitted = node.fitted_on
    score = np.array(
        [float(np.sum(np.where(fitted, weights * (node.pseudo_outcome - targeted), 0.0))) / data.n]
    )
    total = float(np.sum(masses))
    mean_epsilon = np.array(
        [float(np.dot(masses, epsilon) / total) if total > 0.0 else float(np.mean(epsilon))]
    )
    combined = replace(
        solves[0],
        epsilon=mean_epsilon,
        targeted=InitialFit(observed, arms),
        score=score,
        converged=all(solve.converged for solve in solves),
        n_iter=sum(int(solve.n_iter) for solve in solves),
        trace=(),
        names=(f"epsilon[{plan.label}, t={time}]",),
        folds=tuple(records),
        n_solver_calls=len(solves),
        outcome_floor=joined_floor(records),
        separation=joined_separation(records, data.n),
    )
    return combined, epsilon


def pooled_node_inputs(
    data: LongitudinalData,
    plan: Plan,
    stitched: StitchedInitial,
    masks: RegimenMasks,
    cumulative: FloatArray,
    numerator: FloatArray | None,
    carried: FloatArray,
    time: int,
    cause: str | None,
) -> NodeInputs:
    """One node's inputs for the pooled update, over the stitched initial estimate.

    The pseudo-outcome composes the pooled targeted prediction of the later node, and the
    clever covariate divides by the out-of-fold cumulative mechanism.  The per-regimen
    pooled update and the cross-fitted working model both read this, so the two paths
    cannot divide by different things.  The score set is every follower.  At a policy node
    the inputs carry the stitched per-arm predictions and the policy.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The resolved plan.
    stitched : StitchedInitial
        The plan's stitched out-of-fold recursion.
    masks : RegimenMasks
        The plan's prefix scans.
    cumulative : FloatArray
        ``(n, T)`` bounded out-of-fold cumulative mechanism probabilities.
    numerator : FloatArray or None
        The plan's cumulative intervention density, ``None`` without a policy node.
    carried : FloatArray
        The pooled targeted value of the later node.
    time : int
        The node, counted from one.
    cause : str or None
        The absorbing cause, on a competing-risk fit.

    Returns
    -------
    NodeInputs
        The node's inputs, with ``fitted_on`` equal to ``trained_on``.
    """
    at_risk = masks.at_risk(time)
    following = masks.following(time)
    with phase("pseudo_outcome"):
        pseudo_outcome = _pseudo_outcome(data, carried, time, cause)
    with phase("clever_covariate"):
        counterfactual, clever = _clever_covariate(
            at_risk,
            following,
            cumulative,
            time,
            numerator=None if numerator is None else numerator[:, time - 1],
        )
    policy_node = plan.is_policy_node(time)
    return NodeInputs(
        time=time,
        at_risk=at_risk,
        trained_on=following,
        fitted_on=following,
        pseudo_outcome=pseudo_outcome,
        initial=stitched.initial[time],
        counterfactual=counterfactual,
        clever=clever,
        learner_diagnostics=stitched.diagnostics[time],
        initial_by_arm=stitched.initial_by_arm[time] if policy_node else None,
        policy=plan.policy_at(time) if policy_node else None,
        probes=stitched.probes.get(time),
    )


def _risk_set_hint(data: LongitudinalData, plan: Plan, time: int) -> str:
    """On a survival fit, whether the risk set emptied because everybody had the event.

    "Nobody followed the regimen this far" and "everybody who did had already had the
    event" are different diagnoses -- the first is a positivity failure and the second is
    the study running out of people to observe -- and a single message covering both
    would send a reader to the wrong place.
    """
    if not data.is_survival:
        return ""
    masks = plan.masks(data)
    reached = masks.uncensored[:, time - 1] & masks.followed[:, time - 1]
    reached = reached & (data.weights > 0)
    if not reached.any():
        return ""
    failed = int(np.sum(reached & ~data.event_free_through(time - 1)))
    if failed < int(reached.sum()):
        return ""
    qualifier = (
        " of positive weight" if data.weights_name is not None or np.any(data.weights == 0) else ""
    )
    return (
        f" All {failed} unit(s){qualifier} that reached time {time} on this regimen "
        "had already had the event, so the risk set is empty rather than unsupported: the curve is "
        f"estimable only up to a horizon before {time}. "
        "Ask for that earlier horizon or fit the other regimens alone."
    )


def _rule_hint(plan: Plan, data: LongitudinalData, at_risk: BoolArray, time: int) -> str:
    """For an unsupported regimen, what the rule asked for where nobody was left.

    A static plan is unsupported because the sample happens not to contain the sequence.
    A rule can be unsupported because it asks for an arm nobody at risk received, and
    that is a different diagnosis -- so say which arms it wanted and how many units were
    there to give them to.

    Written in the node's *labels* rather than its dense codes.  Counting the rows whose
    code is ``1`` and calling them "arm 1" answers about whichever label sorts second,
    which on a three-armed node is a different arm from the one the reader is asking
    about and on a two-armed node reads as though only one arm existed.
    """
    if isinstance(plan.regimen, Regimen):
        return ""
    if isinstance(plan.regimen, DynamicRegimen) and time > plan.regimen.n_times:
        return ""
    if not plan.regimen.is_rule(time):
        return ""
    assigned = plan.arm(time)[at_risk]
    levels = data.treatment_levels[time - 1]
    counts = ", ".join(
        f"{level!r} to {int(np.sum(assigned == float(code)))}" for code, level in enumerate(levels)
    )
    return (
        f" The rule at time {time} assigned {counts} of the "
        f"{int(at_risk.sum())} unit(s) at risk there."
    )
