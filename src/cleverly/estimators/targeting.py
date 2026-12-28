"""Building the clever covariate and solving for the fluctuation.

These two steps used to be private methods on :class:`~cleverly.TMLE`
(``_submodel`` and ``_solve_rows``), which made them awkward for the code that
legitimately needs them: :mod:`cleverly.sensitivity.positivity` reaches for the
clever covariate to report its largest value,
:mod:`cleverly.sensitivity.omitted_variable` re-solves the fluctuation against a
tilted propensity, and :class:`~cleverly.CTMLE` does both while searching over
candidate propensity models.  All three were calling through
``result.estimator._submodel``, so a result whose estimator had been dropped
silently reported ``nan``.

Neither step needs an estimator.  ``build_submodel`` is a pure function of the
data and the nuisance estimates; ``solve_submodel`` needs only the seven settings
collected here into :class:`TargetingSpec`, which :class:`~cleverly.estimators
.base.TMLEConfig` carries on every result.  Pulling them out is what lets a
serialised result keep working -- everything reached through ``retarget`` needs
this module and nothing else.

This module deliberately does not import :mod:`cleverly.estimators.base`, so
``base`` can hold a :class:`TargetingSpec` without an import cycle.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Literal, cast

import numpy as np

from .._typing import (
    BoolArray,
    FloatArray,
    FluctuationKind,
    IntArray,
    IterateChoice,
    StoppingRule,
    TargetingMethod,
)
from .._warnings import warn as _warn
from ..data.causal_data import CausalData
from ..exceptions import CapabilityError, ConvergenceWarning, DataError, Refusal, RefusalReason
from ..fluctuation._score import (
    STOP_CONTEXT_MISSING,
    StopContext,
    check_iterate,
    check_step_bound,
    check_stopping_rule,
    quasi_loglik,
    relative_score,
    score_columns,
    score_scale,
)
from ..fluctuation._treatment_fit import TreatmentFailure
from ..fluctuation.iterative import (
    CarryItem,
    Fluctuation,
    InitialFit,
    TargetingFailure,
    _rule_state,
    _solve_fluctuation_ruled,
    solve_fluctuation,
)
from ..fluctuation.mechanism import (
    MechanismCarry,
    MechanismFluctuation,
    armwise_mechanism_score,
    mechanism_covariate,
    mechanism_score,
    multinomial_mechanism_score,
    solve_armwise_bounded_mechanism,
    solve_bounded_mechanism,
    solve_mechanism,
    solve_multinomial_mechanism,
)
from ..fluctuation.node_arms import NodeCovariates, is_lazy, tile_rows
from ..fluctuation.one_step import solve_one_step
from ..fluctuation.reduced import (
    missing_outcome_outcome_submodel,
    reduced_mechanism_covariate,
    reduced_outcome_submodel,
)
from ..fluctuation.submodel import (
    FittingForm,
    Submodel,
    TargetGroup,
    fitting_form,
    restrict,
    stratify,
    stratify_columns,
    submodel_for,
)
from ..interventions import IPSISet
from ..learners.crossfit import Folds
from ..utils.bounds import OutcomeScaler
from ._nuisance import CompanionEstimates, NuisanceEstimates, Propensity
from ._strata import companion_stratum_codes, stratum_probabilities
from ._treatment_policy import (
    EntryAudit,
    TreatmentPolicy,
    population_mask,
    training_mask,
    treatment_entry,
)
from ._treatment_transaction import Transaction, endpoint_likelihood
from .composite import complement_form
from .direct_effect import clever_covariate_inputs
from .reduced import MissingOutcomeReducedSet, ReducedFamily, ReducedSet, _replace_families

__all__ = [
    "DEFAULT_MAX_OUTER",
    "ONE_STEP_CARRY_COST",
    "ONE_STEP_FOLDWISE_REFUSAL",
    "REPORTED_GROUP",
    "STRATIFIED_RATIO_GROUP",
    "ObservationMechanismFluctuation",
    "ProjectionFluctuation",
    "ReductionExit",
    "ReductionFluctuation",
    "ReductionOrder",
    "ReductionSpec",
    "StratumBlocks",
    "TargetingSpec",
    "build_submodel",
    "needs_projection",
    "needs_reduction",
    "reported_beta",
    "solve_submodel",
    "solve_with_mechanism",
    "solve_with_projection",
    "solve_with_reduction",
    "stratum_blocks",
]

#: Why ``targeting="one_step"`` refuses to carry further arrays through its steps.  The
#: foldwise refusal below and the ``evaluation=`` refusal of ``DRTMLE`` both state it.
ONE_STEP_CARRY_COST = (
    "by the same steps the fitted arrays take, and the one-step walk takes up to 20,000 "
    "of them with an adaptive length"
)

#: The refusal of ``targeting="one_step"`` beside a cross-fitted, guarded
#: ``reduced_crossfit="foldwise"`` fit, which is the default DR-TMLE construction.
#: ``DRTMLE._check_drtmle`` raises it before any learner, and :func:`solve_submodel`
#: raises it again as the backstop of a direct ``carry``.
ONE_STEP_FOLDWISE_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "targeting='one_step' and reduced_crossfit='foldwise' are not combined. The "
    f"foldwise construction moves one slab of primary arrays per fold {ONE_STEP_CARRY_COST}. "
    "This is a cost decision rather than a derivation.",
    alternative=(
        "Use targeting='iterative', which is the default, or reduced_crossfit='pooled', "
        "which lets each fold's data reach its own reduced regressions."
    ),
)

#: The reduction loop compares the worst score to this share of the best so far.
#: Slow score progress alone does not imply a fixed point.
_STALL_FACTOR = 0.95

#: A relative mechanism score above this is genuinely unsolved and is reported as a
#: failure.  Well clear of the fixed point the alternation settles at in practice
#: (~1e-10), and well below the point at which the score would matter beside a standard
#: error -- :func:`~cleverly.validation.score_check` makes that comparison properly.
_UNSOLVED = 1e-6

#: An **absolute** score below :func:`_negligible_bar` counts an equation as solved, whatever
#: its relative score says.  This exists because the relative test is the wrong instrument
#: for two of the three, and the reason is structural rather than a matter of taste.  What
#: the bar *is* -- a numerical criterion rather than a proxy for what ``score_check`` applies
#: to the reported fit -- is that function's responsibility.
#:
#: :func:`~cleverly.fluctuation._score.relative_score` divides by ``mean|w h|``, which
#: :func:`~cleverly.fluctuation._score.score_scale` documents as "the largest the score
#: could be" -- a sound normalisation for a covariate of order one.  Equation (10)'s
#: covariate is :math:`g_{r,2}/g_{r,1}` and :math:`g_{r,2}` vanishes exactly where the
#: mechanism is right, so on the fits anybody wants that denominator is ``1e-3`` to
#: ``1e-2``: measured at ``9.4e-3`` and ``2.4e-3`` on a 400-row ``linear`` fit and
#: ``5.1e-2`` and ``4.9e-3`` on a ``nonlinear`` one.  Asking for ``spec.tol`` *of that* is
#: asking for an absolute score near ``1e-13``, six orders below the point at which the
#: score stops mattering.  Equation (9) cannot reach ``spec.tol`` for a different reason
#: because its covariate reads the very mechanism it
#: tilts, so a solve zeroes the score at the pre-tilt covariate and leaves a residual at
#: the post-tilt one.  Neither is a solver that failed; both are rulers with the wrong
#: zero, and on the round a 400-row fit gave up at they read ``2.3e-8`` and ``3.9e-8``
#: together -- so relaxing either alone stops nothing, which was measured before this was
#: applied to all three.
#:
#: This is the *scale* of that bar and not the bar; :func:`_negligible_bar` is where the
#: sequence is stated.  Where the covariate *is* of order one -- equation (8), whose ``1/g``
#: is bounded below by the truncation -- the relative test is the tighter of the two and
#: still does the stopping, so a well-conditioned fit exits exactly where it used to.
_NEGLIGIBLE = 1e-3

#: Rounds the three-equation alternation may run before it reports a ``"cap"`` exit.  Fifty is
#: the value :func:`solve_with_reduction` always used; it is named here, and carried through
#: :class:`~cleverly.DRTMLE`'s ``max_outer=``, because it used to be reachable only by editing
#: this file.  A study that published its alternation settings therefore had no way to state
#: the cap that applied, and the registered DR-TMLE manifest published ``max_iter: 100`` --
#: the *inner* Newton cap -- as though it were this one.  R ``drtmle`` ships three rounds and
#: never claims to converge, so this is not a transcription of that package's default.
DEFAULT_MAX_OUTER = 50


def _negligible_bar(n: int) -> float:
    r"""The loop's absolute bar at ``n``: :math:`c_n/\sqrt n` with :math:`c_n \to 0` slowly.

    **This is a numerical criterion in its own right and not a proxy for the reported one.**
    Asymptotic
    linearity asks for :math:`P_n D = o_p(n^{-1/2})`, and the honest finite-sample rendering
    of an :math:`o` is a *deterministic* sequence :math:`c_n/\sqrt n` whose :math:`c_n` tends
    to zero: here :math:`c_n = 10^{-3}/\sqrt n`, so the bar is ``1e-3 / n`` and
    ``bar(n) * sqrt(n)`` vanishes, which is the property that makes it a rendering of the
    ``o`` rather than of an ``O``.  Nothing about a standard error enters, and nothing needs
    to: this says **when to stop iterating**.

    It used to be justified the other way round -- as the bar
    :func:`~cleverly.validation.score_check` applies to the reported fit,
    ``DEFAULT_TOLERANCE * se / sqrt(n)``, *substituting* ``se = O(n**-0.5)`` on the scaled
    outcome because the loop runs before the estimate exists.  The arithmetic is the same
    number and the justification was circular: a stopping rule cannot be a proxy for a
    quantity it precedes, the substitution was an assumption rather than a measurement, and
    it is conservative exactly where it was checked -- under weak overlap ``se`` is large, so
    the loop's bar is the stricter one -- while a fit with a very small ``se`` is the
    direction nobody looked in.  Stating the criterion as its own thing removes the
    assumption instead of tightening it, and costs no fit a different exit.

    **Whether the fit that came out is entitled to a Wald interval is the other question**,
    and it stays :func:`~cleverly.validation.score_check`'s, at the realised ``se``, with the
    standardised score :math:`|P_n S_j|/\hat{sd}(S_j)` reported beside the stopping rule
    rather than folded into it.  Conflating the two is what the old wording did, and it is
    why a fit whose solver had done its job was read as one that needed more rounds.
    """
    return _NEGLIGIBLE / float(n)


def _solved(relative: float, absolute: float, tol: float, negligible: float) -> bool:
    """Whether one equation is solved, on whichever of the two rulers it can meet.

    The relative test is the tighter one wherever the covariate is of order one, so it
    goes on doing the stopping for equation (8) and nothing about a well-conditioned fit
    changes.  The absolute test is what lets equations (9) and (10) stop at all: both have
    a covariate that is small or that moves under its own solve, and neither can reach
    ``tol`` *of its own magnitude* -- a fact about the derived equations rather than a
    solver that needs more rounds.
    """
    return relative <= tol or absolute <= negligible


def _outcome_ruler(spec: TargetingSpec, relative: float, rule_ratio: float | None) -> float:
    """The outcome equation's entry in the loops' exit and stall rulers.

    Under ``stopping="relative"`` it is the relative score norm, the value the loops always
    used.  Under a declared rule it is ``spec.tol`` times the rule ratio, so the equation is
    judged by its rule and the entry still reads on the ``tol`` scale the other equations
    use: the exit test ``entry <= spec.tol`` is the rule met (ratio at most one), and the
    stall rule compares one ruler on every round.  The ratio must be the one computed at the
    pair being judged (:func:`~cleverly.fluctuation._score.rule_ratio_at`).
    """
    if spec.stopping == "relative":
        return relative
    assert rule_ratio is not None
    return spec.tol * rule_ratio


def _extra_met(
    rule_ratio: float | None, equation: tuple[float, float], tol: float, negligible: float
) -> bool:
    """Whether equation (10) is solved: by its rule ratio where it has one, else by both rulers.

    Under a declared rule the closing joint solve stops by the rule over equation (10)'s
    columns as well as equation (8)'s, so the record judges it by the same ratio that
    :func:`~cleverly.validation.score_check` reads.  A record without that ratio (no closing
    joint solve, or ``stopping="relative"``) keeps :func:`_solved`.
    """
    if rule_ratio is not None:
        return rule_ratio <= 1.0
    return _solved(*equation, tol, negligible)


def _largest(score: FloatArray) -> float:
    """The largest absolute component of one equation's score, or zero when it has none.

    The companion of :func:`~cleverly.fluctuation._score.relative_score` for :func:`_solved`'s
    second argument.  Written once because every verdict in this module now needs the pair,
    and an empty score array -- a guard that solved no equation -- has to read as solved
    rather than raise on an empty reduction.
    """
    values = np.asarray(score, dtype=float)
    return float(np.max(np.abs(values))) if values.size else 0.0


#: Which of :func:`solve_with_reduction`'s three exits fired.  ``"tolerance"`` is the loop
#: reaching ``spec.tol``, ``"stall"`` is the dual rule below finding neither the objective
#: climbing nor the score improving, and ``"cap"`` is running out of ``max_outer`` rounds.
#:
#: Recorded because nothing else on the record carries it and the three are not otherwise
#: distinguishable: ``rounds`` cannot separate a stall from a cap without ``max_outer``,
#: which is a function default rather than a field, and ``failure`` is a statement about
#: score magnitude rather than about how the loop ended -- see
#: :attr:`ReductionFluctuation.exit_reason`.
ReductionExit = Literal["tolerance", "stall", "cap"]


def _capped_failure(
    unsolved: TargetingFailure | None,
    exit_reason: ReductionExit,
    converged: bool,
    *,
    group: str,
    max_outer: int,
    warn: bool,
) -> TargetingFailure | None:
    """The record's failure once an alternation that ran out of rounds is counted as one.

    ``unsolved`` judges the closing pass's scores against :data:`_UNSOLVED` and never reads
    the round count.  A loop that exhausts ``max_outer`` without meeting ``spec.tol`` can
    still close below that bar while its state has not settled: on the 60-cluster law of
    ``tests/unit/test_drtmle_crossfit.py::TestAnAlternationThatRunsOutOfRoundsIsAFailure``
    the fold-wise slabs ran to the cap with :math:`g_{r,2}` near ``3e7``, a standard error of
    about ``1.4e5``, and every closing score inside the bar.  Such a fit reports
    ``"max_iter_reached"`` and, when ``warn`` is set, raises a
    :class:`~cleverly.exceptions.ConvergenceWarning`, because the score check can pass it.
    A cap exit whose closing pass meets ``spec.tol`` stays unflagged: the closing pass
    solved the equations the reported curve is built from.
    """
    if exit_reason != "cap" or converged:
        return unsolved
    if warn:
        _warn(
            f"the doubly-robust alternation of the {group!r} targeting step ran out of its "
            f"{max_outer} rounds without meeting its tolerance. The closing scores can still "
            "look solved while the state has not settled, so the standard errors may not "
            f"describe this estimate. Inspect res.fluctuations[{group!r}].reduction.trace.",
            ConvergenceWarning,
            stacklevel=4,
        )
    return unsolved or "max_iter_reached"


#: Which order the three equations are solved in within a round.  Two routes to one stated
#: exit rather than two estimators: the 2016 working paper's step 7 states its own
#: termination as the three empirical means being approximately zero, so the order it writes
#: down is one way of reaching a fixed point and not part of what Theorem 1 assumes about the
#: collection returned. This supports the empirical update-order comparison; its theoretical
#: half closed
#: on reading the paper and whose numerical half -- *do the two routes reach the same fixed
#: point on real data* -- is a measurement, and needs the second route to exist here.
#:
#: Both orders first prime :math:`\bar Q` with one equation-(8) step, which R ``drtmle``
#: does not take and step 2 of Benkeser et al. (2017), Section 3.2, does.
#: ``"drtmle"`` is the canonical R package's round order and the default: equation (9), refit
#: the reduced mechanisms, equation (10), equation (8), refit :math:`Q_r`. ``"benkeser"``
#: is the working paper's recursion, steps 2 to 6 -- equation (8), refit
#: :math:`g_{r,1}` and :math:`g_{r,2}` at the **once-updated** outcome regression, equation
#: (10), refit :math:`Q_r` at the **twice-updated** one, equation (9).  Neither the exit
#: test, the stall rule nor the closing pass differs between them, deliberately: what is in
#: question is the route, and running one arm of the comparison under a different stopping
#: rule or a different reporting convention would confound the two.
ReductionOrder = Literal["drtmle", "benkeser"]


@dataclass(frozen=True)
class TargetingSpec:
    """Everything the targeting step needs that is not data.

    Kept as one object so that re-solving a fluctuation -- which the truncation
    curve, the omitted-variable tilt and the C-TMLE search all do -- needs the
    settings of the fit it is re-solving, not the estimator that produced it.
    """

    targeting: TargetingMethod = "iterative"
    fluctuation: FluctuationKind = "logistic"
    target_weights: bool = False
    alpha: float = 0.9995
    max_iter: int = 20
    tol: float = 1e-10
    step_size: float = 1e-3
    #: The rule the outer test of a targeting step applies.  ``"relative"`` is the shipped
    #: test against ``tol``.  A declared rule needs a
    #: :class:`~cleverly.fluctuation._score.StopContext` at every solve.
    stopping: StoppingRule = "relative"
    #: The longest step of one outer iteration, in ``epsilon`` units; ``None`` takes the full
    #: Newton step.  A bound replaces the Newton step by the ``tmle3`` constrained step.
    step_bound: float | None = None
    #: Under a bound, ``True`` minimises the quasi-loss along the step's direction over
    #: ``[0, step_bound]`` and ``False`` takes the whole bound.
    step_search: bool = True
    #: Which iterate of the targeting walk is reported: ``"last"``, or ``"best"``, the iterate of
    #: smallest raw score norm.
    iterate: IterateChoice = "last"

    def __post_init__(self) -> None:
        check_iterate(self.iterate, self.fluctuation)
        check_stopping_rule(self.stopping, self.fluctuation)
        check_step_bound(self.step_bound, self.step_search, self.fluctuation, self.targeting)


def _node_density(density: Any, rows: IntArray, doses: FloatArray) -> FloatArray:
    """``(len(rows), K)`` fitted density of ``rows`` at every node dose."""
    return np.asarray(density._density_on(rows, doses), dtype=float)


@dataclass(frozen=True, eq=False)
class _MSMGrid:
    """A continuous MSM's clever covariate at every node, formed for a row tile.

    ``h phi`` (the fitting covariate) when ``doses`` is ``None``, else ``h phi / g(a_k | W)``
    with zero where the density is zero (the scoring covariate), as
    :func:`build_submodel` formed the whole grid before X142 9z Part B.
    """

    msm: Any
    density: Any
    doses: FloatArray | None

    def read(self, rows: IntArray) -> FloatArray:
        numerator = self.msm.grid_clever_design(rows)
        if self.doses is None:
            return np.asarray(numerator, dtype=float)
        grid_density = _node_density(self.density, rows, self.doses)
        return np.divide(
            numerator,
            grid_density[:, :, None],
            out=np.zeros_like(numerator),
            where=grid_density[:, :, None] > 0.0,
        )


def build_submodel(
    data: CausalData,
    nuisance: NuisanceEstimates,
    group: TargetGroup,
    *,
    bounds: tuple[float, float],
    nuisance_bound: float,
    intermediate_value: float | None = None,
    missingness_override: FloatArray | None = None,
    reference: float | None = None,
    msm_beta: FloatArray | None = None,
    arm_fractions: FloatArray | None = None,
) -> Submodel:
    """Clever covariates for one estimand family, at the given truncation bounds.

    ``bounds`` truncates the propensity and ``nuisance_bound`` the missingness and
    intermediate mechanisms.  Both are applied here rather than stored on
    :class:`~cleverly.estimators._nuisance.NuisanceEstimates`, which keeps the raw
    predictions, so that a sensitivity sweep can re-truncate without refitting.

    ``missingness_override`` replaces the estimated ``P(Delta = 1 | A, W)`` with a
    supplied one, which is how the MNAR tilt moves the missingness mechanism
    without touching any other nuisance.

    ``reference`` is the arm the conditional-effect fluctuations contrast against, and is
    ignored by every other group.  ``None`` means the lowest arm, which is what a binary
    fit has always used and what the arm-indexed estimands default to.

    ``msm_beta`` is the current coefficients of a log-ratio conditional contrast
    (:mod:`cleverly.effect_modification`), whose clever covariate reads them, which is why
    that group's targeting alternates (:func:`solve_with_projection`).  Every other group
    ignores it: an MSM's covariate :math:`h\\varphi/g` is free of :math:`\\beta` under every
    link.
    """
    lower = float(nuisance_bound)
    if group == STRATIFIED_RATIO_GROUP:
        return _stratified_ratio_submodel(
            data, nuisance, bounds=bounds, nuisance_bound=lower, beta=msm_beta
        )
    if group == "msm" and nuisance.msm is not None and nuisance.msm.continuous:
        if nuisance.density is None:
            raise ValueError("a continuous MSM needs the fitted conditional treatment density")
        if missingness_override is not None or data.has_missing_outcome or data.has_intermediate:
            raise CapabilityError(
                "continuous-treatment MSMs do not yet combine with delta= or intermediate=: "
                "those mechanisms must be evaluated at both the observed dose and every "
                "quadrature dose in the outcome score.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative=(
                    "Discretize the dose and fit the arm MSM with delta= in sample, with "
                    "TMLE(msm=MSM(...), cross_fit=False)."
                ),
                roadmap="X10",
            )
        msm = nuisance.msm
        density = nuisance.density
        observed_numerator = msm.observed_clever_design()
        observed_density = density.density_at(data.treatment)
        doses = np.asarray(msm.dose_values, dtype=float)
        if np.any((observed_density <= 0.0) & np.any(observed_numerator != 0.0, axis=1)):
            raise DataError(
                "the continuous-MSM outcome score has positive target weight where the "
                "estimated observed-dose density is zero"
            )
        # The grid covariates are formed a row tile at a time (X142 9z Part B): one pass
        # here reads the density at the nodes for the zero-density refusal and holds nothing.
        unsupported = np.zeros(doses.size, dtype=bool)
        step = tile_rows(doses.size, msm.n_terms)
        for start in range(0, data.n, step):
            rows = np.arange(start, min(start + step, data.n), dtype=np.int64)
            grid_density = _node_density(density, rows, doses)
            numerator = msm.grid_clever_design(rows)
            unsupported |= np.any((grid_density <= 0.0) & np.any(numerator != 0.0, axis=2), axis=0)
        if np.any(unsupported):
            failed = doses[unsupported]
            raise DataError(
                f"the continuous MSM's weight is positive at {failed.size} quadrature dose(s) "
                f"from {failed.min():.6g} to {failed.max():.6g} where the estimated treatment "
                "density is zero; the projection integrates over its whole dose range, so the "
                "density must be positive on all of it. Narrow doses= to the observed doses or "
                "set the known MSM weight to zero there"
            )
        # The scoring covariate is h phi / g at the observed dose and at every node.  The
        # fluctuation is fitted along h phi with the weights scaled by 1 / g(A | W): the same
        # score equation, with a plug-in shift at the nodes bounded by |eps| max |h phi|
        # rather than one that grows without bound where g(a_k | W) is small.
        names = tuple(f"h_msm{j}" for j in range(msm.n_terms))
        codes = tuple(float(code) for code in msm.arms)
        loaded = np.any(observed_numerator != 0.0, axis=1) & (observed_density > 0.0)
        inverse_density = np.divide(1.0, observed_density, out=np.zeros(data.n), where=loaded)
        fitting = FittingForm(
            Submodel(
                observed_numerator,
                cast(
                    "dict[float, FloatArray]",
                    NodeCovariates(codes, _MSMGrid(msm, density, None), None, data.n, msm.n_terms),
                ),
                names,
                "msm",
            ),
            inverse_density,
        )
        observed_covariate = np.divide(
            observed_numerator,
            observed_density[:, None],
            out=np.zeros_like(observed_numerator),
            where=observed_density[:, None] > 0.0,
        )
        return Submodel(
            observed_covariate,
            cast(
                "dict[float, FloatArray]",
                NodeCovariates(codes, _MSMGrid(msm, density, doses), None, data.n, msm.n_terms),
            ),
            names,
            "msm",
            fitting=fitting,
        )
    missingness = (
        nuisance.bounded_missingness(lower)
        if missingness_override is None
        else np.clip(np.asarray(missingness_override, dtype=float), lower, 1.0)
    )
    if group == "natural_course":
        # This target deliberately fits no treatment model.  Supplying an inert array keeps the
        # registry's uniform builder signature while the natural-course builder ignores
        # it; do not read the UnfittedPropensity sentinel here.
        return submodel_for(
            group,
            data.treatment,
            np.empty(data.n, dtype=float),
            arms=nuisance.arms,
            missingness=missingness,
        )
    propensity = nuisance.bounded_propensity(bounds)
    intermediate_density, selection = clever_covariate_inputs(
        data, nuisance, intermediate_value, lower
    )
    return submodel_for(
        group,
        data.treatment,
        propensity,
        arms=nuisance.arms,
        # Read lazily: `arm_fractions` names no quantity on a continuous treatment and
        # raises, and every builder is called through this one signature -- so evaluating
        # it eagerly would refuse a shift fit on behalf of a builder that discards it.
        arm_fractions=(
            None
            if data.treatment_kind == "vector" or data.is_continuous_treatment
            else (data.arm_fractions if arm_fractions is None else arm_fractions)
        ),
        reference=reference,
        missingness=missingness,
        intermediate_density=intermediate_density,
        selection=selection,
        regimes=None if nuisance.regimes is None else nuisance.regimes.values,
        policies=(
            None if nuisance.policies is None else nuisance.policies.design_at(propensity, bounds)
        ),
        # The covariate needs only h * phi, under every link; the factors are wanted apart
        # one layer up, in the projection itself.
        msm=(
            nuisance.effect_modification.coefficients_at(msm_beta)
            if nuisance.effect_modification is not None
            else None
            if nuisance.msm is None
            else nuisance.msm.weighted_design
        ),
        # The tilt's covariate, precomputed from the *untruncated* mechanism. The
        # `propensity` above still arrives bounded and the ipsi builder discards it:
        # g is inside that estimand, so a bound there would move the parameter.
        incremental=None if nuisance.incremental is None else nuisance.incremental.weights,
    )


def _stratified_ratio_submodel(
    data: CausalData,
    nuisance: NuisanceEstimates,
    *,
    bounds: tuple[float, float],
    nuisance_bound: float,
    beta: FloatArray | None,
) -> Submodel:
    r"""The stratified log-ratio covariate, block ``s`` at stratum ``s``'s coefficients.

    Block ``s`` is :math:`1\{S = s\} \sum_a c_a(V; \beta_s) C_a / g_a / P_n(S = s)`: the
    unstratified log-ratio covariate at :math:`\beta_s`, restricted to the stratum and scaled
    by its mass (:func:`~cleverly.fluctuation.submodel.stratify`).  ``beta`` holds the
    stratum coefficients stratum-major, ``(n_strata * p,)``.
    """
    contrast = nuisance.effect_modification
    if contrast is None or data.strata is None or beta is None:
        raise ValueError(
            "the stratified log-ratio covariate needs the projection, baseline strata and the "
            "stratum coefficients it is read at"
        )
    coefficients = np.asarray(beta, dtype=float).reshape(data.n_strata, contrast.n_terms)
    pieces = [
        build_submodel(
            data,
            nuisance,
            "effect_modification_ratio",
            bounds=bounds,
            nuisance_bound=nuisance_bound,
            msm_beta=coefficients[code],
        )
        for code in range(data.n_strata)
    ]
    labels = [data.stratum_label(code) for code in range(data.n_strata)]
    stratified = stratify(pieces, data.strata, stratum_probabilities(data), labels)
    return replace(stratified, group=STRATIFIED_RATIO_GROUP)


def _coupled_newton(spec: TargetingSpec) -> bool:
    return (
        spec.targeting == "iterative"
        and spec.fluctuation == "logistic"
        and spec.step_bound is None
        and spec.stopping == "relative"
        and spec.iterate in ("last", "best")
    )


def solve_submodel(
    scaled: FloatArray,
    initial: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    observed: BoolArray,
    spec: TargetingSpec,
    *,
    warn: bool = True,
    carry: Sequence[CarryItem] = (),
    stop: StopContext | None = None,
    _coupled: bool = False,
) -> Fluctuation:
    """Solve the fluctuation on the given rows, by whichever method ``spec`` names.

    The solve itself is :func:`_solve_submodel`.  A continuous MSM's targeted node
    predictions come back as pending steps over the initial ones
    (:class:`~cleverly.fluctuation.node_arms.NodeArms`); they are formed here once, in row
    tiles, so every later reader reads one stored copy (X142 9z Part B).
    """
    fluctuation = _solve_submodel(
        scaled,
        initial,
        submodel,
        weights,
        observed,
        spec,
        warn=warn,
        carry=carry,
        stop=stop,
        coupled=_coupled and _coupled_newton(spec),
    )
    targeted = fluctuation.targeted
    if not is_lazy(targeted.arms):
        return fluctuation
    formed, _, _ = cast("Any", targeted.arms).materialize()
    return replace(fluctuation, targeted=InitialFit(targeted.observed, formed))


def _solve_submodel(
    scaled: FloatArray,
    initial: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    observed: BoolArray,
    spec: TargetingSpec,
    *,
    warn: bool = True,
    carry: Sequence[CarryItem] = (),
    stop: StopContext | None = None,
    coupled: bool = False,
) -> Fluctuation:
    """Solve the fluctuation on the given rows, by whichever method ``spec`` names.

    ``carry`` moves further initial fits by the same steps -- see
    :attr:`~cleverly.fluctuation.iterative.Fluctuation.carried`.  It is refused rather than
    silently dropped under ``targeting="one_step"``: that solver walks the universal
    least-favorable submodel in up to twenty thousand adaptive steps, so carrying an array
    through it is a different order of cost from carrying one through twenty Newton steps,
    and the callers that pass ``carry`` are the foldwise slabs and the evaluation companion.
    ``DRTMLE._check_drtmle`` refuses both compositions before any learner, so this raise is
    a backstop.

    ``stop`` carries the units and the outcome range a declared ``spec.stopping`` computes its
    threshold from.  Under ``stopping="relative"`` it is not read.  Under a declared rule a
    missing ``stop`` raises ``ValueError``, so a call site that does not build the context
    fails loudly instead of judging the score on a threshold it had to invent.

    A ``spec.step_bound`` takes the bounded walk of
    :func:`~cleverly.fluctuation.iterative.solve_fluctuation` under either rule, and
    ``spec.iterate="best"`` reports the iterate of smallest raw score norm
    (:class:`~cleverly.fluctuation._score.BestIterate`).  Without a bound, with
    ``stopping="relative"`` and ``iterate="last"`` only coupled logistic solves use the
    private walk shared with ``iterate="best"``.
    """
    if (
        coupled
        or spec.stopping != "relative"
        or spec.step_bound is not None
        or spec.iterate == "best"
    ):
        if spec.stopping != "relative" and stop is None:
            raise ValueError(STOP_CONTEXT_MISSING)
        return _solve_submodel_ruled(
            scaled, initial, submodel, weights, observed, spec, warn, carry, stop, coupled=coupled
        )
    if spec.targeting == "one_step":
        if carry:
            raise CapabilityError.from_refusal(ONE_STEP_FOLDWISE_REFUSAL)
        return solve_one_step(
            scaled,
            initial,
            submodel,
            weights,
            observed,
            target_weights=spec.target_weights,
            alpha=spec.alpha,
            step_size=spec.step_size,
            tol=spec.tol,
            warn=warn,
        )
    return solve_fluctuation(
        scaled,
        initial,
        submodel,
        weights,
        observed,
        kind=spec.fluctuation,
        target_weights=spec.target_weights,
        alpha=spec.alpha,
        max_iter=spec.max_iter,
        tol=spec.tol,
        warn=warn,
        carry=carry,
    )


def _solve_submodel_ruled(
    scaled: FloatArray,
    initial: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    observed: BoolArray,
    spec: TargetingSpec,
    warn: bool,
    carry: Sequence[CarryItem],
    stop: StopContext | None,
    *,
    coupled: bool = False,
) -> Fluctuation:
    """:func:`solve_submodel` under a declared stopping rule, a step bound or a best iterate."""
    # Keep the private tolerance policy off the public solver. Both iterate
    # choices use the same walk, with snapshot selection only for "best".
    if coupled:
        return _solve_fluctuation_ruled(
            scaled,
            initial,
            submodel,
            weights,
            observed,
            kind=spec.fluctuation,
            target_weights=spec.target_weights,
            alpha=spec.alpha,
            max_iter=spec.max_iter,
            tol=spec.tol,
            warn=warn,
            carry=carry,
            stopping=spec.stopping,
            stop=stop,
            iterate=spec.iterate,
            coupled=True,
        )
    if spec.targeting == "one_step":
        if carry:
            raise CapabilityError.from_refusal(ONE_STEP_FOLDWISE_REFUSAL)
        return solve_one_step(
            scaled,
            initial,
            submodel,
            weights,
            observed,
            target_weights=spec.target_weights,
            alpha=spec.alpha,
            step_size=spec.step_size,
            tol=spec.tol,
            warn=warn,
            stopping=spec.stopping,
            stop=stop,
            iterate=spec.iterate,
        )
    return solve_fluctuation(
        scaled,
        initial,
        submodel,
        weights,
        observed,
        kind=spec.fluctuation,
        target_weights=spec.target_weights,
        alpha=spec.alpha,
        max_iter=spec.max_iter,
        tol=spec.tol,
        warn=warn,
        carry=carry,
        stopping=spec.stopping,
        stop=stop,
        step_bound=spec.step_bound,
        step_search=spec.step_search,
        iterate=spec.iterate,
    )


@dataclass(frozen=True)
class ProjectionFluctuation:
    """The working model's coefficients, and how the alternation that found them went.

    A sibling of :class:`~cleverly.fluctuation.mechanism.MechanismFluctuation` in the same
    sense: the other half of a targeting step that has two halves, carried on the outcome
    fluctuation that was solved beside it.  It is a different *kind* of thing, though, and
    the difference is the whole reason this is a separate class rather than a reuse.  A
    mechanism fluctuation is a nuisance that was tilted, and its half of the alternation is
    a likelihood maximisation.  This is the **reported parameter** of a log-ratio
    conditional contrast, solved for by its own risk minimisation -- so the two steps here
    maximise nothing in common and the coordinate ascent argument that makes
    ``solve_with_mechanism`` terminate does not carry over.  See
    :func:`solve_with_projection` for what does.

    Attributes
    ----------
    beta:
        The coefficients the **report** is taken at: the projection of the targeted fit, which is
        the same solve on the same predictions that
        :func:`~cleverly.inference.influence.effect_modification_coefficients` runs.  On a pooled
        fit it is also the ``beta`` the returned covariate was built at, to within ``tol`` -- that
        is what the alternation converges to.  Under fold-wise targeting each fold had its own,
        recorded in :attr:`folds`, and this is still the one the coefficients are reported at.  Kept
        so that a caller rebuilding the covariate -- ``res.diagnostics.support()`` does -- does not
        have to guess at it.
    trace:
        One ``(outer, relative outcome score, relative shift in beta)`` row per round.
        Kept for the reason the mechanism's trace is: a loop that stalls should be visible
        rather than inferred.
    converged, failure:
        Whether the shift in ``beta`` reached ``tol``, and why it stopped if not.
        Reported, never raised, on the terms every other targeting failure is.
    """

    beta: FloatArray
    trace: tuple[tuple[int, float, float], ...] = ()
    converged: bool = True
    failure: str | None = None
    #: Per-fold detail under ``targeting_scheme="fold"``, where each fold ran its own
    #: alternation and so had its own covariate.  Empty for a pooled fit.
    folds: tuple[ProjectionFluctuation, ...] = ()

    @property
    def n_outer(self) -> int:
        return len(self.trace)


#: The fluctuation of a log-ratio conditional contrast's stratum coefficients under
#: ``strata=`` (P1 plan 2.2).  It holds one block of basis columns per baseline stratum,
#: block ``s`` read at that stratum's own coefficients, and reports the stratum names only.
#: The marginal names of the same fit come from the unstratified ``effect_modification_ratio``
#: fluctuation, run beside it on the same initial nuisances.  It is a fluctuation and not a
#: target group: no target names it, and :meth:`~cleverly.TMLE._groups` adds it.
STRATIFIED_RATIO_GROUP = "effect_modification_ratio_strata"

#: The target group whose targets each fluctuation group reports.
REPORTED_GROUP: dict[str, str] = {
    "natural_course": "mean",
    STRATIFIED_RATIO_GROUP: "effect_modification_ratio",
}


def needs_projection(nuisance: NuisanceEstimates, group: TargetGroup) -> bool:
    """Whether this fit's targeting has a projection half to alternate with.

    Only a log-ratio conditional contrast has one: its clever covariate reads its own
    coefficients, the stratum coefficients under ``strata=``.  A working model's covariate
    :math:`h\\varphi/g` is free of them under every link (:mod:`cleverly.msm`), so its
    targeting is one fluctuation.
    """
    return (
        group in ("effect_modification_ratio", STRATIFIED_RATIO_GROUP)
        and nuisance.effect_modification is not None
    )


def reported_beta(
    nuisance: NuisanceEstimates, targeted: InitialFit, weights: FloatArray
) -> FloatArray | None:
    """The coefficients a targeted conditional contrast reports, or ``None`` without one.

    The projection of ``targeted``, which is what
    :func:`~cleverly.inference.influence.effect_modification_coefficients` reports and
    therefore the only ``beta`` a diagnostic should rebuild the covariate at.
    """
    contrast = nuisance.effect_modification
    if contrast is None:
        return None
    predictions = _raw_arms(targeted, contrast.arms, nuisance.scaler)
    return contrast.project(predictions, weights).beta


def solve_with_projection(
    data: CausalData,
    nuisance: NuisanceEstimates,
    group: TargetGroup,
    spec: TargetingSpec,
    *,
    bounds: tuple[float, float],
    nuisance_bound: float,
    scaled: FloatArray,
    weights: FloatArray,
    observed: BoolArray,
    rows: IntArray | None = None,
    max_outer: int = DEFAULT_MAX_OUTER,
    warn: bool = True,
    stop: StopContext | None = None,
    intermediate_value: float | None = None,
) -> tuple[Submodel, Fluctuation]:
    r"""Target ``Qbar`` and solve a log-ratio contrast's projection, alternating until both settle.

    The clever covariate of a log-ratio conditional contrast
    (:mod:`cleverly.effect_modification`) reads :math:`\beta`; and :math:`\beta` is
    the projection of the *targeted* :math:`\bar Q^*`, which reads the covariate.  Neither
    can be solved once and left, so this alternates:

    .. code-block:: text

        beta <- projection of Qbar^0
        repeat:  covariate at beta  ->  fluctuate Qbar^0  ->  beta <- projection of Qbar*

    **Each round restarts from** :math:`\bar Q^0` rather than continuing from the current
    :math:`\bar Q^*`, which is the opposite of what :func:`solve_with_mechanism` does, and
    deliberately.  That loop must continue, because its argument for terminating is that
    each step maximises its own factor of one joint likelihood and so cannot decrease it.
    Here there is no joint criterion to preserve, so the useful thing to have instead is a
    clean fixed point: at exit, :math:`\bar Q^*` is *the* fluctuation of :math:`\bar Q^0`
    along :math:`H_{\hat\beta}` and :math:`\hat\beta` is *the* projection of that
    :math:`\bar Q^*`.  ``epsilon`` stays one interpretable coefficient vector rather than
    a running sum along a path of submodels.

    Convergence is judged on the shift in :math:`\beta`, relative to its size.  The stall
    rule inherited from :data:`_STALL_FACTOR` stops a badly conditioned fit rather than
    letting it spin.

    A working model (``msm=``) never comes here: its covariate :math:`h\varphi/g` is free
    of :math:`\beta` under every link, because its projection minimises the link's
    cumulant loss (:mod:`cleverly.msm`).

    ``rows`` restricts the whole alternation to a subset -- one validation fold, for
    ``targeting_scheme="fold"``.  Each fold then gets its *own* :math:`\beta`, which is
    what makes fold-wise targeting mean here what it means everywhere else: no row
    contributes to any coefficient that fluctuates it.  The covariate is built on the full
    sample at that fold's :math:`\beta` and then restricted, rather than rebuilt from
    sliced nuisances, because the covariate is row-wise and the two agree.

    ``stop`` is the context of a declared stopping rule over **all** the rows, and a fold's
    solves receive ``stop.restrict(rows)``.  The loop's own exit tests the shift in ``beta``
    and does not read the rule.

    ``intermediate_value`` is the level of a controlled direct effect projection: every
    covariate the loop builds carries the intermediate's selection and density at it
    (:func:`~cleverly.estimators.direct_effect.clever_covariate_inputs`).
    """
    contrast = nuisance.effect_modification
    if contrast is None:  # pragma: no cover - guarded by needs_projection
        raise ValueError(
            f"group {group!r} targets a log-ratio contrast's coefficients, so the fit must "
            "carry the model that defines them; this NuisanceEstimates has none"
        )
    index = None if rows is None else np.asarray(rows)
    initial = nuisance.outcome if index is None else _slice(nuisance.outcome, index)
    y = scaled if index is None else scaled[index]
    w = weights if index is None else weights[index]
    seen = observed if index is None else observed[index]
    fold_stop = stop if stop is None or index is None else stop.restrict(index)
    scaler = nuisance.scaler
    contrast = contrast if index is None else contrast.subset(index)
    if group == STRATIFIED_RATIO_GROUP:
        # One projection per stratum on that stratum's rows, stacked stratum-major, which is
        # the layout the stratified covariate reads them in (``_stratified_ratio_submodel``).
        # Fold-wise targeting refuses strata=, so ``index`` is None here.
        assert data.strata is not None and index is None
        strata_rows = [np.flatnonzero(data.strata == code) for code in range(data.n_strata)]
        parts = [contrast.subset(rows_s) for rows_s in strata_rows]

        def project(fit: InitialFit) -> FloatArray:
            raw = _raw_arms(fit, contrast.arms, scaler)
            return np.concatenate(
                [
                    part.project(raw[rows_s], w[rows_s]).beta
                    for part, rows_s in zip(parts, strata_rows, strict=True)
                ]
            )

    else:

        def project(fit: InitialFit) -> FloatArray:
            return contrast.project(_raw_arms(fit, contrast.arms, scaler), w).beta

    def submodel_at(coefficients: FloatArray) -> Submodel:
        return _projection_submodel(
            data,
            nuisance,
            group,
            bounds,
            nuisance_bound,
            coefficients,
            index,
            intermediate_value=intermediate_value,
        )

    beta = project(initial)
    trace: list[tuple[int, float, float]] = []
    previous: float | None = None
    submodel = submodel_at(beta)
    fluctuation = solve_submodel(
        y, initial, submodel, w, seen, spec, warn=warn, stop=fold_stop, _coupled=True
    )

    for outer in range(1, max_outer + 1):
        solved = project(fluctuation.targeted)
        shift = float(np.max(np.abs(solved - beta))) / (1.0 + float(np.max(np.abs(beta))))
        trace.append((outer, fluctuation.relative_score_norm, shift))
        if shift <= spec.tol:
            break
        # The alternation contracts linearly, so the shift falls by a roughly constant
        # factor each round until it reaches the fixed point and stops moving. Stop when a
        # round no longer improves it materially, and let the *size* of what is left decide
        # whether that counts as a failure.
        if previous is not None and shift > _STALL_FACTOR * previous:
            break
        previous = shift
        beta = solved
        submodel = submodel_at(beta)
        # From Qbar^0 again, not from the current Qbar*: see above.
        fluctuation = solve_submodel(
            y, initial, submodel, w, seen, spec, warn=False, stop=fold_stop, _coupled=True
        )

    last = trace[-1][2] if trace else 0.0
    failure = None if last <= _UNSOLVED else "max_iter_reached"
    projection = ProjectionFluctuation(
        beta=beta, trace=tuple(trace), converged=bool(last <= spec.tol), failure=failure
    )
    return submodel, replace(fluctuation, projection=projection)


def _projection_submodel(
    data: CausalData,
    nuisance: NuisanceEstimates,
    group: TargetGroup,
    bounds: tuple[float, float],
    nuisance_bound: float,
    beta: FloatArray,
    index: IntArray | None,
    *,
    intermediate_value: float | None = None,
) -> Submodel:
    """The clever covariate at ``beta``, on the whole sample or on one fold's rows."""
    submodel = build_submodel(
        data,
        nuisance,
        group,
        bounds=bounds,
        nuisance_bound=nuisance_bound,
        intermediate_value=intermediate_value,
        msm_beta=beta,
    )
    return submodel if index is None else restrict(submodel, index)


def _slice(fit: InitialFit, index: IntArray) -> InitialFit:
    """One fold's rows of an initial fit."""
    return fit.restrict(index)


def _raw_arms(fit: InitialFit, arms: tuple[float, ...], scaler: OutcomeScaler) -> FloatArray:
    """``(n, K)`` predictions on the *outcome's own* scale, arms in the model's order.

    The projection is solved where its coefficients are reported, which for this estimand
    is the raw scale -- :func:`~cleverly.inference.influence.msm_coefficients` sets out
    why a coefficient vector has no single scale to map back with.  The score equation is
    indifferent to which of the two is used, since the residual rescales by the same
    factor, but ``m`` under a link is not: ``expit`` of a linear predictor is a
    probability, and a probability is not a scaled outcome.
    """
    return scaler.unscale_levels(np.column_stack([fit.arms[level] for level in arms]))


def _solve_tilt_mechanism(
    treatment: FloatArray, tilt: IPSISet, covariate: FloatArray, weights: FloatArray, tol: float
) -> MechanismFluctuation:
    """Solve the mechanism equation of a tilt: logistic on two levels, softmax on more.

    Two levels keep :func:`~cleverly.fluctuation.mechanism.solve_mechanism` on the second
    column, so the binary arrays are the ones the binary path produced before the softmax
    solver existed.
    """
    if tilt.n_arms == 2:
        return solve_mechanism(treatment, tilt.propensity[:, 1], covariate, weights, tol=tol)
    return solve_multinomial_mechanism(treatment, tilt.propensity, covariate, weights, tol=tol)


def _full_mechanism(propensity: FloatArray) -> FloatArray:
    """The ``(n, K)`` mechanism of a solver's result: ``(n,)`` is :math:`g(1 \\mid W)`."""
    g = np.asarray(propensity, dtype=float)
    return np.column_stack([1.0 - g, g]) if g.ndim == 1 else g


def _tilt_mechanism_score(
    treatment: FloatArray, tilt: IPSISet, covariate: FloatArray, weights: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """``(score, scale)`` of a tilt's mechanism equation at the tilt's own mechanism."""
    if tilt.n_arms == 2:
        return mechanism_score(treatment, tilt.propensity[:, 1], covariate, weights)
    return multinomial_mechanism_score(treatment, tilt.propensity, covariate, weights)


def solve_with_mechanism(
    data: CausalData,
    nuisance: NuisanceEstimates,
    group: TargetGroup,
    spec: TargetingSpec,
    *,
    bounds: tuple[float, float],
    nuisance_bound: float,
    scaled: FloatArray,
    weights: FloatArray,
    observed: BoolArray,
    max_outer: int = DEFAULT_MAX_OUTER,
    warn: bool = True,
    outcome_submodel: Callable[[NuisanceEstimates], Submodel] | None = None,
    mechanism_columns: Callable[[InitialFit, IPSISet], FloatArray] | None = None,
    stop: StopContext | None = None,
) -> tuple[Submodel, Fluctuation, NuisanceEstimates]:
    r"""Target ``Qbar`` and the treatment mechanism together, alternating until both settle.

    For a group whose parameter is defined *through* the mechanism -- today only ``ipsi``
    -- solving the outcome score equation leaves a second one, in the tangent space of
    the treatment mechanism, unsolved.  :mod:`cleverly.fluctuation.mechanism` derives it.
    Neither can be solved once and left: the mechanism covariate reads the targeted
    :math:`\bar Q^*` and the outcome covariate reads the targeted :math:`g^*`.

    The loop is coordinate ascent on one joint likelihood.  The outcome quasi-likelihood
    and :math:`P_n \log g_\epsilon(A \mid W)` are separate factors of the likelihood of
    :math:`(A, Y) \mid W`, and each step is the MLE within its own submodel holding the
    other fixed, so the joint value never decreases.  That is why the outcome
    fluctuation *continues* from the current :math:`\bar Q^*` rather than restarting from
    :math:`\bar Q^0`: restarting would break the monotonicity and with it the argument
    that this terminates.

    Returns the final submodel, the outcome fluctuation carrying the mechanism
    fluctuation on it, and a :class:`NuisanceEstimates` whose tilt has been re-evaluated
    at the targeted mechanism.  The caller uses that third value for the estimates and
    keeps the original for ``result.nuisance``, so the reported nuisances stay the ones
    that were actually fitted.

    ``outcome_submodel`` and ``mechanism_columns`` build the two covariates.  The defaults
    are the marginal ones.  A fit with baseline strata passes builders that return one
    block per stratum, ``I(S = s) H / P_n(S = s)``, for both equations.  Both losses then
    separate by stratum, so the coupled fixed point is the product of the stratum fixed
    points.

    Under a declared ``spec.stopping`` the outer exit judges the **outcome** equation by the
    rule ratio of its solve, ``spec.tol * fluctuation.rule_ratio`` standing where the relative
    score norm stood.  That ratio is current at the exit: the outcome solve is the last step
    of each round, at the pair the mechanism score is then restated at.  The mechanism
    equation keeps ``spec.tol``.  ``stop`` is the context the rule needs.
    """
    if outcome_submodel is None:

        def outcome_submodel(current: NuisanceEstimates) -> Submodel:
            return build_submodel(
                data, current, group, bounds=bounds, nuisance_bound=nuisance_bound
            )

    if mechanism_columns is None:

        def mechanism_columns(targeted: InitialFit, tilt: IPSISet) -> FloatArray:
            return mechanism_covariate(group, targeted, tilt)

    if nuisance.incremental is None:
        raise ValueError(
            f"group {group!r} targets the treatment mechanism, so the fit must carry the "
            "intervention that defines it; this NuisanceEstimates has none"
        )
    current = nuisance
    tilt = nuisance.incremental
    fit = nuisance.outcome
    submodel = outcome_submodel(current)
    fluctuation = solve_submodel(
        scaled, fit, submodel, weights, observed, spec, warn=warn, stop=stop, _coupled=True
    )
    trace: list[tuple[int, float, float, float]] = []
    rule_trace: list[float] = []
    mechanism: MechanismFluctuation | None = None
    previous: float | None = None

    for outer in range(1, max_outer + 1):
        covariate = mechanism_columns(fluctuation.targeted, tilt)
        mechanism = _solve_tilt_mechanism(data.treatment, tilt, covariate, weights, spec.tol)
        current = current.retilted(_full_mechanism(mechanism.propensity))
        assert current.incremental is not None
        tilt = current.incremental

        submodel = outcome_submodel(current)
        fluctuation = solve_submodel(
            scaled,
            fluctuation.targeted,
            submodel,
            weights,
            observed,
            spec,
            warn=False,
            stop=stop,
            _coupled=True,
        )
        # The mechanism covariate moved when Qbar did, so `mechanism.score` is now stale.
        # Re-evaluate it at the fluctuated pair before testing convergence: a loop that
        # tested the stale one would exit having solved the outcome equation and left the
        # mechanism equation open, which is precisely what the delta=1 identity catches.
        settled, scale = _tilt_mechanism_score(
            data.treatment, tilt, mechanism_columns(fluctuation.targeted, tilt), weights
        )
        mechanism = replace(mechanism, score=settled, score_scale=scale)
        joint = float(fluctuation.loglik) + float(mechanism.loglik or 0.0)
        settled_score = mechanism.relative_score
        trace.append((outer, fluctuation.relative_score_norm, settled_score, joint))
        if fluctuation.rule_ratio is not None:
            rule_trace.append(fluctuation.rule_ratio)
        outcome_entry = _outcome_ruler(
            spec, fluctuation.relative_score_norm, fluctuation.rule_ratio
        )
        if max(outcome_entry, settled_score) <= spec.tol:
            break
        # The alternation converges linearly, so the score falls by a roughly constant
        # factor each round until it reaches the fixed point of the coupled system and
        # stops moving. Iterating past that buys nothing: stop when a round no longer
        # improves the mechanism score materially, and let the *size* of what is left
        # decide whether it counts as a failure.
        if previous is not None and settled_score > _STALL_FACTOR * previous:
            break
        previous = settled_score

    assert mechanism is not None
    failure = mechanism.failure
    if failure is None and trace and trace[-1][2] > _UNSOLVED:
        # Reported, never raised, on the terms every other targeting failure is: a
        # sensitivity sweep that pushes a fit into bad territory must still return.
        failure = "max_iter_reached"
    mechanism = replace(
        mechanism, trace=tuple(trace), failure=failure, rule_trace=tuple(rule_trace)
    )
    return submodel, replace(fluctuation, mechanism=mechanism), current


@dataclass(frozen=True)
class ReductionSpec:
    """What a doubly-robust targeting step needs that the cached arrays cannot carry.

    A third sibling of :class:`TargetingSpec`, and the one place this module's
    estimator-free design bends.  Every other targeting step here is arithmetic on fitted
    predictions, so a serialised result can re-run it with nothing but its settings.  This
    one **refits learners inside the alternation** -- equations (9) and (10) are stated at
    starred :math:`Q_r^*` and :math:`g_r^*`, and ``drtmle``'s algorithm maps initial
    estimates of the outcome regression, the mechanism *and the reduced regressions* into
    estimates that satisfy them.  Holding the reductions at their initial fit would solve a
    different equation, and whether that one suffices is a question for a theorem rather
    than a matter of taste.

    So the learners arrive as a callable rather than as an import: this module stays free of
    :mod:`cleverly.learners` and of the estimator, and
    :class:`~cleverly.DRTMLE` supplies a closure over the ones it resolved.  What that
    costs is stated where a reader meets it -- a truncation curve on a doubly-robust fit
    costs a fit per point rather than a fraction of one.

    Attributes
    ----------
    refit:
        Takes a :class:`~cleverly.estimators._nuisance.NuisanceEstimates` carrying the
        *current* targeted regression and mechanism, and returns the reductions relative to
        them for the requested family names -- the production set, one per outer fold
        at the evaluation companion's rows (empty without a companion), and one per outer
        fold at that fold's foldwise slab (empty on a pooled fit). Unrequested fields
        are carried from the current set, so every return remains a complete ``ReducedSet``.
        It is handed a whole object rather than two
        arrays for the reason :func:`~cleverly.estimators.reduced.fit_reduced` takes one:
        ``folds`` is read off it, so it cannot be given a mechanism and a split that came
        from different constructions -- and the companion rides on the same object for the
        same reason.
    guard:
        Which extra equations are solved, in ``drtmle``'s vocabulary and **crossed** the way
        that package crosses it: ``"Q"`` guards against a misspecified outcome regression
        and adds equation (9), which fluctuates ``g``; ``"g"`` guards against a misspecified
        mechanism and adds equation (10), which fluctuates ``Qbar``.  An empty guard is a
        plain TMLE and never reaches here -- a fit that wants one carries no reductions at
        all, which is what makes it bit-for-bit the ordinary path rather than the ordinary
        path recovered by a loop that happens to exit early.
    """

    refit: Callable[
        [NuisanceEstimates, tuple[ReducedFamily, ...]],
        tuple[Any, tuple[Any, ...], tuple[Any, ...]],
    ]
    missing_refit: (
        Callable[
            [NuisanceEstimates, tuple[float, float], float],
            tuple[Any, tuple[Any, ...], tuple[Any, ...]],
        ]
        | None
    ) = None
    guard: tuple[str, ...] = ("Q", "g")
    #: Which route through the round the alternation takes -- see :data:`ReductionOrder`.
    #: It rides here rather than being a keyword of :func:`solve_with_reduction` because it
    #: is the *estimator's* declaration, exactly as ``guard`` is, and because that keeps
    #: :meth:`~cleverly.TMLE._solve_reduction` free of a setting only one subclass has.
    order: ReductionOrder = "drtmle"
    #: Active draw or held-retarget rule. The reduced set retains its fit vintage.
    treatment_policy: TreatmentPolicy | None = None


@dataclass(frozen=True)
class ObservationMechanismFluctuation:
    """Arm-specific logistic tilts of ``P(Delta=1 | A=a,W)``."""

    propensity: FloatArray
    epsilon: FloatArray
    score: FloatArray
    score_scale: FloatArray
    score_initial: FloatArray
    names: tuple[str, ...]
    converged: bool
    failure: str | None = None
    loglik: float = 0.0

    @property
    def relative_score(self) -> float:
        return relative_score(self.score, self.score_scale)


@dataclass(frozen=True)
class ReductionFluctuation:
    """Equation (10)'s fluctuation, and how the doubly-robust alternation went.

    The third sibling of :class:`~cleverly.fluctuation.mechanism.MechanismFluctuation` and
    :class:`ProjectionFluctuation`, and closest to the first: both are halves of a targeting
    step that has more than one, and both are carried on the outcome fluctuation solved
    beside them.  Equation (9)'s half is a ``MechanismFluctuation`` and lives in
    ``Fluctuation.mechanism``, exactly where ``ipsi`` puts its own, so
    :func:`~cleverly.validation.score_check` reports it with no changes.

    Attributes
    ----------
    bounds:
        The mechanism truncation the two extra covariates divided by.  On record because the
        influence curve is built from these same quantities and must divide by the same
        thing -- a curve reconstructed at a different bound would be a curve for an
        estimator nobody ran.
    reduced:
        The reduced-dimension regressions the equations were finally solved against --
        refitted against the targeted pair, so **not** the ones on
        ``result.nuisance.reduced``, which stay the initial fit exactly as
        ``result.nuisance.propensity`` stays the initial mechanism.  The influence curve
        reads these.
    guard:
        Which extra equations this fluctuation solved, in ``ReductionSpec.guard``'s
        vocabulary, carried on the record because it is also **which correction the
        reported curve subtracts** -- :func:`~cleverly.estimators.tmle.correction_parts`
        reads it off here, so a fit reloaded from disk selects the same terms its
        estimator did.  It was on this record and read by the validation layer alone while
        the curve subtracted both, violating the partial-guard correction invariant.
    epsilon, score, score_scale, score_initial, names:
        Equation (10)'s fluctuation, reported on the same footing as the outcome
        fluctuation's so the two can sit in one table.  ``epsilon`` is the **last round's**
        step and not a running total, exactly as the outcome fluctuation's is in every
        alternation here -- so it is near zero at any converged fixed point and is a poor
        thing to assert "the equation did something" against.  ``score_initial`` is the
        exception and is the **first** round's: a "before" taken from the exiting round
        would be zero for the same reason and would say nothing about what was solved.
    trace:
        One ``(outer, outcome score, reduced score, mechanism score, objective)`` row per
        round and a final closing row when applicable. The progress diagnostic adds the
        last outcome solve's weighted quasi-log-likelihood (linear fits use minus half
        the weighted residual sum of squares) to the fitted mechanism terms. Each term
        uses its own fitting rows and weights. The missing-outcome loop includes both
        treatment and observation mechanisms and has no closing pass.
    """

    reduced: ReducedSet | MissingOutcomeReducedSet
    guard: tuple[str, ...]
    bounds: tuple[float, float]
    epsilon: FloatArray
    score: FloatArray
    score_scale: FloatArray
    score_initial: FloatArray
    names: tuple[str, ...] = ()
    trace: tuple[tuple[int, float, float, float, float], ...] = field(default_factory=tuple)
    #: How many rounds of the alternation ran -- the rounds that **refitted**.  The trace
    #: carries one further row when there is a closing pass, which refits nothing. This is what
    #: "did the loop terminate on its own" means and what the outer cap is compared against.
    rounds: int = 0
    #: The cap :attr:`rounds` was compared against.  On the record because the sentence
    #: "this fit ran to the outer cap" is not checkable without it, and because a study that
    #: publishes its alternation settings has no other way to read the value that actually
    #: applied.  The registered DR-TMLE manifest published ``max_iter: 100`` while the
    #: alternation ran at a hard-coded 50, which is the failure this field closes:
    #: ``max_iter`` is the *inner* Newton cap and was never the loop's.
    max_outer: int = 0
    converged: bool = True
    failure: str | None = None
    #: Which of the loop's three exits fired.  **Not** a restatement of :attr:`failure`, and
    #: the two disagree in both directions: ``failure`` is set from the *closing pass's*
    #: scores against :data:`_UNSOLVED`, and from the cap only when the closing pass also
    #: misses ``spec.tol`` (:func:`_capped_failure`).  So a fit that ran out of rounds and
    #: then closed at the tolerance reports ``None``, while one that stalled at round three
    #: with a bad score reports ``"max_iter_reached"`` -- a name that on its own would have a
    #: reader believe the cap was reached.  Which exit fired is a fact about the loop, it is
    #: recoverable from nowhere else on this record, and it is what a claim of the form "such
    #: a fit runs to the outer cap" has to be checked against.
    exit_reason: ReductionExit = "tolerance"
    #: Whether the closing pass's mechanism stage stopped on its step cap rather than on
    #: ``spec.tol``.  Equation (9)'s covariate reads the very mechanism it tilts, so each
    #: solve leaves a residual at the post-tilt covariate that iterating shrinks without
    #: removing; the cap binding is an expected outcome of that rather than a fault.  It is
    #: on the record so that a reader can see the stage stopped counting rather than infer
    #: from :attr:`closing` that it converged.
    closing_capped: bool = False
    #: How many rounds' equation-(10) solves reported a failure of their own. The historical
    #: name is narrower than the count: it includes a singular Hessian *and* a solve that
    #: stopped at working precision just above its inner relative tolerance. Both occur
    #: because :math:`g_{r,2}` vanishes where the mechanism is right, making the covariate
    #: small; the final statistical score check decides whether that numerical difficulty
    #: matters. It is reported so a reader can see the equation was hard rather than infer
    #: it from the round count.
    ill_conditioned: int = 0
    #: How many solves the closing pass took.  It re-solves all three equations at the
    #: reductions this record carries, which the alternation itself never does -- it solves
    #: at one refit and reports at another.  Zero would mean the pass did not run.
    closing: int = 0
    #: The whole targeted collection at an independent draw's rows, one copy per outer fold,
    #: or ``None`` for every fit that declared no ``evaluation=``.  What
    #: :math:`P_0\hat D` is integrated from, and the reason it lives *here* rather than on
    #: the nuisances is the reason :attr:`reduced` does: these are the arrays the reported
    #: curve is built from, and ``result.nuisance`` deliberately keeps describing the models
    #: that were fitted.  See :class:`~cleverly.estimators._nuisance.CompanionEstimates`.
    evaluation: CompanionEstimates | None = None
    observation: ObservationMechanismFluctuation | None = None
    missingness_bound: float | None = None
    #: Under a declared stopping rule, one ``(ratio the exit read, ratio the outcome solve
    #: reported)`` pair per :attr:`trace` row.  The first is the rule ratio of the outcome
    #: equation at the pair the round exited at (``_restated_outcome_score``, or the
    #: restated scores of the missing-outcome loop); the second is the solver's own, at the
    #: pair it solved at.  They differ where the round moved the fit after the solve.  The
    #: closing row holds the ratio of the closing record.  Empty under ``"relative"``.
    rule_trace: tuple[tuple[float, float], ...] = ()
    #: Under a declared stopping rule, the thresholds of :attr:`score`'s columns, in the
    #: outcome's units, at the pair the record holds.  The closing joint solve (complete data)
    #: and the stacked outcome solve (missing outcome) stop by the rule over these columns
    #: too, so :func:`~cleverly.validation.score_check` judges the ``(reduced)`` row by
    #: :attr:`rule_ratio`.  ``None`` under ``"relative"``.
    thresholds: FloatArray | None = None
    #: The largest of :attr:`score`'s columns over its threshold, beside :attr:`thresholds`.
    #: ``None`` under ``"relative"``.
    rule_ratio: float | None = None
    treatment_policy: TreatmentPolicy | None = None
    entry_audit: tuple[EntryAudit, ...] = ()
    treatment_audit: tuple[dict[str, object], ...] = ()
    #: Step, equation, integrated score gain and Bernoulli gain for each refinement.
    outcome_refinements: tuple[tuple[str, str, float, float], ...] = ()
    evaluation_failure: dict[str, object] | None = None

    @property
    def relative_score(self) -> float:
        """Equation (10)'s largest score component relative to its possible magnitude."""
        return relative_score(self.score, self.score_scale)

    @property
    def n_outer(self) -> int:
        """The refitting rounds, not counting the closing pass's row in :attr:`trace`."""
        return self.rounds

    def coefficients(self) -> dict[str, float]:
        return dict(zip(self.names, np.asarray(self.epsilon).tolist(), strict=True))


def needs_reduction(nuisance: NuisanceEstimates, group: TargetGroup) -> bool:
    """Whether this fit's targeting has extra score equations to solve beside the outcome's.

    A property of the *nuisances* rather than of the group, and it has to be: the group is
    still ``"mean"`` -- the report is still ``ey1``, ``ey0`` and ``ate``, a different
    estimator behind the same parameters exactly as :class:`~cleverly.CTMLE` is -- so a
    predicate keyed on the group name alone would divert every ordinary fit in the package.

    A difference-scale projection fitted by :class:`~cleverly.DRTMLE` carries the weighted
    set (one regression per arm and basis term), and its group is ``"effect_modification"``:
    equation (8) is then the projection's own score along :math:`\varphi(V) s(A)/g`, and (9)
    and (10) are solved along ``p`` columns per arm (P1 PR 3).
    """
    if nuisance.reduced is None:
        return False
    if group == "effect_modification":
        return isinstance(nuisance.reduced, ReducedSet) and nuisance.reduced.n_terms is not None
    return group == "mean"


@dataclass(frozen=True)
class StratumBlocks:
    r"""The stratum form of every score equation of a fit with baseline strata.

    A covariate column ``H`` becomes one block ``I(S = s) H / P_n(S = s)`` per stratum,
    stratum-major (:func:`~cleverly.fluctuation.submodel.stratify_columns`).  The doubly
    robust alternation applies it to every covariate it solves or scores along, and to the
    covariates of the evaluation companion's rows with those rows' own strata.  The
    probabilities are the fitting sample's, so a companion row in stratum ``s`` moves by
    stratum ``s``'s coefficient.

    Parameters
    ----------
    strata : IntArray
        The stratum code of each fitting row.
    probabilities : tuple of float
        ``P_n(S = s)`` for each code, under the fit's weights.
    labels : tuple of str
        The stratum labels, for the column names.
    companion_strata : IntArray or None
        The fit's stratum code of each companion row, or ``None`` without a companion.
    """

    strata: IntArray
    probabilities: tuple[float, ...]
    labels: tuple[str, ...]
    companion_strata: IntArray | None = None

    def _codes(self, companion: bool) -> IntArray:
        if not companion:
            return self.strata
        if self.companion_strata is None:
            raise ValueError("these blocks have no companion strata")
        return self.companion_strata

    def columns(self, matrix: FloatArray, *, companion: bool = False) -> FloatArray:
        """``(n, k S)``: each column of ``matrix`` as one block per stratum."""
        return stratify_columns(matrix, self._codes(companion), self.probabilities)

    def submodel(self, submodel: Submodel, *, companion: bool = False) -> Submodel:
        """``submodel`` with each column as one block per stratum."""
        return stratify(
            [submodel] * len(self.probabilities),
            self._codes(companion),
            self.probabilities,
            self.labels,
        )


def stratum_blocks(data: CausalData, nuisance: NuisanceEstimates) -> StratumBlocks | None:
    """The stratum blocks of a fit, or ``None`` without baseline strata.

    Parameters
    ----------
    data : CausalData
        The data of the fit.
    nuisance : NuisanceEstimates
        Its nuisances.  An evaluation companion contributes its rows' strata.

    Returns
    -------
    StratumBlocks or None
        The blocks, or ``None`` when ``data`` has no baseline strata.
    """
    if data.strata is None:
        return None
    companion = nuisance.companion
    return StratumBlocks(
        strata=data.strata,
        probabilities=tuple(stratum_probabilities(data)),
        labels=tuple(data.stratum_label(code) for code in range(data.n_strata)),
        companion_strata=(
            None if companion is None else companion_stratum_codes(data, companion.data)
        ),
    )


def _blocked(
    blocks: StratumBlocks | None, submodel: Submodel, *, companion: bool = False
) -> Submodel:
    """``submodel`` in stratum form, or unchanged without strata."""
    return submodel if blocks is None else blocks.submodel(submodel, companion=companion)


def _blocked_columns(
    blocks: StratumBlocks | None, matrix: FloatArray, *, companion: bool = False
) -> FloatArray:
    """``matrix`` in stratum form, or unchanged without strata."""
    return matrix if blocks is None else blocks.columns(matrix, companion=companion)


@dataclass
class _Companion:
    r"""The fit's nuisances at the evaluation rows, moved in lockstep with the fitted ones.

    The remainder diagnostic needs :math:`P_0\hat D`, and a curve is a function of
    :math:`(W, A, Y)`: it has to be *evaluated* somewhere the fit did not look.  The primary
    and reduced regressions at those rows come from the same fitted models
    (:func:`~cleverly.estimators._nuisance.cross_fit_companion`); what this class does is
    the other half, which is that :math:`\bar Q^*` and :math:`g^*` there are the same
    **step sequence** applied to a **different covariate**.

    So every array here travels as a ``(fit, submodel)`` or ``(base, covariate)`` carry pair
    through the very solvers the production arrays go through -- see
    :data:`~cleverly.fluctuation.iterative.CarryItem`.  Rebuilding the endpoint afterwards
    from ``(initial, epsilon)`` is what
    :attr:`~cleverly.fluctuation.iterative.Fluctuation.carried` exists to refuse: the
    outcome solve applies its tilt once per Newton step and shrinks after each, and
    :func:`~cleverly.fluctuation.mechanism.solve_bounded_mechanism` clips, so a net offset
    recovers the endpoint only on a fit where nothing touched a bound.

    Mutable, unlike everything else in this module, and deliberately: it is the one piece of
    the alternation that is *carried* rather than solved for, so it is updated in place at
    each step exactly as ``inner_q`` and ``inner_g`` are rebound.  It never leaves this
    module except as the record on
    :attr:`ReductionFluctuation.evaluation`.
    """

    data: CausalData
    outcome: tuple[InitialFit, ...]
    mechanism: tuple[FloatArray, ...]
    reduced: tuple[ReducedSet, ...]
    scaler: OutcomeScaler
    arms: tuple[float, ...]
    fold_sizes: tuple[int, ...]
    #: The fit's stratum blocks, applied at the companion rows with their own strata.
    blocks: StratumBlocks | None = None
    #: ``True`` for the foldwise slabs, whose rows are the fitting rows: their blocks are the
    #: fit's own strata rather than a companion's.
    fitting_rows: bool = False
    #: The fit's projection, which a foldwise slab over the fitting rows reads for its own
    #: equation (8) covariate (P1 PR 3). ``None`` at evaluation rows: a projection takes no
    #: evaluation companion.
    effect_modification: Any = None

    @classmethod
    def of(
        cls,
        nuisance: NuisanceEstimates,
        companion: CompanionEstimates,
        blocks: StratumBlocks | None = None,
    ) -> _Companion:
        """The state at the initial fits, before any equation has been solved."""
        return cls(
            data=companion.data,
            outcome=tuple(companion.outcome),
            mechanism=tuple(
                each.arm(nuisance.arms[1]) if len(nuisance.arms) == 2 else each.values
                for each in companion.propensity
            ),
            reduced=tuple(companion.reduced),
            scaler=nuisance.scaler,
            arms=nuisance.arms,
            fold_sizes=tuple(companion.fold_sizes),
            blocks=blocks,
        )

    @classmethod
    def slabs_of(
        cls,
        data: CausalData,
        nuisance: NuisanceEstimates,
        blocks: StratumBlocks | None = None,
    ) -> _Companion | None:
        """The foldwise slabs as a companion over the fitting rows, or ``None`` when pooled.

        Slab ``k`` is :attr:`~cleverly.estimators._nuisance.NuisanceEstimates.inner` entry
        ``k``: primary arrays from models that never saw fold ``k``, with fold ``k``'s
        reduced regressions at every row.  Moving it with this class's carries tilts it along
        **its own** covariate at the pooled ``epsilon``.  Carried along the production
        covariate instead, each row ``j`` would be tilted by fold ``fold(j)``'s reduced
        regressions, which trained on fold ``k``, and fold ``k``'s data would reach its own
        reduced regressions at the next refit.
        """
        inner = nuisance.inner
        if inner is None:
            return None
        if len(inner.reduced) != inner.n_folds:
            raise ValueError(
                "the foldwise slabs carry no reduced regressions; fit_reduced fills them at "
                "the initial fit, and a slab without them has no covariate of its own"
            )
        return cls(
            data=data,
            outcome=tuple(inner.outcome),
            mechanism=tuple(
                each.arm(nuisance.arms[1]) if len(nuisance.arms) == 2 else each.values
                for each in inner.propensity
            ),
            reduced=tuple(inner.reduced),
            scaler=nuisance.scaler,
            arms=nuisance.arms,
            fold_sizes=tuple(
                int(size)
                for size in np.bincount(
                    np.asarray(nuisance.folds.assignment), minlength=inner.n_folds
                )
            ),
            blocks=blocks,
            fitting_rows=True,
            effect_modification=nuisance.effect_modification,
        )

    @property
    def n_folds(self) -> int:
        return len(self.outcome)

    def nuisance(self, fold: int) -> NuisanceEstimates:
        """Fold ``fold``'s current state as a :class:`NuisanceEstimates`, for the builders.

        Built rather than stored so that every clever covariate at the companion rows comes
        out of :func:`build_submodel` verbatim.  A second expression of ``1_a/g^*`` written
        for the companion is exactly the kind of duplicate this variant has been caught by.
        """
        return NuisanceEstimates(
            propensity=_propensity_from(self.mechanism[fold], self.arms),
            outcome=self.outcome[fold],
            scaler=self.scaler,
            folds=Folds.single(self.outcome[fold].n),
            reduced=self.reduced[fold] if self.reduced else None,
            effect_modification=self.effect_modification,
        )

    def outcome_carry(
        self, group: TargetGroup, bounds: tuple[float, float], nuisance_bound: float
    ) -> tuple[CarryItem, ...]:
        """Equation (8)'s carry: each fold's regression beside its own clever covariate."""
        return tuple(
            (
                self.outcome[fold],
                _blocked(
                    self.blocks,
                    build_submodel(
                        self.data,
                        self.nuisance(fold),
                        group,
                        bounds=bounds,
                        nuisance_bound=nuisance_bound,
                    ),
                    companion=not self.fitting_rows,
                ),
            )
            for fold in range(self.n_folds)
        )

    def extra_carry(self, bounds: tuple[float, float]) -> tuple[CarryItem, ...]:
        """Equation (10)'s carry, at each fold's own reductions."""
        return tuple(
            (
                self.outcome[fold],
                _blocked(
                    self.blocks,
                    reduced_outcome_submodel(
                        self.data.treatment,
                        self.reduced[fold],
                        bounds=bounds,
                        propensity=self.mechanism[fold],
                    ),
                    companion=not self.fitting_rows,
                ),
            )
            for fold in range(self.n_folds)
        )

    def joint_carry(
        self, group: TargetGroup, bounds: tuple[float, float], nuisance_bound: float
    ) -> tuple[CarryItem, ...]:
        """The closing pass's four-column carry, stacked exactly as the fitted one is."""
        outcome = self._pairs(self.outcome_carry(group, bounds, nuisance_bound))
        extra = self._pairs(self.extra_carry(bounds))
        return tuple(
            (fit, _stacked(first, second))
            for (fit, first), (_, second) in zip(outcome, extra, strict=True)
        )

    @staticmethod
    def _pairs(items: Sequence[CarryItem]) -> list[tuple[InitialFit, Submodel]]:
        """The carry items as pairs, which everything this class builds already is."""
        return [item for item in items if isinstance(item, tuple)]

    def mechanism_carry(self, bounds: tuple[float, float]) -> tuple[MechanismCarry, ...]:
        """Equation (9)'s carry: each fold's mechanism beside its own ``Q_r/g^*``."""
        return tuple(
            (
                self.mechanism[fold],
                _blocked_columns(
                    self.blocks,
                    reduced_mechanism_covariate(
                        self.reduced[fold], self.mechanism[fold], bounds=bounds
                    ),
                    companion=not self.fitting_rows,
                ),
            )
            for fold in range(self.n_folds)
        )

    def take_outcome(self, carried: Sequence[InitialFit]) -> None:
        self.outcome = tuple(carried)

    def take_mechanism(self, carried: Sequence[FloatArray]) -> None:
        self.mechanism = tuple(carried)

    def take_partial(self, sets: Sequence[ReducedSet], names: Sequence[str]) -> None:
        """Replace only ``names`` of each fold's set -- the paper order's two-vintage refit."""
        self.reduced = tuple(
            replace(current, **{name: getattr(fresh, name) for name in names})
            for current, fresh in zip(self.reduced, sets, strict=True)
        )

    def record(self) -> CompanionEstimates:
        """The state as a :class:`CompanionEstimates`, for the fit to carry away."""
        return CompanionEstimates(
            data=self.data,
            outcome=self.outcome,
            propensity=tuple(_propensity_from(values, self.arms) for values in self.mechanism),
            fold_sizes=self.fold_sizes,
            reduced=self.reduced,
        )


def _outcome_items(
    tx: Transaction,
    spec: TargetingSpec,
    carrier: _Companion | None,
    group: TargetGroup,
    bounds: tuple[float, float],
    nuisance_bound: float,
) -> tuple[CarryItem, ...]:
    """Build only this population's outcome design, before passing it to the solver."""
    if carrier is None:
        return ()

    def items(current: _Companion) -> tuple[CarryItem, ...]:
        if tx.equation == "(8)":
            return current.outcome_carry(group, bounds, nuisance_bound)
        if tx.equation == "(10)":
            return current.extra_carry(bounds)
        return current.joint_carry(group, bounds, nuisance_bound)

    result: list[CarryItem] = []
    for k in range(carrier.n_folds):
        rows = (
            training_mask(tx.data, tx.folds, k)
            if carrier.fitting_rows
            else population_mask(carrier.data)
        )

        # Full-size inputs keep the projection and stratum layout. Substitute
        # inert padding *before* any arithmetic on a non-required row.
        def padded(x: FloatArray, fill: float, mask: BoolArray = rows) -> FloatArray:
            if mask.all():
                return x
            out = np.full_like(x, fill)
            out[mask] = x[mask]
            return out

        try:
            reduced = carrier.reduced[k]
            local = replace(
                carrier,
                outcome=(carrier.outcome[k].map_arms(partial(padded, fill=0.5)),),
                mechanism=(padded(carrier.mechanism[k], 0.5),),
                reduced=(
                    replace(
                        reduced,
                        qr=padded(reduced.qr, 0.0),
                        gr1=padded(reduced.gr1, 0.5),
                        gr2=padded(
                            reduced.gr2, np.nan if reduced.reduction == "bivariate" else 0.0
                        ),
                    ),
                ),
            )
            ((fit, design),) = _Companion._pairs(items(local))
            # Explicit carry pairs bypass the solver's default fitting columns.
            # The coefficient is shared, but each fold supplies its own design.
            along, _ = fitting_form(
                design,
                carrier.data.weights,
                target_weights=spec.target_weights and spec.fluctuation != "linear",
            )
            if not all(
                np.isfinite(x[rows]).all()
                for x in (fit.observed, *fit.arms.values(), along.observed, *along.arms.values())
            ):
                raise ValueError("nonfinite outcome carry design or offset")
            if not rows.all():
                along = along.map_arms(partial(padded, fill=0.0))
            result.append((fit, along))
        except (ValueError, ArithmeticError, IndexError) as exc:
            if carrier.fitting_rows:
                raise TreatmentFailure(str(exc), "carry", population="training", fold=k) from exc
            tx.discard({"reason": str(exc), "stage": "carry", "fold": k})
            return ()
    return tuple(result)


def _split_carried(
    carried: Sequence[Any], inner: tuple[Any, ...] | None
) -> tuple[tuple[Any, ...] | None, tuple[Any, ...]]:
    """The foldwise slabs' carried arrays and the companion's, in the order passed.

    One place splits them, so that a solve which passes both cannot be read back as though
    the companion's arrays were the foldwise slabs -- which every array here would survive,
    since both are the same type and the same length.
    """
    if inner is None:
        return None, tuple(carried)
    return tuple(carried[: len(inner)]), tuple(carried[len(inner) :])


def _combine(inner: tuple[Any, ...] | None, companion: tuple[Any, ...]) -> tuple[Any, ...]:
    """What goes in as ``carry``: the foldwise slabs first, then the companion's."""
    return tuple(() if inner is None else inner) + companion


def _solve_reduced_mechanism(
    response: FloatArray,
    propensity: FloatArray,
    reduced: ReducedSet,
    weights: FloatArray,
    arms: tuple[float, ...],
    *,
    bounds: tuple[float, float],
    tol: float,
    carry: Sequence[MechanismCarry] = (),
    blocks: StratumBlocks | None = None,
    tx: Transaction | None = None,
) -> MechanismFluctuation:
    """Solve equation (9), retaining the exact binary route and looping at K arms.

    ``response`` is ``1(A = a_1)`` for the two-arm complement form and the arm codes
    themselves otherwise -- the two solvers take different things, and
    ``solve_with_reduction`` builds it on the same test this branches on.  The test is the
    carrier rule: the mechanism is one column exactly when the complement form applies.
    With baseline strata each arm's covariate is one block per stratum.
    """
    covariate = _blocked_columns(
        blocks, reduced_mechanism_covariate(reduced, propensity, bounds=bounds)
    )
    if tx is not None and tx.missing is not None:
        return tx.missing.solve(tx, response, propensity, covariate, tol)
    if np.asarray(propensity).ndim == 1:
        return solve_bounded_mechanism(
            response, propensity, covariate, weights, bounds=bounds, tol=tol, carry=carry
        )
    return solve_armwise_bounded_mechanism(
        response,
        propensity,
        covariate,
        weights,
        arms,
        bounds=bounds,
        tol=tol,
        carry=carry,
    )


def _reduced_mechanism_score(
    response: FloatArray,
    propensity: FloatArray,
    reduced: ReducedSet,
    weights: FloatArray,
    arms: tuple[float, ...],
    *,
    bounds: tuple[float, float],
    blocks: StratumBlocks | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Re-evaluate equation (9) at the current mechanism, ``response`` as above."""
    covariate = _blocked_columns(
        blocks, reduced_mechanism_covariate(reduced, propensity, bounds=bounds)
    )
    if np.asarray(propensity).ndim == 1:
        return mechanism_score(response, propensity, covariate, weights)
    return armwise_mechanism_score(response, propensity, covariate, weights, arms)


def _reduction_objective(*terms: float | None) -> float:
    """Add the required endpoint terms, accepting zero and rejecting incomplete sums."""
    total = 0.0
    for term in terms:
        if term is None or not np.isfinite(term):
            raise ValueError("missing or nonfinite reduction objective component")
        total += float(term)
    if not np.isfinite(total):
        raise ValueError("nonfinite reduction objective")
    return total


def _solve_reduction_outcome(
    scaled: FloatArray,
    initial: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    observed: BoolArray,
    spec: TargetingSpec,
    *,
    warn: bool,
    carry: Sequence[CarryItem] = (),
    stop: StopContext | None = None,
    transaction: Transaction | None = None,
    slabs: _Companion | None = None,
    companion: _Companion | None = None,
) -> Fluctuation:
    """Evaluate the returned iterate before refits or score restatement change the design."""
    fit = solve_submodel(
        scaled,
        initial,
        submodel,
        weights,
        observed,
        spec,
        warn=warn,
        carry=carry,
        stop=stop,
        _coupled=True,
    )
    if transaction is not None:
        fit = transaction.outcome(fit, slabs, companion, priced=False)
        if fit.refinement_gains is not None:
            transaction.refinements.append(
                (transaction.step, transaction.equation, *fit.refinement_gains)
            )
        if fit.loglik is None or not np.isfinite(fit.loglik):
            # Linear least squares has no logistic objective. The unbounded Newton
            # solver also leaves its NaN sentinel on its zero-design/zero-mass
            # shortcut. Check the exact fitting form before pricing that endpoint.
            skipped = fit.method == "linear"
            if fit.method == "iterative" and spec.step_bound is None and not fit.epsilon.any():
                design, mass = fitting_form(submodel, weights, target_weights=spec.target_weights)
                rows = np.asarray(observed, dtype=bool)
                if _coupled_newton(spec):
                    skipped = (
                        not design.observed[rows & (mass > 0)].any()
                        and not submodel.observed[rows & (weights > 0)].any()
                        and not fit.score.any()
                    )
                else:
                    skipped = np.allclose(design.observed[rows], 0.0) or not mass[rows].any()
            if not skipped or fit.loglik is None or not np.isnan(fit.loglik):
                raise TreatmentFailure("missing or nonfinite outcome objective", "objective")

    return replace(fit, loglik=_outcome_objective(fit, scaled, submodel, weights, observed, spec))


def _outcome_objective(
    fit: Fluctuation,
    scaled: FloatArray,
    submodel: Submodel,
    weights: FloatArray,
    observed: BoolArray,
    spec: TargetingSpec,
) -> float:
    # Linear least squares respects a submodel's fitting form but skips weighted_form.
    linear = fit.method == "linear"
    _, fit_weights = fitting_form(
        submodel, weights, target_weights=spec.target_weights and not linear
    )
    mask = np.asarray(observed, dtype=bool) & (weights > 0)
    y = np.asarray(scaled, dtype=float)[mask]
    q = np.asarray(fit.targeted.observed, dtype=float)[mask]
    w = np.asarray(fit_weights, dtype=float)[mask]
    if not all(np.all(np.isfinite(v)) for v in (y, q, w)) or np.any(w < 0):
        raise ValueError("invalid reduction outcome response, predictions or fitting weights")
    objective = -0.5 * float(np.sum(w * (y - q) ** 2)) if linear else quasi_loglik(y, q, w)
    return _reduction_objective(objective)


def solve_with_reduction(
    data: CausalData,
    nuisance: NuisanceEstimates,
    group: TargetGroup,
    spec: TargetingSpec,
    *,
    reduction: ReductionSpec,
    bounds: tuple[float, float],
    nuisance_bound: float,
    scaled: FloatArray,
    weights: FloatArray,
    observed: BoolArray,
    max_outer: int = DEFAULT_MAX_OUTER,
    warn: bool = True,
    blocks: StratumBlocks | None = None,
    stop: StopContext | None = None,
) -> tuple[Submodel, Fluctuation]:
    r"""Solve the outcome equation and the two extra ones together, alternating until all settle.

    A plain TMLE solves equation (8) and stops.  Doubly-robust inference (van der Laan 2014;
    Benkeser, Carone, van der Laan & Gilbert 2017) adds

    .. math::

        (9)  \quad & P_n[\, Q_r(a, W)/g^*(a|W)\,\{1_a - g^*(a|W)\}\,] = 0 \\
        (10) \quad & P_n[\, 1_a\,g_{r,2}(a|W)/g_{r,1}(a|W)\,\{Y - \bar Q^*(a, W)\}\,] = 0

    Equation (10) is the default univariate form.  With ``reduction="bivariate"``, its
    covariate is :math:`1_a(g_r-g^*)/(g^*g_r)`, where
    :math:`g_r=P(A=a\mid\hat{\bar Q}_a,\hat g_a)`.

    and none of the three can be solved once and left: (9) fluctuates :math:`g` along a
    covariate reading the very :math:`g^*` it moves, (8) and (10) fluctuate :math:`\bar Q`
    along covariates reading :math:`g^*` and the reductions, and the reductions are
    themselves regressions *on* the current pair.

    .. code-block:: text

        prime:  Qbar* <- fluctuation of Qbar^0 along 1_a/g          (equation 8)
        repeat:
            if "Q" in guard:  g* <- logistic tilt along Qr/g*       (equation 9)
            if "g" in guard:  refit gr1/gr2 at (Qbar*, g*)
            if "g" in guard:  Qbar* <- fluctuate along H2           (equation 10)
            Qbar* <- fluctuate along 1_a/g*                         (equation 8)
            if "Q" in guard:  refit Qr at (Qbar*, g*)
            re-evaluate all three scores at the pair the round exits at

    **That is one of two routes to the same stated exit, and the other is the working
    paper's own.**  ``reduction.order`` selects between them -- see :data:`ReductionOrder`.
    The paper's step 7 states its termination as the three empirical means being
    approximately zero, so its six-step order is one way of reaching a fixed point rather
    than something Theorem 1 assumes about the collection returned; ``"benkeser"`` implements
    it beside this one so that *whether the two reach the same fixed point on real data* is
    a run rather than an argument. What the second route
    does **not** get is a second stopping rule, a second stall test or a second closing pass:
    it shares all three, because the question is the route and a comparison in which two
    things differ answers nothing.

    **Each outcome step continues from the preceding endpoint.** The progress
    diagnostic uses the last outcome update in the round and adds the current
    mechanism term when guard Q is active. Clipping retains pinned rows in the
    score even where their fitted probabilities cannot move. Fitting weights can
    change, and armwise binary factors need not define a single categorical law.
    The diagnostic can decrease. The outer cap guarantees termination.

    **A stall describes progress.** Tolerance takes precedence. After round one
    the loop stalls if the increase over the preceding objective is at most
    ``spec.tol * (1 + abs(current objective))`` and the worst score exceeds
    95 percent of its previous best, using each equation's declared ruler.
    Closing adds a separate trace row and leaves the outer exit unchanged.
    Judge convergence from the scores at the returned state and check the fit
    with :func:`~cleverly.validation.score_check`. The missing-outcome loop
    tests tolerance and has a cap without a stall test or closing pass.

    **Equations (8) and (10) are solved one after the other rather than as one wider
    submodel**, which is ``drtmle``'s ``Qsteps = 2`` -- backfitting, "found to be more
    stable in simulations".  It is also what keeps a ``Submodel`` column belonging to one
    arm, which :mod:`cleverly.sensitivity.omitted_variable` reads.

    **Every score in sight goes stale, and the convergence test is taken after the round
    rather than during it.**  The mechanism covariate reads :math:`\bar Q^*`, which the two
    outcome steps then move; equation (10)'s covariate is fixed within a round but its
    residual is not, since equation (8) fluctuates :math:`\bar Q` afterwards.  A loop
    testing the scores where they were solved would exit having solved one equation and
    left another open -- the failure :func:`~cleverly.fluctuation.mechanism.mechanism_score`
    exists for, here three times over.

    **The loop is followed by a closing pass, and it is not an optimisation.**  Every round
    solves equation (10) at that round's *first* refit of the reductions and equation (9) at
    the *previous* round's second, then refits again before the record is built --
    ``drtmle``'s ordering, kept.  So neither extra equation is solved at the arrays the
    reported curve is built from, and that curve's empirical mean is zero only insofar as
    the loop converged.  Mean zero is what makes the estimator asymptotically linear with
    the curve it reports: on a 800-row fit stopped after one round the largest reported
    curve mean was ``3.7e-3`` against a standard error of ``0.105``.
    :func:`_close_at_frozen_reductions` re-solves all three at the reductions the record
    carries, which brings that to ``5.8e-7``, and moves a converged fit's ``psi`` and
    standard error by nothing.

    **Equation (10)'s solve is numerically delicate on exactly the fits anybody wants, and
    that is structural.** Its covariate is :math:`g_{r,2}/g_{r,1}` in the univariate construction
    and :math:`(g_r-g)/(g g_r)` in the bivariate one.  Either numerator vanishes exactly
    where the mechanism is right -- so on a fit whose :math:`\hat g` is nearly right
    that covariate is nearly zero: observed at ``mean|h| = 1e-3``, ``|epsilon|`` reaching 280
    and a singular Hessian in a third of the rounds on one unseeded draw.  A fit that never
    gets past it exits at ``max_outer`` and reports ``failure = "max_iter_reached"``.
    ``drtmle``'s default sidesteps the question by capping at three iterations
    (``maxIter = 3``). The registered comparison runs it at ``maxIter = 100`` with
    ``tolIC = 1e-8``, and there R stops at its tolerance or at the cap.
    :attr:`ReductionFluctuation.ill_conditioned` retains its historical
    name but counts any failed equation-(10) inner solve, including a full-rank solve that
    stops at working precision just above its relative tolerance. The final score check is
    what says whether that numerical event matters.

    **Swept twice over the same 96 non-cross-fitted fits** -- four processes by two sizes by
    twelve seeds, first under the former relative-score criterion and then under the one in
    force. The first sweep replaced a six-fit claim that had stood here
    ("converged in 15 to 45 rounds", one process) and found the loop mostly *stalling*: 2 of
    96 reached the tolerance, 86 stalled, 8 ran out of rounds.  **The second inverts it: 87
    reached the tolerance, 8 stalled and 1 ran out of rounds**, at a median of 4 to 9 rounds
    against 12 to 24, and the whole sweep costs a seventh of what it did.  Nothing about the
    iteration changed between them -- what changed is which ruler the exit test uses, which is
    :func:`_negligible_bar`'s, and the honest reading is that the loop was reaching its fixed
    point all along and being told it had not.  The conditioning survives at a third of the
    rate and keeps its shape: worst on ``linear``, 3 of 12 draws at each size against 0 of 12
    for ``nonlinear`` at ``n = 600``, which is what "vanishes where the mechanism is right"
    predicts, the easy process being the ill-conditioned one. That evidence did not cover
    the shipped 10-fold default.  ``docs/technical-reference/dr-tmle/targeting.md``
    records the separate default-path matrix.

    The exit test used to be a *relative* score alone, dividing by a ``mean|h|`` of order
    ``1e-3`` and so reading an absolutely negligible score as a large one;
    :func:`_negligible_bar` and :func:`_solved` are what that became and say why.  The bar it
    became is a **numerical** criterion and not a proxy for what
    :func:`~cleverly.validation.score_check` applies to the reported fit -- when to stop
    iterating and whether the fit is entitled to a Wald interval are two questions, and this
    loop answers only the first.

    Returns the final outcome submodel and the equation-(8) fluctuation, carrying equation
    (9)'s tilt on :attr:`~cleverly.fluctuation.Fluctuation.mechanism` and equation (10)'s on
    ``.reduction``.  **Two values rather than** :func:`solve_with_mechanism`'s **three**:
    that one re-derives its nuisances because ``ipsi``'s estimand is a functional of
    :math:`g`, and this estimand is :math:`E[\bar Q^*(a, W)]`, which reads no mechanism at
    all.  Nothing the alternation moves belongs on ``result.nuisance``.

    ``blocks`` puts every equation in its stratum form, one block per baseline stratum, on
    every route (:class:`StratumBlocks`).  The reductions are then fitted inside each stratum
    (:func:`~cleverly.estimators.reduced.fit_reduced`), so each stratum's equations are the
    marginal ones on the law given the stratum.  The returned submodel is still the marginal
    one, which the marginal estimates read; its blocks are ``blocks.submodel`` of it.
    """
    if nuisance.reduced is None:
        raise ValueError(
            f"group {group!r} solves the doubly-robust score equations, so the fit must "
            "carry the reduced-dimension regressions that define them; this "
            "NuisanceEstimates has none"
        )
    randomized = isinstance(nuisance.reduced, MissingOutcomeReducedSet)
    if randomized:
        route = "randomized_missing"
    elif data.composite_view:
        route = "composite"
    else:
        route = "complete_q" if "Q" in reduction.guard else "complete_g"
    policy = None
    if isinstance(nuisance.reduced, ReducedSet) and route == "complete_q":
        policy = reduction.treatment_policy or nuisance.reduced.treatment_policy
    tx = Transaction(
        policy,
        data,
        nuisance.folds,
        route=route,
        group=str(group),
        declared_rule=spec.stopping != "relative",
    )
    try:
        if route != "complete_q":
            from ._dr_entry import check_primaries, check_reductions

            if isinstance(nuisance.reduced, ReducedSet):
                tx.discard(nuisance.reduced.evaluation_failure)
            if tx.evaluation_failure is not None:
                nuisance = replace(nuisance, companion=None)
            tx.discard(
                check_primaries(data, nuisance, bounds, nuisance_bound, route=route, stage="entry")
            )
            if tx.evaluation_failure is not None:
                nuisance = replace(nuisance, companion=None)
            assert nuisance.reduced is not None
            tx.discard(
                check_reductions(
                    data,
                    nuisance,
                    nuisance.reduced,
                    () if nuisance.companion is None else nuisance.companion.reduced,
                    () if nuisance.inner is None else nuisance.inner.reduced,
                    route=route,
                    guard=reduction.guard,
                    bounds=bounds,
                    nuisance_bound=nuisance_bound,
                    stage="entry",
                )
            )
            if tx.evaluation_failure is not None:
                nuisance = replace(nuisance, companion=None)
        if randomized or route == "composite":
            from ._missing_dispatch import MissingDispatch

            tx.missing = MissingDispatch(
                data, nuisance, weights, blocks, bounds, nuisance_bound, randomized=randomized
            )
        if isinstance(nuisance.reduced, MissingOutcomeReducedSet):
            return _solve_missing_outcome_reduction(
                data,
                nuisance,
                group,
                spec,
                reduction=reduction,
                bounds=bounds,
                nuisance_bound=nuisance_bound,
                scaled=scaled,
                weights=weights,
                observed=observed,
                max_outer=max_outer,
                warn=warn,
                blocks=blocks,
                stop=stop,
                tx=tx,
            )
        if policy is not None:
            assert isinstance(nuisance.reduced, ReducedSet)
            tx.discard(nuisance.reduced.evaluation_failure)
            if tx.evaluation_failure is not None:
                nuisance = replace(nuisance, companion=None)
            from ._treatment_dispatch import TreatmentDispatch

            entry = treatment_entry(data, nuisance, policy)
            tx.entry = entry.audit
            if entry.evaluation_failure is not None:
                tx.discard(entry.evaluation_failure.detail)
            nuisance = entry.nuisance
            assert isinstance(nuisance.reduced, ReducedSet)
            # The dispatch reads the active policy. A held retarget leaves the
            # regression vintage and its gr1 bounds on the original set.
            active = replace(nuisance, reduced=replace(nuisance.reduced, treatment_policy=policy))
            tx.dispatch = TreatmentDispatch(data, active, blocks, weights)
            tx.discard(tx.dispatch.evaluation_failure)
            if tx.evaluation_failure is not None:
                nuisance = replace(nuisance, companion=None)
            bounds = policy.working_bounds
        return _iterate_reduction(
            data,
            nuisance,
            group,
            spec,
            reduction=reduction,
            bounds=bounds,
            nuisance_bound=nuisance_bound,
            scaled=scaled,
            weights=weights,
            observed=observed,
            max_outer=max_outer,
            warn=warn,
            blocks=blocks,
            stop=stop,
            tx=tx,
        )
    except TreatmentFailure as exc:
        tx.rollback(exc)
        raise
    except (ArithmeticError, np.linalg.LinAlgError, ValueError) as exc:
        if isinstance(exc, (CapabilityError, DataError)):
            raise
        failure = TreatmentFailure(str(exc), "targeting")
        tx.rollback(failure)
        raise failure from exc


def _iterate_reduction(
    data: CausalData,
    nuisance: NuisanceEstimates,
    group: TargetGroup,
    spec: TargetingSpec,
    *,
    reduction: ReductionSpec,
    bounds: tuple[float, float],
    nuisance_bound: float,
    scaled: FloatArray,
    weights: FloatArray,
    observed: BoolArray,
    max_outer: int,
    warn: bool,
    blocks: StratumBlocks | None,
    stop: StopContext | None,
    tx: Transaction,
) -> tuple[Submodel, Fluctuation]:
    assert isinstance(nuisance.reduced, ReducedSet)
    guard = tuple(reduction.guard)
    order = reduction.order
    if not guard:
        raise ValueError(
            "an empty guard solves no extra equation and is a plain TMLE; such a fit must "
            "carry no reduced regressions at all rather than reach this alternation"
        )
    arms = nuisance.arms
    upper = arms[1]
    # The carrier rule: the two-arm complement form applies exactly to a two-arm mechanism
    # on the simplex.  A composite mechanism is off the simplex at every arm count, so it
    # takes the armwise route even at two arms: its columns do not sum to one, and arm 0
    # is not the complement of arm 1.
    complement = complement_form(nuisance.propensity)
    # Equation (9)'s **response**, and it is a different array on the two branches, which
    # is why it is not called an indicator: the two-arm tilt moves one margin and so
    # regresses `1(A = a_1)`, while the armwise route poses one binary equation per arm
    # and forms `1(A = a)` inside the solver from the arm codes.  Both branches of
    # `_solve_reduced_mechanism` and `_reduced_mechanism_score` read it, and nothing else
    # does -- a consumer that treated this as an indicator at K arms would be silently
    # regressing the codes themselves.
    response = (
        (np.asarray(data.treatment, dtype=float) == float(upper)).astype(float)
        if complement
        else np.asarray(data.treatment, dtype=float)
    )
    mask = np.asarray(observed, dtype=bool)

    reduced = nuisance.reduced
    mechanism_fit = nuisance.propensity
    targeted_g = (
        mechanism_fit.arm(upper) if complement else np.asarray(mechanism_fit.values, dtype=float)
    )
    current = nuisance
    # The foldwise slabs, moved by every fluctuation the production arrays take, each along
    # its own covariate -- `carry` in, `carried` out. `None` on a pooled fit, where every
    # slab part of `carry` below is empty, so the loop is bit for bit what it was. They are
    # *carried* rather than reconstructed from `(initial, epsilon)` because the outcome solve
    # applies its tilt once per Newton step and shrinks after each, so a net offset recovers
    # the endpoint only when no iterate touched a bound.
    slabs = _Companion.slabs_of(data, nuisance, blocks)
    # The evaluation companion, or `None` on every fit that declared no `evaluation=` --
    # which is every fit except the diagnostic that evaluates the remainder against truth.
    # It travels after the slabs in the same `carry`, contributes to no solve and is split
    # back out by `_split_carried`.
    companion = (
        None if nuisance.companion is None else _Companion.of(nuisance, nuisance.companion, blocks)
    )

    if tx.missing is not None:
        tx.missing.check(tx, "entry", targeted_g)
    tx.commit(nuisance.outcome, targeted_g, reduced, slabs, companion)
    tx.begin("prime", "(8)")

    def outcome_carry() -> tuple[CarryItem, ...]:
        return _outcome_items(tx, spec, slabs, group, bounds, nuisance_bound) + _outcome_items(
            tx, spec, companion, group, bounds, nuisance_bound
        )

    def mechanism_carry() -> tuple[MechanismCarry, ...]:
        return _combine(
            None if slabs is None else slabs.mechanism_carry(bounds),
            () if companion is None else companion.mechanism_carry(bounds),
        )

    def take_outcome(carried: Sequence[InitialFit]) -> None:
        head, tail = _split_carried(carried, None if slabs is None else slabs.outcome)
        if slabs is not None and head is not None:
            slabs.take_outcome(head)
        if companion is not None:
            companion.take_outcome(tail)

    def take_mechanism(carried: Sequence[FloatArray]) -> None:
        head, tail = _split_carried(carried, None if slabs is None else slabs.mechanism)
        if slabs is not None and head is not None:
            slabs.take_mechanism(head)
        if companion is not None:
            companion.take_mechanism(tail)

    def refit(families: tuple[ReducedFamily, ...], base: ReducedSet) -> ReducedSet:
        """Refit ``families`` at the current state and move every slab and companion set."""
        nonlocal companion
        tx.equation = "(9)" if "qr" in families else "(10)"
        inputs = _reduction_inputs(current, targeted_q, targeted_g, base, slabs, companion)
        fresh, at_companion, at_slabs = reduction.refit(inputs, families)
        if tx.route in ("complete_g", "composite"):
            from ._dr_entry import check_reductions

            tx.discard(
                check_reductions(
                    data,
                    inputs,
                    fresh,
                    at_companion,
                    at_slabs,
                    route=tx.route,
                    guard=guard,
                    bounds=bounds,
                    nuisance_bound=nuisance_bound,
                    stage="refit",
                )
            )
            if tx.evaluation_failure is not None:
                companion = None
        tx.refitted(families)
        if fresh.evaluation_failure is not None:
            tx.discard(fresh.evaluation_failure)
            companion = None
        if companion is not None:
            companion.take_partial(at_companion, families)
        if slabs is not None:
            slabs.take_partial(at_slabs, families)
        return _replace_families(base, {name: getattr(fresh, name) for name in families})

    def solve_mechanism_step() -> MechanismFluctuation:
        nonlocal companion
        tx.equation = "(9)"
        if tx.dispatch is None:
            fit = _solve_reduced_mechanism(
                response,
                targeted_g,
                reduced,
                weights,
                arms,
                bounds=bounds,
                tol=spec.tol,
                blocks=blocks,
                carry=mechanism_carry(),
                tx=tx,
            )
        else:
            fit = tx.dispatch.solve(
                response, targeted_g, reduced, spec.tol, slabs, companion, tx.step
            )
        tx.mechanism(fit)
        if tx.evaluation_failure is not None:
            companion = None
        # Check the equation at the new denominator before any other
        # fluctuation or refit can use it. The round restates it again at exit.
        score, scale = _reduced_mechanism_score(
            response, fit.propensity, reduced, weights, arms, bounds=bounds, blocks=blocks
        )
        tx.scores(replace(fit, score=score, score_scale=scale))
        if tx.dispatch is not None:
            tx.dispatch.restated("after_update", score, scale)
        return fit

    def outcome_design() -> Submodel:
        tx.equation = "(8)"
        return build_submodel(data, current, group, bounds=bounds, nuisance_bound=nuisance_bound)

    def extra_design() -> Submodel:
        tx.equation = "(10)"
        return reduced_outcome_submodel(
            data.treatment, reduced, bounds=bounds, propensity=targeted_g
        )

    submodel = outcome_design()
    fluctuation = _solve_reduction_outcome(
        scaled,
        nuisance.outcome,
        _blocked(blocks, submodel),
        weights,
        observed,
        spec,
        warn=warn,
        carry=outcome_carry(),
        stop=stop,
        transaction=tx,
        slabs=slabs,
        companion=companion,
    )
    fluctuation = tx.outcome(fluctuation, slabs, companion)
    if tx.evaluation_failure is not None:
        companion = None
    take_outcome(fluctuation.carried)

    mechanism: MechanismFluctuation | None = None
    extra: Fluctuation | None = None
    extra_submodel: Submodel | None = None
    # Equation (10)'s violation before any round, kept from the first solve rather than the
    # last. Every other field here is the exiting round's, which is right for a score and
    # wrong for a "before": at a converged fixed point the last round starts where it ends,
    # so the last round's `score_initial` is zero and says nothing about what was solved.
    first_initial: FloatArray | None = None
    ill_conditioned = 0
    trace: list[tuple[int, float, float, float, float]] = []
    # Under a declared rule: (ratio the exit read, ratio the solve reported) per trace row.
    rule_rows: list[tuple[float, float]] = []
    previous: float | None = None
    previous_joint: float | None = None
    # The cap is what happens when neither break below fires, so it is the starting value
    # rather than a fourth case to detect after the loop.
    exit_reason: ReductionExit = "cap"

    # The latest targeted outcome regression, which is not always ``fluctuation.targeted``:
    # under the paper's order equation (10) is solved *after* equation (8), so the round
    # ends on ``extra``'s. One variable rather than the two orders each reading a different
    # field, since the tail below and the closing pass both need "the current Qbar".
    targeted_q = fluctuation.targeted
    last_outcome = fluctuation
    tx.commit(targeted_q, targeted_g, reduced, slabs, companion, fluctuation=fluctuation)

    for outer in range(1, max_outer + 1):
        tx.begin(f"outer:{outer}", "(8)" if order == "benkeser" else "(9)")
        if order == "benkeser":
            # Steps 2 to 6 of the working paper's recursion, in its order (pp. 10-11;
            # `docs/technical-reference/dr-tmle/targeting.md`). The two refits are the paper's own
            # steps 3 and 5 and they are what the order is *about*: the reductions are
            # taken at two different vintages of the outcome regression, the mechanism
            # half at the once-updated one and Qr at the twice-updated one, where this
            # R package's order refits only the family the next equation consumes.
            submodel = outcome_design()
            fluctuation = _solve_reduction_outcome(  # step 2: equation (8), along H_1(g^k)
                scaled,
                targeted_q,
                _blocked(blocks, submodel),
                weights,
                observed,
                spec,
                warn=False,
                carry=outcome_carry(),
                stop=stop,
                transaction=tx,
                slabs=slabs,
                companion=companion,
            )
            fluctuation = tx.outcome(fluctuation, slabs, companion)
            if tx.evaluation_failure is not None:
                companion = None
            targeted_q = fluctuation.targeted
            take_outcome(fluctuation.carried)
            if "g" in guard:
                # Step 3, at g^k and the once-updated Qbar. `replace` rather than the whole
                # set: Qr is step 5's and must not arrive early, which is the difference
                # between the two orders rather than an optimisation.
                reduced = refit(
                    ("gr1", "gr2") if reduced.reduction == "univariate" else ("gr1",), reduced
                )
                extra_submodel = extra_design()
                extra = _solve_reduction_outcome(  # step 4: equation (10), along H_2
                    scaled,
                    targeted_q,
                    _blocked(blocks, extra_submodel),
                    weights,
                    observed,
                    spec,
                    warn=False,
                    carry=outcome_carry(),
                    stop=stop,
                    transaction=tx,
                    slabs=slabs,
                    companion=companion,
                )
                extra = tx.outcome(extra, slabs, companion)
                if tx.evaluation_failure is not None:
                    companion = None
                targeted_q = extra.targeted
                take_outcome(extra.carried)
                if first_initial is None:
                    first_initial = np.asarray(extra.score_initial)
                if extra.failure is not None:
                    ill_conditioned += 1
            if "Q" in guard:
                reduced = refit(("qr",), reduced)  # step 5, at the twice-updated Qbar
                mechanism = solve_mechanism_step()
                targeted_g = mechanism.propensity
                take_mechanism(mechanism.carried)
                current = _retargeted_mechanism(
                    nuisance, targeted_g, arms, None if slabs is None else slabs.mechanism
                )
        else:
            if "Q" in guard:
                mechanism = solve_mechanism_step()
                targeted_g = mechanism.propensity
                take_mechanism(mechanism.carried)
                current = _retargeted_mechanism(
                    nuisance, targeted_g, arms, None if slabs is None else slabs.mechanism
                )

            if "g" in guard:
                mechanism_families: tuple[ReducedFamily, ...] = (
                    ("gr1", "gr2") if reduced.reduction == "univariate" else ("gr1",)
                )
                reduced = refit(mechanism_families, reduced)

            if "g" in guard:
                extra_submodel = extra_design()
                extra = _solve_reduction_outcome(
                    scaled,
                    targeted_q,
                    _blocked(blocks, extra_submodel),
                    weights,
                    observed,
                    spec,
                    warn=False,
                    carry=outcome_carry(),
                    stop=stop,
                    transaction=tx,
                    slabs=slabs,
                    companion=companion,
                )
                extra = tx.outcome(extra, slabs, companion)
                if tx.evaluation_failure is not None:
                    companion = None
                # Updated in place: equation (8) below starts from this endpoint, for the
                # production regression and for every slab and companion copy alike.
                take_outcome(extra.carried)
                if first_initial is None:
                    first_initial = np.asarray(extra.score_initial)
                if extra.failure is not None:
                    ill_conditioned += 1

            submodel = outcome_design()
            fluctuation = _solve_reduction_outcome(
                scaled,
                targeted_q if extra is None else extra.targeted,
                _blocked(blocks, submodel),
                weights,
                observed,
                spec,
                warn=False,
                # The base and its carried copies are the same vintage: equation (10) leaves
                # `targeted_q` where it was and hands its own result on, and the slabs and the
                # companion took that result above.
                carry=outcome_carry(),
                stop=stop,
                transaction=tx,
                slabs=slabs,
                companion=companion,
            )
            fluctuation = tx.outcome(fluctuation, slabs, companion)
            if tx.evaluation_failure is not None:
                companion = None
            targeted_q = fluctuation.targeted
            take_outcome(fluctuation.carried)
            if "Q" in guard:
                # Qr is a regression of the outcome residual, so the step just taken moved
                # its target. Refit before the score below is read, or the loop tests
                # equation (9) at a covariate the exiting pair no longer implies.
                reduced = refit(("qr",), reduced)

        # Equation (8)'s score, at the pair the round *exits* at rather than the pair it was
        # solved at. Under the R package's order those are the same state and this is a
        # bit-for-bit no-op; under the paper's, equation (8) is solved first and steps 4 and
        # 6 then move both the regression it fluctuated and the mechanism it divides by. One
        # call rather than a branch, so that the docstring's "re-evaluate all three scores at
        # the pair the round exits at" is structurally true of all three rather than true of
        # equation (8) by accident of where it sits.
        submodel = outcome_design()
        # The ratio the solve itself reported, at the pair it solved at: kept beside the
        # restated one so a loop that exits under a declared rule shows both per round.
        solver_ratio = fluctuation.rule_ratio
        fluctuation = _restated_outcome_score(
            fluctuation,
            scaled=scaled,
            targeted=targeted_q,
            submodel=_blocked(blocks, submodel),
            weights=weights,
            mask=mask,
            stopping=spec.stopping,
            stop=stop,
        )

        tx.scores(fluctuation)
        reduced_score = 0.0
        reduced_absolute = 0.0
        if extra_submodel is not None:
            # At the *final* reductions, not the ones equation (10) was solved along. The
            # influence curve reads `reduction.reduced`, so a score taken at any other set
            # would report an equation the reported curve does not contain -- which is how
            # the per-estimand row of `score_check` came to disagree with the per-equation
            # rows by two orders of magnitude before this was written down.
            extra_submodel = extra_design()
            extra_blocks = _blocked(blocks, extra_submodel)
            settled = score_columns(
                scaled, targeted_q.observed, extra_blocks.observed, weights, mask
            )
            scale = score_scale(extra_blocks.observed, weights, mask)
            assert extra is not None
            extra = replace(extra, score=settled, score_scale=scale)
            tx.scores(extra)
            reduced_score = relative_score(settled, scale)
            reduced_absolute = float(np.max(np.abs(settled))) if settled.size else 0.0

        mechanism_relative = 0.0
        mechanism_absolute = 0.0
        if mechanism is not None:
            tx.equation = "(9)"
            settled_g, scale_g = _reduced_mechanism_score(
                response,
                targeted_g,
                reduced,
                weights,
                arms,
                bounds=bounds,
                blocks=blocks,
            )
            mechanism = replace(mechanism, score=settled_g, score_scale=scale_g)
            tx.scores(mechanism)
            if tx.dispatch is not None:
                tx.dispatch.restated("round_exit", settled_g, scale_g)
            mechanism_relative = mechanism.relative_score
            mechanism_absolute = float(np.max(np.abs(settled_g))) if settled_g.size else 0.0

        # The score restatement can use a later design than either outcome solve.
        last_outcome = fluctuation
        if order == "benkeser" and "g" in guard:
            assert extra is not None
            last_outcome = extra
        joint = _reduction_objective(
            last_outcome.loglik, 0.0 if mechanism is None else mechanism.loglik
        )
        if spec.stopping != "relative":
            assert fluctuation.rule_ratio is not None and solver_ratio is not None
            rule_rows.append((fluctuation.rule_ratio, solver_ratio))
        # Under a declared rule the outcome equation's entry is its restated rule ratio
        # scaled by `spec.tol`; the other two equations keep their own rulers.
        worst = max(
            _outcome_ruler(spec, fluctuation.relative_score_norm, fluctuation.rule_ratio),
            reduced_score,
            mechanism_relative,
        )
        trace.append(
            (outer, fluctuation.relative_score_norm, reduced_score, mechanism_relative, joint)
        )
        # The stall ruler uses the original solve prices above. A rollback
        # snapshot instead reports both equations at the committed pair.
        tx.equation = "(8)"
        checkpoint = replace(fluctuation, targeted=targeted_q)
        checkpoint = replace(
            checkpoint,
            loglik=_outcome_objective(
                checkpoint, scaled, _blocked(blocks, submodel), weights, observed, spec
            ),
        )
        checkpoint_extra = None
        if extra is not None:
            assert extra_submodel is not None
            tx.equation = "(10)"
            checkpoint_extra = replace(extra, targeted=targeted_q)
            checkpoint_extra = replace(
                checkpoint_extra,
                loglik=_outcome_objective(
                    checkpoint_extra,
                    scaled,
                    _blocked(blocks, extra_submodel),
                    weights,
                    observed,
                    spec,
                ),
            )
        tx.commit(
            targeted_q,
            targeted_g,
            reduced,
            slabs,
            companion,
            fluctuation=checkpoint,
            extra=checkpoint_extra,
            mechanism=mechanism,
            joint=joint,
            trace=tuple(trace),
            rule_trace=tuple(rule_rows),
            ill_conditioned=ill_conditioned,
        )
        # Each equation is judged on whichever of the two rulers it can actually meet, and
        # all three get the same pair rather than equation (10) getting a special case:
        # measured on a 400-row fit, the round the loop gave up on had equation (10) at
        # 2.3e-8 relative *and* equation (9) at 3.9e-8, so relaxing one alone changes
        # nothing. `worst` stays the *relative* max above, because it is what the stall
        # rule measures progress with and a mixed quantity would make "improving" mean two
        # things on alternate rounds.
        negligible = _negligible_bar(data.n)
        if spec.stopping == "relative":
            outcome_solved = _solved(
                fluctuation.relative_score_norm, fluctuation.score_norm, spec.tol, negligible
            )
        else:
            assert fluctuation.rule_ratio is not None
            outcome_solved = fluctuation.rule_ratio <= 1.0
        if (
            outcome_solved
            and _solved(reduced_score, reduced_absolute, spec.tol, negligible)
            and _solved(mechanism_relative, mechanism_absolute, spec.tol, negligible)
        ):
            exit_reason = "tolerance"
            break
        # Compare adjacent endpoint objectives and the best previous score.
        climbing = previous_joint is None or joint > previous_joint + spec.tol * (1.0 + abs(joint))
        improving = previous is None or worst <= _STALL_FACTOR * previous
        if not climbing and not improving:
            exit_reason = "stall"
            break
        previous = worst if previous is None else min(previous, worst)
        previous_joint = joint

    rounds = len(trace)
    if order == "benkeser":
        # The paper's round ends on equation (10)'s update of Qbar, so the state the loop
        # left is `targeted_q` and not the outcome fluctuation's own field. The closing pass
        # starts from `fluctuation.targeted`, so hand it the former. Guarded on the order
        # rather than done unconditionally because under the other the two are one object
        # and the default path is a regression surface.
        fluctuation = replace(fluctuation, targeted=targeted_q, loglik=last_outcome.loglik)
    closing = _close_at_frozen_reductions(
        data,
        nuisance,
        group,
        spec,
        reduced=reduced,
        guard=guard,
        bounds=bounds,
        nuisance_bound=nuisance_bound,
        scaled=scaled,
        weights=weights,
        observed=observed,
        mask=mask,
        response=response,
        arms=arms,
        targeted_g=targeted_g,
        fluctuation=fluctuation,
        mechanism=mechanism,
        extra=extra,
        companion=companion,
        blocks=blocks,
        stop=stop,
        tx=tx,
        frozen_slabs=slabs,
    )
    if tx.missing is not None and closing.mechanism is not None:
        targeted_g = closing.mechanism.propensity
    if tx.dispatch is not None:
        assert closing.mechanism is not None
        if tx.evaluation_failure is not None:
            companion = None
        tx.equation = "(9)"
        targeted_g = closing.mechanism.propensity
        tx.dispatch.finish(targeted_g, slabs, companion)
        tx.discard(tx.dispatch.evaluation_failure)
        if tx.evaluation_failure is not None:
            companion = None
            # A failure after the last successful carry must not leave an
            # earlier batch reachable through the public fluctuation.
            closing = replace(
                closing,
                fluctuation=replace(closing.fluctuation, carried=()),
                mechanism=replace(closing.mechanism, carried=()),
            )
    if tx.evaluation_failure is not None:
        companion = None
        closing = replace(
            closing,
            fluctuation=replace(closing.fluctuation, carried=()),
            extra=None if closing.extra is None else replace(closing.extra, carried=()),
        )
    tx.commit(
        closing.fluctuation.targeted,
        targeted_g,
        reduced,
        slabs,
        companion,
        fluctuation=closing.fluctuation,
        extra=closing.extra,
        mechanism=closing.mechanism,
        joint=closing.joint,
        closing_step=closing.steps,
        trace=tuple(trace),
    )
    if tx.missing is not None:
        tx.missing.check(tx, "readout", targeted_g)
    submodel = closing.submodel
    fluctuation = closing.fluctuation
    mechanism = closing.mechanism
    extra = closing.extra
    extra_submodel = closing.extra_submodel
    trace.append(
        (
            rounds + 1,
            fluctuation.relative_score_norm,
            closing.reduced_score,
            closing.mechanism_score,
            closing.joint,
        )
    )
    if spec.stopping != "relative":
        assert fluctuation.rule_ratio is not None and closing.solver_ratio is not None
        rule_rows.append((fluctuation.rule_ratio, closing.solver_ratio))

    # **On both rulers, the pair the loop's own exit test uses.**  Each equation is judged by
    # :func:`_solved`, so a score that is absolutely negligible counts as solved whatever its
    # relative value says.  Reaching for ``worst`` -- the relative maximum alone -- is what
    # this used to do, and :data:`_NEGLIGIBLE` had already written down why that is the wrong
    # instrument for equations (9) and (10): their covariates are small or move under their
    # own solve, so neither can reach a *relative* bar.  The consequence was measured on the
    # registered DR-TMLE study, where 9 of 24 recorded solver failures had an absolute worst
    # score below both this bar and the one
    # :func:`~cleverly.validation.score_check` applies to the reported fit.  The loop stopped
    # correctly and the record then called it a failure.
    negligible = _negligible_bar(data.n)
    equations = (
        (fluctuation.relative_score_norm, fluctuation.score_norm),
        (closing.reduced_score, closing.reduced_absolute),
        (closing.mechanism_score, closing.mechanism_absolute),
    )
    unsolved: TargetingFailure | None = (
        None
        if all(
            _solved(relative, absolute, _UNSOLVED, negligible) for relative, absolute in equations
        )
        else "max_iter_reached"
    )
    extra_ratio = None if extra is None else extra.rule_ratio
    if spec.stopping != "relative":
        # Equation (8) is judged by the rule ratio of the closing record, computed at the
        # pair that record holds.  Equation (10) is judged by its own columns' rule ratio
        # where the closing joint solve stopped by the rule over them, and equation (9)
        # keeps its own ruler: the rule does not govern a mechanism equation.
        assert fluctuation.rule_ratio is not None
        unsolved = (
            None
            if fluctuation.rule_ratio <= 1.0
            and _extra_met(extra_ratio, equations[1], _UNSOLVED, negligible)
            and _solved(*equations[2], _UNSOLVED, negligible)
            else "max_iter_reached"
        )
    # The loop's own exit test, applied to the state the closing pass returns. It used to be
    # ``worst <= spec.tol`` on the relative maximum, which asks equations (9) and (10) for a
    # bar :data:`_NEGLIGIBLE` says they cannot reach: measured before this changed, a fit
    # that exited at ``"tolerance"`` with ``failure=None`` still reported ``converged=False``,
    # so the field was false on essentially every fit and separated nothing.
    converged = bool(
        all(_solved(relative, absolute, spec.tol, negligible) for relative, absolute in equations)
        if spec.stopping == "relative"
        else (
            fluctuation.rule_ratio is not None
            and fluctuation.rule_ratio <= 1.0
            and _extra_met(extra_ratio, equations[1], spec.tol, negligible)
            and _solved(*equations[2], spec.tol, negligible)
        )
    )
    unsolved = _capped_failure(
        unsolved, exit_reason, converged, group=group, max_outer=max_outer, warn=warn
    )
    failure = unsolved
    if mechanism is not None:
        mechanism = replace(
            mechanism,
            trace=tuple((row[0], row[1], row[3], row[4]) for row in trace),
            failure=mechanism.failure or unsolved,
        )
    record = ReductionFluctuation(
        reduced=reduced,
        guard=guard,
        bounds=(float(bounds[0]), float(bounds[1])),
        epsilon=np.zeros(0) if extra is None else extra.epsilon,
        score=np.zeros(0) if extra is None else extra.score,
        score_scale=np.zeros(0) if extra is None else np.asarray(extra.score_scale),
        score_initial=np.zeros(0) if first_initial is None else first_initial,
        names=() if extra_submodel is None else _blocked(blocks, extra_submodel).names,
        trace=tuple(trace),
        rounds=rounds,
        max_outer=max_outer,
        converged=converged,
        failure=failure,
        exit_reason=exit_reason,
        ill_conditioned=ill_conditioned,
        closing=closing.steps,
        closing_capped=closing.capped,
        evaluation=None if companion is None else companion.record(),
        treatment_policy=tx.policy,
        entry_audit=tx.entry,
        treatment_audit=tx.audit,
        outcome_refinements=tuple(tx.refinements),
        evaluation_failure=tx.evaluation_failure,
        rule_trace=tuple(rule_rows),
        thresholds=None if extra is None else extra.thresholds,
        rule_ratio=extra_ratio,
    )
    return submodel, replace(fluctuation, mechanism=mechanism, reduction=record)


def _solve_missing_outcome_reduction(
    data: CausalData,
    nuisance: NuisanceEstimates,
    group: TargetGroup,
    spec: TargetingSpec,
    *,
    reduction: ReductionSpec,
    tx: Transaction,
    bounds: tuple[float, float],
    nuisance_bound: float,
    scaled: FloatArray,
    weights: FloatArray,
    observed: BoolArray,
    max_outer: int,
    warn: bool,
    blocks: StratumBlocks | None = None,
    stop: StopContext | None = None,
) -> tuple[Submodel, Fluctuation]:
    r"""Target the three Díaz--van der Laan drift blocks separately.

    Any number of arms. At two arms the treatment block is one shared tilt of ``g_1``, which
    solves both arms' equations. Above two arms each arm's column is tilted alone, as are
    the observation and outcome blocks at every arm, so no fluctuation parameter is shared
    across arms.  With baseline strata every covariate of every block is in stratum form
    (:class:`StratumBlocks`), so each stratum's drift equations are solved apart.
    """
    if tuple(reduction.guard) != ("Q", "g") and set(reduction.guard) != {"Q", "g"}:
        raise ValueError("missing-outcome targeting requires both guards")
    if not isinstance(nuisance.reduced, MissingOutcomeReducedSet):
        raise TypeError("missing-outcome targeting needs MissingOutcomeReducedSet")
    if nuisance.missingness is None:
        raise ValueError("missing-outcome targeting needs an observation mechanism")

    arms = nuisance.arms
    mask = np.asarray(observed, dtype=bool)
    # The arm codes. At two arms they are the response of the one shared tilt of `g_1`; at
    # more, `_solve_missing_treatment_mechanism` forms `1(A = a)` per arm from them.
    treatment = np.asarray(data.treatment, dtype=float)
    targeted_q = nuisance.outcome
    targeted_g = (
        nuisance.propensity.arm(arms[1])
        if len(arms) == 2
        else np.asarray(nuisance.propensity.values, dtype=float)
    )
    targeted_m = np.asarray(nuisance.missingness, dtype=float).copy()
    reduced = nuisance.reduced
    outcome_fit: Fluctuation | None = None
    treatment_fit: MechanismFluctuation | None = None
    observation_fit: ObservationMechanismFluctuation | None = None
    first_extra: FloatArray | None = None
    trace: list[tuple[int, float, float, float, float]] = []
    # Under a declared rule: (ratio the exit read, ratio the outcome solve reported) per round.
    rule_rows: list[tuple[float, float]] = []
    exit_reason: ReductionExit = "cap"
    from ._dr_entry import check_reductions

    assert tx.missing is not None
    tx.missing.check(tx, "entry", targeted_g, targeted_m)
    tx.commit(targeted_q, targeted_g, reduced, None, None, observation=targeted_m)
    for outer in range(1, max_outer + 1):
        tx.begin(f"outer:{outer}", "stacked outcome")
        current = _missing_outcome_state(nuisance, targeted_q, targeted_g, targeted_m)
        standard = build_submodel(
            data, current, group, bounds=bounds, nuisance_bound=nuisance_bound
        )
        extra = missing_outcome_outcome_submodel(
            data.treatment,
            reduced,
            g_bounds=bounds,
            missingness_bound=nuisance_bound,
        )
        joint_outcome = _stacked(_blocked(blocks, standard), _blocked(blocks, extra))
        outcome_fit = _solve_reduction_outcome(
            scaled,
            targeted_q,
            joint_outcome,
            weights,
            observed,
            spec,
            warn=False,
            stop=stop,
            transaction=tx,
        )
        outcome_fit = tx.outcome(outcome_fit, None, None)
        targeted_q = outcome_fit.targeted
        if first_extra is None:
            initial = np.asarray(outcome_fit.score_initial, dtype=float)
            first_extra = np.asarray(initial[_blocked(blocks, standard).dim :], dtype=float)

        current = _missing_outcome_state(nuisance, targeted_q, targeted_g, targeted_m)
        tx.equation = "observation"
        observation_fit = _solve_missing_observation_mechanism(
            data,
            current,
            reduced,
            weights,
            bounds=bounds,
            missingness_bound=nuisance_bound,
            tol=spec.tol,
            blocks=blocks,
            tx=tx,
        )
        tx.mechanism(observation_fit)
        targeted_m = np.asarray(observation_fit.propensity, dtype=float)
        tx.missing.check(tx, "observation", targeted_g, targeted_m)
        tx.equation = "treatment"

        current = _missing_outcome_state(nuisance, targeted_q, targeted_g, targeted_m)
        z_a = _blocked_columns(blocks, _missing_treatment_covariate(reduced, current, bounds))
        treatment_fit = _solve_missing_treatment_mechanism(
            treatment,
            targeted_g,
            z_a,
            tol=spec.tol,
            tx=tx,
            observation=targeted_m,
        )
        tx.mechanism(treatment_fit)
        targeted_g = np.asarray(treatment_fit.propensity, dtype=float)
        tx.missing.check(tx, "treatment", targeted_g, targeted_m)
        tx.equation = "five-regression refit"

        current = _missing_outcome_state(nuisance, targeted_q, targeted_g, targeted_m)
        if reduction.missing_refit is None:
            raise ValueError("missing-outcome targeting has no five-regression refit callback")
        refreshed, companion, slabs = reduction.missing_refit(current, bounds, nuisance_bound)
        if slabs:
            raise ValueError("missing-outcome targeting does not support foldwise slabs")
        if companion:
            raise ValueError("missing-outcome targeting does not support evaluation companions")
        if not isinstance(refreshed, MissingOutcomeReducedSet):
            raise TypeError("the missing-outcome reduction refit returned the wrong state type")
        check_reductions(
            data,
            current,
            refreshed,
            companion,
            slabs,
            route=tx.route,
            guard=reduction.guard,
            bounds=bounds,
            nuisance_bound=nuisance_bound,
            stage="refit",
        )
        tx.refitted(("gamma_a", "gamma_m", "r_a", "r_m", "e"))
        reduced = refreshed
        tx.equation = "stacked outcome"

        standard = build_submodel(
            data, current, group, bounds=bounds, nuisance_bound=nuisance_bound
        )
        extra = missing_outcome_outcome_submodel(
            data.treatment,
            reduced,
            g_bounds=bounds,
            missingness_bound=nuisance_bound,
        )
        standard_blocks = _blocked(blocks, standard)
        extra_blocks = _blocked(blocks, extra)
        standard_score = score_columns(
            scaled, targeted_q.observed, standard_blocks.observed, weights, mask
        )
        standard_scale = score_scale(standard_blocks.observed, weights, mask)
        extra_score = score_columns(
            scaled, targeted_q.observed, extra_blocks.observed, weights, mask
        )
        extra_scale = score_scale(extra_blocks.observed, weights, mask)
        restated = replace(
            outcome_fit,
            score=np.concatenate((standard_score, extra_score)),
            score_scale=np.concatenate((standard_scale, extra_scale)),
        )
        tx.scores(restated)
        tx.equation = "treatment"
        z_a = _blocked_columns(blocks, _missing_treatment_covariate(reduced, current, bounds))
        treatment_score, treatment_scale = _missing_treatment_score(
            treatment, targeted_g, z_a, weights, arms
        )
        treatment_fit = replace(treatment_fit, score=treatment_score, score_scale=treatment_scale)
        tx.scores(treatment_fit)
        tx.equation = "observation"
        observation_score, observation_scale = _missing_observation_score(
            data, current, reduced, weights, bounds, nuisance_bound, blocks
        )

        observation_fit = replace(
            observation_fit, score=observation_score, score_scale=observation_scale
        )
        tx.scores(observation_fit)
        tx.equation = "stacked outcome"
        scores = (
            (relative_score(standard_score, standard_scale), float(np.max(np.abs(standard_score)))),
            (relative_score(extra_score, extra_scale), float(np.max(np.abs(extra_score)))),
            (
                relative_score(treatment_score, treatment_scale),
                float(np.max(np.abs(treatment_score))),
            ),
            (
                relative_score(observation_score, observation_scale),
                float(np.max(np.abs(observation_score))),
            ),
        )
        if spec.stopping == "relative":
            worst = max(value[0] for value in scores)
        else:
            # The outcome solve moved Q*, and the observation and treatment solves, the
            # refits and the restated covariates moved everything its ratio was computed at.
            # So the ratio is computed again, here, from the restated scores and their
            # contributions at the targeted Q*; the solver's `rule_ratio` is never read.
            assert stop is not None and outcome_fit.rule_ratio is not None
            restated_thresholds, restated_ratio = _rule_state(
                scaled,
                targeted_q,
                _stacked(standard_blocks, extra_blocks),
                weights,
                mask,
                np.concatenate([standard_score, extra_score]),
                stop,
                spec.stopping,
            )
            restated = replace(restated, thresholds=restated_thresholds, rule_ratio=restated_ratio)
            tx.scores(restated)
            rule_rows.append((restated_ratio, outcome_fit.rule_ratio))
            worst = max(
                _outcome_ruler(spec, scores[0][0], restated_ratio), scores[2][0], scores[3][0]
            )
        joint_loglik = _reduction_objective(
            outcome_fit.loglik, treatment_fit.loglik, observation_fit.loglik
        )
        trace.append(
            (
                outer,
                scores[0][0],
                scores[1][0],
                max(scores[2][0], scores[3][0]),
                joint_loglik,
            )
        )

        tx.commit(
            targeted_q,
            targeted_g,
            reduced,
            None,
            None,
            observation=targeted_m,
            fluctuation=restated,
            mechanism=treatment_fit,
            observation_fit=observation_fit,
            trace=tuple(trace),
            rule_trace=tuple(rule_rows),
            joint=joint_loglik,
        )
        # **The relative bar alone, unlike the verdicts below.**  The complete-data loop's exit
        # is a dual test, and copying it here was tried and reverted: the drift blocks'
        # absolute bar is ``1e-3 / n``, which at the sizes this construction is exercised on
        # is looser than the threshold :func:`~cleverly.validation.score_check` applies to the
        # reported fit, so the loop stopped early and the fit failed its own score check.
        # ``tests/unit/test_drtmle_missing.py`` is what caught it.  A dual exit here needs the
        # measurement that :data:`_NEGLIGIBLE` has for equations (9) and (10) and nobody has
        # taken for these three.
        if worst <= spec.tol:
            exit_reason = "tolerance"
            break

    assert outcome_fit is not None
    assert treatment_fit is not None
    assert observation_fit is not None
    tx.begin("readout", "stacked outcome")
    tx.missing.check(tx, "readout", targeted_g, targeted_m)
    current = _missing_outcome_state(nuisance, targeted_q, targeted_g, targeted_m)
    standard = build_submodel(data, current, group, bounds=bounds, nuisance_bound=nuisance_bound)
    extra = missing_outcome_outcome_submodel(
        data.treatment,
        reduced,
        g_bounds=bounds,
        missingness_bound=nuisance_bound,
    )
    standard_blocks = _blocked(blocks, standard)
    extra_blocks = _blocked(blocks, extra)
    standard_score = score_columns(
        scaled, targeted_q.observed, standard_blocks.observed, weights, mask
    )
    standard_scale = score_scale(standard_blocks.observed, weights, mask)
    extra_score = score_columns(scaled, targeted_q.observed, extra_blocks.observed, weights, mask)
    extra_scale = score_scale(extra_blocks.observed, weights, mask)
    tx.scores(
        replace(
            outcome_fit,
            score=np.concatenate((standard_score, extra_score)),
            score_scale=np.concatenate((standard_scale, extra_scale)),
        )
    )
    # Both rulers here too, and for the same reason as the complete-data branch: the three
    # drift blocks carry covariates that vanish where their own nuisance is right, so a
    # relative-only verdict reports an absolutely negligible score as an unsolved equation.
    negligible = _negligible_bar(data.n)
    equations = (
        (relative_score(standard_score, standard_scale), _largest(standard_score)),
        (relative_score(extra_score, extra_scale), _largest(extra_score)),
        (treatment_fit.relative_score, _largest(treatment_fit.score)),
        (observation_fit.relative_score, _largest(observation_fit.score)),
    )
    unsolved: TargetingFailure | None = (
        None
        if all(
            _solved(relative, absolute, _UNSOLVED, negligible) for relative, absolute in equations
        )
        else "max_iter_reached"
    )
    standard_thresholds: FloatArray | None = None
    extra_thresholds: FloatArray | None = None
    extra_ratio: float | None = None
    if spec.stopping != "relative":
        # The outcome blocks (standard and drift) are judged by the ratio at the pair the
        # loop leaves, which is the pair the last round restated its scores at.  The stacked
        # thresholds are split between the two records, so each row reads the thresholds its
        # verdict used, and the outcome fluctuation carries the stacked ratio itself.
        assert stop is not None
        stacked_thresholds, outcome_ratio = _rule_state(
            scaled,
            targeted_q,
            _stacked(standard_blocks, extra_blocks),
            weights,
            mask,
            np.concatenate([standard_score, extra_score]),
            stop,
            spec.stopping,
        )
        tx.scores(replace(outcome_fit, thresholds=stacked_thresholds, rule_ratio=outcome_ratio))
        split = standard_blocks.dim
        standard_thresholds = stacked_thresholds[:split]
        extra_thresholds = stacked_thresholds[split:]
        extra_ratio = (
            float(np.max(np.abs(extra_score) * stop.span / np.maximum(extra_thresholds, 1e-300)))
            if extra_score.size
            else 0.0
        )
        unsolved = (
            None
            if outcome_ratio <= 1.0
            and all(
                _solved(relative, absolute, _UNSOLVED, negligible)
                for relative, absolute in equations[2:]
            )
            else "max_iter_reached"
        )
    converged = bool(
        all(_solved(relative, absolute, spec.tol, negligible) for relative, absolute in equations)
        if spec.stopping == "relative"
        else (
            outcome_ratio <= 1.0
            and all(
                _solved(relative, absolute, spec.tol, negligible)
                for relative, absolute in equations[2:]
            )
        )
    )
    unsolved = _capped_failure(
        unsolved, exit_reason, converged, group=group, max_outer=max_outer, warn=warn
    )
    width = standard_blocks.dim
    record = ReductionFluctuation(
        reduced=reduced,
        guard=tuple(reduction.guard),
        bounds=(float(bounds[0]), float(bounds[1])),
        epsilon=np.asarray(outcome_fit.epsilon[width:], dtype=float),
        score=extra_score,
        score_scale=extra_scale,
        score_initial=np.zeros(width) if first_extra is None else first_extra,
        names=extra_blocks.names,
        trace=tuple(trace),
        rounds=len(trace),
        max_outer=max_outer,
        converged=converged,
        failure=unsolved,
        exit_reason=exit_reason,
        observation=replace(observation_fit, failure=observation_fit.failure or unsolved),
        missingness_bound=float(nuisance_bound),
        rule_trace=tuple(rule_rows),
        thresholds=extra_thresholds,
        rule_ratio=extra_ratio,
        treatment_audit=tx.audit,
        outcome_refinements=tuple(tx.refinements),
    )
    treatment_fit = replace(treatment_fit, failure=treatment_fit.failure or unsolved)
    return standard, replace(
        _column_block(
            outcome_fit,
            slice(None, width),
            names=standard_blocks.names,
            score=standard_score,
            score_scale=standard_scale,
        ),
        targeted=targeted_q,
        mechanism=treatment_fit,
        reduction=record,
        failure=outcome_fit.failure or unsolved,
        thresholds=standard_thresholds
        if standard_thresholds is not None
        else outcome_fit.thresholds,
        rule_ratio=outcome_ratio if spec.stopping != "relative" else outcome_fit.rule_ratio,
    )


def _missing_outcome_state(
    nuisance: NuisanceEstimates,
    outcome: InitialFit,
    upper_propensity: FloatArray,
    missingness: FloatArray,
) -> NuisanceEstimates:
    """The working state at the current targeted outcome and mechanisms.

    ``upper_propensity`` is ``g_1`` at two arms and the ``(n, K)`` armwise mechanism above.
    The armwise state is off the simplex by design, because each column is tilted alone and
    no column is renormalised, so it is labelled ``simplex=False``. ``Propensity.truncate``
    then clips it column by column, which is what it does for any mechanism above two arms.
    """
    arms = nuisance.arms
    propensity = (
        _propensity_from(upper_propensity, arms)
        if len(arms) == 2
        else Propensity(np.asarray(upper_propensity, dtype=float), arms, simplex=False)
    )
    return replace(
        nuisance,
        outcome=outcome,
        propensity=propensity,
        missingness=np.asarray(missingness, dtype=float),
    )


def _missing_treatment_covariate(
    reduced: MissingOutcomeReducedSet,
    nuisance: NuisanceEstimates,
    bounds: tuple[float, float],
) -> FloatArray:
    r"""The treatment-drift covariate, one column per arm.

    The signs differ by route. At two arms one tilt of ``g_1`` carries both arms, so arm 0's
    column is ``-e_0/g_0``: its score ``-(e_0/g_0)(A - g_1)`` equals
    ``(e_0/g_0)(1{A=0} - g_0)``. Above two arms each column ``g_a`` is tilted alone with the
    response ``1{A=a}``, so every column is ``+e_a/g_a``.
    """
    g_a = nuisance.bounded_propensity(bounds)
    e = np.asarray(reduced.e, dtype=float)
    if len(reduced.arms) == 2:
        return np.column_stack([-e[:, 0] / g_a[:, 0], e[:, 1] / g_a[:, 1]])
    return np.asarray(e / g_a, dtype=float)


def _solve_missing_treatment_mechanism(
    treatment: FloatArray,
    propensity: FloatArray,
    covariate: FloatArray,
    *,
    tol: float,
    tx: Transaction,
    observation: FloatArray,
) -> MechanismFluctuation:
    """Solve the treatment-drift equation: one shared tilt at two arms, armwise above.

    ``treatment`` is the arm codes. At two arms they are the binary response of the tilt of
    ``g_1``; above two arms the armwise solver forms ``1(A = a)`` per column.
    """
    assert tx.missing is not None
    return tx.missing.solve(tx, treatment, propensity, covariate, tol, observation)


def _missing_treatment_score(
    treatment: FloatArray,
    propensity: FloatArray,
    covariate: FloatArray,
    weights: FloatArray,
    arms: tuple[float, ...],
) -> tuple[FloatArray, FloatArray]:
    """Re-evaluate the treatment-drift equation on the route that solved it."""
    if len(arms) == 2:
        return mechanism_score((treatment == arms[1]).astype(float), propensity, covariate, weights)
    return armwise_mechanism_score(treatment, propensity, covariate, weights, arms)


def _missing_observation_score(
    data: CausalData,
    nuisance: NuisanceEstimates,
    reduced: MissingOutcomeReducedSet,
    weights: FloatArray,
    bounds: tuple[float, float],
    missingness_bound: float,
    blocks: StratumBlocks | None = None,
) -> tuple[FloatArray, FloatArray]:
    assert nuisance.missingness is not None
    a = np.asarray(data.treatment, dtype=float)
    delta = np.asarray(data.observed, dtype=float)
    g_a = nuisance.bounded_propensity(bounds)
    g_m = np.asarray(nuisance.bounded_missingness(missingness_bound), dtype=float)
    z = np.asarray(reduced.e, dtype=float) / (g_a * g_m)
    if blocks is not None:
        # One column per arm and stratum, arm-major, as the solver below concatenates them.
        scores: list[FloatArray] = []
        magnitudes: list[FloatArray] = []
        for j, arm in enumerate(reduced.arms):
            columns = blocks.columns(z[:, [j]])
            at_arm = (weights * (a == arm))[:, None]
            scores.append(np.mean(at_arm * columns * (delta - g_m[:, j])[:, None], axis=0))
            magnitudes.append(np.mean(at_arm * np.abs(columns), axis=0))
        return np.concatenate(scores), np.concatenate(magnitudes)
    contributions = np.column_stack(
        [weights * (a == arm) * z[:, j] * (delta - g_m[:, j]) for j, arm in enumerate(reduced.arms)]
    )
    scales = np.column_stack(
        [weights * (a == arm) * np.abs(z[:, j]) for j, arm in enumerate(reduced.arms)]
    )
    return np.asarray(contributions.mean(axis=0)), np.asarray(scales.mean(axis=0))


def _solve_missing_observation_mechanism(
    data: CausalData,
    nuisance: NuisanceEstimates,
    reduced: MissingOutcomeReducedSet,
    weights: FloatArray,
    *,
    bounds: tuple[float, float],
    missingness_bound: float,
    tol: float,
    blocks: StratumBlocks | None = None,
    tx: Transaction | None = None,
) -> ObservationMechanismFluctuation:
    assert nuisance.missingness is not None
    a = np.asarray(data.treatment, dtype=float)
    delta = np.asarray(data.observed, dtype=float)
    g_a = nuisance.bounded_propensity(bounds)
    g_m = np.asarray(nuisance.bounded_missingness(missingness_bound), dtype=float)
    z = np.asarray(reduced.e, dtype=float) / (g_a * g_m)
    fits: list[MechanismFluctuation] = []
    upper = float(np.nextafter(1.0, 0.0))
    updated = g_m.copy()
    for j, arm in enumerate(reduced.arms):
        if tx is not None:
            assert tx.missing is not None
            fit = tx.missing.single(
                tx,
                delta,
                g_m[:, j],
                _blocked_columns(blocks, z[:, [j]]),
                weights * (a == arm),
                (float(missingness_bound), upper),
                tol,
                arm,
            )
            updated[:, j] = fit.propensity
            tx.missing.check(
                tx, "arm", g_a[:, 1] if len(reduced.arms) == 2 else g_a, updated, arm=arm
            )
            fits.append(fit)
            continue
        fits.append(
            solve_bounded_mechanism(
                delta,
                g_m[:, j],
                _blocked_columns(blocks, z[:, [j]]),
                weights * (a == arm),
                bounds=(float(missingness_bound), upper),
                tol=tol,
            )
        )
    return ObservationMechanismFluctuation(
        propensity=np.column_stack([fit.propensity for fit in fits]),
        epsilon=np.concatenate([fit.epsilon for fit in fits]),
        score=np.concatenate([fit.score for fit in fits]),
        score_scale=np.concatenate([np.asarray(fit.score_scale) for fit in fits]),
        score_initial=np.concatenate([np.asarray(fit.score_initial) for fit in fits]),
        names=(
            tuple(f"epsilon_M[{arm:g}]" for arm in reduced.arms)
            if blocks is None
            else tuple(
                f"epsilon_M[{arm:g}] | {label}" for arm in reduced.arms for label in blocks.labels
            )
        ),
        converged=all(fit.converged for fit in fits),
        failure=next((fit.failure for fit in fits if fit.failure is not None), None),
        loglik=_reduction_objective(*(fit.loglik for fit in fits)),
    )


def _restated_outcome_score(
    fluctuation: Fluctuation,
    *,
    scaled: FloatArray,
    targeted: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    mask: BoolArray,
    stopping: str = "relative",
    stop: StopContext | None = None,
) -> Fluctuation:
    r"""Equation (8)'s score, re-read at the pair the round exits at rather than solved at.

    The other two equations are already restated in the round's tail -- equation (10) at the
    final reductions and equation (9) at the final mechanism -- and this makes the third the
    same, so that :func:`solve_with_reduction`'s *"re-evaluate all three scores at the pair
    the round exits at"* is a property of the loop rather than of where equation (8) happens
    to sit in it.

    **Called unconditionally, and under the default order this is a numerical no-op.**
    :func:`~cleverly.fluctuation.iterative.solve_fluctuation` computes the ``score`` it
    returns *after* its loop, by this very expression at the iterate it returns as
    ``.targeted`` (and :func:`~cleverly.fluctuation.one_step.solve_one_step` and the linear
    branch do the same) -- so re-evaluating it at the same submodel, weights and mask returns
    the identical float64 array. Under R ``drtmle``'s order equation (8) is solved last and
    only :math:`Q_r` is refitted after it, so the targeted regression and mechanism do not
    move; under Benkeser's it is solved **first** and steps 4 and 6 then move both the regression it
    fluctuated and the mechanism its covariate divides by.

    That the two cases can share one call is what removes the hazard rather than guarding it.
    While this was conditional on the order, deleting it was a change **no assertion about a
    reported fit could see**: it was run, and 68 of ``tests/unit/test_drtmle_fit.py``'s 69
    tests still passed, because :func:`_close_at_frozen_reductions` re-solves all three
    equations at the reductions the record carries and makes the reported fit identical
    either way. That is the same numerical-versus-reported-score distinction in a second place.
    The closing pass is an anaesthetic, so a defect in
    how the loop *exits* has to be caught at the loop rather than at the fit.  What keeps the
    no-op a no-op is
    ``tests/unit/test_fluctuation_score.py``, which pins the solver-side identity this rests
    on -- a mid-loop score recorded in place of the post-loop one would break it, and that
    mutation is one line away in :mod:`cleverly.fluctuation.iterative`.

    **Not applicable to the closing pass.**  That stage builds its fluctuation from a
    *four-column joint* solve over equations (8) and (10) and then overwrites ``score`` with
    the two-column submodel's, so its ``score`` is deliberately not this expression at the
    submodel the solve ran along, and restating it there would change a number rather than
    recover one.

    **Under a declared** ``stopping`` **the restatement also refreshes the rule.**  The
    record's ``rule_ratio`` and ``thresholds`` were computed at the pair the equation was
    solved at, and a ratio is valid only at the pair it was computed at.  Under the
    ``"benkeser"`` order steps 4 and 6 move the regression and the mechanism after the
    solve, so the stale ratio would judge a pair the loop no longer holds.  This calls
    :func:`~cleverly.fluctuation._score.rule_ratio_at` on the restated score and on the
    contributions at the restated ``Q*``, so ``sd_j`` is the restated one.  Under the
    ``"drtmle"`` order nothing moved and the fresh ratio equals the solver's.
    """
    if stopping != "relative":
        return _restated_outcome_score_ruled(
            fluctuation,
            scaled=scaled,
            targeted=targeted,
            submodel=submodel,
            weights=weights,
            mask=mask,
            stopping=stopping,
            stop=stop,
        )
    return replace(
        fluctuation,
        score=score_columns(scaled, targeted.observed, submodel.observed, weights, mask),
        score_scale=score_scale(submodel.observed, weights, mask),
    )


def _restated_outcome_score_ruled(
    fluctuation: Fluctuation,
    *,
    scaled: FloatArray,
    targeted: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    mask: BoolArray,
    stopping: str,
    stop: StopContext | None,
) -> Fluctuation:
    """:func:`_restated_outcome_score` under a declared rule: score, scale, thresholds and ratio."""
    if stop is None:
        raise ValueError(STOP_CONTEXT_MISSING)
    score = score_columns(scaled, targeted.observed, submodel.observed, weights, mask)
    thresholds, ratio = _rule_state(
        scaled, targeted, submodel, weights, mask, score, stop, stopping
    )
    return replace(
        fluctuation,
        score=score,
        score_scale=score_scale(submodel.observed, weights, mask),
        stopping=stopping,
        thresholds=thresholds,
        rule_ratio=ratio,
    )


@dataclass(frozen=True)
class _Closing:
    """What the closing pass left behind, so the caller assembles one record from one place."""

    submodel: Submodel
    fluctuation: Fluctuation
    mechanism: MechanismFluctuation | None
    extra: Fluctuation | None
    extra_submodel: Submodel | None
    reduced_score: float
    mechanism_score: float
    #: The same two scores on the **absolute** scale.  Carried beside the relative pair rather
    #: than recomputed by the caller because :func:`_solved` needs both, and a verdict that
    #: reached for only one of them is the defect this pair exists to prevent -- see
    #: :func:`solve_with_reduction`'s closing paragraphs.
    reduced_absolute: float
    mechanism_absolute: float
    joint: float
    steps: int
    capped: bool
    #: Under a declared rule, the ratio the closing solve itself reported, at its own pair.
    #: For the joint solve that is over all four columns; ``fluctuation.rule_ratio`` is
    #: restated over equation (8)'s two.  ``None`` under ``"relative"``.
    solver_ratio: float | None = None


def _close_at_frozen_reductions(
    data: CausalData,
    nuisance: NuisanceEstimates,
    group: TargetGroup,
    spec: TargetingSpec,
    *,
    reduced: ReducedSet,
    guard: tuple[str, ...],
    bounds: tuple[float, float],
    nuisance_bound: float,
    scaled: FloatArray,
    weights: FloatArray,
    observed: BoolArray,
    mask: BoolArray,
    response: FloatArray,
    arms: tuple[float, ...],
    targeted_g: FloatArray,
    fluctuation: Fluctuation,
    mechanism: MechanismFluctuation | None,
    extra: Fluctuation | None,
    companion: _Companion | None = None,
    max_steps: int = 20,
    blocks: StratumBlocks | None = None,
    stop: StopContext | None = None,
    tx: Transaction | None = None,
    frozen_slabs: _Companion | None = None,
) -> _Closing:
    r"""Re-solve the three equations at the reductions the influence curve will read.

    The alternation solves equation (9) at the *previous* round's reductions and equation
    (10) at the current round's *first* refit, and then refits once more before the record
    is built -- ``drtmle``'s ordering, kept.  So neither extra equation is solved at the
    arrays the reported curve is built from, and the curve's empirical mean is zero only
    insofar as the loop converged.  Mean zero is the property the whole estimator rests on,
    which is why "insofar as it converged" is not good enough: measured on a 800-row fit
    stopped after one round, the largest reported curve mean was ``3.7e-3`` against a
    standard error of ``0.105``, and nothing in the output said so.

    **Freezing the reductions makes the system triangular, and that is why this is two
    stages rather than another alternation.**  With :math:`Q_r`, :math:`g_{r,1}` and
    :math:`g_{r,2}` held fixed:

    .. code-block:: text

        (9)   Qr(a,W)/g*(a|W) (1_a - g*(a|W))       reads g* only -- no Qbar anywhere
        (10)  1_a H2(a|W; g*) (Y - Qbar*)           reads Qbar* and, if bivariate, fixed g*
        (8)   1_a/g*(a|W),  residual (Y - Qbar*)    reads both

    So equation (9) is solved first and nothing downstream can disturb it -- moving
    :math:`\bar Q^*` cannot change a term :math:`\bar Q` does not appear in -- and then (8)
    and (10) are solved for :math:`\bar Q^*` at that now-fixed :math:`g^*`, **jointly**, in one
    Newton solve over all four columns rather than by backfitting them.  Backfitting them
    converges at a rate set by how collinear the two covariates are, and that rate is not
    always usable: measured on the exact law, twenty backfitting steps left equation (10)
    at ``3.9e-4`` where one joint solve lands at ``1.5e-12``.  The *returned* submodel is
    still the two-column ``mean`` one -- ``sensitivity/omitted_variable.py`` reads
    :meth:`~cleverly.fluctuation.submodel.Submodel.column_for`, and a four-column submodel
    must not escape this function.

    No learner is refitted here, so the pass costs arithmetic; the whole point is that the
    reductions do *not* move.

    **What it does not achieve, and the docstring says so rather than the reader
    discovering it.**  Equation (9)'s covariate is :math:`Q_r/g^*`: it reads the very
    mechanism it tilts, so one :func:`~cleverly.fluctuation.mechanism.solve_mechanism` call
    zeroes the score at the covariate built from the *pre-tilt* :math:`g^*` and leaves a
    residual at the post-tilt one.  Iterating shrinks that; it does not remove it.  Whether
    that stage stopped on ``max_steps`` or on the tolerance is reported as ``capped``, so
    that a reader is not left to infer convergence from a step count that has no other way
    of saying which it was.

    **``capped`` is that and nothing more, and it routinely fires on a fit that solved
    everything.**  Redefining it as "the score this stage left is one that matters" was tried
    and reverted: the field is named for how the stage *ended*, that is the fact it records,
    and ``tests/unit/test_reduction_alternation.py`` pins a pair of fits it separates.
    Whether the score matters is :attr:`ReductionFluctuation.failure`'s question, and that
    one is answered on both of :func:`_solved`'s rulers.

    **All three equations are solved at the arrays the curve is built from.** The arrays were
    always the
    same arrays; the *expressions* were not.  This stage used to solve
    :math:`P_n[H_g (A - g^*)] = 0` at the **raw** tilted mechanism, while
    :func:`~cleverly.inference.influence.reduced_corrections` truncates :math:`g^*` inside
    its residual as well as in its denominator -- so the two coincided on every row the
    truncation left alone and differed on every row it clipped, and one clipped row of 600
    was enough to leave the reported curve uncentred by ``5.8e-4`` while this stage recorded
    ``8e-11``. ``docs/technical-reference/dr-tmle/targeting.md`` states the resulting contract.

    :func:`~cleverly.fluctuation.mechanism.solve_bounded_mechanism` is what closed it: it
    solves the score at the **truncated** tilt, which is the expression the reported curve
    carries, and this stage carries that truncated array forward.  Two things about the fix
    are easy to undo and both were measured before being written down.  Carrying
    ``mechanism.propensity`` forward is not incidental -- the raw array's clipped rows used
    to stay outside the bounds for the rest of the fit, which is *how* the disagreement
    persisted -- and clipping *after* an unconstrained solve is not the same fix: it makes
    the two expressions agree while solving neither, at ``6.8e-06`` against a bar near
    ``4e-06`` where the bound binds at the fixed point.

    :func:`~cleverly.validation.drtmle.correction_check` is the instrument that showed it,
    and it stays: it recomputes the mean of the term the curve carries from the state this
    function returns and reports its difference from the score recorded here, per arm.  What
    changed is that the difference is now zero to roundoff rather than reported as itself.
    """
    if tx is None:
        tx = Transaction(None, data, nuisance.folds)
    steps = 0
    mechanism_absolute = 0.0
    if "Q" in guard:
        for _ in range(max_steps):
            steps += 1
            tx.begin(f"closing:{steps}", "(9)")
            if tx.dispatch is None:
                solved = _solve_reduced_mechanism(
                    response,
                    targeted_g,
                    reduced,
                    weights,
                    arms,
                    bounds=bounds,
                    tol=spec.tol,
                    carry=() if companion is None else companion.mechanism_carry(bounds),
                    tx=tx,
                    blocks=blocks,
                )
            else:
                solved = tx.dispatch.solve(
                    response, targeted_g, reduced, spec.tol, None, companion, tx.step
                )
            tx.mechanism(solved)
            if tx.evaluation_failure is not None:
                companion = None
            targeted_g = solved.propensity
            if companion is not None:
                companion.take_mechanism(solved.carried)
            settled, scale = _reduced_mechanism_score(
                response,
                targeted_g,
                reduced,
                weights,
                arms,
                bounds=bounds,
                blocks=blocks,
            )
            mechanism = replace(solved, score=settled, score_scale=scale)
            tx.scores(mechanism)
            if tx.dispatch is not None:
                tx.dispatch.restated("after_update", settled, scale)
            if tx.dispatch is not None or tx.missing is not None:
                # The frozen regressions stay put, but (8) and bivariate (10)
                # read the moving denominator. Refresh the diagnostic copies
                # only. The closing decision below still reads (9) alone.
                tx.equation = "(8)"
                current = _retargeted_mechanism(nuisance, targeted_g, arms)
                design = _blocked(
                    blocks,
                    build_submodel(
                        data, current, group, bounds=bounds, nuisance_bound=nuisance_bound
                    ),
                )
                objective = _outcome_objective(fluctuation, scaled, design, weights, observed, spec)
                checkpoint = replace(
                    fluctuation,
                    score=score_columns(
                        scaled, fluctuation.targeted.observed, design.observed, weights, mask
                    ),
                    score_scale=score_scale(design.observed, weights, mask),
                    loglik=objective,
                )
                tx.scores(checkpoint)
                checkpoint_extra = None
                if extra is not None:
                    tx.equation = "(10)"
                    second = _blocked(
                        blocks,
                        reduced_outcome_submodel(
                            data.treatment, reduced, bounds=bounds, propensity=targeted_g
                        ),
                    )
                    checkpoint_extra = replace(
                        extra,
                        targeted=fluctuation.targeted,
                        score=score_columns(
                            scaled, fluctuation.targeted.observed, second.observed, weights, mask
                        ),
                        score_scale=score_scale(second.observed, weights, mask),
                        loglik=_outcome_objective(
                            checkpoint, scaled, second, weights, observed, spec
                        ),
                    )
                    tx.scores(checkpoint_extra)
                tx.equation = "(9)"
                tx.commit(
                    fluctuation.targeted,
                    targeted_g,
                    reduced,
                    frozen_slabs,
                    companion,
                    mechanism=mechanism,
                    fluctuation=checkpoint,
                    extra=checkpoint_extra,
                    closing_step=steps,
                    joint=_reduction_objective(objective, mechanism.loglik),
                )
            mechanism_absolute = _largest(settled)
            # **Deliberately the relative bar alone, and deliberately unreachable.**  This is
            # the one place in the module where ``_solved``'s absolute branch must *not* be
            # used, and the reason is what this stage is for.  The alternation's exit test
            # asks "have we iterated enough", and an absolutely negligible score answers it.
            # This stage asks something stricter: it exists so that the mean of the curve the
            # fit *reports* is zero, and it costs arithmetic rather than refits, so running
            # every step is the cheap outcome and stopping early is the expensive one.
            # Measured when the absolute branch was tried here: at ``n = 600`` the reported
            # curve's mean went from ``5.8e-7`` to ``1.5e-6``, which is
            # ``_negligible_bar(600)`` doing exactly what it says and centring the curve an
            # order of magnitude worse than this stage was built to.
            if mechanism.relative_score <= spec.tol:
                break

    # The stage ran out of steps exactly when it left the score above tolerance, so this is
    # read off the score rather than off which way the loop above ended -- one statement of
    # what happened rather than two that could drift apart.
    #
    # **Deliberately the relative bar, and deliberately not** :func:`_solved`.  Redefining this
    # as "the score it left matters" was tried and reverted: the field is named for how the
    # stage *ended*, that is what it records, and
    # ``tests/unit/test_reduction_alternation.py`` pins a pair of fits it separates.  Whether
    # the score matters is :attr:`ReductionFluctuation.failure`'s question and is answered on
    # both rulers there.
    capped = "Q" in guard and mechanism is not None and mechanism.relative_score > spec.tol

    if tx.dispatch is not None:
        assert mechanism is not None
        value = endpoint_likelihood(response, targeted_g, weights, arms)
        if (
            mechanism.loglik is None
            or not np.isfinite(value)
            or not np.isclose(value, mechanism.loglik, rtol=128 * np.finfo(float).eps, atol=0)
        ):
            raise TreatmentFailure("inconsistent endpoint treatment objective", "objective")
        mechanism = replace(mechanism, loglik=value)
    tx.begin(f"closing:{steps + 1}", "(8)" if "g" not in guard else "(8) and (10)")
    current = _retargeted_mechanism(nuisance, targeted_g, arms) if "Q" in guard else nuisance
    submodel = build_submodel(data, current, group, bounds=bounds, nuisance_bound=nuisance_bound)
    extra_submodel: Submodel | None = None
    reduced_score = 0.0

    if "g" not in guard:
        steps += 1
        fluctuation = _solve_reduction_outcome(
            scaled,
            fluctuation.targeted,
            _blocked(blocks, submodel),
            weights,
            observed,
            spec,
            warn=False,
            carry=_outcome_items(tx, spec, companion, group, bounds, nuisance_bound),
            stop=stop,
            transaction=tx,
            companion=companion,
        )
        fluctuation = tx.outcome(fluctuation, None, companion)
        if tx.evaluation_failure is not None:
            companion = None
        if companion is not None:
            companion.take_outcome(fluctuation.carried)
        if tx.policy is not None:
            design = _blocked(blocks, submodel)
            fluctuation = _restated_outcome_score(
                fluctuation,
                scaled=scaled,
                targeted=fluctuation.targeted,
                submodel=design,
                weights=weights,
                mask=mask,
                stopping=spec.stopping,
                stop=stop,
            )
            tx.scores(fluctuation)
            fluctuation = replace(
                fluctuation,
                loglik=_outcome_objective(fluctuation, scaled, design, weights, observed, spec),
            )
        return _Closing(
            submodel=submodel,
            fluctuation=fluctuation,
            mechanism=mechanism,
            extra=extra,
            extra_submodel=None,
            reduced_score=0.0,
            mechanism_score=0.0 if mechanism is None else mechanism.relative_score,
            reduced_absolute=0.0,
            mechanism_absolute=0.0 if mechanism is None else mechanism_absolute,
            joint=_reduction_objective(
                fluctuation.loglik, 0.0 if mechanism is None else mechanism.loglik
            ),
            steps=steps,
            capped=capped,
            solver_ratio=fluctuation.rule_ratio,
        )

    extra_submodel = reduced_outcome_submodel(
        data.treatment, reduced, bounds=bounds, propensity=targeted_g
    )
    # **Jointly**, not by backfitting them. Equations (8) and (10) fluctuate the same
    # `Qbar` along two covariates, so one Newton solve over all four columns drives all
    # four scores to machine precision at once, where alternating them converges at a rate
    # set by how collinear the covariates are -- measured on the exact law at 3.9e-4 after
    # twenty backfitting steps against 1.5e-12 from one joint solve. The *returned*
    # submodel stays the two-column `mean` one either way: `column_for` is what
    # `sensitivity/omitted_variable.py` reads, and a four-column submodel must not escape.
    steps += 1
    outcome_blocks = _blocked(blocks, submodel)
    extra_blocks = _blocked(blocks, extra_submodel)
    joint = _solve_reduction_outcome(
        scaled,
        fluctuation.targeted,
        _stacked(outcome_blocks, extra_blocks),
        weights,
        observed,
        spec,
        warn=False,
        # Four columns here too: the companion is fluctuated along the same stack, so its
        # endpoint is the same map of its own initial fit rather than an approximation of
        # one taken from the two-column submodel this function returns.
        carry=_outcome_items(tx, spec, companion, group, bounds, nuisance_bound),
        stop=stop,
        transaction=tx,
        companion=companion,
    )
    joint = tx.outcome(joint, None, companion)
    if tx.evaluation_failure is not None:
        companion = None
    if companion is not None:
        companion.take_outcome(joint.carried)
    if tx.policy is not None:
        joint = replace(
            joint,
            loglik=_outcome_objective(
                joint, scaled, _stacked(outcome_blocks, extra_blocks), weights, observed, spec
            ),
        )
    width = outcome_blocks.dim
    settled = score_columns(scaled, joint.targeted.observed, outcome_blocks.observed, weights, mask)
    settled_q = score_columns(scaled, joint.targeted.observed, extra_blocks.observed, weights, mask)
    scale_q = score_scale(extra_blocks.observed, weights, mask)
    fluctuation = _column_block(
        joint,
        slice(None, width),
        names=outcome_blocks.names,
        score=settled,
        score_scale=score_scale(outcome_blocks.observed, weights, mask),
    )
    extra = _column_block(
        joint,
        slice(width, None),
        names=extra_blocks.names,
        score=settled_q,
        score_scale=scale_q,
    )
    tx.scores(fluctuation)
    tx.scores(extra)
    reduced_score = relative_score(settled_q, scale_q)
    if spec.stopping != "relative":
        # The joint solve judged all four columns at its own pair. Equation (8) is judged by
        # its two, and equation (10) keeps its own ruler, so each record carries the
        # thresholds and the ratio of its own columns at this pair (`rule_ratio_at`).
        assert stop is not None
        outcome_thresholds, outcome_ratio = _rule_state(
            scaled, joint.targeted, outcome_blocks, weights, mask, settled, stop, spec.stopping
        )
        extra_thresholds, extra_ratio = _rule_state(
            scaled, joint.targeted, extra_blocks, weights, mask, settled_q, stop, spec.stopping
        )
        fluctuation = replace(fluctuation, thresholds=outcome_thresholds, rule_ratio=outcome_ratio)
        extra = replace(extra, thresholds=extra_thresholds, rule_ratio=extra_ratio)
        tx.scores(fluctuation)
        tx.scores(extra)

    return _Closing(
        submodel=submodel,
        fluctuation=fluctuation,
        mechanism=mechanism,
        extra=extra,
        extra_submodel=extra_submodel,
        reduced_score=reduced_score,
        mechanism_score=0.0 if mechanism is None else mechanism.relative_score,
        reduced_absolute=float(np.max(np.abs(settled_q))) if settled_q.size else 0.0,
        mechanism_absolute=0.0 if mechanism is None else mechanism_absolute,
        joint=_reduction_objective(joint.loglik, 0.0 if mechanism is None else mechanism.loglik),
        steps=steps,
        capped=capped,
        solver_ratio=joint.rule_ratio,
    )


def _propensity_from(
    values: FloatArray, arms: tuple[float, ...], *, simplex: bool = True
) -> Propensity:
    """A targeted mechanism written as ``Propensity`` without disturbing binary arithmetic.

    The carrier rule decides the form: one column is the two-arm complement form, and arm 0
    is built as its complement; ``(n, K)`` is kept whole with the ``simplex`` flag of the
    mechanism it was tilted from, so a composite mechanism stays off the simplex at two
    arms.
    """
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        if len(arms) != 2:
            raise ValueError(f"a one-column mechanism requires two arms; got {list(arms)}")
        array = np.column_stack([1.0 - array, array])
        return Propensity(array, arms)
    return Propensity(array, arms, simplex=simplex)


def _retargeted_mechanism(
    nuisance: NuisanceEstimates,
    targeted: FloatArray,
    arms: tuple[float, ...],
    inner: tuple[FloatArray, ...] | None = None,
) -> NuisanceEstimates:
    r"""``nuisance`` with the mechanism replaced by the tilted one, for the covariate only.

    Built here and thrown away with the alternation: the targeted mechanism belongs on the
    fluctuation, never on ``result.nuisance``, so that the nuisance diagnostics go on
    describing the model that was fitted.  The complement form is
    :meth:`~cleverly.estimators._nuisance.Propensity.bounded`'s two-arm rule arriving one
    step earlier -- the tilt moves one probability and the other arm is its complement.

    ``inner`` is the foldwise slabs' mechanisms, each moved at the **same** ``epsilon``
    along its own covariate -- see :attr:`~cleverly.fluctuation.mechanism.
    MechanismFluctuation.carried`.  ``None`` on every pooled fit, where
    :attr:`~cleverly.estimators._nuisance.NuisanceEstimates.inner` is ``None`` and this
    replaces nothing.

    Only the **treatment** mechanism arrives here.  Missing-outcome targeting keeps the
    observation mechanism separate and tilts it in
    :class:`ObservationMechanismFluctuation`, so there is no joint :math:`g_a(W)\pi_a(W)`
    for the complement rule above to be wrong about.
    """
    simplex = nuisance.propensity.simplex
    updated = replace(nuisance, propensity=_propensity_from(targeted, arms, simplex=simplex))
    if inner is None or nuisance.inner is None:
        return updated
    return replace(
        updated,
        inner=replace(
            nuisance.inner,
            propensity=tuple(_propensity_from(each, arms, simplex=simplex) for each in inner),
        ),
    )


def _reduction_inputs(
    nuisance: NuisanceEstimates,
    targeted: InitialFit,
    mechanism: FloatArray,
    reduced: ReducedSet,
    slabs: _Companion | None = None,
    companion: _Companion | None = None,
) -> NuisanceEstimates:
    """The nuisances a refit of the reduced regressions is taken *relative to*.

    The targeted pair rather than the initial one, which is the whole of what makes this an
    alternation rather than three equations solved at arrays fixed in advance.  ``folds``,
    the scaler and the weights travel unchanged, so the refit is out of fold on the same
    split the primary fits used.

    ``reduced`` is the current complete set. Family-specific refits carry its unrequested
    regressions forward, so a mechanism-only refit does not restore a stale ``qr`` and a
    ``qr``-only refit does not restore stale ``gr1`` or ``gr2`` values.

    ``slabs`` moves the foldwise slabs' outcome regressions and reduced sets along with it,
    for the reason the refit reads the targeted pair at all: equations (9) and (10) are
    stated at the targeted collection, so a foldwise refit taken at slabs still sitting at
    their **initial** values would be conditioning on a different state from the one it
    evaluates at.  The slab mechanisms are already on ``nuisance``
    (:func:`_retargeted_mechanism`).  ``None`` on every pooled fit.

    ``companion`` moves the evaluation rows' copies for exactly that reason a second time: a
    reduced regression is a regression **on** a primary prediction, so the companion design
    a fold's model predicts at has to be that fold's *current* state.  Handing it the
    initial arrays would evaluate the round's reduction at a mechanism no round was at, and
    every array would still be in range.
    """
    del mechanism  # already written onto `nuisance` by `_retargeted_mechanism`
    updated = replace(nuisance, outcome=targeted, reduced=reduced, companion=None)
    if companion is not None:
        updated = replace(updated, companion=companion.record())
    if slabs is None or nuisance.inner is None:
        return updated
    return replace(
        updated,
        inner=replace(nuisance.inner, outcome=tuple(slabs.outcome), reduced=tuple(slabs.reduced)),
    )


def _column_block(
    joint: Fluctuation,
    columns: slice,
    *,
    names: tuple[str, ...],
    score: FloatArray,
    score_scale: FloatArray,
) -> Fluctuation:
    """One equation block of a :func:`_stacked` solve, with every per-column field cut to it.

    The stacked solve carries one entry per column in ``epsilon``, ``score_initial``,
    ``epsilon_std_error`` and ``absolute_score_weights``.  Each block keeps only its own
    columns, so the block's arrays agree with its ``names``.  The support report reads
    ``absolute_score_weights`` against ``names``.  A block that kept the stacked weights
    reported every doubly-robust fit as ``SCORE_LOAD_SHAPE_MISMATCH``.
    """

    def cut(values: FloatArray | None) -> FloatArray | None:
        return None if values is None else np.asarray(values, dtype=float)[..., columns]

    return replace(
        joint,
        epsilon=np.asarray(joint.epsilon, dtype=float)[columns],
        names=names,
        score=score,
        score_scale=score_scale,
        score_initial=cut(joint.score_initial),
        epsilon_std_error=cut(joint.epsilon_std_error),
        absolute_score_weights=cut(joint.absolute_score_weights),
    )


def _stacked(first: Submodel, second: Submodel) -> Submodel:
    """The two outcome covariates side by side, for one Newton solve over both equations.

    Used only inside :func:`_close_at_frozen_reductions` and the missing-outcome loop, and
    never returned: it has four columns, and
    :attr:`~cleverly.fluctuation.submodel.Submodel.arm_columns` on a wider submodel would say
    something ``sensitivity/omitted_variable.py``'s Riesz representer does not expect.  The
    arm mapping is carried over from ``first``.  Under a declared stopping rule,
    :func:`~cleverly.fluctuation.iterative._rule_state` reads it to give the arm columns of
    ``first`` the full arm curve as their contribution, and the columns of ``second`` the
    score column.

    Neither covariate may carry a fitting form: no reduction pairs with the continuous-dose
    working model, the one submodel that has one.
    """
    if first.fitting is not None or second.fitting is not None:
        raise ValueError("stacking a submodel that carries a fitting form is not supported")
    return Submodel(
        np.hstack([first.observed, second.observed]),
        {arm: np.hstack([first.arms[arm], second.arms[arm]]) for arm in first.arms},
        first.names + second.names,
        first.group,
        dict(first.arm_columns),
        dict(first.contrast_columns),
    )
