r"""Solving the fluctuation: the targeting step.

Given an initial outcome regression and a clever covariate, find the
:math:`\epsilon` that maximises the (quasi-)likelihood along the submodel.  For a
logistic fluctuation this is a weighted logistic regression with the initial
prediction as an offset, solved here by Newton--Raphson with an explicit Hessian
and a backtracking line search.

Why not hand this to :mod:`statsmodels` or scikit-learn?  Neither exposes a
regression with an *offset* and no intercept, which is exactly what the submodel
requires; and the problem is one- or two-dimensional with a closed-form Hessian,
so a direct Newton solve is both faster and more accurate than a general-purpose
optimiser.  A brute-force grid search is used as a reference in the tests.

Because the solution is a maximum-likelihood estimate *within* the submodel, its
score is exactly zero -- meaning the resulting estimator solves the efficient
influence-function equation.  When the targeted predictions hit the ``[0, 1]``
boundary the score can fail to vanish; the outer loop then re-fluctuates from the
updated fit, which is what makes this the "iterative" TMLE.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, cast

import numpy as np
from scipy.optimize import brentq

from .._typing import BoolArray, FloatArray, FluctuationKind, IntArray
from .._warnings import warn as _warn
from ..data.weighting import positive_rows
from ..exceptions import ConvergenceWarning, MethodConfigurationError
from ..utils.bounds import OutcomeFloor, bound, combined_floor, expit, logit
from ._basis import RULE_TOL, FreeBasis, WalkState, Whitening
from ._score import (
    LINEAR_RULE_REFUSAL,
    NO_ROOT_WARNING,
    STOP_CONTEXT_MISSING,
    BestIterate,
    Separation,
    StopContext,
    absolute_score_weights,
    certified_root,
    iterate_norm,
    quasi_loglik,
    relative_score,
    rule_contributions,
    rule_ratio_at,
    ruled_warning,
    score_columns,
    score_scale,
    separated_columns,
    separated_rows,
)
from .node_arms import is_lazy
from .submodel import Submodel, check_arms, fitting_form

__all__ = [
    "CarryItem",
    "Fluctuation",
    "FoldFluctuation",
    "InitialFit",
    "apply_logistic",
    "check_matching_arms",
    "dominant_failure",
    "solve_fluctuation",
]

TargetingLabel = Literal["iterative", "one_step", "linear"]

#: One item of ``carry``: a further initial fit moved by the same steps as the fitted one.
#:
#: A bare :class:`InitialFit` travels along the **production** submodel.  A
#: ``(fit, submodel)`` pair travels along one of its own, which is what an *evaluation
#: companion* and a foldwise DR-TMLE slab need: a companion's rows are not the fitted rows,
#: and a slab's covariate is built from its own fold's reduced regressions, so ``1_a / g^*``
#: there is a different array even though ``epsilon`` is the same number.  Both are moved by
#: the identical step sequence, which is the whole reason either goes through the solver
#: rather than being reconstructed from ``(initial, epsilon)`` afterwards -- see
#: :attr:`Fluctuation.carried`.
CarryItem: TypeAlias = "InitialFit | tuple[InitialFit, Submodel]"

#: How a targeting step failed, when it did.  Naming the mode matters because the
#: fixes differ: ``separation_suspected`` and ``bounds_pinned`` point at positivity,
#: ``singular_hessian`` at a rank-deficient clever covariate (two columns that are
#: multiples of one another), and ``max_iter_reached`` at a tolerance that is simply
#: too tight for the conditioning of the problem.  ``bound_excludes_data`` is set by the
#: bounded node fluctuation of a longitudinal fit (``node_bounds=``), which checks that the
#: score equation has a root before it runs a step.  ``newton_stalled`` and
#: ``cell_separated`` are set by the separable-effects targeting
#: (:mod:`cleverly.longitudinal.separable`): its fallbacks stopped short, or a cell's score is
#: solved only at a hazard of zero or one, beyond the outcome floor.
#:
#: These are *reported*, not raised.  Raising would break the sensitivity sweeps that
#: deliberately push the truncation bound into bad territory to show what happens.
TargetingFailure = Literal[
    "singular_hessian",
    "line_search_exhausted",
    "nonfinite_step",
    "separation_suspected",
    "bounds_pinned",
    "max_iter_reached",
    "bound_excludes_data",
    "newton_stalled",
    "cell_separated",
]

#: ``|epsilon|`` past which the fluctuation is treated as running away, which is what
#: separation looks like from here: the logistic MLE is at infinity, so every Newton
#: step moves further out and the targeted predictions pin against the outcome floor.
_SEPARATION_EPSILON = 30.0
#: Reciprocal condition number below which the Hessian is treated as singular.
_ILL_CONDITIONED = 1e-12

_FAILURE_TEXT: dict[str, str] = {
    "singular_hessian": (
        "the Newton Hessian was singular or near-singular, so epsilon is barely "
        "identified; usually two clever-covariate columns that are nearly collinear"
    ),
    "line_search_exhausted": (
        "the line search halved 30 times without improving the quasi-likelihood, which "
        "means the Newton direction was not a descent direction at working precision"
    ),
    "nonfinite_step": (
        "the Newton step was not finite, typically an infinite clever covariate from a "
        "propensity at zero or one"
    ),
    "separation_suspected": (
        "epsilon ran away, the signature of separation: the logistic MLE within the "
        "submodel is at infinity, so no finite fluctuation solves the score equation"
    ),
    "bounds_pinned": (
        "the targeted predictions are pinned against the outcome floor or ceiling, so "
        "further fluctuation cannot move the score; check positivity"
    ),
    "max_iter_reached": (
        "the iteration cap was reached with the score still above tolerance; the fit may "
        "simply need more iterations, or the tolerance may be tighter than the "
        "conditioning of the problem supports"
    ),
    "bound_excludes_data": (
        "a declared node bound excludes the weighted mean outcome of the node's followers, "
        "so no fluctuation inside the bound solves the score equation; widen node_bounds "
        "at that node"
    ),
    "newton_stalled": (
        "the iterative and Newton steps of a separable hazard fit stopped lowering the "
        "relative score; the reported state is the best one reached"
    ),
    "cell_separated": (
        "a hazard that the targets move solves its score only at zero or one, because the "
        "rows of one cell hold no event of that cause (or only events); the outcome "
        "floor stops the fluctuation short, as separation does in a logistic fit"
    ),
}


@dataclass
class NewtonDetail:
    """What the inner Newton solve saw, kept rather than discarded.

    The Hessian is formed on every iteration and was previously thrown away, which
    left no way to tell an ill-conditioned clever covariate from a merely slow one.
    """

    failure: TargetingFailure | None = None
    hessian_condition: float = float("nan")
    epsilon_std_error: FloatArray | None = None
    loglik: float = float("nan")
    #: The Newton steps taken, counted by :func:`_newton_logistic` only.
    iterations: int = 0

    def observe(self, hessian: FloatArray) -> None:
        """Record the conditioning and the coefficient standard errors."""
        try:
            self.hessian_condition = float(np.linalg.cond(hessian))
        except np.linalg.LinAlgError:  # pragma: no cover - non-finite Hessian
            self.hessian_condition = float("inf")
        if not np.isfinite(self.hessian_condition) or (
            self.hessian_condition > 1.0 / _ILL_CONDITIONED
        ):
            self.failure = "singular_hessian"
            self.epsilon_std_error = None
            return
        try:
            self.epsilon_std_error = np.sqrt(np.abs(np.diag(np.linalg.inv(hessian))))
        except np.linalg.LinAlgError:  # pragma: no cover - guarded by the condition
            self.epsilon_std_error = None


#: Relative slack allowed when checking that a Newton step did not reduce the
#: quasi-log-likelihood.  See :func:`_newton_logistic` for why it must be relative.
_LINE_SEARCH_SLACK = 1e-11


@dataclass(frozen=True)
class InitialFit:
    """The initial outcome regression, at the observed treatment and at each arm.

    ``arms`` maps a treatment level to the predictions obtained by setting the treatment
    to that level for everybody, so a binary treatment carries ``{0.0: ..., 1.0: ...}``.
    Keying them rather than naming two fields is what lets :meth:`started`,
    :func:`apply_logistic`, :func:`~cleverly.fluctuation.submodel.restrict` and the
    row-slicing helpers be written once without counting arms.

    Every array lives on the ``[0, 1]`` scale: for a binary outcome that is the natural
    scale, and for a continuous one it is the scaled outcome (see
    :class:`cleverly.utils.bounds.OutcomeScaler`).
    """

    observed: FloatArray
    arms: dict[float, FloatArray]

    def __post_init__(self) -> None:
        check_arms(self.observed, self.arms, "initial fit")

    def map_arms(self, fn: Callable[[FloatArray], FloatArray]) -> InitialFit:
        """Apply ``fn`` to the observed predictions and to every arm's, keys preserved.

        An arm held as the observed array itself, as a longitudinal node's regimen arm is,
        gets the observed result rather than a second call of ``fn`` on the same array, so the
        two stay one array.  ``fn`` must therefore be a function of its argument alone, with no
        state between calls; every caller passes such a function.
        """
        if is_lazy(self.arms):
            raise TypeError(
                "a continuous MSM's node predictions are read a row tile at a time; map_arms "
                "would build every node's full-length vector (restrict, clip or step them "
                "instead, X142 9z)"
            )
        observed = fn(self.observed)
        return InitialFit(
            observed,
            {
                level: observed if values is self.observed else fn(values)
                for level, values in self.arms.items()
            },
        )

    def started(self, floor: OutcomeFloor) -> InitialFit:
        """The predictions a solve starts from: clipped, unless the fit is already targeted."""
        return self._clipped(floor) if floor.clips_start else self

    def stepped(self, floor: OutcomeFloor) -> InitialFit:
        """The predictions after a step: clipped again only when the floor says so."""
        return self._clipped(floor) if floor.every_step else self

    def _clipped(self, floor: OutcomeFloor) -> InitialFit:
        lower, upper = floor.lower, floor.upper
        if is_lazy(self.arms):
            return InitialFit(
                bound(self.observed, lower, upper),
                cast("Any", self.arms).shrink(lower, upper),
            )
        return self.map_arms(lambda values: bound(values, lower, upper))

    def restrict(self, index: IntArray) -> InitialFit:
        """The rows ``index`` of this fit, the arms included."""
        if is_lazy(self.arms):
            return InitialFit(self.observed[index], cast("Any", self.arms).restrict(index))
        return self.map_arms(lambda values: values[index])

    @property
    def levels(self) -> tuple[float, ...]:
        """The arm levels, ascending."""
        return tuple(sorted(self.arms))

    @property
    def n(self) -> int:
        return int(self.observed.shape[0])


def dominant_failure(reasons: Sequence[str], failed: Sequence[int]) -> TargetingFailure | None:
    """The most common failure mode across folds, for the summary line.

    A single label cannot describe ten folds, so the per-fold detail stays on
    :attr:`Fluctuation.folds`; this is only what to print when there is room for one word.

    Read by :meth:`cleverly.TMLE._solve_by_fold`, the one fold-targeting path, because a
    fit that reports the *first* fold's reason rather than the prevailing one is reporting
    whichever fold the scheduler returned first, which is not a property of the fit.
    """
    if not failed:
        return None
    modes = [reasons[index] for index in failed if reasons[index] != "unknown"]
    if not modes:
        return "max_iter_reached"
    return cast("TargetingFailure", max(set(modes), key=modes.count))


@dataclass(frozen=True)
class FoldFluctuation:
    """One validation fold's contribution to a cross-validated targeting step.

    Recorded so a CV-TMLE fit can be inspected fold by fold.  A fluctuation
    coefficient that swings wildly across folds is the signature of an unstable
    clever covariate -- something the pooled ``epsilon`` averages away and hides.

    Parameters
    ----------
    index : ndarray
        Row positions of this validation fold, into the fitted sample.
    epsilon : ndarray
        Fluctuation coefficients solved on this fold alone, one per clever-covariate
        column.
    score : ndarray
        Solved score per column over this fold's rows, the fold's own estimating
        equation.
    converged : bool
        Whether this fold's own solve reached its tolerance.
    n_iter : int
        Solver iterations this fold took.
    trace : tuple of float
        Relative score norm through this fold's solve.
    score_scale : ndarray or None
        Per-column largest score this fold's rows could produce, or ``None`` when the
        solver reported no scale.
    thresholds : ndarray or None
        Under a declared stopping rule, the threshold of each score column on this fold's
        rows, whose unit count is the fold's own; ``None`` under ``"relative"``.
    rule_ratio : float or None
        Under a declared rule, the largest score over its threshold on this fold; the fold
        met the rule when it is at most one.  ``None`` under ``"relative"``.
    best_iterate : int or None
        Under ``iterate="best"``, the index of the iterate this fold reports, as
        :attr:`Fluctuation.best_iterate`; ``None`` under ``iterate="last"``.
    outcome_floor : OutcomeFloor or None
        The interval this fold's predictions were clipped into, resolved from its own rows.
    separation : Separation or None
        As :attr:`Fluctuation.separation`, for the rows of ``index``.

    Attributes
    ----------
    n : int
    score_norm : float
    relative_score_norm : float

    See Also
    --------
    cleverly.fluctuation.Fluctuation : The targeting step these folds make up.
    """

    index: IntArray
    epsilon: FloatArray
    score: FloatArray
    converged: bool
    n_iter: int
    #: Complete relative-score trajectory for this fold. ``trace[0]`` is the score before
    #: its first update, under the same contract as :attr:`Fluctuation.trace`.
    trace: tuple[float, ...] = ()
    #: Component-wise scale used to decide whether this fold reached its score root.
    score_scale: FloatArray | None = None
    #: The fold's thresholds and rule ratio under a declared stopping rule.
    thresholds: FloatArray | None = None
    rule_ratio: float | None = None
    #: The index of the reported iterate under ``iterate="best"``.
    best_iterate: int | None = None
    outcome_floor: OutcomeFloor | None = None
    separation: Separation | None = None

    @property
    def rooted(self) -> bool:
        """Whether this fold's score equation has a finite solution."""
        return self.separation is None

    @property
    def n(self) -> int:
        """How many rows this validation fold holds."""
        return int(self.index.shape[0])

    @property
    def score_norm(self) -> float:
        """Largest absolute score component, on the outcome rescaled to [0, 1].

        Multiply by the scaler's span for the outcome's own units, as the score check does.
        """
        return float(np.max(np.abs(self.score))) if self.score.size else 0.0

    @property
    def relative_score_norm(self) -> float:
        """Largest score component relative to its maximum possible magnitude."""
        if self.score.size == 0:
            return 0.0
        if self.score_scale is None:
            return self.score_norm
        return float(np.max(np.abs(self.score) / np.maximum(self.score_scale, 1e-300)))


@dataclass(frozen=True)
class Fluctuation:
    """The result of a targeting step.

    Parameters
    ----------
    epsilon : ndarray
        Fitted fluctuation coefficients, one per clever-covariate column.
    targeted : InitialFit
        Targeted predictions at the observed treatment, and at ``A = 1`` / ``A = 0``.
    score : ndarray
        Mean of ``w * h * (Y - Q*)`` per column -- the estimating equation the
        targeting step is meant to zero out.  Reported rather than asserted so
        :mod:`cleverly.validation.score` can check it against the standard error.
    converged : bool
        Whether the *relative* score norm reached ``tol``.
    n_iter : int
        Outer iterations of the solver: Newton steps for ``"iterative"``, walk steps
        for ``"one_step"``, ``1`` for ``"linear"``.
    trace : tuple of float
        Relative score norm through one solve.  ``trace[0]`` is always the score at
        ``epsilon = 0``, whichever solver ran.  Empty when this object aggregates several
        independent fold solves; their complete trajectories are in ``folds``.
    method : {"iterative", "one_step", "linear"}
        Which solver produced this step.
    names : tuple of str
        Name of each clever-covariate column, in the order ``epsilon`` reports them.
    carried : tuple of InitialFit
        Further initial fits moved along the **same** submodel by the **same** steps, in
        the order they were passed as ``carry``.  Empty on every fit that did not ask for
        one.  :class:`~cleverly.DRTMLE` asks for them with an ``evaluation=`` companion and
        with ``reduced_crossfit="foldwise"``.

        It exists because a step sequence cannot be reconstructed from its endpoint.  The
        solve applies :func:`apply_logistic` once per Newton step and may clip after each,
        so a caller holding ``(initial, epsilon)`` recovers ``targeted`` only when no
        intermediate iterate touched the outcome floor -- and the fits that reach it are
        exactly the weak-overlap ones a reference construction is compared on.  Carrying the
        arrays *through* the solver is the only way to move them by the transformation that
        was actually applied rather than by one that usually equals it.
    score_scale : ndarray or None
        Per-column ``mean(|w * h|)``, the largest the score could possibly be given
        that the residual is bounded by one on the ``[0, 1]`` outcome scale.  Dividing
        by it turns the score into a dimensionless quantity, which is what makes a
        single default tolerance meaningful across problems whose clever covariates
        differ by orders of magnitude.
    folds : tuple of FoldFluctuation
        Per-fold detail, populated only by the cross-validated (``targeting_scheme=
        "fold"``) targeting step and empty otherwise.
    score_initial : ndarray or None
        The score *before* targeting.  Reported so the reader can see how far
        the step actually moved: a score that started near zero means the initial fit
        already solved the equation and targeting had nothing to do, which is a
        different situation from one that started large and was driven down.
    n_solver_calls : int
        How many times a solver was invoked -- ``1`` for a pooled fit, and one per
        fold for a fold-targeted one, where ``n_iter`` is the sum across folds and on
        its own would be indistinguishable from a single long solve.
    failure : str or None
        Why the step stopped, when it did not converge.  ``None`` when it converged.
    hessian_condition : float
        Condition number of the last Newton Hessian.  Large means the clever
        covariate columns are nearly collinear and ``epsilon`` is barely identified.
    epsilon_std_error : ndarray or None
        Standard errors of the fluctuation coefficients from the inverse Hessian.
        A diagnostic only: the parameter's inference comes from the influence curve,
        not from ``epsilon``.
    loglik : float
        Quasi-log-likelihood at the fitted ``epsilon``.  The submodel is fit by
        maximising it, so it must not decrease along the path.
    mechanism : object or None
        The treatment-mechanism half of the targeting, for a group whose parameter is
        defined through the mechanism.
    projection : object or None
        The working model's coefficients for an ``msm`` group whose link makes the
        clever covariate depend on them.
    reduction : object or None
        Equation (10)'s fluctuation and the reduced regressions it was solved against,
        for a :class:`~cleverly.DRTMLE` fit.
    absolute_score_weights : ndarray or None
        ``abs(w_i * h_ij)`` on the rows this outcome-score solve used. ``None`` on a
        fluctuation built by hand and on the blip projection's pre-node solves, whose loads no
        report reads.
    stopping : str
        The rule that judged ``converged``: ``"relative"`` (the shipped test against
        ``tol``), ``"scaled_var"`` or ``"sample_size"``.
    thresholds : ndarray or None
        Under a declared rule, the threshold of each score column at the reported fit,
        in the outcome's units; the rule is met when ``|score| * span`` is at most the
        threshold in every column.  For a basis the user codes the thresholds describe each
        column alone and ``rule_ratio`` decides.  ``None`` under ``"relative"``.
    rule_ratio : float or None
        Under a declared rule, ``max_j |P_n S_j| * span / threshold_j`` at the reported fit
        (:func:`~cleverly.fluctuation._score.rule_ratio_at`); the rule is met when it is at
        most one.  For a basis the user codes it is the largest ratio over every combination of
        the columns (:meth:`~cleverly.fluctuation._basis.FreeBasis.rule`).  The outer exits
        of the alternating engines read it.  A ratio is valid only at the pair it was computed
        at, so an engine that moves the fit after a solve restates it.  ``None`` under
        ``"relative"``.
    best_iterate : int or None
        Under ``iterate="best"``, the index of the iterate the fit reports (``0`` is the
        initial fit, taken only when the walk took no step).  ``n_iter`` and ``trace`` describe
        the whole walk. A bounded free-basis walk reports the passing step if one exists,
        otherwise the first minimum of the whitened score norm. ``None`` under ``iterate="last"``.
    outcome_floor : OutcomeFloor or None
        The interval the outcome predictions were clipped into
        (:class:`~cleverly.utils.bounds.OutcomeFloor`).  A solve that continues from a
        targeted fit keeps the pair its first call resolved.  ``None`` for the linear
        fluctuation.
    separation : Separation or None
        ``None`` when the score equation has a finite solution.  Otherwise the rows whose
        fitted values ran to an end of the range and the columns that have no solution
        (:class:`~cleverly.fluctuation._score.Separation`).  A fold-targeted fit joins those
        of its folds, and records each fold's own.
    variance_mechanism : object or None
        The calibrated variance propensity this group's curve and arm counts read
        (:class:`~cleverly.estimators._propensity_calibration.VarianceMechanism`), or ``None``
        when they read the fitted mechanism.  Targeting never reads it.

    Attributes
    ----------
    score_norm : float
    relative_score_norm : float
    initial_score_norm : float

    See Also
    --------
    cleverly.fluctuation.FoldFluctuation : One validation fold's own solve.
    cleverly.estimators.TMLEResult : The fit these are read out of.
    """

    epsilon: FloatArray
    targeted: InitialFit
    score: FloatArray
    converged: bool
    n_iter: int
    trace: tuple[float, ...]
    method: TargetingLabel
    names: tuple[str, ...]
    carried: tuple[InitialFit, ...] = ()
    score_scale: FloatArray | None = None
    folds: tuple[FoldFluctuation, ...] = ()
    score_initial: FloatArray | None = None
    n_solver_calls: int = 1
    failure: TargetingFailure | None = None
    hessian_condition: float = float("nan")
    epsilon_std_error: FloatArray | None = None
    loglik: float = float("nan")
    #: The treatment-mechanism half of the targeting, for a group whose parameter is
    #: defined through the mechanism (today only ``ipsi``); ``None`` for every other
    #: group, whose targeting is finished when this fluctuation converges.  Carried
    #: here rather than on the nuisances so that ``result.nuisance.propensity`` stays
    #: the initial cross-fitted mechanism, exactly as ``outcome`` stays the initial
    #: regression -- see :mod:`cleverly.fluctuation.mechanism`.
    mechanism: Any | None = None
    #: The coefficients of a log-ratio conditional contrast and how the alternation that
    #: found them went, since its clever covariate depends on them; ``None`` for every
    #: other group, a working model's included.  A sibling of ``mechanism`` above and
    #: carried for the same reason -- it is the other half of a targeting step that has
    #: two -- but *not* the same kind of object: the mechanism is a nuisance that was
    #: tilted, while this is the reported parameter, solved for rather than fluctuated.
    #: See :func:`~cleverly.estimators.targeting.solve_with_projection`.
    projection: Any | None = None
    #: The extra half of a doubly-robust fit: equation (10)'s fluctuation, the reduced
    #: regressions it was solved against, and the mechanism tilt of equation (9).  ``None``
    #: for every fit that is not a :class:`~cleverly.DRTMLE`.  A third sibling of the two
    #: above, carried here for the same reason and with the same consequence -- neither the
    #: targeted mechanism nor the refitted reductions are written back onto the nuisances,
    #: so ``result.nuisance`` keeps describing the models that were actually fitted.
    #: See :func:`~cleverly.estimators.targeting.solve_with_reduction`.
    reduction: Any | None = None
    #: Absolute per-row score weights, ``abs(w_i * h_ij)``, on exactly the rows used by
    #: this outcome-score solve.  Stored because stratified, fold-evaluated, fold-targeted,
    #: log-ratio contrast, and doubly-robust fits can use a covariate or scoring measure that
    #: cannot be reconstructed from ``result.nuisance``.  ``None`` on a fluctuation built by
    #: hand and on the blip projection's pre-node solves
    #: (:func:`~cleverly.fluctuation._stacked.solve_stacked`), whose loads no report reads.
    absolute_score_weights: FloatArray | None = None
    #: The stopping rule that judged ``converged``.  ``"relative"`` is the shipped test of
    #: the relative score norm against ``tol``.
    stopping: str = "relative"
    #: The per-column threshold of a declared rule at the reported fit, in the outcome's
    #: units.  ``None`` under ``"relative"``.
    thresholds: FloatArray | None = None
    #: The largest score over its threshold at the reported fit, under a declared rule.
    #: ``None`` under ``"relative"``.
    rule_ratio: float | None = None
    #: The index of the reported iterate under ``iterate="best"``; ``None`` under ``"last"``.
    best_iterate: int | None = None
    #: The interval the outcome predictions were clipped into, and the counts it was resolved
    #: from.  ``None`` for the linear fluctuation, which clips nothing.
    outcome_floor: OutcomeFloor | None = None
    #: The rows and columns of a score equation without a finite solution, or ``None`` when it
    #: has one.  A floor that clips after every step is not
    #: checked, because the score it leaves open says the same.
    separation: Separation | None = None
    #: The calibrated variance propensity this group's curve and arm counts read
    #: (:class:`~cleverly.estimators._propensity_calibration.VarianceMechanism`, X151-F18), or
    #: ``None`` when they read the fitted mechanism. Targeting never reads it. Carried here so
    #: that a later reading of the curve, such as a sensitivity analysis at its null, reads the
    #: same propensity the report did.
    variance_mechanism: Any | None = None

    @property
    def rooted(self) -> bool:
        """Whether the score equation has a finite solution."""
        return self.separation is None

    @property
    def score_norm(self) -> float:
        """Largest absolute score component, on the outcome rescaled to [0, 1].

        Multiply by the scaler's span for the outcome's own units, as the score check does.
        """
        return float(np.max(np.abs(self.score))) if self.score.size else 0.0

    @property
    def relative_score_norm(self) -> float:
        """Largest score component relative to its maximum possible magnitude."""
        if self.score.size == 0:
            return 0.0
        if self.score_scale is None:
            return self.score_norm
        return float(np.max(np.abs(self.score) / np.maximum(self.score_scale, 1e-300)))

    @property
    def initial_score_norm(self) -> float:
        """Largest absolute score component before targeting."""
        if self.score_initial is None or self.score_initial.size == 0:
            return float("nan")
        return float(np.max(np.abs(self.score_initial)))

    def start_from(self, initial: InitialFit) -> FloatArray:
        """The observed predictions this step started from, given the initial fit it read.

        Parameters
        ----------
        initial : InitialFit
            The initial outcome fit, before any clip.

        Returns
        -------
        ndarray
            Its predictions at the observed treatment, clipped as the solve clipped them,
            fold by fold for a fold-targeted fit.
        """
        observed = np.asarray(initial.observed, dtype=float)
        if self.folds and all(record.outcome_floor is not None for record in self.folds):
            start = observed.copy()
            for record in self.folds:
                assert record.outcome_floor is not None
                start[record.index] = record.outcome_floor.start(observed[record.index])
            return start
        return observed if self.outcome_floor is None else self.outcome_floor.start(observed)

    def coefficients(self) -> dict[str, float]:
        """Return the fitted ``epsilon``, keyed by clever-covariate column name.

        Returns
        -------
        dict of str to float
            One coefficient for each column named in ``names``, in that order.
        """
        return dict(zip(self.names, self.epsilon.tolist(), strict=True))

    def describe_failure(self) -> str:
        """One sentence naming the failure and what usually causes it.

        Returns
        -------
        str
            ``"converged"`` when the step converged, and the explanation otherwise.
        """
        if self.failure is None:
            return "converged"
        return _FAILURE_TEXT[self.failure]


def solve_fluctuation(
    outcome: FloatArray,
    initial: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    observed: BoolArray | None = None,
    *,
    kind: FluctuationKind = "logistic",
    target_weights: bool = False,
    floor: OutcomeFloor,
    max_iter: int = 20,
    tol: float = 1e-10,
    warn: bool = True,
    carry: Sequence[CarryItem] = (),
    stopping: str = "relative",
    stop: StopContext | None = None,
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
) -> Fluctuation:
    """Run the targeting step.

    Parameters
    ----------
    outcome:
        Outcome on the ``[0, 1]`` scale.  Values at unobserved rows are ignored.
    initial:
        Initial outcome regression predictions.
    submodel:
        Clever covariates from :mod:`cleverly.fluctuation.submodel`.
    weights:
        Observation weights, normalised to mean one.
    observed:
        Mask of rows with an observed outcome; ``None`` means all rows.  Rows with a
        missing outcome contribute nothing to the fluctuation regression -- their
        clever covariate is multiplied by ``Delta = 0`` in the estimating equation.
    kind:
        ``"logistic"`` keeps the targeted predictions inside ``[0, 1]``;
        ``"linear"`` fluctuates on the identity scale, matching R's
        ``fluctuation="linear"``, and can leave the unit interval.
    target_weights:
        Use the weighted form of the fluctuation (R's ``target.gwt``).
    carry:
        Further initial fits to move by the same steps, returned on
        :attr:`Fluctuation.carried`.  Nothing here reads them: they take the step and
        contribute nothing to it, so a fit that passes none is unchanged in every array
        and every diagnostic.  A bare fit travels along *this* submodel and a
        ``(fit, submodel)`` pair along one of its own -- see :data:`CarryItem`.  And see
        :attr:`Fluctuation.carried` for why an endpoint plus an ``epsilon`` is not a
        substitute for either.
    stopping : {"relative", "scaled_var", "sample_size"}
        The rule that decides the score equation is solved.  ``"relative"`` runs the
        shipped solver below, untouched.  A declared rule runs
        :func:`_solve_fluctuation_ruled`.
    stop : StopContext, optional
        The units and outcome range a declared rule computes its threshold from.  A
        declared rule without one raises ``ValueError``.
    step_bound : float, optional
        The longest step of one outer iteration, in ``epsilon`` units, or in the design's own
        scale for a :attr:`~cleverly.fluctuation.submodel.Submodel.free_basis`.  ``None`` runs
        the shipped solver below, untouched.  A bound runs :func:`_solve_fluctuation_bounded`,
        which replaces the Newton step by the constrained step of ``tmle3``.
    step_search : bool
        Under a bound, ``True`` minimises the quasi-loss along the step's direction over
        ``[0, step_bound]``, and ``False`` takes the whole bound.
    iterate : {"last", "best"}
        Which iterate of the walk is reported.  ``"last"`` runs the shipped solver below,
        untouched, unless a rule or a bound routes the call.  ``"best"`` keeps the iterate
        ``k >= 1`` whose raw score vector has the smallest 2-norm, the first of any tie
        (:class:`~cleverly.fluctuation._score.BestIterate`), and judges ``converged`` there.
        For a ``free_basis`` the norm is the whitened one. With ``step_bound`` on that basis,
        a step meeting the stopping rule takes precedence over the minimum.
    """
    if step_bound is not None:
        return _solve_fluctuation_bounded(
            outcome,
            initial,
            submodel,
            weights,
            observed,
            kind=kind,
            target_weights=target_weights,
            floor=floor,
            max_iter=max_iter,
            tol=tol,
            warn=warn,
            carry=carry,
            stopping=stopping,
            stop=stop,
            step_bound=step_bound,
            step_search=step_search,
            iterate=iterate,
        )
    if stopping != "relative" or iterate == "best" or (submodel.singular and kind == "logistic"):
        return _solve_fluctuation_ruled(
            outcome,
            initial,
            submodel,
            weights,
            observed,
            kind=kind,
            target_weights=target_weights,
            floor=floor,
            max_iter=max_iter,
            tol=tol,
            warn=warn,
            carry=carry,
            stopping=stopping,
            stop=stop,
            iterate=iterate,
        )
    y = np.asarray(outcome, dtype=float).reshape(-1)
    n = y.shape[0]
    mask = np.ones(n, dtype=bool) if observed is None else np.asarray(observed, dtype=bool)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if submodel.n != n or w.shape[0] != n or initial.n != n:
        raise ValueError(
            "outcome, initial fit, submodel and weights must all have the same length; got "
            f"{n}, {initial.n}, {submodel.n}, {w.shape[0]}"
        )
    if not mask.any():
        raise ValueError("no observed outcomes: the fluctuation has nothing to fit")

    scoring_submodel = submodel
    if kind == "linear":
        return _solve_linear(y, initial, submodel, w, mask, carry=carry)

    fit_submodel, fit_weights = fitting_form(submodel, w, target_weights=target_weights)

    current = initial.started(floor)
    start = current
    # The submodel a carried item travels along is fixed before the first step, so an
    # evaluation companion cannot pick up a covariate from a later iterate than the one
    # its own state was built at.
    carry_fits, carry_submodels = split_carry(carry, fit_submodel)
    carried = tuple(fit.started(floor) for fit in carry_fits)
    epsilon = np.zeros(fit_submodel.dim)
    scale = score_scale(scoring_submodel.observed, w, mask)
    # trace[0] is the score at epsilon = 0, so the same entry means the same thing
    # here and in the one-step solver.
    score_before = score_columns(y, current.observed, scoring_submodel.observed, w, mask)
    trace: list[float] = [relative_score(score_before, scale)]
    iterations = 0
    detail = NewtonDetail()

    for iterations in range(1, max_iter + 1):  # noqa: B007 - reported after the loop
        step, step_converged, detail = _newton_logistic(
            fit_submodel.observed[mask],
            y[mask],
            logit(current.observed[mask]),
            fit_weights[mask],
            tol=min(tol, 1e-12),
        )
        epsilon = epsilon + step
        current = apply_logistic(current, fit_submodel, step, floor)
        carried = tuple(
            apply_logistic(fit, own, step, floor)
            for fit, own in zip(carried, carry_submodels, strict=True)
        )
        score = score_columns(y, current.observed, scoring_submodel.observed, w, mask)
        trace.append(relative_score(score, scale))
        if trace[-1] <= tol or (step_converged and np.max(np.abs(step)) <= tol):
            break

    score = score_columns(y, current.observed, scoring_submodel.observed, w, mask)
    relative = relative_score(score, scale)
    separation = separation_of(floor, fit_submodel, fit_weights, y, mask, start, current)
    rooted = separation is None
    converged = bool(relative <= tol) and rooted
    failure = (
        None
        if converged
        else _classify(
            epsilon,
            current,
            detail,
            floor,
            iterations,
            max_iter,
            positive_rows(w, mask) if submodel.group == "mean" else mask,
            rooted,
        )
    )
    if not converged and warn:
        message = (
            f"targeting step did not drive the relative score below {tol:g} after "
            f"{iterations} iteration(s) (relative score = {relative:.3g}): "
            f"{_FAILURE_TEXT[failure] if failure else 'cause not identified'}"
            if separation is None
            else NO_ROOT_WARNING.format(rows=int(separation.rows.sum()))
        )
        _warn(
            message + ". Inspect res.fluctuations[group].failure and res.diagnostics.support().",
            ConvergenceWarning,
            stacklevel=2,
        )
    return Fluctuation(
        epsilon=epsilon,
        targeted=current,
        carried=carried,
        score=score,
        converged=converged,
        n_iter=iterations,
        trace=tuple(trace),
        method="iterative",
        names=submodel.names,
        score_scale=scale,
        score_initial=score_before,
        failure=failure,
        hessian_condition=detail.hessian_condition,
        epsilon_std_error=detail.epsilon_std_error,
        loglik=detail.loglik,
        outcome_floor=floor,
        separation=separation,
        absolute_score_weights=absolute_score_weights(scoring_submodel.observed, w, mask),
    )


def _rule_state(
    y: FloatArray,
    current: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    mask: BoolArray,
    score: FloatArray,
    stop: StopContext,
    stopping: str,
) -> tuple[FloatArray, float]:
    """Thresholds and the largest score over its threshold, at the fit ``current``.

    A column of the ``"mean"`` group that targets one arm, under unit weights, takes the full
    arm curve centered over the positive rows. Other columns and unequal weights take the
    score column (declared difference D4 of the targeting-options plan).
    """
    arm_curves = None
    keep = stop.positive
    arm_columns = submodel.arm_columns if submodel.group == "mean" else None
    if keep is not None and stop.share is not None and arm_columns:
        contributions = rule_contributions(
            y, current.observed, submodel.observed, weights, mask, stop.span
        )
        factor, unit_weights = stop.score_factor, weights[keep] * stop.share
        contributions, stop = stop.active(contributions)
        if np.allclose(unit_weights, 1.0, rtol=0.0, atol=1e-12):
            for level, column in arm_columns.items():
                arm = current.arms[level][keep]
                contributions[:, column] += stop.span * (arm - arm.mean())
        thresholds, ratio = rule_ratio_at(score * factor, contributions, stop, stopping)
        return thresholds / factor, ratio
    if arm_columns and np.allclose(weights, 1.0, rtol=0.0, atol=1e-12):
        arm_curves = {column: current.arms[level] for level, column in arm_columns.items()}
    contributions = rule_contributions(
        y, current.observed, submodel.observed, weights, mask, stop.span, arm_curves
    )
    return rule_ratio_at(score, contributions, stop, stopping)


def _moved_nothing(step: FloatArray, basis: FreeBasis | None, tol: float, declared: bool) -> bool:
    """Whether a step is too short to count as a move.

    A basis the user codes has no units of its own, so its step is read by its whitened length,
    and a declared rule does not read a tolerance above ``RULE_TOL``.
    """
    if basis is None:
        return bool(np.max(np.abs(step)) <= tol)
    return basis.metric.length(step) <= (min(tol, RULE_TOL) if declared else tol)


def _reach(epsilon: FloatArray, basis: FreeBasis | None) -> FloatArray:
    """The coefficient a failure label reads: as fitted, or by its whitened length."""
    return epsilon if basis is None else np.array([basis.metric.length(epsilon)])


def _solve_fluctuation_ruled(
    outcome: FloatArray,
    initial: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    observed: BoolArray | None,
    *,
    kind: FluctuationKind,
    target_weights: bool,
    floor: OutcomeFloor,
    max_iter: int,
    tol: float,
    warn: bool,
    carry: Sequence[CarryItem],
    stopping: str,
    stop: StopContext | None,
    iterate: str = "last",
) -> Fluctuation:
    """:func:`solve_fluctuation` under a declared stopping rule, a best iterate, or both.

    The inner Newton solve is the shipped one, with its own ``tol`` (a free basis changes both,
    as below).  Under a declared rule the outer test changes: the step loop ends when the largest
    score over its threshold is at most one
    (:func:`~cleverly.fluctuation._score.rule_ratio_at`), or when a Newton step moves nothing, and
    ``converged`` is the rule's verdict at the reported fit.  The trace stays the relative score
    norm, so it reads the same under every rule.

    Under ``iterate="best"`` each iterate ``k >= 1`` is offered to a
    :class:`~cleverly.fluctuation._score.BestIterate` by the 2-norm of its raw score vector, and
    the walk reports the snapshot: its ``epsilon``, predictions, carried fits, score, thresholds,
    ratio and Newton detail.  The loop still stops by the rule (``tol`` on the relative score
    under ``stopping="relative"``), so ``n_iter`` and ``trace`` describe the whole walk, and
    ``converged`` is judged at the reported iterate.

    For a submodel with a :attr:`~cleverly.fluctuation.submodel.Submodel.free_basis` the Newton
    solve runs in the whitened basis, because its two exits read the gradient and the step column
    by column.  Its tolerance is divided by the root of the largest leverage when that is above
    one, so that an equation it calls solved also meets the default test.  A declared rule is
    judged over every combination of the columns, the best iterate is ranked by the whitened norm,
    and the exit for a step that moves nothing reads the step's whitened length
    (:class:`~cleverly.fluctuation._basis.FreeBasis`), so none of them reads the coding.  Under a
    declared rule that exit does not read a ``tol`` above 1e-10.
    """
    declared = stopping != "relative"
    if declared and stop is None:
        raise ValueError(STOP_CONTEXT_MISSING)
    if kind == "linear":
        raise MethodConfigurationError.from_refusal(LINEAR_RULE_REFUSAL)
    y = np.asarray(outcome, dtype=float).reshape(-1)
    n = y.shape[0]
    mask = np.ones(n, dtype=bool) if observed is None else np.asarray(observed, dtype=bool)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if submodel.n != n or w.shape[0] != n or initial.n != n:
        raise ValueError(
            "outcome, initial fit, submodel and weights must all have the same length; got "
            f"{n}, {initial.n}, {submodel.n}, {w.shape[0]}"
        )
    if not mask.any():
        raise ValueError("no observed outcomes: the fluctuation has nothing to fit")

    fit_submodel, fit_weights = fitting_form(submodel, w, target_weights=target_weights)

    current = initial.started(floor)
    start = current
    basis = (
        FreeBasis(y, current, submodel, w, mask, target_weights=target_weights)
        if submodel.free_basis or submodel.singular
        else None
    )
    carry_fits, carry_submodels = split_carry(carry, fit_submodel)
    carried = tuple(fit.started(floor) for fit in carry_fits)
    epsilon = np.zeros(fit_submodel.dim)
    design, design_weights, inner_tol = (
        fit_submodel.observed[mask],
        fit_weights[mask],
        min(tol, 1e-12),
    )
    if basis is not None:
        # The metric's own weights: the weighted form's still read the units of a column.
        design, design_weights = design @ basis.metric.transform, basis.weights[mask]
        inner_tol /= max(basis.leverage, 1.0)
    scale = score_scale(submodel.observed, w, mask)
    score_before = score_columns(y, current.observed, submodel.observed, w, mask)
    trace: list[float] = [relative_score(score_before, scale)]
    score = score_before
    iterations = 0
    detail = NewtonDetail()
    thresholds: FloatArray | None = None
    ratio: float | None = None
    if stop is not None and declared:
        thresholds, ratio = (
            _rule_state(y, current, submodel, w, mask, score, stop, stopping)
            if basis is None
            else basis.rule(current, basis.state(current), stop, stopping, tol)
        )
    best = BestIterate() if iterate == "best" else None

    for iterations in range(1, max_iter + 1):
        step, step_converged, detail = _newton_logistic(
            design,
            y[mask],
            logit(current.observed[mask]),
            design_weights,
            tol=inner_tol,
        )
        if basis is not None:
            step = basis.metric.transform @ step
        epsilon = epsilon + step
        current = apply_logistic(current, fit_submodel, step, floor)
        carried = tuple(
            apply_logistic(fit, own, step, floor)
            for fit, own in zip(carried, carry_submodels, strict=True)
        )
        score = score_columns(y, current.observed, submodel.observed, w, mask)
        trace.append(relative_score(score, scale))
        state = None if basis is None else basis.state(current)
        if stop is not None and declared:
            thresholds, ratio = (
                _rule_state(y, current, submodel, w, mask, score, stop, stopping)
                if basis is None or state is None
                else basis.rule(current, state, stop, stopping, tol)
            )
            met = ratio <= 1.0
        else:
            met = trace[-1] <= tol
        if best is not None:
            best.offer(
                iterations,
                iterate_norm(score) if state is None else state.norm,
                (epsilon, current, carried, score, thresholds, ratio, detail),
            )
        if met or (step_converged and _moved_nothing(step, basis, tol, declared)):
            break

    reported: int | None = None
    if best is not None:
        reported = iterations
        if best.state is not None and best.k is not None:
            reported = best.k
            epsilon, current, carried, score, thresholds, ratio, detail = best.state

    if ratio is not None:
        converged = bool(ratio <= 1.0)
    else:
        converged = bool(relative_score(score, scale) <= tol)
    separation = separation_of(floor, fit_submodel, fit_weights, y, mask, start, current)
    rooted = separation is None
    converged = converged and rooted
    failure = (
        None
        if converged
        else _classify(
            _reach(epsilon, basis),
            current,
            detail,
            floor,
            iterations,
            max_iter,
            positive_rows(w, mask) if submodel.group == "mean" else mask,
            rooted,
        )
    )
    if basis is not None:
        # The solve saw the whitened columns, and the record is about the user's.
        detail = NewtonDetail()
        _observe_at_fit(detail, fit_submodel, fit_weights, current, y, mask)
    if not converged and warn:
        cause = _FAILURE_TEXT[failure] if failure else "cause not identified"
        if separation is not None:
            message = NO_ROOT_WARNING.format(rows=int(separation.rows.sum()))
        elif ratio is not None:
            message = ruled_warning(stopping, iterations, ratio, cause, joint=submodel.free_basis)
        else:
            message = (
                f"targeting step did not drive the relative score below {tol:g} after "
                f"{iterations} iteration(s) (relative score = {relative_score(score, scale):.3g}): "
                f"{cause}"
            )
        _warn(
            message + ". Inspect res.fluctuations[group].failure and res.diagnostics.support().",
            ConvergenceWarning,
            stacklevel=3,
        )
    return Fluctuation(
        epsilon=epsilon,
        targeted=current,
        carried=carried,
        score=score,
        converged=converged,
        n_iter=iterations,
        trace=tuple(trace),
        method="iterative",
        names=submodel.names,
        score_scale=scale,
        score_initial=score_before,
        failure=failure,
        hessian_condition=detail.hessian_condition,
        epsilon_std_error=detail.epsilon_std_error,
        loglik=detail.loglik,
        outcome_floor=floor,
        separation=separation,
        absolute_score_weights=absolute_score_weights(submodel.observed, w, mask),
        stopping=stopping,
        thresholds=thresholds,
        rule_ratio=ratio,
        best_iterate=reported,
    )


#: brentq's smallest admissible relative tolerance, so that the root is exact to the last bits.
#: A search on loss values cannot place the minimiser closer than about ``sqrt(eps)``; the root
#: of the slope has no such floor.
_ROOT_RTOL = 4.0 * float(np.finfo(float).eps)
#: The smallest positive float, so that only the relative tolerance stops brentq and a step of
#: ``1e-20`` is still found exactly.
_ROOT_XTOL = float(np.finfo(float).tiny)
#: brentq's iteration cap.  The measured searches took 5 to 48 slope evaluations.
_ROOT_MAXITER = 200
#: The descent check's rounding slack, in ``eps`` times the absolute mass of the loss.  It covers
#: ``eps * log2(N)`` for sums of up to ``2**64`` terms, and the round-off rise of about ``1e-16``
#: that an exact step shows at convergence.
_DESCENT_SLACK = 64.0


class _Visited:
    """The states a searched bounded walk has visited, by a digest of their bytes.

    The searched step is a function of the current state alone (the fitted predictions on the
    point walk, the logits on the hazard walk), so a walk that returns to a state it has visited
    repeats the same cycle until ``max_iter``.  At the round-off floor a walk can settle into
    such a cycle of one-ulp changes, whose length depends on the floating-point kernels of the
    machine.  :meth:`seen` reports a revisit, and the walk stops there.
    """

    def __init__(self, state: FloatArray) -> None:
        self._digests = {self._digest(state)}

    @staticmethod
    def _digest(state: FloatArray) -> bytes:
        return hashlib.blake2b(np.ascontiguousarray(state).tobytes(), digest_size=16).digest()

    def seen(self, state: FloatArray) -> bool:
        """Whether ``state`` was visited before; record it if not."""
        digest = self._digest(state)
        if digest in self._digests:
            return True
        self._digests.add(digest)
        return False


def _line_step(
    slope: Callable[[float], float],
    delta: float,
    *,
    loss: Callable[[float], float] | None = None,
    mass: float = 0.0,
) -> float:
    r"""The minimiser over :math:`[0, \delta]` of a line loss, as the root of its slope.

    The length is 0 when the slope at 0 is not negative (no descent, or a ``nan``), and
    :math:`\delta` when the slope at :math:`\delta` is not positive.  Otherwise it is the root
    of ``slope`` on :math:`[0, \delta]`, found by :func:`scipy.optimize.brentq` with the
    smallest relative tolerance it accepts and no absolute floor.  A bracketing root finder
    keeps a sign change, so on a slope with jumps it converges to a point where the computed
    sign changes from negative to positive: a local minimiser of the loss.  A result that
    brentq reports as unconverged is still inside such a bracket, and is used.

    With ``loss``, the step must also descend: :math:`L(t) \le L(0) + 64\,\epsilon\,A`, with
    :math:`A` = ``mass`` the absolute mass of the loss at 0.  A local minimiser of a line loss
    that is not unimodal can sit above :math:`L(0)`, so the length then halves until the check
    passes, at most 64 times, and is 0 if it never does.  Because the slope at 0 is negative,
    a short enough length always passes.

    Parameters
    ----------
    slope : callable
        The derivative of the line loss in the length, right-sided at kinks.
    delta : float
        The largest length, positive.
    loss : callable, optional
        The line loss.  Given, the step is checked for descent.
    mass : float
        The absolute mass of the loss at 0, which scales the rounding slack of the check.

    Returns
    -------
    float
        The length.
    """
    start = slope(0.0)
    if not start < 0.0:
        return 0.0
    end = slope(delta)
    if not np.isfinite(end):
        return 0.0
    if end <= 0.0:
        length = float(delta)
    else:
        root, _ = brentq(
            slope,
            0.0,
            delta,
            xtol=_ROOT_XTOL,
            rtol=_ROOT_RTOL,
            maxiter=_ROOT_MAXITER,
            full_output=True,
            disp=False,
        )
        length = float(root)
    if loss is None:
        return length
    ceiling = loss(0.0) + _DESCENT_SLACK * float(np.finfo(float).eps) * mass
    for _ in range(64):
        if loss(length) <= ceiling:
            return length
        length *= 0.5
    return 0.0


def _bounded_step(
    x: FloatArray,
    y: FloatArray,
    offset: FloatArray,
    weights: FloatArray,
    score: FloatArray,
    delta: float,
    search: bool,
    direction: FloatArray | None = None,
) -> tuple[FloatArray, float]:
    r"""The constrained step of ``tmle3``: along the normalised score, at most ``delta`` long.

    With ``s`` the current score and :math:`d = s / \lVert s \rVert_2`, the step is
    :math:`t^* d`.  The collapsed clever covariate is :math:`H d`.  With one column
    :math:`d = \operatorname{sign}(s)`.  Under ``search`` the length :math:`t^*` minimises the
    weighted mean quasi-loss :math:`-\sum_i w_i [y_i \log p_i + (1-y_i)\log(1-p_i)] / \sum_i w_i`
    with :math:`p_i = \operatorname{expit}(\mathrm{offset}_i + t\,(Hd)_i)` over
    :math:`t \in [0, \delta]`.  :func:`_line_step` finds it as the root of the loss's slope
    :math:`-\sum_i w_i (y_i - p_i)(Hd)_i / \sum_i w_i`, to machine precision, and takes
    :math:`\delta` when the slope there is not positive.  Weights are non-negative, so the loss
    is convex in :math:`t` and the root is its minimiser.  The slope at 0 is proportional to
    :math:`-\lVert s \rVert < 0`, so the minimiser lies in :math:`(0, \delta]`.  This is the
    unclipped quasi-loss; ``quasi_loglik`` clips predictions at ``1e-15`` only to keep the
    logarithm finite.  Without ``search`` the length is :math:`\delta`.

    Parameters
    ----------
    x : ndarray
        The fit's clever covariates on the observed rows, one column per ``epsilon``
        coordinate (the weighted form's signs when ``target_weights`` is on).
    y : ndarray
        The outcome on the observed rows.
    offset : ndarray
        ``logit`` of the current predictions on the observed rows.
    weights : ndarray
        The loss weights of the observed rows.
    score : ndarray
        The current score, one entry per column.  Its norm must be positive.
    delta : float
        The step bound.
    search : bool
        Whether to minimise the loss along the direction.
    direction : ndarray, optional
        The unit direction to step along in place of :math:`d`, for a submodel whose metric is
        not the 2-norm of its columns (:meth:`~cleverly.fluctuation._basis.FreeBasis.direction`).
        ``delta`` is then a length in that metric.

    Returns
    -------
    step : ndarray
        :math:`t^* d`, to add to ``epsilon``.
    length : float
        :math:`t^*`.
    """
    if direction is None:
        direction = score / np.linalg.norm(score)
    if not search:
        return delta * direction, delta
    total = float(weights.sum())
    covariate = x @ direction
    if total <= 0.0 or not np.any(covariate):
        return np.zeros_like(direction), 0.0

    def slope(t: float) -> float:
        return -float(np.sum(weights * (y - expit(offset + t * covariate)) * covariate)) / total

    length = _line_step(slope, delta)
    return length * direction, length


def _solve_fluctuation_bounded(
    outcome: FloatArray,
    initial: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    observed: BoolArray | None,
    *,
    kind: FluctuationKind,
    target_weights: bool,
    floor: OutcomeFloor,
    max_iter: int,
    tol: float,
    warn: bool,
    carry: Sequence[CarryItem],
    stopping: str,
    stop: StopContext | None,
    step_bound: float,
    step_search: bool,
    iterate: str = "last",
) -> Fluctuation:
    """:func:`solve_fluctuation` with every Newton step replaced by a bounded step.

    Each outer iteration takes :func:`_bounded_step` from the current fit, moves the fit, the
    carried fits and ``epsilon`` by it, and recomputes the score.  The walk ends when the rule
    is met (``tol`` on the relative score under ``stopping="relative"``, the rule ratio under a
    declared rule), when the score is exactly zero, when a step moves nothing, or after
    ``max_iter`` iterations.  Under ``step_search`` the walk also ends when a step's length is
    0 or the fitted predictions return to a state the walk has visited (no change at all is the
    shortest such return): the step is a function of the predictions, so the walk would repeat
    the cycle until ``max_iter``.  The fixed step keeps the test ``max|step| <= tol``.  A
    walk that has not met the rule reports ``converged=False`` and
    ``failure="max_iter_reached"``, which the caller reads as for any unconverged step.

    The score and the quasi-loss are the shipped ones: the score is ``mean(w h (Y - Q*))`` on the
    unweighted covariate, and the loss uses the fit's own covariate and weights (the weighted
    form's under ``target_weights``).  The Hessian condition number and the coefficient standard
    errors are read at the reported fit, because the walk forms no Newton Hessian.

    Under ``iterate="best"`` the walk offers each step to
    :class:`~cleverly.fluctuation._score.BestIterate` by its score norm, whitened for a
    free basis. A free-basis walk that meets its rule keeps the live state, the only one
    that passed. Otherwise the walk reports the snapshot. ``n_iter`` and ``trace`` describe
    the whole walk, and ``converged`` is judged at the reported iterate. A fixed-length
    step can oscillate around the root, so the minimum can precede the last step.

    For a submodel with a :attr:`~cleverly.fluctuation.submodel.Submodel.free_basis` the direction,
    the bound, the ranking, the tests and the fixed step's exit are read in a basis built from the
    design (:class:`~cleverly.fluctuation._basis.FreeBasis`), so the walk does not depend on how
    the columns are coded.  ``step_bound`` is then the root mean square change of the logit, with
    each row weighted by ``w q (1 - q)`` at the initial fit.
    """
    if kind == "linear":
        raise MethodConfigurationError.from_refusal(LINEAR_RULE_REFUSAL)
    declared = stopping != "relative"
    if declared and stop is None:
        raise ValueError(STOP_CONTEXT_MISSING)
    y = np.asarray(outcome, dtype=float).reshape(-1)
    n = y.shape[0]
    mask = np.ones(n, dtype=bool) if observed is None else np.asarray(observed, dtype=bool)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if submodel.n != n or w.shape[0] != n or initial.n != n:
        raise ValueError(
            "outcome, initial fit, submodel and weights must all have the same length; got "
            f"{n}, {initial.n}, {submodel.n}, {w.shape[0]}"
        )
    if not mask.any():
        raise ValueError("no observed outcomes: the fluctuation has nothing to fit")

    current = initial.started(floor)
    score_factor = stop.score_factor if declared and stop is not None else 1.0
    start = current
    basis: FreeBasis | None = None
    state: WalkState | None = None
    if submodel.free_basis:
        basis = FreeBasis(y, current, submodel, w, mask, target_weights=target_weights)
        state = basis.state(current)
        fit_submodel, fit_weights = basis.submodel, basis.weights
    else:
        fit_submodel, fit_weights = fitting_form(submodel, w, target_weights=target_weights)
    carry_fits, carry_submodels = split_carry(carry, fit_submodel)
    carried = tuple(fit.started(floor) for fit in carry_fits)
    epsilon = np.zeros(fit_submodel.dim)
    scale = score_scale(submodel.observed, w, mask)
    score_before = score_columns(y, current.observed, submodel.observed, w, mask)
    trace: list[float] = [relative_score(score_before, scale)]
    score = score_before
    thresholds: FloatArray | None = None
    ratio: float | None = None

    def judged() -> tuple[FloatArray | None, float | None, bool]:
        """Thresholds, ratio and verdict at the current fit."""
        if stop is not None and declared:
            bars, largest = (
                _rule_state(y, current, submodel, w, mask, score, stop, stopping)
                if basis is None or state is None
                else basis.rule(current, state, stop, stopping, tol)
            )
            return bars, largest, largest <= 1.0
        return None, None, (trace[-1] if state is None else state.statistic) <= tol

    thresholds, ratio, met = judged()
    iterations = 0
    detail = NewtonDetail()
    best = BestIterate() if iterate == "best" else None
    visited = _Visited(current.observed[mask]) if step_search else None

    while (
        iterations < max_iter
        and not met
        and (float(np.linalg.norm(score)) if state is None else state.norm) > 0.0
    ):
        step, length = _bounded_step(
            fit_submodel.observed[mask],
            y[mask],
            logit(current.observed[mask]),
            fit_weights[mask],
            score,
            step_bound,
            step_search,
            None if basis is None or state is None else basis.direction(state, score_factor),
        )
        iterations += 1
        epsilon = epsilon + step
        current = apply_logistic(current, fit_submodel, step, floor)
        carried = tuple(
            apply_logistic(fit, own, step, floor)
            for fit, own in zip(carried, carry_submodels, strict=True)
        )
        score = score_columns(y, current.observed, submodel.observed, w, mask)
        trace.append(relative_score(score, scale))
        state = None if basis is None else basis.state(current)
        thresholds, ratio, met = judged()
        if best is not None:
            best.offer(
                iterations,
                iterate_norm(score) if state is None else state.norm,
                (epsilon, current, carried, score, thresholds, ratio, state, met),
            )
        if not met and (
            (length == 0.0 or visited.seen(current.observed[mask]))
            if visited is not None
            else _moved_nothing(step, basis, tol, declared)
        ):
            break

    reported: int | None = None
    if best is not None and submodel.free_basis and met:
        reported = iterations
    elif best is not None:
        reported = iterations if best.k is None else best.k
        if best.state is not None:
            epsilon, current, carried, score, thresholds, ratio, state, met = best.state
    if state is not None:
        relative = state.statistic
    else:
        relative = trace[-1] if best is None else relative_score(score, scale)
    separation = separation_of(floor, fit_submodel, fit_weights, y, mask, start, current)
    rooted = separation is None
    converged = bool(met) and rooted
    _observe_at_fit(detail, fit_submodel, fit_weights, current, y, mask)
    failure = (
        None
        if converged
        else _classify(
            _reach(epsilon, basis),
            current,
            detail,
            floor,
            iterations,
            max_iter,
            positive_rows(w, mask) if submodel.group == "mean" else mask,
            rooted,
        )
    )
    if not converged and warn:
        cause = _FAILURE_TEXT[failure] if failure else "cause not identified"
        bounded = (
            f"; step_bound={step_bound:g} limits each iteration, so a larger max_iter or "
            "step_bound may help"
        )
        if separation is not None:
            message = NO_ROOT_WARNING.format(rows=int(separation.rows.sum()))
        elif ratio is not None:
            message = ruled_warning(
                stopping, iterations, ratio, cause + bounded, joint=submodel.free_basis
            )
        else:
            message = (
                f"targeting step did not drive the relative score below {tol:g} after "
                f"{iterations} iteration(s) (relative score = {relative:.3g}): {cause}{bounded}"
            )
        _warn(
            message + ". Inspect res.fluctuations[group].failure and res.diagnostics.support().",
            ConvergenceWarning,
            stacklevel=3,
        )
    return Fluctuation(
        epsilon=epsilon,
        targeted=current,
        carried=carried,
        score=score,
        converged=converged,
        n_iter=iterations,
        trace=tuple(trace),
        method="iterative",
        names=submodel.names,
        score_scale=scale,
        score_initial=score_before,
        failure=failure,
        hessian_condition=detail.hessian_condition,
        epsilon_std_error=detail.epsilon_std_error,
        loglik=detail.loglik,
        outcome_floor=floor,
        separation=separation,
        absolute_score_weights=absolute_score_weights(submodel.observed, w, mask),
        stopping=stopping,
        thresholds=thresholds,
        rule_ratio=ratio,
        best_iterate=reported,
    )


def _observe_at_fit(
    detail: NewtonDetail,
    fit_submodel: Submodel,
    fit_weights: FloatArray,
    current: InitialFit,
    y: FloatArray,
    mask: BoolArray,
) -> None:
    """Fill ``detail`` from the logistic Hessian and the quasi-loglik at a reported fit."""
    x = fit_submodel.observed[mask]
    p = current.observed[mask]
    detail.loglik = quasi_loglik(y[mask], p, fit_weights[mask])
    if x.size == 0 or np.allclose(x, 0.0):
        return
    variance = fit_weights[mask] * p * (1.0 - p)
    detail.observe(x.T @ (x * variance[:, None]))


def _classify(
    epsilon: FloatArray,
    current: InitialFit,
    detail: NewtonDetail,
    floor: OutcomeFloor,
    iterations: int,
    max_iter: int,
    mask: BoolArray,
    rooted: bool = True,
) -> TargetingFailure:
    """Name the failure mode of a targeting step that did not converge.

    The inner solver's own verdict wins where it has one -- it saw the Hessian and
    the line search.  The two modes it cannot see are diagnosed from the endpoint:
    an ``epsilon`` that has run away is separation, and predictions sitting on the
    outcome floor, or on the guard of ``logit`` when the floor clips the start only, mean
    no further fluctuation can move the score.  A score equation without a finite root
    (``rooted=False``) is separation whatever the endpoint looks like.
    """
    if not rooted:
        return "separation_suspected"
    if detail.failure in ("singular_hessian", "nonfinite_step", "line_search_exhausted"):
        return detail.failure
    if epsilon.size and np.max(np.abs(epsilon)) >= _SEPARATION_EPSILON:
        return "separation_suspected"
    if share_pinned(floor, current.observed[mask]) > 0.01:
        return "bounds_pinned"
    if iterations >= max_iter:
        return "max_iter_reached"
    return detail.failure or "max_iter_reached"


def share_pinned(floor: OutcomeFloor, scored: FloatArray) -> float:
    """The share of scored predictions at the floor, or at the guard when only the start clips."""
    low, high = floor.edges
    ceiling = high * 0.999999 if floor.every_step else 1.0 - (1.0 - high) * 1.000001
    return float(np.mean((scored <= low * 1.000001) | (scored >= ceiling)))


def separation_of(
    floor: OutcomeFloor,
    fit_submodel: Submodel,
    fit_weights: FloatArray,
    y: FloatArray,
    mask: BoolArray,
    start: InitialFit,
    current: InitialFit,
) -> Separation | None:
    """The separation of this solve, or ``None`` when its score equation has a finite root.

    Without a clip after each step, the fit of an arm with no event runs to the boundary,
    where its score is zero to working precision and would read as solved.  A floor that
    clips every step keeps that score open, so it needs no check.
    """
    if floor.every_step:
        return None
    x, weights = fit_submodel.observed[mask], fit_weights[mask]
    if certified_root(x, y[mask], weights, start.observed[mask], current.observed[mask]):
        return None
    out = np.zeros(len(y), dtype=bool)
    out[mask] = separated_rows(x, y[mask], weights)
    if not np.any(out):
        return None
    used = mask & (fit_weights > 0.0)
    return Separation(out, separated_columns(fit_submodel.observed, used, out))


def joined_floor(folds: Sequence[FoldFluctuation]) -> OutcomeFloor | None:
    """One record of the intervals of every fold's own solve, or ``None`` when none has one."""
    found = [(record.outcome_floor, record.n) for record in folds if record.outcome_floor]
    return combined_floor(*zip(*found, strict=True)) if found else None


def joined_separation(folds: Sequence[FoldFluctuation], n: int) -> Separation | None:
    """The separation of every fold's own solve, or ``None`` when each has a finite root.

    Parameters
    ----------
    folds : sequence of FoldFluctuation
        The solves, one per fold.
    n : int
        The rows of the sample.

    Returns
    -------
    Separation or None
        The separated rows of the sample, and the columns without a solution in some fold.
    """
    found = [(record.index, record.separation) for record in folds if record.separation]
    if not found:
        return None
    rows = np.zeros(n, dtype=bool)
    for index, separation in found:
        rows[index] = separation.rows
    return Separation(rows, np.any([separation.columns for _, separation in found], axis=0))


def split_carry(
    carry: Sequence[CarryItem], default: Submodel
) -> tuple[tuple[InitialFit, ...], tuple[Submodel, ...]]:
    """The carried fits and the submodel each of them travels along.

    A bare :class:`InitialFit` takes ``default`` -- the submodel the fitted arrays are
    moving along, which is right whenever the carried arrays describe the same rows.  A
    ``(fit, submodel)`` pair takes its own, which is what rows the fit never saw need, and
    travels along that submodel's :attr:`~cleverly.fluctuation.submodel.Submodel.fitting`
    covariate when it has one, as the fitted arrays do.  See :data:`CarryItem`.

    The two are separated here rather than at each call site so that both solvers and every
    future one read one definition of what a carried item is.
    """
    fits: list[InitialFit] = []
    submodels: list[Submodel] = []
    for item in carry:
        if isinstance(item, tuple):
            fit, own = item
            fits.append(fit)
            submodels.append(own if own.fitting is None else own.fitting.submodel)
        else:
            fits.append(item)
            submodels.append(default)
    return tuple(fits), tuple(submodels)


def apply_logistic(
    fit: InitialFit, submodel: Submodel, epsilon: FloatArray, floor: OutcomeFloor
) -> InitialFit:
    """Move the predictions along the logistic submodel by ``epsilon``."""
    check_matching_arms(fit, submodel)
    observed = expit(logit(fit.observed) + submodel.observed @ epsilon)
    if is_lazy(fit.arms):
        return InitialFit(
            observed, cast("Any", fit.arms).stepped("logistic", submodel.arms, epsilon)
        ).stepped(floor)
    return InitialFit(
        observed,
        {
            # An arm whose predictions and covariate are the observed arrays themselves moves
            # exactly as the observed predictions do, so it shares their result.
            level: observed
            if values is fit.observed and submodel.arms[level] is submodel.observed
            else expit(logit(values) + submodel.arms[level] @ epsilon)
            for level, values in fit.arms.items()
        },
    ).stepped(floor)


def check_matching_arms(fit: InitialFit, submodel: Submodel) -> None:
    """Refuse to fluctuate a fit along a submodel that describes different arms.

    Without the check, a mismatch is not an error but a wrong answer: the arm present in
    only one of the two is dropped from the comprehension, and the resulting fit has
    fewer counterfactual predictions than the estimand needs -- discovered later, as a
    ``KeyError`` far from the cause, or not at all.
    """
    if set(fit.arms) != set(submodel.arms):
        raise ValueError(
            f"the fit carries arms {sorted(fit.arms)} but the submodel carries "
            f"{sorted(submodel.arms)}; a fluctuation moves each arm along its own "
            "covariate, so the two must describe the same ones"
        )


def _newton_logistic(
    x: FloatArray,
    y: FloatArray,
    offset: FloatArray,
    weights: FloatArray,
    *,
    max_iter: int = 50,
    tol: float = 1e-12,
) -> tuple[FloatArray, bool, NewtonDetail]:
    """Weighted logistic MLE with an offset and no intercept.

    Returns the coefficient vector, whether the gradient reached ``tol``, and a
    :class:`NewtonDetail` recording *how* it stopped.  The quasi-binomial
    log-likelihood is valid for any ``y`` in ``[0, 1]``, which is what lets the same
    routine target a scaled continuous outcome (Gruber & van der Laan, 2010).
    """
    k = x.shape[1]
    epsilon = np.zeros(k)
    detail = NewtonDetail()
    if x.size == 0 or np.allclose(x, 0.0):
        return epsilon, True, detail

    total_weight = weights.sum()
    if total_weight <= 0:
        return epsilon, True, detail

    loglik = quasi_loglik(y, expit(offset), weights)
    detail.loglik = loglik
    for _ in range(max_iter):
        eta = offset + x @ epsilon
        p = expit(eta)
        gradient = x.T @ (weights * (y - p))
        if np.max(np.abs(gradient)) / total_weight <= tol:
            return epsilon, True, detail

        detail.iterations += 1
        variance = weights * p * (1.0 - p)
        hessian = x.T @ (x * variance[:, None])
        detail.observe(hessian)
        step = _solve_step(hessian, gradient)
        if step is None:
            detail.failure = "nonfinite_step"
            return epsilon, False, detail

        # Backtracking: a Newton step can overshoot when the clever covariate has
        # extreme values, and the quasi-likelihood must never decrease.  The slack is
        # *relative* to the magnitude of the log-likelihood: near the optimum the
        # improvement per step falls below the floating-point granularity of a number
        # of size |loglik|, and an absolute slack would reject every remaining step
        # and stall the solver short of the root.
        slack = _LINE_SEARCH_SLACK * max(1.0, abs(loglik))
        scale = 1.0
        for _ in range(30):
            candidate = epsilon + scale * step
            candidate_loglik = quasi_loglik(y, expit(offset + x @ candidate), weights)
            if candidate_loglik >= loglik - slack:
                epsilon, loglik = candidate, candidate_loglik
                detail.loglik = loglik
                break
            scale *= 0.5
        else:
            detail.failure = "line_search_exhausted"
            return epsilon, False, detail

        if np.max(np.abs(scale * step)) <= tol:
            return epsilon, True, detail
    detail.failure = "max_iter_reached"
    return epsilon, False, detail


def _solve_step(hessian: FloatArray, gradient: FloatArray) -> FloatArray | None:
    """Newton step, falling back to a pseudo-inverse for a singular Hessian."""
    try:
        step = np.linalg.solve(hessian, gradient)
    except np.linalg.LinAlgError:
        step = np.linalg.pinv(hessian) @ gradient
    if not np.all(np.isfinite(step)):
        return None
    return np.asarray(step, dtype=float)


def _solve_linear(
    y: FloatArray,
    initial: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    mask: BoolArray,
    *,
    carry: Sequence[CarryItem] = (),
) -> Fluctuation:
    """Fluctuate on the identity scale: a single weighted least-squares solve.

    This is R's ``fluctuation="linear"``.  The normal equations *are* the estimating
    equation, so the score is solved exactly in one step -- at the cost of targeted
    predictions that may fall outside the outcome's range.
    """
    check_matching_arms(initial, submodel)
    # The weighted form is not applied here, but a submodel's own fitting form is: its normal
    # equations are the scoring equation too, because the fitting covariate times the
    # fitting weights is the scoring covariate times the observation weights.
    fit_submodel, fit_weights = fitting_form(submodel, weights, target_weights=False)
    x = fit_submodel.observed[mask]
    residual = y[mask] - initial.observed[mask]
    w = fit_weights[mask]
    if submodel.singular:
        # Rounding can leave the normal equations of dependent columns just invertible, with a
        # huge step along the direction the rows do not see.  The whitened columns leave it out.
        turn = Whitening.of(x, w, y.shape[0]).transform
        step: FloatArray | None = turn @ ((x @ turn).T @ (w * residual) / y.shape[0])
    else:
        step = _solve_step(x.T @ (x * w[:, None]), x.T @ (w * residual))
    epsilon = np.zeros(submodel.dim) if step is None else step

    def moved(fit: InitialFit, along: Submodel) -> InitialFit:
        observed = fit.observed + along.observed @ epsilon
        if is_lazy(fit.arms):
            return InitialFit(
                observed, cast("Any", fit.arms).stepped("linear", along.arms, epsilon)
            )
        return InitialFit(
            observed,
            {
                level: observed
                if values is fit.observed and along.arms[level] is along.observed
                else values + along.arms[level] @ epsilon
                for level, values in fit.arms.items()
            },
        )

    targeted = moved(initial, fit_submodel)
    carry_fits, carry_submodels = split_carry(carry, fit_submodel)
    carried = tuple(moved(fit, own) for fit, own in zip(carry_fits, carry_submodels, strict=True))
    if is_lazy(targeted.arms):
        # Formed once now, in row tiles; the range is read off that pass.
        formed, low, high = cast("Any", targeted.arms).materialize()
        targeted = InitialFit(targeted.observed, formed)
        escaped = low < 0.0 or high > 1.0
    else:
        escaped = any(values.min() < 0.0 or values.max() > 1.0 for values in targeted.arms.values())
    if escaped:
        _warn(
            "the linear fluctuation produced targeted predictions outside the outcome's "
            "range. fluctuation='logistic' (the default) is bounded by construction and is "
            "preferred unless you specifically need the linear submodel.",
            UserWarning,
            stacklevel=3,
        )
    score = score_columns(y, targeted.observed, submodel.observed, weights, mask)
    scale = score_scale(submodel.observed, weights, mask)
    score_before = score_columns(y, initial.observed, submodel.observed, weights, mask)
    converged = bool(relative_score(score, scale) <= 1e-8)
    return Fluctuation(
        epsilon=epsilon,
        targeted=targeted,
        carried=carried,
        score=score,
        converged=converged,
        n_iter=1,
        trace=(relative_score(score_before, scale), relative_score(score, scale)),
        method="linear",
        names=submodel.names,
        score_scale=scale,
        score_initial=score_before,
        # One weighted least-squares solve: the only way it fails is a singular
        # normal-equations matrix, which _solve_step already fell back on.
        failure=None if converged else ("singular_hessian" if step is None else "max_iter_reached"),
        absolute_score_weights=absolute_score_weights(submodel.observed, weights, mask),
    )
