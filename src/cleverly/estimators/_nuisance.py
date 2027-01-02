"""Cross-fitted estimation of the nuisance parameters.

TMLE needs three or four regressions before any targeting happens:

``g(a | W) = P(A = a | W)``
    the treatment mechanism, one column per arm, which enters the clever covariate;
``Qbar(A, W) = E[Y | A, W, Delta = 1]``
    the outcome regression, which is what gets fluctuated;
``P(Delta = 1 | A, W)``
    the missingness mechanism, when outcomes can be unobserved;
``P(Z = 1 | A, W)``
    the intermediate mechanism, for controlled direct effects.

All of them are fit **out of fold**: each observation's prediction comes from a
model that never saw it.  With machine-learning nuisance estimators this is not
optional -- in-sample predictions are overfit, the residuals they produce are too
small, and the targeting step cannot repair the resulting bias.  Cross-fitting is
also what lets the influence-curve variance stay valid without a Donsker
condition on the nuisance estimators.

The *raw*, un-truncated propensity is retained alongside the bounded one so that
sensitivity analyses can re-truncate and re-target without refitting anything.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, cast

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray, Learner
from ..data.causal_data import _GATHER_BYTES, CausalData, RowDesign
from ..data.known_mechanism import divides_by_declaration
from ..data.weighting import effective_sample_size, positive_rows
from ..exceptions import CapabilityError, DataError, RefusalReason
from ..fluctuation.iterative import Fluctuation, InitialFit
from ..fluctuation.node_arms import NodeArms
from ..inference.fold_covariance import pair_errors
from ..inference.regret import FoldSpread, fold_spread
from ..inference.results import SplitPoint, split_points
from ..interventions import Incremental, IPSISet, Policy, PolicySet, RegimeSet
from ..interventions.policy import (
    JointComponent,
    check_component_atoms,
    check_declared_atoms,
    declared_support_bounds,
    vector_route_refusal,
)
from ..learners._fitting import (
    Task,
    as_target,
    fit_learner,
    predict_mean,
    predict_probabilities,
    readonly_input,
)
from ..learners._keeping import file_fit, held_out, kept_as
from ..learners.crossfit import _IN_SAMPLE_REMEDY, _POST_DRAW_REMEDY, Folds
from ..learners.density import ConditionalDensity, MixedDensity, fit_conditional_density
from ..learners.screeners import (
    OutcomeScreen,
    ScreenedLearner,
    default_min_retain,
    learner_for_rows,
)
from ..learners.super_learner import SuperLearnerDiagnostics
from ..msm import MSMSet
from ..utils.bounds import OutcomeScaler, bound
from ..utils.parallel import map_parallel
from ._mechanism_fit import MechanismFit, describe_mechanism
from .direct_effect import check_level

if TYPE_CHECKING:  # `reduced` imports this module, so the dependency only goes one way
    from ..inference.influence import ParameterEstimate
    from ..learners.kept import FittedLearners
    from .drtmle import _ArmDecision
    from .reduced import MissingOutcomeReducedSet, ReducedSet

__all__ = [
    "CompanionEstimates",
    "DrawInference",
    "FoldMechanisms",
    "InnerDesigns",
    "KnownPropensity",
    "NuisanceEstimates",
    "Propensity",
    "RepeatFit",
    "TiltedPropensity",
    "Truncation",
    "UnfittedOutcome",
    "UnfittedPropensity",
    "check_pair_support",
    "cross_fit_companion",
    "cross_fit_predictions",
    "fit_fold_mechanisms",
    "fit_inner_designs",
    "fit_nuisances",
    "fit_on_rows",
    "fit_pair_rules",
    "tilt_missingness",
]

#: A design a *companion* prediction is taken at: one matrix every fold's model predicts at,
#: one matrix per outer fold, or a :class:`RowSource` every fold's model predicts at in row
#: chunks.  The second form is what a reduced regression needs, since fold ``k``'s companion
#: design is fold ``k``'s own primary prediction -- see
#: :func:`~cleverly.estimators.reduced.fit_reduced`.  The third keeps a plug-in rule's
#: counterfactual designs from being held whole for the length of the cross-fit (X161-F1).


class RowSource(Protocol):
    """A design that builds the rows asked for rather than holding the whole matrix.

    :class:`~cleverly.data.causal_data.RowDesign` (a point counterfactual design) and
    :class:`~cleverly.longitudinal.pooled_hazards.StackedRows` (a pooled stack) are two.
    """

    @property
    def shape(self) -> tuple[int, int]:
        """``(n, width)`` of the design this stands for."""
        ...

    def rows(self, index: IntArray | None = None) -> FloatArray:
        """The design at ``index``, or the whole design for ``None``."""
        ...


class BlockedRowSource(RowSource, Protocol):
    """A :class:`RowSource` predicted in blocks of rows rather than whole.

    :class:`~cleverly.longitudinal.pooled_hazards.StackedRows` is one: a single-fold pooled
    fit would otherwise build its whole ``(n T, w + 1)`` stack to predict it.
    """

    #: Rows per prediction call.
    predict_block: int

    def block(self, start: int, stop: int) -> FloatArray:
        """Rows ``start`` to ``stop`` of the whole design, laid out as ``rows(None)`` is."""
        ...


#: A design matrix to fit or predict at: an array, or a design that builds the rows asked for
#: (:class:`RowSource`).
Design: TypeAlias = "FloatArray | RowSource"

CompanionDesign: TypeAlias = "FloatArray | Sequence[FloatArray] | RowSource"

#: A reduction of one fold's companion predictions, applied inside the fold worker: it takes
#: the fold index and the fold model's predictions by companion name, and returns the arrays
#: the worker hands back in their place.  :func:`fit_nuisances` uses it to turn the two
#: ``(m,)`` float predictions of a plug-in rule into one ``(m,)`` boolean.
CompanionReduce: TypeAlias = "Callable[[int, dict[str, FloatArray]], dict[str, np.ndarray]]"

#: How far a two-arm mechanism's rows may depart from summing to one before
#: :class:`Propensity` refuses to call it a distribution over the arms.  Loose enough for
#: the float error in a classifier's ``[1 - p, p]`` and in a weighted arm proportion, tight
#: enough that no real second mechanism slips through.
_SIMPLEX_TOLERANCE = 1e-9

#: What a fold with no trainable rows offers when the caller names nothing else.  An outer
#: split is gone in sample.  A split that an in-sample fit draws for itself, such as the
#: C-TMLE selection split, passes its own remedy to :func:`cross_fit_predictions`.
_CROSS_FIT_REMEDY = _POST_DRAW_REMEDY.format(
    remedy=f"{_IN_SAMPLE_REMEDY}, or n_folds=1 for a longitudinal fit"
)


@dataclass(frozen=True)
class Truncation:
    """One truncated mechanism, beside the cells the truncation rule moved.

    :meth:`Propensity.truncate` returns this so that a caller holding the mechanism reads
    the rule instead of restating it.  A diagnostic that rebuilds
    ``(values < lower) | (values > upper)`` for itself gets a different answer from the
    estimator whenever the bound pair is asymmetric, because that predicate is not the
    rule a two-arm mechanism is clipped by.

    Two targeting modules still write the same rule out, because they are handed the raw
    array rather than the object and so cannot call :meth:`Propensity.truncate`.
    :func:`~cleverly.inference.influence.reduced_correction_parts` restates :attr:`clipped`
    and :attr:`units`, and ``cleverly.fluctuation.reduced.reduced_mechanism_covariate``
    and ``_bounded_armwise_propensity`` restate :attr:`values`.  All three agree with this
    rule today, and no test ties them to it.

    Parameters
    ----------
    values : FloatArray
        The ``(n, K)`` truncated mechanism, which is what the targeting step divides by.
    clipped : BoolArray
        The ``(n, K)`` cells the rule moved.  A two-arm simplex row is marked in both
        columns or in neither, because both denominators change together.
    """

    values: FloatArray
    clipped: BoolArray

    @property
    def units(self) -> BoolArray:
        """The ``(n,)`` rows whose mechanism the bound moved in at least one arm."""
        return np.any(np.asarray(self.clipped, dtype=bool), axis=1)

    @property
    def fraction(self) -> float:
        """The share of rows the bound moved, counted per unit rather than per cell.

        ``nan`` for a mechanism with no arms, which is what a continuous treatment fits:
        its propensity is ``(n, 0)``, and a share of moved units is not a quantity that
        mechanism has.  The guard belongs here rather than in each diagnostic, because
        ``np.any`` over an empty axis is ``False`` by definition and the mean of that is a
        well-formed ``0.0`` -- a positive claim that the bound moved no unit, made about a
        mechanism with no unit to move.
        """
        if np.asarray(self.clipped).shape[1] == 0:
            return float("nan")
        return float(self.units.mean())


@dataclass(frozen=True)
class Propensity:
    r"""The treatment mechanism :math:`g(a \mid W)`, one column per arm.

    ``values`` is ``(n, K)`` with column ``j`` holding :math:`P(A = \text{arms}[j] \mid W)`
    out of fold and **untruncated**; truncation happens at targeting time via
    :meth:`bounded`, because the ATT tolerates far less extrapolation than the ATE and
    so uses a tighter bound, and because a sensitivity sweep must be able to re-truncate
    without refitting.

    A matrix rather than the single :math:`g_1(W)` vector this used to be, even for two
    arms -- where column 0 is exactly ``1 - g1`` and the arithmetic is unchanged, *because*
    the two columns are a distribution over the arms.  With more than two arms there is no
    margin to be the propensity: the mechanism is a distribution over the arms, and every
    arm needs its own denominator.

    ``simplex`` says whether the rows are that distribution. The flag also supports
    deliberately armwise collaborative mechanisms: :meth:`bounded`'s two-arm shortcut is
    valid only on the simplex, while a non-simplex mechanism is clipped column by column.
    """

    values: FloatArray
    arms: tuple[float, ...]
    #: Whether the rows sum to one.  ``False`` marks a mechanism that is not a
    #: distribution over the arms, which is what :meth:`bounded` keys its two-arm
    #: shortcut off.
    simplex: bool = True

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(self.arms):
            raise ValueError(
                f"propensity must be (n, {len(self.arms)}) for arms {list(self.arms)}; "
                f"got shape {values.shape}"
            )
        # Checked rather than trusted, because `bounded` derives arm 0 from arm 1 whenever
        # this holds: a mechanism that is off the simplex and does not say so gets the
        # complement of the wrong column as its other denominator, which is a wrong
        # estimate rather than an error. Only two arms, since more are deliberately allowed
        # off the simplex, and only when every value is finite, which excludes
        # `UnfittedPropensity`'s NaN staging array.
        if len(self.arms) == 2 and self.simplex and bool(np.all(np.isfinite(values))):
            deviation = float(np.max(np.abs(values.sum(axis=1) - 1.0)))
            if deviation > _SIMPLEX_TOLERANCE:
                raise ValueError(
                    f"a two-arm propensity's rows must sum to one, and these depart by "
                    f"{deviation:.3g}. Pass simplex=False if this is deliberately not a "
                    "distribution over the arms (a joint mechanism g_a(W) pi_a(W), say) "
                    "so that bounded() clips both columns instead of taking one as the "
                    "complement of the other."
                )

    @property
    def n(self) -> int:
        return int(np.asarray(self.values).shape[0])

    @property
    def n_arms(self) -> int:
        return len(self.arms)

    def column_for(self, arm: float) -> int:
        """Index of the column holding ``P(A = arm | W)``."""
        match = [j for j, level in enumerate(self.arms) if level == float(arm)]
        if not match:
            raise KeyError(f"arm {float(arm)!r} is not one of {list(self.arms)}")
        return match[0]

    def columns_for(self, levels: Any) -> IntArray:
        """The column of each of ``levels``, as :meth:`column_for` finds it one at a time.

        One comparison per arm rather than one Python call per row, which is what a
        candidate search that scores every row's observed arm needs: the per-row form
        took about a fifth of a greedy C-TMLE fit at 100k rows. With :attr:`arms` held as
        Python floats or float64, the result equals
        ``[self.column_for(level) for level in levels]`` element for element: the first
        matching arm wins, and the first level that matches no arm raises the same
        ``KeyError``.
        """
        values = np.asarray(levels, dtype=float)
        columns = np.full(values.shape, -1, dtype=int)
        for j in range(len(self.arms) - 1, -1, -1):
            columns[values == self.arms[j]] = j
        unmatched = columns < 0
        if bool(np.any(unmatched)):
            raise KeyError(f"arm {float(values[unmatched][0])!r} is not one of {list(self.arms)}")
        return columns

    def arm(self, arm: float) -> FloatArray:
        """``P(A = arm | W)``, untruncated."""
        return np.asarray(self.values, dtype=float)[:, self.column_for(arm)]

    def truncate(self, bounds: tuple[float, float]) -> Truncation:
        r"""The ``(n, K)`` mechanism truncated into ``bounds``, beside the cells that moved.

        This is where the diagnostics read the truncation rule. :meth:`bounded` returns the
        values alone, and every diagnostic that reports a truncation load reads the mask
        from here rather than rebuilding a predicate that disagrees with the estimator.
        Two array-level targeting sites still restate the rule, because they never hold
        this object: :func:`~cleverly.inference.influence.reduced_correction_parts` and
        ``cleverly.fluctuation.reduced``'s ``reduced_mechanism_covariate`` and
        ``_bounded_armwise_propensity``.  :class:`Truncation` names what each one repeats.

        **Two arms on the simplex keep the complement form.**  ``g1`` is clipped and arm 0
        is taken as ``1 - g1``, which is exactly what the estimator has always done -- and
        it is not the same as clipping both columns when ``bounds`` is asymmetric, so this
        is what keeps every binary regression fixture valid.  It is valid only because the
        two columns sum to one; a ``simplex=False`` mechanism takes the column-by-column
        branch below, and :meth:`__post_init__` refuses the combination that would silently
        get this one.  A row whose ``g1`` moved is marked in **both** columns, because both
        denominators change together.  The mask is read off ``g1`` rather than off a
        comparison of the whole truncated matrix with the raw one, because the two columns
        are allowed to sum to ``1 ± _SIMPLEX_TOLERANCE`` and float inequality on the
        complement column would flag rows the bound never touched.

        **More than two arms are clipped column by column, and are not renormalised.**
        Flooring a row of a multinomial breaks :math:`\sum_a g_a = 1`, and the obvious
        repair -- rescale the row -- would undo the only thing truncation is for, since
        rescaling can push a column back below the floor.  Nothing downstream needs the
        simplex: arm ``a``'s clever covariate reads only :math:`\tilde g_a`, and the
        plug-in is an average of targeted predictions containing no mechanism at all, so
        no bound can move :math:`\Psi`.  What a binding bound moves is the second-order
        remainder :math:`R_2`, exactly as :mod:`cleverly.fluctuation.submodel` sets out.
        :meth:`~cleverly.sensitivity.PositivityReport` reports how far the truncated rows
        depart from summing to one.
        """
        lower, upper = float(bounds[0]), float(bounds[1])
        values = np.asarray(self.values, dtype=float)
        if self.n_arms == 2 and self.simplex:
            one_column, zero_column = self.column_for(1.0), self.column_for(0.0)
            one = bound(values[:, one_column], lower, upper)
            moved = one != values[:, one_column]
            columns = {one_column: one, zero_column: 1.0 - one}
            return Truncation(
                np.column_stack([columns[j] for j in range(2)]),
                np.column_stack([moved, moved]),
            )
        truncated = bound(values, lower, upper)
        return Truncation(truncated, truncated != values)

    def bounded(self, bounds: tuple[float, float]) -> FloatArray:
        """The ``(n, K)`` mechanism truncated into ``bounds``.

        Two arms on the simplex are clipped through ``g1`` and take arm 0 as its
        complement; anything else is clipped column by column.  :meth:`truncate` states
        the rule in full and also reports which cells it moved.
        """
        return self.truncate(bounds).values


@dataclass(frozen=True)
class KnownPropensity(Propensity):
    """A treatment mechanism the design declared known, read from the data and not fitted.

    A marker subclass.  The values are the declaration on
    :attr:`~cleverly.data.CausalData.known_treatment`, and every arithmetic accessor is the
    inherited one, so a fit that divides by this mechanism runs the same targeting step, the
    same curve and the same truncation rule as a fit that divides by an estimate.  What the
    type records is where the values came from.  Two readers branch on it: the leave-two-out
    DR-TMLE designs, which reuse a known mechanism in every fold rather than refit it, and
    :attr:`NuisanceEstimates.treatment_mechanism`, which the summary and the reports read.

    A DR-TMLE fit with the ``"Q"`` guard fluctuates the mechanism along equation (9).  The
    fluctuated mechanism is a plain :class:`Propensity`, because it is no longer the
    declared one.
    """


@dataclass(frozen=True)
class TiltedPropensity(Propensity):
    r"""The weight-tilted mechanism estimated from a declaration read in the sample.

    A marker subclass for ``mechanism_law="sample"`` beside non-constant weights.  The
    values are :math:`\hat g_w \propto g_0 \hat r`, the declared design mechanism times a
    classification of the treatment with weights :math:`w / g_0(A \mid W)`, so they are an
    estimate, and :attr:`NuisanceEstimates.treatment_mechanism` reads ``"estimated"``.  The
    type records that the declaration entered the estimate, which the constructions that
    reuse a declared mechanism in every fold must not meet; they refuse it before any
    learner and assert it where they would read it.
    """


@dataclass(frozen=True)
class UnfittedPropensity(Propensity):
    """The ``fit_treatment=False`` value: a mechanism that was never estimated.

    :func:`fit_nuisances` has to return the ordinary container even when it skipped the
    treatment model, because the outcome and missingness fits travel in it.  What it must
    *not* return is an array a consumer can quietly use.  Zeros would be usable: they clip
    to :meth:`Propensity.bounded`'s floor and give a finite, plausible, wrong estimate.  So
    the values are ``NaN`` and every read accessor raises. A collaborative caller replaces
    the whole object before targeting; the missing-outcome natural-course target retains it
    because that target must not read a treatment mechanism. :meth:`arm` and
    :meth:`truncate` refuse directly,
    and :meth:`Propensity.bounded` refuses through :meth:`truncate`, so one override
    covers both truncating accessors. A value with no arm, the direct Riesz fit of a
    continuous dose, holds no number to misuse, so it truncates to its empty array.
    """

    def _unfitted(self) -> ValueError:
        return ValueError(
            "this treatment mechanism was never fitted: a collaborative "
            "estimator must replace the fit_treatment=False value before reading g, and "
            "a natural-course target must not read it at all"
        )

    def arm(self, arm: float) -> FloatArray:
        raise self._unfitted()

    def truncate(self, bounds: tuple[float, float]) -> Truncation:
        if self.values.shape[1] == 0:
            return super().truncate(bounds)
        raise self._unfitted()


class NodeOutcome(InitialFit):
    """A dose-response fit's outcome regression: the observed dose here, the nodes elsewhere.

    The predictions at the quadrature doses live per fold in
    :attr:`NuisanceEstimates.node_predictions` (:class:`NodePredictions`), so there are no
    ``(n,)`` arms to hold, and reading :attr:`arms` raises rather than returning an empty
    mapping a reader could mistake for a fit with no counterfactual.
    """

    def __init__(self, observed: FloatArray) -> None:  # numpydoc ignore=GL08
        object.__setattr__(self, "_observed", observed)

    @property
    def observed(self) -> FloatArray:
        return cast(FloatArray, self.__dict__["_observed"])

    @property
    def arms(self) -> dict[float, FloatArray]:
        raise ValueError(
            "a dose-response fit keeps its node predictions per fold in node_predictions"
        )

    def __repr__(self) -> str:
        return f"NodeOutcome(observed=<{self.observed.shape[0]} rows>)"


class UnfittedOutcome(InitialFit):
    """The ``fit_outcome=False`` value: an outcome regression that was never fitted.

    :func:`fit_nuisances` returns the ordinary container even when it skipped the outcome
    model, because the treatment and missingness fits travel in it.  Every read of the
    regression raises :class:`~cleverly.exceptions.CapabilityError`, so no consumer can
    use a placeholder array as a prediction.  Two fits build it:
    :class:`~cleverly.estimators.iptw.AdaptiveIPTW`, and a :class:`~cleverly.TMLE` fit whose
    only estimand reads the observed law alone (the complete-outcome natural-course mean,
    which fits no learner at all).
    """

    def __init__(self) -> None:  # numpydoc ignore=GL08
        # No arrays: the frozen dataclass initialiser would assign them.
        pass

    @staticmethod
    def _unfitted() -> CapabilityError:
        return CapabilityError(
            "this fit has no outcome regression: AdaptiveIPTW weights the observed outcomes "
            "and fits only the treatment mechanism and the reduced regression of the outcome "
            "on it, and a TMLE fit whose only estimand is the complete-outcome natural-course "
            "mean ey_obs reads the observed law alone and fits no learner",
            reason=RefusalReason.API_REDIRECTION,
            alternative=(
                "Fit tmle or drtmle with an estimand that reads the outcome regression, such "
                "as an arm mean or a contrast."
            ),
        )

    @property
    def observed(self) -> FloatArray:
        raise self._unfitted()

    @property
    def arms(self) -> dict[float, FloatArray]:
        raise self._unfitted()

    def map_arms(self, fn: Callable[[FloatArray], FloatArray]) -> UnfittedOutcome:
        """The unfitted regression itself: it holds no array for ``fn`` to move."""
        del fn
        return self

    def shrunk(self, alpha: float) -> UnfittedOutcome:
        """The unfitted regression itself, as :meth:`map_arms` returns it."""
        del alpha
        return self

    def restrict(self, index: IntArray) -> UnfittedOutcome:
        """The unfitted regression itself, as :meth:`map_arms` returns it."""
        del index
        return self

    def __repr__(self) -> str:
        return "UnfittedOutcome()"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, UnfittedOutcome)

    def __hash__(self) -> int:
        return hash(UnfittedOutcome)


class WeightedOutcome(UnfittedOutcome):
    """The outcome record of a clustered fit that weights the observed outcomes.

    :class:`~cleverly.estimators.iptw.AdaptiveIPTW` fits no regression of the outcome on the
    covariates, so every read of one still raises. The arm leverage correction of a clustered fit
    needs the residual part of each mean's curve, which this holds.

    Parameters
    ----------
    parts : mapping of float to tuple of ndarray
        For the code of each mean, the ``(n,)`` residual part ``I (T - Q_r) / g`` of its curve
        and the ``(n,)`` values whose weighted mean is the estimate, both on the ``[0, 1]`` scale.
    """

    parts: Mapping[float, tuple[FloatArray, FloatArray]]

    def __init__(self, parts: Mapping[float, tuple[FloatArray, FloatArray]]) -> None:
        object.__setattr__(self, "parts", dict(parts))


@dataclass(frozen=True)
class InnerDesigns:
    r"""One fold-free copy of the primary nuisances per outer fold: **leave two folds out**.

    Entry ``k`` holds, at row ``j`` in fold ``m != k``, the prediction of a model fitted on
    ``assignment ∉ {k, m}``.  So it never saw outer fold ``k``, and it never saw row ``j``
    either -- both properties at once, which is what the foldwise reduced regression needs and
    what neither an independent split nor per-outer-fold designs give.  One model serves
    each unordered pair ``{k, m}`` (:func:`fit_inner_designs`).  At fold ``k``'s own rows
    entry ``k`` holds the production arrays.  Fold ``k``'s reduced regression never trains
    there, and the slab's tilt there equals the production tilt, so slab ``k`` holds the
    production state at those rows at every refit.  The foldwise construction takes its
    **evaluation** designs from the production arrays exactly as the pooled one does, and
    differs only in what fold ``k``'s reduced regression **trains** on.

    **The inner split is the outer split**, used a second time, which is not an economy.  A
    freshly drawn one would add randomness the fit's ``random_state`` does not determine and
    would have to re-establish the cluster integrity :func:`~cleverly.learners.crossfit.
    make_folds` already checked; reusing the assignment inherits both.  It also fixes the
    inner training size at ``(K-2)/K`` of the sample against production's ``(K-1)/K`` --
    the smallest mismatch reachable with ``K(K-1)/2`` extra fits, and the one respect
    in which this is not the production estimator at a different split.

    **That mismatch is not the covariate shift** :func:`~cleverly.estimators.reduced.
    fit_reduced` rejects per-outer-fold designs for.  There the training designs would be a
    model's **in-sample** predictions and the test design its out-of-sample one, which is a
    first-order difference between two things that do not converge to each other.  Here both
    are out of sample and the gap is between two cross-fitted models of the same nuisance,
    which vanishes with the stabilisation the expansion already assumes.

    Attributes
    ----------
    outcome, propensity:
        One per outer fold, in fold order, each full length.  Both are the ordinary types
        rather than bare arrays, so a fold's copy is shape-checked on construction and its
        arm keys cannot silently disagree with the fit's.
    reduced:
        Fold ``k``'s reduced regressions evaluated at every row of slab ``k``, one
        :class:`~cleverly.estimators.reduced.ReducedSet` per outer fold.  Empty until the
        reductions are first fitted.  The own-fold rows of slab ``k`` equal the production
        arrays, because the ``m = k`` slice is the production model.

    Carried on :attr:`NuisanceEstimates.inner` and used by :class:`~cleverly.DRTMLE` with
    ``reduced_crossfit="foldwise"``.  Entry ``k`` is fold ``k``'s **slab**: outside fold
    ``k`` every array in it comes from a model that never saw outer fold ``k``.  The
    alternation tilts each slab along the covariate built from that slab and fold ``k``'s own
    reduced regressions, at the pooled ``epsilon``.  So, given the ``epsilon`` history, fold
    ``k``'s reduced regressions stay functions of the fold-``k`` complement at every round
    (``docs/technical-reference/dr-tmle/targeting.md``, "Reduced-regression cross-fitting").
    The ``epsilon`` values themselves are solved on every row, fold ``k`` included.
    """

    outcome: tuple[InitialFit, ...]
    propensity: tuple[Propensity, ...]
    reduced: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if len(self.outcome) != len(self.propensity):
            raise ValueError(
                "the inner outcome and mechanism designs must cover the same outer folds; "
                f"got {len(self.outcome)} and {len(self.propensity)}"
            )
        if not self.outcome:
            raise ValueError("inner designs must cover at least one outer fold")

    @property
    def n_folds(self) -> int:
        return len(self.outcome)


@dataclass(frozen=True)
class CompanionEstimates:
    r"""The fit's nuisances evaluated at rows it never saw, one copy per outer fold.

    What this is for is a benchmark-only fitted nuisance object exposing a prediction at new
    rows, *per fold*, so that :math:`P_0\hat D` -- the
    population mean of the **fitted** doubly-robust curve, which
    the remainder diagnostic needs and which :math:`P_n\hat D` is refused as a
    substitute for -- can be integrated against an independent draw.  This is that object,
    and it holds arrays rather than models for the reason
    :class:`~cleverly.estimators.reduced.ReducedSet` does: a model cannot be serialised
    with a result, and a *replay* of the alternation outside the library would be a second
    implementation of a state map whose whole difficulty is that it is not
    ``expit(logit Q + eps*H)``.

    Every array here is therefore produced by the **same fitted model object** the
    production array came from (:func:`cross_fit_companion`) and moved by the **same step
    sequence** the production arrays took
    (:attr:`~cleverly.fluctuation.iterative.Fluctuation.carried`).  What makes that
    checkable rather than asserted is that handing the fitting frame back in as the
    companion must reproduce the fit's own out-of-fold arrays exactly, fold by fold --
    ``tests/unit/test_drtmle_companion.py``.

    Attributes
    ----------
    data:
        The companion rows themselves, as a :class:`~cleverly.data.CausalData`, so that
        every clever-covariate builder can be reused verbatim at them rather than
        reimplemented.  They contribute to no fit, no score and no fold.
    outcome, propensity:
        One per outer fold, in fold order, each ``m`` rows long: entry ``k`` is fold ``k``'s
        model evaluated at every companion row.
    fold_sizes:
        Rows of the **fitting** sample held out by each fold.  §5's averaging convention is
        the fold-weighted mean, :math:`\sum_k (n_k/n) P_0 \hat D^{(k)}`, and this is what
        weights it; a study that averaged the slabs equally would be reporting a different
        convention without saying so.
    reduced:
        The three reduced regressions at the companion rows, one set per outer fold, filled
        in by :func:`~cleverly.estimators.reduced.fit_reduced`.  Empty until then.
    """

    data: CausalData
    outcome: tuple[InitialFit, ...]
    propensity: tuple[Propensity, ...]
    fold_sizes: tuple[int, ...]
    reduced: tuple[ReducedSet, ...] = ()

    def __post_init__(self) -> None:
        if len(self.outcome) != len(self.propensity) or len(self.outcome) != len(self.fold_sizes):
            raise ValueError(
                "the companion outcome, mechanism and fold sizes must cover the same outer "
                f"folds; got {len(self.outcome)}, {len(self.propensity)} and "
                f"{len(self.fold_sizes)}"
            )
        if not self.outcome:
            raise ValueError("companion estimates must cover at least one outer fold")

    @property
    def n_folds(self) -> int:
        return len(self.outcome)

    @property
    def n(self) -> int:
        """Companion rows."""
        return int(self.outcome[0].n)

    @property
    def fold_weights(self) -> FloatArray:
        """``n_k / n``: fold ``k``'s share of the rows *it held out*, which is the weighting
        a fold-conditional average over the slabs is taken with.  Equal weights are the same
        thing only on a balanced split.
        """
        sizes = np.asarray(self.fold_sizes, dtype=float)
        return sizes / float(sizes.sum())


@dataclass(frozen=True)
class FoldMechanisms:
    r"""Leave-two-folds-out mechanisms, one full-length slab entry per outer fold.

    Entry ``k`` holds, at row ``j`` in fold ``m != k``, the prediction of a model fitted on
    ``assignment`` outside ``{k, m}``, and at fold ``k``'s own rows a copy of the production
    array, which ``_solve_key`` overwrites with the key's production mechanism.  So entry
    ``k`` at a training row of fold ``k`` never saw fold ``k`` and never saw that row, which is
    the property the fold-wise reduced regression of :class:`~cleverly.AdaptiveIPTW` needs.
    The layout is :class:`InnerDesigns`', for the mechanisms the fold-wise construction reads:
    the treatment mechanism, the treatment observation mechanism and the outcome observation
    mechanism.  Built by :func:`fit_fold_mechanisms`.

    Parameters
    ----------
    propensity : ndarray or None
        ``(K, n, C)``, untruncated, or ``None`` when no treatment mechanism was fitted.
    treatment_observation : ndarray or None
        ``(K, n)``, ``P(Delta_A = 1 | W)``, or ``None``.
    missingness : ndarray or None
        ``(K, n, C')``, the outcome observation mechanism, or ``None``.
    """

    propensity: FloatArray | None = None
    treatment_observation: FloatArray | None = None
    missingness: FloatArray | None = None


@dataclass(frozen=True)
class NodePredictions:
    """The outcome regression at every quadrature dose of a dose-response fit, kept per fold.

    Each cross-fitting fold's worker predicts its held-out rows at every node and returns
    one ``(n_f, K)`` matrix; the fit keeps those matrices as they came rather than
    scattering them into ``K`` vectors of ``n`` and stacking those again into an ``(n, K)``
    matrix, which held the predictions twice (X106 part D2b).  Row ``tests[f][j]`` of the
    data has its predictions in ``matrices[f][j]``; an in-sample fit has one fold holding
    every row.

    Parameters
    ----------
    tests : tuple of ndarray
        Each fold's held-out rows, in fold order.
    matrices : tuple of ndarray
        Each fold's ``(n_f, K)`` C-ordered predictions on the ``[0, 1]`` scale, column ``k``
        at node ``k``.
    """

    tests: tuple[IntArray, ...]
    matrices: tuple[FloatArray, ...]

    @property
    def n_nodes(self) -> int:
        """Return the number of nodes ``K``."""
        return int(self.matrices[0].shape[1])

    @functools.cached_property
    def _location(self) -> tuple[IntArray, IntArray]:
        n = sum(int(test.size) for test in self.tests)
        fold = np.empty(n, dtype=np.int64)
        position = np.empty(n, dtype=np.int64)
        for f, test in enumerate(self.tests):
            fold[test] = f
            position[test] = np.arange(test.size)
        return fold, position

    @property
    def nbytes(self) -> int:
        """Return the bytes the matrices hold."""
        return int(sum(matrix.nbytes for matrix in self.matrices))

    def __getstate__(self) -> dict[str, Any]:
        # The row lookup is rebuilt from ``tests`` on first use, so an artifact holds none.
        state = dict(self.__dict__)
        state.pop("_location", None)
        return state

    def block(self, rows: IntArray, start: int, stop: int) -> FloatArray:
        """``(len(rows), stop - start)`` predictions of ``rows`` at nodes ``start:stop``.

        Parameters
        ----------
        rows : ndarray
            Data rows, in any order.
        start : int
            First node.
        stop : int
            One past the last node.

        Returns
        -------
        ndarray
            A new C-ordered array, holding exactly the stored values.
        """
        fold, position = self._location
        out = np.empty((rows.size, stop - start), dtype=float)
        at = fold[rows]
        for f in np.unique(at):
            chosen = at == f
            out[chosen] = self.matrices[f][position[rows[chosen]], start:stop]
        return out


@dataclass(frozen=True)
class NuisanceEstimates:
    """Cross-fitted nuisance predictions and the diagnostics that came with them.

    Attributes
    ----------
    propensity:
        Out-of-fold ``g(a | W)`` for every arm, *not* truncated -- see
        :class:`Propensity`.  On a **continuous** treatment there are no arms and no
        propensity: the mechanism is ``density`` instead, and this holds an ``(n, 0)``
        placeholder so that ``n`` and ``arms`` keep answering.  Every reader that would
        misread that placeholder as a real mechanism refuses a continuous fit by name --
        :func:`~cleverly.sensitivity.positivity_report` is the one that would otherwise
        report a spurious simplex deviation.
    outcome:
        Initial outcome regression on the ``[0, 1]`` scale, at the observed
        treatment and at every counterfactual arm.
    missingness, intermediate:
        ``(n, K)`` arrays indexed by treatment arm, or ``None`` when not applicable.
        On a ``policies=`` fit the targeting arrays have shape ``(n, S + 1)`` with
        column ``0`` at the observed dose and column ``s + 1`` at
        :math:`d_s(A, W)`, which is
        :attr:`~cleverly.interventions.PolicySet.design`'s first axis exactly.  Both stay
        **untruncated** here and are bounded at targeting time by
        :meth:`bounded_missingness` and :meth:`intermediate_density`, which is what keeps
        ``nuisance_bound=`` a choice ``retarget`` can revisit without refitting.
    record_predictions : dict
        For binomial fits with categorical modified policies, the interval reads
        outcome predictions at every treatment level in propensity column order.
        Keys are intermediate levels, or ``None`` without an intermediate.
    record_missingness : ndarray or None
        Unbounded response probabilities at those treatment levels.
    record_intermediate : ndarray or None
        Unbounded probabilities of an intermediate value of one at those levels.
    scaler:
        The transformation used to put the outcome on ``[0, 1]``.
    diagnostics:
        Per-nuisance Super Learner weights and cross-validated risks, when a
        Super Learner was used.
    """

    propensity: Propensity
    outcome: InitialFit
    scaler: OutcomeScaler
    folds: Folds
    #: Optional outcome state from which targeting must continue.  Ordinarily the
    #: targeting step starts at ``outcome``.  A collaborative estimator is different:
    #: model selection returns a *targeted* candidate Qbar and the reported estimator
    #: must continue from that selected state, while ``outcome`` remains the genuine
    #: initial learner fit used by nuisance diagnostics.
    targeting_outcome: InitialFit | None = None
    #: The initial fit that sets the outcome floor when :attr:`outcome` is itself a targeted
    #: fit, on the local copy that ``CTMLE`` hands to its reported solve.  That solve then
    #: keeps the floor of the search and does not clip its start.  ``None`` everywhere else.
    floor_outcome: InitialFit | None = None
    #: The partner mechanism ``g+`` of a C-TMLE0 fit (``CTMLE(strategy="derivative")``),
    #: untruncated and out of fold when cross-fitted, or ``None`` for every other fit.
    #: Stored because the derivative columns are rebuilt from it at the bounds of a
    #: ``retarget``, as :attr:`propensity` is.
    treatment_partner: Propensity | None = None
    missingness: FloatArray | None = None
    intermediate: FloatArray | None = None
    #: ``P(Delta_A = 1 | W)``, ``(n,)`` and untruncated, on a fit with a declared missing
    #: treatment, or ``None``.  The first factor of the composite mechanism that
    #: :func:`~cleverly.estimators.composite.composite_mechanism` forms.  When it is set,
    #: :attr:`propensity` is ``P(A = a | Delta_A = 1, W)`` and :attr:`missingness` is
    #: ``P(Delta = 1 | A = a, Delta_A = 1, W)``, each fitted on the rows it conditions on.
    treatment_observation: FloatArray | None = None
    #: The full-covariate outcome observation model ``P(Delta = 1 | A = a, W)`` (on the
    #: composite route, ``P(Delta = 1 | A = a, Delta_A = 1, W)``), ``(n, K)`` and untruncated,
    #: when :attr:`missingness` holds a different factor, or ``None``.  A per-arm
    #: outcome-adaptive :class:`~cleverly.CTMLE` fits its observation factor on the arm's
    #: outcome prediction, so :attr:`missingness` is that design factor and this field keeps
    #: the model the missingness tilt reads.  No targeting code reads it.
    #: :func:`tilt_missingness` is the one accessor.
    tilt_missingness: FloatArray | None = None
    treatment_covariates: tuple[str, ...] = ()
    #: One record of the fitted treatment learner per fold, in fold order, when the fit
    #: estimated a discrete mechanism with a learner, else ``None``.  The plug-in
    #: omitted-variable bound reads it for the mechanism score of its standard error
    #: (:mod:`cleverly.sensitivity._mechanism_stack`).
    treatment_fits: tuple[MechanismFit, ...] | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    # Set only on the local copy used to assemble the fitted policy records.
    _record_inputs: tuple[tuple[float, float], float, float | None, FloatArray | None] | None = (
        field(default=None, repr=False, kw_only=True)
    )
    outcome_task: Task = "regression"
    #: Outcome regression evaluated at every requested level of the intermediate
    #: variable, when more than one was asked for.  ``outcome`` is the entry for the
    #: level this object currently targets; :meth:`at_level` swaps it.
    #:
    #: Populated because the controlled direct effect at ``z = 0`` and at ``z = 1``
    #: share *every* nuisance model -- the only difference is which counterfactual
    #: design the outcome regression is predicted onto -- so fitting them separately
    #: refits all four models to get two extra prediction vectors.
    outcome_by_level: dict[float, InitialFit] = field(default_factory=dict)
    # Discrete modified policies use component codes in outcome.arms and
    # observed-first mechanism columns. The interval needs every treatment
    # level on every row, including levels no component assigns that row.
    record_predictions: dict[float | None, tuple[FloatArray, ...]] = field(default_factory=dict)
    record_missingness: FloatArray | None = None
    record_intermediate: FloatArray | None = None
    #: The regimes this fit targets, evaluated at every row, or ``None`` for an
    #: arm-indexed fit.  Carried with the nuisances rather than recomputed because
    #: everything that reuses a fit reuses them: ``retarget``, and so the truncation
    #: curve, the MNAR tilt and the omitted-variable bound, all take a
    #: :class:`NuisanceEstimates` and must target the same regimes the fit declared --
    #: including on a result read back from disk, where the rules that built the
    #: densities are no longer callable.
    regimes: RegimeSet | None = None
    #: The conditional treatment density ``g(a | W)`` on a continuous fit, evaluated at
    #: every row and every bin, or ``None`` when the treatment has arms.  This is the
    #: mechanism half of double robustness there, standing where ``propensity`` stands
    #: for a discrete treatment.
    density: ConditionalDensity | MixedDensity | None = None
    #: The shifts this fit targets, evaluated against ``density``, or ``None`` for a fit
    #: that declared none.  Carried for the reason ``regimes`` is, and built *inside*
    #: :func:`fit_nuisances` rather than beside it -- unlike a regime, a shift's clever
    #: covariate is a ratio of densities, so it cannot be evaluated until the density
    #: exists, and evaluating it here is what makes "g(A | W) and g(A - delta | W) come
    #: from the same out-of-fold model" structural rather than an invariant to maintain.
    policies: PolicySet | None = None
    #: The incremental interventions this fit targets, evaluated against ``propensity``,
    #: or ``None`` for a fit that declared none.  Built *inside* :func:`fit_nuisances`
    #: for the reason ``policies`` is, and a sharper one: the tilt is a functional of the
    #: mechanism, so evaluating it where the mechanism is made is what keeps "the tilt
    #: and the g it tilts came from one out-of-fold model" structural rather than an
    #: invariant to maintain.  A regime, by contrast, is attached *outside* -- and could
    #: not be built here, since it needs no mechanism at all.
    #:
    #: After targeting this is replaced by :meth:`retilted` with the *fluctuated*
    #: mechanism, so that the influence curve's ``(A - g)`` and the plug-in agree.  The
    #: copy on ``result.nuisance`` is the initial one, exactly as ``outcome`` is.
    incremental: IPSISet | None = None
    #: The working model this fit projects the counterfactual means onto, evaluated at
    #: every row and every arm, or ``None`` for a fit that declared none.  Carried for the
    #: reason ``regimes`` is, and built *beside* :func:`fit_nuisances` rather than inside
    #: it -- unlike a shift, a working model's design is a function of the covariates
    #: alone and needs no mechanism to evaluate.
    msm: MSMSet | None = None
    #: The projection of a conditional contrast, evaluated once on the data, or ``None``.
    #: Carried for the reason ``msm`` is: a retarget reads the evaluated basis and never the
    #: declaration's callables.  Typed loosely because
    #: :mod:`cleverly.effect_modification` imports nothing from this module's callers.
    effect_modification: Any = None
    #: The reduced-dimension regressions of the doubly-robust-inference variant, or
    #: ``None`` for every fit that is not one.  Carried for the reason ``regimes`` is,
    #: and built *outside* :func:`fit_nuisances` -- unlike ``policies`` and ``incremental``,
    #: which are here because every fit that declares them needs them, this belongs to
    #: one variant and is fitted in its ``_nuisances`` override.  The invariant those two
    #: are built inside for survives anyway:
    #: :func:`~cleverly.estimators.reduced.fit_reduced` takes a whole
    #: :class:`NuisanceEstimates` and reads ``folds`` off it, so it cannot be handed a
    #: mechanism and a split that did not come from one construction.
    reduced: ReducedSet | MissingOutcomeReducedSet | None = None
    #: Fold-free copies of the primary nuisances, or ``None`` for every fit that did not
    #: ask for them -- which is every fit but a :class:`~cleverly.DRTMLE` with
    #: ``reduced_crossfit="foldwise"``.  Carried here rather than in that estimator for the
    #: reason ``reduced`` is: :func:`~cleverly.estimators.reduced.fit_reduced` takes a whole
    #: :class:`NuisanceEstimates` and reads ``folds`` off it, so the designs and the split
    #: they were built against cannot come apart.  See :class:`InnerDesigns`.
    inner: InnerDesigns | None = None
    #: Joint complete-arm construction used to validate a cached DR-TMLE solve.
    arm_decision: _ArmDecision | None = field(default=None, kw_only=True)
    #: The same nuisances evaluated at an independent draw, one copy per outer fold, or
    #: ``None`` for every fit that declared no ``evaluation=``.  Carried here for the reason
    #: ``inner`` is -- :func:`~cleverly.estimators.reduced.fit_reduced` reads it off the
    #: object it is handed, so the companion designs and the split cannot come apart -- and
    #: it is what :math:`P_0\\hat D` is integrated from.  See :class:`CompanionEstimates`.
    companion: CompanionEstimates | None = None
    #: The outcome regression predicted at each requested probe dose, keyed as
    #: :func:`fit_nuisances`'s ``probe_doses``: the boundary and the last moved dose of a
    #: population-target tuned cap (X40 part (e2)).  Empty on every other fit.
    outcome_probes: dict[str, FloatArray] = field(default_factory=dict)
    #: With an intermediate, :attr:`outcome_probes` at each requested level ``z`` (X75
    #: part (d)).  Empty on every other fit.
    outcome_probes_by_level: dict[float, dict[str, FloatArray]] = field(default_factory=dict)
    #: With an intermediate and a tuned cap, the policy set at each level, whose curve
    #: terms read the regression at that level; :meth:`at_level` swaps it in.  Empty on
    #: every other fit.
    policies_by_level: dict[float, PolicySet] = field(default_factory=dict)
    #: Leave-two-folds-out mechanisms, or ``None`` for every fit that did not ask for them --
    #: which is every fit but a cross-fitted :class:`~cleverly.AdaptiveIPTW`.  See
    #: :class:`FoldMechanisms` and :meth:`at_fold`.
    fold_mechanisms: FoldMechanisms | None = None
    #: ``(n, V)`` ``int8`` arm indices, or ``None`` for every fit that did not ask for them:
    #: entry ``[i, v]`` is the index, in the sorted arm codes, of the arm
    #: :math:`\arg\max_a \bar Q_v(a, W_i)` that the outcome regression fitted on fold
    #: ``v``'s training rows predicts best at row ``i``, a tie going to the lowest arm code.
    #: At two arms it is ``1`` exactly where the blip :math:`\bar Q_v(1, W_i) - \bar Q_v(0,
    #: W_i)` is positive.  :func:`fit_nuisances` fills it under ``fold_plug_in_rules=True``
    #: from the fold models that made the out-of-fold predictions.  A plug-in learned-rule
    #: fit moves it into its regime set
    #: (:func:`~cleverly.interventions.learned.learned_rule_treat`) and clears it here.
    #: With an intermediate it is the matrix of the level :attr:`outcome` is evaluated at.
    fold_plug_in_rules: np.ndarray | None = None
    #: The ``(n, V)`` matrix of :attr:`fold_plug_in_rules` at every level of the
    #: intermediate, from the outcome regression at :math:`(a, z)`: entry ``[i, v]`` at level
    #: ``z`` is :math:`\arg\max_a \bar Q_v(a, z, W_i)` (X11 (j)).  Empty without an
    #: intermediate or without ``fold_plug_in_rules=True``.  A plug-in learned-rule fit moves
    #: each level's matrix into that level's regime set and clears it here.
    fold_plug_in_rules_by_level: dict[float, np.ndarray] = field(default_factory=dict)
    #: The spread between the folds of the effect :math:`\bar Q_v(1, W_i) - \bar Q_v(0, W_i)`
    #: at every row, on the scaled outcome, or ``None`` for every fit that did not ask for it
    #: (``fold_effect_spread=True``, two arms and two or more folds).  A learned-rule fit moves
    #: it into its regime set with the fold rules and clears it here.
    fold_effect_spread: FoldSpread | None = None
    #: :attr:`fold_effect_spread` at every level of the intermediate, or empty.
    fold_effect_spread_by_level: dict[float, FoldSpread] = field(default_factory=dict)
    #: The regime set of each level of the intermediate, when the regimes depend on the
    #: level: a learned rule beside an intermediate learns its fold rules from the outcome
    #: regression at that level (X11 (j)), so each level has its own.  Empty on every
    #: other fit, whose one :attr:`regimes` serves every level.  :meth:`at_level` swaps it.
    regimes_by_level: dict[float, RegimeSet] = field(default_factory=dict)
    #: The one-based folds whose training rows held a single value of a binary outcome, so
    #: that the fold's outcome regression is that value and no learner ran there
    #: (:class:`ConstantFit`).  On a per-arm regression a fold counts when any arm's model
    #: is constant.  Empty on an in-sample fit: a per-arm in-sample regression takes the rule
    #: on an arm with one outcome value, and the constant-cell status reports it.
    outcome_constant_folds: tuple[int, ...] = ()
    #: The outcome regression at a dose-response fit's quadrature doses, per fold
    #: (:class:`NodePredictions`); ``None`` on every other fit.  :attr:`outcome` then holds
    #: the observed-dose predictions and no arms.
    node_predictions: NodePredictions | None = None
    #: The direct Riesz representer of every member of a ``method="riesz_tmle"`` fit with
    #: ``DirectRiesz`` (:class:`cleverly.riesz.direct.DirectRepresenter`), learned out of fold
    #: on the same folds; ``None`` on every other fit. Such a fit leaves the treatment
    #: mechanism unfitted, and its targeting reads this instead.
    riesz: Any = None
    #: The state a sampling design holds to retarget this fit and rebuild its curves, a
    #: :class:`~cleverly.estimators.two_phase.TwoPhaseState` on a two-phase fit's second
    #: pass, or ``None``.
    design: Any = None
    #: The draw's fitted fold learners under ``keep_learners=True``
    #: (:class:`~cleverly.learners.kept.FittedLearners`); ``None`` when nothing was kept.
    fitted_learners: FittedLearners | None = None

    def at_fold(self, fold: int) -> NuisanceEstimates:
        """The same nuisances with every mechanism replaced by entry ``fold`` of the slabs.

        A construction that composes the mechanism factors (the composite mechanism, the
        response probability at the realised arm) then reads fold ``fold``'s leave-two-out
        design at every row.  Raises when the fit kept no :attr:`fold_mechanisms`.
        """
        slab = self.fold_mechanisms
        if slab is None:
            raise ValueError("this fit kept no fold mechanisms; see fit_fold_mechanisms")
        changes: dict[str, Any] = {"fold_mechanisms": None}
        if slab.propensity is not None:
            changes["propensity"] = type(self.propensity)(
                np.asarray(slab.propensity[fold], dtype=float), self.propensity.arms
            )
        if slab.treatment_observation is not None:
            changes["treatment_observation"] = np.asarray(
                slab.treatment_observation[fold], dtype=float
            )
        if slab.missingness is not None:
            changes["missingness"] = np.asarray(slab.missingness[fold], dtype=float)
        return replace(self, **changes)

    def retilted(self, mechanism: FloatArray) -> NuisanceEstimates:
        """The same nuisances with every tilt re-evaluated at the ``(n, K)`` ``mechanism``.

        Named for the invariant rather than for its one caller: nothing derived from
        ``g`` may be left stale when ``g`` moves.  The mechanism fluctuation calls this
        after each update, and the object it returns is what the influence curve and the
        next clever covariate are built from.
        """
        if self.incremental is None:
            raise ValueError("this fit declared no incremental interventions to re-tilt")
        return replace(self, incremental=self.incremental.at(mechanism))

    @property
    def n(self) -> int:
        return self.propensity.n

    @property
    def arms(self) -> tuple[float, ...]:
        """The arm codes every per-arm array here is keyed by."""
        if not self.propensity.arms and self.msm is not None and self.msm.continuous:
            return self.msm.arms
        return self.propensity.arms

    @property
    def fits_treatment(self) -> bool:
        """Whether a treatment mechanism was estimated at all.

        The one predicate six readers share, rather than six ``isinstance`` tests
        against a private staging class: the positivity warning, the support report, the
        truncation curve's default axis and its refusal, and two nuisance-diagnostic
        rows all need the same fact.  Written here because this container is the only
        object that holds the answer, and because a reader that has to import
        :class:`UnfittedPropensity` to ask the question is a reader that can also
        accidentally construct one.

        The summary line that names the propensity bound reads
        :attr:`~cleverly.estimators.base.TMLEConfig.fits_treatment` instead.  That is
        the same fact recorded at fit time, because a result read back from disk has a
        config and need not still have nuisances.
        """
        return not isinstance(self.propensity, UnfittedPropensity)

    @property
    def fits_outcome(self) -> bool:
        """Whether an outcome regression was fitted at all.

        False on the ``fit_outcome=False`` path: an
        :class:`~cleverly.estimators.iptw.AdaptiveIPTW` fit, and a TMLE fit whose only
        estimand reads the observed law alone (the complete-outcome natural-course mean).
        """
        return not isinstance(self.outcome, UnfittedOutcome)

    @property
    def treatment_mechanism(self) -> str:
        """``"known"`` when the propensity is the declared mechanism, else ``"estimated"``.

        Read off the type of :attr:`propensity`, so the record and the arrays the fit divided
        by cannot disagree.  A mechanism that was never fitted, on the natural-course target,
        reports ``"estimated"``: that target reads no mechanism at all.
        """
        return "known" if isinstance(self.propensity, KnownPropensity) else "estimated"

    def missingness_at_realised_arm(self, treatment: FloatArray) -> FloatArray | None:
        """``P(Delta = 1 | A, W)`` read at each row's *own* treatment, ``(n,)``.

        The stored array is ``(n, K)``, one column per arm, so reading it whole asks a
        positivity question about counterfactual arms.  A target whose clever covariate
        divides by the response probability at the realised arm -- the natural-course
        mean is the one shipped example -- must report the column it actually divided
        by.  Returns ``None`` when no response mechanism was fitted.

        Parameters
        ----------
        treatment : ndarray
            The realised treatment codes, ``(n,)``.

        Returns
        -------
        ndarray or None
            The per-row response probability, ``NaN`` at a row whose treatment matches no arm
            (an unrecorded treatment), or ``None`` when ``missingness`` is unset.
        """
        if self.missingness is None:
            return None
        return self._at_realised_arm(np.asarray(self.missingness, dtype=float), treatment)

    def intermediate_at_realised_arm(
        self, treatment: FloatArray, level: float
    ) -> FloatArray | None:
        """``P(Z = level | A, W)`` read at each row's *own* treatment, ``(n,)``, untruncated.

        The twin of :meth:`missingness_at_realised_arm` for the intermediate mechanism, with
        the ``z`` / ``1 - z`` convention of :meth:`intermediate_density`.

        Parameters
        ----------
        treatment : ndarray
            The realised treatment codes, ``(n,)``.
        level : float
            The level of the intermediate variable, 0 or 1.

        Returns
        -------
        ndarray or None
            The per-row probability, ``NaN`` at a row whose treatment matches no arm, or
            ``None`` when ``intermediate`` is unset.
        """
        probabilities = self.intermediate_density(level, 0.0)
        if probabilities is None:
            return None
        return self._at_realised_arm(np.asarray(probabilities, dtype=float), treatment)

    def _at_realised_arm(self, matrix: FloatArray, treatment: FloatArray) -> FloatArray:
        """Column ``arm`` of ``matrix`` at each row whose treatment is ``arm``, ``NaN`` elsewhere.

        ``NaN`` rather than 0 at an unmatched row, so a reader that forgets the
        recorded-treatment mask gets a missing value and not a probability of 0.
        """
        observed = np.asarray(treatment, dtype=float).reshape(-1)
        realised = np.full(observed.shape[0], np.nan, dtype=float)
        for column, arm in enumerate(self.arms):
            mask = observed == arm
            realised[mask] = matrix[mask, column]
        return realised

    def at_level(self, value: float) -> NuisanceEstimates:
        """The same nuisances, with the outcome regression evaluated at ``Z = value``.

        A learned rule's regime set and fold rules depend on the level (X11 (j)), so they
        are swapped with the regression when the fit kept one per level.
        """
        level = check_level(value)
        fit = self.outcome_by_level.get(level)
        if fit is None:
            raise KeyError(
                f"no outcome regression was computed at intermediate level {value!r}; "
                f"have {sorted(self.outcome_by_level)}"
            )
        changes: dict[str, Any] = {"outcome": fit}
        if self.policies_by_level:
            changes["policies"] = self.policies_by_level[level]
        if self.outcome_probes_by_level:
            changes["outcome_probes"] = self.outcome_probes_by_level[level]
        if self.regimes_by_level:
            changes["regimes"] = self.regimes_by_level[level]
        if self.fold_plug_in_rules_by_level:
            changes["fold_plug_in_rules"] = self.fold_plug_in_rules_by_level[level]
        if self.fold_effect_spread_by_level:
            changes["fold_effect_spread"] = self.fold_effect_spread_by_level[level]
        return replace(self, **changes)

    def bounded_propensity(self, bounds: tuple[float, float]) -> FloatArray:
        """``g(a | W)`` truncated into ``bounds``, ``(n, K)`` -- see :meth:`Propensity.bounded`."""
        return self.propensity.bounded(bounds)

    def bounded_missingness(self, lower: float) -> FloatArray | None:
        """``P(Delta = 1 | A, W)`` truncated away from zero."""
        if self.missingness is None:
            return None
        return bound(self.missingness, lower, 1.0)

    def intermediate_density(self, value: float, lower: float) -> FloatArray | None:
        """``P(Z = z | A = a, W)`` for the targeted ``z``, truncated away from zero.

        Validates ``value`` because the branch below is silent about a level it does not
        recognise: anything other than ``1`` would fall through to the complement and
        return a perfectly plausible ``P(Z = 0 | A, W)`` for a parameter nobody asked
        for.  This accessor is the one place the ``z`` / ``1 - z`` convention lives, and
        every diagnostic that reports a denominator has to come through it.
        """
        if self.intermediate is None:
            return None
        level = check_level(value)
        probs = self.intermediate if level == 1.0 else 1.0 - self.intermediate
        return bound(probs, lower, 1.0)


@dataclass(frozen=True)
class DrawInference:
    """What one draw of the cross-fitting split reported for one estimand.

    The reported estimate of a repeated fit is the median over draws, with the
    split-adjusted variance of :func:`~cleverly.inference.median_estimates`. This record
    keeps the draw's own numbers, so each draw can be checked against a fit with
    ``repeats=1`` at its seed.

    Parameters
    ----------
    status : str
        The draw's inference status, before
        :func:`~cleverly.inference.influence.restamp_parameter_statuses` gives every draw
        of the estimand one parameter status.
    se : float
        The standard error of the draw's reported curve, on the reporting scale.
    curve : ndarray or None, default=None
        ``(n,)``, the draw's reported influence curve. Written by the per-arm
        outcome-adaptive :class:`~cleverly.CTMLE` with the stacked curve; ``None``
        elsewhere.
    shipped_se : float or None, default=None
        The standard error of the draw's uncorrected adaptive-propensity curve on an
        admitted per-arm fit with the stacked curve. ``None`` for a fit without a stack.
    """

    status: str
    se: float
    curve: FloatArray | None = None
    shipped_se: float | None = None


@dataclass(frozen=True)
class RepeatFit:
    """One draw of the cross-fitting split, with everything that draw produced.

    The result keeps this record private when it combines draws.
    A fit with ``repeats=R`` runs the whole construction ``R`` times over independent
    fold draws and reports the median of the estimates (see
    :func:`~cleverly.inference.median_estimates`). The four things a draw produces --
    its folds, its nuisance predictions, the ``epsilon`` its targeting step solved, and
    the targeted ``Qbar`` that came out -- are *not* interchangeable between draws, so
    they are held together here rather than in parallel tuples on the result.  The pairing
    is the point: an analysis that took one draw's targeted ``Qbar`` and another draw's
    mechanism would be describing a fit that never happened, and the two arrays would give
    no sign of it.

    ``fluctuations`` is keyed by target group exactly as
    :attr:`~cleverly.estimators.base.TMLEResult.fluctuations` is -- that attribute now
    reads through to the first repeat.

    Parameters
    ----------
    nuisance : NuisanceEstimates
        The out-of-fold nuisance predictions from this draw.  ``nuisance.folds`` is the
        draw itself, so a repeat carries the split that made it.
    fluctuations : dict of str to Fluctuation
        The solved fluctuation per target group, holding this draw's ``epsilon`` and its
        targeted outcome regression.
    psi : mapping of str to float, default={}
        This draw's own point estimates, per estimand -- the numbers the reported estimate
        is the median of (the mean over splits on a learned-rule fit).  The point estimates
        alone and not the whole :class:`~cleverly.ParameterEstimate`: what they exist for is
        :meth:`~cleverly.estimators.base.TMLEResult.repeat_spread`, and keeping ``R``
        further copies of every influence curve to compute a standard deviation of ``R``
        scalars would multiply the memory a fit holds for nothing.
    seed : int or None, default=None
        The concrete seed this draw ran under.  It seeded the folds, the learners and
        any C-TMLE selection folds.  Under ``random_state=None`` the engine drew it from
        operating-system entropy, so this field is the only record of it.  ``None`` only on
        a draw built by hand.
    inference : mapping of str to DrawInference, default={}
        This draw's own status and standard error per reported estimand, before the
        median.  The per-arm outcome-adaptive :class:`~cleverly.CTMLE` with the stacked
        curve also keeps the draw's curve and its shipped standard error.  Empty only on a
        draw built by hand.
    estimates : mapping of str to ParameterEstimate or None, default=None
        This draw's own estimate of every name it reports, with its influence curve.  It is an
        input of the combination and not a result to report: its interval reads one split, and
        its label is the label of the combined fit, which is what the studies measured.  The
        joint quantities of a fit that reports the median over draws read them, each
        computed in every draw and then combined:
        :meth:`~cleverly.estimators.base.TMLEResult.covariance` by the matrix rule of
        Chernozhukov et al. (2018, equation 3.14),
        :meth:`~cleverly.estimators.base.TMLEResult.contrast` and
        :meth:`~cleverly.estimators.base.TMLEResult.ratio` by the median of the per-draw
        values (equation 3.13), and on a conditional contrast's projection fit the
        heterogeneity test and the curve and band (P1 plan 2.3).  They cost ``R k n``
        floats in memory and in a saved result for ``k`` estimates of ``n`` rows over ``R``
        draws, 20 MB at 5 draws, 5 estimates and 100,000 rows; the features do not enter.
        ``None`` only on a draw built by hand.
    """

    nuisance: NuisanceEstimates
    fluctuations: dict[str, Fluctuation]
    psi: Mapping[str, float] = field(default_factory=dict)
    seed: int | None = None
    inference: Mapping[str, DrawInference] = field(default_factory=dict)
    estimates: Mapping[str, ParameterEstimate] | None = None

    @property
    def folds(self) -> Folds:
        """The split this draw realised."""
        return self.nuisance.folds


@dataclass(frozen=True, slots=True)
class SplitDiagnostic:
    """Raw curve diagnostics before combining splits."""

    source_status: str
    spread: float
    curve: FloatArray | None
    uncorrected_spread: float | None
    spread_scale: str
    context: str = field(default="one split", init=False)


@dataclass(frozen=True, slots=True)
class PointSplit:
    """The predictions, targeting steps and descriptive results of one split."""

    nuisance: NuisanceEstimates
    fluctuations: dict[str, Fluctuation]
    folds: Folds
    seed: int | None
    psi: dict[str, float]
    estimates: dict[str, SplitPoint] | None
    diagnostics: dict[str, SplitDiagnostic]
    context: str = field(default="one split", init=False)


def point_split(draw: RepeatFit) -> PointSplit:
    """Detach mutable point and diagnostic maps from the calculation."""
    points = None if draw.estimates is None else split_points(draw.estimates)
    diagnostics = {
        name: SplitDiagnostic(
            item.status,
            item.se,
            item.curve,
            item.shipped_se,
            points[name].spread_scale if points and name in points else "unknown",
        )
        for name, item in draw.inference.items()
    }
    return PointSplit(
        draw.nuisance, draw.fluctuations, draw.folds, draw.seed, dict(draw.psi), points, diagnostics
    )


def cross_fit_predictions(
    learner: Learner,
    design: Design,
    target: FloatArray,
    weights: FloatArray,
    folds: Folds,
    *,
    task: Task,
    predict_designs: Mapping[str, Design],
    fit_mask: BoolArray | None = None,
    groups: IntArray | None = None,
    clip: tuple[float, float] | None = None,
    classes: Sequence[float] | None = None,
    n_jobs: int = 1,
    remedy: str = _CROSS_FIT_REMEDY,
    constant_folds: list[int] | None = None,
    models: list[Any] | None = None,
    only: Sequence[int] | None = None,
    mean_one_weights: bool = False,
    units: IntArray | None = None,
) -> tuple[dict[str, FloatArray], list[SuperLearnerDiagnostics]]:
    """Out-of-fold predictions of one nuisance regression.

    Parameters
    ----------
    design, target, weights:
        Training data for the regression.  ``design`` may be a
        :class:`~cleverly.data.causal_data.RowDesign`, so each fold builds only its own
        training rows.
    predict_designs:
        Named design matrices to predict on -- for the outcome regression these are
        the observed treatment and every counterfactual arm, so a single pass over the
        folds produces everything the fluctuation needs.
    fit_mask:
        Rows eligible for *training*.  The outcome regression is fit only where the
        outcome is observed, but must still predict everywhere.
    groups:
        Cluster codes, forwarded to any learner that cross-validates internally so its
        inner folds keep clusters intact too -- see :func:`fit_on_rows`.
    classes:
        Set for a nuisance that is a conditional *distribution* over these classes
        rather than a single conditional mean -- the treatment mechanism of a ``K``-armed
        treatment.  Each named prediction then comes back ``(n, K)`` instead of ``(n,)``,
        with columns in ``classes`` order.
    remedy:
        The sentences a fold with no trainable rows closes its error with.
    constant_folds:
        A list that collects the training folds whose positive-weight rows hold one target
        value.  ``None`` fits the learner on every fold.  With a list, such a fold fits no
        learner and predicts that value, which is the maximum-likelihood fit of a binary
        target with one observed class.  The one-based index of each such fold is
        appended, and ``0`` stands for the in-sample fit.  Only a binary target with no
        ``classes`` takes it.
    models:
        A list that receives the fitted model of an in-sample fit: the learner, or a
        :class:`ConstantFit` for a target with one value.  ``None`` keeps nothing.  A
        stacked estimating equation reads the model's coefficients, so only the single
        fold takes it.
    only:
        The folds to fit, in any order.  ``None`` fits every fold.  The rows of a fold that
        is not fitted come back ``NaN``.  :func:`fit_inner_designs` passes it so that each
        leave-two-out pair of folds is fitted once.
    mean_one_weights:
        Rescale the weights of each fit's training rows to mean one, as
        :func:`cross_fit_companion` describes.
    units:
        The data unit of each row, for a learner whose ``fit`` names ``units``
        (:func:`fit_on_rows`).

    Returns
    -------
    Predictions per named design, and the Super Learner diagnostics per fold (empty
    when the learner is not a Super Learner).
    """
    predictions, _, diagnostics = cross_fit_companion(
        learner,
        design,
        target,
        weights,
        folds,
        task=task,
        predict_designs=predict_designs,
        companion_designs={},
        fit_mask=fit_mask,
        groups=groups,
        clip=clip,
        classes=classes,
        n_jobs=n_jobs,
        remedy=remedy,
        constant_folds=constant_folds,
        models=models,
        only=only,
        mean_one_weights=mean_one_weights,
        units=units,
    )
    return predictions, diagnostics


#: Bytes of one stacked prediction call of :func:`cross_fit_companion` (``stack_predictions``):
#: thousands of rows at any width, where a learner's per-call cost no longer matters (X142 9z).
_STACKED_BYTES = 64 << 20
#: Rows of one stacked prediction call at most, which a narrow design reaches first.
_STACKED_ROWS = 200_000
#: The key a fold worker returns its node matrix under (``node_designs``).
_NODE_MATRIX = "\x00nodes"


def cross_fit_companion(
    learner: Learner,
    design: Design,
    target: FloatArray,
    weights: FloatArray,
    folds: Folds,
    *,
    task: Task,
    predict_designs: Mapping[str, Design],
    companion_designs: Mapping[str, CompanionDesign],
    fit_mask: BoolArray | None = None,
    groups: IntArray | None = None,
    clip: tuple[float, float] | None = None,
    classes: Sequence[float] | None = None,
    n_jobs: int = 1,
    remedy: str = _CROSS_FIT_REMEDY,
    constant_folds: list[int] | None = None,
    models: list[Any] | None = None,
    mechanisms: list[MechanismFit] | None = None,
    only: Sequence[int] | None = None,
    companion_reduce: CompanionReduce | None = None,
    stack_predictions: bool = False,
    mean_one_weights: bool = False,
    node_designs: Sequence[str] = (),
    node_out: list[tuple[IntArray, FloatArray]] | None = None,
    units: IntArray | None = None,
) -> tuple[dict[str, FloatArray], dict[str, np.ndarray], list[SuperLearnerDiagnostics]]:
    """:func:`cross_fit_predictions`, and each fold's model evaluated at further rows.

    The one fold loop, so that a companion prediction comes from the **same fitted model
    object** the production prediction came from rather than from a refit of the same
    learner on the same rows.  Two of those would agree for a deterministic learner and
    would not for a seeded one, which is exactly the kind of "usually equal" this variant
    has been caught by before.

    ``predict_designs`` is scattered by fold into ``(n,)`` arrays, as it always was:
    row ``i``'s value comes from the model that held fold ``i`` out.  ``companion_designs``
    cannot be, because a companion row belongs to no fold -- so it comes back stacked,
    ``(K, m)`` or ``(K, m, C)``, entry ``k`` being fold ``k``'s model evaluated at every
    companion row.  Which of those slabs to read, or how to average them, is the caller's
    convention and is stated where the caller states it.  The convention this package's own
    readers use is the **fold-weighted average**: slab ``k`` is weighted by the number of rows
    fold ``k`` held out, so the weights are the held-out counts and sum to ``n``.  Equal
    weights are the same thing only when the split is balanced, which it is not in general.

    A companion design may be one matrix, used for every fold, one matrix **per fold** (a
    list or tuple), or a row source every fold predicts a block of rows at a time -- see
    :data:`CompanionDesign`.

    ``only``, when given, names the folds to fit (see :func:`cross_fit_predictions`).  The
    rows of the other folds come back ``NaN``, and the companion stack holds the fitted
    folds only, in fold order.

    ``mechanisms``, when given, receives one :class:`MechanismFit` per fold, in fold order.
    :func:`describe_mechanism` runs inside the fold worker, where the fitted model exists,
    so the record survives a process pool.  The predictions do not change.

    ``companion_reduce``, when given, is applied to each fold's companion predictions inside
    the fold worker (:data:`CompanionReduce`), and the stack holds what it returns.  A
    reduction that keeps less than the predictions keeps the worker from handing ``K`` full
    float slabs back to the parent.

    ``mean_one_weights=True`` rescales the weights of each fit's training rows to mean one.
    A penalised learner's loss is not invariant to the weight scale, so weights that are
    not observation weights (the tilt weights of a declaration read in the sample) keep the
    regularisation the observation weights get.

    ``node_designs`` names designs of ``predict_designs`` (with ``stack_predictions``) whose
    predictions each fold keeps as the columns of one ``(n_f, len(node_designs))`` matrix of
    its held-out rows, in that order, instead of scattering them into ``(n,)`` arrays.  The
    prediction calls are unchanged.  ``node_out`` receives one ``(test, matrix)`` per fold, in
    fold order, and the returned predictions leave those names out.

    ``units``, the data unit of each row, reaches only a learner whose ``fit`` names it
    (:func:`fit_on_rows`); a dose mechanism passes it so a share refit thins whole units.

    Returns ``(predictions, companion, diagnostics)``.  With no companion designs the first
    and last are what :func:`cross_fit_predictions` returns and the middle is empty; that
    path is the production one and is bit for bit what it was.
    """
    n = design.shape[0]
    mask = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    if not mask.any():
        raise ValueError("no rows are eligible for fitting this nuisance model")
    # An outcome regression only. A treatment mechanism passes ``classes`` and is refused here;
    # the binary recording and missingness mechanisms pass none, so their callers must not
    # pass ``constant_folds``: a mechanism fold with one value is a positivity failure.
    if constant_folds is not None and (classes is not None or task != "classification"):
        raise ValueError("constant_folds applies to a binary target with no classes only")
    if models is not None and not folds.is_single:
        raise ValueError("models= keeps the in-sample fit; pass the single fold")
    node_column = {name: k for k, name in enumerate(node_designs)}
    if node_column and (not stack_predictions or node_out is None):
        raise ValueError("node_designs needs stack_predictions and node_out")

    def one_value(rows: IntArray) -> float | None:
        """The single target value of ``rows`` with positive weight, or ``None``.

        A censoring fold whose rows are all censored gets the value 0 here.  No result
        reaches that case: such a fold has no follower at the node, so the outcome
        regression's follower check refuses the fit first.
        """
        if constant_folds is None:
            return None
        informative = rows[np.asarray(weights, dtype=float)[rows] > 0.0]
        values = np.unique(np.asarray(target, dtype=float)[informative])
        return float(values[0]) if values.size == 1 else None

    def fit(rows: IntArray) -> Learner:
        value = one_value(rows)
        if value is not None:
            constant = ConstantFit(value)
            file_fit(constant)
            return constant
        row_weights = weights
        if mean_one_weights:
            row_weights = np.array(weights, dtype=float, copy=True)
            row_weights[rows] = row_weights[rows] / float(np.mean(row_weights[rows]))
        # A screened treatment learner selects its covariates on these training rows.
        model = learner_for_rows(learner, rows, design.shape[1])
        return fit_on_rows(model, design, target, row_weights, rows, task, groups, units)

    def predict(model: Learner, matrix: FloatArray) -> FloatArray:
        if isinstance(model, ConstantFit):
            return _clip(np.full(matrix.shape[0], model.value, dtype=float), clip)
        if classes is None:
            return _clip(predict_mean(model, matrix, task), clip)
        return _clip(predict_probabilities(model, matrix, classes), clip)

    def predict_design(model: Learner, matrix: Design, rows: IntArray | None) -> FloatArray:
        block = getattr(matrix, "predict_block", None)
        size = matrix.shape[0] if rows is None else rows.size
        if isinstance(matrix, np.ndarray) or block is None or size <= block:
            return predict(model, _design_rows(matrix, rows))
        source = cast("BlockedRowSource", matrix)
        # A row source that asks for it (a pooled stack) is predicted in blocks of rows, so
        # its whole matrix is never built; each block is laid out as the whole would be.
        # Each block is written into one output, so the predictions are never held twice.
        # Row by row this is the whole-matrix prediction when the learner's numerical library
        # runs one thread; a library that splits rows among its threads by the matrix's row
        # count can differ in the last digit, the class ``cleverly.learners._threads`` states.
        out: FloatArray | None = None
        for start in range(0, size, block):
            stop = min(start + block, size)
            part = source.block(start, stop) if rows is None else source.rows(rows[start:stop])
            predicted = predict(model, part)
            del part
            if out is None:
                out = np.empty((size, *predicted.shape[1:]), dtype=predicted.dtype)
            out[start:stop] = predicted
            del predicted
        assert out is not None
        return out

    def predict_all(model: Learner, rows: IntArray | None) -> dict[str, FloatArray]:
        # In sample, a design whose rows are not node columns (a continuous MSM's) is
        # predicted whole, as each was before X142 9z: the data's covariates are F-ordered,
        # and a numerical library rounds an F-ordered matrix differently from a C-ordered
        # chunk in the last digit.
        if not stack_predictions or (rows is None and not node_column):
            return {
                name: predict_design(model, matrix, rows)
                for name, matrix in predict_designs.items()
            }
        # Many designs of one shape (quadrature doses): one call per chunk of rows rather than
        # one per design, since a learner's per-call cost then dominates.  Each row's
        # prediction is the same either way.
        return _stacked_predictions(predict, model, predict_designs, rows, n, node_column)

    def companion_at(model: Learner, fold: int) -> dict[str, np.ndarray]:
        values = {
            name: _companion_predictions(predict, model, matrix, fold)
            for name, matrix in companion_designs.items()
        }
        return values if companion_reduce is None else companion_reduce(fold, values)

    if folds.is_single:
        rows = np.flatnonzero(mask)
        with held_out(0, folds):
            model = fit(rows)
        if constant_folds is not None and isinstance(model, ConstantFit):
            constant_folds.append(0)
        if models is not None:
            models.append(model)
        if mechanisms is not None:
            mechanisms.append(describe_mechanism(model))
        predictions = predict_all(model, None)
        if node_out is not None and _NODE_MATRIX in predictions:
            node_out.append((np.arange(n), predictions.pop(_NODE_MATRIX)))
        companion = {name: values[None, ...] for name, values in companion_at(model, 0).items()}
        diagnostics = getattr(model, "diagnostics_", None)
        return predictions, companion, [diagnostics] if diagnostics is not None else []

    selected = None if only is None else {int(fold) for fold in only}
    jobs = [
        (fold, train, test)
        for fold, (train, test) in enumerate(folds)
        if selected is None or fold in selected
    ]
    trains = {fold: train for fold, train, _ in jobs}
    describe = mechanisms is not None

    def run_fold(
        fold: int, train: IntArray, test: IntArray
    ) -> tuple[
        int, IntArray, dict[str, FloatArray], dict[str, np.ndarray], Any, MechanismFit | None
    ]:
        rows = train[mask[train]]
        if rows.size == 0:
            raise ValueError(
                f"a cross-fitting fold has no trainable rows for a nuisance model. {remedy}"
            )
        with held_out(fold, folds):
            model = fit(rows)
        predictions = predict_all(model, test)
        return (
            fold,
            test,
            predictions,
            companion_at(model, fold),
            getattr(model, "diagnostics_", None),
            describe_mechanism(model) if describe else None,
        )

    results = map_parallel(run_fold, jobs, n_jobs=n_jobs)
    shape: tuple[int, ...] = (n,) if classes is None else (n, len(tuple(classes)))
    out = {
        name: np.empty(shape, dtype=float) if selected is None else np.full(shape, np.nan)
        for name in predict_designs
        if name not in node_column
    }
    slabs: dict[str, list[np.ndarray]] = {}
    order: list[int] = []
    diagnostics_list: list[SuperLearnerDiagnostics] = []
    records: dict[int, MechanismFit | None] = {}
    for fold, test, predictions, companion_values, diagnostics, record in results:
        records[fold] = record
        # Read from the rows, by the test ``fit`` applies, rather than from the workers'
        # models, which a process pool does not hand back.
        if constant_folds is not None and one_value(trains[fold][mask[trains[fold]]]) is not None:
            constant_folds.append(fold + 1)
        matrix = predictions.pop(_NODE_MATRIX, None)
        if matrix is not None:
            assert node_out is not None
            node_out.append((test, matrix))
        for name, values in predictions.items():
            out[name][test] = values
        order.append(fold)
        for name, values in companion_values.items():
            slabs.setdefault(name, []).append(values)
        if diagnostics is not None:
            diagnostics_list.append(diagnostics)
    # Stacked in **fold** order rather than in completion order: `map_parallel` preserves
    # the job order today, and a slab indexed by position would silently answer for the
    # wrong fold if it ever stopped doing so.
    rank = np.argsort(np.asarray(order))
    companion = {
        name: np.stack([values[index] for index in rank]) for name, values in slabs.items()
    }
    if mechanisms is not None:
        for fold in sorted(records):
            record = records[fold]
            assert record is not None
            mechanisms.append(record)
    return out, companion, diagnostics_list


@dataclass(frozen=True)
class ConstantFit:
    """A fold's fit of a binary target that took one value on the fold's training rows.

    The maximum-likelihood probability of that value is one, so the fold predicts
    ``value`` everywhere and fits no learner.  A standard classifier refuses such a target,
    and a regularised one returns a value short of it.
    """

    value: float

    def predict(self, X: Any) -> FloatArray:
        """Predict ``value`` at every row.

        Parameters
        ----------
        X : array-like
            ``(m, p)`` rows.

        Returns
        -------
        ndarray
            ``(m,)``.
        """
        return np.full(np.asarray(X).shape[0], self.value, dtype=float)

    def predict_proba(self, X: Any) -> FloatArray:
        """The probabilities of classes ``0`` and ``1``.

        Parameters
        ----------
        X : array-like
            ``(m, p)`` rows.

        Returns
        -------
        ndarray
            ``(m, 2)``, columns ``1 - value`` and ``value``.
        """
        value = self.predict(X)
        return np.column_stack([1.0 - value, value])


@dataclass(frozen=True)
class ConstantClassFit:
    """A fit of a categorical target that took one class on its training rows.

    The maximum-likelihood probabilities put mass one on that class, so the fit predicts
    ``probabilities`` everywhere and fits no learner: the categorical counterpart of
    :class:`ConstantFit`.
    """

    probabilities: tuple[float, ...]

    def predict(self, X: Any) -> IntArray:
        """Predict the one class at every row.

        Parameters
        ----------
        X : array-like
            ``(m, p)`` rows.

        Returns
        -------
        ndarray
            ``(m,)`` class codes.
        """
        code = int(np.argmax(self.probabilities))
        return np.full(np.asarray(X).shape[0], code, dtype=np.int64)

    def predict_proba(self, X: Any) -> FloatArray:
        """The probability of each class, in class-code order.

        Parameters
        ----------
        X : array-like
            ``(m, p)`` rows.

        Returns
        -------
        ndarray
            ``(m, K)``, every row ``probabilities``.
        """
        rows = np.asarray(X).shape[0]
        return np.tile(np.asarray(self.probabilities, dtype=float), (rows, 1))


#: The cells (rows x columns) of one chunk of a companion row source: about 64 MB of floats.
_COMPANION_CHUNK_CELLS = 8_000_000


def _companion_predictions(
    predict: Callable[[Any, FloatArray], np.ndarray],
    model: Any,
    design: CompanionDesign,
    fold: int,
) -> np.ndarray:
    """``model``'s predictions at a companion design: the design itself, this fold's entry,
    or a row source built and predicted one chunk of rows at a time.

    Each row's prediction is the same either way, up to the last bits a BLAS kernel can move
    with the block's size; the chunks only bound how much of the design exists at once
    (X161-F1).
    """
    if isinstance(design, np.ndarray):
        return predict(model, design)
    if isinstance(design, (list, tuple)):
        return predict(model, np.asarray(design[fold], dtype=float))
    source: RowSource = design  # type: ignore[assignment]
    n, width = source.shape
    step = max(1, _COMPANION_CHUNK_CELLS // max(width, 1))
    if step >= n:
        return predict(model, source.rows(None))
    # A contiguous block where the source builds one from views (``RowDesign.block``), which
    # costs about what the whole design does; otherwise the gathered rows.
    block = getattr(source, "block", None)
    return np.concatenate(
        [
            predict(
                model,
                block(start, min(start + step, n))
                if block is not None
                else source.rows(np.arange(start, min(start + step, n))),
            )
            for start in range(0, n, step)
        ]
    )


def _stacked_predictions(
    predict: Callable[[Learner, FloatArray], FloatArray],
    model: Learner,
    designs: Mapping[str, Design],
    rows: IntArray | None,
    n: int,
    node_column: Mapping[str, int],
) -> dict[str, FloatArray]:
    """Every design of one width predicted at ``rows``, in calls of at most ``_STACKED_BYTES``.

    Designs that are not a :class:`~cleverly.data.causal_data.RowDesign` (a matrix, a pooled
    stack) come first, design by design: their rows are laid end to end and cut into chunks of
    at most ``_STACKED_BYTES`` and ``_STACKED_ROWS`` rows, a design larger than a chunk split
    across calls (:func:`_stacked_by_design`).

    The ``RowDesign`` s follow by row block (X142 9z part E). Designs that share one layout (one
    covariate array, one treatment width, a level column or none) differ only in their treatment
    block and level column, so a chunk holds ``m`` slots of one block of ``B`` rows, one design
    per slot: a slot's covariates are copied from the block's gather once
    (:meth:`~cleverly.data.causal_data.RowDesign.fill_rows`), and every later design in that
    slot writes only its edges (:meth:`~cleverly.data.causal_data.RowDesign.fill_edges`). The
    rows are cut into ``ceil(t size / chunk)`` blocks, ``t`` the smaller of 8 and the designs,
    so the slots fill at least 7/8 of a chunk when ``t`` is 8. The chunk reaches ``predict``
    read-only, with :func:`~cleverly.learners._fitting.readonly_input` set so the library does
    not copy it for the learner (:func:`~cleverly.learners._fitting.owned`): a learner that
    writes to it raises, and is called once more on a writable, refilled chunk, after which the
    call fills every slot whole, as it would a learner that may write. Each call also compares
    every 64th row of the slots' covariates with the gather, byte for byte, which catches a
    learner that writes through a pointer and ignores the flag; it is refilled and called again
    the same way.

    Every row holds the bytes :func:`_design_rows` gives it.  A row's prediction can still
    differ in the last digit from one made in another call: OpenBLAS rounds the same bytes
    differently at different memory addresses (X142 9z part A), as a library that splits
    rows among threads does (``cleverly.learners._threads``).  Designs named in
    ``node_column`` are returned as the columns of one ``(len(rows), len(node_column))``
    matrix under ``_NODE_MATRIX``.
    """
    names = list(designs)
    size = n if rows is None else int(rows.size)
    if size == 0:
        raise ValueError("a stacked prediction needs at least one row")
    width = int(designs[names[0]].shape[1])
    dtype = np.result_type(
        *(
            d.dtype if isinstance(d, (np.ndarray, RowDesign)) else np.dtype(float)
            for d in designs.values()
        )
    )
    chunk_rows = max(1, min(_STACKED_ROWS, _STACKED_BYTES // max(1, width * dtype.itemsize)))
    # One gather per covariate source: the node designs of a fold share the data's covariates.
    bases: dict[int, FloatArray] = {}
    for design in designs.values():
        if isinstance(design, RowDesign) and id(design.covariates) not in bases:
            covariates = design.covariates
            bases[id(covariates)] = covariates if rows is None else _gathered(covariates, rows)
    out: dict[str, FloatArray] = {}
    matrix = np.empty((size, len(node_column)), dtype=float) if node_column else None

    def store(name: str, start: int, stop: int, part: FloatArray) -> None:
        column = node_column.get(name)
        if column is not None:
            assert matrix is not None
            matrix[start:stop, column] = part
            return
        if name not in out:
            out[name] = np.empty((size, *part.shape[1:]), dtype=part.dtype)
        out[name][start:stop] = part

    # One buffer for every chunk: a fresh one per call would fault its pages in each time.
    buffer = np.empty((min(chunk_rows, size * len(names)), width), dtype=dtype)
    others = [name for name in names if not isinstance(designs[name], RowDesign)]
    if others:
        _stacked_by_design(predict, model, designs, others, rows, size, buffer, bases, store)
    groups: dict[tuple[int, int, bool], list[str]] = {}
    for name in names:
        design = designs[name]
        if isinstance(design, RowDesign):
            key = (id(design.covariates), design.treatment.shape[1], design.level is None)
            groups.setdefault(key, []).append(name)
    for (source, _, _), members in groups.items():
        _stacked_by_block(
            predict,
            model,
            [cast(RowDesign, designs[name]) for name in members],
            members,
            rows,
            size,
            buffer,
            bases[source],
            store,
        )
    if matrix is not None:
        out[_NODE_MATRIX] = matrix
    return out


def _stacked_by_design(
    predict: Callable[[Learner, FloatArray], FloatArray],
    model: Learner,
    designs: Mapping[str, Design],
    names: Sequence[str],
    rows: IntArray | None,
    size: int,
    buffer: FloatArray,
    bases: Mapping[int, FloatArray],
    store: Callable[[str, int, int, FloatArray], None],
) -> None:
    """``names`` laid end to end, cut into chunks of ``buffer``'s rows, each filled whole."""
    chunk_rows = buffer.shape[0]
    full: dict[str, FloatArray] = {}
    pieces: list[tuple[str, int, int]] = []
    filled = 0

    def flush() -> None:
        nonlocal filled
        if not pieces:
            return
        stacked = buffer[:filled]
        at = 0
        for name, start, stop in pieces:
            design = designs[name]
            target = stacked[at : at + stop - start]
            if isinstance(design, RowDesign):
                index: IntArray | slice = slice(start, stop) if rows is None else rows[start:stop]
                design.fill_rows(target, bases[id(design.covariates)][start:stop], index)
            else:
                if name not in full:
                    full[name] = _design_rows(design, rows)
                target[:] = full[name][start:stop]
            at += stop - start
        values = predict(model, stacked)
        at = 0
        for name, start, stop in pieces:
            store(name, start, stop, values[at : at + stop - start])
            at += stop - start
            if stop == size:
                full.pop(name, None)
        pieces.clear()
        filled = 0

    for name in names:
        start = 0
        while start < size:
            stop = min(size, start + chunk_rows - filled)
            pieces.append((name, start, stop))
            filled += stop - start
            start = stop
            if filled == chunk_rows:
                flush()
    flush()


#: Every this many rows of a slot, the covariates are compared with the gather after a call.
_SLOT_CHECK_STEP = 64


def _stacked_by_block(
    predict: Callable[[Learner, FloatArray], FloatArray],
    model: Learner,
    designs: Sequence[RowDesign],
    names: Sequence[str],
    rows: IntArray | None,
    size: int,
    buffer: FloatArray,
    base: FloatArray,
    store: Callable[[str, int, int, FloatArray], None],
) -> None:
    """One layout's ``RowDesign`` s, by row block: covariates once per slot, then edges."""
    chunk_rows = buffer.shape[0]
    # Blocks small enough for ``target`` slots a chunk, so a chunk is at least 7/8 full when
    # there are that many designs, and as full as today's when there are fewer.
    target = min(len(designs), 8)
    blocks = max(1, -(-target * size // chunk_rows))
    height = -(-size // blocks)
    slots = max(1, min(len(designs), chunk_rows // height))
    k = designs[0].treatment.shape[1]
    p = designs[0].covariates.shape[1]
    opaque = np.dtype(f"V{buffer.dtype.itemsize}")
    reuse = True
    for start in range(0, size, height):
        stop = min(size, start + height)
        h = stop - start
        index: IntArray | slice = slice(start, stop) if rows is None else rows[start:stop]
        block = base[start:stop]
        # Slots ``[0, ready)`` hold this block's covariates.
        ready = 0
        for first in range(0, len(designs), slots):
            batch = designs[first : first + slots]
            chunk = buffer[: len(batch) * h]
            _fill_slots(chunk, batch, h, block, index, 0 if not reuse else ready)
            ready = len(batch) if reuse else 0
            if reuse:
                view = chunk.view()
                view.flags.writeable = False
                first_error: Exception | None = None
                try:
                    with readonly_input():
                        values = predict(model, view)
                except MemoryError:
                    raise
                except Exception as error:
                    first_error = error
                    reuse = False
                if reuse and not _slots_intact(chunk, block, len(batch), h, k, p, opaque):
                    reuse = False
                if not reuse:
                    # The learner may write to its input: refill and call it as the stacked
                    # path always did, on a writable chunk, from here to the end.
                    ready = 0
                    _fill_slots(chunk, batch, h, block, index, 0)
                    try:
                        values = predict(model, chunk)
                    except Exception as error:
                        if first_error is None:
                            raise
                        raise error from first_error
            else:
                values = predict(model, chunk)
            for s, name in enumerate(names[first : first + slots]):
                store(name, start, stop, values[s * h : (s + 1) * h])


def _fill_slots(
    chunk: FloatArray,
    batch: Sequence[RowDesign],
    h: int,
    block: FloatArray,
    index: IntArray | slice,
    ready: int,
) -> None:
    """Write ``batch`` into ``chunk``'s slots of ``h`` rows: whole from slot ``ready`` on.

    Slots below ``ready`` still hold the block's covariates, so they get their edges only.
    """
    for s, design in enumerate(batch):
        target = chunk[s * h : (s + 1) * h]
        if s >= ready:
            design.fill_rows(target, block, index)
        else:
            design.fill_edges(target, index)


def _slots_intact(
    chunk: FloatArray,
    block: FloatArray,
    count: int,
    h: int,
    k: int,
    p: int,
    opaque: np.dtype[Any],
) -> bool:
    """Whether every ``_SLOT_CHECK_STEP``-th row of each slot still holds the block's bytes."""
    sample = np.arange(0, h, _SLOT_CHECK_STEP)
    expected = np.ascontiguousarray(block[sample], dtype=chunk.dtype).view(opaque)
    for s in range(count):
        held = np.ascontiguousarray(chunk[s * h + sample, k : k + p]).view(opaque)
        if not np.array_equal(held, expected):
            return False
    return True


def _gathered(covariates: FloatArray, rows: IntArray) -> FloatArray:
    """``covariates[rows]``, C-ordered, gathered in row chunks as ``RowDesign`` gathers."""
    p = covariates.shape[1]
    out = np.empty((rows.size, p), dtype=covariates.dtype)
    step = max(1, _GATHER_BYTES // max(1, p * covariates.itemsize))
    for start in range(0, rows.size, step):
        chunk = rows[start : start + step]
        out[start : start + chunk.size] = covariates[chunk]
    return out


def _design_rows(design: Design, rows: IntArray | None) -> FloatArray:
    """``design[rows]`` of a matrix or of any :class:`RowSource`.

    A row source (a :class:`~cleverly.data.causal_data.RowDesign`, or the pooled stack
    :class:`~cleverly.longitudinal.pooled_hazards.StackedRows`) builds only those rows, which
    is the point of it: the counterfactual designs and the pooled stacks of a fit are never
    all held at full size.  ``None`` means every row.
    """
    if not isinstance(design, np.ndarray):
        return design.rows(rows)
    return design if rows is None else design[rows]


def tilt_missingness(nuisance: NuisanceEstimates, lower: float) -> FloatArray | None:
    """The outcome observation model the missingness tilt reads, truncated away from zero.

    The tilt models departures from missingness at random on the full covariates, so it
    reads :attr:`NuisanceEstimates.tilt_missingness` where a fit stores one, and the
    targeted :attr:`NuisanceEstimates.missingness` everywhere else.

    Parameters
    ----------
    nuisance : NuisanceEstimates
        The fitted nuisances of one draw.
    lower : float
        The floor, the fit's ``nuisance_bound``.

    Returns
    -------
    ndarray or None
        ``(n, K)``, or ``None`` on a fit with no missing outcome.
    """
    if nuisance.tilt_missingness is not None:
        return bound(np.asarray(nuisance.tilt_missingness, dtype=float), lower, 1.0)
    return nuisance.bounded_missingness(lower)


def fit_on_rows(
    learner: Learner,
    design: Design,
    target: FloatArray,
    weights: FloatArray,
    rows: IntArray,
    task: Task,
    groups: IntArray | None,
    units: IntArray | None = None,
) -> Learner:
    """Fit a learner on ``rows``, passing cluster codes on to its inner folds.

    ``rows`` is a subset of one outer training fold, so a learner that cross-validates
    internally -- a :class:`~cleverly.learners.SuperLearner` scoring its candidates --
    only ever splits rows this fold was already allowed to train on.  What it needs told
    is the *cluster* structure, since an inner fold that splits a cluster scores a
    candidate on rows correlated with its own training set.

    :func:`~cleverly.learners._fitting.fit_learner` does the routing, which matters
    because ``screen_treatment=True`` wraps the learner in a pipeline: this used to test
    ``isinstance(learner, SuperLearner)`` and so dropped the cluster codes for exactly
    the configuration that asked for both.  The codes are subset to ``rows`` first, to
    stay aligned with the design handed alongside them.  ``units``, the data unit of each
    row, is subset the same way and reaches only a learner whose ``fit`` names it (the
    training-share wrapper of the learner checks).
    """
    return fit_learner(
        learner,
        _design_rows(design, rows),
        as_target(target[rows], task),
        weights[rows],
        groups=None if groups is None else np.asarray(groups)[rows],
        units=None if units is None else np.asarray(units)[rows],
        warn_unweighted=False,
    )


def _clip(values: FloatArray, clip: tuple[float, float] | None) -> FloatArray:
    if clip is None:
        return np.asarray(values, dtype=float)
    return np.clip(np.asarray(values, dtype=float), clip[0], clip[1])


def outcome_screen(data: CausalData, min_retain: int | None) -> OutcomeScreen:
    """The outcome screen of ``screen_treatment=True`` on ``data``.

    It reads the treatment-model covariates, the treatment (its components on a vector),
    the outcome, and the rows whose outcome is observed and treatment recorded.  The floor
    ``min_retain=None`` resolves on the whole sample, as R's ``tmle`` resolves it.
    """
    covariates = np.asarray(data.mechanism_covariates, dtype=float)
    if data.treatment_kind == "vector":
        assert data.treatment_components is not None
        treatment = np.asarray(data.treatment_components, dtype=float)
        discrete: tuple[bool, ...] = tuple(bool(levels) for levels in data.component_levels)
    else:
        treatment = np.asarray(data.treatment, dtype=float).reshape(-1, 1)
        discrete = (not data.is_continuous_treatment,)
    eligible = np.asarray(data.observed, dtype=bool).copy()
    if data.has_missing_treatment:
        eligible &= np.asarray(data.treatment_recorded, dtype=bool)
    eligible &= np.isfinite(np.asarray(data.outcome, dtype=float))
    eligible &= np.isfinite(treatment).all(axis=1)
    p = covariates.shape[1]
    if min_retain is None:
        counts = None
        if discrete == (True,):
            codes = treatment[eligible, 0]
            counts = np.unique(codes, return_counts=True)[1].tolist()
        floor = default_min_retain(p, int(eligible.sum()), counts)
    else:
        floor = max(1, min(int(min_retain), max(p, 1)))
    outcome = np.where(eligible, np.asarray(data.outcome, dtype=float), 0.0)
    return OutcomeScreen(
        covariates,
        np.where(np.isfinite(treatment), treatment, 0.0),
        discrete,
        outcome,
        eligible,
        np.asarray(data.weights, dtype=float),
        data.cluster,
        floor,
    )


def screened_learner(
    learner: Learner, data: CausalData, screen_treatment: bool, min_retain: int | None
) -> Learner:
    """``learner``, screened by :func:`outcome_screen` when ``screen_treatment``.

    Each fit loop selects the covariates of its own training set
    (:func:`~cleverly.learners.screeners.learner_for_rows`): screening inside the fold
    keeps the held-out rows out of the model-selection step.
    """
    if not screen_treatment or not data.mechanism_covariate_names:
        return learner
    return cast("Learner", ScreenedLearner(learner, outcome_screen(data, min_retain)))


@dataclass(frozen=True)
class ArmQuery:
    """Which treatment arm's outcome model predicts a set of rows, and at what intermediate level.

    Parameters
    ----------
    arm : float or ndarray
        One arm code for every row, or one arm code per row.  The observed prediction passes
        each row's own arm.  An arm-coded modified treatment policy passes the arm each row is
        moved to.
    intermediate : float or None
        The level the intermediate variable is set to, or ``None`` to predict at the design
        the models were trained on, which holds the observed intermediate when the data
        carries one.
    """

    arm: float | FloatArray
    intermediate: float | None = None


def _refuse_by_arm_dose(data: CausalData) -> None:
    """Refuse a per-arm outcome regression on a continuous dose (R-f1).

    Parameters
    ----------
    data : CausalData
        The prepared data.

    Raises
    ------
    CapabilityError
        When the treatment is a continuous dose or a vector with a continuous component.  A
        dose MSM and a shift policy on a dose both sit on a continuous treatment, so this one
        test covers them.
    """
    if data.treatment_kind in ("continuous", "vector"):
        raise CapabilityError(
            "outcome_by_arm=True fits one outcome regression per treatment arm, so it needs "
            "an arm-coded treatment. A continuous dose has no arms.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Use outcome_by_arm=False, which fits one regression on the dose.",
        )


def _no_arm_rows(data: CausalData, arm: float, where: str) -> DataError:
    """The error of an arm whose outcome regression has no row to train on (R-f2).

    Parameters
    ----------
    data : CausalData
        The prepared data.
    arm : float
        The arm code with no training row.
    where : str
        Where the rows are missing, such as ``"training fold 3"``.

    Returns
    -------
    DataError
        The error to raise.
    """
    return DataError(
        f"outcome_by_arm=True found no row with {data.treatment_name} = "
        f"{data.arm_label(arm)!r} and an observed outcome in {where}, so that arm's outcome "
        "regression has nothing to fit. Use fewer folds, or outcome_by_arm=False"
    )


def _arm_codes_by_row(data: CausalData, treatment: FloatArray) -> FloatArray:
    """The arm code of each row, with the first arm written into an unrecorded treatment.

    The same fill as :meth:`~cleverly.data.CausalData.treatment_design`'s ``missing_as=``.
    Every consumer of the prediction at such a row multiplies it by a residual that is zero
    there.

    Parameters
    ----------
    data : CausalData
        The data whose arms the codes name.
    treatment : ndarray
        The treatment codes, ``NaN`` where the treatment is not recorded.

    Returns
    -------
    ndarray
        One arm code per row.
    """
    codes = np.asarray(treatment, dtype=float)
    return np.where(np.isfinite(codes), codes, float(data.arm_codes[0]))


def _fit_arm_models(
    learner: Learner,
    data: CausalData,
    design: FloatArray,
    target: FloatArray,
    rows: IntArray,
    *,
    task: Task,
    where: str,
) -> dict[float, Learner]:
    """One outcome learner per arm, each fitted on the arm's own rows of ``rows``.

    Parameters
    ----------
    learner : Learner
        The outcome learner, cloned by the fit for each arm.
    data : CausalData
        The prepared data, which supplies the treatment codes, weights and clusters.
    design : ndarray
        The design without the treatment column.
    target : ndarray
        The scaled outcome.
    rows : ndarray
        The training rows with an observed outcome and a recorded treatment.
    task : {"regression", "classification"}
        The outcome task.
    where : str
        Where ``rows`` come from, for the error of an arm with no row.

    Returns
    -------
    dict
        The fitted model of each arm, keyed by arm code.
    """
    treatment = np.asarray(data.treatment, dtype=float)
    models: dict[float, Learner] = {}
    for arm in data.arm_codes:
        arm_rows = rows[treatment[rows] == arm]
        if arm_rows.size == 0:
            raise _no_arm_rows(data, arm, where)
        models[arm] = fit_on_rows(
            learner,
            design,
            target,
            data.weights,
            arm_rows,
            task,
            data.cluster,
            design_row_units(data),
        )
    return models


def _predict_by_arm(
    models: Mapping[float, Learner],
    matrix: FloatArray,
    arm: float | FloatArray,
    *,
    task: Task,
    clip: tuple[float, float] | None,
) -> FloatArray:
    """Predict each row of ``matrix`` from the model of its own arm.

    Parameters
    ----------
    models : mapping
        The fitted model of each arm.
    matrix : ndarray
        The design without the treatment column.
    arm : float or ndarray
        One arm code for every row, or one arm code per row.
    task : {"regression", "classification"}
        The outcome task.
    clip : tuple of float or None
        The bounds the prediction is clipped to.

    Returns
    -------
    ndarray
        One prediction per row.
    """
    requested = np.asarray(arm, dtype=float).reshape(-1)
    if requested.size == 1:
        return _clip(predict_mean(models[float(requested[0])], matrix, task), clip)
    out = np.empty(matrix.shape[0], dtype=float)
    for code in np.unique(requested):
        selected = requested == code
        out[selected] = _clip(predict_mean(models[float(code)], matrix[selected], task), clip)
    return out


def _gather_by_arm(
    data: CausalData, arm: float | FloatArray, table: Mapping[float, FloatArray]
) -> FloatArray:
    """Read each row's value from the table of its own arm.

    Parameters
    ----------
    data : CausalData
        The data whose arm codes are validated.
    arm : float or ndarray
        One arm code for every row, or one arm code per row.
    table : mapping
        A prediction per arm, ``(m,)`` or ``(K, m)`` with the rows on the last axis.

    Returns
    -------
    ndarray
        The predictions, with row ``i`` read from the table of the arm requested for it.
    """
    requested = np.asarray(arm, dtype=float).reshape(-1)
    if requested.size == 1:
        code = float(requested[0])
        data.arm_label(code)
        return np.array(table[code], dtype=float)
    out = np.empty_like(next(iter(table.values())), dtype=float)
    for code in np.unique(requested):
        data.arm_label(float(code))
        selected = requested == code
        out[..., selected] = table[float(code)][..., selected]
    return out


def _check_arm_training(
    data: CausalData,
    folds: Folds,
    rows: BoolArray,
    arm: float,
    left_out: int | None,
    only: Sequence[int] | None = None,
) -> None:
    """Refuse a fit whose arm has no training row in some fold (R-f2).

    Parameters
    ----------
    data : CausalData
        The prepared data.
    folds : Folds
        The outer folds.
    rows : ndarray
        The rows eligible for this arm's model.
    arm : float
        The arm code.
    left_out : int or None
        The outer fold a leave-two-out fit also leaves out, or ``None``.
    only : sequence of int or None
        The folds the fit trains, or ``None`` for every fold.

    Raises
    ------
    DataError
        When a training fold holds no eligible row of the arm.
    """
    if folds.is_single:
        if not rows.any():
            raise _no_arm_rows(data, arm, "the training sample")
        return
    for fold, (train, _) in enumerate(folds):
        if only is not None and fold not in only:
            continue
        if not rows[train].any():
            where = f"training fold {fold + 1}"
            if left_out is not None:
                where += f" with fold {left_out + 1} left out"
            raise _no_arm_rows(data, arm, where)


def _fit_outcome_by_arm(
    learner: Learner,
    data: CausalData,
    target: FloatArray,
    folds: Folds,
    *,
    task: Task,
    queries: Mapping[str, ArmQuery],
    fit_mask: BoolArray,
    companion: CausalData | None = None,
    companion_queries: Mapping[str, ArmQuery] | None = None,
    clip: tuple[float, float] | None = (0.0, 1.0),
    n_jobs: int = 1,
    remedy: str = _CROSS_FIT_REMEDY,
    left_out: int | None = None,
    only: Sequence[int] | None = None,
    companion_rows: IntArray | None = None,
    fold_plug_in_rules: bool = False,
    fold_effect_spread: bool = False,
    constant_folds: list[int] | None = None,
) -> tuple[dict[str, FloatArray], dict[str, np.ndarray], list[SuperLearnerDiagnostics]]:
    """Out-of-fold outcome regressions with one learner per treatment arm.

    Each fold fits one learner per arm on the rows ``fit_mask & (A == a)`` of its training
    set.  The design holds the covariates, and the intermediate variable when the data
    carries one, and holds no treatment column.  Row ``i``'s prediction in a query comes from
    the model of the arm the query names for that row.  The fold loop is
    :func:`cross_fit_companion`, so a companion prediction comes from the model object that
    produced the production prediction.

    Parameters
    ----------
    learner : Learner
        The outcome learner.
    data : CausalData
        The prepared data, with an arm-coded treatment.
    target : ndarray
        The scaled outcome.
    folds : Folds
        The outer folds.
    task : {"regression", "classification"}
        The outcome task.
    queries : mapping
        The named predictions to return on the rows of ``data``.
    fit_mask : ndarray
        The rows eligible for training: an observed outcome, and a recorded treatment under a
        declared missing treatment.
    companion : CausalData or None
        An independent draw at which every fold's models are also evaluated.
    companion_queries : mapping or None
        The named predictions to return on the companion rows.
    clip : tuple of float or None
        The bounds the predictions are clipped to.
    n_jobs : int
        The number of workers.
    remedy : str
        The sentences a fold with no trainable rows closes its error with.
    left_out : int or None
        The outer fold a leave-two-out fit also leaves out, for the error message.
    only : sequence of int or None
        The folds to fit, as for :func:`cross_fit_predictions`.  ``None`` fits every fold.
    companion_rows : ndarray or None
        Rows of ``data`` itself at which every fitted fold's models are also evaluated, in
        place of an independent ``companion``.  ``companion_queries`` then name the arm of
        each of these rows.
    fold_plug_in_rules : bool
        Also return, under :data:`_RULE_ARM`, the ``(K, n)`` ``int8`` indices of
        :math:`\\arg\\max_a \\bar Q_k(a, W_i)` over every fold's per-arm models at every row
        of ``data``, a tie going to the lowest arm code.  The arms are fitted in code
        order, and each fold worker after the first compares its model with the running
        best of the same fold, keeping the earlier arm on a tie, so the last arm hands
        back no float slab.  It needs a treatment of at least two arms, no ``companion``,
        no ``companion_rows`` and every fold.  With an intermediate variable the rule is
        taken at every level ``z`` the queries name, from the models at :math:`(a, z)`, and
        returned under ``_rule_arm_key(z)`` (X11 (j)).
    constant_folds : list of int or None
        When given, an arm's model in a fold whose training rows of that arm hold one value
        of the binary target is that value (:class:`ConstantFit`), and the one-based fold is
        appended, once per arm that took the rule, as :func:`cross_fit_companion` does.

    Returns
    -------
    tuple
        The predictions by query name, the companion slabs by query name, ``(K, m)`` with
        entry ``k`` from fold ``k``'s models, and the Super Learner diagnostics of every
        arm and fold.
    """
    _refuse_by_arm_dose(data)
    companion_queries = {} if companion_queries is None else companion_queries
    treatment = np.asarray(data.treatment, dtype=float)
    mask = np.asarray(fit_mask, dtype=bool)
    arms = data.arm_codes
    covariates = data.covariates
    train_design = (
        covariates
        if not data.has_intermediate
        else np.hstack([covariates, np.asarray(data.intermediate, dtype=float).reshape(-1, 1)])
    )

    def design_at(level: float | None) -> FloatArray:
        if level is None:
            return train_design
        if not data.has_intermediate:
            raise DataError(
                f"an outcome prediction was requested at intermediate_value={level!r} but the "
                "data has no intermediate variable; the design would be one column wider than "
                "the outcome model's."
            )
        return np.hstack([covariates, np.full((data.n, 1), float(level))])

    levels = list(dict.fromkeys(query.intermediate for query in queries.values()))
    predict_designs = {f"z@{level}": design_at(level) for level in levels}
    companion_designs: dict[str, FloatArray] = {}
    if companion is not None and companion_rows is not None:
        raise ValueError("pass an independent companion or companion rows, not both")
    if companion is not None:
        companion_designs = {"x": companion.covariates}
    if companion_rows is not None:
        companion_designs = {"x": train_design[np.asarray(companion_rows)]}
    if fold_plug_in_rules and (
        companion_designs or only is not None or len(arms) < 2 or companion_queries
    ):
        raise ValueError(
            "fold_plug_in_rules=True reads every fold of an arm-coded treatment, with no "
            "companion rows and no companion queries"
        )

    eligible = {arm: mask & (treatment == arm) for arm in arms}
    for arm in arms:
        _check_arm_training(data, folds, eligible[arm], arm, left_out, only)

    # The levels the rule is taken at: the counterfactual levels of an intermediate fit,
    # whose rule at z reads the models at (a, z), and otherwise the training design.
    rule_levels: list[float | None] = [level for level in levels if level is not None] or [None]
    per_arm: dict[float, dict[str, FloatArray]] = {}
    per_arm_companion: dict[float, dict[str, FloatArray]] = {}
    diagnostics: list[SuperLearnerDiagnostics] = []
    signs: dict[str, np.ndarray] | None = None
    effects: dict[str, np.ndarray] = {}
    best_slab: dict[str, np.ndarray] | None = None
    best_index: dict[str, np.ndarray] | None = None
    for position, arm in enumerate(arms):
        reduce: CompanionReduce | None = None
        if fold_plug_in_rules:
            # The prediction designs themselves, not a second copy of each (X161-F1).
            companion_designs = {
                _rule_design_key(level): predict_designs[f"z@{level}"] for level in rule_levels
            }
            if best_slab is not None:
                reduce = functools.partial(
                    _by_arm_rule_step,
                    best=best_slab,
                    index=best_index,
                    position=position,
                    last=position == len(arms) - 1,
                    effect=fold_effect_spread,
                )
        with kept_as(arm=float(arm)):
            predictions, at_companion, arm_diagnostics = cross_fit_companion(
                learner,
                train_design,
                target,
                data.weights,
                folds,
                task=task,
                predict_designs=predict_designs,
                companion_designs=companion_designs,
                fit_mask=eligible[arm],
                groups=data.cluster,
                clip=clip,
                n_jobs=n_jobs,
                remedy=remedy,
                only=only,
                constant_folds=constant_folds,
                companion_reduce=reduce,
                units=design_row_units(data),
            )
        per_arm[arm] = predictions
        diagnostics.extend(arm_diagnostics)
        keys = [_rule_design_key(level) for level in rule_levels]
        if not fold_plug_in_rules:
            per_arm_companion[arm] = at_companion
        elif best_slab is None:
            best_slab = {key: at_companion[key] for key in keys}
        elif position < len(arms) - 1:
            best_slab = {key: at_companion[f"best|{key}"] for key in keys}
            best_index = {key: at_companion[f"index|{key}"] for key in keys}
        else:
            signs = {key: at_companion[f"{_RULE_ARM}|{key}"] for key in keys}
            if fold_effect_spread:
                effects = {key: at_companion[f"{_RULE_EFFECT}|{key}"] for key in keys}
    del best_slab, best_index

    out = {
        name: _gather_by_arm(
            data, query.arm, {arm: per_arm[arm][f"z@{query.intermediate}"] for arm in arms}
        )
        for name, query in queries.items()
    }
    at_companion_out: dict[str, np.ndarray] = {}
    if signs is not None:
        for level in rule_levels:
            at_companion_out[_rule_arm_key(level)] = signs[_rule_design_key(level)]
            if effects:
                at_companion_out[_rule_effect_key(level)] = effects[_rule_design_key(level)]
    elif companion_designs:
        where = data if companion is None else companion
        for name, query in companion_queries.items():
            at_companion_out[name] = _gather_by_arm(
                where, query.arm, {arm: per_arm_companion[arm]["x"] for arm in arms}
            )
    return out, at_companion_out, diagnostics


def _arm_key(arm: float) -> str:
    """Name of the counterfactual design for one arm, where no intermediate is involved."""
    return f"arm@{arm}"


def _rule_key(arm: float, level: float | None = None) -> str:
    """Name of the design at which every fold's outcome model predicts ``arm`` at every row.

    With an intermediate it also sets ``Z = level`` (X11 (j)).
    """
    return f"rule@{arm}" if level is None else f"rule@{arm}|z@{level}"


#: The companion name of every fold's plug-in rule at every row, ``(K, n)`` ``int8`` arm
#: indices.
_RULE_ARM = "rule_arm"

#: The companion name of every fold's effect at every row, ``(K, n)`` ``float32``.
_RULE_EFFECT = "rule_effect"


def _rule_arm_key(level: float | None) -> str:
    """The companion name of every fold's plug-in rule at intermediate ``level``.

    :data:`_RULE_ARM` itself without an intermediate.
    """
    return _RULE_ARM if level is None else f"{_RULE_ARM}|z@{level}"


def _rule_effect_key(level: float | None) -> str:
    """The companion name of every fold's effect at intermediate ``level``."""
    return _RULE_EFFECT if level is None else f"{_RULE_EFFECT}|z@{level}"


def _rule_design_key(level: float | None) -> str:
    """The companion design of a per-arm model at every row, at intermediate ``level``."""
    return "x" if level is None else f"x|z@{level}"


def plug_in_arm(predictions: Sequence[np.ndarray]) -> np.ndarray:
    r"""The index of the best arm at every row, a tie going to the lowest arm code.

    The plug-in rule :math:`\arg\max_a \bar Q(a, w)` over the arms in sorted code order.
    ``numpy.argmax`` returns the first maximum, so a tie between two or more arms assigns
    the lowest of their codes (the convention of polle, Nordland and Holst 2026).  At two
    arms it is ``1`` exactly where :math:`\bar Q(1, w) - \bar Q(0, w) > 0`.

    Parameters
    ----------
    predictions : sequence of numpy.ndarray
        One ``(n,)`` prediction per arm, in sorted code order.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` ``int8`` arm indices.
    """
    return np.asarray(np.argmax(np.vstack(predictions), axis=0), dtype=np.int8)


def _pooled_rule_arm(
    fold: int,
    values: dict[str, FloatArray],
    *,
    arms: Sequence[float],
    levels: Sequence[float | None] = (None,),
    effect: bool = False,
) -> dict[str, np.ndarray]:
    """Reduce one fold's pooled model at every arm of every row to its plug-in rule.

    Runs inside the fold worker (:data:`CompanionReduce`), so the worker hands back ``n``
    one-byte indices in place of ``Kn`` floats.  A tie assigns the lowest arm code
    (:func:`plug_in_arm`).  With an intermediate the rule is taken at each of ``levels``,
    from the model at :math:`(a, z)` (X11 (j)).  With ``effect`` it also hands back the
    difference of the two arms in single precision, for the spread between the folds.
    """
    out = dict(values)
    for level in levels:
        predictions = [out.pop(_rule_key(arm, level)) for arm in arms]
        out[_rule_arm_key(level)] = plug_in_arm(predictions)
        if effect:
            low, high = predictions
            out[_rule_effect_key(level)] = np.asarray(high - low, dtype=np.float32)
    return out


def _by_arm_rule_step(
    fold: int,
    values: dict[str, FloatArray],
    *,
    best: Mapping[str, np.ndarray],
    index: Mapping[str, np.ndarray] | None,
    position: int,
    last: bool,
    effect: bool = False,
) -> dict[str, np.ndarray]:
    """Compare one fold's model of arm ``position`` at every row with the fold's running best.

    Runs inside the fold worker of each arm after the first (:func:`_fit_outcome_by_arm`).
    ``values`` holds the model's predictions at every row, one design per intermediate
    level (:func:`_rule_design_key`).  ``best`` is, per design, the largest prediction of
    the arms before it, and ``index`` the index of that arm (``None`` after the first arm,
    whose index is 0).  The new arm replaces the best only where it is strictly larger, so
    a tie keeps the lower arm code, as :func:`plug_in_arm` does.  The last arm hands back
    the indices only.  With ``effect``, on two arms, it adds the second arm's prediction minus
    the first's in single precision.
    """
    out: dict[str, np.ndarray] = {}
    for key, predictions in values.items():
        current = np.asarray(predictions, dtype=float)
        better = current > best[key][fold]
        previous = np.zeros(current.shape, dtype=np.int8) if index is None else index[key][fold]
        chosen = np.where(better, np.int8(position), previous).astype(np.int8)
        if last:
            out[f"{_RULE_ARM}|{key}"] = chosen
            if effect:
                out[f"{_RULE_EFFECT}|{key}"] = np.asarray(
                    current - best[key][fold], dtype=np.float32
                )
        else:
            out[f"best|{key}"] = np.where(better, current, best[key][fold])
            out[f"index|{key}"] = chosen
    return out


def _design_key(arm: float, level: float | None) -> str:
    """Name of the counterfactual design for one arm at one intermediate level.

    A single flat namespace, because ``cross_fit_predictions`` takes one dict of designs
    and returns one dict of predictions; the key has to carry both coordinates.
    """
    return f"arm@{arm}|z@{level}"


#: Key of the prediction at the treatment each unit actually received.  Only a shift fit
#: needs it: an arm fit reads the mechanism at its realised arm through the indicator
#: ``1{A = a}``, and a dose has no indicator to read it with.
_OBSERVED_KEY = "observed"


def _record_arms(data: CausalData, policy_set: PolicySet | None) -> tuple[float, ...]:
    """Treatment levels needed beside the policy columns for interval construction."""
    if data.family == "binomial" and policy_set is not None and policy_set.is_discrete:
        return data.arm_codes
    return ()


def _mechanism_designs(
    data: CausalData, arms: tuple[float, ...], policy_set: PolicySet | None, design: FloatArray
) -> dict[str, Design]:
    r"""Where a per-treatment mechanism -- :math:`\pi` or :math:`q_z` -- must be evaluated.

    Both mechanisms divide the clever covariate, and the fluctuation updates
    :math:`\bar Q` as a function of the *treatment*, so each has to be known wherever
    :math:`\bar Q` is read.  On the arm path that is each counterfactual arm.  On a shift
    path it is the observed dose **and** each shifted one: obtaining
    :math:`\bar Q^*(d_s(A, W), W)` means evaluating the covariate at :math:`d_s(A, W)`,
    and the covariate carries :math:`1 / \pi`.  Reusing the observed dose's value there is
    the mistake this exists to prevent, and it is silent whenever the mechanism happens not
    to depend on the dose.

    ``design`` is the block's own training design, passed back as a named prediction so
    that column ``0`` is an *out-of-fold* :math:`\pi(A_i, W_i)` rather than an in-sample
    one -- the same trick the outcome regression already uses for its ``"observed"`` key.
    """
    if policy_set is None:
        return {_arm_key(arm): data.counterfactual_rows(arm) for arm in arms}
    designs: dict[str, Design] = {_OBSERVED_KEY: design}
    for index, code in enumerate(policy_set.component_keys):
        designs[_arm_key(code)] = data.counterfactual_rows(policy_set.shifted[:, index])
    designs.update(
        {f"record@{arm}": data.counterfactual_rows(arm) for arm in _record_arms(data, policy_set)}
    )
    return designs


def _mechanism_columns(
    predictions: dict[str, FloatArray], arms: tuple[float, ...], policy_set: PolicySet | None
) -> FloatArray:
    """Stack :func:`_mechanism_designs`' predictions into the array the submodel reads.

    ``(n, K)`` keyed by arm on the arm path, and ``(n, S + 1)`` observed-first on a shift
    path -- the same layout as :attr:`~cleverly.interventions.PolicySet.design`'s first
    axis, so a builder that indexes one indexes the other with the same integer.
    """
    if policy_set is None:
        return np.column_stack([predictions[_arm_key(arm)] for arm in arms])
    columns = [predictions[_OBSERVED_KEY]]
    columns.extend(predictions[_arm_key(code)] for code in policy_set.component_keys)
    return np.column_stack(columns)


def _probe_key(key: str, level: float | None, primary: float | None) -> str:
    """The design key of a probe dose at an intermediate level, bare at the primary one."""
    return f"probe:{key}" if level == primary else f"probe:{key}@{level:g}"


def _requested_levels(
    intermediate_value: float | None, extra_levels: Sequence[float]
) -> tuple[float, ...]:
    """The levels to evaluate the outcome regression at, primary one first."""
    if intermediate_value is None:
        return (None,)  # type: ignore[return-value]
    primary = check_level(intermediate_value)
    ordered = [primary]
    for level in extra_levels:
        checked = check_level(level)
        if checked not in ordered:
            ordered.append(checked)
    return tuple(ordered)


def fit_mixed_density(
    learner: Learner,
    covariates: FloatArray,
    treatment: FloatArray,
    weights: FloatArray,
    folds: Folds,
    *,
    atoms: Sequence[float],
    n_bins: int | None = None,
    edges: Sequence[float] | None = None,
    groups: IntArray | None = None,
    n_jobs: int = 1,
    fit_mask: BoolArray | None = None,
    edge_rows: BoolArray | None = None,
    support: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[MixedDensity, dict[str, Any]]:
    r"""Cross-fit the law of a dose with declared atoms, out of fold.

    Two fits on the same folds.  A multinomial classifier of "which declared atom, or
    none" gives :math:`p_k(h) = P(A = a_k \mid h)`, as at a categorical node.  The pooled-
    hazard density of :func:`~cleverly.learners.density.fit_conditional_density` on the
    rows that hold no atom gives :math:`f(a \mid h)`.  A dose whose every row is an atom
    fits no density.

    Parameters
    ----------
    learner : Learner
        The treatment learner, a classifier.
    covariates : ndarray
        ``(n, p)`` conditioning design.
    treatment : ndarray
        ``(n,)`` observed dose.
    weights : ndarray
        ``(n,)`` observation weights.
    folds : Folds
        The outer split.
    atoms : sequence of float
        The declared atoms.
    n_bins : int or None
        The bin count of the continuous part, or ``None`` for the default.
    edges : sequence of float or None
        Bin edges of the continuous part, or ``None`` to read them from the rows.
    groups : ndarray or None
        Cluster codes for the inner folds.
    n_jobs : int
        Parallel workers across the outer folds.
    fit_mask : ndarray or None
        The rows the fits train on.
    edge_rows : ndarray or None
        The rows the default bin edges are read from, when they differ from ``fit_mask``.
        Their occupancy travels with the edges, so a fit on a subset reads its density
        with the segments of the fit on every row.
    support : tuple of ndarray or None
        The declared support ``(lower, upper)`` on each row, which the continuous part's
        reading uses.

    Returns
    -------
    MixedDensity
        The fitted law, evaluated at every row.
    dict
        The diagnostics of both fits.
    """
    from ..interventions.policy import _atom_index

    a = np.asarray(treatment, dtype=float).reshape(-1)
    declared = tuple(float(atom) for atom in atoms)
    fit_mask = positive_rows(weights, fit_mask)
    edge_rows = positive_rows(weights, edge_rows) if edge_rows is not None else None
    eligible = np.ones(a.size, dtype=bool) if fit_mask is None else np.asarray(fit_mask, bool)
    index = _atom_index(a, declared)
    none = eligible & (index < 0)
    label = np.where(index >= 0, index + 1, 0).astype(float)
    classes = tuple(float(k) for k in range(len(declared) + 1))
    if not none.any():
        classes = classes[1:]
    predictions, classifier_diagnostics = cross_fit_predictions(
        learner,
        covariates,
        label,
        weights,
        folds,
        task="classification",
        predict_designs={"atoms": covariates},
        fit_mask=fit_mask,
        groups=groups,
        clip=(0.0, 1.0),
        classes=classes,
        n_jobs=n_jobs,
        # Each row is one unit: a share refit thins the atom fit and the hazard fit alike.
        units=np.arange(a.size, dtype=np.int64),
    )
    probabilities = np.asarray(predictions["atoms"], dtype=float)
    atom_probabilities = probabilities[:, 1:] if none.any() else probabilities
    continuous: ConditionalDensity | None = None
    continuous_diagnostics = None
    if none.any():
        grid = edges
        occupied = None
        if grid is None and edge_rows is not None:
            from ..learners.density import bin_edges, bin_occupancy, default_density_bins

            source = a[np.asarray(edge_rows, bool) & (index < 0)]
            bins = default_density_bins(source.size) if n_bins is None else n_bins
            grid = bin_edges(source, bins).tolist()
            occupied = bin_occupancy(source, np.asarray(grid))
        continuous, continuous_diagnostics = fit_conditional_density(
            learner,
            covariates,
            a,
            weights,
            folds,
            n_bins=n_bins,
            edges=grid,
            occupied=occupied,
            support=support,
            groups=groups,
            n_jobs=n_jobs,
            fit_mask=none,
        )
    return MixedDensity(declared, atom_probabilities, continuous), {
        "atoms": declared,
        "atom_classifier": classifier_diagnostics,
        "continuous": continuous_diagnostics,
    }


def refuse_nuisance_request(
    data: CausalData, *, outcome_by_arm: bool, has_policies: bool, fit_treatment: bool
) -> None:
    """Refuse a nuisance request :func:`fit_nuisances` cannot fit, before its first learner.

    :func:`fit_nuisances` and :func:`plan_nuisances` both call it: a per-arm outcome
    regression of a dose, and a vector treatment without policies or a fitted mechanism.

    Parameters
    ----------
    data : CausalData
        The prepared data.
    outcome_by_arm : bool
        Whether the outcome regression is fitted per arm.
    has_policies : bool
        Whether the fit declares policies.
    fit_treatment : bool
        Whether the fit estimates the treatment mechanism.

    Raises
    ------
    CapabilityError
        For either request.
    """
    if outcome_by_arm:
        _refuse_by_arm_dose(data)
    if data.treatment_kind == "vector" and (not has_policies or not fit_treatment):
        raise CapabilityError.from_refusal(vector_route_refusal(data.treatment_name))


def fit_nuisances(
    data: CausalData,
    *,
    outcome_learner: Learner,
    treatment_learner: Learner,
    missingness_learner: Learner | None,
    intermediate_learner: Learner | None,
    folds: Folds,
    scaler: OutcomeScaler,
    intermediate_value: float | None = None,
    extra_levels: Sequence[float] = (),
    screen_treatment: bool = False,
    min_retain: int | None = None,
    policies: Sequence[Policy] = (),
    incremental: Sequence[Incremental] = (),
    incremental_reference: str | None = None,
    policy_reference: str | None = None,
    density_bins: int | None = None,
    policy_ratio: str = "density",
    msm: MSMSet | Callable[[], MSMSet] | None = None,
    companion: CausalData | None = None,
    n_jobs: int = 1,
    fit_treatment: bool = True,
    fit_treatment_observation: bool = True,
    fit_missingness: bool = True,
    policy_by_fold: Sequence[Sequence[Policy]] | None = None,
    probe_doses: Mapping[str, FloatArray] | None = None,
    outcome_by_arm: bool = False,
    fit_outcome: bool = True,
    fold_plug_in_rules: bool = False,
    fold_effect_spread: bool = False,
    dose_nodes: Sequence[float] | None = None,
) -> NuisanceEstimates:
    """Fit every nuisance model this estimator needs.

    ``intermediate_value`` selects which controlled direct effect the outcome
    regression is evaluated at; it is required when the data carries an
    intermediate variable.  ``extra_levels`` asks for the outcome regression to be
    evaluated at further levels in the *same* pass over the folds, which is what lets
    both controlled direct effects be estimated from one set of nuisance fits.

    ``policies`` declares modified treatment policies, which a continuous treatment
    requires and an arm-coded one refuses.  They are evaluated *here*, against the
    density fitted a few lines above, rather than by the caller: the clever covariate is
    the ratio :math:`g(a - \\delta \\mid W) / g(a \\mid W)`, so numerator and denominator
    come from one out-of-fold model by construction and there is no second model for a
    later step to get wrong.

    ``fit_treatment=False`` is the outcome-first staging path used by collaborative
    estimators and the no-treatment-mechanism path used by a missing-outcome natural-course
    target. It is intentionally internal: the returned propensity is an
    :class:`UnfittedPropensity`, whose values are ``NaN`` and whose accessors raise. A
    collaborative caller must replace it; a natural-course caller must avoid it. On a scalar
    dose without atoms, the path fits no density: the policies are evaluated at the doses they
    assign, with NaN ratios, for the direct Riesz engine, which learns the representer itself
    and fills them.

    ``fit_missingness=False`` fits no outcome observation model on data with a missing
    outcome, and leaves :attr:`NuisanceEstimates.missingness` ``None``. The direct Riesz
    engine asks for it: its representer carries the observation indicator and is learned
    without a mechanism.

    ``fit_outcome=False`` is the outcome-free path of :class:`~cleverly.estimators.iptw.
    AdaptiveIPTW`, which weights the observed outcomes and fits only the treatment mechanism
    and the missingness models. No outcome learner runs, and
    :attr:`NuisanceEstimates.outcome` is an :class:`UnfittedOutcome`, whose accessors raise.
    The default runs the outcome regression exactly as before.

    ``fit_treatment_observation=False`` skips the full-covariate treatment observation
    model on a fit with a missing treatment, and leaves
    :attr:`NuisanceEstimates.treatment_observation` ``None``.  A per-arm outcome-adaptive
    :class:`~cleverly.CTMLE` fits that factor on its own design, and nothing reads the
    full-covariate one.

    ``outcome_by_arm=True`` fits one outcome regression per treatment arm
    (``_fit_outcome_by_arm``).  Each fold fits a learner per arm on the arm's rows with an
    observed outcome, on the covariates alone, and a prediction at row ``i`` comes from the
    model of the arm the prediction is for: the row's own arm when observed, arm ``a`` for
    the counterfactual ``a``, and the shifted arm for an arm-coded modified treatment policy.
    The default fits one regression on the covariates and the treatment.

    ``companion`` is an independent draw at which every fold's mechanism and outcome
    regression is *also* evaluated, returned on
    :attr:`NuisanceEstimates.companion`.  It contributes to no fit, no fold and no score,
    so a call that passes ``None`` -- which is every call but a
    :class:`~cleverly.DRTMLE` with ``evaluation=`` -- goes down the identical path.  It is
    accepted only for the shape that estimator supports: an arm-coded treatment, a fully
    observed outcome and no intermediate, which are exactly the refusals ``DRTMLE`` already
    makes by name.

    A **declared missing treatment** adds a factor and masks three fits.  The treatment
    observation probability :math:`P(\\Delta_A = 1 \\mid W)` is fitted on every row with
    ``missingness_learner`` and returned on
    :attr:`NuisanceEstimates.treatment_observation`.  The treatment mechanism is fitted on
    the rows whose treatment is recorded, so it is :math:`P(A = a \\mid \\Delta_A = 1, W)`.
    The outcome observation mechanism is fitted on the same rows, and the outcome
    regression on the rows where both are recorded.  Their designs at the observed
    treatment write the first arm's code into an unrecorded row
    (:meth:`~cleverly.data.CausalData.treatment_design`'s ``missing_as=``), and every
    consumer multiplies such a prediction by a residual that is zero there.  Without a
    missing treatment every mask selects every row, and the fit is unchanged.

    A composite-indicator view (:func:`~cleverly.estimators.composite.composite_view`) is
    refused.  Its treatment and observation arrays describe the composite indicator, and a
    nuisance model fitted on them would estimate a different mechanism.

    A **declared known mechanism** (:attr:`~cleverly.data.CausalData.known_treatment`)
    replaces the treatment learner.  The propensity is a :class:`KnownPropensity` that holds
    the declaration, no treatment model is fitted, and an incremental tilt is evaluated at the
    declaration and marked known, so that its targeting solves no mechanism equation.  A
    discrete modified treatment policy is evaluated at the declaration, as at a fitted
    mechanism.  A companion's propensity is the companion's own declaration in every fold.
    A declaration read in the sample (``mechanism_law="sample"``) beside non-constant
    weights is not divided by.  The treatment learner classifies the treatment on the
    mechanism covariates with weights :math:`v = w / g_0(A \\mid W)`, normalised to mean one
    on each training fold, on the same folds and cluster groups as an estimated mechanism.
    Its out-of-fold prediction :math:`\\hat r` gives the tilted mechanism
    :math:`\\hat g_w = g_0 \\hat r / \\sum_a g_0 \\hat r`, a :class:`TiltedPropensity`, since
    :math:`P_v(A = a \\mid W) \\propto E[w \\mid A = a, W]` and Bayes' rule gives
    :math:`P_w(A = a \\mid W) \\propto g_0(a \\mid W) E[w \\mid A = a, W]`.  An incremental tilt
    and a discrete policy are then evaluated at :math:`\\hat g_w` as at an estimated
    mechanism, with the mechanism term.

    Two keywords serve a policy with a data-tuned cap (X40 part (e)).  ``policy_by_fold``
    gives, per outer fold, the policies that fold's classifier stacks on the classifier
    route: the map at the tuner fitted on that fold's training rows.  ``probe_doses`` asks
    for the outcome regression at further ``(n,)`` doses, returned on
    :attr:`NuisanceEstimates.outcome_probes` under the same keys.

    ``fold_plug_in_rules=True`` also evaluates each fold's outcome regression at every arm
    of every row, in the same fold loop, and returns the index of each fold's best arm on
    :attr:`NuisanceEstimates.fold_plug_in_rules`: the plug-in rule
    :math:`\\arg\\max_a \\bar Q_v(a, w)` of every fold at every row, as ``int8`` indices into
    the sorted arm codes, a tie going to the lowest code (:func:`plug_in_arm`).  A plug-in
    learned-rule fit asks for it, so the omitted-variable bound can read every fold's rule
    without a refit.  The pooled regression reduces its ``K`` predictions to the index
    inside each fold worker, so no ``(V, n)`` float slab is kept.  The per-arm regression
    keeps a running best ``(V, n)`` float slab and its index until the last arm's fold
    workers have compared against it.  It needs an arm-coded treatment and no companion,
    which the learned-rule refusal table guarantees.  With an intermediate variable the rule
    is taken at every requested level ``z`` from the outcome regression at :math:`(a, z)`,
    one ``(n, V)`` matrix per level on
    :attr:`NuisanceEstimates.fold_plug_in_rules_by_level`, and
    :attr:`NuisanceEstimates.fold_plug_in_rules` holds the primary level's (X11 (j)).

    ``fold_effect_spread=True`` beside it, on two arms and two or more folds, keeps the spread
    between the folds of the second arm's prediction minus the first's at every row, on
    :attr:`NuisanceEstimates.fold_effect_spread` and its ``_by_level`` twin.  Each fold worker
    hands back one single-precision ``(n,)`` effect per level, and the parent reduces the
    ``(V, n)`` slab to two moments per row and drops it.
    """
    if fold_effect_spread and (not fold_plug_in_rules or data.n_arms != 2 or folds.is_single):
        raise ValueError(
            "fold_effect_spread=True needs fold_plug_in_rules=True, two arms and two or more folds"
        )
    if fold_plug_in_rules and (
        not fit_outcome or data.treatment_kind != "discrete" or companion is not None
    ):
        raise ValueError(
            "fold_plug_in_rules=True reads the outcome regression at every arm of an "
            "arm-coded treatment, and needs a fitted outcome regression and no companion"
        )
    if fold_plug_in_rules and data.n_arms > np.iinfo(np.int8).max + 1:
        raise ValueError(
            f"fold_plug_in_rules=True stores int8 arm codes, which hold at most 128 arms, and "
            f"the treatment has {data.n_arms}. This is a defect in cleverly: the data layer "
            "caps a treatment at MAX_TREATMENT_LEVELS levels."
        )
    if data.composite_view:
        raise ValueError(
            "fit_nuisances was given a composite-indicator view. The view is for targeting "
            "and for the readers of a fitted result; fit the nuisances on the prepared data."
        )
    refuse_nuisance_request(
        data,
        outcome_by_arm=outcome_by_arm,
        has_policies=bool(policies),
        fit_treatment=fit_treatment,
    )
    diagnostics: dict[str, Any] = {}
    treatment_fits: tuple[MechanismFit, ...] | None = None
    groups = data.cluster
    # A sampling design passes each row as the unit a design share thins (X130 Part D, 1.2.7);
    # any other fit passes none, so its share keeps its own rule.
    design_units = design_row_units(data)
    recorded = data.treatment_recorded if data.has_missing_treatment else None
    fill = data.arm_codes[0] if recorded is not None else None
    # A two-phase cohort (roadmap X7): every learner trains on the positive-weight rows of
    # its training fold, the phase-two rows, and predicts on every row.  A zero weight alone
    # does not keep a row out of a learner, which scales, bins and splits on every row it is
    # handed.  Ordinary fits keep their rows, since zero weights are legal there.
    phase_two = np.asarray(data.weights > 0.0) if data.two_phase is not None else None
    train = phase_two if phase_two is not None else recorded
    rows_all = np.ones(data.n, dtype=bool) if phase_two is None else phase_two
    if companion is not None:
        _check_companion(data, companion)
    vector = data.treatment_kind == "vector"
    # The direct Riesz engine fits no dose density: its policies are evaluated at their
    # doses only, and it learns the representer itself.
    unfitted_dose = (
        not fit_treatment
        and data.is_continuous_treatment
        and not vector
        and bool(policies)
        and not data.dose_atoms
    )
    if not fit_treatment and (
        (data.is_continuous_treatment and not unfitted_dose) or incremental or companion is not None
    ):
        raise ValueError(
            "fit_treatment=False only supports discrete point-treatment nuisances, or the "
            "policies of a scalar dose without atoms, without incremental interventions or "
            "companion evaluation"
        )

    # --- treatment mechanism -------------------------------------------------
    treatment_model = screened_learner(treatment_learner, data, screen_treatment, min_retain)
    # A vector treatment with a continuous component has no arms; see ``vector`` above.
    arms = () if vector else data.arm_codes
    density: ConditionalDensity | MixedDensity | None = None
    policy_set: PolicySet | None = None
    ipsi_set: IPSISet | None = None
    if vector and data.component_atoms:
        # R-b2 in each training fold, and on the density route in each cell that records
        # the atom: every factor at an atom divides by its probability (X40 part (b)).
        check_component_atoms(
            np.asarray(data.treatment_components, dtype=float),
            tuple(
                JointComponent(name, levels)
                for name, levels in zip(data.component_names, data.component_levels, strict=True)
            ),
            positive_rows(data.weights, rows_all),
            data.component_atoms,
            folds,
            ratio=policy_ratio,
        )
    if unfitted_dose:
        # The doses each policy assigns, with NaN ratios that the caller fills, and no
        # mechanism: the never-fitted value whose accessors raise.
        propensity: Propensity = UnfittedPropensity(np.zeros((data.n, 0)), ())
        policy_set = PolicySet.evaluate(
            tuple(policies), data, reference=policy_reference, mechanism=False
        )
    elif vector and policy_ratio != "classifier":
        # The density route at a vector treatment: the chain rule over the components, and
        # each policy's induced density by its preimages (interventions.joint_density).
        propensity = Propensity(np.zeros((data.n, 0)), ())
        with kept_as(nuisance="density", role="treatment_learner"):
            policy_set = PolicySet.evaluate_vector_density(
                tuple(policies),
                data,
                treatment_model,
                folds,
                reference=policy_reference,
                n_bins=density_bins,
                n_jobs=n_jobs,
            )
        diagnostics["density"] = policy_set.joint.diagnostics if policy_set.joint else {}
    elif vector or (data.is_continuous_treatment and policies and policy_ratio == "classifier"):
        # The classifier route of Diaz et al. (2023), Section 5.4: no density is fitted, and
        # each policy's ratio is the odds of a stacked label.  The classifier is
        # ``treatment_learner``, cross-fitted on the same folds every other nuisance uses.
        if data.dose_atoms and not vector:
            check_declared_atoms(
                data.treatment,
                positive_rows(data.weights, rows_all),
                data.dose_atoms,
                folds,
                node=data.treatment_name,
            )
        propensity = Propensity(np.zeros((data.n, 0)), ())
        with kept_as(nuisance="ratio", role="treatment_learner"):
            policy_set = PolicySet.evaluate_by_classifier(
                tuple(policies),
                data,
                treatment_model,
                folds,
                reference=policy_reference,
                n_jobs=n_jobs,
                by_fold=policy_by_fold,
                fit_mask=phase_two,
            )
    elif data.is_continuous_treatment:
        # A dose has no arms, so there is no P(A = a | W) to classify: the mechanism is a
        # density. The learner is the same one either way -- fit_conditional_density
        # factorises the density into bin hazards, each a conditional probability of a
        # binary event, so the classifier in treatment_learner= estimates all of them at
        # once. The propensity below is an (n, 0) placeholder; see NuisanceEstimates.
        if data.dose_atoms:
            check_declared_atoms(
                data.treatment,
                positive_rows(data.weights, rows_all),
                data.dose_atoms,
                folds,
                node=data.treatment_name,
            )
            density_diagnostics: Any
            with kept_as(nuisance="density", role="treatment_learner"):
                density, density_diagnostics = fit_mixed_density(
                    treatment_model,
                    data.mechanism_covariates,
                    data.treatment,
                    data.weights,
                    folds,
                    atoms=data.dose_atoms,
                    n_bins=density_bins,
                    groups=groups,
                    n_jobs=n_jobs,
                    support=declared_support_bounds(data),
                    fit_mask=phase_two,
                )
        else:
            with kept_as(nuisance="density", role="treatment_learner"):
                density, density_diagnostics = fit_conditional_density(
                    treatment_model,
                    data.mechanism_covariates,
                    data.treatment,
                    data.weights,
                    folds,
                    n_bins=density_bins,
                    support=declared_support_bounds(data),
                    groups=groups,
                    n_jobs=n_jobs,
                    fit_mask=phase_two,
                )
        diagnostics["density"] = density_diagnostics
        propensity = Propensity(np.zeros((data.n, 0)), ())
        if policies:
            policy_set = PolicySet.evaluate(
                tuple(policies), data, density, reference=policy_reference
            )
    elif fit_treatment and data.known_treatment is not None and not divides_by_declaration(data):
        # mechanism_law="sample" beside weights: the declaration holds in the rows as drawn,
        # and the fit divides by the tilted mechanism, estimated from it by Bayes' rule.
        # The preflight refuses a companion and a missing treatment here.
        assert companion is None and recorded is None
        declared = np.asarray(data.known_treatment.values, dtype=float)
        at_arm = declared[
            np.arange(data.n), np.searchsorted(np.asarray(arms), np.asarray(data.treatment))
        ]
        tilt = np.asarray(data.weights, dtype=float) / at_arm
        with kept_as(nuisance="propensity", role="treatment_learner"):
            ratio, _, propensity_diagnostics = cross_fit_companion(
                treatment_model,
                data.mechanism_covariates,
                data.treatment,
                tilt,
                folds,
                task="classification",
                predict_designs={"g": data.mechanism_covariates},
                companion_designs={},
                groups=groups,
                units=design_units,
                clip=(0.0, 1.0),
                classes=arms,
                n_jobs=n_jobs,
                mean_one_weights=True,
            )
        product = declared * ratio["g"]
        propensity = TiltedPropensity(product / product.sum(axis=1, keepdims=True), arms)
        if propensity_diagnostics:
            diagnostics["propensity"] = propensity_diagnostics
        diagnostics["tilt_effective_n"] = effective_sample_size(tilt)
        if incremental:
            ipsi_set = IPSISet.evaluate(
                tuple(incremental), data, propensity.values, reference=incremental_reference
            )
        if policies:
            policy_set = PolicySet.evaluate(
                tuple(policies), data, propensity=propensity.values, reference=policy_reference
            )
    elif fit_treatment and data.known_treatment is not None:
        # The design's mechanism, read from the data.  No learner runs, so there are no
        # diagnostics; a fold has nothing of its own to predict, so the companion's slabs are
        # the companion's declaration repeated.
        propensity = KnownPropensity(np.array(data.known_treatment.values, copy=True), arms)
        if companion is not None:
            if companion.known_treatment is None:
                raise ValueError(
                    "the fit declares a known treatment mechanism and the companion declares "
                    "none; DRTMLE refuses this composition before any learner"
                )
            declared = np.asarray(companion.known_treatment.values, dtype=float)
            propensity_companion = {"g": np.stack([declared] * folds.n_folds)}
        if incremental:
            # The tilt of a known mechanism is a known stochastic regime: q_delta(g0) is a
            # declared function, and the model with g known has no mechanism scores.  The
            # flag removes the mechanism term from the curve and the mechanism fluctuation
            # from the targeting step.
            ipsi_set = replace(
                IPSISet.evaluate(
                    tuple(incremental), data, propensity.values, reference=incremental_reference
                ),
                mechanism_known=True,
            )
        if policies:
            # The discrete formula reads g only in the ratio g^d / g, and the plug-in reads
            # the observed treatment, so a known g is the degenerate estimate g_n = g0: the
            # product remainder is zero and the shipped curve is exact.  The classifier route
            # learns the ratio, and the preflight refuses it beside a declaration.
            policy_set = PolicySet.evaluate(
                tuple(policies), data, propensity=propensity.values, reference=policy_reference
            )
    elif fit_treatment:
        fold_mechanisms: list[MechanismFit] = []
        with kept_as(nuisance="propensity", role="treatment_learner"):
            propensity_out, propensity_companion, propensity_diagnostics = cross_fit_companion(
                treatment_model,
                data.mechanism_covariates,
                data.treatment,
                data.weights,
                folds,
                task="classification",
                predict_designs={"g": data.mechanism_covariates},
                companion_designs={}
                if companion is None
                else {"g": companion.mechanism_covariates},
                fit_mask=train,
                groups=groups,
                units=design_units,
                clip=(0.0, 1.0),
                classes=arms,
                n_jobs=n_jobs,
                mechanisms=fold_mechanisms,
            )
        propensity = Propensity(propensity_out["g"], arms)
        treatment_fits = tuple(fold_mechanisms)
        if propensity_diagnostics:
            diagnostics["propensity"] = propensity_diagnostics
        if incremental:
            # Evaluated *here*, against the mechanism fitted three lines above, for the
            # reason the shifts are: q_delta is a functional of g, so building it beside
            # g makes "both came from one out-of-fold model" structural. Untruncated, and
            # deliberately: g is inside the estimand on this axis, so a bound would move
            # the parameter -- see IPSISet.evaluate.
            ipsi_set = IPSISet.evaluate(
                tuple(incremental), data, propensity.values, reference=incremental_reference
            )
        if policies and policy_ratio == "classifier":
            with kept_as(nuisance="ratio", role="treatment_learner"):
                policy_set = PolicySet.evaluate_by_classifier(
                    tuple(policies),
                    data,
                    treatment_model,
                    folds,
                    reference=policy_reference,
                    n_jobs=n_jobs,
                )
        elif policies:
            # The discrete formula reads g, so the policy set is evaluated against the
            # mechanism fitted above, as on a dose.  Targeting rebuilds its ratio from the
            # bounded mechanism; see PolicySet.design_at.
            policy_set = PolicySet.evaluate(
                tuple(policies), data, propensity=propensity.values, reference=policy_reference
            )
    else:
        # An explicit absent value, not an estimated mechanism. Keeping the arm metadata and
        # matrix shape valid lets the shared outcome/missingness pipeline return its
        # ordinary container; CTMLE replaces this before any consumer can read it, while
        # the natural-course group retains it and never reads it. `UnfittedPropensity` is
        # what turns "does not" into "cannot" for every accidental consumer.
        propensity = UnfittedPropensity(np.full((data.n, len(arms)), np.nan), arms)

    retained = data.mechanism_covariate_names
    if isinstance(treatment_model, ScreenedLearner):
        # The whole-sample support, reported so the user can see what the screen does;
        # the fits themselves screen inside each training set.
        keep = treatment_model.screen.support()
        retained = tuple(name for name, flag in zip(retained, keep, strict=True) if flag)

    # --- treatment observation mechanism ------------------------------------
    treatment_observation = None
    if recorded is not None and fit_treatment_observation:
        if missingness_learner is None:
            raise ValueError(
                "the data has a missing treatment but no missingness_learner was supplied"
            )
        with kept_as(nuisance="treatment_observation", role="missingness_learner"):
            recorded_out, recorded_diagnostics = cross_fit_predictions(
                missingness_learner,
                data.covariates,
                recorded.astype(float),
                data.weights,
                folds,
                task="classification",
                predict_designs={"pi_a": data.covariates},
                groups=groups,
                units=design_units,
                clip=(0.0, 1.0),
                n_jobs=n_jobs,
            )
        treatment_observation = recorded_out["pi_a"]
        if recorded_diagnostics:
            diagnostics["treatment_observation"] = recorded_diagnostics

    record_arms = _record_arms(data, policy_set)
    record_predictions: dict[float | None, tuple[FloatArray, ...]] = {}
    record_missingness = record_intermediate = None

    # --- missingness mechanism ----------------------------------------------
    missingness = None
    if data.has_missing_outcome and fit_missingness:
        if missingness_learner is None:
            raise ValueError(
                "the data has missing outcomes but no missingness_learner was supplied"
            )
        missingness_design = (
            data.missingness_design() if fill is None else data.treatment_design(missing_as=fill)
        )
        with kept_as(nuisance="missingness", role="missingness_learner"):
            missing_out, missing_diagnostics = cross_fit_predictions(
                missingness_learner,
                missingness_design,
                data.observed.astype(float),
                data.weights,
                folds,
                task="classification",
                predict_designs=_mechanism_designs(data, arms, policy_set, missingness_design),
                fit_mask=recorded,
                groups=groups,
                units=design_units,
                clip=(0.0, 1.0),
                n_jobs=n_jobs,
            )
        # Released before the outcome step, which would otherwise hold a second ``[A, W]``.
        del missingness_design
        missingness = _mechanism_columns(missing_out, arms, policy_set)
        if record_arms:
            record_missingness = np.column_stack(
                [missing_out[f"record@{arm}"] for arm in record_arms]
            )
        if missing_diagnostics:
            diagnostics["missingness"] = missing_diagnostics

    # --- intermediate mechanism ---------------------------------------------
    intermediate = None
    if data.has_intermediate:
        if intermediate_learner is None:
            raise ValueError(
                "the data has an intermediate variable but no intermediate_learner was supplied"
            )
        assert data.intermediate is not None
        # ``[A, W]``, and deliberately not ``missingness_design()`` even though the two
        # are the same array today.  ``q(Z | A, W)`` conditions on the propensity's set
        # extended by the treatment, which is the time ordering; it does not inherit the
        # missingness model's assumptions, and a longitudinal extension that added ``Z``
        # to the missingness design would silently make this ``P(Z | A, W, Z)``.
        intermediate_design = data.treatment_design()
        with kept_as(nuisance="intermediate", role="intermediate_learner"):
            intermediate_out, intermediate_diagnostics = cross_fit_predictions(
                intermediate_learner,
                intermediate_design,
                data.intermediate,
                data.weights,
                folds,
                task="classification",
                predict_designs=_mechanism_designs(data, arms, policy_set, intermediate_design),
                groups=groups,
                units=design_units,
                clip=(0.0, 1.0),
                n_jobs=n_jobs,
            )
        del intermediate_design
        intermediate = _mechanism_columns(intermediate_out, arms, policy_set)
        if record_arms:
            record_intermediate = np.column_stack(
                [intermediate_out[f"record@{arm}"] for arm in record_arms]
            )
        if intermediate_diagnostics:
            diagnostics["intermediate"] = intermediate_diagnostics

    # --- outcome regression --------------------------------------------------
    # A continuous working model arrives as the callable that builds its arrays: built
    # now, after every mechanism has returned, so they never sit beside the density's
    # hazard table (X142 9z D1; the guard's mechanism phase counts no array of it).
    if callable(msm):
        msm = msm()
    outcome_task: Task = "classification" if data.family == "binomial" else "regression"
    primary: InitialFit
    by_level: dict[float, InitialFit]
    outcome_out: dict[str, FloatArray]
    probes = dict(probe_doses or {})
    companion_estimates: CompanionEstimates | None = None
    fold_rules: np.ndarray | None = None
    fold_rules_by_level: dict[float, np.ndarray] = {}
    effect_spread: FoldSpread | None = None
    effect_spread_by_level: dict[float, FoldSpread] = {}
    node_predictions: NodePredictions | None = None
    outcome_constant: list[int] | None = None
    if not fit_outcome:
        # The outcome-free path of an estimator that weights the observed outcomes
        # (`AdaptiveIPTW`): no outcome learner runs, and every outcome accessor raises.
        primary = UnfittedOutcome()
        by_level = {}
        outcome_out = {}
    else:
        if data.has_intermediate and intermediate_value is None:
            raise ValueError("intermediate_value is required when the data carries an intermediate")
        include_z = data.has_intermediate
        # Built by rows: no fit holds the whole observed design (X136).
        outcome_design = data.observed_rows(include_intermediate=include_z, missing_as=fill)
        scaled = scaler.scale(data.outcome)

        # Every requested level of the intermediate in one pass over the folds. The
        # outcome *model* does not depend on the level -- its design uses the observed Z --
        # so the levels differ only in which counterfactual design it is predicted onto,
        # which is exactly what predict_designs is for. Fitting them separately refits all
        # four nuisance models to obtain two extra prediction vectors.
        levels = _requested_levels(intermediate_value, extra_levels)

        # What the counterfactual predictions are keyed by, and what treatment value each
        # one sets. An arm fit sets one level for everybody; a shift fit sets a *different*
        # dose per row, which is what makes a modified treatment policy modified -- so the
        # value here is an (n,) array rather than a scalar, and the keys are shift codes.
        counterfactual: dict[float, float | FloatArray]
        if msm is not None and msm.continuous:
            counterfactual = {
                code: float(dose) for code, dose in zip(msm.arms, msm.dose_values, strict=True)
            }
        elif dose_nodes is not None:
            # A dose-response curve (cleverly.estimators.dose_response) reads the outcome
            # regression at every quadrature dose, keyed by the node's index.
            counterfactual = {float(k): float(dose) for k, dose in enumerate(dose_nodes)}
        elif policy_set is None:
            counterfactual = {arm: arm for arm in arms}
        else:
            counterfactual = {
                code: policy_set.shifted[:, index]
                for index, code in enumerate(policy_set.component_keys)
            }

        designs: dict[str, Design] = {"observed": outcome_design}
        for key, doses in probes.items():
            # With an intermediate, each level's tuning term reads the regression at
            # (dose, z) (X75 part (d)); the primary level keeps the bare key.
            for level in levels:
                designs[_probe_key(key, level, levels[0])] = data.counterfactual_rows(
                    np.asarray(doses, dtype=float), intermediate_value=level
                )
        for level in levels:
            for code, value in counterfactual.items():
                designs[_design_key(code, level)] = data.counterfactual_rows(
                    value, intermediate_value=level
                )

        for level in levels:
            for arm in record_arms:
                designs[f"record@{_design_key(arm, level)}"] = data.counterfactual_rows(
                    arm, intermediate_value=level
                )

        companion_designs: dict[str, CompanionDesign] = {}
        if companion is not None:
            companion_designs = {"observed": companion.treatment_design()}
            for arm in arms:
                companion_designs[_design_key(arm, levels[0])] = companion.counterfactual_design(
                    arm
                )

        pooled_reduce: CompanionReduce | None = None
        if fold_plug_in_rules and not outcome_by_arm:
            # Every fold's model at both arms of every row, from the model object that made
            # the out-of-fold predictions (``cross_fit_companion``), reduced to the sign of
            # the blip inside the fold worker so that no float slab reaches the parent.
            # With an intermediate, at every level z, from the model at (a, z) (X11 (j)).
            for level in levels:
                for arm in arms:
                    # The arm's row source, which every fold worker builds and predicts a
                    # chunk of rows at a time: no fit holds an arm's whole design (X161-F1).
                    companion_designs[_rule_key(arm, level)] = designs[_design_key(arm, level)]
            pooled_reduce = functools.partial(
                _pooled_rule_arm,
                arms=tuple(arms),
                levels=tuple(levels),
                effect=fold_effect_spread,
            )
        outcome_fit_mask = data.observed if train is None else data.observed & train
        # A binary outcome whose training rows hold one value predicts that value there, as
        # the longitudinal recursion does (``ConstantFit``): one is the maximum-likelihood
        # probability of the value.  Cross-fitted, that is a training fold.  In sample it is a
        # per-arm regression whose arm holds one value; the fit then withholds the interval
        # through the constant-cell status.  A pooled in-sample regression of a sample with
        # one outcome value is left to the learner.
        if outcome_task == "classification" and (not folds.is_single or outcome_by_arm):
            outcome_constant = []
        # A dose-response curve's node predictions stay per fold (NodePredictions).
        node_keys: tuple[str, ...] = ()
        node_folds: list[tuple[IntArray, FloatArray]] | None = None
        if dose_nodes is not None:
            if outcome_by_arm:
                raise ValueError("a dose-response curve has no per-arm outcome regression")
            if len(levels) != 1:
                raise ValueError("a dose-response curve reads its nodes at one level")
            node_keys = tuple(_design_key(code, levels[0]) for code in counterfactual)
            node_folds = []
        # A continuous MSM's node predictions stay per fold too, read a tile at a time by
        # NodeArms (X142 9z Part B).  In sample they keep the per-design path (Part A), and
        # are gathered into one matrix as they arrive.
        msm_nodes = msm is not None and msm.continuous and not outcome_by_arm and len(levels) == 1
        if msm_nodes and not folds.is_single:
            node_keys = tuple(_design_key(code, levels[0]) for code in counterfactual)
            node_folds = []
        if outcome_by_arm:
            # One learner per arm; the designs above keep the treatment column and go unused.
            by_arm_queries = {"observed": ArmQuery(_arm_codes_by_row(data, data.treatment))}
            for level in levels:
                for code, value in counterfactual.items():
                    by_arm_queries[_design_key(code, level)] = ArmQuery(value, level)
                for arm in record_arms:
                    by_arm_queries[f"record@{_design_key(arm, level)}"] = ArmQuery(arm, level)
            by_arm_companion: dict[str, ArmQuery] = {}
            if companion is not None:
                by_arm_companion = {
                    "observed": ArmQuery(_arm_codes_by_row(companion, companion.treatment))
                }
                for arm in arms:
                    by_arm_companion[_design_key(arm, levels[0])] = ArmQuery(arm)
            with kept_as(nuisance="outcome", role="outcome_learner"):
                outcome_out, outcome_companion, outcome_diagnostics = _fit_outcome_by_arm(
                    outcome_learner,
                    data,
                    scaled,
                    folds,
                    task=outcome_task,
                    queries=by_arm_queries,
                    fit_mask=outcome_fit_mask,
                    companion=companion,
                    companion_queries=by_arm_companion,
                    n_jobs=n_jobs,
                    fold_plug_in_rules=fold_plug_in_rules,
                    fold_effect_spread=fold_effect_spread,
                    constant_folds=outcome_constant,
                )
        else:
            with kept_as(nuisance="outcome", role="outcome_learner"):
                outcome_out, outcome_companion, outcome_diagnostics = cross_fit_companion(
                    outcome_learner,
                    outcome_design,
                    scaled,
                    data.weights,
                    folds,
                    task=outcome_task,
                    predict_designs=designs,
                    companion_designs=companion_designs,
                    fit_mask=outcome_fit_mask,
                    groups=groups,
                    units=design_units,
                    clip=(0.0, 1.0),
                    n_jobs=n_jobs,
                    constant_folds=outcome_constant,
                    companion_reduce=pooled_reduce,
                    # The quadrature doses of a curve or a continuous MSM: one call per chunk.
                    stack_predictions=dose_nodes is not None
                    or (msm is not None and msm.continuous),
                    node_designs=node_keys,
                    node_out=node_folds,
                )
        if outcome_diagnostics:
            diagnostics["outcome"] = outcome_diagnostics

        msm_arms: NodeArms | None = None
        if msm_nodes:
            codes = tuple(counterfactual)
            if node_folds is not None:
                msm_arms = NodeArms.from_folds(
                    codes,
                    NodePredictions(
                        tests=tuple(test for test, _ in node_folds),
                        matrices=tuple(matrix for _, matrix in node_folds),
                    ),
                )
                node_folds = None
            else:
                matrix = np.empty((data.n, len(codes)), dtype=float)
                for k, code in enumerate(codes):
                    matrix[:, k] = outcome_out.pop(_design_key(code, levels[0]))
                msm_arms = NodeArms.from_matrix(codes, matrix)
        by_level = {
            # NodeArms is a read-only Mapping: no reader may index an arm of it.
            level: InitialFit(outcome_out["observed"], cast("dict[float, FloatArray]", msm_arms))
            if msm_arms is not None
            else NodeOutcome(outcome_out["observed"])
            if node_folds is not None
            else InitialFit(
                outcome_out["observed"],
                {code: outcome_out[_design_key(code, level)] for code in counterfactual},
            )
            for level in levels
        }
        if node_folds is not None:
            node_predictions = NodePredictions(
                tests=tuple(test for test, _ in node_folds),
                matrices=tuple(matrix for _, matrix in node_folds),
            )
        if record_arms:
            record_predictions = {
                level: tuple(
                    outcome_out[f"record@{_design_key(arm, level)}"] for arm in record_arms
                )
                for level in levels
            }
        primary = by_level[levels[0]]

        if fold_plug_in_rules:
            rules_by_level = {
                level: np.ascontiguousarray(
                    np.asarray(outcome_companion.pop(_rule_arm_key(level)), dtype=np.int8).T
                )
                for level in levels
            }
            fold_rules = rules_by_level[levels[0]]
            if data.has_intermediate:
                fold_rules_by_level = rules_by_level
        if fold_effect_spread:
            spreads = {
                level: fold_spread(outcome_companion.pop(_rule_effect_key(level)))
                for level in levels
            }
            effect_spread = spreads[levels[0]]
            if data.has_intermediate:
                effect_spread_by_level = spreads

        companion_estimates = None
        if companion is not None:
            counts = np.bincount(np.asarray(folds.assignment), minlength=folds.n_folds)
            companion_estimates = CompanionEstimates(
                data=companion,
                outcome=tuple(
                    InitialFit(
                        outcome_companion["observed"][fold],
                        {
                            arm: outcome_companion[_design_key(arm, levels[0])][fold]
                            for arm in counterfactual
                        },
                    )
                    for fold in range(folds.n_folds)
                ),
                propensity=tuple(
                    Propensity(propensity_companion["g"][fold], arms)
                    for fold in range(folds.n_folds)
                ),
                fold_sizes=tuple(int(count) for count in counts),
            )

    return NuisanceEstimates(
        propensity=propensity,
        outcome=primary,
        record_predictions=record_predictions,
        record_missingness=record_missingness,
        record_intermediate=record_intermediate,
        outcome_by_level=by_level if data.has_intermediate else {},
        scaler=scaler,
        folds=folds,
        missingness=missingness,
        intermediate=intermediate,
        treatment_observation=treatment_observation,
        treatment_covariates=tuple(retained),
        treatment_fits=treatment_fits,
        diagnostics=diagnostics,
        outcome_task=outcome_task,
        density=density,
        policies=policy_set,
        incremental=ipsi_set,
        msm=msm,
        companion=companion_estimates,
        outcome_probes={key: outcome_out[f"probe:{key}"] for key in probes},
        outcome_probes_by_level=(
            {
                level: {key: outcome_out[_probe_key(key, level, levels[0])] for key in probes}
                for level in levels
            }
            if data.has_intermediate and probes and fit_outcome
            else {}
        ),
        fold_plug_in_rules=fold_rules,
        fold_plug_in_rules_by_level=fold_rules_by_level,
        fold_effect_spread=effect_spread,
        fold_effect_spread_by_level=effect_spread_by_level,
        outcome_constant_folds=tuple(sorted({fold for fold in outcome_constant or () if fold})),
        node_predictions=node_predictions,
    )


@dataclass(frozen=True)
class PlannedRole:
    """The counted fits of one nuisance of :func:`fit_nuisances`.

    Parameters
    ----------
    role : str
        The method field whose learner fits it.
    what : str
        The nuisance, in plain words.
    count : Count
        Its fits and candidate fits.
    continuous : bool
        Whether its target is continuous, so no fold of it can take a ``ConstantFit``.
    """

    role: str
    what: str
    count: Any
    continuous: bool


def classifier_branches(data: CausalData, policies: Sequence[object]) -> int:
    """The classifiers per fold of :meth:`PolicySet.evaluate_by_classifier`: one per branch.

    Parameters
    ----------
    data : CausalData
        The prepared data.
    policies : sequence of object
        The policies the classifier route evaluates, tuned caps expanded.

    Returns
    -------
    int
        The number of policy branches.
    """
    from ..interventions.base import _covariate_frame
    from ..interventions.policy import (
        _point_discrete_assignments,
        _vector_setup,
        lazy_frame,
        policy_branches,
    )

    if data.treatment_kind == "vector":
        return len(_vector_setup(tuple(policies), data).owners)
    if data.is_continuous_treatment:
        return sum(len(policy_branches(policy)) for policy in policies)
    frame = lazy_frame(lambda: _covariate_frame(data))
    levels = tuple(data.arm_label(code) for code in data.arm_codes)
    everyone = np.ones(data.n, dtype=bool)
    where = f"treatment {data.treatment_name!r}"
    return sum(
        len(_point_discrete_assignments(policy, data, levels, frame, everyone, where=where))
        for policy in policies
    )


def plan_nuisances(
    data: CausalData,
    *,
    outcome_learner: Learner,
    treatment_learner: Learner,
    missingness_learner: Learner | None,
    intermediate_learner: Learner | None,
    folds: Folds | None,
    screen_treatment: bool = False,
    min_retain: int | None = None,
    has_policies: bool = False,
    policies: Sequence[object] = (),
    classifier_fits: int = 0,
    policy_ratio: str = "density",
    density_bins: int | None = None,
    fit_treatment: bool = True,
    fit_treatment_observation: bool = True,
    fit_missingness: bool = True,
    outcome_by_arm: bool = False,
    fit_outcome: bool = True,
    seed_fixed: bool = True,
    nominal_folds: int | None = None,
    n_jobs: int | None = None,
) -> list[PlannedRole]:
    """The fits :func:`fit_nuisances` makes on these arguments, counted without fitting.

    Mirrors the branches of :func:`fit_nuisances` and runs its checks that precede the
    first learner (the request checks of :func:`refuse_nuisance_request`, declared atoms,
    and with ``n_jobs`` a dose density's bins and memory refusal).  Each role is counted per
    fold with :func:`~cleverly._planned_fits.count_cross_fit`, which applies the constant-fold rule
    where ``fit_nuisances`` passes ``constant_folds``.

    Parameters
    ----------
    data : CausalData
        The prepared data.
    outcome_learner, treatment_learner : Learner
        The resolved learners, as :func:`fit_nuisances` receives them.
    missingness_learner, intermediate_learner : Learner or None
        The resolved learners, or ``None`` where the fit passes none.
    folds : Folds or None
        The outer split, or ``None`` with ``nominal_folds``.
    screen_treatment : bool
        Whether the treatment learner is screened (:func:`outcome_screen`).  The screen
        fits no learner, so the counts do not read it.
    min_retain : int or None
        The screen's floor.
    has_policies : bool
        Whether the fit declares policies.
    policies : sequence of object
        The policies a vector treatment's density route evaluates, as the fit passes them;
        empty when their tuned caps are not fitted yet, which the density's count does
        not read.
    classifier_fits : int
        The classifiers per fold of the classifier ratio route: one per policy branch.
    policy_ratio : str
        ``"density"`` or ``"classifier"``.
    density_bins : int or None
        The bin count of a dose density.
    fit_treatment : bool
        As :func:`fit_nuisances`.
    fit_treatment_observation : bool
        As :func:`fit_nuisances`.
    fit_missingness : bool
        As :func:`fit_nuisances`.
    outcome_by_arm : bool
        As :func:`fit_nuisances`.
    fit_outcome : bool
        As :func:`fit_nuisances`.
    seed_fixed : bool
        As :func:`~cleverly._planned_fits.count_learner`.
    nominal_folds : int or None
        Count every role at this many folds and its nominal counts, with no constant-fold
        skip: a bootstrap replicate's draw.
    n_jobs : int or None
        Parallel workers across the folds, as :func:`fit_nuisances` takes it.  ``None``
        skips a density's memory refusal, for a count of draws the fit makes later.

    Returns
    -------
    list of PlannedRole
        One entry per nuisance the fit makes.
    """
    from .._planned_fits import Count, count_cross_fit, count_nominal
    from ..learners.density import plan_conditional_density
    from ..learners.density_ratio import plan_classifier_ratio

    vector = data.treatment_kind == "vector"
    refuse_nuisance_request(
        data, outcome_by_arm=outcome_by_arm, has_policies=has_policies, fit_treatment=fit_treatment
    )
    groups = data.cluster
    recorded = data.treatment_recorded if data.has_missing_treatment else None
    weights = np.asarray(data.weights, dtype=float)
    out: list[PlannedRole] = []

    def role(
        learner: Learner,
        target: FloatArray,
        *,
        task: Task,
        fit_mask: BoolArray | None = None,
        constant_skip: bool = False,
        times: int = 1,
        screened: bool = False,
    ) -> Count:
        if nominal_folds is not None:
            return count_nominal(
                learner, target, nominal_folds * times, task=task, screened=screened
            )
        assert folds is not None
        return count_cross_fit(
            learner,
            target,
            folds,
            task=task,
            weights=weights,
            fit_mask=fit_mask,
            groups=groups,
            constant_skip=constant_skip,
            seed_fixed=seed_fixed,
            screened=screened,
        )

    # The screen selects columns and fits no learner, so the counts read the bare learner;
    # its price reads every design between the empty screen and the full one.
    del min_retain
    screened = bool(screen_treatment and data.mechanism_covariate_names)
    treatment_model = treatment_learner
    if vector and data.component_atoms and folds is not None:
        check_component_atoms(
            np.asarray(data.treatment_components, dtype=float),
            tuple(
                JointComponent(name, levels)
                for name, levels in zip(data.component_names, data.component_levels, strict=True)
            ),
            data.weights > 0,
            data.component_atoms,
            folds,
            ratio=policy_ratio,
        )
    # The direct Riesz engine fits no dose density or policy ratio (``fit_nuisances``).
    unfitted_dose = (
        not fit_treatment
        and data.is_continuous_treatment
        and not vector
        and has_policies
        and not data.dose_atoms
    )
    if unfitted_dose:
        pass
    elif vector and policy_ratio != "classifier":
        out.extend(
            PlannedRole("treatment_learner", what, count, False)
            for what, count in plan_vector_treatment(
                data,
                treatment_model,
                folds,
                policies=policies,
                density_bins=density_bins,
                seed_fixed=seed_fixed,
                nominal_folds=nominal_folds,
                n_jobs=n_jobs,
            )
        )
    elif vector or (data.is_continuous_treatment and has_policies and policy_ratio == "classifier"):
        if data.dose_atoms and folds is not None and not vector:
            check_declared_atoms(
                data.treatment,
                data.weights > 0,
                data.dose_atoms,
                folds,
                node=data.treatment_name,
            )
        from ..data.validate import component_dose_layout

        dose_columns = (
            component_dose_layout(
                data.component_levels, data.component_names, data.component_atoms
            )[0]
            if vector
            else (0,)
        )
        count = Count()
        for _ in range(classifier_fits):
            count.add(
                plan_classifier_ratio(
                    treatment_model,
                    data.n,
                    folds,
                    groups=groups,
                    seed_fixed=seed_fixed,
                    nominal_folds=nominal_folds,
                    dose_columns=dose_columns,
                )
            )
        out.append(PlannedRole("treatment_learner", "policy ratio classifier", count, False))
    elif data.is_continuous_treatment:
        if data.dose_atoms:
            if folds is not None:
                check_declared_atoms(
                    data.treatment,
                    data.weights > 0,
                    data.dose_atoms,
                    folds,
                    node=data.treatment_name,
                )
            out.extend(
                plan_mixed_density(
                    treatment_model,
                    data,
                    folds,
                    density_bins=density_bins,
                    seed_fixed=seed_fixed,
                    nominal_folds=nominal_folds,
                    n_jobs=n_jobs,
                )
            )
        else:
            out.append(
                PlannedRole(
                    "treatment_learner",
                    "dose density",
                    plan_conditional_density(
                        treatment_model,
                        data.treatment,
                        weights,
                        folds,
                        n_bins=density_bins,
                        groups=groups,
                        seed_fixed=seed_fixed,
                        nominal_folds=nominal_folds,
                        n_covariates=None if n_jobs is None else data.mechanism_covariates.shape[1],
                        n_jobs=1 if n_jobs is None else n_jobs,
                    ),
                    False,
                )
            )
    elif fit_treatment and data.known_treatment is not None and not divides_by_declaration(data):
        out.append(
            PlannedRole(
                "treatment_learner",
                "tilted treatment mechanism",
                role(treatment_model, data.treatment, task="classification", screened=screened),
                False,
            )
        )
    elif fit_treatment and data.known_treatment is not None:
        pass
    elif fit_treatment:
        out.append(
            PlannedRole(
                "treatment_learner",
                "treatment mechanism",
                role(
                    treatment_model,
                    data.treatment,
                    task="classification",
                    fit_mask=recorded,
                    screened=screened,
                ),
                False,
            )
        )
        if has_policies and policy_ratio == "classifier":
            count = Count()
            for _ in range(classifier_fits):
                count.add(
                    plan_classifier_ratio(
                        treatment_model,
                        data.n,
                        folds,
                        groups=groups,
                        seed_fixed=seed_fixed,
                        nominal_folds=nominal_folds,
                    )
                )
            out.append(PlannedRole("treatment_learner", "policy ratio classifier", count, False))

    if recorded is not None and fit_treatment_observation:
        assert missingness_learner is not None
        out.append(
            PlannedRole(
                "missingness_learner",
                "treatment recorded",
                role(missingness_learner, recorded.astype(float), task="classification"),
                False,
            )
        )
    if data.has_missing_outcome and fit_missingness:
        assert missingness_learner is not None
        out.append(
            PlannedRole(
                "missingness_learner",
                "outcome observed",
                role(
                    missingness_learner,
                    data.observed.astype(float),
                    task="classification",
                    fit_mask=recorded,
                ),
                False,
            )
        )
    if data.has_intermediate:
        assert intermediate_learner is not None and data.intermediate is not None
        out.append(
            PlannedRole(
                "intermediate_learner",
                "intermediate mechanism",
                role(intermediate_learner, data.intermediate, task="classification"),
                False,
            )
        )
    if fit_outcome:
        outcome_task: Task = "classification" if data.family == "binomial" else "regression"
        # Only the fit's binary outcome ever takes a ConstantFit, and the scaler is the
        # identity there, so the raw outcome reads the same folds as the scaled one.
        target = np.asarray(data.outcome, dtype=float)
        fit_mask = data.observed if recorded is None else data.observed & recorded
        skip = outcome_task == "classification" and (
            outcome_by_arm or (folds is not None and not folds.is_single)
        )
        if outcome_by_arm:
            treatment = np.asarray(data.treatment, dtype=float)
            count = Count()
            for arm in data.arm_codes:
                count.add(
                    role(
                        outcome_learner,
                        target,
                        task=outcome_task,
                        fit_mask=np.asarray(fit_mask, dtype=bool) & (treatment == arm),
                        constant_skip=skip,
                    )
                )
            what = "outcome regression, one per arm"
        else:
            count = role(
                outcome_learner, target, task=outcome_task, fit_mask=fit_mask, constant_skip=skip
            )
            what = "outcome regression"
        out.append(PlannedRole("outcome_learner", what, count, outcome_task == "regression"))
    return out


def plan_mixed_density(
    learner: Learner,
    data: CausalData,
    folds: Folds | None,
    *,
    density_bins: int | None,
    seed_fixed: bool,
    nominal_folds: int | None,
    n_jobs: int | None = None,
) -> list[PlannedRole]:
    """The fits :func:`fit_mixed_density` makes, counted without fitting.

    The atom classifier per fold, and the continuous density per fold on the rows that hold
    no atom when there are any.

    Parameters
    ----------
    learner : Learner
        The resolved treatment learner.
    data : CausalData
        The prepared data, with declared atoms.
    folds : Folds or None
        The outer split, or ``None`` with ``nominal_folds``.
    density_bins : int or None
        The bin count of the continuous part.
    seed_fixed : bool
        As :func:`~cleverly._planned_fits.count_learner`.
    nominal_folds : int or None
        As :func:`plan_nuisances`.
    n_jobs : int or None
        As :func:`plan_nuisances`.

    Returns
    -------
    list of PlannedRole
        The atom classifier and, when some row holds no atom, the density.
    """
    from .._planned_fits import count_cross_fit, count_nominal
    from ..interventions.policy import _atom_index
    from ..learners.density import plan_conditional_density

    a = np.asarray(data.treatment, dtype=float).reshape(-1)
    index = _atom_index(a, tuple(float(atom) for atom in data.dose_atoms))
    none = positive_rows(data.weights, index < 0)
    label = np.where(index >= 0, index + 1, 0).astype(float)
    if nominal_folds is not None:
        classifier = count_nominal(learner, label, nominal_folds, task="classification")
    else:
        assert folds is not None
        classifier = count_cross_fit(
            learner,
            label,
            folds,
            task="classification",
            weights=np.asarray(data.weights, dtype=float),
            fit_mask=positive_rows(data.weights),
            groups=data.cluster,
            seed_fixed=seed_fixed,
        )
    out = [PlannedRole("treatment_learner", "dose atom classifier", classifier, False)]
    if none.any():
        out.append(
            PlannedRole(
                "treatment_learner",
                "dose density",
                plan_conditional_density(
                    learner,
                    a,
                    np.asarray(data.weights, dtype=float),
                    folds,
                    n_bins=density_bins,
                    groups=data.cluster,
                    fit_mask=none,
                    seed_fixed=seed_fixed,
                    nominal_folds=nominal_folds,
                    n_covariates=None if n_jobs is None else data.mechanism_covariates.shape[1],
                    n_jobs=1 if n_jobs is None else n_jobs,
                ),
                False,
            )
        )
    return out


def _check_companion(data: CausalData, companion: CausalData) -> None:
    """Refuse a companion this function cannot evaluate every nuisance at.

    Named rather than assumed, because each of these is a *silent* wrong answer rather than
    a crash: a companion on a continuous treatment would carry an ``(n, 0)`` mechanism, one
    with a missingness or intermediate model would be missing the factors its clever
    covariate divides by, and one whose covariates are named differently would be predicted
    at a design the model was not fitted on.  All three are already refused by name in
    :class:`~cleverly.DRTMLE`, which is the only caller; this is the second lock, on the
    function that would otherwise return an array for a fit nobody ran.
    """
    if data.is_continuous_treatment or companion.is_continuous_treatment:
        raise CapabilityError(
            "an evaluation companion reads a per-arm mechanism g(a | W), and a continuous "
            "dose has none: its mechanism is a conditional density and evaluating it at "
            "new rows is a different object from predicting a probability.",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative="Fit TMLE on the continuous dose.",
            roadmap="F5",
        )
    if data.has_missing_outcome or data.has_intermediate:
        # F5 keeps the DR-TMLE controlled direct effect, and X50 part (d) holds evaluation=
        # on the composite missing-outcome fit.
        roadmap = "F5" if data.has_intermediate else "X50"
        raise CapabilityError(
            "an evaluation companion is not built for a fit with delta= or intermediate=: "
            "the curve at the companion rows would need the missingness and intermediate "
            "mechanisms there too, and DRTMLE, the only estimator that asks for one, "
            "refuses both by name.",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative="Fit DRTMLE without evaluation=.",
            roadmap=roadmap,
        )
    if tuple(companion.covariate_names) != tuple(data.covariate_names):
        raise ValueError(
            f"the companion carries covariates {list(companion.covariate_names)} and the "
            f"fit was made on {list(data.covariate_names)}; a companion is the fit's own "
            "models evaluated elsewhere, so its design has to be the design they were "
            "fitted on"
        )
    if companion.treatment_covariate_names != data.treatment_covariate_names:
        raise ValueError(
            "the companion's treatment mechanism reads "
            f"{list(companion.mechanism_covariate_names)} and the fit's reads "
            f"{list(data.mechanism_covariate_names)}; a companion is the "
            "fit's own models evaluated elsewhere, so the mechanism has to read the same "
            "covariates"
        )
    if tuple(companion.treatment_levels) != tuple(data.treatment_levels):
        raise ValueError(
            f"the companion's treatment takes levels {list(companion.treatment_levels)} and "
            f"the fit's takes {list(data.treatment_levels)}; the arm codes index every "
            "per-arm array here, so the two must agree"
        )


def _outcome_without_pairs(
    learner: Learner,
    data: CausalData,
    scaled: FloatArray,
    folds: Folds,
    fold: int,
    *,
    task: Task,
    design: Design,
    queries: Mapping[str, Design] | Mapping[str, ArmQuery],
    n_jobs: int,
    constant_folds: list[int] | None,
) -> tuple[dict[str, FloatArray], dict[str, np.ndarray]]:
    """The outcome regressions fitted without ``fold`` and each later fold.

    One model per later fold ``m``, trained on the rows outside both folds, evaluated at fold
    ``m``'s rows and at ``fold``'s own.  :func:`fit_inner_designs` and
    :func:`fit_pair_rules` both loop over it, so each pair of folds is fitted once.

    Parameters
    ----------
    learner : Learner
        The resolved outcome learner.
    data : CausalData
        The prepared data.
    scaled : ndarray
        The outcome on the fitted scale.
    folds : Folds
        The outer split.
    fold : int
        The first fold of every pair.
    task : {"classification", "regression"}
        The outcome learner's task.
    design : Design
        The observed treatment design a pooled regression trains on.
    queries : mapping
        What to predict, by name: a design of every row for a pooled regression, or an
        :class:`ArmQuery` for each name with one regression per arm.
    n_jobs : int
        Parallel jobs of the fold loop.
    constant_folds : list of int or None
        As :func:`cross_fit_companion` takes it.

    Returns
    -------
    tuple of dict
        By name, the ``(n,)`` predictions, filled at the rows of the later folds, and the
        ``(M, n_fold)`` predictions of the ``M`` later folds' models at ``fold``'s rows.
    """
    own = folds.test_index(fold)
    mask = np.asarray(data.observed, dtype=bool) & (np.asarray(folds.assignment) != fold)
    later = tuple(range(fold + 1, folds.n_folds))
    by_arm = isinstance(next(iter(queries.values())), ArmQuery)
    with kept_as(nuisance="outcome", role="outcome_learner"), held_out(fold, folds):
        if by_arm:
            arm_queries = cast("Mapping[str, ArmQuery]", queries)
            predictions, at_own, _ = _fit_outcome_by_arm(
                learner,
                data,
                scaled,
                folds,
                task=task,
                queries=arm_queries,
                fit_mask=mask,
                companion_queries={
                    name: replace(query, arm=query.arm[own])
                    if isinstance(query.arm, np.ndarray)
                    else query
                    for name, query in arm_queries.items()
                },
                n_jobs=n_jobs,
                left_out=fold,
                only=later,
                companion_rows=own,
                constant_folds=constant_folds,
            )
        else:
            row_queries = cast("Mapping[str, Design]", queries)
            predictions, at_own, _ = cross_fit_companion(
                learner,
                design,
                scaled,
                data.weights,
                folds,
                task=task,
                predict_designs=row_queries,
                companion_designs={
                    name: _design_rows(matrix, own) for name, matrix in row_queries.items()
                },
                fit_mask=mask,
                groups=data.cluster,
                clip=(0.0, 1.0),
                n_jobs=n_jobs,
                constant_folds=constant_folds,
                only=later,
                units=design_row_units(data),
            )
    return predictions, at_own


def check_pair_support(data: CausalData, folds: Folds) -> None:
    """Refuse a pair of folds whose complement lacks an arm or an outcome class.

    It reads the rows of positive weight and runs before any learner.

    Parameters
    ----------
    data : CausalData
        The prepared data.
    folds : Folds
        The outer split.

    Raises
    ------
    PairFitError
        For the first such pair.
    """
    assignment = np.asarray(folds.assignment)
    keep = np.asarray(data.weights, dtype=float) > 0.0
    treatment = np.asarray(data.treatment, dtype=float)
    support = [("treatment arm", treatment, tuple(data.arm_codes))]
    if data.family == "binomial":
        support.append(("outcome", np.asarray(data.outcome, dtype=float), (0.0, 1.0)))
    for fold in range(folds.n_folds - 1):
        for other in range(fold + 1, folds.n_folds):
            rows = keep & (assignment != fold) & (assignment != other)
            for what, values, needed in support:
                missing = np.setdiff1d(needed, values[rows])
                if missing.size:
                    value = missing[0] if what == "outcome" else data.arm_label(missing[0])
                    with pair_errors(fold, (other,)):
                        raise DataError(f"the other folds hold no row with {what} {value}.")


def fit_pair_rules(
    data: CausalData,
    folds: Folds,
    scaler: OutcomeScaler,
    *,
    outcome_learner: Learner,
    levels: Sequence[float | None] = (None,),
    outcome_by_arm: bool = False,
    n_jobs: int = 1,
) -> dict[float | None, np.ndarray]:
    r"""The plug-in rule fitted without each pair of folds, at the rows of the two folds.

    The rule of the pair :math:`\{u, v\}` is :math:`\arg\max_a \bar Q_{uv}(a, w)`, with
    :math:`\bar Q_{uv}` fitted on the rows outside both folds, a tie going to the lowest arm
    code (:func:`plug_in_arm`).  One model serves both folds of the pair, so the cost is
    ``V (V - 1) / 2`` more fits of the outcome learner.  With an intermediate the same models
    give the rule at every level.

    Parameters
    ----------
    data : CausalData
        The prepared data.
    folds : Folds
        The outer split, of at least three folds.
    scaler : OutcomeScaler
        The fit's outcome scaler.
    outcome_learner : Learner
        The resolved outcome learner of the split.
    levels : sequence of float or None
        The intermediate levels, or ``(None,)`` without an intermediate.
    outcome_by_arm : bool
        Whether the outcome regression is fitted per arm.
    n_jobs : int
        Parallel jobs per fold loop.

    Returns
    -------
    dict
        By level, ``(n, V)`` ``int8`` arm indices: entry ``[i, u]`` of a row of fold ``v`` is
        the rule fitted without ``u`` and ``v``.  The entries at ``u = v`` are ``-1``: that
        rule is the fold's own.

    Raises
    ------
    PairFitError
        If the rows outside a pair lack an arm or an outcome class, which is checked before
        any learner, or if a pair's fit raises a ``ValueError`` (:func:`pair_errors`).
    """
    if folds.n_folds < 3:
        raise ValueError(f"a rule without two folds needs at least three; got {folds.n_folds}")
    check_pair_support(data, folds)
    arms = data.arm_codes
    names = {(arm, level): _rule_key(arm, level) for level in levels for arm in arms}
    queries: Any = {
        name: ArmQuery(arm, level)
        if outcome_by_arm
        else data.counterfactual_rows(arm, intermediate_value=level)
        for (arm, level), name in names.items()
    }
    design = data.observed_rows(include_intermediate=data.has_intermediate)
    scaled = scaler.scale(data.outcome)
    binomial = data.family == "binomial"
    held = [folds.test_index(fold) for fold in range(folds.n_folds)]
    out = {level: np.full((data.n, folds.n_folds), -1, dtype=np.int8) for level in levels}
    for fold in range(folds.n_folds - 1):
        own = held[fold]
        later = range(fold + 1, folds.n_folds)
        with pair_errors(fold, later):
            predictions, at_own = _outcome_without_pairs(
                outcome_learner,
                data,
                scaled,
                folds,
                fold,
                task="classification" if binomial else "regression",
                design=design,
                queries=queries,
                n_jobs=n_jobs,
                constant_folds=[] if binomial else None,
            )
        for position, other in enumerate(later):
            rows = held[other]
            for level, rules in out.items():
                keys = [names[arm, level] for arm in arms]
                rules[rows, fold] = plug_in_arm([predictions[key][rows] for key in keys])
                rules[own, other] = plug_in_arm([at_own[key][position] for key in keys])
    return out


def fit_inner_designs(
    data: CausalData,
    nuisance: NuisanceEstimates,
    *,
    outcome_learner: Learner,
    treatment_learner: Learner,
    n_jobs: int = 1,
    outcome_by_arm: bool = False,
) -> InnerDesigns:
    r"""Fit the two primary nuisances once per unordered pair of outer folds.

    Slab ``k`` needs, at the rows of each fold ``m != k``, a model fitted on the rows outside
    both folds.  That training set is symmetric in ``k`` and ``m``, so one model serves the
    pair: its predictions at fold ``m`` go to slab ``k``, and its predictions at fold ``k``
    go to slab ``m``.  The pair's model comes from one :func:`cross_fit_companion` run with
    ``fit_mask`` removing fold ``k`` and ``only`` naming the folds ``m > k``; the run
    predicts fold ``m`` as usual and evaluates the same fitted object at fold ``k``'s rows
    as a companion.  At fold ``k``'s own rows slab ``k`` reads the production arrays, because
    removing fold ``k`` from a training set that already excludes it changes nothing.

    Only the treatment mechanism and the outcome regression are refitted, because those are
    the two arrays a reduced regression conditions on and takes residuals of.  A declared
    known mechanism is not refitted: it does not depend on the rows a model saw, so every
    fold's inner mechanism is the declaration itself.  There is no
    missingness or intermediate model here and no shift or incremental set: a
    :class:`~cleverly.DRTMLE` refuses ``intermediate=`` and the other parameter axes by
    name, while its supported ``delta=`` surface requires ``cross_fit=False`` and therefore
    cannot enter this foldwise construction.

    ``outcome_by_arm=True`` fits the leave-two-out outcome regressions per arm
    (``_fit_outcome_by_arm``): each inner model of arm ``a`` trains on the rows of arm
    ``a`` outside the two left-out folds.

    A binary outcome whose rows outside a pair take one value is predicted at that value,
    as a production fold's is (:class:`ConstantFit`).  The mechanism regression keeps its
    refusal: a complement that lacks an arm is a positivity failure, not a constant target.

    **Cost is ``K(K-1)/2`` extra fits of each primary learner**, paid once at the initial
    fit.  Each pair's model trains on the rows the former once-per-ordered-pair loop gave
    both of its fits, sorted the same way, and predicts the same row batches, so a learner
    whose fit is a function of its inputs and its own ``random_state`` returns the same
    arrays bit for bit.  Every refit inside the alternation reuses these arrays, moved by the
    fluctuation that moved the production ones
    (:attr:`~cleverly.fluctuation.iterative.Fluctuation.carried`), so the alternation costs
    what it costs on a pooled fit.
    """
    if data.is_continuous_treatment:
        raise CapabilityError(
            "the foldwise construction reads a per-arm mechanism, and a continuous dose has none.",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative="Fit TMLE on the continuous dose.",
            roadmap="F5",
        )
    folds = nuisance.folds
    if folds.n_folds < 3:
        raise ValueError(
            "the foldwise construction leaves two folds out at a time, so it needs at least "
            f"three; this fit has {folds.n_folds}. Pass n_folds=3 or more, or "
            "reduced_crossfit='pooled'."
        )
    arms = nuisance.arms
    outcome_design = data.observed_rows()
    designs: dict[str, Design] = {"observed": outcome_design}
    for arm in arms:
        designs[f"arm{arm}"] = data.counterfactual_rows(arm)
    scaled = nuisance.scaler.scale(data.outcome)
    assignment = np.asarray(folds.assignment)
    held = [folds.test_index(fold) for fold in range(folds.n_folds)]

    # A tilted mechanism is an estimate that read the declaration, and DRTMLE refuses it
    # before any learner (``KNOWN_SAMPLE_DRTMLE_GUARD_REFUSAL``), so no slab refits one here.
    assert not isinstance(nuisance.propensity, TiltedPropensity)
    known = isinstance(nuisance.propensity, KnownPropensity)
    # Every slab starts as a copy of the production arrays, which are its own-fold values.
    # The pair loop below overwrites every other fold's rows.
    mechanism_slabs = [
        np.array(nuisance.propensity.values, dtype=float) for _ in range(folds.n_folds)
    ]
    outcome_slabs = [
        {
            "observed": np.array(nuisance.outcome.observed, dtype=float),
            **{f"arm{arm}": np.array(nuisance.outcome.arms[arm], dtype=float) for arm in arms},
        }
        for _ in range(folds.n_folds)
    ]
    by_row = _arm_codes_by_row(data, data.treatment)
    # A leave-two-out complement whose binary outcome takes one value predicts it, as the
    # production folds do.  The mechanism regression does not take the rule: a complement
    # without an arm is a positivity failure there, and predicting a probability of one for
    # the other arm would only move the failure into an infinite inverse weight.
    constant: list[int] | None = [] if nuisance.outcome_task == "classification" else None
    for fold in range(folds.n_folds - 1):
        without = assignment != fold
        later = tuple(range(fold + 1, folds.n_folds))
        own = held[fold]
        if not known:
            with kept_as(nuisance="propensity", role="treatment_learner"), held_out(fold, folds):
                mechanism, at_fold, _ = cross_fit_companion(
                    treatment_learner,
                    data.mechanism_covariates,
                    data.treatment,
                    data.weights,
                    folds,
                    task="classification",
                    predict_designs={"g": data.mechanism_covariates},
                    companion_designs={"g": data.mechanism_covariates[own]},
                    fit_mask=without,
                    groups=data.cluster,
                    clip=(0.0, 1.0),
                    classes=arms,
                    n_jobs=n_jobs,
                    only=later,
                    units=design_row_units(data),
                )
            for position, other in enumerate(later):
                mechanism_slabs[fold][held[other]] = mechanism["g"][held[other]]
                mechanism_slabs[other][own] = at_fold["g"][position]
        regression, at_own = _outcome_without_pairs(
            outcome_learner,
            data,
            scaled,
            folds,
            fold,
            task=nuisance.outcome_task,
            design=outcome_design,
            queries=(
                {
                    "observed": ArmQuery(by_row),
                    **{f"arm{arm}": ArmQuery(arm) for arm in arms},
                }
                if outcome_by_arm
                else designs
            ),
            n_jobs=n_jobs,
            constant_folds=constant,
        )
        for position, other in enumerate(later):
            for name, values in regression.items():
                outcome_slabs[fold][name][held[other]] = values[held[other]]
                outcome_slabs[other][name][own] = at_own[name][position]
    propensities = [
        nuisance.propensity if known else Propensity(values, arms) for values in mechanism_slabs
    ]
    outcomes = [
        InitialFit(slab["observed"], {arm: slab[f"arm{arm}"] for arm in arms})
        for slab in outcome_slabs
    ]
    return InnerDesigns(outcome=tuple(outcomes), propensity=tuple(propensities))


def fit_fold_mechanisms(
    data: CausalData,
    nuisance: NuisanceEstimates,
    *,
    treatment_learner: Learner | None,
    missingness_learner: Learner | None,
    n_jobs: int = 1,
) -> FoldMechanisms:
    r"""Refit each mechanism once per unordered pair of outer folds.

    The construction of :func:`fit_inner_designs`, for the mechanisms rather than for the
    treatment mechanism and the outcome regression.  Slab ``k`` needs, at the rows of each
    fold ``m != k``, a model fitted on the rows outside both folds, and that training set is
    symmetric in ``k`` and ``m``.  So one model serves the pair: one
    :func:`cross_fit_companion` run per ``k < K - 1``, with ``fit_mask`` removing fold
    ``k`` and ``only`` naming the folds ``m > k``, predicts fold ``m``'s rows for slab ``k``
    and evaluates the same fitted object at fold ``k``'s rows for slab ``m``.  Entry ``k``
    of each slab is then the design that fold ``k``'s reduced regression trains on: at a row
    of fold ``m != k`` it comes from a model that saw neither fold ``k`` nor that row.  At
    fold ``k``'s own rows entry ``k`` is a copy of the production array, which
    :func:`~cleverly.estimators.reduced._foldwise_column` never reads.

    Why not fold ``k``'s production model evaluated at its own training rows: for an
    adaptive learner those are in-sample predictions, and fold ``k``'s rows are evaluated
    out of sample, so the regression would train and predict at two designs that differ in
    distribution (the covariate shift :func:`~cleverly.estimators.reduced.fit_reduced`
    rejects per-outer-fold designs for).

    A declared known treatment mechanism is not refitted, as in :func:`fit_inner_designs`.
    ``treatment_learner=None`` skips the treatment mechanism (the natural-course key reads
    none).  A mechanism the fit did not estimate gets no slab.

    **Cost is ``K (K - 1) / 2`` further models of each estimated mechanism**, 45 at
    ``K = 10``, paid once at the initial fit.  Each pair's model trains on the rows that the
    former loop over ordered pairs gave both of its fits, in the same order, with the same
    weights and cluster codes, and predicts the same row batches.  So a learner whose fit is
    a function of its inputs and its own ``random_state`` returns the slabs that loop
    returned, bit for bit.  The targeting loop tilts the slabs and refits no mechanism.

    Parameters
    ----------
    data : CausalData
        The prepared data, not a composite view.
    nuisance : NuisanceEstimates
        The production nuisances; its split and arms are reused.
    treatment_learner : Learner or None
        The resolved treatment learner, or ``None``.
    missingness_learner : Learner or None
        The resolved observation learner, or ``None``.
    n_jobs : int
        Parallel jobs per fold loop.

    Returns
    -------
    FoldMechanisms
        The leave-two-folds-out slabs.
    """
    folds = nuisance.folds
    if folds.is_single:
        raise ValueError("leave-two-folds-out mechanisms need an outer split")
    if folds.n_folds < 3:
        raise ValueError(
            "leave-two-folds-out mechanisms leave two folds out at a time, so they need at "
            f"least three folds; this fit has {folds.n_folds}"
        )
    arms = nuisance.arms
    assignment = np.asarray(folds.assignment)
    groups = data.cluster
    recorded = data.treatment_recorded if data.has_missing_treatment else None
    fill = data.arm_codes[0] if recorded is not None else None
    eligible = np.ones(data.n, dtype=bool) if recorded is None else np.asarray(recorded, bool)
    # AdaptiveIPTW refuses a tilted mechanism before any learner
    # (``KNOWN_SAMPLE_ADAPTIVE_IPTW_REFUSAL``), so no slab refits one here.
    assert not isinstance(nuisance.propensity, TiltedPropensity)
    estimated_treatment = (
        treatment_learner is not None
        and nuisance.fits_treatment
        and not isinstance(nuisance.propensity, KnownPropensity)
    )
    held = [folds.test_index(fold) for fold in range(folds.n_folds)]

    def pair_slabs(
        learner: Learner,
        design: FloatArray,
        target: FloatArray,
        production: FloatArray,
        *,
        predict_designs: Mapping[str, Design],
        columns: Callable[[dict[str, FloatArray]], FloatArray],
        fit_mask: BoolArray,
        classes: Sequence[float] | None = None,
    ) -> FloatArray:
        """The ``(K, n, ...)`` slabs of one mechanism, one model per unordered fold pair."""
        slabs = [np.array(production, dtype=float) for _ in range(folds.n_folds)]
        for fold in range(folds.n_folds - 1):
            later = tuple(range(fold + 1, folds.n_folds))
            own = held[fold]
            with held_out(fold, folds):
                scattered, at_own, _ = cross_fit_companion(
                    learner,
                    design,
                    target,
                    data.weights,
                    folds,
                    task="classification",
                    predict_designs=predict_designs,
                    companion_designs={
                        name: _design_rows(matrix, own) for name, matrix in predict_designs.items()
                    },
                    fit_mask=fit_mask & (assignment != fold),
                    groups=groups,
                    clip=(0.0, 1.0),
                    classes=classes,
                    n_jobs=n_jobs,
                    only=later,
                )
            values = columns(scattered)
            for position, other in enumerate(later):
                slabs[fold][held[other]] = values[held[other]]
                slabs[other][own] = columns(
                    {name: stack[position] for name, stack in at_own.items()}
                )
        return np.stack(slabs)

    propensity: FloatArray | None = None
    observation: FloatArray | None = None
    missingness: FloatArray | None = None
    if estimated_treatment:
        assert treatment_learner is not None
        with kept_as(nuisance="propensity", role="treatment_learner"):
            propensity = pair_slabs(
                treatment_learner,
                data.mechanism_covariates,
                data.treatment,
                nuisance.propensity.values,
                predict_designs={"g": data.mechanism_covariates},
                columns=lambda predictions: predictions["g"],
                fit_mask=eligible,
                classes=arms,
            )
    elif isinstance(nuisance.propensity, KnownPropensity):
        propensity = np.stack([nuisance.propensity.values] * folds.n_folds)
    if nuisance.treatment_observation is not None:
        assert missingness_learner is not None and recorded is not None
        with kept_as(nuisance="treatment_observation", role="missingness_learner"):
            observation = pair_slabs(
                missingness_learner,
                data.covariates,
                np.asarray(recorded, dtype=float),
                nuisance.treatment_observation,
                predict_designs={"pi_a": data.covariates},
                columns=lambda predictions: predictions["pi_a"],
                fit_mask=np.ones(data.n, dtype=bool),
            )
    if nuisance.missingness is not None:
        assert missingness_learner is not None
        design = (
            data.missingness_design() if fill is None else data.treatment_design(missing_as=fill)
        )
        with kept_as(nuisance="missingness", role="missingness_learner"):
            missingness = pair_slabs(
                missingness_learner,
                design,
                data.observed.astype(float),
                nuisance.missingness,
                predict_designs=_mechanism_designs(data, arms, None, design),
                columns=lambda predictions: _mechanism_columns(predictions, arms, None),
                fit_mask=eligible,
            )
    return FoldMechanisms(
        propensity=propensity, treatment_observation=observation, missingness=missingness
    )


def plan_vector_treatment(
    data: CausalData,
    learner: Learner,
    folds: Folds | None,
    *,
    policies: Sequence[object],
    density_bins: int | None,
    seed_fixed: bool,
    nominal_folds: int | None,
    n_jobs: int | None = None,
) -> list[tuple[str, Any]]:
    """The fits of a vector treatment's density route, counted without fitting.

    With the policies, :func:`~cleverly.interventions.policy.plan_vector_density` runs their
    checks and counts the chain rule's factors.  Without them (a learner-backed tuned cap
    that the fit resolves first), the factors are counted from the observed treatment
    alone, which is all their count reads.

    Parameters
    ----------
    data : CausalData
        The prepared data, with a vector treatment.
    learner : Learner
        The resolved treatment learner.
    folds : Folds or None
        The outer split, or ``None`` with ``nominal_folds``.
    policies : sequence of object
        The joint policies, or empty.
    density_bins : int or None
        The bin count of each dose.
    seed_fixed : bool
        As :func:`~cleverly._planned_fits.count_learner`.
    nominal_folds : int or None
        As :func:`plan_nuisances`.
    n_jobs : int or None
        As :func:`plan_nuisances`.

    Returns
    -------
    list of tuple
        ``(what, Count)`` per factor.
    """
    from ..interventions.joint_density import (
        NodeLayout,
        joint_density_inputs,
        plan_joint_density,
    )
    from ..interventions.policy import component_atom_layout, plan_vector_density

    if policies:
        return plan_vector_density(
            policies,
            data,
            learner,
            folds,
            n_bins=density_bins,
            seed_fixed=seed_fixed,
            nominal_folds=nominal_folds,
            n_jobs=n_jobs,
        )
    components = tuple(
        JointComponent(name, levels)
        for name, levels in zip(data.component_names, data.component_levels, strict=True)
    )
    layout = NodeLayout(
        components,
        np.asarray(data.treatment_components, dtype=float),
        data.weights > 0,
        lambda extra: None,
        np.asarray(data.mechanism_covariates, dtype=float),
        f"treatment {data.treatment_name!r}",
        component_atom_layout(components, data.component_atoms),
    )
    inputs = joint_density_inputs(layout, (), (), n_bins=density_bins)
    return plan_joint_density(
        layout,
        inputs,
        learner=learner,
        weights=data.weights,
        folds=folds,
        n_bins=density_bins,
        groups=data.cluster,
        seed_fixed=seed_fixed,
        nominal_folds=nominal_folds,
        n_jobs=n_jobs,
    )


def design_row_units(data: Any) -> IntArray | None:
    """Each row's index on a sampling-design fit, else ``None`` (X130 Part D plan, 1.2.7).

    A two-phase, case-control or replicate-weight fit passes it as ``units`` to its role
    fits, so a learner whose ``fit`` names ``units`` (the design share of the learner tools)
    can thin whole design units. Only such a learner reads it.

    Parameters
    ----------
    data : CausalData
        The prepared data.

    Returns
    -------
    ndarray of int or None
        ``arange(n)``, or ``None`` without a design.
    """
    designed = (
        getattr(data, "two_phase", None) is not None
        or getattr(data, "case_control", None) is not None
        or getattr(data, "replicates", None) is not None
    )
    return np.arange(int(data.n), dtype=np.int64) if designed else None
