r"""Doubly-robust nonparametric inference: a TMLE with two extra reduced-regression equations.

.. warning::

   **What this variant ships under is *conditional validity*.**  The default algorithm computes
   what Benkeser et al.'s Theorem 1 derives, and the bivariate option computes van der
   Laan's (2014) Theorem 3 construction armwise (the theorem number as Benkeser et al.
   (2017), Section 3.1, cite it; the journal version was not read here) -- checked against
   the remainder expansions of Benkeser et al. (2017), Appendices A and B, against
   the Gateaux derivative of the parameter, against exact finite-support laws, and against
   the remainder identities -- and the interval it reports is valid **conditional on**
   Theorem 1's conditions.  Those are method-specific rate conditions on estimated functions;
   they are not verifiable from a fit's own output, and in particular **numerical score
   convergence does not verify them**.  With one nuisance wrong, adequate fits are not enough:
   the remainder keeps a conditioning term that is linear in the consistent nuisance's error,
   and the contract (``theorem.md``, "The conditioning terms are linear in one error") lists
   the cases where the interval holds.  The contract is under
   ``docs/technical-reference/dr-tmle/``
   in full; three things a caller's numbers depend on are here.

   1. **Solved score equations validate targeting, not nuisance adequacy**, and this is the
      one that is easy to get backwards.  A fit with badly wrong reduced regressions returns
      a ``psi``, an ``se`` and an interval formatted exactly like a good one, with every
      score green.  ``tests/unit/test_oracle_reductions.py`` is the evidence rather than the
      caveat: with **exact** reductions the estimator recovers the truth despite misspecified
      primary nuisances on a law where the estimated nuisances separate every cell.  On a
      continuous law the exact reduction conditions on less than ``W``, and a conditioning
      term can remain.  With **wrong** reductions the estimate moves while every score
      equation still passes.  Inspect the reduced fits themselves --
      ``result.extra["drtmle"].diagnostics``, keyed ``"qr"``, ``"gr1"``, ``"gr2"`` on the
      univariate reduction, ``"qr"``, ``"gr1"`` on the bivariate reduction, and
      ``"gamma_a"``, ``"gamma_m"``, ``"r_a"``, ``"r_m"``, ``"e"`` on the missing-outcome one.
   2. **With one nuisance wrong, the interval holds only in listed cases.**  An archived
      study (6,000 fits, two seed batches) measured the plain interval at ``0.532``/``0.472``
      against this estimator's ``0.844``/``0.848`` at ``n = 2,400``, and ``0.880`` at best.
      The reported ``se`` ran about 10% short in ``q-drift`` and about 16% *long* in
      ``g-drift``.  A committed probe (``reviews/rm40/drift_attribution.py``) found that the
      conditioning term at the mean fit does not account for that shortfall, which stays
      unattributed.  With
      the outcome regression wrong the interval is valid for a declared known mechanism,
      and conservative for a correctly specified parametric mechanism.  It is valid where
      the mechanism estimate keeps the level sets of the truth or where the law makes the
      term vanish, which no fit can check.  For a data-adaptive learner it is not
      established.  ``theorem.md`` gives the case table.
   3. **The alternation is not guaranteed to converge, though it mostly does.**
      Equation (10)'s covariate becomes small on exactly the fits anybody wants -- see
      :func:`~cleverly.estimators.targeting.solve_with_reduction` -- so a draw can exit at
      the outer cap or an inner solve can stop at working precision. A cap exit whose
      closing pass misses the tolerance reports ``failure="max_iter_reached"`` and raises a
      :class:`~cleverly.exceptions.ConvergenceWarning`. The original 96-fit
      sweep had cross-fitting disabled and therefore did not cover the shipped 10-fold
      default. A fixed-seed default-path check observed numerical difficulty in 3 of 46
      rounds at ``n=200``, 2 of 16 at ``n=1000``, and none of 8 at ``n=3000``; every final
      score check passed. No argument here *proves* the iterates approach a common zero,
      which is why ``validate()`` warns on those rounds even when the score verdict passes.

   Two things that were open and are closed, kept because both are the kind of defect that
   returns.  The **sign** of the mechanism correction is the appendices' orientation and not
   the §3.1 display's -- nothing reporting a point estimate could have caught a flip, since
   all three empirical means are driven to zero and what it moves is the variance;
   ``tests/unit/test_theorem_drtmle.py`` pins it at a **nonzero** :math:`Q_r`, which is the
   only place a sign is visible.  And the reported curve is **centred where the mechanism
   truncation binds**: equation (9) is solved at the truncated tilt, which is the expression
   the curve carries (:func:`~cleverly.fluctuation.mechanism.solve_bounded_mechanism`), so a
   fit whose bound never binds is bit for bit what it was, and one whose bound does binds
   holds every state identity at ``1e-17``.

   **The instrument that found the second stays**, and is why that fix is checkable rather
   than asserted: :func:`~cleverly.validation.drtmle.correction_check` recomputes each arm's
   :math:`P_n[w D^*_g]` and :math:`P_n[w D^*_Q]` from the exact returned state and reports the
   residual against the score the targeting step recorded, per arm and per equation, on every
   doubly-robust fit.  No threshold in it was loosened to make those rows pass.

Subject to the method's remaining regularity conditions, an interval is valid when the
second-order remainder is negligible.  For a plain TMLE, the absolute remainder has a
constant-times-product bound on the nuisance errors under positivity.  That bound explains
why the *point estimate* is doubly robust; but the interval needs
:math:`\sqrt n R_2 \to 0`, and with one factor not shrinking :math:`R_2` is first order in
the other.  So **`TMLE` is doubly robust for consistency and singly robust for inference**.
This class removes the part of that remainder that is a function of the consistent nuisance.
The rest closes only in the cases the contract lists.

It does it by solving two further score equations (van der Laan 2014; Benkeser, Carone,
van der Laan & Gilbert 2017; Benkeser & Hejazi 2023), built from *reduced-dimension*
regressions of each nuisance's residual on the other:

.. math::

    (9)  \quad & P_n[\, Q_r(a, W)/g^*(a|W)\,\{1_a - g^*(a|W)\}\,] = 0 \\
    (10) \quad & P_n[\, 1_a\,g_{r,2}(a|W)/g_{r,1}(a|W)\,\{Y - \bar Q^*(a, W)\}\,] = 0

Those are the default univariate equations.  The bivariate alternative replaces the
two reduced mechanisms by :math:`g_r=P(A=a\mid\hat{\bar Q}_a,\hat g_a)` and equation (10)'s
covariate by :math:`1_a(g_r-g)/(g g_r)`, separately for every discrete arm.
:mod:`cleverly.estimators.reduced` fits them and
:func:`~cleverly.estimators.targeting.solve_with_reduction` solves the three equations
together.

**What this is not.**  It is not a better point estimate.  The extra fluctuations update
:math:`\hat{\bar Q}`, :math:`\hat g`, or both, so :math:`\hat\Psi` differs from a plain TMLE's in
finite samples.  The interval is valid when both nuisances are consistent at the product rates,
under the reduced regressions' own rate and solve conditions.  With one nuisance inconsistent,
the extra equations remove the part of the first-order remainder that is a function of the
consistent nuisance; the rest can stay first order.  The one-wrong interval is valid for a declared
known mechanism and conservative for a correctly specified parametric mechanism; for a
data-adaptive learner it is not established.  With the mechanism wrong, it is not established
even for a correctly specified parametric outcome regression.

**And it is not the efficient one.**  Under misspecification the canonical gradient at
:math:`P_0` is still :math:`D^*`.  What the three equations leave is
:math:`D = D^* - D^*_Q - D^*_g`, the *estimator's* asymptotic influence function at the
nuisance limits, and the estimator is generally **not efficient** there -- so the interval is
not a narrower one, and its validity with one wrong nuisance is limited to the listed cases.
When both nuisances are consistent, the corrections converge to zero and the curve approaches
the ordinary efficient curve.  At the true nuisance functions, they vanish row by row.  On one
draw the corrected standard error can be the smaller of the two; that is a fact about the
draw and not a general narrowing.  A doubly-robust fit's ``score_check`` says so in its own
verdict rather than signing the fit off as having solved the efficient score equation.

**What it costs.** Three reduced-family fits per arm per round for the univariate reduction,
or two for the bivariate reduction, plus a mechanism fluctuation. Each family is fitted once,
at the nuisance vintage its next equation consumes; the former implementation fitted every
family at both refit sites and discarded or overwrote half the work. A truncation curve or
an MNAR sweep on a
``DRTMLE`` result therefore costs about a fit per point rather than a fraction of one:
``retarget`` here is no longer arithmetic on cached arrays, which is the one contract this
variant breaks and the reason it is a class of its own rather than a keyword.

Scope follows the vetted R implementation for arbitrary discrete treatment levels with either
complete-outcome reduction, on the ``mean`` group.  The multi-arm bivariate construction is the
pinned implementation's armwise extension of van der Laan's binary theorem, not a claim that the
theorem itself was stated for multiple arms.  It also includes Díaz & van der
Laan (2017)'s randomized-trial construction for MAR outcomes, without cross-fitting;
there five reductions and separate treatment, observation and outcome tilts replace the
complete-data pair.  The paper states one arm indicator at a time; above two arms the fit
applies it to each indicator ``1{A = a}`` and stacks the per-arm estimators, with no
fluctuation parameter shared across arms.

An **observational** missing outcome (``delta=`` without ``randomized=``) and a declared
missing treatment (``treatment_delta=``) take the composite-indicator construction of
:mod:`cleverly.estimators.composite`.  For arm ``a`` it targets
:math:`C_a = \Delta_A \Delta 1\{A = a\}` with the complete-data reductions above, which is
Theorem 1 applied to :math:`(W, C_a, C_a Y)`, armwise at every arm count.  It is in sample,
for the arm means and their contrasts, at every guard and reduction, with fixed weights and
clusters.  Continuous treatment and other target groups remain refused by name.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from .._inference_status import InferenceStatus, precedent_status
from .._planned_fits import Count, FitCounter, PlanBuilder, PlanItem
from .._summary._learners import learner_name
from .._support import Preflight
from .._typing import BoolArray, FloatArray, Learner
from ..data.causal_data import CausalData
from ..data.known_mechanism import (
    KNOWN_EVALUATION_REFUSAL,
    KNOWN_SAMPLE_DRTMLE_EVALUATION_REFUSAL,
    KNOWN_SAMPLE_DRTMLE_GUARD_REFUSAL,
    divides_by_declaration,
    known_score_engine_refusal,
)
from ..exceptions import (
    CapabilityError,
    CleverlyError,
    DataError,
    MethodConfigurationError,
    Refusal,
    RefusalReason,
    _WeightlessArmError,
)
from ..learners._fitting import Task, estimator_type
from ..learners.crossfit import Folds
from ..learners.library import _validate_learner
from ..learners.super_learner import SuperLearnerDiagnostics
from ..utils.bounds import OutcomeScaler
from ..utils.frames import as_frame
from ._nuisance import NuisanceEstimates, fit_inner_designs, screened_learner
from ._strata import refuse_untrainable_leave_two_out, refuse_untrainable_stratum_folds
from .base import MEAN_GROUP_ESTIMANDS, TMLEConfig, resolve_estimands
from .composite import (
    COMPOSITE_EVALUATION_REFUSAL,
    composite_state,
    composite_view,
    missing_data_route,
    unidentified_targets,
)
from .ctmle import CTMLE
from .reduced import (
    REDUCED_CROSSFITS,
    REDUCTIONS,
    MissingOutcomeReducedSet,
    ReducedFamily,
    ReducedSet,
    fit_missing_outcome_reduced,
    fit_reduced,
    refuse_unsupported,
)
from .targeting import (
    DEFAULT_MAX_OUTER,
    ONE_STEP_CARRY_COST,
    ONE_STEP_FOLDWISE_REFUSAL,
    ReductionOrder,
    ReductionSpec,
)
from .tmle import TMLE

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._summary import Detail, Summary

__all__ = [
    "DRTMLE",
    "PROJECTION_BIVARIATE_REFUSAL",
    "PROJECTION_MISSING_REFUSAL",
    "PROJECTION_ONE_STEP_REFUSAL",
    "PROJECTION_RATIO_REFUSAL",
    "PROJECTION_STRATA_REFUSAL",
    "ReducedFit",
    "projection_data_refusal",
    "projection_refusal",
]

#: Why DRTMLE refuses a controlled direct effect; the method listing gives the same reason.
_INTERMEDIATE_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "DRTMLE and intermediate= are not combined. Equations (9) and (10) are stated "
    "without a controlled intermediate; its mechanism factor would sit inside "
    "the reduced regressions' own definitions, not merely in the clever "
    "covariate, and no theorem read here says what it is.",
    alternative="Fit a plain TMLE, which is derived there.",
    roadmap="F5",
)

#: The two source-defined routes through a round. ``"drtmle"`` is the canonical R
#: package's round order and the default; ``"benkeser"`` is the published six-step recursion.
#: The theorem's exit is a fixed point rather than a route, so the update-order comparison
#: measures whether the two reach the same returned collection.
UPDATE_ORDERS = ("drtmle", "benkeser")

#: The two guards, in ``drtmle``'s vocabulary.  **Crossed**, and the commonest thing to
#: transcribe backwards: ``"Q"`` guards against a misspecified *outcome regression* and adds
#: equation (9), which fluctuates ``g``; ``"g"`` guards against a misspecified *mechanism*
#: and adds equation (10), which fluctuates ``Qbar``.  The keyword names the nuisance you are
#: worried about, not the one the equation moves.
GUARDS = ("Q", "g")


@dataclass(frozen=True)
class ReducedFit:
    """What the reduced-dimension regressions were, reported under ``result.extra["drtmle"]``.

    Attributes
    ----------
    guard:
        Which extra equations the fit solved.  Empty means none, and such a fit *is* a plain
        TMLE -- it carries no reduced regressions at all rather than carrying them and
        declining to use them, which is what makes it bit-for-bit the ordinary estimator.
    guard_in_force : tuple of str
        The fitted guard. Declared projection probabilities remove the mechanism guard.
    arm_decision : _ArmDecision or None
        Construction and width readings for a complete arm request.
    declared_projection : bool
        Whether the projection uses declared probabilities.
    reduction:
        The construction that was actually fitted, read off the reduced set rather than off
        the constructor argument so the two cannot drift: ``"univariate"`` for Benkeser et
        al.'s three regressions and ``drtmle``'s own default, ``"bivariate"`` for van der
        Laan's joint reduced probability, and ``"missing_outcome"`` for Díaz & van der
        Laan's five.  ``guard=()`` fits none and reports the setting asked for, there being
        no fit to report instead.
    g_bounds:
        The truncation :math:`g_{r,2}`'s target was formed at, which is fixed at fit time --
        see :func:`~cleverly.estimators.reduced.fit_reduced`.  On record because a reader of
        a truncation curve needs to know which parts of the sweep reached these arrays.
    missingness_bound:
        The truncation :math:`\\gamma_\\Delta` and :math:`g_{r,\\Delta}`'s targets were formed
        at, for the same reason ``g_bounds`` is recorded -- a missing-outcome fit forms two
        of its five reductions at *this* bound and not at ``g_bounds``, so a reader with
        only the latter cannot say which sweep reached them.  ``None`` where no reduction
        was formed at it.
    diagnostics:
        Super Learner diagnostics per regression.  Keyed ``"qr"``, ``"gr1"`` and ``"gr2"``
        on the univariate reduction, ``"qr"`` and ``"gr1"`` on the bivariate one, and
        ``"gamma_a"``, ``"gamma_m"``, ``"r_a"``, ``"r_m"`` and ``"e"`` on the missing-outcome
        one -- the constructions do not fit the same regressions, so they cannot report under
        the same names.  With baseline strata each regression is fitted inside each stratum,
        so every call records its entries stratum by stratum, in the stratum code order that
        ``CausalData.stratum_label`` names.
    missing_data:
        The construction the fit ran, as
        :func:`~cleverly.estimators.composite.missing_data_route` names it.  On
        ``"composite"`` the reductions are the complete-data ones on the composite
        indicator, and ``g_bounds`` is the composite mechanism's bounds.
    reduced_crossfit:
        Where each fold's reduced regressions trained.  ``"foldwise"`` on the fold's own
        slab, ``"pooled"`` on the other folds' production designs (R ``drtmle``'s
        ``cvFolds`` construction), and ``"in_sample"`` on an in-sample fit or one that
        fitted no reduced regression.
    """

    guard: tuple[str, ...]
    guard_in_force: tuple[str, ...] = field(kw_only=True)
    arm_decision: _ArmDecision | None = field(default=None, kw_only=True)
    declared_projection: bool = field(kw_only=True, default=False)
    reduction: str
    g_bounds: tuple[float, float]
    diagnostics: dict[str, list[SuperLearnerDiagnostics]] = field(default_factory=dict)
    missingness_bound: float | None = None
    missing_data: str = "complete"
    reduced_crossfit: str = "in_sample"

    def describe(self) -> str:
        """Return the line that :meth:`~cleverly.TMLEResult.summary` prints for this fit.

        Returns
        -------
        str
            The method, the guard, the fitted reduction and, on a cross-fitted fit, where
            the reduced regressions trained. An empty guard fits no reduced regression, so
            its line names no reduction.
        """
        if self.arm_decision is not None and self.arm_decision.notice:
            return self.arm_decision.notice
        if self.guard != self.guard_in_force:
            return (
                f"DR-TMLE: guard {self.guard}, in force {self.guard_in_force}. "
                "Declared probabilities leave out equation (10)."
            )
        if not self.guard:
            return (
                "DR-TMLE: empty guard, so no reduced regression was fitted and the estimate "
                "is the ordinary TMLE"
            )
        line = f"DR-TMLE: guard {', '.join(self.guard)}; {self.reduction} reduction"
        if self.reduced_crossfit != "in_sample":
            line += f"; {self.reduced_crossfit} reduced regressions"
        if self.missing_data == "composite":
            line += "; composite indicator Delta_A * Delta * 1{A = a}"
        return line

    def summary(self, *, detail: Detail = "short") -> Summary:
        """A printable report of the extra regressions, like a statsmodels summary.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds a Settings section.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text, with the parts as data.
        """
        from .._summary import check_detail
        from ._method_summary import reduced_summary

        return reduced_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._method_summary import reduced_repr

        return reduced_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    @staticmethod
    def evaluation(result: Any) -> Any:
        """The targeted companion of a fitted result, or ``None`` if it declared none.

        A one-line accessor rather than a field, because the companion is not known until
        the alternation has finished and this object is built before it: it lives on
        :attr:`~cleverly.estimators.targeting.ReductionFluctuation.evaluation`, which is
        where every other array the alternation produced lives, and reading it off the
        fluctuation is what keeps one copy of it.
        """
        fluctuation = result._repeats[0].fluctuations.get("mean")
        reduction = getattr(fluctuation, "reduction", None)
        return None if reduction is None else reduction.evaluation


#: R-dr-ratio of the P1 PR 3 plan: the log ratio has no weighted reductions.
PROJECTION_RATIO_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "DRTMLE fits a projection on the difference scale only. A log-ratio coefficient weights "
    "the arm regressions by expit(phi(V)'beta), which moves with the coefficients, so its "
    "reduced regressions would regress on a target the fit changes, and no derivation here "
    "covers that.",
    alternative="Fit scale='difference' with method='drtmle', or the log ratio with method='tmle'.",
    roadmap="F5",
)

#: R-dr-bivariate.
PROJECTION_BIVARIATE_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "DRTMLE fits a projection with reduction='univariate' only. The bivariate reduction "
    "conditions on (Qbar, g), and no derivation here says what it must condition on when each "
    "basis term weights the target.",
    alternative="Use reduction='univariate'.",
    roadmap="F5",
)

#: R-dr-missing.
PROJECTION_MISSING_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "DRTMLE fits a projection on complete outcomes and treatments only. The randomized "
    "missing-outcome and composite routes would need one block of reduced regressions per "
    "basis term over the response or composite mechanism, and none is built.",
    alternative=(
        "Fit method='tmle' with model=: missing outcomes in sample or cross-fitted, a missing "
        "treatment in sample."
    ),
    roadmap="X62",
)

#: R-dr-strata.
PROJECTION_STRATA_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "DRTMLE fits a projection without strata=. The stratified projection fluctuation has no "
    "reduced regressions per stratum and basis term.",
    alternative="Fit method='tmle' with strata=, or add the stratum to the basis as a modifier.",
    roadmap="X62",
)

#: R-dr-one-step.
PROJECTION_ONE_STEP_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "DRTMLE fits a projection with iterative targeting and no evaluation companion. The "
    "one-step update and the companion carry one scalar per arm, and the projection needs one "
    "per arm and basis term.",
    alternative="Use targeting='iterative' and drop evaluation=.",
    roadmap="X62",
)


def projection_data_refusal(scale: str, data: Any) -> Refusal | None:
    """The refusal of a DRTMLE projection that the scale and the data decide, or ``None``.

    R-dr-ratio on the log ratio, then R-dr-missing and R-dr-strata (P1 PR 3 plan, 1.5).  The
    study's availability rule reads these, because it knows the estimand and the data but not
    the method's options.

    Parameters
    ----------
    scale : str
        The contrast's scale.
    data : CausalData or None
        The data, or ``None`` when only the scale is known.

    Returns
    -------
    Refusal or None
        The first refusal, or ``None``.
    """
    if scale != "difference":
        return PROJECTION_RATIO_REFUSAL
    if data is None:
        return None
    if bool(getattr(data, "has_missing_outcome", False)) or bool(
        getattr(data, "has_missing_treatment", False)
    ):
        return PROJECTION_MISSING_REFUSAL
    if bool(getattr(data, "has_strata", False)):
        return PROJECTION_STRATA_REFUSAL
    return None


def projection_refusal(estimator: Any, data: Any) -> Refusal | None:
    """The refusal a DRTMLE fit of a conditional contrast's projection meets, or ``None``.

    In the plan's order: R-dr-ratio, R-dr-bivariate, R-dr-missing, R-dr-strata and
    R-dr-one-step, each before any learner.

    Parameters
    ----------
    estimator : DRTMLE
        The estimator; its projection, ``reduction``, ``targeting`` and ``evaluation`` are read.
    data : CausalData
        The prepared data.

    Returns
    -------
    Refusal or None
        The first refusal, or ``None`` for an admitted fit.
    """
    scale = str(estimator.effect_modification.scale)
    if scale != "difference":
        return PROJECTION_RATIO_REFUSAL
    if estimator.reduction != "univariate":
        return PROJECTION_BIVARIATE_REFUSAL
    refusal = projection_data_refusal(scale, data)
    if refusal is not None:
        return refusal
    if estimator.targeting == "one_step" or estimator.evaluation is not None:
        return PROJECTION_ONE_STEP_REFUSAL
    return None


def drtmle_axis_refusal(keyword: str) -> Refusal:
    """Why DRTMLE refuses a parameter axis other than the static arms.

    Parameters
    ----------
    keyword : str
        The declared axis keyword, such as ``"policies"``.

    Returns
    -------
    Refusal
        An :attr:`~cleverly._refusal.RefusalReason.IMPLEMENTATION_GAP` record that names the
        roadmap row of the axis.
    """
    if keyword in ("interventions", "msm"):
        open_row = "X50"
        status = (
            "The indicator reduction for a regime and the projection of the arm "
            "or regime means follow from that theorem, but they are not "
            "implemented (docs/roadmap.md X50)."
        )
    else:
        open_row = "F5"
        status = "No theorem read here says what its reductions would be (docs/roadmap.md F5)."
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"DRTMLE and {keyword}= are not combined. The reduced-dimension "
        "regressions are derived for counterfactual means under a static "
        f"treatment, and {keyword}= is a different score equation. {status}",
        alternative="Fit a plain TMLE, which is derived there.",
        roadmap=open_row,
    )


def _missing_crossfit(data: CausalData, cross_fit: bool) -> bool:
    """Decide the refusal of cross-fitted DR-TMLE with missing outcomes."""
    return data.has_missing_outcome and cross_fit


def _uses_foldwise(guard: object, cross_fit: bool, reduced_crossfit: str) -> bool:
    """Identify the reduced regressions subject to the leave-two-out refusal."""
    return bool(guard) and cross_fit and reduced_crossfit == "foldwise"


@dataclass(frozen=True)
class _ArmDecision:
    """Requested and effective construction for a joint complete arm fit."""

    scope: str
    declared: bool
    requested: tuple[str, ...]
    effective: tuple[str, ...]
    reduction: str
    cross_fit: bool
    reduced_crossfit: str
    readings: tuple[tuple[ReducedFamily, int | None, bool], ...]

    @property
    def fallback(self) -> bool:
        return self.requested != self.effective

    @property
    def notice(self) -> str | None:
        slots = ", ".join(name for name, _, passed in self.readings if not passed)
        if not slots:
            return None
        prefix = f"Flexible reduced regressions ({slots}). "
        if self.fallback:
            return prefix + (
                f"Requested guard={self.requested}, effective guard=(). "
                "Ordinary TMLE uses the declared treatment probabilities. "
                "Its interval requires a correct declaration and the usual inference conditions."
            )
        return prefix + (
            f"Requested and effective guard={self.requested}. "
            "The guarded interval, when shown, may be too short."
        )


def _read_reduction(learner: Any, p: int) -> tuple[int | None, bool]:
    """Count coefficients including a reserved intercept before any training."""
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline

    from .._design_width import design_columns
    from .._support import donsker
    from ..learners import SuperLearner

    try:
        if not donsker(learner):
            return None, False
        leaf = learner
        transforms = []
        while type(leaf) is Pipeline:
            transforms.extend(leaf.steps[:-1])
            leaf = leaf.steps[-1][1]
        if isinstance(leaf, (tuple, SuperLearner)):
            return None, False
        cls = type(leaf)
        marker = getattr(cls, "cleverly_learner_family", None)
        if marker in ("parametric", "donsker"):
            if not {"cleverly_learner_family", "cleverly_design_columns"} <= vars(cls).keys():
                return None, False
            # The shared reader accepts integer-valued floats. Check the stricter
            # declaration contract at the input to the final estimator.
            if transforms:
                prefix = Pipeline([*transforms, ("width", LinearRegression())])
                p_in = design_columns(prefix, p, 0, indicators=False).total
            else:
                p_in = p
            count = leaf.cleverly_design_columns(p_in)
            if type(count) is not int or count < 0:
                return None, False
        width = design_columns(learner, p, 0, indicators=False)
        if width.lower_bound or (marker in ("parametric", "donsker") and width.total != count):
            return None, False
        return 1 + width.total, 1 + width.total <= 4
    except Exception:
        # User declarations and pipeline steps can fail even before fitting.
        return None, False


class DRTMLE(TMLE):
    r"""TMLE with the doubly-robust inference corrections, for a discrete point treatment.

    The interval needs both the outcome model and the treatment, missingness or censoring
    model to be close to right. With all mechanisms known, the outcome model can be wrong.
    A known treatment probability alone leaves any missingness model to estimate.

    Reports treatment-specific means and reference-arm contrasts -- a different estimator behind
    the same parameters, exactly as :class:`~cleverly.CTMLE` is -- with an influence curve
    whose interval is valid under Theorem 1's conditions.  With one wrong nuisance it is valid
    for a known mechanism, conservative for a correctly specified parametric mechanism, and
    not established for a data-adaptive learner.  With the mechanism wrong, it is not established
    even for a correctly specified parametric outcome regression.

    **Read the module docstring's warning before using this in anger**, and
    ``docs/technical-reference/dr-tmle/`` carries the contract in full.  The curve it
    reports began as an *equation* read off the R package rather than as one derived
    here -- that is its *provenance*, and its *evidence* is that
    it has since been checked against Theorem 1's appendices and against the Gateaux
    derivative of the parameter, and agrees with both.  The registered canonical DR-TMLE study
    separately compares its binary complete-data numbers with the pinned R package under the
    paper's nuisance-correctness regimes; that bounded comparison is not the derivation.  A
    controlled archived study measured higher coverage than a plain TMLE's interval, and
    nominal coverage nowhere; that shortfall is not attributed, and the conditioning term at the
    mean fit does not account for it (``reviews/rm40/drift_attribution.py``).  The interval is
    offered as valid *conditionally* on nuisance conditions a fit cannot check for itself.

    Every :class:`~cleverly.TMLE` keyword is accepted and behaves identically except the
    ones listed under *Notes*, which are refused rather than approximated.

    Parameters
    ----------
    guard:
        Which extra score equations to solve, in ``drtmle``'s vocabulary and **crossed** the
        way that package crosses it -- see :data:`GUARDS`.  Both by default.  An empty guard
        fits no reduced regressions and is a plain TMLE, bit for bit.

        For complete arm means, foldwise cross-fitting keeps the requested guard.
        In sample or with pooled cross-fitting, every trained reduction must have
        a Donsker reading and at most four coefficients including an intercept.
        Otherwise a fit dividing by declared probabilities warns and uses ordinary
        TMLE. Its interval needs a correct declaration and the usual inference
        conditions. With estimated probabilities the fit warns and keeps the guarded
        estimate. Its interval may be too short. For example, a
        scalar cubic meets the width limit and a five-piece step function exceeds it.
        A two-arm fit needs explicit targets such as ``estimands=("ate",)``, since
        the default includes ATT and ATC.

        With declared probabilities a difference projection leaves out equation (10).
        The outcome guard subtracts a correction after ordinary targeting. A wrong
        declaration goes unrepaired. With estimated probabilities a guarded projection
        fits each requested equation in one pass and withholds its interval. Leave
        ``update_order`` and ``max_outer`` at their defaults on guarded projections.

        Missing-outcome fits require both guards because Díaz & van der Laan's algorithm
        targets all three correction blocks together; partial guards are refused there.

        For guarded arm means it selects the corrections the curve subtracts, one per equation
        solved, so ``guard=("g",)`` reports :math:`D = D^* - D^*_Q` and the score check's
        verdict names that curve.  The other equation's correction is still recomputed and
        reported, held to no threshold, because it is what says what the guard did not buy.
        Subtracting both regardless of the guard is a correctness defect.
    reduction:
        ``"univariate"`` (default) is Benkeser et al. (2017)'s three univariate regressions.
        ``"bivariate"`` -- van der Laan (2014)'s original single bivariate reduced mechanism
        -- fits :math:`P(A=a\mid\hat{\bar Q}(a,W),\hat g(a\mid W))` and uses its distinct
        outcome-drift score, as in the pinned canonical R package.  It is available for discrete
        complete-outcome fits; univariate remains the default.
    update_order:
        On complete-outcome fits, which route a round of the alternation takes,
        ``"drtmle"`` (default) or
        ``"benkeser"``.  **A diagnostic keyword rather than a tuning one**, and the reason is
        the update-order question: the 2016 working paper's step 7 states
        its own termination as the three empirical means being approximately zero, so its
        six-step order is one route to a fixed point rather than something Theorem 1
        assumes about the collection returned. Missing-outcome fits always use their
        dedicated published cycle. ``"benkeser"`` implements the complete-data order beside
        R ``drtmle``'s -- equation (8), then :math:`g_{r,1}` and :math:`g_{r,2}` at the
        **once-updated** outcome regression, then equation (10), then :math:`Q_r` at the
        **twice-updated** one, then equation (9) -- so that *whether the two reach the same
        fixed point on real data* is something a sweep measures rather than something a
        document asserts.  Both share the stopping rule, the stall test and the closing
        pass, deliberately: what is in question is the route.

        Two cautions carry over from ``docs/technical-reference/dr-tmle/targeting.md``.
        Compare the **scores and the estimates**,
        never the fluctuation coefficients: the submodels a round passes through differ, so
        an ``epsilon`` from one is not an ``epsilon`` from the other.  And compare the two at
        the **same nuisances** -- the same data, the same ``random_state`` -- since the
        initial fits are all either route has in common.
    reduced_crossfit:
        Where fold ``k``'s reduced regressions train on a cross-fitted fit.
        ``"foldwise"`` (default) trains them on slab ``k``: leave-two-out primary arrays
        at the other folds' rows, tilted along slab ``k``'s own covariates at the pooled
        ``epsilon``.  Given the ``epsilon`` history, no array in the slab outside fold ``k``
        depends on fold ``k``'s data.  ``"pooled"`` trains them on
        the other folds' production arrays, which is R ``drtmle``'s ``cvFolds``
        construction: fold ``k``'s data reach its own reduced regressions through those
        rows (X83 measured +0.23 SD of ATE bias against foldwise at n = 2,000).
        ``docs/technical-reference/dr-tmle/targeting.md`` gives the argument.

        Foldwise is refused below ``n_folds=3`` and with ``targeting="one_step"``.  It
        costs ``K(K-1)/2`` extra fits of each primary learner, paid once.  A saved
        foldwise result carries ``K`` slabs.  In sample there is one fold, so both
        settings run the same path.
    evaluation:
        An independent draw -- a dataframe or a prepared
        :class:`~cleverly.data.CausalData` -- at which this fit's nuisances are **also**
        evaluated, one copy per outer fold, and moved by the same targeting steps the
        fitted arrays take.  **A third diagnostic keyword**, alongside ``update_order`` and
        ``reduced_crossfit``, and for the same kind of reason: the remainder diagnostic
        asks whether :math:`\\sqrt n R_{\\text{remaining}} \\to 0`, that needs
        :math:`P_0\\hat D` -- the population mean of the **fitted** curve, for which
        :math:`P_n\\hat D` is refused since targeting drove it to zero -- and a curve is a
        function of :math:`(W, A, Y)` that no array of out-of-fold predictions defines
        anywhere else.

        The companion contributes to no fit, no fold and no score, so a fit that declares
        one is **bit for bit** a fit that does not; ``tests/unit/test_drtmle_companion.py``
        is what holds that rather than the sentence.  What it costs is one further
        prediction per fold per nuisance per round, and no further learner fit.

        It arrives on
        :attr:`~cleverly.estimators._nuisance.NuisanceEstimates.companion` and, once the
        alternation has moved it, on :attr:`ReducedFit.evaluation`.  Refused with
        ``repeats=``, ``targeting="one_step"`` and ``target_weights=True``, each by name.

        A refit whose data holds a covariate the companion lacks, such as the
        ``random_common_cause`` refutation, runs without the companion.  The companion is
        inert, so the refit reports the estimate it would report with one.  This fit keeps
        its own ``evaluation``.
    reduced_outcome_learner, reduced_treatment_learner, reduced_mechanism_residual_learner:
        Learners for the reduced-dimension regressions, one slot per regression.
        ``reduced_outcome_learner`` fits :math:`Q_r`, the outcome residual on :math:`\hat g`.
        ``reduced_treatment_learner`` fits the probability :math:`g_{r,1}` (and the bivariate
        :math:`g_r`).  ``reduced_mechanism_residual_learner`` fits :math:`g_{r,2}`, the
        regression of :math:`(1_a - \hat g)/\hat g` on :math:`\hat{\bar Q}`; on the
        randomized missing-outcome route it fits ``r_a`` and ``r_m``, and there
        ``reduced_outcome_learner`` fits ``e``.  The bivariate reduction does not use it.

        Each ``None`` resolves to the specification the primary nuisance on the same side
        uses: ``outcome_learner`` for both regression slots, ``treatment_learner`` for the
        probability.  The two regression slots resolve independently, so
        ``reduced_outcome_learner=`` alone leaves :math:`g_{r,2}` on that default.  This is
        R ``drtmle``'s routing, which fits both reduced propensities with its ``gr`` learner
        (``glm_gr``, ``SL_gr``) and only :math:`Q_r` with its ``Qr`` learner.  It also
        matters: a flexible :math:`Q_r` learner is what the treatment-correct regime asks
        for, and the same learner on :math:`g_{r,2}` fits noise when :math:`\hat{\bar Q}`
        is near constant (X83 measured about +0.2 SD of ATE bias that does not shrink
        with ``n``).  **A classifier cannot serve** :math:`Q_r` or :math:`g_{r,2}`, whose
        targets are signed.  A guarded fit refuses one in either regression slot before any
        learner fits, and refuses a :class:`~cleverly.learners.ParametricOutcome` there too,
        whose design is the treatment columns followed by the covariates.  On a binary
        outcome ``outcome_learner=`` is often a classifier, so pass a regressor to both
        regression slots.
    randomized:
        Declare that treatment was randomized for a fit with ``delta=``, at any number of
        arms, which selects Díaz & van der Laan (2017)'s construction.  The treatment learner
        is still fitted, following their finite-sample recommendation; above two arms it fits
        the categorical mechanism and each arm's column is tilted alone.
        To use known probabilities instead, declare them on the data with
        ``treatment_probabilities=`` in :meth:`~cleverly.TMLE.fit` or
        :meth:`~cleverly.data.CausalData.from_frame`; the fit then reads the declaration in
        place of the treatment learner, at every ``delta=`` setting.  The declaration
        supplies the treatment mechanism only: the observation mechanism is still estimated,
        so with a wrong outcome regression the interval of this construction is not
        established (the remainder is linear in the observation mechanism's error).  The same
        limit holds with an estimated treatment mechanism, and for ``n_bootstrap=``, which
        resamples the same estimator.  Without ``randomized=True`` or a declaration, a
        guarded fit with ``delta=`` is observational and takes the composite-indicator
        construction.  A declared missing treatment refuses both, because the randomized
        construction observes the treatment on every row.
    max_outer:
        How many rounds the three-equation alternation may run.  **Not** ``max_iter``, which
        is the cap on the Newton steps *inside* one fluctuation and which every estimator
        here carries; the two were one keyword away from being confused and the confusion had
        already happened.  The registered DR-TMLE study published ``max_iter: 100`` as its
        alternation setting -- R ``drtmle``'s ``maxIter`` -- while the loop ran at a
        hard-coded 50 that no caller could reach.  The value that applied is now on
        :attr:`~cleverly.estimators.targeting.ReductionFluctuation.max_outer`, so a manifest
        cannot claim one cap while another ran.

        Raising it changes only the fits that reached it, and on those it can matter.  Measured
        on the paper law at ``n = 3000`` over 120 draws per nuisance regime, going from 50 to
        100 left all 336 fits that exited on tolerance bit for bit and moved the 24 that had
        hit the cap by up to ``1.7e-3``, which is 8% of one sampling standard deviation.  So a
        ``"cap"`` exit is worth acting on rather than noting: it says this draw had not
        settled, and the estimate it reports is the one the loop happened to stop at.

    Notes
    -----
    With ``cross_fit=True``, the supported complete-outcome construction is the pinned R
    ``drtmle`` package's ``cvFolds`` path: the primary and reduced regressions predict out
    of fold, their row-aligned predictions enter one pooled alternation, and the report is
    the whole-sample plug-in with covariance from the rowwise corrected curve.  In this
    package's more explicit vocabulary that is ``targeting_scheme="pooled"`` and
    ``cv_evaluation=False``.  This source mapping is implementation provenance for the
    package's separate cross-fitting argument; the published theorem itself is not
    cross-fitted.

    Refused by name where the derivation read here does not cover it rather than because the
    loop would not run:

    * a continuous treatment, whose density-based equations are not derived here;
    * ``att``/``atc`` and the ``interventions=``, ``policies=``, ``incremental=`` and ``msm=``
      axes -- each is a different score equation with no reduced-dimension derivation;
    * ``intermediate=``, whose mechanism factor would sit inside the reduced regressions;
    * a missing treatment beside ``randomized=True`` or ``treatment_probabilities=``, and
      ``evaluation=`` on the composite construction.  The shared gate in
      :func:`~cleverly.estimators.composite.missing_treatment_refusal` names every
      composition a missing treatment refuses.  The composite construction is in-sample
      only, so ``reduced_crossfit=`` has no effect there and is not refused;
    * ``delta=`` with ``cross_fit=True``, at every ``guard`` including ``guard=()``. The
      published missing-outcome theorem does not establish a cross-validated extension;
    * ``targeting_scheme="fold"`` -- each fold would need its own reduced regressions and
      alternation; and ``cv_evaluation=True`` -- the common-update construction would need
      the corrected parameter and curve derived under fold-wise evaluation;
    * ``targeting="one_step"`` with ``reduced_crossfit="foldwise"`` at a non-empty ``guard``,
      on cross-fitted fits, on cost rather than on derivation: the slabs would move by each
      of the one-step walk's adaptive steps;
    * combining with :class:`~cleverly.CTMLE`.  A reduced regression conditions on
      :math:`\\hat g` *as a covariate*, and C-TMLE's :math:`\\hat g` is deliberately not an
      estimate of :math:`g_0`; and C-TMLE scores its path by the loss of the targeted
      :math:`\\bar Q`, so the criterion choosing :math:`\\hat g` presupposes that
      :math:`\\bar Q` is informative -- which is precisely the case this variant insures
      against.

    ``weights=`` is supported for **fixed analysis weights**, meaning what
    :mod:`cleverly.data.weighting` says they mean: the estimand is the parameter of the
    tilted law :math:`dP_w = w\,dP / E[w]`.  It once said the keyword "needs nothing said
    about it", on the grounds that the reduced regressions are fitted by weighted loss and
    every score equation here is weighted -- both true, and neither the claim that needed
    making.  The derivation was read at an *unweighted* law, and transporting it to
    :math:`P_w` needs two things beyond weighted losses: the reduced regressions must be
    conditional expectations under :math:`P_w`, which weighted loss gives; and the mechanism
    they condition on and divide by must be the :math:`P_w`-mechanism rather than
    :math:`g_0`, which holds because they are built from ``nuisance.propensity`` and that
    *is* the weighted fit.  ``tests/unit/test_remainder_drtmle.py`` runs the whole expansion
    at two tilted laws and keeps the wrong transport as a test: reductions taken at the
    sampling law leave a first-order remainder a single guard no longer removes on the exact
    law.

    ``repeats=`` is supported and varies exactly one thing here: the *primary* split.  Each
    draw fits its own reduced regressions against its own folds and runs its own
    alternation, and the report is the median of the draws with split dispersion included
    elementwise.  ``_fit_reduced`` is deliberately unseeded so that a refit matches its fit
    -- see its docstring -- which is what leaves the primary split as the only source of
    draw-to-draw variation.  Two things to know.  ``result.extra["drtmle"]`` describes
    **draw 0 only**, as every read-through attribute on a repeated result does.  And
    checking this surfaced a centring defect, which
    ``tests/unit/test_drtmle_fit.py::TestTheReportedCurveIsCentredWhereTheBoundBinds``
    records.  The score of equation (9) was solved at the raw tilted mechanism, while the
    curve truncates it, so a draw whose bound clipped a row left the curve uncentred.  The
    fit now solves the score at the truncated tilt, and that class asserts the identity on
    the draw that failed.  It was a property of a *draw* and not of the aggregation, so it
    was a defect in the fit rather than a reason to refuse ``repeats=``.

    Where it stops is an **estimated** weight.  Nothing read here says what the reduced
    regressions of a random tilt are.  The ordinary answer is that the interval conditions
    on the weights, as ``weights_estimated=`` declares.  That answer is an argument about
    :math:`D^*`, and not about :math:`Q_r`, :math:`g_{r,1}` and :math:`g_{r,2}`.  So a fit
    with a non-empty effective guard and ``weights_estimated=True`` takes the
    ``"estimated_weight_plugin"`` status.  The fit runs and the point estimate stands.
    ``ci``, ``pvalue`` and ``std_error`` raise :class:`~cleverly.exceptions.CapabilityError`,
    and ``plugin_std_error`` and ``plugin_interval`` report the retained diagnostic.
    Roadmap item X50 holds the fixed-weight DR-TMLE curve that would reopen it.
    ``guard=()`` fits the ordinary TMLE, whose interval conditions on the weights, and keeps
    its interval.  ``simulated_confounding`` replays an estimated-weight fit with the supplied
    weights held fixed, so each cell targets the fit's weighted population.

    ``tests/unit/test_simulated_confounding.py`` now runs fitted nonuniform-weight
    complete-outcome ``DRTMLE`` refits across every supported binary surface parameter.  Those
    tests pin replacement, replay, weight provenance, and controls against dropped weights and
    ordinary-TMLE fallback.  They do not establish interval validity or weighted parity with a
    canonical implementation.
    """

    #: The curve keeps its mechanism raw (X151-F18). The mechanism correction already repairs the
    #: level of a wrong ``g``: ``1/g - g_r2/g_r1 = 1/g_r1`` where ``g`` varies with ``Qbar`` alone.
    #: Calibrating the main term would repair it twice and make the standard error wrong, often
    #: too short.
    _calibrates_variance = False
    _exempt_fold_floor = True

    _assessment_method = "drtmle"
    #: ``ratio=None`` resolves to the density route on this estimator, which has no
    #: classifier route of its own.
    _density_only_ratio = "this estimator reads the density route only"
    #: The refit refits the reduced regressions on the perturbed table.
    simulated_confounding_replay = True

    #: The point-treatment memory check (X136 B3) does not cover this class: its foldwise
    #: reduced regressions and evaluation= companions build whole designs, and no
    #: calibration cell measured it.
    _point_memory_guard: ClassVar[bool] = False

    def __init__(
        self,
        *,
        guard: Sequence[str] = GUARDS,
        reduction: str = "univariate",
        reduced_outcome_learner: Any = None,
        reduced_treatment_learner: Any = None,
        reduced_mechanism_residual_learner: Any = None,
        reduced_crossfit: str = "foldwise",
        update_order: ReductionOrder = "drtmle",
        evaluation: Any = None,
        randomized: bool = False,
        max_outer: int = DEFAULT_MAX_OUTER,
        **kwargs: Any,
    ) -> None:
        _validate_learner(reduced_outcome_learner, "reduced_outcome_learner")
        _validate_learner(reduced_treatment_learner, "reduced_treatment_learner")
        _validate_learner(reduced_mechanism_residual_learner, "reduced_mechanism_residual_learner")
        if kwargs.get("conditional_form", "arm_mean") != "arm_mean":
            raise MethodConfigurationError.from_refusal(known_score_engine_refusal("DRTMLE"))
        super().__init__(**kwargs)
        self.max_outer = int(max_outer)
        self.guard = tuple(guard)
        self.reduction = reduction
        self.reduced_outcome_learner = reduced_outcome_learner
        self.reduced_treatment_learner = reduced_treatment_learner
        self.reduced_mechanism_residual_learner = reduced_mechanism_residual_learner
        self.reduced_crossfit = reduced_crossfit
        self.update_order = update_order
        self.evaluation = evaluation
        self.randomized = bool(randomized)
        self._validate_drtmle_settings()

    def _arm_decision(self, data: CausalData) -> _ArmDecision | None:
        """Read the requested construction, independently of the sample and fitted values."""
        if (
            self.effect_modification is not None
            or not data.has_arms
            or data.composite_view
            or missing_data_route(self, data) != "complete"
        ):
            return None
        names = resolve_estimands(self.estimands, data.family, data.n_arms)
        declared = divides_by_declaration(data)
        readings: tuple[tuple[ReducedFamily, int | None, bool], ...] = ()
        if not any(name != "ey_obs" for name in names):
            scope = "observed"
        elif not self.guard:
            scope = "empty"
        elif _uses_foldwise(self.guard, self.cross_fit, self.reduced_crossfit):
            scope = "foldwise"
        else:
            scope = "screened"
            slots = {
                "qr": (self.reduced_outcome_learner, self.outcome_learner, 1),
                "gr1": (
                    self.reduced_treatment_learner,
                    self.treatment_learner,
                    2 if self.reduction == "bivariate" else 1,
                ),
                "gr2": (self.reduced_mechanism_residual_learner, self.outcome_learner, 1),
            }
            read = []
            for family in self._requested_families():
                learner, default, p = slots[family]
                dimension, passed = _read_reduction(default if learner is None else learner, p)
                read.append((family, dimension, passed))
            readings = tuple(read)
        effective = () if declared and any(not ok for _, _, ok in readings) else self.guard
        return _ArmDecision(
            scope,
            declared,
            self.guard,
            effective,
            self.reduction,
            self.cross_fit,
            self.reduced_crossfit,
            readings,
        )

    def guard_in_force(self, data: CausalData) -> tuple[str, ...]:
        """Return the guards used after projection and complete-arm checks."""
        if self.effect_modification is not None and data.known_treatment is not None:
            return tuple(name for name in self.guard if name != "g")
        decision = self._arm_decision(data)
        return self.guard if decision is None else decision.effective

    def reduced_families(self, data: CausalData) -> tuple[ReducedFamily, ...]:
        """Return the complete-data regressions this fit trains."""
        if not self.guard_in_force(data):
            return ()
        if self.effect_modification is not None and data.known_treatment is not None:
            return ("qr",)
        return self._requested_families()

    def _requested_families(self) -> tuple[ReducedFamily, ...]:
        return ("qr", "gr1", "gr2") if self.reduction == "univariate" else ("qr", "gr1")

    def _uses_corrections(self, data: CausalData) -> bool:
        return bool(self.guard_in_force(data))

    def _inference_status(self, data: CausalData) -> InferenceStatus:
        """Withhold inference on a guarded fit whose weights are declared estimated.

        No result read here gives the reduced-dimension regressions of an estimated weight.
        So a fit with a non-empty effective guard and weights declared estimated takes the
        ``"estimated_weight_plugin"`` status, as the status table of
        ``docs/technical-reference/inference.md`` states. ``guard=()`` fits the ordinary TMLE, whose
        interval conditions on the weights, so it keeps the ordinary status. The flag changes no
        number, so a status and not a refusal records what it declares. The ordinary estimator's
        status is resolved with this one through
        :func:`~cleverly._inference_status.precedent_status`, so the order of the two lives in the
        table.

        A guarded fit with an estimated treatment mechanism takes
        ``"reduced_regression_plugin"`` on a conditional contrast's projection, and on every
        target of a replicate design: neither variance removes the linear conditioning term
        of the reduced regressions. A declared mechanism keeps the interval.

        Parameters
        ----------
        data : CausalData
            The prepared data. Its weight declaration is read through
            :attr:`~cleverly.data.CausalData.declares_estimated_weights`, so constant
            weights declared estimated fit the unweighted estimator and keep its interval.

        Returns
        -------
        str
            One of :data:`~cleverly.inference.influence.InferenceStatus`.
        """
        estimated = bool(self.guard_in_force(data)) and data.declares_estimated_weights
        # A guarded projection with an estimated mechanism keeps the conditioning term of
        # the reduced regressions, which no fit can check (P1 PR 3 plan, 2.1). A replicate
        # design keeps it on every guarded target: the replicate variance re-reads the same
        # curve and does not remove the linear remainder.
        projection = (
            bool(self.guard)
            and (self.effect_modification is not None or data.replicates is not None)
            and data.known_treatment is None
        )
        return precedent_status(
            [
                "estimated_weight_plugin" if estimated else "influence_curve",
                "reduced_regression_plugin" if projection else "influence_curve",
                super()._inference_status(data),
            ]
        )

    def _leave_two_out_super_learner_roles(
        self, data: CausalData
    ) -> tuple[tuple[str, Any, BoolArray, FloatArray, Callable[[float], str]], ...]:
        """The package Super Learner roles a leave-two-out pair refits.

        Only the complete-data route fits the pairs, and it refits the outcome regression
        and, unless the data declare a known mechanism, the treatment mechanism.
        """
        if missing_data_route(self, data) != "complete":
            return ()
        refit = {"outcome"} if data.known_treatment is not None else {"outcome", "treatment"}
        return tuple(
            role for role in self._super_learner_inner_split_roles(data) if role[0] in refit
        )

    def _foldwise(self, data: CausalData | None = None) -> bool:
        """Whether this fit builds the foldwise slabs.

        Only a guarded, cross-fitted fit has reduced regressions to keep apart from a fold.
        In sample there is one fold and no complement, so ``"foldwise"`` and ``"pooled"``
        run the same in-sample construction.
        """
        return _uses_foldwise(
            self.guard if data is None else self.guard_in_force(data),
            self.cross_fit,
            self.reduced_crossfit,
        )

    def _refuse_foldwise_folds(self, data: CausalData | None = None) -> None:
        # Asked in the constructor and again at the fit, before the fold draw's own checks,
        # so that an estimator whose ``n_folds`` changes after construction meets this
        # refusal rather than the post-draw leave-two-out one.
        if self._foldwise(data) and self.n_folds < 3:
            raise CapabilityError(
                "reduced_crossfit='foldwise' leaves two folds out at a time -- the fold "
                "being predicted and the fold being trained on -- so it needs at least "
                f"three; got n_folds={self.n_folds}.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative=(
                    "Pass n_folds=3 or more, or reduced_crossfit='pooled' (R drtmle's "
                    "cvFolds construction, which lets each fold's data reach its own "
                    "reduced regressions)."
                ),
            )

    def _refuse_one_step_foldwise(self, data: CausalData) -> None:
        # Asked at the fit and at a guarded truncation curve rather than in the
        # constructor, so that an estimator whose ``targeting`` or ``reduced_crossfit``
        # changes after construction meets it before any learner.
        if self._foldwise(data) and self.targeting == "one_step":
            raise CapabilityError.from_refusal(ONE_STEP_FOLDWISE_REFUSAL)

    def _check_arm_cache(
        self, data: CausalData, nuisance: NuisanceEstimates, estimands: Sequence[str]
    ) -> None:
        """Check the original joint construction before solving even a target subset."""
        current = self._arm_decision(data)
        saved = nuisance.arm_decision
        if current is None and saved is None:
            return
        error = DataError("The cached DR-TMLE construction differs. Fit again.")
        if current is None or current != saved:
            raise error
        if current.scope == "observed" and any(name != "ey_obs" for name in estimands):
            raise error
        if bool(current.effective) != (nuisance.reduced is not None) or self._foldwise(data) != (
            nuisance.inner is not None
        ):
            raise error
        if current.declared and nuisance.fits_treatment:
            known = data.known_treatment
            if (
                known is None
                or tuple(data.arm_codes) != nuisance.propensity.arms
                or not np.array_equal(known.values, nuisance.propensity.values)
            ):
                raise error
        if current.fallback:
            self._check_arm_weights(data, estimands, require_present=True)

    def _reduction_configuration_refusal(
        self, fitted: ReducedFit | None, nuisance: NuisanceEstimates, data: CausalData
    ) -> Refusal | None:
        """Why a retarget cannot refit the reduced regressions under these settings.

        A guarded truncation curve retargets the cached primary nuisances, and the
        alternation refits the reduced regressions with this estimator's ``guard``,
        ``reduction``, ``reduced_crossfit``, ``targeting`` and reduced learners.  A copied
        estimator can carry a setting that a fit refuses, so the curve asks the checks of
        those settings first.  It can also carry a construction other than the fitted
        one.  A changed ``guard`` then returns the curve of another construction, and a
        changed ``reduction`` or ``reduced_crossfit`` fails inside the retarget, so each is
        refused.  A setting that only the primary split reads, such as ``stratify_folds``,
        does not reach the retarget and is not asked.

        Parameters
        ----------
        fitted : ReducedFit or None
            The construction the result records in ``extra["drtmle"]``, the only record of
            the fitted ``guard``.  ``None`` is refused, because the guard cannot be checked.
        nuisance : NuisanceEstimates
            The cached nuisances the curve retargets.  Their reduced set gives the fitted
            ``reduction``, and their inner designs the fitted ``reduced_crossfit``.
        data : CausalData
            The declaration that determines which guards apply.

        Returns
        -------
        Refusal or None
            The refusal for these settings, or ``None`` when no check refuses. A refusal
            of the settings keeps the reason code that its raise carries.
        """
        try:
            self._validate_drtmle_settings()
            self._refuse_one_step_foldwise(data)
        except CleverlyError as error:
            return error.refusal
        except ValueError as error:
            return Refusal(RefusalReason.INVALID_DECLARATION, str(error))
        if fitted is None:
            return Refusal(
                RefusalReason.INVALID_DECLARATION,
                "the result records no fitted DR-TMLE construction in extra['drtmle'], so the "
                "guard of the reduced refit cannot be checked.",
                alternative="Fit again.",
            )
        changed = []
        if tuple(self.guard) != tuple(fitted.guard):
            changed.append(f"guard={tuple(self.guard)!r} (fitted {tuple(fitted.guard)!r})")
        # The missing-outcome construction replaces the setting, so only a complete-outcome
        # set is keyed by it.
        if (
            isinstance(nuisance.reduced, ReducedSet)
            and self.reduction != nuisance.reduced.reduction
        ):
            changed.append(f"reduction={self.reduction!r} (fitted {nuisance.reduced.reduction!r})")
        # In sample both settings run one construction, so only a cross-fitted fit is
        # keyed by it. The slabs on the cached nuisances record which one was fitted.
        fitted_foldwise = nuisance.inner is not None
        if self.cross_fit and self.guard_in_force(data) and self._foldwise(data) != fitted_foldwise:
            fitted_crossfit = "foldwise" if fitted_foldwise else "pooled"
            changed.append(
                f"reduced_crossfit={self.reduced_crossfit!r} (fitted {fitted_crossfit!r})"
            )
        if changed:
            return Refusal(
                RefusalReason.INVALID_DECLARATION,
                "the estimator's reduction construction differs from the fitted one: "
                + ", ".join(changed)
                + ".",
                alternative="Fit again with these settings, or restore the fitted ones.",
            )
        return None

    def _validate_drtmle_settings(self) -> None:
        unknown = [name for name in self.guard if name not in GUARDS]
        if unknown:
            raise ValueError(
                f"guard entries must be drawn from {list(GUARDS)}; got {unknown}. "
                "'Q' guards against a misspecified outcome regression and 'g' against a "
                "misspecified mechanism; the keyword names the nuisance you are worried "
                "about, not the one the equation it adds fluctuates."
            )
        if len(set(self.guard)) != len(self.guard):
            raise ValueError(f"guard names a guard twice: {list(self.guard)}")
        if self.max_outer < 1:
            raise ValueError(
                f"max_outer must be at least one round; got {self.max_outer}. It caps the "
                "three-equation alternation, not the Newton steps inside one fluctuation; "
                "that is max_iter."
            )
        if self.update_order not in UPDATE_ORDERS:
            raise ValueError(
                f"update_order must be one of {list(UPDATE_ORDERS)}; got "
                f"{self.update_order!r}. 'drtmle' is the canonical R package's round order and "
                "the default; 'benkeser' is the published six-step recursion."
            )
        if self.reduction not in REDUCTIONS:
            raise ValueError(f"reduction must be one of {list(REDUCTIONS)}; got {self.reduction!r}")
        if self.reduced_crossfit not in REDUCED_CROSSFITS:
            raise ValueError(
                f"reduced_crossfit must be one of {list(REDUCED_CROSSFITS)}; got "
                f"{self.reduced_crossfit!r}. 'foldwise' (the default) keeps each fold's "
                "reduced regressions apart from that fold's data; 'pooled' is R drtmle's "
                "cvFolds construction, in which each fold's data reach its own reduced "
                "regressions through the other folds."
            )
        if self.effect_modification is None:
            self._refuse_foldwise_folds()
        elif self.guard and (
            self.update_order == "benkeser" or self.max_outer != DEFAULT_MAX_OUTER
        ):
            raise CapabilityError(
                "A DR-TMLE projection is fitted in one pass, so update_order= and max_outer= "
                "have nothing to set. Leave them out.",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if self.evaluation is not None:
            # Each refused because the companion would come back describing a fit nobody
            # ran, and none of the three would raise on its own.
            if self.repeats > 1:
                raise CapabilityError(
                    "evaluation= and repeats= are not combined. Each draw of the split "
                    "targets its own alternation, so there would be one companion per draw "
                    "and no single state for P_0 D-hat to be the mean of, and "
                    "result.extra['drtmle'] already describes draw 0 only.",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative="Fit each draw separately, or drop repeats=.",
                )
            if self.targeting == "one_step":
                raise CapabilityError(
                    "evaluation= and targeting='one_step' are not combined, on cost rather "
                    "than on derivation. This is the same refusal that "
                    "reduced_crossfit='foldwise' takes. "
                    f"The companion is moved {ONE_STEP_CARRY_COST}.",
                    reason=RefusalReason.API_REDIRECTION,
                    alternative="Use targeting='iterative', which is the default.",
                )
            if self.target_weights:
                raise CapabilityError(
                    "evaluation= and target_weights=True are not combined. The weighted form "
                    "of the submodel divides the covariate by the *fitting* sample's weights, "
                    "and a companion row has none of them, so the companion would travel "
                    "along a covariate belonging to other rows while reporting itself as "
                    "that fit's.",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
        if self.targeting_scheme == "fold" or self.cv_evaluation:
            raise CapabilityError(
                "DRTMLE supports the canonical cvFolds mapping only: cross-fitted primary "
                "and reduced regressions followed by one pooled alternation and report. "
                "targeting_scheme='fold' would "
                "need each fold's reduced regressions and alternation; cv_evaluation=True "
                "would need the corrected parameter and influence curve derived under "
                "fold-wise evaluation. Neither follows by looping over the pooled "
                "reduction.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative="Use targeting_scheme='pooled', cv_evaluation=False.",
                roadmap="F5",
            )
        for keyword in ("interventions", "policies", "incremental", "msm"):
            if getattr(self, keyword, None):
                raise CapabilityError.from_refusal(drtmle_axis_refusal(keyword))

    # --------------------------------------------------------------- the hook

    def _preflight_training_support(
        self, data: CausalData, estimands: tuple[str, ...], folds: Sequence[Folds]
    ) -> None:
        """Check all guarded training sets after the requested-arm refusals."""
        super()._preflight_training_support(data, estimands, folds)
        if not self.guard or not np.any(data.weights == 0):
            return
        # On complete data a custom Q_r can define its own prediction for
        # empty weighted cells, even with an estimated treatment model.
        if not data.has_missing_outcome:
            from sklearn.linear_model import LinearRegression

            from ..learners import GLM, SuperLearner
            from ..learners._fitting import _final_estimator

            learner = self.reduced_outcome_learner
            if learner is None:
                learner = self.outcome_learner
            learner, _ = _final_estimator(learner)
            if learner is not None and not isinstance(
                learner, (LinearRegression, GLM, SuperLearner, tuple)
            ):
                return

        def refuse(arm: float, where: str, *, training: bool = False) -> None:
            if not self.guard_in_force(data):
                return
            remedy = "Give that arm positive weight."
            if (
                data.strata is None
                and data.n_arms > 2
                and data.known_treatment is None
                and not training
                and self.effect_modification is not None
            ):
                remedy += " Delete the zero-weight rows of that arm if it is outside the contrast."
            if data.strata is None or training:
                remedy += " Or fit TMLE or DRTMLE with guard=()."
            raise _WeightlessArmError(
                f"Guarded DR-TMLE trains regressions for every arm. No positive-weight "
                f"training row has treatment arm {data.arm_label(arm)!r} in {where}. {remedy}"
            )

        positive = data.weights > 0

        def check(arm: float, rows: np.ndarray, where: str) -> None:
            if not np.any(rows & ~positive):
                return
            active = rows & positive
            if not np.any(active):
                refuse(arm, where)
            for repeat, draw in enumerate(folds):
                if draw.is_single:
                    continue
                labels = np.unique(draw.assignment[active])
                if labels.size == 1 and np.any(rows & (draw.assignment != labels[0])):
                    refuse(arm, f"{where}, repeat {repeat}, outer fold {labels[0]}", training=True)

        for arm in data.arm_codes:
            held = (data.treatment == arm) & data.observed
            if data.has_missing_treatment:
                held &= data.treatment_recorded
            check(arm, held, "the sample")
            if data.strata is not None:
                for code in range(data.n_strata):
                    check(
                        arm,
                        held & (data.strata == code),
                        f"baseline stratum {data.stratum_label(code)}",
                    )

    def _nuisances(
        self,
        data: CausalData,
        folds: Folds,
        scaler: OutcomeScaler,
        config: TMLEConfig,
        intermediate_value: float | None,
        seed: int | None = None,
    ) -> tuple[NuisanceEstimates, dict[str, Any]]:
        """Fit the nuisances, then the reductions *relative to* them.

        Built here rather than inside :func:`~cleverly.estimators._nuisance.fit_nuisances`,
        which is where a shift's or an incremental fit's derived arrays are built, because
        this belongs to one variant rather than to every fit.  The invariant those get
        structurally -- "the derived array and the mechanism it derives from came from one
        out-of-fold model" -- survives because
        :func:`~cleverly.estimators.reduced.fit_reduced` takes the whole object and reads
        ``folds`` off it.
        """
        self._check_drtmle(data, config.estimands)
        if self.guard_in_force(data):
            # After the fold draw and before any learner: each stratum's reduced
            # regressions train inside the stratum, on every training complement.
            refuse_untrainable_stratum_folds(data, folds)
        if self._foldwise(data):
            refuse_untrainable_leave_two_out(
                data, folds, super_learner_roles=self._leave_two_out_super_learner_roles(data)
            )
        route = missing_data_route(self, data)
        # A declared known mechanism is read off the data by the nuisance fit, which then
        # fits no treatment learner.  The leave-two-out designs reuse it in every fold.
        base = self._fit_nuisances(
            data,
            folds,
            scaler,
            intermediate_value,
            seed=seed,
            companion=self._companion(data),
        )
        decision = self._arm_decision(data)
        if decision is not None:
            base = replace(base, arm_decision=decision)
        if self._foldwise(data) and route == "complete":
            # Before the reductions, because they read it. Once per fit rather than once
            # per round: every refit inside the alternation moves these slabs, each along
            # its own covariate, rather than re-learning them.
            treatment = self._resolve_learner(
                self.treatment_learner, task="classification", seed=seed
            )
            base = replace(
                base,
                inner=fit_inner_designs(
                    data,
                    base,
                    outcome_learner=self._resolve_learner(
                        self.outcome_learner, task=base.outcome_task, seed=seed
                    ),
                    # Screened inside each training set exactly as the production
                    # mechanism is, so a slab's arrays come from the production learner.
                    treatment_learner=screened_learner(
                        treatment, data, self.screen_treatment, self.min_retain
                    ),
                    n_jobs=self.n_jobs,
                    outcome_by_arm=self.outcome_by_arm,
                ),
            )
        if not self.guard_in_force(data):
            # No extra equation to solve, so no reductions to fit and no alternation to
            # enter: `needs_reduction` is False and the fit goes down the ordinary path.
            # That is what makes `guard=()` the plain estimator rather than the plain
            # estimator recovered by a loop that happens to exit after one round.
            # Nothing was fitted, so `reduction` is the setting that was asked for rather
            # than a construction that ran -- there is no reduced set to read it off.
            return base, {
                "drtmle": ReducedFit(
                    self.guard,
                    self.reduction,
                    config.g_bounds,
                    missingness_bound=(
                        config.missingness_bound
                        if data.has_missing_outcome or data.has_missing_treatment
                        else None
                    ),
                    guard_in_force=self.guard_in_force(data),
                    arm_decision=decision,
                    declared_projection=self.effect_modification is not None
                    and data.known_treatment is not None,
                    missing_data=route,
                )
            }

        if route == "composite":
            # The complete-data reductions on the composite indicator, formed at the
            # composite mechanism and its bounds -- Theorem 1 on O'_a for every arm.
            state = composite_state(
                data,
                base,
                g_bounds=config.g_bounds,
                nuisance_bound=config.missingness_bound,
            )
            reduced, diagnostics, _, _ = self._fit_reduced(state.data, state.nuisance, state.bounds)
            return (
                replace(base, reduced=reduced),
                {
                    "drtmle": ReducedFit(
                        self.guard,
                        str(reduced.reduction),
                        state.bounds,
                        diagnostics,
                        missingness_bound=config.missingness_bound,
                        guard_in_force=self.guard_in_force(data),
                        arm_decision=decision,
                        declared_projection=self.effect_modification is not None
                        and data.known_treatment is not None,
                        missing_data=route,
                    )
                },
            )

        reduced, diagnostics, at_companion, at_slabs = self._fit_reduced(
            data, base, config.g_bounds
        )
        if base.inner is not None:
            base = replace(base, inner=replace(base.inner, reduced=at_slabs))
        if base.companion is not None:
            base = replace(
                base,
                companion=replace(
                    base.companion,
                    reduced=cast(tuple[ReducedSet, ...], at_companion),
                ),
            )
        missing_outcome = isinstance(reduced, MissingOutcomeReducedSet)
        return (
            replace(base, reduced=reduced),
            {
                "drtmle": ReducedFit(
                    self.guard,
                    # Read off the set that was fitted rather than off `self.reduction`,
                    # so the label and the construction cannot drift apart.
                    str(reduced.reduction),
                    config.g_bounds,
                    diagnostics,
                    missingness_bound=config.missingness_bound if missing_outcome else None,
                    guard_in_force=self.guard_in_force(data),
                    arm_decision=decision,
                    declared_projection=self.effect_modification is not None
                    and data.known_treatment is not None,
                    missing_data=route,
                    # Read off the fitted nuisances for the same reason: the slabs exist
                    # exactly when the foldwise construction ran.
                    reduced_crossfit=(
                        "foldwise"
                        if base.inner is not None
                        else "pooled"
                        if self.cross_fit
                        else "in_sample"
                    ),
                )
            },
        )

    # ------------------------------------------------------------ planned fits

    def _plan_flags(self, data: CausalData, estimands: Sequence[str]) -> dict[str, bool]:
        """The flags :meth:`_nuisances` passes: every nuisance, the treatment mechanism too."""
        del data, estimands
        return {"fit_treatment": True}

    def _plan_extras(
        self,
        data: CausalData,
        folds: Folds,
        seed: int | None,
        *,
        counter: FitCounter,
        builder: PlanBuilder,
        config: TMLEConfig,
        level: float | None,
    ) -> list[PlanItem]:
        """The fits :meth:`_nuisances` and the reduction rounds make beyond the nuisances.

        The foldwise construction fits each primary learner once per pair of outer folds.
        A guarded fit fits every reduced regression once, then refits the families its
        guards solve in every round of the alternation, up to ``max_outer`` rounds: the
        rows are upper bounds whose minimum is the initial fit and one round.
        """
        del level
        if not counter.nominal:
            self._check_drtmle(data, config.estimands)
            if self.guard_in_force(data):
                refuse_untrainable_stratum_folds(data, folds)
            if self._foldwise(data):
                refuse_untrainable_leave_two_out(
                    data, folds, super_learner_roles=self._leave_two_out_super_learner_roles(data)
                )
        route = missing_data_route(self, data)
        items: list[PlanItem] = []
        if self._foldwise(data) and route == "complete":
            items.extend(self._plan_inner_designs(data, folds, seed, counter))
        if not self.guard_in_force(data):
            return items
        fields = {
            "regression": (
                ("reduced_outcome_learner", self.reduced_outcome_learner)
                if self.reduced_outcome_learner is not None
                else ("outcome_learner", self.outcome_learner)
            ),
            "classification": (
                ("reduced_treatment_learner", self.reduced_treatment_learner)
                if self.reduced_treatment_learner is not None
                else ("treatment_learner", self.treatment_learner)
            ),
            "mechanism_residual": (
                ("reduced_mechanism_residual_learner", self.reduced_mechanism_residual_learner)
                if self.reduced_mechanism_residual_learner is not None
                else ("outcome_learner", self.outcome_learner)
            ),
        }
        terms = 1 if self.effect_modification is None else len(self.effect_modification.terms)
        learners = {
            "regression": self._resolve_learner(
                self.reduced_outcome_learner, task="regression", fallback=self.outcome_learner
            ),
        }
        if self.reduced_families(data) == ("qr",):
            fields = {"regression": fields["regression"]}
        else:
            learners.update(
                {
                    "classification": self._resolve_learner(
                        self.reduced_treatment_learner,
                        task="classification",
                        fallback=self.treatment_learner,
                    ),
                    "mechanism_residual": self._resolve_learner(
                        self.reduced_mechanism_residual_learner,
                        task="regression",
                        fallback=self.outcome_learner,
                    ),
                }
            )
        view = composite_view(data) if route == "composite" else data

        def column(slot: str, target: FloatArray, task: Task, fit_mask: BoolArray | None) -> Count:
            """One reduced regression out of fold, inside each stratum (``_reduced_column``)."""
            mask = (
                np.ones(view.n, dtype=bool)
                if fit_mask is None
                else np.asarray(fit_mask, dtype=bool)
            )
            regions = (
                [mask]
                if view.strata is None
                else [mask & (np.asarray(view.strata) == code) for code in range(view.n_strata)]
            )
            out = Count()
            for rows in regions:
                out.add(counter.cross(learners[slot], target, folds, task=task, fit_mask=rows))
            return out

        def one_pass(families: tuple[str, ...]) -> dict[str, Count]:
            """Each slot's fits in one ``_fit_reduced`` call fitting ``families``."""
            out: dict[str, Count] = {slot: Count() for slot in learners}
            treatment = np.asarray(view.treatment, dtype=float)
            observed = np.asarray(view.observed, dtype=bool)
            continuous = np.asarray(view.outcome, dtype=float)
            for arm in data.arm_codes:
                indicator = (treatment == float(arm)).astype(float)
                at_arm = indicator == 1.0
                if route == "randomized_missing_outcome":
                    seen = observed.astype(float)
                    out["classification"].add(
                        column("classification", indicator, "classification", None)
                    )
                    out["classification"].add(
                        column("classification", seen, "classification", at_arm)
                    )
                    out["mechanism_residual"].add(
                        column("mechanism_residual", continuous, "regression", None)
                    )
                    out["mechanism_residual"].add(
                        column("mechanism_residual", continuous, "regression", at_arm)
                    )
                    out["regression"].add(
                        column("regression", continuous, "regression", at_arm & observed)
                    )
                    continue
                if "qr" in families:
                    out["regression"].add(
                        column("regression", continuous, "regression", at_arm & observed), terms
                    )
                if "gr1" in families:
                    out["classification"].add(
                        column("classification", indicator, "classification", None)
                    )
                if "gr2" in families:
                    out["mechanism_residual"].add(
                        column("mechanism_residual", continuous, "regression", None), terms
                    )
            return out

        every = self.reduced_families(data)
        rounds: tuple[str, ...] = ()
        if "g" in self.guard_in_force(data):
            rounds += ("gr1", "gr2") if self.reduction == "univariate" else ("gr1",)
        if "Q" in self.guard_in_force(data):
            rounds += ("qr",)
        initial = one_pass(every)
        each_round = one_pass(rounds)
        cap = 1 if self.effect_modification is not None else int(self.max_outer)
        why = (
            "the alternation refits the reduced regressions once per round and can stop "
            f"before max_outer={cap} rounds"
        )
        fits = 0
        by_role: dict[str, tuple[str, Count, int]] = {}
        for slot, (field_name, declared) in fields.items():
            total = initial[slot].scaled(1)
            total.add(each_round[slot], cap)
            low = initial[slot].fits + each_round[slot].fits
            name, count, least = by_role.get(field_name, (learner_name(declared), Count(), 0))
            count.add(total)
            by_role[field_name] = (name, count, least + low)
            fits += total.fits
        for field_name, (name, count, least) in by_role.items():
            items.append(
                PlanItem(
                    field_name,
                    "reduced regressions, initial fit and every reduction round",
                    name,
                    count,
                    upper=why if self.effect_modification is None else None,
                    min_fits=least,
                )
            )
        builder.search("DR-TMLE reduction rounds", cap, self.effect_modification is None, fits)
        return items

    def _plan_inner_designs(
        self, data: CausalData, folds: Folds, seed: int | None, counter: FitCounter
    ) -> list[PlanItem]:
        """The fits of :func:`fit_inner_designs`: one per unordered pair of outer folds."""
        assignment = np.asarray(folds.assignment)
        mechanism = self._resolve_learner(self.treatment_learner, task="classification", seed=seed)
        # The screen selects columns and fits no learner, so the count reads the bare one.
        treatment_count = Count()
        if data.known_treatment is None:
            for first in range(folds.n_folds - 1):
                for second in range(first + 1, folds.n_folds):
                    rows = np.flatnonzero((assignment != first) & (assignment != second))
                    treatment_count.add(
                        counter.one(mechanism, data.treatment, rows, task="classification")
                    )
        return [
            PlanItem(
                "treatment_learner",
                "leave-two-out treatment mechanism, per pair of outer folds",
                learner_name(self.treatment_learner),
                treatment_count,
            ),
            PlanItem(
                "outcome_learner",
                "leave-two-out outcome regression, per pair of outer folds",
                learner_name(self.outcome_learner),
                self._plan_outcome_pairs(data, folds, seed, counter),
            ),
        ]

    def _reduction(self, data: CausalData, nuisance: NuisanceEstimates) -> ReductionSpec | None:
        """The closure the alternation refits with, and the guards it solves.

        The ordinary reduction keeps the bound declared by its fitted state.  The missing-
        outcome construction instead receives the active treatment and observation bounds
        from targeting, because those bounds define two of its five regression targets and
        therefore must move with a truncation sweep.
        """
        if not self.guard_in_force(data) or nuisance.reduced is None:
            return None
        bounds = nuisance.reduced.g_bounds

        def refit(
            current: NuisanceEstimates,
            families: tuple[ReducedFamily, ...],
        ) -> tuple[
            ReducedSet | MissingOutcomeReducedSet,
            tuple[ReducedSet | MissingOutcomeReducedSet, ...],
            tuple[ReducedSet, ...],
        ]:
            production, _, at_companion, at_slabs = self._fit_reduced(
                data, current, bounds, families=families
            )
            return production, at_companion, at_slabs

        def missing_refit(
            current: NuisanceEstimates,
            current_bounds: tuple[float, float],
            current_missingness_bound: float,
        ) -> tuple[
            ReducedSet | MissingOutcomeReducedSet,
            tuple[ReducedSet | MissingOutcomeReducedSet, ...],
            tuple[ReducedSet, ...],
        ]:
            production, _, at_companion, at_slabs = self._fit_reduced(
                data,
                current,
                current_bounds,
                missingness_bound=current_missingness_bound,
            )
            return production, at_companion, at_slabs

        return ReductionSpec(
            refit=refit,
            missing_refit=(
                missing_refit if isinstance(nuisance.reduced, MissingOutcomeReducedSet) else None
            ),
            guard=self.guard_in_force(data),
            order=self.update_order,
        )

    def _companion(self, data: CausalData) -> CausalData | None:
        """The declared evaluation rows, prepared the way the fitting rows were.

        ``None`` on every fit that declared no ``evaluation=``, which is the ordinary one.
        The frame goes through :meth:`~cleverly.TMLE._prepare` with the *same* roles the fit
        was given, so the companion's design is the design the models were fitted on rather
        than one that merely resembles it -- and a mismatch is refused by
        :func:`~cleverly.estimators._nuisance.fit_nuisances` rather than predicted through.
        A fit on data that declares a known mechanism by column name prepares the companion
        with the same columns, so the companion's mechanism is its own declaration.
        """
        if self.evaluation is None:
            return None
        if isinstance(self.evaluation, CausalData):
            return self.evaluation
        # The roles come off the *fitted* container rather than being asked for again, so
        # a companion cannot be prepared under a different reading of the same frame --
        # which would predict the fit's models at a design they were not fitted on and
        # look entirely ordinary doing it.
        return self._prepare(
            self.evaluation,
            outcome=data.outcome_name,
            treatment=data.treatment_name,
            covariates=data.covariate_names,
            delta=None,
            weights=None,
            id=None,
            intermediate=None,
            # A stratified fit fits its reduced regressions inside each stratum, so the
            # companion rows carry the strata that say which stratum's models predict there.
            strata=list(data.strata_names) if data.has_strata else None,
            treatment_kind="discrete",
            treatment_probabilities=(
                dict(data.known_treatment.columns)
                if data.known_treatment is not None and data.known_treatment.columns
                else None
            ),
            mechanism_law=(
                data.known_treatment.law
                if data.known_treatment is not None and data.known_treatment.columns
                else None
            ),
            # The companion's mechanism reads the covariates the fit's mechanism read.
            treatment_covariates=data.treatment_covariate_names,
        )

    def _companion_declares_mechanism(self, data: CausalData) -> bool:
        """Whether the evaluation companion carries a known mechanism for this fit.

        A prepared companion must declare one itself.  A frame companion follows a
        column-name declaration when it holds every declared column, because it is prepared
        with the same columns.

        Parameters
        ----------
        data : CausalData
            The prepared data, which declares a known mechanism.

        Returns
        -------
        bool
            Whether the companion's mechanism is declared.
        """
        companion = self.evaluation
        if isinstance(companion, CausalData):
            return companion.known_treatment is not None
        known = data.known_treatment
        if known is None or not known.columns:
            return False
        columns = set(as_frame(companion).columns)
        return all(name in columns for name in known.column_names)

    def _configured_for_refit(self, data: CausalData) -> DRTMLE:
        """The estimator a refit on ``data`` runs, without a companion that cannot follow.

        The companion is prepared with the covariates of the data it accompanies, so a
        refit that adds a covariate, such as the ``random_common_cause`` refutation, needs
        a column the companion does not hold.  The companion enters no fit, no fold and no
        score, so a refit without it reports the same estimate bit for bit.  The copy
        therefore drops it, and this fit keeps its own.

        Parameters
        ----------
        data : CausalData
            The prepared data the refit fits.

        Returns
        -------
        DRTMLE
            This estimator when it declares no companion or its companion follows ``data``,
            and otherwise a copy with ``evaluation=None``.  A prepared
            :class:`~cleverly.data.CausalData` companion follows when it names exactly the
            covariates of ``data``.  A frame companion follows when it holds a column for
            each of them, because the frame is prepared with the refit's covariates.
        """
        companion = self.evaluation
        if companion is None:
            return self
        if isinstance(companion, CausalData):
            follows = tuple(companion.covariate_names) == tuple(data.covariate_names)
        else:
            columns = set(as_frame(companion).columns)
            follows = all(name in columns for name in data.covariate_names)
        if follows:
            return self
        configured = copy(self)
        configured.evaluation = None
        return configured

    def _fit_reduced(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        g_bounds: tuple[float, float],
        *,
        missingness_bound: float | None = None,
        families: tuple[ReducedFamily, ...] | None = None,
    ) -> tuple[
        ReducedSet | MissingOutcomeReducedSet,
        dict[str, list[SuperLearnerDiagnostics]],
        tuple[ReducedSet | MissingOutcomeReducedSet, ...],
        tuple[ReducedSet, ...],
    ]:
        """One place resolves the reduced learners, so a refit matches the initial fit.

        Deliberately **not** threaded with a draw's seed, unlike the primary nuisances.  The
        initial fit and every refit inside the alternation go through here, and a seed that
        moved between them would make a ``retarget`` of a fit disagree with the fit itself --
        which is the contract the sensitivity analyses rest on. What ``repeats=`` takes a median
        over is the primary nuisances' splits, which do redraw.

        The construction follows the route.  A composite-indicator view is the composite
        route and takes the complete-data reductions on the view, at any ``delta=``.  Only
        the randomized missing-outcome route takes Díaz and van der Laan's five.
        """
        regression = self._resolve_learner(
            self.reduced_outcome_learner, task="regression", fallback=self.outcome_learner
        )
        if self.reduced_families(data) == ("qr",):
            assert nuisance.effect_modification is not None
            return fit_reduced(
                data,
                nuisance,
                regression_learner=regression,
                classification_learner=None,
                mechanism_residual_learner=None,
                g_bounds=g_bounds,
                crossfit="foldwise" if self._foldwise(data) else "pooled",
                families=("qr",),
                n_jobs=self.n_jobs,
                basis=nuisance.effect_modification.design,
                kept_roles={"outcome": _field_role(self.reduced_outcome_learner, "outcome")},
            )
        classification = self._resolve_learner(
            self.reduced_treatment_learner,
            task="classification",
            fallback=self.treatment_learner,
        )
        # Not the Q_r learner: g_{r,2} is treatment-side, and R drtmle fits it with `gr`.
        mechanism_residual = self._resolve_learner(
            self.reduced_mechanism_residual_learner,
            task="regression",
            fallback=self.outcome_learner,
        )
        kept_roles = {
            "outcome": _field_role(self.reduced_outcome_learner, "outcome"),
            "treatment": _field_role(self.reduced_treatment_learner, "treatment"),
            "mechanism_residual": _field_role(
                self.reduced_mechanism_residual_learner, "mechanism_residual", "outcome"
            ),
        }
        return self._fit_reduced_at(
            data,
            nuisance,
            g_bounds,
            regression,
            classification,
            mechanism_residual,
            kept_roles,
            missingness_bound=missingness_bound,
            families=families,
        )

    def _fit_reduced_at(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        g_bounds: tuple[float, float],
        regression: Learner,
        classification: Learner,
        mechanism_residual: Learner,
        kept_roles: dict[str, str],
        *,
        missingness_bound: float | None,
        families: tuple[ReducedFamily, ...] | None,
    ) -> tuple[
        ReducedSet | MissingOutcomeReducedSet,
        dict[str, list[SuperLearnerDiagnostics]],
        tuple[ReducedSet | MissingOutcomeReducedSet, ...],
        tuple[ReducedSet, ...],
    ]:
        """:meth:`_fit_reduced` with its learners resolved."""
        if (
            not data.composite_view
            and missing_data_route(self, data) == "randomized_missing_outcome"
        ):
            reduced, diagnostics = fit_missing_outcome_reduced(
                data,
                nuisance,
                regression_learner=regression,
                classification_learner=classification,
                mechanism_residual_learner=mechanism_residual,
                g_bounds=g_bounds,
                missingness_bound=(
                    self.nuisance_bound if missingness_bound is None else missingness_bound
                ),
                n_jobs=self.n_jobs,
                kept_roles=kept_roles,
            )
            return reduced, diagnostics, (), ()
        return fit_reduced(
            data,
            nuisance,
            regression_learner=regression,
            classification_learner=classification,
            mechanism_residual_learner=mechanism_residual,
            g_bounds=g_bounds,
            reduction=self.reduction,
            crossfit="foldwise" if self._foldwise(data) else "pooled",
            families=families,
            # Off the object handed in rather than off ``self``, so that a refit inside the
            # alternation predicts at the companion designs that round's state implies --
            # `_reduction_inputs` is what writes them there.
            companion=nuisance.companion,
            n_jobs=self.n_jobs,
            # A difference-scale projection weights Q_r and g_{r,2} by each basis term
            # (P1 PR 3); the arm means pass no basis and are unchanged.
            basis=(
                None
                if nuisance.effect_modification is None
                else np.asarray(nuisance.effect_modification.design, dtype=float)
            ),
            kept_roles=kept_roles,
        )

    def _resolve_estimands_for_data(self, data: CausalData) -> Preflight:
        """Refuse unsupported DR-TMLE compositions before drawing any folds.

        A weight-tilted missing-outcome fit appends its condition to the returned
        :class:`~cleverly._support.Preflight` and runs labelled experimental.
        """
        resolved = super()._resolve_estimands_for_data(data)
        conditions = list(resolved.conditions)
        self._check_drtmle(data, resolved.estimands, conditions)
        return Preflight(resolved.estimands, tuple(conditions))

    def _check_policies(self, data: CausalData) -> None:
        """Refuse a continuous dose before the shift check can suggest a shift.

        ``TMLE._check_policies`` runs first in the preflight, and it answers a dose with no
        ``policies=`` by suggesting one, which DRTMLE does not fit.
        """
        if not data.has_arms:
            refuse_unsupported("continuous")
        super()._check_policies(data)

    def _check_drtmle(
        self, data: CausalData, estimands: Sequence[str], conditions: list[Refusal] | None = None
    ) -> None:
        """The refusals that run before any learner of a fit or a refit, each by name.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        estimands : sequence of str
            Resolved targets for this fit or replicate.
        conditions : list of Refusal or None, default None
            Where the group-A conditions go. The check at the nuisance hook passes ``None``,
            because the preflight already collected them.
        """
        if isinstance(self, CTMLE):
            raise CapabilityError(
                "DRTMLE and CTMLE are not combined, and the reason is a derivation rather "
                "than plumbing. A reduced-dimension regression conditions on g-hat *as a "
                "covariate*, and C-TMLE's g-hat is deliberately not an estimate of g_0, "
                "the collaborative point being that g need only adjust for what Qbar "
                "missed. C-TMLE also scores its path by the cross-validated loss of the "
                "targeted Qbar, so the criterion choosing g-hat presupposes that Qbar is "
                "informative, which is precisely the case this variant insures against.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative="Fit DRTMLE or CTMLE alone.",
                roadmap="F5",
            )
        self._refuse_foldwise_folds(data)
        self._refuse_one_step_foldwise(data)
        if not data.has_arms:
            refuse_unsupported("continuous")
        if data.has_intermediate:
            raise CapabilityError.from_refusal(_INTERMEDIATE_REFUSAL)
        if self.effect_modification is not None:
            # The projection resolves its own target (P1 PR 3): the arm-mean estimand list
            # and its ATT and ATC refusal do not apply.
            refusal = projection_refusal(self, data)
            if refusal is not None:
                raise CapabilityError.from_refusal(refusal)
        route = missing_data_route(self, data)
        if self.guard and self.reduction == "bivariate" and route == "randomized_missing_outcome":
            raise CapabilityError(
                "reduction='bivariate' is the complete-outcome construction. The "
                "randomized missing-outcome theorem uses its own five reductions.",
                reason=RefusalReason.API_REDIRECTION,
                alternative=(
                    "Use reduction='univariate' (the setting is replaced by that construction)."
                ),
            )
        # Under mechanism_law="sample" beside weights the mechanism is estimated, and the
        # reduced regressions, fold slabs and companion slabs read a declared one as fixed.
        if data.known_treatment is not None and not divides_by_declaration(data):
            if self.guard:
                raise CapabilityError.from_refusal(KNOWN_SAMPLE_DRTMLE_GUARD_REFUSAL)
            if self.evaluation is not None:
                raise CapabilityError.from_refusal(KNOWN_SAMPLE_DRTMLE_EVALUATION_REFUSAL)
        # The companion's mechanism must be its own declaration: no model is fitted to
        # predict it there.
        if (
            data.known_treatment is not None
            and self.evaluation is not None
            and not self._companion_declares_mechanism(data)
        ):
            raise CapabilityError.from_refusal(KNOWN_EVALUATION_REFUSAL)
        if route == "randomized_missing_outcome" and self.guard and set(self.guard) != {"Q", "g"}:
            raise CapabilityError(
                "missing-outcome DRTMLE requires guard=('Q', 'g'): Díaz & van der "
                "Laan's algorithm jointly targets the treatment, observation and "
                "outcome correction blocks, and no partial-guard theorem is claimed.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative="Use guard=('Q', 'g').",
                roadmap="F5",
            )
        # At every guard, including ``guard=()``. That fit is a plain TMLE on the
        # cross-fitted missing-outcome surface, which only ordinary TMLE's audited
        # stacked contract admits, so it must not fit here outside that contract. The
        # guarded checks above keep their order, so a guarded fit meets the same first
        # refusal as before.
        if _missing_crossfit(data, self.cross_fit):
            raise CapabilityError(
                "the published missing-outcome DR-TMLE theorem uses Donsker conditions and "
                "does not establish its cross-validated extension.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative=("Pass cross_fit=False (CrossFitting(enabled=False) on DRTMLEMethod)."),
                roadmap="F21",
            )
        if route == "randomized_missing_outcome" and self.guard:
            if data.is_weighted and conditions is not None:
                conditions.append(
                    Refusal(
                        RefusalReason.IMPLEMENTATION_GAP,
                        "Missing-outcome DRTMLE is not certified for a weight-tilted target law.",
                        alternative="Drop weights= or fit a plain TMLE.",
                        roadmap="X62",
                    )
                )
            # In sample only (refused above under cross-fitting), so reduced_crossfit=
            # has no effect here and is not asked.
            if self.evaluation is not None:
                raise CapabilityError(
                    "missing-outcome DRTMLE supports the published construction only; "
                    "evaluation= is not certified.",
                    reason=RefusalReason.IMPLEMENTATION_GAP,
                    alternative="Drop evaluation=.",
                    roadmap="X62",
                )
        if route == "composite" and self.guard and self.evaluation is not None:
            refusal = COMPOSITE_EVALUATION_REFUSAL
            raise CapabilityError(
                "the composite-indicator DR-TMLE for an observational missing outcome or "
                f"treatment does not take these settings. {refusal.condition}",
                reason=refusal.reason,
                alternative=refusal.alternative,
                roadmap=refusal.roadmap,
            )
        if self.effect_modification is not None:
            if self.guard:
                self._refuse_classifier_regression_slots(route, data)
            return
        if data.has_missing_treatment and (self.estimands is None or self.estimands == "all"):
            # The shared preflight drops these from the default and "all" lists only later.
            estimands = tuple(name for name in estimands if name not in unidentified_targets())
        outside = [name for name in estimands if name not in MEAN_GROUP_ESTIMANDS]
        if outside:
            raise CapabilityError(
                f"DRTMLE does not support estimand(s) {outside}: the reduced-dimension "
                "regressions are derived for the counterfactual means, and the ATT and ATC "
                "clever covariates are a propensity odds conditioning on a random event, "
                "a different score equation with its own reductions to derive.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative=(
                    "Request them from a plain TMLE, or set "
                    f"estimands={sorted(MEAN_GROUP_ESTIMANDS)!r}."
                ),
                roadmap="F5",
            )
        if self.guard:
            self._refuse_classifier_regression_slots(route, data)
        decision = self._arm_decision(data)
        if decision is not None and decision.fallback:
            self._check_arm_weights(data, estimands, require_present=True)

    def _refuse_classifier_regression_slots(self, route: str, data: CausalData) -> None:
        """Refuse a classifier that would fit a signed reduced regression, before any learner.

        A ``None`` regression slot resolves to ``outcome_learner``. A binary outcome often
        has a classifier there, and a classifier cannot fit :math:`Q_r` or :math:`g_{r,2}`.
        """
        if self.effect_modification is not None and not self.guard_in_force(data):
            return
        slots = [("reduced_outcome_learner", self.reduced_outcome_learner, "Q_r")]
        if route == "randomized_missing_outcome":
            slots.append(
                (
                    "reduced_mechanism_residual_learner",
                    self.reduced_mechanism_residual_learner,
                    "r_a and r_m",
                )
            )
        elif "gr2" in (
            self._requested_families()
            if self.effect_modification is None
            else self.reduced_families(data)
        ):
            slots.append(
                (
                    "reduced_mechanism_residual_learner",
                    self.reduced_mechanism_residual_learner,
                    "g_{r,2}",
                )
            )
        for name, learner, regression in slots:
            resolved = self.outcome_learner if learner is None else learner
            source = f"{name}=None takes outcome_learner=, which" if learner is None else f"{name}="
            if _is_parametric_outcome(resolved):
                raise CapabilityError(
                    f"{source} is a ParametricOutcome, which models the outcome on the "
                    "treatment columns followed by the covariates. The reduced regression "
                    f"{regression} reads one fitted nuisance column and no treatment column, so "
                    "that model cannot fit it.",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative=(
                        f"Pass a regressor that takes any design as {name}=, such as "
                        "LinearRegression(). The two regression slots resolve independently."
                    ),
                )
            if not _is_classifier(resolved):
                continue
            raise CapabilityError(
                f"{source} is a classifier. The reduced regression {regression} has a "
                "signed target, so it needs a regressor.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative=(
                    f"Pass a regressor as {name}=, such as LinearRegression(). The two "
                    "regression slots resolve independently."
                ),
            )


def _is_parametric_outcome(learner: Any) -> bool:
    """Whether a learner is :class:`~cleverly.learners.ParametricOutcome`, whose design is fixed."""
    from ..learners.parametric import ParametricOutcome

    return isinstance(learner, ParametricOutcome)


def _is_classifier(learner: Any) -> bool:
    """Whether an explicitly passed learner predicts classes."""
    if learner is None:
        return False
    if getattr(learner, "task", None) == "classification":
        return True
    return estimator_type(learner) == "classifier"


def _field_role(value: object, field: str, fallback: str | None = None) -> str:
    """The method field a reduced learner is read from: its own, or the primary it falls back to."""
    if value is not None:
        return f"reduced_{field}_learner"
    return f"{fallback or field}_learner"
