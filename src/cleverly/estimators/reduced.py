r"""Reduced-dimension regressions for doubly-robust nonparametric inference.

Every interval this package reports is valid when the second-order remainder is
negligible, which needs *both* nuisances converging fast enough.  ``drtmle``
(van der Laan 2014; Benkeser, Carone, van der Laan & Gilbert 2017; Benkeser & Hejazi
2023) estimates the part of that remainder's first-order term that is a function of the
consistent nuisance, with regressions of each nuisance's residual on the *other* nuisance,
and solves their score equations too.  With one nuisance wrong, the interval is then valid
only in the cases ``docs/technical-reference/dr-tmle/theorem.md`` lists ("The conditioning
terms are linear in one error").

This module fits those regressions and nothing here solves anything: the extra score
equations, the alternation they need and the influence curve they change live in
:mod:`cleverly.estimators.targeting` and :mod:`cleverly.inference.influence`, and
:class:`~cleverly.DRTMLE` is what assembles the three.  (This paragraph once ended *"so no
estimator reaches this yet"*, which was true for one commit and has not been since.)

**These three are the only nuisances a learner fits in the validation study**, whose two
primaries are injected analytic sequences -- and their consistency is the theorem premise
that study did not establish.  ``reduced_outcome_learner=``,
``reduced_treatment_learner=`` and ``reduced_mechanism_residual_learner=`` are therefore not
a tuning detail.  Under
``docs/technical-reference/dr-tmle/``, ``nuisance-conditions.md`` states the conditions
they have to meet, and ``validation-programme.md`` records that the reference study for
the reduced
regressions did not establish them.

Written in this package's notation, with :math:`1_a = 1\{A = a\}` and both reduced
mechanisms defined relative to a *given* :math:`\hat{\bar Q}` and :math:`\hat g`,

.. math::

    Q_r(a, w)    &= E[\, Y - \hat{\bar Q}(a, W) \mid A = a,\ \hat g(a|W) = \hat g(a|w) ] \\
    g_{r,1}(a|w) &= P(\, A = a \mid \hat{\bar Q}(a, W) = \hat{\bar Q}(a, w) ) \\
    g_{r,2}(a|w) &= E[\, \{1_a - \hat g(a|W)\}/\hat g(a|W)
                        \mid \hat{\bar Q}(a, W) = \hat{\bar Q}(a, w) ]

Each is univariate: a regression on one column, that column being the other nuisance's
out-of-fold prediction.  That is the whole construction, and
:mod:`tests.unit.test_remainder_drtmle` is where the arithmetic it has to satisfy is
pinned.  What survives a solved score equation is a **product** of the reduced
regression's error with a primary nuisance error only when the consistent nuisance's error
keeps the level sets of its truth, or on a law where the term vanishes.  Otherwise a term
linear in that error remains, because the reduction conditions on the estimated nuisance
and the remainder on the true one as well (``theorem.md``, the conditioning terms;
``tests/unit/test_conditioning_remainder_drtmle.py``).

Randomized missing-outcome inference uses a different five-regression state, implemented by
:func:`fit_missing_outcome_reduced`.  It deliberately keeps the treatment and observation
mechanisms separate, as the Díaz & van der Laan (2017) targeting algorithm does.  It loops
over the arms at any number of them: arm ``a``'s five regressions read only that arm's
columns, which is the paper's construction applied to the indicator ``1{A = a}``.

**Why a residual regression is not degenerate here.**  :math:`Q_r` and :math:`g_{r,2}` are
identically zero when the nuisance they are residuals of is right -- row by row, not merely
on average.  So under an exact law with a saturated learner all of this vanishes and the
estimator reproduces ``TMLE`` exactly, which is why no ``test_influence_gateaux*`` module
can see whether it is built correctly and why the tests for this module hand it nuisances
that are wrong on purpose.  :math:`g_{r,1}` is the exception and the trap: it is a
probability, it does not vanish, and it sits in a denominator whose numerator does.  The R
source names it ``grn2`` where the paper calls it ``gr1``, and ``grn1`` where the paper
calls it ``gr2``.  So an *equation* read out of one and checked against the other is
inverted and still plausible.  The names here follow the paper.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray, Learner
from ..data.causal_data import CausalData
from ..exceptions import CapabilityError, CleverlyError, RefusalReason
from ..fluctuation.iterative import InitialFit
from ..learners._fitting import Task, predict_mean
from ..learners._keeping import file_fit, held_out, kept_as, next_round
from ..learners.crossfit import _POST_DRAW_REMEDY
from ..learners.super_learner import SuperLearnerDiagnostics
from ..utils.bounds import bound
from ..utils.parallel import map_parallel
from ._dr_entry import PredictionBatch
from ._nuisance import (
    _CROSS_FIT_REMEDY,
    CompanionEstimates,
    ConstantFit,
    InnerDesigns,
    NuisanceEstimates,
    Propensity,
    _evaluation_batch,
    _evaluation_stratum,
    cross_fit_companion,
    design_row_units,
    fit_on_rows,
    isolated_evaluation,
)
from ._strata import companion_stratum_codes
from ._treatment_policy import EntryAudit, TreatmentPolicy, population_mask, training_mask

__all__ = [
    "REDUCED_CROSSFITS",
    "MissingOutcomeReducedSet",
    "ReducedFamily",
    "ReducedSet",
    "fit_missing_outcome_reduced",
    "fit_reduced",
    "reduced_designs",
    "refuse_unsupported",
]

#: The reductions the sources derive.  ``"univariate"`` is Benkeser et al.'s three
#: univariate regressions and ``drtmle``'s default; ``"bivariate"`` is van der Laan
#: (2014)'s original :math:`g_r(a|w) = P(A = a \mid \hat{\bar Q}, \hat g)` in place of
#: the pair of reduced mechanisms.
REDUCTIONS = ("univariate", "bivariate")

#: How fold ``k``'s reduced regressions are kept apart from fold ``k``'s data.
#: ``"foldwise"`` (the :class:`~cleverly.DRTMLE` default) trains fold ``k`` on a slab of
#: primary arrays from models that left fold ``k`` out, and the alternation tilts that slab
#: along its own covariate.  So, given the ``epsilon`` history, no array fold ``k``'s reduced
#: regressions train on depends on fold ``k``'s data.  The pooled ``epsilon`` is solved on
#: every row, fold ``k`` included.  ``"pooled"``
#: reuses the primary split as it stands, which is R ``drtmle``'s ``cvFolds`` construction:
#: fold ``k``'s data reach its own reduced predictions through the other folds' designs,
#: targets and tilts.
REDUCED_CROSSFITS = ("foldwise", "pooled")

#: One complete-outcome reduced-regression family.  A refit inside the alternation asks
#: for only the family its next score equation consumes; an initial fit asks for all of
#: them.  Kept separate from ``REDUCTIONS`` because that name selects the univariate or
#: bivariate construction, not one regression within it.
ReducedFamily = Literal["qr", "gr1", "gr2"]


@dataclass(frozen=True)
class ReducedFamilySpec:
    """Declarative learner and sampling contract for one reduced regression.

    ``learner`` names the slot that fits the family.  ``"outcome"`` is the outcome-side
    regression :math:`Q_r`, ``"treatment"`` the probability :math:`g_{r,1}`, and
    ``"mechanism_residual"`` the signed mechanism residual :math:`g_{r,2}`.  :math:`g_{r,2}`
    is a treatment-side regression with a regression task, so it has a slot of its own: R
    ``drtmle`` fits it with its ``gr`` learner, beside :math:`g_{r,1}`, and never with the
    :math:`Q_r` learner.
    """

    name: ReducedFamily
    learner: Literal["outcome", "treatment", "mechanism_residual"]
    task: Task
    clip: tuple[float, float] | None
    observed_arm_only: bool = False


REDUCED_FAMILY_SPECS: tuple[ReducedFamilySpec, ...] = (
    ReducedFamilySpec("qr", "outcome", "regression", None, observed_arm_only=True),
    ReducedFamilySpec("gr1", "treatment", "classification", (0.0, 1.0)),
    ReducedFamilySpec("gr2", "mechanism_residual", "regression", None),
)


def _replace_families(base: ReducedSet, fresh: dict[ReducedFamily, FloatArray]) -> ReducedSet:
    """Carry omitted families without hiding their types behind dynamic keywords."""
    return replace(
        base,
        qr=fresh.get("qr", base.qr),
        gr1=fresh.get("gr1", base.gr1),
        gr2=fresh.get("gr2", base.gr2),
    )


def refuse_unsupported(kind: str, detail: str = "") -> None:
    """Raise for a reduction or a fit this module will not fake.

    Kept here rather than at the caller for reductions whose derivation does not exist.
    """
    if kind == "continuous":
        raise CapabilityError(
            "the reduced-dimension regressions read a per-arm mechanism g(a | W), and a "
            "continuous dose has no arms to index by: the mechanism is a conditional "
            "density and the reduction would have to condition on it rather than on a "
            "probability. That is a different derivation, not a wider loop.",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative="Fit TMLE on the continuous dose.",
            roadmap="F5",
        )
    raise ValueError(f"unknown refusal {kind!r}")


@dataclass(frozen=True)
class ReducedSet:
    r"""The reduced-dimension regressions, evaluated at every row and every arm.

    Holds arrays and no callables, for the reason
    :class:`~cleverly.interventions.IPSISet` does: everything reached through
    :meth:`~cleverly.estimators.TMLE.retarget` -- the truncation curve, the MNAR tilt, a
    result read back from disk -- must target what the fit declared without any learner
    being refit.

    Attributes
    ----------
    qr:
        ``(n, K)``, :math:`Q_r(a, W_i)` with columns in :attr:`arms` order.  On the
        ``[0, 1]`` **scaled** outcome, because it is a residual of
        :class:`~cleverly.fluctuation.iterative.InitialFit`, which is.  A projection's set
        is ``(n, K, p)``: entry ``[:, k, j]`` is :math:`Q_{r,j}(a_k, W_i)`, the regression
        of :math:`\varphi_j(V)\{Y - \hat{\bar Q}(a, W)\}` (:func:`fit_reduced`'s
        ``basis``).
    gr1:
        ``(n, K)``, :math:`g_{r,1}(a | W_i)`.  A probability, and the only array here
        with a denominator role -- stored **untruncated** and bounded at read time by
        :meth:`bounded_gr1`, exactly as :class:`~cleverly.estimators._nuisance.Propensity`
        is and for the same reason: a sensitivity sweep must be able to re-truncate
        without refitting.
    gr2:
        ``(n, K)``, :math:`g_{r,2}(a | W_i)`.  Signed, and not a probability -- clipping
        it into ``[0, 1]`` would floor every negative value at zero and return a perfectly
        plausible array.  This regression exists only for ``reduction="univariate"``;
        the bivariate construction stores ``NaN`` here so accidental use fails loudly.
        ``(n, K, p)`` on a projection's set, like :attr:`qr`: the regression of
        :math:`\varphi_j(V)\{1_a - \hat g(a|W)\}/\hat g(a|W)`.
    arms:
        The arm codes every column above is keyed by, in column order.  The same tuple
        :attr:`~cleverly.estimators._nuisance.NuisanceEstimates.arms` reports.
    g_bounds:
        The resolved reduced probability bounds. When present, ``treatment_policy``
        records the distinct treatment rule at the vintage of the regressions.
    reduction:
        Which of :data:`REDUCTIONS` produced them.
    """

    qr: FloatArray
    gr1: FloatArray
    gr2: FloatArray
    arms: tuple[float, ...]
    g_bounds: tuple[float, float]
    reduction: str = "univariate"

    treatment_policy: TreatmentPolicy | None = None
    entry_audit: tuple[EntryAudit, ...] = ()
    evaluation_failure: dict[str, object] | None = None

    def __post_init__(self) -> None:
        if self.reduction not in REDUCTIONS:
            raise ValueError(f"reduction must be one of {list(REDUCTIONS)}; got {self.reduction!r}")
        k = len(self.arms)
        shapes = {
            name: np.asarray(getattr(self, name), dtype=float).shape
            for name in ("qr", "gr1", "gr2")
        }
        # A projection's set carries one term axis on the two weighted families (P1 PR 3);
        # g_{r,1} is unweighted and stays (n, K).
        terms = shapes["qr"][2:] if len(shapes["qr"]) == 3 else ()
        for name, shape in shapes.items():
            expected = (k, *terms) if name != "gr1" else (k,)
            if len(shape) != 1 + len(expected) or shape[1:] != expected:
                raise ValueError(
                    f"{name} must be (n, {', '.join(str(e) for e in expected)}) for arms "
                    f"{list(self.arms)}; got shape {shape}"
                )
        if terms and self.reduction != "univariate":
            raise ValueError(
                f"an (n, K, p) reduced set must be univariate; got reduction={self.reduction!r}"
            )
        if len({shape[0] for shape in shapes.values()}) != 1:
            raise ValueError(f"the three reduced regressions disagree about n: {shapes}")
        if not np.all(np.isfinite(self.qr)) or not np.all(np.isfinite(self.gr1)):
            raise ValueError("qr and gr1 must contain only finite values")
        gr2 = np.asarray(self.gr2, dtype=float)
        if self.reduction == "univariate" and not np.all(np.isfinite(gr2)):
            raise ValueError("gr2 must be finite for reduction='univariate'")
        if self.reduction == "bivariate" and not np.all(np.isnan(gr2)):
            raise ValueError("gr2 is absent for reduction='bivariate' and must be stored as NaN")

    @property
    def n(self) -> int:
        return int(np.asarray(self.qr).shape[0])

    @property
    def n_terms(self) -> int | None:
        """The basis terms of a projection's set, or ``None`` for the arm-mean set."""
        shape = np.asarray(self.qr).shape
        return int(shape[2]) if len(shape) == 3 else None

    def column_for(self, arm: float) -> int:
        """Index of the column holding the regressions for ``arm``."""
        match = [j for j, level in enumerate(self.arms) if level == float(arm)]
        if not match:
            raise KeyError(f"arm {float(arm)!r} is not one of {list(self.arms)}")
        return match[0]

    def bounded_gr1(self, bounds: tuple[float, float]) -> FloatArray:
        r""":attr:`gr1` truncated into ``bounds``, ``(n, K)``.

        Column by column and **not** complemented across the arms, which is where this
        departs from :meth:`~cleverly.estimators._nuisance.Propensity.bounded`'s two-arm
        rule: :math:`g_{r,1}(1|w)` and :math:`g_{r,1}(0|w)` condition on *different*
        designs -- :math:`\hat{\bar Q}(1, W)` and :math:`\hat{\bar Q}(0, W)` -- so they
        are two separate regressions rather than one probability and its complement, and
        they do not sum to one even before any truncation.
        """
        return bound(self.gr1, float(bounds[0]), float(bounds[1]))


@dataclass(frozen=True)
class MissingOutcomeReducedSet:
    r"""The five univariate regressions in Díaz & van der Laan (2017).

    Every array is ``(n, K)`` and indexed by :attr:`arms`.  ``gamma_a`` and
    ``gamma_m`` are probabilities; ``r_a``, ``r_m`` and ``e`` are signed
    conditional residual means.  The two bounds are recorded because ``r_a`` and
    ``r_m`` are fitted to targets that already divide by the primary mechanisms.
    """

    gamma_a: FloatArray
    gamma_m: FloatArray
    r_a: FloatArray
    r_m: FloatArray
    e: FloatArray
    arms: tuple[float, ...]
    g_bounds: tuple[float, float]
    missingness_bound: float
    reduction: str = "missing_outcome"

    def __post_init__(self) -> None:
        k = len(self.arms)
        shapes = {
            name: np.asarray(getattr(self, name), dtype=float).shape
            for name in ("gamma_a", "gamma_m", "r_a", "r_m", "e")
        }
        for name, shape in shapes.items():
            if len(shape) != 2 or shape[1] != k:
                raise ValueError(
                    f"{name} must be (n, {k}) for arms {list(self.arms)}; got shape {shape}"
                )
        if len({shape[0] for shape in shapes.values()}) != 1:
            raise ValueError(f"the five missing-outcome reductions disagree about n: {shapes}")

    @property
    def n(self) -> int:
        return int(np.asarray(self.e).shape[0])

    def bounded_gamma_a(self, bounds: tuple[float, float]) -> FloatArray:
        return bound(self.gamma_a, float(bounds[0]), float(bounds[1]))

    def bounded_gamma_m(self, lower: float) -> FloatArray:
        return bound(self.gamma_m, float(lower), 1.0)


def fit_missing_outcome_reduced(
    data: CausalData,
    nuisance: NuisanceEstimates,
    *,
    regression_learner: Learner,
    classification_learner: Learner,
    mechanism_residual_learner: Learner,
    g_bounds: tuple[float, float],
    missingness_bound: float,
    n_jobs: int = 1,
    kept_roles: Mapping[str, str] | None = None,
) -> tuple[MissingOutcomeReducedSet, dict[str, list[SuperLearnerDiagnostics]]]:
    r"""Fit the five reduced nuisances for a randomized trial with MAR outcomes.

    This path is deliberately separate from :func:`fit_reduced`: the paper targets
    the treatment and observation mechanisms separately.  Collapsing them into the
    event ``A=a, Delta=1`` proves an algebraic identity for two correction terms but
    does not fit the five functions or solve the three mechanism-side scores the
    published theorem assumes.

    ``regression_learner`` fits the outcome residual ``e``, ``classification_learner`` the
    probabilities ``gamma_a`` and ``gamma_m``, and ``mechanism_residual_learner`` the signed
    mechanism residuals ``r_a`` and ``r_m``, as :func:`fit_reduced` routes :math:`g_{r,2}`.
    """
    if nuisance.missingness is None:
        raise ValueError("missing-outcome reductions need a fitted observation mechanism")

    scaled = nuisance.scaler.scale(data.outcome)
    observed = np.asarray(data.observed, dtype=bool)
    treatment = np.asarray(data.treatment, dtype=float)
    g_a = nuisance.bounded_propensity(g_bounds)
    raw_g_a = np.asarray(nuisance.propensity.values, dtype=float)
    bounded_m = nuisance.bounded_missingness(missingness_bound)
    assert bounded_m is not None
    g_m = np.asarray(bounded_m, dtype=float)
    raw_g_m = np.asarray(nuisance.missingness, dtype=float)
    diagnostics: dict[str, list[SuperLearnerDiagnostics]] = {
        name: [] for name in ("gamma_a", "gamma_m", "r_a", "r_m", "e")
    }
    columns: dict[str, list[FloatArray]] = {name: [] for name in diagnostics}
    # Every alternation iteration refits all five, so one count numbers the iteration.
    round_ = next_round("reduced")

    batch = PredictionBatch(
        data,
        population_mask(data),
        "randomized_missing",
        "entry" if nuisance.reduced is None else "refit",
    )
    for j, arm in enumerate(nuisance.arms):
        indicator = (treatment == float(arm)).astype(float)
        at_arm = np.asarray(indicator == 1.0, dtype=bool)
        complete = at_arm & observed
        q_a = np.asarray(nuisance.outcome.arms[arm], dtype=float)
        joint = np.asarray(g_a[:, j] * g_m[:, j], dtype=float)
        joint_design = np.asarray(raw_g_a[:, j] * raw_g_m[:, j], dtype=float)
        roles: tuple[
            tuple[
                str,
                Learner,
                Task,
                FloatArray,
                FloatArray,
                BoolArray | None,
                tuple[float, float] | None,
            ],
            ...,
        ] = (
            ("gamma_a", classification_learner, "classification", q_a, indicator, None, (0.0, 1.0)),
            (
                "gamma_m",
                classification_learner,
                "classification",
                q_a,
                observed.astype(float),
                at_arm,
                (0.0, 1.0),
            ),
            (
                "r_a",
                mechanism_residual_learner,
                "regression",
                q_a,
                (indicator - g_a[:, j]) / g_a[:, j],
                None,
                None,
            ),
            (
                "r_m",
                mechanism_residual_learner,
                "regression",
                q_a,
                (observed.astype(float) - g_m[:, j]) / joint,
                at_arm,
                None,
            ),
            ("e", regression_learner, "regression", joint_design, scaled - q_a, complete, None),
        )
        for name, learner, task, design, target, fit_mask, clip in roles:
            with kept_as(
                nuisance=name, arm=float(arm), round=round_, role=_kept_role(kept_roles, name)
            ):
                values, _ = _reduced_column(
                    learner,
                    design=design,
                    target=target,
                    training=None,
                    companion=None,
                    fit_mask=fit_mask,
                    data=data,
                    nuisance=nuisance,
                    task=task,
                    clip=None,
                    n_jobs=n_jobs,
                    diagnostics=diagnostics[name],
                )
                batch.check(name, values, arm=arm, probability=clip is not None)
                columns[name].append(values)

    return (
        MissingOutcomeReducedSet(
            gamma_a=np.column_stack(columns["gamma_a"]),
            gamma_m=np.column_stack(columns["gamma_m"]),
            r_a=np.column_stack(columns["r_a"]),
            r_m=np.column_stack(columns["r_m"]),
            e=np.column_stack(columns["e"]),
            arms=nuisance.arms,
            g_bounds=(float(g_bounds[0]), float(g_bounds[1])),
            missingness_bound=float(missingness_bound),
        ),
        diagnostics,
    )


def fit_reduced(
    data: CausalData,
    nuisance: NuisanceEstimates,
    *,
    regression_learner: Learner,
    classification_learner: Learner,
    mechanism_residual_learner: Learner,
    g_bounds: tuple[float, float],
    treatment_policy: TreatmentPolicy | None = None,
    safety_route: str | None = None,
    reduction: str = "univariate",
    crossfit: str = "pooled",
    families: Sequence[ReducedFamily] | None = None,
    companion: CompanionEstimates | None = None,
    n_jobs: int = 1,
    basis: FloatArray | None = None,
    kept_roles: Mapping[str, str] | None = None,
) -> tuple[
    ReducedSet,
    dict[str, list[SuperLearnerDiagnostics]],
    tuple[ReducedSet, ...],
    tuple[ReducedSet, ...],
]:
    r"""Fit selected reduced-dimension regressions out of fold, one set per arm.

    Parameters
    ----------
    nuisance:
        The primary fits the reductions are taken *relative to*.  Passing the whole
        object rather than two arrays is what keeps "the mechanism, the outcome
        regression and the split all came from one fit" structural: this reads
        ``nuisance.folds``, so it cannot be handed a mechanism and a split that did not
        come from the same construction.  A shift or an incremental fit builds its
        derived arrays *inside* :func:`~cleverly.estimators._nuisance.fit_nuisances` for
        that same invariant; this is built outside, because it belongs to one variant
        rather than to every fit.
    regression_learner, classification_learner, mechanism_residual_learner:
        Already resolved, as :func:`~cleverly.estimators._nuisance.fit_nuisances` takes
        them.  ``regression_learner`` fits :math:`Q_r`, ``classification_learner`` fits
        :math:`g_{r,1}` (or the bivariate :math:`g_r`), and ``mechanism_residual_learner``
        fits :math:`g_{r,2}`.  :math:`g_{r,1}` is a conditional probability and the other two
        are conditional means of a signed quantity.  :math:`g_{r,2}` is a treatment-side
        regression, so it does not share :math:`Q_r`'s learner: R ``drtmle`` fits it with the
        ``gr`` learner.  The bivariate construction does not use
        ``mechanism_residual_learner``.
    g_bounds:
        The bounds on the reduced treatment probability.
    treatment_policy:
        If supplied, all treatment arrays must already be working probabilities.
        Otherwise the signed target uses the legacy truncation at g_bounds.
    safety_route:
        Guarded routes that retain the existing treatment bounds and check raw reductions.
    crossfit:
        One of :data:`REDUCED_CROSSFITS`.  ``"pooled"`` reuses the primary split as it
        stands (R ``drtmle``'s ``cvFolds``); ``"foldwise"`` reads fold ``k``'s training
        designs and targets off slab ``k`` of
        :attr:`~cleverly.estimators._nuisance.NuisanceEstimates.inner`, whose models left
        fold ``k`` out, and also predicts fold ``k``'s model at every row of that slab.
    families:
        Which regression families to fit. ``None`` fits every family in the selected
        construction and is the initial-fit behavior. A proper subset is a refit inside
        the alternation: omitted arrays are carried from ``nuisance.reduced`` (and from
        ``companion.reduced`` at evaluation rows), so the returned objects remain complete
        :class:`ReducedSet` values rather than partial objects with placeholder arrays.

    companion:
        The fit's primary nuisances at an independent draw, one copy per outer fold.  When
        given, fold ``k``'s reduced model also predicts at the design **fold ``k``'s own**
        companion primary arrays imply -- which is the pairing that makes the returned sets
        fold-conditional functions rather than a mixture of folds.  ``None`` on every fit
        that declared no ``evaluation=``, and that path is bit for bit what it was.
    n_jobs : int
        Workers for the per-fold fits.
    basis : ndarray or None
        ``(n, p)``, the known weights :math:`\varphi(V)` of a conditional contrast's
        projection, or ``None`` for the arm means.  Given it, :math:`Q_r` and
        :math:`g_{r,2}` fit one regression per arm and term, on the targets
        :math:`\varphi_j(V)\{Y - \hat{\bar Q}(a, W)\}` and
        :math:`\varphi_j(V)\{1_a - \hat g(a|W)\}/\hat g(a|W)`, and
        :math:`g_{r,1}` stays one regression per arm: the weight multiplies each
        target and enters no design.  Each :math:`\psi_{j,a} = E[\varphi_j(V)\bar Q(a, W)]`
        is a known-weight mean of an arm regression, so Benkeser et al. (2017) Theorem 1
        holds term by term with the weight carried through every display; the mechanism
        branch's residual is orthogonal to every function of :math:`\bar Q_0`, which is why
        :math:`g_{r,1}` carries no weight (P1 PR 3 plan, 2.1).  The univariate reduction
        only, with no companion.

    Returns
    -------
    The evaluated set, the Super Learner diagnostics keyed by the families fitted, one
    companion set per outer fold (empty without a companion), and one slab set per outer
    fold (empty unless ``crossfit="foldwise"``): fold ``k``'s models at every row of slab
    ``k``, which the alternation needs to tilt that slab along its own covariate.

    Notes
    -----
    **Which folds.**  ``nuisance.folds``, the same split the primary nuisances used, and
    the argument for it is subtler than the obvious one.  A reduced regression's
    *design* is an out-of-fold prediction, so with the split reused, fold ``k``'s reduced
    regression trains on rows ``j`` outside ``k`` whose design :math:`\hat g(W_j)` came
    from a model that *did* see fold ``k`` -- and row ``i``'s own data therefore reaches
    its own prediction through the other rows' design values.  That is
    :mod:`tests.unit.test_crossfit_leakage`'s dependence, arriving through the design
    matrix rather than through the target.

    **Through the target as well**, which this paragraph used to leave out and which
    earlier descriptions of the construction left out after it. :math:`Q_r`'s target is a
    residual of
    :math:`\hat{\bar Q}` and :math:`g_{r,2}`'s is a quotient by :math:`\hat g`, so both
    halves of two of these three regressions are generated regressors.  Only
    :math:`g_{r,1}`'s target -- the arm indicator -- is data.  A construction that replaced
    the designs and left the targets alone would remove half the dependence and report
    itself as having removed it all; :func:`_roles` builds design and target off one pair of
    primary arrays so that cannot happen quietly.

    Drawing an independent split for these regressions removes **none** of it: the
    contamination is in what the training rows carry, not in which rows are trained on, so
    a second split changes nothing and loses the alignment with the fits it is a reduction
    of.  Per-fold designs -- predict :math:`\hat g^{(-k)}` at *every* row -- do remove it
    and cost more than they buy: the training designs would be that model's *in-sample*
    predictions and the test design its out-of-sample one, and a reduced regression is a
    regression **of** the design, so it trades a second-order dependence for a first-order
    covariate shift.  So the split is reused, which is also what ``drtmle`` does, and
    ``groups`` is forwarded so that the claim ``test_crossfit_leakage`` actually states --
    a model must not train on rows standing in for the ones it predicts -- holds at the
    level it is stated.

    **The pooled reuse is not second order in practice.**  Under ``crossfit="pooled"`` fold
    ``k`` trains on the other folds' production arrays, whose models trained on fold ``k``,
    and on rows tilted along covariates built from those folds' reduced regressions.  X83
    measured the resulting bias at +0.23 SD of the ATE at n = 2,000 on the canonical law.
    ``crossfit="foldwise"`` trains fold ``k`` on its slab instead (``nuisance.inner``),
    whose arrays at the training rows never saw fold ``k`` given the ``epsilon`` history, and
    returns the slab's own reduced sets as the fourth
    element so the alternation can tilt each slab along its own covariate.
    ``docs/technical-reference/dr-tmle/targeting.md`` carries the argument, its three
    conditions and which learners meet them.

    The signed target is fixed when each regression is fitted. Complete Q-guard
    fits use the current working treatment probability in both the index and the
    quotient. A sensitivity retarget holding these regressions fixed cannot change
    the targets they were fitted to.
    """
    if reduction not in REDUCTIONS:
        raise ValueError(f"reduction must be one of {list(REDUCTIONS)}; got {reduction!r}")
    if data.is_continuous_treatment:
        refuse_unsupported("continuous")
    if crossfit not in REDUCED_CROSSFITS:
        raise ValueError(f"crossfit must be one of {list(REDUCED_CROSSFITS)}; got {crossfit!r}")
    available: tuple[ReducedFamily, ...] = (
        ("qr", "gr1", "gr2") if reduction == "univariate" else ("qr", "gr1")
    )
    selected = available if families is None else tuple(families)
    if not selected:
        raise ValueError("families must name at least one reduced-regression family")
    unknown = [name for name in selected if name not in available]
    if unknown:
        raise ValueError(
            f"families must be drawn from {list(available)} for reduction={reduction!r}; "
            f"got {unknown}"
        )
    if len(set(selected)) != len(selected):
        raise ValueError(f"families names a reduced-regression family twice: {list(selected)}")
    terms: FloatArray | None = None
    if basis is not None:
        terms = np.asarray(basis, dtype=float)
        if terms.ndim != 2 or terms.shape[0] != data.n:
            raise ValueError(f"basis must be (n, p) with n = {data.n}; got {terms.shape}")
        if reduction != "univariate":
            raise ValueError(
                "a projection's reduced regressions exist for the univariate reduction"
            )
        if companion is not None:
            raise ValueError("a projection's reduced regressions take no evaluation companion")
    partial = set(selected) != set(available)
    base = nuisance.reduced if isinstance(nuisance.reduced, ReducedSet) else None
    if partial and (base is None or base.reduction != reduction):
        raise ValueError(
            "a partial reduced-regression refit needs nuisance.reduced from the same "
            "construction so omitted families can be carried forward"
        )
    inner = nuisance.inner if crossfit == "foldwise" else None
    if crossfit == "foldwise":
        if inner is None:
            raise ValueError(
                "crossfit='foldwise' needs the fold-free primary slabs on "
                "NuisanceEstimates.inner, and this object carries none. They are built by "
                "fit_inner_designs at the initial fit; a refit that dropped them would be "
                "pooled while reporting itself as foldwise."
            )
        if inner.n_folds != nuisance.folds.n_folds:
            # The designs are keyed to *a* split -- entry `k` is what left outer fold `k`
            # out -- so a mismatch means they were built against a different one, and every
            # fold would then train on arrays keyed to somebody else's partition. It
            # cannot happen through `DRTMLE`, where one `_nuisances` call builds both; it can
            # through `fit_reduced` directly, and a wrong answer here would look entirely
            # ordinary.
            raise ValueError(
                f"the fold-free designs cover {inner.n_folds} outer folds and this fit's "
                f"split has {nuisance.folds.n_folds}; they were built against a different "
                "split and reusing them would nest each fold inside the wrong partition"
            )
    arms = nuisance.arms

    if companion is not None and companion.n_folds != nuisance.folds.n_folds:
        raise ValueError(
            f"the companion covers {companion.n_folds} outer folds and this fit's split has "
            f"{nuisance.folds.n_folds}; fold k's reduced model predicts at fold k's own "
            "companion design, so a mismatch would pair a model with another fold's arrays"
        )
    if partial and inner is not None and len(inner.reduced) != inner.n_folds:
        raise ValueError(
            "a partial foldwise refit needs one current slab reduced set per outer fold so "
            "omitted families can be carried forward"
        )
    if partial and companion is not None and len(companion.reduced) != companion.n_folds:
        raise ValueError(
            "a partial reduced-regression refit at evaluation rows needs one current "
            "companion reduced set per outer fold so omitted families can be carried forward"
        )
    scaled = nuisance.scaler.scale(data.outcome)
    companion_strata = (
        None
        if companion is None or data.strata is None
        else companion_stratum_codes(data, companion.data)
    )
    # Foldwise storage is evaluation rows followed by training rows. Under
    # a guarded fit these are separate prediction calls on each model.
    isolate = treatment_policy is not None or safety_route is not None
    stage = "entry" if nuisance.reduced is None else "refit"
    evaluation_failure: dict[str, object] | None = None
    m = 0 if companion is None else companion.data.n
    if inner is not None and data.strata is not None:
        own = np.asarray(data.strata)
        companion_strata = (
            own if companion_strata is None else np.concatenate([companion_strata, own])
        )
    names = selected
    # The alternation refits one family at a time, so each family counts its own rounds:
    # round ``r`` of every family is the ``r``-th alternation iteration, ``0`` the initial fit.
    rounds = {name: next_round(f"reduced {name}") for name in names}
    diagnostics: dict[str, list[SuperLearnerDiagnostics]] = {name: [] for name in names}
    columns: dict[str, list[FloatArray]] = {name: [] for name in names}
    # ``(K, m)`` per role per arm, assembled into one ``ReducedSet`` per fold at the end.
    companion_columns: dict[str, list[FloatArray]] = {name: [] for name in names}
    # ``(K, n)`` per role per arm: fold ``k``'s model at every row of slab ``k``.
    slab_columns: dict[str, list[FloatArray]] = {name: [] for name in names}

    # All positive training rows need predictions even for an arm-specific qr fit.
    slab_masks = (
        None
        if inner is None or not isolate
        else [training_mask(data, nuisance.folds, k) for k in range(inner.n_folds)]
    )
    treatment_bounds = g_bounds if treatment_policy is None else None
    for arm in arms:
        indicator = (np.asarray(data.treatment, dtype=float) == float(arm)).astype(float)
        production = _roles(
            nuisance,
            arm,
            scaled=scaled,
            indicator=indicator,
            g_bounds=treatment_bounds,
            reduction=reduction,
        )
        training = (
            None
            if inner is None
            else [
                _roles(
                    nuisance,
                    arm,
                    scaled=scaled,
                    indicator=indicator,
                    g_bounds=treatment_bounds,
                    reduction=reduction,
                    inner=inner,
                    fold=fold,
                    required=None if slab_masks is None else slab_masks[fold],
                )
                for fold in range(inner.n_folds)
            ]
        )

        # Qr: the outcome residual on the estimated mechanism, fitted on the rows that
        # *took* this arm.  The mask is the whole of the `| A = a` in the definition --
        # it is what makes the pooled value weighted by P(W) g_0(a | W) rather than by
        # P(W) -- and it is invisible wherever the design takes a distinct value in every
        # covariate cell, since each group is then a singleton and the weight cancels.
        # `tests/unit/test_reduced_regressions.py` pins it structurally for that reason.
        #
        # gr1: P(A = a | Qbar-hat).  Every row, including one whose outcome is missing:
        # A and W are recorded whatever happens to Y, which is the same reason `delta=`
        # leaves an incremental fit's dm/dg term untouched.  A probability, so clipped.
        #
        # gr2: the mechanism residual in inverse-probability form, on Qbar-hat.  Signed,
        # so no clip; and its target is the one quotient formed at fit time.
        specs = tuple(
            spec
            for spec in REDUCED_FAMILY_SPECS
            if spec.name in names and not (spec.name == "gr2" and reduction == "bivariate")
        )
        elsewhere = (
            None
            if companion is None
            else [
                reduced_designs(
                    companion.propensity[fold], companion.outcome[fold], arm, reduction=reduction
                )
                for fold in range(companion.n_folds)
            ]
        )
        for spec in specs:
            name = spec.name
            learner = {
                "outcome": regression_learner,
                "treatment": classification_learner,
                "mechanism_residual": mechanism_residual_learner,
            }[spec.learner]
            design, target = production[name]
            fit_mask = (
                (indicator == 1.0) & np.asarray(data.observed, dtype=bool)
                if spec.observed_arm_only
                else None
            )
            stacked: list[FloatArray] | None = (
                None if elsewhere is None else [each[name] for each in elsewhere]
            )
            if training is not None:
                slab = [each[name][0] for each in training]
                stacked = (
                    slab
                    if stacked is None
                    else [
                        np.concatenate([there, here], axis=0)
                        for there, here in zip(stacked, slab, strict=True)
                    ]
                )
            # A projection weights the targets of Q_r and g_{r,2} by each basis term, and the
            # foldwise training targets by the same term: phi(V) is data, so every slab
            # carries the production weight. g_{r,1} stays one unweighted regression.
            weighted = terms is not None and name != "gr1"
            term_weights: list[FloatArray | None] = (
                [terms[:, j] for j in range(terms.shape[1])]
                if weighted and terms is not None
                else [None]
            )
            term_values: list[FloatArray] = []
            term_slabs: list[FloatArray] = []
            for term, weight in enumerate(term_weights):
                evaluation = None if not isolate or companion is None else companion.data
                with (
                    isolated_evaluation(evaluation, "reduction", family=name) as batch,
                    kept_as(
                        nuisance=name,
                        arm=float(arm),
                        round=rounds[name],
                        role=None if kept_roles is None else kept_roles[spec.learner],
                        term=term if weighted else None,
                    ),
                ):
                    if batch is not None and evaluation_failure is not None:
                        batch.failures.append(evaluation_failure)
                    values, at_companion = _reduced_column(
                        learner,
                        design=design,
                        target=target if weight is None else target * weight,
                        training=(
                            None
                            if training is None
                            else [
                                each[name]
                                if weight is None
                                else (each[name][0], each[name][1] * weight)
                                for each in training
                            ]
                        ),
                        companion=stacked,
                        slab_masks=slab_masks,
                        fit_mask=fit_mask,
                        data=data,
                        nuisance=nuisance,
                        task=spec.task,
                        clip=spec.clip if safety_route is None else None,
                        n_jobs=n_jobs,
                        diagnostics=diagnostics[name],
                        companion_strata=companion_strata,
                    )
                    if batch is not None and batch.failures and evaluation_failure is None:
                        evaluation_failure = dict(batch.failures[0], arm=arm)
                    if safety_route is not None:
                        batch_check = PredictionBatch(
                            data, population_mask(data), safety_route, stage
                        )
                        batch_check.check(name, values, arm=arm, probability=name == "gr1")
                        if at_companion is not None and slab_masks is not None:
                            for k, rows in enumerate(slab_masks):
                                training_check = PredictionBatch(
                                    data, rows, safety_route, stage, "training", k
                                )
                                training_check.check(
                                    name, at_companion[k, m:], arm=arm, probability=name == "gr1"
                                )
                    term_values.append(values)
                    if at_companion is not None:
                        if companion is not None:
                            companion_columns[name].append(at_companion[:, :m])
                        if training is not None:
                            term_slabs.append(at_companion[:, m:])
            columns[name].append(np.stack(term_values, 1) if weighted else term_values[0])
            if term_slabs:
                slab_columns[name].append(np.stack(term_slabs, -1) if weighted else term_slabs[0])

    at_folds: tuple[ReducedSet, ...] = ()
    if companion is not None and evaluation_failure is None:
        companions: list[ReducedSet] = []
        for fold in range(companion.n_folds):
            fresh = {
                name: np.column_stack([column[fold] for column in companion_columns[name]])
                for name in names
            }
            if partial:
                companions.append(_replace_families(companion.reduced[fold], fresh))
            else:
                gr1 = fresh["gr1"]
                companions.append(
                    ReducedSet(
                        qr=fresh["qr"],
                        gr1=gr1,
                        gr2=(
                            fresh["gr2"] if reduction == "univariate" else np.full_like(gr1, np.nan)
                        ),
                        arms=arms,
                        g_bounds=(float(g_bounds[0]), float(g_bounds[1])),
                        treatment_policy=treatment_policy,
                        reduction=reduction,
                    )
                )
        at_folds = tuple(companions)

    at_slabs: tuple[ReducedSet, ...] = ()
    if inner is not None:
        slabs: list[ReducedSet] = []
        for fold in range(inner.n_folds):
            fresh_slab = {
                name: np.stack([column[fold] for column in slab_columns[name]], axis=1)
                for name in names
            }
            if partial:
                slabs.append(_replace_families(inner.reduced[fold], fresh_slab))
            else:
                gr1 = fresh_slab["gr1"]
                slabs.append(
                    ReducedSet(
                        qr=fresh_slab["qr"],
                        gr1=gr1,
                        gr2=(
                            fresh_slab["gr2"]
                            if reduction == "univariate"
                            else np.full_like(gr1, np.nan)
                        ),
                        arms=arms,
                        g_bounds=(float(g_bounds[0]), float(g_bounds[1])),
                        treatment_policy=treatment_policy,
                        reduction=reduction,
                    )
                )
        at_slabs = tuple(slabs)

    # Arms on axis 1: ``(n, K)``, or ``(n, K, p)`` for a projection's weighted families.
    fresh = {name: np.stack(columns[name], axis=1) for name in names}
    if partial:
        assert base is not None  # validated above; narrows the type for static checking
        evaluated = _replace_families(base, fresh)
    else:
        gr1 = fresh["gr1"]
        evaluated = ReducedSet(
            qr=fresh["qr"],
            gr1=gr1,
            gr2=fresh["gr2"] if reduction == "univariate" else np.full_like(gr1, np.nan),
            arms=arms,
            g_bounds=(float(g_bounds[0]), float(g_bounds[1])),
            treatment_policy=treatment_policy,
            reduction=reduction,
        )

    if evaluation_failure is not None:
        evaluated = replace(evaluated, evaluation_failure=evaluation_failure)
    return evaluated, diagnostics, at_folds, at_slabs


def _roles(
    nuisance: NuisanceEstimates,
    arm: float,
    *,
    scaled: FloatArray,
    indicator: FloatArray,
    g_bounds: tuple[float, float] | None,
    reduction: str,
    inner: InnerDesigns | None = None,
    fold: int = 0,
    required: BoolArray | None = None,
) -> dict[str, tuple[FloatArray, FloatArray]]:
    r"""The ``(design, target)`` of each reduced regression, off one pair of primary arrays.

    Written once and called twice -- at the production arrays, and at outer fold ``k``'s
    fold-free copies -- because **both halves are generated regressors**, where the obvious
    reading is that only the design is. :math:`Q_r`'s
    target is a residual of :math:`\hat{\bar Q}` and :math:`g_{r,2}`'s is a quotient by
    :math:`\hat g`, so a foldwise construction that replaced the designs and left the targets
    alone would have removed half of the dependence and reported itself as having removed
    it all.  Only :math:`g_{r,1}`'s target -- the arm indicator -- is data and not an
    estimate.
    """
    if inner is None:
        mechanism_fit = nuisance.propensity
        regression_fit = nuisance.outcome
    else:
        mechanism_fit, regression_fit = inner.propensity[fold], inner.outcome[fold]
    designs = reduced_designs(mechanism_fit, regression_fit, arm, reduction=reduction)
    regression = regression_fit.arms[arm]
    roles = {
        "qr": (designs["qr"], scaled - regression),
        "gr1": (designs["gr1"], indicator),
    }
    if reduction == "univariate":
        # A held-reduction retarget can have a different active rule. Never
        # reproject a moving probability through the original fit's bounds.
        g = (
            mechanism_fit.arm(arm)
            if g_bounds is None
            else mechanism_fit.bounded(g_bounds)[:, mechanism_fit.column_for(arm)]
        )
        if required is None:
            residual = (indicator - g) / g
        else:
            residual = np.zeros_like(g)
            residual[required] = (indicator[required] - g[required]) / g[required]
        roles["gr2"] = (designs["gr2"], residual)
    return roles


def reduced_designs(
    propensity: Propensity,
    outcome: InitialFit,
    arm: float,
    *,
    reduction: str = "univariate",
) -> dict[str, FloatArray]:
    r"""Which primary array each reduced regression is a regression **on**, at one arm.

    :math:`Q_r` conditions on the mechanism and the two reduced mechanisms condition on the
    outcome regression -- the crossing that is the whole construction, and the one the R
    source names the other way round from the paper.  Stated once here because it is read
    in two places: :func:`_roles`, which pairs each design with its target at the fitting
    rows, and the companion, which needs the design alone at rows that have no target.
    A second statement of it is how a companion comes to answer for a different regression
    from the one it accompanies.
    """
    if reduction not in REDUCTIONS:
        raise ValueError(f"reduction must be one of {list(REDUCTIONS)}; got {reduction!r}")
    designs = {
        "qr": propensity.arm(arm),
        "gr1": (
            outcome.arms[arm]
            if reduction == "univariate"
            else np.column_stack([outcome.arms[arm], propensity.arm(arm)])
        ),
    }
    if reduction == "univariate":
        designs["gr2"] = outcome.arms[arm]
    return designs


def _reduced_column(
    learner: Learner,
    *,
    design: FloatArray,
    target: FloatArray,
    training: list[tuple[FloatArray, FloatArray]] | None,
    companion: list[FloatArray] | None,
    slab_masks: list[BoolArray] | None = None,
    fit_mask: BoolArray | None,
    data: CausalData,
    nuisance: NuisanceEstimates,
    task: Task,
    clip: tuple[float, float] | None,
    n_jobs: int,
    diagnostics: list[SuperLearnerDiagnostics],
    companion_strata: IntArray | None = None,
    constant_folds: list[int] | None = None,
    fold_designs: Sequence[FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray | None]:
    """One reduced regression, out of fold, on a one- or two-column design.

    The design is a nuisance prediction rather than a covariate, which is the whole of
    what makes these *reduced*: the regression uses one column for the univariate reduction
    and two for the bivariate reduction, however many covariates the fit adjusted for.

    ``training`` is the foldwise construction: one ``(design, target)`` per outer fold, read
    off that fold's slab, used for the rows a fold **trains** on while the row it
    **predicts** keeps the production design.  ``None`` is the pooled
    construction and goes through :func:`~cleverly.estimators._nuisance.cross_fit_companion`
    unchanged, which is what makes a pooled fit bit for bit what it was.

    ``companion`` is one design per outer fold at the evaluation rows, predicted at by that
    fold's model and returned as a ``(K, m)`` slab beside the ``(n,)`` production column.

    With baseline strata on ``data``, the regression is fitted inside each stratum: on the
    fitting rows of stratum ``s`` with the shipped folds, predicted at stratum ``s``'s rows
    and at its companion rows (``companion_strata``), and stitched.  A stratum's equations
    (9) and (10) then condition on ``(g_n(W), S)``, so they separate by stratum as the
    blocks that solve them do.  Without strata the path is the pooled one, unchanged.

    ``constant_folds`` is :func:`~cleverly.estimators._nuisance.cross_fit_companion`'s list of
    training folds whose positive-weight rows hold one binary target value, which then fit no
    learner.  ``None``, the default of every caller but :class:`~cleverly.AdaptiveIPTW`, fits
    the learner on every fold.

    ``fold_designs`` is the fold-wise construction of :class:`~cleverly.AdaptiveIPTW`: one
    design per outer fold at **every** row, entry ``k`` being fold ``k``'s own mechanism.
    Fold ``k`` trains on its training rows at entry ``k`` and predicts at entry ``k``, so no
    row of fold ``k`` reaches fold ``k``'s regression through another fold's design.  The
    second return is then the ``(K, n)`` slab of each fold's regression at every row, and
    ``design`` is not read there, because the entries of ``fold_designs`` stand in for it.
    ``training`` and ``companion`` must be ``None`` with it.
    """
    if fold_designs is not None and (training is not None or companion is not None):
        raise ValueError("fold_designs excludes the nested and companion constructions")
    if data.strata is not None:
        return _stratified_column(
            learner,
            design=design,
            target=target,
            training=training,
            companion=companion,
            slab_masks=slab_masks,
            fit_mask=fit_mask,
            data=data,
            nuisance=nuisance,
            task=task,
            clip=clip,
            n_jobs=n_jobs,
            diagnostics=diagnostics,
            companion_strata=companion_strata,
            constant_folds=constant_folds,
            fold_designs=fold_designs,
        )
    return _pooled_column(
        learner,
        design=design,
        target=target,
        training=training,
        companion=companion,
        slab_masks=slab_masks,
        fit_mask=fit_mask,
        data=data,
        nuisance=nuisance,
        task=task,
        clip=clip,
        n_jobs=n_jobs,
        diagnostics=diagnostics,
        constant_folds=constant_folds,
        fold_designs=fold_designs,
    )


def _stratified_column(
    learner: Learner,
    *,
    design: FloatArray,
    target: FloatArray,
    training: list[tuple[FloatArray, FloatArray]] | None,
    companion: list[FloatArray] | None,
    slab_masks: list[BoolArray] | None = None,
    fit_mask: BoolArray | None,
    data: CausalData,
    nuisance: NuisanceEstimates,
    task: Task,
    clip: tuple[float, float] | None,
    n_jobs: int,
    diagnostics: list[SuperLearnerDiagnostics],
    companion_strata: IntArray | None,
    constant_folds: list[int] | None = None,
    fold_designs: Sequence[FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray | None]:
    """:func:`_reduced_column` fitted inside each baseline stratum, then stitched."""
    assert data.strata is not None
    strata = np.asarray(data.strata)
    if fold_designs is not None:
        # The fold-wise slab covers the fit's own rows, so its strata are the fit's.
        companion_strata = strata
    if companion is not None and companion_strata is None:
        raise ValueError("a stratified reduced regression needs the companion rows' strata")
    mask = (
        np.ones(strata.size, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    )
    out = np.empty(strata.size, dtype=float)
    slab: FloatArray | None = None
    for code in range(data.n_strata):
        inside = strata == code
        try:
            with (
                kept_as(stratum=str(data.stratum_label(code))),
                _evaluation_stratum(companion_strata, code),
            ):
                values, at_companion = _pooled_column(
                    learner,
                    design=design,
                    target=target,
                    training=training,
                    companion=companion,
                    slab_masks=(None if slab_masks is None else [m & inside for m in slab_masks]),
                    fit_mask=mask & inside,
                    data=data,
                    nuisance=nuisance,
                    task=task,
                    clip=clip,
                    n_jobs=n_jobs,
                    diagnostics=diagnostics,
                    constant_folds=constant_folds,
                    fold_designs=fold_designs,
                )
        except ValueError as error:
            # The preflight checks the outer training complements and the leave-two-out ones
            # per stratum. A learner can still fail inside a stratum, so name the stratum.
            prefix = f"inside baseline stratum {data.stratum_label(code)}: "
            if isinstance(error, CleverlyError):
                # Keep the class and the reason code of the inner refusal.
                inner = error.refusal
                raise type(error).from_refusal(
                    replace(inner, condition=prefix + inner.condition)
                ) from error
            raise ValueError(f"{prefix}{error}") from error
        out[inside] = values[inside]
        if at_companion is not None:
            assert companion_strata is not None
            if slab is None:
                slab = np.empty_like(at_companion)
            here = np.asarray(companion_strata) == code
            slab[:, here] = at_companion[:, here]
    return out, slab


def _foldwise_column(
    learner: Learner,
    *,
    fold_designs: Sequence[FloatArray],
    target: FloatArray,
    fit_mask: BoolArray | None,
    data: CausalData,
    nuisance: NuisanceEstimates,
    task: Task,
    clip: tuple[float, float] | None,
    n_jobs: int,
    diagnostics: list[SuperLearnerDiagnostics],
    constant_folds: list[int] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """One reduced regression per outer fold, each at the fold's own mechanism.

    Fold ``k`` fits on its training rows at ``fold_designs[k]`` and predicts at
    ``fold_designs[k]`` on every row.  The returned column holds each row's own fold entry,
    and the slab holds every fold's regression at every row, ``(K, n)``.  Under the pooled
    construction a training row of fold ``j`` carries fold ``j``'s design, which another
    fold's data fitted, so fold ``k``'s own rows reach fold ``k``'s regression through it.
    Here fold ``k``'s regression is a function of fold ``k``'s training rows alone.

    ``constant_folds`` keeps the convention of
    :func:`~cleverly.estimators._nuisance.cross_fit_companion`: a training fold whose
    positive-weight rows hold one binary target value fits no learner and predicts that
    value, and its one-based index is appended.
    """
    folds = nuisance.folds
    if folds.is_single:
        raise ValueError("the fold-wise reduced regression needs an outer split")
    if len(fold_designs) != folds.n_folds:
        raise ValueError("fold_designs needs one design per outer fold")
    target_values = np.asarray(target, dtype=float)
    weights = np.asarray(data.weights, dtype=float)
    # A sampling design passes each row as the unit a design share thins (X130 Part D, 1.2.7).
    units = design_row_units(data)
    n = target_values.shape[0]
    mask = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    if constant_folds is not None and task != "classification":
        raise ValueError("constant_folds applies to a binary target only")

    def clipped(values: FloatArray) -> FloatArray:
        return values if clip is None else np.clip(values, clip[0], clip[1])

    def one_value(rows: IntArray) -> float | None:
        if constant_folds is None:
            return None
        values = np.unique(target_values[rows[weights[rows] > 0.0]])
        return float(values[0]) if values.size == 1 else None

    def run_fold(
        index: int, train: IntArray, test: IntArray
    ) -> tuple[int, IntArray, FloatArray, Any, bool]:
        rows = train[mask[train]]
        if rows.size == 0:
            raise ValueError(
                f"a cross-fitting fold has no trainable rows for a nuisance model. "
                f"{_CROSS_FIT_REMEDY}"
            )
        matrix = _as_reduced_design(fold_designs[index])
        value = one_value(rows)
        with held_out(index, folds):
            if value is not None:
                file_fit(ConstantFit(value))
                return index, test, clipped(np.full(n, value, dtype=float)), None, True
            model = fit_on_rows(
                learner, matrix, target_values, weights, rows, task, data.cluster, units
            )
        values = clipped(np.asarray(predict_mean(model, matrix, task), dtype=float))
        return index, test, values, getattr(model, "diagnostics_", None), False

    jobs = [(index, train, test) for index, (train, test) in enumerate(folds)]
    out = np.empty(n, dtype=float)
    slab = np.empty((folds.n_folds, n), dtype=float)
    for index, test, values, fitted, constant in map_parallel(run_fold, jobs, n_jobs=n_jobs):
        slab[index] = values
        out[test] = values[test]
        if constant and constant_folds is not None:
            constant_folds.append(index + 1)
        if fitted is not None:
            diagnostics.append(fitted)
    return out, slab


def _pooled_column(
    learner: Learner,
    *,
    design: FloatArray,
    target: FloatArray,
    training: list[tuple[FloatArray, FloatArray]] | None,
    companion: list[FloatArray] | None,
    slab_masks: list[BoolArray] | None = None,
    fit_mask: BoolArray | None,
    data: CausalData,
    nuisance: NuisanceEstimates,
    task: Task,
    clip: tuple[float, float] | None,
    n_jobs: int,
    diagnostics: list[SuperLearnerDiagnostics],
    constant_folds: list[int] | None = None,
    fold_designs: Sequence[FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray | None]:
    """:func:`_reduced_column` on every fitting row, without strata."""
    if fold_designs is not None:
        return _foldwise_column(
            learner,
            fold_designs=fold_designs,
            target=target,
            fit_mask=fit_mask,
            data=data,
            nuisance=nuisance,
            task=task,
            clip=clip,
            n_jobs=n_jobs,
            diagnostics=diagnostics,
            constant_folds=constant_folds,
        )
    matrix = _as_reduced_design(design)
    elsewhere = None if companion is None else [_as_reduced_design(each) for each in companion]
    if training is not None:
        return _slab_column(
            learner,
            matrix=matrix,
            training=training,
            companion=elsewhere,
            slab_masks=slab_masks,
            fit_mask=fit_mask,
            data=data,
            nuisance=nuisance,
            task=task,
            clip=clip,
            n_jobs=n_jobs,
            diagnostics=diagnostics,
        )
    predictions, at_companion, fitted = cross_fit_companion(
        learner,
        matrix,
        np.asarray(target, dtype=float),
        data.weights,
        nuisance.folds,
        task=task,
        predict_designs={"values": matrix},
        companion_designs={} if elsewhere is None else {"values": elsewhere},
        fit_mask=fit_mask,
        groups=data.cluster,
        clip=clip,
        n_jobs=n_jobs,
        constant_folds=constant_folds,
        units=design_row_units(data),
    )
    diagnostics.extend(fitted)
    return predictions["values"], (None if elsewhere is None else at_companion["values"])


def _slab_column(
    learner: Learner,
    *,
    matrix: FloatArray,
    training: list[tuple[FloatArray, FloatArray]],
    companion: list[FloatArray] | None,
    slab_masks: list[BoolArray] | None = None,
    fit_mask: BoolArray | None,
    data: CausalData,
    nuisance: NuisanceEstimates,
    task: Task,
    clip: tuple[float, float] | None,
    n_jobs: int,
    diagnostics: list[SuperLearnerDiagnostics],
) -> tuple[FloatArray, FloatArray | None]:
    """One reduced regression whose training rows never saw the fold it predicts.

    A sibling of :func:`cross_fit_predictions`'s fold loop rather than a call into it, and
    the reason is one line of it: that function fits and predicts on *one* design, and the
    whole of this construction is that the two differ.  Fold ``k`` trains on
    ``training[k]`` -- designs and targets from models that left fold ``k`` out -- and
    predicts at ``matrix``, the production design, so the evaluation half is what the pooled
    construction evaluates and only the estimation half moves.

    Predicting at the *inner* design instead would be a different estimator and a silent
    one: every array stays in range, and the fit would be answering for a mechanism no row
    was assigned under.  ``tests/unit/test_drtmle_crossfit.py`` pins the call site against
    exactly that, and the longhand beside it against reading the wrong fold's copy.
    """
    folds = nuisance.folds
    n = matrix.shape[0]
    mask = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    weights = data.weights
    groups = data.cluster
    units = design_row_units(data)

    def clipped(values: FloatArray) -> FloatArray:
        return values if clip is None else np.clip(values, clip[0], clip[1])

    batch = _evaluation_batch.get()
    active = None if batch is None else batch.active
    failed = batch is not None and bool(batch.failures)

    def run_fold(
        index: int, train: IntArray, test: IntArray
    ) -> tuple[int, IntArray, FloatArray, FloatArray | None, Any, str | None]:
        required = None if slab_masks is None else slab_masks[index]
        fit_rows = mask if required is None else mask & required
        rows = train[fit_rows[train]]
        if rows.size == 0:
            raise ValueError(
                "a cross-fitting fold has no trainable rows for a reduced regression. "
                + _POST_DRAW_REMEDY.format(
                    remedy=(
                        "use reduced_crossfit='pooled', which fits the reduced "
                        "regressions on every row of the primary split rather than "
                        "leaving a second fold out"
                    )
                )
            )
        design, target = training[index]
        with held_out(index, folds):
            model = fit_on_rows(
                learner,
                _as_reduced_design(design),
                np.asarray(target, dtype=float),
                weights,
                rows,
                task,
                groups,
                units,
            )
        values = clipped(np.asarray(predict_mean(model, matrix[test], task), dtype=float))
        failure = None
        elsewhere = None
        if companion is not None:
            matrix_at_fold = companion[index]
            if required is None:
                elsewhere = clipped(
                    np.asarray(predict_mean(model, matrix_at_fold, task), dtype=float)
                )
            else:
                # The slab has the same prediction batch with or without evaluation.
                split = 0 if active is None else len(active)
                slab = np.zeros(n, dtype=float)
                if required.any():
                    predicted = predict_mean(model, matrix_at_fold[split:][required], task)
                    if predicted.shape != (int(required.sum()),):
                        raise ValueError("invalid training slab prediction shape")
                    slab[required] = clipped(predicted)
                evaluation = np.zeros(split, dtype=float)
                if active is not None and not failed and active.any():
                    try:
                        predicted = predict_mean(model, matrix_at_fold[:split][active], task)
                        if (
                            predicted.shape != (int(active.sum()),)
                            or not np.isfinite(predicted).all()
                        ):
                            raise ValueError("invalid evaluation predictions")
                        evaluation[active] = clipped(predicted)
                    except Exception as exc:
                        failure = str(exc)
                elsewhere = np.concatenate([evaluation, slab])
        return index, test, values, elsewhere, getattr(model, "diagnostics_", None), failure

    jobs = [(index, train, test) for index, (train, test) in enumerate(folds)]
    out = np.empty(n, dtype=float)
    slabs: dict[int, FloatArray] = {}
    for index, test, values, elsewhere, fitted, failure in map_parallel(
        run_fold, jobs, n_jobs=n_jobs
    ):
        if batch is not None:
            batch.record(index, failure)
        out[test] = values
        if elsewhere is not None:
            slabs[index] = elsewhere
        if fitted is not None:
            diagnostics.append(fitted)
    if companion is None:
        return out, None
    return out, np.stack([slabs[index] for index in range(folds.n_folds)])


def _as_reduced_design(values: FloatArray) -> FloatArray:
    """Normalise a reduced design without flattening the bivariate construction."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    if array.ndim == 2 and array.shape[1] in (1, 2):
        return array
    raise ValueError(f"a reduced design must have one or two columns; got {array.shape}")


#: The learner slot of each reduced nuisance of the randomized missing-outcome route.
_MISSING_SLOTS = {
    "gamma_a": "treatment",
    "gamma_m": "treatment",
    "r_a": "mechanism_residual",
    "r_m": "mechanism_residual",
    "e": "outcome",
}


def _kept_role(roles: Mapping[str, str] | None, name: str) -> str | None:
    """The method field a reduced nuisance's learner came from, for its kept key."""
    return None if roles is None else roles[_MISSING_SLOTS[name]]
