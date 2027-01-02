"""What a target parameter is, and what it must declare.

A :class:`Target` bundles the four things that vary between estimands and nothing
else: which fluctuation solves its score equation (``group``), what scale its
inference lives on, what it needs of the outcome, and how to build the estimate
from a targeted distribution.  Everything downstream -- the variance, the
simultaneous bands, the delta method, the score diagnostic, the bootstrap -- is
written against :class:`~cleverly.inference.influence.ParameterEstimate` and so
works for a new target without further changes.

Two design points are worth stating because both are easy to get wrong.

**Name and group are separate axes.**  Most of the built-in estimands share the
``mean`` fluctuation -- one column per treatment arm: they are different functionals
of the *same* targeted distribution, not different targeting problems.  Collapsing
the two would fit one fluctuation per functional where one in total is needed and,
worse, would suggest that adding a functional requires a new score equation.

**Identification is declared, not derived.**  :class:`Identification` records the
assumptions a target rests on, which nuisances it consumes, and what its
double-robustness condition actually says.  The library does not attempt to
*derive* an identifying functional from a causal graph -- that needs a DAG the
package deliberately does not accept, and it is a research problem rather than a
feature.  What it can do is refuse to let an estimand ship without its
assumptions written down where ``summary()`` can print them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray, ParameterAxis
from ..exceptions import DataError
from ..fluctuation.iterative import InitialFit
from ..fluctuation.submodel import Submodel, TargetGroup
from ..inference._projection_leverage import DecidingCombination, PointLeverage
from ..inference.fold_covariance import FoldTransfer
from ..inference.influence import (
    ArmMean,
    BoundedKind,
    CovarianceRule,
    ParameterEstimate,
    Scale,
    counterfactual_means,
    effect_modification_coefficients,
    ipsi_means,
    make_estimate,
    msm_coefficients,
    natural_course_mean,
    policy_means,
    regime_means,
    unscale,
)
from ..inference.regret import FoldSpread, RegretAllowance
from ..utils.bounds import OutcomeScaler

if TYPE_CHECKING:  # pragma: no cover - typing only
    pass

__all__ = [
    "INTERMEDIATE_MECHANISM",
    "MISSINGNESS_MECHANISM",
    "OUTCOME_REGRESSION",
    "POINT_NUISANCES",
    "READS_SINK",
    "TREATMENT_MECHANISM",
    "TREATMENT_OBSERVATION_MECHANISM",
    "TRIAL_MEMBERSHIP_MECHANISM",
    "Identification",
    "Interpretation",
    "Target",
    "TargetContext",
    "parameter_name",
    "parameter_stem",
    "stratum_alias",
]

#: Where :meth:`~cleverly.TMLE._estimates_for` copies :attr:`TargetContext.reads` after it
#: builds the estimates of one fluctuation. ``None`` copies nothing. The per-arm
#: :class:`~cleverly.CTMLE` sets it to learn which arm means each estimate reads, so that a
#: failed arm withholds only the estimates that read it (X58 plan, 13.2, D4).
READS_SINK: ContextVar[dict[str, frozenset[float]] | None] = ContextVar("READS_SINK", default=None)


def aligned(curve: FloatArray, raw: FloatArray, weights: FloatArray) -> FloatArray:
    """``curve`` less ``weights`` times a constant, so that its sample mean is ``raw``'s.

    Column by column. The constant multiplies the weights because every curve here is the
    weight times an unweighted term, so a row of weight zero (a row off phase two, say) keeps
    its zero, and the shift is the one a fit on the positive-weight rows alone would make.

    The calibrated variance covariate (X151-F18) was not solved along, so its curve carries
    a sample mean by construction, ``P_n[w h (Y - Qbar*)]``, which is no part of the
    estimate's variance.  The raw covariate's curve has the mean the fit's own score left
    on it: zero where targeting solved the score on these rows, and the fold's mean under
    the canonical CV-TMLE, whose variance reads it.  Taking the calibrated curve's mean to
    the raw one's keeps exactly that.
    """
    values = np.asarray(curve, dtype=float)
    target = np.asarray(raw, dtype=float)
    w = np.asarray(weights, dtype=float)
    mass = float(w.mean()) if w.size else 0.0
    if mass <= 0.0:
        return values
    shift = (values.mean(axis=0) - target.mean(axis=0)) / mass
    column = w if values.ndim == 1 else w[:, None]
    return np.asarray(values - column * shift, dtype=float)


def aligned_within(
    curve: FloatArray, raw: FloatArray, weights: FloatArray, groups: Sequence[IntArray] | None
) -> FloatArray:
    """``curve`` shifted to ``raw``'s mean (:func:`aligned`) in each of ``groups``.

    ``None`` is one group of every row.
    """
    if groups is None:
        return aligned(curve, raw, weights)
    values = np.array(curve, dtype=float)
    target = np.asarray(raw, dtype=float)
    for rows in groups:
        values[rows] = aligned(values[rows], target[rows], weights[rows])
    return values


def _check_parameter_names(entries: Iterable[tuple[str, str]]) -> None:
    """Refuse the first rendered name claimed by two declared coordinates."""
    owners: dict[str, str] = {}
    for name, owner in entries:
        if name in owners:
            raise DataError(
                f"Duplicate parameter {name!r} for {owners[name]} and {owner}. "
                "Rename one of these labels."
            )
        owners[name] = owner


def parameter_name(stem: str, *, arm: Any = None, versus: Any = None) -> str:
    """The reported name of one parameter, given the arms it refers to.

    The single place the naming rule lives, so that it is one documented convention
    rather than a decision repeated at every target.

    With **two arms** the historical short names are kept -- ``"ate"``, ``"ey1"``,
    ``"ey0"``, ``"rr"``, ``"or"`` -- by the targets passing no arm at all.  They are
    unambiguous there, and every doc, test, fixture and downstream script uses them;
    renaming them would buy nothing.

    With **more than two arms** there is no unambiguous short name, so the arms appear:
    ``"ey[high]"``, ``"ate[high vs low]"``.  The labels are the user's own levels, taken
    from :attr:`~cleverly.data.CausalData.treatment_levels`, never the internal float
    codes -- a reader should not have to translate ``2.0`` back to ``"high"``.
    """
    if arm is None:
        return stem
    if versus is None:
        return f"{stem}[{arm}]"
    return f"{stem}[{arm} vs {versus}]"


def arm_alias(stem: str, *, arm: Any, versus: Any = None, collapse: bool) -> str:
    """The reported name of an arm-indexed parameter, given whether the fit collapses it.

    One rule, stated once.  Four call sites had to get from a target and a pair of arms to
    the name the fit reports it under, and all four wrote the same conditional: a two-armed
    fit keeps the bare stem, and any other fit names its arms.  Written four times it is
    four chances for a report and its sensitivity analysis to disagree about what a
    parameter is called.

    ``collapse`` is the caller's own answer to "does this fit have exactly two arms",
    because the callers read it from different objects.  A study and the sensitivity
    modules read ``data.is_binary_treatment``; :meth:`TargetContext.name_for` reads its own
    arm set and its ``always_label`` override.

    Parameters
    ----------
    stem : str
        The target the parameter came from, as :func:`parameter_name` means it.
    arm : Any
        The label of the arm the parameter is about.
    versus : Any
        The label of the reference arm of a contrast, or ``None`` for a level.
    collapse : bool
        Whether to report the bare stem instead of naming the arms.

    Returns
    -------
    str
        The reported parameter name.
    """
    if collapse:
        return parameter_name(stem)
    return parameter_name(stem, arm=arm, versus=versus)


def stratum_alias(alias: str, label: Any) -> str:
    """The reported name of a parameter conditional on one baseline stratum.

    The same rule as :func:`parameter_name`, one level out: a conditional report
    suffixes the marginal alias with the stratum's own label.  Three call sites
    composed this string themselves -- the study's parameter keys, the stratified
    estimator's per-stratum estimates, and the simulated-confounding surface -- and a
    report whose sensitivity analysis spells the name differently cannot be joined to
    it.

    Parameters
    ----------
    alias : str
        The marginal parameter name, as :func:`parameter_name` means it.
    label : Any
        The stratum label, from
        :meth:`~cleverly.data.CausalData.stratum_label`.  Never the internal code.

    Returns
    -------
    str
        The conditional parameter name.
    """
    return f"{alias}[{label}]"


def parameter_stem(name: str) -> str:
    """The target a reported parameter came from: everything before the ``[``.

    The inverse of :func:`parameter_name`, and the reason that function is the only
    place the convention lives.  Needed because a target now reports several parameters
    and the caller has to get back from ``"ate[medium vs low]"`` to the target ``"ate"``
    -- to order the report by target, and to re-request the target when a sensitivity
    sweep re-targets.
    """
    return name.split("[", 1)[0]


#: The nuisance estimate an outcome regression is recorded under.
OUTCOME_REGRESSION = "outcome_regression"
#: The nuisance estimate a treatment mechanism is recorded under.
TREATMENT_MECHANISM = "treatment_mechanism"
#: The nuisance estimate an intermediate mechanism P(Z = z | A, W) is recorded under.
INTERMEDIATE_MECHANISM = "intermediate_mechanism"
#: The nuisance estimate a response mechanism P(Delta = 1 | A, W) is recorded under.
MISSINGNESS_MECHANISM = "missingness_mechanism"
#: The nuisance estimate a treatment observation mechanism P(Delta_A = 1 | W) is recorded
#: under, on a design with a declared missing treatment.
TREATMENT_OBSERVATION_MECHANISM = "treatment_observation_mechanism"
#: The nuisance estimate a trial-membership mechanism P(S = 1 | W, A) is recorded under, on
#: a trial pooled with external data.
TRIAL_MEMBERSHIP_MECHANISM = "trial_membership_mechanism"
#: The nuisance estimate a mediated treatment mechanism P(A = a | M, W) is recorded under.
MEDIATED_TREATMENT_MECHANISM = "mediated_treatment_mechanism"
#: The nuisance estimate a mediated confounder mechanism P(Z = z | A, M, W) is recorded under.
MEDIATED_INTERMEDIATE_MECHANISM = "mediated_intermediate_mechanism"
#: The nuisance estimate a mediation fit's pseudo-regressions on (A, W) are recorded under.
PSEUDO_REGRESSION = "pseudo_regression"

#: Every name a point-treatment :class:`Identification` may put in
#: ``required_nuisances``, declared here beside the record that carries them.  Two of the
#: four are added by a study rather than by a registered target, and inventing their
#: spelling there left the vocabulary split across two modules with nothing comparing the
#: halves.
POINT_NUISANCES = (
    OUTCOME_REGRESSION,
    TREATMENT_MECHANISM,
    INTERMEDIATE_MECHANISM,
    MISSINGNESS_MECHANISM,
    TREATMENT_OBSERVATION_MECHANISM,
)


@dataclass(frozen=True)
class Interpretation:
    """One causal reading of an identified functional, with the assumptions it adds.

    A functional can identify two causal parameters under two different exchangeability
    assumptions.  The modified treatment policy functional of Díaz, Williams, Hoffman and
    Schenck (2023) is the policy effect under strong sequential randomization (Theorem 1
    (ii)) and the mean under a stochastic intervention under standard sequential
    randomization (Theorem 1 (i)).  :attr:`Identification.assumptions` holds what both
    readings need, and each reading holds its own exchangeability assumption.

    Parameters
    ----------
    label : str
        The name of the causal parameter.
    meaning : str
        What the number is under this reading.
    assumptions : tuple of str
        What this reading adds to the shared assumptions.
    references : tuple of str
        Where the reading is proved.
    """

    label: str
    meaning: str
    assumptions: tuple[str, ...]
    references: tuple[str, ...] = ()


@dataclass(frozen=True)
class Identification:
    """The assumptions under which a target is the causal quantity it claims to be.

    Parameters
    ----------
    assumptions : tuple of str
        What must hold for the observed-data functional to equal the causal
        parameter.  Written for a reader, not for a parser.  With ``interpretations``,
        what every reading needs.
    required_nuisances : tuple of str
        Which nuisance estimates enter the influence function.
    dr_condition : str
        What double robustness actually buys for *this* estimand.  It is not the
        same sentence for every one: adding a missingness mechanism turns "``Qbar``
        right or ``g`` right" into "``Qbar`` right or the *product* ``g * pi``
        right", which is a strictly stronger requirement on the mechanism half.
    references : tuple of str
        Where the influence function is derived.
    interpretations : tuple of Interpretation
        The causal readings of the functional, each with the exchangeability assumption
        it adds.  Empty when the functional has one reading, whose assumptions are all in
        ``assumptions``.
    model_restrictions:
        Restrictions a design places on the observed-data model.  They do not change the
        estimand, and the interval is claimed only under them.  Empty by default, and a
        summary prints nothing for an empty tuple.
    """

    assumptions: tuple[str, ...]
    required_nuisances: tuple[str, ...]
    dr_condition: str
    references: tuple[str, ...] = ()
    interpretations: tuple[Interpretation, ...] = ()
    model_restrictions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Target:
    """One estimand: how to build it, and what it rests on.

    Attributes
    ----------
    group:
        Which fluctuation solves this target's score equation.  Several targets
        share one group; see the module docstring.
    scale:
        ``"level"`` for a mean, ``"difference"`` for a contrast of means,
        ``"ratio"`` for one reported on the log scale and exponentiated.
    requires_family:
        ``"binomial"`` for estimands that need the counterfactual means to be
        probabilities.  Replaces a hard-coded ratio special case.
    parameter_bounds:
        The range the parameter is defined on, where that is narrower than the real
        line.  Reported; not enforced by clipping.
    bounded:
        ``"mean"`` for a mean of the outcome and ``"difference"`` for a difference of two
        such means; ``None`` for any other functional.  On a binary outcome the estimate
        then carries :attr:`~cleverly.inference.ParameterEstimate.bounds` ``(0, 1)`` or
        ``(-1, 1)``, which a simultaneous band with ``band_scale="logit"`` reads.  The
        bound comes from this declaration and the outcome family, never from a name.
    undefined_when:
        Non-empty for a target that a *subsample* can legitimately fail to support --
        an ATT where a fold contains no treated units, a risk ratio where a
        counterfactual mean sits on the boundary.  A fold that cannot evaluate such a
        target drops it and says so, using this text.  A target with an empty
        ``undefined_when`` that raises is a bug, and the error is re-raised.

        This replaces a bare ``except ValueError`` that retried without ``{"rr","or"}``
        and then returned an empty dict, which turned any exception anywhere in the
        estimate path into a silently missing fold.
    requires_binary_treatment:
        ``True`` for a target that names one of exactly two arms, or whose intervention
        does.  ``ey1`` and ``ey0`` are the plain cases -- with three arms there is no
        "the" treated mean, and ``ey`` reports one per arm instead -- and the incremental
        estimands are the substantive one: Kennedy's tilt multiplies the *odds* of
        treatment, which is an odds only with two arms.  Such a target is refused on a
        multi-arm fit rather than quietly reported for arms 0 and 1.

        The ATT and ATC used to declare this and no longer do: they are one parameter per
        non-reference arm, ``E[Y^a - Y^ref | A = a]``, which is the same derivation with
        ``1{A = a}`` and the odds ``g_a / g_ref`` in place of the binary pair.
    parameter_axis:
        What this target's parameters are indexed by: ``"arm"`` for a treatment level,
        ``"regime"`` for a regime declared with ``interventions=``, ``"learned_rule"``
        for a rule learned inside each training fold and declared with ``learned_rule=``,
        ``"policy"`` for a modified treatment policy declared with ``policies=``, ``"ipsi"``
        for a tilt of the mechanism declared with ``incremental=``, ``"msm"`` for a
        coefficient of a working model declared with ``msm=``, ``"effect_modification"`` for
        a coefficient of the projection of a conditional contrast onto a declared basis.

        ``"learned_rule"`` reuses the ``regime`` group, because each fold evaluates one
        fixed rule.  It is an axis of its own because its target is data-adaptive: a
        consumer keyed by axis decides it explicitly rather than reading it as a declared
        regime.

        The six **partition** the registry rather than accumulating: a target is
        unavailable unless the fit's own axis matches, and declaring one axis makes the
        others unavailable in turn.  They are not alternative spellings of one report.
        A single fit reporting ``E[Y(1)]``, ``E[Y^{g*}]``, ``E[Y^{d}]`` and a working
        model's slope from one fluctuation would be reporting four different score
        equations under one heading.

        The first four also declare what "counterfactual" means for the fit.  ``"msm"``
        is the one that does not: its counterfactuals are still the arms, and the
        fluctuation still updates ``Qbar`` at every one of them.  What changes is the
        *summary* -- ``p`` score equations, one per term, in place of ``K``, one per arm.
        That is enough to make it an axis: the coefficients of a summary are not indexed
        by anything the other four name.

        ``"ipsi"`` is the one whose intervention is a functional of the observed-data law
        rather than a declaration about it, which is why it is not a kind of ``"regime"``:
        its ``q_delta`` is built out of the estimated mechanism, so its influence curve
        carries a further term and its targeting has a second score equation.

        The axis is also not the same question as ``group``.  A group is a score
        equation and several targets share one; an axis is what the resulting
        parameters are *named by*.  ``ey_policy`` and ``ate_policy`` share the ``mtp``
        group and the ``"policy"`` axis, but ``ate`` and ``att`` share the ``"arm"``
        axis across two different groups.
    build:
        Maps a :class:`TargetContext` to **one or more** estimates.  Returns a sequence
        because one target is one *functional*, not one number: with ``K`` arms ``ey``
        is a mean per arm and ``ate`` a contrast per non-reference arm.  Raises
        ``ValueError`` when the target is undefined on those rows.
    """

    name: str
    group: TargetGroup
    scale: Scale
    build: Callable[[TargetContext], Sequence[ParameterEstimate]]
    identification: Identification
    requires_family: str | None = None
    requires_binary_treatment: bool = False
    parameter_axis: ParameterAxis = "arm"
    in_default_set: bool = False
    #: Restricts which arm counts this target is *defaulted* for, without restricting
    #: which it is *defined* for.  Asking for it explicitly always works.
    #:
    #: ``"multi"`` keeps a target out of a two-armed fit's default report, for the one
    #: case where a narrower target already covers it there: ``ey`` reports a mean per
    #: arm, which on two arms is ``ey1`` and ``ey0`` under clumsier names.
    #:
    #: ``"binary"`` is the converse, and is about not changing a report rather than about
    #: redundancy: ``att`` and ``atc`` are defined for any number of arms, but on ``K``
    #: they are ``2(K - 1)`` further parameters and two further fluctuations, and a
    #: default that grew to include them would move the simultaneous bands of every
    #: multi-arm fit that already existed.  A target requiring a binary treatment is
    #: implicitly default-for-binary-only and need not say so twice.
    default_arms: Literal["any", "multi", "binary"] = "any"
    parameter_bounds: tuple[float, float] | None = None
    bounded: BoundedKind | None = None
    undefined_when: str = ""
    description: str = ""

    def supported_by(self, family: str) -> bool:
        return self.requires_family is None or self.requires_family == family

    def supports_arms(self, n_arms: int) -> bool:
        """Whether this target is defined for a treatment with ``n_arms`` levels."""
        return n_arms == 2 or not self.requires_binary_treatment

    def matches_axis(self, axis: ParameterAxis) -> bool:
        """Whether this target belongs in a fit whose parameters are indexed by ``axis``."""
        return self.parameter_axis == axis


@dataclass
class TargetContext:
    """Everything a target needs to turn a targeted fit into an estimate.

    One context is built per fluctuation and shared by every target in that group,
    which is what keeps the five mean-group estimands from recomputing the
    counterfactual means five times over.
    """

    scaled: FloatArray
    targeted: InitialFit
    submodel: Submodel
    treatment: FloatArray
    weights: FloatArray
    observed: BoolArray
    scaler: OutcomeScaler
    n: int
    #: Whether the fit ran under a declared stopping rule, so that every estimate this
    #: context finishes adds its remaining score to the interval's half-width
    #: (:attr:`~cleverly.inference.ParameterEstimate.rule_widened`).
    rule_widened: bool
    cluster: IntArray | None = None
    alpha_sig: float = 0.05
    #: Arm codes, ascending, and the labels to report them under.  ``arm_labels`` maps a
    #: code to the level the user supplied, and is what :func:`parameter_name` is given.
    #:
    #: On a **regime** or **shift** fit these carry regime (or shift) codes and labels
    #: instead.  The axes are interchangeable here on purpose: a target that loops
    #: the keys of :attr:`means` and names each one is estimating a mean per arm, per
    #: regime or per shift with the same code, which is what lets the regime and shift
    #: targets reuse the arm builders.
    arms: tuple[float, ...] = (0.0, 1.0)
    arm_labels: dict[float, Any] = field(default_factory=dict)
    #: The arm contrasts are taken against.  Every non-reference arm gets one contrast.
    reference: float = 0.0
    #: ``(n, K, R)`` regime densities, for the ``regime`` fluctuation; ``None`` otherwise.
    regimes: FloatArray | None = None
    #: The doubly-robust corrections per arm, ``D*_Q + D*_g`` -- or whichever of the two a
    #: single-guard fit solved for, since
    #: :meth:`~cleverly.inference.influence.CorrectionParts.total` selects on the guard --
    #: for a fit that solved the
    #: extra score equations; ``None`` for every other fit.  Subtracted from the ``mean``
    #: group's curves, and from a difference-scale projection's coefficient curves, where
    #: each arm holds ``(n, p)``: one correction per basis term (P1 PR 3).  The other groups
    #: have no reduced-dimension derivation, and a fit declaring one is refused before it
    #: gets here.
    corrections: dict[float, FloatArray] | None = None
    #: Apply the mean correction to a projection with declared probabilities.
    corrects_point: bool = False
    #: ``(n, S + 1, S)`` shift clever covariates, for the ``mtp`` fluctuation; ``None``
    #: otherwise.  Carried only to select the mean function: unlike ``regimes``, whose
    #: densities the plug-in term averages ``Qbar`` against, a shift's plug-in term is
    #: already in ``targeted.arms`` and the covariate is already in ``submodel``.
    policies: FloatArray | None = None
    #: ``(S, C)`` known component weights of a randomized policy set, or ``None``.
    policy_mixing: FloatArray | None = None
    #: ``(n, C)`` the rows each policy component reads, or ``None`` when every component
    #: reads every row: a fold-average policy's component reads its fold's held-out rows
    #: (:attr:`~cleverly.interventions.PolicySet.component_rows`).
    policy_rows: BoolArray | None = None
    #: ``(n, S)`` the term each policy's curve adds, or ``None``: the chain-rule term of a
    #: population target with a tuned cap
    #: (:attr:`~cleverly.interventions.PolicySet.curve_terms`).
    policy_terms: FloatArray | None = None
    #: ``(n, K, p)`` working-model design and ``(n, K)`` weights, for the ``msm``
    #: fluctuation; ``None`` otherwise.  Two arrays rather than one product because the
    #: projection needs them apart: the Gram matrix is ``h * phi * phi'`` and the fitted
    #: values are ``phi' beta``, so neither can be recovered from ``h * phi`` alone.
    msm_design: FloatArray | None = None
    msm_weights: FloatArray | None = None
    #: The arm codes ``msm_design`` is keyed by, when they are fewer than the targeted arms:
    #: a continuous dose's coarse rule, whose doubled rule's nodes are fluctuated too but
    #: enter only the quadrature check.  ``None`` means every targeted arm.
    msm_arms: tuple[float, ...] | None = None
    #: A continuous-dose MSM's initial outcome regression at the observed dose, on the
    #: scaled outcome and bounded as the fluctuation started from it: the curve's residual
    #: (:func:`~cleverly.inference.influence.msm_coefficients`, ``initial``).  ``None`` on
    #: an arm MSM, which keeps the targeted residual.
    msm_initial: FloatArray | None = None
    #: The ``(n, p)`` design and ``(n,)`` weights at the treatment each row received
    #: (:meth:`~cleverly.msm.MSMSet.received`), for the ``msm`` fluctuation.
    msm_received: tuple[FloatArray, FloatArray] | None = None
    #: The working model's link, by name.  ``"identity"`` makes the projection least
    #: squares; another link makes it the link's quasi-likelihood (cumulant) loss.  The
    #: clever covariate ``h * phi / g`` is free of ``beta`` under every link.
    msm_link: str = "identity"
    #: The :class:`~cleverly.interventions.IPSISet` **as targeted**, for the ``ipsi``
    #: fluctuation; ``None`` otherwise.  The whole object rather than an array, because
    #: the influence curve needs the tilted density, the derivative and the mechanism the
    #: two were built from, and reading them off one object is what stops the middle term
    #: being evaluated at a different ``g`` than the plug-in used.
    incremental: Any | None = None
    #: The :class:`~cleverly.effect_modification.EffectModificationSet` of a conditional
    #: contrast's projection, for the ``effect_modification`` groups; ``None`` otherwise.
    effect_modification: Any | None = None
    #: Report every parameter with its label even when there are exactly two of them.
    #: The two-arm short names (``"ate"``, ``"ey1"``) exist because they are historical
    #: and unambiguous; two *regimes* have neither property, and "the ATE" of a rule
    #: against a reference regime is not a name a reader can resolve without the labels.
    always_label: bool = False
    #: The covariance rule every estimate this context finishes declares.
    #: :func:`~cleverly.inference.influence.make_estimate` maps it to the stored variance.
    #: ``"second_moment"`` belongs to the stacked cross-fitted natural-course mean alone.
    covariance_rule: CovarianceRule = "centered"
    #: The natural-course mean a joint missing-outcome fit solved with its own
    #: fluctuation, for the ``mean`` context that reports ``ey_obs``, ``par`` and
    #: ``paf`` beside the arm means.  ``None`` on every other fit.  Any estimator whose
    #: natural-course fluctuation returns an :class:`ArmMean` uses this one hook.
    natural_course: ArmMean | None = None
    #: The declared treatment mechanism, one ``(n,)`` column per arm code, when the fit asks
    #: for the known-score ATT and ATC (``conditional_form="known_score"``); ``None``
    #: otherwise, and then the conditional effects average over the conditioning arm.
    known_score: dict[float, FloatArray] | None = None
    #: The name of the :class:`~cleverly.interventions.NaturalCourse` declared beside a
    #: learned rule, whose mean :attr:`observed_mean` gives on the rows of this context, or
    #: ``None``.  It is not a code of :attr:`means`: it sits outside the regime set and its
    #: fluctuation.
    learned_natural_course: str | None = None
    #: Whether the learned rule's contrast with the natural course is the natural course
    #: minus the rule (``reference=`` naming the rule).  The regime set's reference code
    #: cannot carry it: a set that holds the rule alone has code ``0`` only.
    natural_course_flip: bool = False
    #: The codes of :attr:`means` that each finished estimate reads, keyed by its name.
    #: A target records them through the ``reads`` argument of :meth:`finish`, from its own
    #: definition: ``ey[a]`` reads ``a``, a contrast reads its arm and the reference,
    #: ``par`` and ``paf`` read the reference, and ``ey_obs`` reads none. On a regime, tilt or
    #: policy fit the codes are those of the regimes, tilts or policies, and a level reads its
    #: own code. An estimate whose
    #: target records nothing is absent, and a reader takes it to read every code.
    reads: dict[str, frozenset[float]] = field(default_factory=dict)
    #: Arms supplying residuals when the target is not a function of arm means.
    outcome_arms: dict[str, frozenset[float]] = field(default_factory=dict)
    #: The submodel of the fitted mechanism when :attr:`submodel` is the variance-only
    #: covariate of the calibrated propensity (X151-F18), else ``None``.  :attr:`means` and
    #: the ATT and ATC then shift each curve they read the covariate in to the sample mean
    #: of the same curve built on this one (:func:`aligned`).
    raw_submodel: Submodel | None = None
    #: The rows of each targeting fold of a fold-targeted fit, as positions in this context,
    #: when :attr:`raw_submodel` is set; ``None`` aligns over all rows. Fold targeting leaves
    #: each fold's score unsolved by itself, so the fitted curve's fold means are part of the
    #: canonical curve, and the calibrated curve is shifted to them fold by fold.
    align_groups: tuple[IntArray, ...] | None = None
    #: The spread between the folds of the effect the learned rules read, on the rows of this
    #: context and the outcome's own scale, or ``None``.  A fit of the value of the optimal rule
    #: with two arms and two or more folds carries it (X331).
    fold_spread: FoldSpread | None = None
    #: The covariance between folds of the learned rule's value on the rows of this context, in
    #: the outcome's units, with every fold weighed by its mass
    #: (:func:`~cleverly.inference.fold_covariance.fold_transfer`). ``None`` on a fit without
    #: one, and in a context of one fold, whose average over folds takes the record later.
    fold_transfer: FoldTransfer | None = None
    #: How the fluctuation of a working model or a projection was solved, which the leverage
    #: correction of its coefficients reads. ``None`` keeps their first-order curves without a
    #: record of what decides them: under a status that withholds the intervals of the fit, and
    #: in a fold-level diagnostic.
    leverage: PointLeverage | None = None
    #: Received-arm inverse for declared log ratios, already restricted to these rows.
    ratio_inverse: FloatArray | None = None

    @cached_property
    def observed_mean(self) -> ArmMean:
        r"""The natural-course mean :math:`E[Y]` and its empirical influence curve.

        Complete outcomes retain the empirical construction exactly.  Under MAR, the
        dedicated ``natural_course`` fluctuation supplies the response-weighted residual
        score without introducing a treatment mechanism.  A joint fit solves that
        fluctuation separately and passes its mean in as :attr:`natural_course`, so the
        ``mean`` context never forms a complete-case mean.
        """
        if not np.all(self.observed):
            if self.submodel.group == "natural_course":
                return natural_course_mean(
                    self.scaled,
                    self.targeted,
                    self.submodel,
                    self.weights,
                    self.observed,
                )
            if self.natural_course is not None:
                return self.natural_course
            # RuntimeError, not ValueError: ``drop_undefined`` swallows a ValueError for
            # ``paf``, and a missing input is an invariant breach, not an undefined value.
            raise RuntimeError(
                "observed_mean needs the natural-course fluctuation's ArmMean when "
                "outcomes are missing"
            )
        y = np.asarray(self.scaled, dtype=float)
        w = np.asarray(self.weights, dtype=float)
        psi = float(np.average(y, weights=w))
        return ArmMean(psi, w * (y - psi))

    @cached_property
    def means(self) -> dict[float, ArmMean]:
        """Each arm's -- or regime's, or shift's -- mean and influence curve.

        On the *scaled* outcome scale, computed once and shared by every target in the
        group, which is what keeps the mean-group estimands from recomputing them one
        target at a time.

        The shift branch comes first and does *not* delegate to ``regime_means``, though
        the induced density makes the two clever covariates identical entry for entry.
        A regime's plug-in term averages ``Qbar`` over the arms; a shift's reads the dose
        the unit actually received, and the two agree only in conditional expectation
        given ``W`` -- see :func:`~cleverly.inference.influence.policy_means`, whose
        docstring states the exact variance gap, and the negative control in
        ``tests/unit/test_influence_gateaux_shift.py`` that fails if someone merges them.

        The ``msm`` branch is keyed by *coefficient* rather than by a counterfactual, and
        its values are already on the outcome's own scale -- see
        :func:`~cleverly.inference.influence.msm_coefficients` for why the projection is
        solved there.  A target reading this branch must call :meth:`finish_unscaled`.
        """
        if self.effect_modification is not None:
            return effect_modification_coefficients(
                self.scaled,
                self.targeted,
                self.submodel,
                self.effect_modification,
                self.weights,
                self.scaler,
                self.observed,
                self.corrections,
                corrects_point=self.corrects_point,
                ratio_inverse=self.ratio_inverse,
                leverage=self.leverage,
                treatment=self.treatment,
            )
        if self.msm_design is not None:
            assert self.msm_weights is not None
            return msm_coefficients(
                self.scaled,
                self.targeted,
                self.submodel,
                self.msm_design,
                self.msm_weights,
                self.weights,
                self.scaler,
                self.observed,
                self.msm_link,
                arms=self.msm_arms,
                initial=self.msm_initial,
                leverage=self.leverage,
                received=self.msm_received,
            )
        if self.incremental is not None:
            return ipsi_means(
                self.scaled,
                self.targeted,
                self.submodel,
                self.incremental,
                self.treatment,
                self.weights,
                self.observed,
            )
        if self.policies is not None:
            return policy_means(
                self.scaled,
                self.targeted,
                self.submodel,
                self.weights,
                self.observed,
                self.policy_mixing,
                rows=self.policy_rows,
                terms=self.policy_terms,
            )
        if self.regimes is not None:
            return regime_means(
                self.scaled,
                self.targeted,
                self.submodel,
                self.regimes,
                self.weights,
                self.observed,
            )
        means = counterfactual_means(
            self.scaled,
            self.targeted,
            self.submodel,
            self.weights,
            self.observed,
            self.corrections,
        )
        if self.raw_submodel is None:
            return means
        raw = counterfactual_means(
            self.scaled,
            self.targeted,
            self.raw_submodel,
            self.weights,
            self.observed,
            self.corrections,
        )
        return {
            code: mean._replace(
                influence_curve=self.aligned(mean.influence_curve, raw[code].influence_curve)
            )
            for code, mean in means.items()
        }

    def aligned(self, curve: FloatArray, raw: FloatArray) -> FloatArray:
        """``curve`` shifted to ``raw``'s mean (:func:`aligned`) in each of :attr:`align_groups`."""
        return aligned_within(curve, raw, np.asarray(self.weights, dtype=float), self.align_groups)

    @property
    def is_binary(self) -> bool:
        return len(self.arms) == 2

    @property
    def contrast_arms(self) -> tuple[float, ...]:
        """The non-reference arms, in ascending order: one contrast each."""
        return tuple(arm for arm in self.arms if arm != self.reference)

    def label(self, arm: float) -> Any:
        """The reported label for an arm code."""
        return self.arm_labels.get(arm, arm)

    def name_for(self, stem: str, arm: float, *, versus: float | None = None) -> str:
        """The parameter name for a per-arm or per-contrast estimate of ``stem``.

        Collapses to the bare stem on a two-armed fit unless :attr:`always_label` says
        otherwise; see :func:`arm_alias`, which is the same rule the study and the
        sensitivity modules apply.
        """
        return arm_alias(
            stem,
            arm=self.label(arm),
            versus=None if versus is None else self.label(versus),
            collapse=self.is_binary and not self.always_label,
        )

    def finish(
        self,
        name: str,
        psi: float,
        ic: FloatArray,
        scale: Scale,
        *,
        log_psi: float | None = None,
        reads: Iterable[float] | None = None,
        regret: RegretAllowance | None = None,
        folds: FoldTransfer | None = None,
    ) -> ParameterEstimate:
        """Map back to the outcome's own units and attach inference.

        ``reads`` names the codes of :attr:`means` the estimate is a function of, and
        :attr:`reads` records them under ``name``. ``None`` records nothing. ``regret`` is what
        the interval adds for the regret of learned rules, already on the outcome's own scale.
        ``folds`` is the covariance between folds of a learned rule, already in the outcome's
        units (:attr:`fold_transfer`).

        ``psi`` and ``ic`` are on the *scaled* outcome scale -- which is the outcome's
        own scale for a binary outcome, and ``[0, 1]`` for a bounded continuous one
        (see :class:`~cleverly.utils.bounds.OutcomeScaler`).  The mapping back is the
        linear one the declared ``scale`` implies: a level picks up the location
        shift, a difference and every influence curve pick up the range factor only.

        That is exact for a functional **linear in the scaled counterfactual means**,
        which covers every built-in estimand.  It is *not* exact for a nonlinear one:
        the number needed to treat, say, is ``1 / ATE``, and ``1 / (range * x)`` is not
        ``range * (1 / x)``.  A target computing a nonlinear functional of the means on
        a scaled outcome must either unscale the means itself before combining them, or
        declare ``requires_family="binomial"``, where the scaler is the identity and the
        question does not arise.  The ratios do the latter.
        """
        self._record_reads(name, reads)
        if log_psi is None:
            value, curve = unscale(psi, ic, self.scaler, scale)
        else:
            value, curve = psi, np.asarray(ic, dtype=float)
        return make_estimate(
            name,
            value,
            curve,
            n=self.n,
            positive_count=int(np.count_nonzero(self.weights)),
            cluster=self.cluster,
            scale=scale,
            alpha=self.alpha_sig,
            log_psi=log_psi,
            covariance_rule=self.covariance_rule,
            rule_widened=self.rule_widened,
            regret=regret,
            folds=folds,
        )

    def _record_reads(self, name: str, reads: Iterable[float] | None) -> None:
        """Record the codes the estimate ``name`` reads, when its target names them."""
        if reads is not None:
            self.reads[name] = frozenset(float(code) for code in reads)

    def finish_unscaled(
        self,
        name: str,
        psi: float,
        ic: FloatArray,
        scale: Scale,
        *,
        reads: Iterable[float] | None = None,
        score_offset: float = 0.0,
        deciding: DecidingCombination | None = None,
    ) -> ParameterEstimate:
        """Attach inference to an estimate that is *already* in the outcome's own units.

        The escape hatch :meth:`finish` names: a target whose functional is not linear in
        the scaled counterfactual means has to unscale the means itself, and must then not
        be unscaled again.  The ``msm`` target is the built-in case -- a coefficient vector
        has no single :class:`Scale` to map back with, so
        :func:`~cleverly.inference.influence.msm_coefficients` solves the projection where
        the coefficients are reported. ``reads`` is as in :meth:`finish`. ``score_offset``
        is the curve's mean by construction
        (:attr:`~cleverly.inference.ParameterEstimate.score_offset`), and ``deciding`` what the
        rows or clusters hold of a corrected curve
        (:attr:`~cleverly.inference.ParameterEstimate.deciding`).
        """
        self._record_reads(name, reads)
        estimate = make_estimate(
            name,
            psi,
            ic,
            n=self.n,
            positive_count=int(np.count_nonzero(self.weights)),
            cluster=self.cluster,
            scale=scale,
            alpha=self.alpha_sig,
            covariance_rule=self.covariance_rule,
            rule_widened=self.rule_widened,
            score_offset=score_offset,
        )
        return estimate if deciding is None else replace(estimate, deciding=(deciding,))
