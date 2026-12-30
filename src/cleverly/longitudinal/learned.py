r"""A treatment regimen learned inside each training fold, at two or more nodes (X11 (b), (b2)).

A :class:`~cleverly.longitudinal.DynamicRegimen` holds *known* rules, and a rule learned from the
analysis sample is refused there.  :class:`LearnedRegimen` declares the one learned regimen that
:class:`~cleverly.longitudinal.LTMLE` estimates instead: :math:`K \ge 2` decision nodes with a
binary treatment at each, and an end-of-study outcome.

Each outer training fold :math:`v` learns its own rule sequence
:math:`d_v = (d_{v,1}, \dots, d_{v,K})` by backward plug-in Q-learning on its training rows (van
der Laan and Luedtke 2015, Theorem 1).  Write :math:`\mathbf a_k = (a_1, \dots, a_k)` for an arm
prefix.

1. at the last node, for each prefix :math:`\mathbf a_{K-1}`, regress the outcome on the history
   :math:`H_K` among the rows that took :math:`\mathbf a_{K-1}` and then each arm :math:`a_K`,
   which gives :math:`\bar Q_{v,K}(H_K, \mathbf a_K)`, and set
   :math:`d^{\mathbf a_{K-1}}_{v,K}(H_K) = 1\{\bar Q_{v,K}(H_K, \mathbf a_{K-1}, 1) -
   \bar Q_{v,K}(H_K, \mathbf a_{K-1}, 0) > 0\}`;
2. at each node :math:`k < K`, for each prefix :math:`\mathbf a_k`, regress
   :math:`\bar Q_{v,k+1}(H_{k+1}, \mathbf a_k, d^{\mathbf a_k}_{v,k+1}(H_{k+1}))` on :math:`H_k`
   among the rows that took :math:`\mathbf a_k`, which gives :math:`\bar Q_{v,k}(H_k, \mathbf
   a_k)`, and set :math:`d^{\mathbf a_{k-1}}_{v,k}` from its arm contrast as above;
3. read forward, node :math:`k`'s rule of the sequence is the rule of the prefix the earlier
   rules assign, :math:`d_{v,k}(H_k) = d^{(d_{v,1}, \dots, d_{v,k-1})}_{v,k}(H_k)`.

``1`` and ``0`` are the higher and the lower of a node's two sorted arm codes, and a tie assigns
the lower one.  The regressions are stratified by the arm prefix because the outcome design of
a deterministic node holds no block for an earlier arm, and each node's target is each row's
prediction from its own prefix's branch at the arm the learned later rule assigns there.  So
each rule is learned under the learned later rules, not under fixed ones.  Every regression is
fitted on the fold's training rows and predicted on every row at risk under the observed
history, so a fold's rules read no validation row (Luedtke and van der Laan 2016,
*International Journal of Biostatistics*, Sections 2.2 and 3.2).  A fold fits
:math:`2^{K+1} - 2` regressions: six at two nodes, 14 at three.

The estimator is the cross-fitted LTMLE of a regimen whose rule differs by fold.  Fold
:math:`v`'s untargeted recursion runs under its own rule sequence on its training rows, every
row follows the rules of the fold that holds it out, the mechanism is evaluated at those rules,
and one pooled logistic fluctuation per node targets the stitched predictions, from node
:math:`K` down to node 1 (van der Laan and Luedtke 2015, Appendix B, Equations 21 to 24).  The
report is the pooled mean, so the target is

.. math::

    \tilde\psi^{s}_{0n} = \sum_v \frac{n_v}{n}\, \Psi_{d_v}(P_0),

the stacked weighting of the point-treatment learned rule. The variance adds the positive
part of the estimated covariance between folds to the pooled curve variance. Theorem 6 of van der
Laan and Luedtke (2015) gives asymptotic linearity with no Donsker condition when the fold rules
settle to a fixed limit, and Corollary 3 adds the term of an estimated mechanism.  The source
states two nodes.  Within a fold the learned rules are fixed, so each fold's target is the value
of a fixed dynamic regime, whose sequential g-formula and influence function the shipped
``LTMLE`` uses at any number of nodes; the argument does not use the node count, and the step
to more nodes is the package's own.

This module adds the declaration, the fold-local Q-learning, the result record and the refusals.
The recursion, the targeting and the curve are the shipped ones, run under per-row assignments
(:meth:`~cleverly.longitudinal.regimen.Plan.with_assignment`,
:func:`~cleverly.longitudinal.sequential.stitch_fold_assignments` and
:attr:`~cleverly.longitudinal.sequential.FoldRecursionCell.fold_assignments`).
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from .._warnings import warn
from ..exceptions import CapabilityError, DataError, Refusal, RefusalReason
from ..inference.fold_covariance import FoldTransfer, PairFitError, pair_errors, transfer_from_moves
from ..learners._keeping import not_kept
from ..learners.crossfit import Folds
from ..utils.bounds import OutcomeScaler
from ..utils.parallel import map_parallel
from ..utils.phases import PhaseProfile, collect_phases, merge_worker_phases, phase, profiling
from .data import LongitudinalData
from .ratio_trim import node_ratio_entries
from .regimen import Plan
from .sequential import (
    _FILLER,
    FoldRecursionCell,
    Mechanism,
    NodeBound,
    RegimenFit,
    _finish_regimen_fit,
    _fit_node_regression,
    _pooled_targeting,
    _require_regimen_followers,
    _single_arm_predictions,
    fit_mechanism,
    seed_carried,
    stitch_fold_assignments,
    untargeted_fold_recursions,
    untargeted_recursion,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..learners.super_learner import Learner

__all__ = [
    "LEARNED_REGIMEN_MIN_NODES",
    "LEARNED_REGIMEN_QUANTILE_LEVELS",
    "LEARNED_REGIMEN_TARGET",
    "LearnedRegimen",
    "LearnedRegimenNode",
    "LearnedRegimenRecord",
    "LearnedRules",
    "branch_plans",
    "fit_learned_regimen",
    "learn_fold_rules",
    "learned_plan",
    "learned_regimen_in",
    "learned_regimen_record",
    "learned_regimen_refusal",
    "pair_fold_transfer",
    "refuse_learned_regimen_data",
    "refuse_learned_regimen_result",
    "refuse_learned_regimen_settings",
]

#: The fewest decision nodes a learned regimen has; one node is a point treatment.
LEARNED_REGIMEN_MIN_NODES = 2

#: The quantile levels of each node's gap record.
LEARNED_REGIMEN_QUANTILE_LEVELS: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5)

#: What the reported value of a learned regimen is.
LEARNED_REGIMEN_TARGET = (
    "fold-size-weighted data-adaptive value: sum over the outer folds of (n_v / n) times the "
    "value of the rule sequence learned on that fold's training rows"
)

#: The roadmap part every learned-regimen refusal of an unbuilt composition cites.
_B2 = "X11 (b2)"

#: The working call every refusal of a learned-regimen setting can offer.
_LONE_FIT = (
    "Fit LTMLE(regimens=LearnedRegimen(...), n_folds=V) with V of at least 5, repeats=1, "
    "n_bootstrap=0, an end-of-study outcome and two or more binary treatment nodes."
)


@dataclass(frozen=True)
class LearnedRegimen:
    """Declare the learned regimen whose fold-size-weighted value an ``LTMLE`` fit estimates.

    Each outer training fold learns its own rule at every node by backward plug-in Q-learning on
    its training rows: the last node's rule treats where the fold's outcome regression predicts
    a higher outcome under treatment, given the earlier arms, and each earlier node's rule treats
    where that node's regression of the learned later value predicts a higher one.  A tie
    assigns the lower arm code.  Every row then follows the rules of the fold that held it
    out.

    The fit reports one parameter, ``ey_regimen[<label>]``, the value of those rules weighted by
    each fold's share of the rows.  The target depends on the data, because the rules do (van der
    Laan and Luedtke 2015, Section 7).  ``result.learned_regimen`` records the rules.

    Pass it as ``LTMLE(regimens=LearnedRegimen())``, alone.  The fit needs two or more treatment
    nodes, each binary, an end-of-study outcome, at least five outer folds and explicit learners.
    At :math:`K` nodes each fold fits :math:`2^{K+1} - 2` regressions, one per arm prefix and
    node, so each stratum of the last node needs training rows in every fold.  A
    ``SuperLearner`` or a cross-validated selector as the regression below the last node
    (``pseudo_learner``) is refused, because its internal risk would read a later-node rule
    trained on its own validation rows.

    Parameters
    ----------
    label : str
        The label that the reported parameter carries, as in
        ``ey_regimen[learned regimen]``.
    fold_covariance : bool, default=True
        With at least three folds, refit the rules, regressions and mechanism without
        each pair of folds to estimate their covariance. False skips those fits and
        can give too short an interval where effects are small. Both fits are experimental.

    Raises
    ------
    DataError
        If ``label`` is not a non-empty string.

    See Also
    --------
    cleverly.longitudinal.LTMLE : The estimator that fits it.
    cleverly.longitudinal.DynamicRegimen : A regimen of known rules, fixed before the fit.

    Examples
    --------
    >>> from cleverly.longitudinal import LearnedRegimen
    >>> LearnedRegimen().label
    'learned regimen'
    """

    label: str = "learned regimen"
    fold_covariance: bool = field(default=True, kw_only=True)

    #: Read by :func:`cleverly._support.regimen_kinds`, which keys the regimen kind ``learned``.
    learned: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if not isinstance(self.fold_covariance, bool):
            raise DataError(
                "LearnedRegimen fold_covariance= must be True or False; "
                f"got {self.fold_covariance!r}"
            )
        if not isinstance(self.label, str) or not self.label:
            raise DataError(f"LearnedRegimen label= must be a non-empty string; got {self.label!r}")

    @property
    def has_policy(self) -> bool:
        """Return ``False``: every node of a learned regimen assigns its arm by a rule."""
        return False

    @property
    def has_tilt(self) -> bool:
        """Return ``False``: a learned regimen holds no odds tilt."""
        return False

    @property
    def has_mtp(self) -> bool:
        """Return ``False``: a learned regimen holds no modified treatment policy."""
        return False

    @property
    def has_rule(self) -> bool:
        """Return ``True``: every node holds a rule, learned in each training fold."""
        return True

    def is_rule(self, time: int) -> bool:
        """Return ``True``: node ``time`` holds a rule.

        Parameters
        ----------
        time : int
            The treatment node, counted from one.

        Returns
        -------
        bool
            ``True``.
        """
        return True

    def is_policy(self, time: int) -> bool:
        """Return ``False``: no node of a learned regimen draws its arm.

        Parameters
        ----------
        time : int
            The treatment node, counted from one.

        Returns
        -------
        bool
            ``False``.
        """
        return False

    def is_mtp(self, time: int) -> bool:
        """Return ``False``: no node holds a modified treatment policy.

        Parameters
        ----------
        time : int
            The treatment node, counted from one.

        Returns
        -------
        bool
            ``False``.
        """
        return False

    def is_tilt(self, time: int) -> bool:
        """Return ``False``: no node holds an odds tilt.

        Parameters
        ----------
        time : int
            The treatment node, counted from one.

        Returns
        -------
        bool
            ``False``.
        """
        return False


# --------------------------------------------------------------------------- refusals


def _gap(condition: str, alternative: str = _LONE_FIT, roadmap: str = "X11") -> CapabilityError:
    """The ``IMPLEMENTATION_GAP`` error of an unbuilt learned-regimen composition."""
    return CapabilityError.from_refusal(
        Refusal(
            RefusalReason.IMPLEMENTATION_GAP, condition, alternative=alternative, roadmap=roadmap
        )
    )


def _beside_refusal(others: Sequence[str]) -> CapabilityError:
    named = ", ".join(repr(label) for label in others)
    return _gap(
        f"a LearnedRegimen is fitted alone, and regimens= also declares {named}. A known regimen "
        "beside it, a stochastic, tilt or modified-treatment-policy node, their contrasts with "
        f"the learned regimen and the simultaneous band over them are not built ({_B2}): no "
        "witness covers the joint curve of a learned and a known regimen.",
        alternative=(
            "Fit LTMLE(regimens=LearnedRegimen(...)) alone, and the other regimens in a "
            "separate LTMLE fit."
        ),
    )


def learned_regimen_in(regimens: Any) -> LearnedRegimen | None:
    """The learned regimen that ``regimens=`` declares, or ``None`` when it declares none.

    A mapping value takes its key as its label, as a regimen in a mapping does.

    Parameters
    ----------
    regimens : Any
        The ``regimens=`` argument of a fit.

    Returns
    -------
    LearnedRegimen or None
        The declared learned regimen.

    Raises
    ------
    CapabilityError
        If another regimen is declared beside it (X11 (b2)).
    """
    if isinstance(regimens, LearnedRegimen):
        return regimens
    if isinstance(regimens, Mapping):
        items = [(str(key), value) for key, value in regimens.items()]
    elif isinstance(regimens, Sequence) and not isinstance(regimens, (str, bytes)):
        items = [(str(getattr(value, "label", value)), value) for value in regimens]
    else:
        return None
    learned = [(label, value) for label, value in items if isinstance(value, LearnedRegimen)]
    if not learned:
        return None
    if len(items) > 1:
        chosen = {label for label, _ in learned[:1]}
        raise _beside_refusal([label for label, _ in items if label not in chosen])
    label, value = learned[0]
    return value if isinstance(regimens, Sequence) else replace(value, label=label)


def _is_selector(learner: Any) -> bool:
    """Whether ``learner`` selects by an internal cross-validated risk, at any depth.

    A learner selects if it, or any estimator among its ``get_params(deep=True)`` values, is a
    ``SuperLearner``, has a class name ending in ``CV``, or holds a ``cv`` parameter that is
    not ``None``.  The parameter walk reaches ``Pipeline`` steps, ``TransformedTargetRegressor``
    and every other scikit-learn wrapper.
    """
    from ..learners.super_learner import SuperLearner

    seen: set[int] = set()

    def selects(candidate: Any) -> bool:
        if isinstance(candidate, type) or id(candidate) in seen:
            return False
        seen.add(id(candidate))
        if isinstance(candidate, SuperLearner) or type(candidate).__name__.endswith("CV"):
            return True
        get_params = getattr(candidate, "get_params", None)
        if not callable(get_params):
            return False
        try:
            params = get_params(deep=True)
        except TypeError:
            params = get_params()
        if params.get("cv") is not None:
            return True
        steps = params.get("steps")
        children = [step for _, step in steps] if isinstance(steps, list) else []
        children.extend(value for value in params.values() if hasattr(value, "fit"))
        return any(selects(child) for child in children)

    return selects(learner)


def refuse_learned_regimen_settings(estimator: Any) -> None:
    """Refuse an estimator setting that a learned regimen does not support, before any learner.

    The checks run in this order, and each refusal names its remedy:

    =====  ===========================================================  =================
    order  request                                                      item
    =====  ===========================================================  =================
    1      an estimator other than ``LTMLE``: ``SDR``, ``IPSI`` or a    X11 (b2)
           baseline
    2      ``msm=``                                                     X11 (b2)
    3      ``survival_model="hazard"`` or ``targeting="one_step"``      X11 (b2)
    4      ``repeats`` above 1                                          X11 (b2)
    5      ``n_folds=1``                                                X11 (b2)
    6      ``n_bootstrap`` above 0                                      F27
    7      a ``SuperLearner`` or a ``*CV`` selector as the regression   X11 (b2)
           below the last node (``pseudo_learner``)
    =====  ===========================================================  =================

    Parameters
    ----------
    estimator : LTMLE
        The estimator, read and never modified.

    Raises
    ------
    CapabilityError
        If a setting meets a row of the table.
    """
    name = type(estimator).__name__
    if str(getattr(estimator, "_estimator", "")) != "tmle":
        raise _gap(
            f"{name} does not fit a LearnedRegimen ({_B2}). Only LTMLE learns a regimen in each "
            "training fold and targets it, with one logistic fluctuation per node.",
            alternative="Fit the learned regimen with LTMLE(regimens=LearnedRegimen(...)).",
        )
    if estimator.msm is not None:
        raise _gap(
            f"a LearnedRegimen is not projected onto a working model (msm=; {_B2}). Its one "
            "parameter is the value of the learned rules.",
            alternative="Omit msm=.",
        )
    if estimator.survival_model != "iterated_mean" or estimator.targeting != "iterative":
        raise _gap(
            "a LearnedRegimen is targeted by one logistic fluctuation per node, as van der Laan "
            "and Luedtke (2015), Appendix B, states it. The hazard model and its one-step "
            f"targeting (survival_model='hazard', targeting='one_step') are not built for it "
            f"({_B2}).",
            alternative="Keep survival_model='iterated_mean' and targeting='iterative'.",
        )
    if estimator.repeats > 1:
        raise _gap(
            "repeats above 1 is not combined with a LearnedRegimen. LTMLE reports the median of "
            "the draws, and the median of data-adaptive values over draws of the split "
            f"estimates no defined parameter ({_B2}).",
            alternative="Set repeats=1.",
        )
    if estimator.n_folds < 2:
        raise _gap(
            "a LearnedRegimen is learned inside each outer training fold, and n_folds=1 draws "
            "no split. The value of one regimen learned on every row is another target, which "
            f"van der Laan and Luedtke (2015), Theorem 5, covers at two nodes and which is not "
            f"built ({_B2}).",
            alternative="Set n_folds to 2 or more.",
        )
    if estimator.n_bootstrap:
        raise _gap(
            "the full-refit bootstrap is not combined with a LearnedRegimen: each resample would "
            "relearn the rules, so each draw has a different target (F27).",
            alternative=(
                "Set n_bootstrap=0. The fit reports the cross-fitted influence-curve interval."
            ),
            roadmap="F27",
        )
    pseudo = estimator._pseudo_learner(None)
    if _is_selector(pseudo):
        raise _gap(
            "the regression below the last node of a LearnedRegimen (pseudo_learner) is "
            f"{type(pseudo).__name__}, which selects by an internal cross-validated risk. That "
            "risk would read the later-node rules learned on the fold's whole training set, its "
            "own validation rows included, "
            "and the nested rule of Luedtke and van der Laan (2016), Sections 2.2 and 3.2, is "
            f"not built ({_B2}). A pseudo_learner of None takes outcome_learner, or the default "
            "Super Learner when that is None too.",
            alternative=(
                "Pass a fixed learner as pseudo_learner=, such as LinearRegression() or a "
                "gradient-boosting regressor with fixed settings."
            ),
        )


def refuse_learned_regimen_data(data: LongitudinalData) -> None:
    """Refuse a panel that a learned regimen does not support, before any learner.

    =====  ===========================================================  =================
    order  request                                                      item
    =====  ===========================================================  =================
    1      a survival, competing-risk or repeated outcome               X11 (b2)
    2      one baseline treatment held over every node                  X11 (b2)
    3      one decision node                                            X11 (b2)
    4      a node that is not one binary treatment                      X11 (b2)
    5      ``weights=``                                                 X11 (b2)
    6      ``id=``                                                      X11 (b2)
    7      a Markov order                                               X11 (b2)
    =====  ===========================================================  =================

    Censoring after a node is admitted as part of that node's intervention, as in van der Laan
    and Luedtke (2015), and the fit reads experimental.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.

    Raises
    ------
    CapabilityError
        If the panel meets a row of the table.
    """
    if data.is_survival or data.is_competing or data.is_repeated:
        kind = (
            "a competing-risk"
            if data.is_competing
            else "a survival"
            if data.is_survival
            else "a repeated"
        )
        raise _gap(
            f"a LearnedRegimen needs one end-of-study outcome, and this fit declares {kind} "
            f"outcome. The rules of an event-indexed target are not built ({_B2}).",
        )
    if data.treatment_held:
        raise _gap(
            "a LearnedRegimen learns a rule at each of its treatment nodes, and this design holds "
            f"one baseline decision over every node ({_B2}).",
            alternative=(
                "For one decision, TMLE(learned_rule=LearnedRule()) learns a point-treatment rule."
            ),
        )
    if data.n_decisions < LEARNED_REGIMEN_MIN_NODES:
        raise _gap(
            "a LearnedRegimen learns a rule at two or more decision nodes, and this design has "
            f"{data.n_decisions}. One node is a point treatment ({_B2}).",
            alternative=(
                "For one node, TMLE(learned_rule=LearnedRule()) learns a point-treatment rule."
            ),
        )
    for time in range(1, data.n_times + 1):
        if data.node_kind(time) != "categorical" or len(data.treatment_levels[time - 1]) != 2:
            raise _gap(
                f"a LearnedRegimen learns a binary rule at each node, and node {time} "
                f"({data.treatment_names[time - 1]!r}) is not one binary treatment. A rule over "
                f"more arms or doses is not built ({_B2}).",
            )
    if getattr(data, "replicates", None) is not None:
        raise _gap(
            "a LearnedRegimen is not combined with replicates=: no construction of the learned "
            f"rules and their value is checked on a survey design ({_B2}).",
            alternative="Omit replicates= and weights=.",
        )
    if data.is_weighted:
        raise _gap(
            "a LearnedRegimen is not combined with weights=: no construction of the learned "
            f"rules and their value is checked on a weighted panel ({_B2}).",
            alternative="Omit weights=.",
        )
    if data.cluster is not None:
        raise _gap(
            "a LearnedRegimen is not combined with id=: no construction of the learned rules "
            f"and their value is checked on a clustered panel ({_B2}).",
            alternative="Omit id=.",
        )
    if data.markov_order is not None:
        raise _gap(
            "a LearnedRegimen is not combined with a Markov order: the windowed outcome design "
            "reads a rule node from a declaration, and a learned rule has none "
            f"({_B2}).",
            alternative="Omit markov_order=.",
        )


def learned_regimen_refusal(result: Any, what: str) -> Refusal | None:
    """Why ``what`` is refused on a learned-regimen fit, or ``None``.

    A refit, a truncation replay and a refutation run the fit again, and so relearn the rules:
    each run then estimates the value of other rules (F27). The capability rows of those
    surfaces and the calls read this one record.

    Parameters
    ----------
    result : LongitudinalResult or LTMLE
        The fit, or the estimator a refit would run.
    what : str
        The surface, for the message, such as ``"the truncation curve"``.

    Returns
    -------
    Refusal or None
        The ``IMPLEMENTATION_GAP`` record (roadmap F27) when the fit holds a learned regimen
        or the estimator declares one, else ``None``.
    """
    if hasattr(result, "config"):
        learned = any(isinstance(regimen, LearnedRegimen) for regimen in result.config.regimens)
    else:
        learned = learned_regimen_in(getattr(result, "regimens", None)) is not None
    if not learned:
        return None
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"{what} is not available for a LearnedRegimen fit: it runs the fit again, which "
        "relearns the rules, so each run estimates the value of other rules (F27).",
        alternative=(
            "Fix the learned rules first, and fit them as DynamicRegimen(..., rule_kind='known') "
            "on independent data; result.learned_regimen.fold_rules holds them."
        ),
        roadmap="F27",
    )


def refuse_learned_regimen_result(result: Any, what: str) -> None:
    """Refuse a surface that would refit a learned-regimen fit.

    Parameters
    ----------
    result : LongitudinalResult or LTMLE
        The fit, or the estimator a refit would run.
    what : str
        The surface, for the message, such as ``"the truncation curve"``.

    Raises
    ------
    CapabilityError
        If the fit holds a learned regimen, or the estimator declares one, with the record
        of :func:`learned_regimen_refusal`.
    """
    refusal = learned_regimen_refusal(result, what)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)


# --------------------------------------------------------------------------- plans


def learned_plan(regimen: LearnedRegimen, data: LongitudinalData) -> Plan:
    """The plan of ``regimen`` before any rule is learned: every row assigned arm code 0.

    Parameters
    ----------
    regimen : LearnedRegimen
        The declaration.
    data : LongitudinalData
        The prepared panel.

    Returns
    -------
    Plan
        A placeholder whose assignment the fit replaces with each row's learned rules
        (:meth:`~cleverly.longitudinal.regimen.Plan.with_assignment`).
    """
    return Plan(regimen=regimen, values=np.zeros((data.n, data.n_times)))  # type: ignore[arg-type]


def branch_plans(plan: Plan) -> tuple[Plan, ...]:
    """The ``2^K`` static plans whose followers the Q-learning regressions are fitted on.

    Node ``k``'s regression at the arm prefix ``(a_1, ..., a_k)`` is fitted on the training rows
    that took that prefix, which are the followers through node ``k`` of every static plan that
    starts with it.  So the followers of the ``2^K`` static plans are what every training fold
    needs, and the follower preflight runs on them.  Each plan carries the label
    ``"<label> branch (a_1, ..., a_K)"``, so the preflight's message names the stratum that has
    no follower.

    Parameters
    ----------
    plan : Plan
        The learned regimen's plan.

    Returns
    -------
    tuple of Plan
        The static plans in prefix-index order: ``(0, ..., 0)`` first and ``(1, ..., 1)`` last.
    """
    plans = []
    for arms in _prefixes(plan.values.shape[1]):
        values = np.empty_like(plan.values, dtype=float)
        values[:, :] = np.asarray(arms, dtype=float)
        label = f"{plan.label} branch ({', '.join(str(arm) for arm in arms)})"
        branch = replace(plan, regimen=replace(plan.regimen, label=label))
        plans.append(branch.with_assignment(values))
    return tuple(plans)


# --------------------------------------------------------------------------- learning


@dataclass(frozen=True)
class LearnedRules:
    """Every fold's learned rule sequence, on every row.

    Parameters
    ----------
    assignments : tuple of numpy.ndarray
        Per outer fold, the ``(n, K)`` int8 arm codes of the fold's rule sequence on every
        row.  Column ``k`` is ``d^{(d_1, ..., d_{k-1})}_k(H_k)``, node ``k``'s rule of the arm
        prefix the earlier rules assign.  It is 0 on a row censored before node ``k``, which no
        estimate reads.  The codes are 0 and 1, so the float plans built from them
        (:meth:`stitched`, :meth:`~cleverly.longitudinal.regimen.Plan.with_assignment`) hold
        the same values as float codes would.
    blips : tuple of FloatArray
        Per outer fold, the ``(n, K)`` blips behind the rules: column ``k`` is
        ``Qbar_k(H_k, a, 1) - Qbar_k(H_k, a, 0)`` at the prefix ``a`` the earlier rules assign,
        ``nan`` on a row censored before node ``k``.
    branch_blips : tuple of tuple of FloatArray
        Per outer fold, node ``k``'s ``(n, 2^(k-1))`` blips under every arm prefix, for
        ``k = 2..K``.  Column ``sum_j a_j 2^(k-1-j)`` holds the prefix ``(a_1, ..., a_{k-1})``,
        so at two nodes column ``a1`` is the first-node arm.  ``nan`` on a row censored before
        node ``k``.  Empty unless :func:`learn_fold_rules` was asked to keep them.
    folds : Folds
        The outer split.
    """

    assignments: tuple[np.ndarray, ...]
    blips: tuple[FloatArray, ...]
    branch_blips: tuple[tuple[FloatArray, ...], ...]
    folds: Folds

    def codes_only(self) -> LearnedRules:
        """These rules without the blips, which only the record and witnesses read.

        The fit builds its record first and then carries only the codes and the split through
        the recursion, so the per-fold blips (``K n`` floats per fold) are not held there.

        Returns
        -------
        LearnedRules
            The same codes and split, with empty ``blips`` and ``branch_blips``.
        """
        return LearnedRules(
            assignments=self.assignments, blips=(), branch_blips=(), folds=self.folds
        )

    def stitched(self) -> FloatArray:
        """Return each row's arm codes from the fold that held it out.

        Returns
        -------
        FloatArray
            The ``(n, K)`` stitched assignment.
        """
        return stitch_fold_assignments(self.assignments, self.folds)


def _rule(blip: FloatArray) -> FloatArray:
    """``1{blip > 0}`` as arm codes: a tie, and an undefined blip, assign the lower arm."""
    return np.where(np.nan_to_num(blip, nan=0.0) > 0.0, 1.0, 0.0)


def _prefix_index(codes: FloatArray) -> IntArray:
    """Each row's index of the arm prefix ``codes`` (``(n, m)`` 0/1 codes), big-endian.

    The prefix ``(a_1, ..., a_m)`` has index ``sum_j a_j 2^(m - j)``, so at one earlier node it
    is the first-node arm, and node ``k``'s ``(n, 2^(k-1))`` arrays are indexed by it.
    """
    width = codes.shape[1]
    weights = 2 ** np.arange(width - 1, -1, -1, dtype=np.int64)
    return np.asarray(codes, dtype=np.int64) @ weights if width else np.zeros(len(codes), np.int64)


def _prefixes(width: int) -> tuple[tuple[int, ...], ...]:
    """Every 0/1 arm prefix of ``width`` nodes, in index order (:func:`_prefix_index`)."""
    return tuple(itertools.product((0, 1), repeat=width))


def _learn_in_fold(
    data: LongitudinalData,
    plan: Plan,
    *,
    scaler: OutcomeScaler,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    train: BoolArray,
    fold: int | None,
    bounds: Mapping[int, NodeBound] | None,
    later_rules: Mapping[int, FloatArray] | None = None,
    keep_branch_blips: bool = False,
) -> tuple[FloatArray, FloatArray, tuple[FloatArray, ...]]:
    """One fold's backward plug-in Q-learning on its training rows, from the last node down.

    At node ``k`` and each arm prefix ``(a_1, ..., a_k)``, the node's regression is fitted on
    the training rows that took ``(a_1, ..., a_{k-1})`` and then ``a_k`` (the rows that follow the
    plan of observed codes before ``k`` and ``a_k`` at ``k``), and predicted on every row at risk
    at ``k`` under the observed history.  At the last node its target is the outcome, and both
    arms come from :func:`~cleverly.longitudinal.sequential._single_arm_predictions`.  Below,
    its target is the next node's value under that prefix and the next node's learned rule of
    that prefix.  The rule of prefix ``(a_1, ..., a_{k-1})`` at ``k`` treats where the arm-1
    prediction exceeds the arm-0 one.

    ``later_rules`` replaces the learned rule of every prefix at each node it names by the
    given ``(n,)`` codes, for the witnesses that each node's rule reads the later learned ones.
    ``None`` is the estimator.  ``keep_branch_blips`` keeps every prefix's blip at nodes
    ``2..K``, which only the witnesses and the study truth read.

    Returns
    -------
    tuple
        The ``(n, K)`` assignment, the ``(n, K)`` blips at it, and, with
        ``keep_branch_blips``, node ``k``'s ``(n, 2^(k-1))`` blips under each prefix for
        ``k = 2..K`` (else empty).
    """
    horizon = data.n_times
    inner = Folds.single(data.n)
    bounds = {} if bounds is None else bounds
    later_rules = {} if later_rules is None else later_rules
    rows = np.arange(data.n)
    observed = np.column_stack(
        [
            np.nan_to_num(np.asarray(data.node_codes(time), dtype=float))
            for time in range(1, horizon + 1)
        ]
    )
    common: dict[str, Any] = {
        "outcome_learner": outcome_learner,
        "pseudo_learner": pseudo_learner,
        "folds": inner,
        "cause": None,
        "outer_fold": fold,
    }

    def history_plan(time: int, arm: float | None) -> Plan:
        # Observed codes before ``time`` (0 on a censored row, which no mask admits), ``arm``
        # at ``time`` when given, and 0 after.  Its masks at ``time`` are every row at risk
        # under the observed history, and, with ``arm``, its followers took ``arm`` there.
        values = np.zeros_like(plan.values, dtype=float)
        values[:, : time - 1] = observed[:, : time - 1]
        if arm is not None:
            values[:, time - 1] = arm
        return plan.with_assignment(values)

    def took(prefix: tuple[int, ...]) -> BoolArray:
        return np.all(observed[:, : len(prefix)] == np.asarray(prefix, dtype=float), axis=1)

    rules: dict[int, FloatArray] = {}
    blips: dict[int, FloatArray] = {}
    carried: dict[tuple[int, ...], FloatArray] = {}
    seed = seed_carried(data, scaler, horizon=horizon)
    for time in range(horizon, 0, -1):
        prefixes = _prefixes(time - 1)
        at_risk = history_plan(time, None).masks(data).at_risk(time)
        node_rules = np.zeros((data.n, len(prefixes)))
        node_blips = np.full((data.n, len(prefixes)), np.nan)
        below: dict[tuple[int, ...], FloatArray] = {}
        for index, prefix in enumerate(prefixes):
            if time == horizon:
                with phase("outcome_learner_fit"):
                    arms = _single_arm_predictions(
                        data,
                        history_plan(time, None),
                        seed,
                        time,
                        horizon,
                        fit_rows=train & took(prefix),
                        n_jobs=1,
                        # The Q-learning clips to [0, 1], the scale every recursion runs on: a
                        # binary outcome, or a continuous one rescaled by q_bounds, so it agrees
                        # with the estimator's own clip there.
                        clip=(0.0, 1.0),
                        bound=bounds.get(time),
                        **common,
                    )
            else:
                columns = []
                for arm in (0, 1):
                    branch = history_plan(time, float(arm))
                    node = _fit_node_regression(
                        data,
                        branch,
                        carried[(*prefix, arm)],
                        time,
                        horizon,
                        masks=branch.masks(data),
                        fit_rows=train & took(prefix),
                        bound=bounds.get(time),
                        **common,
                    )
                    columns.append(node.initial)
                arms = np.column_stack(columns)
            blip = np.where(at_risk, arms[:, 1] - arms[:, 0], np.nan)
            rule = (
                _rule(blip)
                if time not in later_rules
                else np.asarray(later_rules[time], dtype=float)
            )
            node_blips[:, index] = blip
            node_rules[:, index] = rule
            below[prefix] = np.where(at_risk, arms[rows, rule.astype(np.int64)], _FILLER)
        rules[time], blips[time] = node_rules, node_blips
        carried = below
    assignment = np.zeros((data.n, horizon))
    chosen_blips = np.full((data.n, horizon), np.nan)
    for time in range(1, horizon + 1):
        picked = _prefix_index(assignment[:, : time - 1])
        assignment[:, time - 1] = rules[time][rows, picked]
        chosen_blips[:, time - 1] = blips[time][rows, picked]
    kept = tuple(blips[time] for time in range(2, horizon + 1)) if keep_branch_blips else ()
    return assignment, chosen_blips, kept


def learn_fold_rules(
    data: LongitudinalData,
    plan: Plan,
    *,
    folds: Folds,
    scaler: OutcomeScaler,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    n_jobs: int = 1,
    bounds: Mapping[int, NodeBound] | None = None,
    keep_branch_blips: bool = False,
) -> LearnedRules:
    """Learn every outer fold's rule sequence on its own training rows, one job per fold.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The learned regimen's plan.
    folds : Folds
        The outer split, with at least two folds.
    scaler : OutcomeScaler
        The outcome transformation.
    outcome_learner : Learner
        The last node's regression.
    pseudo_learner : Learner
        The regression at every node below the last.
    n_jobs : int, default=1
        Parallel workers across the outer folds.
    bounds : mapping of int to NodeBound or None, default=None
        The declared outcome bound of each bounded node.
    keep_branch_blips : bool, default=False
        Whether to keep every arm prefix's blip at nodes ``2..K``
        (:attr:`LearnedRules.branch_blips`).  The fit does not: its record reads only the
        blips at each fold's own rules.

    Returns
    -------
    LearnedRules
        Every fold's rule sequence and blips.
    """
    wanted = profiling()

    def run_fold(
        fold: int, train: IntArray
    ) -> tuple[tuple[np.ndarray, FloatArray, tuple[FloatArray, ...]], PhaseProfile | None]:
        rows = np.zeros(data.n, dtype=bool)
        rows[train] = True
        with collect_phases(wanted) as profile:
            learned = _learn_in_fold(
                data,
                plan,
                scaler=scaler,
                outcome_learner=outcome_learner,
                pseudo_learner=pseudo_learner,
                train=rows,
                fold=fold,
                bounds=bounds,
                keep_branch_blips=keep_branch_blips,
            )
        # The rule codes are 0 and 1 (``_rule``): int8 holds them exactly at an eighth of
        # the bytes, while every fold's output waits for the others.
        assignment, blips, branch = learned
        return (assignment.astype(np.int8), blips, branch), profile

    jobs = [(fold, train) for fold, (train, _) in enumerate(folds)]
    # The rule fits select each fold's rule; the recursion under the rules is what is kept.
    with phase("outer_fold_recursion"), not_kept("learned rule's inner cross-fit"):
        outcomes = map_parallel(run_fold, jobs, n_jobs=n_jobs)
    for _, profile in outcomes:
        merge_worker_phases(profile)
    return LearnedRules(
        assignments=tuple(learned[0] for learned, _ in outcomes),
        blips=tuple(learned[1] for learned, _ in outcomes),
        branch_blips=tuple(learned[2] for learned, _ in outcomes) if keep_branch_blips else (),
        folds=folds,
    )


def _regimen_curve(
    data: LongitudinalData,
    fitted: tuple[Plan, Mechanism],
    g_bounds: tuple[float, float],
    predictions: Mapping[int, FloatArray],
    outcome: FloatArray,
) -> FloatArray:
    """Uncentred unit-scale curve at one plan and its own mechanism."""
    plan, mechanism = fitted
    cumulative = mechanism.cumulative(data, plan, g_bounds)
    masks = plan.masks(data)
    curve = predictions[1].copy()
    for time in range(1, data.n_times + 1):
        rows = masks.following(time)
        later = predictions.get(time + 1, outcome)
        curve[rows] += (later[rows] - predictions[time][rows]) / cumulative[rows, time - 1]
    return curve


def pair_fold_transfer(
    data: LongitudinalData,
    plan: Plan,
    mechanism: Mechanism,
    rules: LearnedRules,
    initial: Mapping[int, FloatArray],
    *,
    scaler: OutcomeScaler,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    treatment_learner: Learner,
    censoring_learner: Learner,
    g_bounds: tuple[float, float],
    bounds: Mapping[int, NodeBound] | None,
    n_jobs: int,
) -> FoldTransfer:
    """Fit each unordered pair once and retain only its two weighted moves.

    The fit's trim threshold is shared. The pair computes its own probabilities
    under its own rules, even though the two plans have the same label.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The assignment stitched from the fold rules.
    mechanism : Mechanism
        The fold probabilities and any shared trim threshold.
    rules : LearnedRules
        The rules and their training split.
    initial : mapping of int to ndarray
        Untargeted predictions under the fold rules, by node.
    scaler : OutcomeScaler
        The fit's outcome transformation.
    outcome_learner, pseudo_learner : Learner
        The terminal and earlier regressions.
    treatment_learner, censoring_learner : Learner
        Learners for the factors that the design leaves unknown.
    g_bounds : tuple of float
        Bounds for cumulative probabilities.
    bounds : mapping of int to NodeBound or None
        Bounds applied at each node.
    n_jobs : int
        Maximum parallel jobs.

    Returns
    -------
    FoldTransfer
        Ordered weighted moves on the unit outcome scale.

    Raises
    ------
    PairFitError
        If a pair's training sample cannot support its regressions.
    """
    assignment = rules.folds.assignment
    jobs = list(itertools.combinations(range(rules.folds.n_folds), 2))
    horizon = data.n_times

    def outside(u: int, v: int) -> BoolArray:
        return (assignment != u) & (assignment != v)

    for branch in branch_plans(plan):
        masks = branch.masks(data)
        followers = masks.following(horizon)
        for u, v in jobs:
            with pair_errors(u, (v,), longitudinal=True):
                _require_regimen_followers(
                    data,
                    branch,
                    horizon,
                    masks.at_risk(horizon),
                    followers & outside(u, v),
                    outer_fold=None,
                )

    y = seed_carried(data, scaler, horizon=horizon)
    own = _regimen_curve(data, (plan, mechanism), g_bounds, initial, y)
    trim = mechanism.ratio_trims.get(plan.label)
    mass = data.weights / data.weights.sum()

    def run_pair(u: int, v: int) -> tuple[float, float]:
        train = outside(u, v)
        with pair_errors(u, (v,), longitudinal=True):
            codes, _, _ = _learn_in_fold(
                data,
                plan,
                scaler=scaler,
                outcome_learner=outcome_learner,
                pseudo_learner=pseudo_learner,
                train=train,
                fold=None,
                bounds=bounds,
            )
            pair = plan.with_assignment(codes)
            refit = fit_mechanism(
                data,
                [pair],
                folds=Folds.single(data.n),
                fit_rows=train,
                treatment_learner=treatment_learner,
                censoring_learner=censoring_learner,
            )
            if trim is not None:
                entries = node_ratio_entries(data, pair, refit)
                capped = replace(
                    trim,
                    entries=entries,
                    trimmed=entries > trim.threshold,
                    cumulative=np.cumprod(np.minimum(entries, trim.threshold), axis=1),
                )
                refit = replace(refit, ratio_trims={pair.label: capped})
            nodes = untargeted_recursion(
                data,
                pair,
                masks=pair.masks(data),
                horizon=horizon,
                scaler=scaler,
                cause=None,
                outcome_learner=outcome_learner,
                pseudo_learner=pseudo_learner,
                fit_rows=train,
                bounds=bounds,
            )
        other = _regimen_curve(
            data, (pair, refit), g_bounds, {node.time: node.initial for node in nodes}, y
        )
        moved = mass * (own - other)
        return float(moved[assignment == u].sum()), float(moved[assignment == v].sum())

    with phase("fold_pairs"), not_kept("learned rule's inner cross-fit"):
        results = map_parallel(run_pair, jobs, n_jobs=n_jobs)
    moves = {}
    for (u, v), (left, right) in zip(jobs, results, strict=True):
        moves[u, v], moves[v, u] = left, right
    return transfer_from_moves(moves, data.weights, assignment)


def fit_learned_regimen(
    data: LongitudinalData,
    plan: Plan,
    mechanism: Mechanism,
    rules: LearnedRules,
    *,
    treatment_learner: Learner,
    censoring_learner: Learner,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    scaler: OutcomeScaler,
    g_bounds: tuple[float, float],
    alpha: float,
    max_iter: int,
    tol: float,
    n_jobs: int = 1,
    stopping: str = "relative",
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
    node_bounds: Mapping[int, NodeBound] | None = None,
) -> RegimenFit:
    """Target the learned regimen: each fold's recursion under its rules, then one pooled pass.

    Each fold's untargeted recursion runs under that fold's rules on its training rows
    (:attr:`~cleverly.longitudinal.sequential.FoldRecursionCell.fold_assignments`), which is the
    shipped recursion of a known rule.  Each row's held-out prediction is stitched, and one
    pooled logistic fluctuation per node, from the last node down to the first, targets them
    under the stitched plan, with the mechanism evaluated at each row's own rule.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The stitched plan: each row's arms from the fold that held it out.
    mechanism : Mechanism
        The out-of-fold mechanism, evaluated at ``plan``.
    rules : LearnedRules
        Every fold's rules.
    treatment_learner : Learner
        Treatment regression for each pair.
    censoring_learner : Learner
        Retention regression for each pair.
    outcome_learner : Learner
        The regression at the last node.
    pseudo_learner : Learner
        The regression at every node below the last.
    scaler : OutcomeScaler
        The outcome transformation.
    g_bounds : tuple of float
        The cumulative mechanism bounds.
    alpha : float
        Probability bound of the logistic submodel.
    max_iter : int
        Largest number of Newton iterations per node.
    tol : float
        Relative-score convergence tolerance.
    n_jobs : int, default=1
        Parallel workers across the outer folds.
    stopping : {"relative", "scaled_var", "sample_size"}, default="relative"
        The rule that decides each node's pooled score equation is solved.
    step_bound : float or None, default=None
        The longest step of one iteration of a node's targeting.
    step_search : bool, default=True
        Whether a bounded step searches its length.
    iterate : {"last", "best"}, default="last"
        Which iterate of a node's walk is reported.
    node_bounds : mapping of int to NodeBound or None, default=None
        The declared outcome bound of each bounded node.

    Returns
    -------
    RegimenFit
        The pooled-targeted fit.
    """
    horizon = data.n_times
    cumulative_unbounded, cumulative = mechanism.cumulative_with_unbounded(data, plan, g_bounds)
    with phase("mask_construction"):
        masks = plan.masks(data)
    (stitched,) = untargeted_fold_recursions(
        data,
        (FoldRecursionCell(plan, masks, horizon, node_bounds, fold_assignments=rules.assignments),),
        folds=rules.folds,
        scaler=scaler,
        cause=None,
        outcome_learner=outcome_learner,
        pseudo_learner=pseudo_learner,
        n_jobs=n_jobs,
    )
    steps = _pooled_targeting(
        data,
        plan,
        masks,
        cumulative,
        stitched,
        numerator=None,
        scaler=scaler,
        horizon=horizon,
        cause=None,
        alpha=alpha,
        max_iter=max_iter,
        tol=tol,
        stopping=stopping,
        step_bound=step_bound,
        step_search=step_search,
        iterate=iterate,
        node_bounds=node_bounds,
    )
    fit = _finish_regimen_fit(
        data,
        plan,
        steps,
        cumulative_unbounded,
        cumulative,
        horizon=horizon,
        cause=None,
        numerator=None,
    )
    if rules.folds.n_folds < 3 or not cast(LearnedRegimen, plan.regimen).fold_covariance:
        return fit
    try:
        transfer = pair_fold_transfer(
            data,
            plan,
            mechanism,
            rules,
            {step.time: step.initial for step in fit.steps},
            scaler=scaler,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            treatment_learner=treatment_learner,
            censoring_learner=censoring_learner,
            g_bounds=g_bounds,
            bounds=node_bounds,
            n_jobs=n_jobs,
        )
    except PairFitError as error:
        warn(
            "The variance of the learned rule's value leaves out the covariance "
            f"between folds: the rule cannot be learned {error}. The interval can be too short "
            "where effects are small.",
            UserWarning,
            stacklevel=2,
        )
        return fit
    return replace(fit, folds=transfer)


# --------------------------------------------------------------------------- record


@dataclass(frozen=True)
class LearnedRegimenNode:
    """Record one decision node of a learned regimen: what its fold rules did.

    Parameters
    ----------
    node : int
        The decision node, counted from one.
    treatment : str
        The node's treatment column.
    arms : tuple of str
        The node's two treatment levels in arm-code order; the rule treats with the second.
    treated_shares : tuple of float
        For each fold, the share of its validation rows at risk at this node under the fold's
        own rules that the fold's rule treats.  At the first node every row is at risk.
    gap_quantiles : tuple of tuple of float
        For each fold, quantiles of the absolute blip behind the rule on the same rows, at
        :data:`LEARNED_REGIMEN_QUANTILE_LEVELS`, on the scale the regressions are fitted on.
        Mass near 0 speaks against the margin condition of a fixed rule limit.
    rule_disagreement : float
        The share of rows at which the fold rules do not all assign the same arm, read from
        every fold's rule on every row (at node ``k``, on the rows uncensored through node
        ``k - 1``).  At node ``k`` a fold's code is the rule of the arm prefix that fold's
        earlier rules chose, so the share also counts rows whose folds chose different earlier
        arms.  Rules that settle to one limit agree almost everywhere.
    """

    node: int
    treatment: str
    arms: tuple[str, str]
    treated_shares: tuple[float, ...]
    gap_quantiles: tuple[tuple[float, ...], ...]
    rule_disagreement: float


@dataclass(frozen=True, eq=False)
class LearnedRegimenRecord:
    """Record what a learned-regimen fit estimated, under ``result.learned_regimen``.

    The fitted fold models are not kept.  Each fold's rules on every row are, so a refit of
    a fold's rules can be checked against it, and the stitched assignment each row followed is
    ``result.fits[...].assignment``.

    Parameters
    ----------
    label : str
        The label of the regimen.
    seed : int or None
        The seed of the split and the learners, as ``result.repeats[0].seed`` records it.
    fold_sizes : tuple of int
        The validation rows of each outer fold.
    nodes : tuple of LearnedRegimenNode
        One record per decision node, in time order.
    fold_rules : numpy.ndarray
        The ``(V, n, K)`` arm codes of every fold's rules on every row, as
        :attr:`LearnedRules.assignments` holds them.
    fold_blips : numpy.ndarray
        The ``(V, n, K)`` blips behind them, as :attr:`LearnedRules.blips` holds them.

    Attributes
    ----------
    n_folds : int
    fold_weights : tuple of float
    target : str
    quantile_levels : tuple of float
    """

    label: str
    seed: int | None
    fold_sizes: tuple[int, ...]
    nodes: tuple[LearnedRegimenNode, ...]
    fold_rules: np.ndarray = field(repr=False)
    fold_blips: np.ndarray = field(repr=False)

    @property
    def n_folds(self) -> int:
        """Return the number of outer folds."""
        return len(self.fold_sizes)

    @property
    def fold_weights(self) -> tuple[float, ...]:
        """Return each fold's weight ``n_v / n`` in the target and the estimate."""
        total = float(sum(self.fold_sizes))
        return tuple(float(size) / total for size in self.fold_sizes)

    @property
    def target(self) -> str:
        """Return what the reported value is (:data:`LEARNED_REGIMEN_TARGET`)."""
        return LEARNED_REGIMEN_TARGET

    @property
    def quantile_levels(self) -> tuple[float, ...]:
        """Return the levels of each node's gap quantiles."""
        return LEARNED_REGIMEN_QUANTILE_LEVELS

    def describe(self) -> str:
        """Return the line that a summary prints for this fit.

        Returns
        -------
        str
            The target, the fold count, how the rules are learned, the range of each node's
            treated share over the folds, and the share of rows on which the fold rules
            disagree.
        """
        weights = self.fold_weights
        shares = " ".join(
            f"Node {node.node} ({node.treatment}): the rules treat {min(node.treated_shares):.3g}"
            f" to {max(node.treated_shares):.3g} of the rows at risk by fold, and disagree on "
            f"{node.rule_disagreement:.3g} of the rows."
            for node in self.nodes
        )
        # Two nodes keep the words "rule pair"; more read "rule sequence".
        noun = "pair" if len(self.nodes) == 2 else "sequence"
        order = (
            "the second-node rule given the first-node arm, then the first-node rule under it"
            if len(self.nodes) == 2
            else f"each node's rule given the earlier arms, from node {len(self.nodes)} back to "
            "node 1, each under the learned later rules"
        )
        return (
            f"Target: the values of the {self.n_folds} rule {noun}s learned on the training "
            f"folds, each {noun} evaluated on the fold it did not train on and pooled over every "
            f"validation row, weighted by each fold's share of the rows (fold weights "
            f"{min(weights):.3g} to {max(weights):.3g}). The target depends on the data, "
            f"because the rules do (van der Laan and Luedtke 2015, Section 7). Each {noun} is "
            f"learned by backward plug-in Q-learning of the fold's own regressions: {order}. "
            f"{shares}"
        )


def _quantiles(values: FloatArray) -> tuple[float, ...]:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return tuple(float("nan") for _ in LEARNED_REGIMEN_QUANTILE_LEVELS)
    return tuple(
        float(value) for value in np.quantile(np.abs(finite), LEARNED_REGIMEN_QUANTILE_LEVELS)
    )


def _disagreement(columns: np.ndarray, rows: BoolArray) -> float:
    if not rows.any():
        return 0.0
    picked = columns[:, rows]
    return float(np.mean(np.any(picked != picked[:1], axis=0)))


def learned_regimen_record(
    data: LongitudinalData,
    plan: Plan,
    rules: LearnedRules,
    *,
    seed: int | None,
) -> LearnedRegimenRecord:
    """Build the record of a learned-regimen fit from its fold rules.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The learned regimen's plan.
    rules : LearnedRules
        Every fold's rules.
    seed : int or None
        The seed of the split.

    Returns
    -------
    LearnedRegimenRecord
        The record.
    """
    folds = rules.folds
    horizon = data.n_times
    # int8 codes, stacked as they are: the treated shares and the disagreement read 0/1
    # values, which compare and sum exactly in either dtype.
    assignments = np.stack(rules.assignments).astype(np.int8, copy=False)
    blips = np.stack(rules.blips)
    observed = np.column_stack(
        [np.asarray(data.node_codes(time), dtype=float) for time in range(1, horizon + 1)]
    )
    shares: list[list[float]] = [[] for _ in range(horizon)]
    gaps: list[list[tuple[float, ...]]] = [[] for _ in range(horizon)]
    # Node k reads the rows uncensored through k - 1.  A held-out row is at risk under its
    # fold's rules when it also took the fold's arms at every earlier node.
    uncensored = [np.asarray(data.uncensored_through(time - 1)) for time in range(1, horizon + 1)]
    for fold, (_, test) in enumerate(folds):
        held = np.zeros(data.n, dtype=bool)
        held[test] = True
        followed = held.copy()
        for column in range(horizon):
            if column:
                followed &= observed[:, column - 1] == assignments[fold, :, column - 1]
            rows = followed & uncensored[column]
            treated = assignments[fold, rows, column]
            shares[column].append(float(np.mean(treated)) if treated.size else float("nan"))
            gaps[column].append(_quantiles(blips[fold, rows, column]))
    nodes = tuple(
        LearnedRegimenNode(
            node=column + 1,
            treatment=str(data.treatment_names[column]),
            arms=tuple(str(level) for level in data.treatment_levels[column]),  # type: ignore[arg-type]
            treated_shares=tuple(shares[column]),
            gap_quantiles=tuple(gaps[column]),
            rule_disagreement=_disagreement(assignments[:, :, column], uncensored[column]),
        )
        for column in range(horizon)
    )
    return LearnedRegimenRecord(
        label=plan.label,
        seed=seed,
        fold_sizes=tuple(int(np.sum(folds.assignment == fold)) for fold in range(folds.n_folds)),
        nodes=nodes,
        fold_rules=assignments,
        fold_blips=blips,
    )
