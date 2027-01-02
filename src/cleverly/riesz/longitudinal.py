"""The longitudinal adapter of the Riesz engine: a regimen mean or contrast, node by node.

A static or deterministic dynamic regimen on ``T`` categorical nodes with an end-of-study
outcome and censoring is a nested functional of ``J = T`` stages, stored innermost first:
stored stage ``j`` is node ``t = T - j``, its moment rows ``A_j`` are the rows at risk at node
``t`` and its residual rows ``R_j`` the rows that followed the regimen through ``t`` (plan 3.4).

The regression phase is the shipped one: the untargeted cross-fit recursion of every outer
fold and its stitch (:func:`~cleverly.longitudinal.sequential.untargeted_fold_recursions`), as
:class:`~cleverly.longitudinal.LTMLE` runs it before its node fluctuations. Only the targeting
differs. Each node is fluctuated once over its followers, innermost first, with the node's
representer products

.. code-block:: text

    omega_observed[j] = prod(alpha[k], k = j..J-1)       on the residual
    omega_plugin[j]   = alpha_star[j] * omega_observed[j+1]   on the plug-in

and the targeted plug-in is the next node's pseudo-outcome. The estimate and its influence curve
are then assembled by the shipped code from the targeted steps, with ``omega_observed`` as each
node's residual multiplier, so clusters, weights, contrasts and repeats are read as on an
``LTMLE`` fit.

The analytic representer is declared cumulatively from the bounded cumulative mechanism:
``omega_observed`` is the node's clever covariate ``1(followed through t) / Gbar_t`` and
``omega_plugin`` its value at the regimen's assignment, ``1 / Gbar_t`` on the rows at risk. The
stage factor ``alpha_t = 1(followed at t) Gbar_{t-1} / Gbar_t`` is derived from them, and the
treatment and censoring factors it was built from are recorded as its components. Under the
weighted submodel the fluctuation is ``LTMLE``'s intercept update with the cumulative weight in
the loss, so the fit equals ``LTMLE`` (plan D15, T-PAR-L). The covariate submodel solves the same
score along another path.

The direct representer learns each node's factor ``alpha_t`` on its moment rows by the
minimum-distance Lasso of the point engine: the history is the node's regression design, the
cell is the indicator of following the regimen at the node, and the intervention state sets the
cell to one (plan 2.5). No treatment or censoring model is fitted, and the products are formed
by :class:`~cleverly.riesz.representers.ComposedRepresenter`. Learning the cumulative product
directly is refused (R-D2).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from typing import Any, Literal

import numpy as np

from .._inference_status import precedent_status
from .._typing import BoolArray, FloatArray, IntArray, Learner
from .._warnings import warn as _warn
from ..data.weighting import positive_rows
from ..exceptions import CapabilityError, ConvergenceWarning
from ..fluctuation.iterative import Fluctuation, InitialFit
from ..fluctuation.submodel import Submodel
from ..inference.influence import stamp_inference
from ..learners._keeping import LATER_RELEASE_REFUSAL, check_keep_learners, refuse_keeping
from ..learners.crossfit import Folds
from ..longitudinal import _memory_guard
from ..longitudinal.data import LongitudinalData, RegimenMasks
from ..longitudinal.estimator import (
    LTMLE,
    LongitudinalResult,
    _fit_key,
    _unavailable_mechanism,
    _with_node_ratio,
)
from ..longitudinal.msm import MSMRegimenFit
from ..longitudinal.regimen import Plan, declares_mtp, declares_policy, declares_tilt
from ..longitudinal.sequential import (
    _FILLER,
    _REGIMEN_ARM,
    FoldRecursionCell,
    Mechanism,
    NodeInputs,
    RegimenFit,
    SuppliedFactors,
    _clever_covariate,
    _finish_regimen_fit,
    _targeted_step,
    constant_target,
    node_floor,
    node_ratios,
    pooled_node_inputs,
    seed_carried,
    untargeted_fold_recursions,
)
from ..utils.bounds import OutcomeFloor, OutcomeScaler
from . import _memory as riesz_memory
from ._moments import CACHE_BYTES, cache_limit, cache_threshold
from ._refusals import R_G3, R_G4, R_G6, R_G7, R_L1, R_X1, dictionary_size_refusal
from .diagnostics import (
    StageDiagnostics,
    clipping,
    direct_diagnostics,
    tails,
    warn_extreme_tails,
)
from .dictionary import StageDictionary, fit_dictionary, history_kinds
from .direct import (
    DirectRepresenter,
    MemberRepresenter,
    PointHistory,
    _bind_dictionaries,
    _evaluate,
    _moment_trains,
    _plan_solves,
    stage_source,
)
from .min_distance import MAX_SWEEPS, DirectFit, fit_streamed
from .representers import (
    AnalyticRepresenter,
    Component,
    ComposedRepresenter,
    DirectRiesz,
    Representer,
)
from .result import RieszStageFit
from .targeting import StageName, check_direction, route_failure, solve_stage

__all__ = [
    "RieszLTMLE",
    "RieszRegimenFit",
    "analytic_regimen_representer",
    "direct_regimen_representer",
    "fit_regimen_riesz",
]

#: The inference status of a fit whose stage score equation was left unsolved.
UNSOLVED: Literal["riesz_score_unsolved"] = "riesz_score_unsolved"

#: The inference status of a direct fit with a dictionary classified as fixed (plan 2.7).
FIXED_DICTIONARY: Literal["riesz_fixed_dictionary_plugin"] = "riesz_fixed_dictionary_plugin"


@dataclass(frozen=True)
class RieszRegimenFit(RegimenFit):
    """One regimen's sequential fit, with the arrays each node was targeted with.

    It is the shipped :class:`~cleverly.longitudinal.sequential.RegimenFit`, which every
    estimate, curve and contrast of the result reads, with one
    :class:`~cleverly.riesz.RieszStageFit` per node stored innermost first. Its fields are
    the shipped record's, then the three below.

    Attributes
    ----------
    stages : tuple of RieszStageFit
        One record per node, innermost (the last node) first.
    strategy : {"analytic", "direct"}
        Where each node's representer came from.
    submodel : {"covariate", "weighted"}
        The fluctuation submodel.
    """

    stages: tuple[RieszStageFit, ...] = ()
    strategy: Literal["analytic", "direct"] = "analytic"
    submodel: Literal["covariate", "weighted"] = "covariate"

    @property
    def solved(self) -> bool:
        """Whether every node's score equation and every direct solve met its tolerance."""
        fluctuations = all(stage.fluctuation.converged for stage in self.stages)
        direct = all(
            fit.converged
            for stage in self.stages
            if stage.direct is not None
            for member in stage.direct.members
            for fit in member.fits
        )
        return fluctuations and direct


# ------------------------------------------------------------------ the representers


def analytic_regimen_representer(
    data: LongitudinalData,
    plan: Plan,
    masks: RegimenMasks,
    mechanism: Mechanism,
    cumulative: FloatArray,
    *,
    horizon: int,
) -> ComposedRepresenter:
    """The analytic representer of one regimen, declared cumulatively (plan 3.4).

    Stored stage ``j`` is node ``t = horizon - j``. Its products are the shipped clever
    covariate of the node, ``1(followed through t) / Gbar_t``, and its value at the regimen's
    assignment on the rows at risk, ``1 / Gbar_t``, where ``Gbar_t`` is the bounded cumulative
    mechanism. The components are the node's raw treatment factor ``1(A_t = d_t) / g_t`` and,
    with censoring, its retention factor ``1(C_t = 0) / c_t``, each on the rows at risk and at
    the regimen's state ``1 / g_t`` and ``1 / c_t``.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The resolved regimen.
    masks : RegimenMasks
        The regimen's prefix scans.
    mechanism : Mechanism
        The draw's out-of-fold mechanism.
    cumulative : ndarray of shape (n, T)
        The bounded out-of-fold cumulative mechanism of the regimen.
    horizon : int
        The last node.

    Returns
    -------
    ComposedRepresenter
        The products and the factors, innermost first.
    """
    stages = []
    products = []
    for time in range(horizon, 0, -1):
        at_risk = masks.at_risk(time)
        counterfactual, clever = _clever_covariate(
            at_risk, masks.following(time), cumulative, time, numerator=None
        )
        products.append((clever, counterfactual))
        treatment = np.asarray(mechanism.treatment[time - 1][plan.label], dtype=float)
        inverse = np.where(at_risk, 1.0 / np.where(at_risk, treatment, 1.0), 0.0)
        # Followed through ``t``: on the rows at risk, which followed through ``t - 1``, it is
        # ``A_t = d_t``, read from the shipped prefix scan, which dispatches on the node kind.
        followed = np.asarray(masks.followed[:, time], dtype=bool)
        factors = [Component("treatment", np.where(followed, inverse, 0.0), inverse)]
        if data.censoring_names:
            retention = np.asarray(mechanism.censoring[time - 1][plan.label], dtype=float)
            kept = np.where(at_risk, 1.0 / np.where(at_risk, retention, 1.0), 0.0)
            uncensored = np.asarray(data.uncensored[:, time - 1], dtype=bool)
            factors.append(Component("censoring", np.where(uncensored, kept, 0.0), kept))
        stages.append(tuple(factors))
    return ComposedRepresenter(tuple(stages), cumulative=tuple(products))


def _stage_history(
    data: LongitudinalData, masks: RegimenMasks, time: int, label: str
) -> PointHistory:
    """Node ``time``'s history as a one-member point history: the regression design and cell.

    The design is the node's covariate history ``[W, L_1, ..., L_t]``, on which the node's
    regression of a static or dynamic regimen is fitted among the followers. The cell is the
    indicator of following the regimen through ``t``, and the intervention state sets it to one,
    so the representer learned on the rows at risk is ``1(followed at t) / P(followed at t |
    H_t)`` (plan 2.5).
    """
    names = tuple(data.history_names(time))
    observed = np.asarray(data.covariate_history(time), dtype=float)
    return PointHistory(
        names=names,
        observed=observed,
        declared_continuous=(False,) * len(names),
        levels=(1.0,),
        labels=(label,),
        states={1.0: observed},
        cells={1.0: np.asarray(masks.following(time), dtype=float)},
        policy=False,
    )


def _stage_dictionaries(
    history: PointHistory,
    moment_rows: BoolArray,
    folds: Folds,
    strategy: DirectRiesz,
    stage: StageName,
    label: str,
    *,
    metadata_only: bool = False,
) -> tuple[StageDictionary, ...]:
    """Each outer fold's dictionary on its training moment rows, refusing an oversized one."""
    trains = _moment_trains(folds, moment_rows, stage.stage)
    n_max = max(int(train.size) for train in trains)
    continuous = history_kinds(
        history.observed, moment_rows, continuous=history.declared_continuous
    )
    dictionaries = []
    for train in trains:
        rows = np.zeros(len(moment_rows), dtype=bool)
        rows[train] = True
        fitted = fit_dictionary(
            strategy.dictionary,
            history.observed,
            rows,
            names=history.names,
            declared_continuous=continuous,
            n_max=n_max,
            metadata_only=metadata_only,
        )
        refusal = dictionary_size_refusal(
            stage.text(label), fitted.n_columns, default=fitted.default
        )
        if refusal is not None:
            raise CapabilityError.from_refusal(refusal)
        dictionaries.append(fitted)
    return tuple(dictionaries)


def _fit_stage(
    data: LongitudinalData,
    history: PointHistory,
    moment_rows: BoolArray,
    folds: Folds,
    strategy: DirectRiesz,
    dictionaries: tuple[StageDictionary, ...],
    *,
    stage: StageName,
    seed: int | None,
) -> DirectRepresenter:
    """One node's direct representer, fitted on each outer fold's training moment rows."""
    n = data.n
    weights = np.asarray(data.weights, dtype=float)
    units = np.arange(n) if data.cluster is None else np.asarray(data.cluster, dtype=np.int64)
    assignment = np.asarray(folds.assignment, dtype=int)
    (level,) = history.levels
    (label,) = history.labels
    c3 = 0.1 if strategy.c3 is None else float(strategy.c3)
    max_iter = 10 if strategy.max_iter is None else int(strategy.max_iter)
    fits: list[DirectFit] = []
    trains = _moment_trains(folds, moment_rows, stage.stage)
    dictionaries = _bind_dictionaries(dictionaries, history, trains)

    def solve_fold(fold: int, indices: IntArray) -> None:
        dictionary = dictionaries[fold]._working(strategy.tuning)
        fits.append(
            fit_streamed(
                stage_source(dictionary, history, (level,), indices),
                weights[indices],
                units[indices],
                penalty=strategy.penalty,
                tuning=strategy.tuning,
                c2=float(strategy.c2),
                c3=c3,
                max_iter=max_iter,
                inner_folds=int(strategy.inner_folds),
                rng=np.random.default_rng(
                    [0 if seed is None else int(seed), fold, stage.paper_index]
                ),
                where=f"{stage.text(label)}, outer fold {fold}",
            )
        )

    for fold, indices in enumerate(trains):
        solve_fold(fold, indices)
    unsolved = [fold for fold, fit in enumerate(fits) if not fit.converged]
    if unsolved:
        _warn(
            f"the direct representer of {stage.text(label)} reached {MAX_SWEEPS:,} "
            "coordinate-descent sweeps without meeting its stopping rule at the chosen "
            f"penalty of outer fold(s) {unsolved}. The point estimate stands; its interval, "
            "p-value and band are withheld (riesz_score_unsolved).",
            ConvergenceWarning,
            stacklevel=2,
        )
    searching = [
        fold for fold, fit in enumerate(fits) if fit.converged and not fit.selection_converged
    ]
    if searching:
        _warn(
            f"the penalty search of the direct representer of {stage.text(label)} reached "
            f"{MAX_SWEEPS:,} coordinate-descent sweeps on an inner fold of outer fold(s) "
            f"{searching}, so a held-out loss of the search reads an unfinished solve. "
            "The chosen penalty's representer is solved on the whole fold. "
            "This warning alone does not withhold inference.",
            ConvergenceWarning,
            stacklevel=2,
        )
    stored = tuple(fits)
    values = _evaluate(
        dictionaries, {level: stored}, assignment, history, [(level, None), (level, level)]
    )
    member = MemberRepresenter(
        level, label, values[level, None], {level: values[level, level]}, stored
    )
    return DirectRepresenter(
        members=(member,),
        dictionaries=dictionaries,
        folds=assignment.copy(),
        train_rows=tuple(trains),
        history=history,
        tuning=strategy.tuning,
    )


def plan_regimen_dictionaries(
    data: LongitudinalData,
    plan: Plan,
    folds: Folds,
    strategy: DirectRiesz,
    *,
    horizon: int,
    metadata_only: bool = False,
) -> dict[int, tuple[PointHistory, tuple[StageDictionary, ...]]]:
    """Every node's history and fold dictionaries, before any learner (R-D4 refuses here).

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The resolved regimen.
    folds : Folds
        The outer folds.
    strategy : DirectRiesz
        The declared direct representer.
    horizon : int
        The last node.
    metadata_only : bool
        Skip continuous support until binding to the fitted history.

    Returns
    -------
    dict of int to tuple
        By node, its history and each fold's dictionary.

    Raises
    ------
    CapabilityError
        R-D4, when a node's dictionary, default or declared, exceeds the solver's column
        limit.
    """
    masks = plan.masks(data)
    out = {}
    for time in range(horizon, 0, -1):
        stage = StageName(horizon - time, horizon)
        history = _stage_history(data, masks, time, plan.label)
        out[time] = (
            history,
            _stage_dictionaries(
                history,
                positive_rows(data.weights, masks.at_risk(time)),
                folds,
                strategy,
                stage,
                plan.label,
                metadata_only=metadata_only,
            ),
        )
    return out


def direct_regimen_representer(
    data: LongitudinalData,
    plan: Plan,
    folds: Folds,
    strategy: DirectRiesz,
    *,
    horizon: int,
    seed: int | None,
) -> tuple[ComposedRepresenter, dict[int, DirectRepresenter]]:
    """The direct representer of one regimen: each node's factor learned on its moment rows.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel: weights and clusters.
    plan : Plan
        The resolved regimen.
    folds : Folds
        The outer folds, shared with the regressions.
    strategy : DirectRiesz
        The tuning settings.
    horizon : int
        The last node.
    seed : int or None
        The seed each node's inner folds are drawn from.

    Returns
    -------
    tuple of ComposedRepresenter and dict
        The products, formed innermost first from one ``"direct"`` factor per node, and by
        node the stored fits that reproduce each factor.
    """
    masks = plan.masks(data)
    planned = plan_regimen_dictionaries(
        data, plan, folds, strategy, horizon=horizon, metadata_only=True
    )
    stages = []
    fitted: dict[int, DirectRepresenter] = {}
    for time in range(horizon, 0, -1):
        stage = StageName(horizon - time, horizon)
        history, dictionaries = planned[time]
        at_risk = masks.at_risk(time)
        representer = _fit_stage(
            data,
            history,
            positive_rows(data.weights, at_risk),
            folds,
            strategy,
            dictionaries,
            stage=stage,
            seed=seed,
        )
        fitted[time] = representer
        (member,) = representer.members
        alpha = np.where(at_risk, member.alpha, 0.0)
        alpha_star = np.where(at_risk, member.alpha_star, 0.0)
        stages.append((Component("direct", alpha, alpha_star),))
    return ComposedRepresenter(tuple(stages)), fitted


# ------------------------------------------------------------------ the targeting


def _constant_node(node: NodeInputs, name: str, obs_weights: FloatArray) -> Fluctuation | None:
    """The zero fluctuation of a node whose regression already equals its constant target.

    The constant-target short circuit of the shipped node fluctuation: the score is zero at
    ``epsilon = 0``, and the logistic solver would chase a prediction of 0 or 1.
    """
    rows = node.fitted_on & (obs_weights > 0.0)
    constant = constant_target(node.pseudo_outcome, rows)
    if constant is None or not np.all(np.asarray(node.initial)[rows] == constant):
        return None
    zero = np.zeros(1)
    return Fluctuation(
        epsilon=zero,
        targeted=InitialFit(node.initial, {_REGIMEN_ARM: node.initial}),
        score=zero,
        converged=True,
        n_iter=0,
        trace=(0.0,),
        method="iterative",
        names=(name,),
        score_initial=zero,
    )


def _target_node(
    node: NodeInputs,
    observed: FloatArray,
    plugin: FloatArray,
    weights: FloatArray,
    *,
    member: str,
    stage: StageName,
    form: Literal["covariate", "weighted"],
    kind: Literal["logistic", "linear"],
    floor: OutcomeFloor,
    max_iter: int,
    tol: float,
) -> tuple[Submodel, Fluctuation]:
    """One node's pooled fluctuation over its followers, guarded before and routed after."""
    name = f"epsilon[{member}, t={node.time}]"
    submodel = Submodel(
        observed.reshape(-1, 1),
        {_REGIMEN_ARM: plugin.reshape(-1, 1)},
        (name,),
        "sequential",
    )
    constant = _constant_node(node, name, weights)
    if constant is not None:
        return submodel, constant
    check_direction(
        submodel.observed,
        node.pseudo_outcome,
        weights,
        node.fitted_on,
        members=(member,),
        stage=stage,
        kind=kind,
        floor=floor,
    )
    fluctuation = solve_stage(
        node.pseudo_outcome,
        InitialFit(node.initial, {_REGIMEN_ARM: node.initial}),
        submodel,
        weights,
        node.fitted_on,
        form=form,
        kind=kind,
        floor=floor,
        max_iter=max_iter,
        tol=tol,
    )
    route_failure(fluctuation, members=(member,), stage=stage, tol=tol)
    return submodel, fluctuation


def _check_regimens(regimens: Sequence[Any]) -> None:
    """Check the declarations even when a policy resolved to a point mass."""
    if any(getattr(item, "learned", False) is True for item in regimens):
        raise CapabilityError.from_refusal(R_G7)
    if declares_tilt(regimens):
        raise CapabilityError.from_refusal(R_X1)
    # R-G3 before R-G6, as the catalog reads its rows.
    if declares_policy(regimens):
        raise CapabilityError.from_refusal(R_G3)
    if declares_mtp(regimens):
        raise CapabilityError.from_refusal(R_G6)


def fit_regimen_riesz(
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
    strategy: Representer,
    form: Literal["covariate", "weighted"],
    kind: Literal["logistic", "linear"],
    alpha: float | str,
    max_iter: int,
    tol: float,
    n_jobs: int,
    seed: int | None,
) -> RieszRegimenFit:
    """Fit one regimen: the shipped untargeted recursion, then Riesz targeting node by node.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        A resolved static regimen or fixed rule on categorical treatment nodes.
    mechanism : Mechanism
        The draw's out-of-fold mechanism; it holds no number on a direct fit.
    outcome_learner : Learner
        The regression at the last node.
    pseudo_learner : Learner
        The regression at every earlier node.
    folds : Folds
        The outer folds, at least two.
    scaler : OutcomeScaler
        The outcome transformation.
    g_bounds : tuple of float
        The bounds of the cumulative mechanism.
    horizon : int
        The last node.
    strategy : AnalyticRepresenter or DirectRiesz
        Where each node's representer comes from.
    form : {"covariate", "weighted"}
        The fluctuation submodel.
    kind : {"logistic", "linear"}
        The fluctuation's link.
    alpha : float or "auto"
        The ``submodel_alpha`` of the fit.
    max_iter : int
        The most Newton steps of a node.
    tol : float
        The tolerance on a node's relative score.
    n_jobs : int
        Parallel workers across the outer folds.
    seed : int or None
        The seed of a direct representer's inner folds.

    Returns
    -------
    RieszRegimenFit
        The shipped fit assembled from the targeted nodes, with each node's record.

    Raises
    ------
    CapabilityError
        If the regimen is learned or declares a tilt, modified policy or stochastic policy.
    """
    _check_regimens((plan.regimen,))
    cumulative_unbounded, cumulative = mechanism.cumulative_with_unbounded(data, plan, g_bounds)
    masks = plan.masks(data)
    direct: dict[int, DirectRepresenter] = {}
    if isinstance(strategy, DirectRiesz):
        representer, direct = direct_regimen_representer(
            data, plan, folds, strategy, horizon=horizon, seed=seed
        )
    else:
        representer = analytic_regimen_representer(
            data, plan, masks, mechanism, cumulative, horizon=horizon
        )
    (stitched,) = untargeted_fold_recursions(
        data,
        (FoldRecursionCell(plan, masks, horizon, None),),
        folds=folds,
        scaler=scaler,
        cause=None,
        outcome_learner=outcome_learner,
        pseudo_learner=pseudo_learner,
        n_jobs=n_jobs,
    )
    numerator = plan.cumulative_numerator(data)
    weights = np.asarray(data.weights, dtype=float)
    fold_ids = np.asarray(folds.assignment, dtype=int).copy()
    carried = seed_carried(data, scaler, horizon=horizon)
    steps = []
    records = []
    for j, time in enumerate(range(horizon, 0, -1)):
        stage = StageName(j, horizon)
        node = pooled_node_inputs(
            data, plan, stitched, masks, cumulative, numerator, carried, time, None
        )
        observed = np.asarray(representer.omega_observed(j), dtype=float)
        plugin = np.asarray(representer.omega_plugin(j), dtype=float)[:, 0]
        floor = node_floor(alpha, node, weights, plan.drawn_probability(data))
        _, fluctuation = _target_node(
            node,
            observed,
            plugin,
            weights,
            member=plan.label,
            stage=stage,
            form=form,
            kind=kind,
            floor=floor,
            max_iter=max_iter,
            tol=tol,
        )
        step = _targeted_step(
            node,
            fluctuation,
            regression_target=stitched.regression_target[time],
            constant_folds=stitched.constant_folds.get(time, ()),
        )
        if direct:
            # The residual multiplier is the learned product, not the mechanism's clever
            # covariate, which a direct fit never computes.
            step = replace(step, clever=np.where(node.fitted_on, observed, 0.0))
        steps.append(step)
        records.append(
            _record(
                node,
                fluctuation,
                representer,
                j,
                stage=stage,
                member=plan.label,
                folds=fold_ids,
                strategy="direct" if direct else "analytic",
                weights=weights,
                floor=floor,
                direct=direct.get(time),
            )
        )
        carried = np.where(node.at_risk, step.value, _FILLER)
    steps.reverse()
    fit = _finish_regimen_fit(
        data,
        plan,
        steps,
        cumulative_unbounded,
        cumulative,
        horizon=horizon,
        cause=None,
        numerator=numerator,
    )
    shipped = {item.name: getattr(fit, item.name) for item in fields(fit)}
    return RieszRegimenFit(
        **shipped,
        stages=tuple(records),
        strategy="direct" if direct else "analytic",
        submodel=form,
    )


def _record(
    node: NodeInputs,
    fluctuation: Fluctuation,
    representer: ComposedRepresenter,
    stage_index: int,
    *,
    stage: StageName,
    member: str,
    folds: IntArray,
    strategy: Literal["analytic", "direct"],
    weights: FloatArray,
    floor: OutcomeFloor,
    direct: DirectRepresenter | None,
) -> RieszStageFit:
    """The record of one node: its rows, its representer and its targeted arrays."""
    residual_rows = np.asarray(node.fitted_on, dtype=bool)
    observed = np.asarray(representer.omega_observed(stage_index), dtype=float)
    plugin = np.asarray(representer.omega_plugin(stage_index), dtype=float)
    targeted_observed = fluctuation.targeted.observed
    targeted_plugin = fluctuation.targeted.arms[_REGIMEN_ARM]
    residual = np.where(residual_rows, node.pseudo_outcome - targeted_observed, 0.0)
    w = np.asarray(weights, dtype=float)
    diagnostics = StageDiagnostics(
        score=float(np.mean(w * np.where(residual_rows, observed, 0.0) * residual)),
        tails=tails(observed, residual_rows, w),
        clipping=clipping(
            targeted_observed,
            targeted_plugin,
            node.pseudo_outcome,
            residual_rows,
            floor,
            positive=positive_rows(w),
        ),
        direct=None if direct is None else direct_diagnostics(direct, 1.0, w),
    )
    return RieszStageFit(
        member=member,
        stage=stage.stage,
        paper_index=stage.paper_index,
        group=member,
        column=0,
        moment_rows=np.asarray(node.at_risk, dtype=bool),
        residual_rows=residual_rows,
        residual_source=np.asarray(node.pseudo_outcome, dtype=float),
        alpha=representer.alpha(stage_index),
        alpha_star=representer.alpha_star(stage_index)[:, 0],
        omega_observed=observed,
        omega_plugin=plugin,
        initial_observed=node.initial,
        initial_plugin=node.initial,
        targeted_observed=targeted_observed,
        targeted_plugin=targeted_plugin,
        fluctuation=fluctuation,
        folds=folds,
        representer=strategy,
        level=None,
        direct=direct,
        diagnostics=diagnostics,
        components=representer.components[stage_index],
    )


# ------------------------------------------------------------------ the engine


class RieszLTMLE(LTMLE):
    """The Riesz-representer TMLE of a regimen mean or contrast (plan 3.4).

    It is :class:`~cleverly.longitudinal.LTMLE` with the node fluctuations replaced: the
    mechanism (analytic only), the untargeted cross-fit recursion, the estimates, their
    curves, contrasts, clusters, weights and repeats are the shipped engine's, and each node
    is targeted with its Riesz representer. Cross-fitting is required (R-L1).

    Parameters
    ----------
    regimens : Any
        Static regimens or fixed rules on categorical treatment nodes, as
        :class:`~cleverly.longitudinal.LTMLE` reads them. Both representers refuse learned
        regimens, odds tilts, modified and stochastic policies, and projections with ``msm=``.
    representer : AnalyticRepresenter or DirectRiesz
        Where each node's representer comes from.
    submodel : {"covariate", "weighted"}
        The fluctuation submodel.
    fluctuation : {"logistic", "linear"}
        The fluctuation's link.
    **settings : Any
        The keyword arguments of :class:`~cleverly.longitudinal.LTMLE`.
    """

    #: The two-fold study measured ``LTMLE`` itself, and this class targets another correction
    #: (X310).
    _exempt_fold_floor = True

    def __init__(
        self,
        regimens: Any,
        *,
        representer: Representer | None = None,
        submodel: Literal["covariate", "weighted"] = "covariate",
        fluctuation: Literal["logistic", "linear"] = "logistic",
        **settings: Any,
    ) -> None:
        if check_keep_learners(settings.get("keep_learners", False)):
            refuse_keeping(LATER_RELEASE_REFUSAL.format(cls="riesz_tmle"))
        self.representer: Representer = DirectRiesz() if representer is None else representer
        if not isinstance(self.representer, (AnalyticRepresenter, DirectRiesz)):
            from ._refusals import strategy_pending_refusal

            raise CapabilityError.from_refusal(strategy_pending_refusal(self.representer.kind))
        self.submodel = submodel
        self.fluctuation = fluctuation
        super().__init__(regimens, **settings)

    _fits_tuned_policies = False

    #: The block cache's threshold, set from the budget by the memory check and applied to
    #: every direct node fit this estimator runs (:func:`~cleverly.riesz._moments.cache_limit`).
    _riesz_cache_threshold: int = CACHE_BYTES

    #: What the boundedness test's linear program is checked against when it runs
    #: (:func:`~cleverly.riesz._memory.check_program`), set by the memory check; ``None``
    #: checks nothing.
    _riesz_program_limit: riesz_memory.ProgramLimit | None = None

    #: The memory check's counts, held from the shipped preflight until R-D4 has sized every
    #: node's dictionary; ``None`` outside a direct fit's preflight.
    _deferred_memory: dict[str, Any] | None = None

    @property
    def _direct(self) -> bool:
        return isinstance(self.representer, DirectRiesz)

    def _memory_check(
        self, prepared: LongitudinalData, *, resolved: Any = None, **counts: Any
    ) -> Any:
        """The shipped check, or on a direct fit its counts held for :meth:`_preflight`.

        A direct fit's prediction needs every node's dictionary, which R-D4 sizes after the
        shipped preflight, so an oversized dictionary gets the R-D4 refusal, never a memory
        refusal; :meth:`_riesz_memory_check` runs the check then.

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.
        resolved : tuple of Plan or None
            The resolved plans, which no count here reads.
        **counts : Any
            The keyword arguments of :func:`~cleverly.longitudinal._memory_guard.fit_counts`
            after ``data``.

        Returns
        -------
        Prediction or SelectionPrediction or None
            The shipped check's prediction, or ``None`` while a direct fit's is held.
        """
        if not self._direct or not self._retention_guard:
            return super()._memory_check(prepared, **counts)
        self._deferred_memory = counts
        return None

    def _riesz_memory_check(
        self,
        prepared: LongitudinalData,
        planned: Sequence[tuple[int, int, int]],
        horizon: int,
        digests: int,
    ) -> _memory_guard.Prediction:
        """The guard's check with the direct representer's widest node fit (X141 part 2).

        The node fits run one at a time inside the recursion, beside the kept draws, so the
        phase is the draws plus :func:`~cleverly.riesz._memory.largest_phase` across all nodes
        and folds, with its own :data:`~cleverly.riesz._memory.MARGIN`. The block cache's
        threshold is ``min(budget / 4, 2 GiB)``.

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.
        planned : sequence of tuples
            Columns, training rows and sorted bytes per regimen, node and fold.
        horizon : int
            The last node a regimen's representer is composed to: its node histories, all
            built before its first node fit, are counted exactly.
        digests : int
            Digest bytes across draws, plans and all included nodes of each horizon.

        Returns
        -------
        Prediction
            The prediction the fit was admitted with.

        Raises
        ------
        LongitudinalMemoryError
            When the prediction exceeds the budget.
        """
        from ..utils.memory import available_memory

        self._riesz_program_limit = None
        counts = self._deferred_memory or {}
        self._deferred_memory = None
        explicit = self.max_memory_bytes is not None
        budget = self.max_memory_bytes if explicit else available_memory()
        self._riesz_cache_threshold = cache_threshold(budget)
        base = _memory_guard.predict(_memory_guard.fit_counts(self, prepared, **counts))
        strategy = self.representer
        assert isinstance(strategy, DirectRiesz)
        stage = riesz_memory.StageCounts(
            n=int(prepared.n),
            p=max(p for p, _, _ in planned),
            n_train=max(rows for _, rows, _ in planned),
            members=1,
            inner_folds=int(strategy.inner_folds) if strategy.penalty == "cv" else 0,
            tuning=strategy.tuning,
            # The linear program is checked when it runs (riesz_memory.check_program).
            program=False,
            cache_threshold=self._riesz_cache_threshold,
            # One regimen's node histories at a time: each node's covariate history and cell.
            history=8.0
            * prepared.n
            * sum(len(prepared.history_names(t)) + 1 for t in range(1, horizon + 1)),
            clustered=prepared.cluster is not None,
            digests=digests,
        )
        phase = riesz_memory.largest_phase(stage, planned)
        # The kept draws and the learners' residents are live while a node's representer fits.
        riesz = base.counts.repeats * base.draw + base.learner + phase
        predicted = int(np.ceil(riesz_memory.MARGIN * riesz))
        prediction = base
        if predicted > base.predicted:
            prediction = replace(base, riesz=riesz, predicted=predicted, factor=riesz_memory.FACTOR)
        else:
            prediction = replace(base, riesz=riesz)
        if budget is not None and prediction.predicted > budget:
            raise _memory_guard.refusal(prediction, int(budget), explicit=explicit)
        self._riesz_program_limit = riesz_memory.ProgramLimit(
            budget=None if self.max_memory_bytes is None else int(self.max_memory_bytes),
            phase=riesz,
            error=_memory_guard.LongitudinalMemoryError,
        )
        return prediction

    @property
    def _support_engine(self) -> tuple[str, ...]:
        """The engine of the support key: the shipped ``LTMLE`` row for its exact twin.

        The analytic representer under the weighted submodel computes ``LTMLE``'s arrays
        (T-PAR-L), so it takes the shipped key and row. Every other configuration keys the
        ``riesz_tmle`` engine, which no registered row covers yet, so it reads experimental.
        """
        if not self._direct and self.submodel == "weighted" and self.fluctuation == "logistic":
            return ("tmle",)
        return ("riesz_tmle",)

    def support_options(self, data: LongitudinalData) -> dict[str, Any]:
        """The arguments of :func:`cleverly._support.riesz_options` for this fit's key.

        A direct fit records the dictionary declaration and tuning. A scheduled user
        sieve keys as ``"declared_sieve"`` even though its fitted kind is ``"fixed"``.
        Each node uses its own history before fitting learners. When nodes differ,
        the key takes the first declaration in :data:`cleverly._support.RIESZ_OPTION_VALUES`
        order among the nodes.
        Only the default keys as ``"sieve"``. See
        :meth:`~cleverly.riesz.DirectRiesz.support_dictionary`.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.

        Returns
        -------
        dict of str to Any
            ``representer``, ``submodel`` and, for a direct fit, ``dictionary`` and ``tuning``.
        """
        options: dict[str, Any] = {"representer": self.representer.kind, "submodel": self.submodel}
        strategy = self.representer
        if not isinstance(strategy, DirectRiesz):
            return options
        from .._support import RIESZ_OPTION_VALUES
        from .dictionary import dictionary_kind

        kinds: set[str] = set()
        for time in range(1, data.n_times + 1):
            names = tuple(data.history_names(time))
            observed = np.asarray(data.covariate_history(time), dtype=float)
            continuous = history_kinds(
                observed, positive_rows(data.weights, np.ones(len(observed), dtype=bool))
            )
            kinds.add(
                strategy.support_dictionary(dictionary_kind(strategy.dictionary, names, continuous))
            )
        options["dictionary"] = (
            kinds.pop()
            if len(kinds) == 1
            else next(kind for kind in RIESZ_OPTION_VALUES["dictionary"] if kind in kinds)
        )
        options["tuning"] = strategy.support_tuning
        return options

    def _fit_mechanism(
        self,
        data: LongitudinalData,
        plans: tuple[Plan, ...],
        *,
        treatment_learner: Learner,
        censoring_learner: Learner,
        competing_learner: Learner | None = None,
        folds: Folds,
        supplied: SuppliedFactors | None = None,
    ) -> Mechanism:
        """The shipped mechanism for the analytic route; none for the direct route.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.
        treatment_learner : Learner
            The treatment mechanism learner.
        censoring_learner : Learner
            The censoring mechanism learner.
        competing_learner : Learner or None
            The learner of an eliminated competing event.
        folds : Folds
            The realized outer split.
        supplied : SuppliedFactors or None
            Factors a joint learner supplies. ``joint_learner=`` is refused on this subclass of
            ``LTMLE``, so it is always ``None`` here.

        Returns
        -------
        Mechanism
            The fitted mechanism, or on a direct fit one that holds ``nan`` at every factor:
            a direct fit divides by no mechanism.
        """
        if self._direct:
            return _unavailable_mechanism(data, plans)
        return super()._fit_mechanism(
            data,
            plans,
            treatment_learner=treatment_learner,
            censoring_learner=censoring_learner,
            competing_learner=competing_learner,
            folds=folds,
            supplied=supplied,
        )

    def _warn_on_truncation(  # type: ignore[override]
        self, draws: Sequence[Any]
    ) -> None:
        """The shipped truncation warning on the analytic route; none on the direct route.

        A direct fit divides by no cumulative mechanism, so no bound truncates it.

        Parameters
        ----------
        draws : sequence of mapping of str to RegimenFit
            Each draw's fits.
        """
        if not self._direct:
            LTMLE._warn_on_truncation(draws)

    def _preflight(self, data: Any, **declaration: Any) -> Any:
        """The shipped preflight, the Riesz catalog's design refusals, and no in-sample remedy.

        ``LTMLE`` offers an in-sample fit beside the remedy of a refusal about one outer
        training fold (a regimen no unit follows, a level a training set lacks); a Riesz fit
        refuses one (R-L1), so the sentence names the cross-fitting the fit requires instead.
        The fit and ``planned_fits`` check the same designs and regimen declarations before
        any learner runs. The inherited checks take precedence, including the refusal of
        a tilt with an estimated treatment mechanism.

        Parameters
        ----------
        data : Any
            The panel.
        **declaration : Any
            The shipped preflight's keywords.

        Returns
        -------
        _Preflight
            The shipped preflight.

        Raises
        ------
        LongitudinalError
            Every refusal of the shipped preflight, reworded where it offered an in-sample fit.
        CapabilityError
            R-X4 on a survival, competing-risk or repeated outcome, R-L1 on an in-sample
            split, R-D4 on an oversized dictionary, R-G4 on a working model, R-G7 on a
            learned regimen, R-X1 on a tilt with declared probabilities, R-G6 on a modified
            policy and R-G3 on a stochastic policy at any visit.
        """
        from ..exceptions import LongitudinalError
        from ..longitudinal.sequential import _CROSS_FIT_NODE_REMEDY
        from ._refusals import R_X4

        in_sample = (
            "Fit in sample"
            + _CROSS_FIT_NODE_REMEDY.split("Fit in sample", 1)[1].split("{alternative}", 1)[0]
        )
        # A refusal after an earlier call's deferral can leave its counts behind; this call
        # holds only its own.
        self._deferred_memory = None
        try:
            state = super()._preflight(data, **declaration)
        except LongitudinalError as error:
            refusal = error.refusal
            if in_sample not in refusal.condition:
                raise
            condition = refusal.condition.replace(
                in_sample, "A riesz_tmle fit is cross-fitted (R-L1), so "
            )
            raise LongitudinalError.from_refusal(replace(refusal, condition=condition)) from error
        prepared = state.prepared
        if prepared.is_survival or prepared.is_competing or prepared.is_repeated:
            raise CapabilityError.from_refusal(R_X4)
        if any(folds.is_single for folds, _ in state.draws):
            raise CapabilityError.from_refusal(R_L1)
        strategy = self.representer
        self._riesz_program_limit = None
        if isinstance(strategy, DirectRiesz) and state.plans and state.horizons:
            # R-D4 before any learner, on fits and plans alike: every regimen's dictionaries
            # at every node of every draw. A node's history and at-risk rows do not depend on
            # the horizon, so the last horizon covers every node.
            horizons = tuple(int(h) for h in state.horizons)
            horizon = max(horizons)
            planned: list[tuple[int, int, int]] = []
            digests = 0
            for folds, _ in state.draws:
                for plan in state.plans:
                    for time, (_, dictionaries) in plan_regimen_dictionaries(
                        prepared, plan, folds, strategy, horizon=horizon, metadata_only=True
                    ).items():
                        digests += riesz_memory.digest_bytes(
                            dictionaries, time=time, horizons=horizons
                        )
                        planned.extend(
                            riesz_memory.fold_size(d, strategy.tuning) for d in dictionaries
                        )
            if self._deferred_memory is not None:
                state = state._replace(
                    memory=self._riesz_memory_check(prepared, planned, horizon, digests)
                )
        if self._deferred_memory is not None:
            # No dictionary to size: the shipped check alone.
            counts, self._deferred_memory = self._deferred_memory, None
            state = state._replace(memory=super()._memory_check(prepared, **counts))
        if self.msm is not None:
            raise CapabilityError.from_refusal(R_G4)
        _check_regimens(state.regimens)
        return state

    def _plan_draw(
        self,
        state: Any,
        plans: tuple[Any, ...],
        unresolved: tuple[Any, ...],
        folds: Folds,
        learners: dict[str, Any],
        counter: Any,
        builder: Any,
        **options: Any,
    ) -> None:
        """The shipped draw's fits, and a direct fit's minimum-distance solves.

        A direct fit learns each node's representer on every outer training fold for each
        regimen and horizon. Count optimizer attempts as in the point engine.

        Parameters
        ----------
        state : _Preflight
            The resolved preflight.
        plans : tuple
            The resolved regimens.
        unresolved : tuple
            The tuned regimens the preview cannot resolve.
        folds : Folds
            The draw's folds.
        learners : dict of str to Any
            The draw's learners.
        counter : FitCounter
            The draw's counter.
        builder : PlanBuilder
            The record being built.
        **options : Any
            The shipped draw's keywords.
        """
        super()._plan_draw(state, plans, unresolved, folds, learners, counter, builder, **options)
        strategy = self.representer
        if not isinstance(strategy, DirectRiesz) or options.get("replicates", 0):
            return
        nodes = sum(int(horizon) for horizon in state.horizons) * (len(plans) + len(unresolved))
        item = _plan_solves(strategy, nodes * folds.n_folds, "regimen node")
        builder.add(
            item.role,
            f"{item.what}, per repeat",
            item.learner,
            item.count,
            upper=item.upper,
            min_fits=item.min_fits,
        )

    def _plan_fits_mechanism(self, prepared: LongitudinalData, plans: Sequence[Plan]) -> bool:
        """Whether the fit fits a mechanism: the analytic route does, the direct route does not."""
        return not self._direct

    def _recursion(
        self,
        data: LongitudinalData,
        plans: Sequence[Plan],
        mechanism: Mechanism,
        **settings: Any,
    ) -> tuple[dict[str, RegimenFit], tuple[MSMRegimenFit, ...]]:
        """Each regimen's Riesz fit at every reported horizon, filed as ``LTMLE`` files them.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : sequence of Plan
            The resolved regimens.
        mechanism : Mechanism
            The draw's mechanism.
        **settings : Any
            The shipped recursion's settings; the learners, folds, scaler and bounds are read.

        Returns
        -------
        tuple of dict and tuple
            The fits by key, and no working-model fit.
        """
        folds: Folds = settings["folds"]
        if folds.is_single:
            raise CapabilityError.from_refusal(R_L1)
        fits: dict[str, RegimenFit] = {}
        for plan in plans:
            for horizon in settings["horizons"]:
                fit = fit_regimen_riesz(
                    data,
                    plan,
                    mechanism,
                    outcome_learner=settings["outcome_learner"],
                    pseudo_learner=settings["pseudo_learner"],
                    folds=folds,
                    scaler=settings["scaler"],
                    g_bounds=settings["g_bounds"],
                    horizon=int(horizon),
                    strategy=self.representer,
                    form=self.submodel,
                    kind=self.fluctuation,
                    alpha=self.alpha,
                    max_iter=self.max_iter,
                    tol=self.tol,
                    n_jobs=self.n_jobs,
                    seed=self.random_state,
                )
                key = _fit_key(plan.label, None, int(horizon), data.reports_curve)
                fits[key] = _with_node_ratio(fit, node_ratios(data, plan, mechanism), mechanism)
        return fits, ()

    def _fit_preflighted(self, state: Any) -> LongitudinalResult:
        """The shipped fit, named ``riesz_tmle``, with the interval withheld where unsolved.

        A direct node whose learned weights meet the extreme-tails flag warns once for the fit
        (:func:`~cleverly.riesz.diagnostics.warn_extreme_tails`).

        A node whose score equation was left unsolved, or a direct solve that stopped at its
        sweep limit, withholds the interval (``riesz_score_unsolved``). A direct dictionary
        of kind ``fixed`` also withholds it because approximation is unverified
        (``riesz_fixed_dictionary_plugin``, plan 2.7).
        """
        with (
            cache_limit(self._riesz_cache_threshold),
            riesz_memory.program_limit(self._riesz_program_limit),
        ):
            result = super()._fit_preflighted(state)
        regimen_fits = [
            fit
            for repeat in result._repeats
            for fit in repeat.fits.values()
            if isinstance(fit, RieszRegimenFit)
        ]
        warn_extreme_tails(
            [
                [
                    stage
                    for fit in repeat.fits.values()
                    if isinstance(fit, RieszRegimenFit)
                    for stage in fit.stages
                ]
                for repeat in result._repeats
            ],
            stacklevel=3,
        )
        applied: list[str] = []
        if not all(fit.solved for fit in regimen_fits):
            applied.append(UNSOLVED)
        if any(
            stage.direct is not None and stage.direct.kind == "fixed"
            for fit in regimen_fits
            for stage in fit.stages
        ):
            applied.append(FIXED_DICTIONARY)
        estimates = result.estimates
        if applied:
            statuses = {
                name: precedent_status((estimate.inference, *applied))
                for name, estimate in estimates.items()
            }
            estimates = stamp_inference(estimates, statuses, None, None)
        return replace(result, estimates=estimates, fitted_method="riesz_tmle")
