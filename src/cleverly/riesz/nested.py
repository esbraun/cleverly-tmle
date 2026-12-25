"""The generic recursion of a nested functional: regressions outward, targeting innermost first.

A :class:`~cleverly.riesz.contracts.NestedFunctional` of ``J`` stages is fitted as Algorithm 1
of Balkus, Testa and Hejazi (2026) runs it, in storage order. The regression phase
(:func:`regression_phase`) fits stored stage 0 to the outcome on its residual rows ``R_0``,
evaluates it at the observed state and at the state of every term of its stage map, and passes
the untargeted plug-in ``sum_s c_s Q_0(x_s)`` outward as the residual source of stage 1, and so
on to the outermost stage. The targeting (:func:`target_member`) then runs innermost first:
stage ``j`` is fluctuated on ``R_j`` with the observed covariate ``omega_observed[j]``, its
plug-in is moved with ``omega_plugin[j]`` at each term's state, and the targeted plug-in
``P*_j`` is the outcome of stage ``j + 1``, whose initial regression is the offset. The
estimate is the weighted mean of ``P*_{J-1}`` and the curve is recomputed from the stored
stages (:func:`~cleverly.riesz.result.stack_curve`).

Each member of a stack is its own recursion, with its own regressions and one fluctuation per
stage. The representer of every member comes as a
:class:`~cleverly.riesz.representers.ComposedRepresenter`, whose components were built before
the targeting; the products the targeting reads are formed there.

The stage maps of a recursion are averages: on every moment row their weights are nonnegative
and sum to one. That keeps each pseudo-outcome on the outcome's ``[0, 1]`` scale, which the
logistic fluctuation needs, and makes the estimate a level of the outcome.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .._refusal import Refusal, RefusalReason
from .._typing import FloatArray, IntArray
from ..estimators._nuisance import cross_fit_predictions
from ..exceptions import CapabilityError, DataError
from ..fluctuation.iterative import InitialFit
from ..fluctuation.submodel import Submodel
from ..learners.crossfit import Folds
from ..utils.bounds import OutcomeScaler, resolve_outcome_floor
from .contracts import FunctionalStack, FunctionalStage, NestedFunctional, StageRows
from .representers import ComposedRepresenter
from .result import RieszStageFit, stack_curve
from .targeting import StageName, check_direction, route_failure, solve_stage

__all__ = [
    "AVERAGE_MAP_REFUSAL",
    "NestedFit",
    "StageRegression",
    "fit_nested",
    "regression_phase",
    "target_member",
]

#: The refusal of a stage map whose weights are not an average on some moment row.
AVERAGE_MAP_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the nested recursion keeps every pseudo-outcome on the outcome's [0, 1] scale, which holds "
    "when each stage map's weights are nonnegative and sum to one on every moment row; a "
    "general linear map needs the outcome's scale carried through every stage, which is not "
    "built.",
    alternative=(
        "Declare each average as its own member and contrast the members, or rescale the "
        "weights to an average."
    ),
    roadmap="R2",
)


@dataclass(frozen=True)
class StageRegression:
    """One stage's initial regression, on the fluctuation's ``[0, 1]`` scale.

    Parameters
    ----------
    observed : ndarray of shape (n,)
        The regression at each row's observed state, out of fold.
    terms : ndarray of shape (n, S)
        The regression at the state of each term of the stage map.
    weights : ndarray of shape (n, S)
        Each term's known weight ``c_s(O)``.
    """

    observed: FloatArray
    terms: FloatArray
    weights: FloatArray

    @property
    def plugin(self) -> FloatArray:
        """The untargeted stage map ``sum_s c_s Q(x_s)``."""
        return np.sum(self.weights * self.terms, axis=1)


def _design(frame: Any, columns: tuple[str, ...]) -> FloatArray:
    return np.asarray(frame[list(columns)], dtype=float)


def _term_weights(stage: FunctionalStage, frame: Any) -> FloatArray:
    n = len(frame)
    columns = [
        np.asarray(term.weight(frame), dtype=float)
        if callable(term.weight)
        else np.full(n, float(term.weight))
        for term in stage.plugin_map
    ]
    return np.column_stack(columns)


def _check_average(stage: FunctionalStage, weights: FloatArray, rows: StageRows) -> None:
    c = weights[rows.moment]
    if np.any(c < 0.0) or not np.allclose(c.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise CapabilityError.from_refusal(AVERAGE_MAP_REFUSAL)


def regression_phase(
    member: NestedFunctional,
    frame: Any,
    outcome: FloatArray,
    weights: FloatArray,
    folds: Folds,
    *,
    learner: Any,
    rows: Sequence[StageRows],
    groups: IntArray | None = None,
    n_jobs: int = 1,
) -> tuple[StageRegression, ...]:
    """Fit every stage's regression from the outcome outward, without targeting.

    Stage ``j`` is fitted on its residual rows ``R_j`` to its residual source: the scaled
    outcome at stage 0, the untargeted plug-in of stage ``j - 1`` after it. A stage regresses
    with its own learner when it declares one, else with ``learner``. Stage 0 of a binary
    outcome is a classification; every other stage regresses a pseudo-outcome in ``[0, 1]``.

    Parameters
    ----------
    member : NestedFunctional
        The functional, innermost first.
    frame : dataframe
        The observed data.
    outcome : ndarray of shape (n,)
        The outcome on the ``[0, 1]`` scale; read on ``R_0`` only.
    weights : ndarray of shape (n,)
        The mean-one observation weights.
    folds : Folds
        The outer folds, shared with the representer.
    learner : estimator
        The regression learner of a stage that declares none.
    rows : sequence of StageRows
        Each stage's row sets on ``frame``.
    groups : ndarray of int or None
        Cluster codes, kept whole by any inner cross-validation.
    n_jobs : int
        Parallel workers across the folds.

    Returns
    -------
    tuple of StageRegression
        Innermost first.

    Raises
    ------
    CapabilityError
        When a stage map's weights are not an average on a moment row.
    """
    z = np.asarray(outcome, dtype=float)
    out = []
    for index, stage in enumerate(member.stages):
        residual = rows[index].residual
        c = _term_weights(stage, frame)
        _check_average(stage, c, rows[index])
        target = np.where(residual, z, 0.0)
        binary = index == 0 and bool(np.all(np.isin(target[residual], (0.0, 1.0))))
        designs = {"observed": _design(frame, stage.regressors)}
        for term, evaluation in enumerate(stage.plugin_map):
            designs[f"term {term}"] = _design(evaluation.state(frame), stage.regressors)
        predictions, _ = cross_fit_predictions(
            stage.learner if stage.learner is not None else learner,
            designs["observed"],
            target,
            weights,
            folds,
            task="classification" if binary else "regression",
            predict_designs=designs,
            fit_mask=residual,
            groups=groups,
            clip=(0.0, 1.0),
            n_jobs=n_jobs,
        )
        terms = np.column_stack(
            [predictions[f"term {term}"] for term in range(len(stage.plugin_map))]
        )
        regression = StageRegression(np.asarray(predictions["observed"], dtype=float), terms, c)
        out.append(regression)
        z = regression.plugin
    return tuple(out)


def target_member(
    member: NestedFunctional,
    regressions: Sequence[StageRegression],
    representer: ComposedRepresenter,
    rows: Sequence[StageRows],
    outcome: FloatArray,
    weights: FloatArray,
    folds: IntArray,
    *,
    strategy: Literal["analytic", "direct", "provided"],
    form: Literal["covariate", "weighted"] = "covariate",
    kind: Literal["logistic", "linear"] = "logistic",
    alpha: float | str = "auto",
    max_iter: int = 20,
    tol: float = 1e-10,
) -> tuple[RieszStageFit, ...]:
    """Target one member's stages innermost first and record each one.

    Stage ``j`` solves ``sum_{R_j} w omega_observed[j] (Z*_j - Q*_j) = 0`` with the guard and
    the routing of :mod:`cleverly.riesz.targeting`; its plug-in moves with
    ``omega_plugin[j]`` at each term's state, and the targeted map ``P*_j`` becomes the
    residual source ``Z*_{j+1}`` of the next stage.

    Parameters
    ----------
    member : NestedFunctional
        The functional.
    regressions : sequence of StageRegression
        Its initial regressions, from :func:`regression_phase`.
    representer : ComposedRepresenter
        Its representer, one stage per stored stage, one intervention column per term.
    rows : sequence of StageRows
        Each stage's row sets.
    outcome : ndarray of shape (n,)
        The outcome on the ``[0, 1]`` scale.
    weights : ndarray of shape (n,)
        The mean-one weights.
    folds : ndarray of int
        The validation fold of each row, recorded.
    strategy : {"analytic", "direct", "provided"}
        Where the representer came from, recorded.
    form : {"covariate", "weighted"}
        The fluctuation submodel.
    kind : {"logistic", "linear"}
        The fluctuation's link.
    alpha : float or "auto"
        The ``submodel_alpha`` of the fit.  ``"auto"`` resolves one interval per stage.  Its
        groups are the residual rows with a positive and with a negative representer.
    max_iter : int
        The most Newton steps per stage.
    tol : float
        The tolerance on the relative score.

    Returns
    -------
    tuple of RieszStageFit
        The member's records, innermost first.

    Raises
    ------
    DataError
        When the representer's stages or terms do not match the functional's.
    CleverlyError
        When a stage's direction is degenerate (the guard and the routing).
    """
    count = len(member.stages)
    if representer.n_stages != count:
        raise DataError(
            f"functional {member.name!r} has {count} stage(s) and its representer "
            f"{representer.n_stages}"
        )
    label = str(member.parameter_key)
    w = np.asarray(weights, dtype=float)
    z = np.asarray(outcome, dtype=float)
    records = []
    for index, (stage, regression) in enumerate(zip(member.stages, regressions, strict=True)):
        terms = regression.terms.shape[1]
        if representer.components[index][0].intervention.shape[1] != terms:
            raise DataError(
                f"stage {stage.name!r} has {terms} term(s) and its representer "
                f"{representer.components[index][0].intervention.shape[1]}"
            )
        residual = rows[index].residual
        source = np.where(residual, z, 0.0)
        observed = representer.omega_observed(index)
        plugin = representer.omega_plugin(index)
        levels = tuple(float(term) for term in range(terms))
        submodel = Submodel(
            observed.reshape(-1, 1),
            {level: plugin[:, [term]] for term, level in enumerate(levels)},
            (stage.name,),
            "mean",
            {levels[0]: 0},
        )
        initial = InitialFit(
            regression.observed,
            {level: regression.terms[:, term] for term, level in enumerate(levels)},
        )
        name = StageName(index, count)
        floor = resolve_outcome_floor(
            alpha,
            source[residual],
            np.asarray(regression.observed, dtype=float)[residual],
            w[residual],
            groups=[observed[residual] > 0.0, observed[residual] < 0.0],
        )
        check_direction(
            submodel.observed,
            source,
            w,
            residual,
            members=[label],
            stage=name,
            kind=kind,
            floor=floor,
        )
        fluctuation = solve_stage(
            source,
            initial,
            submodel,
            w,
            residual,
            form=form,
            kind=kind,
            floor=floor,
            max_iter=max_iter,
            tol=tol,
        )
        route_failure(fluctuation, members=[label], stage=name, tol=tol)
        targeted = np.column_stack([fluctuation.targeted.arms[level] for level in levels])
        star = representer.alpha_star(index)
        records.append(
            RieszStageFit(
                member=label,
                stage=index,
                paper_index=count - index,
                group=f"{label}: {stage.name}",
                column=0,
                moment_rows=rows[index].moment,
                residual_rows=residual,
                residual_source=source,
                alpha=representer.alpha(index),
                alpha_star=star[:, 0] if terms == 1 else star,
                omega_observed=observed,
                omega_plugin=plugin,
                initial_observed=regression.observed,
                initial_plugin=regression.plugin,
                targeted_observed=np.asarray(fluctuation.targeted.observed, dtype=float),
                targeted_plugin=np.sum(regression.weights * targeted, axis=1),
                fluctuation=fluctuation,
                folds=np.asarray(folds, dtype=int),
                representer=strategy,
                components=representer.components[index],
            )
        )
        z = records[-1].targeted_plugin
    return tuple(records)


@dataclass(frozen=True)
class NestedFit:
    """The targeted fit of every member of a stack.

    Parameters
    ----------
    stages : dict of str to tuple of RieszStageFit
        Each member's records, innermost first, keyed by its parameter key.
    estimates : dict of str to float
        Each member's estimate on the outcome's scale.
    curves : dict of str to ndarray
        Each member's influence curve on the outcome's scale, recomputed from its records.
    scaler : OutcomeScaler
        The map of the outcome onto ``[0, 1]``.
    weights : ndarray of float
        The mean-one weights.
    """

    stages: dict[str, tuple[RieszStageFit, ...]]
    estimates: dict[str, float]
    curves: dict[str, FloatArray]
    scaler: OutcomeScaler
    weights: FloatArray

    @property
    def solved(self) -> bool:
        """Whether every stage's score equation was solved."""
        return all(
            record.fluctuation.converged for records in self.stages.values() for record in records
        )

    def std_error(self, member: str) -> float:
        """The member's standard error from its curve, ``sd(D) / sqrt(n)``.

        Parameters
        ----------
        member : str
            The member's parameter key.

        Returns
        -------
        float
            The standard error on the outcome's scale.
        """
        curve = self.curves[member]
        return float(np.sqrt(np.mean((curve - curve.mean()) ** 2) / curve.size))


def fit_nested(
    stack: FunctionalStack,
    frame: Any,
    representers: Mapping[str, ComposedRepresenter],
    *,
    learner: Any,
    folds: Folds,
    strategy: Literal["analytic", "direct", "provided"],
    weights: FloatArray | None = None,
    groups: IntArray | None = None,
    q_bounds: tuple[float, float] | None = None,
    form: Literal["covariate", "weighted"] = "covariate",
    kind: Literal["logistic", "linear"] = "logistic",
    alpha: float | str = "auto",
    max_iter: int = 20,
    tol: float = 1e-10,
    n_jobs: int = 1,
) -> NestedFit:
    """Fit every member of ``stack``: validate, regress outward, target innermost first.

    Parameters
    ----------
    stack : FunctionalStack
        The members, each its own recursion on one frame.
    frame : dataframe
        The observed data.
    representers : mapping of str to ComposedRepresenter
        Each member's representer, keyed by its parameter key.
    learner : estimator
        The regression learner of a stage that declares none.
    folds : Folds
        The outer folds of the regressions, the same the representers were fitted on.
    strategy : {"analytic", "direct", "provided"}
        Where the representers came from, recorded on each stage.
    weights : ndarray of float or None
        Observation weights, normalized here to mean one; ``None`` weighs every row 1.
    groups : ndarray of int or None
        Cluster codes for the learners' inner cross-validation.
    q_bounds : tuple of float or None
        The outcome's known support; ``None`` takes its observed range.
    form : {"covariate", "weighted"}
        The fluctuation submodel.
    kind : {"logistic", "linear"}
        The fluctuation's link.
    alpha : float or "auto"
        The ``submodel_alpha`` of the fit.  ``"auto"`` resolves one interval per stage.  Its
        groups are the residual rows with a positive and with a negative representer.
    max_iter : int
        The most Newton steps per stage.
    tol : float
        The tolerance on the relative score.
    n_jobs : int
        Parallel workers across the folds.

    Returns
    -------
    NestedFit
        The records, estimates and curves of every member.

    Raises
    ------
    DataError
        When a declaration does not hold on ``frame`` or a representer is missing.
    CapabilityError
        When a stage map is not an average.
    """
    n = len(frame)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    w = w / float(np.mean(w))
    outcome_name = stack.members[0].stages[0].outcome
    if any(member.stages[0].outcome != outcome_name for member in stack.members):
        raise DataError("the members of a nested stack regress one outcome column")
    raw = np.asarray(frame[outcome_name], dtype=float)
    rows = {str(member.parameter_key): member.validate(frame) for member in stack.members}
    residual = np.zeros(n, dtype=bool)
    for member_rows in rows.values():
        residual |= member_rows[0].residual
    if not np.all(np.isfinite(raw[residual])):
        raise DataError(f"the outcome {outcome_name!r} is not finite on a residual row")
    scaler = OutcomeScaler.from_outcome(raw[residual], q_bounds)
    scaled = np.where(residual, scaler.scale(np.where(residual, raw, scaler.lower)), 0.0)
    fold_ids = (
        np.zeros(n, dtype=int) if folds.is_single else np.asarray(folds.assignment, dtype=int)
    )
    stages: dict[str, tuple[RieszStageFit, ...]] = {}
    estimates: dict[str, float] = {}
    curves: dict[str, FloatArray] = {}
    for member in stack.members:
        key = str(member.parameter_key)
        if key not in representers:
            raise DataError(f"no representer was given for member {key!r}")
        regressions = regression_phase(
            member,
            frame,
            scaled,
            w,
            folds,
            learner=learner,
            rows=rows[key],
            groups=groups,
            n_jobs=n_jobs,
        )
        records = target_member(
            member,
            regressions,
            representers[key],
            rows[key],
            scaled,
            w,
            fold_ids,
            strategy=strategy,
            form=form,
            kind=kind,
            alpha=alpha,
            max_iter=max_iter,
            tol=tol,
        )
        psi = float(np.average(records[-1].targeted_plugin, weights=w))
        stages[key] = records
        estimates[key] = scaler.unscale_level(psi)
        curves[key] = scaler.unscale_influence(stack_curve(records, w, psi))
    return NestedFit(stages, estimates, curves, scaler, w)
