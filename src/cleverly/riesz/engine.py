"""The point-treatment Riesz engine: the shipped regression phase, Riesz targeting and curve.

:class:`RieszTMLE` fits a point arm mean, an ATE, a risk or odds ratio, or a modified treatment
policy effect. Each is one stage (``J = 1``), and the members of its stack share the stage's
regression, so they form one stage group fluctuated jointly, one column per member.

The regression phase and the analytic representer are the shipped point engine's: the outcome
regression and the mechanisms come from the same learners, folds and seeds as
:class:`~cleverly.TMLE`, and the representer of member ``a`` is the shipped clever covariate,
``alpha = 1(A = a) / g(a | W)`` at the observed state and ``alpha_star = 1 / g(a | W)`` at the
intervention state, or the policy's density ratio at both states. The engine replaces the
fluctuation by :mod:`cleverly.riesz.targeting` (the guard, one pooled coefficient per member,
the failure routing) and records each member's arrays as a
:class:`~cleverly.riesz.result.RieszStageFit`. The estimates and their influence curves are read
from the targeted arrays by the shipped builders, ``w * (alpha * (Y - Q*) + P* - psi*)``, and
contrasts take the shipped delta method.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Literal

import numpy as np

from .._inference_status import precedent_status
from .._typing import BoolArray, FloatArray, IntArray
from ..data.causal_data import CausalData
from ..estimators._nuisance import NuisanceEstimates
from ..estimators.base import TMLEResult
from ..estimators.tmle import TMLE
from ..exceptions import CapabilityError
from ..fluctuation._score import StopContext
from ..fluctuation.iterative import Fluctuation, InitialFit
from ..fluctuation.submodel import Submodel
from ..inference.influence import ParameterEstimate, stamp_inference
from ..utils.bounds import g_bounds_for
from ._refusals import strategy_pending_refusal
from .representers import AnalyticRepresenter, Representer
from .result import RieszResult, RieszStageFit
from .targeting import StageName, check_direction, route_failure, solve_stage

__all__ = ["RieszTMLE", "stage_records"]

#: The inference status of a fit whose stage score equation was left unsolved.
UNSOLVED: Literal["riesz_score_unsolved"] = "riesz_score_unsolved"


def _fold_ids(nuisance: NuisanceEstimates, n: int) -> IntArray:
    """The validation fold of each row; one fold of every row for an in-sample fit."""
    if nuisance.folds.is_single:
        return np.zeros(n, dtype=int)
    return np.asarray(nuisance.folds.assignment, dtype=int).copy()


def stage_records(
    submodel: Submodel,
    initial: InitialFit,
    fluctuation: Fluctuation,
    *,
    members: Sequence[str],
    residual_source: FloatArray,
    residual_rows: BoolArray,
    folds: IntArray,
    representer: Literal["analytic", "direct", "provided"],
) -> tuple[RieszStageFit, ...]:
    """One record per member of a one-stage group: its columns and its targeted arrays.

    Member ``m`` owns column ``c = arm_columns[level]`` of the group. Its ``alpha`` is that
    column at the observed state, its ``alpha_star`` the same column at its own intervention
    state, and its ``omega_plugin`` every column at that state, which moves its plug-in
    jointly with the other members' coefficients.

    Parameters
    ----------
    submodel : Submodel
        The group's representer at the observed state and at each member's intervention state.
    initial : InitialFit
        The stage regression before the fluctuation.
    fluctuation : Fluctuation
        The group's solve.
    members : sequence of str
        The label of each column's member.
    residual_source : ndarray of float
        The stage's pseudo-outcome on the ``[0, 1]`` scale.
    residual_rows : ndarray of bool
        The residual rows ``R_j``.
    folds : ndarray of int
        The validation fold of each row.
    representer : {"analytic", "direct", "provided"}
        The strategy.

    Returns
    -------
    tuple of RieszStageFit
        In column order.
    """
    level_of = {column: level for level, column in submodel.arm_columns.items()}
    moment_rows = np.ones(submodel.n, dtype=bool)
    records = []
    for column, member in enumerate(members):
        level = level_of[column]
        plugin = np.asarray(submodel.arms[level], dtype=float)
        observed = np.asarray(submodel.observed[:, column], dtype=float)
        records.append(
            RieszStageFit(
                member=member,
                stage=0,
                paper_index=1,
                group=str(submodel.group),
                column=column,
                moment_rows=moment_rows,
                residual_rows=residual_rows,
                residual_source=residual_source,
                alpha=observed.copy(),
                alpha_star=plugin[:, column].copy(),
                omega_observed=observed.copy(),
                omega_plugin=plugin.copy(),
                initial_observed=initial.observed,
                initial_plugin=initial.arms[level],
                targeted_observed=fluctuation.targeted.observed,
                targeted_plugin=fluctuation.targeted.arms[level],
                fluctuation=fluctuation,
                folds=folds,
                representer=representer,
            )
        )
    return tuple(records)


class RieszTMLE(TMLE):
    """The Riesz-representer TMLE of a one-stage point-treatment functional.

    Constructed by :class:`cleverly.RieszTMLEMethod` through ``effect.estimate``. The keyword
    arguments other than ``representer`` and ``submodel`` are the shipped point engine's.

    Parameters
    ----------
    representer : AnalyticRepresenter
        The representer strategy. Only the analytic representer has a point engine.
    submodel : {"covariate", "weighted"}
        The clever-covariate regression of Algorithm 1, or its weighted form.
    **kwargs : Any
        The shipped engine's keyword arguments: learners, folds, the fluctuation's link,
        clip, iteration cap and tolerance, the inference settings and the runtime.

    Raises
    ------
    ValueError
        For another representer or submodel. The method object refuses both first.
    """

    _assessment_method = "riesz_tmle"
    simulated_confounding_replay = False

    def __init__(
        self,
        *,
        representer: Representer,
        submodel: Literal["covariate", "weighted"] = "covariate",
        **kwargs: Any,
    ) -> None:
        if not isinstance(representer, AnalyticRepresenter):
            raise CapabilityError.from_refusal(strategy_pending_refusal(representer.kind))
        if submodel not in ("covariate", "weighted"):
            raise ValueError(f"submodel must be 'covariate' or 'weighted'; got {submodel!r}")
        self.representer = representer
        self.submodel = submodel
        # The weighted form is the shipped engine's target_weights=True, so the support key
        # and the recorded targeting spec name the fluctuation the engine runs.
        super().__init__(target_weights=submodel == "weighted", **kwargs)

    # ------------------------------------------------------------------ targeting

    def _members(
        self, data: CausalData, nuisance: NuisanceEstimates, submodel: Submodel
    ) -> list[str]:
        """The label of each column's member: its arm, or its policy."""
        level_of = {column: level for level, column in submodel.arm_columns.items()}
        labels: dict[float, str] = {}
        if nuisance.policies is not None:
            labels = {float(code): str(name) for code, name in nuisance.policies.labels.items()}
        members = []
        for column in range(submodel.dim):
            level = level_of.get(column)
            if level is None:
                members.append(submodel.names[column])
            elif labels:
                members.append(labels.get(level, submodel.names[column]))
            else:
                members.append(str(data.arm_label(level)))
        return members

    def _solve(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        submodel: Submodel,
        stop: StopContext | None = None,
    ) -> tuple[Submodel, Fluctuation]:
        """One pooled fluctuation of the stage group, guarded before and routed after."""
        del stop  # the Riesz method declares no stopping rule
        if self.targeting_scheme != "pooled" or self.cv_evaluation:  # pragma: no cover
            raise RuntimeError("the Riesz method refuses fold targeting before any learner")
        scaled = nuisance.scaler.scale(data.outcome)
        members = self._members(data, nuisance, submodel)
        stage = StageName(0, 1)
        check_direction(
            submodel.observed,
            scaled,
            data.weights,
            data.observed,
            members=members,
            stage=stage,
            kind=self.fluctuation,
            alpha=self.alpha,
        )
        fluctuation = solve_stage(
            scaled,
            nuisance.outcome,
            submodel,
            data.weights,
            data.observed,
            form=self.submodel,
            kind=self.fluctuation,
            alpha=self.alpha,
            max_iter=self.max_iter,
            tol=self.tol,
        )
        route_failure(fluctuation, members=members, stage=stage, tol=self.tol)
        return submodel, fluctuation

    def _retarget_detailed(
        self, data: CausalData, nuisance: NuisanceEstimates, **kwargs: Any
    ) -> tuple[dict[str, ParameterEstimate], dict[str, Fluctuation], Any]:
        """The shipped assembly, with the interval withheld when a stage is unsolved.

        A stage group whose solve stopped short leaves the stored curve with a nonzero mean,
        so the point estimate is not the solution of the targeted estimating equation and
        the curve's spread does not describe it (``riesz_score_unsolved``).
        """
        estimates, fluctuations, detail = super()._retarget_detailed(data, nuisance, **kwargs)
        if all(fluctuation.converged for fluctuation in fluctuations.values()):
            return estimates, fluctuations, detail
        statuses = {
            name: precedent_status((estimate.inference, UNSOLVED))
            for name, estimate in estimates.items()
        }
        stamped = stamp_inference(estimates, statuses, None, kwargs.get("classification"))
        return stamped, fluctuations, detail

    # ------------------------------------------------------------------ the result

    def _fit_single(self, data: CausalData, **kwargs: Any) -> TMLEResult:
        result = super()._fit_single(data, **kwargs)
        return RieszResult.from_fit(
            result,
            [self._stage_fits(result.data, result, index) for index in range(len(result.repeats))],
            strategy=self.representer.kind,
            submodel=self.submodel,
        )

    def _stage_fits(
        self, data: CausalData, result: TMLEResult, index: int
    ) -> tuple[RieszStageFit, ...]:
        """The record of every member of draw ``index``, from its nuisances and fluctuations.

        The submodel is rebuilt by the call :meth:`_retarget_detailed` made, at the fit's
        bounds and reference, so the stored representer is the one each group was solved on.
        """
        repeat = result.repeats[index]
        nuisance = repeat.nuisance
        config = result.config
        reference = self._reference_arm(data, nuisance.regimes, nuisance.policies)
        records: list[RieszStageFit] = []
        for group, fluctuation in repeat.fluctuations.items():
            bounds = g_bounds_for(group, config.g_bounds, config.g_bounds_conditional)
            submodel = self._submodel(data, nuisance, group, bounds, None, None, None, reference)
            records.extend(
                stage_records(
                    submodel,
                    nuisance.outcome,
                    fluctuation,
                    members=self._members(data, nuisance, submodel),
                    residual_source=nuisance.scaler.scale(data.outcome),
                    residual_rows=np.asarray(data.observed, dtype=bool),
                    folds=_fold_ids(nuisance, data.n),
                    representer=self.representer.kind,
                )
            )
        return tuple(records)

    def _summary_facts(self, result: TMLEResult) -> Any:
        facts = super()._summary_facts(result)
        strategy = getattr(result, "strategy", self.representer.kind)
        return replace(
            facts,
            method=f"{facts.method}, {strategy} representer, {self.submodel} submodel",
        )
