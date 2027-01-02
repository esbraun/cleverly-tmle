"""The point-treatment Riesz engine: the shipped regression phase, Riesz targeting and curve.

:class:`RieszTMLE` fits a point arm mean, an ATE, a risk or odds ratio, or a modified treatment
policy effect, with the outcome observed on every row or missing at random. Each is one stage
(``J = 1``), and the members of its stack share the stage's regression, so they form one stage
group fluctuated jointly, one column per member.

With a missing outcome the stage's moment rows are every row and its residual rows the rows
with an observed outcome. The analytic representer is composed of a treatment and an
observation factor, ``1(A = a) / g(a | W)`` times ``1(C = 1) / pi(a, W)``, each recorded on
the stage; the direct representer learns the product with the cell ``1(C = 1) 1(A = a)`` and
fits no observation model. An unobserved row contributes no residual and its plug-in is moved
like every other row's.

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

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, ClassVar, Literal

import numpy as np

from .._inference_status import precedent_status
from .._planned_fits import FitCounter, PlanBuilder, PlanItem
from .._support import Preflight, riesz_policy_form
from .._typing import BoolArray, FloatArray, IntArray
from ..data.causal_data import CausalData
from ..data.weighting import positive_rows
from ..estimators import _memory as point_memory
from ..estimators._nuisance import NuisanceEstimates
from ..estimators._outcome_floor import floor_source
from ..estimators.base import TMLEConfig, TMLEResult
from ..estimators.targeting import CarryItem
from ..estimators.tmle import TMLE
from ..exceptions import CapabilityError
from ..fluctuation._score import StopContext
from ..fluctuation.iterative import Fluctuation, InitialFit
from ..fluctuation.submodel import Submodel, TargetGroup
from ..inference.influence import ParameterEstimate, stamp_inference
from ..learners._keeping import LATER_RELEASE_REFUSAL, check_keep_learners, refuse_keeping
from ..learners.crossfit import Folds
from ..utils.bounds import OutcomeFloor, OutcomeScaler, g_bounds_for
from . import _memory as riesz_memory
from ._moments import CACHE_BYTES, cache_limit, cache_threshold
from ._refusals import direct_conditions, strategy_pending_refusal
from .diagnostics import (
    StageDiagnostics,
    clipping,
    direct_diagnostics,
    tails,
    warn_extreme_tails,
)
from .dictionary import dictionary_kind, history_kinds
from .direct import (
    DirectRepresenter,
    _plan_solves,
    fit_point,
    history_columns,
    plan_dictionaries,
    point_history,
)
from .representers import AnalyticRepresenter, Component, DirectRiesz, Representer
from .result import RieszResult, RieszStageFit
from .targeting import StageName, check_direction, route_failure, solve_stage

__all__ = ["RieszTMLE", "stage_records"]

#: The inference status of a fit whose stage score equation was left unsolved.
UNSOLVED: Literal["riesz_score_unsolved"] = "riesz_score_unsolved"

#: The inference status of a direct fit with a dictionary classified as fixed (plan 2.7).
FIXED_DICTIONARY: Literal["riesz_fixed_dictionary_plugin"] = "riesz_fixed_dictionary_plugin"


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
    weights: FloatArray | None = None,
    floor: OutcomeFloor | None = None,
    direct: DirectRepresenter | None = None,
    components: Mapping[int, tuple[Component, ...]] | None = None,
) -> tuple[RieszStageFit, ...]:
    """One record per member of a one-stage group: its columns and its targeted arrays.

    Member ``m`` owns column ``c = arm_columns[level]`` of the group. Its ``alpha`` is that
    column at the observed state times the residual-row indicator (``1(C = 1)`` with a
    missing outcome, which the solve reads as its row mask), its ``alpha_star`` the same
    column at its own intervention state, and its ``omega_plugin`` every column at that
    state, which moves its plug-in jointly with the other members' coefficients.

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
    weights : ndarray of float or None
        The mean-one weights the diagnostics read; ``None`` records none.
    floor : OutcomeFloor or None
        The interval of the solve, which the clipping shares read.
    direct : DirectRepresenter or None
        A direct fit's representer, stored on each record with its diagnostics.
    components : mapping of int to tuple of Component, or None
        Each column's factors, recorded on its member; ``None`` records none.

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
        observed = np.where(residual_rows, np.asarray(submodel.observed[:, column]), 0.0)
        targeted_observed = fluctuation.targeted.observed
        targeted_plugin = fluctuation.targeted.arms[level]
        diagnostics = None
        if weights is not None and floor is not None:
            w = np.asarray(weights, dtype=float)
            residual = np.where(residual_rows, residual_source - targeted_observed, 0.0)
            diagnostics = StageDiagnostics(
                score=float(np.mean(w * observed * residual)),
                tails=tails(observed, residual_rows, w),
                clipping=clipping(
                    targeted_observed,
                    targeted_plugin,
                    residual_source,
                    residual_rows,
                    floor,
                    positive=positive_rows(w),
                ),
                direct=None if direct is None else direct_diagnostics(direct, level, w),
            )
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
                targeted_observed=targeted_observed,
                targeted_plugin=targeted_plugin,
                fluctuation=fluctuation,
                folds=folds,
                representer=representer,
                level=float(level),
                direct=direct,
                diagnostics=diagnostics,
                components=() if components is None else components[column],
            )
        )
    return tuple(records)


class RieszTMLE(TMLE):
    """The Riesz-representer TMLE of a one-stage point-treatment functional.

    Constructed by :class:`cleverly.RieszTMLEMethod` through ``effect.estimate``. The keyword
    arguments other than ``representer`` and ``submodel`` are the shipped point engine's.

    Parameters
    ----------
    representer : AnalyticRepresenter or DirectRiesz
        The representer strategy. The provided representer has no point engine yet.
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

    #: The curve reads a Riesz representer, which no derivation calibrates after the fact
    #: (X151-F18).
    _calibrates_variance = False
    _exempt_fold_floor = True

    _assessment_method = "riesz_tmle"
    simulated_confounding_replay = False

    #: The point-treatment memory check (X136 B3) covers this class; a direct fit adds the
    #: representer's phase (:mod:`cleverly.riesz._memory`) to its prediction (X141 part 2).
    _point_memory_guard: ClassVar[bool] = True

    #: The block cache's threshold, set from the budget by the outer fit's memory check and
    #: applied to every direct fit this estimator runs
    #: (:func:`~cleverly.riesz._moments.cache_limit`).
    _riesz_cache_threshold: int = CACHE_BYTES
    #: The memory available as the running check read it, so its prediction and the
    #: threshold read one figure; ``None`` outside the check.
    _riesz_read: int | None = None
    #: The running check's representer phase before the margin, read by the linear
    #: program's check; ``None`` until a prediction sets it.
    _riesz_phase: float | None = None
    #: What the boundedness test's linear program is checked against when it runs
    #: (:func:`~cleverly.riesz._memory.check_program`), set by the outer fit's memory check;
    #: ``None`` checks nothing.
    _riesz_program_limit: riesz_memory.ProgramLimit | None = None

    def __init__(
        self,
        *,
        representer: Representer,
        submodel: Literal["covariate", "weighted"] = "covariate",
        **kwargs: Any,
    ) -> None:
        if not isinstance(representer, (AnalyticRepresenter, DirectRiesz)):
            raise CapabilityError.from_refusal(strategy_pending_refusal(representer.kind))
        if submodel not in ("covariate", "weighted"):
            raise ValueError(f"submodel must be 'covariate' or 'weighted'; got {submodel!r}")
        if check_keep_learners(kwargs.get("keep_learners", False)):
            refuse_keeping(LATER_RELEASE_REFUSAL.format(cls="riesz_tmle"))
        self.representer = representer
        self.submodel = submodel
        # The weighted form is the shipped engine's target_weights=True, so the support key
        # and the recorded targeting spec name the fluctuation the engine runs.
        super().__init__(target_weights=submodel == "weighted", **kwargs)

    @property
    def _direct(self) -> DirectRiesz | None:
        """The direct representer's settings, or ``None`` for the analytic route."""
        return self.representer if isinstance(self.representer, DirectRiesz) else None

    def support_options(self, data: CausalData) -> dict[str, Any]:
        """The arguments of :func:`cleverly._support.riesz_options` for this fit's key.

        A direct fit records the dictionary declaration and tuning. A scheduled user
        sieve keys as ``"declared_sieve"`` even though its fitted kind is ``"fixed"``.
        The key uses the whole sample before fitting learners and adds ``policy_form``
        for direct policy fits.
        Only the default keys as ``"sieve"``. See
        :meth:`~cleverly.riesz.DirectRiesz.support_dictionary`.

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Returns
        -------
        dict of str to Any
            ``representer``, ``submodel`` and, for a direct fit, ``dictionary``, ``tuning``
            and on policies ``policy_form``.
        """
        options: dict[str, Any] = {"representer": self.representer.kind, "submodel": self.submodel}
        strategy = self._direct
        if strategy is None:
            return options
        names, observed, declared = history_columns(data, policy=bool(self.policies))
        continuous = history_kinds(
            observed, positive_rows(data.weights, np.ones(data.n, dtype=bool)), continuous=declared
        )
        kind = dictionary_kind(strategy.dictionary, names, continuous)
        options["dictionary"] = strategy.support_dictionary(kind)
        options["tuning"] = strategy.support_tuning
        if self.policies:
            options["policy_form"] = riesz_policy_form(self.policies, data.treatment_support)[0]
        return options

    def _resolve_estimands_for_data(self, data: CausalData) -> Preflight:
        """The shipped preflight, with the conditions that label a direct fit experimental."""
        preflight = super()._resolve_estimands_for_data(data)
        strategy = self._direct
        if strategy is None:
            return preflight
        options = self.support_options(data)
        reasons = (
            riesz_policy_form(self.policies, data.treatment_support)[1] if self.policies else ()
        )
        conditions = direct_conditions(
            kind=options["dictionary"],
            tuning=strategy.tuning,
            submodel=self.submodel,
            weighted=data.is_weighted,
            clustered=data.cluster is not None,
            repeats=int(self.repeats),
            policy_reasons=reasons,
            missing_policy=bool(self.policies) and data.has_missing_outcome,
        )
        return replace(preflight, conditions=(*preflight.conditions, *conditions))

    # ------------------------------------------------------------------ the representer

    def _nuisances(
        self,
        data: CausalData,
        folds: Folds,
        scaler: OutcomeScaler,
        config: TMLEConfig,
        intermediate_value: float | None,
        seed: int | None = None,
    ) -> tuple[NuisanceEstimates, dict[str, Any]]:
        """The shipped regression phase and, for a direct fit, the learned representer.

        A direct fit sizes each fold's dictionary first, so an oversized one, default or
        declared, refuses (R-D4) before any learner. It then fits the outcome regression
        with the treatment mechanism left unfitted (an
        :class:`~cleverly.estimators._nuisance.UnfittedPropensity` or, on a dose, policies
        with no density) and no observation model for a missing outcome, learns every
        member's representer on the same folds, and writes a policy's representer into the
        policy set's ratios, which the shipped policy submodel reads.
        """
        strategy = self._direct
        if strategy is None:
            return super()._nuisances(data, folds, scaler, config, intermediate_value, seed=seed)
        policy = bool(self.policies)
        names, observed, declared = history_columns(data, policy=policy)
        dictionaries = plan_dictionaries(
            names,
            observed,
            declared,
            folds,
            strategy,
            positive=positive_rows(data.weights),
            metadata_only=True,
        )
        nuisance = self._fit_nuisances(
            data,
            folds,
            scaler,
            intermediate_value,
            seed=seed,
            fit_treatment=False,
            fit_missingness=False,
        )
        policies = nuisance.policies
        labels = {} if policies is None else {float(k): str(v) for k, v in policies.labels.items()}
        history = point_history(data, None if policies is None else policies.shifted, labels)
        with (
            cache_limit(self._riesz_cache_threshold),
            riesz_memory.program_limit(self._riesz_program_limit),
        ):
            representer = fit_point(data, folds, strategy, history, dictionaries, seed=seed)
        changes: dict[str, Any] = {"riesz": representer}
        if policies is not None:
            members = representer.members
            ratio = np.column_stack([member.alpha for member in members])
            ratio_at = np.stack(
                [
                    np.column_stack([member.at[state] for member in members])
                    for state in history.levels
                ],
                axis=1,
            )
            changes["policies"] = replace(policies, ratio=ratio, ratio_at=ratio_at)
        return replace(nuisance, **changes), {}

    def _point_memory_prediction(
        self,
        data: CausalData,
        estimands: Sequence[str],
        draws: Sequence[tuple[Folds, int]],
        levels: int = 1,
    ) -> point_memory.PointPrediction | None:
        """The point model's prediction, with a direct fit's representer phase.

        The representer is learned after the outcome regression, one outer fold at a time,
        beside the fit's per-row vectors: the phase is those vectors plus
        :func:`~cleverly.riesz._memory.largest_phase` across the folds, with its own
        :data:`~cleverly.riesz._memory.MARGIN`. The dictionaries are sized by
        :func:`~cleverly.riesz.direct.plan_dictionaries` on every draw's folds, which refuses an
        oversized one (R-D4) before any memory figure. The analytic route keeps the point
        model alone.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        estimands : sequence of str
            The resolved targets.
        draws : sequence of (Folds, int)
            The realized outer draws.
        levels : int
            The intermediate levels whose results the fit keeps.

        Returns
        -------
        PointPrediction or None
            ``None`` outside the point model's scope.
        """
        strategy = self._direct
        if strategy is None:
            return super()._point_memory_prediction(data, estimands, draws, levels)
        names, observed, declared = history_columns(data, policy=bool(self.policies))
        planned: list[tuple[int, int, int] | tuple[int, int, int, int]] = []
        digests = 0
        for folds, _ in draws:
            dictionaries = plan_dictionaries(
                names,
                observed,
                declared,
                folds,
                strategy,
                positive=positive_rows(data.weights),
                metadata_only=True,
            )
            digests += riesz_memory.digest_bytes(dictionaries)
            for dictionary in dictionaries:
                size = riesz_memory.fold_size(dictionary, strategy.tuning)
                if self.policies and strategy.tuning == "appendix":
                    backing = riesz_memory.policy_start_bytes(dictionary, len(self.policies))
                    planned.append((*size, backing))
                else:
                    planned.append(size)
        base = super()._point_memory_prediction(data, estimands, draws, levels)
        if base is None:
            return None
        policy = bool(self.policies)
        members = len(self.policies) if policy else len(data.arm_codes)
        n = float(data.n)
        # The history (point_history) holds each member's cell, and for policies the
        # observed history with the dose twice (history_columns builds it here and again in
        # point_history) and each member's state, one (n, d + 1) copy each.
        history = 8.0 * n * members
        if policy:
            history += 8.0 * n * observed.shape[1] * (2 + members)
        counts = riesz_memory.StageCounts(
            n=int(data.n),
            p=max(fold[0] for fold in planned),
            n_train=max(fold[1] for fold in planned),
            members=members,
            inner_folds=int(strategy.inner_folds) if strategy.penalty == "cv" else 0,
            tuning=strategy.tuning,
            # The linear program is checked when it runs (riesz_memory.check_program).
            program=False,
            cache_threshold=cache_threshold(self._riesz_budget()),
            shared=policy,
            history=history,
            digests=digests,
            clustered=data.cluster is not None,
        )
        phase = riesz_memory.largest_phase(counts, planned)
        riesz = 8.0 * n * point_memory.vector_count(base.counts) + phase
        self._riesz_phase = riesz
        margined = int(np.ceil(riesz_memory.MARGIN * riesz))
        if margined > base.predicted:
            return replace(
                base, riesz=riesz, predicted=margined, factor=riesz_memory.FACTOR, riesz_sets=True
            )
        return replace(base, riesz=riesz)

    def _riesz_budget(self) -> int | None:
        """The budget the block cache's threshold reads: ``max_memory_bytes``, or the memory
        available now."""
        from ..utils import memory

        if self.max_memory_bytes is not None:
            return int(self.max_memory_bytes)
        if self._riesz_read is not None:
            return self._riesz_read
        return memory.available_memory()

    def _check_point_memory(
        self,
        data: CausalData,
        estimands: Sequence[str],
        draws: Sequence[tuple[Folds, int]],
        levels: int = 1,
    ) -> None:
        """Set the block cache's threshold from the budget, then run the point check.

        The threshold is ``min(budget / 4, 2 GiB)``, with the budget ``max_memory_bytes`` or
        the memory available now (:func:`~cleverly.riesz._moments.cache_threshold`); the
        prediction counts the cache where the threshold keeps it. It then arms the boundedness
        test's linear program check with the admitted phase
        (:func:`~cleverly.riesz._memory.check_program`): the prediction leaves the program out.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        estimands : sequence of str
            The resolved targets.
        draws : sequence of (Folds, int)
            The realized outer draws.
        levels : int
            The intermediate levels whose results the fit keeps.
        """
        # One reading of the memory available serves the threshold and the prediction.
        budget = self._riesz_budget()
        self._riesz_cache_threshold = cache_threshold(budget)
        self._riesz_read = budget
        self._riesz_phase = None
        self._riesz_program_limit = None
        try:
            super()._check_point_memory(data, estimands, draws, levels)
        finally:
            self._riesz_read = None
        if self._riesz_phase is not None:
            from ..estimators._memory import PointMemoryError

            self._riesz_program_limit = riesz_memory.ProgramLimit(
                budget=None if self.max_memory_bytes is None else int(self.max_memory_bytes),
                phase=self._riesz_phase,
                error=PointMemoryError,
            )

    def _submodel(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        group: TargetGroup,
        bounds: tuple[float, float],
        intermediate_value: float | None,
        missingness_override: FloatArray | None,
        nuisance_bound: float | None = None,
        reference: float | None = None,
    ) -> Submodel:
        """The analytic clever covariate, or the direct representer of each arm.

        The direct arm block is the shipped mean submodel's shape: column ``a`` holds
        ``alpha_a`` at the observed state and ``alpha_star_a`` in arm ``a``'s block. A
        policy's direct representer sits in the policy set's ratios, so the shipped builder
        reads it.
        """
        representer: DirectRepresenter | None = nuisance.riesz
        if representer is None or group != "mean":
            return super()._submodel(
                data,
                nuisance,
                group,
                bounds,
                intermediate_value,
                missingness_override,
                nuisance_bound,
                reference,
            )
        members = representer.members
        levels = tuple(member.level for member in members)
        return Submodel(
            np.column_stack([member.alpha for member in members]),
            {level: np.column_stack([member.at[level] for member in members]) for level in levels},
            tuple(f"h{level:g}" for level in levels),
            "mean",
            {level: column for column, level in enumerate(levels)},
        )

    def _config(
        self,
        data: CausalData,
        estimands: tuple[str, ...],
        scaler: OutcomeScaler,
        folds: Folds,
    ) -> TMLEConfig:
        """The shipped record; a direct fit records that it fits no treatment mechanism.

        Its summary and its readers then report no treatment learner, no probability bound
        and no ratio route.
        """
        config = super()._config(data, estimands, scaler, folds)
        if self._direct is None:
            return config
        return replace(config, fits_treatment=False, ratio_route=None)

    # ------------------------------------------------------------------ planned fits

    def _plan_flags(self, data: CausalData, estimands: Sequence[str]) -> dict[str, bool]:
        """A direct fit asks for no treatment or observation mechanism (:meth:`_nuisances`)."""
        if self._direct is None:
            return super()._plan_flags(data, estimands)
        return {"fit_treatment": False, "fit_missingness": False}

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
        """A direct fit's minimum-distance solves: per member and outer fold (plan 3.3).

        Count optimizer attempts separately from penalty slots. An oversized
        dictionary refuses here before any learner, as it does at fit time.
        """
        del seed, counter, builder, config, level
        strategy = self._direct
        if strategy is None:
            return []
        # R-D4 refuses the plan as it refuses the fit, before any learner.
        names, observed, declared = history_columns(data, policy=bool(self.policies))
        plan_dictionaries(
            names,
            observed,
            declared,
            folds,
            strategy,
            positive=positive_rows(data.weights),
            metadata_only=True,
        )
        members = len(self.policies) if self.policies else len(data.arm_codes)
        return [_plan_solves(strategy, members * folds.n_folds, "member")]

    def _warn_on_positivity(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        config: TMLEConfig,
        intermediate_value: float | None = None,
        *,
        estimands: Sequence[str] = (),
    ) -> None:
        """The shipped positivity warning; a direct fit has no mechanism to read it from.

        A direct fit's representer tails are recorded in its stage diagnostics instead.
        """
        if nuisance.riesz is None:
            super()._warn_on_positivity(
                data, nuisance, config, intermediate_value, estimands=estimands
            )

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
        intermediate_value: float | None = None,
        carry: tuple[CarryItem, ...] = (),
    ) -> tuple[Submodel, Fluctuation]:
        """One pooled fluctuation of the stage group, guarded before and routed after."""
        assert not carry  # Only a DR-TMLE projection carries reduced regression slabs.
        del stop  # the Riesz method declares no stopping rule
        if self.targeting_scheme != "pooled" or self.cv_evaluation:  # pragma: no cover
            raise RuntimeError("the Riesz method refuses fold targeting before any learner")
        scaled = nuisance.scaler.scale(data.outcome)
        members = self._members(data, nuisance, submodel)
        stage = StageName(0, 1)
        floor = floor_source(
            data, nuisance, submodel.group, self.alpha, intermediate_value=intermediate_value
        ).at()
        check_direction(
            submodel.observed,
            scaled,
            data.weights,
            data.observed,
            members=members,
            stage=stage,
            kind=self.fluctuation,
            floor=floor,
        )
        fluctuation = solve_stage(
            scaled,
            nuisance.outcome,
            submodel,
            data.weights,
            data.observed,
            form=self.submodel,
            kind=self.fluctuation,
            floor=floor,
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
        the curve's spread does not describe it (``riesz_score_unsolved``). A direct
        representer whose minimum-distance solve reached its sweep limit is not the minimizer
        its rate theorem reads, and takes the same status. For a direct dictionary of kind
        ``fixed``, approximation is unverified. Projection error can leave a remainder term
        linear in the regression error (``riesz_fixed_dictionary_plugin``, plan 2.7).
        """
        estimates, fluctuations, detail = super()._retarget_detailed(data, nuisance, **kwargs)
        applied: list[str] = []
        representer: DirectRepresenter | None = nuisance.riesz
        solved = representer is None or all(
            fit.converged for member in representer.members for fit in member.fits
        )
        if not solved or not all(f.converged for f in fluctuations.values()):
            applied.append(UNSOLVED)
        if nuisance.riesz is not None and nuisance.riesz.kind == "fixed":
            applied.append(FIXED_DICTIONARY)
        if not applied:
            return estimates, fluctuations, detail
        statuses = {
            name: precedent_status((estimate.inference, *applied))
            for name, estimate in estimates.items()
        }
        stamped = stamp_inference(estimates, statuses, None, kwargs.get("classification"))
        return stamped, fluctuations, detail

    # ------------------------------------------------------------------ the result

    def _fit_single(self, data: CausalData, **kwargs: Any) -> TMLEResult:
        result = super()._fit_single(data, **kwargs)
        stacks = [
            self._stage_fits(result.data, result, index) for index in range(len(result._repeats))
        ]
        warn_extreme_tails(stacks, stacklevel=3)
        return RieszResult.from_fit(
            result, stacks, strategy=self.representer.kind, submodel=self.submodel
        )

    def _stage_fits(
        self, data: CausalData, result: TMLEResult, index: int
    ) -> tuple[RieszStageFit, ...]:
        """The record of every member of draw ``index``, from its nuisances and fluctuations.

        The submodel is rebuilt by the call :meth:`_retarget_detailed` made, at the fit's
        bounds and reference, so the stored representer is the one each group was solved on.
        """
        repeat = result._repeats[index]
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
                    weights=data.weights,
                    floor=floor_source(data, nuisance, group, self.alpha).at(),
                    direct=nuisance.riesz,
                    components=self._components(
                        data, nuisance, group, bounds, reference, submodel, config
                    ),
                )
            )
        return tuple(records)

    def _components(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        group: TargetGroup,
        bounds: tuple[float, float],
        reference: float | None,
        submodel: Submodel,
        config: TMLEConfig,
    ) -> dict[int, tuple[Component, ...]]:
        """Each column's factors: treatment and, with a missing outcome, observation.

        The treatment factor is the shipped clever covariate with the observation
        probability set to one; the observation factor is ``1(C = 1) / pi`` at the observed
        state and ``1 / pi`` at the member's intervention state, from the bounded
        missingness the shipped covariate divides by: arm ``a``'s column for an arm, the
        observed and the assigned dose's column for a policy. A direct representer is one
        ``"direct"`` factor.
        """
        observed_rows = np.asarray(data.observed, dtype=bool)
        level_of = {column: level for level, column in submodel.arm_columns.items()}
        if nuisance.riesz is not None:
            return {
                column: (
                    Component(
                        "direct",
                        np.where(observed_rows, submodel.observed[:, column], 0.0),
                        submodel.arms[level_of[column]][:, column],
                    ),
                )
                for column in range(submodel.dim)
            }
        pi = nuisance.bounded_missingness(config.missingness_bound)
        treatment = submodel
        if pi is not None:
            treatment = self._submodel(
                data, nuisance, group, bounds, None, np.ones_like(pi), None, reference
            )
        out: dict[int, tuple[Component, ...]] = {}
        for column in range(submodel.dim):
            level = level_of[column]
            factors = [
                Component(
                    "treatment",
                    treatment.observed[:, column],
                    treatment.arms[level][:, column],
                )
            ]
            if pi is not None:
                if group == "mtp":
                    at_observed, at_state = pi[:, 0], pi[:, column + 1]
                else:
                    arm = list(nuisance.arms).index(level)
                    at_observed = at_state = pi[:, arm]
                factors.append(
                    Component(
                        "observation",
                        np.where(observed_rows, 1.0 / at_observed, 0.0),
                        1.0 / at_state,
                    )
                )
            out[column] = tuple(factors)
        return out

    def _summary_facts(self, result: TMLEResult) -> Any:
        facts = super()._summary_facts(result)
        strategy = getattr(result, "strategy", self.representer.kind)
        # The summary names the analysis, not the update's internals: the weighted form is
        # the one a reader must know about, as a weighted outcome regression.
        update = ", weighted update" if self.submodel == "weighted" else ""
        return replace(facts, method=f"{facts.method}, {strategy} representer{update}")
