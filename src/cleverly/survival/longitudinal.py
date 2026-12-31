r"""The continuous-time longitudinal TMLE: time-varying treatment and covariates (X6 part (e)).

:class:`ContinuousLongitudinalTMLE` estimates

.. math::

    \psi_{r,j,\tau} = P^{G_r}(T \le \tau,\ \text{cause } j),

the risk of each cause by each target time had every unit followed regime :math:`r` at
baseline and at every decision visit, with censoring removed and the visit process left as it
would run under the regime (Rytgaard, Gerds and van der Laan 2022, display (8), with
:math:`Y = N^{d_j}(\tau)`).  A regime is a static level or a deterministic rule read at the
decision visits.  The law of the covariates is never modelled.

A node is a visit.  Node :math:`k`'s rows are the units that reached visit :math:`k` following
the regime through visit :math:`k - 1`; between two visits a unit's history is fixed, and the
death, visit and censoring intensities run on the pooled grid of observed times.  Each regime
runs one backward pass: node :math:`K^*` (the visit cap, :mod:`._longitudinal_nuisance`) is
walked first, its targeted curve gives node :math:`K^* - 1`'s continuation outcome, and so on
to the baseline node, each node walked once after every later node is final
(:mod:`._longitudinal_targeting`).  Node :math:`k`'s scores read only node :math:`k`'s
intensities and continuation, the mechanism and the later nodes' final values, so after the
baseline node every term of :math:`P_n D^*` is solved.

Each estimate reads the influence-curve variance :math:`P_n \hat D^2` (display (27)); the
switched variance of the baseline engine does not carry over, because the covariate term's
predictable variation needs the law of :math:`L(s)` the method avoids.  A risk or risk
difference reads supported inside the configuration the registered study
``continuous-time-longitudinal`` measures
(:func:`~cleverly.survival.longitudinal_result.continuous_longitudinal_support`).
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import pairwise
from typing import Any, Final, Literal

import numpy as np

from .._cost_check import cost_checked
from .._design_width import hazard_columns
from .._refusal import NO_ALTERNATIVE, RefusalReason
from .._survival_time import time_token as _t
from .._typing import FloatArray, IntArray
from .._warnings import records_fit
from .._warnings import warn as _warn
from ..exceptions import CapabilityError, DataError, MethodConfigurationError, PositivityWarning
from ..learners._fitting import seed_unset
from ..learners._settled import fits_a_copy
from ..learners._threads import carries_threads, check_threads_per_fit
from ..utils.memory import check_max_memory_bytes
from ..utils.random import note_fresh_entropy
from . import _chunked, _walk_cost
from . import _longitudinal_nuisance as nuisance
from . import _longitudinal_stream as stream
from . import _longitudinal_targeting as targeting
from ._longitudinal_data import ContinuousLongitudinalData
from ._longitudinal_nuisance import (
    HISTORY_RESTRICTION,
    ContinuationModel,
    Segments,
)
from ._longitudinal_targeting import NodeProblem, NodeState, NodeWalk
from ._memory import check_longitudinal_memory, design_width, longitudinal_memory
from ._step_runs import RunRecorder, StepRuns
from ._targeting import default_cutoff
from .cox import CoxHazard, HazardSelection, StratifiedNelsonAalen, default_library
from .engine import PropensitySelection
from .longitudinal_result import FEW_FOLLOWERS, PAST_CAP_SHARE, build_result
from .result import _check_survival_names

_LOG = logging.getLogger(__name__)
#: The exit code the nuisance fits give a segment cut at the last target time: no event.
_NO_EXIT: Final = -2

__all__ = ["ContinuousLongitudinalRecord", "ContinuousLongitudinalTMLE"]


def _gap(text: str, roadmap: str | None = None) -> CapabilityError:
    return CapabilityError(
        text,
        reason=RefusalReason.IMPLEMENTATION_GAP,
        alternative=NO_ALTERNATIVE,
        roadmap=roadmap,
    )


def policy_refusal(kind: str) -> CapabilityError:
    """Refusal C7: a policy other than a static regime or a deterministic rule.

    Parameters
    ----------
    kind : str
        What was requested, in words.

    Returns
    -------
    CapabilityError
        The refusal.
    """
    return _gap(
        "ContinuousLongitudinalTMLE estimates static regimes and deterministic rules at every "
        f"decision visit; {kind} is not built in continuous time. The discrete-time hazard "
        "LTMLE fits known stochastic policies; their continuous-time submodel is not written."
    )


def levels_refusal(count: int) -> CapabilityError:
    """Refusal C14: a treatment with more than two levels.

    Parameters
    ----------
    count : int
        The levels.

    Returns
    -------
    CapabilityError
        The refusal.
    """
    return _gap(
        "ContinuousLongitudinalTMLE fits a binary treatment: the treatment model at each visit "
        "is a binary logistic library (_fit_propensity, engine.py:372-405). A treatment with "
        f"{count} levels is not built."
    )


IN_SAMPLE_LEARNER_TEXT: Final = (
    "an in-sample fit takes the default finite libraries; Lemma S8 of Rytgaard et al. (2022) "
    "needs nuisances of bounded variation, which a user learner fitted in sample does not "
    "guarantee. Use cross_fit=True."
)


def _user_learners_in_sample(estimator: ContinuousLongitudinalTMLE) -> None:
    """Refusal C13: a user learner for any nuisance with ``cross_fit=False``."""
    if estimator.cross_fit or estimator._default_nuisances_only():
        return
    raise MethodConfigurationError(IN_SAMPLE_LEARNER_TEXT)


@dataclass(frozen=True)
class TreatmentRows:
    """The treatment model's decision-visit rows, as the learner checks read them.

    Parameters
    ----------
    unit : ndarray
        ``(R,)`` each row's unit.
    visit : ndarray
        ``(R,)`` each row's visit index :math:`k`.
    treatment : ndarray
        ``(R,)`` the treatment coded 0/1.
    p1 : ndarray
        ``(R,)`` the out-of-fold probability of treatment (in sample without cross-fitting).
    fold : ndarray
        ``(R,)`` the position of the model that predicted the row.
    window : ndarray
        ``(R, p)`` the treatment model's design: baseline covariates, the visit's covariates,
        the previous treatment, the visit index and the visit time.
    """

    unit: IntArray
    visit: IntArray
    treatment: IntArray
    p1: FloatArray
    fold: IntArray
    window: FloatArray


@dataclass(frozen=True)
class ClockPaths:
    """One clock's paths at the largest visit cap: what the calibration readings read.

    A path is a unit (the survival and censoring clocks) or one gap between visits (the visit
    clock). Its products run over the grid times it was at risk at, with each segment's fitted
    jumps read at the unit's observed window from the unit's held-out fold model
    (X131 plan, Part C, section 2.5).

    Parameters
    ----------
    before : ndarray
        ``(r,)`` each path's product of :math:`1 - d\\hat\\Lambda` over its at-risk grid times
        before its last one.
    through : ndarray
        ``(r,)`` the product through its last one.
    fired : ndarray
        ``(r,)`` bool, whether the path's process fired at its last time.
    unit : ndarray
        ``(r,)`` each path's unit.
    step_visit : ndarray
        ``(q,)`` the visit position (in the data's visit arrays) that starts each segment the
        clock was at risk in.
    step_residual : ndarray
        ``(q,)`` each such segment's martingale residual,
        :math:`\\sum (dN - d\\hat\\Lambda)` over its at-risk grid times.
    """

    before: FloatArray
    through: FloatArray
    fired: np.ndarray
    unit: IntArray
    step_visit: IntArray
    step_residual: FloatArray


@dataclass(frozen=True)
class ClockRows:
    """The calibration readings' paths of every clock, at the largest visit cap.

    Parameters
    ----------
    cap : int
        The largest visit cap :math:`K^*`.
    coded : ndarray
        ``(V,)`` each visit's treatment coded 0/1, for the per-step histories.
    survival : ClockPaths
        The all-cause death clock.
    censoring : ClockPaths
        The censoring clock.
    visit : ClockPaths or None
        The visit clock, ``None`` at ``cap = 0``.
    """

    cap: int
    coded: IntArray
    survival: ClockPaths
    censoring: ClockPaths
    visit: ClockPaths | None


@dataclass(frozen=True)
class ContinuousLongitudinalRecord:
    """What the continuous-time longitudinal fit chose and how its targeting ended.

    Parameters
    ----------
    hazards : tuple of HazardSelection
        The selection of each cause's hazard (the first fold's when cross-fitted, at the first
        regime's cap).
    visit : HazardSelection or None
        The selection of the visit intensity, ``None`` when no visit is modelled.
    censoring : HazardSelection
        The selection of the censoring hazard.
    propensity : PropensitySelection or None
        The selection of the treatment model at the visits, ``None`` for a user learner.
    regimes : tuple of str
        The regime labels, in the order given; every per-regime field follows it.
    caps : tuple of int
        Each regime's visit cap :math:`K^*`: visits after it are not modelled.
    past_cap_share : tuple of tuple of float
        Per regime and target time, the estimated share of the regime's followers with more
        than :math:`K^*` visits before the target time, inverse weighted to the regime: an
        estimate of :math:`P^{G_r}(N^v(\\tau) > K^*)`, which bounds the gap between the
        reported risk and the risk under the regime at every visit.
    followers_at_last : tuple of int
        Per regime, the units that followed it at every decision visit and are at risk at the
        last target time.
    steps : tuple of tuple of int
        Per regime, each node's accepted steps, the baseline node first.
    converged : bool
        Whether every node walk reached its cutoff.
    cutoff : float
        :math:`s_n`, the bound on each target's :math:`|P_n D^*| / \\hat\\sigma`; each node
        walk stops at :math:`s_n / N`, with :math:`N` the regime's nodes.
    node_scores : tuple of ndarray
        Per regime, ``(N, P)`` each node's final :math:`|P_n D^p_k| / \\hat\\sigma_p`.
    standardized_score : tuple of float
        Each target's final :math:`|P_n D^*| / \\hat\\sigma`, regime-major.
    initial_psi : tuple of float
        Each target's plug-in at the initial fits, regime-major.
    bounded_share : float
        The share of followers' weighted (row, time) cells at risk whose
        :math:`\\pi S_c` product was raised to the floor.
    weight_floor : float
        The floor on the product, as resolved.
    jump_bound_share : float
        The share of node rows with a death cell whose combined jump the engine bounded below
        one.
    visit_bound_share : float
        The share of node rows with a visit jump of one or more that the engine bounded at
        ``1 - JUMP_BOUND``, at a time where some unit at risk did not visit.
    survival_underflow_share : float
        The share of node rows whose initial segment survival falls below ``1e-250`` with no
        certain exit before it, where the node's value comes from the recurrence that holds no
        survival. The continuation's bins are not counted.
    history_restriction : str
        The model restriction of the history window.
    cross_fitted : bool
        Whether the nuisances were fitted out of fold.
    n_folds : int
        The cross-fitting folds, ``1`` in sample.
    grid_size : int
        The grid times up to the last target time.
    dropped_visits : int
        The visits read as following a death at the same time and dropped.
    hazard_columns : float
        The most columns beside the treatment's that a member of the hazard library fits
        (:func:`~cleverly._design_width.hazard_columns`), counted when the nuisances were fitted.
        Infinite where they cannot be read.
    censoring_columns : float
        The same for the censoring library.
    resolution : float or None
        The grid width the data were coarsened to, ``None`` for times as recorded.
    treatment_changes : int
        The units whose treatment changed between visits inside one cell of that grid.
    treatment_rows : TreatmentRows or None
        The decision-visit rows of the treatment model at the largest cap, with each row's
        out-of-fold probability of treatment, for the learner checks; ``None`` when not kept.
    clocks : ClockRows or None
        The paths of the survival, censoring and visit clocks at the largest cap, with each
        segment's out-of-fold jumps at the unit's observed window, for the calibration
        readings (:func:`~cleverly.survival.diagnostics.censored_pit`); ``None`` when not kept.
    step_runs : tuple of StepRuns
        Per regime, each unit's decision and censoring steps, which the inverse-weight
        calibration's members read (:mod:`cleverly.survival._step_runs`).
    """

    hazards: tuple[HazardSelection, ...]
    visit: HazardSelection | None
    censoring: HazardSelection
    propensity: PropensitySelection | None
    regimes: tuple[str, ...]
    caps: tuple[int, ...]
    past_cap_share: tuple[tuple[float, ...], ...]
    followers_at_last: tuple[int, ...]
    steps: tuple[tuple[int, ...], ...]
    converged: bool
    cutoff: float
    node_scores: tuple[FloatArray, ...]
    standardized_score: tuple[float, ...]
    initial_psi: tuple[float, ...]
    bounded_share: float
    weight_floor: float
    jump_bound_share: float
    visit_bound_share: float
    survival_underflow_share: float
    history_restriction: str
    cross_fitted: bool
    n_folds: int
    grid_size: int
    dropped_visits: int
    hazard_columns: float
    censoring_columns: float
    step_runs: tuple[StepRuns, ...] = field(repr=False, compare=False)
    treatment_rows: TreatmentRows | None = None
    clocks: ClockRows | None = None
    resolution: float | None = None
    treatment_changes: int = 0


# ------------------------------------------------------------------ the order rule


def visit_exit(deaths: FloatArray, visit: FloatArray) -> FloatArray:
    """The visit exit :math:`dE_v(u) = (1 - \\sum_l d\\Lambda^{d_l}(u))\\, d\\Lambda^v(u)`.

    Within one time a death comes before the visit (the order rule), so the visit at :math:`u`
    needs survival of every death at :math:`u`.

    Parameters
    ----------
    deaths : ndarray
        ``(J, c, M)`` the death jumps.
    visit : ndarray
        ``(c, M)`` the visit jumps.

    Returns
    -------
    ndarray
        ``(c, M)`` the visit exit.
    """
    return (1.0 - deaths.sum(axis=0)) * visit


def censoring_before(retention: FloatArray) -> FloatArray:
    """:math:`S_c(u^-)` from :math:`S_c(u)`: censoring at :math:`u` comes after the exits.

    Parameters
    ----------
    retention : ndarray
        ``(c, M)`` the censoring survival through each grid time.

    Returns
    -------
    ndarray
        ``(c, M)`` the survival just before each grid time.
    """
    return np.concatenate([np.ones((retention.shape[0], 1)), retention[:, :-1]], axis=1)


def by_unit(labels: np.ndarray, unit: IntArray) -> np.ndarray:
    """Each row's copy of its unit's label: the outer and inner folds are drawn by unit (S4).

    Parameters
    ----------
    labels : ndarray
        ``(n,)`` one label per unit.
    unit : ndarray
        Each row's unit.

    Returns
    -------
    ndarray
        One label per row, equal across a unit's rows.
    """
    return labels[unit]


def scheduled_visits(factual: FloatArray, at_risk: np.ndarray, exits: np.ndarray) -> np.ndarray:
    """``(M,)`` the grid times where a visit jump of one is kept: a scheduled visit (3.5.4).

    A time is scheduled when some row's fitted (factual) visit jump reaches one there and
    every such row at risk exits there. The rows are the node's full-sample rows, so under
    cross-fitting a held-out row whose stitched jump reaches one where its fold's training
    rows all visited, and which does not visit itself, makes the time unscheduled (rev 7.1).

    Parameters
    ----------
    factual : ndarray
        ``(c, M)`` each row's fitted visit jump at its observed history.
    at_risk : ndarray
        ``(c, M)`` whether the row is at risk at each grid time.
    exits : ndarray
        ``(c, M)`` whether the row dies or visits at each grid time.

    Returns
    -------
    ndarray
        The scheduled times.
    """
    reached, missed = scheduled_parts(factual, at_risk, exits)
    return np.asarray(reached & ~missed)


def scheduled_parts(
    factual: FloatArray, at_risk: np.ndarray, exits: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The two ``(M,)`` ORs over rows that :func:`scheduled_visits` combines (X139 B2).

    Some row's factual jump reaches one at a time where it is at risk; some such row does not
    exit there.  Both are ORs over rows, so a node's blocks give them by ORing the blocks'.

    Parameters
    ----------
    factual : ndarray
        ``(c, M)`` each row's fitted visit jump at its observed history.
    at_risk : ndarray
        ``(c, M)`` whether the row is at risk at each grid time.
    exits : ndarray
        ``(c, M)`` whether the row dies or visits at each grid time.

    Returns
    -------
    tuple of ndarray
        The times some row reaches one, and the times some row reaching one does not exit.
    """
    reach = (factual >= 1.0) & at_risk
    return reach.any(axis=0), (reach & ~exits).any(axis=0)


def floored_weight(product: FloatArray, floor: float) -> FloatArray:
    """The clever covariate's weight :math:`1 / \\max(\\prod \\pi \\cdot S_c, \\delta)` (3.5.4).

    Parameters
    ----------
    product : ndarray
        ``(c, M)`` each row's product of the treatment probabilities at the decision visits
        and the censoring survival, at each grid time.
    floor : float
        The floor :math:`\\delta`.

    Returns
    -------
    ndarray
        The weight, which is :math:`1 / \\delta` wherever the floor binds.
    """
    return np.asarray(1.0 / np.maximum(product, floor))


def _check_finite(initial: _PassResult, regime: str) -> None:
    """Refuse an initial pass whose score is not finite while every jump it read is a number.

    A NaN hazard jump or continuation hazard is walked, not refused, as the baseline engine
    walks it.  The exemption is regime-wide, as the baseline engine's is: one NaN in any node's
    initial exits or continuation turns the check off for every node of the regime.  Otherwise a
    non-finite score part or value at the initial fit comes from a learner's non-finite
    prediction (a treatment probability or a censoring hazard, which reach the slot weight, or a
    continuation hazard), and the walk would end on it with every standard error NaN.

    Parameters
    ----------
    initial : _PassResult
        The initial pass.
    regime : str
        The regime's label, for the message.

    Raises
    ------
    DataError
        When some node row's score part or value is not finite and no input is NaN.
    """
    if any(record.nan_input for record in initial.walks):
        return
    rows = sum(
        int(
            np.count_nonzero(~(np.isfinite(r.parts).all(axis=1) & np.isfinite(r.start).all(axis=1)))
        )
        for r in initial.walks
    )
    if rows:
        raise DataError(
            f"The initial fit of regime {regime!r} gives a non-finite score at {rows} node "
            "row(s) while no hazard jump or continuation hazard is NaN. A learner returned a "
            "non-finite prediction: check the predictions of the censoring hazard learner, the "
            "treatment learner and the continuation learner."
        )


def node_cutoff(cutoff: float, nodes: int) -> float:
    """Each node walk's cutoff :math:`s_n / N`, so the nodes' scores add up to at most :math:`s_n`.

    Parameters
    ----------
    cutoff : float
        :math:`s_n`.
    nodes : int
        The regime's nodes :math:`N`.

    Returns
    -------
    float
        The node cutoff.
    """
    return cutoff / nodes


# ------------------------------------------------------------------ regimes


@dataclass(frozen=True)
class _Regime:
    label: str
    level: Any = None
    rule: Callable[[Any], Any] | None = None


def _read_regimens(regimens: Any) -> list[_Regime]:
    """The regimes as static levels or declared rules; C7 for any other policy.

    A rule is a :class:`~cleverly.interventions.Rule` declared ``rule_kind="known"``, as
    everywhere in the package: a callable can close over an estimate, and no code can inspect
    a closure, so the declaration is the check. A bare callable carries no declaration and is
    refused with the package's undeclared-rule text.
    """
    from ..interventions import (
        Incremental,
        Intervention,
        ModifiedPolicy,
        RiskRatioTilt,
        Rule,
        Shift,
        Static,
        Stochastic,
    )
    from ..interventions.base import _RULE_DECLARATION, refuse_regime_densities

    if not isinstance(regimens, Mapping) or len(regimens) < 2:
        raise MethodConfigurationError(
            "regimens is a mapping of at least two labels to a static level or a rule, such as "
            "{'always': 1, 'never': 0}"
        )
    out = []
    for label, value in regimens.items():
        if isinstance(value, Static):
            out.append(_Regime(str(label), level=value.level))
        elif isinstance(value, Stochastic):
            raise policy_refusal("a known stochastic policy")
        elif isinstance(value, (Shift, ModifiedPolicy)):
            raise policy_refusal("a modified treatment policy")
        elif isinstance(value, (Incremental, RiskRatioTilt)):
            raise policy_refusal("an odds tilt")
        elif isinstance(value, Rule):
            # None or "estimated" raise the package's refusals; "known" passes.
            refuse_regime_densities((value,))
            out.append(_Regime(str(label), rule=value.rule))
        elif isinstance(value, Intervention):
            raise policy_refusal(f"a {type(value).__name__} intervention")
        elif callable(value):
            _RULE_DECLARATION.refuse(None)
        elif isinstance(value, (Mapping, list, tuple, np.ndarray)):
            raise policy_refusal("an intervention on the visit intensity or a policy object")
        else:
            out.append(_Regime(str(label), level=value))
    return out


def rule_frame(data: ContinuousLongitudinalData, visits: IntArray) -> Any:
    """The frame a rule reads at the given visits.

    Parameters
    ----------
    data : ContinuousLongitudinalData
        The container.
    visits : ndarray
        Visit positions.

    Returns
    -------
    pandas.DataFrame
        ``time``, ``visit``, the baseline and time-varying covariates by name, and
        ``previous_treatment`` (the treatment at the unit's previous visit, the regime's
        value when the unit followed it there; at baseline, ``None``).
    """
    import pandas as pd

    columns: dict[str, Any] = {
        "time": data.visit_time[visits],
        "visit": data.visit_index[visits],
    }
    for j, name in enumerate(data.baseline_names):
        columns[name] = data.baseline[data.unit[visits], j]
    for j, name in enumerate(data.time_varying_names):
        columns[name] = data.covariates[visits, j]
    previous = data.previous_treatment[visits].astype(object)
    previous[data.visit_index[visits] == 0] = None
    columns["previous_treatment"] = previous
    return pd.DataFrame(columns)


# ------------------------------------------------------------------ the estimator


class ContinuousLongitudinalTMLE:
    r"""TMLE of cause-specific risks under treatment regimes with a time-varying treatment.

    The registered study ``continuous-time-longitudinal`` measures the default cross-fitted fit
    at n = 1,000 with two causes, static regimes and a rule
    (:func:`~cleverly.survival.longitudinal_result.continuous_longitudinal_support`).

    Parameters
    ----------
    horizons : sequence of float
        The target times :math:`\tau_1 < \dots < \tau_K`.
    regimens : mapping of str to level, Static or Rule
        Each regime: a treatment level held at every decision visit, or a
        :class:`~cleverly.interventions.Rule` declared ``rule_kind="known"`` whose function
        takes a frame of the decision visits (``time``, ``visit``, the covariates by name and
        ``previous_treatment``) and returns a level per row. A bare callable carries no
        declaration and is refused, as elsewhere in the package.
    reference : str or None
        The comparison regime of the risk differences; ``None`` takes the first.
    causes : mapping of int to str, or None
        The label of each nonzero event code. Each regimen or comparison followed
        by the cause must give a unique name within its measure.
    cross_fit : bool
        Fit every nuisance out of fold, with folds drawn per unit.
    n_folds : int
        Cross-fitting folds.
    learner_folds : int
        Folds of each library's cross-validation, drawn per unit.
    hazard_library : sequence or None
        Learners for every cause's hazard; ``None`` takes three Cox models.  Each fits on the
        segment rows with ``entry=``, cut at the last target time: a segment that runs past it
        ends there with no event, for every hazard.
    visit_library : sequence or None
        Learners for the visit intensity; ``None`` takes the same three.
    censoring_library : sequence or None
        Learners for the censoring hazard; ``None`` takes the same three.  The fit stops
        short of the last target time: a censoring at it is no event of the fit.
    treatment_learner : classifier or None
        The treatment model at baseline and the decision visits; ``None`` selects among a
        main-terms and three L1 logistic models by cross-validated log loss, each on the
        treatment design with the first-visit indicator interacted with ``W``, ``L`` and
        ``s_k``, so baseline and visit decisions have their own coefficients.  A supplied
        classifier reads the design as it is.
    continuation_learner : regressor or None
        The regression of each bin's soft event fraction on the window, the visit time and the
        bin, with ``fit(X, y, sample_weight)`` and ``predict(X)``; ``None`` selects between a
        main-terms and an L1 logistic model on the soft labels.
    norm : {"covariance", "variance", "euclidean"}
        The metric of each node walk, held at the initial fit.
    g_bounds : "auto" or float
        The floor on :math:`\prod \pi \cdot S_c(u^-)`; ``"auto"`` is
        :math:`5 / (\sqrt n \log n)`.
    max_iter : int
        The cap on each node walk's accepted steps.
    step_size : float
        The first step of each node walk.
    tol : float or None
        :math:`s_n`, the bound on each target's :math:`|P_n D^*| / \hat\sigma`; ``None`` takes
        :math:`1 / (\sqrt n \log n)`.
    alpha : float
        Significance level.
    random_state : int or None
        Seed of the folds, the selections and the lasso members; ``None`` draws one.
    simultaneous : bool
        Add a sup-t band over every risk and risk difference.
    max_memory_bytes : int or None
        The memory budget; the fit refuses before any learner when its predicted peak with
        every node streamed exceeds it, and otherwise keeps as many of each node's row blocks
        between passes as fit (``None``: the smaller of 0.75 of the free memory and 2 GiB,
        never less than the streamed peak; the default refuses only when the streamed peak
        exceeds the free memory).  Results do not depend on it.
    n_jobs : int or None
        Threads that build and walk each node's row blocks; results do not depend on it.
    threads_per_fit : int or None, default=None
        Native threads each nuisance-model fit may use (its BLAS, OpenMP and torch pools), in
        this process and in every job ``n_jobs`` starts. ``None`` keeps the setting in force:
        :func:`cleverly.learners.set_thread_limit`, or an enclosing
        :func:`cleverly.learners.thread_limit` block.

    See Also
    --------
    cleverly.survival.ContinuousSurvivalTMLE : The risks under a treatment fixed at baseline.
    cleverly.survival.ContinuousLongitudinalResult : Each regime's risks and the record.

    Examples
    --------
    One row per interval between visits: a unit's first row starts at 0, a later row at a
    visit, where ``l`` is measured and ``a`` decided.

        >>> import numpy as np
        >>> import pandas as pd
        >>> from cleverly.survival import ContinuousLongitudinalTMLE, CoxHazard
        >>> rng = np.random.default_rng(0)
        >>> rows = []
        >>> for unit in range(300):
        ...     w, l, a = rng.integers(2), rng.integers(2), rng.integers(2)
        ...     start, visit = 0.0, rng.exponential(3.0)
        ...     end = rng.exponential(1 / (0.1 * np.exp(0.5 * l - 0.5 * a)))
        ...     if visit < min(end, 8.0):
        ...         rows.append((unit, 0.0, visit, 0, w, l, a))
        ...         l = rng.integers(2)
        ...         a = int(rng.random() < 0.3 + 0.4 * l)
        ...         start = visit
        ...         end = visit + rng.exponential(1 / (0.1 * np.exp(0.5 * l - 0.5 * a)))
        ...     rows.append((unit, start, min(end, 8.0), int(end < 8.0), w, l, a))
        >>> frame = pd.DataFrame(rows, columns=["id", "start", "stop", "event", "w", "l", "a"])
        >>> cox = [CoxHazard("main")]
        >>> fit = ContinuousLongitudinalTMLE(
        ...     [2.0, 6.0],
        ...     regimens={"always": 1, "never": 0},
        ...     reference="never",
        ...     cross_fit=False,
        ...     hazard_library=cox,
        ...     visit_library=cox,
        ...     censoring_library=cox,
        ...     random_state=0,
        ... ).fit(
        ...     frame,
        ...     id="id",
        ...     start="start",
        ...     stop="stop",
        ...     event="event",
        ...     treatment="a",
        ...     baseline=["w"],
        ...     time_varying=["l"],
        ... )
        >>> fit.arms
        ('never', 'always')
        >>> list(fit)[:2]
        ['risk_regimen[never @ t=2]', 'risk_regimen[never @ t=6]']
        >>> fit["risk_regimen[always @ t=2]"].support.label
        'experimental'
    """

    #: The targeting walk is priced apart from the learner slots, so every fit is cost-checked
    #: (:func:`cleverly._cost_check.check`).
    _cost_serial_work = True

    def __init__(
        self,
        horizons: Sequence[float],
        *,
        regimens: Mapping[str, Any],
        reference: str | None = None,
        causes: Mapping[int, str] | None = None,
        cross_fit: bool = True,
        n_folds: int = 10,
        learner_folds: int = 5,
        hazard_library: Sequence[Any] | None = None,
        visit_library: Sequence[Any] | None = None,
        censoring_library: Sequence[Any] | None = None,
        treatment_learner: Any = None,
        continuation_learner: Any = None,
        norm: Literal["covariance", "variance", "euclidean"] = "covariance",
        g_bounds: Literal["auto"] | float = "auto",
        max_iter: int = 500,
        step_size: float = 0.1,
        tol: float | None = None,
        alpha: float = 0.05,
        random_state: int | None = None,
        simultaneous: bool = False,
        max_memory_bytes: int | None = None,
        n_jobs: int | None = None,
        threads_per_fit: int | None = None,
    ) -> None:
        times = tuple(float(t) for t in horizons)
        if not times or any(not np.isfinite(t) or t <= 0 for t in times):
            raise MethodConfigurationError(
                "horizons are positive finite target times, at least one"
            )
        if any(b <= a for a, b in pairwise(times)):
            raise MethodConfigurationError("horizons are strictly increasing")
        if norm not in ("covariance", "variance", "euclidean"):
            raise MethodConfigurationError("norm is 'covariance', 'variance' or 'euclidean'")
        self.horizons = times
        self._regimens = _read_regimens(regimens)
        self.regimens = dict(regimens)
        labels = [r.label for r in self._regimens]
        seen: set[str] = set()
        for label in labels:
            if label in seen:
                raise MethodConfigurationError(
                    f"duplicate regime label {label!r}. Choose distinct labels after "
                    "conversion to strings."
                )
            seen.add(label)
        self.reference = labels[0] if reference is None else str(reference)
        if self.reference not in labels:
            raise MethodConfigurationError(
                f"reference {self.reference!r} is not one of the regimens {labels}"
            )
        self.causes = None if causes is None else {int(k): str(v) for k, v in causes.items()}
        self.cross_fit = bool(cross_fit)
        self.n_folds = int(n_folds)
        self.learner_folds = int(learner_folds)
        self.hazard_library = tuple(hazard_library) if hazard_library else default_library()
        self.visit_library = tuple(visit_library) if visit_library else default_library()
        self.censoring_library = (
            tuple(censoring_library) if censoring_library else default_library()
        )
        self.treatment_learner = treatment_learner
        self.continuation_learner = continuation_learner
        self.norm = norm
        self.g_bounds = g_bounds
        self.max_iter = int(max_iter)
        self.step_size = float(step_size)
        self.tol = tol
        self.alpha = float(alpha)
        self.random_state = random_state
        self.simultaneous = bool(simultaneous)
        self.max_memory_bytes = check_max_memory_bytes(max_memory_bytes)
        self.n_jobs = 1 if n_jobs is None else int(n_jobs)
        self.threads_per_fit = check_threads_per_fit(threads_per_fit)
        _user_learners_in_sample(self)

    def _default_nuisances_only(self) -> bool:
        """Whether every nuisance is a shipped finite learner (no user learner)."""
        shipped = (CoxHazard, StratifiedNelsonAalen)
        libraries = (*self.hazard_library, *self.visit_library, *self.censoring_library)
        return (
            all(isinstance(member, shipped) for member in libraries)
            and self.treatment_learner is None
            and self.continuation_learner is None
        )

    # ------------------------------------------------------------------ fit

    @fits_a_copy
    @records_fit
    @carries_threads
    @cost_checked()
    def fit(
        self,
        data: Any,
        *,
        id: str,
        start: str,
        stop: str,
        event: str,
        treatment: str,
        baseline: Sequence[str],
        time_varying: Sequence[str],
        decision: str | None = None,
        resolution: float | None = None,
        strict: bool = False,
    ) -> Any:
        """Fit the nuisances and target every regime's risks.

        Parameters
        ----------
        data : DataFrame
            The counting-process frame, one row per interval between visits
            (:meth:`ContinuousLongitudinalData.from_frame`).
        id : str
            The unit identifier.
        start : str
            The visit time that starts each row.
        stop : str
            The row's end.
        event : str
            The event code on a unit's last row, ``0`` for censored.
        treatment : str
            The treatment decided at each visit.
        baseline : sequence of str
            The baseline covariates.
        time_varying : sequence of str
            The covariates measured at each visit.
        decision : str or None
            A boolean (or 0/1) column of the visits where the treatment may change. A unit's
            first row is always one, so its mark may be missing.
        resolution : float or None
            Coarsen the times to the grid of this width before the fit
            (:meth:`ContinuousLongitudinalData.coarsen`): the fit then targets the risk of the
            process on that grid, and the target times must lie on it. ``None`` fits the times
            as recorded.
        strict : bool
            With ``resolution``, refuse a treatment that changes between visits inside one grid
            cell instead of warning.

        Returns
        -------
        ContinuousLongitudinalResult
            The targeted risks, their differences and the record.
        """
        container = ContinuousLongitudinalData.from_frame(
            data,
            id=id,
            start=start,
            stop=stop,
            event=event,
            treatment=treatment,
            baseline=baseline,
            time_varying=time_varying,
            causes=self.causes,
            decision=decision,
            resolution=resolution,
            strict=strict,
        )
        return self.fit_data(container)

    def _planned_fits(
        self,
        data: Any,
        *,
        id: str,
        start: str,
        stop: str,
        event: str,
        treatment: str,
        baseline: Sequence[str],
        time_varying: Sequence[str],
        decision: str | None = None,
        resolution: float | None = None,
        strict: bool = False,
    ) -> Any:
        """The model fits :meth:`fit` would make on the same arguments, counted unfitted.

        Builds :meth:`fit`'s container and runs every check before the first learner
        (``_Fit.plan``).
        """
        container = ContinuousLongitudinalData.from_frame(
            data,
            id=id,
            start=start,
            stop=stop,
            event=event,
            treatment=treatment,
            baseline=baseline,
            time_varying=time_varying,
            causes=self.causes,
            decision=decision,
            resolution=resolution,
            strict=strict,
        )
        return _Fit(self, container).plan()

    def planned_fits(
        self,
        data: Any,
        *,
        id: str,
        start: str,
        stop: str,
        event: str,
        treatment: str,
        baseline: Sequence[str],
        time_varying: Sequence[str],
        decision: str | None = None,
        resolution: float | None = None,
        strict: bool = False,
    ) -> Any:
        """Price the fit :meth:`fit` would make on the same arguments, before any learner.

        Runs every check :meth:`fit` runs before its first learner, including the memory
        refusal, and fits nothing.

        Parameters
        ----------
        data : pandas.DataFrame
            The counting-process rows, as :meth:`fit` takes them.
        id, start, stop, event, treatment : str
            The columns, as :meth:`fit` takes them.
        baseline, time_varying : sequence of str
            The covariate columns, as :meth:`fit` takes them.
        decision : str or None
            The decision-visit column, as :meth:`fit` takes it.
        resolution : float or None
            The grid width to coarsen the times to, as :meth:`fit` takes it.
        strict : bool
            Refuse a treatment change inside a grid cell, as :meth:`fit` takes it.

        Returns
        -------
        PlannedFits
            The model fits counted unfitted; ``serial_work`` prices the targeting walk,
            ``walk_frame()`` lists its cells by regime and node, and ``peak_bytes``
            holds the memory guard's predicted peak.
        """
        return self._planned_fits(
            data,
            id=id,
            start=start,
            stop=stop,
            event=event,
            treatment=treatment,
            baseline=baseline,
            time_varying=time_varying,
            decision=decision,
            resolution=resolution,
            strict=strict,
        )

    def _planned_fits_data(self, data: ContinuousLongitudinalData) -> Any:
        """The model fits and the walk :meth:`fit_data` would make on a container, unfitted."""
        return _Fit(self, data).plan()

    @carries_threads
    def refit(self, data: Any, *, random_state: int | None = None) -> Any:
        """Refuse: no adapter refits the node passes of this engine.

        Parameters
        ----------
        data : ContinuousLongitudinalData
            The rows a refit would fit.
        random_state : int or None
            The seed a refit would use.

        Returns
        -------
        ContinuousLongitudinalResult
            Never returned.

        Raises
        ------
        CapabilityError
            Always, as an ``implementation_gap`` on roadmap X105, the refusal of
            :func:`~cleverly.validation.refute` on this engine's fits.
        """
        from .._continuous_longitudinal_family import replay_refusal

        raise CapabilityError.from_refusal(replay_refusal("refit()"))

    @carries_threads
    def _planned_refit(
        self, data: Any, *, random_state: int | None = None, nominal: bool = False
    ) -> Any:
        """Refuse as :meth:`refit` does; :func:`cleverly._planned_fits.refit_plan` reads it."""
        from .._continuous_longitudinal_family import replay_refusal

        raise CapabilityError.from_refusal(replay_refusal("refit()"))

    @fits_a_copy
    @records_fit
    @cost_checked("_planned_fits_data")
    def fit_data(self, data: ContinuousLongitudinalData) -> Any:
        """Fit a :class:`ContinuousLongitudinalData` container.

        Parameters
        ----------
        data : ContinuousLongitudinalData
            The container.

        Returns
        -------
        ContinuousLongitudinalResult
            The targeted risks, their differences and the record.
        """
        return _Fit(self, data).run()

    def _resolved_seed(self) -> int:
        if self.random_state is not None:
            return int(self.random_state)
        note_fresh_entropy()
        return int(np.random.SeedSequence().generate_state(1)[0])

    def _copy(self, seed: int) -> ContinuousLongitudinalTMLE:
        estimator = copy.copy(self)
        estimator.random_state = seed
        return estimator


# ------------------------------------------------------------------ one fit


@dataclass
class _CapFits:
    """The nuisance fits of one visit cap: per outer fold, the models."""

    cap: int
    segments: Segments
    segment_of_visit: IntArray
    hazards: list[list[Any]]
    visit: list[Any]
    censoring: list[Any]
    p1: list[FloatArray]
    labels: IntArray
    records: dict[str, Any]


@dataclass
class _NodeSource:
    """What builds a block of a node's rows on the grid (X139 B2).

    Per row it holds the small inputs; per hazard, a :class:`~._longitudinal_stream.GridHazards`
    of the rows today's code predicted in one call (all rows on the slot design, and the
    non-followers on their observed design for the factual visit jump).  The grid-sized arrays
    of a block (exits, at-risk and event masks, slot weight, continuation) exist only while the
    block is built or kept.
    """

    fit: _Fit
    k: int
    has_visit: bool
    units: IntArray
    visits: IntArray
    slot_design: FloatArray
    model_index: IntArray
    entry: FloatArray
    stop: FloatArray
    exit_code: IntArray
    follow: np.ndarray
    factor: FloatArray
    unit_weight: FloatArray
    deaths: list[stream.GridHazards]
    visit: stream.GridHazards | None
    visit_observed: stream.GridHazards | None
    observed_position: IntArray
    censoring: stream.GridHazards
    bounds: list[tuple[int, int]]
    scheduled: np.ndarray | None = None

    @property
    def size(self) -> int:
        """The node's rows."""
        return int(self.units.size)

    def _events(self, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The block's at-risk mask, event masks (deaths, then the visit) and visits seen."""
        fit, grid = self.fit, self.fit.grid
        J, M = len(fit.codes), grid.size
        entry, stop, code = self.entry[lo:hi], self.stop[lo:hi], self.exit_code[lo:hi]
        at_risk = (grid[None, :] > entry[:, None]) & (grid[None, :] <= stop[:, None])
        events = np.zeros((J + int(self.has_visit), hi - lo, M), dtype=bool)
        position = np.searchsorted(grid, stop)
        inside = (position < M) & (stop <= grid[-1])
        for j, value in enumerate(fit.codes):
            hit = np.flatnonzero(inside & (code == value))
            events[j, hit, position[hit]] = True
        seen = np.zeros((hi - lo, M), dtype=bool)
        if self.has_visit:
            hit = np.flatnonzero(inside & (code == -1))
            seen[hit, position[hit]] = True
        return at_risk, events, seen

    def _factual(self, lo: int, hi: int) -> FloatArray:
        """The block's fitted visit jumps at each row's observed history."""
        assert self.visit is not None
        grid, entry = self.fit.grid, self.entry[lo:hi]
        factual = stream.jumps(self.visit.cumulative(lo, hi), grid, entry, closed=False)
        others = np.flatnonzero(~self.follow[lo:hi])
        if others.size:
            assert self.visit_observed is not None
            first = int(self.observed_position[lo + others[0]])
            cum = self.visit_observed.cumulative(first, first + others.size)
            factual[others] = stream.jumps(cum, grid, entry[others], closed=False)
        return factual

    def sweep(self, n_jobs: int) -> tuple[np.ndarray, np.ndarray, int, int, int]:
        """The node's cross-row terms, over every block: the scheduled visit times first.

        Parameters
        ----------
        n_jobs : int
            Threads over the blocks.

        Returns
        -------
        tuple
            The death-bounded and visit-bounded flags per row, the two floor counts, which the
            caller adds to the fit's once (never on a rebuild), and the rows whose initial
            survival has a deep cell (``_longitudinal_targeting.underflow_rows``).
        """
        M = self.fit.grid.size
        J = len(self.fit.codes)
        if self.has_visit:
            reach_any = np.zeros(M, dtype=bool)
            miss_any = np.zeros(M, dtype=bool)

            def reach(b: int) -> tuple[np.ndarray, np.ndarray]:
                lo, hi = self.bounds[b]
                at_risk, events, seen = self._events(lo, hi)
                exits_here = events[:J].any(axis=0) | seen
                return scheduled_parts(self._factual(lo, hi), at_risk, exits_here)

            def ored(b: int, found: tuple[np.ndarray, np.ndarray]) -> None:
                reach_any[...] |= found[0]
                miss_any[...] |= found[1]

            _chunked.for_blocks(len(self.bounds), reach, ored, n_jobs)
            self.scheduled = reach_any & ~miss_any
        death = np.zeros(self.size, dtype=bool)
        visit = np.zeros(self.size, dtype=bool)
        counts = [0, 0, 0]

        def flags(b: int) -> tuple[np.ndarray, np.ndarray, int, int, int]:
            lo, hi = self.bounds[b]
            built = self._grid_block(lo, hi)
            return built[3], built[4], built[5], built[6], targeting.underflow_rows(built[0])

        def commit(b: int, found: tuple[np.ndarray, np.ndarray, int, int, int]) -> None:
            lo, hi = self.bounds[b]
            death[lo:hi], visit[lo:hi] = found[0], found[1]
            counts[0] += found[2]
            counts[1] += found[3]
            counts[2] += found[4]

        _chunked.for_blocks(len(self.bounds), flags, commit, n_jobs)
        return death, visit, counts[0], counts[1], counts[2]

    def _grid_block(
        self, lo: int, hi: int
    ) -> tuple[FloatArray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, Any]:
        """Exits, at-risk, events, death/visit bounded flags, floor counts and the weight."""
        fit, grid = self.fit, self.fit.grid
        J, M = len(fit.codes), grid.size
        c = hi - lo
        entry = self.entry[lo:hi]
        E = J + int(self.has_visit)
        deaths = np.empty((J, c, M))
        for j in range(J):
            deaths[j] = stream.jumps(self.deaths[j].cumulative(lo, hi), grid, entry, closed=False)
        bounded = _chunked.bound_jumps(deaths[None])
        death_bounded = np.zeros(c, dtype=bool) if bounded is None else bounded[0].any(axis=-1)
        # The bound has scaled every finite combined jump of one or more below one, so only an
        # infinite one reaches one here.  Its later jumps read inf - inf = NaN, which the walk
        # would follow to a NaN fit, so it is refused (the sizing sweep reads every block first).
        with np.errstate(invalid="ignore"):
            infinite = bool(np.any(deaths.sum(axis=0) >= 1.0))
        exits = np.empty((E, c, M))
        exits[:J] = deaths
        at_risk, events, seen = self._events(lo, hi)
        visit_bounded = np.zeros(c, dtype=bool)
        if self.has_visit:
            assert self.visit is not None and self.scheduled is not None
            dV = stream.jumps(self.visit.cumulative(lo, hi), grid, entry, closed=False)
            # Read before the visit bound clips an infinite jump to one.
            infinite = infinite or bool(np.isinf(dV).any())
            # A visit jump of one is kept only where every row at risk whose factual jump
            # reaches one exits there (a scheduled visit); elsewhere it is bounded.
            over = dV >= 1.0
            keep = over & self.scheduled[None, :]
            clip = over & ~self.scheduled[None, :]
            dV = np.where(keep, 1.0, np.where(clip, 1.0 - _chunked.JUMP_BOUND, dV))
            visit_bounded = clip.any(axis=1)
            exits[J] = visit_exit(deaths, dV)
            events[J] = seen
        if infinite:
            raise DataError(
                "An initial hazard fit puts an infinite hazard jump at some time, so the "
                "product-limit survival is not defined there and no bound can keep a share of "
                "each exit. Check the cause and visit hazard learners' cumulative_hazard for "
                "overflow, or choose earlier target times."
            )
        del deaths
        # The slot weight: prod_{m<k} pi_m S_{c,m}, times pi(d | s_k), times S_c(u-) at the slot.
        dC = stream.jumps(self.censoring.cumulative(lo, hi), grid, entry, closed=True)
        retention = np.cumprod(1.0 - np.clip(dC, 0.0, 1.0), axis=1)
        before = censoring_before(retention)
        product = self.factor[lo:hi, None] * before
        floor = fit.floor
        weight = floored_weight(product, floor)
        weight[grid[None, :] <= entry[:, None]] = 0.0
        relevant = at_risk & self.follow[lo:hi, None]
        relevant_cells = int(np.count_nonzero(relevant))
        floored_cells = int(np.count_nonzero(relevant & (product < floor)))
        return (
            exits,
            at_risk,
            events,
            death_bounded,
            visit_bounded,
            relevant_cells,
            floored_cells,
            weight,
        )

    def build(
        self,
        b: int,
        continuation: Any,
        next_value: FloatArray,
    ) -> tuple[NodeProblem, NodeState]:
        """Block ``b``'s fixed inputs and initial fit, built afresh.

        Parameters
        ----------
        b : int
            The block.
        continuation : callable
            ``continuation(lo, hi)`` the initial continuation hazards of rows ``lo`` to ``hi``;
            not called at a node without a visit exit.
        next_value : ndarray
            Each row's value at the next node (the problem's ``next_value``), sliced to the
            block.

        Returns
        -------
        tuple
            The block's problem and its initial state.
        """
        fit = self.fit
        lo, hi = self.bounds[b]
        exits, at_risk, events, _, _, _, _, weight = self._grid_block(lo, hi)
        visit_at = np.full(hi - lo, -1, dtype=int)
        if self.has_visit:
            stop, code = self.stop[lo:hi], self.exit_code[lo:hi]
            visit_at = np.searchsorted(fit.grid[fit.visit_grid], stop)
            visit_at = np.where((code == -1) & (visit_at < fit.visit_grid.size), visit_at, -1)
        problem = NodeProblem(
            rows=self.units[lo:hi],
            unit_weight=self.unit_weight[lo:hi],
            total_weight=fit.total_weight,
            at_risk=at_risk,
            events=events,
            follow=self.follow[lo:hi],
            slot_weight=weight,
            cause=np.array([j for j, _ in fit.targets], dtype=int),
            tau=np.array([fit.tau_pos[q] for _, q in fit.targets], dtype=int),
            tau_bin=np.array([q for _, q in fit.targets], dtype=int),
            bin_of=fit.bin_of,
            n_bins=len(fit.est.horizons),
            visit_grid=fit.visit_grid if self.has_visit else np.empty(0, dtype=int),
            visit_at=visit_at,
            next_value=next_value[lo:hi],
        )
        lam = continuation(lo, hi) if self.has_visit else None
        return problem, NodeState(exits, lam)


@dataclass
class _NodeBase:
    """A node's inputs that no pass changes; its grid-sized arrays are built by blocks."""

    k: int
    visits: IntArray
    units: IntArray
    segment: IntArray
    slot: IntArray
    source: _NodeSource
    death_bounded: np.ndarray
    visit_bounded: np.ndarray
    underflow: int

    @property
    def unit_weight(self) -> FloatArray:
        """``(c,)`` each row's unit weight."""
        return self.source.unit_weight

    @property
    def follow(self) -> np.ndarray:
        """``(c,)`` whether each row follows the regime at this visit."""
        return self.source.follow


@dataclass
class _PassResult:
    walks: list[NodeWalk]
    bases: list[_NodeBase]
    continuation: list[Any]
    start: FloatArray


class _Fit:
    """One fit of :class:`ContinuousLongitudinalTMLE` to one container."""

    def __init__(self, estimator: ContinuousLongitudinalTMLE, data: ContinuousLongitudinalData):
        self.est = estimator
        self.data = data
        self.seed = estimator._resolved_seed()
        self.rng = np.random.default_rng(self.seed)
        # Blocks kept between a node's passes (None: all) and the walk's pass counts (X139 B2).
        # ``forced`` (a test seam) fixes the kept blocks; otherwise the memory check picks them.
        self.resident: int | None = None
        self.forced: tuple[int | None] | None = None
        self.predicted = 0
        self.passes = 0
        self.replayed = 0

    # .......................................................... inputs

    def _levels(self) -> None:
        data = self.data
        levels, kind = nuisance.check_levels(np.asarray(data.treatment))
        if kind == "continuous":
            raise policy_refusal("a continuous treatment")
        if kind == "levels":
            raise levels_refusal(len(levels))
        self.levels = levels
        index = {level: code for code, level in enumerate(levels)}
        self.coded = np.array([index[v] for v in np.asarray(data.treatment).tolist()], dtype=int)
        self.level_index = index

    def _causes(self) -> None:
        data = self.data
        codes = sorted(int(c) for c in np.unique(data.event) if c != 0)
        declared = self.est.causes if self.est.causes is not None else data.causes
        if declared is not None:
            missing = set(codes) - set(declared)
            if missing:
                raise DataError(f"event codes {sorted(missing)} are not named by causes")
            absent = sorted(int(k) for k in declared if int(k) not in codes)
            if absent:
                raise _gap(
                    f"The declared causes {[declared[k] for k in absent]} have no event in the "
                    "data, so their risks are zero by construction and have no interval."
                )
            self.causes = {int(k): str(v) for k, v in sorted(declared.items())}
        else:
            self.causes = {1: "1"} if codes == [1] else {c: str(c) for c in codes}
        self.codes = list(self.causes)

    def _regime_values(self) -> None:
        """Each regime's coded level at every visit, and who follows it."""
        data = self.data
        V = data.visit_time.size
        decision = np.asarray(data.decision, dtype=bool)
        self.values: list[IntArray] = []
        self.followed: list[np.ndarray] = []
        heads = data.visit_index == 0
        unit_start = np.flatnonzero(heads)
        for regime in self.est._regimens:
            out = np.full(V, -1, dtype=int)
            if regime.rule is None:
                if regime.level not in self.level_index:
                    raise DataError(
                        f"regime {regime.label!r} sets the treatment to {regime.level!r}, which "
                        f"is not one of its levels {self.levels}"
                    )
                out[:] = self.level_index[regime.level]
            else:
                at = np.flatnonzero(decision)
                given = np.asarray(regime.rule(rule_frame(data, at)), dtype=object).reshape(-1)
                if given.size != at.size:
                    raise DataError(
                        f"rule {regime.label!r} returned {given.size} values for {at.size} visits"
                    )
                bad = [
                    value
                    for value in given.tolist()
                    if value is None
                    or (isinstance(value, float) and np.isnan(value))
                    or value not in self.level_index
                ]
                if bad:
                    raise DataError(
                        f"rule {regime.label!r} returned {bad[0]!r} at {len(bad)} visits; it "
                        f"must return one of the treatment levels {self.levels}."
                    )
                out[at] = [self.level_index[v] for v in given.tolist()]
                # Between decision visits the regime's value is its value at the last one.
                position = np.where(decision, np.arange(V), 0)
                position = np.maximum.accumulate(position)
                out = out[position]
            follow = self.coded == out
            # Followed through each visit: no departure at this or an earlier visit.
            departed = np.cumsum(~follow)
            base = np.repeat(
                departed[unit_start] - (~follow[unit_start]).astype(int),
                np.diff(np.r_[unit_start, V]),
            )
            self.values.append(out)
            self.followed.append(departed - base == 0)

    def _checks(self) -> None:
        """C11 and C12 on the units following each regime at baseline."""
        data = self.data
        first = data.first_visit
        tau0, last = self.est.horizons[0], self.est.horizons[-1]
        for r, regime in enumerate(self.est._regimens):
            follow = self.followed[r][first]
            T, D = data.time[follow], data.event[follow]
            for code, label in self.causes.items():
                times = T[code == D]
                if times.size == 0 or times.min() > tau0:
                    raise DataError(
                        f"The units following regime {regime.label!r} at baseline have no event "
                        f"of cause {label!r} at or before the first target time {_t(tau0)}, so "
                        "that risk's influence curve is zero and its interval undefined. Choose "
                        "a later first target time."
                    )
            followed = float(T.max()) if T.size else 0.0
            if followed < last:
                raise DataError(
                    f"The units following regime {regime.label!r} at baseline are followed only "
                    f"to {_t(followed)}, before the last target time {_t(last)}, so its risk "
                    "there would be an extrapolation of the hazard model with no data behind "
                    "it. Choose target times within every regime's follow-up."
                )

    def _caps(self) -> None:
        data = self.data
        last = self.est.horizons[-1]
        self.caps: list[int] = []
        for r, regime in enumerate(self.est._regimens):
            cap, fold, count = nuisance.visit_cap(
                data, self.followed[r], self.folds, last, self.est.cross_fit
            )
            visits_any = np.any((data.visit_index > 0) & (data.visit_time < last))
            if cap < 1 and visits_any and count >= 0 and fold >= 0:
                raise DataError(
                    f"regime {regime.label!r}: training fold {fold} holds {count} units that "
                    f"follow it at baseline and visit before {_t(last)}, fewer than "
                    f"{nuisance.VISIT_CAP_MIN_FOLLOWERS}, so no visit after baseline can be "
                    "modelled. Use fewer folds, more units or an earlier last target time."
                )
            self.caps.append(int(cap))

    # .......................................................... nuisances

    def _inner(self, units: np.ndarray) -> IntArray:
        """Inner selection labels per unit for the training units ``units``, drawn now."""
        labels = np.full(self.data.n, -1, dtype=int)
        labels[units] = nuisance.unit_folds(
            self.data.event[units], self.est.learner_folds, self.rng
        )
        return labels

    def _fit_cap(self, cap: int) -> _CapFits:
        est, data = self.est, self.data
        last = est.horizons[-1]
        seg = nuisance.segments(data, cap, last)
        # The segment design's rows are built as the hazard fits read them (X171-F8).
        X = nuisance.DesignRows(data, self.coded, seg.visit)
        delta = nuisance.shift(data)
        # Follow-up after the last target time is not read, so every nuisance is fitted on the
        # window up to it: a segment that runs past it ends there with no event. Read through,
        # an administrative end after it would enter the censoring fit as a mass of censorings
        # at one time and bend a proportional hazards fit on the window.
        beyond = seg.stop > last
        stop = np.where(beyond, last, seg.stop)
        exit_code = np.where(beyond, _NO_EXIT, seg.exit)
        censored = (exit_code == 0) & (stop < last)
        seed = self.seed
        hazard_library = tuple(seed_unset(m, seed) for m in est.hazard_library)
        visit_library = tuple(seed_unset(m, seed) for m in est.visit_library)
        censoring_library = tuple(seed_unset(m, seed) for m in est.censoring_library)
        segment_of_visit = np.full(data.visit_time.size, -1, dtype=int)
        segment_of_visit[seg.visit] = np.arange(seg.size)
        # Treatment rows: the decision visits of the segments.
        decide = np.zeros(data.visit_time.size, dtype=bool)
        decide[seg.visit] = True
        decide &= np.asarray(data.decision, dtype=bool)
        weight = data._weight
        row_weight = None if weight is None else weight[seg.unit]
        visit_weight = None if weight is None else weight[data.unit]
        has_visit = cap > 0
        visit_rows = seg.k < cap
        stop_v = np.where(exit_code > 0, stop - delta, stop)
        stop_c = np.where((exit_code != 0) & (exit_code != _NO_EXIT), stop - delta, stop)
        labels = np.unique(self.folds) if est.cross_fit else np.array([0])
        hazards, visits, censors, p1s = [], [], [], []
        records: dict[str, Any] = {
            "hazard_columns": hazard_columns(est.hazard_library, X.shape[1] - 1),
            "censoring_columns": hazard_columns(est.censoring_library, X.shape[1] - 1),
        }
        # The hazards of every fold are fitted first, reading the rows of the segment design in
        # place, so the design is freed before the treatment fits build theirs (X171-F8). The
        # inner labels are drawn in the same order as fold by fold.
        inners = []
        for position, fold in enumerate(labels):
            train_units = self.folds != fold if est.cross_fit else np.ones(data.n, dtype=bool)
            inner = self._inner(np.flatnonzero(train_units))
            inners.append((train_units, inner))
            train = by_unit(train_units, seg.unit)
            train_rows = np.flatnonzero(train)
            inner_rows = by_unit(inner, seg.unit)
            fold_hazards = []
            for code in self.codes:
                selection = nuisance.fit_hazard(
                    hazard_library,
                    X,
                    stop[train],
                    (exit_code[train] == code).astype(float),
                    seg.entry[train],
                    inner_rows[train],
                    None if row_weight is None else row_weight[train],
                    rows=train_rows,
                )
                fold_hazards.append(selection.model)
                if position == 0:
                    records.setdefault("hazards", []).append(selection)
            hazards.append(fold_hazards)
            if has_visit:
                rows = train & visit_rows
                selection = nuisance.fit_hazard(
                    visit_library,
                    X,
                    stop_v[rows],
                    (exit_code[rows] == -1).astype(float),
                    seg.entry[rows],
                    inner_rows[rows],
                    None if row_weight is None else row_weight[rows],
                    rows=np.flatnonzero(rows),
                )
                visits.append(selection.model)
                if position == 0:
                    records["visit"] = selection
            else:
                visits.append(None)
            selection = nuisance.fit_hazard(
                censoring_library,
                X,
                stop_c[train],
                censored[train].astype(float),
                seg.entry[train] - delta,
                inner_rows[train],
                None if row_weight is None else row_weight[train],
                rows=train_rows,
            )
            censors.append(selection.model)
            if position == 0:
                records["censoring"] = selection
        del X
        predict = np.zeros(data.visit_time.size, dtype=bool)
        predict[seg.visit] = True

        def window(visits: IntArray, interacted: bool) -> FloatArray:
            return nuisance.treatment_rows(data, self.coded, visits, interacted)

        for position, (train_units, inner) in enumerate(inners):
            train_visits = decide & by_unit(train_units, data.unit)
            p1 = np.full(data.visit_time.size, np.nan)
            values, chosen = nuisance.fit_treatment(
                est.treatment_learner,
                window,
                self.coded,
                train_visits,
                predict,
                by_unit(inner, data.unit)[train_visits],
                seed,
                visit_weight,
                data.visit_index == 0,
            )
            p1[predict] = values
            p1s.append(p1)
            if position == 0:
                records["propensity"] = chosen
        records["decide"] = decide
        return _CapFits(cap, seg, segment_of_visit, hazards, visits, censors, p1s, labels, records)

    # .......................................................... nodes

    def _model_index(self, fits: _CapFits, units: IntArray, fixed: int | None) -> IntArray:
        if fixed is not None:
            return np.full(units.size, fixed, dtype=int)
        if not self.est.cross_fit:
            return np.zeros(units.size, dtype=int)
        return np.searchsorted(fits.labels, self.folds[units])

    def _prefix(
        self, fits: _CapFits, r: int, units_mask: np.ndarray, fixed: int | None
    ) -> FloatArray:
        """``(V,)`` :math:`\\prod_{m<k} \\pi_m S_{c,m}` at each visit, on the observed history."""
        data, seg = self.data, fits.segments
        V = data.visit_time.size
        prefix = np.full(V, np.nan)
        rows = np.flatnonzero(units_mask[seg.unit])
        units = seg.unit[rows]
        index = self._model_index(fits, units, fixed)
        X = nuisance.design(data, self.coded, seg.visit[rows])
        end = np.where(seg.next_visit[rows] >= 0, seg.stop[rows], np.inf)
        retained = stream.retained(fits.censoring, index, X, self.grid, seg.entry[rows], end)
        visits = seg.visit[rows]
        decision = np.asarray(data.decision, dtype=bool)[visits]
        p1 = np.array([fits.p1[i][v] for i, v in zip(index, visits, strict=True)])
        observed = self.coded[visits]
        pi = np.where(decision, np.where(observed == 1, p1, 1.0 - p1), 1.0)
        factor = pi * retained
        # Visits of a unit are contiguous, so the prefix of visit k is the product before it.
        order = np.argsort(visits, kind="stable")
        visits, factor, units = visits[order], factor[order], units[order]
        running = 1.0
        for i in range(visits.size):
            if data.visit_index[visits[i]] == 0:
                running = 1.0
            prefix[visits[i]] = running
            running = running * factor[i]
        return prefix

    def _node_base(
        self,
        fits: _CapFits,
        r: int,
        k: int,
        units_mask: np.ndarray,
        fixed: int | None,
        prefix: FloatArray,
    ) -> _NodeBase | None:
        est, data, seg = self.est, self.data, fits.segments
        cap = fits.cap
        J = len(self.codes)
        candidates = np.flatnonzero(fits.segment_of_visit >= 0)
        at_k = candidates[data.visit_index[candidates] == k]
        at_k = at_k[units_mask[data.unit[at_k]]]
        if k > 0:
            at_k = at_k[self.followed[r][at_k - 1]]
        if at_k.size == 0:
            return None
        units = data.unit[at_k]
        rows = fits.segment_of_visit[at_k]
        slot = self.values[r][at_k]
        index = self._model_index(fits, units, fixed)
        X_slot = nuisance.design(data, self.coded, at_k, slot=slot)
        c, M = at_k.size, self.grid.size
        has_visit = k < cap
        E = J + int(has_visit)
        follow = self.coded[at_k] == slot
        grid = self.grid
        deaths = [
            stream.GridHazards([h[j] for h in fits.hazards], index, X_slot, grid) for j in range(J)
        ]
        visit = visit_observed = None
        observed_position = np.cumsum(~follow) - 1
        if has_visit:
            visit = stream.GridHazards(fits.visit, index, X_slot, grid)
            others = np.flatnonzero(~follow)
            if others.size:
                X_obs = nuisance.design(data, self.coded, at_k[others])
                visit_observed = stream.GridHazards(fits.visit, index[others], X_obs, grid)
        censoring = stream.GridHazards(fits.censoring, index, X_slot, grid)
        decision = np.asarray(data.decision, dtype=bool)[at_k]
        p1 = np.array([fits.p1[i][v] for i, v in zip(index, at_k, strict=True)])
        pi = np.where(decision, np.where(slot == 1, p1, 1.0 - p1), 1.0)
        unit_weight = np.ones(c) if data._weight is None else data._weight[units]
        P = len(self.targets)
        shape = (J, self.visit_grid.size, len(est.horizons)) if has_visit else None
        source = _NodeSource(
            fit=self,
            k=k,
            has_visit=has_visit,
            units=units,
            visits=at_k,
            slot_design=X_slot,
            model_index=index,
            entry=seg.entry[rows],
            stop=seg.stop[rows],
            exit_code=seg.exit[rows],
            follow=follow,
            factor=prefix[at_k] * pi,
            unit_weight=unit_weight,
            deaths=deaths,
            visit=visit,
            visit_observed=visit_observed,
            observed_position=observed_position,
            censoring=censoring,
            bounds=targeting.node_bounds(c, P, E, M, shape),
        )
        death_bounded, visit_bounded, relevant, floored, underflow = source.sweep(est.n_jobs)
        self.floor_cells[0] += relevant
        self.floor_cells[1] += floored
        return _NodeBase(
            k, at_k, units, rows, slot, source, death_bounded, visit_bounded, underflow
        )

    def _continuation_block(
        self, fits: _CapFits, base: _NodeBase, model: Any, lo: int, hi: int
    ) -> FloatArray:
        """``(J, hi - lo, U, B)`` the bin hazards of rows ``lo:hi`` at every visit-grid time."""
        data = self.data
        J, U, B = len(self.codes), self.visit_grid.size, len(self.est.horizons)
        X = base.source.slot_design[lo:hi]
        u = self.grid[self.visit_grid]
        out = np.zeros((J, hi - lo, U, B))
        entry = data.visit_time[base.visits[lo:hi]]
        models = model if isinstance(model, list) else None
        index = (
            self._model_index(fits, base.units[lo:hi], None)
            if models is not None
            else np.zeros(hi - lo, dtype=int)
        )
        for m in np.unique(index):
            rows = np.flatnonzero(index == m)
            source = models[m] if models is not None else model
            out[:, rows] = source.grid_hazards(X[rows], u)
        # No reader uses these cells (the visit exit and slot weight are zero at or before
        # entry); zeroing them keeps a user learner's non-finite prediction out of the walk.
        out[:, (u[None, :] <= entry[:, None])] = 0.0
        return out

    def _fit_continuation(
        self, base_next: _NodeBase, labels: FloatArray, base: _NodeBase
    ) -> ContinuationModel:
        """Fit node ``k``'s continuation on node ``k + 1``'s rows and soft outcomes."""
        data = self.data
        previous = base_next.visits - 1
        X = nuisance.design(data, self.coded, previous)
        u = data.visit_time[base_next.visits]
        weight = base_next.unit_weight
        return ContinuationModel.fit(
            self.est.continuation_learner,
            X,
            u,
            labels,
            weight,
            np.asarray(self.est.horizons),
            self.continuation_folds[base_next.units],
            self.seed,
        )

    def _pass(
        self,
        fits: _CapFits,
        r: int,
        units_mask: np.ndarray,
        fixed: int | None,
        continuation: Literal["fit"] | list[list[Any]],
        walk: bool,
        sigma: FloatArray | None = None,
        covariance: FloatArray | None = None,
        cutoff: float = 0.0,
        bases: list[_NodeBase | None] | None = None,
    ) -> _PassResult:
        """One backward pass of regime ``r`` over the units ``units_mask``."""
        est = self.est
        cap = fits.cap
        if bases is None:
            prefix = self._prefix(fits, r, units_mask, fixed)
            bases = [self._node_base(fits, r, k, units_mask, fixed, prefix) for k in range(cap + 1)]
        P = len(self.targets)
        J, U, B = len(self.codes), self.visit_grid.size, len(est.horizons)
        walks: list[NodeWalk | None] = [None] * (cap + 1)
        models: list[Any] = [None] * (cap + 1)
        following: _NodeBase | None = None
        soft: FloatArray | None = None
        following_start: FloatArray | None = None
        for k in range(cap, -1, -1):
            base = bases[k]
            if base is None:
                following, soft, following_start = None, None, None
                continue
            source = base.source
            c = source.size
            lam: Callable[[int, int], FloatArray] | None = None
            next_value = np.zeros((c, P))
            if source.has_visit:
                if following is None or soft is None:
                    # No row reached the next visit: the visit exit has no continuation.
                    def lam(lo: int, hi: int) -> FloatArray:
                        return np.zeros((J, hi - lo, U, B))
                else:
                    model: Any
                    if continuation == "fit":
                        model = self._fit_continuation(following, soft, base)
                        models[k] = model
                    else:
                        model = continuation[k]
                    lam = partial(self._continuation_block, fits, base, model)
                # Z_{k+1} at each follower's observed next visit.
                if following is not None and following_start is not None:
                    where = {int(v): i for i, v in enumerate(following.visits)}
                    nexts = fits.segments.next_visit[base.segment]
                    for i, v in enumerate(nexts):
                        j = where.get(int(v))
                        if j is not None and base.follow[i]:
                            next_value[i] = following_start[j]
            blocks = stream.NodeBlocks(
                bounds=source.bounds,
                build=partial(source.build, continuation=lam, next_value=next_value),
                unit_weight=source.unit_weight,
                total_weight=self.total_weight,
                n_targets=P,
                n_bins=B,
                causes=J,
            )
            record = stream.walk_blocks(
                blocks,
                resident=self.resident,
                sigma=np.ones(P) if sigma is None else sigma,
                covariance=np.eye(P) if covariance is None else covariance,
                cutoff=cutoff,
                norm=est.norm,
                step=est.step_size,
                max_steps=est.max_iter,
                walk=walk,
                n_jobs=est.n_jobs,
            )
            self.passes += record.passes
            self.replayed += record.replayed
            walks[k] = record.walk
            soft = record.soft
            following, following_start = base, record.walk.start
        start = np.zeros((self.data.n, P))
        base0 = bases[0]
        walk0 = walks[0]
        assert base0 is not None and walk0 is not None
        start[base0.units] = walk0.start
        return _PassResult(
            [w for w in walks if w is not None],
            [b for b in bases if b is not None],
            models,
            start,
        )

    # .......................................................... run

    def _influence(self, result: _PassResult) -> tuple[FloatArray, FloatArray, list[FloatArray]]:
        n = self.data.n
        weight = self.unit_weights
        psi = (weight @ result.start) / self.total_weight
        curve = result.start - psi
        scores = []
        for base, record in zip(result.bases, result.walks, strict=True):
            np.add.at(curve, base.units, record.parts)
            scores.append((base.unit_weight @ record.parts) / self.total_weight)
        del n
        return psi, curve, scores

    def _on_grid(self) -> None:
        """Refuse a target time off the grid of coarsened data, naming the nearest grid times."""
        from ._longitudinal_data import GRID_TOL

        h = self.data.resolution
        if h is None:
            return
        for tau in self.est.horizons:
            steps = tau / h
            if abs(steps - round(steps)) > GRID_TOL * max(1.0, abs(steps)):
                below, above = np.floor(steps) * h, np.ceil(steps) * h
                raise MethodConfigurationError(
                    f"the target time {tau:g} is not on the grid of width {h:g} the data were "
                    f"coarsened to; the nearest grid times are {below:g} and {above:g}"
                )

    def _preflight(self) -> None:
        """Every check before the first learner, which :meth:`run` and :meth:`plan` share.

        The treatment levels, the causes, the outer folds (the fit's first draw), each
        regime's followers, refusals C11 and C12, and the visit caps.
        """
        est, data = self.est, self.data
        self._on_grid()
        self._levels()
        self._causes()
        arms = (est.reference, *(r.label for r in est._regimens if r.label != est.reference))
        _check_survival_names(arms, tuple(self.causes.values()), est.horizons)
        n = data.n
        self.unit_weights = np.ones(n) if data._weight is None else data._weight
        self.total_weight = float(self.unit_weights.sum())
        if est.cross_fit:
            self.folds = nuisance.unit_folds(data.event, est.n_folds, self.rng)
        else:
            self.folds = np.zeros(n, dtype=int)
        self._regime_values()
        self._checks()
        self._caps()

    def plan(self) -> Any:
        """The model fits :meth:`run` would make, counted without fitting.

        Runs :meth:`_preflight`, then counts per visit cap and outer fold each cause's hazard,
        the visit intensity (for a cap of one or more) and the censoring hazard, each chosen
        from its library over the inner folds (``M * V`` fits and the winner's refit, one fit
        for a library of one), and the treatment model (the user's learner, or the selection
        over the four default logistic models, ``4 * V + 1`` fits). Per regime, training pass
        and node before its cap it counts each cause's continuation: the user's learner, or
        the main-terms and lasso soft logistic models over the continuation folds and the
        winner's refit, ``2 * V + 1`` fits. A cross-fitted fit trains one pass per outer fold;
        an in-sample fit fits the continuation in its initial and its targeted pass.

        Every row is an upper bound: a selection runs on fewer inner folds when few training
        units have events, a model whose training rows hold one outcome is not fitted, and a
        node no unit reaches fits no continuation.

        Returns
        -------
        PlannedFits
            The record.
        """
        from .._planned_fits import Count, PlanBuilder, count_learner
        from .._summary._learners import learner_name
        from .engine import _logistic_candidates

        self._preflight()
        est = self.est
        seed = self.seed
        inner = int(est.learner_folds)
        why = (
            "counted at the nominal inner folds; a selection runs on fewer when few training "
            "units have events, and a model whose training rows hold one outcome is not fitted"
        )

        def selection(library: tuple[Any, ...]) -> Count:
            count = Count(fits=1)
            if len(library) == 1:
                count.candidates[type(library[0]).__name__] += 1
                return count
            for member in library:
                count.candidates[type(member).__name__] += inner
            # The refit of the winner, whose name is known only after the selection.
            count.candidates[type(library[0]).__name__] += 1
            return count

        libraries = {
            name: tuple(seed_unset(member, seed) for member in getattr(est, name))
            for name in ("hazard_library", "visit_library", "censoring_library")
        }
        names = {
            name: ", ".join(learner_name(member) for member in library)
            for name, library in libraries.items()
        }
        builder = PlanBuilder()
        labels = np.unique(self.folds) if est.cross_fit else np.array([0])
        for cap in sorted(set(self.caps)):
            for _ in labels:
                for _ in self.codes:
                    builder.add(
                        "hazard_library",
                        "cause-specific hazard selection, per cause, visit cap and fold",
                        names["hazard_library"],
                        selection(libraries["hazard_library"]),
                        upper=why,
                    )
                if cap > 0:
                    builder.add(
                        "visit_library",
                        "visit intensity selection, per visit cap and fold",
                        names["visit_library"],
                        selection(libraries["visit_library"]),
                        upper=why,
                    )
                builder.add(
                    "censoring_library",
                    "censoring hazard selection, per visit cap and fold",
                    names["censoring_library"],
                    selection(libraries["censoring_library"]),
                    upper=why,
                )
                if est.treatment_learner is not None:
                    builder.add(
                        "treatment_learner",
                        "treatment model, per visit cap and fold",
                        learner_name(est.treatment_learner),
                        count_learner(seed_unset(est.treatment_learner, seed), None),
                        upper=why,
                    )
                    continue
                candidates = _logistic_candidates(seed)
                count = Count(fits=1)
                for _, candidate in candidates:
                    count.candidates.update(count_learner(candidate, None).scaled(inner).candidates)
                count.candidates.update(count_learner(candidates[0][1], None).candidates)
                builder.add(
                    "treatment_learner",
                    "treatment model selection over the default logistic models, per visit cap "
                    "and fold",
                    "default logistic selection",
                    count,
                    upper=why,
                )
        passes = labels.size if est.cross_fit else 2
        folds = max(2, inner)
        for r in range(len(est._regimens)):
            for _ in range(passes * self.caps[r] * len(self.codes)):
                if est.continuation_learner is not None:
                    count = count_learner(seed_unset(est.continuation_learner, seed), None)
                    learner = learner_name(est.continuation_learner)
                else:
                    count = Count(fits=1)
                    count.candidates["LogisticRegression"] += 2 * folds + 1
                    learner = "main-terms and lasso soft logistic selection"
                builder.add(
                    "continuation_learner",
                    "continuation of each cause, per regime, training pass and node before the cap",
                    learner,
                    count,
                    upper=why + "; a node no unit reaches fits no continuation",
                )
        builder.multiply("regimes", len(est._regimens))
        record = builder.build("realized" if est.random_state is not None else "one draw")
        # The grid, the memory check and the walk's price: the same step the fit takes.
        self._layout()
        walk = tuple(self._walk_rows())
        return replace(
            record,
            serial_work=(self._walk_work(walk, record),),
            walk=walk,
            peak_bytes=int(self.predicted),
        )

    def _walk_work(self, walk: tuple[_walk_cost.WalkRow, ...], record: Any) -> Any:
        """The targeting walk as priced serial work, with the cheaper options it names."""
        from .._cost_check import _jobs, best_wall_hours, fit_cores
        from .._planned_fits import SerialWork
        from ..learners._cost import duration_text

        est = self.est
        cores = fit_cores(est)
        speed = _walk_cost.speedup(_jobs(est, cores))
        point = sum(row.core_seconds[0] for row in walk)
        core = (
            point,
            sum(row.core_seconds[1] for row in walk),
            sum(row.core_seconds[2] for row in walk),
        )
        cells = [
            sum(row.cells for row in walk if row.regime == regime.label) for regime in est._regimens
        ]
        M = int(self.grid.size)
        extrapolated = (
            " (extrapolated past the calibrated cells)"
            if max(cells, default=0) > _walk_cost.CALIBRATED_CELLS
            else ""
        )
        share = min((row.kept_share for row in walk), default=1.0)
        kept = (
            "every node walked whole"
            if self.resident is None
            else f"at least {100.0 * share:.0f}% of each node's blocks kept between passes"
        )
        why = (
            f"It walks {M:,} grid times, {' and '.join(f'{c:,}' for c in cells)} walked cells "
            f"by regime (node rows times grid times){extrapolated}, with {kept}; the predicted "
            f"peak memory is {self.predicted / 2**30:.2f} GiB."
        )
        learners = best_wall_hours(record, est, cores, serial=False)
        options = []
        resolution = self.data.resolution
        offers = [
            h
            for h in _walk_cost.RESOLUTIONS
            if (resolution is None or h > float(resolution) + _walk_cost.TOLERANCE)
            and _walk_cost.on_grid(est.horizons, h)
        ]
        chosen = None
        for h in offers:
            times = _walk_cost.grid_on(self.grid, h)
            if times >= M:
                continue
            seconds = sum(row.core_seconds[0] for row in self._walk_rows(times)) / speed
            chosen = (h, times, seconds)
            if seconds / 3600.0 + learners <= 1.0:
                break
        if chosen is not None:
            h, times, seconds = chosen
            options.append(
                f"Coarsening the times to a grid of width {h:g} "
                f"(resolution= on fit, or ContinuousLongitudinalData.coarsen) walks "
                f"{times:,} grid times instead, a walk of {duration_text(seconds / 3600.0)} "
                "on these settings; it changes the estimand to the risk of the process on that "
                "grid."
            )
        options.append("Fewer or earlier target times shorten the walk where they shrink the grid.")
        options.append(
            "n_jobs=4 ran the walk about "
            f"{_walk_cost.speedup(4):.1f} times faster than one thread in calibration."
        )
        return SerialWork(
            name="the targeting walk",
            core_seconds=core,
            why=why,
            speedup=speed,
            options=" ".join(options),
        )

    def _layout(self) -> None:
        """The grid, the node rows and the memory step, which :meth:`run` and :meth:`plan`
        share: everything the walk's cost and the memory check read, before any learner.

        Sets ``grid``, ``tau_pos``, ``bin_of``, ``visit_grid``, ``targets``, ``floor``,
        ``floor_cells``, ``node_rows``, ``visits_kept``, ``memory``, ``resident`` and
        ``predicted``, and raises the memory refusal (:func:`check_longitudinal_memory`).
        """
        est, data = self.est, self.data
        n = data.n
        last = est.horizons[-1]
        visits_kept = nuisance.kept_visits(data, last)
        self.visits_kept = visits_kept
        times = np.concatenate(
            [
                data.time[data.time <= last],
                data.visit_time[visits_kept & (data.visit_index > 0)],
                np.asarray(est.horizons),
            ]
        )
        self.grid = np.unique(times)
        self.tau_pos = np.searchsorted(self.grid, est.horizons)
        self.bin_of = np.searchsorted(np.asarray(est.horizons), self.grid, side="left")
        later = visits_kept & (data.visit_index > 0)
        self.visit_grid = np.searchsorted(self.grid, np.unique(data.visit_time[later]))
        self.targets = [(j, q) for j in range(len(self.codes)) for q in range(len(est.horizons))]
        self.floor = (
            float(5.0 / (np.sqrt(n) * np.log(n))) if est.g_bounds == "auto" else float(est.g_bounds)
        )
        self.floor_cells = [0, 0]
        node_rows = [
            int(np.count_nonzero(data.visit_index == k)) for k in range(max(self.caps) + 1)
        ]
        self.node_rows = node_rows
        covariates = nuisance.design(data, self.coded, np.arange(1)).shape[1]
        libraries = (*est.hazard_library, *est.visit_library, *est.censoring_library)
        memory = longitudinal_memory(
            node_rows=node_rows,
            times=self.grid.size,
            causes=len(self.codes),
            visit_times=self.visit_grid.size,
            targets=len(self.targets),
            bins=len(est.horizons),
            units=n * len(est._regimens),
            covariates=covariates,
            block_cells=targeting.NODE_CELLS,
            jobs=est.n_jobs,
            segment_rows=int(sum(node_rows)),
            visits=int(data.visit_time.size),
            design_width=design_width(libraries, covariates),
            generic_continuation=est.continuation_learner is not None,
            stratified=any(isinstance(m, StratifiedNelsonAalen) for m in libraries),
            regimes=len(est._regimens),
            step_pairs=self._segment_cells(visits_kept),
            folds=est.n_folds if est.cross_fit else 1,
        )
        self.memory = memory
        check_longitudinal_memory(memory.streamed, est.max_memory_bytes)
        self.resident, self.predicted = memory.resident(est.max_memory_bytes)
        if self.forced is not None:
            self.resident = self.forced[0]

    def _kept_share(self, rows: int) -> float:
        """The share of a node's blocks the walk keeps between passes (1 for a whole walk).

        Every node keeps its first ``resident`` blocks; a node of ``rows`` rows has about
        ``rows / largest`` of the largest node's blocks.
        """
        if self.resident is None:
            return 1.0
        largest = max(max(self.node_rows), 1)
        blocks = max(1, -(-self.memory.blocks * int(rows) // largest))
        return min(1.0, self.resident / blocks)

    def _walk_rows(self, times: int | None = None) -> list[_walk_cost.WalkRow]:
        """The priced walk per regime and node on a grid of ``times`` (the fit's by default)."""
        M = int(self.grid.size if times is None else times)
        rows = []
        for r, regime in enumerate(self.est._regimens):
            for k in range(self.caps[r] + 1):
                count = int(self.node_rows[k])
                cells = count * M
                share = self._kept_share(count)
                rows.append(
                    _walk_cost.WalkRow(
                        regime=regime.label,
                        node=k,
                        rows=count,
                        times=M,
                        cells=cells,
                        kept_share=share,
                        core_seconds=_walk_cost.walk_core_seconds(cells, share),
                    )
                )
        return rows

    def run(self) -> Any:
        est, data = self.est, self.data
        fits = self._cap_fits()
        # The continuation's selection folds, by unit, drawn after the nuisance fits so the
        # draws before them follow the baseline engine's order.
        self.continuation_folds = nuisance.unit_folds(
            data.event, max(2, est.learner_folds), self.rng
        )
        return self._target(fits)

    def _cap_fits(self) -> dict[int, _CapFits]:
        """The grid, the memory check and each visit cap's cross-fitted nuisance fits.

        Everything the calibration clocks read (:meth:`_clock_rows`) is fixed here; the regime
        passes that follow draw nothing these fits use.
        """
        self._preflight()
        # Before any learner: the grid and the memory check.
        self._layout()
        walk = self._walk_rows()
        cells = sum(row.cells for row in walk)
        seconds = sum(row.core_seconds[0] for row in walk)
        _LOG.info(
            "continuous-time longitudinal fit: about %d walked cells (about %.0f s of one core "
            "for the walk), predicted peak %.2f GiB, %s",
            cells,
            seconds,
            self.predicted / 2**30,
            "every node walked whole"
            if self.resident is None
            else f"{self.resident} of each node's blocks kept between passes",
        )
        return {cap: self._fit_cap(cap) for cap in sorted(set(self.caps))}

    def _target(self, fits: dict[int, _CapFits]) -> Any:
        """Each regime's initial and targeted passes, and the result."""
        est, data = self.est, self.data
        n = data.n
        cutoff = default_cutoff(n) if est.tol is None else float(est.tol)
        everyone = np.ones(n, dtype=bool)
        psis, curves, initial_psi, node_scores, steps = [], [], [], [], []
        runs: list[StepRuns] = []
        converged = True
        totals: list[FloatArray] = []
        death_rows = visit_rows = total_rows = underflow_rows = 0
        for r, _regime in enumerate(est._regimens):
            fit = fits[self.caps[r]]
            if est.cross_fit:
                stitched: list[list[Any]] = [[None] * fit.labels.size for _ in range(fit.cap + 1)]
                for position, fold in enumerate(fit.labels):
                    train = self.folds != fold
                    trained = self._pass(fit, r, train, position, "fit", walk=False)
                    for k, model in enumerate(trained.continuation):
                        stitched[k][position] = model
                source: Literal["fit"] | list[list[Any]] = [
                    [m if m is not None else _empty_model(self) for m in per] for per in stitched
                ]
            else:
                source = "fit"
            prefix = self._prefix(fit, r, everyone, None)
            bases = [self._node_base(fit, r, k, everyone, None, prefix) for k in range(fit.cap + 1)]
            runs.append(self._step_runs(fit, bases, prefix))
            initial = self._pass(fit, r, everyone, None, source, walk=False, bases=bases)
            psi0, curve0, _ = self._influence(initial)
            _check_finite(initial, _regime.label)
            N = len(initial.walks)
            del initial  # its node records are read above; the targeted pass builds its own
            weight = self.unit_weights / self.total_weight
            centred = curve0
            covariance = (centred * weight[:, None]).T @ centred
            sigma = np.sqrt(np.diag(covariance))
            targeted = self._pass(
                fit,
                r,
                everyone,
                None,
                source,
                walk=True,
                sigma=sigma,
                covariance=covariance,
                cutoff=node_cutoff(cutoff, N),
                bases=bases,
            )
            psi, curve, scores = self._influence(targeted)
            total = np.abs(np.sum(scores, axis=0)) / np.where(sigma > 0, sigma, 1.0)
            psis.append(psi)
            curves.append(curve)
            initial_psi.append(psi0)
            node_scores.append(np.array([w.standardized for w in targeted.walks]))
            steps.append(tuple(int(w.steps) for w in targeted.walks))
            converged = converged and all(w.converged for w in targeted.walks)
            for base in targeted.bases:
                death_rows += int(base.death_bounded.sum())
                visit_rows += int(base.visit_bounded.sum())
                underflow_rows += base.underflow
                total_rows += base.visits.size
            totals.append(total)
            # Release this regime's node arrays before the next regime builds its own.
            del bases, targeted
        if death_rows or visit_rows:
            _warn(
                f"The initial hazard fits put a combined jump of one or more at {death_rows} "
                f"node rows' death cells and a visit jump of one or more at {visit_rows} node "
                "rows where some unit at risk did not visit; the engine bounded each at "
                f"1 - {_chunked.JUMP_BOUND:g} and the fit's estimates read experimental.",
                PositivityWarning,
            )
        if not converged:
            from ..exceptions import ConvergenceWarning

            _warn(
                "A node walk stopped on its step cap without reaching its cutoff; the estimate "
                "is kept and the record lists every node's standardized score.",
                ConvergenceWarning,
            )
        shares, at_last = self._past_cap(fits), self._followers_at_last()
        first = fits[self.caps[0]]
        record = ContinuousLongitudinalRecord(
            hazards=tuple(first.records["hazards"]),
            visit=first.records.get("visit"),
            censoring=first.records["censoring"],
            propensity=first.records.get("propensity"),
            regimes=tuple(r.label for r in est._regimens),
            caps=tuple(self.caps),
            past_cap_share=shares,
            followers_at_last=at_last,
            steps=tuple(steps),
            converged=converged,
            cutoff=float(cutoff),
            node_scores=tuple(node_scores),
            standardized_score=tuple(float(v) for t in totals for v in t),
            initial_psi=tuple(float(v) for p in initial_psi for v in p),
            bounded_share=self.floor_cells[1] / self.floor_cells[0] if self.floor_cells[0] else 0.0,
            weight_floor=self.floor,
            jump_bound_share=death_rows / total_rows if total_rows else 0.0,
            visit_bound_share=visit_rows / total_rows if total_rows else 0.0,
            survival_underflow_share=underflow_rows / total_rows if total_rows else 0.0,
            history_restriction=HISTORY_RESTRICTION,
            cross_fitted=est.cross_fit,
            n_folds=int(np.unique(self.folds).size) if est.cross_fit else 1,
            grid_size=int(self.grid.size),
            dropped_visits=int(data.dropped_visits),
            hazard_columns=first.records["hazard_columns"],
            censoring_columns=first.records["censoring_columns"],
            resolution=data.resolution,
            treatment_changes=int(data.treatment_changes),
            treatment_rows=self._treatment_rows(fits[max(self.caps)]),
            clocks=self._clock_rows(fits[max(self.caps)]),
            step_runs=tuple(runs),
        )
        _LOG.info(
            "continuous-time longitudinal fit: %d walk passes, %d steps replayed on rebuilt blocks",
            self.passes,
            self.replayed,
        )
        return build_result(
            self,
            psis,
            curves,
            record,
            jump_bounded=bool(death_rows or visit_rows),
        )

    def _segment_cells(self, kept: np.ndarray) -> int:
        """The grid times in every kept visit's segment, which bound a regime's steps."""
        data, grid = self.data, self.grid
        unit = np.asarray(data.unit)
        entry = np.asarray(data.visit_time, dtype=float)
        same = np.r_[unit[1:] == unit[:-1], False]
        stop = np.where(same, np.r_[entry[1:], np.inf], np.asarray(data.time, dtype=float)[unit])
        cells = np.searchsorted(grid, stop, side="right") - np.searchsorted(grid, entry)
        return int(np.clip(cells[kept], 0, None).sum())

    def _step_runs(
        self, fits: _CapFits, bases: list[_NodeBase | None], prefix: FloatArray
    ) -> StepRuns:
        """One regime's decision and censoring steps over its nodes (X132 plan C 2.4)."""
        data, grid = self.data, self.grid
        recorder = RunRecorder(
            data.n,
            grid,
            self.floor,
            self.est.horizons[-1],
            fold=self.folds if self.est.cross_fit else None,
        )
        decision = np.asarray(data.decision, dtype=bool)
        masks: list[np.ndarray | None] = []
        for base in bases:
            if base is None:
                masks.append(None)
                continue
            source, at_k = base.source, base.visits
            p1 = np.array(
                [fits.p1[i][v] for i, v in zip(source.model_index, at_k, strict=True)],
                dtype=float,
            )
            pi = np.where(decision[at_k], np.where(base.slot == 1, p1, 1.0 - p1), 1.0)
            with np.errstate(divide="ignore"):
                before = 1.0 / prefix[at_k]
            go = recorder.decisions(base.units, base.k, before, pi, source.follow, decision[at_k])
            masks.append(go)
            self._censoring_steps(recorder, source, go)
        recorder.set_edges()
        for base, mask in zip(bases, masks, strict=True):
            if base is not None and mask is not None:
                self._censoring_steps(recorder, base.source, mask)
        return recorder.build()

    def _censoring_steps(self, recorder: RunRecorder, source: _NodeSource, go: np.ndarray) -> None:
        for lo, hi in source.bounds:
            jumps = stream.jumps(
                source.censoring.cumulative(lo, hi), self.grid, source.entry[lo:hi], closed=True
            )
            recorder.censoring(
                source.units[lo:hi],
                source.entry[lo:hi],
                source.stop[lo:hi],
                source.exit_code[lo:hi],
                source.factor[lo:hi],
                go[lo:hi],
                jumps,
            )

    def _treatment_rows(self, fits: _CapFits) -> TreatmentRows:
        """The decision-visit rows at ``fits``' cap and their out-of-fold ``p1``."""
        data = self.data
        rows = np.flatnonzero(fits.records["decide"])
        units = data.unit[rows]
        fold = self._model_index(fits, units, None)
        p1 = np.array([fits.p1[m][r] for m, r in zip(fold, rows, strict=True)], dtype=float)
        return TreatmentRows(
            unit=units.astype(int),
            visit=np.asarray(data.visit_index[rows], dtype=int),
            treatment=self.coded[rows].astype(int),
            p1=p1,
            fold=fold.astype(int),
            window=nuisance.treatment_design(data, self.coded, rows),
        )

    def _clock_rows(self, fits: _CapFits) -> ClockRows:
        """Every unit's clock paths at ``fits``' cap, from a pass at the observed design.

        The node sources hold one regime's followers at its slot design, so this pass
        predicts each fold model for its own held-out units at the observed window instead
        (X131 plan, Part C, section 4). The at-risk times follow the fit's own tie shifts:
        a death at a visit time is in the pre-visit segment and is unshifted; a visit at-risk
        set stops before a death at its stop; a censoring at-risk set enters at the visit
        (closed) and stops before a death or visit at its stop.
        """
        data, est, grid = self.data, self.est, self.grid
        seg = fits.segments
        last = float(est.horizons[-1])
        rows = seg.unit.size
        index = self._model_index(fits, seg.unit, None)
        X = nuisance.design(data, self.coded, seg.visit)
        deaths = [
            stream.GridHazards([h[j] for h in fits.hazards], index, X, grid)
            for j in range(len(self.codes))
        ]
        censoring = stream.GridHazards(fits.censoring, index, X, grid)
        visit_rows = np.flatnonzero(seg.k < fits.cap)
        has_visit = fits.cap > 0 and visit_rows.size > 0
        visit = (
            stream.GridHazards(
                [fits.visit[m] for m in range(len(fits.visit))],
                index[visit_rows],
                X[visit_rows],
                grid,
            )
            if has_visit
            else None
        )
        end = np.minimum(seg.stop, last)
        at_stop = (seg.stop <= last) & (
            grid[np.minimum(np.searchsorted(grid, seg.stop), grid.size - 1)] == seg.stop
        )
        # Per row and clock: the log-product of the survived jumps and the firing jump.
        logs = {name: np.zeros(rows) for name in ("survival", "censoring")}
        fire = {name: np.ones(rows) for name in ("survival", "censoring")}
        fired = {
            "survival": at_stop & (seg.exit > 0),
            # The censoring fit stops short of the last target time, so a censoring at it is
            # no event of the clock either.
            "censoring": at_stop & (seg.exit == 0) & (seg.stop < last),
        }
        resid = {name: fired[name].astype(float) for name in ("survival", "censoring")}
        step = stream.reduce_rows(rows, grid.size)
        for lo in range(0, rows, step):
            hi = min(rows, lo + step)
            entry, stop, code = seg.entry[lo:hi], end[lo:hi], seg.exit[lo:hi]
            here = grid[None, :] == seg.stop[lo:hi, None]
            # The death clock: (entry, end], every jump survived but a firing one.
            # One cause's jumps at a time, summed in place, so a block holds few grid copies
            # (``_memory.CLOCK_COPIES``).
            dD = np.zeros((hi - lo, grid.size))
            for h in deaths:
                dD += stream.jumps(h.cumulative(lo, hi), grid, entry, closed=False)
            np.clip(dD, 0.0, 1.0 - _chunked.JUMP_BOUND, out=dD)
            risk = (grid[None, :] > entry[:, None]) & (grid[None, :] <= stop[:, None])
            firing = risk & here & fired["survival"][lo:hi, None]
            self._clock_block(
                logs["survival"], fire["survival"], resid["survival"], lo, dD, risk, firing
            )
            del dD, risk, firing
            # The censoring clock: [entry, end], less a death or visit at its stop.
            dC = np.clip(
                stream.jumps(censoring.cumulative(lo, hi), grid, entry, closed=True), 0.0, 1.0
            )
            risk = (grid[None, :] >= entry[:, None]) & (grid[None, :] <= stop[:, None])
            risk &= grid[None, :] > 0.0
            risk &= ~(here & (code != 0)[:, None])
            firing = risk & here & fired["censoring"][lo:hi, None]
            self._clock_block(
                logs["censoring"], fire["censoring"], resid["censoring"], lo, dC, risk, firing
            )
        weight_unit = seg.unit
        paths = {}
        for name in ("survival", "censoring"):
            total = np.zeros(data.n)
            np.add.at(total, weight_unit, logs[name])
            unit_fired = np.zeros(data.n, dtype=bool)
            np.logical_or.at(unit_fired, weight_unit, fired[name])
            fire_unit = np.ones(data.n)
            np.multiply.at(fire_unit, weight_unit, fire[name])
            before = np.exp(total)
            paths[name] = ClockPaths(
                before=before,
                through=before * fire_unit,
                fired=unit_fired,
                unit=np.arange(data.n),
                step_visit=np.asarray(seg.visit, dtype=int),
                step_residual=resid[name],
            )
        gaps = None
        if visit is not None:
            v = visit_rows
            logs_v = np.zeros(v.size)
            fire_v = np.ones(v.size)
            fired_v = (seg.exit[v] == -1) & (seg.stop[v] <= last)
            resid_v = fired_v.astype(float)
            step = stream.reduce_rows(v.size, grid.size)
            for lo in range(0, v.size, step):
                hi = min(v.size, lo + step)
                rows_ = v[lo:hi]
                entry, stop, code = seg.entry[rows_], end[rows_], seg.exit[rows_]
                here = grid[None, :] == seg.stop[rows_, None]
                dV = np.clip(
                    stream.jumps(visit.cumulative(lo, hi), grid, entry, closed=False), 0.0, 1.0
                )
                risk = (grid[None, :] > entry[:, None]) & (grid[None, :] <= stop[:, None])
                risk &= ~(here & (code > 0)[:, None])
                firing = risk & here & fired_v[lo:hi, None]
                self._clock_block(logs_v, fire_v, resid_v, lo, dV, risk, firing)
            before = np.exp(logs_v)
            gaps = ClockPaths(
                before=before,
                through=before * fire_v,
                fired=fired_v,
                unit=np.asarray(seg.unit[v], dtype=int),
                step_visit=np.asarray(seg.visit[v], dtype=int),
                step_residual=resid_v,
            )
        return ClockRows(
            cap=int(fits.cap),
            coded=np.asarray(self.coded, dtype=int),
            survival=paths["survival"],
            censoring=paths["censoring"],
            visit=gaps,
        )

    @staticmethod
    def _clock_block(
        logs: FloatArray,
        fire: FloatArray,
        resid: FloatArray,
        lo: int,
        jump: FloatArray,
        risk: np.ndarray,
        firing: np.ndarray,
    ) -> None:
        """Add one block's survived log-factors, firing factor and residual in place."""
        hi = lo + jump.shape[0]
        survived = risk & ~firing
        with np.errstate(divide="ignore"):
            logs[lo:hi] += np.where(survived, np.log1p(-jump), 0.0).sum(axis=1)
        has = firing.any(axis=1)
        fire[lo:hi] = np.where(has, 1.0 - np.where(firing, jump, 0.0).sum(axis=1), 1.0)
        resid[lo:hi] -= np.where(risk, jump, 0.0).sum(axis=1)

    def _followers_at_last(self) -> tuple[int, ...]:
        data, est = self.data, self.est
        last = est.horizons[-1]
        out = []
        kept = nuisance.kept_visits(data, last)
        for r, regime in enumerate(est._regimens):
            ok = np.ones(data.n, dtype=bool)
            np.logical_and.at(ok, data.unit[kept], self.followed[r][kept])
            count = int(np.count_nonzero(ok & (data.time >= last)))
            out.append(count)
            if count < FEW_FOLLOWERS:
                _warn(
                    f"{count} units follow regime {regime.label!r} at every decision visit and "
                    f"are at risk at the last target time {_t(last)}, fewer than {FEW_FOLLOWERS}: "
                    "their inverse weights are large, and the regime's estimates read "
                    "experimental.",
                    UserWarning,
                )
        return tuple(out)

    def _past_cap(self, fits: dict[int, _CapFits]) -> tuple[tuple[float, ...], ...]:
        r"""Per regime and target time, :math:`\hat P^{G_r}(N^v(\tau) > K^*)` (W2)."""
        data, est = self.data, self.est
        out = []
        for r, regime in enumerate(est._regimens):
            fit = fits[self.caps[r]]
            K = fit.cap
            prefix = self._prefix(fit, r, np.ones(data.n, dtype=bool), None)
            shares = []
            # Visit K + 1 of a unit that followed r through visit K: a unit's visits are
            # contiguous, so the row before it is the unit's visit K.
            at = np.flatnonzero(data.visit_index == K + 1)
            at = at[self.followed[r][at - 1]]
            for tau in est.horizons:
                if K == 0 and not np.any((data.visit_index > 0) & (data.visit_time < tau)):
                    shares.append(0.0)
                    continue
                chosen = at[data.visit_time[at] < tau]
                if chosen.size == 0:
                    shares.append(0.0)
                    continue
                previous = chosen - 1
                decision = np.asarray(data.decision, dtype=bool)[previous]
                index = self._model_index(fit, data.unit[previous], None)
                p1 = np.array([fit.p1[i][v] for i, v in zip(index, previous, strict=True)])
                slot = self.values[r][previous]
                pi = np.where(decision, np.where(slot == 1, p1, 1.0 - p1), 1.0)
                X = nuisance.design(data, self.coded, previous, slot=slot)
                retained = stream.retained(
                    fit.censoring,
                    index,
                    X,
                    self.grid,
                    data.visit_time[previous],
                    data.visit_time[chosen],
                )
                product = prefix[previous] * pi * retained
                weight = self.unit_weights[data.unit[chosen]]
                share = float(np.sum(weight / np.maximum(product, self.floor)) / self.total_weight)
                shares.append(share)
            out.append(tuple(shares))
            worst = int(np.argmax(shares))
            if shares[worst] > PAST_CAP_SHARE:
                _warn(
                    f"An estimated {shares[worst]:.3f} of regime {regime.label!r}'s followers "
                    f"visit more than K* = {K} times before {_t(est.horizons[worst])}. Visits "
                    "after the cap are not modelled, and that share bounds the gap between the "
                    "reported risk and the risk under the regime at every visit.",
                    UserWarning,
                )
        return tuple(out)


@dataclass
class _ZeroContinuation:
    """A continuation with no event in any bin, for a fold whose node had no follower."""

    J: int
    B: int

    def hazards(self, x: FloatArray, u: FloatArray) -> FloatArray:
        return np.zeros((self.J, x.shape[0], self.B))

    def grid_hazards(self, x: FloatArray, u: FloatArray) -> FloatArray:
        return np.zeros((self.J, x.shape[0], u.size, self.B))


def _empty_model(fit: _Fit) -> _ZeroContinuation:
    return _ZeroContinuation(len(fit.codes), len(fit.est.horizons))
