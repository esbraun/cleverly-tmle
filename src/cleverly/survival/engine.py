r"""Continuous-time survival and competing-risks TMLE for a binary baseline treatment.

:class:`ContinuousSurvivalTMLE` estimates :math:`E\,F_j(t_k \mid a, L)`, the absolute risk of
each cause at each target time had every unit received arm :math:`a`, from one row per unit with
a follow-up time that is not binned.  It fits the cause-specific hazards, the censoring hazard and
the propensity, then runs the one-step TMLE of Rytgaard and van der Laan (2024) on every target at
once (:mod:`cleverly.survival._targeting`).

Two departures are stated in the design (X91 part G, rev 2):

- each arm's hazard is tilted for every unit, as the source's submodel tilts the hazard function;
  ``concrete`` 1.0.5 tilts only units whose received arm is the target's arm, which is not doubly
  robust;
- an event and a censoring at one time are ordered event first, and the censoring hazard leaves
  that event out of its risk set.  The engine shifts each event time below the censoring times it
  ties with before it fits the censoring hazard.
"""

from __future__ import annotations

import contextlib
import copy
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

from .._cost_check import cost_checked
from .._design_width import hazard_columns
from .._refusal import NO_ALTERNATIVE, RefusalReason
from .._support import Support, donsker
from .._survival_time import time_token as _time_text
from .._typing import FloatArray, IntArray
from .._warnings import records_fit
from .._warnings import suppressed as _suppressed
from .._warnings import warn as _warn
from ..exceptions import (
    CapabilityError,
    CleverlyError,
    ConvergenceWarning,
    DataError,
    MethodConfigurationError,
    PositivityWarning,
)
from ..inference.multiplier import (
    DEFAULT_BAND_SCALE,
    DEFAULT_KIND,
    DEFAULT_N_REPLICATES,
    check_band_draws,
)
from ..learners._fitting import seed_unset
from ..learners._settled import fits_a_copy
from ..learners._threads import carries_threads, check_threads_per_fit, thread_limit
from ..provenance import build as provenance_build
from ..provenance import design_fingerprint, fingerprint_array, fold_fingerprint
from ..utils.memory import available_memory, check_max_memory_bytes
from ..utils.parallel import available_cpus, map_parallel
from ..utils.random import note_fresh_entropy
from . import _chunked, _targeting
from ._censoring_steps import CensoringSteps, StepRecorder, censoring_pairs
from ._chunked import (
    _LEARNER_LOCK,
    HazardSource,
    InitialHazards,
    blocks,
    chunk_size,
    for_blocks,
)
from ._memory import (
    BOOTSTRAP_HELD,
    bootstrap_held,
    check_memory,
    design_width,
    estimate_count,
    overflow_rows,
    peak_bytes,
    resident_count,
    train_size,
)
from ._targeting import (
    _EMPTY,
    Evaluation,
    Norm,
    PredictableVariation,
    Problem,
    curves,
    default_cutoff,
    evaluate_rows,
    point_weights,
    predictable_rows,
    restricted_weights,
)
from .cox import (
    CoxHazard,
    HazardSelection,
    StratifiedNelsonAalen,
    default_library,
    select_hazard,
)
from .result import (
    BAND_SUPPORT,
    MEASURED_DEFAULTS,
    ContinuousSurvivalResult,
    _check_survival_names,
    attach_bootstrap,
    build_estimates,
    continuous_survival_support,
    risk_names,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._planned_fits import PlannedFits
    from ..inference.influence import ParameterEstimate

__all__ = ["ContinuousSurvivalRecord", "ContinuousSurvivalTMLE"]


def _gap(text: str) -> CapabilityError:
    """A refusal of a composition the continuous-time engine has no source or study for."""
    return CapabilityError(
        text, reason=RefusalReason.IMPLEMENTATION_GAP, alternative=NO_ALTERNATIVE, roadmap="X6"
    )


def treatment_learner_refusal(treatment_learner: Any, *, cross_fit: bool) -> CapabilityError | None:
    """The refusal of a user treatment learner without cross-fitting, or ``None``.

    The constructor raises it; the learner tools quote it before an in-sample refit.
    """
    if treatment_learner is None or cross_fit:
        return None
    return _gap(
        "A user treatment learner needs cross_fit=True: without cross-fitting every "
        "nuisance is fitted and predicted on the same rows, and the interval assumes a "
        "finite parametric model there (a Donsker class), which the default "
        "main-terms and L1 logistic selection is. A flexible learner fitted in sample "
        "pushes the propensities to 0 and 1."
    )


ROADMAP: Final = "roadmap X6"
#: A survival at a unit's received arm below this by its own observed time is refused: the
#: score divides a nonzero residual by it there (:data:`._targeting.SURVIVAL_UNDERFLOW`).
SURVIVAL_UNDERFLOW: Final = _targeting.SURVIVAL_UNDERFLOW
#: Off-grid times drawn for the diagnostic of item 10 Table 4.
OFF_GRID_TIMES: Final = 100


def _names(labels: Sequence[str]) -> str:
    quoted = [repr(label) for label in labels]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " and " + quoted[-1]


def _bound_text() -> str:
    """:data:`~._chunked.JUMP_BOUND` as ``1e-8``."""
    return f"{_chunked.JUMP_BOUND:g}".replace("e-0", "e-")


def jump_bound_underflow_text(pairs: int, times: int) -> str:
    """What the underflow refusal adds when the jump bound acted in the fit.

    Parameters
    ----------
    pairs : int
        The (unit, arm) pairs of the fit with a cell the bound scaled, whether or not their
        unit is refused.
    times : int
        The most grid times the bound scaled for one pair.

    Returns
    -------
    str
        The sentences.
    """
    noun = "pair" if pairs == 1 else "pairs"
    many = "time" if times == 1 else "times"
    return (
        f"The hazard model also put a combined jump of one or more at {pairs} (unit, arm) "
        f"{noun} of the fit, refused or not, at up to {times} grid {many} for one pair; the "
        "engine scaled each to "
        f"1 - {_bound_text()}, which multiplies that pair's survival by about {_bound_text()} "
        "at every such time. With distinct event times such jumps come from extrapolation to "
        "covariates outside an arm's range, a positivity signal: check the arms' overlap (the "
        "fitted treatment probabilities), or use a hazard library without the treatment "
        "interaction."
    )


def jump_bound_text(
    per_arm: Sequence[int],
    at_risk: int,
    arms: Sequence[str],
    causes: Sequence[Sequence[str]],
) -> str:
    """The warning of a fit whose initial hazards the jump bound scaled.

    Parameters
    ----------
    per_arm : sequence of int
        Per arm code, the units with a cell the bound scaled at that arm.
    at_risk : int
        The (unit, arm) pairs with such a cell at the received arm while the unit is at risk.
    arms : sequence of str
        The arm labels, by arm code.
    causes : sequence of sequence of str
        Per arm code, the causes that jumped at a scaled cell.

    Returns
    -------
    str
        The warning's text.
    """
    total = int(sum(per_arm))
    parts = [
        f"{int(count)} at arm {arms[a]!r} "
        f"(cause{'s' if len(causes[a]) > 1 else ''} {_names(causes[a])})"
        for a, count in enumerate(per_arm)
        if count
    ]
    text = (
        f"The initial hazard fit put a combined jump of one or more at {total} (unit, arm) "
        f"pair(s): {', '.join(parts)}. Under a Cox model a unit's jump is its risk score times "
        "the events at that time over the summed scores of everyone at risk, so with distinct "
        "event times it reaches one only where the model extrapolates: usually at the unit's "
        "counterfactual arm, for covariates outside the range that arm's units cover. That is "
        f"a positivity signal. The engine scaled each such jump to 1 - {_bound_text()}, "
        "keeping each cause's share, and the fit's estimates read experimental."
    )
    if at_risk:
        text += (
            f" {at_risk} of the pairs had such a jump at the received arm while at risk, which "
            "needs tied event times."
        )
    return text + (
        " Check the arms' overlap (the fitted treatment probabilities), use a hazard library "
        "without the treatment interaction, or choose earlier target times."
    )


@dataclass(frozen=True)
class PropensitySelection:
    """The cross-validated choice of a treatment model.

    Parameters
    ----------
    names : tuple of str
        The candidate models.
    losses : tuple of float
        Each candidate's cross-validated log loss.
    chosen : int
        The index of the selected candidate.
    """

    names: tuple[str, ...]
    losses: tuple[float, ...]
    chosen: int


@dataclass(frozen=True)
class ContinuousSurvivalRecord:
    """What the continuous-time fit chose and how its targeting ended.

    Parameters
    ----------
    hazards : tuple of HazardSelection
        The selection for each cause's hazard, in cause order (the full-sample fit, or the
        first fold's when cross-fitted).
    censoring : HazardSelection
        The selection for the censoring hazard.
    propensity : PropensitySelection or None
        The selection for the treatment model, or ``None`` for a user learner.
    steps : int
        Accepted targeting steps.
    halvings : int
        Rejected steps.
    converged : bool
        Whether every standardized score reached the cutoff.
    cutoff : float
        The bound on the largest :math:`|P_n D^*| / \\hat\\sigma`.
    standardized_score : tuple of float
        Each target's final :math:`|P_n D^*| / \\hat\\sigma`.
    initial_psi : tuple of float
        Each target's plug-in at the initial hazards, before any step, in target order.
    bounded_share : float
        The share of (unit, time) cells of each unit's received arm, while it is followed,
        whose :math:`\\pi S_c(u^-)` was raised to the positivity floor.
    last_time_floor_share : float
        The share of (unit, arm) pairs, over both arms whatever the unit received, whose
        :math:`\\pi S_c(u_M^-)` at the grid's end is below the floor: the counterfactual
        reach of the positivity bound.  The grid ends at the last target time, or at the last
        restricted horizon when that is later.
    jump_bound_share : float
        The share of (unit, arm) pairs, over both arms, with a grid time at which the initial
        cause hazard jumps summed to one or more, and the engine scaled them to sum to
        :math:`1 - 10^{-8}`, each cause keeping its share (the jump bound).
        Under a Cox model with distinct event times such a cell is an extrapolation: a unit read
        at its counterfactual arm, or after it left follow-up.  A fit with a nonzero share
        reads experimental and warns.
    jump_bound_at_risk_share : float
        The share of (unit, arm) pairs, over both arms, with such a cell at the unit's received
        arm while it is at risk, which under a Cox model needs tied event times; the rest of
        :attr:`jump_bound_share` is extrapolation.
    survival_underflow_share : float
        The share of (unit, arm) pairs, over both arms, whose initial survival at the grid's
        end is below :math:`10^{-250}`, where the engine computes the clever covariate's
        quotient by a recurrence that holds no survival.  Such a pair is a unit read at its
        counterfactual arm, or after it left follow-up, by an extrapolating hazard fit.  It is
        a reading: no label or warning depends on it.
    frozen_share : float
        The share of (unit, arm) pairs, over both arms, that the walk held for at least one
        trial step because that step would have taken their survival at the grid's end below
        its floor.  A pair is held for one step only.
    off_grid_share : float
        The share of random times in the window, among those where a score is not identically
        zero, at which the score equation holds to the cutoff.  The window runs to the grid's
        end, so on a fit with a restricted horizon past the last target time the share is not
        comparable with the registered study's reading over the target times.
    cross_fitted : bool
        Whether the nuisances were fitted out of fold.
    n_folds : int
        The number of cross-fitting folds, ``1`` for a full-sample fit.
    grid_size : int
        The number of distinct observed times up to the last target time or restricted
        horizon.
    arm : ndarray
        ``(n,)`` each row's received arm in row order: ``0`` for the reference arm and ``1``
        for the treated arm, the codes of ``arms``.
    p1 : ndarray
        ``(n,)`` each row's estimated probability of the treated arm (arm code 1, the
        non-reference arm) given its baseline covariates, :math:`\\hat\\pi(1 \\mid L_i)`,
        in row order.  It is predicted out of fold when the fit is cross-fitted and in sample
        otherwise.  The values are as fitted, before any bound: the engine never bounds
        :math:`\\hat\\pi` alone.  It bounds the product :math:`\\hat\\pi(a \\mid L)
        \\hat S_c(u^- \\mid a, L)` below by :attr:`weight_floor`, for both arms, and
        :attr:`bounded_share` counts the cells of the received arm that bound raised.
    retention_before : ndarray
        ``(2, n, n_target_times)`` each row's estimated probability of remaining uncensored
        just before each target time had it received each arm,
        :math:`\\hat S_c(t_k^- \\mid a, L_i) = \\prod_{u < t_k}\\{1 - d\\hat\\Lambda_c(u
        \\mid a, L_i)\\}` over the observed times :math:`u`.  Axis 0 is the arm code, in the
        order of ``arms`` (reference, then treated), and column ``k`` is ``horizons[k]``.
        Predicted as :attr:`p1` is, before any bound.
    weight_floor : float
        The lower bound on :math:`\\hat\\pi(a \\mid L)\\hat S_c(u^- \\mid a, L)` that the
        targeting weights applied, exactly as resolved: ``g_bounds`` as given, or
        :math:`5 / (\\sqrt n \\log n)` for ``"auto"``.
    retention_at_time : ndarray
        ``(n,)`` each row's estimated probability of remaining uncensored just before its own
        observed time, at the arm it received, :math:`\\hat S_c(\\min(\\tilde T_i, u_M)^-
        \\mid A_i, L_i)`, with :math:`u_M` the grid's last time. Predicted as :attr:`p1` is,
        before any bound. No estimate reads it; the covariate balance of a unit whose event
        was observed before a target time does
        (:func:`~cleverly.sensitivity.covariate_balance`).
    retention_at_time_other : ndarray
        ``(n,)`` the same probability at the arm the row did not receive,
        :math:`\\hat S_c(\\min(\\tilde T_i, u_M)^- \\mid 1 - A_i, L_i)`, which the
        balance tests' centre reads where the floor binds at that arm (X132 plan C 2.3).
    survival_before_time : ndarray
        ``(n,)`` each row's estimated probability of no event of any cause before its own
        observed time, at the arm it received, :math:`\\hat S(\\tau_i^- \\mid A_i, L_i) =
        \\prod_{u < \\tau_i}\\{1 - \\sum_j d\\hat\\Lambda_j(u \\mid A_i, L_i)\\}` with
        :math:`\\tau_i = \\min(\\tilde T_i, u_M)`, read on the walk's initial hazards after
        the jump bound. Predicted as :attr:`p1` is. A row followed past :math:`u_M` holds
        :math:`\\hat S(u_M^-)`. The censored PIT
        (:func:`~cleverly.survival.diagnostics.censored_pit`) reads it.
    survival_through_time : ndarray
        ``(n,)`` the same product through the row's own time,
        :math:`\\hat S(\\tau_i \\mid A_i, L_i) = \\prod_{u \\le \\tau_i}\\{1 - \\sum_j
        d\\hat\\Lambda_j(u \\mid A_i, L_i)\\}`. A row followed past :math:`u_M` holds
        :math:`\\hat S(u_M)`.
    retention_through_time : ndarray
        ``(n,)`` each row's estimated probability of remaining uncensored through its own
        observed time, at the arm it received, :math:`\\hat S_c(\\tau_i \\mid A_i, L_i) =
        \\prod_{u \\le \\tau_i}\\{1 - d\\hat\\Lambda_c(u \\mid A_i, L_i)\\}`, the companion of
        :attr:`retention_at_time`. A row followed past :math:`u_M` holds
        :math:`\\hat S_c(u_M)`. The censoring hazard is fitted on follow-up strictly before the
        last target time or restricted horizon, so a learner whose cumulative hazard steps only
        at its fit's censoring times (:class:`~cleverly.survival.CoxHazard`,
        :class:`~cleverly.survival.StratifiedNelsonAalen`) has
        no jump there.
    risk_at_targets : ndarray
        ``(J, n, n_target_times)`` each row's estimated risk of each cause by each target
        time at the arm it received, :math:`\\hat F_j(t_k \\mid A_i, L_i) = \\sum_{u \\le
        t_k} \\hat S(u^- \\mid A_i, L_i)\\, d\\hat\\Lambda_j(u \\mid A_i, L_i)`, on the walk's
        initial hazards. Axis 0 is the cause, in cause order. Predicted as :attr:`p1` is.
    grid_end : float
        :math:`u_M`, the grid's last time: the largest observed time at or before the last
        target time, or the last restricted horizon when that is later.
    hazard_columns : float
        The most columns beside the treatment's that a member of the hazard library fits
        (:func:`~cleverly._design_width.hazard_columns`), counted when the nuisances were fitted.
        Infinite where they cannot be read.
    censoring_columns : float
        The same for the censoring library.
    censoring_steps : CensoringSteps
        Each row's censoring steps at the arm it received, streamed per bin of the weight
        they reach, which the cumulative inverse-weight member reads
        (:mod:`cleverly.survival._censoring_steps`).
    """

    hazards: tuple[HazardSelection, ...]
    censoring: HazardSelection
    propensity: PropensitySelection | None
    steps: int
    halvings: int
    converged: bool
    cutoff: float
    standardized_score: tuple[float, ...]
    initial_psi: tuple[float, ...]
    bounded_share: float
    last_time_floor_share: float
    jump_bound_share: float
    jump_bound_at_risk_share: float
    survival_underflow_share: float
    frozen_share: float
    off_grid_share: float
    cross_fitted: bool
    n_folds: int
    grid_size: int
    arm: IntArray
    p1: FloatArray
    retention_before: FloatArray
    weight_floor: float
    retention_at_time: FloatArray
    retention_at_time_other: FloatArray
    survival_before_time: FloatArray
    survival_through_time: FloatArray
    retention_through_time: FloatArray
    risk_at_targets: FloatArray
    grid_end: float
    hazard_columns: float
    censoring_columns: float
    censoring_steps: CensoringSteps = field(repr=False, compare=False)


#: The inverse L1 penalties of the lasso members of the treatment-model library.
LASSO_C = (1.0, 0.1, 0.03)


def _logistic_candidates(random_state: int | None) -> list[tuple[str, Any]]:
    """The treatment-model library: a main-terms logistic and three lasso penalties.

    One discrete cross-validated selection over the four, so no member nests its own
    cross-validation inside the selection's folds.
    """
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from ..learners._sklearn_logistic import logistic_regression

    members: list[tuple[str, Any]] = [
        (
            "logistic",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", logistic_regression(C=np.inf, max_iter=2000)),
                ]
            ),
        )
    ]
    for c in LASSO_C:
        model = logistic_regression(
            C=c, l1_ratio=1.0, solver="saga", max_iter=5000, random_state=random_state
        )
        members.append(
            (f"lasso C={c:g}", Pipeline([("scale", StandardScaler()), ("model", model)]))
        )
    return members


def _fit_propensity(
    learner: Any,
    L: FloatArray | Callable[[IntArray], FloatArray],
    A: IntArray,
    train: Any,
    predict: Any,
    folds: IntArray,
    random_state: int | None,
) -> tuple[FloatArray, PropensitySelection | None]:
    """``P(A = 1 | L)`` on the prediction rows, from a model fitted on the training rows.

    ``L`` is the design, or a callable that builds the design of given row indices.  The
    callable route builds each fold's design once and never holds the design of all rows, so
    the selection's peak memory is about one training design rather than several; its fits,
    losses and predictions are bit-equal to those of the array route on the same design.
    """
    from sklearn.base import clone

    if callable(L):
        return _fit_propensity_rows(learner, L, A, train, predict, folds, random_state)
    Lt, At = L[train], A[train]
    if learner is not None:
        # A user learner left unseeded takes the fit's seed, so a seeded fit is a function of
        # its data and seed (docs/architecture-invariants.md).
        model = clone(seed_unset(learner, random_state)).fit(Lt, At)
        return model.predict_proba(L[predict])[:, 1], None
    candidates = _logistic_candidates(random_state)
    losses = []
    for _, candidate in candidates:
        loss = 0.0
        for fold in np.unique(folds):
            fit_rows = folds != fold
            model = clone(candidate).fit(Lt[fit_rows], At[fit_rows])
            p = np.clip(model.predict_proba(Lt[~fit_rows])[:, 1], 1e-12, 1 - 1e-12)
            y = At[~fit_rows]
            loss -= float(np.sum(y * np.log(p) + (1 - y) * np.log1p(-p)))
        losses.append(loss)
    chosen = int(np.argmin(losses))
    model = clone(candidates[chosen][1]).fit(Lt, At)
    selection = PropensitySelection(tuple(name for name, _ in candidates), tuple(losses), chosen)
    return model.predict_proba(L[predict])[:, 1], selection


def _row_indices(rows: Any) -> IntArray:
    """The indices a boolean mask or an index array selects."""
    rows = np.asarray(rows)
    return np.flatnonzero(rows) if rows.dtype == bool else rows.astype(np.intp, copy=False)


def _fit_propensity_rows(
    learner: Any,
    build: Callable[[IntArray], FloatArray],
    A: IntArray,
    train: Any,
    predict: Any,
    folds: IntArray,
    random_state: int | None,
) -> tuple[FloatArray, PropensitySelection | None]:
    """:func:`_fit_propensity` on designs built per row set by ``build``.

    The loops run folds outside and candidates inside, so each fold's design is built once;
    every loss term is stored and summed afterwards in the array route's fold order, so the
    losses are the same floats.  Every default candidate standardizes its design with a default
    :class:`~sklearn.preprocessing.StandardScaler` first; that scaling is fitted once per design
    by :func:`_standardize` and applied in place, so no design is copied, and a fold's held-out
    design is built only after its candidates are fitted.  Each candidate's scaler would fit the
    same numbers and scale by the same operations, so the fits are those of the pipelines.
    """
    from sklearn.base import clone

    train_rows, predict_rows = _row_indices(train), _row_indices(predict)
    At = A[train_rows]
    if learner is not None:
        Lt = build(train_rows)
        model = clone(seed_unset(learner, random_state)).fit(Lt, At)
        del Lt
        return model.predict_proba(build(predict_rows))[:, 1], None
    candidates = _logistic_candidates(random_state)
    models = [_scaled_model(candidate) for _, candidate in candidates]
    terms: list[list[float]] = [[] for _ in candidates]
    for fold in np.unique(folds):
        fit_rows = folds != fold
        D_fit = build(train_rows[fit_rows])
        mean, scale = _standardize(D_fit)
        fitted = [clone(model_step).fit(D_fit, At[fit_rows]) for model_step in models]
        del D_fit
        D_out = build(train_rows[~fit_rows])
        D_out -= mean
        D_out /= scale
        y = At[~fit_rows]
        for c, model in enumerate(fitted):
            p = np.clip(model.predict_proba(D_out)[:, 1], 1e-12, 1 - 1e-12)
            terms[c].append(float(np.sum(y * np.log(p) + (1 - y) * np.log1p(-p))))
        del D_out
    losses = []
    for fold_terms in terms:
        loss = 0.0
        for term in fold_terms:
            loss -= term
        losses.append(loss)
    chosen = int(np.argmin(losses))
    Lt = build(train_rows)
    mean, scale = _standardize(Lt)
    model = clone(models[chosen]).fit(Lt, At)
    del Lt
    selection = PropensitySelection(tuple(name for name, _ in candidates), tuple(losses), chosen)
    D_predict = build(predict_rows)
    D_predict -= mean
    D_predict /= scale
    return model.predict_proba(D_predict)[:, 1], selection


_SCALING_BLOCK = 4096


def _standardize(D: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Standardize ``D`` in place as a default :class:`~sklearn.preprocessing.StandardScaler`
    fitted on it would, and return the ``(mean, scale)`` it used.

    The scaler's moments (:func:`sklearn.utils.extmath._incremental_mean_and_var` on a first
    call: the column sums, then the corrected two-pass variance) are taken a block of rows at a
    time, so no array of ``D``'s size is made.  NumPy sums a C-contiguous array of two or more
    columns down its rows one row at a time, so a block's sums carried into the next block's
    first row give the same floats as one pass; near-constant columns get scale 1 by the
    scaler's own bound.  The numbers are the scaler's.
    """
    n, q = D.shape
    if n == 0 or q < 2 or not D.flags.c_contiguous:
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler(copy=False).fit(D)
        D[...] = scaler.transform(D)
        return scaler.mean_, scaler.scale_
    total = np.zeros(q)
    for lo in range(0, n, _SCALING_BLOCK):
        block = D[lo : lo + _SCALING_BLOCK]
        if lo:
            block = block.copy()
            block[0] += total
        total = block.sum(axis=0)
    del block  # a copied block is not held beside the second pass's blocks
    centre = total / n
    correction, spread = np.zeros(q), np.zeros(q)
    for lo in range(0, n, _SCALING_BLOCK):
        temp = D[lo : lo + _SCALING_BLOCK] - centre
        first = temp[0].copy()
        if lo:
            temp[0] += correction
        correction = temp.sum(axis=0)
        temp[0] = first
        temp **= 2
        if lo:
            temp[0] += spread
        spread = temp.sum(axis=0)
    spread -= correction**2 / n
    var = spread / n
    mean = (np.zeros(q) + total) / n
    eps = np.finfo(np.float64).eps
    constant = var <= n * eps * var + (n * mean * eps) ** 2
    scale = np.sqrt(var)
    scale[constant] = 1.0
    D -= mean
    D /= scale
    return mean, scale


def _scaled_model(candidate: Any) -> Any:
    """The model step of a default treatment candidate, whose only other step is a default
    scaler."""
    from sklearn.base import clone
    from sklearn.preprocessing import StandardScaler

    (_, scale), (_, model) = candidate.steps
    default = StandardScaler().get_params()
    if type(scale) is not StandardScaler or scale.get_params() != default:
        raise AssertionError("a default treatment candidate scales with a default StandardScaler")
    return clone(model)


def _stratified_folds(event: IntArray, n_folds: int, rng: np.random.Generator) -> IntArray:
    """Seeded, shuffled fold labels stratified by event code."""
    folds = np.empty(event.size, dtype=int)
    for code in np.unique(event):
        rows = rng.permutation(np.flatnonzero(event == code))
        folds[rows] = np.arange(rows.size) % n_folds
    return folds


class ContinuousSurvivalTMLE:
    r"""One-step TMLE of cause-specific absolute risks in continuous time.

    Parameters
    ----------
    horizons : sequence of float
        The target times :math:`t_1 < \dots < t_K`.
    restricted_horizons : sequence of float
        The restriction times :math:`\tau_1 < \dots < \tau_R` of the restricted means.  Each
        :math:`\tau` adds the restricted mean time lost to each cause,
        :math:`E \int_0^\tau F_j(u \mid a, L)\, du`, of both arms to the targets the walk
        solves, so :meth:`ContinuousSurvivalResult.rmtl` and
        :meth:`~ContinuousSurvivalResult.rmst` can read them.  The extra targets change the walk,
        so the risks of such a fit differ slightly from those of a fit without them.
    arms : mapping of str to level, or None
        The label of each treatment level, two levels.  ``None`` labels the two observed
        levels by ``str(level)``.
    reference : str or None
        The label of the comparison arm of the contrasts.  ``None`` takes the first label.
    causes : mapping of int to str, or None
        The label of each nonzero event code.  ``None`` reads one code ``1`` as one event,
        and several codes as competing causes labelled ``str(code)``. Each arm or
        comparison followed by the cause must give a unique name within its measure.
    cross_fit : bool
        Fit every nuisance out of fold on ``n_folds`` folds, selecting each model inside the
        training folds.  ``False`` fits each on every row, the sources' setting.
    n_folds : int
        Cross-fitting folds.
    learner_folds : int
        Folds of the cross-validation that selects each nuisance model.
    hazard_library : sequence or None
        Hazard learners for every cause.  ``None`` takes three unstratified Cox models.  Each
        fits on follow-up up to the last target time or restricted horizon, the window the
        targets read: a row followed past it ends there with no event.
    censoring_library : sequence or None
        Hazard learners for the censoring hazard.  ``None`` takes the same three.  Each fits
        on follow-up strictly before the last target time or restricted horizon, since the
        targets read the retention just before each time: a censoring at it, such as an
        administrative end of follow-up there, is no event of the fit.
    treatment_learner : classifier or None
        The treatment model.  ``None`` selects between a main-terms logistic model and an L1
        logistic model by cross-validated log loss.  A user learner needs ``cross_fit=True``.
    norm : {"covariance", "variance", "euclidean"}
        The inner product of the universal submodel, with the covariance held at the initial
        fit.
    g_bounds : "auto" or float
        The lower bound on :math:`\pi(a \mid L)\, S_c(u^- \mid a, L)`.  ``"auto"`` is
        :math:`5 / (\sqrt n \log n)`.
    max_iter : int
        The cap on accepted targeting steps.
    step_size : float
        The first step size.
    tol : float or None
        Stop when the largest :math:`|P_n D^*| / \hat\sigma` is at or below ``tol``.
        ``None`` uses :math:`1 / (\sqrt n \log n)` (Rytgaard and van der Laan 2024, Sec 4.3).
    alpha : float
        Significance level of the intervals.
    random_state : int or None
        Seed of the folds, the inner selection folds, the lasso members, any unseeded user
        learner, the off-grid diagnostic and the band.  ``None`` draws one seed per fit,
        which the result's stored estimator records.
    run_id : str or None
        A caller's label for the run, copied into the result's provenance.
    tilt : {"all", "factual"}
        ``"factual"`` reproduces the ``concrete`` 1.0.5 update, for the mutation control only.
    simultaneous : bool
        Add a sup-t band over every risk and risk difference.
    n_multiplier : int
        Multiplier draws of the band.
    multiplier_kind : str
        The multiplier distribution, as :func:`~cleverly.inference.simultaneous_bands` takes.
    band_scale : {"logit", "identity"}
        The scale of the band of a bounded estimate.
    variance : {"switched", "influence_curve"}
        The variance every estimate reports.  ``"switched"`` reads the influence-curve
        variance, raised to the predictable variation of the influence curve's martingale part
        where the curve is sparse: where the relative standard deviation of the
        influence-curve variance exceeds
        :data:`~cleverly.inference.sparse.SPARSE_INFLUENCE_THRESHOLD` (0.125), the variance is
        the larger of the two (:mod:`cleverly.inference.switched`).  It is never below the
        influence-curve variance and equals it with probability tending to one.
        ``"influence_curve"`` reads the influence-curve variance alone.  A band takes its
        critical value from the influence curves and its half-widths from the reported
        standard errors.
    max_memory_bytes : int or None
        The memory budget of a fit, in bytes.  The walk works through blocks of units; before
        fitting any nuisance, the fit predicts the largest number of bytes it holds at once with
        no block kept between passes, which grows with ``n`` times the number of targets, and
        refuses with :class:`~cleverly.exceptions.MethodConfigurationError` when the prediction
        exceeds the budget.  The walk then keeps as many blocks as the budget allows and
        rebuilds the others on each pass, so the budget sets how long a fit runs and never what
        it returns.  ``None`` reads the memory available at that moment, keeps blocks up to
        three quarters of it, and checks nothing (keeping every block) on a platform that does
        not report it.  A value overrides the reading either way.  Every refit of a result, and
        so every refutation and truncation curve, uses the value of the fit.
    n_jobs : int or None
        The threads the nuisance fits and the targeting walk's blocks of units run on.  The
        nuisance phase runs one job per fold and model (each cause's hazard, the censoring
        hazard, the treatment model), each at ``threads_per_fit`` native threads (with
        ``None``, the CPUs divided by ``n_jobs`` when several run).  ``-1`` takes the
        CPUs the process may use (its affinity, capped by a control group quota) and ``None``
        one.  A learner the package does not ship (a user hazard learner or treatment learner)
        is called by one thread at a time, in the nuisance fits and in the walk.  At an
        integer ``threads_per_fit`` the result is bit for bit the same at any value for the
        shipped learners and for seeded scikit-learn learners; a learner that draws from
        NumPy's global generator is not covered.  Each
        thread holds one fit's or one block's working arrays, which the memory budget counts.
        With ``n_bootstrap``, the bootstrap refits run on this many worker processes, each
        walking on one thread.
    threads_per_fit : int or None, default=None
        Native threads each nuisance-model fit may use (its BLAS, OpenMP and torch pools), in
        this process and in every job ``n_jobs`` starts. ``None`` keeps the setting in force:
        :func:`cleverly.learners.set_thread_limit`, or an enclosing
        :func:`cleverly.learners.thread_limit` block.
    n_bootstrap : int
        Full-refit bootstrap replicates, ``0`` for none and otherwise at least 2.  Each replicate
        resamples units with replacement and reruns the whole fit: the folds, every nuisance
        selection and the walk.  Copies of a unit share every fold, the cross-fitting folds and
        the selections' inner folds, so no copy is validated on its own twin.  Each estimate
        then carries a :class:`~cleverly.inference.BootstrapSummary` beside its Wald interval,
        and with ``simultaneous=True`` the result adds a studentized bootstrap band over every
        risk and risk difference.  When more than 1% of the refits fail, every bootstrap
        interval is withheld with a :class:`~cleverly.exceptions.ConvergenceWarning`, and the
        Wald intervals stand.  No bootstrap interval of this engine reads supported.
    bootstrap_interval : {"percentile", "bca"}
        The bootstrap interval each estimate carries: the percentile interval of the replicate
        estimates, or the bias-corrected and accelerated interval, with the acceleration read
        from the estimate's own influence curve.
    """

    #: The targeting walk is priced as serial work, so the cost check plans every fit (X170-F3).
    _cost_serial_work = True

    def __init__(
        self,
        horizons: Sequence[float],
        *,
        restricted_horizons: Sequence[float] = (),
        arms: Mapping[str, Any] | None = None,
        reference: str | None = None,
        causes: Mapping[int, str] | None = None,
        cross_fit: bool = True,
        n_folds: int = 10,
        learner_folds: int = 5,
        hazard_library: Sequence[Any] | None = None,
        censoring_library: Sequence[Any] | None = None,
        treatment_learner: Any = None,
        norm: Norm = "covariance",
        g_bounds: Literal["auto"] | float = "auto",
        max_iter: int = 500,
        step_size: float = 0.1,
        tol: float | None = None,
        alpha: float = 0.05,
        random_state: int | None = None,
        run_id: str | None = None,
        tilt: Literal["all", "factual"] = "all",
        simultaneous: bool = False,
        n_multiplier: int = DEFAULT_N_REPLICATES,
        multiplier_kind: str = DEFAULT_KIND,
        band_scale: str = DEFAULT_BAND_SCALE,
        variance: Literal["switched", "influence_curve"] = "switched",
        max_memory_bytes: int | None = None,
        n_jobs: int | None = 1,
        threads_per_fit: int | None = None,
        n_bootstrap: int = 0,
        bootstrap_interval: Literal["percentile", "bca"] = "percentile",
    ) -> None:
        budget = check_max_memory_bytes(max_memory_bytes)
        if (
            isinstance(n_bootstrap, bool)
            or not isinstance(n_bootstrap, (int, np.integer))
            or n_bootstrap < 0
            or n_bootstrap == 1
        ):
            raise ValueError(f"n_bootstrap is 0 or an integer of at least 2; got {n_bootstrap!r}")
        if bootstrap_interval not in ("percentile", "bca"):
            raise ValueError(
                f"bootstrap_interval is 'percentile' or 'bca'; got {bootstrap_interval!r}"
            )
        if bootstrap_interval != "percentile" and not n_bootstrap:
            raise ValueError(
                f"bootstrap_interval={bootstrap_interval!r} names an interval of the bootstrap, "
                "and n_bootstrap=0 runs none; set n_bootstrap"
            )
        if n_jobs is None:
            n_jobs = 1
        if (
            isinstance(n_jobs, bool)
            or not isinstance(n_jobs, (int, np.integer))
            or not (n_jobs >= 1 or n_jobs == -1)
        ):
            raise ValueError(f"n_jobs is a positive integer, -1 or None; got {n_jobs!r}")
        times = tuple(float(t) for t in horizons)
        if not times or any(not np.isfinite(t) or t <= 0 for t in times):
            raise ValueError("horizons are positive finite target times, at least one")
        if any(b <= a for a, b in pairwise(times)):
            raise ValueError("horizons are strictly increasing")
        restricted = tuple(float(t) for t in restricted_horizons)
        if any(not np.isfinite(t) or t <= 0 for t in restricted):
            raise ValueError("restricted_horizons are positive finite restriction times")
        if any(b <= a for a, b in pairwise(restricted)):
            raise ValueError("restricted_horizons are strictly increasing")
        if norm not in ("covariance", "variance", "euclidean"):
            raise ValueError("norm is 'covariance', 'variance' or 'euclidean'")
        if variance not in ("switched", "influence_curve"):
            raise ValueError("variance is 'switched' or 'influence_curve'")
        refused = treatment_learner_refusal(treatment_learner, cross_fit=cross_fit)
        if refused is not None:
            raise refused
        # n_folds splits only a cross-fitted fit; an in-sample fit ignores it.
        checked = (("n_folds", n_folds),) if cross_fit else ()
        for name, folds in (*checked, ("learner_folds", learner_folds)):
            if isinstance(folds, bool) or not isinstance(folds, (int, np.integer)) or folds < 2:
                raise ValueError(f"{name} is an integer of at least 2; got {folds!r}")
        for name, library in (
            ("hazard_library", hazard_library),
            ("censoring_library", censoring_library),
        ):
            if library is not None and len(tuple(library)) == 0:
                raise ValueError(
                    f"{name} names at least one learner; pass None for the default library"
                )
        if g_bounds != "auto" and (
            isinstance(g_bounds, (bool, str))
            or not isinstance(g_bounds, (int, float, np.integer, np.floating))
            or not 0.0 < float(g_bounds) < 1.0
        ):
            raise ValueError(
                "g_bounds is 'auto' or a lower bound on the probability product "
                f"pi(a | L) S_c(u- | a, L), strictly between 0 and 1; got {g_bounds!r}"
            )
        if tilt not in ("all", "factual"):
            raise ValueError(f"tilt is 'all' or 'factual'; got {tilt!r}")
        # max_iter=0 is a supported request: the initial estimate, with no targeting step.
        if (
            isinstance(max_iter, bool)
            or not isinstance(max_iter, (int, np.integer))
            or max_iter < 0
        ):
            raise ValueError(f"max_iter is a non-negative integer; got {max_iter!r}")
        if (
            isinstance(step_size, bool)
            or not isinstance(step_size, (int, float, np.integer, np.floating))
            or not (np.isfinite(step_size) and step_size > 0)
        ):
            raise ValueError(f"step_size is a positive finite number; got {step_size!r}")
        if tol is not None and (
            isinstance(tol, bool)
            or not isinstance(tol, (int, float, np.integer, np.floating))
            or not (np.isfinite(tol) and tol > 0)
        ):
            raise ValueError(f"tol is None or a positive finite number; got {tol!r}")
        self.horizons = times
        self.restricted_horizons = restricted
        self.arms = None if arms is None else dict(arms)
        self.reference = reference
        self.causes = None if causes is None else {int(k): str(v) for k, v in causes.items()}
        self.cross_fit = bool(cross_fit)
        self.n_folds = int(n_folds)
        self.learner_folds = int(learner_folds)
        self.hazard_library = default_library() if hazard_library is None else tuple(hazard_library)
        self.censoring_library = (
            default_library() if censoring_library is None else tuple(censoring_library)
        )
        self.treatment_learner = treatment_learner
        self.norm: Norm = norm
        self.g_bounds = g_bounds
        self.max_iter = int(max_iter)
        self.step_size = float(step_size)
        self.tol = tol
        check_band_draws(n_multiplier, float(alpha), draws="n_multiplier")
        self.alpha = float(alpha)
        self.random_state = random_state
        self.run_id = run_id
        self.tilt: Literal["all", "factual"] = tilt
        self.simultaneous = bool(simultaneous)
        self.n_multiplier = int(n_multiplier)
        self.multiplier_kind = multiplier_kind
        self.band_scale = band_scale
        self.variance: Literal["switched", "influence_curve"] = variance
        self.max_memory_bytes = budget
        self.n_jobs = int(n_jobs)
        self.threads_per_fit = check_threads_per_fit(threads_per_fit)
        self.n_bootstrap = int(n_bootstrap)
        self.bootstrap_interval: Literal["percentile", "bca"] = bootstrap_interval
        #: The outer cross-fitting label of each row, recorded on the estimator a result
        #: stores; a subset refit reads them so its refits keep the fit's split.
        self._outer_folds: IntArray | None = None
        #: The frozen labels a refit was given in place of a draw, so a replay passes them
        #: again; ``None`` when the folds were drawn from the seed.
        self._fold_override: IntArray | None = None
        #: The whole split the fit used: its outer labels, each outer fold's inner selection
        #: labels and the generator state after the nuisance phase.  A simulated-confounding
        #: replay passes it back, so a refit of changed event codes keeps every fold.
        self._fold_plan: FoldPlan | None = None
        #: The plan a refit was given in place of its draws, so a replay passes it again.
        self._plan_override: FoldPlan | None = None
        #: Private to the learner checks (X130 Part D plan, sec. 2.4): the units every
        #: hazard, censoring and propensity fit trains on, as a mask over rows; the estimate
        #: and its variance are computed on every row. ``None`` trains on every row.
        self._training_units: Any = None

    # ------------------------------------------------------------------ inputs

    def _arms(self, treatment: Any) -> tuple[tuple[str, str], IntArray]:
        levels = list(dict.fromkeys(np.unique(treatment).tolist()))
        if self.arms is None:
            if len(levels) < 2:
                raise DataError(
                    f"The treatment column holds one level ({levels[0]!r}) in this sample, so "
                    "there is no second arm to contrast and no propensity to fit."
                )
            if len(levels) != 2:
                raise _gap(
                    f"The continuous-time engine takes a binary baseline treatment; the "
                    f"column holds {len(levels)} levels. Every source of this estimator "
                    f"has two arms ({ROADMAP})."
                )
            labels = {str(level): level for level in levels}
        else:
            labels = self.arms
            if len(labels) != 2:
                raise _gap(
                    f"The continuous-time engine contrasts two static arms; {len(labels)} "
                    f"were declared ({ROADMAP})."
                )
            if set(np.unique(treatment).tolist()) - set(labels.values()):
                raise _gap(
                    "The treatment column holds a level no arm names; the continuous-time "
                    f"engine takes a binary baseline treatment ({ROADMAP})."
                )
        names = list(labels)
        reference = self.reference if self.reference is not None else names[0]
        if reference not in labels:
            raise ValueError(f"reference {reference!r} is not one of the arms {names}")
        ordered = (reference, next(name for name in names if name != reference))
        coded = np.where(np.asarray(treatment) == labels[ordered[1]], 1, 0).astype(int)
        for a in (0, 1):
            if not np.any(coded == a):
                raise DataError(
                    f"No unit in this sample is in arm {ordered[a]!r}, so its risks have no "
                    "data behind them and the propensity cannot be fitted."
                )
        return ordered, coded

    def _causes(self, event: IntArray, declared: Mapping[int, str] | None = None) -> dict[int, str]:
        codes = sorted(int(c) for c in np.unique(event) if c != 0)
        if not codes:
            raise DataError(
                "The sample has no event: every unit is censored, so every risk is zero by "
                "construction and has no interval."
            )
        declared = self.causes if declared is None else declared
        if declared is not None:
            missing = set(codes) - set(declared)
            if missing:
                raise DataError(f"event codes {sorted(missing)} are not named by causes")
            absent = sorted(int(k) for k in declared if int(k) not in codes)
            if absent:
                raise _gap(
                    f"The declared causes {[declared[k] for k in absent]} have no event in the "
                    "data, so their risks are zero by construction and have no interval. Drop "
                    "them from causes=, or check the event column."
                )
            return {int(k): str(v) for k, v in sorted(declared.items())}
        if codes == [1]:
            return {1: "1"}
        return {code: str(code) for code in codes}

    # --------------------------------------------------------------------- fit

    @fits_a_copy
    @records_fit
    @carries_threads
    @cost_checked()
    def fit(
        self,
        data: Any,
        *,
        time: str,
        event: str,
        treatment: str,
        baseline: Sequence[str],
    ) -> ContinuousSurvivalResult:
        """Fit the nuisances and target every risk.

        Parameters
        ----------
        data : DataFrame
            A pandas or polars frame with one row per unit.
        time : str
            The follow-up time column: positive finite numbers.
        event : str
            The event-code column: ``0`` censored, a positive integer per cause.
        treatment : str
            The binary baseline treatment column.
        baseline : sequence of str
            The baseline covariates.

        Returns
        -------
        ContinuousSurvivalResult
            The targeted risks, their contrasts and the record.
        """
        return self._fit_data(
            self._container(data, time=time, event=event, treatment=treatment, baseline=baseline)
        )

    def _planned_fits(
        self,
        data: Any,
        *,
        time: str,
        event: str,
        treatment: str,
        baseline: Sequence[str],
    ) -> PlannedFits:
        """The model fits :meth:`fit` would make on the same arguments, counted unfitted.

        Takes :meth:`fit`'s arguments, runs its checks of the frame, and previews the
        container as :meth:`_planned_fit_data` does.
        """
        return self._planned_fit_data(
            self._container(data, time=time, event=event, treatment=treatment, baseline=baseline)
        )

    @staticmethod
    def _container(
        data: Any, *, time: str, event: str, treatment: str, baseline: Sequence[str]
    ) -> Any:
        """The validated container :meth:`fit` builds from a frame."""
        from ..utils.frames import as_frame, backend_of
        from .data import ContinuousSurvivalData, baseline_matrix, time_and_event

        if isinstance(baseline, str):
            raise ValueError("baseline names at least one covariate column, as a list")
        baseline = list(baseline)
        if not baseline:
            raise ValueError("baseline names at least one covariate column, as a list")
        frame = as_frame(data)
        named = (("time", time), ("event", event), ("treatment", treatment))
        names = [*named, *(("baseline", name) for name in baseline)]
        missing = [f"{role} {name!r}" for role, name in names if name not in frame.columns]
        if missing:
            raise DataError(f"the data have no column for {', '.join(missing)}")
        L = baseline_matrix(frame, baseline)
        T, D_raw = time_and_event(frame, time, event)
        container = ContinuousSurvivalData(
            T,
            D_raw.astype(int),
            np.array(frame[treatment].to_numpy()),
            L,
            (str(time), str(event), str(treatment), *(str(name) for name in baseline)),
            None,
            backend_of(frame),
        )
        return container

    @fits_a_copy
    @records_fit
    @cost_checked("_planned_fit_data")
    def fit_data(self, data: Any) -> ContinuousSurvivalResult:
        """Fit a :class:`~cleverly.survival.data.ContinuousSurvivalData` container.

        Parameters
        ----------
        data : ContinuousSurvivalData
            The validated container.

        Returns
        -------
        ContinuousSurvivalResult
            The targeted risks, their contrasts and the record.
        """
        return self._fit_data(data)

    @fits_a_copy
    @carries_threads
    def refit(
        self,
        data: Any,
        *,
        random_state: int | None,
        _frozen_folds: Any = None,
        _frozen_plan: FoldPlan | None = None,
    ) -> ContinuousSurvivalResult:
        """Fit a copy of this estimator, at the seed ``random_state``, to ``data``.

        ``result.estimator.refit(result.data, random_state=result.estimator.random_state)``
        reproduces the fit bit for bit in one process: the stored estimator carries the
        fit's resolved seed, and every learner, the folds, the off-grid draws and the band
        read that seed.

        Parameters
        ----------
        data : ContinuousSurvivalData
            The rows to fit.
        random_state : int or None
            The seed of the copy.  ``None`` draws one, which the new result's estimator
            records.
        _frozen_folds : array-like or None
            Private: one outer cross-fitting label per row of ``data``, used instead of a
            fresh draw.  A subset refutation passes each drawn unit's original label, so the
            refits keep the fit's split.  When omitted, a fit that was itself produced with
            frozen labels reuses them on data of the same size.
        _frozen_plan : FoldPlan or None
            Private: the fold plan of a fit of data of the same size, used instead of every
            fold draw.  The outer labels, each outer fold's inner selection labels and the
            generator state after the nuisance phase are the plan's, so a refit of the same
            rows at the same seed reproduces that fit bit for bit, and a refit of changed
            event codes keeps every fold.  A simulated-confounding replay passes it.  When
            omitted, a fit that was itself produced under a plan reuses it on data of the same
            size.

        Returns
        -------
        ContinuousSurvivalResult
            The fit of the copy.

        Raises
        ------
        ValueError
            If both ``_frozen_folds`` and ``_frozen_plan`` are passed, or the plan does not
            fit the data.
        """
        folds, plan = self._refit_split(data, _frozen_folds, _frozen_plan)
        estimator = self._copy(random_state)
        return estimator._fit_data(data, folds=folds, plan=plan)

    @carries_threads
    def _planned_refit(
        self,
        data: Any,
        *,
        random_state: int | None,
        _frozen_folds: Any = None,
        _frozen_plan: FoldPlan | None = None,
        nominal: bool = False,
    ) -> PlannedFits:
        """The model fits :meth:`refit` would make on the same arguments, counted unfitted.

        :func:`cleverly._planned_fits.refit_plan` reads it.  ``nominal`` counts at the
        libraries' nominal inner folds, as :meth:`_planned_fit_data` does.
        """
        folds, plan = self._refit_split(data, _frozen_folds, _frozen_plan)
        return self._copy(random_state)._planned_fit_data(
            data, folds=folds, plan=plan, nominal=nominal
        )

    @carries_threads
    def _refit_split(
        self, data: Any, frozen: Any, frozen_plan: FoldPlan | None
    ) -> tuple[Any, FoldPlan | None]:
        """The outer labels or the fold plan a refit on ``data`` reuses, or neither.

        A plan holds its own outer labels, so both together are refused.  Without either, a
        fit made under a plan reuses it on data of the same size, and otherwise a fit made on
        frozen labels reuses those (:meth:`_refit_folds`).
        """
        if frozen_plan is not None and frozen is not None:
            raise ValueError(
                "pass a frozen fold plan or frozen outer labels, not both: the plan holds its "
                "own outer labels"
            )
        plan = frozen_plan
        if plan is not None and plan.outer.size != len(data.time):
            raise ValueError(
                f"a frozen fold plan holds {plan.outer.size} rows; the data hold {len(data.time)}"
            )
        prior = self._plan_override
        if (
            frozen is None
            and plan is None
            and prior is not None
            and prior.outer.size == len(data.time)
        ):
            plan = prior
        if plan is not None:
            return None, plan
        return self._refit_folds(data, frozen), None

    @carries_threads
    def _refit_folds(self, data: Any, frozen: Any) -> Any:
        """The outer labels a refit on ``data`` reuses, or ``None`` for a fresh draw."""
        override = self._fold_override
        if frozen is None and override is not None and override.size == len(data.time):
            return override
        return frozen

    def _copy(self, random_state: int | None) -> ContinuousSurvivalTMLE:
        """A copy at ``random_state`` that shares no mapping with this estimator."""
        estimator = copy.copy(self)
        estimator.random_state = random_state
        estimator.arms = None if self.arms is None else dict(self.arms)
        estimator.causes = None if self.causes is None else dict(self.causes)
        return estimator

    def _resolved_seed(self) -> int:
        """The seed every random draw of a fit reads: the declared one, or one drawn now."""
        if self.random_state is not None:
            return int(self.random_state)
        note_fresh_entropy()
        return int(np.random.SeedSequence().generate_state(1)[0])

    def _threads(self) -> int:
        """The threads of the nuisance fits and the walk: ``n_jobs``, ``-1`` the CPUs now."""
        return available_cpus() if self.n_jobs == -1 else self.n_jobs

    def _last_target(self) -> float:
        """The last time a target reads: the censoring steps of the inverse-weight member lie
        strictly before it, since no weight divides by a later step."""
        restricted = self.restricted_horizons
        return float(max(self.horizons[-1], restricted[-1] if restricted else -np.inf))

    def _floor(self, n: int) -> float:
        """The floor on :math:`\\pi(a \\mid L) S_c(u^- \\mid a, L)` that ``g_bounds`` sets."""
        if self.g_bounds == "auto":
            return float(5.0 / (np.sqrt(n) * np.log(n)))
        return float(self.g_bounds)

    def _fit_data(
        self, data: Any, *, folds: Any = None, plan: FoldPlan | None = None
    ) -> ContinuousSurvivalResult:
        seed = self._resolved_seed()
        initial = self._initial(data, seed, folds=folds, plan=plan)
        settings = {key: getattr(self, key) for key in MEASURED_DEFAULTS}
        estimates, record, covariance = self._target(
            initial, self._floor(initial.n), settings=settings
        )
        bands = None
        if self.simultaneous:
            from ..inference.multiplier import simultaneous_bands

            # The band covers the risks and their differences, as the study's band row reads.
            risks = risk_names(initial.arm_labels, tuple(initial.causes.values()), self.horizons)
            banded = {k: estimates[k] for k in risks}
            bands = simultaneous_bands(
                banded,
                alpha=self.alpha,
                n_replicates=self.n_multiplier,
                kind=self.multiplier_kind,  # type: ignore[arg-type]
                random_state=seed,
                band_scale=self.band_scale,  # type: ignore[arg-type]
            )
            bands = replace(bands, support=BAND_SUPPORT)
        stored = self._copy(seed)
        stored._training_units = None
        stored._outer_folds = initial.folds.copy()
        stored._fold_override = None if folds is None else initial.folds.copy()
        stored._fold_plan = initial.plan
        stored._plan_override = plan
        provenance = provenance_build(
            n=initial.n,
            n_covariates=int(np.asarray(data.baseline).reshape(initial.n, -1).shape[1]),
            n_clusters=None,
            data_fingerprint=fingerprint_array(
                data.time, data.event, data.treatment, data.baseline
            ),
            fold_fingerprint=fold_fingerprint([initial.folds]),
            design_fingerprint=design_fingerprint(data),
            learners=(self,),
            random_state=self.random_state,
            run_id=self.run_id,
        )
        result = ContinuousSurvivalResult(
            estimates=estimates,
            simultaneous=bands,
            record=record,
            arms=initial.arm_labels,
            causes=tuple(initial.causes.values()),
            horizons=self.horizons,
            n=initial.n,
            backend=data.backend,
            restricted_horizons=self.restricted_horizons,
            predictable=covariance,
            estimator=stored,
            # Copy the arrays: the caller's frame or container may be edited after the fit,
            # and a refutation must refit the rows this fit read.
            data=replace(
                data,
                time=np.array(data.time, copy=True),
                event=np.array(data.event, copy=True),
                treatment=np.array(data.treatment, copy=True),
                baseline=np.array(data.baseline, copy=True),
            ),
            provenance=provenance,
        )
        if not self.n_bootstrap:
            return result
        return self._bootstrap(result, initial, seed)

    def _for_estimate_refits(self) -> ContinuousSurvivalTMLE:
        """This estimator, or a copy without the bootstrap, for refits that read only estimates.

        A refutation or a simulated-confounding cell refits the stored estimator many times and
        reads each refit's estimates alone; the bootstrap would multiply each refit's cost by
        ``n_bootstrap + 1`` and change none of them.  An estimator with no bootstrap is returned
        itself, so a caller that keys its refits on the estimator sees one estimator.
        """
        return self._without_bootstrap() if self.n_bootstrap else self

    def _without_bootstrap(self) -> ContinuousSurvivalTMLE:
        """A copy of this estimator that runs no bootstrap."""
        estimator = self._copy(self.random_state)
        estimator.n_bootstrap = 0
        estimator.bootstrap_interval = "percentile"
        return estimator

    def _replica(self, causes: Mapping[int, str], budget: int | None) -> ContinuousSurvivalTMLE:
        """The estimator each bootstrap replicate refits: this one, with no bootstrap or band.

        Its causes are the fit's, so a resample that loses a cause is refused rather than
        reporting fewer risks, and its walk runs on one thread, since the replicates run on
        :attr:`n_jobs` workers.  ``budget`` is the memory each replicate may use.  Only the
        studentized band reads a replicate's standard errors, so without the band a replicate
        reads the influence-curve variance: the switched variance's predictable variation never
        touches the walk, so every replicate estimate is bit for bit the same, and a replicate
        costs about 0.8 of a switched one in sample and 0.93 cross-fitted.
        """
        replica = self._without_bootstrap()
        replica.causes = dict(causes)
        if not self.simultaneous:
            replica.variance = "influence_curve"
        replica.simultaneous = False
        replica.n_jobs = 1
        replica.max_memory_bytes = budget
        replica._outer_folds = replica._fold_override = None
        replica._fold_plan = replica._plan_override = None
        return replica

    def _bootstrap_workers(self) -> int:
        """The worker processes the bootstrap refits run on: ``n_jobs``, at most the replicates."""
        return max(1, min(self._threads(), self.n_bootstrap))

    def _replicate_budget(self, shape: Mapping[str, Any]) -> int | None:
        """The memory budget of one replicate: its worker's share of what the result leaves.

        With :attr:`max_memory_bytes` the budget is that, less the result and the draws
        (:func:`._memory.bootstrap_held`), per worker.  The fit already refused, before any
        learner, a budget that does not hold the result beside one replicate per worker at the
        replicate's predicted peak, so a replicate never refuses its own.  Under the default
        the budget is the memory available now, after the fit, which already leaves out the
        resident result, so nothing more is subtracted; memory taken by another process since
        the fit's check can still make a replicate refuse, and the bootstrap counts it as a
        failed refit.  ``None`` where the platform reports no available memory.
        """
        if self.max_memory_bytes is not None:
            held = bootstrap_held(**{key: shape[key] for key in BOOTSTRAP_HELD})
            budget = self.max_memory_bytes - held
        else:
            available = available_memory()
            if available is None:
                return None
            budget = available
        return max(1, int(budget // self._bootstrap_workers()))

    @carries_threads
    def _bootstrap(
        self, result: ContinuousSurvivalResult, initial: _Initial, seed: int
    ) -> ContinuousSurvivalResult:
        """Run the full-refit bootstrap and attach its intervals and band to ``result``.

        The row index of replicate ``b`` is the one
        :func:`~cleverly.inference.bootstrap.run_index_bootstrap` draws for the fit's seed, and
        the replicate refits at the seed spawned for it beside that index.  Every fold of a
        replicate is drawn on its distinct units (:func:`replicate_plan`).  A replicate that
        raises a counted refusal (:func:`_replicate`) is counted with its reason; more than
        :data:`BOOTSTRAP_FAILURE_SHARE` of them withholds every bootstrap interval.
        """
        from ..inference.bootstrap import _bootstrap_design

        assert result.data is not None
        data = result.data
        n = initial.n
        design = _bootstrap_design(
            _Units(n), n_replicates=self.n_bootstrap, resampling="iid", random_state=seed
        )
        replica = self._replica(initial.causes, self._replicate_budget(initial.memory))
        # Each worker draws its replicate's row index from the replicate's seed sequence, so
        # the B indices are never held at once.
        payloads = [(replica, data, draw.sequence, draw.seed) for draw in design.draws]
        with _suppressed():
            # A resample routinely trips convergence and positivity warnings; one per replicate
            # would bury the fit's own, and none of them belongs to the fit.
            # The jump bound's warning is one of them; each replicate says whether the bound
            # acted, and the count joins the bootstrap's record.
            drawn = map_parallel(_drawn_replicate, payloads, n_jobs=self._bootstrap_workers())
        return attach_bootstrap(
            result,
            [(values, reason) for values, reason, _ in drawn],
            interval=self.bootstrap_interval,
            simultaneous=self.simultaneous,
            alpha=self.alpha,
            cross_fitted=self.cross_fit,
            jump_bounded=sum(bounded for _, _, bounded in drawn),
        )

    def _memory_shape(
        self,
        n: int,
        causes: int,
        times: int,
        target_weights: FloatArray,
        covariates: int,
        folds: IntArray,
        pairs: int | None = None,
    ) -> dict[str, Any]:
        """The keyword arguments of :func:`._memory.peak_bytes` for a fit of these sizes.

        ``pairs`` is the rows' censoring steps (:func:`._censoring_steps.censoring_pairs`).
        """
        weights = np.asarray(target_weights)
        return {
            "n": n,
            "causes": causes,
            "times": times,
            "rows": int(weights.shape[0]),
            "covariates": covariates,
            "train_size": train_size(folds, n, self.cross_fit),
            "folds": int(np.unique(np.asarray(folds)).size),
            "design_width": design_width(
                (*self.hazard_library, *self.censoring_library), covariates
            ),
            "simultaneous": self.simultaneous,
            "n_multiplier": self.n_multiplier,
            "factual_tilt": self.tilt == "factual",
            "stratified_learner": any(
                isinstance(member, StratifiedNelsonAalen)
                for member in (*self.hazard_library, *self.censoring_library)
            ),
            "restricted": not _point_rows(weights),
            "switched": self.variance == "switched",
            "n_jobs": self._threads(),
            "n_bootstrap": self.n_bootstrap,
            "bootstrap_workers": self._bootstrap_workers() if self.n_bootstrap else 1,
            "estimates": estimate_count(causes, len(self.horizons), len(self.restricted_horizons)),
            "pairs": pairs,
        }

    def _planned_fit_data(
        self,
        data: Any,
        *,
        folds: Any = None,
        plan: FoldPlan | None = None,
        nominal: bool = False,
    ) -> PlannedFits:
        """The model fits :meth:`fit_data` would make, counted without fitting.

        Runs the same checks before the first fit (:meth:`_initial_inputs`).  Per outer fold
        each cause's hazard and the censoring hazard are chosen from their library by
        cross-validation over the inner folds, ``M * V`` fits and one refit of the winner (one
        fit for a library of one), and the treatment model is the user's learner, one fit,
        or the selection over the four default logistic models, ``4 * V + 1`` fits.  ``V`` is
        the inner fold count the stratified labels reach on the fold's training rows.  With
        :attr:`n_bootstrap` every replicate's refits are added, per bootstrap replicate
        (:meth:`_plan_bootstrap`).

        Parameters
        ----------
        data : ContinuousSurvivalData
            The container.
        folds : array-like or None
            One outer label per row in place of a fresh draw, as :meth:`_fit_data` takes it.
        plan : FoldPlan or None
            A recorded fold plan in place of every fold draw, as :meth:`_fit_data` takes it.
        nominal : bool
            Count each selection at :attr:`learner_folds` inner folds, whatever the fold's
            event counts allow, and a user treatment learner at its nominal counts, so the
            record bounds a fit of any data drawn like ``data`` (X106 part G2).  Each
            bootstrap replicate is then counted as one such fit.

        Returns
        -------
        PlannedFits
            The record.
        """
        from .._planned_fits import Count, PlanBuilder, count_learner
        from .._summary._learners import learner_name

        seed = self._resolved_seed()
        inputs = self._initial_inputs(data, seed, folds=folds, plan=plan)
        A, D, n, codes, folds = inputs[1], inputs[4], inputs[6], inputs[7], inputs[14]
        hazard_library = tuple(seed_unset(member, seed) for member in self.hazard_library)
        censoring_library = tuple(seed_unset(member, seed) for member in self.censoring_library)

        def selection(library: tuple[Any, ...], inner: int) -> Count:
            count = Count(fits=1)
            if len(library) == 1:
                count.candidates[type(library[0]).__name__] += 1
                return count
            for member in library:
                count.candidates[type(member).__name__] += inner
            # The refit of the winner, whose name is known only after the selection.
            count.candidates[type(library[0]).__name__] += 1
            return count

        builder = PlanBuilder()
        why = (
            "drawn-data refits are counted at the nominal inner folds, whatever a fold's "
            "event counts allow"
            if nominal
            else None
        )
        names = ", ".join(learner_name(member) for member in hazard_library)
        for fold in np.unique(folds):
            train = folds != fold if self.cross_fit else np.ones(n, dtype=bool)
            observed = np.unique(D[train], return_counts=True)[1]
            inner = (
                int(self.learner_folds) if nominal else min(self.learner_folds, int(observed.max()))
            )
            for _ in codes:
                builder.add(
                    "hazard_library",
                    "cause-specific hazard selection, per cause and fold",
                    names,
                    selection(hazard_library, inner),
                    upper=why,
                )
            builder.add(
                "censoring_library",
                "censoring hazard selection, per fold",
                ", ".join(learner_name(member) for member in censoring_library),
                selection(censoring_library, inner),
                upper=why,
            )
            if self.treatment_learner is not None:
                count = count_learner(
                    seed_unset(self.treatment_learner, seed), A[train], nominal=nominal
                )
                builder.add(
                    "treatment_learner",
                    "treatment model, per fold",
                    learner_name(self.treatment_learner),
                    count,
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
                "treatment model selection over the default logistic models, per fold",
                "default logistic selection",
                count,
                upper=why,
            )
        if self.n_bootstrap and nominal:
            unit = self._copy(seed)
            unit.n_bootstrap = 0
            counted = unit._planned_fit_data(data, folds=folds, nominal=True)
            for _ in range(int(self.n_bootstrap)):
                builder.absorb(counted, lambda scope: f"{scope}, per bootstrap replicate")
            builder.multiply("bootstrap replicates", self.n_bootstrap)
        elif self.n_bootstrap:
            self._plan_bootstrap(builder, data, seed, inputs[2])
        if len(hazard_library) > 1 or len(censoring_library) > 1:
            builder.note(
                "A hazard selection's refit is filed under the first member's class; the "
                "winner is known only after the cross-validation."
            )
        record = builder.build(
            "realized"
            if self.random_state is not None
            else "one draw"
            if folds is None
            else "outer realized"
        )
        if nominal:
            # A replicate's record, absorbed into the fit's record, which prices the
            # replicates' walks; and refit previews, which count fits only.
            return record
        return replace(record, serial_work=self._walk_work(inputs))

    def _walk_work(self, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
        """The targeting walks as priced serial work, with the cheaper options they name (X170-F3).

        The walk visits every unit at every walk-grid time for each cause on each pass, so it
        costs about ``n G J`` per pass with ``G`` about the observed event times before the last
        target. At fixed cause count this is quadratic only when G grows proportionally
        to n.  ``G`` is known only once the hazards are fitted (the walk
        keeps every time where an initial hazard jumps, :func:`walk_grid`), so the price runs
        from the event-support grid, which the default Cox library walks, to the full grid of
        distinct times, which a hazard learner that jumps everywhere walks.  The fit's own walk
        runs in turn whatever ``n_jobs``; the bootstrap replicates' walks share
        :meth:`_bootstrap_workers` workers, and are priced on the fit's grid, which a resample's
        fewer distinct times only shorten.
        """
        from .._planned_fits import SerialWork
        from ._walk_cost import POINT_CALIBRATED_CELLS, point_walk_seconds

        n, J = inputs[6], inputs[8]
        low_times, high_times = walk_times(inputs[3], inputs[4], inputs[9], inputs[10])
        low_cells, high_cells = n * low_times * J, n * high_times * J
        point, low, _ = point_walk_seconds(low_cells)
        high = point_walk_seconds(high_cells)[2]
        core = (point, low, high)
        extrapolated = (
            " (extrapolated past the calibrated cells)"
            if low_cells > POINT_CALIBRATED_CELLS
            else ""
        )
        causes = "its cause" if J == 1 else f"each of its {J} causes"
        why = (
            f"It visits each of the {n:,} units at about {low_times:,} grid times for {causes} "
            f"on every pass ({high_times:,} times with a hazard learner that jumps at every "
            f"time){extrapolated}. With the same causes, work per pass grows linearly in the "
            "units on a fixed grid and quadratically if the number of grid times grows in "
            "proportion to the units. The number of passes can vary."
        )
        options = (
            "A binned-time fit (TimeToEvent(grid=...) on the study route) costs about linearly "
            "in the units at a fixed grid, but targets the risk on that grid. Fewer or earlier "
            "target times shorten the walk where they shrink the grid. More n_jobs do not "
            "shorten one walk: n_jobs=2 and 4 ran it about 1.05 times faster than one thread in "
            "calibration."
        )
        work = [SerialWork(name="the targeting walk", core_seconds=core, why=why, options=options)]
        replicates = int(self.n_bootstrap or 0)
        if replicates:
            workers = self._bootstrap_workers()
            work.append(
                SerialWork(
                    name="the bootstrap replicates' targeting walks",
                    core_seconds=(replicates * point, replicates * low, replicates * high),
                    why=(
                        f"Each of the {replicates} replicates walks its resample, at most the "
                        f"fit's grid, on one of {workers} worker{'s' if workers > 1 else ''}."
                    ),
                    speedup=float(workers),
                    options="More n_jobs, up to the replicates, run more of them at once.",
                )
            )
        return tuple(work)

    def _plan_bootstrap(
        self, builder: Any, data: Any, seed: int, causes: Mapping[int, str]
    ) -> None:
        """Add every bootstrap replicate's planned fits to ``builder``, counted unfitted.

        Each replicate's row index and fold plan follow from the fit's seed alone, as
        :meth:`_bootstrap` and :func:`_replicate` draw them, so the replicate's fits are
        counted on its resample with :func:`replicate_plan`'s folds, one replicate at a time:
        no learner runs and one resample is held at once.  A replicate the checks before the
        first fit refuse (a lost cause, say) makes no fit and adds none.
        """
        from ..inference.bootstrap import _bootstrap_design

        n = int(np.asarray(data.time).shape[0])
        design = _bootstrap_design(
            _Units(n), n_replicates=self.n_bootstrap, resampling="iid", random_state=seed
        )
        replica = self._replica(causes, None)
        refused = 0
        for draw in design.draws:
            index = _replicate_index(data, draw.sequence)
            sample = resample(data, index)
            plan = replicate_plan(
                index,
                sample.event,
                cross_fit=replica.cross_fit,
                n_folds=replica.n_folds,
                learner_folds=replica.learner_folds,
                seed=draw.seed,
            )
            try:
                counted = replica._copy(draw.seed)._planned_fit_data(sample, plan=plan)
            except (CleverlyError, np.linalg.LinAlgError, FloatingPointError):
                refused += 1
                continue
            builder.absorb(counted, lambda scope: f"{scope}, per bootstrap replicate")
        builder.multiply("bootstrap replicates", self.n_bootstrap)
        builder.note(
            f"The bootstrap refits every model on each of {self.n_bootstrap} resamples, with "
            "folds drawn on that resample's distinct units; the rows marked per bootstrap "
            "replicate count them, summed over the replicates. A replicate whose refit fails "
            "stops at the failure, so it makes at most the fits counted."
        )
        if refused:
            builder.note(
                f"{refused} of the {self.n_bootstrap} resamples fail the checks before the "
                "first fit, so their replicates make no fit and none is counted."
            )

    def _initial_inputs(
        self,
        data: Any,
        seed: int,
        *,
        folds: Any = None,
        plan: FoldPlan | None = None,
    ) -> tuple[Any, ...]:
        """Every check :meth:`_initial` runs before its first fit, and what they resolve.

        :meth:`_initial` and :meth:`_planned_fits` both call it: the arms and causes, the
        follow-up refusals, the outer split drawn from ``seed`` and the memory check.

        Parameters
        ----------
        data : ContinuousSurvivalData
            The container.
        seed : int
            The fit's resolved seed.
        folds : array-like or None
            As :meth:`_initial`.
        plan : FoldPlan or None
            As :meth:`_initial`; its outer labels replace the split.

        Returns
        -------
        tuple
            The arm labels, the arm codes, the causes, the times, event codes and covariates,
            ``n``, the cause codes and their count, the grid, the target index and weights, the
            design, the generator after the split, the fold labels and their count.
        """
        arm_labels, A = self._arms(data.treatment)
        causes = self._causes(data.event, self.causes if self.causes is not None else data.causes)
        _check_survival_names(
            arm_labels, tuple(causes.values()), self.horizons, self.restricted_horizons
        )
        T = np.asarray(data.time, dtype=float)
        D = np.asarray(data.event, dtype=int)
        L = np.asarray(data.baseline, dtype=float)
        n = T.size
        codes = list(causes)
        J = len(codes)
        restricted = self.restricted_horizons
        # The first and last time some target reads, with what the refusals call it.
        first, first_kind = self.horizons[0], "target time"
        if restricted and restricted[0] < first:
            first, first_kind = restricted[0], "restricted horizon"
        ends = [(self.horizons[-1], "target time", "risk")]
        if restricted:
            ends.append((restricted[-1], "restricted horizon", "restricted mean"))
        # Both checks below read this draw's events and follow-up, not the configuration, so a
        # draw that trips one is a data failure (a study records it as a lost replicate), not an
        # unsupported composition.
        for a in (0, 1):
            for code, label in causes.items():
                first_event = T[(a == A) & (code == D)]
                if first_event.size == 0 or first_event.min() > first:
                    what = "risk" if first_kind == "target time" else "restricted mean"
                    raise DataError(
                        f"Arm {arm_labels[a]!r} has no event of cause {label!r} at or before "
                        f"the first {first_kind} {_time_text(first)}, so that {what}'s "
                        "influence curve is zero and its interval undefined. Choose a later "
                        f"first {first_kind}."
                    )
        for a in (0, 1):
            followed = float(T[a == A].max())
            for end, kind, what in ends:
                if followed < end:
                    raise DataError(
                        f"Arm {arm_labels[a]!r} is followed only to {_time_text(followed)}, "
                        f"before the last {kind} {_time_text(end)}, so its {what} there would "
                        "be an extrapolation of the hazard model with no data behind it. "
                        f"Choose {kind}s within every arm's follow-up."
                    )
        last = max(end for end, _, _ in ends)
        grid = np.unique(T[last >= T])
        target_index = np.searchsorted(grid, self.horizons, side="right") - 1
        target_weights = np.vstack(
            [point_weights(target_index, grid.size)]
            # Each restricted row is scaled by 1 / tau: the walk targets RMTL / tau, a share of
            # [0, 1] like a risk, so its metric's floor and ridge do not depend on the unit of
            # time.  build_estimates reports RMTL in time units.
            + [restricted_weights(grid, tau)[None, :] / tau for tau in restricted]
        )
        X = np.column_stack([A.astype(float), L])
        rng = np.random.default_rng(seed)
        if plan is not None:
            if plan.outer.shape != (n,):
                raise ValueError(
                    f"a frozen fold plan holds {plan.outer.size} rows; the data hold {n}"
                )
            folds = plan.outer.copy()
            if not self.cross_fit and np.unique(folds).size != 1:
                raise ValueError("an in-sample fit takes one frozen fold label")
            n_folds = int(np.unique(folds).size) if self.cross_fit else 1
        elif folds is not None:
            folds = np.asarray(folds, dtype=int).copy()
            if folds.shape != (n,):
                raise ValueError(f"frozen fold labels hold {folds.size} rows; the data hold {n}")
            if not self.cross_fit and np.unique(folds).size != 1:
                raise ValueError("an in-sample fit takes one frozen fold label")
            n_folds = int(np.unique(folds).size) if self.cross_fit else 1
        elif self.cross_fit:
            # A fold label past the largest event-code stratum would hold no unit, so the split
            # would silently have fewer folds than the record states.
            largest = int(np.bincount(D).max())
            if self.n_folds > largest:
                raise DataError(
                    f"n_folds={self.n_folds} folds stratified by event code need at least that "
                    f"many units of one code; the largest code holds {largest}. Choose "
                    f"n_folds <= {largest}."
                )
            folds = _stratified_folds(D, self.n_folds, rng)
            n_folds = self.n_folds
        else:
            folds = np.zeros(n, dtype=int)
            n_folds = 1
        # Before any nuisance fit, so a refused request costs no learner time.
        shape = self._memory_shape(
            n,
            J,
            grid.size,
            target_weights,
            L.shape[1],
            folds,
            censoring_pairs(T, D, grid, self._last_target()),
        )
        check_memory(peak_bytes(**shape), self.max_memory_bytes)
        return (
            arm_labels,
            A,
            causes,
            T,
            D,
            L,
            n,
            codes,
            J,
            grid,
            target_index,
            target_weights,
            X,
            rng,
            folds,
            n_folds,
        )

    def _initial(
        self,
        data: Any,
        seed: int,
        *,
        folds: Any = None,
        plan: FoldPlan | None = None,
    ) -> _Initial:
        """Fit every nuisance and build what each walk reads, at the seed ``seed``.

        ``folds`` replaces the outer cross-fitting draw with one label per row.  ``plan``
        replaces every fold draw, outer and inner, and the generator state after them, with a
        recorded :class:`FoldPlan`.  The
        generator state after the nuisance phase is kept, so each walk's off-grid draws
        start from the same state.
        """
        (
            arm_labels,
            A,
            causes,
            T,
            D,
            L,
            n,
            codes,
            J,
            grid,
            target_index,
            target_weights,
            X,
            rng,
            folds,
            n_folds,
        ) = self._initial_inputs(data, seed, folds=folds, plan=plan)
        shape = self._memory_shape(
            n,
            J,
            grid.size,
            target_weights,
            L.shape[1],
            folds,
            censoring_pairs(T, D, grid, self._last_target()),
        )
        gap = np.diff(np.unique(T))
        shift = 0.5 * float(gap.min()) if gap.size else 0.5
        # Every hazard is fitted on the window the targets read, up to the last target time
        # or restricted horizon: follow-up after it enters no fit.  A row followed past it ends
        # there with no event, and a censoring at it is not one the targets read (they divide
        # by the retention just before each time), so the censoring fit stops short of it.
        # Read through, an administrative end of follow-up would enter the censoring fit as a
        # mass of censorings at one time and bend a proportional hazards fit on the window.
        last = self._last_target()
        beyond = last < T
        fit_time = np.minimum(T, last)
        censor_time = np.where(beyond, last, np.where(D > 0, T - shift, T))
        censored = (D == 0) & (last > T)
        hazard_library = tuple(seed_unset(member, seed) for member in self.hazard_library)
        censoring_library = tuple(seed_unset(member, seed) for member in self.censoring_library)

        block = chunk_size(n, J, grid.size)
        sources = tuple(HazardSource(X, folds, grid, block) for _ in codes)
        censoring_source = HazardSource(X, folds, grid, block)
        p1 = np.zeros(n)
        hazard_records: list[HazardSelection] = []
        censoring_record: HazardSelection | None = None
        propensity_record: PropensitySelection | None = None
        inner_labels: list[IntArray] = []
        kept_units = self._training_units
        if kept_units is not None:
            kept_units = np.asarray(kept_units, dtype=bool)
            if kept_units.shape != (n,):
                raise ValueError(
                    f"the learner checks' kept units cover {kept_units.size} rows; the data "
                    f"hold {n}"
                )
        # Every fold's inner labels are drawn first, in fold order, so the generator is read as
        # it always was; the fits below read no generator, so their order and threads change
        # nothing they return.
        fold_values = np.unique(folds)
        train_masks: list[np.ndarray] = []
        for position, fold in enumerate(fold_values):
            train = folds != fold if self.cross_fit else np.ones(n, dtype=bool)
            if plan is None:
                if kept_units is not None:
                    # The learner checks' share: every fit trains on the kept units of its
                    # rows, and the selections' inner folds are drawn on those units.
                    train = train & kept_units
                inner = _stratified_folds(D[train], self.learner_folds, rng)
            else:
                inner = plan.inner[position].copy()
                if inner.shape != (int(train.sum()),):
                    raise ValueError(
                        "a frozen fold plan's inner labels do not fit its outer labels"
                    )
                if kept_units is not None:
                    # The plan's inner labels restricted to the kept units: the selections'
                    # inner folds on the kept units, and the plan itself at share 1. The
                    # restriction is nested across shares; at a small share an inner fold can
                    # lose every event, and that refit fails and is counted as failed.
                    inner = inner[kept_units[train]]
                    train = train & kept_units
            inner_labels.append(inner.copy())
            train_masks.append(train)
        # One job per fold and model: each cause's hazard, the censoring hazard, the treatment.
        jobs = [
            (position, kind)
            for position in range(fold_values.size)
            for kind in (*range(J), "censoring", "treatment")
        ]

        def fit_job(k: int) -> Any:
            position, kind = jobs[k]
            fold = fold_values[position]
            predict = folds == fold
            train = train_masks[position]
            inner = inner_labels[position]
            if kind == "treatment":
                return _fit_propensity(self.treatment_learner, L, A, train, predict, inner, seed)
            Xt = X[train]
            if kind == "censoring":
                return select_hazard(
                    censoring_library,
                    Xt,
                    censor_time[train],
                    censored[train].astype(float),
                    inner,
                )
            return select_hazard(
                hazard_library,
                Xt,
                fit_time[train],
                ((D[train] == codes[kind]) & ~beyond[train]).astype(float),
                inner,
            )

        threads = self._threads()
        # A learner the package does not ship is never entered by two threads at once, as in
        # the walk (``_chunked._LEARNER_LOCK``): its jobs hold the lock, and the shipped
        # learners' jobs run beside them.
        shipped = (CoxHazard, StratifiedNelsonAalen)
        foreign = {
            "cause": any(type(member) not in shipped for member in hazard_library),
            "censoring": any(type(member) not in shipped for member in censoring_library),
            "treatment": self.treatment_learner is not None,
        }

        def limited(k: int) -> Any:
            # Threads across fits, and each fit at the thread setting in force
            # (``learners._threads``), so at an integer setting a fit's BLAS reductions are
            # the same whatever runs beside it.
            kind = jobs[k][1]
            lock = foreign[kind if isinstance(kind, str) else "cause"]
            with thread_limit(), _LEARNER_LOCK if lock else contextlib.nullcontext():
                return fit_job(k)

        fitted: list[Any] = [None] * len(jobs)

        def keep(k: int, value: Any) -> None:
            fitted[k] = value

        # One batch: every result is kept below anyway, and a batch boundary would make every
        # thread wait for the slowest fit of its batch.
        for_blocks(len(jobs), limited, keep, threads, batch=len(jobs))
        for (position, kind), value in zip(jobs, fitted, strict=True):
            fold = fold_values[position]
            predict = folds == fold
            first = fold == folds.min()
            if kind == "treatment":
                p1[predict], chosen = value
                if first:
                    propensity_record = chosen
            elif kind == "censoring":
                censoring_source.add(fold, predict, value.model)
                if first:
                    censoring_record = value
            else:
                sources[kind].add(fold, predict, value.model)
                if first:
                    hazard_records.append(value)
        assert censoring_record is not None
        hazards = InitialHazards(sources, censoring_source)

        # One pass over the blocks: the checks on the initial fit, the times where some hazard
        # jumps, and the censoring readers the record stores.  No estimate reads the latter.
        pi = np.stack([1.0 - p1, p1])
        # S_c(t_k-) multiplies over the observed times strictly before t_k.
        before = np.searchsorted(grid, self.horizons, side="left") - 1
        # S_c just before each row's own time (strictly before, as the targets read), at the
        # arm it received; a time past the grid's end reads the grid's last time.
        own = np.minimum(np.searchsorted(grid, T, side="left"), grid.size - 1)
        # The last grid time at or before each row's own time, the last at which the score
        # divides the row's residual by its survival at the received arm.
        through = np.minimum(np.searchsorted(grid, T, side="right") - 1, grid.size - 1)
        retention_at_targets = np.empty((2, n, len(self.horizons)))
        retention_at_time = np.empty(n)
        retention_at_time_other = np.empty(n)
        retention_through_time = np.empty(n)
        # The all-cause survival and the cause risks at the received arm, which the censored
        # PIT and the time-t risk table read (survival/diagnostics.py).
        survival_before_time = np.empty(n)
        survival_through_time = np.empty(n)
        risk_at_targets = np.zeros((J, n, len(self.horizons)))
        # Which grid times each target time's risk sums over.
        upto = (np.arange(grid.size)[:, None] <= target_index[None, :]).astype(float)
        lowest = np.empty(n)
        jumping = np.zeros(grid.size, dtype=bool)
        combined = False
        # Rows whose survival at the received arm falls below SURVIVAL_UNDERFLOW by their own
        # time, and the deep pairs: those whose survival at the grid's end does.
        low_received = 0
        deep_pairs = 0
        # The (unit, arm) pairs with a cell the jump bound scaled, those with such a cell at the
        # received arm while the unit is at risk, and per arm and cause whether the cause jumped
        # at a scaled cell.
        bounded_pairs = np.zeros((2, n), dtype=bool)
        bounded_at_risk = np.zeros((2, n), dtype=bool)
        bounded_causes = np.zeros((2, len(codes)), dtype=bool)
        bounded_times = 0
        # The censoring steps of each row's cumulative inverse-weight member (X132 plan C 2.2).
        steps = StepRecorder(
            A,
            T,
            D,
            grid,
            p1,
            self._floor(n),
            self._last_target(),
            fold=folds if n_folds > 1 else None,
        )
        for k, (lo, hi) in enumerate(blocks(n, block)):
            dlam, scaled = hazards.bounded_jumps(lo, hi)
            if scaled is not None:
                bounded_pairs[:, lo:hi] = scaled.any(axis=-1)
                bounded_times = max(bounded_times, int(scaled.sum(axis=-1).max()))
                factual = A[None, lo:hi, None] == np.arange(2)[:, None, None]
                followed = T[None, lo:hi, None] >= grid[None, None, :]
                bounded_at_risk[:, lo:hi] = (scaled & factual & followed).any(axis=-1)
                bounded_causes |= ((dlam > 0) & scaled[:, None]).any(axis=(2, 3))
                del factual, followed, scaled
            if (
                k == 0
                and hazards.calls_model
                and not (
                    np.array_equal(dlam, hazards.jumps(lo, hi), equal_nan=True)
                    and np.array_equal(
                        hazards.censoring_jumps(lo, hi),
                        hazards.censoring_jumps(lo, hi),
                        equal_nan=True,
                    )
                )
            ):
                raise MethodConfigurationError(
                    "A hazard learner whose predictions change between calls cannot be "
                    "replayed: the continuous-time engine rebuilds each block of units' initial "
                    "hazards from the fitted model whenever the walk needs them, so "
                    "cumulative_hazard must return the same values for the same rows on every "
                    "call, each row predicted from that row alone."
                )
            total = dlam.sum(axis=1)
            # Both checks read the fitted hazards on these data, so a draw that trips one is a
            # data failure (recorded by a study), not an unsupported composition.  The jump
            # bound has scaled every finite combined jump of one or more, so only an infinite
            # one reaches one here.
            combined = combined or bool(np.any(total >= 1.0))
            survival = np.cumprod(1.0 - total, axis=-1)
            deep_pairs += int(_targeting.deep_rows(survival).sum())
            # A row with no grid time by its own time divides by no survival.
            rows = np.arange(hi - lo)
            reached = through[lo:hi] >= 0
            at_time = survival[A[lo:hi], rows, np.maximum(through[lo:hi], 0)]
            low_received += int(np.sum(reached & (at_time < SURVIVAL_UNDERFLOW)))
            del rows, reached, at_time
            # A NaN jump is not zero, so its time stays on the walk's grid.
            jumping |= (dlam != 0).any(axis=(0, 1, 2))
            rows = np.arange(hi - lo)
            arm = A[lo:hi]
            first = own[lo:hi] == 0
            survival_before_time[lo:hi] = np.where(
                first, 1.0, survival[arm, rows, np.maximum(own[lo:hi] - 1, 0)]
            )
            survival_through_time[lo:hi] = survival[arm, rows, through[lo:hi]]
            if not combined:
                # F_j(t_k) sums S(u-) dLambda_j(u) over the grid times u <= t_k, at the arm
                # each row received. One einsum per arm holds no (J, block, M) temporary, so
                # the pass stays within the memory model's initial phase.
                for a in (0, 1):
                    mask = (arm == a).astype(float)
                    risk_at_targets[:, lo:hi] += np.einsum(
                        "r,rm,jrm,mk->jrk",
                        mask,
                        survival[a, :, :-1],
                        dlam[a, :, :, 1:],
                        upto[1:],
                    ) + np.einsum("r,jr,k->jrk", mask, dlam[a, :, :, 0], upto[0])
            del dlam, total, survival
            retention = np.cumprod(
                1.0 - np.clip(hazards.censoring_jumps(lo, hi), 0.0, 1.0), axis=-1
            )
            retention_before = np.concatenate(
                [np.ones((2, hi - lo, 1)), retention[..., :-1]], axis=-1
            )
            product = pi[:, lo:hi, None] * retention_before
            lowest[lo:hi] = product.min(axis=(0, 2))
            at_targets = retention[..., np.maximum(before, 0)]
            at_targets[..., before < 0] = 1.0
            retention_at_targets[:, lo:hi] = at_targets
            retention_at_time[lo:hi] = retention_before[A[lo:hi], rows, own[lo:hi]]
            retention_at_time_other[lo:hi] = retention_before[1 - A[lo:hi], rows, own[lo:hi]]
            retention_through_time[lo:hi] = retention[A[lo:hi], rows, through[lo:hi]]
            steps.first(lo, hi, retention)
            del retention, retention_before, product, at_targets
        if combined:
            raise DataError(
                "An initial hazard fit puts an infinite hazard jump at some time, so the "
                "product-limit survival is not defined there and no bound can keep a share of "
                "each cause. Check the hazard learner's cumulative_hazard for overflow, or "
                "choose earlier target times or restricted horizons, or a smaller hazard library."
            )
        if low_received:
            units = "unit" if low_received == 1 else "units"
            message = (
                f"The initial survival of {low_received} {units} at the arm each received "
                f"falls below {SURVIVAL_UNDERFLOW:.0e} by its own observed time, while the unit "
                "is still followed. The score divides the unit's residual by that survival, and "
                "double precision cannot hold the quotient: the fitted hazard drives the "
                "survival of an observed unit to zero. Check the hazard learner's fit at those "
                "units, or choose an earlier last target time or restricted horizon."
            )
            if bounded_at_risk.any():
                # A refused fit returns nothing to warn about, so the refusal names the bound.
                message += " " + jump_bound_underflow_text(int(bounded_pairs.sum()), bounded_times)
            raise DataError(message)
        if bounded_pairs.any():
            _warn(
                jump_bound_text(
                    [int(count) for count in bounded_pairs.sum(axis=1)],
                    int(bounded_at_risk.sum()),
                    arm_labels,
                    tuple(
                        tuple(causes[code] for j, code in enumerate(codes) if bounded_causes[a, j])
                        for a in (0, 1)
                    ),
                ),
                PositivityWarning,
            )
        # The second loop over the blocks: each row's censoring steps in the bins the first
        # pass's histogram set.
        steps.set_edges()
        for lo, hi in blocks(n, block):
            # In place, so the block holds one (2, b, M) array beside the recorder's chunk.
            jumps = hazards.censoring_jumps(lo, hi)
            np.clip(jumps, 0.0, 1.0, out=jumps)
            np.subtract(1.0, jumps, out=jumps)
            steps.second(lo, hi, np.cumprod(jumps, axis=-1, out=jumps))
            del jumps
        observed = T[D > 0]
        kept = walk_grid(grid, jumping, observed, target_index)
        initial = _Initial(
            n=n,
            T=T,
            A=A,
            arm_labels=arm_labels,
            causes=causes,
            grid=grid,
            target_index=target_index,
            target_weights=target_weights,
            folds=folds,
            n_folds=n_folds,
            p1=p1,
            retention_at_targets=retention_at_targets,
            retention_at_time=retention_at_time,
            retention_at_time_other=retention_at_time_other,
            retention_through_time=retention_through_time,
            survival_before_time=survival_before_time,
            survival_through_time=survival_through_time,
            risk_at_targets=risk_at_targets,
            hazard_records=tuple(hazard_records),
            censoring_record=censoring_record,
            propensity_record=propensity_record,
            D=D,
            memory=shape,
            hazards=hazards,
            kept=kept,
            block=block,
            censoring_steps=steps.build(),
            hazard_columns=hazard_columns(self.hazard_library, L.shape[1]),
            censoring_columns=hazard_columns(self.censoring_library, L.shape[1]),
            lowest=lowest,
            jump_bounded=bounded_pairs if bounded_pairs.any() else None,
            jump_bound_at_risk=int(bounded_at_risk.sum()),
            underflow_share=deep_pairs / (2 * n),
            # Risks first, then restricted means, in the order of the weight rows.
            shares=tuple(
                float(np.mean(observed <= time))
                for time in (*self.horizons, *self.restricted_horizons)
            ),
            rng_state=rng.bit_generator.state if plan is None else copy.deepcopy(plan.rng_state),
            plan=FoldPlan(
                outer=folds.copy(),
                inner=tuple(inner_labels),
                rng_state=(
                    copy.deepcopy(rng.bit_generator.state)
                    if plan is None
                    else copy.deepcopy(plan.rng_state)
                ),
            ),
        )
        return initial

    def _target(
        self,
        initial: _Initial,
        floor: float,
        *,
        settings: Mapping[str, Any],
    ) -> tuple[dict[str, ParameterEstimate], ContinuousSurvivalRecord, Any]:
        """Run the walk from ``initial`` with the weights bounded below by ``floor``.

        ``settings`` holds the values of the keys of :data:`MEASURED_DEFAULTS` the support of
        each estimate reads.  The walk runs over blocks of units (:mod:`._chunked`); the
        blocks it keeps between passes follow the memory budget, which changes how long the
        walk runs and never what it returns.
        """
        n, A, grid = initial.n, initial.A, initial.grid
        bounded_pairs = 0 if initial.jump_bounded is None else int(initial.jump_bounded.sum())
        plan = _FitPlan(initial, floor)
        cutoff = default_cutoff(n) if self.tol is None else float(self.tol)
        rng = np.random.default_rng()
        rng.bit_generator.state = initial.rng_state
        off_grid = _OffGrid(plan, rng)
        # The switched variance's predictable variation reads the targeted jumps on the full
        # grid, a buffer of units at a time, in the final pass.
        variation = _Predictable(plan) if self.variance == "switched" else None
        readers = [off_grid.add] if off_grid.active else []
        if variation is not None:
            readers.append(variation.take)

        def final(k: int, lo: int, hi: int, state: Any) -> Callable[[], None]:
            # Runs on a walk thread; what each reader returns is called in block order on the
            # calling thread, so the sums never depend on n_jobs.
            thens = [reader(k, lo, hi, state) for reader in readers]

            def commit() -> None:
                for then in thens:
                    then()

            return commit

        run = _chunked.run_walk(
            plan,
            cutoff=cutoff,
            norm=self.norm,
            step=self.step_size,
            max_steps=self.max_iter,
            tilt=self.tilt,
            resident=resident_blocks(plan, self.max_memory_bytes),
            final=final if readers else None,
            n_jobs=plan.shape["n_jobs"],
            own_floor=initial.jump_bounded,
        )
        result = run.result
        # Only the means and influence curves are read from here on; a walk that kept its one
        # block returns its curves on the walk's grid.
        result.dlam = _EMPTY
        result.evaluation = replace(result.evaluation, survival=_EMPTY, incidence=_EMPTY)
        off_grid_share = off_grid.share(cutoff)
        predictable = None if variation is None else variation.matrix()
        del variation
        if not result.converged:
            worst = np.argsort(-result.standardized_score)[:3]
            _warn(
                f"The targeting walk stopped after {result.steps} steps without reaching the "
                f"cutoff {cutoff:.3g}; the largest standardized scores are "
                + ", ".join(f"{result.standardized_score[p] / cutoff:.3g}x" for p in worst)
                + " the cutoff. The estimate is kept and the record lists every target.",
                ConvergenceWarning,
            )
        record = ContinuousSurvivalRecord(
            hazards=initial.hazard_records,
            censoring=initial.censoring_record,
            propensity=initial.propensity_record,
            steps=result.steps,
            halvings=result.halvings,
            converged=result.converged,
            cutoff=cutoff,
            standardized_score=tuple(float(v) for v in result.standardized_score),
            initial_psi=tuple(float(v) for v in result.initial.psi),
            bounded_share=plan.bounded_share,
            last_time_floor_share=plan.last_time_floor_share,
            jump_bound_share=bounded_pairs / (2 * n),
            jump_bound_at_risk_share=initial.jump_bound_at_risk / (2 * n),
            survival_underflow_share=initial.underflow_share,
            frozen_share=result.frozen_share,
            off_grid_share=off_grid_share,
            cross_fitted=self.cross_fit,
            n_folds=initial.n_folds,
            grid_size=int(grid.size),
            arm=A.copy(),
            p1=initial.p1.copy(),
            retention_before=initial.retention_at_targets.copy(),
            weight_floor=float(floor),
            retention_at_time=initial.retention_at_time.copy(),
            retention_at_time_other=initial.retention_at_time_other.copy(),
            survival_before_time=initial.survival_before_time.copy(),
            survival_through_time=initial.survival_through_time.copy(),
            retention_through_time=initial.retention_through_time.copy(),
            risk_at_targets=initial.risk_at_targets.copy(),
            grid_end=float(grid[-1]),
            censoring_steps=initial.censoring_steps,
            hazard_columns=initial.hazard_columns,
            censoring_columns=initial.censoring_columns,
        )
        J = len(initial.causes)
        restricted = self.restricted_horizons

        nuisances_donsker = donsker((*self.hazard_library, *self.censoring_library))

        def support(scale: str, q: int, relative_sd: float) -> Support:
            return continuous_survival_support(
                scale=scale,
                event_share=initial.shares[q],
                n=n,
                causes=J,
                cross_fitted=self.cross_fit,
                settings=settings,
                restricted=q >= len(self.horizons),
                restricted_horizons=len(restricted),
                variance_rel_sd=relative_sd,
                past_last_time=bool(restricted) and max(restricted) > max(self.horizons),
                jump_bound_pairs=bounded_pairs,
                donsker_nuisances=nuisances_donsker,
            )

        estimates, covariance = build_estimates(
            result,
            initial.arm_labels,
            initial.causes,
            self.horizons,
            n=n,
            alpha=self.alpha,
            support=support,
            restricted=restricted,
            event_shares=initial.shares,
            jumps=bounded_pairs,
            solved=result.converged,
            same_rows=not self.cross_fit and not nuisances_donsker,
            predictable=predictable,
        )
        return estimates, record, covariance


@dataclass(frozen=True)
class FoldPlan:
    """Every fold draw of one fit, so a refit can reuse them instead of drawing.

    Parameters
    ----------
    outer : ndarray
        One outer cross-fitting label per row; one label on an in-sample fit.
    inner : tuple of ndarray
        Per outer fold, in label order, the selection fold of each training row.
    rng_state : mapping
        The generator state after the nuisance phase, from which the off-grid draws start.
        No nuisance fit draws from the generator, so it is the state after the last fold draw.
    """

    outer: IntArray
    inner: tuple[IntArray, ...]
    rng_state: Mapping[str, Any]


@dataclass
class _Initial:
    """What every walk of one fit reads: the nuisance fits and the fixed per-unit arrays.

    ``hazards`` rebuilds the initial hazard jumps of any block of units from the fitted
    models.  ``kept`` holds the grid positions the walk runs on (the event-support grid), and
    ``block`` the units per block.  ``lowest`` is each unit's smallest
    :math:`\\hat\\pi(a \\mid L)\\hat S_c(u^- \\mid a, L)` over both arms and the grid, which a
    truncation curve reads.  ``jump_bounded`` holds the ``(2, n)`` (unit, arm) pairs with a
    cell the jump bound scaled (:func:`~._chunked.bound_jumps`), ``None`` when it scaled none,
    and ``jump_bound_at_risk`` how many of them have such a cell at the received arm while the
    unit is at risk.  ``underflow_share`` is the share of (unit, arm) pairs whose survival at
    the grid's end is below :data:`SURVIVAL_UNDERFLOW`.  ``rng_state`` is the generator state
    after the nuisance phase, from which every walk's off-grid draws start.
    """

    n: int
    T: FloatArray
    A: IntArray
    D: IntArray
    arm_labels: tuple[str, str]
    causes: dict[int, str]
    grid: FloatArray
    target_index: IntArray
    target_weights: FloatArray
    folds: IntArray
    n_folds: int
    p1: FloatArray
    retention_at_targets: FloatArray
    retention_at_time: FloatArray
    retention_at_time_other: FloatArray
    retention_through_time: FloatArray
    survival_before_time: FloatArray
    survival_through_time: FloatArray
    risk_at_targets: FloatArray
    hazard_records: tuple[HazardSelection, ...]
    censoring_record: HazardSelection
    propensity_record: PropensitySelection | None
    memory: dict[str, Any]
    hazards: InitialHazards
    kept: IntArray
    block: int
    lowest: FloatArray
    jump_bounded: np.ndarray | None
    jump_bound_at_risk: int
    underflow_share: float
    shares: tuple[float, ...]
    rng_state: Mapping[str, Any]
    plan: FoldPlan
    censoring_steps: CensoringSteps
    hazard_columns: float
    censoring_columns: float


class _FitPlan:
    """The blocks of one walk of a fit: each block's inputs on the walk's grid at one floor."""

    def __init__(self, initial: _Initial, floor: float) -> None:
        self.fit = initial
        self.floor = float(floor)
        self.n = initial.n
        J = len(initial.causes)
        Q = initial.target_weights.shape[0]
        self.n_targets = 2 * J * Q
        self.bounds = blocks(initial.n, initial.block)
        grid, kept = initial.grid, initial.kept
        self.reduced = kept.size < grid.size
        self.times = grid[kept]
        self.dropped = np.ones(grid.size, dtype=bool)
        self.dropped[kept] = False
        # A kept time preceded by a dropped one; a trailing run of dropped times carries no
        # target weight after it, so its direction is zero.
        previous = np.concatenate([[-1], kept[:-1]])
        self._gap_ends = np.flatnonzero(kept - previous > 1)
        weights = initial.target_weights
        points = _point_rows(weights)
        self.expand: IntArray | None = None
        self.kept: IntArray | None = None
        if not self.reduced:
            self.weights = weights
        elif points:
            # A risk's weight row is one at a kept time, so the reduced row picks it exactly.
            self.weights = np.take(weights, kept, axis=-1)
        else:
            # A restricted mean's weights sit on dropped times too: its sums run on the full
            # grid, reading the reduced curves through ``expand``.
            self.weights = weights
            self.expand = np.searchsorted(kept, np.arange(grid.size), side="right") - 1
            self.kept = kept
        self.pi = np.stack([1.0 - initial.p1, initial.p1])
        #: The memory model's arguments for this walk: its grid, blocks and target weights.
        self.shape = {
            **initial.memory,
            "kept": int(kept.size),
            "block": int(initial.block),
            "restricted": self.expand is not None,
        }
        self._largest_dropped = np.zeros((2, initial.n))
        self._counted = np.zeros(len(self.bounds), dtype=bool)
        self._bounded = self._relevant = self._last = 0
        # Blocks may be built on several threads; the counts are sums of integers, so only
        # their updates need the lock.
        self._count = threading.Lock()

    def _weight(self, k: int) -> FloatArray:
        """``(2, c, M)`` the bounded inverse weight of block ``k`` on the full grid."""
        lo, hi = self.bounds[k]
        product = self._product(lo, hi)
        if not self._counted[k]:
            initial = self.fit
            self._counted[k] = True
            factual = initial.A[None, lo:hi, None] == np.arange(2)[:, None, None]
            reach = initial.T[None, lo:hi, None] >= initial.grid[None, None, :]
            relevant = factual & reach
            counts = (
                int(np.count_nonzero(relevant)),
                int(np.count_nonzero(product[relevant] < self.floor)),
                int(np.count_nonzero(product[..., -1] < self.floor)),
            )
            del factual, reach, relevant
            with self._count:
                self._relevant += counts[0]
                self._bounded += counts[1]
                self._last += counts[2]
        return self._inverse(lo, hi, product)

    def _inverse(self, lo: int, hi: int, product: FloatArray) -> FloatArray:
        """``(2, hi - lo, M)`` the inverse weights of units ``lo:hi`` from their product."""
        return 1.0 / np.maximum(product, self.floor)

    def _product(self, lo: int, hi: int) -> FloatArray:
        """``(2, hi - lo, M)`` the propensity times the censoring retention just before."""
        retention = np.cumprod(
            1.0 - np.clip(self.fit.hazards.censoring_jumps(lo, hi), 0.0, 1.0), axis=-1
        )
        retention_before = np.concatenate([np.ones((2, hi - lo, 1)), retention[..., :-1]], axis=-1)
        del retention
        return self.pi[:, lo:hi, None] * retention_before

    @property
    def bounded_share(self) -> float:
        """Received-arm cells while followed whose product the floor raised, over all blocks."""
        assert self._counted.all()
        return self._bounded / self._relevant if self._relevant else 0.0

    @property
    def last_time_floor_share(self) -> float:
        """Pairs whose product at the grid's end is below the floor, over all blocks."""
        assert self._counted.all()
        return self._last / (2 * self.n)

    def problem(self, k: int) -> Problem:
        """The fixed inputs of block ``k`` on the walk's grid.

        Parameters
        ----------
        k : int
            The block.

        Returns
        -------
        Problem
            The block's inputs.
        """
        lo, hi = self.bounds[k]
        initial = self.fit
        weight = self._weight(k)
        if self.reduced:
            self._largest_dropped[:, lo:hi] = weight[..., self.dropped].max(axis=-1)
            weight = np.take(weight, initial.kept, axis=-1)
        T, D = initial.T[lo:hi], initial.D[lo:hi]
        at_risk = T[:, None] >= self.times[None, :]
        events = np.stack(
            [(T[:, None] == self.times[None, :]) & (D[:, None] == code) for code in initial.causes]
        )
        return Problem(
            initial.A[lo:hi], at_risk, events, weight, self.weights, self.expand, self.kept
        )

    def initial(self, k: int) -> FloatArray:
        """``(2, J, c, M)`` the initial jumps of block ``k`` on the walk's grid.

        Parameters
        ----------
        k : int
            The block.

        Returns
        -------
        ndarray
            The jumps.
        """
        lo, hi = self.bounds[k]
        jumps = self.fit.hazards.jumps(lo, hi)
        # np.take keeps the block C-ordered, as the dense arrays are.
        return np.take(jumps, self.fit.kept, axis=-1) if self.reduced else jumps

    def dropped_weight(self, k: int) -> FloatArray | None:
        """``(2, c)`` each pair's largest weight at a dropped time, ``None`` with none dropped.

        Parameters
        ----------
        k : int
            The block.

        Returns
        -------
        ndarray or None
            The largest weights.
        """
        if not self.reduced:
            return None
        lo, hi = self.bounds[k]
        return self._largest_dropped[:, lo:hi]

    def gap_ends(self) -> IntArray:
        """The walk-grid times that a run of dropped times precedes.

        Returns
        -------
        ndarray
            Positions on the walk's grid.
        """
        return self._gap_ends

    def overflow(
        self, k: int, units: IntArray, state: Any, v: FloatArray, step: float
    ) -> np.ndarray | None:
        """``(2, len(units))`` the pairs whose dense increment overflows at a dropped time.

        The direction of the units is computed on the full grid with the dense operations,
        from the block's curves read at every full-grid time.

        Parameters
        ----------
        k : int
            The block.
        units : ndarray
            Positions within the block.
        state : _State
            The block's current hazards and curves.
        v : ndarray
            ``(P,)`` the direction in target space.
        step : float
            The step size.

        Returns
        -------
        ndarray or None
            The overflowing pairs.
        """
        lo, hi = self.bounds[k]
        initial = self.fit
        expand = np.searchsorted(initial.kept, np.arange(initial.grid.size), side="right") - 1
        weights = state.problem.target_weights
        if state.problem.expand is None:
            # The walk's own weight rows, read on the full grid (zero at the dropped times).
            weights = np.zeros((weights.shape[0], initial.grid.size))
            weights[:, initial.kept] = state.problem.target_weights
        out = np.zeros((2, units.size), dtype=bool)
        # The units run in runs of rows short enough that the full-grid arrays of one run stay
        # within a block's arrays on the walk's grid (memory model, ``overflow_rows``).
        rows = overflow_rows(hi - lo, initial.kept.size, initial.grid.size)
        for start in range(0, hi - lo, rows):
            inside = (units >= start) & (units < start + rows)
            if not inside.any():
                continue
            chosen = units[inside]
            survival = state.survival[:, chosen]
            padded = np.concatenate([np.ones((*survival.shape[:-1], 1)), survival], axis=-1)
            survival = np.take(padded, expand + 1, axis=-1)
            del padded
            # The jumps on the full grid: zero at every dropped time, as the dense walk's are.
            jumps = np.zeros((*state.jumps.shape[:2], chosen.size, initial.grid.size))
            jumps[..., initial.kept] = state.jumps[:, :, chosen]
            first, last = int(chosen.min()), int(chosen.max())
            span = (lo + first, lo + last + 1)
            weight = self._inverse(*span, self._product(*span))[:, chosen - first]
            at = lo + chosen
            at_risk = initial.T[at, None] >= initial.grid[None, :]
            events = np.zeros((len(initial.causes), *at_risk.shape), dtype=bool)
            full = Problem(initial.A[at], at_risk, events, weight, weights)
            light = _chunked._light(survival, _chunked.T._EMPTY)
            direction = _chunked.T._direction(full, light, v, jumps)
            del survival, jumps, light, weight, at_risk, events, full
            with np.errstate(over="ignore"):
                grows = np.isinf(np.exp(direction[..., self.dropped] * step))
            out[:, np.flatnonzero(inside)] = grows.any(axis=(1, 3))
            del direction, grows
        return out


class _Predictable:
    r"""The switched variance's predictable variation, accumulated in the final pass.

    The final pass hands over each block of the walk's targeted jumps on the walk's grid
    (:meth:`take`, on the block's thread), and :meth:`add` takes them in row order on the
    calling thread, so the result is the same bits for any ``n_jobs``.  They are copied into a
    buffer of :func:`~cleverly.survival._targeting.predictable_rows` units (sized by the full
    grid), cut where :func:`~cleverly.survival._targeting.predictable_covariance` cuts its
    blocks.  When the buffer is full its units' curves, bounded weight and floored ratio
    :math:`\min(1, \hat\pi \hat S_c / g_{\min})` are built and added to a
    :class:`~cleverly.survival._targeting.PredictableVariation`, so the pass holds one buffer
    and every unit's plug-ins, whatever the walk's blocks.

    The sums run on the walk's grid (X170-F3).  At a dropped time every jump is zero and no
    step moves it, so its multinomial covariance is zero: its clever covariates repeat the
    kept time's before it, finite where those are (a deep row's come from the recurrence), so
    it adds nothing, and a NaN jump at a kept time spreads through the later kept times as it
    does through the dropped ones.  The weights are read at the kept times from the full
    grid's censoring product, and each target's weights are summed onto the kept time before
    them, which gives every tail sum and plug-in of the full grid.  The matrix is the full
    grid's in exact arithmetic and to about ``1e-12`` in floating point, since the sums run in
    another order.
    """

    def __init__(self, plan: _FitPlan) -> None:
        initial = plan.fit
        self.plan = plan
        self.J = len(initial.causes)
        self.M = initial.grid.size
        Q = initial.target_weights.shape[0]
        # Sized by the full grid, so the buffer cuts where predictable_covariance's sum cuts.
        self.size = predictable_rows(self.J, Q, self.M)
        self.variation = PredictableVariation(initial.n, self.J, Q)
        self.start = 0
        self.buffer: FloatArray | None = None
        #: The grid the buffer holds: the walk's, or the full grid when the walk keeps it all.
        self.width = initial.kept.size if plan.reduced else self.M
        #: Each target's weights summed over each kept time and the dropped times after it,
        #: so that every tail sum and plug-in on the walk's grid is the full grid's.
        self.folded = (
            np.add.reduceat(initial.target_weights, initial.kept, axis=1)
            if plan.reduced
            else initial.target_weights
        )

    def take(self, k: int, lo: int, hi: int, state: Any) -> Callable[[], None]:
        """Hold block ``k``'s targeted jumps for :meth:`add`, which the walk calls in block order.

        Called on a walk thread; nothing is written here, so the buffer and the variation are
        only ever touched on the calling thread, in row order, whatever ``n_jobs``.

        Parameters
        ----------
        k : int
            The block.
        lo : int
            Its first unit.
        hi : int
            One past its last unit.
        state : _State
            Its targeted hazards.

        Returns
        -------
        callable
            Adds the block's jumps (:meth:`add`).
        """
        jumps = state.jumps

        def carry() -> None:
            self.add(k, lo, hi, jumps)

        return carry

    def add(self, k: int, lo: int, hi: int, jumps: FloatArray) -> None:
        """Copy block ``k``'s targeted jumps into the buffer, adding each buffer as it fills.

        Parameters
        ----------
        k : int
            The block.
        lo : int
            Its first unit.
        hi : int
            One past its last unit.
        jumps : ndarray
            ``(2, J, hi - lo, G)`` its targeted jumps on the walk's grid.
        """
        initial = self.plan.fit
        at = lo
        while at < hi:
            stop = min(self.start + self.size, initial.n)
            if self.buffer is None:
                self.buffer = np.empty((2, self.J, stop - self.start, self.width))
            end = min(hi, stop)
            rows = slice(at - self.start, end - self.start)
            self.buffer[:, :, rows] = jumps[:, :, at - lo : end - lo]
            at = end
            if end == stop:
                self._flush(stop)

    def _flush(self, stop: int) -> None:
        """Add the buffer's units ``self.start:stop`` and release it."""
        plan, initial = self.plan, self.plan.fit
        start, dlam = self.start, self.buffer
        assert dlam is not None
        self.buffer = None
        b = stop - start
        product = plan._product(start, stop)
        if plan.reduced:
            # The weights at the kept times, read from the full grid's censoring product.
            product = np.take(product, initial.kept, axis=-1)
        M = self.width
        weight = plan._inverse(start, stop, product)
        # pi S_c w^2 = w min(1, pi S_c / floor): the predictable variation reads the floored
        # weight squared, as P_n D^2 does.
        floored = product / plan.floor
        np.minimum(floored, 1.0, out=floored)
        del product
        # PredictableVariation reads the indicators' shapes only.
        problem = Problem(
            initial.A[start:stop],
            np.broadcast_to(np.zeros(1, dtype=bool), (b, M)),
            np.broadcast_to(np.zeros(1, dtype=bool), (self.J, b, M)),
            weight,
            self.folded,
        )
        # The curves are passed without a name here, so the incidences are released once the
        # plug-ins are read.
        self.variation.add(
            problem, Evaluation(_EMPTY, _EMPTY, _EMPTY, *curves(dlam)), dlam, floored
        )
        self.start = stop

    def matrix(self) -> FloatArray:
        """``(P, P)`` the second moments, once every unit has been added.

        Returns
        -------
        ndarray
            The matrix of :func:`~cleverly.survival._targeting.predictable_covariance` at the
            targeted jumps on the full grid.
        """
        return self.variation.matrix()


def walk_times(
    T: FloatArray, D: IntArray, grid: FloatArray, target_index: IntArray
) -> tuple[int, int]:
    """``(low, high)`` the walk grid's size as it can be known before any hazard is fitted.

    ``low`` is the event-support grid, every observed event time and target on the grid,
    which :func:`walk_grid` keeps whatever the hazards; a hazard model that jumps only at
    observed event times (the default Cox library) walks exactly it.  ``high`` is the full
    grid, which a hazard learner that jumps at every time walks.

    Parameters
    ----------
    T : ndarray
        ``(n,)`` the follow-up times.
    D : ndarray
        ``(n,)`` the event codes, ``0`` censored.
    grid : ndarray
        ``(M,)`` the full grid.
    target_index : ndarray
        The risks' positions on the grid.

    Returns
    -------
    tuple of int
        The two sizes.
    """
    support = np.isin(grid, T[D > 0])
    support[target_index] = True
    return int(support.sum()), int(grid.size)


def walk_grid(
    grid: FloatArray, jumping: np.ndarray, observed: FloatArray, target_index: IntArray
) -> IntArray:
    """The positions on the full grid that the walk keeps: the event-support grid.

    Every time where some initial hazard jumps (a NaN jump counts), some event is observed or
    a risk's target sits.  Elsewhere every jump is zero and stays zero along the walk, so the
    curves there repeat the last kept time's.

    Parameters
    ----------
    grid : ndarray
        ``(M,)`` the full grid.
    jumping : ndarray
        ``(M,)`` whether some initial hazard jump is not zero there.
    observed : ndarray
        The observed event times.
    target_index : ndarray
        The risks' positions on the grid.

    Returns
    -------
    ndarray
        The kept positions, increasing; every position with the grid reduction off.
    """
    if not _chunked.REDUCE_GRID:
        return np.arange(grid.size)
    support = jumping | np.isin(grid, observed)
    support[target_index] = True
    return np.flatnonzero(support)


def _point_rows(weights: FloatArray) -> bool:
    """Whether every weight row is a unit vector, a risk's."""
    return bool(np.all((weights == 0) | (weights == 1)) and np.all(weights.sum(axis=1) == 1))


def resident_blocks(plan: _FitPlan, max_memory_bytes: int | None) -> int:
    """The blocks a walk keeps between passes, the first ones in row order.

    Every block when the budget is unknown; otherwise as many as the memory model lets the
    budget hold beside the walk's fixed and working arrays.  It never refuses, and it changes
    only how often a pass rebuilds a block, never a result.

    Parameters
    ----------
    plan : _FitPlan
        The walk's blocks.
    max_memory_bytes : int or None
        The fit's budget.

    Returns
    -------
    int
        The kept blocks.
    """
    return resident_count(plan.shape, plan.bounds, max_memory_bytes)


class _OffGrid:
    """Item 10 Table 4: the share of random times at which the score equation holds.

    The random times are drawn before the walk from the generator state after the nuisance
    phase, and each block's rows are added in the final pass.  The means over units are carried
    across blocks in row order, the order of NumPy's mean over the first axis, and the
    influence curves are kept in one ``(n, 2J x times)`` array for their spread.
    """

    def __init__(self, plan: _FitPlan, rng: np.random.Generator) -> None:
        initial = plan.fit
        grid = initial.grid
        draws = np.sort(rng.uniform(0.0, float(grid[-1]), OFF_GRID_TIMES))
        index = np.searchsorted(grid, draws, side="right") - 1
        keep = index >= 0
        self.active = bool(keep.any())
        if not self.active:
            return
        if plan.reduced:
            # Each time reads the last kept grid time at or before it; a time before the first
            # kept one scores zero, as on the full grid.
            position = np.searchsorted(initial.kept, index[keep], side="right") - 1
            self.weights = np.zeros((position.size, initial.kept.size))
            inside = position >= 0
            self.weights[np.flatnonzero(inside), position[inside]] = 1.0
        else:
            self.weights = point_weights(index[keep], grid.size)
        self.n = initial.n
        self.width = 2 * len(initial.causes) * self.weights.shape[0]
        # Allocated in the final pass, so the walk does not hold it.
        self.spread: FloatArray | None = None
        self.parts: FloatArray | None = None
        self.plugins: FloatArray | None = None
        self._allocate = threading.Lock()

    def add(self, k: int, lo: int, hi: int, state: Any) -> Callable[[], None]:
        """Compute block ``k``'s rows at its targeted hazards; return what adds them.

        The block's influence rows are written in place; its sums are carried into the means
        by the returned callable, which the walk calls in block order.

        Parameters
        ----------
        k : int
            The block.
        lo : int
            Its first unit.
        hi : int
            One past its last unit.
        state : _State
            Its targeted hazards and curves.

        Returns
        -------
        callable
            Adds the block's parts and plug-ins to the sums carried over blocks.
        """
        shifted = replace(state.problem, target_weights=self.weights, expand=None, kept=None)
        parts, plugins = evaluate_rows(shifted, state.jumps, state.survival, state.incidence)
        with self._allocate:
            if self.spread is None:
                self.spread = np.empty((self.n, self.width))
        np.add(parts, plugins, out=self.spread[lo:hi])

        def carry() -> None:
            self.parts = _carried(self.parts, parts)
            self.plugins = _carried(self.plugins, plugins)

        return carry

    def share(self, cutoff: float) -> float:
        """The share of informative random times whose score is within the cutoff.

        Parameters
        ----------
        cutoff : float
            The walk's cutoff.

        Returns
        -------
        float
            The share, ``1.0`` when no time is informative.
        """
        if not self.active:
            return 1.0
        assert self.parts is not None and self.plugins is not None and self.spread is not None
        score = self.parts / self.n
        psi = self.plugins / self.n
        influence = self.spread
        influence -= psi
        np.square(influence, out=influence)
        sigma = np.sqrt(np.mean(influence, axis=0))
        self.spread = None
        #: The vectors the share read, kept for the tests that compare them to the dense walk's.
        self.vectors = (score, psi, sigma)
        informative = sigma > 0
        if not informative.any():
            return 1.0
        ok = np.abs(score[informative]) <= cutoff * sigma[informative]
        return float(np.mean(ok))


def _carried(total: FloatArray | None, rows: FloatArray) -> FloatArray:
    """The sum over the first axis of every row so far, added in row order."""
    if total is None:
        return rows.sum(axis=0)
    return np.concatenate([total[None, :], rows]).sum(axis=0)


@dataclass(frozen=True)
class _Units:
    """The row count the bootstrap draws from; a continuous-time fit has no clusters."""

    n: int
    cluster: None = None

    def subset(self, index: Any) -> Any:  # pragma: no cover - the draws never subset it
        raise NotImplementedError


def replicate_plan(
    index: IntArray,
    event: IntArray,
    *,
    cross_fit: bool,
    n_folds: int,
    learner_folds: int,
    seed: int,
) -> FoldPlan:
    """The fold plan of a bootstrap replicate: every fold drawn on its distinct units.

    The units of ``index`` are drawn into the outer folds stratified by their event code, as a
    fit draws its rows (:func:`_stratified_folds`), and within each outer fold's training units
    into the selections' inner folds, so every copy of a unit has its unit's outer and inner
    labels.  Drawn on rows instead, a copy could train a selection that validates its twin,
    and the cross-validated loss would favour the larger models on bootstrap samples (Cai and
    van der Laan 2020, Section 4).

    Parameters
    ----------
    index : ndarray
        ``(n,)`` the original row of each resampled row, repeats kept.
    event : ndarray
        ``(n,)`` the event code of each resampled row.
    cross_fit : bool
        Whether the replicate is cross-fitted; otherwise every row takes outer label ``0``.
    n_folds : int
        The outer folds of a cross-fitted replicate.
    learner_folds : int
        The selections' inner folds.
    seed : int
        The replicate's seed, from which the draws start.

    Returns
    -------
    FoldPlan
        The outer label of each resampled row, each outer fold's inner labels of its training
        rows, and the generator state after the draws.
    """
    units, inverse = np.unique(np.asarray(index), return_inverse=True)
    unit_event = np.empty(units.size, dtype=int)
    unit_event[inverse] = np.asarray(event, dtype=int)
    rng = np.random.default_rng(seed)
    if cross_fit:
        unit_outer = _stratified_folds(unit_event, n_folds, rng)
    else:
        unit_outer = np.zeros(units.size, dtype=int)
    outer = unit_outer[inverse]
    inner = []
    for fold in np.unique(outer):
        training = unit_outer != fold if cross_fit else np.ones(units.size, dtype=bool)
        unit_inner = np.full(units.size, -1, dtype=int)
        unit_inner[training] = _stratified_folds(unit_event[training], learner_folds, rng)
        rows = outer != fold if cross_fit else np.ones(outer.size, dtype=bool)
        inner.append(unit_inner[inverse][rows])
    return FoldPlan(
        outer=outer, inner=tuple(inner), rng_state=copy.deepcopy(rng.bit_generator.state)
    )


def resample(data: Any, index: IntArray) -> Any:
    """The container of the rows ``index`` of ``data``, repeats kept, in that order.

    Parameters
    ----------
    data : ContinuousSurvivalData
        The fit's rows.
    index : ndarray
        The rows to take.

    Returns
    -------
    ContinuousSurvivalData
        The resampled container.
    """
    return replace(
        data,
        time=np.asarray(data.time)[index],
        event=np.asarray(data.event)[index],
        treatment=np.asarray(data.treatment)[index],
        baseline=np.asarray(data.baseline)[index],
    )


def _drawn_replicate(
    estimator: ContinuousSurvivalTMLE, data: Any, sequence: Any, seed: int
) -> tuple[dict[str, tuple[float, float]] | None, str | None, bool]:
    """:func:`_replicate` on the row index that ``sequence`` draws, as the shared bootstrap
    draws it (:func:`~cleverly.inference.bootstrap._bootstrap_draw`)."""
    return _replicate(estimator, data, _replicate_index(data, sequence), seed)


def _replicate_index(data: Any, sequence: Any) -> IntArray:
    """The row index of the replicate whose seed sequence is ``sequence``, as the shared
    bootstrap draws it (:func:`~cleverly.inference.bootstrap._bootstrap_draw`)."""
    from ..inference.bootstrap import _bootstrap_draw

    n = int(np.asarray(data.time).shape[0])
    return _bootstrap_draw(n, None, np.random.default_rng(sequence))[0]


def _replicate(
    estimator: ContinuousSurvivalTMLE, data: Any, index: IntArray, seed: int
) -> tuple[dict[str, tuple[float, float]] | None, str | None, bool]:
    """One bootstrap replicate: each estimate and standard error, or why the refit failed, and
    whether the engine's jump bound acted in the refit.

    The failures a resampled fit can legitimately raise are caught and named, so the fit can
    count them and give their reasons; none is redrawn.  Any other exception is a
    defect and propagates.
    """
    try:
        sample = resample(data, index)
        plan = replicate_plan(
            index,
            sample.event,
            cross_fit=estimator.cross_fit,
            n_folds=estimator.n_folds,
            learner_folds=estimator.learner_folds,
            seed=seed,
        )
        fit = estimator._copy(seed)._fit_data(sample, plan=plan)
    # The engine's refusals on the drawn data (a lost cause or event, an infinite jump, an
    # underflow, a memory refusal) are CleverlyErrors; a singular system in a learner raises
    # LinAlgError, and floating-point signals that a learner turns into errors raise
    # FloatingPointError.  A TypeError, IndexError or any other exception is a defect, and
    # counting it as a failed refit would hide it below the 1% share.
    except (CleverlyError, np.linalg.LinAlgError, FloatingPointError) as error:
        message = str(error).split(". ")[0].strip()
        return (
            None,
            f"{type(error).__name__}: {message}" if message else type(error).__name__,
            False,
        )
    values = {
        name: (float(estimate.psi), float(estimate.std_error))
        for name, estimate in fit.estimates.items()
    }
    return values, None, fit.record.jump_bound_share > 0
