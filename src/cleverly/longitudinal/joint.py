r"""The Deep LTMLE joint path: one network per outer fold for every node's nuisances.

``LTMLE(joint_learner=TDTransformer())`` replaces the untargeted fold recursions and the learned
mechanism factors of the cross-fitted iterated-mean ``LTMLE`` with the out-of-fold predictions
of one :class:`~cleverly.learners.torch.TDTransformer` per outer fold (Shirakawa, Li, Wu, Qiu,
Li, Zhao, Iso and van der Laan 2024, Section 4).  Nothing else changes: the shipped pooled
per-node fluctuation (:func:`~cleverly.longitudinal.sequential.fit_regimen`) targets the
network's sequential means, which is the source's Algorithm 3 with :math:`\hat Q_t` as the
offset, and the influence curve and the variance are the shipped ones.

**What the network supplies.**  For each regimen ``r`` and horizon ``k`` of the fit, a
:class:`~cleverly.longitudinal.sequential.StitchedInitial`:

- ``initial[t]``, the fold network's :math:`\hat Q^{r,k}_t` read in the regimen pass, on every
  held-out row at risk at ``t`` under ``r``.  A row with :math:`A_t \ne d_t` or
  :math:`C_t = 0` needs the regimen's value, so the observed-pass head is never read here;
- ``regression_target[t]``, :math:`Z^{r,k}_t` composed on each row from the same fold network's
  :math:`\hat Q^{r,k}_{t+1}`, and :math:`Y_k` at the horizon;
- ``constant_folds[t]``, the folds whose training targets at node ``t`` hold one value, 0 or 1,
  over that node's training followers, as the shipped recursion computes them.  In such a fold
  the held-out prediction is that value, the shipped constant fit;
- ``diagnostics``, empty: the per-fold training record goes to :class:`NetworkDiagnostics`.

and, through :class:`~cleverly.longitudinal.sequential.SuppliedFactors`, the treatment head
read in each regimen's pass as :math:`g_t(d_t \mid H_t)` and the censoring head as the retention
:math:`1 - \hat c_t`, unless ``treatment_learner=`` or ``censoring_learner=`` is set, which then
fits that factor as the shipped mechanism does.  A declared factor and a node with no censored
unit keep the shipped values.

**Cross-fitting.**  Fold ``k`` clones the learner and trains it on its training rows only;
early stopping and any validation split read those rows.  With one fold the network fits and
predicts every row.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.base import clone

from .._refusal import Refusal, RefusalReason
from .._typing import FloatArray, IntArray
from ..data.known_mechanism import tilts_node_declarations
from ..exceptions import CapabilityError
from ..learners._fitting import seed_unset
from ..learners._keeping import file_fit, held_out, inside_learner, kept_as
from ..learners.crossfit import Folds
from ..learners.torch.transformer import (
    JointPredictions,
    PanelTokens,
    censoring_position,
    covariate_position,
    outcome_position,
    treatment_position,
)
from ..utils.bounds import OutcomeScaler, combined_floor, resolve_outcome_floor
from ..utils.parallel import map_parallel
from ..utils.phases import phase
from .data import LongitudinalData
from .regimen import Plan, resolve_plans, resolve_regimens
from .sequential import (
    FoldRecursionCell,
    StitchedInitial,
    SuppliedFactors,
    _pseudo_outcome,
    constant_target,
    seed_carried,
    untargeted_fold_recursions,
)

__all__ = [
    "JointFit",
    "NetworkDiagnostics",
    "StackRecord",
    "StackSpec",
    "joint_fold_fits",
    "panel_tokens",
    "refuse_joint_data",
    "refuse_joint_plans",
    "refuse_joint_settings",
]

#: The prediction a row not at risk carries, as on the shipped recursion.
_FILLER = 0.5


@dataclass(frozen=True)
class NetworkDiagnostics:
    """What one outer fold's network training did.

    Parameters
    ----------
    fold : int
        The one-based outer fold.
    n_epochs : int
        Epochs run.
    best_epoch : int
        The epoch whose weights were kept.
    train_loss : tuple of float
        Weighted training loss after each epoch.
    validation_loss : tuple of float
        Weighted validation loss after each epoch; empty when nothing was held.
    member : int, default=0
        The network's index within the fold's ensemble (``TDTransformer(n_networks=...)``);
        ``0`` for a single network.
    """

    fold: int
    n_epochs: int
    best_epoch: int
    train_loss: tuple[float, ...]
    validation_loss: tuple[float, ...]
    member: int = 0


#: The grid of network weights the stacked initial chooses from at each node.
STACK_GRID: np.ndarray = np.linspace(0.0, 1.0, 101)

#: The relative risk improvement below which two grid points tie, and the larger weight stays.
_TIE = 1e-12


@dataclass(frozen=True)
class StackSpec:
    """What ``joint_initial="stack"`` needs beside the network: the shipped recursion's learners.

    Parameters
    ----------
    outcome_learner : object
        The resolved learner of the horizon regression.
    pseudo_learner : object
        The resolved learner of every earlier node's regression.
    alpha : float or "auto"
        The ``alpha`` of the targeting, whose interval both candidates are clipped into
        before they are combined.
    """

    outcome_learner: Any
    pseudo_learner: Any
    alpha: float | str


@dataclass(frozen=True)
class StackRecord:
    """How one ``(regimen, horizon)`` cell's stacked initial was chosen, node by node.

    Parameters
    ----------
    weights : dict of int to float
        By node, the weight ``w_t`` of the network's logit; ``1 - w_t`` is the recursion's.
    network_risk : dict of int to float
        By node, the network's held-out binary cross-entropy against the common target.
    recursion_risk : dict of int to float
        By node, the recursion's held-out binary cross-entropy against the common target.
    stacked_risk : dict of int to float
        By node, the stacked initial's held-out binary cross-entropy against the common target.
    network_constant_folds : dict of int to tuple of int
        By node, the one-based folds whose network fit is the training constant.
    recursion_constant_folds : dict of int to tuple of int
        By node, the one-based folds whose recursion fit is the training constant.
    """

    weights: dict[int, float]
    network_risk: dict[int, float]
    recursion_risk: dict[int, float]
    stacked_risk: dict[int, float]
    network_constant_folds: dict[int, tuple[int, ...]]
    recursion_constant_folds: dict[int, tuple[int, ...]]


@dataclass(frozen=True)
class JointFit:
    """The joint path's output for one draw.

    Parameters
    ----------
    stitched : dict
        By ``(regimen label, horizon)``, the stitched untargeted initial fit.
    supplied : SuppliedFactors or None
        The treatment and censoring heads, as out-of-fold factors.  The copy a result keeps
        holds ``None``: the fitted mechanism already carries the factors it read.
    networks : tuple of NetworkDiagnostics
        One per fold and ensemble member whose training returned a record, in fold order and
        then member order.
    stacks : dict
        Under ``joint_initial="stack"``, by ``(regimen label, horizon)``, how each node's
        stacked initial was chosen; empty otherwise.

    Notes
    -----
    The fitted fold networks are not held here.  Under ``keep_learners=True`` the result's
    ``fitted_learners["joint"]`` holds them by the fold each one held out.
    """

    stitched: dict[tuple[str, int], StitchedInitial]
    supplied: SuppliedFactors | None
    networks: tuple[NetworkDiagnostics, ...]
    stacks: dict[tuple[str, int], StackRecord] = field(default_factory=dict)


#: The refusal of a repeated outcome, by the fit and by :func:`panel_tokens` alike.
_REPEATED = Refusal(
    RefusalReason.API_REDIRECTION,
    "The joint learner's tokens carry a survival or end-of-follow-up outcome. A repeated "
    "outcome is part of the history of later nodes, which its layout does not encode.",
    alternative="Use `outcome_learner=`.",
)


def panel_tokens(data: LongitudinalData, *, scaler: OutcomeScaler | None = None) -> PanelTokens:
    """The tokens of a panel, as :class:`~cleverly.learners.torch.TDTransformer` reads them.

    One baseline token, then the covariate, treatment, censoring and outcome tokens of each
    node, each block stored at its own width (:meth:`PanelTokens.padded` pads them with zeros
    to the widest block).  A token the unit did not reach is
    masked and holds zeros: the covariate, treatment and censoring tokens of node ``t`` are
    observed on a unit still observed and event-free entering ``t``, and its outcome token on
    such a unit still observed after ``t``.

    Parameters
    ----------
    data : LongitudinalData
        A panel whose every treatment node is binary.
    scaler : OutcomeScaler or None
        The map of an end-of-study outcome onto ``[0, 1]``.  ``None`` uses the identity for a
        binary outcome and the observed range otherwise, as ``LTMLE`` does without
        ``q_bounds``.

    Returns
    -------
    PanelTokens
        The tokens and the indicators the loss reads.

    Raises
    ------
    ValueError
        When a treatment node is not binary.
    CapabilityError
        When the outcome is repeated, which the token layout does not encode.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from cleverly.longitudinal import LongitudinalData
    >>> from cleverly.longitudinal.joint import panel_tokens
    >>> rng = np.random.default_rng(0)
    >>> frame = pd.DataFrame(
    ...     {"W": rng.normal(size=40), "L1": rng.normal(size=40), "A1": rng.integers(0, 2, 40),
    ...      "L2": rng.normal(size=40), "A2": rng.integers(0, 2, 40),
    ...      "Y": rng.integers(0, 2, 40)}
    ... )
    >>> data = LongitudinalData.from_frame(
    ...     frame, outcome="Y", treatment=["A1", "A2"], baseline=["W"],
    ...     time_varying=[["L1"], ["L2"]],
    ... )
    >>> panel_tokens(data).padded().shape
    (40, 9, 1)
    """
    if data.is_repeated:
        raise CapabilityError.from_refusal(_REPEATED)
    for time in range(1, data.n_times + 1):
        if data.node_kind(time) != "categorical" or len(data.treatment_levels[time - 1]) != 2:
            raise ValueError(f"node {time} is not a binary treatment node")
    if scaler is None:
        scaler = (
            OutcomeScaler.identity()
            if data.family == "binomial" or data.is_survival
            else OutcomeScaler.from_outcome(data.observed_outcomes())
        )
    n, n_nodes = data.n, data.n_times
    length = 1 + 4 * n_nodes
    visible = np.zeros((n, length), dtype=bool)
    # C-ordered blocks: the scaling statistics and the row gathers read them by row.
    baseline = np.ascontiguousarray(np.nan_to_num(np.asarray(data.baseline, dtype=float)))
    visible[:, 0] = True
    uncensored = np.asarray(data.uncensored, dtype=bool)
    if data.event is not None:
        cumulative = np.asarray(data.event, dtype=bool)
        event = cumulative & ~np.concatenate([np.zeros((n, 1), dtype=bool), cumulative[:, :-1]], 1)
    else:
        event = np.zeros((n, n_nodes), dtype=bool)
    at_risk = np.zeros((n, n_nodes), dtype=bool)
    treatment = np.zeros((n, n_nodes))
    scalars = np.zeros((n, 3 * n_nodes))
    covariates = []
    for time in range(1, n_nodes + 1):
        entering = data.uncensored_through(time - 1) & data.event_free_through(time - 1)
        observed_after = entering & uncensored[:, time - 1]
        at_risk[:, time - 1] = entering
        codes = np.nan_to_num(np.asarray(data.treatment[:, time - 1], dtype=float))
        treatment[:, time - 1] = np.where(entering, codes, 0.0)
        block = np.nan_to_num(np.asarray(data.time_varying[time - 1], dtype=float))
        covariates.append(np.ascontiguousarray(np.where(entering[:, None], block, 0.0)))
        scalars[:, 3 * (time - 1)] = treatment[:, time - 1]
        scalars[:, 3 * (time - 1) + 1] = np.where(entering, uncensored[:, time - 1], 0.0)
        scalars[:, 3 * (time - 1) + 2] = np.where(observed_after, event[:, time - 1], 0.0)
        for position in (
            covariate_position(time),
            treatment_position(time),
            censoring_position(time),
        ):
            visible[:, position] = entering
        visible[:, outcome_position(time)] = observed_after
    if data.is_survival:
        final = np.zeros(n)
    else:
        observed = data.uncensored_through(n_nodes)
        raw = np.nan_to_num(np.asarray(data.outcome, dtype=float))
        final = np.where(observed, np.clip(scaler.scale(raw), 0.0, 1.0), 0.0)
    return PanelTokens(
        baseline=baseline,
        covariates=tuple(covariates),
        scalars=scalars,
        visible=visible,
        treatment=treatment,
        uncensored=uncensored & at_risk,
        event=event & at_risk & uncensored,
        at_risk=at_risk,
        final=final,
        survival=bool(data.is_survival),
        has_censoring=bool(data.censoring_names),
    )


def panel_inputs(
    data: LongitudinalData, regimens: Any, *, scaler: OutcomeScaler | None = None
) -> tuple[PanelTokens, np.ndarray, np.ndarray]:
    """What :meth:`~cleverly.learners.torch.TDTransformer.fit_panel` takes, for a whole panel.

    The direct route to a trained network, outside ``LTMLE``: fit one ``TDTransformer`` on
    these inputs, then read it with ``build_module()`` or ``predict_heads()``.  ``LTMLE``
    builds the same inputs and fits one network per fold's training rows.

    Parameters
    ----------
    data : LongitudinalData
        A panel whose every treatment node is binary.
    regimens : mapping or sequence
        Static arms or deterministic rules, as ``LTMLE``'s ``regimens=`` takes them.
    scaler : OutcomeScaler or None
        As :func:`panel_tokens`.

    Returns
    -------
    tokens : PanelTokens
        The tokens.
    followers : numpy.ndarray
        ``(R, n, T)``: unit ``i`` followed regimen ``r`` through node ``t``, stayed observed
        and, on a survival outcome, had no event before ``t``.
    arms : numpy.ndarray
        ``(R, n, T)`` each regimen's arm for each unit and node.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.datasets import make_longitudinal_survival
    >>> from cleverly.longitudinal import LongitudinalData
    >>> from cleverly.longitudinal.joint import panel_inputs
    >>> frame, _ = make_longitudinal_survival(n=50, seed=0)
    >>> data = LongitudinalData.from_frame(
    ...     frame,
    ...     outcome=["Y1", "Y2"],
    ...     treatment=["A1", "A2"],
    ...     baseline=["W1", "W2"],
    ...     time_varying=[[], ["L2"]],
    ...     censoring=["C1", "C2"],
    ... )
    >>> tokens, followers, arms = panel_inputs(data, {"always": 1, "never": 0})
    >>> followers.shape
    (2, 50, 2)
    """
    plans = resolve_plans(resolve_regimens(regimens, data.n_times), data)
    refuse_joint_plans(plans)
    arms, followers = _plan_inputs(data, plans)
    return panel_tokens(data, scaler=scaler), followers, arms


def _plan_inputs(data: LongitudinalData, plans: Sequence[Plan]) -> tuple[np.ndarray, np.ndarray]:
    """``(R, n, T)`` each plan's arms and followers."""
    arms = np.stack([np.nan_to_num(np.asarray(plan.values, dtype=float)) for plan in plans])
    followers = np.zeros(arms.shape, dtype=bool)
    for r, plan in enumerate(plans):
        masks = plan.masks(data)
        for time in range(1, data.n_times + 1):
            followers[r, :, time - 1] = masks.following(time)
    return arms, followers


def _fit_fold(
    learner: Any,
    tokens: PanelTokens,
    followers: np.ndarray,
    arms: np.ndarray,
    horizons: tuple[int, ...],
    weights: FloatArray,
    fold: int,
    folds: Folds,
    train: IntArray,
    test: IntArray,
) -> tuple[Any, JointPredictions]:
    """Fit one fold's network on its training rows and predict its held-out rows.

    Under ``keep_learners=True`` the network is filed as ``"joint"`` under the fold it held
    out; the single fold of a one-fold draw files it as fold ``0``.
    """
    with inside_learner():
        # The network reads the fold's rows from the whole panel by index, so no worker
        # gathers a fold's copy of the tokens.
        fitted = clone(learner).fit_panel(
            tokens, followers[:, train], arms[:, train], horizons, weights[train], rows=train
        )
    with kept_as(nuisance="joint", role="joint_learner"), held_out(fold, folds):
        file_fit(fitted)
    return fitted, fitted.predict_panel(tokens, arms[:, test], horizons, rows=test)


def fit_networks(
    data: LongitudinalData,
    plans: Sequence[Plan],
    horizons: Sequence[int],
    *,
    folds: Folds,
    learner: Any,
    scaler: OutcomeScaler,
    learner_seed: int | None = None,
    n_jobs: int = 1,
) -> list[tuple[IntArray, IntArray, Any, JointPredictions]]:
    """Fit one network per outer fold and predict its held-out rows.

    The per-fold network call of :func:`joint_fold_fits`, which a test may replace.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The resolved regimens.
    horizons : sequence of int
        The horizons of the fit.
    folds : Folds
        The outer split.  The single fold trains and predicts every row.
    learner : TDTransformer
        The template, cloned once per fold.
    scaler : OutcomeScaler
        The outcome map onto ``[0, 1]``.
    learner_seed : int or None
        The seed an unset ``random_state`` takes.
    n_jobs : int
        Parallel workers across the folds.

    Returns
    -------
    list of tuple
        Per fold, its training rows, its held-out rows, its fitted network and its predictions.
    """
    tokens = panel_tokens(data, scaler=scaler)
    arms, followers = _plan_inputs(data, plans)
    template = seed_unset(clone(learner), learner_seed)
    weights = np.asarray(data.weights, dtype=float)
    every = np.arange(data.n)
    splits = [(every, every)] if folds.is_single else list(folds)
    jobs = [
        (template, tokens, followers, arms, tuple(horizons), weights, fold, folds, train, test)
        for fold, (train, test) in enumerate(splits)
    ]
    with phase("joint_learner"):
        outcomes = map_parallel(_fit_fold, jobs, n_jobs=n_jobs)
    return [
        (train, test, fitted, predictions)
        for (train, test), (fitted, predictions) in zip(splits, outcomes, strict=True)
    ]


def joint_fold_fits(
    data: LongitudinalData,
    plans: Sequence[Plan],
    horizons: Sequence[int],
    *,
    folds: Folds,
    learner: Any,
    scaler: OutcomeScaler,
    learner_seed: int | None = None,
    n_jobs: int = 1,
    supply_treatment: bool = True,
    supply_censoring: bool = True,
    stack: StackSpec | None = None,
) -> JointFit:
    """One network per outer fold, stitched into every cell's initial fit and the mechanism.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The resolved static or deterministic regimens.
    horizons : sequence of int
        The horizons of the fit.
    folds : Folds
        The outer split.
    learner : TDTransformer
        The template.
    scaler : OutcomeScaler
        The outcome map onto ``[0, 1]``.
    learner_seed : int or None
        The seed an unset ``random_state`` takes.
    n_jobs : int
        Parallel workers across the folds.
    supply_treatment : bool
        Whether the treatment heads supply the treatment factors.
    supply_censoring : bool
        Whether the censoring heads supply the censoring factors.
    stack : StackSpec or None
        Under ``joint_initial="stack"``, the shipped recursion's learners: each cell's initial
        is then the stacked combination of the network's and the recursion's
        (:func:`stack_cell`).  ``None`` keeps the network's.

    Returns
    -------
    JointFit
        The stitched initial fit of every ``(regimen, horizon)`` cell, the supplied factors and
        the networks' training records.
    """
    horizons = tuple(int(k) for k in horizons)
    fitted = fit_networks(
        data,
        plans,
        horizons,
        folds=folds,
        learner=learner,
        scaler=scaler,
        learner_seed=learner_seed,
        n_jobs=n_jobs,
    )
    n, n_nodes, n_regimens = data.n, data.n_times, len(plans)
    q_regimen = np.full((n_regimens, len(horizons), n, n_nodes), _FILLER)
    treatment = np.full((n, n_nodes), _FILLER)
    censoring = np.zeros((n, n_nodes))
    treatment_regimen = np.full((n_regimens, n, n_nodes), _FILLER)
    censoring_regimen = np.zeros((n_regimens, n, n_nodes))
    for _, test, _, predictions in fitted:
        q_regimen[:, :, test] = predictions.q_regimen
        treatment[test] = predictions.treatment
        censoring[test] = predictions.censoring
        treatment_regimen[:, test] = predictions.treatment_regimen
        censoring_regimen[:, test] = predictions.censoring_regimen
    stitched = {
        (plan.label, horizon): _stitch_cell(data, plan, horizon, q_regimen[r, h], fitted, scaler)
        for r, plan in enumerate(plans)
        for h, horizon in enumerate(horizons)
    }
    stacks: dict[tuple[str, int], StackRecord] = {}
    if stack is not None:
        keys = [(plan, horizon) for plan in plans for horizon in horizons]
        with phase("stack_recursion"):
            recursions = untargeted_fold_recursions(
                data,
                [
                    FoldRecursionCell(plan, plan.masks(data), horizon, None)
                    for plan, horizon in keys
                ],
                folds=folds,
                scaler=scaler,
                cause=None,
                outcome_learner=stack.outcome_learner,
                pseudo_learner=stack.pseudo_learner,
                n_jobs=n_jobs,
            )
        for (plan, horizon), recursion in zip(keys, recursions, strict=True):
            key = (plan.label, horizon)
            stitched[key], stacks[key] = stack_cell(
                data,
                plan,
                horizon,
                stitched[key],
                recursion,
                folds=folds,
                scaler=scaler,
                alpha=stack.alpha,
            )
    supplied = SuppliedFactors(
        treatment=_treatment_factors(data, plans, treatment, treatment_regimen)
        if supply_treatment
        else {},
        censoring=_censoring_factors(data, plans, censoring, censoring_regimen, fitted)
        if supply_censoring and data.censoring_names
        else {},
    )
    networks = tuple(
        NetworkDiagnostics(
            fold=fold,
            n_epochs=record.n_epochs,
            best_epoch=record.best_epoch,
            train_loss=record.train_loss,
            validation_loss=record.validation_loss,
            member=member,
        )
        for fold, (_, _, network, _) in enumerate(fitted, start=1)
        for member, each in enumerate((network, *getattr(network, "members_", ())))
        if (record := each.training_record) is not None
    )
    return JointFit(stitched, supplied, networks, stacks)


def _stitch_cell(
    data: LongitudinalData,
    plan: Plan,
    horizon: int,
    q_regimen: np.ndarray,
    fitted: Sequence[tuple[IntArray, IntArray, Any, JointPredictions]],
    scaler: OutcomeScaler,
) -> StitchedInitial:
    """One ``(regimen, horizon)`` cell's stitched initial fit, regression targets and constants."""
    masks = plan.masks(data)
    initial: dict[int, FloatArray] = {}
    constant_folds: dict[int, tuple[int, ...]] = {}
    for time in range(horizon, 0, -1):
        at_risk = masks.at_risk(time)
        values = np.where(at_risk, q_regimen[:, time - 1], _FILLER)
        if time == horizon:
            seed = seed_carried(data, scaler, horizon=horizon)
            target = _pseudo_outcome(data, seed, time, None)
        elif data.is_survival:
            # Z_t = Y_t + (1 - Y_t) V_{t+1} holds one value 0 or 1 on a fold's followers only
            # when each of them had the event at t: V is a sigmoid, inside (0, 1).
            target = np.where(data.event_by(time) > 0.5, 1.0, _FILLER)
        else:
            target = None
        constant: list[int] = []
        if target is not None:
            for fold, (train, test, _, _) in enumerate(fitted, start=1):
                rows = np.zeros(data.n, dtype=bool)
                rows[train] = True
                value = constant_target(target, masks.following(time) & rows & (data.weights > 0.0))
                if value is None:
                    continue
                held = np.zeros(data.n, dtype=bool)
                held[test] = True
                values = np.where(held & at_risk, value, values)
                constant.append(fold)
        if constant and len(fitted) > 1:
            constant_folds[time] = tuple(constant)
        initial[time] = values
    regression_target: dict[int, FloatArray] = {}
    for time in range(1, horizon + 1):
        if time == horizon:
            carried = seed_carried(data, scaler, horizon=horizon)
        else:
            carried = np.where(masks.at_risk(time + 1), initial[time + 1], _FILLER)
        regression_target[time] = np.asarray(_pseudo_outcome(data, carried, time, None))
    nodes = range(1, horizon + 1)
    return StitchedInitial(
        initial={time: initial[time] for time in nodes},
        regression_target=regression_target,
        diagnostics=dict.fromkeys(nodes, ()),
        constant_folds=constant_folds,
    )


def _risk(target: FloatArray, prediction: FloatArray, weights: FloatArray) -> float:
    """The weighted binary cross-entropy of ``prediction`` against a target in ``[0, 1]``."""
    loss = -(target * np.log(prediction) + (1.0 - target) * np.log1p(-prediction))
    return float(np.sum(weights * loss) / np.sum(weights))


def stack_cell(
    data: LongitudinalData,
    plan: Plan,
    horizon: int,
    network: StitchedInitial,
    recursion: StitchedInitial,
    *,
    folds: Folds,
    scaler: OutcomeScaler,
    alpha: float | str,
) -> tuple[StitchedInitial, StackRecord]:
    r"""One cell's stacked initial: a held-out choice between the network and the recursion.

    From the horizon backwards, node ``t``'s initial is
    :math:`\tilde Q_t = \operatorname{expit}(w_t \operatorname{logit} N_t + (1 - w_t)
    \operatorname{logit} S_t)` on the rows at risk at ``t``, with both candidates clipped to
    the targeting's interval first.  ``w_t`` is the point of :data:`STACK_GRID` with the smallest
    observation-weighted binary cross-entropy against the common target
    :math:`\tilde Z_t = Y_t + (1 - Y_t) \tilde Q_{t+1}` (:math:`Y_k` at the horizon) over node
    ``t``'s followers, ties going to the network.  Both candidates are out of fold on every row,
    so the risk is a cross-validated one, and neither is refit to the common target: each fold's
    candidate stays a function of that fold's training rows.

    A fold in which either candidate is its training constant keeps that constant on the rows
    it holds out, and those rows do not enter the weight's risk.  ``regression_target`` is the
    common target, so the boundary and constant-node readers describe the recursion that
    produced the offset.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The resolved regimen.
    horizon : int
        The cell's horizon.
    network : StitchedInitial
        The network's stitched initial fit of the cell.
    recursion : StitchedInitial
        The shipped cross-fitted recursion's stitched initial fit of the cell.
    folds : Folds
        The outer split, with at least two folds.
    scaler : OutcomeScaler
        The outcome map onto ``[0, 1]``.
    alpha : float or "auto"
        The targeting's probability bound.  ``"auto"`` takes the wider of the intervals that
        the two candidates give against the node's target.

    Returns
    -------
    tuple of StitchedInitial and StackRecord
        The stacked initial fit and how each node's weight was chosen.
    """
    masks = plan.masks(data)
    assignment = np.asarray(folds.assignment)
    weights_all = np.asarray(data.weights, dtype=float)
    drawn = plan.drawn_probability(data)
    initial: dict[int, FloatArray] = {}
    record: dict[str, dict[int, Any]] = {
        name: {} for name in ("weights", "network", "recursion", "stacked")
    }
    constant_folds: dict[int, tuple[int, ...]] = {}
    for time in range(horizon, 0, -1):
        at_risk = masks.at_risk(time)
        follows = masks.following(time)
        net_folds = tuple(network.constant_folds.get(time, ()))
        rec_folds = tuple(recursion.constant_folds.get(time, ()))
        union = tuple(sorted(set(net_folds) | set(rec_folds)))
        held_constant = np.isin(assignment, [fold - 1 for fold in union])
        if time == horizon:
            target = _pseudo_outcome(data, seed_carried(data, scaler, horizon=horizon), time, None)
        else:
            carried = np.where(masks.at_risk(time + 1), initial[time + 1], _FILLER)
            target = _pseudo_outcome(data, carried, time, None)
        target = np.asarray(target, dtype=float)
        scored = np.flatnonzero(follows)
        share = np.ones(scored.size) if drawn is None else drawn[scored, time - 1]
        floor = combined_floor(
            [
                resolve_outcome_floor(
                    alpha,
                    target[scored],
                    candidate.initial[time][scored],
                    weights_all[scored],
                    groups=[share],
                )
                for candidate in (network, recursion)
            ],
            [1, 1],
        )
        low, high = floor.lower, floor.upper
        n_logit = np.log(np.clip(network.initial[time], low, high)) - np.log1p(
            -np.clip(network.initial[time], low, high)
        )
        s_logit = np.log(np.clip(recursion.initial[time], low, high)) - np.log1p(
            -np.clip(recursion.initial[time], low, high)
        )
        rows = follows & ~held_constant & (weights_all > 0) & np.isfinite(target)
        best_weight, best_risk = 1.0, np.inf
        if rows.any():
            z, w_rows = target[rows], weights_all[rows]
            # Descending, with an improvement beyond rounding required, so a tie keeps the
            # network.  ``s + w (n - s)`` is exact when the candidates agree; at ``w = 1`` it can
            # differ from the network's clipped logit in the last place.
            gap = n_logit[rows] - s_logit[rows]
            for weight in STACK_GRID[::-1]:
                risk = _risk(z, _expit(s_logit[rows] + weight * gap), w_rows)
                if not np.isfinite(best_risk) or risk < best_risk - _TIE * max(1.0, best_risk):
                    best_weight, best_risk = round(float(weight), 2), risk
            record["network"][time] = _risk(z, _expit(n_logit[rows]), w_rows)
            record["recursion"][time] = _risk(z, _expit(s_logit[rows]), w_rows)
            record["stacked"][time] = best_risk
        else:
            for name in ("network", "recursion", "stacked"):
                record[name][time] = float("nan")
        record["weights"][time] = best_weight
        values = np.where(at_risk, _expit(s_logit + best_weight * (n_logit - s_logit)), _FILLER)
        for fold in union:
            held = at_risk & (assignment == fold - 1)
            source = network if fold in net_folds else recursion
            values = np.where(held, source.initial[time], values)
        if union:
            constant_folds[time] = union
        initial[time] = values
    regression_target: dict[int, FloatArray] = {}
    for time in range(1, horizon + 1):
        if time == horizon:
            carried = seed_carried(data, scaler, horizon=horizon)
        else:
            carried = np.where(masks.at_risk(time + 1), initial[time + 1], _FILLER)
        regression_target[time] = np.asarray(_pseudo_outcome(data, carried, time, None))
    nodes = range(1, horizon + 1)
    stacked = StitchedInitial(
        initial={time: initial[time] for time in nodes},
        regression_target=regression_target,
        diagnostics=dict.fromkeys(nodes, ()),
        constant_folds=constant_folds,
    )
    return stacked, StackRecord(
        weights=record["weights"],
        network_risk=record["network"],
        recursion_risk=record["recursion"],
        stacked_risk=record["stacked"],
        network_constant_folds={t: tuple(v) for t, v in network.constant_folds.items()},
        recursion_constant_folds={t: tuple(v) for t, v in recursion.constant_folds.items()},
    )


def _expit(values: FloatArray) -> FloatArray:
    return np.asarray(0.5 * (1.0 + np.tanh(0.5 * np.asarray(values, dtype=float))))


def _treatment_factors(
    data: LongitudinalData,
    plans: Sequence[Plan],
    treatment: np.ndarray,
    treatment_regimen: np.ndarray,
) -> dict[int, tuple[dict[str, FloatArray], FloatArray]]:
    """Each node's treatment head as :class:`SuppliedFactors` reads it."""
    out: dict[int, tuple[dict[str, FloatArray], FloatArray]] = {}
    for time in range(1, data.n_times + 1):
        by_plan = {}
        for r, plan in enumerate(plans):
            arm = np.nan_to_num(np.asarray(plan.values[:, time - 1], dtype=float))
            treated = treatment_regimen[r, :, time - 1]
            by_plan[plan.label] = np.where(arm == 1.0, treated, 1.0 - treated)
        observed = treatment[:, time - 1]
        out[time] = (by_plan, np.column_stack([1.0 - observed, observed]))
    return out


def _censoring_factors(
    data: LongitudinalData,
    plans: Sequence[Plan],
    censoring: np.ndarray,
    censoring_regimen: np.ndarray,
    fitted: Sequence[tuple[IntArray, IntArray, Any, JointPredictions]],
) -> dict[int, tuple[dict[str, FloatArray], FloatArray, tuple[int, ...]]]:
    """Each node's censoring head as a retention factor, one in a fold that saw no censoring."""
    out: dict[int, tuple[dict[str, FloatArray], FloatArray, tuple[int, ...]]] = {}
    stayed = np.asarray(data.censoring_target, dtype=bool)
    weights = np.asarray(data.weights, dtype=float)
    for time in range(1, data.n_times + 1):
        eligible = (
            data.uncensored_through(time - 1) & data.event_free_through(time - 1) & (weights > 0)
        )
        retained = np.ones(data.n, dtype=bool)
        constant: list[int] = []
        if len(fitted) > 1:
            for fold, (train, test, _, _) in enumerate(fitted, start=1):
                rows = np.zeros(data.n, dtype=bool)
                rows[train] = True
                if not np.any(eligible & rows & ~stayed[:, time - 1]):
                    retained[test] = False
                    constant.append(fold)
        by_plan = {
            plan.label: np.where(retained, 1.0 - censoring_regimen[r, :, time - 1], 1.0)
            for r, plan in enumerate(plans)
        }
        observed = np.where(retained, 1.0 - censoring[:, time - 1], 1.0)
        out[time] = (by_plan, observed, tuple(constant))
    return out


# ---------------------------------------------------------------------------- refusals

_ONLY_RECURSION = (
    "`joint_learner` replaces the untargeted iterated-mean recursion of `LTMLE` and nothing "
    "else. {option} changes {what}, which the joint learner does not fit."
)
_SHIPPED = "Use `outcome_learner=` with the shipped recursion."


def _only_recursion(option: str, what: str) -> CapabilityError:
    return CapabilityError.from_refusal(
        Refusal(
            RefusalReason.API_REDIRECTION,
            _ONLY_RECURSION.format(option=option, what=what),
            alternative=_SHIPPED,
        )
    )


def joint_learner_refusal(estimator: str, *, subclass: bool = False) -> CapabilityError:
    """The refusal of ``joint_learner=`` on an estimator other than :class:`LTMLE` itself.

    Parameters
    ----------
    estimator : str
        The refusing estimator, such as ``"SDR"``.
    subclass : bool
        ``estimator`` is a subclass of ``LTMLE``, which is refused because the joint path is
        stated for ``LTMLE``'s own fit, not because the subclass fits other regressions.

    Returns
    -------
    CapabilityError
        An :attr:`~cleverly.exceptions.RefusalReason.API_REDIRECTION` error that names
        ``LTMLE(joint_learner=...)``.
    """
    if subclass:
        message = (
            "`joint_learner` is accepted by `LTMLE` itself, not a subclass. The joint path and "
            f"its support row are stated for `LTMLE`'s own fit, and {estimator} subclasses it, "
            "so it may change what that fit does."
        )
    else:
        message = (
            "`joint_learner` replaces the untargeted iterated-mean recursion of `LTMLE` and "
            f"nothing else. {estimator} fits its own sequence of regressions or models, which "
            "the joint learner's heads do not fit, and so it takes neither `joint_learner` nor "
            "`joint_initial`."
        )
    return CapabilityError.from_refusal(
        Refusal(
            RefusalReason.API_REDIRECTION,
            message,
            alternative=("Fit `LTMLE(joint_learner=...)`, or pass this estimator's own learners."),
        )
    )


def refuse_joint_settings(estimator: Any) -> None:
    """Refuse an ``LTMLE`` setting the joint path does not fit, before the data are read.

    Parameters
    ----------
    estimator : LTMLE
        The estimator, with ``joint_learner`` set.

    Raises
    ------
    CapabilityError
        For ``survival_model="hazard"``, ``msm=``, ``node_bounds=``, ``ratio_trim=`` or a
        ``hazard_pooling`` other than ``"node"``.
    """
    if estimator.survival_model == "hazard":
        raise _only_recursion(
            '`survival_model="hazard"`',
            "the initial fit to pooled cause-specific hazards targeted by their own loss",
        )
    if estimator.msm is not None:
        raise _only_recursion(
            "`msm=`", "the parameter to a working model's coefficients, fitted by a projection"
        )
    if estimator.node_bounds is not None:
        raise _only_recursion(
            "`node_bounds=`", "each bounded node's regression and fluctuation to bounded ones"
        )
    if estimator.ratio_trim is not None:
        raise _only_recursion(
            "`ratio_trim=`", "the weights to trimmed density ratios of a fitted policy"
        )
    if estimator.hazard_pooling != "node":
        raise _only_recursion(
            f"`hazard_pooling={estimator.hazard_pooling!r}`",
            "the censoring factor to one model pooled over the nodes",
        )


def refuse_joint_data(data: LongitudinalData, *, learned: bool, separable: bool) -> None:
    """Refuse a panel the joint path does not fit, before any learner.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    learned : bool
        Whether the regimen is learned.
    separable : bool
        Whether a regimen is a separable effect.

    Raises
    ------
    CapabilityError
        For more than one cause, a repeated outcome, a Markov order, a learned regimen, a
        treatment node that is not binary, or a declaration read in the weighted sample.
    """
    causes = len(data.cause_labels) + len(data.eliminated)
    if causes > 1 or separable:
        raise CapabilityError.from_refusal(
            Refusal(
                RefusalReason.API_REDIRECTION,
                "The Deep LTMLE joint learner is defined for one cause (Shirakawa et al. 2024, "
                f"Section 6). This fit has {max(causes, 2)} causes.",
                alternative=_SHIPPED,
            )
        )
    if data.is_repeated:
        raise CapabilityError.from_refusal(_REPEATED)
    if data.markov_order is not None:
        raise _only_recursion(
            "A Markov order", "every nuisance design to a window of the last nodes"
        )
    if learned:
        raise _only_recursion(
            "A learned regimen", "the regimen to a rule each fold learns from its own regressions"
        )
    for time in range(1, data.n_times + 1):
        kind = data.node_kind(time)
        levels = 0 if kind != "categorical" else len(data.treatment_levels[time - 1])
        if levels != 2:
            described = f"categorical with {levels} levels" if kind == "categorical" else kind
            raise CapabilityError.from_refusal(
                Refusal(
                    RefusalReason.API_REDIRECTION,
                    "The joint learner's treatment heads are binary, as in the source's code "
                    f"and simulations. Node {time} is {described}.",
                    alternative=_SHIPPED,
                )
            )
    if tilts_node_declarations(data):
        raise CapabilityError.from_refusal(
            Refusal(
                RefusalReason.API_REDIRECTION,
                "These declared probabilities are read in the weighted sample, so the fit "
                "estimates a tilt of each with that node's learner, which the joint learner's "
                "heads do not fit.",
                alternative=(
                    'Declare them for the target population (`mechanism_law="target"`), or use '
                    "`outcome_learner=`."
                ),
            )
        )


def refuse_joint_plans(plans: Sequence[Plan]) -> None:
    """Refuse a stochastic or modified treatment policy, or a tilt, on the joint path.

    Parameters
    ----------
    plans : sequence of Plan
        The resolved plans.

    Raises
    ------
    CapabilityError
        When a plan draws or shifts its arm at a node.
    """
    for plan in plans:
        if plan.has_policy or plan.has_mtp or plan.has_tilt or plan.tuning:
            raise CapabilityError.from_refusal(
                Refusal(
                    RefusalReason.API_REDIRECTION,
                    "The joint learner is trained on the units that follow each regimen, with "
                    "one counterfactual pass that sets every treatment to the regimen's arm and "
                    "every censoring indicator to observed. Under a stochastic policy every unit "
                    "follows, so the target of node t needs the observed earlier treatments with "
                    "only node t+1 moved, one pass per node, which is not built.",
                    alternative="Static arms and deterministic rules are supported.",
                )
            )
