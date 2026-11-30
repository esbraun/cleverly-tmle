r"""The pre-node stage of a blip projection: targeting for censoring before the node.

At node :math:`t` the projection averages over the law of :math:`H_t` with censoring before
:math:`t` prevented.  Write :math:`F = (w\varphi\gamma_t, \mathrm{vech}(w\varphi\varphi^\top))`
for the :math:`q_t` components whose means give :math:`b` and :math:`M`.  Their means under
that law are the censoring-only g-formula :math:`E[R_1]`, with :math:`R_t = F(H_t)` and
:math:`R_s(H_s, A_s) = E[R_{s+1} \mid H_s, A_s, C_s = 1]` for :math:`s = t-1, \dots, 1`:
treatment before :math:`t` is natural, so each regression reads the observed :math:`A_s`.
:func:`target_prefix` is the TMLE of those means, as a backward pass over the earlier nodes
with the two-step cross-fitted structure of the shipped pooled pass (Díaz, Williams, Hoffman
and Schenck 2023, Section 5.2, Steps 1-4):

- **Initial fits.**  In each outer fold :math:`k`, fold :math:`k`'s own untargeted
  :math:`F^{(k)}` is regressed down through the earlier nodes on fold :math:`k`'s training
  rows, each node among the rows still observed after it, and predicted on every row.  The
  held-out predictions are stitched into one initial :math:`R^0_s` per node.  In sample the
  same regressions run once on every row.
- **Pooled targeting.**  From :math:`R^*_t = F_n`, the targeted stage-A value, each node
  :math:`s` solves one stacked logistic fluctuation over the components, design the component
  indicators, on every row observed after node :math:`s`, loss weight
  :math:`w^{obs}/\hat{\bar\pi}_s`.

Every regression reads :meth:`~cleverly.longitudinal.LongitudinalData.full_history_design`
``(s, include_current=True)``: the target reads any column of :math:`H_t`, so its conditional
mean given :math:`(H_s, A_s)` reads early columns even when the law is Markov, and the window
of ``markov_order`` does not apply.

The initial regressions of fold :math:`k` scale each component by the range of
:math:`F^{(k)}` over the fold's training rows, padded as below, so that each fits a
:math:`[0, 1]` target as every pseudo-outcome regression of the package does, and a fold's
initial fits read nothing of its held-out rows.  The prediction carried to the earlier node is
clipped into that scale.  The targeting scales each component by one fixed range: the smallest
and largest value of the component over :math:`F_n` and every fold's :math:`F^{(k)}`, padded
by :math:`10\delta` of its width on each side, :math:`\delta = 10^{-3}`.  A scaled initial
value outside :math:`[\delta, 1 - \delta]` is clipped before the logit, and the clipped share
is kept.  Every value inside the data range maps inside that interval, so only an initial
value that extrapolates beyond the data range is clipped.

The curve of the means is

.. math::

    D_{\mathrm{pre}}(F) = (R^*_1 - P_n R^*_1)
        + \sum_{s=1}^{t-1} \frac{\bar C_s}{\hat{\bar\pi}_s}(R^*_{s+1} - R^*_s),

each node's residual weighted by the retention through that node.
``docs/technical-reference/blip-projections.md`` gives the derivation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .._typing import BoolArray, FloatArray, Learner
from ..data.known_mechanism import divided_censoring_at, tilted_censoring_at
from ..estimators._nuisance import cross_fit_predictions
from ..fluctuation.iterative import Fluctuation, InitialFit, solve_fluctuation
from ..fluctuation.submodel import Submodel
from ..learners.crossfit import Folds
from ..learners.super_learner import SuperLearnerDiagnostics
from ..utils.bounds import bound
from ..utils.parallel import map_parallel
from .data import LongitudinalData
from .sequential import _retention_factor

__all__ = [
    "DELTA",
    "PrefixFit",
    "PrefixRetention",
    "fit_prefix_retention",
    "target_prefix",
]

#: The margin of the stage-B scale: the range is padded by ``10 * DELTA`` of its width on
#: each side, and a scaled initial value is clipped into ``[DELTA, 1 - DELTA]``.
DELTA = 1e-3

#: The arm key of the stacked fluctuation, which has one arm: the observed one.
_ARM = 0.0

#: The value held at a row a node never reads.
_FILLER = 0.5


@dataclass(frozen=True)
class PrefixRetention:
    """The full panel's censoring mechanism at the observed histories before a node.

    Parameters
    ----------
    factors : FloatArray
        ``(n, m)``: :math:`\\hat\\pi_s(H_s, A_s)`, the out-of-fold retention probability at
        node :math:`s = 1, \\dots, m`, at each row's observed history.
    cumulative : FloatArray
        ``(n, m)``: :math:`\\hat{\\bar\\pi}_s = \\prod_{u \\le s} \\hat\\pi_u`, bounded below
        by the lower ``g_bounds`` value, as every cumulative mechanism of the package is.
    diagnostics : tuple of tuple of SuperLearnerDiagnostics
        The learner diagnostics of each node's fit.
    known_nodes : tuple of int
        The nodes, counted from one, whose retention is declared known.
    constant_nodes : tuple of int
        The nodes at which no eligible unit was censored, so the factor is one.
    """

    factors: FloatArray
    cumulative: FloatArray
    diagnostics: tuple[tuple[SuperLearnerDiagnostics, ...], ...]
    known_nodes: tuple[int, ...]
    constant_nodes: tuple[int, ...]

    def through(self, time: int) -> FloatArray:
        """:math:`\\hat{\\bar\\pi}_{time}`, one at ``time = 0``.

        Parameters
        ----------
        time : int
            The node, counted from one; ``0`` before the first.

        Returns
        -------
        FloatArray
            ``(n,)``.
        """
        if time == 0:
            return np.ones(self.cumulative.shape[0])
        return np.asarray(self.cumulative[:, time - 1], dtype=float)


def fit_prefix_retention(
    data: LongitudinalData,
    folds: Folds,
    last: int,
    *,
    learner: Learner,
    g_bounds: tuple[float, float],
    n_jobs: int = 1,
) -> PrefixRetention:
    """Fit the retention at nodes ``1, ..., last``, out of fold above one fold.

    Each node is fitted as :func:`~cleverly.longitudinal.sequential.fit_mechanism` fits its
    censoring factor: on the rows at risk before the node, on the shipped mechanism design
    (:meth:`~cleverly.longitudinal.LongitudinalData.history_design` with the node's own
    treatment), with the observation weights.  A declared retention is read, and one declared
    in the sample beside weights is composed with the learner as there.  No treatment
    mechanism is fitted: treatment before a declared node is natural.

    Parameters
    ----------
    data : LongitudinalData
        The full panel.
    folds : Folds
        The outer split of the fit.
    last : int
        The last node to fit, counted from one.
    learner : Learner
        The resolved censoring learner.
    g_bounds : tuple of float
        The bounds of each cumulative probability; only the lower one binds a retention.
    n_jobs : int, default=1
        Workers across the folds of each node.

    Returns
    -------
    PrefixRetention
        The factors and their bounded running product.
    """
    factors: list[FloatArray] = []
    diagnostics: list[tuple[SuperLearnerDiagnostics, ...]] = []
    known: list[int] = []
    constant: list[int] = []
    for time in range(1, last + 1):
        if not data.censoring_names:
            factors.append(np.ones(data.n))
            diagnostics.append(())
            constant.append(time)
            continue
        at_risk = np.asarray(
            data.uncensored_through(time - 1) & data.event_free_through(time - 1), dtype=bool
        )
        divided = divided_censoring_at(data, time)
        if divided is not None:
            factors.append(np.nan_to_num(np.asarray(divided, dtype=float), nan=1.0))
            diagnostics.append(())
            known.append(time)
            continue
        factor = _retention_factor(
            data,
            (),
            time,
            at_risk,
            target=data.censoring_target[:, time - 1],
            learner=learner,
            folds=folds,
            n_jobs=n_jobs,
            keep_models=False,
            key="observed_censoring",
            declared=tilted_censoring_at(data, time),
        )
        factors.append(np.asarray(factor.observed, dtype=float))
        diagnostics.append(factor.diagnostics)
        if factor.constant:
            constant.append(time)
    matrix = np.column_stack(factors) if factors else np.ones((data.n, 0))
    running = np.cumprod(matrix, axis=1)
    cumulative = bound(running, float(g_bounds[0]), 1.0) if running.size else running
    return PrefixRetention(
        factors=matrix,
        cumulative=np.asarray(cumulative, dtype=float),
        diagnostics=tuple(diagnostics),
        known_nodes=tuple(known),
        constant_nodes=tuple(constant),
    )


@dataclass(frozen=True)
class PrefixFit:
    """The pre-node stage of one declared node.

    Parameters
    ----------
    time : int
        The declared node, counted from one.
    components : tuple of str
        The name of each of the :math:`q_t` components, in column order.
    target : FloatArray
        ``(n, q)``: :math:`F_n`, the targeted stage-A value, on the rows at risk at the node
        (``0.5`` elsewhere).
    means : FloatArray
        ``(q,)``: the targeted :math:`P_n w^{obs} R^*_1`, the estimate of
        :math:`E^\\ast[F]`.
    curve : FloatArray
        ``(n, q)``: :math:`D_{\\mathrm{pre}}` of each component, on the outcome's own scale,
        without the observation weight.
    initial : tuple of FloatArray
        Per earlier node :math:`s = 1, \\dots, t-1`, the ``(n, q)`` stitched initial
        :math:`R^0_s`, unscaled.
    targeted : tuple of FloatArray
        Per earlier node, the ``(n, q)`` targeted :math:`R^*_s`, unscaled.
    nodes : tuple of Fluctuation or None
        Per earlier node, its stacked fluctuation; ``None`` when every component is constant.
    lower : FloatArray
        ``(q,)``: the lower end of each component's padded scaling range.
    upper : FloatArray
        ``(q,)``: the upper end.
    constant : BoolArray
        ``(q,)``: the components constant over the rows at risk at the node, which no
        regression or fluctuation reads.
    clipped_shares : FloatArray
        ``(t - 1, q)``: per earlier node and component, the share of the rows at risk whose
        scaled initial value was clipped into ``[DELTA, 1 - DELTA]``.
    fold_initial : tuple of FloatArray
        Per earlier node, the ``(K, n, q)`` unscaled predictions of each outer fold's initial
        regressions on every row; fold ``k``'s entry is a function of fold ``k``'s training
        rows alone.  In sample, ``K = 1``.
    learner_diagnostics : tuple of tuple of SuperLearnerDiagnostics
        Per earlier node, the diagnostics of every component's regression in every fold.
    """

    time: int
    components: tuple[str, ...]
    target: FloatArray
    means: FloatArray
    curve: FloatArray
    initial: tuple[FloatArray, ...]
    targeted: tuple[FloatArray, ...]
    nodes: tuple[Fluctuation | None, ...]
    lower: FloatArray
    upper: FloatArray
    constant: BoolArray
    clipped_shares: FloatArray
    fold_initial: tuple[FloatArray, ...]
    learner_diagnostics: tuple[tuple[SuperLearnerDiagnostics, ...], ...]


def _observed_after(data: LongitudinalData, time: int) -> BoolArray:
    """The rows still in the study after node ``time``: :math:`\\bar C_{time} = 1`."""
    return np.asarray(data.uncensored_through(time) & data.event_free_through(time), dtype=bool)


def padded_range(values: FloatArray, delta: float = DELTA) -> tuple[FloatArray, FloatArray]:
    """Each column's smallest and largest value, padded by ``10 * delta`` of the width.

    Parameters
    ----------
    values : FloatArray
        ``(m, q)``: every value the scale must hold.
    delta : float, default=DELTA
        The margin.

    Returns
    -------
    tuple of FloatArray
        The ``(q,)`` lower and upper ends.
    """
    lower = np.min(values, axis=0)
    upper = np.max(values, axis=0)
    width = np.maximum(upper - lower, 1e-12)
    return lower - 10.0 * delta * width, upper + 10.0 * delta * width


def _fold_regressions(
    data: LongitudinalData,
    time: int,
    target: FloatArray,
    train: BoolArray,
    rows: BoolArray,
    learner: Learner,
) -> tuple[list[FloatArray], list[list[SuperLearnerDiagnostics]]]:
    """One fold's untargeted regressions down from ``time - 1`` to node 1.

    ``target`` is the fold's own ``(n, q)`` :math:`F^{(k)}` on the rows at risk at ``time``
    (``rows``).  Each component is scaled by the padded range of :math:`F^{(k)}` over the
    fold's training rows at risk, so that every regression fits a :math:`[0, 1]` target.  Each
    node regresses the previous node's prediction, clipped into that scale, on the fold's
    training rows observed after the node and predicts every row.  No range, scale or
    constant here reads a held-out row.  A component constant over the training rows is that
    constant at every node.

    Returns the unscaled ``(n, q)`` prediction of each node, node 1 first, as the learner
    returns it, and the learner diagnostics of each node.
    """
    single = Folds.single(data.n)
    target = np.asarray(target, dtype=float)
    own = target[train & rows]
    if own.shape[0] == 0:
        own = np.zeros((1, target.shape[1]))
    scale = np.maximum(np.max(np.abs(own), axis=0), 1.0)
    fixed = np.ptp(own, axis=0) <= 1e-12 * scale
    lower, upper = padded_range(own)
    span = upper - lower
    current = (target - lower) / span
    predictions: list[FloatArray] = []
    diagnostics: list[list[SuperLearnerDiagnostics]] = []
    for node in range(time - 1, 0, -1):
        design = data.full_history_design(node, include_current=True)
        fitted = train & _observed_after(data, node)
        scaled = np.tile((own[0] - lower) / span, (data.n, 1))
        node_diagnostics: list[SuperLearnerDiagnostics] = []
        for j in np.flatnonzero(~fixed):
            values, record = cross_fit_predictions(
                learner,
                design,
                np.where(fitted, current[:, j], _FILLER),
                data.weights,
                single,
                task="regression",
                predict_designs={"history": design},
                fit_mask=fitted,
                groups=data.cluster,
            )
            scaled[:, j] = np.asarray(values["history"], dtype=float)
            node_diagnostics.extend(record)
        # The prediction is kept as the learner returns it, and the targeting clips it on its
        # own scale; the earlier node regresses it clipped into the fold's scale.
        current = np.clip(scaled, 0.0, 1.0)
        predictions.append(lower + span * scaled)
        diagnostics.append(node_diagnostics)
    predictions.reverse()
    diagnostics.reverse()
    return predictions, diagnostics


def target_prefix(
    data: LongitudinalData,
    folds: Folds,
    retention: PrefixRetention,
    targeted: FloatArray,
    fold_targets: FloatArray,
    rows: BoolArray,
    time: int,
    *,
    components: Sequence[str],
    learner: Learner,
    alpha: float,
    max_iter: int,
    tol: float,
    n_jobs: int = 1,
) -> PrefixFit:
    """The TMLE of :math:`E^\\ast[F]` at node ``time``, over censoring before it.

    Parameters
    ----------
    data : LongitudinalData
        The full panel.
    folds : Folds
        The outer split of the fit.
    retention : PrefixRetention
        The full panel's retention through ``time - 1`` at least.
    targeted : FloatArray
        ``(n_t, q)``: :math:`F_n` from the targeted stage-A values, on the rows at risk at
        ``time``.
    fold_targets : FloatArray
        ``(K, n_t, q)``: :math:`F^{(k)}` from each outer fold's untargeted stage-A models, on
        the same rows.  In sample, ``K = 1`` and the entry is the untargeted stage-A value.
    rows : BoolArray
        ``(n,)``: the rows at risk at ``time``.
    time : int
        The declared node, counted from one; at least 2.
    components : sequence of str
        The name of each component.
    learner : Learner
        The resolved regression learner (``pseudo_learner``).
    alpha : float
        The probability shrink before each fluctuation's logit.
    max_iter : int
        The targeting iterations of each node.
    tol : float
        The targeting tolerance of each node.
    n_jobs : int, default=1
        Workers across the outer folds.

    Returns
    -------
    PrefixFit
        The targeted means, their curve and the record of every node.
    """
    if time < 2:
        raise ValueError(f"the pre-node stage needs a node after the first; got {time}")
    targeted = np.asarray(targeted, dtype=float)
    fold_targets = np.asarray(fold_targets, dtype=float)
    q = targeted.shape[1]
    n_folds = fold_targets.shape[0]
    if n_folds != folds.n_folds or fold_targets.shape[1:] != targeted.shape:
        raise ValueError(
            f"fold_targets has shape {fold_targets.shape}; expected "
            f"({folds.n_folds}, {targeted.shape[0]}, {q})"
        )
    pool = np.vstack([targeted, fold_targets.reshape(-1, q)])
    lower, upper = padded_range(pool)
    span = upper - lower
    scale = np.maximum(np.max(np.abs(pool), axis=0), 1.0)
    constant = np.ptp(pool, axis=0) <= 1e-12 * scale
    active = [j for j in range(q) if not constant[j]]
    levels = targeted[0] if targeted.shape[0] else np.zeros(q)

    def full(values: FloatArray) -> FloatArray:
        out = np.full((data.n, q), _FILLER)
        out[rows] = values
        return out

    # Step 1: every fold's untargeted regressions on its own training rows.
    if folds.is_single:
        jobs = [(full(fold_targets[0]), np.ones(data.n, dtype=bool))]
    else:
        jobs = []
        for k, (train, _test) in enumerate(folds):
            mask = np.zeros(data.n, dtype=bool)
            mask[train] = True
            jobs.append((full(fold_targets[k]), mask))
    outcomes = map_parallel(
        lambda target, train: _fold_regressions(data, time, target, train, rows, learner),
        jobs,
        n_jobs=n_jobs,
    )
    fold_initial = tuple(
        np.stack([outcome[0][node] for outcome in outcomes]) for node in range(time - 1)
    )
    learner_diagnostics = tuple(
        tuple(record for outcome in outcomes for record in outcome[1][node])
        for node in range(time - 1)
    )
    # Step 2: stitch the held-out predictions into one initial per node.
    if folds.is_single:
        initial = tuple(np.array(values[0]) for values in fold_initial)
    else:
        assignment = np.asarray(folds.assignment)
        stitched = []
        for values in fold_initial:
            node_initial = np.full((data.n, q), _FILLER)
            for k in range(n_folds):
                held = assignment == k
                node_initial[held] = values[k][held]
            stitched.append(node_initial)
        initial = tuple(stitched)
    # Step 3: the pooled targeting, from the targeted stage-A value down.
    weights = np.asarray(data.weights, dtype=float)
    carried = full(targeted)
    targeted_nodes: list[FloatArray] = [np.empty(0)] * (time - 1)
    fluctuations: list[Fluctuation | None] = [None] * (time - 1)
    clipped = np.zeros((time - 1, q))
    for node in range(time - 1, 0, -1):
        observed = _observed_after(data, node)
        at_risk = _observed_after(data, node - 1)
        start = (initial[node - 1] - lower) / span
        outside = (start < DELTA) | (start > 1.0 - DELTA)
        clipped[node - 1] = np.mean(outside[at_risk], axis=0) if at_risk.any() else 0.0
        clipped[node - 1, constant] = 0.0
        start = np.clip(start, DELTA, 1.0 - DELTA)
        result = np.where(at_risk[:, None], carried, _FILLER)
        result[:, constant] = levels[constant]
        if active:
            outcome = (carried - lower) / span
            loss = np.where(observed, weights / retention.through(node), 0.0)
            width = len(active)
            stacked_outcome = np.concatenate(
                [np.where(observed, outcome[:, j], 0.0) for j in active]
            )
            stacked_initial = np.concatenate([start[:, j] for j in active])
            design = np.kron(np.eye(width), np.ones((data.n, 1))).astype(np.float64)
            fluctuation = solve_fluctuation(
                stacked_outcome,
                InitialFit(stacked_initial, {_ARM: stacked_initial}),
                Submodel(
                    design,
                    {_ARM: design},
                    tuple(f"epsilon[{components[j]}, s={node}]" for j in active),
                    "sequential",
                ),
                np.tile(loss, width),
                np.tile(observed, width),
                alpha=alpha,
                max_iter=max_iter,
                tol=tol,
            )
            moved = np.split(np.asarray(fluctuation.targeted.observed, dtype=float), width)
            for position, j in enumerate(active):
                result[:, j] = np.where(at_risk, lower[j] + span[j] * moved[position], _FILLER)
            fluctuations[node - 1] = fluctuation
        targeted_nodes[node - 1] = result
        carried = result
    first = targeted_nodes[0]
    means = np.sum(weights[:, None] * first, axis=0) / data.n
    curve = first - means
    after = full(targeted)
    for node in range(1, time):
        observed = _observed_after(data, node)
        upper_values = after if node == time - 1 else targeted_nodes[node]
        residual = np.where(observed[:, None], upper_values - targeted_nodes[node - 1], 0.0)
        curve = curve + residual / retention.through(node)[:, None]
    curve[:, constant] = 0.0
    return PrefixFit(
        time=time,
        components=tuple(components),
        target=after,
        means=means,
        curve=curve,
        initial=initial,
        targeted=tuple(targeted_nodes),
        nodes=tuple(fluctuations),
        lower=lower,
        upper=upper,
        constant=constant,
        clipped_shares=clipped,
        fold_initial=fold_initial,
        learner_diagnostics=learner_diagnostics,
    )
