r"""The error that a cumulative bound could hide in a longitudinal estimate.

Let :math:`g_t` be the fitted cumulative probability of a plan at node :math:`t`,
:math:`g_{b,t} = \max(g_t, b)`, and :math:`I_t` the indicator of a row that followed the plan
through :math:`t`.  With a right mechanism, the bound leaves the error
:math:`\sum_t E[v_t (Q^*_t - Q_{0,t})]` in the estimate, where

.. math::

    0 \le v_t \le \frac{I_{t-1}}{g_{b,t-1}} \Bigl(1 - \frac{g_t}{g_{b,t}}\Bigr).

The mean of the right-hand side over the rows at risk is the **clipped mass** of the node
(:func:`clipped_mass`).  It needs no follower, so it has little noise where the clipped group
holds few of them.  The error :math:`Q^*_t - Q_{0,t}` holds the errors of node :math:`t` and of
every later node.  Nobody sees it, and the size of the residuals stands in for it
(:func:`residual_size`).  So the error that the bound could hide is
:math:`\sum_t m_t \sum_{k \ge t} s_k`, a reading and not a proven limit.

The bound :math:`g_t / g_{b,t} \le 1` fails where an upper bound clips, and some plans carry a
weight that this mass does not describe.  There the error is ``inf``, and an interval rests on
the ratio alone (:func:`~cleverly.inference.influence.bound_hides`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np

from .._typing import BoolArray, FloatArray
from .data import LongitudinalData
from .regimen import Plan
from .sequential import Mechanism, RegimenFit, SequentialStep

__all__ = ["clipped_mass", "omission_error", "residual_size", "with_omission_errors"]


def with_omission_errors(
    data: LongitudinalData,
    fits: Mapping[str, RegimenFit],
    plans: Sequence[Plan],
    mechanism: Mechanism,
    bounds: tuple[float, float],
) -> dict[str, RegimenFit]:
    """The fits with :attr:`~cleverly.longitudinal.sequential.RegimenFit.omission_error_scaled`.

    Parameters
    ----------
    data : LongitudinalData
        The fitted container.
    fits : mapping of str to RegimenFit
        The fits of one draw at ``bounds``.
    plans : sequence of Plan
        The plans they were fitted at.
    mechanism : Mechanism
        The draw's mechanism.
    bounds : tuple of float
        The cumulative bounds.

    Returns
    -------
    dict
        The same keys.  A fit whose scored rows the bound leaves alone gets its error too: the
        clipped group of its plan can hold no follower, and a contrast with a clipped level then
        reads both errors.
    """
    by_label = {plan.label: plan for plan in plans}
    return {
        key: replace(
            fit,
            omission_error_scaled=omission_error(
                data, fit, by_label.get(fit.regimen.label), mechanism, bounds
            ),
        )
        for key, fit in fits.items()
    }


def omission_error(
    data: LongitudinalData,
    fit: RegimenFit,
    plan: Plan | None,
    mechanism: Mechanism,
    bounds: tuple[float, float],
    *,
    masses: FloatArray | None = None,
    denominator: int | None = None,
) -> float:
    """The error that the bound could hide in one fit, on the unit scale of its targeting.

    Parameters
    ----------
    data : LongitudinalData
        The fitted container.
    fit : RegimenFit
        One fit.
    plan : Plan or None
        Its plan, ``None`` when it has none.
    mechanism : Mechanism
        The draw's mechanism.
    bounds : tuple of float
        The cumulative bounds.

    masses : ndarray or None
        Effective masses without normalization. Defaults to the observation weights.
    denominator : int or None
        Population size, including rows outside a subpanel. Defaults to the panel size.

    Returns
    -------
    float
        ``inf`` where :func:`clipped_mass` has no definition.
    """
    if masses is not None and not masses.any():
        return 0.0
    # The event factor of a separable effect carries composed over factual survival, which the
    # mass of either level does not count.
    if plan is None or fit.at_risk_levels:
        return float("inf")
    mass = clipped_mass(data, fit, plan, mechanism, bounds, masses=masses, denominator=denominator)
    if mass is None:
        return float("inf")
    if fit.hazard is not None:
        # The error of a risk is at most 1.
        return float(np.sum(mass))
    size = np.zeros(mass.size)
    for step in fit.steps:
        column = step.time - 1
        size[column] = residual_size(
            step,
            fit.cumulative_unbounded[:, column],
            fit.cumulative[:, column],
            data.weights if masses is None else masses,
        )
    return float(np.dot(mass, np.cumsum(size[::-1])[::-1]))


def clipped_mass(
    data: LongitudinalData,
    fit: RegimenFit,
    plan: Plan,
    mechanism: Mechanism,
    bounds: tuple[float, float],
    *,
    masses: FloatArray | None = None,
    denominator: int | None = None,
) -> FloatArray | None:
    r"""The clipped share of the population at each node, weighted by the bounded weight before.

    The mean over all rows of :math:`w\,\omega_{t-1} h_t`, on the rows at risk at :math:`t` that
    followed the plan until :math:`t - 1`.  :math:`\omega_{t-1}` is the bounded weight at the
    node before.  :math:`h_t = (1 - g_t / g_{b,t})_+` at a static or rule node, at the plan's
    arm, whether or not the row took it.  At a stochastic policy node it is the mean of the same
    over the arms, by the policy's density.

    Parameters
    ----------
    data : LongitudinalData
        The fitted container.
    fit : RegimenFit
        The fit.
    plan : Plan
        Its plan.
    mechanism : Mechanism
        The draw's mechanism.
    bounds : tuple of float
        The cumulative bounds.

    masses : ndarray or None
        Effective masses without normalization. Defaults to the observation weights.
    denominator : int or None
        Population size, including rows outside a subpanel. Defaults to the panel size.

    Returns
    -------
    FloatArray or None
        One mass per node up to the horizon.  ``None`` for a target that is a fold average, for
        a plan that reads, up to the horizon, a continuous dose, a modified treatment policy, an
        odds tilt, a trimmed ratio, or a policy whose retention nothing predicts at each arm, and
        when the upper bound clips a row at risk.
    """
    if plan.fold_average or fit.ratio_trim is not None or plan.label in mechanism.ratio_trims:
        return None
    # The numerator of a policy node is the plan's whole product, and an odds tilt has no density
    # before the mechanism is attached, so a plan with both is left out before it is asked.
    if plan.has_tilt and plan.has_policy:
        return None
    # A hazard fit's record holds the observed arm's probabilities, and an iterated-mean fit's
    # the plan's.  The mechanism gives the plan's for both, except for a learned rule, whose
    # fold rules only the fit's record knows.
    raw, bounded = (
        (fit.cumulative_unbounded, fit.cumulative)
        if fit.hazard is None
        else mechanism.cumulative_with_unbounded(data, plan, bounds)
    )
    assignment = np.asarray(fit.assignment if fit.hazard is None else plan.values)
    # From the plan: a hazard fit on a held design files no numerator.
    numerator = plan.cumulative_numerator(data)
    effective = data.weights if masses is None else masses
    masses = np.zeros(fit.horizon)
    before = np.ones(data.n)
    weight = np.ones(data.n)
    for time in range(1, fit.horizon + 1):
        column = time - 1
        rows = np.asarray(data.at_risk(assignment, time), dtype=bool) & (weight > 0.0)
        if plan.is_mtp_node(time) or plan.is_tilt_node(time):
            return None
        if plan.is_policy_node(time):
            arms = _arm_probabilities(data, plan, mechanism, time, before)
            if arms is None:
                return None
            density = np.asarray(plan.policy_at(time), dtype=float)
            limited = np.clip(arms, *bounds)
            if (rows[:, None] & (density > 0.0) & (arms > limited)).any():
                return None
            short = np.sum(density * _shortfall(arms, limited), axis=1)
        else:
            if (rows & (raw[:, column] > bounded[:, column])).any():
                return None
            short = _shortfall(raw[:, column], bounded[:, column])
        masses[column] = float(np.sum((effective * weight * short)[rows]) / (denominator or data.n))
        before = raw[:, column]
        reached = bounded[:, column]
        top = np.ones(data.n) if numerator is None else numerator[:, column]
        weight = np.where(reached > 0.0, top / np.where(reached > 0.0, reached, 1.0), 0.0)
    return masses


def _shortfall(raw: FloatArray, bounded: FloatArray) -> FloatArray:
    """The share of a probability that the lower bound adds, 0 where it does not clip."""
    clipped = raw < bounded
    return np.where(clipped, 1.0 - raw / np.where(clipped, bounded, 1.0), 0.0)


def _arm_probabilities(
    data: LongitudinalData, plan: Plan, mechanism: Mechanism, time: int, before: FloatArray
) -> FloatArray | None:
    """``(n, K)`` cumulative probability of each arm of a policy node, ``None`` if unknown."""
    if data.node_kind(time) != "categorical" or not mechanism.treatment_observed:
        return None
    treatment = np.asarray(mechanism.treatment_observed[time - 1], dtype=float)
    if treatment.shape != np.shape(plan.policy_at(time)):
        return None
    cumulative = before[:, None] * treatment
    if not data.censoring_names:
        return cumulative
    retention = mechanism.retention_by_arm[time - 1] if mechanism.retention_by_arm else None
    return None if retention is None else cumulative * retention


def residual_size(
    step: SequentialStep,
    raw: FloatArray,
    bounded: FloatArray,
    weights: FloatArray,
    multiplier: FloatArray | None = None,
) -> float:
    """The size of the error that one node's regression could have on the clipped rows.

    The largest of four root mean squares of the residual: over the followers, by their bounded
    weight; over the clipped followers with a positive raw probability, by the weight that the
    bound takes from them; over the followers with a raw probability of 0; and over all clipped
    followers.  The second and the last guard each other.  One follower with a tiny probability
    and a small residual can hold nearly all of the weight taken, and many followers just under
    the bound can hide a few far under it.

    Parameters
    ----------
    step : SequentialStep
        The targeted node.
    raw : FloatArray
        ``(n,)`` raw cumulative probability at the node.
    bounded : FloatArray
        ``(n,)`` the same after the bound.
    weights : FloatArray
        ``(n,)`` the observation weights.
    multiplier : ndarray or None
        Coefficient loading inside each residual size.

    Returns
    -------
    float
        The size on the unit scale, 0 when no follower has a weight.
    """
    residual = np.asarray(step.pseudo_outcome - step.targeted, dtype=float)
    if multiplier is not None:
        residual = residual * multiplier
    return _size(residual, weights * step.clever, step.trained_on, raw, bounded)


def _size(
    residual: FloatArray,
    weight: FloatArray,
    observed: BoolArray,
    raw: FloatArray,
    bounded: FloatArray,
) -> float:
    squares = residual**2
    follows = np.asarray(observed, dtype=bool) & (weight > 0)
    clipped = follows & (raw < bounded)
    zero = clipped & (raw <= 0.0)
    positive = clipped & ~zero
    taken = weight * (bounded / np.where(positive, raw, 1.0) - 1.0)
    plain = weight * bounded
    readings = ((follows, weight), (positive, taken), (zero, plain), (clipped, plain))
    return max(
        float(np.sqrt(np.average(squares[rows], weights=by[rows]))) if rows.any() else 0.0
        for rows, by in readings
    )


def _sizes(cell: RegimenFit, masses: FloatArray, loading: FloatArray | None = None) -> float:
    return sum(
        residual_size(
            step,
            cell.cumulative_unbounded[:, step.time - 1],
            cell.cumulative[:, step.time - 1],
            masses,
            loading,
        )
        for step in cell.steps
    )


def _clear(values: FloatArray, scale: float | None = None) -> FloatArray:
    maximum = np.max(np.abs(values)) if scale is None else scale
    return np.where(abs(values) < 1e-9 * maximum, 0.0, values)


def _loadings(matrix: FloatArray, design: FloatArray, column: int) -> FloatArray:
    row = np.linalg.solve(matrix.T, np.eye(len(matrix))[column])
    return np.asarray(design @ row, dtype=float)


def _projection_omission(
    data: LongitudinalData,
    cells: Sequence[RegimenFit],
    plans: Mapping[str, Plan],
    mechanism: Mechanism,
    bounds: tuple[float, float],
    design: FloatArray,
    weighted: FloatArray,
    jacobian: FloatArray,
    column: int,
    scale: float,
    curve: FloatArray,
    prefix: tuple[FloatArray, FloatArray] | None,
    baseline: FloatArray | None,
    residual: FloatArray | None,
) -> tuple[FloatArray | None, float]:
    """Restore one score column, re-solving its derivative for changing prefix mass."""
    w = np.asarray(data.weights)
    original = _loadings(jacobian, weighted, column)
    load = _clear(original)
    restored = load
    delta = None
    unknown = np.zeros(data.n, dtype=bool)
    if prefix is not None:
        raw, bounded = prefix
        used = (w > 0) & np.any(weighted != 0, axis=(1, 2))
        invalid = used & ((raw <= 0) | ~np.isfinite(raw))
        ratio = np.divide(bounded, raw, out=np.ones_like(bounded), where=used & ~invalid)
        if invalid.any() or np.ptp(ratio[used]) != 0:
            changed = weighted * ratio[:, None, None]
            derivative = np.einsum("i,icp,icq->pq", w, changed, design) / data.n
            try:
                auxiliary = _loadings(derivative, changed, column)
            except np.linalg.LinAlgError:
                return np.full(data.n, np.inf), np.inf
            if not np.isfinite(auxiliary).all():
                return np.full(data.n, np.inf), np.inf
            restored = _clear(auxiliary)
            delta = _clear(auxiliary - original, max(abs(original).max(), abs(auxiliary).max()))
            unknown = invalid & np.any(restored != 0, axis=1)
            if not delta.any() and not unknown.any():
                delta = None
                restored = load
    total = np.zeros(data.n)
    error = 0.0
    changed_score = delta is not None
    for i, cell in enumerate(cells):
        mass = w * abs(load[:, i])
        error += scale * omission_error(
            data, cell, plans.get(cell.regimen.label), mechanism, bounds, masses=mass
        )
        if delta is not None:
            assert baseline is not None and residual is not None
            moved = w * abs(delta[:, i])
            error += np.mean(moved * abs(baseline[:, i])) + moved.mean() * scale * _sizes(
                cell, moved
            )
            total += w * restored[:, i] * (baseline[:, i] + residual[:, i])
        omitted = cell.omitted_curve_scaled
        if omitted is None:
            continue
        read = (w > 0) & (restored[:, i] != 0)
        unknown |= read & ~np.isfinite(omitted)
        keep = read & ~unknown
        total[keep] += restored[keep, i] * (scale * omitted[keep])
        changed_score |= bool(
            np.any(read & (omitted != 0))
            or any(
                np.any(
                    read
                    & step.trained_on
                    & (step.clever != 0)
                    & (
                        cell.cumulative[:, step.time - 1]
                        != cell.cumulative_unbounded[:, step.time - 1]
                    )
                )
                for step in cell.steps
            )
        )
    if delta is not None:
        total -= curve
    if not np.isfinite(total).all():
        return np.where(np.isfinite(total), total, np.inf), np.inf
    if unknown.any():
        total[unknown] = np.inf
        if prefix is not None and np.any(unknown & (prefix[0] <= 0)):
            error = np.inf
    return (total if changed_score else None), float(error)
