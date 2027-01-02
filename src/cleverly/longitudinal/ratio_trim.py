r"""Quantile trimming of the per-node density ratios of a longitudinal fit.

``LTMLE(ratio_trim=q)`` applies the trimming rule of ``lmtp`` 1.5.4 (``lmtp_control(.trim=)``).
The rule reads the ``(n, T)`` matrix of per-node ratios

.. math::

    r_t(i) = \frac{\pi_t(A_t \mid H_t)\, 1\{C_t = 1\}}{g_t(A_t \mid H_t)\, c_t(H_t, A_t)},

evaluated at the observed arm and the observed history, from the unbounded mechanism.  An
entry is zero by node ``t`` alone: the unit was not at risk at ``t``, it was censored at
``t``, or its treatment at ``t`` has zero intervention density (``lmtp``'s ``followed`` reads
``A_t`` only, ``density_ratios.R:55-61``).  So a unit that left a static plan at ``s < t``
and follows it at ``t`` has a positive entry at ``t``.

One quantile ``Q_q`` of all ``n x T`` entries, zeros included, is computed with R's default
type 7 (``utils.R:41-42``, ``density_ratios.R:21``).  The entries of a row
of observation weight zero are left out, since that row enters no mean.  Every entry above the
threshold is replaced by
``Q_q``, and the cumulative trimmed ratio is the running product
:math:`\tilde R_t = \prod_{s \le t} \min(r_s, Q_q)` (``eif.R:8-15``).  ``lmtp`` therefore trims
the per-node ratios and not the cumulative one, and a cross-fitted fit trims the pooled
out-of-fold matrix once, not per fold.

The trim composes with ``g_bounds`` through the mechanism it implies.  The shipped clever
covariate is ``num_cum / bound(g_cum, lower, upper)``, with ``num_cum`` the running product
of :math:`\pi_t` and ``g_cum`` the running product of the mechanism factors.  The trimmed
ratio implies the cumulative mechanism :math:`\tilde g_{\mathrm{cum}} = num_{\mathrm{cum}} /
\tilde R_t`, and the clever covariate becomes ``num_cum / bound(g~_cum, lower, upper)``.
On a row whose entries through ``t`` were never trimmed, ``g~_cum`` is the shipped
``g_cum`` itself, so the clever covariate is the shipped one for every pair of bounds,
``upper < 1`` included.  A row with ``R~_t = 0`` has left the plan or the study by ``t``,
and the masks give it a zero clever covariate.

On the hazard path (``survival_model="hazard"``) the clever covariate is a function of the arm
or of the treatment path, read at the observed one by the score and at the regimen's ones by
the submodel (:mod:`cleverly.longitudinal.hazard`).  :func:`trimmed_level_weights` caps every
per-node factor :math:`e_{r,s} = q_{r,s} / (g_s c_s)` of that function at the regimen's
:math:`Q_q`, read from the same matrix of observed entries, and composes the capped product with
``g_bounds`` through :func:`bound_implied`, the composition
:meth:`~cleverly.longitudinal.sequential.Mechanism.cumulative_with_unbounded` applies.  At the
observed arm of a unit at risk the factors are the entries, so the trimmed hazard weight there
is the iterated-mean one.  On a path slot the weight also carries the policy mass of the nodes
after the node, as the untrimmed slot weight does.

A trim that binds keeps a remainder term of the size of the error of the outcome regressions
or, on a hazard fit, of the hazard models, at every sample size, so a fit whose trim binds
reports the ``"trimmed_ratio_plugin"`` status (:mod:`cleverly._inference_status`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from ..data.weighting import positive_rows
from ..exceptions import DataError
from ..utils.bounds import bound
from .data import LongitudinalData
from .regimen import Plan

if TYPE_CHECKING:
    from .sequential import Mechanism

__all__ = [
    "RatioTrim",
    "TrimmedWeights",
    "bound_implied",
    "check_ratio_trim",
    "node_ratio_entries",
    "path_densities",
    "trim_ratios",
    "trimmed_level_weights",
]


def check_ratio_trim(ratio_trim: float | None) -> None:
    """Refuse a ``ratio_trim`` that is not a quantile strictly between 0 and 1.

    Parameters
    ----------
    ratio_trim : float or None
        The declared quantile, or ``None`` for no trim.

    Raises
    ------
    ValueError
        When ``ratio_trim`` is not ``None`` and not a real number in ``(0, 1)``.
    """
    if ratio_trim is None:
        return
    valid = (
        isinstance(ratio_trim, (int, float, np.floating))
        and not isinstance(ratio_trim, bool)
        and 0.0 < float(ratio_trim) < 1.0
    )
    if not valid:
        raise ValueError(
            f"ratio_trim must be a quantile strictly between 0 and 1; got {ratio_trim!r}. "
            "ratio_trim=None trims nothing"
        )


@dataclass(frozen=True)
class RatioTrim:
    """One plan's trimmed per-node density ratios.

    Parameters
    ----------
    quantile : float
        The declared quantile ``q`` of ``ratio_trim=``.
    threshold : float
        ``Q_q``, the type-7 quantile of the entries of the rows with positive weight.
    entries : FloatArray
        ``(n, T)`` untrimmed per-node ratios at the observed arm and history.
    cumulative : FloatArray
        ``(n, T)`` running product of the trimmed entries, :math:`\\tilde R_t`.
    trimmed : BoolArray
        ``(n, T)`` indicator that an entry lay above :attr:`threshold`.
    rows : BoolArray or None
        The rows of positive observation weight, whose entries set :attr:`threshold`, or
        ``None`` when that is every row.

    Attributes
    ----------
    trimmed_share : float
    """

    quantile: float
    threshold: float
    entries: FloatArray
    cumulative: FloatArray
    trimmed: BoolArray
    rows: BoolArray | None = None

    @property
    def trimmed_share(self) -> float:
        """The share of the positive entries that the trim moved, on :attr:`rows`.

        Returns
        -------
        float
            Trimmed entries over positive entries; zero when no entry is positive.
        """
        rows = slice(None) if self.rows is None else self.rows
        positive = int(np.count_nonzero(self.entries[rows] > 0.0))
        return float(np.count_nonzero(self.trimmed[rows])) / positive if positive else 0.0

    def implied_cumulative(self, numerator: FloatArray, raw: FloatArray) -> FloatArray:
        """``(n, T)`` cumulative mechanism the trimmed ratio implies, before ``g_bounds``.

        Parameters
        ----------
        numerator : FloatArray
            ``(n, T)`` running product of the intervention density at the observed arms.
        raw : FloatArray
            ``(n, T)`` running product of the unbounded mechanism factors at the plan.

        Returns
        -------
        FloatArray
            ``numerator / cumulative`` where an entry through ``t`` was trimmed and the
            trimmed ratio is positive, and ``raw`` elsewhere.
        """
        touched = np.logical_or.accumulate(self.trimmed, axis=1)
        positive = self.cumulative > 0.0
        safe = np.where(positive, self.cumulative, 1.0)
        return np.where(touched & positive, numerator / safe, raw)


def node_ratio_entries(data: LongitudinalData, plan: Plan, mechanism: Mechanism) -> FloatArray:
    """``(n, T)`` per-node ratio of one plan, as ``lmtp`` builds it before the trim.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plan : Plan
        The resolved plan, with its policy numerators attached.
    mechanism : Mechanism
        The fitted, unbounded mechanism.

    Returns
    -------
    FloatArray
        The intervention density at the observed arm times the retention indicator, over the
        treatment and retention probabilities at the observed history.  Zero where the unit
        is not at risk at the node, where it was censored there, or where the density or the
        denominator is zero.
    """
    density = plan.intervention_density(data)
    columns = []
    rows = np.arange(data.n)
    for time in range(1, data.n_times + 1):
        observed = mechanism.treatment_observed[time - 1]
        if data.node_kind(time) == "mixed":
            # The slot of a mixed node holds 0.0 on every present row, so it is no cell code.
            # The mechanism's factor is the observed cell's probability on the density route
            # and one on the classifier route, both at the observed history.
            treatment = np.asarray(mechanism.treatment[time - 1][plan.label], dtype=float)
        elif observed.shape[1]:
            codes = np.nan_to_num(data.treatment[:, time - 1], nan=0.0).astype(np.int64)
            treatment = observed[rows, codes]
        else:
            # A held node, or a continuous node, whose density ratio is the numerator.
            treatment = np.ones(data.n)
        if data.censoring_names:
            retention = mechanism.censoring_observed[time - 1]
            stayed = data.uncensored_through(time)
        else:
            retention = np.ones(data.n)
            stayed = np.ones(data.n, dtype=bool)
        at_risk = data.event_free_through(time - 1) & stayed
        denominator = treatment * retention
        positive = at_risk & (denominator > 0.0)
        safe = np.where(positive, denominator, 1.0)
        columns.append(np.where(positive, density[:, time - 1] / safe, 0.0))
    return np.column_stack(columns)


def trim_ratios(
    data: LongitudinalData, plans: Sequence[Plan], mechanism: Mechanism, quantile: float
) -> dict[str, RatioTrim]:
    """Trim every plan's per-node ratios at one declared quantile.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The resolved plans, with their policy numerators attached.
    mechanism : Mechanism
        The fitted, unbounded mechanism.
    quantile : float
        The declared ``ratio_trim=``.

    Returns
    -------
    dict of str to RatioTrim
        One record per plan label.

    Raises
    ------
    DataError
        When the quantile of a plan's entries is zero, which would set every ratio to zero.
    """
    trims: dict[str, RatioTrim] = {}
    rows = positive_rows(data.weights)
    for plan in plans:
        entries = node_ratio_entries(data, plan, mechanism)
        read = entries if rows is None else entries[rows]
        threshold = float(np.quantile(read.ravel(), quantile, method="linear"))
        if not threshold > 0.0:
            share = float(np.mean(read == 0.0))
            raise DataError(
                f"ratio_trim={quantile!r} trims the per-node density ratios of regimen "
                f"{plan.label!r} at 0: {share:.3g} of its {read.size} entries are zero, "
                "because the units left the plan, were censored or had the event. Every "
                "ratio would then be zero. Raise ratio_trim above that share, or omit it"
            )
        trimmed = entries > threshold
        kept = np.minimum(entries, threshold)
        trims[plan.label] = RatioTrim(
            quantile=float(quantile),
            threshold=threshold,
            entries=entries,
            cumulative=np.cumprod(kept, axis=1, dtype=np.float64),
            trimmed=trimmed,
            rows=rows,
        )
    return trims


def bound_implied(
    implied: FloatArray, touched: BoolArray, bounds: tuple[float, float], *, has_policy: bool
) -> FloatArray:
    """Compose a cumulative mechanism that a trimmed ratio implies with ``g_bounds``.

    The one composition of the trim with the bounds, which the iterated-mean cumulative
    product (:meth:`~cleverly.longitudinal.sequential.Mechanism.cumulative_with_unbounded`)
    and the hazard weights (:func:`trimmed_level_weights`) share.

    Parameters
    ----------
    implied : FloatArray
        The implied cumulative mechanism, the raw prefix where the trim moved nothing.
    touched : BoolArray
        Where some per-node ratio through the node was trimmed, the same shape.
    bounds : tuple of float
        The ``g_bounds`` pair ``(lower, upper)``.
    has_policy : bool
        Whether the plan the ratio belongs to has a policy node.  On a touched cell of such
        a plan only the lower bound applies: the implied mechanism holds the policy density
        in its numerator, so it is no probability, and an upper bound of one would restore
        the untrimmed weight.

    Returns
    -------
    FloatArray
        ``bound(implied, lower, upper)``, and ``max(implied, lower)`` on a touched cell of a
        plan with a policy node.
    """
    lower, upper = bounds
    limited = bound(implied, lower, upper)
    if not has_policy:
        return limited
    return np.where(touched, np.maximum(implied, lower), limited)


@dataclass(frozen=True)
class TrimmedWeights:
    r"""The trimmed clever weights of a hazard fit, by regimen, unit, node and slot.

    A slot is a level of the baseline treatment, or a treatment path on a design with a
    treatment at several nodes.

    Parameters
    ----------
    weight : FloatArray
        ``(R, n, T, L)`` :math:`\tilde w_{r,k}`, which replaces
        :math:`q_r / \mathrm{bound}(g G_k)` in the clever covariate.
    implied : FloatArray
        ``(R, n, T, L)`` the implied cumulative mechanism :math:`\tilde c_{r,k}` before
        ``g_bounds``, the raw prefix where :attr:`moved` is false.
    bounded : FloatArray
        ``(R, n, T, L)`` :attr:`implied` after :func:`bound_implied`.
    moved : BoolArray
        ``(R, n, T, L)`` the cells whose weight the trim set: a factor through the node lies
        above the threshold and the capped product is positive.
    owner : IntArray or None
        ``(L,)`` the regimen that owns each path slot, ``None`` when every regimen reads every
        level.
    """

    weight: FloatArray
    implied: FloatArray
    bounded: FloatArray
    moved: BoolArray
    owner: IntArray | None = None


def trimmed_level_weights(
    data: LongitudinalData,
    plans: Sequence[Plan],
    slots: Sequence[Plan],
    mechanism: Mechanism,
    g_bounds: tuple[float, float],
    *,
    q: FloatArray,
    owner: IntArray | None = None,
) -> TrimmedWeights:
    r"""The trimmed hazard clever weight of every regimen at every level or path slot.

    For regimen :math:`r` and slot :math:`u` the per-node factor is
    :math:`e_{r,s}(u) = q_{r,s}(u_s \mid \bar u_{s-1}, W) / (g_s(u_s) c_s(\bar u_s))`, from the
    unbounded mechanism at the slot, with :math:`q_{r,1} = q_r` and :math:`q_{r,s} = 1` after
    the first node of a held design.  It is zero where the density or the mechanism is zero,
    as an entry of :func:`node_ratio_entries` is.  With :math:`Q` the regimen's threshold, a
    cell is touched when some :math:`e_{r,s} > Q`, :math:`s \le k`, and moved when it is
    touched and :math:`P_k = \prod_{s \le k} \min(e_{r,s}, Q)` is positive.  On a moved cell
    the implied cumulative is :math:`\tilde c_{r,k} = m_{r,k} / P_k`, with
    :math:`m_{r,k} = \prod_{s \le k} q_{r,s}` the regimen's mass through the node, and the
    weight is

    .. math::

        \tilde w_{r,k}(u) = \frac{m_{r,k}}{B_r(\tilde c_{r,k})}
            \prod_{s > k} q_{r,s}(u_s \mid \bar u_{s-1}, W),

    with :math:`B_r` of :func:`bound_implied` at the regimen's own ``has_policy``.  The last
    product is the policy mass of the later nodes, which the untrimmed slot weight
    :math:`q_r(u) / (g G)_k(u)` carries too.  Every other cell keeps the untrimmed weight
    :math:`q_r(u) / \mathrm{bound}((g G)_k(u))`, computed as the hazard targeting computes it.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The regimens' plans, in report order.  A regimen without a trim in
        ``mechanism.ratio_trims`` keeps its untrimmed weight.
    slots : sequence of Plan
        One static plan per level (:func:`~cleverly.longitudinal.hazard.level_plans`) or per
        path slot (:class:`~cleverly.longitudinal.hazard.PathSlots`), at which the mechanism
        was evaluated.
    mechanism : Mechanism
        The fitted, unbounded mechanism, with the trims attached.
    g_bounds : tuple of float
        The cumulative bounds.
    q : FloatArray
        ``(R, n, L)`` the regimens' mass :math:`q_r(u \mid W)` at each slot, the whole path's
        on a path slot.
    owner : IntArray or None
        ``(L,)`` the regimen that owns each path slot, ``None`` on a held design.

    Returns
    -------
    TrimmedWeights
        The weights, the implied cumulatives and the moved cells.
    """
    n, n_times = data.n, data.n_times
    shape = (len(plans), n, n_times, len(slots))
    weight = np.zeros(shape)
    implied = np.zeros(shape)
    bounded = np.zeros(shape)
    moved = np.zeros(shape, dtype=bool)
    for u, slot in enumerate(slots):
        raw, limited = mechanism.cumulative_with_unbounded(data, slot, g_bounds)
        inverse = 1.0 / np.asarray(limited, dtype=float)
        denominator = np.column_stack(
            [_node_factor(data, slot, mechanism, time) for time in range(1, n_times + 1)]
        )
        codes = np.asarray(slot.values, dtype=np.int64)
        for r, plan in enumerate(plans):
            implied[r, :, :, u] = raw
            bounded[r, :, :, u] = limited
            if owner is not None and int(owner[u]) != r:
                continue
            weight[r, :, :, u] = q[r][:, u][:, None] * inverse
            trim = mechanism.ratio_trims.get(plan.label)
            if trim is None:
                continue
            if owner is None:
                density = np.ones((n, n_times))
                density[:, 0] = q[r][:, u]
            else:
                density = path_densities(data, plan, codes)
            positive = (density > 0.0) & (denominator > 0.0)
            factor = np.where(positive, density / np.where(positive, denominator, 1.0), 0.0)
            capped = np.cumprod(np.minimum(factor, trim.threshold), axis=1)
            cell = np.logical_or.accumulate(factor > trim.threshold, axis=1) & (capped > 0.0)
            if not cell.any():
                continue
            mass = np.cumprod(density, axis=1)
            after = np.ones((n, n_times))
            after[:, :-1] = np.flip(np.cumprod(np.flip(density[:, 1:], axis=1), axis=1), axis=1)
            cumulative = np.where(cell, mass / np.where(cell, capped, 1.0), raw)
            composed = bound_implied(cumulative, cell, g_bounds, has_policy=plan.has_policy)
            implied[r, :, :, u] = cumulative
            bounded[r, :, :, u] = composed
            moved[r, :, :, u] = cell
            weight[r, :, :, u] = np.where(cell, mass / composed * after, weight[r, :, :, u])
    return TrimmedWeights(weight, implied, bounded, moved, owner)


def path_densities(data: LongitudinalData, plan: Plan, codes: IntArray) -> FloatArray:
    r"""``(n, T)`` the regimen's density :math:`q_{r,s}(u_s \mid \bar u_{s-1}, W)` of one path.

    The path slots hold only the product over the nodes
    (:class:`~cleverly.longitudinal.hazard.PathSlots`), so a trimmed fit recomputes each node's
    factor as the slots were enumerated: the known policy at the slot's earlier codes
    (:func:`~cleverly.longitudinal.regimen.counterfactual_policy_density`), the attached
    density at a tilt node, and one at a static or rule node, where the slot's code is the
    regimen's.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel of a design with a treatment at several nodes.
    plan : Plan
        The regimen's plan, the owner of the slot.
    codes : IntArray
        ``(n, T)`` the slot's dense codes.

    Returns
    -------
    FloatArray
        One column per node; its running product is the slot's mass.
    """
    from .regimen import DynamicRegimen, counterfactual_policy_density

    density = np.ones((data.n, data.n_times))
    regimen = plan.regimen
    if not isinstance(regimen, DynamicRegimen):
        return density
    for time in range(1, data.n_times + 1):
        if regimen.is_policy(time):
            at = counterfactual_policy_density(regimen, data, time, codes.astype(float))
        elif regimen.is_tilt(time):
            at = np.asarray(plan.policy_at(time), dtype=float)
        else:
            continue
        density[:, time - 1] = at[np.arange(data.n), codes[:, time - 1]]
    return density


def _node_factor(data: LongitudinalData, slot: Plan, mechanism: Mechanism, time: int) -> FloatArray:
    """``(n,)`` the unbounded treatment and retention factor of node ``time`` at a slot.

    The factor the cumulative product multiplies at the node, and the denominator of an entry
    of :func:`node_ratio_entries`: the treatment probability, times the retention probability
    on a panel with censoring.
    """
    treatment = np.asarray(mechanism.treatment[time - 1][slot.label], dtype=float)
    if not data.censoring_names:
        return treatment
    return treatment * np.asarray(mechanism.censoring[time - 1][slot.label], dtype=float)
