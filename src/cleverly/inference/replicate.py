r"""The replicate-weight variances of a survey design (roadmap X2).

A fit on data with ``replicates=`` (:mod:`cleverly.data.replicates`) keeps every point estimate
and replaces each estimate's variance with one of two replicate variances.

**Linearized, the default** (``replicate_variance="linearized"``). Each estimate stores its
influence curve :math:`\mathrm{IC}_i=\tilde w_iD_i`. With the multipliers
:math:`m_{ri}=w_{ri}/w_i`,

.. math::

    t_r=\frac1n\sum_i m_{ri}\,\mathrm{IC}_i,\qquad t_0=\frac1n\sum_i\mathrm{IC}_i,\qquad
    \hat\Sigma_{\text{rep}}=\text{scale}\sum_r\text{rscale}_r\,(t_r-c)(t_r-c)^\top,

with :math:`c=t_0` under ``mse=True`` and :math:`c` the mean of the :math:`t_r` with positive
rscale otherwise, as R ``survey``'s ``svrVar`` computes it. :math:`t_r-t_0` is the change in the
weighted total of the fixed values :math:`D_i` when replicate :math:`r`'s weights replace the
full-sample weights, the replicate of Kolenikov's (2010) eq. (2) linearized statistic. It carries
no denominator of its own, so one formula serves every target, and it is linear in the curve,
so a contrast, a ratio, a transform and a band all read it exactly. For BRR, Fay, JK1 and JKn on
uncalibrated weights it equals the with-replacement stratified variance of the curve over PSU
totals (Krewski and Rao 1981, p. 1013; Kolenikov 2010, Section 3.4), which on a cross-fitted
curve is Karim's (2026) eq. (3).

**Refit, opt-in** (``replicate_variance="refit"``). The whole estimator is refitted once per
replicate column under that column's weights, and the variance is the same quadratic form over
the refitted estimates :math:`\hat\theta_r` on each estimate's inference scale, centred at the
full-sample estimate or at the replicates' mean. A one-step expansion of the stacked estimating
equations of a GLM-nuisance TMLE gives :math:`\hat\theta_r-\hat\theta=\ell_r+\rho_r`, with
:math:`\ell_r` the replicate of the linearized total of the stack's own influence curve,
nuisance-estimation terms included, and :math:`\rho_r` of relative order :math:`J^{-1}`
(deletion types) or :math:`J^{-1/2}` (BRR, Fay, bootstrap). A refit that raises, or whose
estimate takes a parameter status, leaves the variance undefined, and the estimate takes
``"replicate_refit_plugin"``; no replicate is dropped, because dropping one breaks the balance
of BRR and Fay and the one-deletion-per-PSU structure of the jackknife.

**The reference.** Every interval takes a Student t with the estimate's design df
(:func:`estimate_df`): the structural df of :func:`~cleverly.data.replicates.replicate_df` over
the groups that hold the estimate's non-zero curve rows, and for the bootstrap the
Satterthwaite combination :math:`(1/\text{df}+1/(R-1))^{-1}` with the Monte Carlo df.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal, cast

import numpy as np

from .._inference_status import (
    DEFAULT_POINT_INTERVAL_CLUSTERS,
    ESTIMAND_FLOOR_STATUSES,
    FEW_DECIDING_UNITS_STATUS,
    PARAMETER_STATUSES,
    REPLICATE_DF_FLOOR,
    REPLICATE_REFIT_FLOOR_STATUS,
    REPLICATE_REFIT_STATUS,
    UNSEEN_HISTORY_STATUS,
    precedent_status,
    supplies_inference,
)
from .._refusal import Refusal, RefusalReason
from .._typing import BoolArray, FloatArray
from ..data.replicates import ReplicateWeights, replicate_df
from .cluster_jackknife import keep_withheld, reads_refits, refit_withheld

__all__ = [
    "BOOTSTRAP_REFUSAL",
    "CLUSTER_STATUSES",
    "CONCENTRATED_PSU_STATUS",
    "CROSS_FIT_REFIT_REFUSAL",
    "FOLD_EVALUATION_REFUSAL",
    "POLICY_WEIGHTED_REFUSAL",
    "REFIT_LIMIT_REFUSAL",
    "REFIT_WITHOUT_REPLICATES_REFUSAL",
    "REPLICATE_VARIANCES",
    "SECOND_MOMENT_REFUSAL",
    "STOPPING_SLACK",
    "TARGETING_CURVE_REFUSAL",
    "RefitCovariance",
    "ReplicateRoute",
    "ReplicateVariance",
    "baseline_refusal",
    "centring_bound",
    "centring_message",
    "estimate_df",
    "jackknife_beside_replicates",
    "refit_estimates",
    "refit_fit",
    "refit_floor_refusal",
    "replicate_band_units",
    "replicate_centring_warning",
    "replicate_covariance",
    "replicate_estimates",
    "replicate_reference_note",
    "replicate_statistics",
    "replicate_summary_line",
    "replicate_variance",
    "uncentred_estimates",
    "variance_operator",
]

#: The two replicate variances.
ReplicateRoute = Literal["linearized", "refit"]

#: The accepted values of ``replicate_variance=``.
REPLICATE_VARIANCES: Final[tuple[str, ...]] = ("linearized", "refit")

#: The cluster-count statuses, which speak of the cluster variance a replicate fit no longer
#: reports, so the stamping maps them back to ``"influence_curve"``. The estimand-floor
#: statuses (``"few_cluster_estimand_plugin"``, ``"unmeasured_estimand_plugin"``) are among
#: them: the replicate interval reads the design df and the replicate rows, never a cluster
#: floor.
CLUSTER_STATUSES: Final = frozenset(
    {"few_cluster_plugin", "no_cluster_variance_plugin", *ESTIMAND_FLOOR_STATUSES}
)

#: The status of a replicate estimate whose PSUs hold concentrated weight mass.
CONCENTRATED_PSU_STATUS: Final = "concentrated_psu_plugin"

#: The status of an estimate whose design df is below 1.
_NO_DF_STATUS: Final = "no_cluster_variance_plugin"

#: The alternative of every refusal of the refit route.
_LINEARIZED_ALTERNATIVE: Final[str] = "Use the default replicate_variance='linearized'."

#: ``replicate_variance="refit"`` under cross-fitting.
CROSS_FIT_REFIT_REFUSAL: Final[Refusal] = Refusal(
    RefusalReason.INFERENCE_GAP,
    "replicate_variance='refit' holds the drawn split fixed, and a replicate that zeroes every "
    "PSU a fold trains on changes the estimator it is meant to resample. GLM nuisances need no "
    "cross-fitting.",
    alternative=(
        "Fit in sample (cross_fit=False), or use the default replicate_variance='linearized'."
    ),
)

#: The remedy where the split came from ``refit(frozen_folds=...)`` and not from a setting.
REFIT_SPLIT_ALTERNATIVE: Final = (
    "Give refit no split, so that it fits in sample, or use the default "
    "replicate_variance='linearized'."
)

#: ``n_bootstrap`` beside a replicate design.
BOOTSTRAP_REFUSAL: Final[Refusal] = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "n_bootstrap resamples rows or clusters independently, which ignores the strata the "
    "replicate weights encode, and the fit would report two variances for one interval.",
    alternative="Use the replicate variance alone (n_bootstrap=0).",
)

#: The fold-evaluated estimate beside a replicate design.
FOLD_EVALUATION_REFUSAL: Final[Refusal] = Refusal(
    RefusalReason.INFERENCE_GAP,
    "The fold-evaluated estimate averages fold plug-ins whose curves are uncentred within each "
    "fold (cluster.cross_validated_variance), and no replicate form of that variance is derived "
    "here.",
    alternative=(
        "Use the default stacked report, cv_evaluation=False, which the replicate variance covers."
    ),
)

#: ``variance="policy_weighted"`` beside a replicate design.
POLICY_WEIGHTED_REFUSAL: Final[Refusal] = Refusal(
    RefusalReason.INFERENCE_GAP,
    "variance='policy_weighted' raises the curve variance to a policy-weighted second moment "
    "that is not a total of the curve, and no replicate form of it is derived here.",
    alternative="Use variance='influence_curve'.",
)

#: The stacked cross-fitted natural-course mean beside a replicate design.
SECOND_MOMENT_REFUSAL: Final[Refusal] = Refusal(
    RefusalReason.INFERENCE_GAP,
    "This estimate reports the uncentred second moment of its curve, which has no replicate "
    "form here.",
    alternative="Fit it in sample (cross_fit=False).",
)

#: A targeting curve on a replicate design: its intervals and band come from half-sample draws
#: of the PSU groups, which read neither the strata nor the replicate columns.
TARGETING_CURVE_REFUSAL: Final[Refusal] = Refusal(
    RefusalReason.INFERENCE_GAP,
    "the targeting curve's intervals and band come from half-sample draws of the independent "
    "units, and on a replicate design those draws would resample the PSU groups without the "
    "design strata or the replicate weight columns, so they would not estimate the design "
    "variance.",
    alternative=(
        "Assess the score on data without replicates=, or report the replicate-weight "
        "interval of the ATE and of the group effects fitted as their own estimands."
    ),
    roadmap="X92",
)

#: ``replicate_variance="refit"`` on data that declare no replicate design.
REFIT_WITHOUT_REPLICATES_REFUSAL: Final[Refusal] = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "replicate_variance='refit' refits once per replicate weight column, and these data "
    "declare no replicates=, so the setting would change nothing.",
    alternative="Declare replicates= on the design or the data, or drop replicate_variance.",
)

#: Why the refit route reports no sensitivity limit, truncation curve or tilt limit.
REFIT_LIMIT_REFUSAL: Final[Refusal] = Refusal(
    RefusalReason.INFERENCE_GAP,
    "this fit reports the refitted replicate variance (replicate_variance='refit'), and the "
    "limits of this operation read the variance of re-targeted or bias-adjusted points, which "
    "would need one refit per replicate column at every point.",
    alternative="Refit with the default replicate_variance='linearized' for the limits.",
    roadmap="F28",
)


def baseline_refusal(engine: str) -> Refusal:
    """The refusal of ``replicates=`` on a non-TMLE engine.

    Parameters
    ----------
    engine : str
        The engine's name, such as ``"GComputationMethod"``.

    Returns
    -------
    Refusal
        Code ``api_redirection``.
    """
    return Refusal(
        RefusalReason.API_REDIRECTION,
        f"replicates= is read by the TMLE estimators. {engine} is a baseline or an auxiliary "
        "of them, and no new work extends it (decision 2026-11-14).",
        alternative="Fit TMLE, LTMLE, SDR or IPSI with the same design.",
    )


def jackknife_beside_replicates(floor: int = REPLICATE_DF_FLOOR) -> Refusal:
    """The refusal of ``cluster_variance="jackknife"`` beside a replicate design.

    Parameters
    ----------
    floor : int, default=REPLICATE_DF_FLOOR
        The df floor of the refit route on an in-sample TMLE.

    Returns
    -------
    Refusal
        Code ``invalid_declaration``.
    """
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        "cluster_variance='jackknife' and replicates= both replace the influence-curve "
        "variance, so the fit would report two variances for one interval. For a JK1 or JKn "
        "replicate design, replicate_variance='refit' refits once per deleted PSU with the "
        "design's stratum rescaling; for an in-sample TMLE it needs an estimate df of at least "
        f"{floor} on the design and on every declared baseline stratum.",
    )


def refit_floor_refusal(where: str, df: float, floor: int = REPLICATE_DF_FLOOR) -> Refusal:
    """The preflight refusal of the refit route below :data:`REPLICATE_DF_FLOOR`.

    Parameters
    ----------
    where : str
        ``"a design"`` or ``"baseline stratum {name}"``.
    df : float
        The estimate df there.
    floor : int, default=REPLICATE_DF_FLOOR
        The floor.

    Returns
    -------
    Refusal
        Code ``inference_gap``, reopened by F28.
    """
    return Refusal(
        RefusalReason.INFERENCE_GAP,
        "replicate_variance='refit' is refused for an in-sample TMLE on "
        f"{where} with {df:g} degrees of freedom. It is the delete-one-PSU jackknife refit when "
        "the replicates are JK1 deletions, and the registered few-cluster-floor-tmle study finds "
        "that jackknife not non-inferior at 6 clusters. The registered replicate-weight-tmle "
        f"study measured the refit at {floor} or more degrees of freedom, and none below.",
        alternative=_LINEARIZED_ALTERNATIVE,
        roadmap="F28",
    )


def replicate_statistics(curves: FloatArray, rw: ReplicateWeights) -> tuple[FloatArray, FloatArray]:
    r"""The replicate totals :math:`t_r` and the full-sample total :math:`t_0` of each curve.

    Parameters
    ----------
    curves : ndarray
        ``(n,)`` or ``(n, k)`` influence curves.
    rw : ReplicateWeights
        The design.

    Returns
    -------
    tuple of ndarray
        ``(R, k)`` :math:`t_r=\frac1n\sum_im_{ri}\mathrm{IC}_i` and ``(k,)``
        :math:`t_0=\frac1n\sum_i\mathrm{IC}_i`.
    """
    values = np.asarray(curves, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    n = values.shape[0]
    if n != rw.multipliers.shape[0]:
        raise ValueError(
            f"the curve has {n} rows and the replicate design {rw.multipliers.shape[0]}"
        )
    return rw.multipliers.T @ values / n, values.sum(axis=0) / n


def _centre(values: FloatArray, full: FloatArray, rw: ReplicateWeights) -> FloatArray:
    """The deviations of ``values`` from the design's centre."""
    if rw.mse:
        return values - full[None, :]
    live = rw.rscales > 0.0
    return values - values[live].mean(axis=0)[None, :]


def _quadratic(deviations: FloatArray, rw: ReplicateWeights) -> FloatArray:
    """``scale * sum_r rscale_r d_r d_r^T``."""
    weighted = deviations * rw.rscales[:, None]
    return np.asarray(rw.scale * (weighted.T @ deviations), dtype=float)


def replicate_covariance(curves: FloatArray, rw: ReplicateWeights) -> FloatArray:
    r"""The linearized replicate covariance :math:`\hat\Sigma_{\text{rep}}` of ``curves``.

    Parameters
    ----------
    curves : ndarray
        ``(n, k)`` influence curves, or ``(n,)``.
    rw : ReplicateWeights
        The design.

    Returns
    -------
    ndarray
        ``(k, k)``.
    """
    totals, full = replicate_statistics(curves, rw)
    return _quadratic(_centre(totals, full, rw), rw)


def replicate_variance(curve: FloatArray, rw: ReplicateWeights) -> float:
    """The linearized replicate variance of one curve.

    Parameters
    ----------
    curve : ndarray
        ``(n,)`` an influence curve.
    rw : ReplicateWeights
        The design.

    Returns
    -------
    float
        :func:`replicate_covariance`'s one entry.

    Examples
    --------
    On JK1 deletions of whole PSUs the replicate variance of a mean-zero curve is its
    cluster-robust variance:

    >>> import numpy as np
    >>> from cleverly.data.replicates import ReplicateDesign, resolve_replicates
    >>> from cleverly.inference import influence_variance
    >>> from cleverly.inference.replicate import replicate_variance
    >>> groups = np.repeat(np.arange(5), 2)
    >>> columns = np.column_stack([(groups != g) * 1.25 for g in range(5)])
    >>> rw = resolve_replicates(
    ...     columns, np.ones(10), ReplicateDesign(columns=tuple("abcde"), type="JK1"), None
    ... )
    >>> curve = np.array([1.0, 2.0, -1.0, 0.5, -2.0, 1.5, 0.0, -0.5, -1.0, -0.5])
    >>> bool(np.isclose(replicate_variance(curve, rw), influence_variance(curve, groups)))
    True
    """
    return float(replicate_covariance(curve, rw)[0, 0])


def replicate_band_units(curves: FloatArray, rw: ReplicateWeights) -> FloatArray:
    r"""The ``(R, k)`` rows :math:`B_r=\sqrt{\text{scale}\cdot\text{rscale}_r}(t_r-c)`.

    :math:`B^\top B=\hat\Sigma_{\text{rep}}`, so :math:`B^\top\xi` with
    :math:`\xi\sim N(0,I_R)` is Gaussian with the replicate covariance, which a simultaneous
    band draws.

    Parameters
    ----------
    curves : ndarray
        ``(n, k)`` influence curves.
    rw : ReplicateWeights
        The design.

    Returns
    -------
    ndarray
        ``(R, k)``.
    """
    totals, full = replicate_statistics(curves, rw)
    factor = np.sqrt(rw.scale * rw.rscales)[:, None]
    return np.asarray(factor * _centre(totals, full, rw), dtype=float)


def estimate_df(rw: ReplicateWeights, curve: FloatArray | None = None) -> float:
    r"""The design df of an estimate: the one df its interval, support tier and floor read.

    :func:`~cleverly.data.replicates.replicate_df` over the groups that hold the curve's
    non-zero rows, and for the bootstrap :math:`(1/\text{df}+1/(R-1))^{-1}`, unrounded.

    Parameters
    ----------
    rw : ReplicateWeights
        The design.
    curve : ndarray or None, default=None
        The estimate's influence curve, or ``None`` for every row.

    Returns
    -------
    float
        The df; an integer value for every type but the bootstrap.
    """
    from .cluster import carrying_rows

    rows = None if curve is None else carrying_rows(curve)
    df = replicate_df(rw, rows)
    if rw.type == "bootstrap" and df > 0:
        return float(1.0 / (1.0 / df + 1.0 / (rw.n_replicates - 1)))
    return float(df)


#: The slack of the stopping-rule check: :math:`|t_0|\le1.01\,\tau`, which leaves room for
#: rounding in the per-column thresholds and in the first-order map of a ratio.
STOPPING_SLACK: Final[float] = 1.01

#: Relative residual below which an estimate's curve counts as an exact linear combination of
#: the score-column curves, so its gradient over the columns is read off a least-squares fit.
_LINEAR_RESIDUAL: Final[float] = 1e-8


def centring_bound(gradient: Mapping[int, float], thresholds: FloatArray) -> float:
    r"""The bound :math:`\tau=\sum_j|\lambda_j|\tau_j` the stopping rule puts on an estimate's
    :math:`t_0`.

    A fit that met its rule has :math:`|\bar\epsilon_j|\le\tau_j` on every score column
    :math:`j`, and an estimate with gradient :math:`\lambda` in the column means has
    :math:`t_0=\sum_j\lambda_j\bar\epsilon_j` to first order, so :math:`|t_0|\le\tau`.

    Parameters
    ----------
    gradient : Mapping of int to float
        :math:`\lambda_j` by score column.
    thresholds : ndarray
        :math:`\tau_j` by score column, in the outcome's units.

    Returns
    -------
    float
        :math:`\tau`.
    """
    return float(sum(abs(g) * float(thresholds[j]) for j, g in gradient.items()))


def uncentred_estimates(
    curves: Mapping[str, FloatArray],
    gradients: Mapping[str, Mapping[int, float]],
    thresholds: FloatArray,
) -> tuple[str, ...]:
    r"""The estimates whose :math:`|t_0|` exceeds the stopping rule's bound.

    An estimate with a gradient in ``gradients`` is checked on it. Any other estimate whose
    curve is an exact linear combination of the curves in ``gradients`` (a ratio's log curve,
    a derived contrast) takes the gradient that combination implies, and one that is not is
    left unchecked.

    Parameters
    ----------
    curves : Mapping of str to ndarray
        Each estimate's influence curve, as the replicate operator reads it.
    gradients : Mapping of str to Mapping of int to float
        The estimates whose gradient over the score columns is known.
    thresholds : ndarray
        :math:`\tau_j` by score column, in the outcome's units.

    Returns
    -------
    tuple of str
        The names with :math:`|t_0|>1.01\,\tau`, in the order of ``curves``.
    """
    curves = {
        name: np.asarray(raw, dtype=float)
        for name, raw in curves.items()
        if np.all(np.isfinite(np.asarray(raw, dtype=float)))
    }
    known = [name for name in curves if name in gradients]
    columns = len(thresholds)
    basis = (
        np.column_stack([np.asarray(curves[name], dtype=float) for name in known])
        if known
        else None
    )
    lifted = np.array(
        [[gradients[name].get(j, 0.0) for j in range(columns)] for name in known], dtype=float
    )
    out = []
    for name, raw in curves.items():
        curve = np.asarray(raw, dtype=float)
        if name in gradients:
            gradient: Mapping[int, float] = gradients[name]
        elif basis is not None:
            beta, *_ = np.linalg.lstsq(basis, curve, rcond=None)
            residual = np.linalg.norm(curve - basis @ beta)
            if not residual <= _LINEAR_RESIDUAL * max(np.linalg.norm(curve), 1e-300):
                continue
            gradient = dict(enumerate(beta @ lifted))
        else:
            continue
        if abs(float(np.mean(curve))) > STOPPING_SLACK * centring_bound(gradient, thresholds):
            out.append(name)
    return tuple(out)


def replicate_centring_warning(result: Any) -> str | None:
    r"""The fit warning of a replicate fit whose stamped curve is not the estimate's, or ``None``.

    The replicate operator does not re-centre a curve: its :math:`t_0` is the score the
    targeting left, which the stopping rule bounds. This reads that bound from the fit's own
    per-column thresholds: the declared rule's ``thresholds``, or under
    ``stopping="relative"`` the tolerance times each column's score scale. Only a single draw
    of an in-sample or pooled targeting that converged is checked: a fit stopped at
    ``max_iter`` already warns, a fold-targeted fit under a declared rule keeps its thresholds
    per fold, and a doubly-robust curve carries terms the outcome columns do not.

    Parameters
    ----------
    result : TMLEResult
        A fit with ``replicates=``.

    Returns
    -------
    str or None
        The message naming each estimate over its bound.
    """
    from ..validation.score import _column_weights

    if result.data.replicates is None or len(result._repeats) != 1:
        return None
    repeat = result._repeats[0]
    if not hasattr(repeat, "nuisance"):
        # A longitudinal fit's curves are sums of node scores, checked on their own terms.
        from ..longitudinal.estimator import _longitudinal_centring_warning

        return _longitudinal_centring_warning(result)
    span = float(repeat.nuisance.scaler.range)
    tol = float(result.estimator.tol)
    by_group: dict[str, dict[str, Mapping[int, float]]] = {}
    for name in result.estimates:
        mapped = _column_weights(result, name)
        if mapped is not None:
            by_group.setdefault(mapped[0], {})[name] = mapped[1]
    flagged: list[str] = []
    for group, gradients in by_group.items():
        fluctuation = repeat.fluctuations.get(group)
        if (
            fluctuation is None
            or not fluctuation.converged
            or (
                fluctuation.reduction is not None and fluctuation.reduction.point_correction is None
            )
        ):
            continue
        if fluctuation.stopping == "relative":
            if fluctuation.score_scale is None:
                continue
            thresholds = tol * span * np.asarray(fluctuation.score_scale, dtype=float)
        elif fluctuation.thresholds is not None:
            thresholds = np.asarray(fluctuation.thresholds, dtype=float)
        else:
            continue
        # The group's own estimates, and every other estimate its curves span.
        # What the leverage correction adds to a curve's mean is no score that the fit left.
        curves = {
            name: np.asarray(estimate.influence_curve) - estimate.score_offset
            for name, estimate in result.estimates.items()
            if name in gradients or _column_weights(result, name) is None
        }
        flagged.extend(
            name
            for name in uncentred_estimates(curves, gradients, thresholds)
            if name not in flagged
        )
    return centring_message(flagged)


def centring_message(flagged: Sequence[str]) -> str | None:
    """The fit warning naming each estimate whose curve mean exceeds its bound, or ``None``.

    Parameters
    ----------
    flagged : Sequence of str
        The estimates over their bound.

    Returns
    -------
    str or None
        The message, or ``None`` when nothing is flagged.
    """
    if not flagged:
        return None
    names = ", ".join(repr(name) for name in flagged)
    return (
        f"the influence curve of {names} does not average to the score the targeting left: its "
        f"mean exceeds {STOPPING_SLACK:g} times the bound the stopping rule puts on it. The "
        "replicate variance reads the curve uncentred, so it reads a curve that is not the "
        "estimate's. This is a defect in how the curve was stamped; please report it."
    )


def _reference(df: float) -> float | int:
    """The t reference stored for a df: an ``int`` when it is whole."""
    return int(df) if float(df).is_integer() else float(df)


@dataclass(frozen=True, eq=False)
class RefitCovariance:
    r"""The refitted replicate covariance of one fit's reported estimates.

    Parameters
    ----------
    names : tuple of str
        The reported estimates, in row order.
    matrix : ndarray
        ``(k, k)`` the replicate quadratic form of the refitted values, each on its inference
        scale; ``nan`` where a refit failed.
    values : ndarray
        ``(R, k)`` the refitted values.
    full : ndarray
        ``(k,)`` the full-sample values, the centre under ``mse=True``.
    failures : tuple of tuple
        ``(replicate, what)`` for each refit that raised.
    """

    names: tuple[str, ...]
    matrix: FloatArray
    values: FloatArray
    full: FloatArray
    failures: tuple[tuple[int, str], ...] = ()

    def quadratic(self, gradient: FloatArray) -> float:
        r""":math:`\lambda^\top\hat\Sigma\lambda`, ``nan`` when an entry it reads is not finite.

        Parameters
        ----------
        gradient : ndarray
            ``(k,)`` in the order of :attr:`names`.

        Returns
        -------
        float
            The refitted replicate variance of the functional.
        """
        weights = np.asarray(gradient, dtype=float).reshape(-1)
        used = weights != 0.0
        block = self.matrix[np.ix_(used, used)]
        if not np.all(np.isfinite(block)):
            return float("nan")
        return float(weights[used] @ block @ weights[used])

    def same_as(self, other: RefitCovariance) -> bool:
        """Whether ``other`` is this fit's covariance.

        Parameters
        ----------
        other : RefitCovariance
            Another estimate's covariance.

        Returns
        -------
        bool
            ``True`` when the names and the matrix agree.
        """
        return other is self or (
            other.names == self.names
            and bool(np.array_equal(other.matrix, self.matrix, equal_nan=True))
        )


@dataclass(frozen=True)
class ReplicateVariance:
    r"""The replicate variance of one estimate, and the facts behind it.

    Parameters
    ----------
    design : ReplicateWeights
        The fit's design, shared by every estimate.
    route : {"linearized", "refit"}
        Which replicate variance.
    influence_variance : float
        The cluster-robust variance of the curve over the PSU groups, kept as a diagnostic.
    df : float
        The estimate's design df (:func:`estimate_df`).
    covariance : RefitCovariance or None, default=None
        The fit's refitted covariance, under ``"refit"``.
    gradient : ndarray or None, default=None
        ``(k,)`` the estimate's gradient over :attr:`covariance`'s estimates, under ``"refit"``.
    failed_replicates : tuple of int, default=()
        The replicate columns whose refit raised or withheld an estimate the gradient reads.

    Attributes
    ----------
    refit_variance : float
    failures : tuple of tuple
    """

    design: ReplicateWeights
    route: ReplicateRoute
    influence_variance: float
    df: float
    covariance: RefitCovariance | None = None
    gradient: FloatArray | None = None
    failed_replicates: tuple[int, ...] = field(default=())

    @property
    def refit_variance(self) -> float:
        r""":math:`\lambda^\top\hat\Sigma\lambda` under refit, ``nan`` when a refit failed."""
        if self.covariance is None or self.gradient is None or self.failed_replicates:
            return float("nan")
        return self.covariance.quadratic(self.gradient)

    @property
    def failures(self) -> tuple[tuple[int, str], ...]:
        """``(replicate, what)`` for each failed refit this estimate reads."""
        recorded = {} if self.covariance is None else dict(self.covariance.failures)
        return tuple(
            (code, recorded.get(code, "withheld its interval"))
            for code in sorted(set(self.failed_replicates))
        )


def _plugin_variance(estimate: Any) -> float:
    """The curve's own variance, before any supplement, as the diagnostic record keeps it.

    An estimate under the arm leverage correction carries the multiplier in its variance; the
    curve's own is that variance over the multiplier.
    """
    if estimate.node is not None:
        return float(estimate.node.influence_variance)
    variance = float(estimate.variance)
    leverage = getattr(estimate, "leverage", None)
    if leverage is not None and leverage.scales_variance:
        variance /= float(leverage.multiplier)
    return variance


def _own_status(status: str) -> str:
    """A status with the cluster-count statuses mapped to the curve's."""
    return "influence_curve" if status in CLUSTER_STATUSES else status


def concentrated_psus(
    curve: FloatArray,
    rw: ReplicateWeights,
    weights: FloatArray | None = None,
    floor: int = DEFAULT_POINT_INTERVAL_CLUSTERS,
) -> bool:
    """Whether the PSUs that carry a curve hold concentrated weight mass.

    True when the PSU groups holding the curve's non-zero rows differ in weight mass and their
    effective number (:func:`~cleverly.inference.cluster.effective_clusters`), rounded as
    ``floor(K + 0.5)``, is below ``floor``. Equal-mass designs never are, whatever their PSU
    count.

    Parameters
    ----------
    curve : ndarray
        ``(n,)`` the estimate's influence curve.
    rw : ReplicateWeights
        The design, whose PSU groups are read.
    weights : ndarray or None, default=None
        ``(n,)`` the full-sample weights, or ``None`` for one per row.
    floor : int, default=DEFAULT_POINT_INTERVAL_CLUSTERS
        The default interval floor of the fit's kind.

    Returns
    -------
    bool
        Whether the estimate takes ``"concentrated_psu_plugin"``.
    """
    from .cluster import carrying_rows, effective_clusters, unequal_positive_cluster_mass

    values = np.asarray(curve, dtype=float).reshape(-1)
    groups = np.asarray(rw.groups).reshape(-1)
    w = np.ones(values.size) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    rows = carrying_rows(values) & (w > 0.0)
    if not rows.any():
        return False
    if unequal_positive_cluster_mass(groups[rows], w[rows], w[rows]) is None:
        return False
    return effective_clusters(groups, weights=w, rows=rows).rounded < floor


def linearized_variance(estimate: Any, rw: ReplicateWeights) -> float:
    """The linearized variance of an estimate, on the corrected curve of a projection coefficient.

    A refit fit's coefficients keep the first-order curve, and their record holds the covariance of
    the corrected ones.

    Parameters
    ----------
    estimate : ParameterEstimate
        An estimate of a fit with replicate weights.
    rw : ReplicateWeights
        The design.

    Returns
    -------
    float
        The variance, without the boundary-node supplement.
    """
    records = [(part.coefficients, part.design.linearized) for part in estimate.deciding]
    if len(records) == 1 and records[0][1] is not None:
        combination, covariance = records[0]
        return float(combination @ covariance @ combination)
    return replicate_variance(estimate.influence_curve, rw)


def with_linearized(
    estimate: Any,
    rw: ReplicateWeights,
    *,
    support_of: Callable[[str, str, Any], Any] | None = None,
    weights: FloatArray | None = None,
    psu_floor: int = DEFAULT_POINT_INTERVAL_CLUSTERS,
) -> Any:
    """``estimate`` with its linearized replicate variance and design-df reference.

    Parameters
    ----------
    estimate : ParameterEstimate
        A centred estimate of a replicate fit.
    rw : ReplicateWeights
        The design.
    support_of : callable or None, default=None
        The support of a named estimate at a status and a reference, or ``None`` to keep the
        estimate's.
    weights : ndarray or None, default=None
        ``(n,)`` the full-sample weights, which the PSU masses read; ``None`` for one per row.
    psu_floor : int, default=DEFAULT_POINT_INTERVAL_CLUSTERS
        The default interval floor of the fit's kind, against which
        :func:`concentrated_psus` reads the effective PSU count.

    Returns
    -------
    ParameterEstimate
        The estimate with :attr:`~cleverly.inference.ParameterEstimate.replicate` set, its
        variance the replicate variance (plus the boundary-node supplement), the cluster-count
        statuses mapped to the curve's, and ``reference_df`` its design df. A df below 1 takes
        ``"no_cluster_variance_plugin"``, which :func:`replicate_estimates` gives the whole fit.
        An estimate whose PSUs hold concentrated mass (:func:`concentrated_psus`) takes
        ``"concentrated_psu_plugin"``, which labels the interval and keeps it. An estimate
        that already carries an arm leverage record (X151-F5,
        :func:`~cleverly.inference.influence.apply_leverage`) takes it again on the linearized
        variance: its degrees-of-freedom cap, without the multiplier.
    """
    from .influence import apply_leverage, replicate_reference

    curve = np.asarray(estimate.influence_curve, dtype=float)
    if estimate.deciding and estimate.inference == FEW_DECIDING_UNITS_STATUS:
        # Read again below, against the status the estimate had before it.
        estimate = replace(estimate, inference=estimate.design_status or "influence_curve")
    # A curve with no non-zero row (a contrast of two arms that coincide by construction,
    # such as a separable arm and its parent before the first event) has variance zero under
    # every design. It reads no group, so its df is the design's, not a fit status.
    # So is a projection coefficient's: the units that decide it are counted through the form.
    of_curve = estimate_df(rw, curve if np.any(curve != 0.0) else None)
    df = estimate_df(rw) if estimate.deciding else of_curve

    def on_design(status: str) -> str:
        status = _own_status(status)
        if supplies_inference(status) and df < 1.0:
            return _NO_DF_STATUS
        if supplies_inference(status) and concentrated_psus(curve, rw, weights, psu_floor):
            return precedent_status((status, CONCENTRATED_PSU_STATUS))
        return status

    status = on_design(str(estimate.inference))
    variance = linearized_variance(estimate, rw)
    if estimate.node is not None:
        variance += estimate.node.node_variance
    record = ReplicateVariance(
        design=rw,
        route="linearized",
        influence_variance=_plugin_variance(estimate),
        df=df,
    )
    reference = _reference(df) if supplies_inference(status) else None
    # The support reads the count of the sampling units in the curve.  The degrees of freedom of the
    # units that decide a coefficient differ from one split to the next, and the splits of a
    # repeated fit must share one support record.
    support = estimate.support._ordinary
    if support_of is not None:
        read = None if reference is None else _reference(of_curve)
        support = support_of(estimate.name, status, read)
    decided: dict[str, Any] = {}
    if estimate.deciding:
        decided = {"design_df": reference, "deciding_df": None}
        if status != UNSEEN_HISTORY_STATUS:
            decided["design_status"] = None
        if reference is not None:
            withheld, reference = replicate_reference(estimate.deciding, df)
            if withheld is not None:
                decided["design_status"], status = status, withheld
                if support_of is not None:
                    support = support_of(estimate.name, status, None)
    if status == UNSEEN_HISTORY_STATUS:
        # A function of the estimate, and its refits, read the status it had before the rule.
        decided["design_status"] = on_design(estimate.design_status or "influence_curve")
    linearized = replace(
        estimate,
        replicate=record,
        variance=float(variance),
        inference=status,
        reference_df=reference,
        # The cluster-count floor fields speak of the PSU groups as clusters, which the
        # replicate interval never reads, so no derived estimate inherits them (X2).
        floor_family=None,
        effective_clusters=None,
        estimand_floor=None,
        floor_reason=None,
        sampled_clusters=None,
        support=support,
        leverage=None,
        **decided,
    )
    if status == CONCENTRATED_PSU_STATUS:
        from .._cautions import Caution
        from ._readings import annotate
        from .cluster import carrying_rows, effective_clusters

        active = carrying_rows(curve)
        if weights is not None:
            active = active & (np.asarray(weights).reshape(-1) > 0)
        count = effective_clusters(rw.groups, weights=weights, rows=active).effective
        linearized = annotate(
            linearized, [Caution("thin_data", "few_clusters", count, psu_floor, "effective PSUs")]
        )
    if estimate.leverage is None:
        return linearized
    return apply_leverage(linearized, estimate.leverage)


def replicate_estimates(
    estimates: Mapping[str, Any],
    rw: ReplicateWeights,
    *,
    support_of: Callable[[str, str, Any], Any] | None = None,
    weights: FloatArray | None = None,
    psu_floor: int = DEFAULT_POINT_INTERVAL_CLUSTERS,
) -> dict[str, Any]:
    """Every centred estimate of a fit with its linearized replicate variance.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The fit's estimates.
    rw : ReplicateWeights
        The design.
    support_of : callable or None, default=None
        The support of a named estimate at a status and a reference.
    weights : ndarray or None, default=None
        ``(n,)`` the full-sample weights, as in :func:`with_linearized`.
    psu_floor : int, default=DEFAULT_POINT_INTERVAL_CLUSTERS
        The default interval floor of the fit's kind, as in :func:`with_linearized`.

    Returns
    -------
    dict of str to ParameterEstimate
        Each estimate through :func:`with_linearized`. Parameter statuses are kept.

    Raises
    ------
    CapabilityError
        For an estimate under the ``"second_moment"``, ``"policy_weighted"`` or
        ``"fold_evaluated"`` rule, which has no replicate form.
    """
    from ..exceptions import CapabilityError

    out: dict[str, Any] = {}
    for name, estimate in estimates.items():
        if estimate.covariance_rule == "second_moment":
            raise CapabilityError.from_refusal(SECOND_MOMENT_REFUSAL)
        if estimate.covariance_rule == "policy_weighted":
            raise CapabilityError.from_refusal(POLICY_WEIGHTED_REFUSAL)
        if estimate.covariance_rule == "fold_evaluated":
            raise CapabilityError.from_refusal(FOLD_EVALUATION_REFUSAL)
        out[name] = with_linearized(
            estimate, rw, support_of=support_of, weights=weights, psu_floor=psu_floor
        )
    if any(item.inference == _NO_DF_STATUS for item in out.values()):
        # A design df below 1 is a fit status, as the cluster count it replaces is: a report
        # holds one fit status, so every estimate that showed an interval withholds it.
        out = {
            name: (
                replace(
                    item,
                    inference=_NO_DF_STATUS,
                    reference_df=None,
                    support=(
                        item.support._ordinary
                        if support_of is None
                        else support_of(name, _NO_DF_STATUS, None)
                    ),
                )
                if item.inference not in PARAMETER_STATUSES and supplies_inference(item.inference)
                else item
            )
            for name, item in out.items()
        }
    from ._readings import refresh_inputs

    return refresh_inputs(out)


def refit_estimates(
    estimates: Mapping[str, Any],
    refits: Sequence[tuple[int, Mapping[str, Any] | None, str]],
    rw: ReplicateWeights,
    *,
    support_of: Callable[[str, str, Any], Any] | None = None,
    floor: float | None = REPLICATE_DF_FLOOR,
    weights: FloatArray | None = None,
    psu_floor: int = DEFAULT_POINT_INTERVAL_CLUSTERS,
) -> dict[str, Any]:
    """Each reported estimate with its refitted replicate variance, or withheld.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The full-sample estimates.
    refits : sequence of tuple
        One ``(replicate, estimates, what)`` per replicate column: the refit's estimates, or
        ``None`` with ``what`` naming the error when the refit raised.
    rw : ReplicateWeights
        The design.
    support_of : callable or None, default=None
        The support of a named estimate at a status and a reference.
    floor : float or None, default=REPLICATE_DF_FLOOR
        The df below which an estimate takes ``"replicate_refit_floor_plugin"``, the
        backstop of the in-sample TMLE floor. ``None`` applies no floor.
    weights : ndarray or None, default=None
        ``(n,)`` the full-sample weights, as in :func:`with_linearized`.
    psu_floor : int, default=DEFAULT_POINT_INTERVAL_CLUSTERS
        The default interval floor of the fit's kind, as in :func:`with_linearized`.

    Returns
    -------
    dict of str to ParameterEstimate
        Every estimate carries :class:`ReplicateVariance`. One that supplies inference and
        reads only finite refits stores its refitted variance and takes its design df. One
        whose refit failed takes ``"replicate_refit_plugin"``, and one below ``floor`` takes
        ``"replicate_refit_floor_plugin"``; both keep the curve's replicate variance as the
        plug-in diagnostic. A coefficient that too few units decide stays withheld and carries
        the record, which its contrasts read
        (:func:`~cleverly.inference.cluster_jackknife.reads_refits`).
    """
    linear = {
        name: with_linearized(item, rw, weights=weights, psu_floor=psu_floor)
        for name, item in estimates.items()
    }
    names = tuple(name for name, item in linear.items() if reads_refits(item))
    values = np.full((len(refits), len(names)), np.nan)
    full = np.array([float(linear[name].inference_value) for name in names])
    failed: dict[str, list[int]] = {name: [] for name in names}
    raised: list[tuple[int, str]] = []
    for row, (code, refit, what) in enumerate(refits):
        if refit is None:
            raised.append((int(code), what))
            for name in names:
                failed[name].append(int(code))
            continue
        for column, name in enumerate(names):
            item = refit.get(name)
            value = None if item is None else float(item.inference_value)
            if item is None or refit_withheld(item) or value is None or not np.isfinite(value):
                failed[name].append(int(code))
                continue
            values[row, column] = value
    matrix = np.full((len(names), len(names)), np.nan)
    complete = [column for column, name in enumerate(names) if not failed[name]]
    if complete and len(refits) == rw.n_replicates:
        block = values[:, complete]
        matrix[np.ix_(complete, complete)] = _quadratic(_centre(block, full[complete], rw), rw)
    shared = RefitCovariance(
        names=names, matrix=matrix, values=values, full=full, failures=tuple(raised)
    )
    out: dict[str, Any] = {}
    for name, item in linear.items():
        if name not in names:
            out[name] = replace(item, replicate=replace(item.replicate, route="refit"))
            continue
        gradient = np.zeros(len(names))
        gradient[names.index(name)] = 1.0
        record = replace(
            item.replicate,
            route="refit",
            covariance=shared,
            gradient=gradient,
            failed_replicates=tuple(failed[name]),
        )
        if item.supplies_inference:
            out[name] = with_refit(item, record, support_of=support_of, floor=floor)
            continue
        before = replace(item, inference=item.design_status or "influence_curve")
        out[name] = keep_withheld(item, with_refit(before, record, floor=floor), replicate=record)
    from ._readings import refresh_inputs

    return refresh_inputs(out)


def with_refit(
    estimate: Any,
    record: ReplicateVariance,
    *,
    support_of: Callable[[str, str, Any], Any] | None = None,
    floor: float | None = REPLICATE_DF_FLOOR,
) -> Any:
    """``estimate`` carrying a refit record: its variance, or a withheld refit status.

    Parameters
    ----------
    estimate : ParameterEstimate
        An estimate that supplies inference, its variance the linearized one.
    record : ReplicateVariance
        Its refit record.
    support_of : callable or None, default=None
        The support of a named estimate at a status and a reference.
    floor : float or None, default=REPLICATE_DF_FLOOR
        The backstop floor, or ``None``.

    Returns
    -------
    ParameterEstimate
        The estimate with the refitted variance (plus the boundary-node supplement), or with
        ``"replicate_refit_plugin"`` when a refit failed, or ``"replicate_refit_floor_plugin"``
        when its df is below ``floor``.
    """
    status: str | None = None
    if record.failed_replicates:
        status = REPLICATE_REFIT_STATUS
    elif floor is not None and record.df < floor:
        status = REPLICATE_REFIT_FLOOR_STATUS
    if status is not None:
        return replace(
            estimate,
            replicate=record,
            inference=status,
            reference_df=None,
            support=estimate.support._ordinary
            if support_of is None
            else support_of(estimate.name, status, None),
        )
    variance = record.refit_variance
    if estimate.node is not None:
        variance += estimate.node.node_variance
    return replace(
        estimate,
        replicate=record,
        variance=float(variance),
        support=(
            estimate.support._ordinary
            if support_of is None
            else support_of(estimate.name, str(estimate.inference), estimate.reference_df)
        ),
    )


def refit_fit(result: Any) -> bool:
    """Whether ``result`` reports the refitted replicate variance.

    Parameters
    ----------
    result : object
        A fitted result.

    Returns
    -------
    bool
        ``True`` when an estimate carries a refit record.
    """
    estimates = getattr(result, "estimates", None) or {}
    return any(
        getattr(item, "replicate", None) is not None and item.replicate.route == "refit"
        for item in estimates.values()
    )


_TYPE_LABELS: Final[Mapping[str, str]] = {
    "BRR": "BRR",
    "Fay": "Fay's BRR",
    "JK1": "the delete-one-PSU jackknife (JK1)",
    "JKn": "the stratified delete-one-PSU jackknife (JKn)",
    "bootstrap": "the Rao-Wu bootstrap",
    "other": "a declared replicate design",
}


def _design_facts(records: Sequence[ReplicateVariance]) -> tuple[str, str]:
    """The design's label and its design df (or df range) as the summary prints them."""
    rw = records[0].design
    dfs = sorted({record.df for record in records})
    df_text = f"{dfs[0]:g}" if len(dfs) == 1 else f"{dfs[0]:g} to {dfs[-1]:g}"
    kind = _TYPE_LABELS[rw.type] + (f" (rho={rw.rho:g})" if rw.rho is not None else "")
    return kind, df_text


def _few_units(estimates: Mapping[str, Any]) -> bool:
    """Whether an estimate reads fewer degrees of freedom than its design has."""
    return any(
        item.replicate is not None
        and item.deciding
        and item.reference_df is not None
        and item.reference_df < item.replicate.df
        for item in estimates.values()
    )


def replicate_reference_note(estimates: Mapping[str, Any]) -> str | None:
    """The t-reference note of a replicate fit's estimate table, or ``None``.

    A replicate fit's reference is the design df, whatever the cluster count, so the note
    names the design and its df rather than the few-cluster rule.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The estimates the table shows.

    Returns
    -------
    str or None
        The note, or ``None`` when no estimate carries a replicate record.
    """
    records = [item.replicate for item in estimates.values() if item.replicate is not None]
    if not records:
        return None
    kind, df_text = _design_facts(records)
    few = (
        "A coefficient that few sampling units decide has the smaller degrees of freedom of "
        "those units. "
        if _few_units(estimates)
        else ""
    )
    return (
        f"Each row's variance reads the replicate weights of {kind}, and its interval and "
        "p-value come from a t distribution with the design degrees of freedom in the df "
        f"column ({df_text}), which widens them; the cluster count does not set this "
        f"reference. {few}The full summary gives the rule and its sources."
    )


def replicate_summary_line(estimates: Mapping[str, Any]) -> str | None:
    """The Method details line of a replicate fit, or ``None``.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The fit's estimates.

    Returns
    -------
    str or None
        The line, naming the type, the replicate count, the centring, the design df and the
        route, and any replicate whose refit failed.
    """
    records = [item.replicate for item in estimates.values() if item.replicate is not None]
    if not records:
        return None
    rw = records[0].design
    kind, df_text = _design_facts(records)
    centre = "full-sample centring" if rw.mse else "centring at the replicates' mean"
    if records[0].route == "refit":
        how = (
            f"each standard error is read from {rw.n_replicates} refits, one per replicate "
            "weight column, each refitting every model"
        )
    else:
        how = (
            "each standard error replicates the estimate's influence curve under every "
            "replicate weight column"
        )
    line = (
        f"Variance: replicate weights, {kind} with {rw.n_replicates} replicates ({centre}), "
        f"design df {df_text}; {how}; intervals use t at the design df."
    )
    if _few_units(estimates):
        line += " A coefficient that few sampling units decide reads the smaller df of those units."
    failed = sorted({code for record in records for code in record.failed_replicates})
    if failed:
        line += (
            f" The refits under replicate column(s) "
            f"{', '.join(rw.columns[code] for code in failed)} failed, so the estimates that "
            "read them show no interval."
        )
    return line


@dataclass(frozen=True)
class VarianceOperator:
    """The variance a reader of a fitted curve applies: the replicate or the cluster form.

    Parameters
    ----------
    cluster : ndarray of int or None
        The fit's clusters.
    weights : ndarray of float or None
        The fit's weights: the default centring mass, and the cluster reference's.
    replicates : ReplicateWeights or None
        The fit's replicate design, which takes precedence.
    """

    cluster: Any
    weights: Any
    replicates: ReplicateWeights | None

    def variance(self, curve: FloatArray, centring: FloatArray | None = None) -> float:
        """The variance of one curve.

        Parameters
        ----------
        curve : ndarray
            ``(n,)`` an influence curve.
        centring : ndarray or None, default=None
            ``(n,)`` the centring mass the curve's estimate reads
            (:func:`~cleverly.inference.influence_variance`), or ``None`` for the weights. A
            conditional or stratum estimate has its own.

        Returns
        -------
        float
            The replicate variance, or the cluster-robust one.
        """
        if self.replicates is not None:
            return replicate_variance(curve, self.replicates)
        from .cluster import influence_variance

        mass = self.weights if centring is None else centring
        return float(
            influence_variance(
                curve,
                self.cluster,
                centring=mass,
                positive_count=None
                if self.weights is None
                else int(np.count_nonzero(self.weights)),
            )
        )

    def covariance(self, curves: FloatArray, centring: FloatArray | None = None) -> FloatArray:
        """The covariance of several curves.

        Parameters
        ----------
        curves : ndarray
            ``(n, k)``.
        centring : ndarray or None, default=None
            ``(n,)`` or ``(n, k)`` centring masses, as in :meth:`variance`.

        Returns
        -------
        ndarray
            ``(k, k)``.
        """
        if self.replicates is not None:
            return replicate_covariance(curves, self.replicates)
        from .cluster import influence_covariance

        return np.asarray(
            influence_covariance(
                curves,
                cluster=self.cluster,
                centring=self.weights if centring is None else centring,
                positive_count=None
                if self.weights is None
                else int(np.count_nonzero(self.weights)),
            ),
            dtype=float,
        )

    def reference_df(self, rows: BoolArray | None = None) -> float | int | None:
        """The t reference of an estimate that reads ``rows``.

        Parameters
        ----------
        rows : ndarray of bool or None, default=None
            The rows the estimate reads, or ``None`` for every row.

        Returns
        -------
        float, int or None
            The design df under replicates, the cluster reference otherwise.
        """
        if self.replicates is not None:
            curve = None if rows is None else np.asarray(rows, dtype=float)
            return _reference(estimate_df(self.replicates, curve))
        if self.cluster is None:
            return None
        from .cluster import cluster_reference_df, effective_clusters

        return cluster_reference_df(
            effective_clusters(self.cluster, weights=self.weights, rows=rows)
        )


def variance_operator(data: Any) -> VarianceOperator:
    """The variance operator of ``data``: its replicate design, or its clusters.

    Parameters
    ----------
    data : CausalData
        The fitted data.

    Returns
    -------
    VarianceOperator
        Dispatches to the linearized replicate variance when ``data.replicates`` is set.
    """
    return VarianceOperator(
        cluster=getattr(data, "cluster", None),
        weights=getattr(data, "weights", None) if getattr(data, "is_weighted", False) else None,
        replicates=cast("ReplicateWeights | None", getattr(data, "replicates", None)),
    )
