r"""Influence-curve variance, with optional clustering.

For an asymptotically linear estimator, :math:`\hat\psi - \psi_0 \approx
\frac{1}{n}\sum_i \mathrm{IC}_i`, so the variance estimate is
:math:`\widehat{\mathrm{Var}}(\hat\psi) = \widehat{\mathrm{Var}}(\mathrm{IC}) / n`.

When observations are grouped -- repeated measures, households, clinics -- the
:math:`\mathrm{IC}_i` are not independent and that formula understates the
variance.  Summing the influence curve within each cluster restores
independence across the resulting :math:`n_c` terms:

.. math::

    \hat\psi - \psi_0 \approx \frac{1}{n}\sum_{c=1}^{n_c} S_c,
    \qquad S_c = \sum_{i \in c} \mathrm{IC}_i,
    \qquad
    \widehat{\mathrm{Var}}(\hat\psi) = \frac{n_c\,\widehat{\mathrm{Var}}(S_c)}{n^2}.

With singleton clusters :math:`S_c = \mathrm{IC}_c` and :math:`n_c = n`, so the
expression collapses to the independent case -- a property the tests assert
directly.

:func:`cross_validated_variance` is the CV-TMLE counterpart: the same quantity
averaged over validation folds rather than pooled, which is the variance estimator
Zheng & van der Laan pair with the cross-validated targeting step.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

from .._inference_status import (
    DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS,
    DEFAULT_POINT_INTERVAL_CLUSTERS,
    FEW_CLUSTER_ESTIMAND_STATUS,
    FEW_CLUSTER_THRESHOLD,
    MINIMUM_T_REFERENCE_CLUSTERS,
    InferenceStatus,
)
from .._typing import BoolArray, FloatArray, IntArray

__all__ = [
    "WEIGHT_MASS_RTOL",
    "FoldPartition",
    "cluster_inference_status",
    "cluster_reference_df",
    "cluster_sizes",
    "cluster_sums",
    "cluster_weight_mass",
    "cross_validated_variance",
    "fewest_clusters",
    "fold_evaluated_covariance",
    "fold_evaluated_reference_df",
    "fold_evaluated_variance",
    "follow_share",
    "influence_variance",
    "positive_mass_clause",
    "smallest_training_clusters",
    "stacked_second_moment_covariance",
    "stacked_second_moment_variance",
    "unequal_cluster_sizes",
    "unequal_positive_cluster_mass",
    "unmeasured_estimand_status",
]


def _contiguous_codes(codes: IntArray) -> int | None:
    """``C`` if ``codes`` is already ``0..C-1`` with every code used, else ``None``.

    Worth checking because it usually is.  :func:`cleverly.data.validate.encode_clusters`
    densifies the identifiers **once**, when the container is built, and
    :meth:`CausalData.subset` re-derives them; so every call from inside the package hands
    this function contiguous codes, and the ``np.unique`` that used to run here was
    re-deriving an encoding it had already been given.  That sort is the majority of the
    cost at a small estimand count: at ``n = 1e6``, ``m = 5`` it is 44 ms of a 78 ms call.

    The check is three linear passes against that sort's ``O(n log n)`` -- measured at
    about a twentieth of what it saves -- and it is exact rather than optimistic. Codes
    that skip a value are *not* contiguous in the sense that matters: ``np.unique`` would
    return one row per *observed* label, where ``np.bincount`` returns one per slot, and
    the empty row would go on to change a variance.  Every caller therefore gets the same
    answer it did, including one passing arbitrary labels.
    """
    if not np.issubdtype(codes.dtype, np.integer) or codes.size == 0:
        return None
    high = int(codes.max())
    # A contiguous encoding has at most one code per row, so this also bounds the count
    # array below -- an ``id`` column of raw integers would otherwise allocate by its
    # largest value rather than by its cardinality.
    if high >= codes.size or int(codes.min()) != 0:
        return None
    counts = np.bincount(codes, minlength=high + 1)
    return high + 1 if bool(counts.all()) else None


def cluster_sums(influence_curve: FloatArray, cluster: IntArray) -> FloatArray:
    """Sum the influence curve within each cluster.

    Works for a 1-d influence curve or an ``(n, m)`` matrix of several estimands'
    curves, in which case each column is summed independently.

    Rows come back in sorted cluster-label order, which is what every caller assumes and
    what :func:`_contiguous_codes` exists to preserve while skipping the sort that used to
    establish it.
    """
    ic = np.asarray(influence_curve, dtype=float)
    codes = np.asarray(cluster).reshape(-1)
    if ic.shape[0] != codes.shape[0]:
        raise ValueError(
            f"influence curve has {ic.shape[0]} rows but cluster has {codes.shape[0]} entries"
        )
    n_clusters = _contiguous_codes(codes)
    if n_clusters is None:
        unique, inverse = np.unique(codes, return_inverse=True)
        codes = inverse.reshape(-1)
        n_clusters = int(unique.size)
    # np.bincount rather than np.add.at: the latter is unbuffered and measures about
    # twice as slow here, and this runs on every estimate and every multiplier draw.
    if ic.ndim == 1:
        return np.asarray(np.bincount(codes, weights=ic, minlength=n_clusters), dtype=float)
    # One pass per estimand over the same index vector.  A single ``bincount`` over a
    # flattened ``(row, column)`` index does fuse them, and was measured: 2.3x at
    # ``m = 20, n = 1e5`` and **0.5x** at ``n = 1e6``, where its ``8nm``-byte index array
    # stops fitting anywhere useful.  One code path, at the size that matters.
    return np.asarray(
        np.column_stack(
            [
                np.bincount(codes, weights=ic[:, column], minlength=n_clusters)
                for column in range(ic.shape[1])
            ]
        ),
        dtype=float,
    )


def influence_variance(
    influence_curve: FloatArray,
    cluster: IntArray | None = None,
) -> float:
    """Variance of an estimator from its influence curve.

    Parameters
    ----------
    influence_curve : ndarray
        ``(n,)`` influence curve.
    cluster : ndarray or None
        ``(n,)`` cluster codes. ``None`` treats the rows as independent.

    Returns
    -------
    float
        Variance of the estimator on the inference scale.
    """
    ic = np.asarray(influence_curve, dtype=float).reshape(-1)
    n = ic.shape[0]
    if n < 2:
        raise ValueError("need at least 2 observations to estimate a variance")

    if cluster is None:
        return float(np.var(ic, ddof=1) / n)

    sums = cluster_sums(ic, cluster)
    n_clusters = sums.shape[0]
    if n_clusters < 2:
        raise ValueError("need at least 2 clusters to estimate a cluster-robust variance")
    return float(n_clusters * np.var(sums, ddof=1) / n**2)


def cross_validated_variance(
    influence_curve: FloatArray,
    folds: Iterable[IntArray],
    cluster: IntArray | None = None,
) -> float:
    r"""Variance of a CV-TMLE estimator, averaged over validation folds.

    Zheng & van der Laan pair the cross-validated targeting step with a
    cross-validated variance: each fold contributes the second moment of *its own*
    influence curve, computed from nuisance fits that never saw those rows, and the
    folds are then averaged.

    For the equally weighted fold estimator
    :math:`\hat\psi_{CV}=V^{-1}\sum_v\hat\psi_v`, the finite-sample scaling is

    .. math::

        \widehat{\mathrm{Var}}(\hat\psi_{CV}) =
        \frac{1}{V^2}\sum_{v=1}^{V}\frac{1}{n_v^2}
        \sum_{i \in \mathcal V_v} \mathrm{IC}_{v,i}^2.

    The second moment rather than a fold-centred variance is deliberate.  Canonical
    CV-TMLE uses one common fluctuation coefficient, so a validation fold's efficient
    influence curve need not have empirical mean zero by itself; the fold scores cancel
    only after the validation risks are aggregated.  Recentring within folds would erase
    that real component.

    At equal fold sizes this reduces exactly to ``mean(IC**2) / n``.  Keeping the
    :math:`n_v^{-2}` factors is essential when a partition is not exactly balanced:
    dividing a fold-averaged second moment by the total ``n`` instead estimates a
    different, row-weighted aggregation.

    Folds are weighted equally, at ``1/V``.  The point estimate they go with is averaged
    the same way, so the two stay consistent without a weighting argument.

    With ``cluster``, each fold contributes the cluster-robust variance of its own rows,
    :math:`J_v\,\widehat{\mathrm{var}}(S_{vj};\,\mathrm{ddof}=1)/n_v^2`, where
    :math:`S_{vj}` sums the curve over the rows of cluster :math:`j` in fold :math:`v`
    and :math:`J_v` counts the clusters of the fold. That is
    :func:`influence_variance` applied to the fold rows. The fold curve is centred at the
    fold's own plug-in :math:`\hat\psi_v`, so its plug-in part sums to zero inside the
    fold. An uncentred second moment of the :math:`J_v` cluster sums therefore keeps only
    :math:`(J_v-1)/J_v` of the between-cluster variance of that part, and a fold of four
    clusters loses a quarter of it. The centred ``ddof=1`` variance restores that share.
    It also removes the fold mean of the residual part, whose expectation is zero under
    the pooled fluctuation, so it is unbiased for both parts. Rows as units keep the
    uncentred second moment above: there :math:`J_v=n_v`, the loss is :math:`1/n_v`, and
    the construction is Zheng and van der Laan's. Each validation fold must hold at least
    two clusters.

    Parameters
    ----------
    influence_curve : ndarray
        ``(n,)`` fold-specific influence curve. Entry ``i`` is the curve of the fold that
        holds row ``i`` out.
    folds : iterable of ndarray
        Validation index arrays, one per fold -- ``[test for _, test in folds]`` for a
        :class:`~cleverly.learners.crossfit.Folds`.  They must partition the sample.
    cluster : ndarray or None, default=None
        ``(n,)`` cluster codes. Each cluster must lie whole in one fold. ``None`` treats
        the rows as independent.

    Returns
    -------
    float
        Variance of the equally weighted fold estimator.
    """
    ic = np.asarray(influence_curve, dtype=float).reshape(-1)
    n = ic.shape[0]
    if n < 2:
        raise ValueError("need at least 2 observations to estimate a variance")

    raw_partition = [np.asarray(index).reshape(-1) for index in folds]
    if any(not np.issubdtype(index.dtype, np.integer) for index in raw_partition):
        raise ValueError("validation-fold indices must be integers")
    partition: Sequence[IntArray] = [index.astype(np.int64, copy=False) for index in raw_partition]
    if not partition:
        raise ValueError("need at least one validation fold")
    if any(index.size == 0 for index in partition):
        raise ValueError("validation folds must not be empty")
    covered = np.concatenate(partition) if len(partition) > 1 else partition[0]
    if np.any(covered < 0) or np.any(covered >= n):
        raise ValueError(f"validation-fold indices must lie in [0, {n}); got {covered.tolist()}")
    if covered.shape[0] != n or np.unique(covered).shape[0] != n:
        raise ValueError(
            f"validation folds must partition the {n} observations; "
            f"got {covered.shape[0]} index/indices covering "
            f"{np.unique(covered).shape[0]} distinct rows"
        )

    nonempty = list(partition)
    n_folds = len(nonempty)
    if cluster is None:
        return float(
            sum(float(np.sum(ic[index] ** 2)) / index.size**2 for index in nonempty) / n_folds**2
        )

    codes = np.asarray(cluster).reshape(-1)
    if codes.shape[0] != n:
        raise ValueError(f"cluster has {codes.shape[0]} entries but influence curve has {n} rows")
    cluster_folds: dict[object, int] = {}
    contributions = []
    for fold_number, index in enumerate(nonempty):
        for code in np.unique(codes[index]):
            key = code.item() if hasattr(code, "item") else code
            previous = cluster_folds.setdefault(key, fold_number)
            if previous != fold_number:
                raise ValueError(
                    f"cluster {key!r} appears in validation folds {previous} and "
                    f"{fold_number}; clusters must be assigned whole to one fold"
                )
        fold_clusters = int(np.unique(codes[index]).size)
        if fold_clusters < 2:
            raise ValueError(
                f"validation fold {fold_number} holds {fold_clusters} cluster; the "
                "fold-evaluated variance compares cluster totals inside each fold, so every "
                "validation fold needs at least 2 clusters"
            )
        contributions.append(influence_variance(ic[index], codes[index]))
    return float(sum(contributions) / n_folds**2)


def stacked_second_moment_variance(influence_curve: FloatArray) -> float:
    r"""Variance of a stacked CV-TMLE estimate from the raw second moment of its curve.

    .. math::

        \widehat{\mathrm{Var}}(\hat\psi) = \frac{1}{n^2}\sum_{i=1}^{n} \mathrm{IC}_i^2.

    The stacked cross-fitted natural-course mean (its stacked contract) evaluates its point
    and curve on all held-out rows at once, with one pooled fluctuation.  That fluctuation
    solves the stacked score, and the point is the row mean of the targeted predictions,
    so the curve has empirical mean zero to targeting tolerance.  This rule therefore
    equals the centered-rule variance
    :math:`\{n(n-1)\}^{-1}\sum_i(\mathrm{IC}_i-\overline{\mathrm{IC}})^2` times
    ``(n - 1) / n``, and
    ``tests/unit/test_natural_course_crossfit.py`` checks that identity.  The rows are
    weighted equally at ``1/n`` because the point estimate is the row-weighted mean of the
    stacked predictions.  :func:`cross_validated_variance` is the equal-fold-weight
    counterpart, and differs from this whenever the folds are unequal.

    The arithmetic is ``mean(IC**2) / n`` in that association.  The committed stacked study
    artifacts were generated from it, and a different association moves their last bits.

    Parameters
    ----------
    influence_curve : ndarray
        ``(n,)`` stacked influence curve, one entry per held-out row.

    Returns
    -------
    float
        Variance of the estimator.
    """
    ic = np.asarray(influence_curve, dtype=float).reshape(-1)
    n = ic.shape[0]
    if n < 2:
        raise ValueError("need at least 2 observations to estimate a variance")
    return float(np.mean(np.square(ic)) / n)


def stacked_second_moment_covariance(influence_curves: FloatArray) -> FloatArray:
    r"""Joint raw second-moment covariance of several stacked CV-TMLE curves.

    Entry :math:`(j, k)` is :math:`n^{-2}\sum_i \mathrm{IC}_{ij}\mathrm{IC}_{ik}`.  The
    diagonal comes from :func:`stacked_second_moment_variance`, so a one-estimate
    selection returns exactly the stored variance.

    Parameters
    ----------
    influence_curves : ndarray
        ``(n, k)`` influence curves, one column per estimand.

    Returns
    -------
    ndarray
        ``(k, k)`` covariance matrix of the estimators.
    """
    ic = np.asarray(influence_curves, dtype=float)
    if ic.ndim != 2:
        raise ValueError(f"expected an (n, m) matrix of influence curves; got shape {ic.shape}")
    n, k = ic.shape
    covariance = np.empty((k, k), dtype=float)
    for row in range(k):
        covariance[row, row] = stacked_second_moment_variance(ic[:, row])
        for column in range(row):
            value = float(np.mean(ic[:, row] * ic[:, column]) / n)
            covariance[row, column] = value
            covariance[column, row] = value
    return covariance


#: How a fold-evaluated estimate's variance reads its validation folds.
#: ``"second_moment"``: the curve carries the ``n / (V n_v)`` fold weights, and the variance is
#: its raw second moment over the rows, or the fold-wise cluster-robust variance over the
#: clusters (:func:`cross_validated_variance`). ``"fold_centered"``: the curve is each fold's
#: own influence function, and the variance is the mean of the folds' centred variances over
#: ``n`` (the adaptive TMLE's ``form="cv"``).
FoldForm = Literal["second_moment", "fold_centered"]

#: Why a fold-evaluated estimate without its validation partition gets no covariance.
FOLD_PARTITION_REFUSAL: Final[str] = (
    "a clustered fold-evaluated estimate's covariance is the sum over validation folds of "
    "each fold's cluster-robust covariance, which needs the fit's validation partition; this "
    "estimate does not carry it, so its covariance with others is not defined here"
)


@dataclass(frozen=True, eq=False)
class FoldPartition:
    """The validation partition a fold-evaluated covariance reads.

    One record is shared by every estimate of a fit, so a pickle writes it once. It is
    attached only where the variance needs it: a clustered fold-evaluated fit, and the
    fold-centred form. An unclustered ``"second_moment"`` estimate reads its curve alone.

    Parameters
    ----------
    folds : tuple of ndarray
        The validation row indices of each fold. They partition the rows.
    cluster : ndarray or None, default=None
        The cluster code of each row, each cluster whole in one fold. ``None`` treats the
        rows as independent.
    form : {"second_moment", "fold_centered"}, default="second_moment"
        How the variance reads the folds (:data:`FoldForm`).
    """

    folds: tuple[IntArray, ...]
    cluster: IntArray | None = None
    form: FoldForm = "second_moment"

    def _cache_token(self) -> tuple[str, str]:
        """A digest of the partition, so a cache key never reads a truncated array repr."""
        hasher = hashlib.sha256()
        for index in self.folds:
            hasher.update(np.ascontiguousarray(index, dtype=np.int64).tobytes())
            hasher.update(b"|")
        if self.cluster is not None:
            hasher.update(b"cluster")
            hasher.update(np.ascontiguousarray(self.cluster, dtype=np.int64).tobytes())
        return (self.form, hasher.hexdigest())


def fold_evaluated_covariance(
    influence_curves: FloatArray, partition: FoldPartition | None = None
) -> FloatArray:
    r"""Joint covariance of fold-evaluated estimates, whose diagonal is their stored variance.

    Without a partition, or under the ``"second_moment"`` form with independent rows, entry
    :math:`(j, k)` is :math:`n^{-2}\sum_i \phi_{ij}\phi_{ik}` on the stored curves, which
    carry the :math:`n / (V n_v)` fold weights. Its diagonal is
    :func:`cross_validated_variance` for unequal folds too, and it stays right for a mean of
    such curves over sample splits, which has no single partition.

    With clusters, the matrix is the fold-wise analogue of the cluster branch of
    :func:`cross_validated_variance`:
    :math:`n^{-2}\sum_v J_v\,\widehat{\mathrm{cov}}(S_{v\cdot})`, with :math:`S_{vj}` the
    sum of the stored curves over the rows of cluster :math:`j` in fold :math:`v` and the
    ``ddof=1`` covariance over the fold's :math:`J_v` clusters.

    Under the ``"fold_centered"`` form, the curve is each fold's own influence function and
    the matrix is :math:`n^{-1} V^{-1}\sum_v \widehat{\mathrm{cov}}_v(D_v)`, the centred
    ``ddof=0`` covariance over the fold's rows.

    Parameters
    ----------
    influence_curves : ndarray
        ``(n, k)`` stored curves, one column per estimand.
    partition : FoldPartition or None, default=None
        The validation partition. ``None`` reads the curves as independent rows under the
        ``"second_moment"`` form.

    Returns
    -------
    ndarray
        ``(k, k)`` covariance matrix of the estimators.
    """
    ic = np.asarray(influence_curves, dtype=float)
    if ic.ndim != 2:
        raise ValueError(f"expected an (n, m) matrix of influence curves; got shape {ic.shape}")
    n, k = ic.shape
    if partition is None or (partition.form == "second_moment" and partition.cluster is None):
        return np.asarray(ic.T @ ic / float(n) ** 2, dtype=float).reshape(k, k)
    covariance = np.zeros((k, k), dtype=float)
    if partition.form == "fold_centered":
        if partition.cluster is not None:
            raise ValueError("the fold-centred form is defined for independent rows only")
        for index in partition.folds:
            part = ic[index]
            centred = part - part.mean(axis=0)
            covariance += centred.T @ centred / index.size
        return covariance / (len(partition.folds) * n)
    codes = np.asarray(partition.cluster).reshape(-1)
    for index in partition.folds:
        sums = cluster_sums(ic[index], codes[index])
        if sums.shape[0] < 2:
            raise ValueError(
                "a clustered fold-evaluated covariance needs at least 2 clusters in every "
                "validation fold"
            )
        covariance += sums.shape[0] * np.cov(sums, rowvar=False, ddof=1).reshape(k, k)
    return covariance / float(n) ** 2


def fold_evaluated_variance(
    influence_curve: FloatArray, partition: FoldPartition | None = None
) -> float:
    """The diagonal of :func:`fold_evaluated_covariance` for one curve.

    Parameters
    ----------
    influence_curve : ndarray
        ``(n,)`` stored curve.
    partition : FoldPartition or None, default=None
        The validation partition, as there.

    Returns
    -------
    float
        Variance of the estimator.
    """
    ic = np.asarray(influence_curve, dtype=float).reshape(-1, 1)
    return float(fold_evaluated_covariance(ic, partition)[0, 0])


def influence_covariance(
    influence_curves: FloatArray,
    cluster: IntArray | None = None,
) -> FloatArray:
    """Covariance matrix across several estimands' influence curves.

    Needed for the delta method on a function of estimands and for simultaneous
    confidence bands, both of which depend on how the estimands covary rather
    than only on their individual variances.

    Parameters
    ----------
    influence_curves : ndarray
        ``(n, k)`` influence curves, one column per estimand.
    cluster : ndarray or None
        ``(n,)`` cluster codes. ``None`` treats the rows as independent.

    Returns
    -------
    ndarray
        ``(k, k)`` covariance matrix of the estimators.
    """
    ic = np.asarray(influence_curves, dtype=float)
    if ic.ndim != 2:
        raise ValueError(f"expected an (n, m) matrix of influence curves; got shape {ic.shape}")
    n = ic.shape[0]
    if cluster is None:
        return np.asarray(np.cov(ic, rowvar=False, ddof=1) / n, dtype=float).reshape(
            ic.shape[1], ic.shape[1]
        )
    sums = cluster_sums(ic, cluster)
    n_clusters = sums.shape[0]
    covariance = np.cov(sums, rowvar=False, ddof=1).reshape(ic.shape[1], ic.shape[1])
    return np.asarray(n_clusters * covariance / n**2, dtype=float)


def cluster_sizes(cluster: IntArray) -> IntArray:
    """The number of rows in each distinct cluster, in sorted label order.

    Parameters
    ----------
    cluster : ndarray of int
        The cluster label of each row.

    Returns
    -------
    ndarray of int
        One row count per distinct label.
    """
    _, counts = np.unique(np.asarray(cluster).reshape(-1), return_counts=True)
    return np.asarray(counts, dtype=np.int64)


#: Two cluster weight masses count as equal when they differ by at most this share of the
#: largest one. Weights are normalised to mean one, so the same weights summed in another
#: order differ by a few units in the last place, far below this, and a design that
#: gives clusters different mass differs far above it.
WEIGHT_MASS_RTOL: Final[float] = 1e-9


def cluster_weight_mass(cluster: IntArray, weights: FloatArray) -> FloatArray:
    """The summed observation weight of each distinct cluster, in sorted label order.

    Parameters
    ----------
    cluster : ndarray of int
        The cluster label of each row.
    weights : ndarray of float
        The observation weight of each row.

    Returns
    -------
    ndarray of float
        One weight sum per distinct label, in the order of :func:`cluster_sizes`.
    """
    _, inverse = np.unique(np.asarray(cluster).reshape(-1), return_inverse=True)
    return np.asarray(
        np.bincount(inverse.reshape(-1), weights=np.asarray(weights, dtype=float).reshape(-1)),
        dtype=float,
    )


def unequal_cluster_sizes(cluster: IntArray, weights: FloatArray | None = None) -> bool:
    """Whether the clusters differ in size: in row count, or in weight mass when weighted.

    Equal weight mass makes the weight-weighted and equal-cluster means coincide for
    every possible outcome. Equal row counts do not ensure equal mass, so a weighted
    fit reads both. Two masses count as equal within
    :data:`WEIGHT_MASS_RTOL` of the largest.

    Parameters
    ----------
    cluster : ndarray of int
        The cluster label of each row.
    weights : ndarray of float or None, default None
        The observation weight of each row, or ``None`` for an unweighted fit.

    Returns
    -------
    bool
        ``True`` when two clusters hold different numbers of rows, or different weight
        mass beyond the tolerance.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import unequal_cluster_sizes
    >>> cluster = np.repeat(np.arange(4), 3)
    >>> unequal_cluster_sizes(cluster)
    False
    >>> unequal_cluster_sizes(cluster, weights=np.where(cluster % 2 == 0, 0.5, 2.0))
    True
    """
    counts = cluster_sizes(cluster)
    if counts.size == 0:
        return False
    if int(counts.min()) != int(counts.max()):
        return True
    if weights is None:
        return False
    mass = cluster_weight_mass(cluster, weights)
    return bool(float(np.ptp(mass)) > WEIGHT_MASS_RTOL * float(np.max(np.abs(mass))))


def unequal_positive_cluster_mass(
    cluster: IntArray, mass: FloatArray, total: FloatArray
) -> tuple[float, float, int] | None:
    """The spread of a per-cluster mass over the clusters with positive total mass.

    ``mass`` and ``total`` are per-row arrays. ``total`` is the observation weight of each
    row, or ones on an unweighted fit; ``mass`` is ``total`` restricted to the rows that one
    estimand's denominator reads, such as the treated rows of the ATT. Both are summed by
    cluster. Only the clusters with positive total mass count, and among them a cluster whose
    ``mass`` sums to zero counts with mass 0. The masses differ when their range exceeds
    :data:`WEIGHT_MASS_RTOL` times the largest. Unlike :func:`unequal_cluster_sizes`, row
    counts do not enter: equal mass from unequal row counts is equal.

    Parameters
    ----------
    cluster : ndarray of int
        The cluster label of each row.
    mass : ndarray of float
        The denominator mass of each row.
    total : ndarray of float
        The total weight mass of each row.

    Returns
    -------
    tuple of (float, float, int) or None
        The smallest and largest per-cluster mass and the number of clusters with positive
        total mass when the masses differ, and ``None`` when they are equal.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import unequal_positive_cluster_mass
    >>> cluster = np.repeat(np.arange(4), 3)
    >>> ones = np.ones(12)
    >>> unequal_positive_cluster_mass(cluster, ones, ones) is None
    True
    >>> treated = np.array([1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0], dtype=float)
    >>> unequal_positive_cluster_mass(cluster, treated, ones)
    (1.0, 2.0, 4)
    """
    _, inverse = np.unique(np.asarray(cluster).reshape(-1), return_inverse=True)
    inverse = inverse.reshape(-1)
    totals = np.bincount(inverse, weights=np.asarray(total, dtype=float).reshape(-1))
    masses = np.bincount(
        inverse, weights=np.asarray(mass, dtype=float).reshape(-1), minlength=totals.size
    )[totals > 0.0]
    if masses.size == 0:
        return None
    low, high = float(masses.min()), float(masses.max())
    if high - low <= WEIGHT_MASS_RTOL * max(abs(low), abs(high)):
        return None
    return low, high, int(masses.size)


def fewest_clusters(
    cluster: IntArray,
    strata: IntArray | None = None,
    weights: FloatArray | None = None,
) -> int:
    """The fewest clusters with positive weight mass that one estimate reads.

    A fit without strata reads every positive-mass cluster. A fit with baseline strata also reports
    one estimate per stratum. A cluster with zero weight mass contributes nothing to
    that estimate, so it does not count, including inside a stratum.

    Parameters
    ----------
    cluster : ndarray of int
        The cluster label of each row.
    strata : ndarray of int or None, default None
        The baseline stratum code of each row, or ``None`` for a fit without strata.
    weights : ndarray of float or None, default None
        The observation weight of each row. ``None`` counts every cluster.

    Returns
    -------
    int
        The distinct positive-mass cluster count of the whole fit, or the smallest
        positive-mass count within one reported stratum when that is smaller.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import fewest_clusters
    >>> cluster = np.repeat(np.arange(50), 2)
    >>> fewest_clusters(cluster)
    50
    >>> fewest_clusters(cluster, strata=(cluster < 6).astype(int))
    6
    """
    labels = np.asarray(cluster).reshape(-1)
    positive = (
        np.ones(labels.size, dtype=bool)
        if weights is None
        else np.asarray(weights, dtype=float).reshape(-1) > 0.0
    )
    count = int(np.unique(labels[positive]).size)
    if strata is None:
        return count
    levels = np.asarray(strata).reshape(-1)
    return min(
        count,
        *(int(np.unique(labels[positive & (levels == level)]).size) for level in np.unique(levels)),
    )


def positive_mass_clause(cluster: IntArray, weights: FloatArray | None) -> str:
    """The summary clause that counts the clusters with positive weight mass.

    A cluster with zero weight mass contributes nothing to any estimate, so the few-cluster
    rule does not count it. A summary prints this clause after the cluster count when the
    two counts differ, so the reader sees the count that the status reads.

    Parameters
    ----------
    cluster : ndarray of int
        The cluster label of each row.
    weights : ndarray of float or None
        The observation weight of each row, or ``None`` for an unweighted fit.

    Returns
    -------
    str
        ``", positive weight mass in N"`` when fewer than all clusters have positive
        weight mass, and the empty string otherwise.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import positive_mass_clause
    >>> cluster = np.repeat(np.arange(4), 2)
    >>> positive_mass_clause(cluster, np.where(cluster == 0, 0.0, 1.0))
    ', positive weight mass in 3'
    >>> positive_mass_clause(cluster, None)
    ''
    """
    if weights is None:
        return ""
    active = fewest_clusters(cluster, weights=weights)
    if active < np.unique(np.asarray(cluster).reshape(-1)).size:
        return f", positive weight mass in {active}"
    return ""


def smallest_training_clusters(
    cluster: IntArray,
    validation: Sequence[IntArray],
    weights: FloatArray | None = None,
) -> int:
    """The fewest clusters with positive weight mass in one training complement.

    The training complement of a validation fold is every row outside it, the rows the fold's
    nuisances are fitted on. A fold-evaluated fit reads this count against
    :data:`~cleverly._inference_status.MINIMUM_FOLD_TRAINING_CLUSTERS`.

    Parameters
    ----------
    cluster : ndarray of int
        The cluster label of each row.
    validation : sequence of ndarray of int
        The row indices of each validation fold.
    weights : ndarray of float or None, default None
        The observation weight of each row, or ``None`` for an unweighted fit.

    Returns
    -------
    int
        The smallest positive-mass cluster count over the training complements.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import smallest_training_clusters
    >>> cluster = np.repeat(np.arange(12), 2)
    >>> smallest_training_clusters(cluster, [np.arange(0, 6), np.arange(6, 24)])
    3
    """
    labels = np.asarray(cluster).reshape(-1)
    positive = (
        np.ones(labels.size, dtype=bool)
        if weights is None
        else np.asarray(weights, dtype=float).reshape(-1) > 0.0
    )
    counts = []
    for index in validation:
        training = positive.copy()
        training[np.asarray(index, dtype=int)] = False
        counts.append(int(np.unique(labels[training]).size))
    return min(counts)


def cluster_inference_status(
    cluster: IntArray | None,
    *,
    strata: IntArray | None = None,
    weights: FloatArray | None = None,
    minimum: int | None = None,
) -> InferenceStatus:
    r"""The inference status the fit's cluster labels, strata, and weights determine.

    ``"no_cluster_variance_plugin"`` when one reported estimate reads fewer distinct clusters
    with positive weight mass than
    :data:`~cleverly._inference_status.MINIMUM_T_REFERENCE_CLUSTERS`: a Student t reference
    with :math:`J - 2` degrees of freedom has none left. ``"few_cluster_plugin"`` from that
    count to one below the fit's interval floor, ``minimum``: the fit shows a labelled interval
    on the t reference. That is the whole fit, or, with baseline
    strata, any one stratum: :func:`fewest_clusters` gives the count. The fit takes one status,
    so the stratum with the fewest clusters decides it for every estimate. A fold-evaluated
    ``TMLE`` also takes ``"few_cluster_plugin"`` when :func:`smallest_training_clusters` is
    below :data:`~cleverly._inference_status.MINIMUM_FOLD_TRAINING_CLUSTERS`, which the
    estimator checks once its folds exist. Otherwise
    ``"influence_curve"``, in sample or cross-fitted, at equal or unequal cluster sizes. Below
    :data:`~cleverly._inference_status.FEW_CLUSTER_THRESHOLD` clusters an estimate takes a
    Student t reference, which :func:`cluster_reference_df` gives.

    The cluster sizes do not enter. The variance sums the curve within each cluster, and
    the curve already holds the term :math:`-\hat\psi` on every row. The cluster total is
    then :math:`A_j - N_j\hat\psi`, the delta-method curve of the ratio of the mean
    cluster total to the mean cluster size, which is the row-weighted mean.

    Parameters
    ----------
    cluster : ndarray of int or None
        The cluster label of each row, or ``None`` for an unclustered fit.
    strata : ndarray of int or None, default None
        The baseline stratum code of each row, or ``None`` for a fit without strata.
    weights : ndarray of float or None, default None
        The observation weight of each row, or ``None`` for an unweighted fit.
    minimum : int or None, default None
        The fit's interval floor, which each estimator reads from its floor family
        (:func:`~cleverly._inference_status.cluster_interval_floor`). ``None`` reads
        :data:`~cleverly._inference_status.DEFAULT_POINT_INTERVAL_CLUSTERS`.

    Returns
    -------
    str
        One of :data:`~cleverly.inference.influence.InferenceStatus`.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import cluster_inference_status
    >>> cluster_inference_status(np.repeat(np.arange(10), 3))
    'influence_curve'
    >>> cluster_inference_status(np.repeat(np.arange(9), 3))
    'few_cluster_plugin'
    >>> cluster_inference_status(np.repeat(np.arange(9), 3), minimum=6)
    'influence_curve'
    >>> cluster_inference_status(np.repeat(np.arange(2), 3))
    'no_cluster_variance_plugin'
    >>> equal = np.repeat(np.arange(40), 10)
    >>> cluster_inference_status(equal, strata=(equal < 3).astype(int))
    'few_cluster_plugin'
    >>> cluster_inference_status(equal, strata=(equal < 2).astype(int))
    'no_cluster_variance_plugin'
    """
    if cluster is None:
        return "influence_curve"
    floor = DEFAULT_POINT_INTERVAL_CLUSTERS if minimum is None else minimum
    fewest = fewest_clusters(cluster, strata, weights)
    if fewest < MINIMUM_T_REFERENCE_CLUSTERS:
        return "no_cluster_variance_plugin"
    if fewest < floor:
        return "few_cluster_plugin"
    return "influence_curve"


def unmeasured_estimand_status(
    status: InferenceStatus,
    cluster: IntArray | None,
    strata: IntArray | None = None,
    weights: FloatArray | None = None,
    *,
    longitudinal: bool = False,
    floor: int | None = None,
    below: InferenceStatus = FEW_CLUSTER_ESTIMAND_STATUS,
) -> InferenceStatus:
    """The status of an estimate other than its family's measured contrast, from its fit's status.

    A floor family's floor (:data:`~cleverly._inference_status.CLUSTER_INTERVAL_FLOORS`) holds
    for the one contrast its study measured at every count
    (:data:`~cleverly._inference_status.MEASURED_CONTRASTS`). Every other estimate takes its own
    floor (:func:`~cleverly._inference_status.estimand_interval_floor`), which the caller passes
    as ``floor`` with the status ``below`` it. When the fit's status is ``"influence_curve"`` and
    the fit reads fewer positive-mass clusters than that floor, in total or in one baseline
    stratum (:func:`fewest_clusters`), such an estimate takes ``below``, a parameter status that
    shows its interval under the experimental label. Any other fit status stands: a labelled
    or withheld fit status already says more. At or above the floor this returns ``status``
    unchanged.

    Parameters
    ----------
    status : str
        The fit's status, read at its family's floor.
    cluster : ndarray of int or None
        The cluster label of each row, or ``None`` for an unclustered fit.
    strata : ndarray of int or None, default None
        The baseline stratum code of each row, or ``None`` for a fit without strata.
    weights : ndarray of float or None, default None
        The observation weight of each row, or ``None`` for an unweighted fit.
    longitudinal : bool, default False
        Whether the fit is longitudinal, which picks the default floor.
    floor : int or None, default None
        The estimate's floor (:func:`~cleverly._inference_status.estimand_interval_floor`).
        ``None`` reads the default floor of the fit's kind.
    below : str, default "few_cluster_estimand_plugin"
        The parameter status below ``floor``: ``"few_cluster_estimand_plugin"`` for a measured
        estimate, ``"unmeasured_estimand_plugin"`` for one no study measured below 40 clusters.

    Returns
    -------
    str
        One of :data:`~cleverly.inference.influence.InferenceStatus`.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import unmeasured_estimand_status
    >>> unmeasured_estimand_status("influence_curve", np.repeat(np.arange(8), 3))
    'few_cluster_estimand_plugin'
    >>> unmeasured_estimand_status("influence_curve", np.repeat(np.arange(10), 3))
    'influence_curve'
    >>> unmeasured_estimand_status("few_cluster_plugin", np.repeat(np.arange(5), 3))
    'few_cluster_plugin'
    """
    if cluster is None or status != "influence_curve":
        return status
    if floor is None:
        floor = (
            DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS
            if longitudinal
            else DEFAULT_POINT_INTERVAL_CLUSTERS
        )
    default = cluster_inference_status(cluster, strata=strata, weights=weights, minimum=floor)
    return below if default == "few_cluster_plugin" else status


def follow_share(
    probabilities: FloatArray,
    *,
    weights: FloatArray | None = None,
    counted: BoolArray | None = None,
) -> float:
    r"""The share of the fit's rows that follow a regimen at every node they reach.

    :math:`\hat f = \sum_i w_i U_i \prod_{k \le K_i} q_k / \sum_i w_i`, with :math:`q_k` the
    regimen's probability of row :math:`i`'s observed treatment at node :math:`k` (an indicator
    for a rule), :math:`K_i` the last node the row reaches, :math:`U_i` 0 for a row that is not
    counted (censored before its last node, or with an unobserved outcome) and 1 otherwise, and
    :math:`w_i` the fit's row weights. It orders regimens by the mean weight they put on the fit's
    rows, and it reads the data and the declared regimen only, never a learner (X54 (l), plan 1.2
    items 2 and 3). For a learned rule the probabilities are the indicator of the rule the fit
    realized.

    Parameters
    ----------
    probabilities : ndarray of float
        ``(n,)`` or ``(n, K)``: the regimen's probability of each row's observed treatment at
        each node, ``nan`` at a node the row does not reach.
    weights : ndarray of float or None, default None
        ``(n,)`` row weights; ``None`` for an unweighted fit. A zero-weight row does not count.
    counted : ndarray of bool or None, default None
        ``(n,)``: whether the row is uncensored through its last node, or its outcome observed.
        A row that is not counts as not following. ``None`` counts every row.

    Returns
    -------
    float
        The follow share, in :math:`[0, 1]`.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import follow_share
    >>> follow_share(np.array([1.0, 0.0, 1.0, 1.0]), counted=np.array([True, True, True, False]))
    0.5
    """
    q = np.asarray(probabilities, dtype=float)
    if q.ndim == 1:
        q = q[:, None]
    product = np.prod(np.where(np.isfinite(q), q, 1.0), axis=1)
    if counted is not None:
        product = np.where(np.asarray(counted, dtype=bool).reshape(-1), product, 0.0)
    w = np.ones(product.size) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    total = float(w.sum())
    if total <= 0.0:
        return float("nan")
    return float(np.sum(w * product) / total)


def cluster_reference_df(
    cluster: IntArray,
    weights: FloatArray | None = None,
    rows: BoolArray | None = None,
) -> int | None:
    """The degrees of freedom of the Student t reference of one clustered estimate.

    ``J - 2``, where ``J`` counts the clusters with positive weight mass among ``rows``,
    when ``J`` is below :data:`~cleverly._inference_status.FEW_CLUSTER_THRESHOLD`.
    ``None``, the normal reference, at that count and above. Nugent et al. (2024),
    Section 2.2, last paragraph, give the rule. Only a fit that shows an interval reads it,
    and its status guarantees ``J`` of at least
    :data:`~cleverly._inference_status.MINIMUM_T_REFERENCE_CLUSTERS`.

    Parameters
    ----------
    cluster : ndarray of int
        The cluster label of each row.
    weights : ndarray of float or None, default None
        The observation weight of each row. ``None`` counts every cluster.
    rows : ndarray of bool or None, default None
        The rows the estimate reads, such as one baseline stratum. ``None`` reads all.

    Returns
    -------
    int or None
        The degrees of freedom, or ``None`` for the normal reference.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import cluster_reference_df
    >>> cluster = np.repeat(np.arange(12), 3)
    >>> cluster_reference_df(cluster)
    10
    >>> cluster_reference_df(cluster, rows=cluster < 10)
    8
    >>> cluster_reference_df(np.repeat(np.arange(5), 3))
    3
    >>> cluster_reference_df(np.repeat(np.arange(40), 3)) is None
    True
    """
    labels = np.asarray(cluster).reshape(-1)
    keep = np.ones(labels.size, dtype=bool) if rows is None else np.asarray(rows, dtype=bool)
    if weights is not None:
        keep = keep & (np.asarray(weights, dtype=float).reshape(-1) > 0.0)
    count = int(np.unique(labels[keep]).size)
    if count >= FEW_CLUSTER_THRESHOLD:
        return None
    if count < MINIMUM_T_REFERENCE_CLUSTERS:
        raise ValueError(
            f"a Student t reference needs at least {MINIMUM_T_REFERENCE_CLUSTERS} clusters with "
            f"positive weight mass; these rows hold {count}. Only a fit whose status shows an "
            "interval reads the reference"
        )
    return count - 2


def fold_evaluated_reference_df(
    cluster: IntArray,
    validation_folds: int,
    weights: FloatArray | None = None,
    rows: BoolArray | None = None,
) -> int:
    r"""The degrees of freedom of the Student t reference of one fold-evaluated estimate.

    :math:`J - V`, where :math:`J` counts the clusters with positive weight mass among
    ``rows`` and :math:`V` is the number of validation folds, at every cluster count. The
    fold-evaluated variance of :func:`cross_validated_variance` centres the cluster totals
    inside each fold, so it pools :math:`J_v - 1` degrees of freedom from each fold. Under
    the normal one-way model with equal folds the studentised estimate is exactly
    :math:`t_{J - V}`; otherwise the count is an approximation. With :math:`V` fixed,
    :math:`t_{J - V}` tends to the normal as :math:`J` grows, so the rule needs no cutoff.

    Parameters
    ----------
    cluster : ndarray of int
        The cluster label of each row.
    validation_folds : int
        The number of validation folds the estimate averages over.
    weights : ndarray of float or None, default None
        The observation weight of each row. ``None`` counts every cluster.
    rows : ndarray of bool or None, default None
        The rows the estimate reads, such as one baseline stratum. ``None`` reads all.

    Returns
    -------
    int
        The degrees of freedom :math:`J - V`.

    Raises
    ------
    ValueError
        When ``validation_folds`` is below 2, or when :math:`J - V` is below 1. A fit
        reaches neither: it refuses fewer than two realised folds, and it refuses a
        validation fold with fewer than two positive-mass clusters, so :math:`J \ge 2V`.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import fold_evaluated_reference_df
    >>> fold_evaluated_reference_df(np.repeat(np.arange(40), 3), validation_folds=10)
    30
    >>> fold_evaluated_reference_df(np.repeat(np.arange(12), 3), validation_folds=3)
    9
    >>> cluster = np.repeat(np.arange(12), 3)
    >>> fold_evaluated_reference_df(
    ...     cluster, validation_folds=3, weights=np.where(cluster < 2, 0.0, 1.0)
    ... )
    7
    """
    folds = int(validation_folds)
    if folds < 2:
        raise ValueError(
            f"a fold-evaluated estimate averages over at least 2 validation folds; got {folds}"
        )
    labels = np.asarray(cluster).reshape(-1)
    keep = np.ones(labels.size, dtype=bool) if rows is None else np.asarray(rows, dtype=bool)
    if weights is not None:
        keep = keep & (np.asarray(weights, dtype=float).reshape(-1) > 0.0)
    df = int(np.unique(labels[keep]).size) - folds
    if df < 1:
        raise ValueError(
            f"a fold-evaluated estimate over {folds} validation folds needs more than {folds} "
            f"clusters with positive weight mass; these rows hold {df + folds}. A fit refuses "
            "a validation fold with fewer than two such clusters"
        )
    return df
