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
    DOMINANCE_INFLATION,
    FEW_CLUSTER_ESTIMAND_STATUS,
    FEW_CLUSTER_THRESHOLD,
    MINIMUM_T_REFERENCE_CLUSTERS,
    InferenceStatus,
)
from .._typing import BoolArray, FloatArray, IntArray

__all__ = [
    "ARM_TEST_LEVEL",
    "DOMINANCE_INFLATION",
    "WEIGHT_MASS_RTOL",
    "WITHIN_TEST_LEVEL",
    "ArmTotals",
    "ClusterForm",
    "ClusterInput",
    "ClusterTerms",
    "EffectiveClusters",
    "FoldPartition",
    "SampledClusters",
    "absent_cluster_share",
    "arms_vary_by_cluster",
    "band_scores",
    "carrying_rows",
    "cleared_sum",
    "cluster_inference_status",
    "cluster_reads",
    "cluster_reference_df",
    "cluster_sizes",
    "cluster_sums",
    "cluster_terms",
    "cluster_weight_mass",
    "clusters_text",
    "cross_validated_variance",
    "deciding_clusters_df",
    "effective_clusters",
    "fewest_clusters",
    "fold_cluster_terms",
    "fold_codes",
    "fold_evaluated_covariance",
    "fold_evaluated_reference_df",
    "fold_evaluated_variance",
    "fold_scales",
    "follow_share",
    "influence_covariance",
    "influence_variance",
    "level_factor",
    "positive_mass_clause",
    "rounded_clusters",
    "sampled_clusters",
    "smallest_training_clusters",
    "stacked_second_moment_covariance",
    "stacked_second_moment_variance",
    "terms_covariance",
    "terms_variance",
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


#: The size, relative to the largest term of a curve, at or below which a term is rounding noise.
#: A real contribution this small cannot move a variance in double precision.
CARRYING_RTOL: Final[float] = 1e-12


def carrying_rows(curve: FloatArray) -> BoolArray:
    """The rows whose influence-curve term is not 0 beyond rounding.

    A curve that is 0 by algebra on part of the rows can hold about 1e-16 of its largest term
    there instead. Every count of the rows an estimate reads uses this rule, so that a count does
    not depend on the order of the rows. The rule is relative, so units do not matter.

    Parameters
    ----------
    curve : ndarray
        ``(n,)`` influence curve.

    Returns
    -------
    ndarray of bool
        ``(n,)`` mask: ``True`` where the term is above 1e-12 of the largest one. An all-zero
        curve counts no row.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import carrying_rows
    >>> carrying_rows(np.array([2.0, -1.0, 1e-17, 0.0])).tolist()
    [True, True, False, False]
    """
    size = np.abs(np.asarray(curve, dtype=float).reshape(-1))
    top = float(size.max(initial=0.0))
    if not np.isfinite(top):
        return np.asarray(size != 0.0, dtype=bool)
    return np.asarray(size > CARRYING_RTOL * top, dtype=bool)


#: The size of a sum, relative to the summed sizes of its terms, at or below which the terms
#: cancel.  The rounding error of a curve grows with the conditioning of the features: a calendar
#: year beside an intercept leaves up to 1e-10 where the curve is 0 by algebra.
CANCELLED_RTOL: Final[float] = 1e-9


#: The size of an entry, relative to the largest entry of its curve, above which it is not cleared.
#: A curve whose terms nearly cancel in every row, such as that of two close doses, is real.
KEPT_RTOL: Final[float] = 1e-6

#: The largest entry of a curve, relative to the largest summed sizes of its terms, at or below
#: which the whole curve is rounding noise.
NOISE_RTOL: Final[float] = 1e-12


def cleared_sum(total: FloatArray, size: FloatArray) -> FloatArray:
    """``total`` with an exact 0 where its terms cancel.

    Parameters
    ----------
    total : ndarray
        A sum of terms, entry by entry: ``(n,)``, or ``(n, k)`` with one curve a column.
    size : ndarray
        The sum of the absolute values of the same terms.

    Returns
    -------
    ndarray
        ``total``, and 0 where it is at most 1e-9 of ``size`` and 1e-6 of the largest entry of
        its curve. A curve whose largest entry is at most 1e-12 of the largest ``size`` is 0.
    """
    entry = np.abs(total)
    top = entry.max(axis=0, initial=0.0)
    noise = top <= NOISE_RTOL * np.max(size, axis=0, initial=0.0)
    cleared = (entry <= CANCELLED_RTOL * size) & ((entry <= KEPT_RTOL * top) | noise)
    return np.asarray(np.where(cleared, 0.0, total), dtype=float)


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


def _centring_shares(cluster: IntArray, centring: FloatArray | None, n_clusters: int) -> FloatArray:
    """Each cluster's share of the centring mass, in the order of :func:`cluster_sums`.

    ``centring`` is the per-row mass the estimate's curve is centred on: the observation
    weights, or the treated weights for the ATT. ``None`` reads one per row, the centring of an
    unweighted mean. A total of zero gives equal shares.
    """
    codes = np.asarray(cluster).reshape(-1)
    if centring is None:
        mass = np.ones(codes.size, dtype=float)
    else:
        mass = np.asarray(centring, dtype=float).reshape(-1)
        if mass.size != codes.size:
            raise ValueError(
                f"centring has {mass.size} entries but cluster has {codes.size} entries"
            )
    totals = cluster_sums(mass, codes)
    if totals.shape[0] != n_clusters:  # pragma: no cover - cluster_sums fixes the order
        raise RuntimeError("centring and curve cluster counts disagree")
    whole = float(totals.sum())
    if whole <= 0.0:
        return np.full(n_clusters, 1.0 / n_clusters)
    return np.asarray(totals / whole, dtype=float)


def _equal_shares(shares: FloatArray) -> bool:
    """Whether every cluster holds the same centring share, within :data:`WEIGHT_MASS_RTOL`."""
    return bool(float(np.ptp(shares)) <= WEIGHT_MASS_RTOL * float(np.max(np.abs(shares))))


def _leveraged_sums(sums: FloatArray, shares: FloatArray) -> FloatArray:
    r"""The re-centred cluster sums divided by one minus their leverage, :math:`T_g`.

    :math:`T_g = (S_g - s_g \sum_h S_h) / (1 - s_g)`. A cluster that holds the whole
    centring mass has no delete-one estimate, and its term is ``nan``.
    """
    total = sums.sum(axis=0)
    share = shares if sums.ndim == 1 else shares[:, None]
    centred = sums - share * total
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(
            np.where(share < 1.0 - 1e-12, centred / (1.0 - share), np.nan), dtype=float
        )


def _read_clusters(
    influence_curve: FloatArray,
    cluster: IntArray,
    sums: FloatArray,
    centring: FloatArray | None,
) -> tuple[FloatArray, FloatArray, BoolArray | None]:
    """The clusters one estimate reads: their sums, their centring shares, and the mask.

    A cluster is read when it holds positive centring mass or a row whose curve value is not
    zero. Any other cluster adds an exact zero to every delete-one estimate, so counting it
    would only change the factor ``(m - 1) / m``. The mask is ``None`` when every cluster is
    read, and ``sums`` is then returned as it is, so the arithmetic of such a fit does not
    move. ``influence_curve`` is the ``(n,)`` curve of ``sums``. A centring of total zero has
    no shares, and every cluster is read at equal ones (:func:`_centring_shares`).
    """
    n_clusters = sums.shape[0]
    shares = _centring_shares(cluster, centring, n_clusters)
    if centring is None or bool(np.all(shares > 0.0)):
        return sums, shares, None
    mass = cluster_sums(np.asarray(centring, dtype=float).reshape(-1), cluster)
    nonzero = cluster_sums(np.asarray(carrying_rows(influence_curve), dtype=float), cluster)
    read = np.asarray((mass > 0.0) | (nonzero > 0.0), dtype=bool)
    if read.all():
        return sums, shares, None
    return sums[read], shares[read], read


@dataclass(frozen=True, eq=False)
class ClusterTerms:
    r"""The per-cluster terms of one estimate's delete-one-cluster variance and of its band.

    With :math:`T_g` the re-centred cluster sum over one minus the cluster's centring share
    and :math:`m` the number of clusters the estimate reads (:func:`influence_variance`),
    both zero for a cluster it does not read. Each vector is linear in the curve at a fixed
    mass, so an estimate derived from inputs with different masses carries the gradient's
    combination of theirs. The two vectors differ by :math:`\sqrt{(m - 1) / m}`, which
    such a combination cannot undo when the inputs' :math:`m` differ, so both are held.

    Parameters
    ----------
    variance : ndarray
        ``(J,)`` the terms :math:`\sqrt{(m-1)/m}\,T_g`, whose sum of squares over
        :math:`n^2` is the variance.
    band : ndarray
        ``(J,)`` the terms :math:`\frac{m-1}{m} T_g` a multiplier band draws
        (:func:`band_scores`).
    """

    variance: FloatArray
    band: FloatArray

    def scaled(self, factor: float) -> ClusterTerms:
        """The terms of the curve times ``factor``.

        Parameters
        ----------
        factor : float
            The factor the curve is multiplied by.

        Returns
        -------
        ClusterTerms
            Both vectors times ``factor``.
        """
        return ClusterTerms(factor * self.variance, factor * self.band)


def cluster_terms(
    influence_curve: FloatArray, cluster: IntArray, centring: FloatArray | None = None
) -> ClusterTerms:
    """The :class:`ClusterTerms` of one curve at its centring mass.

    Parameters
    ----------
    influence_curve : ndarray
        ``(n,)`` influence curve.
    cluster : ndarray of int
        ``(n,)`` cluster codes.
    centring : ndarray or None, default=None
        ``(n,)`` centring mass, as in :func:`influence_variance`.

    Returns
    -------
    ClusterTerms
        The terms, all ``nan`` when the estimate reads fewer than two clusters.
    """
    ic = np.asarray(influence_curve, dtype=float).reshape(-1)
    every = cluster_sums(ic, cluster)
    sums, shares, read = _read_clusters(ic, cluster, every, centring)
    m = sums.shape[0]
    if m < 2:
        empty = np.full(every.shape[0], np.nan)
        return ClusterTerms(empty, empty.copy())
    leveraged = _leveraged_sums(sums, shares)
    if read is not None:
        placed = np.zeros(every.shape[0], dtype=float)
        placed[read] = leveraged
        leveraged = placed
    factor = (m - 1) / m
    return ClusterTerms(float(np.sqrt(factor)) * leveraged, factor * leveraged)


def terms_variance(terms: FloatArray, n: int) -> float:
    """The variance of variance terms: their sum of squares over ``n**2``.

    Parameters
    ----------
    terms : ndarray
        ``(J,)`` :attr:`ClusterTerms.variance`.
    n : int
        The number of rows.

    Returns
    -------
    float
        The variance.
    """
    return float(np.sum(np.asarray(terms, dtype=float) ** 2) / n**2)


def terms_covariance(terms: FloatArray, n: int) -> FloatArray:
    """The covariance matrix of several estimates' variance terms.

    Parameters
    ----------
    terms : ndarray
        ``(J, k)`` one column of :attr:`ClusterTerms.variance` per estimate.
    n : int
        The number of rows.

    Returns
    -------
    ndarray
        ``(k, k)``.
    """
    u = np.asarray(terms, dtype=float)
    return np.asarray(u.T @ u / n**2, dtype=float).reshape(u.shape[1], u.shape[1])


def influence_variance(
    influence_curve: FloatArray,
    cluster: IntArray | None = None,
    centring: FloatArray | None = None,
    positive_count: int | None = None,
) -> float:
    r"""Variance of an estimator from its influence curve.

    With independent rows of positive weight this is :math:`\widehat{\mathrm{var}}(\mathrm{IC};\,
    \mathrm{ddof}=1)/n`. When some weights are zero, the mean and degrees of freedom use only
    positive rows, while the curve retains its full-sample scale.
    With clusters it is the delete-one-cluster jackknife of the
    linearised estimate (CV3 of MacKinnon, Nielsen and Webb (2023), eq. 18):

    .. math::

        \widehat{\mathrm{Var}}(\hat\psi) = \frac{m-1}{m}\sum_{g}
        \Bigl(\frac{S_g - s_g\sum_h S_h}{1 - s_g}\Bigr)^2 \Big/ n^2,

    where :math:`S_g` sums the curve over cluster :math:`g` and :math:`s_g` is the cluster's
    share of the centring mass. The sum runs over the :math:`m` clusters the estimate reads:
    those with positive centring mass or a curve value that is not zero. A cluster with
    neither, such as one with no row in a stratum estimate's stratum or one of weight zero,
    changes no delete-one estimate and is not counted. For a ratio of cluster totals with the
    curve held fixed the delete-one estimate is exactly :math:`\hat\psi_{(g)} - \hat\psi =
    -\tilde S_g / (M (1 - s_g))`, so this is that jackknife. The re-centring
    :math:`S_g - s_g\sum_h S_h` makes it exact on a curve that does not sum to zero. When
    every cluster holds the same share it equals the de-meaned
    :math:`m\,\widehat{\mathrm{var}}(S_g;\,\mathrm{ddof}=1)/n^2`, which is computed directly
    there. Under independent rows of equal variance the de-meaned form is short by
    :math:`1 - 2\sum_g s_g t_g + \sum_g s_g^2` relative to :math:`m/(m-1)` (``t`` the variance
    shares), and this form is not: its expectation is at least the truth.

    Parameters
    ----------
    influence_curve : ndarray
        ``(n,)`` influence curve.
    cluster : ndarray or None
        ``(n,)`` cluster codes. ``None`` treats the rows as independent.
    centring : ndarray or None, default=None
        ``(n,)`` centring mass of each row: the observation weights, the treated weights for
        the ATT, the reference arm's weights for the ATC, each times the stratum indicator for
        a stratum estimate. ``None`` reads one per row, the centring of an unweighted
        estimate. Ignored without ``cluster``.
    positive_count : int or None, default=None
        Number of rows with positive observation weight. None counts every row.

    Returns
    -------
    float
        Variance of the estimator on the inference scale. ``nan`` when one cluster holds the
        whole centring mass, where no delete-one-cluster estimate exists, or when the estimate
        reads fewer than two clusters.
    """
    ic = np.asarray(influence_curve, dtype=float).reshape(-1)
    n = ic.shape[0]
    if n < 2:
        raise ValueError("need at least 2 observations to estimate a variance")

    if cluster is None:
        if positive_count is not None and positive_count < n:
            if positive_count < 2:
                return float("nan")
            # Excluded rows contribute exactly zero to both raw sums.
            m = positive_count
            centered = np.dot(ic, ic) - ic.sum() ** 2 / m
            return float(max(centered, 0.0) * m / (m - 1) / n**2)
        return float(np.var(ic, ddof=1) / n)

    sums = cluster_sums(ic, cluster)
    n_clusters = sums.shape[0]
    if n_clusters < 2:
        raise ValueError("need at least 2 clusters to estimate a cluster-robust variance")
    sums, shares, _ = _read_clusters(ic, cluster, sums, centring)
    n_clusters = sums.shape[0]
    if n_clusters < 2:
        return float("nan")
    if _equal_shares(shares):
        return float(n_clusters * np.var(sums, ddof=1) / n**2)
    leveraged = _leveraged_sums(sums, shares)
    return float((n_clusters - 1) / n_clusters * np.sum(leveraged**2) / n**2)


def cross_validated_variance(
    influence_curve: FloatArray,
    folds: Iterable[IntArray],
    cluster: IntArray | None = None,
    centring: FloatArray | None = None,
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
    and :math:`J_v` counts the clusters of the fold that hold centring mass. That is
    :func:`influence_variance` applied to the fold rows at equal cluster masses, and at
    unequal ones the variance is that function's. The fold curve is centred at the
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
    centring : ndarray or None, default=None
        ``(n,)`` centring mass of each row with ``cluster``, as in
        :func:`influence_variance`. ``None`` reads one per row.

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
        own = None if centring is None else np.asarray(centring, dtype=float)[index]
        contributions.append(influence_variance(ic[index], codes[index], centring=own))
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


def fold_cluster_terms(
    influence_curve: FloatArray,
    folds: Sequence[IntArray],
    cluster: IntArray,
    centring: FloatArray | None = None,
) -> ClusterTerms:
    r"""The :class:`ClusterTerms` of one clustered fold-evaluated curve.

    Each cluster lies in one validation fold, so its variance term is :func:`cluster_terms`
    inside that fold, on the shares of the estimate's mass there. The sum of squares over
    :math:`n^2` is then :func:`cross_validated_variance`, and products of two estimates' terms
    give their covariance (:func:`fold_evaluated_covariance`). The band terms are those of the
    whole curve: a band centres its cluster sums at their overall mean, not fold by fold.

    Parameters
    ----------
    influence_curve : ndarray
        ``(n,)`` stored curve, which carries the :math:`n / (V n_v)` fold weights.
    folds : sequence of ndarray
        The validation row indices of each fold.
    cluster : ndarray of int
        ``(n,)`` cluster codes, each cluster whole in one fold.
    centring : ndarray or None, default=None
        ``(n,)`` centring mass, as in :func:`influence_variance`.

    Returns
    -------
    ClusterTerms
        The terms, in the order of :func:`cluster_sums`.

    Raises
    ------
    ValueError
        When a fold holds fewer than two clusters.
    """
    ic = np.asarray(influence_curve, dtype=float).reshape(-1)
    codes = np.asarray(cluster).reshape(-1)
    labels = np.unique(codes)
    variance = np.zeros(labels.size, dtype=float)
    for index in folds:
        held = np.unique(codes[index])
        if held.size < 2:
            raise ValueError(
                "a clustered fold-evaluated covariance needs at least 2 clusters in every "
                "validation fold"
            )
        own = None if centring is None else np.asarray(centring, dtype=float)[index]
        part = cluster_terms(ic[index], codes[index], own)
        variance[np.searchsorted(labels, held)] = part.variance
    return ClusterTerms(variance, cluster_terms(ic, codes, centring).band)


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
    ``ddof=1`` covariance over the fold's :math:`J_v` clusters. At unequal cluster masses
    inside a fold, each entry is the product of the two curves' :func:`fold_cluster_terms`.
    This function reads one unit of mass per row. An estimate with another mass carries its
    terms (:attr:`~cleverly.inference.ParameterEstimate.cluster_terms`), and
    :func:`~cleverly.inference.results.estimate_covariance` reads those.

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
    assert partition.cluster is not None
    terms = [
        fold_cluster_terms(ic[:, column], partition.folds, partition.cluster).variance
        for column in range(k)
    ]
    return terms_covariance(np.column_stack(terms), n)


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


@dataclass(frozen=True, eq=False, repr=False)
class ArmTotals:
    r"""One inverse-propensity arm of a clustered estimate, cluster by cluster.

    Every vector covers all :math:`J` clusters of the fit, in the order of :func:`cluster_sums`,
    and is 0 where the arm holds no row.

    Parameters
    ----------
    mass : ndarray
        ``(J,)`` the leverage mass :math:`\ell_g`, the cluster's share of :math:`\sum w h^2`.
    share : ndarray
        ``(J,)`` the variance share :math:`q_g`, the cluster's share of :math:`\sum w^2 h^2`.
    total : ndarray
        ``(J,)`` the fitted residual total :math:`\sum_{i \in g} w_i h_i \hat e_i` at gradient 1,
        as the estimate's influence curve holds it. Not finite where the residuals were not read.
    centring : ndarray or None, default=None
        ``(J,)`` the cluster's share of the mass the estimate averages over. Before the arm is
        placed in an estimate it is the mass the residual part divides by.
    read : ndarray of bool or None, default=None
        ``(J,)`` the clusters the estimate's variance reads. A control cluster of an ATT has a
        centring share of 0 and is read.
    risk : ndarray or None, default=None
        ``(J,)`` the cluster's part of the natural-course mean :math:`E[Y]`, on the arm of an
        attributable fraction, whose slope is ``-1 / E[Y]`` in each fold.
    slope : ndarray or None, default=None
        ``(J,)`` the arm's slope in the cluster's fold over the mean of its slopes, on an estimate
        that averages the folds of a ratio. ``None`` where every fold has the same slope.
    scale : ndarray or None, default=None
        ``(J,)`` the scale of the arm's residual part in the estimate: the fold weight of the mass
        that part divides by, times :attr:`slope`. ``None`` reads the fold weight of
        :attr:`centring`.
    """

    mass: FloatArray
    share: FloatArray
    total: FloatArray
    centring: FloatArray | None = None
    read: BoolArray | None = None
    risk: FloatArray | None = None
    slope: FloatArray | None = None
    scale: FloatArray | None = None

    @property
    def readable(self) -> bool:
        """Whether the arm is placed in an estimate and its residual totals are finite."""
        return (
            self.centring is not None
            and self.read is not None
            and bool(np.all(np.isfinite(self.total)))
        )

    def _cache_token(self) -> str:
        """A digest of the vectors, so a cache key never reads a truncated array repr."""
        hasher = hashlib.sha256()
        for vector in (
            self.mass,
            self.share,
            self.total,
            self.centring,
            self.read,
            self.risk,
            self.slope,
            self.scale,
        ):
            hasher.update(b"|" if vector is None else np.ascontiguousarray(vector).tobytes())
        return hasher.hexdigest()


def fold_codes(cluster: IntArray, folds: Sequence[IntArray]) -> IntArray:
    """The validation fold of each cluster, in the order of :func:`cluster_sums`.

    Parameters
    ----------
    cluster : ndarray of int
        ``(n,)`` cluster codes, each cluster whole in one fold.
    folds : sequence of ndarray
        The validation row indices of each fold.

    Returns
    -------
    ndarray of int
        ``(J,)`` fold numbers.
    """
    labels, codes = np.unique(np.asarray(cluster).reshape(-1), return_inverse=True)
    out = np.zeros(labels.size, dtype=np.int64)
    for number, index in enumerate(folds):
        out[codes[np.asarray(index)]] = number
    return out


def cluster_reads(
    influence_curve: FloatArray,
    cluster: IntArray,
    centring: FloatArray | None,
    folds: IntArray | None = None,
) -> tuple[FloatArray, BoolArray]:
    """Each cluster's centring share over the whole fit, and whether the variance reads it.

    The rule of :func:`influence_variance`, inside each validation fold of a fold-evaluated
    estimate: a cluster is read when it holds positive centring mass or a row whose curve value
    is not zero, and every cluster of a block of no mass is read.

    Parameters
    ----------
    influence_curve : ndarray
        ``(n,)`` curve.
    cluster : ndarray of int
        ``(n,)`` cluster codes.
    centring : ndarray or None
        ``(n,)`` centring mass; ``None`` reads one per row.
    folds : ndarray of int or None, default=None
        ``(J,)`` fold numbers (:func:`fold_codes`), or ``None``.

    Returns
    -------
    tuple of ndarray
        The ``(J,)`` shares, which sum to 1, and the ``(J,)`` mask.
    """
    curve = np.asarray(influence_curve, dtype=float).reshape(-1)
    mass = np.ones(curve.size) if centring is None else np.asarray(centring, dtype=float)
    totals = cluster_sums(mass.reshape(-1), cluster)
    held = cluster_sums(np.asarray(carrying_rows(curve), dtype=float), cluster)
    block = np.zeros(totals.size, dtype=np.int64) if folds is None else folds
    empty = np.bincount(block, weights=totals)[block] <= 0.0
    whole = float(totals.sum())
    shares = totals / whole if whole > 0.0 else np.zeros(totals.size)
    return shares, np.asarray((totals > 0.0) | (held > 0.0) | empty, dtype=bool)


def fold_scales(centring: FloatArray, folds: IntArray | None) -> FloatArray:
    r"""Each cluster's scale :math:`c_g = 1 / (V S_v)` in a fold-evaluated curve.

    :math:`S_v` is the share of the averaging mass in the cluster's fold. The fold estimates are
    averaged at :math:`1/V`, so a row of a light fold counts more than its mass. 1 for every
    cluster without ``folds``.

    Parameters
    ----------
    centring : ndarray
        ``(J,)`` centring shares over the whole fit.
    folds : ndarray of int or None
        ``(J,)`` fold numbers (:func:`fold_codes`), or ``None``.

    Returns
    -------
    ndarray
        ``(J,)``.
    """
    if folds is None:
        return np.ones(centring.size, dtype=float)
    mass = np.bincount(folds, weights=centring)
    with np.errstate(divide="ignore"):
        scale = np.where(mass > 0.0, 1.0 / (mass.size * mass), 0.0)
    return np.asarray(scale[folds], dtype=float)


def residual_scales(arm: ArmTotals, folds: IntArray | None) -> FloatArray:
    """The ``(J,)`` scale of a placed arm's residual part (:attr:`ArmTotals.scale`)."""
    if arm.scale is not None:
        return arm.scale
    assert arm.centring is not None
    return fold_scales(arm.centring, folds)


def fold_slopes(arm: ArmTotals, folds: IntArray | None) -> tuple[float, FloatArray | None]:
    r"""The mean slope of an attributable fraction's arm over the folds, and each fold's own.

    The fraction :math:`1 - \mu / E[Y]` has slope :math:`-1 / E[Y]` in the arm mean. A
    fold-evaluated estimate averages the folds' fractions, so fold :math:`v` has slope
    :math:`-1 / E_v[Y]` and the pooled fit of the arm moves the estimate by the mean slope.

    Parameters
    ----------
    arm : ArmTotals
        The arm before it is placed, with :attr:`ArmTotals.risk` on a fraction.
    folds : ndarray of int or None
        ``(J,)`` fold numbers (:func:`fold_codes`), or ``None``.

    Returns
    -------
    tuple of float and ndarray or None
        The mean slope over the slope at the pooled ``E[Y]``, and each cluster's
        :attr:`ArmTotals.slope`. ``(1.0, None)`` for an arm without a risk or without folds.
    """
    if arm.risk is None or folds is None:
        return 1.0, None
    assert arm.centring is not None
    mass = np.bincount(folds, weights=arm.centring)
    risk = np.bincount(folds, weights=arm.risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        slopes = mass / risk
    mean = float(np.mean(slopes))
    return mean * float(np.sum(arm.risk)), np.asarray(slopes / mean, dtype=float)[folds]


class _Centred:
    r"""The linear map :math:`H` from one input's cluster totals to its variance terms.

    :math:`H = D_h (I - s 1')` inside each fold block, with
    :math:`h_g = \sqrt{(J_v - 1)/J_v} / (1 - s_g)` on the :math:`J_v` clusters read there and
    0 elsewhere, and :math:`s` the centring shares of the block. The sum of squares of
    :math:`H S` is :func:`influence_variance` times :math:`n^2` on one block, and
    :func:`cross_validated_variance` times :math:`n^2` on fold blocks.
    """

    def __init__(self, centring: FloatArray, read: BoolArray, folds: IntArray | None) -> None:
        self.block = np.zeros(centring.size, dtype=np.int64) if folds is None else folds
        self.n_blocks = int(self.block.max()) + 1
        counts = self.sums(read.astype(float))
        mass = self.sums(centring)[self.block]
        held = counts[self.block]
        with np.errstate(divide="ignore", invalid="ignore"):
            # A block of no mass centres its clusters equally, as _centring_shares does.
            self.share = np.where(
                mass > 0.0, centring / mass, np.where(held > 0.0, 1.0 / held, 0.0)
            )
            self.scale = np.where(
                read & (self.share < 1.0 - 1e-12),
                np.sqrt((held - 1.0) / held) / (1.0 - self.share),
                np.where(read, np.nan, 0.0),
            )

    def sums(self, values: FloatArray) -> FloatArray:
        """The total of ``values`` in each block."""
        return np.asarray(np.bincount(self.block, weights=values, minlength=self.n_blocks))

    def __call__(self, totals: FloatArray) -> FloatArray:
        """The variance terms of cluster totals."""
        centred = totals - self.share * self.sums(totals)[self.block]
        return np.asarray(self.scale * centred, dtype=float)


class _WorkingCovariance:
    r"""The matrix :math:`W = H C H'` of centred cluster totals, in :math:`O(J)` memory.

    :math:`C = \operatorname{diag}(\kappa) - x y' - y x' + y y'` is the working covariance of
    the uncentred totals: :math:`\kappa = c^2 q`, :math:`x = c q` and :math:`y = c \ell` for an
    arm, whose fitted totals are :math:`c_g (U_g - \ell_g \sum_h U_h)`, and :math:`y = 0` for the
    plug-in part. Then :math:`W` is a diagonal, a rank-two part inside each fold block (from
    centring the diagonal) and a rank-two part across the blocks (from the arm's pooled fit).
    """

    def __init__(self, centred: _Centred, kappa: FloatArray, x: FloatArray, y: FloatArray) -> None:
        self.centred = centred
        scale, share = centred.scale, centred.share
        self.diagonal = scale**2 * kappa
        self.within = np.column_stack([scale * share, scale * kappa])
        spread = centred.sums(kappa)
        self.within_core = np.zeros((centred.n_blocks, 2, 2))
        self.within_core[:, 0, 0] = spread
        self.within_core[:, 0, 1] = self.within_core[:, 1, 0] = -1.0
        self.across = np.column_stack([centred(x), centred(y)])
        self.across_core = np.array([[0.0, -1.0], [-1.0, 1.0]])
        # The diagonal of the two low-rank parts.
        self.low = np.einsum(
            "gi,gij,gj->g", self.within, self.within_core[centred.block], self.within
        ) + np.einsum("gi,ij,gj->g", self.across, self.across_core, self.across)

    @property
    def trace(self) -> float:
        """:math:`\\operatorname{tr}(W)`."""
        return float(np.sum(self.diagonal + self.low))

    def _gram(self, first: FloatArray, second: FloatArray) -> FloatArray:
        """``first' second`` inside each block."""
        return np.stack(
            [
                np.stack([self.centred.sums(first[:, i] * second[:, j]) for j in range(2)], axis=-1)
                for i in range(2)
            ],
            axis=1,
        )

    def product_trace(self, other: _WorkingCovariance) -> float:
        """:math:`\\operatorname{tr}(W_1 W_2)` of two matrices on the same blocks."""
        value = float(
            np.sum(self.diagonal * (other.diagonal + other.low) + self.low * other.diagonal)
        )

        def pair(gram: FloatArray, left: FloatArray, right: FloatArray) -> float:
            # tr(A K B' ... ) with gram = A' B: tr(K_left gram K_right gram').
            return float(np.sum((left @ gram @ right) * gram))

        both = self._gram(self.within, other.within)
        value += pair(both, self.within_core, other.within_core)
        value += pair(
            self._gram(self.within, other.across), self.within_core, other.across_core[None]
        )
        value += pair(
            self._gram(self.across, other.within), self.across_core[None], other.within_core
        )
        across = self._gram(self.across, other.across).sum(axis=0)
        return value + pair(across, self.across_core, other.across_core)


@dataclass(frozen=True, eq=False)
class ClusterInput:
    """One estimate that a clustered variance reads: a fitted one, or an input of a contrast.

    Parameters
    ----------
    gradient : float
        The derived estimate's gradient in this input; 1 for a fitted estimate.
    centring : ndarray
        ``(J,)`` centring shares over the whole fit.
    read : ndarray of bool
        ``(J,)`` the clusters its variance reads.
    totals : ndarray or None, default=None
        ``(J,)`` the cluster totals of its influence curve.
    terms : ndarray or None, default=None
        ``(J,)`` its variance terms (:attr:`ClusterTerms.variance`), given in place of ``totals``
        for an estimate that carries them.
    slope : ndarray or None, default=None
        ``(J,)`` its slope in each cluster's fold over the mean slope (:attr:`ArmTotals.slope`).
    """

    gradient: float
    centring: FloatArray
    read: BoolArray
    totals: FloatArray | None = None
    terms: FloatArray | None = None
    slope: FloatArray | None = None


class ClusterForm:
    r"""The clustered variance of an estimate of inverse-propensity arms, split into its parts.

    The variance :math:`V_0 = |Z|^2 / n^2` reads the terms :math:`Z = \sum_i g_i H_i S_i` of
    the inputs' cluster totals. Arm :math:`a` adds :math:`\gamma_a H T_a`, with :math:`T_a` its
    fitted residual totals, and what is left is the plug-in part :math:`Z_P`. The fitted totals sum
    to zero over the arm, so they understate the variance of the unfitted ones. Under independent
    rows of one variance :math:`\operatorname{Cov}(T_a) \propto \operatorname{diag}(q) - q \ell'
    - \ell q' + \ell \ell'`, which gives each arm's level :math:`E_a`, the expectation of its
    part of :math:`V_0` relative to the variance the arm adds to the estimate. The correction
    multiplies that part by :math:`m_a = \min(\max(1 / E_a, 1), 2)`, bounded by
    :math:`\max_a m_a V_0` in total.

    ``docs/technical-reference/inference.md`` ("Arm leverage correction") derives the rule.

    Parameters
    ----------
    inputs : sequence of ClusterInput
        The estimates the variance reads.
    arms : sequence of tuple
        ``(gradient, ArmTotals)`` of each arm, with the arm's gradient in the derived estimate.
    folds : ndarray of int or None, default=None
        ``(J,)`` the validation fold of each cluster (:func:`fold_codes`) of a fold-evaluated
        estimate.
    corrected : bool, default=True
        Whether the reported variance takes the factors. ``False`` for a jackknife or a replicate
        variance, which reads the leverage itself, so its degrees of freedom weigh every part at 1.

    Attributes
    ----------
    levels : tuple of float
        :math:`E_a` of each arm.
    factors : tuple of float
        :math:`m_a` of each arm.
    base : float
        :math:`|Z|^2`, the uncorrected variance times :math:`n^2`.
    multiplier : float
        The corrected variance over the uncorrected one, between 1 and 2.
    reference_df : float
        The Bell-McCaffrey degrees of freedom of the reported variance under the working
        covariance.
    deciding_df : float
        :func:`deciding_clusters_df` of the working variance of each cluster's total.
    """

    def __init__(
        self,
        inputs: Sequence[ClusterInput],
        arms: Sequence[tuple[float, ArmTotals]],
        folds: IntArray | None = None,
        *,
        corrected: bool = True,
    ) -> None:
        terms = np.zeros(inputs[0].centring.size, dtype=float)
        for item in inputs:
            if item.terms is not None:
                terms = terms + item.gradient * item.terms
            else:
                assert item.totals is not None
                own = _Centred(item.centring, item.read, folds)
                terms = terms + item.gradient * own(item.totals)
        self.base = float(np.sum(terms**2))
        plug_in = terms
        levels, parts, blocks, weights = [], [], [], []
        decided = np.zeros(terms.size, dtype=float)
        for gradient, arm in arms:
            assert arm.centring is not None and arm.read is not None
            scale = residual_scales(arm, folds)
            covariance = _WorkingCovariance(
                _Centred(arm.centring, arm.read, folds),
                scale**2 * arm.share,
                scale * arm.share,
                scale * arm.mass,
            )
            own_terms = gradient * covariance.centred(arm.total)
            plug_in = plug_in - own_terms
            level = covariance.trace
            # The variance of the arm's unfitted totals, off the fitted ones. Its divisor is held
            # at half where one cluster decides the arm, as the factor is held at 2.
            shrunk = float(np.sum(scale**2 * (arm.share * (1.0 - 2.0 * arm.mass) + arm.mass**2)))
            unit = max(shrunk, 0.5 * float(np.sum(scale**2 * arm.share)))
            variance = gradient**2 * float(np.sum(arm.total**2)) / unit
            levels.append(level)
            parts.append(float(np.sum(own_terms**2)))
            blocks.append(covariance)
            weights.append(variance)
            decided += variance * scale**2 * arm.share
        self.levels = tuple(levels)
        self.factors = tuple(level_factor(level) for level in levels)
        self.multiplier = self._bounded(parts)

        # The plug-in part: independent cluster totals whose variance goes with the squared mass.
        size = np.array([abs(item.gradient) for item in inputs], dtype=float)
        if not float(size.sum()) > 0.0:
            size = np.ones(size.size, dtype=float)
        shares = np.stack([item.centring for item in inputs])
        centring = np.asarray(size @ shares / size.sum(), dtype=float)
        read = np.any([item.read for item in inputs], axis=0)
        placed = fold_scales(centring, folds) * centring
        if any(item.slope is not None for item in inputs):
            slopes = [np.ones(terms.size) if i.slope is None else i.slope for i in inputs]
            placed = placed * (size @ np.stack(slopes) / size.sum())
        squared = placed**2
        zero = np.zeros(terms.size, dtype=float)
        rest = _WorkingCovariance(_Centred(centring, read, folds), squared, zero, zero)
        spread = rest.trace
        variance = float(np.sum(plug_in**2)) / spread if spread > 0.0 else 0.0
        blocks.append(rest)
        weights.append(variance)
        decided += variance * squared
        reported = [*(self.factors if corrected else [1.0] * len(arms)), 1.0]
        self.reference_df = _moment_df(blocks, weights, reported)
        self.deciding_df = (
            deciding_clusters_df(decided) if np.all(np.isfinite(decided)) else float("inf")
        )

    def _bounded(self, parts: Sequence[float]) -> float:
        """:math:`\\min(V_0 + \\sum_a (m_a - 1) B_a, \\max_a m_a V_0) / V_0`."""
        if not parts or not (np.isfinite(self.base) and self.base > 0.0):
            return 1.0
        added = sum((factor - 1.0) * part for factor, part in zip(self.factors, parts, strict=True))
        return float(min(1.0 + added / self.base, max(self.factors)))


def level_factor(level: float) -> float:
    """The factor ``min(max(1 / level, 1), 2)`` of an arm whose base variance reads ``level``.

    It never narrows the base variance, and it is held at 2 where one cluster holds most of the
    arm and ``1 / level`` grows without bound.

    Parameters
    ----------
    level : float
        :attr:`ClusterForm.levels` of the arm.

    Returns
    -------
    float
        The factor.
    """
    return float(min(max(1.0 / level, 1.0), 2.0)) if level > 0.0 else 2.0


def _moment_df(
    blocks: Sequence[_WorkingCovariance], weights: Sequence[float], reported: Sequence[float]
) -> float:
    r"""The degrees of freedom of a variance whose parts are reported at different factors.

    :math:`(\sum_i m_i v_i \operatorname{tr} W_i)^2 / (\sum_i m_i^2 v_i^2 \operatorname{tr} W_i^2
    + \sum_{i \ne j} v_i v_j \operatorname{tr} W_i W_j)`: the two-moment match to a scaled
    chi-square under normal totals. Part ``i`` has working variance ``weights[i]``, and its own
    square takes the factor ``reported[i]``, while a product of two parts takes none. ``inf`` when
    no part varies.
    """
    mean = sum(
        factor * weight * block.trace
        for factor, weight, block in zip(reported, weights, blocks, strict=True)
    )
    spread = 0.0
    for i, first in enumerate(blocks):
        spread += (reported[i] * weights[i]) ** 2 * first.product_trace(first)
        for j in range(i):
            spread += 2.0 * weights[i] * weights[j] * first.product_trace(blocks[j])
    return float(mean**2 / spread) if np.isfinite(spread) and spread > 0.0 else float("inf")


def influence_covariance(
    influence_curves: FloatArray,
    cluster: IntArray | None = None,
    centring: FloatArray | None = None,
    positive_count: int | None = None,
) -> FloatArray:
    r"""Covariance matrix across several estimands' influence curves.

    Needed for the delta method on a function of estimands and for simultaneous
    confidence bands, both of which depend on how the estimands covary rather
    than only on their individual variances. With clusters, entry :math:`(j, k)` is
    :math:`\sqrt{\frac{m_j-1}{m_j}\frac{m_k-1}{m_k}}\sum_g T_{gj} T_{gk} / n^2` with
    :math:`T_{gj}` column :math:`j`'s re-centred cluster sum over one minus its centring share,
    zero for a cluster the column does not read, and :math:`m_j` the number it reads. So each
    diagonal entry is :func:`influence_variance` of that column with its own centring, and two
    estimates that read no cluster in common have covariance zero.

    Parameters
    ----------
    influence_curves : ndarray
        ``(n, k)`` influence curves, one column per estimand.
    cluster : ndarray or None
        ``(n,)`` cluster codes. ``None`` treats the rows as independent.
    centring : ndarray or None, default=None
        ``(n,)`` centring mass of each row, shared by every column, or ``(n, k)``, one column
        per estimand, as in :func:`influence_variance`. ``None`` reads one per row.
    positive_count : int or None, default=None
        Number of rows with positive observation weight. None counts every row.

    Returns
    -------
    ndarray
        ``(k, k)`` covariance matrix of the estimators.
    """
    ic = np.asarray(influence_curves, dtype=float)
    if ic.ndim != 2:
        raise ValueError(f"expected an (n, m) matrix of influence curves; got shape {ic.shape}")
    n, k = ic.shape
    if cluster is None:
        if positive_count is not None and positive_count < n:
            if positive_count < 2:
                return np.full((k, k), np.nan)
            m = positive_count
            sums_ic = ic.sum(axis=0)
            return np.asarray(
                (ic.T @ ic - np.outer(sums_ic, sums_ic) / m) * m / (m - 1) / n**2, dtype=float
            )
        return np.asarray(np.cov(ic, rowvar=False, ddof=1) / n, dtype=float).reshape(k, k)
    sums = cluster_sums(ic, cluster)
    n_clusters = sums.shape[0]
    mass = None if centring is None else np.asarray(centring, dtype=float)
    if mass is not None and mass.ndim != 1 and mass.shape != ic.shape:
        raise ValueError(
            f"centring has shape {mass.shape}; expected ({n},) or the curves' {ic.shape}"
        )
    own = [mass if mass is None or mass.ndim == 1 else mass[:, j] for j in range(k)]
    columns = [_read_clusters(ic[:, j], cluster, sums[:, j], own[j]) for j in range(k)]
    if any(read is not None for _, _, read in columns):
        # Some column leaves a cluster out, so each takes its own count.
        terms = [cluster_terms(ic[:, j], cluster, own[j]).variance for j in range(k)]
        return terms_covariance(np.column_stack(terms), n)
    if all(_equal_shares(shares) for _, shares, _ in columns):
        covariance = np.cov(sums, rowvar=False, ddof=1).reshape(k, k)
        return np.asarray(n_clusters * covariance / n**2, dtype=float)
    leveraged = np.column_stack([_leveraged_sums(sums[:, j], columns[j][1]) for j in range(k)])
    return np.asarray(
        (n_clusters - 1) / n_clusters * (leveraged.T @ leveraged) / n**2, dtype=float
    ).reshape(k, k)


def band_scores(
    influence_curves: FloatArray,
    cluster: IntArray,
    centring: FloatArray | None = None,
) -> FloatArray:
    r"""The per-cluster terms a multiplier band draws, on the delete-one-cluster variance.

    Column :math:`j` holds :math:`\frac{m_j-1}{m_j} T_{gj}`, with :math:`T_{gj}` the re-centred
    cluster sum over one minus its centring share and :math:`m_j` the clusters the column reads
    (:func:`influence_variance`), and zero for a cluster it does not read. Their sum of
    squares over :math:`n^2`, times :math:`m_j/(m_j-1)`, is that variance, so a band's draws
    read the variance its members report. When every cluster holds the same share this is the
    de-meaned cluster sum, the band's terms before effective counts.

    Parameters
    ----------
    influence_curves : ndarray
        ``(n, k)`` influence curves.
    cluster : ndarray of int
        ``(n,)`` cluster codes.
    centring : ndarray or None, default=None
        ``(n,)`` or ``(n, k)`` centring mass, as in :func:`influence_covariance`.

    Returns
    -------
    ndarray
        ``(J, k)`` the per-cluster terms.
    """
    ic = np.asarray(influence_curves, dtype=float)
    sums = cluster_sums(ic, cluster)
    n_clusters, k = sums.shape
    mass = None if centring is None else np.asarray(centring, dtype=float)
    columns = []
    for j in range(k):
        own = mass if mass is None or mass.ndim == 1 else mass[:, j]
        _, shares, read = _read_clusters(ic[:, j], cluster, sums[:, j], own)
        if read is not None:
            columns.append(cluster_terms(ic[:, j], cluster, own).band)
        elif _equal_shares(shares):
            columns.append(sums[:, j] - sums[:, j].mean())
        else:
            columns.append((n_clusters - 1) / n_clusters * _leveraged_sums(sums[:, j], shares))
    return np.column_stack(columns)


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


#: The level of the gate that reads the arm count: a chi-square test of equal arm shares over
#: the clusters of two or more rows (a convention).
ARM_TEST_LEVEL: Final[float] = 0.001

#: The level of the within-cluster correlation test of the curve that lets the random-effects
#: count lower the reference df (a convention).
WITHIN_TEST_LEVEL: Final[float] = 0.001


@dataclass(frozen=True)
class EffectiveClusters:
    r"""How many clusters one clustered estimate effectively reads.

    :func:`effective_clusters` builds it. The status reads :attr:`effective` and
    :attr:`inflation` only, never the curve; the reference reads :attr:`df_count`.

    Parameters
    ----------
    count : int
        :math:`J`, the clusters with positive weight mass the estimate reads.
    effective : float
        :math:`K`, the design-only effective number of clusters: Carter, Schnepel and
        Steigerwald's :math:`G^*(0) = (\sum_g q_g)^2 / \sum_g q_g^2` on
        :math:`q_g = \sum_{i \in g} w_i^2`, or the arm count where the arm gate fires.
        :math:`K \le J`, with equality at equal cluster masses.
    df_count : float
        :math:`K_{df}`, the count the reference reads: :math:`\min(K, K_{\rho})` where the
        within-cluster test rejects, else :math:`K`.
    largest_share : float
        The largest cluster's share of the centring mass.
    inflation : float
        :math:`I`, the delete-one-cluster variance's expectation relative to the truth under
        independent rows whose variance is proportional to :math:`w_i^2`, square-rooted.
        1 at equal masses.
    within_p : float
        The p-value of the within-cluster correlation test of the curve, ``nan`` when no
        curve was read.
    """

    count: int
    effective: float
    df_count: float
    largest_share: float
    inflation: float
    within_p: float

    @property
    def rounded(self) -> int:
        """``floor(effective + 0.5)``, the count the floors and the reference switch read."""
        return rounded_clusters(self.effective)

    @property
    def rounded_df(self) -> int:
        """``floor(df_count + 0.5)``."""
        return rounded_clusters(self.df_count)

    @property
    def concentrated(self) -> bool:
        """Whether the dominance condition fails: :attr:`inflation` above 1.07."""
        return not self.inflation <= DOMINANCE_INFLATION

    def combine(self, other: EffectiveClusters) -> EffectiveClusters:
        """The conservative reading of two row sets: each count's minimum, the largest share."""
        return EffectiveClusters(
            count=min(self.count, other.count),
            effective=min(self.effective, other.effective),
            df_count=min(self.df_count, other.df_count),
            largest_share=max(self.largest_share, other.largest_share),
            inflation=max(self.inflation, other.inflation),
            within_p=float(np.nanmin([self.within_p, other.within_p]))
            if np.isfinite(self.within_p) or np.isfinite(other.within_p)
            else float("nan"),
        )


def rounded_clusters(count: float) -> int:
    """``floor(count + 0.5)``; Python's ``round`` would round half to even.

    Parameters
    ----------
    count : float
        An effective number of clusters.

    Returns
    -------
    int
        The rounded count, ``-1`` for a count that is not finite.
    """
    value = float(count)
    if not np.isfinite(value):
        return -1
    return int(np.floor(value + 0.5))


def _kish(values: FloatArray) -> float:
    """``(sum g)^2 / sum g^2`` over the positive entries; ``nan`` with none."""
    positive = values[values > 0.0]
    if positive.size == 0:
        return float("nan")
    return float(positive.sum() ** 2 / np.sum(positive**2))


def _satterthwaite_count(gamma: FloatArray, shares: FloatArray, scale: FloatArray) -> float:
    r"""The Bell-McCaffrey df of :math:`\sum_g a_g \tilde S_g^2` in closed form.

    ``gamma`` holds the working variances of the cluster totals, ``shares`` the centring
    shares and ``scale`` the per-cluster weights :math:`a_g` of the variance. The moments are
    those of the re-centred totals :math:`S_g - s_g \sum_h S_h` under independent normal
    totals: :math:`E = \sum_g a_g B_{gg}` and :math:`F = \sum_{g,h} a_g a_h B_{gh}^2`, with
    :math:`B_{gh} = \delta_{gh}\gamma_g - s_h\gamma_g - s_g\gamma_h + V s_g s_h`, in
    :math:`O(J)`. At equal shares and equal ``gamma`` the result is exactly :math:`J - 1`.
    """
    total = float(gamma.sum())
    cross = -2.0 * shares * gamma + total * shares * shares
    first = float(np.sum(scale * (gamma + cross)))
    sav = float(np.sum(scale * shares * gamma))
    sas2 = float(np.sum(scale * shares * shares))
    sav2 = float(np.sum(scale * gamma * gamma))
    second = (
        float(np.sum(scale * scale * (gamma * gamma + 2.0 * gamma * cross)))
        + 2.0 * sav2 * sas2
        + total * total * sas2**2
        + 2.0 * sav**2
        - 4.0 * total * sav * sas2
    )
    if not second > 0.0:
        return float("nan")
    return first * first / second


def _curve_icc(curve: FloatArray, codes: IntArray, rows: FloatArray) -> float:
    """The one-way ANOVA intraclass correlation of the curve, truncated at 0."""
    n_clusters = rows.size
    n = float(rows.sum())
    if n_clusters < 2 or n - n_clusters < 1:
        return 0.0
    totals = np.bincount(codes, weights=curve, minlength=n_clusters)
    grand = float(curve.mean())
    between = float(np.sum(rows * (totals / rows - grand) ** 2)) / (n_clusters - 1)
    within = float(np.sum(curve**2) - np.sum(totals**2 / rows)) / (n - n_clusters)
    size = (n - float(np.sum(rows**2)) / n) / (n_clusters - 1)
    denominator = between + (size - 1.0) * within
    if not denominator > 0.0:
        return 0.0
    return float(max(0.0, (between - within) / denominator))


def _arm_count(arm: BoolArray, weights: FloatArray, codes: IntArray, rows: FloatArray) -> float:
    """The debiased Kish count of one arm's cluster masses (the Welch bound as a count).

    Each cluster's squared arm mass loses the part a Bernoulli draw of the arm inside the
    cluster would add, so a design whose rows take the arm independently of the cluster reads
    about the cluster count.
    """
    n_clusters = rows.size
    mass = np.bincount(codes, weights=weights * arm, minlength=n_clusters)
    count = np.bincount(codes, weights=arm.astype(float), minlength=n_clusters)
    squares = mass**2
    with np.errstate(divide="ignore", invalid="ignore"):
        correction = np.where(
            rows > 1,
            count * (rows - count) / np.maximum(rows - 1, 1) * (mass / np.maximum(count, 1)) ** 2,
            0.0,
        )
    squares = squares - correction
    if not float(squares.sum()) > 0.0:
        return float("inf")
    return float(mass.sum() ** 2 / squares.sum())


def arms_vary_by_cluster(arms: Sequence[BoolArray], codes: IntArray, rows: FloatArray) -> bool:
    """Whether treatment assignment varies by cluster, the gate of the arm count.

    True when fewer than two clusters hold two or more rows (no test is possible), or when a
    chi-square test of equal arm shares over those clusters rejects at
    :data:`ARM_TEST_LEVEL`. Arms that partition the rows take one test on the ``J x L`` table
    of arm shares; overlapping indicators (a regimen's follow indicator at each node) are tested
    one at a time, and any rejection fires the gate.
    """
    from scipy import stats

    n_clusters = rows.size
    multi = rows >= 2
    if int(multi.sum()) < 2:
        return True
    stacked = np.column_stack([np.asarray(arm, dtype=float) for arm in arms])
    partition = bool(np.all(stacked.sum(axis=1) == 1.0))
    tables = [stacked] if partition else [np.column_stack([col, 1.0 - col]) for col in stacked.T]
    sizes = rows[multi].astype(float)
    for table in tables:
        counts = np.column_stack(
            [np.bincount(codes, weights=col, minlength=n_clusters)[multi] for col in table.T]
        )
        share = counts.sum(axis=0) / sizes.sum()
        keep = share > 0.0
        if int(keep.sum()) < 2:
            continue
        expected = sizes[:, None] * share[None, keep]
        statistic = float(np.sum((counts[:, keep] - expected) ** 2 / expected))
        degrees = (int(multi.sum()) - 1) * (int(keep.sum()) - 1)
        if float(stats.chi2.sf(statistic, degrees)) < ARM_TEST_LEVEL:
            return True
    return False


def _within_test(
    sums: FloatArray, squares: FloatArray, shares: FloatArray, rows: FloatArray
) -> float:
    r"""The p-value of the within-cluster correlation test of the curve.

    Over the clusters of two or more rows, :math:`T = \sum_g \tilde S_g^2` against
    :math:`\sum_g e_g \chi^2_1` with :math:`e_g = Q_g (1 - 2 s_g) + s_g^2 \sum_h Q_h`, the
    expectation of :math:`\tilde S_g^2` under independent rows (:math:`Q_g` the cluster's
    sum of squared curve values), referred by Satterthwaite to :math:`c\,\chi^2_\nu`.
    Singletons carry no information on within-cluster correlation and do not enter. With no
    cluster of two or more rows the test cannot reject: 1.
    """
    from scipy import stats

    multi = rows >= 2
    expected = (squares * (1.0 - 2.0 * shares) + shares * shares * squares.sum())[multi]
    statistic = float(np.sum(sums[multi] ** 2))
    if not multi.any() or not float(expected.sum()) > 0.0:
        return 1.0
    scale = float(np.sum(expected**2) / expected.sum())
    degrees = float(expected.sum() ** 2 / np.sum(expected**2))
    return float(stats.chi2.sf(statistic / scale, degrees))


def _snap(count: float, ceiling: float) -> float:
    """``min(count, ceiling)``, with a count within rounding of the ceiling read as it.

    At equal masses every count is exactly the cluster count in exact arithmetic; summing in
    floating point leaves it a few units in the last place short, which would move
    ``floor(K + 0.5)`` and the df off the equal-mass values.
    """
    if not np.isfinite(count) or count >= ceiling * (1.0 - 1e-9):
        return ceiling
    return float(count)


def _integral(count: float) -> float:
    """``count``, read as the nearest whole number when it is within rounding of one."""
    nearest = float(np.round(count)) if np.isfinite(count) else count
    if np.isfinite(count) and abs(count - nearest) <= 1e-9 * max(1.0, abs(count)):
        return nearest
    return float(count)


def _effective_on(
    codes: IntArray,
    weights: FloatArray,
    centring: FloatArray,
    curve: FloatArray | None,
    arms: Sequence[BoolArray] | None,
) -> EffectiveClusters:
    """:func:`effective_clusters` on rows already restricted to positive weight mass."""
    n_clusters = int(codes.max()) + 1
    rows = np.bincount(codes, minlength=n_clusters).astype(float)
    mass = np.bincount(codes, weights=weights, minlength=n_clusters)
    squares_w = np.bincount(codes, weights=weights * weights, minlength=n_clusters)
    centring_mass = np.bincount(codes, weights=centring, minlength=n_clusters)
    total = float(centring_mass.sum())
    shares = centring_mass / total if total > 0.0 else np.full(n_clusters, 1.0 / n_clusters)
    largest = float(shares.max())
    effective = _snap(_kish(squares_w), float(n_clusters))
    if arms and arms_vary_by_cluster(arms, codes, rows):
        effective = min(effective, *(_arm_count(arm, weights, codes, rows) for arm in arms))
    leverage_ok = bool(np.all(shares < 1.0 - 1e-12))
    if leverage_ok and n_clusters >= 2:
        variance_shares = squares_w / squares_w.sum()
        inflation = float(
            np.sqrt(
                (n_clusters - 1)
                / n_clusters
                * np.sum(
                    (variance_shares * (1.0 - 2.0 * shares) + shares * shares) / (1.0 - shares) ** 2
                )
            )
        )
    else:
        inflation = float("inf")
    if not np.isfinite(effective) or n_clusters < 2:
        effective = float(min(n_clusters, 1))
    df_count = effective
    within_p = float("nan")
    if curve is not None and n_clusters >= 2:
        sums = np.bincount(codes, weights=curve, minlength=n_clusters)
        sums = sums - shares * sums.sum()
        squares = np.bincount(codes, weights=curve * curve, minlength=n_clusters)
        within_p = _within_test(sums, squares, shares, rows)
        if within_p < WITHIN_TEST_LEVEL and leverage_ok:
            rho = _curve_icc(curve, codes, rows)
            gamma = squares_w + rho * (mass**2 - squares_w)
            scale = (n_clusters - 1) / n_clusters / (1.0 - shares) ** 2
            correlated = _satterthwaite_count(gamma, shares, scale) + 1.0
            if np.isfinite(correlated):
                df_count = _snap(correlated, effective)
    return EffectiveClusters(
        count=n_clusters,
        effective=_integral(effective),
        df_count=_integral(df_count),
        largest_share=largest,
        inflation=_integral(inflation),
        within_p=within_p,
    )


def effective_clusters(
    cluster: IntArray,
    *,
    weights: FloatArray | None = None,
    rows: BoolArray | None = None,
    strata: IntArray | None = None,
    centring: FloatArray | None = None,
    curve: FloatArray | None = None,
    arms: Sequence[BoolArray] | None = None,
) -> EffectiveClusters:
    r"""The effective number of clusters one clustered estimate reads.

    Over the clusters with positive weight mass among ``rows``:

    - :math:`K` is :math:`G^*(0) = (\sum_g q_g)^2 / \sum_g q_g^2` with
      :math:`q_g = \sum_{i \in g} w_i^2` (Carter, Schnepel and Steigerwald (2017), eq. 5 with
      the within-cluster correlation set to 0), the Satterthwaite df of the cluster-robust
      variance under independent rows whose variance is proportional to :math:`w_i^2`. Where
      treatment assignment varies by cluster (a chi-square test of equal arm shares over the
      clusters of two or more rows rejects at :data:`ARM_TEST_LEVEL`, or fewer than two such
      clusters exist), :math:`K` is at most each arm's debiased Kish count of its cluster
      masses, the Welch bound :math:`\min(J_1, J_0)` as a count. Design only.
    - :math:`I` is the delete-one-cluster variance's expectation relative to the truth under
      that working model, square-rooted:
      :math:`I^2 = \frac{J-1}{J}\sum_g (t_g (1 - 2 s_g) + s_g^2)/(1 - s_g)^2`, with
      :math:`t_g` the cluster's share of :math:`\sum w^2` and :math:`s_g` its share of the
      centring mass. 1 at equal masses.
    - :math:`K_{df}` is :math:`\min(K, K_\rho)` where the within-cluster test of ``curve``
      rejects at :data:`WITHIN_TEST_LEVEL`, else :math:`K`. :math:`K_\rho` is the
      Bell-McCaffrey df of the variance plus one under Imbens and Kolesar's random-effects
      working model, :math:`\gamma_g = q_g + \hat\rho (m_g^2 - q_g)` with :math:`m_g` the
      cluster's weight mass and :math:`\hat\rho` the curve's one-way ANOVA ICC truncated at 0.

    With ``strata`` the result is the conservative reading over the whole fit and each
    stratum, as :func:`fewest_clusters` takes the fewest: each count's minimum and the largest
    inflation.

    Parameters
    ----------
    cluster : ndarray of int
        The cluster label of each row.
    weights : ndarray of float or None, default=None
        The observation weight of each row. ``None`` reads one per row.
    rows : ndarray of bool or None, default=None
        The rows the estimate reads, such as one baseline stratum. ``None`` reads all.
    strata : ndarray of int or None, default=None
        The baseline stratum code of each row, or ``None`` for a fit without strata.
    centring : ndarray of float or None, default=None
        The centring mass of each row: the weights, the treated weights for the ATT, the
        reference arm's weights for the ATC. ``None`` reads the weights.
    curve : ndarray of float or None, default=None
        The estimate's influence curve, which only :attr:`EffectiveClusters.df_count` and
        :attr:`EffectiveClusters.within_p` read. ``None`` reads the design alone.
    arms : sequence of ndarray of bool or None, default=None
        The arm indicators of the estimate's family: each treatment level, or a regimen's
        follow indicator at each node. ``None`` reads no arms (continuous exposures and
        working-model coefficients).

    Returns
    -------
    EffectiveClusters
        The counts, the largest share, the inflation and the test's p-value.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import effective_clusters
    >>> equal = effective_clusters(np.repeat(np.arange(20), 5))
    >>> equal.count, equal.effective, equal.inflation
    (20, 20.0, 1.0)
    >>> giant = effective_clusters(np.concatenate([np.zeros(1000, int), np.arange(1, 1001)]))
    >>> round(giant.effective, 1), giant.rounded
    (4.0, 4)
    """
    labels = np.asarray(cluster).reshape(-1)
    n = labels.size
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    c = w if centring is None else np.asarray(centring, dtype=float).reshape(-1)
    keep = w > 0.0
    if rows is not None:
        keep = keep & np.asarray(rows, dtype=bool).reshape(-1)
    arm_list = None if arms is None else [np.asarray(arm, dtype=bool).reshape(-1) for arm in arms]
    ic = None if curve is None else np.asarray(curve, dtype=float).reshape(-1)

    def on(selected: BoolArray) -> EffectiveClusters:
        if not selected.any():
            return EffectiveClusters(0, 0.0, 0.0, 1.0, float("inf"), float("nan"))
        _, codes = np.unique(labels[selected], return_inverse=True)
        return _effective_on(
            codes.reshape(-1).astype(np.int64),
            w[selected],
            c[selected],
            None if ic is None else ic[selected],
            None if arm_list is None else [arm[selected] for arm in arm_list],
        )

    result = on(keep)
    if strata is not None:
        levels = np.asarray(strata).reshape(-1)
        for level in np.unique(levels):
            result = result.combine(on(keep & (levels == level)))
    return result


def clusters_text(
    cluster: IntArray,
    weights: FloatArray | None = None,
    strata: IntArray | None = None,
    arms: Sequence[BoolArray] | None = None,
) -> str:
    """The positive-mass cluster count a summary prints, with the effective count when it differs.

    Parameters
    ----------
    cluster : ndarray of int
        The cluster label of each row.
    weights : ndarray of float or None, default=None
        The observation weight of each row.
    strata : ndarray of int or None, default=None
        The baseline stratum code of each row; the fewest over the strata is printed.
    arms : sequence of ndarray of bool or None, default=None
        The arm indicators the effective count reads (:func:`effective_clusters`).

    Returns
    -------
    str
        ``"J"``, or ``"J (effective K)"`` with ``K`` to one decimal when the masses differ.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import clusters_text
    >>> clusters_text(np.repeat(np.arange(12), 3))
    '12'
    >>> clusters_text(np.concatenate([np.zeros(30, int), np.arange(1, 31)]))
    '31 (effective 3.9)'
    """
    count = fewest_clusters(cluster, strata, weights)
    effective = effective_clusters(cluster, weights=weights, strata=strata, arms=arms)
    if effective.effective >= count:
        return str(count)
    return f"{count} (effective {effective.effective:.1f})"


def cluster_inference_status(
    effective: EffectiveClusters | None,
    *,
    minimum: int | None = None,
) -> InferenceStatus:
    r"""The inference status an estimate's effective cluster count determines.

    ``"no_cluster_variance_plugin"`` when :math:`K`, the effective number of clusters
    (:func:`effective_clusters`), is below
    :data:`~cleverly._inference_status.MINIMUM_T_REFERENCE_CLUSTERS`. ``"few_cluster_plugin"``
    when ``floor(K + 0.5)`` is below the fit's interval floor, ``minimum``, or when the
    dominance condition fails (the inflation :math:`I` above :data:`DOMINANCE_INFLATION`):
    the fit shows a labelled interval on the t reference of :func:`cluster_reference_df`.
    Otherwise ``"influence_curve"``. The floors were measured on counts at equal cluster
    sizes, where :math:`K = J`; comparing ``floor(K + 0.5)`` with them is a convention. The
    status never reads the curve's own correlation test: :math:`K` and :math:`I` are design
    quantities, so a label cannot select the draws whose variance happens to be small.

    A fold-evaluated ``TMLE`` also takes ``"few_cluster_plugin"`` when
    :func:`smallest_training_clusters` is below
    :data:`~cleverly._inference_status.MINIMUM_FOLD_TRAINING_CLUSTERS`, which the estimator
    checks once its folds exist.

    Parameters
    ----------
    effective : EffectiveClusters or None
        The estimate's effective cluster counts, the conservative reading over its strata, or
        ``None`` for an unclustered fit.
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
    >>> from cleverly.inference.cluster import cluster_inference_status, effective_clusters
    >>> cluster_inference_status(effective_clusters(np.repeat(np.arange(10), 3)))
    'influence_curve'
    >>> cluster_inference_status(effective_clusters(np.repeat(np.arange(9), 3)))
    'few_cluster_plugin'
    >>> cluster_inference_status(effective_clusters(np.repeat(np.arange(9), 3)), minimum=6)
    'influence_curve'
    >>> cluster_inference_status(effective_clusters(np.repeat(np.arange(2), 3)))
    'no_cluster_variance_plugin'
    >>> giant = np.concatenate([np.zeros(400, int), np.arange(1, 601)])
    >>> cluster_inference_status(effective_clusters(giant))
    'few_cluster_plugin'
    """
    if effective is None:
        return "influence_curve"
    floor = DEFAULT_POINT_INTERVAL_CLUSTERS if minimum is None else minimum
    if not effective.effective >= MINIMUM_T_REFERENCE_CLUSTERS:
        return "no_cluster_variance_plugin"
    if effective.rounded < floor or effective.concentrated:
        return "few_cluster_plugin"
    return "influence_curve"


def unmeasured_estimand_status(
    status: InferenceStatus,
    effective: EffectiveClusters | None,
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
    ``floor(K + 0.5)`` of the estimate's effective cluster count (:func:`effective_clusters`)
    is below that floor, or its dominance condition fails, such an estimate takes ``below``, a
    parameter status that shows its interval under the experimental label. Any other fit
    status stands: a labelled or withheld fit status already says more. An estimate whose own
    count is below three, where the fit's is not (a longitudinal estimate whose regimens'
    follow indicators vary by cluster), takes the withheld
    :func:`cluster_inference_status`. At or above the floor this returns ``status`` unchanged.

    Parameters
    ----------
    status : str
        The fit's status, read at its family's floor.
    effective : EffectiveClusters or None
        The estimate's effective cluster counts, or ``None`` for an unclustered fit.
    longitudinal : bool, default False
        Whether the fit is longitudinal, which picks the default floor.
    floor : int or None, default None
        The estimate's floor (:func:`~cleverly._inference_status.estimand_interval_floor`).
        ``None`` reads the default floor of the fit's kind.
    below : str, default "few_cluster_estimand_plugin"
        The parameter status below ``floor``: ``"few_cluster_estimand_plugin"`` for a measured
        estimate, ``"unmeasured_estimand_plugin"`` for one no study gives a floor below 40.

    Returns
    -------
    str
        One of :data:`~cleverly.inference.influence.InferenceStatus`.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import effective_clusters, unmeasured_estimand_status
    >>> unmeasured_estimand_status(
    ...     "influence_curve", effective_clusters(np.repeat(np.arange(8), 3))
    ... )
    'few_cluster_estimand_plugin'
    >>> unmeasured_estimand_status(
    ...     "influence_curve", effective_clusters(np.repeat(np.arange(10), 3))
    ... )
    'influence_curve'
    >>> unmeasured_estimand_status(
    ...     "few_cluster_plugin", effective_clusters(np.repeat(np.arange(5), 3))
    ... )
    'few_cluster_plugin'
    """
    if effective is None or status != "influence_curve":
        return status
    if floor is None:
        floor = (
            DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS
            if longitudinal
            else DEFAULT_POINT_INTERVAL_CLUSTERS
        )
    default = cluster_inference_status(effective, minimum=floor)
    if default == "few_cluster_plugin":
        return below
    return status if default == "influence_curve" else default


#: Which clusters a :class:`SampledClusters` count reads: every cluster of the estimate's rows,
#: those with a row in its one arm, those with a row in the smallest of its arms, or those with
#: a row that follows its regimen at every node.
ClusterGroup = Literal["all", "arm", "smallest_arm", "regimen"]


@dataclass(frozen=True)
class SampledClusters:
    """How many sampled clusters could have shown a kind of cluster to one estimate (X238).

    Parameters
    ----------
    count : int
        The clusters counted (:func:`sampled_clusters`).
    group : {"all", "arm", "smallest_arm", "regimen"}
        Which clusters they are. ``"all"`` whenever the arms leave no cluster out.
    """

    count: int
    group: ClusterGroup = "all"


def sampled_clusters(
    cluster: IntArray,
    *,
    weights: FloatArray | None = None,
    rows: BoolArray | None = None,
    arms: Sequence[BoolArray] = (),
    group: ClusterGroup = "all",
) -> SampledClusters:
    """The clusters that could have shown a kind of cluster to one estimate.

    A kind of cluster that responds to treatment shows only in clusters that hold rows of the
    arm. The count is therefore the smallest, over ``arms``, number of clusters with positive
    weight mass and at least one row in the arm, among ``rows``. It is a design count beside
    :func:`effective_clusters`, and no status, reference or interval reads it.

    Parameters
    ----------
    cluster : ndarray of int
        The cluster label of each row.
    weights : ndarray of float or None, default=None
        The observation weight of each row. ``None`` reads one per row.
    rows : ndarray of bool or None, default=None
        The rows the estimate reads, such as one baseline stratum. ``None`` reads all.
    arms : sequence of ndarray of bool, default=()
        The arm indicators the estimate reads. Empty for an estimate with no arms by design,
        such as a continuous exposure's, which counts every cluster.
    group : {"all", "arm", "smallest_arm", "regimen"}, default="all"
        What ``arms`` are, recorded when they leave a cluster out.

    Returns
    -------
    SampledClusters
        The count and the clusters it reads.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import sampled_clusters
    >>> cluster = np.repeat(np.arange(10), 4)
    >>> treated = cluster < 3
    >>> sampled_clusters(cluster)
    SampledClusters(count=10, group='all')
    >>> sampled_clusters(cluster, arms=[treated, ~treated], group="smallest_arm")
    SampledClusters(count=3, group='smallest_arm')
    """
    labels = np.asarray(cluster).reshape(-1)
    keep = np.ones(labels.size, dtype=bool)
    if weights is not None:
        keep &= np.asarray(weights, dtype=float).reshape(-1) > 0.0
    if rows is not None:
        keep &= np.asarray(rows, dtype=bool).reshape(-1)
    total = int(np.unique(labels[keep]).size)
    counts = [
        int(np.unique(labels[keep & np.asarray(arm, dtype=bool).reshape(-1)]).size) for arm in arms
    ]
    fewest = min(counts, default=total)
    return SampledClusters(fewest, group) if fewest < total else SampledClusters(total)


def absent_cluster_share(n_clusters: int, level: float = 0.05) -> float:
    r"""The largest share a kind of cluster can have and be absent from ``level`` of samples.

    :math:`p^* = 1 - \ell^{1/J}` solves :math:`(1 - p)^J = \ell`, the chance that ``J``
    independent clusters hold none of a kind with share :math:`p` of the clusters. It is not a
    safe limit: a more common kind can still be drawn too few times for the interval to cover.

    Parameters
    ----------
    n_clusters : int
        The sampled clusters :math:`J` (:func:`sampled_clusters`).
    level : float, default=0.05
        The share :math:`\ell` of samples that hold no cluster of the kind.

    Returns
    -------
    float
        The share of the population's clusters.

    Raises
    ------
    ValueError
        When ``n_clusters`` is below 1 or ``level`` is outside (0, 1).

    Examples
    --------
    >>> from cleverly.inference.cluster import absent_cluster_share
    >>> round(absent_cluster_share(26), 3)
    0.109
    """
    if not n_clusters >= 1:
        raise ValueError(f"n_clusters must be at least 1; got {n_clusters!r}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be inside (0, 1); got {level!r}")
    return float(-np.expm1(np.log(level) / n_clusters))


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
    :math:`w_i` the fit's row weights. It does not order the variance of the inverse-probability
    weights. It is a condition for reading a floor, not evidence that coverage carries over. It
    reads the data and the declared regimen only, never a learner (X54 (l), plan 1.2 items 2 and
    3). For a learned rule the probabilities are the indicator of the rule the fit realized.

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


def cluster_reference_df(effective: EffectiveClusters) -> float | None:
    r"""The degrees of freedom of the Student t reference of one clustered estimate.

    :math:`\max(K_{df} - 2, 1)` when ``floor(K + 0.5)`` or ``floor(K_df + 0.5)`` is below
    :data:`~cleverly._inference_status.FEW_CLUSTER_THRESHOLD`, and ``None``, the normal
    reference, when both reach it (:func:`effective_clusters` gives both counts). At equal
    cluster masses :math:`K_{df} = K = J` whatever the curve, and this is Nugent et al.
    (2024), Section 2.2's :math:`J - 2`. Reading a count as a Satterthwaite df plus one and
    the reference as that df minus one is a convention carried from :math:`J - 2`; the floor
    of 1 is another. A df in :math:`[1, 2)` gives a heavy-tailed t: it arises where one
    dominant cluster carries a correlated curve, and the interval is wide for that reason.
    Only an estimate that shows an interval reads it, and below
    :data:`~cleverly._inference_status.MINIMUM_T_REFERENCE_CLUSTERS` effective clusters its
    own status withholds first
    (:func:`~cleverly.inference.influence.restamp_cluster_reference` reads each estimate's own
    count), so a count below three raises.

    Parameters
    ----------
    effective : EffectiveClusters
        The estimate's effective cluster counts, read with its curve.

    Returns
    -------
    float or None
        The degrees of freedom, an ``int`` when integral, or ``None`` for the normal
        reference.

    Raises
    ------
    ValueError
        When :math:`K` is below
        :data:`~cleverly._inference_status.MINIMUM_T_REFERENCE_CLUSTERS`.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import cluster_reference_df, effective_clusters
    >>> cluster_reference_df(effective_clusters(np.repeat(np.arange(12), 3)))
    10
    >>> cluster_reference_df(effective_clusters(np.repeat(np.arange(40), 3))) is None
    True
    """
    if effective.rounded >= FEW_CLUSTER_THRESHOLD and effective.rounded_df >= FEW_CLUSTER_THRESHOLD:
        return None
    if not effective.effective >= MINIMUM_T_REFERENCE_CLUSTERS:
        raise ValueError(
            f"a Student t reference needs at least {MINIMUM_T_REFERENCE_CLUSTERS} effective "
            f"clusters; these rows hold {effective.effective:.1f}. Only an estimate whose status "
            "shows an interval reads the reference"
        )
    return _df_value(max(effective.df_count - 2.0, 1.0))


def deciding_clusters_df(shares: FloatArray) -> float:
    r"""The degrees of freedom of a clustered variance that a few clusters can decide.

    Cluster :math:`g` holds the share :math:`p_g` of the working variance of one estimate. When
    one direction decides the estimate, its fitted total is :math:`u_g - p_g \sum_h u_h` with
    :math:`\operatorname{Var}(u_g) = p_g`, and the leverage correction divides it by
    :math:`\sqrt{1 - p_g}`. The variance estimate is then the sum of the squared corrected
    totals. Under normal totals its mean is 1 and its variance is :math:`2 / d`, with

    .. math::

        d = \Bigl(\sum_g p_g^2 + \sum_{g \ne h} c_g c_h\Bigr)^{-1},
        \qquad c_g = \frac{p_g^2}{1 - p_g},

    so :math:`d` is the degrees of freedom of the scaled chi-square with the same two moments,
    the Bell-McCaffrey match. :math:`K` equal shares give :math:`K - 1`, and two clusters give 1
    at any split. :math:`d + 1` is the number of clusters that decide the estimate. When several
    directions decide it, or unequal weights make the pull of a cluster on the estimate differ from
    its share :math:`p_g`, :math:`d` is an approximation.

    Parameters
    ----------
    shares : ndarray
        The working variance of each cluster, finite and on any scale. A cluster at 0 is not
        counted.

    Returns
    -------
    float
        The degrees of freedom: ``inf`` when no cluster has a positive share, and 0 for a
        single cluster.

    Raises
    ------
    ValueError
        If a share is not finite.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.cluster import deciding_clusters_df
    >>> deciding_clusters_df(np.ones(6))
    5.0
    >>> deciding_clusters_df(np.array([0.9, 0.1]))
    1.0
    """
    values = np.asarray(shares, dtype=float).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("shares must be finite")
    values = np.sort(values[values > 0.0])
    if values.size == 0:
        return float("inf")
    if values.size == 1:
        return 0.0
    rest = float(values[:-1].sum())
    p = values / (rest + values[-1])
    # The largest share's complement is summed, because 1 - p cancels when p is near 1. The
    # same share's cross terms are kept apart from the others' for the same reason.
    complement = 1.0 - p
    complement[-1] = rest / (rest + values[-1])
    c = p * p / complement
    others = c[:-1]
    total = float(others.sum())
    cross = 2.0 * float(c[-1]) * total + float(np.sum(others * (total - others)))
    return _integral(1.0 / (float(np.sum(p * p)) + cross))


def _df_value(df: float) -> float:
    """``df`` as an ``int`` when it is integral, so an equal-mass count prints as before."""
    value = float(df)
    return int(value) if value.is_integer() else value


def fold_evaluated_reference_df(
    cluster: IntArray,
    validation_folds: int,
    weights: FloatArray | None = None,
    rows: BoolArray | None = None,
    effective: EffectiveClusters | None = None,
) -> float:
    r"""The degrees of freedom of the Student t reference of one fold-evaluated estimate.

    :math:`J - V`, where :math:`J` counts the clusters with positive weight mass among
    ``rows`` and :math:`V` is the number of validation folds, at every cluster count. The
    fold-evaluated variance of :func:`cross_validated_variance` centres the cluster totals
    inside each fold, so it pools :math:`J_v - 1` degrees of freedom from each fold. Under
    the normal one-way model with equal folds the studentised estimate is exactly
    :math:`t_{J - V}`; otherwise the count is an approximation. With :math:`V` fixed,
    :math:`t_{J - V}` tends to the normal as :math:`J` grows, so the rule needs no cutoff.
    With ``effective``, the reference also reads the effective counts: it is
    :math:`\min(J - V, \max(K_{df} - 2, 1))` when ``floor(K + 0.5)`` or
    ``floor(K_df + 0.5)`` is below 40. At equal masses that is :math:`J - V`.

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
    effective : EffectiveClusters or None, default None
        The estimate's effective cluster counts (:func:`effective_clusters`). ``None`` reads
        the structural count alone.

    Returns
    -------
    float
        The degrees of freedom.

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
    if effective is not None and (
        effective.rounded < FEW_CLUSTER_THRESHOLD or effective.rounded_df < FEW_CLUSTER_THRESHOLD
    ):
        return _df_value(min(df, max(effective.df_count - 2.0, 1.0)))
    return df
