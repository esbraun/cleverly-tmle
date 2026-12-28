"""What a working model's evaluated arrays say about its few-cluster floor (X339).

A few-cluster floor holds for a working model like the ones its study ran: equal projection
weights, terms that vary within clusters, and coefficients that enough of the clusters decide.
:class:`~cleverly.TMLE`, :class:`~cleverly.DRTMLE` and :class:`~cleverly.LTMLE` ask these
questions of the same functions. Each reads arrays, because the point and longitudinal containers
differ, and none reads an outcome or a learner.
"""

from __future__ import annotations

from typing import Final

import numpy as np

__all__ = ["between_cluster_direction", "cells_read", "cluster_shares", "equal_weights"]

#: The relative size below which a variance share, a spread or a loading is rounding error.
_FLAT: Final[float] = 1e-9
#: The relative singular value below which a direction of the terms is a copy of the others. The
#: fits accept a Gram matrix with a condition number of up to 1e10, so a real direction can have a
#: relative size of 1e-5 within one cell. Between cells nothing bounds it.
_COPY: Final[float] = 1e-8


def equal_weights(weights: np.ndarray, rows: np.ndarray) -> bool:
    """Whether a working model gives every cell of the counted rows the same projection weight.

    Parameters
    ----------
    weights : ndarray
        ``(n, cells)``, the evaluated projection weights.
    rows : ndarray of bool
        ``(n,)``, the rows that count: those of positive observation weight.

    Returns
    -------
    bool
        ``True`` when the weights agree to a relative 1e-12, which allows for rounding only.
    """
    counted = np.asarray(weights, dtype=float)[rows]
    return bool(np.allclose(counted, counted.flat[0], rtol=1e-12, atol=0.0))


def between_cluster_direction(
    values: np.ndarray, cluster: np.ndarray | None, observation_weights: np.ndarray
) -> bool:
    """Whether some combination of the columns varies only between clusters.

    Such a combination, like a site's size, has one value per cluster, so what a model learns
    from it comes from as many points as there are clusters. The floor studies' covariates vary
    within clusters. A little variation within one cluster is enough to pass: no study gives a
    larger threshold.

    Parameters
    ----------
    values : ndarray
        ``(n, columns)``, the terms of a working model in one cell, or of several cells side by
        side, which also finds a difference between cells that varies only between clusters.
    cluster : ndarray or None
        ``(n,)`` cluster labels, or ``None`` for rows without clusters.
    observation_weights : ndarray
        ``(n,)``. Rows of weight zero do not count.

    Returns
    -------
    bool
        ``True`` when the columns span fewer directions within clusters than over the rows. A
        constant column and an exact copy of another column are no direction.
    """
    if cluster is None:
        return False
    rows = np.asarray(observation_weights, dtype=float) > 0
    codes = np.unique(np.asarray(cluster)[rows], return_inverse=True)[1]
    counted = np.asarray(values, dtype=float)[rows]
    # One row comes off first: the mean of a shifted column rounds at the size of the shift.
    centred = counted - counted[0]
    centred = centred - centred.mean(axis=0)
    spread = np.sqrt(np.mean(centred**2, axis=0))
    varies = spread > _FLAT * np.abs(counted).max(axis=0)
    if not varies.any():
        return False
    # Singular values, not the eigenvalues of the cross-product, which lose a direction whose
    # relative size is below the square root of the rounding error.
    basis, sizes, _ = np.linalg.svd(centred[:, varies] / spread[varies], full_matrices=False)
    basis = basis[:, sizes > _COPY * sizes[0]]
    sums = np.stack([np.bincount(codes, weights=column) for column in basis.T], axis=1)
    within = basis - (sums / np.bincount(codes)[:, None])[codes]
    # The least share of a direction's variance that lies within clusters.
    return bool(np.linalg.svd(within, compute_uv=False)[-1] ** 2 < _FLAT)


def _loadings(
    design: np.ndarray, weights: np.ndarray, observation_weights: np.ndarray
) -> np.ndarray:
    """The ``(n, cells, terms)`` weight of each row and cell in each least-squares coefficient.

    A least-squares coefficient is a sum over cells and rows of the cell's mean times
    :math:`(X^\\top W X)^{-1} w_{c,i} x_{c,i}`. Each column is scaled to a largest entry of one over
    the rows that count, which changes no comparison inside a coefficient.
    """
    observation = np.asarray(observation_weights, dtype=float)
    design = np.where(observation[:, None, None] > 0, np.asarray(design, dtype=float), 0.0)
    design = design / np.maximum(np.abs(design).max(axis=(0, 1)), np.finfo(float).tiny)
    weights = observation[:, None] * np.asarray(weights, float)
    gram = np.einsum("ic,icp,icq->pq", weights, design, design, optimize=True)
    return np.asarray(weights[:, :, None] * (design @ np.linalg.pinv(gram)), dtype=float)


def cells_read(
    design: np.ndarray, weights: np.ndarray, observation_weights: np.ndarray
) -> np.ndarray:
    """The cells of a working model that each coefficient reads.

    Parameters
    ----------
    design : ndarray
        ``(n, cells, terms)``, the evaluated working model.
    weights : ndarray
        ``(n, cells)``, its projection weights.
    observation_weights : ndarray
        ``(n,)``.

    Returns
    -------
    ndarray of bool
        ``(cells, terms)``. A cell whose every weight (:func:`_loadings`) is zero does not move the
        coefficient.
    """
    loads = np.abs(_loadings(design, weights, observation_weights)).max(axis=0)
    return np.asarray(loads > _FLAT * loads.max(axis=0), dtype=bool)


def cluster_shares(
    design: np.ndarray,
    weights: np.ndarray,
    cluster: np.ndarray | None,
    observation_weights: np.ndarray,
) -> np.ndarray:
    """The clusters that decide each coefficient, as a share of the observation weights' count.

    A cluster's part in a coefficient is the sum of its squared weights (:func:`_loadings`), and
    the effective number of the parts is :math:`(\\sum_g p_g)^2 / \\sum_g p_g^2`. The share divides
    it by the same count of the squared observation weights. That count is not the fit's
    ``effective_clusters``, which small arms can lower further. The intercept of an
    intercept-only model has a share of one. With unequal clusters a slope can spread over them
    more evenly than the rows do, and its share then exceeds one. The
    interaction of an arm with a subgroup that two of ten clusters hold reads about 0.2. For a log
    or logit link this is the share of the linear projection, a summary of the design.

    Parameters
    ----------
    design : ndarray
        ``(n, cells, terms)``, the evaluated working model.
    weights : ndarray
        ``(n, cells)``, its projection weights.
    cluster : ndarray or None
        ``(n,)`` cluster labels, or ``None`` for rows without clusters.
    observation_weights : ndarray
        ``(n,)``.

    Returns
    -------
    ndarray
        ``(terms,)``, all one without clusters.
    """
    loads = _loadings(design, weights, observation_weights)
    if cluster is None:
        return np.ones(loads.shape[2])
    codes = np.unique(np.asarray(cluster), return_inverse=True)[1]

    def count(parts: np.ndarray) -> float:
        by_cluster = np.bincount(codes, weights=parts)
        return float(by_cluster.sum() ** 2 / np.sum(by_cluster**2))

    fit = count(np.asarray(observation_weights, dtype=float) ** 2)
    return np.array([count(part) / fit for part in np.sum(loads**2, axis=1).T])
