r"""The replicate weight columns of ``replicate-weight-tmle`` (X2 S1), built as an agency would.

Test code: these functions write the columns a survey file ships, and the package reads them
through :class:`cleverly.ReplicateDesign`. Every builder takes the PSU code ``psu`` and the
stratum ``st`` of each row (:mod:`tests.studies.replicate_weight_laws`) and returns the
``(n, R)`` multipliers of the full-sample weight.

==============  =======================================================  ====================
type            construction                                             replicates
==============  =======================================================  ====================
BRR             columns 2..L+1 of ``scipy.linalg.hadamard(R)``; the       :math:`R = L + 1`
                first PSU of stratum :math:`h` doubled where             (16, 32, 64)
                :math:`H_{rh} = 1`, the second elsewhere
Fay             the same matrix, :math:`2 - \rho` and :math:`\rho`,      :math:`L + 1`
                :math:`\rho = 0.5`
JKn             delete one PSU, its stratum's others times               :math:`2L` (all PSUs)
                :math:`n_h/(n_h-1)`; rscales derived from ``strata=``
JK1             delete one PSU, every other times :math:`J/(J-1)`        :math:`J`
bootstrap       Rao-Wu: :math:`m_h = n_h - 1` PSUs per stratum with      200
                replacement, each times :math:`n_h/m_h` per draw
==============  =======================================================  ====================

:func:`post_stratify` scales weights to the population shares of declared classes (cell P,
Rao 1994 Sec. 3), and :func:`with_columns` writes ``weight * multiplier`` columns into a frame.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from scipy.linalg import hadamard

#: Fay's perturbation.
FAY_RHO: Final[float] = 0.5
#: The Rao-Wu bootstrap's replicate count.
BOOTSTRAP_REPLICATES: Final[int] = 200


def hadamard_size(strata: int) -> int:
    """:math:`R = L + 1`, which the cells take to be a power of two (16, 32, 64)."""
    size = strata + 1
    if size & (size - 1):
        raise ValueError(f"a BRR design of {strata} strata needs L + 1 a power of 2")
    return size


def _within(psu: np.ndarray, stratum: np.ndarray) -> np.ndarray:
    """Each row's PSU position within its stratum: 0, 1, ..."""
    out = np.empty(len(psu), dtype=int)
    for h in np.unique(stratum):
        rows = stratum == h
        out[rows] = np.unique(psu[rows], return_inverse=True)[1]
    return out


def brr(psu: np.ndarray, stratum: np.ndarray, *, low: float = 0.0) -> np.ndarray:
    """BRR (``low = 0``) or Fay (``low = rho``) multipliers of a two-PSU-per-stratum design."""
    strata = int(stratum.max()) + 1
    within = _within(psu, stratum)
    if within.max() != 1:
        raise ValueError("BRR needs exactly two PSUs per stratum")
    size = hadamard_size(strata)
    matrix = hadamard(size)[:, 1 : strata + 1]  # (R, L)
    first = (within == 0)[:, None]
    up = first == (matrix[:, stratum].T > 0)
    return np.where(up, 2.0 - low, low)


def fay(psu: np.ndarray, stratum: np.ndarray, rho: float = FAY_RHO) -> np.ndarray:
    """Fay's multipliers on the BRR matrix."""
    return brr(psu, stratum, low=rho)


def jkn(psu: np.ndarray, stratum: np.ndarray) -> np.ndarray:
    """One deletion per PSU; the other PSUs of its stratum times :math:`n_h/(n_h-1)`."""
    groups = np.unique(psu)
    out = np.ones((len(psu), len(groups)))
    for r, g in enumerate(groups):
        h = stratum[psu == g][0]
        same = stratum == h
        n_h = len(np.unique(psu[same]))
        out[same, r] = n_h / (n_h - 1.0)
        out[psu == g, r] = 0.0
    return out


def jkn_rscales(psu: np.ndarray, stratum: np.ndarray) -> tuple[float, ...]:
    """:math:`(n_h - 1)/n_h` for the stratum of each replicate's deleted PSU."""
    out = []
    for g in np.unique(psu):
        h = stratum[psu == g][0]
        n_h = len(np.unique(psu[stratum == h]))
        out.append((n_h - 1.0) / n_h)
    return tuple(out)


def jk1(psu: np.ndarray) -> np.ndarray:
    """One deletion per PSU; every other PSU times :math:`J/(J-1)`."""
    groups = np.unique(psu)
    j = len(groups)
    out = np.full((len(psu), j), j / (j - 1.0))
    for r, g in enumerate(groups):
        out[psu == g, r] = 0.0
    return out


def rao_wu(
    psu: np.ndarray,
    stratum: np.ndarray,
    seed: int,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> np.ndarray:
    """Rao-Wu bootstrap multipliers, :math:`m_h = n_h - 1`, from their own seed."""
    rng = np.random.default_rng(seed)
    groups = np.unique(psu)
    by_group = np.zeros((len(groups), replicates))
    group_stratum = np.array([stratum[psu == g][0] for g in groups])
    for h in np.unique(group_stratum):
        members = np.flatnonzero(group_stratum == h)
        n_h = len(members)
        m_h = n_h - 1
        draws = rng.integers(0, n_h, size=(replicates, m_h))
        counts = np.zeros((replicates, n_h))
        np.add.at(counts, (np.repeat(np.arange(replicates), m_h), draws.reshape(-1)), 1.0)
        by_group[members, :] = (counts * n_h / m_h).T
    index = np.searchsorted(groups, psu)
    return by_group[index, :]


def post_stratify(weights: np.ndarray, classes: np.ndarray, shares: Sequence[float]) -> np.ndarray:
    """``weights`` scaled within each class to ``share * total`` of their own total.

    Every class must hold weight; the recalibrated replicate of cell P applies this to each
    replicate's weights (Rao 1994 Sec. 3).
    """
    w = np.asarray(weights, dtype=float)
    total = w.sum()
    out = w.copy()
    for code, share in enumerate(shares):
        rows = classes == code
        mass = w[rows].sum()
        if mass <= 0.0:
            raise ValueError(f"post-stratification class {code} holds no weight")
        out[rows] = w[rows] * (share * total / mass)
    return out


def with_columns(
    frame: pd.DataFrame, prefix: str, weights: np.ndarray
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """``frame`` with the replicate weight columns ``prefix0..`` (``(n, R)`` analysis weights)."""
    names = tuple(f"{prefix}{r}" for r in range(weights.shape[1]))
    extra = pd.DataFrame(weights, columns=list(names), index=frame.index)
    return pd.concat([frame, extra], axis=1), names


__all__ = [
    "BOOTSTRAP_REPLICATES",
    "FAY_RHO",
    "brr",
    "fay",
    "hadamard_size",
    "jk1",
    "jkn",
    "jkn_rscales",
    "post_stratify",
    "rao_wu",
    "with_columns",
]
