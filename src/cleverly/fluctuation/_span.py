"""Weighted column span for the extra equations of a DR-TMLE projection."""

import numpy as np

from .._typing import FloatArray


def span_basis(columns: FloatArray, weights: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return weighted orthonormal directions and their map to the original columns."""
    root = np.sqrt(weights / weights.mean())
    weighted = columns * root[:, None]
    scale = np.sqrt(np.mean(weighted**2, axis=0))
    scale[scale == 0] = 1
    left, singular, right = np.linalg.svd(weighted / scale, full_matrices=False)
    keep = singular > 1e-9 * singular[0]
    length = np.sqrt(len(weights))
    back = right[keep].T / singular[keep] * length / scale[:, None]
    basis = left[:, keep] * length
    positive = root > 0
    basis[positive] /= root[positive, None]
    basis[~positive] = columns[~positive] @ back
    return basis, back
