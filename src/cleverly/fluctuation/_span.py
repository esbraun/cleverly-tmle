"""Weighted column span for the extra equations of a DR-TMLE projection."""

import numpy as np

from .._typing import FloatArray


def term_sizes(terms: FloatArray, factors: FloatArray, weights: FloatArray) -> FloatArray:
    """Weighted RMS of each term times each arm factor, in term-major order."""
    return np.column_stack(
        [
            np.sqrt(np.average((terms * factor[:, None]) ** 2, axis=0, weights=weights))
            for factor in factors.T
        ]
    ).ravel()


def span_basis(
    columns: FloatArray, weights: FloatArray, sizes: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return weighted orthonormal directions and their map to the original columns."""
    root = np.sqrt(weights / weights.mean())
    weighted = columns * root[:, None]
    scale = np.sqrt(np.mean(weighted**2, axis=0))
    # Scaling first would promote a cancelled regression's rounding error to a direction.
    active = scale > 1e-12 * sizes
    if not active.any():
        return columns[:, :0], np.empty((columns.shape[1], 0))
    if not active.all():
        weighted = weighted[:, active]
        scale = scale[active]
    left, singular, right = np.linalg.svd(weighted / scale, full_matrices=False)
    keep = singular > 1e-9 * singular[0]
    length = np.sqrt(len(weights))
    back = right[keep].T / singular[keep] * length / scale[:, None]
    if not active.all():
        full = np.zeros((columns.shape[1], back.shape[1]))
        full[active] = back
        back = full
    basis = left[:, keep] * length
    positive = root > 0
    basis[positive] /= root[positive, None]
    basis[~positive] = columns[~positive] @ back
    return basis, back
