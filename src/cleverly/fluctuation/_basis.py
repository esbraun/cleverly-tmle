r"""Steps, norms and stopping tests of a fluctuation whose columns are a basis the user codes.

A working model or a conditional contrast has one clever covariate per term of a basis, and the
user chooses how that basis is coded: age in years or centred, a feature as 0/1 or 1/0.  Recoding
it by an invertible matrix ``B`` turns the covariate ``H`` into ``HB`` and leaves the submodel, the
set of fits it holds, unchanged.  A step along the raw score vector, a raw norm or one threshold
per raw column would still read ``B``.

This module measures them in a basis built from the design.  With :math:`T` such that
:math:`T^\top (P_n w H H^\top) T = I`, the whitened score :math:`T^\top P_n w H (Y - Q)` changes
by a rotation only when the basis is recoded, so its norm, and the step :math:`T T^\top s` it
gives, are the same at every coding.

Two matrices are whitened:

- the **information** :math:`A = P_n w H H^\top q(1 - q)` at the initial fit, which measures steps
  and accepts them.  The walk is the one of Rytgaard and van der Laan (2024), Section 3.3, with
  :math:`\Sigma = A`;
- the **Gram matrix** :math:`G = P_n w H H^\top`, which the default test and the ``sample_size``
  rule read.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .._typing import BoolArray, FloatArray
from ._score import StopContext, joint_rule_ratio, rule_contributions, rule_thresholds, score_scale
from .submodel import Submodel, walk_form

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .iterative import InitialFit

__all__ = ["RULE_TOL", "FreeBasis", "WalkState", "Whitening", "kept_directions"]

#: The tolerance at which the default test also meets a declared rule.  A declared rule does not
#: read a looser ``tol``.
RULE_TOL = 1e-10

#: A singular value below this fraction of the largest counts as zero.
_RANK_RTOL = 1e-10


def kept_directions(scaled: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The directions of the row space of ``scaled``, and their singular values.

    Parameters
    ----------
    scaled : ndarray
        ``(m, p)`` rows whose columns have comparable size.

    Returns
    -------
    singular : ndarray
        ``(r,)`` the singular values above 1e-10 of the largest.
    right : ndarray
        ``(r, p)`` their right singular vectors.
    """
    _, singular, right = np.linalg.svd(scaled, full_matrices=False)
    kept = singular > _RANK_RTOL * np.max(singular, initial=0.0)
    return singular[kept], right[kept]


@dataclass(frozen=True)
class Whitening:
    r"""A basis in which a weighted second moment of a design is the identity.

    Parameters
    ----------
    transform : ndarray
        ``(p, r)`` :math:`T` with :math:`T^\top M T = I_r`, where :math:`M` is the second moment
        and :math:`r` its rank.  :math:`T T^\top` is a generalized inverse of :math:`M`.
    factor : ndarray
        ``(r, p)`` :math:`F` with :math:`F^\top F = M`, so :math:`\lVert F e \rVert` is the length
        :math:`\sqrt{e^\top M e}` of a coefficient ``e``.
    """

    transform: FloatArray
    factor: FloatArray

    @classmethod
    def of(cls, x: FloatArray, weights: FloatArray, n: int) -> Whitening:
        """Whiten ``sum_i weights_i x_i x_i' / n``.

        Parameters
        ----------
        x : ndarray
            ``(m, p)`` design rows.
        weights : ndarray
            ``(m,)`` nonnegative weights.
        n : int
            The divisor of the mean, which also counts rows left out of ``x``.
        """
        rows = np.sqrt(weights / n)[:, None] * x
        size = np.sqrt(np.square(rows).sum(axis=0))
        singular, right = kept_directions(
            np.divide(rows, size, out=np.zeros_like(rows), where=size > 0.0)
        )
        inverse = np.divide(1.0, size, out=np.zeros_like(size), where=size > 0.0)
        return cls(inverse[:, None] * (right.T / singular), singular[:, None] * right * size)

    def length(self, step: FloatArray) -> float:
        """The length of a coefficient step in this metric."""
        return float(np.linalg.norm(self.factor @ step))


@dataclass(frozen=True)
class WalkState:
    """The whitened score of one fit, and the default test's statistic there.

    Parameters
    ----------
    score : ndarray
        The score whitened by the information, which gives the step and its norm.
    norm : float
        Its 2-norm.
    statistic : float
        A bound on the relative score of every column of every coding.  The default test
        compares it with ``tol``.
    """

    score: FloatArray
    norm: float
    statistic: float


class FreeBasis:
    r"""One solve's metric, score and tests, free of the coding of the submodel's columns.

    Built once from the block of rows a solver receives and its initial fit, and held fixed for
    the whole solve.  Everything is computed from the rows in the whitened basis.  Whitening a
    score that was summed in the raw columns would enlarge the rounding that a shifted column
    leaves in the sum.

    Parameters
    ----------
    outcome : ndarray
        ``(n,)`` outcome on the ``[0, 1]`` scale.
    initial : InitialFit
        The initial fit after the clip at the start of the solve.
    submodel : Submodel
        The scoring submodel.
    weights : ndarray
        ``(n,)`` observation weights.
    mask : ndarray of bool
        The scored rows.
    target_weights : bool
        Whether the fit asked for the weighted form of the fluctuation.

    Attributes
    ----------
    submodel, weights
        The covariate and the weights the walk is fitted and moved with
        (:func:`~cleverly.fluctuation.submodel.walk_form`).
    metric : Whitening
        The whitened information.
    leverage : float
        The root of the largest leverage of a scored row in the Gram matrix.
    """

    def __init__(
        self,
        outcome: FloatArray,
        initial: InitialFit,
        submodel: Submodel,
        weights: FloatArray,
        mask: BoolArray,
        *,
        target_weights: bool,
    ) -> None:
        self.submodel, self.weights = walk_form(
            submodel, weights, mask, target_weights=target_weights
        )
        self._scoring = submodel
        self._row_weights = weights
        self._mask = mask
        self._outcome = outcome
        self._n = outcome.shape[0]
        self._rows = np.flatnonzero(mask & (self.weights > 0.0))
        rows = self._rows
        self._y = outcome[rows]
        w = self.weights[rows]
        q = initial.observed[rows]
        x = self.submodel.observed[rows]
        self.metric = Whitening.of(x, w * q * (1.0 - q), self._n)
        self._information_rows = _summand(x @ self.metric.transform, w)
        # The Gram matrix reads the scoring columns under the observation weights.  Only a
        # submodel with a fitting form of its own reads that form, whose covariate is linear in
        # the user's basis.
        if submodel.fitting is None:
            w, x = weights[rows], submodel.observed[rows]
        gram = Whitening.of(x, w, self._n)
        whitened = x @ gram.transform
        self._gram_rows = _summand(whitened, w)
        self._gram_diagonal = np.square(gram.factor).sum(axis=0)
        self.leverage = float(np.sqrt(np.max(np.square(whitened).sum(axis=1), initial=0.0)))

    def _mean(self, summand: FloatArray, observed: FloatArray) -> FloatArray:
        # Along contiguous memory, where numpy sums pairwise.
        total = (summand * (self._y - observed[self._rows])).sum(axis=1)
        return np.asarray(total / self._n, dtype=float)

    def state(self, fit: InitialFit) -> WalkState:
        """The whitened score at ``fit`` and the default test's statistic.

        The statistic is :math:`L \\sqrt{s^\\top G^+ s}` with :math:`L^2` the largest leverage
        :math:`h_i^\\top G^+ h_i` of a scored row.  For any combination ``a`` of the columns,
        :math:`|a^\\top s| / P_n w |Ha|` is at most the statistic, by Cauchy-Schwarz and
        :math:`a^\\top G a \\le \\max_i |h_i^\\top a|\\, P_n w |Ha|`.
        """
        score = self._mean(self._information_rows, fit.observed)
        gram_score = self._mean(self._gram_rows, fit.observed)
        return WalkState(
            score,
            float(np.linalg.norm(score)),
            self.leverage * float(np.linalg.norm(gram_score)),
        )

    def direction(self, state: WalkState, score_factor: float = 1.0) -> FloatArray:
        """The unit step in the information metric of the rows the rule counts.

        A fold's information scales like its score. Whitening therefore divides
        a direction by the square root of the same conversion factor.
        """
        step = np.asarray(self.metric.transform @ (state.score / state.norm), dtype=float)
        return step if score_factor == 1.0 else step / np.sqrt(score_factor)

    def rule(
        self, fit: InitialFit, state: WalkState, stop: StopContext, stopping: str, tol: float
    ) -> tuple[FloatArray, float]:
        """The thresholds of the columns, and the ratio a declared rule judges, at ``fit``.

        The ratio is the joint one over every combination of the columns
        (:func:`~cleverly.fluctuation._score.joint_rule_ratio`), or the default test's statistic
        over its tolerance when that is smaller: a solved equation meets every rule.  A
        threshold is raised to the largest score that tolerance leaves in its column, so a
        ratio of at most one puts every column within its threshold.
        """
        solved = min(tol, RULE_TOL)
        contributions = rule_contributions(
            self._outcome,
            fit.observed,
            self._scoring.observed,
            self._row_weights,
            self._mask,
            stop.span,
        )
        if stopping == "sample_size":
            # The Gram matrix carries the factor of the score it is compared with.
            thresholds = np.sqrt(self._gram_diagonal * stop.score_factor) * rule_thresholds(
                contributions, stop, stopping
            )
            summand = self._gram_rows
        else:
            thresholds = rule_thresholds(contributions, stop, stopping)
            summand = self._information_rows
        whitened = np.zeros((self._n, summand.shape[0]))
        whitened[self._rows] = (stop.span * summand * (self._y - fit.observed[self._rows])).T
        ratio = joint_rule_ratio(
            stop.span * self._mean(summand, fit.observed), whitened, stop, stopping
        )
        scale = score_scale(self._scoring.observed, self._row_weights, self._mask)
        return (
            np.maximum(thresholds, solved * stop.span * scale),
            min(ratio, state.statistic / solved),
        )


def _summand(whitened: FloatArray, weights: FloatArray) -> FloatArray:
    """``(r, m)`` weighted whitened rows, contiguous along the rows."""
    return np.ascontiguousarray((whitened * weights[:, None]).T)
