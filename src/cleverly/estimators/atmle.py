r"""Adaptive TMLE of a trial's effect, with external data pooled in.

The estimator of van der Laan, Qiu, Tarp and van der Laan (arXiv:2405.07186v2). The data are
``O = (S, W, A, Y)``, with ``S = 1`` on trial rows and ``S = 0`` on external rows, and with
an observation indicator ``Delta`` when outcomes can be missing. Write ``g(W) = P(A = 1 | W)``
and ``theta(W) = E(Y | W)`` on the pooled rows, ``Pi(W, a) = P(S = 1 | W, A = a)``,
``Qt(W, a) = E(Y | W, A = a)`` and ``pi(W) = P(S = 1 | W)``. The target is the trial's
conditional effect averaged over the pooled covariates (``population="pooled"``, the paper's
``Psi``) or over the trial's (``population="trial"``, ``Psi_2``). Lemma 2 writes it as

.. math::

    \Psi = E[\tau_A(W)] - E[\Pi(0 \mid W, 0)\,\tau_S(W, 0) - \Pi(0 \mid W, 1)\,\tau_S(W, 1)],

the pooled effect minus the bias of the external rows. Two lasso fits over a dictionary
(:mod:`cleverly.estimators._working_basis`) select working models for ``tau_A`` and
``tau_S``, a least-squares refit solves their score equations, and a logistic fluctuation of
``Pi`` alternates with the refit of the bias model until the remaining score is below
``sd(D) / (sqrt(n) log n)``.

Every quantity is computed under a measure: the empirical measure of a fold's rows in the
estimator, or the masses of a finite law in the exact-law tests. :class:`WorkingUnit` holds
one measure's rows and :func:`evaluate` returns the estimate and its influence function
there, so the two uses run the same arithmetic.

``form="pooled"`` is Algorithm 1 of the paper (Section 7) with cross-fitted nuisances.
``form="cv"`` is the adaptive CV-TMLE of Appendix C, SR(1) step 4(b). Fold ``v``'s
nuisances, dictionary, selection and least-squares refit read only its training rows ``T_v``.
Each refitted coefficient vector then moves along its target direction ``I^{-1} m``, taken on
``T_v``, by one step pooled over the validation folds, and one fluctuation of ``Pi`` is pooled
over the validation folds the same way. The estimate is the average of the validation-fold
plug-ins.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import sys
import traceback
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.linalg
from scipy.special import expit, logit

from .._typing import BoolArray, FloatArray, IntArray, Learner
from .._warnings import merge, recording
from .._warnings import warn as _warn_at
from ..exceptions import (
    CapabilityError,
    ConvergenceWarning,
    DataError,
    MethodConfigurationError,
    PositivityWarning,
    RefusalReason,
)
from ..learners._fitting import Task, fit_learner, predict_mean
from ..learners._keeping import check_keep_learners, draw, held_out, keeping, kept_as
from ..learners._threads import thread_limit
from ..learners.crossfit import Folds, make_folds, random_partition
from ..learners.kept import FittedLearners
from ..utils.memory import check_max_memory_bytes
from ..utils.parallel import map_parallel
from ._working_basis import WorkingDictionary, fit_basis

__all__ = [
    "KKT_TOLERANCE",
    "MAX_PASSES",
    "SOURCE_FLOOR",
    "VARIANCE_ROWS_PER_COLUMN",
    "AdaptiveTMLEDiagnostics",
    "AdaptiveTMLEFit",
    "CheckedInputs",
    "InfluenceParts",
    "LassoSolution",
    "Nuisances",
    "Refit",
    "ScoreResiduals",
    "Selection",
    "WorkingModel",
    "WorkingUnit",
    "arm_hierarchy",
    "bias_term",
    "check_adaptive_inputs",
    "check_split",
    "evaluate",
    "fit_adaptive_tmle",
    "kkt_residual",
    "lasso_solutions",
    "penalty_grid",
    "pooled_epsilon",
    "pseudo_responses",
    "refit_unit",
    "relaxed_refit",
    "residuals",
    "select_working_model",
    "source_covariates",
    "stratified_partition",
    "target_directions",
    "target_source",
    "variance_directions",
]

Form = Literal["cv", "pooled"]
Population = Literal["pooled", "trial"]

#: The largest accepted Karush-Kuhn-Tucker residual of a lasso solution, relative to the
#: smallest penalty at which every penalized coefficient is zero.
KKT_TOLERANCE = 1e-8

#: The most passes of the alternation of the ``Pi`` fluctuation and the bias-model refit.
MAX_PASSES = 50

#: An external row's ``pi(W)`` below this value is reported as a trial-enrollment
#: positivity concern (condition A3).
SOURCE_FLOOR = 0.01

#: The fewest rows per selected column at which the CV form's variance estimates a working
#: model's ``I`` and ``m`` (:func:`variance_directions`). Below it the fold's variance uses
#: the training rows' direction, which is consistent but adds that direction's estimation
#: error to the variance.
VARIANCE_ROWS_PER_COLUMN = 10


def _warn(message: str, category: type[Warning]) -> None:
    """Warn at the first frame outside the ``cleverly`` package, which is the user's call."""
    package = str(Path(__file__).resolve().parent.parent) + os.sep
    frame: Any = sys._getframe(0)
    level = 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package):
        frame = frame.f_back
        level += 1
    _warn_at(message, category, stacklevel=level)


#: The number of log-spaced penalties of the grid, as ``glmnet``'s ``nlambda``.
_N_LAMBDA = 100

#: The relative pivot below which a refit's design is rank deficient.
_RANK_TOLERANCE = 1e-10

#: The score of the ``Pi`` fluctuation that counts as solved, relative to ``sum w |H|``.
_SOURCE_TOLERANCE = 1e-13


# ----------------------------------------------------------------------- the lasso


@dataclass(frozen=True)
class LassoSolution:
    """One solution of the R-loss lasso.

    Parameters
    ----------
    penalty : float
        The penalty ``lambda``.
    coef : ndarray of float
        The coefficients of the dictionary columns on their original scale.
    kkt : float
        The Karush-Kuhn-Tucker residual of the solution (:func:`kkt_residual`).
    """

    penalty: float
    coef: FloatArray
    kkt: float


@dataclass(frozen=True)
class Selection:
    """A working model chosen by cross-validated R-loss lasso.

    Parameters
    ----------
    penalty : float
        The chosen penalty, the largest that attains the smallest cross-validated risk.
    selected : ndarray of int
        The unpenalized columns and the columns with a nonzero coefficient, ascending. In
        the bias model it also holds ``A`` when another column carrying ``A`` is selected
        (:func:`arm_hierarchy`).
    coef : ndarray of float
        The lasso coefficients at the chosen penalty.
    grid : ndarray of float
        The penalty grid, strictly decreasing.
    risk : ndarray of float
        The cross-validated risk at each penalty.
    kkt : float
        The Karush-Kuhn-Tucker residual of the solution at the chosen penalty.
    inexact : int, default=0
        The path solutions, over the inner folds and the final path, accepted inside the
        selection's tolerance but outside the solver's slack (:func:`_slack`).
    worst : float, default=0.0
        The largest residual of those solutions, as a share of the tolerance.
    """

    penalty: float
    selected: IntArray
    coef: FloatArray
    grid: FloatArray
    risk: FloatArray
    kkt: float
    inexact: int = 0
    worst: float = 0.0


#: The bytes of one row block of a dictionary that the lasso streams.
_BLOCK_BYTES = 32 * 1024**2


class _Columns:
    """The rows of a dictionary, built a block of rows at a time and never held whole.

    ``build`` maps an array of row indices to the ``(len(rows), width)`` dictionary columns
    on those rows. A dense array is the special case :meth:`dense`. :meth:`take` restricts
    the rows without building anything.
    """

    def __init__(self, build: Callable[[IntArray], FloatArray], rows: IntArray, width: int) -> None:
        self.build = build
        self.rows = np.asarray(rows, dtype=np.int64)
        self.width = int(width)

    @classmethod
    def dense(cls, matrix: FloatArray) -> _Columns:
        values = np.asarray(matrix, dtype=float)
        if values.ndim != 2:
            raise ValueError(f"the dictionary must be a 2-D array; got shape {values.shape}")
        return cls(lambda rows: values[rows], np.arange(values.shape[0]), values.shape[1])

    @property
    def n_rows(self) -> int:
        return int(self.rows.size)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_rows, self.width)

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> FloatArray:
        """Every row at once, for a caller that needs the dense dictionary."""
        out = np.empty(self.shape)
        for where, block in self.blocks():
            out[where] = block
            del block
        return out if dtype is None else out.astype(dtype)

    def take(self, positions: IntArray | BoolArray) -> _Columns:
        """The same dictionary on a subset of its rows, by position or mask."""
        return _Columns(self.build, self.rows[np.asarray(positions)], self.width)

    def block_rows(self) -> int:
        return max(1, _BLOCK_BYTES // (8 * max(self.width, 1)))

    def blocks(self) -> Iterator[tuple[slice, FloatArray]]:
        """The positions and the columns of each block of rows, in row order.

        Each block is a fresh array that the caller may overwrite. The generator drops its
        own reference before it builds the next block, so a caller that releases each block
        at the end of its loop body holds one block at a time.
        """
        step = self.block_rows()
        for start in range(0, self.n_rows, step):
            where = slice(start, min(start + step, self.n_rows))
            block = np.asarray(self.build(self.rows[where]), dtype=float)
            block = block.reshape(block.shape[0], self.width)
            yield where, block
            del block


def _as_columns(basis: FloatArray | _Columns) -> _Columns:
    return basis if isinstance(basis, _Columns) else _Columns.dense(basis)


class _FoldMoments:
    """The weighted moments of an R-loss lasso, kept per fold of its rows (X141 F2 stage B).

    Two streamed passes over the rows, each fold's rows in turn, give every fold's pieces;
    :meth:`_RLoss.from_moments` combines the pieces of any union of folds. Pass 1 takes each
    fold's weights, its cross-products of the unpenalized with the penalized columns, its
    weighted column sums and each penalized column's range on the rows with a nonzero weight,
    and keeps the unpenalized columns times the multiplier (``n x k``). They give each fold
    its own centring: its weighted mean and the coefficients of each penalized column on the
    unpenalized ones over its rows. Pass 2 centres each fold's penalized columns on that
    fold's span, which keeps the moments as accurate as the dense columns (the constant's
    weighted mean with one unpenalized column, the arm means with the constant and ``A``),
    and takes the fold's centred moments (one triangle, by ``dsyrk``, kept packed), its
    cross-products with the unpenalized columns and the response, and its weighted sum of
    squares about its own mean.

    Centring on one span for every fold instead (the reference of all rows) is exact
    algebra but loses accuracy where a union's rows sit far from the reference compared with
    their spread: the moments then subtract nearly equal numbers (stage B implementation
    review 1). A union's moments about its own span are the folds' own, plus each fold's
    exact shift to the union's span, :meth:`shifted`; the shift adds the between-fold
    spread, so nothing cancels.
    """

    def __init__(
        self,
        columns: _Columns,
        multiplier: FloatArray,
        response: FloatArray,
        n_unpenalized: int,
        labels: IntArray,
    ) -> None:
        self.columns = columns
        self.multiplier = m_all = np.asarray(multiplier, dtype=float)
        self.response = r_all = np.asarray(response, dtype=float)
        self.labels = labels = np.asarray(labels, dtype=np.int64)
        self.k = k = int(n_unpenalized)
        self.folds = [int(label) for label in np.unique(labels)]
        q = columns.width - k
        weights = m_all**2
        positions = [np.flatnonzero(labels == label) for label in self.folds]
        self.total = [float(np.sum(weights[where])) for where in positions]
        self.unpenalized = np.empty((columns.n_rows, k))
        self.ku, self.sums, self.low, self.high = [], [], [], []
        # Pass 1, a fold at a time.
        for where_fold in positions:
            ku = np.zeros((k, q))
            sums = np.zeros(q)
            low = np.full(q, np.inf)
            high = np.full(q, -np.inf)
            for where, block in columns.take(where_fold).blocks():
                rows = where_fold[where]
                w = weights[rows]
                fixed, penalized = block[:, :k], block[:, k:]
                self.unpenalized[rows] = fixed * m_all[rows][:, None]
                ku += (fixed * w[:, None]).T @ penalized
                sums += w @ penalized
                seen = (w > 0.0)[:, None]
                if np.any(seen):
                    # Reductions with where= read the informative rows without copying them.
                    np.minimum(low, np.min(penalized, axis=0, where=seen, initial=np.inf), out=low)
                    np.maximum(
                        high, np.max(penalized, axis=0, where=seen, initial=-np.inf), out=high
                    )
                # The next block is built while this one is still referenced unless it is
                # released here, which would hold two blocks at once.
                del block, fixed, penalized
            self.ku.append(ku)
            self.sums.append(sums)
            self.low.append(low)
            self.high.append(high)
        # Each fold's own centring: its mean, its span's coefficients and its k x k Gram of
        # the unpenalized columns (zero on a fold with no weight).
        self.mean, self.projection, self.u_gram = [], [], []
        for f, where_fold in enumerate(positions):
            weight = self.total[f]
            self.mean.append(self.sums[f] / weight if weight > 0.0 else np.zeros(q))
            u = self.unpenalized[where_fold]
            gram = u.T @ u
            self.u_gram.append(gram)
            if k and weight > 0.0:
                # Least squares on the fold's rows, by the minimum-norm solution where its
                # unpenalized columns are dependent: any coefficients centre exactly.
                projection = self._own_projection(gram, self.ku[f])
            else:
                projection = np.zeros((k, q))
            self.projection.append(projection)
        self.packed, self.cross, self.linear = [], [], []
        self.fixed_response, self.square = [], []
        # Pass 2, a fold at a time; one triangle of moments accumulated in place.
        accumulator = np.zeros((q, q), order="F")
        syrk = scipy.linalg.blas.dsyrk
        for f, where_fold in enumerate(positions):
            accumulator[...] = 0.0
            mean, projection = self.mean[f], self.projection[f]
            cross = np.zeros((k, q))
            linear = np.zeros(q)
            fixed_response = np.zeros(k)
            square = np.zeros(q)
            for where, block in columns.take(where_fold).blocks():
                rows = where_fold[where]
                m, r = m_all[rows], r_all[rows]
                w = m * m
                fixed, penalized = block[:, :k], block[:, k:]
                # One block-sized temporary at a time: the deviations from the fold's mean,
                # then the centred and weighted columns, which reuse a single buffer.
                deviation = penalized - mean
                deviation *= deviation
                square += w @ deviation
                del deviation
                if k:
                    weighted = fixed @ projection
                    np.subtract(penalized, weighted, out=weighted)
                else:
                    weighted = penalized.copy()
                weighted *= m[:, None]
                # weighted' weighted, upper triangle: weighted.T is Fortran-ordered.
                syrk(1.0, weighted.T, beta=1.0, c=accumulator, overwrite_c=1)
                # (fixed * w)' centred = (fixed * m)' (centred * m), as w = m^2.
                fixed_m = fixed * m[:, None]
                cross += fixed_m.T @ weighted
                linear += weighted.T @ r
                fixed_response += fixed_m.T @ r
                del block, fixed, penalized, weighted, fixed_m
            packed, info = scipy.linalg.lapack.dtrttp(accumulator, uplo="U")
            if info:
                raise RuntimeError(f"LAPACK dtrttp failed (info={info})")
            self.packed.append(packed)
            self.cross.append(cross)
            self.linear.append(linear)
            self.fixed_response.append(fixed_response)
            self.square.append(square)
        del accumulator

    #: The terms of a fold's shift to a union's span that :meth:`shifted` adds; every one is
    #: needed, and the tests drop each in turn as a control.
    _SHIFT_TERMS: tuple[str, ...] = ("C'D", "D'C", "D'UD", "UD", "D'r")

    @staticmethod
    def _own_projection(gram: FloatArray, ku: FloatArray) -> FloatArray:
        """A fold's coefficients of each penalized column on the unpenalized ones: least
        squares on its rows, the minimum-norm solution where its unpenalized columns are
        dependent. Any coefficients centre exactly; these keep the moments accurate."""
        return np.asarray(np.linalg.lstsq(gram, ku, rcond=None)[0])

    def sum(self, name: str, parts: list[int]) -> Any:
        """The sum of a piece over the folds ``parts``, in fold order."""
        pieces = getattr(self, name)
        total = pieces[parts[0]]
        total = total.copy() if isinstance(total, np.ndarray) else total
        for f in parts[1:]:
            total = total + pieces[f]
        return total

    def spread(self, parts: list[int], total: float) -> FloatArray:
        """The weighted sum of squares of each penalized column about the mean of the folds
        ``parts``: each fold's own, plus its weight times its mean's squared distance from
        theirs (Chan, Golub and LeVeque 1983)."""
        mean = sum(self.total[f] * self.mean[f] for f in parts) / total
        out = np.zeros_like(mean)
        for f in parts:
            gap = self.mean[f] - mean
            out += self.square[f] + self.total[f] * gap * gap
        return np.asarray(out, dtype=float)

    def shifted(
        self, parts: list[int], factor: FloatArray, ku: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """The moments, the cross-products with the unpenalized columns and the products with
        the response of the folds ``parts``, all centred on their own span.

        Fold ``f`` was centred as ``x - u P_f``; on the union's span ``P`` the centred
        columns are ``x - u P_f + u D_f`` with ``D_f = P_f - P``, so its moments gain
        ``C_f' D_f + D_f' C_f + D_f' U_f D_f`` (``C_f`` its cross-products, ``U_f`` its Gram
        of ``m u``), its cross-products ``U_f D_f`` and its products with the response
        ``D_f' (m u)' r``. Exact for any ``P``.
        """
        q = self.columns.width - self.k
        packed = self.sum("packed", parts)
        full, info = scipy.linalg.lapack.dtpttr(q, packed, uplo="U")
        if info:
            raise RuntimeError(f"LAPACK dtpttr failed (info={info})")
        del packed
        # The strict lower triangle from the upper one, a column of rows at a time.
        for j in range(q - 1):
            full[j + 1 :, j] = full[j, j + 1 :]
        cross = np.zeros((self.k, q))
        linear = np.zeros(q)
        if self.k:
            projection = scipy.linalg.cho_solve((factor, False), ku)
            for f in parts:
                shift = self.projection[f] - projection
                moved = self.u_gram[f] @ shift
                half = self.cross[f].T @ shift
                terms = self._SHIFT_TERMS
                if "C'D" in terms:
                    full += half
                if "D'C" in terms:
                    full += half.T
                if "D'UD" in terms:
                    full += shift.T @ moved
                del half
                cross += self.cross[f] + (moved if "UD" in terms else 0.0)
                linear += self.linear[f]
                if "D'r" in terms:
                    linear += shift.T @ self.fixed_response[f]
        else:
            for f in parts:
                linear += self.linear[f]
        return np.asarray(full), cross, linear

    def factor(self, rows: BoolArray) -> FloatArray:
        """The ``R`` of the unpenalized columns on ``rows``, or a refusal if collinear."""
        _, factor = np.linalg.qr(self.unpenalized[rows])
        diagonal = np.abs(np.diag(factor))
        if diagonal.min() <= _RANK_TOLERANCE * max(diagonal.max(), 1e-300):
            raise ValueError("the unpenalized working-model columns are collinear on these rows")
        return np.asarray(factor)


class _RLoss:
    r"""The R-loss lasso on one set of rows, with its leading columns unpenalized.

    The objective in ``b`` is

    .. math::

        \frac{1}{2N} \sum_i \{r_i - m_i \phi(W_i)^\top b\}^2
        + \lambda \sum_{j \ge k} s_j |b_j|, \qquad N = \sum_i m_i^2,

    with ``m`` the multiplier (``A - g`` or ``S - Pi``), ``r`` the response and ``s_j`` the
    standard deviation of column ``j`` under the weights ``m^2``. It is ``cv.glmnet``'s
    weighted least squares of ``r / m`` on ``phi`` with weights ``m^2`` and standardized
    columns, written without the division. The ``k`` unpenalized columns are partialled out
    exactly (Frisch-Waugh) after the scaling, so the penalty scales do not change.

    The problem is assembled from the per-fold weighted moments of :class:`_FoldMoments`,
    which streams the dictionary a block of rows at a time (:class:`_Columns`), so no
    ``(n, J)`` copy of it is held (X141). Built directly, it is the one-fold case: every row.
    :meth:`from_moments` assembles the problem on any union of folds from the same moments,
    so a cross-validated selection streams its rows twice in all, not twice per fold (X141
    F2 stage B).
    """

    def __init__(
        self,
        basis: FloatArray | _Columns,
        multiplier: FloatArray,
        response: FloatArray,
        n_unpenalized: int,
    ) -> None:
        columns = _as_columns(basis)
        moments = _FoldMoments(
            columns, multiplier, response, n_unpenalized, np.zeros(columns.n_rows, np.int64)
        )
        self._assemble(moments, None)

    @classmethod
    def from_moments(cls, moments: _FoldMoments, excluded: int | None) -> _RLoss:
        """The problem on every fold of ``moments`` but ``excluded`` (``None``: every row)."""
        problem = cls.__new__(cls)
        problem._assemble(moments, excluded)
        return problem

    def _assemble(self, moments: _FoldMoments, excluded: int | None) -> None:
        k = moments.k
        if excluded is None:
            rows = np.ones(moments.labels.size, dtype=bool)
            self.columns = moments.columns
            self.multiplier, self.response = moments.multiplier, moments.response
        else:
            rows = moments.labels != excluded
            self.columns = moments.columns.take(rows)
            self.multiplier = moments.multiplier[rows]
            self.response = moments.response[rows]
        # Solutions accepted inside the tolerance but outside the slack, and the largest
        # residual among them as a share of the tolerance.
        self.inexact = 0
        self.worst = 0.0
        # The work of this problem's paths (:class:`_PathCounts`).
        self.counts = _PathCounts()
        self.k = k
        self.shape = (int(np.count_nonzero(rows)), moments.columns.width)
        parts = [f for f, label in enumerate(moments.folds) if label != excluded]
        self.total = float(moments.sum("total", parts)) if parts else 0.0
        if not self.total > 0.0:
            raise ValueError("the R-loss lasso needs a nonzero multiplier on some row")
        self.ku = moments.sum("ku", parts)
        self.fixed_response = moments.sum("fixed_response", parts)
        # The k unpenalized columns are factored on these rows, in row order, as the dense
        # problem did, so its collinearity rule is unchanged.
        factor = np.zeros((0, 0))
        if k:
            factor = moments.factor(rows)
        spread = moments.spread(parts, self.total)
        scale = np.sqrt(spread / self.total)
        low = np.min([moments.low[f] for f in parts], axis=0)
        high = np.max([moments.high[f] for f in parts], axis=0)
        constant = ~(high > low)
        scale = np.where(constant | ~(scale > 0.0), 0.0, scale)
        self.usable = np.flatnonzero(scale > 0.0) + k
        self.scale = scale[self.usable - k]
        keep = self.usable - k
        full, cross, linear = moments.shifted(parts, factor, self.ku)
        # Integer indexing copies the square. Release its source before the Schur
        # correction so only three dense squares coexist during subtraction.
        selected = full[np.ix_(keep, keep)]
        del full
        if k:
            # The exact partialling-out of what the centring left in these rows' span (only
            # rounding, as the moments are centred on it).
            solved = scipy.linalg.cho_solve((factor, False), cross[:, keep])
            schur = selected - cross[:, keep].T @ solved
            del selected
            linear_kept = linear[keep] - solved.T @ self.fixed_response
        else:
            schur = selected
            del selected
            linear_kept = linear[keep]
        self.factor = factor
        self.gram = schur / np.outer(self.scale, self.scale) / self.total
        self.linear = linear_kept / self.scale / self.total
        self.lambda_max = float(np.max(np.abs(self.linear))) if self.usable.size else 0.0

    def grid(self) -> FloatArray:
        n, p = self.shape
        if self.lambda_max == 0.0:
            return np.array([0.0])
        ratio = 1e-4 if n >= p else 1e-2
        grid = self.lambda_max * np.exp(np.linspace(0.0, np.log(ratio), _N_LAMBDA))
        grid[0] = self.lambda_max
        return np.asarray(grid, dtype=float)

    def coefficients(self, standardized: FloatArray) -> FloatArray:
        """Original-scale coefficients from the penalized standardized ones."""
        coef = np.zeros(self.shape[1])
        coef[self.usable] = standardized / self.scale
        if self.k:
            rest = self.fixed_response - self.ku[:, self.usable - self.k] @ coef[self.usable]
            coef[: self.k] = scipy.linalg.cho_solve((self.factor, False), rest)
        return coef

    def kkt(self, coef: FloatArray, penalty: float) -> float:
        gradient = np.zeros(self.shape[1])
        for where, block in self.columns.blocks():
            block *= self.multiplier[where][:, None]
            gradient += block.T @ (block @ coef - self.response[where])
            del block
        gradient /= self.total
        values = [float(np.max(np.abs(gradient[: self.k]))) if self.k else 0.0]
        if self.usable.size:
            standardized = gradient[self.usable] / self.scale
            beta = coef[self.usable]
            nonzero = beta != 0.0
            if np.any(nonzero):
                values.append(
                    float(np.max(np.abs(standardized[nonzero] + penalty * np.sign(beta[nonzero]))))
                )
            if np.any(~nonzero):
                values.append(
                    float(np.max(np.maximum(np.abs(standardized[~nonzero]) - penalty, 0)))
                )
        return max(values)

    def tolerance(self) -> float:
        return KKT_TOLERANCE * (self.lambda_max if self.lambda_max > 0.0 else 1.0)

    def path(self, grid: FloatArray) -> list[FloatArray]:
        """The original-scale coefficients at each penalty of a decreasing grid.

        A grid of two or more positive penalties is followed by the homotopy of
        :func:`_homotopy_path`, whose every point is certified as :func:`_lasso`'s are; one
        positive penalty is solved by :func:`_lasso` from zero, and a penalty of 0 by least
        squares. Each solution is checked against the tolerance as it is accepted, and
        ``counts`` adds the path's work.
        """
        values = np.asarray(grid, dtype=float)
        if values.size > 1 and np.any(np.diff(values) >= 0.0):
            raise ValueError("the penalty grid must be strictly decreasing")
        if np.any(values < 0.0):
            raise ValueError("penalties must be non-negative")
        out: list[FloatArray] = []
        gram, linear = self.gram, self.linear
        positive = values[values > 0.0]
        solved: list[FloatArray] = []
        # The solves are small, so extra BLAS threads only add hand-offs, and under a busy
        # core they stall each one (audit finding X154-F3).
        with thread_limit(1):
            if self.usable.size and positive.size > 1:
                solved = _homotopy_path(gram, linear, positive, self._accept, self.counts).solutions
            elif self.usable.size and positive.size:
                lam = float(positive[0])
                one = _lasso(gram, linear, lam, np.zeros(self.usable.size), None, None)
                self._accept(lam, one, _optimality(gram, linear, lam, one))
                solved = [one]
            for index, lam in enumerate(values):
                if not self.usable.size:
                    standardized = np.zeros(0)
                elif lam > 0.0:
                    standardized = solved[index]
                else:
                    # Least squares; the minimum-norm solution of the normal equations is the
                    # minimum-norm least-squares solution.
                    standardized = np.linalg.lstsq(gram, linear, rcond=None)[0]
                out.append(self.coefficients(standardized))
        return out

    def _accept(self, penalty: float, solution: FloatArray, residual: float) -> None:
        """Refuse a solution outside the tolerance, and count one outside the slack.

        The solvers' work is capped, so a solution that still misses the tolerance is
        refused, not scored or used (X141).
        """
        if not residual <= self.tolerance():
            _not_optimal(penalty, residual, self.tolerance())
        if residual > _slack(self.linear, penalty):
            self.inexact += 1
            self.worst = max(self.worst, residual / self.tolerance())

    def slim(self) -> _RLoss:
        """This problem without its rows (columns, multiplier and response), which
        :meth:`path` does not read: what a worker process receives."""
        problem = _RLoss.__new__(_RLoss)
        problem.__dict__.update(self.__dict__)
        del problem.columns, problem.multiplier, problem.response
        return problem

    def solve(self, grid: FloatArray) -> list[LassoSolution]:
        values = np.asarray(grid, dtype=float)
        return [
            LassoSolution(float(lam), coef, self.kkt(coef, float(lam)))
            for lam, coef in zip(values, self.path(values), strict=True)
        ]


def _fold_path(problem: _RLoss, grid: FloatArray) -> tuple[list[FloatArray], int, float]:
    """One inner fold's path in a worker: its coefficients and inexact count and share."""
    path = problem.path(grid)
    return path, problem.inexact, problem.worst


#: The narrowest problem whose inner fold paths may run in worker processes. Narrower paths
#: take less time than a process start (X141 F2 stage C).
_PARALLEL_PATH_WIDTH = 1_000


def _lasso_objective(gram: FloatArray, linear: FloatArray, penalty: float, c: FloatArray) -> float:
    return float(0.5 * c @ gram @ c - linear @ c + penalty * np.sum(np.abs(c)))


def _slack(linear: FloatArray, penalty: float) -> float:
    """The optimality slack of the inner solvers, ``1e-12`` of the problem's scale."""
    return 1e-12 * max(penalty, float(np.max(np.abs(linear))), 1e-300)


def _gradient(gram: FloatArray, linear: FloatArray, c: FloatArray) -> FloatArray:
    """``G c - b``, from the columns of ``G`` where ``c`` is nonzero.

    Above a quarter of the columns the whole product is cheaper than copying the active
    columns out of ``G`` (X154-F2).
    """
    active = np.flatnonzero(c)
    if not active.size:
        return -np.asarray(linear, dtype=float)
    if 4 * active.size > c.size:
        return np.asarray(gram @ c - linear, dtype=float)
    return np.asarray(gram[:, active] @ c[active] - linear, dtype=float)


def _optimality(gram: FloatArray, linear: FloatArray, penalty: float, c: FloatArray) -> float:
    """The Karush-Kuhn-Tucker residual of ``c'Gc / 2 - b'c + lambda |c|_1`` at ``c``."""
    gradient = _gradient(gram, linear, c)
    nonzero = c != 0.0
    residual = np.where(
        nonzero,
        np.abs(gradient + penalty * np.sign(c)),
        np.maximum(np.abs(gradient) - penalty, 0.0),
    )
    return float(np.max(residual)) if residual.size else 0.0


#: The bytes of the segment points feature-sign search evaluates at once.
_SEGMENT_BYTES = 64 * 1024**2

#: The knot cap of one homotopy path, ``_KNOTS_PER_COLUMN * q + _KNOTS_EXTRA``. A count, not
#: a time, so the hand-over to feature-sign search is the same on every machine.
_KNOTS_PER_COLUMN = 8
_KNOTS_EXTRA = 100

#: The columns by which the homotopy's factor grows when it is full.
_HOMOTOPY_GROWTH = 64

#: An entering time's denominator at or below this gives the column no time.
_ENTERING_DENOMINATOR = 1e-14


@dataclass
class _PathCounts:
    """The work of the penalty paths of one problem, for the tests and the C1 hook.

    ``knots`` counts the homotopy's knots; ``bails`` its stops at a dependent entering
    column, an entering column whose direction disagrees with its sign, a non-finite number
    or the knot cap; ``restarts`` its successful rebuilds from a certified point. A grid
    point is a ``raw_accepts`` when the homotopy's candidate met the slack as it stood, a
    ``polished_accepts`` when :func:`_lasso` started from the candidate, and a
    ``fallback_solves`` when there was no candidate and :func:`_lasso` started from the
    previous solution. ``polish_steps`` adds feature-sign search's steps in those solves.
    ``allocations`` counts the allocations of the factor and ``G[I, A]`` buffers,
    ``factorizations`` the full factorizations of a rebuild, and ``rebuild_failures`` the
    rebuilds whose factor failed the pivot rule. Every rebuild after the first allocates, so
    ``allocations == 1 + restarts + rebuild_failures`` on a path that never reaches the knot
    cap, and ``factorizations`` is the same count less the rebuilds from an empty support.
    """

    knots: int = 0
    bails: int = 0
    restarts: int = 0
    raw_accepts: int = 0
    polished_accepts: int = 0
    fallback_solves: int = 0
    polish_steps: int = 0
    allocations: int = 0
    factorizations: int = 0
    rebuild_failures: int = 0


class _Homotopy:
    """The state of the LARS-lasso homotopy on a Gram matrix (Efron et al. 2004, Section 3.1).

    At penalty ``lam`` the state holds the active columns ``A`` in entry order with their
    signs ``s`` and coefficients ``c``, and ``r = b - G c`` on the inactive columns ``I``.
    Between knots ``c_A`` moves along ``w = G_AA^{-1} s`` and ``r_I`` along ``-G_IA w`` as the
    penalty falls.

    The lower factor ``L`` of ``G_AA = L L'``, in entry order, is kept in a Fortran-ordered
    ``(cap, cap)`` view of one buffer of ``q^2`` elements, padded with the identity, so BLAS
    reads it in place and a solve costs ``O(cap^2)``; when it is full it is laid out again at
    a larger ``cap`` within the same buffer. A column enters by one triangular solve
    (``O(a^2)``), and leaves by deleting its row and restoring the triangle with Givens
    rotations of column pairs. ``u = L^{-1} s`` takes the same updates, so a direction needs
    only the back solve. ``G[I, A]`` is kept in a second buffer of ``q^2`` elements, its rows
    compacted by moving the last row into a leaving one and its columns in slots, so each
    product with it reads ``(q - a) a`` elements without a copy.
    """

    #: The smallest squared pivot of an entering column, relative to its diagonal entry.
    PIVOT = 1e-12

    def __init__(self, gram: FloatArray, linear: FloatArray, counts: _PathCounts) -> None:
        self.gram, self.linear, self.counts = gram, linear, counts
        self.q = q = int(linear.size)
        self.cap = 0
        self.a = 0
        self.nI = q
        self.idx: list[int] = []
        self.slot: list[int] = []
        self.s = np.zeros(0)
        self.c = np.zeros(0)
        self.u = np.zeros(q)
        self.r = np.zeros(q)
        self.rowvar = np.arange(q, dtype=np.int64)
        self.rowpos = np.arange(q, dtype=np.int64)
        self.lam = float(np.max(np.abs(linear))) if q else 0.0
        self.knots = 0
        # The column that entered at the last knot, whose direction sign is checked next.
        self.entered = -1
        # A zero active column that left against its sign, and the penalty it left at.
        self.barred = (-1, np.nan)
        self._flat_l: FloatArray | None = None
        self._flat_g: FloatArray | None = None
        self.L = np.zeros((0, 0), order="F")
        self.GI = np.zeros((q, 0), order="F")

    @property
    def allocated(self) -> bool:
        return self._flat_l is not None

    def release(self) -> None:
        """Release the two ``q^2`` buffers, as before a fallback solve (plan section 3.4)."""
        self._flat_l = self._flat_g = None
        self.L = np.zeros((0, 0), order="F")
        self.GI = np.zeros((self.q, 0), order="F")
        self.cap = 0

    def _views(self, cap: int) -> None:
        assert self._flat_l is not None and self._flat_g is not None
        self.cap = cap
        self.L = self._flat_l[: cap * cap].reshape((cap, cap), order="F")
        self.GI = self._flat_g[: self.q * cap].reshape((self.q, cap), order="F")

    def _grow(self) -> None:
        """Lay ``L`` out again at a larger ``cap``, in place, with the identity below."""
        assert self._flat_l is not None
        old, new = self.cap, min(self.q, self.cap + _HOMOTOPY_GROWTH)
        flat = self._flat_l
        # Columns move to higher offsets, so the last moves first and none is overwritten
        # before it moves.
        for k in range(old - 1, -1, -1):
            flat[k * new : k * new + old] = flat[k * old : k * old + old]
            flat[k * new + old : (k + 1) * new] = 0.0
        for k in range(old, new):
            flat[k * new : (k + 1) * new] = 0.0
            flat[k * new + k] = 1.0
        self._views(new)

    def _slotted(self, values: FloatArray) -> FloatArray:
        """Active-set values in the column order of ``GI``."""
        out = np.empty(self.a)
        out[self.slot] = values
        return out

    def rebuild(self, x: FloatArray) -> bool:
        """Restart from the point ``x``: its support, signs and coefficients, one factorization.

        Returns whether the factor passes the pivot rule; if not, the state is unusable until
        the next rebuild.
        """
        if not self.allocated:
            self._flat_l = np.empty(self.q * self.q)
            self._flat_g = np.empty(self.q * self.q)
            self.counts.allocations += 1
        gram = self.gram
        idx = np.flatnonzero(x)
        inactive = np.flatnonzero(x == 0.0)
        a, n_inactive = int(idx.size), int(inactive.size)
        self._views(a)
        self.a, self.nI = a, n_inactive
        self.idx, self.slot = idx.tolist(), list(range(a))
        self.rowvar[:n_inactive] = inactive
        self.rowpos[:] = -1
        self.rowpos[inactive] = np.arange(n_inactive)
        self.s = np.sign(x[idx])
        self.c = np.array(x[idx], dtype=float)
        self.entered, self.barred = -1, (-1, np.nan)
        self.u[:] = 0.0
        if not a:
            self.r[:n_inactive] = self.linear[inactive]
            return True
        self.counts.factorizations += 1
        L, GI = self.L, self.GI
        for k, j in enumerate(idx):
            L[:, k] = gram[idx, j]
            GI[:n_inactive, k] = gram[inactive, j]
        # In place: L is a contiguous Fortran-ordered (a, a) view, and clean zeroes the
        # upper triangle.
        _, info = scipy.linalg.lapack.dpotrf(L, lower=1, clean=1, overwrite_a=1)
        diagonal = np.diag(L)
        if info or not (
            np.all(np.isfinite(diagonal)) and np.all(diagonal**2 > self.PIVOT * gram[idx, idx])
        ):
            return False
        self.u[:a] = scipy.linalg.blas.dtrsv(L, self.s, lower=1)
        self.r[:n_inactive] = self.linear[inactive] - GI[:n_inactive, :a] @ self.c
        return True

    def _take_row(self, j: int) -> None:
        """Remove column ``j``'s row from the inactive rows: the last row takes its place."""
        rho, last = int(self.rowpos[j]), self.nI - 1
        if rho != last:
            self.GI[rho, : self.a] = self.GI[last, : self.a]
            moved = int(self.rowvar[last])
            self.rowvar[rho] = moved
            self.rowpos[moved] = rho
            self.r[rho] = self.r[last]
        self.nI = last
        self.rowpos[j] = -1

    def add(self, j: int, sign: float) -> bool:
        """Enter column ``j`` with ``sign``; ``False`` when its pivot fails the rule."""
        a = self.a
        if a == self.cap:
            self._grow()
        L, gram = self.L, self.gram
        x = np.zeros(self.cap)
        if a:
            x[:a] = gram[self.idx, j]
            x = scipy.linalg.blas.dtrsv(L, x, lower=1, overwrite_x=1)
        pivot = float(gram[j, j] - x[:a] @ x[:a])
        if not (pivot > self.PIVOT * gram[j, j] and np.isfinite(pivot)):
            return False
        root = math.sqrt(pivot)
        L[a, :a] = x[:a]
        L[a, a] = root
        self.u[a] = (sign - x[:a] @ self.u[:a]) / root
        self._take_row(j)
        self.GI[: self.nI, a] = gram[self.rowvar[: self.nI], j]
        self.idx.append(j)
        self.slot.append(a)
        self.a = a + 1
        self.s = np.append(self.s, sign)
        self.c = np.append(self.c, 0.0)
        self.entered = j
        return True

    def remove(self, p: int, lam: float) -> None:
        """Remove the active column in entry position ``p`` at penalty ``lam``."""
        a, L, u = self.a, self.L, self.u
        dropped, sign = self.idx[p], float(self.s[p])
        if p:
            L[p : a - 1, :p] = L[p + 1 : a, :p]
        rotate, hypot = scipy.linalg.blas.drot, math.hypot
        for k in range(p, a - 1):
            # Rows k + 1 onward of columns k and k + 1 (row p is deleted): the rotation zeroes
            # row k + 1 of column k + 1, and column k then moves up one row.
            x, y = L[k + 1 : a, k], L[k + 1 : a, k + 1]
            f, g = float(x[0]), float(y[0])
            h = hypot(f, g)
            cos, sin = f / h, g / h
            rotate(x, y, cos, sin, overwrite_x=1, overwrite_y=1)
            y[0] = 0.0
            first, second = u[k], u[k + 1]
            u[k] = cos * first + sin * second
            u[k + 1] = cos * second - sin * first
            column = L[:, k]
            column[k : a - 1] = column[k + 1 : a]
        u[a - 1] = 0.0
        L[a - 1, :a] = 0.0
        L[:a, a - 1] = 0.0
        L[a - 1, a - 1] = 1.0
        n_inactive, freed = self.nI, self.slot[p]
        if freed != a - 1:
            self.GI[:n_inactive, freed] = self.GI[:n_inactive, a - 1]
            self.slot[self.slot.index(a - 1)] = freed
        del self.idx[p]
        del self.slot[p]
        self.a = a - 1
        self.GI[n_inactive, self.slot] = self.gram[dropped, self.idx]
        self.rowvar[n_inactive] = dropped
        self.rowpos[dropped] = n_inactive
        # A column leaves where its correlation is at the penalty, with its sign.
        self.r[n_inactive] = sign * lam
        self.nI = n_inactive + 1
        self.s = np.delete(self.s, p)
        self.c = np.delete(self.c, p)

    def direction(self) -> tuple[FloatArray, FloatArray]:
        """``w = G_AA^{-1} s`` in entry order, and ``v = G_IA w`` on the inactive rows."""
        if not self.a:
            return np.zeros(0), np.zeros(self.nI)
        full = scipy.linalg.blas.dtrsv(self.L, self.u[: self.cap], lower=1, trans=1)
        w = full[: self.a]
        return w, self.GI[: self.nI, : self.a] @ self._slotted(w)

    def _entering_times(self, v: FloatArray, lam: float) -> FloatArray:
        """The penalty decrease at which each inactive column's ``|r|`` reaches the penalty.

        ``r_j = lam`` at ``(lam - r_j) / (1 - v_j)`` and ``r_j = -lam`` at
        ``(lam + r_j) / (1 + v_j)``; a denominator at or below
        :data:`_ENTERING_DENOMINATOR` gives no time, and a negative time, which rounding gives
        a column already past the penalty, is zero: it enters now.
        """
        r = self.r[: self.nI]
        below, above = 1.0 - v, 1.0 + v
        with np.errstate(divide="ignore", invalid="ignore"):
            upper = np.where(below > _ENTERING_DENOMINATOR, (lam - r) / below, np.inf)
            lower = np.where(above > _ENTERING_DENOMINATOR, (lam + r) / above, np.inf)
        return np.asarray(np.minimum(np.maximum(upper, 0.0), np.maximum(lower, 0.0)), dtype=float)

    def _leaving_times(self, w: FloatArray) -> FloatArray:
        """The penalty decrease at which each active coefficient reaches zero.

        A coefficient moving against its sign ``s`` reaches zero at ``-c / w`` (the lasso
        modification). The test reads ``s``, not the sign of ``c``: a zero coefficient, or one
        that rounding left just past zero at a tied drop, moving against its sign leaves now.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            times = np.where(self.s * w < 0.0, np.maximum(-self.c / w, 0.0), np.inf)
        return np.asarray(times, dtype=float)

    def run(self, target: float, limit: int, trace: list[dict[str, Any]] | None) -> str:
        """Follow the path down to ``target``: ``"reached"``, ``"bail"`` or ``"cap"``.

        A knot that falls on ``target`` is taken first, so the support at ``target`` is the
        one after it.
        """
        while self.lam > target:
            lam = self.lam
            w, v = self.direction()
            if not (np.all(np.isfinite(w)) and np.all(np.isfinite(v))):
                return "bail"
            if self.entered >= 0:
                # A column enters moving in the direction of its sign; rounding at a tie can
                # break that, and the segment is then left to the certifier.
                if np.sign(w[-1]) != self.s[-1]:
                    return "bail"
                self.entered = -1
            entering = self._entering_times(v, lam)
            column, at = self.barred
            if column >= 0 and at == lam and self.rowpos[column] >= 0:
                entering[self.rowpos[column]] = np.inf
            leaving = self._leaving_times(w)
            rho = int(np.argmin(entering)) if entering.size else -1
            d_in = float(entering[rho]) if entering.size else np.inf
            p = int(np.argmin(leaving)) if leaving.size else -1
            d_out = float(leaving[p]) if leaving.size else np.inf
            d_grid = lam - target
            delta = min(d_in, d_out)
            if delta > d_grid:
                self.c = self.c + d_grid * w
                self.r[: self.nI] -= d_grid * v
                self.lam = target
                break
            if not np.isfinite(delta):
                return "bail"
            if self.knots >= limit:
                return "cap"
            self.c = self.c + delta * w
            self.r[: self.nI] -= delta * v
            self.lam = target if delta == d_grid else lam - delta
            self.knots += 1
            self.counts.knots += 1
            if d_out <= d_in:
                # A zero column leaving against its sign at time 0 may not enter again at
                # this penalty, which would repeat the same zero-length knot.
                left = self.idx[p]
                self.remove(p, self.lam)
                self.barred = (left, self.lam) if d_out == 0.0 else (-1, np.nan)
                event = "drop"
            else:
                j = int(self.rowvar[rho])
                sign = float(np.sign(self.r[rho]))
                if sign == 0.0 or not self.add(j, sign):
                    return "bail"
                event = "add"
            if trace is not None:
                trace.append(self.snapshot(event))
        return "reached"

    def refresh(self, lam: float) -> None:
        """The exact point on the active set and signs at ``lam``: ``c_A = G_AA^{-1}(b_A -
        lam s)``, with ``u`` and ``r_I`` recomputed from it."""
        a, n_inactive = self.a, self.nI
        rows = self.rowvar[:n_inactive]
        if not a:
            self.r[:n_inactive] = self.linear[rows]
            return
        dtrsv, L = scipy.linalg.blas.dtrsv, self.L
        padded = np.zeros(self.cap)
        padded[:a] = self.s
        self.u[: self.cap] = dtrsv(L, padded, lower=1, overwrite_x=1)
        padded = np.zeros(self.cap)
        padded[:a] = self.linear[self.idx] - lam * self.s
        padded = dtrsv(L, padded, lower=1, overwrite_x=1)
        self.c = dtrsv(L, padded, lower=1, trans=1, overwrite_x=1)[:a].copy()
        self.r[:n_inactive] = self.linear[rows] - self.GI[:n_inactive, :a] @ self._slotted(self.c)

    def point(self) -> FloatArray:
        """The coefficients over all ``q`` columns."""
        x = np.zeros(self.q)
        x[self.idx] = self.c
        return x

    def snapshot(self, kind: str) -> dict[str, Any]:
        """The state for a trace: the active list, signs and coefficients, and the internal
        ``r`` placed at each inactive row's column (``nan`` elsewhere)."""
        inner = np.full(self.q, np.nan)
        inner[self.rowvar[: self.nI]] = self.r[: self.nI]
        return {
            "kind": kind,
            "lam": self.lam,
            "active": np.array(self.idx, dtype=np.int64),
            "signs": self.s.copy(),
            "coef": self.c.copy(),
            "r": inner,
        }


@dataclass
class _HomotopyRun:
    """A path of :func:`_homotopy_path`: the accepted solutions, the homotopy's raw candidates
    (``None`` where it had none), the work counts and, when asked, the trace."""

    solutions: list[FloatArray]
    candidates: list[FloatArray | None]
    counts: _PathCounts
    trace: list[dict[str, Any]] | None


def _homotopy_path(
    gram: FloatArray,
    linear: FloatArray,
    grid: FloatArray,
    accept: Callable[[float, FloatArray, float], None] | None = None,
    counts: _PathCounts | None = None,
    trace: bool = False,
) -> _HomotopyRun:
    """Solve ``c'Gc / 2 - b'c + lambda |c|_1`` down a decreasing grid of positive penalties.

    The LARS-lasso homotopy (Efron, Hastie, Johnstone and Tibshirani 2004, Section 3.1;
    :class:`_Homotopy`) proposes the point at each grid penalty, and acceptance is
    :func:`_lasso`'s. The candidate is the fixed-support solve on the homotopy's active set
    and signs; it is accepted as it stands when it meets the optimality slack of
    :func:`_slack`, and otherwise :func:`_lasso` starts from it. If :func:`_lasso` moves the
    point, the homotopy restarts from the certified point. The homotopy stops ("bails") for
    the segment at an entering column whose pivot fails :attr:`_Homotopy.PIVOT` (dependent or
    tied columns, where the path needs the general algorithm of Tibshirani 2013, Section 3),
    at an entering column whose direction disagrees with its sign, or at a non-finite
    number; :func:`_lasso` then solves the penalty from the previous solution, and the
    homotopy restarts from the result when its active block passes the pivot rule. Past
    ``_KNOTS_PER_COLUMN * q + _KNOTS_EXTRA`` knots, the rest of the path is solved by
    :func:`_lasso` from each previous solution, with one active-set factor. So a homotopy
    defect costs time, never acceptance.

    The two ``q^2`` buffers of the homotopy are released before every :func:`_lasso` call and
    allocated again for the restart, so a fallback never holds them beside its own (plan
    section 3.4). ``accept``, when given, receives each penalty, its solution and the
    solution's optimality residual as the solution is accepted, and may raise. ``counts``
    adds the path's work; ``trace`` records the state after every knot and at every grid
    penalty before its fixed-support solve (``kind`` ``"grid"``), for the tests.
    """
    q = int(linear.size)
    counts = _PathCounts() if counts is None else counts
    record: list[dict[str, Any]] | None = [] if trace else None
    limit = _KNOTS_PER_COLUMN * q + _KNOTS_EXTRA
    state = _Homotopy(gram, linear, counts)
    live = state.rebuild(np.zeros(q))
    stopped = False
    factor: _ActiveCholesky | None = None
    previous = np.zeros(q)
    solutions: list[FloatArray] = []
    candidates: list[FloatArray | None] = []
    for value in grid:
        target = float(value)
        slack = _slack(linear, target)
        candidate: FloatArray | None = None
        if live:
            outcome = state.run(target, limit, record)
            if outcome == "reached":
                if record is not None:
                    record.append(state.snapshot("grid"))
                state.refresh(target)
                candidate = state.point()
            else:
                counts.bails += 1
                live = False
                stopped = outcome == "cap"
        candidates.append(candidate)
        residual = np.inf if candidate is None else _optimality(gram, linear, target, candidate)
        if candidate is not None and residual <= slack:
            counts.raw_accepts += 1
            solution = candidate
        else:
            state.release()
            if candidate is None:
                counts.fallback_solves += 1
                start = previous
            else:
                counts.polished_accepts += 1
                start = candidate
            if stopped and factor is None:
                # The rest of the path: warm starts down the grid with one active-set factor.
                factor = _ActiveCholesky(gram)
            steps = [0]
            solution = _lasso(gram, linear, target, start, steps, factor)
            counts.polish_steps += steps[0]
            residual = _optimality(gram, linear, target, solution)
            if not stopped:
                live = state.rebuild(solution)
                state.lam = target
                counts.restarts += int(live)
                counts.rebuild_failures += int(not live)
                if not live:
                    state.release()
        if accept is not None:
            accept(target, solution, residual)
        solutions.append(solution)
        previous = solution
    return _HomotopyRun(solutions, candidates, counts, record)


def _lasso(
    gram: FloatArray,
    linear: FloatArray,
    penalty: float,
    start: FloatArray,
    steps: list[int] | None = None,
    factor: _ActiveCholesky | None = None,
) -> FloatArray:
    """Minimize ``c'Gc / 2 - b'c + lambda |c|_1`` to the slack of :func:`_slack`.

    Feature-sign search (:func:`_feature_sign`) runs first. In floating point it can stop
    short of the optimality conditions, for example when it can no longer lower the
    objective, or cycle between supports wider and narrower than the rank of ``G``, where its
    active-set solve is undefined. The problem is convex and always has a solution for
    ``lambda > 0``, so a stall is a solver failure: after :data:`_FEATURE_SIGN_STEPS` steps
    the search continues by the semismooth Newton method of :func:`_newton`, and the point
    with the smaller optimality residual is returned. Newton starts from whichever of the
    search's start and its result has the smaller residual: on a support wider than the rank
    the search can step along a null direction of its singular solve, accepted on an
    objective comparison below rounding, and end orders of magnitude further from the
    solution than it began (audit finding X141-F1). ``steps``, when given, receives the
    number of active-set steps feature-sign search took; ``factor`` is passed to it.
    """
    c = _feature_sign(gram, linear, penalty, start, steps, factor)
    slack = _slack(linear, penalty)
    residual = _optimality(gram, linear, penalty, c)
    if residual <= slack:
        return c
    begin = np.asarray(start, dtype=float)
    if not _optimality(gram, linear, penalty, begin) < residual:
        begin = c
    fallback = _newton(gram, linear, penalty, begin)
    return fallback if _optimality(gram, linear, penalty, fallback) < residual else c


#: The most active-set steps of feature-sign search at one penalty before the Newton method
#: of :func:`_newton` takes over. A step count, not a stall test on the objective, keeps the
#: hand-over the same on every machine.
_FEATURE_SIGN_STEPS = 64

#: The proximal parameter of :func:`_newton`'s first outer step, its growth per outer step
#: and its cap. They are dimensionless because the standardized ``G`` has a unit diagonal.
_SIGMA_START = 1.0
_SIGMA_GROWTH = 10.0
_SIGMA_MAX = 1e7

#: The most outer (proximal point) steps, Newton steps per outer step and step halvings of
#: the line search in :func:`_newton`.
_NEWTON_OUTER = 60
_NEWTON_INNER = 50
_NEWTON_HALVINGS = 40

#: The most correction steps of the fixed-support refinement :func:`_refine`.
_REFINE_STEPS = 60


def _soft(values: FloatArray, threshold: float) -> FloatArray:
    """The soft threshold ``sign(v) max(|v| - t, 0)``."""
    return np.asarray(np.sign(values) * np.maximum(np.abs(values) - threshold, 0.0), dtype=float)


def _shifted_factor(gram: FloatArray, active: IntArray, sigma: float) -> Any:
    """The Cholesky factor of ``G_JJ + I / sigma``, positive definite on any support.

    The shift is what makes a support wider than the rank of ``G`` solvable; without it the
    factorization of such a support fails.
    """
    shifted = gram[np.ix_(active, active)]
    shifted[np.diag_indices_from(shifted)] += 1.0 / sigma
    return scipy.linalg.cho_factor(shifted, lower=True, overwrite_a=True, check_finite=False)


def _refine(
    gram: FloatArray,
    linear: FloatArray,
    penalty: float,
    x: FloatArray,
    sigma: float,
    slack: float,
) -> FloatArray | None:
    """Polish ``x`` on its own support and signs to the slack, or ``None``.

    The proximal point iteration ``c_J += (G_JJ + I / sigma)^{-1} (b_J - lambda s - G_JJ c_J)``
    for the quadratic on the support ``J`` with signs ``s``. It contracts by
    ``1 / (1 + sigma mu)`` along each eigen-direction of ``G_JJ`` with eigenvalue
    ``mu > 0``. Along the null space of ``G_JJ`` it moves by ``sigma`` times the residual's
    component there, which is not zero when the signs disagree with a dependency of the
    support; the iterate then drifts until a sign changes, and the sign check returns
    ``None``.
    It removes the cancellation error of the outer step's soft threshold, whose argument
    carries ``sigma`` times the gradient. A sign change, or a point that misses the
    optimality conditions on any column, gives ``None``, so a wrong support costs one
    factorization and never a wrong answer.
    """
    active = np.flatnonzero(x)
    if not active.size:
        return None
    signs = np.sign(x[active])
    try:
        factor = _shifted_factor(gram, active, sigma)
    except np.linalg.LinAlgError:
        return None
    c = x.copy()
    target = linear[active] - penalty * signs
    sub = gram[np.ix_(active, active)]
    for _ in range(_REFINE_STEPS):
        rho = target - sub @ c[active]
        if float(np.max(np.abs(rho))) <= slack:
            return c if _optimality(gram, linear, penalty, c) <= slack else None
        c[active] += scipy.linalg.cho_solve(factor, rho, check_finite=False)
        if np.any(np.sign(c[active]) != signs):
            return None
    return None


def _newton(gram: FloatArray, linear: FloatArray, penalty: float, start: FloatArray) -> FloatArray:
    r"""Minimize ``c'Gc / 2 - b'c + lambda |c|_1`` by a semismooth Newton augmented Lagrangian.

    The method of Li, Sun and Toh (2018) written on the Gram matrix alone. Its outer loop is
    the proximal point algorithm (Rockafellar 1976): from ``x``,
    ``x+ = argmin c'Gc/2 - b'c + lambda |c|_1 + |c - x|^2 / (2 sigma)``. Writing
    ``G = Z'Z`` and ``b = Z'y`` (neither formed), the inner problem's dual in the residual
    ``Z u - y`` is minimized over ``u`` by Newton's method, with
    ``p(u) = S_{sigma lambda}(x - sigma (G u - b))`` and
    ``psi(u) = u'Gu / 2 + |p(u)|^2 / (2 sigma)``. With ``w = u - p`` and ``J`` the support
    of ``p``, the Woodbury identity gives the Newton direction ``delta = -w + E_J z`` with
    ``z = (G_JJ + I / sigma)^{-1} (G w)_J``, and an Armijo search along it. At the inner
    optimum ``x+ = p``. The only matrix factored is ``G_JJ + I / sigma``
    (:func:`_shifted_factor`), positive definite for any support, so a support wider than
    the rank of ``G``, where feature-sign search's solve is undefined, costs nothing
    special: the method's convergence theorem needs neither full rank nor a unique solution
    (Li, Sun and Toh 2018, Theorem 2, under its summable stopping criterion; Rockafellar's 1976
    rate theorems assume a unique solution). This code stops by step caps instead, so the
    optimality check of :func:`_slack` decides whether a point is accepted.

    After each outer step the iterate is refined on its support (:func:`_refine`). If no
    point meets the slack of :func:`_slack` within :data:`_NEWTON_OUTER` steps, the exact
    solve on the best point's support of :func:`_support_solution`, which handles a single
    nearly dependent direction, is tried once; otherwise the best point is returned and the
    caller's tolerance decides.
    """
    slack = _slack(linear, penalty)
    x = np.array(start, dtype=float)
    best, best_residual = x.copy(), _optimality(gram, linear, penalty, x)
    if best_residual <= slack:
        return best
    u = x.copy()
    gu = _gradient(gram, linear, u) + linear
    sigma = _SIGMA_START
    scale = max(float(np.max(np.abs(linear))), penalty)

    def value(gu_: FloatArray, u_: FloatArray) -> tuple[float, FloatArray]:
        p_ = _soft(x - sigma * (gu_ - linear), sigma * penalty)
        return 0.5 * float(u_ @ gu_) + float(p_ @ p_) / (2.0 * sigma), p_

    for _ in range(_NEWTON_OUTER):
        val, p = value(gu, u)
        for _ in range(_NEWTON_INNER):
            active = np.flatnonzero(p)
            w = u - p
            gw = gu - gram[:, active] @ p[active]
            if not float(w @ gw) > (1e-14 * scale) ** 2:
                break
            delta, gdelta = -w, -gw
            if active.size:
                try:
                    factor = _shifted_factor(gram, active, sigma)
                except np.linalg.LinAlgError:
                    # Rounding can make the shifted block indefinite only when 1 / sigma is
                    # below its rounding; the outer step then ends here.
                    break
                z = scipy.linalg.cho_solve(factor, gw[active], check_finite=False)
                del factor
                delta[active] += z
                gdelta = gdelta + gram[:, active] @ z
            slope = float(w @ gdelta)
            step = 1.0
            trial_u, trial_gu = u + delta, gu + gdelta
            trial_val, trial_p = value(trial_gu, trial_u)
            for _ in range(_NEWTON_HALVINGS):
                if trial_val <= val + 1e-4 * step * slope:
                    break
                step *= 0.5
                trial_u, trial_gu = u + step * delta, gu + step * gdelta
                trial_val, trial_p = value(trial_gu, trial_u)
            if not trial_val < val:
                break
            u, gu, val, p = trial_u, trial_gu, trial_val, trial_p
        x = p
        residual = _optimality(gram, linear, penalty, x)
        if residual < best_residual:
            best, best_residual = x.copy(), residual
        if residual <= slack:
            return x
        refined = _refine(gram, linear, penalty, x, sigma, slack)
        if refined is not None:
            return refined
        sigma = min(sigma * _SIGMA_GROWTH, _SIGMA_MAX)
    exact = _support_solution(
        gram, linear, penalty, np.sign(best), np.flatnonzero(best), slack, set()
    )
    return best if exact is None else exact


class _ActiveCholesky:
    """A Cholesky factor of ``G`` on an active set, kept across feature-sign steps.

    Feature-sign search changes its active set by one entering column, or by the columns a
    step drops at zero, so the factor ``R`` of ``G_AA = R'R`` is updated rather than
    refactored: a column enters by one column of ``R`` (``O(a^2)``), and leaves by Givens
    rotations that restore the triangle (``O(a^2)``), where an LU solve of ``G_AA`` costs
    ``O(a^3)`` (X154-F2, the plan's first remedy for a missed run-time cell). ``R`` is kept
    upper triangular and row-major, which LAPACK reads as the lower factor without a copy.
    The factor keeps its own column order; :meth:`solve` maps to the sorted active set.
    Where ``G_AA`` is not positive definite beyond rounding the factor is unavailable and
    the caller solves ``G_AA`` as before.
    """

    #: Refactor from scratch after this many updates, so rounding cannot accumulate, or
    #: when more than this share of the columns change at once.
    REFRESH = 64
    CHANGED_SHARE = 0.25
    #: The smallest squared pivot, relative to its column's diagonal entry of ``G``.
    PIVOT = 1e-12

    def __init__(self, gram: FloatArray) -> None:
        self.gram = gram
        self.index = np.empty(0, dtype=np.int64)
        self.upper = np.zeros((0, 0))
        self.updates = 0
        self.valid = True

    def _refactor(self, active: IntArray) -> None:
        self.index = np.array(active, dtype=np.int64)
        self.updates = 0
        try:
            block = self.gram[np.ix_(active, active)]
            self.upper = scipy.linalg.cholesky(block, lower=False, check_finite=False)
            self.valid = bool(
                np.all(np.isfinite(self.upper))
                and np.all(np.diag(self.upper) ** 2 > self.PIVOT * np.diag(block))
            )
        except np.linalg.LinAlgError:
            self.valid = False

    def _add(self, j: int) -> None:
        a = self.index.size
        column = (
            scipy.linalg.solve_triangular(
                self.upper, self.gram[self.index, j], trans="T", check_finite=False
            )
            if a
            else np.zeros(0)
        )
        pivot = float(self.gram[j, j] - column @ column)
        # A pivot at rounding level marks a column dependent on the factor's: the caller
        # then solves G_AA as before, so a degenerate block behaves as it did.
        if not (pivot > self.PIVOT * self.gram[j, j] and np.isfinite(pivot)):
            self.valid = False
            return
        upper = np.zeros((a + 1, a + 1))
        upper[:a, :a] = self.upper
        upper[:a, a] = column
        upper[a, a] = np.sqrt(pivot)
        self.upper = upper
        self.index = np.append(self.index, j)

    def _remove(self, position: int) -> None:
        # Dropping column ``position`` leaves an upper Hessenberg matrix; Givens rotations of
        # the row pairs (k, k + 1) zero its subdiagonal, and the last row is then zero. LAPACK
        # applies them (``qr_delete``, which also rotates a throwaway identity ``Q``); a
        # diagonal entry it leaves negative is flipped with its row, which keeps ``R'R``.
        a = self.upper.shape[0]
        _, upper = scipy.linalg.qr_delete(
            np.eye(a), self.upper, position, which="col", check_finite=False
        )
        upper = upper[:-1]
        upper *= np.where(np.diag(upper) < 0.0, -1.0, 1.0)[:, None]
        self.upper = np.ascontiguousarray(upper)
        self.index = np.delete(self.index, position)

    def follow(self, active: IntArray) -> bool:
        """Bring the factor to the columns ``active``; whether it is available."""
        held = set(self.index.tolist())
        wanted = set(active.tolist())
        leaving = [p for p, j in enumerate(self.index) if j not in wanted]
        entering = [j for j in active if j not in held]
        changed = len(leaving) + len(entering)
        if (
            not self.valid
            or self.updates + changed > self.REFRESH
            or changed > self.CHANGED_SHARE * max(active.size, 1) + 1
        ):
            self._refactor(active)
            return self.valid
        for position in reversed(leaving):
            self._remove(position)
        for j in entering:
            self._add(int(j))
            if not self.valid:
                return False
        self.updates += changed
        return True

    def order(self, active: IntArray) -> IntArray:
        """The positions in ``active`` (sorted) of the factor's columns."""
        return np.asarray(np.searchsorted(active, self.index), dtype=np.int64)

    def solve(self, active: IntArray, rhs: FloatArray) -> FloatArray:
        where = self.order(active)
        inner = scipy.linalg.solve_triangular(self.upper, rhs[where], trans="T", check_finite=False)
        out = np.empty_like(rhs)
        out[where] = scipy.linalg.solve_triangular(self.upper, inner, check_finite=False)
        return out

    def curvature(self, active: IntArray, direction: FloatArray) -> float:
        """``d' G_AA d`` as ``|R d|^2``."""
        projected = self.upper @ direction[self.order(active)]
        return float(projected @ projected)


def _active_solve(sub: FloatArray, rhs: FloatArray) -> FloatArray:
    """Solve the quadratic on an active set, by least squares when it is singular."""
    try:
        return np.asarray(np.linalg.solve(sub, rhs), dtype=float)
    except np.linalg.LinAlgError:
        return np.asarray(np.linalg.lstsq(sub, rhs, rcond=None)[0], dtype=float)


def _lasso_objective_at(
    current: FloatArray, gradient: FloatArray, linear: FloatArray, penalty: float
) -> float:
    """The objective at ``c`` from its active block: ``c'Gc / 2 = c'(g + b) / 2``."""
    return float(0.5 * current @ (gradient + linear) - linear @ current) + penalty * float(
        np.sum(np.abs(current))
    )


def _segment_values(
    curvature: float,
    linear: FloatArray,
    gradient: FloatArray,
    current: FloatArray,
    direction: FloatArray,
    crossing: FloatArray,
    t: FloatArray,
    penalty: float,
) -> tuple[FloatArray, FloatArray]:
    """The objective at the points ``c + t d`` of a feature-sign segment, in closed form.

    With ``g = G c - b`` at ``c`` the quadratic part at ``c + t d`` is its value at ``c``
    plus ``t g'd + t^2 d'G d / 2``, so one curvature ``d'G d`` serves every crossing (audit
    finding X154-F2). A coefficient that crosses zero at the step is set to exactly zero, and
    the l1 term is taken at the points so set. All arrays are on the active set; the result
    is the values and the points.
    """
    base = float(0.5 * current @ (gradient + linear) - linear @ current)
    slope = float(gradient @ direction)
    # At most two (t, active) arrays at a time: the points, and their absolute values.
    points = np.multiply.outer(t, direction)
    points += current
    points[crossing[None, :] == t[:, None]] = 0.0
    values = base + t * slope + 0.5 * t**2 * curvature + penalty * np.sum(np.abs(points), axis=1)
    return values, points


def _feature_sign(
    gram: FloatArray,
    linear: FloatArray,
    penalty: float,
    start: FloatArray,
    steps: list[int] | None = None,
    factor: _ActiveCholesky | None = None,
) -> FloatArray:
    """Minimize ``c'Gc / 2 - b'c + lambda |c|_1`` exactly by feature-sign search.

    The active-set method of Lee, Battle, Raina and Ng (2007, Algorithm 1), started from
    ``start``, the solution at the previous penalty of the grid. Each step solves the
    quadratic on the active set with its signs fixed and moves to the lowest objective among
    that solution and the points where an active coefficient crosses zero. A zero
    coefficient whose gradient exceeds the penalty joins the active set, with the sign that
    lowers the objective, only once the active coefficients meet their optimality
    conditions, as the algorithm's step 4 requires. Entering a coefficient while the active
    set is still off its optimum lets two near-collinear columns trade places forever, each
    step lowering the objective by less than the last. When the entering coefficient's sign
    flips in the active-set solution and no point of the segment descends, an exact
    coordinate step on the entering coefficient is taken instead, and when a coefficient
    crosses zero too early in the segment to lower the objective in floating point, the
    search moves to that crossing and drops it. The search ends when the optimality
    conditions hold to the slack of :func:`_slack`, or when it can make no progress; the
    caller checks them again. ``factor``, when given, keeps the active block's Cholesky
    factor across the steps and across the calls of one path (:class:`_ActiveCholesky`).
    """
    c = np.array(start, dtype=float)
    slack = _slack(linear, penalty)
    factor = _ActiveCholesky(gram) if factor is None else factor
    for iteration in range(_FEATURE_SIGN_STEPS):
        if steps is not None:
            steps[0] = iteration
        gradient = _gradient(gram, linear, c)
        signs = np.sign(c)
        active = np.flatnonzero(signs)
        settled = active.size == 0 or bool(
            np.max(np.abs(gradient[active] + penalty * signs[active])) <= slack
        )
        entering = -1
        zero = c == 0.0
        if settled and np.any(zero):
            candidates = np.where(zero, np.abs(gradient), -np.inf)
            j = int(np.argmax(candidates))
            if candidates[j] > penalty + slack:
                signs[j] = -np.sign(gradient[j])
                entering = j
        if settled and entering < 0:
            return c
        active = np.flatnonzero(signs)
        rhs = linear[active] - penalty * signs[active]
        factored = factor.follow(active)
        if factored:
            target = factor.solve(active, rhs)
        else:
            sub = gram[np.ix_(active, active)]
            target = _active_solve(sub, rhs)
        current = c[active]
        direction = target - current
        curvature = (
            factor.curvature(active, direction)
            if factored
            else float(direction @ (sub @ direction))
        )
        moving = (current != 0.0) & (direction != 0.0)
        crossing = np.full(current.size, np.inf)
        crossing[moving] = -current[moving] / direction[moving]
        ts = np.unique(np.append(crossing[(crossing > 0.0) & (crossing < 1.0)], 1.0))
        best, best_value = (
            c,
            _lasso_objective_at(current, gradient[active], linear[active], penalty),
        )
        # A chunk's points and their absolute values fit in _SEGMENT_BYTES together.
        chunk = max(1, _SEGMENT_BYTES // (16 * max(current.size, 1)))
        for first in range(0, ts.size, chunk):
            t = ts[first : first + chunk]
            values, points = _segment_values(
                curvature,
                linear[active],
                gradient[active],
                current,
                direction,
                crossing,
                t,
                penalty,
            )
            lowest = int(np.argmin(values))
            if values[lowest] < best_value:
                best = np.zeros_like(c)
                best[active] = points[lowest]
                best_value = float(values[lowest])
            del values, points
        if best is c and entering < 0:
            if ts[0] >= 1.0:
                return c
            # A coefficient crosses zero at a step too short to lower the objective in
            # floating point. Moving to that crossing drops it from the active set.
            best = np.zeros_like(c)
            point = current + ts[0] * direction
            point[crossing == ts[0]] = 0.0
            best[active] = point
        elif best is c:
            # The entering coefficient's sign flipped in the active-set solution, so the
            # segment holds no descent. An exact coordinate step on it always descends,
            # because its gradient exceeds the penalty.
            best = c.copy()
            excess = abs(gradient[entering]) - penalty
            best[entering] = -np.sign(gradient[entering]) * excess / gram[entering, entering]
        c = best
    return c


#: The ratio of the smallest to the largest singular value of a support's Gram block at
#: or below which its columns count as dependent (the square root of machine epsilon).
_DEPENDENT = float(np.sqrt(np.finfo(float).eps))

#: The smallest share of a null direction, relative to its largest entry, that marks a
#: column of a dependent support as one of the dependent columns.
_DEPENDENT_SHARE = 1e-6


def _support_solution(
    gram: FloatArray,
    linear: FloatArray,
    penalty: float,
    signs: FloatArray,
    active: IntArray,
    slack: float,
    searched: set[bytes] | None = None,
) -> FloatArray | None:
    """The exact lasso solution with support ``active`` and these signs, if there is one.

    The quadratic is solved on ``active`` with the signs fixed, and the point is returned
    when its signs agree and it meets the optimality conditions to the slack of
    :func:`_slack`; otherwise the result is ``None``.

    When the columns of ``active`` are nearly dependent, as two near-duplicate dictionary
    columns are, the restricted quadratic is nearly flat along the null direction of its
    Gram block while its linear term generally is not. Its minimizer then lies far along
    that direction, past the point where a coefficient reaches zero, or does not exist in
    floating point, so the solution lies on a support without one of the dependent columns.
    With exactly one such direction, each support without one of its columns is solved, the
    columns with the largest share of the direction first, and a point is returned only once
    it meets the conditions; that costs at most one solve per column, and a support and signs
    already searched in ``searched`` are not searched again. A support with several
    near-null directions, as in a design with more columns than rows, is not searched,
    since its subsets grow factorially with their number. :func:`_newton` calls this once,
    as its last resort: a proximal method moves along a direction of curvature near zero
    (two columns ``1e-8`` apart have curvature ``1e-16`` along their difference) by steps
    too small to cross it.
    """
    polished = np.zeros_like(signs)
    if not active.size:
        return polished if _optimality(gram, linear, penalty, polished) <= slack else None
    sub = gram[np.ix_(active, active)]
    rhs = linear[active] - penalty * signs[active]
    polished[active], _, _, singular = np.linalg.lstsq(sub, rhs, rcond=None)
    consistent = np.all(np.sign(polished[active]) == signs[active])
    if consistent and _optimality(gram, linear, penalty, polished) <= slack:
        return polished
    if searched is None or np.count_nonzero(singular <= _DEPENDENT * singular[0]) != 1:
        return None
    key = active.tobytes() + signs[active].tobytes()
    if key in searched:
        return None
    searched.add(key)
    # The null direction is the eigenvector of the smallest eigenvalue of the symmetric
    # block; one eigenvector, not a full SVD, so the search holds about two copies of the
    # block, and both are released before the recursion (X141 plan review 7).
    null = scipy.linalg.eigh(sub, subset_by_index=[0, 0], check_finite=False)[1][:, 0]
    del sub, rhs
    share = np.abs(null)
    for k in np.argsort(-share, kind="stable"):
        if share[k] <= _DEPENDENT_SHARE * share.max():
            break
        found = _support_solution(gram, linear, penalty, signs, np.delete(active, k), slack)
        if found is not None:
            return found
    return None


def penalty_grid(
    basis: FloatArray, multiplier: FloatArray, response: FloatArray, n_unpenalized: int
) -> FloatArray:
    """``cv.glmnet``'s default penalty grid for the R-loss lasso.

    ``lambda_max`` is the smallest penalty at which every penalized coefficient is zero.
    The grid holds 100 log-spaced values from ``lambda_max`` down to ``lambda_max * ratio``,
    with ``ratio = 1e-4`` when the rows are at least as many as the columns and ``1e-2``
    otherwise. With no penalized column that varies, or a response orthogonal to every
    penalized column, the grid is ``[0]``.

    Parameters
    ----------
    basis : ndarray of float
        The ``(n, J)`` dictionary columns.
    multiplier : ndarray of float
        ``A - g`` or ``S - Pi`` on each row.
    response : ndarray of float
        The pseudo-response on each row, such as ``Y - theta``.
    n_unpenalized : int
        The number of leading columns that carry no penalty.

    Returns
    -------
    ndarray of float
        The penalties, strictly decreasing.
    """
    return _RLoss(basis, multiplier, response, n_unpenalized).grid()


def lasso_solutions(
    basis: FloatArray,
    multiplier: FloatArray,
    response: FloatArray,
    n_unpenalized: int,
    grid: Sequence[float] | FloatArray,
) -> list[LassoSolution]:
    r"""Solve the R-loss lasso at each penalty of a grid.

    The objective at penalty ``lambda`` is

    .. math::

        \frac{1}{2N} \sum_i \{r_i - m_i \phi_i^\top b\}^2 + \lambda \sum_{j \ge k} s_j |b_j|,
        \qquad N = \sum_i m_i^2,

    with ``s_j`` the standard deviation of column ``j`` under the weights ``m^2``. A penalized
    column that is constant on the rows takes no coefficient. The leading ``k`` columns are
    partialled out exactly. Along the penalty grid, the LARS-lasso homotopy (Efron, Hastie,
    Johnstone and Tibshirani 2004, Section 3.1) proposes the solution at each penalty, and
    it is accepted when it meets the optimality conditions. Otherwise, and where dependent
    or tied columns stop the homotopy (Tibshirani 2013, Section 3), feature-sign search, an
    active-set method that solves exactly on the active columns and their signs, continues;
    where the search stalls short of the optimality conditions, a semismooth Newton augmented
    Lagrangian method continues from it. Every solution is checked against the optimality
    conditions. A penalty of 0 gives least squares.

    Parameters
    ----------
    basis : ndarray of float
        The ``(n, J)`` dictionary columns.
    multiplier : ndarray of float
        ``A - g`` or ``S - Pi`` on each row.
    response : ndarray of float
        The pseudo-response on each row.
    n_unpenalized : int
        The number of leading columns that carry no penalty.
    grid : sequence of float
        The penalties, strictly decreasing.

    Returns
    -------
    list of LassoSolution
        One solution per penalty, with its Karush-Kuhn-Tucker residual.
    """
    return _RLoss(basis, multiplier, response, n_unpenalized).solve(np.asarray(grid, float))


def kkt_residual(
    basis: FloatArray,
    multiplier: FloatArray,
    response: FloatArray,
    n_unpenalized: int,
    solution: LassoSolution,
) -> float:
    """The Karush-Kuhn-Tucker residual of a solution of the R-loss lasso.

    The largest of: the absolute gradient in an unpenalized coefficient; for a nonzero
    penalized coefficient on the standardized scale, ``|gradient + lambda sign(b)|``; for a
    zero one, ``max(0, |gradient| - lambda)``.

    Parameters
    ----------
    basis : ndarray of float
        The ``(n, J)`` dictionary columns.
    multiplier : ndarray of float
        ``A - g`` or ``S - Pi`` on each row.
    response : ndarray of float
        The pseudo-response on each row.
    n_unpenalized : int
        The number of leading columns that carry no penalty.
    solution : LassoSolution
        The solution to check, on the original scale of ``basis``.

    Returns
    -------
    float
        The residual.
    """
    problem = _RLoss(basis, multiplier, response, n_unpenalized)
    return problem.kkt(np.asarray(solution.coef, dtype=float), solution.penalty)


def _held_out_loss(
    columns: _Columns, multiplier: FloatArray, response: FloatArray, path: list[FloatArray]
) -> FloatArray:
    """``sum (r - m phi'b)^2`` on the held rows for each coefficient vector of a path.

    Each distinct vector is scored once, by one matrix-vector product per block of rows in
    row order, so identical solutions (common at the top of the grid, where only the
    unpenalized coefficients are nonzero) get bit-identical losses and the choice of the
    largest penalty among exact ties is kept (X141).
    """
    distinct: dict[bytes, int] = {}
    owner = np.empty(len(path), dtype=np.int64)
    vectors: list[FloatArray] = []
    for index, coef in enumerate(path):
        key = np.ascontiguousarray(coef).tobytes()
        if key not in distinct:
            distinct[key] = len(vectors)
            vectors.append(coef)
        owner[index] = distinct[key]
    totals = np.zeros(len(vectors))
    for where, block in columns.blocks():
        m, r = multiplier[where], response[where]
        for j, coef in enumerate(vectors):
            fitted = m * (block @ coef)
            totals[j] += float(np.sum((r - fitted) ** 2))
        del block
    return np.asarray(totals[owner], dtype=float)


def _not_optimal(penalty: float, residual: float, tolerance: float) -> None:
    raise CapabilityError(
        f"The working-model lasso did not reach its optimality tolerance at penalty "
        f"{penalty:.3g}: the Karush-Kuhn-Tucker residual is {residual:.3g}, "
        f"above {tolerance:.3g}. The declared dictionary is too collinear or too "
        "large for these rows.",
        reason=RefusalReason.INVALID_DECLARATION,
        alternative=(
            "Pass a smaller or less collinear dictionary as "
            "AdaptiveTMLEMethod(working_basis=...), for example a scikit-learn transformer "
            "with fewer knots and no pairwise products."
        ),
    )


def select_working_model(
    basis: FloatArray | _Columns,
    multiplier: FloatArray,
    response: FloatArray,
    n_unpenalized: int,
    inner: IntArray,
    *,
    workers: int = 1,
) -> Selection:
    """Choose a working model by the cross-validated R-loss lasso.

    The grid comes from :func:`penalty_grid` on every row. Inner fold ``k`` solves the
    lasso of :func:`lasso_solutions` on the rows outside it and scores the rows inside it by
    ``sum (r - m phi'b)^2``. The risk at a penalty is that sum over the folds divided by
    ``sum m^2``, and the chosen penalty is the largest that attains the smallest risk, as
    ``cv.glmnet``'s ``lambda.min``.

    Parameters
    ----------
    basis : ndarray of float or _Columns
        The ``(n, J)`` dictionary columns on the selection rows, or a source that builds
        them a block of rows at a time.
    multiplier : ndarray of float
        ``A - g`` or ``S - Pi`` on each selection row.
    response : ndarray of float
        The pseudo-response on each selection row.
    n_unpenalized : int
        The number of leading columns that carry no penalty.
    inner : ndarray of int
        The inner fold of each selection row.
    workers : int, default=1
        The processes the inner fold paths may use when the problem has at least
        :data:`_PARALLEL_PATH_WIDTH` columns. The parent assembles up to ``workers`` fold
        problems at a time and each worker solves one path on one thread, so the result is
        the serial one bit for bit (X141 F2 stage C).

    Returns
    -------
    Selection
        The chosen penalty, the selected columns and the cross-validated risk.

    Raises
    ------
    CapabilityError
        When the solution at the chosen penalty misses the Karush-Kuhn-Tucker tolerance.
    """
    assignment = np.asarray(inner, dtype=np.int64)
    columns = _as_columns(basis)
    multiplier = np.asarray(multiplier, dtype=float)
    response = np.asarray(response, dtype=float)
    # Two streamed passes give every fold's moments; each problem below sums them (X141 F2
    # stage B). One assembled problem is held at a time.
    moments = _FoldMoments(columns, multiplier, response, n_unpenalized, assignment)
    problem = _RLoss.from_moments(moments, None)
    grid = problem.grid()
    total = problem.total
    del problem
    loss = np.zeros(grid.size)
    inexact, worst = 0, 0.0
    if grid.size > 1 and workers > 1 and columns.width >= _PARALLEL_PATH_WIDTH:
        folds = list(moments.folds)
        for start in range(0, len(folds), workers):
            # Up to ``workers`` problems are assembled here, in fold order, and solved in
            # workers; an assembly error stops the round after the folds before it, and
            # _in_order raises the first error in fold order.
            problems: list[_RLoss] = []
            failed: Exception | None = None
            for fold in folds[start : start + workers]:
                try:
                    problems.append(_RLoss.from_moments(moments, fold).slim())
                except Exception as error:
                    failed = error
                    break
            solved = _in_order(_fold_path, [(problem, grid) for problem in problems], workers)
            del problems
            if failed is not None:
                raise failed
            for fold, (path, sub_inexact, sub_worst) in zip(
                folds[start : start + workers], solved, strict=False
            ):
                held = assignment == fold
                inexact, worst = inexact + sub_inexact, max(worst, sub_worst)
                loss += _held_out_loss(columns.take(held), multiplier[held], response[held], path)
    elif grid.size > 1:
        for fold in moments.folds:
            held = assignment == fold
            sub = _RLoss.from_moments(moments, fold)
            # Each fold path checks every solution against the tolerance (_RLoss.path).
            path = sub.path(grid)
            inexact, worst = inexact + sub.inexact, max(worst, sub.worst)
            del sub
            loss += _held_out_loss(columns.take(held), multiplier[held], response[held], path)
    risk = loss / total
    # The full problem again, from the same moments, so identical to the one above; the
    # fold moments are released before its path.
    problem = _RLoss.from_moments(moments, None)
    del moments
    index = int(np.flatnonzero(risk == risk.min())[0])
    penalty = float(grid[index])
    coef = problem.path(grid[: index + 1])[-1]
    solution = LassoSolution(penalty, coef, problem.kkt(coef, penalty))
    if not solution.kkt <= problem.tolerance():
        _not_optimal(solution.penalty, solution.kkt, problem.tolerance())
    selected = np.union1d(
        np.arange(problem.k, dtype=np.int64),
        np.flatnonzero(solution.coef[problem.k :] != 0.0).astype(np.int64) + problem.k,
    )
    return Selection(
        solution.penalty,
        selected,
        solution.coef,
        grid,
        risk,
        solution.kkt,
        inexact + problem.inexact,
        max(worst, problem.worst),
    )


@dataclass(frozen=True)
class Refit:
    """A least-squares refit of a working model.

    Parameters
    ----------
    beta : ndarray of float
        The coefficients.
    score : ndarray of float
        The normal-equation residual ``sum_i w_i m_i phi_i (r_i - m_i phi_i'beta)``.
    relative : float
        ``max |score|`` divided by ``max_j sum_i w_i |m_i phi_ij r_i|``.
    """

    beta: FloatArray
    score: FloatArray
    relative: float


def relaxed_refit(
    basis: FloatArray,
    multiplier: FloatArray,
    response: FloatArray,
    weights: FloatArray,
    *,
    where: str = "The refit",
) -> Refit:
    """Refit a working model by weighted least squares of the response on ``m phi``.

    This solves the working model's score equations: ``P U = 0`` for the influence function
    ``U`` of its coefficients, under the measure the weights define.

    Parameters
    ----------
    basis : ndarray of float
        The ``(n, J)`` selected columns.
    multiplier : ndarray of float
        ``A - g`` or ``S - Pi`` on each row.
    response : ndarray of float
        The pseudo-response on each row.
    weights : ndarray of float
        The measure on the rows.
    where : str, default="The refit"
        The subject of the refusal when the columns are collinear.

    Returns
    -------
    Refit
        The coefficients and the score residual.

    Raises
    ------
    CapabilityError
        When the columns are collinear on the rows with positive weight.
    """
    x = np.asarray(multiplier, dtype=float)[:, None] * np.asarray(basis, dtype=float)
    w = np.asarray(weights, dtype=float)
    r = np.asarray(response, dtype=float)
    root = np.sqrt(w)
    if x.shape[1] > int(np.sum((w > 0.0) & np.any(x != 0.0, axis=1))):
        _collinear(where)
    q, factor = np.linalg.qr(root[:, None] * x)
    diagonal = np.abs(np.diag(factor))
    if diagonal.min() <= _RANK_TOLERANCE * max(diagonal.max(), 1e-300):
        _collinear(where)
    beta = scipy.linalg.solve_triangular(factor, q.T @ (root * r))
    score = x.T @ (w * (r - x @ beta))
    scale = float(np.max(np.abs(x).T @ (w * np.abs(r))))
    relative = float(np.max(np.abs(score))) / scale if scale > 0.0 else 0.0
    return Refit(np.asarray(beta, dtype=float), np.asarray(score, dtype=float), relative)


def _collinear(where: str) -> None:
    raise CapabilityError(
        f"{where}: the selected working-model columns are collinear on the rows they are "
        "refitted on, so their coefficients are not identified.",
        reason=RefusalReason.INVALID_DECLARATION,
        alternative="Use fewer folds, or form='pooled'.",
    )


# ----------------------------------------------------------------------- the functional


@dataclass(frozen=True)
class Nuisances:
    """The nuisance values on a set of rows.

    Parameters
    ----------
    g : ndarray of float
        ``P(A = 1 | W)`` on the pooled rows.
    theta : ndarray of float
        ``E(Y | W)``.
    source0 : ndarray of float
        ``Pi(W, 0) = P(S = 1 | W, A = 0)``.
    source1 : ndarray of float
        ``Pi(W, 1) = P(S = 1 | W, A = 1)``; 1 when the external data are controls only.
    qt : ndarray of float
        ``Qt(W, A) = E(Y | W, A)`` at the row's own treatment.
    pibar : ndarray of float
        ``pi(W) = P(S = 1 | W)``.
    q : ndarray of float or None
        ``Q(S, W, A) = E(Y | S, W, A, Delta = 1)`` at the row's own ``(S, A)``, when outcomes
        can be missing.
    g_delta : ndarray of float or None
        ``P(Delta = 1 | S, W, A)``, when outcomes can be missing.
    """

    g: FloatArray
    theta: FloatArray
    source0: FloatArray
    source1: FloatArray
    qt: FloatArray
    pibar: FloatArray
    q: FloatArray | None = None
    g_delta: FloatArray | None = None

    def source_at(self, treatment: FloatArray) -> FloatArray:
        """``Pi(W, A)`` at each row's own treatment.

        Parameters
        ----------
        treatment : ndarray of float
            ``A`` on each row.

        Returns
        -------
        ndarray of float
            ``Pi(W_i, A_i)``.
        """
        return np.where(np.asarray(treatment) == 1.0, self.source1, self.source0)


@dataclass(frozen=True)
class WorkingUnit:
    """One measure's rows, nuisances and selected working-model columns.

    Parameters
    ----------
    outcome : ndarray of float
        ``Y``; any value where it is not observed.
    treatment : ndarray of float
        ``A`` in ``{0, 1}``.
    source : ndarray of float
        ``S`` in ``{0, 1}``.
    observed : ndarray of bool or None
        ``Delta``, or ``None`` when every outcome is observed.
    phi : ndarray of float
        The ``(n, J)`` selected effect columns.
    psi : ndarray of float
        The ``(n, K)`` selected bias columns at the row's own treatment.
    psi0 : ndarray of float
        The bias columns at ``A = 0``.
    psi1 : ndarray of float
        The bias columns at ``A = 1``.
    nuisances : Nuisances
        The nuisance values on the rows.
    weights : ndarray of float
        The measure: the empirical ``1 / n`` of the rows, or a finite law's masses. They
        sum to 1.
    controls_only : bool
        Whether the external data hold controls only.
    """

    outcome: FloatArray
    treatment: FloatArray
    source: FloatArray
    observed: BoolArray | None
    phi: FloatArray
    psi: FloatArray
    psi0: FloatArray
    psi1: FloatArray
    nuisances: Nuisances
    weights: FloatArray
    controls_only: bool


@dataclass(frozen=True)
class InfluenceParts:
    """The components of the influence function of the projection parameter.

    Each array holds one value per row, and :attr:`total` is their sum.

    Parameters
    ----------
    covariate : ndarray of float
        ``tau_1,beta(W) - Psi_w``, or ``S / p (tau_1,beta(W) - Psi_2,w)`` for the trial
        population, with ``tau_1,beta = beta_A'phi - tau#_beta``.
    effect_model : ndarray of float
        ``m_A'U_A``, the effect-model coefficients' term (Lemma 5).
    bias_model : ndarray of float
        ``-m_S'U_S``, the bias-model coefficients' term (Lemma 8).
    source : ndarray of float
        ``-(S - Pi(W, A)) C(W, A)``, times ``pi(W) / p`` for the trial population.
    """

    covariate: FloatArray
    effect_model: FloatArray
    bias_model: FloatArray
    source: FloatArray

    @property
    def total(self) -> FloatArray:
        """The influence function: the sum of the four components."""
        return self.covariate + self.effect_model + self.bias_model + self.source


def pseudo_responses(
    outcome: FloatArray, observed: BoolArray | None, nuisances: Nuisances
) -> tuple[FloatArray, FloatArray]:
    """The responses of the two R-loss regressions.

    Without missing outcomes they are ``Y - theta`` and ``Y - Qt``. With missing outcomes,
    ``Y`` is replaced by its augmented inverse-weighted form
    ``Delta / g_delta (Y - Q) + Q``, whose mean given ``(S, W, A)`` is ``Q``.

    Parameters
    ----------
    outcome : ndarray of float
        ``Y``; any value where it is not observed.
    observed : ndarray of bool or None
        ``Delta``, or ``None``.
    nuisances : Nuisances
        The nuisance values on the rows.

    Returns
    -------
    tuple of ndarray
        The effect-model and bias-model responses.
    """
    y = _augmented(outcome, observed, nuisances)
    return y - nuisances.theta, y - nuisances.qt


def _augmented(outcome: FloatArray, observed: BoolArray | None, nuisances: Nuisances) -> FloatArray:
    y = np.asarray(outcome, dtype=float)
    if observed is None:
        return y
    if nuisances.q is None or nuisances.g_delta is None:
        raise ValueError("missing outcomes need Q(S, W, A) and P(Delta = 1 | S, W, A)")
    seen = np.asarray(observed, dtype=bool)
    correction = np.where(seen, (np.where(seen, y, 0.0) - nuisances.q) / nuisances.g_delta, 0.0)
    return np.asarray(correction + nuisances.q, dtype=float)


def bias_term(
    source0: FloatArray, source1: FloatArray, bias0: FloatArray, bias1: FloatArray
) -> FloatArray:
    """``tau#(W) = Pi(0 | W, 0) tau_S(W, 0) - Pi(0 | W, 1) tau_S(W, 1)`` (Lemma 2).

    With external controls only, ``Pi(0 | W, 1) = 0``, so ``tau_S(W, 1)`` drops out.

    Parameters
    ----------
    source0 : ndarray of float
        ``Pi(1 | W, 0)``.
    source1 : ndarray of float
        ``Pi(1 | W, 1)``.
    bias0 : ndarray of float
        ``tau_S(W, 0)``.
    bias1 : ndarray of float
        ``tau_S(W, 1)``.

    Returns
    -------
    ndarray of float
        ``tau#(W)``.
    """
    return (1.0 - source0) * bias0 - (1.0 - source1) * bias1


def source_covariates(
    g: FloatArray, bias0: FloatArray, bias1: FloatArray, controls_only: bool
) -> tuple[FloatArray, FloatArray]:
    """The arm coefficients of the clever covariate ``C(W, A)`` of the ``Pi`` fluctuation.

    ``C(W, A) = A k_1(W) + (1 - A) k_0(W)`` with ``k_1 = tau_S(W, 1) / g(1 | W)`` and
    ``k_0 = -tau_S(W, 0) / g(0 | W)``, ``g`` the pooled treatment mechanism (Lemma 8). With
    external controls only, ``Pi(W, 1) = 1`` is not fluctuated and ``k_1 = 0``.

    Parameters
    ----------
    g : ndarray of float
        ``g(1 | W)`` on the pooled rows.
    bias0 : ndarray of float
        ``tau_S,beta(W, 0)``.
    bias1 : ndarray of float
        ``tau_S,beta(W, 1)``.
    controls_only : bool
        Whether the external data hold controls only.

    Returns
    -------
    tuple of ndarray
        ``k_0`` and ``k_1``.
    """
    k0 = -bias0 / (1.0 - g)
    k1 = np.zeros_like(k0) if controls_only else bias1 / g
    return k0, k1


def residuals(
    unit: WorkingUnit, beta_a: FloatArray, beta_s: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """The residuals of the two working models in their influence functions.

    ``r_A = Y* - theta - (A - g) beta_A'phi`` and ``r_S = Y* - Qt - (S - Pi) beta_S'psi``,
    with ``Y*`` the augmented outcome of :func:`pseudo_responses`.

    Parameters
    ----------
    unit : WorkingUnit
        The rows.
    beta_a : ndarray of float
        The effect-model coefficients.
    beta_s : ndarray of float
        The bias-model coefficients.

    Returns
    -------
    tuple of ndarray
        ``r_A`` and ``r_S``.
    """
    nu = unit.nuisances
    response_a, response_s = pseudo_responses(unit.outcome, unit.observed, nu)
    multiplier_s = unit.source - nu.source_at(unit.treatment)
    return (
        response_a - (unit.treatment - nu.g) * (unit.phi @ beta_a),
        response_s - multiplier_s * (unit.psi @ beta_s),
    )


def _population_weights(unit: WorkingUnit, population: Population) -> tuple[FloatArray, FloatArray]:
    """The weight of the covariate mean and the factor of the source term, ``(1, 1)`` or
    ``(S / p, pi / p)``."""
    w, s = unit.weights, unit.source
    if population == "pooled":
        return np.ones_like(w), np.ones_like(w)
    if population == "trial":
        share = float(np.sum(w * s))
        return s / share, unit.nuisances.pibar / share
    raise ValueError(f"population must be 'pooled' or 'trial'; got {population!r}")


def target_directions(unit: WorkingUnit, population: Population) -> tuple[FloatArray, FloatArray]:
    """The target directions ``I_A^{-1} m_A`` and ``I_S^{-1} m_S`` under a unit's measure.

    ``I`` and ``m`` are as in :func:`evaluate`: the Hessians ``E[(A - g)^2 phi phi']`` and
    ``E[(S - Pi)^2 psi psi']``, ``m_A = E[phi]`` and
    ``m_S = E[psi(W, 0) Pi(0 | W, 0) - psi(W, 1) Pi(0 | W, 1)]``, with the means taken as
    ``E[S .] / p`` for the trial population. ``m_A' U_A`` is then
    ``(A - g) r_A phi' I_A^{-1} m_A``.

    Parameters
    ----------
    unit : WorkingUnit
        The rows and their measure.
    population : {"pooled", "trial"}
        The covariate population the effect is averaged over.

    Returns
    -------
    tuple of ndarray
        The effect-model and bias-model directions.
    """
    (hessian_a, mean_a), (hessian_s, mean_s) = _information(unit, population)
    return np.linalg.solve(hessian_a, mean_a), np.linalg.solve(hessian_s, mean_s)


def _information(
    unit: WorkingUnit, population: Population
) -> tuple[tuple[FloatArray, FloatArray], tuple[FloatArray, FloatArray]]:
    """The Hessians ``I`` and the means ``m`` of :func:`target_directions`, effect model
    first."""
    nu = unit.nuisances
    w = unit.weights
    weight, _ = _population_weights(unit, population)
    multiplier_a = unit.treatment - nu.g
    multiplier_s = unit.source - nu.source_at(unit.treatment)
    hessian_a = (unit.phi * (w * multiplier_a**2)[:, None]).T @ unit.phi
    hessian_s = (unit.psi * (w * multiplier_s**2)[:, None]).T @ unit.psi
    gap = unit.psi0 * (1.0 - nu.source0)[:, None] - unit.psi1 * (1.0 - nu.source1)[:, None]
    return (hessian_a, (w * weight) @ unit.phi), (hessian_s, (w * weight) @ gap)


def _estimable(basis: FloatArray, multiplier: FloatArray, weights: FloatArray) -> bool:
    """Whether a working model's Hessian ``E[m^2 phi phi']`` is estimable on a unit's rows.

    It is when the rows that carry the model (positive weight, nonzero ``m phi``) number at
    least :data:`VARIANCE_ROWS_PER_COLUMN` per selected column, and the columns are not
    collinear on them by the refit's rank rule (:func:`relaxed_refit`).
    """
    x = multiplier[:, None] * basis
    carried = int(np.sum((weights > 0.0) & np.any(x != 0.0, axis=1)))
    if VARIANCE_ROWS_PER_COLUMN * x.shape[1] > carried:
        return False
    factor = np.linalg.qr(np.sqrt(weights)[:, None] * x, mode="r")
    diagonal = np.abs(np.diag(factor))
    return bool(diagonal.min() > _RANK_TOLERANCE * max(diagonal.max(), 1e-300))


def variance_directions(
    unit: WorkingUnit, population: Population
) -> tuple[FloatArray | None, FloatArray | None]:
    """The directions ``I^{-1} m`` of the CV form's variance under a unit's measure.

    Theorem 2 of arXiv:2405.07186v2 (Appendix C) normalizes the adaptive CV-TMLE by
    ``sigma^2_v = P_0 D_v^2``, the variance of the influence function of fold ``v``'s
    working model at ``P_0``, whose coefficient terms carry ``d_0 = I_0^{-1} m_0``. The fit
    estimates ``d_0`` on every row, with each row's targeted cross-fitted nuisances and the
    fold's selected columns: the largest sample whose nuisances match the ones in ``D_v``'s
    residuals. A direction is ``None`` when its Hessian is not estimable on the rows
    (:data:`VARIANCE_ROWS_PER_COLUMN`, or collinear columns there).

    Parameters
    ----------
    unit : WorkingUnit
        The rows the direction is estimated on, under their measure.
    population : {"pooled", "trial"}
        The covariate population the effect is averaged over.

    Returns
    -------
    tuple of (ndarray or None, ndarray or None)
        The effect-model and bias-model directions.
    """
    nu = unit.nuisances
    (hessian_a, mean_a), (hessian_s, mean_s) = _information(unit, population)
    estimable_a = _estimable(unit.phi, unit.treatment - nu.g, unit.weights)
    estimable_s = _estimable(unit.psi, unit.source - nu.source_at(unit.treatment), unit.weights)
    return (
        np.linalg.solve(hessian_a, mean_a) if estimable_a else None,
        np.linalg.solve(hessian_s, mean_s) if estimable_s else None,
    )


def evaluate(
    unit: WorkingUnit,
    beta_a: FloatArray,
    beta_s: FloatArray,
    population: Population,
    *,
    directions: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[float, InfluenceParts]:
    r"""The projection parameter and its influence function under a unit's measure.

    With ``tau_1,beta(W) = beta_A'phi(W) - tau#_beta(W)``, the estimate is
    ``E[tau_1,beta(W)]`` for ``population="pooled"`` and ``E[S tau_1,beta(W)] / p`` for
    ``"trial"``. The influence function is

    .. math::

        D = c(O) + m_A^\top U_A - m_S^\top U_S - f(W) (S - \Pi(W, A)) C(W, A),

    with ``U_A = I_A^{-1} (A - g) phi r_A`` and ``U_S = I_S^{-1} (S - Pi) psi r_S`` the
    coefficients' influence functions, ``I`` the Hessians ``E[(A - g)^2 phi phi']`` and
    ``E[(S - Pi)^2 psi psi']`` of the two R-losses, and, for the pooled population,
    ``c = tau_1,beta - Psi_w``, ``m_A = E[phi]``,
    ``m_S = E[psi(W, 0) Pi(0 | W, 0) - psi(W, 1) Pi(0 | W, 1)]`` and ``f = 1``. For the
    trial population ``c = S / p (tau_1,beta - Psi_2,w)``, the means are ``E[S .] / p`` and
    ``f = pi(W) / p``.

    Parameters
    ----------
    unit : WorkingUnit
        The rows and their measure.
    beta_a : ndarray of float
        The effect-model coefficients.
    beta_s : ndarray of float
        The bias-model coefficients.
    population : {"pooled", "trial"}
        The covariate population the effect is averaged over.
    directions : tuple of ndarray or None, default=None
        The directions ``I_A^{-1} m_A`` and ``I_S^{-1} m_S``. ``None`` takes them from
        :func:`target_directions` under this unit's measure; ``form="cv"`` passes the
        training rows' directions.

    Returns
    -------
    tuple of (float, InfluenceParts)
        The estimate and the components of its influence function.
    """
    nu = unit.nuisances
    w = unit.weights
    a, s = unit.treatment, unit.source
    observed_source = nu.source_at(a)
    bias0, bias1 = unit.psi0 @ beta_s, unit.psi1 @ beta_s
    effect = unit.phi @ beta_a - bias_term(nu.source0, nu.source1, bias0, bias1)
    residual_a, residual_s = residuals(unit, beta_a, beta_s)
    weight, factor = _population_weights(unit, population)
    direction_a, direction_s = (
        target_directions(unit, population) if directions is None else directions
    )
    k0, k1 = source_covariates(nu.g, bias0, bias1, unit.controls_only)
    clever = np.where(a == 1.0, k1, k0)
    estimate = float(np.sum(w * weight * effect))
    parts = InfluenceParts(
        weight * (effect - estimate),
        (a - nu.g) * residual_a * (unit.phi @ direction_a),
        -(s - observed_source) * residual_s * (unit.psi @ direction_s),
        -factor * (s - observed_source) * clever,
    )
    return estimate, parts


def _bias_rows(unit: WorkingUnit) -> BoolArray:
    """The rows the bias model is fitted on: the controls when the external data are."""
    if unit.controls_only:
        return np.asarray(unit.treatment == 0.0, dtype=bool)
    return np.ones(unit.treatment.shape[0], dtype=bool)


def refit_unit(
    unit: WorkingUnit, *, where: str = "The refit", effect: bool = True
) -> tuple[Refit | None, Refit]:
    """Refit both working models, or the bias model only, under a unit's measure.

    Parameters
    ----------
    unit : WorkingUnit
        The rows, their nuisances and the selected columns.
    where : str, default="The refit"
        The subject of the refusal when the columns are collinear.
    effect : bool, default=True
        Whether to refit the effect model too.

    Returns
    -------
    tuple of (Refit or None, Refit)
        The effect-model refit (``None`` when ``effect`` is false) and the bias-model refit.
    """
    nu = unit.nuisances
    response_a, response_s = pseudo_responses(unit.outcome, unit.observed, nu)
    effect_fit = (
        relaxed_refit(unit.phi, unit.treatment - nu.g, response_a, unit.weights, where=where)
        if effect
        else None
    )
    rows = _bias_rows(unit)
    multiplier_s = unit.source - nu.source_at(unit.treatment)
    bias_fit = relaxed_refit(
        unit.psi[rows], multiplier_s[rows], response_s[rows], unit.weights[rows], where=where
    )
    return effect_fit, bias_fit


def pooled_epsilon(
    units: Sequence[WorkingUnit],
    beta_a: Sequence[FloatArray],
    beta_s: Sequence[FloatArray],
    directions: Sequence[FloatArray],
    model: Literal["effect", "bias"],
) -> float:
    """The one step along the target directions that solves the pooled working-model score.

    For the effect model, ``beta_A,v(e) = beta_A,v + e d_v`` with ``d_v`` fold ``v``'s
    direction, ``H = (A - g) phi' d_v`` and ``r = r_A`` at ``beta_A,v``; for the bias model,
    ``S - Pi``, ``psi`` and ``r_S`` in their place, on the bias model's rows. The score
    ``sum_v P_v H (r - e H) / V`` is linear in ``e``, so
    ``e = sum_v P_v H r / sum_v P_v H^2``.

    Parameters
    ----------
    units : sequence of WorkingUnit
        The validation folds, each under its own measure.
    beta_a : sequence of ndarray of float
        Each fold's effect-model coefficients.
    beta_s : sequence of ndarray of float
        Each fold's bias-model coefficients.
    directions : sequence of ndarray of float
        Each fold's direction for ``model``.
    model : {"effect", "bias"}
        The working model to step.

    Returns
    -------
    float
        The step ``e``.
    """
    numerator = denominator = 0.0
    for unit, ba, bs, direction in zip(units, beta_a, beta_s, directions, strict=True):
        nu = unit.nuisances
        residual_a, residual_s = residuals(unit, ba, bs)
        if model == "effect":
            h = (unit.treatment - nu.g) * (unit.phi @ direction)
            residual, rows = residual_a, np.ones(h.size, dtype=bool)
        else:
            h = (unit.source - nu.source_at(unit.treatment)) * (unit.psi @ direction)
            residual, rows = residual_s, _bias_rows(unit)
        w = unit.weights[rows]
        numerator += float(np.sum(w * h[rows] * residual[rows]))
        denominator += float(np.sum(w * h[rows] ** 2))
    if not denominator > 0.0:
        return 0.0
    return numerator / denominator


def target_source(
    source: FloatArray, covariate: FloatArray, membership: FloatArray, weights: FloatArray
) -> float:
    """Solve the score of the logistic fluctuation of ``Pi`` along a clever covariate.

    The submodel is ``logit Pi_e = logit Pi + e H``, fitted by the weighted log likelihood
    of ``S``. Its score at ``e`` is ``sum_i w_i H_i (S_i - Pi_e,i)``, which decreases in
    ``e``; a Newton step with a halving line search on the convex loss solves it to
    ``1e-13 sum_i w_i |H_i|``.

    Parameters
    ----------
    source : ndarray of float
        ``Pi(W, A)`` at each row's own treatment, strictly inside ``(0, 1)``.
    covariate : ndarray of float
        ``H`` on each row.
    membership : ndarray of float
        ``S`` on each row.
    weights : ndarray of float
        The measure on the rows.

    Returns
    -------
    float
        The fluctuation ``e``.
    """
    offset = logit(np.asarray(source, dtype=float))
    h = np.asarray(covariate, dtype=float)
    s = np.asarray(membership, dtype=float)
    w = np.asarray(weights, dtype=float)
    tolerance = _SOURCE_TOLERANCE * max(float(np.sum(w * np.abs(h))), 1e-300)

    def loss(e: float) -> float:
        eta = offset + e * h
        return float(np.sum(w * (np.logaddexp(0.0, eta) - s * eta)))

    e = 0.0
    for _ in range(200):
        p = expit(offset + e * h)
        score = float(np.sum(w * h * (s - p)))
        if abs(score) <= tolerance:
            return e
        curvature = float(np.sum(w * h**2 * p * (1.0 - p)))
        if not curvature > 0.0:
            break
        step = score / curvature
        current = loss(e)
        while step != 0.0 and loss(e + step) > current + 1e-15 * max(abs(current), 1.0):
            step /= 2.0
            if abs(step) < 1e-300:
                break
        if e + step == e:
            break
        e += step
    p = expit(offset + e * h)
    score = float(np.sum(w * h * (s - p)))
    if abs(score) > tolerance * 1e3:
        _warn(
            f"the fluctuation of P(S = 1 | W, A) stopped with score {score:.3g}, above its "
            f"tolerance {tolerance:.3g}",
            ConvergenceWarning,
        )
    return e


def _fluctuated(unit: WorkingUnit, epsilon: float, k0: FloatArray, k1: FloatArray) -> WorkingUnit:
    nu = unit.nuisances
    source0 = expit(logit(nu.source0) + epsilon * k0)
    source1 = nu.source1 if unit.controls_only else expit(logit(nu.source1) + epsilon * k1)
    return replace(unit, nuisances=replace(nu, source0=source0, source1=source1))


def _source_step(
    unit: WorkingUnit, beta_s: FloatArray, population: Population
) -> tuple[FloatArray, FloatArray, FloatArray, BoolArray]:
    """The fluctuation's arm coefficients, its covariate at the own arm, and its rows."""
    nu = unit.nuisances
    k0, k1 = source_covariates(nu.g, unit.psi0 @ beta_s, unit.psi1 @ beta_s, unit.controls_only)
    if population == "trial":
        factor = nu.pibar / float(np.sum(unit.weights * unit.source))
        k0, k1 = factor * k0, factor * k1
    covariate = np.where(unit.treatment == 1.0, k1, k0)
    return k0, k1, covariate, _bias_rows(unit)


# ----------------------------------------------------------------------- the fit


@dataclass(frozen=True)
class WorkingModel:
    """One selection's working models, as fitted and as targeted.

    Parameters
    ----------
    fold : int or None
        The outer fold whose training rows selected the models, or ``None`` for
        ``form="pooled"``.
    dictionary : WorkingDictionary
        The fitted transformer and the columns the pivoted QR kept.
    effect : Selection
        The lasso selection of the effect model, over ``dictionary.phi``.
    bias : Selection
        The lasso selection of the bias model, over ``dictionary.psi``.
    beta_a : ndarray of float
        The effect-model coefficients of the selected columns: the refit for
        ``form="pooled"``, the targeted refit for ``form="cv"``.
    beta_s : ndarray of float
        The bias-model coefficients of the selected columns: the last refit for
        ``form="pooled"``, the targeted refit for ``form="cv"``.
    directions : tuple of ndarray or None
        For ``form="cv"``, the target directions ``I_A^{-1} m_A`` and ``I_S^{-1} m_S`` of
        the last pass, taken on the training rows; ``None`` for ``form="pooled"``.
    variance_directions : tuple of ndarray or None
        For ``form="cv"``, the directions of the influence function whose variance is
        ``variance``: estimated on every row with the targeted nuisances
        (:func:`variance_directions`), or the training rows' direction where
        ``variance_fallback`` is true; ``None`` for ``form="pooled"``, whose variance uses the
        directions of its one measure.
    variance_fallback : tuple of bool
        For the effect and the bias model, whether ``variance`` used the training rows'
        direction because the model's Hessian was not estimable on every row.
    inner : ndarray of int
        The inner fold of each selection row.
    selection_rows : int
        The number of rows the models were selected on.
    estimate : float
        The estimate under this selection's measure.
    variance : float
        The variance of the influence function under this selection's measure: centred
        for ``form="cv"``, ``P_n D^2`` for ``form="pooled"``.
    """

    fold: int | None
    dictionary: WorkingDictionary
    effect: Selection
    bias: Selection
    beta_a: FloatArray
    beta_s: FloatArray
    directions: tuple[FloatArray, FloatArray] | None
    inner: IntArray
    selection_rows: int
    estimate: float
    variance: float
    variance_directions: tuple[FloatArray, FloatArray] | None
    variance_fallback: tuple[bool, bool]

    @property
    def effect_columns(self) -> tuple[str, ...]:
        """The names of the selected effect-model columns."""
        names = self.dictionary.phi_names
        return tuple(names[j] for j in self.effect.selected)

    @property
    def bias_columns(self) -> tuple[str, ...]:
        """The names of the selected bias-model columns."""
        names = self.dictionary.psi_names
        return tuple(names[j] for j in self.bias.selected)

    @property
    def unsupported_columns(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The effect and bias columns that the support screen dropped."""
        return self.dictionary.unsupported_phi_names, self.dictionary.unsupported_psi_names


@dataclass(frozen=True)
class ScoreResiduals:
    """The score equations the fit solves, as left at its end.

    Each is the mean of one component of :class:`InfluenceParts`, pooled over the
    selections as ``mean_v P_v``.

    Parameters
    ----------
    effect_model : float
        ``|P_n m_A' U_A|``.
    bias_model : float
        ``|P_n m_S' U_S|``.
    source : float
        ``|P_n f (S - Pi*) C|``.
    influence : float
        ``|P_n D|``.
    threshold : float
        The stopping rule's bound on ``influence``, ``sd(D) / (sqrt(n) log n)``. For
        ``form="cv"`` the four scores and the bound read the targeting's ``D``, with the
        training rows' directions, which differs from the reported influence curve.
    """

    effect_model: float
    bias_model: float
    source: float
    influence: float
    threshold: float


@dataclass(frozen=True)
class AdaptiveTMLEDiagnostics:
    """What the fit records about the data and the nuisance fits.

    Parameters
    ----------
    n : int
        Rows.
    n_trial : int
        Trial rows.
    n_external : int
        External rows.
    n_external_treated : int
        External rows with ``A = 1``.
    controls_only : bool
        Whether the external data hold controls only.
    external_source_min : float
        The smallest cross-fitted ``pi(W) = P(S = 1 | W)`` on an external row, before bounds.
    external_source_quantiles : tuple of float
        Its 5%, 25% and 50% quantiles on the external rows.
    external_source_below_floor : float
        The share of external rows with ``pi(W)`` below :data:`SOURCE_FLOOR`.
    trial_row_treatment_range : tuple of float
        The smallest and largest bounded combined-data ``g(1 | W)``, the treatment
        probability the fit estimates on every row, read on the trial rows.
    """

    n: int
    n_trial: int
    n_external: int
    n_external_treated: int
    controls_only: bool
    external_source_min: float
    external_source_quantiles: tuple[float, float, float]
    external_source_below_floor: float
    trial_row_treatment_range: tuple[float, float]


@dataclass(frozen=True)
class AdaptiveTMLEFit:
    """An adaptive TMLE fit.

    Parameters
    ----------
    estimate : float
        The estimate of the working-model projection of the effect.
    std_error : float
        Its standard error: ``sqrt(P_n D^2 / n)`` for ``form="pooled"``, and
        ``sqrt(mean_v var_v(D_v) / n)`` over the validation folds for ``form="cv"``, with
        ``D_v`` the fold's influence function on its validation rows, its ``I`` and ``m``
        estimated on every row (:func:`variance_directions`).
    influence_curve : ndarray of float
        ``D`` on each row; for ``form="cv"``, the row's validation fold's ``D_v`` of
        ``std_error``.
    population : {"pooled", "trial"}
        The covariate population the effect is averaged over.
    form : {"cv", "pooled"}
        The estimator.
    working_models : tuple of WorkingModel
        One per outer fold for ``form="cv"``, one for ``form="pooled"``.
    epsilon : tuple of float
        The fluctuation of ``Pi`` at each pass.
    epsilon_effect : float or None
        For ``form="cv"``, the step of the effect-model coefficients along their target
        directions; ``None`` for ``form="pooled"``.
    epsilon_bias : tuple of float
        For ``form="cv"``, the step of the bias-model coefficients from their refit along
        their target directions, before the first pass and after each; empty for
        ``form="pooled"``.
    passes : int
        The passes of the alternation of the fluctuation and the bias-model refit.
    converged : bool
        Whether the stopping rule ``|P_n D| <= sd(D) / (sqrt(n) log n)`` was met.
    scores : ScoreResiduals
        The score equations as left at the end.
    diagnostics : AdaptiveTMLEDiagnostics
        The data and nuisance diagnostics.
    folds : Folds
        The outer split.
    treatment_probability : ndarray of float
        The cross-fitted ``g(1 | W)`` on each row, the combined-data treatment probability,
        before ``probability_bounds`` were applied.  Stored for the diagnostics and plots;
        the targeting reads the bounded values.
    source_probability : ndarray of float
        The cross-fitted ``pi(W) = P(S = 1 | W)`` on each row, before
        ``probability_bounds``.  :attr:`AdaptiveTMLEDiagnostics.external_source_min` and the
        :data:`SOURCE_FLOOR` warning read it on the external rows.  The targeting starts
        from the bounded values and moves them by :attr:`epsilon`.
    probability_bounds : tuple of float
        The pair both probabilities were clipped to before targeting.
    fitted_learners : FittedLearners or None, default=None
        Each fold's fitted nuisance learners under ``keep_learners=True``
        (:class:`~cleverly.learners.kept.FittedLearners`), else ``None``.
    out_of_fold : Nuisances or None, default=None
        The cross-fitted nuisance values on each row, as the targeting started from (the
        probabilities within ``probability_bounds``); the learner checks read ``theta``,
        ``qt``, ``q`` and ``g_delta`` from it.
    source_raw : ndarray of float or None, default=None
        ``(n, 2)``: the cross-fitted ``Pi(W, 0)`` and ``Pi(W, 1)`` before
        ``probability_bounds``; the second column is 1 when the external data are controls
        only.
    missingness_raw : ndarray of float or None, default=None
        The cross-fitted ``P(Delta = 1 | S, W, A)`` at each row's own ``(S, A)`` before the
        lower bound, when outcomes can be missing; ``out_of_fold.g_delta`` is the bounded value
        the targeting reads.
    parallel : tuple of (str, int), default=("serial", 1)
        How the working-model selections ran: ``("serial", 1)``, ``("selections", w)`` (the
        CV form's selections in ``w`` worker processes) or ``("fold paths", w)`` (each wide
        selection's inner fold paths in ``w`` processes; a problem the screens narrow below
        the width gate runs in the parent). A basis that cannot be pickled excludes the
        selections route. It depends on
        ``n_jobs`` and the memory free at the fit, and changes no reported number at an
        integer ``threads_per_fit`` (X141 F2 stage C).
    """

    estimate: float
    std_error: float
    influence_curve: FloatArray
    population: Population
    form: Form
    force_arm: bool
    working_models: tuple[WorkingModel, ...]
    epsilon: tuple[float, ...]
    epsilon_effect: float | None
    epsilon_bias: tuple[float, ...]
    passes: int
    converged: bool
    scores: ScoreResiduals
    diagnostics: AdaptiveTMLEDiagnostics
    folds: Folds
    treatment_probability: FloatArray
    source_probability: FloatArray
    probability_bounds: tuple[float, float]
    fitted_learners: FittedLearners | None = None
    out_of_fold: Nuisances | None = None
    source_raw: FloatArray | None = None
    missingness_raw: FloatArray | None = None
    parallel: tuple[str, int] = ("serial", 1)


@dataclass(frozen=True)
class Raw:
    """The nuisance predictions before ``probability_bounds``, on a set of rows.

    Parameters
    ----------
    pibar : ndarray of float
        ``pi(W)``; ``nan`` where not fitted.
    g : ndarray of float
        ``g(1 | W)``.
    source : ndarray of float
        ``(n, 2)``: ``Pi(W, 0)`` and ``Pi(W, 1)``; the second column is 1 when the external
        data are controls only.
    g_delta : ndarray of float or None, default=None
        ``P(Delta = 1 | S, W, A)`` at the row's own ``(S, A)``, when outcomes can be missing.
    """

    pibar: FloatArray
    g: FloatArray
    source: FloatArray
    g_delta: FloatArray | None = None


@dataclass(frozen=True)
class _Data:
    y: FloatArray
    a: FloatArray
    s: FloatArray
    w: FloatArray
    observed: BoolArray | None
    family: Literal["gaussian", "binomial"]
    names: tuple[str, ...] | None = None


@dataclass(frozen=True)
class _Learners:
    outcome: Learner
    treatment: Learner
    source: Learner
    missingness: Learner | None


def _fit(
    learner: Learner,
    x: FloatArray,
    y: FloatArray,
    task: Task,
    nuisance: str,
    role: str,
    units: IntArray | None = None,
) -> Learner:
    """Fit one nuisance; ``units`` is each training row's index, the unit a share thins."""
    target = y.astype(int) if task == "classification" else y
    with kept_as(nuisance=nuisance, role=role):
        return fit_learner(learner, x, target, units=units, warn_unweighted=False)


def _predict(model: Learner, x: FloatArray, task: Task) -> FloatArray:
    return np.asarray(predict_mean(model, x, task), dtype=float)


def _nuisances_on(
    data: _Data,
    learners: _Learners,
    train: IntArray,
    rows: IntArray,
    *,
    controls_only: bool,
    bounds: tuple[float, float],
    with_pibar: bool,
) -> tuple[Nuisances, Raw]:
    """Fit every nuisance on ``train`` and predict it on ``rows``; also the raw values.

    The raw values are the predictions before ``bounds``: ``pibar`` (``nan`` without
    ``with_pibar``), ``g(1 | W)`` and ``Pi(W, 0)``, ``Pi(W, 1)``.  They are returned for the
    diagnostics and the stored record only; nothing downstream of the targeting reads them.
    """
    low, high = bounds
    w, a, s = data.w, data.a, data.s
    outcome_task: Task = "classification" if data.family == "binomial" else "regression"
    at = w[rows]

    def with_arm(x: FloatArray, arm: FloatArray | float) -> FloatArray:
        return np.column_stack([x, np.broadcast_to(np.asarray(arm, float), (x.shape[0],))])

    g_model = _fit(
        learners.treatment, w[train], a[train], "classification", "g", "treatment_learner", train
    )
    raw_g = _predict(g_model, at, "classification")
    g = np.clip(raw_g, low, high)
    if controls_only:
        controls = train[a[train] == 0.0]
        pi_model = _fit(
            learners.source,
            w[controls],
            s[controls],
            "classification",
            "pi",
            "source_learner",
            controls,
        )
        raw_source0 = _predict(pi_model, at, "classification")
        raw_source1 = np.ones(rows.size)
        source0 = np.clip(raw_source0, low, high)
        source1 = np.ones(rows.size)
    else:
        pi_model = _fit(
            learners.source,
            with_arm(w[train], a[train]),
            s[train],
            "classification",
            "pi",
            "source_learner",
            train,
        )
        raw_source0 = _predict(pi_model, with_arm(at, 0.0), "classification")
        raw_source1 = _predict(pi_model, with_arm(at, 1.0), "classification")
        source0 = np.clip(raw_source0, low, high)
        source1 = np.clip(raw_source1, low, high)
    if with_pibar:
        bar_model = _fit(
            learners.source, w[train], s[train], "classification", "pibar", "source_learner", train
        )
        raw_pibar = _predict(bar_model, at, "classification")
    else:
        raw_pibar = np.full(rows.size, np.nan)
    pibar = np.clip(raw_pibar, low, high)
    own = a[rows]
    if data.observed is None:
        theta_model = _fit(
            learners.outcome,
            w[train],
            data.y[train],
            outcome_task,
            "theta",
            "outcome_learner",
            train,
        )
        qt_model = _fit(
            learners.outcome,
            with_arm(w[train], a[train]),
            data.y[train],
            outcome_task,
            "qt",
            "outcome_learner",
            train,
        )
        theta = _predict(theta_model, at, outcome_task)
        qt = _predict(qt_model, with_arm(at, own), outcome_task)
        raw = Raw(raw_pibar, raw_g, np.column_stack([raw_source0, raw_source1]))
        return Nuisances(g, theta, source0, source1, qt, pibar), raw
    if learners.missingness is None:
        raise ValueError("missing outcomes need a missingness learner")
    seen = train[data.observed[train]]

    def design(x: FloatArray, member: FloatArray | float, arm: FloatArray | float) -> FloatArray:
        size = x.shape[0]
        return np.column_stack(
            [
                x,
                np.broadcast_to(np.asarray(member, float), (size,)),
                np.broadcast_to(np.asarray(arm, float), (size,)),
            ]
        )

    q_model = _fit(
        learners.outcome,
        design(w[seen], s[seen], a[seen]),
        data.y[seen],
        outcome_task,
        "q",
        "outcome_learner",
        seen,
    )
    delta_model = _fit(
        learners.missingness,
        design(w[train], s[train], a[train]),
        data.observed[train].astype(float),
        "classification",
        "delta",
        "missingness_learner",
        train,
    )
    q = {
        (member, arm): _predict(q_model, design(at, member, arm), outcome_task)
        for member in (0.0, 1.0)
        for arm in (0.0, 1.0)
    }
    qt0 = source0 * q[(1.0, 0.0)] + (1.0 - source0) * q[(0.0, 0.0)]
    qt1 = source1 * q[(1.0, 1.0)] + (1.0 - source1) * q[(0.0, 1.0)]
    theta = g * qt1 + (1.0 - g) * qt0
    qt = np.where(own == 1.0, qt1, qt0)
    q_own = _predict(q_model, design(at, s[rows], own), outcome_task)
    raw_g_delta = _predict(delta_model, design(at, s[rows], own), "classification")
    g_delta = np.clip(raw_g_delta, low, 1.0)
    raw = Raw(raw_pibar, raw_g, np.column_stack([raw_source0, raw_source1]), raw_g_delta)
    return Nuisances(g, theta, source0, source1, qt, pibar, q_own, g_delta), raw


def _stack(pieces: Sequence[tuple[IntArray, Nuisances]], n: int) -> Nuisances:
    """Assemble nuisance values predicted on disjoint row sets into one row order."""
    values: dict[str, Any] = {}
    for name in vars(pieces[0][1]):
        if getattr(pieces[0][1], name) is None:
            values[name] = None
            continue
        column = np.full(n, np.nan)
        for rows, nuisances in pieces:
            column[rows] = getattr(nuisances, name)
        values[name] = column
    return Nuisances(**values)


def _take(nuisances: Nuisances, rows: IntArray) -> Nuisances:
    values: dict[str, Any] = {
        name: None if value is None else np.asarray(value)[rows]
        for name, value in vars(nuisances).items()
    }
    return Nuisances(**values)


def _check_inputs(
    outcome: Any, treatment: Any, source: Any, covariates: Any, observed: Any
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, BoolArray | None]:
    y = np.asarray(outcome, dtype=float).reshape(-1)
    a = np.asarray(treatment, dtype=float).reshape(-1)
    s = np.asarray(source, dtype=float).reshape(-1)
    w = np.asarray(covariates, dtype=float)
    if w.ndim == 1:
        w = w[:, None]
    n = y.size
    if a.size != n or s.size != n or w.shape[0] != n:
        raise DataError("outcome, treatment, source and covariates must have the same rows")
    if not np.all(np.isin(a, (0.0, 1.0))):
        raise DataError("adaptive TMLE needs a treatment coded 0 or 1")
    if not np.all(np.isin(s, (0.0, 1.0))):
        raise DataError("the source must be 1 on trial rows and 0 on external rows")
    if not np.all(np.isfinite(w)):
        raise DataError("the covariates must be finite")
    trial = s == 1.0
    if not np.any(~trial):
        raise DataError("the pooled data hold no external row")
    if np.unique(a[trial]).size < 2:
        raise DataError("the trial must hold rows in both arms")
    seen: BoolArray | None = None
    if observed is not None:
        seen = np.asarray(observed, dtype=bool).reshape(-1)
        if seen.size != n:
            raise DataError("the observation indicator must have one value per row")
        if not np.all(np.isfinite(y[seen])):
            raise DataError("every observed outcome must be finite")
        for label, rows in (("trial", trial), ("external", ~trial)):
            for arm in (0.0, 1.0):
                group = rows & (a == arm)
                if np.any(group) and not np.any(seen & group):
                    raise DataError(
                        f"every {label} row in arm {arm:g} has a missing outcome, so the "
                        f"outcome regression Q({arm:g}, W) for those rows would be pure "
                        "extrapolation from the other rows. Drop that arm's rows, or "
                        "recover some of their outcomes."
                    )
    elif not np.all(np.isfinite(y)):
        raise DataError("every outcome must be finite when no observation indicator is given")
    return y, a, s, w, seen


def check_split(split: Folds, n: int, form: Form) -> None:
    """Refuse an outer split that does not cover the rows, or too few folds for ``"cv"``.

    Parameters
    ----------
    split : Folds
        The outer split.
    n : int
        The number of rows.
    form : {"cv", "pooled"}
        The estimator's form.

    Raises
    ------
    ValueError
        If the split covers another number of rows.
    MethodConfigurationError
        If ``form="cv"`` has fewer than three folds.
    """
    if split.n != n:
        raise ValueError(f"the folds cover {split.n} rows; the data hold {n}")
    if form == "cv" and split.n_folds < 3:
        raise MethodConfigurationError(
            "The adaptive CV-TMLE selects each fold's working model with nuisances that read "
            "neither that fold nor the row's own fold, which needs at least three folds. Use "
            "n_folds=3 or more, or form='pooled'."
        )


@dataclass(frozen=True)
class CheckedInputs:
    """The arrays, outer split and column names :func:`fit_adaptive_tmle` fits on.

    Parameters
    ----------
    y : ndarray of float
        The outcome.
    a : ndarray of float
        The treatment, coded 0 or 1.
    s : ndarray of float
        The source, 1 on trial rows.
    w : ndarray of float
        The covariates, two-dimensional.
    seen : ndarray of bool or None
        The observation indicator, or ``None`` with every outcome recorded.
    split : Folds
        The outer split.
    names : tuple of str or None
        The covariate names.
    """

    y: FloatArray
    a: FloatArray
    s: FloatArray
    w: FloatArray
    seen: BoolArray | None
    split: Folds
    names: tuple[str, ...] | None


def check_adaptive_inputs(
    outcome: Any,
    treatment: Any,
    source: Any,
    covariates: Any,
    *,
    observed: Any,
    missingness_learner: Learner | None,
    form: Any,
    population: Any,
    force_arm: Any,
    folds: Folds | None,
    n_folds: int,
    random_state: int,
    outcome_family: Literal["gaussian", "binomial"],
    covariate_names: Sequence[str] | None,
) -> CheckedInputs:
    """Run every check :func:`fit_adaptive_tmle` makes before its first learner.

    The fit and the planned-fit preview of the trial route both call this, so the preview
    refuses exactly what the fit refuses before training a model.

    Parameters
    ----------
    outcome : array-like of float
        ``Y``.
    treatment : array-like of float
        ``A``.
    source : array-like of float
        ``S``.
    covariates : array-like of float
        ``W``.
    observed : array-like of bool or None
        ``Delta``.
    missingness_learner : Learner or None
        Required with ``observed``.
    form : object
        The declared form, checked here.
    population : object
        The declared population, checked here.
    force_arm : object
        The declared flag, checked here.
    folds : Folds or None
        The outer split, or ``None`` to draw one.
    n_folds : int
        The outer folds drawn when ``folds`` is ``None``.
    random_state : int
        The seed of a drawn split.
    outcome_family : {"gaussian", "binomial"}
        The outcome family, which stratifies a drawn split.
    covariate_names : sequence of str or None
        The names of the covariate columns.

    Returns
    -------
    CheckedInputs
        The checked arrays, the split and the names.
    """
    y, a, s, w, seen = _check_inputs(outcome, treatment, source, covariates, observed)
    if form not in ("cv", "pooled"):
        raise ValueError(f"form must be 'cv' or 'pooled'; got {form!r}")
    if population not in ("pooled", "trial"):
        raise ValueError(f"population must be 'pooled' or 'trial'; got {population!r}")
    if seen is not None and missingness_learner is None:
        raise ValueError("observed= needs a missingness_learner")
    if not isinstance(force_arm, (bool, np.bool_)):
        raise ValueError(f"force_arm must be a bool; got {force_arm!r}")
    split = (
        folds
        if folds is not None
        else stratified_partition(s, y, seen, outcome_family, n_folds, random_state)
    )
    check_split(split, y.size, form)
    names = None if covariate_names is None else tuple(str(name) for name in covariate_names)
    if names is not None and len(names) != w.shape[1]:
        raise ValueError(f"covariate_names has {len(names)} names for {w.shape[1]} columns")
    return CheckedInputs(y, a, s, w, seen, split, names)


def fit_adaptive_tmle(
    outcome: Any,
    treatment: Any,
    source: Any,
    covariates: Any,
    *,
    outcome_learner: Learner,
    treatment_learner: Learner,
    source_learner: Learner,
    g_bounds: tuple[float, float],
    observed: Any = None,
    missingness_learner: Learner | None = None,
    basis: Any = None,
    form: Form = "cv",
    population: Population = "pooled",
    force_arm: bool = False,
    folds: Folds | None = None,
    n_folds: int = 5,
    inner_folds: int = 5,
    random_state: int = 0,
    outcome_family: Literal["gaussian", "binomial"] = "gaussian",
    covariate_names: Sequence[str] | None = None,
    keep_learners: bool = False,
    max_memory_bytes: int | None = None,
    n_jobs: int | None = 1,
) -> AdaptiveTMLEFit:
    """Fit adaptive TMLE of a trial's effect with external data pooled in.

    Parameters
    ----------
    outcome : array-like of float
        ``Y``; any value where ``observed`` is false.
    treatment : array-like of float
        ``A`` in ``{0, 1}``.
    source : array-like of float
        ``S``: 1 on trial rows, 0 on external rows.
    covariates : array-like of float
        ``W``, one row per observation.
    outcome_learner : Learner
        Fits ``theta(W) = E(Y | W)`` and ``Qt(W, A)``, or ``Q(S, W, A)`` with missing
        outcomes.
    treatment_learner : Learner
        Fits ``g(1 | W)`` on the pooled rows.
    source_learner : Learner
        Fits ``Pi(1 | W, A)`` and ``pi(W) = P(S = 1 | W)``.
    g_bounds : tuple of float
        The bounds of ``g``, ``Pi`` and ``pi``, and the lower bound of the observation
        probability.
    observed : array-like of bool or None, default=None
        ``Delta``, true where the outcome is recorded.
    missingness_learner : Learner or None, default=None
        Fits ``P(Delta = 1 | S, W, A)``; required with ``observed``.
    basis : Any, default=None
        A scikit-learn transformer of ``W`` into the dictionary columns, or ``None`` for
        :class:`~cleverly.estimators._working_basis.WorkingBasis`.
    form : {"cv", "pooled"}, default="cv"
        The adaptive CV-TMLE (Appendix C) or Algorithm 1 with cross-fitted nuisances.
    population : {"pooled", "trial"}, default="pooled"
        Average the trial's conditional effect over the pooled covariates or the trial's.
    force_arm : bool, default=False
        Leave the bias model's arm column ``A`` unpenalized, as ``atmle``'s default
        ``force_A = TRUE`` does, and make the arm hierarchy a no-op. ``False`` penalizes
        ``A`` like every other column except the constant. Forcing ``A`` gives each external
        arm a free mean shift, so the external rows carry no information on the effect's
        level and the efficiency bound is the trial-only one. With controls-only external
        data the bias dictionary has no arm column, and the flag has no effect.
    folds : Folds or None, default=None
        The outer split. ``None`` draws a split of ``n_folds`` folds stratified by ``S``,
        and by ``S`` and ``Y`` for a binary outcome (:func:`stratified_partition`).
    n_folds : int, default=5
        The outer folds drawn when ``folds`` is ``None``.
    inner_folds : int, default=5
        The folds of the cross-validation that chooses each lasso penalty, stratified like
        the outer split.
    random_state : int, default=0
        The seed of the outer split, when drawn, of the inner splits, and of every
        ``random_state`` of ``basis`` that is ``None``.
    outcome_family : {"gaussian", "binomial"}, default="gaussian"
        Whether the outcome regressions are regressions or classifiers.
    covariate_names : sequence of str or None, default=None
        The names of the columns of ``covariates``, which name the working-model columns
        (``age``, ``A*age``). ``None`` names them ``x0``, ``x1``, and so on.
    keep_learners : bool, default=False
        Keep each fold's fitted nuisance learner on the fit, as ``fit.fitted_learners``
        (:class:`~cleverly.learners.kept.FittedLearners`).  Keeping changes no reported
        number.
    max_memory_bytes : int or None, default=None
        The memory budget, in bytes above the arrays already held, of the working-model
        selection, checked before any learner runs, and of the working units, checked at
        their selected widths. ``None`` reads the memory available at each check.
    n_jobs : int or None, default=1
        How many worker processes run the nuisance fits, the working-model selections of
        ``form="cv"``, or the inner fold paths of a wide selection, joblib style (``-1``
        is one per CPU). The selections and fold paths use as many as the memory budget
        allows (:attr:`AdaptiveTMLEFit.parallel`). At an integer ``threads_per_fit`` the
        fit is bitwise the same at every ``n_jobs``.

    Returns
    -------
    AdaptiveTMLEFit
        The estimate, its standard error, the influence curve and the working models.

    Raises
    ------
    MethodConfigurationError
        When ``form="cv"`` has fewer than three outer folds.
        When the working-model selection or the working units are predicted to need
        more memory than the budget.
    CapabilityError
        When a refit's selected columns are collinear on the rows it reads.
    """
    from ..learners._fitting import refuse_classifier_outcome

    refuse_classifier_outcome(outcome_learner, outcome_family)
    checked = check_adaptive_inputs(
        outcome,
        treatment,
        source,
        covariates,
        observed=observed,
        missingness_learner=missingness_learner,
        form=form,
        population=population,
        force_arm=force_arm,
        folds=folds,
        n_folds=n_folds,
        random_state=random_state,
        outcome_family=outcome_family,
        covariate_names=covariate_names,
    )
    return _fit_checked(
        checked,
        outcome_learner=outcome_learner,
        treatment_learner=treatment_learner,
        source_learner=source_learner,
        g_bounds=g_bounds,
        missingness_learner=missingness_learner,
        basis=basis,
        form=form,
        population=population,
        force_arm=force_arm,
        inner_folds=inner_folds,
        random_state=random_state,
        outcome_family=outcome_family,
        keep_learners=keep_learners,
        max_memory_bytes=check_max_memory_bytes(max_memory_bytes),
        n_jobs=n_jobs,
    )


def _fit_checked(checked: Any, *, keep_learners: bool = False, **settings: Any) -> AdaptiveTMLEFit:
    """:func:`_fit_kept`, under a store of fitted learners when ``keep_learners`` is set."""
    owner = object()
    with keeping(owner, check_keep_learners(keep_learners)), draw(checked.split, owner) as kept:
        fit = _fit_kept(checked, **settings)
    if kept is None:
        return fit
    return replace(fit, fitted_learners=kept.learners)


def _fit_kept(
    checked: Any,
    *,
    outcome_learner: Learner,
    treatment_learner: Learner,
    source_learner: Learner,
    g_bounds: tuple[float, float],
    missingness_learner: Learner | None,
    basis: Any,
    form: Form,
    population: Population,
    force_arm: bool,
    inner_folds: int,
    random_state: int,
    outcome_family: Literal["gaussian", "binomial"],
    working_models: Sequence[WorkingModel] | None = None,
    max_memory_bytes: int | None = None,
    n_jobs: int | None = 1,
) -> AdaptiveTMLEFit:
    """Fit :func:`fit_adaptive_tmle` on inputs :func:`check_adaptive_inputs` already checked.

    The study's trial fit runs the check in the prefix it shares with its preview, so it
    enters here and the check runs once per fit.

    ``working_models``, private to the learner tools (X130 Part D plan 3.5), holds a fit's
    selections: each selection keeps that model's dictionary and selected columns, so
    :func:`select_working_model` is skipped, and the least-squares refit, the targeting and
    the inference run with the given models. A refit then targets the fit's own projection
    ``Psi_{M_w}``.
    """
    y, a, s, w = checked.y, checked.a, checked.s, checked.w
    seen, split = checked.seen, checked.split
    n = y.size
    data = _Data(y, a, s, w, seen, outcome_family, checked.names)
    learners = _Learners(outcome_learner, treatment_learner, source_learner, missingness_learner)
    external = s == 0.0
    n_external_treated = int(np.sum(external & (a == 1.0)))
    controls_only = n_external_treated == 0
    force_arm = bool(force_arm) and not controls_only
    few = max(20, int(0.01 * int(np.sum(external))))
    if 0 < n_external_treated <= few:
        _warn(
            f"the bias of the external treated rows is learned from only {n_external_treated} rows",
            PositivityWarning,
        )
    assignment = split.assignment
    every = np.arange(n, dtype=np.int64)
    budget: SelectionBudget | None = None
    if working_models is None:
        # The selection rows are fixed by the outer split, so the dictionaries' widths and
        # the selection's memory are known before any learner runs (X141, X154-F1).
        budget = selection_budget(
            w,
            split,
            form,
            basis,
            random_state,
            controls_only,
            inner_folds,
            missing=checked.seen is not None,
        )
        check_selection_budget(
            budget,
            w,
            split,
            form,
            basis,
            random_state,
            controls_only,
            inner_folds,
            max_memory_bytes,
            missing=checked.seen is not None,
        )
    jobs = _resolved_jobs(n_jobs)
    route: tuple[str, int] = ("serial", 1)
    if budget is not None:
        # The selections route sends the bases to the workers, so they must pickle.
        shippable = jobs > 1 and _picklable((basis, budget.bases))
        route = _parallel_route(budget, jobs, w, inner_folds, max_memory_bytes, shippable)
    # Every nuisance fit of the form in one map: the outer folds' fits, then, for the CV
    # form, the fits on each pair of folds (X141 F2 stage C).
    tasks: list[tuple[IntArray, IntArray, tuple[int, ...]]] = []
    for v in range(split.n_folds):
        held = np.flatnonzero(assignment == v)
        train = every if split.n_folds == 1 else np.flatnonzero(assignment != v)
        tasks.append((train, held, (v,)))
    pair_keys: list[tuple[int, int]] = []
    if form == "cv":
        for u in range(split.n_folds):
            for v in range(u + 1, split.n_folds):
                both = np.flatnonzero((assignment == u) | (assignment == v))
                train = np.flatnonzero((assignment != u) & (assignment != v))
                tasks.append((train, both, (u, v)))
                pair_keys.append((u, v))
    fits = map_parallel(
        _nuisance_task,
        [
            (data, learners, train, held, controls_only, g_bounds, split, labels)
            for train, held, labels in tasks
        ],
        n_jobs=jobs,
        # As the selections' and fold paths' maps (_in_order), so one fit reuses one pool:
        # loky starts a new pool when the memory-map setting changes.
        memmap=False,
    )
    out_of_fold: list[tuple[IntArray, Nuisances]] = []
    raw_pibar = np.full(n, np.nan)
    raw_g = np.full(n, np.nan)
    raw_source = np.full((n, 2), np.nan)
    raw_missingness = None if data.observed is None else np.full(n, np.nan)
    for (_, held, _), (values, raw) in zip(tasks[: split.n_folds], fits, strict=False):
        out_of_fold.append((held, values))
        raw_pibar[held] = raw.pibar
        raw_g[held] = raw.g
        raw_source[held] = raw.source
        if raw_missingness is not None and raw.g_delta is not None:
            raw_missingness[held] = raw.g_delta
    cross_fitted = _stack(out_of_fold, n)
    seeds = np.random.default_rng(random_state).integers(0, 2**32 - 1, size=split.n_folds + 1)
    selections: list[tuple[int | None, IntArray, Nuisances, IntArray]] = []
    if form == "cv":
        pairs: dict[tuple[int, int], tuple[IntArray, Nuisances]] = {
            key: (task[1], fit[0])
            for key, task, fit in zip(
                pair_keys, tasks[split.n_folds :], fits[split.n_folds :], strict=True
            )
        }
        for v in range(split.n_folds):
            pieces: list[tuple[IntArray, Nuisances]] = []
            for u in range(split.n_folds):
                if u == v:
                    continue
                both, values = pairs[(min(u, v), max(u, v))]
                local = np.flatnonzero(assignment[both] == u)
                pieces.append((both[local], _take(values, local)))
            selection_rows = np.flatnonzero(assignment != v)
            stacked = _take(_stack(pieces, n), selection_rows)
            evaluation_rows = np.flatnonzero(assignment == v)
            selections.append((v, selection_rows, stacked, evaluation_rows))
    else:
        selections.append((None, every, cross_fitted, every))
    units: list[WorkingUnit] = []
    trains: list[WorkingUnit] = []
    models: list[tuple[int | None, WorkingDictionary, Selection, Selection, IntArray, int]] = []
    if working_models is not None and len(working_models) != len(selections):
        raise ValueError(
            f"{len(working_models)} frozen working models for {len(selections)} selections"
        )
    chosen: list[tuple[WorkingDictionary, Selection, Selection, IntArray]] = []
    if working_models is not None:
        for frozen in working_models:
            chosen.append((frozen.dictionary, frozen.effect, frozen.bias, np.asarray(frozen.inner)))
    else:
        assert budget is not None
        inners = [
            stratified_partition(
                data.s[rows],
                data.y[rows],
                None if data.observed is None else data.observed[rows],
                data.family,
                inner_folds,
                int(seeds[index]),
            ).assignment
            for index, (_, rows, _, _) in enumerate(selections)
        ]
        kind, workers = route
        if kind == "selections":
            # Each selection in a worker, on its own rows (X141 F2 stage C); the same
            # arithmetic as below, on the same values.
            picked = _in_order(
                _selection_task,
                [
                    (
                        _rows_of(data, rows),
                        values,
                        inner,
                        controls_only,
                        basis,
                        random_state,
                        force_arm,
                        budget.bases[index],
                        1,
                    )
                    for index, ((_, rows, values, _), inner) in enumerate(
                        zip(selections, inners, strict=True)
                    )
                ],
                workers,
            )
            for (dictionary, effect, bias), inner in zip(picked, inners, strict=True):
                chosen.append((dictionary, effect, bias, inner))
        else:
            path_workers = workers if kind == "fold paths" else 1
            for index, ((_, rows, values, _), inner) in enumerate(
                zip(selections, inners, strict=True)
            ):
                dictionary, effect, bias = _select(
                    data,
                    rows,
                    values,
                    inner,
                    controls_only,
                    basis,
                    random_state,
                    force_arm,
                    fitted=budget.bases[index],
                    workers=path_workers,
                )
                chosen.append((dictionary, effect, bias, inner))
    # The working units are built at the selected widths, over every unit the form holds;
    # they are checked before any is built.
    from ..utils.memory import check_memory_budget

    shapes = []
    for (fold, rows, _, evaluation), (_, effect, bias, _) in zip(selections, chosen, strict=True):
        shapes.append((int(evaluation.size), int(effect.selected.size), int(bias.selected.size)))
        if fold is not None:
            shapes.append((int(rows.size), int(effect.selected.size), int(bias.selected.size)))
    check_memory_budget(
        _units_bytes(shapes),
        max_memory_bytes=max_memory_bytes,
        what=(
            "Building adaptive TMLE's working units at the selected widths (up to "
            f"{max(e for _, e, _ in shapes)} effect and {max(b for _, _, b in shapes)} bias "
            "columns)"
        ),
        factor=_BUDGET_FACTOR,
        alternative=(
            "Pass a working_basis= (basis= to fit_adaptive_tmle) with fewer columns, such as "
            "cleverly.WorkingBasis(interactions=False), so fewer columns can be selected."
        ),
    )
    for (fold, rows, values, evaluation), (dictionary, effect, bias, inner) in zip(
        selections, chosen, strict=True
    ):
        units.append(
            _unit(
                data,
                evaluation,
                _take(cross_fitted, evaluation),
                dictionary,
                effect,
                bias,
                controls_only,
            )
        )
        if fold is not None:
            trains.append(_unit(data, rows, values, dictionary, effect, bias, controls_only))
        models.append((fold, dictionary, effect, bias, inner, int(rows.size)))
    if form == "cv":
        targeted = _target_cv(units, trains, models, population, data.y.size)
    else:
        targeted = _target_pooled(units, population, data.y.size)
    assembled = _assemble(
        data,
        targeted,
        models,
        population,
        form,
        force_arm,
        split,
        raw_pibar,
        controls_only,
        n_external_treated,
        raw_g=raw_g,
        bounds=g_bounds,
    )
    return replace(
        assembled,
        out_of_fold=cross_fitted,
        source_raw=raw_source,
        missingness_raw=raw_missingness,
        parallel=route,
    )


#: How far the memory predictions of the working-model selection may exceed the true peak.
_BUDGET_FACTOR = 1.5

#: A worker process's own memory: 222 MiB resident (150 MiB unique) for a loky worker once it
#: imports ``cleverly.estimators.atmle`` (numpy 2.4, scipy 1.17, Python 3.13, Linux,
#: 2026-12-17), and a worker keeps more after its first tasks (allocator arenas, the
#: nuisance learners' imports), so 320 MiB (X141 F2 stage C). Learners that import a larger
#: library (torch) make a worker larger still; nuisance fits are not budgeted.
_WORKER_BYTES = 320 * 1024**2

#: The share of a selection's time in its inner fold paths, which the route choice reads
#: (X141 F2 stage C plan section 1: about 0.55 at 10,000 x 20, 0.3 at 100,000 x 20).
_INNER_PATH_SHARE = 0.5


def _path_width(budget: SelectionBudget) -> int:
    """The widest lasso problem of the selections, in columns."""
    return max(
        min(width, int(rows.size))
        for rows, pair in zip(budget.rows, budget.widths, strict=True)
        for width in pair
    )


def _route_peak(
    budget: SelectionBudget, route: tuple[str, int], covariates: FloatArray, inner_folds: int
) -> int:
    """The predicted peak in bytes of the selections run by ``route`` (:func:`_parallel_route`),
    worker processes included. Both parallel routes count the parent's retained nuisance
    arrays once. The serial route predicts only the selection's own additional memory.

    Every array goes to a worker by pickle (no memory map, :func:`_in_order`). For
    ``selections`` the parent builds every selection's payload (its rows of the data and its
    nuisances, :func:`_row_bytes`) and holds the pickled copies joblib dispatches ahead (two
    per worker); each worker holds a payload, the selection's own peak, which counts its row
    copy again, and its process memory. For ``fold paths`` the parent holds the packed
    moments, the rows, the round's ``w`` assembled problems and their pickled copies beside
    the next assembly (``(2 w + 3.5) q^2``); each worker a path (``5 q^2``) and its process
    memory.
    """
    kind, w = route
    rows = max(int(r.size) for r in budget.rows)
    payload = _row_bytes(rows, covariates.shape[1])
    if kind == "selections":
        count = len(budget.rows)
        return (
            budget.retained_bytes
            + (count + 2 * w) * payload
            + w * (budget.peak_bytes + payload + _WORKER_BYTES)
        )
    if kind == "fold paths":
        q = _path_width(budget)
        held = 4 * inner_folds * q * q + payload
        peak = held + int(8 * q * q * (2 * w + 3.5)) + w * (8 * 5 * q * q + _WORKER_BYTES)
        return budget.retained_bytes + max(budget.peak_bytes, peak)
    return budget.peak_bytes


def _resolved_jobs(n_jobs: int | None) -> int:
    """``n_jobs`` as a count of processes, joblib style (``-1`` is one per CPU)."""
    from ..utils.parallel import available_cpus, resolve_n_jobs

    jobs = resolve_n_jobs(n_jobs)
    if jobs < 0:
        jobs = available_cpus() + 1 + jobs
    return max(1, jobs)


def _parallel_route(
    budget: SelectionBudget,
    jobs: int,
    covariates: FloatArray,
    inner_folds: int,
    max_memory_bytes: int | None,
    shippable: bool = True,
) -> tuple[str, int]:
    """How the selections run: ``("serial", 1)``, ``("selections", w)`` or
    ``("fold paths", w)``.

    Each route takes the most workers, up to ``jobs`` and its task count, whose predicted
    peak (:func:`_route_peak`) times :data:`_BUDGET_FACTOR` fits the memory budget. That is
    stricter than the refusal, which compares the one-worker prediction with the budget
    itself, so the workers fall to one before the fit refuses. ``selections`` runs whole
    selections in ``w`` workers, and needs a basis that can be pickled (``shippable``).
    ``fold paths`` runs one selection at a time and its inner fold paths in ``w`` workers,
    for problems of at least :data:`_PARALLEL_PATH_WIDTH` columns before the screens (a
    problem the screens narrow below it runs here). The route with fewer predicted rounds
    wins, a tie going to the selections, with :data:`_INNER_PATH_SHARE` of a selection's time
    in its inner paths.
    """
    from ..utils.memory import available_memory

    if jobs <= 1:
        return ("serial", 1)
    limit = max_memory_bytes if max_memory_bytes is not None else available_memory()

    def fits(peak: float) -> bool:
        return limit is None or _BUDGET_FACTOR * peak <= limit

    count = len(budget.rows)
    selection_workers = 1
    if count > 1 and shippable:
        for w in range(min(jobs, count), 1, -1):
            if fits(_route_peak(budget, ("selections", w), covariates, inner_folds)):
                selection_workers = w
                break
    path_workers = 1
    if _path_width(budget) >= _PARALLEL_PATH_WIDTH:
        for w in range(min(jobs, inner_folds), 1, -1):
            if fits(_route_peak(budget, ("fold paths", w), covariates, inner_folds)):
                path_workers = w
                break
    # Predicted time over the serial time.
    by_selections = math.ceil(count / selection_workers) / count
    by_paths = (1.0 - _INNER_PATH_SHARE) + _INNER_PATH_SHARE * math.ceil(
        inner_folds / path_workers
    ) / inner_folds
    if selection_workers > 1 and by_selections <= by_paths:
        return ("selections", selection_workers)
    if path_workers > 1:
        return ("fold paths", path_workers)
    return ("serial", 1)


def _dictionary_elements(q_e: int, q_b: int) -> int:
    """The dictionary phase in float64 elements: the larger of the effect screen (two arm
    factors, their stacked copy and ``independent_columns`` at four times its input) and the
    bias screen (the bias factor and ``independent_columns`` on it)."""
    return max(12 * q_e * q_e, 5 * q_b * q_b)


#: Block-sized arrays a phase holds at once: a block being built with the raw columns and
#: the copy with the constant it is built from, or a block with one temporary of a pass
#: (X141 implementation review 1, M1: measured at most 2.8 blocks).
_BLOCK_COPIES = 3

#: Float64 vectors over the selection rows held through a selection, in addition to the
#: covariates: the treatment, source, responses, multipliers, weights, folds, masks and the
#: unpenalized columns.
_ROW_VECTORS = 12


def _block_bytes(rows: int, width: int) -> int:
    """One block of ``width`` columns: the whole ``rows`` when they fit in one."""
    return min(_BLOCK_BYTES, 8 * rows * width)


def _row_bytes(rows: int, covariates: int) -> int:
    """The selection rows' copy of ``W`` and the vectors over them."""
    return 8 * rows * (covariates + _ROW_VECTORS)


def _dictionary_bytes(q_e: int, q_b: int, rows: int, covariates: int) -> int:
    """The dictionary phase in bytes: the screens, the blocks the TSQR passes hold and the
    selection rows' arrays."""
    return (
        8 * _dictionary_elements(q_e, q_b)
        + _BLOCK_COPIES * _block_bytes(rows, q_e)
        + _row_bytes(rows, covariates)
    )


def _lasso_bytes(q: int, rows: int, covariates: int, raw: int, folds: int) -> int:
    """The lasso phase of a problem of at most ``q`` columns over ``folds`` inner folds, as the
    larger of its stages, with the selection rows' arrays held throughout.

    - Building the moments: one ``q^2`` accumulator and each fold's packed triangle
      (``q^2 / 2`` a fold, :class:`_FoldMoments`) beside the blocks of the streamed passes,
      whose build reads ``raw`` dictionary columns.
    - Solving the path (``5 q^2``) while the folds' packed moments are held, with the
      segment points of feature-sign search (at most ``q + 1`` crossings on ``q``
      coefficients, twice). The homotopy holds the Gram, its factor and ``G[I, A]``
      (``3 q^2``), and at most about ``4.25 q^2`` while it factors again; before a solve by
      feature-sign search it releases its two buffers, so the search holds the Gram and its
      own buffers (about ``4 q^2``), and the Newton fallback 3 to 3.8 ``q^2`` (X141 F2 plan
      sections 3.4 and 4). Assembling a fold's problem (``3.5 q^2`` beside the packed
      moments) is below it.
    """
    packed = 4 * folds * q * q
    building = 8 * q * q + packed + _BLOCK_COPIES * _block_bytes(rows, max(q, raw))
    searching = 8 * 5 * q * q + packed + min(_SEGMENT_BYTES, 16 * (q + 1) * q)
    return max(building, searching) + _row_bytes(rows, covariates)


@dataclass(frozen=True)
class SelectionBudget:
    """The predicted memory of the working-model selection, before any learner runs.

    Parameters
    ----------
    rows : tuple of ndarray of int
        The selection rows of each selection.
    bases : tuple
        The working basis fitted on each selection's rows, which the selection then uses.
    widths : tuple of tuple of int
        ``(effect, bias)`` dictionary widths of each selection, before the support and
        collinearity screens, so upper bounds on the selected dictionaries.
    peak_bytes : int
        The predicted peak in bytes above the arrays already held, the largest over the
        selections of the dictionary and the lasso phases.
    retained_bytes : int
        Bytes the parent retains from the nuisance map during parallel selection.
    """

    rows: tuple[IntArray, ...]
    bases: tuple[Any, ...]
    widths: tuple[tuple[int, int], ...]
    peak_bytes: int
    retained_bytes: int


def _retained_bytes(split: Folds, form: Form, *, missing: bool) -> int:
    """Task indices, nuisance map results and separate outer stacks in :func:`_fit_kept`."""
    folds = split.n_folds
    # Each outer or pair task partitions the rows. A single fold holds every row twice,
    # once in flatnonzero's held indices and once in the int64 training vector.
    tasks = folds * (folds + 1) // 2 if form == "cv" else folds
    indices = tasks * np.dtype(np.intp).itemsize
    if folds == 1:
        indices += np.dtype(np.int64).itemsize
    # Each row occurs in one outer result and, for CV, one pair result per other fold.
    # Six nuisance and four raw values include both source columns. The observed mask
    # adds q, g_delta and raw g_delta. The outer stacks hold one more copy per row.
    copies = folds + 1 if form == "cv" else 2
    columns = 13 if missing else 10
    return split.n * (indices + copies * columns * 8)


def _selection_rows(split: Folds, form: Form) -> list[IntArray]:
    if form == "cv":
        return [np.flatnonzero(split.assignment != v) for v in range(split.n_folds)]
    return [np.arange(split.assignment.size, dtype=np.int64)]


def selection_budget(
    covariates: FloatArray,
    split: Folds,
    form: Form,
    basis: Any,
    random_state: int,
    controls_only: bool,
    inner_folds: int,
    *,
    missing: bool,
) -> SelectionBudget:
    """Fit the working basis on each selection's rows and predict the selection's memory.

    The rows of each selection are fixed by the outer split, so this runs before any
    learner. The widths are those of ``[1, basis(W)]`` and of the bias dictionary
    ``[1, A, phi_-0, A phi_-0]`` (``phi`` itself with controls-only external data), before
    the screens drop columns.

    Parameters
    ----------
    covariates : ndarray of float
        ``W`` on every row.
    split : Folds
        The outer split.
    form : {"cv", "pooled"}
        The form of the fit.
    basis : Any
        The declared working basis, or ``None`` for :class:`WorkingBasis`.
    random_state : int
        The fit's seed.
    controls_only : bool
        Whether the external data hold controls only.
    inner_folds : int
        The inner folds of each selection's cross-validated lasso.
    missing : bool
        Whether the fit uses an observed outcome mask.

    Returns
    -------
    SelectionBudget
        The fitted bases, widths, selection peak and bytes retained from the nuisance map.
    """
    from ._working_basis import _with_constant

    rows = _selection_rows(split, form)
    bases, widths = [], []
    peak = 0
    for selection in rows:
        w = covariates[selection]
        fitted = fit_basis(basis, w, random_state)
        q_e = int(_with_constant(fitted, w[:1]).shape[1])
        q_b = q_e if controls_only else 2 * q_e
        bases.append(fitted)
        widths.append((q_e, q_b))
        n, p = selection.size, covariates.shape[1]
        peak = max(
            peak,
            _dictionary_bytes(q_e, q_b, n, p),
            _lasso_bytes(min(q_b, n), n, p, q_b, inner_folds),
            _lasso_bytes(min(q_e, n), n, p, q_e, inner_folds),
        )
    return SelectionBudget(
        tuple(rows),
        tuple(bases),
        tuple(widths),
        int(peak),
        _retained_bytes(split, form, missing=missing),
    )


def _size(count: int) -> str:
    return f"{count / 1024.0**3:,.1f} GiB" if count >= 1024**3 else f"{count / 1024.0**2:,.0f} MiB"


def check_selection_budget(
    budget: SelectionBudget,
    covariates: FloatArray,
    split: Folds,
    form: Form,
    basis: Any,
    random_state: int,
    controls_only: bool,
    inner_folds: int,
    max_memory_bytes: int | None,
    *,
    missing: bool,
) -> None:
    """Refuse a working-model selection predicted not to fit, before any learner runs.

    Raises
    ------
    MethodConfigurationError
        When the prediction exceeds ``max_memory_bytes``, or the memory available now.
    """
    from sklearn.base import clone

    from ..exceptions import MethodConfigurationError
    from ..utils.memory import check_memory_budget
    from ._working_basis import WorkingBasis

    q_e, q_b = max(budget.widths, key=lambda pair: pair[1])
    what = (
        f"Selecting adaptive TMLE's working models on {q_e:,} effect and {q_b:,} bias "
        "dictionary columns (the default WorkingBasis adds a product for every pair of "
        "covariates, so its width grows with the square of their number)"
    )
    # The prediction reads the widths before the screens: about 1.5 times the peak where the
    # screens keep most columns, and up to about 2.6 times where they drop most (implementation
    # review 2, m2).
    excess = (
        f"The prediction is computed at the dictionary widths before the screens, so it may "
        f"exceed the true peak by up to a factor of {_BUDGET_FACTOR:g} when the screens keep "
        "most columns and by more when they drop most"
    )
    try:
        check_memory_budget(
            budget.peak_bytes,
            max_memory_bytes=max_memory_bytes,
            what=what,
            factor=_BUDGET_FACTOR,
            excess=excess,
        )
        return
    except MethodConfigurationError:
        pass
    # Only a refused selection pays for fitting the cheaper basis its refusal names.
    alternative = (
        "Pass a working_basis= (basis= to fit_adaptive_tmle) transformer with fewer columns."
    )
    if basis is None or (isinstance(basis, WorkingBasis) and basis.interactions):
        additive = (
            WorkingBasis(interactions=False)
            if basis is None
            else clone(basis).set_params(interactions=False)
        )
        cheaper = selection_budget(
            covariates,
            split,
            form,
            additive,
            random_state,
            controls_only,
            inner_folds,
            missing=missing,
        )
        alternative = (
            f"Pass working_basis=cleverly.{additive!r} (basis= to fit_adaptive_tmle), which has "
            f"{max(width for _, width in cheaper.widths):,} bias columns and needs about "
            f"{_size(cheaper.peak_bytes)}, or a transformer with fewer columns."
        )
    check_memory_budget(
        budget.peak_bytes,
        max_memory_bytes=max_memory_bytes,
        what=what,
        factor=_BUDGET_FACTOR,
        alternative=alternative,
        excess=excess,
    )


def _units_bytes(units: Sequence[tuple[int, int, int]]) -> int:
    """The working units' arrays: ``phi`` at the effect width, ``psi``, ``psi0`` and
    ``psi1`` at the bias width, over each unit's rows."""
    return int(sum(8 * rows * (effect + 3 * bias) for rows, effect, bias in units))


def stratified_partition(
    source: FloatArray,
    outcome: FloatArray,
    observed: BoolArray | None,
    family: Literal["gaussian", "binomial"],
    n_folds: int,
    seed: int,
) -> Folds:
    """Draw a split that holds trial and external rows in proportion in every fold.

    The strata are ``S``, and ``S`` by ``Y`` for a binary outcome, with an unrecorded
    outcome as its own level, as ``atmle`` stratifies its folds. Each stratum is spread over
    the folds to within one row. When a stratum has fewer rows than folds the split
    stratifies by ``S`` alone, and when ``S`` has such a stratum too it is the plain
    :func:`~cleverly.learners.crossfit.random_partition`.

    Parameters
    ----------
    source : ndarray of float
        ``S``.
    outcome : ndarray of float
        ``Y``; any value where ``observed`` is false.
    observed : ndarray of bool or None
        ``Delta``, or ``None`` when every outcome is recorded.
    family : {"gaussian", "binomial"}
        The outcome family; only a binary outcome enters the strata.
    n_folds : int
        The folds requested.
    seed : int
        The seed of the draw.

    Returns
    -------
    Folds
        The split.
    """
    trial = (np.asarray(source) == 1.0).astype(np.int64)
    candidates: list[IntArray] = []
    if family == "binomial":
        level = np.asarray(outcome, dtype=float) == 1.0
        if observed is not None:
            level = np.where(observed, level, 2)
        candidates.append(trial + 2 * level.astype(np.int64))
    candidates.append(trial)
    for strata in candidates:
        if n_folds >= 2 and np.unique(strata, return_counts=True)[1].min() >= n_folds:
            return make_folds(
                strata.size, n_folds, stratify=strata.astype(float), random_state=seed
            )
    return random_partition(strata.size, n_folds, seed=seed)


def _select(
    data: _Data,
    rows: IntArray,
    values: Nuisances,
    inner: IntArray,
    controls_only: bool,
    basis: Any,
    random_state: int,
    force_arm: bool,
    fitted: Any = None,
    workers: int = 1,
) -> tuple[WorkingDictionary, Selection, Selection]:
    """Fit the dictionary and select both working models on the selection rows.

    ``fitted`` is the working basis already fitted on these rows, or ``None`` to fit it.
    ``workers`` is the number of processes a wide problem's inner fold paths may use
    (:func:`select_working_model`).
    """
    a, s, w = data.a[rows], data.s[rows], data.w[rows]
    bias_rows = np.flatnonzero(a == 0.0) if controls_only else np.arange(rows.size)
    dictionary = WorkingDictionary.fit(
        basis,
        w,
        a,
        s,
        bias_rows,
        controls_only=controls_only,
        covariate_names=data.names,
        random_state=random_state,
        fitted=fitted,
    )
    observed = None if data.observed is None else data.observed[rows]
    response_a, response_s = pseudo_responses(data.y[rows], observed, values)
    # The dictionaries are streamed a block of rows at a time (X141).
    phi = _Columns(lambda at: dictionary.phi(w[at]), np.arange(rows.size), dictionary.phi_keep.size)
    # ``workers`` is passed only when it is more than one, so a serial fit calls
    # select_working_model as before and a wrapper of it (the C1 hook) sees the same call.
    parallel = {"workers": workers} if workers > 1 else {}
    effect = select_working_model(phi, a - values.g, response_a, 1, inner, **parallel)
    psi = _Columns(
        lambda at: dictionary.psi(w[at], a[at]), np.arange(rows.size), dictionary.psi_keep.size
    )
    multiplier_s = s - values.source_at(a)
    # By default only the constant of the bias model is unpenalized, as the intercept of the
    # paper's lasso (Algorithm 1). The arm column A is penalized like every other column:
    # forced in, it gives the external arms free mean shifts, so they carry no information on
    # the effect's level and the fit's efficiency bound is the trial-only one. force_arm
    # leaves A unpenalized, as atmle's force_A = TRUE does; A is then always selected, and
    # the arm hierarchy has nothing to add.
    if force_arm and tuple(dictionary.psi_keep[:2]) != (0, 1):
        raise CapabilityError(
            "force_arm needs the bias dictionary's constant and arm column, and the "
            "selection rows leave the arm column out as collinear with the constant.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Use force_arm=False.",
        )
    bias = select_working_model(
        psi.take(bias_rows),
        multiplier_s[bias_rows],
        response_s[bias_rows],
        2 if force_arm else 1,
        inner[bias_rows],
        **parallel,
    )
    return dictionary, effect, bias if force_arm else arm_hierarchy(bias, dictionary.psi_arm)


def _selection_task(
    data: _Data,
    values: Nuisances,
    inner: IntArray,
    controls_only: bool,
    basis: Any,
    random_state: int,
    force_arm: bool,
    fitted: Any,
    workers: int,
) -> tuple[WorkingDictionary, Selection, Selection]:
    """:func:`_select` on every row of ``data``, which holds one selection's rows only, so a
    worker process receives no other row (X141 F2 stage C)."""
    rows = np.arange(data.y.size, dtype=np.int64)
    return _select(
        data, rows, values, inner, controls_only, basis, random_state, force_arm, fitted, workers
    )


def _rows_of(data: _Data, rows: IntArray) -> _Data:
    """``data`` on ``rows`` only."""
    return _Data(
        data.y[rows],
        data.a[rows],
        data.s[rows],
        data.w[rows],
        None if data.observed is None else data.observed[rows],
        data.family,
        data.names,
    )


def _nuisance_task(
    data: _Data,
    learners: _Learners,
    train: IntArray,
    held: IntArray,
    controls_only: bool,
    bounds: tuple[float, float],
    split: Folds,
    labels: tuple[int, ...],
) -> tuple[Nuisances, Any]:
    """The nuisances trained on ``train`` and predicted on ``held``, labelled as trained
    without the folds ``labels`` of ``split``; one task of the fit's nuisance map."""
    with contextlib.ExitStack() as stack:
        for label in labels:
            stack.enter_context(held_out(label, split))
        return _nuisances_on(
            data,
            learners,
            train,
            held,
            controls_only=controls_only,
            bounds=bounds,
            with_pibar=True,
        )


def _held(
    func: Callable[..., Any], *args: Any
) -> tuple[Any, BaseException | None, tuple[Any, ...]]:
    """Run ``func(*args)`` under its own recorder; return its value or its error, held, with
    the warnings it recorded."""
    with recording() as records:
        try:
            return func(*args), None, tuple(records)
        except Exception as error:
            # The worker's frames, which the parent's traceback of ``raise error`` lacks.
            error.add_note(traceback.format_exc())
            return None, error, tuple(records)


def _in_order(func: Callable[..., Any], payloads: list[tuple[Any, ...]], jobs: int) -> list[Any]:
    """``func`` over ``payloads`` in ``jobs`` worker processes, as if run one after another.

    Each task holds its error and its warnings, so the parent merges the warnings of the tasks
    up to the first that failed, in task order, and raises that task's error: what a serial
    loop would have warned and raised, whichever task finished first.
    """
    foreign = jobs != 1 and len(payloads) > 1
    outcomes = map_parallel(functools.partial(_held, func), payloads, n_jobs=jobs, memmap=False)
    values = []
    for value, error, records in outcomes:
        merge(records, foreign=foreign)
        if error is not None:
            raise error
        values.append(value)
    return values


def _picklable(value: Any) -> bool:
    """Whether ``value`` can be sent to a worker process."""
    import cloudpickle  # joblib depends on it, and loky sends tasks with it

    try:
        cloudpickle.dumps(value)
    except Exception:
        return False
    return True


def arm_hierarchy(selection: Selection, arm: BoolArray) -> Selection:
    """Add the arm column ``A`` to a bias selection that holds a column carrying ``A``.

    A selection without ``A`` but with ``A * f(W)`` states that the two external arms' biases
    differ by ``f(W)``, which is zero where ``f`` is. The dictionary centres its columns at the
    selection rows' means and puts its knots at their quantiles, so that zero is a sample
    quantity: the bias the selection then assumes away is of order ``n^{-1/2}`` at every ``n``,
    and the working model's projection misses the effect by that order, which the oracle
    approximation condition (arXiv:2405.07186v2, Theorem 1) forbids. With ``A`` in whenever an
    ``A`` column is, the only arm restriction a selection can make is that the external bias
    is the same in both arms, ``tau_S(W, 1) = tau_S(W, 0)``, which does not depend on how the
    columns are centred.

    Parameters
    ----------
    selection : Selection
        The lasso selection of the bias model.
    arm : ndarray of bool
        Marks the bias columns that carry ``A``; position 1 is ``A`` itself. All false when
        the external data are controls only.

    Returns
    -------
    Selection
        ``selection``, with ``A`` added to ``selected`` when another arm column is selected.
    """
    carries = np.asarray(arm, dtype=bool)
    if not carries.any() or 1 in selection.selected or not carries[selection.selected].any():
        return selection
    return replace(selection, selected=np.union1d(selection.selected, [1]).astype(np.int64))


def _unit(
    data: _Data,
    rows: IntArray,
    values: Nuisances,
    dictionary: WorkingDictionary,
    effect: Selection,
    bias: Selection,
    controls_only: bool,
) -> WorkingUnit:
    w, a = data.w[rows], data.a[rows]
    return WorkingUnit(
        outcome=data.y[rows],
        treatment=a,
        source=data.s[rows],
        observed=None if data.observed is None else data.observed[rows],
        phi=dictionary.phi(w, effect.selected),
        psi=dictionary.psi(w, a, bias.selected),
        psi0=dictionary.psi(w, 0.0, bias.selected),
        psi1=dictionary.psi(w, 1.0, bias.selected),
        nuisances=values,
        weights=np.full(rows.size, 1.0 / rows.size),
        controls_only=controls_only,
    )


@dataclass(frozen=True)
class _Targeted:
    units: list[WorkingUnit]
    beta_a: list[FloatArray]
    beta_s: list[FloatArray]
    directions: list[tuple[FloatArray, FloatArray] | None]
    evaluated: list[tuple[float, InfluenceParts]]
    epsilon: list[float]
    epsilon_effect: float | None
    epsilon_bias: list[float]
    converged: bool


def _pooled_mean(units: Sequence[WorkingUnit], values: Sequence[FloatArray]) -> float:
    """``mean_v P_v x`` over the selections."""
    return sum(float(np.sum(u.weights * x)) for u, x in zip(units, values, strict=True)) / len(
        units
    )


def _source_epsilon(
    units: Sequence[WorkingUnit], beta_s: Sequence[FloatArray], population: Population
) -> tuple[float, list[tuple[FloatArray, FloatArray, FloatArray, BoolArray]]]:
    """The fluctuation of ``Pi`` pooled over the units, and each unit's step."""
    steps = [_source_step(unit, beta, population) for unit, beta in zip(units, beta_s, strict=True)]
    rows = [step[3] for step in steps]
    count = len(units)
    epsilon = target_source(
        np.concatenate(
            [u.nuisances.source_at(u.treatment)[r] for u, r in zip(units, rows, strict=True)]
        ),
        np.concatenate([step[2][r] for step, r in zip(steps, rows, strict=True)]),
        np.concatenate([u.source[r] for u, r in zip(units, rows, strict=True)]),
        np.concatenate([u.weights[r] / count for u, r in zip(units, rows, strict=True)]),
    )
    return epsilon, steps


def _stopped(
    units: Sequence[WorkingUnit], evaluated: Sequence[tuple[float, InfluenceParts]], n: int
) -> tuple[bool, float, float]:
    """The stopping rule ``|P_n D| <= sd(D) / (sqrt(n) log n)``."""
    mean = _pooled_mean(units, [parts.total for _, parts in evaluated])
    spread = float(np.std(np.concatenate([parts.total for _, parts in evaluated])))
    threshold = spread / (np.sqrt(n) * np.log(n))
    return abs(mean) <= threshold, mean, threshold


def _not_converged(mean: float, threshold: float) -> None:
    _warn(
        f"the fluctuation of P(S = 1 | W, A) and the bias-model update did not meet the "
        f"stopping rule in {MAX_PASSES} passes; |P_n D| is {abs(mean):.3g}, above "
        f"{threshold:.3g}",
        ConvergenceWarning,
    )


def _target_pooled(units: list[WorkingUnit], population: Population, n: int) -> _Targeted:
    """Algorithm 1: refit, then alternate the ``Pi`` fluctuation with the bias-model refit."""
    (unit,) = units
    effect_fit, bias_fit = refit_unit(unit)
    assert effect_fit is not None
    beta_a, beta_s = effect_fit.beta, bias_fit.beta
    epsilons: list[float] = []
    converged = False
    for _ in range(MAX_PASSES):
        epsilon, ((k0, k1, *_),) = _source_epsilon([unit], [beta_s], population)
        epsilons.append(epsilon)
        unit = _fluctuated(unit, epsilon, k0, k1)
        beta_s = refit_unit(unit, effect=False)[1].beta
        evaluated = [evaluate(unit, beta_a, beta_s, population)]
        converged, mean, threshold = _stopped([unit], evaluated, n)
        if converged:
            break
    if not converged:
        _not_converged(mean, threshold)
    return _Targeted([unit], [beta_a], [beta_s], [None], evaluated, epsilons, None, [], converged)


def _target_cv(
    units: list[WorkingUnit],
    trains: list[WorkingUnit],
    models: list[tuple[int | None, WorkingDictionary, Selection, Selection, IntArray, int]],
    population: Population,
    n: int,
) -> _Targeted:
    """Appendix C, SR(1) step 4(b): refit on ``T_v``, then step along the target directions.

    The directions ``I^{-1} m`` are taken on each fold's training rows. The effect model's
    step is solved once. The bias model's direction depends on ``Pi``, so each pass
    fluctuates ``Pi`` on the validation and the training rows by the one ``epsilon`` solved
    on the validation rows, recomputes the training direction, and solves the bias step from
    the refit again.
    """
    fits = [
        refit_unit(train, where=f"Fold {model[0]}")
        for train, model in zip(trains, models, strict=True)
    ]
    refit_a = [fit[0].beta for fit in fits if fit[0] is not None]
    refit_s = [fit[1].beta for fit in fits]
    effect_directions = [target_directions(train, population)[0] for train in trains]
    epsilon_effect = pooled_epsilon(units, refit_a, refit_s, effect_directions, "effect")
    beta_a = [b + epsilon_effect * d for b, d in zip(refit_a, effect_directions, strict=True)]

    def bias_step(
        trains: list[WorkingUnit], units: list[WorkingUnit]
    ) -> tuple[float, list[FloatArray], list[FloatArray]]:
        directions = [target_directions(train, population)[1] for train in trains]
        step = pooled_epsilon(units, beta_a, refit_s, directions, "bias")
        return step, [b + step * d for b, d in zip(refit_s, directions, strict=True)], directions

    epsilon_bias, beta_s, bias_directions = bias_step(trains, units)
    epsilons: list[float] = []
    steps_bias = [epsilon_bias]
    converged = False
    for _ in range(MAX_PASSES):
        epsilon, steps = _source_epsilon(units, beta_s, population)
        epsilons.append(epsilon)
        units = [
            _fluctuated(unit, epsilon, step[0], step[1])
            for unit, step in zip(units, steps, strict=True)
        ]
        trains = [
            _fluctuated(train, epsilon, *_source_step(train, beta, population)[:2])
            for train, beta in zip(trains, beta_s, strict=True)
        ]
        epsilon_bias, beta_s, bias_directions = bias_step(trains, units)
        steps_bias.append(epsilon_bias)
        directions = list(zip(effect_directions, bias_directions, strict=True))
        evaluated = [
            evaluate(unit, ba, bs, population, directions=d)
            for unit, ba, bs, d in zip(units, beta_a, beta_s, directions, strict=True)
        ]
        converged, mean, threshold = _stopped(units, evaluated, n)
        if converged:
            break
    if not converged:
        _not_converged(mean, threshold)
    return _Targeted(
        units,
        beta_a,
        beta_s,
        list(directions),
        evaluated,
        epsilons,
        epsilon_effect,
        steps_bias,
        converged,
    )


def _assemble(
    data: _Data,
    targeted: _Targeted,
    models: list[tuple[int | None, WorkingDictionary, Selection, Selection, IntArray, int]],
    population: Population,
    form: Form,
    force_arm: bool,
    split: Folds,
    raw_pibar: FloatArray,
    controls_only: bool,
    n_external_treated: int,
    *,
    raw_g: FloatArray,
    bounds: tuple[float, float],
) -> AdaptiveTMLEFit:
    """The estimate, its standard error and the record of the targeting.

    The CV form's variance re-evaluates each fold's influence function on its validation
    rows with the directions of :func:`variance_directions`, estimated on every row with the
    targeted nuisances stacked over the folds; the estimate, the scores and the stopping rule
    keep the targeting's own evaluation.
    """
    n = data.y.size
    units, evaluated = targeted.units, targeted.evaluated
    every = np.arange(n, dtype=np.int64)
    stacked = (
        _stack(
            [
                (rows, u.nuisances)
                for rows, u in zip(_evaluation_rows(split, form), units, strict=True)
            ],
            n,
        )
        if form == "cv"
        else None
    )
    influence = np.full(n, np.nan)
    working: list[WorkingModel] = []
    variances: list[float] = []
    fallbacks: list[int] = []
    for unit, (estimate, parts), ba, bs, d, model, fold_rows in zip(
        units,
        evaluated,
        targeted.beta_a,
        targeted.beta_s,
        targeted.directions,
        models,
        _evaluation_rows(split, form),
        strict=True,
    ):
        fold, dictionary, effect, bias, inner, selection_rows = model
        chosen: tuple[FloatArray, FloatArray] | None = None
        fallback = (False, False)
        if d is None:
            total = parts.total
            variance = float(np.mean(total**2))
        else:
            assert stacked is not None
            measure = _unit(data, every, stacked, dictionary, effect, bias, controls_only)
            direction_a, direction_s = variance_directions(measure, population)
            fallback = (direction_a is None, direction_s is None)
            chosen = (
                d[0] if direction_a is None else direction_a,
                d[1] if direction_s is None else direction_s,
            )
            total = evaluate(unit, ba, bs, population, directions=chosen)[1].total
            variance = float(np.var(total))
            if any(fallback):
                fallbacks.append(int(fold) if fold is not None else 0)
        influence[fold_rows] = total
        variances.append(variance)
        working.append(
            WorkingModel(
                fold,
                dictionary,
                effect,
                bias,
                ba,
                bs,
                d,
                inner,
                selection_rows,
                estimate,
                variance,
                chosen,
                fallback,
            )
        )
    if fallbacks:
        _warn(
            f"the working models of fold(s) {', '.join(str(v) for v in fallbacks)} have fewer "
            f"than {VARIANCE_ROWS_PER_COLUMN} rows per selected column, or collinear columns, "
            "so their variance takes the working model's direction from the fold's training "
            "rows; that standard error is consistent but carries the training direction's "
            "estimation error, so it can be too large",
            UserWarning,
        )
    _, _, threshold = _stopped(units, evaluated, n)
    scores = ScoreResiduals(
        effect_model=abs(_pooled_mean(units, [parts.effect_model for _, parts in evaluated])),
        bias_model=abs(_pooled_mean(units, [parts.bias_model for _, parts in evaluated])),
        source=abs(_pooled_mean(units, [parts.source for _, parts in evaluated])),
        influence=abs(_pooled_mean(units, [parts.total for _, parts in evaluated])),
        threshold=threshold,
    )
    return AdaptiveTMLEFit(
        estimate=float(np.mean([estimate for estimate, _ in evaluated])),
        std_error=float(np.sqrt(np.mean(variances) / n)),
        influence_curve=influence,
        population=population,
        form=form,
        force_arm=force_arm,
        working_models=tuple(working),
        epsilon=tuple(targeted.epsilon),
        epsilon_effect=targeted.epsilon_effect,
        epsilon_bias=tuple(targeted.epsilon_bias),
        passes=len(targeted.epsilon),
        converged=targeted.converged,
        scores=scores,
        diagnostics=_diagnostics(
            data, units, split, form, raw_pibar, controls_only, n_external_treated, population
        ),
        folds=split,
        treatment_probability=raw_g,
        source_probability=raw_pibar,
        probability_bounds=(float(bounds[0]), float(bounds[1])),
    )


def _evaluation_rows(split: Folds, form: Form) -> list[IntArray]:
    if form == "pooled":
        return [np.arange(split.n, dtype=np.int64)]
    return [np.flatnonzero(split.assignment == v) for v in range(split.n_folds)]


def _diagnostics(
    data: _Data,
    units: list[WorkingUnit],
    split: Folds,
    form: Form,
    raw_pibar: FloatArray,
    controls_only: bool,
    n_external_treated: int,
    population: Population,
) -> AdaptiveTMLEDiagnostics:
    external = data.s == 0.0
    trial = ~external
    values = raw_pibar[external]
    g = np.full(data.y.size, np.nan)
    for unit, rows in zip(units, _evaluation_rows(split, form), strict=True):
        g[rows] = unit.nuisances.g
    below = float(np.mean(values < SOURCE_FLOOR))
    # Assumption A3 (the trial covers the external rows) is needed only when the effect is
    # averaged over every row; the trial population never evaluates Q at an uncovered row.
    if below > 0.0 and population == "pooled":
        _warn(
            f"{below:.1%} of the external rows have an estimated trial-enrollment probability "
            f"P(S = 1 | W) below {SOURCE_FLOOR} (smallest {values.min():.3g}); the effect "
            "averaged over the pooled covariates relies on trial rows like them",
            PositivityWarning,
        )
    q05, q25, q50 = (float(v) for v in np.quantile(values, [0.05, 0.25, 0.5]))
    return AdaptiveTMLEDiagnostics(
        n=int(data.y.size),
        n_trial=int(np.sum(trial)),
        n_external=int(np.sum(external)),
        n_external_treated=n_external_treated,
        controls_only=controls_only,
        external_source_min=float(values.min()),
        external_source_quantiles=(q05, q25, q50),
        external_source_below_floor=below,
        trial_row_treatment_range=(float(np.min(g[trial])), float(np.max(g[trial]))),
    )
