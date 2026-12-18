"""Working-model dictionaries for adaptive TMLE of a trial pooled with external data.

Adaptive TMLE (van der Laan, Qiu, Tarp and van der Laan, arXiv:2405.07186v2, Sections 4-5)
selects two working models by a lasso over a dictionary of functions:

``phi(W)``
    the dictionary of the conditional effect ``tau_A(W)`` on the pooled data, with
    ``phi_0 = 1``;
``psi(W, A)``
    the dictionary of the bias ``tau_S(W, A)`` between the trial and the external data,
    ``[1, A, phi_-0(W), A phi_-0(W)]`` with ``phi_-0`` the columns of ``phi`` other than
    the constant. When the external data hold controls only, the bias is learned on the
    control rows, so ``psi(W, A) = phi(W)``.

:class:`WorkingBasis` is the default transformer of ``W`` into the non-constant columns of
``phi``. :class:`WorkingDictionary` adds the constant, builds ``psi``, drops the columns
with too little support among the rows that identify them (:func:`supported_columns`) and
drops exactly collinear columns with a pivoted QR on the selection rows
(:func:`independent_columns`). A declared transformer replaces :class:`WorkingBasis` and
goes through the same steps.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg
from sklearn.base import BaseEstimator, TransformerMixin, clone

from .._typing import BoolArray, FloatArray, IntArray
from ..learners._fitting import seed_unset

__all__ = [
    "COLLINEARITY_TOLERANCE",
    "CONTINUOUS_LEVELS",
    "WorkingBasis",
    "WorkingDictionary",
    "bias_columns",
    "fit_basis",
    "independent_columns",
    "minimum_support",
    "supported_columns",
]

#: The relative size below which a column's part outside the span of the columns kept
#: before it counts as zero, so that the column is dropped as exactly collinear.
COLLINEARITY_TOLERANCE = 1e-10

#: The fewest distinct values on the fit rows for which a covariate gets a linear term and
#: hinge columns rather than level indicators.
CONTINUOUS_LEVELS = 9


class WorkingBasis(TransformerMixin, BaseEstimator):
    """The default dictionary of the working models, without its constant.

    A covariate with at least :data:`CONTINUOUS_LEVELS` distinct values on the fit rows gets
    its standardized linear term ``z = (x - mean) / sd`` and the first-order hinges
    ``(z - k_j)_+`` at ``n_knots`` interior quantiles of ``z`` on the fit rows. The linear
    function is then one column, and each hinge is exactly zero below its knot. A covariate
    with fewer distinct values gets one indicator column for each level other than the
    smallest. Each pair of covariates then gets the product of their standardized values. A
    covariate constant on the fit rows contributes no column.

    Parameters
    ----------
    n_knots : int, default=5
        The number of interior quantile knots of each continuous covariate.
    interactions : bool, default=True
        Whether to add the pairwise products.

    Attributes
    ----------
    unscreened_ : ndarray of bool
        Marks the linear terms, which the support screen of :class:`WorkingDictionary`
        always keeps.

    See Also
    --------
    cleverly.AdaptiveTMLEMethod : Takes a basis as ``working_basis=``; ``None`` is this
        basis at its defaults.

    Examples
    --------
    Without the pairwise products the width grows linearly in the number of covariates,
    which is what a memory refusal of the default basis suggests:

    >>> import numpy as np
    >>> from cleverly import WorkingBasis
    >>> X = np.random.default_rng(0).normal(size=(200, 3))
    >>> WorkingBasis().fit(X).transform(X).shape
    (200, 21)
    >>> WorkingBasis(interactions=False).fit(X).transform(X).shape
    (200, 18)
    """

    def __init__(self, n_knots: int = 5, interactions: bool = True) -> None:
        self.n_knots = n_knots
        self.interactions = interactions

    def fit(self, X: Any, y: Any = None) -> WorkingBasis:
        """Learn the scales, knots and levels on the fit rows.

        Parameters
        ----------
        X : array-like of shape (n, d)
            The covariates of the fit rows.
        y : None
            Ignored.

        Returns
        -------
        WorkingBasis
            The fitted transformer.
        """
        del y
        matrix = _as_matrix(X)
        self.mean_ = matrix.mean(axis=0)
        self.scale_ = matrix.std(axis=0)
        self.knots_: dict[int, FloatArray] = {}
        self.levels_: dict[int, FloatArray] = {}
        probabilities = np.arange(1, self.n_knots + 1) / (self.n_knots + 1)
        unscreened: list[bool] = []
        for j in range(matrix.shape[1]):
            values = np.unique(matrix[:, j])
            if values.size >= CONTINUOUS_LEVELS:
                z = (matrix[:, j] - self.mean_[j]) / self.scale_[j]
                self.knots_[j] = np.unique(np.quantile(z, probabilities))
                unscreened.extend([True] + [False] * self.knots_[j].size)
            else:
                self.levels_[j] = values[1:]
                unscreened.extend([False] * self.levels_[j].size)
        varying = [j for j in range(matrix.shape[1]) if self.scale_[j] > 0.0]
        self.pairs_ = (
            [(j, k) for i, j in enumerate(varying) for k in varying[i + 1 :]]
            if self.interactions
            else []
        )
        unscreened.extend([False] * len(self.pairs_))
        self.unscreened_ = np.asarray(unscreened, dtype=bool)
        self.n_features_in_ = matrix.shape[1]
        return self

    def transform(self, X: Any) -> FloatArray:
        """Map covariates to the dictionary columns.

        Parameters
        ----------
        X : array-like of shape (m, d)
            The covariates.

        Returns
        -------
        ndarray of float
            The ``(m, q)`` columns, in the order of :meth:`get_feature_names_out`.
        """
        matrix = _as_matrix(X)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(
                f"the working basis was fitted on {self.n_features_in_} covariates; got "
                f"{matrix.shape[1]}"
            )
        standardized = (matrix - self.mean_) / np.where(self.scale_ > 0.0, self.scale_, 1.0)
        widths = [
            1 + self.knots_[j].size if j in self.knots_ else self.levels_[j].size
            for j in range(matrix.shape[1])
        ]
        # Every column is written into one array in place, with the values the column-wise
        # build gave (X141 F2: the per-column stacking dominated the dictionary's build).
        out = np.empty((matrix.shape[0], sum(widths) + len(self.pairs_)))
        at = 0
        for j, width in enumerate(widths):
            view = out[:, at : at + width]
            if j in self.knots_:
                z = standardized[:, j]
                view[:, 0] = z
                np.subtract(z[:, None], self.knots_[j][None, :], out=view[:, 1:])
                np.maximum(view[:, 1:], 0.0, out=view[:, 1:])
            else:
                np.equal(matrix[:, j][:, None], self.levels_[j][None, :], out=view)
            at += width
        if self.pairs_:
            first, second = (np.asarray(index) for index in zip(*self.pairs_, strict=True))
            np.multiply(standardized[:, first], standardized[:, second], out=out[:, at:])
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Name each dictionary column.

        Parameters
        ----------
        input_features : sequence of str or None
            The covariate names. ``None`` names them ``x0``, ``x1``, and so on.

        Returns
        -------
        ndarray of str
            One name for each column of :meth:`transform`.
        """
        names = (
            [f"x{j}" for j in range(self.n_features_in_)]
            if input_features is None
            else [str(name) for name in input_features]
        )
        out: list[str] = []
        for j in range(self.n_features_in_):
            if j in self.knots_:
                out.append(names[j])
                out.extend(f"{names[j]}_hinge{b}" for b in range(self.knots_[j].size))
            else:
                out.extend(f"{names[j]}=={level:g}" for level in self.levels_[j])
        out.extend(f"{names[j]}*{names[k]}" for j, k in self.pairs_)
        return np.asarray(out, dtype=object)


def _as_matrix(X: Any) -> FloatArray:
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2:
        raise ValueError(f"covariates must be a 2-D array; got shape {matrix.shape}")
    return matrix


def independent_columns(
    matrix: FloatArray, n_fixed: int, tol: float = COLLINEARITY_TOLERANCE
) -> IntArray:
    """The columns of a matrix that a pivoted QR keeps, with the leading ones forced in.

    The first ``n_fixed`` columns are kept and must be linearly independent. Each other
    column is scaled to unit norm, its projection on the fixed columns is removed, and a
    QR decomposition with column pivoting orders what is left. A column is kept while its
    pivot exceeds ``tol``, so a column whose part outside the span of the columns kept
    before it is below ``tol`` of its own norm is dropped. A zero column is dropped.

    Parameters
    ----------
    matrix : ndarray of float
        The ``(n, p)`` columns on the selection rows.
    n_fixed : int
        The number of leading columns that are always kept.
    tol : float, default=1e-10
        The relative pivot below which a column is dropped.

    Returns
    -------
    ndarray of int
        The kept column positions, ascending.

    Raises
    ------
    ValueError
        When the fixed columns are collinear on these rows.
    """
    x = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(x, axis=0)
    fixed = x[:, :n_fixed]
    if n_fixed:
        if np.any(norms[:n_fixed] == 0.0):
            raise ValueError("an unpenalized working-model column is zero on the selection rows")
        q, r = np.linalg.qr(fixed / norms[:n_fixed])
        if np.min(np.abs(np.diag(r))) <= tol:
            raise ValueError("the unpenalized working-model columns are collinear")
    else:
        q = np.zeros((x.shape[0], 0))
    rest = np.flatnonzero(norms[n_fixed:] > 0.0) + n_fixed
    if rest.size == 0:
        return np.arange(n_fixed, dtype=np.int64)
    scaled = x[:, rest] / norms[rest]
    residual = scaled - q @ (q.T @ scaled)
    _, factor, pivots = scipy.linalg.qr(residual, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(factor))
    rank = int(np.sum(diagonal > tol))
    kept = np.sort(rest[pivots[:rank]])
    return np.concatenate([np.arange(n_fixed, dtype=np.int64), kept.astype(np.int64)])


def bias_columns(phi: FloatArray, treatment: FloatArray | float, controls_only: bool) -> FloatArray:
    """``[1, A, phi_-0, A phi_-0]``, or ``phi`` itself when the external data are controls.

    Parameters
    ----------
    phi : ndarray of float
        The ``(n, J)`` kept columns of the effect dictionary; column 0 is the constant.
    treatment : ndarray of float or float
        The treatment value at which to build the columns, one per row or one for every row.
    controls_only : bool
        Whether the external data hold controls only.

    Returns
    -------
    ndarray of float
        The ``(n, K)`` raw bias dictionary, before its collinear columns are dropped.
    """
    if controls_only:
        return np.asarray(phi, dtype=float)
    a = np.broadcast_to(np.asarray(treatment, dtype=float), (phi.shape[0],)).reshape(-1, 1)
    rest = phi[:, 1:]
    return np.column_stack([np.ones(phi.shape[0]), a[:, 0], rest, a * rest])


def minimum_support(rows: int) -> int:
    """``k_min = max(10, ceil(sqrt(n) / 2))``, the support a column needs on ``n`` rows.

    Parameters
    ----------
    rows : int
        The rows the working model is selected on.

    Returns
    -------
    int
        The fewest nonzero rows a dictionary column needs in each group of
        :func:`supported_columns`.
    """
    return max(10, int(np.ceil(np.sqrt(rows) / 2.0)))


def supported_columns(
    matrix: FloatArray,
    groups: tuple[BoolArray, BoolArray],
    arm_columns: BoolArray,
    arm_rows: BoolArray,
    fixed: BoolArray,
    k_min: int,
) -> IntArray:
    """The columns that are nonzero on at least ``k_min`` rows of each of two groups.

    For a column marked in ``arm_columns`` only the rows marked in ``arm_rows`` count.
    Columns marked in ``fixed`` are always kept.

    Parameters
    ----------
    matrix : ndarray of float
        The ``(n, p)`` columns on the selection rows.
    groups : tuple of ndarray of bool
        The two row groups, such as the external and the trial rows.
    arm_columns : ndarray of bool
        The columns that live in one arm (the ``A`` columns of the bias dictionary).
    arm_rows : ndarray of bool
        The rows of that arm.
    fixed : ndarray of bool
        The columns that are always kept.
    k_min : int
        The fewest nonzero rows a column needs in each group.

    Returns
    -------
    ndarray of int
        The kept column positions, ascending.
    """
    nonzero = np.asarray(matrix, dtype=float) != 0.0
    everywhere = np.ones(matrix.shape[0], dtype=bool)
    kept = [
        j
        for j in range(matrix.shape[1])
        if fixed[j]
        or all(
            int(np.sum(nonzero[(arm_rows if arm_columns[j] else everywhere) & group, j])) >= k_min
            for group in groups
        )
    ]
    return np.asarray(kept, dtype=np.int64)


def fit_basis(basis: Any, covariates: Any, random_state: int | None) -> Any:
    """Fit a copy of the working basis on ``covariates``.

    Parameters
    ----------
    basis : transformer or None
        The basis; ``None`` is the default :class:`WorkingBasis`.
    covariates : array-like of shape (n, d)
        The rows it is fitted on.
    random_state : int or None
        The fit's seed, which every ``random_state`` of ``basis`` that is ``None`` takes.

    Returns
    -------
    transformer
        The fitted copy; ``basis`` itself is left unfitted.
    """
    return clone(WorkingBasis() if basis is None else seed_unset(basis, random_state)).fit(
        covariates
    )


@dataclass(frozen=True)
class WorkingDictionary:
    """The two working-model dictionaries of one selection, fitted on its selection rows.

    Each dictionary is screened for support (:func:`supported_columns`) and then reduced to
    linearly independent columns (:func:`independent_columns`). An effect column must be
    nonzero on ``k_min`` treated and ``k_min`` control rows. A bias column must be nonzero on
    ``k_min`` external and ``k_min`` trial rows, counting only the treated rows for a column
    that carries ``A``. ``k_min`` is :func:`minimum_support` of the rows the model is selected
    on. A column nonzero on a handful of rows of one group cannot identify its coefficient
    there. The constant, ``A``, and the columns the basis marks in an ``unscreened_``
    attribute (the linear terms of :class:`WorkingBasis`) and their ``A`` products are always
    kept.

    Parameters
    ----------
    basis : Any
        The fitted transformer of ``W`` into the non-constant columns of ``phi``.
    phi_keep : ndarray of int
        The positions of ``[1, basis(W)]`` that were kept. Position 0 is the constant.
    psi_keep : ndarray of int
        The positions of :func:`bias_columns` that were kept. Position 0 is the constant
        and, with external rows in both arms, position 1 is ``A``.
    controls_only : bool
        Whether the external data hold controls only.
    names : tuple of str
        The names of the columns of ``[1, basis(W)]``.
    phi_unsupported : ndarray of int
        The positions of ``[1, basis(W)]`` that the support screen dropped.
    psi_unsupported : ndarray of int
        The positions of :func:`bias_columns` that the support screen dropped.
    """

    basis: Any
    phi_keep: IntArray
    psi_keep: IntArray
    controls_only: bool
    names: tuple[str, ...]
    phi_unsupported: IntArray
    psi_unsupported: IntArray

    @classmethod
    def fit(
        cls,
        basis: Any,
        covariates: FloatArray,
        treatment: FloatArray,
        source: FloatArray,
        bias_rows: IntArray,
        *,
        controls_only: bool,
        covariate_names: Sequence[str] | None = None,
        random_state: int | None = None,
        fitted: Any = None,
    ) -> WorkingDictionary:
        """Fit a clone of ``basis`` on the selection rows and keep the supported columns.

        Parameters
        ----------
        basis : Any
            A scikit-learn transformer of ``W``, or ``None`` for :class:`WorkingBasis`.
        covariates : ndarray of float
            ``W`` on the selection rows.
        treatment : ndarray of float
            ``A`` on the selection rows.
        source : ndarray of float
            ``S`` on the selection rows.
        bias_rows : ndarray of int
            The positions, within the selection rows, that the bias model is selected on.
        controls_only : bool
            Whether the external data hold controls only.
        covariate_names : sequence of str or None
            The names of the columns of ``covariates``, which name the dictionary's columns.
            ``None`` names them ``x0``, ``x1``, and so on.
        random_state : int or None
            The fit's seed, which every ``random_state`` of ``basis`` that is ``None`` takes,
            so a stochastic basis (random features) fits the same way on every run.
            ``None`` leaves ``basis`` as it is.
        fitted : Any
            ``basis`` already fitted on these rows by the selection's memory check, which is
            then used as it is; ``None`` fits it here.

        Returns
        -------
        WorkingDictionary
            The fitted dictionaries.
        """
        if fitted is None:
            fitted = fit_basis(basis, covariates, random_state)
        covariates = np.asarray(covariates, dtype=float)
        treatment = np.asarray(treatment, dtype=float)
        n = treatment.size
        width = _with_constant(fitted, covariates[:1]).shape[1]
        marked = getattr(fitted, "unscreened_", None)
        unscreened = np.r_[
            True,
            np.zeros(width - 1, dtype=bool) if marked is None else np.asarray(marked, bool),
        ]
        treated = treatment == 1.0
        on_bias = np.zeros(n, dtype=bool)
        on_bias[bias_rows] = True
        external = np.asarray(source, dtype=float) == 0.0
        # Pass 1: the nonzero rows of each raw column, by arm on the selection rows and by
        # source and arm on the bias rows (X141: the raw columns are built a block of rows at
        # a time and never held whole).
        arm_counts = np.zeros((2, width), dtype=np.int64)
        bias_counts = np.zeros((2, 2, width), dtype=np.int64)
        for where, block in _blocks(fitted, covariates, width):
            nonzero = block != 0.0
            del block
            arm = treated[where]
            arm_counts[1] += nonzero[arm].sum(axis=0)
            arm_counts[0] += nonzero[~arm].sum(axis=0)
            for g, group in enumerate((external[where], ~external[where])):
                for t in (0, 1):
                    rows = on_bias[where] & group & (arm if t else ~arm)
                    bias_counts[g, t] += nonzero[rows].sum(axis=0)
        k_phi = minimum_support(n)
        phi_supported = np.asarray(
            [j for j in range(width) if unscreened[j] or arm_counts[:, j].min() >= k_phi],
            dtype=np.int64,
        )
        # Pass 2: the R factors of the supported columns on the control and the treated
        # rows. A matrix with the same Gram as the columns gives the same pivoted QR, so the
        # collinearity screen runs on the stacked factors.
        factors = _arm_factors(fitted, covariates, width, phi_supported, treated)
        phi_keep = phi_supported[independent_columns(np.vstack(factors), 1)]
        kept = np.searchsorted(phi_supported, phi_keep)
        rest = unscreened[phi_keep][1:]
        if controls_only:
            fixed = np.r_[True, rest]
            counts = bias_counts[:, 0, :][:, phi_keep]
            psi_rows = int(np.sum(on_bias))
        else:
            fixed = np.r_[True, True, rest, rest]
            all_arms = bias_counts.sum(axis=1)[:, phi_keep]
            treated_only = bias_counts[:, 1, :][:, phi_keep]
            # [1, A, phi_-0, A phi_-0]: A is nonzero on the treated rows.
            counts = np.column_stack(
                [all_arms[:, :1], treated_only[:, :1], all_arms[:, 1:], treated_only[:, 1:]]
            )
            psi_rows = int(np.sum(on_bias))
        k_psi = minimum_support(psi_rows)
        psi_supported = np.asarray(
            [j for j in range(counts.shape[1]) if fixed[j] or counts[:, j].min() >= k_psi],
            dtype=np.int64,
        )
        bias_on_rows = np.flatnonzero(on_bias)
        if controls_only or np.array_equal(bias_on_rows, np.arange(n)):
            # The bias rows' factors are the selection rows' when every row is a bias row,
            # and the control rows' when the external data are controls only.
            control, treated_factor = factors[0][:, kept], factors[1][:, kept]
            del factors
        else:
            del factors
            control, treated_factor = (
                f[:, kept]
                for f in _arm_factors(
                    fitted, covariates, width, phi_supported, treated[bias_on_rows], bias_on_rows
                )
            )
        bias_factor = _bias_factor(control, treated_factor, psi_supported, controls_only)
        del control, treated_factor
        psi_keep = psi_supported[independent_columns(bias_factor, 1 if controls_only else 2)]
        del bias_factor
        return cls(
            fitted,
            phi_keep,
            psi_keep,
            controls_only,
            _names(fitted, width, covariate_names),
            np.setdiff1d(np.arange(width), phi_supported),
            np.setdiff1d(np.arange(counts.shape[1]), psi_supported),
        )

    def phi(self, covariates: FloatArray, columns: IntArray | None = None) -> FloatArray:
        """The kept effect columns at ``W``.

        Parameters
        ----------
        covariates : ndarray of float
            ``W``, one row per point.

        Returns
        -------
        ndarray of float
            The ``(m, J)`` columns.
        """
        keep = self.phi_keep if columns is None else self.phi_keep[np.asarray(columns)]
        covariates = _as_matrix(covariates)
        width = len(self.names)
        out = np.empty((covariates.shape[0], keep.size))
        for where, block in _blocks(self.basis, covariates, width, share=_BUILD_SHARE):
            np.take(block, keep, axis=1, out=out[where])
            del block
        return out

    def psi(
        self,
        covariates: FloatArray,
        treatment: FloatArray | float,
        columns: IntArray | None = None,
    ) -> FloatArray:
        """The kept bias columns at ``(W, A)``.

        Parameters
        ----------
        covariates : ndarray of float
            ``W``, one row per point.
        treatment : ndarray of float or float
            ``A`` at each point, or one value for every point.

        Returns
        -------
        ndarray of float
            The ``(m, K)`` columns.
        """
        keep = self.psi_keep if columns is None else self.psi_keep[np.asarray(columns)]
        covariates = _as_matrix(covariates)
        arm = np.broadcast_to(np.asarray(treatment, dtype=float), (covariates.shape[0],))
        out = np.empty((covariates.shape[0], keep.size))
        q = self.phi_keep.size
        if self.controls_only:
            source, carries = keep, np.zeros(keep.size, dtype=bool)
        else:
            # Raw bias column j of [1, A, phi_-0, A phi_-0] is phi column source[j], times A
            # where carries[j]. The columns are written into ``out`` directly (X141).
            raw = np.r_[0, 0, np.arange(1, q), np.arange(1, q)]
            source, carries = (
                raw[keep],
                np.r_[False, True, np.zeros(q - 1, bool), np.ones(q - 1, bool)][keep],
            )
        step = _block_rows(max(q * 2, len(self.names)), _BUILD_SHARE)
        for start in range(0, covariates.shape[0], step):
            where = slice(start, min(start + step, covariates.shape[0]))
            phi = self.phi(covariates[where])
            np.take(phi, source, axis=1, out=out[where])
            del phi
            if np.any(carries):
                view = out[where]
                view[:, carries] = view[:, carries] * arm[where][:, None]
        return out

    @property
    def phi_names(self) -> tuple[str, ...]:
        """The names of the kept effect columns."""
        return tuple(self.names[j] for j in self.phi_keep)

    @property
    def psi_names(self) -> tuple[str, ...]:
        """The names of the kept bias columns."""
        raw = self._bias_names()
        return tuple(raw[j] for j in self.psi_keep)

    @property
    def psi_arm(self) -> BoolArray:
        """Marks the kept bias columns that carry ``A``: ``A`` and its products.

        All false when the external data are controls only.
        """
        if self.controls_only:
            return np.zeros(self.psi_keep.size, dtype=bool)
        return np.asarray((self.psi_keep == 1) | (self.psi_keep >= 1 + self.phi_keep.size))

    @property
    def unsupported_phi_names(self) -> tuple[str, ...]:
        """The names of the effect columns that the support screen dropped."""
        return tuple(self.names[j] for j in self.phi_unsupported)

    @property
    def unsupported_psi_names(self) -> tuple[str, ...]:
        """The names of the bias columns that the support screen dropped."""
        raw = self._bias_names()
        return tuple(raw[j] for j in self.psi_unsupported)

    def _bias_names(self) -> list[str]:
        rest = [self.names[j] for j in self.phi_keep[1:]]
        if self.controls_only:
            return ["1", *rest]
        return ["1", "A", *rest, *(f"A*{name}" for name in rest)]


#: The bytes of one block of rows of the raw dictionary, which is built a block at a time.
_BLOCK_BYTES = 32 * 1024**2


#: The share of a block that :meth:`WorkingDictionary.phi` and :meth:`~WorkingDictionary.psi`
#: give each of their own temporaries (the raw columns, their copy with the constant, the
#: effect columns of a bias block), so that a block they build with everything they hold
#: while building it stays within two blocks (X141).
_BUILD_SHARE = 4


def _block_rows(width: int, share: int = 1) -> int:
    return max(1, _BLOCK_BYTES // (8 * share * max(int(width), 1)))


def _blocks(
    basis: Any,
    covariates: FloatArray,
    width: int,
    rows: IntArray | None = None,
    share: int = 1,
) -> Iterator[tuple[slice, FloatArray]]:
    """``[1, basis(W)]`` a block of rows at a time, with the positions of each block.

    ``rows`` restricts ``W`` to those rows, taken a block at a time, without copying them
    whole; the positions then count within ``rows``.
    """
    count = covariates.shape[0] if rows is None else rows.size
    step = _block_rows(width, share)
    for start in range(0, count, step):
        where = slice(start, min(start + step, count))
        block = _with_constant(basis, covariates[where if rows is None else rows[where]])
        yield where, block
        del block


def _arm_factors(
    basis: Any,
    covariates: FloatArray,
    width: int,
    columns: IntArray,
    treated: BoolArray,
    rows: IntArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """The R factors of the raw columns ``columns`` on the control and the treated rows.

    Sequential TSQR (Demmel, Grigori, Hoemmen and Langou 2008, Section 2.1): each block's
    rows are stacked under the factor so far and reduced by a QR. The factor has the Gram,
    and so the column norms, projections and pivoted QR, of the columns themselves.
    ``rows`` restricts the factors to those rows of ``covariates``, and ``treated`` is then
    given on them.
    """
    factors = [np.zeros((0, columns.size)), np.zeros((0, columns.size))]
    for where, block in _blocks(basis, covariates, width, rows):
        arm = treated[where]
        parts = [block[np.ix_(~arm, columns)], block[np.ix_(arm, columns)]]
        del block
        for t in (0, 1):
            if parts[t].shape[0] and factors[t].shape[0] == columns.size > 0:
                # A square factor so far: the QR of [R; block] by LAPACK's triangular-
                # pentagonal QR, which leaves R's zeros alone, so a block costs about
                # 2 rows q^2 and not 2 (rows + q) q^2 - 2 q^3 / 3 (X141 F2).
                # The Fortran-ordered factor is overwritten in place by its successor.
                factor, factors[t] = factors[t], np.zeros((0, 0))
                part, parts[t] = parts[t], np.zeros((0, 0))
                factors[t] = _stacked_r(factor, part)
                del factor, part
            elif parts[t].shape[0]:
                stacked = np.empty(
                    (factors[t].shape[0] + parts[t].shape[0], columns.size), order="F"
                )
                stacked[: factors[t].shape[0]] = factors[t]
                stacked[factors[t].shape[0] :] = parts[t]
                parts[t] = factors[t] = np.zeros((0, 0))
                # LAPACK's QR in place: R is the upper triangle of the first q rows; the
                # rows below would grow the factor with the rows, and are dropped by copy.
                qr = _r_in_place(stacked)
                factors[t] = np.asfortranarray(np.triu(qr[: min(qr.shape)]))
                del stacked, qr
    return factors[0], factors[1]


def _bias_factor(
    control: FloatArray, treated: FloatArray, supported: IntArray, controls_only: bool
) -> FloatArray:
    """A factor with the Gram of the bias dictionary's ``supported`` columns.

    ``control`` and ``treated`` are R factors of the kept effect columns on the bias rows'
    control and treated rows. With controls-only external data the bias dictionary is
    ``phi`` on the control rows, so its factor is ``control``'s. Otherwise ``[phi, A phi]``
    is ``[P0, 0]`` on the control rows and ``[P1, P1]`` on the treated rows: its Gram is that
    of ``[[R0, 0], [R1, R1]]``, reordered to ``[1, A, phi_-0, A phi_-0]``. It is filled in
    place, at the supported columns only (X141).
    """
    if controls_only:
        return np.asarray(control[:, supported])
    q = control.shape[1]
    order = np.r_[0, q, np.arange(1, q), q + np.arange(1, q)][supported]
    plain = order < q
    top = control.shape[0]
    factor = np.zeros((top + treated.shape[0], order.size))
    factor[:top, plain] = control[:, order[plain]]
    factor[top:, plain] = treated[:, order[plain]]
    factor[top:, ~plain] = treated[:, order[~plain] - q]
    return factor


#: The block size of LAPACK's triangular-pentagonal QR in :func:`_stacked_r`.
_TPQRT_BLOCK = 32


def _stacked_r(factor: FloatArray, rows: FloatArray) -> FloatArray:
    """The ``R`` of ``[factor; rows]`` for a square upper-triangular ``factor``, by LAPACK's
    ``tpqrt`` (the compact WY form of Elmroth and Gustavson 2000 on a triangular-pentagonal
    matrix). Both inputs may be overwritten: a Fortran-ordered one is used in place, and a
    Fortran-ordered ``factor`` holds the result."""
    q = factor.shape[1]
    top = np.asfortranarray(factor)
    below = np.asfortranarray(rows)
    r, _, _, info = scipy.linalg.lapack.dtpqrt(
        0, min(_TPQRT_BLOCK, q), top, below, overwrite_a=1, overwrite_b=1
    )
    if info != 0:
        raise np.linalg.LinAlgError(f"the QR of a dictionary block failed (LAPACK info {info})")
    for j in range(q - 1):
        r[j + 1 :, j] = 0.0
    return r


def _r_in_place(stacked: FloatArray) -> FloatArray:
    """LAPACK's Householder QR of the Fortran-ordered ``stacked``, overwriting it.

    The upper triangle of the result's first ``min(rows, columns)`` rows is ``R``.
    """
    (geqrf,) = scipy.linalg.get_lapack_funcs(("geqrf",), (stacked,))
    work, info = geqrf(stacked, lwork=-1)[2:]
    lwork = max(int(work[0].real), 1) if info == 0 else max(stacked.shape[1], 1)
    qr, _, _, info = geqrf(stacked, lwork=lwork, overwrite_a=True)
    if info != 0:
        raise np.linalg.LinAlgError(f"the QR of a dictionary block failed (LAPACK info {info})")
    return np.asarray(qr)


def _with_constant(basis: Any, covariates: FloatArray) -> FloatArray:
    columns = np.asarray(basis.transform(covariates), dtype=float)
    if columns.ndim == 1:
        columns = columns[:, None]
    return np.column_stack([np.ones(columns.shape[0]), columns])


def _names(basis: Any, width: int, covariate_names: Sequence[str] | None) -> tuple[str, ...]:
    names: list[str] = []
    tries: list[list[str] | None] = [None]
    if covariate_names is not None:
        tries.insert(0, [str(name) for name in covariate_names])
    for given in tries:
        try:
            names = [str(name) for name in basis.get_feature_names_out(given)]
            break
        except (AttributeError, TypeError, ValueError):
            names = []
    if len(names) != width - 1:
        names = [f"phi{j}" for j in range(1, width)]
    return ("1", *names)
