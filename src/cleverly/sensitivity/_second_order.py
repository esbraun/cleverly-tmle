r"""The second-order bias of the plug-in :math:`\nu^2`.

The plug-in estimate :math:`\hat\nu^2 = E_n[w\,\hat\alpha^2]` is one coordinate of the root
:math:`\hat\eta` of a stacked estimating equation :math:`\sum_c Z_c(\eta) = 0`, summed over
units :math:`c` (rows, or clusters under ``id=``).  The base stack is

=====================  =========================================================  ==========
block                  row :math:`i`                                              when
=====================  =========================================================  ==========
:math:`\theta_k`       :math:`w_i\,(e_{A_i} - g_k(x_i))_{-r} \otimes x_i`,        every fold
                       on the training rows of fold :math:`k`
:math:`p`              :math:`w_i\,(1\{A_i = c\} - p)`                            ATT, ATC
:math:`\nu`            :math:`w_i\,(\alpha_i(\theta_{k(i)}, p)^2 - \nu)`,          always
                       with :math:`k(i)` the fold whose test rows hold :math:`i`
=====================  =========================================================  ==========

A fixed L2 penalty adds the deterministic :math:`-P\theta_k/C` to the :math:`\theta_k`
block.  The weights are mean one, so the :math:`\nu` and :math:`p` rows are the ratio
(Hajek) forms, and the weight mean needs no row of its own: a stack in the raw weights has
the same root and the same bias.

**The bias.**  For independent units with :math:`E Z_c(\eta^*) = 0`, Rilstone,
Srivastava and Ullah (1996, Proposition 3.2) and Newey and Smith (2004, Theorem 4.1) give
:math:`E\hat\eta - \eta^* = \beta + o(1/n)`, with

.. math::

    \beta = Q\Big\{\sum_c \nabla Z_c\, Q Z_c + \tfrac12 \sum_c \nabla^2 Z_c[V]
            + \mathrm{pen}(\eta)\Big\},\qquad
    Q = -\Big(\sum_c \nabla Z_c\Big)^{-1},\quad V = Q S Q^\top,\quad
    S = \sum_c Z_c Z_c^\top.

The sign of the curvature term is :math:`+\frac12`, which the scalar checks
:math:`\hat\theta = 1/\bar y` and :math:`\hat\theta = \log\bar y` fix.  The
:math:`\nu` coordinate of :math:`\beta` is the bias of :math:`\hat\nu^2`.  It holds the
three terms of the plan's hand derivation, :math:`D^\top\beta_\theta`,
:math:`\frac12\mathrm{tr}(GV)` and, in sample, the covariance term :math:`c`, and it holds the
share and Hajek terms too.  A cross-fitted :math:`\nu` row of a test row carries no
:math:`\theta_{k(i)}` score row, so the held-out form has no covariance term.

**The block structure.**  In the order :math:`(\theta_1, \dots, \theta_F, p, \nu)` the
Jacobian :math:`A = \sum_c \nabla Z_c + \nabla\mathrm{pen}` is block lower-triangular:
:math:`A_{\theta_k\theta_k} = -J_k`, the fold's penalized information,
:math:`A_{\nu\theta_k} = \rho_k^\top` with :math:`\rho_k` a sum over the fold's test rows,
:math:`A_{\nu p} = a`, :math:`A_{pp} = A_{\nu\nu} = -W` with :math:`W = \sum_i m_i w_i`,
and every other block zero.  So :math:`Q` is block-arrowhead, with :math:`M_k = J_k^{-1}`:

.. math::

    Q_{\theta_k\theta_k} = M_k,\quad Q_{pp} = Q_{\nu\nu} = 1/W,\quad
    Q_{\nu\theta_k} = \rho_k^\top M_k / W,\quad Q_{\nu p} = a / W^2,

and the bias reads only :math:`V_{kk} = M_k S_{kk} M_k`, :math:`V_{kp} = M_k S_{kp} / W` and
:math:`V_{pp} = S_{pp} / W^2`.  On an unidentified direction :math:`N_k` of :math:`J_k`
(a duplicated column) the engine inverts :math:`J_k + N_k N_k^\top`.  Every vector that
:math:`M_k` multiplies is a sum of training-row terms :math:`(\dots) \otimes x_i`, which are
orthogonal to :math:`N_k`, so the subtraction of :math:`N_k N_k^\top` in the pseudo-inverse
does not change the bias.

The curvature term :math:`\frac12 \sum_c \nabla^2 Z_c[V]` is the trace
:math:`\frac12 \sum_i m_i\,\mathrm{tr}(\nabla^2 u_i V)`.  Each row's part reads the
quadratic forms :math:`x_i^\top V_{kk}^{(ml)} x_i` and :math:`x_i^\top V_{kp}^{(m)}` of its
own predictor, so no eigendecomposition of :math:`V` is formed.  When the rows are the units
and no strata are centred, the first-order direction :math:`Q\tilde Z_i` of a training row
is read through the forms :math:`x_i^\top M_k^{(ml)} x_i` as well.

**The joint factor.**  Per fold, :math:`J_k = C C^\top` (Cholesky),
:math:`C^{-1} S_{kk} C^{-\top} = U \Lambda U^\top` and :math:`W_k = C^{-\top} U`, so
:math:`M_k = W_k W_k^\top` and :math:`V_{kk} = W_k \Lambda W_k^\top`.  One product
:math:`X_B W_k` of a row block gives both families of forms.  Under a diagonal rescaling of
the covariates :math:`C^{-1} S C^{-\top}` is unchanged, so the forms, and the bias, do not
depend on the covariate scale.

The engine streams the rows in blocks of at most ``8 MiB`` of a design-width row, so it holds
one ``(r, r)`` factor per fold and no ``(n, P)`` array.  Symmetric sums are ``a.T @ a``,
which numpy computes with BLAS ``syrk``.  It uses numpy's BLAS only: ``scipy.linalg.blas``
and ``scipy.linalg.solve_triangular`` link a second OpenBLAS, and calls that alternate
between the two libraries ran twice slower at default threads than at one thread.

**The curve.**  The curve of :math:`\hat\nu^2` is :math:`\psi_i = \gamma^\top \tilde u_i`,
where :math:`\gamma = -n A^{-\top} e_\nu` is the :math:`\nu` row of the inverse Jacobian
and :math:`\tilde u_i` carries the penalty's row allocation.  The engine returns the curve
and no bias of its variance: the bound reports the plain influence variance of the curve.

**Derivatives.**  The derivatives of the mechanism and of the representer are closed forms
(:func:`~cleverly.sensitivity._mechanism_stack.representer_g_derivative` holds the
representer's).  ``tests/unit/_plugin_stack_frozen`` keeps the dense engine this one
replaced, which forms every block by Jacobian-vector products of the base rows; the tests
compare the two.

:class:`PluginStack` is the engine.  ``mass`` and ``strata`` let a test evaluate the
expected sums of a fixed design: each row then stands for ``mass`` independent units, and
each stratum's rows are centred before the products that need :math:`E Z_c = 0` per unit.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._typing import BoolArray, FloatArray

__all__ = [
    "PluginStack",
    "SecondOrderBias",
    "StackFold",
    "representer_derivatives",
    "rows_per_block",
]

#: The memory of one row block of a design-width array.
BLOCK_BYTES = 8 * 2**20


def rows_per_block(width: int) -> int:
    """The rows of one block of a ``(rows, width)`` float array: at most :data:`BLOCK_BYTES`.

    Parameters
    ----------
    width : int
        The columns of the widest array the block forms.

    Returns
    -------
    int
        At least 256 rows.
    """
    return max(256, BLOCK_BYTES // (8 * max(int(width), 1)))


@dataclass(frozen=True)
class StackFold:
    """One fold's logistic mechanism, as the engine reads it.

    Parameters
    ----------
    design : ndarray or FoldDesign
        ``(n, d)`` design of every row, intercept first when the model fits one.  Anything
        whose ``design[lo:hi]`` and ``design[rows]`` give those rows' design.
    theta : ndarray
        ``(K - 1, d)`` coefficients against the first arm.
    penalty : ndarray
        ``(r, r)`` penalty matrix ``P / C`` with ``r = (K - 1) d``.
    train : ndarray
        ``(n,)`` mask of the rows the fold's model was fitted on.
    test : ndarray
        ``(n,)`` mask of the rows whose mechanism the fold predicts.
    null : ndarray or None
        ``(r, m)`` orthonormal directions of ``theta`` that the design does not identify,
        such as the difference of two equal columns; ``None`` when there are none.
    """

    design: Any
    theta: FloatArray
    penalty: FloatArray
    train: BoolArray
    test: BoolArray
    null: FloatArray | None = None


@dataclass(frozen=True)
class SecondOrderBias:
    r"""The engine's output.

    Parameters
    ----------
    point : float
        :math:`\hat B`, the second-order bias of :math:`\hat\nu^2`.
    curve : ndarray
        ``(n,)`` curve :math:`\psi_i = \gamma^\top \tilde u_i` of the stack.
    root : ndarray
        ``(P,)`` second-order bias of every coordinate of the base root
        :math:`(\theta_1, \dots, \theta_F, p, \nu)`.
    """

    point: float
    curve: FloatArray
    root: FloatArray


def representer_derivatives(
    group: str, arm: int, versus: int | None, onehot: Any, g: Any, share: Any
) -> tuple[Any, Any, Any]:
    r"""The representer and its first and second derivatives in the mechanism's columns.

    Parameters
    ----------
    group : str
        ``"mean"``, ``"att"`` or ``"atc"``.
    arm : int
        Column of the parameter's arm.
    versus : int or None
        Column of the arm it is contrasted with, or ``None`` for a mean.
    onehot : ndarray
        ``(n, K)`` indicators of each row's arm.
    g : ndarray
        ``(n, K)`` mechanism, real or complex.
    share : float or complex or None
        The share of the conditioning arm, for ``"att"`` and ``"atc"``.

    Returns
    -------
    tuple of ndarray
        ``(n,)`` values of :math:`\alpha`, ``(n, K)`` values of
        :math:`b_c = \partial\alpha/\partial g_c` and ``(n, K, K)`` values of
        :math:`e_{cd} = \partial^2\alpha/\partial g_c\partial g_d`.  For the ATE contrast
        :math:`1\{A=a\}/g_a - 1\{A=b\}/g_b`, :math:`e_{aa} = 2\cdot 1\{A=a\}/g_a^3` and
        :math:`e_{bb} = -2\cdot 1\{A=b\}/g_b^3`.
    """
    n, k = g.shape
    alpha = np.zeros(n, dtype=g.dtype)
    first = np.zeros((n, k), dtype=g.dtype)
    second = np.zeros((n, k, k), dtype=g.dtype)
    if group == "mean":
        terms = [(arm, 1.0)] if versus is None else [(arm, 1.0), (versus, -1.0)]
        for j, sign in terms:
            on = onehot[:, j]
            alpha = alpha + sign * on / g[:, j]
            first[:, j] += -sign * on / g[:, j] ** 2
            second[:, j, j] += 2.0 * sign * on / g[:, j] ** 3
        return alpha, first, second
    assert versus is not None and share is not None
    i, r = arm, versus
    on_a, on_r = onehot[:, i], onehot[:, r]
    if group == "att":
        alpha = (on_a - on_r * g[:, i] / g[:, r]) / share
        first[:, i] = -on_r / (g[:, r] * share)
        first[:, r] = on_r * g[:, i] / (g[:, r] ** 2 * share)
        cross = on_r / (g[:, r] ** 2 * share)
        second[:, i, r] = cross
        second[:, r, i] = cross
        second[:, r, r] = -2.0 * on_r * g[:, i] / (g[:, r] ** 3 * share)
        return alpha, first, second
    alpha = (on_a * g[:, r] / g[:, i] - on_r) / share
    first[:, r] = on_a / (g[:, i] * share)
    first[:, i] = -on_a * g[:, r] / (g[:, i] ** 2 * share)
    cross = -on_a / (g[:, i] ** 2 * share)
    second[:, i, r] = cross
    second[:, r, i] = cross
    second[:, i, i] = 2.0 * on_a * g[:, r] / (g[:, i] ** 3 * share)
    return alpha, first, second


def _softmax(design: Any, theta: Any) -> Any:
    """``(n, K)`` probabilities with the reference column first."""
    eta = np.concatenate([np.zeros((design.shape[0], 1)), design @ theta.T], axis=1)
    eta = eta - eta.real.max(axis=1, keepdims=True)
    expd = np.exp(eta)
    return expd / expd.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------ hooks the mutations patch


def _training_mask(fold: StackFold) -> BoolArray:
    """The rows whose score enters the fold's block: its training rows."""
    return fold.train


def _stacks_share(conditional: bool) -> bool:
    """Whether the conditioning share is a stacked parameter."""
    return conditional


def _variance_of(fold: int, folds: int) -> int:
    """The fold whose sandwich block ``V_kk`` the forms of fold ``fold`` read: its own."""
    return fold


@dataclass(frozen=True)
class _FoldInverse:
    """Fold ``k``'s blocks of ``Q``: ``Q_kk = M_k = root' root`` and ``Q_pp = share``."""

    root: FloatArray  # C^{-1}, with J_k + Pi_k = C C'
    share: float  # 1 / W


@dataclass(frozen=True)
class _FoldMeat:
    """Fold ``k``'s blocks of the meat: ``S_kk`` and ``S_kp``."""

    gram: FloatArray
    cross: FloatArray


@dataclass(frozen=True)
class _FoldVariance:
    """Fold ``k``'s blocks of the sandwich: ``V_kk = factor diag(scale) factor'`` and ``V_kp``.

    ``factor factor'`` is ``M_k``, so the one factor gives the forms of both.
    """

    factor: FloatArray
    scale: FloatArray
    cross: FloatArray


def _sandwich(q: _FoldInverse, meat: _FoldMeat, layout: Any) -> _FoldVariance:
    """``Q S Q'`` on fold ``k``'s blocks, through the joint factor of ``M_k`` and ``V_kk``."""
    root = q.root
    reduced = (root @ meat.gram) @ root.T
    scale, vectors = np.linalg.eigh((reduced + reduced.T) / 2.0)
    factor = root.T @ vectors
    return _FoldVariance(factor, scale, factor @ (factor.T @ meat.cross) * q.share)


@dataclass(frozen=True)
class _BlockInverse:
    """``Q`` of the stack as a block-arrowhead operator: ``q @ v`` for a ``(P,)`` vector."""

    factors: tuple[FloatArray, ...]  # W_k, with M_k = W_k W_k'
    nu_theta: tuple[FloatArray, ...]  # Q_{nu theta_k}' = M_k rho_k / W
    nu_share: float  # Q_{nu p}
    weight_mass: float  # W
    layout: Any

    @property
    def shape(self) -> tuple[int, int]:
        return (self.layout.size, self.layout.size)

    def __matmul__(self, vector: Any) -> FloatArray:
        layout = self.layout
        vector = np.asarray(vector, dtype=float)
        out = np.zeros(layout.size)
        nu = vector[layout.nu] / self.weight_mass
        for k, factor in enumerate(self.factors):
            block = vector[layout.theta(k)]
            out[layout.theta(k)] = factor @ (factor.T @ block)
            nu += float(self.nu_theta[k] @ block)
        if layout.share is not None:
            out[layout.share] = vector[layout.share] / self.weight_mass
            nu += self.nu_share * vector[layout.share]
        out[layout.nu] = nu
        return out


def _assemble(
    q: _BlockInverse, first: FloatArray, curvature: FloatArray, penalty: FloatArray, layout: Any
) -> FloatArray:
    """``Q {first + curvature / 2 + penalty}``, the Rilstone-Srivastava-Ullah bias."""
    return np.asarray(q @ (first + 0.5 * curvature + penalty), dtype=float)


def _second_g(g: Any, omega: Any) -> Any:
    """``E d^2 g`` along a direction whose linear-predictor variance is ``omega`` (per row)."""
    og = np.einsum("bcm,bm->bc", omega, g)
    gog = np.einsum("bc,bc->b", g, og)
    diag = np.einsum("bcc->bc", omega)
    dg = np.einsum("bc,bc->b", diag, g)
    return g * (diag - 2.0 * og + 2.0 * gog[:, None] - dg[:, None])


def _jacobian(g: Any) -> Any:
    """``(n, K, K)`` ``d g_c / d eta_m``, the reference column zero."""
    out = g[:, :, None] * (np.eye(g.shape[1])[None] - g[:, None, :])
    out[:, :, 0] = 0.0
    return out


def _first_alpha(b: Any, g: Any, t: Any, alpha_p: Any, d_p: Any) -> Any:
    """``d alpha`` along the first-order direction: ``b . dg[t] + alpha_p d_p``."""
    dg = g * (t - (g * t).sum(axis=1, keepdims=True))
    return (b * dg).sum(axis=1) + alpha_p * d_p


def _square_alpha(beta_g: Any, omega: Any, omega_p: Any, alpha_p: Any, v_pp: float) -> Any:
    """``E (d alpha)^2`` under the sandwich: the mechanism, cross and share parts."""
    return (
        np.einsum("bm,bml,bl->b", beta_g, omega, beta_g)
        + 2.0 * alpha_p * np.einsum("bm,bm->b", beta_g, omega_p)
        + alpha_p**2 * v_pp
    )


def _second_alpha(
    b: Any,
    e: Any,
    g: Any,
    omega: Any,
    omega_p: Any,
    b_p: Any,
    alpha_pp: Any,
    v_pp: float,
) -> Any:
    """``E d^2 alpha`` under the sandwich: ``b . E d^2 g``, the ``e`` term, the share terms."""
    jacobian = _jacobian(g)
    outer = np.einsum("bcm,bml,bdl->bcd", jacobian, omega, jacobian)
    return (
        (b * _second_g(g, omega)).sum(axis=1)
        + np.einsum("bcd,bcd->b", e, outer)
        + 2.0 * np.einsum("bc,bcm,bm->b", b_p, jacobian, omega_p)
        + alpha_pp * v_pp
    )


# ------------------------------------------------------------------------ block arithmetic


def _kron_rows(coefficients: Any, x: Any) -> Any:
    """``(B, (K - 1) d)`` rows ``c_i (x) x_i``."""
    return (coefficients[:, :, None] * x[:, None, :]).reshape(x.shape[0], -1)


def _contract(coefficients: Any, x: Any) -> Any:
    """``sum_i c_i (x) x_i`` as an ``((K - 1) d,)`` vector."""
    return (coefficients.T @ x).reshape(-1)


def _pairs(k_1: int) -> list[tuple[int, int]]:
    return [(m, l) for m in range(k_1) for l in range(m, k_1)]


def _side_by_side(factor: Any, k_1: int, d: int) -> Any:
    """``(d, (K - 1) r)``: the row blocks of ``factor`` side by side, so ``X_B @`` it is ``Y``."""
    return np.concatenate([factor[m * d : (m + 1) * d, :] for m in range(k_1)], axis=1)


def _forms(y: Any, scale: Any, k_1: int, *, inverse: bool = True) -> tuple[Any, Any]:
    """The ``(B, K, K)`` forms ``x' M^(ml) x`` and ``x' V^(ml) x`` from ``y = X_B W_k``.

    ``y`` is ``(B, K - 1, r)``.  ``M`` weighs the columns of ``y`` by one, ``V`` by ``scale``.
    """
    rows = y.shape[0]
    on_m = np.zeros((rows, k_1 + 1, k_1 + 1)) if inverse else None
    on_v = np.zeros((rows, k_1 + 1, k_1 + 1))
    weights = np.column_stack([np.ones(scale.size), scale]) if inverse else scale[:, None]
    for m, l in _pairs(k_1):
        value = (y[:, m] * y[:, l]) @ weights
        if on_m is not None:
            on_m[:, m + 1, l + 1] = on_m[:, l + 1, m + 1] = value[:, 0]
        on_v[:, m + 1, l + 1] = on_v[:, l + 1, m + 1] = value[:, -1]
    return on_m, on_v


class GramSum:
    """``sum_i v_i (diag(g) - g g')_{-0} (x) x_i x_i'`` over row blocks.

    The diagonal blocks are ``a.T @ a``, which numpy computes with BLAS ``syrk``.

    Parameters
    ----------
    k_1 : int
        ``K - 1``.
    d : int
        The design's columns.
    """

    def __init__(self, k_1: int, d: int) -> None:
        self.k_1, self.d = k_1, d
        self.total = np.zeros((k_1 * d, k_1 * d))

    def add(self, x: Any, g: Any, weight: Any) -> None:
        """Add the rows ``x`` with non-reference probabilities ``g`` and weights ``weight``.

        Parameters
        ----------
        x : ndarray
            ``(B, d)`` design rows.
        g : ndarray
            ``(B, K - 1)`` probabilities of the non-reference arms.
        weight : ndarray
            ``(B,)`` weights.
        """
        if x.shape[0] == 0:
            return
        d = self.d
        for m in range(self.k_1):
            rows = slice(m * d, (m + 1) * d)
            scaled = np.ascontiguousarray(
                x * np.sqrt(np.clip(weight * g[:, m] * (1.0 - g[:, m]), 0.0, None))[:, None]
            )
            self.total[rows, rows] += scaled.T @ scaled
            for l in range(m + 1, self.k_1):
                block = (x * (-weight * g[:, m] * g[:, l])[:, None]).T @ x
                self.total[rows, l * d : (l + 1) * d] += block
                self.total[l * d : (l + 1) * d, rows] += block.T

    def full(self) -> FloatArray:
        """The ``(r, r)`` sum."""
        return self.total


def _symmetric_sum(rows: Any) -> FloatArray:
    """``rows' rows``, by syrk."""
    rows = np.ascontiguousarray(rows)
    return np.asarray(rows.T @ rows, dtype=float)


def _inverse_root(matrix: FloatArray) -> FloatArray:
    """``C^{-1}`` with ``C C' = matrix``: the Cholesky factor, or an eigen root if it fails."""
    symmetric = (matrix + matrix.T) / 2.0
    try:
        return np.asarray(
            np.linalg.solve(np.linalg.cholesky(symmetric), np.eye(matrix.shape[0])), dtype=float
        )
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(symmetric)
        if values.size and values[0] <= 0.0:
            raise
        return np.asarray((vectors / np.sqrt(values)).T, dtype=float)


@dataclass(frozen=True)
class _Layout:
    """Where each block of the base stack sits."""

    folds: int
    width: int  # r = (K - 1) d
    share: int | None
    nu: int
    size: int

    def theta(self, k: int) -> slice:
        return slice(k * self.width, (k + 1) * self.width)

    @property
    def thetas(self) -> slice:
        return slice(0, self.folds * self.width)


class _FoldSums:
    """Fold ``k``'s pass-1 sums: ``S_kk``, ``S_kp``, ``rho_k`` and, unless shared, ``J_k``."""

    def __init__(self, r: int, k_1: int, d: int, own: bool) -> None:
        self.gram = np.zeros((r, r))
        self.cross = np.zeros(r)
        self.rho = np.zeros(r)
        self.information = GramSum(k_1, d) if own else None


class PluginStack:
    r"""The stacked estimating equation of the plug-in :math:`\nu^2`, and its bias.

    The engine reads each fold in row blocks.  :meth:`bias` makes three passes per fold: the
    sums of pass 1 (the meat and :math:`\rho_k`, and :math:`J_k` unless ``information``
    gives it), the forms of the fold's test rows, and pass 2 over its training rows.

    Parameters
    ----------
    folds : sequence of StackFold
        The fitted mechanism, one entry per fold; empty for a declared known mechanism.
    treatment_index : ndarray
        ``(n,)`` column of each row's arm.
    n_arms : int
        ``K``.
    weights : ndarray
        ``(n,)`` mean-one weights.
    group : str
        ``"mean"``, ``"att"`` or ``"atc"``.
    arm : int
        Column of the parameter's arm.
    versus : int or None
        Column of the arm it is contrasted with.
    conditioning : int or None
        Column of the conditioning arm of an ATT or ATC.
    known : ndarray or None
        ``(n, K)`` declared mechanism when ``folds`` is empty.
    mass : ndarray or None
        ``(n,)`` count of units each row stands for; ``None`` for a sample.
    cluster : ndarray or None
        ``(n,)`` cluster codes; ``None`` for independent rows.
    strata : ndarray or None
        ``(n,)`` design-point labels of a fixed design, within which units are centred.
        Strata need unclustered rows.
    block : int or None
        Rows per block; ``None`` for :func:`rows_per_block` of ``(K - 1) d``.
    probabilities : sequence of ndarray or None
        ``(n, K)`` mechanism of each fold at every row, when the caller has it.
    information : sequence or None
        Per fold, ``None`` or ``(J_k, root)``: the fold's penalized information and, when
        not ``None``, ``C^{-1}`` of its Cholesky factor.  The engine forms ``J_k`` itself for a
        fold with ``None``.
    """

    def __init__(
        self,
        folds: Any,
        treatment_index: Any,
        n_arms: int,
        weights: Any,
        group: str,
        arm: int,
        versus: int | None,
        conditioning: int | None,
        *,
        known: Any = None,
        mass: Any = None,
        cluster: Any = None,
        strata: Any = None,
        block: int | None = None,
        probabilities: Any = None,
        information: Any = None,
    ) -> None:
        if cluster is not None and mass is not None:
            raise ValueError("a clustered stack has unit masses")
        if cluster is not None and strata is not None:
            raise ValueError("strata are row-level and need unclustered rows")
        self.folds = tuple(folds)
        self.index = np.asarray(treatment_index, dtype=int)
        self.k = int(n_arms)
        self.weights = np.asarray(weights, dtype=float)
        self.n = self.index.shape[0]
        self.group = group
        self.arm = int(arm)
        self.versus = None if versus is None else int(versus)
        self.conditioning = None if conditioning is None else int(conditioning)
        self.known = None if known is None else np.asarray(known, dtype=float)
        self.mass = np.ones(self.n) if mass is None else np.asarray(mass, dtype=float)
        self.unit_mass = mass is None
        self.strata = (
            None if strata is None else np.unique(np.asarray(strata), return_inverse=True)[1]
        )
        self.onehot = np.eye(self.k)[self.index]
        self.d = self.folds[0].design.shape[1] if self.folds else 0
        self.r = (self.k - 1) * self.d
        share = _stacks_share(self.conditioning is not None)
        base = len(self.folds) * self.r
        self.layout = _Layout(
            folds=len(self.folds),
            width=self.r,
            share=base if share else None,
            nu=base + (1 if share else 0),
            size=base + (2 if share else 1),
        )
        self.weight_mass = float(self.mass @ self.weights)
        self.share = (
            None
            if self.conditioning is None
            else float(self.mass @ (self.weights * self.onehot[:, self.conditioning]))
            / self.weight_mass
        )
        self.block = rows_per_block(self.r) if block is None else int(block)
        self.clustered = cluster is not None
        if cluster is not None:
            codes = np.unique(np.asarray(cluster), return_inverse=True)[1].reshape(-1)
            self.order = np.argsort(codes, kind="stable")
            sorted_codes = codes[self.order]
            change = sorted_codes[1:] != sorted_codes[:-1]
            self.unit_starts = np.flatnonzero(np.r_[True, change])
            self.unit_of_row = np.empty(self.n, dtype=int)
            self.unit_of_row[self.order] = np.cumsum(np.r_[0, change.astype(int)])
        # The rows are the units and nothing is centred: the first-order direction of a
        # training row is read through the forms of M_k (module docstring).
        self.row_local = not self.clustered and self.strata is None
        self.probabilities = None if probabilities is None else list(probabilities)
        self.shared = [None] * len(self.folds) if information is None else list(information)
        self.train: list[Any] = [None] * len(self.folds)
        self.test = [np.asarray(f.test, dtype=bool) for f in self.folds]
        self.own = self.known.copy() if self.known is not None else np.zeros((self.n, self.k))
        stacked = self.layout.share is not None
        self.u_p = (
            self.weights * (self.onehot[:, self.conditioning] - self.share)
            if stacked and self.conditioning is not None and self.share is not None
            else np.zeros(self.n)
        )
        self.up_units = self._row_units(self.u_p)
        self.sums: list[_FoldSums | None] = [
            _FoldSums(self.r, self.k - 1, self.d, s is None) for s in self.shared
        ]
        self.strata_means: list[Any] = [None] * len(self.folds)
        self.variance: list[_FoldVariance | None] = [None] * len(self.folds)
        self.rho: list[Any] = [None] * len(self.folds)
        self.nu_theta: list[Any] = [None] * len(self.folds)
        self._finished = False
        self._tested = False
        self._bias: SecondOrderBias | None = None
        self.term_directions: list[Any] | None = None
        self.term_rows: Any = None

    # ------------------------------------------------------------------------- helpers

    def _blocks(self) -> Iterator[tuple[Any, Any]]:
        """Row blocks ``(rows, starts)`` of every row; on cluster boundaries when clustered."""
        if not self.clustered:
            for lo in range(0, self.n, self.block):
                yield np.arange(lo, min(lo + self.block, self.n)), None
            return
        starts = self.unit_starts
        ends = np.r_[starts[1:], self.n]
        u = 0
        while u < len(starts):
            v = u
            while v + 1 < len(starts) and ends[v + 1] - starts[u] <= self.block:
                v += 1
            yield self.order[starts[u] : ends[v]], starts[u : v + 1] - starts[u]
            u = v + 1

    def _training_blocks(self, k: int) -> Iterator[tuple[int, int]]:
        """``(lo, hi)`` of the row blocks pass 2 reads for fold ``k``."""
        for lo in range(0, self.n, self.block):
            yield lo, min(lo + self.block, self.n)

    def _tau(self, k: int) -> Any:
        if self.train[k] is None:
            self.train[k] = np.asarray(_training_mask(self.folds[k]), dtype=float)
        return self.train[k]

    def _g(self, k: int, rows: Any, x: Any) -> Any:
        if self.probabilities is not None:
            return self.probabilities[k][rows]
        return _softmax(x, np.asarray(self.folds[k].theta, dtype=float))

    def _row_units(self, values: Any) -> Any:
        """Unit sums under clusters, stratum-centred rows under strata, the rows otherwise."""
        if self.clustered:
            return np.add.reduceat(values[self.order], self.unit_starts)
        if self.strata is not None:
            labels = self.strata.max() + 1
            total = np.bincount(self.strata, weights=self.mass, minlength=labels)
            mean = np.bincount(self.strata, weights=self.mass * values, minlength=labels) / total
            return values - mean[self.strata]
        return values

    def _unit_sum(self, values: Any, starts: Any) -> Any:
        return values if starts is None else np.add.reduceat(values, starts, axis=0)

    def _to_rows(self, values: Any, starts: Any, size: int) -> Any:
        if starts is None:
            return values
        return np.repeat(values, np.diff(np.r_[starts, size]), axis=0)

    def _ids(self, rows: Any, starts: Any) -> Any:
        return rows if starts is None else self.unit_of_row[rows[starts]]

    def _unit_dot(self, a: Any, b: Any) -> float:
        return float(a @ b) if self.clustered else float((self.mass * a) @ b)

    def _unit_to_rows(self, values: Any) -> Any:
        return values[self.unit_of_row] if self.clustered else values

    def _meat_units(self, rows: Any, starts: Any, z: Any) -> tuple[Any, Any, Any]:
        """The units of a block: score sums, unit masses and the share units."""
        units = self._unit_sum(z, starts)
        mass = self.mass[rows] if starts is None else np.ones(len(starts))
        return units, mass, self.up_units[self._ids(rows, starts)]

    def _strata_means(self, k: int) -> Any:
        """Each stratum's mean score of fold ``k``, or ``None`` without strata."""
        if self.strata is None:
            return None
        labels = self.strata.max() + 1
        sums = np.zeros((labels, self.r))
        tau = self._tau(k)
        for rows, _ in self._blocks():
            x = self.folds[k].design[rows]
            residual = (self.onehot[rows] - self._g(k, rows, x))[:, 1:]
            z = _kron_rows((self.weights[rows] * tau[rows])[:, None] * residual, x)
            np.add.at(sums, self.strata[rows], self.mass[rows][:, None] * z)
        total = np.bincount(self.strata, weights=self.mass, minlength=labels)
        return sums / total[:, None]

    # -------------------------------------------------------------------------- pass 1

    def _accumulate(self, k: int, rows: Any, starts: Any, x: Any, g: Any) -> None:
        """Fold ``k``'s pass-1 sums over one block of rows."""
        sums = self.sums[k]
        assert sums is not None
        tau = self._tau(k)[rows]
        weight = self.mass[rows] * self.weights[rows]
        if sums.information is not None:
            on = tau != 0.0
            sums.information.add(x[on], g[on, 1:], (weight * tau)[on])
        test = self.test[k][rows]
        if test.any() and self.known is None:
            chosen = rows[test]
            g_test = g[test]
            self.own[chosen] = g_test
            alpha, b, _ = representer_derivatives(
                self.group, self.arm, self.versus, self.onehot[chosen], g_test, self.share
            )
            slope = g_test * (b - (b * g_test).sum(axis=1, keepdims=True))
            sums.rho += _contract((weight[test] * 2.0 * alpha)[:, None] * slope[:, 1:], x[test])
        c = (self.weights[rows] * tau)[:, None] * (self.onehot[rows] - g)[:, 1:]
        if self.row_local:
            on = tau != 0.0
            if not on.any():
                return
            z = _kron_rows(c[on], x[on])
            mass = self.mass[rows][on]
            sums.gram += _symmetric_sum(z if self.unit_mass else z * np.sqrt(mass)[:, None])
            sums.cross += (z * mass[:, None]).T @ self.up_units[rows][on]
            return
        units, mass, share_units = self._meat_units(rows, starts, _kron_rows(c, x))
        means = self.strata_means[k]
        if means is not None and self.strata is not None:
            units = units - means[self.strata[rows]]
        sums.gram += _symmetric_sum(units * np.sqrt(mass)[:, None])
        sums.cross += (units * mass[:, None]).T @ share_units

    def _pass1(self, k: int) -> None:
        """Fold ``k``'s pass 1 over every row, then its dense step."""
        self.strata_means[k] = self._strata_means(k)
        fold = self.folds[k]
        if self.clustered:
            for rows, starts in self._blocks():
                x = np.asarray(fold.design[rows], dtype=float)
                self._accumulate(k, rows, starts, x, self._g(k, rows, x))
        else:
            for lo in range(0, self.n, self.block):
                hi = min(lo + self.block, self.n)
                x = np.asarray(fold.design[lo:hi], dtype=float)
                rows = np.arange(lo, hi)
                self._accumulate(k, rows, None, x, self._g(k, rows, x))
        information, root = self._fold_information(k)
        self._dense(k, information, root)

    def _fold_information(self, k: int) -> tuple[FloatArray, Any]:
        """``J_k`` and, when shared, ``C^{-1}`` of its Cholesky factor (else ``None``)."""
        shared = self.shared[k]
        self.shared[k] = None  # J_k lives until the fold's dense step
        if shared is not None:
            return np.asarray(shared[0], dtype=float), shared[1]
        sums = self.sums[k]
        assert sums is not None and sums.information is not None
        penalty = np.asarray(self.folds[k].penalty, dtype=float)
        return sums.information.full() + penalty, None

    def _dense(self, k: int, information: FloatArray, root: Any) -> None:
        """Fold ``k``'s factor of ``M_k`` and ``V_kk``, ``V_kp`` and ``Q_{nu theta_k}``."""
        sums = self.sums[k]
        assert sums is not None
        null = self.folds[k].null
        if null is not None and np.size(null) > 0:
            root = _inverse_root(information + null @ null.T)
        elif root is None:
            root = _inverse_root(information)
        variance = _sandwich(
            _FoldInverse(np.asarray(root, dtype=float), 1.0 / self.weight_mass),
            _FoldMeat(sums.gram, sums.cross),
            self.layout,
        )
        self.variance[k] = variance
        self.rho[k] = sums.rho
        factor = variance.factor
        self.nu_theta[k] = factor @ (factor.T @ sums.rho) / self.weight_mass
        self.sums[k] = None

    def _nu_share(self, a: float) -> float:
        """``Q_{nu p} = a / W^2``."""
        return a / self.weight_mass**2

    def finish(self) -> None:
        """Every fold's pass 1, then the representer at the own-fold mechanism and ``nu``."""
        if self._finished:
            return
        for k in range(len(self.folds)):
            if self.variance[k] is None:
                self._pass1(k)
        alpha, b, e = representer_derivatives(
            self.group, self.arm, self.versus, self.onehot, self.own, self.share
        )
        self.alpha, self.b, self.e = alpha, b, e
        self.nu = float(self.mass @ (self.weights * alpha**2)) / self.weight_mass
        if self.layout.share is not None:
            assert self.share is not None
            p = self.share
            self.alpha_p, self.alpha_pp, self.b_p = -alpha / p, 2.0 * alpha / p**2, -b / p
        else:
            self.alpha_p = np.zeros(self.n)
            self.alpha_pp = np.zeros(self.n)
            self.b_p = np.zeros_like(b)
        self.u_nu = self.weights * (alpha**2 - self.nu)
        self.unu_units = self._row_units(self.u_nu)
        slope = (b * self.own).sum(axis=1)
        self.beta_g = self.own * (b - slope[:, None])
        self.beta_g[:, 0] = 0.0
        self.v_pp = self._unit_dot(self.up_units, self.up_units) / self.weight_mass**2
        self.a = float(self.mass @ (self.weights * 2.0 * alpha * self.alpha_p))
        self.nu_p = self._nu_share(self.a)
        self._finished = True

    @property
    def root(self) -> FloatArray:
        """``(P,)`` base root: every fold's coefficients, the share and ``nu``."""
        self.finish()
        parts = [np.asarray(f.theta, dtype=float).reshape(-1) for f in self.folds]
        if self.layout.share is not None:
            parts.append(np.array([self.share]))
        parts.append(np.array([self.nu]))
        return np.concatenate(parts)

    def theta_variance(self) -> list[FloatArray]:
        """Each fold's ``(r, r)`` sandwich block ``V_kk``, in sum units."""
        self.finish()
        out = []
        for k in range(len(self.folds)):
            variance = self.variance[k]
            assert variance is not None
            out.append((variance.factor * variance.scale) @ variance.factor.T)
        return out

    # ------------------------------------------------------------------- test-row forms

    def test_forms(self) -> tuple[FloatArray, FloatArray]:
        """``(n, K, K)`` forms ``x_i' V_kk x_i`` and ``(n, K)`` forms ``x_i' V_kp`` of each row.

        Each row reads its own fold's blocks, the fold whose test rows hold it.

        Returns
        -------
        tuple of ndarray
            The forms, with the reference column and row zero.
        """
        if not self._tested:
            self.finish()
            k_1, d, r = self.k - 1, self.d, self.r
            self.omega = np.zeros((self.n, self.k, self.k))
            self.omega_p = np.zeros((self.n, self.k))
            for k, fold in enumerate(self.folds):
                variance = self.variance[_variance_of(k, len(self.folds))]
                cross = self.variance[k]
                assert variance is not None and cross is not None
                side = np.concatenate(
                    [_side_by_side(variance.factor, k_1, d), cross.cross.reshape(k_1, d).T], axis=1
                )
                test = np.flatnonzero(self.test[k])
                for lo in range(0, test.size, self.block):
                    rows = test[lo : lo + self.block]
                    product = np.asarray(fold.design[rows], dtype=float) @ side
                    y = product[:, : k_1 * r].reshape(len(rows), k_1, r)
                    self.omega[rows] = _forms(y, variance.scale, k_1, inverse=False)[1]
                    self.omega_p[rows, 1:] = product[:, k_1 * r :]
            self._tested = True
        return self.omega, self.omega_p

    def fold_probabilities(self, k: int, rows: Any) -> FloatArray:
        """``(len(rows), K)`` mechanism of fold ``k`` at ``rows``.

        Parameters
        ----------
        k : int
            The fold.
        rows : ndarray
            Row indices.

        Returns
        -------
        ndarray
            The probabilities, reference column first.
        """
        rows = np.asarray(rows)
        if self.probabilities is not None:
            return np.asarray(self.probabilities[k][rows], dtype=float)
        x = np.asarray(self.folds[k].design[rows], dtype=float)
        return np.asarray(_softmax(x, np.asarray(self.folds[k].theta, dtype=float)), dtype=float)

    # ------------------------------------------------------------------- pass 2, the bias

    def bias(self) -> SecondOrderBias:
        """The second-order bias of the point estimate.

        Returns
        -------
        SecondOrderBias
            The bias, the stack's curve and the bias of every root coordinate.
        """
        if self._bias is None:
            self._bias = self._compute_bias()
        return self._bias

    def _compute_bias(self) -> SecondOrderBias:
        omega_own, omega_p_own = self.test_forms()
        layout = self.layout
        total, k_1, d, n = self.weight_mass, self.k - 1, self.d, self.n
        first_theta = [np.zeros(self.r) for _ in self.folds]
        curvature_theta = [np.zeros(self.r) for _ in self.folds]
        d_nu = self.unu_units / total + self.nu_p * self.up_units
        t_own = np.zeros((n, self.k))
        curve = self.u_nu + (self.a / total) * self.u_p
        extra = self.term_directions
        term = None if extra is None else np.zeros(n)
        for k, fold in enumerate(self.folds):
            tau = self._tau(k)
            nu_theta = self.nu_theta[k]
            own = self.variance[k]
            variance = self.variance[_variance_of(k, len(self.folds))]
            assert own is not None and variance is not None
            vectors = [total * nu_theta, nu_theta] + ([] if extra is None else [extra[k]])
            side = np.concatenate([v.reshape(k_1, d).T for v in vectors], axis=1)
            test = self.test[k]
            if self.row_local:
                other = variance is not own
                wide = np.concatenate([_side_by_side(own.factor, k_1, d), side], axis=1)
                other_side = _side_by_side(variance.factor, k_1, d) if other else None
                nonzero = tau != 0.0
                for lo, hi in self._training_blocks(k):
                    on = nonzero[lo:hi]
                    if not on.any():
                        continue
                    rows = np.arange(lo, hi)[on]
                    x = np.asarray(fold.design[lo:hi], dtype=float)[on]
                    g = self._g(k, rows, x)
                    c = (self.weights[rows] * tau[rows])[:, None] * (self.onehot[rows] - g)[:, 1:]
                    product = x @ wide
                    y = product[:, : k_1 * self.r].reshape(len(rows), k_1, self.r)
                    on_m, on_v = _forms(y, own.scale, k_1)
                    if other_side is not None:
                        y_other = (x @ other_side).reshape(len(rows), k_1, self.r)
                        on_v = _forms(y_other, variance.scale, k_1, inverse=False)[1]
                    along = product[:, k_1 * self.r :].reshape(len(rows), len(vectors), k_1)
                    curve[rows] += np.einsum("bm,bm->b", c, along[:, 0])
                    d_nu[rows] += np.einsum("bm,bm->b", c, along[:, 1])
                    if term is not None:
                        term[rows] += np.einsum("bm,bm->b", c, along[:, 2])
                    assert on_m is not None
                    t = np.zeros((len(rows), self.k))
                    t[:, 1:] = np.einsum("bml,bl->bm", on_m[:, 1:, 1:], c)
                    self._theta_rows(k, rows, x, g, t, on_v, first_theta, curvature_theta)
                    self._own_rows(rows, t, test, t_own)
            else:
                inverse = own.factor @ own.factor.T
                variance_side = _side_by_side(variance.factor, k_1, d)
                means = self.strata_means[k]
                for rows, starts in self._blocks():
                    x = np.asarray(fold.design[rows], dtype=float)
                    g = self._g(k, rows, x)
                    c = (self.weights[rows] * tau[rows])[:, None] * (self.onehot[rows] - g)[:, 1:]
                    along = (x @ side).reshape(len(rows), len(vectors), k_1)
                    curve[rows] += np.einsum("bm,bm->b", c, along[:, 0])
                    if term is not None:
                        term[rows] += np.einsum("bm,bm->b", c, along[:, 2])
                    units = self._meat_units(rows, starts, _kron_rows(c, x))[0]
                    if means is not None and self.strata is not None:
                        units = units - means[self.strata[rows]]
                    d_nu[self._ids(rows, starts)] += units @ nu_theta
                    direction = self._to_rows(units @ inverse.T, starts, len(rows))
                    t = np.zeros((len(rows), self.k))
                    t[:, 1:] = np.einsum("bmj,bj->bm", direction.reshape(len(rows), k_1, d), x)
                    y = (x @ variance_side).reshape(len(rows), k_1, self.r)
                    on_v = _forms(y, variance.scale, k_1, inverse=False)[1]
                    self._theta_rows(k, rows, x, g, t, on_v, first_theta, curvature_theta)
                    self._own_rows(rows, t, test, t_own)
        penalty = [
            -np.asarray(f.penalty) @ np.asarray(f.theta, dtype=float).reshape(-1)
            for f in self.folds
        ]
        curve = curve + (self.weights / total) * sum(
            float(p @ (total * q)) for p, q in zip(penalty, self.nu_theta, strict=True)
        )
        d_p = self._unit_to_rows(self.up_units / total)
        d_nu_rows = self._unit_to_rows(d_nu)
        g = self.own
        d_alpha = _first_alpha(self.b, g, t_own, self.alpha_p, d_p)
        weight = self.mass * self.weights
        first_p = -float(weight @ d_p)
        first_nu = float(weight @ (2.0 * self.alpha * d_alpha - d_nu_rows))
        square = _square_alpha(self.beta_g, omega_own, omega_p_own, self.alpha_p, self.v_pp)
        second = _second_alpha(
            self.b, self.e, g, omega_own, omega_p_own, self.b_p, self.alpha_pp, self.v_pp
        )
        curvature_nu = float(weight @ (2.0 * square + 2.0 * self.alpha * second))
        first = np.zeros(layout.size)
        curvature = np.zeros(layout.size)
        allocation = np.zeros(layout.size)
        for k in range(len(self.folds)):
            first[layout.theta(k)] = first_theta[k]
            curvature[layout.theta(k)] = curvature_theta[k]
            allocation[layout.theta(k)] = penalty[k]
        if layout.share is not None:
            first[layout.share] = first_p
        first[layout.nu] = first_nu
        curvature[layout.nu] = curvature_nu
        q = _BlockInverse(
            tuple(v.factor for v in self.variance if v is not None),
            tuple(self.nu_theta),
            self.nu_p,
            total,
            layout,
        )
        beta = _assemble(q, first, curvature, allocation, layout)
        if term is not None:
            self.term_rows = term
        return SecondOrderBias(float(beta[layout.nu]), np.asarray(curve), beta)

    def _own_rows(self, rows: Any, t: Any, test: Any, t_own: Any) -> None:
        on = test[rows]
        if on.any():
            t_own[rows[on]] = t[on]

    def _theta_rows(
        self,
        k: int,
        rows: Any,
        x: Any,
        g: Any,
        t: Any,
        omega: Any,
        first: list[Any],
        curvature: list[Any],
    ) -> None:
        """Fold ``k``'s first-order and curvature sums over one block of training rows."""
        tau = self._tau(k)
        dg = g * (t - (g * t).sum(axis=1, keepdims=True))
        weight = self.mass[rows] * self.weights[rows] * tau[rows]
        first[k] -= _contract(weight[:, None] * dg[:, 1:], x)
        curvature[k] -= _contract(weight[:, None] * _second_g(g, omega)[:, 1:], x)
