r"""The mechanism term of the plug-in :math:`\nu^2` curve, for a declared parametric mechanism.

``nu2_estimator="plugin"`` estimates :math:`\nu^2` by :math:`E_n[\hat\alpha^2]`, where
:math:`\hat\alpha` is built from the fitted treatment mechanism :math:`\hat g`.  The estimate
moves at first order with :math:`\hat g`, so its curve needs a term for that fit.  When the
fit's own treatment learner is a scikit-learn ``LogisticRegression`` (binary or multinomial,
with no penalty or a fixed L2 penalty, fitted bare or after ``StandardScaler`` steps), the
mechanism is an M-estimator, and the stacked estimating equation of its score and the second
moment gives the term (Saul and Hudgens 2020, *Journal of Statistical Software* 92(2),
Section 2, Equations (1) and (2); Section 3.5 for a propensity-model nuisance).

For fold :math:`k` with coefficients :math:`\theta_k` in reference form (the lowest arm is the
reference), the estimating function of row :math:`i` is

.. math::

    u_{k,i} = w_i\, x_i \otimes (e_{A_i} - g_k(x_i))_{-r}\, 1\{i \in \mathrm{train}_k\}
              - (w_i / n) P \theta_k / C,

where the second term allocates the fixed L2 penalty under the mean-one weight convention.
The information matrix is :math:`J_k = H_k + P/C`, with
:math:`H_k = \sum_{j \in \mathrm{train}_k} w_j [\mathrm{diag}(g_{-r}) - g_{-r} g_{-r}^\top]
\otimes x_j x_j^\top`.  With :math:`D_k = n^{-1} \sum_{j \in \mathrm{test}_k} w_j
\partial_\theta \alpha_j^2`, the mechanism term is
:math:`\psi^\gamma_i = n \sum_k D_k J_k^{+} u_{k,i}`.  An in-sample fit is one fold whose
training and test rows are all rows.

The derivative of :math:`\alpha` is zero on every cell the truncation bounds moved, so the term
is the curve of the truncated plug-in functional :math:`\gamma \mapsto E[\alpha_b(g_\gamma)^2]`.
That functional equals :math:`\nu_0^2` only when the truncation is asymptotically inactive.

A declared known mechanism (:class:`~cleverly.data.KnownMechanism`) is the degenerate case:
:math:`\hat\alpha = \alpha(g_0)`, so the term is zero.

**The second-order correction.**  :math:`E_n[\hat\alpha^2]` has an :math:`O(1/n)` bias whose
constant is large, because :math:`\alpha^2` grows like :math:`g^{-2}`.  Out of fold it reached
1.44 standard deviations at :math:`n = 1000` (``tests/diagnostics/x26_crossfit_bias``).
:class:`~cleverly.sensitivity._second_order.PluginStack` estimates that bias,
:math:`\hat B`, from the stacked equation of this module (the ridge shift, the conditioning
share and the weight ratio included).  The bound reports :math:`\hat\nu^2 - \hat B`.  The
curve is unchanged, and the variance is the plain influence variance of that curve: no
correction of the variance estimate is made, because in a design pilot its expansion took a
large share of the cross-fitted variance at :math:`n = 1000`.

The correction assumes a smooth mechanism, a small remainder, and a positive result, so the
limits refuse, with no roadmap item, in three cases:

=========================  ================================================================
key                        condition
=========================  ================================================================
``truncation_active``      a bound clips a cell the representer reads, or a fitted logit lies
                           within :data:`TRUNCATION_MARGIN` standard errors of a bound
``correction_unstable``    :math:`\hat B^2 / \hat\nu^2` exceeds :data:`CORRECTION_STABILITY`
                           standard errors of :math:`\hat\nu^2`
``corrected_nonpositive``  the corrected :math:`\nu^2` is not positive
=========================  ================================================================

:func:`plugin_mechanism_term` returns the term and the corrections, or the reason the fit does
not qualify.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._refusal import RefusalReason
from .._typing import BoolArray, FloatArray
from ..estimators._mechanism_fit import MechanismFit
from ..learners.screeners import ScreenMask
from ._second_order import (
    GramSum,
    PluginStack,
    StackFold,
    representer_derivatives,
    rows_per_block,
)

__all__ = [
    "CONDITION_LIMIT",
    "CORRECTION_STABILITY",
    "MISMATCH_TOLERANCE",
    "ROOT_TOLERANCE",
    "TRUNCATION_MARGIN",
    "MechanismRefusal",
    "MechanismTerm",
    "configuration_refusal",
    "correction_refusal",
    "plugin_mechanism_term",
]

#: The largest Newton step from the captured coefficients to the root of the fold's
#: penalized score, in standard errors of the coefficients, that still counts as a root.
ROOT_TOLERANCE = 0.05

#: The largest condition number of a fold's information matrix, on the range of its design.
CONDITION_LIMIT = 1e10

#: The largest absolute difference between the recomputed and the stored mechanism.
MISMATCH_TOLERANCE = 1e-8

#: The distance from a truncation bound, in standard errors of a fitted logit, inside which the
#: limits refuse (``truncation_active``).  Clipping puts a kink in ``alpha(g)^2``, and a smooth
#: expansion misses its ``O(1/n)`` term.  Declared before the pilot (X26 plan, 9.9 B4).
TRUNCATION_MARGIN = 3.0

#: The largest predicted remainder ``B^2 / nu^2`` of the correction, as a fraction of the
#: standard error of ``nu^2`` (``correction_unstable``).  0.25 is the stop rule's tolerance on
#: the corrected bias.  Declared before the pilot (X26 plan, 9.9 B5), and not tuned.
CORRECTION_STABILITY = 0.25

#: Relative eigenvalue cutoff below which a direction counts as outside the design's range.
_RANK_CUTOFF = 1e-12

#: The largest fold condition number at which a full-rank fold inverts its information by a
#: Cholesky factor.  Above it, or at deficient rank, :func:`_pseudo_inverse` decides the fold's
#: condition, rank and inverse, so every decision near :data:`CONDITION_LIMIT` is its own.
ROUTE_LIMIT = 1e8

_STEM = (
    "the plug-in nu^2 has a standard error only through the score of the fit's own treatment "
    "mechanism. E_n[alpha_hat^2] squares the fitted Riesz representer, so it moves at first "
    "order with the fitted mechanism. The limits need that mechanism to be declared known, or "
    "to be a scikit-learn LogisticRegression, binary or multinomial, with no penalty or a "
    "fixed L2 penalty, fitted bare or after StandardScaler. For that model the stacked "
    "estimating equation of the mechanism score and the second moment gives the curve (Saul "
    "and Hudgens 2020). The bias-adjusted bounds, rv, max_bias, benchmark() and contour() "
    "remain available"
)

#: The sentence a learner the rule does not admit adds to the stem.
_UNCITED = (
    ". No source this package cites gives the curve for any other mechanism learner. "
    "docs/roadmap.md F26 tracks this stop"
)

_DOUBLY_ROBUST = (
    "Fit the bound with nu2_estimator='doubly_robust', which has derived limits for any "
    "mechanism learner."
)


@dataclass(frozen=True)
class MechanismRefusal:
    """Why a plug-in bound publishes no limit.

    Parameters
    ----------
    key : str
        The clause key, for example ``"other_learner"``.
    text : str
        The full reason, ``"nu2_estimator='plugin': <stem>. This fit does not qualify:
        <clause>."``.
    alternative : str
        What the reader can do instead.
    reason : RefusalReason
        The refusal code the accessors raise with.
    roadmap : str or None
        The roadmap item that tracks the stop, for a learner the rule does not admit.
    """

    key: str
    text: str
    alternative: str
    reason: RefusalReason = RefusalReason.INFERENCE_GAP
    roadmap: str | None = None


def _refusal(
    key: str,
    clause: str,
    alternative: str = _DOUBLY_ROBUST,
    *,
    learner: bool = False,
    reason: RefusalReason = RefusalReason.INFERENCE_GAP,
) -> MechanismRefusal:
    if learner:
        return MechanismRefusal(
            key=key,
            text=f"nu2_estimator='plugin': {_STEM}{_UNCITED}. This fit does not qualify: {clause}.",
            alternative=alternative,
            reason=reason,
            roadmap="F26",
        )
    return MechanismRefusal(
        key=key,
        text=f"nu2_estimator='plugin': {_STEM}. This fit does not qualify: {clause}.",
        alternative=alternative,
        reason=reason,
    )


def configuration_refusal(configuration: str) -> MechanismRefusal:
    """The plug-in refusal of a bound whose representer the stack does not rebuild.

    The stack rebuilds the marginal representer of the treatment mechanism alone.  A
    representer that also divides by a response, recording, or intermediate mechanism,
    or that is restricted to a baseline stratum, has a further first-order term in its
    plug-in curve, and no source this package cites gives that term.

    Parameters
    ----------
    configuration : str
        What the representer reads beyond the marginal treatment mechanism, as a phrase
        that completes "the representer of this bound ...".

    Returns
    -------
    MechanismRefusal
        The refusal, with key ``"configuration"``.
    """
    return _refusal(
        "configuration",
        f"the representer of this bound {configuration}, and the stack carries the score "
        "of the treatment mechanism alone",
    )


@dataclass(frozen=True)
class MechanismTerm:
    r"""The mechanism term of the plug-in curve, with the second-order correction.

    Parameters
    ----------
    values : ndarray
        The ``(n,)`` term :math:`\psi^\gamma`.
    correction : float or None
        :math:`\hat B`, the second-order bias of :math:`E_n[\hat\alpha^2]`, which the bound
        subtracts. ``None`` when ``refusal`` is set.
    refusal : MechanismRefusal or None
        Why the correction, and so the limits, do not hold on this fit, although the curve
        does.
    """

    values: FloatArray
    correction: float | None = None
    refusal: MechanismRefusal | None = None


def correction_refusal(nu2: float, correction: float, variance: float) -> MechanismRefusal | None:
    r"""The refusal of a corrected bound whose correction does not hold, or ``None``.

    Parameters
    ----------
    nu2 : float
        The uncorrected :math:`E_n[\hat\alpha^2]`.
    correction : float
        :math:`\hat B`.
    variance : float
        The influence variance of :math:`\hat\nu^2`, which the correction leaves unchanged.

    Returns
    -------
    MechanismRefusal or None
        The ``corrected_nonpositive`` or ``correction_unstable`` record.
    """
    corrected = nu2 - correction
    if corrected <= 0.0:
        return _refusal(
            "corrected_nonpositive",
            f"the second-order corrected nu^2 is {corrected:.6g}, and a second moment cannot "
            "be negative or zero. The correction is too large for its expansion",
        )
    remainder = correction**2 / nu2
    if remainder > CORRECTION_STABILITY * float(np.sqrt(variance)):
        return _refusal(
            "correction_unstable",
            f"the second-order correction of nu^2 is {correction:.3g}, and its predicted "
            f"remainder B^2 / nu^2 = {remainder:.3g} exceeds {CORRECTION_STABILITY} of the "
            f"standard error of nu^2, {float(np.sqrt(variance)):.3g}",
        )
    return None


def _resolved_penalty(fit: MechanismFit) -> str:
    """``"none"``, ``"l2"`` or ``"other"``, as scikit-learn's ``fit`` resolves them."""
    if np.isinf(fit.C):
        return "none"
    if fit.penalty is None or fit.penalty == "none":
        return "none"
    if fit.penalty == "l2":
        return "l2"
    if fit.penalty == "deprecated" and (fit.l1_ratio is None or fit.l1_ratio == 0.0):
        return "l2"
    return "other"


def _learner_refusal(fit: MechanismFit) -> MechanismRefusal | None:
    """Checks 1 to 6: the fit-level rule, read off one fold's record."""
    if ScreenMask.__name__ in fit.step_names:
        return _refusal(
            "screened",
            "screen_treatment=True selects the covariates of the treatment model on the "
            "outcome inside each fold, so the mechanism is not one fixed parametric model",
            learner=True,
        )
    if fit.kind == "logistic" and fit.is_cv:
        return _refusal(
            "cv_penalty",
            "the treatment learner is LogisticRegressionCV, which selects C by "
            "cross-validation, so the penalty is data-adaptive",
            "Pass LogisticRegression with a fixed C.",
            learner=True,
        )
    if fit.kind == "other" and fit.learner_name == "SuperLearner":
        return _refusal(
            "super_learner",
            "the treatment learner is a SuperLearner. A library that contains "
            "LogisticRegression does not qualify, because the bound reads the ensemble's "
            "fitted mechanism and not one member's",
            learner=True,
        )
    if fit.kind == "other":
        return _refusal(
            "other_learner",
            f"the treatment learner is {fit.learner_name}, not LogisticRegression",
            learner=True,
        )
    if fit.kind != "logistic":
        return None
    if fit.steps is None:
        offending = next(
            name for name in fit.step_names if name not in ("StandardScaler", "passthrough")
        )
        return _refusal(
            "pipeline",
            f"the treatment learner is a Pipeline with the step {offending} before the "
            "LogisticRegression. Only StandardScaler steps qualify",
            "Transform the covariates before the fit, or pass the bare LogisticRegression.",
            learner=True,
        )
    if not fit.fit_intercept and any(step.mean is not None for step in fit.steps):
        return _refusal(
            "pipeline_intercept",
            "a StandardScaler centers the covariates and the LogisticRegression sets "
            "fit_intercept=False, so the mechanism depends on the estimated column means",
            "Set fit_intercept=True.",
            learner=True,
        )
    if _resolved_penalty(fit) == "other":
        return _refusal(
            "l1_penalty",
            "the LogisticRegression has an L1 or elastic-net penalty, whose score has no "
            "derivative where a coefficient is zero",
            "Use l1_ratio=0 for an L2 penalty, or C=numpy.inf.",
            learner=True,
        )
    if fit.solver == "liblinear":
        return _refusal(
            "liblinear",
            "the LogisticRegression uses solver='liblinear', which penalizes the intercept",
            "Use another solver.",
            learner=True,
        )
    if fit.class_weight is not None:
        return _refusal(
            "class_weight",
            f"the LogisticRegression sets class_weight={fit.class_weight}, which changes its score",
            "Declare observation weights with weights= instead.",
            learner=True,
        )
    return None


class FoldDesign:
    """One fold's design, built per block of rows: ``design[rows]`` is ``_design`` of those rows.

    No ``(n, d)`` design is held.  ``np.asarray(design)``, and any tuple index such as
    ``design[:, [j]]``, builds the whole design; the package never does.

    Parameters
    ----------
    fit : MechanismFit
        The fold's treatment model, whose pipeline steps and intercept build the design.
    covariates : ndarray
        ``(n, p)`` covariates of every row.
    """

    def __init__(self, fit: MechanismFit, covariates: FloatArray) -> None:
        self.fit = fit
        self.covariates = covariates
        self.shape = (covariates.shape[0], covariates.shape[1] + (1 if fit.fit_intercept else 0))
        self.ndim = 2

    def __getitem__(self, rows: Any) -> FloatArray:
        if isinstance(rows, tuple):
            return np.asarray(np.asarray(self)[rows], dtype=float)
        return _design(self.fit, self.covariates[rows])

    def __array__(self, dtype: Any = None, copy: Any = None) -> FloatArray:
        # Every call builds a new array, so ``copy`` needs no action: True is met, and None or
        # False allow a new array.
        out = _design(self.fit, self.covariates)
        return out if dtype is None else out.astype(dtype, copy=False)

    def __len__(self) -> int:
        return int(self.shape[0])


def _index(rows: Any) -> Any:
    """Row indices of an index array or a boolean mask."""
    rows = np.asarray(rows)
    return np.flatnonzero(rows) if rows.dtype == bool else rows


def _row_blocks(design: Any, rows: Any, block: int) -> Iterator[tuple[FloatArray, Any]]:
    """``(design rows, their indices)`` over ``rows`` in blocks.

    Increasing indices (every fold's training and test rows) are read as contiguous slices of the
    design, then selected, which is cheaper than gathering rows of column-major covariates.  Any
    other index (repeats, any order) is gathered as given, so a sum keeps the caller's order.
    """
    rows = np.asarray(rows)
    if rows.size and np.all(np.diff(rows) > 0):
        n = int(rows[-1]) + 1
        mask = np.zeros(n, dtype=bool)
        mask[rows] = True
        for lo in range(0, n, block):
            hi = min(lo + block, n)
            on = mask[lo:hi]
            if on.any():
                x = np.asarray(design[lo:hi], dtype=float)
                yield (x if on.all() else x[on]), lo + np.flatnonzero(on)
        return
    for lo in range(0, rows.size, block):
        chosen = rows[lo : lo + block]
        yield np.asarray(design[chosen], dtype=float), chosen


@dataclass(frozen=True)
class LogisticStack:
    """One fold's logistic mechanism in reference form.

    Parameters
    ----------
    design : FoldDesign or ndarray
        ``(n, d)`` design of every row: the pipeline transform of the covariates, with the
        intercept column first when the model fits one.
    theta : ndarray
        ``(K - 1, d)`` coefficients in reference form.
    penalty : ndarray
        ``(p, p)`` penalty matrix ``P / C`` with ``p = (K - 1) d``; zero with no penalty.
    probabilities : ndarray
        ``(n, K)`` mechanism the coefficients give at every row.
    """

    design: Any
    theta: FloatArray
    penalty: FloatArray
    probabilities: FloatArray

    @property
    def n_classes(self) -> int:
        return int(self.probabilities.shape[1])

    @property
    def dimension(self) -> int:
        return int(self.theta.size)

    def information(self, rows: Any, weights: FloatArray) -> FloatArray:
        """``H + P / C`` over ``rows``, summed in blocks of rows.

        This is the only code that forms a fold's information: :func:`_stacks` checks the
        fold with it, and the engine reuses it.
        """
        rows = _index(rows)
        k_1 = self.n_classes - 1
        total = GramSum(k_1, self.design.shape[1])
        weights = np.asarray(weights, dtype=float)
        for x, chosen in _row_blocks(self.design, rows, rows_per_block(self.dimension)):
            total.add(x, self.probabilities[chosen][:, 1:], weights[chosen])
        return np.asarray(total.full() + self.penalty, dtype=float)


def _reference_form(fit: MechanismFit, n_arms: int) -> FloatArray:
    """``(K - 1, d)`` coefficients against the lowest arm, intercept first when fitted."""
    assert fit.coef is not None and fit.intercept is not None
    coef = np.asarray(fit.coef, dtype=float)
    intercept = np.asarray(fit.intercept, dtype=float).reshape(-1)
    if fit.fit_intercept:
        full = np.column_stack([intercept, coef]) if coef.ndim == 2 else coef
    else:
        full = coef
    if n_arms == 2:
        return np.asarray(full[:1], dtype=float)
    return np.asarray(full[1:] - full[0], dtype=float)


def _penalty_matrix(fit: MechanismFit, n_arms: int, d: int) -> FloatArray:
    """``P / C`` in reference form, from scikit-learn's own penalty."""
    p = (n_arms - 1) * d
    if _resolved_penalty(fit) == "none":
        return np.zeros((p, p))
    slopes = np.eye(d)
    if fit.fit_intercept:
        slopes[0, 0] = 0.0
    if n_arms == 2:
        arm = np.ones((1, 1))
    else:
        arm = np.eye(n_arms - 1) - np.ones((n_arms - 1, n_arms - 1)) / n_arms
    return np.asarray(np.kron(arm, slopes) / fit.C, dtype=float)


def _softmax_reference(design: FloatArray, theta: FloatArray) -> FloatArray:
    """``(n, K)`` probabilities with the reference column first."""
    eta = np.column_stack([np.zeros(design.shape[0]), design @ theta.T])
    eta = eta - eta.max(axis=1, keepdims=True)
    expd = np.exp(eta)
    return np.asarray(expd / expd.sum(axis=1, keepdims=True), dtype=float)


def _design(fit: MechanismFit, covariates: FloatArray) -> FloatArray:
    x = np.asarray(covariates, dtype=float)
    for step in fit.steps or ():
        x = step.transform(x)
    if fit.fit_intercept:
        x = np.column_stack([np.ones(x.shape[0]), x])
    return np.asarray(x, dtype=float)


def _pseudo_inverse(matrix: FloatArray, rank: int) -> tuple[FloatArray, float, int]:
    """The pseudo-inverse on the top ``rank`` eigen-directions, the condition number there,
    and the count of eigenvalues above the cutoff."""
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    top = float(values[0]) if values.size else 0.0
    above = int(np.sum(values > _RANK_CUTOFF * max(top, 0.0)))
    kept = values[:rank]
    if rank == 0 or kept[-1] <= 0.0:
        return np.zeros_like(matrix), float("inf"), above
    inverse = (vectors[:, :rank] / kept) @ vectors[:, :rank].T
    return np.asarray(inverse, dtype=float), float(kept[0] / kept[-1]), above


class CholeskyInverse:
    """``M = C^{-T} C^{-1}`` as an operator, from ``C^{-1}`` of the Cholesky factor ``C``.

    Parameters
    ----------
    root : ndarray
        ``(r, r)`` ``C^{-1}``.
    """

    def __init__(self, root: FloatArray) -> None:
        self.root = root

    def __matmul__(self, vector: Any) -> FloatArray:
        return np.asarray(self.root.T @ (self.root @ vector), dtype=float)

    def diagonal(self) -> FloatArray:
        """The diagonal of ``M``."""
        return np.asarray((self.root * self.root).sum(axis=0), dtype=float)


@dataclass(frozen=True)
class _FoldStack:
    """One fold that passed checks 8 to 11.

    Parameters
    ----------
    stack : LogisticStack
        The fold's mechanism in reference form.
    train, test : ndarray
        The fold's training and evaluation rows.
    inverse : CholeskyInverse or ndarray
        ``J_k^{-1}``: the Cholesky operator, or ``_pseudo_inverse``'s matrix.
    null : ndarray or None, default None
        ``(r, r - rank)`` null directions of ``J_k`` on the pseudo-inverse route.
    information : ndarray or None, default None
        ``J_k`` as the checks formed it.
    root : ndarray or None, default None
        ``C^{-1}`` of the Cholesky route; ``None`` on the pseudo-inverse route.
    checked_stack : LogisticStack or None, default None
        The stack ``information`` belongs to.  The engine reuses ``information`` and ``root``
        only while ``stack`` is this object.
    checked_train : ndarray or None, default None
        The training rows ``information`` was summed over, under the same rule.
    """

    stack: LogisticStack
    train: Any
    test: Any
    inverse: Any
    null: FloatArray | None = None
    information: FloatArray | None = None
    root: FloatArray | None = None
    checked_stack: LogisticStack | None = None
    checked_train: Any = None


def _fold_rows(folds: Any, n: int) -> list[tuple[Any, Any]]:
    if folds.n_folds == 1:
        everything = np.arange(n)
        return [(everything, everything)]
    return list(folds)


def _probabilities_and_score(
    design: FoldDesign,
    theta: FloatArray,
    treatment_index: Any,
    train: Any,
    weights: FloatArray,
    k: int,
) -> tuple[FloatArray, FloatArray]:
    """One pass over every row: the ``(n, K)`` probabilities and the training-row score sum."""
    n = design.shape[0]
    probabilities = np.empty((n, k))
    on_train = np.zeros(n, dtype=bool)
    on_train[train] = True
    score = np.zeros((k - 1) * design.shape[1])
    block = rows_per_block(score.size)
    for lo in range(0, n, block):
        rows = slice(lo, min(lo + block, n))
        x = design[rows]
        g = _softmax_reference(x, theta)
        probabilities[rows] = g
        on = on_train[rows]
        if on.any():
            g_train = g[on]
            indicator = np.zeros_like(g_train)
            indicator[np.arange(g_train.shape[0]), treatment_index[rows][on]] = 1.0
            residual = (weights[rows][on][:, None] * (indicator - g_train))[:, 1:]
            score += (residual.T @ x[on]).reshape(-1)
    return probabilities, score


def _design_rank(
    design: FoldDesign, train: Any, weights: FloatArray, *, block: int | None = None
) -> int:
    """The rank of ``sqrt(w) X`` over the training rows, by a row-blocked Householder QR.

    The tolerance is ``numpy.linalg.matrix_rank``'s on the stacked rows,
    ``s_max max(n_train, d) eps``, applied to the singular values of the final ``R``.
    """
    train = np.asarray(train)
    d = design.shape[1]
    triangle = np.zeros((0, d))
    block = max(rows_per_block(d), 2 * d) if block is None else int(block)
    for lo in range(0, train.size, block):
        rows = train[lo : lo + block]
        stacked = np.vstack([triangle, design[rows] * np.sqrt(weights[rows])[:, None]])
        triangle = np.linalg.qr(stacked, mode="r")
    values = np.linalg.svd(triangle, compute_uv=False)
    if values.size == 0:
        return 0
    tolerance = values.max() * max(train.size, d) * np.finfo(float).eps
    return int((values > tolerance).sum())


def _stacks(
    fits: tuple[MechanismFit, ...],
    nuisance: Any,
    data: Any,
) -> list[_FoldStack] | MechanismRefusal:
    """Checks 8 to 11 per fold, in fold order, and each fold's stack."""
    arms = tuple(float(a) for a in nuisance.arms)
    k = len(arms)
    n = data.n
    weights = np.asarray(data.weights, dtype=float)
    treatment_index = np.searchsorted(np.asarray(arms), np.asarray(data.treatment, dtype=float))
    stored = np.asarray(nuisance.propensity.values, dtype=float)
    rows = _fold_rows(nuisance.folds, n)
    if len(rows) != len(fits):
        return _refusal(
            "mismatch",
            f"the fit records {len(fits)} treatment models for {len(rows)} folds",
        )
    covariates = np.asarray(data.covariates, dtype=float)
    penalties: dict[tuple[Any, ...], FloatArray] = {}
    out: list[_FoldStack] = []
    for fold, (fit, (train, test)) in enumerate(zip(fits, rows, strict=True)):
        classes = None if fit.classes is None else tuple(float(c) for c in fit.classes)
        if fit.kind == "constant" or classes != arms:
            seen = set() if classes is None else set(classes)
            missing = next((a for a in arms if a not in seen), arms[0])
            return _refusal(
                "missing_arm",
                f"the training rows of fold {fold} hold no unit of arm {missing:g}, so the "
                f"LogisticRegression of that fold is not the {k}-arm model",
            )
        design = FoldDesign(fit, covariates)
        theta = _reference_form(fit, k)
        d = design.shape[1]
        # One read-only penalty matrix for every fold with the same penalty.
        key = (_resolved_penalty(fit), float(fit.C), bool(fit.fit_intercept), d)
        if key not in penalties:
            penalties[key] = np.asarray(_penalty_matrix(fit, k, d), dtype=float)
            penalties[key].setflags(write=False)
        penalty = penalties[key]
        probabilities, score = _probabilities_and_score(
            design, theta, treatment_index, np.asarray(train), weights, k
        )
        stack = LogisticStack(
            design=design, theta=theta, penalty=penalty, probabilities=probabilities
        )
        information = stack.information(train, weights)
        r = stack.dimension
        # Under an L2 penalty every direction is identified, so the rank is not read.
        l2 = _resolved_penalty(fit) == "l2"
        expected = r if l2 else (k - 1) * _design_rank(design, np.asarray(train), weights)
        symmetric = (information + information.T) / 2.0
        values = np.linalg.eigvalsh(symmetric)
        condition = float(values[-1] / values[0]) if values[0] > 0.0 else float("inf")
        root = None
        if expected == r and condition <= ROUTE_LIMIT:
            try:
                root = np.linalg.solve(np.linalg.cholesky(symmetric), np.eye(r))
            except np.linalg.LinAlgError:
                root = None
        if root is not None:
            # At condition <= ROUTE_LIMIT every eigenvalue is above _RANK_CUTOFF times the
            # largest, so ``above`` is r here; it is counted as _pseudo_inverse counts it.
            above = int(np.sum(values > _RANK_CUTOFF * max(float(values[-1]), 0.0)))
            inverse: Any = CholeskyInverse(root)
            diagonal = inverse.diagonal()
        else:
            # Main's eigen route near the limits: every decision there is _pseudo_inverse's.
            inverse, condition, above = _pseudo_inverse(information, expected)
            diagonal = np.diag(inverse)
        residual = score - penalty @ theta.reshape(-1)
        step = inverse @ residual
        scale = np.sqrt(np.clip(diagonal, 0.0, None))
        visible = scale > 0.0
        largest = float(np.max(np.abs(step[visible]) / scale[visible])) if visible.any() else 0.0
        if not np.isfinite(largest) or largest > ROOT_TOLERANCE:
            remedy = (
                ", and the solver stopped at max_iter"
                if fit.max_iter and fit.n_iter >= fit.max_iter
                else ""
            )
            return _refusal(
                "score_not_zero",
                f"the score of the LogisticRegression of fold {fold} is not zero at its "
                f"coefficients: the largest Newton step is {largest:.3g} standard errors"
                f"{remedy}",
                "Lower tol, raise max_iter, or use solver='newton-cholesky'.",
            )
        if above < expected or condition > CONDITION_LIMIT:
            return _refusal(
                "singular",
                f"the information matrix of the mechanism in fold {fold} is singular "
                f"(condition number {condition:.3g}): the fitted probabilities reach 0 or 1, "
                "so the coefficients are not identified",
                "Remove the covariates that separate the arms, or use a fixed C.",
            )
        recomputed = stack.probabilities[test]
        if float(np.max(np.abs(recomputed - stored[test]))) > MISMATCH_TOLERANCE:
            return _refusal(
                "mismatch",
                "the stored treatment mechanism does not equal the LogisticRegression's own "
                "predictions",
            )
        # The null directions are main's: the bottom eigenvectors of the same matrix.
        null = np.linalg.eigh(symmetric)[1][:, : r - expected] if expected < r else np.zeros((r, 0))
        out.append(
            _FoldStack(
                stack=stack,
                train=train,
                test=test,
                inverse=inverse,
                null=null,
                information=information,
                root=root,
                checked_stack=stack,
                checked_train=train,
            )
        )
    return out


def representer_g_derivative(
    group: str,
    arm: float,
    versus: float | None,
    arms: tuple[float, ...],
    treatment: FloatArray,
    bounded: FloatArray,
    share: float | None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    r"""The representer and its first and second derivatives in the bounded mechanism.

    Parameters
    ----------
    group : str
        ``"mean"``, ``"att"`` or ``"atc"``.
    arm : float
        The parameter's arm.
    versus : float or None
        The arm it is contrasted with, or ``None`` for a mean.
    arms : tuple of float
        The arm codes, in column order.
    treatment : ndarray
        ``(n,)`` observed arm codes.
    bounded : ndarray
        ``(n, K)`` truncated mechanism.
    share : float or None
        The share of the conditioning arm, for ``"att"`` and ``"atc"``.

    Returns
    -------
    tuple of ndarray
        ``(n,)`` values of :math:`\alpha`, ``(n, K)`` values of
        :math:`\partial\alpha/\partial g_c` and ``(n, K, K)`` values of
        :math:`\partial^2\alpha/\partial g_c \partial g_d`
        (:func:`~cleverly.sensitivity._second_order.representer_derivatives`).
    """
    g = np.asarray(bounded, dtype=float)
    column = {level: j for j, level in enumerate(arms)}
    index = np.array([column[float(a)] for a in np.asarray(treatment, dtype=float)])
    onehot = np.eye(len(arms))[index]
    return representer_derivatives(
        group,
        column[arm],
        None if versus is None else column[versus],
        onehot,
        g,
        share,
    )


def truncation_refusal(
    clipped: BoolArray,
    columns: tuple[int, ...],
    bounds: tuple[float, float],
    engine: PluginStack,
) -> MechanismRefusal | None:
    """The ``truncation_active`` refusal, or ``None``.

    Parameters
    ----------
    clipped : ndarray
        ``(n, K)`` cells the truncation moved.
    columns : tuple of int
        The mechanism columns the representer reads.
    bounds : tuple of float
        The truncation bounds.
    engine : PluginStack
        The stack, whose sandwich gives the standard error of each fitted logit.

    Returns
    -------
    MechanismRefusal or None
        The record, when a bound clips a read cell or lies within :data:`TRUNCATION_MARGIN`
        standard errors of a fitted logit.
    """
    moved = int(np.sum(np.asarray(clipped)[:, list(columns)].any(axis=1)))
    if moved:
        return _truncation_record(
            f"the truncation bounds {bounds} move the mechanism of {moved} rows"
        )
    if not engine.folds:
        return None
    lower, upper = (float(bounds[0]), float(bounds[1]))
    edges = [np.log(b / (1.0 - b)) for b in (lower, upper) if 0.0 < b < 1.0]
    if not edges:
        return None
    # x_i' V_kk x_i of each test row under its own fold: the variance of its linear predictors.
    omega, _ = engine.test_forms()
    k = engine.k
    checked = [1] if k == 2 else list(columns)
    closest = np.inf
    for f, fold in enumerate(engine.folds):
        test = np.flatnonzero(np.asarray(fold.test, dtype=bool))
        g = engine.fold_probabilities(f, test)
        variance = omega[test][:, 1:, 1:]
        for c in checked:
            coefficient = (np.eye(k)[c][None, 1:] - g[:, 1:]) / (1.0 - g[:, [c]])
            se = np.sqrt(
                np.clip(np.einsum("im,iml,il->i", coefficient, variance, coefficient), 0.0, None)
            )
            logit = np.log(g[:, c] / (1.0 - g[:, c]))
            for edge in edges:
                with np.errstate(divide="ignore", invalid="ignore"):
                    distance = np.abs(logit - edge) / se
                closest = min(closest, float(np.nanmin(distance)))
    if closest <= TRUNCATION_MARGIN:
        return _truncation_record(
            f"a fitted logit lies {closest:.3g} standard errors from a truncation bound "
            f"{bounds}, within {TRUNCATION_MARGIN}"
        )
    return None


def _truncation_record(clause: str) -> MechanismRefusal:
    return _refusal(
        "truncation_active",
        f"{clause}. Truncation puts a kink in alpha(g)^2, and the second-order correction of "
        "nu^2, a smooth expansion, does not cover it",
        "Pass g_bounds=(lower, upper) that the fitted mechanism does not approach, or fit the "
        "bound with nu2_estimator='doubly_robust'.",
    )


def plugin_mechanism_term(
    result: Any,
    repeat: Any,
    parameter: Any,
    representer: FloatArray,
    bounds: tuple[float, float],
    share: float | None,
) -> MechanismTerm | MechanismRefusal:
    r"""The mechanism term :math:`\psi^\gamma` of the plug-in :math:`\nu^2` curve.

    Parameters
    ----------
    result : TMLEResult
        The fitted result whose bound is computed.
    repeat : RepeatFit
        The cross-fitting draw the bound reads.
    parameter : ArmParameter
        The bounded parameter.
    representer : ndarray
        ``(n,)`` Riesz representer the bound squares, as the package built it.
    bounds : tuple of float
        The truncation bounds of the parameter's group.
    share : float or None
        The share of the conditioning arm, for ATT and ATC.

    Returns
    -------
    MechanismTerm or MechanismRefusal
        The ``(n,)`` term with the second-order correction of ``nu^2``, or the reason the
        fit does not qualify.
    """
    nuisance = repeat.nuisance
    data = result.data
    truncation = nuisance.propensity.truncate(bounds)
    arms = tuple(float(a) for a in nuisance.arms)
    if nuisance.treatment_mechanism == "known":
        if bool(np.any(truncation.clipped)):
            return _refusal(
                "known_truncated",
                "the truncation bounds move a declared known mechanism, so the representer "
                "is not alpha(g_0)",
                "Pass g_bounds=(lower, upper) that contains every known probability.",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        engine = _engine(result, parameter, arms, (), known=truncation.values)
        return _corrected(_TermRows.zero(data.n), engine)
    fits: tuple[MechanismFit, ...] | None = nuisance.treatment_fits
    if not fits:
        return _refusal(
            "unrecorded",
            "the fit records no fitted treatment learner, so the mechanism score is not available",
        )
    if tuple(nuisance.treatment_covariates) != tuple(data.covariate_names):
        return _refusal(
            "treatment_design",
            "the treatment model read the covariates "
            f"{list(nuisance.treatment_covariates)}, and the stack rebuilds its design from "
            f"{list(data.covariate_names)}",
        )
    refusal = _learner_refusal(fits[0])
    if refusal is not None:
        return refusal
    folds = _stacks(fits, nuisance, data)
    if isinstance(folds, MechanismRefusal):
        return folds

    alpha, d_alpha, _ = representer_g_derivative(
        parameter.group,
        parameter.arm,
        parameter.versus,
        arms,
        np.asarray(data.treatment, dtype=float),
        truncation.values,
        share,
    )
    if not np.allclose(alpha, representer, rtol=1e-10, atol=1e-12):
        raise RuntimeError(  # pragma: no cover - an internal consistency guard
            f"the closed-form representer of {parameter.name!r} departs from the fitted one"
        )
    moved: BoolArray = np.asarray(truncation.clipped, dtype=bool)
    b = np.where(moved, 0.0, d_alpha)
    weights = np.asarray(data.weights, dtype=float)
    treatment_index = np.searchsorted(np.asarray(arms), np.asarray(data.treatment, dtype=float))
    directions: list[FloatArray] = []
    shift = 0.0
    for fold in folds:
        stack = fold.stack
        gradient = _representer_gradient(stack, fold.test, b, alpha, weights)
        direction = np.asarray(fold.inverse @ gradient.reshape(-1), dtype=float)
        directions.append(direction)
        shift += float(direction @ (stack.penalty @ stack.theta.reshape(-1)))
    engine = _engine(result, parameter, arms, folds)
    term = _TermRows(
        [(fold.stack, fold.train) for fold in folds],
        directions,
        weights,
        treatment_index,
        shift,
    )
    # The engine's pass 2 forms the term's training-row part.  Each fold's J_k and factor then
    # live only until the engine's dense step for that fold.
    engine.term_directions = directions
    term.engine = engine
    del folds
    columns = tuple(
        arms.index(level) for level in (parameter.arm, parameter.versus) if level is not None
    )
    refusal = truncation_refusal(truncation.clipped, columns, bounds, engine)
    if refusal is not None:
        return MechanismTerm(term.values(), refusal=refusal)
    return _corrected(term, engine)


def _representer_gradient(
    stack: LogisticStack,
    test: Any,
    b: FloatArray,
    alpha: FloatArray,
    weights: FloatArray,
    *,
    block: int | None = None,
) -> FloatArray:
    r"""``D_k = n^{-1} \sum_{j \in test} w_j \partial_\theta \alpha_j^2``, ``(K - 1, d)``.

    The rows are summed in order, block by block, so the sum is the one a single pass over
    every test row gives, bit for bit.
    """
    test = _index(test)
    n = weights.shape[0]
    block = rows_per_block(stack.dimension) if block is None else int(block)
    total = None
    for lo in range(0, test.size, block):
        rows = test[lo : lo + block]
        g = stack.probabilities[rows]
        # dalpha/dtheta_m = x * g_m (b_m - sum_c b_c g_c), with the reference column dropped.
        inner = (b[rows] * g).sum(axis=1)
        t = g[:, 1:] * (b[rows][:, 1:] - inner[:, None])
        coefficient = (weights[rows] * 2.0 * alpha[rows])[:, None] * t
        product = coefficient[:, :, None] * stack.design[rows][:, None, :]
        # Carry the running sum as the first row: numpy adds the rows of axis 0 in order.
        if total is not None:
            product = np.concatenate([total[None], product])
        total = product.sum(axis=0)
    return np.asarray((np.zeros_like(stack.theta) if total is None else total) / n, dtype=float)


class _TermRows:
    r"""The mechanism term :math:`n \sum_k D_k J_k^{+} u_{k,i}`, by row.

    The training-row part :math:`n \sum_k u_{k,i}^\top J_k^{+} D_k` comes from the engine's
    pass 2 once :meth:`PluginStack.bias` has run, and from a pass of its own otherwise.  The
    penalty part is the row allocation of :math:`D_k^\top J_k^{+} P\theta_k`.
    """

    def __init__(
        self,
        folds: list[tuple[LogisticStack, Any]],
        directions: list[FloatArray],
        weights: FloatArray,
        treatment_index: Any,
        shift: float,
    ) -> None:
        self.folds = folds
        self.directions = directions
        self.weights = weights
        self.treatment_index = treatment_index
        self.shift = shift
        self.engine: PluginStack | None = None

    @classmethod
    def zero(cls, n: int) -> _TermRows:
        """The term of a declared known mechanism: zero."""
        return cls([], [], np.ones(n), np.zeros(n, dtype=int), 0.0)

    def values(self) -> FloatArray:
        """The ``(n,)`` term."""
        n = self.weights.shape[0]
        rows = getattr(self.engine, "term_rows", None)
        training = self._own_pass() if rows is None else n * rows
        return np.asarray(training - self.weights * self.shift, dtype=float)

    def _own_pass(self) -> FloatArray:
        n = self.weights.shape[0]
        term = np.zeros(n)
        for (stack, train), direction in zip(self.folds, self.directions, strict=True):
            for x, rows in _row_blocks(
                stack.design, _index(train), rows_per_block(stack.dimension)
            ):
                g = stack.probabilities[rows]
                indicator = np.zeros_like(g)
                indicator[np.arange(rows.size), self.treatment_index[rows]] = 1.0
                c = self.weights[rows][:, None] * (indicator - g)[:, 1:]
                along = x @ direction.reshape(c.shape[1], -1).T
                term[rows] += n * np.einsum("bm,bm->b", c, along)
        return term


def _engine(
    result: Any,
    parameter: Any,
    arms: tuple[float, ...],
    folds: Any,
    *,
    known: FloatArray | None = None,
) -> PluginStack:
    """The stacked equation of one parameter's plug-in ``nu^2``."""
    data = result.data
    n = data.n
    column = {level: j for j, level in enumerate(arms)}
    weights = np.asarray(data.weights, dtype=float)

    def mask(rows: Any) -> BoolArray:
        out = np.zeros(n, dtype=bool)
        out[np.asarray(rows)] = True
        return out

    information = []
    for fold in folds:
        # Reuse J_k only for the fold _stacks built: the same LogisticStack (theta, the
        # probabilities, the design, the penalty) and the same training rows.  A fold edited
        # after _stacks returned forms its J_k again, through the same method.
        checked = (
            isinstance(fold, _FoldStack)
            and fold.information is not None
            and fold.stack is fold.checked_stack
            and fold.train is fold.checked_train
        )
        # The engine reads g from ``stack.probabilities``, not from softmax(design, theta):
        # a LogisticStack carries the probabilities of its own theta, so an edit of theta
        # must replace them too, as the theta-edit control of the limits tests does.
        if checked:
            information.append((fold.information, fold.root))
        else:
            information.append((fold.stack.information(fold.train, weights), None))
    conditioning = parameter.conditions_on
    r = folds[0].stack.dimension if len(folds) else 1
    return PluginStack(
        [
            StackFold(
                design=fold.stack.design,
                theta=fold.stack.theta,
                penalty=fold.stack.penalty,
                train=mask(fold.train),
                test=mask(fold.test),
                null=fold.null,
            )
            for fold in folds
        ],
        np.searchsorted(np.asarray(arms), np.asarray(data.treatment, dtype=float)),
        len(arms),
        weights,
        parameter.group,
        column[parameter.arm],
        None if parameter.versus is None else column[parameter.versus],
        None if conditioning is None else column[conditioning],
        known=known,
        cluster=data.cluster,
        block=rows_per_block(r),
        probabilities=[fold.stack.probabilities for fold in folds] if len(folds) else None,
        information=information,
    )


def _corrected(term: _TermRows, engine: PluginStack) -> MechanismTerm:
    correction = engine.bias().point
    return MechanismTerm(term.values(), correction=correction)
