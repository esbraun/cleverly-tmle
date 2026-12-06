r"""``FLEX``, the adaptive outcome arm of the Riesz studies: a study instrument, not a library learner.

R1 plan 5.1, "Arms and learners". ``FLEX`` is logistic (binary ``Y``) or linear (continuous
``Y``) regression on the tensor cubic B-spline basis of the ECDF-transformed continuous
covariates (a continuous treatment is one of them), crossed with the cells of a binary
treatment (one coefficient vector per arm) and with the joint categorical cells. Each
continuous column gets ``k(m) = max(0, floor(m^{1/5}) - 3)`` equally spaced interior knots on
``[0, 1]``, so ``k + 4`` cubic B-splines, where ``m`` is the outer training fold's size (0, 1
and 2 knots at the ladder's 900, 1,800 and 3,600 training rows). The fit is Newton's method on
the **summed** loss plus ``(1e-3 / 2) ||beta||^2``: the total penalty is fixed, so the penalty
per observation ``5e-4 / m`` vanishes and ``FLEX`` is a consistent sieve.

``m`` is declared, not counted: the driver passes the outer training fold's size
(``training_size``). With a missing outcome the learner receives only the observed rows of the
fold, and a counted ``m`` would freeze the knots at one on DL-mar's two largest rungs, a sieve
that does not grow where the rate check asks it to (R1 progress, studies drafts).

The population limit :func:`population_fit` uses the same knot rule, basis builder and Newton
solver on quadrature weights, with the population CDF in place of the ECDF and the penalty per
unit mass ``penalty / m``. The design tests import it from here, so a defect in the driver's
basis or knot rule shows in the outcome-limit check. The four mutation witnesses of the check
are :data:`WITNESSES`: each is a :class:`Flex` built through the same code with one setting
changed.

The library ships no part of this module, and no support key, label or row names it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

#: The total ridge penalty on the summed loss.
TOTAL_PENALTY: Final[float] = 1e-3
#: Newton's stopping rule: the largest coefficient step.
NEWTON_TOLERANCE: Final[float] = 1e-9
NEWTON_ITERATIONS: Final[int] = 100


def fifth_root(m: int) -> int:
    """``floor(m ** (1/5))`` in integers."""
    root = round(float(m) ** 0.2)
    while root**5 > m:
        root -= 1
    while (root + 1) ** 5 <= m:
        root += 1
    return root


def knot_rule(m: int) -> int:
    """``k(m) = max(0, floor(m^{1/5}) - 3)`` interior knots on a training size ``m``."""
    return max(0, fifth_root(int(m)) - 3)


def bspline_columns(u: np.ndarray, k: int) -> np.ndarray:
    """The ``k + 4`` clamped cubic B-splines on ``[0, 1]`` with ``k`` equally spaced knots."""
    interior = np.linspace(0.0, 1.0, k + 2)[1:-1]
    t = np.r_[[0.0] * 4, interior, [1.0] * 4]
    x = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    return np.asarray(BSpline.design_matrix(x, t, 3).toarray())


def ecdf(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The right-continuous empirical CDF of the sorted ``reference`` at ``values``."""
    return np.searchsorted(reference, values, side="right") / float(len(reference))


def tensor(columns: Sequence[np.ndarray]) -> np.ndarray:
    """The row-wise tensor product of the blocks in ``columns``."""
    out = columns[0]
    for block in columns[1:]:
        out = np.einsum("ni,nj->nij", out, block).reshape(out.shape[0], -1)
    return out


def logistic_newton(basis: np.ndarray, y: np.ndarray, weight: np.ndarray, lam: float) -> np.ndarray:
    """``argmin sum_i w_i loss_i + (lam / 2) ||beta||^2`` for the logistic loss, by Newton."""
    beta = np.zeros(basis.shape[1])
    eye = lam * np.eye(basis.shape[1])
    for _ in range(NEWTON_ITERATIONS):
        p = expit(basis @ beta)
        hessian = (basis * (weight * p * (1.0 - p))[:, None]).T @ basis + eye
        step = np.linalg.solve(hessian, basis.T @ (weight * (y - p)) - lam * beta)
        beta += step
        if np.max(np.abs(step)) < NEWTON_TOLERANCE:
            break
    return beta


def ridge_linear(basis: np.ndarray, y: np.ndarray, weight: np.ndarray, lam: float) -> np.ndarray:
    """``argmin sum_i w_i (y_i - b_i' beta)^2 / 2 + (lam / 2) ||beta||^2``: one Newton step."""
    gram = (basis * weight[:, None]).T @ basis + lam * np.eye(basis.shape[1])
    return np.asarray(np.linalg.solve(gram, basis.T @ (weight * y)))


class Flex(BaseEstimator):
    """The ``FLEX`` sieve. Use :class:`FlexClassifier` or :class:`FlexRegressor`.

    Parameters
    ----------
    training_size : int or None
        ``m`` of the knot rule: the outer training fold's size. ``None`` counts the rows the
        fit receives.
    continuous : tuple of int
        The positions of the continuous columns of ``X`` (a continuous treatment included).
    categorical : tuple of int
        The positions of the categorical columns, crossed jointly.
    levels : tuple of tuple of float
        The declared joint categorical levels, in block order.
    treatment : int or None
        The position of a binary treatment column, whose arms get their own coefficients;
        ``None`` when the treatment is continuous (or absent).
    frozen_knots : int or None
        A fixed knot count in place of the rule: a mutation witness, never declared.
    cross_categorical : bool
        ``False`` drops the categorical cells from the basis: a mutation witness.
    penalty : float
        The total penalty on the summed loss.
    per_observation : bool
        ``True`` reads ``penalty`` per observation (the rev-2 declaration): a mutation witness.
    """

    _logistic = True

    def __init__(
        self,
        training_size: int | None = None,
        continuous: tuple[int, ...] = (1, 2),
        categorical: tuple[int, ...] = (3,),
        levels: tuple[tuple[float, ...], ...] = ((0.0,), (1.0,)),
        treatment: int | None = 0,
        frozen_knots: int | None = None,
        cross_categorical: bool = True,
        penalty: float = TOTAL_PENALTY,
        per_observation: bool = False,
    ) -> None:
        self.training_size = training_size
        self.continuous = continuous
        self.categorical = categorical
        self.levels = levels
        self.treatment = treatment
        self.frozen_knots = frozen_knots
        self.cross_categorical = cross_categorical
        self.penalty = penalty
        self.per_observation = per_observation

    def knots(self, m: int) -> int:
        """The interior knots per continuous column at training size ``m``."""
        return knot_rule(m) if self.frozen_knots is None else int(self.frozen_knots)

    def total_penalty(self, m: int) -> float:
        """The penalty on the summed loss of ``m`` rows."""
        return self.penalty * m if self.per_observation else self.penalty

    def design_from_u(self, u: Sequence[np.ndarray], cells: np.ndarray, k: int) -> np.ndarray:
        """The basis from CDF-transformed continuous columns and the categorical rows.

        Parameters
        ----------
        u : sequence of ndarray
            Each continuous column on ``[0, 1]``, in the order of :attr:`continuous`.
        cells : ndarray of shape (n, c)
            The categorical columns, in the order of :attr:`categorical`.
        k : int
            The interior knots.

        Returns
        -------
        ndarray
            The tensor B-spline block, crossed with each declared joint level unless
            :attr:`cross_categorical` is off.
        """
        block = tensor([bspline_columns(column, k) for column in u])
        if not self.cross_categorical or not self.categorical:
            return block
        cells = np.asarray(cells, dtype=float).reshape(block.shape[0], -1)
        parts = [
            block * np.all(cells == np.asarray(level), axis=1)[:, None] for level in self.levels
        ]
        return np.column_stack(parts)

    def _design(self, X: np.ndarray) -> np.ndarray:
        u = [
            ecdf(reference, X[:, c])
            for c, reference in zip(self.continuous, self.references_, strict=True)
        ]
        cells = X[:, list(self.categorical)] if self.categorical else np.zeros((len(X), 0))
        return self.design_from_u(u, cells, self.knots_)

    def _solve(
        self, basis: np.ndarray, y: np.ndarray, weight: np.ndarray, lam: float
    ) -> np.ndarray:
        if self._logistic:
            return logistic_newton(basis, y, weight, lam)
        return ridge_linear(basis, y, weight, lam)

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Flex:
        """Fit the sieve on the rows the outer training fold gives it."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        weight = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        m = len(y) if self.training_size is None else int(self.training_size)
        self.knots_ = self.knots(m)
        self.references_ = tuple(np.sort(X[:, c]) for c in self.continuous)
        lam = self.total_penalty(m)
        basis = self._design(X)
        if self.treatment is None:
            self.coef_: dict[float | None, np.ndarray] = {None: self._solve(basis, y, weight, lam)}
        else:
            arms = X[:, self.treatment]
            self.coef_ = {
                float(a): self._solve(basis[arms == a], y[arms == a], weight[arms == a], lam)
                for a in np.unique(arms)
            }
        if self._logistic:
            self.classes_ = np.array([0.0, 1.0])
        return self

    def _linear(self, X: Any) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        basis = self._design(X)
        if self.treatment is None:
            return np.asarray(basis @ self.coef_[None])
        out = np.zeros(len(X))
        arms = X[:, self.treatment]
        for a, beta in self.coef_.items():
            rows = arms == a
            out[rows] = basis[rows] @ beta
        return out


class FlexClassifier(ClassifierMixin, Flex):
    """``FLEX`` for a binary outcome: logistic regression on the sieve."""

    _logistic = True

    def predict_proba(self, X: Any) -> np.ndarray:
        """``[1 - p, p]`` at each row."""
        p = expit(self._linear(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        """The more probable class."""
        return (self.predict_proba(X)[:, 1] > 0.5).astype(float)


class FlexRegressor(RegressorMixin, Flex):
    """``FLEX`` for a continuous outcome: ridge-penalized least squares on the sieve."""

    _logistic = False

    def predict(self, X: Any) -> np.ndarray:
        """The fitted mean at each row."""
        return self._linear(X)


#: The arm-law layout: ``X = (A, W1, W2, W3)``.
ARM_LAYOUT: Final[dict[str, Any]] = {
    "continuous": (1, 2),
    "categorical": (3,),
    "levels": ((0.0,), (1.0,)),
    "treatment": 0,
}
#: The dose-law layout: ``X = (A, W1, W3)``, the dose a continuous column.
DOSE_LAYOUT: Final[dict[str, Any]] = {
    "continuous": (0, 1),
    "categorical": (2,),
    "levels": ((0.0,), (1.0,)),
    "treatment": None,
}


def declared(training_size: int, *, binary: bool = True, **changes: Any) -> Flex:
    """The declared ``FLEX`` at ``training_size``, with ``changes`` for a mutation witness."""
    layout = ARM_LAYOUT if binary else DOSE_LAYOUT
    cls = FlexClassifier if binary else FlexRegressor
    return cls(training_size=training_size, **layout, **changes)


@dataclass(frozen=True)
class Witness:
    """One mutation witness of the outcome-limit check: a ``FLEX`` setting it breaks.

    Parameters
    ----------
    name : str
        What the witness breaks.
    changes : dict
        The :class:`Flex` settings it changes.
    fails : tuple of str
        The parts of the check it must fail: ``"1a"``, ``"1b"`` and, from the pilot, ``"2"``.
    """

    name: str
    changes: dict[str, Any]
    fails: tuple[str, ...]


#: The four witnesses of R1 plan 5.1, with the parts each must fail on DL-point and DL-mar.
WITNESSES: Final[tuple[Witness, ...]] = (
    Witness("knot rule frozen at k = 0", {"frozen_knots": 0}, ("1b",)),
    Witness("W3 dropped from the basis", {"cross_categorical": False}, ("1a", "1b")),
    Witness("total penalty times 100", {"penalty": 100 * TOTAL_PENALTY}, ("1a",)),
    Witness("rev-2 penalty, 1e-3 per observation", {"per_observation": True}, ("1a", "1b", "2")),
)


def population_fit(
    flex: Flex,
    u: Sequence[np.ndarray],
    cells: np.ndarray,
    target: np.ndarray,
    weight: np.ndarray,
    m: int,
) -> np.ndarray:
    """``FLEX``'s population limit on a quadrature grid, at the fitted values.

    The objective is ``m E[w loss] + (lam / 2) ||beta||^2``, which is the summed-loss fit of
    :meth:`Flex.fit` at its expectation; dividing by ``m`` puts the penalty ``lam / m`` on the
    weights of the law (they sum to the fitted cell's mass).

    Parameters
    ----------
    flex : Flex
        The learner whose knot rule, basis and penalty are read.
    u : sequence of ndarray
        The population CDF of each continuous column at the nodes.
    cells : ndarray
        The categorical columns at the nodes.
    target : ndarray
        ``Q_0`` at the nodes: a probability for the logistic fit, a mean for the linear.
    weight : ndarray
        The fit's weight at the nodes: the law's mass times the fitted cell.
    m : int
        The training size.

    Returns
    -------
    ndarray
        The limit's fitted values at the nodes.
    """
    basis = flex.design_from_u(u, cells, flex.knots(m))
    lam = flex.total_penalty(m) / m
    beta = flex._solve(basis, target, weight, lam)
    linear = basis @ beta
    return np.asarray(expit(linear) if flex._logistic else linear)


def witness_flex(witness: Witness, training_size: int, *, binary: bool = True) -> Flex:
    """The witness's ``FLEX`` at ``training_size``."""
    return declared(training_size, binary=binary, **witness.changes)


__all__ = [
    "ARM_LAYOUT",
    "DOSE_LAYOUT",
    "TOTAL_PENALTY",
    "WITNESSES",
    "Flex",
    "FlexClassifier",
    "FlexRegressor",
    "Witness",
    "declared",
    "knot_rule",
    "population_fit",
    "witness_flex",
]
