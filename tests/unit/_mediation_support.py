"""Learners for the mediation tests: a saturated cell mean and a declared logit perturbation.

On :mod:`tests.discrete_law_mediation` every regressor is a function of discrete inputs, so a
learner that returns the weighted mean of the target over the training rows that share an
input row is the exact conditional mean of the realised law.  :class:`CellMean` is that
learner.  :class:`Shifted` wraps one and adds a declared function of the input row to its logit
(or to its mean, for a regression), which is how a test hands the engine a wrong nuisance limit
through the learner interface: the perturbed oracle of plan open question 12.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator


class CellMean(BaseEstimator):
    """The weighted mean of the target over the training rows with the same input row.

    A target with values in ``{0, 1}`` is a classification target: ``predict_proba`` returns
    ``[1 - p, p]``.  A target with more than two integer levels is a multi-class target:
    ``predict_proba`` returns the frequency of each level.  ``predict`` returns the mean.
    An input row unseen in training takes the overall mean.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> CellMean:
        x = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float).reshape(-1)
        weight = np.ones(target.size) if sample_weight is None else np.asarray(sample_weight)
        keys, inverse = np.unique(x, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        levels = np.unique(target)
        integral = np.all(levels == np.round(levels))
        self.classes_ = levels if integral and levels.size > 1 else np.array([0.0, 1.0])
        self.keys_ = keys
        total = np.bincount(inverse, weight, minlength=len(keys))
        self.means_ = np.bincount(inverse, weight * target, minlength=len(keys)) / total
        self.overall_ = float(np.sum(weight * target) / np.sum(weight))
        self.frequencies_ = np.column_stack(
            [
                np.bincount(inverse, weight * (target == level), minlength=len(keys)) / total
                for level in self.classes_
            ]
        )
        self.overall_frequencies_ = np.array(
            [np.sum(weight * (target == level)) / np.sum(weight) for level in self.classes_]
        )
        self._lookup = {tuple(row): index for index, row in enumerate(keys)}
        return self

    def _index(self, X: Any) -> np.ndarray:
        rows = np.asarray(X, dtype=float)
        return np.array([self._lookup.get(tuple(row), -1) for row in rows])

    def predict(self, X: Any) -> Any:
        index = self._index(X)
        return np.where(index >= 0, self.means_[index], self.overall_)

    def predict_proba(self, X: Any) -> Any:
        index = self._index(X)
        out = self.frequencies_[np.maximum(index, 0)]
        out[index < 0] = self.overall_frequencies_
        return out


class Shifted(BaseEstimator):
    """A learner whose prediction is moved by a declared function of the input row.

    For a binary classifier, ``shift(X)`` is added to the logit of ``P(y = 1 | X)``; for a
    regression, to the mean.  The wrapped learner is fitted as usual, so the fold path runs as
    for any learner.

    Parameters
    ----------
    base : estimator
        The learner to wrap.
    shift : callable
        Maps the ``(n, p)`` input to an ``(n,)`` shift.
    """

    def __init__(self, base: Any, shift: Callable[[np.ndarray], np.ndarray]) -> None:
        self.base = base
        self.shift = shift

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Shifted:
        from sklearn.base import clone

        self.model_ = clone(self.base).fit(X, y, sample_weight=sample_weight)
        self.classes_ = getattr(self.model_, "classes_", np.array([0.0, 1.0]))
        return self

    def predict(self, X: Any) -> Any:
        return np.asarray(self.model_.predict(X), dtype=float) + self.shift(np.asarray(X, float))

    def predict_proba(self, X: Any) -> Any:
        p = np.asarray(self.model_.predict_proba(X), dtype=float)[:, -1]
        logit = np.log(p / (1.0 - p)) + self.shift(np.asarray(X, dtype=float))
        moved = 1.0 / (1.0 + np.exp(-logit))
        return np.column_stack([1.0 - moved, moved])


#: A wrong model of each nuisance on the finite law, as ``(MediationTMLE keyword, shift)``.
#: The shifts read the learner's own design: ``g`` reads ``W``; ``h`` reads ``(M1, M2, W)``;
#: ``q`` reads ``(A, W)``; ``r`` reads ``(A, M1, M2, W)``; ``b`` reads ``(A, Z, M1, M2, W)``;
#: and the pseudo-regressions read ``(A, W)`` or ``W`` alone, and are shifted along ``W``.
SHIFTS: dict[str, tuple[str, Callable[[np.ndarray], np.ndarray]]] = {
    "g": ("treatment_learner", lambda x: 0.8 * (x[:, 0] - 3.5) / 3.5),
    "h": ("mediated_treatment_learner", lambda x: 0.6 * (x[:, 0] - 0.5) + 0.3 * (x[:, 1] - 1)),
    "q": ("intermediate_learner", lambda x: 0.7 * (2 * x[:, 0] - 1) + 0.1 * x[:, 1]),
    "r": ("mediated_intermediate_learner", lambda x: 0.6 * (2 * x[:, 1] - 1)),
    "b": ("outcome_learner", lambda x: 0.5 * (x[:, 2] - 0.5) + 0.3 * (x[:, 3] - 1) * x[:, 0]),
    "p": ("pseudo_learner", lambda x: 0.03 * (x[:, -1] - 3.5)),
}


def oracle_learners(wrong: str = "") -> dict[str, Any]:
    """Saturated learners of every nuisance, with the nuisances named in ``wrong`` shifted.

    Parameters
    ----------
    wrong : str
        The letters of :data:`SHIFTS` to make wrong, such as ``"gh"``.

    Returns
    -------
    dict
        ``MediationTMLE`` learner keywords.
    """
    learners: dict[str, Any] = {role: CellMean() for role, _ in SHIFTS.values()}
    for letter in wrong:
        role, shift = SHIFTS[letter]
        learners[role] = Shifted(CellMean(), shift)
    return learners
