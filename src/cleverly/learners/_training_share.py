"""A learner wrapper that fits on a seeded share of its training rows.

The training-size drift of :meth:`~cleverly.assessment.DiagnosticsFacade.learners` refits a
pipeline with every nuisance learner trained on a share ``f`` of the rows it would see, and
evaluates on all rows. :class:`_TrainingShare` is that change and nothing else: it wraps the
whole role learner (a :class:`~cleverly.learners.SuperLearner` as one unit), so the inner
folds and the meta-learner see only the share, and it forwards prediction unchanged.

At ``share=1`` it passes the rows through in order and consumes no random draw, so a refit
at share 1 reproduces the original fit exactly. Below 1 it keeps, within every class of a
classification target, ``ceil(share * n_c)`` rows; on a grouped fit it keeps whole groups.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, is_classifier
from sklearn.utils.metaestimators import available_if

from .._typing import FloatArray, IntArray, Learner
from ._fitting import accepts_groups, fit_learner, supports_sample_weight

__all__ = ["_TrainingShare", "unwrap_share"]


def _inner_has(name: str) -> Any:
    """``available_if`` check: the wrapped learner (fitted or not) has ``name``."""

    def check(self: _TrainingShare) -> bool:
        fitted = getattr(self, "learner_", None)
        return hasattr(self.learner if fitted is None else fitted, name)

    return check


class _TrainingShare(BaseEstimator):  # type: ignore[misc]
    """Fit ``learner`` on a seeded random share of the rows it is given.

    Parameters
    ----------
    learner : Learner
        The resolved role learner to wrap.
    share : float, default=1.0
        Share of the rows to train on, in ``(0, 1]``.
    seed : int, default=0
        Seed of the share draw. Not named ``random_state``, so the enclosing estimator's seed
        reaches the wrapped learner's own ``random_state`` and never this draw.
    classification : bool or None, default=None
        Whether to sample within each class of the target. ``None`` reads it from
        :func:`sklearn.base.is_classifier` of ``learner``, or from a 0/1 target.
    """

    def __init__(
        self,
        learner: Learner,
        share: float = 1.0,
        seed: int = 0,
        classification: bool | None = None,
    ) -> None:
        self.learner = learner
        self.share = share
        self.seed = seed
        self.classification = classification

    def _rows(self, y: FloatArray, groups: IntArray | None) -> np.ndarray | None:
        """The kept rows, in order, or ``None`` for every row (share 1)."""
        share = float(self.share)
        if not 0.0 < share <= 1.0:
            raise ValueError(f"share must lie in (0, 1]; got {share}")
        if share == 1.0:
            return None
        rng = np.random.default_rng(int(self.seed))
        n = int(np.asarray(y).shape[0])
        if groups is not None:
            codes = np.asarray(groups)
            levels = np.unique(codes)
            keep = max(1, math.ceil(share * levels.size))
            chosen = rng.choice(levels, size=keep, replace=False)
            return np.flatnonzero(np.isin(codes, chosen))
        classify = self.classification
        if classify is None:
            values = np.unique(np.asarray(y))
            classify = bool(is_classifier(self.learner)) or bool(
                values.size <= 2 and np.isin(values, (0.0, 1.0)).all()
            )
        if not classify:
            keep = max(1, math.ceil(share * n))
            return np.sort(rng.choice(n, size=keep, replace=False))
        target = np.asarray(y)
        kept: list[np.ndarray] = []
        for value in np.unique(target):
            members = np.flatnonzero(target == value)
            size = max(1, math.ceil(share * members.size))
            kept.append(rng.choice(members, size=size, replace=False))
        return np.sort(np.concatenate(kept))

    def fit(
        self,
        X: FloatArray,  # noqa: N803 - the scikit-learn signature
        y: FloatArray,
        sample_weight: FloatArray | None = None,
        groups: IntArray | None = None,
    ) -> _TrainingShare:
        """Fit the wrapped learner on the share.

        Parameters
        ----------
        X : array-like of shape (n, p)
            Features.
        y : array-like of shape (n,)
            Target.
        sample_weight : array-like of shape (n,) or None
            Observation weights, forwarded only when the wrapped learner takes them.
        groups : array-like of shape (n,) or None
            Cluster codes. The share is drawn by group, and the codes are forwarded only
            when the wrapped learner's ``fit`` names ``groups``.

        Returns
        -------
        _TrainingShare
            This wrapper, fitted.
        """
        rows = self._rows(y, groups)
        x = np.asarray(X)
        target = np.asarray(y)
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        codes = None if groups is None else np.asarray(groups)
        if rows is not None:
            x, target = x[rows], target[rows]
            weights = None if weights is None else weights[rows]
            codes = None if codes is None else codes[rows]
        self.learner_ = fit_learner(
            self.learner,
            x,
            target,
            weights if weights is not None and supports_sample_weight(self.learner) else None,
            groups=codes if codes is not None and accepts_groups(self.learner) else None,
            warn_unweighted=False,
        )
        self.n_trained_ = int(target.shape[0])
        classes = getattr(self.learner_, "classes_", None)
        if classes is not None:
            self.classes_ = classes
        return self

    def predict(self, X: FloatArray) -> FloatArray:  # noqa: N803
        """Predict with the fitted learner.

        Parameters
        ----------
        X : array-like of shape (n, p)
            Features.

        Returns
        -------
        ndarray
            The wrapped learner's predictions.
        """
        return self.learner_.predict(X)

    @available_if(_inner_has("predict_proba"))
    def predict_proba(self, X: FloatArray) -> FloatArray:  # noqa: N803
        """Class probabilities of the fitted learner.

        Parameters
        ----------
        X : array-like of shape (n, p)
            Features.

        Returns
        -------
        ndarray
            The wrapped learner's class probabilities.
        """
        return self.learner_.predict_proba(X)

    @available_if(_inner_has("decision_function"))
    def decision_function(self, X: FloatArray) -> FloatArray:  # noqa: N803
        """Decision values of the fitted learner.

        Parameters
        ----------
        X : array-like of shape (n, p)
            Features.

        Returns
        -------
        ndarray
            The wrapped learner's decision values.
        """
        return self.learner_.decision_function(X)

    def __sklearn_tags__(self) -> Any:
        """The wrapped learner's tags, so a wrapped classifier reads as one."""
        from sklearn.utils import get_tags

        return get_tags(self.learner)


def unwrap_share(learner: Any) -> Any:
    """The learner inside any number of :class:`_TrainingShare` wrappers."""
    while isinstance(learner, _TrainingShare):
        learner = learner.learner
    return learner
