"""A learner wrapper that fits on a seeded share of its training rows.

The training-size drift of :meth:`~cleverly.assessment.DiagnosticsFacade.learners` refits a
pipeline with every nuisance learner trained on a share ``f`` of the rows it would see, and
evaluates on all rows. :class:`_TrainingShare` is that change and nothing else: it wraps the
whole role learner (a :class:`~cleverly.learners.SuperLearner` as one unit), so the inner
folds and the meta-learner see only the share, and it forwards prediction unchanged.

At ``share=1`` it passes the rows through in order and consumes no random draw, so a refit
at share 1 reproduces the original fit exactly. Below 1 it keeps, within every class of a
classification target, ``ceil(share * n_c)`` rows; on a grouped fit it keeps whole groups.

A density or ratio fit of a dose trains on several records per data unit (a unit's bins, or
its two stacked copies) and passes ``units``, the unit of each record. The wrapper then thins
whole units by a Bernoulli draw: with ``keys = default_rng(seed).random(max(units) + 1)`` it
keeps every record of each unit ``u`` with ``keys[u] < share``. ``keys[u]`` depends only on the
seed and ``u``, so every fit of one share refit (a density's atom and hazard parts, each fold,
each factor of a vector) keeps or drops a unit alike. An empty kept set keeps the unit with the
smallest key, and a classification target whose kept rows miss a class gains the smallest-key
unit carrying it; :attr:`_TrainingShare.padded_units_` records those units (X130 Part B plan,
sec. 2.1, a derivation of the plan's own). On a clustered fit the records arrive with
``groups``, the cluster codes, as well; the same draw then runs on the cluster codes, so every
fit of one refit keeps or drops a whole cluster alike. A fit that passes ``groups`` without
``units`` (every arm-coded fit) keeps ``ceil(share * G)`` of its groups.

The wrapper forwards the learner declarations the dose code reads
(:data:`FORWARDED_DECLARATIONS`), so a share refit builds the same design as the fit.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Final

import numpy as np
from sklearn.base import BaseEstimator, is_classifier
from sklearn.utils.metaestimators import available_if

from .._typing import FloatArray, IntArray, Learner
from ._fitting import accepts_groups, fit_learner, supports_sample_weight

__all__ = ["FORWARDED_DECLARATIONS", "_TrainingShare", "padding_record", "unwrap_share"]

#: The learner declarations the dose code reads from a treatment learner, which the wrapper
#: forwards to the learner it wraps: ``policy_steps`` (``learners/density_ratio.py``) and
#: ``bin_design`` (``learners/density.py``). ``tests/unit/test_learner_assessment_dose.py``
#: scans the readers and keeps the list complete.
FORWARDED_DECLARATIONS: Final = ("policy_steps", "bin_design")

#: The share fits of the current refit: one entry per fit of a wrapper with ``units``, true
#: when it was padded. ``None`` when nothing records.
_PADDING: ContextVar[list[bool] | None] = ContextVar("training_share_padding", default=None)


@contextmanager
def padding_record() -> Iterator[list[bool]]:
    """Record, for each unit-thinned share fit inside the block, whether it was padded.

    Yields
    ------
    list of bool
        One entry per unit-thinned fit, appended as the fits run in this thread.
    """
    record: list[bool] = []
    token = _PADDING.set(record)
    try:
        yield record
    finally:
        _PADDING.reset(token)


def _inner_has(name: str) -> Any:
    """``available_if`` check: the wrapped learner (fitted or not) has ``name``."""

    def check(self: _TrainingShare) -> bool:
        fitted = getattr(self, "learner_", None)
        return hasattr(self.learner if fitted is None else fitted, name)

    return check


class _TrainingShare(BaseEstimator):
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

    def __getattr__(self, name: str) -> Any:
        """Forward a learner declaration of :data:`FORWARDED_DECLARATIONS` to the wrapped learner.

        Parameters
        ----------
        name : str
            The attribute.

        Returns
        -------
        Any
            The wrapped learner's attribute.

        Raises
        ------
        AttributeError
            For any other name, or when the wrapped learner lacks it.
        """
        if name in FORWARDED_DECLARATIONS:
            learner = self.__dict__.get("learner")
            if learner is not None:
                return getattr(learner, name)
        raise AttributeError(name)

    def _classify(self, y: FloatArray) -> bool:
        classify = self.classification
        if classify is None:
            values = np.unique(np.asarray(y))
            classify = bool(is_classifier(self.learner)) or bool(
                values.size <= 2 and np.isin(values, (0.0, 1.0)).all()
            )
        return bool(classify)

    def _unit_rows(self, y: FloatArray, units: IntArray) -> tuple[np.ndarray, tuple[int, ...]]:
        """Bernoulli unit thinning: the kept records and the units padded in."""
        codes = np.asarray(units, dtype=np.int64).reshape(-1)
        share = float(self.share)
        keys = np.random.default_rng(int(self.seed)).random(int(codes.max()) + 1)
        record_keys = keys[codes]
        kept = record_keys < share
        padded: list[int] = []
        if not kept.any():
            # An empty kept set keeps the fit's unit with the smallest key.
            unit = int(codes[np.argmin(record_keys)])
            padded.append(unit)
            kept |= codes == unit
        if self._classify(y):
            target = np.asarray(y)
            for value in np.unique(target):
                carriers = target == value
                if kept[carriers].any():
                    continue
                # A class the kept records miss gains its smallest-key carrying unit.
                unit = int(codes[carriers][np.argmin(record_keys[carriers])])
                padded.append(unit)
                kept |= codes == unit
        return np.flatnonzero(kept), tuple(padded)

    def _rows(
        self, y: FloatArray, groups: IntArray | None, units: IntArray | None = None
    ) -> np.ndarray | None:
        """The kept rows, in order, or ``None`` for every row (share 1)."""
        share = float(self.share)
        if not 0.0 < share <= 1.0:
            raise ValueError(f"share must lie in (0, 1]; got {share}")
        self.padded_units_: tuple[int, ...] = ()
        if share == 1.0:
            return None
        rng = np.random.default_rng(int(self.seed))
        n = int(np.asarray(y).shape[0])
        if groups is not None and units is not None and n:
            # The records of a dose fit on a clustered fit: thin whole clusters by their keys.
            rows, self.padded_units_ = self._unit_rows(y, groups)
            return rows
        if groups is not None:
            codes = np.asarray(groups)
            levels = np.unique(codes)
            keep = max(1, math.ceil(share * levels.size))
            chosen = rng.choice(levels, size=keep, replace=False)
            return np.flatnonzero(np.isin(codes, chosen))
        if units is not None and n:
            rows, self.padded_units_ = self._unit_rows(y, units)
            return rows
        classify = self._classify(y)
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
        X: FloatArray,
        y: FloatArray,
        sample_weight: FloatArray | None = None,
        groups: IntArray | None = None,
        units: IntArray | None = None,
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
        units : array-like of shape (n,) or None
            The data unit of each record, passed by a density or ratio fit. The share thins
            whole units, or whole groups when ``groups`` is given too (the module docstring).
            Not forwarded.

        Returns
        -------
        _TrainingShare
            This wrapper, fitted.
        """
        rows = self._rows(y, groups, units)
        record = _PADDING.get()
        if record is not None and units is not None and self.share < 1.0:
            record.append(bool(self.padded_units_))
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

    def predict(self, X: FloatArray) -> FloatArray:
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
    def predict_proba(self, X: FloatArray) -> FloatArray:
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
    def decision_function(self, X: FloatArray) -> FloatArray:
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
