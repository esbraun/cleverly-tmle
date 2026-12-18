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

__all__ = [
    "FORWARDED_DECLARATIONS",
    "_TrainingShare",
    "padding_record",
    "share_label",
    "share_preflight",
    "stratified_kept",
    "unwrap_share",
]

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
    unit_strata : array_like or None, default=None
        The design stratum of every unit ``0, ..., U - 1`` of the fit (X130 Part D plan,
        sec. 2.4). Given, a fit that passes ``units`` keeps the units
        :func:`stratified_kept` keeps from ``default_rng(seed).random(U)``: one global set of
        ``floor(share * n_s)`` units per stratum, in place of the Bernoulli rule. One value for
        every unit is the fixed-size rule of a fit with no design strata.
    unit_groups : array_like or None, default=None
        The design unit of every unit ``0, ..., U - 1`` the fit passes (a PSU, a matched set),
        coded ``0, ..., G - 1``. Given, the share keeps whole groups: ``unit_strata`` then
        holds each group's stratum (``None``: one stratum), :func:`stratified_kept` keeps
        groups by ``default_rng(seed).random(G)``, and a class the kept units miss is not
        padded in, since a padded unit would split its group (X130 Part D plan, 1.2.7). A
        fit that passes no ``units`` then raises, at every share, so no site of a design refit
        can fall back to drawing its own groups across the strata.
    """

    def __init__(
        self,
        learner: Learner,
        share: float = 1.0,
        seed: int = 0,
        classification: bool | None = None,
        unit_strata: Any = None,
        unit_groups: Any = None,
    ) -> None:
        self.learner = learner
        self.share = share
        self.seed = seed
        self.classification = classification
        self.unit_strata = unit_strata
        self.unit_groups = unit_groups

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

    def _unit_rows(
        self, y: FloatArray, units: IntArray, carriers: list[np.ndarray] | None = None
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        """Bernoulli unit thinning: the kept records and the units padded in.

        ``carriers`` replaces the target's classes when the records are units that each carry
        several records (a table-free hazard fit): one mask per class, in class order, of the
        units that hold a record of that class.
        """
        codes = np.asarray(units, dtype=np.int64).reshape(-1)
        share = float(self.share)
        if self.unit_groups is not None:
            groups = np.asarray(self.unit_groups, dtype=np.int64).reshape(-1)
            if int(codes.max()) >= groups.size:
                raise ValueError(
                    f"unit {int(codes.max())} lies outside the {groups.size} units the design "
                    "share was built for"
                )
            count = int(groups.max()) + 1
            strata = (
                np.zeros(count, dtype=np.int64)
                if self.unit_strata is None
                else np.asarray(self.unit_strata).reshape(-1)
            )
            keys = np.random.default_rng(int(self.seed)).random(count)
            kept_groups = stratified_kept(keys, strata, share)
            return np.flatnonzero(kept_groups[groups[codes]]), ()
        if self.unit_strata is not None:
            strata = np.asarray(self.unit_strata).reshape(-1)
            if int(codes.max()) >= strata.size:
                raise ValueError(
                    f"unit {int(codes.max())} lies outside the {strata.size} units the "
                    "stratified share was built for"
                )
            keys = np.random.default_rng(int(self.seed)).random(strata.size)
            record_keys = keys[codes]
            kept = stratified_kept(keys, strata, share)[codes]
        else:
            keys = np.random.default_rng(int(self.seed)).random(int(codes.max()) + 1)
            record_keys = keys[codes]
            kept = record_keys < share
        padded: list[int] = []
        if not kept.any():
            # An empty kept set keeps the fit's unit with the smallest key.
            unit = int(codes[np.argmin(record_keys)])
            padded.append(unit)
            kept |= codes == unit
        if carriers is None and self._classify(y):
            target = np.asarray(y)
            carriers = [target == value for value in np.unique(target)]
        elif self.classification is False:
            carriers = None
        for carrying in carriers or ():
            if not carrying.any() or kept[carrying].any():
                continue
            # A class the kept records miss gains its smallest-key carrying unit.
            unit = int(codes[carrying][np.argmin(record_keys[carrying])])
            padded.append(unit)
            kept |= codes == unit
        return np.flatnonzero(kept), tuple(padded)

    def _rows(
        self,
        y: FloatArray,
        groups: IntArray | None,
        units: IntArray | None = None,
        carriers: list[np.ndarray] | None = None,
    ) -> np.ndarray | None:
        """The kept rows, in order, or ``None`` for every row (share 1)."""
        share = float(self.share)
        if not 0.0 < share <= 1.0:
            raise ValueError(f"share must lie in (0, 1]; got {share}")
        self.padded_units_: tuple[int, ...] = ()
        if self.unit_groups is not None and units is None:
            # A design share thins whole design units within the design strata, which only the
            # rows' units identify; a site that passes none would fall to the group rule below,
            # which draws its own clusters and ignores the strata.
            raise ValueError(
                "a design share was fitted without units: every fit of a sampling-design "
                "refit must pass each row's unit"
            )
        if share == 1.0:
            return None
        rng = np.random.default_rng(int(self.seed))
        n = int(np.asarray(y).shape[0])
        if self.unit_groups is not None and units is not None and n:
            # A design share maps each row to its design unit, whatever the cluster codes.
            rows, self.padded_units_ = self._unit_rows(y, units, carriers)
            return rows
        if groups is not None and units is not None and n:
            # The records of a dose fit on a clustered fit: thin whole clusters by their keys.
            rows, self.padded_units_ = self._unit_rows(y, groups, carriers)
            return rows
        if groups is not None:
            codes = np.asarray(groups)
            levels = np.unique(codes)
            keep = max(1, math.ceil(share * levels.size))
            chosen = rng.choice(levels, size=keep, replace=False)
            return np.flatnonzero(np.isin(codes, chosen))
        if units is not None and n:
            rows, self.padded_units_ = self._unit_rows(y, units, carriers)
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

    def fit_hazards(
        self,
        covariates: FloatArray,
        bins: IntArray,
        n_hazards: int,
        sample_weight: FloatArray | None = None,
        units: IntArray | None = None,
        groups: IntArray | None = None,
    ) -> _TrainingShare:
        """Fit a table-free hazard learner on the share of the units, as :meth:`fit` thins.

        :meth:`fit` on the pooled hazard table keeps or drops each unit's records together;
        this keeps the same units from the units themselves. The classes a kept set must hold
        are carried by units: a unit beyond the first bin holds a record without its event,
        and a unit below the last bin holds its event.

        Parameters
        ----------
        covariates : array-like of shape (n, p)
            Each unit's covariates.
        bins : array-like of shape (n,)
            Each unit's bin.
        n_hazards : int
            Hazards ``K``.
        sample_weight : array-like of shape (n,) or None
            Each unit's weight.
        units : array-like of shape (n,) or None
            Each unit's row, which the share thins by.
        groups : array-like of shape (n,) or None
            Each unit's cluster; the share thins whole clusters when given.

        Returns
        -------
        _TrainingShare
            This wrapper, fitted.
        """
        from .pooled_hazard import fit_hazard_learner

        b = np.asarray(bins, dtype=np.int64).reshape(-1)
        carriers = [b >= 1, b <= int(n_hazards) - 1]
        rows = self._rows(b.astype(float), groups, units, carriers)
        record = _PADDING.get()
        if record is not None and units is not None and self.share < 1.0:
            record.append(bool(self.padded_units_))
        x = np.asarray(covariates)
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        codes = None if groups is None else np.asarray(groups)
        kept_units = None if units is None else np.asarray(units)
        if rows is not None:
            x, b = x[rows], b[rows]
            weights = None if weights is None else weights[rows]
            codes = None if codes is None else codes[rows]
            kept_units = None if kept_units is None else kept_units[rows]
        self.learner_ = fit_hazard_learner(
            self.learner, x, b, n_hazards, weights, units=kept_units, groups=codes
        )
        self.n_trained_ = int(np.sum(np.minimum(b, int(n_hazards) - 1) + 1))
        self.classes_ = getattr(self.learner_, "classes_", np.array([0.0, 1.0]))
        self.hazards_fitted_ = True
        return self

    def predict_hazards(self, covariates: FloatArray) -> FloatArray:
        """The fitted table-free learner's hazards.

        Parameters
        ----------
        covariates : array-like of shape (n, p)
            Each unit's covariates.

        Returns
        -------
        ndarray
            ``(n, K)`` hazards.
        """
        return np.asarray(self.learner_.predict_hazards(covariates))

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


def stratified_kept(keys: Any, strata: Any, share: float) -> np.ndarray:
    """The units a stratified share keeps (X130 Part D plan, sec. 2.4).

    In each stratum ``s`` of ``n_s`` units it keeps the ``floor(share * n_s)`` units with the
    smallest keys: floor rounding, declared, so no stratum is kept above its proportional count
    and the realized shares never exceed ``share``. A share's kept set lies inside every larger
    share's, as the keys do not depend on the share.

    Parameters
    ----------
    keys : array_like
        ``(U,)`` one key per unit, from the check's seed stream.
    strata : array_like
        ``(U,)`` the design stratum of each unit; one value for a fit with no design strata.
    share : float
        The share, in ``(0, 1]``.

    Returns
    -------
    ndarray of bool
        ``(U,)`` whether each unit is kept.
    """
    values = np.asarray(keys, dtype=float).reshape(-1)
    labels = np.asarray(strata).reshape(-1)
    if values.shape != labels.shape:
        raise ValueError(f"keys {values.shape} and strata {labels.shape} differ in shape")
    kept = np.zeros(values.size, dtype=bool)
    if share >= 1.0:
        kept[:] = True
        return kept
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        count = math.floor(share * members.size + 1e-12)
        if count:
            kept[members[np.argsort(values[members], kind="stable")[:count]]] = True
    return kept


def share_label(share: float) -> str:
    """``1/2`` for 0.5, ``1/4`` for 0.25, else the decimal."""
    for denominator in (2, 3, 4, 5, 8, 10):
        if abs(share * denominator - round(share * denominator)) < 1e-12:
            numerator = round(share * denominator)
            return f"{numerator}/{denominator}"
    return f"{share:g}"


def share_preflight(
    share: float,
    strata: Any,
    *,
    unit: str = "unit",
    minimum: Any = None,
) -> str | None:
    """Why a stratified share runs no refit, or ``None`` (plan sec. 1.2.7, the preflight).

    The kept counts ``floor(share * n_s)`` are a deterministic function of the share and the
    stratum sizes, so a share at which some non-empty stratum keeps no unit (or fewer than
    ``minimum[s]``, the count a stratum's positivity needs) is known before any refit.

    Parameters
    ----------
    share : float
        The share.
    strata : array_like
        The design stratum of each unit.
    unit : str
        The unit's name in the omission, such as ``"PSU"``.
    minimum : mapping or None
        A stratum label to the fewest units it must keep, else one.

    Returns
    -------
    str or None
        The omission, naming the share and the strata.
    """
    labels, sizes = np.unique(np.asarray(strata).reshape(-1), return_counts=True)
    floor = dict(minimum or {})
    short: list[str] = []
    small = 0
    for label, size in zip(labels, sizes, strict=True):
        need = int(floor.get(label.item() if hasattr(label, "item") else label, 1))
        if math.floor(share * int(size) + 1e-12) < need:
            short.append(str(label.item() if hasattr(label, "item") else label))
            small = int(size) if not small else min(small, int(size))
    if not short:
        return None
    named = ", ".join(short) if len(short) <= 6 else f"{short[0]} to {short[-1]}"
    return (
        f"share {share_label(share)} keeps too few {unit}s of a {small}-{unit} stratum "
        f"(strata {named}), so no refit runs at that share"
    )


def realized_deviation(strata: Any, share: float) -> float:
    """The largest ``|m_s / n_s - share|`` over strata under floor rounding."""
    _, sizes = np.unique(np.asarray(strata).reshape(-1), return_counts=True)
    return float(max((abs(math.floor(share * n + 1e-12) / n - share) for n in sizes), default=0.0))


def unwrap_share(learner: Any) -> Any:
    """The learner inside any number of :class:`_TrainingShare` wrappers."""
    while isinstance(learner, _TrainingShare):
        learner = learner.learner
    return learner
