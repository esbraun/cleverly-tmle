"""The fitted fold learners a fit keeps under ``keep_learners=True``.

A fit with ``keep_learners=True`` keeps, in every draw, each fold's fitted learner of every
nuisance it estimates. ``result.fitted_learners`` holds the reported draw's, and
``result.repeats[r]`` each draw's, as a :class:`FittedLearners`: a mapping from a
:class:`LearnerKey` to a :class:`FoldFits`, which maps a fold label to the fitted learner.

Fold label ``k`` is a learner trained without fold ``k`` of the draw's split, so it predicts
fold ``k``'s rows out of fold.  Label ``(k, m)`` is trained without folds ``k`` and ``m``.  In
a fit with one fold the only label is ``0``, and label ``"all"`` is a fit on every analysis
row of a draw with two or more folds.

The package never reads a kept learner after the fit, so editing one changes nothing the
result reports.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .crossfit import Folds

__all__ = ["FittedLearners", "FoldFits", "LearnerKey"]


@dataclass(frozen=True)
class LearnerKey:
    """The nuisance a kept learner was fit for.

    Parameters
    ----------
    nuisance : str
        The name the fit's own diagnostics give the nuisance, such as ``"propensity"`` or
        ``"outcome"``.
    node : int or None, default=None
        The time node of a longitudinal nuisance.
    arm : float or None, default=None
        The treatment arm of a nuisance fit per arm.
    level : float or None, default=None
        The intermediate level of a nuisance fit per level.
    regimen : str or None, default=None
        The regimen of a nuisance fit per regimen.
    cause : str or None, default=None
        The cause label of a competing-risks regression or hazard.
    horizon : int or None, default=None
        The horizon of a nuisance fit per horizon.
    component : str or None, default=None
        The dose component of a vector treatment, ``"cells"`` for its cell classifier, the
        tuned component of a joint policy, a structural nested mean's factor, or the
        covariate a g-formula model draws.
    stratum : str or None, default=None
        The baseline stratum of a nuisance fit per stratum, such as a tuned cap's tuner.
    round : int or None, default=None
        The round of a nuisance refitted in every round of an iteration, from ``0``: the
        reduced regressions of DR-TMLE and adaptive IPTW.
    term : int or None, default=None
        The basis term of a reduced regression weighted by each term of a projection, or the
        basis curve of a two-phase fit's ``"phase_one"`` regression.
    scope : str or None, default=None
        Tells apart two fits of one nuisance on the same rows: ``"training-fold"`` for an
        outer fold's own mechanism, ``"g-formula"`` for a parametric g-formula's models,
        ``"first-pass"`` for a two-phase fit's first pass.
    """

    nuisance: str
    node: int | None = None
    arm: float | None = None
    level: float | None = None
    regimen: str | None = None
    cause: str | None = None
    horizon: int | None = None
    component: str | None = None
    stratum: str | None = None
    round: int | None = None
    term: int | None = None
    scope: str | None = None

    def __repr__(self) -> str:
        """Name the fields that are set."""
        parts = [repr(self.nuisance)] + [
            f"{item.name}={getattr(self, item.name)!r}"
            for item in fields(self)[1:]
            if getattr(self, item.name) is not None
        ]
        return f"LearnerKey({', '.join(parts)})"


class FoldFits(Mapping[Any, Any]):
    """The kept learners of one nuisance in one draw, by fold label.

    Parameters
    ----------
    fits : mapping
        Fold label to fitted learner.
    folds : Folds or None
        The draw's split.
    role : str
        The method field the learner came from, such as ``"outcome_learner"``, or the engine
        role, such as ``"tuner"``.
    """

    def __init__(self, fits: Mapping[Any, Any], folds: Folds | None, role: str) -> None:
        self._fits = dict(fits)
        self.folds = folds
        self.role = role

    def __getitem__(self, label: Any) -> Any:
        """Return the learner trained under ``label``."""
        return self._fits[label]

    def __iter__(self) -> Iterator[Any]:
        """Iterate over the fold labels."""
        return iter(self._fits)

    def __len__(self) -> int:
        """Return the number of kept learners."""
        return len(self._fits)

    def __repr__(self) -> str:
        """Name the role and the labels."""
        return f"FoldFits(role={self.role!r}, labels={list(self._fits)!r})"


class FittedLearners(Mapping[LearnerKey, FoldFits]):
    """The kept learners of one draw, by nuisance.

    A string looks up the one key with that ``nuisance``.

    Parameters
    ----------
    learners : mapping
        :class:`LearnerKey` to :class:`FoldFits`.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from sklearn.linear_model import LogisticRegression
    >>> from cleverly.estimators import TMLE
    >>> rng = np.random.default_rng(0)
    >>> w = rng.normal(size=200)
    >>> a = rng.binomial(1, 1 / (1 + np.exp(-w)))
    >>> y = rng.binomial(1, 1 / (1 + np.exp(-(w + a - 0.5))))
    >>> frame = pd.DataFrame({"W": w, "A": a, "Y": y})
    >>> result = TMLE(
    ...     outcome_learner=LogisticRegression(),
    ...     treatment_learner=LogisticRegression(),
    ...     n_folds=5,
    ...     random_state=0,
    ...     keep_learners=True,
    ... ).fit(frame, outcome="Y", treatment="A").single()
    >>> sorted(result.fitted_learners["outcome"])
    [0, 1, 2, 3, 4]
    >>> result.fitted_learners["outcome"].role
    'outcome_learner'
    >>> list(result.fitted_learners)
    [LearnerKey('propensity'), LearnerKey('outcome')]
    """

    def __init__(self, learners: Mapping[LearnerKey, FoldFits]) -> None:
        self._learners = dict(learners)

    def _key(self, key: LearnerKey | str) -> LearnerKey:
        if isinstance(key, LearnerKey):
            return key
        matching = [item for item in self._learners if item.nuisance == key]
        if len(matching) != 1:
            raise KeyError(
                f"{len(matching)} kept keys have nuisance {key!r}; pass a LearnerKey: {matching!r}"
            )
        return matching[0]

    def __getitem__(self, key: LearnerKey | str) -> FoldFits:
        """Return the kept learners of ``key``, a key or a nuisance name."""
        return self._learners[self._key(key)]

    def __contains__(self, key: object) -> bool:
        """Whether ``key`` is kept."""
        if isinstance(key, str):
            return any(item.nuisance == key for item in self._learners)
        return key in self._learners

    def __iter__(self) -> Iterator[LearnerKey]:
        """Iterate over the keys."""
        return iter(self._learners)

    def __len__(self) -> int:
        """Return the number of kept nuisances."""
        return len(self._learners)

    def __repr__(self) -> str:
        """List the keys."""
        return f"FittedLearners({list(self._learners)!r})"

    def select(self, **values: Any) -> FittedLearners:
        """The keys whose fields equal ``values``.

        Parameters
        ----------
        **values : Any
            :class:`LearnerKey` fields and their values.

        Returns
        -------
        FittedLearners
            The matching keys.
        """
        return FittedLearners(
            {
                key: fits
                for key, fits in self._learners.items()
                if all(getattr(key, name) == value for name, value in values.items())
            }
        )

    def candidates(self, key: LearnerKey | str, fold: Any) -> dict[str, Any]:
        """A kept Super Learner's refitted library members, by name.

        Parameters
        ----------
        key : LearnerKey or str
            The nuisance.
        fold : int, tuple or str
            The fold label.

        Returns
        -------
        dict
            ``{name: fitted member}``.  For a one-vs-rest multiclass ensemble,
            ``{class: {name: fitted member}}``.

        Raises
        ------
        TypeError
            When the kept learner is not a Super Learner.
        """
        from .super_learner import SuperLearner

        model = _final(self[key][fold])
        if not isinstance(model, SuperLearner):
            raise TypeError(f"the kept learner is a {type(model).__name__}, not a SuperLearner")
        if model.is_multiclass:
            return {
                level: _members(member)
                for level, member in zip(model.classes_, model.one_vs_rest_, strict=True)
            }
        return _members(model)

    def pickled_size(self) -> int:
        """The pickled size of the kept learners, in bytes, computed on call.

        A saved result is compressed and usually smaller.

        Returns
        -------
        int
            Bytes.
        """
        import cloudpickle

        return len(cloudpickle.dumps(self._learners, protocol=pickle.HIGHEST_PROTOCOL))


def _final(model: Any) -> Any:
    steps = getattr(model, "steps", None)
    return steps[-1][1] if steps else model


def _members(model: Any) -> dict[str, Any]:
    return dict(zip(model.learner_names_, model.fitted_learners_, strict=True))
