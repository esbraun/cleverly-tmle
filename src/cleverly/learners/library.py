"""Concrete estimator libraries for :class:`~cleverly.learners.SuperLearner`.

Nuisance-model APIs accept estimator objects, not names. The only implicit
library is used when ``SuperLearner.library`` is omitted, and is materialized
here as three ordinary scikit-learn estimators for the target task.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LassoCV
from sklearn.metrics import get_scorer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .._typing import Learner
from ..exceptions import MethodConfigurationError
from ._fitting import Task, _nested
from ._sklearn_logistic import logistic_regression, logistic_regression_cv

__all__ = ["DoseSecondOrder", "default_library", "ratio_library"]

LibraryEntry = tuple[str, Learner]

#: ``LogisticRegressionCV(use_legacy_attributes=False)`` opts in to the 1.10 attribute layout
#: on scikit-learn 1.8 and 1.9, which otherwise warn on every fit. From 1.10 that layout is
#: the default and the keyword itself is deprecated, so it is passed only before 1.10.
_LEGACY_ATTRIBUTES: dict[str, Any] = (
    {"use_legacy_attributes": False}
    if tuple(int(part) for part in sklearn.__version__.split(".")[:2]) < (1, 10)
    else {}
)


def default_library(task: Task, *, random_state: int | None = None) -> list[LibraryEntry]:
    """Return the concrete default ensemble for one prediction task.

    Parameters
    ----------
    task : {"classification", "regression"}
        Which prediction task the candidates must suit.
    random_state : int or None
        Seed passed to every candidate that takes one.

    Returns
    -------
    list of tuple
        One ``(name, estimator)`` pair per candidate, in a fixed order.
    """
    if task not in {"classification", "regression"}:
        raise ValueError(f"task must be 'classification' or 'regression'; got {task!r}")
    boost_common: dict[str, Any] = {
        "max_iter": 200,
        "learning_rate": 0.05,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "early_stopping": False,
        "random_state": random_state,
    }
    forest_common: dict[str, Any] = {
        "n_estimators": 300,
        "min_samples_leaf": 10,
        "n_jobs": 1,
        "random_state": random_state,
    }
    # These requests belong to the generated library. A caller may build it
    # before enabling routing, then clone its members under either setting.
    with sklearn.config_context(enable_metadata_routing=True):
        scale = StandardScaler().set_fit_request(sample_weight=False)
        if task == "classification":
            scorer = get_scorer("neg_log_loss").set_score_request(sample_weight=True)
            # The scorer is copied with the model's constructor parameters. Mark
            # only this scorer so explicit user scoring choices remain theirs.
            scorer._cleverly_weighted_validation = True
            model = logistic_regression_cv(
                Cs=np.logspace(-3, 2, 8),
                cv=5,
                l1_ratios=(1.0,),
                solver="saga",
                scoring=scorer,
                max_iter=2000,
                random_state=random_state,
                **_LEGACY_ATTRIBUTES,
            )
        else:
            model = LassoCV(cv=5, max_iter=5000, random_state=random_state)
        lasso = Pipeline([("scale", scale), ("model", model.set_fit_request(sample_weight=True))])
    if task == "classification":
        return [
            ("hist_gradient_boosting", HistGradientBoostingClassifier(**boost_common)),
            ("random_forest", RandomForestClassifier(**forest_common)),
            ("lasso", lasso),
        ]
    return [
        ("hist_gradient_boosting", HistGradientBoostingRegressor(**boost_common)),
        ("random_forest", RandomForestRegressor(**forest_common)),
        ("lasso", lasso),
    ]


#: The ridge levels of the classifier ratio route's dose second-order candidates.  Two levels,
#: chosen between by the Super Learner's unit-grouped folds: an inner cross-validation would
#: split a unit's two stacked copies.
DOSE_SECOND_ORDER_C: tuple[float, ...] = (1.0, 100.0)


class DoseSecondOrder(ClassifierMixin, BaseEstimator):
    r"""A logistic regression on a dose's second-order terms and their history interactions.

    The classifier ratio route stacks the observed rows and the rows a policy assigns, and
    classifies them (:mod:`cleverly.learners.density_ratio`).  When the dose's conditional law
    is a location-scale family, the stacked label's log odds under an affine policy are a
    polynomial of degree two in the dose whose coefficients move with the history: linear in
    the dose for a shift, quadratic for a scale.  This candidate spans that form.  With
    :math:`a_j` the continuous dose columns, centred at their training mean, and :math:`h` every
    other column, its features are :math:`a_j`, :math:`a_j^2`, :math:`a_j a_k` for
    :math:`j < k`, :math:`h`, and :math:`a_j h` and :math:`a_j^2 h` for every column of
    :math:`h` other than :math:`a_j`'s own atom indicators, whose products with :math:`a_j`
    are constant multiples of the indicator.  The features are standardized and the fit is
    ridge-penalized at inverse strength ``C``.

    The classifier ratio route adds it, at each level of :data:`DOSE_SECOND_ORDER_C`, to the
    package's default library (:func:`ratio_library`).

    The features are written into one array and standardized in place, so the fitted pipeline
    ``model_`` overwrites whatever array is passed to its ``transform`` or ``predict_proba``;
    :meth:`predict_proba` hands it a fresh feature array.

    Parameters
    ----------
    dose_columns : tuple of int
        Positions of the continuous dose components in the design.
    atom_columns : tuple of tuple of int
        For each dose column, the positions of its atom indicators.  Empty by default.
    C : float
        Inverse ridge strength of the logistic regression.
    max_iter : int
        Iterations of the solver.
    """

    def __init__(
        self,
        dose_columns: tuple[int, ...] = (0,),
        atom_columns: tuple[tuple[int, ...], ...] = (),
        C: float = 100.0,
        max_iter: int = 5000,
    ) -> None:
        self.dose_columns = dose_columns
        self.atom_columns = atom_columns
        self.C = C
        self.max_iter = max_iter

    def _layout(self, x: np.ndarray) -> tuple[list[int], list[int], list[list[int]]]:
        """The dose columns, the other columns, and each dose's kept other columns."""
        dose = list(self.dose_columns)
        rest = [j for j in range(x.shape[1]) if j not in set(dose)]
        owned = [
            set(self.atom_columns[k]) if k < len(self.atom_columns) else set()
            for k in range(len(dose))
        ]
        keeps = [
            [m for m, column in enumerate(rest) if column not in owned[j]] for j in range(len(dose))
        ]
        return dose, rest, keeps

    def _parts(self, x: np.ndarray) -> Iterator[np.ndarray]:
        """The feature blocks of ``x``, in column order, one at a time."""
        dose, rest, keeps = self._layout(x)
        a = x[:, dose] - self.dose_mean_
        h = x[:, rest]
        yield a
        yield a**2
        for j in range(a.shape[1]):
            for k in range(j + 1, a.shape[1]):
                yield a[:, [j]] * a[:, [k]]
        yield h
        for j, keep in enumerate(keeps):
            if keep:
                yield a[:, [j]] * h[:, keep]
                yield a[:, [j]] ** 2 * h[:, keep]

    def _features(self, X: Any) -> np.ndarray:
        """The features of :meth:`_parts`, written block by block into one array.

        The array takes the memory order that ``np.hstack`` of the blocks would have, read from
        the blocks of the first two rows: the scaler's sums run in memory order, so the fit stays
        the same, bit for bit, as stacking the blocks.  Each product is written straight into
        its columns, with the same operands in the same order (X142 part F).
        """
        x = np.asarray(X, dtype=float)
        probe = np.hstack(list(self._parts(x[: min(x.shape[0], 2)])))
        shape = (x.shape[0], probe.shape[1])
        out = np.empty(shape, order="C") if probe.flags.c_contiguous else np.empty(shape, order="F")
        dose, rest, keeps = self._layout(x)
        d = len(dose)
        a = x[:, dose] - self.dose_mean_
        out[:, :d] = a
        np.square(a, out=out[:, d : 2 * d])
        at = 2 * d
        for j in range(d):
            for k in range(j + 1, d):
                np.multiply(a[:, [j]], a[:, [k]], out=out[:, at : at + 1])
                at += 1
        h = x[:, rest]
        out[:, at : at + h.shape[1]] = h
        at += h.shape[1]
        for j, keep in enumerate(keeps):
            if not keep:
                continue
            kept = h if len(keep) == h.shape[1] else h[:, keep]
            np.multiply(a[:, [j]], kept, out=out[:, at : at + len(keep)])
            at += len(keep)
            np.multiply(a[:, [j]] ** 2, kept, out=out[:, at : at + len(keep)])
            at += len(keep)
        if at != out.shape[1]:
            raise AssertionError(f"wrote {at} of {out.shape[1]} feature columns")
        return out

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> DoseSecondOrder:
        """Fit the logistic regression on the second-order features.

        Parameters
        ----------
        X : array-like
            ``(n, p)`` design.
        y : array-like
            ``(n,)`` binary labels.
        sample_weight : array-like or None
            Observation weights.

        Returns
        -------
        DoseSecondOrder
            The fitted classifier.
        """
        x = np.asarray(X, dtype=float)
        self.dose_mean_ = x[:, list(self.dose_columns)].mean(axis=0)
        self.model_ = Pipeline(
            [
                ("scale", StandardScaler(copy=False)),
                ("model", logistic_regression(C=self.C, max_iter=self.max_iter)),
            ]
        )
        self.model_.fit(self._features(x), np.asarray(y), model__sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities.

        Parameters
        ----------
        X : array-like
            ``(n, p)`` design.

        Returns
        -------
        ndarray
            ``(n, 2)`` probabilities of the two labels.
        """
        return np.asarray(self.model_.predict_proba(self._features(X)))


class UnitGroupedLogisticCV(ClassifierMixin, BaseEstimator):
    """The default library's lasso with its inner folds grouped by unit.

    On the classifier ratio route a unit's observed row and its policy rows are copies that
    share the history.  ``LogisticRegressionCV``'s own folds can split them when a randomized
    policy adds more than one assigned block, so the penalty would be chosen on folds that hold
    a unit's other copy.  Given ``groups``, this fit hands the lasso unit-grouped folds.

    Parameters
    ----------
    lasso : estimator
        The default library's lasso pipeline (a scaler, then ``LogisticRegressionCV``).  Any
        other classifier is fitted as given; only a final step with a ``cv`` parameter is
        handed the grouped folds, as many as its own ``cv`` names (5 when it names none) and
        at most the number of units.
    """

    def __init__(self, lasso: Any = None) -> None:
        self.lasso = lasso

    def fit(
        self, X: Any, y: Any, sample_weight: Any = None, groups: Any = None
    ) -> UnitGroupedLogisticCV:
        """Fit the lasso, on unit-grouped inner folds when ``groups`` is given.

        Parameters
        ----------
        X : array-like
            ``(n, p)`` design.
        y : array-like
            ``(n,)`` binary labels.
        sample_weight : array-like or None
            Observation weights.
        groups : array-like or None
            Unit codes; rows of one unit share an inner fold.

        Returns
        -------
        UnitGroupedLogisticCV
            The fitted classifier.
        """
        model = clone(self.lasso)
        prefix = f"{model.steps[-1][0]}__" if isinstance(model, Pipeline) else ""
        final = model.steps[-1][1] if isinstance(model, Pipeline) else model
        own = final.get_params(deep=False)
        if groups is not None and "cv" in own:
            units = np.asarray(groups)
            cv = own["cv"]
            wanted = int(cv) if isinstance(cv, (int, np.integer)) else 5
            folds = min(wanted, np.unique(units).size)
            if folds >= 2:
                splits = list(GroupKFold(n_splits=folds).split(X, y, groups=units))
                model.set_params(**{f"{prefix}cv": splits})
        params = {} if sample_weight is None else {f"{prefix}sample_weight": sample_weight}
        self.model_ = model.fit(X, y, **params)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities.

        Parameters
        ----------
        X : array-like
            ``(n, p)`` design.

        Returns
        -------
        ndarray
            ``(n, 2)`` probabilities of the two labels.
        """
        return np.asarray(self.model_.predict_proba(X))


def ratio_library(
    learner: Any,
    dose_columns: tuple[int, ...],
    atom_columns: tuple[tuple[int, ...], ...] = (),
) -> Any:
    """The classifier ratio route's learner: the package default gains the dose candidates.

    When ``learner`` is a :class:`~cleverly.learners.SuperLearner` whose ``library`` is
    ``None``, the package default, possibly inside a
    :class:`~cleverly.learners.screeners.ScreenedLearner`, the result is a clone whose library
    is :func:`default_library` with its lasso's inner folds grouped by unit
    (:class:`UnitGroupedLogisticCV`) plus one :class:`DoseSecondOrder` per level of
    :data:`DOSE_SECOND_ORDER_C`.  Its folds, clip, meta-learner and seed are kept.  Any other
    learner, and any call with no ``dose_columns``, comes back unchanged.

    Parameters
    ----------
    learner : Learner
        The resolved treatment learner.
    dose_columns : tuple of int
        Positions of the continuous dose components in the stacked design.
    atom_columns : tuple of tuple of int
        For each dose column, the positions of its atom indicators.

    Returns
    -------
    Learner
        The learner the route fits.
    """
    from .screeners import ScreenedLearner
    from .super_learner import SuperLearner

    if not dose_columns:
        return learner
    if isinstance(learner, ScreenedLearner):
        inner = ratio_library(learner.learner, dose_columns, atom_columns)
        return learner if inner is learner.learner else ScreenedLearner(inner, learner.screen)
    if not isinstance(learner, SuperLearner) or learner.library is not None:
        return learner
    task = learner.task or "classification"
    if task != "classification":
        return learner
    library = []
    for name, estimator in default_library("classification", random_state=learner.random_state):
        if name == "lasso":
            estimator = UnitGroupedLogisticCV(estimator)
        library.append((name, estimator))
    for level in DOSE_SECOND_ORDER_C:
        library.append(
            (
                f"dose_second_order_c{level:g}",
                DoseSecondOrder(tuple(dose_columns), tuple(atom_columns), C=level),
            )
        )
    out = clone(learner)
    out.library = DefaultLibrary(library)
    return out


class DefaultLibrary(list[Any]):
    """A library built from the default one, which fits like the default library.

    A :class:`~cleverly.learners.SuperLearner` whose library is ``None`` or one of these fits
    the forests and cross-validated penalties of its candidates at the thread count of an
    integer ``threads_per_fit`` (:func:`cleverly.learners._fitting.fit_learner`). A library
    the user writes, even one equal to the default, keeps every candidate's own ``n_jobs``.
    It is a list, so it compares, prints and fingerprints like one.
    """


def _validate_learner(value: Any, name: str, *, optional: bool = True) -> None:
    """Refuse non-estimator nuisance declarations, and column selection by name, at configuration
    time."""
    if value is None and optional:
        return
    if isinstance(value, str):
        raise TypeError(
            f"{name} must be an sklearn-compatible estimator object, not {value!r}; "
            "pass a model such as LinearRegression(), LogisticRegression(), or SuperLearner()"
        )
    if (
        value is None
        or not hasattr(value, "fit")
        or not (hasattr(value, "predict") or hasattr(value, "predict_proba"))
    ):
        raise TypeError(
            f"{name} must implement fit and predict or predict_proba; got {type(value).__name__}"
        )
    selector = _named_column_selector(value)
    if selector is not None:
        raise MethodConfigurationError(
            f"{name} selects columns by name or declares categorical ones ({selector}), but a "
            "learner receives an unnamed float matrix with every categorical covariate already "
            "one-hot encoded, so neither a name nor a categorical column can be matched.",
            alternative=(
                "Select columns by position and drop cat_features. On a point-treatment fit, "
                "study.data.covariate_names names the columns in order (numeric covariates "
                "first, then each categorical covariate one-hot encoded without its first sorted "
                "level); a longitudinal learner's columns are LongitudinalData.history_names(t)."
            ),
        )


def _names_columns(columns: Any) -> bool:
    """Whether a column transformer's column specification selects by name.

    A string, a ``make_column_selector`` (which reads a frame's dtypes and names), and any
    sequence or array holding a string select by name; integers, slices of integers, boolean
    masks and other callables select by position.
    """
    from sklearn.compose import make_column_selector

    if isinstance(columns, (str, make_column_selector)):
        return True
    if isinstance(columns, slice):
        return isinstance(columns.start, str) or isinstance(columns.stop, str)
    if callable(columns):
        return False
    values = np.asarray(columns, dtype=object).reshape(-1)
    return any(isinstance(item, str) for item in values)


def _named_column_selector(value: Any, depth: int = 0) -> str | None:
    """The first column selection by name or categorical declaration inside ``value``, or ``None``.

    A CatBoost learner's non-empty ``cat_features`` counts too: the float matrix a
    learner receives holds no categorical column, by name or by position. The walk enters a
    column transformer's transformers, a Super Learner's library and every learner-valued
    parameter of any other object, lists of (name, learner) pairs included (pipelines, feature
    unions, stacking and voting ensembles), to a depth of eight.
    """
    if value is None or isinstance(value, type) or depth > 8:
        return None
    transformers = getattr(value, "transformers", None)
    if isinstance(transformers, (list, tuple)):
        for entry in transformers:
            if not (isinstance(entry, tuple) and len(entry) == 3):
                continue
            label, _inner, columns = entry
            if _names_columns(columns):
                return f"transformer {label!r} of {type(value).__name__} selects {columns!r}"
    library = getattr(value, "library", None)
    inner_learners: list[Any] = []
    if isinstance(library, (list, tuple)):
        inner_learners += [item[1] if isinstance(item, tuple) else item for item in library]
    get_params = getattr(value, "get_params", None)
    if get_params is not None:
        try:
            params = dict(get_params(deep=False))
        except Exception:  # a best-effort walk never fails the configuration
            params = {}
        categorical = params.get("cat_features")
        from_catboost = type(value).__module__.split(".")[0] == "catboost"
        if from_catboost and categorical is not None and np.size(categorical) > 0:
            return f"cat_features={categorical!r} of {type(value).__name__}"
        inner_learners += [inner for _, inner in _nested(params)]
    for inner in inner_learners:
        found = _named_column_selector(inner, depth + 1)
        if found is not None:
            return found
    return None


def _resolve_library(
    library: Sequence[LibraryEntry] | Sequence[Learner] | None,
    task: Task,
    *,
    random_state: int | None = None,
) -> list[LibraryEntry]:
    """Normalize estimator objects into uniquely named library entries."""
    if isinstance(library, str):
        raise TypeError(
            "SuperLearner.library must contain sklearn-compatible estimator objects, "
            f"not preset name {library!r}"
        )
    if library is None:
        return default_library(task, random_state=random_state)

    entries: list[LibraryEntry] = []
    seen: set[str] = set()
    for item in library:
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            name, estimator = item
        else:
            estimator = item
            name = type(estimator).__name__
        _validate_learner(estimator, f"SuperLearner.library[{name!r}]", optional=False)
        candidate = name
        suffix = 2
        while candidate in seen:
            candidate = f"{name}_{suffix}"
            suffix += 1
        seen.add(candidate)
        entries.append((candidate, estimator))
    if not entries:
        raise ValueError("learner library is empty")
    return entries
