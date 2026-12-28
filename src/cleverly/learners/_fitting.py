"""Uniform fitting and prediction across heterogeneous learners.

Nuisance models can be bare scikit-learn estimators, pipelines, grid searches or
a :class:`~cleverly.learners.SuperLearner`.  Two operations need to work the same
way for all of them: passing observation weights, and getting back a conditional
*mean* (a probability for a binary target).  Both are handled here so the
estimator code never branches on learner type.
"""

from __future__ import annotations

import contextlib
import contextvars
import inspect
from collections.abc import Iterator, Sequence
from typing import Any, Literal

import numpy as np
from sklearn import get_config
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.utils.metadata_routing import MetadataRequest, process_routing

from .._typing import FloatArray, IntArray, Learner
from .._warnings import warn as _warn
from ..exceptions import CapabilityError, MethodConfigurationError, RefusalReason
from ..utils.random import note_learner_fit
from ._keeping import file_fit, inside_learner
from ._threads import get_thread_limit, thread_limit

__all__ = [
    "Task",
    "accepts_groups",
    "accepts_units",
    "clone_learner",
    "estimator_type",
    "fit_learner",
    "predict_mean",
    "predict_probabilities",
    "seed_unset",
    "supports_sample_weight",
    "ungrouped_resamplers",
]

Task = Literal["regression", "classification"]


def estimator_type(learner: Any) -> Literal["classifier", "regressor"] | None:
    """Whether a learner is a classifier or a regressor, for any scikit-learn-compatible learner.

    :func:`sklearn.base.is_classifier` reads ``__sklearn_tags__``, which only classes derived
    from :class:`sklearn.base.BaseEstimator` define; on any other learner that implements the
    estimator protocol (``fit``, ``predict`` or ``predict_proba``, ``get_params`` and
    ``set_params``) it raises. Such a learner is read from its ``_estimator_type`` attribute
    when it sets one, and otherwise as a classifier exactly when it has ``predict_proba``. A
    :class:`~sklearn.base.BaseEstimator` subclass whose tags declare neither type reads as
    neither, ``predict_proba`` or not, because a learner that serves either task (``GLM``,
    ``SuperLearner``) is one.

    Parameters
    ----------
    learner : object
        The learner.

    Returns
    -------
    str or None
        ``"classifier"``, ``"regressor"``, or ``None`` when the learner declares neither.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly.learners._fitting import estimator_type
    >>> estimator_type(LogisticRegression()), estimator_type(LinearRegression())
    ('classifier', 'regressor')
    """
    from sklearn.base import is_classifier, is_regressor

    try:
        if is_classifier(learner):
            return "classifier"
        if is_regressor(learner):
            return "regressor"
        # A tagged learner that declares neither type stays neither: cleverly's own GLM and
        # SuperLearner have predict_proba and serve either task.
        return None
    except AttributeError:
        declared = getattr(learner, "_estimator_type", None)
        if declared in ("classifier", "regressor"):
            return declared
        return "classifier" if hasattr(learner, "predict_proba") else "regressor"


def only_classifies(learner: Any) -> bool:
    """Whether ``learner`` can only fit class labels: a classifier, or an ensemble of them.

    A learner with a ``task`` attribute is read from it: ``"classification"`` only classifies,
    and any other declared task does not.  A :class:`~cleverly.learners.SuperLearner` with no
    declared task only classifies when every candidate does.  Any other learner is read with
    :func:`estimator_type`, which also reads a learner that implements the estimator protocol
    without subclassing scikit-learn's base class.

    Parameters
    ----------
    learner : object
        The learner.

    Returns
    -------
    bool
        Whether the learner only classifies.
    """
    from .super_learner import SuperLearner

    task = getattr(learner, "task", None)
    if task is not None:
        return task == "classification"
    if isinstance(learner, SuperLearner):
        members = [
            member[1] if isinstance(member, tuple) else member for member in (learner.library or ())
        ]
        return bool(members) and all(only_classifies(member) for member in members)
    return estimator_type(learner) == "classifier"


def refuse_classifier_outcome(learner: Any, family: str, *, slot: str = "outcome_learner") -> None:
    """Refuse a learner that only classifies as the regression of a non-binomial outcome.

    An outcome of another family is regressed, and the regression reads the learner's
    ``predict``.  A classifier fitted on such an outcome learns one class per distinct value,
    so ``predict`` returns a class label rather than a conditional mean, and the fit would read
    a step function as its outcome regression without a word (X156-F6).  scikit-learn's
    classifiers fail on a target with non-integer values, but not on a few-valued integer
    target or a binary outcome declared ``"gaussian"``, and a learner that takes float labels
    (CatBoost's classifier) fits one class per value whatever the values.  A
    :class:`~cleverly.learners.SuperLearner` whose every candidate is a classifier is refused
    with them (:func:`only_classifies`).  A learner that declares neither type (``GLM``, a
    ``SuperLearner`` with a regressor among its candidates) serves either task and passes.

    Parameters
    ----------
    learner : object or None
        The learner passed for the slot; ``None`` (the default library) passes.
    family : str
        The outcome family of the prepared data.
    slot : str, default="outcome_learner"
        The argument the learner was passed as, named in the refusal.

    Raises
    ------
    CapabilityError
        With reason ``invalid_declaration``, when ``learner`` only classifies.
    """
    if learner is None or family == "binomial" or not only_classifies(learner):
        return
    name = type(learner).__name__
    ensemble = getattr(learner, "task", None) is None and estimator_type(learner) != "classifier"
    raise CapabilityError(
        f"{slot}={name} "
        + ("holds only classifiers" if ensemble else "is a classifier")
        + f", but the outcome family is {family!r}, so its regression needs a conditional mean. "
        "A classifier's predict() returns a class label, one per distinct outcome value.",
        reason=RefusalReason.INVALID_DECLARATION,
        alternative=(
            (
                "Pass regressors as the ensemble's candidates, or a SuperLearner over "
                "regression learners with task='regression'. "
                if ensemble
                else f"Pass a regressor as {slot}=, such as LinearRegression() or "
                "CatBoostRegressor(). "
            )
            + "For a 0/1 outcome declared gaussian, declare its family as 'binomial' instead."
        ),
    )


def clone_learner(estimator: Learner) -> Learner:
    """Clone a learner template, naming the learner when it refuses to be cloned.

    Every fit of a user-supplied learner goes through here, so a learner that cannot be
    cloned is reported once, in one voice, for every estimator family.  Raising
    :func:`sklearn.base.clone`'s own exception instead names no cause and no remedy: the
    traceback ends in scikit-learn, several frames below the learner argument that caused
    it, and says nothing about why cleverly cloned anything.

    The refusal is deliberately *here* rather than in
    :func:`~cleverly.learners.library._validate_learner`.  Up-front validation cannot know
    whether a learner will ever be fitted -- a longitudinal ``pseudo_learner`` is unused on
    a one-node panel -- so validating there would refuse a fit that is well posed and
    succeeds today.

    Parameters
    ----------
    estimator : Learner
        The learner template to clone.

    Returns
    -------
    Learner
        An unfitted clone of ``estimator``.

    Raises
    ------
    MethodConfigurationError
        When ``estimator`` cannot be cloned.  The original exception is chained.
    """
    try:
        return clone(estimator)
    except Exception as exc:
        raise MethodConfigurationError(
            f"{type(estimator).__name__} cannot be cloned, so it cannot be used as a "
            f"nuisance learner: {exc}. cleverly treats the learner you pass as a template "
            "and clones it once per fold before fitting, so your own object is never "
            "mutated and stays reusable across folds, regimens and fits. Cloning a pipeline "
            "or an ensemble clones every step and every library member, so a nested "
            "estimator that refuses reaches this too. Pass a learner whose get_params and "
            "set_params round-trip its constructor arguments, which every scikit-learn "
            "estimator, pipeline and search does. If the learner holds state that cannot be "
            "copied, wrap it in an estimator whose __init__ only stores its arguments and "
            "builds that state in fit."
        ) from exc


def seed_unset(learner: Learner, seed: int | None) -> Learner:
    """Give every ``random_state`` of ``learner`` that is ``None`` the seed ``seed``.

    A learner whose own ``random_state`` is ``None`` and whose fit is stochastic (SAGA,
    forests, bagging, neural networks) draws from numpy's global generator, so a fit that
    carries a seed would still not be a function of its data and that seed.  Following
    scikit-learn's own meta-estimators, the enclosing seed reaches every such parameter, at
    any depth of ``get_params(deep=True)``.  An explicit seed (an integer, a ``RandomState``
    or a ``Generator``) is kept.

    Parameters
    ----------
    learner : Learner
        The learner template.  It is never mutated.
    seed : int or None
        The enclosing seed.  ``None`` is a caller asking for no seed, and leaves
        ``learner`` as it is.

    Returns
    -------
    Learner
        ``learner`` itself when nothing is unset, when ``seed`` is ``None``, or when it has no
        ``get_params``; otherwise a clone with the unset parameters set to ``seed``.

    Raises
    ------
    MethodConfigurationError
        When an unset ``random_state`` sits on ``learner`` or a nested object that has no
        working ``set_params``, so the seed cannot be given to it.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly.learners._fitting import seed_unset
    >>> seed_unset(LogisticRegression(solver="saga"), 3).random_state
    3
    >>> seed_unset(LogisticRegression(random_state=7), 3).random_state
    7
    >>> model = LinearRegression()
    >>> seed_unset(model, 3) is model
    True
    """
    if seed is None:
        return learner
    get_params = getattr(learner, "get_params", None)
    if not callable(get_params):
        return learner
    unset = [
        name
        for name, value in get_params(deep=True).items()
        if (name == "random_state" or name.endswith("__random_state")) and value is None
    ]
    if not unset:
        return learner
    refusal = MethodConfigurationError(
        f"{type(learner).__name__} cannot take the fit's seed for its unset parameters "
        f"{sorted(unset)}: it, or the nested object holding one of them, has no working "
        "set_params, and its fit would draw from numpy's global generator. Give those "
        "parameters a seed of your own, or pass a learner whose get_params and set_params "
        "round-trip its constructor arguments, which every scikit-learn estimator, pipeline "
        "and search does."
    )
    if callable(getattr(learner, "set_params", None)):
        seeded = clone_learner(learner)
        try:
            seeded.set_params(**dict.fromkeys(unset, seed))
        except (AttributeError, TypeError, ValueError) as exc:
            raise refusal from exc
        return seeded
    if unset != ["random_state"]:
        raise refusal
    # What sklearn.base.clone already relies on for an object with get_params alone.
    return type(learner)(**{**get_params(deep=False), "random_state": seed})


class FitRoutingError(MethodConfigurationError):
    """A pipeline cannot deliver the requested metadata to a learner."""


_WARN_UNWEIGHTED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "cleverly_warn_unweighted", default=True
)


def _final_estimator(estimator: Learner) -> tuple[Learner, str | None]:
    """Return the terminal learner and the full path to its fit keywords."""
    from .screeners import ScreenedLearner

    names = []
    if isinstance(estimator, ScreenedLearner):
        names.append("model")
        estimator = estimator.learner
    seen = set()
    while isinstance(estimator, Pipeline):
        if id(estimator) in seen or not estimator.steps:
            raise FitRoutingError("A learner pipeline needs a nonrecursive final step.")
        seen.add(id(estimator))
        try:
            name, estimator = estimator.steps[-1]
        except (TypeError, ValueError) as exc:
            raise FitRoutingError("Expected a named final learner step.") from exc
        if not isinstance(name, str):
            raise FitRoutingError("Expected a named final learner step.")
        names.append(name)
    return estimator, "__".join(names) if names else None


def _names_keyword(estimator: Learner, key: str, *, variadic: bool = False) -> bool:
    target, _ = _final_estimator(estimator)
    try:
        fit = getattr(target, "fit", None)
        if not callable(fit):
            return False
        params = inspect.signature(fit).parameters
    except (TypeError, ValueError):
        return False
    if key in params:
        return params[key].kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ) or (variadic and params[key].kind is inspect.Parameter.VAR_KEYWORD)
    return variadic and any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


def _fit_requests(router: Any) -> Any:
    """A consumer's own requests, excluding those of its scorer or splitter."""
    if isinstance(router, MetadataRequest):
        return router.fit
    own = dict(router).get("$self_request")
    return None if own is None else own.router.fit


def _check_pipeline(
    pipeline: Pipeline,
    method: str,
    params: dict[str, Any],
    path: str,
    key: str,
    terminal: bool,
) -> None:
    # Trace one source at a time. Routed names may differ after alias resolution.
    routed = process_routing(pipeline, method, **params)
    preceding = False
    for index, (name, step) in enumerate(pipeline.steps):
        if step is None or step == "passthrough":
            continue
        final = terminal and index == len(pipeline.steps) - 1
        calls = routed[name]
        if final:
            if key not in calls.fit:
                raise ValueError(f"Step {name} does not receive {key}.")
            if not isinstance(step, Pipeline):
                requests = _fit_requests(dict(pipeline.get_metadata_routing())[name].router)
                if requests is None or requests.requests.get(key) is not True:
                    raise ValueError(f"Step {name} does not request {key} for its own fit.")
        for callee, arguments in calls.items():
            if not arguments:
                continue
            if (
                preceding
                and pipeline.transform_input
                and any(arg in pipeline.transform_input for arg in arguments)
            ):
                raise FitRoutingError(
                    f"Pipeline {path or '<root>'} would transform {key} before step {name}. "
                    "Remove it from transform_input."
                )
            if isinstance(step, Pipeline):
                _check_pipeline(
                    step,
                    callee,
                    arguments,
                    f"{path}__{name}" if path else name,
                    key,
                    final and callee == "fit",
                )
        preceding = True


# Pipeline.fit permits its own default without routing. When the default names
# validation data, it also permits an empty collection to disable transformation.
_DEFAULT_TRANSFORM_INPUT = Pipeline([]).transform_input


def _check_transform_input(pipeline: Pipeline) -> None:
    """Mirror Pipeline.fit's routing-off check before fitting any earlier step."""
    configured = pipeline.transform_input
    if (
        configured is not None
        and configured != _DEFAULT_TRANSFORM_INPUT
        and (configured or _DEFAULT_TRANSFORM_INPUT is None)
    ):
        raise FitRoutingError(
            "The `transform_input` parameter can only be set if metadata routing is enabled."
        )
    for _, step in pipeline.steps:
        if isinstance(step, Pipeline):
            _check_transform_input(step)


def validate_fit_route(
    estimator: Learner, *, sample_weight: bool, groups: bool, units: bool = False
) -> None:
    """Check the fit arguments a learner would receive without fitting or screening."""
    from .screeners import ScreenedLearner, _ScreenPipeline

    if isinstance(estimator, ScreenedLearner):
        # The mask has no metadata requests and its support is fold-dependent.
        estimator = _ScreenPipeline([("model", estimator.learner)])
    if not isinstance(estimator, Pipeline):
        return
    leaf, path = _final_estimator(estimator)
    if not callable(getattr(leaf, "fit", None)):
        raise FitRoutingError(f"Pipeline final step {path} must be a learner with fit.")
    if not get_config()["enable_metadata_routing"]:
        _check_transform_input(estimator)
        return
    for key, offered in (
        ("sample_weight", sample_weight and supports_sample_weight(leaf)),
        ("groups", groups and accepts_groups(leaf)),
        ("units", units and accepts_units(leaf)),
    ):
        if not offered:
            continue
        try:
            _check_pipeline(estimator, "fit", {key: object()}, "", key, True)
        except FitRoutingError:
            raise
        except (TypeError, ValueError, AttributeError, KeyError) as exc:
            raise FitRoutingError(
                f"Cannot route {key} to the final fit at {path}. Request {key}=True on "
                "the final learner and explicitly accept or decline it on other consumers. "
                f"{exc}"
            ) from exc


def supports_sample_weight(estimator: Learner) -> bool:
    """Whether ``estimator.fit`` (or its pipeline's final step) takes weights."""
    return _names_keyword(estimator, "sample_weight", variadic=True)


def names_sample_weight(estimator: Learner) -> bool:
    """Whether ``estimator.fit`` (or its pipeline's final step) names ``sample_weight``.

    Stricter than :func:`supports_sample_weight`: a ``fit(**kwargs)`` may drop the weights,
    which is harmless where they only buy efficiency and wrong where they carry the targets.
    """
    return _names_keyword(estimator, "sample_weight")


def accepts_groups(estimator: Learner) -> bool:
    """Whether ``estimator.fit`` (or its pipeline's final step) takes cluster codes.

    Unlike :func:`supports_sample_weight` this does **not** count a ``**kwargs`` fit as
    accepting them.  Weights may safely be offered to a learner that swallows unknown
    keywords -- the worst case is that they are ignored, and the caller is warned.
    Cluster codes are different: a learner that appears to take them but discards them
    would report inner folds that look cluster-respecting and are not, which is the
    failure this routing exists to prevent.  So ``groups`` travels only to a learner
    that names it.
    """
    return _names_keyword(estimator, "groups")


def accepts_units(estimator: Learner) -> bool:
    """Whether ``estimator.fit`` (or its pipeline's final step) names ``units``.

    ``units`` is the data unit (row of the data, or cluster code where groups are absent) that
    each training record belongs to. A density or ratio fit trains on several records per
    unit, and only a learner that names ``units`` receives them: the training-share wrapper
    of the learner checks, which draws whole units. As for ``groups``, a ``**kwargs`` fit does
    not count.
    """
    return _names_keyword(estimator, "units")


#: The rows above which a ``HistGradientBoosting*`` learner with ``early_stopping="auto"``
#: holds out a validation split (scikit-learn's own threshold).
_AUTO_EARLY_STOPPING_ROWS = 10_000

#: How deep :func:`ungrouped_resamplers` reads into nested learners.
_MAX_DEPTH = 8


def _own_resampling(learner: Any, params: dict[str, Any], n_rows: int) -> str | None:
    """How ``learner`` splits its training rows itself, or ``None`` if it does not.

    A ``cv`` parameter (any value: ``None`` is scikit-learn's 5-fold default), a grid or
    randomized search, or a validation split held out for early stopping.
    """
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

    if isinstance(learner, (GridSearchCV, RandomizedSearchCV)):
        return "searches its parameters on internal folds"
    if "cv" in params:
        return "cross-validates internally"
    stopping = params.get("early_stopping")
    if stopping is True or (
        stopping == "auto"
        and type(learner).__name__.startswith("HistGradientBoosting")
        and n_rows > _AUTO_EARLY_STOPPING_ROWS
    ):
        return "holds out a validation split to stop early"
    # GradientBoosting* has no early_stopping switch: n_iter_no_change turns the split on.
    if (
        params.get("n_iter_no_change") is not None
        and "validation_fraction" in params
        and "early_stopping" not in params
    ):
        return "holds out a validation split to stop early"
    return None


def _nested(params: dict[str, Any]) -> list[tuple[str, Any]]:
    """The learner-valued parameters of a wrapper, by name, including (name, learner) lists."""
    out: list[tuple[str, Any]] = []
    for name, value in params.items():
        if isinstance(value, dict):
            value = list(value.values())
        values = value if isinstance(value, (list, tuple)) else [value]
        for item in values:
            # (name, learner) and ColumnTransformer's (name, learner, columns).
            if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[0], str):
                item = item[1]
            if hasattr(item, "fit") and not isinstance(item, type):
                out.append((name, item))
    return out


def ungrouped_resamplers(learner: Learner, *, n_rows: int = 0, receives: bool = True) -> list[str]:
    """Each place inside ``learner`` that resamples internally and does not get the groups.

    :func:`fit_learner` hands ``groups`` to a learner whose ``fit`` names it
    (:func:`accepts_groups`), and only to a pipeline's final step.  A learner that names
    ``groups`` is trusted to use them, and what it holds is not read, except a Super
    Learner's, whose fit is known.  The walk enters a pipeline's steps, a
    :class:`~cleverly.learners.SuperLearner`'s ``library`` and ``meta_learner`` (which its
    ``get_params(deep=True)`` does not list), a screened learner, and every learner-valued
    parameter of any other wrapper, to a depth of eight.  A Super Learner fits each candidate
    through :func:`fit_learner`, so a candidate receives the groups only when its own ``fit``
    names them.  The package default library (``library=None``) is not read: its own
    candidates are the library's construction.

    A place is reported when its learner resamples (a ``cv`` parameter, a grid or randomized
    search, an early-stopping validation split, or a Super Learner's own folds) and the
    groups do not reach it, or when it is opaque: it has no ``get_params`` and its ``fit``
    does not name ``groups``, so its contents cannot be read.

    Parameters
    ----------
    learner : Learner
        The learner :func:`fit_learner` is about to fit with ``groups``.
    n_rows : int
        The rows of the fit, which decide ``early_stopping="auto"``.
    receives : bool
        Whether the groups reach ``learner``'s ``fit`` at all.

    Returns
    -------
    list of str
        One sentence fragment per place, naming the learner and the path to it.
    """
    from .screeners import ScreenedLearner
    from .super_learner import SuperLearner

    found: list[str] = []

    def walk(model: Any, path: str, reaches: bool, depth: int) -> None:
        if model is None or depth > _MAX_DEPTH:
            return
        name = type(model).__name__
        where = name if not path else f"{name} ({path})"
        takes = reaches and accepts_groups(model)
        if isinstance(model, Pipeline):
            for step_name, step in model.steps[:-1]:
                walk(step, f"step {step_name!r} of {path or 'the pipeline'}", False, depth + 1)
            step_name, step = model.steps[-1]
            walk(step, f"step {step_name!r} of {path or 'the pipeline'}", reaches, depth + 1)
            return
        if isinstance(model, ScreenedLearner):
            walk(model.learner, path, reaches, depth + 1)
            return
        if isinstance(model, SuperLearner):
            if not takes:
                found.append(f"{where} splits its own folds")
            if isinstance(model.library, (list, tuple)):
                for item in model.library:
                    candidate = item[1] if isinstance(item, tuple) else item
                    label = item[0] if isinstance(item, tuple) else type(candidate).__name__
                    walk(candidate, f"candidate {label!r} of a Super Learner", takes, depth + 1)
            walk(model.meta_learner, "meta-learner of a Super Learner", False, depth + 1)
            return
        get_params = getattr(model, "get_params", None)
        if get_params is None:
            if hasattr(model, "fit") and not takes:
                found.append(f"{where} cannot be read and its fit does not name groups")
            return
        try:
            params = dict(get_params(deep=False))
        except (TypeError, AttributeError, NotImplementedError):  # pragma: no cover
            return
        if takes:
            # A learner whose fit names groups is trusted to use them, inside it too.
            return
        how = _own_resampling(model, params, n_rows)
        if how is not None:
            found.append(f"{where} {how}")
        for param, inner in _nested(params):
            walk(inner, f"{param} of {name}", False, depth + 1)

    walk(learner, "", receives, 0)
    return found


def _fitted_super_learners(model: Any, depth: int = 0) -> list[Any]:
    """Every fitted :class:`~cleverly.learners.SuperLearner` reachable from a fitted ``model``.

    The walk reads a pipeline's steps, a Super Learner's fitted candidates and one-vs-rest
    members, and the estimator-valued attributes (also inside lists, tuples and dicts) of any
    other wrapper, to a depth of eight.  A wrapper's unfitted template carries no fitted state
    and is left out.
    """
    from sklearn.base import BaseEstimator

    from .super_learner import SuperLearner

    if depth > _MAX_DEPTH:
        return []
    if isinstance(model, SuperLearner):
        found = [model] if hasattr(model, "task_") else []
        inner = [*getattr(model, "fitted_learners_", []), *getattr(model, "one_vs_rest_", [])]
        for member in inner:
            found.extend(_fitted_super_learners(member, depth + 1))
        return found
    if isinstance(model, Pipeline):
        return [sl for _, step in model.steps for sl in _fitted_super_learners(step, depth + 1)]
    if not isinstance(model, BaseEstimator):
        return []
    found = []
    for value in vars(model).values():
        if isinstance(value, dict):
            value = list(value.values())
        values = value if isinstance(value, (list, tuple)) else [value]
        for item in values:
            if isinstance(item, BaseEstimator):
                found.extend(_fitted_super_learners(item, depth + 1))
    return found


def _warn_ungrouped(message: str) -> None:
    """Warn with :class:`~cleverly.exceptions.UngroupedResamplingWarning`, at the fit's caller."""
    from ..exceptions import UngroupedResamplingWarning

    _warn(message, UngroupedResamplingWarning, stacklevel=3)


@contextlib.contextmanager
def _following(model: Learner, follow: bool) -> Iterator[None]:
    """Fit ``model``'s ``n_jobs`` at the thread setting, and restore its own values after."""
    limit = get_thread_limit() if follow else None
    own = (
        {}
        if limit is None or not hasattr(model, "get_params")
        else {
            key: value
            for key, value in model.get_params(deep=True).items()
            if key == "n_jobs" or key.endswith("__n_jobs")
        }
    )
    if own:
        model.set_params(**dict.fromkeys(own, limit))
    try:
        yield
    finally:
        if own:
            model.set_params(**own)


#: Set by :func:`readonly_input`: :func:`owned` passes a read-only array through.
_READONLY_INPUT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "cleverly_readonly_input", default=False
)


@contextlib.contextmanager
def readonly_input() -> Iterator[None]:
    """Hand a read-only input to the learner as it is, inside this block.

    The stacked node predictions (:func:`cleverly.estimators._nuisance._stacked_predictions`)
    keep a block's covariates in their chunk from one call to the next, so they pass the chunk
    read-only and catch a learner that writes to it themselves; a copy here would write the
    whole chunk again on every call, once per candidate of a ``SuperLearner``.  The setting is
    a context variable, so it reaches nested :func:`predict_mean` and
    :func:`predict_probabilities` calls in this thread, and not a joblib worker, whose
    :func:`owned` copies as before.
    """
    token = _READONLY_INPUT.set(True)
    try:
        yield
    finally:
        _READONLY_INPUT.reset(token)


def owned(x: Any) -> Any:
    """``x``, or a copy of it when it is a read-only array, for a learner to read.

    A learner may write to its input (centring or scaling ``X`` in place). The arrays of a data
    container are read-only, and so is a design shared inside a fit
    (:meth:`~cleverly.longitudinal.data.LongitudinalData.covariate_history`), so a learner
    gets a copy of a read-only array that lasts the call.  The copy keeps the array's memory
    order (``order="K"``), on which a learner's last bits can depend.
    A writable array passes through unchanged, and so does a read-only one inside
    :func:`readonly_input`, whose caller answers for a learner that writes to it.
    """
    if isinstance(x, np.ndarray) and not x.flags.writeable and not _READONLY_INPUT.get():
        return np.array(x, copy=True, order="K")
    return x


def fit_learner(
    estimator: Learner,
    x: FloatArray,
    y: FloatArray,
    sample_weight: FloatArray | None = None,
    *,
    groups: IntArray | None = None,
    units: IntArray | None = None,
    copy: bool = True,
    warn_unweighted: bool = True,
    check_groups: bool = True,
    follow_threads: bool = False,
) -> Learner:
    """Fit ``estimator``, routing weights and cluster codes to wherever they belong.

    Returns a *fitted clone* by default so a learner passed by the user is never
    mutated and can be reused across folds.  A learner that cannot accept weights
    is fitted without them and warns once per call, rather than silently
    discarding a weighting scheme the user asked for.

    ``groups`` reaches any learner whose ``fit`` names it -- a
    :class:`~cleverly.learners.SuperLearner`, whose inner folds must keep a cluster
    intact, but also a wrapped search whose own cross-validation should respect the
    same structure.  It is dropped for a learner that has no use for it.  With ``groups``,
    a learner that resamples internally where the groups do not reach warns
    (:func:`ungrouped_resamplers`), and so does a fitted Super Learner inside a wrapper that
    hid the groups from it; a :class:`~cleverly.learners.SuperLearner` passes
    ``check_groups=False`` for its candidates, which the walk from the outer fit has read.

    ``units`` is the data unit of each training record. It reaches only a learner whose
    ``fit`` names it (:func:`accepts_units`), a pipeline's final step included, and is dropped
    for every other learner, so a fit that passes it is unchanged unless such a learner sits
    in the pipeline.

    ``follow_threads`` marks a candidate of the default library (a
    :class:`~cleverly.learners.SuperLearner` passes it): under an integer thread setting
    (:func:`~cleverly.learners.get_thread_limit`), each ``n_jobs`` inside it (the forests' and
    the cross-validated penalties') takes that count for the fit and gets its own value back
    before anything predicts, since a forest that predicts on several threads sums its trees
    in completion order. Fitting at any ``n_jobs`` gives the same model.
    """
    note_learner_fit()
    checked = groups is not None and check_groups
    places = ungrouped_resamplers(estimator, n_rows=int(np.shape(x)[0])) if checked else []
    if places:
        _warn_ungrouped(
            "the fit splits by unit or cluster, but these parts of "
            f"{type(estimator).__name__} resample internally without the groups, so their "
            f"inner folds split a cluster: {'; '.join(places)}. Use a fixed penalty or "
            "cleverly's SuperLearner, whose folds take the groups."
        )
    model = clone_learner(estimator) if copy else estimator
    validate_fit_route(
        model,
        sample_weight=sample_weight is not None,
        groups=groups is not None,
        units=units is not None,
    )
    _, step_name = _final_estimator(model)
    params: dict[str, Any] = {}

    if groups is not None and accepts_groups(model):
        params["groups"] = np.asarray(groups)
    if units is not None and accepts_units(model):
        params["units"] = np.asarray(units)

    if sample_weight is not None:
        if supports_sample_weight(model):
            weights = np.asarray(sample_weight, dtype=float)
            params["sample_weight"] = weights
        elif warn_unweighted:
            _warn(
                f"{type(model).__name__} does not accept sample_weight; fitting it unweighted. "
                "Observation weights will still be applied in the targeting step, but the "
                "nuisance fit ignores them.",
                UserWarning,
                stacklevel=2,
            )

    if step_name is not None and not get_config()["enable_metadata_routing"]:
        params = {f"{step_name}__{key}": value for key, value in params.items()}
    with thread_limit(), inside_learner(), _following(model, follow_threads):
        token = _WARN_UNWEIGHTED.set(warn_unweighted)
        try:
            model.fit(owned(x), y, **params)
        finally:
            _WARN_UNWEIGHTED.reset(token)
    file_fit(model)
    # A wrapper can hold a Super Learner the walk cannot see (an attribute set outside its
    # constructor) and hide the groups from it: the fitted ensemble records that.
    if (
        checked
        and not places
        and any(not getattr(sl, "grouped_", False) for sl in _fitted_super_learners(model))
    ):
        _warn_ungrouped(
            "the fit splits by unit or cluster, but a Super Learner inside "
            f"{type(model).__name__} was fitted without the groups, so its inner folds "
            "split a cluster. Pass a learner whose fit names `groups` and forwards them "
            "(a `*args, **kwargs` wrapper hides them)."
        )
    return model


def predict_mean(estimator: Learner, x: FloatArray, task: Task) -> FloatArray:
    """Predicted conditional mean of the target at ``x``.

    For ``task="classification"`` this is ``P(y = 1 | x)``, read off
    ``predict_proba`` with the class ordering resolved explicitly.  A model fit on
    a degenerate fold (a single observed class) returns that class as a constant
    instead of raising, which keeps a cross-fit from failing outright on rare
    outcomes.
    """
    matrix = owned(np.asarray(x, dtype=float))
    if task == "regression":
        with thread_limit():
            return np.asarray(estimator.predict(matrix), dtype=float).reshape(-1)

    if hasattr(estimator, "predict_proba"):
        with thread_limit():
            proba = np.asarray(estimator.predict_proba(matrix), dtype=float)
        classes = np.asarray(getattr(estimator, "classes_", [0, 1]), dtype=float).reshape(-1)
        if proba.ndim == 1:  # pragma: no cover - non-standard estimator
            return proba.reshape(-1)
        if proba.shape[1] == 1:
            constant = 1.0 if classes.size and classes[0] == 1.0 else 0.0
            return np.full(matrix.shape[0], constant, dtype=float)
        positive = np.flatnonzero(classes == 1.0)
        column = int(positive[0]) if positive.size else proba.shape[1] - 1
        return np.asarray(proba[:, column], dtype=float)

    if hasattr(estimator, "decision_function"):  # pragma: no cover - margin-only models
        from ..utils.bounds import expit

        with thread_limit():
            margin = np.asarray(estimator.decision_function(matrix), dtype=float).reshape(-1)
        return expit(margin)

    with thread_limit():
        return np.asarray(estimator.predict(matrix), dtype=float).reshape(-1)


def predict_probabilities(
    estimator: Learner, x: FloatArray, classes: Sequence[float]
) -> FloatArray:
    """``P(y = c | x)`` for each ``c`` in ``classes``, as an ``(n, K)`` array.

    The multi-class counterpart of :func:`predict_mean`, used for the treatment
    mechanism of a ``K``-armed treatment.  Columns follow ``classes``, not the
    estimator's own ``classes_`` ordering: a learner fit on a fold that happened to
    see the arms in a different order, or not to see one at all, must still line up
    with the arm whose clever-covariate column it will divide.

    **Two arms coded 0 and 1 delegate to :func:`predict_mean` and take the
    complement.**  That is not an optimisation, it is what keeps a binary fit
    bit-for-bit unchanged: the
    clever covariate has always been built from ``g1`` and ``1 - g1``, and reading
    ``predict_proba``'s own zero column instead would differ in the last bit and move
    every influence curve with it.  Any other two classes, such as the two atoms of a
    dose density or two levels of a categorical covariate seen on the fit rows, are read
    from ``classes_`` like more arms are: :func:`predict_mean` reads the class equal to
    1, which is the first of the classes ``(1, 2)``, not the second.

    A degenerate fold -- one whose training rows held a single arm -- yields ``1`` for
    that arm and ``0`` for the others, so the row still sums to one and the missing
    arm's clever covariate is the one that blows up, which is the honest signal.  It is
    not silently rescaled into something plausible.

    One caller refuses *before* reaching that signal rather than after.
    :func:`~cleverly.longitudinal.sequential._check_categorical_fold_support` rejects a
    longitudinal mechanism whose training fold is missing a level, at three arms or more,
    because there the blow-up surfaces as a reciprocal of zero inside a cumulative product
    several nodes away from the node that caused it, and the node's own label is the
    useful thing to say.  At two arms it does not, so a binary fit still gets the fallback
    described above.
    """
    wanted = np.asarray(classes, dtype=float).reshape(-1)
    if wanted.size < 2:
        raise ValueError(f"need at least two classes to predict over; got {wanted.tolist()}")

    if wanted.size == 2 and wanted[0] == 0.0 and wanted[1] == 1.0:
        positive = predict_mean(estimator, x, "classification")
        return np.column_stack([1.0 - positive, positive])

    matrix = owned(np.asarray(x, dtype=float))
    if not hasattr(estimator, "predict_proba"):
        raise TypeError(
            f"{type(estimator).__name__} has no predict_proba, so it cannot model a "
            f"treatment with {wanted.size} arms. A multi-arm treatment mechanism is a "
            "conditional probability over the arms, not a single margin; supply a "
            "multiclass classifier (most scikit-learn classifiers qualify) or the "
            "built-in SuperLearner."
        )

    with thread_limit():
        proba = np.asarray(estimator.predict_proba(matrix), dtype=float)
    if proba.ndim == 1:  # pragma: no cover - non-standard estimator
        proba = proba.reshape(-1, 1)
    fitted = np.asarray(getattr(estimator, "classes_", wanted), dtype=float).reshape(-1)

    out = np.zeros((matrix.shape[0], wanted.size), dtype=float)
    for column, level in enumerate(wanted):
        match = np.flatnonzero(fitted == level)
        if match.size and int(match[0]) < proba.shape[1]:
            out[:, column] = proba[:, int(match[0])]
    return out


def infer_task(y: FloatArray) -> Task:
    """``"classification"`` for a 0/1 target, ``"regression"`` otherwise."""
    values = np.asarray(y, dtype=float)
    unique = np.unique(values[np.isfinite(values)])
    if unique.size <= 2 and np.all(np.isin(unique, (0.0, 1.0))):
        return "classification"
    return "regression"


def as_target(y: FloatArray, task: Task) -> Any:
    """Coerce the target to the dtype the task expects."""
    values = np.asarray(y, dtype=float).reshape(-1)
    if task == "classification":
        return values.astype(int)
    return values
