"""The filing machinery behind ``keep_learners=True``.

A fit that keeps its learners opens one store at its outermost estimator ``fit``
(:func:`keeping`), and one draw frame per cross-fitting draw (:func:`draw`).  Inside a draw,
each nuisance call site names its nuisance with :func:`kept_as`, each fold loop names the
fold with :func:`held_out` (or :func:`in_sample` for a fit on every row), and
:func:`~cleverly.learners._fitting.fit_learner` files the fitted model with :func:`file_fit`.
:func:`~cleverly.utils.parallel.map_parallel` hands the frame to each task through
:func:`run_in_frame` and merges the filed learners back in task order, so the store is the
same at any ``n_jobs`` and under any joblib backend.

With no store, every function here reads one :class:`~contextvars.ContextVar` and returns,
so a default fit makes no check and files nothing.  The arguments a call site passes, such
as a stratum's label, are still evaluated; each is cheap and draws nothing.

Under a store a fit either files under a unique key and fold label or raises
:class:`KeepingError`, a defect in the package and not a refusal: a fit with no key, a fit
with no label, two fits under one key and label, an unrecognized split, and an estimator
``fit`` nested in a store without :func:`engine_fit` or :func:`not_kept`.

Nested fits follow one rule.  Only the outermost estimator ``fit`` opens a store.  An engine
fit whose nuisances are the outer estimator's runs under :func:`engine_fit` and writes into
the outer draw; a refit, replicate, copy or model-selection fit runs under :func:`not_kept`
and keeps nothing; a fit inside a learner's own ``fit`` keeps nothing.
"""

from __future__ import annotations

import functools
import os
import pickle
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import IO, TYPE_CHECKING, Any, Literal, TypeVar

import numpy as np

if TYPE_CHECKING:
    from .crossfit import Folds
    from .kept import FittedLearners

T = TypeVar("T")

Mode = Literal["keep", "inside", "not_kept"]
Label = tuple[int, ...] | Literal["all"]

#: The key fields a frame can set, in :class:`~cleverly.learners.kept.LearnerKey` order.
KEY_FIELDS = (
    "nuisance",
    "node",
    "arm",
    "level",
    "regimen",
    "cause",
    "horizon",
    "component",
    "stratum",
    "round",
    "term",
    "scope",
)
_FIELDS = frozenset((*KEY_FIELDS, "role"))

PICKLING_REFUSAL = (
    "`keep_learners=True` returns each fold's fitted learner from its worker process, and "
    "the fitted {cls} cannot be pickled: {exc}. Fit with `n_jobs=1`, or without "
    "`keep_learners`."
)


CTMLE_REFUSAL = (
    "`keep_learners=True` is not available on CTMLE: its collaborative search fits a "
    "treatment mechanism per candidate covariate set on selection splits of its own, which "
    "the kept keys and fold labels cannot name. Fit without `keep_learners`; "
    "`result.ctmle_selection` records the candidate the search chose, and the selected "
    "mechanism is fit on the analysis sample."
)

CONTINUOUS_REFUSAL = (
    "{cls} fits its nuisances in the continuous-time survival engine, which does not keep "
    "fold learners yet. Fit without `keep_learners`."
)


LATER_RELEASE_REFUSAL = (
    "keep_learners is not yet available for {cls}; it ships in a later release. Fit without "
    "`keep_learners`."
)


def refuse_keeping(text: str) -> None:
    """Refuse ``keep_learners=True`` on a composition that cannot keep its learners.

    Parameters
    ----------
    text : str
        The refusal.

    Raises
    ------
    MethodConfigurationError
        Always.
    """
    from ..exceptions import MethodConfigurationError, RefusalReason

    raise MethodConfigurationError(
        text,
        reason=RefusalReason.IMPLEMENTATION_GAP,
        alternative="Fit without keep_learners.",
        roadmap="X94",
    )


class KeepingError(RuntimeError):
    """A fit under ``keep_learners=True`` that cannot be filed: a defect in cleverly."""


#: Stores opened in this process, for the tests that check a refit opens none.
stores_opened = 0


@dataclass
class _Draw:
    """The learners filed in one draw, by key and fold label.

    ``learners`` is created with the draw and refreshed in place each time a block of the
    draw closes, so a nuisance container that holds it before the targeting step's fits
    still holds every fit of the draw afterwards.
    """

    folds: Folds | None
    entries: dict[tuple[Any, Any], tuple[str, Any]] = field(default_factory=dict)
    learners: FittedLearners | None = None
    rounds: dict[str, int] = field(default_factory=dict)


@dataclass
class Store:
    """The kept learners of one outermost fit, one :class:`_Draw` per draw."""

    owner: int
    draws: list[_Draw] = field(default_factory=list)


@dataclass(frozen=True)
class Frame:
    """The keeping state in scope.  Picklable without its store and sink.

    ``sink`` is the dict a filing goes to: the draw's entries in the parent, a local
    collector in a task.  ``pid`` is the process of the :func:`map_parallel` caller that
    handed the frame on, so a task knows whether its learners cross a process boundary.
    """

    mode: Mode
    owner: int | None = None
    store: Store | None = None
    sink: dict[tuple[Any, Any], tuple[str, Any]] | None = None
    folds: Folds | None = None
    fields: tuple[tuple[str, Any], ...] = ()
    label: Label = ()
    engine: str | None = None
    pid: int | None = None
    reason: str | None = None


_FRAME: ContextVar[Frame | None] = ContextVar("cleverly_keeping", default=None)


def active() -> bool:
    """Whether a fit in scope is keeping its learners.

    Returns
    -------
    bool
        ``True`` inside a keeping draw.
    """
    frame = _FRAME.get()
    return frame is not None and frame.mode == "keep"


@contextmanager
def _entered(frame: Frame) -> Iterator[Frame]:
    token = _FRAME.set(frame)
    try:
        yield frame
    finally:
        _FRAME.reset(token)


# ------------------------------------------------------------------------- the store


@contextmanager
def keeping(owner: object, keep: bool) -> Iterator[Store | None]:
    """Open the store of an outermost estimator ``fit``, or pass through a nested one.

    Parameters
    ----------
    owner : object
        The estimator whose ``fit`` this is.
    keep : bool
        Its ``keep_learners``.

    Yields
    ------
    Store or None
        The store the fit files into, or ``None`` when it keeps nothing.

    Raises
    ------
    KeepingError
        For an estimator ``fit`` nested in a keeping fit without :func:`engine_fit` or
        :func:`not_kept`.
    """
    global stores_opened
    frame = _FRAME.get()
    if frame is None:
        if not keep:
            yield None
            return
        store = Store(owner=id(owner))
        stores_opened += 1
        with _entered(Frame(mode="keep", owner=id(owner), store=store)):
            yield store
        return
    if frame.mode != "keep" or frame.owner == id(owner):
        yield frame.store
        return
    if frame.engine is not None:
        with _entered(replace(frame, owner=id(owner), engine=None)):
            yield frame.store
        return
    raise KeepingError(
        f"{type(owner).__name__}.fit ran inside a fit that keeps its learners, without "
        "engine_fit or not_kept: this is a defect in cleverly"
    )


def keeps_learners(method: Callable[..., T]) -> Callable[..., T]:
    """Run an estimator's public ``fit`` under :func:`keeping` of its ``keep_learners``.

    Parameters
    ----------
    method : callable
        The ``fit`` method.

    Returns
    -------
    callable
        The wrapped method.  At the default, with no store in scope, it calls ``method``.
    """

    @functools.wraps(method)
    def fit(self: Any, *args: Any, **kwargs: Any) -> T:
        keep = bool(getattr(self, "keep_learners", False))
        if not keep and _FRAME.get() is None:
            return method(self, *args, **kwargs)
        with keeping(self, keep):
            return method(self, *args, **kwargs)

    return fit


class DrawHandle:
    """What :func:`draw` yields: the draw's kept learners once the block has closed."""

    __slots__ = ("_draw",)

    def __init__(self, record: _Draw) -> None:
        self._draw = record

    @property
    def learners(self) -> FittedLearners | None:
        """The draw's kept learners, or ``None`` before the block closes."""
        return self._draw.learners

    @property
    def folds(self) -> Folds | None:
        """The draw's folds."""
        return self._draw.folds


@contextmanager
def draw(folds: Folds | None, owner: object) -> Iterator[DrawHandle | None]:
    """Open the frame of one cross-fitting draw.

    Under an engine fit the draw is the outer fit's: the first engine fit of a draw with no
    folds sets them, and every later one must match them.

    Parameters
    ----------
    folds : Folds or None
        The draw's split, or ``None`` when the draw sets no split of its own (an engine
        fit then sets it).
    owner : object
        The estimator drawing.  A draw by any estimator but the one whose ``fit`` holds the
        frame is a refit that ran without :func:`not_kept`, and raises.

    Yields
    ------
    DrawHandle or None
        ``None`` when nothing is kept.

    Raises
    ------
    KeepingError
        When an engine draw's folds differ from the outer draw's.
    """
    frame = _FRAME.get()
    if frame is None or frame.mode != "keep":
        yield None
        return
    if frame.owner != id(owner):
        raise KeepingError(
            f"a {type(owner).__name__} drew nuisances inside another estimator's fit that "
            "keeps its learners, without engine_fit or not_kept: this is a defect in cleverly"
        )
    if frame.sink is not None:
        # A draw inside a draw: an engine fit, or a subclass that opens its draw where the
        # base class does too.  It shares the outer draw.
        record = _current_draw(frame)
        if folds is not None:
            if record.folds is None:
                record.folds = folds
            elif not _same_split(folds, record.folds):
                raise KeepingError(
                    "an engine fit drew folds that differ from its outer draw's: this is a "
                    "defect in cleverly"
                )
        with _entered(replace(frame, folds=record.folds)):
            yield DrawHandle(record)
        return
    assert frame.store is not None
    from .kept import FittedLearners

    record = _Draw(folds=folds, learners=FittedLearners({}))
    frame.store.draws.append(record)
    with _entered(replace(frame, sink=record.entries, folds=folds, fields=(), label=())):
        yield DrawHandle(record)
    _collect(record)


@contextmanager
def reopened(handle: DrawHandle | None) -> Iterator[None]:
    """Run more fits of a draw whose nuisance block has closed: its targeting step.

    The block files into the draw under no key field but the ``scope`` of an engine fit in
    scope (:func:`engine_fit`), so an engine's targeting step keeps the engine's scope.

    Parameters
    ----------
    handle : DrawHandle or None
        What :func:`draw` yielded.

    Yields
    ------
    None
        Nothing.
    """
    frame = _FRAME.get()
    if handle is None or frame is None or frame.mode != "keep":
        yield
        return
    record = handle._draw
    # An engine fit's scope still names its targeting step's fits.
    scope = tuple(item for item in frame.fields if item[0] == "scope")
    with _entered(replace(frame, sink=record.entries, folds=record.folds, fields=scope, label=())):
        yield
    _collect(record)


@contextmanager
def staged_round() -> Iterator[None]:
    """File a reduced fit and its round number only on normal exit.

    Both direct filings and entries merged from worker frames use the staged
    sink. Keep the parent's sink identity for enclosing draw frames.
    """
    frame = _FRAME.get()
    if frame is None or frame.mode != "keep" or frame.sink is None:
        yield
        return
    record = _current_draw(frame)
    assert frame.store is not None
    staged = replace(record, entries=record.entries.copy(), rounds=record.rounds.copy())
    store = replace(frame.store, draws=[staged])
    with _entered(replace(frame, store=store, sink=staged.entries)):
        yield
    record.entries.update(staged.entries)
    record.rounds.update(staged.rounds)


def next_round(name: str) -> int | None:
    """The number of the next round of an iterated nuisance fit in this draw, from ``0``.

    Parameters
    ----------
    name : str
        The iteration, such as ``"reduced"``.

    Returns
    -------
    int or None
        ``None`` when nothing is kept.
    """
    frame = _FRAME.get()
    if frame is None or frame.mode != "keep" or frame.sink is None:
        return None
    record = _current_draw(frame)
    number = record.rounds.get(name, 0)
    record.rounds[name] = number + 1
    return number


def _current_draw(frame: Frame) -> _Draw:
    assert frame.store is not None
    for record in frame.store.draws:
        if record.entries is frame.sink:
            return record
    raise KeepingError("a keeping frame lost its draw: this is a defect in cleverly")


def set_draw_folds(folds: Folds) -> None:
    """Record the folds of the draw in scope, when it has none yet.

    Parameters
    ----------
    folds : Folds
        The split an engine fit drew.

    Raises
    ------
    KeepingError
        When the draw already has different folds.
    """
    frame = _FRAME.get()
    if frame is None or frame.mode != "keep" or frame.sink is None:
        return
    record = _current_draw(frame)
    if record.folds is None:
        record.folds = folds
    elif not _same_split(folds, record.folds):
        raise KeepingError(
            "a fit drew folds that differ from its draw's: this is a defect in cleverly"
        )


def _collect(record: _Draw) -> None:
    from .kept import FoldFits

    grouped: dict[Any, dict[Any, Any]] = {}
    roles: dict[Any, str] = {}
    for (key, label), (role, model) in record.entries.items():
        if roles.setdefault(key, role) != role:
            raise KeepingError(
                f"two roles, {roles[key]!r} and {role!r}, filed under {key!r}: this is a "
                "defect in cleverly"
            )
        grouped.setdefault(key, {})[label] = model
    assert record.learners is not None
    record.learners._learners = {
        key: FoldFits(dict(sorted(fits.items(), key=_label_order)), record.folds, roles[key])
        for key, fits in grouped.items()
    }


def _label_order(item: tuple[Any, Any]) -> tuple[int, tuple[int, ...]]:
    label = item[0]
    if label == "all":
        return (2, ())
    if isinstance(label, tuple):
        return (1, label)
    return (0, (label,))


# ------------------------------------------------------------------------- the frames


@contextmanager
def kept_as(**fields: Any) -> Iterator[None]:
    """Name the nuisance the fits in the block are of.

    Frames nest and merge.  A field the outer frame set to another value raises.

    Parameters
    ----------
    **fields : Any
        :class:`~cleverly.learners.kept.LearnerKey` fields, and ``role``: the method field
        the learner came from, or an engine role.

    Yields
    ------
    None
        Nothing.

    Raises
    ------
    KeepingError
        For a field set twice to different values, or a name that is not a field.
    """
    frame = _FRAME.get()
    if frame is None or frame.mode != "keep":
        yield
        return
    merged = dict(frame.fields)
    for name, value in fields.items():
        if name not in _FIELDS:
            raise KeepingError(f"{name!r} is not a kept-learner key field")
        if value is None:
            continue
        if name in merged and merged[name] != value:
            raise KeepingError(
                f"the kept-learner field {name!r} is set to {merged[name]!r} and to {value!r}: "
                "this is a defect in cleverly"
            )
        merged[name] = value
    with _entered(replace(frame, fields=tuple(merged.items()))):
        yield


def _split_kind(folds: Folds, outer: Folds | None, label: Label) -> str:
    if outer is None:
        raise KeepingError("a fold loop ran in a draw with no folds: this is a defect in cleverly")
    if folds.is_single:
        # One fold of any rows (every row, a subset, or a stack of person-period blocks)
        # holds nothing out, so it adds no label.
        return "label" if outer.is_single and label == () else "single"
    if folds.n_folds != outer.n_folds:
        raise KeepingError(
            f"a fold loop ran over {folds.n_folds} folds in a draw of {outer.n_folds}: this is "
            "a defect in cleverly"
        )
    assignment = np.asarray(folds.assignment)
    draw = np.asarray(outer.assignment)
    if assignment.size == draw.size and np.array_equal(assignment, draw):
        return "label"
    if assignment.size % draw.size == 0 and np.array_equal(
        assignment.reshape(-1, draw.size),
        np.broadcast_to(draw, (assignment.size // draw.size, draw.size)),
    ):
        return "label"
    raise KeepingError(
        "a fold loop ran over a split that is neither the draw's, the draw's tiled over "
        "stacked rows, nor one fold of every row: this is a defect in cleverly"
    )


def _same_split(folds: Folds, other: Folds) -> bool:
    return folds.n_folds == other.n_folds and np.array_equal(
        np.asarray(folds.assignment), np.asarray(other.assignment)
    )


@contextmanager
def held_out(fold: int, folds: Folds) -> Iterator[None]:
    """Label the fits in the block as trained without ``fold`` of ``folds``.

    Three splits are accepted: the draw's own; the draw's tiled over stacked person-period
    rows, whose fold ``k`` is the draw's fold ``k``; and one fold of any rows (every row, a
    subset of them, or stacked person-period blocks), which holds nothing out and adds no
    label, so its fit takes the label of the loop around it (in a draw of one fold, with no
    loop around it, it is fold ``0``).

    Parameters
    ----------
    fold : int
        The held-out fold.
    folds : Folds
        The split the loop runs over.

    Yields
    ------
    None
        Nothing.

    Raises
    ------
    KeepingError
        For any other split, or a label of more than two folds.
    """
    frame = _FRAME.get()
    if frame is None or frame.mode != "keep":
        yield
        return
    if _split_kind(folds, frame.folds, frame.label) == "single":
        yield
        return
    if frame.label == "all":
        raise KeepingError("a fold loop ran inside an every-row fit: this is a defect in cleverly")
    label = (*frame.label, int(fold))
    if len(label) > 2:
        raise KeepingError(f"a fit was labelled with folds {label}: this is a defect in cleverly")
    with _entered(replace(frame, label=label)):
        yield


@contextmanager
def in_sample() -> Iterator[None]:
    """Label the fits in the block as trained on every analysis row of the draw.

    The label is ``"all"`` in a draw of two or more folds and ``0`` in a draw of one.

    Yields
    ------
    None
        Nothing.

    Raises
    ------
    KeepingError
        Inside a fold loop.
    """
    frame = _FRAME.get()
    if frame is None or frame.mode != "keep":
        yield
        return
    if frame.label != ():
        raise KeepingError("an every-row fit ran inside a fold loop: this is a defect in cleverly")
    single = frame.folds is not None and frame.folds.is_single
    with _entered(replace(frame, label=(0,) if single else "all")):
        yield


@contextmanager
def engine_fit(scope: str | None = None) -> Iterator[None]:
    """Run an estimator ``fit`` whose nuisances are the outer estimator's.

    The engine writes into the outer store's draw, under ``scope`` when given, and ignores
    its own ``keep_learners``.

    Parameters
    ----------
    scope : str or None, default=None
        The key scope of the engine's fits, or ``None`` when its nuisances are the outer
        estimator's own.

    Yields
    ------
    None
        Nothing.
    """
    frame = _FRAME.get()
    if frame is None or frame.mode != "keep":
        yield
        return
    fields = dict(frame.fields)
    if scope is not None:
        fields["scope"] = scope
    with _entered(replace(frame, engine="engine", fields=tuple(fields.items()))):
        yield


@contextmanager
def not_kept(reason: str) -> Iterator[None]:
    """Run a refit, replicate, copy or model-selection fit that keeps nothing.

    Parameters
    ----------
    reason : str
        What the fits are, for a reader of the frame.

    Yields
    ------
    None
        Nothing.
    """
    frame = _FRAME.get()
    if frame is None or frame.mode == "not_kept":
        yield
        return
    with _entered(Frame(mode="not_kept", reason=reason)):
        yield


@contextmanager
def inside_learner() -> Iterator[None]:
    """Run a learner's own ``fit``, whose inner fits its kept outer learner holds.

    Yields
    ------
    None
        Nothing.
    """
    frame = _FRAME.get()
    if frame is None or frame.mode != "keep":
        yield
        return
    with _entered(Frame(mode="inside", reason="inside a learner")):
        yield


# ------------------------------------------------------------------------- filing


def file_fit(model: Any) -> None:
    """File a fitted learner under the key and fold label in scope.

    Parameters
    ----------
    model : Learner
        The fitted learner.

    Raises
    ------
    KeepingError
        Under a keeping frame with no ``nuisance``, no role, or no fold label, or when the
        key and label already hold a learner.
    """
    frame = _FRAME.get()
    if frame is None or frame.mode != "keep":
        return
    if frame.sink is None:
        raise KeepingError("a learner was fit outside a draw: this is a defect in cleverly")
    fields = dict(frame.fields)
    role = fields.pop("role", None)
    if fields.get("nuisance") is None or role is None:
        raise KeepingError(
            f"a {type(model).__name__} was fit with no kept-learner key ({fields!r}, role "
            f"{role!r}): this is a defect in cleverly"
        )
    if frame.label == ():
        raise KeepingError(
            f"a {type(model).__name__} was fit for {fields!r} with no fold label: this is a "
            "defect in cleverly"
        )
    from .kept import LearnerKey

    _file(frame.sink, LearnerKey(**fields), _public_label(frame.label), role, model)


def file_constant(model: Any, folds: Folds) -> None:
    """File one constant fit under every fold label of a loop that fitted no learner.

    A regression whose target holds one value on every row it is fitted on fits nothing and
    predicts that value; the constant then stands in for the learner of each fold, so a
    reader who stitches the out-of-fold predictions finds every label.

    Parameters
    ----------
    model : object
        The constant fit, such as a ``ConstantFit``.
    folds : Folds
        The split the skipped loop would have run over.

    Raises
    ------
    KeepingError
        As :func:`file_fit` and :func:`held_out` do.
    """
    frame = _FRAME.get()
    if frame is None or frame.mode != "keep":
        return
    for fold in range(folds.n_folds):
        with held_out(fold, folds):
            file_fit(model)


def _public_label(label: Label) -> Any:
    if label == "all":
        return "all"
    if len(label) == 1:
        return label[0]
    first, second = sorted(label)
    if first == second:
        raise KeepingError(f"a fit was labelled with fold {first} twice: this is a defect")
    return (first, second)


def _file(
    sink: dict[tuple[Any, Any], tuple[str, Any]], key: Any, label: Any, role: str, model: Any
) -> None:
    if (key, label) in sink:
        raise KeepingError(
            f"two fits were filed under {key!r} and fold {label!r}: this is a defect in cleverly"
        )
    sink[(key, label)] = (role, model)


# ------------------------------------------------------------------------- workers


def handover() -> Frame | None:
    """The frame a :func:`~cleverly.utils.parallel.map_parallel` task receives.

    Returns
    -------
    Frame or None
        The frame in scope without its store and sink, stamped with this process, or
        ``None`` when there is none.
    """
    frame = _FRAME.get()
    if frame is None:
        return None
    return replace(frame, store=None, sink=None, pid=os.getpid())


def run_in_frame(
    frame: Frame, func: Callable[..., T], *args: Any
) -> tuple[T, tuple[Any, ...], tuple[Any, ...]]:
    """Run one task under the frame it was handed, over a local collector.

    Parameters
    ----------
    frame : Frame
        The frame :func:`handover` made.
    func : callable
        The task.
    *args : Any
        Its arguments.

    Returns
    -------
    tuple
        The task's value, its warning records, and the learners it filed as
        ``(key, label, role, model, pickled)``; across a process boundary ``model`` is the
        learner's cloudpickle bytes and ``pickled`` is true.

    Raises
    ------
    MethodConfigurationError
        When a kept learner must cross a process boundary and cannot be pickled.
    """
    from .._warnings import run_recorded

    sink: dict[tuple[Any, Any], tuple[str, Any]] = {}
    local = replace(frame, sink=sink if frame.mode == "keep" else None)
    with _entered(local):
        value, records = run_recorded(func, *args)
    entries = tuple(
        (key, label, role, model, False) for (key, label), (role, model) in sink.items()
    )
    if entries and frame.pid is not None and frame.pid != os.getpid():
        # The parent loads these bytes itself (:func:`load_kept`), so that unpickling a
        # learner of a class defined at run time leaves the parent's class as it is.
        entries = tuple(
            (key, label, role, _pickled(model), True) for key, label, role, model, _ in entries
        )
    return value, records, entries


def _pickled(model: Any) -> bytes:
    """A kept learner's cloudpickle bytes, or the refusal of one that cannot be pickled."""
    import cloudpickle

    from ..exceptions import MethodConfigurationError, RefusalReason

    try:
        return cloudpickle.dumps(model)
    except Exception as exc:
        raise MethodConfigurationError(
            PICKLING_REFUSAL.format(cls=type(model).__name__, exc=exc),
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Fit with n_jobs=1, or without keep_learners.",
        ) from exc


#: cloudpickle's skeleton builders, and the position of their tracker id.
_SKELETONS = {"_make_skeleton_class": 4, "_make_skeleton_enum": 5}


class _KeepingUnpickler(pickle.Unpickler):
    """An unpickler that rebuilds no class this process already holds.

    cloudpickle pickles a class that is not importable by name (one defined in
    ``__main__``, a notebook cell, or by :func:`type` at run time) by value, with a tracker
    id. Its loader looks the id up and, when this process holds the class, sets every
    attribute of the pickled state onto it: each method becomes a copy whose globals are its
    own. This unpickler hands back the existing class unchanged instead.
    """

    def __init__(self, file: Any) -> None:
        super().__init__(file)
        self._existing: set[int] = set()

    def find_class(self, module: str, name: str) -> Any:
        found = super().find_class(module, name)
        if module != "cloudpickle.cloudpickle":
            return found
        if name in _SKELETONS:
            return self._skeleton(found, _SKELETONS[name])
        if name == "_class_setstate":
            return self._setstate(found)
        return found

    def _skeleton(self, make: Callable[..., Any], position: int) -> Callable[..., Any]:
        from cloudpickle import cloudpickle as pickler

        def skeleton(*args: Any) -> Any:
            tracker = args[position] if len(args) > position else None
            # A strong reference, held across ``make``: the registry is weak, so a class it
            # lists may be collected before ``make`` looks it up, and ``make`` then builds a
            # new one that must take its state. Only the same object counts as existing.
            with pickler._DYNAMIC_CLASS_TRACKER_LOCK:
                prior = (
                    None if tracker is None else pickler._DYNAMIC_CLASS_TRACKER_BY_ID.get(tracker)
                )
            cls = make(*args)
            if prior is not None and cls is prior:
                self._existing.add(id(cls))
            return cls

        return skeleton

    def _setstate(self, setstate: Callable[..., Any]) -> Callable[..., Any]:
        def keep_existing(obj: Any, state: Any) -> Any:
            if id(obj) in self._existing:
                return obj
            return setstate(obj, state)

        return keep_existing


def load_kept(source: bytes | IO[bytes]) -> Any:
    """Unpickle ``source`` without changing a class this process already holds.

    Parameters
    ----------
    source : bytes or file
        A pickle, as cloudpickle writes it.

    Returns
    -------
    Any
        The object.
    """
    import io

    stream = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    return _KeepingUnpickler(stream).load()


def merge_entries(entries: tuple[Any, ...]) -> None:
    """File the learners a task returned into the frame in scope, in task order.

    Parameters
    ----------
    entries : tuple
        ``(key, label, role, model, pickled)`` per learner, as :func:`run_in_frame` returns
        them: ``model`` is the learner's bytes when ``pickled``.

    Raises
    ------
    KeepingError
        When a key and label already hold a learner.
    """
    if not entries:
        return
    frame = _FRAME.get()
    if frame is None or frame.sink is None:
        raise KeepingError("a task returned kept learners to no draw: this is a defect")
    for key, label, role, model, pickled in entries:
        _file(frame.sink, key, label, role, load_kept(model) if pickled else model)


def check_keep_learners(value: object) -> bool:
    """Validate a ``keep_learners`` argument.

    Parameters
    ----------
    value : object
        The argument.

    Returns
    -------
    bool
        The value.

    Raises
    ------
    MethodConfigurationError
        When it is not ``True`` or ``False``.
    """
    if not isinstance(value, (bool, np.bool_)):
        from ..exceptions import MethodConfigurationError, RefusalReason

        raise MethodConfigurationError(
            f"keep_learners must be True or False; got {value!r}.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Pass keep_learners=True to keep each fold's fitted learners.",
        )
    return bool(value)


@contextmanager
def continued_by(estimator: object) -> Iterator[None]:
    """Let a configured copy carry on the fit whose frame is in scope.

    A fit that resolves its configuration on a copy (a resolved ``ratio=``) and fits the
    copy is one fit: the copy's draws file into the same store.

    Parameters
    ----------
    estimator : object
        The copy.

    Yields
    ------
    None
        Nothing.
    """
    frame = _FRAME.get()
    if frame is None or frame.mode != "keep":
        yield
        return
    with _entered(replace(frame, owner=id(estimator))):
        yield
