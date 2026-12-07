"""What produced a number.

Two fits of "the same" analysis disagreeing is a routine and expensive question,
and answering it needs more than the settings: it needs to know whether the data
were the same bytes, whether the folds fell the same way, and which versions of
numpy and scikit-learn were in the environment.  :class:`Provenance` records
exactly that, cheaply, on every result.

What it deliberately does not record:

* **A git commit.**  A library must not assume it is being run from inside a
  repository, and shelling out to ``git`` on import is both slow and surprising.
  Pass ``run_id`` if you want to tie a result to something in your own system.
* **Anything that could reconstruct the data.**  The fingerprint is a 16-hex-digit
  BLAKE2b digest of the outcome, treatment and covariate bytes.  It answers "are
  these the same data?" and nothing else, so a result stays safe to attach to a
  ticket.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import platform
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Iterable, Iterator, Sequence

    from .data.causal_data import CausalData
    from .learners.crossfit import Folds

__all__ = [
    "Provenance",
    "build",
    "data_fingerprint",
    "design_fingerprint",
    "fingerprint_array",
    "fold_fingerprint",
    "record",
]

#: Length of the hex digests.  Eight bytes is far past what is needed to tell two
#: datasets apart in a workflow, and short enough to read out loud.
_DIGEST_BYTES = 8


#: The most bytes :func:`fingerprint_array` copies at once from an array that is not
#: C-contiguous: it digests such an array in blocks of rows of about this size.
_DIGEST_BLOCK_BYTES = 8 * 1024 * 1024


def fingerprint_array(*arrays: Any) -> str:
    """A stable digest of one or more arrays' contents.

    Stable across processes and platforms of the same endianness, which is what
    makes it usable as an equality check between runs.  Shape is folded in so that
    the same values in a different layout do not collide.

    Each array contributes its shape, its dtype and its values' bytes in C order, which is
    what ``np.ascontiguousarray(array).tobytes()`` gives.  The bytes are read without a
    copy of the array: a C-contiguous array is read in place, and any other layout (the
    covariates of :class:`~cleverly.data.CausalData` are Fortran-ordered) in blocks of
    whole rows, as many as fit in ``_DIGEST_BLOCK_BYTES`` and at least one, whose bytes
    concatenate to the same C-order stream.  The digest is therefore the one a whole-array
    copy gives.
    """
    hasher = hashlib.blake2b(digest_size=_DIGEST_BYTES)
    for array in arrays:
        if array is None:
            hasher.update(b"<none>")
            continue
        values = np.asarray(array)
        if values.ndim == 0 or values.dtype.kind not in "biufcmM":
            # A 0-d array digests as shape ``(1,)``, which ``ascontiguousarray`` gives it.
            values = np.ascontiguousarray(values)
            hasher.update(str(values.shape).encode())
            hasher.update(str(values.dtype).encode())
            hasher.update(values.tobytes())
            continue
        hasher.update(str(values.shape).encode())
        hasher.update(str(values.dtype).encode())
        _update_c_order(hasher, values)
    return hasher.hexdigest()


def _update_c_order(hasher: Any, values: np.ndarray) -> None:
    """Feed a numeric array's C-order bytes to ``hasher``, one block of rows at a time."""
    if values.flags.c_contiguous:
        hasher.update(values.reshape(-1).view(np.uint8))
        return
    row_bytes = max(1, values[:1].nbytes)
    step = max(1, _DIGEST_BLOCK_BYTES // row_bytes)
    for start in range(0, values.shape[0], step):
        # Each block is dropped before the next is copied, so one block is held at a time.
        hasher.update(np.ascontiguousarray(values[start : start + step]).reshape(-1).view(np.uint8))


def fold_fingerprint(draws: Iterable[Any]) -> str:
    """A stable digest of one or more fold assignments.

    The one place the fold digest is defined, called by :func:`record` for a fit's own
    draws and by :attr:`~cleverly.SplitPlan.fingerprint` for a reusable record of the
    same draws.  A plan read off a result has to fingerprint equal to the provenance of
    the fit that produced it, or the two are not comparable and a caller cannot tell
    whether a second fit ran the split the first one did.  Nothing but calling one
    function twice makes that true: :func:`fingerprint_array` folds in the dtype, so a
    plan's tuples and a fit's ``int64`` arrays would digest differently on their own.
    Every input is cast to ``int64`` here for that reason.

    Parameters
    ----------
    draws : iterable
        One fold assignment per repeat, in fit order. Each is anything
        :func:`numpy.asarray` reads as a one-dimensional integer vector.

    Returns
    -------
    str
        The hex digest of every draw, in order.
    """
    return fingerprint_array(*(np.asarray(draw, dtype=np.int64) for draw in draws))


def data_fingerprint(data: CausalData) -> str:
    """A stable digest of the arrays a point-treatment fit reads.

    The one place the data digest is defined, so that
    :attr:`Provenance.data_fingerprint` and the source a :class:`~cleverly.SplitPlan`
    binds itself to are the same number rather than two computations of it.
    Every array is digested by its C-order bytes (:func:`fingerprint_array`), read without
    a copy of the covariates.

    Parameters
    ----------
    data : CausalData
        Prepared data for a point-treatment fit.

    Returns
    -------
    str
        The hex digest of the outcome, the treatment and the covariates.  A vector
        treatment adds its component names and labels, a ``()`` label tuple marking a
        continuous component, and, with a continuous component, the component values,
        because :attr:`~cleverly.data.CausalData.treatment` then holds ``NaN`` alone.  A
        treatment of one column digests exactly what it did before vectors existed.
    """
    if data.source is not None:
        # Trial membership changes the estimand, so it enters the digest; data without it
        # digest exactly what they did before the field existed.
        return fingerprint_array(data.outcome, data.treatment, data.covariates, data.source)
    if not data.is_vector_treatment:
        return fingerprint_array(data.outcome, data.treatment, data.covariates)
    declared = np.asarray(
        [
            repr((name, tuple(levels)))
            for name, levels in zip(data.component_names, data.component_levels, strict=True)
        ],
        dtype=str,
    )
    values = () if data.treatment_components is None else (data.treatment_components,)
    return fingerprint_array(data.outcome, data.treatment, data.covariates, declared, *values)


def design_fingerprint(data: Any) -> str:
    """A stable digest of every array a fitted data container holds.

    :func:`data_fingerprint` digests the arrays that define a point-treatment fit's data,
    and a :class:`~cleverly.SplitPlan` binds to it, so it leaves out the declared design:
    weights, clusters, strata, observation masks, a known mechanism, replicate weights and
    the two-phase and case-control records. This digest reads every array field of the
    container by name, walking nested records, so two fits with equal data and design
    fingerprints read the same arrays.

    Parameters
    ----------
    data : object
        A prepared data container, such as :class:`~cleverly.data.CausalData`.

    Returns
    -------
    str
        The hex digest of each array field's name, shape, dtype and values.
    """
    hasher = hashlib.blake2b(digest_size=_DIGEST_BYTES)
    _digest_fields(hasher, "data", data, seen=set())
    return hasher.hexdigest()


def _digest_fields(hasher: Any, path: str, value: Any, *, seen: set[int]) -> None:
    if isinstance(value, np.ndarray):
        hasher.update(path.encode())
        if value.dtype.kind in "OUS":
            # An object array's bytes are pointers, which move between runs: digest the
            # labels it holds (unit ids from a long panel, for one) by their text.
            hasher.update(f"{value.dtype}{value.shape}".encode())
            labels = [repr(item) for item in value.ravel().tolist()]
            hasher.update("\x1f".join(labels).encode())
        else:
            hasher.update(fingerprint_array(value).encode())
        return
    if value is None or isinstance(value, (str, bytes, int, float, bool, np.generic)):
        return
    if id(value) in seen:
        return
    seen.add(id(value))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for item in dataclasses.fields(value):
            _digest_fields(hasher, f"{path}.{item.name}", getattr(value, item.name), seen=seen)
    elif isinstance(value, Mapping):
        for key in sorted(value, key=str):
            _digest_fields(hasher, f"{path}[{key!s}]", value[key], seen=seen)
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(_items(value)):
            _digest_fields(hasher, f"{path}[{index}]", item, seen=seen)


def _items(value: tuple[Any, ...] | list[Any]) -> Iterator[Any]:
    """The stored items, through the base class: a subclass such as a vector treatment's
    level tuple refuses its own iteration."""
    return tuple.__iter__(value) if isinstance(value, tuple) else list.__iter__(value)


#: Roots whose versions every record already names, or that name no installed library.
_NOT_LIBRARIES = frozenset({"builtins", "__main__", "cleverly", "abc", "functools", "typing"})


def learner_versions(*settings: Any) -> dict[str, str]:
    """The versions of the libraries a fit's learners and settings come from.

    Walks each settings object's attributes, the parameters of every object with
    ``get_params`` (so a stacked learner's candidates and a pipeline's steps), dataclass
    fields and containers, and names the top-level package of each object it meets.
    Packages that publish no ``__version__`` are left out.

    Parameters
    ----------
    *settings : object
        The estimator, method or learner objects of one fit.

    Returns
    -------
    dict of str to str
        Version by top-level package name.
    """
    found: dict[str, str] = {}
    seen: set[int] = set()

    def note(obj: Any) -> None:
        if inspect.isclass(obj) or inspect.isroutine(obj):
            module = getattr(obj, "__module__", None)
        else:
            module = type(obj).__module__
        if not isinstance(module, str):
            return
        root = module.split(".")[0]
        if root in _NOT_LIBRARIES or root in found:
            return
        version = getattr(sys.modules.get(root), "__version__", None)
        if version is not None:
            found[root] = str(version)

    def walk(value: Any, depth: int) -> None:
        if depth > 12 or value is None:
            return
        if isinstance(value, (str, bytes, int, float, bool, np.ndarray, np.generic)):
            return
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, Mapping):
            for item in value.values():
                walk(item, depth + 1)
            return
        if isinstance(value, (tuple, list)):
            for item in _items(value):
                walk(item, depth + 1)
            return
        if isinstance(value, (set, frozenset)):
            for item in value:
                walk(item, depth + 1)
            return
        note(value)
        if inspect.isclass(value) or inspect.isroutine(value):
            return
        # Recording versions never fails a fit: an object that refuses to describe itself
        # is skipped.
        try:
            children = _children(value, depth)
        except Exception:
            return
        for child in children:
            walk(child, depth + 1)

    def _children(value: Any, depth: int) -> list[Any]:
        get_params = getattr(value, "get_params", None)
        if callable(get_params):
            try:
                params = get_params(deep=False)
            except TypeError:
                params = get_params()
            return [params]
        if dataclasses.is_dataclass(value):
            return [getattr(value, item.name, None) for item in dataclasses.fields(value)]
        if depth == 0 and hasattr(value, "__dict__"):
            # A settings object such as an estimator: its attributes hold its learners.
            return [dict(vars(value))]
        return []

    for item in settings:
        walk(item, 0)
    return dict(sorted(found.items()))


def _version(name: str) -> str:
    try:
        module = __import__(name)
    except ImportError:  # pragma: no cover - all are hard dependencies
        return "not installed"
    return str(getattr(module, "__version__", "unknown"))


@dataclass(frozen=True)
class Provenance:
    """Enough to tell whether two results came from the same place.

    Parameters
    ----------
    cleverly_version : str
        Version of this package that produced the fit.
    python_version : str
        Interpreter version.
    platform : str
        Operating system and machine the fit ran on.
    created_utc : str
        ISO timestamp of the fit.
    n : int
        Number of observations.
    n_covariates : int
        Number of adjustment covariates.
    n_clusters : int or None
        Independent clusters, or ``None`` for independent rows.
    data_fingerprint : str
        Digest of the outcome, treatment and covariates.  Equal fingerprints mean
        equal inputs; different ones mean the data moved, which is usually the
        answer when two runs disagree.
    fold_fingerprint : str
        Digest of the realised fold assignment.  Recorded separately from
        ``random_state`` because folds are *not* recoverable from a seed alone --
        they also depend on row order, on the stratification variable, and on the
        scikit-learn version that generated them.

        Under ``repeats=R`` this covers *every* draw, in fit order.  A repeated fit is
        reproducible only if all ``R`` splits are, so a digest of one of them would be
        stating a guarantee the fit does not make.

    random_state : int or None
        Seed the fit was given.
    run_id : str or None
        Identifier the caller supplied.
    package_versions : dict of str to str
        Versions of the numerical libraries every fit uses, and of each library the fit's
        learners and settings come from (:func:`learner_versions`).
    protocol_fingerprint : str or None
        Digest of the causal study protocol. ``None`` means the fit carried no record.
    design_fingerprint : str or None
        Digest of every array the fit's data container holds (:func:`design_fingerprint`),
        so it moves with weights, clusters, strata and the other declared design arrays
        that ``data_fingerprint`` leaves out. Equal data and design fingerprints mean the
        fit read the same arrays.
    threads_per_fit : int or None
        The native threads each nuisance-model fit was limited to
        (:func:`cleverly.learners.thread_limit`), or ``None`` for no limit, when each
        library's own thread count, and so the machine, can move the last digits.
    """

    cleverly_version: str
    python_version: str
    platform: str
    created_utc: str
    n: int
    n_covariates: int
    n_clusters: int | None
    data_fingerprint: str
    fold_fingerprint: str
    random_state: int | None = None
    run_id: str | None = None
    package_versions: dict[str, str] = field(default_factory=dict)
    protocol_fingerprint: str | None = None
    design_fingerprint: str | None = None
    threads_per_fit: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation.

        Returns
        -------
        dict
            A JSON-compatible mapping of every reported field.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Provenance:
        """Construct an instance from a serialized mapping.

        Parameters
        ----------
        payload : dict
            A mapping as :meth:`to_dict` produced.

        Returns
        -------
        Provenance
            The record that mapping describes.
        """
        return cls(**payload)

    def __repr__(self) -> str:
        """One line: the rows, the package version and when the fit ran.

        The record exists to hold the bookkeeping a summary leaves out, so its repr may
        name it. :meth:`to_dict` gives every field.
        """
        from ._summary import short_repr

        return short_repr(
            "Provenance",
            (
                ("n", self.n),
                ("", f"cleverly {self.cleverly_version}"),
                ("created", self.created_utc),
            ),
        )

    def describe(self) -> list[str]:
        """Lines for :meth:`~cleverly.TMLEResult.summary`.

        Returns
        -------
        list of str
            One line per recorded fact, for a result summary to append.
        """
        lines = [
            f"data {self.data_fingerprint} | folds {self.fold_fingerprint} | "
            f"cleverly {self.cleverly_version} | {self.created_utc}"
        ]
        if self.run_id:
            lines.append(f"run_id: {self.run_id}")
        # No line for ``protocol_fingerprint``: only a study fit sets it, and the
        # identification block of the same summary prints it beside the schema.
        return lines


def build(
    *,
    n: int,
    n_covariates: int,
    n_clusters: int | None,
    data_fingerprint: str,
    fold_fingerprint: str,
    random_state: int | None = None,
    run_id: str | None = None,
    design_fingerprint: str | None = None,
    learners: Sequence[Any] = (),
) -> Provenance:
    """Stamp the environment onto a record whose data fields the caller has computed.

    :func:`record` reads a :class:`~cleverly.data.causal_data.CausalData`, and a
    longitudinal fit has no such thing -- its fingerprint has to cover every node rather
    than three arrays.  That is the *only* part that differs, so it is the only part
    passed in: the versions, the platform and the timestamp are the same question
    whatever the container, and are answered in one place so a second estimator cannot
    quietly ship a record with the package versions missing.
    """
    from ._version import __version__
    from .learners._threads import get_thread_limit

    return Provenance(
        cleverly_version=__version__,
        python_version=sys.version.split()[0],
        platform=platform.platform(terse=True),
        created_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        n=n,
        n_covariates=n_covariates,
        n_clusters=n_clusters,
        data_fingerprint=data_fingerprint,
        fold_fingerprint=fold_fingerprint,
        random_state=random_state,
        run_id=run_id,
        package_versions={
            **learner_versions(*learners),
            **{name: _version(name) for name in ("numpy", "scipy", "sklearn", "narwhals")},
        },
        design_fingerprint=design_fingerprint,
        threads_per_fit=get_thread_limit(),
    )


def record(
    data: CausalData,
    folds: Folds | Sequence[Folds],
    *,
    random_state: int | None = None,
    run_id: str | None = None,
    learners: Sequence[Any] = (),
) -> Provenance:
    """Build the provenance record for one fit.

    ``folds`` may be a single split or, under repeated cross-fitting, every draw in fit
    order -- all of which go into the one ``fold_fingerprint``.
    """
    from .learners.crossfit import Folds as _Folds

    draws = [folds] if isinstance(folds, _Folds) else list(folds)

    return build(
        n=data.n,
        n_covariates=len(data.covariate_names),
        n_clusters=None if data.cluster is None else int(np.unique(data.cluster).size),
        data_fingerprint=data_fingerprint(data),
        fold_fingerprint=fold_fingerprint(draw.assignment for draw in draws),
        random_state=random_state,
        run_id=run_id,
        design_fingerprint=design_fingerprint(data),
        learners=learners,
    )
