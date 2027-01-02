"""Backend-agnostic dataframe helpers.

Everything user-facing goes through :mod:`narwhals`, so pandas and polars are
both first-class without a single branch in the estimator code.  The rule the
library follows: *results come back in the backend the caller handed in*.

**That promise is about the library, not about the dtype backend.**  A frame read
with ``dtype_backend="pyarrow"`` comes back as pandas, but as *numpy-backed*
pandas: :func:`frame_from_dict` builds from numpy arrays through
``narwhals.from_dict``, which has no ``dtype_backend`` knob.  Every result this
package emits is a dense float column with no nulls in it, so there is nothing an
arrow dtype would carry that a float64 one does not -- but a caller who hands in
``ArrowDtype`` and expects it back would otherwise be surprised silently.

Arrow-backed *input* is a first-class, tested configuration all the same; what
makes it one is that the numeric roles are cast inside narwhals on the way in
(:func:`column_array`) rather than left to whichever numpy dtype the backend
happens to produce.
"""

from __future__ import annotations

import math
import pickle
from collections.abc import Mapping, Sequence
from decimal import Decimal
from numbers import Real
from typing import Any

import narwhals as nw
import numpy as np

from .._typing import Backend, FloatArray
from ..exceptions import DataError

__all__ = [
    "as_frame",
    "available_backends",
    "backend_of",
    "column_array",
    "emit_frame",
    "frame_from_dict",
    "freeze_arrays",
    "has_nulls",
    "is_dataframe",
    "matrix_from_columns",
    "numeric_column",
    "own_frame",
    "own_series",
    "refuse_non_numeric",
    "resolve_backend",
]

#: Every eager backend narwhals can both read and build, in the order a caller who
#: named none of them gets one.  ``pyarrow`` is here because :func:`is_dataframe`
#: already admits a ``pyarrow.Table`` -- narwhals takes it, and results were already
#: coming back as tables -- so the choice is between declaring that and leaving an
#: undeclared third backend half-working.
_BACKENDS: tuple[str, ...] = ("pandas", "polars", "pyarrow")


def available_backends() -> tuple[str, ...]:
    """Which dataframe backends are importable in this environment."""
    found = []
    for name in _BACKENDS:
        try:  # pragma: no cover - depends on the installed extras
            __import__(name)
        except ImportError:
            continue
        found.append(name)
    return tuple(found)


def _default_backend() -> str:
    backends = available_backends()
    if not backends:
        raise ImportError(
            "no dataframe backend found; install cleverly[pandas] or cleverly[polars]"
        )
    return backends[0]


def resolve_backend(backend: Backend | str | None) -> str:
    """Pick a backend module name, falling back to whatever is installed."""
    if backend is None:
        if "pandas" in available_backends():
            return "pandas"
        return _default_backend()
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {_BACKENDS}; got {backend!r}")
    if backend not in available_backends():
        raise ImportError(f"backend {backend!r} requested but {backend} is not installed")
    return backend


def is_dataframe(obj: Any) -> bool:
    """True when ``obj`` is a dataframe narwhals can wrap."""
    if obj is None or isinstance(obj, (np.ndarray, Mapping)):
        return False
    try:
        nw.from_native(obj, eager_only=True)
    except (TypeError, ValueError):
        return False
    return True


def as_frame(data: Any) -> nw.DataFrame[Any]:
    """Wrap a native dataframe in a narwhals eager frame."""
    frame = nw.from_native(data, eager_only=True)
    return frame


def backend_of(frame: nw.DataFrame[Any]) -> str:
    """The name of the backend behind ``frame`` -- ``"pandas"``, ``"polars"``, ...

    A *name* rather than the module, because this is what the containers keep.  Holding
    the input frame itself would pin it in memory for the life of every result derived
    from the fit, and holding the module would not survive :func:`cleverly.load`.
    """
    return str(nw.get_native_namespace(frame).__name__)


def frame_from_dict(
    data: Mapping[str, Any],
    *,
    backend: Backend | str | None = None,
) -> Any:
    """Build a native dataframe from columns, in ``backend`` or the default one."""
    import json

    namespace = __import__(resolve_backend(backend))
    values = dict(data)
    for key, column in data.items():
        if (
            isinstance(key, str)
            and key.endswith(("cautions", "caution_counts", "assumptions"))
            and isinstance(column, list)
        ):
            values[key] = [
                (
                    ", ".join(dict.fromkeys(v))
                    if key.endswith("cautions")
                    else json.dumps(v, ensure_ascii=False)
                )
                if isinstance(v, list)
                else v
                for v in column
            ]
    return nw.from_dict(values, backend=namespace).to_native()


def columns_of(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Any]]:
    """The columns of row records, in the order that their keys first appear.

    A missing value is null in a column that holds text, because polars refuses a list of text and
    numbers, and ``nan`` in every other column.

    Parameters
    ----------
    rows : sequence of mapping
        One record per row. A record leaves out a key that does not apply to it.

    Returns
    -------
    dict
        One list per key, each as long as ``rows``.
    """
    keys = dict.fromkeys(key for row in rows for key in row)
    text = {key for row in rows for key, value in row.items() if isinstance(value, str)}
    return {key: [row.get(key, None if key in text else math.nan) for row in rows] for key in keys}


def emit_frame(
    payload: Mapping[str, Any],
    data: Any = None,
    *,
    backend: Backend | str | None = None,
) -> Any:
    """A result table, in the backend the fit's data arrived in.

    The tail every ``to_frame(data=None)`` in the package ends with.  Two ways to say
    which backend that is, and a report should carry the second: ``data`` is a
    container exposing ``frame_like`` -- a :class:`~cleverly.data.CausalData` or a
    :class:`~cleverly.longitudinal.LongitudinalData` -- while ``backend`` is the name
    one recorded, which is what every report class now keeps for itself.

    Keeping the name is what makes "pandas in, pandas out" hold for a diagnostic and
    not only for an estimate.  It used to hold for neither: ``data`` defaulted to
    ``None`` and *nothing inside the package ever passed it*, so a polars fit's
    ``validation.nuisance().to_frame()`` came back as pandas -- while
    :meth:`cleverly.interventions.RegimeSupport.to_frame` documented the opposite.

    The ``hasattr`` is deliberate rather than defensive: several of these methods are
    reachable with a plain result object in ``data``, and one of the seven call sites
    this replaces already guarded for it while the other six would have raised.
    """
    if data is not None and hasattr(data, "frame_like"):
        return data.frame_like(payload)
    return frame_from_dict(payload, backend=backend)


def has_nulls(frame: nw.DataFrame[Any], name: str) -> bool:
    """Whether column ``name`` holds a null, asked through narwhals.

    Asked *before* the column becomes numpy, because that is the only place the
    question has one answer.  A null survives into numpy as ``nan`` from a float
    column, as ``pd.NA`` inside an ``object`` array from a nullable or arrow-backed
    one, and as ``None`` from an object column -- and only the first is something a
    downstream ``np.isfinite`` check can see.
    """
    return bool(frame[name].is_null().any())


def _require(frame: nw.DataFrame[Any], names: Sequence[str]) -> None:
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise KeyError(f"columns {missing} not found; available columns: {list(frame.columns)}")


def freeze_arrays(container: Any) -> None:
    """Hold each array of a frozen dataclass through a read-only view.

    A container copies the caller's data when it is built, and its arrays then refuse an
    ordinary write, so what a study or a result reads cannot change under it. A view costs no
    memory and leaves the flags of the array that was passed in alone.

    Parameters
    ----------
    container : object
        A dataclass instance, usually from its own ``__post_init__``. Its arrays, and the
        arrays in its tuples, are replaced by read-only views.
    """

    def frozen(value: Any) -> Any:
        if isinstance(value, np.ndarray) and value.flags.writeable:
            view = value.view()
            view.flags.writeable = False
            return view
        if type(value) is tuple and any(isinstance(item, np.ndarray) for item in value):
            return tuple(frozen(item) for item in value)
        return value

    for name, value in list(vars(container).items()):
        out = frozen(value)
        if out is not value:
            object.__setattr__(container, name, out)


def own_frame(frame: nw.DataFrame[Any]) -> Any:
    """A native copy of ``frame`` that shares no array memory with it.

    A polars or Arrow column, and an Arrow-backed pandas one, can be a view of a NumPy array
    that the caller still holds. None of them copies its buffers on request (``copy`` and
    ``clone`` are shallow), so each is written out and read back: an Arrow table through an IPC
    stream, which also cuts a slice to its own rows, and the others through pickle. A polars
    object column cannot be pickled and holds references to Python objects, not a view of
    numbers, so it is kept.

    Parameters
    ----------
    frame : narwhals.DataFrame
        The frame.

    Returns
    -------
    DataFrame
        The copy, in the backend of ``frame``.
    """
    native = frame.to_native()
    if nw.dependencies.is_pandas_dataframe(native):
        native = native.copy()
        for index, dtype in enumerate(native.dtypes):
            if hasattr(dtype, "pyarrow_dtype"):
                # The array alone: a Series carries the frame's ``attrs``, which need not pickle.
                native.isetitem(index, _through_pickle(native.iloc[:, index].array))
        return native
    if nw.dependencies.is_polars_dataframe(native):
        return native.with_columns(
            [
                _through_pickle(native[name])
                for name, dtype in frame.schema.items()
                if dtype != nw.Object
            ]
        )
    if nw.dependencies.is_pyarrow_table(native):
        import pyarrow as pa

        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, native.schema) as writer:
            writer.write_table(native)
        return pa.ipc.open_stream(sink.getvalue()).read_all()
    return _through_pickle(native)


def own_series(native: Any) -> Any:
    """A copy of one native column that shares no array memory with it.

    Parameters
    ----------
    native : Series
        A pandas or polars series, or a pyarrow chunked array.

    Returns
    -------
    Series
        The copy, by the rules of :func:`own_frame`.
    """
    if nw.dependencies.is_pandas_series(native):
        # From its array: a copy of the series would copy its ``attrs``, which can refuse it.
        held = native.array
        arrow = hasattr(native.dtype, "pyarrow_dtype")
        values = _through_pickle(held) if arrow else held.copy()
        return type(native)(values, index=native.index, name=native.name)
    if nw.dependencies.is_polars_series(native):
        return own_frame(nw.from_native(native.to_frame("value"), eager_only=True))["value"].rename(
            native.name
        )
    import pyarrow as pa

    return own_frame(nw.from_native(pa.table({"value": native}), eager_only=True))["value"]


def _through_pickle(value: Any) -> Any:
    return pickle.loads(pickle.dumps(value))


def column_array(frame: nw.DataFrame[Any], name: str, *, dtype: Any = float) -> FloatArray:
    """Extract one column as a 1-d numpy array.

    A float ``dtype`` is applied as a narwhals ``cast`` rather than as a numpy one.
    That is what makes an arrow-backed or nullable column correct by construction:
    ``Series.to_numpy`` picks its dtype from the values a column happens to hold --
    ``object`` carrying ``pd.NA`` as soon as one of them is null -- whereas a declared
    cast to ``Float64`` maps a null to ``nan``, which is exactly what the numpy-backed
    path has always produced and what the validation layer knows how to reject.

    The array is a copy, so a later edit of the frame does not reach it. ``owndata`` cannot
    say whether the copy is needed: a nullable pandas column returns the array it stores.
    """
    return np.array(_read_column(frame, name, dtype=dtype))


def _read_column(frame: nw.DataFrame[Any], name: str, *, dtype: Any = float) -> FloatArray:
    """:func:`column_array` without the copy: the array may be the frame's own memory."""
    _require(frame, [name])
    series = frame[name]
    _refuse_text(series, name, dtype)
    if dtype is float or dtype is np.float64:
        try:
            cast = series.cast(nw.Float64)
        except MemoryError:
            raise
        # Each backend raises its own class for a failed cast (pandas ValueError, polars
        # InvalidOperationError, pyarrow ArrowInvalid); the cast is the only call inside.
        except Exception as error:
            detail = str(error).strip().splitlines()[0] if str(error).strip() else type(error)
            raise DataError(
                f"column {name!r} is read as numbers and holds values that are not ({detail}). "
                "Code it numerically first, for example a yes/no outcome as 1/0."
            ) from None
        return np.asarray(cast.to_numpy(), dtype=float)
    return np.asarray(series.to_numpy(), dtype=dtype)


def numeric_column(frame: nw.DataFrame[Any], name: str, role: str) -> FloatArray:
    """Read the column that fills ``role`` as floats, or refuse it by role and name.

    The cast is NumPy's, not the narwhals one of :func:`column_array`, which on pyarrow data
    refuses an integer above ``2**53`` and can move a decimal by one unit in the last place.
    A null reads as ``NaN``, which the caller judges.

    Parameters
    ----------
    frame : narwhals.DataFrame
        The frame.
    name : str
        The column.
    role : str
        What the column is, for the message, such as ``"time"``.

    Returns
    -------
    ndarray
        ``(n,)`` floats.

    Raises
    ------
    DataError
        For a column that holds text, categories, dates, durations or anything else that is
        not a real number or a boolean.
    """
    _require(frame, [name])
    series = frame[name]
    _refuse_text(series, name, float, role)
    try:
        native = series.to_numpy()
        if native.dtype.kind == "O":
            native = np.array(native, dtype=object)
            native[series.is_null().to_numpy().astype(bool)] = np.nan
            numbers = all(
                isinstance(value, Real | Decimal | np.bool_)
                # NumPy registers a duration as an integer, and so as a real number.
                and not isinstance(value, np.timedelta64)
                for value in native
            )
        else:
            numbers = native.dtype.kind in "fiub"
        if numbers:
            return np.asarray(native.astype(float), dtype=float)
        detail = f"it is stored as {_stored_as(series)}"
    except MemoryError:
        raise
    # Each backend raises its own class, and a number past the float range or a signalling NaN
    # an arithmetic one; the reads and the cast are the only calls inside.
    except Exception as error:
        detail = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
    raise DataError(
        f"the {role} column {name!r} is read as numbers and holds values that are not ({detail}). "
        "Convert it to plain numbers first, for example a date to the days since an origin."
    )


def _stored_as(series: nw.Series[Any]) -> str:
    """The dtype of a column for a message: the backend's own where narwhals knows none."""
    if series.dtype != nw.Unknown:
        return str(series.dtype)
    native = series.to_native()
    return str(getattr(native, "dtype", None) or getattr(native, "type", series.dtype))


def _refuse_text(series: nw.Series[Any], name: str, dtype: Any, role: str | None = None) -> None:
    """Refuse a column of text or categories that is read as numbers, naming it.

    A float cast parses ``"2"`` as 2 and fails on ``"1,200"``, so a weights, outcome or
    probability column exported as text would otherwise fit as numbers when every value
    parses and fail with the backend's own error when one does not (X151-F7). A
    categorical column would be read as its category values, a label read as a magnitude.
    An object column, or one of a dtype narwhals does not know (a pandas sparse one), is
    judged by its values. ``role``, when given, is named beside the column.
    """
    if not (dtype is float or dtype is np.float64):
        return
    kind = series.dtype
    if kind in (nw.Object, nw.Unknown):
        values = series.to_numpy()
        text = values.dtype.kind == "O" and any(
            isinstance(value, str | bytes | bytearray) for value in values
        )
    else:
        text = kind in (nw.String, nw.Categorical, nw.Enum, nw.Binary)
    if text:
        column = "column" if role is None else f"the {role} column"
        stored = _stored_as(series)
        raise DataError(
            f"{column} {name!r} is read as numbers and is stored as {stored}, and cleverly does "
            "not read text or category labels as numbers. Code it numerically first, for "
            "example a yes/no outcome as 1/0, or a weight exported as text with "
            "pandas.to_numeric after removing any thousands separators."
        )


def matrix_from_columns(
    frame: nw.DataFrame[Any], names: Sequence[str], *, dtype: Any = float
) -> FloatArray:
    """Extract several columns as a 2-d ``(n, len(names))`` array."""
    _require(frame, names)
    if not names:
        return np.empty((frame.shape[0], 0), dtype=float)
    columns = [_read_column(frame, name, dtype=dtype).reshape(-1) for name in names]
    return np.column_stack(columns)


def refuse_non_numeric(frame: nw.DataFrame[Any], names: Sequence[str], where: str) -> None:
    """Refuse a covariate that is neither numeric nor boolean, naming it.

    For a container that does not encode text or category columns.  Without this a text
    column fails inside numpy, and a ``Categorical`` of numbers is read as its category
    values: a label read as a magnitude.

    Parameters
    ----------
    frame : narwhals.DataFrame
        The frame.
    names : sequence of str
        The covariate columns.
    where : str
        The container, for the message.

    Raises
    ------
    DataError
        For the first such column.
    """
    from ..exceptions import DataError

    schema = frame.schema
    for name in names:
        dtype = schema[name]
        if not dtype.is_numeric() and dtype != nw.Boolean:
            raise DataError(
                f"covariate {name!r} is {dtype}, and {where} reads numeric covariates only. "
                "Encode it as 0/1 indicator columns, or as a number where its levels are ordered"
            )
