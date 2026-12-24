"""A time, event, score or covariate column that is not numbers is refused by role and name (X312).

The routes read these columns through :func:`~cleverly.utils.frames.numeric_column`, which keeps
NumPy's cast: a column that holds numbers, in any dtype, gives the values it always gave.
"""

from __future__ import annotations

import datetime
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from cleverly import ConditionalContrast, PointTreatment
from cleverly.bases import Modifiers
from cleverly.exceptions import DataError
from cleverly.study import CausalStudy
from cleverly.survival import ContinuousLongitudinalTMLE, ContinuousSurvivalTMLE
from cleverly.survival._longitudinal_data import ContinuousLongitudinalData
from cleverly.survival.data import ContinuousSurvivalData
from cleverly.utils.frames import as_frame, column_array, numeric_column

BIG = 2**53 + 1
TENTHS = [Decimal(k).scaleb(-3) for k in (1009, 33, 7, 2675, 4035)]


def _pandas(values: Any, dtype: Any = None) -> pd.DataFrame:
    return pd.DataFrame({"x": pd.Series(values, dtype=dtype)})


NUMBERS: dict[str, tuple[Callable[[], Any], list[float]]] = {
    "pandas float": (lambda: _pandas([0.1, 2.5]), [0.1, 2.5]),
    "pandas big integer": (lambda: _pandas([BIG, 3]), [float(BIG), 3.0]),
    "pandas boolean": (lambda: _pandas([True, False]), [1.0, 0.0]),
    "nullable integer": (lambda: _pandas([1, None], "Int64"), [1.0, np.nan]),
    "nullable boolean": (lambda: _pandas([True, None], "boolean"), [1.0, np.nan]),
    "object": (
        lambda: _pandas([1, 2.5, True, Decimal("0.1"), np.int64(4), np.bool_(True), None], object),
        [1.0, 2.5, 1.0, 0.1, 4.0, 1.0, np.nan],
    ),
    "sparse": (lambda: _pandas(pd.arrays.SparseArray([0.0, 1.5])), [0.0, 1.5]),
    "pandas arrow big integer": (
        lambda: _pandas([BIG, 3], "int64[pyarrow]"),
        [float(BIG), 3.0],
    ),
    "polars integer": (lambda: pl.DataFrame({"x": [1, None]}), [1.0, np.nan]),
    "polars boolean": (lambda: pl.DataFrame({"x": [True, None]}), [1.0, np.nan]),
    "polars object": (
        lambda: pl.DataFrame({"x": pl.Series([1, 2.5], dtype=pl.Object)}),
        [1.0, 2.5],
    ),
    "polars decimal": (lambda: pl.DataFrame({"x": TENTHS}), [float(v) for v in TENTHS]),
    "pyarrow big integer": (lambda: pa.table({"x": [BIG, 3]}), [float(BIG), 3.0]),
    "pyarrow decimal": (lambda: pa.table({"x": TENTHS}), [float(v) for v in TENTHS]),
}


@pytest.mark.parametrize("kind", NUMBERS)
def test_a_column_of_numbers_keeps_its_values(kind: str) -> None:
    build, expected = NUMBERS[kind]
    np.testing.assert_array_equal(numeric_column(as_frame(build()), "x", "time"), expected)


NOT_NUMBERS: dict[str, Callable[[], Any]] = {
    "text": lambda: _pandas(["a", "b"]),
    "numeric text": lambda: _pandas(["1", "2"]),
    "object text": lambda: _pandas([1, "2"], object),
    "bytes": lambda: _pandas([b"1", b"2"], object),
    "byte arrays": lambda: _pandas([bytearray(b"1"), bytearray(b"2")], object),
    "sparse text": lambda: _pandas(pd.arrays.SparseArray(np.array(["1", "2"], dtype=object))),
    "category of numbers": lambda: _pandas(pd.Categorical([1, 2])),
    "timestamp": lambda: _pandas(pd.to_datetime(["2020-01-01", "2020-01-02"])),
    "duration": lambda: _pandas(pd.to_timedelta([1, 2], unit="D")),
    "object date": lambda: _pandas([datetime.date(2020, 1, 1)] * 2, object),
    "object duration": lambda: _pandas(
        pd.Series([np.timedelta64(1, "D"), 2], dtype=object), object
    ),
    "complex": lambda: _pandas([1 + 1j, 2]),
    "object complex": lambda: _pandas([1 + 1j, 2], object),
    "past the float range": lambda: _pandas([10**400, 1], object),
    "signalling NaN": lambda: _pandas([Decimal("sNaN"), 1], object),
    "polars text": lambda: pl.DataFrame({"x": ["1", "2"]}),
    "polars category": lambda: pl.DataFrame({"x": pl.Series(["1", "2"], dtype=pl.Categorical)}),
    "polars date": lambda: pl.DataFrame({"x": [datetime.date(2020, 1, 1)] * 2}),
    "polars duration": lambda: pl.DataFrame({"x": [datetime.timedelta(days=1)] * 2}),
    "pyarrow text": lambda: pa.table({"x": ["1", "2"]}),
    "pyarrow binary": lambda: pa.table({"x": [b"1", b"2"]}),
    "pyarrow timestamp": lambda: pa.table({"x": pa.array([1, 2], pa.timestamp("us"))}),
}


@pytest.mark.parametrize("kind", NOT_NUMBERS)
def test_any_other_column_is_refused_by_role_and_name(kind: str) -> None:
    with pytest.raises(DataError, match="the time column 'x' is read as numbers"):
        numeric_column(as_frame(NOT_NUMBERS[kind]()), "x", "time")


@pytest.mark.parametrize("kind", ["byte arrays", "sparse text", "pyarrow binary"])
def test_column_array_does_not_parse_text_in_these_dtypes_either(kind: str) -> None:
    with pytest.raises(DataError, match=r"^column 'x' is read as numbers and is stored as"):
        column_array(as_frame(NOT_NUMBERS[kind]()), "x")


class _NeverFitted:
    """A learner that fails the test when a route reaches it."""

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a learner was fitted before the column was refused")


def _survival() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "T": [1.0, 2.0, 3.0, 4.0],
            "D": [1, 0, 1, 1],
            "A": [0, 1, 0, 1],
            "W": [0.1, 0.4, 0.2, 0.3],
        }
    )


def _visits() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 1, 2, 2],
            "start": [0.0, 1.0, 0.0, 2.0],
            "stop": [1.0, 3.0, 2.0, 4.0],
            "D": [0, 1, 0, 0],
            "A": [0, 1, 1, 1],
            "W": [0.1, 0.1, 0.4, 0.4],
            "V": [0.0, 0.0, 1.0, 1.0],
            "L": [0.2, 0.3, 0.1, 0.5],
            "M": [1.0, 2.0, 3.0, 4.0],
            "C": [True, True, True, False],
        }
    )


SURVIVAL_COLUMNS: dict[str, Any] = {
    "time": "T",
    "event": "D",
    "treatment": "A",
    "baseline": ["W"],
}
VISIT_COLUMNS: dict[str, Any] = {
    "id": "id",
    "start": "start",
    "stop": "stop",
    "event": "D",
    "treatment": "A",
    "baseline": ["W", "V"],
    "time_varying": ["L", "M"],
    "decision": "C",
}


def _survival_estimator() -> Any:
    return ContinuousSurvivalTMLE([2.0], treatment_learner=_NeverFitted())


def _longitudinal_estimator() -> Any:
    return ContinuousLongitudinalTMLE(
        [2.0], regimens={"on": 1, "off": 0}, treatment_learner=_NeverFitted()
    )


SURVIVAL_ROUTES: dict[str, Callable[[Any], Any]] = {
    "fit": lambda frame: _survival_estimator().fit(frame, **SURVIVAL_COLUMNS),
    "planned fits": lambda frame: _survival_estimator()._planned_fits(frame, **SURVIVAL_COLUMNS),
    "from_frame": lambda frame: ContinuousSurvivalData.from_frame(frame, **SURVIVAL_COLUMNS),
}
VISIT_ROUTES: dict[str, Callable[[Any], Any]] = {
    "fit": lambda frame: _longitudinal_estimator().fit(frame, **VISIT_COLUMNS),
    "from_frame": lambda frame: ContinuousLongitudinalData.from_frame(frame, **VISIT_COLUMNS),
}
TEXT = {"word": "x", "numeric": "1"}


@pytest.mark.parametrize("text", TEXT)
@pytest.mark.parametrize(("role", "column"), [("time", "T"), ("event", "D")])
@pytest.mark.parametrize("route", SURVIVAL_ROUTES)
def test_a_survival_route_names_a_text_column(
    route: str, role: str, column: str, text: str
) -> None:
    frame = _survival().assign(**{column: [TEXT[text]] * 4})
    with pytest.raises(DataError, match=f"the {role} column '{column}' is read as numbers"):
        SURVIVAL_ROUTES[route](frame)


@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        ("T", np.nan, "the time column 'T' holds a value that is not"),
        ("T", 0.0, "the time column 'T' holds a value that is not"),
        ("D", np.nan, "the event column 'D' holds missing"),
        ("D", -1.0, "the event column 'D' holds a value that is not"),
        ("D", 0.5, "the event column 'D' holds a value that is not"),
    ],
)
@pytest.mark.parametrize("route", SURVIVAL_ROUTES)
def test_a_survival_route_names_a_column_with_a_bad_value(
    route: str, column: str, value: float, match: str
) -> None:
    frame = _survival().astype({column: float})
    frame.loc[2, column] = value
    with pytest.raises(DataError, match=match):
        SURVIVAL_ROUTES[route](frame)


VISIT_ROLES = [
    ("start", "start"),
    ("stop", "stop"),
    ("event", "D"),
    ("baseline covariate", "V"),
    ("time-varying covariate", "M"),
    ("decision", "C"),
]


@pytest.mark.parametrize("text", TEXT)
@pytest.mark.parametrize(("role", "column"), VISIT_ROLES)
@pytest.mark.parametrize("route", VISIT_ROUTES)
def test_the_longitudinal_route_names_a_text_column(
    route: str, role: str, column: str, text: str
) -> None:
    frame = _visits().assign(**{column: [TEXT[text]] * 4})
    with pytest.raises(DataError, match=f"the {role} column '{column}' is read as numbers"):
        VISIT_ROUTES[route](frame)


@pytest.mark.parametrize(("role", "column"), VISIT_ROLES[:-1])
def test_the_longitudinal_route_names_a_column_with_a_missing_value(role: str, column: str) -> None:
    frame = _visits().astype({column: float})
    frame.loc[1, column] = np.nan
    with pytest.raises(DataError, match=rf"every {role} value .*, and \['{column}'\] hold missing"):
        VISIT_ROUTES["from_frame"](frame)


@pytest.mark.parametrize("value", [-1.0, 0.5])
def test_the_longitudinal_route_names_the_event_column_with_a_bad_code(value: float) -> None:
    frame = _visits().astype({"D": float})
    frame.loc[1, "D"] = value
    with pytest.raises(DataError, match="the event column 'D' holds a value that is not"):
        VISIT_ROUTES["from_frame"](frame)


def test_the_longitudinal_route_reads_numbers_in_object_and_sparse_columns() -> None:
    plain = VISIT_ROUTES["from_frame"](_visits())
    frame = _visits()
    for column in ("start", "stop", "D", "W", "L", "C"):
        frame[column] = frame[column].astype(object)
    frame["M"] = pd.arrays.SparseArray(frame["M"].to_numpy())
    other = VISIT_ROUTES["from_frame"](frame)
    for name in ("time", "event", "baseline", "visit_time", "covariates", "decision"):
        np.testing.assert_array_equal(getattr(other, name), getattr(plain, name))


def test_a_decision_column_is_true_or_false_and_missing_only_on_first_rows() -> None:
    read = VISIT_ROUTES["from_frame"]
    np.testing.assert_array_equal(read(_visits()).decision, [True, True, True, False])
    # As numbers, with rows out of order, and with the first rows' marks missing.
    marked = _visits().assign(C=[np.nan, 1.0, np.nan, 0.0]).iloc[[3, 1, 0, 2]]
    np.testing.assert_array_equal(
        read(marked).decision,
        [True, False, True, True],  # unit 2 is the first to appear
    )
    with pytest.raises(DataError, match="the decision column 'C' marks each visit True or False"):
        read(_visits().assign(C=[1, 2, 1, 0]))
    # Unread as a mark before: a float NaN counted as True, a None as False.
    for missing in ([True, None, True, False], [1.0, np.nan, 1.0, 0.0]):
        with pytest.raises(DataError, match="the decision column 'C' is missing on a row after"):
            read(_visits().assign(C=missing))


@pytest.mark.parametrize("missing", [None, np.nan])
def test_a_missing_mark_is_no_error_on_a_visit_dropped_at_a_death(missing: float | None) -> None:
    frame = _visits()
    death = {"id": 2, "start": 4.0, "stop": 4.0, "D": 1, "A": 0, "W": 0.4, "V": 1.0}
    rows = pd.concat([frame, pd.DataFrame([{**death, "L": 0.5, "M": 4.0}])], ignore_index=True)
    rows["C"] = pd.Series([True, True, True, False, missing], dtype=object)
    with pytest.warns(UserWarning, match="visit"):
        data = VISIT_ROUTES["from_frame"](rows)
    assert data.dropped_visits == 1
    np.testing.assert_array_equal(data.event, [1, 1])
    np.testing.assert_array_equal(data.decision, [True, True, True, False])


def test_a_dtype_narwhals_does_not_know_is_named_as_the_backend_names_it() -> None:
    with pytest.raises(DataError, match=r"stored as Sparse\[object"):
        numeric_column(as_frame(NOT_NUMBERS["sparse text"]()), "x", "time")
    with pytest.raises(DataError, match="stored as complex128"):
        numeric_column(as_frame(NOT_NUMBERS["complex"]()), "x", "time")


def _score_effect(score: Any) -> Any:
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "W1": rng.normal(size=40),
            "A": np.tile([0, 1], 20),
            "Y": rng.normal(size=40),
            "S": score,
        }
    )
    design = PointTreatment(outcome="Y", treatment="A", adjustment=["W1"])
    return CausalStudy(frame, design=design).identify(ConditionalContrast(Modifiers(["W1"])))


@pytest.mark.parametrize("text", TEXT)
@pytest.mark.parametrize("position", ["column", "compare"])
def test_a_text_external_score_is_named(position: str, text: str) -> None:
    effect = _score_effect([TEXT[text]] * 40)
    call: dict[str, Any] = {"computed_from": ["W1"], "score_kind": "external"}
    if position == "compare":
        call |= {"compare": "S", "compare_computed_from": ["W1"]}
    with pytest.raises(DataError, match="the score column 'S' is read as numbers"):
        effect.assess_score(
            "S" if position == "column" else "W1",
            **call,
            outcome_learner=_NeverFitted(),
            treatment_learner=_NeverFitted(),
        )
