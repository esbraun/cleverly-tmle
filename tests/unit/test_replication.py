"""``fit_replicates``: one failed or killed fit costs one replicate, and nothing else moves."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cleverly.exceptions import CapabilityError, DataError, NotFittedError, RefusalReason
from cleverly.utils.parallel import map_parallel
from cleverly.validation._failures import failure_call, recordable
from tests.studies.evidence import replication
from tests.studies.evidence.failures import FAILURE_COLUMNS
from tests.studies.evidence.replication import (
    FAILURE_FIELDS,
    KilledReplicate,
    SystematicFailure,
    checkpoints,
    fit_replicates,
)

KEYS = [(cell, replicate) for cell in ("a", "b") for replicate in range(25)]


def _draw(key):  # type: ignore[no-untyped-def]
    return np.random.default_rng([ord(key[0]), key[1]]).normal(size=7)


def _fit(key, drawn):  # type: ignore[no-untyped-def]
    return (key, float(drawn.mean()), float(drawn.std()))


def _singular_on(bad):  # type: ignore[no-untyped-def]
    def fit(key, drawn):  # type: ignore[no-untyped-def]
        if key in bad:
            np.linalg.inv(np.zeros((2, 2)))
        return _fit(key, drawn)

    return fit


def _call(keys, fit_one, **options):  # type: ignore[no-untyped-def]
    options.setdefault("n_jobs", 2)
    options.setdefault("checkpoint", None)
    return fit_replicates(
        keys,
        fit_one,
        draw=_draw,
        label=options.pop("label", "test"),
        implementation="subject",
        cell_of=lambda key: key[0],
        replicate_of=lambda key: key[1],
        **options,
    )


def _reference(keys):  # type: ignore[no-untyped-def]
    return map_parallel(lambda key: _fit(key, _draw(key)), [(key,) for key in keys], n_jobs=1)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_without_failure_the_values_are_map_parallels(n_jobs: int) -> None:
    outcomes = _call(KEYS, _fit, n_jobs=n_jobs)
    assert outcomes.fitted == _reference(KEYS)
    assert outcomes.failed == []
    assert outcomes.failures.empty


def test_the_two_call_split_keeps_key_order() -> None:
    # A deliberate-mutation control: the split runs the prefix of each cell before the rest,
    # so values that came back in run order would interleave the cells.
    outcomes = _call(KEYS, _fit, _prefix=1)
    assert [value[0] for value in outcomes.fitted] == KEYS
    run_order = [*(key for key in KEYS if key[1] == 0), *(key for key in KEYS if key[1] != 0)]
    assert [value[0] for value in outcomes.fitted] != run_order


def test_a_recorded_failure_keeps_the_rest_and_says_why() -> None:
    outcomes = _call(KEYS, _singular_on({("b", 3)}), seed_of=lambda key: 100 + key[1])
    assert outcomes.failed == [KEYS.index(("b", 3))]
    assert outcomes.fitted[outcomes.failed[0]] is None
    assert list(outcomes.failures.columns) == list(FAILURE_FIELDS) == list(FAILURE_COLUMNS)
    record = outcomes.failures.iloc[0].to_dict()
    assert record == {
        "implementation": "subject",
        "group_id": "test/b/r000000003",
        "scenarios": "b",
        "replicates": "3",
        "attempt": 1,
        "class": "fitting_failure",
        "stage": "cleverly fit",
        "call": "numpy.linalg._linalg:_raise_linalgerror_singular",
        "message": "LinAlgError: Singular matrix",
        "seed": "103",
    }
    assert outcomes.values == [
        value for key, value in zip(KEYS, _reference(KEYS), strict=True) if key != ("b", 3)
    ]


def test_on_failure_supplies_the_failed_keys_value_from_its_draw() -> None:
    outcomes = _call(
        KEYS, _singular_on({("a", 4)}), on_failure=lambda key, drawn: ("drawn", drawn.sum())
    )
    assert outcomes.fitted[4] == ("drawn", _draw(("a", 4)).sum())


def test_a_rejected_row_is_an_invalid_result() -> None:
    outcomes = _call(
        KEYS, _fit, validate=lambda value: "non-finite estimate" if value[0] == ("a", 9) else None
    )
    record = outcomes.failures.iloc[0]
    assert (record["class"], record["stage"], record["message"]) == (
        "invalid_result",
        "row check",
        "non-finite estimate",
    )


@pytest.mark.parametrize(
    "error",
    [
        TypeError("bug"),
        KeyError("bug"),
        ValueError("ours"),
        CapabilityError("no", reason=RefusalReason.INVALID_DECLARATION),
    ],
    ids=lambda error: type(error).__name__,
)
def test_a_non_recordable_error_stops_the_run_with_its_class(error: BaseException) -> None:
    def fit(key, drawn):  # type: ignore[no-untyped-def]
        if key == ("a", 5):
            raise error
        return _fit(key, drawn)

    with pytest.raises(type(error)):
        _call(KEYS, fit)


def test_an_error_in_the_draw_stops_the_run() -> None:
    def draw(key):  # type: ignore[no-untyped-def]
        raise np.linalg.LinAlgError("a law defect")

    with pytest.raises(np.linalg.LinAlgError):
        fit_replicates(
            KEYS,
            _fit,
            draw=draw,
            n_jobs=1,
            label="test",
            implementation="subject",
            cell_of=lambda key: key[0],
            replicate_of=lambda key: key[1],
            checkpoint=None,
        )


def test_the_systematic_stop_reads_each_cell_and_needs_twenty() -> None:
    nineteen = {("a", replicate) for replicate in range(19)}
    outcomes = _call(KEYS, _singular_on(nineteen))
    assert len(outcomes.failed) == 19
    with pytest.raises(SystematicFailure, match="the first 20 replicates of a failed"):
        _call(KEYS, _singular_on({("a", replicate) for replicate in range(20)}))


def test_every_failed_key_stops_the_run() -> None:
    few = [("a", replicate) for replicate in range(3)]
    with pytest.raises(RuntimeError, match="every replicate of test failed"):
        _call(few, _singular_on(set(few)))


def test_a_checkpointed_run_resumes_without_refitting(tmp_path: Path) -> None:
    calls = tmp_path / "calls"
    calls.mkdir()

    def fit(key, drawn):  # type: ignore[no-untyped-def]
        (calls / f"{key[0]}{key[1]}-{os.getpid()}-{len(list(calls.iterdir()))}").touch()
        return _fit(key, drawn)

    root = tmp_path / "checkpoints"
    first = _call(KEYS, fit, checkpoint=root)
    assert len(list(calls.iterdir())) == len(KEYS)
    second = _call(KEYS, fit, checkpoint=root)
    assert len(list(calls.iterdir())) == len(KEYS)
    assert second.fitted == first.fitted == _reference(KEYS)
    assert second.reused == len(KEYS)


def _killing(flags: Path, victims: set[tuple[str, int]], times: int):  # type: ignore[no-untyped-def]
    def fit(key, drawn):  # type: ignore[no-untyped-def]
        if key in victims:
            flag = flags / f"{key[0]}{key[1]}"
            count = int(flag.read_text()) if flag.exists() else 0
            if count < times:
                flag.write_text(str(count + 1))
                os._exit(1)
        return _fit(key, drawn)

    return fit


@pytest.mark.parametrize("n_jobs", [1, 3])
def test_a_killed_worker_costs_one_more_attempt_alone(tmp_path: Path, n_jobs: int) -> None:
    flags = tmp_path / "flags"
    flags.mkdir()
    outcomes = _call(
        KEYS,
        _killing(flags, {("a", 2), ("b", 21)}, times=1),
        n_jobs=n_jobs,
        checkpoint=tmp_path / "checkpoints",
    )
    assert outcomes.fitted == _reference(KEYS)
    assert outcomes.failed == []


def test_a_replicate_killed_alone_stops_the_run(tmp_path: Path) -> None:
    flags = tmp_path / "flags"
    flags.mkdir()
    with pytest.raises(KilledReplicate, match="replicate 2 of test"):
        _call(KEYS, _killing(flags, {("a", 2)}, times=2), checkpoint=tmp_path / "c")


def test_memory_exhaustion_is_a_kill_not_a_record(tmp_path: Path) -> None:
    flags = tmp_path / "flags"
    flags.mkdir()

    def fit(key, drawn):  # type: ignore[no-untyped-def]
        flag = flags / f"{key[0]}{key[1]}"
        if key == ("b", 7) and not flag.exists():
            flag.touch()
            raise MemoryError
        return _fit(key, drawn)

    outcomes = _call(KEYS, fit, checkpoint=tmp_path / "c")
    assert outcomes.failed == []
    assert outcomes.fitted == _reference(KEYS)
    # Outside the driver a MemoryError is fatal, because there is no worker to lose.
    with pytest.raises(MemoryError):
        _call(KEYS, lambda key, drawn: (_ for _ in ()).throw(MemoryError()), n_jobs=1)


def test_a_stale_marker_from_a_killed_driver_runs_its_key_alone(tmp_path: Path) -> None:
    root = tmp_path / "c"
    _call(KEYS[:3], _fit, checkpoint=root)
    directory = root / "subject" / "test"
    stored = sorted(directory.glob("*.pkl.gz"))[0]
    ident = stored.name.removesuffix(".pkl.gz")
    stored.unlink()
    (directory / f"{ident}.started").write_text("1\n")
    outcomes = _call(KEYS[:3], _fit, checkpoint=root)
    assert outcomes.fitted == _reference(KEYS[:3])
    assert (directory / f"{ident}.kills").read_text().strip() == "1"
    assert not list(directory.glob("*.started"))


def test_a_label_is_used_once_per_run(tmp_path: Path) -> None:
    with checkpoints(tmp_path):
        _call(KEYS[:2], _fit, checkpoint="ambient")
        with pytest.raises(ValueError, match="used twice"):
            _call(KEYS[:2], _fit, checkpoint="ambient")
    assert replication.checkpoint_root() is None


def _raised(function):  # type: ignore[no-untyped-def]
    try:
        function()
    except BaseException as error:
        return error
    raise AssertionError("nothing was raised")


class TestTheClassifier:
    def test_listed_fitting_failures_are_recorded(self) -> None:
        for error in (DataError("x"), ZeroDivisionError("x"), OverflowError("x")):
            assert recordable(error)
        assert recordable(_raised(lambda: np.linalg.inv(np.zeros((2, 2)))))

    def test_a_library_plain_value_error_is_recorded(self) -> None:
        from sklearn.linear_model import LogisticRegression

        error = _raised(lambda: LogisticRegression().fit(np.ones((4, 1)), [1, 1, 1, 1]))
        assert type(error) is ValueError
        assert recordable(error)
        assert failure_call(error).startswith("sklearn.")

    def test_a_library_value_error_subclass_is_fatal(self) -> None:
        from sklearn.linear_model import LogisticRegression

        error = _raised(lambda: LogisticRegression(C="large").fit(np.ones((4, 1)), [0, 1, 0, 1]))
        assert type(error).__name__ == "InvalidParameterError"
        assert not recordable(error)

    def test_cleverly_runtime_errors_and_subclasses_are_fatal(self) -> None:
        assert not recordable(_raised(lambda: (_ for _ in ()).throw(RuntimeError("ours"))))
        assert not recordable(NotFittedError("x"))
        assert not recordable(CapabilityError("x", reason=RefusalReason.INVALID_DECLARATION))

    def test_a_numpy_error_raised_in_c_under_our_frame_is_fatal(self) -> None:
        def ours() -> None:
            np.ones(3).reshape(2, 2)

        error = _raised(ours)
        assert type(error) is ValueError
        assert failure_call(error).endswith(":ours")
        assert not recordable(error)

    def test_an_explicit_translation_is_read_as_the_outer_class(self) -> None:
        def translated() -> None:
            try:
                np.linalg.inv(np.zeros((2, 2)))
            except np.linalg.LinAlgError as error:
                raise RuntimeError("translated") from error

        assert not recordable(_raised(translated))


_ROW = {
    "scenario": "law",
    "estimand": "ate",
    "truth": 0.0,
    "estimate": 0.1,
    "inference_estimate": 0.1,
    "std_error": 0.1,
    "ci_lower": -0.2,
    "ci_upper": 0.4,
    "covered": 1,
}


class TestRowRules:
    """``invalid_rows`` applies the reference harness's ``study_invalid`` rules."""

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"estimate": float("nan")}, "non-finite estimate for ate of law (row 2)"),
            ({"std_error": float("inf")}, "non-finite std_error"),
            ({"std_error": 0.0}, "non-positive std_error"),
            ({"ci_lower": 0.5}, "ci_lower above ci_upper"),
            ({"covered": 0}, "covered disagrees with the interval and truth"),
        ],
    )
    def test_each_rule_names_the_first_broken_row(self, change: dict, message: str) -> None:
        rows = [_ROW, {**_ROW, **change}]
        broken = replication.invalid_rows(rows)
        assert broken is not None and broken.startswith(message)
        assert replication.invalid_rows(pd.DataFrame(rows)) == broken

    def test_only_a_withheld_row_may_lack_both_limits(self) -> None:
        absent = {**_ROW, "ci_lower": float("nan"), "ci_upper": float("nan"), "covered": 0}
        assert replication.invalid_rows([{**absent, "withheld": 1}]) is None
        for broken in (absent, {**absent, "withheld": 1, "ci_lower": 0.0}):
            message = replication.invalid_rows([broken])
            assert message is not None and message.startswith("ci_lower above ci_upper")

    def test_sound_rows_and_absent_columns_break_nothing(self) -> None:
        assert replication.invalid_rows([_ROW, _ROW]) is None
        assert replication.invalid_rows([{"estimate": 1.0}]) is None
        assert replication.invalid_rows([]) is None

    def test_the_primary_loop_leaves_a_coverage_disagreement_to_stop_the_run(self) -> None:
        # The study computes a subject row's ``covered``, so a disagreement is its own defect:
        # ``fit_primary`` must keep the row for ``validate_replicates`` rather than record it.
        broken = {**_ROW, "covered": 0}
        assert replication.invalid_rows([broken]) is not None
        outcomes = replication.fit_primary(
            [("law", 0)],
            lambda key, drawn: [broken],
            draw=lambda key: None,
            n_jobs=1,
            implementation="cleverly",
            rows_at=None,
        )
        assert outcomes.failures.empty
        assert outcomes.fitted == [[broken]]


def test_induced_records_name_the_subject_group() -> None:
    from tests.studies.evidence import failures
    from tests.studies.evidence.registry import StudyRecord

    record = StudyRecord(
        name="x",
        slug="x",
        artifacts=Path("."),
        document="x.md",
        anchor="x",
        scenarios={"law": ("ate",)},
        replicates=10,
        n=50,
        seed=1,
        reference="R ref",
        comparison="matching implementation",
    )
    outcomes = _call(KEYS, _singular_on({("a", 4)}), seed_of=lambda key: 7)
    subject = outcomes.failures.assign(scenarios="law")
    induced = failures.induced(subject, record=record)
    assert induced.loc[0, ["implementation", "class", "stage", "seed", "replicates"]].tolist() == [
        "R ref",
        failures.PAIRED_INPUT_MISSING,
        "subject fit",
        "7",
        "4",
    ]
    assert "test/a/r000000004" in induced.loc[0, "message"]
    with pytest.raises(ValueError, match="no reference"):
        failures.induced(
            subject, record=dataclasses.replace(record, reference=None, comparison=None)
        )


# ---- fit_properties (RM39 part b2) -----------------------------------------------------------

#: Two property fit sets: a key ``(fit, replicate)`` writes one row per cell of its fit set.
PROPERTY_CELLS = {"a": ("fam/a_left", "fam/a_right"), "b": ("fam/b",)}
PROPERTY_KEYS = [(fit, replicate) for fit in ("a", "b") for replicate in range(25)]


def _property_rows(key, drawn):  # type: ignore[no-untyped-def]
    return [
        {
            "property": name.split("/")[0],
            "cell": name.split("/")[1],
            "replicate": key[1],
            "estimate": float(drawn.mean()),
            "std_error": 0.1,
        }
        for name in PROPERTY_CELLS[key[0]]
    ]


def _mean_of(drawn):  # type: ignore[no-untyped-def]
    return float(np.mean(drawn))


def _property_singular_on(bad):  # type: ignore[no-untyped-def]
    def fit(key, drawn):  # type: ignore[no-untyped-def]
        if key in bad:
            np.linalg.inv(np.zeros((2, 2)))
        return _property_rows(key, drawn)

    return fit


def _properties(keys, fit_one, **options):  # type: ignore[no-untyped-def]
    options.setdefault("n_jobs", 2)
    options.setdefault("checkpoint", None)
    options.setdefault("draw", _draw)
    return replication.fit_properties(
        keys,
        fit_one,
        cells_of=options.pop("cells_of", lambda key: PROPERTY_CELLS[key[0]]),
        cell_of=lambda key: key[0],
        replicate_of=lambda key: key[1],
        **options,
    )


class TestFitProperties:
    def test_without_failure_the_values_are_map_parallels(self) -> None:
        expected = map_parallel(
            lambda key: _property_rows(key, _draw(key)), [(key,) for key in PROPERTY_KEYS], n_jobs=1
        )
        assert _properties(PROPERTY_KEYS, _property_rows) == expected

    def test_a_multi_cell_record_names_every_cell_the_key_writes(self) -> None:
        with replication.recording("subject") as recorded:
            values = _properties(PROPERTY_KEYS, _property_singular_on({("a", 3)}))
        assert len(values) == len(PROPERTY_KEYS) - 1
        failures = recorded.failures
        assert failures is not None and len(failures) == 1
        record = failures.iloc[0]
        assert record["implementation"] == "subject"
        assert record["group_id"] == "properties/a/r000000003"
        assert record["scenarios"] == "fam/a_left;fam/a_right"
        assert record["replicates"] == "3"
        assert record["class"] == "fitting_failure"
        assert recorded.labels == ["properties"]

    def test_p37_a_lost_key_s_witness_is_its_regenerated_draw_s_statistic(self) -> None:
        """D3'f: every key of a cell that lost a replicate reports its draw's statistic."""
        witness = replication.Witness("mean draw", _mean_of)
        with replication.recording("subject", witness=witness) as recorded:
            _properties(PROPERTY_KEYS, _property_singular_on({("a", 3)}))
        values = recorded.witness_values
        assert values is not None
        assert list(values.columns) == list(replication.WITNESS_COLUMNS)
        assert set(values["cell"]) == {"a_left", "a_right"}
        assert len(values) == 2 * 25
        lost = values.loc[values["replicate"] == 3, "value"]
        assert set(lost) == {_mean_of(_draw(("a", 3)))}
        assert set(values["statistic"]) == {"mean draw"}

    def test_p37_a_loop_with_no_separate_draw_reports_nan_and_its_reason(self) -> None:
        witness = replication.Witness("mean draw", _mean_of)
        with replication.recording("subject", witness=witness) as recorded:
            _properties(
                PROPERTY_KEYS,
                lambda key, drawn: _property_singular_on({("b", 4)})(key, _draw(key)),
                draw=None,
            )
        values = recorded.witness_values
        assert values is not None and values["value"].isna().all()
        assert set(values["statistic"]) == {replication.DRAW_NOT_SEPARABLE}

    def test_a_run_without_a_failure_has_no_witness_values(self) -> None:
        witness = replication.Witness("mean draw", _mean_of)
        with replication.recording("subject", witness=witness) as recorded:
            _properties(PROPERTY_KEYS, _property_rows)
        assert recorded.witness_values is None

    def test_a_failure_with_no_collector_stops_the_run(self) -> None:
        with pytest.raises(RuntimeError, match="outside the regeneration driver"):
            _properties(PROPERTY_KEYS, _property_singular_on({("b", 4)}))

    def test_rows_that_are_not_the_declared_cells_stop_the_run_at_once(self) -> None:
        # A deliberate mutation of cells_of: the key writes two cells and declares one.
        with pytest.raises(replication.CellsOfMismatch, match="a_right"):
            _properties(PROPERTY_KEYS, _property_rows, cells_of=lambda key: ("fam/a_left",))

    def test_a_derived_control_is_named_but_never_returned(self) -> None:
        derived = {"fam/b": ("fam/b_control",)}

        def cells(key):  # type: ignore[no-untyped-def]
            return (*PROPERTY_CELLS[key[0]], *(derived["fam/b"] if key[0] == "b" else ()))

        with replication.recording("subject") as recorded:
            values = _properties(
                PROPERTY_KEYS,
                _property_singular_on({("b", 2)}),
                cells_of=cells,
                derived=derived,
            )
        assert len(values) == len(PROPERTY_KEYS) - 1
        assert recorded.failures is not None
        assert recorded.failures.iloc[0]["scenarios"] == "fam/b;fam/b_control"
        # Without the declaration, the control is a cell the worker never wrote.
        with pytest.raises(replication.CellsOfMismatch, match="b_control"):
            _properties(PROPERTY_KEYS, _property_rows, cells_of=cells)
        # A control named without its base is refused before any fit runs.
        with pytest.raises(ValueError, match="without the base"):
            _properties(
                PROPERTY_KEYS,
                _property_rows,
                cells_of=lambda key: ("fam/b_control",),
                derived=derived,
            )

    def test_rows_at_reads_a_tuple_return_and_its_rows_are_checked(self) -> None:
        def fit(key, drawn):  # type: ignore[no-untyped-def]
            rows = _property_rows(key, drawn)
            if key == ("a", 7):
                rows[1] = {**rows[1], "std_error": float("nan")}
            return (rows, {"diagnostic": key[1]})

        with replication.recording("subject") as recorded:
            values = _properties(PROPERTY_KEYS, fit, rows_at=0)
        assert len(values) == len(PROPERTY_KEYS) - 1
        assert values[0][1] == {"diagnostic": 0}
        failures = recorded.failures
        assert failures is not None
        record = failures.iloc[0]
        assert (record["class"], record["stage"]) == ("invalid_result", "row check")
        assert record["message"].startswith("non-finite std_error")

    def test_an_extra_rule_is_an_invalid_result(self) -> None:
        def lost_draws(rows: pd.DataFrame) -> str | None:
            replicate = int(rows["replicate"].iloc[0])
            return "the bootstrap lost 3 draws" if replicate == 11 else None

        with replication.recording("subject") as recorded:
            _properties(PROPERTY_KEYS, _property_rows, extra=lost_draws)
        failures = recorded.failures
        assert failures is not None
        assert set(failures["message"]) == {"the bootstrap lost 3 draws"}
        assert set(failures["class"]) == {"invalid_result"}
        assert len(failures) == 2  # replicate 11 of each fit set

    def test_a_recorded_replication_failure_keeps_its_own_call(self) -> None:
        from cleverly.validation import ReplicationFailure

        def fit(key, drawn):  # type: ignore[no-untyped-def]
            if key == ("b", 5):
                raise replication._Recorded(
                    ReplicationFailure(5, 99, "LinAlgError", "Singular matrix", "numpy.linalg:inv")
                )
            return _property_rows(key, drawn)

        with replication.recording("subject") as recorded:
            _properties(PROPERTY_KEYS, fit, seed_of=lambda key: 99)
        failures = recorded.failures
        assert failures is not None
        record = failures.iloc[0]
        assert (record["class"], record["call"], record["message"], record["seed"]) == (
            "fitting_failure",
            "numpy.linalg:inv",
            "LinAlgError: Singular matrix",
            "99",
        )

    def test_the_systematic_prefix_reads_each_fit_set(self) -> None:
        nineteen = {("a", replicate) for replicate in range(19)}
        with replication.recording("subject") as recorded:
            _properties(PROPERTY_KEYS, _property_singular_on(nineteen))
        assert recorded.failures is not None and len(recorded.failures) == 19
        twenty = {("a", replicate) for replicate in range(20)}
        with replication.recording("subject"), pytest.raises(SystematicFailure, match="of a"):
            _properties(PROPERTY_KEYS, _property_singular_on(twenty))

    def test_an_error_in_the_sampler_stops_the_run(self) -> None:
        # p17: a law defect that raises a recorded class is not a counted failure (F5).
        def sampler(key):  # type: ignore[no-untyped-def]
            if key == ("b", 6):
                raise np.linalg.LinAlgError("a Cholesky in the sampler")
            return _draw(key)

        with replication.recording("subject"), pytest.raises(np.linalg.LinAlgError):
            _properties(PROPERTY_KEYS, _property_rows, draw=sampler)

    def test_a_label_is_used_once_per_recording(self) -> None:
        with replication.recording("subject") as recorded:
            _properties(PROPERTY_KEYS[:2], _property_rows)
            _properties(PROPERTY_KEYS[:2], _property_rows, label="properties/side")
            with pytest.raises(ValueError, match="used twice"):
                _properties(PROPERTY_KEYS[:2], _property_rows, label="properties/side")
        assert recorded.labels == ["properties", "properties/side"]
        assert recorded.failures is None


#: The columns of :class:`TestRowColumns`: ``flag`` is missing in the first keys and a number
#: after, ``note`` text in some rows and absent in the rest, ``dropped`` is never published.
ROW_COLUMNS = ["property", "cell", "replicate", "estimate", "flag", "note", "count"]


def _mixed_rows(position: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for cell in ("b", "a"):
        row: dict[str, object] = {
            "property": "fam",
            "cell": cell,
            "replicate": position // 2,
            "estimate": position + 0.25,
            "flag": None if position < 3 else float(position),
            "count": position,
            "dropped": "x",
        }
        if position % 3 == 0:
            row["note"] = "" if position % 2 else f"note {position}"
        rows.append(row)
    return rows


class TestRowColumns:
    """The collector's frame is the one frame of every row in key order, sorted as published."""

    @pytest.mark.parametrize("batch", [1, 3, 1_000])
    @pytest.mark.parametrize(
        "sort_by",
        [None, ["property", "cell", "replicate"], ["cell"], ["note", "flag", "cell"]],
    )
    def test_the_frame_is_one_frame_of_every_row(
        self, batch: int, sort_by: list[str] | None
    ) -> None:
        values = {position: _mixed_rows(position) for position in range(12)}
        expected = pd.DataFrame([row for position in range(12) for row in values[position]])
        expected = expected.reindex(columns=ROW_COLUMNS)
        if sort_by is not None:
            expected = expected.sort_values(sort_by, ignore_index=True)
        collected = replication.RowColumns(ROW_COLUMNS, sort_by, batch=batch)
        # Keys finish out of order, as the systematic prefix runs first.
        for position in [5, 0, 11, 2, 1, 3, 10, 4, 9, 6, 8, 7]:
            collected.add(position, values[position])
        frame = collected.frame()
        pd.testing.assert_frame_equal(frame, expected, check_exact=True)
        assert list(frame.dtypes) == list(expected.dtypes)

    def test_a_column_that_changes_type_between_batches_takes_the_whole_frame_s_type(self) -> None:
        # Deliberate mutation control: joining the batches by ``pd.concat`` alone gives the
        # first two ``flag`` pieces (all missing) object dtype and the column object, not float.
        collected = replication.RowColumns(ROW_COLUMNS, None, batch=1)
        for position in range(6):
            collected.add(position, _mixed_rows(position))
        pieces = [columns["flag"] for _, columns in collected._batches]
        assert pd.concat(pieces, ignore_index=True).dtype == object
        assert collected.frame()["flag"].dtype == np.float64

    def test_a_row_mapping_a_tuple_value_and_no_rows(self) -> None:
        collected = replication.RowColumns(["cell", "replicate"], ["cell"], rows_at=1)
        collected.add(1, ("diagnostic", {"cell": "b", "replicate": 1}))
        collected.add(0, ("diagnostic", [{"cell": "a", "replicate": 0}]))
        assert collected.frame().to_dict("records") == [
            {"cell": "a", "replicate": 0},
            {"cell": "b", "replicate": 1},
        ]
        empty = replication.RowColumns(["cell", "replicate"], ["cell"]).frame()
        expected = pd.DataFrame([]).reindex(columns=["cell", "replicate"]).sort_values(["cell"])
        pd.testing.assert_frame_equal(empty, expected.reset_index(drop=True))
        with pytest.raises(TypeError, match="not a frame"):
            replication.RowColumns(["cell"]).add(0, pd.DataFrame({"cell": ["a"]}))


def _property_frame(keys, fit_one, **options):  # type: ignore[no-untyped-def]
    options.setdefault("n_jobs", 2)
    options.setdefault("checkpoint", None)
    options.setdefault("draw", _draw)
    return replication.fit_property_rows(
        keys,
        fit_one,
        columns=["property", "cell", "replicate", "estimate", "std_error"],
        sort_by=["property", "cell", "replicate"],
        cells_of=lambda key: PROPERTY_CELLS[key[0]],
        cell_of=lambda key: key[0],
        replicate_of=lambda key: key[1],
        **options,
    )


def _published(values):  # type: ignore[no-untyped-def]
    rows = pd.DataFrame([row for value in values for row in value])
    return rows.reindex(
        columns=["property", "cell", "replicate", "estimate", "std_error"]
    ).sort_values(["property", "cell", "replicate"], ignore_index=True)


class TestFitPropertyRows:
    def test_the_frame_is_the_published_frame_of_fit_properties(self, tmp_path: Path) -> None:
        fit = _property_singular_on({("a", 3), ("b", 24)})
        with replication.recording("subject") as recorded:
            values = _properties(PROPERTY_KEYS, fit)
        with replication.recording("subject") as again:
            frame = _property_frame(PROPERTY_KEYS, fit, checkpoint=tmp_path / "c")
        pd.testing.assert_frame_equal(frame, _published(values), check_exact=True)
        assert recorded.failures is not None and again.failures is not None
        pd.testing.assert_frame_equal(again.failures, recorded.failures)
        # A rerun reads every key from its checkpoint and builds the same frame.
        with replication.recording("subject"):
            resumed = _property_frame(PROPERTY_KEYS, fit, checkpoint=tmp_path / "c")
        pd.testing.assert_frame_equal(resumed, frame, check_exact=True)

    def test_a_killed_worker_collects_each_key_once(self, tmp_path: Path) -> None:
        flags = tmp_path / "flags"
        flags.mkdir()

        def fit(key, drawn):  # type: ignore[no-untyped-def]
            flag = flags / f"{key[0]}{key[1]}"
            if key == ("a", 21) and not flag.exists():
                flag.touch()
                os._exit(1)
            return _property_rows(key, drawn)

        frame = _property_frame(PROPERTY_KEYS, fit, n_jobs=3, checkpoint=tmp_path / "c")
        assert (flags / "a21").exists()
        expected = _published(_properties(PROPERTY_KEYS, _property_rows))
        pd.testing.assert_frame_equal(frame, expected, check_exact=True)
