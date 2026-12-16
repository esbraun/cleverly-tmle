"""The X141 C1 equivalence hook detects what it claims to (C1 design review 1, M7).

Each test fits one small public adaptive TMLE with the hook installed. The first shows every
call recorded and matching; the deliberate mutations then show that a dropped column, a
perturbed dictionary value and a candidate refusal each record a mismatch, and the summary
tests show the replicate rule, the latest-record dedup and the completeness check.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly.estimators._working_basis as working_basis
import cleverly.estimators.atmle as atmle
from cleverly import (
    AdaptiveTMLEMethod,
    CausalStudy,
    CrossFitting,
    ModelSpec,
    TrialATE,
    TrialWithExternalData,
)
from cleverly.exceptions import NO_ALTERNATIVE, CapabilityError, RefusalReason
from tests.canonical import atmle_equivalence as hook


def _frame(n: int = 600, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    s = rng.binomial(1, 0.5, n)
    w = rng.normal(size=(n, 2))
    a = np.where(s == 1, rng.binomial(1, 0.5, n), rng.binomial(1, 0.3, n))
    y = 1.0 + a + w[:, 0] + 0.5 * (1 - s) * (1 + a) * (1 + w[:, 1]) + rng.normal(size=n)
    return pd.DataFrame({"Y": y, "A": a, "W1": w[:, 0], "W2": w[:, 1], "S": s})


def _fit(frame: pd.DataFrame) -> Any:
    method = AdaptiveTMLEMethod(
        form="cv",
        models=ModelSpec(
            outcome_learner=LinearRegression(), treatment_learner=LogisticRegression()
        ),
        cross_fitting=CrossFitting(n_folds=3, learner_folds=3),
    ).with_overrides(random_state=11)
    design = TrialWithExternalData(outcome="Y", treatment="A", adjustment=["W1", "W2"], source="S")
    return CausalStudy(frame, design=design).identify(TrialATE(population="trial")).estimate(method)


@pytest.fixture
def hooked(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """Install the hook after the test's own mutations; yields the replicate's calls."""
    monkeypatch.delenv(hook.ENVIRONMENT, raising=False)
    yield hook.begin(["test"])
    hook.uninstall()


def _install_and_fit(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    hook.install()
    try:
        _fit(_frame())
    finally:
        hook.uninstall()
    return calls


def test_every_call_is_recorded_and_matches(hooked: list[dict[str, Any]]) -> None:
    calls = _install_and_fit(hooked)
    kinds = [call["kind"] for call in calls]
    # Three cross-fitting folds, each one dictionary and two selections.
    assert kinds.count("dictionary") == 3 and kinds.count("selection") == 6
    assert all(call["match"] for call in calls), [c["reasons"] for c in calls]
    values = [v for c in calls if c["kind"] == "dictionary" for v in c["values_relative"].values()]
    assert values and max(values) <= hook.VALUE_TOLERANCE
    assert hook.line_matches(None, calls)
    # Each selection call counts its paths' work: the homotopy followed knots and its
    # candidates were accepted, and on continuous covariates no point is flagged non-unique.
    selections = [c for c in calls if c["kind"] == "selection"]
    for call in selections:
        assert set(call["counts"]) == {*hook.PATH_COUNTERS, *hook.COUNTED}
        assert call["counts"]["knots"] > 0 and call["counts"]["raw_accepts"] > 0
        assert call["non_unique"] == 0
    # The hook put the shipped functions back.
    assert atmle.select_working_model is not None
    assert atmle.WorkingDictionary is working_basis.WorkingDictionary
    assert atmle._RLoss.path.__name__ == "path"


def test_the_non_unique_flag_reads_the_equicorrelation_set() -> None:
    # A duplicated column: at a solution using one copy, the other copy is in E, so
    # rank(G_EE) < |E| although the active block is full rank. Without the duplicate the
    # same flag is clear (the control).
    rng = np.random.default_rng(0)
    z = rng.normal(size=(200, 6))
    y = z[:, 0] + 0.5 * z[:, 1] + rng.normal(size=200)
    for duplicated, flagged in ((False, False), (True, True)):
        x = np.column_stack([z, z[:, 0]]) if duplicated else z
        gram, linear = x.T @ x / 200, x.T @ y / 200
        penalty = 0.1 * float(np.max(np.abs(linear)))
        solution = atmle._lasso(gram, linear, penalty, np.zeros(x.shape[1]))
        assert np.count_nonzero(solution[[0, -1]] if duplicated else solution[:1]) == 1
        assert hook.non_unique(gram, linear, penalty, solution) is flagged


def test_the_flag_marks_differing_optimal_solutions() -> None:
    # Test 7b of the X141 F2 plan: where the homotopy and feature-sign search reach different
    # optimal points of a design with a duplicate and a sum column, both are flagged; on the
    # independent columns alone no point is (the control).
    from tests.unit.test_atmle_streamed import non_unique_paths

    gram, linear, grid, points = non_unique_paths()
    differing = [(lam, mine, x) for lam, mine, x in points if np.linalg.norm(mine - x) > 1e-9]
    assert differing
    for lam, mine, x in differing:
        assert hook.non_unique(gram, linear, lam, mine)
        assert hook.non_unique(gram, linear, lam, x)
    independent = np.arange(12)
    sub_gram, sub_linear = gram[np.ix_(independent, independent)], linear[independent]
    alone = atmle._homotopy_path(sub_gram, sub_linear, grid)
    assert not any(
        hook.non_unique(sub_gram, sub_linear, float(lam), point)
        for lam, point in zip(grid, alone.solutions, strict=True)
    )


def test_the_flag_keeps_active_columns_off_the_penalty_in_e() -> None:
    # An accepted point meets the optimality conditions only to the path's tolerance, so an
    # active column's |r| can sit further from the penalty than 1e-9 of it. Witness: the
    # duplicated column's coefficient moved so both copies sit 1e-7 of the penalty inside it,
    # within a tolerance of 1e-8 of lambda_max. E keeps the active column and the duplicate,
    # so the point is flagged; E from |r| >= lambda (1 - 1e-9) alone misses both (control).
    import scipy.linalg

    rng = np.random.default_rng(0)
    z = rng.normal(size=(300, 6))
    x = np.column_stack([z, z[:, 0]])
    y = z[:, 0] + 0.5 * z[:, 1] + rng.normal(size=300)
    gram, linear = x.T @ x / 300, x.T @ y / 300
    top = float(np.max(np.abs(linear)))
    penalty = 1e-3 * top
    solution = atmle._lasso(gram, linear, penalty, np.zeros(7))
    # Any split of the weight between the copies is optimal; keep it all on column 0.
    solution[0], solution[6] = solution[0] + solution[6], 0.0
    assert solution[0] != 0.0
    moved = solution.copy()
    moved[0] += np.sign(solution[0]) * 1e-7 * penalty / gram[0, 0]
    r = linear - gram @ moved
    assert 1e-9 * penalty < penalty - abs(r[0]) < 1e-8 * top
    assert penalty - abs(r[6]) > 1e-9 * penalty
    assert hook.non_unique(gram, linear, penalty, moved, 1e-8 * top)
    narrow = np.flatnonzero(np.abs(r) >= penalty * (1.0 - hook.EQUICORRELATION))
    block = gram[np.ix_(narrow, narrow)]
    _, _, rank, _ = scipy.linalg.lapack.dpstrf(block, tol=1e-12 * float(np.max(np.diag(block))))
    assert rank == narrow.size


def test_a_dropped_selected_column_is_a_mismatch(
    hooked: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    shipped = atmle.select_working_model

    def dropped(*args: Any) -> Any:
        selection = shipped(*args)
        if selection.selected.size > args[3]:
            return dataclasses.replace(selection, selected=selection.selected[:-1])
        return dataclasses.replace(selection, selected=np.append(selection.selected, args[3]))

    monkeypatch.setattr(atmle, "select_working_model", dropped)
    calls = _install_and_fit(hooked)
    selections = [c for c in calls if c["kind"] == "selection"]
    assert selections and not any(c["match"] for c in selections)
    assert all("selected set" in c["reasons"] for c in selections)


def test_a_perturbed_dictionary_value_is_a_mismatch(
    hooked: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    shipped = working_basis.WorkingDictionary.phi

    def perturbed(self: Any, covariates: Any, columns: Any = None) -> Any:
        out = shipped(self, covariates, columns)
        out[:, -1] += 1e-9
        return out

    monkeypatch.setattr(working_basis.WorkingDictionary, "phi", perturbed)
    calls = _install_and_fit(hooked)
    dictionaries = [c for c in calls if c["kind"] == "dictionary"]
    assert dictionaries and not any(c["match"] for c in dictionaries)
    assert all("phi values" in c["reasons"] for c in dictionaries)


def test_a_candidate_refusal_is_recorded_and_fails_the_replicate(
    hooked: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuses(*args: Any) -> Any:
        raise CapabilityError(
            "injected", reason=RefusalReason.IMPLEMENTATION_GAP, alternative=NO_ALTERNATIVE
        )

    monkeypatch.setattr(atmle, "select_working_model", refuses)
    with pytest.raises(Exception):  # noqa: B017 - the public fit wraps the refusal
        _install_and_fit(hooked)
    refused = [c for c in hooked if "candidate_error" in c]
    assert refused and not refused[0]["match"]
    assert refused[0]["candidate_error"].startswith("CapabilityError")
    assert refused[0]["reasons"] == ["candidate refused"]
    assert not hook.line_matches("CapabilityError('injected')", hooked)


def _line(key: list[int], match: bool, written: int, error: str | None = None) -> str:
    return json.dumps(
        {
            "study": "s",
            "key": key,
            "written_ns": written,
            "error": error,
            "calls": [{"kind": "dictionary", "match": match, "values_relative": {"phi": 0.0}}],
            "match": match and error is None,
        }
    )


def test_the_summary_keeps_the_latest_record_and_checks_completeness(tmp_path: Path) -> None:
    # The stale mismatching line sorts last by file name but was written first.
    (tmp_path / "1.jsonl").write_text(_line([0], True, 20) + "\n" + _line([1], True, 5) + "\n")
    (tmp_path / "2.jsonl").write_text(_line([0], False, 10) + "\n")
    summary = hook.summarize(tmp_path, expected=2)
    assert summary["replicates"] == 2 and summary["complete"]
    assert summary["replicates_mismatched"] == 0 and summary["match"]
    assert summary["conflicting_duplicates"] == [[0]]
    incomplete = hook.summarize(tmp_path, expected=3)
    assert not incomplete["complete"] and not incomplete["match"]


def test_a_failed_replicate_fails_the_run(tmp_path: Path) -> None:
    (tmp_path / "1.jsonl").write_text(_line([0], True, 1, error="DataError('x')") + "\n")
    summary = hook.summarize(tmp_path, expected=1)
    assert summary["replicates_failed"] == 1 and not summary["match"]


def test_a_broken_record_line_is_skipped_and_named(tmp_path: Path) -> None:
    # A line cut short by a crash, or read while a worker writes it, leaves the rest readable.
    (tmp_path / "1.jsonl").write_text(_line([0], True, 1) + "\n" + _line([1], True, 2)[:40] + "\n")
    summary = hook.summarize(tmp_path, expected=2)
    assert summary["replicates"] == 1 and not summary["complete"]
    assert summary["broken_lines"] == ["1.jsonl"]
    assert hook._reference_seconds(tmp_path) == 0.0


def test_the_mismatch_dumps_are_capped_and_never_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(hook.ENVIRONMENT, str(tmp_path))
    monkeypatch.setitem(hook._DUMPED, "count", 0)
    hook.begin(["k"])
    saved = [hook._save_inputs({"x": np.zeros(3)}) for _ in range(hook.DUMPS + 5)]
    assert sum(path is not None for path in saved) == hook.DUMPS
    assert len(list((tmp_path / "mismatch").glob("*.npz"))) >= 1
    monkeypatch.setitem(hook._DUMPED, "count", 0)
    monkeypatch.setenv(hook.ENVIRONMENT, str(tmp_path / "missing" / "deeper"))
    assert str(hook._save_inputs({"x": np.zeros(3)})).startswith("not saved")


def test_a_replicate_that_raised_does_not_match_even_with_matching_calls() -> None:
    calls = [{"kind": "selection", "match": True}]
    assert hook.line_matches(None, calls)
    assert not hook.line_matches("DataError('x')", calls)


def test_a_torn_line_does_not_swallow_the_next_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A crash left a torn line in this pid's file; the next record written there survives.
    monkeypatch.setenv(hook.ENVIRONMENT, str(tmp_path))
    import os

    (tmp_path / f"{os.getpid()}.jsonl").write_text(_line([0], True, 1)[:30])
    hook.begin([1])

    class Record:
        slug = "s"

    hook._write(Record(), None)
    summary = hook.summarize(tmp_path, expected=1)
    assert summary["replicates"] == 1 and summary["complete"]
    assert summary["broken_lines"] == [f"{os.getpid()}.jsonl"]


def test_a_record_file_held_by_a_reader_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(hook.ENVIRONMENT, str(tmp_path))
    monkeypatch.setattr(hook, "WRITE_WAIT", 0.0)
    shipped = Path.open
    failures = {"left": 3}

    def held(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.suffix == ".jsonl" and failures["left"]:
            failures["left"] -= 1
            raise PermissionError("held by a reader")
        return shipped(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", held)
    hook.begin([2])

    class Record:
        slug = "s"

    hook._write(Record(), None)
    monkeypatch.setattr(Path, "open", shipped)
    assert hook.summarize(tmp_path, expected=1)["complete"]


def test_a_record_file_held_throughout_is_written_to_a_new_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.setenv(hook.ENVIRONMENT, str(tmp_path))
    monkeypatch.setattr(hook, "WRITE_WAIT", 0.0)
    shipped = Path.open
    held_name = f"{os.getpid()}.jsonl"

    def held(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == held_name:
            raise PermissionError("held by a reader")
        return shipped(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", held)
    hook.begin([3])

    class Record:
        slug = "s"

    hook._write(Record(), None)
    monkeypatch.setattr(Path, "open", shipped)
    assert hook.summarize(tmp_path, expected=1)["complete"]


def test_a_record_that_cannot_be_written_anywhere_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The replicate must not be checkpointed without its record: the error leaves the hook.
    monkeypatch.setenv(hook.ENVIRONMENT, str(tmp_path))
    monkeypatch.setattr(hook, "WRITE_WAIT", 0.0)
    shipped = Path.open

    def full(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.suffix == ".jsonl":
            raise OSError("no space left on device")
        return shipped(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", full)
    hook.begin([4])

    class Record:
        slug = "s"

    with pytest.raises(OSError, match="no space"):
        hook._write(Record(), None)
    monkeypatch.setattr(Path, "open", shipped)
    assert not list(tmp_path.glob("*.jsonl"))


def test_a_second_copy_of_the_module_does_not_nest_the_hook(
    hooked: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A ``__main__`` class reaches a loky worker by value, with fresh module globals in every
    # task; before the fix each task's copy wrapped the previous copy's wrapper, so a worker's
    # n-th replicate ran n dense reference fits per call.
    import importlib.util

    shipped = atmle.select_working_model
    spec = importlib.util.spec_from_file_location("x141_hook_copy", hook.__file__)
    assert spec is not None and spec.loader is not None
    copy: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    calls = copy.begin(["copy"])
    hook.install()
    copy.install()
    seen: list[int] = []
    original = copy._record

    def counted(entry: dict[str, Any], started: float) -> None:
        seen.append(1)
        original(entry, started)

    monkeypatch.setattr(copy, "_record", counted)
    try:
        assert copy._SHIPPED["select_working_model"] is shipped
        _fit(_frame())
    finally:
        copy.uninstall()
        hook.uninstall()
    assert atmle.select_working_model is shipped
    # Only the copy's wrappers ran: nothing reached the first copy's record.
    assert not hooked
    kinds = [call["kind"] for call in calls]
    assert kinds.count("dictionary") == 3 and kinds.count("selection") == 6
    assert len(seen) == len(calls) == 9


def test_the_shards_partition_the_keys_by_replicate() -> None:
    keys = [(scenario, replicate, 100) for replicate in range(10) for scenario in ("a", "b")]
    shards = [[key for key in keys if hook.in_shard(key, i, 3)] for i in (1, 2, 3)]
    assert sorted(key for shard in shards for key in shard) == sorted(keys)
    assert all({key[0] for key in shard} == {"a", "b"} for shard in shards)
    assert hook.parse_shard("2/3") == (2, 3)
    for text in ("0/3", "4/3", "x"):
        with pytest.raises(SystemExit, match="refused"):
            hook.parse_shard(text)


def test_the_summary_joins_every_shards_records(tmp_path: Path) -> None:
    # Two machines can give their workers the same pid, so each shard keeps its own directory.
    for name, key in (("one", [0]), ("two", [1])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "7.jsonl").write_text(_line(key, True, 1) + "\n")
    summary = hook.summarize([tmp_path / "one", tmp_path / "two"], expected=2)
    assert summary["complete"] and summary["match"]


def test_the_row_comparison_names_gaps_and_missing_keys() -> None:
    import pandas as pd

    committed = pd.DataFrame(
        {
            "scenario": ["a", "a", "b"],
            "replicate": [0, 1, 0],
            "n": [10, 10, 10],
            "estimate": [1.0, 2.0, 3.0],
            "std_error": [0.1, 0.2, 0.3],
            "ci_lower": [0.8, 1.6, 2.4],
            "ci_upper": [1.2, 2.4, 3.6],
        }
    )
    same = hook.compare_rows(committed.iloc[:2].copy(), committed)
    assert same["identical"] and same["only_in_committed"] == 1 and same["joined"] == 2
    assert same["over_tolerance"] == []
    moved = committed.copy()
    moved.loc[1, "estimate"] += 0.2 * 1e-9  # 1e-9 standard errors
    report = hook.compare_rows(moved, committed)
    assert not report["identical"]
    assert report["largest_gap_in_standard_errors"]["estimate"] == pytest.approx(1e-9, rel=1e-3)
    assert [key[:3] for key in report["over_tolerance"]] == [["a", 1, 10]]
    # A rounding-sized gap on a bound near zero stays under the tolerance.
    near_zero = committed.copy()
    near_zero.loc[0, "ci_lower"] = 1e-12
    shifted = near_zero.copy()
    shifted.loc[0, "ci_lower"] = 2e-12
    assert hook.compare_rows(shifted, near_zero)["over_tolerance"] == []


def test_a_shard_fits_the_declared_keys_of_its_replicates(monkeypatch: pytest.MonkeyPatch) -> None:
    # The study's own key layout: (scenario, replicate, n), every scenario of each replicate.
    from tests.studies import adaptive_tmle_selective
    from tests.studies.evidence import replication

    seen: list[Any] = []

    def capture(keys: Any, *args: Any, **kwargs: Any) -> Any:
        seen.extend(keys)
        raise StopIteration

    monkeypatch.setattr(replication, "fit_primary", capture)
    with pytest.raises(StopIteration):
        adaptive_tmle_selective.draw_and_fit(replicates=4, n=100)
    record = adaptive_tmle_selective.STUDY
    shards = [[key for key in seen if hook.in_shard(key, i, 2)] for i in (1, 2)]
    assert sorted(shards[0] + shards[1], key=str) == sorted(seen, key=str)
    assert all({key[0] for key in shard} == set(record.scenarios) for shard in shards)
    assert {key[1] for key in shards[0]} == {0, 2}
    declared = hook.declared_keys("selective", (1, 2))
    assert len(declared) == len(record.scenarios) * int(record.replicates) // 2
    assert all(key[0] == record.slug and key[2] % 2 == 0 for key in declared)


def test_the_summary_checks_the_declared_key_set(tmp_path: Path) -> None:
    keys = hook.declared_keys("selective", (1, 1200))
    lines = [
        json.dumps(
            {
                "study": slug,
                "key": [scenario, replicate, n],
                "written_ns": 1,
                "error": None,
                "calls": [],
                "match": True,
            }
        )
        for slug, scenario, replicate, n in keys
    ]
    (tmp_path / "1.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    short = hook.summarize(tmp_path, study="selective", shard=(1, 1200))
    assert not short["complete"] and short["missing_keys"] == [list(keys[-1])]
    # A line of another n stands in for the missing one: the count matches, the keys do not.
    other = json.loads(lines[-1])
    other["key"][2] += 1
    (tmp_path / "2.jsonl").write_text(json.dumps(other) + "\n")
    swapped = hook.summarize(tmp_path, study="selective", shard=(1, 1200))
    assert swapped["replicates"] == swapped["expected"] and not swapped["complete"]
    assert swapped["unexpected_keys"] == [[other["study"], *other["key"]]]
    (tmp_path / "2.jsonl").write_text(lines[-1] + "\n")
    assert hook.summarize(tmp_path, study="selective", shard=(1, 1200))["match"]


def test_a_checkpoint_without_its_record_is_dropped(tmp_path: Path) -> None:
    from tests.studies import adaptive_tmle_selective
    from tests.studies.evidence import replication

    record = adaptive_tmle_selective.STUDY
    scenario = next(iter(record.scenarios))
    checkpoints, records = tmp_path / "checkpoints", tmp_path / "records"
    records.mkdir()
    paths = []
    for replicate in (0, 1):
        path = checkpoints / replication.checkpoint_file(
            record.implementation, "primary", scenario, replicate
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        paths.append(path)
    (records / "1.jsonl").write_text(
        json.dumps(
            {
                "study": record.slug,
                "key": [scenario, 0, 10],
                "written_ns": 1,
                "error": None,
                "calls": [],
                "match": True,
            }
        )
        + "\n"
    )
    assert hook._drop_unrecorded("selective", records, checkpoints) == 1
    assert paths[0].exists() and not paths[1].exists()
