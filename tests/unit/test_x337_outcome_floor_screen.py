"""The before-and-after screen of the outcome floor: its study list, comparison and projection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.diagnostics.x337_outcome_floor import screen
from tests.studies.evidence.registry import registered

CLASSES = {"not reached", screen.RERUN, screen.NAMED, "screen"}


def test_the_list_names_registered_studies_once() -> None:
    table = pd.read_csv(screen.LIST)
    # A study that ran after the change has no earlier fit to compare, so the list may lack it.
    records = [record for record in registered() if record.slug in set(table["study"])]
    assert list(table["study"]) == [record.slug for record in records]
    assert list(table["policy"]) == [record.publication_policy for record in records]
    assert set(table["class"]) <= CLASSES
    assert table["reason"].notna().all()


# ---- the selection -------------------------------------------------------------------------------


def _study() -> screen.Study:
    keys = [(cell, replicate) for cell in ("a", "b", "c") for replicate in range(4)]
    loop = screen.Loop(
        phase="property",
        label="",
        keys=keys,
        draw=None,
        fit_one=lambda key, _: [],
        cells_of=lambda key: [f"family/{key[0]}"],
        replicate_of=lambda key: key[1],
        rows_at=None,
    )
    return screen.Study("toy", loops=[loop])


def test_the_selection_takes_the_first_draws_of_each_cell() -> None:
    study = _study()
    picked = [study.loops[0].keys[at] for _, at in screen.selection(study, 2)]
    assert sorted(picked) == [(cell, at) for cell in ("a", "b", "c") for at in (0, 1)]
    only = screen.selection(study, 3, {"property:family/b"})
    assert [study.loops[0].keys[at] for _, at in only] == [("b", at) for at in range(3)]


# ---- the comparison ------------------------------------------------------------------------------


def _tree(
    root: Path,
    shift: float,
    *,
    floors: int = 2,
    numbers: tuple[float, ...] = (),
    error: str = "",
    arm: str = "",
    capped: tuple[str, ...] = (),
    missed: tuple[str, ...] = (),
    row_changes: dict[str, Any] | None = None,
) -> Path:
    own = root / "toy"
    own.mkdir(parents=True)
    stamp = {
        "arm": arm or root.name, "commit": root.name, "draws": 4, "keys": 4, "cells": 1, "screened": 1,
        "capped": list(capped), "missed": list(missed), "stopped": "",
    }  # fmt: skip
    (own / screen.STAMP).write_text(json.dumps(stamp))
    for replicate in range(4):
        row = {
            "property": "p",
            "cell": "c",
            "replicate": replicate,
            "truth": 0.0,
            "estimate": 0.1 * replicate + shift,
            "std_error": 0.1,
            "covered": 1,
            "rejected": 0,
            "band_covered": 1,
            "withheld": "",
            **(row_changes or {}),
        }
        record = {
            "cells": ["property:p/c"],
            "phase": "property",
            "label": "",
            "replicate": replicate,
            "rows": [] if error else [row],
            "error": error,
            "seconds": 1.0,
            "floors": floors,
            "numbers": list(numbers),
            "lowest": 0.0005,
            "highest": 0.9995,
            "few_events": 0,
        }
        (own / f"0-{replicate}.json").write_text(json.dumps(record))
    return root


@pytest.mark.parametrize(
    ("shift", "settings", "result", "probe"),
    [
        (0.0, {}, "same", False),
        (0.0, {"floors": 0}, "no floor", False),
        (0.0, {"numbers": (0.995,)}, "number", False),
        # Under the material shift of .01 standard errors, and over it.
        (5e-4, {}, "moves", False),
        (2e-3, {}, "moves", True),
    ],
)
def test_the_comparison_reads_the_paired_shift(
    tmp_path: Path, shift: float, settings: dict[str, Any], result: str, probe: bool
) -> None:
    head = _tree(tmp_path / "head", shift, **settings)
    base = _tree(tmp_path / "base", 0.0, **settings)
    table = screen.compare(head, base, tmp_path / "out", ["toy"])
    assert list(table["result"]) == [result]
    cells = pd.read_csv(tmp_path / "out" / "cells.csv")
    assert list(cells["probe"]) == [probe]
    assert cells["largest_shift"].iloc[0] == pytest.approx(shift / 0.1)


def test_any_shift_marks_a_named_study_and_none_marks_one_that_reruns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head, base = _tree(tmp_path / "head", 5e-4), _tree(tmp_path / "base", 0.0)
    pairs = screen.paired(head, base, "toy")
    for kind, small, large in (
        (screen.NAMED, True, True),
        ("screen", False, True),
        (screen.RERUN, False, False),
    ):
        table = pd.DataFrame({"study": ["toy"], "class": [kind]}).set_index("study")
        monkeypatch.setattr(screen, "study_list", lambda table=table: table)
        assert list(screen.cell_table(pairs)["probe"]) == [small]
        moved = pairs.assign(estimate_head=pairs["estimate_base"] + 0.1)
        assert list(screen.cell_table(moved)["probe"]) == [large]


def test_a_key_held_in_one_tree_stops_the_comparison(tmp_path: Path) -> None:
    head, base = _tree(tmp_path / "head", 0.0), _tree(tmp_path / "base", 0.0)
    (base / "toy" / "0-3.json").unlink()
    with pytest.raises(SystemExit, match="lacks some"):
        screen.compare(head, base, tmp_path / "out", ["toy"])


def test_a_crash_and_a_missing_study_do_not_read_as_the_same(tmp_path: Path) -> None:
    crash = "DEFECT KeyError: 'x'"
    _tree(tmp_path / "head", 0.0, error=crash)
    _tree(tmp_path / "base", 0.0, error=crash)
    paths = [str(tmp_path / name) for name in ("head", "base")]
    output = ["--output", str(tmp_path / "out"), "--studies", "toy", "absent"]
    with pytest.raises(SystemExit, match="2 studies are defective or not fully measured"):
        screen.main(["compare", *paths, *output])
    table = pd.read_csv(tmp_path / "out" / "studies.csv").set_index("study")
    assert dict(table["result"]) == {"toy": "defect", "absent": "not measured"}


@pytest.mark.parametrize(
    "settings",
    [
        {"capped": ("property:p/lost",)},
        {"missed": ("property:p/lost",)},
        # Both trees refused every fit of the cell, as a study may record.
        {"error": "PositivityError: no support"},
    ],
)
def test_a_cell_that_was_not_screened_is_named(tmp_path: Path, settings: dict[str, Any]) -> None:
    for name in ("head", "base"):
        _tree(tmp_path / name, 0.0, **settings)
    paths = [str(tmp_path / name) for name in ("head", "base")]
    with pytest.raises(SystemExit, match="1 studies are defective or not fully measured"):
        screen.main(["compare", *paths, "--output", str(tmp_path / "out"), "--studies", "toy"])
    assert list(pd.read_csv(tmp_path / "out" / "studies.csv")["result"]) == ["incomplete"]
    named = pd.read_csv(tmp_path / "out" / "absent.csv")
    assert list(named["cell"]) == ["property:p/c" if "error" in settings else "property:p/lost"]


def test_a_cell_that_its_key_names_and_does_not_write_is_absent(tmp_path: Path) -> None:
    head, base = (_tree(tmp_path / name, 0.0) for name in ("head", "base"))
    for path in (*(head / "toy").glob("0-*.json"), *(base / "toy").glob("0-*.json")):
        record = json.loads(path.read_text())
        path.write_text(json.dumps({**record, "cells": ["property:p/c", "property:p/silent"]}))
    assert list(screen.compare(head, base, tmp_path / "out", ["toy"])["result"]) == ["incomplete"]
    assert list(pd.read_csv(tmp_path / "out" / "absent.csv")["cell"]) == ["property:p/silent"]


def test_a_primary_cell_is_absent_by_estimand_and_not_for_one_refusal() -> None:
    stamp: dict[str, Any] = {"capped": [], "missed": []}
    cells = pd.DataFrame(
        {"cell": ["primary:s/ate", "primary:s"], "written": [4, 0], "moved": [0, 0]}
    )
    committed = ["primary:s/ate", "primary:other/ate"]
    assert screen.absent_cells(stamp, cells, committed) == {}
    assert list(screen.absent_cells(stamp, cells, [*committed, "primary:s/ey1"])) == [
        "primary:s/ey1"
    ]


def test_a_missed_cell_that_a_key_wrote_is_not_absent(tmp_path: Path) -> None:
    head, base = (
        _tree(tmp_path / name, 0.0, missed=("property:p/c",)) for name in ("head", "base")
    )
    assert list(screen.compare(head, base, tmp_path / "out", ["toy"])["result"]) == ["same"]


@pytest.mark.parametrize(
    "changes",
    [
        {"rejected": 1}, {"covered": 0}, {"band_covered": 0}, {"withheld": "few events"},
        {"std_error": 0.101}, {"truth": 0.05},
    ],
)  # fmt: skip
def test_any_changed_column_marks_the_cell(tmp_path: Path, changes: dict[str, Any]) -> None:
    head = _tree(tmp_path / "head", 0.0, row_changes=changes)
    base = _tree(tmp_path / "base", 0.0)
    pairs = screen.paired(head, base, "toy")
    assert list(screen.cell_table(pairs)["probe"]) == [True]
    assert bool(screen.changed_status(pairs)) == ("withheld" in changes)


def test_a_wall_clock_column_does_not_mark_the_cell(tmp_path: Path) -> None:
    names = ("seconds", "fit_seconds", "seconds[other-fit]")
    head = _tree(tmp_path / "head", 0.0, row_changes=dict.fromkeys(names, 2.0))
    base = _tree(tmp_path / "base", 0.0, row_changes=dict.fromkeys(names, 1.0))
    assert list(screen.cell_table(screen.paired(head, base, "toy"))["probe"]) == [False]
    assert screen._others({"seconds_late": 2.0}, {"seconds_late": 1.0}) == {
        "seconds_late": [1.0, 2.0]
    }


def test_a_fit_that_one_tree_refused_marks_the_cell(tmp_path: Path) -> None:
    head = _tree(tmp_path / "head", 0.0, error="PositivityError: no support")
    base = _tree(tmp_path / "base", 0.0)
    table = screen.compare(head, base, tmp_path / "out", ["toy"])
    assert (list(table["result"]), list(table["cells_probe"])) == (["moves"], [1])


def test_trees_of_other_selections_or_keys_are_refused(tmp_path: Path) -> None:
    head, base = _tree(tmp_path / "head", 0.0), _tree(tmp_path / "base", 0.0)
    stamp, key = base / "toy" / screen.STAMP, base / "toy" / "0-3.json"
    held, record = json.loads(stamp.read_text()), json.loads(key.read_text())
    key.write_text(json.dumps({**record, "replicate": 7}))
    with pytest.raises(SystemExit, match="name different keys"):
        screen.paired(head, base, "toy")
    stamp.write_text(json.dumps({**held, "draws": 5}))
    with pytest.raises(SystemExit, match="different selections"):
        screen.paired(head, base, "toy")
    stamp.write_text(json.dumps(held))
    for root in (head, base):
        (root / "toy" / "0-3.json").unlink()
    with pytest.raises(SystemExit, match="lacks some of the 4 keys"):
        screen.paired(head, base, "toy")


def test_a_crash_is_written_as_a_defect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    study = _study()

    def broken(key: Any, _: Any) -> Any:
        raise KeyError("x")

    study.loops[0].fit_one = broken
    monkeypatch.setattr(screen, "_held", lambda slug: study)
    (tmp_path / "toy").mkdir()
    screen._fit_block(str(tmp_path), "toy", [(0, 1)])
    record = json.loads((tmp_path / "toy" / "0-00000001.json").read_text())
    assert record["error"].startswith("DEFECT KeyError")


def test_the_committed_cells_that_no_loop_writes_are_missed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held = {"property:family/a", "property:family/z", "property:family/control"}
    monkeypatch.setattr(screen, "committed_cells", lambda record: held)
    study = _study()
    study.derived = {"property:family/control"}
    assert screen.missed(registered()[0], study) == ["property:family/z"]


@pytest.mark.parametrize("raises", [False, True], ids=["no generator", "a generator that raises"])
def test_the_cells_of_a_study_with_its_own_property_runner_are_missed(
    monkeypatch: pytest.MonkeyPatch, raises: bool
) -> None:
    """No loop of it is captured, so every property cell reads as missed (X398)."""

    def refuse(**_: object) -> None:
        raise RuntimeError("the study runs its properties in shards")

    record = next(r for r in registered() if r.slug == "few-cluster-point-estimands")
    if raises:
        monkeypatch.setattr(record.properties(), "generate_property_rows", refuse, raising=False)
    rows = pd.read_csv(record.artifacts / "properties.csv", usecols=["property", "cell"])
    study = screen.capture(record)
    assert "properties:" in study.stopped
    assert {loop.phase for loop in study.loops} == {"primary"}
    assert set(screen.missed(record, study)) == set(
        "property:" + rows["property"] + "/" + rows["cell"]
    )


def test_the_old_tree_is_checked_against_the_committed_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows, _ = _committed()
    monkeypatch.setattr(screen, "read_rows", lambda path: rows.assign(property="p", cell="c"))
    monkeypatch.setattr(screen, "row_file_exists", lambda path: "property" in path.name)
    slug = registered()[0].slug
    pairs = _probe(0.0).assign(se_base=0.1, estimate_base=rows["estimate"].to_numpy()[:DRAWS])
    assert screen.base_shift(slug, pairs) == (0.0, DRAWS)
    pairs.loc[2, "estimate_base"] += 0.05
    assert screen.base_shift(slug, pairs) == (pytest.approx(0.5), DRAWS)
    pairs.loc[2, "estimate_base"] = np.nan
    assert screen.base_shift(slug, pairs) == (np.inf, DRAWS)
    gap, matched = screen.base_shift(slug, pairs.assign(replicate=10**6))
    assert (np.isnan(gap), matched) == (True, 0)


def test_two_folders_of_one_arm_are_refused(tmp_path: Path) -> None:
    head = _tree(tmp_path / "head", 0.0)
    base = _tree(tmp_path / "base", 0.0, arm="head")
    with pytest.raises(SystemExit, match="hold the arms"):
        screen.compare(head, base, tmp_path / "out", ["toy"])
    stamp = json.loads((head / "toy" / screen.STAMP).read_text())
    screen._stamp(head / "toy", stamp)
    with pytest.raises(SystemExit, match="another arm"):
        screen._stamp(head / "toy", {**stamp, "arm": "base"})


def test_a_marked_cell_marks_the_cells_of_its_study_that_moved(tmp_path: Path) -> None:
    head, base = _tree(tmp_path / "head", 5e-4), _tree(tmp_path / "base", 0.0)
    small = screen.paired(head, base, "toy")
    large = small.assign(cell="property:p/d", estimate_head=small["estimate_base"] + 0.1)
    still = small.assign(cell="property:p/e", difference=0.0, estimate_head=small["estimate_base"])
    table = screen.cell_table(pd.concat([small, large, still]))
    assert list(table["probe"]) == [True, True, False]


def test_a_study_of_few_cells_is_screened_on_more_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    assert screen.screen_draws(_study()) == screen.MOST_DRAWS
    keys = [(str(cell), 0) for cell in range(50)]
    study = _study()
    study.loops[0].keys = keys
    assert screen.screen_draws(study) == screen.SCREEN_DRAWS
    slow = pd.DataFrame({"class": ["screen"], "longest_fit_seconds": [21.0]}, index=["toy"])
    for table in (slow, slow.assign(longest_fit_seconds=np.nan)):
        monkeypatch.setattr(screen, "study_list", lambda table=table: table)
        assert screen.screen_draws(_study()) == screen.SCREEN_DRAWS


def test_the_probe_buys_no_more_than_its_hours() -> None:
    cells = pd.DataFrame({"source": ["a", "a", "b"], "seconds": [20.0, 20.0, 20.0]})
    assert screen.probe_draws(cells) == int(screen.PROBE_HOURS * 3600 / 40)
    assert screen.probe_draws(cells.assign(seconds=0.1)) == screen.PROBE_DRAWS
    assert screen.probe_draws(cells.assign(seconds=1e4)) == screen.PROBE_LEAST


# ---- the projection ------------------------------------------------------------------------------


def test_the_critical_value_parts_covered_from_missed() -> None:
    z = np.array([0.5, 1.9, 2.0, 3.0])
    assert screen.critical_value(z, np.array([1, 1, 0, 0])) == pytest.approx(1.95)
    assert screen.critical_value(z, np.array([1, 0, 1, 0])) is None
    assert screen.critical_value(z, np.ones(4)) is None


def _committed(size: int = 400) -> tuple[pd.DataFrame, pd.Series]:
    z = np.random.default_rng(1).standard_normal(size)
    rows = pd.DataFrame(
        {
            "replicate": np.arange(size),
            "truth": 1.0,
            "estimate": 1.0 + 0.1 * z,
            "std_error": 0.1,
            "covered": (np.abs(z) <= 1.959964).astype(int),
            "rejected": (np.abs(1.0 + 0.1 * z) / 0.1 > 1.959964).astype(int),
        }
    )
    return rows, pd.Series("property:p/c", index=rows.index)


#: The draws of a toy probe, no fewer than the projection asks for.
DRAWS = screen.PROBE_LEAST


def _probe(shift: float, ratio: float = 1.0, other: str = "{}") -> pd.DataFrame:
    draws = DRAWS
    return pd.DataFrame(
        {
            "cell": "property:p/c",
            "replicate": np.arange(draws),
            "estimate_base": 0.0,
            "estimate_head": 0.2 * shift,
            "se_base": 0.2,
            "se_head": 0.2 * ratio,
            "truth_base": np.nan,
            "truth_head": np.nan,
            "written": 1,
            "covered_base": 1.0,
            "covered_head": 1.0,
            "rejected_base": 0.0,
            "rejected_head": 0.0,
            "error_base": "",
            "error_head": "",
            "other": other,
        }
    )


def test_a_zero_shift_returns_the_committed_rows() -> None:
    rows, names = _committed()
    moved = screen.shifted(rows, _probe(0.0), names, np.random.default_rng(0))
    pd.testing.assert_frame_equal(moved, rows, check_dtype=False)


def test_a_shift_moves_the_coverage_it_implies() -> None:
    rows, names = _committed()
    moved = screen.shifted(rows, _probe(3.0), names, np.random.default_rng(0))
    np.testing.assert_allclose(moved["estimate"], rows["estimate"] + 0.3)
    # A shift of three standard errors leaves about 15% of the intervals covering.
    assert moved["covered"].mean() == pytest.approx(0.149, abs=0.06)
    wide = screen.shifted(rows, _probe(0.0, 2.0), names, np.random.default_rng(0))
    np.testing.assert_allclose(wide["std_error"], 0.2)
    assert wide["covered"].mean() > 0.99


def _correlated(correlation: float, size: float, draws: int) -> pd.DataFrame:
    """Probe draws whose shift, of SD ``size`` standard errors, follows the error of the estimate."""
    rng = np.random.default_rng(3)
    z, noise = rng.standard_normal((2, draws))
    shift = size * (correlation * z + np.sqrt(1.0 - correlation**2) * noise)
    own = _probe(0.0).iloc[[0] * draws].reset_index(drop=True)
    return own.assign(
        replicate=np.arange(draws),
        estimate_base=1.0 + 0.2 * z,
        estimate_head=1.0 + 0.2 * (z + shift),
    )


@pytest.mark.parametrize(("correlation", "size"), [(0.8, 0.15), (-0.8, 0.15), (0.9, 0.3)])
def test_the_projection_keeps_the_relation_of_shift_and_error(
    correlation: float, size: float
) -> None:
    rows, names = _committed(4_000)
    pairs = _correlated(correlation, size, 300)
    ratios = [
        screen.shifted(rows, pairs, names, np.random.default_rng(seed))["estimate"].std()
        / rows["estimate"].std()
        for seed in range(20)
    ]
    expected = np.sqrt(1.0 + 2.0 * correlation * size + size**2)
    assert np.mean(ratios) == pytest.approx(expected, abs=0.02)


def test_a_truth_that_varies_by_draw_is_taken_out_of_the_rank() -> None:
    rows, names = _committed(4_000)
    rng = np.random.default_rng(5)
    drift = 0.14 * rng.standard_normal(len(rows))
    rows[["truth", "estimate"]] += drift[:, None]
    pairs = _correlated(0.9, 0.3, 300)
    own = 1.0 + 0.28 * rng.standard_normal(len(pairs))
    pairs = pairs.assign(truth_base=own, truth_head=own)
    pairs[["estimate_base", "estimate_head"]] += (own - 1.0)[:, None]
    error = (rows["estimate"] - rows["truth"]).std()
    ratios = []
    for seed in range(20):
        moved = screen.shifted(rows, pairs, names, np.random.default_rng(seed))
        ratios.append((moved["estimate"] - moved["truth"]).std() / error)
    assert np.mean(ratios) == pytest.approx(np.sqrt(1.0 + 2.0 * 0.9 * 0.3 + 0.09), abs=0.02)


def test_equal_cells_stay_equal() -> None:
    rows, _ = _committed()
    both = pd.concat([rows, rows], ignore_index=True)
    names = pd.Series(["property:p/c"] * len(rows) + ["property:p/d"] * len(rows))
    pairs = _correlated(0.5, 0.3, 200)
    pairs = pd.concat([pairs, pairs.assign(cell="property:p/d")])
    moved = screen.shifted(both, pairs, names, np.random.default_rng(0))["estimate"].to_numpy()
    assert not np.array_equal(moved[: len(rows)], rows["estimate"])
    np.testing.assert_array_equal(moved[: len(rows)], moved[len(rows) :])


def test_a_moved_truth_moves_the_coverage() -> None:
    rows, names = _committed()
    pairs = _probe(0.0).assign(truth_base=0.0, truth_head=-0.6)
    moved = screen.shifted(rows, pairs, names, np.random.default_rng(0))
    np.testing.assert_allclose(moved["truth"], 0.7)
    assert moved["covered"].mean() == pytest.approx(0.149, abs=0.06)


def test_a_complement_ratio_moves_on_its_scale() -> None:
    rows, names = _committed()
    psi = 1.0 - np.exp(-0.5 - 0.1 * np.random.default_rng(2).standard_normal(len(rows)))
    rows = rows.assign(estimate=psi, truth=1.0 - np.exp(-0.5))
    rows["inference_scale"] = "negative_log_complement"
    pairs = _probe(0.0).assign(
        estimate_base=1.0 - np.exp(-0.5), estimate_head=1.0 - np.exp(-0.6), se_base=0.1, se_head=0.1
    )
    moved = screen.shifted(rows, pairs, names, np.random.default_rng(0))
    np.testing.assert_allclose(-np.log1p(-moved["estimate"]), -np.log1p(-psi) + 0.1)


def test_the_null_of_a_ratio_is_one() -> None:
    rows, names = _committed()
    z = np.random.default_rng(2).standard_normal(len(rows)) + 1.96
    rows = rows.assign(estimate=np.exp(0.1 * z), rejected=(np.abs(z) > 1.96).astype(int))
    rows["inference_scale"] = "log"
    pairs = _probe(0.0).assign(
        estimate_base=1.0, estimate_head=np.exp(0.1), se_base=0.1, se_head=0.1
    )
    moved = screen.shifted(rows, pairs, names, np.random.default_rng(0))
    np.testing.assert_array_equal(moved["rejected"], (np.abs(z + 1.0) > 1.96).astype(int))


def test_a_ratio_moves_on_the_scale_of_each_column() -> None:
    rows, names = _committed()
    rows["truth"] = 2.0
    rows["inference_estimate"] = np.log(rows["estimate"])
    rows["inference_scale"] = "log"
    rows["ci_lower"] = rows["estimate"] * np.exp(-0.2)
    other = {"inference_estimate": [0.0, float(np.log(1.05))], "ci_lower": [0.8, 0.84]}
    pairs = _probe(0.0, other=json.dumps(other)).assign(
        estimate_base=2.0, estimate_head=2.1, se_base=0.1, se_head=0.1
    )
    moved = screen.shifted(rows, pairs, names, np.random.default_rng(0))
    np.testing.assert_allclose(moved["estimate"], rows["estimate"] * 1.05)
    np.testing.assert_allclose(moved["ci_lower"], rows["ci_lower"] * 1.05)
    np.testing.assert_allclose(
        moved["inference_estimate"], rows["inference_estimate"] + np.log(1.05)
    )


def test_a_further_flag_follows_the_probe() -> None:
    rows, names = _committed()
    rows["covered_975"] = 1.0
    pairs = _probe(0.0, other=json.dumps({"covered_975": [1.0, 0.0]}))
    pairs.loc[pairs.index % 2 == 0, "other"] = "{}"
    moved = screen.shifted(rows, pairs, names, np.random.default_rng(0))
    assert moved["covered_975"].mean() == pytest.approx(0.5, abs=0.25)


def test_a_verdict_that_no_shift_can_carry_does_not_stand(monkeypatch: pytest.MonkeyPatch) -> None:
    rows, _ = _committed()
    control = rows.assign(property="p", cell="derived")
    committed = pd.concat([rows.assign(property="p", cell="c"), control], ignore_index=True)
    slug = registered()[0].slug
    monkeypatch.setattr(screen, "read_rows", lambda path: committed)
    monkeypatch.setattr(screen, "row_file_exists", lambda path: True)
    both = pd.Series({"property:p/c": True, "property:p/derived": True})
    monkeypatch.setattr(screen, "property_verdicts", lambda *_: both)
    plain = _probe(0.05).assign(study=slug, difference=0.05)
    refused, withheld = plain.copy(), plain.copy()
    refused.loc[0, ["error_head", "estimate_head", "se_head"]] = [
        "CleverlyError: x",
        np.nan,
        np.nan,
    ]
    withheld.loc[0, "se_head"] = np.nan
    unread, silent = plain.copy(), plain.copy()
    unread.loc[0, "covered_head"] = np.nan
    silent.loc[0, "other"] = json.dumps({"ci_lower": [0.1, None]})
    for pairs, reading in (
        (plain, "stands"),
        (refused, "status changed"),
        (withheld, "status changed"),
        (unread, "status changed"),
        (silent, "status changed"),
    ):
        table = screen.project(slug, pairs, imputations=2)
        assert list(table["reading"]) == [reading, "not projected"]
    still = frozenset({"property:p/derived"})
    table = screen.project(slug, plain, still=still, imputations=2)
    assert list(table["reading"]) == ["stands", "stands"]
    assert list(table["draws"]) == [DRAWS, 0]
    # A verdict without rows of its own, such as a rate, reads no better than the cells behind it.
    rate = pd.Series({"property:p/c": True, "property:p/rate": True})
    monkeypatch.setattr(screen, "property_verdicts", lambda *_: rate)
    for pairs, held, reading in (
        (plain, still, "stands"),
        (plain, frozenset(), "not projected"),
        (refused, still, "not projected"),
    ):
        table = screen.project(slug, pairs, still=held, imputations=2).set_index("cell")
        assert table.loc["property:p/rate", "reading"] == reading
        assert table.loc["property:p/c", "beside"] == (0 if held else 1)


@pytest.mark.parametrize("fault", ["few draws", "no finite pair", "unnamed truth", "defect"])
def test_a_probe_that_cannot_carry_the_change_does_not_stand(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    rows, _ = _committed()
    slug = registered()[0].slug
    pairs = _probe(0.05).assign(study=slug, difference=0.05)
    if fault == "few draws":
        pairs = pairs.head(DRAWS - 1)
    elif fault == "no finite pair":
        pairs[["estimate_base", "estimate_head"]] = np.nan
    elif fault == "unnamed truth":
        rows["truth"] = np.linspace(0.9, 1.1, len(rows))
    else:
        pairs[["error_base", "error_head"]] = "DEFECT KeyError: 'x'"
    committed = rows.assign(property="p", cell="c")
    monkeypatch.setattr(screen, "read_rows", lambda path: committed)
    monkeypatch.setattr(screen, "row_file_exists", lambda path: True)
    monkeypatch.setattr(screen, "property_verdicts", lambda *_: pd.Series({"property:p/c": True}))
    if fault == "defect":
        with pytest.raises(SystemExit, match="holds a defect"):
            screen.project(slug, pairs, imputations=2)
        return
    assert list(screen.project(slug, pairs, imputations=2)["reading"]) == ["not projected"]


def test_the_projection_reads_a_lost_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    rows, _ = _committed()
    committed = rows.assign(property="p", cell="c")
    record = registered()[0]
    monkeypatch.setattr(screen, "read_rows", lambda path: committed)
    monkeypatch.setattr(screen, "row_file_exists", lambda path: True)
    monkeypatch.setattr(
        screen,
        "property_verdicts",
        lambda _, own: pd.Series({"property:p/c": bool(own["covered"].mean() > 0.9)}),
    )
    for shift, reading in ((0.05, "stands"), (3.0, "fails")):
        pairs = _probe(shift).assign(study=record.slug, difference=shift)
        table = screen.project(record.slug, pairs, imputations=4)
        assert list(table["reading"]) == [reading]
    monkeypatch.setattr(
        screen,
        "property_verdicts",
        lambda _, own: pd.Series({"property:p/c": bool(own["covered"].mean() < 0.9)}),
    )
    pairs = _probe(3.0).assign(study=record.slug, difference=3.0)
    assert list(screen.project(record.slug, pairs, imputations=4)["reading"]) == ["mends"]
