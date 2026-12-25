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


def test_the_list_names_every_registered_study_once() -> None:
    table = pd.read_csv(screen.LIST)
    assert list(table["study"]) == [record.slug for record in registered()]
    assert list(table["policy"]) == [record.publication_policy for record in registered()]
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


def _tree(root: Path, shift: float, *, floors: int = 2, numbers: tuple[float, ...] = ()) -> Path:
    own = root / "toy"
    own.mkdir(parents=True)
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
        }
        record = {
            "cells": ["property:p/c"],
            "phase": "property",
            "label": "",
            "replicate": replicate,
            "rows": [row],
            "error": "",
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
    table = screen.compare(head, base, tmp_path / "out")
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
    with pytest.raises(SystemExit, match="one tree only"):
        screen.compare(head, base, tmp_path / "out")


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


def _probe(shift: float, ratio: float = 1.0) -> pd.DataFrame:
    draws = 30
    return pd.DataFrame(
        {
            "cell": "property:p/c",
            "replicate": np.arange(draws),
            "estimate_base": 0.0,
            "estimate_head": 0.2 * shift,
            "se_base": 0.2,
            "se_head": 0.2 * ratio,
            "covered_base": 1.0,
            "covered_head": 1.0,
            "rejected_base": 0.0,
            "rejected_head": 0.0,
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
