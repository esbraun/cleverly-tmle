"""The committed form of the two-fold study's rows gives back what the driver drew and read."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.studies import two_fold as study
from tests.studies import two_fold_laws as laws
from tests.studies import two_fold_package as package
from tests.studies import two_fold_run as run
from tests.unit.test_two_fold_design import _fabricated, _refuse, read_quickly

pytestmark = pytest.mark.xdist_group("two_fold_package")

KEY = {"code": {"src": "a"}, "tree": "", "libraries": {}, "lock": "l", "smoke": False}


def _run_directories(root: Path) -> list[Path]:
    """A whole study on fabricated errors, as the driver leaves it."""
    cells = list(dict.fromkeys(c.cell for c in study.CONTROLS.values()))
    controls = [
        _fabricated(name, 14_000, 0.10 if name == "sdr:present" else 0.0, seed=40 + i,
                    fits=[fit[:2] for fit in run._fits("control", (), name)])
        for i, name in enumerate(cells)
    ]  # fmt: skip
    gated = [
        _fabricated(name, 3_000, 0.25 if name == "sdr:cs" else 0.0, seed=60 + i)
        for i, name in enumerate(study.LOOKS)
    ]
    described = '{"empty_share": 0.1, "truncated_share": 0.30000000000000004}'
    gated[2].loc[gated[2]["split"] == 1, "described"] = described
    _refuse(gated[3], (gated[3]["draw"] == 7) & (gated[3]["split"] == 3))
    gated[4].loc[(gated[4]["draw"] == 9) & (gated[4]["folds"] == 10), ["se", "lo", "hi"]] = np.nan
    seed = 60 + list(study.LOOKS).index("sdr:cs")
    repeated = [_fabricated("sdr:cs", 3_000, 0.0, fits=[(2, 0)], seed=seed).assign(split=11)]
    reported = [_fabricated(name, 500, 0.0) for name in study.REPORTED]
    streams = {"control": controls, "gated": gated, "conditional": repeated, "reported": reported}
    for stream, parts in streams.items():
        chunks = root / stream / "chunks"
        chunks.mkdir(parents=True)
        for index, part in enumerate(parts):
            part.assign(repeats=1).to_parquet(chunks / f"{index}.parquet")
        (root / stream / "run.json").write_text(json.dumps({"key": {**KEY, "stream": stream}}))
        (root / stream / "done.json").write_text("{}")
    return [root / stream for stream in streams]


@pytest.fixture(scope="module")
def packed(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[list[Path], Path, dict[str, Any]]]:
    """The inputs, the packaged directory and its reading.  A test that writes takes a copy."""
    root = tmp_path_factory.mktemp("two_fold")
    with pytest.MonkeyPatch.context() as patch:
        read_quickly(patch)
        inputs = _run_directories(root / "in")
        rows, keys = run._load(inputs, here=False)
        pinned = root / "pinned.json"
        pinned.write_text(json.dumps(run.record_of(rows, keys[0])))
        out = root / "out"
        package.pack(argparse.Namespace(inputs=inputs, pinned=pinned, output=out))
        yield inputs, out, json.loads((out / "reading.json").read_text())


def test_the_package_gives_back_every_row_and_word(packed: Any) -> None:
    """``pack`` compares the rows exactly itself; here, what the comparison rests on."""
    inputs, out, record = packed
    rows = package.packaged(out)
    drawn, _ = run._load(inputs, here=False)
    assert len(rows) == len(drawn)
    assert (rows["error"] != "").sum() == (drawn["error"] != "").sum() > 0
    assert set(rows["described"]) == set(drawn["described"])
    assert set(record["outcomes"]) == set(laws.ESTIMATORS)
    assert record["outcomes"]["sdr"]["two_folds"] == "k_defect"
    assert package.contradictions(record) == []
    package.check(argparse.Namespace(output=out))


def _set(record: dict[str, Any], path: str, value: Any) -> None:
    *head, last = path.split("/")
    for part in head:
        record = record[int(part) if isinstance(record, list) else part]
    record[last] = value


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("cells/sdr:cs/looks/0/gates/excess k2", "pass"),
        ("cells/sdr:cs/gates/shift k5", "defect"),
        ("cells/sdr:cs/clause", "covers"),
        ("cells/sdr:cs/looks/0/numbers/k2/clause_bounds/loss_high", [0.0, 0.0]),
        ("cells/tmle:cs/looks/0/numbers/k5/blowup", [900, 0, 3000]),
        ("cells/ltmle:ad/worst_calibration", "n_defect"),
        ("cells/ltmle:ad/reversed_folds", True),
        ("outcomes/tmle/two_folds", "k_defect"),
        ("controls/aa tmle:cs/verdicts/shift", "defect"),
        ("controls/real two folds sdr:present/numbers/k2/excess", [0.0, 0.0]),
        ("conditional/sdr:cs/clean", False),
        ("instrument_holds", False),
        ("cells/tmle:cs/done", False),
        ("outcomes/other", {"two_folds": "k_defect"}),
    ],
)
def test_a_changed_word_or_number_is_seen(packed: Any, path: str, value: Any) -> None:
    changed = copy.deepcopy(packed[2])
    _set(changed, path, value)
    assert changed != packed[2]
    assert package.contradictions(changed) != []


def test_a_missing_clause_or_control_gate_is_seen(packed: Any) -> None:
    """A clause removed with its bounds, bounds without a defect, and an A/A control's gate."""
    record = copy.deepcopy(packed[2])
    cell = record["cells"]["sdr:cs"]
    bounds = cell["looks"][0]["numbers"]["k2"].pop("clause_bounds")
    cell["clause"] = cell["looks"][0]["clause"] = None
    assert any("/cells/sdr:cs/clause" in line for line in package.contradictions(record))
    record = copy.deepcopy(packed[2])
    look = record["cells"]["tmle:cs"]["looks"][0]
    assert look["clause"] is None
    look["numbers"]["k2"]["clause_bounds"] = bounds
    assert any("/cells/tmle:cs/looks/0/clause" in line for line in package.contradictions(record))
    record = copy.deepcopy(packed[2])
    del record["controls"]["aa tmle:cs"]["verdicts"]["blowup"]
    assert package.contradictions(record) == ["/controls/aa tmle:cs/verdicts/blowup: missing"]


def test_the_page_holds_the_estimators_with_an_outcome(packed: Any) -> None:
    record = copy.deepcopy(packed[2])
    del record["outcomes"]["blip"]
    for table in package.render(record).values():
        assert any("`sdr:cs`" in line for line in table)
        assert not any("`blip:" in line for line in table)


def test_a_package_is_not_written_over_another(packed: Any) -> None:
    with pytest.raises(SystemExit, match="exists; remove it"):
        package.pack(argparse.Namespace(inputs=[], pinned=Path("none"), output=packed[1]))


def test_a_changed_row_fails_the_check(packed: Any, tmp_path: Path) -> None:
    """A dropped draw, and two fold counts swapped."""
    out = Path(shutil.copytree(packed[1], tmp_path / "out"))
    path = out / "rows" / "sdr-cs-estimates.parquet"
    kept = pd.read_parquet(path)
    package._write(kept[kept["draw"] != 5], path)
    with pytest.raises(SystemExit, match="does not hold every fit"):
        package.check(argparse.Namespace(output=out))
    gated = kept["stream"] == "gated"
    names = ["psi", "se", "lo", "hi"]
    five = gated & (kept["folds"] == 5)
    two = gated & (kept["folds"] == 2) & (kept["split"] == 0)
    swapped = kept.copy()
    swapped.loc[five, names] = kept.loc[two, names].to_numpy()
    swapped.loc[two, names] = kept.loc[five, names].to_numpy()
    package._write(swapped, path)
    with pytest.raises(SystemExit, match="the readings differ"):
        package.check(argparse.Namespace(output=out))


def test_a_pinned_reading_that_the_rows_do_not_give_is_refused(packed: Any, tmp_path: Path) -> None:
    inputs, record = packed[0], copy.deepcopy(packed[2])
    record["cells"]["tmle:cs"]["looks"][0]["numbers"]["k2"]["shift"][0] += 1e-6
    pinned = tmp_path / "other.json"
    pinned.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="shift"):
        package.pack(argparse.Namespace(inputs=inputs, pinned=pinned, output=tmp_path / "again"))
    assert [path.name for path in tmp_path.iterdir()] == ["other.json"]


def test_the_page_tables_come_from_the_reading(packed: Any, tmp_path: Path) -> None:
    record = packed[2]
    page = tmp_path / "page.md"
    blocks = [
        f"<!-- two-fold:{n}:start -->\n<!-- two-fold:{n}:stop -->" for n in ("gates", "calibration")
    ]
    page.write_text("before\n" + "\nbetween\n".join(blocks) + "\nafter\n")
    assert package.fill(page, record) == ["gates", "calibration"]
    assert package.fill(page, record) == []
    row = next(line for line in page.read_text().splitlines() if line.startswith("| `sdr:cs` |"))
    assert "| **defect** | **lost** |" in row
    page.write_text(page.read_text().replace("**lost**", "within the margin"))
    assert package.fill(page, record) == ["gates"]
