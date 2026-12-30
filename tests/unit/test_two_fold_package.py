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
        _fabricated(name, run._last_draw("control", name), 0.10 if name == "sdr:present" else 0.0, seed=40 + i,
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
    repeated = [
        _fabricated("sdr:cs", 3_000, 0.0, fits=[(2, 0)], seed=seed).assign(
            split=11, repeats=study.CONDITIONAL_REPEATS
        )
    ]
    reported = [_fabricated(name, 500, 0.0) for name in study.REPORTED]
    streams = {"control": controls, "gated": gated, "conditional": repeated, "reported": reported}
    for stream, parts in streams.items():
        chunks = root / stream / "chunks"
        chunks.mkdir(parents=True)
        for index, part in enumerate(parts):
            part.to_parquet(chunks / f"{index}.parquet")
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
        package.pack(argparse.Namespace(round=1, inputs=inputs, pinned=pinned, output=out))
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


@pytest.mark.parametrize(
    ("stream", "cell", "change", "message"),
    [
        ("gated", "tmle:cs", {"draw": study.LOOKS["tmle:cs"][1]}, "past the declared"),
        ("conditional", "sdr:cs", {"draw": study.LOOKS["sdr:cs"][0]}, "past the declared"),
        ("reported", next(iter(study.REPORTED)), {"draw": 10**6}, "past the declared"),
        ("control", "sdr:present", {"draw": 10**6}, "past the declared"),
        ("conditional", "sdr:cs", {"repeats": 1}, "has another count than 11"),
        ("gated", "tmle:cs", {"repeats": 11}, "has another count than 1 "),
    ],
)
def test_an_undeclared_draw_or_repeat_count_is_refused(
    stream: str, cell: str, change: dict[str, int], message: str
) -> None:
    repeats = study.CONDITIONAL_REPEATS if stream == "conditional" else 1
    rows = pd.DataFrame({"cell": cell, "draw": [0, 1], "repeats": repeats, "stream": stream})
    run.refuse_undeclared(stream, rows)
    extra = rows.iloc[[0]].assign(**change)
    with pytest.raises(SystemExit, match=message):
        run.refuse_undeclared(stream, pd.concat([rows, extra]))


def test_a_package_is_not_written_over_another(packed: Any) -> None:
    with pytest.raises(SystemExit, match="exists; remove it"):
        package.pack(argparse.Namespace(round=1, inputs=[], pinned=Path("none"), output=packed[1]))


def test_a_reading_of_the_other_round_is_not_packed(packed: Any, tmp_path: Path) -> None:
    pinned = tmp_path / "pinned.json"
    pinned.write_text(json.dumps({**packed[2], "round": 2}))
    with pytest.raises(SystemExit, match="not a reading of round 1"):
        package.pack(
            argparse.Namespace(round=1, inputs=packed[0], pinned=pinned, output=tmp_path / "out")
        )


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
        package.pack(
            argparse.Namespace(round=1, inputs=inputs, pinned=pinned, output=tmp_path / "again")
        )
    assert [path.name for path in tmp_path.iterdir()] == ["other.json"]


def test_the_page_tables_come_from_the_reading(packed: Any, tmp_path: Path) -> None:
    record = packed[2]
    page = tmp_path / "page.md"
    blocks = [
        f"<!-- two-fold:{n}:start -->\n<!-- two-fold:{n}:stop -->" for n in ("gates", "calibration")
    ]
    page.write_text("before\n" + "\nbetween\n".join(blocks) + "\nafter\n")
    assert package.fill(page, package.render(record)) == ["two-fold:gates", "two-fold:calibration"]
    assert package.fill(page, package.render(record)) == []
    row = next(line for line in page.read_text().splitlines() if line.startswith("| `sdr:cs` |"))
    assert "| **defect** | **lost** |" in row
    page.write_text(page.read_text().replace("**lost**", "within the margin"))
    assert package.fill(page, package.render(record)) == ["two-fold:gates"]
    # Round 2 has blocks of its own, and a round is packed only from its own reading.
    assert list(package.render({**record, "round": 2})) == [
        "two-fold-2:gates",
        "two-fold-2:calibration",
    ]


# ---- the committed package ----

PAGE = Path(__file__).resolve().parents[2] / "docs" / "technical-reference" / "cv-tmle.md"


def _committed(number: int) -> dict[str, Any]:
    path = package.directory(number) / "reading.json"
    assert path.is_file(), "the study is not packed: run `python -m tests.studies.two_fold_package`"
    record: dict[str, Any] = json.loads(path.read_text())
    return record


@pytest.mark.parametrize("number", package.ROUNDS)
def test_the_committed_reading_follows_from_its_numbers(number: int) -> None:
    record = _committed(number)
    assert run.round_of(record) == number
    assert package.contradictions(record) == []


@pytest.mark.parametrize("number", package.ROUNDS)
def test_the_page_holds_the_committed_tables(number: int, tmp_path: Path) -> None:
    page = Path(shutil.copy(PAGE, tmp_path / "page.md"))
    record = _committed(number)
    assert package.fill(page, package.render(record)) == []


def test_the_roadmap_lists_the_readings_outside_the_band(tmp_path: Path) -> None:
    listed = package.open_readings(_committed(1))
    assert len(listed["two-fold:open"]) > 2
    page = Path(shutil.copy(package.ROADMAP, tmp_path / "roadmap.md"))
    assert package.fill(page, listed) == []
    # Round 2 adds none, so the roadmap reads the first round alone.
    assert len(package.open_readings(_committed(2))["two-fold:open"]) == 2


def _against_ten(rows: pd.DataFrame, folds: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Excess, shift and coverage at ``folds`` by estimand, written without the study's code.

    Two folds were drawn five times on each draw, so their variance and coverage are means over
    the five splits. A draw counts when every one of its fits has a value.
    """
    rows = rows[(rows["stream"] == "gated") & (rows["repeats"] == 1)]
    error = rows["psi"] - rows["truth"]
    covered = (rows["lo"] <= rows["truth"]) & (rows["truth"] <= rows["hi"])
    rows = rows.assign(error=error, z=error / rows["se"], covered=covered.astype(float))
    table = rows[rows["folds"].isin([folds, 10])].pivot(
        index=["estimand", "draw"], columns=["folds", "split"], values=["error", "z", "covered"]
    )
    table = table.dropna()
    spread = table.groupby("estimand").var(ddof=0)
    level = table.groupby("estimand").mean()
    excess = spread["z"][folds].mean(axis=1) / spread["z"][10][0] - 1.0
    shift = (level["error"][folds].mean(axis=1) - level["error"][10][0]) / np.sqrt(
        spread["error"][10][0]
    )
    return excess, shift, level["covered"][folds].mean(axis=1)


@pytest.mark.parametrize(
    ("number", "cell"),
    [*((1, cell) for cell in study.LOOKS), *((2, cell) for cell in study.ROUND_TWO)],
)
def test_the_deciding_values_recompute_from_the_committed_rows(number: int, cell: str) -> None:
    found = _committed(number)["cells"][cell]
    tables = {
        name: pd.read_parquet(package._path(package.directory(number), cell, name))
        for name in ("estimates", "fits", "draws")
    }
    rows, order = package.join_rows(tables), found["estimands"]
    for folds in (2, 5):
        numbers = found["looks"][-1]["numbers"][f"k{folds}"]
        for name, value in zip(
            ("excess", "shift", "coverage"), _against_ten(rows, folds), strict=True
        ):
            # The study keeps the other splits of a draw that has one fit without a value.
            atol = 1e-9 if folds == 5 else 2e-3
            np.testing.assert_allclose(value[order], numbers[name], rtol=0, atol=atol)


def test_the_page_states_the_probe_of_the_present_standard_error() -> None:
    """``tmle-current-se.json`` holds the paired refit, and the page quotes it."""
    probe = json.loads((package.ARTIFACTS / "tmle-current-se.json").read_text())["cells"]
    text = " ".join(PAGE.read_text(encoding="utf-8").split())
    cs, ad = probe["tmle:cs"], probe["tmle:ad"]
    assert cs["estimates_moved"] == ad["estimates_moved"] == 0

    def smaller(cell: Any) -> list[str]:
        return [f"{100 * (1 - cell['mean_se_ratio'][k]):.1f}%" for k in ("2", "5", "10")]

    two, five, ten = smaller(cs)
    assert f"smaller by {two} on average at two folds, {five} at five and {ten} at ten" in text
    assert cs["present"]["excess_gate"] == {"2": "defect", "5": "pass"}
    assert f"{cs['draws']:,} first-round draws of `tmle:cs`" in text
    assert f"two-fold excess is then {cs['present']['excess']['2']:.2f}" in text
    covered = cs["present"]["coverage"]
    assert f"coverage is {covered['2']:.3f} against {covered['10']:.3f} at ten folds" in text
    assert (
        f"excess of {cs['present']['excess']['5']:.2f} and coverage of {covered['5']:.3f}" in text
    )


def test_the_page_states_the_probe_of_the_blip_standard_error() -> None:
    """``blip-current-se.json`` holds the paired refit, and the page quotes it."""
    probe = json.loads((package.ARTIFACTS / "blip-current-se.json").read_text())
    cell = probe["cells"]["blip:cs"]
    text = " ".join(PAGE.read_text(encoding="utf-8").split())
    assert f"{cell['draws']:,} draws of `blip:cs` were fitted again" in text
    two, five, ten = (f"{100 * (cell['median_se_ratio'][k] - 1):.1f}%" for k in ("2", "5", "10"))
    assert f"larger by {two} at two folds, {five} at five and {ten} at ten" in text

    changes = {}
    for folds, read in cell["log_sd_ratio"]["folds"].items():
        excess = {k: np.exp(2.0 * np.asarray(read[k])) - 1.0 for k in ("stored", "present")}
        changes[folds] = excess["present"] - excess["stored"]
    low, high = changes["2"].min(), changes["2"].max()
    assert f"changes by {low:.3f} to {high:.3f} at two folds" in text
    low, high = changes["5"].min(), changes["5"].max()
    assert f"by {low:.3f} to {high:.3f} at five" in text
    # The largest one-sided 95% rise of each five-fold excess, against the margin of 0.04.
    read = {k: np.asarray(v) for k, v in cell["log_sd_ratio"]["folds"]["5"].items()}
    excess = np.asarray(_committed(1)["cells"]["blip:cs"]["looks"][-1]["numbers"]["k5"]["excess"])
    rise = np.expm1(2.0 * (read["change"] + 1.645 * read["change_se"])) * (1.0 + excess)
    assert f"three coefficients can rise, by at most {rise.max():.3f}" in text
    assert (rise > 0).sum() == 3 and (excess + rise)[rise > 0].max() < 0.04
    # Five splits of two folds, one of five and one of ten, on each of the draws named above.
    assert cell["split_fits"] == 7 * cell["draws"]
    assert (
        f"None of the {cell['split_fits']:,} refitted splits has a standard error over ten" in text
    )
    assert cell["split_fits_over_10_medians"] == cell["stored_over_10_medians"] == 0


def test_the_probe_of_the_blip_standard_error_recomputes_from_its_rows() -> None:
    """``blip-current-se.parquet`` holds the refit of every draw, split and coefficient."""
    cell = json.loads((package.ARTIFACTS / "blip-current-se.json").read_text())["cells"]["blip:cs"]
    key = ["draw", "folds", "split", "estimand"]
    stored = pd.read_parquet(
        package.ARTIFACTS / "round-1" / "rows" / "blip-cs-estimates.parquet",
        columns=[*key, "psi", "se"],
        filters=[("draw", "<", cell["draws"]), ("stream", "==", "gated")],
    )
    present = pd.read_parquet(package.ARTIFACTS / "blip-current-se.parquet")
    truth = laws.truths(laws.CELLS["blip:cs"])
    tables = {}
    for name, rows in (("stored", stored), ("present", present)):
        table = rows.assign(estimand=rows["estimand"].astype(str)).set_index(key)
        assert table.index.is_unique and len(table) == 5 * cell["split_fits"]
        medians = table["se"].groupby(["folds", "estimand"]).transform("median")
        assert (table["se"] <= 10.0 * medians)[table["se"].notna()].all()
        tables[name] = table.sort_index()
    assert tables["stored"].index.equals(tables["present"].index)
    ratio = (tables["present"]["se"] / tables["stored"]["se"]).groupby("folds").median()
    for folds, value in cell["median_se_ratio"].items():
        assert ratio[int(folds)] == pytest.approx(value, abs=6e-5)
    for name, table in tables.items():
        z = (table["psi"] - table.index.get_level_values("estimand").map(truth)) / table["se"]
        spread = np.log(z.groupby(["folds", "estimand"]).std(ddof=0)).unstack()[list(truth)]
        for folds, read in cell["log_sd_ratio"]["folds"].items():
            np.testing.assert_allclose(
                spread.loc[int(folds)] - spread.loc[10], read[name], atol=6e-5
            )
