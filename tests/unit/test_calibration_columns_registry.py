"""The caps on covariates and columns that ``calibration-columns`` earns for four registry rows (X344).

The four are the global tests of a continuous-time fit: ``censored_pit`` and ``path_pit``, each on
its survival and its censoring models. Every number of the row is read back from the committed run.
The width of a cell is the one that its fits recorded, not the one that it declares.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from typing import Any, Literal

import pandas as pd
import pytest

from cleverly.validation._interpretation import (
    VERDICT_EVIDENCE,
    CalibrationCell,
    FitConfiguration,
    VerdictEvidence,
    check_scope_containment,
)
from tests.studies import calibration_columns as study
from tests.studies import calibration_columns_properties as properties
from tests.studies.evidence.manifest import read_row_columns
from tests.unit import test_longitudinal_calibration_registry as path_registry
from tests.unit import test_survival_calibration_continuous_registry as pit_registry

pytestmark = pytest.mark.xdist_group("calibration_columns_registry")

ARTIFACTS = study.STUDY.artifacts
GATES = pd.read_csv(ARTIFACTS / study.GATES_ARTIFACT).set_index(["cell", "reading"])
KEYS = tuple(study.ROWS)
#: Each cap, with the words of its containment message.
CAPS = {
    "covariates_per_row_max": ": covariates per row",
    "covariates_squared_per_row_max": ": squared covariates per row",
    "columns_squared_per_row_max": ": squared fitted columns per row",
}
P, P_SQUARED, D_SQUARED = CAPS


@cache
def _records() -> pd.DataFrame:
    """The record of every key of the committed run."""
    columns = [
        "property",
        "cell",
        "replicate",
        *(f"record_{name}" for name in study.RECORD_COLUMNS),
    ]
    rows = pd.DataFrame(read_row_columns(ARTIFACTS / "property-replicates.parquet", columns))
    return properties.fit_records(rows)


@cache
def _published() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS / "properties.csv")


def _row(key: tuple[str, str]) -> VerdictEvidence:
    (row,) = [
        row
        for row in VERDICT_EVIDENCE
        if (row.instrument, row.rule) == key and study.STUDY.slug in row.study_ids
    ]
    return row


def _id(cell: str, curve: str) -> str:
    return f"{study.FAMILY}/{cell}__{curve}"


def _configuration(key: tuple[str, str], cell: study.Cell, like: FitConfiguration) -> Any:
    """What a fit of a cell records, with the fewest columns that any of its fold models fitted."""
    instrument, curve = key
    records = _records()
    mine = records.loc[records["group"] == cell.name]
    share = mine[f"{curve}_observed_share"].astype(float)
    built = replace(
        like,
        n=cell.n,
        covariates_per_row=cell.covariates / cell.n,
        fitted_columns=float(mine[f"{curve}_columns_min"].min()),
        observed_share=float(share.mean()),
    )
    if instrument == "censored_pit":
        competing = study.laws.LAWS[cell.law].competing
        built = replace(
            built,
            outcome_family="competing_risks" if competing else "survival",
            causes=2 if competing else 1,
        )
    return built, (float(share.min()), float(share.max()))


@cache
def _cells(key: tuple[str, str]) -> dict[str, CalibrationCell]:
    """The cells of this study that the caps of a row rest on, as the committed run left them."""
    instrument, curve = key
    support = study.ROWS[key]
    if instrument == "censored_pit":
        like = pit_registry._configuration("F1", curve, 0.4)
    else:
        like = path_registry._configuration("CF1", curve, instrument, 0.4)
    cells = {}
    for kind, names in (("size", (*support.size, *support.default)), ("power", support.power)):
        for name in names:
            configuration, shares = _configuration(key, study.CELLS[name], like)
            verdict: Literal["size", "power"] = "size" if kind == "size" else "power"
            assert GATES.loc[(name, curve), "role"] == kind
            cells[_id(name, curve)] = CalibrationCell(
                kind=verdict,
                passed=GATES.loc[(name, curve), "verdict"] == "pass",
                configuration=configuration,
                observed_shares=shares,
            )
    return cells


def _registered(key: tuple[str, str]) -> dict[str, CalibrationCell]:
    """The cells of the row's first study."""
    instrument, curve = key
    if instrument == "censored_pit":
        return pit_registry._cells(curve)
    return path_registry._cells((instrument, curve, "ContinuousLongitudinalTMLE"))


def _wide(key: tuple[str, str], cells: dict[str, CalibrationCell]) -> dict[str, CalibrationCell]:
    """The cells that fit the width of a cap on every fold: all but those of the default library."""
    default = {_id(name, key[1]) for name in study.ROWS[key].default}
    return {name: cell for name, cell in cells.items() if name not in default}


def _caps(row: VerdictEvidence, cells: dict[str, CalibrationCell]) -> dict[str, float]:
    """The largest caps that the cells support: the smaller of the size and the power cells'."""
    reads = {
        P: lambda fit: fit.covariates_per_row,
        P_SQUARED: lambda fit: fit.covariates_per_row**2 * fit.n,
        D_SQUARED: lambda fit: fit.fitted_columns**2 / fit.n,
    }
    at = [cell for cell in cells.values() if cell.passed]
    return {
        axis: min(
            max((read(cell.configuration) for cell in at if cell.kind == kind), default=0.0)
            for kind in ("size", "power")
        )
        for axis, read in reads.items()
    }


@pytest.mark.parametrize("key", KEYS, ids="-".join)
def test_the_committed_run_gives_the_row_its_caps(key: tuple[str, str]) -> None:
    primary = pd.read_csv(ARTIFACTS / "performance-tests.csv")["passed"].astype(bool).all()
    found = study.final_outcome(_published(), _records(), primary_passed=bool(primary))
    assert found[key] == study.NEW


@pytest.mark.parametrize("key", KEYS, ids="-".join)
def test_the_row_cites_every_cell_that_its_caps_rest_on(key: tuple[str, str]) -> None:
    (cited,) = [part.cells for part in _row(key).studies if part.study == study.STUDY.slug]
    assert set(cited) == set(_cells(key)) == {_id(c, key[1]) for c in study.ROWS[key].cells}


@pytest.mark.parametrize("key", KEYS, ids="-".join)
def test_the_caps_are_those_of_the_cells_that_fit_the_width(key: tuple[str, str]) -> None:
    row = _row(key)
    cells = _wide(key, _cells(key))
    found = _caps(row, cells)
    for axis, words in CAPS.items():
        cap = getattr(row.scope, axis)
        if key[0] == "path_pit" and axis == P_SQUARED:
            # Every cell fits three covariates, so the row keeps the cap of its first study.
            assert cap == pytest.approx(3**2 / row.scope.n_min)
        assert cap == pytest.approx(found[axis], rel=1e-12), axis
        # Control: one percent more is past the cells.
        raised = replace(row, scope=replace(row.scope, **{axis: 1.01 * cap}))
        assert any(words in text for text in check_scope_containment(raised, _all(key))), axis
    assert check_scope_containment(row, _all(key)) == []


def _all(key: tuple[str, str]) -> dict[str, CalibrationCell]:
    return {**_registered(key), **_cells(key)}


@pytest.mark.parametrize("key", KEYS, ids="-".join)
def test_the_default_library_does_not_carry_the_cap(key: tuple[str, str]) -> None:
    """Its fits chose narrower models on some folds, so its cells alone earn less than the cap."""
    row = _row(key)
    support = study.ROWS[key]
    named = {_id(name, key[1]) for name in (*support.default, *support.power)}
    cells = {name: cell for name, cell in _cells(key).items() if name in named}
    assert _caps(row, cells)[D_SQUARED] < 0.5 * row.scope.columns_squared_per_row_max


@pytest.mark.parametrize("curve", study.CURVES)
def test_the_size_cell_at_8000_rows_holds_the_cap_at_that_size(curve: str) -> None:
    """S5 fits twice the columns of S1 at four times the rows, which is the same cap."""
    key = ("censored_pit", curve)
    cap = _row(key).scope.columns_squared_per_row_max
    alone = _wide(key, _cells(key))
    s5 = _id("S5", curve)
    assert alone[s5].configuration.n == 8_000
    assert _caps(_row(key), {n: c for n, c in alone.items() if c.kind == "power" or n == s5})[
        D_SQUARED
    ] == pytest.approx(cap)
    # Control: a failed S5 gives the row back the caps of its first study.
    red = _published().copy()
    red.loc[red["cell"] == f"S5__{curve}", "passed"] = False
    assert study.final_outcome(red, _records(), primary_passed=True)[key] == study.COMMITTED


@pytest.mark.parametrize("key", KEYS, ids="-".join)
def test_the_shares_of_the_wide_fits_lie_in_the_scope(key: tuple[str, str]) -> None:
    """The size cells draw the laws of the first study, so the mean share of each lies in its range."""
    low, high = _row(key).scope.observed_share_range or (0.0, 1.0)
    for name, cell in _cells(key).items():
        if cell.kind == "size":
            assert cell.configuration.observed_share is not None
            assert low <= cell.configuration.observed_share <= high, name


# ---- the sentences -----------------------------------------------------------------------------


def _rates(cells: tuple[str, ...], curve: str) -> list[float]:
    return sorted(float(GATES.loc[(cell, curve), "rate"]) for cell in cells)


def _percent(rates: list[float]) -> str:
    low, high = f"{100 * rates[0]:.0f}%", f"{100 * rates[-1]:.0f}%"
    return low if low == high else f"{low} to {high}"


@pytest.mark.parametrize("key", KEYS, ids="-".join)
def test_the_rows_state_the_measured_rates(key: tuple[str, str]) -> None:
    curve = key[1]
    support, sentence = study.ROWS[key], _row(key).sentence
    sizes = _rates((*support.size, *support.default), curve)
    assert f"false-alarm rate of {sizes[0]:.3f} to {sizes[-1]:.3f}" in sentence
    wide = [_rates((support.control,), c)[0] for c in study.CURVES]
    assert f"{100 * wide[0]:.0f}% (survival) and {100 * wide[1]:.0f}% (censoring)" in sentence
    power = _rates(support.power, curve)
    if key[0] == "path_pit":
        assert f"in {100 * power[0]:.1f}% of fits" in sentence
        return
    assert f"in {_percent(power)} of fits whose models all hold" in sentence
    registered, raised = (("R1", "R2"), ("R5", "R6"))
    if curve == "censoring":
        registered, raised = (("R3", "R4"), ("R7", "R8"))
        assert f"in only {_percent(_rates(registered, curve))} of samples" in sentence
        assert f"in {_percent(_rates(raised, curve))} of fits with the default library" in sentence
    else:
        both = _rates((*registered, *raised), curve)
        assert f"in {_percent(both)} of fits with the default library" in sentence
