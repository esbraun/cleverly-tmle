"""What ``ovb-limit-default-level`` adds to the ``ovb_limit`` rows (X321).

Each row of a bound with a feature cites the study beside the one that opened it. The study read every limit one side at a
time, at the 95% level the package reports by default and at 97.5%, so the row covers both levels
and its sentence gives the lowest coverage of its cells. These tests recompute that from the
committed artifacts. Three controls show that a red, a missing and a misspelt cell are each seen.
"""

from __future__ import annotations

import inspect
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from cleverly.sensitivity.omitted_variable import omitted_variable_bounds, robustness_value
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import VERDICT_EVIDENCE, StudyCells, VerdictEvidence
from tests.studies import ovb_limit_default_level as study
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.manifest import read_rows

pytestmark = pytest.mark.xdist_group("ovb_limit_default_level_registry")

#: The family that measures each level.
FAMILIES = {
    study.DEFAULT_LEVEL: study.DEFAULT_FAMILY,
    study.MEASURED_LEVEL: study.UPPER_FAMILY,
}
PAGE = (
    Path(__file__).resolve().parents[2]
    / "docs/technical-reference/method-evidence/ovb-limit-default-level.md"
)
#: The rows of a bound with a feature. A bound without one has rows of its own studies.
ROWS = [
    row
    for row in VERDICT_EVIDENCE
    if row.instrument == "ovb_limit"
    and row.rule not in (interpretation.PLAIN_BOUND, interpretation.PLUGIN_BOUND)
]


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    rows = pd.read_csv(study.STUDY.artifacts / "properties.csv")
    return rows.set_index(rows["property"] + "/" + rows["cell"])


def _cells(row: VerdictEvidence) -> tuple[str, ...]:
    """The cells of this study that a row cites."""
    (record,) = [record for record in row.studies if record.study == study.STUDY.slug]
    return record.cells


def _parameters(row: VerdictEvidence) -> set[tuple[str, str]]:
    """The study cells and parameters whose bound reads the row's rule and states a verdict."""
    return {
        (cell, label)
        for cell in study.CELLS
        for label in study.labels(cell)
        if study.gated(cell, label) and "+".join(study.feature_rule(cell, label)) == row.rule
    }


def _check(row: VerdictEvidence, table: pd.DataFrame) -> None:
    """The row cites every passing cell of its rule and no other."""
    cited = _cells(row)
    unknown = [cell for cell in cited if cell not in table.index]
    assert not unknown, f"{row.rule} cites unknown cells {unknown}"
    red = [cell for cell in cited if not table.loc[cell, ["passed", "property_passed"]].all()]
    assert not red, f"{row.rule} cites red cells {red}"
    assert set(table.loc[list(cited), "role"]) == {"positive"}
    due = {
        f"{family}/{cell}_{label}_{end}__{strength}"
        for family in FAMILIES.values()
        for cell, label in _parameters(row)
        for end in study.ENDS
        for strength in study.STRENGTHS
    }
    assert set(cited) == due, f"{row.rule} leaves out {sorted(due - set(cited))}"


def test_every_rule_cites_its_passing_cells(table: pd.DataFrame) -> None:
    assert len(ROWS) == 13
    for row in ROWS:
        _check(row, table)
    cited = [cell for row in ROWS for cell in _cells(row)]
    assert len(cited) == len(set(cited)) == 2 * 2 * len(study.GATED_ENDS)


def _with_cells(row: VerdictEvidence, cells: tuple[str, ...]) -> VerdictEvidence:
    return replace(row, studies=(row.studies[0], StudyCells(study.STUDY.slug, cells)))


def test_control_a_red_cell_is_seen(table: pd.DataFrame) -> None:
    red = table.copy()
    red.loc[_cells(ROWS[0])[0], "passed"] = False
    with pytest.raises(AssertionError, match="cites red cells"):
        _check(ROWS[0], red)


def test_control_a_missing_cell_is_seen(table: pd.DataFrame) -> None:
    with pytest.raises(AssertionError, match="leaves out"):
        _check(_with_cells(ROWS[0], _cells(ROWS[0])[1:]), table)


def test_control_a_misspelt_cell_is_seen(table: pd.DataFrame) -> None:
    first, *rest = _cells(ROWS[0])
    wrong = _with_cells(ROWS[0], (first.replace("lower", "lowest"), *rest))
    with pytest.raises(AssertionError, match="cites unknown cells"):
        _check(wrong, table)


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.rule)
def test_the_sentence_gives_the_lowest_coverage(row: VerdictEvidence, table: pd.DataFrame) -> None:
    lowest = interpretation._OVB_LOWEST[row.rule]
    assert set(lowest) == set(FAMILIES) == row.scope.levels
    for level, family in FAMILIES.items():
        cells = [cell for cell in _cells(row) if cell.startswith(f"{family}/")]
        assert set(table.loc[cells, "nominal_coverage"]) == {level}
        assert lowest[level] == pytest.approx(table.loc[cells, "coverage"].min(), abs=0.00051)
        assert f"{100 * lowest[level]:.1f}% for a {100 * level:g}% limit" in row.sentence
    assert "nominal level" not in row.sentence


def test_the_rows_cover_the_level_the_package_reports_and_both_strengths() -> None:
    for function in (omitted_variable_bounds, robustness_value):
        assert inspect.signature(function).parameters["level"].default == study.DEFAULT_LEVEL
    strongest = 0.0
    for cf_y, cf_d, rho in study.STRENGTHS.values():
        strongest = max(strongest, abs(rho) * (cf_y * cf_d / (1.0 - cf_d)) ** 0.5)
        for row in ROWS:
            assert f"cf_y {cf_y}, cf_d {cf_d}" in row.sentence
    assert all(row.scope.strength_max == pytest.approx(strongest) for row in ROWS)


def test_the_draws_inside_each_row_cover_inside_the_band(table: pd.DataFrame) -> None:
    """The gates read every reported limit. No cell passes on the draws outside its row."""
    floor = study.STUDY.margins.calibration_coverage[0]
    lowest = {}
    for cell in (cell for row in ROWS for cell in _cells(row)):
        if not cell.startswith(f"{study.DEFAULT_FAMILY}/"):
            continue
        row = table.loc[cell]
        draws = round(row["in_scope_share"] * row["in_scope_share_draws"])
        hits = round(row["in_scope_coverage"] * draws)
        lowest[cell] = clopper_pearson(hits, draws, confidence_level=0.99).low
    worst = min(lowest, key=lowest.__getitem__)
    assert worst == f"{study.DEFAULT_FAMILY}/S7_optimal_upper__measured"
    assert lowest[worst] == pytest.approx(0.9285, abs=5e-4) and lowest[worst] > floor


def test_the_declared_shortfalls_are_the_lowest_cells(table: pd.DataFrame) -> None:
    """The two ends that the study declared short before it ran, near the declared coverage."""
    coverage = table.loc[table["property"] == study.DEFAULT_FAMILY].set_index("cell")["coverage"]
    for end, declared in study.EXPECTED_SHORT.items():
        assert coverage[f"{end}__measured"] == pytest.approx(declared, abs=0.005)
    gated = coverage[[f"{end}__{at}" for end in study.GATED_ENDS for at in study.STRENGTHS]]
    lowest = gated.groupby(gated.index.str.rsplit("__", n=1).str[0]).min().nsmallest(2)
    assert list(lowest.index) == list(study.EXPECTED_SHORT)


def test_the_page_states_the_licensed_draws_at_z_1() -> None:
    """The one place where the ``intermediate`` row speaks for draws that no cell gates."""
    columns = ["property", "cell", "in_scope", "covered", "covered_975"]
    columns += ["estimate", "std_error", "truth"]
    rows = read_rows(study.STUDY.artifacts / "property-replicates.parquet", columns=columns)
    rows = rows.loc[rows["property"] == study.DEFAULT_FAMILY]
    rows["shift"] = (rows["estimate"] - rows["truth"]) / rows["std_error"]
    every = rows.groupby("cell")["shift"].mean()
    rows = rows.loc[rows["in_scope"] == 1]
    text = PAGE.read_text(encoding="utf-8")
    for end in study.ENDS:
        for strength in study.READS:
            cell = rows.loc[rows["cell"] == f"O2_cde_z1_{end}__{strength}"]
            assert len(cell) == 50
            hits = int(cell["covered"].sum())
            interval = clopper_pearson(hits, len(cell), confidence_level=0.99)
            line = f"| {end} | {strength} | {hits} | {interval.low:.3f} to {interval.high:.3f} | "
            assert f"{line}{int(cell['covered_975'].sum())} |" in text
    licensed = rows.groupby("cell")["shift"].mean()
    # Both ends move inward on the licensed draws, and neither moves over all draws.
    assert licensed["O2_cde_z1_lower__measured"] == pytest.approx(0.79, abs=0.005)
    assert licensed["O2_cde_z1_upper__measured"] == pytest.approx(-0.47, abs=0.005)
    assert every.filter(like="O2_cde_z1").abs().max() < 0.1
    assert "the lower one by 0.79 SE on average and the upper one by 0.47 SE" in text
