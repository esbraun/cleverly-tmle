"""The committed records of S-l2 and S-l3 (X54 (l), plan 5.8), recomputed from their moments.

:func:`~tests.studies.few_cluster_longitudinal_record.record_differences` reads the whole record and
replays every 200th key (seven of S-l2's 1,379) at the declared boundaries. ``test_few_cluster_longitudinal_record.py`` shows on a
constructed record that it catches a damaged one.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from cleverly import _inference_status as status
from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_longitudinal_designs as designs
from tests.studies import few_cluster_longitudinal_looks as looks
from tests.studies import few_cluster_longitudinal_msm as msm
from tests.studies import few_cluster_longitudinal_pilot as pilot
from tests.studies import few_cluster_longitudinal_record as record
from tests.studies import few_cluster_moments as fm
from tests.studies import few_cluster_sequential as seq
from tests.studies.evidence import red_cells
from tests.studies.evidence.inference import clopper_pearson


@pytest.mark.parametrize("spec", [designs.S_L2, msm.S_L3], ids=["s-l2", "s-l3"])
def test_a_committed_record_is_its_moments(spec: designs.Spec) -> None:
    """Until the study has run, its directory must hold none of the record's files."""
    here = record.gates_path(spec).parent
    if not (here / record.PROPERTIES).exists():
        assert not any((here / name).exists() for name in record.FILES)
        return
    table = pd.read_csv(here / pilot.GATES)
    replayed = looks.property_keys(spec, table)[::200]
    assert record.record_differences(here, spec=spec, table=table, replayed=replayed) == []


@pytest.mark.parametrize("spec", [designs.S_L2, msm.S_L3], ids=["s-l2", "s-l3"])
def test_the_declaration_is_its_pilots_reading(spec: designs.Spec) -> None:
    """The declared gates and the sizing table recompute from the committed pilot cells, no key's
    pass probability is below its target, and the chance of any false red is within the study's
    allowance (plan 5.0)."""
    here = record.gates_path(spec).parent
    if not (here / pilot.GATES).exists():
        assert not (here / pilot.SIZING).exists()
        return
    cells = pd.read_csv(here / pilot.CELLS, keep_default_na=False, na_values=[""])
    cells["regimen"] = cells["regimen"].fillna("")
    gates = pilot.gates_table(cells)
    pd.testing.assert_frame_equal(gates, pd.read_csv(here / pilot.GATES), check_dtype=False)
    tables = {
        pilot.CELLS: cells,
        pilot.GATES: gates,
        pilot.LICENSING: pilot.licensing_table(cells),
        pilot.FOLLOW: pd.read_csv(here / pilot.FOLLOW),
        pilot.TIMING: pd.read_csv(here / pilot.TIMING),
    }
    sizing = pilot.sizing(tables, spec)
    committed = pd.read_csv(here / pilot.SIZING, keep_default_na=False, na_values=[""])
    pd.testing.assert_frame_equal(
        sizing.replace("", np.nan), committed, check_dtype=False, rtol=1e-6
    )
    value = sizing.set_index("row")["value"]
    assert value["keys below target"] == 0
    assert value["chance of any false red"] <= pilot.STUDY_ERROR


def test_the_pages_operating_figures_are_exact() -> None:
    """The page's pass probabilities and look bias follow from the critical miss counts of
    :func:`~tests.studies.few_cluster_sequential.coverage_bound`, by a binomial recursion."""

    def bound(misses: int, draws: int, z: float) -> seq.Bound:
        return seq.coverage_bound({f"hits__{fm.POSITIVE_ARM}": draws - misses}, draws, z)

    def passes(draws: int, z: float) -> int:
        return max(
            m for m in range(draws // 5) if bound(m, draws, z).toward_pass >= seq.COVERAGE_FLOOR
        )

    last = seq.LOOKS[-1]
    allowed = {n: passes(n, seq.Z_FINAL if n == last else seq.Z_INTERIM) for n in seq.LOOKS}
    failing = {
        n: min(m for m in range(n // 5) if bound(m, n, seq.Z_FAIL).toward_fail < seq.COVERAGE_FLOOR)
        for n in seq.LOOKS[:-1]
        if n >= seq.FIRST_FAIL_LOOK
    }
    assert list(allowed.values()) == [64, 149, 237, 418, 730]
    assert failing == {3_000: 356, 5_000: 572}
    fixed = max(
        m
        for m in range(last // 5)
        if clopper_pearson(last - m, last, confidence_level=0.99).low >= seq.COVERAGE_FLOOR
    )
    assert fixed == 731

    def looked(coverage: float) -> float:
        going, before, total = np.ones(1), 0, 0.0
        for n in seq.LOOKS:
            step = binom.pmf(np.arange(n - before + 1), n - before, 1 - coverage)
            going, before = np.convolve(going, step), n
            total += going[: allowed[n] + 1].sum()
            going[: allowed[n] + 1] = 0.0
            if n in failing:
                going[failing[n] :] = 0.0
        return float(total)

    page = (designs.ROOT / designs.STUDY.document).read_text(encoding="utf-8")
    section = page.split("**Looks.**", 1)[1].split("## Two replicate counts", 1)[0]
    rows = re.findall(r"^\| (0\.\d+) \| (0\.\d+) \| (0\.\d+) \|$", section, re.MULTILINE)
    assert len(rows) == 5
    for coverage, one, five in rows:
        misses = 1 - float(coverage)
        assert one == f"{binom.cdf(fixed, last, misses):.{len(one) - 2}f}"
        assert five == f"{looked(float(coverage)):.{len(five) - 2}f}"

    first = seq.LOOKS[0]
    counts = np.arange(allowed[first] + 1)
    table = page.split("## Two replicate counts", 1)[1].split("\n## ", 1)[0]
    printed = re.findall(r"^\| (0\.\d+) \| \+(0\.\d+)", table, re.MULTILINE)
    assert len(printed) == 2
    for coverage, error in printed:
        weight = binom.pmf(counts, first, 1 - float(coverage))
        mean = 1 - (weight * counts).sum() / weight.sum() / first - float(coverage)
        assert error == f"{mean:.4f}"


def _floors() -> dict[tuple[str, status.PanelDesign, str], int]:
    """Each package key's recorded floor (``point-floors.csv``)."""
    table = pd.read_csv(designs.STUDY.artifact(record.FLOORS))
    assert (table["unowned"] == 0).all()
    return {
        (row.package_family, law.DESIGNS_BY_NAME[row.design].package, row.kind): int(row.floor)
        for row in table.itertuples()
    }


def test_the_package_tables_are_the_recorded_floors() -> None:
    """Every ``LTMLE`` entry is its recorded floor, raised to its family's; a transfer red raises the
    family's own (plan 5.4), and no entry lacks a measured key."""
    recorded = _floors()
    transfer = {
        family: law.DESIGNS_BY_NAME[name].package
        for family, name, kind in record.SHIPPED_BEFORE
        if kind == "contrast_always_never"
    }
    for family, before in record.CONTRAST_FLOORS_BEFORE.items():
        own = recorded[(family, transfer[family], "contrast_always_never")]
        assert status.CLUSTER_INTERVAL_FLOORS[family] == max(before, own)
    assert dict(status.LONGITUDINAL_ESTIMAND_FLOORS) == {
        key: max(floor, status.CLUSTER_INTERVAL_FLOORS[key[0]]) for key, floor in recorded.items()
    }
    # A shipped entry never falls (plan 5.4).
    for (family, name, kind), before in record.SHIPPED_BEFORE.items():
        key = (family, law.DESIGNS_BY_NAME[name].package, kind)
        assert status.LONGITUDINAL_ESTIMAND_FLOORS[key] >= before


#: The transfer keys raised above their shipped entry whose reds were diagnosed and show no
#: defect. A raised key outside this list is a defect suspect.
DIAGNOSED_TRANSFER_RAISES: frozenset[tuple[str, str, str]] = frozenset()


def test_every_raised_transfer_entry_was_diagnosed() -> None:
    """A red at or above a shipped entry raises it only once its cause is known."""
    recorded = _floors()
    raised = {
        key
        for key, before in record.SHIPPED_BEFORE.items()
        if recorded[(key[0], law.DESIGNS_BY_NAME[key[1]].package, key[2])] > before
    }
    assert raised == DIAGNOSED_TRANSFER_RAISES


def test_the_magnitude_bounds_are_the_pilots() -> None:
    """Each rule and stochastic key's follow-share bound and each policy key's shift bound are the
    ones the pilot declared, and no such key ships a floor without its bound."""
    here = designs.STUDY.artifacts
    cells = pd.read_csv(here / pilot.CELLS, keep_default_na=False, na_values=[""])
    cells["regimen"] = cells["regimen"].fillna("")
    declared = pilot.follow_bounds(pd.read_csv(here / pilot.FOLLOW), pilot.removed_rules(cells))
    expected = {
        (family, law.DESIGNS_BY_NAME[name].package, f"{regimen}_{effect}"): bound
        for (family, name, regimen), bound in declared.items()
        for effect in ("contrast", "mean")
    }
    longitudinal = {
        key: bound
        for table in (status.MEASURED_FOLLOW_SHARES, status.MEASURED_SHIFT_BOUNDS)
        for key, bound in table.items()
        if len(key) == 3
    }
    assert longitudinal == expected
    assert {
        key
        for key in status.LONGITUDINAL_ESTIMAND_FLOORS
        if key[2].startswith(("rule_", "stochastic_", "policy_"))
    } == set(expected)


def test_no_recorded_floor_exceeds_the_package() -> None:
    """The ledger reads one owner per key (``red_cells``), so no key may hold a floor above its
    entry, and each of the two transfer contrasts is a measured key."""
    keys = {f"key/{family}/{design}/{kind}" for family, design, kind in _names()}
    assert keys >= red_cells.TRANSFER_CONTRASTS
    path = designs.STUDY.artifact(record.FLOORS)
    assert red_cells.moment_floor_keys(path, raised=True) == []


def _names() -> list[tuple[str, str, str]]:
    table = pd.read_csv(designs.STUDY.artifact(record.FLOORS))
    return list(table[["family", "design", "kind"]].itertuples(index=False, name=None))


def test_the_moment_files_are_the_records() -> None:
    """The study module spells its files out, because the record module imports it."""
    assert designs.STUDY.moment_files == record.MOMENT_FILES


def test_the_primary_reads_the_property_fit() -> None:
    """The primary's row is the shipped interval of the property run's own fit configuration: on
    one draw it equals the ``t_reference`` reading :func:`fit_rows` writes."""
    frame, truth = designs.draw_scenario(designs.SCENARIO, designs.PRIMARY_N, 0)
    (row,) = designs.cleverly_rows(frame, truth, designs.SCENARIO, 0)
    design = law.DESIGNS_BY_NAME[designs.PRIMARY_DESIGN]
    rows, dropped = designs.fit_rows(
        designs.PRIMARY_FIT, design, "equal40", 10, 0, frame, requested=1
    )
    cell = designs.cell_name(
        designs.PRIMARY_FIT, design.name, designs.PRIMARY_ESTIMAND, "equal40", 10, "t_reference"
    )
    (own,) = [r for r in rows if r["cell"] == cell]
    assert not dropped
    assert row["n"] == designs.PRIMARY_N
    for name in ("truth", "estimate", "std_error", "covered"):
        assert row[name] == pytest.approx(own[name], rel=1e-12), name


def test_the_page_tables_are_the_package_tables() -> None:
    """The two floor grids of the evidence page hold every ``LTMLE`` entry of the package."""
    page = (designs.ROOT / designs.STUDY.document).read_text(encoding="utf-8")
    sections = {
        "ltmle_in_sample": "### In-sample `LTMLE`",
        "ltmle_cross_fitted": "### Cross-fitted `LTMLE`",
    }
    printed: dict[tuple[str, status.PanelDesign, str], int] = {}
    for family, heading in sections.items():
        kinds: list[str] = []
        for line in page.split(heading, 1)[1].split("\n#", 1)[0].splitlines():
            cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
            if cells[0] == "design":
                kinds = cells[1:]
            elif cells[0] in law.DESIGNS_BY_NAME:
                design = law.DESIGNS_BY_NAME[cells[0]].package
                printed |= {
                    (family, design, kind): int(entry)
                    for kind, entry in zip(kinds, cells[1:], strict=True)
                    if entry != "none"
                }
    assert printed == dict(status.LONGITUDINAL_ESTIMAND_FLOORS)
