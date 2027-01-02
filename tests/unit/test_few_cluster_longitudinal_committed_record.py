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
from cleverly import _longitudinal_floors as longitudinal_floors
from tests.canonical.recorded_before import is_dated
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
from tests.studies.evidence.registry import StudyRecord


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


def _floors(
    study: StudyRecord = designs.STUDY,
) -> dict[tuple[str, status.PanelDesign, str], int]:
    """Each package key's recorded floor (``point-floors.csv``)."""
    table = pd.read_csv(study.artifact(record.FLOORS))
    assert (table["unowned"] == 0).all()
    return {
        (row.package_family, law.DESIGNS_BY_NAME[row.design].package, row.kind): int(row.floor)
        for row in table.itertuples()
    }


def _is_model(kind: str) -> bool:
    return kind.startswith("msm_")


def _entries(model: bool) -> dict[tuple[str, status.PanelDesign, str], int]:
    """The package's entries of the working models, or of the means and contrasts."""
    return {
        key: floor
        for key, floor in status.LONGITUDINAL_ESTIMAND_FLOORS.items()
        if _is_model(key[2]) == model
    }


#: The entries that ship at 40 because the recorded floor is not verified for the
#: shipped code, by family, design and kind.
UNMEASURED = status.UNMEASURED_LONGITUDINAL_ENTRIES

#: The mean and contrast entries on measured keys above their recorded floor, as (family, design, kind): (recorded,
#: shipped). The run counted the intervals that the former clipping rule showed (X340).
RAISED_ENTRIES: dict[tuple[str, str, str], tuple[int, int]] = {
    ("ltmle_in_sample", "k3_l3_none_end", "stochastic_mean"): (10, 40),
    ("ltmle_in_sample", "k3_l3_censored_end", "stochastic_mean"): (39, 40),
    ("ltmle_cross_fitted", "k3_l3_none_end", "stochastic_mean"): (14, 40),
}

#: The working-model entries above their recorded floor, as (family, design, kind): (recorded,
#: shipped). An identity coefficient can equal a plan mean or contrast of its design, and on one
#: binary node the intercept is the never mean under every link. The other raises are those of
#: ``MODEL_ENTRY_RAISES``, from refits after the run.
RAISED_MODEL_ENTRIES: dict[tuple[str, str, str], tuple[int, int]] = {
    ("ltmle_in_sample", "k1_l2_none_end", "msm_identity"): (6, 12),
    ("ltmle_in_sample", "k1_l2_none_end", "msm_log"): (6, 12),
    ("ltmle_in_sample", "k1_l2_none_end", "msm_logit"): (6, 12),
    ("ltmle_in_sample", "k1_l3_none_end", "msm_identity"): (6, 8),
    ("ltmle_in_sample", "k1_l3_none_end", "msm_log"): (6, 8),
    ("ltmle_in_sample", "k1_l3_none_end", "msm_logit"): (6, 8),
    ("ltmle_in_sample", "k1_l3_censored_end", "msm_identity"): (6, 9),
    ("ltmle_in_sample", "k1_l3_censored_end", "msm_log"): (6, 9),
    ("ltmle_in_sample", "k1_l3_censored_end", "msm_logit"): (6, 9),
    ("ltmle_in_sample", "k2_l2_none_end", "msm_identity"): (6, 8),
    ("ltmle_in_sample", "k2_l2_none_end", "msm_log"): (6, 8),
    ("ltmle_in_sample", "k2_l2_none_end", "msm_logit"): (6, 8),
    ("ltmle_in_sample", "k2_l2_censored_end", "msm_identity"): (6, 14),
    ("ltmle_in_sample", "k2_l2_censored_end", "msm_log"): (6, 13),
    ("ltmle_in_sample", "k2_l2_censored_end", "msm_logit"): (6, 14),
    ("ltmle_in_sample", "k2_l3_none_end", "msm_identity"): (30, 40),
    ("ltmle_in_sample", "k2_l3_none_end", "msm_log"): (30, 40),
    ("ltmle_in_sample", "k2_l3_none_end", "msm_logit"): (11, 40),
    ("ltmle_in_sample", "k2_l3_censored_end", "msm_identity"): (30, 39),
    ("ltmle_in_sample", "k2_l3_censored_end", "msm_log"): (30, 39),
    ("ltmle_in_sample", "k2_l3_censored_end", "msm_logit"): (20, 40),
    ("ltmle_in_sample", "k3_l2_none_end", "msm_logit"): (9, 17),
    ("ltmle_in_sample", "k3_l2_censored_end", "msm_log"): (19, 20),
    ("ltmle_in_sample", "k3_l2_censored_end", "msm_logit"): (14, 39),
    ("ltmle_in_sample", "k1_lc_none_end", "msm_identity"): (6, 7),
    ("ltmle_in_sample", "k1_lc_none_end", "msm_logit"): (6, 7),
    ("ltmle_in_sample", "k2_lc_censored_end", "msm_identity"): (6, 8),
    ("ltmle_in_sample", "k2_lc_censored_end", "msm_log"): (6, 8),
    ("ltmle_in_sample", "k2_lc_censored_end", "msm_logit"): (6, 8),
    ("ltmle_cross_fitted", "k1_l2_none_end", "msm_identity"): (5, 8),
    ("ltmle_cross_fitted", "k1_l2_none_end", "msm_log"): (5, 8),
    ("ltmle_cross_fitted", "k1_l2_none_end", "msm_logit"): (6, 8),
    ("ltmle_cross_fitted", "k1_l2_censored_end", "msm_identity"): (5, 10),
    ("ltmle_cross_fitted", "k1_l2_censored_end", "msm_log"): (5, 7),
    ("ltmle_cross_fitted", "k1_l2_censored_end", "msm_logit"): (6, 8),
    ("ltmle_cross_fitted", "k1_l3_none_end", "msm_identity"): (5, 11),
    ("ltmle_cross_fitted", "k1_l3_none_end", "msm_log"): (5, 11),
    ("ltmle_cross_fitted", "k1_l3_none_end", "msm_logit"): (5, 11),
    ("ltmle_cross_fitted", "k1_l3_censored_end", "msm_identity"): (5, 14),
    ("ltmle_cross_fitted", "k1_l3_censored_end", "msm_log"): (5, 16),
    ("ltmle_cross_fitted", "k1_l3_censored_end", "msm_logit"): (5, 9),
    ("ltmle_cross_fitted", "k2_l2_none_end", "msm_identity"): (5, 14),
    ("ltmle_cross_fitted", "k2_l2_none_end", "msm_log"): (5, 14),
    ("ltmle_cross_fitted", "k2_l2_none_end", "msm_logit"): (5, 9),
    ("ltmle_cross_fitted", "k2_l2_censored_end", "msm_identity"): (5, 19),
    ("ltmle_cross_fitted", "k2_l2_censored_end", "msm_log"): (6, 15),
    ("ltmle_cross_fitted", "k2_l2_censored_end", "msm_logit"): (6, 12),
    ("ltmle_cross_fitted", "k2_l3_none_end", "msm_identity"): (19, 40),
    ("ltmle_cross_fitted", "k2_l3_none_end", "msm_log"): (15, 40),
    ("ltmle_cross_fitted", "k2_l3_none_end", "msm_logit"): (8, 40),
    ("ltmle_cross_fitted", "k2_l3_censored_end", "msm_identity"): (20, 40),
    ("ltmle_cross_fitted", "k2_l3_censored_end", "msm_log"): (16, 40),
    ("ltmle_cross_fitted", "k2_l3_censored_end", "msm_logit"): (8, 40),
    ("ltmle_cross_fitted", "k3_l2_none_end", "msm_identity"): (15, 40),
    ("ltmle_cross_fitted", "k3_l2_none_end", "msm_log"): (10, 40),
    ("ltmle_cross_fitted", "k3_l2_none_end", "msm_logit"): (10, 40),
    ("ltmle_cross_fitted", "k3_l2_censored_end", "msm_identity"): (15, 39),
    ("ltmle_cross_fitted", "k3_l2_censored_end", "msm_log"): (8, 40),
    ("ltmle_cross_fitted", "k3_l2_censored_end", "msm_logit"): (13, 39),
    ("ltmle_cross_fitted", "k2_l2_censored_survival", "msm_identity"): (12, 13),
    ("ltmle_cross_fitted", "k2_l2_censored_survival", "msm_log"): (12, 13),
    ("ltmle_cross_fitted", "k2_l2_censored_survival", "msm_logit"): (12, 13),
    ("ltmle_cross_fitted", "k1_lc_none_end", "msm_identity"): (5, 7),
    ("ltmle_cross_fitted", "k1_lc_none_end", "msm_log"): (6, 8),
    ("ltmle_cross_fitted", "k1_lc_none_end", "msm_logit"): (5, 7),
    ("ltmle_cross_fitted", "k2_lc_censored_end", "msm_identity"): (5, 13),
    ("ltmle_cross_fitted", "k2_lc_censored_end", "msm_log"): (5, 15),
    ("ltmle_cross_fitted", "k2_lc_censored_end", "msm_logit"): (5, 12),
}


def test_the_working_model_entries_are_the_recorded_floors() -> None:
    """Every ``msm_*`` entry is its recorded floor, but for the declared raises, and an identity
    entry is no lower than any mean or contrast entry of its family and design."""
    recorded, entries = _floors(msm.STUDY), _entries(model=True)
    names = {design.package: design.name for design in law.DESIGNS}
    assert set(entries) == set(recorded) and len(recorded) == 180
    assert {
        (family, names[design], kind): (recorded[(family, design, kind)], entry)
        for (family, design, kind), entry in entries.items()
        if entry != recorded[(family, design, kind)] and (family, design, kind) not in UNMEASURED
    } == {
        (family, name, kind): pair
        for (family, name, kind), pair in RAISED_MODEL_ENTRIES.items()
        if (family, law.DESIGNS_BY_NAME[name].package, kind) not in UNMEASURED
    }
    for (family, design, _), entry in _entries(model=False).items():
        assert entries[(family, design, "msm_identity")] >= entry


def test_the_raises_are_later_than_the_recorded_run() -> None:
    """The refits raised the recorded floors without changing the original run."""
    recorded = _floors(msm.STUDY)
    raises = {
        (family, status.PanelDesign(*design), kind): entry
        for family, design, entries in longitudinal_floors.MODEL_ENTRY_RAISES
        for kind, entry in zip(longitudinal_floors.MODEL_KINDS, entries, strict=True)
        if entry is not None
    }
    assert all(recorded[key] < entry for key, entry in raises.items())
    assert is_dated(msm.STUDY.artifacts.name)
    assert raises
    assert all(status.LONGITUDINAL_ESTIMAND_FLOORS[key] >= entry for key, entry in raises.items())


def test_the_working_model_bounds_are_the_pilots() -> None:
    """A working model's plans read S-l3's own pilot bounds. The study left the adverse rule out,
    so a rule's bound reads the measured rule alone. The stricter of it and the plan means' bound ships."""
    here = msm.STUDY.artifacts
    follow = pd.read_csv(here / pilot.FOLLOW)
    without = {(family, design.name): True for family in designs.FAMILIES for design in law.DESIGNS}
    declared = pilot.follow_bounds(follow, without)
    expected = {}
    for (family, name, regimen), bound in declared.items():
        key = (family, law.DESIGNS_BY_NAME[name].package)
        if regimen == "policy":
            mean = status.MEASURED_SHIFT_BOUNDS[(*key, "policy_mean")]
            expected[(*key, regimen)] = min(bound, mean)
        else:
            mean = status.MEASURED_FOLLOW_SHARES[(*key, f"{regimen}_mean")]
            expected[(*key, regimen)] = max(bound, mean)
    assert dict(status.MEASURED_MODEL_PLANS) == expected
    assert msm.EXCLUDED == ("adverse",)


def test_the_package_tables_are_the_recorded_floors() -> None:
    """Every mean and contrast entry is its recorded floor, raised to its family's; a transfer red raises the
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
    expected = {
        key: max(floor, status.CLUSTER_INTERVAL_FLOORS[key[0]]) for key, floor in recorded.items()
    }
    raised = {
        (family, law.DESIGNS_BY_NAME[name].package, kind): pair
        for (family, name, kind), pair in RAISED_ENTRIES.items()
    }
    assert {key: expected[key] for key in raised} == {key: was for key, (was, _) in raised.items()}
    unmeasured = {key: 40 for key in UNMEASURED if not _is_model(key[2])}
    assert all(expected[key] < 40 for key in unmeasured)
    assert _entries(model=False) == (
        expected | {key: now for key, (_, now) in raised.items()} | unmeasured
    )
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
    for study in (designs.STUDY, msm.STUDY):
        path = study.artifact(record.FLOORS)
        assert red_cells.moment_floor_keys(path, raised=True) == []


def _names() -> list[tuple[str, str, str]]:
    table = pd.read_csv(designs.STUDY.artifact(record.FLOORS))
    return list(table[["family", "design", "kind"]].itertuples(index=False, name=None))


def test_the_moment_files_are_the_records() -> None:
    """The study module spells its files out, because the record module imports it."""
    assert designs.STUDY.moment_files == record.MOMENT_FILES
    assert msm.STUDY.moment_files == record.MOMENT_FILES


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


def test_the_working_model_primary_reads_the_property_fit() -> None:
    """S-l3's primary row is one coefficient of the property run's own fit configuration."""
    frame, truth = msm.draw_scenario(msm.SCENARIO, msm.PRIMARY_N, 0)
    (row,) = msm.cleverly_rows(frame, truth, msm.SCENARIO, 0)
    design = law.DESIGNS_BY_NAME[msm.PRIMARY_DESIGN]
    rows, lost = msm.fit_rows(msm.PRIMARY_FIT, design, "equal40", 10, 0, frame, requested=1)
    cell = designs.cell_name(
        msm.PRIMARY_FIT, design.name, msm.PRIMARY_ESTIMAND, "equal40", 10, "t_reference"
    )
    (own,) = [r for r in rows if r["cell"] == cell]
    assert not lost
    assert row["n"] == msm.PRIMARY_N
    for name in ("truth", "estimate", "std_error", "covered"):
        assert row[name] == pytest.approx(own[name], rel=1e-12), name


def test_the_page_names_the_floors_that_rest_on_refused_fits() -> None:
    """The page's counts of the keys whose floor comes from lost fits: on 90 of the 96 curve keys
    every red cell at the deciding count, and every red below it, was red for its lost fits. Before
    the last look that takes a lower bound of the lost share above the limit, not the allowance."""
    columns = ["cell", "j", "design", "family", "link", "gated_decision", "lost"]
    table = pd.read_csv(msm.STUDY.artifact(record.PROPERTIES))
    parts = table["cell"].str.extract(
        r"^(?P<family>ltmle_(?:in_sample|cross_fitted))_(?:known|estimated)_(?P<link>[a-z]+)-"
        r"(?P<design>[^-]+)-.*__j(?P<j>\d+)__[a-z_]+$"
    )
    draws = table[["decision_lost", "decision_look"]].drop_duplicates().itertuples(index=False)
    reads = {
        (lost, look): lost > seq.allowance(look)
        if look == seq.LOOKS[-1]
        else look >= seq.FIRST_FAIL_LOOK and seq.lost_bounds(lost, look)[0] > seq.LOST_SHARE
        for lost, look in draws
    }
    pairs = zip(table["decision_lost"], table["decision_look"], strict=True)
    table = table.assign(**parts, lost=[reads[pair] for pair in pairs])[columns]
    assert table.notna().all().all()
    red = table[table["gated_decision"] == "fail"].astype({"j": int})
    keys = ["family", "design", "link"]
    top = red["j"] == red.groupby(keys)["j"].transform("max")
    at_top = red[top].groupby(keys)["lost"].all()
    ever = red.groupby(keys)["lost"].all()
    on_curve = at_top.index.get_level_values("design").str.endswith(("_survival", "_competing"))
    assert (on_curve.sum(), at_top[on_curve].sum(), ever[on_curve].sum()) == (96, 90, 90)
    assert {(f, d, f"msm_{k}") for f, d, k in at_top.index[on_curve & ~at_top.to_numpy()]} == {
        ("ltmle_in_sample", "k2_l2_none_survival", "msm_identity"),
        ("ltmle_in_sample", "k2_l2_none_survival", "msm_log"),
        ("ltmle_cross_fitted", "k2_l2_none_survival", "msm_log"),
        ("ltmle_in_sample", "k2_l2_censored_competing", "msm_identity"),
        ("ltmle_cross_fitted", "k2_l2_censored_competing", "msm_identity"),
        ("ltmle_in_sample", "k2_l3_none_survival", "msm_identity"),
    }
    # No end-of-study floor rests on refusals alone. On the one whose reds all lost more than the
    # allowance, 8 of the 14 lost 32 draws of 3,000, where a red needs 50.
    assert not at_top[~on_curve].any()
    cells = table[
        (table["family"] == "ltmle_cross_fitted")
        & (table["design"] == "k2_l2_censored_end")
        & (table["link"] == "identity")
        & (table["gated_decision"] == "fail")
    ]
    cells = cells.assign(cell=cells["cell"].str.rsplit("__", n=1).str[0]).drop_duplicates("cell")
    assert (len(cells), int(cells["lost"].sum())) == (14, 6)


@pytest.mark.parametrize("study", [designs.STUDY, msm.STUDY], ids=["s-l2", "s-l3"])
def test_the_page_tables_are_the_package_tables(study: StudyRecord) -> None:
    """The two floor grids of each evidence page hold every ``LTMLE`` entry of its kinds."""
    page = (designs.ROOT / study.document).read_text(encoding="utf-8")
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
    assert printed == _entries(model=study is msm.STUDY)
    historical = {
        (family, law.DESIGNS_BY_NAME[name].package, kind): entry
        for (family, name, kind), entry in record.historical_floors().items()
        if _is_model(kind) == (study is msm.STUDY)
    }
    assert historical == printed


def test_unverified_longitudinal_entries() -> None:
    assert len(UNMEASURED) == 458
    assert sum(_is_model(key[2]) for key in UNMEASURED) == 98
    for family, design, kind in UNMEASURED:
        assert status.LONGITUDINAL_ESTIMAND_FLOORS[family, design, kind] == 40
        assert status.estimand_interval_floor(family, kind, longitudinal=True, design=design) == (
            40,
            status.UNMEASURED_ESTIMAND_STATUS,
            "floor not verified for this version",
        )


def test_final_floor_inheritance(monkeypatch: pytest.MonkeyPatch) -> None:
    """A complete rerun removes a provisional mark before inheritance."""
    family = "ltmle_in_sample"
    design = (1, 2, "censored", "end")
    key = (family, design, "rule_mean")

    def identity() -> int:
        return status._model_floor(family, design, "msm_identity", 6, ())

    monkeypatch.setattr(longitudinal_floors, "UNMEASURED_MODEL_ENTRIES", frozenset())
    restored = identity()
    assert restored < 40
    assert status._model_floor(family, design, "msm_identity", 6, {key}) == 40
    original = longitudinal_floors.ENTRY_RAISES
    for pair in ((39, 7), (7, 39)):
        monkeypatch.setattr(
            longitudinal_floors, "ENTRY_RAISES", original + tuple((*key, n) for n in pair)
        )
        assert status._direct_floors()[family, status.PanelDesign(*design), "rule_mean"] == 39
        assert identity() == 39
    special = (1, 2, "none", "end")
    assert status.PanelDesign(*special) == status.IN_SAMPLE_LTMLE_DESIGN
    static = "arm_mean_always_never"
    monkeypatch.setattr(
        longitudinal_floors,
        "ENTRY_RAISES",
        (*original, (family, design, static, 39), (family, special, static, 40)),
    )
    assert identity() == 39
    for link in longitudinal_floors.MODEL_KINDS:
        assert status._model_floor(family, special, link, 6, ()) == 40
    monkeypatch.setattr(longitudinal_floors, "ENTRY_RAISES", original)
    assert identity() == restored
