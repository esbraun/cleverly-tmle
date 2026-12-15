"""The design of ``inverse-weight-calibration-families`` (X132 plan C section 5.1), before any run.

Checks the fit groups, cells and gates; the bounds; that every cell reads a column its group
records; the seeds, streams and shards of the run, disjoint from P0-C's; the module list and the
accounting's clauses; the seam controls on one fit; and, from the pilot counts (:data:`PILOT`),
every gated cell's pass probability averaged over the pilot's uncertainty, their product at 0.95
or more with counts in multiples of 400, each gated group at 1,000 or more.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from cleverly.utils.quantiles import beta_quantile
from tests.studies import inverse_weight_calibration_families as study
from tests.studies import inverse_weight_calibration_families_pilot as pilot
from tests.studies import inverse_weight_calibration_families_properties as properties
from tests.studies.evidence.registry import ROOT
from tests.studies.evidence.seeds import replicate_seed

P0C = ROOT / "tests" / "studies" / "inverse_weight_calibration_families_p0c.json"

# ---- groups, cells and gates --------------------------------------------------------------------


def test_every_group_has_cells_and_every_cell_a_group() -> None:
    assert {cell.group for cell in study.CELLS.values()} == set(study.GROUPS)
    assert all(study.cells_of(name) for name in study.GROUPS)
    assert not set(study.CANDIDATES) & set(study.GROUPS)


#: Learned-fit false-alarm cells at the size ceiling, not the rule ceiling (declared-C 1.5): the
#: CL family's ~16 near-independent members put even exact members' Bonferroni any-rate at
#: 0.049, and F-CL is the family's only size cell.
SIZE_CEILING_FITS = frozenset({"F-CL__any"})


def test_the_gates_are_the_plans() -> None:
    for name, cell in study.CELLS.items():
        group = study.GROUPS[cell.group]
        if cell.rule == study.CEILING:
            expected = (
                study.SIZE_CEILING
                if group.oracle or group.kind == study.BALANCE or name in SIZE_CEILING_FITS
                else (study.RULE_CEILING)
            )
            assert cell.bound == expected, name
        elif cell.rule == study.FLOOR:
            assert cell.bound == study.DETECTION_FLOOR, name
        else:
            assert cell.bound is None, name
    # The exemption names learned-fit cells that exist, so it cannot go stale.
    assert all(study.CELLS[name].group.startswith("F-") for name in SIZE_CEILING_FITS)
    # Every oracle member group gates its family-wise rate and each member at 0.05.
    for name, members in study.MEMBERS.items():
        gated = [c for c in study.cells_of(name) if c.gated and c.column != "seam"]
        assert len(gated) == 1 + len(members), name


def test_each_cell_reads_a_column_its_group_records() -> None:
    members = {"family", "any", *study.PREFIXES, "seam"}
    balance = {"family", "any", "confounding"}
    for name, cell in study.CELLS.items():
        group = study.GROUPS[cell.group]
        assert cell.column in study.RECORD_COLUMNS, name
        if group.kind == study.BALANCE:
            assert cell.column in balance, name
        elif cell.column.startswith("p05__"):
            assert group.oracle and cell.member in study.MEMBERS[cell.group], name
            assert cell.column == f"p05__{study.slug(cell.member)}", name
        else:
            assert cell.column in members, name
        if cell.column == "seam":
            assert group.seams, name


def test_the_bounds_are_one_sided_99_percent_clopper_pearson() -> None:
    assert float(study.upper_bound(100, 2000)) == pytest.approx(beta_quantile(0.99, 101, 1900))
    assert float(study.lower_bound(900, 1000)) == pytest.approx(beta_quantile(0.01, 900, 101))
    assert float(study.lower_bound(0, 100)) == 0.0 and float(study.upper_bound(100, 100)) == 1.0


def test_an_unreadable_fit_counts_on_the_unfavourable_side() -> None:
    values = np.array([1.0, 0.0, np.nan, 0.0])
    assert study.counts(study.CELLS["S-S__any"], values) == (2, 4)
    assert study.counts(study.CELLS["D-CS"], values) == (1, 4)
    assert study.counts(study.CELLS["D-S-h__any"], values) == (1, 4)


def test_gate_verdicts_read_each_rule() -> None:
    count = 2_000
    rows = pd.DataFrame(
        {
            "group": "O-S",
            "replicate": np.arange(count),
            "any": (np.arange(count) < 90).astype(float),
            **{
                f"p05__{study.slug(m)}": (np.arange(count) < 200).astype(float)
                for m in study.MEMBERS["O-S"]
            },
        }
    )
    verdicts = study.gate_verdicts(rows).set_index("cell")
    assert verdicts.loc["S-S__any", "verdict"] == "pass"
    assert verdicts.loc["S-S__treatment_0", "verdict"] == "red"


def test_the_tie_mutation_and_the_swap_move_only_their_members() -> None:
    """M-CS-tie rebuilds an oracle fit's steps with the event rows back in the risk set and
    moves the cumulative members alone; M-S swaps one member's observed moment."""
    import warnings

    from cleverly.validation import _weight_survival as ws

    group = study.GROUPS["O-CS"]
    drawn = study.draw(group, 0, study.SMOKE_STREAM)
    shipped = study.laws.oracle_survival(drawn, 1)
    with study.tie_mutation():
        mutated = study.laws.oracle_survival(drawn, 1)
    base = {t.name: t for t in ws.cs_weight_reading(shipped, slopes=0, seed=1).tests}
    tie = {t.name: t for t in ws.cs_weight_reading(mutated, slopes=0, seed=1).tests}
    for name in base:
        if name.startswith("propensity"):
            assert tie[name].p_value == base[name].p_value, name
        else:
            assert tie[name].statistic != base[name].statistic, name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = study.fit(study.GROUPS["F-S"], study.draw(study.GROUPS["F-S"], 0, "x"), 1)
    from cleverly.validation import _weight_families as wf
    from cleverly.validation import inverse_weight_calibration

    shipped = inverse_weight_calibration(fitted, random_state=1)
    slopes = int(shipped.family_size) - len(shipped.tests)
    plain = {t.name: t for t in wf.mediation_weight_reading(fitted, slopes=slopes, seed=1).tests}
    with study.swapped(study.SWAP_TARGET):
        built = wf.mediation_weight_reading(fitted, slopes=slopes, seed=1)
    swap = {t.name: t for t in built.tests}
    assert {t.name: t.p_value for t in shipped.tests} == {n: t.p_value for n, t in plain.items()}
    for name in plain:
        moved = swap[name].statistic != plain[name].statistic
        assert moved == (name == study.SWAP_TARGET), name


def test_one_primary_key_fits_to_a_complete_primary_row() -> None:
    key = (study.PRIMARY_SCENARIO, 0, 2000)
    (row,) = study._primary_fit(key, study._primary_draw(key))
    for column in ("estimate", "std_error", "ci_lower", "ci_upper"):
        assert math.isfinite(row[column]), column
    assert abs(row["estimate"] - row["truth"]) < 0.1


# ---- seeds, streams, shards, modules ------------------------------------------------------------


def test_every_sample_seed_of_the_run_and_the_pilot_is_distinct() -> None:
    seeds = [study.sample_seed(stream, group, i) for group, i, _, stream in properties.payloads()]
    seeds += [
        pilot.sample_seed(pilot.PILOT_STREAM, name, i)
        for name, spec in pilot.GROUPS.items()
        for i in range(spec.keys)
    ]
    seeds += [study.sample_seed(study.SMOKE_STREAM, g, i) for g in study.GROUPS for i in range(20)]
    seeds += [study.sample_seed(study.PROBE_STREAM, g, i) for g in study.GROUPS for i in range(400)]
    seeds += [
        replicate_seed(study.STUDY, study.PRIMARY_SCENARIO, i)
        for i in range(study.PRIMARY_REPLICATES)
    ]
    assert len(set(seeds)) == len(seeds)


def test_the_streams_are_named_and_distinct() -> None:
    streams = [
        *study.STREAMS.values(),
        study.PROBE_STREAM,
        study.SMOKE_STREAM,
        pilot.PILOT_STREAM,
        pilot.SMOKE_STREAM,
    ]
    assert len(set(streams)) == len(streams)
    assert study.SEED != pilot.SEED


def test_every_key_writes_declared_cells_and_every_cell_is_written() -> None:
    keys = properties.payloads()
    written = {cell for key in keys for cell in properties._cells_of(key)}
    declared = {f"{f}/{c}" for f, cells in study.PROPERTY_CELLS.items() for c in cells}
    assert written == declared
    assert len(keys) == study.fits()


def test_the_shards_are_disjoint_and_cover_the_run() -> None:
    every = properties.payloads()
    shards = [properties.shard_payloads((i, 4)) for i in range(1, 5)]
    joined = [key for shard in shards for key in shard]
    assert sorted(joined) == sorted(every) and len(set(joined)) == len(joined)
    with pytest.raises(ValueError):
        properties.shard_payloads((5, 4))


def test_a_smoke_never_draws_a_declared_key() -> None:
    smoke = properties.payloads(3)
    assert {key[3] for key in smoke} == {study.SMOKE_STREAM}
    assert len(smoke) == 3 * len(study.GROUPS)
    assert {key[3] for key in properties.payloads()} == set(study.STREAMS.values())


def test_the_sharded_run_holds_every_checkpoint_once() -> None:
    from tests.canonical.inverse_weight_calibration_families.regenerate import RUN

    every = RUN.checkpoint_files(study.PRIMARY_REPLICATES, None)
    assert len(every) == len(set(every)) == study.fits() + study.PRIMARY_REPLICATES
    shards = [RUN.checkpoint_files(study.PRIMARY_REPLICATES, (i, 4)) for i in range(1, 5)]
    assert sorted(p for s in shards for p in s) == sorted(every)


def test_the_module_list_holds_every_study_specific_import() -> None:
    from tests.unit.test_study_provenance import _required_from

    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required <= set(study.STUDY.modules), sorted(required - set(study.STUDY.modules))
    assert len(set(study.STUDY.modules)) == len(study.STUDY.modules)


def test_each_gated_cell_has_exactly_its_clause() -> None:
    rules = {family: rule for rule in properties.PROPERTY_RULES for family in rule.families}
    assert set(rules) == set(study.PROPERTY_CELLS)
    for name, cell in study.CELLS.items():
        row = pd.Series({"cell": name})
        applying = [c.name for c in rules[cell.family].clauses if c.applies(None, row)]
        assert len(applying) == (1 if cell.gated else 0), (name, applying)


# ---- the sizing ---------------------------------------------------------------------------------


def test_every_gated_cell_has_a_pilot_count() -> None:
    gated = {name for name, cell in study.CELLS.items() if cell.gated}
    assert set(study.PILOT) == gated
    for name, (k, n, source) in study.PILOT.items():
        assert 0 <= k <= n and n >= 40 and source, name


def test_every_pilot_count_is_a_probe_on_the_declared_code() -> None:
    """The sizing reads only probes on the declared code (study review C finding 5): P0-C ran
    before the compatibility member and the fold fix. Its survival family-wise count stays
    within the probe's interval, a check that the two readings agree."""
    assert all(source.startswith("probe") for _, _, source in study.PILOT.values())
    gates = json.loads(P0C.read_text(encoding="utf-8"))["gates"]["cs-ties family-wise"]
    k, n, _ = study.PILOT["S-CS__any"]
    p0c = gates["rejections"] / gates["replicates"]
    assert study.lower_bound(k, n) <= p0c <= study.upper_bound(k, n)


def test_the_exact_cells_are_the_oracle_redraw_members_and_the_bands() -> None:
    exact = {name for name, cell in study.CELLS.items() if study.exact_cell(cell)}
    assert "B-CS" in exact
    members = exact - {"B-CS"}
    assert members and all(name.startswith("S-") for name in members)
    assert not any("cumulative" in name or name.endswith("__any") for name in members)


def test_the_family_wise_pass_probability_averaged_over_the_pilot_is_095() -> None:
    total = 1.0
    for name, cell in study.CELLS.items():
        if cell.gated:
            k, n, _ = study.PILOT[name]
            total *= study.sizing_pass_probability(cell, k, n)
    assert total >= study.FAMILY_PASS, total


def test_each_count_is_a_multiple_of_400_or_1000_and_gated_groups_hold_1000() -> None:
    for name, group in study.GROUPS.items():
        if any(cell.gated for cell in study.cells_of(name)):
            assert group.replicates >= study.GATED_MINIMUM, name
        assert group.replicates % study.SIZING_STEP == 0 or group.replicates == 1_000, name


# ---- the committed run --------------------------------------------------------------------------


def test_every_committed_property_truth_is_declared() -> None:
    """Every committed row's truth is the nominal level 0.05 and every declared cell has rows.
    ``test_method_evidence.py`` defers to this test, because a rate cell's truth is a level and
    no draw of a law integrates to it."""
    from tests.studies.evidence.manifest import read_row_columns

    rows = read_row_columns(
        study.STUDY.artifact("property-replicates.parquet"), ("property", "cell", "truth")
    )
    found = rows.groupby(["property", "cell"], observed=True)["truth"].agg(["min", "max"])
    expected = {(cell.family, name) for name, cell in study.CELLS.items()}
    assert {(str(p), str(c)) for p, c in found.index} == expected
    for (_, cell), (low, high) in found.iterrows():
        assert low == high == study.LEVEL, cell


def test_the_committed_gates_are_recomputed_from_the_rows() -> None:
    """``gates.csv`` is every cell's count and verdict, each gated cell passes, and each count
    is the committed rows' own."""
    from tests.studies.evidence.manifest import read_row_columns

    gates = pd.read_csv(study.STUDY.artifact(study.GATES_ARTIFACT)).set_index("cell")
    assert set(gates.index) == set(study.CELLS)
    rows = read_row_columns(
        study.STUDY.artifact("property-replicates.parquet"), ("cell", "rejected")
    )
    counts = rows.groupby("cell", observed=True)["rejected"].agg(["sum", "size"])
    for name, cell in study.CELLS.items():
        row = gates.loc[name]
        k, r = int(row["rejections"]), int(row["replicates"])
        assert r == cell.replicates == int(counts.loc[name, "size"]), name
        assert k == int(counts.loc[name, "sum"]), name
        if cell.gated:
            assert row["verdict"] == "pass" and study.passes(cell, k, r), name
        else:
            assert row["verdict"] == "reading", name
