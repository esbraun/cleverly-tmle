"""The design of ``inverse-weight-calibration-longitudinal`` (X132 plan B section 5.3), before any run.

Checks the fit groups, cells and gates; the bounds and the tail rule; that every cell reads a
column its group records; the seeds, streams and shards of the run, disjoint from P0-B's; the
module list and the accounting's clauses; the seam controls and the unit-weight variant on one fit;
the competing-cause law; the primary truth; and, from the pilot counts (:data:`PILOT`), every gated
cell's pass probability averaged over the pilot's uncertainty, their product (the family-wise pass
probability) at 0.95 or more with counts in multiples of 400, each gated group at 1,000 or more.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from cleverly.utils.quantiles import beta_quantile
from tests.studies import _inverse_weight_longitudinal_laws as laws
from tests.studies import inverse_weight_calibration_longitudinal as study
from tests.studies import inverse_weight_calibration_longitudinal_pilot as pilot
from tests.studies import inverse_weight_calibration_longitudinal_properties as properties
from tests.studies.evidence.registry import ROOT
from tests.studies.evidence.seeds import replicate_seed

P0B = ROOT / "tests" / "studies" / "inverse_weight_calibration_longitudinal_p0b.json"

# ---- groups, cells and gates --------------------------------------------------------------------


def test_every_group_has_cells_and_every_cell_a_group() -> None:
    assert {cell.group for cell in study.CELLS.values()} == set(study.GROUPS)
    assert all(study.cells_of(name) for name in study.GROUPS)


def test_the_groups_read_the_plans_laws() -> None:
    kinds = {name: (g.kind, g.law, g.learner, g.estimator, g.n) for name, g in study.GROUPS.items()}
    assert kinds["D-LB1-4000"][-1] == kinds["D-IPSI"][-1] == 4_000
    assert all(g.n == 2_000 for n, g in study.GROUPS.items() if n not in ("D-LB1-4000", "D-IPSI"))
    assert kinds["D-LB4"][2] == "projection" and kinds["D-LB5"][2] == "omit"
    assert {n for n, g in study.GROUPS.items() if g.estimator == "ipsi"} == {
        "O-IPSI",
        "F-IPSI",
        "D-IPSI",
    }
    assert study.GROUPS["F-LB0"].seams and study.GROUPS["D-LB4"].unit
    assert study.GROUPS["D-LB1"].slopes and study.GROUPS["D-LB4"].slopes
    assert study.DECLARED == {"LB1_interaction": -2.0, "LB4_lagged": -2.0}
    assert study.GROUPS["D-LB1"].value == -2.0 and study.GROUPS["D-LB4"].value == -2.0


def test_the_gates_are_the_plans() -> None:
    for name, cell in study.CELLS.items():
        if cell.rule == study.CEILING and name.startswith("T-"):
            assert cell.bound == pytest.approx(1.5 * 0.05 / 23), name
        elif cell.rule == study.CEILING:
            expected = study.SIZE_CEILING if name.startswith(("S-", "B-")) else study.RULE_CEILING
            assert cell.bound == expected, name
        elif cell.rule == study.FLOOR:
            assert cell.bound == study.DETECTION_FLOOR, name
        else:
            assert cell.bound is None, name
    # Every oracle size group gates its family-wise rate and each member at 0.05.
    for name, group in study.GROUPS.items():
        if group.kind == study.ORACLE and name != "O-LB3s":
            gated = [c for c in study.cells_of(name) if c.gated]
            assert len(gated) == 1 + len(study.members_of(group)), name


def test_each_cell_reads_a_column_its_group_records() -> None:
    oracle = {"family", "any", "nocross"} | {
        c for c in study.RECORD_COLUMNS if c.startswith("p05__")
    }
    tail = {f"tail__{label}" for label in laws.REGIMENS}
    fit = {"family", "any", "per_node", "cumulative", "censoring", "competing", "tilt"}
    controls = {"seam_swap", "seam_swap_base", "seam_post", "unit_cumulative", "slope_inside"}
    balance = {"family", "any", "confounding", "normal", "normal_any"}
    allowed = {
        study.ORACLE: oracle,
        study.TAIL: tail,
        study.FIT: fit | controls,
        study.BALANCE: balance,
    }
    for name, cell in study.CELLS.items():
        group = study.GROUPS[cell.group]
        assert cell.column in study.RECORD_COLUMNS, name
        competing = group.law == "LB5c" and cell.column.startswith("p05__competing")
        assert cell.column in allowed[group.kind] or competing, name
        if cell.column.startswith("seam"):
            assert group.seams, name
        if cell.column == "unit_cumulative":
            assert group.unit, name
        if cell.column == "slope_inside":
            assert group.slopes, name
        if cell.column == "nocross":
            assert group.law == "LBC", name
        if cell.member is not None:
            assert cell.member in study.members_of(group) and cell.column.endswith(
                study.slug(cell.member)
            ), name


def test_the_bounds_are_one_sided_99_percent_clopper_pearson() -> None:
    assert float(study.upper_bound(100, 2000)) == pytest.approx(beta_quantile(0.99, 101, 1900))
    assert float(study.lower_bound(900, 1000)) == pytest.approx(beta_quantile(0.01, 900, 101))
    assert float(study.lower_bound(0, 100)) == 0.0 and float(study.upper_bound(100, 100)) == 1.0


def test_the_tail_ceiling_passes_the_p0b_counts() -> None:
    cell = study.CELLS["T-LB0__always"]
    assert cell.rule == study.CEILING and cell.bound == pytest.approx(study.TAIL_CEILING)
    r = 57_500
    # P0-B's counts (expected 125 at alpha') pass; a rate of 2 alpha' fails.
    assert all(study.passes(cell, k, r) for k in (81, 98, 102, 103, 125))
    assert not study.passes(cell, 250, r)


def test_an_unreadable_fit_counts_on_the_unfavourable_side() -> None:
    values = np.array([1.0, 0.0, np.nan, 0.0])
    assert study.counts(study.CELLS["S-LB0__any"], values) == (2, 4)
    assert study.counts(study.CELLS["T-LB0__always"], values) == (2, 4)
    assert study.counts(study.CELLS["D-LB4__cumulative"], values) == (1, 4)
    assert study.counts(study.CELLS["C-LB1__slope"], values) == (1, 4)


def test_gate_verdicts_read_each_rule() -> None:
    count = 2_000
    rows = pd.DataFrame(
        {
            "group": "O-LB0",
            "replicate": np.arange(count),
            "any": (np.arange(count) < 90).astype(float),
            **{
                f"p05__{study.slug(m)}": (np.arange(count) < 220).astype(float)  # 0.11: red
                for m in study.members_of(study.GROUPS["O-LB0"])
            },
        }
    )
    verdicts = study.gate_verdicts(rows).set_index("cell")
    assert verdicts.loc["S-LB0__any", "verdict"] == "pass"
    assert verdicts.loc["S-LB0__cumulative_always", "verdict"] == "red"
    floor = pd.DataFrame(
        {"group": "D-LB4", "replicate": np.arange(1000), "cumulative": np.ones(1000)}
    )
    floor = floor.assign(per_node=0.0, unit_cumulative=1.0, slope_inside=1.0)
    verdicts = study.gate_verdicts(floor).set_index("cell")
    assert verdicts.loc["D-LB4__cumulative", "verdict"] == "pass"
    assert verdicts.loc["U-LB4", "verdict"] == "reading"


# ---- laws, controls and the primary -------------------------------------------------------------


def test_the_competing_law_is_a_main_terms_logistic_factor() -> None:
    frame, _, _ = laws.simulate_competing(20_000, 5)
    for t in (1, 2):
        at_risk = frame[f"C{t}"].to_numpy() == 1.0
        if t > 1:
            at_risk &= frame[f"A{t}"].notna().to_numpy()
        died = frame[f"D{t}"].to_numpy()[at_risk]
        l_now, a_now = frame[f"L{t}"].to_numpy()[at_risk], frame[f"A{t}"].to_numpy()[at_risk]
        expected = laws.competing_score(l_now, a_now)
        assert abs(died.mean() - expected.mean()) < 4 * math.sqrt(expected.mean() / died.size)
    # The two causes never both occur, and an event carries to the last node.
    assert not ((frame["R3"] == 1.0) & (frame["D3"] == 1.0)).any()
    assert ((frame["R1"] == 1.0) <= (frame["R3"] == 1.0)).all()
    assert laws.COMPETING_COLUMNS["eliminate"] == ["death"]


def test_the_primary_truth_is_lb0s_contrast() -> None:
    """``E[Y | always] - E[Y | never]`` by the law's recursion with treatment set and retention
    forced, at 400,000 draws."""
    rng = np.random.default_rng(3)
    n = 400_000
    means = {}
    for arm in (0.0, 1.0):
        l_now = rng.normal(size=n)
        w = rng.normal(size=n)
        for _ in range(laws.NODES):
            l_now = 0.5 * l_now + 0.7 * arm + rng.normal(size=n)
        means[arm] = float(np.mean(0.5 * l_now + arm + 0.3 * w + rng.normal(size=n)))
    assert study.primary_truth() == pytest.approx(1.6125)
    assert means[1.0] - means[0.0] == pytest.approx(study.primary_truth(), abs=0.02)


@pytest.fixture(scope="module")
def learned_fit() -> tuple[study.Group, object]:
    group = study.GROUPS["F-LB0"]
    drawn = study.draw(group, 0, study.SMOKE_STREAM)
    return group, study.fit(group, drawn, 7)


def test_the_seam_controls_move_only_their_members(learned_fit: tuple[study.Group, object]) -> None:
    from cleverly.validation import _weight_longitudinal as wl

    _, result = learned_fit

    def p_values() -> dict[str, float]:
        built = wl.longitudinal_members(result, slopes=12, seed=7)
        return {t.name: float(t.p_value) for t in built.tests}

    base = p_values()
    with study.swapped(study.SWAP_TARGET):
        swap = p_values()
    with study.post_label():
        post = p_values()
    moved = {name for name in base if not math.isclose(base[name], swap[name], abs_tol=1e-12)}
    assert moved == {study.SWAP_TARGET}
    moved = {name for name in base if not math.isclose(base[name], post[name], abs_tol=1e-12)}
    assert moved and all(name.startswith("cumulative") for name in moved)
    record = study.read_seams(result, 23, 7)
    assert record["seam_swap"] == 1.0 and record["seam_post"] == 1.0


def test_the_unit_weight_member_drops_the_earlier_weights(
    learned_fit: tuple[study.Group, object],
) -> None:
    from unittest import mock

    from cleverly.validation import _weight_longitudinal as wl

    _, result = learned_fit
    seen: list[np.ndarray] = []
    real = wl.ratio_member

    def spy(name: str, mechanism: str, *rest: object, **options: object) -> object:
        if mechanism == "cumulative":
            seen.append(np.asarray(rest[2].weights))  # type: ignore[attr-defined]
        return real(name, mechanism, *rest, **options)

    with mock.patch.object(wl, "ratio_member", spy):
        study.read_unit(result, 23)
        unit = list(seen)
        seen.clear()
        pilot.cumulative_at(result, 23)
    obs = np.asarray(result.data.weights, dtype=float)  # type: ignore[attr-defined]
    assert unit and all(np.allclose(w, obs[0]) for w in unit)
    assert any(not np.allclose(w, obs[0]) for w in seen)


def test_one_primary_key_fits_to_a_complete_primary_row() -> None:
    key = (study.PRIMARY_SCENARIO, 0, 400)
    (row,) = study._primary_fit(key, study._primary_draw(key))
    for column in ("estimate", "std_error", "ci_lower", "ci_upper", "initial_estimate"):
        assert math.isfinite(row[column]), column
    assert row["truth"] == study.primary_truth()


# ---- seeds, streams, shards, modules ------------------------------------------------------------


def test_every_sample_seed_of_the_run_and_the_pilot_is_distinct() -> None:
    seeds = [study.sample_seed(stream, group, i) for group, i, _, stream in properties.payloads()]
    # P0-B's ladder rungs share their data sets (common random numbers): one seed per label.
    labels = {(spec.seeds, i) for spec in pilot.GROUPS.values() for i in range(spec.keys)}
    seeds += [pilot.sample_seed(pilot.PILOT_STREAM, label, i) for label, i in labels]
    seeds += [study.sample_seed(study.SMOKE_STREAM, g, i) for g in study.GROUPS for i in range(20)]
    seeds += [
        replicate_seed(study.STUDY, study.PRIMARY_SCENARIO, i)
        for i in range(study.PRIMARY_REPLICATES)
    ]
    assert len(set(seeds)) == len(seeds)


def test_the_streams_are_named_and_distinct() -> None:
    streams = [
        *study.STREAMS.values(),
        *study.PROBE_STREAMS,
        study.SMOKE_STREAM,
        pilot.PILOT_STREAM,
        pilot.SMOKE_STREAM,
    ]
    assert len(set(streams)) == len(streams)
    assert not set(pilot.GROUPS) & set(study.GROUPS)
    assert study.SEED != pilot.SEED
    assert study.fit_seed("a", "g", 0) != study.balance_seed("a", "g", 0)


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
    from tests.canonical.inverse_weight_calibration_longitudinal.regenerate import RUN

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


def test_the_p0b_counts_are_p0bs() -> None:
    """The counts the sizing reads from P0-B equal its committed summary's."""
    summary = json.loads(P0B.read_text(encoding="utf-8"))
    oracle = summary["oracle"]
    assert study.PILOT["S-LB0__any"][:2] == (
        oracle["orc-LB0"]["family_wise"]["rejections"],
        oracle["orc-LB0"]["family_wise"]["replicates"],
    )
    assert study.PILOT["F-LB0__any"][:2] == (
        summary["glm"]["any_member"]["rejections"],
        summary["glm"]["any_member"]["replicates"],
    )
    lb4 = summary["lb4"]["-2-2000"]["cumulative_any"]
    assert study.PILOT["D-LB4__cumulative"][:2] == (lb4["rejections"], lb4["replicates"])
    lb1 = summary["lb1"]["-2-4000"]["cumulative_any"]
    assert study.PILOT["D-LB1-4000__cumulative"][:2] == (lb1["rejections"], lb1["replicates"])
    for member, entry in oracle["orc-LB0"]["members_at_alpha"].items():
        assert study.PILOT[f"S-LB0__{study.slug(member)}"][:2] == (
            entry["rejections"],
            entry["replicates"],
        ), member


def test_the_exact_cells_are_the_oracle_per_node_members_and_the_bands() -> None:
    exact = {name for name, cell in study.CELLS.items() if study.exact_cell(cell)}
    members = exact - {"B-LB0", "B-LB3"}
    assert {"B-LB0", "B-LB3"} <= exact and "B-LBC__normal" not in exact
    assert members and all(name.startswith("S-") for name in members)
    assert not any("cumulative" in name or name.endswith("__any") for name in members)
    # A clustered fit's members take the chi-square reference, which no theorem bounds.
    assert not any(name.startswith("S-LBC") for name in exact)


def test_the_family_wise_pass_probability_averaged_over_the_pilot_is_095() -> None:
    total = 1.0
    for name, cell in study.CELLS.items():
        if cell.gated:
            k, n, _ = study.PILOT[name]
            total *= study.sizing_pass_probability(cell, k, n)
    assert total >= study.FAMILY_PASS, total


def test_each_count_is_a_multiple_of_400_or_the_plans_and_gated_groups_hold_1000() -> None:
    for name, group in study.GROUPS.items():
        gated = any(cell.gated for cell in study.cells_of(name))
        if gated:
            assert group.replicates >= study.GATED_MINIMUM, name
        assert group.replicates % study.SIZING_STEP == 0 or group.replicates == 1_000, name


def test_the_clustered_oracle_is_the_marginal_factor() -> None:
    """LBC's declared treatment factor is P(A_t = 1 | H_t), the cluster intercept integrated
    against its posterior given the unit's own treatments: calibrated within each history of
    earlier treatments (cluster-robust z within 4 on 400,000 units)."""
    frame, g, _, cluster = laws.simulate_clustered(400_000, 20261205)
    for t in (1, 2, 3):
        a = frame[f"A{t}"].to_numpy()
        seen = ~np.isnan(a)
        past = (
            frame[[f"A{s}" for s in range(1, t)]].sum(axis=1).to_numpy()
            if t > 1
            else np.zeros(len(frame))
        )
        for k in np.unique(past[seen]):
            e = np.where(seen & (past == k), np.nan_to_num(a) - g[:, t - 1], 0.0)
            totals = np.bincount(cluster, weights=e)
            assert abs(e.sum() / np.sqrt(np.sum(totals**2))) < 4.0, (t, k)
    # The intercept is in the treatment law: within-cluster residuals are dependent.
    e = np.nan_to_num(frame["A1"].to_numpy()) - g[:, 0]
    cross = np.sum(np.bincount(cluster, weights=e) ** 2) - np.sum(e**2)
    assert cross / np.sum(e**2) > 0.5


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
    """``gates.csv`` is every cell's count and verdict, and each gated cell passes."""
    gates = pd.read_csv(study.STUDY.artifact(study.GATES_ARTIFACT)).set_index("cell")
    assert set(gates.index) == set(study.CELLS)
    for name, cell in study.CELLS.items():
        row = gates.loc[name]
        k, r = int(row["rejections"]), int(row["replicates"])
        if cell.gated:
            assert row["verdict"] == "pass" and study.passes(cell, k, r), name
        else:
            assert row["verdict"] == "reading", name
