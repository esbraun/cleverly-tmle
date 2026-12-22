"""The pilot reading of X54 (l) S-l2 and S-l3: each reading against constructed pilot cells,
with a witness that moves it."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_longitudinal_designs as designs
from tests.studies import few_cluster_longitudinal_msm as msm
from tests.studies import few_cluster_longitudinal_pilot as pilot
from tests.studies import few_cluster_sequential as seq

DRAWS = 400
NAMES = ("k2_l2_censored_end", "k1_lc_none_end")


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    """The declared S-l2 cells of the primary's design and a continuous one."""
    every = pilot.declared(designs.S_L2)
    return every.loc[every["design"].isin(NAMES)].reset_index(drop=True)


@pytest.fixture
def cells(table: pd.DataFrame) -> pd.DataFrame:
    """Healthy cells: nominal coverage, no bias, honest SEs, nothing lost or withheld."""
    return table.assign(
        hits=380, lost=0, withheld=0, standardized_bias=0.0, se_ratio=1.0, paired_ratio=0.5,
        draws=DRAWS, se_kurtosis=3.0, se_spread=1.5,
    )  # fmt: skip


@pytest.fixture
def follow(table: pd.DataFrame) -> pd.DataFrame:
    keys = table[["design", "sizes", "clusters"]].drop_duplicates()
    frames = []
    for name, group in keys.groupby("design"):
        rules = (
            ("shift",)
            if law.DESIGNS_BY_NAME[name].continuous
            else ("rule", "adverse", "stochastic")
        )
        share = dict(
            zip(("rule", "adverse", "stochastic", "shift"), (0.4, 0.2, 0.3, 0.5), strict=True)
        )
        frames += [group.assign(regimen=r, draws=DRAWS, q05=share[r], q95=share[r]) for r in rules]
    return pd.concat(frames, ignore_index=True)


def _at(frame: pd.DataFrame, **want: object) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for column, value in want.items():
        mask &= frame[column] == value
    assert mask.any(), want
    return mask


def _timing(table: pd.DataFrame, seconds: float = 100.0) -> pd.DataFrame:
    keys = table[["fit", "design", "sizes", "clusters"]].drop_duplicates()
    return keys.assign(replicates=DRAWS, cpu_seconds=seconds, share=0.5)


def _sizing(cells: pd.DataFrame, follow: pd.DataFrame) -> pd.DataFrame:
    return pilot.sizing(
        {
            pilot.CELLS: cells,
            pilot.LICENSING: pilot.licensing_table(cells),
            pilot.GATES: pilot.gates_table(cells),
            pilot.FOLLOW: follow,
            pilot.TIMING: _timing(cells),
        },
        designs.S_L2,
    )


def test_every_declared_cell_has_one_row_and_a_kind() -> None:
    for spec in (designs.S_L2, msm.S_L3):
        table = pilot.declared(spec)
        assert not table["estimate_cell"].duplicated().any()
        assert table["kind"].notna().all()
        assert set(table["family"]) == set(designs.LADDERS)
    assert set(table["kind"]) == {"msm_identity", "msm_log", "msm_logit"}


def test_licensing_takes_the_worst_count_and_mechanism(cells: pd.DataFrame) -> None:
    licensing = pilot.licensing_table(cells)
    assert licensing["licensed"].all()
    assert set(pilot.size_types_missing(licensing).values()) == {()}

    name = cells.loc[_at(cells, design=NAMES[0], kind="rule_contrast"), "estimand"].iloc[0]
    one = _at(
        cells, fit="ltmle_in_sample_estimated", design=NAMES[0], sizes="unequal40",
        clusters=10, estimand=name,
    )  # fmt: skip
    cells.loc[one, "paired_ratio"] = floor.ADEQUATE_RATIO + 0.01
    changed = pilot.licensing_table(cells)
    lost = changed.loc[~changed["licensed"]]
    # Both mechanisms of the family lose it, on that size law alone; the other family keeps it.
    assert set(lost["fit"]) == {"ltmle_in_sample_known", "ltmle_in_sample_estimated"}
    assert set(lost["sizes"]) == {"unequal40"}
    assert set(lost["estimand"]) == {name}

    cells["paired_ratio"] = math.nan
    assert not pilot.licensing_table(cells)["licensed"].any()


def test_a_size_type_is_missing_only_when_no_estimate_licenses_it(cells: pd.DataFrame) -> None:
    kind = "policy_mean"
    cells.loc[_at(cells, design=NAMES[1], kind=kind, sizes="equal40"), "paired_ratio"] = 0.9
    missing = pilot.size_types_missing(pilot.licensing_table(cells))
    assert {k for k, v in missing.items() if v} == {(f, NAMES[1], kind) for f in designs.LADDERS}
    assert missing[(next(iter(designs.LADDERS)), NAMES[1], kind)] == ("equal40",)


def test_the_adverse_rule_leaves_on_evidence_not_on_the_point(cells: pd.DataFrame) -> None:
    adverse = _at(cells, regimen="adverse", clusters=39, design=NAMES[0])
    assert not pilot.adverse_table(cells)["removed"].any()
    # 5 of 400 is above the 0.01 bound as a point, but not at posterior probability 0.9.
    cells.loc[adverse, "withheld"] = 5
    near = pilot.adverse_table(cells)
    assert not near["removed"].any() and (near["probability"] > 0.5).all()
    # Lost and withheld draws add up.
    cells.loc[adverse, "lost"] = 5
    assert pilot.adverse_table(cells)["removed"].all()
    # Another count or regimen does not decide.
    cells.loc[adverse, ["withheld", "lost"]] = 0
    cells.loc[_at(cells, regimen="adverse", clusters=10), "withheld"] = 400
    cells.loc[_at(cells, regimen="rule", clusters=39), "withheld"] = 400
    assert not pilot.adverse_table(cells)["removed"].any()


def test_follow_bounds_read_the_worst_regimen_at_the_best_count(follow: pd.DataFrame) -> None:
    family = "ltmle_in_sample"
    bounds = pilot.follow_bounds(follow, {})
    assert bounds[(family, NAMES[0], "rule")] == 0.2
    assert bounds[(family, NAMES[0], "stochastic")] == 0.3
    assert bounds[(family, NAMES[1], "policy")] == 0.5
    # Without the adverse rule the bound is the favourable rule's, in that family alone.
    other = pilot.follow_bounds(follow, {(family, NAMES[0]): True})
    assert other[(family, NAMES[0], "rule")] == 0.4
    assert other[("ltmle_cross_fitted", NAMES[0], "rule")] == 0.2
    # A higher share at one count raises a rule's bound only when both size laws have it.
    top = _at(follow, design=NAMES[0], regimen="adverse", clusters=39)
    follow.loc[top & (follow["sizes"] == "equal40"), "q05"] = 0.35
    assert pilot.follow_bounds(follow, {})[(family, NAMES[0], "rule")] == 0.2
    follow.loc[top, "q05"] = 0.35
    assert pilot.follow_bounds(follow, {})[(family, NAMES[0], "rule")] == 0.35
    # Counts off the family's ladder do not count: 4 clusters is the cross-fitted ladder's.
    follow.loc[_at(follow, design=NAMES[1], clusters=4), "q95"] = 0.1
    after = pilot.follow_bounds(follow, {})
    assert after[(family, NAMES[1], "policy")] == 0.5
    assert after[("ltmle_cross_fitted", NAMES[1], "policy")] == 0.1


def test_predicted_floor_reads_coverage_and_lost_fits(cells: pd.DataFrame) -> None:
    family, design = "ltmle_in_sample", NAMES[0]
    kind = "arm_mean_always_never"
    group = cells.loc[_at(cells, family=family, design=design, kind=kind)].copy()
    base = pilot.predicted_floor(group, family)
    assert base == min(designs.LADDERS[family])
    low = group.copy()
    low.loc[_at(low, clusters=10, sizes="unequal40", fit=f"{family}_estimated"), "hits"] = 300
    raised = pilot.predicted_floor(low, family)
    assert raised == min(c for c in designs.LADDERS[family] if c > 10)
    # The known mechanism's cells alone do not see it.
    assert pilot.predicted_floor(low.loc[low["fit"] == f"{family}_known"], family) == base
    # Losses above the bound are red at any coverage; a few are not.
    lost = group.copy()
    lost.loc[lost["clusters"] == 39, "lost"] = 20
    assert pilot.predicted_floor(lost, family) == 40
    lost.loc[lost["clusters"] == 39, "lost"] = 2
    assert pilot.predicted_floor(lost, family) == base


def test_the_boundary_pass_bound_is_near_one_and_needs_every_component() -> None:
    gated, unlicensed = pilot.boundary_pass(), pilot.boundary_pass(licensed=False)
    assert 0.999 < gated <= unlicensed < 1.0
    # At the threshold itself a component passes with the registered error only.
    assert seq.cell_pass_bound([0.0]) == pytest.approx(seq.PASS_ERROR, abs=0.001)
    assert seq.cell_pass_bound([0.0, 50.0]) <= seq.cell_pass_bound([50.0])


def test_the_expected_share_prices_easy_and_undecidable_cells(cells: pd.DataFrame) -> None:
    gates = pilot.gates_table(cells)
    one = cells.loc[_at(cells, fit="ltmle_in_sample_known", design=NAMES[0], clusters=20)]
    first = seq.LOOKS[0] / seq.LOOKS[-1]

    def share(heavy: bool = False, **change: float) -> float:
        frame = one.loc[one["sizes"] == "equal40"].assign(**change)
        (value,) = pilot.expected_share(frame, gates.assign(heavy=heavy))["share"]
        return float(value)

    assert share(hits=392) == pytest.approx(first, abs=0.05)
    assert share(hits=360) > 0.9  # at the coverage threshold nothing decides early
    third = seq.LOOKS[2] / seq.LOOKS[-1]
    assert share(hits=200) == pytest.approx(third, abs=0.01)  # a clear red ends at 3,000
    assert share(hits=392, lost=60) == pytest.approx(third, abs=0.01)
    assert share(se_ratio=math.nan) == pytest.approx(1.0)  # an unreadable ratio decides nothing
    assert share(hits=392, heavy=True) == pytest.approx(1.0)
    assert share(hits=200, heavy=True) == pytest.approx(third, abs=0.01)


def test_withheld_shares_separate_the_mechanisms(cells: pd.DataFrame) -> None:
    cells.loc[_at(cells, fit="ltmle_cross_fitted_estimated", regimen="adverse"), "withheld"] = 100
    table = pilot.withheld_table(cells)
    shares = table.loc[table["regimen"] == "adverse"].groupby(["family", "mechanism"])
    top = shares["withheld_share_max"].max()
    assert top.loc[("ltmle_cross_fitted", "estimated")] == 0.25
    assert top.drop(index=("ltmle_cross_fitted", "estimated")).eq(0.0).all()


def test_sizing_has_every_key_and_drops_a_removed_adverse_rule(
    cells: pd.DataFrame, follow: pd.DataFrame
) -> None:
    before = _sizing(cells, follow)
    keys = before.loc[before["row"] == "key"].set_index(["family", "design", "kind"])
    assert set(keys.index) == set(cells.groupby(["family", "design", "kind"]).groups)
    assert not keys["adverse_removed"].astype(bool).any()
    value = before.dropna(subset=["value"]).set_index("row")["value"]
    assert value["primary"] == 10 and value["keys below target"] == 0
    assert value["chance of any false red"] < pilot.STUDY_ERROR
    assert 0 < value["expected cpu hours"] <= value["cpu hours at the cap"]
    pairs = len(_timing(cells))
    assert value["cpu hours at the cap"] == pytest.approx(pairs * 100 / DRAWS * 8_000 / 3_600)

    bad = _at(cells, regimen="adverse", design=NAMES[0], family="ltmle_in_sample")
    cells.loc[bad, ["withheld", "hits"]] = [200, 190]
    after = _sizing(cells, follow)
    keys_after = after.loc[after["row"] == "key"].set_index(["family", "design", "kind"])
    removed = keys_after["adverse_removed"].astype(bool)
    assert removed.any()
    for family, design, kind in removed.index[removed]:
        assert (family, design) == ("ltmle_in_sample", NAMES[0]) and kind.startswith("rule")
        assert keys_after.loc[(family, design, kind), "bound"] == 0.4
        # Its cells left, so the withheld cells no longer set the floor.
        assert (
            keys_after.loc[(family, design, kind), "predicted_floor"]
            == keys.loc[(family, design, kind), "predicted_floor"]
        )


def test_lost_records_group_by_cause() -> None:
    lost = pd.DataFrame(
        {
            "fit": "f", "design": "d", "sizes": "s", "clusters": 4, "replicate": [0, 1, 2],
            "error": [
                "CapabilityError: every follower of regimen(s) 'rule' at node 2",
                "CapabilityError: every follower of regimen(s) 'never' at node 1",
                "NotReported: the fit did not report ate[x]",
            ],
            "estimand": ["", "", "ate[x]"],
        }
    )  # fmt: skip
    table = pilot.lost_table(lost)
    assert len(table) == 2
    assert table["whole_fits"].sum() == 2 and table["estimates"].sum() == 1
    assert pilot.lost_table(lost.iloc[:0]).empty


def test_the_gates_remove_the_rule_and_carry_the_heavy_tails_down(cells: pd.DataFrame) -> None:
    clean = pilot.gates_table(cells)
    assert clean["gated"].all() and clean["licensed"].all() and not clean["heavy"].any()
    family = "ltmle_in_sample"
    bad = _at(cells, regimen="adverse", design=NAMES[0], family=family, clusters=39)
    cells.loc[bad, "withheld"] = 40
    fit, sizes = f"{family}_estimated", "unequal40"
    name = cells.loc[_at(cells, design=NAMES[0], regimen="rule"), "estimand"].iloc[0]
    own = {"fit": fit, "design": NAMES[0], "sizes": sizes, "estimand": name}
    cells.loc[_at(cells, **own, clusters=10), "se_kurtosis"] = 21.0
    gates = pilot.gates_table(cells)
    gone = cells.merge(gates.loc[~gates["gated"]])
    assert set(gone["regimen"]) == {"adverse"}
    assert set(gone["family"]) == {family} and set(gone["design"]) == {NAMES[0]}
    # Its two mechanisms' and every count's cells leave together.
    whole = _at(cells, regimen="adverse", design=NAMES[0], family=family)
    assert len(gone) == int(whole.sum())
    heavy = gates.loc[gates["heavy"]]
    # Two ladder steps up and every count below, on both size laws and both mechanisms.
    assert set(heavy["clusters"]) == {6, 7, 8, 9, 10, 11, 12}
    assert set(heavy["fit"]) == {f"{family}_known", f"{family}_estimated"}
    assert set(heavy["sizes"]) == {"equal40", "unequal40"}
    assert set(heavy["estimand"]) == {name} and set(heavy["design"]) == {NAMES[0]}
    assert len(heavy) == 7 * 4
    # A largest SE many means above the rest flags a cell too.
    cells["se_kurtosis"] = 3.0
    cells.loc[_at(cells, **own, clusters=39), "se_spread"] = 11.0
    assert pilot.gates_table(cells)["heavy"].sum() == 4 * len(designs.LADDERS[family])


def test_the_pilots_gates_are_the_ones_the_driver_reads(cells: pd.DataFrame) -> None:
    from tests.studies import few_cluster_longitudinal_looks as looks

    every = pilot.declared(designs.S_L2)
    healthy = cells.drop(columns=list(set(every) & set(cells))).iloc[0].to_dict()
    gates = looks.gates_of(pilot.gates_table(every.assign(**healthy)), designs.S_L2)
    assert all(gates(cell) == looks.Gate() for cell in every["estimate_cell"])


def test_the_primary_keeps_to_its_share_of_the_study_error(cells: pd.DataFrame) -> None:
    """At 372 of 400 the pass probability at 8,000 is 0.93: over the old 0.90 bar, under 0.95."""
    first = _at(
        cells, fit=designs.PRIMARY_FIT, design=designs.PRIMARY_DESIGN,
        sizes=designs.PRIMARY_SIZES, estimand=designs.PRIMARY_ESTIMAND, clusters=10,
    )  # fmt: skip
    cells.loc[first, "hits"] = 372
    assert 0.90 < floor.predictive_g1(372, DRAWS, designs.PRIMARY_REPLICATES) < 0.95
    clusters, chance = pilot.primary_pick(cells, designs.S_L2)
    assert clusters == 20 and chance > 1.0 - pilot.PRIMARY_ERROR
