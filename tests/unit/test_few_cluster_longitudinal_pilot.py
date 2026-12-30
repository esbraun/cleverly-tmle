"""The pilot reading of X54 (l) S-l2 and S-l3: each reading against constructed pilot cells,
with a witness that moves it."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_longitudinal_designs as designs
from tests.studies import few_cluster_longitudinal_looks as looks
from tests.studies import few_cluster_longitudinal_msm as msm
from tests.studies import few_cluster_longitudinal_pilot as pilot
from tests.studies import few_cluster_sequential as seq

DRAWS = 400
NAMES = ("k2_l2_censored_end", "k1_lc_none_end")


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    """The declared S-l2 cells of the primary's design and a continuous one."""
    every = looks.declared(designs.S_L2)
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
        table = looks.declared(spec)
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
    every = looks.declared(designs.S_L2)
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


# ------------------------------------------------------------------- deferred and step cells


def test_a_clear_red_reads_coverage_and_losses_at_095(cells: pd.DataFrame) -> None:
    from scipy import stats

    one = cells.iloc[:1]

    def red(**change: float) -> bool:
        return bool(pilot.clear_reds(one.assign(**change)).iloc[0])

    # The largest hit count whose posterior below 0.90 reaches 0.95, and one more.
    top = max(h for h in range(DRAWS) if stats.beta.cdf(0.90, h + 0.5, DRAWS - h + 0.5) >= 0.95)
    assert 340 < top < 360 and red(hits=top) and not red(hits=top + 1)
    least = min(k for k in range(50) if stats.beta.sf(0.01, k + 0.5, DRAWS - k + 0.5) >= 0.95)
    assert least > 4 and red(lost=least) and not red(lost=least - 1)
    assert not red()


def _deferred(cells: pd.DataFrame) -> pd.DataFrame:
    """The merged rows of the deferred cells, and that no other cell is marked."""
    gates = pilot.gates_table(cells)
    out = cells.merge(gates, on=list(looks.CELL_NAMES))
    assert not (out["deferred"] & ~out["gated"]).any()
    return out.loc[out["deferred"]]


def test_a_key_is_deferred_up_to_its_highest_clear_red(cells: pd.DataFrame) -> None:
    assert _deferred(cells).empty
    family, design = "ltmle_in_sample", NAMES[0]
    key = {"family": family, "design": design, "kind": "rule_mean"}
    name = cells.loc[_at(cells, **key, regimen="rule"), "estimand"].iloc[0]
    own = {**key, "sizes": "unequal40", "fit": f"{family}_known", "estimand": name}
    cells.loc[_at(cells, **own, clusters=12), "hits"] = 300
    cells.loc[_at(cells, **own, clusters=8), "hits"] = 300
    gone = _deferred(cells)
    # Both size laws, both mechanisms and every estimate of the key, at every count up to 12; the
    # clear red at 8 too, and at 12 all but the clear red itself.
    whole = cells.loc[_at(cells, **key) & (cells["clusters"] <= 12)]
    left = set(whole["estimate_cell"]) - set(gone["estimate_cell"])
    assert left == set(cells.loc[_at(cells, **own, clusters=12), "estimate_cell"])
    assert set(gone["estimate_cell"]) < set(whole["estimate_cell"])
    # A low reading that is not a clear red defers nothing.
    cells["hits"] = 380
    cells.loc[_at(cells, **own, clusters=12), "hits"] = 355
    assert _deferred(cells).empty


def test_a_removed_rules_red_defers_nothing(cells: pd.DataFrame) -> None:
    family, design = "ltmle_in_sample", NAMES[0]
    bad = _at(cells, family=family, design=design, regimen="adverse")
    cells.loc[bad, ["hits", "withheld"]] = [300, 80]
    gates = pilot.gates_table(cells)
    assert not gates["gated"].all() and not gates["deferred"].any()


def test_deferral_lowers_the_price_and_an_idle_configuration_costs_nothing(
    cells: pd.DataFrame, follow: pd.DataFrame
) -> None:
    fit = "ltmle_in_sample_known"
    red = _at(cells, family="ltmle_in_sample", clusters=39, fit="ltmle_in_sample_estimated")
    cells.loc[red & (cells["design"] == NAMES[0]), "hits"] = 300
    gates = pilot.gates_table(cells)
    share = pilot.expected_share(cells, gates).set_index(["fit", "design", "sizes", "clusters"])
    without = pilot.expected_share(cells, gates.assign(deferred=False))
    assert (fit, NAMES[0], "equal40", 10) not in share.index
    assert (fit, NAMES[0], "equal40", 39) not in share.index  # no cell of its own is a clear red
    assert ("ltmle_in_sample_estimated", NAMES[0], "equal40", 39) in share.index
    assert ("ltmle_cross_fitted_known", NAMES[0], "equal40", 10) in share.index
    assert share["share"].sum() < without["share"].sum()
    keys = _sizing(cells, follow)
    keys = keys.loc[keys["row"] == "key"].set_index(["family", "design"])
    assert (keys.loc[("ltmle_in_sample", NAMES[0]), "deferred_cells"] > 0).all()
    assert (keys.loc[("ltmle_cross_fitted", NAMES[0]), "deferred_cells"] == 0).all()


STEP = "unequal40_step"


@pytest.fixture
def stepped(cells: pd.DataFrame) -> pd.DataFrame:
    """The cells with a step reading of ``unequal40`` on the primary's design, on which the scaled
    pilot licenses no rule contrast of the in-sample family. The step ratios license them all."""
    own = _at(cells, design=NAMES[0], sizes="unequal40")
    miss = own & _at(cells, family="ltmle_in_sample", kind="rule_contrast")
    step = cells.loc[own].assign(sizes=STEP, paired_ratio=0.6)
    step["estimate_cell"] = step["estimate_cell"].str.replace("__unequal40__", f"__{STEP}__")
    cells.loc[miss, "paired_ratio"] = 0.8
    return pd.concat([cells, step], ignore_index=True)


def test_a_step_reading_licenses_only_what_the_scaled_pilot_missed(stepped: pd.DataFrame) -> None:
    scaled = stepped.loc[stepped["sizes"] != STEP]
    assert pilot.step_pairs_needed(scaled) == [(NAMES[0], "unequal40")]
    key = {"family": "ltmle_in_sample", "kind": "rule_contrast"}
    gates = pilot.gates_table(stepped)
    looks.gates_of(  # the driver reads the table as it is
        pd.concat([gates, _others(gates)], ignore_index=True), designs.S_L2
    )
    step = stepped.merge(gates, on=list(looks.CELL_NAMES))
    step = step.loc[step["sizes"] == STEP]
    joined = step.loc[step["gated"]]
    want = stepped.loc[_at(stepped, sizes=STEP, **key), "estimate_cell"]
    # Both mechanisms at every count, and no other kind or family though the step licenses them.
    assert set(joined["estimate_cell"]) == set(want) and joined["licensed"].all()
    assert not step.loc[~step["gated"], "licensed"].any()
    # One count above the bound under one mechanism unlicenses the estimate everywhere.
    name = joined["estimand"].iloc[0]
    one = _at(stepped, sizes=STEP, estimand=name, clusters=8, fit="ltmle_in_sample_estimated")
    changed = stepped.copy()
    changed.loc[one, "paired_ratio"] = 0.71
    after = pilot.gates_table(changed)
    left = after.loc[(after["sizes"] == STEP) & after["gated"], "estimand"]
    assert set(left) == set(joined["estimand"]) - {name}
    # With one scaled licence of the key on that size law, the step reading is ignored.
    changed = stepped.copy()
    changed.loc[_at(changed, sizes="unequal40", estimand=name, **key), "paired_ratio"] = 0.7
    after = pilot.gates_table(changed)
    assert not (after["sizes"] == STEP).any()
    # A removed adverse rule joins nowhere.
    changed = stepped.copy()
    bad = _at(changed, regimen="adverse", clusters=39, sizes="equal40", family=key["family"])
    changed.loc[bad, "withheld"] = 40
    after = pilot.gates_table(changed)
    left = after.loc[(after["sizes"] == STEP) & after["gated"], "estimand"]
    assert len(left) and not left.str.contains("adverse").any()


def test_a_key_clearly_red_at_its_top_count_takes_no_step(
    stepped: pd.DataFrame, follow: pd.DataFrame
) -> None:
    key = {"family": "ltmle_in_sample", "design": NAMES[0], "kind": "rule_contrast"}
    name = stepped.loc[_at(stepped, **key), "estimand"].iloc[0]
    own = {**key, "estimand": name, "sizes": "equal40", "fit": "ltmle_in_sample_known"}
    # A clear red below the top count, or one on the step latent only, changes nothing.
    for change in ({"clusters": 30}, {"clusters": 39, "sizes": STEP}):
        cells = stepped.copy()
        cells.loc[_at(cells, **{**own, **change}), "hits"] = 300
        assert pilot.step_pairs_needed(cells) == [(NAMES[0], "unequal40")]
        assert pilot.step_joins(cells).any()
    cells = stepped.copy()
    cells.loc[_at(cells, **own, clusters=39), "hits"] = 300
    assert pilot.step_pairs_needed(cells) == [] and not pilot.step_joins(cells).any()
    # The key keeps its missing size law, so it is listed under the terminal rule.
    assert pilot.scaled_missing(cells)[tuple(key.values())] == ("unequal40",)
    sized = _sizing(cells, follow).set_index(["family", "design", "kind"])
    assert sized.loc[tuple(key.values()), "terminal_size_types"] == "unequal40"


def test_the_scaled_pilot_alone_removes_a_rule_and_a_removed_one_licenses_nothing(
    stepped: pd.DataFrame,
) -> None:
    adverse = {"regimen": "adverse", "family": "ltmle_in_sample", "clusters": 39}
    bad = stepped.copy()
    bad.loc[_at(bad, sizes=STEP, **adverse), "withheld"] = 200
    assert not pilot.adverse_table(bad)["removed"].any() and pilot.in_study(bad).all()
    # Only the adverse contrasts license the kind on equal40; once removed, the size law is missing.
    kind = {"family": "ltmle_in_sample", "design": NAMES[0], "kind": "rule_contrast"}
    cells = stepped.loc[stepped["sizes"] != STEP].reset_index(drop=True)
    favourable = _at(cells, **kind, sizes="equal40") & (cells["regimen"] != "adverse")
    cells.loc[favourable, "paired_ratio"] = 0.8
    assert pilot.scaled_missing(cells)[tuple(kind.values())] == ("unequal40",)
    cells.loc[_at(cells, **adverse), "withheld"] = 200
    assert pilot.scaled_missing(cells)[tuple(kind.values())] == ("equal40", "unequal40")


def _others(gates: pd.DataFrame) -> pd.DataFrame:
    """Healthy gates of the study's designs that the constructed cells leave out."""
    every = looks.declared(designs.S_L2)
    every = every.loc[~every["design"].isin(gates["design"])]
    return every[list(looks.CELL_NAMES)].assign(
        gated=True, licensed=True, heavy=False, deferred=False
    )


def test_the_step_cells_have_their_own_tails_and_share_the_keys_deferral(
    stepped: pd.DataFrame, follow: pd.DataFrame
) -> None:
    key = {"family": "ltmle_in_sample", "kind": "rule_contrast", "design": NAMES[0]}
    name = stepped.loc[_at(stepped, **key), "estimand"].iloc[0]
    fit = "ltmle_in_sample_known"
    tail = _at(stepped, sizes=STEP, estimand=name, fit=fit, clusters=10)
    stepped.loc[tail, "se_kurtosis"] = 21.0
    gates = pilot.gates_table(stepped)
    assert set(gates.loc[gates["heavy"], "sizes"]) == {STEP}
    stepped["se_kurtosis"] = 3.0
    stepped.loc[
        _at(stepped, sizes="equal40", estimand=name, fit=fit, clusters=10), "se_kurtosis"
    ] = 21.0
    gates = pilot.gates_table(stepped)
    assert set(gates.loc[gates["heavy"], "sizes"]) == {"equal40", "unequal40"}
    # A scaled red at 30 clusters defers the step cells up to it; a step red defers scaled cells.
    red = stepped.copy()
    red.loc[_at(red, sizes="equal40", estimand=name, fit=fit, clusters=30), "hits"] = 300
    gates = pilot.gates_table(red)
    step = gates.loc[(gates["sizes"] == STEP) & gates["gated"]]
    assert set(step["clusters"]) > {30, 39}
    assert (step["deferred"] == (step["clusters"] <= 30)).all()
    red = stepped.copy()
    red.loc[_at(red, sizes=STEP, estimand=name, fit=fit, clusters=12), "hits"] = 300
    gates = pilot.gates_table(red)
    gone = gates.loc[gates["deferred"]]
    assert set(gone["sizes"]) == {"equal40", "unequal40", STEP} and gone["clusters"].max() == 12
    # A red of a step reading that did not join defers nothing.
    red = stepped.copy()
    red.loc[_at(red, sizes=STEP, kind="rule_mean", clusters=39), "hits"] = 300
    assert not pilot.gates_table(red)["deferred"].any()
    # The step cells enter their key's floor and error; a size law with none is terminal.
    table = _sizing(stepped, follow)
    rows = table.loc[table["row"] == "key"].set_index(["family", "design", "kind"])
    mine = rows.loc[(key["family"], key["design"], key["kind"])]
    counts = len(designs.LADDERS[key["family"]])
    estimates = stepped.loc[_at(stepped, **key), "estimand"].nunique()
    assert mine["cells"] == 2 * counts * estimates * 3
    assert mine["missing_size_types"] == "unequal40" and mine["terminal_size_types"] == ""
    alone = _sizing(stepped.loc[stepped["sizes"] != STEP].reset_index(drop=True), follow)
    alone = alone.loc[alone["row"] == "key"].set_index(["family", "design", "kind"])
    alone = alone.loc[(key["family"], key["design"], key["kind"])]
    assert alone["terminal_size_types"] == "unequal40"
    assert alone["boundary_pass"] > mine["boundary_pass"]


def _write_pilot(root, spec: designs.Spec, keys, paired: float, *, scaled: bool) -> None:
    """A constructed pilot directory with every estimate's paired ratio at ``paired``."""
    import numpy as np

    from tests.studies import few_cluster_moments as fm

    draws = np.arange(40)
    error = np.where(draws % 2, -1.0, 1.0)
    for key in keys:
        name, sizes, clusters = key
        here = root / designs.key_label(key)
        here.mkdir(parents=True)
        frames = []
        for cells in looks.stems_by_fit(key, spec).values():
            for cell in cells:
                frame = pd.DataFrame({"cell": cell, "replicate": draws, "truth": 0.0})
                frame["estimate"] = error
                for arm in looks.ARM_NAMES:
                    ratio = paired if arm == fm.CONTROL_ARM else 1.0
                    frame[f"std_error__{arm}"] = ratio * (1.0 + 0.1 * np.cos(draws))
                    frame[f"withheld__{arm}"] = 0
                    frame[f"covered__{arm}"] = 1.0
                    frame[f"rejected__{arm}"] = 0.0
                    frame[f"half_width__{arm}"] = 2.0
                frames.append(frame)
        moments = fm.moments(pd.concat(frames), arms=looks.ARM_NAMES, audit=10)
        moments.to_parquet(here / "property-moments.parquet", index=False)
        fits = spec.fits_of(law.DESIGNS_BY_NAME[name], clusters)
        place = {"design": name, "sizes": sizes, "clusters": clusters}
        pd.DataFrame(
            [{**place, "fit": fit, "replicates": 40, "lost_fits": 0, "cpu_seconds": 4.0,
              "g_bounds": designs.bound_label(fit)} for fit in fits]
        ).to_csv(here / "key.csv", index=False)  # fmt: skip
        pd.DataFrame(columns=list(designs.LOST_COLUMNS)).to_csv(
            here / "property-lost.csv", index=False
        )
        if scaled:
            pd.DataFrame(
                [{**place, "replicate": 0, "regimen": r, "follow_share": 0.3}
                 for r in ("rule", "adverse", "stochastic")]
            ).to_csv(here / "pilot-follow.csv", index=False)  # fmt: skip
        (here / "done").write_text("done")


def test_compact_reads_the_step_directory_under_the_step_names(tmp_path, monkeypatch) -> None:
    import dataclasses

    monkeypatch.setitem(designs.LADDERS, "ltmle_in_sample", (10, 39))
    monkeypatch.setitem(designs.LADDERS, "ltmle_cross_fitted", (4, 39))
    spec = dataclasses.replace(
        designs.S_L2,
        designs=("k1_l2_none_end",),
        estimands=lambda name: tuple(
            e
            for e in designs.estimands(name)
            if e.name in ("ey_regimen[never]", "ey_regimen[rule]")
        ),
    )
    keys = designs.keys(spec)
    _write_pilot(tmp_path / "pilot", spec, keys, 0.9, scaled=True)
    _write_pilot(tmp_path / "step", spec, keys, 0.6, scaled=False)
    alone = pilot.compact(tmp_path / "pilot", spec)
    assert not alone[pilot.GATES]["licensed"].any()
    tables = pilot.compact(tmp_path / "pilot", spec, tmp_path / "step")
    gates = tables[pilot.GATES]
    step = gates["sizes"].isin(designs.STEP_LAWS)
    assert (
        set(gates.loc[step, "sizes"]) == set(designs.STEP_LAWS) and gates.loc[step, "gated"].all()
    )
    assert not gates.loc[~step, "licensed"].any()
    # The property command reads the tables: one cost per key, the step keys' included.
    assert looks.gates_of(gates, spec)
    timing = tables[pilot.TIMING]
    assert set(looks.pilot_costs(timing)) == set(looks.property_keys(spec, gates))
    assert len(looks.property_keys(spec, gates)) == 2 * len(keys)
    pd.testing.assert_frame_equal(
        gates.loc[~step].reset_index(drop=True), alone[pilot.GATES], check_dtype=False
    )
    with pytest.raises(ValueError, match="the scaled pilot's"):
        pilot.compact(tmp_path / "pilot", spec, tmp_path / "pilot")
    (tmp_path / "step" / designs.key_label(keys[0]) / "done").unlink()
    with pytest.raises(ValueError, match="1 pilot keys are not done"):
        pilot.compact(tmp_path / "pilot", spec, tmp_path / "step")


def test_a_step_key_that_feeds_no_gated_cell_is_not_priced(tmp_path, monkeypatch) -> None:
    """Only the in-sample family misses a size type, so the step key at the cross-fitted ladder's 4
    clusters, and the cross-fitted fits of the others, leave the timing."""
    import dataclasses

    monkeypatch.setitem(designs.LADDERS, "ltmle_in_sample", (10, 39))
    monkeypatch.setitem(designs.LADDERS, "ltmle_cross_fitted", (4, 39))
    spec = dataclasses.replace(
        designs.S_L2,
        designs=("k1_l2_none_end",),
        estimands=lambda name: designs.estimands(name)[:1],
    )
    keys = designs.keys(spec)
    _write_pilot(tmp_path / "pilot", spec, keys, 0.6, scaled=True)
    _write_pilot(tmp_path / "step", spec, keys, 0.6, scaled=False)
    real = pilot.cell_table

    def missed(moments: pd.DataFrame, table: pd.DataFrame, draws: int) -> pd.DataFrame:
        out = real(moments, table, draws)
        scaled = len(out) == len(looks.declared(spec)) and not missed.done
        missed.done = True
        inside = out["family"] == "ltmle_in_sample"
        return out.assign(paired_ratio=out["paired_ratio"].where(~(scaled & inside), 0.9))

    missed.done = False
    monkeypatch.setattr(pilot, "cell_table", missed)
    tables = pilot.compact(tmp_path / "pilot", spec, tmp_path / "step")
    timing, gates = tables[pilot.TIMING], tables[pilot.GATES]
    step = timing.loc[timing["sizes"].isin(designs.STEP_LAWS)]
    assert set(step["clusters"]) == {10, 39}
    assert step["fit"].str.startswith("ltmle_in_sample").all()
    assert set(looks.pilot_costs(timing)) == set(looks.property_keys(spec, gates))
    assert looks.gates_of(gates, spec)
