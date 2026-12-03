"""The design of the X132 study (``inverse-weight-calibration``), before any run.

Checks the fit groups, cells, counts and gates against X132 plan rev 13, section 5; recomputes the
plan's exact Clopper-Pearson pass probabilities at its reference rates; checks the laws, the
oracle learner, the deliberate mutation and the large-call threshold; holds the seeds, streams,
shards and chunks of the run and of the pilot P0 disjoint; and, from P0's committed summary
(:data:`tests.studies.inverse_weight_calibration_pilot.SUMMARY`), recomputes every gated cell's
pass probability at P0's measured rates, holds their product (the family-wise pass probability)
at 0.95 or more with the CPU-cheapest counts in multiples of 400 that meet it, and holds the declared constants, S1N's
form and the library's large-call form to P0's decisions.
"""

from __future__ import annotations

import itertools
import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cleverly.sensitivity import _balance_bands as bands
from cleverly.validation import _weight_calibration as iw
from tests.studies import _inverse_weight_laws as laws
from tests.studies import calibration_slope_warning as slope_study
from tests.studies import inverse_weight_calibration as study
from tests.studies import inverse_weight_calibration_pilot as pilot
from tests.studies import inverse_weight_calibration_properties as properties
from tests.studies.evidence.seeds import replicate_seed

# ---- groups, cells, counts and gates ------------------------------------------------------------


def test_the_groups_are_the_plans() -> None:
    expected = {
        "L0_oracle": ("L0", "oracle", 3_200),
        "LC_oracle": ("LC", "oracle", 5_600),
        "LW_oracle": ("LW", "oracle", 3_200),
        "L0_logit": ("L0", "logistic", 2_000),
        "L1_logit": ("L1", "logistic", 1_000),
        "L2_logit": ("L2", "logistic", 1_000),
        "LH_logit": ("LH", "logistic", 1_000),
        "L0_flex": ("L0", "library", 300),
        "large": ("L0H", "oracle", 5_000),
        "L1_large": ("L1", "oracle", 40_000),
    }
    assert {n: (g.law, g.learner, g.replicates) for n, g in study.GROUPS.items()} == expected
    assert study.GROUPS["large"].n == study.GROUPS["L1_large"].n == 100_000
    assert study.GROUPS["L1_large"].alone and not study.GROUPS["L1_large"].inverse_weight
    big = ("large", "L1_large")
    assert all(g.n == 2_000 for n, g in study.GROUPS.items() if n not in big)
    # 14,600 fits at n = 2000 besides C5 (plan 5.3, budget), plus LC_oracle's 2,400 raised at the
    # declaration, C5's 300 and B2N's 15,000; S1N's keys are the statistic alone, no fit.
    assert study.fits() == 14_600 + 2_400 + 300 + 15_000
    assert (study.N_FOLDS, study.LEVEL, study.FAMILY_SIZE) == (10, 0.05, 4)


def test_the_cells_are_the_plans() -> None:
    expected = {
        "S1": ("L0_oracle", "ceiling", 0.075),
        "S2": ("L0_oracle", "ceiling", 0.05),
        "S3": ("LC_oracle", "ceiling", 0.075),
        "S3c": ("LC_oracle", "above", 0.075),
        "S4": ("LW_oracle", "ceiling", 0.075),
        "F1": ("L0_logit", "ceiling", 0.05),
        "M1": ("L0_logit", "floor", 0.80),
        "D1": ("L1_logit", "floor", 0.80),
        "B1": ("L0_oracle", "ratio", 0.93),
        "B2": ("L0_oracle", "ceiling", 0.075),
        "B2C__m2": ("LC_oracle", "ceiling", 0.075),
        "B2C__m4": ("LC_oracle", "ceiling", 0.075),
        "B2N__m4": ("large", "ceiling", 0.075),
        "B2N__m20": ("large", "ceiling", 0.075),
        "B2N__bound": ("large", "ceiling", 0.075),
        "B2N__control": ("large", "floor", 0.50),
        "B2L": ("L0_logit", "ceiling", 0.075),
        "B3": ("L2_logit", "floor", 0.80),
        "S1N": ("L1_large", "ceiling", 0.01875),
    }
    gated = {n: (c.group, c.rule, c.bound) for n, c in study.CELLS.items() if c.gated}
    assert gated == expected
    readings = {n for n, c in study.CELLS.items() if not c.gated}
    assert readings == {
        "C1",
        "C2",
        "C3__member",
        "C3__rule",
        "C3__slope",
        "C3b",
        "C4",
        "C4__cluster",
        "C4__learned",
        "C5__rule",
        "C5__balance2",
        "C5__balance4",
    }
    assert study.RATIO_BAND == (0.93, 1.07)
    grid = {cell for cells in study.GRID_ROWS.values() for cell in cells}
    assert grid == set(expected)


def test_each_cell_reads_a_column_its_group_records() -> None:
    for name, cell in study.CELLS.items():
        group = study.GROUPS[cell.group]
        assert cell.column in study.RECORD_COLUMNS, name
        if cell.column in study.IW_FIELDS:
            assert group.inverse_weight, name
        if cell.column.startswith(("bal", "w1_", "b3_")):
            call = {"w1_smd": "bal2", "b3_finding": "bal3"}.get(cell.column, cell.column[:-4])
            assert call in group.balance, name
        if cell.column.startswith("lg"):
            assert group.large, name


@pytest.mark.parametrize(
    ("cell", "rate", "plan", "places", "replicates"),
    [
        ("S1", 0.05, 0.9998, 4, None),
        ("S1", 0.055, 0.9875, 4, None),
        ("S2", 0.025, 1.000, 3, None),
        ("S2", 0.03, 0.9998, 4, None),
        ("F1", 0.01, 1.000, 3, None),
        ("F1", 0.03, 0.987, 3, None),
        ("D1", 0.88, 1.000, 3, None),
        ("D1", 0.85, 0.964, 3, None),
        ("B2N__m4", 0.054, 0.9999, 4, None),
        ("B2N__m4", 0.057, 0.997, 3, None),
        ("B2N__m4", 0.040, 1.000, 3, None),
        ("B2N__control", 0.99, 1.000, 3, None),
        ("B2L", 0.05, 0.9877, 4, None),
        ("B2C__m2", 0.05, 0.9998, 4, 3_200),
        ("M1", 1.0, 1.000, 3, None),
        ("S3c", 0.15, 1.000, 3, None),
        ("S1N", 0.014, 1.000, 3, None),
        ("S1N", 0.016, 0.97, 2, None),
    ],
)
def test_the_pass_probabilities_are_the_plans(
    cell: str, rate: float, plan: float, places: int, replicates: int | None
) -> None:
    """At the plan's reference rates and its R (B2C at the plan's 3,200, before the raise)."""
    assert round(study.pass_probability(study.CELLS[cell], rate, replicates), places) == plan


def test_s1n_takes_the_form_p0_ds_bound_admits() -> None:
    """Plan 2.3: gated at 0.01875 with R = 40,000; the descriptive gate at 0.05 with
    R = 10,000 (largest passing count 449, at least 0.99 up to 0.04); above 0.04 no gate."""
    assert study.s1n_form(None) == study.s1n_form(0.0187) == ("ceiling", 0.01875, 40_000)
    assert study.s1n_form(0.03) == study.s1n_form(0.04) == ("ceiling", 0.05, 10_000)
    assert study.s1n_form(0.0401) == ("reading", None, 10_000)
    descriptive = study.Cell(
        "S1N", study.INVERSE_WEIGHT, "L1_large", "p1_large_rej", "ceiling", 0.05
    )
    assert study.passes(descriptive, 449, 10_000) and not study.passes(descriptive, 450, 10_000)
    assert study.pass_probability(descriptive, 0.04, 10_000) >= 0.99
    # The admission edge of the gated form: P0-d's largest count whose bound is at most 0.01875.
    edge = max(k for k in range(400) if study.upper_bound(k, 10_000) <= 0.01875)
    assert round(study.pass_probability(study.CELLS["S1N"], edge / 10_000), 2) >= 0.99


def test_the_library_s_large_call_form_is_the_one_p0_d_admits() -> None:
    """Plan 2.3: the study's admission and the library's fallback move together: the library
    ships the form P0-d's bound admits, with the measured rate."""
    assert study.large_call_form(None) is None
    assert study.large_call_form(0.0187) == "gated"
    assert study.large_call_form(0.04) == "descriptive"
    assert study.large_call_form(0.0401) == "no_p_value"
    assert study.large_call_form(study.S1N_ADMISSION) == iw._LARGE_CALL_FORM
    assert iw._LARGE_CALL_RATE is not None
    # The pilot names the form by the same rule.
    assert pilot.study.large_call_form is study.large_call_form


def test_the_bounds_are_one_sided_99_percent_clopper_pearson() -> None:
    assert float(study.upper_bound(160, 3200)) == pytest.approx(stats.beta.ppf(0.99, 161, 3040))
    assert float(study.lower_bound(480, 3200)) == pytest.approx(stats.beta.ppf(0.01, 480, 2721))
    assert float(study.lower_bound(0, 100)) == 0.0 and float(study.upper_bound(100, 100)) == 1.0
    # S3c's floor at P0-e's 0.15 reads about 0.134 (plan 5.3).
    assert float(study.lower_bound(480, 3200)) == pytest.approx(0.1356, abs=1e-3)
    assert study.passes(study.CELLS["S1"], 160, 3200)
    assert not study.passes(study.CELLS["S1"], 220, 3200)
    # S3c needs a lower bound strictly above its floor.
    s3c = study.CELLS["S3c"]
    k = next(k for k in range(3200) if float(study.lower_bound(k, 3200)) > 0.075)
    assert study.passes(s3c, k, 3200) and not study.passes(s3c, k - 1, 3200)


def test_an_unreadable_fit_counts_on_the_unfavourable_side() -> None:
    values = np.array([1.0, 0.0, np.nan, 0.0])
    assert study.counts(study.CELLS["S1"], values) == (2, 4)
    assert study.counts(study.CELLS["D1"], values) == (1, 4)


def test_the_ratio_pass_probability_reads_the_band() -> None:
    """At a true ratio 1 and P0-g's prototype SD the 3,200-fit B1 passes almost surely; at 0.93
    it passes with probability below a half."""
    assert study.ratio_pass_probability(1.0, 0.022, 1000, 3200) > 0.99
    assert study.ratio_pass_probability(0.93, 0.022, 1000, 3200) < 0.5
    assert study.ratio_pass_probability(1.0, 0.022, 1000, 3200) > study.ratio_pass_probability(
        1.0, 0.022, 1000, 1000
    )


def test_gate_verdicts_read_each_rule() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for index in range(3200):
        rows.append(
            {
                "group": "L0_oracle",
                "replicate": index,
                "p1_rej": float(index < 150),
                "iw_any": float(index < 300),  # 0.094 > 0.05: red
                "p1_rej_member": 0.0,
                "bal2_any": float(index < 100),
                "w1_smd": rng.normal(0.0, 0.08),
                "w1_se": 0.08,
            }
        )
    verdicts = study.gate_verdicts(pd.DataFrame(rows)).set_index("cell")
    assert verdicts.loc["S1", "verdict"] == "pass"
    assert verdicts.loc["S2", "verdict"] == "red"
    assert verdicts.loc["B2", "verdict"] == "pass"
    assert verdicts.loc["B1", "verdict"] == "pass"
    assert verdicts.loc["C4", "verdict"] == "reading"


# ---- laws and learners --------------------------------------------------------------------------


def test_the_laws_are_the_plans() -> None:
    l0, l1, l2 = laws.LAWS["L0"], laws.LAWS["L1"], laws.LAWS["L2"]
    assert (l0.intercept, l0.slope, l0.interaction_key) == (-1.0, 0.8, None)
    assert (l1.intercept, l1.slope, l1.interaction_key) == (-1.0, 0.8, "L1_interaction")
    assert (l2.intercept, l2.slope, l2.interaction_key) == (0.0, 0.3, "L2_interaction")
    assert laws.LAWS["LC"].clustered and laws.LAWS["LW"].weighted
    assert len(laws.LAWS["LH"].covariates) == len(laws.LAWS["L0H"].covariates) == 18
    assert dict(laws.PROVISIONAL) == {
        "L1_interaction": 0.8,
        "LC_sigma_b": 2.0,
        "L2_interaction": 0.18,
    }
    assert laws.L1_LADDER == (0.8, 1.0, 1.2) and laws.SIGMA_LADDER == (2.0, 2.5, 3.0)
    assert (laws.CLUSTERS, laws.CLUSTER_SIZE, laws.HERMITE_NODES) == (200, 10, 40)


def test_the_cluster_oracle_integrates_the_intercept() -> None:
    """``pi0(W)`` of LC is ``E_b[expit(lp + b)]``: Gauss-Hermite against Monte Carlo."""
    law = laws.LAWS["LC"]
    w = np.array([-1.5, 0.0, 1.2])
    exact = laws.oracle_score(law, w, w[::-1], 2.0)
    b = 2.0 * np.random.default_rng(1).standard_normal(400_000)
    lp = laws.linear_predictor(law, w, w[::-1], 2.0)
    monte_carlo = np.array([np.mean(1.0 / (1.0 + np.exp(-(v + b)))) for v in lp])
    assert np.max(np.abs(exact - monte_carlo)) < 3e-3
    # The cluster intercept moves the oracle toward 1/2.
    assert np.all(np.abs(exact - 0.5) < np.abs(1.0 / (1.0 + np.exp(-lp)) - 0.5))


def test_a_draw_follows_its_law() -> None:
    frame = laws.draw("L1", 200_000, 7, 0.8)
    score = laws.oracle_score(laws.LAWS["L1"], frame["W1"].to_numpy(), frame["W2"].to_numpy(), 0.8)
    assert frame["A"].mean() == pytest.approx(score.mean(), abs=4e-3)
    clustered = laws.draw("LC", 2_000, 3, 2.0)
    assert clustered[laws.CLUSTER].nunique() == 200
    weighted = laws.draw("LW", 2_000, 3, 0.0)
    assert set(weighted[laws.WEIGHT]) == {1.0, 2.0}


def test_the_oracle_learner_ignores_its_training_rows() -> None:
    design = np.random.default_rng(2).standard_normal((50, 2))
    learner = laws.OracleTreatment("L1", 0.8).fit(design, np.ones(50))
    expected = laws.oracle_score(laws.LAWS["L1"], design[:, 0], design[:, 1], 0.8)
    assert np.array_equal(learner.predict_proba(design)[:, 1], expected)


def test_the_mutation_fails_where_the_shipped_statistic_holds() -> None:
    """M1's arm-1 weight ``1/(1 - s)`` in ``_observed_moment``, referred to the shipped redraws,
    rejects on an oracle draw the shipped member accepts; arm 0 is not mutated."""
    frame = laws.draw("L0", 2_000, 11, 0.0)
    score = laws.oracle_score(laws.LAWS["L0"], frame["W1"].to_numpy(), frame["W2"].to_numpy(), 0)
    d = frame["A"].to_numpy(dtype=float)
    shipped = laws.member_reading(d, score, np.ones_like(d), None, iw.IW_FLOOR, seed=1)
    assert shipped.reference == "redraw" and shipped.p_value > 0.05
    with laws.arm_one_mutation():
        mutated = laws.member_reading(d, score, np.ones_like(d), None, iw.IW_FLOOR, seed=1)
        other = laws.member_reading(
            1 - d, 1 - score, np.ones_like(d), None, iw.IW_FLOOR, seed=1, name="propensity[0]"
        )
    assert mutated.finding and mutated.exceedances == 0
    assert [g.n for g in mutated.groups] == [g.n for g in shipped.groups]
    assert not other.finding


def test_the_large_call_reads_the_shipped_fallback() -> None:
    """S1N and P0-d's fallback: the shipped member with the cap patched uses
    ``chi_square_large``, whose p-value is the clustered-free chi-square tail."""
    frame = laws.draw("L1", 20_000, 3, 0.8)
    score = laws.oracle_score(laws.LAWS["L1"], frame["W1"].to_numpy(), frame["W2"].to_numpy(), 0.8)
    d = frame["A"].to_numpy(dtype=float)
    p = laws.large_member_p(d, score, iw.IW_FLOOR)
    alone = laws.member_reading(d, score, np.ones_like(d), None, iw.IW_FLOOR, seed=2)
    assert p == pytest.approx(float(stats.chi2.sf(alone.statistic, alone.df)), rel=1e-12)
    record = study.read_alone(frame, 0.8)
    assert record["p1_large"] == p and record["p1_large_rej"] == float(p < 0.0125)


def test_the_statistic_alone_is_the_shipped_member() -> None:
    frame = laws.draw("L0", 2_000, 5, 0.0)
    score = laws.oracle_score(laws.LAWS["L0"], frame["W1"].to_numpy(), frame["W2"].to_numpy(), 0)
    d = frame["A"].to_numpy(dtype=float)
    alone = laws.member_reading(d, score, np.ones_like(d), None, 10.0, seed=4)
    shipped = iw.member(
        "propensity[1]",
        "propensity",
        "1",
        "estimated",
        d,
        score,
        np.ones_like(d),
        None,
        bound=(0.01, 0.99),
        clipped=np.zeros_like(d, dtype=bool),
        family=4,
        seed=4,
    )
    assert alone.p_value == shipped.p_value and alone.df == shipped.df
    assert alone.reference == "redraw" and alone.draws == 2_000


def test_the_large_cells_need_the_patched_cap() -> None:
    """B2N sits below the shipped threshold (``n m^2`` of 1.6e6 and 4e7), so it reaches the
    fallback only through the patched work cap, as the plan declares."""
    for m in (4, 20):
        fake = SimpleNamespace(n=laws.LARGE_N, rows=m)
        assert bands.default_draws(fake, m) is not None  # type: ignore[arg-type]
    assert laws.LARGE_N * 4**2 == 1.6e6 and laws.LARGE_N * 20**2 == 4e7
    assert [len(c) + 2 for _, c, _ in study.LARGE_FITS] == [4, 20, 4]
    assert [b for _, _, b in study.LARGE_FITS] == ["auto", "auto", study.FIXED_BOUND]


def test_the_primary_truth_is_the_laws_ate() -> None:
    w1 = np.random.default_rng(4).standard_normal(2_000_000)
    monte_carlo = float(np.mean(laws.qbar(np.ones_like(w1), w1) - laws.qbar(0 * w1, w1)))
    assert study.primary_truth() == pytest.approx(monte_carlo, abs=1e-3)


def test_the_power_computation_reproduces_the_prototype() -> None:
    """P0-f's computed shift at ``c = 0.6`` is the prototype's ``z = 10.7`` (plan 5.2)."""
    row = pilot.l2_power(0.6, 20261203, size=200_000)
    assert row["delta"] / row["se"] == pytest.approx(10.7, rel=0.08)
    assert row["power"] > 0.999
    small = pilot.l2_power(0.05, 20261203, size=200_000)
    assert small["power"] < 0.2
    assert pilot.L2_GRID[0] == 0.05 and pilot.L2_GRID[-1] == 0.6


# ---- seeds, streams, keys and shards ------------------------------------------------------------


def test_every_sample_seed_of_the_run_and_the_pilot_is_distinct() -> None:
    seeds = [study.sample_seed(stream, group, i) for group, i, _, stream in properties.payloads()]
    for name, group in pilot.GROUPS.items():
        seeds += [study.sample_seed(study.PILOT_STREAM, name, i) for i in range(group.keys)]
    seeds += [study.sample_seed(study.SMOKE_STREAM, g, i) for g in study.GROUPS for i in range(20)]
    seeds += [
        replicate_seed(study.STUDY, study.PRIMARY_SCENARIO, i)
        for i in range(study.PRIMARY_REPLICATES)
    ]
    declared = sum(g.replicates for g in study.GROUPS.values())
    pilot_keys = sum(g.keys for g in pilot.GROUPS.values())
    assert len(seeds) == declared + pilot_keys + 20 * len(study.GROUPS) + 1_000
    assert len(set(seeds)) == len(seeds)


def test_the_streams_are_named_and_distinct() -> None:
    streams = [*study.STREAMS.values(), study.PILOT_STREAM, study.SMOKE_STREAM]
    assert len(set(streams)) == len(streams)
    assert not set(pilot.GROUPS) & set(study.GROUPS)
    assert study.fit_seed("a", "g", 0) != study.balance_seed("a", "g", 0)


def test_every_key_writes_declared_cells_and_every_cell_is_written() -> None:
    keys = properties.payloads()
    written = {cell for key in keys for cell in properties._cells_of(key)}
    declared = {f"{f}/{c}" for f, cells in study.PROPERTY_CELLS.items() for c in cells}
    assert written == declared
    assert len(keys) == sum(g.replicates for g in study.GROUPS.values())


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


def test_the_pilot_chunks_are_disjoint_and_cover_each_part() -> None:
    for part, groups in pilot.PARTS.items():
        every = pilot.shard_chunks(groups, None)
        shards = [pilot.shard_chunks(groups, (i, 3)) for i in range(1, 4)]
        assert sorted(c for s in shards for c in s) == sorted(every), part
        assert sum(stop - first for _, first, stop in every) == sum(
            pilot.GROUPS[g].keys for g in groups
        )
    assert set().union(*pilot.PARTS.values()) == set(pilot.GROUPS)


def test_the_pilot_groups_are_the_plans() -> None:
    keys = {name: group.keys for name, group in pilot.GROUPS.items()}
    assert keys["iw-L0"] == keys["iw-L1"] == keys["iw-L1-large"] == 10_000  # P0-d
    assert pilot.GROUPS["iw-L1-large"].kind == "iw_large"
    assert study.FLOORS == (iw.IW_FLOOR,) == (10.0,)
    assert all(keys[f"iw-LC-{s:g}"] == 2_000 for s in laws.SIGMA_LADDER)  # P0-e
    assert all(keys[f"fit-L1-{c:g}"] == 500 for c in laws.L1_LADDER)  # P0-a to P0-c
    assert keys["fit-L0-oracle"] == 1_000  # P0-g
    assert keys["bal-L0"] == 2_000 and keys["fit-L0-logit"] == 500  # P0-h
    assert keys["fit-large"] == 2_000 and keys["fit-L2"] == 300  # P0-h, P0-f
    assert pilot.GROUPS["iw-L1"].value == 0.8
    assert pilot.POPULATION == 1_000_000


def test_the_sharded_run_holds_every_checkpoint_once() -> None:
    from tests.canonical.inverse_weight_calibration.regenerate import RUN

    every = RUN.checkpoint_files(study.PRIMARY_REPLICATES, None)
    keys = sum(g.replicates for g in study.GROUPS.values())
    assert len(every) == len(set(every)) == keys + study.PRIMARY_REPLICATES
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
    assert sum(len(rule.families) for rule in properties.PROPERTY_RULES) == len(rules)
    for name, cell in study.CELLS.items():
        row = pd.Series({"cell": name})
        applying = [c.name for c in rules[cell.family].clauses if c.applies(None, row)]
        assert len(applying) == (1 if cell.gated else 0), (name, applying)


# ---- P0's gates on synthetic records ------------------------------------------------------------


def _iw_records(group: str, p: float, count: int) -> pd.DataFrame:
    rejections = round(p * count)
    values = np.where(np.arange(count) < rejections, 0.001, 0.5)
    return pd.DataFrame({"group": group, "p1_f10": values})


def _large_records(p: float, count: int) -> pd.DataFrame:
    rejections = round(p * count)
    flags = (np.arange(count) < rejections).astype(float)
    return pd.DataFrame({"group": "iw-L1-large", "p1_large_rej": flags})


def test_the_reference_gate_reads_the_redraw_size_and_sets_s1n() -> None:
    """P0-d: the redraw size passes at an exact 0.0125 and stops above the ceiling; the
    fallback's upper bound sets S1N's form."""
    passing = pd.concat(
        [
            *(_iw_records(g, 0.0125, 10_000) for g in ("iw-L0", "iw-L1")),
            _large_records(0.014, 10_000),
        ]
    )
    gate = pilot.gate_reference(passing)
    assert gate["chosen"] == 10.0 and not gate["stop"]
    assert gate["S1N"]["form"] == "gated" and gate["S1N"]["replicates"] == 40_000
    failing = pd.concat([_iw_records(g, 0.017, 10_000) for g in ("iw-L0", "iw-L1")])
    assert pilot.gate_reference(failing)["stop"]
    middle = pd.concat([passing.loc[passing.group != "iw-L1-large"], _large_records(0.03, 10_000)])
    assert pilot.gate_reference(middle)["S1N"]["form"] == "descriptive"
    high = pd.concat([passing.loc[passing.group != "iw-L1-large"], _large_records(0.05, 10_000)])
    assert pilot.gate_reference(high)["S1N"]["form"] == "no_p_value"


def test_the_summary_is_json_clean() -> None:
    assert pilot.clean({"a": float("nan"), "b": [np.float64(1.5), np.int64(2)], "c": np.True_}) == {
        "a": None,
        "b": [1.5, 2],
        "c": True,
    }


# ---- the declaration, from P0's summary --------------------------------------------------------

#: The plan's R of each group (5.3), before the declaration's sizing.
PLAN_REPLICATES = {
    "L0_oracle": 3_200,
    "LC_oracle": 3_200,
    "LW_oracle": 3_200,
    "L0_logit": 2_000,
    "L1_logit": 1_000,
    "L2_logit": 1_000,
    "LH_logit": 1_000,
    "L0_flex": 300,
    "large": 5_000,
    "L1_large": 40_000,
}
#: The family-wise pass probability, the product over every gated cell of the study record
#: at P0's measured rates, must reach this (the project's sizing rule).
FAMILY_PASS = 0.95
#: A group whose gated cells' product at the plan's R is below this is tight: the sizing may
#: raise it. The others keep the plan's R.
TIGHT = 0.995
#: Counts are raised in steps of 400, at most this far above the plan's.
STEP = 400
REACH = 4_000
#: Seconds per declared key on one thread, for the CPU-cheapest allocation: P0's timing block
#: for L0_oracle (``fit-L0-oracle``), and 20 smoke keys each (single-threaded BLAS) for the
#: clustered and weighted groups, which P0 did not time as declared keys (no redraws, and the
#: clustered balance reference is a normal one).
KEY_SECONDS = {"L0_oracle": 0.270, "LC_oracle": 0.041, "LW_oracle": 0.080}
#: The allocation before the family-wise rule (LC_oracle raised alone for B2C at m = 4).
PREVIOUS = {"L0_oracle": 3_200, "LC_oracle": 4_800}


def _summary() -> dict:
    return json.loads(pilot.SUMMARY.read_text())


def _cell_pass_probability(summary: dict, name: str, replicates: int) -> float:
    cell = study.CELLS[name]
    if cell.rule == study.RATIO:
        ratio = summary["P0-g"]
        return study.ratio_pass_probability(
            float(ratio["ratio"]), float(ratio["bootstrap_sd"]), int(ratio["fits"]), replicates
        )
    rate = summary["measured_rates"].get(name)
    assert rate is not None, f"P0 recorded no rate for {name}"
    return study.pass_probability(cell, float(rate), replicates)


def _measured_pass_probabilities(summary: dict) -> dict[str, float]:
    return {
        name: _cell_pass_probability(summary, name, cell.replicates)
        for name, cell in study.CELLS.items()
        if cell.gated
    }


def test_p0_did_not_stop_and_the_declaration_is_made() -> None:
    summary = _summary()
    assert not summary["stop"], summary["stop"]
    assert not summary["P0-d"]["stop"] and summary["P0-d"]["passes"]
    assert summary["P0-h"]["oracle_passes"] and summary["P0-h"]["clustered_gated"]
    assert study.DECLARATION_PENDING == ""


def _group_pass(summary: dict, group: str, replicates: int) -> float:
    return math.prod(
        _cell_pass_probability(summary, cell.name, replicates)
        for cell in study.cells_of(group)
        if cell.gated
    )


def test_the_family_wise_pass_probability_is_095_at_p0s_rates() -> None:
    """Plan 5.3 at the declaration: the product of every gated cell's pass probability at P0's
    measured rate, from the declared R, ceilings and floors, is at least 0.95."""
    probabilities = _measured_pass_probabilities(_summary())
    family = math.prod(probabilities.values())
    assert family >= FAMILY_PASS, (
        round(family, 4),
        {k: round(v, 4) for k, v in probabilities.items()},
    )


def test_the_counts_are_the_cheapest_allocation_that_meets_the_family_rule() -> None:
    """A group keeps the plan's R unless it is tight (its gated cells' product below 0.995 at
    the plan's R). The tight groups take the CPU-cheapest allocation of multiples of 400, none
    below the plan's, whose family-wise pass probability reaches 0.95; ties go to the larger
    product. Mutation control: the plan's counts and the previous allocation (LC_oracle at
    4,800 alone) fall short."""
    summary = _summary()
    assert set(PLAN_REPLICATES) == set(study.GROUPS)
    tight = [g for g, r in PLAN_REPLICATES.items() if _group_pass(summary, g, r) < TIGHT]
    assert set(tight) == {"L0_oracle", "LC_oracle"}, tight
    rest = math.prod(
        _group_pass(summary, g, r) for g, r in PLAN_REPLICATES.items() if g not in tight
    )
    for name, group in study.GROUPS.items():
        if name not in tight:
            assert group.replicates == PLAN_REPLICATES[name], name
    grids = {
        g: {
            r: _group_pass(summary, g, r)
            for r in range(PLAN_REPLICATES[g], PLAN_REPLICATES[g] + REACH + 1, STEP)
        }
        for g in tight
    }
    options = []
    for counts in itertools.product(*(sorted(grids[g]) for g in tight)):
        family = rest * math.prod(grids[g][r] for g, r in zip(tight, counts, strict=True))
        if family >= FAMILY_PASS:
            cost = sum(KEY_SECONDS[g] * r for g, r in zip(tight, counts, strict=True))
            options.append((round(cost, 6), -family, counts))
    assert options, "no allocation within reach meets the family rule"
    cheapest = dict(zip(tight, min(options)[2], strict=True))
    assert {g: study.GROUPS[g].replicates for g in tight} == cheapest
    assert cheapest == {"L0_oracle": 3_200, "LC_oracle": 5_600}

    def family_at(counts: dict[str, int]) -> float:
        return rest * math.prod(_group_pass(summary, g, counts[g]) for g in tight)

    assert family_at({g: PLAN_REPLICATES[g] for g in tight}) < 0.80
    assert family_at(PREVIOUS) < FAMILY_PASS


def test_the_declared_constants_are_p0s_decisions() -> None:
    summary = _summary()
    decisions = summary["decisions"]
    assert decisions["floor"] == iw.IW_FLOOR
    assert study.DECLARED["L1_interaction"] == decisions["L1_interaction"]
    assert study.DECLARED["LC_sigma_b"] == decisions["LC_sigma_b"]
    assert study.DECLARED["L2_interaction"] == decisions["L2_interaction"]


def test_s1n_and_the_library_take_p0_ds_fallback_reading() -> None:
    """S1N's admission is P0-d's upper bound, its form and R are the ones the summary names, and
    the library ships that form with P0-d's measured rate."""
    reference = _summary()["P0-d"]
    assert study.S1N_ADMISSION == reference["fallback"]["high"] == reference["S1N"]["admission"]
    rule, bound, replicates = study.s1n_form()
    assert (rule, bound, replicates) == (
        reference["S1N"]["rule"],
        reference["S1N"]["bound"],
        reference["S1N"]["replicates"],
    )
    assert study.GROUPS["L1_large"].replicates == replicates == 40_000
    assert reference["S1N"]["form"] == study.large_call_form() == iw._LARGE_CALL_FORM == "gated"
    assert iw._LARGE_CALL_RATE == reference["fallback"]["rate"] == 0.0128
    assert "0.0128 in the pilot" in iw.iw_large_note(None)
    assert "S1N" in study.GRID_ROWS["point inverse-weight calibration"]


def test_the_slope_study_reads_the_skip_form_with_the_full_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The slope study's ``read`` takes the skip form: no redraw, and the family the full reading
    gives (two slopes and two arms). Mutation control: a skip form that drops the reading gives
    the slopes-only family, and the rule's half-width falls from z at K = 4 to z at K = 2."""
    from cleverly.validation import nuisance as nuisance_module

    frame = slope_study.draw_law("calibrated_strong", 600, 3)
    result = slope_study.fit(frame, "calibrated_strong", 3)
    draws: list[int] = []
    shipped = iw._member_draws
    monkeypatch.setattr(
        iw, "_member_draws", lambda lay, b, rng: draws.append(b) or shipped(lay, b, rng)
    )
    reading = slope_study.read(result)
    assert draws == [], "the slope study's read must not run the redraw reference"
    assert reading.tested == 4
    critical = nuisance_module._critical_value
    assert round(critical(reading.tested), 4) == 2.4977

    kept = nuisance_module._with_weight_calibration

    def dropped(result: object, report: object, *, statistics: bool, **kw: object) -> object:
        return report if not statistics else kept(result, report, statistics=statistics, **kw)

    monkeypatch.setattr(nuisance_module, "_with_weight_calibration", dropped)
    mutated = slope_study.read(result)
    assert mutated.tested == 2 and round(critical(mutated.tested), 4) == 2.2414
    truth = reading.slope + 2.3 * reading.std_error
    # 2.3 standard errors out lies inside the K = 4 interval and outside the K = 2 one.
    assert slope_study.rule_covers(reading, truth) and not slope_study.rule_covers(mutated, truth)


def test_only_m1s_group_runs_the_mutated_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    """M1 reads F1's fits, so the mutated reading runs on that group alone: elsewhere it would
    be an undeclared second redraw reading per fit."""
    assert study.CELLS["M1"].group == study.CELLS["F1"].group == "L0_logit"
    seen: list[bool] = []
    monkeypatch.setattr(
        study, "read_inverse_weight", lambda result, *, mutation: seen.append(mutation) or {}
    )
    monkeypatch.setattr(study, "read_balance", lambda *args, **kw: {})
    monkeypatch.setattr(study, "fit", lambda *args, **kw: None)
    for name in ("L0_logit", "L0_oracle"):
        study.key_record(study.GROUPS[name], 0, study.STREAMS[name])
    assert seen == [True, False]


@pytest.mark.parametrize("group", ["bal-L0", "bal-LC-2"])
def test_the_pilot_balance_key_reads_findings_from_the_bands(group: str) -> None:
    """One pilot balance key runs end to end and records a finding flag for each family size.

    The key reads a row as a finding when its SMD lies strictly outside its band, the rule
    ``covariate_balance`` applies; a stale field name on the bands stops the pilot, so one key
    of each reference runs here.
    """
    record = pilot.balance_alone(pilot._groups()[group], 0, study.SMOKE_STREAM)
    for m in (2, 4):
        assert record[f"bal{m}_any"] in (0.0, 1.0)
