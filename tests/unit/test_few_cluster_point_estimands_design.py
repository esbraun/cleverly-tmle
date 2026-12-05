"""S-l1 ``few-cluster-point-estimands`` design tests (X54 plan section 4, tests 13 and 17).

This module grows with the design test of the pilot (test 13); here are the structural checks
of the study harness: the declared cells, the key packing, the lost-fit records and the
interval scale of the ratios.
"""

from __future__ import annotations

import io
import math
from types import SimpleNamespace

import pandas as pd
import pytest

from tests.studies import few_cluster_point_estimands as study
from tests.studies import few_cluster_point_estimands_pilot as pilot
from tests.studies import few_cluster_point_estimands_properties as properties


def test_declared_cells_cover_every_fit_of_the_grid():
    cells = study.declared_cells()
    fits = {
        (f, o, n, j)
        for f, o, n, j in zip(cells.fit, cells.option, cells.law, cells.clusters, strict=True)
    }
    assert fits == set(study.grid())
    assert not cells.duplicated(["fit", "option", "law", "clusters", "estimand"]).any()
    assert len(cells) == 22_680


def test_the_property_run_packs_every_key_by_its_pilot_timing():
    costs = study.pilot_costs()
    assert set(costs) == set(study.keys())
    assert all(cost > 0 for cost in costs.values())


def test_every_key_lands_in_exactly_one_shard():
    costs = study.probe_costs()
    for shards in (1, 16, 160):
        packed = study.pack(costs, shards)
        flat = [key for shard in packed for key in shard]
        assert sorted(flat) == sorted(study.keys())


def test_a_lost_estimate_costs_only_its_own_cells():
    row = study.declared_cells().iloc[0]
    fit, option, law, clusters = row.fit, row.option, row.law, int(row.clusters)
    whole = properties.cells_of_fit(fit, option, law, clusters)
    one = properties.cells_of_fit(fit, option, law, clusters, str(row.estimand))
    assert set(one) < set(whole)
    lost = pd.DataFrame(
        [
            {
                "fit": fit,
                "option": option,
                "law": law,
                "clusters": clusters,
                "replicate": 3,
                "error": "NotReported: x",
                "estimand": str(row.estimand),
            },
            {
                "fit": fit,
                "option": option,
                "law": law,
                "clusters": clusters,
                "replicate": 4,
                "error": "ValueError: y",
                "estimand": "",
            },
        ]
    )
    records = properties.records_of(lost)
    assert records is not None
    by_replicate = dict(
        zip(records["replicates"], records["scenarios"].str.split(";"), strict=True)
    )
    assert len(by_replicate[3]) == len(one)
    assert len(by_replicate[4]) == len(whole)


def test_a_ratio_is_read_on_its_log_interval_scale():
    estimate = SimpleNamespace(psi=1.6, inference_value=math.log(1.6), interval_scale="log")
    read, truth = study.on_interval_scale(estimate, 1.5)
    assert read.psi == pytest.approx(math.log(1.6))
    assert truth == pytest.approx(math.log(1.5))
    assert read.interval_scale == "log"
    same, truth = study.on_interval_scale(SimpleNamespace(psi=0.1, interval_scale="identity"), 0.2)
    assert same.psi == 0.1 and truth == 0.2
    with pytest.raises(ValueError, match="not declared"):
        study.on_interval_scale(SimpleNamespace(psi=0.1, interval_scale="logit"), 0.2)


# ------------------------------------------------------------------- the pilot reading (test 13)

PILOT_TABLES = (
    pilot.CELLS,
    pilot.CLAUSE_ONE,
    pilot.STEPS,
    pilot.TIMING,
    pilot.FOLLOW,
    pilot.WITNESS,
    pilot.DATA,
)


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(study.STUDY.artifacts / name, keep_default_na=False, na_values=[""])


def _tables() -> dict[str, pd.DataFrame]:
    return {name: _table(name) for name in PILOT_TABLES}


def _keys() -> pd.DataFrame:
    sizing = _table(pilot.SIZING)
    return sizing.loc[sizing["row"] == "key"].set_index(["family", "kind"])


def _study_value(row: str) -> float:
    sizing = _table(pilot.SIZING)
    return float(sizing.loc[sizing["row"] == row, "value"].iloc[0])


def test_the_committed_sizing_is_the_pilot_reading():
    """Test 13: ``pilot-sizing.csv`` and ``pilot-clause-one.csv`` are what the sizing code reads
    off the committed pilot tables."""
    tables = _tables()
    buffer = io.StringIO()
    pilot.sizing(tables).to_csv(buffer, index=False)
    buffer.seek(0)
    recomputed = pd.read_csv(buffer, keep_default_na=False, na_values=[""])
    pd.testing.assert_frame_equal(recomputed, _table(pilot.SIZING), check_dtype=False, rtol=1e-9)
    risky = pilot.sizing(tables).attrs["risky"]
    buffer = io.StringIO()
    risky.to_csv(buffer, index=False)
    buffer.seek(0)
    pd.testing.assert_frame_equal(
        pd.read_csv(buffer), _table(pilot.RISKY), check_dtype=False, rtol=1e-9
    )
    pd.testing.assert_frame_equal(
        pilot.clause_one_table(tables[pilot.CELLS]),
        tables[pilot.CLAUSE_ONE],
        check_dtype=False,
        rtol=1e-12,
    )


def test_the_declared_clause_one_dispositions_are_the_step_pilot_reading():
    """Design review M1: the study module declares how each key's clause-1 rule ends and which
    step-law cells join, as the step pilot reads them; the joining cells are declared for that
    key's estimate only, and registration gates clause 1 on them (M4)."""
    tables = _tables()
    clause_one = tables[pilot.CLAUSE_ONE]
    missing = pilot.size_types_missing(clause_one)
    dispositions = pilot.step_dispositions(tables[pilot.STEPS], missing)
    assert {k: v for k, v in dispositions.items() if v} == study.CLAUSE_ONE_DISPOSITIONS
    joining = pilot.joining_step_cells(tables[pilot.STEPS], dispositions, missing)
    assert joining == study.CLAUSE_ONE_STEP_CELLS
    assert all(joining.values())
    cells = study.declared_cells()
    on_steps = cells.loc[cells["law"].isin(study.laws.CLAUSE_ONE_STEP_LAWS)]
    for row in on_steps.itertuples():
        key = (study.family_of(row.fit), row.kind)
        assert (row.law, row.estimand) in study.CLAUSE_ONE_STEP_CELLS[key]
    licensing = pilot.clause_one_licensing(clause_one)
    for key, pairs in joining.items():
        assert set(pairs) <= set(licensing[key])


def test_every_key_reaches_the_per_key_target_at_the_study_r():
    """Plan 5.0: each key's boundary pass probability at R = 8,000 over its cells at or above
    its predicted floor reaches :math:`1 - 0.5/740`, no key is listed at the cap, and the
    worst-case expected chance raises of the study are at most 0.5."""
    keys = _keys()
    target = floor_target()
    assert (keys["boundary_pass"] >= target).all(), keys.loc[keys["boundary_pass"] < target]
    assert _study_value("keys below target") == 0
    assert _study_value("chance raises") <= 0.5
    assert (keys["reds_at_or_above"] == 0).all()
    assert set(keys.index) == set(
        study.declared_cells()
        .assign(family=lambda t: t["fit"].map(study.family_of))
        .groupby(["family", "kind"])
        .groups
    )


def floor_target() -> float:
    from tests.studies import few_cluster_floor as floor

    return floor.key_target(pilot.PART_L_KEYS)


def test_the_follow_share_bounds_and_their_gated_noise():
    """Plan 1.2 items 2 and 3, test 13: each regime and learned-rule key's :math:`f_{min}` is
    the largest over the ladder of the smallest per-(regimen, law) 5th percentile; the six
    favourable regimes and :math:`1\\{W_1 < 0\\}` fall below it on at most 0.01 of their draws
    at every count, and so does a neutral rule (a fair coin per row) on the regime laws."""
    follow = _table(pilot.FOLLOW)
    _, bounds = pilot.follow_table_bounds(follow)
    for (family, kind), bound in bounds.items():
        assert (
            follow.loc[(follow["family"] == family) & (follow["kind"] == kind), "bound"]
            .eq(bound)
            .all()
        )
        assert _keys().loc[(family, kind), "bound"] == pytest.approx(bound, abs=1e-12)
    regimes = follow.loc[follow["kind"].isin(pilot.REGIME_KINDS)]
    favourable = regimes.loc[regimes["regimen"].isin(pilot.FAVOURABLE)]
    assert set(favourable["regimen"]) == set(pilot.FAVOURABLE)
    assert (favourable["share_below"] <= pilot.FOLLOW_NOISE_BOUND).all()
    data = _table(pilot.DATA)
    neutral = data.loc[data["reading"] == "neutral"]
    cells = _table(pilot.CELLS)
    for family, kind in bounds:
        if kind not in pilot.REGIME_KINDS:
            continue
        laws_ = set(cells.loc[(cells["family"] == family) & (cells["kind"] == kind), "law"])
        rows = neutral.loc[
            neutral["law"].isin(laws_) & neutral["clusters"].isin(study.LADDERS[family])
        ]
        below = (rows["value"] < bounds[(family, kind)]).groupby(rows["clusters"]).mean()
        assert (below <= pilot.FOLLOW_NOISE_BOUND).all(), (family, kind, below)


def test_the_learned_rule_witness_bounds_the_learned_floors():
    """Test 13: the witness covers every learned-rule pilot cell, and each learned-rule kind's
    predicted floor is at least the smallest count from which every cell of its family passes
    (the declared consequence of a failed witness)."""
    witness = _table(pilot.WITNESS)
    cells = _table(pilot.CELLS)
    learned = cells.loc[cells["kind"] == "learned_rule_mean"]
    assert len(witness) == len(learned)
    # A lost fit leaves no row (8 of the 103,200 learned-rule draws).
    assert witness["draws"].between(0.98 * study.PILOT_REPLICATES, study.PILOT_REPLICATES).all()
    floors = pilot.witness_floors(witness)
    keys = _keys()
    for (family, kind), row in keys.iterrows():
        if kind in pilot.WITNESS_KINDS:
            assert row["predicted_floor"] >= floors[family]


def test_the_witness_fails_a_constant_or_lopsided_rule():
    """The witness's mutation control: a rule constant on a tenth of the draws, or one whose
    treated share sits at 0.9, fails it; a rule treating about half the rows passes."""

    def frame(shares: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "kind": "learned_rule_mean",
                "family": "tmle_in_sample",
                "fit": "tmle_in_sample_known",
                "law": "equal10_rule",
                "clusters": 10,
                "treated_share": shares,
                "zero_se": False,
            }
        )

    half = [0.4 + 0.2 * (i % 5) / 4 for i in range(400)]
    constant = [1.0 if i % 10 == 0 else s for i, s in enumerate(half)]
    lopsided = [0.9 + 0.04 * (i % 2) for i in range(400)]
    assert pilot.witness_table(frame(half))["passed"].all()
    assert not pilot.witness_table(frame(constant))["passed"].any()
    assert not pilot.witness_table(frame(lopsided))["passed"].any()


def test_the_primary_is_the_first_candidate_that_passes_at_its_size():
    """Plan 5.0: the declared primary count is the first candidate whose pilot predictive G1
    pass probability at 3,000 reaches 0.90."""
    assert _study_value("primary") == study.PRIMARY_CLUSTERS


def test_the_pilot_projects_the_property_run_inside_its_budget():
    """Plan 5.1: the pilot's per-draw CPU seconds of every key at R = 8,000 stay within the
    budget's tolerance."""
    hours = _study_value("property cpu hours")
    assert hours <= pilot.BUDGET_TOLERANCE * pilot.DECLARED_PROPERTY_CPU_HOURS
    timing = _table(pilot.TIMING)
    assert len(timing) == len(study.keys())


def test_the_shift_bounds_cover_the_measured_shift():
    """Plan 1.2: :math:`b_{shift}` is the smallest over the ladder of the 95th percentile of the
    realized ratio, above the dose laws' population ratio 0.5 / 1.446."""
    keys = _keys()
    shift = keys.loc[keys.index.get_level_values("kind").isin(pilot.SHIFT_KINDS), "bound"]
    population = 0.5 / float(study.laws.DOSE_SD)
    assert (shift > population).all()
    assert pilot.shift_bounds(_table(pilot.DATA)) == pytest.approx(shift.to_dict())


@pytest.mark.parametrize(
    ("hits", "lost", "reading"),
    [(372, 0, ""), (340, 0, "coverage"), (380, 8, "failure bound"), (380, 2, "")],
)
def test_a_pilot_cell_is_a_predicted_red_for_coverage_or_its_failure_bound(hits, lost, reading):
    """Plan 5.0: G1's Jeffreys 99% upper end below 0.90, or a posterior median lost share above
    the study's 0.01 bound."""
    row = SimpleNamespace(hits=hits, draws=400, lost=lost)
    assert pilot.predicted_red(row) == reading
    assert properties.FAILURE_BOUND == 0.01


def test_a_kind_is_licensed_per_estimate():
    """Plan 5.0 read per estimate: an estimate licenses clause 1 on a law when its largest
    pilot paired ratio there is at most 0.70; another estimate of the kind on the same law
    does not license it."""
    cells = pd.DataFrame(
        {
            "estimate_cell": [
                "tmle_in_sample_known-regime-ey_regime[treat]__equal10_share__j6",
                "tmle_in_sample_known-regime-ey_regime[treat]__equal10_share__j39",
                "tmle_in_sample_known-regime-ey_regime[w1 < 0]__equal10_share__j6",
                "tmle_in_sample_known-regime-ey_regime[w1 < 0]__equal10_share__j39",
            ],
            "family": "tmle_in_sample",
            "kind": "regime_mean",
            "law": "equal10_share",
            "paired_ratio": [0.55, 0.52, 0.95, 0.71],
        }
    )
    table = pilot.clause_one_table(cells)
    laws_ = pilot.clause_one_laws(table)
    assert laws_ == {("tmle_in_sample", "regime_mean"): (("equal10_share", "ey_regime[treat]"),)}
    assert pilot.size_types_missing(table) == {("tmle_in_sample", "regime_mean"): ()}
    unlicensed = table.assign(licensed=False)
    assert pilot.size_types_missing(unlicensed) == {("tmle_in_sample", "regime_mean"): ("equal",)}


def test_a_zero_standard_error_withholds_that_estimate_and_keeps_the_fit():
    """Design review B1: on pilot draw 8 of ``equal10_crd`` at 6 clusters every cluster's
    outcome mean is 0.5, so ``ey_obs`` is shown with a standard error of exactly 0. That
    estimate is withheld under :data:`study.ZERO_SE` in every arm; the fit's other estimates
    keep their shown rows (before the fix the fit raised and lost the draw everywhere)."""
    name, option, clusters = "equal10_crd", "plain", 6
    frame = study.draw(name, clusters, option, study.draw_seed(name, option, clusters, 8, "pilot"))
    rows = pd.DataFrame(
        study.fit_rows("tmle_in_sample_known", option, name, clusters, 8, frame, requested=1)
    )
    estimand = rows["cell"].str.split("__").str[0].str.split("-", n=2).str[2]
    zero = rows.loc[estimand == "ey_obs"]
    assert len(zero) and (zero["withheld"] == 1).all() and (zero["trigger"] == study.ZERO_SE).all()
    shown = rows.loc[(estimand == "ate") & (rows["role"] == "positive")]
    assert (shown["withheld"] == 0).all() and (shown["std_error"] > 0).all()


def test_the_audit_block_rebuilds_every_arm_row():
    """Design review point 4: the compact audit row (the estimate's fields, the positive arm's
    SE, degrees of freedom and trigger, and the IID control's SE) rebuilds every arm row of a
    fit exactly, including a zero-SE withheld estimate (``equal10_crd`` draw 8)."""
    name, option, clusters = "equal10_crd", "plain", 6
    frame = study.draw(name, clusters, option, study.draw_seed(name, option, clusters, 8, "pilot"))
    rows = pd.concat(
        [
            pd.DataFrame(study.fit_rows(fit, option, name, clusters, 8, frame, requested=400))
            for fit in ("tmle_in_sample_known", "tmle_stacked_estimated", "drtmle_known")
        ],
        ignore_index=True,
    )
    assert (rows["trigger"] == study.ZERO_SE).any()
    audit = study.audit_rows(rows, below=study.AUDIT_REPLICATES)
    rebuilt = study.rebuild_rows(audit)
    keys = ["cell", "replicate"]
    left = rows.drop(columns=["cpu_seconds"], errors="ignore").sort_values(keys, ignore_index=True)
    right = rebuilt[left.columns].sort_values(keys, ignore_index=True)
    pd.testing.assert_frame_equal(left, right, check_dtype=False)
    assert len(audit.columns) <= 16


def test_the_witness_fails_the_main_terms_learner_through_the_pipeline():
    """Design review point 5: on the committed mutation draws (two rule laws at 10 clusters,
    in-sample and stacked, through the study's fit and ``realized_arms``) every declared-learner
    cell passes the witness and every main-terms cell fails it."""
    frame = _table(pilot.MUTATION).assign(
        kind="learned_rule_mean", family="mutation", zero_se=False
    )
    table = pilot.witness_table(frame, by=("learner", "fit", "law", "clusters"))
    assert len(table) == 8
    assert (table["draws"] == study.MUTATION_REPLICATES).all()
    assert table.loc[table["learner"] == "declared", "passed"].all()
    assert not table.loc[table["learner"] == "main_terms", "passed"].any()


def test_a_draw_outside_the_drtmle_bounds_is_replaced_for_drtmle_only(monkeypatch):
    """Re-review finding 1: ``DRTMLE`` keeps the canonical bounds 0.01. Pilot draw 217 of
    ``equal10_share3`` at 15 clusters puts one row's exact propensity at 0.0082, which the
    package refuses; the ``DRTMLE`` fit reads the first replacement within the bounds, every
    other fit reads the draw itself, and the replacement is recorded."""
    from cleverly.exceptions import CapabilityError

    key = ("equal10_share3", "three_arm", 15)
    seed = study.draw_seed(key[0], key[1], key[2], 217, "pilot")
    frame = study.draw(key[0], key[2], key[1], seed)
    assert not study.within_positivity(frame)
    with pytest.raises(CapabilityError, match="outside the truncation bounds"):
        study.fit_rows("drtmle_known", key[1], key[0], key[2], 217, frame, requested=1)
    replaced, taken = study.positivity_frame(key, 217, "pilot", frame)
    assert taken == 1 and study.within_positivity(replaced)
    assert study.fit_rows("drtmle_known", key[1], key[0], key[2], 217, replaced, requested=1)

    seen: dict[str, bool] = {}

    def record(fit, option, name, clusters, replicate, read, *, requested):
        seen[fit] = study.within_positivity(read)
        return []

    original = study.draw_seed
    monkeypatch.setattr(
        study,
        "draw_seed",
        lambda name, option, clusters, replicate, stream: (
            seed if stream == "pilot" else original(name, option, clusters, 217, stream)
        ),
    )
    monkeypatch.setattr(study, "fit_rows", record)
    monkeypatch.setattr(study, "declared_estimands", lambda *args: frozenset())
    rows = study.key_rows(key, stream="pilot", replicates=1)
    assert seen.pop("drtmle_known") is True
    assert seen and not any(seen.values())
    assert rows.attrs["replaced"] == [
        {"law": key[0], "option": key[1], "clusters": key[2], "replicate": 0, "replacements": 1}
    ]


def test_a_key_resumes_from_its_completed_blocks(tmp_path, monkeypatch):
    """A key cut off mid-fit (a runner machine restart) resumes from its last completed block
    of replicates and reads the same rows, lost and replaced records as an uninterrupted run."""
    key = ("equal10_arms", "plain", 8)
    monkeypatch.setattr(study, "ROW_CHUNK", 3)
    whole = study.key_rows(key, stream="pilot", replicates=7)
    real = study.fit_rows

    def stop_at_five(fit, option, name, clusters, replicate, frame, *, requested):
        if replicate == 5:
            raise KeyboardInterrupt
        return real(fit, option, name, clusters, replicate, frame, requested=requested)

    monkeypatch.setattr(study, "fit_rows", stop_at_five)
    with pytest.raises(KeyboardInterrupt):
        study.key_rows(key, stream="pilot", replicates=7, checkpoint=tmp_path)
    assert sorted(p.name for p in tmp_path.glob("*.parquet")) == ["chunk-000000.parquet"]
    calls: list[int] = []

    def count(fit, option, name, clusters, replicate, frame, *, requested):
        calls.append(replicate)
        return real(fit, option, name, clusters, replicate, frame, requested=requested)

    monkeypatch.setattr(study, "fit_rows", count)
    resumed = study.key_rows(key, stream="pilot", replicates=7, checkpoint=tmp_path)
    assert min(calls) == 3
    columns = [c for c in whole.columns if c != "cpu_seconds"]
    pd.testing.assert_frame_equal(
        resumed[columns].reset_index(drop=True),
        whole[columns].reset_index(drop=True),
        check_dtype=False,
    )
    assert resumed.attrs["lost"] == whole.attrs["lost"]
    assert resumed.attrs["replaced"] == whole.attrs["replaced"]
    calls.clear()
    again = study.key_rows(key, stream="pilot", replicates=7, checkpoint=tmp_path)
    assert calls == [] and len(again) == len(whole)
