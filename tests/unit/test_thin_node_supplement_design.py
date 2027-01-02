"""The design of ``thin-node-supplement``: its truths, its arms, its gates and its size.

Each gate is shown a cell that passes and one that fails for the reason the gate names.  The study
itself is not run here.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly.exceptions import DataError
from cleverly.longitudinal import estimator as estimator_module
from tests.canonical import property_smoke
from tests.studies import canonical_thin_node_supplement as declared
from tests.studies import few_cluster_moments
from tests.studies import thin_node_supplement as study
from tests.studies import thin_node_supplement_pilot as pilot
from tests.studies import thin_node_supplement_properties as properties
from tests.studies.evidence.manifest import read_rows
from tests.unit.test_study_provenance import _required_from

GATED = [name for name, cell in study.CELLS.items() if cell.role == "gated"]


# ------------------------------------------------------------------------------ the law


@pytest.mark.parametrize("name", list(study.CELLS))
def test_the_truths_are_the_weighted_means_of_the_observed_law(name: str) -> None:
    """The weights are the plan over the known treatment, retention and switching chances."""
    cell = study.CELLS[name]
    n = 400_000
    frame = study.draw(cell, np.random.default_rng(29), n)
    w = frame["W"].to_numpy() == 1
    treated = np.where(w, *cell.treated)
    share = np.ones(n) if cell.share is None else np.where(w, *cell.share)
    arm = frame["A1"].to_numpy()
    weight = np.where(arm == 1, share / treated, (1.0 - share) / (1.0 - treated))
    total = np.zeros(n)
    for k in study.HORIZONS:
        if k > 1:
            kept = (frame[f"A{k}"] == frame["A1"]).to_numpy()
            weight = weight * kept / (1.0 - study.SWITCH)
        weight = weight * (frame[f"C{k}"] == 1).to_numpy() / (1.0 - study.DROPOUT)
        total = total + weight * (frame[f"Y{k}"] == 1).to_numpy()
        error = total.std() / math.sqrt(n)
        assert abs(total.mean() - study.truth(cell, k)) < 4.0 * error, k


def test_a_plan_of_one_hazard_has_the_risk_of_a_geometric_time() -> None:
    cell = study.CELLS["rare"]
    want = 0.2 * (1.0 - 0.6**3) + 0.8 * (1.0 - 0.9**3)
    assert study.truth(cell, 3) == pytest.approx(want, rel=1e-12)


# ------------------------------------------------------------------------------ the arms


@pytest.mark.parametrize("name", ["rare", "unequal", "swapped", "static_late"])
def test_the_arms_are_read_off_the_shipped_fit(name: str) -> None:
    """The rebuilt binomial part is the one that the fit's own rule for unseen histories reads."""
    cell, flagged = study.CELLS[name], 0
    for index in range(6):
        frame = study.draw(cell, np.random.default_rng(study.seed_of("design", name, index)))
        result = study.fit(cell, frame)
        for horizon in study.HORIZONS:
            estimate = result.estimates[study.level_name(horizon)]
            if estimate.node is None or not estimate.supplies_inference:
                continue
            level = result.fits[f"stay @ t={horizon}"]
            binomial, units = study.added_variance(cell, frame, level, "binomial")
            rule, _ = study.added_variance(cell, frame, level, "rule")
            assert binomial == pytest.approx(estimate.node.decision_variance, rel=1e-9)
            assert rule == pytest.approx(estimate.node.node_variance, rel=1e-9)
            flagged += units > 0
            if horizon == cell.horizon:
                for arm in cell.extra:
                    assert study.added_variance(cell, frame, level, arm)[0] <= rule * (1 + 1e-9)
    assert flagged > 0


def test_constant_draws_keep_each_arms_width(monkeypatch: pytest.MonkeyPatch) -> None:
    cell = study.CELLS["unequal"]
    records = []
    for index in (0, 1, 2):
        frame = study.draw(cell, np.random.default_rng(study.seed_of("design", cell.name, index)))
        normal = study.key_records(cell, frame)
        # Remove proof for a flat level while leaving the variance itself intact.
        with monkeypatch.context() as patch:
            patch.setattr(estimator_module, "_covered_levels", lambda *_: False)
            hidden = study.key_records(cell, frame)
        for row, paid in zip(hidden, normal, strict=True):
            if row["horizon"] == cell.horizon:
                assert not paid["withheld"]
                assert row["std_error"] == paid["std_error"]
                if index != 1:
                    assert row["withheld"] and not row["covered"]
                records.append(dict(row, replicate=index))
    rows = pd.DataFrame(records)
    widths = {arm: study.read_gate(cell, "width", arm, rows) for arm in rows["arm"].unique()}
    assert all(gate.draws == 3 for gate in widths.values())
    pilot_rows = pilot.table(rows, draws=3)
    assert pilot_rows["constant"].eq(2).all()
    assert pilot_rows["lost"].eq(0).all() and pilot_rows["shown"].eq(1).all()
    assert 0 < widths["binomial"].observed < widths["oracle"].observed < widths["rule"].observed
    held = rows.loc[rows["withheld"] == 1].pivot(
        index="replicate", columns="arm", values="std_error"
    )
    np.testing.assert_allclose(held["one_cut"], held["binomial"])
    assert (held["binomial"] < held["oracle"]).all()
    assert (held["oracle"] < held["rule"]).all()


def test_constant_primary_draws_miss_without_spending_the_failure_bound() -> None:
    line = pilot.lines(pd.read_csv(pilot.TABLE), study.PRIMARY.name)["rule"].copy()
    line["constant"] = 0.02 * line["draws"]
    line["shown"] = line["draws"] - line["constant"]
    line["covered"] = 0.95 * line["draws"]
    chance = pilot.primary_probability(
        line, declared.PRIMARY_REPLICATES, declared.STUDY.margins, 0.01, studies=1000
    )
    assert chance > 0.9


def test_a_key_writes_every_arm_and_the_gates_read_them_back() -> None:
    key = next(key for key in properties.payloads(budget=1) if key[0] == "swapped")
    frame = properties._draw(key)
    rows = properties._fit_key(key, frame)
    assert [f"{row['property']}/{row['cell']}" for row in rows] == properties._cells_of(key)
    want = pd.DataFrame(study.key_records(study.CELLS["swapped"], frame))
    got = properties.fit_records(pd.DataFrame(rows))
    pd.testing.assert_frame_equal(got[list(want.columns)], want, check_dtype=False)
    shown = got.loc[got["withheld"] == 0]
    # The logit interval of the row is the shipped one, so its coverage is the row's own.
    inside = (shown["estimate"] - shown["truth"]).abs() <= study.Z * shown["std_error"]
    assert (inside.astype(int) == shown["covered"]).all()


def test_a_report_that_skips_the_rule_for_unseen_histories_turns_the_status_red(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rule withholds two horizons of this draw, and the reading does not ask the estimate."""
    cell = study.CELLS["rare"]
    frame = study.draw(cell, np.random.default_rng(150))

    def read() -> tuple[int, bool]:
        rows = pd.DataFrame(study.key_records(cell, frame)).assign(replicate=0)
        withheld = rows.loc[rows["arm"] == "rule", "unseen_status"].sum()
        return int(withheld), study.read_gate(cell, "status", "rule", rows).passed

    assert read() == (2, True)
    monkeypatch.setattr(estimator_module, "_judge_unseen_means", lambda *args, **kwargs: args[1])
    assert read() == (0, False)


def test_the_oracle_arm_reads_the_hazards_of_the_law() -> None:
    """An untreated cell has the hazard .1, and a treated one that of its ``W`` and visit."""
    cell = study.CELLS["static_late"]
    frame = pd.DataFrame({"W": [1.0, 0.0, 1.0, 0.0], "A2": [1.0, 1.0, 0.0, 0.0]})
    np.testing.assert_array_equal(study.true_hazard(cell, frame, 2), [0.0, 0.4, 0.1, 0.1])


def test_the_treatment_model_without_w_does_not_read_it() -> None:
    x = np.column_stack([np.arange(40) % 2, np.arange(40) % 5])
    y = (np.arange(40) % 2 == 0).astype(int)
    model = study.WithoutW(C=1e6).fit(x, y)
    other = x.copy()
    other[:, 0] = 1 - other[:, 0]
    np.testing.assert_array_equal(model.predict_proba(x), model.predict_proba(other))


# ------------------------------------------------------------------------------ the gates

#: Coverage on flagged samples of the arms of a cell that behaves.
GOOD: dict[str, float] = {
    "rule": 0.96,
    "binomial": 0.7,
    "one_cut": 0.7,
    "share_cuts": 0.0,
    "oracle": 0.95,
}


def _rows(name: str, draws: int = 2_400, **given: Any) -> pd.DataFrame:
    """Rows of a cell, half of them flagged, in which each arm covers as declared."""
    cell = study.CELLS[name]
    flagged = np.arange(draws) < draws * given.get("flagged", 0.5)
    rank = np.arange(draws) / max(int(flagged.sum()), 1)
    noise = np.random.default_rng(7).normal(size=draws)
    frames = []
    for horizon in study.HORIZONS:
        for arm in cell.arms(horizon):
            covered = np.where(flagged, rank < given.get(arm, GOOD[arm]), True)
            frames.append(
                pd.DataFrame(
                    {
                        "cell": name,
                        "horizon": horizon,
                        "arm": arm,
                        "replicate": np.arange(draws),
                        "truth": 0.0,
                        "estimate": noise,
                        "std_error": given.get("width", 1.2),
                        "covered": covered.astype(int),
                        "withheld": 0,
                        "flagged": flagged.astype(int),
                        "units": np.where(flagged, 5, 0),
                        "supported": 1,
                        "unseen_status": 0,
                        "status_moved": 0,
                        "status_open": 0,
                        "status": "influence_curve",
                        "risk": 0.5,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def _verdicts(name: str, **given: Any) -> dict[tuple[str, str], str]:
    table = study.gate_table(_rows(name, **given))
    return dict(zip(zip(table["gate"], table["arm"], strict=True), table["verdict"], strict=True))


@pytest.mark.parametrize("name", GATED)
def test_every_gate_passes_on_a_cell_that_behaves(name: str) -> None:
    verdicts = _verdicts(name)
    assert set(verdicts) == set(study.gates_of(study.CELLS[name]))
    assert set(verdicts.values()) == {"pass"}


@pytest.mark.parametrize(
    ("name", "change", "gate"),
    [
        ("rare", {"rule": 0.90}, ("coverage", "rule")),
        ("rare", {"binomial": 0.96}, ("gain", "binomial")),
        ("rare", {"binomial": 0.89}, ("control", "binomial")),
        ("rare", {"width": 2.0}, ("width", "rule")),
        ("unequal", {"one_cut": 0.89}, ("control", "one_cut")),
        ("swapped", {"share_cuts": 0.96}, ("control", "share_cuts")),
        ("light", {"flagged": 0.0}, ("coverage", "rule")),
    ],
)
def test_each_gate_turns_red_for_the_reason_it_names(
    name: str, change: dict[str, float], gate: tuple[str, str]
) -> None:
    assert _verdicts(name, **change)[gate] == "red"


def test_one_moved_status_at_any_horizon_is_red() -> None:
    rows = _rows("light")
    first = rows.index[(rows["horizon"] == 1) & (rows["arm"] == "rule")][0]
    rows.loc[first, "status_moved"] = 1
    table = study.gate_table(rows).set_index("gate")
    assert table["verdict"].to_dict() == {"coverage": "pass", "status": "red"}


def test_the_gates_read_flagged_samples_that_show_an_interval() -> None:
    """Misses of other samples, and withheld samples, change neither coverage nor control."""
    rows = _rows("rare")
    want = study.gate_table(rows).set_index(["gate", "arm"])["value"]
    rows.loc[rows["flagged"] == 0, "covered"] = 0
    extra = rows.loc[rows["replicate"] < 100].assign(withheld=1, covered=0, std_error=np.nan)
    extra["replicate"] += 10_000
    got = study.gate_table(pd.concat([rows, extra])).set_index(["gate", "arm"])["value"]
    pd.testing.assert_series_equal(got, want)


def test_the_upper_end_of_the_width_is_that_of_the_moments() -> None:
    rng = np.random.default_rng(3)
    error = rng.standard_t(8, size=900)
    std_error = 1.2 * np.exp(0.3 * rng.normal(size=900) - 0.05 * error)
    sums = {"np": 900.0}
    sums |= {f"pe{power}": float(np.sum(error**power)) for power in (1, 2, 3, 4)}
    sums |= {f"ps{power}": float(np.sum(std_error**power)) for power in (1, 2)}
    sums |= {f"pse{power}": float(np.sum(std_error * error**power)) for power in (1, 2)}
    want = few_cluster_moments.se_ratio(sums, study.LEVEL)
    ratio, upper = study.width_upper(error, std_error)
    assert ratio == pytest.approx(want.ratio, rel=1e-9)
    assert upper == pytest.approx(want.high, rel=1e-3)


def test_the_gain_is_read_by_the_exact_test_of_the_discordant_pairs() -> None:
    cell = study.CELLS["rare"]
    read = study.read_gate(cell, "gain", "binomial", _rows("rare", 100, rule=0.96, binomial=0.8))
    assert read.observed == pytest.approx(8 / 50)
    assert read.value == pytest.approx(0.5**8)
    assert read.passed
    # Seven gains are no longer enough once a lost draw counts against them.
    few = _rows("rare", 100, rule=0.96, binomial=0.82)
    assert study.read_gate(cell, "gain", "binomial", few, lost=1).value == pytest.approx(9 / 256)
    assert not study.read_gate(cell, "gain", "binomial", few, lost=1).passed


def test_the_statuses_of_a_cell_add_up() -> None:
    rows = _rows("light", 100)
    first = (rows["replicate"] < 10) & (rows["horizon"] == 3)
    rows.loc[first, ["withheld", "status"]] = 1, "unseen_history_plugin"
    table = study.status_table(rows).set_index(["horizon", "status"])["share"]
    assert table[3, "unseen_history_plugin"] == pytest.approx(0.1)
    assert table.groupby("horizon").sum().to_list() == pytest.approx([1.0, 1.0, 1.0])


# ------------------------------------------------------------------------------ the size


def test_the_committed_pilot_gives_every_gate_room() -> None:
    """With the pilot's own error, all gates and the primary pass together nine times in ten.

    A lost fit counts against every gate, and against the share of lost fits that the run allows.
    """
    table = pd.read_csv(pilot.TABLE)
    assert set(table["stream"]) == {pilot.STREAM}
    assert set(table["cell"]) == set(study.CELLS)
    assert (table["draws"] == pilot.DRAWS).all()
    chance = pilot.primary_probability(
        pilot.lines(table, study.PRIMARY.name)["rule"],
        declared.PRIMARY_REPLICATES,
        declared.STUDY.margins,
        declared.STUDY.failure_bound["cleverly"],
    )
    for name in GATED:
        chance *= pilot.pass_probability(
            pilot.lines(table, name), study.CELLS[name], failure_bound=properties.FAILURE_BOUND
        )["all"]
    assert chance >= 0.90


def test_the_sizing_counts_a_lost_fit_against_every_gate() -> None:
    """The predictive study at a pilot with many losses fails where one without them passes."""
    table = pd.read_csv(pilot.TABLE)
    cell = study.CELLS["rare"]
    lines = pilot.lines(table, cell.name)
    clean = {arm: line.copy() for arm, line in lines.items()}
    lossy = {arm: line.copy() for arm, line in lines.items()}
    for line in clean.values():
        line["lost"] = 0
    for line in lossy.values():
        line["lost"] = 0.05 * line["draws"]
    # The allowance is out of the way, so that only the gates can fail.
    before = pilot.pass_probability(clean, cell, failure_bound=1.0, studies=2_000)
    after = pilot.pass_probability(lossy, cell, failure_bound=1.0, studies=2_000)
    assert before["coverage rule"] > 0.95 > 0.5 > after["coverage rule"]


# ------------------------------------------------------------------------ the declaration


def test_the_record_lists_every_module_the_run_imports() -> None:
    record = declared.STUDY
    required = _required_from(record.runner_module, record.properties_module)
    assert required <= set(record.modules), sorted(required - set(record.modules))


def test_the_run_fits_every_declared_draw_once_whatever_the_shards() -> None:
    whole = properties.payloads()
    assert len(whole) == len(set(whole)) == sum(cell.replicates for cell in study.CELLS.values())
    for total in (1, 2, 5):
        parts = [properties.shard_payloads((i, total)) for i in range(1, total + 1)]
        assert sorted(key for part in parts for key in part) == sorted(whole)
    with pytest.raises(ValueError, match="shard"):
        properties.shard_payloads((0, 2))


def test_the_run_the_smoke_and_the_pilot_draw_apart() -> None:
    assert {key[3] for key in properties.payloads()} == {declared.STREAM}
    assert {key[3] for key in properties.payloads(budget=2)} == {declared.SMOKE_STREAM}
    streams = (declared.STREAM, declared.SMOKE_STREAM, pilot.STREAM)
    assert len({study.seed_of(stream, "rare", 0) for stream in streams}) == 3


def test_every_gate_belongs_to_a_cell_that_the_accounting_reads() -> None:
    roles = {cell.cell: cell.role for cell in properties.declared_cells()}
    assert set(roles) == set(declared.PROPERTY_CELLS[declared.FAMILY])
    carried = {(name, gate) for name in roles for gate in properties.gates_of(name)}
    want = {
        (declared.cell_name(name, cell.horizon, arm), gate)
        for name, cell in study.CELLS.items()
        for gate, arm in study.gates_of(cell)
    }
    assert carried == want
    assert {name for name, role in roles.items() if role != "diagnostic"} == {n for n, _ in want}


@pytest.mark.parametrize(("lost", "red"), [(0, False), (9, False), (11, True)])
def test_a_lost_draw_is_read_at_its_worst(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lost: int, red: bool
) -> None:
    """The driver's own property step: 1 lost draw in 100 is allowed, and no more."""
    draws = 1_000
    given = _rows("rare_high", draws)
    records = {index: frame.to_dict("records") for index, frame in given.groupby("replicate")}

    def key_records(cell: Any, frame: pd.DataFrame) -> list[dict[str, Any]]:
        index = int(frame["index"].iloc[0])
        if index >= draws - lost:
            raise DataError("nobody is treated")
        return records[index]

    monkeypatch.setattr(study, "key_records", key_records)
    monkeypatch.setattr(
        properties, "_draw", lambda key: pd.DataFrame({"index": [key[1]], "W": [0.0]})
    )

    def generate(*, n_jobs: int, budget: int | None = None) -> pd.DataFrame:
        return properties._fit([("rare_high", i, draws, "design") for i in range(draws)], n_jobs)

    monkeypatch.setattr(properties, "generate_property_rows", generate)
    summary, files = property_smoke.run(
        properties, declared.STUDY, generate=generate, output=tmp_path
    )
    passed = dict(zip(summary["cell"], summary["passed"].astype(bool), strict=True))
    assert passed["rare_high__t3__rule"] is not red
    assert bool(files) == (lost > 0)


def test_a_loss_can_turn_a_gate_near_its_line() -> None:
    cell = study.CELLS["rare"]
    rows = _rows("rare", rule=0.923)
    assert study.read_gate(cell, "coverage", "rule", rows).passed
    assert not study.read_gate(cell, "coverage", "rule", rows, lost=12).passed
    rows = _rows("rare", binomial=0.876)
    assert study.read_gate(cell, "control", "binomial", rows).passed
    assert not study.read_gate(cell, "control", "binomial", rows, lost=12).passed


@pytest.mark.parametrize("replicate", [0, 1])
def test_the_primary_row_is_the_shipped_interval_of_the_primary_cell(replicate: int) -> None:
    frame, truth = declared.draw_from_seed(declared.PRIMARY_SCENARIO, study.N, 721337)
    treated = (frame.A1 == 1) & (frame.A2 == 1) & (frame.A3 == 1) & (frame.C3 == 1)
    assert treated.any()
    frame.loc[treated, "Y3"] = 1 - replicate
    (row,) = declared.cleverly_rows(frame, truth, declared.PRIMARY_SCENARIO, replicate)
    assert row["truth"] == study.truth(study.PRIMARY, study.PRIMARY.horizon)
    estimate = study.fit(study.PRIMARY, frame).estimates[declared.PRIMARY_ESTIMAND]
    assert row["estimate"] == estimate.psi
    assert row["std_error"] == estimate.plugin_std_error
    if replicate == 0:
        assert estimate.inference == "constant_node_plugin"
        assert np.isnan(row["ci_lower"]) and np.isnan(row["ci_upper"])
        assert row["covered"] == 0 and row["withheld"] == 1
    else:
        assert (row["ci_lower"], row["ci_upper"]) == estimate.ci
        assert row["ci_lower"] < row["estimate"] < row["ci_upper"]
    assert abs(row["estimate"] - row["truth"]) < 5.0 * row["std_error"]
    assert row["initial_estimate"] != row["estimate"]


# -------------------------------------------------------------------- the committed run


def test_every_committed_truth_is_the_laws_own() -> None:
    rows = read_rows(declared.STUDY.artifact("property-replicates.parquet"))
    published = rows.groupby("cell")["truth"].agg(["min", "max"])
    assert set(published.index) == set(declared.PROPERTY_CELLS[declared.FAMILY])
    for name, row in published.iterrows():
        cell, horizon, _ = str(name).split("__")
        assert row["min"] == row["max"], name
        risk = study.truth(study.CELLS[cell], int(horizon[1:]))
        assert row["min"] == pytest.approx(math.log(risk / (1.0 - risk)), rel=1e-12), name
