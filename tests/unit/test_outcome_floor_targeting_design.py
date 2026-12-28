"""The declaration of ``outcome-floor-targeting`` (X337).

The cells, sizes and limits are the declared ones; the committed size pilot gives the whole study the
power it states; each gate fails on a deliberately broken input; the laws have the truths they
claim; and each control is the fit it names.
"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly.exceptions import DataError
from cleverly.utils import bounds
from tests.canonical import property_differential
from tests.canonical.outcome_floor_targeting import regenerate
from tests.studies import canonical_mtp_policy_variance as policy_variance
from tests.studies import mtp_policy_variance_properties as policy_properties
from tests.studies import outcome_floor_targeting as study
from tests.studies import outcome_floor_targeting_law as laws
from tests.studies import outcome_floor_targeting_pilot as pilot
from tests.studies import outcome_floor_targeting_properties as properties
from tests.studies.evidence import replication
from tests.studies.evidence.inference import Interval
from tests.studies.evidence.manifest import read_rows
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.unit.test_study_provenance import _required_from

pytestmark = pytest.mark.xdist_group("outcome_floor_targeting_design")

TREES = [name for name, cell in study.CELLS.items() if cell.kind == "stability"]


def _sample(name: str, replicate: int = 0) -> pd.DataFrame:
    cell = study.CELLS[name]
    return cell.law.draw(cell.n, study.sample_rng(name, replicate, study.SMOKE_SEED))


# ---- the declaration -----------------------------------------------------------------------------


def test_the_cells_sizes_and_limits_are_the_declared_ones() -> None:
    assert {name: (cell.kind, cell.n, cell.kept) for name, cell in study.CELLS.items()} == {
        "cost": ("bias", 5_000, 4_000),
        "cost_fitted": ("calibration", 20_000, 12_800),
        "rare": ("bias", 20_000, 4_000),
        "hazard": ("bias", 20_000, 4_000),
        "hazard_fitted": ("calibration", 20_000, 6_400),
        "tree_1000": ("stability", 1_000, 3_000),
        "tree_2000": ("stability", 2_000, 3_000),
        "tree_4000": ("stability", 4_000, 3_000),
        "tree_early": ("stability", 12_000, 3_000),
        "tree_onestep": ("stability", 8_000, 3_000),
        "tree_causes": ("stability", 6_000, 3_000),
        "cost_visits": ("bias", 5_000, 4_000),
        "msm_arm": ("bias", 50_000, 4_000),
        "near_4000": ("spread", 4_000, 2_000),
        "near_20000": ("spread", 20_000, 2_000),
        "near_fixed": ("bias", 100_000, 9_000),
        "pricing_2": ("policy", 5_000, 3_600),
        "pricing_5": ("policy", 5_000, 6_000),
        "visits_tree": ("reported", 4_000, 1_000),
        "visits_near": ("reported", 4_000, 1_000),
        "visits_fixed": ("reported", 20_000, 1_000),
    }
    arms, risks = ("ey1", "ey0", "ate"), study._RISKS
    causes = tuple(
        f"{label}_{cause}_t3" for label in ("sep", "a0") for cause in ("death", "relapse")
    )
    gated = {name: cell.gated for name, cell in study.CELLS.items() if cell.gated}
    assert gated == {
        **dict.fromkeys(("cost", "cost_fitted", "rare", "cost_visits"), arms),
        **dict.fromkeys(("hazard", "hazard_fitted"), risks),
        **dict.fromkeys(("tree_1000", "tree_2000", "tree_4000"), ("fit", "ey1_t6", "ey0_t6")),
        **dict.fromkeys(("tree_early", "tree_onestep"), ("fit", "ey1_t4", "ey0_t4")),
        "tree_causes": ("fit", *causes),
        "msm_arm": ("intercept",),
        **dict.fromkeys(("near_4000", "near_20000"), ("ey0",)),
        "near_fixed": ("ate",),
        **dict.fromkeys(("pricing_2", "pricing_5"), ("ey", "ate")),
    }
    controls = {name: dict(cell.controls) for name, cell in study.CELLS.items() if cell.controls}
    assert controls == {
        "cost": {"fixed": ("ey0", "ate")},
        "rare": {"fixed": ("ey1", "ate")},
        "hazard": {"fixed": ("ey0_t6",)},
        **{name: {"start": ("ey0_t6",)} for name in ("tree_1000", "tree_2000", "tree_4000")},
        **{name: {"start": ("ey0_t4",)} for name in ("tree_early", "tree_onestep")},
        "tree_causes": {"start": ("a0_relapse_t3",)},
        "cost_visits": {"fixed": ("ey0",)},
        **{name: {"tiny": ("ey0",)} for name in ("near_4000", "near_20000")},
        "near_fixed": {"no_residual": ("ate",)},
        "pricing_2": {"narrow": ("ey", "ate")},
        "pricing_5": dict.fromkeys(("narrow", "wald", "wide"), ("ey", "ate")),
    }
    assert (study.CELLS["near_4000"].limit, study.CELLS["near_20000"].limit) == (1.10, 1.25)
    assert (study.BIAS_BAND, study.MEAN_BAND) == ((-0.15, 0.15), (-0.35, 0.35))
    assert (study.RUNAWAY_LIMIT, study.CONVERGED_RUNAWAY_LIMIT) == (0.01, 0.005)
    assert (study.CONVERGED_SLACK, study.SPREAD_BIAS_BAND) == (-0.05, (-0.25, 0.25))
    margins = study.STUDY.margins
    assert margins.calibration_se_ratio == study.SE_RATIO_BAND
    assert margins.calibration_coverage == study.COVERAGE_BAND


def test_the_rule_is_the_frozen_one() -> None:
    assert study.frozen_rule() == {"cap": pytest.approx(5e-4, abs=1e-15), "loss_slack": 1e-3}


def test_the_pricing_cells_have_the_gates_of_their_own_study() -> None:
    own = policy_properties
    assert study.POLICY_RATIO_BAND == (own.CLAUSE_FLOOR, own.CLAUSE_CEILING)
    assert study.STUDY.margins.coverage_floor == study.POLICY_COVERAGE
    assert study.POLICY_BIAS_BAND[1] == study.STUDY.margins.standardized_bias
    assert study.NOMINAL == own.WALD_CONTROL_CEILING
    assert study.POLICY_COVERAGE == own.FLOOR_CONTROL_CEILING
    assert study.FACTORS == {"narrow": own.COVERAGE_FLOOR_FACTOR, "wide": own.INFLATED_SE_FACTOR}
    for name, label in (("pricing_2", "pricing_ltmle_tau2"), ("pricing_5", "pricing_ltmle_tau5")):
        cell = study.CELLS[name]
        assert cell.kept == own.REPLICATES[label]
        assert ("wald" in cell.controls) == (label in own.WALD_CONTROL_SETS)


def test_the_roles_follow_the_gates() -> None:
    roles = {cell.cell: cell.role for cell in properties.declared_cells()}
    assert tuple(roles) == study.PROPERTY_CELLS[study.FAMILY]
    for name, role in roles.items():
        cell, target, reading = study.split_name(name)
        if reading == study.AUTO:
            assert role == ("positive" if target in cell.gated else "diagnostic")
        else:
            own = target in cell.controls.get(reading, ())
            assert role == ("control" if own else "diagnostic")


def test_a_smoke_and_the_pilot_never_draw_a_declared_sample() -> None:
    whole, smoke = properties.payloads(), properties.payloads(2)
    assert len(whole) == len(set(whole)) == sum(cell.kept for cell in study.CELLS.values())
    assert {key[3] for key in whole} == {study.PROPERTY_SEED}
    assert {key[3] for key in smoke} == {study.SMOKE_SEED}
    assert len({cell.code for cell in study.CELLS.values()}) == len(study.CELLS) == 21
    roots = (study.SEED, study.RESAMPLING_SEED, study.PROPERTY_SEED, study.SMOKE_SEED)
    assert (*roots, study.PILOT_SEED) == tuple(range(2026122501, 2026122506))
    assert set(pilot.SAMPLES) == set(study.CELLS)


def test_the_shards_cover_the_run_and_merge_to_its_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parts = [study.shard_keys(5, (index, 2)) for index in (1, 2)]
    assert sorted(parts[0] + parts[1]) == sorted(study.shard_keys(5)) and len(parts[0]) == 3
    chosen = [key for key in properties.payloads(3) if key[0] in ("cost", "tree_1000")]
    monkeypatch.setattr(properties, "payloads", lambda budget=None: chosen)
    merged, held = tmp_path / "merged", []
    for index in (1, 2):
        with replication.checkpoints(tmp_path / str(index)):
            regenerate.RUN._property_shard((index, 2), 1)
        own = properties.shard_checkpoints((index, 2))
        held += own
        for path in own:
            (merged / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp_path / str(index) / path, merged / path)
    assert len(held) == len(chosen) == 6
    assert set(held) == set(properties.shard_checkpoints(None))

    def rows(root: Path) -> pd.DataFrame:
        with (
            replication.checkpoints(root),
            replication.recording(study.STUDY.implementation, witness=properties.PROPERTY_WITNESS),
        ):
            return properties._rows(chosen, 1)

    capsys.readouterr()
    joined = rows(merged)
    assert "/properties: reusing 6 checkpointed replicates" in capsys.readouterr().out
    pd.testing.assert_frame_equal(joined, rows(tmp_path / "whole"))


def test_the_record_lists_every_module_the_run_imports() -> None:
    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required == set(study.STUDY.modules)


# ---- the size pilot ------------------------------------------------------------------------------


def _gate_row(gate: str, value: float, half: float, limits: tuple[float, float]) -> dict[str, Any]:
    return {
        "gate": gate, "value": value, "ci_lower": value - half, "ci_upper": value + half,
        "limit_low": limits[0], "limit_high": limits[1],
    }  # fmt: skip


def test_the_chance_of_a_pass_is_the_one_the_plan_states() -> None:
    half = 2.5758 / np.sqrt(1_000)
    for bias, power, slack in ((-0.05, 0.9999, 1e-4), (0.08, 0.97, 5e-3), (0.0, 1.0, 1e-6)):
        row = _gate_row("bias", bias, half, study.BIAS_BAND)
        assert pilot.pass_probability(row, 1_000, 4_000) == pytest.approx(power, abs=slack)
    # At most 17 runaways of 3,000 pass, and at most 6 that report convergence.
    nan = float("nan")
    limits = {"runaway": study.RUNAWAY_LIMIT, "converged_runaway": study.CONVERGED_RUNAWAY_LIMIT}
    for gate, most in (("runaway", 17), ("converged_runaway", 6)):
        for count in (most, most + 1):
            hits = (np.arange(3_000) < count).astype(int)
            read = study._rate_gate("x", gate, hits, (nan, limits[gate]), 0.98)
            assert read.passed == (count == most)
        assert (
            pilot.pass_probability(_gate_row(gate, 0.0, 0.0, (nan, limits[gate])), 300, 3_000)
            > 0.99
        )
    # A control must fail wholly outside its limits, so a small one is not certain to.
    row = _gate_row("bias_control", 0.545, half, study.BIAS_BAND)
    assert pilot.pass_probability(row, 1_000, 6_000) > 0.999
    row = _gate_row("bias_control", 0.2, half, study.BIAS_BAND)
    assert pilot.pass_probability(row, 1_000, 100) < 0.1
    # A statistic that is not finite never passes.
    assert pilot.pass_probability(_gate_row("bias", nan, nan, study.BIAS_BAND), 1_000, 4_000) == 0.0


def test_the_committed_pilot_confirms_the_declared_sizes() -> None:
    """Before the pilot the guard refuses the run, and after it every size must hold."""
    problem = pilot.undeclared_sizes()
    if not pilot.PILOT_ROWS.exists():
        assert problem is not None and "provisional" in problem
        with pytest.raises(SystemExit, match="provisional"):
            regenerate.refuse_undeclared([])
        return
    assert problem is None
    rows = pilot.committed()
    held = rows.groupby(rows["cell"].str.split("__").str[0])["replicate"].nunique()
    assert held.to_dict() == dict(pilot.SAMPLES)


def _pilot_rows(monkeypatch: pytest.MonkeyPatch, path: Path) -> pd.DataFrame:
    """A pilot whose rows are calibrated, as :func:`_rows` draws them, with a cost of one second."""
    frames = []
    for cell in study.CELLS.values():
        own = _rows(cell, count=pilot.SAMPLES[cell.name])
        frames.append(own.drop(columns=["truth"]))
    rows = pd.concat(frames, ignore_index=True)
    slow = rows["cell"].str.startswith("hazard__") & rows["cell"].str.endswith("__fixed")
    rows = rows.loc[~(slow & (rows["replicate"] >= 30))].assign(seconds=1.0, error="")
    designs = {name: pilot.cell_design(cell) for name, cell in study.CELLS.items()}
    rows["design"] = rows["cell"].str.split("__").str[0].map(designs)
    rows.to_csv(path, index=False)
    monkeypatch.setattr(pilot, "PILOT_ROWS", path)
    return rows


def test_the_guard_reads_the_pilot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, few_bootstraps: None
) -> None:
    path = tmp_path / "pilot.csv"
    rows = _pilot_rows(monkeypatch, path)
    assert pilot.undeclared_sizes() is None
    cost = pilot.cost_table(pilot.committed()).set_index("cell")["hours"]
    assert cost["rare"] == pytest.approx(4_000 / 3_600) and cost["primary phase"] < 1.0

    def problem(change: Any) -> str:
        broken = rows.copy()
        change(broken)
        broken.to_csv(path, index=False)
        return pilot.undeclared_sizes() or ""

    def capped(frame: pd.DataFrame) -> None:
        frame.loc[frame["cell"].str.startswith("tree_early__"), "lower"] = 0.0005

    def biased(frame: pd.DataFrame) -> None:
        own = frame["cell"] == "rare__ey1__auto"
        frame.loc[own, "estimate"] += 0.14 * frame.loc[own, "estimate"].std()

    def memorizing(frame: pd.DataFrame) -> None:
        frame.loc[frame["cell"].str.startswith("near_20000__"), "lower"] = 0.0005

    def limited(cell: str) -> Any:
        def change(frame: pd.DataFrame) -> None:
            own = frame["cell"].str.startswith(f"{cell}__") & (frame["replicate"] % 10 == 0)
            frame.loc[own, "limited"] = 1

        return change

    def unconverged(count: int) -> Any:
        def change(frame: pd.DataFrame) -> None:
            own = frame["cell"].str.startswith("tree_2000__") & frame["cell"].str.endswith("__auto")
            frame.loc[own & (frame["replicate"] < count), "converged"] = 0

        return change

    def redesigned(frame: pd.DataFrame) -> None:
        frame.loc[frame["cell"].str.startswith("cost__"), "design"] = "another"

    def lost(frame: pd.DataFrame) -> None:
        frame.loc[frame.index[0], "error"] = "LinAlgError()"

    assert "tree_early" in problem(capped)
    assert "near_20000" in problem(memorizing)
    # The step limit is read where small steps walk to it, and not where 20 iterations end a walk.
    assert "tree_causes" in problem(limited("tree_causes"))
    assert problem(limited("tree_early")) == ""
    assert "tree_2000" in problem(unconverged(15))
    assert "another design at ['cost']" in problem(redesigned)
    assert "probability" in problem(biased)
    assert "lost" in problem(lost)


def test_a_pilot_resumes_and_refuses_to_merge_a_missing_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pilot, "SAMPLES", {"cost": 3, "tree_1000": 2})
    monkeypatch.setattr(pilot, "FEW", {("cost", "fixed"): 1})
    assert pilot.keys()[0] == ("cost", 0) and len(pilot.keys()) == 5
    assert sorted(pilot.keys((1, 2)) + pilot.keys((2, 2))) == sorted(pilot.keys())
    pilot.run(tmp_path / "a", n_jobs=1, shard=(1, 2))
    with pytest.raises(SystemExit, match="0 files hold"):
        pilot.merge([tmp_path / "a"])
    pilot.run(tmp_path / "b", n_jobs=1, shard=(2, 2))
    merged = pilot.merge([tmp_path / "a", tmp_path / "b"])
    assert (merged["cell"] == "cost__ey1__auto").sum() == 3
    assert (merged["cell"] == "cost__ey1__fixed").sum() == 1
    monkeypatch.setattr(
        pilot, "_write", lambda task: pytest.fail("a held sample is not fitted again")
    )
    pilot.run(tmp_path / "a", n_jobs=1, shard=(1, 2))
    # A sample of another step size, law or n is neither kept nor merged.
    changed = dataclasses.replace(study.CELLS["cost"], n=4_000)
    monkeypatch.setattr(study, "CELLS", {**study.CELLS, "cost": changed})
    with pytest.raises(SystemExit, match="another design"):
        pilot.run(tmp_path / "a", n_jobs=1, shard=(1, 2))
    with pytest.raises(SystemExit, match="another design"):
        pilot.merge([tmp_path / "a", tmp_path / "b"])


# ---- the laws ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["cost", "rare", "near_fixed", "near_4000", "cost_visits"])
def test_the_truths_are_the_weighted_means_of_the_draws(name: str) -> None:
    """Outcomes weighted by the law's own treatment probability: no fit, and no truth formula."""
    cell, size = study.CELLS[name], 1_000_000
    frame = cell.law.draw(size, np.random.default_rng(3))
    y, w = frame["y"].to_numpy(), frame["w"].to_numpy()
    columns = [name for name in ("a", "a1", "a2") if name in frame]
    if name == "rare":
        chance = np.where(w == 1, laws.expit(1.0), laws.expit(-1.0))
    elif name == "near_fixed":
        chance = np.where(w == 1, 0.3, 0.7)
    else:
        chance = laws.expit(w if columns == ["a"] else 0.7 * w)
    for arm in (1, 0):
        weight = np.ones(size)
        for column in columns:
            own = chance if arm else 1.0 - chance
            weight = weight * (frame[column].to_numpy() == arm) / own
        value = weight * y
        assert abs(value.mean() - cell.truths[f"ey{arm}"]) < 4.5 * value.std() / np.sqrt(size)
    assert cell.truths["ate"] == pytest.approx(cell.truths["ey1"] - cell.truths["ey0"])


def test_the_working_model_truth_is_the_low_arm_and_the_difference() -> None:
    law = laws.PointArms(0.3, 0.002, neighbours=False)
    arms = dataclasses.replace(law, neighbours=True).truths()
    assert law.truths() == {"intercept": arms["ey0"], "slope": arms["ate"]}


@pytest.mark.parametrize("name", ["hazard", "tree_4000", "tree_early"])
def test_the_survival_truths_are_the_weighted_risks_of_the_draws(name: str) -> None:
    law, size = study.CELLS[name].law, 1_000_000
    frame = law.draw(size, np.random.default_rng(4))
    chance = laws.expit(frame["w"])
    for target, truth in law.truths().items():
        arm, visit = target.split("_t")
        if arm == "ate":
            continue
        treated = arm == "ey1"
        held = (frame["a"] == int(treated)).to_numpy()
        value = held * frame[f"y{visit}"].to_numpy() / (chance if treated else 1.0 - chance)
        assert abs(value.mean() - truth) < 4.5 * value.std() / np.sqrt(size), target


def test_the_competing_truths_are_the_weighted_incidences_of_the_draws() -> None:
    law, size = laws.Competing(), 1_000_000
    frame = law.draw(size, np.random.default_rng(5))
    chance, truths = laws.expit(frame["w"]), law.truths()
    for label, arm in (("sep", 1), ("a0", 0)):
        # The hazard of death reads no treatment, so the separable plan has the risks of arm 1.
        weight = (frame["a"] == arm) / (chance if arm else 1.0 - chance)
        for cause, column in (("death", "d"), ("relapse", "r")):
            for t in law.horizons:
                value = (weight * frame[f"{column}{t}"]).to_numpy()
                gap = abs(value.mean() - truths[f"{label}_{cause}_t{t}"])
                assert gap < 4.5 * value.std() / np.sqrt(size)


def test_the_first_visits_have_the_events_the_plan_counts() -> None:
    frame = study.CELLS["hazard"].law.draw(1_000_000, np.random.default_rng(6))
    first = frame.groupby("a")["y1"].sum() / 50.0
    # Per sample of 20,000: about 94 first-visit events in the treated arm and 20 in the other.
    assert first[1] == pytest.approx(94, abs=6) and first[0] == pytest.approx(20, abs=3)


# ---- one sample ----------------------------------------------------------------------------------


def test_each_reading_is_the_fit_it_names(monkeypatch: pytest.MonkeyPatch) -> None:
    cell = study.CELLS["cost"]
    found = study.fit_sample(cell, _sample("cost"))
    auto, fixed = found["ey0", "auto"], found["ey0", "fixed"]
    assert auto["lower"] < bounds.OUTCOME_FLOOR_CAP
    assert (fixed["lower"], fixed["upper"]) == pytest.approx((0.0005, 0.9995))
    # The mean of 1,350 on a range of 1,000,000 lies above the fixed floor of 500, and most rows do not.
    assert abs(auto["estimate"] - fixed["estimate"]) > 0.5 * auto["std_error"]
    near = study.CELLS["near_4000"]
    read = study.fit_sample(near, _sample("near_4000"))
    assert read["ey0", "tiny"]["lower"] == pytest.approx(1e-9)
    assert near.floors == ("auto", "fixed", "tiny")


def test_the_mutation_drops_the_residual_term_and_is_undone() -> None:
    law, shipped = laws.NEAR_FIXED, bounds._floor_rate
    frame = law.draw(20_000, study.sample_rng("near_fixed", 0, study.SMOKE_SEED))
    auto, mutated = law.fit(frame, "auto"), law.fit(frame, "no_residual")
    assert bounds._floor_rate is shipped
    # Both outcome values are common, so the event term alone leaves the floor at its cap.
    assert auto.lower < mutated.lower == pytest.approx(bounds.OUTCOME_FLOOR_CAP)
    assert auto.estimates["ate"][0] != mutated.estimates["ate"][0]


def test_the_start_is_the_plug_in_of_the_untargeted_hazards() -> None:
    cell = study.CELLS["tree_2000"]
    frame = _sample("tree_2000")
    found = study.fit_sample(cell, frame)
    for target in ("ey1_t6", "ey0_t6"):
        start, auto = found[target, "start"], found[target, "auto"]
        assert start["converged"] == 0 and start["estimate"] != auto["estimate"]
        assert start["lower"] == auto["lower"]
    risks = [found[target, "start"]["estimate"] for target in ("ey1_t6", "ey0_t6")]
    assert found["ate_t6", "start"]["estimate"] == pytest.approx(risks[0] - risks[1])
    assert found["fit", "start"]["estimate"] == max(risks)


def test_a_separable_fit_reads_every_risk_and_its_start() -> None:
    cell = study.CELLS["tree_causes"]
    law = dataclasses.replace(cell.law, step_size=0.05)  # type: ignore[type-var]
    frame = law.draw(2_000, study.sample_rng("tree_causes", 0, study.SMOKE_SEED))
    read = law.fit(frame, "auto")
    assert set(read.start) == set(read.estimates) == set(law.truths())
    assert read.steps > 0


def test_a_tree_fit_that_raises_is_a_runaway_and_another_failure_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(error: Exception) -> Any:
        def fit(self: Any, frame: Any, floor: str) -> Any:
            raise error

        return fit

    tree, cost = study.CELLS["tree_1000"], study.CELLS["cost"]
    monkeypatch.setattr(laws.Law, "fit", failing(DataError("a cell is empty")))
    found = study.fit_sample(tree, pd.DataFrame())
    assert set(found) == {(t, r) for r in ("auto", "fixed", "start") for t in tree.targets}
    for row in found.values():
        assert (row["estimate"], row["raised"], row["runaway"], row["converged"]) == (1.0, 1, 1, 0)
    with pytest.raises(DataError):
        study.fit_sample(cost, pd.DataFrame())
    monkeypatch.setattr(laws.Law, "fit", failing(TypeError("a defect")))
    with pytest.raises(TypeError):
        study.fit_sample(tree, pd.DataFrame())


def test_a_risk_above_one_half_is_a_runaway(monkeypatch: pytest.MonkeyPatch) -> None:
    cell = study.CELLS["tree_1000"]

    def fit(self: Any, frame: Any, floor: str) -> laws.Reading:
        high = 0.7 if floor == "auto" else 0.02
        values = {"ey1_t6": high, "ey0_t6": 0.01, "ate_t6": high - 0.01}
        return laws.Reading(
            {name: (x, 0.01, x - 0.02, x + 0.02, True) for name, x in values.items()},
            converged=True,
            start={"ey1_t6": 0.03, "ey0_t6": 0.01},
        )

    monkeypatch.setattr(laws.Law, "fit", fit)
    found = study.fit_sample(cell, pd.DataFrame())
    read = {reading: found["fit", reading] for reading in cell.readings}
    assert {name: row["runaway"] for name, row in read.items()} == {
        "auto": 1,
        "fixed": 0,
        "start": 0,
    }
    assert (read["auto"]["estimate"], read["auto"]["converged"]) == (0.7, 1)


def test_a_withheld_interval_is_a_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    cell = study.CELLS["cost_fitted"]
    truth = cell.truths

    def fit(self: Any, frame: Any, floor: str) -> laws.Reading:
        own = {name: (x, 1.0, x - 2.0, x + 2.0, name != "ey0") for name, x in truth.items()}
        return laws.Reading(own, converged=True)

    monkeypatch.setattr(laws.Law, "fit", fit)
    found = study.fit_sample(cell, pd.DataFrame())
    read = {name: found[name, "auto"] for name in ("ey1", "ey0")}
    assert (read["ey1"]["covered"], read["ey1"]["withheld"]) == (1, 0)
    assert (read["ey0"]["covered"], read["ey0"]["withheld"]) == (0, 1)
    assert np.isnan(read["ey0"]["std_error"])


def test_the_pricing_readings_are_intervals_of_one_fit() -> None:
    cell = study.CELLS["pricing_2"]
    found = study.fit_sample(cell, _sample("pricing_2"))
    for target in cell.targets:
        auto = found[target, "auto"]
        assert {found[target, name]["estimate"] for name in cell.readings} == {auto["estimate"]}
        assert found[target, "narrow"]["std_error"] == pytest.approx(0.6 * auto["std_error"])
        assert found[target, "wide"]["std_error"] == pytest.approx(1.4 * auto["std_error"])
        assert found[target, "wald"]["std_error"] <= auto["std_error"]
    frame = _sample("pricing_2")
    result = policy_variance.pricing_fit(
        frame,
        2,
        cell.law._LABELS,
        "ltmle",
        variance="policy_weighted",  # type: ignore[attr-defined]
    )
    # The default of the shared fit is still the bound that the committed cells were measured at.
    steps = [step.fluctuation for fit in result.fits.values() for step in fit.steps]
    assert [step.outcome_floor.lower for step in steps] == pytest.approx([1e-5] * len(steps))


def test_a_key_writes_exactly_the_cells_it_names(monkeypatch: pytest.MonkeyPatch) -> None:
    key = ("tree_1000", 1, 2, study.SMOKE_SEED)
    rows = properties._fit(key, properties._draw(key))
    assert [f"{study.FAMILY}/{row['cell']}" for row in rows] == properties._cells_of(key)
    assert all(set(properties.COLUMNS) == set(row) for row in rows)
    again = properties._fit(key, properties._draw(key))
    pd.testing.assert_frame_equal(pd.DataFrame(rows), pd.DataFrame(again))
    # The slow control of ``hazard`` stops at its own count.
    slow = study.CELLS["hazard"].samples("fixed")
    assert properties._readings(("hazard", slow - 1, 4_000, 0)) == ("auto", "fixed")
    assert properties._readings(("hazard", slow, 4_000, 0)) == ("auto",)


# ---- the gates -----------------------------------------------------------------------------------


@pytest.fixture
def few_bootstraps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two hundred draws in place of 10,000: the inputs below lie wide of every limit."""
    margins = dataclasses.replace(study.STUDY.margins, bootstrap_replicates=200)
    monkeypatch.setattr(study, "STUDY", dataclasses.replace(study.STUDY, margins=margins))


def _rows(cell: study.Cell, count: int | None = None, **bias: float) -> pd.DataFrame:
    """Rows of a cell that does what it should.

    A positive is unbiased with a calibrated interval, and a control has the defect it is declared to
    have. ``bias`` moves a reading by that many SDs, in place of its own.
    """
    own = {"fixed": 0.6 if cell.kind == "bias" else 0.0, "no_residual": 0.545, "start": 0.8} | bias
    frames = []
    for target, reading in study.readings_of(cell):
        size = cell.samples(reading) if count is None else count
        error = np.random.default_rng(cell.code).permutation(np.linspace(-1, 1, size))
        error = error / error.std(ddof=1)
        spread = 2.0 if reading == "tiny" else 1.0
        half = {"narrow": 0.6, "wide": 1.4, "wald": 0.85}.get(reading, 1.0)
        truth = cell.truths[target]
        scale = 0.02 * max(abs(truth), 1e-3)
        moved = spread * error + own.get(reading, 0.0)
        # The quantile of these errors at 95% stands in for that of a normal.
        reach = half * np.quantile(np.abs(error), 0.95)
        frames.append(
            pd.DataFrame(
                {
                    "cell": study.property_cell(cell.name, target, reading),
                    "replicate": np.arange(size),
                    "truth": truth,
                    "estimate": truth + scale * moved,
                    "std_error": scale * half,
                    "covered": (np.abs(moved) <= reach).astype(int),
                    "rejected": 0,
                    "withheld": 0,
                    "raised": 0,
                    "converged": int(reading != "start"),
                    "limited": 0,
                    "runaway": 0,
                    "steps": 3,
                    "lower": 1e-5,
                    "upper": 0.9995,
                    "few_events": 0,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _verdicts(rows: pd.DataFrame) -> dict[str, set[bool]]:
    table = study.gate_table(rows)
    return {str(gate): set(group["passed"]) for gate, group in table.groupby("gate")}


def _own(rows: pd.DataFrame, target: str, reading: str) -> pd.Series:
    return rows["cell"].str.endswith(f"__{target}__{reading}")


def test_the_bias_gates_pass_and_fail() -> None:
    cell = study.CELLS["cost"]
    assert _verdicts(_rows(cell)) == {"bias": {True}, "bias_control": {True}}
    for bias in (-0.2, 0.13, 0.2):  # .13 is inside the band, and its interval is not
        assert _verdicts(_rows(cell, auto=bias))["bias"] == {False}
    # A control that is unbiased, or only a little biased, does not show the defect.
    for bias in (0.0, 0.17):
        assert _verdicts(_rows(cell, fixed=bias))["bias_control"] == {False}
    assert _verdicts(_rows(cell, fixed=-0.6))["bias_control"] == {True}
    # A cell with no spread has no standardized bias.
    rows = _rows(cell)
    rows.loc[_own(rows, "ate", "auto"), "estimate"] = 1.0
    assert _verdicts(rows)["bias"] == {True, False}


def test_the_calibration_gates_pass_and_fail(few_bootstraps: None) -> None:
    cell = study.CELLS["cost_fitted"]
    assert _verdicts(_rows(cell)) == {"se_ratio": {True}, "coverage": {True}}
    for factor in (0.9, 1.12):
        rows = _rows(cell)
        rows["std_error"] *= factor
        assert _verdicts(rows)["se_ratio"] == {False}
    rows = _rows(cell)
    rows.loc[rows["replicate"] % 20 == 0, "covered"] = 0
    assert _verdicts(rows)["coverage"] == {False}
    # Withheld intervals count as misses and leave the SE ratio to the others.
    rows = _rows(cell)
    hit = rows["replicate"] % 20 == 0
    rows.loc[hit, ["withheld", "covered"]] = [1, 0]
    rows.loc[hit, "std_error"] = np.nan
    assert _verdicts(rows) == {"se_ratio": {True}, "coverage": {False}}


def test_the_stability_gates_pass_and_fail() -> None:
    cell = study.CELLS["tree_2000"]
    gates = ("runaway", "converged_runaway", "converged_share", "mean_difference", "start_control")
    assert _verdicts(_rows(cell)) == {gate: {True} for gate in gates}

    def runaways(count: int, converged: int) -> dict[str, set[bool]]:
        rows = _rows(cell)
        hit = rows["cell"].str.endswith("__auto") & (rows["replicate"] < count)
        rows.loc[hit, ["runaway", "converged"]] = [1, converged]
        rows.loc[hit, "estimate"] = 0.9
        return _verdicts(rows)

    for count, converged, red in (
        (17, 0, set()),
        (18, 0, {"runaway"}),
        (6, 1, set()),
        (7, 1, {"converged_runaway"}),
    ):
        read = runaways(count, converged)
        assert {gate for gate, passed in read.items() if False in passed} == red, count
    rows = _rows(cell)
    rows.loc[_own(rows, "fit", "auto") & (rows["replicate"] % 20 == 0), "converged"] = 0
    assert _verdicts(rows)["converged_share"] == {False}
    # The same loss at the fixed pair is no loss of the rule.
    rows.loc[_own(rows, "fit", "fixed") & (rows["replicate"] % 20 == 0), "converged"] = 0
    assert _verdicts(rows)["converged_share"] == {True}
    assert _verdicts(_rows(cell, auto=0.45))["mean_difference"] == {False}
    assert _verdicts(_rows(cell, auto=-0.3))["mean_difference"] == {True}


def test_a_runaway_at_the_fixed_pair_does_not_loosen_the_mean_gate() -> None:
    cell = study.CELLS["tree_2000"]
    rows = _rows(cell, auto=0.45)
    hit = rows["cell"].str.endswith("__fixed") & (rows["replicate"] < 20)
    rows.loc[hit, "estimate"] = 0.9
    rows.loc[hit, "runaway"] = 1
    assert _verdicts(rows)["mean_difference"] == {False}


def test_a_walk_that_returns_its_start_fails_the_cell() -> None:
    cell = study.CELLS["tree_causes"]
    # The mean must show it, whatever the walk says of its convergence.
    for bias, shown in ((0.8, True), (0.34, False), (0.0, False)):
        assert _verdicts(_rows(cell, start=bias))["start_control"] == {shown}
    # The rule itself would fail the same gates if it returned the start.
    rows = _rows(cell, auto=0.8)
    rows["converged"] = 0
    assert _verdicts(rows)["mean_difference"] == {False}


def test_the_spread_gates_pass_and_fail(few_bootstraps: None) -> None:
    cell = study.CELLS["near_4000"]
    gates = ("spread", "bias_difference", "spread_control")
    assert _verdicts(_rows(cell)) == {gate: {True} for gate in gates}
    rows = _rows(cell)
    own = _own(rows, "ey0", "auto")
    centre = rows.loc[own, "estimate"].mean()
    rows.loc[own, "estimate"] = centre + 1.15 * (rows.loc[own, "estimate"] - centre)
    assert _verdicts(rows)["spread"] == {False}
    # The limit of the rarer law is wider.
    rows["cell"] = rows["cell"].str.replace("near_4000", "near_20000")
    assert _verdicts(rows)["spread"] == {True}
    assert _verdicts(_rows(cell, auto=0.3))["bias_difference"] == {False}
    rows = _rows(cell)
    tiny, auto = _own(rows, "ey0", "tiny"), _own(rows, "ey0", "auto")
    rows.loc[tiny, "estimate"] = rows.loc[auto, "estimate"].to_numpy()
    assert _verdicts(rows)["spread_control"] == {False}


@pytest.mark.parametrize("name", sorted(study.CELLS))
def test_a_lost_sample_does_not_stop_the_gates(name: str, few_bootstraps: None) -> None:
    rows = _rows(study.CELLS[name]).assign(requested_replicates=study.CELLS[name].kept)
    kept = rows.loc[rows["replicate"] != 3]
    assert len(study.gate_table(kept)) == len(study.gate_table(rows))


def test_the_policy_gates_pass_and_fail(few_bootstraps: None) -> None:
    cell = study.CELLS["pricing_5"]
    gates = (
        "policy_bias", "policy_coverage", "policy_se_ratio", "policy_nominal",
        "policy_coverage_control", "policy_wald_control", "policy_ratio_control",
    )  # fmt: skip
    assert _verdicts(_rows(cell)) == {gate: {True} for gate in gates}
    two = set(_verdicts(_rows(study.CELLS["pricing_2"])))
    assert two == {"policy_bias", "policy_coverage", "policy_se_ratio", "policy_coverage_control"}
    assert _verdicts(_rows(cell, auto=0.3))["policy_bias"] == {False}
    for factor in (0.9, 1.3):
        rows = _rows(cell)
        rows.loc[rows["cell"].str.endswith("__auto"), "std_error"] *= factor
        assert _verdicts(rows)["policy_se_ratio"] == {False}
    rows = _rows(cell)
    rows.loc[rows["cell"].str.endswith("__auto") & (rows["replicate"] % 20 == 0), "covered"] = 0
    read = _verdicts(rows)
    assert read["policy_nominal"] == {False} and read["policy_coverage"] == {False}
    rows = _rows(cell)
    auto = rows["cell"].str.endswith("__auto")
    for reading, gate, column in (
        ("narrow", "policy_coverage_control", "covered"),
        ("wald", "policy_wald_control", "covered"),
        ("wide", "policy_ratio_control", "std_error"),
    ):
        broken = rows.copy()
        own = broken["cell"].str.endswith(f"__{reading}")
        broken.loc[own, column] = rows.loc[auto, column].to_numpy()
        assert _verdicts(broken)[gate] == {False}


def test_an_interval_that_is_not_finite_passes_no_gate() -> None:
    nan = Interval(float("nan"), float("nan"))
    for gate in ("bias", "bias_control", "policy_se_ratio", "policy_nominal", "spread_control"):
        assert not study.verdict(gate, nan, (-0.15, 0.15))


def test_the_differential_reads_every_gate(few_bootstraps: None) -> None:
    kept = study.gate_table(property_differential.synthetic_rows(properties))
    declared = pd.read_csv(study.STUDY.artifact("gates.csv"))
    assert set(kept["gate"]) == set(declared["gate"])
    assert len(set(kept["gate"])) == 19


def test_the_gate_table_names_every_declared_gate_once(
    few_bootstraps: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    every = tuple(f"{study.FAMILY}/{cell}" for cell in study.PROPERTY_CELLS[study.FAMILY])
    monkeypatch.setattr(properties, "differential_cells", lambda: every)
    rows = property_differential.synthetic_rows(properties)
    table = study.gate_table(rows)
    assert not table.duplicated(["gate", "cell"]).any()
    assert table["gate"].value_counts().to_dict() == {
        "bias": 17,
        "bias_control": 7,
        "se_ratio": 9,
        "coverage": 9,
        **dict.fromkeys(("runaway", "converged_runaway", "converged_share", "start_control"), 6),
        "mean_difference": 14,
        **dict.fromkeys(("spread", "bias_difference", "spread_control"), 2),
        **dict.fromkeys(("policy_bias", "policy_coverage", "policy_se_ratio"), 4),
        "policy_coverage_control": 4,
        **dict.fromkeys(("policy_nominal", "policy_wald_control", "policy_ratio_control"), 2),
    }
    summary = properties.summarize_properties(rows)
    assert set(summary["cell"]) == set(study.PROPERTY_CELLS[study.FAMILY])
    judged = {str(cell) for cell in table["cell"]}
    assert judged == set(summary.loc[summary["role"] != "diagnostic", "cell"])
    assert summary.loc[summary["role"] == "diagnostic", "passed"].all()
    readings = study.reading_table(rows)
    assert len(readings) == len(study.PROPERTY_CELLS[study.FAMILY])
    assert (readings["share_under_cap"] == 1.0).all()


def test_the_primary_rows_have_the_schema_and_the_declared_estimands() -> None:
    frame, truths = study.draw_scenario(study.PRIMARY_CELL, study.PRIMARY_N, 0)
    rows = pd.DataFrame(study.primary_rows(study.PRIMARY_CELL, 0, frame))
    assert set(REPLICATE_COLUMNS) <= set(rows)
    assert list(rows["estimand"]) == ["ey1", "ey0", "ate"] == list(truths)
    assert study.CELLS[study.PRIMARY_CELL].n == study.PRIMARY_N
    with pytest.raises(ValueError, match="declared at n"):
        study.draw_from_seed(study.PRIMARY_CELL, 500, 5)


# ---- the committed run ---------------------------------------------------------------------------


def _committed() -> pd.DataFrame:
    return read_rows(study.STUDY.artifact("property-replicates.parquet"))


def test_every_committed_truth_is_the_laws_own() -> None:
    published = _committed().groupby("cell")["truth"].agg(["min", "max"])
    assert set(published.index) == set(study.PROPERTY_CELLS[study.FAMILY])
    for name, row in published.iterrows():
        cell, target, _ = study.split_name(str(name))
        assert row["min"] == row["max"], name
        assert row["min"] == pytest.approx(cell.truths[target], rel=1e-12, abs=1e-15), name


def test_the_committed_run_kept_the_declared_samples_and_its_readings_recompute() -> None:
    rows = _committed()
    counts = rows.groupby("cell")["replicate"].agg(["size", "nunique"])
    for name, row in counts.iterrows():
        cell, _, reading = study.split_name(str(name))
        assert row["size"] == row["nunique"] == cell.samples(reading), name
    committed = pd.read_csv(study.STUDY.artifact(study.READINGS_FILE))
    pd.testing.assert_frame_equal(
        study.reading_table(rows), committed, check_dtype=False, rtol=1e-9
    )


def test_the_one_red_cell_is_the_one_the_page_names() -> None:
    gates = pd.read_csv(study.STUDY.artifact(study.GATES_FILE))
    red = gates.loc[~gates["passed"]]
    assert set(red["cell"]) == {"hazard_fitted__ey0_t1__auto"}
    assert set(red["gate"]) == {"se_ratio", "coverage"}
    # A red cell without a defect is published under ``reporting``.
    assert study.STUDY.publication_policy == "reporting"
