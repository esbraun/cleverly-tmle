"""The declared design of ``adaptive-iptw-repeats`` (X81 (a)).

The test fits no estimator.  It reads the gate's committed single-draw replicates of the twenty
known-mechanism cells of law PD, the sizing input, and computes what the study declares: the
distinct cells, the sizing rule's reading at today's readings, the red-row reading, the bias and
control pass probabilities and the budget.  The study modules carry the results as constants,
and this test fails when one differs from the computation.

The rule's wiring is also checked on synthetic sizing rows built from gate replicates
(:func:`synthetic_rows`).  The simulated
operating characteristics take minutes; :func:`tests.studies.adaptive_iptw_repeats_sizing.
operating_characteristics` recomputes them, and :class:`TestOperatingCharacteristics` checks the
recorded values against the declared criterion.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.studies import adaptive_iptw_repeats as study
from tests.studies import adaptive_iptw_repeats_properties as properties
from tests.studies import adaptive_iptw_repeats_sizing as sizing
from tests.studies import canonical_adaptive_iptw as gate
from tests.studies import mtp_study_tools as tools
from tests.studies.evidence.registry import registered
from tests.studies.evidence.seeds import stream_seed
from tests.unit import _adaptive_iptw_study_support as support

pytestmark = pytest.mark.xdist_group("adaptive_iptw_repeats_design")

#: The project's floor for a primary.
PRIMARY_FLOOR = 1_000
#: The sizing rule at today's readings and a pilot of 6,000 (stage 1 reproducing them).
TODAY_PILOT = 6_000
TODAY_R = 13_200
TODAY_DIAGNOSED = ("ey_s__known_regimes", "ey_s__one_step_known_regimes")
#: The 99% half-width of an SE ratio stays below this at every R the rule can return.
RED_HALF_WIDTH = 0.035
RED_FLOOR_R = 3_600
#: The gate's committed standardized biases of the rows this study repeats.
GATE_BIAS_CELLS = {
    "bias/ey0__correct_repeated": "ey0__correct",
    "bias/ey1__correct_repeated": "ey1__correct",
    "bias/ate__correct_repeated": "ate__correct",
    "bias/ey1__level_set_breaking_repeated": "ey1__level_set_breaking",
}


@functools.cache
def reading() -> sizing.Gate:
    return sizing.Gate.read()


@functools.cache
def today() -> sizing.Outcome:
    """The procedure at the gate readings, as if stage 1 reproduced them exactly."""
    x = reading().x
    unresolved = np.ones(x.size)
    return sizing.procedure(
        x,
        np.zeros(x.size),
        -unresolved,
        unresolved,
        TODAY_PILOT,
        reading().covariance,
        reading().labels,
    )


def synthetic_rows(frames: int, *, scale: float = 1.0) -> pd.DataFrame:
    """Sizing rows built from gate replicates 400 onward: the repeated fit is the single fit,
    its SE multiplied by ``scale``."""
    # The synthetic control needs 4,400 draws, beyond the frozen sizing prefix.
    rows = pd.read_parquet(gate.STUDY.artifact("property-replicates.parquet"))
    rows = rows.loc[
        (rows["property"] == "interval_calibration")
        & rows["cell"].isin(sizing.CELLS)
        & rows["replicate"].between(400, 400 + frames - 1)
    ]
    single = pd.DataFrame(
        {
            "frame": rows["replicate"].to_numpy() - 400,
            "fit": "single",
            "cell": rows["cell"].to_numpy(),
            "estimate": rows["estimate"].to_numpy(),
            "std_error": rows["std_error"].to_numpy(),
            "covered": rows["covered"].to_numpy(),
            "rounds": rows["rounds"].to_numpy(),
            "converged": rows["converged"].to_numpy(),
        }
    )
    repeated = single.assign(fit="repeated", std_error=single["std_error"] * scale)
    return pd.concat([single, repeated], ignore_index=True)


def gate_reading(cell: str, column: str) -> float:
    summary = pd.read_csv(gate.STUDY.artifacts / "properties.csv")
    family, name = cell.split("/", 1)
    return float(
        summary.loc[(summary["property"] == family) & (summary["cell"] == name), column].iloc[0]
    )


class TestTheRecord:
    def test_the_study_is_registered_with_the_declared_runs_artifacts(self) -> None:
        """The declared run's manifest and rows are committed, and the registry holds the study."""
        assert study.SLUG in {record.slug for record in registered()}
        assert (study.STUDY.artifacts / "manifest.json").exists()
        assert sizing.SIZING_REPLICATES.exists()

    def test_the_calibration_count_is_the_one_sizing_stage_1_declared(self) -> None:
        """The committed sizing frames give R = 6,400 at stage 1, with no stop and no diagnosis."""
        rows = pd.read_parquet(sizing.SIZING_REPLICATES)
        assert sorted(rows["frame"].unique()) == list(range(study.SIZING_FRAMES_RAN))
        assert len(rows) == 2 * len(sizing.CELLS) * study.SIZING_FRAMES_RAN
        stage, outcome = sizing.declare(rows)
        assert stage == 1
        assert outcome.reason == "ok"
        assert outcome.replicates == outcome.per_arm == study.R_CAL == 6_400
        assert outcome.pooled == 4_400
        assert outcome.check is not None and outcome.check >= 0.95
        assert outcome.diagnosed == ()
        assert not outcome.family_diagnosed
        assert study.SCENES["pd_repeats"].replicates == study.R_CAL
        assert study.R_CAL % study.R_STEP == 0

    def test_the_differential_binds_the_committed_rows_by_slug(self) -> None:
        from tests.canonical import property_differential
        from tests.unit.test_method_evidence import UNCOMMITTED_MODULES

        assert properties.__name__ not in UNCOMMITTED_MODULES
        assert properties.__name__ not in property_differential.SYNTHETIC_MODULES
        bound = property_differential.read_bindings()
        assert not (bound["subject"] == properties.__name__).any()
        clauses = set(bound.loc[bound["subject"] == study.SLUG, "clause"])
        assert clauses == {
            "bias equivalent",
            "bias discriminated",
            "coverage in calibration band",
            "se ratio in calibration band",
        }

    def test_the_cells_are_the_declared_cells(self) -> None:
        cells = study.PROPERTY_CELLS
        assert len(cells["interval_calibration"]) == 20
        assert cells["bias"] == (
            "ey0__correct_repeated",
            "ey1__correct_repeated",
            "ate__correct_repeated",
            "ey1__level_set_breaking_repeated",
        )
        assert cells["spread"] == ("parametric_q_ne_qr_repeated",)
        assert cells["repeat_stability"] == (
            "ate__five_draws",
            "ate__one_draw",
            "ey1__five_draws",
            "ey1__one_draw",
        )
        roles = {f"{r.family}/{r.cell}": r.role for r in study.READERS}
        assert roles.pop("bias/ey1__level_set_breaking_repeated") == "control"
        assert roles.pop("spread/parametric_q_ne_qr_repeated") == "diagnostic"
        assert set(roles.values()) == {"positive"}
        declared = {f"{cell.property}/{cell.cell}" for cell in properties.declared_cells()}
        assert declared == {f"{family}/{cell}" for family, names in cells.items() for cell in names}
        assert properties.differential_cells() == {
            f"{r.family}/{r.cell}" for r in study.READERS if r.role != "diagnostic"
        }

    def test_each_repeated_cell_mirrors_one_gate_cell(self) -> None:
        mirrored = sizing.REPEATED_READERS
        assert set(mirrored) == set(sizing.CELLS) and len(sizing.CELLS) == 20
        for cell, reader in mirrored.items():
            single = next(r for r in sizing.GATE_READERS if r.cell == cell)
            assert reader.key == single.key
            assert study.PD_PAIRS[reader.fit] == single.fit
            assert reader.cell == cell.replace(
                f"__{study.CALIBRATION_STEMS[reader.fit].removesuffix('_repeated')}__",
                f"__{study.CALIBRATION_STEMS[reader.fit]}__",
            )

    def test_the_primary_is_at_the_floor_with_no_comparator(self) -> None:
        record = study.STUDY
        assert record.replicates == study.PRIMARY_REPLICATES >= PRIMARY_FLOOR
        assert record.reference is None and record.publication_policy == "reporting"
        assert record.scenarios == {study.PRIMARY_SCENARIO: study.P_KEYS}

    def test_the_streams_are_the_study_s_own(self) -> None:
        assert study.SEED != gate.SEED
        frames = {sizing.frame_seed(r) for r in range(50)}
        fits = {sizing.fit_seed(r) for r in range(50)}
        samples = {properties._sample_seed("pd_repeats", r) for r in range(50)}
        gate_samples = {
            stream_seed(gate.STUDY, "property_sample", "pd_known", r) for r in range(50)
        }
        assert len(frames) == 50
        assert not frames & fits and not frames & samples and not frames & gate_samples


class TestSizing:
    def test_the_input_is_the_gate_s_first_two_thousand_replicates(self) -> None:
        x = reading().x
        assert x.shape == (20,)
        assert round(float(x.min()), 4) == 0.9695
        assert round(float(x.max()), 4) == 1.0246

    def test_the_twenty_rows_form_seven_distinct_cells(self) -> None:
        labels = reading().labels
        by_cell: dict[int, set[str]] = {}
        for cell, label in zip(sizing.CELLS, labels, strict=True):
            by_cell.setdefault(int(label), set()).add(cell.split("__", 1)[0])
        groups = sorted(sorted(keys) for keys in by_cell.values())
        assert groups == [
            ["ate", "or", "rr"],
            ["ate_d"],
            ["ate_s"],
            ["ey0", "ey_never"],
            ["ey1"],
            ["ey_d"],
            ["ey_s"],
        ]

    def test_the_gate_input_alone_sizes_no_r(self) -> None:
        rows = reading().representatives()
        assert tools.per_arm_replicates(reading().x[rows].tolist(), sizing.GATE_PILOT)["R"] is None

    def test_the_rule_at_today_s_readings(self) -> None:
        outcome = today()
        assert outcome.reason == "ok"
        assert outcome.replicates == outcome.per_arm == TODAY_R
        assert outcome.pooled is None
        assert outcome.diagnosed == TODAY_DIAGNOSED
        assert not outcome.family_diagnosed
        assert outcome.check is not None and outcome.check == pytest.approx(0.987, abs=0.01)
        assert min(outcome.per_cell) == pytest.approx(0.972, abs=0.001)

    def test_the_expected_reds_at_today_s_readings(self) -> None:
        reds = sizing.expected_reds(today(), reading().labels)
        assert reds["cells"] == pytest.approx(0.048, abs=0.001)
        assert reds["at_least_one"] == pytest.approx(0.047, abs=0.001)
        assert reds["rows"] > reds["cells"]

    def test_a_resolved_shift_beyond_the_band_stops_the_rule(self) -> None:
        x, gate_reading = reading().x, reading()
        shift = np.zeros(x.size)
        shift[0] = 0.02
        outcome = sizing.procedure(
            x,
            shift,
            shift - 0.005,
            shift + 0.005,
            TODAY_PILOT,
            gate_reading.covariance,
            gate_reading.labels,
        )
        assert outcome.reason == "defect trigger" and outcome.replicates is None

    def test_a_shift_enters_only_where_resolved(self) -> None:
        x, gate_reading = reading().x, reading()
        shift = np.full(x.size, 0.004)
        resolved = sizing.procedure(
            x,
            shift,
            shift - 0.002,
            shift + 0.002,
            TODAY_PILOT,
            gate_reading.covariance,
            gate_reading.labels,
        )
        unresolved = sizing.procedure(
            x,
            shift,
            shift - 0.006,
            shift + 0.006,
            TODAY_PILOT,
            gate_reading.covariance,
            gate_reading.labels,
        )
        np.testing.assert_allclose(resolved.z, x + 0.004)
        np.testing.assert_allclose(unresolved.z, x)

    def test_the_readings_pair_the_two_fits_frame_by_frame(self) -> None:
        """Equal fits read no shift; a 2% larger repeated SE reads a resolved 2% shift."""
        estimates, errors = sizing.gate_matrices()
        same = sizing.readings(synthetic_rows(400), estimates, errors)
        assert same.pilot == sizing.GATE_PILOT + 400 and same.fresh == 400
        np.testing.assert_allclose(same.d, 0.0, atol=1e-12)
        larger = sizing.readings(synthetic_rows(400, scale=1.02), estimates, errors)
        np.testing.assert_allclose(larger.d, 0.02 * _fresh_ratio(), rtol=1e-9)
        assert (larger.d_low > sizing.DEFECT_BAND).all()

    def test_declare_reads_stage_one_on_the_committed_rows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With no shift, the rule sizes the pooled single-draw readings of all 6,000 frames."""
        monkeypatch.setattr(sizing, "BOOTSTRAP", 400)
        rows = synthetic_rows(sizing.STAGES[0])
        stage, outcome = sizing.declare(rows)
        estimates, errors = sizing.gate_matrices()
        expected = sizing.readings(rows, estimates, errors)
        assert stage == 1 and expected.pilot == TODAY_PILOT
        np.testing.assert_allclose(outcome.z, expected.y)
        rule = sizing.procedure(
            expected.y,
            expected.d,
            expected.d_low,
            expected.d_high,
            expected.pilot,
            reading().covariance,
            reading().labels,
        )
        assert (outcome.replicates, outcome.reason) == (rule.replicates, rule.reason)

    def test_the_sizing_rows_carry_the_gate_s_convergence_columns(self) -> None:
        assert sizing.SIZING_COLUMNS[-2:] == ("rounds", "converged")
        assert list(synthetic_rows(10).columns) == list(sizing.SIZING_COLUMNS)

    @pytest.fixture
    def small_stages(self, monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
        """Stages of 400 and 800 frames, at which stage 1 on the gate readings sizes no R."""
        monkeypatch.setattr(sizing, "STAGES", (400, 800))
        monkeypatch.setattr(sizing, "BOOTSTRAP", 200)
        return sizing.STAGES

    def test_declare_waits_for_stage_two_before_its_frames_exist(
        self, small_stages: tuple[int, int]
    ) -> None:
        stage, outcome = sizing.declare(synthetic_rows(small_stages[0]))
        assert (stage, outcome.reason, outcome.replicates) == (1, "per_arm no R", None)

    def test_declare_reads_a_complete_stage_two_on_every_frame(
        self, small_stages: tuple[int, int]
    ) -> None:
        rows = synthetic_rows(sum(small_stages))
        stage, outcome = sizing.declare(rows)
        estimates, errors = sizing.gate_matrices()
        expected = sizing.readings(rows, estimates, errors)
        assert stage == 2 and expected.pilot == sizing.GATE_PILOT + sum(small_stages)
        np.testing.assert_allclose(outcome.z, expected.y)

    def test_declare_refuses_a_partial_stage_two(self, small_stages: tuple[int, int]) -> None:
        rows = synthetic_rows(small_stages[0] + 100)
        with pytest.raises(ValueError, match="stage 2 needs frames 400 to 1199; 700 of them"):
            sizing.declare(rows)

    def test_a_shard_resumes_from_its_file_and_shards_merge_once(self, tmp_path: Path) -> None:
        rows = synthetic_rows(30)
        first, second = tmp_path / "shard-1.parquet", tmp_path / "shard-2.parquet"
        sizing.write_frames(rows.loc[rows["frame"] < 12], first)
        assert sizing.pending_frames(range(20), first) == list(range(12, 20))
        assert sizing.pending_frames(range(20), tmp_path / "absent.parquet") == list(range(20))
        sizing.write_frames(rows.loc[rows["frame"].between(12, 29)], second)
        merged = sizing.merge_shards([first, second], tmp_path / "merged.parquet")
        assert sorted(merged["frame"].unique()) == list(range(30))
        assert list(merged.columns) == list(sizing.SIZING_COLUMNS)
        sizing.write_frames(rows.loc[rows["frame"] == 12], first)
        with pytest.raises(ValueError, match="two shards hold frames"):
            sizing.merge_shards([first, second], tmp_path / "again.parquet")
        partial = rows.loc[rows["frame"] == 5].iloc[:-1]
        third = tmp_path / "shard-3.parquet"
        sizing.write_frames(partial.assign(frame=50), third)
        with pytest.raises(ValueError, match="frames without 40 rows"):
            sizing.merge_shards([third], tmp_path / "partial.parquet")

    def test_a_failed_write_leaves_the_previous_shard_readable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = synthetic_rows(4)
        shard = tmp_path / "shard-1.parquet"
        sizing.write_frames(rows.loc[rows["frame"] < 2], shard)
        before = shard.read_bytes()

        def cut_short(frame: pd.DataFrame, target: Any, **_: object) -> None:
            """Stop part way through a write, to a path or to an open file."""
            if isinstance(target, (str, Path)):
                Path(target).write_bytes(b"PAR1 partial")
            else:
                target.write(b"PAR1 partial")
            raise KeyboardInterrupt

        monkeypatch.setattr(pd.DataFrame, "to_parquet", cut_short)
        with pytest.raises(KeyboardInterrupt):
            sizing.write_frames(rows.loc[rows["frame"] >= 2], shard)
        monkeypatch.undo()
        assert shard.read_bytes() == before
        assert sorted(pd.read_parquet(shard)["frame"].unique()) == [0, 1]
        assert [path.name for path in tmp_path.iterdir()] == [shard.name]

    def test_declare_refuses_a_stage_with_missing_frames(self) -> None:
        with pytest.raises(ValueError, match="stage 1 needs frames"):
            sizing.declare(synthetic_rows(400))


def _fresh_ratio() -> np.ndarray:
    """The single-draw SE ratio of the synthetic fresh frames 0 to 399."""
    rows = synthetic_rows(400)
    single = rows.loc[rows["fit"] == "single"]
    estimate = single.pivot(index="frame", columns="cell", values="estimate")
    error = single.pivot(index="frame", columns="cell", values="std_error")
    return sizing.se_ratio(
        estimate.loc[:, list(sizing.CELLS)].to_numpy(), error.loc[:, list(sizing.CELLS)].to_numpy()
    )


class TestRedReading:
    def test_no_r_the_rule_returns_leaves_a_red_interval_containing_one(self) -> None:
        """A perfectly calibrated distinct cell needs 2,400; seven need more than 3,600."""
        sd = float(np.sqrt(np.diag(reading().covariance)).max())
        assert tools.Z * sd * math.sqrt(sizing.GATE_PILOT / RED_FLOOR_R) < RED_HALF_WIDTH
        smallest = tools.per_arm_replicates([1.0] * sizing.DISTINCT_CELLS, 10**9)["R"]
        assert smallest is not None and smallest >= RED_FLOOR_R
        declared = today().replicates
        assert declared is not None and declared >= RED_FLOOR_R

    def test_the_declared_reading_names_every_family(self) -> None:
        assert set(study.RED_READING) == {
            "primary",
            "calibration",
            "readings",
            "bias",
            "control",
            "diagnostic",
        }


class TestBiasAndControl:
    @pytest.mark.parametrize("cell", sorted(GATE_BIAS_CELLS))
    def test_each_row_reaches_its_target_at_its_count(self, cell: str) -> None:
        reader = next(r for r in study.READERS if f"{r.family}/{r.cell}" == cell)
        b = gate_reading(f"bias/{GATE_BIAS_CELLS[cell]}", "standardized_bias")
        replicates = study.SCENES[reader.scene].replicates
        if reader.role == "control":
            assert b == pytest.approx(-0.69, abs=0.01)
            assert support.control_fail_probability(abs(b), replicates) >= 0.9995
        else:
            assert abs(b) < 0.05
            assert support.bias_pass_probability(b, replicates) >= 0.9995


class TestBudget:
    def test_the_sizing_budget_is_one_and_a_half_times_each_stage(self) -> None:
        assert pytest.approx(8.62) == study.SIZING_FRAME_SECONDS
        assert (
            tuple(
                math.ceil(1.5 * frames * study.SIZING_FRAME_SECONDS / 3600)
                for frames in study.SIZING_STAGES
            )
            == study.SIZING_BUDGET_CPU_HOURS
        )
        assert sizing.STAGES == study.SIZING_STAGES == (4_000, 20_000)

    def test_the_planning_budget(self) -> None:
        """Each budget at stage 1 alone and with stage 2; a P95 count mostly needs stage 2."""
        stage_1, both = study.SIZING_STAGES[0], sum(study.SIZING_STAGES)
        for count, budget in (
            (study.PLANNING_R_CAL, study.PLANNING_BUDGET_CPU_HOURS),
            (study.P95_R_CAL, study.P95_BUDGET_CPU_HOURS),
        ):
            assert budget == (
                study.budget_cpu_hours(count, stage_1),
                study.budget_cpu_hours(count, both),
            )
        assert study.P95_BUDGET_CPU_HOURS == (120, 192)
        assert study.budget_cpu_hours(40_000, both) == study.CEILING_BUDGET_CPU_HOURS == 212

    def test_the_declared_budget_is_the_larger_of_the_formula_and_the_measured_rate(self) -> None:
        """At R = 6,400 after stage 1: 39 CPU-hours by the formula, 54 at the measured rate."""
        assert study.SIZING_STAGES[0] == study.SIZING_FRAMES_RAN
        formula = study.budget_cpu_hours(study.R_CAL, study.SIZING_FRAMES_RAN)
        measured = study.budget_cpu_hours(
            study.R_CAL, study.SIZING_FRAMES_RAN, rate=study.MEASURED_RATE
        )
        assert formula == study.FORMULA_BUDGET_CPU_HOURS == 39
        assert measured == study.MEASURED_BUDGET_CPU_HOURS == 54
        assert study.BUDGET_CPU_HOURS == max(formula, measured) == 54
        priced = study.SIZING_FRAMES_RAN * study.SIZING_FRAME_SECONDS / 3600
        assert round(study.SIZING_CPU_HOURS_MEASURED / priced, 1) == study.MEASURED_RATE


class TestOperatingCharacteristics:
    def test_the_moment_truth_meets_the_declared_criterion(self) -> None:
        recorded = sizing.OPERATING_CHARACTERISTICS
        assert set(recorded) == set(sizing.TRUTHS)
        assert recorded["moment"]["no_r"] < sizing.CRITERION

    @pytest.mark.parametrize("truth", sizing.TRUTHS)
    def test_every_truth_meets_the_criterion_with_margin(self, truth: str) -> None:
        """The one-sided 95% upper bound of P(no R | sizeable) lies below 0.05."""
        recorded = sizing.OPERATING_CHARACTERISTICS[truth]
        assert recorded["runs"] == sizing.OPERATING_RUNS[truth]
        rate = recorded["events"] / recorded["sizeable"]
        assert rate == pytest.approx(recorded["no_r_sizeable"], abs=1e-6)
        error = math.sqrt(rate * (1 - rate) / recorded["sizeable"])
        assert rate + 1.645 * error == pytest.approx(recorded["no_r_sizeable_upper"], abs=1e-6)
        assert recorded["no_r_sizeable_upper"] < sizing.CRITERION

    def test_the_planning_count_is_the_moment_mean_rounded_up(self) -> None:
        recorded = sizing.OPERATING_CHARACTERISTICS["moment"]
        assert study.R_STEP * math.ceil(recorded["mean_r"] / study.R_STEP) == study.PLANNING_R_CAL
        assert recorded["q95_r"] == study.P95_R_CAL

    def test_the_first_flat_runs_reproduce_the_record(self) -> None:
        """Flat binds the criterion: its first runs of shard 0, with no-R and stage-2 runs."""
        runs = sizing.simulate_runs(reading(), "flat", 8, sizing.operating_seed("flat", 0))
        assert runs["R"].fillna(0).tolist() == [
            20_800,
            28_400,
            0,
            0,
            12_400,
            39_600,
            0,
            32_400,
        ]
        assert runs["fresh"].tolist() == [
            4_000,
            4_000,
            24_000,
            24_000,
            24_000,
            4_000,
            24_000,
            24_000,
        ]
        assert runs["sizeable"].tolist() == [True, True, False, False, True, True, False, True]

    def test_the_first_runs_reproduce_the_record(self) -> None:
        """The first runs of a recorded shard, recomputed from the module's own seed."""
        runs = sizing.simulate_runs(reading(), "moment", 8, sizing.operating_seed("moment", 0))
        assert runs["R"].fillna(0).tolist() == [
            16_400,
            12_400,
            16_000,
            11_200,
            14_000,
            0,
            32_400,
            33_600,
        ]
        assert runs["fresh"].tolist() == [4_000] * 5 + [24_000] * 2 + [4_000]
        assert runs["sizeable"].all()

    def test_the_moment_tau_is_the_recorded_one(self) -> None:
        assert reading().moment_tau() == pytest.approx(0.016, abs=0.0005)
