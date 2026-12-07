"""The design of ``deep-ltmle-stack`` (X94 part D, study S-d): arms, streams, controls, readings.

Nothing here trains a network.  The controls' mutations are checked on the stack itself, through
the seam stub of ``tests/unit/test_joint_stack.py``, so each one is shown to change what it
claims to change; the pilot's reading is checked on synthetic rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import cleverly.longitudinal.joint as joint_module
from tests.studies import deep_ltmle_crossfit as base
from tests.studies import deep_ltmle_crossfit_pilot as base_pilot
from tests.studies import deep_ltmle_stack as study
from tests.studies import deep_ltmle_stack_pilot as pilot
from tests.unit import test_joint_stack as stack_tests


class TestTheArms:
    def test_the_roles_and_hosts(self) -> None:
        assert study.GATED_ARMS == ("JS", "KS")
        assert study.CONTROL_BASE == {"XS1": "JS", "XS2": "JS", "XS3": "JS"}
        reporting = {label for label, arm in study.ARMS.items() if arm.role == "reporting"}
        assert reporting == {"J", "JI", "JS0", "JSm", "JSn"}

    def test_each_arm_differs_from_js_in_one_setting(self) -> None:
        host = study.ARMS["JS"]
        fields = ("network", "initial", "library", "declared", "weight", "mutation")
        expected = {
            "JS0": {"weight"},
            "JSm": {"library"},
            "JSn": {"library"},
            "KS": {"declared"},
            "XS1": {"mutation"},
            "XS2": {"mutation"},
            "XS3": {"mutation"},
            "JI": {"initial", "library"},
            "J": {"network", "initial", "library"},
        }
        for label, changed in expected.items():
            arm = study.ARMS[label]
            assert {f for f in fields if getattr(arm, f) != getattr(host, f)} == changed, label

    def test_the_network_configurations(self) -> None:
        canonical, ensemble = study.network("canonical"), study.network("ensemble")
        assert (canonical.td_lambda, canonical.n_networks) == (0.0, 1)
        assert (ensemble.td_lambda, ensemble.n_networks) == (1.0, 5)

    def test_the_declared_library_reads_the_baseline_and_the_node_covariate(self) -> None:
        from cleverly.longitudinal import LongitudinalData

        frame = base.sample(300, 1).drop(columns=[*base.TRUE_G, *base.WRONG_G, *base.RETENTION])
        data = LongitudinalData.from_frame(frame, **study.COLUMNS)
        for t in (1, 3, 5):
            names = data.history_names(t)
            picked = study.node_and_baseline(np.arange(len(names))[None, :].astype(float))
            assert [names[int(i)] for i in picked[0]] == ["W1", "W2", "W3", f"L{t}"]


class TestTheStreams:
    def test_the_streams_are_disjoint_from_s_c_and_the_screen(self) -> None:
        from tests.studies import deep_ltmle_crossfit_properties as sc_properties
        from tests.studies.evidence.seeds import replicate_seed, stream_seed

        draws = range(study.EXTENSION_DRAWS)
        timing = range(20)
        mine = {pilot.pilot_seed(r) for r in draws} | {pilot.pilot_fit_seed(r) for r in draws}
        mine |= {pilot.law_seed(r) for r in draws}
        mine |= {stream_seed(pilot.STUDY, "timing", "sample", r) for r in timing}
        mine |= {stream_seed(pilot.STUDY, "timing", "fit", r) % (2**31 - 1) for r in timing}
        sc_draws = range(base.EXTENSION_DRAWS + 10_000 + len(timing))
        theirs = {base_pilot.pilot_seed(r) for r in sc_draws}
        theirs |= {base_pilot.pilot_fit_seed(r) for r in sc_draws}
        theirs |= {base_pilot.pilot_seed(r) + 1 for r in sc_draws}  # S-c's law seeds
        primary = range(base.AT_TARGET_REPLICATES * 2)
        theirs |= {base.fit_seed(r) for r in primary}
        theirs |= {replicate_seed(base.STUDY, base.SCENARIO, r) for r in primary}
        theirs |= {sc_properties.sample_seed(r) for r in primary}
        theirs |= {sc_properties.fit_seed(r) for r in primary}
        theirs |= {base.TRUTH_SEED}
        screen = set(range(7_740_000, 7_742_000))
        assert not mine & theirs and not mine & screen
        assert len(mine) == 3 * len(draws) + 2 * len(timing)
        assert study.SEED != base.SEED

    def test_the_runs_streams_are_disjoint_from_the_pilots(self) -> None:
        from tests.studies import deep_ltmle_stack_properties as properties
        from tests.studies.evidence.seeds import replicate_seed

        run = range(study.DECLARED_REPLICATES or 0)
        pilots = range(study.EXTENSION_DRAWS)
        groups = [
            {properties.sample_seed(r) for r in run},
            {properties.fit_seed(r) for r in run},
            {properties.law_seed(r) for r in run},
            {replicate_seed(study.STUDY, study.SCENARIO, r) for r in range(1_000)},
            {study.fit_seed(r) for r in range(1_000)},
            {pilot.pilot_seed(r) for r in pilots}
            | {pilot.pilot_fit_seed(r) for r in pilots}
            | {pilot.law_seed(r) for r in pilots},
        ]
        assert sum(len(group) for group in groups) == len(set().union(*groups))


class TestTheControls:
    """Each mutation applied to one captured stack cell, against the unmutated cell."""

    @staticmethod
    def _cell() -> dict[str, Any]:
        cell = stack_tests._cell()
        # Two different candidates, so the weights are interior and each mutation can move.
        return {
            **cell,
            "network": stack_tests._scaled(cell["network"], 2.5),
            "recursion": stack_tests._scaled(cell["recursion"], 0.3),
        }

    def _run(self, mutation: str | None, weight: float | None = None) -> Any:
        cell = self._cell()
        with study.mutated(mutation, weight):
            return joint_module.stack_cell(
                cell["data"],
                cell["plan"],
                cell["horizon"],
                cell["network"],
                cell["recursion"],
                folds=cell["folds"],
                scaler=cell["scaler"],
                alpha=cell["alpha"],
            )

    def test_the_host_has_interior_weights(self) -> None:
        _, record = self._run(None)
        assert any(0.0 < w < 1.0 for w in record.weights.values())

    def test_xs1_reads_the_next_node(self) -> None:
        host, _ = self._run(None)
        broken, _ = self._run("shifted_read")
        horizon = self._cell()["horizon"]
        for t in range(1, horizon):
            np.testing.assert_array_equal(broken.initial[t], host.initial[t + 1])
        np.testing.assert_array_equal(broken.initial[horizon], host.initial[horizon])

    def test_xs2_takes_the_worse_endpoint(self) -> None:
        _, host = self._run(None)
        _, broken = self._run("worse_candidate")
        for weight in broken.weights.values():
            assert weight in (0.0, 1.0)
        assert broken.weights != host.weights

    def test_xs3_moves_a_weight_below_the_horizon(self) -> None:
        _, host = self._run(None)
        _, broken = self._run("one_step_target")
        horizon = self._cell()["horizon"]
        assert broken.weights[horizon] == host.weights[horizon]
        assert any(broken.weights[t] != host.weights[t] for t in range(1, horizon))

    def test_js0_fixes_the_weight_at_zero(self) -> None:
        _, record = self._run(None, weight=0.0)
        assert set(record.weights.values()) == {0.0}

    def test_the_mutations_leave_the_module_as_found(self) -> None:
        before = {
            name: getattr(joint_module, name)
            for name in ("stack_cell", "_risk", "_pseudo_outcome", "STACK_GRID")
        }
        for mutation in ("shifted_read", "worse_candidate", "one_step_target"):
            self._run(mutation, weight=0.0)
        for name, value in before.items():
            assert getattr(joint_module, name) is value


#: Each arm's mean initial Q error in the synthetic rows: the stack below both candidates.
Q_ERROR = {"JS": 0.08, "KS": 0.08, "JI": 0.10, "JS0": 0.12, "JSn": 0.11}


def _synthetic_rows(
    draws: int,
    shift: float,
    x_coverage: float,
    *,
    ratio: float = 1.0,
    toward: float = 0.0,
    js_ratio: float | None = None,
    js_bias: float = 0.0,
) -> pd.DataFrame:
    """Pilot rows with JS and KS at SE ratio ``ratio`` (JS at ``js_ratio`` when given), JS
    shifted from the truth by ``js_bias`` SD, each control shifted from JS by ``shift``, and JI
    shifted from JS by ``toward``."""
    rng = np.random.default_rng(3)

    def scale(arm: str) -> float:
        if arm == "JS" and js_ratio is not None:
            return js_ratio
        return ratio if arm in study.GATED_ARMS else 1.0

    rows = []
    for replicate in range(draws):
        common = rng.normal(size=len(study.TARGETS))
        for i, (target, estimand) in enumerate(study.TARGETS.items()):
            truth = study.TRUTH[estimand]
            for arm in study.ARMS:
                se = 0.02
                shared = arm in (*study.CONTROL_ARMS, "JS", "JI")
                estimate = truth + se * (common[i] if shared else rng.normal())
                if arm in study.CONTROL_ARMS:
                    estimate += shift + 1e-4 * rng.normal()
                if arm == "JI":
                    estimate += toward + 1e-4 * rng.normal()
                if arm == "JS":
                    estimate += js_bias * se
                covered = (
                    int(rng.uniform() < x_coverage)
                    if arm in study.CONTROL_ARMS
                    else int(abs(estimate - truth) < 1.96 * se)
                )
                rows.append(
                    {
                        "replicate": replicate,
                        "n": 2_000,
                        "arm": arm,
                        "target": target,
                        "truth": truth,
                        "estimate": estimate,
                        "std_error": se * scale(arm),
                        "covered": covered,
                        "seconds": 1.0,
                        "q_error": Q_ERROR.get(arm, 0.2) * (1.0 + 0.05 * rng.normal()),
                    }
                )
    return pd.DataFrame(rows)


class TestThePilotReading:
    def test_shifted_controls_are_gated_against_js(self) -> None:
        gates = pilot.select_gates(_synthetic_rows(200, 0.05, 0.3, toward=0.03), 3_600)
        assert gates["gated"].all() and gates["shift_gated"].all()
        assert set(gates["base"]) == {"JS"}
        assert gates["toward_ji"].all()

    def test_a_shift_away_from_ji_is_flagged(self) -> None:
        gates = pilot.select_gates(_synthetic_rows(200, 0.05, 0.3, toward=-0.03), 3_600)
        assert not gates["toward_ji"].any()

    def test_no_xs1_or_xs2_shift_is_diagnosed_with_its_report(self) -> None:
        report = pilot.declare(_synthetic_rows(1_600, 0.0, 0.3))
        assert report["status"] == "diagnose" and not report["shift_floor"]
        assert "declared_replicates" not in report and report["sizing"]["R"] is not None

    def test_a_calibrated_pilot_declares_at_target(self) -> None:
        report = pilot.declare(_synthetic_rows(1_600, 0.05, 0.3))
        assert report["status"] == "declare"
        assert report["sizing"]["rule"] == "at_target"
        assert report["declared_replicates"] == base.AT_TARGET_REPLICATES
        assert report["sizing"]["family_wise"] >= 0.95

    def test_a_row_off_target_extends_then_is_diagnosed(self) -> None:
        early = pilot.declare(_synthetic_rows(400, 0.05, 0.3, ratio=1.10))
        assert early["status"] == "extend"
        assert early["next"] == {"start": 400, "draws": study.EXTENSION_DRAWS - 400}
        late = pilot.declare(_synthetic_rows(study.EXTENSION_DRAWS, 0.05, 0.3, ratio=1.10))
        assert late["status"] == "diagnose"

    def test_the_bias_is_reported_in_sd_units(self) -> None:
        rows = _synthetic_rows(400, 0.05, 0.3)
        rows.loc[rows["arm"] == "JS", "estimate"] += 0.01
        ratios = pilot.se_ratios(rows).set_index(["arm", "target"])
        assert (ratios.loc["JS", "standardized_bias"] > 0.3).all()

    def test_a_moderate_bias_raises_r_within_its_cap(self) -> None:
        report = pilot.declare(_synthetic_rows(1_600, 0.05, 0.3, js_bias=0.16))
        sizing = report["sizing"]
        assert base.AT_TARGET_REPLICATES < sizing["R"] <= 2 * base.AT_TARGET_REPLICATES
        assert report["status"] == "declare" and not sizing["bias_short"]
        assert sizing["family_wise"] >= 0.95

    def test_a_bias_at_0_22_extends_then_declares_unconfirmed_at_its_cap(self) -> None:
        early = pilot.declare(_synthetic_rows(400, 0.05, 0.3, js_bias=0.22))
        assert early["status"] == "extend" and early["sizing"]["bias_short"]
        late = pilot.declare(_synthetic_rows(1_600, 0.05, 0.3, js_bias=0.22))
        sizing = late["sizing"]
        assert sizing["bias_short"] and not sizing["bias_confirmed"]
        assert late["status"] == "declare"
        assert sizing["R"] == base.AT_TARGET_REPLICATES and sizing["family_wise"] < 0.95

    def test_a_biased_gated_row_extends_then_is_diagnosed(self) -> None:
        early = pilot.declare(_synthetic_rows(400, 0.05, 0.3, js_bias=0.35))
        assert early["status"] == "extend"
        assert {arm for arm, _ in early["sizing"]["bias_failing"]} == {"JS"}
        late = pilot.declare(_synthetic_rows(study.EXTENSION_DRAWS, 0.05, 0.3, js_bias=0.35))
        assert late["status"] == "diagnose" and late["sizing"]["bias_confirmed"]


class TestTheReadings:
    def test_bias_pass_brackets_the_margin(self) -> None:
        at, near = pilot.bias_pass(np.array([0.0, pilot.BIAS_MARGIN]), 3_600)
        assert at > 0.99 and near < 0.5
        assert pilot.bias_pass(np.array([0.0]), 4)[0] == 0.0

    def test_conservative_pass_reads_a_ratio_above_one(self) -> None:
        none, mild, wide = pilot.conservative_pass(np.array([1.0, 1.04, 1.30]), 3_600)
        assert none < 0.01 and mild > 0.5 and wide < 0.01

    def test_a_js_ratio_of_1_05_fires_the_conservative_trigger(self) -> None:
        # KS calibrated but noisy (its pilot ratios sit 0.98 to 1.02 from draw noise).
        rows = _synthetic_rows(1_600, 0.05, 0.3, js_ratio=1.06)
        reading = pilot.js_readings(rows, 3_600)
        assert reading["conservative_trigger"]
        assert min(reading["two_sided"]) < 0.90 and min(reading["conservative"]) > 0.5
        assert reading["conservative_R"] is not None
        assert not any(reading["ks_confirmed_off"])
        gap = np.array(reading["gap"])
        assert ((gap >= -1e-12) & (gap <= 1.0)).all()

    def test_the_two_readings_overlap_only_on_a_narrow_band(self) -> None:
        rho = np.linspace(0.9, 1.2, 61)
        for replicates in (1_600, 3_600, 10_000):
            two = pilot.tools.cell_pass(rho, replicates, pilot.tools.C_FIT)
            either = two + pilot.conservative_pass(rho, replicates)
            union = either - pilot.both_pass(rho, replicates)
            assert (union <= 1.0 + 1e-12).all() and (union >= two - 1e-12).all()

    def test_a_ks_confirmed_off_blocks_the_trigger(self) -> None:
        rows = _synthetic_rows(1_600, 0.05, 0.3, js_ratio=1.06)
        rows.loc[rows["arm"] == "KS", "std_error"] *= 1.15
        reading = pilot.js_readings(rows, 3_600)
        assert all(reading["ks_confirmed_off"]) and not reading["conservative_trigger"]

    def test_a_calibrated_js_does_not_fire_the_trigger(self) -> None:
        reading = pilot.js_readings(_synthetic_rows(1_600, 0.05, 0.3), 3_600)
        assert not reading["conservative_trigger"]

    def test_the_q_reading_sees_the_stack_below_both_candidates(self) -> None:
        for entry in pilot.q_readings(_synthetic_rows(400, 0.05, 0.3)):
            assert entry["non_inferior"] and entry["better_than_ji"]
            assert entry["ratio_to_best"] == pytest.approx(0.8, abs=0.02)
            assert entry["jsn_to_ji"] == pytest.approx(1.1, abs=0.02)

    def test_the_q_reading_flags_a_stack_worse_than_its_best_candidate(self) -> None:
        rows = _synthetic_rows(400, 0.05, 0.3)
        rows.loc[rows["arm"] == "JS", "q_error"] *= 1.5
        for entry in pilot.q_readings(rows):
            assert not entry["non_inferior"] and not entry["better_than_ji"]

    def test_the_remainder_reading_is_the_paired_js_minus_ks(self) -> None:
        rows = _synthetic_rows(400, 0.05, 0.3)
        rows.loc[rows["arm"] == "JS", "estimate"] += 0.004
        for entry in pilot.remainder_readings(rows):
            assert entry["js_minus_ks"] == pytest.approx(0.004, abs=3 * entry["mcse"] + 1e-3)
            assert entry["js_bias"] - entry["ks_bias"] == pytest.approx(
                entry["js_minus_ks"], abs=1e-12
            )


class TestTheParts:
    """Smaller parts for machines that restart often: same rows, no draw fitted twice."""

    @staticmethod
    def _stub(monkeypatch: pytest.MonkeyPatch) -> list[int]:
        fitted: list[int] = []

        def rows(replicate: int, n: int) -> list[dict]:
            fitted.append(replicate)
            return [
                {"replicate": replicate, "n": n, "arm": arm, "target": target}
                for arm in study.ARMS
                for target in study.TARGETS
            ]

        monkeypatch.setattr(pilot, "draw_rows", rows)
        return fitted

    def test_a_small_chunk_resumes_over_a_full_part(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        fitted = self._stub(monkeypatch)
        pilot.run_parts(40, start=400, root=tmp_path, n=600)
        assert fitted == list(range(400, 440))
        fitted.clear()
        pilot.run_parts(80, start=400, root=tmp_path, n=600, chunk=4)
        assert fitted == list(range(440, 480))
        assert len(list((tmp_path / "n600").glob("part-r*.csv.gz"))) == 11
        rows = pilot.load_rows(tmp_path, 600)
        assert sorted(set(rows["replicate"])) == list(range(400, 480))
        assert not rows.duplicated(["replicate", "arm", "target"]).any()

    def test_a_chunk_must_divide_the_part_size(self) -> None:
        with pytest.raises(SystemExit, match="must divide"):
            pilot._check_span(400, 40, chunk=7)
        with pytest.raises(SystemExit, match="multiples of 4"):
            pilot._check_span(402, 40, chunk=4)


def test_failed_fits_do_not_reopen_the_extension() -> None:
    """At 1,600 draws run, a failed JS fit leaves 1,599 fitted; the rule still reads 1,600."""
    rows = _synthetic_rows(study.EXTENSION_DRAWS, 0.05, 0.3, ratio=1.10)
    failed = (rows["replicate"] == 7) & rows["arm"].isin(["JS", "KS"])
    rows.loc[failed, ["estimate", "std_error", "covered"]] = np.nan
    assert pilot.declare(rows)["status"] == "diagnose"


# ------------------------------------------------------------------------ the declared run


class _Estimate:
    """An estimate with the accessors a replicate row reads."""

    def __init__(self, psi: float, se: float = 0.02) -> None:
        self.psi = psi
        self.std_error = self.plugin_std_error = se
        self.ci = self.plugin_interval = (psi - 1.96 * se, psi + 1.96 * se)

    def _plugin_pvalue(self) -> float:
        return 0.5


def _truths(label: str, frame: pd.DataFrame, seed: int, **_: object) -> dict[str, _Estimate]:
    """Every arm returns its truths, except JSm, whose fit fails on property replicate 1."""
    from tests.studies import deep_ltmle_stack_properties as properties

    if label == "JSm" and seed == properties.fit_seed(1):
        from tests.studies.fractional_glm import QuasiBinomialConvergenceError

        raise QuasiBinomialConvergenceError("quasibinomial IRLS did not converge")
    return {name: _Estimate(value) for name, value in study.TRUTH.items()}


class TestTheDeclaredRun:
    def test_the_declaration_is_the_committed_pilots(self) -> None:
        rows = pilot.load_rows()
        size = pilot.sizing(rows)
        assert size["R"] == study.DECLARED_REPLICATES == 3_600
        gates = pilot.select_gates(rows, study.DECLARED_REPLICATES)
        shifted = {
            (row.arm, row.target): int(row.shift_sign)
            for row in gates[gates["shift_gated"]].itertuples()
        }
        assert shifted == study.SHIFT_GATED
        assert (
            frozenset((row.arm, row.target) for row in gates[gates["gated"]].itertuples())
            == study.X_GATED
        )

    def test_the_cells_and_their_roles(self) -> None:
        from tests.studies import deep_ltmle_stack_properties as properties
        from tests.studies.evidence.property_verdicts import COVERAGE_CONTROLS, DIAGNOSTIC_ROLE

        cells = properties.declared_cells()
        assert "J" not in study.RUN_ARMS and len(study.RUN_ARMS) == len(study.ARMS) - 1
        by = {(cell.property, cell.cell): cell.role for cell in cells}
        assert len(by) == len(cells) == len(study.TARGETS) * (len(study.RUN_ARMS) + 2)
        for target in study.TARGETS:
            for arm in study.GATED_ARMS:
                for family in (properties.FAMILY, properties.BIAS):
                    assert by[(family, properties.cell(arm, target))] == "positive"
            assert by[(properties.FAMILY, properties.cell("XS1", target))] == "control"
            for arm in ("XS2", "XS3", "JI", "JS0", "JSm", "JSn"):
                assert by[(properties.FAMILY, properties.cell(arm, target))] == DIAGNOSTIC_ROLE
        # A gated control is read on the coverage-control rule; the others publish only.
        assert {properties.KIND[arm] for arm, _ in study.X_GATED} <= set(COVERAGE_CONTROLS)
        assert all(cell.replicates == 3_600 for cell in cells)

    def test_the_shards_partition_the_runs_checkpoints(self) -> None:
        from tests.canonical.deep_ltmle_stack import regenerate

        every = regenerate.checkpoint_files(6, None)
        for total in (2, 4):
            held = [
                path
                for index in range(1, total + 1)
                for path in regenerate.checkpoint_files(6, (index, total))
            ]
            assert sorted(held) == sorted(every) and len(set(held)) == len(held)

    def test_a_failed_arm_costs_its_cells_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.studies import deep_ltmle_stack_properties as properties
        from tests.studies.evidence import replication

        monkeypatch.setattr(study, "fit_arm", _truths)
        monkeypatch.setattr(study, "law_reference", lambda frame, seed: (None, None))
        with replication.recording(study.IMPLEMENTATION) as recorded:
            rows = properties.generate_property_rows(n_jobs=1, budget=3)
        failures = recorded.failures
        assert failures is not None and len(failures) == 1
        lost = set(str(failures["scenarios"].iloc[0]).split(";"))
        assert lost == {f"{properties.FAMILY}/{properties.cell('JSm', t)}" for t in study.TARGETS}
        held = rows.groupby(["property", "cell"])["replicate"].nunique()
        assert held[(properties.BIAS, properties.cell("JS", "ate_t5"))] == 3
        assert held[(properties.FAMILY, properties.cell("KS", "ate_t5"))] == 3
        assert held[(properties.FAMILY, properties.cell("JSm", "ate_t5"))] == 2
        assert set(properties.READING_COLUMNS) <= set(rows.columns)

    def test_a_harness_error_stops_the_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.studies import deep_ltmle_stack_properties as properties

        def broken(label: str, frame: pd.DataFrame, seed: int, **_: object) -> object:
            raise TypeError("a harness defect")

        monkeypatch.setattr(study, "fit_arm", broken)
        monkeypatch.setattr(study, "law_reference", lambda frame, seed: (None, None))
        with pytest.raises(TypeError, match="harness defect"):
            properties.fit_draw((0, 200, 1))


def _run_rows(draws: int, *, js_ratio: float, js_bias: float) -> pd.DataFrame:
    """Run rows with KS calibrated and unbiased, and JS at SE ratio ``js_ratio`` with bias
    ``js_bias`` SD, its errors paired with KS's."""
    from tests.studies import deep_ltmle_stack_properties as properties
    from tests.studies.evidence.properties import replicate_row

    rng = np.random.default_rng(11)
    sd = 0.02
    rows = []
    for replicate in range(draws):
        for target, estimand in study.TARGETS.items():
            truth = study.TRUTH[estimand]
            ks = truth + sd * rng.normal()
            js = ks + js_bias * sd + 0.002 * rng.normal()
            for arm, value, se in (("KS", ks, sd), ("JS", js, sd * js_ratio)):
                for family in properties.families_of(arm):
                    rows.append(
                        replicate_row(
                            property_name=family,
                            cell=properties.cell(arm, target),
                            role="positive",
                            replicate=replicate,
                            n=2_000,
                            requested=draws,
                            truth=truth,
                            estimate=_Estimate(value, se),
                            alpha=study.STUDY.margins.alpha,
                        )
                    )
    return pd.DataFrame(rows)


class TestTheRecord:
    def test_the_module_list_holds_every_study_specific_import(self) -> None:
        from tests.unit.test_study_provenance import _required_from

        record = study.STUDY
        assert record.properties_module == "tests.studies.deep_ltmle_stack_properties"
        # The pilot predicts no-defect red JS rows, which publish under reporting with an owner.
        assert record.publication_policy == "reporting"
        required = _required_from(record.runner_module, record.properties_module)
        assert required <= set(record.modules), sorted(required - set(record.modules))
        assert len(set(record.modules)) == len(record.modules)

    def test_the_record_cells_are_declared_cells(self) -> None:
        from tests.studies import deep_ltmle_stack_properties as properties

        declared = {(cell.property, cell.cell) for cell in properties.declared_cells()}
        named = {
            (family, name) for family, names in study.STUDY.property_cells.items() for name in names
        }
        assert named <= declared


class TestTheRunsVerdicts:
    def test_a_conservative_biased_js_reads_as_declared(self) -> None:
        from tests.studies import deep_ltmle_stack_properties as properties

        rows = _run_rows(3_600, js_ratio=1.06, js_bias=0.4)
        summary = properties.summarize_properties(rows).set_index(["property", "cell"])
        for target in study.TARGETS:
            ks = properties.cell("KS", target)
            js = properties.cell("JS", target)
            assert summary.loc[(properties.FAMILY, ks), "passed"]
            assert summary.loc[(properties.BIAS, ks), "passed"]
            assert not summary.loc[(properties.BIAS, js), "passed"]
            assert summary.loc[(properties.BIAS, js), "bias_reading"] == "remainder_limit"
            assert summary.loc[(properties.FAMILY, js), "calibration_reading"] == "conservative"

    def test_the_remainder_check_fails_a_bias_ks_does_not_share(self) -> None:
        from tests.studies import deep_ltmle_stack_properties as properties

        rows = _run_rows(400, js_ratio=1.0, js_bias=0.0)
        # The control: JS and KS biased alike, so JS - KS carries none of JS's bias.
        rows["estimate"] += 0.4 * 0.02
        agreement = properties.remainder_agreement(rows)
        assert not any(value["agrees"] for value in agreement.values())
        summary = properties.summarize_properties(rows).set_index(["property", "cell"])
        js = properties.cell("JS", "ate_t5")
        assert summary.loc[(properties.BIAS, js), "bias_reading"] == "defect_suspect"

    def test_a_paired_interval_without_js_s_bias_is_a_defect_suspect(self) -> None:
        from tests.studies import deep_ltmle_stack_properties as properties

        # The paired condition alone: KS's bias row passes and JS's is red at every target,
        # and only the paired interval differs.
        records = []
        for target in study.TARGETS:
            for arm, passed in (("JS", False), ("KS", True)):
                records.append(
                    {
                        "property": properties.BIAS,
                        "cell": properties.cell(arm, target),
                        "passed": passed,
                    }
                )
        summary = pd.DataFrame(records)
        carried = {target: {"agrees": True} for target in study.TARGETS}
        missed = {target: {"agrees": False} for target in study.TARGETS}
        assert set(properties.bias_readings(summary, carried).values()) == {"remainder_limit"}
        assert set(properties.bias_readings(summary, missed).values()) == {"defect_suspect"}
        # And the interval's side: centred at 0, or opposite JS's bias, it does not agree.
        rows = _run_rows(400, js_ratio=1.0, js_bias=0.0)
        flipped = properties.remainder_agreement(rows)
        assert not any(value["agrees"] for value in flipped.values())

    def test_the_shift_check_fails_a_wrong_sign_and_a_null_shift(self) -> None:
        from tests.studies import deep_ltmle_stack_properties as properties

        rng = np.random.default_rng(8)
        records = []
        for replicate in range(400):
            value = rng.normal()
            for arm, estimate in (
                ("JS", value),
                ("XS1", value + 0.02 + 0.01 * rng.normal()),
                ("XS2", value),
            ):
                records.append(
                    {
                        "cell": properties.cell(arm, "ate_t5"),
                        "replicate": replicate,
                        "estimate": estimate,
                    }
                )
        rows = pd.DataFrame(records)
        assert properties.shift_failures(rows, {("XS1", "ate_t5"): 1}) == []
        assert len(properties.shift_failures(rows, {("XS1", "ate_t5"): -1})) == 1
        assert len(properties.shift_failures(rows, {("XS2", "ate_t5"): 1})) == 1

    def test_the_run_shows_every_declared_shift(self) -> None:
        from tests.studies import deep_ltmle_stack_properties as properties

        path = study.STUDY.artifacts / "property-replicates.parquet"
        if not path.exists():
            pytest.skip("the property phase has not run")
        rows = pd.read_parquet(path)
        rows = rows[rows["property"] == properties.FAMILY]
        assert rows["replicate"].nunique() == study.DECLARED_REPLICATES
        assert properties.shift_failures(rows) == []
