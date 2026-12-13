"""The declaration of ``deep-ltmle-crossfit`` (X94 part (c), study S-c), before any run.

The law's committed truths, its rates and positivity budget, the arms and cells, the X
mutations, the nuisance-error reading, the pilot's parts and readings on synthetic rows, the
refusal of an unsized run, the declaration recomputed from the committed pilot and the run's
paired shifts (each skipped until it exists), and, where PyTorch is installed, that the shared
fold networks equal fresh ones.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cleverly.learners.torch.transformer import JointPredictions
from tests.studies import deep_ltmle_crossfit as study
from tests.studies import deep_ltmle_crossfit_pilot as pilot
from tests.studies import deep_ltmle_crossfit_properties as properties
from tests.studies.evidence.property_verdicts import COVERAGE_CONTROLS, DIAGNOSTIC_ROLE
from tests.studies.evidence.seeds import replicate_seed

RNG = np.random.default_rng(20261130)


class TestTheLaw:
    def test_the_committed_truths_agree_with_a_fresh_million(self) -> None:
        fresh = study.truths(n=1_000_000, seed=study.TRUTH_SEED + 1)
        for name, (value, se) in study.TRUTH_WITH_SE.items():
            fresh_value, fresh_se = fresh[name]
            assert abs(fresh_value - value) < 5.0 * np.hypot(se, fresh_se), name

    def test_the_end_of_follow_up_truths_are_the_plans(self) -> None:
        for name, value in study.PLAN_TRUTHS.items():
            assert study.TRUTH[name] == pytest.approx(value, abs=1e-3)

    def test_the_rates_per_node_are_the_plans(self) -> None:
        frame = study.sample(200_000, 3)
        for t in range(1, study.N_NODES + 1):
            reached = frame[f"C{t}"].notna()
            censored = float((frame.loc[reached, f"C{t}"] == 0).mean())
            stayed = frame[f"C{t}"] == 1.0
            first = stayed & (frame[f"Y{t - 1}"] != 1.0) if t > 1 else stayed
            event = float((frame.loc[first, f"Y{t}"] == 1.0).mean())
            assert 0.015 < censored < 0.025, t
            assert 0.05 < event < 0.07, t

    def test_about_one_in_eight_followers_leaves_each_regimen_at_each_node(self) -> None:
        frame = study.sample(200_000, 5)
        for t in range(2, study.N_NODES + 1):
            before = frame[f"A{t - 1}"].to_numpy()
            now = frame[f"A{t}"].to_numpy()
            both = ~np.isnan(now)
            for arm in (0.0, 1.0):
                kept = both & (before == arm)
                left = float(np.mean(now[kept] != arm))
                assert 0.05 < left < 0.20, (t, arm, left)

    @pytest.mark.parametrize("treatment", ["true", "wrong"])
    def test_the_positivity_budget_holds(self, treatment: str) -> None:
        budget = study.positivity_budget(400_000, 7, treatment)
        for label, reading in budget.items():
            assert reading["below_bound_mass"] < 0.01, (label, reading)
            assert 0.25 < reading["followers"] < 0.35, (label, reading)
            assert reading["ess_per_unit"] > 0.15, (label, reading)

    def test_the_mechanism_columns_are_the_laws(self) -> None:
        frame = study.sample(5_000, 9)
        g1 = 1.0 / (
            1.0
            + np.exp(
                -study.treatment_logit(
                    1,
                    frame["L1"].to_numpy(),
                    np.zeros(5_000),
                    study.f_of(frame[["W1", "W2", "W3"]].to_numpy()),
                )
            )
        )
        np.testing.assert_allclose(frame["_g1"].to_numpy(), g1)
        assert np.all(np.isfinite(frame[[*study.TRUE_G, *study.WRONG_G, *study.RETENTION]]))


class TestTheDeclaration:
    def test_every_arm_reports_every_target(self) -> None:
        cells = properties.declared_cells()
        assert len(cells) == len(study.TARGETS) * len(study.ARMS)
        assert {cell.cell for cell in cells} >= set(
            study.STUDY.property_cells["interval_calibration"]
        )

    def test_the_roles_follow_the_arms(self) -> None:
        roles = {(cell.cell.rsplit("__", 1)[1], cell.role) for cell in properties.declared_cells()}
        assert ("joint_default", "positive") in roles
        assert ("joint_declared", "positive") in roles
        assert ("shipped_declared", DIAGNOSTIC_ROLE) in roles
        assert ("wrong_treatment", DIAGNOSTIC_ROLE) in roles
        # No pilot has selected a gate, so every control cell is a diagnostic.
        assert frozenset() == study.X_GATED
        assert study.SHIFT_GATED == {}
        for kind in ("observed_pass_control", "observed_pass_k_control"):
            assert (kind, DIAGNOSTIC_ROLE) in roles

    def test_each_control_reads_against_its_host(self) -> None:
        assert study.CONTROL_BASE == {"X1": "M", "X2": "M", "XK1": "K", "XK2": "K"}
        for label, base in study.CONTROL_BASE.items():
            arm, host = study.ARMS[label], study.ARMS[base]
            assert (arm.treatment, arm.censoring, arm.network) == (
                host.treatment,
                host.censoring,
                host.network,
            )
            assert arm.mutation in study.MUTATIONS

    def test_the_control_kinds_are_coverage_controls(self) -> None:
        kinds = {properties.KIND[label] for label in study.CONTROL_ARMS}
        assert kinds <= set(COVERAGE_CONTROLS)
        assert len(kinds) == len(study.CONTROL_ARMS)

    def test_an_unsized_run_is_refused(self) -> None:
        assert study.DECLARED_REPLICATES is None
        with pytest.raises(RuntimeError, match="declared and not sized"):
            properties.generate_property_rows()

    def test_the_streams_are_disjoint(self) -> None:
        draws = range(50)
        samples = [
            {replicate_seed(study.STUDY, study.SCENARIO, r) for r in draws},
            {properties.sample_seed(r) for r in draws},
            {pilot.pilot_seed(r) for r in draws},
            {pilot.pilot_seed(10_000 + r) for r in draws},
        ]
        fits = [
            {study.fit_seed(r) for r in draws},
            {properties.fit_seed(r) for r in draws},
            {pilot.pilot_fit_seed(r) for r in draws},
            {pilot.pilot_fit_seed(10_000 + r) for r in draws},
        ]
        for groups in (samples, fits, [set().union(*samples), set().union(*fits)]):
            assert sum(len(group) for group in groups) == len(set().union(*groups))

    def test_the_at_target_count_is_declared(self) -> None:
        assert pilot.at_target_replicates(2 * len(study.TARGETS)) == study.AT_TARGET_REPLICATES
        assert study.PRIMARY_REPLICATES == 1_000
        assert study.EXTENSION_DRAWS % pilot.CHUNK == 0
        assert study.PILOT_DRAWS % pilot.CHUNK == 0
        assert pilot.CHUNK % 4 == 0

    def test_the_shards_cover_every_key_once(self) -> None:
        for total in (2, 3, 4):
            held = [
                key
                for i in range(1, total + 1)
                for key in properties.shard_payloads((i, total), 10)
            ]
            assert held == properties.payloads(10)
            primary = [r for i in range(1, total + 1) for r in properties.block(i, total, 7)]
            assert primary == list(range(7))


class TestTheWarnings:
    def test_the_counts_sort_the_warnings_by_kind(self) -> None:
        from cleverly.exceptions import ConvergenceWarning, PositivityWarning

        caught = [
            warnings.WarningMessage(message, category, "f", 1)
            for message, category in (
                ("Cumulative mechanism truncation exceeded 5% of scored rows", PositivityWarning),
                ("Cumulative mechanism truncation exceeded 5% of scored rows", PositivityWarning),
                ("the mechanism cannot fit", PositivityWarning),
                ("did not converge", ConvergenceWarning),
            )
        ]
        assert study.warning_counts(caught) == {
            "bound_warnings": 2,
            "positivity_warnings": 1,
            "other_warnings": 1,
        }


class TestTheNuisanceError:
    def _fitted(self, frame: pd.DataFrame, q: np.ndarray) -> list[tuple]:
        n = len(frame)
        predictions = JointPredictions(
            q_observed=q,
            q_regimen=q,
            treatment=frame[study.TRUE_G].to_numpy(),
            censoring=1.0 - frame[study.RETENTION].to_numpy(),
            treatment_regimen=np.zeros((2, n, study.N_NODES)),
            censoring_regimen=np.zeros((2, n, study.N_NODES)),
        )
        everyone = np.arange(n)
        return [(everyone, everyone, None, predictions)]

    def test_the_law_reads_no_error_and_a_shifted_read_does(self) -> None:
        frame = study.sample(600, 21)
        law, _ = study.law_q(frame, paths=4_000, seed=1)
        exact = study.nuisance_errors(frame, self._fitted(frame, law), paths=1_000, seed=2)
        assert exact["g_error"] == 0.0
        assert exact["c_error"] == 0.0
        assert max(exact["q_error"].values()) < 0.01, exact
        [(_, _, _, shifted)] = study.shifted_read(self._fitted(frame, law), study.HORIZONS)
        broken = study.nuisance_errors(
            frame, [(np.arange(600), np.arange(600), None, shifted)], paths=1_000, seed=2
        )
        assert min(broken["q_error"].values()) > 3 * max(exact["q_error"].values()), broken

    def test_the_law_covers_the_rows_at_risk_only(self) -> None:
        frame = study.sample(400, 22)
        law, noise = study.law_q(frame, paths=50, seed=1)
        always = frame[study.COLUMNS["treatment"]].to_numpy()
        # Node 2 of "always": rows that reached node 2 and were treated at node 1.
        at_risk = ~np.isnan(always[:, 1]) & (always[:, 0] == 1.0)
        np.testing.assert_array_equal(~np.isnan(law[0, 0, :, 1]), at_risk)
        assert np.all(np.isnan(law[:, 0, :, 3:]))
        assert np.all(noise[~np.isnan(law)] >= 0.0)
        assert np.all((law[~np.isnan(law)] > 0.0) & (law[~np.isnan(law)] < 1.0))


def _synthetic_rows(
    draws: int, shift: float, x_coverage: float, *, ratio: float = 1.0, n: int = 2_000
) -> pd.DataFrame:
    """Pilot rows with J and K at SE ratio ``ratio``, and each control shifted from its host
    by ``shift``."""
    rng = np.random.default_rng(3)
    rows = []
    for replicate in range(draws):
        common = {base: rng.normal(size=len(study.TARGETS)) for base in ("M", "K")}
        for i, (target, estimand) in enumerate(study.TARGETS.items()):
            truth = study.TRUTH[estimand]
            draws_of = {}
            for arm in study.ARMS:
                se = 0.02
                host = study.CONTROL_BASE.get(arm, arm)
                noise = common[host][i] if host in common else rng.normal()
                estimate = truth + se * noise
                if arm in study.CONTROL_ARMS:
                    estimate += shift + 1e-4 * rng.normal()
                draws_of[arm] = estimate
                covered = (
                    int(rng.uniform() < x_coverage)
                    if arm in study.CONTROL_ARMS
                    else int(abs(estimate - truth) < 1.96 * se)
                )
                rows.append(
                    {
                        "replicate": replicate,
                        "n": n,
                        "arm": arm,
                        "target": target,
                        "truth": truth,
                        "estimate": estimate,
                        "std_error": se * ratio if arm in study.GATED_ARMS else se,
                        "covered": covered,
                        "seconds": 1.0,
                    }
                )
    return pd.DataFrame(rows)


class TestThePilotReading:
    def test_a_shifted_control_with_low_coverage_is_gated(self) -> None:
        gates = pilot.select_gates(_synthetic_rows(200, 0.05, 0.3), 3_600)
        assert gates["gated"].all() and gates["shift_gated"].all()
        assert (gates["shift_power"] > 0.99).all()
        assert (gates["shift_sign"] == 1).all()
        assert set(zip(gates["arm"], gates["base"], strict=True)) == set(study.CONTROL_BASE.items())

    def test_each_shift_is_read_against_its_own_host(self) -> None:
        rows = _synthetic_rows(200, 0.05, 0.3)
        # Move M and the controls it hosts away from K: only a read against the declared host
        # keeps every shift at 0.05.
        moved = rows["arm"].isin(["M", "X1", "X2"])
        rows.loc[moved, "estimate"] += 0.5
        gates = pilot.select_gates(rows, 3_600)
        np.testing.assert_allclose(gates["shift_mean"], 0.05, atol=1e-3)

    def test_a_control_that_covers_is_shift_gated_only(self) -> None:
        gates = pilot.select_gates(_synthetic_rows(200, -0.05, 0.95), 3_600)
        assert not gates["gated"].any()
        assert gates["shift_gated"].all()
        assert (gates["shift_sign"] == -1).all()

    def test_no_shift_refuses_the_declaration(self) -> None:
        with pytest.raises(RuntimeError, match="paired-shift floor"):
            pilot.declare(_synthetic_rows(1_600, 0.0, 0.3))

    def test_a_calibrated_pilot_declares_at_least_the_at_target_count(self) -> None:
        report = pilot.declare(_synthetic_rows(1_600, 0.05, 0.3))
        assert report["status"] == "declare"
        size = report["sizing"]
        # A 400-draw pilot of twelve rows cannot size the family by the pooled rule, so the
        # rule is at target, and the extension does not switch it.
        assert size["rule"] == "at_target"
        assert size["R"] == study.AT_TARGET_REPLICATES and size["family_wise"] >= 0.95
        assert report["declared_replicates"] == size["R"]
        assert report["x_gated"] == frozenset(
            (arm, target) for arm in study.CONTROL_ARMS for target in study.TARGETS
        )
        assert set(report["shift_gated"].values()) == {1}

    def test_a_row_off_target_extends_the_pilot_then_is_diagnosed(self) -> None:
        early = pilot.declare(_synthetic_rows(400, 0.05, 0.3, ratio=1.10))
        assert early["status"] == "extend"
        assert early["sizing"]["rule"] == "at_target"
        assert early["next"] == {"start": 400, "draws": study.EXTENSION_DRAWS - 400}
        late = pilot.declare(_synthetic_rows(study.EXTENSION_DRAWS, 0.05, 0.3, ratio=1.10))
        assert late["status"] == "diagnose"
        assert "declared_replicates" not in late

    def test_the_shift_bound_is_floored_at_zero(self) -> None:
        assert pilot.shift_power(0.0, 1.0, 10_000) < 0.01
        assert pilot.upper_coverage(400, 400) == 1.0

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            (lambda rows: pd.concat([rows, rows[rows["replicate"] == 3]]), "more than once"),
            (lambda rows: rows[rows["replicate"] != 5], "miss replicates"),
            (lambda rows: rows.assign(n=np.where(rows["replicate"] == 0, 300, 2_000)), "mix"),
            (lambda rows: rows.drop(index=rows.index[:1]), "in part"),
        ],
    )
    def test_the_declaration_refuses_rows_that_are_not_one_pilot(
        self, change: Callable[[pd.DataFrame], pd.DataFrame], match: str
    ) -> None:
        rows = change(_synthetic_rows(12, 0.05, 0.3))
        with pytest.raises(RuntimeError, match=match):
            pilot.declare(rows)


class TestThePilotParts:
    """The review's probe of the parts (design review B3), on a stub fit."""

    @staticmethod
    def _stub(calls: list[tuple[int, int]]) -> Callable[..., list[dict]]:
        def fit(replicate: int, n: int = 2_000, network: object = None) -> list[dict]:
            calls.append((replicate, n))
            return [
                {"replicate": replicate, "n": n, "arm": arm, "target": target, "estimate": 0.0}
                for target in study.TARGETS
                for arm in study.ARMS
            ]

        return fit

    def test_an_extension_fits_only_its_own_draws(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[int, int]] = []
        monkeypatch.setattr(pilot, "draw_rows", self._stub(calls))
        first = pilot.run_parts(400, root=tmp_path)
        assert sorted(set(first["replicate"])) == list(range(400))
        calls.clear()
        extension = pilot.run_parts(1_200, start=400, root=tmp_path)
        assert sorted(set(extension["replicate"])) == list(range(400, 1_600))
        assert sorted(r for r, _ in calls) == list(range(400, 1_600))
        calls.clear()
        again = pilot.run_parts(1_200, start=400, root=tmp_path)
        assert calls == [] and list(again["replicate"]) == list(extension["replicate"])
        assert pilot.check_rows(pilot.load_rows(tmp_path)) == 1_600

    def test_a_smoke_at_another_n_is_not_reused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[int, int]] = []
        monkeypatch.setattr(pilot, "draw_rows", self._stub(calls))
        pilot.run_parts(80, root=tmp_path, n=300)
        calls.clear()
        rows = pilot.run_parts(80, root=tmp_path)
        assert set(rows["n"]) == {2_000}
        assert calls == [(r, 2_000) for r in range(80)]
        assert set(pilot.load_rows(tmp_path, n=300)["n"]) == {300}

    def test_a_misplaced_part_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pilot, "draw_rows", self._stub([]))
        pilot.run_parts(40, root=tmp_path)
        source = pilot.part_path(tmp_path, 2_000, 0)
        source.rename(pilot.part_path(tmp_path, 2_000, 40))
        with pytest.raises(RuntimeError, match="does not hold exactly draws 40"):
            pilot.run_parts(40, start=40, root=tmp_path)

    @pytest.mark.parametrize(("start", "draws"), [(10, 40), (0, 50), (0, 0)])
    def test_a_span_off_the_parts_is_refused(self, start: int, draws: int) -> None:
        with pytest.raises(SystemExit, match="multiples of 40"):
            pilot.run_parts(draws, start=start, root=None)

    def test_a_smoke_does_not_write_into_the_repository(self) -> None:
        with pytest.raises(SystemExit, match="outside the repository"):
            pilot._guard(pilot.PILOT_HOME, 300)


class TestTheShardedDriver:
    def test_the_shards_partition_the_runs_checkpoints(self) -> None:
        from tests.canonical.deep_ltmle_crossfit import regenerate

        every = regenerate.checkpoint_files(6, None)
        for total in (2, 4):
            held = [
                path
                for index in range(1, total + 1)
                for path in regenerate.checkpoint_files(6, (index, total))
            ]
            assert sorted(held) == sorted(every) and len(set(held)) == len(held)

    @pytest.mark.parametrize("text", ["1/1", "0/4", "5/4", "two"])
    def test_a_malformed_shard_is_refused(self, text: str) -> None:
        from tests.canonical.deep_ltmle_crossfit import regenerate

        with pytest.raises(SystemExit, match="refused"):
            regenerate.parse_shard(text)

    def test_the_merge_refuses_a_gap_and_an_incomplete_shard(self, tmp_path: Path) -> None:
        import json

        from tests.canonical import regenerate as driver
        from tests.canonical.deep_ltmle_crossfit import regenerate

        key = {"git": {"head": "abc"}, "declaration": "d"}
        directories = []
        for index, complete in ((1, False), (2, True)):
            directory = tmp_path / f"shard{index}"
            directory.mkdir()
            record = {
                "shard": f"{index}/3",
                "index": index,
                "total": 3,
                "head": "abc",
                "key": driver.digest(key),
                "run_key": driver.canonical(key),
                "complete": complete,
                "declared": False,
            }
            (directory / regenerate.SHARD_FILE).write_text(json.dumps(record))
            directories.append(directory)
        reasons = regenerate.merge_refusals(directories, key, 6, declared=False)
        assert any("incomplete" in reason for reason in reasons)
        assert any("gap" in reason for reason in reasons)


class TestAFailedFit:
    def test_a_failed_arm_costs_its_rows_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from types import SimpleNamespace

        def fit_arm(label: str, frame: pd.DataFrame, seed: int, **_: object) -> object:
            if label == "K0":
                raise RuntimeError("quasibinomial IRLS did not converge")
            # The pilot reads the plug-in pair, defined also where a fit withholds (X164-F5).
            value = SimpleNamespace(psi=0.1, plugin_std_error=0.02, plugin_interval=(0.06, 0.14))
            return dict.fromkeys(study.ESTIMANDS, value)

        monkeypatch.setattr(study, "fit_arm", fit_arm)
        rows = pd.DataFrame(pilot.draw_rows(0, n=200))
        assert len(rows) == pilot.ROWS_PER_DRAW
        failed = rows[rows["arm"] == "K0"]
        assert failed["estimate"].isna().all() and failed["covered"].isna().all()
        assert failed["error"].str.contains("did not converge").all()
        assert rows.loc[rows["arm"] != "K0", "estimate"].notna().all()
        # No network trained, so the nuisance error is missing, not invented.
        assert rows["q_error"].isna().all()
        ratios = pilot.se_ratios(rows)
        assert (ratios.loc[ratios["arm"] == "K0", "failed"] == 1).all()


class _Estimate:
    """An estimate with the accessors a replicate row reads."""

    def __init__(self, psi: float) -> None:
        self.psi = psi
        self.std_error = self.plugin_std_error = 0.02
        self.ci = self.plugin_interval = (psi - 0.04, psi + 0.04)

    def _plugin_pvalue(self) -> float:
        return 0.5


def _failing_k0(label: str, frame: pd.DataFrame, seed: int, **_: object) -> dict[str, _Estimate]:
    """Every arm returns its truths except K0, whose quasibinomial fit fails on replicate 1."""
    if label == "K0" and seed == properties.fit_seed(1):
        from tests.studies.fractional_glm import QuasiBinomialConvergenceError

        raise QuasiBinomialConvergenceError("quasibinomial IRLS did not converge")
    return {name: _Estimate(value) for name, value in study.TRUTH.items()}


class TestAFailedDiagnosticArm:
    """A K0 failure costs K0's cells that replicate, and never the gated arms' draw."""

    def test_a_k0_failure_costs_k0_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.studies.evidence import replication

        monkeypatch.setattr(study, "fit_arm", _failing_k0)
        with replication.recording(study.IMPLEMENTATION) as recorded:
            rows = properties.generate_property_rows(n_jobs=1, budget=3)
        failures = recorded.failures
        assert failures is not None and len(failures) == 1
        lost = set(str(failures["scenarios"].iloc[0]).split(";"))
        assert lost == {f"{properties.FAMILY}/{properties.cell('K0', t)}" for t in study.TARGETS}
        assert "did not converge" in str(failures["message"].iloc[0])
        kinds = rows["cell"].str.rsplit("__", n=1).str[1]
        held = rows.assign(kind=kinds).groupby("kind")["replicate"].nunique()
        assert held["joint_default"] == held["joint_declared"] == 3
        assert held["shipped_declared"] == 2

    def test_control_one_key_per_draw_drops_j(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The control: the earlier one-key-per-draw loop loses J's rows with K0's."""
        from tests.studies.evidence import replication

        monkeypatch.setattr(study, "fit_arm", _failing_k0)

        def whole_draw(key: tuple[int, int, int], frame: pd.DataFrame) -> list[dict]:
            fits = {
                arm: study.fit_arm(arm, frame, properties.fit_seed(key[0])) for arm in study.ARMS
            }
            return properties.rows_of(fits, key[0], key[2], key[1])

        def cells_of(key: tuple[int, int, int]) -> list[str]:
            return [
                f"{properties.FAMILY}/{properties.cell(arm, target)}"
                for target in study.TARGETS
                for arm in study.ARMS
            ]

        with replication.recording(study.IMPLEMENTATION) as recorded:
            outcomes = replication.fit_properties(
                properties.payloads(3, n=200),
                whole_draw,
                cells_of=cells_of,
                cell_of=lambda key: cells_of(key)[0],
                replicate_of=lambda key: key[0],
                n_jobs=1,
                draw=lambda key: study.sample(key[1], properties.sample_seed(key[0])),
                checkpoint=None,
            )
        failures = recorded.failures
        assert failures is not None
        lost = set(str(failures["scenarios"].iloc[0]).split(";"))
        assert f"{properties.FAMILY}/{properties.cell('J', 'ate_t5')}" in lost
        rows = pd.DataFrame([row for value in outcomes for row in value])
        assert rows.loc[rows["cell"] == properties.cell("J", "ate_t5"), "replicate"].nunique() == 2

    def test_a_harness_error_stops_the_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken(label: str, frame: pd.DataFrame, seed: int, **_: object) -> object:
            raise TypeError("a harness defect")

        monkeypatch.setattr(study, "fit_arm", broken)
        with pytest.raises(TypeError, match="harness defect"):
            properties.fit_draw((0, 200, 1))


class TestTheCommittedEvidence:
    """The declaration recomputed from the committed pilot, and the run's paired shifts."""

    def test_the_declaration_is_the_committed_pilots(self) -> None:
        if not (pilot.PILOT_HOME / f"n{study.PRIMARY_N}").exists():
            assert study.DECLARED_REPLICATES is None, "a declared count needs the committed pilot"
            assert not study.SHIFT_GATED and not study.X_GATED
            pytest.skip("the pilot has not run")
        report = pilot.declare(pilot.load_rows())
        if report["status"] != "declare":
            assert study.DECLARED_REPLICATES is None, report["status"]
            return
        assert report["declared_replicates"] == study.DECLARED_REPLICATES
        assert report["shift_gated"] == study.SHIFT_GATED
        assert report["x_gated"] == study.X_GATED

    def test_the_run_shows_every_declared_shift(self) -> None:
        path = study.STUDY.artifacts / "property-replicates.parquet"
        if not path.exists():
            pytest.skip("the property phase has not run")
        rows = pd.read_parquet(path)
        assert rows["replicate"].nunique() == study.DECLARED_REPLICATES
        assert study.SHIFT_GATED, "a run needs a shift-gated control"
        assert properties.shift_failures(rows) == []

    def test_the_shift_check_fails_a_wrong_sign_and_a_null_shift(self) -> None:
        rng = np.random.default_rng(8)
        records = []
        for replicate in range(400):
            base = rng.normal()
            for arm, value in (
                ("M", base),
                ("X1", base + 0.02 + 0.01 * rng.normal()),
                ("X2", base),
            ):
                records.append(
                    {
                        "cell": properties.cell(arm, "ate_t5"),
                        "replicate": replicate,
                        "estimate": value,
                    }
                )
        rows = pd.DataFrame(records)
        assert properties.shift_failures(rows, {("X1", "ate_t5"): 1}) == []
        assert len(properties.shift_failures(rows, {("X1", "ate_t5"): -1})) == 1
        assert len(properties.shift_failures(rows, {("X2", "ate_t5"): 1})) == 1


@pytest.mark.torch
def test_the_shared_networks_equal_fresh_ones() -> None:
    """Plan 5.1: K re-targeting J's memoized networks equals K fitting its own, bitwise."""
    from tests.unit._torch_support import import_torch

    import_torch()
    from cleverly.learners.torch import TDTransformer

    network = TDTransformer(max_epochs=2, d_model=8, n_heads=2, n_layers=1, d_ff=16)
    for seed in range(3):
        frame = study.sample(300, 100 + seed)
        shared = study.fit_all(frame, seed, arms=("J", "K"), network=network)["K"]
        fresh = study.fit_arm("K", frame, seed, network=network)
        for name in study.ESTIMANDS:
            assert shared[name].psi == fresh[name].psi
            assert shared[name].std_error == fresh[name].std_error


@pytest.mark.torch
def test_each_arm_fits_a_small_draw() -> None:
    from tests.unit._torch_support import import_torch

    import_torch()
    from cleverly.learners.torch import TDTransformer

    network = TDTransformer(max_epochs=2, d_model=8, n_heads=2, n_layers=1, d_ff=16)
    frame = study.sample(300, 11)
    counts: dict[str, dict[str, int]] = {}
    fits = study.fit_all(frame, 4, network=network, counts=counts)
    rows = properties.rows_of(fits, replicate=0, requested=1, n=300, counts=counts)
    assert len(rows) == len(study.TARGETS) * len(study.ARMS)
    assert all(set(study.WARNING_COLUMNS) <= set(row) for row in rows)
    moved = {
        arm: fits[arm][study.ESTIMANDS[-1]].psi != fits[base][study.ESTIMANDS[-1]].psi
        for arm, base in study.CONTROL_BASE.items()
    }
    assert all(moved.values()), moved


@pytest.mark.torch
def test_a_pilot_draw_records_the_nuisance_error() -> None:
    from tests.unit._torch_support import import_torch

    import_torch()
    from cleverly.learners.torch import TDTransformer

    network = TDTransformer(max_epochs=2, d_model=8, n_heads=2, n_layers=1, d_ff=16)
    rows = pd.DataFrame(pilot.draw_rows(0, n=300, network=network))
    assert len(rows) == pilot.ROWS_PER_DRAW
    joint = rows[rows["arm"] == "J"]
    for column in pilot.NUISANCE_COLUMNS:
        assert joint[column].between(0.0, 1.0).all(), column
        assert rows.loc[rows["arm"] != "J", column].isna().all(), column
    assert (rows[list(study.WARNING_COLUMNS)] >= 0).all().all()
