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
        assert reporting == {"J", "JI", "JS0", "JSm"}

    def test_each_arm_differs_from_js_in_one_setting(self) -> None:
        host = study.ARMS["JS"]
        fields = ("network", "initial", "library", "declared", "weight", "mutation")
        expected = {
            "JS0": {"weight"},
            "JSm": {"library"},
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
        mine = {pilot.pilot_seed(r) for r in range(400)} | {
            pilot.pilot_fit_seed(r) for r in range(400)
        }
        theirs = {base_pilot.pilot_seed(r) for r in range(1_600)}
        theirs |= {base_pilot.pilot_fit_seed(r) for r in range(1_600)}
        screen = set(range(7_740_000, 7_742_000))
        assert not mine & theirs and not mine & screen
        assert study.SEED != base.SEED

    def test_an_unsized_study_has_no_declared_run(self) -> None:
        assert study.DECLARED_REPLICATES is None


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


def _synthetic_rows(
    draws: int, shift: float, x_coverage: float, *, ratio: float = 1.0, toward: float = 0.0
) -> pd.DataFrame:
    """Pilot rows with JS and KS at SE ratio ``ratio``, each control shifted from JS by
    ``shift``, and JI shifted from JS by ``toward``."""
    rng = np.random.default_rng(3)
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
                        "std_error": se * ratio if arm in study.GATED_ARMS else se,
                        "covered": covered,
                        "seconds": 1.0,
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

    def test_no_xs1_or_xs2_shift_refuses_the_declaration(self) -> None:
        with pytest.raises(RuntimeError, match="paired-shift floor"):
            pilot.declare(_synthetic_rows(1_600, 0.0, 0.3))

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
