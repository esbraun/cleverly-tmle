"""The declaration of ``deep-ltmle-crossfit`` (X94 part (c), study S-c), before any run.

The law's committed truths, its rates and positivity budget, the arms and cells, the X
mutations, the pilot's readings on synthetic rows, the refusal of an unsized run, and, where
PyTorch is installed, that the shared fold networks equal fresh ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cleverly.learners.torch.transformer import JointPredictions
from tests.studies import deep_ltmle_crossfit as study
from tests.studies import deep_ltmle_crossfit_pilot as pilot
from tests.studies import deep_ltmle_crossfit_properties as properties
from tests.studies.evidence.property_verdicts import COVERAGE_CONTROLS, DIAGNOSTIC_ROLE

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
        # No pilot has selected a gate, so every X cell is a diagnostic.
        assert frozenset() == study.X_GATED
        assert ("observed_pass_control", DIAGNOSTIC_ROLE) in roles

    def test_the_x_kinds_are_coverage_controls(self) -> None:
        assert {"observed_pass_control", "shifted_read_control"} <= set(COVERAGE_CONTROLS)

    def test_an_unsized_run_is_refused(self) -> None:
        assert study.DECLARED_REPLICATES is None
        with pytest.raises(RuntimeError, match="declared and not sized"):
            properties.generate_property_rows()

    def test_the_streams_are_disjoint(self) -> None:
        draws = range(50)
        seeds = [
            {properties.sample_seed(r) for r in draws},
            {pilot.pilot_seed(r) for r in draws},
            {pilot.pilot_seed(10_000 + r) for r in draws},
        ]
        assert sum(len(group) for group in seeds) == len(set().union(*seeds))


def _predictions(n: int = 4) -> JointPredictions:
    shape = (2, len(study.HORIZONS), n, study.N_NODES)
    return JointPredictions(
        q_observed=RNG.uniform(size=shape),
        q_regimen=RNG.uniform(size=shape),
        treatment=RNG.uniform(size=(n, study.N_NODES)),
        censoring=RNG.uniform(size=(n, study.N_NODES)),
        treatment_regimen=RNG.uniform(size=(2, n, study.N_NODES)),
        censoring_regimen=RNG.uniform(size=(2, n, study.N_NODES)),
    )


class TestTheMutations:
    def test_x1_stitches_the_observed_pass(self) -> None:
        predictions = _predictions()
        [(_, _, _, broken)] = study.observed_pass([(0, 1, None, predictions)], study.HORIZONS)
        np.testing.assert_array_equal(broken.q_regimen, predictions.q_observed)
        np.testing.assert_array_equal(broken.treatment, predictions.treatment)

    def test_x2_reads_the_next_node_below_each_horizon(self) -> None:
        predictions = _predictions()
        [(_, _, _, broken)] = study.shifted_read([(0, 1, None, predictions)], study.HORIZONS)
        for h, horizon in enumerate(study.HORIZONS):
            for t in range(1, horizon):
                np.testing.assert_array_equal(
                    broken.q_regimen[:, h, :, t - 1], predictions.q_regimen[:, h, :, t]
                )
            np.testing.assert_array_equal(
                broken.q_regimen[:, h, :, horizon - 1], predictions.q_regimen[:, h, :, horizon - 1]
            )
        assert not np.array_equal(broken.q_regimen, predictions.q_regimen)


def _synthetic_rows(draws: int, shift: float, x_coverage: float) -> pd.DataFrame:
    """Pilot rows with calibrated J and K, and X arms shifted from M by ``shift``."""
    rng = np.random.default_rng(3)
    rows = []
    for replicate in range(draws):
        common = rng.normal(size=len(study.TARGETS))
        for i, (target, estimand) in enumerate(study.TARGETS.items()):
            truth = study.TRUTH[estimand]
            for arm in study.ARMS:
                se = 0.02
                estimate = truth + se * (common[i] if arm in ("M", "X1", "X2") else rng.normal())
                if arm in study.CONTROL_ARMS:
                    estimate += shift + 1e-4 * rng.normal()
                covered = (
                    int(rng.uniform() < x_coverage)
                    if arm in study.CONTROL_ARMS
                    else int(abs(estimate - truth) < 1.96 * se)
                )
                rows.append(
                    {
                        "replicate": replicate,
                        "arm": arm,
                        "target": target,
                        "truth": truth,
                        "estimate": estimate,
                        "std_error": se,
                        "covered": covered,
                        "seconds": 1.0,
                    }
                )
    return pd.DataFrame(rows)


class TestThePilotReading:
    def test_a_shifted_control_with_low_coverage_is_gated(self) -> None:
        gates = pilot.select_gates(_synthetic_rows(200, 0.05, 0.3), 3_200)
        assert gates["gated"].all()
        assert (gates["shift_power"] > 0.99).all()

    def test_a_control_that_covers_is_not_gated(self) -> None:
        gates = pilot.select_gates(_synthetic_rows(200, 0.05, 0.95), 3_200)
        assert not gates["gated"].any()

    def test_no_shift_refuses_the_declaration(self) -> None:
        with pytest.raises(RuntimeError, match="paired-shift floor"):
            pilot.declare(_synthetic_rows(200, 0.0, 0.3))

    def test_the_sizing_gives_a_count_and_the_gates(self) -> None:
        # A pilot of 2,000 calibrated draws sizes the run; 400 may not, and the plan then
        # asks for an extended pilot (``sizing`` returns no ``R``).
        size = pilot.sizing(_synthetic_rows(2_000, 0.05, 0.3))
        assert size["R"] is not None and size["R"] % 400 == 0
        assert size["family_wise"] >= 0.95
        assert len(size["x_gated"]) == len(study.CONTROL_ARMS) * len(study.TARGETS)

    def test_the_shift_bound_is_floored_at_zero(self) -> None:
        assert pilot.shift_power(0.0, 1.0, 10_000) < 0.01
        assert pilot.upper_coverage(400, 400) == 1.0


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
    fits = study.fit_all(frame, 4, network=network)
    rows = properties.rows_of(fits, replicate=0, requested=1, n=300)
    assert len(rows) == len(study.TARGETS) * len(study.ARMS)
    moved = {
        arm: fits[arm][study.ESTIMANDS[-1]].psi != fits["M"][study.ESTIMANDS[-1]].psi
        for arm in study.CONTROL_ARMS
    }
    assert all(moved.values()), moved
