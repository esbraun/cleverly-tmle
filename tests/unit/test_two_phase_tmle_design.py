"""The declared constants of ``two-phase-tmle`` (X7 study S1), recomputed.

Each number here was fixed before any declared run. The quadrature constants are recomputed and
checked against an independent Monte Carlo at 10^6; the predicted readings of the controls are
computed from the exact law, never copied from a run. The checks that read the sizing pilot
(``tests/studies/two_phase_tmle_pilot.csv``) skip until the pilot has run. The declared seeds
are only computed, never drawn from.
"""

from __future__ import annotations

import dataclasses
import json
import re
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from cleverly._support import point_key
from cleverly.estimators.two_phase import MAX_TILT_STEPS
from cleverly.exceptions import DataError
from tests.studies import _two_phase_tmle_law as law
from tests.studies import mtp_study_tools as tools
from tests.studies import two_phase_tmle as study
from tests.studies import two_phase_tmle_pilot as pilot
from tests.studies import two_phase_tmle_properties as properties
from tests.studies import two_phase_tmle_small as small
from tests.studies.evidence.manifest import RECORD_CONFIGURATION_KEYS
from tests.studies.evidence.registry import registered
from tests.studies.evidence.seeds import replicate_seed, stream_seed

pytestmark = pytest.mark.xdist_group("two_phase_tmle_design")

MC = 1_000_000


def _within(value: float, target: float, se: float, k: float = 5.0) -> bool:
    return abs(value - target) <= k * se


# ----------------------------------------------------------------------------- the law


def test_the_sampling_constants_set_the_declared_shares() -> None:
    assert law.solve_shift_alpha() == pytest.approx(law.SHIFT_ALPHA, abs=1e-9)
    gamma = law.solve_case_gamma()
    assert gamma == pytest.approx(law.CASE_GAMMA, abs=1e-9)
    assert law.solve_case_alpha(gamma) == pytest.approx(law.CASE_ALPHA, abs=1e-9)
    shift = law.draw("shift", MC, 101)
    share = float(shift["C"].mean())
    assert _within(share, law.SHIFT_SHARE, np.sqrt(0.3 * 0.7 / MC))
    # The smallest sampling probability of 10^6 draws (plan Section 5: about 0.041).
    assert 0.02 < float(shift["pi"].min()) < 0.06
    case = law.draw("case_cohort", MC, 102)
    assert _within(float(case["Y"].mean()), law.CASE_PREVALENCE, np.sqrt(0.15 * 0.85 / MC))
    controls = case["Y"] == 0.0
    rate = float(case.loc[controls, "C"].mean())
    assert _within(rate, law.CASE_CONTROL_RATE, np.sqrt(0.25 * 0.75 / controls.sum()))
    assert (case.loc[case["Y"] == 1.0, "C"] == 1.0).all()
    assert float(case["C"].mean()) == pytest.approx(study.PHASE_TWO_SHARE["case_cohort"], abs=3e-3)


def test_the_truths() -> None:
    assert law.shift_truth() == pytest.approx(law.SHIFT_TRUTH, abs=1e-9)
    assert law.case_truth(law.CASE_GAMMA) == pytest.approx(law.CASE_TRUTH, abs=1e-9)
    rng = np.random.default_rng(103)
    w1, w2, w3 = rng.normal(3.0, 1.0, MC), rng.binomial(1, 0.6, MC), rng.binomial(1, 0.3, MC)
    a = law.shift_dose_mean(w2, w3) + rng.normal(size=MC)
    shifted = law.shift_outcome(a + law.DELTA, law.shift_score(w1, w2, w3))
    assert _within(float(shifted.mean()), law.SHIFT_TRUTH, float(shifted.std()) / np.sqrt(MC))
    v1, v2 = rng.normal(size=MC), rng.binomial(1, 0.5, MC)
    effect = law.case_outcome(law.CASE_GAMMA, 1.0, v1, v2) - law.case_outcome(
        law.CASE_GAMMA, 0.0, v1, v2
    )
    assert _within(float(effect.mean()), law.CASE_TRUTH, float(effect.std()) / np.sqrt(MC))


def test_the_complete_case_limits_and_bias() -> None:
    for family in law.FAMILIES:
        limit = law.complete_case_limit(family)
        assert limit == pytest.approx(study.COMPLETE_CASE_LIMIT[family], abs=2e-6)
        assert limit - law.TRUTH[family] == pytest.approx(
            study.COMPLETE_CASE_BIAS[family], abs=2e-6
        )
        sd, share = law.complete_case_sd(family)
        assert sd == pytest.approx(study.COMPLETE_CASE_SD[family], abs=2e-6)
        assert share == pytest.approx(study.PHASE_TWO_SHARE[family], abs=1e-9)
    # The phase-two functionals by Monte Carlo on the phase-two rows of 10^6 draws.
    frame = law.draw("shift", MC, 104)
    kept = {c: v.to_numpy() for c, v in frame[frame["C"] == 1.0].items()}
    s = law.shift_score(kept["W1"], kept["W2"], kept["W3"])
    up, down = (
        law.shift_sampling(law.SHIFT_ALPHA, s, 1.0),
        law.shift_sampling(law.SHIFT_ALPHA, s, 0.0),
    )
    q = law.shift_outcome(kept["A"] + law.DELTA, s)
    q2 = q * up / (q * up + (1.0 - q) * down)
    assert _within(
        float(q2.mean()), study.COMPLETE_CASE_LIMIT["shift"], q2.std() / np.sqrt(len(q2))
    )
    frame = law.draw("case_cohort", MC, 105)
    kept = {c: v.to_numpy() for c, v in frame[frame["C"] == 1.0].items()}
    down = law.case_control_sampling(law.CASE_ALPHA, kept["W1"])

    def phase_two(a: float) -> Any:
        qa = law.case_outcome(law.CASE_GAMMA, a, kept["W1"], kept["W2"])
        return qa / (qa + (1.0 - qa) * down)

    effect = phase_two(1.0) - phase_two(0.0)
    assert _within(
        float(effect.mean()),
        study.COMPLETE_CASE_LIMIT["case_cohort"],
        effect.std() / np.sqrt(len(effect)),
    )


def test_the_exact_readings() -> None:
    for family, curves in (("shift", law.shift_curves), ("case_cohort", law.case_curves)):
        exact = law.exact_readings(family)
        assert exact["efficient_sd"] == pytest.approx(study.EFFICIENT_SD[family], abs=2e-6)
        assert exact["reweighted_sd"] == pytest.approx(study.REWEIGHTED_SD[family], abs=2e-6)
        assert exact["parametric_sd"] == pytest.approx(study.PARAMETRIC_SD[family], abs=2e-6)
        assert exact["efficiency_ratio"] == pytest.approx(study.EFFICIENCY_RATIO[family], abs=2e-6)
        assert exact["parametric_se_ratio"] == pytest.approx(
            study.PARAMETRIC_SE_RATIO[family], abs=2e-6
        )
        # The same readings from 300,000 simulated curves with the exact E[D^F | V]; the
        # Monte Carlo error of an SD is under 1% there.
        simulated = law.monte_carlo_readings(curves(300_000, 106))
        for name in ("efficient_sd", "reweighted_sd", "parametric_sd"):
            assert simulated[name] == pytest.approx(exact[name], rel=0.02), (family, name)


def test_the_complete_case_sd_by_monte_carlo() -> None:
    """The shift family's complete-case curve, with the full-data ratio and the phase-two Q."""
    frame = law.draw("shift", MC, 107)
    kept = {c: v.to_numpy() for c, v in frame[frame["C"] == 1.0].items()}
    s = law.shift_score(kept["W1"], kept["W2"], kept["W3"])
    a, mu = kept["A"], law.shift_dose_mean(kept["W2"], kept["W3"])
    up, down = (
        law.shift_sampling(law.SHIFT_ALPHA, s, 1.0),
        law.shift_sampling(law.SHIFT_ALPHA, s, 0.0),
    )

    def q2(dose: Any) -> Any:
        q = law.shift_outcome(dose, s)
        return q * up / (q * up + (1.0 - q) * down)

    ratio = norm.pdf(a - law.DELTA - mu) / norm.pdf(a - mu)
    curve = ratio * (kept["Y"] - q2(a)) + q2(a + law.DELTA)
    assert float(np.std(curve)) == pytest.approx(study.COMPLETE_CASE_SD["shift"], rel=0.01)


# ---------------------------------------------------------------------------- the fits


def test_the_fits_are_the_declared_ones() -> None:
    frame = law.draw("case_cohort", 300, 1)
    declared = law.estimator("augmented_declared", "case_cohort", frame, 5)
    assert declared.arguments["sampling_probability"] == "pi"
    assert declared.arguments["certain"] == "case"
    assert declared.arguments["phase_one"] == ["W1", "Y", "case"]
    assert declared.estimator.sampling_learner is None
    parametric = law.estimator("augmented_parametric", "case_cohort", frame, 5)
    assert isinstance(parametric.estimator.sampling_learner, LogisticRegression)
    booster = law.estimator("augmented_booster", "case_cohort", frame, 5).estimator
    assert isinstance(booster.sampling_learner, HistGradientBoostingClassifier)
    params = booster.sampling_learner.get_params()
    assert {k: params[k] for k in law.BOOSTER} == law.BOOSTER and params["random_state"] == 5
    reweighted = law.estimator("reweighted_declared", "case_cohort", frame, 5)
    assert len(reweighted.frame) == int(frame["C"].sum())
    np.testing.assert_allclose(1.0 / reweighted.frame["w"], reweighted.frame["pi"])
    complete = law.estimator("complete_case", "case_cohort", frame, 5)
    assert isinstance(complete.estimator.outcome_learner, law.OffsetLogistic)
    assert "weights" not in complete.arguments
    shift = law.estimator("augmented_declared", "shift", law.draw("shift", 300, 2), 5)
    assert isinstance(shift.estimator.treatment_learner, law.OracleDoseDensity)
    assert shift.estimator.density_bins == law.DENSITY_BINS
    assert shift.arguments["phase_one"] == ["W1", "W2", "W3", "Y"]
    assert "certain" not in shift.arguments


def test_the_complete_case_outcome_model_is_correct_for_phase_two() -> None:
    """The offset column is the phase-two logit shift, so the true coefficients solve it."""
    for family in law.FAMILIES:
        frame = law.draw(family, 50, 3)
        kept = {c: v.to_numpy() for c, v in frame[frame["C"] == 1.0].items()}
        design = np.column_stack([kept[c] for c in ("A", *law._covariates(family))])
        shift = law.phase_two_logit_shift(family, design)
        if family == "shift":
            s = law.shift_score(kept["W1"], kept["W2"], kept["W3"])
            q = law.shift_outcome(kept["A"], s)
            up, down = (
                law.shift_sampling(law.SHIFT_ALPHA, s, 1.0),
                law.shift_sampling(law.SHIFT_ALPHA, s, 0.0),
            )
            q2 = q * up / (q * up + (1.0 - q) * down)
        else:
            q = law.case_outcome(law.CASE_GAMMA, kept["A"], kept["W1"], kept["W2"])
            down = law.case_control_sampling(law.CASE_ALPHA, kept["W1"])
            q2 = q / (q + (1.0 - q) * down)
        logit = lambda p: np.log(p / (1.0 - p))  # noqa: E731
        np.testing.assert_allclose(logit(q2) - logit(q), shift, atol=1e-10)


def test_the_registered_rows_are_the_declared_rows() -> None:
    """``cleverly._support_rows`` holds the rows the study declared before its run, unchanged."""
    from cleverly._support_rows import POINT_ROWS

    held = {row.id: row for row in POINT_ROWS if study.SLUG in row.evidence}
    declared = {row.id: row for row in study.support_rows()}
    assert set(held) == set(declared)
    for row_id, row in declared.items():
        assert (
            held[row_id].key,
            held[row_id].kinds,
            held[row_id].evidence,
            held[row_id].cells,
            held[row_id].stacked_score_learners,
        ) == (row.key, row.kinds, row.evidence, row.cells, row.stacked_score_learners), row_id
        assert set(row.limits) <= set(held[row_id].limits), row_id


def test_the_support_rows_match_each_augmented_route_alone() -> None:
    rows = study.support_rows()
    assert len(rows) == len(law.FAMILIES) * len(study.ROW_ROUTES) == 4
    assert sorted(arm for arms in study.ROW_ROUTES.values() for arm in arms) == sorted(law.ROUTES)
    # No row names a learner class (X129).
    assert all(not row.stacked_score_learners for row in rows)
    by_id = {row.id: row for row in rows}
    route_of = {arm: route for route, arms in study.ROW_ROUTES.items() for arm in arms}
    for family in law.FAMILIES:
        frame = law.draw(family, 400, 4)
        for arm in (*(f"augmented_{route}" for route in law.ROUTES), "reweighted_declared"):
            result, readings = law.fit(arm, family, frame, 7)
            key, learners = point_key(result.estimator, result.data, tuple(result.estimates))
            matched = {row.id for row in rows if row.matches(key, learners)}
            if arm.startswith("augmented_"):
                route = route_of[arm.removeprefix("augmented_")]
                assert matched == {study.row_id(family, route)}, (family, arm, matched)
                assert study.cell_label(arm, family) in by_id[study.row_id(family, route)].cells
                assert dict(key.options)["sampling"] == route
                # Known versus fitted is the key, not a learner: the same fit keyed on the
                # other route matches no row.
                other = "fitted" if route == "declared" else "declared"
                swapped = dataclasses.replace(
                    key,
                    options=tuple(
                        (name, other if name == "sampling" else value)
                        for name, value in key.options
                    ),
                )
                assert {row.id for row in rows if row.matches(swapped, learners)} == {
                    study.row_id(family, other)
                }
                # The harness reads the tilt on every augmented fit.
                assert 0.0 <= readings["bound_share"] < 1.0
                assert readings["sampled_at_bound"] >= 0.0
                assert 1 <= readings["tilt_steps"] <= MAX_TILT_STEPS
                assert 0.0 <= readings["tilt_score"] <= 1.0
                assert 0.0 < readings["pi_min"] <= 1.0
            else:
                assert not matched, (family, arm, matched)
                assert all(
                    np.isnan(readings[c]) for c in ("bound_share", "sampled_at_bound", "tilt_steps")
                )
                assert 0.0 < readings["pi_min"] <= 1.0
    complete, readings = law.fit("complete_case", "shift", law.draw("shift", 400, 4), 7)
    key, learners = point_key(complete.estimator, complete.data, tuple(complete.estimates))
    assert not any(row.matches(key, learners) for row in rows)
    assert all(np.isnan(readings[column]) for column in law.HARNESS)
    assert (*law.HARNESS, *law.NUISANCE) == study.HARNESS_COLUMNS


@pytest.mark.parametrize("family", law.FAMILIES)
def test_the_fitted_routes_report_their_nuisance_error(family: str) -> None:
    """The sampling fit's error against the law's pi, on the fitted-route arms only.

    The witness scales the frame's pi by 2 after the fit: every ratio halves, so the reading
    is read off the frame's truth and not off the fit itself.
    """
    frame = law.draw(family, 2000, 4)
    for arm in law.ARMS:
        result, _ = law.fit(arm, family, frame, 7)
        read = law.nuisance_error(arm, family, result, frame, 7)
        assert set(read) == set(law.NUISANCE)
        if arm.split("_", 1)[-1] not in ("parametric", "booster"):
            assert all(np.isnan(value) for value in read.values()), (family, arm)
            continue
        assert 0.0 < read["pi_rmse"] < 0.1, (family, arm, read)
        assert 0.0 < read["pi_ratio_min"] < 1.0 < read["pi_ratio_max"], (family, arm, read)
        doubled = frame.assign(pi=2.0 * frame["pi"])
        moved = law.nuisance_error(arm, family, result, doubled, 7)
        assert moved["pi_ratio_max"] == pytest.approx(read["pi_ratio_max"] / 2.0, rel=1e-12)
        assert moved["pi_rmse"] > read["pi_rmse"]


def test_the_primary_rows_carry_the_nuisance_error() -> None:
    record = dataclasses.replace(
        study.STUDY,
        scenarios={"case_cohort": study.STUDY.scenarios["case_cohort"]},
        reference_scenarios={},
        reference_replicates={},
    )
    phase = study.draw_and_fit(replicates=1, n=1000, n_jobs=1, record=record)
    rows = phase.rows.set_index("estimand")
    for arm in study.PRIMARY_ARMS:
        reading = rows.loc[study.label(arm, "case_cohort"), list(law.NUISANCE)]
        fitted = arm in ("augmented_parametric", "augmented_booster")
        assert bool(reading.notna().all()) == fitted, (arm, reading)


def test_the_harness_counts_only_the_sampled_rows_at_the_bound() -> None:
    """A nonzero witness: at n = 1,000 this case-cohort draw leaves about 10% of free rows at
    the lower bound, almost all unsampled and inert, and one sampled control there."""
    frame = law.draw("case_cohort", 1_000, 9210)
    result, readings = law.fit("augmented_declared", "case_cohort", frame, 1)
    free = int((frame["case"] == 0.0).sum())
    assert readings["bound_share"] * free > 50
    assert readings["sampled_at_bound"] == 1.0
    # Deliberate mutation: counting every free row at the bound reads the inert rows too.
    lower = result.extra["two_phase"]["sampling_bounds"][0]
    weights = np.asarray(result.data.weights)
    sampled = (frame["C"].to_numpy() == 1.0) & (frame["case"].to_numpy() == 0.0)
    assert int(np.sum(sampled & (weights >= (1.0 - 1e-9) / lower))) == 1


# ---------------------------------------------------------------------------- the cells


def test_the_cells() -> None:
    assert set(study.SCENARIOS) == set(law.FAMILIES)
    assert all(len(labels) == 4 for labels in study.SCENARIOS.values())
    assert len(study.CALIBRATION_LABELS) == 8
    assert set(study.PROPERTY_CELLS) == {study.CALIBRATION, study.BIAS}
    assert len(study.PROPERTY_CELLS[study.CALIBRATION]) == 8 * 3 + 2 + sum(
        not gated for gated in study.BOOSTER_BIAS_GATED.values()
    )
    assert len(study.PROPERTY_CELLS[study.BIAS]) == 2 + sum(study.BOOSTER_BIAS_GATED.values())
    assert set(study.EFFICIENCY_BOUNDS) == set(study.CALIBRATION_LABELS)
    assert study.STUDY.publication_policy == "gated"
    assert study.STUDY.bias_row_families == frozenset({study.BIAS})
    assert study.STUDY.reference == "txshift" and study.STUDY.pending_reference is None
    every = [cell for family in law.FAMILIES for cell in properties._family_cells(family)]
    declared = [f"{p}/{c}" for p, cells in study.PROPERTY_CELLS.items() for c in cells]
    assert sorted(every) == sorted(declared)


def test_the_parametric_control_is_gated_only_where_its_ratio_leaves_the_band() -> None:
    assert study.PARAMETRIC_GATE == study.STUDY.margins.calibration_se_ratio[1] == 1.07
    assert study.PARAMETRIC_GATED == {"shift": True, "case_cohort": False}
    assert study.parametric_cell("shift").endswith("__inflated_se_control")
    assert study.parametric_cell("case_cohort").endswith("__reported")


# --------------------------------------------------------------------------- the sizes


def test_the_primary_count() -> None:
    assert study.PRIMARY_REPLICATES == 1_200
    assert study.PRIMARY_REPLICATES % tools.R_STEP == 0


def test_neither_predictive_rule_sizes_eight_cells_on_a_400_draw_pilot() -> None:
    """The contingency of ``guide/studies.md``: the pilot SD is about half the band."""
    assert tools.pilot_sigma(pilot.PILOT_DRAWS) > 0.5 * tools.HALF
    assert tools.replicates_from_pilot([1.0] * 8, pilot.PILOT_DRAWS)["R"] is None
    assert tools.per_arm_replicates([1.0] * 8, pilot.PILOT_DRAWS)["R"] is None


def test_the_calibration_count_at_target() -> None:
    assert tools.at_target(tools.C_FIT, 8) == 3_600 == properties.CALIBRATION_REPLICATES
    p = float(tools.cell_pass(np.array([1.0]), 3_200, tools.C_FIT)[0])
    assert p**8 < tools.FAMILY_TARGET
    assert properties.CALIBRATION_REPLICATES <= properties.CALIBRATION_REPLICATES_CEILING


def test_a_heavy_tailed_pilot_runs_at_the_ceiling() -> None:
    cells = list(study.CALIBRATION_LABELS)
    heavy = properties.calibration_count(dict.fromkeys(cells, 1.0), dict.fromkeys(cells, 1.6))
    assert heavy["declared"] == properties.CALIBRATION_REPLICATES_CEILING
    ratios = {**dict.fromkeys(cells, 1.0), cells[0]: 1.06}
    sized = properties.calibration_count(ratios, dict.fromkeys(cells, 1.0))
    # The plug-in is reported: a cell at 1.06 reads far below 0.90 and moves no count.
    assert sized["declared"] == 3_600 and sized["plug_in"][cells[0]] < tools.CELL_TARGET
    assert "extend" not in sized


def _extended(**changes: dict[str, float]) -> pd.DataFrame:
    """A 2,000-draw pilot of the eight gated cells, calibrated but for ``changes``."""
    rows = {
        cell: {
            "draws": tools.EXTENDED_PILOT_DRAWS,
            "se_ratio": 1.0,
            "se_ratio_bootstrap_sd": 0.017,
            "coverage": 0.95,
            "standardized_bias": 0.0,
        }
        for cell in study.CALIBRATION_LABELS
    }
    for cell, values in changes.items():
        rows[cell].update(values)
    return pd.DataFrame.from_dict(rows, orient="index")


def test_the_pilot_exit_confirms_per_cell_with_a_bonferroni_bound() -> None:
    first, second = study.CALIBRATION_LABELS[:2]
    assert tools.confirmation_z(16) == pytest.approx(3.4205, abs=1e-4)
    assert tools.confirmed_departures(_extended()) == {"se_ratio": [], "coverage": []}
    found = tools.confirmed_departures(
        _extended(**{first: {"se_ratio": 0.93}, second: {"coverage": 0.92}})
    )
    assert found == {"se_ratio": [first], "coverage": [second]}
    # Deliberate mutation: at 2.94 SDs a departure clears a single 99% bound (2.576) but not
    # the Bonferroni bound over 16 legs, so it is not confirmed.
    assert tools.confirmed_departures(_extended(**{first: {"se_ratio": 1.05}}))["se_ratio"] == []
    assert tools.Z < 0.05 / 0.017
    # The coverage leg's exact interval: 1,880 of 2,000 holds 0.95; 1,850 does not.
    assert tools.confirmed_departures(_extended(**{first: {"coverage": 0.94}}))["coverage"] == []
    assert tools.confirmed_departures(_extended(**{first: {"coverage": 0.925}}))["coverage"] == [
        first
    ]


def test_the_bias_leg_exit() -> None:
    bound = tools.bias_leg_bound(study.PRIMARY_REPLICATES)
    assert bound == pytest.approx(0.128, abs=5e-4)
    assert tools.equivalence_power(bound, study.PRIMARY_REPLICATES) == pytest.approx(0.95)
    first, second = study.CALIBRATION_LABELS[:2]
    read = tools.bias_departures(
        _extended(**{first: {"standardized_bias": 0.14}, second: {"standardized_bias": -0.25}}),
        study.PRIMARY_REPLICATES,
    )
    # 0.14 is flagged and runs as declared; 0.25 is confirmed (0.25 - 3.0 / sqrt(2000) > 0.128).
    assert read["flagged"] == sorted([first, second]) and read["confirmed"] == [second]


def test_a_pilot_records_a_failed_arm_and_goes_on(monkeypatch: Any) -> None:
    fit = law.fit

    def failing(arm: str, family: str, frame: pd.DataFrame, seed: int) -> Any:
        if arm == "augmented_booster":
            raise DataError("the sampling tilt did not solve its score equations")
        return fit(arm, family, frame, seed)

    monkeypatch.setattr(law, "N", 400)
    monkeypatch.setattr(law, "fit", failing)
    record = pilot.one(("case_cohort", 0))
    failed = record["readings"]["augmented_booster"]
    assert failed["failed"] and failed["error"] == "DataError"
    kept = [record["readings"][arm] for arm in law.ARMS if arm != "augmented_booster"]
    assert all(not reading["failed"] for reading in kept)
    summary = pilot.arm_summary([{**failed, "replicate": 0}, {**kept[0], "replicate": 1}])
    assert summary["failures"] == 1 and summary["failure_rate"] == 0.5
    assert summary["failure_errors"] == "DataError"


#: The pilot draw on which the case-cohort booster's tilt did not solve at the old 25-step
#: cap (1.79 times its tolerance), and one on which every arm fitted.
UNSOLVED_TILT_DRAW, FITTED_DRAW = 743, 0
#: The tilt's cap when the pilot ran (385d0baf).
OLD_TILT_CAP = 25


@pytest.mark.parametrize("cap", [OLD_TILT_CAP, None])
def test_the_pilots_unsolved_tilt_solves_at_the_cap(monkeypatch: Any, cap: int | None) -> None:
    """Design review 3, M1: the pilot's one non-solve was the step cap, not the sample.

    Draw 743 at the pilot's seeds raises at the old cap and solves at :data:`MAX_TILT_STEPS`,
    within tolerance and after more steps than the old cap allowed.
    """
    from cleverly.estimators import two_phase

    frame = law.draw("case_cohort", law.N, pilot.sample_seed("case_cohort", UNSOLVED_TILT_DRAW))
    seed = pilot.fit_seed("case_cohort", UNSOLVED_TILT_DRAW)
    if cap is not None:
        monkeypatch.setattr(two_phase, "MAX_TILT_STEPS", cap)
        with pytest.raises(DataError, match=f"in {cap} steps .*1.79 times its tolerance") as raised:
            law.fit("augmented_booster", "case_cohort", frame, seed)
        # This draw has clipped rows, and the message counts them (review 4, m1).
        assert re.search(r"\d+ of \d+ rows not certain are at the lower", str(raised.value))
        return
    assert MAX_TILT_STEPS == 200
    _, readings = law.fit("augmented_booster", "case_cohort", frame, seed)
    assert OLD_TILT_CAP < readings["tilt_steps"] <= MAX_TILT_STEPS
    assert readings["tilt_score"] <= 1.0


@pytest.mark.parametrize("mutation", [False, True])
def test_an_unsolved_tilt_costs_its_replicate_and_the_run_goes_on(
    monkeypatch: Any, mutation: bool
) -> None:
    """The primary loop records the tilt's non-solve against the draw instead of stopping.

    The draw is the pilot's own failure, refit at the pilot's seeds through the declared
    primary loop on the case-cohort family, with the tilt held to the old cap so that it does
    not solve.  The mutation raises the tilt's message as the ``CapabilityError`` it once was,
    which stops the loop: the check fails if the class goes back.
    """
    from cleverly.estimators import two_phase
    from cleverly.exceptions import CapabilityError

    monkeypatch.setattr(two_phase, "MAX_TILT_STEPS", OLD_TILT_CAP)
    draws = (UNSOLVED_TILT_DRAW, FITTED_DRAW)
    monkeypatch.setattr(
        study, "replicate_seed", lambda _, family, r: pilot.sample_seed(family, draws[r])
    )
    monkeypatch.setattr(study, "stream_seed", lambda *key: pilot.fit_seed(key[-2], draws[key[-1]]))
    record = dataclasses.replace(
        study.STUDY,
        scenarios={"case_cohort": study.STUDY.scenarios["case_cohort"]},
        reference_scenarios={},
        reference_replicates={},
    )
    if mutation:
        monkeypatch.setattr(
            two_phase,
            "DataError",
            lambda message: CapabilityError.from_refusal(two_phase._invalid(message)),
        )
        with pytest.raises(CapabilityError, match="did not solve its score equations"):
            study.draw_and_fit(replicates=2, n=law.N, n_jobs=1, record=record)
        return
    phase = study.draw_and_fit(replicates=2, n=law.N, n_jobs=1, record=record)
    assert phase.failures is not None and len(phase.failures) == 1
    failure = phase.failures.iloc[0]
    assert failure["replicates"] == "0" and failure["class"] == "fitting_failure"
    assert failure["message"].startswith("DataError: The sampling tilt did not solve")
    assert set(phase.rows["replicate"]) == {1}
    assert len(phase.rows) == len(study.PRIMARY_ARMS)


def test_the_pilot_sets_every_thread_variable() -> None:
    assert set(pilot.THREAD_VARIABLES) == {
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    }


def test_the_booster_rule() -> None:
    assert not properties.booster_bias_gated(0.45, 3_600)
    assert properties.booster_bias_gated(-0.5, 3_600)
    # At 400 draws a bias of 0.5 SD is established outside 0.25 with power about 0.99.
    assert properties.booster_bias_gated(0.5, 400)


def test_the_controls_have_power() -> None:
    low, high = study.STUDY.margins.calibration_se_ratio
    r = properties.CALIBRATION_REPLICATES
    sigma = tools.C_FIT / np.sqrt(2.0 * r)
    # The shrunken control moves a calibrated ratio to 0.70.
    assert low - 0.15 > properties.SHRUNKEN_SE_FACTOR
    # The noise control: a cell whose SD is k efficient SDs reads k / sqrt(k^2 + 1). The
    # largest k of a gated cell is the reweighted arm's exact efficiency ratio (1.663).
    k = max(study.EFFICIENCY_RATIO.values())
    noisy = k / np.sqrt(k**2 + 1.0)
    assert float(norm.cdf((low - tools.Z * sigma - noisy) / sigma)) >= 0.99
    # The parametric control on the shift family: its exact ratio clears the band.
    ratio = study.PARAMETRIC_SE_RATIO["shift"]
    spread = ratio * sigma
    assert float(norm.cdf((ratio - high - tools.Z * spread) / spread)) >= 0.99
    # The complete-case bias controls, at their exact standardized bias, even at 400 draws.
    for family in law.FAMILIES:
        sd = study.COMPLETE_CASE_SD[family] / np.sqrt(law.N * study.PHASE_TWO_SHARE[family])
        z = study.COMPLETE_CASE_BIAS[family] / sd
        assert z > 3.0
        assert tools.necessity_power(z, tools.R_STEP) >= 0.999, family


# --------------------------------------------------------------------------- the pilot


def _pilot() -> pd.DataFrame:
    if not pilot.PILOT_CSV.exists():
        pytest.skip("the sizing pilot has not been run")
    return pd.read_csv(pilot.PILOT_CSV).set_index("cell")


def test_a_resumed_pilot_skips_a_cut_line(tmp_path: Any) -> None:
    path = tmp_path / "pilot_shift_0_9.jsonl"
    path.write_text(json.dumps({"family": "shift", "replicate": 0}) + '\n{"family": "shift", "repl')
    assert set(pilot.read_raw(tmp_path)) == {("shift", 0)}


def test_the_pilot_covers_every_cell() -> None:
    frame = _pilot()
    expected = {study.cell_label(arm, family) for family in law.FAMILIES for arm in law.ARMS}
    assert set(frame.index) == expected
    assert (frame["draws"] + frame["failures"] == tools.EXTENDED_PILOT_DRAWS).all()


def test_the_calibration_count_meets_the_pilot_rule() -> None:
    frame = _pilot().loc[list(study.CALIBRATION_LABELS)]
    sized = properties.calibration_count(frame["se_ratio"].to_dict(), frame["implied_c"].to_dict())
    assert sized["declared"] == properties.CALIBRATION_REPLICATES, (
        f"set CALIBRATION_REPLICATES to {sized['declared']} before the declared run ({sized})"
    )


def test_no_pilot_cell_is_a_confirmed_departure() -> None:
    confirmed = tools.confirmed_departures(_pilot().loc[list(study.CALIBRATION_LABELS)])
    assert confirmed == {"se_ratio": [], "coverage": []}, f"diagnose {confirmed} first"


def test_every_arm_fails_below_the_bound_in_the_pilot() -> None:
    frame = _pilot()
    rates = frame["failure_rate"]
    assert (rates < study.FAILURE_BOUND).all(), rates[rates >= study.FAILURE_BOUND].to_dict()
    assert (frame["tilt_score_max"].dropna() <= 1.0).all()


def test_the_booster_controls_meet_the_pilot_rule() -> None:
    frame = _pilot()
    for family in law.FAMILIES:
        row = frame.loc[study.cell_label("reweighted_booster", family)]
        gated = properties.booster_bias_gated(
            float(row["standardized_bias"]), properties.CALIBRATION_REPLICATES
        )
        assert study.BOOSTER_BIAS_GATED[family] == gated, (family, float(row["standardized_bias"]))


def test_the_noise_control_has_power_at_the_pilot_spread() -> None:
    frame = _pilot().loc[list(study.CALIBRATION_LABELS)]
    low, _ = study.STUDY.margins.calibration_se_ratio
    c = max(tools.C_FIT, *frame["implied_c"])
    sigma = c / np.sqrt(2.0 * properties.CALIBRATION_REPLICATES)
    for cell, row in frame.iterrows():
        k = float(row["efficiency_k"])
        noisy = float(row["se_ratio"]) * k / np.sqrt(k**2 + 1.0)
        assert float(norm.cdf((low - tools.Z * sigma - noisy) / sigma)) >= 0.99, (cell, k)


def test_no_pilot_bias_leg_is_a_confirmed_shortfall() -> None:
    frame = _pilot().loc[list(study.CALIBRATION_LABELS)]
    read = tools.bias_departures(frame, study.PRIMARY_REPLICATES)
    assert not read["confirmed"], f"diagnose {read['confirmed']} first ({read})"


# --------------------------------------------------------------------------- the seeds


def _others() -> list[Any]:
    mine = {study.STUDY.slug, small.STUDY.slug}
    return [record for record in registered() if record.slug not in mine]


def test_the_record_seeds_are_unused() -> None:
    others = {record.seed for record in _others()} | {
        record.resampling_seed for record in _others() if record.resampling_seed is not None
    }
    declared = {
        study.SEED,
        study.RESAMPLING_SEED,
        small.SEED,
        small.RESAMPLING_SEED,
        pilot.PILOT_SEED,
        pilot.PILOT_SEED + 1,
    }
    assert len(declared) == 6
    assert not declared & others


def test_no_drawn_seed_repeats() -> None:
    calibration = properties.CALIBRATION_REPLICATES_CEILING
    samples = (
        {
            replicate_seed(study.STUDY, family, r)
            for family in law.FAMILIES
            for r in range(study.PRIMARY_REPLICATES)
        },
        {
            replicate_seed(small.STUDY, family, r)
            for family in law.FAMILIES
            for r in range(small.PRIMARY_REPLICATES)
        },
        {
            stream_seed(study.STUDY, "property_sample", study.CALIBRATION, family, r)
            for family in law.FAMILIES
            for r in range(calibration)
        },
        {
            pilot.sample_seed(family, r)
            for family in law.FAMILIES
            for r in range(tools.EXTENDED_PILOT_DRAWS)
        },
    )
    fits = (
        {
            stream_seed(record, "fit_seed", "primary", family, r)
            for record in (study.STUDY, small.STUDY)
            for family in law.FAMILIES
            for r in range(study.PRIMARY_REPLICATES)
        },
        {
            stream_seed(study.STUDY, "fit_seed", study.CALIBRATION, family, r)
            for family in law.FAMILIES
            for r in range(calibration)
        },
        {
            pilot.fit_seed(family, r)
            for family in law.FAMILIES
            for r in range(tools.EXTENDED_PILOT_DRAWS)
        },
    )
    for group in (samples, fits):
        assert sum(len(s) for s in group) == len(set().union(*group))


def test_the_named_streams_are_distinct_from_every_registered_study() -> None:
    labels = [("interval_calibration", "x"), ("efficiency_noise", "x")]
    records = [*_others(), study.STUDY, small.STUDY]
    seeds = [stream_seed(record, *label) for record in records for label in labels]
    assert len(set(seeds)) == len(seeds)


def test_the_small_record_is_reporting_only() -> None:
    assert small.STUDY.n == law.N_SMALL and small.STUDY.publication_policy == "reporting"
    assert not small.STUDY.property_cells and small.STUDY.scenarios == study.STUDY.scenarios
    assert small.STUDY.slug != study.STUDY.slug and small.STUDY.artifacts != study.STUDY.artifacts
    # One pointer to the txshift pairing study (X7 S3) is enough: the small record names none.
    assert small.STUDY.pending_reference is None and small.STUDY.pending_reason == ""
    assert small.STUDY.comparison is None and small.STUDY.reference is None


def test_the_gated_record_declares_the_txshift_sources() -> None:
    from tests.canonical.two_phase_tmle import regenerate

    reference = regenerate.REFERENCE
    assert reference.runner_root is not None and reference.build_context is not None
    assert reference.runner == "txshift/run_txshift.R" and reference.image.endswith(":0.4.0")
    for path in (reference.runner_root / reference.runner, reference.build_context / "Dockerfile"):
        assert path.exists(), path
    assert study.STUDY.reference == "txshift"


def test_no_configuration_key_is_one_the_record_owns() -> None:
    """The manifest refuses a configuration key the record owns (the smoke found ``n``)."""
    for module in (study, small):
        assert not RECORD_CONFIGURATION_KEYS & set(module.CONFIGURATION), module.SLUG
