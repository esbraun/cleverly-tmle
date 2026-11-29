"""The declared constants of ``two-phase-tmle`` (X7 study S1), recomputed.

Each number here was fixed before any declared run. The quadrature constants are recomputed and
checked against an independent Monte Carlo at 10^6; the predicted readings of the controls are
computed from the exact law, never copied from a run. The checks that read the sizing pilot
(``tests/studies/two_phase_tmle_pilot.csv``) skip until the pilot has run. The declared seeds
are only computed, never drawn from.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from cleverly._support import point_key
from tests.studies import _two_phase_tmle_law as law
from tests.studies import mtp_study_tools as tools
from tests.studies import two_phase_tmle as study
from tests.studies import two_phase_tmle_pilot as pilot
from tests.studies import two_phase_tmle_properties as properties
from tests.studies import two_phase_tmle_small as small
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
    params = booster.sampling_learner.get_params()
    assert isinstance(booster.sampling_learner, HistGradientBoostingClassifier)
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


def test_the_support_rows_match_the_augmented_arms_alone() -> None:
    rows = dict(zip(law.FAMILIES, study.support_rows(), strict=True))
    for family in law.FAMILIES:
        frame = law.draw(family, 400, 4)
        for arm in ("augmented_declared", "reweighted_declared", "complete_case"):
            result, _ = law.fit(arm, family, frame, 7)
            key = point_key(result.estimator, result.data, tuple(result.estimates))
            assert rows[family].matches(*key) == arm.startswith("augmented_"), (family, arm)
            other = rows["case_cohort" if family == "shift" else "shift"]
            assert not other.matches(*key), (family, arm)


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
    assert study.STUDY.pending_reference == "txshift" and study.STUDY.reference is None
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
    assert properties.at_target(tools.C_FIT) == 3_600 == properties.CALIBRATION_REPLICATES
    p = float(tools.cell_pass(np.array([1.0]), 3_200, tools.C_FIT)[0])
    assert p**8 < tools.FAMILY_TARGET
    assert properties.CALIBRATION_REPLICATES <= properties.CALIBRATION_REPLICATES_CEILING


def test_a_heavy_tailed_pilot_runs_at_the_ceiling_and_a_departure_is_extended() -> None:
    cells = list(study.CALIBRATION_LABELS)
    heavy = properties.calibration_count(dict.fromkeys(cells, 1.0), dict.fromkeys(cells, 1.6))
    assert heavy["declared"] == properties.CALIBRATION_REPLICATES_CEILING
    ratios = {**dict.fromkeys(cells, 1.0), cells[0]: 1.06}
    sized = properties.calibration_count(ratios, dict.fromkeys(cells, 1.0))
    assert sized["declared"] == 3_600 and sized["extend"] == [cells[0]]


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
    assert (frame["draws"] >= pilot.PILOT_DRAWS).all()


def test_the_calibration_count_meets_the_pilot_rule() -> None:
    frame = _pilot().loc[list(study.CALIBRATION_LABELS)]
    sized = properties.calibration_count(frame["se_ratio"].to_dict(), frame["implied_c"].to_dict())
    assert not sized["extend"], f"extend the pilot of {sized['extend']} ({sized})"
    assert sized["declared"] == properties.CALIBRATION_REPLICATES, (
        f"set CALIBRATION_REPLICATES to {sized['declared']} before the declared run ({sized})"
    )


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


def test_the_bias_legs_are_powered_at_the_pilot_bias() -> None:
    frame = _pilot().loc[list(study.CALIBRATION_LABELS)]
    for cell, row in frame.iterrows():
        power = tools.equivalence_power(
            abs(float(row["standardized_bias"])), study.PRIMARY_REPLICATES
        )
        assert power >= 0.95, (cell, power)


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
            for r in range(2 * pilot.PILOT_DRAWS)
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
            for r in range(2 * pilot.PILOT_DRAWS)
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
