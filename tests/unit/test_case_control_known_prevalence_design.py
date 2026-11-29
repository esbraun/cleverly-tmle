"""The declared constants of ``case-control-known-prevalence`` (X7 study S2), recomputed.

Each number here was fixed before any declared run. The quadrature constants are recomputed and
checked against an independent Monte Carlo over the population; the predicted readings of the
controls are computed from the exact law. The checks that read the sizing pilot
(``tests/studies/case_control_known_prevalence_pilot.csv``) skip until the pilot has run. The
declared seeds are only computed, never drawn from.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from cleverly._support import point_key
from tests.studies import _case_control_known_prevalence_law as law
from tests.studies import case_control_known_prevalence as study
from tests.studies import case_control_known_prevalence_pilot as pilot
from tests.studies import case_control_known_prevalence_properties as properties
from tests.studies import case_control_known_prevalence_small as small
from tests.studies import mtp_study_tools as tools
from tests.studies.evidence.registry import registered
from tests.studies.evidence.seeds import replicate_seed, stream_seed

pytestmark = pytest.mark.xdist_group("case_control_known_prevalence_design")

MC = 2_000_000


def _within(value: float, target: float, se: float, k: float = 5.0) -> bool:
    return abs(value - target) <= k * se


def _population(seed: int = 7) -> pd.DataFrame:
    return law._population(np.random.default_rng(seed), MC)


def _curves(frame: pd.DataFrame, target: str) -> np.ndarray:
    """The full-data EIF of ``target`` (``rr`` on the log scale) on population rows."""
    w1, w2, a, y = (frame[c].to_numpy() for c in ("W1", "W2", "A", "Y"))
    g = law.treatment(w1, w2)
    q1, q0 = law.outcome(law.GAMMA, 1.0, w1, w2), law.outcome(law.GAMMA, 0.0, w1, w2)
    ey1, ey0 = law.TRUTH["ey1"], law.TRUTH["ey0"]
    d1 = a / g * (y - q1) + q1 - ey1
    d0 = (1.0 - a) / (1.0 - g) * (y - q0) + q0 - ey0
    return {"ey1": d1, "ey0": d0, "ate": d1 - d0, "rr": d1 / ey1 - d0 / ey0}[target]


# ----------------------------------------------------------------------------- the law


def test_the_constants() -> None:
    gamma = law.solve_gamma()
    assert gamma == pytest.approx(law.GAMMA, abs=1e-9)
    for target, value in law.truths(gamma).items():
        assert value == pytest.approx(law.TRUTH[target], abs=1e-9), target
    for m, value in law.prevalence_given_match_exact(gamma).items():
        assert value == pytest.approx(law.PREVALENCE_GIVEN_MATCH[m], abs=1e-9), m


def test_the_constants_by_monte_carlo() -> None:
    frame = _population()
    y = frame["Y"].to_numpy()
    assert _within(float(y.mean()), law.PREVALENCE, np.sqrt(0.09 / MC))
    for m, value in law.PREVALENCE_GIVEN_MATCH.items():
        level = frame["M"].to_numpy() == m
        assert _within(float(y[level].mean()), value, np.sqrt(value * (1 - value) / level.sum()))
    w1, w2 = frame["W1"].to_numpy(), frame["W2"].to_numpy()
    q1, q0 = law.outcome(law.GAMMA, 1.0, w1, w2), law.outcome(law.GAMMA, 0.0, w1, w2)
    assert _within(float(q1.mean()), law.TRUTH["ey1"], q1.std() / np.sqrt(MC))
    assert _within(float(q0.mean()), law.TRUTH["ey0"], q0.std() / np.sqrt(MC))
    assert law.TRUTH["rr"] == pytest.approx(law.TRUTH["ey1"] / law.TRUTH["ey0"], abs=1e-9)


def test_the_set_sds_and_the_iid_ratios_by_monte_carlo() -> None:
    frame = _population(8)
    y = frame["Y"].to_numpy() == 1.0
    m = frame["M"].to_numpy()
    q0 = law.PREVALENCE
    for target in law.TARGETS:
        d = _curves(frame, target)
        for design, (kind, j) in law.DESIGNS.items():
            exact = law.set_sd(target, design)
            assert exact == pytest.approx(study.SET_SD[design, target], abs=2e-6)
            if kind == "I":
                variance = q0**2 * d[y].var() + (1 - q0) ** 2 * d[~y].var() / j
                excess = q0**2 * d[y].mean() ** 2 + (1 - q0) ** 2 * d[~y].mean() ** 2 / j
                ratio = np.sqrt((variance + excess) / variance)
                assert law.iid_row_se_ratio(target, design) == pytest.approx(
                    study.IID_SE_RATIO[design, target], abs=2e-6
                )
                assert ratio == pytest.approx(study.IID_SE_RATIO[design, target], rel=0.01)
            else:
                variance = 0.0
                for level in range(3):
                    case, control = y & (m == level), ~y & (m == level)
                    case_share, control_share = case.sum() / y.sum(), control.sum() / (~y).sum()
                    q_bar = (1 - q0) * control_share / case_share
                    m1, m0 = d[case].mean(), d[control].mean()
                    within = q0**2 * np.mean(d[case] ** 2) + 2 * q0 * q_bar * m1 * m0
                    within += q_bar**2 * (d[control].var() / j + m0**2)
                    variance += case_share * within
            assert np.sqrt(variance) == pytest.approx(exact, rel=0.01), (design, target)


def test_the_bias_limits() -> None:
    for design in study.DESIGN_I:
        for target in law.TARGETS:
            limit = law.unweighted_limit(target, design)
            bias = law.log_scale(target, limit) - law.log_scale(target, law.TRUTH[target])
            assert bias == pytest.approx(study.UNWEIGHTED_BIAS[design, target], abs=2e-6)
    for target in law.TARGETS:
        limit = law.design_i_weights_limit(target)
        bias = law.log_scale(target, limit) - law.log_scale(target, law.TRUTH[target])
        assert bias == pytest.approx(study.DESIGN_I_WEIGHTS_BIAS[target], abs=2e-6)
    # The unweighted limit at J = 1 by reweighting the population: cases by 0.5 / q0 and
    # controls by 0.5 / (1 - q0), with the phase law's outcome probability.
    frame = _population(9)
    y, w1, w2 = (frame[c].to_numpy() for c in ("Y", "W1", "W2"))
    f1, f0 = 0.5 / law.PREVALENCE, 0.5 / (1 - law.PREVALENCE)
    weight = np.where(y == 1.0, f1, f0)
    q = law.outcome(law.GAMMA, 1.0, w1, w2)
    shifted = q * f1 / (q * f1 + (1 - q) * f0)
    value = float(np.sum(weight * shifted) / weight.sum())
    assert value == pytest.approx(law.unweighted_limit("ey1", "design_i_j1"), abs=2e-3)


# ---------------------------------------------------------------------------- the draws


def test_the_designs_draw_their_counts() -> None:
    for design, (kind, j) in law.DESIGNS.items():
        frame = law.draw(design, 300, 11)
        assert int(frame["Y"].sum()) == 300 and len(frame) == 300 * (1 + j)
        cases = frame["Y"] == 1.0
        assert frame.loc[cases, "w"].sum() == pytest.approx(law.PREVALENCE)
        assert frame.loc[~cases, "w"].sum() == pytest.approx(1 - law.PREVALENCE)
        if kind == "II":
            for _, members in frame.groupby("set"):
                assert len(members) == 1 + j and members["Y"].sum() == 1.0
                assert members["M"].nunique() == 1


def test_matched_controls_follow_the_case_bands() -> None:
    frame = law.draw("design_ii_j2", 20_000, 12)
    cases = frame[frame["Y"] == 1.0]
    p_m = {
        m: law.PREVALENCE_GIVEN_MATCH[m] * float(norm.cdf(hi) - norm.cdf(lo)) / law.PREVALENCE
        for m, (lo, hi) in enumerate(zip((-np.inf, *law.CUTS), (*law.CUTS, np.inf), strict=True))
    }
    assert sum(p_m.values()) == pytest.approx(1.0, abs=1e-9)
    for m, share in p_m.items():
        observed = float((cases["M"] == m).mean())
        assert _within(observed, share, np.sqrt(share * (1 - share) / len(cases)))


# ---------------------------------------------------------------------------- the fits


def test_the_fits_are_the_declared_ones() -> None:
    primary = law.arguments("case_control", "design_i_j1")["case_control"]
    assert primary.prevalence == law.PREVALENCE and primary.prevalence_se == 0.0
    matched = law.arguments("case_control", "design_ii_j2")["case_control"]
    assert matched.matched_set == "set" and matched.matched_on == "M"
    assert dict(matched.prevalence_given_match) == law.PREVALENCE_GIVEN_MATCH
    assert law.arguments("iid_rows", "design_i_j3")["weights"] == "w"
    assert law.arguments("design_i_weights", "design_ii_j2")["weights"] == "w"
    assert "weights" not in law.arguments("unweighted", "design_i_j1")
    assert law.estimator(3).estimands == law.TARGETS


def test_the_iid_arm_reproduces_the_primary_estimate() -> None:
    frame = law.draw("design_i_j1", 300, 13)
    primary = law.fit("case_control", "design_i_j1", frame, 3)
    fixed = law.fit("iid_rows", "design_i_j1", frame, 3)
    for target in law.TARGETS:
        assert float(fixed.estimates[target].psi) == pytest.approx(
            float(primary.estimates[target].psi), rel=1e-6
        )


def test_the_support_rows_match_the_primary_arms_alone() -> None:
    rows = dict(zip(("I", "II"), study.support_rows(), strict=True))
    for design, (kind, _) in law.DESIGNS.items():
        frame = law.draw(design, 300, 14)
        for arm in law.ARMS[kind]:
            result = law.fit(arm, design, frame, 7)
            key = point_key(result.estimator, result.data, tuple(result.estimates))
            assert rows[kind].matches(*key) == (arm == study.PRIMARY_ARM), (design, arm)
            other = rows["II" if kind == "I" else "I"]
            assert not other.matches(*key), (design, arm)


# ---------------------------------------------------------------------------- the cells


def test_the_cells() -> None:
    assert set(study.SCENARIOS) == set(law.DESIGNS)
    assert len(study.CALIBRATION_LABELS) == 12
    calibration = study.PROPERTY_CELLS[study.CALIBRATION]
    bias = study.PROPERTY_CELLS[study.BIAS]
    gated_ii = sum(study.DESIGN_II_BIAS_GATED.values())
    assert len(calibration) == 12 * 3 + 8 + (4 - gated_ii)
    assert len(bias) == 8 + gated_ii
    every = [cell for design in law.DESIGNS for cell in properties._design_cells(design)]
    declared = [f"{p}/{c}" for p, cells in study.PROPERTY_CELLS.items() for c in cells]
    assert sorted(every) == sorted(declared)
    assert study.STUDY.publication_policy == "gated"
    assert study.STUDY.bias_row_families == frozenset({study.BIAS})


def test_the_iid_control_is_gated_only_where_its_ratio_leaves_the_band() -> None:
    gated = {key for key, value in study.IID_GATED.items() if value}
    assert gated == {(d, t) for d in study.DESIGN_I for t in ("ey1", "ey0")}


# --------------------------------------------------------------------------- the sizes


def test_the_calibration_count_at_target() -> None:
    assert properties.at_target(tools.C_FIT, 12) == 3_600 == properties.CALIBRATION_REPLICATES
    assert tools.per_arm_replicates([1.0] * 12, pilot.PILOT_DRAWS)["R"] is None


def test_the_controls_have_power() -> None:
    low, high = study.STUDY.margins.calibration_se_ratio
    sigma = tools.C_FIT / np.sqrt(2.0 * properties.CALIBRATION_REPLICATES)
    for key, gated in study.IID_GATED.items():
        if gated:
            ratio = study.IID_SE_RATIO[key]
            spread = ratio * sigma
            assert float(norm.cdf((ratio - high - tools.Z * spread) / spread)) >= 0.99, key
    # The noise control at one set SD: the cell's own SD, so the noisy ratio is 1 / sqrt(2).
    assert float(norm.cdf((low - tools.Z * sigma - 1 / np.sqrt(2)) / sigma)) >= 0.99
    # The unweighted bias at the primary's SD, even at 400 draws.
    for (design, target), bias in study.UNWEIGHTED_BIAS.items():
        sd = study.SET_SD[design, target] / np.sqrt(law.N1)
        assert tools.necessity_power(abs(bias) / sd, tools.R_STEP) >= 0.99, (design, target)


def test_the_design_ii_rule() -> None:
    # ey1's exact bias is 0.17 of an SD of 0.004: not a control at any declared count.
    assert not properties.design_ii_bias_gated(0.000674, 0.0039, 6_000)
    assert properties.design_ii_bias_gated(-0.001238, 0.0030, 3_600)


# --------------------------------------------------------------------------- the pilot


def _pilot() -> pd.DataFrame:
    if not pilot.PILOT_CSV.exists():
        pytest.skip("the sizing pilot has not been run")
    return pd.read_csv(pilot.PILOT_CSV).set_index("cell")


def test_a_resumed_pilot_skips_a_cut_line(tmp_path: Any) -> None:
    path = tmp_path / "pilot_design_i_j1_0_9.jsonl"
    path.write_text(json.dumps({"design": "design_i_j1", "replicate": 0}) + '\n{"design": "desi')
    assert set(pilot.read_raw(tmp_path)) == {("design_i_j1", 0)}


def test_the_calibration_count_meets_the_pilot_rule() -> None:
    frame = _pilot().loc[list(study.CALIBRATION_LABELS)]
    sized = properties.calibration_count(frame["se_ratio"].to_dict(), frame["implied_c"].to_dict())
    assert not sized["extend"], f"extend the pilot of {sized['extend']} ({sized})"
    assert sized["declared"] == properties.CALIBRATION_REPLICATES, sized


def test_the_design_ii_controls_meet_the_pilot_rule() -> None:
    frame = _pilot()
    for target in law.TARGETS:
        row = frame.loc[study.cell_label("design_i_weights", study.DESIGN_II[0], target)]
        gated = properties.design_ii_bias_gated(
            study.DESIGN_I_WEIGHTS_BIAS[target],
            float(row["estimate_sd"]),
            properties.CALIBRATION_REPLICATES,
        )
        assert study.DESIGN_II_BIAS_GATED[target] == gated, target


def test_the_unweighted_controls_have_power_at_the_pilot_spread() -> None:
    frame = _pilot()
    for (design, target), bias in study.UNWEIGHTED_BIAS.items():
        sd = float(frame.loc[study.cell_label("unweighted", design, target), "estimate_sd"])
        power = tools.necessity_power(abs(bias) / sd, properties.CALIBRATION_REPLICATES)
        assert power >= 0.99, (design, target, power)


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
    from tests.studies import two_phase_tmle, two_phase_tmle_pilot, two_phase_tmle_small

    others = {record.seed for record in _others()} | {
        record.resampling_seed for record in _others() if record.resampling_seed is not None
    }
    others |= {
        two_phase_tmle.SEED,
        two_phase_tmle.RESAMPLING_SEED,
        two_phase_tmle_small.SEED,
        two_phase_tmle_small.RESAMPLING_SEED,
        two_phase_tmle_pilot.PILOT_SEED,
        two_phase_tmle_pilot.PILOT_SEED + 1,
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
    ceiling = properties.CALIBRATION_REPLICATES_CEILING
    designs = tuple(law.DESIGNS)
    samples = (
        {
            replicate_seed(r, d, i)
            for r in (study.STUDY, small.STUDY)
            for d in designs
            for i in range(1_200)
        },
        {
            stream_seed(study.STUDY, "property_sample", study.CALIBRATION, d, i)
            for d in designs
            for i in range(ceiling)
        },
        {pilot.sample_seed(d, i) for d in designs for i in range(2 * pilot.PILOT_DRAWS)},
    )
    fits = (
        {
            stream_seed(r, "fit_seed", "primary", d, i)
            for r in (study.STUDY, small.STUDY)
            for d in designs
            for i in range(1_200)
        },
        {
            stream_seed(study.STUDY, "fit_seed", study.CALIBRATION, d, i)
            for d in designs
            for i in range(ceiling)
        },
        {pilot.fit_seed(d, i) for d in designs for i in range(2 * pilot.PILOT_DRAWS)},
    )
    for group in (samples, fits):
        assert sum(len(s) for s in group) == len(set().union(*group))


def test_the_named_streams_are_distinct_from_every_registered_study() -> None:
    labels = [("interval_calibration", "x"), ("efficiency_noise", "x")]
    records = [*_others(), study.STUDY, small.STUDY]
    seeds = [stream_seed(record, *label) for record in records for label in labels]
    assert len(set(seeds)) == len(seeds)


def test_the_small_record_is_reporting_only() -> None:
    assert small.STUDY.n == law.N1_SMALL and small.STUDY.publication_policy == "reporting"
    assert not small.STUDY.property_cells and small.STUDY.scenarios == study.STUDY.scenarios
