"""The declared design of the SNMM few-fold study (:mod:`tests.studies.snmm_few_folds`).

The test checks, before any run:

(a) the seed streams are the declared roots, distinct, disjoint from the cell-floor study's, and
    no two generating-unit labels share a hash;
(b) the arms and their roles: the gated arms are the shipped compositions (5 folds; 2 folds with
    the library's least repeat count), every arm has its same-learner 10-fold reference, the
    sizing family holds 288 cells, the primary drops the stratified arms, fits the witnesses at
    n = 500 only and the threshold arms only on the pilot's condition, and each arm's expected
    cells follow its role;
(c) the laws, bands and tuning are the cell-floor study's at its registered floor, and the
    tuning file is the pinned one;
(d) G1's outcomes, the conservative reading of the repeated arms, why a cell fails, and G2's
    paired reading (paired within a stream);
(e) G2's power at the at-target primary size, from the cell-floor pilot's paired 2-fold and
    10-fold fits: the unfixed witnesses fail with chance at least 0.99, and an arm with no
    offset at the witnesses' discordance passes with chance at least 0.99; the pilot's
    predictive G2 pass and the review and threshold conditions it sets;
(f) the variants (descriptives and mutation witnesses) read from the stored per-split summaries,
    and the redraw reading by kind against the reference on the same draws;
(g) the witness rules make the study inconclusive, and the actions follow from G1 and G2;
(h) the sizing: a calibrated pilot sizes at the at-target size, a departure returns to review,
    and the failure-bound pass reads the pilot's failure counts;
(i) the sharding keeps every ``(law, n)`` on one shard and covers every unit once;
(j) every arm fits once, realizes its declared folds, and leaves the library's refusal in place;
(k) the decide stage, end to end on fabricated primary chunks, under both layouts, and its
    refusal of shards drawn on another environment or another R;
(l) the committed primary reads again: its gates from ``cells_final.csv`` and the slim kept
    fits, and one gated repeated arm's cells, with its variants and its reference, from its
    kept fits.
"""

from __future__ import annotations

import json
import math
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cleverly.exceptions import MethodConfigurationError
from cleverly.longitudinal import StructuralNestedMean, structural
from tests.studies import snmm_cell_floor as floor
from tests.studies import snmm_few_folds as study
from tests.studies import snmm_few_folds_run as run
from tests.studies.evidence.inference import Interval, clopper_pearson

_FLOOR_PILOT = Path(__file__).resolve().parents[1] / "canonical" / "snmm_cell_floor" / "pilot"
_FLOOR_PRIMARY = _FLOOR_PILOT.parent / "primary"
_PRIMARY = Path(__file__).resolve().parents[1] / "canonical" / "snmm_few_folds" / "primary"


# ---------------------------------------------------------------- (a) seeds
def test_seed_streams_are_the_declared_roots_and_distinct() -> None:
    roots = [study.PILOT_SEED, study.PRIMARY_SEED, study.TOPUP_SEED, study.CONFIRM_SEED,
             study.DESIGN_SEED, study.BOOTSTRAP_SEED]  # fmt: skip
    assert roots == list(range(2026121001, 2026121007))
    assert len(set(study.STREAMS.values())) == len(study.STREAMS)
    assert not set(roots) & set(floor.STREAMS.values())
    labels = [
        f"{tag}{law}/n{n}/{band}"
        for _, tag in study.STREAMS.values()
        for law in study.LAWS
        for n in study.RECORDS
        for band in [*(b.name for b in study.BANDS), "design"]
    ]
    assert len({zlib.crc32(label.encode()) for label in labels}) == len(set(labels))
    states = [
        tuple(study.stream_seed(stream, "r04", 500, "5-10", 0).generate_state(4))
        for stream in study.STREAMS
    ]
    assert len(set(states)) == len(states)


# ---------------------------------------------------------------- (b) arms
def test_arms_and_roles() -> None:
    assert study.GATED == ("glm_k5", "spline_k5", "glm_k2_r11", "spline_k2_r11")
    assert study.REFERENCE == ("glm_k10", "spline_k10")
    assert study.WITNESS == ("glm_k2", "spline_k2")
    assert study.THRESHOLD == ("glm_k3", "spline_k3")
    assert study.STRATIFIED == ("glm_k2_strat", "spline_k2_strat")
    assert study.REPEATED == ("glm_k2_r11", "spline_k2_r11")
    # The gated arms are the compositions the library ships at its least settings.
    for name in study.SINGLE_SPLIT_GATED:
        assert study.ARM[name].n_folds == structural._MIN_SINGLE_SPLIT_FOLDS
    for name in study.REPEATED:
        assert study.ARM[name].repeats == structural._MIN_REPEATS == study.REPEATS
        assert study.ARM[name].n_folds == 2
    for arm in study.ARMS:
        assert arm.reference in study.REFERENCE
        assert study.ARM[arm.reference].learner == arm.learner
    assert len(study.family_cells()) == len(set(study.family_cells())) == 288
    assert set(study.primary_arms(500)) == set(study.ARM) - set(study.STRATIFIED)
    assert set(study.primary_arms(2_000)) == set(study.ARM) - set(study.STRATIFIED) - set(
        study.WITNESS
    )
    assert set(study.primary_arms(500, threshold=False)) == (
        set(study.ARM) - set(study.STRATIFIED) - set(study.THRESHOLD)
    )
    assert set(study.pilot_arms(2_000)) == set(study.ARM)
    assert pytest.approx(1.0 - 0.01 / 6) == study.CONFIRM_LEVEL
    laws, records = list(study.LAWS), list(study.RECORDS)
    assert study.expected_cells("glm_k2", laws, records, "primary") == 6
    assert study.expected_cells("glm_k2", laws, records, "pilot") == 12
    assert study.expected_cells("glm_k5", laws, records, "primary") == 12
    assert study.expected_cells("glm_k2_r11:draw0", laws, records, "primary") == 12


# ---------------------------------------------------------------- (c) laws and tuning
def test_laws_bands_and_tuning_are_the_cell_floor_studys() -> None:
    assert study.LAWS is floor.LAWS
    assert study.REGISTERED_FLOOR == structural.CELL_INFORMATION_FLOOR
    decision = json.loads((_FLOOR_PRIMARY / "decision.json").read_text())
    assert decision["floor"] == study.REGISTERED_FLOOR
    assert [b.name for b in study.BANDS] == ["5-10", "6-12", "8-16", "10-20"]
    assert study.tuning_hash() == study.TUNING_SHA256
    tuning = pd.read_csv(study.TUNING)
    for law, n, band in study.units():
        row = tuning.loc[(tuning["law"] == law) & (tuning["n"] == n) & (tuning["band"] == band)]
        assert len(row) == 1 and bool(row["ok"].iloc[0]), (law, n, band)


# ---------------------------------------------------------------- (d) gates
def test_g1_outcomes() -> None:
    assert study.g1_outcome((5, None), (5, None)) == study.PASS
    assert study.g1_outcome((6, None), (5, None)) == study.FOLD_DEPENDENT
    assert study.g1_outcome((8, None), (5, None)) == study.FAIL
    assert study.g1_outcome((None, None), (5, None)) == study.FAIL
    assert study.g1_outcome((None, "5-10"), (5, None)) == study.UNRESOLVED
    assert study.g1_outcome((5, None), (None, "6-12")) == study.UNRESOLVED
    assert study.g1_outcome((5, None), (None, None)) == study.NO_REFERENCE
    assert study.g1_outcome((10, None), (8, None)) == study.FOLD_DEPENDENT


def _reading(covered: int, kept: int, **extra: float) -> dict[str, float]:
    ci = clopper_pearson(covered, kept, confidence_level=study.LEVEL)
    return {"kept": kept, "covered": covered, "coverage": covered / kept,
            "coverage_low": ci.low, "coverage_high": ci.high, "failure_share": 0.0, **extra}  # fmt: skip


def test_conservative_reading_of_the_repeated_arms() -> None:
    high = _reading(2_376, 2_400, width_ratio=1.05)  # 0.99: point above 0.98
    edge = _reading(2_340, 2_400, width_ratio=1.05)  # 0.975: interval crosses 0.98
    assert floor.cell_status(high, 2_400) == study.FAIL
    assert floor.cell_status(edge, 2_400) == study.UNRESOLVED
    for arm in study.REPEATED:
        assert study.gated_status(high, 2_400, arm) == study.CONSERVATIVE
        assert study.gated_status(edge, 2_400, arm) == study.CONSERVATIVE
        # Wider than 10% over the 10-fold arm: the cell-floor rule reads it.
        wide = {**high, "width_ratio": 1.11}
        assert study.gated_status(wide, 2_400, arm) == study.FAIL
        # A short cell, or a failure share over the bound, is never conservative.
        assert study.gated_status({**high, "kept": 2_399}, 2_400, arm) == study.FAIL
        assert study.gated_status({**high, "failure_share": 0.02}, 2_400, arm) == study.FAIL
        # An under-covering cell is no conservative cell.
        low = _reading(2_200, 2_400, width_ratio=1.0)
        assert study.gated_status(low, 2_400, arm) == study.FAIL
    # A single split has no conservative reading; nor has a variant.
    for arm in [*study.SINGLE_SPLIT_GATED, study.variant_name("glm_k2_r11", "nospread")]:
        assert study.gated_status(high, 2_400, arm) == study.FAIL
    # A conservative cell passes its band.
    assert floor.band_status([study.CONSERVATIVE, study.PASS], 2, 2) == study.PASS


def _failing(reading: dict[str, float], arm: str, target: int = 2_400) -> str:
    status = study.gated_status(reading, target, arm)
    return study.fail_reason({**reading, "status": status}, target, arm)


def test_a_failing_cell_says_why() -> None:
    high = _reading(2_376, 2_400, width_ratio=1.05)
    assert _failing(high, "glm_k5") == "coverage_high"
    assert _failing({**high, "width_ratio": 1.2}, "glm_k2_r11") == "width"
    assert _failing(high, "glm_k2_r11") == ""  # conservative
    assert _failing({**high, "kept": 2_000}, "glm_k5") == "short"
    assert _failing({**high, "failure_share": 0.02}, "glm_k5") == "failure_share"
    low = _reading(2_160, 2_400)
    assert _failing(low, "glm_k5") == "coverage_low"
    assert _failing(_reading(2_280, 2_400), "glm_k5") == ""  # 0.95 passes
    # Only an under-covering cell is confirmed.
    cells = pd.DataFrame([
        {"arm": "glm_k5", "law": "r04", "n": 500, "band": "5-10", "status": study.FAIL,
         "fail_reason": reason, **_reading(covered, 2_400)}
        for reason, covered in (("failure_share", 2_100), ("coverage_low", 2_160))
    ])  # fmt: skip
    chosen = study.confirm_cells(cells, {"glm_k5": study.FAIL})
    assert list(chosen["fail_reason"]) == ["coverage_low"]
    assert study.confirm_cells(cells.iloc[:1], {"glm_k5": study.FAIL}).empty


def _pairs(arm: str, reference: str, hits_a: np.ndarray, hits_b: np.ndarray) -> pd.DataFrame:
    m = len(hits_a)
    frame = []
    for name, hits in ((arm, hits_a), (reference, hits_b)):
        frame.append(pd.DataFrame({
            "stream": "primary", "law": "r04", "n": 500, "band": "5-10", "gen_band": "5-10",
            "draw": np.arange(m),
            "arm": name, "covered": hits, "ci_lower": 0.0, "ci_upper": 1.0,
        }))  # fmt: skip
    return pd.concat(frame, ignore_index=True)


def test_g2_paired_reading() -> None:
    rng = np.random.default_rng(study.DESIGN_SEED)
    m = 40_000
    reference = (rng.random(m) < 0.95).astype(int)
    # An arm with no offset: discordant on 1,600 draws, half each way.
    same = reference.copy()
    same[np.flatnonzero(reference == 1)[:800]] = 0
    same[np.flatnonzero(reference == 0)[:800]] = 1
    reading = study.g2_reading(_pairs("glm_k5", "glm_k10", same, reference), "glm_k5")
    assert reading["pairs"] == m and reading["pass"]
    # The 2-fold offset: an arm missing 1% of the reference's hits fails.
    lost = np.where((reference == 1) & (rng.random(m) < 0.011), 0, reference)
    reading = study.g2_reading(_pairs("glm_k2", "glm_k10", lost, reference), "glm_k2")
    assert reading["difference"] == pytest.approx(-0.0105, abs=0.002)
    assert not reading["pass"]
    # Only draws both arms keep pair, and only at n = 500.
    frame = _pairs("glm_k5", "glm_k10", same, reference)
    frame.loc[frame["arm"] == "glm_k5", "n"] = 2_000
    assert study.g2_reading(frame, "glm_k5")["pairs"] == 0


def test_pairs_never_cross_streams() -> None:
    # A top-up's draw indices restart at 0: its draws pair only with its own stream's.
    hits = np.ones(4, dtype=int)
    primary = _pairs("glm_k2_r11", "glm_k10", hits, hits)
    topup = _pairs("glm_k2_r11", "glm_k10", hits, hits).assign(stream="topup")
    both = pd.concat([primary, topup.loc[topup["arm"] == "glm_k10"]], ignore_index=True)
    assert len(study.paired(both, "glm_k2_r11", "glm_k10")) == 4
    pooled = pd.concat([primary, topup], ignore_index=True)
    assert len(study.paired(pooled, "glm_k2_r11", "glm_k10")) == 8


def _floor_pilot_pairs() -> dict[str, dict[str, float]]:
    """The cell-floor pilot's paired 2-fold against 10-fold readings at n = 500."""
    kept = pd.read_csv(_FLOOR_PILOT / "kept.csv.gz", usecols=["law", "n", "band", "gen_band",
                                                                 "draw", "arm", "covered"])  # fmt: skip
    kept = kept.loc[kept["n"] == 500]
    out = {}
    for learner in ("glm", "spline"):
        a = kept.loc[kept["arm"] == f"{learner}_k2"]
        b = kept.loc[kept["arm"] == f"{learner}_k10"]
        both = a.merge(b, on=["law", "n", "band", "gen_band", "draw"])
        diff = both["covered_x"] - both["covered_y"]
        out[learner] = {"pairs": len(both), "difference": float(diff.mean()),
                        "discordant": float((diff != 0).mean())}  # fmt: skip
    return out


def test_g2_power_at_the_primary_size() -> None:
    pilot = _floor_pilot_pairs()
    for reading in pilot.values():
        assert reading["pairs"] > 9_000
    # Pilot gaps of about -0.010 (glm) and -0.016 (spline), discordant 2.6% and 5.1%.
    assert pilot["glm"]["difference"] < -0.008 and pilot["spline"]["difference"] < -0.014
    pairs = len(study.LAWS) * len(study.BANDS) * (study.at_target_replicates() or 0)
    assert pairs == 24 * 2_800
    for reading in pilot.values():
        fail = 1.0 - study.g2_pass_probability(pairs, reading["difference"], reading["discordant"])
        assert fail >= 0.99, reading
        # An arm with no offset, as discordant as the 2-fold arm, passes.
        assert study.g2_pass_probability(pairs, 0.0, reading["discordant"]) >= 0.99
    # The margin's operating point: an offset of -0.003 passes about half the time, so G2
    # tolerates offsets up to about a quarter of the 2-fold gap.
    half = study.g2_pass_probability(pairs, -0.0026, pilot["spline"]["discordant"])
    assert 0.3 < half < 0.7


def _witness_gaps(gap: dict[str, float]) -> dict[str, dict[str, float]]:
    """Every witness of :func:`~tests.studies.snmm_few_folds.pre_primary` at the 2-fold gap."""
    names = [*study.WITNESS, *(study.variant_name(a, "draw0") for a in study.REPEATED)]
    return dict.fromkeys(names, gap)


def test_the_pilots_predictive_g2_pass() -> None:
    pairs = 24 * 2_800
    pilot = 24 * floor.PILOT_KEPT
    zero = {"pairs": pilot, "difference": 0.0, "discordant": 0.026}
    # An offset read as 0 at the pilot still carries its sampling noise (SE about 0.0016).
    assert 0.95 < study.g2_predictive_pass(zero, pairs) < study.g2_pass_probability(pairs, 0.0,
                                                                                    0.026)  # fmt: skip
    gap = {"pairs": pilot, "difference": -0.0105, "discordant": 0.026}
    assert study.g2_predictive_pass(gap, pairs) < 0.01
    assert math.isnan(study.g2_predictive_pass({"pairs": 0}, pairs))
    # The pilot's conditions: a single-split gated arm below 0.8 returns to review; the
    # threshold arms enter the primary only if both predict a pass of at least 0.5.
    g2 = {**dict.fromkeys([*study.GATED, *study.THRESHOLD], zero), **_witness_gaps(gap)}
    cells = _pilot_cells(0.95).assign(draws=500, failures=0)
    plan = study.pre_primary(cells, g2, 2_800, floor.PILOT_KEPT)
    assert plan["review_before_primary"] == [] and plan["threshold_in_primary"]
    assert plan["g2_pairs_at_R"]["glm_k5"] == pairs
    assert plan["g2_predictive"]["spline_k2_r11:draw0"] < 0.01
    # A witness that would likely pass G2 (the study would end inconclusive) returns to review,
    # and so does one the pilot read no pairs for.
    for witness in ("glm_k2", "glm_k2_r11:draw0"):
        for reading in (zero, {"pairs": 0}):
            plan = study.pre_primary(cells, {**g2, witness: reading}, 2_800, floor.PILOT_KEPT)
            assert [witness in r for r in plan["review_before_primary"]] == [True]
    near = {"pairs": pilot, "difference": -0.004, "discordant": 0.05}
    plan = study.pre_primary(cells, {**g2, "spline_k5": near, "glm_k3": near}, 2_800,
                             floor.PILOT_KEPT)  # fmt: skip
    assert (
        len(plan["review_before_primary"]) == 1 and "spline_k5" in plan["review_before_primary"][0]
    )
    assert not plan["threshold_in_primary"]
    # A repeated arm's low prediction is reported, and returns nothing to review.
    plan = study.pre_primary(cells, {**g2, "glm_k2_r11": near}, 2_800, floor.PILOT_KEPT)
    assert plan["review_before_primary"] == [] and plan["g2_predictive"]["glm_k2_r11"] < 0.8


# ---------------------------------------------------------------- (f) variants
def _repeated_row(**overrides: float) -> dict[str, object]:
    row: dict[str, object] = {
        "stream": "primary", "law": "r04", "n": 500, "band": "5-10", "gen_band": "5-10",
        "draw": 0, "chunk": 0, "arm": "glm_k2_r11", "truth": 0.7, "k_eff": 6.0, "status": "ok", "credited": 0,
        "estimate": 0.8, "std_error": 0.2, "ci_lower": 0.4, "ci_upper": 1.3,
        "effective_df": 30.0, "realized_folds": 2.0, "splits": 11.0, "fold_redraws": 0.0,
        "learner_redraws": 0.0, "redrawn_splits": 0.0, "median_s2": 0.0324, "mean_estimate": 0.75,
        "mean_variance": 0.0441, "between_variance": 0.0049, "draw0_estimate": 0.95,
        "draw0_std_error": 0.18, "draw0_ci_lower": 0.6, "draw0_ci_upper": 1.3,
    }  # fmt: skip
    row.update(overrides)
    return row


def test_variants_read_the_stored_split_summaries() -> None:
    kept = pd.DataFrame([_repeated_row()])
    nospread = study.variant_rows(kept, "nospread").iloc[0]
    # sqrt(0.0324) / 0.2 = 0.9: the shipped interval shrinks about its estimate.
    assert nospread["arm"] == "glm_k2_r11:nospread"
    assert nospread["ci_lower"] == pytest.approx(0.8 - 0.4 * 0.9)
    assert nospread["ci_upper"] == pytest.approx(0.8 + 0.5 * 0.9)
    assert nospread["std_error"] == pytest.approx(0.18)
    indep = study.variant_rows(kept, "indep").iloc[0]
    assert indep["std_error"] == pytest.approx(0.18 / math.sqrt(11))
    assert indep["ci_lower"] == pytest.approx(0.8 - 0.4 * 0.9 / math.sqrt(11))
    mean = study.variant_rows(kept, "mean").iloc[0]
    assert mean["estimate"] == pytest.approx(0.75)
    assert mean["ci_lower"] == pytest.approx(0.75 - 0.4 * math.sqrt(0.0441) / 0.2)
    draw0 = study.variant_rows(kept, "draw0").iloc[0]
    assert (draw0["estimate"], draw0["ci_lower"], draw0["ci_upper"]) == (0.95, 0.6, 1.3)
    assert draw0["covered"] == 1
    between = study.variant_rows(kept, "between_df").iloc[0]
    df = (0.0324 + 0.0049) ** 2 / (0.0324**2 / 30.0 + 0.0049**2 / 10.0)
    assert between["effective_df"] == pytest.approx(df)
    # The symmetric-t baseline differs from between_df by the df alone.
    symmetric = study.variant_rows(kept, "symmetric_t").iloc[0]
    assert symmetric["effective_df"] == 30.0
    half = symmetric["ci_upper"] - 0.8
    assert symmetric["ci_lower"] == pytest.approx(0.8 - half)
    assert half == pytest.approx(stats.t.ppf(0.975, 30.0) * 0.2)
    assert between["ci_upper"] - 0.8 == pytest.approx(stats.t.ppf(0.975, df) * 0.2)
    # A missing df reads as the normal.
    normal = study.variant_rows(kept.assign(effective_df=math.nan), "symmetric_t").iloc[0]
    assert normal["ci_upper"] - 0.8 == pytest.approx(stats.norm.ppf(0.975) * 0.2)
    # A single-split arm has no variants.
    assert study.variant_rows(kept.assign(arm="glm_k5"), "nospread").empty
    with pytest.raises(ValueError, match="unknown variant"):
        study.variant_rows(kept, "spread")


def test_repeated_fit_summaries_match_the_median_rule() -> None:
    data, seed = study.draw_data("design", "r04", 500, "design", 0, -2.0)
    reading = study.fit_arm("r04", study.ARM["glm_k2_r11"], data, seed)
    assert reading["status"] == "ok", reading
    assert reading["splits"] == study.REPEATS
    assert reading["realized_folds"] == 2
    # The shipped variance is eq. 3.14: at least the median split variance.
    assert reading["std_error"] ** 2 >= reading["median_s2"] - 1e-12
    assert reading["mean_variance"] >= 0 and reading["between_variance"] >= 0
    low, high = reading["draw0_ci_lower"], reading["draw0_ci_upper"]
    assert low < reading["draw0_estimate"] < high
    assert reading["fold_redraws"] >= 0 and reading["learner_redraws"] >= 0


def test_the_redraw_reading_pairs_each_kind_with_the_reference() -> None:
    # Six repeated fits: two learner-redrawn (both miss), one fold-redrawn (hits), three clean
    # (hit); the reference misses the learner-redrawn draws too, so their difficulty is the
    # draws', not the redraw's.
    rows = pd.DataFrame([
        _repeated_row(draw=d, covered=c, fold_redraws=f, learner_redraws=r)
        for d, c, f, r in ((0, 0, 0, 1), (1, 0, 0, 2), (2, 1, 1, 0), (3, 1, 0, 0), (4, 1, 0, 0),
                           (5, 1, 0, 0))
    ])  # fmt: skip
    reference = rows.assign(arm="glm_k10", covered=[0, 0, 1, 1, 1, 1])
    reading = study.redraw_reading(rows, reference)
    assert reading["learner_redraw_share"] == pytest.approx(2 / 6)
    assert reading["learner_mean_redraws"] == pytest.approx(3 / 6)
    assert reading["coverage_learner_redrawn"] == 0.0
    assert reading["coverage_learner_clean"] == 1.0
    assert reading["learner_redraw_did"] == 0.0
    assert reading["fold_redraw_share"] == pytest.approx(1 / 6)
    assert reading["any_redraw_share"] == pytest.approx(3 / 6)
    # A redraw effect the reference does not share shows in the difference-in-differences.
    shifted = study.redraw_reading(rows, reference.assign(covered=1))
    assert shifted["learner_redraw_did"] == -1.0
    # A single split reads nothing.
    assert study.redraw_reading(rows.assign(fold_redraws=math.nan, learner_redraws=math.nan),
                                reference) == {}  # fmt: skip


# ---------------------------------------------------------------- (g) witnesses and actions
def _g2(passing: set[str]) -> dict[str, dict[str, object]]:
    arms = [*study.GATED, *study.THRESHOLD, *study.WITNESS,
            *(study.variant_name(a, v) for a in study.REPEATED for v in study.VARIANTS)]  # fmt: skip
    return {arm: {"pass": arm in passing} for arm in arms}


def _passing() -> set[str]:
    return {*study.GATED, *study.THRESHOLD}


def _indep_cells(ratio: float) -> pd.DataFrame:
    return pd.DataFrame([
        {"arm": study.variant_name(a, "indep"), "se_ratio": ratio} for a in study.REPEATED
    ])  # fmt: skip


def test_witness_rules_make_the_study_inconclusive() -> None:
    floors: dict[str, tuple[int | None, str | None]] = dict.fromkeys(study.REFERENCE, (5, None))
    g1 = {study.variant_name(a, "indep"): study.FAIL for a in study.REPEATED}
    assert study.inconclusive_reasons(g1, floors, _g2(_passing()), _indep_cells(0.3)) == []
    # An unfixed witness that passes G2.
    reasons = study.inconclusive_reasons(g1, floors, _g2(_passing() | {"glm_k2"}),
                                         _indep_cells(0.3))  # fmt: skip
    assert len(reasons) == 1 and "glm_k2" in reasons[0]
    # A draw-0 mutation that passes G2.
    draw0 = study.variant_name("spline_k2_r11", "draw0")
    assert study.inconclusive_reasons(g1, floors, _g2(_passing() | {draw0}), _indep_cells(0.3))
    # An independent-splits mutation that passes G1, or reads an SE ratio near 1.
    passing_indep = {**g1, study.variant_name("glm_k2_r11", "indep"): study.PASS}
    assert study.inconclusive_reasons(passing_indep, floors, _g2(_passing()), _indep_cells(0.3))
    assert study.inconclusive_reasons(g1, floors, _g2(_passing()), _indep_cells(0.6))
    # A reference whose floor is not the registered one.
    moved = {**floors, "spline_k10": (6, None)}
    assert study.inconclusive_reasons(g1, moved, _g2(_passing()), _indep_cells(0.3))


def test_actions_follow_from_g1_and_g2() -> None:
    every = dict.fromkeys([*study.GATED, *study.THRESHOLD], study.PASS)
    assert study.actions(every, _g2(_passing())) == {
        "single_split": "floor_5_measured", "repeated": "repeats_supported",
        "d2": "three_folds_pass",
    }  # fmt: skip
    fold = {**every, "spline_k5": study.FOLD_DEPENDENT}
    assert study.actions(fold, _g2(_passing()))["single_split"] == "fold_dependent_floor"
    failing = {**every, "spline_k5": study.FAIL}
    assert study.actions(failing, _g2(_passing()))["single_split"] == (
        "raise_single_split_floor_to_10"
    )
    offset = _g2(_passing() - {"glm_k5"})
    assert study.actions(every, offset)["single_split"] == "raise_single_split_floor_to_10"
    open_ = {**every, "glm_k2_r11": study.UNRESOLVED}
    assert study.actions(open_, _g2(_passing()))["repeated"] == "review"
    repeated_offset = _g2(_passing() - {"spline_k2_r11"})
    assert study.actions(every, repeated_offset)["repeated"] == "repeats_unsupported"
    open_three = {**every, "glm_k3": study.UNRESOLVED}
    assert study.actions(open_three, _g2(_passing()))["d2"] == "three_folds_unresolved"
    failing_three = {**open_three, "spline_k3": study.FAIL}
    assert study.actions(failing_three, _g2(_passing()))["d2"] == "three_folds_short"
    assert study.actions(every, _g2(_passing() - {"glm_k3"}))["d2"] == "three_folds_short"
    assert study.actions(every, _g2(_passing()), threshold=False)["d2"] == (
        "three_folds_short_pilot"
    )


def test_repair_credit() -> None:
    every = dict.fromkeys([*study.GATED, *study.THRESHOLD], study.PASS)
    nospread = [study.variant_name(a, "nospread") for a in study.REPEATED]
    g1 = {**every, **dict.fromkeys(nospread, study.PASS)}
    above = pd.DataFrame([{"arm": n, "coverage_high": 0.97} for n in nospread])
    g2 = _g2(_passing() | set(nospread))
    assert study.repair_credit(g1, g2, above) == "aggregation"
    # A no-spread variant that fails G2 needs the spread term.
    failed = {**g2, nospread[0]: {"pass": False, "pairs": 100}}
    assert study.repair_credit(g1, failed, above) == "spread_term"
    # One that fails G1 with a cell below nominal needs it too; one that is unresolved, or
    # fails only above nominal, says nothing.
    below = above.assign(coverage_high=[0.94, 0.97])
    failing = {**g1, nospread[0]: study.FAIL}
    assert study.repair_credit(failing, g2, below) == "spread_term"
    assert study.repair_credit(failing, g2, above) == "undetermined"
    assert study.repair_credit({**g1, nospread[0]: study.UNRESOLVED}, g2, below) == "undetermined"


# ---------------------------------------------------------------- (h) sizing
def _pilot_cells(coverage: float, kept: int = floor.PILOT_KEPT) -> pd.DataFrame:
    rows = []
    for law, n, arm, band in study.family_cells():
        covered = round(coverage * kept)
        rows.append({"law": law, "n": n, "arm": arm, "band": band, "kept": kept,
                     "covered": covered, "coverage": covered / kept})  # fmt: skip
    for law in study.LAWS:
        rows.append({"law": law, "n": 500, "arm": "glm_k2", "band": "5-10", "kept": kept,
                     "covered": 360, "coverage": 0.9})  # fmt: skip
    return pd.DataFrame(rows)


def test_sizing() -> None:
    assert study.at_target_replicates() == 2_800
    plan = study.sizing(_pilot_cells(0.95))
    assert plan["rule"] == "pooled" and plan["replicates"] == 2_800
    assert plan["family_cells"] == 288
    assert plan["family_pass"] >= floor.FAMILY_PASS
    # The unsized arms are reported, and size nothing.
    assert {g["arm"] for g in plan["reported_groups"]} == {"glm_k2"}
    # A precise departure returns to review.
    cells = _pilot_cells(0.95, kept=2_000)
    cells.loc[(cells["arm"] == "spline_k5") & (cells["law"] == "r04"), ["covered", "coverage"]] = (
        1_780,
        0.89,
    )
    plan = study.sizing(cells)
    assert plan["rule"] == "review" and plan["replicates"] is None
    assert ["spline_k5", "r04"] in plan["departed"]


def test_failure_bound_pass() -> None:
    # No failure in a group's 4,000 pilot draws: its eight cells stay within 1% at R.
    assert study.failure_bound_pass(0, 4_000, [3_500] * 8) > 0.999
    # A true rate near 0.9% (the review's probe of the repeated GLM arm before the learner
    # redraw) fails the bound in about a third of cells at 3,000 draws.
    assert study.failure_bound_pass(180, 20_000, [3_000]) < 0.8
    cells = _pilot_cells(0.95).assign(draws=500, failures=0)
    passes = study.failure_bound_passes(cells, 2_800)
    assert set(passes) == set(study.SIZED_ARMS) and min(passes.values()) > 0.999
    gap = {"pairs": 24 * floor.PILOT_KEPT, "difference": -0.0105, "discordant": 0.026}
    g2 = _witness_gaps(gap)
    plan = study.pre_primary(cells, g2, 2_800, floor.PILOT_KEPT, 0.97)
    assert plan["failure_bound_family_pass"] > 0.999
    assert plan["family_pass_with_failures"] == pytest.approx(
        0.97 * plan["failure_bound_family_pass"]
    )
    assert plan["failure_weakest"] == []

    def failure_reasons(plan: dict[str, Any]) -> list[str]:
        return [r for r in plan["review_before_primary"] if "failure" in r]

    assert failure_reasons(plan) == []
    # The gate is joint: coverage 0.96 times a failure-bound pass of 0.98 is below 0.95.
    hit = (cells["arm"] == "glm_k2_r11") & (cells["law"] == "r04")
    one = cells.copy()
    one.loc[hit & (one["band"] == "5-10") & (one["n"] == 500), "failures"] = 1
    plan = study.pre_primary(one, g2, 2_800, floor.PILOT_KEPT)
    assert plan["failure_bound_family_pass"] > study.JOINT_PASS
    assert [c["band"] for c in plan["failure_weakest"]] == ["5-10"]
    assert failure_reasons(plan) == []  # one failure in 500 draws is no evidence
    joint = study.pre_primary(
        one, g2, 2_800, floor.PILOT_KEPT, 0.95 / plan["failure_bound_family_pass"] - 0.001
    )
    assert sum("joint" in r for r in joint["review_before_primary"]) == 1
    # A hot cell the law pooling hides: 10 failures in one cell's 500 draws, none elsewhere.
    hot = cells.copy()
    hot.loc[hit & (hot["band"] == "5-10") & (hot["n"] == 500), "failures"] = 10
    plan = study.pre_primary(hot, g2, 2_800, floor.PILOT_KEPT)
    assert plan["failure_weakest"][0]["pass"] < study.CELL_FAILURE_REVIEW
    assert any("cell glm_k2_r11 r04 n=500 5-10" in r for r in plan["review_before_primary"])
    # A law whose every cell fails 0.8% of its draws returns the plan to review.
    every = cells.copy()
    every.loc[hit, "failures"] = 4
    plan = study.pre_primary(every, g2, 2_800, floor.PILOT_KEPT)
    assert plan["failure_bound_pass"]["glm_k2_r11"] < study.JOINT_PASS
    assert any("joint" in r for r in plan["review_before_primary"])


def test_cost_reads_the_tuned_yields() -> None:
    tuning = pd.read_csv(study.TUNING)
    arms = {n: study.primary_arms(n) for n in study.RECORDS}
    hours = study.cpu_hours(2_800, tuning, arms)
    pilot = study.cpu_hours(
        floor.PILOT_KEPT, tuning, {n: study.pilot_arms(n) for n in study.RECORDS}
    )
    assert 0 < pilot < hours
    assert study.cpu_hours(800, tuning, arms) == pytest.approx(
        2 * study.cpu_hours(400, tuning, arms)
    )


# ---------------------------------------------------------------- (i) shards
@pytest.mark.parametrize("total", range(1, 13))
def test_shards_cover_every_unit_once(total: int) -> None:
    bands = {band.name: 1 for band in study.BANDS}
    seen: list[tuple[str, int, str]] = []
    for index in range(1, total + 1):
        units = run.stage_units(bands, list(study.LAWS), list(study.RECORDS), study.pilot_arms,
                                None, (index, total))  # fmt: skip
        assert units or total > 12
        for law, n, _ in units:
            assert study.shard_of(law, n, total) == index
        seen.extend(units)
    assert sorted(seen) == sorted(study.units())


# ---------------------------------------------------------------- (j) fits
@pytest.mark.parametrize("arm", [a.name for a in study.ARMS])
def test_each_arm_fits_its_declared_folds(arm: str) -> None:
    data, seed = study.draw_data("design", "balanced", 500, "design", 0, 60.0)
    floor_folds = structural._MIN_SINGLE_SPLIT_FOLDS
    assert structural._ENFORCE_CELL_FLOOR
    reading = study.fit_arm("balanced", study.ARM[arm], data, seed)
    # The hook restores both floors, so the next test in this worker fits with them on.
    assert floor_folds == structural._MIN_SINGLE_SPLIT_FOLDS
    assert structural._ENFORCE_CELL_FLOOR
    assert reading["status"] == "ok", reading
    assert reading["realized_folds"] == study.ARM[arm].n_folds
    assert reading["splits"] == study.ARM[arm].repeats
    assert reading["ci_lower"] < reading["estimate"] < reading["ci_upper"]
    assert reading["interval_scale"] == "skew_t"


def test_the_library_refuses_the_hooked_arms_without_the_hook() -> None:
    data, seed = study.draw_data("design", "r04", 500, "design", 1, -2.0)
    spec = study.LAWS["r04"]
    model = StructuralNestedMean(
        dict(spec.regimens or {}), reference=spec.reference,
        blip_features=dict(spec.blip_features), n_folds=2, random_state=seed,
        **floor.learners("glm"),
    )  # fmt: skip
    with pytest.raises(MethodConfigurationError, match="folds"):
        model.fit(data, family="gaussian", **spec.columns())
    # The study classifies that refusal as a hook failure, which stops the run.
    with pytest.raises(MethodConfigurationError) as caught:
        model.fit(data, family="gaussian", **spec.columns())
    assert study.refusal_kind(caught.value) == "few_fold"


def test_stratified_split_balances_the_strata() -> None:
    from cleverly.learners.crossfit import make_folds

    data, seed = study.draw_data("design", "product", 500, "design", 2, -2.0)
    labels = study.strata(data)
    folds = make_folds(len(data), 2, stratify=labels, random_state=seed)
    for label in np.unique(labels):
        counts = np.bincount(folds.assignment[labels == label], minlength=2)
        assert abs(int(counts[0]) - int(counts[1])) <= 1, (label, counts)


# ---------------------------------------------------------------- (k) decide end to end
#: The share of the common hits each witness loses: the 2-fold offset, about -0.03.
_LOSS = 0.03


def _light_reading(group: pd.DataFrame, band: floor.Band, *, seed: int) -> dict[str, float]:
    kept, covered = len(group), int(group["covered"].sum())
    ci = clopper_pearson(covered, kept, confidence_level=study.LEVEL)
    sd = float(group["estimate"].std(ddof=1))
    return {"kept": kept, "covered": covered, "coverage": covered / kept,
            "coverage_low": ci.low, "coverage_high": ci.high,
            "se_ratio": float(group["std_error"].mean()) / sd if sd > 0 else math.nan}  # fmt: skip


def _fabricated_rows(
    stream: str, band: floor.Band, arms: list[str], draws: int, low: dict[str, float]
) -> pd.DataFrame:
    """Reps of r04 at n = 500 in one band: every arm covers on the same draws at about 0.95 (or
    at exactly ``low[arm]``, by losing its first hits, the same draws for every such arm), and the witnesses and each repeated arm's first split lose
    :data:`_LOSS` of the hits."""
    rng = np.random.default_rng([study.DESIGN_SEED, zlib.crc32(f"{stream}/{band.name}".encode())])
    truth = study.LAWS["r04"].truth
    hits = rng.random(draws) < 0.95
    loss = rng.random(draws) < _LOSS
    noise = rng.normal(0.0, 0.05, draws)
    rows = []
    for arm in arms:
        definition = study.ARM[arm]
        own = hits & ~loss if arm in study.WITNESS else hits.copy()
        if arm in low:
            # Drop the first hits until the arm covers exactly ``low[arm]``.
            drop = int(own.sum()) - round(low[arm] * draws)
            own[np.flatnonzero(own)[:drop]] = False
        for draw in range(draws):
            hit, first = bool(own[draw]), bool(hits[draw] and not loss[draw])
            # A hit sits off-centre, so the independent-splits interval (a third as wide)
            # misses it.
            estimate = truth + (0.05 if hit else 0.3) + noise[draw]
            lower, upper = (truth - 0.05, truth + 0.15) if hit else (truth + 0.2, truth + 0.4)
            rows.append({
                "stream": stream, "law": "r04", "n": 500, "gen_band": band.name, "c": 0.0,
                "chunk": draw // floor.CHUNK_DRAWS, "draw": draw, "arm": arm, "truth": truth,
                "k_eff": band.low + 0.1, "estimate": estimate, "std_error": 0.1,
                "ci_lower": lower, "ci_upper": upper, "effective_df": 30.0,
                "interval_scale": "skew_t", "realized_folds": float(definition.n_folds),
                "splits": float(definition.repeats), "fold_redraws": 0.0,
                "learner_redraws": 0.0, "redrawn_splits": 0.0,
                "median_s2": 0.0099, "mean_estimate": estimate, "mean_variance": 0.01,
                "between_variance": 0.0001, "draw0_estimate": estimate, "draw0_std_error": 0.1,
                "draw0_ci_lower": lower if first else truth + 0.2,
                "draw0_ci_upper": upper if first else truth + 0.4,
                "status": "ok", "error": "", "message": "", "seconds": 0.0,
            })  # fmt: skip
    return pd.DataFrame(rows)


def _fabricated_chunks(
    directory: Path,
    replicates: int,
    low: dict[tuple[str, str], float],
    changed: dict[str, object] | None = None,
) -> None:
    """A finished one-shard primary of r04 at n = 500, from :func:`_fabricated_rows`, drawn on
    this environment (``changed`` edits its key)."""
    (directory / "chunks").mkdir(parents=True)
    for band in study.BANDS:
        mine = {arm: c for (arm, b), c in low.items() if b == band.name}
        frame = _fabricated_rows("primary", band, list(study.primary_arms(500)), replicates, mine)
        for chunk, group in frame.groupby("chunk"):
            path = run.chunk_path(directory, "primary", ("r04", 500, band.name), int(chunk))
            group.to_csv(path, index=False, compression="gzip")
    key = {"stage": "primary", **run._environment(study.TUNING), "shard": [1, 1],
           "replicates": replicates, "threshold": True}  # fmt: skip
    (directory / "run.json").write_text(json.dumps({"key": {**key, **(changed or {})}}))
    (directory / "done.json").write_text("{}")


def _fabricated_draws(
    directory: Path,
    stream: str,
    bands: dict[str, int],
    tuning: pd.DataFrame,
    arms_for: dict[tuple[str, int, str], list[str]],
    jobs: int,
    *,
    credit: bool = True,
    store: Path | None = None,
) -> pd.DataFrame:
    """A ``draw_cells`` for the top-up and the confirmation: calibrated reps, no fits."""
    frames = [
        _fabricated_rows(stream, floor.band_named(band), arms, bands[band], {})
        for (_, _, band), arms in arms_for.items()
    ]
    rows = pd.concat(frames, ignore_index=True)
    rows["covered"] = floor.shipped_covered(rows).astype(int)
    rows["wald_covered"] = floor.wald_covered(rows).astype(int)
    return rows


def _decide(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    low: dict[tuple[str, str], float],
    *extra: str,
    changed: dict[str, object] | None = None,
) -> tuple[dict, pd.DataFrame]:
    monkeypatch.setattr(floor, "cell_reading", _light_reading)
    monkeypatch.setattr(run, "draw_cells", _fabricated_draws)
    shard = tmp_path / "primary-1"
    _fabricated_chunks(shard, 1_200, low, changed)
    out = tmp_path / "primary"
    run.main(["decide", "--smoke", "--laws", "r04", "--records", "500", "--inputs", str(shard),
              "--output", str(out), "--checkpoint", str(tmp_path / "ckpt"), "--jobs", "1",
              *extra])  # fmt: skip
    return json.loads((out / "decision.json").read_text()), pd.read_csv(out / "cells_final.csv")


def test_decide_on_fabricated_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    decision, cells = _decide(tmp_path, monkeypatch, {})
    for arm in [*study.GATED, *study.THRESHOLD]:
        assert decision["g1"][arm] == study.PASS, (arm, decision["g1"])
    assert decision["floors"]["glm_k10"] == [5, None]
    for arm in study.WITNESS:
        assert not decision["g2"][arm]["pass"]
        assert decision["g2"][arm]["difference"] == pytest.approx(-0.95 * _LOSS, abs=0.01)
    for arm in study.REPEATED:
        assert not decision["g2"][study.variant_name(arm, "draw0")]["pass"]
        assert decision["g1"][study.variant_name(arm, "indep")] == study.FAIL
    assert decision["inconclusive"] == []
    assert decision["actions"] == {"single_split": "floor_5_measured",
                                   "repeated": "repeats_supported", "d2": "three_folds_pass"}  # fmt: skip
    assert decision["return_to_review"] == []
    assert decision["topped_up_first"] == []
    assert {"glm_k2_r11:nospread", "spline_k2_r11:draw0"} <= set(cells["arm"])
    repeated = cells.loc[cells["arm"] == "glm_k2_r11"]
    assert (repeated["any_redraw_share"] == 0).all()
    assert (repeated["coverage_any_clean"] == repeated["coverage"]).all()
    assert decision["claim_scope"] == study.CLAIM_SCOPE
    assert decision["repair_credit"] in ("aggregation", "spread_term", "undetermined")
    # The slim layout: chunks and reps only in the checkpoint, their hashes in decision.json,
    # and slim kept fits, one file per arm, in the output.
    out, ckpt = tmp_path / "primary", tmp_path / "ckpt"
    assert not (out / "chunks").exists() and not (out / "reps.csv.gz").exists()
    assert (ckpt / "reps.csv.gz").exists() and len(list((ckpt / "chunks").iterdir())) == 4 * 60
    record = run.checkpoint_record(ckpt, "slim")
    assert decision["checkpoint"] == record and record["chunks"] == 4 * 60
    assert not (out / "kept.csv.gz").exists()
    files = sorted((out / "kept").glob("*.csv.gz"))
    assert [f.name.removesuffix(".csv.gz") for f in files] == sorted(study.primary_arms(500))
    kept = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    assert {"message", "error", "truth", "c", "seconds"}.isdisjoint(kept.columns)
    assert {"stream", "draw", "arm", "estimate", "ci_lower", "covered", "median_s2"} <= set(
        kept.columns
    )


def test_gzip_bytes_depend_only_on_the_rows(tmp_path: Path) -> None:
    frame = pd.DataFrame({"a": [1.0, 2.5]})
    run._write_gz(frame, tmp_path / "x.csv.gz")
    first = (tmp_path / "x.csv.gz").read_bytes()
    run._write_gz(frame, tmp_path / "x.csv.gz")
    assert (tmp_path / "x.csv.gz").read_bytes() == first


def test_decide_refuses_another_environment_or_r(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    libraries = {**run._environment(study.TUNING)["libraries"], "numpy": "0.0"}
    with pytest.raises(SystemExit, match="libraries"):
        _decide(tmp_path / "a", monkeypatch, {}, changed={"libraries": libraries})
    with pytest.raises(SystemExit, match="tuning"):
        _decide(tmp_path / "b", monkeypatch, {}, changed={"tuning": "0" * 64})
    sizing = tmp_path / "sizing.json"
    sizing.write_text(json.dumps({"family_cells": 288, "replicates": 2_800,
                                  "threshold_in_primary": True}))  # fmt: skip
    with pytest.raises(SystemExit, match="R = 1200"):
        _decide(tmp_path / "c", monkeypatch, {}, "--sizing", str(sizing))


def test_decide_tops_up_and_confirms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Unresolved cells of a 5-fold and a repeated arm and of their references, low on the same
    # draws (so no offset), resolve on their calibrated top-ups; a repeated cell's top-up also
    # draws its reference, which the conservative reading pairs with it.
    low = {("spline_k5", "5-10"): 0.935, ("spline_k10", "5-10"): 0.935,
           ("glm_k2_r11", "6-12"): 0.935, ("glm_k10", "6-12"): 0.935}  # fmt: skip
    decision, cells = _decide(tmp_path / "a", monkeypatch, low)
    assert {(r["arm"], r["band"]) for r in decision["topped_up_first"]} == set(low)
    assert all(r["status"] == study.PASS for r in decision["topped_up_final"])
    assert decision["actions"]["single_split"] == "floor_5_measured"
    assert decision["return_to_review"] == []
    topped = cells.loc[(cells["arm"] == "spline_k5") & (cells["band"] == "5-10")].iloc[0]
    assert topped["kept"] == 1_200 + floor.TOPUP_KEPT
    # A failing 5-fold band: G1 reads K = 6, one step above the reference (fold-dependent), and
    # the band's offset fails G2, so the single-split floor rises; the failing cell is confirmed
    # on calibrated draws, which do not confirm: review.
    decision, _ = _decide(tmp_path / "b", monkeypatch, {("glm_k5", "5-10"): 0.90},
                          "--layout", "full")  # fmt: skip
    assert decision["g1"]["glm_k5"] == study.FOLD_DEPENDENT
    assert not decision["g2"]["glm_k5"]["pass"]
    assert decision["actions"]["single_split"] == "raise_single_split_floor_to_10"
    assert [r["arm"] for r in decision["confirmed"]] == ["glm_k5"]
    assert decision["confirmed"][0]["kept"] == study.CONFIRM_KEPT
    assert not decision["confirmed"][0]["confirmed"]
    assert any("confirm" in reason for reason in decision["return_to_review"])
    assert [r["fail_reason"] for r in decision["failing_cells"]] == ["coverage_low"]
    # The full layout keeps everything under the output.
    assert (tmp_path / "b" / "primary" / "reps.csv.gz").exists()
    assert (tmp_path / "b" / "primary" / "chunks").is_dir()


# ---------------------------------------------------------------- (l) the committed primary
def _same_g2(read: dict[str, Any], recorded: dict[str, Any]) -> bool:
    return read.keys() == recorded.keys() and all(
        math.isclose(read[k], recorded[k], rel_tol=1e-12, abs_tol=1e-15)
        if isinstance(recorded[k], float)
        else read[k] == recorded[k]
        for k in recorded
    )


def test_the_committed_decision_reads_again() -> None:
    """G1, G2, the witnesses, the actions and the repair credit, from the committed cells and
    the slim kept fits, are the ones ``decision.json`` records."""
    decision = json.loads((_PRIMARY / "decision.json").read_text())
    threshold = decision["threshold_in_primary"]
    read = json.loads(json.dumps(run.reread_decision(_PRIMARY, threshold), default=run._json))
    for key in ("floors", "g1", "actions", "inconclusive", "repair_credit"):
        assert read[key] == decision[key], key
    assert read["g2"].keys() == decision["g2"].keys()
    for arm, recorded in decision["g2"].items():
        assert _same_g2(read["g2"][arm], recorded), arm
    assert decision["return_to_review"] == []


#: The columns the cell rule and the gates read: they must match exactly.
_DECISIVE = ["kept", "covered", "status", "fail_reason", "failures", "refused", "draws"]


def test_a_committed_repeated_arm_reads_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """``glm_k2_r11``, its variants (the ``draw0`` and ``indep`` witnesses among them) and its
    reference ``glm_k10`` read again from their slim kept fits as ``cells_final.csv`` holds
    them.

    One law at a time keeps the read inside the memory gate.  The SE-ratio bootstrap, which
    gates nothing and holds most of the cost, is left out: ``se_ratio_low`` and
    ``se_ratio_high`` are not compared.  A descriptive of the ``mean`` variant reads the
    10-digit ``mean_estimate``, hence the relative tolerance on the other floats.
    """
    monkeypatch.setattr(floor, "se_ratio_interval",
                        lambda *args, **kwargs: Interval(math.nan, math.nan))  # fmt: skip
    kept = run.reread_kept(_PRIMARY, ["glm_k10", "glm_k2_r11"])
    shares = run.committed_shares(_PRIMARY)
    replicates = json.loads((_PRIMARY / "decision.json").read_text())["replicates"]
    read = pd.concat(
        [run.readings(group, replicates, pd.DataFrame(), shares=shares)
         for _, group in kept.groupby("law", sort=True)],
        ignore_index=True,
    )  # fmt: skip
    del kept
    cells = pd.read_csv(_PRIMARY / "cells_final.csv")
    names = ["glm_k10", "glm_k2_r11", *(study.variant_name("glm_k2_r11", v)
                                        for v in study.VARIANTS)]  # fmt: skip
    cells = cells.loc[cells["arm"].isin(names)]
    expected = len(names) * len(study.LAWS) * len(study.RECORDS) * len(study.BANDS)
    assert len(read) == len(cells) == expected
    both = read.merge(cells, on=["law", "n", "arm", "band"], suffixes=("", "_committed"))
    assert len(both) == len(read)
    compared = [c for c in read.columns if f"{c}_committed" in both
                and c not in ("se_ratio_low", "se_ratio_high")]  # fmt: skip
    assert set(_DECISIVE) <= set(compared)
    for column in compared:
        mine, theirs = both[column], both[f"{column}_committed"]
        if column in _DECISIVE or not pd.api.types.is_numeric_dtype(theirs):
            assert (mine.fillna("").astype(str) == theirs.fillna("").astype(str)).all(), column
        else:
            assert np.allclose(mine.astype(float), theirs.astype(float), rtol=1e-6, atol=1e-12,
                               equal_nan=True), column  # fmt: skip
