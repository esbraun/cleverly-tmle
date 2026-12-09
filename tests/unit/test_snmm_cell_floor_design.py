"""The declared design of the SNMM cell-floor study (:mod:`tests.studies.snmm_cell_floor`).

The test checks, before any run:

(a) the seed streams are distinct, and no two generating units or tuning labels share a hash;
(b) the family the rule reads jointly holds 240 cells at K = 5, 180 at 6, 120 at 8 and 60 at 10;
(c) the boundary power: at a true coverage of 0.90 a screened ``[K/2, K)`` cell reads below
    nominal with chance at least 0.90, at 0.92 a confirmed cell does, and a calibrated cell
    does neither by chance; the designed false-pass chance at 0.92 is under 0.01;
(d) the sizing: the at-target size reaches the family pass, the arm-pooled rule sizes a
    calibrated pilot, and the fallback applies only when an arm's pooled pilot is too small;
(e) the decision, boundary and failure rules, the tuning choice, the draw cap and the kept-fit
    admission on built rows;
(f) the hook exists, is on by default, and the shipped floor is a candidate;
(g) every law fits once with the floor off and reports its target and its shipped interval;
(h) at each law's thick cell every arm's estimate is unbiased to within a tenth of its SD, and
    the check fails a product law whose learners do not see ``A1 * V``.
"""

from __future__ import annotations

import dataclasses
import math
import zlib

import numpy as np
import pandas as pd
import pytest

from cleverly.longitudinal import structural
from tests.studies import snmm_cell_floor as study

#: The mutation control of (h): the product law with ``A1V`` hidden from the learners, at a
#: record and tuning value where the omitted interaction biases a GLM fit by about two SDs.
MUTATION_N = 8_000
MUTATION_VALUE = -3.0
MUTATION_DRAWS = 30


def test_seed_streams_are_distinct() -> None:
    roots = list(study.STREAMS.values())
    assert len(set(roots)) == len(roots)
    labels = [
        f"{law}/n{n}/{band}"
        for law in study.LAWS
        for n in study.RECORDS
        for band in [*(b.name for b in study.all_bands()), "thick"]
    ]
    hashes = [zlib.crc32(label.encode()) for label in labels]
    assert len(set(hashes)) == len(hashes)
    tune = [
        f"{law}/n{n}/c{value:g}"
        for law in study.LAWS
        for n in study.RECORDS
        for value in study.LAWS[law].grid(n)
    ]
    assert len({zlib.crc32(label.encode()) for label in tune}) == len(set(tune))
    # One draw on any two streams differs.
    states = [
        tuple(study.stream_seed(stream, "r04", 500, "5-10", 0).generate_state(4))
        for stream in study.STREAMS
    ]
    assert len(set(states)) == len(states)


def test_family_size() -> None:
    sizes = {k: len(study.family_cells(k)) for k in study.CANDIDATES}
    assert sizes == {5: 240, 6: 180, 8: 120, 10: 60}
    assert len(set(study.family_cells(5))) == 240


def test_boundary_power_and_false_pass() -> None:
    screen = study.boundary_power(study.BOUNDARY_KEPT, study.BOUNDARY_COVERAGE)
    assert screen >= study.BOUNDARY_POWER
    confirm = study.boundary_power(study.BOUNDARY_CONFIRM_KEPT, study.BOUNDARY_CONFIRM_COVERAGE)
    assert confirm >= study.BOUNDARY_POWER
    # A calibrated boundary cell does not read below nominal by chance.
    assert study.boundary_power(study.BOUNDARY_KEPT, study.NOMINAL) < 0.01
    assert study.boundary_power(study.BOUNDARY_CONFIRM_KEPT, study.NOMINAL) < 0.01
    assert study.false_pass(study.REPLICATE_FLOOR) < 0.01
    assert study.false_pass(study.PILOT_EXTENSION) < 0.01


def _pilot(kept: int, coverage: float = study.NOMINAL) -> pd.DataFrame:
    cells = study.family_cells(study.CANDIDATES[0])
    frame = pd.DataFrame(cells, columns=["law", "n", "arm", "band"])
    return frame.assign(kept=kept, coverage=coverage)


def test_at_target_sizing() -> None:
    family = len(study.family_cells(study.CANDIDATES[0]))
    replicates = study.at_target_replicates(family)
    assert replicates == 2_800
    assert study.cell_pass_probability(replicates, study.NOMINAL) ** family >= study.FAMILY_PASS
    lower = replicates - study.REPLICATE_STEP
    assert study.cell_pass_probability(lower, study.NOMINAL) ** family < study.FAMILY_PASS


def test_arm_pooled_sizing_and_fallback() -> None:
    # A calibrated cell's pilot SD at PILOT_KEPT is under the fallback threshold, and an arm
    # pooled over its 48 cells is far under it: the arm-pooled rule sizes the primary.
    assert math.sqrt(0.95 * 0.05 / study.PILOT_KEPT) < study.FALLBACK_SD
    plan = study.sizing(_pilot(study.PILOT_KEPT))
    assert plan["rule"] == "arm_pooled"
    assert plan["replicates"] is not None and plan["replicates"] % study.REPLICATE_STEP == 0
    assert plan["family_pass"] >= study.FAMILY_PASS
    assert {arm["arm"] for arm in plan["arms"]} == {arm.name for arm in study.ARMS}
    # An arm whose pooled pilot is small enough falls back, and its weak cells are extended.
    small = _pilot(study.PILOT_KEPT)
    small.loc[small["arm"] == "glm_k1", "kept"] = 3
    assert study.fallback_applies(small)
    weak = _pilot(study.PILOT_KEPT)
    weak.loc[0, "coverage"] = 0.93
    weak.loc[weak["arm"] == "glm_k1", "kept"] = 3
    plan = study.sizing(weak)
    assert plan["rule"] == "fallback" and plan["replicates"] == 2_800
    assert 0 in plan["extend"]


def test_decision_rule() -> None:
    names = [study.Band(float(k)).name for k in study.CANDIDATES]
    assert study.chosen_floor(dict.fromkeys(names, True)) == 5
    assert study.chosen_floor({**dict.fromkeys(names, True), "5-10": False}) == 6
    # A failing larger band blocks every smaller candidate.
    assert study.chosen_floor({**dict.fromkeys(names, True), "8-16": False}) == 10
    assert study.chosen_floor({**dict.fromkeys(names, True), "10-20": False}) is None
    assert study.returns_to_review(10, True) and study.returns_to_review(5, False)
    assert study.returns_to_review(5, True) == []
    assert study.returns_to_review(5, True, failures_ok=False)


def test_cell_rule_is_two_sided() -> None:
    reading = {"kept": 400, "lower_share": 0.6, "coverage_low": 0.93, "coverage_high": 0.97}
    assert study.cell_passes(reading, 400)
    assert not study.cell_passes({**reading, "coverage_high": 0.985}, 400)  # over-coverage
    assert not study.cell_passes({**reading, "coverage_low": 0.91}, 400)  # under-coverage
    assert not study.cell_passes({**reading, "kept": 399}, 400)  # short
    assert not study.cell_passes({**reading, "lower_share": 0.45}, 400)  # off its shape


def test_boundary_screen_and_confirmation() -> None:
    screened = pd.DataFrame(
        {
            "law": ["r04", "product", "additive"],
            "n": [500, 500, 2_000],
            "arm": ["glm_k2", "glm_k2", "glm_k1"],
            "band": "2.5-5",
            "coverage_high": [0.948, 0.97, 0.93],
        }
    )
    below = study.screened_below(screened)
    assert list(below["law"]) == ["additive", "r04"]
    target = study.BOUNDARY_CONFIRM_KEPT
    confirmed = pd.DataFrame({"kept": [target], "target": target, "coverage_high": [0.949]})
    assert study.boundary_holds(confirmed)
    assert not study.boundary_holds(confirmed.assign(kept=target - 1))  # a short confirmation
    assert not study.boundary_holds(confirmed.assign(coverage_high=0.95))
    assert not study.boundary_holds(confirmed.iloc[:0])


def test_failure_shares_count_every_failure_status() -> None:
    statuses = ["ok", "crash", "data_error", "no_estimate", "cell_rule", "fold_check", "crash"]
    rows = pd.DataFrame(
        {
            "law": "r04",
            "n": 500,
            "arm": "glm_k2",
            "gen_band": "5-10",
            "k_eff": [6.0] * 6 + [30.0],  # the last draw is out of band
            "status": statuses,
        }
    )
    boundary = rows.assign(gen_band="2.5-5", k_eff=3.0)
    shares = study.failure_shares(pd.concat([rows, boundary])).set_index("gen_band")
    assert shares.loc["5-10", "draws"] == 6 and shares.loc["5-10", "failures"] == 3
    # A boundary band below every candidate's [K, 2K) is reported and not gated.
    assert shares.loc["5-10", "gated"] and not shares.loc["2.5-5", "gated"]


def test_tune_choice_keeps_the_lower_half() -> None:
    band = study.Band(5.0)
    draws = {
        -1.0: np.array([12.0] * 10 + [6.0] * 90),  # in band 90%, all lower half
        -2.0: np.array([9.0] * 100),  # in band 100%, upper half only
    }
    choice = study.tune_choice(draws, band)
    assert choice["c"] == -1.0 and choice["ok"] == 1.0
    assert study.tune_choice({0.0: np.array([30.0] * 10)}, band)["ok"] == 0.0
    # The complement law's grid shifts its untreated level, so it runs over c >= 0.
    assert study.LAWS["complement"].grid(500).min() == 0.0
    assert study.LAWS["complement"].grid(500).max() > 0.0


def test_draw_cap_reads_the_admission() -> None:
    full = study.draw_cap(400, 0.5, 0.6)
    assert full == math.ceil(study.CAP_SLACK * 400 / (0.5 * (1 - study.FOLD_LOSS)))
    # An upper-heavy unit keeps fewer of its in-band draws, so its cap is larger.
    assert study.draw_cap(400, 0.5, 0.3) > full


def _rows(gen_band: list[str], chunk: list[int], k_eff: list[float], **extra: list) -> pd.DataFrame:
    count = len(k_eff)
    return pd.DataFrame(
        {
            "law": "r04",
            "n": 500,
            "arm": "glm_k2",
            "gen_band": gen_band,
            "chunk": chunk,
            "draw": extra.get("draw", list(range(count))),
            "k_eff": k_eff,
            "status": extra.get("status", ["ok"] * count),
        }
    )


def test_kept_rows_credit_and_stop() -> None:
    rows = _rows(
        ["5-10"] * 6,
        [0, 0, 0, 0, 1, 1],
        [5.5, 9.0, 11.0, 30.0, 6.0, 6.5],
        draw=[0, 1, 2, 3, 20, 21],
        status=["ok", "ok", "ok", "ok", "fold_check", "ok"],
    )
    kept = study.kept_rows(rows, {"5-10": 3, "10-20": 5})
    own = kept.loc[kept["band"] == "5-10"]
    assert list(own["draw"]) == [0, 1, 21]  # the refused rep is not kept
    credited = kept.loc[kept["band"] == "10-20"]
    assert list(credited["draw"]) == [2] and credited["credited"].tolist() == [1]
    # 30 lands in no declared band and is discarded; a stop at R keeps the first R.
    assert 3 not in set(kept["draw"])
    assert len(study.kept_rows(rows, {"5-10": 1, "10-20": 5}).query("band == '5-10'")) == 1


def test_kept_rows_admit_own_reps_by_the_lower_half() -> None:
    # Band [5, 10): the lower half is [5, 7.5).  An own upper-half rep is admitted only while
    # the cell keeps a lower-half share of at least one half.
    rows = _rows(["5-10"] * 4, [0, 0, 0, 0], [9.0, 5.5, 9.5, 8.0])
    kept = study.kept_rows(rows, {"5-10": 10})
    assert list(kept["draw"]) == [1, 2]
    assert kept["credited"].tolist() == [0, 0]


def test_hook_and_floor() -> None:
    assert structural._ENFORCE_CELL_FLOOR is True
    assert structural.CELL_INFORMATION_FLOOR in study.CANDIDATES


@pytest.mark.parametrize("law", list(study.LAWS))
def test_each_law_fits_its_target_with_the_floor_off(
    law: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(structural, "_ENFORCE_CELL_FLOOR", False)
    value = 60.0 if law == "balanced" else 2.0 if law == "complement" else -2.0
    data, fold_seed = study.draw_data("tune", law, 2_000, "10-20", 0, value)
    assert study.information(law, data) > 0
    reading = study.fit_arm(law, study.ARMS[0], data, fold_seed)
    assert reading["status"] == "ok", reading
    assert abs(reading["estimate"] - study.LAWS[law].truth) < 5 * reading["std_error"]
    # The shipped interval: skew-t at max(Satterthwaite df, 5), around the estimate.
    assert reading["interval_scale"] == "skew_t"
    assert reading["effective_df"] >= 5.0
    assert reading["ci_lower"] < reading["estimate"] < reading["ci_upper"]
    frame = pd.DataFrame([{**reading, "truth": study.LAWS[law].truth}])
    inside = reading["ci_lower"] <= study.LAWS[law].truth <= reading["ci_upper"]
    assert bool(study.shipped_covered(frame)[0]) == inside


@pytest.mark.parametrize("law", list(study.LAWS))
def test_every_arm_is_unbiased_at_the_thick_cell(law: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(structural, "_ENFORCE_CELL_FLOOR", False)
    readings = study.thick_readings(law)
    limit = study.thick_bias_limit(study.THICK_DRAWS)
    for arm, reading in readings.items():
        assert reading["kept"] == study.THICK_DRAWS, (arm, reading)
        assert abs(reading["bias_over_sd"]) <= limit, (arm, reading)
        # The thick cell is far above every band the study reads.
        assert reading["min_k_eff"] >= 2 * max(b.high for b in study.all_bands())


def test_thick_bias_check_fails_a_hidden_interaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(structural, "_ENFORCE_CELL_FLOOR", False)
    hidden = dataclasses.replace(study.LAWS["product"], time_varying=((), ("L2",)))
    glm_k1 = next(arm for arm in study.ARMS if arm.name == "glm_k1")
    reading = study.thick_readings(
        "product", MUTATION_DRAWS, arms=[glm_k1], n=MUTATION_N, spec=hidden, value=MUTATION_VALUE
    )["glm_k1"]
    assert abs(reading["bias_over_sd"]) > study.thick_bias_limit(MUTATION_DRAWS)
