"""The declared design of the SNMM cell-floor study (:mod:`tests.studies.snmm_cell_floor`).

The test checks, before any run:

(a) the seed streams are distinct, and no two generating units or tuning labels share a hash;
(b) the family the rule reads jointly holds 144 cells at K = 5, 108 at 6, 72 at 8 and 36 at 10,
    over the gated arms only;
(c) the boundary power: at a true coverage of 0.90 a screened ``[K/2, K)`` cell reads below
    nominal with chance at least 0.90, at 0.92 a confirmed cell does at the Bonferroni level,
    and a calibrated cell does neither by chance; the designed false-pass chance at 0.92 is
    under 0.01, and the three-outcome curve matches the declaration's table;
(d) the sizing: the at-target size reaches the family pass, the rule pooled per (arm, law)
    sizes a calibrated pilot at the at-target floor on the final pass, records the plug-in
    final pass that sees the weak cell pooling averages away, returns a precise departure to
    review, and falls back only when a pooled pilot is too small; the rule reads only the gated
    arms, reports the 2-fold arms, and the resize stage reads a finished pilot's cells;
(e) the decision, top-up, boundary and failure rules, the tuning choice, the draw cap and the
    kept-fit admission on built rows, and the primary driven end to end on fabricated reps;
(f) the hook exists, is on by default, and the shipped floor is a candidate;
(g) every law fits once with the floor off and reports its target and its shipped interval;
(h) at each law's thick cell, ``glm_k1`` and ``spline_k2`` read no bias that survives n, and the
    gate at the same settings fails a product law whose learners do not see ``A1 * V``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import zlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cleverly.longitudinal import structural
from tests.studies import snmm_cell_floor as study
from tests.studies import snmm_cell_floor_run as run
from tests.studies.evidence.inference import clopper_pearson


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
    assert sizes == {5: 144, 6: 108, 8: 72, 10: 36}
    assert len(set(study.family_cells(5))) == 144


def test_boundary_power_and_false_pass() -> None:
    screen = study.boundary_power(study.BOUNDARY_KEPT, study.BOUNDARY_COVERAGE)
    assert screen >= study.BOUNDARY_POWER
    level = study.BOUNDARY_CONFIRM_LEVEL
    assert level == pytest.approx(1.0 - 0.01 / 12)
    confirm = study.boundary_power(
        study.BOUNDARY_CONFIRM_KEPT, study.BOUNDARY_CONFIRM_COVERAGE, level
    )
    assert confirm >= study.BOUNDARY_POWER
    # A calibrated boundary cell does not read below nominal by chance; twelve confirmations of
    # a calibrated boundary together stay under 0.01.
    assert study.boundary_power(study.BOUNDARY_KEPT, study.NOMINAL) < 0.01
    calibrated = study.boundary_power(study.BOUNDARY_CONFIRM_KEPT, study.NOMINAL, level)
    assert study.BOUNDARY_UNITS * calibrated < 0.01
    assert study.false_pass(study.REPLICATE_FLOOR) < 0.01
    assert study.false_pass(study.PILOT_EXTENSION) < 0.01


def test_three_outcome_curve() -> None:
    at_092 = study.cell_outcome_probabilities(4_000, study.TOPUP_KEPT, 0.92)
    assert at_092["pass"] == pytest.approx(0.005, abs=0.001)
    assert at_092["pass_final"] == pytest.approx(0.009, abs=0.001)
    assert at_092["unresolved_final"] == pytest.approx(0.351, abs=0.001)
    at_093 = study.cell_outcome_probabilities(4_000, study.TOPUP_KEPT, 0.93)
    assert at_093["pass"] == pytest.approx(0.417, abs=0.001)
    assert at_093["pass_final"] == pytest.approx(0.940, abs=0.001)
    for chances in (at_092, at_093):
        first = chances["pass"] + chances["fail"] + chances["unresolved"]
        final = chances["pass_final"] + chances["fail_final"] + chances["unresolved_final"]
        assert first == pytest.approx(1.0) and final == pytest.approx(1.0)
    # The declaration states these values.
    doc = study.__doc__ or ""
    assert "0.920     0.005  0.485  0.510       0.009       0.640       0.351" in doc
    assert "0.930     0.417  0.007  0.576       0.940       0.007       0.054" in doc


def _pilot(kept: int, coverage: float = study.NOMINAL) -> pd.DataFrame:
    cells = study.family_cells(study.CANDIDATES[0])
    frame = pd.DataFrame(cells, columns=["law", "n", "arm", "band"])
    return frame.assign(kept=kept, coverage=coverage)


def test_at_target_sizing() -> None:
    family = len(study.family_cells(study.CANDIDATES[0]))
    replicates = study.at_target_replicates(family)
    assert replicates == 2_400
    assert study.cell_pass_probability(replicates, study.NOMINAL) ** family >= study.FAMILY_PASS
    lower = replicates - study.REPLICATE_STEP
    assert study.cell_pass_probability(lower, study.NOMINAL) ** family < study.FAMILY_PASS


def test_sizing_pooled_per_arm_and_law() -> None:
    # A calibrated cell's pilot SD at PILOT_KEPT is under the fallback threshold, and an (arm,
    # law) pooled over its eight cells is far under it: the pooled rule sizes the primary, on the
    # final pass with its top-up, at the at-target floor.
    assert math.sqrt(0.95 * 0.05 / study.PILOT_KEPT) < study.FALLBACK_SD
    plan = study.sizing(_pilot(study.PILOT_KEPT))
    assert plan["rule"] == "pooled" and plan["replicates"] == 2_400
    assert plan["family_pass"] >= study.FAMILY_PASS
    assert plan["at_target_replicates"] == 2_400
    assert plan["at_target_family_pass"] == pytest.approx(0.962, abs=0.001)
    assert plan["expected_topped_cells"] < 1.0 and plan["expected_topup_cpu_hours"] is None
    assert plan["departed"] == []
    groups = {(group["arm"], group["law"]) for group in plan["groups"]}
    assert groups == {(arm, law) for arm in study.FAMILY_ARMS for law in study.LAWS}
    assert all(group["cells"] == 8 for group in plan["groups"])
    # The top-up carries arms in the band: r04's arms pooled at 0.94 size, not review.
    weaker = _pilot(study.PILOT_KEPT)
    weaker.loc[weaker["law"] == "r04", "coverage"] = 0.94
    plan = study.sizing(weaker)
    assert plan["rule"] == "pooled" and plan["replicates"] == 2_800
    # Pooling's blind spot: one cell at 0.93 per arm among 47 at 0.9525 pools to about 0.9497
    # and sizes at the floor.  The recorded per-cell plug-in final passes see the weak cells.
    mixed = _pilot(study.PILOT_KEPT, 0.9525)
    first = mixed.groupby("arm").head(1).index
    mixed.loc[first, "coverage"] = 0.93
    plan = study.sizing(mixed)
    assert plan["rule"] == "pooled" and plan["replicates"] == 2_400
    assert plan["plugin_family_pass"] == pytest.approx(0.70, abs=0.02)
    weakest = plan["plugin_weakest"][: len(first)]
    assert {row["coverage"] for row in weakest} == {0.93}
    assert all(row["pass_final"] == pytest.approx(0.889, abs=0.002) for row in weakest)
    # A precise departure: a pooled interval wholly below 0.92 goes to review whatever R does...
    departed = _pilot(study.PILOT_KEPT)
    cell = (departed["arm"] == "glm_k1") & (departed["law"] == "r04")
    departed.loc[cell, "coverage"] = 0.90
    plan = study.sizing(departed)
    assert plan["rule"] == "review" and plan["replicates"] is None
    assert plan["departed"] == [["glm_k1", "r04"]] and plan["extend"] == []
    # A precise pilot no R up to the cap carries to the family pass, with no departure, extends
    # the binding group's pilot; once extended and still short, it goes to review.
    departed.loc[cell, "coverage"] = 0.915
    plan = study.sizing(departed)
    assert plan["departed"] == [] and plan["rule"] == "extend" and plan["replicates"] is None
    assert plan["family_pass"] < study.FAMILY_PASS
    assert sorted(plan["extend"]) == sorted(int(i) for i in departed.index[cell])
    departed.loc[cell, "kept"] = study.PILOT_EXTENSION
    plan = study.sizing(departed)
    assert plan["rule"] in {"review", "pooled"} and plan["extend"] == []
    if plan["rule"] == "review":
        assert plan["replicates"] is None
    # A pooled pilot small enough falls back, and its weak cells are extended.
    small = _pilot(study.PILOT_KEPT)
    small.loc[small["arm"] == "glm_k1", "kept"] = 3
    assert study.fallback_applies(small)
    weak = small.copy()
    weak.loc[0, "coverage"] = 0.93
    plan = study.sizing(weak)
    assert plan["rule"] == "fallback" and plan["replicates"] == 2_400
    assert 0 in plan["extend"]
    assert math.isfinite(plan["family_pass"])


def _with_two_fold(pilot: pd.DataFrame, coverage: float) -> pd.DataFrame:
    two_fold = pilot.loc[pilot["arm"] == "glm_k1"].assign(arm="glm_k2", coverage=coverage)
    return pd.concat([pilot, two_fold], ignore_index=True)


def test_sizing_reads_only_the_gated_arms() -> None:
    # A 2-fold arm that would depart is reported, and moves neither the size nor the rule.
    pilot = _with_two_fold(_pilot(study.PILOT_KEPT), 0.90)
    plan = study.sizing(pilot)
    assert plan["rule"] == "pooled" and plan["replicates"] == 2_400
    assert plan["departed"] == []
    assert {group["arm"] for group in plan["groups"]} == set(study.FAMILY_ARMS)
    reported = plan["reported_groups"]
    assert {(group["arm"], group["law"]) for group in reported} == {
        ("glm_k2", law) for law in study.LAWS
    }
    assert all(group["coverage"] == pytest.approx(0.90) for group in reported)


def test_resize_reads_the_pilot_cells(tmp_path: Path) -> None:
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    _with_two_fold(_pilot(study.PILOT_KEPT), 0.93).to_csv(pilot / "cells.csv", index=False)
    tuning = tmp_path / "tuning.csv"
    tuning.write_text("law,n,band,c,mass,lower_share,ok\n")
    run.main(["resize", "--tuning", str(tuning), "--output", str(pilot)])
    plan = json.loads((pilot / "resized.json").read_text())
    assert plan["rule"] == "pooled" and plan["replicates"] == 2_400
    assert plan["source"] == "cells.csv" and plan["read_cells"] == plan["family_cells"] == 144
    assert plan["false_pass_at_0.92"] < 0.01
    # A pilot missing a gated cell is refused.
    _pilot(study.PILOT_KEPT).iloc[1:].to_csv(pilot / "cells.csv", index=False)
    with pytest.raises(SystemExit, match="143 of 144"):
        run.main(["resize", "--tuning", str(tuning), "--output", str(pilot)])


def test_sizing_prices_the_top_up() -> None:
    tuning = pd.DataFrame(
        [{"law": law, "n": n, "band": band.name, "mass": 0.5, "lower_share": 0.6, "ok": 1}
         for law in study.LAWS for n in study.RECORDS for band in study.family_bands(5)]
    )  # fmt: skip
    pilot = _pilot(study.PILOT_KEPT)
    pilot.loc[pilot["law"] == "r04", "coverage"] = 0.945
    plan = study.sizing(pilot, tuning)
    cost = study.topup_cpu_hours("r04", 500, "glm_k2", "5-10", tuning)
    assert cost == pytest.approx(
        study.TOPUP_KEPT
        / (0.5 * (1 - study.FOLD_LOSS))
        * (study.SMOKE_KEFF_SECONDS + study.SMOKE_SECONDS[("glm_k2", 500)])
        / 3_600
    )
    assert plan["expected_topped_cells"] > 0
    assert 0 < plan["expected_topup_cpu_hours"] < plan["expected_topped_cells"] * 2.5
    # The gridded outcomes are the exact ones at the grid point.
    exact = study.cell_outcome_probabilities(2_800, study.TOPUP_KEPT, 0.9305)
    assert study.gridded_outcomes(2_800, 0.93051) == pytest.approx(exact)


def test_cell_status_has_three_outcomes() -> None:
    reading = {"kept": 400, "coverage": 0.95, "coverage_low": 0.93, "coverage_high": 0.97}
    assert study.cell_status(reading, 400) == study.PASS
    # Over- and under-coverage: an interval crossing an edge is unresolved...
    assert study.cell_status({**reading, "coverage_high": 0.985}, 400) == study.UNRESOLVED
    assert study.cell_status({**reading, "coverage_low": 0.91}, 400) == study.UNRESOLVED
    # ...and a point estimate outside the band fails.
    assert study.cell_status({**reading, "coverage": 0.915}, 400) == study.FAIL
    assert study.cell_status({**reading, "coverage": 0.985}, 400) == study.FAIL
    assert study.cell_status({**reading, "kept": 399}, 400) == study.FAIL  # short
    failing = {**reading, "failure_share": study.FAILURE_BOUND + 0.001}
    assert study.cell_status(failing, 400) == study.FAIL
    at_bound = {**reading, "failure_share": study.FAILURE_BOUND}
    assert study.cell_status(at_bound, 400) == study.PASS


def test_band_status() -> None:
    assert study.band_status([study.PASS] * 3, 3, 3) == study.PASS
    assert study.band_status([study.PASS, study.UNRESOLVED], 2, 2) == study.UNRESOLVED
    assert study.band_status([study.FAIL, study.UNRESOLVED], 2, 2) == study.FAIL
    assert study.band_status([study.PASS] * 2, 2, 3) == study.FAIL  # a missing cell


def test_decision_rule() -> None:
    names = [study.Band(float(k)).name for k in study.CANDIDATES]
    passing = dict.fromkeys(names, study.PASS)
    assert study.chosen_floor(passing) == (5, None)
    assert study.chosen_floor({**passing, "5-10": study.FAIL}) == (6, None)
    # A failing larger band blocks every smaller candidate.
    assert study.chosen_floor({**passing, "8-16": study.FAIL}) == (10, None)
    assert study.chosen_floor({**passing, "10-20": study.FAIL}) == (None, None)
    # K never advances past an unresolved band.
    assert study.chosen_floor({**passing, "6-12": study.UNRESOLVED}) == (None, "6-12")
    assert study.chosen_floor({**passing, "5-10": study.UNRESOLVED}) == (None, "5-10")
    # An unresolved band below a failing one cannot move K.
    statuses = {**passing, "6-12": study.FAIL, "5-10": study.UNRESOLVED}
    assert study.chosen_floor(statuses) == (8, None)
    assert study.returns_to_review(10, True) and study.returns_to_review(5, False)
    assert study.returns_to_review(5, True) == []
    assert study.returns_to_review(None, False, "6-12") == [
        "a cell of band 6-12 is unresolved after its top-up"
    ]


def test_decisive_unresolved() -> None:
    cells = pd.DataFrame(
        {
            "law": "r04",
            "n": 500,
            "arm": ["glm_k10"] * 5 + ["glm_k2"],
            "band": ["5-10", "6-12", "8-16", "10-20", "2.5-5", "10-20"],
            "status": [study.UNRESOLVED, study.FAIL, study.UNRESOLVED, study.PASS,
                       study.UNRESOLVED, study.UNRESOLVED],
        }
    )  # fmt: skip
    statuses = {"5-10": study.UNRESOLVED, "6-12": study.FAIL, "8-16": study.UNRESOLVED,
                "10-20": study.PASS}  # fmt: skip
    # Only the unresolved family cell above the failing band is topped up; a reported 2-fold
    # cell never is.
    assert list(study.decisive_unresolved(cells, statuses)["band"]) == ["8-16"]
    statuses["6-12"] = study.PASS
    assert list(study.decisive_unresolved(cells, statuses)["band"]) == ["5-10", "8-16"]


def test_boundary_screen_and_confirmation() -> None:
    screened = pd.DataFrame(
        {
            "law": ["r04", "product", "additive", "r04", "r04"],
            "n": [500, 500, 2_000, 500, 500],
            "arm": ["glm_k10", "glm_k10", "glm_k1", "spline_k10", "glm_k2"],
            "band": "2.5-5",
            "coverage_high": [0.948, 0.97, 0.93, 0.94, 0.90],
        }
    )
    below = study.screened_below(screened)
    # A reported 2-fold arm never screens below, however low it reads.
    assert list(below["arm"]) == ["glm_k1", "spline_k10", "glm_k10"]
    # Only the lowest screened-below arm of each unit is confirmed.
    order = study.confirm_order(screened)
    assert list(zip(order["law"], order["arm"], strict=True)) == [
        ("additive", "glm_k1"),
        ("r04", "spline_k10"),
    ]
    target = study.BOUNDARY_CONFIRM_KEPT
    # 2,760 of 3,000 (0.92) confirms at the Bonferroni level; 2,820 (0.94) does not.
    confirmed = pd.DataFrame({"kept": [target], "target": target, "covered": [2_760]})
    assert study.confirmation_high(2_760, target) < study.NOMINAL
    assert study.boundary_holds(confirmed)
    assert not study.boundary_holds(confirmed.assign(covered=2_820))
    assert not study.boundary_holds(confirmed.assign(kept=target - 1))  # a short confirmation
    assert not study.boundary_holds(confirmed.iloc[:0])
    # Refusals as misses lower the bound, as hits raise it.
    bounds = study.refusal_bounds(2_760, target, 60)
    plain = study.confirmation_high(2_760, target)
    assert bounds["coverage_high_refusals_as_misses"] < plain
    assert bounds["coverage_high_refusals_as_hits"] > plain
    assert study.refusal_bounds(2_760, target, 0) == {
        "coverage_high_refusals_as_misses": plain,
        "coverage_high_refusals_as_hits": plain,
    }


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
    assert shares.loc["5-10", "refused"] == 5
    assert shares.loc["5-10", "refusal_share"] == pytest.approx(5 / 6)
    # A boundary band below every candidate's [K, 2K) is reported and not gated.
    assert shares.loc["5-10", "gated"] and not shares.loc["2.5-5", "gated"]
    # The bound gates only the bands at or above the chosen K.
    at_six = study.failure_shares(rows.assign(gen_band="5-10"), 6).set_index("gen_band")
    assert not at_six.loc["5-10", "gated"]
    assert not study.failure_shares(rows, None)["gated"].any()


def test_tune_choice_maximizes_the_admitted_yield() -> None:
    band = study.Band(5.0)
    draws = {
        -1.0: np.array([12.0] * 10 + [6.0] * 90),  # in band 90%, all lower half
        -2.0: np.array([9.0] * 100),  # in band 100%, upper half only: nothing admitted
    }
    choice = study.tune_choice(draws, band)
    assert choice["c"] == -1.0 and choice["ok"] == 1.0
    assert choice["kept_per_draw"] == pytest.approx(0.9 * (1 - study.FOLD_LOSS))
    # An upper-heavy unit is still tuned: 80% in band, a lower share of 0.4 keeps 0.8 of it.
    heavy = {0.0: np.array([6.0] * 32 + [9.0] * 48 + [30.0] * 20)}
    choice = study.tune_choice(heavy, band)
    assert choice["ok"] == 1.0 and choice["lower_share"] == pytest.approx(0.4)
    assert choice["kept_per_draw"] == pytest.approx(0.8 * 0.8 * (1 - study.FOLD_LOSS))
    # Yield, not mass: a lower-heavy value with less mass beats an upper-heavy one.
    both = {0.0: heavy[0.0], 1.0: np.array([6.0] * 70 + [30.0] * 30)}
    assert study.tune_choice(both, band)["c"] == 1.0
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


def test_kept_rows_keep_boundary_reps_out_of_the_family() -> None:
    # A [2.5, 5) rep that lands in [5, 10) is not credited there, and a [5, 10) rep below 5 is
    # not credited to [2.5, 5).
    rows = _rows(["2.5-5", "2.5-5", "5-10", "5-10"], [0, 0, 0, 0], [3.0, 6.0, 4.0, 6.0])
    bands = {"5-10": 5, "2.5-5": 5}
    kept = study.kept_rows(rows, bands)
    assert sorted(zip(kept["band"], kept["draw"], strict=True)) == [("2.5-5", 0), ("5-10", 3)]
    # So a boundary band leaves the family's kept fits as they were.
    family = study.kept_rows(rows, {"5-10": 5})
    assert list(family["draw"]) == list(kept.loc[kept["band"] == "5-10", "draw"])
    # Without crediting, a family rep outside its band is dropped too.
    rows = _rows(["5-10"] * 2, [0, 0], [6.0, 12.0])
    assert list(study.kept_rows(rows, {"5-10": 5, "10-20": 5}, credit=False)["draw"]) == [0]


_Coverage = Callable[[str, str, int, str, str], float]


def _light_reading(group: pd.DataFrame, band: study.Band, *, seed: int) -> dict[str, float]:
    kept, covered = len(group), int(group["covered"].sum())
    ci = clopper_pearson(covered, kept, confidence_level=study.LEVEL)
    return {"kept": kept, "covered": covered, "coverage": covered / kept,
            "coverage_low": ci.low, "coverage_high": ci.high}  # fmt: skip


def _fabricated_draws(
    cov: _Coverage, fail: _Coverage, topup_share: float
) -> Callable[..., pd.DataFrame]:
    """A ``draw_cells`` that writes exact hit counts at a lower-half ``k_eff``, with no fits."""

    def draw(
        directory: Path,
        stream: str,
        bands: dict[str, int],
        tuning: pd.DataFrame,
        arms_for: dict[tuple[str, int, str], list[str]],
        jobs: int,
        *,
        credit: bool = True,
    ) -> pd.DataFrame:
        (directory / "chunks").mkdir(parents=True, exist_ok=True)
        out = []
        for (law, n, band), arms in arms_for.items():
            target = bands[band]
            made = int(target * topup_share) if stream == "topup" else target
            for arm in arms:
                hits = round(cov(stream, law, n, arm, band) * target)
                fails = round(fail(stream, law, n, arm, band) * target)
                for d in range(made + fails):
                    ok, hit = d < made, d < hits
                    out.append({
                        "stream": stream, "law": law, "n": n, "gen_band": band, "c": 0.0,
                        "chunk": d // study.CHUNK_DRAWS, "draw": d, "arm": arm, "truth": 0.7,
                        "k_eff": study.band_named(band).low + 0.1, "estimate": 0.7,
                        "std_error": 0.1, "ci_lower": 0.6 if hit else 0.8,
                        "ci_upper": 0.8 if hit else 0.9, "effective_df": 10.0,
                        "interval_scale": "skew_t" if ok else "",
                        "status": "ok" if ok else "data_error", "error": "", "message": "",
                        "seconds": 0.0,
                    })  # fmt: skip
        rows = pd.DataFrame(out)
        if len(rows):
            rows["covered"] = study.shipped_covered(rows).astype(int)
            rows["wald_covered"] = study.wald_covered(rows).astype(int)
        return rows

    return draw


def _base(stream: str, law: str, n: int, arm: str, band: str) -> float:
    if stream == "primary":
        return 0.85 if band == "2.5-5" else 0.95
    return 0.88 if stream == "boundary_confirm" else 0.95


def _no_failures(*_: object) -> float:
    return 0.0


def _drive_primary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cov: _Coverage,
    fail: _Coverage = _no_failures,
    topup_share: float = 1.0,
) -> tuple[dict, pd.DataFrame]:
    monkeypatch.setattr(run, "draw_cells", _fabricated_draws(cov, fail, topup_share))
    monkeypatch.setattr(study, "cell_reading", _light_reading)
    monkeypatch.setattr(study, "TOPUP_KEPT", 2_000)
    tmp_path.mkdir(parents=True)
    tuning = tmp_path / "tuning.csv"
    tuning.write_text("law,n,band,c,mass,lower_share,ok\n")
    out = tmp_path / "primary"
    run.main(["primary", "--smoke", "--replicates", "1200", "--laws", "r04", "--records", "500",
              "--tuning", str(tuning), "--output", str(out), "--jobs", "1"])  # fmt: skip
    assert (out / "cells_first.csv").exists()
    return json.loads((out / "decision.json").read_text()), pd.read_csv(out / "cells_final.csv")


def _cell(final: pd.DataFrame, band: str, arm: str) -> dict:
    (record,) = final.loc[(final["band"] == band) & (final["arm"] == arm)].to_dict("records")
    return record


def test_primary_flow_on_fabricated_reps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # An unresolved band-5 cell resolves on its top-up: K = 5, and the boundary confirms.
    def resolves(s: str, law: str, n: int, a: str, b: str) -> float:
        if s == "primary" and b == "5-10" and a == "glm_k10":
            return 0.925
        return _base(s, law, n, a, b)

    decision, final = _drive_primary(tmp_path / "a", monkeypatch, resolves)
    assert decision["floor"] == 5
    assert decision["return_to_review"] == []
    assert [(r["band"], r["arm"], r["status"]) for r in decision["topped_up_final"]] == [
        ("5-10", "glm_k10", study.PASS)
    ]
    assert decision["boundary_holds"] is True
    assert _cell(final, "5-10", "glm_k10")["kept"] == 3_200

    # The same cell on a top-up stopped at its draw cap stays unresolved: the plan reviews.
    decision, _ = _drive_primary(tmp_path / "a_cap", monkeypatch, resolves, topup_share=0.5)
    assert decision["floor"] is None
    assert decision["unresolved_band"] == "5-10"
    assert decision["return_to_review"]

    # Band 5 fails, band 6 stays unresolved after its top-up: review, and the band-5 cell that
    # cannot change the decision is not topped up.
    def stays_open(s: str, law: str, n: int, a: str, b: str) -> float:
        if s == "primary" and (b, a) == ("5-10", "glm_k1"):
            return 0.90
        if s == "primary" and a == "glm_k10" and b in ("6-12", "5-10"):
            return 0.925
        return 0.921 if s == "topup" else _base(s, law, n, a, b)

    decision, _ = _drive_primary(tmp_path / "b", monkeypatch, stays_open)
    assert decision["floor"] is None
    assert decision["unresolved_band"] == "6-12"
    assert decision["return_to_review"]
    assert {r["band"] for r in decision["topped_up_first"]} == {"6-12"}

    # Band 5 fails, a band-8 cell resolves on its top-up: K = 6, its boundary drawn and confirmed.
    def six(s: str, law: str, n: int, a: str, b: str) -> float:
        if s == "primary" and (b, a) == ("5-10", "glm_k1"):
            return 0.90
        if s == "primary" and (b, a) == ("8-16", "spline_k10"):
            return 0.925
        if s == "primary" and b == "3-6":
            return 0.86
        return _base(s, law, n, a, b)

    decision, final = _drive_primary(tmp_path / "c", monkeypatch, six)
    assert decision["floor"] == 6
    record = _cell(final, "8-16", "spline_k10")
    assert (record["kept"], record["status"]) == (3_200, study.PASS)
    assert decision["boundary_holds"] is True
    assert decision["confirmed"]

    # A failure share in band 5 gates nothing once K = 6.
    def fails_in_five(s: str, law: str, n: int, a: str, b: str) -> float:
        return 0.02 if (s, b, a) == ("primary", "5-10", "glm_k1") else 0.0

    def screen_six(s: str, law: str, n: int, a: str, b: str) -> float:
        return 0.86 if (s, b) == ("primary", "3-6") else _base(s, law, n, a, b)

    decision, _ = _drive_primary(tmp_path / "e", monkeypatch, screen_six, fails_in_five)
    assert decision["floor"] == 6
    assert decision["return_to_review"] == []


def test_hook_and_floor() -> None:
    assert structural._ENFORCE_CELL_FLOOR is True
    assert structural.CELL_INFORMATION_FLOOR in study.CANDIDATES


def test_a_study_fit_restores_both_floors() -> None:
    """``fit_arm`` switches the cell floor off, and lowers the fold floor of a 2-fold arm, only
    while its fit runs, so the next test in this worker fits with both floors on."""
    floor_folds = structural._MIN_SINGLE_SPLIT_FOLDS
    assert structural._ENFORCE_CELL_FLOOR
    arm = next(a for a in study.ARMS if a.n_folds == 2)
    data, fold_seed = study.draw_data("tune", "balanced", 500, "10-20", 0, 60.0)
    reading = study.fit_arm("balanced", arm, data, fold_seed)
    assert reading["status"] == "ok", reading
    assert structural._ENFORCE_CELL_FLOOR
    assert floor_folds == structural._MIN_SINGLE_SPLIT_FOLDS


@pytest.mark.parametrize("law", list(study.LAWS))
def test_each_law_fits_its_target_with_the_floor_off(
    law: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(structural, "_ENFORCE_CELL_FLOOR", False)
    # The study's two-fold arms measure the split that a shipped fit now refuses; they run
    # with the single-split fold floor lowered, as the cell floor is switched off above.
    monkeypatch.setattr(structural, "_MIN_SINGLE_SPLIT_FOLDS", 2)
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
def test_no_bias_survives_at_the_thick_cell(law: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(structural, "_ENFORCE_CELL_FLOOR", False)
    # The study's two-fold arms measure the split that a shipped fit now refuses; they run
    # with the single-split fold floor lowered, as the cell floor is switched off above.
    monkeypatch.setattr(structural, "_MIN_SINGLE_SPLIT_FOLDS", 2)
    readings = study.thick_readings(law)
    assert set(readings) == set(study.THICK_ARMS)
    limit = study.thick_bias_limit()
    assert limit == pytest.approx(0.229, abs=0.001)
    for arm, reading in readings.items():
        assert reading["kept"] == study.THICK_DRAWS, (arm, reading)
        assert abs(reading["bias_over_sd"]) <= limit, (arm, reading)
        # The thick cell is far above every band the study reads.
        assert reading["min_k_eff"] >= 2 * max(b.high for b in study.all_bands())


def test_thick_gate_fails_a_hidden_interaction(monkeypatch: pytest.MonkeyPatch) -> None:
    # The gate's own settings, with A1V hidden from product's learners.
    monkeypatch.setattr(structural, "_ENFORCE_CELL_FLOOR", False)
    hidden = dataclasses.replace(study.LAWS["product"], time_varying=((), ("L2",)))
    reading = study.thick_readings("product", spec=hidden, arms=["glm_k1"])["glm_k1"]
    assert reading["kept"] == study.THICK_DRAWS
    assert abs(reading["bias_over_sd"]) > study.thick_bias_limit()


_PRIMARY = Path(__file__).resolve().parents[1] / "canonical" / "snmm_cell_floor" / "primary"


def test_registered_primary_sets_the_shipped_floor() -> None:
    """The committed primary's cells, read again by the declared rule, choose the shipped floor.

    Each family cell's status is recomputed from its committed reading, each band's status from
    its cells over the gated arms, and the floor from the bands; the confirmation draws must read
    some ``[K/2, K)`` cell below nominal, and nothing returns the plan to review.
    """
    decision = json.loads((_PRIMARY / "decision.json").read_text())
    assert decision["smoke"] is False
    assert decision["replicates"] == 2_400
    assert decision["gated_arms"] == list(study.FAMILY_ARMS)
    cells = pd.read_csv(_PRIMARY / "cells_final.csv")
    family = {band.name for band in study.family_bands(study.CANDIDATES[0])}
    gated = study.gated(cells.loc[cells["band"].isin(family)])
    recomputed = [study.cell_status(row, int(row["target"])) for row in gated.to_dict("records")]
    assert recomputed == gated["status"].tolist()
    expected = len(study.LAWS) * 2 * len(study.FAMILY_ARMS)
    statuses = {
        band: study.band_status(group["status"], len(group), expected)
        for band, group in gated.groupby("band")
    }
    assert statuses == decision["band_statuses"]
    floor, unresolved = study.chosen_floor(statuses)
    assert unresolved is None
    assert floor == decision["floor"] == structural.CELL_INFORMATION_FLOOR
    confirmed = pd.DataFrame(decision["confirmed"]).assign(target=decision["confirm_kept"])
    assert study.boundary_holds(confirmed)
    assert study.returns_to_review(floor, True, None) == decision["return_to_review"] == []
