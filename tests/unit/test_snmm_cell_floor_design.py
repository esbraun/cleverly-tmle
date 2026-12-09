"""The declared design of the X165-F10 cell-floor study (:mod:`tests.studies.snmm_cell_floor`).

The test checks, before any run:

(a) the seed streams are distinct, and no two generating units or tuning labels share a hash;
(b) the family the rule reads jointly holds 240 cells at K = 5, 180 at 6, 120 at 8 and 60 at 10;
(c) the boundary cells' power: at a true coverage of 0.90, a ``[K/2, K)`` cell of
    :data:`BOUNDARY_KEPT` kept fits reads below nominal with chance at least 0.90, and the
    designed false-pass chance of a family cell at a true coverage of 0.92 is under 0.01;
(d) the decision and boundary rules, the tuning choice and the kept-fit crediting on built rows;
(e) the hook exists, is on by default, and the shipped floor is a candidate;
(f) every law fits once with the floor off and reports its declared target near its truth.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
import pytest

from cleverly.longitudinal import structural
from tests.studies import snmm_cell_floor as study


def test_seed_streams_are_distinct() -> None:
    roots = list(study.STREAMS.values())
    assert len(set(roots)) == len(roots)
    labels = [
        f"{law}/n{n}/{band.name}"
        for law in study.LAWS
        for n in study.RECORDS
        for band in study.all_bands()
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
    # One draw on two streams differs.
    pilot = study.stream_seed("pilot", "r04", 500, "5-10", 0).generate_state(4)
    primary = study.stream_seed("primary", "r04", 500, "5-10", 0).generate_state(4)
    assert not np.array_equal(pilot, primary)


def test_family_size() -> None:
    sizes = {k: len(study.family_cells(k)) for k in study.CANDIDATES}
    assert sizes == {5: 240, 6: 180, 8: 120, 10: 60}
    assert len(set(study.family_cells(5))) == 240


def test_boundary_power_and_false_pass() -> None:
    power = study.boundary_power(study.BOUNDARY_KEPT, study.BOUNDARY_COVERAGE)
    assert power >= study.BOUNDARY_POWER
    # A calibrated boundary cell does not read below nominal by chance.
    assert study.boundary_power(study.BOUNDARY_KEPT, study.NOMINAL) < 0.01
    assert study.false_pass(study.REPLICATE_FLOOR) < 0.01
    assert study.false_pass(study.PILOT_EXTENSION) < 0.01


def test_at_target_sizing_reaches_the_guide_reference() -> None:
    # Normal estimates with an exact SE: the guide's single cell passes with about 0.95 at 2,400.
    single = study._pass_at(2_400, 1.0, study.NOMINAL, 2**-0.5)
    assert 0.90 <= single <= 0.99
    replicates = study.at_target_replicates(240, 2**-0.5)
    assert replicates is not None and replicates % study.REPLICATE_STEP == 0
    assert study._pass_at(replicates, 1.0, study.NOMINAL, 2**-0.5) ** 240 >= study.FAMILY_PASS


def test_decision_rule() -> None:
    names = [study.Band(float(k)).name for k in study.CANDIDATES]
    assert study.chosen_floor(dict.fromkeys(names, True)) == 5
    assert study.chosen_floor({**dict.fromkeys(names, True), "5-10": False}) == 6
    # A failing larger band blocks every smaller candidate.
    assert study.chosen_floor({**dict.fromkeys(names, True), "8-16": False}) == 10
    assert study.chosen_floor({**dict.fromkeys(names, True), "10-20": False}) is None
    assert study.returns_to_review(10, True) and study.returns_to_review(5, False)
    assert study.returns_to_review(5, True) == []
    below = pd.DataFrame({"coverage_high": [0.97, 0.949]})
    assert study.boundary_holds(below)
    assert not study.boundary_holds(pd.DataFrame({"coverage_high": [0.97, 0.95]}))


def test_tune_choice_keeps_the_lower_half() -> None:
    band = study.Band(5.0)
    draws = {
        -1.0: np.array([12.0] * 10 + [6.0] * 90),  # in band 90%, all lower half
        -2.0: np.array([9.0] * 100),  # in band 100%, upper half only
    }
    choice = study.tune_choice(draws, band)
    assert choice["c"] == -1.0 and choice["ok"] == 1.0
    assert study.tune_choice({0.0: np.array([30.0] * 10)}, band)["ok"] == 0.0


def test_kept_rows_credit_and_stop() -> None:
    rows = pd.DataFrame(
        {
            "law": "r04",
            "n": 500,
            "arm": "glm_k2",
            "gen_band": ["5-10"] * 6,
            "chunk": [0, 0, 0, 0, 1, 1],
            "draw": [0, 1, 2, 3, 20, 21],
            "k_eff": [5.5, 9.0, 11.0, 30.0, 6.0, 6.5],
            "status": ["ok", "ok", "ok", "ok", "fold_check", "ok"],
        }
    )
    kept = study.kept_rows(rows, {"5-10": 3, "10-20": 5})
    own = kept.loc[kept["band"] == "5-10"]
    assert list(own["draw"]) == [0, 1, 21]  # the refused rep is not kept
    credited = kept.loc[kept["band"] == "10-20"]
    assert list(credited["draw"]) == [2] and credited["credited"].tolist() == [1]
    # 30 lands in no declared band and is discarded; a stop at R keeps the first R.
    assert 3 not in set(kept["draw"])
    assert len(study.kept_rows(rows, {"5-10": 1, "10-20": 5}).query("band == '5-10'")) == 1


def test_hook_and_floor() -> None:
    assert structural._ENFORCE_CELL_FLOOR is True
    assert structural.CELL_INFORMATION_FLOOR in study.CANDIDATES


@pytest.mark.parametrize("law", list(study.LAWS))
def test_each_law_fits_its_target_with_the_floor_off(
    law: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(structural, "_ENFORCE_CELL_FLOOR", False)
    value = 60.0 if law == "balanced" else -2.0
    data, fold_seed = study.draw_data("tune", law, 2_000, "10-20", 0, value)
    assert study.information(law, data) > 0
    reading = study.fit_arm(law, study.ARMS[0], data, fold_seed)
    assert reading["status"] == "ok", reading
    assert abs(reading["estimate"] - study.LAWS[law].truth) < 5 * reading["std_error"]
