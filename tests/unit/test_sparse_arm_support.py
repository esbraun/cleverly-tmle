"""Design checks of the registered ``sparse-arm-support`` study (no study run)."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import re
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

from cleverly.exceptions import DataError
from tests.studies import sparse_arm_support as sas

ROOT = Path(__file__).resolve().parents[2]


def test_cells_and_sizes_are_declared() -> None:
    names = [cell.name for cell in sas.CELLS]
    assert len(names) == len(set(names))
    for cell in sas.CELLS:
        assert cell.R % sas.R_STEP == 0, cell.name
        assert cell.R % cell.unit == 0, cell.name
        if cell.name in sas.ATT_FILED:
            assert not cell.gated and sas.ATT_FILED[cell.name] == cell.R, cell.name
        elif cell.name == "iid_equal100_noid":  # rule 3' at twice R
            assert not cell.gated and cell.R == 2 * 2000, cell.name
        elif cell.name == "ct_equal100":  # the gates at the count floor need its size
            assert not cell.gated and cell.R == 12_000, cell.name
        elif cell.name in F18_REPORTED:  # F18 plan step 7's R, rounded to R_STEP
            assert not cell.gated and F18_REPORTED[cell.name] == cell.R, cell.name
        else:
            assert cell.gated or cell.R == 2000, cell.name
        base = 20.0 if cell.cross_fit else 160.0
        for est in cell.estimands:
            treated = est.split("[", 1)[0] in ("att", "atc")
            assert cell.floor(est) == (max(base, 24.0) if treated else base), (cell.name, est)
    gated = {cell.name for cell in sas.CELLS if cell.gated}
    readings = {c for c, _e in sas.CALIBRATION + sas.COVERAGE} | set(sas.STRATUM_CELLS)
    for band in sas.BANDS:
        readings |= {c for members in band.members.values() for c, _e in members}
    assert readings <= gated
    for cell, est in sas.CALIBRATION + sas.COVERAGE:
        assert est in sas.BY_NAME[cell].estimands, (cell, est)
    assert set(sas.RERUN) == {c.name for c in sas.CELLS if c.clustered} | {"DRTMLE_scale"}
    assert len(sas.RERUN) == 12 and len(sas.CELLS) == 51


#: Revision F18's reported cells and controls at F18 plan step 7's R rounded to a multiple of 400.
F18_REPORTED = {
    "SL_scale": 400,
    "scale_n32000": 400,
    "DRTMLE_scale": 800,
    "M1_identity": 2000,
    "M2_shuffled": 400,
    "M3_complement": 400,
    "null_v_only": 2400,
}


def test_a_pending_item_stops_a_registered_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sas, "PENDING", {"witness": "a pending item"})
    with pytest.raises(SystemExit, match="PENDING"):
        sas.main(["run", "--output", str(tmp_path)])


def test_att_pool_mirrors_d7s_gated_cells() -> None:
    # E1 (Eric 2026-12-16): D7's gated cells less the families its rule 4' filed
    assert set(sas.ATT_FILED) == {"mix6_noid", "ATT6_0.9_noid", "SATT0.015_3", "SATT0.02_4"}
    assert len(sas.ATT_POOL) == 8 and not set(sas.ATT_POOL) & set(sas.ATT_FILED)
    assert not set(sas.ATT_POOL_D7) & set(sas.RERUN)
    for name, N in sas.ATT_FILED.items():
        cell = sas.BY_NAME[name]
        assert not cell.gated and cell.R >= N and "att" in cell.estimands, name
    for name, N in sas.ATT_POOL.items():
        cell = sas.BY_NAME[name]
        assert cell.gated and cell.cross_fit and not cell.clustered, name
        assert "att" in cell.estimands and cell.R >= N, name
        assert N % sas.R_STEP == 0 and N % cell.unit == 0, name
    excluded = {"SATT0.01_3", "S0.01_4", "iid_equal100", "ct_equal100", "iid_equal100_noid"}
    excluded |= {cell.name for cell in sas.CELLS if not cell.cross_fit}
    assert not excluded & set(sas.ATT_POOL)


def test_pins_are_the_library_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.estimators import _arm_leverage as al

    assert sas.library_pins() == sas.PINS
    assert {k: v for k, v in sas.CARRIED_PINS.items() if k in sas.PINS} == {
        k: v for k, v in sas.PINS.items() if k in sas.CARRIED_PINS
    }
    # the pins of the carried units without a counterpart name a term that was off
    assert not any(v for k, v in sas.CARRIED_PINS.items() if k not in sas.PINS)
    sas.check_pins()
    for cell in sas.CELLS:
        for est in cell.estimands:
            assert cell.floor(est) == al.estimand_floor(est, cell.cross_fit), (cell.name, est)
    monkeypatch.setattr(al, "ARM_DF_CAP_SCOPE", "every")
    with pytest.raises(DataError, match="scope"):
        sas.check_pins()


#: The gates that forecast under the sizing target, each at its stated value. The declaration gives
#: the reason of each.
STATED: dict[str, float] = {"rule3a att": 0.724}
#: The family forecast that the module states.
STATED_FAMILY = 0.710


def test_the_gates_that_read_a_rerun_cell_are_likely_to_pass() -> None:
    each = sas.forecasts()
    for block, readings in (("calibration", sas.CALIBRATION), ("coverage", sas.COVERAGE)):
        for cell, est in readings:
            assert (f"{block} {cell}/{est}" in each) is (cell in sas.RERUN)
            if cell in sas.RERUN:
                assert each[f"{block} {cell}/{est}"].expected >= sas.MIN_SUPPORTED, (cell, est)
    for key, f in each.items():
        if key in STATED:
            assert f.pass_probability == pytest.approx(STATED[key], abs=5e-4), key
        else:
            assert f.pass_probability >= sas.SIZING_TARGET, key
    assert set(STATED) <= set(each)
    # the carried cells' readings are the committed ones, the rerun cells' the pilot's
    for key, d in sas.inputs()["readings"].items():
        cell = sas.BY_NAME[key.split("/")[0]]
        assert d["source"] == ("X313 pilot" if cell.clustered else "F18 run"), key
        assert cell.clustered or d["N"] == cell.R, key


def test_the_family_forecast_is_the_stated_one() -> None:
    assert sas.family() == pytest.approx(STATED_FAMILY, abs=5e-4)
    text = " ".join((sas.__doc__ or "").split())
    assert f"multiplies the forecasts: predictive {STATED_FAMILY:.3f}" in text


def test_wrong_arm_reads_the_labelled_share_drop() -> None:
    # Revision F18: under the calibrated variance the fits wrong_arm newly supports cover (0.944
    # in development), so the control reads the labelled share's drop on L0.02_id EY1, a
    # deterministic witness that the arm mean reads its own arm's count.
    cell = sas.BY_NAME["L0.02_id"]
    n = 4000
    shipped = np.arange(n) < 3300
    raw = _att_rows(cell, np.where(shipped, 30.0, 10.0), np.ones(n, bool), 20.0)
    raw["wrong_arm_sup"][:] = 1.0
    raw["wrong_arm_lo"][:] = -1.0
    raw["wrong_arm_hi"][:] = 1.0
    for mutated_labelled, fires in ((0, True), (299, True), (301, False)):
        raw["wrong_arm_lab"][:] = (np.arange(n) >= n - mutated_labelled).astype(float)[:, None]
        rep: dict = {"mutations": []}
        sas._mutations({"L0.02_id": raw}, rep)
        got = rep["mutations"][0]
        assert got["mutation"] == "wrong_arm" and got["fires"] is fires, mutated_labelled
        assert got["share_drop"] == pytest.approx((700 - mutated_labelled) / n)
        assert got["newly_supported"]["n"] == 700 - mutated_labelled


def test_the_derived_intervals_read_the_raw_propensity_variance() -> None:
    # A nonzero witness: at shift 1.44 the uncal interval is the shipped one at 1/1.2 the half
    # width, the bare interval the uncorrected one at 1/1.2; at shift 1 both equal their source.
    z = {
        "lo": np.array([0.0, 0.0]),
        "hi": np.array([1.2, 1.2]),
        "raw_lo": np.array([0.3, 0.3]),
        "raw_hi": np.array([0.9, 0.9]),
        "shift": np.array([1.44, 1.0]),
        "lab": np.zeros(2),
        "sup": np.ones(2),
    }
    got = sas.derived(z)
    assert got["uncal_lo"] == pytest.approx([0.1, 0.0])
    assert got["uncal_hi"] == pytest.approx([1.1, 1.2])
    assert got["bare_lo"] == pytest.approx([0.35, 0.3])
    assert got["bare_hi"] == pytest.approx([0.85, 0.9])
    assert np.isnan(sas.derived(z | {"shift": np.array([np.nan, 1.0])})["uncal_lo"][0])


def _band_rows(con_lo: float, arm_lo: float, raw_con: float, raw_arm: float) -> dict:
    """Stratum and near-floor members at c_lab 22 and c_fac 15 with shift 2.25: the shipped
    interval ``[lo, lo + 2]`` around a truth of 0, so the uncal one is ``[lo/1.5 ...]``."""
    data = {}
    for name in (*sas.STRATUM_CELLS, "L0.02_noid"):
        cell = sas.BY_NAME[name]
        n = 800
        raw = _att_rows(cell, np.full(n, 22.0), np.ones(n, bool), 20.0)
        raw["c_fac"][:] = 15.0
        raw["shift"][:] = 2.25
        for j, est in enumerate(cell.estimands):
            con = est == "ate"
            lo, rlo = (con_lo, raw_con) if con else (arm_lo, raw_arm)
            # covered by the shipped interval; the shifted one covers only when lo / 1.5 <= 0,
            # i.e. always for lo <= 0, so the witness sets lo above the truth on a share of fits
            raw["lo"][:, j] = np.where(np.arange(n) % 10 == 0, lo, -1.0)
            raw["hi"][:, j] = raw["lo"][:, j] + 2.0
            raw["raw_lo"][:, j] = np.where(np.arange(n) % 10 == 0, rlo, -1.0)
            raw["raw_hi"][:, j] = raw["raw_lo"][:, j] + 2.0
        data[name] = raw
    return data


def test_the_stratum_and_near_floor_controls_fire_on_the_bare_interval() -> None:
    # One fit in ten has its uncorrected interval [-0.2, 1.8] around the truth 0 (mid 0.8, half
    # 1.0); at shift 2.25 the bare interval is [0.133, 1.467] and misses. Both bands pool these
    # fits, and each control fires when its band's gate fails, in either group.
    for raw_con, raw_arm, failing in ((-0.2, -1.0, "con"), (-1.0, -0.2, "arm"), (-1.0, -1.0, "")):
        rep: dict = {"mutations": []}
        sas._mutations(_band_rows(-1.0, -1.0, raw_con, raw_arm), rep)
        got = {m["mutation"]: m for m in rep["mutations"]}
        for name in ("bare", "bare_stratum"):
            assert got[name]["fires"] is bool(failing), name
            red = {g for g, r in got[name]["groups"].items() if not r["pass"]}
            assert red == ({failing} if failing else set()), name
    # the shipped interval at the raw propensity is reported and never counted
    rep = {"witnesses": []}
    sas._witnesses(_band_rows(-0.2, -1.0, -1.0, -1.0), rep)
    uncal = {w["group"]: w for w in rep["witnesses"] if w["witness"] == "uncal"}
    assert uncal["con"]["coverage"] == pytest.approx(0.9)
    assert uncal["arm"]["coverage"] == 1.0
    assert not any("pass" in w or "fires" in w for w in uncal.values())


def test_coverage_readings_are_the_in_sample_and_mostly_supported_rows() -> None:
    for cell, est in sas.COVERAGE:
        if sas.BY_NAME[cell].kind == "is":
            assert sas.forecast_reading(cell, est)["share"] > 0.5, (cell, est)


def test_mutation_controls_have_power() -> None:
    for name in sas.RERUN_MUTATIONS:
        assert sas.mutation_power(name) >= sas.MIN_POWER, name
    assert set(sas.RERUN_MUTATIONS) < set(sas.MUTATIONS)
    # design review 1, M-3 and M-4: M2, M3 and the null are reported witnesses, never counted
    assert set(sas.REPORTED_CONTROLS) == {"M2", "M3", "null"}
    assert not set(sas.REPORTED_CONTROLS) & set(sas.MUTATIONS)
    assert set(sas.CONTROL_CELLS) == {"M1", *sas.REPORTED_CONTROLS}


def test_the_reported_witnesses_read_the_factor_and_the_null() -> None:
    # The factor alone: the uncorrected interval at 1/1.1 of the shipped width, so the median
    # width multiplier reads 1.1 and the uncorrected coverage is read on the near-floor band;
    # nothing of it is counted.
    data = _band_rows(-1.0, -1.0, -1.0, -1.0)
    for raw in data.values():
        raw["raw_lo"][:] = raw["lo"] + 1.0 - 1.0 / 1.1
        raw["raw_hi"][:] = raw["lo"] + 1.0 + 1.0 / 1.1
    rep: dict = {"witnesses": []}
    sas._witnesses(data, rep)
    factor = [w for w in rep["witnesses"] if w["witness"] == "factor"]
    assert {w["group"] for w in factor} == {"con", "arm"}
    for w in factor:
        assert w["median_width_multiplier"] == pytest.approx(1.1)
        assert w["share_multiplier_at_most_1"] == 0.0
        assert w["n"] > 0 and "pass" not in w and "fires" not in w
    # A zeroed factor (the uncorrected interval equal to the shipped one) reads a share of 1.
    for raw in data.values():
        raw["raw_lo"][:], raw["raw_hi"][:] = raw["lo"], raw["hi"]
    rep = {"witnesses": []}
    sas._witnesses(data, rep)
    for w in rep["witnesses"]:
        if w["witness"] == "factor":
            assert w["median_width_multiplier"] == pytest.approx(1.0)
            assert w["share_multiplier_at_most_1"] == 1.0
    # The null reports its point, its interval and the mean root shift, and fires nothing.
    assert sas.BY_NAME["null_v_only"].R == 2400
    n = 400
    null: dict[str, Any] = {f: np.full((n, 2), np.nan) for f in sas.FIELDS}
    psi = np.random.default_rng(1).normal(0.0, 1.0, n)
    null["psi"][:] = psi[:, None]
    null["truth"][:] = 0.0
    null["df"][:] = np.inf
    null["sup"][:] = 1.0
    null["lab"][:] = 0.0
    null["shift"][:] = 1.21
    half = 1.96 * np.std(psi, ddof=1)
    null["lo"][:], null["hi"][:] = (psi - half)[:, None], (psi + half)[:, None]
    null["errors"] = np.array([""] * n)
    null["reps"] = np.arange(n)
    got = sas.control_reading("null", null, None)
    assert "fires" not in got
    for r in got["readings"].values():
        assert r["ratio"] == pytest.approx(1.0, abs=0.01) and r["point_in_band"]
        assert r["mean_root_shift"] == pytest.approx(1.1)
        assert "fires" not in r and r["interval_in_band"] is bool(
            sas.NULL_BAND[0] <= r["ratio_ci"][0] and r["ratio_ci"][1] <= sas.NULL_BAND[1]
        )


def test_the_calibration_controls_change_the_fit() -> None:
    # Each control must move the interval it mutates: on one draw, M1 removes the calibration
    # record and M2 and M3 change the half width; psi is unchanged and the shipped fit is
    # untouched afterwards.
    cell = sas.BY_NAME["L0.02_noid"]
    shipped = sas.one_rep(cell, 0)["ey1"]
    assert np.isfinite(shipped["shift"])
    width = shipped["hi"] - shipped["lo"]
    for control in sas.CONTROLS:
        mutated = sas.one_rep(dataclasses.replace(cell, control=control), 0)["ey1"]
        assert mutated["psi"] == pytest.approx(shipped["psi"], abs=1e-12), control
        assert mutated["hi"] - mutated["lo"] != pytest.approx(width, rel=1e-6), control
        assert bool(np.isnan(mutated["shift"])) is (control == "M1"), control
    again = sas.one_rep(cell, 0)["ey1"]
    assert (again["lo"], again["hi"]) == (shipped["lo"], shipped["hi"])


def test_the_paired_controls_read_their_width_ratio() -> None:
    cell = sas.BY_NAME["M2_shuffled"]
    assert cell.pair == "scale_L0.0065_noid"
    n = 40
    raw: dict[str, Any] = {f: np.full((n, 2), np.nan) for f in sas.FIELDS}
    base: dict[str, Any] = {f: np.full((2 * n, 3), np.nan) for f in sas.FIELDS}
    for r in (raw, base):
        m = r["psi"].shape[0]
        r["psi"][:] = np.linspace(-0.1, 0.1, m)[:, None]
        r["truth"][:] = 0.0
        r["df"][:] = np.inf
        r["sup"][:] = 1.0
        r["lab"][:] = 0.0
        r["errors"] = np.array([""] * m)
        r["reps"] = np.arange(m)
    base["lo"][:], base["hi"][:] = -1.0, 1.0
    raw["lo"][:], raw["hi"][:] = -0.9, 0.9
    got = sas.control_reading("M2", raw, base)
    assert got["fires"]
    for r in got["readings"].values():
        assert r["width_ratio"] == pytest.approx(0.9) and r["paired"] == n
    raw["lo"][:], raw["hi"][:] = -0.96, 0.96
    assert not sas.control_reading("M2", raw, base)["fires"]


def test_the_f18_laws_draw_and_fit() -> None:
    from tests.studies import sparse_arm_support_laws as laws

    law = sas._mix(30, 0.9, 0.02) | {"noise": 3}
    d, cov = laws.draw(law, np.random.default_rng(3))
    plain, plain_cov = laws.draw(sas._mix(30, 0.9, 0.02), np.random.default_rng(3))
    assert cov == [*plain_cov, "z0", "z1", "z2"]
    assert np.array_equal(d["A"], plain["A"]) and np.array_equal(d["Y"], plain["Y"])
    truths = laws.law_truths(sas._arm3(0.03), {})
    assert truths["att[2.0 vs 0.0]"] == truths["ate[2.0 vs 0.0]"]
    with pytest.raises(ValueError, match="modifier"):
        laws.fit(
            law,
            d,
            cov,
            estimands=("ate",),
            cross_fit=True,
            clustered=False,
            learner="c1",
            random_state=1,
            modifier="other",
        )


def test_truths_match_the_recorded_inputs() -> None:
    assert sas.truth_error() < 1e-12


def test_cluster_constant_weights_keep_the_other_laws_draws() -> None:
    """``wclust`` (X151-F5 0.2.12 review 1, the clustered heavy cell) draws one weight a cluster;
    without it a weighted law draws exactly as before, so the registered cells are unchanged."""
    from tests.studies import sparse_arm_support_laws as laws

    law = {
        "type": "weighted",
        "k": 6,
        "hi": 0.9,
        "lo": 0.2,
        "sig": 0.4,
        "fac": 1.0,
        "J": 20,
        "M": 5,
    }
    plain, _ = laws.draw(law, np.random.default_rng(7))
    clustered, _ = laws.draw({**law, "wclust": True}, np.random.default_rng(7))
    assert plain.groupby("cl")["w"].nunique().max() > 1
    assert clustered.groupby("cl")["w"].nunique().max() == 1
    assert np.array_equal(plain["A"], clustered["A"])
    assert np.array_equal(plain["Y"], clustered["Y"])


def test_seed_streams_are_distinct_and_private() -> None:
    roots = [sas.seed_root(cell.name) for cell in sas.CELLS]
    assert len(set(roots)) == len(roots)
    boots = [sas.boot_seed(c.name, e) for c in sas.CELLS for e in c.estimands]
    assert len(set(boots)) == len(boots)
    assert not set(roots) & set(boots)
    # a rerun cell leaves the stream of revision F18, and a carried cell keeps it
    for cell in sas.CELLS:
        old = zlib.crc32(f"{sas.SEED_PREFIX}|{cell.name}".encode())
        assert (sas.seed_root(cell.name) == old) is (cell.name not in sas.RERUN), cell.name
    share = zlib.crc32(f"{sas.SHARE_PREFIX}|ct_equal100".encode())
    assert share not in {*roots, *boots}
    states = {
        tuple(rng.bit_generator.state["state"].values())
        for cell in ("L0.02_id", "W")
        for rep in (0, 1)
        for rng in [sas.replicate_seeds(cell, rep)[0]]
    }
    assert len(states) == 4
    pattern = re.compile(r'"sparse-arm-support(-boot|-x313|-x313-share)?"')
    users = {
        p.relative_to(ROOT).as_posix()
        for top in ("src", "tests")
        for p in (ROOT / top).rglob("*.py")
        if p.name != Path(__file__).name and pattern.search(p.read_text(encoding="utf-8"))
    }
    assert users == {"tests/studies/sparse_arm_support.py"}


def _att_rows(cell: sas.Cell, c_lab: np.ndarray, covered: np.ndarray, label_floor: float) -> dict:
    """Constructed replicates of ``cell``: every estimand carries ``c_lab`` and ``covered``, and
    the label at ``label_floor``."""
    n, E = c_lab.size, len(cell.estimands)
    raw: dict = {f: np.full((n, E), np.nan) for f in sas.FIELDS}
    row = {"c_lab": c_lab, "c_fac": c_lab, "truth": np.zeros(n), "hi": np.ones(n)}
    row |= {"lo": np.where(covered, -1.0, 0.5), "lab": (c_lab < label_floor).astype(float)}
    row |= {"sup": np.ones(n), "raw_ic": np.ones(n), "outranked": np.zeros(n)}
    row |= {"psi": np.linspace(-1, 1, n), "df": np.full(n, np.inf), "parity": np.zeros(n)}
    for f, v in row.items():
        raw[f][:] = v[:, None]
    return raw | {"errors": np.array([""] * n), "reps": np.arange(n)}


def test_safety_reads_the_att_floor() -> None:
    cell = sas.BY_NAME["SATT0.02_3"]
    c_lab = np.array([22.0, 22.0, 30.0])
    for est, labelled, mismatches in (
        ("att", [1.0, 0.0, 0.0], 1),  # unlabelled at 22 < F_att
        ("ate", [1.0, 0.0, 0.0], 1),  # labelled at 22 >= F
        ("att", [1.0, 1.0, 0.0], 0),
        ("ate", [0.0, 0.0, 0.0], 0),
    ):
        z = {"c_lab": c_lab, "c_fac": c_lab, "raw_ic": np.ones(3), "outranked": np.zeros(3)}
        z["lab"] = np.array(labelled)
        assert sas.safety(cell, est, z)["mismatches"] == mismatches, (est, labelled)
    z = {"c_lab": c_lab, "c_fac": c_lab, "raw_ic": np.ones(3), "outranked": np.zeros(3)}
    z["lab"] = np.ones(3)  # in sample the ATT keeps F_is = 160
    assert sas.safety(sas.BY_NAME["IS_S0.03_3"], "att", z)["mismatches"] == 0


def _safety_rows(**fields: list[float]) -> dict[str, np.ndarray]:
    n = len(fields["lab"])
    base = {"raw_ic": np.ones(n), "outranked": np.zeros(n)}
    return base | {k: np.array(v) for k, v in fields.items()}


def test_the_safety_check_reads_both_label_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fits: under the floor, under the count floor alone, and under neither. Dropping the
    count floor from the check, or its label from the library, is a mismatch."""
    cell = sas.BY_NAME["ct_equal100"]
    shipped = _safety_rows(c_lab=[15.0, 30.0, 30.0], c_fac=[5.0, 1.5, 5.0], lab=[1.0, 1.0, 0.0])
    assert sas.safety(cell, "ey1", shipped)["mismatches"] == 0
    dropped = shipped | {"lab": np.array([1.0, 0.0, 0.0])}
    assert sas.safety(cell, "ey1", dropped)["mismatches"] == 1
    added = shipped | {"lab": np.ones(3)}
    assert sas.safety(cell, "ey1", added)["mismatches"] == 1
    monkeypatch.setitem(sas.PINS, "ARM_LEVERAGE_COUNT_FLOOR", 0.0)
    assert sas.safety(cell, "ey1", shipped)["mismatches"] == 1


def test_the_label_check_reads_the_recomputed_label() -> None:
    z = {"raw_ic": np.ones(5), "outranked": np.array([0.0, 0.0, 0.0, 0.0, 1.0])}
    z |= {"lab": np.array([1.0, 0.0, 1.0, 0.0, 0.0])}
    z |= {"expected": np.array([1.0, 0.0, 0.0, np.nan, 1.0])}
    assert sas.label_exact(z) == {"fits": 3, "mismatches": 1}
    z["lab"][2] = 0.0
    assert sas.label_exact(z) == {"fits": 3, "mismatches": 0}


@functools.cache
def _concentrated_fit() -> dict[str, dict[str, float]]:
    """The first replicate of ``ct_equal100`` whose count floor alone labels an arm mean."""
    cell = sas.BY_NAME["ct_equal100"]
    return sas.one_rep(cell, CONCENTRATED[0])


#: A replicate of ``ct_equal100`` and the arm mean that its count floor alone labels.
CONCENTRATED = (4, "ey0")


def test_a_refit_without_the_count_floor_fails_both_label_checks() -> None:
    cell, est = sas.BY_NAME["ct_equal100"], CONCENTRATED[1]
    z = {k: np.array([v]) for k, v in _concentrated_fit()[est].items()}
    assert z["c_lab"][0] > cell.floor(est) and z["c_fac"][0] < 2.0
    assert z["expected_count"][0] == pytest.approx(z["c_fac"][0], rel=1e-9)
    assert (z["lab"][0], z["expected"][0], z["no_count_floor_lab"][0]) == (1.0, 1.0, 0.0)
    for check in (sas.label_exact, lambda z, label: sas.safety(cell, est, z, label)):
        assert check(z, "lab")["mismatches"] == 0
        assert check(z, "no_count_floor_lab")["mismatches"] == 1


def test_a_clustered_interval_is_continuous_at_the_count_floor() -> None:
    """The fit below the floor takes the clustered rule: over 1 degree of freedom, and a factor of
    at most 2 (the uncorrected interval reads at least the normal quantile)."""
    z = _concentrated_fit()[CONCENTRATED[1]]
    assert z["df"] > 1.0
    shipped, raw = z["hi"] - z["lo"], z["raw_hi"] - z["raw_lo"]
    quantiles = stats.t.ppf(0.975, z["df"]) / stats.norm.ppf(0.975)
    assert 1.0 < shipped / raw <= math.sqrt(2.0) * quantiles * (1 + 1e-12)


def test_units_without_the_later_fields_still_read() -> None:
    cell = sas.BY_NAME["iid_equal100_noid"]
    raw = _att_rows(cell, np.array([30.0, 10.0]), np.ones(2, bool), 20.0)
    for name in sas.LATER_FIELDS:
        del raw[name]
    z = sas.arrays(cell, raw, "ey1")
    assert all(np.isnan(z[name]).all() for name in sas.LATER_FIELDS)
    assert sas.label_exact(z)["fits"] == 0
    with pytest.raises(KeyError):
        sas.arrays(cell, {k: v for k, v in raw.items() if k != "c_fac"}, "ey1")


def _ct_rows(below: float, above: float, labelled: float, n: int = 20_000) -> dict:
    """``ct_equal100`` with 5% of the fits at a count of 1.5 and 5% at 2.5, covering at ``below``
    and ``above``, and a share ``labelled`` of labels."""
    cell = sas.BY_NAME["ct_equal100"]
    k = n // 20
    c_fac = np.r_[np.full(k, 1.5), np.full(k, 2.5), np.full(n - 2 * k, 30.0)]
    covered = np.ones(n, bool)
    covered[: round(k * (1 - below))] = False
    covered[k : k + round(k * (1 - above))] = False
    raw = _att_rows(cell, np.full(n, 60.0), covered, 20.0)
    raw["c_fac"][:] = c_fac[:, None]
    raw["lab"][:] = (np.arange(n) < round(labelled * n)).astype(float)[:, None]
    raw["raw_lo"][:], raw["raw_hi"][:] = raw["lo"], raw["hi"]
    return {cell.name: raw}


def test_the_side_gates_read_each_side_of_the_count_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    shares = {est: {"labelled": 2_000, "fits": 40_000} for est in sas.ATT4}
    monkeypatch.setattr(sas, "inputs", lambda: {"ct_shares": shares})
    for below, above, red in (
        (0.97, 0.97, set()),
        (0.92, 0.97, {"below"}),
        (0.97, 0.92, {"above"}),
    ):
        rep: dict = {"sides": [], "rule3": [], "count_floor": []}
        sas._ct_label(_ct_rows(below, above, 0.05), rep)
        assert {r["side"] for r in rep["sides"] if not r["pass"]} == red
        assert all(r["pass"] for r in rep["rule3"])
    # a dropped or an added label moves the share out of its interval
    for labelled in (0.04, 0.06):
        rep = {"sides": [], "rule3": [], "count_floor": []}
        sas._ct_label(_ct_rows(0.97, 0.97, labelled), rep)
        assert not any(r["pass"] for r in rep["rule3"])


def test_the_carried_gap_and_a_moved_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert sas.carried_gap(math.nan, math.nan) == sas.carried_gap(math.inf, math.inf) == 0.0
    assert sas.carried_gap(math.nan, 1.0) == sas.carried_gap(1.0, math.inf) == math.inf
    assert sas.carried_gap(1001.0, 1000.0) == pytest.approx(1e-3)
    # the proof refits the committed replicates, so a moved field fails it
    cell = dataclasses.replace(sas.BY_NAME["W"], R=sas.BY_NAME["W"].unit)
    monkeypatch.setitem(sas.BY_NAME, "W", cell)
    rows = [sas.one_rep(cell, rep) for rep in range(sas.CARRY_REPS)]
    stored = {}
    for f in sas.SCALARS:
        full = np.full((cell.R, len(cell.estimands)), np.nan)
        full[: sas.CARRY_REPS] = [[row[e][f] for e in cell.estimands] for row in rows]
        stored[f] = full
    here = sas.provenance() | {"head": "a" * 40, "dirty": False}
    meta = {"head": sas.CARRIED_HEAD, "pins": sas.CARRIED_PINS} | {k: here[k] for k in sas.RUNTIME}
    meta["python"] = "x"
    file = sas.unit_path(tmp_path / sas.key_of(sas.CARRIED_HEAD, False), "W", 0, cell.unit)
    file.parent.mkdir(parents=True)

    def prove(name: str, fields: dict[str, np.ndarray]) -> dict[str, Any]:
        np.savez(file, meta=np.array(json.dumps(meta)), **fields)
        out = tmp_path / name / sas.key_of(here["head"], False)
        return sas.carry_cell((str(tmp_path), str(out), "W", json.dumps(here)))

    good = prove("good", stored)
    assert good["pass"] and good["replicates"] == sas.CARRY_REPS
    assert good["runtime_differs"] == ["python"]
    assert not prove("moved", stored | {"df": stored["df"] + 1e-6})["pass"]
    # a later replicate under the count floor is refitted too, here against a row it cannot match
    rare = stored["c_fac"].copy()
    rare[30, 0] = 1.5
    got = prove("rare", stored | {"c_fac": rare})
    assert (got["replicates"], got["under_count_floor"], got["pass"]) == (21, 1, False)

    # the proof belongs to one commit, one set of pins and a clean tree
    assert [r["cell"] for r in sas.load_carry(tmp_path / "good", here["head"])] == ["W"]
    with pytest.raises(DataError, match="no proof"):
        sas.load_carry(tmp_path / "good", "b" * 40)
    # an infinite difference survives the file: the field is NaN on one side alone
    lost = prove("lost", stored | {"df": np.full_like(stored["df"], np.nan)})
    assert (lost["max_diff"], lost["pass"]) == (math.inf, False)
    (row,) = sas.load_carry(tmp_path / "lost", here["head"])
    assert (row["max_diff"], row["pass"]) == (math.inf, False)
    file = tmp_path / "good" / sas.key_of(here["head"], False) / "W.json"
    for change in ({"head": "a" * 12 + "b" * 28}, {"dirty": True}, {"pins": sas.CARRIED_PINS}):
        file.write_text(json.dumps(good | {"provenance": here | change}), encoding="utf-8")
        with pytest.raises(DataError, match="the proof of W"):
            sas.load_carry(tmp_path / "good", here["head"])


def test_no_correction_fires_where_the_uncorrected_side_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shares = {est: {"labelled": 2_000, "fits": 40_000} for est in sas.ATT4}
    monkeypatch.setattr(sas, "inputs", lambda: {"ct_shares": shares})
    data = _ct_rows(0.97, 0.97, 0.05)
    raw = data["ct_equal100"]
    low = np.flatnonzero(raw["c_fac"][:, 0] < 2.0)
    for covered, fires in ((1.0, False), (0.88, True)):
        raw["raw_lo"][:], raw["raw_hi"][:] = -1.0, 1.0
        raw["raw_lo"][low[round(covered * low.size) :]] = 0.5
        rep: dict = {"sides": [], "rule3": [], "count_floor": [], "mutations": []}
        sas._ct_label(data, rep)
        sas._mutations(data, rep)
        got = {m["mutation"]: m for m in rep["mutations"]}["no_correction"]
        assert got["fires"] is fires
        assert set(got["groups"]) == set(sas.SIDE_GROUPS)
        # the reported ranges hold no gate
        assert all("pass" not in r for r in rep["count_floor"] if "group" in r)


@pytest.mark.parametrize("fault", ["none", "added label", "one label kept"])
def test_the_count_floor_control_fires_only_on_the_labels_it_drops(
    fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    shares = {est: {"labelled": 2_000, "fits": 40_000} for est in sas.ATT4}
    monkeypatch.setattr(sas, "inputs", lambda: {"ct_shares": shares})
    data = _ct_rows(0.97, 0.97, 0.05)
    raw = data["ct_equal100"]
    raw["expected"] = raw["lab"].copy()
    lifted = raw["no_count_floor_lab"] = raw["lab"].copy()
    if fault == "added label":
        # Every label stays, and one more on each estimand differs from the expected label.
        lifted[np.flatnonzero(raw["lab"][:, 0] == 0)[0]] = 1.0
    else:
        lifted[:] = 0.0
        if fault == "one label kept":
            lifted[np.flatnonzero(raw["lab"][:, 0] == 1)[0]] = 1.0
    rep: dict = {"sides": [], "rule3": [], "count_floor": [], "mutations": []}
    sas._ct_label(data, rep)
    sas._mutations(data, rep)
    got = {m["mutation"]: m for m in rep["mutations"]}["no_count_floor"]
    assert min(got["mismatches"].values()) > 0
    assert got["fires"] is (fault == "none")


def test_uncal_scale_reads_the_width_at_the_raw_propensity() -> None:
    cell = sas.BY_NAME[sas.UNCAL_CELL]
    raw = _att_rows(cell, np.full(50, 60.0), np.ones(50, bool), 20.0)
    for shift, fires in ((1.0, False), (1.21, True)):
        raw["shift"][:] = shift
        got = sas.uncal_reading(raw)
        assert got["fires"] is fires
        for est in sas.UNCAL_ESTIMANDS:
            assert got["readings"][est]["width_ratio"] == pytest.approx(1 / math.sqrt(shift))


def test_att_pool_fails_when_the_floor_admits_an_undercovered_band() -> None:
    # A nonzero witness: [20, 24) covers at 0.80, every fit at or above 24 at 0.95. Labelled
    # and read at 24 the pool passes; labelled and read at 20 it admits [20, 24) and fails.
    cell = sas.BY_NAME["ATT15_0.85_noid"]
    N = sas.ATT_POOL[cell.name]
    blocks = ((22.0, 1200, 0.80), (30.0, 1600, 0.95), (100.0, 2000, 0.95))
    c_lab = np.concatenate([np.full(n, c) for c, n, _p in blocks])
    covered = np.concatenate([np.arange(n) < round(p * n) for _c, n, p in blocks])
    # replicates past D7's N are not read: they never cover, and the pool still passes at 24
    c_lab = np.concatenate([c_lab, np.full(1000, 30.0)])
    covered = np.concatenate([covered, np.zeros(1000, bool)])
    assert c_lab.size == N + 1000
    at24 = {cell.name: _att_rows(cell, c_lab, covered, 24.0)}
    at20 = {cell.name: _att_rows(cell, c_lab, covered, 20.0)}
    assert sas.att_pool_counts(at24) == [(1600, 1520), (2000, 1900)]
    assert sas.att_pool_judge(sas.att_pool_counts(at24))["pass"]
    low = sas.att_pool_counts(at20, floor=20.0)
    assert low == [(2800, 2480), (2000, 1900)]
    assert not sas.att_pool_judge(low)["pass"]
    assert sas.summarize(at24)["gates"]["att_pool"]
    assert not sas.summarize(at24 | {cell.name: _att_rows(cell, c_lab, ~covered, 24.0)})["gates"][
        "att_pool"
    ]


def test_att_rule1_rejects_one_undercovered_cell_band() -> None:
    # A nonzero witness for rule 1': one member's [F_att, 2F_att) covers at 0.88 on 400 fits,
    # which the pooled bands of a large pool can absorb; the per-cell test rejects it.
    cell = sas.BY_NAME["ATT15_0.85_noid"]
    N = sas.ATT_POOL[cell.name]
    blocks = ((30.0, 400, 0.88), (60.0, N - 400, 0.95))
    c_lab = np.concatenate([np.full(n, c) for c, n, _p in blocks])
    covered = np.concatenate([np.arange(n) < round(p * n) for _c, n, p in blocks])
    rows = sas.att_rule1({cell.name: _att_rows(cell, c_lab, covered, 24.0)})
    got = {r["band"]: r for r in rows}
    assert (got["[F,2F)"]["n"], got["[F,2F)"]["x"]) == (400, 352)
    assert got["[F,2F)"]["rejected"] and not got["[2F,4F)"]["rejected"]
    assert not got["[4F,inf)"]["tested"] and got["[4F,inf)"]["pass"]
    good = sas.att_rule1({cell.name: _att_rows(cell, c_lab, np.ones(N, bool), 24.0)})
    assert all(r["pass"] for r in good)
    assert sas.att_rule1({}) == []


@pytest.mark.parametrize(
    ("bands", "merged", "passes"),
    [
        ([(2000, 1900), (2500, 2375)], [[0], [1]], True),
        ([(3000, 2850), (500, 470)], [[0, 1]], True),  # the top band merges down
        ([(500, 470), (3000, 2850)], [[0, 1]], True),  # a bottom remainder joins
        ([(400, 380), (500, 475)], [], False),  # unresolved
        ([(1000, 935), (3000, 2850)], [[0], [1]], False),  # lower end 0.914 < 0.92 alone
        ([(20000, 18800), (3000, 2850)], [[0], [1]], False),  # 0.94 rejects at 0.945
    ],
)
def test_att_pool_judge_merges_tests_and_bounds(
    bands: list[tuple[int, int]], merged: list[list[int]], passes: bool
) -> None:
    got = sas.att_pool_judge(bands)
    assert [r["bands"] for r in got["merged"]] == merged
    assert got["pass"] is passes


def test_smoke_cells_run_and_checkpoints_load(tmp_path: Path) -> None:
    cells = "L0.02_id,W"
    sas.main(["run", "--smoke", "--cells", cells, "--reps", "1", "--output", str(tmp_path)])
    head, data = sas.load(tmp_path, None, allow_partial=True, smoke=True)
    assert set(data) == set(cells.split(","))
    for name, raw in data.items():
        assert list(raw["errors"]) == [""], name
        assert np.isfinite(raw["psi"]).all(), name
        assert np.nanmax(np.abs(raw["parity"])) == 0.0, name
    report = sas.summarize(data)
    assert report["gates"]["implementation"]
    # a clustered fit without a recomputed label fails the label check
    data["L0.02_id"]["expected"][:] = np.nan
    checks = {r["check"]: r for r in sas.summarize(data)["implementation"]}
    assert (checks["label"]["mismatches"], checks["label"]["pass"]) == (0, False)

    with pytest.raises(DataError, match="1 replicates, declared 10400"):
        sas.load(tmp_path, None, allow_partial=False, smoke=True)

    unit = next((tmp_path / sas.key_of(head, True) / "W").glob("*.npz"))
    z = dict(np.load(unit, allow_pickle=False))
    meta = json.loads(str(z["meta"]))
    z["reps"] = np.array([1])
    doctored = unit.parent / "00001-00002.npz"
    for change, message in (
        ({"head": "0" * 40}, "more than one HEAD"),
        ({"seed_prefix": "other"}, "seed prefix"),
        ({"pins": sas.CARRIED_PINS}, "pins"),
    ):
        z["meta"] = np.array(json.dumps(meta | change))
        np.savez_compressed(doctored, **z)
        with pytest.raises(DataError, match=message):
            sas.load(tmp_path, None, allow_partial=True, smoke=True)


def test_run_guard_refuses_partial_runs_outside_smoke(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="smoke"):
        sas.main(["run", "--cells", "W", "--output", str(tmp_path)])


def _att_weight_rows(shipped_sup: np.ndarray, mutated_sup: np.ndarray, covered: np.ndarray) -> dict:
    """``mix6_noid`` replicates whose ``att_weight_`` replay supports ``mutated_sup`` and covers
    ``covered``; the shipped rule supports ``shipped_sup``."""
    cell = sas.BY_NAME["mix6_noid"]
    raw = _att_rows(cell, np.where(shipped_sup, 30.0, 10.0), np.ones(shipped_sup.size, bool), 24.0)
    n = shipped_sup.size
    raw["att_weight_sup"][:] = 1.0
    raw["att_weight_lab"][:] = (~mutated_sup).astype(float)[:, None]
    raw["att_weight_lo"][:] = np.where(covered, -1.0, 0.5)[:, None]
    raw["att_weight_hi"][:] = 1.0
    assert raw["c_lab"].shape[0] == n
    return {"mix6_noid": raw}


def test_att_weight_reads_only_the_fits_it_newly_supports() -> None:
    # Review 2, M1: the mutation fires on the fits labelled under the shipped rule that it
    # supports, not on the shipped fits; a few hundred under-covered shipped fits alone, which
    # the shipped interval would fail anyway, must not make the control fire.
    n = 3600
    shipped = np.arange(n) < 265
    rep = {"mutations": []}
    # the mutation supports nothing new: the shipped fits cover 0.85, yet the control is silent
    covered = np.arange(n) % 20 >= 3
    sas._mutations(_att_weight_rows(shipped, shipped, covered), rep)
    got = rep["mutations"][0]
    assert (got["mutation"], got["n"], got["fires"]) == ("att_weight", 0, False)
    # it newly supports every labelled fit, covering 0.83: it fires
    rep = {"mutations": []}
    covered = np.arange(n) % 100 >= 17
    sas._mutations(_att_weight_rows(shipped, np.ones(n, bool), covered), rep)
    got = rep["mutations"][0]
    assert got["n"] == n - 265 and got["fires"]
    # under NEWLY_SUPPORTED_MIN newly supported fits do not fire, however badly they cover
    rep = {"mutations": []}
    mutated = np.arange(n) < 265 + sas.NEWLY_SUPPORTED_MIN - 1
    sas._mutations(_att_weight_rows(shipped, mutated, np.zeros(n, bool)), rep)
    got = rep["mutations"][0]
    assert got["n"] == sas.NEWLY_SUPPORTED_MIN - 1 and got["coverage"] == 0.0 and not got["fires"]
    # newly supported fits that cover at 0.95 do not fire
    rep = {"mutations": []}
    covered = np.arange(n) % 20 >= 1
    sas._mutations(_att_weight_rows(shipped, np.ones(n, bool), covered), rep)
    assert not rep["mutations"][0]["fires"]


# ------------------------------------------------------------------- the committed record
RECORD = Path(__file__).resolve().parents[1] / "canonical" / "sparse_arm_support"


def _record(name: str) -> dict:
    return json.loads((RECORD / name).read_text(encoding="utf-8"))


def test_the_committed_record_passes_on_the_library_as_it_stands() -> None:
    # The test goes red if a gate fails or if the library's constants move off the record's.
    summary, prov = _record("summary.json"), _record("provenance.json")
    assert summary["verdict"] == prov["verdict"] == "pass"
    assert {"implementation", "sides", "rule3", "mutations"} < set(summary["gates"])
    assert all(summary["gates"].values())
    assert not summary["partial"] and not summary["flagged"]
    checks = {r["check"]: r for r in summary["implementation"]}
    assert checks["pins"]["library"] == sas.PINS == sas.library_pins()
    fits = sum(c.R * len(c.estimands) for c in sas.CELLS)
    due = sum(c.R * len(c.estimands) for c in sas.CELLS if c.clustered)
    assert (checks["safety"]["fits"], checks["safety"]["mismatches"]) == (fits, 0)
    # no fit's status hides the sparse label
    assert checks["safety"]["outranked_below_floor"] == 0
    assert (checks["label"]["fits"], checks["label"]["due"]) == (due, due)
    assert checks["label"]["mismatches"] == 0


def test_the_count_floor_control_fires_on_the_labels_of_that_floor() -> None:
    summary = _record("summary.json")
    control = next(r for r in summary["mutations"] if r["mutation"] == "no_count_floor")
    only = {r["est"]: r["n"] for r in summary["count_floor"] if r["reading"] == "count floor alone"}
    assert control["mismatches"] == only and min(only.values()) > 0


def test_the_provenance_names_the_run_of_each_cell() -> None:
    summary, prov = _record("summary.json"), _record("provenance.json")
    run, old = prov["run"], prov["baseline"]["run"]
    assert run == summary["head"] and old.startswith(sas.CARRIED_HEAD[:12]) and run != old
    assert {c.name for c in sas.CELLS} == set(prov["cells"])
    assert set(prov["selection"]["cells"]) == set(sas.RERUN)
    for name, cell in prov["cells"].items():
        assert cell["run"] == (run if name in sas.RERUN else old), name
    assert prov["replicates"] == sum(c.R for c in sas.CELLS) == 215_600
    assert prov["selection"]["replicates"] == sum(sas.BY_NAME[n].R for n in sas.RERUN)
    assert prov["errored_replicates"] == 0
    for name, digest in prov["artifacts"].items():
        assert hashlib.sha256((RECORD / name).read_bytes()).hexdigest() == digest, name
    # the carried cells are proved by refits at the run's commit
    carry = next(r for r in summary["implementation"] if r["check"] == "carry")
    assert prov["carry"]["check"] == {k: v for k, v in carry.items() if k != "check"}
    assert carry["pass"] and carry["cells"] == len(sas.CELLS) - len(sas.RERUN)


def test_the_committed_gates_follow_from_their_rows() -> None:
    # A tampered row moves its gate: each gate is recomputed by summarize's own rule, and every
    # coverage row's pass is its 99% lower end against its bar.
    summary = _record("summary.json")
    rows = {g: summary[g] for g in summary["gates"]}
    gates = {g: all(r["pass"] for r in rows[g]) for g in rows if g != "mutations"}
    gates["mutations"] = all(r["fires"] for r in rows["mutations"])
    assert gates == summary["gates"]
    for gate in ("calibration", "coverage"):
        for r in rows[gate]:
            assert r["pass"] == (r["cov_ci"][0] >= sas.COVERAGE_BAR), (gate, r["cell"], r["est"])
    for r in rows["bands"]:
        bar = sas.BAND_BY_NAME[r["band"]].bar
        assert r["pass"] == (r["cov_ci"][0] >= bar), (r["band"], r["group"])


def _span(rows: list[dict], key: str) -> str:
    return f"{min(r[key] for r in rows):.3f} to {max(r[key] for r in rows):.3f}"


def test_the_readings_the_docs_quote_are_the_records() -> None:
    summary = _record("summary.json")
    page = (ROOT / "docs/technical-reference/inference.md").read_text(encoding="utf-8")
    text = " ".join(page.split())
    gated = summary["calibration"]
    scale = [r for r in gated if r["cell"].startswith("scale_")]
    three = [r for r in summary["reported"] if r["cell"] == "A3_ATT"]
    assert len(scale) == 8 and len(three) == 2
    for rows in (gated, scale, three):
        assert f"{_span(rows, 'coverage')}, with an SE ratio of {_span(rows, 'ratio')}" in text
    only = {r["est"]: r for r in summary["count_floor"] if r["reading"] == "count floor alone"}
    reported = {
        r["est"]: r for r in summary["reported"] if r["cell"] == "ct_equal100" and "rule" not in r
    }
    names = {"ate": "ATE", "ey1": "treated mean", "ey0": "control mean", "att": "ATT"}
    assert set(only) == set(names)
    for est, r in only.items():
        whole = reported[est]
        row = f"| {names[est]} | {100 * whole['labelled'] + 1e-9:.1f}% | {r['n']}"
        row += f" | {r['median_width_ratio']:.2f} | {r['uncorrected_coverage']:.3f}"
        row += f" | {r['coverage']:.3f} | {whole['coverage']:.3f} |"
        assert row in text, row
    arm = next(
        r["uncorrected"] for r in summary["sides"] if (r["group"], r["side"]) == ("arm", "below")
    )
    low, high = arm["cov_ci"]
    assert f"it covers {arm['coverage']:.3f} (99% interval {low:.3f} to {high:.3f})" in text
    # no jump at the count floor, on the treated mean
    below, above = (
        next(
            r
            for r in summary["count_floor"]
            if (r["reading"], r.get("est")) == (f"count in {band}", "ey1")
        )
        for band in ("[1.9, 2.0)", "[2.0, 2.1)")
    )
    assert f"the {above['n']} fits with a count from 2.0 to 2.1" in text
    assert f"a median of {above['median_df']:.1f} degrees of freedom" in text
    assert f"{above['median_width_ratio']:.2f} times the uncorrected width" in text
    assert (
        f"the {below['n']} fits with a count from 1.9 to 2.0 have {below['median_df']:.1f}"
        f" and {below['median_width_ratio']:.2f}" in text
    )
    # the DR-TMLE reading
    dr = {r["est"]: r for r in summary["reported"] if r["cell"] == "DRTMLE_scale"}
    assert f"covers {dr['ey1']['coverage']:.3f} for the treated mean" in text
    assert f"and {dr['ate']['coverage']:.3f} for the ATE" in text
    se = _record("provenance.json")["drtmle_scale"]["readings"]
    one, two = (se[est]["median_se_over_sd"] for est in ("ey1", "ate"))
    assert f"The median standard error is {one:.2f} and {two:.2f} of the spread" in text
    # the bar that revision F18 set, on the average it used
    shares = {r["est"]: r for r in summary["rule3"] if r["rule"] == "3a"}
    old = [(shares[est]["law"] + 1 - reported[est]["labelled"]) / 2 for est in ("ate", "att")]
    assert max(old) < sas.RULE3_SHARE
    assert f"they still miss it here ({100 * old[0]:.1f}% and {100 * old[1]:.1f}%)" in text
