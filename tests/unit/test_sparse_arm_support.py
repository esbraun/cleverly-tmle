"""Design checks of the registered ``sparse-arm-support`` study (no study run)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from cleverly.exceptions import DataError
from tests.studies import sparse_arm_support as sas

ROOT = Path(__file__).resolve().parents[2]


def test_cells_and_sizes_are_declared() -> None:
    names = [cell.name for cell in sas.CELLS]
    assert len(names) == len(set(names))
    for cell in sas.CELLS:
        assert cell.R % sas.R_STEP == 0, cell.name
        assert cell.R % cell.unit == 0, cell.name
        assert cell.gated or cell.R == 2000, cell.name
        assert cell.floor == (20.0 if cell.cross_fit else 160.0), cell.name
    gated = {cell.name for cell in sas.CELLS if cell.gated}
    readings = {c for c, _e in sas.CALIBRATION + sas.COVERAGE} | set(sas.STRATUM_CELLS)
    for band in sas.BANDS:
        readings |= {c for members in band.members.values() for c, _e in members}
    assert readings <= gated
    for cell, est in sas.CALIBRATION + sas.COVERAGE:
        assert est in sas.BY_NAME[cell].estimands, (cell, est)
    assert sum(cell.R for cell in sas.CELLS) == 140_000


def test_pins_are_the_library_constants() -> None:
    assert sas.library_pins() == sas.PINS
    assert sas.PINS["CLUSTER_ARM_ALLOWANCE"] == pytest.approx((1.959963984540054**2 + 1) / 2)
    assert sas.PINS["ARM_LEVERAGE_ALLOWANCE"] == 0.0
    assert not sas.PINS["CLUSTER_ARM_TRANSFER"]
    assert not sas.PINS["CLUSTER_ARM_LABEL"]


def test_family_meets_its_bar_with_primaries_over_the_minimum() -> None:
    each = sas.forecasts()
    assert sas.family(each) >= sas.FAMILY_BAR
    for block, readings in (("calibration", sas.CALIBRATION), ("coverage", sas.COVERAGE)):
        for cell, est in readings:
            assert each[f"{block} {cell}/{est}"].expected >= sas.MIN_SUPPORTED, (cell, est)
    assert all(f.pass_probability > 0.98 for f in each.values())


def test_coverage_readings_are_the_in_sample_and_mostly_supported_rows() -> None:
    for cell, est in sas.COVERAGE:
        if sas.BY_NAME[cell].kind == "is":
            assert sas.dev_reading(cell, est)["share"] > 0.5, (cell, est)


def test_mutation_controls_have_power() -> None:
    for name in ("raw", "wrong_arm", "att_weight", "A0"):
        assert sas.mutation_power(name) >= sas.MIN_POWER, name
    assert math.isnan(sas.mutation_power("weights_ignored"))


def test_truths_match_the_recorded_inputs() -> None:
    assert sas.truth_error() < 1e-12


def test_seed_streams_are_distinct_and_private() -> None:
    roots = [sas.seed_root(cell.name) for cell in sas.CELLS]
    assert len(set(roots)) == len(roots)
    boots = [sas.boot_seed(c.name, e) for c in sas.CELLS for e in c.estimands]
    assert len(set(boots)) == len(boots)
    assert not set(roots) & set(boots)
    states = {
        tuple(rng.bit_generator.state["state"].values())
        for cell in ("L0.02_id", "W")
        for rep in (0, 1)
        for rng in [sas.replicate_seeds(cell, rep)[0]]
    }
    assert len(states) == 4
    pattern = re.compile(r'"sparse-arm-support(-boot)?"')
    users = {
        p.relative_to(ROOT).as_posix()
        for top in ("src", "tests")
        for p in (ROOT / top).rglob("*.py")
        if p.name != Path(__file__).name and pattern.search(p.read_text(encoding="utf-8"))
    }
    assert users == {"tests/studies/sparse_arm_support.py"}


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
        ({"pins": sas.PINS | {"CLUSTER_ARM_LABEL": True}}, "pins"),
    ):
        z["meta"] = np.array(json.dumps(meta | change))
        np.savez_compressed(doctored, **z)
        with pytest.raises(DataError, match=message):
            sas.load(tmp_path, None, allow_partial=True, smoke=True)


def test_run_guard_refuses_partial_runs_outside_smoke(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="smoke"):
        sas.main(["run", "--cells", "W", "--output", str(tmp_path)])
