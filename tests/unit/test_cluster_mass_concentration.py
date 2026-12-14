"""The cluster-mass-concentration declaration loads, reads as declared, and a few cells run."""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from cleverly.exceptions import DataError
from tests.studies import cluster_mass_concentration as cmc
from tests.studies import cluster_mass_concentration_rule as rule

ROOT = Path(__file__).resolve().parents[2]


def test_cells_and_sizes_are_declared() -> None:
    assert len(cmc.CELLS) == 61
    assert len(cmc.BY_NAME) == 61
    assert all(cell.R % cmc.UNIT == 0 for cell in cmc.CELLS)
    assert cmc.BY_NAME["ltmle_re+_ltmle5"].R == 24_000
    assert cmc.BY_NAME["re+_fewlarge"].R == 12_000
    assert cmc.BY_NAME["re_lnorm1_J30"].R == 8_000
    assert cmc.BY_NAME["ctk4_equal40"].R == 2_000
    assert cmc.BY_NAME["ltmle_iid_giant0.5"].R == 2_000
    assert cmc.BY_NAME["iid_pois20_J100"].R == 8_000
    assert sum(cell.R for cell in cmc.CELLS) == 241_800


def test_point_family_sizes_every_reading_outside_the_at_risk_route() -> None:
    each = {
        f"{cell.name}/{est}": cmc.pass_probability(cell, est, at_point=True)
        for cell, est, _kind in cmc.gating_readings()
    }
    assert set(each) >= cmc.AT_RISK
    assert all(p >= cmc.POINT_READING for key, p in each.items() if key not in cmc.AT_RISK)
    assert cmc.pool_pass_probability(at_point=True) >= cmc.POINT_READING
    assert cmc.point_family() >= cmc.POINT_FAMILY


@pytest.mark.parametrize("key", sorted(cmc.AT_RISK))
def test_at_risk_readings_are_conservative_at_d2_and_pass_when_routed(key: str) -> None:
    cell, est = key.split("/")
    d2 = cmc.d2_reading(cell, est)
    assert float(d2["ratio"]) > 1, key
    assert cmc.pass_probability(cmc.BY_NAME[cell], est, routed=True) >= cmc.POINT_READING, key


def test_pooled_safety_reading_gates_under_its_owner() -> None:
    members = cmc.pooled()
    assert len(members) == 4
    assert not members & {f"{c.name}/{e}" for c, e, _k in cmc.gating_readings()}
    assert all(cmc.reading_type(*key.split("/")) == "safety" for key in members)
    assert cmc.inputs()["d2_pool"]["covered"] / cmc.inputs()["d2_pool"]["supported"] < 0.935
    assert 400 < cmc.pool_supported() < 500
    assert cmc.POOL_OWNER == "X151-F1"


def test_jk1_cell_reports_under_its_owner_and_gates_on_g3() -> None:
    assert cmc.owner(cmc.JK1_CELL, "ey1") == cmc.JK1_OWNER == "X151-F2"
    assert cmc.JK1_CELL in cmc.G3_SHARE_CELLS
    assert all(c.name != cmc.JK1_CELL for c, _e, _k in cmc.gating_readings())


def test_every_reading_has_a_d2_reading_and_a_type() -> None:
    for cell in cmc.CELLS:
        for est in cell.estimands:
            assert "share" in cmc.d2_reading(cell.name, est)
            assert cmc.reading_type(cell.name, est) in ("all", "supported", "safety", "label")
    with pytest.raises(DataError):
        cmc.d2_reading("iid_floor9", "att")


@pytest.mark.parametrize(
    ("cell", "est", "kind"),
    [
        ("ct_equal40", "ey1", "supported"),
        ("cv_fewlarge", "ate", "supported"),
        ("cvp_equal12x15", "ate", "all"),
        ("iid_unif2_18_J10", "ate", "safety"),
        ("iid_lnorm1_J30", "ate", "supported"),
        ("re_giant0.5", "ate", "label"),
    ],
)
def test_reading_types_of_plan_4a(cell: str, est: str, kind: str) -> None:
    assert cmc.reading_type(cell, est) == kind


def test_replicate_seeds_spawn_distinct_children() -> None:
    states = [
        tuple(child.generate_state(4))
        for cell in ("iid_floor9", "jk1_iid_lnorm1_J60")
        for rep in (0, 1)
        for child in cmc.replicate_seeds(cell, rep)
    ]
    assert len(set(states)) == len(states)


def test_seed_streams_are_distinct_and_private() -> None:
    roots = [zlib.crc32((cmc.SEED_PREFIX + cell.name).encode()) for cell in cmc.CELLS]
    assert len(set(roots)) == len(roots)
    boots = [cmc.boot_seed(c.name, e) for c in cmc.CELLS for e in c.estimands]
    assert len(set(boots)) == len(boots)
    assert not set(roots) & set(boots)
    pattern = re.compile(r"cmc[:-]")
    users = {
        p.relative_to(ROOT).as_posix()
        for top in ("src", "tests")
        for p in (ROOT / top).rglob("*.py")
        if p.name != Path(__file__).name and pattern.search(p.read_text(encoding="utf-8"))
    }
    assert users == {"tests/studies/cluster_mass_concentration.py"}


@pytest.mark.parametrize(
    ("intervals", "verdict"),
    [
        ((0.95, 1.05, 0.93, 0.96), "calibrated"),
        ((1.02, 1.12, 0.94, 0.97), "conservative"),
        ((0.98, 1.10, 0.94, 0.955), "finite-sample red"),
        ((0.98, 1.10, 0.94, 0.945), "red"),
        ((0.92, 1.02, 0.94, 0.96), "red"),
        ((1.08, 1.15, 0.94, 0.96), "red"),
        ((0.95, 1.05, 0.915, 0.96), "red"),
    ],
)
def test_g1_classifier(intervals: tuple[float, float, float, float], verdict: str) -> None:
    assert cmc.g1_verdict(*intervals) == verdict


def test_mutation_controls_have_power() -> None:
    counted = [name for name, _f, _w, c in rule.MUTATIONS if c]
    assert len(counted) == 7
    for name in counted:
        assert cmc.mutation_power(name) >= cmc.MIN_POWER, name
    krho = cmc.power("Krho_ik - 1 for Krho_ik - 2")
    assert set(krho) == {("ltmle_re+_ltmle5", cmc.CONTRAST)}


# The floor cell's labels are the cluster floors' (F1); the sparse-arm label (X151-F5) is off.
@pytest.mark.usefixtures("without_sparse_arm_label")
def test_smoke_cells_run_and_checkpoints_load(tmp_path: Path) -> None:
    cells = "iid_floor9,ltmle_re+_ltmle5,jk1_iid_lnorm1_J60"
    cmc.main(["run", "--smoke", "--cells", cells, "--reps", "1", "--output", str(tmp_path)])
    head, data = cmc.load(tmp_path, None, allow_partial=True, smoke=True)
    assert set(data) == set(cells.split(","))
    for name, raw in data.items():
        assert list(raw["errors"]) == [""], name
        assert np.isfinite(raw["psi"]).all(), name
    floor = data["iid_floor9"]["lib_label"][0]
    assert floor.tolist() == [cmc.SUPPORTED, cmc.PLUGIN, cmc.PLUGIN]

    with pytest.raises(DataError, match="no checkpoints"):
        cmc.load(tmp_path, None, allow_partial=False, smoke=True)

    unit = next((tmp_path / cmc.key_of(head, True) / "iid_floor9").glob("*.npz"))
    z = dict(np.load(unit, allow_pickle=False))
    meta = json.loads(str(z["meta"]))
    z["reps"] = np.array([1])
    z["meta"] = np.array(json.dumps(meta | {"head": "0" * 40}))
    np.savez_compressed(unit.parent / "00001-00002.npz", **z)
    with pytest.raises(DataError, match="more than one HEAD"):
        cmc.load(tmp_path, None, allow_partial=True, smoke=True)
    z["meta"] = np.array(json.dumps(meta | {"seed_prefix": "other:"}))
    np.savez_compressed(unit.parent / "00001-00002.npz", **z)
    with pytest.raises(DataError, match="seed prefix"):
        cmc.load(tmp_path, None, allow_partial=True, smoke=True)


def test_run_guard_refuses_partial_runs_outside_smoke(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="smoke"):
        cmc.main(["run", "--cells", "iid_floor9", "--output", str(tmp_path)])
