"""Design checks only. No pilot data, learners, or study seeds."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.diagnostics.x315_safety import fits
from tests.diagnostics.x315_safety.fits_guard import intervention, tmle
from tests.diagnostics.x315_safety.fits_laws import Sample
from tests.diagnostics.x315_safety.fits_nuisance import describe
from tests.diagnostics.x315_safety.fits_readings import expected_label, interval, uncal


def test_pins_truths_and_guard_controls():
    design = fits.check_design(include_b1=False)
    json.dumps(design, allow_nan=False)
    for target in ("att", "atc"):
        assert design["truths"]["22"][target] == pytest.approx(0.145118983202474, abs=1e-12)
    for i, truth in enumerate((0.416637874489, 0.561251786276, 0.620898012867)):
        assert design["truths"]["21"][f"ey[{i}.0]"] == pytest.approx(truth, abs=1e-12)


@pytest.mark.parametrize(("smoke", "n", "count"), [(True, 2, 42), (False, 400, 6500)])
def test_inventory(smoke, n, count):
    assert (
        sum(
            v != "uncal"
            for law in fits.TARGETS
            for i in range(n)
            for v in fits.versions(law, i, smoke)
        )
        == count
    )
    assert fits.versions(11, 19, False) == ("guarded", "20", "M1")
    assert fits.versions(15, 20, False) == ("guarded", "uncal")
    assert fits.versions(22, 20, False) == ("guarded", "20", "160")


def test_fixed_interventions_on_veto_and_pool():
    original = tmle.variance_mechanism
    p = np.repeat([0.4, 0.6], 200)
    raw = np.column_stack([1 - p, p])
    for n, expected in ((20, "20"), (80, "160")):
        columns = np.repeat([1, 0, 1, 0], [n, 200 - n, 200 - n, n])
        values = {}
        for version in ("guarded", "20", "160"):
            with intervention(version) as calls:
                values[version] = tmle.variance_mechanism(
                    raw, raw, raw, columns, np.ones(400), 0, 20, guard=True, auto_bound=0.01
                )
            assert calls[0][-1] == (expected if version == "guarded" else version)
            assert tmle.variance_mechanism is original
        np.testing.assert_array_equal(values["guarded"].mean, values[expected].mean)
    with pytest.raises(RuntimeError), intervention("20"):
        raise RuntimeError
    assert tmle.variance_mechanism is original


def test_empty_cell_and_weighted_diagnostics():
    frame = pd.DataFrame({"A": [0, 1, 1], "Y": [1, 0, 1], "cl": [0, 0, 1], "v": [1, 1, 0]})
    p = np.array([[0.6, 0.4], [0.6, 0.4], [0.9, 0.1]])
    g = np.array([[0.5, 0.5], [0.6, 0.4], [0.99, 0.01]])
    x = Sample(11, frame, [], p, p)
    cfg = SimpleNamespace(g_bounds=(0.05, 0.95), g_bounds_conditional=(0.1, 0.9))
    r = describe(x, cfg, np.array([0.8, 1.2, 1.0]), np.arange(3), g, p)
    assert r["empty_cells"] == 1 and r["cells"]["low:0"]["n"] == 0
    assert r["cells"]["high:1"]["events"] == 0 and r["groups"] == 2
    assert r["truncated_rows"] == 1 and r["q_rmse"] == 0
    assert r["g_rmse"] == pytest.approx(np.sqrt((0.8 * 0.1**2 + 0.09**2) / 3))
    json.dumps(r, allow_nan=False)


def test_derived_control_keeps_midpoint_and_correction():
    row = {
        **interval(-1.0, 3.0, 2.0, "inf"),
        "truth": 2.0,
        "df": "inf",
        "raw_lower": -0.5,
        "raw_upper": 2.5,
        "sparse": False,
        "supplies_inference": True,
        "shift": 4.0,
        "se": 1.0,
        "correction": 1.3,
    }
    new = uncal(row)
    assert (new["lower"], new["upper"], new["cover"]) == (0.0, 2.0, True)
    assert new["h"] == row["h"] / 2 and new["correction"] == row["correction"]
    with pytest.raises(ValueError, match="no-op"):
        uncal({**row, "shift": 1.0})


def test_cluster_concentration_can_bind_above_row_floor():
    mechanism = tmle.VarianceMechanism(np.full((100, 2), 0.5), np.full((100, 2), 0.5), 1.0)
    draw = SimpleNamespace(fluctuations={"mean": SimpleNamespace(variance_mechanism=mechanism)})
    data = SimpleNamespace(
        cluster=np.r_[np.zeros(50), np.arange(1, 51)], treatment=np.repeat([1, 0], 50)
    )
    result = SimpleNamespace(data=data, repeats=[draw])
    assert expected_label(result, "ey1")
    assert expected_label(result, "ate")
    assert not expected_label(result, "ey0")


def test_curve_reads_weighted_odds_only_on_consumed_rows():
    from tests.diagnostics.x315_safety.fits_guard import check_curve

    v = SimpleNamespace(
        mean=np.full((3, 2), 0.5), conditional=np.array([[0.2, 0.8], [0.4, 0.6], [0.8, 0.2]])
    )
    a = np.array([0, 0, 1])
    w = np.array([0.8, 0.8, 1.2])
    att = np.array([[-4.0], [-1.5], [1.0]]) * (2.8 / 1.2)
    atc = np.array([[-1.0], [-1.0], [4.0]]) * (2.8 / 1.6)
    check_curve("att", att, v, a, w)
    check_curve("atc", atc, v, a, w)
    with pytest.raises(AssertionError):
        check_curve("att", atc, v, a, w)


def test_three_arms_check_all_flags_and_undefined_pair():
    from tests.diagnostics.x315_block_noise.mechanism import Inputs
    from tests.diagnostics.x315_safety.fits_guard import reconstruct

    cols = np.repeat(np.arange(3), 200)
    raw = np.full((600, 3), 1 / 3)
    bounded = raw.copy()
    raw[200] = [1.0, 0.0, 0.0]
    options = {"mean_bounds": None, "conditional_bounds": None, "auto_bound": 0.01}
    x = Inputs(raw, bounded, bounded, cols, np.ones(600), 0, options)
    v = tmle.variance_mechanism(
        raw, bounded, bounded, cols, x.weights, 0, 20, guard=True, **options
    )
    r, blocks, _ = reconstruct(x, SimpleNamespace(law=21), "20", v)
    assert r["undefined_rank"] and not r["eligible"]
    assert blocks["20"]["pair:1:2"][0].score[0] == 0.5
    assert len(r["counts"]["160"]) == 15
