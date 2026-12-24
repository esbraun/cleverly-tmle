"""X315 deterministic pilot witnesses. Never inspect the eventual study streams."""

from copy import deepcopy

import pytest
from scipy.stats import norm

from tests.diagnostics.x315_safety import controls, records, seeds
from tests.diagnostics.x315_safety.fits_laws import TARGETS, TRUTHS


def test_arithmetic():
    result = controls.arithmetic()
    assert result["cutoffs"]["3600"]["coverage_pass"] == pytest.approx(0.99999934)
    assert result["calibration_bound"] > 0.98
    assert result["joint_bound"] > 0.9535
    assert result["zero_loss"] == pytest.approx(0.786, abs=0.001)
    assert seeds.TARGETS == TARGETS
    assert seeds.PHASES == {"smoke": 1, "pilot": 3}
    with pytest.raises(ValueError, match="undeclared"):
        seeds.words(4, 11, 0, 1)
    controls.check_mutations()


def test_pair_direction_and_denominators():
    p = controls.paired([(True, False), (True, True), (True, False), (False, True), (False, False)])
    assert p["cells"] == [1, 2, 1, 1]
    assert p["loss"] == 0.2
    assert p["se"] == pytest.approx(0.14**0.5)
    assert p["ci"][0] < 0 < p["ci"][1]
    assert controls.paired([])["coverage"] is None
    assert controls.width_ratio([[1.0, 2.0], [3.0, 3.0]]) == 0.8
    with pytest.raises(ValueError):
        controls.width_ratio([[1.0, 0.0]])


def _fit():
    targets = {}
    for name, truth in TRUTHS[11].items():
        if name not in TARGETS[11]:
            continue
        targets[name] = {
            "center": truth + 0.05,
            "truth": truth,
            "status": "influence_curve",
            "supplies_inference": True,
            "sparse": False,
            "outranks": False,
            "refusal": None,
            "supported": True,
            "parity": 0.0,
            "membership_changed": False,
            "weight_changed": False,
            "raw_inference": True,
            "label_count": 20.0,
            "factor_count": 12.0,
            "safety_mask": True,
            "safety_mismatch": False,
            "concentrated": False,
            "lower": truth,
            "upper": truth + 0.1,
            "width": 0.1,
            "h": 0.05 / float(norm.ppf(0.975)),
            "critical": float(norm.ppf(0.975)),
            "df": "inf",
            "se": 0.03,
            "cover": True,
        }
    return {
        "branch": "20",
        "eligible": False,
        "targets": targets,
        "errors": [],
        "seconds": 0.1,
        "nuisance": {"converged": True},
    }


def test_paired_identity():
    draw = {name: _fit() for name in ("guarded", "20", "M1")}
    del draw["M1"]["targets"]["ey0"]
    records.validate(11, 0, draw)
    for field, value in (
        ("center", 0.5),
        ("parity", 1e-14),
        ("cover", False),
        ("supported", False),
        ("membership_changed", True),
        ("weight_changed", True),
        ("label_count", 19.99999999999),
        ("df", 0.0),
    ):
        bad = deepcopy(draw)
        bad["guarded"]["targets"]["ate"][field] = value
        with pytest.raises(ValueError):
            records.validate(11, 0, bad)
    del draw["20"]
    records.validate(11, 20, draw)
    with pytest.raises(ValueError):
        records.validate(11, 19, draw)


def test_actual_exposure_and_selection():
    from tests.diagnostics.x315_safety.aggregate import comparison

    base = [
        {**_fit()["targets"]["ate"], "label_count": k}
        for k in (160, 640 / 3, 320, 159, 175, 180, 190)
    ]
    other = [
        {**r, "cover": False, "membership_changed": True, "weight_changed": True} for r in base
    ]
    other[-2]["weight_changed"] = False
    other[-3]["membership_changed"] = False
    result = comparison(base, other, [True] * 6 + [False], 160)
    assert result["changed"]["cells"] == [0, 2, 0, 0]
    assert result["changed_near"]["n"] == 1
    assert result["changed_share"] == 2 / 7
    assert result["supported"]["n"] == 7


def test_control_denominators_and_stop():
    from tests.diagnostics.x315_safety.aggregate import blockers, control

    g = [{"supported": flag, "h": h, "width": h * 4} for flag, h in ((True, 1.0), (False, 2.0))]
    c = [{**g[0], "h": 0.5, "width": 2.0}, g[1]]
    for derived in (True, False):
        result = control(g, c, derived, None)
        assert result["width_ratio"] == pytest.approx(2.5 / 3)
        assert result["supported_ratio"] == result["joint_ratio"] == 0.5
        with pytest.raises(ValueError, match="no-op"):
            control(g, g, derived, None)
    assert blockers({"21": {"targets": {"eye": {"cells": [0, 0, 0, 1], "changed": [0] * 4}}}}) == [
        "21/eye/empty changed"
    ]
