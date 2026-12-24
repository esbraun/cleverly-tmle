"""Small deterministic archive controls. No pilot data or generated streams."""

import math

import pytest

from tests.diagnostics.x315_block_noise.run import digest, publish
from tests.diagnostics.x315_safety import audit
from tests.diagnostics.x315_safety import audit_archive as archive
from tests.diagnostics.x315_safety import audit_fits as fits
from tests.diagnostics.x315_safety import audit_tables as tables


def test_immutable_output(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    path = tmp_path / "result.json"
    record = {"qualification": {"status": "unresolved"}}
    monkeypatch.setattr(audit, "reconstruct", lambda _: record)
    with pytest.raises(ValueError, match="missing output"):
        audit.execute(source, path, True)
    with pytest.raises(ValueError, match="inside archive"):
        audit.execute(source, source / "bad.json", False)
    audit.execute(source, path, False)
    original = path.read_bytes()
    for verify in (True, False):
        assert audit.execute(source, path, verify) == record
    record["new"] = True
    with pytest.raises(ValueError, match="mismatch"):
        audit.execute(source, path, False)
    assert path.read_bytes() == original
    assert not list(source.iterdir())


def test_integrity(tmp_path):
    path = tmp_path / "manifest.json"
    publish(path, {"key": 2})
    archive.inventory(tmp_path, {path.name})
    with pytest.raises(ValueError, match="inventory"):
        archive.inventory(tmp_path, set())
    with pytest.raises(ValueError, match="unpinned"):
        archive.pinned(path, digest({"key": 1}))
    path.write_bytes(path.read_bytes().replace(b'"key":2', b'"key":1,"key":2'))
    with pytest.raises(ValueError, match="corrupt"):
        archive.pinned(path, digest({"key": 2}))


def test_repair_and_phase():
    repair = {"fit": 5, "fit_words": [1, 2, 3], "fit_attempt": 1}
    stream = {"data": [archive.ROOT, 3, 17, 165, 1], **repair}
    key = {
        "seeds": stream,
        "seeds_sha256": digest(stream),
        "law": 17,
        "index": 164,
        "phase": 3,
        "manifest_sha256": archive.MANIFEST,
    }
    assert archive.assignment(key, 17, 164, repair) == repair
    with pytest.raises(ValueError, match="assignment"):
        archive.assignment(key, 17, 164, {**repair, "fit": 6})
    with pytest.raises(ValueError, match="pilot key"):
        archive.assignment({**key, "phase": 1}, 17, 164, repair)


def test_level_threshold_and_margin():
    row = {
        "mass": [400.0, 400.0],
        "positive": 320,
        "carrier_mass": [20.0, 300.0],
        "positive_per_level": [20.0, 300.0],
        "threshold": 0.05,
        "reason": None,
    }
    out = {}
    assert fits.screen(row, out, "draw", 16) is None
    assert out["ranges"]["absolute_margin"]["min_key"] == "draw/level-1"
    assert out["ranges"]["absolute_margin"]["min"] == 0
    with pytest.raises(ValueError, match="threshold"):
        fits.screen({**row, "threshold": 0.04}, {}, "draw", 16)
    with pytest.raises(ValueError, match="screen reason"):
        fits.screen({**row, "reason": "rare_level"}, {}, "draw", 16)


def test_ordering_overlap_and_escape():
    screen = {
        "mass": [4000.0, 4000.0],
        "positive": 320,
        "carrier_mass": [10.0, 310.0],
        "positive_per_level": [10.0, 310.0],
        "threshold": 0.005,
        "reason": "rare_level",
    }
    cells = {"low:1": {"g_max": 0.6}, "high:1": {"g_min": 0.5}, "all:1": {"n": 320}}
    guard = {
        "screens": {"mean:1": screen},
        "reason": "rare_level:mean:1",
        "undefined_rank": False,
        "separated_low": True,
    }
    fit = {"guard": guard, "branch": "20", "nuisance": {"cells": cells}}
    report = {}
    fits.guard16(fit, report, "d")
    assert report["counts"]["reversal"] == 1 and report["review"]["overlap"] == ["d"]
    with pytest.raises(ValueError, match="veto"):
        fits.guard16({**fit, "branch": "160"}, {}, "d")


def test_recorded_sparsity():
    cell = {"n": 0, "groups": 0, "events": 0}
    report = {}
    fits.size(cell, report, "fold", 10, False)
    assert report["counts"]["empty"] == 1 and "review" not in report
    fits.size(cell, report, "fold", 10, True)
    assert report["review"]["empty_training_category"] == ["fold"]
    with pytest.raises(ValueError, match="cell size"):
        fits.size({**cell, "events": 1}, report, "fold", 10, True)


def interval(mid, width):
    return {
        "lower": mid - width,
        "upper": mid + width,
        "df": "inf",
        "h": width / tables._critical("inf"),
        "shift": 4.0,
        "uncalibrated_variance": 0.01,
        "se": width,
        "center": 0.5,
        "correction": 1.0,
        "supported": True,
        "status": "influence_curve",
        "sparse": False,
    }


def test_control_endpoint_reconstruction():
    g = interval(0.4, 0.2)
    c = interval(0.4, 0.1)
    a, b = tables.control_pair(g, c, True)
    assert math.isclose(a / b, 0.5)
    with pytest.raises(ValueError, match="derived endpoint"):
        tables.control_pair(g, interval(0.5, 0.1), True)
    with pytest.raises(ValueError, match="no-op"):
        tables.control_pair({**g, "shift": 1.0}, c, True)
    with pytest.raises(ValueError, match="bypass"):
        tables.control_pair(g, c, False)
    assert tables.control_pair(
        g, {**c, "shift": None, "uncalibrated_variance": None}, False
    ) == pytest.approx([a, b])


def test_stored_calibration_and_control():
    values = [0.8, 1.2] * 1000
    rows = [{**interval(0.5, 0.2), "center": x, "cover": True} for x in (0.2, 0.3, 0.4)]
    saved = {"ratio": rows[0]["h"] / 0.1, "bootstrap": values, "invalid": 0, "ratio_ci": [0.8, 1.2]}
    report = tables.calibration(rows, saved, None, None)
    assert report["c"] == pytest.approx(0.2 * math.sqrt(3 * 2000 / 1999))
    with pytest.raises(ValueError, match="calibration bootstrap"):
        tables.calibration(rows, {**saved, "bootstrap": values[:-1]}, None, None)
    summary = {
        "bootstrap": {
            "n": 2000,
            "mean": 0.84,
            "min_p05_median_p95_max": [0.82, 0.83, 0.84, 0.85, 0.86],
        },
        "bootstrap_sd": 0.003,
    }
    assert tables.bootstrap_control(summary) == summary
    with pytest.raises(ValueError, match="summary"):
        tables.bootstrap_control({**summary, "bootstrap_sd": 0.1})


def test_single_fold_convergence_and_count_inventory():
    diagnostics = {
        "g_min": 0.0,
        "g_max": 0.8,
        "q_min": 0.2,
        "q_max": 0.9,
        "g_rmse": 0.1,
        "q_rmse": 0.09,
        "conditional_rmse": 0.1,
        "bounded_rmse": 0.1,
        "truncated_rows": 3,
        "conditional_truncated_rows": 1,
    }

    def sample(n):
        return {
            **diagnostics,
            "weight_min": 1.0,
            "weight_max": 1.0,
            "weight_ess": float(n),
            "groups": n,
            "n": n,
            "events": n // 2,
        }

    record = {
        **sample(1120),
        "empty_cells": 0,
        "cells": {
            arm: {**sample(560), "carrier_errors": diagnostics} for arm in ("all:0", "all:1")
        },
    }
    fold = {
        "training": record,
        "validation": record,
        "g": {"features": 2, "iterations": [2000], "errors": []},
        "q": {"features": 3, "iterations": [2], "errors": []},
    }
    fit = {
        "calibrated_groups": ["atc", "att"],
        "nuisance": {
            **record,
            "folds": [fold],
            "arm_design_columns": 1,
            "targeting": {"att": True, "atc": True},
        },
    }
    report = {}
    fits.nuisance(22, "guarded", fit, report, "key")
    assert report["review"]["g_limit"] == ["key/fold-1"]
    assert report["training"]["all:1"]["review"]["g_boundary"] == ["key/fold-1"]
    fold["q"]["errors"] = ["warning"]
    with pytest.raises(ValueError, match="learner diagnostics"):
        fits.nuisance(22, "guarded", fit, {}, "key")
    fold["q"]["errors"] = []
    fold["training"] = {**record, "n": 1119}
    with pytest.raises(ValueError, match="fold size"):
        fits.nuisance(22, "guarded", fit, {}, "key")


def test_source_drift(monkeypatch):
    source = {
        "versions": {},
        "versions_sha256": digest({}),
        "source_sha256": digest("tree"),
        "commit": archive.PILOT,
    }
    monkeypatch.setattr(archive, "provenance", lambda: {**source, "commit": "reviewed"})

    def changes(*args):
        return "tree" if args[0] == "ls-tree" else "M\ttests/diagnostics/x315_safety/run.py"

    monkeypatch.setattr(archive, "git", changes)
    with pytest.raises(ValueError, match="measured path changed"):
        archive.source_check(source)
    with pytest.raises(ValueError, match="environment drift"):
        archive.source_check({**source, "versions": {"new": "version"}})


@pytest.mark.parametrize(
    ("cell", "groups", "reason"),
    [
        (None, 401, "sample group capacity"),
        ("low:1", 1, "cell group capacity"),
        ("high:1", 121, "region group capacity"),
        (None, 300, "sample region groups"),
    ],
)
def test_row_fold_group_bounds(cell, groups, reason):
    # 240 distinct low and 110 high groups, with some shared across arms.
    row = {
        "n": 800,
        "groups": 350,
        "cells": {
            "low:0": {"n": 500, "groups": 230},
            "low:1": {"n": 60, "groups": 55},
            "high:0": {"n": 60, "groups": 40},
            "high:1": {"n": 180, "groups": 110},
            "all:0": {"n": 560, "groups": 270},
            "all:1": {"n": 240, "groups": 165},
        },
    }
    fits.group_bounds(11, row, "validation", range(2))
    target = row if cell is None else row["cells"][cell]
    target["groups"] = groups
    with pytest.raises(ValueError, match=reason):
        fits.group_bounds(11, row, "validation", range(2))


def test_independent_group_identity():
    row = {
        "n": 1120,
        "groups": 1120,
        "cells": {"all:0": {"n": 560, "groups": 559}, "all:1": {"n": 560, "groups": 560}},
    }
    with pytest.raises(ValueError, match="one group per row"):
        fits.group_bounds(22, row, "full", range(2))
