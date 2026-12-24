"""Synthetic S6 whole-set accounting. No simulations or fitting."""

import pytest

from tests.diagnostics.x315_impact import nested_reassignment as s6
from tests.diagnostics.x315_impact.interface import Pair


def test_declared_s6_payloads():
    keys = [key for (key,) in s6.Reassignment().rounds()]
    assert [key.replicate for key in keys] == list(range(30))
    for key in keys:
        p = key.payload
        assert p["draws"] == 400 and p["stream"] == "declared"
        assert p["sample_seed"] == s6.study.sample_seed("L1-1000-P-ins", key.replicate)
        assert p["fit_seed"] == s6.study.fit_seed("L1-1000-P-ins", key.replicate)


def test_projection_and_bounds_are_distinct():
    hits = [True] * 30
    same = s6._project(hits, hits[:8], hits[:8])
    assert same["completion"] == [8, 30] and same["unresolved"]
    assert same["loss_cp95"][1] > 0 and same["replaced"] == same["projected"] == 30
    change = s6._project(hits, hits[:8], [False] * 3 + hits[:5])
    assert change["adjacent"] == [18, 19] and change["projected_fail"]
    assert change["completion"] == [5, 27] and change["replaced"] == 27
    full = s6._project(hits, hits, [False] * 9 + hits[:21])
    assert not full["unresolved"] and not full["projected_fail"]
    assert full["completion"] == [21, 21]


def test_failed_draw_is_a_miss_and_missing_draw_blocks():
    row = {
        "arm": s6.ARM.name,
        "index": 0,
        "draws": 399,
        "failed_refits": 1,
        "shipped": {"se_ratio": {"upper": 0.5, "band": [0.85, 1.15]}},
    }
    s6._whole(row, 0)
    assert not s6._hit(row)
    assert not s6._hit({"status": "error"})
    with pytest.raises(ValueError, match="incomplete"):
        s6._whole(dict(row, draws=398), 0)


def test_inner_support_promotion_blocks():
    probe = s6.Reassignment()
    (key,) = next(probe.rounds())
    fit = {"estimate": 1, "support": "supported", "shown": True}
    side = {"outer": fit, "sample": "a", "seed": key.payload["fit_seed"], "inner": [fit]}
    before = dict(side, inner=[dict(fit, shown=False)])
    with pytest.raises(ValueError, match="support promotion"):
        probe.check(Pair(key, before, side))
