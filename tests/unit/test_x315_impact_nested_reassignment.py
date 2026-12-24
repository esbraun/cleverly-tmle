"""Synthetic S6 whole-set accounting. No simulations or fitting."""

from types import SimpleNamespace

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
    assert [r["slack"] for r in change["sensitivity"]] == [-3, -2]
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


def test_capture_failure_cannot_be_counted_as_a_statistical_miss(monkeypatch):
    nested = s6.nested
    module = SimpleNamespace(fit=None)
    monkeypatch.setattr(nested.TMLE, "refit", lambda *_: {"ate": object()})

    def broken(estimate):
        raise ArithmeticError("diagnostic")

    monkeypatch.setattr(nested, "_estimate", broken)
    # Emulate the test retaining a failed draw and returning normally.
    with (
        pytest.raises(ValueError, match="failed nested fit capture"),
        nested.capture(module),
        pytest.raises(ArithmeticError, match="diagnostic"),
    ):
        nested.TMLE.refit(None, None)


def test_set_summary_keeps_withheld_and_missing_counts():
    probe = s6.nested.build("learner_assessment_reassignment")
    probe.history = [True] * 30
    (key,) = next(probe.rounds())
    fit = {"estimate": 1, "support": "supported", "shown": True}
    row = {
        "arm": s6.ARM.name,
        "index": 0,
        "truth": 1.1,
        "draws": 400,
        "failed_refits": 0,
        "shipped": {"se_ratio": {"upper": 0.8, "band": [0.85, 1.15]}},
    }
    a = {
        "sample": "a",
        "seed": key.payload["fit_seed"],
        "outer": fit,
        "inner": [fit] * 400,
        "row": row,
    }
    b = dict(a, inner=[fit] * 399 + [None], row=dict(row, draws=399, failed_refits=1))
    pair = Pair(key, a, b)
    probe.check(pair)
    summary = probe.summarize((pair,))
    assert summary["losses"] == 1 and summary["replaced"] == 29
    assert summary["head_losses"] == {"withheld": 1, "errors": 0, "failed_refits": 1}
    assert summary["support"]["inner/supported/shown -> lost"] == 1


def test_guarded_outer_error_is_a_miss_and_refuses_registration(monkeypatch):
    probe = s6.Reassignment()
    probe.history = [True] * 30
    (key,) = next(probe.rounds())

    def fail(arm, index):
        raise FloatingPointError("outer failure")

    monkeypatch.setattr(s6.study, "run_sample", fail)
    head = probe.evaluate(key)
    assert head["row"]["status"] == "error" and head["uncaptured"] == 400
    fit = {"estimate": 1, "support": "supported", "shown": True}
    row = {
        "arm": s6.ARM.name,
        "index": 0,
        "truth": 1.1,
        "draws": 400,
        "failed_refits": 0,
        "shipped": {"se_ratio": {"upper": 0.8, "band": [0.85, 1.15]}},
    }
    before = {
        "sample": "a",
        "seed": key.payload["fit_seed"],
        "outer": fit,
        "inner": [fit] * 400,
        "row": row,
    }
    pair = Pair(key, before, head)
    probe.check(pair)
    report = probe.summarize((pair,))
    assert report["registration_refused"] == {"before": False, "head": True}
    assert report["losses"] == 1 and report["head_losses"]["errors"] == 1
    assert report["uncaptured_refits"]["head"] == 400


def test_guard_cannot_swallow_diagnostic_failure(monkeypatch):
    def observe(arm, index):
        return s6.study.read_test(SimpleNamespace(failures=[object()]))

    monkeypatch.setattr(s6.study, "run_sample", observe)
    probe = s6.Reassignment()
    (key,) = next(probe.rounds())
    with pytest.raises(ValueError, match="capture"):
        probe.evaluate(key)
