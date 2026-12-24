"""Synthetic ladders for the X315 point probe. No fitting or study draws."""

import pytest

from tests.diagnostics.x315_impact import nested
from tests.diagnostics.x315_impact import nested_point as point
from tests.diagnostics.x315_impact.interface import Pair


def test_keys_and_seeds():
    probe = nested.build("learner_assessment_point")
    keys = [k for (k,) in probe.rounds()]
    assert [k.replicate for k in keys] == list(range(200))
    for k in keys:
        p = k.payload
        assert p["payload"] == ["learner_ladder", "P-ins", k.replicate, 200, "declared"]
        assert p["fractions"] == [0.7, 0.2] and p["refits"] == 120
        assert (
            p["sample_seed"]
            == p["fit_seed"]
            == point.study.sample_seed("learner_ladder", "P-ins", k.replicate)
        )


def test_full_uses_successful_count_and_checks_se():
    sample = {"std_error": 0.5, "rungs": {}}
    result = {"outer": {"std_error": 0.5}, "inner": []}
    for fraction in [0.7, 0.2]:
        values = list(range(119))
        reading = point.subset_reading(values, std_error=0.5, n=1000, m=int(1000 * fraction))
        result["inner"].extend([{"estimate": v} for v in values] + [None])
        sample["rungs"][str(fraction)] = {"rho": reading.rho, "pvalue": reading.pvalue}
    actual = point._full(sample, result)
    assert actual["top"]["df"] == actual["small"]["df"] == 118
    assert not point._matches(actual, actual)
    with pytest.raises(ValueError, match="SE provenance"):
        point._full(dict(sample, std_error=0.3), result)


def _pair(key, mode="full"):
    def side(se):
        fit = {"estimate": 1.0, "std_error": se, "shown": True, "support": "supported"}
        record = {
            "outer": fit,
            "inner": [],
            "sample": "a",
            "mode": mode,
            "seed": key.payload["fit_seed"],
        }
        if mode == "full":
            record["inner"] = [fit] * 240
            record["readings"] = point._rescaled({"top": 1.5, "small": 1.8}, 1, se)
        return record

    return Pair(key, side(1.0), side(1.5))


@pytest.mark.parametrize("mismatch", [None, 0, 1])
def test_resume_requires_two_validated_ladders(mismatch):
    probe = point.Point()
    probe.compatible = True
    probe.history = [{"top": 1.5, "small": 1.8}] * 200
    probe.ok = 60
    probe.registered = {"top": 199, "small": 200}
    keys = [k for (k,) in probe.rounds()]
    pairs = [_pair(k) for k in keys[:2]]
    if mismatch is not None:
        pairs[mismatch].head["readings"]["small"]["rho"] += 0.01
    probe.check(pairs[0])
    assert not probe._shortcut()
    probe.check(pairs[1])
    if mismatch is not None:
        assert not probe._shortcut()
        with pytest.raises(ValueError, match="replay"):
            probe.check(_pair(keys[2], "rescale"))
        probe.check(_pair(keys[2]))
    else:
        pairs.append(_pair(keys[2], "rescale"))
        probe.check(pairs[-1])
        summary = probe.summarize(pairs)
        assert summary["complete_ladders"] == 2
        assert summary["top"]["losses"] == 3
        assert summary["top"]["projected_fail"]
        assert "projected_fail" not in summary["small"]


def test_gate_uses_upward_tail_floor_and_strict_separation():
    assert not point._reading(0.2, 120)["upward"]
    assert point._reading(1.5, 120)["upward"]
    reading = point._interval(160, 200)
    assert point._endpoints(reading, 0.5)["passed"]
    assert not point._endpoints(reading, reading["lower"])["passed"]
    assert not point._endpoints(point._interval(159, 200), 0.5)["passed"]
    translated = point._project([True] * 3, [False, True, True], 199, 65)
    assert translated["adjacent"] == [132, 133]
    assert all(not x["passed"] for x in translated["sensitivity"])
    assert translated["translated"]["lower"] == pytest.approx(
        point._interval(199, 200)["lower"]
        + point._interval(2, 3)["lower"]
        - point._interval(3, 3)["lower"]
    )


def test_withheld_third_key_cannot_use_plugin(monkeypatch):
    from cleverly.exceptions import refuse_inference

    class Withheld:
        @property
        def std_error(self):
            refuse_inference("working_mechanism_plugin", operation=".std_error")

    probe = point.Point()
    probe.compatible = True
    probe.history = [{"top": 1.5, "small": 1.8}] * 200
    probe.ok = 60
    probe.registered = {"top": 199, "small": 200}
    keys = [k for (k,) in probe.rounds()]
    pairs = [_pair(k) for k in keys[:2]]
    for pair in pairs:
        probe.check(pair)
    monkeypatch.setattr(point.study, "property_sample", lambda *a, **kw: None)
    monkeypatch.setattr(nested, "_fingerprint", lambda frame: "a")
    monkeypatch.setattr(point.study.laws, "fit", lambda *a: {"ate": Withheld()})
    before = _pair(keys[2], "rescale").before
    monkeypatch.setattr(nested, "_estimate", lambda e: dict(before["outer"], shown=False))
    head = probe.evaluate(keys[2])
    assert head["failure"]["registration_refused"]
    pairs.append(Pair(keys[2], before, head))
    probe.check(pairs[-1])
    report = probe.summarize(pairs)
    assert report["failed_sets"] == {"before": 0, "head": 1}
    assert report["projected_fail"] and not report["zero_loss_passed"]
    assert report["failure_projection"]["attempted"] == 3
    assert not probe._shortcut()


def test_recordable_ladder_loss_disables_rescaling(monkeypatch):
    probe = point.Point()
    probe.compatible = True
    probe.history = [{"top": 1.5, "small": 1.8}] * 200
    keys = [k for (k,) in probe.rounds()]

    def fail(*args):
        raise FloatingPointError("numerical failure")

    monkeypatch.setattr(point.study, "property_sample", lambda *a, **kw: None)
    monkeypatch.setattr(nested, "_fingerprint", lambda frame: "a")
    monkeypatch.setattr(point.study.laws, "fit", fail)
    failed = probe.evaluate(keys[0])
    assert failed["failure"]["class"] == "FloatingPointError"
    assert not failed["failure"]["registration_refused"]
    probe.check(Pair(keys[0], _pair(keys[0]).before, failed))
    probe.check(_pair(keys[1]))
    assert not probe._shortcut()
