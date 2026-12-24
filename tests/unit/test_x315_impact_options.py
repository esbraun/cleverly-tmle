"""Synthetic witnesses and design checks for the X315 option probes."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pandas as pd
import pytest

from tests.diagnostics.x315_impact import options as op
from tests.diagnostics.x315_impact.checkpoint import encode
from tests.diagnostics.x315_impact.interface import Pair
from tests.studies.evidence.seeds import stream_seed


@pytest.mark.parametrize(
    ("name", "primary", "streams", "cells"),
    [
        (op.WIDTH, (), op.DESIGNS, 19),
        (op.ARM, ("LB",), ("lb_calibration", "lbc_calibration", "lb_treatment_correct"), 9),
        (op.ADJUST, ("LDA",), ("lda_calibration", "lda_treatment_correct", "ldb_16000"), 5),
        (op.STOP, ("binary", "continuous"), ("binary", "continuous", "LN"), 48),
        (op.BOUND, ("linear",), ("linear",), 8),
    ],
)
def test_schedule_and_registered_anchors(name, primary, streams, cells):
    adapter = op.build(name)
    rounds = list(adapter.rounds())
    assert len(rounds) == 240
    routes = [f"primary/{s}" for s in primary] + [f"property/{s}" for s in streams]
    assert all([k.route for k in group] == routes for group in rounds)
    anchors = adapter.anchors()
    encode(anchors)
    ledger = anchors["properties"]["cells"]
    moving = {c for c, a in ledger.items() if a["moving"]}
    assert len(moving) == cells
    if name in (op.ARM, op.ADJUST):
        fixed = ledger["double_robustness/both_wrong"]
        assert not fixed["moving"] and fixed["decision"]["passed"]
    for i in (0, 239):
        scheduled = set()
        for key in rounds[i][len(primary) :]:
            assert key.replicate == i
            stream = key.route.split("/")[1]
            owner = (op.K, "linear") if name == op.BOUND else (stream,)
            seed = stream_seed(adapter.module.STUDY, "property_sample", *owner, i)
            assert key.payload["sample_seed"] == seed
            for item, _, names, _ in op._units(name, adapter.module, key):
                if name == op.WIDTH:
                    requested = item[2]
                elif name == op.BOUND:
                    requested = adapter.module.PROPERTY_REPLICATES
                else:
                    requested = item[0][3 if name == op.STOP else 4]
                for cell in names(item):
                    assert cell not in scheduled
                    scheduled.add(cell)
                    assert ledger[cell]["requested"] == requested
                    assert ledger[cell]["n"] == key.payload["n"]
        assert scheduled == moving
    with pytest.raises(ValueError, match="wrong option key"):
        adapter.evaluate(replace(rounds[0][-1], payload={}))


@dataclass(frozen=True)
class _Estimate:
    psi: float = 0.5
    std_error: float = 0.1
    score: float = 0.002
    rule_widened: bool = True
    alpha: float = 0.05
    inference: str = "influence_curve"

    @property
    def support(self):
        return SimpleNamespace(label="supported", reason="")

    @property
    def plugin_std_error(self):
        return self.std_error

    @property
    def plugin_interval(self):
        return (0.1, 0.9) if self.rule_widened else (0.3, 0.7)

    def _plugin_pvalue(self):
        return 0.01


class _Result(dict):
    @property
    def fluctuations(self):
        return {}

    @property
    def estimates(self):
        return self

    def single(self):
        return self


def _fixture(monkeypatch, adapter, truth=None):
    samples = []

    def sample(item):
        samples.append(item)
        frame = pd.DataFrame({"A": [0, 1], "Y": [0, 1]})
        return frame if truth is None else (frame, truth)

    monkeypatch.setattr(adapter.module, "_draw", sample)
    result = _Result.fromkeys(("ate", "ey1", "ey0", "att", "atc"), _Estimate())
    monkeypatch.setattr(op.TMLE, "fit", lambda *args, **kw: result)
    return samples, result


def test_width_labels_and_promotion(monkeypatch):
    adapter = op.build(op.WIDTH)
    _fixture(monkeypatch, adapter)
    key = adapter.streams[0][1]
    (unit,) = adapter.evaluate(key)
    assert [r["property"] for r in unit["rows"]] == [
        op.K,
        "label_supported",
        "inside_limit",
        "arm_means",
        "arm_means",
    ]
    old = dict(unit, fits=[dict(f, support="experimental") for f in unit["fits"]])
    with pytest.raises(ValueError, match="promotion"):
        adapter.check(Pair(key, [old], [unit]))


def test_shared_draw_separate_losses(monkeypatch):
    adapter = op.build(op.ARM)
    samples, result = _fixture(monkeypatch, adapter)
    key = adapter.streams[0][7]
    result["ate"] = _Estimate(std_error=0)
    observed = adapter.evaluate(key)
    assert len(samples) == 1 and len(observed) == 2
    assert [len(unit["rows"]) for unit in observed] == [3, 1]
    for unit in observed:
        assert unit["failure"]["class"] == op.rep.INVALID_RESULT
        assert all(r["failure"] and r["replicate"] == 7 for r in unit["rows"])
    assert observed[0]["sample"] == observed[1]["sample"]
    assert "noise_control" in observed[0]["failure"]["scenarios"]
    assert "pooled_outcome" in observed[1]["failure"]["scenarios"]


def test_stopping_rows_and_controls(monkeypatch):
    adapter = op.build(op.STOP)
    _fixture(monkeypatch, adapter, {"ate": 0.2, "ey1": 0.2})
    module = adapter.module

    def controls(rows, study, *, labels, **kwargs):
        assert len(labels) == 4
        assert rows.requested_replicates.eq(module.REPLICATES).all()
        assert rows.replicate.eq(13).all()
        return pd.DataFrame(
            [
                dict(row, cell=name.split("/")[1], role="control")
                for row in rows.to_dict("records")
                for name in module.DERIVED_CELLS.get(f"{row['property']}/{row['cell']}", ())
            ]
        )

    monkeypatch.setattr(module, "calibration_controls", controls)
    (unit,) = adapter.evaluate(adapter.streams[0][13])
    encode(unit)
    assert len(module.study.CALIBRATION_LABELS) == 8
    assert all(r["covered"] == 1 for r in unit["rows"] if r["property"] == "residual_witness")
    assert all(f["plain"]["lower"] == 0.3 for f in unit["fits"])
    (ln,) = adapter.evaluate(adapter.streams[-1][13])
    assert [r["covered"] for r in ln["rows"] if r["property"] == "residual_necessity"] == [1, 0]


def test_bound_limits_and_controls(monkeypatch):
    adapter = op.build(op.BOUND)
    module = adapter.module
    truth = {f"{e}_{end}": 0.5 for e in module.FITTED for end in module.ENDS}
    _fixture(monkeypatch, adapter, truth)

    def values(result, name):
        op.ov.omitted_variable_bounds(result, name)
        return {
            f"{kind}_{end}": (0.5, se)
            for end in module.ENDS
            for kind, se in (("reported", 0.1), ("without_share_term", 0.2))
        }

    monkeypatch.setattr(module, "bound_standard_errors", values)
    monkeypatch.setattr(
        op.ov, "omitted_variable_bounds", lambda *_: SimpleNamespace(ci_lower=0.12, ci_upper=0.88)
    )
    (unit,) = adapter.evaluate(adapter.streams[0][6])
    assert unit["one_sided_limits"] == {name: [0.12, 0.88] for name in module.FITTED}
    assert len(unit["rows"]) == 8
    assert [r["std_error"] for r in unit["rows"] if r["role"] == "control"] == [0.2, 0.2]
