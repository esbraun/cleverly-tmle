"""Deterministic checks on schedules and synthetic records, without study fits."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pandas as pd
import pytest

from cleverly.validation import ReplicationRecord
from tests.diagnostics.x315_impact import ordinary
from tests.diagnostics.x315_impact.checkpoint import encode
from tests.diagnostics.x315_impact.interface import Pair
from tests.studies.evidence.seeds import stream_seed


@pytest.mark.parametrize(
    ("registration", "primary", "properties"),
    [("tmle3", 2, 10), ("tmle_weighted", 1, 9), ("tmle_learned_weighted", 1, 7)],
)
def test_original_schedule(registration, primary, properties):
    adapter = ordinary.build(registration)
    rounds = list(adapter.rounds())
    assert len(rounds) == 240
    assert all(len(group) == primary + properties for group in rounds)
    for j in (0, 239):
        keys = rounds[j]
        assert all(k.replicate == j for k in keys)
        assert all(k.route.startswith("primary/") for k in keys[:primary])
        encode([asdict(key) for key in keys])
        payloads = {k.route: k.payload for k in keys[primary:]}
        if registration == "tmle3":
            assert [p["root"] for p in payloads.values()] == [
                17100,
                17101,
                17102,
                17103,
                8100,
                8200,
                8300,
                11100,
                9100,
                9200,
            ]
            assert [p["n"] for p in payloads.values()] == [
                700,
                700,
                2000,
                700,
                500,
                2000,
                8000,
                2000,
                1000,
                1000,
            ]
        elif registration == "tmle_weighted":
            fits = payloads["property/double_robustness/paired"]["fits"]
            seed = stream_seed(
                adapter.module.STUDY, "property_sample", "double_robustness", "paired", j
            )
            assert [p[6] for p in fits] == [
                "both_correct",
                "outcome_correct",
                "treatment_correct",
                "both_wrong",
            ]
            assert all(p[2:6] == [j, 2000, 1200, seed] for p in fits)
        else:
            (payload,) = payloads["property/interval_calibration/ate__treatment_correct"]["fits"]
            assert payload[2:5] == [j, 2000, 2400]
            assert payload[5] == stream_seed(
                adapter.module.STUDY,
                "property_sample",
                "interval_calibration",
                "correctly_specified",
                j,
            )
        with pytest.raises(ValueError, match="wrong property key"):
            adapter.evaluate(replace(keys[-1], payload={}))


def test_canonical_failure_and_support(monkeypatch):
    adapter = ordinary.build("tmle3")
    key = adapter.streams[0][2]
    record = ReplicationRecord(
        replicate=2,
        seed=key.payload["sample_seed"],
        estimand="ate",
        truth=1.75,
        estimate=1.5,
        std_error=0.2,
        lower=1.1,
        upper=1.9,
        covered=True,
        rejected=True,
        inference_estimate=1.5,
        alpha=0.05,
    )
    monkeypatch.setattr(
        ordinary.prop._CellDraw, "__call__", lambda *_: (pd.DataFrame({"A": [1]}), {})
    )
    study = ordinary.prop.CoverageStudy
    monkeypatch.setattr(study, "run_replication", lambda *_: (record,))
    good = adapter.evaluate(key)
    encode(good)
    assert good[0]["fits"][0]["lower"] == 1.1
    monkeypatch.setattr(
        study, "run_replication", lambda *_: (replace(record, support="supported"),)
    )
    with pytest.raises(ValueError, match="promotion"):
        adapter.check(Pair(key, good, adapter.evaluate(key)))
    failure = ordinary.prop.ReplicationFailure(2, record.seed, "ValueError", "synthetic")
    monkeypatch.setattr(study, "run_replication", lambda *_: failure)
    lost = adapter.evaluate(key)
    assert lost[0]["failure"]["seed"] == str(record.seed)
    assert lost[0]["rows"] == [
        {"property": "double_robustness", "cell": "both_correct", "replicate": 2, "failure": True}
    ]
    adapter.check(Pair(key, good, lost))


def _estimate(se=0.1):
    return SimpleNamespace(
        psi=0.4,
        plugin_std_error=se,
        plugin_interval=(0.2, 0.6),
        _plugin_pvalue=lambda: 0.02,
        alpha=0.05,
        std_error=se,
        inference="influence_curve",
        support=SimpleNamespace(label="supported", reason=""),
    )


def test_weighted_union_and_controls(monkeypatch):
    adapter = ordinary.build("tmle_weighted")
    module = adapter.module
    frames = []

    def sample(payload):
        frames.append(payload)
        return pd.DataFrame({"A": [0, 1]})

    monkeypatch.setattr(module, "_draw", sample)
    monkeypatch.setattr(module, "fit_cleverly", lambda *args, **kw: {"ate": _estimate()})
    key = adapter.streams[0][6]
    observations = adapter.evaluate(key)
    assert len(frames) == 1 and len(observations) == 4
    assert len({obs["sample"] for obs in observations}) == 1
    assert all(obs["fits"][0]["shown"] for obs in observations)
    encode(observations)
    key = next(s[6] for s in adapter.streams if "interval_calibration" in s[0].route)
    monkeypatch.setattr(module, "fit_cleverly", lambda *args, **kw: {"ate": _estimate(0)})
    (lost,) = adapter.evaluate(key)
    assert len(lost["rows"]) == 3
    assert all(r["failure"] and r["replicate"] == 6 for r in lost["rows"])
    assert lost["failure"]["class"] == ordinary.rep.INVALID_RESULT
    assert lost["failure"]["seed"] == "NA"
    assert "ate__noise_control" in lost["failure"]["scenarios"]


def test_learner_weight_point_checks(monkeypatch):
    adapter = ordinary.build("tmle_learned_weighted")
    module = adapter.module
    monkeypatch.setattr(module, "_draw", lambda _: pd.DataFrame({"A": [0, 1]}))
    monkeypatch.setattr(module, "fit_cleverly", lambda *args, **kw: {"ate": _estimate()})
    monkeypatch.setattr(module, "initial_estimates", lambda *_: {"ate": 0.35})
    key = adapter.streams[-1][1]
    before = adapter.evaluate(key)
    assert len(before[0]["fits"]) == 2 and len(before[0]["rows"]) == 4
    monkeypatch.setattr(module, "initial_estimates", lambda *_: {"ate": 0.36})
    with pytest.raises(ValueError, match="point"):
        adapter.check(Pair(key, before, adapter.evaluate(key)))
    monkeypatch.setattr(module, "fit_cleverly", lambda *args, **kw: {"ate": _estimate(0)})
    with pytest.raises(ValueError, match="success set"):
        adapter.check(Pair(key, before, adapter.evaluate(key)))
