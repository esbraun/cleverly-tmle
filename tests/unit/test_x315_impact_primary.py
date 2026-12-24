"""Fixed primary rows and the committed summary tables only. No study draws or fits."""

import math
from dataclasses import replace
from importlib import import_module

import numpy as np
import pandas as pd
import pytest

from tests.diagnostics.x315_impact import primary, primary_gates
from tests.diagnostics.x315_impact.checkpoint import encode
from tests.diagnostics.x315_impact.interface import Pair
from tests.studies import canonical_tmle
from tests.studies.evidence import failures, inference, schema


def _missing(*args):
    raise FileNotFoundError("missing reference")


@pytest.mark.parametrize(
    ("module", "count"),
    [
        ("canonical_tmle", 17),
        ("canonical_weighted_tmle", 5),
        ("canonical_learned_weighted_tmle", 3),
        ("canonical_option_outcome_by_arm", 3),
        ("canonical_option_treatment_adjustment", 3),
        ("canonical_option_stopping_point", 4),
        ("omitted_variable_bound", 6),
    ],
)
def test_registered_anchors_without_parquet(monkeypatch, module, count):
    monkeypatch.setattr(primary, "_reference", _missing)
    study = import_module("tests.studies." + module).STUDY
    reader = primary.Primary(study)
    anchors = reader.anchors()
    assert encode(anchors)
    assert len(anchors["cells"]) == count
    assert all(("paired" in cell) == bool(study.reference) for cell in reader.cells.values())
    if study.reference:
        assert anchors["reference"].startswith("pending")
    rounds = list(reader.rounds())
    assert len(rounds) == 240
    assert [k.route for k in rounds[0]] == ["primary/" + s for s in study.scenarios]
    assert {k.replicate for k in rounds[-1]} == {239}


def _fixed(arrays, statistics, **kwargs):
    block = {key: np.asarray(values)[None, :] for key, values in arrays.items()}
    return {key: stat(block) for key, stat in statistics.items()}


@pytest.fixture
def fixed(monkeypatch):
    monkeypatch.setattr(primary, "_reference", _missing)
    monkeypatch.setattr(inference, "bootstrap", _fixed)
    monkeypatch.setattr(failures, "bootstrap", _fixed)
    monkeypatch.setattr(
        failures,
        "bootstrap_each",
        lambda candidates, stat, **kw: [_fixed(c, {"x": stat})["x"] for c in candidates],
    )
    reader = primary.Primary(canonical_tmle.STUDY, ("binary",))
    reader.anchors()
    reader.study = replace(reader.study, scenarios={"binary": ("ate",)}, comparison_overrides={})
    points = (-1.1, -0.8, -0.2, 0.2, 0.8, 1.1)
    history = []
    pairs = []
    for i, point in enumerate(points):
        row = {
            "implementation": "cleverly",
            "scenario": "binary",
            "replicate": i,
            "n": 1000,
            "estimand": "ate",
            "truth": 0.0,
            "estimate": point,
            "inference_estimate": point,
            "std_error": 0.8,
            "ci_lower": point - 1.6,
            "ci_upper": point + 1.6,
            "inference_scale": "identity",
            "covered": 1,
            "initial_estimate": math.nan,
        }
        history.extend([row.copy(), row | {"implementation": "tmle3"}])
        side = {
            "rows": [row],
            "sample": str(i),
            "truth": {"ate": 0.0},
            "support": {"ate": {"point": point, "shown": True, "label": "supported"}},
        }
        pairs.append(Pair(reader.key("binary", i), side, side))
    reader.reference = (
        pd.DataFrame(history, columns=schema.REPLICATE_COLUMNS)
        .set_index(["implementation", "scenario", "replicate", "estimand"])
        .sort_index()
    )
    return reader, pairs


def test_translates_endpoints_and_reuses_both_original_readers(fixed):
    reader, pairs = fixed
    summary = reader.summarize(tuple(pairs))
    assert encode(summary)
    cell = summary["binary"]["cells"]["ate"]
    for reading in ("truth", "paired"):
        assert cell[reading]["status"] == "no projected failure"
        for k, v in cell[reading]["translated"].items():
            assert v == reader.cells["binary/ate"][reading]["row"][k]
    assert not cell["truth"]["before"]["passed"]
    assert cell["switches"]["lost"]["up"]["exact"]["high"] > 0
    assert cell["switches"]["shown"]["overlap"] == len(pairs)
    assert cell["paired"]["shift_intervals"]["calibration_excess"] == {"low": 0, "high": 0}
    p = pairs[0]
    pairs[0] = replace(p, head=p.head | {"rows": [p.head["rows"][0] | {"std_error": 3.0}]})
    changed = reader.summarize(tuple(pairs))["binary"]["cells"]["ate"]
    assert changed["truth"]["status"] == "projected failure"
    assert changed["paired"]["status"] == "projected failure"


def test_pending_and_failed_keys_retain_requested_denominators(fixed):
    reader, pairs = fixed
    reader.reference.loc[("cleverly", "binary", 0, "ate"), "estimate"] += 0.01
    summary = reader.summarize(tuple(pairs))["binary"]
    assert summary["reference"].startswith("pending")
    assert "paired" not in summary["cells"]["ate"]
    failure = {
        "implementation": "cleverly",
        "scenarios": "binary",
        "replicates": "0",
        "class": "fitting_failure",
        "group_id": "primary/binary/r000000000",
    }
    lost = {"support": {}, "truth": {"ate": 0.0}, "sample": "0", "failure": failure}
    pairs[0] = Pair(pairs[0].key, lost, lost)
    summary = reader.summarize(tuple(pairs))["binary"]
    cell = summary["cells"]["ate"]
    assert cell["switches"]["lost"]["overlap"] == 1
    assert cell["attempted"] == 6
    assert cell["truth"]["before"]["replicates"] == 5
    assert summary["accounting"]["before"][0]["requested"] == 6
    assert len(cell["truth"]["worst_case_slacks"]) == 3
    assert cell["truth"]["decision"]["passed"]


def test_support_and_pair_guards(fixed):
    reader, pairs = fixed
    with pytest.raises(ValueError, match="misordered"):
        reader.summarize(tuple(reversed(pairs)))
    p = pairs[0]
    with pytest.raises(ValueError, match="sample changed"):
        reader.check(replace(p, head=p.head | {"sample": "changed"}))
    status = p.before["support"]["ate"] | {"label": "experimental"}
    with pytest.raises(ValueError, match="support promotion"):
        reader.check(replace(p, before=p.before | {"support": {"ate": status}}))


def test_original_superiority_and_resolution(fixed):
    reader, _ = fixed
    row = reader.cells["binary/ate"]["paired"]["row"] | {
        "coverage_difference_lower": 0.01,
        "paired_ci_upper": 1.0,
        "calibration_excess_resolution": 0.06,
    }
    assert primary_gates.paired(row, True)["comparison_conclusion"] == "superior"
    assert primary_gates.paired(row, False)["comparison_conclusion"] == "underpowered"
    row["coverage_difference_lower"] = 0.0
    assert not primary_gates.paired(row, True)["passed"]
    paf = reader.cells["binary/paf"]["paired"]["row"]
    assert not paf["se_comparable"]
    assert "calibration_excess_upper" not in primary_gates.paired(paf, True)["legs"]


def test_systematic_prefix_is_not_a_statistical_shortfall(fixed):
    reader, _ = fixed
    lost = {
        "support": {},
        "truth": {"ate": 0.0},
        "sample": "0",
        "failure": {"class": "invalid_result"},
    }
    pairs = tuple(
        Pair(reader.key("binary", i), lost, lost)
        for i in range(primary.replication.SYSTEMATIC_PREFIX)
    )
    with pytest.raises(primary.replication.SystematicFailure):
        reader.summarize(pairs)


def test_coverage_projection_keeps_both_adjacent_counts(fixed):
    reader, pairs = fixed
    p = pairs[0]
    pairs[0] = replace(
        p, head=p.head | {"rows": [p.head["rows"][0] | {"covered": 0, "ci_upper": -0.1}]}
    )
    cell = reader.summarize(tuple(pairs))["binary"]["cells"]["ate"]
    assert cell["switches"]["hit"]["down"]["count"] == 1
    assert len(cell["adjacent"]) == 2
    assert all(r["hit"] + r["miss"] + r["lost"] == 1600 for r in cell["adjacent"])
    assert cell["truth"]["shift_intervals"]["bias"] == {"low": 0, "high": 0}
    error = cell["paired"]["absolute_calibration_error"]
    assert error["before"] == error["head"] == error["reference"]


def test_common_loss_retains_reference_and_projects_paired_fills(fixed, monkeypatch):
    reader, pairs = fixed
    frame = pd.DataFrame({"W": [0.1, 0.3]})
    truth = {"ate": 0.0}
    monkeypatch.setattr(canonical_tmle, "_draw", lambda key: (frame.copy(), truth))
    monkeypatch.setattr(canonical_tmle, "draw_from_seed", lambda *args: (frame.copy(), truth))
    monkeypatch.setattr(
        canonical_tmle, "_replicate", lambda *args: (None, None, [{"estimate": math.nan}])
    )
    key = pairs[0].key
    lost = reader.evaluate(key)
    assert lost["reference_input"] and lost["failure"]["seed"] == str(key.payload["sample_seed"])
    pairs[0] = Pair(key, lost, lost)
    summary = reader.summarize(tuple(pairs))["binary"]
    assert encode(summary)
    assert summary["reference"] == "matched"
    reading = summary["cells"]["ate"]["paired"]
    assert reading["before"]["paired_replicates"] == 5
    assert reading["reference_truth"]["replicates"] == 6
    assert reading["status"] == "no projected failure"
    assert len(reading["accounting"]["legs"]) == 5
    assert all(
        row["requested"] == 6 and row["subject_failed"] == 1 and row["reference_failed"] == 0
        for row in summary["paired_accounting"]["before"]
    )
    p = pairs[1]
    pairs[1] = replace(p, head=p.head | {"rows": [p.head["rows"][0] | {"std_error": 3.0}]})
    changed = reader.summarize(tuple(pairs))["binary"]["cells"]["ate"]["paired"]
    assert not changed["accounting"]["passed"]
    assert changed["status"] == "projected failure"
    monkeypatch.setattr(canonical_tmle, "draw_from_seed", lambda *args: (frame + 1, truth))
    incompatible = reader.evaluate(key)
    pairs[0] = Pair(key, incompatible, incompatible)
    pending = reader.summarize(tuple(pairs))["binary"]
    assert pending["reference"].startswith("pending")
    assert "truth" in pending["cells"]["ate"]


def test_partial_bootstrap_preserves_identified_decisions(fixed, monkeypatch):
    reader, pairs = fixed
    pairs = pairs[:2]

    def undefined_ratio(*args, **kwargs):
        samples = _fixed(*args, **kwargs)
        if "ratio" in samples:
            samples["ratio"][:] = math.nan
        return samples

    monkeypatch.setattr(inference, "bootstrap", undefined_ratio)
    cell = reader.summarize(tuple(pairs))["binary"]["cells"]["ate"]
    assert cell["truth"]["decision"]["passed"] is None
    assert cell["truth"]["decision"]["coverage_valid"]
    assert cell["truth"]["status"].startswith("inconclusive")
    assert cell["paired"]["decision"]["passed"]
    assert cell["paired"]["decision"]["subject_valid"] is None

    def undefined_calibration(*args, **kwargs):
        samples = undefined_ratio(*args, **kwargs)
        if "calibration_excess" in samples:
            samples["calibration_excess"][:] = math.nan
        return samples

    monkeypatch.setattr(inference, "bootstrap", undefined_calibration)
    p = pairs[0]
    pairs[0] = replace(
        p, head=p.head | {"rows": [p.head["rows"][0] | {"covered": 0, "ci_upper": -0.1}]}
    )
    cell = reader.summarize(tuple(pairs))["binary"]["cells"]["ate"]
    assert encode(cell)
    assert not cell["truth"]["decision"]["coverage_valid"]
    assert cell["truth"]["decision"]["se_calibrated"] is None
    assert cell["paired"]["decision"]["legs"]["coverage difference"]["held"] is False
    assert cell["paired"]["decision"]["calibration_resolved"] is None
    for kind in ("truth", "paired"):
        assert cell[kind]["status"] == "projected failure"


def test_missing_resolution_alone_cannot_erase_a_verdict(fixed):
    reader, _ = fixed
    anchor = reader.cells["binary/ate"]
    row = anchor["truth"]["row"] | {"se_ratio_resolution": math.nan}
    assert primary_gates.truth(row, 0.99)["passed"]
    row = anchor["paired"]["row"] | {"calibration_excess_resolution": math.nan}
    assert primary_gates.paired(row, True)["passed"]
    decision = primary_gates.paired(row | {"rmse_ratio_upper": 1.2}, True)
    assert decision["passed"] is False
    assert decision["comparison_conclusion"] is None
