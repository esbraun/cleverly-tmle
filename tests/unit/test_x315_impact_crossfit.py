"""No study draws or fits. Check the declared keys and committed decisions."""

import numpy as np
import pytest

from tests.diagnostics.x315_impact import crossfit as cv
from tests.diagnostics.x315_impact.checkpoint import decode, encode
from tests.diagnostics.x315_impact.interface import Pair


@pytest.mark.parametrize(
    ("registration", "folds", "evaluation", "scheme", "gain"),
    [
        ("tmle3_cvtmle", 10, False, "pooled", 0.35),
        ("cvtmle_fold", 10, True, "pooled", 0.3475),
        ("zepid_cvtmle", 2, True, "fold", 0.33),
    ],
)
def test_declared_pair(registration, folds, evaluation, scheme, gain):
    adapter = cv.build(registration)
    anchor = decode(encode(adapter.anchors()))
    keys = [key for (key,) in adapter.rounds()]
    assert [key.replicate for key in keys] == list(range(240))
    assert len({key.payload["sample_seed"] for key in keys}) == 240
    assert anchor["endpoints"]["gain_lower"] == gain
    assert anchor["allowed"] == 4
    assert all(row["property_passed"] for row in anchor["decisions"].values())
    control = anchor["protocol"][cv.CONTROL]
    assert not control["cross_fit"] and not control["cv_evaluation"]
    assert control["repeats"] == 1 and control["targeting_scheme"] == "pooled"
    pos = anchor["protocol"][adapter.positive]
    assert pos["cross_fit"] and pos["n_folds"] == folds
    assert pos["cv_evaluation"] == evaluation and pos["targeting_scheme"] == scheme
    assert pos["law"] == control["law"]
    assert pos["q_bounds"] == control["q_bounds"] == [0, 1]


def _pair(probe, i):
    key = probe.key(i)
    row = {
        "seed": key.payload["sample_seed"],
        "alpha": 0.05,
        "truth": 0.15,
        "estimate": 0.1 + i / 100,
        "witness": float(i),
        "std_error": 0.03,
        "replicate": i,
        "support": "experimental",
        "shown": True,
        "covered": True,
        "rejected": True,
    }
    source = {probe.positive: row, cv.CONTROL: {**row, "std_error": 0.01, "covered": False}}
    return Pair(key, source, {k: v.copy() for k, v in source.items()})


@pytest.fixture
def example(monkeypatch):
    def indices(rows, width, *, replicates, rng):
        assert replicates == 10000
        yield np.arange(rows)[None, :]

    monkeypatch.setattr(cv.prop, "bootstrap_index_blocks", indices)
    probe = cv.build("zepid_cvtmle")
    probe.configure({"registered_counts": {"10": 180, "11": 190, "00": 10, "01": 20}})
    return probe, tuple(_pair(probe, i) for i in range(12))


def test_gain_moves_joint_verdict(example):
    probe, pairs = example
    for pair in pairs[:4]:
        pair.head[cv.CONTROL]["covered"] = True
    out = decode(encode(probe.summarize(pairs)))
    assert out["complete"]["endpoints"]["gain_lower"] == pytest.approx(0.33 - 4 / 12)
    assert out["complete"]["endpoints"]["gain_upper"] == pytest.approx(0.465 - 4 / 12)
    assert out["status"] == "projected failure"
    assert out["switches"]["win/down"]["count"] == 4
    assert out["switches"]["win/up"]["interval"]["high"] > 0


def test_lost_control_keeps_denominator_and_fill(example):
    probe, pairs = example
    pairs[3].head[cv.CONTROL] = {
        "failure": {
            "group_id": "control/3",
            "replicates": "3",
            "scenarios": f"{cv.FAMILY}/{cv.CONTROL}",
        },
        "witness": 3.0,
    }
    out = decode(encode(probe.summarize(pairs)))
    assert out["head"]["complete"]["gain_lower"] == 1
    assert out["head"]["filled"]["gain_lower"] == pytest.approx(11 / 12)
    (witness,) = [r for r in out["head"]["accounting"] if r["leg"] == cv.pf.WITNESS_LEG]
    assert witness["complete_case"] == 3.0 and witness["worst_case"] == pytest.approx(3 / 11)
    assert out["head_counts"]["overlap"] == 11
    assert {x["overlap"] for x in out["joint_counts"]["adjacent"]} == {366, 367}
    assert all(sum(x["table"].values()) == 400 for x in out["joint_counts"]["adjacent"])
    assert [x["count"] for x in out["loss_cases"]] == [33, 34]
    assert out["status"] == "projected failure"


def test_no_promotions_or_changing_positive(example):
    probe, pairs = example
    pairs[0].head[cv.CONTROL]["support"] = "supported"
    with pytest.raises(ValueError, match="promotion"):
        probe.check(pairs[0])
    pairs[1].head[probe.positive]["estimate"] = 0
    with pytest.raises(ValueError, match="positive"):
        probe.check(pairs[1])
    pairs[2].before[cv.CONTROL]["shown"] = False
    with pytest.raises(ValueError, match="promotion"):
        probe.check(pairs[2])


def test_evaluation_preserves_original_sample_key_and_failure(monkeypatch, example):
    from cleverly.validation.simulation import ReplicationRecord

    probe, pairs = example
    key = pairs[3].key
    monkeypatch.setattr(cv.prop._CellDraw, "__call__", lambda *_: np.array([[0.0], [1.0], [2.0]]))
    calls = []

    def fake(study, i, seed):
        calls.append((study.n_replicates, i, seed))
        if len(calls) == 2:
            return cv.prop.ReplicationFailure(i, seed, "ValueError", "recorded")
        return (
            ReplicationRecord(
                i, seed, "ate", 0.15, 0.2, 0.05, 0.1, 0.3, True, True, np.float64(0.2), 0.05
            ),
        )

    monkeypatch.setattr(cv.prop.CoverageStudy, "run_replication", fake)
    result = decode(encode(probe.evaluate(key)))
    assert calls == [(400, 3, key.payload["sample_seed"])] * 2
    assert result[probe.positive]["shown"] and result[probe.positive]["lower"] == 0.1
    assert result[cv.CONTROL]["failure"]["replicates"] == "3"


def test_invalid_property_row_is_lost(monkeypatch, example):
    from cleverly.validation.simulation import ReplicationRecord

    probe, pairs = example

    def zero(study, i, seed):
        return (
            ReplicationRecord(i, seed, "ate", 0.15, 0.2, 0.0, 0.2, 0.2, False, True, 0.2, 0.05),
        )

    sample = np.array([[0.0], [1.0], [2.0]])
    monkeypatch.setattr(cv.prop._CellDraw, "__call__", lambda *_: sample)
    monkeypatch.setattr(cv.prop.CoverageStudy, "run_replication", zero)
    result = decode(encode(probe.evaluate(pairs[0].key)))
    for cell in probe.protocol:
        assert result[cell]["failure"]["class"] == cv.rep.INVALID_RESULT
        assert result[cell]["failure"]["stage"] == cv.rep.ROW_STAGE
        assert result[cell]["witness"] == pytest.approx(1.0)  # sample SD uses ddof=1
        assert not cv._state(result, probe.positive)[cell + "/shown"]


@pytest.mark.parametrize("arm", ["positive", "control"])
def test_initial_losses_stop_before_later_success(example, arm):
    probe, _ = example
    pairs = tuple(_pair(probe, i) for i in range(21))
    cell = probe.positive if arm == "positive" else cv.CONTROL
    for pair in pairs[:20]:
        pair.head[cell] = {"failure": {"message": "invalid"}}
        if arm == "positive":
            pair.before[cell] = pair.head[cell]
    for pair in pairs[:19]:
        probe.check(pair)
    with pytest.raises(cv.rep.SystematicFailure, match=cell):
        probe.check(pairs[19])
    with pytest.raises(cv.rep.SystematicFailure, match=cell):
        probe.summarize(pairs)
