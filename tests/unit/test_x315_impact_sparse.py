"""Static registration and deterministic sparse projection fixtures. No samples or fits."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from tests.diagnostics.x315_impact import sparse, sparse_fit, sparse_reader
from tests.diagnostics.x315_impact.checkpoint import encode
from tests.diagnostics.x315_impact.interface import Pair
from tests.studies import sparse_arm_support as s


def _result(key):
    row = dict.fromkeys(s.FIELDS, 0.0)
    row.update(
        psi=0.0,
        truth=0.0,
        lo=-1.0,
        hi=1.0,
        df=100.0,
        raw_ic=1.0,
        sup=1.0,
        c_lab=180.0,
        c_fac=180.0,
        r_fac=180.0,
        shift=1.0,
        status="influence_curve",
        raw_status="influence_curve",
    )
    for v in s.VARIANTS:
        row[v + "_sup"] = 1.0
    return {
        "error": "",
        "rows": {est: dict(row) for est in s.BY_NAME[key.route].estimands},
        "references": [{"0": {"counts": {"pair:1:0": {"sparse": False, "concentrated": False}}}}],
    }


def test_sparse_registration_and_fixed_round():
    probe = sparse.build("sparse_arm_support")
    anchors = probe.anchors()
    encode(anchors)
    assert "X313" in anchors["registered_verdict"]
    assert anchors["implementation"][-1]["mismatches"] == 488
    assert not any(r["filed"] for r in anchors["rule4_reported"] if r["cell"] in sparse.NAMES)
    assert anchors["streams"]["A3"]["R"] == 8800
    assert len(anchors["coverage"]) == 14
    closest = min(anchors["coverage"].values(), key=lambda x: x["slack"])
    assert closest["cell"] == "A3_0.12" and closest["est"] == "ey[0.0]"
    assert closest["slack"] == pytest.approx(0.0189323, abs=1e-7)
    rounds = list(probe.rounds())
    assert len(rounds) == 240 and sum(map(len, rounds)) == 966
    assert tuple(k.route for k in rounds[0]) == sparse.NAMES
    assert tuple(k.route for k in rounds[-1]) == sparse.STREAMS
    assert all(k.replicate == 239 for k in rounds[-1])
    pairs = tuple(Pair(k, _result(k), _result(k)) for k in rounds[0])
    for pair in pairs:
        probe.check(pair)
    summary = probe.summarize(pairs)
    encode(summary)
    assert not summary["projected_fail"] and not summary["review_count_conflict"]
    for k, v in summary["rows"].items():
        if k in anchors["coverage"]:
            assert v["projected"]["passed"]
            assert not v["before"]["pass"]
            assert not v["projected"]["ratio_gated"]
            assert v["projected"]["ratio"] is None
        else:
            assert "projected" not in v


def test_sparse_transitions_and_losses():
    key = sparse._key("A3", 0)
    before = _result(key)
    after = copy.deepcopy(before)
    est = "ey[0.0]"
    after["rows"][est].update(lo=0.1, c_lab=400.0)
    error = {"error": "statistical failure"}
    pairs = [Pair(key, before, after), Pair(sparse._key("A3", 1), error, error)]
    for p in pairs:
        sparse_fit.check(p)
    anchor = {
        "n": 100,
        "R": 100,
        "hits": 95,
        "errors": 0,
        "cov_ci": [0.94, 0.97],
        "coverage": 0.95,
        "ratio": 1.0,
        "ratio_ci": [0.98, 1.02],
    }
    result = sparse_reader._reading(s.BY_NAME["A3"], est, pairs, anchor)
    assert result["before"]["flagged"] and result["before"]["n"] == 1
    assert result["switches"]["lost"]["overlap"] == 1
    assert result["switches"]["boundary"]["down"]["count"] == 1
    assert result["switches"]["hits"]["down"]["count"] == 1
    assert result["switches"]["hits"]["up"]["exact"][1] > 0
    assert result["adjacent"][0]["counts"]["hits"] == 45
    assert result["adjacent"][0]["n"] == 100
    empty = sparse_reader._reading(s.BY_NAME["A3"], est, pairs[1:], anchor)
    assert empty["inconclusive"] and empty["projected"]["passed"] is None


def test_sparse_stops_before_precedence_and_on_defects():
    key = sparse._key("W", 0)
    old = _result(key)
    new = copy.deepcopy(old)
    new["references"][0]["0"]["counts"]["pair:1:0"]["sparse"] = True
    with pytest.raises(ValueError, match="support change"):
        sparse_fit.check(Pair(key, old, new))
    for field in ("parity", "lab", "outranked"):
        new = copy.deepcopy(old)
        new["rows"]["ey0"][field] = 1
        with pytest.raises(ValueError):
            sparse_fit.check(Pair(key, old, new))
    with pytest.raises(ValueError, match="witness"):
        sparse_fit.check(Pair(key, {"error": "failure"}, {"error": "failure"}))


def test_sparse_all_orientations():
    value = SimpleNamespace(mean=np.full((9, 3), 1 / 3), conditional=np.full((9, 3), 1 / 3))
    for ref in range(3):
        metrics = sparse_fit._metrics(value, np.arange(9) % 3, np.ones(9), ref)
        assert len(metrics) == 10
        for j in range(3):
            assert metrics[f"mean:{j}"]["count"] == pytest.approx(3)
            if j != ref:
                for x, y in ((ref, j), (j, ref)):
                    pair = metrics[f"pair:{x}:{y}"]
                    assert pair["label_count"] == pytest.approx(6)
                    assert pair["sparse"] and not pair["concentrated"]


def test_sparse_registered_bootstrap_alignment_without_draws(monkeypatch):
    key = sparse._key("A3", 0)
    est = "ey[0.0]"
    anchor = {
        "n": 1000,
        "R": 1000,
        "hits": 950,
        "errors": 0,
        "cov_ci": [0.94, 0.97],
        "coverage": 0.95,
        "ratio": 1.0,
        "ratio_ci": [0.98, 1.02],
    }
    calls = []

    def fixed(n, seed):
        calls.append((n, seed))
        return np.ones((2, n))

    monkeypatch.setattr(s, "boot_counts", fixed)
    pairs = []
    for i in range(4):
        before = _result(key)
        before["rows"][est]["psi"] = i
        after = copy.deepcopy(before)
        after["rows"][est].update(lo=-0.1, hi=0.1)
        pairs.append(Pair(sparse._key("A3", i), before, after))
    result = sparse_reader._reading(s.BY_NAME["A3"], est, pairs, anchor)
    assert calls == [(4, s.boot_seed("A3", est))] * 2
    change = result["head"]["ratio"] - result["before"]["ratio"]
    assert result["ratio_shift_ci"] == pytest.approx([change, change])
    assert result["projected"]["ratio_ci"][0] < s.RATIO_BAR
    assert result["projected"]["passed"]
    for pair in pairs:
        pair.head["rows"][est]["lo"] = 0.01
    assert not sparse_reader._reading(s.BY_NAME["A3"], est, pairs, anchor)["projected"]["passed"]


def test_sparse_stamps_only_exception_from_estimator(monkeypatch):
    key = sparse._key("A3", 0)

    def fail():
        raise RuntimeError("x" * 350)

    def replay(*args):
        try:
            s.laws.fit()
        except RuntimeError as error:
            raise RuntimeError("audit failure") from error

    monkeypatch.setattr(s.laws, "fit", fail)
    monkeypatch.setattr(s, "one_rep", lambda *args: s.laws.fit())
    assert sparse_fit.evaluate(key) == {"error": "RuntimeError: " + "x" * 300}
    monkeypatch.setattr(s, "one_rep", replay)
    with pytest.raises(RuntimeError, match="audit failure"):
        sparse_fit.evaluate(key)


def test_sparse_trace_failure_is_not_a_fit_loss(monkeypatch):
    from tests.diagnostics.x315_impact import runtime

    key = sparse._key("A3", 0)
    tmle, _ = s._modules()
    monkeypatch.setattr(s, "one_rep", lambda *args: s.laws.fit())
    monkeypatch.setattr(s.laws, "fit", lambda: tmle.variance_mechanism(guard=True))
    monkeypatch.setattr(tmle, "variance_mechanism", lambda **kw: object())
    with pytest.raises(RuntimeError, match="unknown calibration return path"):
        runtime.evaluate(sparse.Sparse(), key, force=False, trace=False, native=True)
