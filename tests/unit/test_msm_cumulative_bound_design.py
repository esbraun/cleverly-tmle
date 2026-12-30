"""Finite-law checks, selection denominators and prospective gate risk."""

import numpy as np
import pytest
from scipy.stats import betabinom, binom

from tests.studies import _msm_cumulative_bound_law as law
from tests.studies import msm_cumulative_bound as study


def test_truth():
    for key in law.STREAMS:
        np.testing.assert_allclose(
            list(law.truth(key, 80).values()), list(law.truth(key).values()), atol=1e-8, rtol=0
        )
    assert law.truth("C1")["always:S1"] == pytest.approx(0.210736, abs=1e-6)
    assert law.truth("E1")["dose"] == pytest.approx(0.109130, abs=1e-6)
    assert law.truth("C7")["W"] == pytest.approx(0.10950, abs=1e-5)
    assert law.truth("C8")["W"] == pytest.approx(0.08953, abs=1e-5)
    assert law.truth("Mix")["always"] == 0.024


def test_shards_seeds():
    seen = set()
    for key in law.STREAMS:
        for phase in range(4):
            for seq in law.seeds(key, phase, 1):
                assert tuple(seq.entropy) not in seen
                seen.add(tuple(seq.entropy))
        for phase, n in enumerate(study.sizes(key), 1):
            if not n:
                continue
            pieces = [study.block(key, phase, i, 7) for i in range(7)]
            assert [i for part in pieces for i in part] == list(range(n))
            assert len(pieces[0]) - len(pieces[-1]) <= 1


def test_prospective():
    risks = [0.0, 0.0]
    for key in law.STREAMS:
        for g in study.gates(key):
            if g.null is not None:
                assert (
                    binom.sf(g.minimum - 1, g.n, g.null)
                    <= 0.005
                    < binom.sf(g.minimum - 2, g.n, g.null)
                )
            m = (
                study.sizes(key)[0]
                if g.group == "all"
                else {15000: 5700, 9000: 4800, 20000: 9000}[g.n]
            )
            h = round(g.design * m)
            risks[0] += binom.cdf(g.minimum - 1, g.n, g.design)
            risks[1] += betabinom.cdf(g.minimum - 1, g.n, h + 0.5, m - h + 0.5)
            if g.name == "miss":
                assert binom.sf(g.minimum - 1, g.n, g.adverse) < 1e-41
            if g.null == 0.90:
                assert binom.sf(g.minimum - 1, g.n, g.adverse) < (1e-17 if key != "Mix" else 1e-12)
    np.testing.assert_allclose(1 - np.array(risks), [0.9999977, 0.96405], rtol=0, atol=1e-5)


def test_quotas_and_first_ids():
    for key in ("C4", "O", "E1", "Mix"):
        for gate in study.gates(key):
            good = dict.fromkeys([gate.group, gate.event], True)
            assert not gate.read([good] * (gate.n - 1))["passed"]
            if gate.group != gate.event:
                bad = good | {gate.event: False}
                rows = [bad] * (gate.n - gate.minimum + 1) + [good] * gate.n
                assert not gate.read(rows)["passed"]
                assert gate.read(rows[1:])["passed"]
    with pytest.raises(ValueError):
        study.report("C1", [{"id": 1}])


@pytest.mark.parametrize("key", ["C4", "C3", "C8", "Mix"])
def test_paired(key):
    row = study.pair(key, 0)
    assert row["bounded"]["values"].keys() == row["reference"]["values"].keys()
    table = study.report(key, [row])
    assert table["groups"]["all"]["n"] == 1
    assert (
        table["groups"]["all"]["reference_mean"]
        == row["reference"]["values"][row["bounded"]["target"]]["psi"]
    )
    assert table["fixed"]


def test_ordinary_denominators():
    def sample(shared, shown):
        row = {
            "eligible": True,
            "public": [0, 1] if shown else None,
            "shared": shared,
            "before_label": "supported",
            "label": "supported" if shown else "experimental",
        }
        return {"bounded": {"values": {"d": row}}}

    rows = [sample(False, True)] * 98 + [sample(True, False), sample(False, False)]
    check = study.ordinary(rows)
    assert check["review"] == ["d"]
    for kind in ("interval", "support"):
        assert check[kind]["terms"]["d"] == {
            "eligible": 100,
            "gross": 2,
            "shared": 1,
            "chargeable": 1,
        }
        assert not check[kind]["stop"]
        assert study.ordinary(rows[1:])[kind]["stop"]
        assert study.ordinary([])[kind]["stop"] is None
    with pytest.raises(ValueError, match="incomplete pilot"):
        study.pilot_review({})
    row = study.pair("O", 0)
    assert len(row["plans"]) >= 10
    assert len(study.report("O", [row])["ordinary"]["interval"]["terms"]) == 5


def test_checkpoint(tmp_path, monkeypatch):
    calls = []

    def example(key, index, phase):
        calls.append(index)
        return {"id": index, "phase": phase, "key": key}

    monkeypatch.setattr(study, "pair", example)
    args = {"declaration": b"test", "code": "test", "count": 3000}
    for _ in range(2):
        assert study.run_shard(tmp_path, "C2", 1, 1, **args) == 4
    assert calls == [2, 3]
    assert study.run_shard(tmp_path, "C2", 1, 1, **(args | {"code": "other"})) == 4
    assert calls == [2, 3, 2, 3]
    with pytest.raises(ValueError):
        study.block("Rare", 1, 0)
