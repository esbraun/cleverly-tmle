"""Synthetic coverage counts only. No study keys."""

import numpy as np
import pandas as pd
import pytest

from tests.studies import x428


@pytest.mark.parametrize("key", ["par", "paf"])
@pytest.mark.parametrize("n,k", [(2974, 2774), (4000, 3724)])
def test_mixed_subset(n, k, key):
    i = np.arange(4000)
    for hits in (k - 1, k):
        # All excluded rows have the outcome that would argue the other way.
        frame = pd.DataFrame(
            {
                "clusters": (i > 800).astype(int),
                "outcomes": np.where(i >= n, 2, (i > 800).astype(int)),
                "hit": np.where(i >= n, hits < k, i < hits),
            }
        )
        for j in (4, 10):
            v = x428.verdict(j, key, frame)
            assert v["n"] == n and v["hits"] == hits
            assert v["clear"] == ((j == 4) == (hits >= k))
        for j in (0, 1, 2, 3, 5, 6, 7, 8, 9, 11, 12):
            assert x428.verdict(j, key, frame)["clear"] == ((j < 7) == (frame.hit.sum() >= 3724))
        assert x428.verdict(14, key, frame)["reporting"]
        assert x428.verdict(13, key, frame)["reporting"] == (key == "par")
        production = x428.verdict(15, key, frame)
        control = x428.verdict(16, key, frame)
        assert not production["reporting"]
        assert not production["clear"]
        assert control["reporting"] == (key == "paf")
        assert control["clear"] == (key == "paf" or frame.hit.sum() < 3724)


@pytest.mark.parametrize("key", ["par", "paf"])
def test_larger_cell_uses_its_own_line(key):
    for hits in (11116, 11117):
        frame = pd.DataFrame({"clusters": 1, "outcomes": 1, "hit": np.arange(12000) < hits})
        v = x428.verdict(15, key, frame)
        assert v["clear"] == (hits == 11117) == (v["lower"] >= 0.92)


@pytest.mark.parametrize("hits,lower,clear", [(520, 0.91961, True), (521, 0.92182, False)])
def test_empty_control_reads_only_fits_without_responders(hits, lower, clear):
    i = np.arange(4000)
    # 548 empty fits. The others all cover, which would hide the control over all fits.
    frame = pd.DataFrame(
        {"clusters": (i >= 548).astype(int), "outcomes": 1, "hit": (i >= 548) | (i < hits)}
    )
    v = x428.verdict(13, "paf", frame)
    assert v["n"] == 548 and v["hits"] == hits and v["clear"] == clear
    assert v["lower"] == pytest.approx(lower, abs=1e-5)
    assert x428.verdict(13, "par", frame)["clear"]


def test_the_declared_sizes_have_power():
    x428.design()
    assert sum(x428.SIZES) == 76000
    assert [x428.line(j, "paf") for j in (0, 4, 13, 14, 15, 16)] == [
        3724,
        None,
        None,
        None,
        11117,
        None,
    ]
    assert [x428.line(j, "par") for j in (12, 13, 15, 16)] == [3724, None, 11117, 3724]


def _copies(monkeypatch, root, covered):
    """Run all shards on copied rows, with small cells and no real draw."""
    sizes = [300 if j == 15 else 100 for j in range(17)]
    monkeypatch.setattr(x428, "declared", lambda o: o)
    monkeypatch.setattr(x428, "design", lambda: None)
    monkeypatch.setattr(x428, "SIZES", sizes)
    monkeypatch.setattr(x428, "K", 96)
    monkeypatch.setattr(x428, "K15", 280)
    seen = []

    def one(j, i, smoke):
        assert not smoke
        seen.append((j, i))
        for key in ("par", "paf"):
            hit = covered(j, key)
            low = 0.0 if hit else 2.0
            row = [j, i, key, 2.0, 0.5, low, 3.0, 1.0, int(hit), 0, 0, 0.0, "", "", 1.0]
            yield [*row, int(j in (13, 16))]

    monkeypatch.setattr(x428, "one", one)
    for s in range(1, 9):
        (root / str(s)).mkdir()
        x428.run(root / str(s), s)
    assert sorted(seen) == [(j, i) for j in range(17) for i in range(sizes[j])]


def _covers(j, key):
    return j < 7 or j in (14, 15)


def test_shards_cover_every_draw_once_and_merge(monkeypatch, tmp_path):
    _copies(monkeypatch, tmp_path, _covers)
    x428.merge(tmp_path)
    table = pd.read_csv(tmp_path / "verdicts.csv")
    assert len(table) == 35 and table.clear.all()
    assert table[(table.j == 6) & (table.target == "paf")].n.tolist() == [100, 100]


def test_shipped_rule_must_cover_where_the_control_fails(monkeypatch, tmp_path):
    _copies(monkeypatch, tmp_path, lambda j, key: _covers(j, key) and (j, key) != (6, "paf"))
    with pytest.raises(AssertionError):
        x428.merge(tmp_path)
    table = pd.read_csv(tmp_path / "verdicts.csv")
    assert table[~table.clear][["j", "target"]].values.tolist() == [[6, "paf"], [6, "paf"]]


def test_smoke_and_registered_keys_differ(monkeypatch):
    seeds = []

    def record(seed):
        seeds.append(tuple(seed))
        raise LookupError

    monkeypatch.setattr(x428.np.random, "default_rng", record)
    for j in range(17):
        for i in (0, 1, 3999):
            for smoke in (False, True):
                with pytest.raises(LookupError):
                    list(x428.one(j, i, smoke))
    assert len(set(seeds)) == len(seeds) == 102
    assert {s[0] for s in seeds} == {42881917, 42881923}
