"""Synthetic coverage counts and the committed results. No study keys."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.special import expit

from tests.studies import x428
from tests.studies.evidence.checkout import omitted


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
    assert x428.design() == pytest.approx(0.99991863619, abs=1e-10)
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
            if i == 0 and j in (3, 9):
                row[3:7] = [np.nan] * 4
                row[8] = 0
                row[11:15] = [np.nan, "unavailable", "", np.nan]
                yield [*row, 0, "withheld"]
            else:
                yield [*row, int(j in (13, 16)), ""]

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
    assert not table.duplicated(["j", "target", "subset"]).any()
    assert table.loc[table.j.isin([3, 9]), "score"].tolist() == [99, 99, 1, 1]
    report = pd.read_csv(tmp_path / "agreement.csv")
    affected = report[report.j.isin([3, 9]) & (report.subset == "all")]
    assert affected.missing.tolist() == [1] * 4
    assert affected.coverage.tolist() == [0.99, 0.99, 0, 0]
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
                assert seeds[-1] == (42881917 if smoke else 42881923, j + 1, i, 981, 61)
    assert len(set(seeds)) == len(seeds) == 102
    assert {s[0] for s in seeds} == {42881917, 42881923}


def test_missing_does_not_help_either_empty_gate():
    frame = pd.DataFrame({"clusters": 0, "hit": np.arange(548) < 520, "reason": ""})
    frame.loc[547, "reason"] = "withheld"
    for j in (6, 13):
        v = x428.verdict(j, "paf", frame, empty=True)
        assert v["n"] == 548 and v["missing"] == 1 and not v["clear"]


def test_refused_fit_preserves_denominator(monkeypatch):
    def refuse(*args, **kwargs):
        raise x428.DataError("no respondents")

    monkeypatch.setattr(x428, "fit", refuse)
    rows = list(x428.one(9, 0, True))
    assert [r[2] for r in rows] == ["par", "paf"]
    for row in rows:
        assert row[8] == 0 and row[-1] == "DataError: no respondents"
        assert np.isnan(row[3:7]).all()


def test_committed_results():
    """Score the committed rows again, against truths enumerated here."""
    folder = Path(__file__).resolve().parents[1] / "canonical" / "x428"
    if omitted(folder):
        pytest.skip("this checkout leaves out the study's files")
    record = json.loads((folder / "manifest.json").read_text())
    for name, recorded in record["artifacts"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == recorded
    criteria = Path(x428.__file__).with_suffix(".md").read_bytes()
    assert hashlib.sha256(criteria).hexdigest() == record["criteria_sha256"]
    assert record["cells"] == x428.cells and record["replicates"] == x428.SIZES
    gates = {key: [x428.line(j, key) for j in range(len(x428.cells))] for key in ("par", "paf")}
    assert record["gate"] == gates

    rows = pd.read_parquet(folder / "rows.parquet")
    assert np.array_equal(rows.j, np.repeat(np.arange(len(x428.SIZES)), 2 * np.array(x428.SIZES)))
    assert np.array_equal(rows.target, np.tile(["paf", "par"], sum(x428.SIZES)))
    draws = [np.repeat(np.arange(n), 2) for n in x428.SIZES]
    assert np.array_equal(rows.i, np.concatenate(draws))
    means = {  # the reference and natural risks of each law
        "ref_p2": (0.0925, 0.6 * 0.0925 + 0.4 * 0.1),
        "extrap": (0.155, 0.5 * 0.155 + 0.5 * 0.03),
        "small12": (0.05, 0.5 * 0.05 + 0.5 * (0.988 * 0.05 + 0.012 * 0.9)),
    }
    # The smooth law on an even grid: the module integrates it by Gauss-Hermite nodes.
    z = np.linspace(-8, 8, 161)
    p = np.exp(-(z**2) / 2) / np.exp(-(z**2) / 2).sum()
    x, u = z[:, None], np.sqrt(0.52) * z
    treated = expit(-0.3 + 0.9 * x - 0.3 * z) @ p
    k = brentq(lambda a: p @ expit(a + 0.6 * x + u) @ p - 0.05, -12, 5)
    low, high = (expit(k + shift + 0.6 * x + u) @ p for shift in (0, 0.5))
    means["cost"] = (0.05, p @ ((1 - treated) * low + treated * high))
    common = (0.05, 0.6 * 0.05 + 0.4 * 0.0925)
    for j, name in enumerate(x428.cells):
        b, o = means.get(name, common)
        found = rows.truth.to_numpy()[rows.j == j].reshape(-1, 2)
        np.testing.assert_allclose(found, np.tile([1 - b / o, o - b], (len(found), 1)), rtol=1e-12)

    assert np.array_equal(rows.hit, (rows.lo <= rows.truth) & (rows.truth <= rows.hi))
    found = []
    for (j, key), group in rows.groupby(["j", "target"]):
        found.append(x428.verdict(j, key, group))
        if (j, key) == (6, "paf"):
            found.append(x428.verdict(j, key, group, empty=True))
    assert all(v["clear"] for v in found)
    pd.testing.assert_frame_equal(pd.DataFrame(found), pd.read_csv(folder / "verdicts.csv"))
