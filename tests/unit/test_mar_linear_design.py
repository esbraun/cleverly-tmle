"""Design and shard checks using only synthetic rows."""

from functools import partial
from types import SimpleNamespace

import pandas as pd
import pytest
from scipy.stats import binom

from tests.studies import mar_linear as s
from tests.studies.evidence import reading, shards


def test_coverage_decision():
    assert binom.sf(s.CUTOFF - 1, s.N, 0.92) < 0.005 < binom.sf(s.CUTOFF - 2, s.N, 0.92)
    assert binom.sf(s.CUTOFF - 1, s.N, 0.94) > 0.99
    assert 1 - 16 * binom.cdf(s.CUTOFF - 1, s.N, 0.95) > 0.99
    for h in (3723, 3724):
        c = reading.Counts(4000, 1, h, 0)
        assert s.verdict("delivered_floor", c, control=False) == (h == 3724)
        assert s.verdict("delivered_floor", c, control=True) == (h == 3723)
    for control in (True, False):
        assert not s.verdict("delivered_floor", reading.Counts(3999, 0, 3724, 1), control=control)


def test_allocation_and_truth():
    for j, (law, role) in enumerate(((0, 1), (2, 1), (6, 1), (6, 2), (7, 1))):
        for i in (0, 99, 100, 3999):
            t = s.task(j, i, False)
            assert shards.decode(t.request)["coordinates"] == [1844529787, law + 1, i, role]
            assert t.index == 40 * j + i // 100 + 1
            assert len(t.outputs) == (1 if role == 2 else 4)
        u, b = [(0.0925, 0.05), (0.03, 0.155), (0.0602, 0.05), (0.0602, 0.05), (0.0568, 0.05)][j]
        assert list(s.truths(j).values()) == pytest.approx(
            [(u + b) / 2, u - 0.99 * b, u + 0.1 * b, u - b]
        )


def synthetic(t, _):
    rows = []
    for o in t.outputs:
        v = s.truths(int(t.cell))[o.arm]
        e = SimpleNamespace(psi=v, supplies_inference=True, std_error=0.1, ci=(v, v + 0.1))
        rows.append(s.row(t, o.arm, "", e, e))
    return pd.DataFrame(rows, columns=s.FIELDS)


def test_resume_and_merge(tmp_path, monkeypatch):
    from tests.unit.test_study_shards import inline

    monkeypatch.setattr(s.regenerate, "git_state", lambda: {"clean": True, "head": "a" * 40})
    monkeypatch.setattr(s, "fit", synthetic)
    monkeypatch.setattr(s.replication, "Parallel", inline)
    p = s.plan(True)
    run = partial(shards.run, p, execute=partial(s.execute, jobs=1))
    roots = [tmp_path / str(i) for i in range(1, p.total + 1)]
    assert run(1, roots[0], seconds=0) == "paused"
    for i, path in enumerate(roots, 1):
        assert run(i, path, seconds=60) == "complete"
    assert run(1, roots[0], seconds=0) == "complete"
    for bad in (roots[:-1], roots[:-1] + roots[:1]):
        with pytest.raises(ValueError):
            list(shards.merge(p, bad))
    merged = list(shards.merge(p, roots))
    checked = s.read(p, iter(merged))
    assert checked.counts["0/mean"] == reading.Counts(2, 0, 2, 0)
    assert not s.report(p, checked, tmp_path / "out")
    t, rows, _ = merged[0]
    for bad in (
        rows.iloc[1:],
        pd.concat([rows, rows.iloc[:1]]),
        rows.assign(covered=0),
        rows.assign(truth=42.0),
        rows.assign(would_cover=0),
        rows.assign(i=2),
    ):
        with pytest.raises(ValueError):
            s.read(p, [(t, bad, None), *merged[1:]])
