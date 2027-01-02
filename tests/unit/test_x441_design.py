"""Test the confirmation design with artificial rows, and score the committed results."""

import hashlib
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from tests.studies import x441 as s
from tests.studies.evidence import reading, shards
from tests.studies.evidence.checkout import omitted


def test_cutoff_and_losses():
    assert binom.sf(14808, 16000, 0.92) < 0.005 < binom.sf(14807, 16000, 0.92)
    for rule, expected in (
        ("delivered_floor", (True, False, False, False)),
        ("worst_upper", (False, True, False, False)),
    ):
        cases = [
            reading.Counts(16000, 0, 14809, 0),
            reading.Counts(16000, 0, 14808, 0),
            reading.Counts(16000, 1, 14808, 0),
            reading.Counts(15999, 0, 14808, 1),
        ]
        assert tuple(s.verdict(rule, c) for c in cases) == expected
    assert s.verdict("report", cases[2]) is None
    with pytest.raises(ValueError):
        s.verdict("delivered_floor", reading.Counts(15999, 0, 14809, 0))


def test_keys_and_truth():
    assert sum(s.SIZES) == 88000
    assert sum(n * len(s.arms(j)) for j, n in enumerate(s.SIZES)) == 736000
    for j, n in enumerate((16000,) * 5 + (4000,) * 2):
        for i in (0, 99, 100, 799, 800, n - 1):
            t = s.task(j, i, False)
            assert shards.decode(t.request)["coordinates"] == [441725681, j + 1, i, 441, 2]
            assert t.index == 1 + i // 100 % 8
            assert len(t.outputs) == (9 if j == 0 else 10 if j >= 5 else 8)
        if j < 5:
            u = 0.0568 if j in (1, 4) else 0.0602
            assert list(s.truths(j).values()) == pytest.approx(
                [
                    0.05,
                    u,
                    u - 0.05,
                    u / 0.05,
                    u * 19 / (1 - u),
                    0.1 / (u + 0.05),
                    (u - 0.05) / 2,
                    1 - 0.1 / (u + 0.05),
                ]
            )


def synthetic(t, _):
    if t.cell == "0" and t.replicate == 0:
        raise FloatingPointError("singular")
    rows = []
    for o in t.outputs:
        v = s.truths(int(t.cell))[o.arm.removeprefix("old_")]
        e = SimpleNamespace(psi=v, supplies_inference=True, std_error=0.1, ci=(v, v + 0.1))
        ref = e if "old_" + o.arm in s.arms(int(t.cell)) else None
        if t.replicate == 1 and o.arm == "ey1":
            e = SimpleNamespace(
                psi=v, supplies_inference=False, inference="constant_arm_cell_plugin"
            )
        rows.append(s.row(t, o.arm, "smooth" if int(t.cell) >= 5 else "empty", "", e, ref))
    return pd.DataFrame(rows, columns=s.FIELDS)


def test_sealed_census(tmp_path, monkeypatch):
    # Use real study bindings and synthetic outcomes. No random generator.
    monkeypatch.setattr(s.regenerate, "git_state", lambda: {"clean": True, "head": "a" * 40})
    monkeypatch.setattr(s, "fit", synthetic)
    from tests.unit.test_study_shards import inline

    monkeypatch.setattr(s.replication, "Parallel", inline)
    p = s.plan(True)
    assert all(rule == "report" for _, rule in p.rules)
    run = partial(shards.run, p, execute=partial(s.execute, jobs=1))
    roots = [tmp_path / str(i) for i in range(1, 9)]
    assert run(1, roots[0], seconds=0) == "paused"
    path = roots[0] / p.checkpoints((1, 8))[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_name(path.name[:-7] + ".started").write_text("9\n")
    for i, folder in enumerate(roots, 1):
        assert run(i, folder, seconds=60) == "complete"
    assert run(1, roots[0], seconds=0) == "complete"
    for bad in (roots[:-1], roots[:-1] + roots[:1]):
        with pytest.raises(ValueError):
            list(shards.merge(p, bad))
    with pytest.raises(ValueError):
        list(shards.merge(replace(p, run="foreign"), roots))
    merged = list(shards.merge(p, roots))
    checked = s.read(p, iter(merged))
    assert checked.failures.attempt.tolist() == [2]
    assert checked.counts["0/ey1"] == reading.Counts(15, 1, 14, 1)
    assert checked.counts["0/old_ey1"] == reading.Counts(15, 0, 15, 1)
    assert not s.report(p, checked, tmp_path / "report")
    assert pd.read_csv(tmp_path / "report" / "reasons.csv")["count"].sum() == 16
    t, v, _ = merged[1]
    for bad in (
        v.iloc[1:],
        pd.concat([v, v.iloc[:1]]),
        v.assign(i=2),
        v.assign(status="shown"),
        v.assign(reason=""),
        v.assign(covered=1),
        v.assign(withheld="0"),
        v.assign(would_cover=1),
        v.assign(std_error=0.0),
    ):
        with pytest.raises(ValueError):
            s.read(p, [merged[0], (t, bad, None), *merged[2:]])
    path.with_name(path.name[:-7] + ".kills").write_text("2")
    with pytest.raises(ValueError):
        list(shards.merge(p, roots))


def test_control_replays_the_same_solve(monkeypatch):
    from tests.unit.test_policy_ratio_interval import _mar_fit, _small_empty

    d = _small_empty()
    new = _mar_fit(d)["ey1"]
    old = s.replay(new)
    assert old._added < new._added
    monkeypatch.setattr(s.hidden, "_empty_radius", lambda d, *args: np.zeros_like(d))
    ref = _mar_fit(d)["ey1"]
    assert (old.psi, old.std_error, old.ci, old.inference) == (
        ref.psi,
        ref.std_error,
        ref.ci,
        ref.inference,
    )


def test_committed_results():
    """Score the committed rows again, against truths enumerated here."""
    folder = Path(__file__).resolve().parents[1] / "canonical" / "x441"
    if omitted(folder):
        pytest.skip("this checkout leaves out the study's files")
    record = json.loads((folder / "manifest.json").read_text())
    tables = ("coverage.csv", "failures.csv", "reasons.csv", "rows.parquet", "widths.csv")
    assert set(record["files"]) == set(tables)
    for name, recorded in record["files"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == recorded
    criteria = Path(s.__file__).with_suffix(".md").read_bytes()
    assert hashlib.sha256(criteria).hexdigest() == record["sources"]["tests/studies/x441.md"]
    assert record["mode"] == "declared" and record["red"] == []
    assert (folder / "failures.csv").read_text().strip() == ""
    assert pd.read_csv(folder / "reasons.csv").empty

    rows = pd.read_parquet(folder / "rows.parquet")
    keys = pd.MultiIndex.from_tuples(
        [(str(j), i, arm) for j, n in enumerate(s.SIZES) for i in range(n) for arm in s.arms(j)]
    )
    found = pd.MultiIndex.from_frame(rows[["cell", "i", "arm"]])
    assert found.is_unique and found.sort_values().equals(keys.sort_values())
    for j in range(7):
        if j < 5:
            b = 0.05
            u = 0.05 + 0.85 * (0.012, 0.008, 0.012, 0.012, 0.008)[j]
            o = (b + u) / 2
        else:
            # Independent 60-node Gaussian quadrature for the two smooth laws.
            b, u = 0.04873830346440811, 0.07670288394143035
            o = (0.06203872715054848, 0.06356644651086343)[j - 5]
        truth = {"old_ey0": b, "old_ey1": u}
        truth |= {"ey0": b, "ey1": u, "ate": u - b, "rr": u / b, "natural": b / o}
        truth |= {"or": u * (1 - b) / (b * (1 - u)), "par": o - b, "paf": 1 - b / o}
        part = rows[rows.cell == str(j)]
        np.testing.assert_allclose(part.truth, part.arm.map(truth), rtol=1e-12)
    assert np.array_equal(rows.covered, (rows.low <= rows.truth) & (rows.truth <= rows.high))
    assert np.array_equal(rows.withheld, rows.low.isna() | rows.high.isna())

    paired = rows[rows.arm.str.startswith("old_")].copy()
    paired["arm"] = paired.arm.str[4:]
    index = ["cell", "i", "arm"]
    expected = paired.set_index(index)[["low", "high", "covered"]].sort_index()
    refs = rows.set_index(index)[["reference_low", "reference_high", "would_cover"]]
    np.testing.assert_equal(refs.loc[expected.index].to_numpy(), expected.to_numpy())
    assert refs.drop(expected.index).isna().all().all()

    assert not rows.withheld.any()
    assert s.CUTOFF == 14809
    counts = rows.groupby(["cell", "arm"])[["covered", "withheld"]].sum()
    for j in range(5):
        hits, withheld = counts.loc[(str(j), "ey1")]
        assert s.verdict("delivered_floor", reading.Counts(16000, withheld, hits, 0))
    hits, withheld = counts.loc[("0", "old_ey1")]
    assert s.verdict("worst_upper", reading.Counts(16000, withheld, hits, 0))
    committed = pd.read_csv(folder / "coverage.csv", dtype={"cell": str})
    committed = committed[committed.subset == "all"].set_index(["cell", "arm"])
    assert committed.hits.sort_index().equals(counts.covered.sort_index().rename("hits"))
    rules = {(str(j), "ey1"): "delivered_floor" for j in range(5)}
    rules["0", "old_ey1"] = "worst_upper"
    assert committed.loc[committed.rule != "report", "rule"].to_dict() == rules
    assert committed.passes.dropna().to_dict() == dict.fromkeys(rules, True)
    widths = pd.DataFrame(s.widths(rows)).assign(failed=0)
    recorded = pd.read_csv(folder / "widths.csv", dtype={"cell": str})
    pd.testing.assert_frame_equal(widths, recorded, check_dtype=False)
