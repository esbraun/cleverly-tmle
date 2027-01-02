"""Check X433's decisions, omission control and committed results without drawing a study key."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from tests.studies import x433 as study
from tests.studies.evidence.checkout import omitted


@pytest.mark.parametrize("n,k", [(4800, 4465), (1765, 1653), (3776, 3517)])
def test_decisions(n, k):
    for j in range(7):
        for key in study.names:
            for tag in ("all", "empty", "seen", "mixed", "empty_silent"):
                control = tag == "empty" and (j, key) in [(4, "paf"), (5, "par")]
                gated = control or (j < 4 and tag in ("all", "empty"))
                for hits in [k - 1, k]:
                    low, active, ok = study.verdict(j, key, tag, n, hits)
                    assert (low >= 0.92) == (hits == k)
                    assert active == gated
                    if gated:
                        assert ok == ((hits == k) != control)
                        assert not study.verdict(j, key, tag, 0, 0)[2]
                    else:
                        assert ok is None


@pytest.mark.parametrize("j", [0, 2, 4, 5, 6])
def test_cell_activity(j):
    control = j in (4, 5)
    counts = [1, 0, 0, 0, 1] if control else [1, 2, 3, 1, 0]
    rows = pd.DataFrame([[0] * 5, counts], columns=["hook", "calls", "moves", "added", "omitted"])
    study.check_hooks(j, rows)
    for field in rows.columns:
        broken = rows.copy()
        broken[field] = 0 if rows[field].sum() else 1
        with pytest.raises(ValueError):
            study.check_hooks(j, broken)


def test_missing_block(tmp_path):
    with pytest.raises(ValueError, match="block"):
        study.read_blocks(tmp_path)


def test_summary():
    rows = []
    for j in range(7):
        for name in study.names:
            counts = [1, 0, 0, 0, 1] if j in (4, 5) else [1, 1, 1, 1, 0]
            for i in range(200):
                rows.append(
                    [
                        j,
                        i,
                        name,
                        2 if i == 0 else 0,
                        1 if i == 0 else 0,
                        0.0,
                        -1.0,
                        1.0,
                        2.0 if j in (4, 5) else 0.0,
                        *counts,
                        "silent" if i == 0 else "unavailable",
                        "",
                        "",
                    ]
                )
    v = study.summary(pd.DataFrame(rows, columns=study.columns))
    assert v.gate.sum() == 18 and v[v.gate].ok.all()
    assert (v[v.group == "mixed_silent"].n == 1).all()
    assert (v[v.group == "empty_silent"].n == 0).all()
    assert (v[v.group == "seen"].p95 == 2.0).all()


def test_reconstruction(tmp_path, monkeypatch):
    """Run the block reader, summaries, verdicts and manifest on synthetic rows."""
    import csv
    import json

    monkeypatch.setattr(study, "declared", lambda path: path)
    monkeypatch.setattr(study, "R", 200)
    monkeypatch.setattr(study, "design", lambda: None)
    for block in range(2):
        folder = tmp_path / str(block + 1)
        folder.mkdir()
        for j in range(7):
            counts = [1, 0, 0, 0, 1] if j in (4, 5) else [1, 1, 1, 1, 0]
            with (folder / f"{j}-{block}.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                for i in range(block * 100, block * 100 + 100):
                    for key in study.names:
                        if i == 0:
                            row = [j, i, key, 0, 0, np.nan, np.nan, np.nan, 0.0, *([0] * 5)]
                            writer.writerow([*row, "unavailable", "", "withheld"])
                            continue
                        writer.writerow(
                            [
                                j,
                                i,
                                key,
                                0,
                                0,
                                0.0,
                                -1.0,
                                1.0,
                                2.0 if j in (4, 5) else 0.0,
                                *counts,
                                "unavailable",
                                "",
                                "",
                            ]
                        )
    study.merge(tmp_path)
    assert json.loads((tmp_path / "manifest.json").read_text())["replicates"] == 200
    assert len(pd.read_parquet(tmp_path / "rows.parquet")) == 2800
    report = pd.read_csv(tmp_path / "summary.csv")
    empty = report[report.group == "empty"]
    assert (empty.missing == 1).all() and (empty.n == 200).all()
    assert (empty["mean"] == 2).all()
    assert (empty.coverage == np.where(empty.j.isin([4, 5]), 0, 199 / 200)).all()
    assert (empty.hits + empty.below + empty.above == 199).all()
    assert empty.loc[empty.gate & (empty.j >= 4), "low"].gt(0).all()
    path = tmp_path / "2" / "1-1.csv"
    path.write_bytes((tmp_path / "1" / "1-0.csv").read_bytes())
    with pytest.raises(ValueError):
        study.read_blocks(tmp_path)


def test_missing_does_not_help_either_empty_gate():
    for j, key in [(2, "paf"), (4, "paf"), (5, "par")]:
        low, gate, ok = study.verdict(j, key, "empty", 1765, 1652, missing=1)
        assert gate and not ok
        assert (low >= 0.92) == (j != 2)


def test_refused_fit_preserves_denominator(monkeypatch):
    def refuse(*args):
        raise study.DataError("no respondents")

    monkeypatch.setattr(study, "sample", lambda *_: (None, 0, 0, 0.05, 0.1))
    monkeypatch.setattr(study, "fit", refuse)
    rows = list(study.one(5, 0, True))
    assert [r[2] for r in rows] == ["par", "paf"]
    for row in rows:
        assert row[-1] == "DataError: no respondents"
        assert np.isnan(row[5:8]).all()
        assert row[9:14] == [0] * 5


@pytest.mark.parametrize("j", [2, 3])
def test_constant_reference_arm(monkeypatch, j):
    data = pd.DataFrame(
        {
            "W": [0, 1] * 120,
            "A": ([0] * 4 + [1] * 4) * 30,
            "R": [0] * 8 + [1] * 232,
            "Y": [np.nan] * 8 + [0, 0, 0, 0, 1, 0, 1, 0] * 29,
        }
    )
    monkeypatch.setattr(study, "sample", lambda *_: (data, 58, 0, 0.05, 0.1))
    rows = list(study.one(j, 0, True))
    assert [r[2:5] for r in rows] == [["par", 58, 0], ["paf", 58, 0]]
    for row in rows:
        assert np.isnan(row[5:8]).all()
        assert "constant_arm_cell_plugin" in row[-1]
        assert ("diagnostic" in row[-1]) == (j == 2)


def test_committed_results():
    """Score the committed rows again, against truths enumerated here."""
    folder = Path(__file__).resolve().parents[1] / "canonical" / "x433"
    if omitted(folder):
        pytest.skip("this checkout leaves out the study's files")
    record = json.loads((folder / "manifest.json").read_text())
    assert set(record["artifacts"]) == {"rows.parquet", "summary.csv"}
    for name, recorded in record["artifacts"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == recorded
    criteria = Path(study.__file__).with_suffix(".md").read_bytes()
    assert hashlib.sha256(criteria).hexdigest() == record["criteria_sha256"]
    assert record["cells"] == list(range(7)) and record["replicates"] == study.R

    rows = pd.read_parquet(folder / "rows.parquet")
    assert rows.e.between(0, rows.m).all()
    assert (rows.groupby(["j", "i"]).hook.nunique() == 1).all()
    places = np.indices((7, study.R, 2)).reshape(3, -1)
    assert np.array_equal(rows.j, places[0]) and np.array_equal(rows.i, places[1])
    assert np.array_equal(rows.key, np.array(study.names)[places[2]])

    def risk(seen, response, tilt):
        """The mean when the unseen outcomes have their odds multiplied by exp(tilt)."""
        return response * seen + (1 - response) * expit(logit(seen) + tilt)

    def rare(share, tilt=0):
        b = risk(0.05, 0.9, tilt)
        return b, 0.5 * b + 0.5 * ((1 - share) * b + share * risk(0.9, 0.02, tilt))

    extrap = ((0.01 + 0.30) / 2, ((0.01 + 0.30) / 2 + (0.05 + 0.01) / 2) / 2)
    laws = [extrap, extrap, rare(0.012, -1), rare(0.012), extrap, rare(0.012), rare(0.008)]
    for j, (b, o) in enumerate(laws):
        found = rows.truth.to_numpy()[rows.j == j].reshape(-1, 2)
        np.testing.assert_allclose(found, np.tile([o - b, 1 - b / o], (len(found), 1)), rtol=1e-12)

    found = study.summary(rows)
    gates = found[found.gate]
    assert len(gates) == 18 and gates.ok.all()
    committed = pd.read_csv(folder / "summary.csv")
    found, committed = (frame.astype({"ok": "boolean"}) for frame in (found, committed))
    pd.testing.assert_frame_equal(found, committed, check_dtype=False)
