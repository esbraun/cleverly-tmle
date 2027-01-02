"""Exercise the coverage boundary with synthetic intervals and no random draws."""

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from tests.studies import x424


def test_production_and_control_cutoffs(tmp_path, monkeypatch):
    monkeypatch.setattr(x424, "declared", lambda path: path)
    k = x424.design()
    for j in range(len(x424.laws)):
        for block in range(40):
            folder = tmp_path / str(block % 8 + 1)
            folder.mkdir(exist_ok=True)
            with (folder / f"{j}-{block}.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                for i in range(block * 100, block * 100 + 100):
                    low = -2 if i < k - int(j in x424.controls) else 1
                    writer.writerow([j, i, 0, 1, low, 2, 0, 0, "synthetic", ""])
    x424.merge(tmp_path)
    assert pd.read_csv(tmp_path / "verdicts.csv").clear.all()
    monkeypatch.setattr(x424, "controls", (0, 5, 7))
    with pytest.raises(AssertionError):
        x424.merge(tmp_path)
    assert not pd.read_csv(tmp_path / "verdicts.csv").clear.iloc[[0, 3]].any()


def test_committed_results():
    """Recompute truths, hits and verdicts from the committed limits."""
    folder = Path(__file__).resolve().parents[1] / "canonical" / "x424"
    record = json.loads((folder / "manifest.json").read_text())
    for name, recorded in record["artifacts"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == recorded
    criteria = Path(x424.__file__).with_suffix(".md").read_bytes()
    assert hashlib.sha256(criteria).hexdigest() == record["criteria_sha256"]

    rows = pd.read_parquet(folder / "rows.parquet")
    assert not rows.duplicated(["j", "i"]).any()
    assert (rows.groupby("j").size() == x424.R).all() and rows.j.nunique() == len(x424.laws)
    means = [(0.05, 0.067)] * 2 + [(0.0925, 0.0955), (0.05, 0.067)] + [(0.155, 0.0925)] * 4
    truth = rows.j.map({j: 1 - b / o for j, (b, o) in enumerate(means)})
    hits = rows.lo.le(truth).mul(rows.hi.ge(truth)).groupby(rows.j).sum()
    verdicts = pd.read_csv(folder / "verdicts.csv")
    assert hits.tolist() == verdicts.hits.tolist()
    k = x424.design()
    assert [h >= k for h in hits] == [j not in x424.controls for j in range(len(x424.laws))]
