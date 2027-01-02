"""Exercise the coverage boundary with synthetic intervals and no random draws."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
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


def test_committed_results(tmp_path, monkeypatch):
    """Send the committed fits through the study's own merge and compare every output."""
    folder = Path(__file__).resolve().parents[1] / "canonical" / "x424"
    record = json.loads((folder / "manifest.json").read_text())
    for name, recorded in record["artifacts"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == recorded
    criteria = Path(x424.__file__).with_suffix(".md").read_bytes()
    assert hashlib.sha256(criteria).hexdigest() == record["criteria_sha256"]

    rows = pd.read_parquet(folder / "rows.parquet")
    # The truths by enumeration, written out apart from the study module.
    means = [(0.05, 0.067)] * 2 + [(0.0925, 0.0955), (0.05, 0.067)] + [(0.155, 0.0925)] * 4
    truth = [1 - b / o for b, o in means]
    np.testing.assert_allclose(rows.truth, np.repeat(truth, x424.R), rtol=1e-12)

    monkeypatch.setattr(x424, "declared", lambda path: path)
    raw = rows.iloc[:, :10]
    assert raw.columns[-1] == "warnings"
    (tmp_path / "1").mkdir()
    for (j, block), part in raw.groupby([raw.j, raw.i // 100]):
        part.to_csv(tmp_path / "1" / f"{j}-{block}.csv", header=False, index=False)
    # Merge refuses missing or extra keys, a standard error of 0, limits that are not
    # finite or in order, and a failed gate.
    x424.merge(tmp_path)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "rows.parquet"), rows, rtol=1e-12)
    for name in ("verdicts.csv", "agreement.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / name), pd.read_csv(folder / name), rtol=1e-9
        )


def test_recorded_manifest():
    from tests.documents import pipe_table

    root = Path(__file__).resolve().parents[1] / "canonical"
    rows = pipe_table(
        root / "recorded-before.md", ("study", "manifest SHA256", "change", "judgement")
    )
    (entry,) = [row for row in rows if row["study"] == "x424"]
    assert (
        entry["manifest SHA256"]
        == hashlib.sha256((root / "x424" / "manifest.json").read_bytes()).hexdigest()
    )
