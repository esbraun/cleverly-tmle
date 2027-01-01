"""Exercise the coverage boundary with synthetic intervals and no random draws."""

import csv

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
