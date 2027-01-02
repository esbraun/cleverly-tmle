"""Synthetic counts only. No study keys."""

import numpy as np
import pandas as pd
import pytest

from tests.studies import mar_hidden as study


def test_mar_cutoffs():
    a, b = study.design()
    assert (a, b) == (14886, 14809)
    v = pd.DataFrame(np.full((len(study.cells), 6), b))
    v.loc[0] = a
    v.loc[5, [0, 2, 4, 5]] = b - 1
    v.loc[[6, 7], 1] = b - 1
    v.loc[9:13] = 0
    v.loc[[14, 15], :4] = 0
    v.loc[15, 5] = b - 1
    study.verdict(v)
    for j, k in [(0, 1), (3, 0), (8, 3), (5, 2), (6, 1), (7, 1), (14, 5), (15, 5)]:
        wrong = v.copy()
        wrong.loc[j, k] += 1 if j in (5, 6, 7, 15) else -1
        with pytest.raises(AssertionError):
            study.verdict(wrong)


def test_mar_synthetic_shards(monkeypatch, tmp_path):
    import csv

    monkeypatch.setattr(study, "declared", lambda root: root)
    monkeypatch.setattr(study, "R", 100)
    monkeypatch.setattr(study, "design", lambda: (99, 95))
    for j in range(len(study.cells)):
        folder = tmp_path / str(j % 8 + 1)
        folder.mkdir(exist_ok=True)
        with (folder / f"{j}-0.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            for i in range(100):
                for k in range(6):
                    lo = 1.1 if j in (5, 6, 7, 15) else 0.75
                    writer.writerow(
                        [
                            j,
                            i,
                            k,
                            1.0 + i / 1000,
                            0.1,
                            lo,
                            1.25,
                            1.0,
                            2,
                            i % 3,
                            "synthetic",
                            "",
                            "",
                            0.8,
                            1.2,
                            None,
                        ]
                    )
    study.merge(tmp_path)
    assert len(pd.read_parquet(tmp_path / "rows.parquet")) == 9600
    table = pd.read_csv(tmp_path / "response.csv")
    assert set(table.loc[table.j == 13, "seen"]) == {"zeros", "ones", "mixed"}
    (folder / f"{j}-0.csv").unlink()
    with pytest.raises(AssertionError):
        study.merge(tmp_path)
