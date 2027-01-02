"""Synthetic registration checks. No simulation keys."""

import pandas as pd
import pytest

from tests.studies import x399


def test_legacy_threshold():
    for factor in (1.099999, 1.1, 1.100001):
        assert x399.legacy_hide(0.5, 0.5, factor**2 - 0.5) == (factor > 1.1)


def test_coverage_and_controls(tmp_path, monkeypatch):
    x399.design()
    monkeypatch.setattr(x399, "R", (800,) * len(x399.cells))
    rows = []
    for j in range(len(x399.cells)):
        for target in ("par", "paf"):
            fail = (j, target) in {(3, "par"), (4, "paf"), (8, "paf")}
            hits = 0 if j == 5 else 720 if j == 6 else 755 if fail else 756
            for i in range(800):
                rows.append(
                    (j, i, target, 0, 2, int(i >= hits), 1, 1, 0, 1, 0.01, "targeted", "synthetic")
                )
    data = pd.DataFrame(
        rows,
        columns=[
            "j",
            "i",
            "target",
            "truth",
            "hi",
            "lo",
            "se",
            "hide",
            "m",
            "ev",
            "qrmse",
            "status",
            "notes",
        ],
    )
    x399.score(data, tmp_path)
    table = pd.read_csv(tmp_path / "verdicts.csv")
    assert table.clear.all()
    assert set(table[table.cell == "multi_tree"].gate) == {"report"}
    for bad in (data.iloc[1:], pd.concat([data, data.iloc[:1]])):
        with pytest.raises(AssertionError):
            x399.score(bad, tmp_path)
    data.loc[data.j == 0, "lo"] = 1
    data.loc[data.j == 4, "lo"] = 0
    data.loc[data.j == 6, "hide"] = 0
    with pytest.raises(AssertionError):
        x399.score(data, tmp_path)
    table = pd.read_csv(tmp_path / "verdicts.csv")
    assert set(table[~table.clear].cell) == {"ordinary", "rev3", "multi_logit"}
