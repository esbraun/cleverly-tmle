"""Check X433's decisions and omission control without drawing a study key."""

import pandas as pd
import pytest

from tests.studies import x433 as study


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
                            ]
                        )
    study.merge(tmp_path)
    assert json.loads((tmp_path / "manifest.json").read_text())["replicates"] == 200
    assert len(pd.read_parquet(tmp_path / "rows.parquet")) == 2800
    path = tmp_path / "2" / "1-1.csv"
    path.write_bytes((tmp_path / "1" / "1-0.csv").read_bytes())
    with pytest.raises(ValueError):
        study.read_blocks(tmp_path)
