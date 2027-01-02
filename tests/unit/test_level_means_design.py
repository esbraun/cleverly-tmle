"""Conditional design boundaries on invented readings, and the committed results."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from tests.canonical.level_means import study
from tests.canonical.level_means.study import N, passes, worst


@pytest.mark.parametrize("cell,needed", [(1, 1871), (3, 3724)])
def test_coverage_and_width(cell, needed):
    rows = np.zeros((N[cell], 9))
    rows[:, 8] = 1
    rows[:, 3] = 0.25
    rows[:, 5] = 0.1
    rows[:needed, 2] = 1
    assert passes(cell, rows)
    rows[0, 2] = 0
    assert not passes(cell, rows)
    rows[0, 2] = 1
    rows[:, 3] = 0.251
    assert passes(cell, rows) == (cell != 3)


def test_controls():
    x = np.zeros((N[7], 8))
    x[:7, 2] = 1
    assert not passes(7, x)
    x[7, 2] = 1
    assert passes(7, x)
    x[9, 6] = 1
    x[8, 2] = 1
    assert not passes(7, x)
    x[:896, 4] = 1
    assert passes(8, x)
    x[896, 4] = 1
    assert not passes(8, x)


def test_only_a_separated_cell_one_sample_is_a_miss(monkeypatch):
    f = study.data(np.random.default_rng(3871331))
    rule = f.W > 0.98
    f.loc[rule, "Y"] = 1 - f.A[rule]
    monkeypatch.setattr(study, "data", lambda g: f)
    e, prefix, target, separated = study.draw(1, 0, 0)
    assert separated and not e.supplies_inference and not e._level_hits
    row = study.one(1, 0, 0)
    assert len(row) == 16 and row[2:9] == [0, 1.0, 0, 0.0, 0, 1.0, 0]
    drawn = []
    monkeypatch.setattr(study, "draw", lambda j, i, root: drawn[0])
    drawn[:] = [(e, prefix, target, separated)]
    for cell in (0, *range(2, 9)):
        with pytest.raises(AssertionError):
            study.one(cell, 0, 0)
    other = replace(e, inference="separated_score_plugin")
    for refused in ((e, prefix, target, False), (other, prefix, target, True)):
        drawn[:] = [refused]
        with pytest.raises(AssertionError):
            study.one(1, 0, 0)


def test_withheld_limit():
    x = np.zeros((N[1], 9))
    x[:, 2] = x[:, 8] = 1
    x[:6, [2, 8]] = 0
    assert passes(1, x)
    x[6, [2, 8]] = 0
    assert not passes(1, x)


def verdicts(rows):
    """The counts, mean lengths and gate of each cell."""
    out = []
    for cell, x in rows.groupby("cell"):
        assert x["index"].tolist() == list(range(N[cell]))
        out.append(
            {
                "cell": cell,
                "draws": len(x),
                **{k: x[k].sum() for k in ("covered", "ordinary_covered", "score_covered")},
                **{k: x[k].mean() for k in ("length", "ordinary_length", "score_length")},
                "withheld": (x.followers == 0).sum(),
                "passed": passes(cell, x.to_numpy(float)),
            }
        )
    return pd.DataFrame(out)


def test_committed_verdicts():
    """The committed rows give the committed verdicts, and every gate passes."""
    folder = Path(study.__file__).parent
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    archive = folder / "rows.parquet"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == run["rows_sha256"]
    assert run["replicates"] == N and run["seed_root"] == study.REGISTERED
    rows = pd.read_parquet(archive)
    shown = rows[rows.followers > 0]
    assert (shown.length > shown.ordinary_length).all()
    assert (shown.covered >= shown.ordinary_covered).all()
    gap = (shown.se - shown.ordinary_se) * norm.isf(0.025)
    np.testing.assert_allclose(gap, shown.allowance, rtol=1e-9)
    limit = shown.mass * (1 - 0.025 ** (1 / shown.followers))
    np.testing.assert_allclose(shown.allowance, np.maximum(shown.score_allowance, limit), rtol=1e-9)
    found = verdicts(rows)
    assert found.passed.all()
    committed = pd.read_csv(folder / "verdicts.csv")
    pd.testing.assert_frame_equal(committed, found, check_dtype=False, rtol=1e-9, atol=0)


def test_oracle():
    assert worst([0.19, 0.0001], 0.05) == pytest.approx(0.18525)
    assert worst([0.03, 0.04], 0.05) == pytest.approx(0.05904555)
