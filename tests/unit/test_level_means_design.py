"""Conditional design boundaries, with invented readings only."""

from dataclasses import replace

import numpy as np
import pytest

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


def test_oracle():
    assert worst([0.19, 0.0001], 0.05) == pytest.approx(0.18525)
    assert worst([0.03, 0.04], 0.05) == pytest.approx(0.05904555)
