"""Conditional design boundaries, with invented readings only."""

import numpy as np
import pytest

from tests.canonical.level_means.study import N, passes, worst


@pytest.mark.parametrize("cell,needed", [(1, 1871), (3, 3724)])
def test_coverage_and_width(cell, needed):
    rows = np.zeros((N[cell], 8))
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


def test_oracle():
    assert worst([0.19, 0.0001], 0.05) == pytest.approx(0.18525)
    assert worst([0.03, 0.04], 0.05) == pytest.approx(0.05904555)
