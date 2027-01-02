"""Independent units set the upper bound, even when no cell mass is available."""

import numpy as np
import pytest

from cleverly.longitudinal import sequential as seq


@pytest.mark.parametrize("m", [1, 5, 6])
@pytest.mark.parametrize("empty", [False, True])
def test_fallback(monkeypatch, m, empty):
    c = np.tile([1.0, 2.0], m) * (not empty)
    cell = seq.BoundaryCell(1, np.ones(len(c), bool), 0.0, 2, mass=c if empty else None)
    monkeypatch.setattr(seq, "boundary_cells", lambda fit: [cell])
    monkeypatch.setattr(seq, "boundary_coefficient", lambda fit, time: c)
    got = seq.boundary_loadings(
        [("a", object())],
        weights=np.ones_like(c),
        cluster=np.repeat(np.arange(m), 2),
        alpha=0.05,
        scale=3,
    )
    h = 1 - 0.025 ** (1 / m)
    p = min(0.5, h)
    factor = 18 * (not empty)
    assert got.nodes[0].bound == pytest.approx(h)
    np.testing.assert_allclose(got.decision[:, 0, 0], factor * np.sqrt(h * (1 - h)))
    np.testing.assert_allclose(got.loadings[:, 0, 0], factor * np.sqrt(p * (1 - p)))
