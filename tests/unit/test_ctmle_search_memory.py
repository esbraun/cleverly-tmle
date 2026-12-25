"""A point C-TMLE search holds a fixed number of row vectors, whatever its path's length (X140).

The selection folds are scored first, so the analysis path keeps the arrays of the selected
position alone; an indexed pass keeps those of its best candidate alone; and the pooled penalty
is accumulated fold by fold instead of read off a ``(positions, n, targets)`` curve. None of
this may move a result: every case of ``_ctmle_search_pins`` keeps the numbers it had before.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from tests.unit import _ctmle_search_pins as pins


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    return json.loads(pins.GOLDEN.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", list(pins.CASES))
def test_a_search_keeps_its_recorded_numbers(name: str, golden: dict[str, Any]) -> None:
    """Counts and selections are equal; numbers agree past any linear-algebra rounding."""
    found, expected = pins.record(pins.fit(name)), golden[name]
    assert found.keys() == expected.keys()
    for field in pins.EXACT_FIELDS:
        assert found.get(field) == expected.get(field), field
    assert found["estimates"].keys() == expected["estimates"].keys()
    for key, values in expected["estimates"].items():
        np.testing.assert_allclose(found["estimates"][key], values, rtol=1e-9, atol=1e-12)
    for field in (*pins.FLOAT_FIELDS, "draws"):
        if field in expected:
            np.testing.assert_allclose(found[field], expected[field], rtol=1e-9, atol=1e-12)
