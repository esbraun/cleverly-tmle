"""Storage and level-specific predictions for the policy variance check."""

from types import SimpleNamespace

import numpy as np

from cleverly.longitudinal.data import _MixedLevels
from cleverly.longitudinal.hazard import _initial_predictions


def test_mixed_node_reads_the_observed_slot_without_level_labels():
    data = SimpleNamespace(treatment_levels=(_MixedLevels("dose", 1),))
    inputs = SimpleNamespace(
        n=2, observed_match=None, observed=np.array([0, 0]), cells=np.array([[0, 1], [1, 0]])
    )
    hazards = np.array([[0.2, 0.7], [0.8, 0.3]])[:, None, :, None]
    (first,) = _initial_predictions(data, inputs, hazards, 0, 1, 0)
    np.testing.assert_array_equal(first, [[0.2], [0.8]])


def test_held_rows_keep_their_own_arm_at_the_second_visit():
    data = SimpleNamespace(treatment_levels=((0, 1), ()))
    inputs = SimpleNamespace(n=2, observed_match=None, observed=np.array([1, 0]), cells=None)
    hazards = np.array([[[0.1, 0.2], [0.3, 0.7]], [[0.2, 0.4], [0.8, 0.1]]])[..., None]
    first, last = _initial_predictions(data, inputs, hazards, 0, 2, 0)
    np.testing.assert_array_equal(last, [[0.7], [0.8]])
    np.testing.assert_allclose(first, [[0.37, 0.76], [0.84, 0.46]])


def test_each_path_visit_uses_its_own_levels_and_prefix():
    data = SimpleNamespace(treatment_levels=((0, 1), (0, 1, 2)))
    paths = tuple(np.array([[a, b]]) for a in range(2) for b in range(3))
    inputs = SimpleNamespace(
        n=1,
        observed_match=np.array([[[False] * 3 + [True] * 3, [False] * 5 + [True]]]),
        q=np.array([[[0.1, 0.2, 0.1, 0.2, 0.1, 0.3]]]),
        _paths=paths,
    )
    hazards = np.array([[[0.1] * 3 + [0.2] * 3, [0.2, 0.4, 0.6, 0.3, 0.5, 0.9]]])[..., None]
    first, last = _initial_predictions(data, inputs, hazards, 0, 2, 0)
    np.testing.assert_allclose(first, [[0.46, 0.2 + 0.8 * (0.38 / 0.6)]])
    np.testing.assert_array_equal(last, [[0.3, 0.5, 0.3 * 0.9 / 0.3]])


def test_the_record_term_counts_the_held_panel_once():
    from dataclasses import replace

    from cleverly.longitudinal import _memory_guard as guard
    from tests.unit import _longitudinal_memory_guard_support as support

    case = {"est": "hz_point", "T": 3, "H": 3, "R": 2, "J": 2, "folds": 1}
    n = 400
    with support.captured_counts() as counts:
        result = support.build(case, n)[1]()
    c = counts[0]
    # Two levels, then two identity nodes. The two causes share designs.
    index_and_outcomes = 8 * n * (1 + 3 * 2)
    node = n * (3 + 8 * (1 + 4 + 2))
    orders = 8 * n * 2 * (4 + 2)
    constants = 8 * (2 * 2 + 2 * 2)
    scores = 8 * n * 2 * (1 + 2 + 3)
    predictions = 8 * n * 2 * (2 + 3 + 4)
    expected = index_and_outcomes + node + orders + constants + scores + predictions
    assert c.record_bytes == expected
    bare = guard.predict(replace(c, record_bytes=0))
    assert guard.predict(c).draw == bare.draw + expected
    records = [e._record for e in result.estimates.values() if e._record is not None]
    a = max(records, key=lambda r: len(r.chances))
    b = next(r for r in records if r is not a and r.population.target == a.population.target)
    assert a.population is b.population
    assert a.chances[1] is b.chances[1]
    assert np.shares_memory(a.predictions[0], b.predictions[0])
    assert np.shares_memory(a.residuals[0], b.residuals[0])
    assert all(r.population.nodes[0] is a.population.nodes[0] for r in records)
    assert all(r.chances[0].strides[0] == 0 for r in records)
