r"""The variance that rows of one outcome value leave out, on hand-built blocks (X343).

An estimate reads the rows with the largest loadings.  When they all have one outcome value their
residuals are near 0 whatever the noise is, so the reported variance leaves them out.  These tests
hold the arithmetic of :mod:`cleverly.inference._silent_outcomes`; whole fits are in
``test_silent_outcome_routes.py``.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import numpy as np
import pytest

from cleverly.inference._silent_outcomes import (
    WITHHELD_SHARE,
    OutcomeRows,
    one_value_parts,
    outcome_block,
    silent_variances,
)

ONE = np.ones(1)


def block(
    loading: Any,
    outcome: Any,
    *,
    scale: Any = None,
    variance: float = 1.0,
    squares: Any = None,
    parts: Any = None,
    cause: int = 0,
) -> OutcomeRows:
    """A block whose rows are the entries of ``loading``, one column a coefficient.

    Without ``squares`` the residuals are too large to offset less than the outcomes do.
    """
    eta = np.asarray(loading, dtype=float)
    eta = eta[:, None] if eta.ndim == 1 else eta
    held = None if parts is None else np.asarray(parts, dtype=float).reshape(eta.shape)
    size = np.ones(len(eta)) if scale is None else np.asarray(scale, dtype=float)
    y = np.asarray(outcome, dtype=float)
    far = np.full(y.size, 1e6 * (1.0 + np.ptp(y)) ** 2) if squares is None else squares
    rows = np.ones(len(eta), bool)
    return outcome_block(eta, size, y, np.asarray(far), variance, held, rows, cause=cause)


def hidden(*blocks: OutcomeRows, a: Any = ONE) -> float:
    return float(silent_variances(blocks, np.asarray(a, dtype=float))[0])


def group(size: int, rest: int, *, events: int = 0, low: float = 0.0) -> tuple[Any, Any]:
    """``size`` rows of loading 1 with ``events`` ones, beside ``rest`` rows that alternate."""
    eta = np.r_[np.ones(size), np.full(rest, low)]
    return eta, np.r_[np.ones(events), np.zeros(size - events), np.arange(rest) % 2]


# ------------------------------------------------------------------ by hand


def test_three_blocks_net_to_their_hand_value() -> None:
    """A silent block, a varying one and one of a single value, 12 rows each.

    Row 5 of the first block is on the other side and has a part along a silent direction.  Row 0
    has one too, and is in the silent leading set, so its part does not count again.
    """
    mixed = np.arange(8) % 2
    parts = np.zeros(12)
    parts[[0, 5]] = [0.9, -0.5]
    first = np.r_[np.ones(4), np.full(8, -0.1)], np.r_[np.zeros(4), 1 - mixed]
    second = np.r_[np.full(4, 0.5), np.full(8, -0.1)], np.r_[1, 0, 0, 0, mixed]
    third = np.r_[np.ones(3), np.zeros(9)], np.zeros(12)
    blocks = (
        block(*first, variance=0.2, parts=parts),
        block(*second, variance=0.25),
        block(*third, variance=0.1),
    )
    # Four rows of 0 at a loading of 1: the smaller of .2 and 3 / 4.  Three more at .1.
    missing = 0.2 * 4 + 0.1 * 3
    # Four rows with one event at a loading of .5, against a variance of 5/12 times 7/12.
    far = np.array([0.75, 0.25, 0.25, 0.25]) ** 2
    excess, noise = 0.25 * np.sum(far - 35 / 144), np.sum((0.25 * far) ** 2)
    assert excess < 0.0
    up = missing - max(0.0, excess + np.sqrt(noise))
    # The other side: one row of .5, and two sets that vary with eight rows each.
    excess = 0.08 * (0.25 - 32 / 144) + 0.08 * (0.25 - 35 / 144)
    down = 0.2 * 0.25 - (excess + np.sqrt(16 * 0.0025**2))
    assert hidden(*blocks) == pytest.approx(up + down, rel=1e-12)
    assert hidden(*blocks, a=[-1.0]) == pytest.approx(up + down, rel=1e-12)


def test_a_silent_group_counts_by_the_rule_of_three() -> None:
    """The rate of other values among ``m`` equal rows is at most about ``3 / m``."""
    small, large = block(*group(6, 594)), block(*group(500, 100))
    # Every other row is one unit away, and the block's variance of 1 bounds the first.
    assert hidden(small) == pytest.approx(3.0)
    assert hidden(block(*group(6, 594), variance=0.25)) == pytest.approx(1.5)
    assert hidden(large) == pytest.approx(3.0)
    # The distance is that of the values that occur: rows of 4 beside rows of 1 and 5.
    eta = group(6, 10)[0]
    assert hidden(block(eta, np.r_[np.full(6, 4.0), np.tile([1.0, 5.0], 5)], variance=9.0)) == (
        pytest.approx(3.0 * (9.0 + 1.0) / 2)
    )


def test_one_event_shows_that_the_outcome_varies() -> None:
    assert hidden(block(*group(24, 300, events=1))) == 0.0
    # Any other value is one, however near.  A rounding error of one value is not.
    eta, y = group(24, 300)
    y[:24] = 0.1 + 0.2
    y[1] = 0.3
    assert hidden(block(eta, y)) > 0.0
    y[1] = 0.3001
    assert hidden(block(eta, y)) == 0.0


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("shift", [0.0, 7.0])
def test_the_units_and_the_origin_of_the_outcome_do_not_enter(unit: float, shift: float) -> None:
    rng = np.random.default_rng(0)
    eta, y = np.r_[np.ones(10), rng.uniform(-0.1, 0.1, 90)], np.r_[np.full(10, 3.0), rng.random(90)]
    parts = np.where(np.arange(100) == 40, eta, 0.0)
    plain = hidden(block(eta, y, parts=parts))
    moved = hidden(block(eta, unit * (y + shift), parts=parts, variance=unit**2))
    assert plain > 0.0
    assert moved == pytest.approx(unit**2 * plain, rel=1e-6)


def test_the_order_of_the_rows_does_not_enter() -> None:
    rng = np.random.default_rng(1)
    eta = np.r_[rng.uniform(0.9, 1.0, 30), rng.uniform(-0.2, 0.2, 170)]
    y = np.r_[np.zeros(30), rng.integers(0, 2, 170)]
    expected = hidden(block(eta, y))
    assert expected > 0.0
    for _ in range(5):
        order = rng.permutation(200)
        assert hidden(block(eta[order], y[order])) == pytest.approx(expected, rel=1e-12)


# ------------------------------------------------------------------ the leading set


def test_the_sides_are_read_apart() -> None:
    """Events in the rows that push down say nothing about the rows that push up."""
    eta = np.r_[np.ones(20), -np.ones(20), np.zeros(60)]
    y = np.r_[np.zeros(20), np.arange(80) % 2]
    assert hidden(block(eta, y)) == pytest.approx(3.0)
    assert hidden(block(-eta, y)) == pytest.approx(3.0)


@pytest.mark.parametrize("low", [0.05, 0.2])
def test_an_event_counts_whatever_its_weight_is(low: float) -> None:
    """The row with the event has the smallest weight, and so the smallest weighted loading."""
    eta, y = group(24, 200, events=1)
    weight = np.ones(224)
    weight[0] = low
    assert hidden(block(eta * weight, y, scale=weight)) == 0.0
    # Read with its weight the event leaves the leading set, and the others share one value.
    assert hidden(block(eta * weight, y)) > 0.0


def test_an_event_in_a_row_that_looks_like_the_others_counts() -> None:
    """The .9 of the sum of squares alone would leave out the row of the smallest loading."""
    eta = np.r_[np.linspace(0.85, 1.0, 24), np.zeros(100)]
    y = np.r_[1.0, np.zeros(23), np.arange(100) % 2]
    assert hidden(block(eta, y)) == 0.0
    # A pinned limit: an event at a loading well below the others does not count.
    eta[0] = 0.5
    assert hidden(block(eta, y)) > 2.0


def test_equal_loadings_at_the_edge_are_read_together() -> None:
    """Ten rows tie at .8 of the smallest loading that the .9 needs, one of them with the event."""
    rng = np.random.default_rng(2)
    eta, y = np.r_[np.ones(20), np.full(10, 0.8)], np.r_[np.zeros(29), 1.0]
    eta, y = np.r_[eta * 0.3, np.zeros(60)], np.r_[y, np.arange(60) % 2]
    for unit in (1.0, 3.7, 1e-5):
        for _ in range(5):
            order = rng.permutation(90)
            # Without the event's row the set would be silent.
            assert hidden(block(unit * eta[order], y[order])) == 0.0


@pytest.mark.parametrize(("equal", "silent"), [(0, False), (1, False), (9, True)])
def test_one_row_alone_is_silent_only_when_its_value_is_common(equal: int, silent: bool) -> None:
    """One row always has one value.  A cost of 0 that a tenth of the rows have does say more."""
    rng = np.random.default_rng(3)
    eta = np.r_[10.0, np.full(99, 0.2)]
    y = np.r_[0.0, np.zeros(equal), rng.normal(5.0, 1.0, 99 - equal)]
    assert (hidden(block(eta, y)) > 0.0) is silent


def test_two_rows_that_round_to_one_value_are_not_silent() -> None:
    rng = np.random.default_rng(4)
    eta, y = np.r_[8.0, 8.0, np.full(498, 0.1)], np.r_[1.23, 1.23, rng.normal(size=498)]
    assert hidden(block(eta, y)) == 0.0


def test_rounding_of_a_cancelled_block_is_no_loading() -> None:
    """Two coefficients cancel in the second block to a rounding error, whose sign is chance."""
    eta, y = group(20, 80, events=3)
    first = block(np.column_stack([eta, eta]), y)
    noise = np.where(np.arange(100) < 20, 1e-16, 0.0)
    second = block(np.column_stack([np.ones(100) * 0.3, -0.3 + noise]), group(20, 80)[1])
    third = block(np.column_stack([eta, np.zeros(100)]), y)
    assert hidden(first, second, third, a=[1.0, 1.0]) == 0.0
    assert hidden(second, a=[1.0, 1.0]) == 0.0
    assert hidden(second, a=[0.0, 0.0]) == 0.0


# ------------------------------------------------------------------ a separated top group


def _doses(top: Any, rest: float, *, event: int | None = None) -> tuple[Any, Any]:
    """High doses ``top`` without an event but at ``event``, beside 300 spread up to ``rest``."""
    low = np.linspace(0.0, rest, 300)
    y = np.r_[np.zeros(len(top)), np.arange(300) % 2]
    if event is not None:
        y[event] = 1.0
    return np.r_[top, low], y


def test_a_group_set_off_by_a_gap_is_read_alone() -> None:
    top = np.linspace(0.9, 1.0, 24)
    eta, y = _doses(top, 0.3)
    # The low doses hold a third of the sum of squares, so the leading set has some and varies.
    assert hidden(block(eta, y)) > 0.0
    assert hidden(block(*_doses(top, 0.3, event=5))) == 0.0


def test_a_few_rows_above_the_group_do_not_hide_it() -> None:
    """The first gap lies below two rows at 2.  The one whose group qualifies is the second."""
    top = np.r_[2.2, 2.2, np.linspace(0.9, 1.0, 46)]
    assert hidden(block(*_doses(top, 0.35))) > 0.0
    assert hidden(block(*_doses(top, 0.35, event=30))) == 0.0


@pytest.mark.parametrize(
    "top",
    [
        [3.0, 3.0],  # two rows
        np.full(8, 1.0),  # under half of the sum of squares
    ],
    ids=["two rows", "a small part"],
)
def test_a_top_group_needs_three_rows_and_half_of_the_side(top: Any) -> None:
    assert hidden(block(*_doses(np.asarray(top), 0.3))) == 0.0


@pytest.mark.parametrize(("size", "seen"), [(2, False), (3, True)])
def test_three_rows_make_a_top_group(size: int, seen: bool) -> None:
    eta = np.r_[np.full(size, 10.0), np.full(4 * size, 5.0)]
    y = np.r_[np.zeros(size), np.arange(4 * size) % 2]
    calm = np.zeros(eta.size)
    assert (hidden(block(eta, y, squares=calm)) > 0.0) is seen


def test_a_group_without_a_gap_below_it_is_not_seen() -> None:
    """Pinned limits: a ratio of .55 is no gap, and ten rows between can fill one."""
    top = np.linspace(0.9, 1.0, 48)
    assert hidden(block(*_doses(top, 0.9 * 0.49))) > 0.0
    assert hidden(block(*_doses(top, 0.9 * 0.55))) == 0.0
    top = np.linspace(0.9, 1.0, 24)
    eta, y = _doses(top, 0.3)
    between = np.linspace(0.35, 0.85, 10)
    assert hidden(block(np.r_[eta, between], np.r_[y, np.arange(10) % 2])) == 0.0


@pytest.mark.parametrize("unit", [1.0, 0.1, 1 / 3, 7e5])
def test_exact_ties_of_the_top_group_do_not_turn_on_rounding(unit: float) -> None:
    """A step of exactly a half, and a group that holds exactly half of the side."""
    rng = np.random.default_rng(5)
    eta = np.r_[np.full(6, 10.0), np.full(24, 5.0), np.full(40, -1.0)]
    y = np.r_[np.zeros(6), np.arange(64) % 2]
    found = []
    for _ in range(6):
        order = rng.permutation(eta.size)
        # The same loadings as one product and as a sum, which round apart.
        value = unit * eta[order] if rng.random() < 0.5 else (unit * eta[order] / 3) * 3
        found.append(hidden(block(value, y[order])) / unit**2)
    assert min(found) > 0.0
    assert found == pytest.approx([found[0]] * 6, rel=1e-9)


def test_the_rest_of_the_leading_set_nets_a_silent_top_group() -> None:
    """Six rows at 10 without an event, and 30 at 5 of which half have one."""
    eta = np.r_[np.full(8, 10.0), np.full(30, 5.0)]
    y = np.r_[np.zeros(8), np.arange(30) % 2]
    spread = 15 / 38 * 23 / 38
    missing = 100.0 * 3.0
    excess = 30 * 25.0 * (0.25 - spread)
    noise = np.sqrt(30 * (25.0 * 0.25) ** 2)
    expected = missing - (excess + noise)
    assert hidden(block(eta, y)) == pytest.approx(expected, rel=1e-12)


# ------------------------------------------------------------------ nodes and causes


def test_an_early_node_offsets_a_late_one_only_up_to_its_noise() -> None:
    """Many events at node 1 are a higher risk there, and no sign of what node 2 hides."""
    early = block(*group(40, 960, events=16))
    late = block(*group(40, 960))
    eta, y = group(40, 960, events=16)
    noise = np.sqrt(np.sum((y[:40] - 0.4) ** 4))
    excess = 40 * (0.24 - np.var(y))
    assert excess < 0.0
    assert hidden(early, late) == pytest.approx(3.0 - max(0.0, excess + noise))
    # A rare outcome elsewhere makes the excess large, and the cap holds it at the noise.
    y[40:] = 0.0
    y[40] = 1.0
    capped = block(eta, y)
    assert 40 * (0.24 - np.var(y)) > noise
    thin = block(np.r_[np.full(40, 2.0), np.zeros(960)], group(40, 960)[1])
    assert hidden(capped, thin) == pytest.approx(4 * 3.0 - 2 * noise)


def test_silence_that_chance_explains_does_not_count() -> None:
    """Fifteen nodes of a dense group: two have no event by chance, unless they weigh the most."""
    rng = np.random.default_rng(6)
    nodes = []
    for node in range(15):
        y = rng.binomial(1, 0.05, 100).astype(float)
        y[0], y[:30] = 1.0, 0.0 if node in (4, 9) else y[:30]
        if node not in (4, 9):
            y[1:4] = 1.0
        nodes.append((np.r_[np.ones(30), np.zeros(70)], np.r_[y[:30], rng.binomial(1, 0.05, 70)]))
    nodes = [(eta, np.r_[y[:99], 1.0]) for eta, y in nodes]
    dense = [block(eta, y, variance=0.05) for eta, y in nodes]
    assert hidden(dense[4]) > 0.0
    assert hidden(*dense) == 0.0
    heavy = block(5.0 * nodes[4][0], nodes[4][1], variance=0.05)
    assert hidden(*dense, heavy) > 0.5 * hidden(heavy)


def test_a_cause_does_not_net_another() -> None:
    varying = group(30, 200, events=15)
    silent = group(10, 200)
    apart = hidden(block(*varying), block(*silent, cause=1))
    assert apart == pytest.approx(3.0)
    assert hidden(block(*varying), block(*silent)) < apart


def test_a_fitted_difference_between_two_cells_offsets_nothing() -> None:
    """A silent cell beside one with costs near 10: their distance is no noise."""
    eta = np.r_[np.ones(100), np.full(100, -1.0)]
    y = np.r_[np.zeros(50), np.tile([9.9, 10.1], 25), np.tile([9.9, 10.1], 50)]
    parts = np.r_[np.ones(50), np.zeros(150)]
    noise = np.r_[np.zeros(50), np.full(150, 0.01)]
    variance = float(noise.mean())
    settings: dict[str, Any] = {"variance": variance, "parts": parts}
    # The residuals leave the noise of the 50 costs, whose squares fall short of the variance
    # over the block when the silent rows are read with them.
    excess = 50 * (0.01 - variance) - 50 * variance
    explained = max(0.0, excess + 0.01 * np.sqrt(50))
    found = hidden(block(eta, y, squares=noise, **settings))
    assert found == pytest.approx(50 * variance - explained)
    assert found > 0.8 * 50 * variance


def test_a_silent_cell_does_not_offset_itself_beside_a_noisy_one() -> None:
    """The cell on its side has more noise than the block, so the residuals alone offset it all.

    Its own distance from that cell is no variation, so the outcomes offset nothing.
    """
    eta = np.r_[np.ones(100), np.full(100, -1.0)]
    y = np.r_[np.zeros(50), np.tile([8.0, 12.0], 25), np.tile([9.9, 10.1], 50)]
    noise = np.r_[np.zeros(50), np.full(50, 4.0), np.full(100, 0.01)]
    parts = np.r_[np.ones(50), np.zeros(150)]
    variance = float(noise.mean())
    settings: dict[str, Any] = {"squares": noise, "variance": variance}
    assert hidden(block(eta, y, parts=parts, **settings)) == pytest.approx(50 * variance)
    # Half of each silent loading lies along the direction: the other half still reads a level.
    half = hidden(block(eta, y, parts=parts / 2, **settings))
    assert half < 50 * variance / 4


def test_the_residuals_are_read_against_their_own_mean() -> None:
    """Rows of several cells hold the mean of their squares, whose mean is not the pooled one."""
    silent = block(*group(40, 960))
    eta, y = group(40, 960, events=2)
    y[:40] = np.arange(40) % 2
    squares = np.r_[np.full(40, 0.045), np.full(960, 0.04)]
    excess = 40 * (0.045 - float(squares.mean()))
    noise = 0.045 * np.sqrt(40)
    assert 0.0 < excess < noise
    for variance in (0.02, 0.0404, 0.06):
        found = hidden(silent, block(eta, y, squares=squares, variance=variance))
        assert found == pytest.approx(hidden(silent) - (excess + noise))


def test_the_smaller_reading_of_what_chance_explains_counts() -> None:
    """Residuals above those of the block, with no event above the share of the group."""
    early, late = group(40, 960, events=2), block(*group(40, 960))
    outcomes_alone = hidden(block(*early), late)
    squares = np.r_[np.full(40, 0.5), np.zeros(960)]
    assert hidden(block(*early, squares=squares, variance=0.02), late) == outcomes_alone > 0.0
    calm = block(*early, squares=np.full(1_000, 1e-6), variance=1e-6)
    assert hidden(calm, late) == pytest.approx(3.0, abs=1e-4)


# ------------------------------------------------------------------ combinations


def test_a_combination_reads_its_own_loadings() -> None:
    """Two silent loadings that cancel leave nothing, and two that add count four times."""
    eta, y = group(10, 100)
    pair = block(np.column_stack([eta, eta]), y)
    each = silent_variances((pair,), np.eye(2))
    assert each == pytest.approx([3.0, 3.0])
    assert hidden(pair, a=[1.0, -1.0]) == 0.0
    assert hidden(pair, a=[1.0, 1.0]) == pytest.approx(4 * 3.0)
    # The rows that another map reads are the mapped loadings, silent parts included.
    parts = np.zeros((110, 2))
    parts[60] = [0.5, 0.0]
    turn = np.array([[0.0, 2.0], [1.0, 1.0]])
    mixed = block(np.column_stack([eta, np.arange(110) / 200.0]), y, parts=parts)
    assert silent_variances((mixed.mapped(turn),), np.eye(2)) == pytest.approx(
        silent_variances((mixed,), turn)
    )


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_two_silent_rows_count_as_two_rows_whatever_cluster_holds_them(sign: float) -> None:
    """Pinned limit: with a correlation the sum is ``2 + 2 rho`` or ``2 - 2 rho`` times it."""
    eta = np.r_[1.0, sign, np.zeros(20)]
    y = np.r_[0.0, 0.0, np.arange(20) % 2]
    assert hidden(block(eta, y, variance=0.2)) == pytest.approx(0.4)


def test_a_record_holds_at_most_the_numbers_that_the_memory_guards_count() -> None:
    """Two columns, 540 rows of 0 that both have a silent part, and 60 distinct costs."""
    level = np.arange(600) % 2
    y = np.where(np.arange(600) < 540, 0.0, 1.0 + np.arange(600))
    held = block(np.eye(2)[level], y, parts=np.where(y[:, None] == 0.0, np.eye(2)[level], 0.0))
    arrays = [getattr(held, item.name) for item in fields(held)]
    numbers = sum(array.size for array in arrays if isinstance(array, np.ndarray))
    assert 600 * (2 * 2 + 3) < numbers <= 600 * (2 * 2 + 5)


def test_a_fit_without_a_silent_row_costs_nothing() -> None:
    assert hidden() == 0.0
    distinct = block(np.r_[np.ones(5), np.zeros(5)], np.arange(10.0))
    assert not distinct.repeats
    assert hidden(distinct) == 0.0
    empty = outcome_block(
        np.zeros((3, 1)), np.ones(3), np.zeros(3), np.zeros(3), 1.0, None, np.zeros(3, bool)
    )
    assert hidden(empty) == 0.0


# ------------------------------------------------------------------ silent directions


def _cells() -> tuple[Any, Any]:
    """Four levels of 10 rows, saturated, with no event at the last one."""
    level = np.repeat(np.arange(4), 10)
    y = np.where(level == 3, 0.0, np.arange(40) % 2)
    return np.eye(4)[level], y


def test_the_part_of_a_silent_cell_is_its_own_term() -> None:
    design, y = _cells()
    parts = one_value_parts(design, y)
    assert parts is not None
    expected = np.zeros((40, 4))
    expected[30:, 3] = 1.0
    assert parts == pytest.approx(expected, abs=1e-12)
    # Another basis of the same model has the same parts, term by term.
    basis = np.array([[1.0, 1, 1, 1], [0, 1, 0, 0], [0, 0, 1e4, 0], [0, 0, 0, 1e-4]]).T
    turned = one_value_parts(design @ basis, y)
    assert turned is not None
    assert turned == pytest.approx(expected @ basis, abs=1e-8)
    order = np.random.default_rng(7).permutation(40)
    assert one_value_parts(design[order], y[order]) == pytest.approx(expected[order], abs=1e-12)
    assert one_value_parts(design, np.arange(40) % 2) is None


def test_an_average_counts_the_cell_that_no_leading_set_shows() -> None:
    """The mean of four equal cells: each row has the same loading, and a quarter are silent."""
    design, y = _cells()
    loading = design / 10.0
    rows = block(loading, y, parts=one_value_parts(loading, y), variance=0.25)
    # Ten rows at .025 with a variance of .25, and three quarters with events beside them.
    a = np.full(4, 0.25)
    eta = 0.025
    far = (y - y.mean()) ** 2
    excess = eta**2 * np.sum(far - np.var(y))
    noise = eta**2 * np.sqrt(np.sum(far**2))
    missing = 10 * eta**2 * 0.25
    assert excess == pytest.approx(0.0, abs=1e-15)
    assert hidden(rows, a=a) == pytest.approx(max(0.0, missing - noise))
    assert hidden(rows, a=[0, 0, 0, 1]) == pytest.approx(10 * 0.1**2 * 0.25)
    assert hidden(rows, a=[1, 0, 0, 0]) == 0.0


def test_a_row_reads_a_silent_direction_with_its_part_alone() -> None:
    """Twelve modifiers and eight events: the events span no more than eight directions.

    Nearly every row reads a silent direction a little, and its whole loading is not silent.
    """
    rng = np.random.default_rng(8)
    n = 400
    regimen = np.arange(n) % 2
    design = np.column_stack([np.ones(n), regimen, rng.binomial(1, 0.2, (n, 12))])
    y = np.zeros(n)
    y[rng.choice(n, 8, replace=False)] = 1.0
    loading = design @ np.linalg.inv(design.T @ design)
    parts = one_value_parts(design, y)
    assert parts is not None
    parts = parts @ np.linalg.inv(design.T @ design)
    a = np.eye(14)[1]
    variance = float(np.var(y))
    reported = variance * np.sum((loading @ a) ** 2)

    def share(held: Any) -> float:
        missing = hidden(block(loading, y, parts=held, variance=variance), a=a)
        return missing / (missing + reported)

    assert share(parts) < WITHHELD_SHARE
    whole = np.where(np.any(np.abs(parts) > 1e-12, axis=1)[:, None], loading, 0.0)
    assert share(whole) > WITHHELD_SHARE
