"""Arithmetic witnesses for interval cautions, independent of estimator routing."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from cleverly._cautions import Caution, fold_cautions, merge, overlap_cautions
from cleverly.inference import thin_data as counts
from cleverly.inference.influence import ParameterEstimate, bound_hides


def test_limited_prefix() -> None:
    """Split a tie on each ranking. The two crossing blocks differ."""
    h = np.array([2.0, 4.0, 1.0, 0.5])
    g = np.array([0.125, 0.25, 0.5, 0.5])
    limited = np.array([0.25, 0.5, 0.5, 0.25])
    observation = np.array([1.0, 1.0, 2.0, 2.0])
    c = h / limited * observation
    rho = counts.stay_chance(np.array([1.0, 3.0]), np.array([0.5, 1.0]))
    assert rho == 0.8
    # Squared mass 16 followed by three 8s. Take 4/24 of that block.
    half = counts.half_weight_followers(c, g)
    assert half == pytest.approx(0.25 + (0.125 + 0.5 + 0.5) / 6)
    # First two expect .3 followers. Take .7/.8 of the remaining target.
    cluster = np.array([0, 0, 1, 1])
    curve = np.array([1.0, 1.0, -1.0, -1.0])
    nse = float(np.linalg.norm(np.bincount(cluster, weights=curve)))
    shift = counts.one_follower_shift(c, g, h, 1.0, nse, rho)
    assert shift == pytest.approx(7.3125 / math.sqrt(8))
    for wrong in (c * observation, h / g * observation):
        assert counts.half_weight_followers(wrong, g) != pytest.approx(half)
    assert counts.half_weight_followers(c, limited) != pytest.approx(half)
    assert counts.one_follower_shift(c, g, c * g, 1.0, nse, rho) != pytest.approx(shift)
    assert counts.one_follower_shift(c, g, h, 1.0, nse) != pytest.approx(shift)
    assert counts.one_follower_shift(c, limited, h, 1.0, nse, rho) != pytest.approx(shift)
    # Whole crossing block, or just the first tied row.
    assert half not in (g.sum(), 0.25 + 0.125 / 2)
    assert shift not in (h.sum() / nse, 7.375 / nse)
    assert counts.half_weight_followers(np.r_[60.0, np.full(950, 2.0)], np.full(951, 0.5)) == 13


def test_review_trial_order() -> None:
    """Eligible rows of the three strata at visit two."""
    g = np.repeat([0.125, 0.5, 0.5], [27, 33, 33])
    h = np.repeat([2.0, 4.0, 2.0], [27, 33, 33])
    c = h / g
    place = "always, visit 2"
    expected = Caution("thin_data", "poor_overlap", 11.30390625, 12, place)
    index = np.arange(g.size)
    for i in (index, index[::-1], index * 37 % g.size):
        half = counts.half_weight_followers(c[i], g[i])
        shift = counts.one_follower_shift(c[i], g[i], h[i], 1.0, 50.0)
        assert half == pytest.approx(11.30390625)
        actual = overlap_cautions(place, half, shift)
        assert actual == (expected,)
        assert actual[0].sentence() == expected.sentence()
        assert not overlap_cautions(place, 12.0, shift)


def test_one_follower_alone() -> None:
    """A precise mean can cross the shift line with many followers."""
    g = np.full(100, 0.5)
    c = 1 / g
    h = np.ones_like(c)
    half = counts.half_weight_followers(c, g)
    assert half == 25
    error = counts.unseen_error(np.array([-1.0, 1.0]), binary=False)
    assert error == 2
    assert counts.unseen_error(np.array([-1.0, 1.0]), binary=False, span=1.5) == 1.5
    shift = counts.one_follower_shift(c, g, h, error, 2.0)
    assert overlap_cautions("treated", half, shift, 0.02) == (
        Caution("thin_data", "poor_overlap", 2.0, 1.0, "treated", 0.02),
    )
    assert not overlap_cautions("treated", half, counts.one_follower_shift(c, g, h, error, 4.0))
    assert counts.one_follower_shift(c, g, h, 4.0, 2.0) != shift


def test_directional_limits() -> None:
    """An upper limit alone matters. The two signed errors can cancel."""
    g = np.array([0.25, 0.75])
    limited = np.full(2, 0.5)
    h = np.ones(2)
    q = np.array([0.2, 0.8])
    assert counts.limit_bias(h[1:], g[1:], limited[1:], q[1:], 1.0, 0.25) == pytest.approx(1.6)
    assert counts.limit_bias(h, g, limited, q, 1.0, 0.25) == pytest.approx(1.6)
    assert counts.limit_bias(h, g, limited, None, 2.0, 0.25) == 4.0
    assert counts.limit_bias(h, g, g, q, 1.0, 0.25) == 0.0
    assert not bound_hides(0.96, 0.7)
    assert counts.cumulative_bias(None, 1.0, 0.25, 0.7) == 0.7
    assert counts.cumulative_bias(np.array([0.1, 0.1]), 1.0, 0.25, 0.7) == 0.8
    assert counts.cumulative_bias(None, 1.0, 0.25, 0.0) == 0.0


def test_fold_and_event_counts() -> None:
    """Zero weight contributes no unit. Cluster totals enter before squaring."""
    assert counts.fold_rows(np.r_[np.ones(9), 0.0]) == 9
    assert counts.fold_rows(np.ones(10)) == 10
    assert counts.fold_rows(np.ones(10), np.repeat([0, 1], [4, 6])) == pytest.approx(100 / 52)
    sizes = np.full(10, 100.0)
    for k, fire in ((10, True), (20, True), (40, False)):
        ratio = counts.fold_split(np.tile([k, 100.0 - k], 5), sizes)
        assert ratio is not None and (ratio < 0.8649) == fire
    assert counts.fold_bias(np.array([1.0, 3.0]), np.array([1.0, 1.0])) == pytest.approx(
        math.sqrt(0.5)
    )
    assert counts.fold_bias(np.ones(2), np.ones(2)) == 0
    for n in (9, 10):
        y = np.r_[np.zeros(n), np.ones(100)]
        assert counts.rarer_events(y) == counts.rarer_events(1 - y) == n
    assert counts.tail_rows(np.array([3.0, -1.0, -1.0, -1.0])) == pytest.approx(12 / 7)
    assert counts.tail_rows(np.tile([1.0, -1.0], 5)) == 10


def test_degenerate_counts() -> None:
    """Empty, flat and deterministic inputs need no invented denominator."""
    empty = np.empty(0)
    assert counts.half_weight_followers(empty, empty) is None
    assert counts.one_follower_shift(empty, empty, empty, 1.0, 1.0) is None
    assert counts.fold_rows(empty) == counts.rarer_events(empty) == 0
    assert counts.fold_split(empty, empty) is None
    assert counts.tail_rows(empty) is None
    one = np.ones(1)
    zero = np.zeros(1)
    assert counts.fold_rows(one) == 1
    assert counts.tail_rows(one) == math.inf
    assert counts.half_weight_followers(one, one) == 0.5
    assert counts.half_weight_followers(one, zero) is None
    assert counts.one_follower_shift(one, zero, one, 1.0, 1.0) == 1
    assert counts.one_follower_shift(one, one, one, 1.0, 0.0) is None
    assert counts.limit_bias(one, one, zero, None, 2.0, 1.0) is None
    assert counts.stay_chance(one, zero) == 0


def test_worst_reading_by_place() -> None:
    """The shift line uses the reciprocal of the follower ratio."""
    a = Caution("thin_data", "poor_overlap", 6.0, 12.0, "control")
    b = Caution("thin_data", "poor_overlap", 3.0, 1.0, "control", 0.08)
    c = Caution("thin_data", "poor_overlap", 4.0, 12.0, "treated")
    assert merge([a, b, c]) == merge([b, a, c]) == (b, c)
    assert merge([a, c]) == (a, c)


def test_unavailable_and_zero_width_inference() -> None:
    """Reading counts leaves the retained point and its inference status alone."""
    flat = ParameterEstimate("mean", 0.5, np.zeros(2), 0.0, 2, 2)
    snapshot = flat.to_dict()
    place = "treated, fold 2"
    assert fold_cautions(place, counts.fold_rows(np.ones(1))) == (
        Caution("thin_data", "few_rows", 1.0, 10.0, place),
    )
    assert fold_cautions(place, counts.fold_rows(np.ones(10))) == ()
    assert flat.supplies_inference and flat.ci == (0.5, 0.5)
    np.testing.assert_equal(flat.to_dict(), snapshot)
    empty = replace(flat, inference="constant_arm_cell_plugin")
    assert counts.half_weight_followers(np.empty(0), np.empty(0)) is None
    assert not empty.supplies_inference and empty.psi == 0.5
    assert empty.inference == "constant_arm_cell_plugin"
    assert empty.support == flat.support
    coef = replace(flat, name="slope", variance=0.01, bound_ratio=0.96, omission_reach=0.7)
    assert coef.supplies_inference
    assert counts.cumulative_bias(None, 1.0, coef.std_error, coef.omission_reach) == 0.7


def test_near_ties_enter_together() -> None:
    """Within tolerance the whole block shares one fraction."""
    g = np.array([0.25, 0.75])
    h = np.array([2.0, 1.0])
    tied = np.array([1.0 + 5e-10, 1.0])
    distinct = np.array([1.0 + 2e-9, 1.0])
    # Use a later survival of one, and two copies to cross inside the block.
    for c, expected in ((tied, 3.0), (distinct, 4.0 + 2.0 / 3)):
        shift = counts.one_follower_shift(np.tile(c, 2), np.tile(g, 2), np.tile(h, 2), 1.0, 1.0)
        assert shift == pytest.approx(expected)
