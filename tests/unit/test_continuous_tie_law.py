"""Finite posterior, rejection and replay checks for continuous survival ties."""

from __future__ import annotations

import dataclasses
import itertools
import math
from decimal import Decimal, localcontext
from typing import Any

import numpy as np
import pytest

from cleverly.sensitivity import _simulated_confounding_continuous as cc
from tests.unit.test_simulated_confounding_continuous import _Step

Law = dict[frozenset[int], float]


def _oracle(column: Any, k: int) -> tuple[Law, Law, float, float]:
    """Sum over original cause labels directly, without sorting or group probabilities."""
    with localcontext() as context:
        context.prec = 80
        h = [Decimal(float(jump)) for jump in column]
        others = [i for i in range(len(h)) if i != k]
        absent = {i: (-h[i]).exp() for i in others}
        prior: Law = {}
        weighted = {}
        envelope = Decimal(0)
        for bits in itertools.product((False, True), repeat=len(others)):
            members = frozenset(itertools.compress(others, bits))
            mass = math.prod(1 - absent[i] if i in members else absent[i] for i in others)
            if not mass:
                continue
            prior[members] = float(mass)
            weighted[members] = mass * h[k] / (h[k] + sum(h[i] for i in members))
            largest = max((h[i] for i in members), default=Decimal(0))
            envelope += mass * h[k] / (h[k] + largest)
        z = sum(weighted.values())
        return (
            prior,
            {s: float(p / z) for s, p in weighted.items()},
            float(envelope),
            float(z / envelope),
        )


def _integrate(column: Any, k: int) -> tuple[Law, float, float]:
    """Integrate each group interval, suffix cell and acceptance interval of one trial."""
    order, probs, log_b = cc._tie_groups(column, k)
    active = [i for i, h in enumerate(column) if i != k and h > 0]
    assert list(order) == sorted(active, key=lambda i: -column[i])
    d = len(active)
    assert len(probs) == d + 1 and np.all(probs > 0)
    assert abs(math.fsum(probs) - 1) < 1e-12
    accepted: Law = {}
    for group, width in enumerate(probs):
        u = math.fsum(probs[:group]) + width / 2
        suffix = order[group:] if group else []
        for bits in itertools.product((False, True), repeat=len(suffix)):
            exp_draws = column[order].copy() + 1
            mass = width
            for j, included in enumerate(bits, start=group):
                jump = column[order[j]]
                if included:
                    exp_draws[j] = jump / 2
                    mass *= -math.expm1(-jump)
                else:
                    mass *= math.exp(-jump)
            args = column, k, order, probs, u, exp_draws
            selected, cut, success = cc._tie_trial(*args, 0.0)
            assert success and 1 / d <= cut <= 1
            assert len(set(selected)) == len(selected)
            members = frozenset(selected)
            # Probe the adjoining faces of every suffix cell as well as its interior.
            # For each free cause the two possible bits put the draw immediately
            # below its jump and exactly on it, respectively.
            edges = column[order].copy()
            expected = {order[group - 1]} if group else set()
            for j, included in enumerate(bits, start=group):
                if included:
                    expected.add(order[j])
                    edges[j] = math.nextafter(edges[j], 0.0)
            boundary, _, _ = cc._tie_trial(column, k, order, probs, u, edges, 0.0)
            assert set(boundary) == expected, "suffix cutoff"
            assert members == expected
            # Read the decision on both sides of the returned threshold.
            assert cc._tie_trial(*args, math.nextafter(cut, 0.0))[2]
            if cut < 1:
                assert not cc._tie_trial(*args, cut)[2]
            accepted[members] = accepted.get(members, 0.0) + mass * cut
    rate = math.fsum(accepted.values())
    return {s: p / rate for s, p in accepted.items()}, math.exp(log_b), rate


def _check_law(actual: Law, target: Law) -> None:
    assert actual.keys() == target.keys()
    assert abs(math.fsum(actual.values()) - 1) < 1e-12
    for members, p in target.items():
        assert actual[members] == pytest.approx(p, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    ("jumps", "k"),
    [
        ([0.7] * 5, 3),
        ([0.3, 1.2, 0.2, 2.0, 0.45], 0),
        ([0.0, 0.5, 1.7, 0.0, 0.3], 2),
        ([2.0, 3.0, 1e-10], 2),
        ([1e-20, 40.0], 0),
    ],
)
def test_accepted_sets_have_the_conditional_winner_law(jumps: list[float], k: int) -> None:
    column = np.array(jumps)
    _, target, b, rate = _oracle(column, k)
    actual, trial_b, trial_rate = _integrate(column, k)
    _check_law(actual, target)
    assert trial_b == pytest.approx(b, rel=1e-12, abs=0.0)
    assert trial_rate == pytest.approx(rate, rel=1e-12, abs=0.0)


def test_multigroup_boundaries_use_the_first_strictly_larger_cumulative_mass() -> None:
    column = np.array([0.25, 1.0, 0.5, 2.0])
    order = np.array([3, 2, 0])
    # Exact binary widths isolate the group choice from log normalization and
    # rounding. No suffix jumps, so each nonempty group names only its leader.
    probs = np.array([0.125, 0.5, 0.25, 0.125])
    groups = [[], [3], [2], [0]]
    for j, cut in enumerate((0.125, 0.625, 0.875)):
        for u, expected in (
            (math.nextafter(cut, 0.0), groups[j]),
            (cut, groups[j + 1]),
            (math.nextafter(cut, 1.0), groups[j + 1]),
        ):
            selected, _, _ = cc._tie_trial(column, 1, order, probs, u, np.full(3, 3.0), 0.0)
            np.testing.assert_array_equal(selected, expected)


def test_suffix_witness_detects_a_shortened_jump(monkeypatch: pytest.MonkeyPatch) -> None:
    column = np.array([0.25, 1.0, 0.5, 2.0])
    _integrate(column, 1)
    trial = cc._tie_trial

    def shortened(
        h: Any, k: int, order: Any, probs: Any, u: float, draws: Any, accept: float
    ) -> Any:
        # Comparing E / 0.75 to h shortens the suffix cutoff to 0.75 h without
        # changing the jumps used for the group masses or acceptance probability.
        return trial(h, k, order, probs, u, draws / 0.75, accept)

    monkeypatch.setattr(cc, "_tie_trial", shortened)
    with pytest.raises(AssertionError, match="suffix cutoff"):
        _integrate(column, 1)


def test_law_witness_detects_share_mapping_and_support_errors() -> None:
    column = np.array([0.2, 0.0, 0.45, 2.0, 0.7])
    prior, target, _, _ = _oracle(column, 2)
    actual, _, _ = _integrate(column, 2)
    _check_law(actual, target)
    reversed_order = {3: 0, 4: 4, 0: 3}
    wrong_map = {frozenset(reversed_order[i] for i in s): p for s, p in actual.items()}
    absent_atom = {s | frozenset([1]): p for s, p in actual.items()}
    for mutant in (prior, wrong_map, absent_atom):
        with pytest.raises(AssertionError):
            _check_law(mutant, target)


def test_pair_uses_the_original_uniform_at_the_strict_empty_breakpoint() -> None:
    column = np.array([40.0, 0.0, 1e-20])
    _, target, _, _ = _oracle(column, 2)
    _, probs, _ = cc._tie_groups(column, 2)
    cut = probs[0]
    assert cut == pytest.approx(target[frozenset()], abs=1e-12)
    positions = np.array([math.nextafter(cut, 0), cut, math.nextafter(cut, 1)])
    tied = cc._tied_sets(np.tile(column[:, None], (1, 3)), 2, positions)
    np.testing.assert_array_equal(tied, [[False, True, True], [False] * 3, [True] * 3])


@pytest.mark.parametrize("column", [[0, 1], [1, -1], [1, np.nan], [np.inf, 1]])
def test_invalid_jumps_fail_the_draw(column: list[float]) -> None:
    with pytest.raises(ValueError, match="jump"):
        cc._tied_sets(np.array(column, dtype=float)[:, None], 0, np.array([0.2]))


def test_adjacent_columns_use_only_their_own_atoms() -> None:
    # >64 competitors next to disjoint pairs, a singleton and a continuous unit.
    jumps = np.zeros((69, 5))
    jumps[:, 0] = 1000.0
    jumps[[0, 68], 1] = 1000.0
    jumps[[67, 68], 2] = 1000.0
    jumps[68, 3] = 1.0
    expected = jumps > 0
    expected[68, 4] = True
    tied = cc._tied_sets(jumps, 68, np.full(5, 0.4))
    np.testing.assert_array_equal(tied, expected)


def test_overflowing_prefix_retains_a_positive_group_and_scaled_acceptance() -> None:
    column = np.array([1e308, 1e-20, 1e308, 1e308])
    order, probs, log_b = cc._tie_groups(column, 1)
    assert math.isfinite(log_b)
    np.testing.assert_array_equal(probs, [0, 1, 0, 0])
    for u in (0.0, math.nextafter(1.0, 0)):
        selected, cut, accepted = cc._tie_trial(column, 1, order, probs, u, np.ones(3), 0.5)
        np.testing.assert_array_equal(selected, [0, 2, 3])
        assert cut == pytest.approx(1 / 3, abs=1e-12)
        assert not accepted


@pytest.mark.parametrize("k", [0, 1])
def test_overflowing_weight_total_replays_the_conditioned_winner(k: int) -> None:
    raw = np.array([0.0, 0.5, math.nextafter(1, 0)])
    weights = np.full((2, 3), 1e308)
    pos = cc._condition_tie(weights, k, raw)
    assert np.all((pos >= k / 2) & (pos < (k + 1) / 2))
    assert pos[1] == k / 2 + 0.25
    np.testing.assert_array_equal(cc._tie_choice(weights, pos), np.full(3, k))


def test_collapsed_last_winner_interval_is_a_draw_error() -> None:
    weights = np.array([[1.0], [1e-20]])
    with pytest.raises(ValueError, match="winner"):
        cc._condition_tie(weights, 1, np.array([0.5]))
    with pytest.raises(ValueError):
        cc._tie_choice(weights, np.ones(1))


def test_rejections_redraw_every_variate_locally(monkeypatch: pytest.MonkeyPatch) -> None:
    # Three unit jumps against a unit winner. Group probabilities are proportional
    # to exp(-3), p/2, exp(-1)p/2 and exp(-2)p/2. Start with all three competitors,
    # then force the second group and exclude the last competitor on acceptance.
    jumps = np.ones((4, 2))
    positions = np.array([0.25, 0.75])
    neighbor = cc._tied_sets(jumps[:, 1:], 1, positions[1:])
    draws = iter([0.2, 0.9, 0.3, 0.8, 0.4, 0.7, 0.8, 0.2])
    suffixes = iter([[0.1] * 3, [0.2] * 3, [0.3] * 3, [0.1, 1.5, 1.5]])

    class Script:
        def random(self) -> float:
            return next(draws)

        def exponential(self, size: int) -> Any:
            assert size == 3
            return np.array(next(suffixes))

    original = cc._tie_rng
    seeds = []

    def stream(position: float) -> Any:
        seeds.append(position)
        return Script() if position == positions[0] else original(position)

    monkeypatch.setattr(cc, "_tie_rng", stream)
    tied = cc._tied_sets(jumps, 1, positions)
    assert seeds == list(positions)
    assert list(draws) == [] and list(suffixes) == []
    np.testing.assert_array_equal(tied[:, 0], [False, True, True, False])
    np.testing.assert_array_equal(tied[:, 1:], neighbor)


def test_dense_step_replay_needs_the_conditioned_tie_uniform() -> None:
    causes = tuple(_Step([2.0], [1000.0], [0.0, 0.0]) for _ in range(8))
    winners = np.array([1, 4, 7])
    n = len(winners)
    time = np.full(n, 2.0)
    design = np.ones((n, 2))
    models = cc.ReplayModels(causes, None, design, design[:, 1:])
    uniforms = np.random.default_rng(81723).random((len(causes) + 3, n))
    uniforms[-1] = 0.05  # A raw tie assigns every unit to cause zero.
    levels = cc.observed_levels(models, time, winners, uniforms.copy())
    repeated = cc.observed_levels(models, time, winners, uniforms.copy())
    np.testing.assert_array_equal(levels.tie, repeated.tie)
    np.testing.assert_array_equal(levels.cause, repeated.cause)
    args = np.ones(n), np.ones(n), np.zeros(n), np.zeros(len(causes))
    times, _ = cc.latent_draws(models, levels, *args)
    np.testing.assert_array_equal(times, np.full((8, n), 2.0))
    zero = cc.replay_cell(models, levels, time, winners, *args)
    np.testing.assert_array_equal(zero.time, time)
    np.testing.assert_array_equal(zero.cause_index, winners)
    raw = dataclasses.replace(levels, tie=uniforms[-1])
    mutated = cc.replay_cell(models, raw, time, winners, *args)
    np.testing.assert_array_equal(mutated.cause_index, np.zeros(n, dtype=int))


def test_set_seed_preserves_both_words_and_restarts_the_same_stream() -> None:
    positions = (0.0, 2.0**-53, 0.5, math.nextafter(1.0, 0))
    streams = [tuple(cc._tie_rng(u).random(4)) for u in positions]
    assert len(set(streams)) == len(positions)
    assert streams == [tuple(cc._tie_rng(u).random(4)) for u in positions]
