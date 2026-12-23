"""Finite posterior, rejection and replay checks for continuous survival ties."""

from __future__ import annotations

import itertools
import math
from decimal import Decimal, localcontext
from typing import Any

import numpy as np
import pytest

from cleverly.sensitivity import _simulated_confounding_continuous as cc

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
