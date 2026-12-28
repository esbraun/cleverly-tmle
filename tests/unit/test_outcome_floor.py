"""The outcome floor of ``submodel_alpha="auto"``: the rule, the solution check and the label.

A logistic targeting step clips the predictions it starts from.  A fixed margin is a share of
the declared outcome range, so it biases a mean that is small against that range.  These tests
hold the margin to the size of the outcomes, on every group with a mean of its own.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from cleverly.fluctuation import _score
from cleverly.fluctuation._score import finite_root, separated_rows
from cleverly.utils.bounds import (
    LOGIT_GUARD,
    OUTCOME_FLOOR_CAP,
    OutcomeFloor,
    combined_floor,
    resolve_hazard_floors,
    resolve_outcome_floor,
)

ONE = 1.0 - OUTCOME_FLOOR_CAP


def rate(y: np.ndarray, q: np.ndarray, w: np.ndarray) -> float:
    """The rule of the plan, written out."""
    events = np.sum(w * y) ** 2 / np.sum((w * y) ** 2)
    size = min(np.sqrt(np.sum(w**2 * y**2)), np.sqrt(np.sum(w**2 * (y - q) ** 2)))
    return float(size / (np.sum(w) * max(1.0, np.log(events))))


def small_outcomes(n: int = 400, seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    y = rng.gamma(4.0, 1.0, n) * 1e-5
    return y, np.full(n, 4e-5), rng.uniform(0.5, 2.0, n), rng.uniform(size=n) < 0.3


class TestTheRule:
    def test_the_floor_is_the_smallest_rate_over_the_groups(self) -> None:
        y, q, w, arm = small_outcomes()
        y = np.where(arm, y / 50.0, y)
        floor = resolve_outcome_floor("auto", y, q, w, groups=[arm, ~arm])
        rates = [rate(y[g], q[g], w[g]) for g in (arm, ~arm)]
        assert rates[0] < rates[1] < OUTCOME_FLOOR_CAP
        assert floor.lower == pytest.approx(rates[0], rel=1e-12)
        # The residual term binds at the ceiling, because the outcomes vary by about 1e-5.
        ceiling = min(rate(1.0 - y[g], 1.0 - q[g], w[g]) for g in (arm, ~arm))
        assert 1.0 - floor.upper == pytest.approx(ceiling, rel=1e-6)
        assert not floor.every_step

    def test_the_mirrored_outcome_mirrors_the_interval(self) -> None:
        y, q, w, arm = small_outcomes()
        floor = resolve_outcome_floor("auto", y, q, w, groups=[arm, ~arm])
        mirror = resolve_outcome_floor("auto", 1.0 - y, 1.0 - q, w, groups=[arm, ~arm])
        assert mirror.lower == pytest.approx(1.0 - floor.upper, rel=1e-6)
        assert 1.0 - mirror.upper == pytest.approx(floor.lower, rel=1e-9)

    def test_integer_weights_give_the_mean_of_repeated_rows_and_their_own_event_count(self) -> None:
        y, q, _, _ = small_outcomes(60)
        w = np.random.default_rng(1).integers(1, 4, 60).astype(float)
        floor = resolve_outcome_floor("auto", y, q, w, groups=[np.ones(60, bool)])
        assert floor.lower == pytest.approx(rate(y, q, w), rel=1e-12)
        assert floor.events == pytest.approx(
            min(np.sum(w * v) ** 2 / np.sum((w * v) ** 2) for v in (y, 1.0 - y)), rel=1e-12
        )

    def test_bootstrap_counts_are_frequencies_and_not_weights(self) -> None:
        y, q, w, _ = small_outcomes(80)
        counts = np.random.default_rng(2).integers(0, 4, 80).astype(float)
        rows = np.repeat(np.arange(80), counts.astype(int))
        counted = resolve_outcome_floor("auto", y, q, w, groups=[np.ones(80, bool)], counts=counts)
        repeated = resolve_outcome_floor(
            "auto", y[rows], q[rows], w[rows], groups=[np.ones(rows.size, bool)]
        )
        assert counted.lower == pytest.approx(repeated.lower, rel=1e-12)
        assert counted.events == pytest.approx(repeated.events, rel=1e-12)
        weighted = resolve_outcome_floor("auto", y, q, w * counts, groups=[np.ones(80, bool)])
        assert counts.max() > 1 and weighted.lower != pytest.approx(counted.lower, rel=1e-3)

    def test_the_residual_term_lowers_the_floor_of_a_nearly_fixed_outcome(self) -> None:
        rng = np.random.default_rng(3)
        q = np.where(rng.uniform(size=500) < 0.5, 2e-4, 0.4)
        noisy = resolve_outcome_floor(
            "auto", q + rng.normal(0, 1e-6, 500), q, np.ones(500), groups=[np.ones(500, bool)]
        )
        exact = resolve_outcome_floor("auto", q, q, np.ones(500), groups=[np.ones(500, bool)])
        assert LOGIT_GUARD < noisy.lower < 1e-7
        assert exact.lower == LOGIT_GUARD and exact.upper == 1.0 - LOGIT_GUARD

    @pytest.mark.parametrize("value", [0.0, 1.0])
    def test_a_group_without_events_is_skipped(self, value: float) -> None:
        y = np.full(50, value)
        floor = resolve_outcome_floor(
            "auto", y, np.full(50, 0.5), np.ones(50), groups=[np.ones(50, bool)]
        )
        assert floor.lower == OUTCOME_FLOOR_CAP if value == 0.0 else floor.upper == ONE
        assert np.isfinite(floor.lower) and np.isfinite(floor.upper)

    def test_the_cap_binds_and_every_interval_stays_inside_it(self) -> None:
        rng = np.random.default_rng(4)
        for _ in range(200):
            n = int(rng.integers(2, 60))
            y = rng.uniform(size=n) ** rng.integers(1, 40)
            q = rng.uniform(-0.2, 1.2, n)
            floor = resolve_outcome_floor(
                "auto", y, q, rng.exponential(size=n), groups=[rng.uniform(size=n) < 0.5] * 2
            )
            assert LOGIT_GUARD <= floor.lower <= OUTCOME_FLOOR_CAP
            assert LOGIT_GUARD * 0.999 <= 1.0 - floor.upper <= OUTCOME_FLOOR_CAP * (1 + 1e-9)

    def test_a_negative_scaled_mean_gives_the_cap(self) -> None:
        """A bounded node can hold a group whose rescaled mean is negative."""
        y = np.full(200, -0.05)
        y[:3] = 0.4
        floor = resolve_outcome_floor(
            "auto", y, np.full(200, 0.3), np.ones(200), groups=[np.ones(200, bool)]
        )
        assert (floor.lower, floor.upper) == (OUTCOME_FLOOR_CAP, ONE)

    def test_a_number_is_the_fixed_pair_and_clips_every_step(self) -> None:
        y, q, w, arm = small_outcomes()
        floor = resolve_outcome_floor(0.9995, y, q, w, groups=[arm])
        assert (floor.lower, floor.upper) == (1.0 - 0.9995, 0.9995)
        assert floor.every_step
        assert floor.step(np.array([0.0]))[0] == 1.0 - 0.9995

    def test_a_continued_floor_moves_nothing(self) -> None:
        floor = OutcomeFloor(1e-4, 1.0 - 1e-4)
        p = np.array([1e-9, 0.5, 1.0 - 1e-9])
        assert np.array_equal(floor.start(p), [1e-4, 0.5, 1.0 - 1e-4])
        assert np.array_equal(floor.continued().start(p), p)
        assert np.array_equal(floor.step(p), p)

    def test_the_combined_floor_is_the_widest(self) -> None:
        first = OutcomeFloor(1e-4, 0.999, events=5.0, moved=1.0, few_events=True)
        second = OutcomeFloor(1e-5, 0.99, events=50.0)
        both = combined_floor([first, second], [1, 3])
        assert (both.lower, both.upper, both.events) == (1e-5, 0.999, 5.0)
        assert both.few_events and both.moved == pytest.approx(0.25)


class TestTheLabel:
    def floor(self, y: np.ndarray, q: np.ndarray) -> OutcomeFloor:
        return resolve_outcome_floor("auto", y, q, np.ones(y.size), groups=[np.ones(y.size, bool)])

    def test_few_events_behind_small_predictions(self) -> None:
        y = np.zeros(5000)
        y[:5] = 1.0
        assert self.floor(y, np.full(5000, 1e-3)).few_events is False
        assert self.floor(y, np.full(5000, 1e-4)).few_events
        assert self.floor(1.0 - y, np.full(5000, 1.0 - 1e-4)).few_events
        y[:30] = 1.0
        assert self.floor(y, np.full(5000, 1e-4)).few_events is False

    def test_few_residuals_behind_small_predictions(self) -> None:
        """Rows with means at either end, fitted exactly but for one row in each group."""
        rng = np.random.default_rng(5)
        q = np.where(rng.uniform(size=20000) < 0.5, 5e-5, 1.0 - 5e-5)
        y = np.where(q < 0.5, 0.0, 1.0)
        y[np.flatnonzero(q < 0.5)[0]] = 1.0
        y[np.flatnonzero(q > 0.5)[0]] = 0.0
        floor = self.floor(y, q)
        assert floor.events > 1000 and floor.few_events

    def test_a_heavy_tailed_cost_with_many_residuals_keeps_its_label(self) -> None:
        rng = np.random.default_rng(6)
        x = rng.normal(size=2000)
        y = np.exp(0.3 * x + rng.normal(size=2000)) / 1000.0
        fitted = np.polyval(np.polyfit(x, y, 1), x)
        assert self.floor(y, fitted).few_events is False


class TestTheHazardRule:
    def test_each_horizon_reads_the_visits_up_to_it(self) -> None:
        rng = np.random.default_rng(7)
        n, visits = 40000, 3
        risk = np.array([5e-4, 0.02, 0.05])
        events = (rng.uniform(size=(n, visits)) < risk).astype(float)[:, :, None]
        initial = np.broadcast_to(risk[None, :, None], events.shape)
        floors = resolve_hazard_floors("auto", events, initial, [np.ones((n, visits))], [1, 3])
        for floor, end in zip(floors, (1, 3), strict=True):
            y, q = events[:, :end, 0].ravel(), initial[:, :end, 0].ravel()
            assert floor.every_step
            assert floor.lower == pytest.approx(
                min(OUTCOME_FLOOR_CAP, rate(y, q, np.ones(y.size))), rel=1e-10
            )

    def test_the_ceiling_leaves_the_residual_term_out(self) -> None:
        n = 5000
        events = np.zeros((n, 1, 1))
        events[:20] = 1.0
        initial = np.full((n, 1, 1), 20 / n)
        floor = resolve_hazard_floors("auto", events, initial, [np.ones((n, 1))], [1])[0]
        assert floor.upper == ONE
        with_residuals = resolve_outcome_floor(
            "auto", events[:, 0, 0], initial[:, 0, 0], np.ones(n), groups=[np.ones(n, bool)]
        )
        assert with_residuals.upper > ONE


def has_finite_root(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> bool:
    """The same question by a linear program: a p inside (0, 1) with the score of y."""
    keep = (w > 0) & np.any(x != 0, axis=1)
    if not keep.any():
        return True
    x, y, w = x[keep], y[keep], w[keep]
    a = x.T * w
    n = y.size
    # Maximise the margin t with t <= p <= 1 - t and A p = A y.
    found = linprog(
        np.r_[np.zeros(n), -1.0],
        A_ub=np.block([[-np.eye(n), np.ones((n, 1))], [np.eye(n), np.ones((n, 1))]]),
        b_ub=np.r_[np.zeros(n), np.ones(n)],
        A_eq=np.c_[a, np.zeros(a.shape[0])],
        b_eq=a @ y,
        bounds=[(None, None)] * n + [(None, 0.5)],
    )
    return bool(found.status == 0 and -found.fun > 1e-7)


class TestFiniteRoot:
    def test_against_a_linear_program(self) -> None:
        rng = np.random.default_rng(8)
        seen = {True: 0, False: 0}
        for _ in range(400):
            n, k = int(rng.integers(3, 14)), int(rng.integers(1, 4))
            x = rng.normal(size=(n, k)) * (rng.uniform(size=(n, k)) < 0.6)
            if rng.uniform() < 0.3:
                x[:, 0] = np.abs(x[:, 0])
            y = (rng.uniform(size=n) < rng.uniform()).astype(float)
            if rng.uniform() < 0.2:
                y = np.where(rng.uniform(size=n) < 0.3, rng.uniform(size=n), y)
            w = rng.exponential(size=n) * (rng.uniform(size=n) < 0.8)
            expected = has_finite_root(x, y, w)
            seen[expected] += 1
            assert finite_root(x, y, w, np.full(n, 0.3)) is expected
        assert min(seen.values()) > 60

    @pytest.mark.parametrize("gap", [1e-3, 1e-6, 1e-8, 1e-10])
    @pytest.mark.parametrize("repeats", [1, 200])
    def test_rows_that_nearly_coincide_still_separate(self, gap: float, repeats: int) -> None:
        x = np.repeat([[1.0, 1.0], [1.0, 1.0 + gap]], repeats, axis=0)
        w, start = np.ones(len(x)), np.full(len(x), 0.5)
        mixed = np.tile([0.0, 1.0], repeats)
        for low in (0.0, 1.0):
            y = np.repeat([low, 1.0 - low], repeats)
            assert not finite_root(x, y, w, start)
            assert np.all(separated_rows(x, y, w))
        if repeats > 1:
            assert finite_root(x, mixed, w, start)

    def test_a_column_of_mixed_sign_has_a_root_when_every_outcome_is_zero(self) -> None:
        x = np.array([[1.0], [-1.0], [2.0]])
        assert finite_root(x, np.zeros(3), np.ones(3), np.full(3, 0.2))
        assert not finite_root(np.abs(x), np.zeros(3), np.ones(3), np.full(3, 0.2))

    def test_a_repeated_column_needs_no_search(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The solve drops a direction that moves no row, which separates nothing."""
        rng = np.random.default_rng(3)
        x = rng.normal(size=(300, 2))
        x = np.column_stack([x, x.sum(axis=1)])
        y = rng.binomial(1, 0.4, 300).astype(float)
        monkeypatch.setattr(_score, "separated_rows", None)
        assert finite_root(x, y, np.ones(300), np.full(300, 0.4))

    def test_a_tiny_mean_has_a_root(self) -> None:
        y = np.random.default_rng(9).gamma(4.0, 1.0, 300) * 1e-8
        assert finite_root(np.ones((300, 1)), y, np.ones(300), np.full(300, 5e-4))
