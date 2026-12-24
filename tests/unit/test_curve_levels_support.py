"""Exact Wave A support under the observed law, before drawing any study data.

Counts are expectations in a fixed-size sample or split. Empty-cell probabilities
are marginal binomial probabilities, not independent probabilities across histories.
The effective sizes use population moments of weights on retained rows.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from math import exp, log1p

import pytest

from cleverly.datasets import survival_point as law
from tests.studies.curve_levels import WAVE_A, Design

# Per 2,000: least retained history, least events in a history, total retained,
# total events. Independent direct enumeration, including L2 and L3 where present.
_COUNTS = {
    "survival": (
        (75, 4.506499, 2000, 220.816849),
        (61.113692, 4.337368, 1664.209151, 195.276718),
        (45.279828, 4.152187, 1374.823830, 171.280915),
        (33.013103, 3.951942, 1127.113898, 148.943386),
        (23.660624, 3.737956, 916.609390, 128.349959),
    ),
    "three_arm": (
        (62.5, 3.755416, 2000, 224.987998),
        (13.749451, 1.505688, 1642.722046, 235.737135),
        (4.724571, 0.480695, 1301.279973, 202.680765),
    ),
    "three_arm_s3": (
        (62.5, 3.755416, 2000, 224.987998),
        (52.060748, 3.614473, 1656.143866, 197.857325),
        (39.010313, 3.460155, 1361.548071, 172.577965),
    ),
}


@dataclass(frozen=True)
class _Cell:
    visit: int
    w1: int
    arm: int
    g: float
    retention: float
    observed: float
    events: float


def _histories(design: Design) -> Iterator[_Cell]:
    arms = 2 if design.law == "survival" else 3
    for x, y in product(range(2), range(4)):
        for a, g in enumerate(law.treatment_probabilities(x, y, arms=arms)[0]):
            # Keep branches with the same last L separate. Learners see the prefix.
            live = [(0, g / 8, 1.0)]
            for t in range(1, len(_COUNTS[design.law]) + 1):
                following = []
                for previous, mass, retention in live:
                    if design.law == "three_arm" and t > 1:
                        p = law._covariate(x, a, previous, None)
                        branches = ((0, 1 - p), (1, p))
                    else:
                        branches = ((0, 1.0),)
                    for current, probability in branches:
                        keep = 1.0 if t == 1 else 1 - law._dropout(a, x, y, current, None)
                        observed = mass * probability * keep
                        events = observed * law._hazard(t, a, x, y, current, arms, None)
                        yield _Cell(t, x, a, g, retention * keep, observed, events)
                        following.append((current, observed - events, retention * keep))
                live = following


def _assignment(plan: str, cell: _Cell) -> float:
    if plan == "policy":
        return (0.25, 0.25 + cell.w1 / 4, 0.5 - cell.w1 / 4)[cell.arm]
    if plan == "rule":
        return float(cell.arm == cell.w1)
    return float(plan == f"arm{cell.arm}")


@dataclass(frozen=True)
class _Support:
    histories: int
    min_retained: float
    min_events: float
    retained: float
    events: float
    effective: float
    max_empty: float
    max_no_events: float
    max_no_survivors: float


def _support(cells: list[_Cell], n: int, weighted: bool, plan: str | None) -> _Support:
    """Whole observed node or rows supporting a given held plan at that node."""
    supported = []
    first = second = 0.0
    for cell in cells:
        weight = 1 + cell.w1 / 2 if weighted else 1.0
        if plan is not None:
            weight *= _assignment(plan, cell) / (cell.g * cell.retention)
        if weight > 0:
            supported.append(cell)
            first += cell.observed * weight
            second += cell.observed * weight**2
    retained = min(c.observed for c in supported)
    events = min(c.events for c in supported)
    survivors = min(c.observed - c.events for c in supported)
    return _Support(
        len(supported),
        n * retained,
        n * events,
        n * sum(c.observed for c in supported),
        n * sum(c.events for c in supported),
        n * first**2 / second,
        exp(n * log1p(-retained)),
        exp(n * log1p(-events)),
        exp(n * log1p(-survivors)),
    )


@pytest.mark.parametrize("design", WAVE_A, ids=lambda d: d.slug)
def test_full_history_support(design: Design) -> None:
    cells = list(_histories(design))
    weighted = design.law == "survival"
    arms: tuple[int, ...] = (1025, 975) if weighted else (780, 600, 620)
    for a, expected in enumerate(arms):
        p = sum(c.observed for c in cells if c.visit == 1 and c.arm == a)
        assert design.n * p == pytest.approx(expected * design.n / 2000)
    # G17 fits all static plans even though it scores only the missing one.
    plans = tuple(f"arm{a}" for a in range(len(arms)))
    if design.law == "three_arm_s3":
        plans = ("arm0", "rule", "policy")
    evaluation = design.n // design.n_folds
    training = design.n - evaluation if design.n_folds > 1 else design.n
    table: dict[tuple[int, str, str | None], _Support] = {}
    for t, counts in enumerate(_COUNTS[design.law], 1):
        node = [c for c in cells if c.visit == t]
        paths = 2 ** (t - 1) if design.law == "three_arm" else 1
        assert len(node) == 8 * len(arms) * paths
        assert all(0 < c.events < c.observed and 0 < c.g * c.retention < 1 for c in node)
        for split, n in (("training", training), ("evaluation", evaluation)):
            whole = _support(node, n, weighted, None)
            table[t, split, None] = whole
            actual = (whole.min_retained, whole.min_events, whole.retained, whole.events)
            assert tuple(value * 2000 / n for value in actual) == pytest.approx(counts, abs=1e-6)
            assert (whole.effective < whole.retained - 1e-8) == weighted
            for plan in plans:
                s = _support(node, n, weighted, plan)
                table[t, split, plan] = s
                assert s.histories == (len(node) if plan == "policy" else 8 * paths)
                assert 0 < s.effective <= s.retained + 1e-8
                assert 0 < s.events < s.retained <= whole.retained
                assert s.max_empty == pytest.approx((1 - s.min_retained / n) ** n, abs=1e-14)
                assert s.max_no_events == pytest.approx((1 - s.min_events / n) ** n)
                assert s.max_empty <= s.max_no_survivors < s.max_no_events < 1
    # Diagnostic flags, never a gate. Less than one expected observation or
    # event in a history exposes empty or constant-response cells in sparse fits.
    empty = {
        (t, split) for (t, split, plan), s in table.items() if plan is None and s.min_retained < 1
    }
    sparse = {
        (t, split) for (t, split, plan), s in table.items() if plan is None and s.min_events < 1
    }
    expected_sparse = set()
    if design.law == "three_arm" and design.n == 2000:
        expected_sparse.update({(3, "training"), (3, "evaluation")})
        if design.n_folds == 5:
            expected_sparse.update({(1, "evaluation"), (2, "evaluation")})
    if design.n_folds == 5 and design.n == 16000:
        expected_sparse.add((3, "evaluation"))
    assert sparse == expected_sparse
    assert empty == ({(3, "evaluation")} if design.n_folds == 5 and design.n == 2000 else set())
