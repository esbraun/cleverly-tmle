"""Exact Wave A support under the observed law, before drawing any study data.

Counts are expectations in a fixed-size sample or split. Empty-cell probabilities
are marginal binomial probabilities, not independent probabilities across histories.
The effective sizes use population moments of weights on retained rows.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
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


# Per 2,000, by visit: minimum retained, event and survivor counts, total retained
# and event counts, then Kish effective size. Enumerated independently by full
# paths: for each W,A,L prefix multiply transitions and prior survival to get b
# (including 1/8 for W), and put d = g times cumulative retention, q = tilt times
# held plan probability. Observed mass is b*d. ESS/n = sum(b*q)^2 / sum(b*q*q/d).
_PLAN_COUNTS = {
    ("survival", "arm0"): (
        (
            81.2500000000,
            14.8220738093,
            66.4279261907,
            1025.0000000000,
            129.6774495624,
            882.5239060780,
        ),
        (
            61.1136920955,
            11.8964880824,
            49.2172040130,
            849.4211523342,
            114.0694511369,
            723.1980574910,
        ),
        (45.2798276920, 9.3960196959, 35.8838079961, 698.1556628548, 99.4331460541, 587.6326221065),
        (33.0131033564, 7.2950339429, 25.7180694135, 568.8590834195, 85.8501307148, 473.2566765630),
        (23.6606238604, 5.5614816027, 18.0991422577, 459.2657236839, 73.3807089273, 377.6157634504),
    ),
    ("survival", "arm1"): (
        (75.0000000000, 4.5064987631, 70.4935012369, 975.0000000000, 91.1393990837, 943.5375168489),
        (66.9688261751, 4.3373678625, 62.6314583126, 814.7879985063, 81.2072669098, 790.7481023909),
        (59.4998853970, 4.1521865836, 55.3476988133, 676.6681676002, 71.8477686920, 658.2480381985),
        (52.5803138727, 3.9519421473, 48.6283717254, 558.2548146806, 63.0932551126, 544.0629335401),
        (46.1969531391, 3.7379556533, 42.4589974859, 457.3436667162, 54.9692504688, 446.3204190496),
    ),
    ("three_arm", "arm0"): (
        (
            70.0000000000,
            11.3903701269,
            57.2302133336,
            780.0000000000,
            99.6931271061,
            756.1204147714,
        ),
        (
            25.0106990434,
            4.8686222825,
            19.3348842677,
            638.9519366246,
            106.2011270058,
            615.6705704103,
        ),
        (5.1416572811, 1.0669456035, 4.0747116776, 500.0299876747, 90.4066837687, 478.7688360572),
    ),
    ("three_arm", "arm1"): (
        (62.5000000000, 3.7554156359, 56.8048149366, 600.0000000000, 54.8017411127, 583.3333333333),
        (13.7494509027, 1.5056881224, 11.6613057945, 499.8106706063, 57.9096434231, 487.7325207696),
        (4.7245710741, 0.4806954117, 3.9569933388, 404.8916041859, 51.1822339472, 396.3512115477),
    ),
    ("three_arm", "arm2"): (
        (62.5000000000, 4.7411362513, 55.9792985551, 620.0000000000, 70.4931296890, 606.9212574132),
        (14.4463883494, 1.8471378420, 12.5992505074, 503.9594383313, 71.6263642608, 494.8651675077),
        (5.2747314411, 0.5782430951, 4.5518226791, 396.3583811071, 61.0918474655, 390.1519208651),
    ),
    ("three_arm_s3", "arm0"): (
        (
            70.0000000000,
            11.3903701269,
            57.2302133336,
            780.0000000000,
            99.6931271061,
            756.1204147714,
        ),
        (
            52.6517962669,
            10.2492820403,
            42.4025142266,
            644.9413540700,
            87.4705501156,
            621.8226306463,
        ),
        (39.0103130885, 8.0950323534, 30.9152807351, 528.8829241394, 76.0483231747, 506.9988020478),
    ),
    ("three_arm_s3", "rule"): (
        (87.5000000000, 7.2776109432, 76.6015811586, 790.0000000000, 84.8777726316, 776.1332882273),
        (68.9414230427, 6.6758228434, 59.7348666557, 661.4200113235, 75.9939747857, 645.4303227329),
        (53.7613799902, 6.0784966152, 46.0695929369, 549.5500963457, 67.4686445740, 531.9774172380),
    ),
    ("three_arm_s3", "policy"): (
        (
            62.5000000000,
            3.7554156359,
            55.9792985551,
            2000.0000000000,
            224.9879979078,
            1720.6458310619,
        ),
        (
            52.0607476562,
            3.6144732188,
            42.4025142266,
            1656.1438655855,
            197.8573246524,
            1418.1083389628,
        ),
        (
            39.0103130885,
            3.4601554863,
            30.9152807351,
            1361.5480713831,
            172.5779645178,
            1159.6378688476,
        ),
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


def _check_plan(s: _Support, name: str, plan: str, t: int, n: int) -> None:
    retained, events, live, total, cases, effective = _PLAN_COUNTS[name, plan][t - 1]
    expected = (retained, events, total, cases, effective)
    observed = (s.min_retained, s.min_events, s.retained, s.events, s.effective)
    assert observed == pytest.approx(tuple(v * n / 2000 for v in expected), abs=1e-9), (
        "plan counts or effective size"
    )
    # Relative tolerance preserves sensitivity even to very small probabilities.
    for value, count in zip(
        (s.max_empty, s.max_no_events, s.max_no_survivors), (retained, events, live), strict=True
    ):
        assert value == pytest.approx((1 - count / 2000) ** n, rel=1e-9, abs=0)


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
                _check_plan(s, design.law, plan, t, n)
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


@pytest.mark.parametrize("mutation", ["reverse_rule", "omit_retention"])
def test_plan_pins_detect_wrong_rule_and_weight(mutation: str) -> None:
    design = next(d for d in WAVE_A if d.law == "three_arm_s3")
    node = [c for c in _histories(design) if c.visit == 3]
    # Perturb only the input to the rule or the weight, preserving the observed masses.
    if mutation == "reverse_rule":
        changed = [replace(c, w1=1 - c.w1) for c in node]
    else:
        changed = [replace(c, retention=1.0) for c in node]
    s = _support(changed, design.n, False, "rule")
    original = _support(node, design.n, False, "rule")
    _check_plan(original, design.law, "rule", 3, design.n)
    if mutation == "omit_retention":
        assert replace(s, effective=original.effective) == original
    else:
        assert s.retained != pytest.approx(original.retained)
    with pytest.raises(AssertionError, match="plan counts or effective size"):
        _check_plan(s, design.law, "rule", 3, design.n)
