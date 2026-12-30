"""The boundary-node supplement reaches the error that an event-free cell can hide (X353).

The first part builds one cell by hand and compares the shipped loadings with an ``R`` worked out
in the test. The second reads the mass and the order of real fits against the plug-in itself. The
last part holds the statuses that the wider variance must not move.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from cleverly.inference import node_variance as node_module
from cleverly.inference.node_variance import NodeLoadings, cell_reach
from cleverly.longitudinal import hazard as hazard_module
from cleverly.longitudinal import sequential as sequential_module
from cleverly.longitudinal.hazard import HazardInputs
from cleverly.longitudinal.sequential import BoundaryCell

from ._boundary_node_support import (
    ALPHA,
    Group,
    expected_loading,
    half_width,
    hand_inputs,
    hand_loadings,
    limit,
    loadings_of,
    reach_by_enumeration,
    shipped_width,
)
from ._source_mutation import mutate

# --------------------------------------------------------------------------- T1: the bound


@pytest.mark.parametrize("units", [1, 2, 3, 4, 5, 6, 20, 50, 200])
def test_the_interval_of_one_weight_reaches_the_hidden_error(units: int) -> None:
    """One weight: the reach is the limit times the share, and few units need the larger part."""
    inputs = hand_inputs([Group(1000, units, 0.4, units / 1000)])
    loadings = hand_loadings(inputs)
    hidden = limit(units) * 0.4
    (node,) = loadings.nodes
    assert (node.units, node.bound) == (units, pytest.approx(limit(units)))
    assert node.reach == pytest.approx(hidden, rel=1e-12)
    # The largest variance of a risk up to the limit, with no factor.
    p = min(limit(units), 0.5)
    plain = 1.959963984540054 * 0.4 * np.sqrt(p * (1.0 - p) / units)
    if plain < hidden:
        assert half_width(loadings) == pytest.approx(hidden, rel=1e-12)
    else:
        assert half_width(loadings) == pytest.approx(plain, rel=1e-12)
    # From 50 units on the shipped form was wide enough.
    assert (half_width(loadings) > shipped_width(loadings) * (1 + 1e-9)) == (units < 50)


def test_a_binomial_part_past_one_half_is_not_a_bound() -> None:
    """With one unit the product at the limit is .024, and the largest variance is .25."""
    loadings = hand_loadings(hand_inputs([Group(1000, 1, 0.4, 0.001)]))
    assert shipped_width(loadings) < 0.4 * half_width(loadings)


#: Cells of two or three strata: the groups, the bound on the chance, and ``R`` by hand.
HAND: dict[str, tuple[list[Group], float, float]] = {
    # 3 followers of weight 60 beside 100 of weight .357, with the large weight on the large share.
    "large share": (
        [Group(300, 3, 0.6, 0.01), Group(700, 100, 0.05, 0.14)],
        0.0,
        limit(3) * 180 / 1000,
    ),
    # The same with the large weight on the small share: 37.5 on .15 against 2 on .6.
    "small share": (
        [Group(750, 3, 0.15, 0.004), Group(250, 75, 0.6, 0.3)],
        0.0,
        limit(3) * 112.5 / 1000,
    ),
    # A stratum of 50 that nobody follows can hide its whole mass.
    "nobody": ([Group(50, 0, 1.0, 0.002), Group(950, 60, 0.5, 0.06)], 0.0, 50 / 1000),
    # Both chances lie under the bound of .05, where their bounded weights tie at 20.
    "under the bound": (
        [Group(200, 1, 1.0, 0.004), Group(800, 32, 1.0, 0.04)],
        0.05,
        limit(1) * 200 / 1000,
    ),
    # A fitted chance of 0 comes first and must not merge the finite weights 40 and 2.
    "chance zero": (
        [Group(10, 0, 0.3, 0.0), Group(390, 3, 0.4, 0.01), Group(600, 180, 0.6, 0.3)],
        0.0,
        limit(3) * (3 + 156) / 1000,
    ),
    # The policy's share orders these against the chance: weight .1 and 10.
    "share against chance": (
        [Group(9800, 98, 0.001, 0.01), Group(200, 4, 0.2, 0.02)],
        0.0,
        limit(4) * 40 / 10000,
    ),
}


def _hand_reach(case: str) -> tuple[float, float]:
    groups, lower, expected = HAND[case]
    loadings = hand_loadings(hand_inputs(groups, lower=lower))
    assert half_width(loadings) == pytest.approx(loadings.nodes[0].reach, rel=1e-12)
    return half_width(loadings), expected


@pytest.mark.parametrize("case", HAND)
def test_a_few_heavy_followers_are_read_on_their_own(case: str) -> None:
    found, expected = _hand_reach(case)
    assert found == pytest.approx(expected, rel=1e-12)


def test_the_weight_and_not_the_chance_orders_the_cuts() -> None:
    """The hazard is .4 in the 200 rows of weight 10, so .0016 is hidden; 1/g reaches .0007."""
    found, _ = _hand_reach("share against chance")
    assert found == pytest.approx(0.00241, abs=1e-5)
    assert found > 0.4 * 0.2 * 200 / 10000


#: Each wrong rule, as an edit of the function that owns it, and a case that it fails.
WRONG: dict[str, tuple[Any, Any, str, list[tuple[str, str]], str]] = {
    "bounded chance": (
        hazard_module,
        HazardInputs,
        "_weighed",
        [("np.multiply(share, self.unbounded[:, k]", "np.multiply(share, self.inverse[:, k]")],
        "under the bound",
    ),
    "inverse chance alone": (
        hazard_module,
        HazardInputs,
        "_weighed",
        [("np.multiply(share, self.unbounded[:, k]", "np.multiply(1.0, self.unbounded[:, k]")],
        "share against chance",
    ),
    "share alone": (
        hazard_module,
        HazardInputs,
        "_weighed",
        [("np.multiply(share, self.unbounded[:, k]", "np.multiply(share, 1.0")],
        "small share",
    ),
    "relative rounding": (
        node_module,
        node_module,
        "cell_reach",
        [
            (
                "level = _significant(np.asarray(order, dtype=float)[read])",
                "level = np.minimum(np.asarray(order, dtype=float)[read], 1e300)\n"
                "    level = np.round(level / level.max(), 9)",
            )
        ],
        "chance zero",
    ),
    "one cut": (
        node_module,
        node_module,
        "cell_reach",
        [("np.asarray(order, dtype=float)[read]", "np.ones(read.size)")],
        "large share",
    ),
    "followers only": (
        node_module,
        node_module,
        "cell_reach",
        [("(held > 0.0) | (size > 0.0)", "size > 0.0")],
        "nobody",
    ),
    "no factor": (
        sequential_module,
        sequential_module,
        "boundary_loadings",
        [("shape * max(own,", "shape * min(own,")],
        "large share",
    ),
}


@pytest.mark.parametrize("rule", WRONG)
def test_a_wrong_rule_misses_its_case(rule: str, monkeypatch: pytest.MonkeyPatch) -> None:
    module, owner, name, edits, case = WRONG[rule]
    mutate(monkeypatch, module, owner, name, edits)
    groups, lower, expected = HAND[case]
    assert half_width(hand_loadings(hand_inputs(groups, lower=lower))) < 0.99 * expected


def _weighted_drawn_node() -> NodeLoadings:
    """100 rows hold half of the weight and all of the risk; 9,900 hold the other half.

    The policy draws at the true chance, so each clever weight is the observation weight.
    """
    weight = np.repeat([50.0, 50.0 / 99.0], [100, 9900])
    cell = BoundaryCell(1, weight > 0.0, 0.0, mass=weight)
    return loadings_of(weight[:, None], (cell,), np.ones(weight.size))


def test_a_node_without_an_order_is_cut_by_the_clever_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hazard of .02 in the heavy rows shows no event with chance .13 and hides an error of .01."""
    loadings = _weighted_drawn_node()
    assert loadings.nodes[0].reach == pytest.approx(limit(100) * 0.5, rel=1e-12)
    assert half_width(loadings) > 0.01
    mutate(
        monkeypatch,
        sequential_module,
        sequential_module,
        "boundary_loadings",
        [("coefficient if cell.order is None else cell.order", "np.ones(n)")],
    )
    assert half_width(_weighted_drawn_node()) < 0.002


def test_a_coefficient_whose_square_is_zero_keeps_its_reach() -> None:
    """One follower of weight 1e-180 beside a mass of .2 that nobody carries."""
    size = np.append(1e-180, np.zeros(19))
    mass = np.full(20, 0.2)
    cell = BoundaryCell(1, size > 0.0, 0.0, order=np.append(1.0, np.full(19, 2.0)), mass=mass)
    loadings = loadings_of(size[:, None], (cell,), np.ones(20))
    assert half_width(loadings) == pytest.approx(limit(1) * 0.2, rel=1e-9)


def test_the_uncapped_product_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the cap at 1/2 a cell whose factor is 1 falls short of the largest variance.

    Three unequal followers of one weight at the plan: the factor is above 1 there, so the cap is
    read where the coefficients are far smaller than one of them.
    """
    order = np.ones(1000)
    size = np.zeros(1000)
    size[:3] = [1.0, 1e-6, 1e-6]
    mass = np.zeros(1000)
    cell = BoundaryCell(1, size > 0.0, 0.0, 1, order, mass)
    largest = 1.959963984540054 * 0.5 / 1000
    assert limit(3) / 1000 < largest
    assert half_width(loadings_of(size[:, None], (cell,), np.ones(1000))) == pytest.approx(largest)
    mutate(
        monkeypatch,
        sequential_module,
        sequential_module,
        "boundary_loadings",
        [("risk = min(bound, 0.5)", "risk = bound")],
    )
    assert half_width(loadings_of(size[:, None], (cell,), np.ones(1000))) < 0.95 * largest


# --------------------------------------------------------------------------- T5: the units


def _clustered(sizes: list[tuple[int, int]]) -> tuple[Any, np.ndarray]:
    """``(count, rows)`` clusters of each size, all treated with weight 1."""
    cluster = np.repeat(
        np.arange(sum(count for count, _ in sizes)),
        np.concatenate([np.full(count, rows) for count, rows in sizes]),
    )
    inputs = hand_inputs([Group(cluster.size, cluster.size, 1.0, 1.0)])
    return inputs, cluster


def test_a_cluster_whose_rows_share_one_fate_is_one_unit_of_the_cut() -> None:
    """25 sites of 20 that fail together with hazard .10 hide .0513, beside 475 single rows."""
    inputs, cluster = _clustered([(25, 20), (475, 1)])
    loadings = hand_loadings(inputs, cluster)
    expected = limit(25) * 500 / 975
    assert loadings.nodes[0].reach == pytest.approx(expected, rel=1e-12)
    assert half_width(loadings) == pytest.approx(expected, rel=1e-12)
    assert expected == pytest.approx(0.0704, abs=1e-4)
    assert expected > 0.10 * 500 / 975
    # The rows' own cut sees one weight and 500 clusters.
    assert limit(500) == pytest.approx(0.0074, abs=1e-4)


def _three_heavy_sites() -> float:
    """15 followers of weight 30 sit in 3 clusters, beside 100 rows of that weight that do not.

    The cluster cut reads the followers' own weights alone, so the mass of the others is reached
    only by the rows' cut.  900 light followers have a cluster each.
    """
    order = np.repeat([30.0, 1.0], [115, 900])
    units = np.concatenate([np.repeat([0, 1, 2], 5), 3 + np.arange(1000)])
    size = np.repeat([30.0, 0.0, 1.0], [15, 100, 900])
    cell = BoundaryCell(1, size > 0.0, 0.0, 1, order, order)
    reach = loadings_of(size[:, None], (cell,), np.ones(1015), units).nodes[0].reach
    assert reach is not None
    return reach


def test_a_cut_by_rows_counts_clusters(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = limit(3) * 115 * 30 / 1015
    assert _three_heavy_sites() == pytest.approx(expected, rel=1e-12)
    # Mutation: rows counted for clusters.
    mutate(
        monkeypatch,
        node_module,
        node_module,
        "cell_reach",
        [("counted[carries[first]] = 1.0", "counted[carries] = 1.0")],
    )
    assert _three_heavy_sites() < 0.95 * expected


def test_the_limit_of_one_heavy_site_beside_many() -> None:
    """The stated limit: one site of 100 beside 100 of 26 is read alone or with all."""
    inputs, cluster = _clustered([(1, 100), (100, 26)])
    reach = hand_loadings(inputs, cluster).nodes[0].reach
    assert reach == pytest.approx(max(limit(1) * 100 / 2700, limit(101)), rel=1e-12)
    assert reach == pytest.approx(0.0361, abs=1e-4)


def test_opposite_signs_in_a_cluster_do_not_cancel() -> None:
    clever = np.zeros((100, 1))
    clever[:2, 0] = [1.0, -1.0]
    mass = np.zeros(100)
    cell = BoundaryCell(1, clever[:, 0] != 0.0, 0.0, 1, np.ones(100), mass)
    loadings = loadings_of(clever, (cell,), np.ones(100), np.arange(100) // 2)
    assert loadings.nodes[0].units == 1
    assert loadings.nodes[0].reach == pytest.approx(limit(1) * 2 / 100, rel=1e-12)


def test_one_row_in_each_cluster_gives_the_cells_of_a_fit_without_clusters() -> None:
    """The coefficients differ among rows of one weight, so cluster cuts would move the reach."""
    size = np.concatenate([np.full(2, 30.0), np.ones(200), np.zeros(98)])
    cell = BoundaryCell(1, size > 0.0, 0.0, 1, np.ones(300), size)
    plain = loadings_of(size[:, None], (cell,), np.ones(300))
    grouped = loadings_of(size[:, None], (cell,), np.ones(300), np.arange(300))
    assert grouped.nodes == plain.nodes
    np.testing.assert_array_equal(grouped.loadings, plain.loadings)
    assert plain.nodes[0].reach < limit(2) * 60 / 300


def test_the_units_are_the_followers_of_the_regimen() -> None:
    """A rule treats 200 rows, 3 of which are treated; 37 more treated rows do not follow it."""
    inputs = hand_inputs([Group(200, 3, 1.0, 0.04), Group(800, 37, 0.0, 0.04)])
    (node,) = hand_loadings(inputs).nodes
    assert node.units == 3
    assert node.reach == pytest.approx(limit(3) * 200 / 1000, rel=1e-12)


def test_the_observation_weights_enter_the_order_and_the_mass() -> None:
    weights = np.repeat([4.0, 1.0], [200, 800])
    inputs = hand_inputs([Group(200, 2, 0.5, 0.05), Group(800, 60, 0.5, 0.05)], weights=weights)
    (node,) = hand_loadings(inputs).nodes
    assert node.reach == pytest.approx(limit(2) * 200 * 0.5 * 4.0 / 1600, rel=1e-12)


@pytest.mark.parametrize("silent", ["regimen", "weight"])
def test_a_cell_without_the_regimen_s_weight_keeps_today_s_loading(silent: str) -> None:
    """Rows that the policy gives probability 0 make a cell of loading 0, which stays a cell."""
    if silent == "regimen":
        inputs = hand_inputs([Group(500, 20, 0.0, 0.04), Group(500, 0, 0.3, 0.001)])
        (cell,) = inputs.boundary_cells(0, 1, np.ones((1000, 1, 2)))
        assert cell.order is None and cell.mass is None
        loadings = hand_loadings(inputs)
        assert loadings.nodes[0].units == 20
        assert loadings.nodes[0].reach is None
        assert half_width(loadings) == shipped_width(loadings) == 0.0
    else:
        weights = np.repeat([0.0, 1.0], [20, 980])
        inputs = hand_inputs([Group(20, 20, 0.3, 0.04), Group(980, 40, 0.3, 0.04)], weights=weights)
        (node,) = hand_loadings(inputs).nodes
        assert node.units == 40


# --------------------------------------------------------------------- T8: never narrower


@pytest.mark.parametrize("seed", range(200))
def test_the_added_variance_is_never_below_today_s(seed: int) -> None:
    """Random strata, weights and clusters, against the binomial part and a second reading."""
    rng = np.random.default_rng([353, seed])
    groups = []
    for _ in range(int(rng.integers(1, 5))):
        rows = int(rng.integers(5, 120))
        chance = float(np.exp(rng.uniform(np.log(0.003), np.log(0.5))))
        groups.append(Group(rows, int(rng.binomial(rows, chance)), float(rng.uniform()), chance))
    if not any(group.treated for group in groups):
        groups.append(Group(10, int(rng.integers(1, 6)), 0.5, 0.2))
    n = sum(group.rows for group in groups)
    weights = rng.uniform(0.2, 3.0, n) if seed % 2 else np.ones(n)
    inputs = hand_inputs(groups, lower=0.01 if seed % 3 else 0.0, weights=weights)
    cluster = rng.integers(0, n // 4 + 1, n) if seed % 5 else None
    loadings = hand_loadings(inputs, cluster)
    assert half_width(loadings) >= shipped_width(loadings) * (1.0 - 1e-12)
    (cell,) = inputs.boundary_cells(0, 1, np.ones((n, 1, 2)))
    units = np.arange(n) if cluster is None else np.unique(cluster, return_inverse=True)[1]
    clever = inputs.weights * inputs.q_observed()[0] * inputs.inverse_observed()[:, 0]
    np.testing.assert_allclose(
        loadings.loadings[:, 0, 0],
        expected_loading(cell, clever, units, inputs.weights),
        rtol=1e-10,
        atol=0.0,
    )


def test_the_reach_of_no_mass_is_zero() -> None:
    nothing = np.zeros(3)
    assert cell_reach(np.arange(3), nothing, nothing, nothing, alpha=ALPHA, n=3) == 0.0
    # An infinite weight stands beside finite ones, and nine digits decide a tie.
    order = np.array([np.inf, 2.0, 2.0 * (1.0 + 1e-12)])
    one = np.ones(3)
    found = cell_reach(np.arange(3), order, one, one, alpha=ALPHA, n=3)
    assert found == pytest.approx(limit(1) / 3) or found == pytest.approx(limit(3))
    assert found == pytest.approx(reach_by_enumeration(np.arange(3), order, one, one, 3))
